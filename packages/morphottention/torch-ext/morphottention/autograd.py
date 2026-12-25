"""
Autograd wrapper and nn.Module around the compiled Morphottention CUDA kernels.
"""

from __future__ import annotations

import math
from typing import override

import torch
from torch import nn

try:
    from ._ops import add_op_namespace_prefix, ops  # type: ignore[import-not-found]
except ImportError:
    from ._cmake_ops import add_op_namespace_prefix, ops

# Score names and their operator values,
SCORES = {
    "soft_hamming": 0,
    "shared": 1,
    "separate": 2,
    "product_jaccard": 3,
    "weighted_l1": 4,
    "minmax_jaccard": 5,
}

POSITIVE = {"product_jaccard", "weighted_l1", "minmax_jaccard"}
JACCARD = {"product_jaccard", "minmax_jaccard"}
L1 = {"weighted_l1", "minmax_jaccard"}


# Sizes per head (cube_m, values) that the kernels are compiled for, see KernelConfig, fastest first
KERNEL_SIZES = ((16, 16), (32, 32), (64, 48), (64, 64), (128, 64), (128, 128))


def _kernel_size(dim: int, num_heads: int, cube_m: int) -> tuple[int, int]:
    """
    Fastest kernel that fits the cube and the values of a head.
    """
    if dim % num_heads != 0:
        raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
    head_dim = dim // num_heads
    max_cube, max_values = KERNEL_SIZES[-1]
    if not 1 <= cube_m <= max_cube:
        raise ValueError(f"cube_m must be between 1 and {max_cube}, got {cube_m}")
    if not 1 <= head_dim <= max_values:
        raise ValueError(f"dim / num_heads must be between 1 and {max_values}, got {head_dim}")
    return next((cube, values) for cube, values in KERNEL_SIZES if cube_m <= cube and head_dim <= values)


def _pad_heads(w: torch.Tensor, num_heads: int, width: int, rows: int) -> torch.Tensor:
    """
    Zero-pad a projection [D, H * m] to [rows, H * width], each head on its own.
    """
    heads = w.reshape(w.shape[0], num_heads, -1)
    return nn.functional.pad(heads, (0, width - heads.shape[2], 0, 0, 0, rows - w.shape[0])).flatten(1)


def _score_id(score: str) -> int:
    """
    Operator value of a score name.
    """
    if score not in SCORES:
        raise ValueError(f"unknown score {score!r}, expected one of: {', '.join(SCORES)}")
    return SCORES[score]


def _kernel_gates(score: str, gate_q: torch.Tensor, gate_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Gates to pass to the kernels. An L1 distance needs the full feature weight on both sides, not one factor on each.
    """
    if score in L1:
        w = gate_q * gate_k
        return w, w
    return gate_q, gate_k


@torch.library.register_fake(add_op_namespace_prefix("forward"))  # type: ignore[untyped-decorator]
def _morpho_forward_fake(
    X: torch.Tensor,
    W_phi: torch.Tensor,
    gate_q: torch.Tensor,
    gate_k: torch.Tensor,
    W_V: torch.Tensor,
    H: int,
    cube_m: int,
    scale: float,
    causal: bool,
    score: int = 0,
    W_k: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    mask_diag: bool = False,
) -> list[torch.Tensor]:
    B, N, _D = X.shape
    out = torch.empty_like(X)
    lse = X.new_empty((B * H, N), dtype=torch.float32)
    return [out, lse]


class MorphoAttentionFunction(torch.autograd.Function):
    """
    Bridges the CUDA attention kernels into autograd.
    """

    @staticmethod
    @override
    def forward(  # pyrefly: ignore[bad-override]
        ctx: torch.autograd.function.FunctionCtx,
        x: torch.Tensor,
        W_phi: torch.Tensor,
        gate_q: torch.Tensor,
        gate_k: torch.Tensor,
        W_V: torch.Tensor,
        H: int,
        cube_m: int,
        scale: float,
        causal: bool,
        score: int = 0,
        W_k: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        mask_diag: bool = False,
    ) -> torch.Tensor:
        if not x.is_cuda:
            raise ValueError("MorphoAttention expects a CUDA tensor")

        x = x.contiguous()
        out, lse = ops.forward(x, W_phi, gate_q, gate_k, W_V, H, cube_m, scale, causal, score, W_k, scales, mask_diag)

        saved = (x, W_phi, gate_q, gate_k, W_V, out, lse, W_k, scales)
        ctx.save_for_backward(*saved)  # pyrefly: ignore[bad-argument-type]
        ctx.H = H  # type: ignore[attr-defined]
        ctx.cube_m = cube_m  # type: ignore[attr-defined]
        ctx.scale = scale  # type: ignore[attr-defined]
        ctx.causal = causal  # type: ignore[attr-defined]
        ctx.score = score  # type: ignore[attr-defined]
        ctx.mask_diag = mask_diag  # type: ignore[attr-defined]
        return out  # type: ignore[no-any-return]

    @staticmethod
    @override
    def backward(  # pyrefly: ignore[bad-override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        x, W_phi, gate_q, gate_k, W_V, out, lse, W_k, scales = ctx.saved_tensors  # type: ignore[attr-defined]

        grad_out = grad_out.contiguous()
        dX, dW_phi, d_gate_q, d_gate_k, dW_V, *extra = ops.backward(
            grad_out,
            x,
            W_phi,
            gate_q,
            gate_k,
            W_V,
            out,
            lse,
            ctx.H,  # type: ignore[attr-defined]
            ctx.cube_m,  # type: ignore[attr-defined]
            ctx.scale,  # type: ignore[attr-defined]
            ctx.causal,  # type: ignore[attr-defined]
            ctx.score,  # type: ignore[attr-defined]
            W_k,
            scales,
            ctx.mask_diag,  # type: ignore[attr-defined]
        )
        d_scales = extra.pop() if scales is not None else None
        dW_k = extra.pop() if W_k is not None else None

        return dX, dW_phi, d_gate_q, d_gate_k, dW_V, None, None, None, None, None, dW_k, d_scales, None


class MorphoAttention(nn.Module):
    """
    Morphological hypercube attention
    :param dim: model dimension ``D`` (must be divisible by ``num_heads``, with at most 128 per head).
    :param num_heads: number of attention heads ``H``.
    :param cube_m: hypercube width per head ``m`` (the score-GEMM contraction dim), from 1 to 128.
    :param scale: softmax temperature. The Jaccard scores also learn a factor per head, starting at 1.
    :param causal: whether to apply causal masking.
    :param mask_diag: whether to keep tokens from attending to themselves. A token with nothing left to attend to outputs 0.
    :param score: name of the attention score, one of ``SCORES``.
    :param dtype: type of the weights. The kernels always compute in fp16. Use fp32 to train with a ``GradScaler``, which rejects fp16 weights.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        cube_m: int,
        *,
        scale: float = 1.0,
        causal: bool = False,
        mask_diag: bool = False,
        score: str = "soft_hamming",
        dtype: torch.dtype = torch.float16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        # Reject bad sizes and unknown names here instead of in the first forward pass.
        _kernel_size(dim, num_heads, cube_m)
        _score_id(score)

        self.dim = dim
        self.num_heads = num_heads
        self.cube_m = cube_m
        self.scale = scale
        self.causal = causal
        self.mask_diag = mask_diag
        self.score = score

        head_dim_v = dim // num_heads
        self.W_phi = nn.Parameter(torch.empty(dim, num_heads * cube_m, dtype=dtype, device=device))
        self.W_k = nn.Parameter(torch.empty_like(self.W_phi)) if score == "separate" else None
        jaccard = score in JACCARD
        self.log_scale = nn.Parameter(torch.empty(num_heads, dtype=torch.float32, device=device)) if jaccard else None
        self.gate_q = nn.Parameter(torch.empty(num_heads, cube_m, dtype=dtype, device=device))
        self.gate_k = nn.Parameter(torch.empty(num_heads, cube_m, dtype=dtype, device=device))
        self.W_V = nn.Parameter(torch.empty(dim, num_heads * head_dim_v, dtype=dtype, device=device))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.dim**-0.5
        with torch.no_grad():
            for w in (self.W_phi, self.W_V):
                w.copy_(torch.empty(w.shape, dtype=torch.float32, device=w.device).normal_(0.0, std))
            if self.W_k is not None:
                self.W_k.copy_(
                    torch.empty(self.W_k.shape, dtype=torch.float32, device=self.W_k.device).normal_(0.0, std)
                )
            if self.log_scale is not None:
                self.log_scale.zero_()
            gate = math.log(math.e - 1) if self.score in POSITIVE else 1.0
            self.gate_q.fill_(gate)
            self.gate_k.fill_(gate)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_q, gate_k, scales = self.gate_q, self.gate_k, None
        if self.score in POSITIVE:
            gate_q, gate_k = nn.functional.softplus(gate_q), nn.functional.softplus(gate_k)
        if self.log_scale is not None:
            scales = self.log_scale.float().exp()
        return morpho_attention(
            x,
            self.W_phi,
            gate_q,
            gate_k,
            self.W_V,
            self.num_heads,
            self.cube_m,
            scale=self.scale,
            causal=self.causal,
            score=self.score,
            W_k=self.W_k,
            scales=scales,
            mask_diag=self.mask_diag,
        )


def morpho_attention(
    x: torch.Tensor,
    W_phi: torch.Tensor,
    gate_q: torch.Tensor,
    gate_k: torch.Tensor,
    W_V: torch.Tensor,
    num_heads: int,
    cube_m: int,
    *,
    scale: float = 1.0,
    causal: bool = False,
    score: str = "soft_hamming",
    W_k: torch.Tensor | None = None,
    scales: torch.Tensor | None = None,
    mask_diag: bool = False,
) -> torch.Tensor:
    """
    Apply the Morphottention attention mechanism with autograd support.
    Inputs of other types are cast to fp16 for the kernels, and their gradients come back in the original type.
    :param: x: input activations of shape (B, N, D) on a CUDA device.
    :returns: the attention output in the type of ``x``, differentiable w.r.t. ``x``.
    """
    batch, tokens, dim = x.shape
    kernel_cube, kernel_values = _kernel_size(dim, num_heads, cube_m)
    head_dim = dim // num_heads
    dtype = x.dtype

    gate_q, gate_k = _kernel_gates(score, gate_q, gate_k)
    padded = (cube_m, head_dim) != (kernel_cube, kernel_values)
    if padded:
        # Features of weight 0 do not change the score, and the padded values are cut off below. The kernels check the
        # padded shapes, so the original ones are checked here.
        shapes = {
            "W_phi": (W_phi, (dim, num_heads * cube_m)),
            "W_k": (W_k, (dim, num_heads * cube_m)),
            "W_V": (W_V, (dim, dim)),
            "gate_q": (gate_q, (num_heads, cube_m)),
            "gate_k": (gate_k, (num_heads, cube_m)),
        }
        for name, (tensor, shape) in shapes.items():
            if tensor is not None and tensor.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")

        rows = num_heads * kernel_values
        x = nn.functional.pad(x, (0, rows - dim))
        W_phi = _pad_heads(W_phi, num_heads, kernel_cube, rows)
        W_k = _pad_heads(W_k, num_heads, kernel_cube, rows) if W_k is not None else None
        W_V = _pad_heads(W_V, num_heads, kernel_values, rows)
        gate_q = nn.functional.pad(gate_q, (0, kernel_cube - cube_m))
        gate_k = nn.functional.pad(gate_k, (0, kernel_cube - cube_m))

    # The kernels only take fp16. The casts come last, because autocast computes the softplus of the gates in fp32.
    half = torch.float16
    out: torch.Tensor = MorphoAttentionFunction.apply(  # type: ignore[no-untyped-call]
        x.to(half),
        W_phi.to(half),
        gate_q.to(half),
        gate_k.to(half),
        W_V.to(half),
        num_heads,
        kernel_cube,
        scale,
        causal,
        _score_id(score),
        W_k.to(half) if W_k is not None else None,
        scales,
        mask_diag,
    )
    if padded:
        out = out.reshape(batch, tokens, num_heads, kernel_values)[..., :head_dim].reshape(batch, tokens, dim)
    return out.to(dtype)
