# Morphottention

![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.13-ee4c2c?style=for-the-badge&logo=pytorch)
![CUDA](https://img.shields.io/badge/cuda-13-76b900?style=for-the-badge&logo=nvidia)
[![PyPI Version](https://img.shields.io/pypi/v/morphottention?style=for-the-badge&logo=pypi&logoColor=orange)](https://pypi.org/project/morphottention/)
[![License: MIT AND BSD-3-Clause](https://img.shields.io/badge/license-MIT%20AND%20BSD--3--Clause-blue?style=for-the-badge)](#license)

Mathematical Morphology-based self-attention module for PyTorch using Flash-style kernel fusion.

## Install

The wheels need `torch >= 2.13` built for CUDA 13 and an NVIDIA GPU. Install torch first, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install morphottention
```

One prebuilt wheel per platform covers Python 3.12 and newer. It uses PyTorch's stable C++ ABI,
so it also loads on later torch releases than the one it was built with.

| Platform                | Torch                                      | GPU compute capability         |
|-------------------------|--------------------------------------------|--------------------------------|
| Linux (x86_64, aarch64) | 2.13 or newer, CUDA 13                     | 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 |
| Windows (x86_64)        | 2.13 or newer, CUDA 13                     | 8.0, 8.6, 8.9, 9.0, 10.0, 12.0 |
| Windows (arm64)         | 2.14 or newer, from NVIDIA's package index | 8.9, 10.0, 12.0                |

Other GPUs from compute capability 8.0 on work if torch supports them.
The driver compiles the kernels for them on first use, which takes several seconds, and keeps the result for later runs.

On Windows arm64, torch comes from NVIDIA's index:

```bash
pip install torch --extra-index-url https://pypi.nvidia.com/nvtorch_oot/
```

## Usage

The package exposes an `nn.Module` (`MorphoAttention`), a functional entry point (`morpho_attention`), and the raw autograd bridge (`MorphoAttentionFunction`).
All inputs must be CUDA tensors; the module defaults to `float16`.
To train with autocast and a `GradScaler`, pass `dtype=torch.float32`: the weights stay `float32`, and only the kernels compute in `float16`.
`cube_m` and the values per head, `dim / num_heads`, can be anything from 1 to 128.
Smaller sizes are padded to the next kernel, so they are not faster:

| Kernel (`cube_m` / values per head) | Used for | Time at the same number of heads |
|---|---|---|
| 64 / 64 | both up to 64 | 1x |
| 128 / 64 | `cube_m` above 64 | about 2.5x |
| 128 / 128 | more than 64 values per head | about 3.5x |

### As an `nn.Module`

```python
import torch
from morphottention import MorphoAttention

attn = MorphoAttention(
    dim=256,               # model dimension D, a multiple of num_heads
    num_heads=4,           # number of attention heads H
    cube_m=64,             # hypercube width per head, from 1 to 128
    scale=1.0,             # factor on the scores before the softmax, larger is sharper
    causal=False,          # True: tokens only attend to themselves and earlier tokens
    mask_diag=False,       # True: tokens do not attend to themselves
    score="soft_hamming",  # or "product_jaccard", "minmax_jaccard", "weighted_l1", "shared", "separate"
    dtype=torch.float16,   # type of the weights, torch.float32 to train with a GradScaler
    device="cuda",
)

x = torch.randn(2, 128, 256, dtype=torch.float16, device="cuda")  # (B, N, D)
out = attn(x)  # (B, N, D)
out.sum().backward()
```

### Attention scores

| `score`                  | Meaning                                                | Query and key projections                 |
|--------------------------|--------------------------------------------------------|-------------------------------------------|
| `soft_hamming` (default) | negative weighted soft Hamming distance                | both `W_phi`, followed by a sigmoid       |
| `weighted_l1`            | negative weighted L1 distance                          | both `W_phi`, followed by a sigmoid       |
| `product_jaccard`        | weighted Jaccard similarity, at most 1                 | both `W_phi`, followed by a sigmoid       |
| `minmax_jaccard`         | weighted Jaccard similarity from minima and maxima     | both `W_phi`, followed by a sigmoid       |
| `shared`                 | weighted dot product                                   | both `W_phi`                              |
| `separate`               | weighted dot product                                   | `W_phi` for queries and `W_k` for keys    |

With `score="separate"` the module creates and trains `W_k` itself. For the usual dot product scaling, set `scale=cube_m**-0.5`.

With `score="product_jaccard"` or `score="minmax_jaccard"` the module keeps its weights positive with a softplus on both gates, and learns the scale per head, starting at `scale`. They need a larger scale than the others.

With `score="weighted_l1"` the module also keeps its weights positive with a softplus on both gates.

### Functional form

```python
import torch
from morphottention import morpho_attention

B, N, D, H, cube_m = 2, 128, 256, 4, 64

x = torch.randn(B, N, D, device="cuda", requires_grad=True)
W_phi = torch.nn.Parameter(torch.randn(D, H * cube_m, device="cuda") * D**-0.5)
W_V = torch.nn.Parameter(torch.randn(D, D, device="cuda") * D**-0.5)
gate_q = torch.nn.Parameter(torch.ones(H, cube_m, device="cuda"))
gate_k = torch.nn.Parameter(torch.ones(H, cube_m, device="cuda"))

out = morpho_attention(
    x=x,                   # tokens (B, N, D)
    W_phi=W_phi,           # query projection (D, H * cube_m), also for the keys unless score="separate"
    gate_q=gate_q,         # query gate (H, cube_m), the feature weights are gate_q * gate_k
    gate_k=gate_k,         # key gate (H, cube_m)
    W_V=W_V,               # value projection (D, D)
    num_heads=H,           # number of attention heads
    cube_m=cube_m,         # hypercube width per head, from 1 to 128
    scale=1.0,             # factor on the scores before the softmax
    causal=False,          # True: tokens only attend to themselves and earlier tokens
    mask_diag=False,       # True: tokens do not attend to themselves
    score="soft_hamming",  # name of the score, see the table above
    W_k=None,              # key projection (D, H * cube_m), required for "separate" and only for it
    scales=None,           # float32 factor on scale for each head (H,), only for the Jaccard scores
)  # (B, N, D)
out.sum().backward()
```

### Raw autograd bridge

```python
import torch
from morphottention import MorphoAttentionFunction

B, N, D, H, cube_m = 2, 128, 256, 4, 64

x = torch.randn(B, N, D, dtype=torch.float16, device="cuda", requires_grad=True)
W_phi = torch.randn(D, H * cube_m, dtype=torch.float16, device="cuda", requires_grad=True)
gate_q = torch.ones(H, cube_m, dtype=torch.float16, device="cuda", requires_grad=True)
gate_k = torch.ones(H, cube_m, dtype=torch.float16, device="cuda", requires_grad=True)
W_V = torch.randn(D, D, dtype=torch.float16, device="cuda", requires_grad=True)

out = MorphoAttentionFunction.apply(
    x,       # tokens (B, N, D)
    W_phi,   # query projection (D, H * cube_m)
    gate_q,  # query gate (H, cube_m)
    gate_k,  # key gate (H, cube_m)
    W_V,     # value projection (D, D)
    H,       # num_heads
    cube_m,  # cube_m, 16, 32, 64 or 128
    1.0,     # scale
    False,   # causal
    0,       # score: 0 soft_hamming, 1 shared, 2 separate, 3 product_jaccard, 4 weighted_l1, 5 minmax_jaccard
    None,    # W_k, only for score 2
    None,    # scales, only for scores 3 and 5
    False,   # mask_diag
)  # (B, N, D)
out.sum().backward()
```

`W_phi` has shape `(D, H * cube_m)`, `W_V` has shape `(D, D)`, and `gate_q` /`gate_k` each have shape `(H, cube_m)`.

The separate score also needs `W_k`, with the same shape as `W_phi`. Pass it as `W_k=` to `morpho_attention`, or right after score `2` in `MorphoAttentionFunction.apply`.
Other scores reject it.

For product Jaccard (score `3`) and min/max Jaccard (score `5`), pass positive gates. They also take an optional `scales`, a `float32` tensor of shape `(H,)` that multiplies `scale` in each head: as `scales=` to `morpho_attention`, or after `W_k` in `MorphoAttentionFunction.apply`.

For weighted L1 (score `4`) and min/max Jaccard (score `5`), `morpho_attention` takes positive gates like the other scores do, but `MorphoAttentionFunction.apply` expects the product `gate_q * gate_k` as both gates.

`MorphoAttentionFunction.apply` does not pad: `cube_m` and `D / H` must match one of the kernels above exactly, and all tensors except `scales` must be `float16`.

With `mask_diag=True` tokens do not attend to themselves. In `MorphoAttentionFunction.apply` it is the last argument, after `W_k` and `scales`. A token that has nothing left to attend to, like the first one when `causal=True` as well, outputs 0.

## Building from source

### Clone repo
```bash
git clone git@github.com:vhrabar/Morphottention.git
cd Morphottention
```

### Building the wheel

Building the CUDA extension from source needs the CUDA 13 toolkit (`nvcc`). No GPU is needed to build:

```bash
uv sync --no-install-workspace
uv build --package morphottention --wheel --no-build-isolation
```

## License

Released under the MIT License. See [`LICENSE`](https://github.com/vhrabar/Morphottention/blob/main/LICENSE).

Parts of the code come from NVIDIA and PyTorch under the BSD-3-Clause License, see [`THIRD_PARTY_NOTICES`](https://github.com/vhrabar/Morphottention/blob/main/THIRD_PARTY_NOTICES).

Copyright © 2026 Vedran Hrabar.
