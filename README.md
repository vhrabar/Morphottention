# Morphottention

![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.13-ee4c2c?style=for-the-badge&logo=pytorch)
![CUDA](https://img.shields.io/badge/cuda-13-76b900?style=for-the-badge&logo=nvidia)
[![PyPI Version](https://img.shields.io/pypi/v/morphottention?style=for-the-badge&logo=pypi&logoColor=orange)](https://pypi.org/project/morphottention/)
[![License: MIT AND BSD-3-Clause](https://img.shields.io/badge/license-MIT%20AND%20BSD--3--Clause-blue?style=for-the-badge)](#license)


Mathematical Morphology-based self-attention module for PyTorch (CUDA) using Flash-style kernel fusion.

## Layout

This is a [uv](https://docs.astral.sh/uv/) workspace:

- `packages/morphottention` - the published kernel package ([README](packages/morphottention/README.md)).
- `attn-bench` - benchmarks and dataset harnesses.

## Install

The wheels need `torch >= 2.13` built for CUDA 13 and an NVIDIA GPU. Install torch first, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu132
pip install morphottention
```

One prebuilt wheel per platform covers Python 3.12 and newer. It uses PyTorch's stable C++ ABI, so it also loads on later torch releases than the one it was built with.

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

Drop-in self-attention module. Inputs must be CUDA tensors; the module defaults to `float16`.
To train with autocast and a `GradScaler`, pass `dtype=torch.float32`: the weights stay `float32`, and only the kernels compute in `float16`.
`cube_m` and the values per head, `dim / num_heads`, can be anything from 1 to 128.
Smaller sizes are padded to the next kernel, so they are not faster:

| Kernel (`cube_m` / values per head) | Used for | Time at the same number of heads |
|---|---|---|
| 64 / 64 | both up to 64 | 1x |
| 128 / 64 | `cube_m` above 64 | about 2.5x |
| 128 / 128 | more than 64 values per head | about 3.5x |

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
    device="cuda",         # the kernels need an NVIDIA GPU
)

x = torch.randn(2, 128, 256, dtype=torch.float16, device="cuda")  # (B, N, D)
out = attn(x)  # (B, N, D)
out.sum().backward()
```

## How it works

Every head compares each pair of tokens with a score $S$, and uses it to mix the values:

```math
O = \mathrm{softmax}(S) \, X W_V
```

The `score` argument selects how $S$ is computed.

### Notation

For one head, with $N$ tokens, model dimension $D$, `cube_m` $= m$ and $d$ values per head:

```math
\begin{aligned}
X &\in \mathbb{R}^{N \times D} && \text{tokens, one per row} \\
W_\phi, W_k &\in \mathbb{R}^{D \times m} && \text{query and key projections} \\
W_V &\in \mathbb{R}^{D \times d} && \text{value projection} \\
Q, K &\in \mathbb{R}^{N \times m} && \text{queries and keys} \\
w &\in \mathbb{R}^{m} && \text{learned feature weights}, \quad \Lambda = \mathrm{diag}(w) \\
s &\in \mathbb{R} && \text{scale} \\
\sigma & && \text{sigmoid} \\
\mathbf{1} &\in \mathbb{R}^{N} && \text{column of ones}
\end{aligned}
```

### Soft Hamming

`score="soft_hamming"`, the default. Queries and keys share one projection into the unit hypercube:

```math
Q = K = \sigma(X W_\phi)
```

The score is the negative of their weighted soft Hamming distance:

```math
S = -s \left( Q w \mathbf{1}^\top + \mathbf{1} (K w)^\top - 2 \, Q \Lambda K^\top \right)
```

### Weighted L1

`score="weighted_l1"`. Queries and keys share one projection into the unit hypercube:

```math
Q = K = \sigma(X W_\phi)
```

The score is the negative of their weighted L1 distance:

```math
L = \sum_{c=1}^{m} w_c \left\lvert Q_{:,c} \mathbf{1}^\top - \mathbf{1} K_{:,c}^\top \right\rvert, \qquad S = -s \, L
```

$Q_{:,c}$ and $K_{:,c}$ are the columns of feature $c$, and the absolute value is taken elementwise. The feature weights are kept positive.

### Product Jaccard

`score="product_jaccard"`. Queries and keys share one projection into the unit hypercube:

```math
Q = K = \sigma(X W_\phi)
```

The score is a weighted Jaccard similarity, the overlap of two tokens divided by their union:

```math
R = Q \Lambda K^\top, \qquad S = s \, R \oslash \left( Q w \mathbf{1}^\top + \mathbf{1} (K w)^\top - R \right)
```

The feature weights are kept positive, and $s$ is learned per head, starting at `scale`. The similarity is at most 1, so it needs a larger scale than the other scores.

### Min/max Jaccard

`score="minmax_jaccard"`. Queries and keys share one projection into the unit hypercube:

```math
Q = K = \sigma(X W_\phi)
```

The score is a weighted Jaccard similarity, the sum of the minima divided by the sum of the maxima. With $L$ from the weighted L1 score:

```math
T = Q w \mathbf{1}^\top + \mathbf{1} (K w)^\top, \qquad S = s \left( T - L \right) \oslash \left( T + L \right)
```

Due to $\min(a, b) = \tfrac{1}{2}(a + b - \lvert a - b \rvert)$ and $\max(a, b) = \tfrac{1}{2}(a + b + \lvert a - b \rvert)$, where the factors $\tfrac{1}{2}$ cancel.

The similarity is 1 for equal tokens. The feature weights are kept positive, and $s$ is learned per head, starting at `scale`. Like product Jaccard, it needs a larger scale than the other scores.

### Shared dot product

`score="shared"`. Queries and keys share one projection, with no sigmoid:

```math
Q = K = X W_\phi
```

The score is their weighted dot product:

```math
S = s \, Q \Lambda K^\top
```

### Separate dot product

`score="separate"`. Queries and keys have their own projections:

```math
Q = X W_\phi, \qquad K = X W_k
```

The score is their weighted dot product:

```math
S = s \, Q \Lambda K^\top
```

With `scale=cube_m**-0.5` and all feature weights at 1, this is standard attention.

## Building from source

### Clone repo
```bash
git clone git@github.com:vhrabar/Morphottention.git
cd Morphottention
```

### Setting up the workspace

`torch` comes from the CUDA 13.2 wheel index. This also builds the extension, so it needs `nvcc`:

```bash
uv sync
```

### Building the wheel

Building the CUDA extension from source needs the CUDA 13 toolkit (`nvcc`). No GPU is needed to build:

```bash
uv sync --no-install-workspace
uv build --package morphottention --wheel --no-build-isolation
```

## License

Released under the MIT License. See [`LICENSE`](LICENSE).

Parts of the code come from NVIDIA and PyTorch under the BSD-3-Clause License, see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).

Copyright © 2026 Vedran Hrabar
