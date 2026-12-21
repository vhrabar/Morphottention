# Morphottention

![Python](https://img.shields.io/badge/python-%E2%89%A53.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.13-ee4c2c?style=for-the-badge&logo=pytorch)
![CUDA](https://img.shields.io/badge/cuda-13-76b900?style=for-the-badge&logo=nvidia)
[![PyPI Version](https://img.shields.io/pypi/v/morphottention?style=for-the-badge&logo=pypi&logoColor=orange)](https://pypi.org/project/morphottention/)
![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge&logo=opensourceinitiative)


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

One prebuilt wheel per platform covers Python 3.12 and newer. It uses PyTorch's stable C++ ABI,
so it also loads on later torch releases than the one it was built with.

| Platform                | Torch                                        | GPU compute capability |
|-------------------------|----------------------------------------------|------------------------|
| Linux (x86_64, aarch64) | 2.13 or newer, CUDA 13                       | 8.9, 9.0, 10.0, 12.0   |
| Windows (x86_64)        | 2.13 or newer, CUDA 13                       | 8.9, 9.0, 10.0, 12.0   |
| Windows (arm64)         | 2.14 or newer, from NVIDIA's package index   | 8.9, 10.0, 12.0        |

On Windows arm64, torch comes from NVIDIA's index:

```bash
pip install torch --extra-index-url https://pypi.nvidia.com/nvtorch_oot/
```

## Usage

Drop-in self-attention module. Inputs must be CUDA tensors; the module defaults to `float16`.
The kernels are built for `cube_m=64` and 64 values per head, so `dim` must be `64 * num_heads`.

```python
import torch
from morphottention import MorphoAttention

attn = MorphoAttention(
    dim=256,  # model dimension D
    num_heads=4,  # number of attention heads H
    cube_m=64,  # hypercube width per head
    scale=1.0,  # softmax temperature
    causal=False,  # causal masking flag
    score="soft_hamming",  # attention score
    device="cuda",
)
x = torch.randn(2, 128, 256, dtype=torch.float16, device="cuda")  # (B, N, D)
out = attn(x)  # (B, N, D)
out.sum().backward()
```

## How it works

Queries and keys share one projection into the unit hypercube, and tokens attend to each other by how well their codes agree. For one head:

```math
A = \sigma(X W_\phi), \qquad S = -s \left( T - 2 A \Lambda A^\top \right), \qquad O = \mathrm{softmax}(S) \, X W_V
```

Here $X$ holds the tokens, $\Lambda$ is the diagonal matrix of the learned feature weights $w$, $s$ is `scale`, and $T = A w \mathbf{1}^\top + \mathbf{1} w^\top A^\top$ adds the biases of each pair of tokens. The score $S$ is the negative of a weighted soft Hamming distance.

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
