# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Kernels for a cube and values per head of 16/16, 32/32 and 64/48, which were padded to 64/64 before. Training steps are about 5 to 8 times faster for heads of 16, 2 to 3 times for heads of 32 and 1.2 to 1.7 times for heads of 48.

### Changed

- The kernels project every token once instead of once per query tile. A forward and backward pass is about 1.5 to 8 times faster, most on long sequences and with `cube_m` above 64, but uses double the memory.
- The tensor core products reuse their inputs and tokens are copied 16 bytes at a time, which makes a forward and backward pass up to 25% faster again.
- The 64/64 kernels use smaller tiles for short sequences that would leave at least half of the last tile empty, such as 65 tokens (64 patches + CLS).
- The projection gradients split the tokens over more blocks, which makes the backward pass faster for batches of more than 256 tokens in total.
- The backward kernels finish the key gradient once instead of once per query tile. Training steps take up to about a third less time, most on long sequences and with `cube_m` above 64,while usiong 20% more memory.

## [0.4.0] - 2026-12-22

### Added

- `score` argument on `MorphoAttention`, `morpho_attention` and the operators, to choose the attention score. `soft_hamming`, the score used so far, is the default.
- `shared` score: a dot product where queries and keys share the `W_phi` projection.
- `separate` score: a dot product with separate query and key projections. The key projection is the new `W_k` parameter of `MorphoAttention`, and the new `W_k` argument of `morpho_attention` and the operators.
- `product_jaccard` score: a weighted Jaccard similarity with positive feature weights and a learned scale per head, the new `log_scale` parameter of `MorphoAttention` and `scales` argument of `morpho_attention` and the operators.
- `weighted_l1` score: the negative weighted L1 distance with positive feature weights.
- `minmax_jaccard` score: a weighted Jaccard similarity built from minima and maxima, with positive feature weights and a learned scale per head like `product_jaccard`.
- Any `cube_m` and any number of values per head from 1 to 128 in `MorphoAttention` and `morpho_attention`. There are kernels for 64/64, 128/64 and 128/128, and other sizes are padded to the next one.
- Kernels for compute capability 8.0 and 8.6 in the wheels, except on Windows arm64.
- PTX in the wheels, so that the driver can compile the kernels for other GPUs.

### Changed

- `mask_diag` runtime argument for token self-attending instead of the compile-time flag

### Fixed

- `causal=True` is no longer overrriden by the compile time option.
- `MorphoAttention` and `morpho_attention` accept `float32` weights and inputs, so models can train with a `GradScaler`. The default is still `float16`.

## [0.3.1] - 2026-12-21

### Fixed

- The Docker image builds again: `THIRD_PARTY_NOTICES` is copied into it, which the package build requires.

## [0.3.0] - 2026-12-20

### Added

- Windows arm64 wheels, for torch 2.14 or newer from NVIDIA's package index.
- Kernels for compute capability 8.9 (Ada Lovelace) in the wheels.

### Changed

- Shared memory no longer grows with the model dimension: tokens pass through in fixed-size chunks, and tiles that are never live together share storage. The kernels and launchers use one layout, checked against the budget at compile time.
- Blocks use 512 threads instead of 128.
- The extension uses the stable libtorch API and no longer depends on the Python version, so one wheel per platform covers every supported Python and torch 2.13 or newer.

### Fixed

- The backward kernel needed more shared memory than consumer Blackwell GPUs allow at any model dimension, and the forward kernel did above 256.
- The backward kernel dropped the gradients that flow through the queries.
- Gradients are accumulated in fp32 instead of fp16.
- The shared memory limit is set on every device, not only the first one used.
- The kernels run on the device that holds the tensors instead of the current device, and inputs on different devices are rejected.

## [0.2.1] - 2026-07-03

### Added

- Build configuration and workflow for the Hugging Face Kernel Hub.

### Changed

- The CUDA kernels are registered as Torch operators instead of a pybind11 module.

## [0.2.0] - 2026-07-01

### Added

- **Backward pass `MorphoAttention` is now fully differentiable.** A fused CUDA backward kernel computes gradients for all inputs (`x`, `W_phi`,`gate_q`, `gate_k`, `W_V`), wired into autograd via`MorphoAttentionFunction`.
  - Backward pass signature and autograd wiring.
  - Shared-memory carve-out and data load/store paths for the backward kernel.
  - Central K/V loop ported from the forward pass with on-the-fly LSE recompute
    (no saved attention matrix).
  - Backward `Phi` projection GEMM.
  - Stage-1 and stage-2 gradient computation with the full SMEM carve and
    scratch layout.
- **Matmul kernels:** runtime-dynamic (`RT-dyn`) matmul and transpose support for `frag_a`, backing the backward GEMMs.

### Fixed

- Corrected the CUDA toolkit version in the build configuration.

## [0.1.0] - 2026-06-29

### Added

- Initial release: Mathematical Morphology-based self-attention module for PyTorch with a Flash-style fused CUDA forward kernel, exposed through the MorphoAttention` module and `morpho_attention` functional entry point.

[Unreleased]: https://github.com/vhrabar/morphottention/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/vhrabar/morphottention/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/vhrabar/morphottention/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/vhrabar/morphottention/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/vhrabar/morphottention/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/vhrabar/morphottention/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/vhrabar/morphottention/releases/tag/v0.1.0
