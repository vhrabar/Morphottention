# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/vhrabar/morphottention/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/vhrabar/morphottention/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/vhrabar/morphottention/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/vhrabar/morphottention/releases/tag/v0.1.0
