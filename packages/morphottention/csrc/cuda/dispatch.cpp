#include "dispatch.h"

#include <torch/headeronly/util/Exception.h>

std::vector<Tensor> forward(const Tensor& X, const Tensor& W_phi, const Tensor& gate_q, const Tensor& gate_k,
                            const Tensor& W_V, const int64_t H, const int64_t cube_m, const double scale,
                            const bool causal, const int64_t score, const std::optional<Tensor>& W_k,
                            const std::optional<Tensor>& scales, const bool mask_diag) {
    return morpho_forward(X, W_phi, gate_q, gate_k, W_V, H, cube_m, scale, causal, score, W_k, scales, mask_diag);
}

std::vector<Tensor> backward(const Tensor& grad_out, const Tensor& X, const Tensor& W_phi, const Tensor& gate_q,
                             const Tensor& gate_k, const Tensor& W_V, const Tensor& out, const Tensor& lse,
                             const int64_t H, const int64_t cube_m, const double scale, const bool causal,
                             const int64_t score, const std::optional<Tensor>& W_k, const std::optional<Tensor>& scales,
                             const bool mask_diag) {
    STD_TORCH_CHECK(grad_out.is_cuda() && X.is_cuda(), "Gradient output and X must be a CUDA tensors");

    return morpho_backward(grad_out, X, W_phi, gate_q, gate_k, W_V, out, lse, H, cube_m, scale, causal, score, W_k,
                           scales, mask_diag);
}
