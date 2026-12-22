#include "attention.cuh"

#include <cuda/dispatch.h>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

using torch::headeronly::ScalarType;

/**
 * Checks that the tensor t is on the CUDA device with the given index, fp16 and contiguous, as the kernels expect.
 * Throws std::runtime_error otherwise, with name as the argument name in the message.
 */
auto check = [](const Tensor& t, const char* name, const int device) {
    STD_TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    STD_TORCH_CHECK(t.get_device_index() == device, name, " is on cuda:", t.get_device_index(),
                    " but X is on cuda:", device);
    STD_TORCH_CHECK(t.scalar_type() == ScalarType::Half, name, " must be float16");
    STD_TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
};

/**
 * Stream that PyTorch currently uses on a device.
 *
 * @param device index of the CUDA device
 * @return the CUDA stream, owned by PyTorch
 * @throws std::runtime_error if PyTorch cannot provide the stream
 */
static cudaStream_t current_stream(const int device) {
    return static_cast<cudaStream_t>(torch::stable::accelerator::getCurrentStream(device).nativeHandle());
}

/**
 * Checks that the key projection is given for the separate score and only for it, and that it has the right form.
 *
 * @param W_k    key projection [D, H * cube_m], if there is one
 * @param score  score to use, a value of morph::ScoreKind
 * @param D      model dimension
 * @param H      number of heads
 * @param cube_m cube width per head
 * @param device index of the CUDA device that holds the tokens
 * @throws std::runtime_error if W_k does not fit the score, or its device, type, layout or shape does not match
 */
static void check_key_projection(const std::optional<Tensor>& W_k, const int64_t score, const int64_t D,
                                 const int64_t H, const int64_t cube_m, const int device) {
    const bool separate = static_cast<morph::ScoreKind>(score) == morph::ScoreKind::Separate;
    STD_TORCH_CHECK(W_k.has_value() == separate, "W_k must be given for the separate score, and only for it");
    if (W_k.has_value()) {
        check(*W_k, "W_k", device);
        STD_TORCH_CHECK(W_k->dim() == 2 && W_k->size(0) == D && W_k->size(1) == H * cube_m,
                        "W_k must be [D, H*cube_m]");
    }
}

/**
 * Checks that the head scales are only given for the Jaccard scores, and that they have the right form.
 *
 * @param scales scale of each head [H], if there are any
 * @param score  score to use, a value of morph::ScoreKind
 * @param H      number of heads
 * @param device index of the CUDA device that holds the tokens
 * @throws std::runtime_error if scales does not fit the score, or its device, type, layout or shape does not match
 */
static void check_scales(const std::optional<Tensor>& scales, const int64_t score, const int64_t H, const int device) {
    if (scales.has_value()) {
        const auto kind = static_cast<morph::ScoreKind>(score);
        STD_TORCH_CHECK(kind == morph::ScoreKind::ProductJaccard || kind == morph::ScoreKind::MinMaxJaccard,
                        "scales can only be given for the Jaccard scores");
        STD_TORCH_CHECK(scales->is_cuda() && scales->get_device_index() == device,
                        "scales must be on the same CUDA device as X");
        STD_TORCH_CHECK(scales->scalar_type() == ScalarType::Float, "scales must be float32");
        STD_TORCH_CHECK(scales->is_contiguous(), "scales must be contiguous");
        STD_TORCH_CHECK(scales->dim() == 1 && scales->size(0) == H, "scales must be [H]");
    }
}

std::vector<Tensor> morpho_forward(const Tensor& X, const Tensor& W_phi, const Tensor& gate_q, const Tensor& gate_k,
                                   const Tensor& W_V, const int64_t H, const int64_t cube_m, const double scale,
                                   const bool causal, const int64_t score, const std::optional<Tensor>& W_k,
                                   const std::optional<Tensor>& scales, const bool mask_diag) {
    const int device = X.get_device_index();
    check(X, "X", device);
    check(W_phi, "W_phi", device);
    check(gate_q, "gate_q", device);
    check(gate_k, "gate_k", device);
    check(W_V, "W_V", device);

    STD_TORCH_CHECK(X.dim() == 3, "X must be [B, N, D]");
    const int64_t B = X.size(0);
    const int64_t N = X.size(1);
    const int64_t D = X.size(2);

    STD_TORCH_CHECK(H > 0 && D % H == 0, "D must be divisible by H");
    const int64_t head_dim_v = D / H;

    STD_TORCH_CHECK(W_phi.dim() == 2 && W_phi.size(0) == D && W_phi.size(1) == H * cube_m,
                    "W_phi must be [D, H*cube_m]");
    STD_TORCH_CHECK(W_V.dim() == 2 && W_V.size(0) == D && W_V.size(1) == H * head_dim_v,
                    "W_V must be [D, H*head_dim_v]");
    STD_TORCH_CHECK(gate_q.dim() == 2 && gate_q.size(0) == H && gate_q.size(1) == cube_m, "gate_q must be [H, cube_m]");
    STD_TORCH_CHECK(gate_k.dim() == 2 && gate_k.size(0) == H && gate_k.size(1) == cube_m, "gate_k must be [H, cube_m]");
    check_key_projection(W_k, score, D, H, cube_m, device);
    check_scales(scales, score, H, device);
    const Tensor& W_key = W_k.has_value() ? *W_k : W_phi;

    auto out = torch::stable::empty_like(X);
    auto lse = torch::stable::new_empty(X, {B * H, N}, ScalarType::Float);

    // The launcher uses the current device, which need not be the one that holds the tensors.
    const torch::stable::accelerator::DeviceGuard device_guard(device);

    attention_forward_kernel_launcher(
        static_cast<const __half*>(X.const_data_ptr()), static_cast<const __half*>(W_phi.const_data_ptr()),
        static_cast<const __half*>(W_key.const_data_ptr()), static_cast<const __half*>(gate_q.const_data_ptr()),
        static_cast<const __half*>(gate_k.const_data_ptr()), static_cast<const __half*>(W_V.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()), lse.mutable_data_ptr<float>(), static_cast<int>(B),
        static_cast<int>(N), static_cast<int>(D), static_cast<int>(H), static_cast<int>(cube_m),
        static_cast<int>(head_dim_v), static_cast<float>(scale),
        scales.has_value() ? scales->const_data_ptr<float>() : nullptr, causal, mask_diag,
        static_cast<morph::ScoreKind>(score), current_stream(device));

    return {out, lse};
}

std::vector<Tensor> morpho_backward(const Tensor& grad_out, const Tensor& X, const Tensor& W_phi, const Tensor& gate_q,
                                    const Tensor& gate_k, const Tensor& W_V, const Tensor& out, const Tensor& lse,
                                    const int64_t H, const int64_t cube_m, const double scale, const bool causal,
                                    const int64_t score, const std::optional<Tensor>& W_k,
                                    const std::optional<Tensor>& scales, const bool mask_diag) {
    const int device = X.get_device_index();
    check(grad_out, "grad_out", device);
    check(X, "X", device);
    check(W_phi, "W_phi", device);
    check(gate_q, "gate_q", device);
    check(gate_k, "gate_k", device);
    check(W_V, "W_V", device);
    check(out, "out", device);
    STD_TORCH_CHECK(lse.is_cuda(), "lse must be a CUDA tensor");
    STD_TORCH_CHECK(lse.get_device_index() == device, "lse must be on the same device as X");
    STD_TORCH_CHECK(lse.scalar_type() == ScalarType::Float, "lse must be float32");
    STD_TORCH_CHECK(lse.is_contiguous(), "lse must be contiguous");

    STD_TORCH_CHECK(X.dim() == 3, "X must be [B, N, D]");
    const int64_t B = X.size(0);
    const int64_t N = X.size(1);
    const int64_t D = X.size(2);

    STD_TORCH_CHECK(H > 0 && D % H == 0, "D must be divisible by H");
    const int64_t head_dim_v = D / H;

    STD_TORCH_CHECK(grad_out.sizes() == X.sizes(), "grad_out must match X shape [B, N, D]");
    STD_TORCH_CHECK(out.sizes() == X.sizes(), "out must match X shape [B, N, D]");
    STD_TORCH_CHECK(W_phi.dim() == 2 && W_phi.size(0) == D && W_phi.size(1) == H * cube_m,
                    "W_phi must be [D, H*cube_m]");
    STD_TORCH_CHECK(W_V.dim() == 2 && W_V.size(0) == D && W_V.size(1) == H * head_dim_v,
                    "W_V must be [D, H*head_dim_v]");
    STD_TORCH_CHECK(gate_q.dim() == 2 && gate_q.size(0) == H && gate_q.size(1) == cube_m, "gate_q must be [H, cube_m]");
    STD_TORCH_CHECK(gate_k.dim() == 2 && gate_k.size(0) == H && gate_k.size(1) == cube_m, "gate_k must be [H, cube_m]");
    check_key_projection(W_k, score, D, H, cube_m, device);
    check_scales(scales, score, H, device);
    const Tensor& W_key = W_k.has_value() ? *W_k : W_phi;
    STD_TORCH_CHECK(lse.dim() == 2 && lse.size(0) == B * H && lse.size(1) == N, "lse must be [B*H, N]");

    // Zeroed, and fp32 because the kernel adds many small terms with atomics.
    auto dX = torch::stable::new_zeros(X, X.sizes(), ScalarType::Float);
    auto dW_phi = torch::stable::new_zeros(W_phi, W_phi.sizes(), ScalarType::Float);
    auto dW_k = W_k.has_value() ? torch::stable::new_zeros(*W_k, W_k->sizes(), ScalarType::Float) : dW_phi;
    auto d_gate_q = torch::stable::new_zeros(gate_q, gate_q.sizes(), ScalarType::Float);
    auto d_gate_k = torch::stable::new_zeros(gate_k, gate_k.sizes(), ScalarType::Float);
    auto dW_V = torch::stable::new_zeros(W_V, W_V.sizes(), ScalarType::Float);
    std::optional<Tensor> d_scales;
    if (scales.has_value()) {
        d_scales = torch::stable::new_zeros(*scales, scales->sizes(), ScalarType::Float);
    }

    // The launcher uses the current device, which need not be the one that holds the tensors.
    const torch::stable::accelerator::DeviceGuard device_guard(device);

    attention_backward_kernel_launcher(
        static_cast<const __half*>(grad_out.const_data_ptr()), static_cast<const __half*>(X.const_data_ptr()),
        static_cast<const __half*>(W_phi.const_data_ptr()), static_cast<const __half*>(W_key.const_data_ptr()),
        static_cast<const __half*>(gate_q.const_data_ptr()), static_cast<const __half*>(gate_k.const_data_ptr()),
        static_cast<const __half*>(W_V.const_data_ptr()), static_cast<const __half*>(out.const_data_ptr()),
        lse.const_data_ptr<float>(), dX.mutable_data_ptr<float>(), dW_phi.mutable_data_ptr<float>(),
        dW_k.mutable_data_ptr<float>(), d_gate_q.mutable_data_ptr<float>(), d_gate_k.mutable_data_ptr<float>(),
        dW_V.mutable_data_ptr<float>(), d_scales.has_value() ? d_scales->mutable_data_ptr<float>() : nullptr,
        static_cast<int>(B), static_cast<int>(N), static_cast<int>(D), static_cast<int>(H), static_cast<int>(cube_m),
        static_cast<int>(head_dim_v), static_cast<float>(scale),
        scales.has_value() ? scales->const_data_ptr<float>() : nullptr, causal, mask_diag,
        static_cast<morph::ScoreKind>(score), current_stream(device));

    std::vector<Tensor> grads = {torch::stable::to(dX, ScalarType::Half), torch::stable::to(dW_phi, ScalarType::Half),
                                 torch::stable::to(d_gate_q, ScalarType::Half),
                                 torch::stable::to(d_gate_k, ScalarType::Half),
                                 torch::stable::to(dW_V, ScalarType::Half)};
    if (W_k.has_value()) {
        grads.push_back(torch::stable::to(dW_k, ScalarType::Half));
    }
    if (d_scales.has_value()) {
        grads.push_back(*d_scales);
    }
    return grads;
}
