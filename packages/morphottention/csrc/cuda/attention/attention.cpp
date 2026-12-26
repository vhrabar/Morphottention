#include "attention.cuh"

#include "key_codes.cuh"
#include "projection.cuh"

#include <cuda/dispatch.h>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <cstdint>

using torch::headeronly::ScalarType;

/**
 * Checks that the tensor t is on the CUDA device with the given index, fp16 and contiguous, as the kernels expect.
 * Throws std::runtime_error otherwise, with name as the argument name in the message.
 */
static auto check = [](const Tensor& t, const char* name, const int device) {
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

/**
 * Tensor that starts at a multiple of 16 bytes, which the kernels need to load 8 values at once.
 *
 * @param t contiguous tensor
 * @return t itself, or a copy if t is a view that starts in between
 */
static Tensor aligned(const Tensor& t) {
    return reinterpret_cast<std::uintptr_t>(t.const_data_ptr()) % 16 == 0 ? t : torch::stable::clone(t);
}

/**
 * Projects every token once, X @ W.
 *
 * @param X      tokens [B, N, D]
 * @param W      projection [D, width]
 * @param stream stream to launch on
 * @return the projected tokens [B, N, width], fp16
 */
static Tensor project(const Tensor& X, const Tensor& W, cudaStream_t stream) {
    auto Y = torch::stable::new_empty(X, {X.size(0), X.size(1), W.size(1)}, ScalarType::Half);
    projection_forward_launcher(static_cast<const __half*>(X.const_data_ptr()),
                                static_cast<const __half*>(W.const_data_ptr()),
                                static_cast<__half*>(Y.mutable_data_ptr()), static_cast<int>(X.size(0) * X.size(1)),
                                static_cast<int>(X.size(2)), static_cast<int>(W.size(1)), stream);
    return Y;
}

/**
 * Backward of project.
 *
 * @param X      tokens [B, N, D]
 * @param W      projection [D, width]
 * @param dY     gradient of the projected tokens [B, N, width], fp32
 * @param dX     token gradient, added to [B, N, D], fp32
 * @param dW     gradient of W, added to [D, width], fp32
 * @param stream stream to launch on
 */
static void project_backward(const Tensor& X, const Tensor& W, const Tensor& dY, Tensor& dX, Tensor& dW,
                             cudaStream_t stream) {
    projection_backward_launcher(
        static_cast<const __half*>(X.const_data_ptr()), static_cast<const __half*>(W.const_data_ptr()),
        dY.const_data_ptr<float>(), dX.mutable_data_ptr<float>(), dW.mutable_data_ptr<float>(),
        static_cast<int>(X.size(0) * X.size(1)), static_cast<int>(X.size(2)), static_cast<int>(W.size(1)), stream);
}

namespace {
/** Gated codes and biases of all keys. */
struct KeyCodes {
    Tensor codes; /**< codes [B, N, H * cube_m], fp16 */
    Tensor bias;  /**< biases [B * H, N], fp32 */
};
} // namespace

/**
 * Computes the codes and biases of all keys once.
 *
 * @param Z_k        projected keys [B, N, H * cube_m]
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param head_dim_v value width per head
 * @param score      score to use
 * @param stream     stream to launch on
 * @return the codes and biases
 */
static KeyCodes key_codes(const Tensor& Z_k, const Tensor& gate_q, const Tensor& gate_k, const int64_t head_dim_v,
                          const morph::ScoreKind score, cudaStream_t stream) {
    const int64_t B = Z_k.size(0);
    const int64_t N = Z_k.size(1);
    const int64_t H = gate_k.size(0);
    KeyCodes keys{.codes = torch::stable::empty_like(Z_k),
                  .bias = torch::stable::new_empty(Z_k, {B * H, N}, ScalarType::Float)};
    key_codes_launcher(
        static_cast<const __half*>(Z_k.const_data_ptr()), static_cast<const __half*>(gate_q.const_data_ptr()),
        static_cast<const __half*>(gate_k.const_data_ptr()), static_cast<__half*>(keys.codes.mutable_data_ptr()),
        keys.bias.mutable_data_ptr<float>(), static_cast<int>(B), static_cast<int>(N), static_cast<int>(H),
        static_cast<int>(gate_k.size(1)), static_cast<int>(head_dim_v), score, stream);
    return keys;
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

    auto out = torch::stable::empty_like(X);
    auto lse = torch::stable::new_empty(X, {B * H, N}, ScalarType::Float);

    // The launcher uses the current device, which need not be the one that holds the tensors.
    const torch::stable::accelerator::DeviceGuard device_guard(device);

    // The projections rely on the sizes too, so this comes first.
    check_kernel(static_cast<morph::ScoreKind>(score), static_cast<int>(cube_m), static_cast<int>(head_dim_v));
    cudaStream_t stream = current_stream(device);

    // Projected once per token
    const Tensor X_a = aligned(X);
    const Tensor Z_q = project(X_a, aligned(W_phi), stream);
    const Tensor Z_k = W_k.has_value() ? project(X_a, aligned(*W_k), stream) : Z_q;
    const Tensor V = project(X_a, aligned(W_V), stream);
    const KeyCodes keys = key_codes(Z_k, gate_q, gate_k, head_dim_v, static_cast<morph::ScoreKind>(score), stream);

    attention_forward_kernel_launcher(
        static_cast<const __half*>(Z_q.const_data_ptr()), static_cast<const __half*>(keys.codes.const_data_ptr()),
        keys.bias.const_data_ptr<float>(), static_cast<const __half*>(V.const_data_ptr()),
        static_cast<const __half*>(gate_q.const_data_ptr()), static_cast<const __half*>(gate_k.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()), lse.mutable_data_ptr<float>(), static_cast<int>(B),
        static_cast<int>(N), static_cast<int>(D), static_cast<int>(H), static_cast<int>(cube_m),
        static_cast<int>(head_dim_v), static_cast<float>(scale),
        scales.has_value() ? scales->const_data_ptr<float>() : nullptr, causal, mask_diag,
        static_cast<morph::ScoreKind>(score), stream);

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
    STD_TORCH_CHECK(lse.dim() == 2 && lse.size(0) == B * H && lse.size(1) == N, "lse must be [B*H, N]");

    // Zeroed, and fp32 because the kernels add many small terms.
    auto dX = torch::stable::new_zeros(X, X.sizes(), ScalarType::Float);
    auto dW_phi = torch::stable::new_zeros(W_phi, W_phi.sizes(), ScalarType::Float);
    auto d_gate_q = torch::stable::new_zeros(gate_q, gate_q.sizes(), ScalarType::Float);
    auto d_gate_k = torch::stable::new_zeros(gate_k, gate_k.sizes(), ScalarType::Float);
    auto dW_V = torch::stable::new_zeros(W_V, W_V.sizes(), ScalarType::Float);
    std::optional<Tensor> d_scales;
    if (scales.has_value()) {
        d_scales = torch::stable::new_zeros(*scales, scales->sizes(), ScalarType::Float);
    }

    // The launcher uses the current device, which need not be the one that holds the tensors.
    const torch::stable::accelerator::DeviceGuard device_guard(device);

    check_kernel(static_cast<morph::ScoreKind>(score), static_cast<int>(cube_m), static_cast<int>(head_dim_v));
    cudaStream_t stream = current_stream(device);

    // Projected once per token
    const Tensor X_a = aligned(X);
    const Tensor Z_q = project(X_a, aligned(W_phi), stream);
    const Tensor Z_k = W_k.has_value() ? project(X_a, aligned(*W_k), stream) : Z_q;
    const Tensor V = project(X_a, aligned(W_V), stream);
    const KeyCodes keys = key_codes(Z_k, gate_q, gate_k, head_dim_v, static_cast<morph::ScoreKind>(score), stream);

    auto dZ_q = torch::stable::new_zeros(Z_q, Z_q.sizes(), ScalarType::Float);
    auto dZ_k = W_k.has_value() ? torch::stable::new_zeros(Z_k, Z_k.sizes(), ScalarType::Float) : dZ_q;
    auto dK = torch::stable::new_zeros(keys.codes, keys.codes.sizes(), ScalarType::Float);
    auto dK_bias = torch::stable::new_zeros(keys.bias, keys.bias.sizes(), ScalarType::Float);
    auto dV = torch::stable::new_zeros(V, V.sizes(), ScalarType::Float);

    attention_backward_kernel_launcher(
        static_cast<const __half*>(grad_out.const_data_ptr()), static_cast<const __half*>(Z_q.const_data_ptr()),
        static_cast<const __half*>(keys.codes.const_data_ptr()), keys.bias.const_data_ptr<float>(),
        static_cast<const __half*>(V.const_data_ptr()), static_cast<const __half*>(gate_q.const_data_ptr()),
        static_cast<const __half*>(gate_k.const_data_ptr()), static_cast<const __half*>(out.const_data_ptr()),
        lse.const_data_ptr<float>(), dZ_q.mutable_data_ptr<float>(), dK.mutable_data_ptr<float>(),
        dK_bias.mutable_data_ptr<float>(), dV.mutable_data_ptr<float>(), d_gate_q.mutable_data_ptr<float>(),
        d_gate_k.mutable_data_ptr<float>(), d_scales.has_value() ? d_scales->mutable_data_ptr<float>() : nullptr,
        static_cast<int>(B), static_cast<int>(N), static_cast<int>(D), static_cast<int>(H), static_cast<int>(cube_m),
        static_cast<int>(head_dim_v), static_cast<float>(scale),
        scales.has_value() ? scales->const_data_ptr<float>() : nullptr, causal, mask_diag,
        static_cast<morph::ScoreKind>(score), stream);

    // The key gradient is finished once, after all query tiles have been added up.
    key_codes_backward_launcher(
        static_cast<const __half*>(Z_k.const_data_ptr()), static_cast<const __half*>(gate_q.const_data_ptr()),
        static_cast<const __half*>(gate_k.const_data_ptr()), dK.const_data_ptr<float>(),
        dK_bias.const_data_ptr<float>(), dZ_k.mutable_data_ptr<float>(), d_gate_q.mutable_data_ptr<float>(),
        d_gate_k.mutable_data_ptr<float>(), static_cast<int>(B), static_cast<int>(N), static_cast<int>(H),
        static_cast<int>(cube_m), static_cast<int>(head_dim_v), static_cast<morph::ScoreKind>(score), stream);

    std::optional<Tensor> dW_k;
    project_backward(X_a, aligned(W_phi), dZ_q, dX, dW_phi, stream);
    if (W_k.has_value()) {
        dW_k = torch::stable::new_zeros(*W_k, W_k->sizes(), ScalarType::Float);
        project_backward(X_a, aligned(*W_k), dZ_k, dX, *dW_k, stream);
    }
    project_backward(X_a, aligned(W_V), dV, dX, dW_V, stream);

    std::vector<Tensor> grads = {torch::stable::to(dX, ScalarType::Half), torch::stable::to(dW_phi, ScalarType::Half),
                                 torch::stable::to(d_gate_q, ScalarType::Half),
                                 torch::stable::to(d_gate_k, ScalarType::Half),
                                 torch::stable::to(dW_V, ScalarType::Half)};
    if (dW_k.has_value()) {
        grads.push_back(torch::stable::to(*dW_k, ScalarType::Half));
    }
    if (d_scales.has_value()) {
        grads.push_back(*d_scales);
    }
    return grads;
}
