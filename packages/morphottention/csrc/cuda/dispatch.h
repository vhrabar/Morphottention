#ifndef MORPHOTTENTION_DISPATCH_H
#define MORPHOTTENTION_DISPATCH_H

#include <torch/csrc/stable/tensor.h>

#include <cstdint>
#include <optional>
#include <vector>

/** The operators work on stable ABI tensors. */
using torch::stable::Tensor;

/**
 * Forward operator, registered as morphottention::forward.
 *
 * @param X        tokens [B, N, D] on a CUDA device, fp16 and contiguous
 * @param W_phi    cube projection [D, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v] with head_dim_v = D / H
 * @param H        number of heads
 * @param cube_m   cube width per head
 * @param scale    softmax scale
 * @param causal   accepted but ignored, causal masking is set at build time with MORPHO_CAUSAL
 * @param score    score to use, a value of morph::ScoreKind
 * @param W_k      key projection [D, H * cube_m], given for the separate score and only for it
 * @param scales   scale of each head, multiplied by scale [H], fp32, optional and only for the product Jaccard score
 * @return {out, lse}: output [B, N, D] and the fp32 log2 softmax denominators [B * H, N]
 * @throws std::runtime_error if a device, type, layout or shape does not match, the score is unknown,
 *         or W_k or scales does not fit the score
 * @see morpho_forward
 */
std::vector<Tensor> forward(const Tensor& X, const Tensor& W_phi, const Tensor& gate_q, const Tensor& gate_k,
                            const Tensor& W_V, int64_t H, int64_t cube_m, double scale, bool causal, int64_t score,
                            const std::optional<Tensor>& W_k, const std::optional<Tensor>& scales);

/**
 * Backward operator, registered as morphottention::backward.
 *
 * @param grad_out gradient of the output [B, N, D]
 * @param X        tokens [B, N, D] on a CUDA device, fp16 and contiguous
 * @param W_phi    cube projection [D, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v] with head_dim_v = D / H
 * @param out      output of the forward pass [B, N, D]
 * @param lse      fp32 softmax denominators of the forward pass [B * H, N]
 * @param H        number of heads
 * @param cube_m   cube width per head
 * @param scale    softmax scale
 * @param causal   accepted but ignored, causal masking is set at build time with MORPHO_CAUSAL
 * @param score    score to use, a value of morph::ScoreKind
 * @param W_k      key projection [D, H * cube_m], given for the separate score and only for it
 * @param scales   scale of each head, multiplied by scale [H], fp32, optional and only for the product Jaccard score
 * @return {dX, dW_phi, d_gate_q, d_gate_k, dW_V} in fp16, shaped like the inputs, then dW_k if W_k is given
 *         and the fp32 d_scales if scales is given
 * @throws std::runtime_error if a device, type, layout or shape does not match, the score is unknown,
 *         or W_k or scales does not fit the score
 * @see morpho_backward
 */
std::vector<Tensor> backward(const Tensor& grad_out, const Tensor& X, const Tensor& W_phi, const Tensor& gate_q,
                             const Tensor& gate_k, const Tensor& W_V, const Tensor& out, const Tensor& lse, int64_t H,
                             int64_t cube_m, double scale, bool causal, int64_t score, const std::optional<Tensor>& W_k,
                             const std::optional<Tensor>& scales);

/**
 * Validates the inputs, allocates the outputs and runs the forward kernel on the device of X, on its current stream.
 *
 * @param X        tokens [B, N, D] on a CUDA device, fp16 and contiguous
 * @param W_phi    cube projection [D, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v] with head_dim_v = D / H
 * @param H        number of heads
 * @param cube_m   cube width per head
 * @param scale    softmax scale
 * @param causal   accepted but ignored, causal masking is set at build time with MORPHO_CAUSAL
 * @param score    score to use, a value of morph::ScoreKind
 * @param W_k      key projection [D, H * cube_m], given for the separate score and only for it
 * @param scales   scale of each head, multiplied by scale [H], fp32, optional and only for the product Jaccard score
 * @return {out, lse}: output [B, N, D] and the fp32 log2 softmax denominators [B * H, N]
 * @throws std::runtime_error if a device, type, layout or shape does not match, the score is unknown,
 *         or W_k or scales does not fit the score
 * @see attention_forward_kernel_launcher
 */
std::vector<Tensor> morpho_forward(const Tensor& X, const Tensor& W_phi, const Tensor& gate_q, const Tensor& gate_k,
                                   const Tensor& W_V, int64_t H, int64_t cube_m, double scale, bool causal,
                                   int64_t score, const std::optional<Tensor>& W_k,
                                   const std::optional<Tensor>& scales);

/**
 * Validates the inputs, allocates zeroed gradients and runs the backward kernel on the device of X, on its
 * current stream.
 *
 * @param grad_out gradient of the output [B, N, D]
 * @param X        tokens [B, N, D] on a CUDA device, fp16 and contiguous
 * @param W_phi    cube projection [D, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v] with head_dim_v = D / H
 * @param out      output of the forward pass [B, N, D]
 * @param lse      fp32 softmax denominators of the forward pass [B * H, N]
 * @param H        number of heads
 * @param cube_m   cube width per head
 * @param scale    softmax scale
 * @param causal   accepted but ignored, causal masking is set at build time with MORPHO_CAUSAL
 * @param score    score to use, a value of morph::ScoreKind
 * @param W_k      key projection [D, H * cube_m], given for the separate score and only for it
 * @param scales   scale of each head, multiplied by scale [H], fp32, optional and only for the product Jaccard score
 * @return {dX, dW_phi, d_gate_q, d_gate_k, dW_V} in fp16, shaped like the inputs, then dW_k if W_k is given
 *         and the fp32 d_scales if scales is given
 * @throws std::runtime_error if a device, type, layout or shape does not match, the score is unknown,
 *         or W_k or scales does not fit the score
 * @see attention_backward_kernel_launcher
 */
std::vector<Tensor> morpho_backward(const Tensor& grad_out, const Tensor& X, const Tensor& W_phi, const Tensor& gate_q,
                                    const Tensor& gate_k, const Tensor& W_V, const Tensor& out, const Tensor& lse,
                                    int64_t H, int64_t cube_m, double scale, bool causal, int64_t score,
                                    const std::optional<Tensor>& W_k, const std::optional<Tensor>& scales);

#endif // MORPHOTTENTION_DISPATCH_H
