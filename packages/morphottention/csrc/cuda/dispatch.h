#ifndef MORPHOTTENTION_DISPATCH_H
#define MORPHOTTENTION_DISPATCH_H

#include <torch/torch.h>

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
 * @return {out, lse}: output [B, N, D] and the fp32 log2 softmax denominators [B * H, N]
 * @throws c10::Error if a device, type, layout or shape does not match
 * @see morpho_forward
 */
std::vector<torch::Tensor> forward(const torch::Tensor& X, const torch::Tensor& W_phi, const torch::Tensor& gate_q,
                                   const torch::Tensor& gate_k, const torch::Tensor& W_V, int64_t H, int64_t cube_m,
                                   double scale, bool causal);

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
 * @return {dX, dW_phi, d_gate_q, d_gate_k, dW_V} in fp16, shaped like the inputs
 * @throws c10::Error if a device, type, layout or shape does not match
 * @see morpho_backward
 */
std::vector<torch::Tensor> backward(const torch::Tensor& grad_out, const torch::Tensor& X, const torch::Tensor& W_phi,
                                    const torch::Tensor& gate_q, const torch::Tensor& gate_k, const torch::Tensor& W_V,
                                    const torch::Tensor& out, const torch::Tensor& lse, int64_t H, int64_t cube_m,
                                    double scale, bool causal);

/**
 * Validates the inputs, allocates the outputs and runs the forward kernel on the current stream.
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
 * @return {out, lse}: output [B, N, D] and the fp32 log2 softmax denominators [B * H, N]
 * @throws c10::Error if a device, type, layout or shape does not match
 * @see attention_forward_kernel_launcher
 */
std::vector<torch::Tensor> morpho_forward(const torch::Tensor& X, const torch::Tensor& W_phi,
                                          const torch::Tensor& gate_q, const torch::Tensor& gate_k,
                                          const torch::Tensor& W_V, int64_t H, int64_t cube_m, double scale,
                                          bool causal);

/**
 * Validates the inputs, allocates zeroed gradients and runs the backward kernel on the current stream.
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
 * @return {dX, dW_phi, d_gate_q, d_gate_k, dW_V} in fp16, shaped like the inputs
 * @throws c10::Error if a device, type, layout or shape does not match
 * @see attention_backward_kernel_launcher
 */
std::vector<torch::Tensor> morpho_backward(const torch::Tensor& grad_out, const torch::Tensor& X,
                                           const torch::Tensor& W_phi, const torch::Tensor& gate_q,
                                           const torch::Tensor& gate_k, const torch::Tensor& W_V,
                                           const torch::Tensor& out, const torch::Tensor& lse, int64_t H,
                                           int64_t cube_m, double scale, bool causal);

#endif // MORPHOTTENTION_DISPATCH_H
