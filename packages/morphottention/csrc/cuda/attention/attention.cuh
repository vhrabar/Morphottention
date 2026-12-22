#ifndef MORPHOTTENTION_ATTENTION_CUH
#define MORPHOTTENTION_ATTENTION_CUH

#include "score_kind.h"

#include <cuda_runtime.h>

#include <cuda_fp16.h>

#ifdef __CUDACC__
#include <cuda/sm120/matmul.cuh>
#include <cuda/sm120/project.cuh>
#include <cuda/sm120/smem.cuh>
#include <cuda/utils/declarations.cuh>
#include <cuda/utils/smem.cuh>
#include <cuda/utils/utils.cuh>

#include <torch/csrc/stable/macros.h>
#include <torch/headeronly/util/Exception.h>

/** Helpers for the architecture being compiled. All of them use the sm_120 version for now. */
namespace arch {
#if __CUDA_ARCH__ == 1200
namespace impl = sm120;
#else
namespace impl = sm120;
#endif
} // namespace arch
#endif // __CUDACC__

/**
 * Checks the arguments and launches the forward kernel.
 *
 * @param X          tokens [B, N, D]
 * @param W_phi      query projection [D, H * cube_m]
 * @param W_k        key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param W_V        value projection [D, H * head_dim_v]
 * @param out        output [B, N, D]
 * @param lse        log2 of the softmax denominators [B * H, N]
 * @param B          batch size
 * @param N          sequence length
 * @param D          model dimension
 * @param H          number of heads
 * @param cube_m     cube width per head, must match the build
 * @param head_dim_v value width per head, must match the build
 * @param scale      softmax scale
 * @param scales     scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal     whether a token only attends to itself and earlier tokens
 * @param mask_diag  whether a token is kept from attending to itself
 * @param score      score to use
 * @param stream     stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if the device has too little shared memory
 */
void attention_forward_kernel_launcher(const __half* X, const __half* W_phi, const __half* W_k, const __half* gate_q,
                                       const __half* gate_k, const __half* W_V, __half* out, float* lse, const int B,
                                       const int N, const int D, const int H, const int cube_m, const int head_dim_v,
                                       const float scale, const float* scales, const bool causal, const bool mask_diag,
                                       const morph::ScoreKind score, cudaStream_t stream);

/**
 * Checks the arguments and launches the backward kernel.
 *
 * @param grad_out   gradient of the output [B, N, D]
 * @param X          tokens [B, N, D]
 * @param W_phi      query projection [D, H * cube_m]
 * @param W_k        key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param W_V        value projection [D, H * head_dim_v]
 * @param out        output of the forward kernel [B, N, D]
 * @param lse        denominators of the forward kernel [B * H, N]
 * @param dX         token gradient, zeroed by the caller [B, N, D]
 * @param dW_phi     gradient of W_phi, zeroed by the caller [D, H * cube_m]
 * @param dW_k       gradient of W_k, zeroed by the caller [D, H * cube_m], dW_phi itself when W_k is W_phi
 * @param d_gate_q   gradient of gate_q, zeroed by the caller [H, cube_m]
 * @param d_gate_k   gradient of gate_k, zeroed by the caller [H, cube_m]
 * @param dW_V       gradient of W_V, zeroed by the caller [D, H * head_dim_v]
 * @param d_scales   gradient of scales, zeroed by the caller [H], or nullptr if scales is
 * @param B          batch size
 * @param N          sequence length
 * @param D          model dimension
 * @param H          number of heads
 * @param cube_m     cube width per head, must match the build
 * @param head_dim_v value width per head, must match the build
 * @param scale      softmax scale
 * @param scales     scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal     whether a token only attends to itself and earlier tokens
 * @param mask_diag  whether a token is kept from attending to itself
 * @param score      score to use
 * @param stream     stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if the device has too little shared memory
 */
void attention_backward_kernel_launcher(const __half* grad_out, const __half* X, const __half* W_phi, const __half* W_k,
                                        const __half* gate_q, const __half* gate_k, const __half* W_V,
                                        const __half* out, const float* lse, float* dX, float* dW_phi, float* dW_k,
                                        float* d_gate_q, float* d_gate_k, float* dW_V, float* d_scales, const int B,
                                        const int N, const int D, const int H, const int cube_m, const int head_dim_v,
                                        const float scale, const float* scales, const bool causal, const bool mask_diag,
                                        const morph::ScoreKind score, cudaStream_t stream);

#endif // MORPHOTTENTION_ATTENTION_CUH
