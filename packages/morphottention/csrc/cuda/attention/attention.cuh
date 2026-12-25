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
 * Checks that there is a kernel for a score and its sizes.
 *
 * @param score      score to use
 * @param cube_m     cube width per head
 * @param head_dim_v value width per head
 * @throws std::runtime_error on an unknown score or if there is no kernel for the sizes
 */
void check_kernel(const morph::ScoreKind score, const int cube_m, const int head_dim_v);

/**
 * Checks the arguments and launches the forward kernel.
 *
 * @param Z_q        projected queries X @ W_phi [B, N, H * cube_m]
 * @param K          key codes of key_codes_launcher, aligned to 16 bytes [B, N, H * cube_m]
 * @param K_bias     key biases of key_codes_launcher [B * H, N]
 * @param V          values X @ W_V [B, N, D]
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param out        output [B, N, D]
 * @param lse        log2 of the softmax denominators [B * H, N]
 * @param B          batch size
 * @param N          sequence length
 * @param D          model dimension
 * @param H          number of heads
 * @param cube_m     cube width per head, a size that check_kernel accepts
 * @param head_dim_v value width per head, a size that check_kernel accepts
 * @param scale      softmax scale
 * @param scales     scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal     whether a token only attends to itself and earlier tokens
 * @param mask_diag  whether a token is kept from attending to itself
 * @param score      score to use
 * @param stream     stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if the device has too little shared memory
 */
void attention_forward_kernel_launcher(const __half* Z_q, const __half* K, const float* K_bias, const __half* V,
                                       const __half* gate_q, const __half* gate_k, __half* out, float* lse, const int B,
                                       const int N, const int D, const int H, const int cube_m, const int head_dim_v,
                                       const float scale, const float* scales, const bool causal, const bool mask_diag,
                                       const morph::ScoreKind score, cudaStream_t stream);

/**
 * Checks the arguments and launches the backward kernel.
 *
 * @param grad_out   gradient of the output [B, N, D]
 * @param Z_q        projected queries X @ W_phi [B, N, H * cube_m]
 * @param Z_k        projected keys X @ W_k [B, N, H * cube_m], Z_q itself when the score shares the projection
 * @param K          key codes of key_codes_launcher, aligned to 16 bytes [B, N, H * cube_m]
 * @param K_bias     key biases of key_codes_launcher [B * H, N]
 * @param V          values X @ W_V [B, N, D]
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param out        output of the forward kernel [B, N, D]
 * @param lse        denominators of the forward kernel [B * H, N]
 * @param dZ_q       gradient of Z_q, zeroed by the caller [B, N, H * cube_m]
 * @param dZ_k       gradient of Z_k, zeroed by the caller [B, N, H * cube_m], dZ_q itself when Z_k is Z_q
 * @param dV         gradient of V, zeroed by the caller [B, N, D]
 * @param d_gate_q   gradient of gate_q, zeroed by the caller [H, cube_m]
 * @param d_gate_k   gradient of gate_k, zeroed by the caller [H, cube_m]
 * @param d_scales   gradient of scales, zeroed by the caller [H], or nullptr if scales is
 * @param B          batch size
 * @param N          sequence length
 * @param D          model dimension
 * @param H          number of heads
 * @param cube_m     cube width per head, a size that check_kernel accepts
 * @param head_dim_v value width per head, a size that check_kernel accepts
 * @param scale      softmax scale
 * @param scales     scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal     whether a token only attends to itself and earlier tokens
 * @param mask_diag  whether a token is kept from attending to itself
 * @param score      score to use
 * @param stream     stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if the device has too little shared memory
 */
void attention_backward_kernel_launcher(const __half* grad_out, const __half* Z_q, const __half* Z_k, const __half* K,
                                        const float* K_bias, const __half* V, const __half* gate_q,
                                        const __half* gate_k, const __half* out, const float* lse, float* dZ_q,
                                        float* dZ_k, float* dV, float* d_gate_q, float* d_gate_k, float* d_scales,
                                        const int B, const int N, const int D, const int H, const int cube_m,
                                        const int head_dim_v, const float scale, const float* scales, const bool causal,
                                        const bool mask_diag, const morph::ScoreKind score, cudaStream_t stream);

#endif // MORPHOTTENTION_ATTENTION_CUH
