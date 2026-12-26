#ifndef MORPHOTTENTION_KEY_CODES_CUH
#define MORPHOTTENTION_KEY_CODES_CUH

#include "score_kind.h"

#include <cuda_runtime.h>

#include <cuda_fp16.h>

/**
 * Checks the arguments and computes the gated codes and biases of all keys, which the attention kernels load.
 *
 * @param Z_k        projected keys X @ W_k [B, N, H * cube_m]
 * @param gate_q     query gate [H, cube_m]
 * @param gate_k     key gate [H, cube_m]
 * @param K          output key codes [B, N, H * cube_m]
 * @param K_bias     output key biases [B * H, N]
 * @param B          batch size
 * @param N          sequence length
 * @param H          number of heads
 * @param cube_m     cube width per head, a size that check_kernel accepts
 * @param head_dim_v value width per head, a size that check_kernel accepts
 * @param score      score to use
 * @param stream     stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if a CUDA call fails
 */
void key_codes_launcher(const __half* Z_k, const __half* gate_q, const __half* gate_k, __half* K, float* K_bias,
                        const int B, const int N, const int H, const int cube_m, const int head_dim_v,
                        const morph::ScoreKind score, cudaStream_t stream);

/**
 * Checks the arguments and turns the gradients of the key codes and biases into the gradients of Z_k and the gates.
 * Has to run after the backward attention kernel.
 *
 * @param Z_k      projected keys X @ W_k [B, N, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param dK       gradient of the key codes [B, N, H * cube_m]
 * @param dK_bias  gradient of the key biases [B * H, N], not read if the score has no bias gradient
 * @param dZ_k     gradient of Z_k, added to [B, N, H * cube_m]
 * @param d_gate_q gradient of gate_q, added to [H, cube_m]
 * @param d_gate_k gradient of gate_k, added to [H, cube_m]
 * @param B        batch size
 * @param N        sequence length
 * @param H        number of heads
 * @param cube_m   cube width per head, a size that check_kernel accepts
 * @param head_dim_v value width per head, a size that check_kernel accepts
 * @param score    score to use
 * @param stream   stream to launch on
 * @throws std::runtime_error on invalid arguments, on an unknown score or if a CUDA call fails
 */
void key_codes_backward_launcher(const __half* Z_k, const __half* gate_q, const __half* gate_k, const float* dK,
                                 const float* dK_bias, float* dZ_k, float* d_gate_q, float* d_gate_k, const int B,
                                 const int N, const int H, const int cube_m, const int head_dim_v,
                                 const morph::ScoreKind score, cudaStream_t stream);

#endif // MORPHOTTENTION_KEY_CODES_CUH
