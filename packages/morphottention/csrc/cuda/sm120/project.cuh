#ifndef MORPHOTTENTION_PROJECT_CUH
#define MORPHOTTENTION_PROJECT_CUH

#include "cuda/morfology/cube.cuh"
#include "cuda/sm120/matmul.cuh"
#include "cuda/sm120/smem.cuh"
#include "cuda/utils/declarations.cuh"
#include "cuda/utils/reductions.cuh"

#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <mma.h>

namespace sm120 {

/**
 * Projects one token tile: Z = X @ W_phi and, if v_stage is set, V = X @ W_V.
 * X is staged in chunks of DC features, so shared memory does not grow with D. Ends with a block barrier.
 *
 * @tparam ROWS       padded rows in the tile
 * @tparam CUBE_M     cube width per head
 * @tparam HEAD_DIM_V value width per head
 * @tparam DC         features staged at a time
 * @tparam WARPS      warps per block
 * @param x_g     tokens in global memory [rows, D]
 * @param W_phi_h cube projection of this head [D, CUBE_M], leading dimension ldphi
 * @param W_V_h   value projection of this head [D, HEAD_DIM_V], leading dimension ldv
 * @param xt      shared scratch for the token chunk [ROWS, DC]
 * @param z_stage output Z in shared memory [ROWS, CUBE_M]
 * @param v_stage output V in shared memory [ROWS, HEAD_DIM_V], or nullptr to skip it
 * @param rows    valid rows, the rest are treated as zeros
 * @param D       model dimension
 * @param ldphi   leading dimension of W_phi
 * @param ldv     leading dimension of W_V
 * @param tid     thread index in the block
 */
template <int ROWS, int CUBE_M, int HEAD_DIM_V, int DC, int WARPS>
__device__ __forceinline__ void project_tokens(const __half* __restrict__ x_g, const __half* __restrict__ W_phi_h,
                                               const __half* __restrict__ W_V_h, __half* __restrict__ xt,
                                               float* __restrict__ z_stage, float* __restrict__ v_stage, const int rows,
                                               const int D, const int ldphi, const int ldv, const unsigned tid) {
    for (unsigned int i = tid; i < ROWS * CUBE_M; i += blockDim.x) {
        z_stage[i] = 0.0f;
    }
    if (v_stage) {
        for (unsigned int i = tid; i < ROWS * HEAD_DIM_V; i += blockDim.x) {
            v_stage[i] = 0.0f;
        }
    }
    for (int d0 = 0; d0 < D; d0 += DC) {
        const int cols = min(DC, D - d0);
        smem_load(xt, DC, x_g + d0, D, rows, cols, ROWS, tid);
        __syncthreads();
        matmul<ROWS, CUBE_M, WARPS, false, false, true>(z_stage, xt, W_phi_h + d0 * ldphi, cols, DC, ldphi, CUBE_M);
        if (v_stage) {
            matmul<ROWS, HEAD_DIM_V, WARPS, false, false, true>(v_stage, xt, W_V_h + d0 * ldv, cols, DC, ldv,
                                                                HEAD_DIM_V);
        }
        __syncthreads();
    }
}

/**
 * Squashes and gates a projected tile: code = self_gate x sigma(Z), bias = Sigma_c partner_gate x code.
 * Without a partner gate, bias = Sigma_c code.
 * Ends with a block barrier.
 *
 * @tparam ROWS   rows in the tile
 * @tparam CUBE_M cube width per head
 * @tparam WARPS  warps per block
 * @tparam Proj   squashing function and its derivative, sigmoid by default
 * @param z_stage      projected tokens Z [ROWS, CUBE_M]
 * @param self_gate    gate of this side, query or key [CUBE_M]
 * @param partner_gate gate of the other side [CUBE_M], or nullptr if the codes hold the full weight
 * @param code         output gated codes [ROWS, CUBE_M]
 * @param bias         output row biases [ROWS]
 * @param warp         warp index in the block
 * @param lane         lane index in the warp
 */
template <int ROWS, int CUBE_M, int WARPS, typename Proj = morph::Cube<morph::CubeProjection::Sigmoid>>
__device__ __forceinline__ void gate_phi(const float* __restrict__ z_stage, const __half* __restrict__ self_gate,
                                         const __half* __restrict__ partner_gate, __half* __restrict__ code,
                                         float* __restrict__ bias, const unsigned warp, const unsigned lane) {
    for (unsigned int r = warp; r < ROWS; r += WARPS) {
        float b_acc = 0.0f;
        for (unsigned int c = lane; c < CUBE_M; c += 32) {
            const float phi = Proj::project(z_stage[r * CUBE_M + c]);
            const float g = __half2float(self_gate[c]) * phi;
            code[r * CUBE_M + c] = __float2half(g);
            b_acc += partner_gate ? __half2float(partner_gate[c]) * g : g;
        }
        b_acc = warpReduceSum(b_acc);
        if (lane == 0) {
            bias[r] = b_acc;
        }
    }
    __syncthreads();
}

/**
 * Backward of gate_phi: dZ = (d_code + d_bias x partner_gate) x self_gate x sigma'(Z).
 * Also adds the gradients of both gates to global memory. Without a partner gate, its factor is 1 and it gets no
 * gradient. Ends with a block barrier.
 *
 * @tparam ROWS   rows in the tile
 * @tparam CUBE_M cube width per head
 * @tparam WARPS  warps per block
 * @tparam Proj   squashing function and its derivative, sigmoid by default
 * @param z                projected tokens Z [ROWS, CUBE_M]
 * @param self_gate        gate of this side, query or key [CUBE_M]
 * @param partner_gate     gate of the other side [CUBE_M], or nullptr if the codes hold the full weight
 * @param d_code           gradient of the codes [ROWS, CUBE_M]
 * @param d_bias           gradient of the row biases [ROWS]
 * @param dz               output dZ [ROWS, CUBE_M]
 * @param d_self_gate_g    gradient of self_gate in global memory, added to [CUBE_M]
 * @param d_partner_gate_g gradient of partner_gate in global memory, added to [CUBE_M]
 * @param warp             warp index in the block
 * @param lane             lane index in the warp
 */
template <int ROWS, int CUBE_M, int WARPS, typename Proj = morph::Cube<morph::CubeProjection::Sigmoid>>
__device__ __forceinline__ void gate_phi_bwd(const __half* __restrict__ z, const __half* __restrict__ self_gate,
                                             const __half* __restrict__ partner_gate, const float* __restrict__ d_code,
                                             const float* __restrict__ d_bias, __half* __restrict__ dz,
                                             float* __restrict__ d_self_gate_g, float* __restrict__ d_partner_gate_g,
                                             const unsigned warp, const unsigned lane) {
    for (unsigned int c = lane; c < CUBE_M; c += 32) {
        const float g = __half2float(self_gate[c]);
        const float w = partner_gate ? __half2float(partner_gate[c]) : 1.0f;
        float d_self = 0.0f;
        float d_partner = 0.0f;
        for (unsigned int r = warp; r < ROWS; r += WARPS) {
            const float zi = __half2float(z[r * CUBE_M + c]);
            const float phi = Proj::project(zi);
            const float dcode = d_code[r * CUBE_M + c] + d_bias[r] * w;
            d_self += dcode * phi;
            d_partner += d_bias[r] * g * phi;
            dz[r * CUBE_M + c] = __float2half(dcode * g * Proj::grad(zi));
        }
        atomicAdd(&d_self_gate_g[c], d_self);
        if (partner_gate) {
            atomicAdd(&d_partner_gate_g[c], d_partner);
        }
    }
    __syncthreads();
}

/**
 * Backward of project_tokens: dW_phi += X.T @ dZ and dX += dZ @ W_phi.T.
 * If dv is set, also dW_V += X.T @ dV and dX += dV @ W_V.T. Ends with a block barrier.
 *
 * @tparam ROWS       padded rows in the tile
 * @tparam CUBE_M     cube width per head
 * @tparam HEAD_DIM_V value width per head
 * @tparam DC         features staged at a time
 * @tparam WARPS      warps per block
 * @param x_g      tokens in global memory [rows, D]
 * @param W_phi_h  cube projection of this head [D, CUBE_M], leading dimension ldphi
 * @param W_V_h    value projection of this head [D, HEAD_DIM_V], leading dimension ldv
 * @param dz       gradient of Z [ROWS, CUBE_M]
 * @param dv       gradient of V [ROWS, HEAD_DIM_V], or nullptr to skip it
 * @param dX_g     token gradient in global memory, added to [rows, D]
 * @param dW_phi_g gradient of W_phi_h in global memory, added to [D, CUBE_M]
 * @param dW_V_g   gradient of W_V_h in global memory, added to [D, HEAD_DIM_V]
 * @param xt       shared scratch for the token chunk [ROWS, DC]
 * @param dw_stage shared scratch [DC, max(CUBE_M, HEAD_DIM_V)]
 * @param dx_stage shared scratch [ROWS, DC]
 * @param rows     valid rows, the rest are padding
 * @param D        model dimension
 * @param ldphi    leading dimension of W_phi and its gradient
 * @param ldv      leading dimension of W_V and its gradient
 * @param tid      thread index in the block
 */
template <int ROWS, int CUBE_M, int HEAD_DIM_V, int DC, int WARPS>
__device__ __forceinline__ void
project_tokens_bwd(const __half* __restrict__ x_g, const __half* __restrict__ W_phi_h, const __half* __restrict__ W_V_h,
                   const __half* __restrict__ dz, const __half* __restrict__ dv, float* __restrict__ dX_g,
                   float* __restrict__ dW_phi_g, float* __restrict__ dW_V_g, __half* __restrict__ xt,
                   float* __restrict__ dw_stage, float* __restrict__ dx_stage, const int rows, const int D,
                   const int ldphi, const int ldv, const unsigned tid) {
    for (int d0 = 0; d0 < D; d0 += DC) {
        const int cols = min(DC, D - d0);
        smem_load(xt, DC, x_g + d0, D, rows, cols, ROWS, tid);
        __syncthreads();

        matmul_dyn<WARPS, false, true>(dw_stage, xt, dz, cols, CUBE_M, ROWS, DC, CUBE_M, CUBE_M);
        matmul_dyn<WARPS, true>(dx_stage, dz, W_phi_h + d0 * ldphi, ROWS, cols, CUBE_M, CUBE_M, ldphi, DC);
        __syncthreads();
        for (int i = static_cast<int>(tid); i < cols * CUBE_M; i += static_cast<int>(blockDim.x)) {
            atomicAdd(&dW_phi_g[(d0 + i / CUBE_M) * ldphi + i % CUBE_M], dw_stage[i]);
        }

        if (dv) {
            __syncthreads();
            matmul_dyn<WARPS, false, true>(dw_stage, xt, dv, cols, HEAD_DIM_V, ROWS, DC, HEAD_DIM_V, HEAD_DIM_V);
            matmul_dyn<WARPS, true, false, true>(dx_stage, dv, W_V_h + d0 * ldv, ROWS, cols, HEAD_DIM_V, HEAD_DIM_V,
                                                 ldv, DC);
            __syncthreads();
            for (int i = static_cast<int>(tid); i < cols * HEAD_DIM_V; i += static_cast<int>(blockDim.x)) {
                atomicAdd(&dW_V_g[(d0 + i / HEAD_DIM_V) * ldv + i % HEAD_DIM_V], dw_stage[i]);
            }
        }

        for (int i = static_cast<int>(tid); i < rows * cols; i += static_cast<int>(blockDim.x)) {
            const int r = i / cols;
            const int c = i % cols;
            atomicAdd(&dX_g[r * D + d0 + c], dx_stage[r * DC + c]);
        }
        __syncthreads();
    }
}

} // namespace sm120

#endif // MORPHOTTENTION_PROJECT_CUH
