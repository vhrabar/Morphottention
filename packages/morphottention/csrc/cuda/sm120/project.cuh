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
 * Converts a value to fp16.
 *
 * @param x value
 * @return x as fp16
 */
__device__ __forceinline__ __half as_half(const __half x) {
    return x;
}
/** @copydoc as_half(__half) */
__device__ __forceinline__ __half as_half(const float x) {
    return __float2half(x);
}

/**
 * Copies one tile of a matrix to shared memory as fp16, with zeros past the last row and column.
 * The caller has to synchronize before reading the tile.
 *
 * @tparam TILE rows and columns of the tile
 * @tparam T    element type of the matrix, __half or float
 * @param smem destination in shared memory [TILE, TILE]
 * @param gmem matrix in global memory [rows, cols]
 * @param rows rows of the matrix
 * @param cols columns of the matrix, also its leading dimension
 * @param row0 first row of the tile
 * @param col0 first column of the tile
 * @param tid  thread index in the block
 */
template <int TILE, typename T>
__device__ __forceinline__ void load_tile(__half* __restrict__ smem, const T* __restrict__ gmem, const int rows,
                                          const int cols, const int row0, const int col0, const unsigned tid) {
    for (unsigned int i = tid; i < TILE * TILE; i += blockDim.x) {
        const int r = row0 + static_cast<int>(i / TILE);
        const int c = col0 + static_cast<int>(i % TILE);
        smem[i] = (r < rows && c < cols) ? as_half(gmem[static_cast<size_t>(r) * cols + c]) : __float2half(0.0f);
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
 * @param z_g          projected tokens Z in global memory [rows, CUBE_M]
 * @param ldz          leading dimension of z_g
 * @param rows         valid rows, the codes and biases of the rest are 0
 * @param self_gate    gate of this side, query or key [CUBE_M]
 * @param partner_gate gate of the other side [CUBE_M], or nullptr if the codes hold the full weight
 * @param code         output gated codes [ROWS, CUBE_M]
 * @param bias         output row biases [ROWS]
 * @param warp         warp index in the block
 * @param lane         lane index in the warp
 */
template <int ROWS, int CUBE_M, int WARPS, typename Proj = morph::Cube<morph::CubeProjection::Sigmoid>>
__device__ __forceinline__ void gate_phi(const __half* __restrict__ z_g, const int ldz, const int rows,
                                         const __half* __restrict__ self_gate, const __half* __restrict__ partner_gate,
                                         __half* __restrict__ code, float* __restrict__ bias, const unsigned warp,
                                         const unsigned lane) {
    for (unsigned int r = warp; r < ROWS; r += WARPS) {
        float b_acc = 0.0f;
        for (unsigned int c = lane; c < CUBE_M; c += 32) {
            const float g = static_cast<int>(r) < rows
                                ? __half2float(self_gate[c]) * Proj::project(__half2float(z_g[r * ldz + c]))
                                : 0.0f;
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
 * Adds dZ and the gradients of both gates to global memory. Without a partner gate, its factor is 1 and it gets no
 * gradient. Ends with a block barrier.
 *
 * @tparam ROWS   rows in the tile
 * @tparam CUBE_M cube width per head
 * @tparam WARPS  warps per block
 * @tparam Proj   squashing function and its derivative, sigmoid by default
 * @param z_g              projected tokens Z in global memory [rows, CUBE_M]
 * @param ldz              leading dimension of z_g and dz_g
 * @param rows             valid rows, the rest are padding
 * @param self_gate        gate of this side, query or key [CUBE_M]
 * @param partner_gate     gate of the other side [CUBE_M], or nullptr if the codes hold the full weight
 * @param d_code           gradient of the codes [ROWS, CUBE_M]
 * @param d_bias           gradient of the row biases [ROWS]
 * @param dz_g             gradient of z_g in global memory, added to [rows, CUBE_M]
 * @param d_self_gate_g    gradient of self_gate in global memory, added to [CUBE_M]
 * @param d_partner_gate_g gradient of partner_gate in global memory, added to [CUBE_M]
 * @param warp             warp index in the block
 * @param lane             lane index in the warp
 */
template <int ROWS, int CUBE_M, int WARPS, typename Proj = morph::Cube<morph::CubeProjection::Sigmoid>>
__device__ __forceinline__ void
gate_phi_bwd(const __half* __restrict__ z_g, const int ldz, const int rows, const __half* __restrict__ self_gate,
             const __half* __restrict__ partner_gate, const float* __restrict__ d_code,
             const float* __restrict__ d_bias, float* __restrict__ dz_g, float* __restrict__ d_self_gate_g,
             float* __restrict__ d_partner_gate_g, const unsigned warp, const unsigned lane) {
    for (unsigned int c = lane; c < CUBE_M; c += 32) {
        const float g = __half2float(self_gate[c]);
        const float w = partner_gate ? __half2float(partner_gate[c]) : 1.0f;
        float d_self = 0.0f;
        float d_partner = 0.0f;
        for (unsigned int r = warp; r < min(ROWS, rows); r += WARPS) {
            const float zi = __half2float(z_g[r * ldz + c]);
            const float phi = Proj::project(zi);
            const float dcode = d_code[r * CUBE_M + c] + d_bias[r] * w;
            d_self += dcode * phi;
            d_partner += d_bias[r] * g * phi;
            atomicAdd(&dz_g[r * ldz + c], dcode * g * Proj::grad(zi));
        }
        atomicAdd(&d_self_gate_g[c], d_self);
        if (partner_gate) {
            atomicAdd(&d_partner_gate_g[c], d_partner);
        }
    }
    __syncthreads();
}

} // namespace sm120

#endif // MORPHOTTENTION_PROJECT_CUH
