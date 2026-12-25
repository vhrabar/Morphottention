#ifndef MORPHOTTENTION_SM120_MATMUL_CUH
#define MORPHOTTENTION_SM120_MATMUL_CUH

#include <cuda/utils/declarations.cuh>

#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <mma.h>

#include <type_traits>

namespace sm120 {

/**
 * Tensor core product C = A @ B, split across the warps of a block. M and N are known at compile time.
 * Each warp computes a group of up to 2x2 output tiles at once, so that every loaded input tile is used twice. Small
 * outputs have fewer groups than warps, the other warps then have nothing to do.
 * M, N and K must be multiples of 16. The caller has to synchronize before reading C.
 *
 * @tparam M       rows of C
 * @tparam N       columns of C
 * @tparam WARPS   warps per block
 * @tparam TRANS_B whether B is stored transposed, as [N, K]
 * @tparam TRANS_A whether A is stored transposed, as [K, M]
 * @tparam ACCUM   whether to add to C instead of overwriting it
 * @param C   output in shared memory [M, N]
 * @param A   left factor [M, K]
 * @param B   right factor [K, N]
 * @param K   inner dimension
 * @param lda leading dimension of A as stored
 * @param ldb leading dimension of B as stored
 * @param ldc leading dimension of C
 */
template <int M, int N, int WARPS, bool TRANS_B, bool TRANS_A = false, bool ACCUM = false>
__device__ __forceinline__ void matmul(float* __restrict__ C, const __half* __restrict__ A,
                                       const __half* __restrict__ B, const int K, const int lda, const int ldb,
                                       const int ldc) {
    using a_layout = std::conditional_t<TRANS_A, nvcuda::wmma::col_major, nvcuda::wmma::row_major>;
    using b_layout = std::conditional_t<TRANS_B, nvcuda::wmma::col_major, nvcuda::wmma::row_major>;

    constexpr int MT = M / WM;
    constexpr int NT = N / WN;
    constexpr int GM = MT % 2 == 0 ? 2 : 1; // tile rows of a group
    constexpr int GN = NT % 2 == 0 ? 2 : 1; // tile columns of a group
    const unsigned int warp = threadIdx.x / 32;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WM, WN, WK, __half, a_layout> frag_a[GM];
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WM, WN, WK, __half, b_layout> frag_b[GN];
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WM, WN, WK, float> acc[GM][GN];

    for (unsigned int g = warp; g < (MT / GM) * (NT / GN); g += WARPS) {
        const unsigned int m0 = g / (NT / GN) * GM;
        const unsigned int n0 = g % (NT / GN) * GN;
#pragma unroll
        for (int i = 0; i < GM; ++i) {
#pragma unroll
            for (int j = 0; j < GN; ++j) {
                if constexpr (ACCUM) {
                    nvcuda::wmma::load_matrix_sync(acc[i][j], C + ((m0 + i) * WM) * ldc + (n0 + j) * WN, ldc,
                                                   nvcuda::wmma::mem_row_major);
                } else {
                    nvcuda::wmma::fill_fragment(acc[i][j], 0.0f);
                }
            }
        }
        for (int kt = 0; kt < K / WK; ++kt) {
#pragma unroll
            for (int i = 0; i < GM; ++i) {
                const unsigned int m = m0 + i;
                nvcuda::wmma::load_matrix_sync(
                    frag_a[i], TRANS_A ? A + (kt * WK) * lda + m * WM : A + (m * WM) * lda + kt * WK, lda);
            }
#pragma unroll
            for (int j = 0; j < GN; ++j) {
                const unsigned int n = n0 + j;
                nvcuda::wmma::load_matrix_sync(
                    frag_b[j], TRANS_B ? B + (n * WN) * ldb + kt * WK : B + (kt * WK) * ldb + n * WN, ldb);
            }
#pragma unroll
            for (int i = 0; i < GM; ++i) {
#pragma unroll
                for (int j = 0; j < GN; ++j) {
                    nvcuda::wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < GM; ++i) {
#pragma unroll
            for (int j = 0; j < GN; ++j) {
                nvcuda::wmma::store_matrix_sync(C + ((m0 + i) * WM) * ldc + (n0 + j) * WN, acc[i][j], ldc,
                                                nvcuda::wmma::mem_row_major);
            }
        }
    }
}

} // namespace sm120

#endif // MORPHOTTENTION_SM120_MATMUL_CUH
