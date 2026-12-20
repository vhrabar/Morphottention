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

    const unsigned int warp = threadIdx.x / 32;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WM, WN, WK, __half, a_layout> frag_a;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WM, WN, WK, __half, b_layout> frag_b;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WM, WN, WK, float> acc;

    constexpr int NT = N / WN;
    constexpr int TOTAL = (M / WM) * NT;

    for (unsigned int mn = warp; mn < TOTAL; mn += WARPS) {
        const unsigned int m = mn / NT;
        const unsigned int n = mn % NT;
        if constexpr (ACCUM) {
            nvcuda::wmma::load_matrix_sync(acc, C + (m * WM) * ldc + n * WN, ldc, nvcuda::wmma::mem_row_major);
        } else {
            nvcuda::wmma::fill_fragment(acc, 0.0f);
        }

        for (int kt = 0; kt < K / WK; ++kt) {
            if constexpr (TRANS_A) {
                // A[K, M]
                nvcuda::wmma::load_matrix_sync(frag_a, A + (kt * WK) * lda + m * WM, lda);
            } else {
                // A[M, K]
                nvcuda::wmma::load_matrix_sync(frag_a, A + (m * WM) * lda + kt * WK, lda);
            }

            if constexpr (TRANS_B) {
                // B[N, K]
                nvcuda::wmma::load_matrix_sync(frag_b, B + (n * WN) * ldb + kt * WK, ldb);
            } else {
                // B[K, N]
                nvcuda::wmma::load_matrix_sync(frag_b, B + (kt * WK) * ldb + n * WN, ldb);
            }
            nvcuda::wmma::mma_sync(acc, frag_a, frag_b, acc);
        }
        nvcuda::wmma::store_matrix_sync(C + (m * WM) * ldc + n * WN, acc, ldc, nvcuda::wmma::mem_row_major);
    }
}

/**
 * Tensor core product C = A @ B, split across the warps of a block. The sizes are run-time values.
 * M, N and K must be multiples of 16. The caller has to synchronize before reading C.
 *
 * @tparam WARPS   warps per block
 * @tparam TRANS_B whether B is stored transposed, as [N, K]
 * @tparam TRANS_A whether A is stored transposed, as [K, M]
 * @tparam ACCUM   whether to add to C instead of overwriting it
 * @param C   output in shared memory [M, N]
 * @param A   left factor [M, K]
 * @param B   right factor [K, N]
 * @param M   rows of C
 * @param N   columns of C
 * @param K   inner dimension
 * @param lda leading dimension of A as stored
 * @param ldb leading dimension of B as stored
 * @param ldc leading dimension of C
 */
template <int WARPS, bool TRANS_B, bool TRANS_A = false, bool ACCUM = false>
__device__ __forceinline__ void matmul_dyn(float* __restrict__ C, const __half* __restrict__ A,
                                           const __half* __restrict__ B, const int M, const int N, const int K,
                                           const int lda, const int ldb, const int ldc) {
    using a_layout = std::conditional_t<TRANS_A, nvcuda::wmma::col_major, nvcuda::wmma::row_major>;
    using b_layout = std::conditional_t<TRANS_B, nvcuda::wmma::col_major, nvcuda::wmma::row_major>;

    const unsigned int warp = threadIdx.x / 32;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, WM, WN, WK, __half, a_layout> frag_a;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, WM, WN, WK, __half, b_layout> frag_b;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, WM, WN, WK, float> acc;

    const int NT = N / WN;
    const int TOTAL = (M / WM) * NT;

    for (int mn = static_cast<int>(warp); mn < TOTAL; mn += WARPS) {
        const int m = mn / NT;
        const int n = mn % NT;
        if constexpr (ACCUM) {
            nvcuda::wmma::load_matrix_sync(acc, C + (m * WM) * ldc + n * WN, ldc, nvcuda::wmma::mem_row_major);
        } else {
            nvcuda::wmma::fill_fragment(acc, 0.0f);
        }

        for (int kt = 0; kt < K / WK; ++kt) {
            if constexpr (TRANS_A) {
                // A[K, M]
                nvcuda::wmma::load_matrix_sync(frag_a, A + (kt * WK) * lda + m * WM, lda);
            } else {
                // A[M, K]
                nvcuda::wmma::load_matrix_sync(frag_a, A + (m * WM) * lda + kt * WK, lda);
            }
            if constexpr (TRANS_B) {
                // B[N, K]
                nvcuda::wmma::load_matrix_sync(frag_b, B + (n * WN) * ldb + kt * WK, ldb);
            } else {
                // B[K, N]
                nvcuda::wmma::load_matrix_sync(frag_b, B + (kt * WK) * ldb + n * WN, ldb);
            }
            nvcuda::wmma::mma_sync(acc, frag_a, frag_b, acc);
        }
        nvcuda::wmma::store_matrix_sync(C + (m * WM) * ldc + n * WN, acc, ldc, nvcuda::wmma::mem_row_major);
    }
}

} // namespace sm120

#endif // MORPHOTTENTION_SM120_MATMUL_CUH
