#include "attention.cuh"
#include "projection.cuh"

#include <type_traits>

/**
 * Projection kernel C = op(A) @ op(B), where op may transpose. An fp32 C is added to, an fp16 C is overwritten.
 * Each block computes one tile of C. If A is transposed, K counts the tokens and C is small, so there would be too few
 * blocks to fill the GPU. The tokens are then split into parts of PROJ_SPLIT, whose results are added with atomics.
 * The grid is [ceil(M / PROJ_TILE), ceil(N / PROJ_TILE), parts], with one part if A is not transposed.
 *
 * @tparam TRANS_A whether A is stored transposed, as [K, M]
 * @tparam TRANS_B whether B is stored transposed, as [N, K]
 * @tparam TA      element type of A, __half or float
 * @tparam TB      element type of B, __half or float
 * @tparam TC      element type of C, __half or float
 * @param A left factor [M, K]
 * @param B right factor [K, N]
 * @param C output [M, N]
 * @param M rows of C
 * @param N columns of C
 * @param K inner dimension
 */
template <bool TRANS_A, bool TRANS_B, typename TA, typename TB, typename TC>
__global__ __launch_bounds__(PROJ_THREADS) void projection_kernel(const TA* __restrict__ A, const TB* __restrict__ B,
                                                                  TC* __restrict__ C, int M, int N, int K) {
    static_assert(!TRANS_A || std::is_same_v<TC, float>, "only an fp32 C can be split");

    __shared__ __align__(16) __half a_mem[PROJ_TILE * PROJ_TILE];
    __shared__ __align__(16) __half b_mem[PROJ_TILE * PROJ_TILE];
    __shared__ __align__(16) float c_mem[PROJ_TILE * PROJ_TILE];

    const unsigned int tid = threadIdx.x;
    const int m0 = static_cast<int>(blockIdx.x) * PROJ_TILE;
    const int n0 = static_cast<int>(blockIdx.y) * PROJ_TILE;
    const int k_start = TRANS_A ? static_cast<int>(blockIdx.z) * PROJ_SPLIT : 0;
    const int k_end = TRANS_A ? min(k_start + PROJ_SPLIT, K) : K;

    for (unsigned int i = tid; i < PROJ_TILE * PROJ_TILE; i += blockDim.x) {
        c_mem[i] = 0.0f;
    }
    for (int k0 = k_start; k0 < k_end; k0 += PROJ_TILE) {
        arch::impl::load_tile<PROJ_TILE>(a_mem, A, TRANS_A ? K : M, TRANS_A ? M : K, TRANS_A ? k0 : m0,
                                         TRANS_A ? m0 : k0, tid);
        arch::impl::load_tile<PROJ_TILE>(b_mem, B, TRANS_B ? N : K, TRANS_B ? K : N, TRANS_B ? n0 : k0,
                                         TRANS_B ? k0 : n0, tid);
        __syncthreads();
        arch::impl::matmul<PROJ_TILE, PROJ_TILE, PROJ_THREADS / 32, TRANS_B, TRANS_A, true>(
            c_mem, a_mem, b_mem, PROJ_TILE, PROJ_TILE, PROJ_TILE, PROJ_TILE);
        __syncthreads();
    }

    for (unsigned int i = tid; i < PROJ_TILE * PROJ_TILE; i += blockDim.x) {
        const int r = m0 + static_cast<int>(i / PROJ_TILE);
        const int c = n0 + static_cast<int>(i % PROJ_TILE);
        if (r < M && c < N) {
            TC& out = C[static_cast<size_t>(r) * N + c];
            if constexpr (TRANS_A) {
                atomicAdd(&out, c_mem[i]);
            } else if constexpr (std::is_same_v<TC, float>) {
                out += c_mem[i];
            } else {
                out = __float2half(c_mem[i]);
            }
        }
    }
}

/**
 * Launches the projection kernel, C = op(A) @ op(B). An fp32 C is added to, an fp16 C is overwritten.
 *
 * @tparam TRANS_A whether A is stored transposed, as [K, M]
 * @tparam TRANS_B whether B is stored transposed, as [N, K]
 * @tparam TA      element type of A, __half or float
 * @tparam TB      element type of B, __half or float
 * @tparam TC      element type of C, __half or float
 * @param A      left factor [M, K]
 * @param B      right factor [K, N]
 * @param C      output [M, N]
 * @param M      rows of C
 * @param N      columns of C
 * @param K      inner dimension
 * @param stream stream to launch on
 * @throws std::runtime_error on invalid arguments or if a CUDA call fails
 */
template <bool TRANS_A, bool TRANS_B, typename TA, typename TB, typename TC>
static void launch_projection(const TA* A, const TB* B, TC* C, const int M, const int N, const int K,
                              cudaStream_t stream) {
    STD_TORCH_CHECK(M > 0 && N > 0 && K > 0, "Invalid dimensions");
    STD_TORCH_CHECK(A && B && C, "Null pointer");

    const auto kernel = projection_kernel<TRANS_A, TRANS_B, TA, TB, TC>;
    const int parts = TRANS_A ? (K + PROJ_SPLIT - 1) / PROJ_SPLIT : 1;
    dim3 grid((M + PROJ_TILE - 1) / PROJ_TILE, (N + PROJ_TILE - 1) / PROJ_TILE, parts);
    dim3 block(PROJ_THREADS);

    kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);

    STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void projection_forward_launcher(const __half* X, const __half* W, __half* Y, const int tokens, const int D,
                                 const int width, cudaStream_t stream) {
    launch_projection<false, false>(X, W, Y, tokens, width, D, stream);
}

void projection_backward_launcher(const __half* X, const __half* W, const float* dY, float* dX, float* dW,
                                  const int tokens, const int D, const int width, cudaStream_t stream) {
    // dW += X.T @ dY
    launch_projection<true, false>(X, dY, dW, D, width, tokens, stream);
    // dX += dY @ W.T
    launch_projection<false, true>(dY, W, dX, tokens, D, width, stream);
}
