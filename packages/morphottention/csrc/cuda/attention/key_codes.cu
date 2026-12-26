#include "attention.cuh"
#include "key_codes.cuh"
#include "score_dispatch.cuh"
#include "scores.cuh"

/**
 * Key code kernel. Computes the gated codes and biases of all keys once, so that the attention kernels only have to
 * load them for every query tile. The grid is [B * H, ceil(N / PROJ_TILE)].
 *
 * @tparam Score  score policy
 * @tparam CUBE_M cube width per head
 * @param Z_k    projected keys X @ W_k [B, N, H * cube_m]
 * @param gate_q query gate [H, cube_m]
 * @param gate_k key gate [H, cube_m]
 * @param K      output key codes, gate_k * Proj(Z_k) [B, N, H * cube_m]
 * @param K_bias output key biases, K . gate_q, or the sum of K if the codes hold the full weight [B * H, N]
 * @param N      sequence length
 * @param H      number of heads
 */
template <typename Score, int CUBE_M>
__global__ __launch_bounds__(PROJ_THREADS) void
key_codes_kernel(const __half* __restrict__ Z_k, const __half* __restrict__ gate_q, const __half* __restrict__ gate_k,
                 __half* __restrict__ K, float* __restrict__ K_bias, int N, int H) {
    constexpr int WARPS = PROJ_THREADS / 32;

    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    const auto [bh, b, tid] = get_coords();
    const unsigned int warp = tid / 32;
    const unsigned int lane = tid & 31;
    const unsigned int batch = bh / static_cast<unsigned int>(H);
    const unsigned int head = bh % static_cast<unsigned int>(H);

    const int ldz = H * CUBE_M;
    const size_t first = static_cast<size_t>(batch) * N * ldz + head * CUBE_M;
    const __half* gate_q_h = gate_q + head * CUBE_M;
    const __half* gate_k_h = gate_k + head * CUBE_M;

    const int row_start = static_cast<int>(b) * PROJ_TILE;
    const int row_end = min(row_start + PROJ_TILE, N);
    for (int row = row_start + static_cast<int>(warp); row < row_end; row += WARPS) {
        const size_t z_row = first + static_cast<size_t>(row) * ldz;
        float bias = 0.0f;
        for (unsigned int c = lane; c < CUBE_M; c += 32) {
            const float code = __half2float(gate_k_h[c]) * Score::Proj::project(__half2float(Z_k[z_row + c]));
            K[z_row + c] = __float2half(code);
            bias += Score::Pair::FULL_WEIGHT ? code : __half2float(gate_q_h[c]) * code;
        }
        bias = warpReduceSum(bias);
        if (lane == 0) {
            K_bias[static_cast<size_t>(bh) * N + row] = bias;
        }
    }
}

/**
 * Key gradient kernel, the backward of key_codes_kernel: dZ_k = (dK + dK_bias x gate_q) x gate_k x sigma'(Z_k). Runs
 * once, after the attention kernel has added up dK and dK_bias over all query tiles. The grid is
 * [B * H, ceil(N / PROJ_TILE)].
 *
 * @tparam Score  score policy
 * @tparam CUBE_M cube width per head
 * @param Z_k      projected keys X @ W_k [B, N, H * cube_m]
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param dK       gradient of the key codes [B, N, H * cube_m]
 * @param dK_bias  gradient of the key biases [B * H, N], not read if the score has no bias gradient
 * @param dZ_k     gradient of Z_k, added to [B, N, H * cube_m]
 * @param d_gate_q gradient of gate_q, added to [H, cube_m]
 * @param d_gate_k gradient of gate_k, added to [H, cube_m]
 * @param N        sequence length
 * @param H        number of heads
 */
template <typename Score, int CUBE_M>
__global__ __launch_bounds__(PROJ_THREADS) void
key_codes_backward_kernel(const __half* __restrict__ Z_k, const __half* __restrict__ gate_q,
                          const __half* __restrict__ gate_k, const float* __restrict__ dK,
                          const float* __restrict__ dK_bias, float* __restrict__ dZ_k, float* __restrict__ d_gate_q,
                          float* __restrict__ d_gate_k, int N, int H) {
    constexpr int WARPS = PROJ_THREADS / 32;
    constexpr bool BIAS_GRAD = morph::has_bias_grad<Score>();

    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    const auto [bh, b, tid] = get_coords();
    const unsigned int warp = tid / 32;
    const unsigned int lane = tid & 31;
    const unsigned int batch = bh / static_cast<unsigned int>(H);
    const unsigned int head = bh % static_cast<unsigned int>(H);

    const int ldz = H * CUBE_M;
    const size_t first = static_cast<size_t>(batch) * N * ldz + head * CUBE_M;
    const float* dK_bias_h = dK_bias + static_cast<size_t>(bh) * N;

    const int row_start = static_cast<int>(b) * PROJ_TILE;
    const int row_end = min(row_start + PROJ_TILE, N);
    for (unsigned int c = lane; c < CUBE_M; c += 32) {
        const float g = __half2float(gate_k[head * CUBE_M + c]);
        const float w = Score::Pair::FULL_WEIGHT ? 1.0f : __half2float(gate_q[head * CUBE_M + c]);
        float d_self = 0.0f;
        float d_partner = 0.0f;
        for (int row = row_start + static_cast<int>(warp); row < row_end; row += WARPS) {
            const size_t i = first + static_cast<size_t>(row) * ldz + c;
            const float z = __half2float(Z_k[i]);
            const float phi = Score::Proj::project(z);
            const float d_bias = BIAS_GRAD ? dK_bias_h[row] : 0.0f;
            const float d_code = dK[i] + d_bias * w;
            d_self += d_code * phi;
            d_partner += d_bias * g * phi;
            dZ_k[i] += d_code * g * Score::Proj::grad(z);
        }
        atomicAdd(&d_gate_k[head * CUBE_M + c], d_self);
        if constexpr (BIAS_GRAD && !Score::Pair::FULL_WEIGHT) {
            atomicAdd(&d_gate_q[head * CUBE_M + c], d_partner);
        }
    }
}

/**
 * Launches the key code kernel for one score.
 *
 * @tparam Score  score policy
 * @tparam CUBE_M cube width per head
 * @param Z_k    projected keys X @ W_k [B, N, H * cube_m]
 * @param gate_q query gate [H, cube_m]
 * @param gate_k key gate [H, cube_m]
 * @param K      output key codes [B, N, H * cube_m]
 * @param K_bias output key biases [B * H, N]
 * @param B      batch size
 * @param N      sequence length
 * @param H      number of heads
 * @param stream stream to launch on
 * @throws std::runtime_error if a CUDA call fails
 */
template <typename Score, int CUBE_M>
static void launch_key_codes(const __half* Z_k, const __half* gate_q, const __half* gate_k, __half* K, float* K_bias,
                             const int B, const int N, const int H, cudaStream_t stream) {
    const auto kernel = key_codes_kernel<Score, CUBE_M>;
    dim3 grid(B * H, (N + PROJ_TILE - 1) / PROJ_TILE);
    dim3 block(PROJ_THREADS);

    kernel<<<grid, block, 0, stream>>>(Z_k, gate_q, gate_k, K, K_bias, N, H);

    STD_CUDA_KERNEL_LAUNCH_CHECK();
}

/**
 * Launches the key gradient kernel for one score.
 *
 * @tparam Score  score policy
 * @tparam CUBE_M cube width per head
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
 * @param stream   stream to launch on
 * @throws std::runtime_error if a CUDA call fails
 */
template <typename Score, int CUBE_M>
static void launch_key_codes_backward(const __half* Z_k, const __half* gate_q, const __half* gate_k, const float* dK,
                                      const float* dK_bias, float* dZ_k, float* d_gate_q, float* d_gate_k, const int B,
                                      const int N, const int H, cudaStream_t stream) {
    const auto kernel = key_codes_backward_kernel<Score, CUBE_M>;
    dim3 grid(B * H, (N + PROJ_TILE - 1) / PROJ_TILE);
    dim3 block(PROJ_THREADS);

    kernel<<<grid, block, 0, stream>>>(Z_k, gate_q, gate_k, dK, dK_bias, dZ_k, d_gate_q, d_gate_k, N, H);

    STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void key_codes_launcher(const __half* Z_k, const __half* gate_q, const __half* gate_k, __half* K, float* K_bias,
                        const int B, const int N, const int H, const int cube_m, const int head_dim_v,
                        const morph::ScoreKind score, cudaStream_t stream) {

    STD_TORCH_CHECK(B > 0 && N > 0 && H > 0, "Invalid dimensions");
    STD_TORCH_CHECK(Z_k && gate_q && gate_k && K && K_bias, "Null pointer");

    dispatch(score, cube_m, head_dim_v, N, [&](auto policy, auto config) {
        launch_key_codes<decltype(policy), decltype(config)::CUBE_M>(Z_k, gate_q, gate_k, K, K_bias, B, N, H, stream);
    });
}

void key_codes_backward_launcher(const __half* Z_k, const __half* gate_q, const __half* gate_k, const float* dK,
                                 const float* dK_bias, float* dZ_k, float* d_gate_q, float* d_gate_k, const int B,
                                 const int N, const int H, const int cube_m, const int head_dim_v,
                                 const morph::ScoreKind score, cudaStream_t stream) {

    STD_TORCH_CHECK(B > 0 && N > 0 && H > 0, "Invalid dimensions");
    STD_TORCH_CHECK(Z_k && gate_q && gate_k && dK && dK_bias && dZ_k && d_gate_q && d_gate_k, "Null pointer");

    dispatch(score, cube_m, head_dim_v, N, [&](auto policy, auto config) {
        launch_key_codes_backward<decltype(policy), decltype(config)::CUBE_M>(Z_k, gate_q, gate_k, dK, dK_bias, dZ_k,
                                                                              d_gate_q, d_gate_k, B, N, H, stream);
    });
}
