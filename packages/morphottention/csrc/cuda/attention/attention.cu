#include "attention.cuh"
#include "scores.cuh"

#include <cfloat>
#include <cstdint>

/**
 * Forward kernel. Each block handles BR query rows of one head and walks over all key/value tiles, keeping
 * a running softmax. The grid is [B * H, ceil(N / BR)].
 *
 * @tparam Score      score policy
 * @tparam HEAD_DIM_V value width per head
 * @tparam CUBE_M     cube width per head
 * @tparam BR         query rows per block
 * @tparam BC         key/value rows per tile
 * @tparam DC         token features staged at a time
 * @param X        tokens [B, N, D]
 * @param W_phi    query projection [D, H * cube_m]
 * @param W_k      key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v]
 * @param out      output [B, N, D]
 * @param lse      log2 of the softmax denominators [B * H, N]
 * @param B        batch size
 * @param N        sequence length
 * @param D        model dimension
 * @param H        number of heads
 * @param scale    softmax scale
 * @param scales   scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal   whether a token only attends to itself and earlier tokens
 * @param mask_diag whether a token is kept from attending to itself
 */
template <typename Score, int HEAD_DIM_V, int CUBE_M, int BR, int BC, int DC>
__global__ __launch_bounds__(BLOCK_SIZE) void
morpho_attention_forward_kernel(const __half* __restrict__ X, const __half* __restrict__ W_phi,
                                const __half* __restrict__ W_k, const __half* __restrict__ gate_q,
                                const __half* __restrict__ gate_k, const __half* __restrict__ W_V,
                                __half* __restrict__ out, float* lse, int B, int N, int D, int H, float scale,
                                const float* __restrict__ scales, bool causal, bool mask_diag) {

    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    auto [t, b, tid] = get_coords();
    const unsigned int warp = tid / 32;
    const unsigned int lane = tid & 31;

    const unsigned int bh = t;
    const unsigned int batch = bh / static_cast<unsigned int>(H);
    const unsigned int head = bh % static_cast<unsigned int>(H);

    const int q_row_start = static_cast<int>(b) * BR;
    const int q_row_end = min(q_row_start + BR, N);
    const int q_rows = q_row_end - q_row_start;
    if (q_rows <= 0) {
        return;
    }

    const int ldphi = H * CUBE_M;
    const int ldv = H * HEAD_DIM_V;

    const __half* X_b = X + batch * N * D;
    const __half* W_phi_h = W_phi + head * CUBE_M;
    const __half* W_k_h = W_k + head * CUBE_M;
    const __half* W_V_h = W_V + head * HEAD_DIM_V;
    const __half* gate_q_h = gate_q + head * CUBE_M;
    const __half* gate_k_h = gate_k + head * CUBE_M;
    __half* out_s = out + batch * N * D + head * HEAD_DIM_V;
    float* lse_s = lse + bh * N;

    using Mem = ForwardSmem<HEAD_DIM_V, CUBE_M, BR, BC, DC>;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* q_mem = reinterpret_cast<__half*>(smem + Mem::Q);
    auto* k_mem = reinterpret_cast<__half*>(smem + Mem::K);
    auto* v_mem = reinterpret_cast<__half*>(smem + Mem::V);
    auto* xt_mem = reinterpret_cast<__half*>(smem + Mem::XT);
    auto* p_h_mem = reinterpret_cast<__half*>(smem + Mem::P);
    auto* s_mem = reinterpret_cast<float*>(smem + Mem::S);
    auto* z_mem = s_mem;                       // Z stage [max(BR,BC), CUBE_M]
    auto* vf_mem = z_mem + Mem::ROWS * CUBE_M; // V stage [BC, HEAD_DIM_V]
    auto* o_acc = reinterpret_cast<float*>(smem + Mem::O);
    auto* max_mem = reinterpret_cast<float*>(smem + Mem::MAX);
    auto* lse_mem = reinterpret_cast<float*>(smem + Mem::LSE);
    auto* corr_mem = reinterpret_cast<float*>(smem + Mem::CORR);
    auto* qbias_mem = reinterpret_cast<float*>(smem + Mem::QBIAS);
    auto* cbias_mem = reinterpret_cast<float*>(smem + Mem::CBIAS);

    // Reset the accumulators.
    for (unsigned int i = tid; i < BR * HEAD_DIM_V; i += blockDim.x) {
        o_acc[i] = 0.0f;
    }
    for (unsigned int row = tid; row < BR; row += blockDim.x) {
        max_mem[row] = -FLT_MAX;
        lse_mem[row] = 0.0f;
    }

    // Codes that hold the full weight need no partner gate in the bias.
    const __half* q_partner = Score::Pair::FULL_WEIGHT ? nullptr : gate_k_h;
    const __half* k_partner = Score::Pair::FULL_WEIGHT ? nullptr : gate_q_h;

    // q = gate_q * Proj(x_q @ W_phi), q_bias = q . gate_k
    arch::impl::project_tokens<BR, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + q_row_start * D, W_phi_h, W_V_h, xt_mem, z_mem,
                                                                  nullptr, q_rows, D, ldphi, ldv, tid);
    arch::impl::gate_phi<BR, CUBE_M, WARPS, typename Score::Proj>(z_mem, gate_q_h, q_partner, q_mem, qbias_mem, warp,
                                                                  lane);

    const float scale_h = scales ? scale * scales[head] : scale;
    const float scale_log2 = scale_h * LOG2E;

    // Walk over the key/value tiles.
    unsigned int n_tiles = (static_cast<unsigned int>(N) + BC - 1) / BC;
    const int q_global_max = q_row_start + q_rows - 1;
    if (causal) {
        // Later tiles are fully masked.
        n_tiles = min(n_tiles, static_cast<unsigned int>(q_global_max) / BC + 1u);
    }

    for (unsigned int tile = 0; tile < n_tiles; tile++) {
        const int kv_block_start = static_cast<int>(tile) * BC;
        const int kv_valid = min(BC, N - kv_block_start);

        // k = gate_k * Proj(x_k @ W_k), c_bias = k . gate_q, v = x_k @ W_V
        arch::impl::project_tokens<BC, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + kv_block_start * D, W_k_h, W_V_h, xt_mem,
                                                                      z_mem, vf_mem, kv_valid, D, ldphi, ldv, tid);
        arch::impl::gate_phi<BC, CUBE_M, WARPS, typename Score::Proj>(z_mem, gate_k_h, k_partner, k_mem, cbias_mem,
                                                                      warp, lane);
        for (unsigned int i = tid; i < BC * HEAD_DIM_V; i += blockDim.x) {
            v_mem[i] = __float2half(vf_mem[i]);
        }
        __syncthreads();

        // S_raw = Pair(q, k)
        Score::Pair::template forward<BR, BC, CUBE_M>(s_mem, q_mem, k_mem);
        __syncthreads();

        // S = Score(S_raw, q_bias, c_bias) * scale * log2(e). Masked entries become -FLT_MAX.
        for (unsigned int row = 0; row < BR / WARPS; row++) {
            const unsigned int row_cor = row + warp * (BR / WARPS);
            const int q_global = q_row_start + static_cast<int>(row_cor);

            float tile_max = -FLT_MAX;
            for (unsigned int c = lane; c < BC; c += 32) {
                float s = Score::value(s_mem[row_cor * BC + c], qbias_mem[row_cor], cbias_mem[c]) * scale_log2;
                const int k_global = kv_block_start + static_cast<int>(c);

                bool drop = (static_cast<int>(c) >= kv_valid) || (static_cast<int>(row_cor) >= q_rows);
                if (causal && k_global > q_global)
                    drop = true;
                if (mask_diag && k_global == q_global)
                    drop = true;

                s = drop ? -FLT_MAX : s;
                s_mem[row_cor * BC + c] = s;
                tile_max = fmaxf(tile_max, s);
            }
            tile_max = warpMax(tile_max);

            const float max_prev = max_mem[row_cor];
            const float lse_prev = lse_mem[row_cor];
            const float max_new = fmaxf(max_prev, tile_max);
            const float corr = exp2f(max_prev - max_new);

            float partial = 0.0f;
            for (unsigned int c = lane; c < BC; c += 32) {
                const float s = s_mem[row_cor * BC + c];
                const float p = (s == -FLT_MAX) ? 0.0f : exp2f(s - max_new);
                p_h_mem[row_cor * BC + c] = __float2half(p);
                partial += p;
            }
            const float lse_new = lse_prev * corr + warpAllReduceSum(partial);

            if (lane == 0) {
                corr_mem[row_cor] = corr;
                lse_mem[row_cor] = lse_new;
                max_mem[row_cor] = max_new;
            }
        }
        __syncthreads();

        // O = corr * O + P @ v
        for (unsigned int i = tid; i < BR * HEAD_DIM_V; i += blockDim.x) {
            o_acc[i] *= corr_mem[i / HEAD_DIM_V];
        }
        __syncthreads();
        arch::impl::matmul<BR, HEAD_DIM_V, WARPS, false, false, true>(o_acc, p_h_mem, v_mem, BC, BC, HEAD_DIM_V,
                                                                      HEAD_DIM_V);
        __syncthreads();
    }

    // Normalize and write the result.
    for (unsigned int row = 0; row < BR / WARPS; row++) {
        const unsigned int row_cor = row + warp * (BR / WARPS);
        const unsigned int g_row = q_row_start + row_cor;
        if (row_cor >= static_cast<unsigned int>(q_rows) || g_row >= static_cast<unsigned int>(N)) {
            continue;
        }
        const float denom = lse_mem[row_cor];
        const float inv = (denom > 0.0f) ? 1.0f / denom : 0.0f;
        for (unsigned int d = lane; d < HEAD_DIM_V; d += 32) {
            out_s[g_row * D + d] = __float2half(o_acc[row_cor * HEAD_DIM_V + d] * inv);
        }
        if (lane == 0) {
            lse_s[g_row] = (denom > 0.0f) ? max_mem[row_cor] + log2f(denom) : -FLT_MAX;
        }
    }
}

/**
 * Backward kernel. Recomputes the attention weights from lse and adds all gradients to global memory with atomics,
 * so the gradient buffers must be zeroed first. The grid is [B * H, ceil(N / BR)].
 *
 * @tparam Score      score policy
 * @tparam HEAD_DIM_V value width per head
 * @tparam CUBE_M     cube width per head
 * @tparam BR         query rows per block
 * @tparam BC         key/value rows per tile
 * @tparam DC         token features staged at a time
 * @param grad_out gradient of the output [B, N, D]
 * @param X        tokens [B, N, D]
 * @param W_phi    query projection [D, H * cube_m]
 * @param W_k      key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v]
 * @param out      output of the forward kernel [B, N, D]
 * @param lse      denominators of the forward kernel [B * H, N]
 * @param dX       token gradient, added to [B, N, D]
 * @param dW_phi   gradient of W_phi, added to [D, H * cube_m]
 * @param dW_k     gradient of W_k, added to [D, H * cube_m], dW_phi itself when the score shares the projection
 * @param d_gate_q gradient of gate_q, added to [H, cube_m]
 * @param d_gate_k gradient of gate_k, added to [H, cube_m]
 * @param dW_V     gradient of W_V, added to [D, H * head_dim_v]
 * @param d_scales gradient of scales, added to [H], or nullptr if scales is
 * @param B        batch size
 * @param N        sequence length
 * @param D        model dimension
 * @param H        number of heads
 * @param scale    softmax scale
 * @param scales   scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal   whether a token only attends to itself and earlier tokens
 * @param mask_diag whether a token is kept from attending to itself
 */
template <typename Score, int HEAD_DIM_V, int CUBE_M, int BR, int BC, int DC>
__global__ __launch_bounds__(BLOCK_SIZE) void morpho_attention_backward_kernel(
    const __half* __restrict__ grad_out, const __half* __restrict__ X, const __half* __restrict__ W_phi,
    const __half* __restrict__ W_k, const __half* __restrict__ gate_q, const __half* __restrict__ gate_k,
    const __half* __restrict__ W_V, const __half* __restrict__ out, const float* __restrict__ lse,
    float* __restrict__ dX, float* dW_phi, float* dW_k, float* __restrict__ d_gate_q, float* __restrict__ d_gate_k,
    float* __restrict__ dW_V, float* __restrict__ d_scales, int B, int N, int D, int H, float scale,
    const float* __restrict__ scales, bool causal, bool mask_diag) {

    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    const auto [t, b, tid] = get_coords();
    const unsigned int warp = tid / 32;
    const unsigned int lane = tid & 31;

    const unsigned int bh = t;
    const unsigned int batch = bh / static_cast<unsigned int>(H);
    const unsigned int head = bh % static_cast<unsigned int>(H);

    const int q_row_start = static_cast<int>(b) * BR;
    const int q_row_end = min(q_row_start + BR, N);
    const int q_rows = q_row_end - q_row_start;
    if (q_rows <= 0) {
        return;
    }

    const int ldphi = H * CUBE_M;
    const int ldv = H * HEAD_DIM_V;

    const __half* X_b = X + batch * N * D;
    const __half* W_phi_h = W_phi + head * CUBE_M;
    const __half* W_k_h = W_k + head * CUBE_M;
    const __half* W_V_h = W_V + head * HEAD_DIM_V;
    const __half* gate_q_h = gate_q + head * CUBE_M;
    const __half* gate_k_h = gate_k + head * CUBE_M;
    const __half* dO_s = grad_out + batch * N * D + head * HEAD_DIM_V;
    const __half* out_s = out + batch * N * D + head * HEAD_DIM_V;
    const float* lse_s = lse + bh * N;
    float* dX_s = dX + batch * N * D;
    float* dW_phi_h = dW_phi + head * CUBE_M;     // [D, CUBE_M] head slice, ld = ldphi
    float* dW_k_h = dW_k + head * CUBE_M;         // [D, CUBE_M] head slice, ld = ldphi, may be dW_phi_h
    float* dW_V_h = dW_V + head * HEAD_DIM_V;     // [D, HEAD_DIM_V] head slice, ld = ldv
    float* d_gate_q_h = d_gate_q + head * CUBE_M; // [CUBE_M]
    float* d_gate_k_h = d_gate_k + head * CUBE_M; // [CUBE_M]

    using Mem = BackwardSmem<HEAD_DIM_V, CUBE_M, BR, BC, DC>;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* q_mem = reinterpret_cast<__half*>(smem + Mem::Q);
    auto* do_mem = reinterpret_cast<__half*>(smem + Mem::DO);
    auto* k_mem = reinterpret_cast<__half*>(smem + Mem::K);
    auto* dz_mem = reinterpret_cast<__half*>(smem + Mem::DZ);
    auto* z_mem = reinterpret_cast<__half*>(smem + Mem::Z);
    auto* v_mem = reinterpret_cast<__half*>(smem + Mem::V);
    auto* dv_mem = reinterpret_cast<__half*>(smem + Mem::DV);
    auto* p_h_mem = reinterpret_cast<__half*>(smem + Mem::P);
    auto* xt_mem = reinterpret_cast<__half*>(smem + Mem::XT);
    auto* s_mem = reinterpret_cast<float*>(smem + Mem::S);
    auto* t_mem = reinterpret_cast<float*>(smem + Mem::T);
    auto* dq_acc = reinterpret_cast<float*>(smem + Mem::DQ);
    auto* lse_mem = reinterpret_cast<float*>(smem + Mem::LSE);
    auto* delta_mem = reinterpret_cast<float*>(smem + Mem::DELTA);
    auto* qbias_mem = reinterpret_cast<float*>(smem + Mem::QBIAS);
    auto* dqbias_mem = reinterpret_cast<float*>(smem + Mem::DQBIAS);
    auto* cbias_mem = reinterpret_cast<float*>(smem + Mem::CBIAS);
    auto* dcbias_mem = reinterpret_cast<float*>(smem + Mem::DCBIAS);

    for (unsigned int i = tid; i < BR * CUBE_M; i += blockDim.x) {
        dq_acc[i] = 0.0f;
    }
    for (unsigned int i = tid; i < BR; i += blockDim.x) {
        dqbias_mem[i] = 0.0f;
    }

    // Codes that hold the full weight need no partner gate in the bias.
    const __half* q_partner = Score::Pair::FULL_WEIGHT ? nullptr : gate_k_h;
    const __half* k_partner = Score::Pair::FULL_WEIGHT ? nullptr : gate_q_h;

    // q = gate_q * Proj(x_q @ W_phi), q_bias = q . gate_k
    arch::impl::project_tokens<BR, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + q_row_start * D, W_phi_h, W_V_h, xt_mem, s_mem,
                                                                  nullptr, q_rows, D, ldphi, ldv, tid);
    arch::impl::gate_phi<BR, CUBE_M, WARPS, typename Score::Proj>(s_mem, gate_q_h, q_partner, q_mem, qbias_mem, warp,
                                                                  lane);

    // Load dO, with zeros past the last token.
    for (unsigned int i = tid; i < BR * HEAD_DIM_V; i += blockDim.x) {
        const unsigned int r = i / HEAD_DIM_V;
        const unsigned int d = i % HEAD_DIM_V;
        const int g_row = q_row_start + static_cast<int>(r);
        do_mem[i] = (static_cast<int>(r) < q_rows && g_row < N) ? dO_s[g_row * D + d] : __float2half(0.0f);
    }
    __syncthreads();

    // lse_i and delta_i = sum_d (dO_i * O_i)
    for (unsigned int row = 0; row < BR / WARPS; row++) {
        const unsigned int row_cor = row + warp * (BR / WARPS);
        const int g_row = q_row_start + static_cast<int>(row_cor);
        const bool valid = (static_cast<int>(row_cor) < q_rows) && (g_row < N);

        float d_acc = 0.0f;
        if (valid) {
            for (unsigned int d = lane; d < HEAD_DIM_V; d += 32) {
                d_acc += __half2float(do_mem[row_cor * HEAD_DIM_V + d]) * __half2float(out_s[g_row * D + d]);
            }
        }
        d_acc = warpAllReduceSum(d_acc);
        if (lane == 0) {
            delta_mem[row_cor] = d_acc;
            lse_mem[row_cor] = valid ? lse_s[g_row] : -FLT_MAX;
        }
    }
    __syncthreads();

    // Recompute P from lse, one key/value tile at a time.
    unsigned int n_tiles = (static_cast<unsigned int>(N) + BC - 1) / BC;
    const int q_global_max = q_row_start + q_rows - 1;
    if (causal) {
        n_tiles = min(n_tiles, static_cast<unsigned int>(q_global_max) / BC + 1u);
    }

    const float scale_h = scales ? scale * scales[head] : scale;
    const float scale_log2 = scale_h * LOG2E;

    for (unsigned int tile = 0; tile < n_tiles; tile++) {
        const int kv_block_start = static_cast<int>(tile) * BC;
        const int kv_valid = min(BC, N - kv_block_start);

        // k = gate_k * Proj(x_k @ W_k), c_bias = k . gate_q, v = x_k @ W_V
        arch::impl::project_tokens<BC, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + kv_block_start * D, W_k_h, W_V_h, xt_mem,
                                                                      s_mem, t_mem, kv_valid, D, ldphi, ldv, tid);
        arch::impl::gate_phi<BC, CUBE_M, WARPS, typename Score::Proj>(s_mem, gate_k_h, k_partner, k_mem, cbias_mem,
                                                                      warp, lane);
        for (unsigned int i = tid; i < BC * CUBE_M; i += blockDim.x) {
            z_mem[i] = __float2half(s_mem[i]);
        }
        for (unsigned int i = tid; i < BC * HEAD_DIM_V; i += blockDim.x) {
            v_mem[i] = __float2half(t_mem[i]);
        }
        __syncthreads();

        // S_raw = Pair(q, k)
        Score::Pair::template forward<BR, BC, CUBE_M>(s_mem, q_mem, k_mem);
        __syncthreads();

        // P = exp2(S - lse). Masked entries become 0.
        for (unsigned int row = 0; row < BR / WARPS; row++) {
            const unsigned int row_cor = row + warp * (BR / WARPS);
            const int q_global = q_row_start + static_cast<int>(row_cor);
            const float lse_i = lse_mem[row_cor];

            for (unsigned int c = lane; c < BC; c += 32) {
                const float s = Score::value(s_mem[row_cor * BC + c], qbias_mem[row_cor], cbias_mem[c]) * scale_log2;
                const int k_global = kv_block_start + static_cast<int>(c);

                bool drop = (static_cast<int>(c) >= kv_valid) || (static_cast<int>(row_cor) >= q_rows);
                if (causal && k_global > q_global)
                    drop = true;
                if (mask_diag && k_global == q_global)
                    drop = true;

                const float p = (drop || lse_i == -FLT_MAX) ? 0.0f : exp2f(s - lse_i);
                p_h_mem[row_cor * BC + c] = __float2half(p);
            }
        }
        __syncthreads();

        // dP = dO @ v.T
        arch::impl::matmul<BR, BC, WARPS, true>(s_mem, do_mem, v_mem, HEAD_DIM_V, HEAD_DIM_V, HEAD_DIM_V, BC);
        // dV = P.T @ dO
        arch::impl::matmul<BC, HEAD_DIM_V, WARPS, false, true>(t_mem, p_h_mem, do_mem, BR, BC, HEAD_DIM_V, HEAD_DIM_V);
        __syncthreads();
        // dV takes the place of v, which is no longer needed.
        for (unsigned int i = tid; i < BC * HEAD_DIM_V; i += blockDim.x) {
            dv_mem[i] = __float2half(t_mem[i]);
        }

        if constexpr (Score::LINEAR) {
            // dS = P * (dP - delta), dq_bias += D_BIAS * scale_h * sum_j dS
            for (unsigned int row = 0; row < BR / WARPS; row++) {
                const unsigned int row_cor = row + warp * (BR / WARPS);
                const float delta_i = delta_mem[row_cor];
                float row_sum = 0.0f;

                for (unsigned int c = lane; c < BC; c += 32) {
                    const float p = __half2float(p_h_mem[row_cor * BC + c]);
                    const float ds = p * (s_mem[row_cor * BC + c] - delta_i);
                    s_mem[row_cor * BC + c] = ds;
                    row_sum += ds;
                }

                row_sum = warpAllReduceSum(row_sum);
                if (lane == 0) {
                    dqbias_mem[row_cor] += Score::D_BIAS * scale_h * row_sum;
                }
            }
            __syncthreads();

            // dc_bias = D_BIAS * scale_h * sum_i dS
            for (unsigned int c = tid; c < BC; c += blockDim.x) {
                float col = 0.0f;
                for (unsigned int r = 0; r < BR; r++) {
                    col += s_mem[r * BC + c];
                }
                dcbias_mem[c] = Score::D_BIAS * scale_h * col;
            }
            __syncthreads();

            // dS_raw = D_R * scale_h * dS, in place of P.
            for (unsigned int i = tid; i < BR * BC; i += blockDim.x) {
                p_h_mem[i] = __float2half(Score::D_R * scale_h * s_mem[i]);
            }
            __syncthreads();
        } else {
            // S_raw once more, since its tile was reused. The V stage is free now.
            __syncthreads();
            Score::Pair::template forward<BR, BC, CUBE_M>(t_mem, q_mem, k_mem);
            __syncthreads();

            // dS = P * (dP - delta), dS_raw = d_r * scale * dS in place of P, dq_bias += scale * sum_j d_bias * dS
            float d_scale = 0.0f;
            for (unsigned int row = 0; row < BR / WARPS; row++) {
                const unsigned int row_cor = row + warp * (BR / WARPS);
                const float delta_i = delta_mem[row_cor];
                const float q_bias = qbias_mem[row_cor];
                float row_sum = 0.0f;

                for (unsigned int c = lane; c < BC; c += 32) {
                    const unsigned int i = row_cor * BC + c;
                    const float r = t_mem[i];
                    const float ds = __half2float(p_h_mem[i]) * (s_mem[i] - delta_i);
                    const float d_bias = Score::d_bias(r, q_bias, cbias_mem[c]) * scale_h * ds;
                    d_scale += Score::value(r, q_bias, cbias_mem[c]) * ds;
                    p_h_mem[i] = __float2half(Score::d_r(r, q_bias, cbias_mem[c]) * scale_h * ds);
                    s_mem[i] = d_bias;
                    row_sum += d_bias;
                }

                row_sum = warpAllReduceSum(row_sum);
                if (lane == 0) {
                    dqbias_mem[row_cor] += row_sum;
                }
            }
            if (d_scales) {
                d_scale = warpAllReduceSum(d_scale);
                if (lane == 0) {
                    atomicAdd(&d_scales[head], scale * d_scale);
                }
            }
            __syncthreads();

            // dc_bias = scale * sum_i d_bias * dS
            for (unsigned int c = tid; c < BC; c += blockDim.x) {
                float col = 0.0f;
                for (unsigned int r = 0; r < BR; r++) {
                    col += s_mem[r * BC + c];
                }
                dcbias_mem[c] = col;
            }
            __syncthreads();
        }

        // dq += and dk = the gradients of S_raw, times dS_raw
        Score::Pair::template backward<BR, BC, CUBE_M>(dq_acc, t_mem, p_h_mem, q_mem, k_mem);
        __syncthreads();

        // Gradients through the key and value projections.
        arch::impl::gate_phi_bwd<BC, CUBE_M, WARPS, typename Score::Proj>(z_mem, gate_k_h, k_partner, t_mem, dcbias_mem,
                                                                          dz_mem, d_gate_k_h, d_gate_q_h, warp, lane);
        arch::impl::project_tokens_bwd<BC, CUBE_M, HEAD_DIM_V, DC, WARPS>(
            X_b + kv_block_start * D, W_k_h, W_V_h, dz_mem, dv_mem, dX_s + kv_block_start * D, dW_k_h, dW_V_h, xt_mem,
            s_mem, t_mem, kv_valid, D, ldphi, ldv, tid);
    }

    // Gradients through the query projection, once all key/value tiles have been added up.
    arch::impl::project_tokens<BR, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + q_row_start * D, W_phi_h, W_V_h, xt_mem, s_mem,
                                                                  nullptr, q_rows, D, ldphi, ldv, tid);
    for (unsigned int i = tid; i < BR * CUBE_M; i += blockDim.x) {
        z_mem[i] = __float2half(s_mem[i]);
    }
    __syncthreads();
    arch::impl::gate_phi_bwd<BR, CUBE_M, WARPS, typename Score::Proj>(z_mem, gate_q_h, q_partner, dq_acc, dqbias_mem,
                                                                      dz_mem, d_gate_q_h, d_gate_k_h, warp, lane);
    arch::impl::project_tokens_bwd<BR, CUBE_M, HEAD_DIM_V, DC, WARPS>(X_b + q_row_start * D, W_phi_h, W_V_h, dz_mem,
                                                                      nullptr, dX_s + q_row_start * D, dW_phi_h, dW_V_h,
                                                                      xt_mem, s_mem, t_mem, q_rows, D, ldphi, ldv, tid);
}

/**
 * Launches the forward kernel for one score.
 *
 * @tparam Score score policy
 * @param X        tokens [B, N, D]
 * @param W_phi    query projection [D, H * cube_m]
 * @param W_k      key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v]
 * @param out      output [B, N, D]
 * @param lse      log2 of the softmax denominators [B * H, N]
 * @param B        batch size
 * @param N        sequence length
 * @param D        model dimension
 * @param H        number of heads
 * @param scale    softmax scale
 * @param scales   scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal   whether a token only attends to itself and earlier tokens
 * @param mask_diag whether a token is kept from attending to itself
 * @param stream   stream to launch on
 * @throws std::runtime_error if a CUDA call fails or the device has too little shared memory
 */
template <typename Score>
static void launch_forward(const __half* X, const __half* W_phi, const __half* W_k, const __half* gate_q,
                           const __half* gate_k, const __half* W_V, __half* out, float* lse, const int B, const int N,
                           const int D, const int H, const float scale, const float* scales, const bool causal,
                           const bool mask_diag, cudaStream_t stream) {
    const auto kernel = morpho_attention_forward_kernel<Score, HEAD_DIM_V_FWD, CUBE_M_FWD, BR_FWD, BC_FWD, DC_FWD>;

    configure_kernel_smem(kernel, FwdSmem::BYTES, "forward_kernel");

    dim3 grid(B * H, (N + BR_FWD - 1) / BR_FWD);
    dim3 block(BLOCK_SIZE);

    kernel<<<grid, block, FwdSmem::BYTES, stream>>>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale,
                                                    scales, causal, mask_diag);

    STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_forward_kernel_launcher(const __half* X, const __half* W_phi, const __half* W_k, const __half* gate_q,
                                       const __half* gate_k, const __half* W_V, __half* out, float* lse, const int B,
                                       const int N, const int D, const int H, const int cube_m, const int head_dim_v,
                                       const float scale, const float* scales, const bool causal, const bool mask_diag,
                                       const morph::ScoreKind score, cudaStream_t stream) {

    STD_TORCH_CHECK(B > 0 && N > 0 && D > 0 && H > 0, "Invalid dimensions");
    STD_TORCH_CHECK(D % H == 0, "D must be divisible by H");
    STD_TORCH_CHECK(H * head_dim_v == D, "H * head_dim_v must equal D");
    STD_TORCH_CHECK(cube_m == CUBE_M_FWD && head_dim_v == HEAD_DIM_V_FWD,
                    "kernel built for fixed (cube_m, head_dim_v)");
    STD_TORCH_CHECK(X && W_phi && W_k && gate_q && gate_k && W_V && out && lse, "Null pointer");

    switch (score) {
    case morph::ScoreKind::SoftHamming:
        launch_forward<morph::SoftHamming>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales,
                                           causal, mask_diag, stream);
        return;
    case morph::ScoreKind::Shared:
        launch_forward<morph::Shared>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales, causal,
                                      mask_diag, stream);
        return;
    case morph::ScoreKind::Separate:
        launch_forward<morph::Separate>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales, causal,
                                        mask_diag, stream);
        return;
    case morph::ScoreKind::ProductJaccard:
        launch_forward<morph::ProductJaccard>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales,
                                              causal, mask_diag, stream);
        return;
    case morph::ScoreKind::WeightedL1:
        launch_forward<morph::WeightedL1>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales,
                                          causal, mask_diag, stream);
        return;
    case morph::ScoreKind::MinMaxJaccard:
        launch_forward<morph::MinMaxJaccard>(X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, B, N, D, H, scale, scales,
                                             causal, mask_diag, stream);
        return;
    }
    STD_TORCH_CHECK(false, "Unknown score ", static_cast<int64_t>(score));
}

/**
 * Launches the backward kernel for one score. The arguments are checked by attention_backward_kernel_launcher.
 *
 * @tparam Score score policy
 * @param grad_out gradient of the output [B, N, D]
 * @param X        tokens [B, N, D]
 * @param W_phi    query projection [D, H * cube_m]
 * @param W_k      key projection [D, H * cube_m], W_phi itself when the score shares the projection
 * @param gate_q   query gate [H, cube_m]
 * @param gate_k   key gate [H, cube_m]
 * @param W_V      value projection [D, H * head_dim_v]
 * @param out      output of the forward kernel [B, N, D]
 * @param lse      denominators of the forward kernel [B * H, N]
 * @param dX       token gradient, added to [B, N, D]
 * @param dW_phi   gradient of W_phi, added to [D, H * cube_m]
 * @param dW_k     gradient of W_k, added to [D, H * cube_m], dW_phi itself when the score shares the projection
 * @param d_gate_q gradient of gate_q, added to [H, cube_m]
 * @param d_gate_k gradient of gate_k, added to [H, cube_m]
 * @param dW_V     gradient of W_V, added to [D, H * head_dim_v]
 * @param d_scales gradient of scales, added to [H], or nullptr if scales is
 * @param B        batch size
 * @param N        sequence length
 * @param D        model dimension
 * @param H        number of heads
 * @param scale    softmax scale
 * @param scales   scale of each head, multiplied by scale [H], or nullptr for scale alone
 * @param causal   whether a token only attends to itself and earlier tokens
 * @param mask_diag whether a token is kept from attending to itself
 * @param stream   stream to launch on
 * @throws std::runtime_error if a CUDA call fails or the device has too little shared memory
 */
template <typename Score>
static void launch_backward(const __half* grad_out, const __half* X, const __half* W_phi, const __half* W_k,
                            const __half* gate_q, const __half* gate_k, const __half* W_V, const __half* out,
                            const float* lse, float* dX, float* dW_phi, float* dW_k, float* d_gate_q, float* d_gate_k,
                            float* dW_V, float* d_scales, const int B, const int N, const int D, const int H,
                            const float scale, const float* scales, const bool causal, const bool mask_diag,
                            cudaStream_t stream) {
    const auto kernel = morpho_attention_backward_kernel<Score, HEAD_DIM_V_FWD, CUBE_M_FWD, BR_BWD, BC_BWD, DC_BWD>;

    configure_kernel_smem(kernel, BwdSmem::BYTES, "backward_kernel");

    dim3 grid(B * H, (N + BR_BWD - 1) / BR_BWD);
    dim3 block(BLOCK_SIZE);

    kernel<<<grid, block, BwdSmem::BYTES, stream>>>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi,
                                                    dW_k, d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales,
                                                    causal, mask_diag);

    STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void attention_backward_kernel_launcher(const __half* grad_out, const __half* X, const __half* W_phi, const __half* W_k,
                                        const __half* gate_q, const __half* gate_k, const __half* W_V,
                                        const __half* out, const float* lse, float* dX, float* dW_phi, float* dW_k,
                                        float* d_gate_q, float* d_gate_k, float* dW_V, float* d_scales, const int B,
                                        const int N, const int D, const int H, const int cube_m, const int head_dim_v,
                                        const float scale, const float* scales, const bool causal, const bool mask_diag,
                                        const morph::ScoreKind score, cudaStream_t stream) {

    STD_TORCH_CHECK(B > 0 && N > 0 && D > 0 && H > 0, "Invalid dimensions");
    STD_TORCH_CHECK(D % H == 0, "D must be divisible by H");
    STD_TORCH_CHECK(H * head_dim_v == D, "H * head_dim_v must equal D");
    STD_TORCH_CHECK(cube_m == CUBE_M_FWD && head_dim_v == HEAD_DIM_V_FWD,
                    "kernel built for fixed (cube_m, head_dim_v)");
    STD_TORCH_CHECK(grad_out && X && W_phi && W_k && gate_q && gate_k && W_V && out && lse, "Null input pointer");
    STD_TORCH_CHECK(dX && dW_phi && dW_k && d_gate_q && d_gate_k && dW_V, "Null grad pointer");
    STD_TORCH_CHECK((scales == nullptr) == (d_scales == nullptr), "scales and d_scales go together");

    switch (score) {
    case morph::ScoreKind::SoftHamming:
        launch_backward<morph::SoftHamming>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                            d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal,
                                            mask_diag, stream);
        return;
    case morph::ScoreKind::Shared:
        launch_backward<morph::Shared>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                       d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal, mask_diag,
                                       stream);
        return;
    case morph::ScoreKind::Separate:
        launch_backward<morph::Separate>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                         d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal,
                                         mask_diag, stream);
        return;
    case morph::ScoreKind::ProductJaccard:
        launch_backward<morph::ProductJaccard>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                               d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal,
                                               mask_diag, stream);
        return;
    case morph::ScoreKind::WeightedL1:
        launch_backward<morph::WeightedL1>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                           d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal,
                                           mask_diag, stream);
        return;
    case morph::ScoreKind::MinMaxJaccard:
        launch_backward<morph::MinMaxJaccard>(grad_out, X, W_phi, W_k, gate_q, gate_k, W_V, out, lse, dX, dW_phi, dW_k,
                                              d_gate_q, d_gate_k, dW_V, d_scales, B, N, D, H, scale, scales, causal,
                                              mask_diag, stream);
        return;
    }
    STD_TORCH_CHECK(false, "Unknown score ", static_cast<int64_t>(score));
}
