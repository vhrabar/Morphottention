#ifndef MORPHOTTENTION_SCORES_CUH
#define MORPHOTTENTION_SCORES_CUH

#include "attention.cuh"
#include "cuda/morfology/cube.cuh"

#include <cuda_runtime.h>

#include <kernelkit/cuda/l1_tile.cuh>

namespace morph {

/**
 * Pair term r = sum_c q_c * k_c, computed on the tensor cores.
 */
struct DotPair {
    static constexpr bool FULL_WEIGHT = false; /**< each code holds one factor of w, its own gate */

    /**
     * Pair terms of two tiles. The caller synchronizes before and after.
     *
     * @tparam BR     query rows
     * @tparam BC     key rows
     * @tparam CUBE_M cube width per head
     * @tparam WARPS  warps per block
     * @param r output [BR, BC]
     * @param q query codes [BR, CUBE_M]
     * @param k key codes [BC, CUBE_M]
     */
    template <int BR, int BC, int CUBE_M, int WARPS>
    static __device__ __forceinline__ void forward(float* __restrict__ r, const __half* __restrict__ q,
                                                   const __half* __restrict__ k) {
        arch::impl::matmul<BR, BC, WARPS, true>(r, q, k, CUBE_M, CUBE_M, CUBE_M, BC);
    }

    /**
     * Gradients of the codes. The caller synchronizes before and after.
     *
     * @tparam BR     query rows
     * @tparam BC     key rows
     * @tparam CUBE_M cube width per head
     * @tparam WARPS  warps per block
     * @param dq gradient of q, added to [BR, CUBE_M]
     * @param dk gradient of k, overwritten [BC, CUBE_M]
     * @param dr gradient of r [BR, BC]
     * @param q  query codes [BR, CUBE_M]
     * @param k  key codes [BC, CUBE_M]
     */
    template <int BR, int BC, int CUBE_M, int WARPS>
    static __device__ __forceinline__ void backward(float* __restrict__ dq, float* __restrict__ dk,
                                                    const __half* __restrict__ dr, const __half* __restrict__ q,
                                                    const __half* __restrict__ k) {
        // dq += dr @ k
        arch::impl::matmul<BR, CUBE_M, WARPS, false, false, true>(dq, dr, k, BC, BC, CUBE_M, CUBE_M);
        // dk = dr.T @ q
        arch::impl::matmul<BC, CUBE_M, WARPS, false, true>(dk, dr, q, BR, BC, CUBE_M, CUBE_M);
    }
};

/**
 * Pair term r = sum_c |q_c - k_c|, computed by the KernelKit tile functions.
 */
struct L1Pair {
    static constexpr bool FULL_WEIGHT = true; /**< each code holds the full weight w, so both gates must be w */

    /**
     * Pair terms of two tiles. The caller synchronizes before and after.
     *
     * @tparam BR     query rows
     * @tparam BC     key rows
     * @tparam CUBE_M cube width per head
     * @tparam WARPS  warps per block
     * @param r output [BR, BC]
     * @param q query codes [BR, CUBE_M]
     * @param k key codes [BC, CUBE_M]
     */
    template <int BR, int BC, int CUBE_M, int WARPS>
    static __device__ __forceinline__ void forward(float* __restrict__ r, const __half* __restrict__ q,
                                                   const __half* __restrict__ k) {
        kernelkit::cuda::l1_tile<BR, BC, CUBE_M>(r, q, k);
    }

    /**
     * Gradients of the codes. The caller synchronizes before and after.
     *
     * @tparam BR     query rows
     * @tparam BC     key rows
     * @tparam CUBE_M cube width per head
     * @tparam WARPS  warps per block
     * @param dq gradient of q, added to [BR, CUBE_M]
     * @param dk gradient of k, overwritten [BC, CUBE_M]
     * @param dr gradient of r [BR, BC]
     * @param q  query codes [BR, CUBE_M]
     * @param k  key codes [BC, CUBE_M]
     */
    template <int BR, int BC, int CUBE_M, int WARPS>
    static __device__ __forceinline__ void backward(float* __restrict__ dq, float* __restrict__ dk,
                                                    const __half* __restrict__ dr, const __half* __restrict__ q,
                                                    const __half* __restrict__ k) {
        kernelkit::cuda::l1_tile_backward<BR, BC, CUBE_M, true>(dq, dk, dr, q, k);
    }
};

/**
 * Soft Hamming score
 * the negative distance -sum_c w_c * (a_c + b_c - 2 * a_c * b_c) with w = gate_q * gate_k.
 */
struct SoftHamming {
    using Proj = Cube<CubeProjection::Sigmoid>; /**< maps the projected tokens into the cube */
    using Pair = DotPair;                       /**< computes r and its gradients */

    static constexpr bool LINEAR = true;   /**< the derivatives are the constants D_R and D_BIAS */
    static constexpr float D_R = 2.0f;     /**< derivative of the score with respect to r */
    static constexpr float D_BIAS = -1.0f; /**< derivative of the score with respect to either bias */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r      product of the gated codes, sum_c w_c * a_c * b_c
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return score, 0 for equal binary codes and negative otherwise when w is positive
     */
    static __device__ __forceinline__ float value(const float r, const float q_bias, const float c_bias) {
        return 2.0f * r - q_bias - c_bias;
    }
};

/**
 * Product Jaccard score
 * the similarity sum_c w_c * a_c * b_c / sum_c w_c * (a_c + b_c - a_c * b_c) with w = gate_q * gate_k.
 */
struct ProductJaccard {
    using Proj = Cube<CubeProjection::Sigmoid>; /**< maps the projected tokens into the cube */
    using Pair = DotPair;                       /**< computes r and its gradients */

    static constexpr bool LINEAR = false; /**< the derivatives depend on the pair */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r      product of the gated codes, sum_c w_c * a_c * b_c
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return score in [0, 1], 1 for equal nonzero binary codes and 0 for disjoint ones
     */
    static __device__ __forceinline__ float value(const float r, const float q_bias, const float c_bias) {
        const float u = q_bias + c_bias - r;
        return u > 0.0f ? r / u : 0.0f;
    }

    /**
     * Derivative of the score with respect to r.
     *
     * @param r      product of the gated codes, sum_c w_c * a_c * b_c
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return (q_bias + c_bias) / (q_bias + c_bias - r)^2
     */
    static __device__ __forceinline__ float d_r(const float r, const float q_bias, const float c_bias) {
        const float u = q_bias + c_bias - r;
        return u > 0.0f ? (q_bias + c_bias) / (u * u) : 0.0f;
    }

    /**
     * Derivative of the score with respect to either bias.
     *
     * @param r      product of the gated codes, sum_c w_c * a_c * b_c
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return -r / (q_bias + c_bias - r)^2
     */
    static __device__ __forceinline__ float d_bias(const float r, const float q_bias, const float c_bias) {
        const float u = q_bias + c_bias - r;
        return u > 0.0f ? -r / (u * u) : 0.0f;
    }
};

/**
 * Shared dot product score
 * the weighted product sum_c w_c * z_ic * z_jc with w = gate_q * gate_k, where queries and keys share one projection.
 */
struct Shared {
    using Proj = Cube<CubeProjection::Identity>; /**< keeps the projected tokens as they are */
    using Pair = DotPair;                        /**< computes r and its gradients */

    static constexpr bool LINEAR = true;  /**< the derivatives are the constants D_R and D_BIAS */
    static constexpr float D_R = 1.0f;    /**< derivative of the score with respect to r */
    static constexpr float D_BIAS = 0.0f; /**< derivative of the score with respect to either bias */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r product of the gated codes, sum_c w_c * z_ic * z_jc
     * @return r
     */
    static __device__ __forceinline__ float value(const float r, float, float) {
        return r;
    }
};

/**
 * Separate dot product score
 * the weighted product sum_c w_c * q_ic * k_jc with w = gate_q * gate_k, where queries and keys have their own
 * projections.
 */
struct Separate {
    using Proj = Cube<CubeProjection::Identity>; /**< keeps the projected tokens as they are */
    using Pair = DotPair;                        /**< computes r and its gradients */

    static constexpr bool LINEAR = true;  /**< the derivatives are the constants D_R and D_BIAS */
    static constexpr float D_R = 1.0f;    /**< derivative of the score with respect to r */
    static constexpr float D_BIAS = 0.0f; /**< derivative of the score with respect to either bias */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r product of the gated codes, sum_c w_c * q_ic * k_jc
     * @return r
     */
    static __device__ __forceinline__ float value(const float r, float, float) {
        return r;
    }
};

/**
 * Weighted L1 score
 * the negative distance -sum_c w_c * |a_c - b_c|.
 */
struct WeightedL1 {
    using Proj = Cube<CubeProjection::Sigmoid>; /**< maps the projected tokens into the cube */
    using Pair = L1Pair;                        /**< computes r and its gradients */

    static constexpr bool LINEAR = true;  /**< the derivatives are the constants D_R and D_BIAS */
    static constexpr float D_R = -1.0f;   /**< derivative of the score with respect to r */
    static constexpr float D_BIAS = 0.0f; /**< derivative of the score with respect to either bias */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r distance of the weighted codes, sum_c |w_c * a_c - w_c * b_c|
     * @return -r
     */
    static __device__ __forceinline__ float value(const float r, float, float) {
        return -r;
    }
};

/**
 * Min/max Jaccard score
 * the similarity sum_c w_c * min(a_c, b_c) / sum_c w_c * max(a_c, b_c), computed as (t - r) / (t + r) with t = q_bias +
 * c_bias.
 */
struct MinMaxJaccard {
    using Proj = Cube<CubeProjection::Sigmoid>; /**< maps the projected tokens into the cube */
    using Pair = L1Pair;                        /**< computes r and its gradients */

    static constexpr bool LINEAR = false; /**< the derivatives depend on the pair */

    /**
     * Score of one query and key pair, before scaling.
     *
     * @param r      distance of the weighted codes, sum_c |w_c * a_c - w_c * b_c|
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return score in [0, 1], 1 for equal nonzero codes and 0 for disjoint ones
     */
    static __device__ __forceinline__ float value(const float r, const float q_bias, const float c_bias) {
        const float t = q_bias + c_bias;
        const float u = t + r;
        return u > 0.0f ? (t - r) / u : 0.0f;
    }

    /**
     * Derivative of the score with respect to r.
     *
     * @param r      distance of the weighted codes, sum_c |w_c * a_c - w_c * b_c|
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return -2 * t / (t + r)^2 with t = q_bias + c_bias
     */
    static __device__ __forceinline__ float d_r(const float r, const float q_bias, const float c_bias) {
        const float t = q_bias + c_bias;
        const float u = t + r;
        return u > 0.0f ? -2.0f * t / (u * u) : 0.0f;
    }

    /**
     * Derivative of the score with respect to either bias.
     *
     * @param r      distance of the weighted codes, sum_c |w_c * a_c - w_c * b_c|
     * @param q_bias query bias, sum_c w_c * a_c
     * @param c_bias key bias, sum_c w_c * b_c
     * @return 2 * r / (t + r)^2 with t = q_bias + c_bias
     */
    static __device__ __forceinline__ float d_bias(const float r, const float q_bias, const float c_bias) {
        const float u = q_bias + c_bias + r;
        return u > 0.0f ? 2.0f * r / (u * u) : 0.0f;
    }
};

/**
 * Whether the biases of a score have a gradient. Without one, the backward pass skips all of its bias terms.
 *
 * @tparam Score score policy
 * @return false if the derivative with respect to the biases is always 0
 */
template <typename Score>
constexpr bool has_bias_grad() {
    if constexpr (Score::LINEAR) {
        return Score::D_BIAS != 0.0f;
    } else {
        return true;
    }
}

} // namespace morph

#endif // MORPHOTTENTION_SCORES_CUH
