#ifndef MORPHOTTENTION_SCORES_CUH
#define MORPHOTTENTION_SCORES_CUH

#include "cuda/morfology/cube.cuh"

#include <cuda_runtime.h>

namespace morph {

/**
 * Soft Hamming score
 * the negative distance -sum_c w_c * (a_c + b_c - 2 * a_c * b_c) with w = gate_q * gate_k.
 */
struct SoftHamming {
    using Proj = Cube<CubeProjection::Sigmoid>; /**< maps the projected tokens into the cube */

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

} // namespace morph

#endif // MORPHOTTENTION_SCORES_CUH
