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
 * Shared dot product score
 * the weighted product sum_c w_c * z_ic * z_jc with w = gate_q * gate_k, where queries and keys share one projection.
 */
struct Shared {
    using Proj = Cube<CubeProjection::Identity>; /**< keeps the projected tokens as they are */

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
