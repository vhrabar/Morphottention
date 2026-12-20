#ifndef MORPHOTTENTION_SOFTMORPH_CUH
#define MORPHOTTENTION_SOFTMORPH_CUH

#include "cube.cuh"

#include <cuda_fp16.h>

namespace morph {

/**
 * Tropical product, which is ordinary addition.
 *
 * @param s score
 * @param v value
 * @return s + v
 */
__device__ __forceinline__ float trop_add(const float s, const float v) {
    return s + v;
}

/** Running log-sum-exp, equal to m + log(l). */
struct SoftLSE {
    float m; /**< largest term so far */
    float l; /**< sum of exp(term - m) */
};

/**
 * Empty accumulator.
 *
 * @return accumulator without terms
 */
__device__ __forceinline__ SoftLSE lse_init() {
    SoftLSE acc;
    acc.m = -INFINITY;
    acc.l = 0.0f;
    return acc;
}

/**
 * Adds one term to an accumulator.
 *
 * @param acc accumulator to update
 * @param a   term to add
 */
__device__ __forceinline__ void lse_update(SoftLSE& acc, const float a) {
    const float m_new = fmaxf(acc.m, a);
    acc.l = acc.l * __expf(acc.m - m_new) + __expf(a - m_new);
    acc.m = m_new;
}

/**
 * Adds one score and value pair to an accumulator.
 *
 * @param acc     accumulator to update
 * @param s       score
 * @param v       value
 * @param sgn     +1 for a soft maximum (dilation), -1 for a soft minimum (erosion)
 * @param inv_tau inverse temperature
 */
__device__ __forceinline__ void morph_accumulate(SoftLSE& acc, const float s, const float v, const float sgn,
                                                 const float inv_tau) {
    lse_update(acc, sgn * trop_add(s, v) * inv_tau);
}

/**
 * Merges two accumulators.
 *
 * @param x first accumulator
 * @param y second accumulator
 * @return accumulator over the terms of both
 */
__device__ __forceinline__ SoftLSE lse_merge(const SoftLSE x, const SoftLSE y) {
    if (x.m == -INFINITY)
        return y;
    if (y.m == -INFINITY)
        return x;
    const float m_new = fmaxf(x.m, y.m);
    SoftLSE r;
    r.m = m_new;
    r.l = x.l * __expf(x.m - m_new) + y.l * __expf(y.m - m_new);
    return r;
}

/**
 * Merges the accumulators of a full warp.
 *
 * @param acc accumulator of the calling thread
 * @return the merged accumulator in lane 0, partial results in the other lanes
 */
__device__ __forceinline__ SoftLSE lse_warp_reduce(SoftLSE acc) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        SoftLSE other;
        other.m = __shfl_down_sync(0xffffffffu, acc.m, off);
        other.l = __shfl_down_sync(0xffffffffu, acc.l, off);
        acc = lse_merge(acc, other);
    }
    return acc;
}

/**
 * Reads the soft maximum or minimum: sgn * tau * (m + log(l)).
 *
 * @param acc accumulator
 * @param sgn +1 for a soft maximum (dilation), -1 for a soft minimum (erosion)
 * @param tau temperature
 * @return soft maximum or minimum
 */
__device__ __forceinline__ float lse_finalize(const SoftLSE acc, const float sgn, float tau) {
    return sgn * tau * (acc.m + __logf(acc.l));
}

/**
 * Weight of one pair: P_ijc = exp(sgn * (S_ij + V_jc - out_ic) * inv_tau).
 *
 * @param s       score S_ij
 * @param v       value V_jc
 * @param out_ic  result of lse_finalize for this row and channel
 * @param sgn     +1 for a soft maximum (dilation), -1 for a soft minimum (erosion)
 * @param inv_tau inverse temperature
 * @return weight P_ijc
 */
__device__ __forceinline__ float morph_weight(const float s, const float v, const float out_ic, const float sgn,
                                              const float inv_tau) {
    return __expf(sgn * (trop_add(s, v) - out_ic) * inv_tau);
}

/**
 * One term of the temperature gradient, P_ijc * (S_ij + V_jc).
 * The full gradient is dtau_ic = (out_ic - sum_j term) * inv_tau and dtau = sum_ic dO_ic * dtau_ic.
 *
 * @param P weight P_ijc
 * @param s score S_ij
 * @param v value V_jc
 * @return the term for this pair
 */
__device__ __forceinline__ float morph_dtau_term(const float P, const float s, const float v) {
    return P * trop_add(s, v);
}

} // namespace morph

#endif // MORPHOTTENTION_SOFTMORPH_CUH
