#ifndef MORPHOTTENTION_CUBE_CUH
#define MORPHOTTENTION_CUBE_CUH

#include <cuda_runtime.h>

#include <math.h>

namespace morph {

/**
 * Function that maps projected tokens into the unit hypercube.
 */
enum class CubeProjection {
    Sigmoid,    /**< 1 / (1 + exp(-x)) */
    HardTanh01, /**< (x + 1) / 2, clamped to [0, 1] */
    Identity    /**< x, which is not bounded */
};

/**
 * Sigmoid.
 *
 * @param x projected value
 * @return value in (0, 1)
 */
__device__ __forceinline__ float cube_sigmoid(const float x) {
    return 1.0f / (1.0f + __expf(-x));
}
/**
 * Linear ramp from 0 at -1 to 1 at 1.
 *
 * @param x projected value
 * @return value in [0, 1]
 */
__device__ __forceinline__ float cube_hardtanh01(const float x) {
    return fminf(1.0f, fmaxf(0.0f, 0.5f * (x + 1.0f)));
}
/**
 * Applies a projection chosen at run time.
 *
 * @param x projected value
 * @param p function to use
 * @return projected value
 */
__device__ __forceinline__ float cube_project(const float x, CubeProjection p) {
    switch (p) {
    case CubeProjection::Sigmoid:
        return cube_sigmoid(x);
    case CubeProjection::HardTanh01:
        return cube_hardtanh01(x);
    default:
        return x;
    }
}

/**
 * Derivative of cube_sigmoid.
 *
 * @param x projected value
 * @return derivative at x
 */
__device__ __forceinline__ float cube_sigmoid_grad(float x) {
    const float s = cube_sigmoid(x);
    return s * (1.0f - s);
}
/**
 * Derivative of cube_hardtanh01.
 *
 * @param x projected value
 * @return derivative at x, 0 outside (-1, 1)
 */
__device__ __forceinline__ float cube_hardtanh01_grad(float x) {
    return (x > -1.0f && x < 1.0f) ? 0.5f : 0.0f;
}
/**
 * Derivative of cube_project.
 *
 * @param x projected value
 * @param p function to use
 * @return derivative at x
 */
__device__ __forceinline__ float cube_project_grad(float x, CubeProjection p) {
    switch (p) {
    case CubeProjection::Sigmoid:
        return cube_sigmoid_grad(x);
    case CubeProjection::HardTanh01:
        return cube_hardtanh01_grad(x);
    default:
        return 1.0f;
    }
}

/**
 * Projection chosen at compile time, with static members project and grad.
 *
 * @tparam P function to use
 */
template <CubeProjection P>
struct Cube;
/** Sigmoid projection. */
template <>
struct Cube<CubeProjection::Sigmoid> {
    /**
     * Maps a value into the cube.
     *
     * @param x projected value
     * @return projected value
     */
    static __device__ __forceinline__ float project(const float x) {
        return cube_sigmoid(x);
    }
    /**
     * Derivative of project.
     *
     * @param x projected value
     * @return derivative at x
     */
    static __device__ __forceinline__ float grad(const float x) {
        return cube_sigmoid_grad(x);
    }
};

/** HardTanh01 projection. */
template <>
struct Cube<CubeProjection::HardTanh01> {
    /**
     * Maps a value into the cube.
     *
     * @param x projected value
     * @return projected value
     */
    static __device__ __forceinline__ float project(const float x) {
        return cube_hardtanh01(x);
    }
    /**
     * Derivative of project.
     *
     * @param x projected value
     * @return derivative at x
     */
    static __device__ __forceinline__ float grad(const float x) {
        return cube_hardtanh01_grad(x);
    }
};

/** Identity projection. */
template <>
struct Cube<CubeProjection::Identity> {
    /**
     * Maps a value into the cube.
     *
     * @param x projected value
     * @return projected value
     */
    static __device__ __forceinline__ float project(const float x) {
        return x;
    }
    /**
     * Derivative of project.
     *
     * The argument is not used.
     *
     * @return 1
     */
    static __device__ __forceinline__ float grad(float) {
        return 1.0f;
    }
};

} // namespace morph

#endif // MORPHOTTENTION_CUBE_CUH
