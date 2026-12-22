#ifndef MORPHOTTENTION_SMEM_CUH
#define MORPHOTTENTION_SMEM_CUH

#include <cuda/utils/declarations.cuh>

#include <cuda_runtime.h>

#include <torch/csrc/stable/macros.h>
#include <torch/headeronly/util/Exception.h>

#include <cstddef>

/**
 * Larger of two sizes, usable in constant expressions.
 *
 * @param a first size
 * @param b second size
 * @return the larger of a and b
 */
constexpr size_t smem_max(const size_t a, const size_t b) {
    return a > b ? a : b;
}

/**
 * Shared memory layout of the forward kernel, as byte offsets. BYTES is the total size.
 * Used by the kernel and its launcher. No tile depends on D, and tiles that share an offset are never live
 * at the same time.
 *
 * @tparam HEAD_DIM_V value width per head
 * @tparam CUBE_M     cube width per head
 * @tparam BR         query rows per block
 * @tparam BC         key/value rows per tile
 * @tparam DC         token features staged at a time
 */
template <int HEAD_DIM_V, int CUBE_M, int BR, int BC, int DC>
struct ForwardSmem {
    static constexpr size_t H = 2;                               /**< bytes per fp16 value */
    static constexpr size_t F = sizeof(float);                   /**< bytes per fp32 value */
    static constexpr size_t ROWS = smem_max(BR, BC);             /**< rows of the larger token tile */
    static constexpr size_t TILE = static_cast<size_t>(BR) * BC; /**< elements of a score tile */
    static constexpr size_t CHUNK = ROWS * DC;                   /**< elements of a token chunk */

    static constexpr size_t Q = 0;                              /**< q codes [BR, CUBE_M] */
    static constexpr size_t K = Q + H * BR * CUBE_M;            /**< k codes [BC, CUBE_M] */
    static constexpr size_t V = K + H * BC * CUBE_M;            /**< V tile [BC, HEAD_DIM_V] */
    static constexpr size_t XT = V + H * BC * HEAD_DIM_V;       /**< token chunk [ROWS, DC] */
    static constexpr size_t P = XT;                             /**< P tile [BR, BC] */
    static constexpr size_t S = XT + H * smem_max(TILE, CHUNK); /**< S [BR, BC], Z/V fp32 stage */
    static constexpr size_t O =
        S + F * smem_max(TILE, (ROWS * CUBE_M) + (BC * HEAD_DIM_V)); /**< O acc [BR, HEAD_DIM_V] */
    static constexpr size_t MAX = O + F * BR * HEAD_DIM_V;           /**< running row maxima [BR] */
    static constexpr size_t LSE = MAX + F * BR;                      /**< running softmax denominators [BR] */
    static constexpr size_t CORR = LSE + F * BR;                     /**< rescaling of earlier tiles [BR] */
    static constexpr size_t QBIAS = CORR + F * BR;                   /**< query biases [BR] */
    static constexpr size_t CBIAS = QBIAS + F * BR;                  /**< key biases [BC] */
    static constexpr size_t BYTES = CBIAS + F * BC;                  /**< total size */
};

/**
 * Shared memory layout of the backward kernel, as byte offsets. See ForwardSmem for the rules.
 *
 * @tparam HEAD_DIM_V value width per head
 * @tparam CUBE_M     cube width per head
 * @tparam BR         query rows per block
 * @tparam BC         key/value rows per tile
 * @tparam DC         token features staged at a time
 */
template <int HEAD_DIM_V, int CUBE_M, int BR, int BC, int DC>
struct BackwardSmem {
    static constexpr size_t H = 2;                               /**< bytes per fp16 value */
    static constexpr size_t F = sizeof(float);                   /**< bytes per fp32 value */
    static constexpr size_t ROWS = smem_max(BR, BC);             /**< rows of the larger token tile */
    static constexpr size_t TILE = static_cast<size_t>(BR) * BC; /**< elements of a score tile */
    static constexpr size_t CHUNK = ROWS * DC;                   /**< elements of a token chunk */
    static constexpr size_t COLS = smem_max(CUBE_M, HEAD_DIM_V); /**< columns of the wider projection */

    static constexpr size_t Q = 0;                             /**< q codes [BR, CUBE_M] */
    static constexpr size_t DO = Q + H * BR * CUBE_M;          /**< dO tile [BR, HEAD_DIM_V] */
    static constexpr size_t K = DO + H * BR * HEAD_DIM_V;      /**< k codes [BC, CUBE_M] */
    static constexpr size_t DZ = K;                            /**< dZ [ROWS, CUBE_M] */
    static constexpr size_t Z = K + H * ROWS * CUBE_M;         /**< Z fp16 [ROWS, CUBE_M] */
    static constexpr size_t V = Z + H * ROWS * CUBE_M;         /**< V tile [BC, HEAD_DIM_V] */
    static constexpr size_t DV = V;                            /**< dV [BC, HEAD_DIM_V] */
    static constexpr size_t P = V + H * BC * HEAD_DIM_V;       /**< P, then dS_raw [BR, BC] */
    static constexpr size_t XT = P;                            /**< token chunk [ROWS, DC] */
    static constexpr size_t S = P + H * smem_max(TILE, CHUNK); /**< S/dP/dS [BR, BC], Z stage, dW stage [DC, COLS] */
    static constexpr size_t T =
        S + F * smem_max(TILE, smem_max(ROWS, DC) * COLS);          /**< V stage, dV, dK, dX [ROWS, DC] */
    static constexpr size_t DQ = T + F * ROWS * smem_max(COLS, DC); /**< dq_code acc [BR, CUBE_M] */
    static constexpr size_t LSE = DQ + F * BR * CUBE_M;             /**< log2 softmax denominators [BR] */
    static constexpr size_t DELTA = LSE + F * BR;                   /**< dO . O per row [BR] */
    static constexpr size_t QBIAS = DELTA + F * BR;                 /**< query biases [BR] */
    static constexpr size_t DQBIAS = QBIAS + F * BR;                /**< gradient of the query biases [BR] */
    static constexpr size_t CBIAS = DQBIAS + F * BR;                /**< key biases [BC] */
    static constexpr size_t DCBIAS = CBIAS + F * BC;                /**< gradient of the key biases [BC] */
    static constexpr size_t BYTES = DCBIAS + F * BC;                /**< total size */
};

/** Forward layout of a KernelConfig. */
template <typename Config>
using FwdSmem = ForwardSmem<Config::HEAD_DIM_V, Config::CUBE_M, Config::BR, Config::BC, Config::DC>;
/** Backward layout of a KernelConfig. */
template <typename Config>
using BwdSmem = BackwardSmem<Config::HEAD_DIM_V, Config::CUBE_M, Config::BR, Config::BC, Config::DC>;

static_assert(FwdSmem<Config64x64>::BYTES <= SMEM_BUDGET, "forward tiles exceed the shared memory budget");
static_assert(BwdSmem<Config64x64>::BYTES <= SMEM_BUDGET, "backward tiles exceed the shared memory budget");
static_assert(FwdSmem<Config128x64>::BYTES <= SMEM_BUDGET, "forward tiles exceed the shared memory budget");
static_assert(BwdSmem<Config128x64>::BYTES <= SMEM_BUDGET, "backward tiles exceed the shared memory budget");
static_assert(FwdSmem<Config128x128>::BYTES <= SMEM_BUDGET, "forward tiles exceed the shared memory budget");
static_assert(BwdSmem<Config128x128>::BYTES <= SMEM_BUDGET, "backward tiles exceed the shared memory budget");

/**
 * Opts a kernel in to the shared memory it needs (https://leimao.github.io/blog/CUDA-Shared-Memory-Capacity).
 * The attribute belongs to the kernel on the current device, so this is called on every launch.
 *
 * @tparam KernelFn kernel function pointer type
 * @param kernel    kernel to configure
 * @param requested dynamic shared memory per block, in bytes
 * @param name      kernel name for the error message
 * @throws std::runtime_error if a CUDA call fails or the device allows less than requested
 */
template <typename KernelFn>
void configure_kernel_smem(KernelFn kernel, const size_t requested, const char* name) {
    int device = 0;
    int device_limit = 0;
    STD_CUDA_CHECK(cudaGetDevice(&device));
    STD_CUDA_CHECK(cudaDeviceGetAttribute(&device_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    STD_TORCH_CHECK(requested <= static_cast<size_t>(device_limit), name, " requires ", requested,
                    " bytes of dynamic smem, exceeds device opt-in limit ", device_limit);
    STD_CUDA_CHECK(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(requested)));
}

#endif // MORPHOTTENTION_SMEM_CUH
