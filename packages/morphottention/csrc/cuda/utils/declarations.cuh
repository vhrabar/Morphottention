#ifndef MORPHOTTENTION_DECLARATIONS_CUH
#define MORPHOTTENTION_DECLARATIONS_CUH

/** log2(e), turns natural exponents into base 2. */
static constexpr float LOG2E = 1.44269504088896340736f;

/** Rows of a tensor core tile. */
static constexpr int WM = 16;
/** Columns of a tensor core tile. */
static constexpr int WN = 16;
/** Inner dimension of a tensor core tile. */
static constexpr int WK = 16;

#ifndef KERNEL_SMEM_BUDGET
/** Build flag for SMEM_BUDGET. */
#define KERNEL_SMEM_BUDGET 101376
#endif

/** Shared memory limit per block in bytes. The default is what consumer Blackwell (sm_120) allows, 99 KiB. */
constexpr int SMEM_BUDGET = KERNEL_SMEM_BUDGET;

/**
 * Sizes of one kernel. Wider kernels need smaller tiles to stay within SMEM_BUDGET, and fewer threads to split them.
 *
 * @tparam CUBE    cube width per head
 * @tparam VALUES  value width per head
 * @tparam QUERIES query rows per block
 * @tparam KEYS    key/value rows per tile
 * @tparam THREADS threads per block
 */
template <int CUBE, int VALUES, int QUERIES, int KEYS, int THREADS>
struct KernelConfig {
    static constexpr int CUBE_M = CUBE;        /**< cube width per head */
    static constexpr int HEAD_DIM_V = VALUES;  /**< value width per head */
    static constexpr int BR = QUERIES;         /**< query rows per block */
    static constexpr int BC = KEYS;            /**< key/value rows per tile */
    static constexpr int BLOCK_SIZE = THREADS; /**< threads per block, passed to __launch_bounds__ */
    static constexpr int WARPS = THREADS / 32; /**< warps per block */

    static_assert(CUBE % 16 == 0, "the cube width must be a multiple of 16 (K of GEMM-1)");
    static_assert(VALUES % 16 == 0, "the value width must be a multiple of 16 (N of GEMM-2)");
    static_assert(QUERIES % 32 == 0 && KEYS % 32 == 0, "the tiles must be multiples of 32 (L1 pairs)");
    static_assert(QUERIES % WARPS == 0, "query rows must split evenly across warps");
    static_assert((QUERIES * KEYS) % (WARPS * 16 * 8) == 0, "score tile does not partition evenly across warps");
};

/** Kernels for a cube and values of up to 16. */
using Config16x16 = KernelConfig<16, 16, 64, 32, 256>;
/** Kernels for a cube and values of up to 32. */
using Config32x32 = KernelConfig<32, 32, 32, 32, 128>;
/** Kernels for a cube of up to 64 and values of up to 48. */
using Config64x48 = KernelConfig<64, 48, 32, 32, 256>;
/** Kernels for a cube and values of up to 64. */
using Config64x64 = KernelConfig<64, 64, 64, 64, 512>;
/** Kernels for a cube and values of up to 64, for the short sequences of prefers_short_tiles. */
using Config64x64Short = KernelConfig<64, 64, 32, 32, 256>;
/** Kernels for a cube of up to 128 and values of up to 64. */
using Config128x64 = KernelConfig<128, 64, 32, 32, 256>;
/** Kernels for a cube and values of up to 128. */
using Config128x128 = KernelConfig<128, 128, 32, 32, 256>;

/** Rows and columns of a projection tile. */
static constexpr int PROJ_TILE = 64;
/** Threads per block of the projection kernel. */
static constexpr int PROJ_THREADS = 128;
/** Tokens per block when a projection sums over the tokens. A multiple of PROJ_TILE. */
static constexpr int PROJ_SPLIT = 256;
static_assert(PROJ_SPLIT % PROJ_TILE == 0, "the split must hold whole projection tiles");

#endif // MORPHOTTENTION_DECLARATIONS_CUH
