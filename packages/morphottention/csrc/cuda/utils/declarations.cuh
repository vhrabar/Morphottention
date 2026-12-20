#ifndef MORPHOTTENTION_DECLARATIONS_CUH
#define MORPHOTTENTION_DECLARATIONS_CUH

/** log2(e), turns natural exponents into base 2. */
static constexpr float LOG2E = 1.44269504088896340736f;

#ifndef KERNEL_BLOCK_SIZE
/** Build flag for BLOCK_SIZE. */
#define KERNEL_BLOCK_SIZE 512
#endif

/** Threads per block. The kernels pass it to __launch_bounds__, which limits their registers to what a block has. */
constexpr int BLOCK_SIZE = KERNEL_BLOCK_SIZE;
/** Warps per block. */
constexpr int WARPS = BLOCK_SIZE / 32;

/** Rows of a tensor core tile. */
static constexpr int WM = 16;
/** Columns of a tensor core tile. */
static constexpr int WN = 16;
/** Inner dimension of a tensor core tile. */
static constexpr int WK = 16;

#ifndef KERNEL_BR_FWD
/** Build flag for BR_FWD. */
#define KERNEL_BR_FWD 64
#endif

#ifndef KERNEL_BC_FWD
/** Build flag for BC_FWD. */
#define KERNEL_BC_FWD 64
#endif

/** Query rows per block in the forward kernel. */
constexpr int BR_FWD = KERNEL_BR_FWD;
/** Key/value rows per tile in the forward kernel. */
constexpr int BC_FWD = KERNEL_BC_FWD;

#ifndef KERNEL_CUBE_M
/** Build flag for CUBE_M_FWD. */
#define KERNEL_CUBE_M 64
#endif

#ifndef KERNEL_HEAD_DIM_V
/** Build flag for HEAD_DIM_V_FWD. */
#define KERNEL_HEAD_DIM_V 64
#endif

/** Cube width per head, used by both kernels. */
constexpr int CUBE_M_FWD = KERNEL_CUBE_M;
/** Value width per head, used by both kernels. */
constexpr int HEAD_DIM_V_FWD = KERNEL_HEAD_DIM_V;

/** Rows of the forward score tile. */
constexpr int TILE_M_FWD = BR_FWD;
/** Columns of the forward score tile. */
constexpr int TILE_N_FWD = BC_FWD;

#ifndef KERNEL_BR_BWD
/** Build flag for BR_BWD. */
#define KERNEL_BR_BWD 64
#endif

#ifndef KERNEL_BC_BWD
/** Build flag for BC_BWD. */
#define KERNEL_BC_BWD 64
#endif

/** Query rows per block in the backward kernel. */
constexpr int BR_BWD = KERNEL_BR_BWD;
/** Key/value rows per tile in the backward kernel. */
constexpr int BC_BWD = KERNEL_BC_BWD;
/** Rows of the backward score tile. */
constexpr int TILE_M_BWD = BR_BWD;
/** Columns of the backward score tile. */
constexpr int TILE_N_BWD = BC_BWD;

#ifndef KERNEL_DC_FWD
/** Build flag for DC_FWD. */
#define KERNEL_DC_FWD 64
#endif

#ifndef KERNEL_DC_BWD
/** Build flag for DC_BWD. */
#define KERNEL_DC_BWD 64
#endif

/** Token features staged at a time in the forward kernel, so that shared memory does not grow with D. */
constexpr int DC_FWD = KERNEL_DC_FWD;
/** Token features staged at a time in the backward kernel. */
constexpr int DC_BWD = KERNEL_DC_BWD;

#ifndef KERNEL_SMEM_BUDGET
/** Build flag for SMEM_BUDGET. */
#define KERNEL_SMEM_BUDGET 101376
#endif

/** Shared memory limit per block in bytes. The default is what consumer Blackwell (sm_120) allows, 99 KiB. */
constexpr int SMEM_BUDGET = KERNEL_SMEM_BUDGET;

#ifndef MORPHO_CAUSAL
/** Build flag for CAUSAL. */
#define MORPHO_CAUSAL 0
#endif
/** Whether a token only attends to itself and earlier tokens. */
constexpr bool CAUSAL = (MORPHO_CAUSAL != 0);

#ifndef MORPHO_MASK_DIAG
/** Build flag for MASK_DIAG. */
#define MORPHO_MASK_DIAG 0
#endif
/** Whether a token is kept from attending to itself. */
constexpr bool MASK_DIAG = (MORPHO_MASK_DIAG != 0);

static_assert(BR_FWD % 16 == 0, "BR_FWD must be %16 (MMA M)");
static_assert(BC_FWD % 16 == 0, "BC_FWD must be %16 (it is K of GEMM-2)");
static_assert(CUBE_M_FWD % 16 == 0, "CUBE_M must be %16 (K of GEMM-1)");
static_assert(HEAD_DIM_V_FWD % 16 == 0, "HEAD_DIM_V must be %16 (N of GEMM-2)");
static_assert(BR_BWD % 16 == 0 && BC_BWD % 16 == 0, "bwd tiles must align to MMA atom");
static_assert(DC_FWD % 16 == 0 && DC_BWD % 16 == 0, "token chunks must align to MMA atom");
static_assert(BR_FWD % WARPS == 0 && BR_BWD % WARPS == 0, "query rows must split evenly across warps");
static_assert((BR_FWD * BC_FWD) % (WARPS * 16 * 8) == 0, "score tile does not partition evenly across warps");

#endif // MORPHOTTENTION_DECLARATIONS_CUH
