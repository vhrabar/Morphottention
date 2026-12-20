#ifndef MORPHOTTENTION_DECLARATIONS_CUH
#define MORPHOTTENTION_DECLARATIONS_CUH

// ---------------------------------------------------------------------------
// MATH
// ---------------------------------------------------------------------------
static constexpr float LOG2E = 1.44269504088896340736f;

// ---------------------------------------------------------------------------
// Threadblock geometry
// ---------------------------------------------------------------------------
#ifndef KERNEL_BLOCK_SIZE
#define KERNEL_BLOCK_SIZE 512
#endif

constexpr int BLOCK_SIZE = KERNEL_BLOCK_SIZE;
constexpr int WARPS = BLOCK_SIZE / 32;

static constexpr int WM = 16;
static constexpr int WN = 16;
static constexpr int WK = 16;
// ---------------------------------------------------------------------------
// Sequence tiles (forward)
// ---------------------------------------------------------------------------
#ifndef KERNEL_BR_FWD
#define KERNEL_BR_FWD 64
#endif

#ifndef KERNEL_BC_FWD
#define KERNEL_BC_FWD 64
#endif

constexpr int BR_FWD = KERNEL_BR_FWD;
constexpr int BC_FWD = KERNEL_BC_FWD;

// ---------------------------------------------------------------------------
// Feature dims
// ---------------------------------------------------------------------------
#ifndef KERNEL_CUBE_M
#define KERNEL_CUBE_M 64
#endif

#ifndef KERNEL_HEAD_DIM_V
#define KERNEL_HEAD_DIM_V 64
#endif

constexpr int CUBE_M_FWD = KERNEL_CUBE_M;
constexpr int HEAD_DIM_V_FWD = KERNEL_HEAD_DIM_V;

constexpr int TILE_M_FWD = BR_FWD;
constexpr int TILE_N_FWD = BC_FWD;

// ---------------------------------------------------------------------------
// Backward tiles
// ---------------------------------------------------------------------------
#ifndef KERNEL_BR_BWD
#define KERNEL_BR_BWD 64
#endif

#ifndef KERNEL_BC_BWD
#define KERNEL_BC_BWD 64
#endif

constexpr int BR_BWD = KERNEL_BR_BWD;
constexpr int BC_BWD = KERNEL_BC_BWD;
constexpr int TILE_M_BWD = BR_BWD;
constexpr int TILE_N_BWD = BC_BWD;

// ---------------------------------------------------------------------------
// Shared memory
// ---------------------------------------------------------------------------
// token features staged at a time, so that shared memory does not grow with D
#ifndef KERNEL_DC_FWD
#define KERNEL_DC_FWD 64
#endif

#ifndef KERNEL_DC_BWD
#define KERNEL_DC_BWD 64
#endif

constexpr int DC_FWD = KERNEL_DC_FWD;
constexpr int DC_BWD = KERNEL_DC_BWD;

#ifndef KERNEL_SMEM_BUDGET
#define KERNEL_SMEM_BUDGET 101376
#endif

constexpr int SMEM_BUDGET = KERNEL_SMEM_BUDGET;

// ---------------------------------------------------------------------------
// Online-softmax flags
// ---------------------------------------------------------------------------
#ifndef MORPHO_CAUSAL
#define MORPHO_CAUSAL 0
#endif
constexpr bool CAUSAL = (MORPHO_CAUSAL != 0);

#ifndef MORPHO_MASK_DIAG
#define MORPHO_MASK_DIAG 0
#endif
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
