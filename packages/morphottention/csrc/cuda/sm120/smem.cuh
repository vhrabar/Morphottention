#ifndef MORPHOTTENTION_SM120_SMEM_CUH
#define MORPHOTTENTION_SM120_SMEM_CUH

#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <device_launch_parameters.h>

namespace sm120 {

/**
 * Copies the first cols columns of a tile from global to shared memory and zeroes the padding rows.
 * The caller has to synchronize before reading the tile.
 *
 * @param smem        destination in shared memory [padded_rows, ld_s]
 * @param ld_s        leading dimension of smem
 * @param gmem        source in global memory [rows, ld_g]
 * @param ld_g        leading dimension of gmem
 * @param rows        valid rows in the source
 * @param cols        columns to copy
 * @param padded_rows rows to write, those from rows on are zeroed
 * @param tid         thread index in the block
 */
__device__ __forceinline__ void smem_load(__half* __restrict__ smem, const int ld_s, const __half* __restrict__ gmem,
                                          const int ld_g, const int rows, const int cols, const int padded_rows,
                                          const unsigned int tid) {
    for (int i = static_cast<int>(tid); i < padded_rows * cols; i += static_cast<int>(blockDim.x)) {
        const int r = i / cols;
        const int c = i % cols;
        smem[r * ld_s + c] = (r < rows) ? gmem[r * ld_g + c] : __float2half(0.0f);
    }
}

} // namespace sm120

#endif // MORPHOTTENTION_SM120_SMEM_CUH
