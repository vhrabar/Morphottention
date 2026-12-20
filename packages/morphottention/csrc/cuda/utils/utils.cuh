#ifndef MORPHOTTENTION_UTILS_CUH
#define MORPHOTTENTION_UTILS_CUH

#include <cuda_fp16.h>
#include <device_launch_parameters.h>

/** Position of a thread in the kernel grid. */
struct ThreadCoords {
    const unsigned int b;   /**< block index along x, here batch * H + head */
    const unsigned int d;   /**< block index along y, here the query tile */
    const unsigned int tid; /**< thread index in the block */
};

/**
 * Reads the position of the calling thread.
 *
 * @return block and thread indices
 */
__device__ __forceinline__ ThreadCoords get_coords() {
    return {blockIdx.x, blockIdx.y, threadIdx.x};
}

#endif // MORPHOTTENTION_UTILS_CUH
