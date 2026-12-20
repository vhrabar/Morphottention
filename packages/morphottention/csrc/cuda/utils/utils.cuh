#ifndef MORPHOTTENTION_UTILS_CUH
#define MORPHOTTENTION_UTILS_CUH

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <device_launch_parameters.h>

/**
 * Read-only view of an fp16 tensor as the CUDA half type.
 *
 * @param t fp16 tensor
 * @return pointer to the first element
 */
inline const __half* h_ptr(const at::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}
/**
 * View of an fp16 tensor as the CUDA half type.
 *
 * @param t fp16 tensor
 * @return pointer to the first element
 */
inline __half* h_ptr(at::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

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
