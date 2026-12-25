#ifndef MORPHOTTENTION_PROJECTION_CUH
#define MORPHOTTENTION_PROJECTION_CUH

#include <cuda_runtime.h>

#include <cuda_fp16.h>

/**
 * Projects every token once, Y = X @ W. D and width must be multiples of 8, and X and W aligned to 16 bytes.
 *
 * @param X      tokens [tokens, D]
 * @param W      projection [D, width]
 * @param Y      output [tokens, width]
 * @param tokens number of tokens in the batch, B * N
 * @param D      model dimension
 * @param width  width of the projection
 * @param stream stream to launch on
 * @throws std::runtime_error on invalid arguments or if a CUDA call fails
 */
void projection_forward_launcher(const __half* X, const __half* W, __half* Y, const int tokens, const int D,
                                 const int width, cudaStream_t stream);

/**
 * Backward of projection_forward_launcher, dW += X.T @ dY and dX += dY @ W.T. D and width must be multiples of 8, and
 * X, W and dY aligned to 16 bytes.
 *
 * @param X      tokens [tokens, D]
 * @param W      projection [D, width]
 * @param dY     gradient of the projected tokens [tokens, width]
 * @param dX     token gradient, added to [tokens, D]
 * @param dW     gradient of W, added to [D, width]
 * @param tokens number of tokens in the batch, B * N
 * @param D      model dimension
 * @param width  width of the projection
 * @param stream stream to launch on
 * @throws std::runtime_error on invalid arguments or if a CUDA call fails
 */
void projection_backward_launcher(const __half* X, const __half* W, const float* dY, float* dX, float* dW,
                                  const int tokens, const int D, const int width, cudaStream_t stream);

#endif // MORPHOTTENTION_PROJECTION_CUH
