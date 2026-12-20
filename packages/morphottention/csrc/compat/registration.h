#ifndef MORPHOTTENTION_COMPAT_REGISTRATION_H
#define MORPHOTTENTION_COMPAT_REGISTRATION_H

/**
 * @file
 * Registration macros for the local CMake / PyPI build. The Hugging Face builder provides its own version.
 */

#include <torch/csrc/stable/library.h>

/**
 * STABLE_TORCH_LIBRARY that expands NAME first, so that NAME can be a macro.
 *
 * @param NAME   operator namespace
 * @param MODULE name of the library variable in the registration block
 */
#define STABLE_TORCH_LIBRARY_EXPAND(NAME, MODULE) STABLE_TORCH_LIBRARY(NAME, MODULE)

/**
 * STABLE_TORCH_LIBRARY_IMPL that expands NAME first, so that NAME can be a macro.
 *
 * @param NAME   operator namespace
 * @param DEVICE dispatch key the operators are implemented for
 * @param MODULE name of the library variable in the registration block
 */
#define STABLE_TORCH_LIBRARY_IMPL_EXPAND(NAME, DEVICE, MODULE) STABLE_TORCH_LIBRARY_IMPL(NAME, DEVICE, MODULE)

/** Operator namespace. */
#define TORCH_EXTENSION_NAME morphottention

/**
 * Does nothing here: the library is loaded with torch.ops.load_library and needs no Python entry point.
 *
 * @param NAME extension name
 */
#define REGISTER_EXTENSION(NAME)

#endif // MORPHOTTENTION_COMPAT_REGISTRATION_H
