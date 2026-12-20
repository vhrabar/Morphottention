#ifndef MORPHOTTENTION_COMPAT_REGISTRATION_H
#define MORPHOTTENTION_COMPAT_REGISTRATION_H

/**
 * @file
 * Registration macros for the local CMake / PyPI build. The Hugging Face builder provides its own version.
 */

#include <torch/library.h>

/**
 * TORCH_LIBRARY that expands NAME first, so that NAME can be a macro.
 *
 * @param NAME   operator namespace
 * @param MODULE name of the library variable in the registration block
 */
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)

/** Operator namespace. */
#define TORCH_EXTENSION_NAME morphottention

/**
 * Does nothing here: the library is loaded with torch.ops.load_library and needs no Python entry point.
 *
 * @param NAME extension name
 */
#define REGISTER_EXTENSION(NAME)

#endif // MORPHOTTENTION_COMPAT_REGISTRATION_H
