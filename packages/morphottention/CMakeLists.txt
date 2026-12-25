cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(DEFINED ENV{CUDA_HOME})
        set(CMAKE_CUDA_COMPILER "$ENV{CUDA_HOME}/bin/nvcc" CACHE FILEPATH "" FORCE)
    else()
        find_program(_NVCC nvcc)
        if(_NVCC)
            set(CMAKE_CUDA_COMPILER "${_NVCC}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
endif()


project(morphottention LANGUAGES CXX CUDA)

#  23 host / 20 device
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
    set(CMAKE_CUDA_ARCHITECTURES 80-virtual 89-real 100-real 120-real)
else()
    set(CMAKE_CUDA_ARCHITECTURES 80-virtual 80-real 86-real 89-real 90-real 100-real 120-real)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(Python_FIND_VIRTUALENV FIRST)

find_package(Python REQUIRED COMPONENTS Interpreter)

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent.as_posix())"
        OUTPUT_VARIABLE TORCH_ROOT
        OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(TORCH_LIB_DIR "${TORCH_ROOT}/lib")
if(NOT EXISTS "${TORCH_LIB_DIR}")
    message(FATAL_ERROR "Could not locate torch lib dir at: ${TORCH_LIB_DIR}")
endif()

# The stable API lives in torch_cpu, its CUDA error checks in torch_cuda.
find_library(TORCH_CPU_LIBRARY torch_cpu PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_CUDA_LIBRARY torch_cuda PATHS "${TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)

execute_process(
        COMMAND ${Python_EXECUTABLE} -c "import pathlib, kernelkit; print(pathlib.Path(kernelkit.get_include()).as_posix())"
        OUTPUT_VARIABLE KERNELKIT_INCLUDE
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
)

find_package(CUDAToolkit REQUIRED)

add_library(_C MODULE
        csrc/cuda/binder.cpp
        csrc/cuda/dispatch.cpp

        csrc/cuda/attention/attention.cpp
        csrc/cuda/attention/attention.cu
        csrc/cuda/attention/key_codes.cu
        csrc/cuda/attention/projection.cu
)
set_target_properties(_C PROPERTIES PREFIX "")

# Only the stable libtorch API is used, so the library loads on this torch release and every later one.
set(MORPHO_TORCH_TARGET "2.13" CACHE STRING "Minimum torch version to target, major.minor")
if(NOT MORPHO_TORCH_TARGET MATCHES "^([0-9]+)\\.([0-9]+)$")
    message(FATAL_ERROR "MORPHO_TORCH_TARGET must be major.minor, got '${MORPHO_TORCH_TARGET}'")
endif()
math(EXPR MORPHO_TORCH_TARGET_HEX "(${CMAKE_MATCH_1} << 56) | (${CMAKE_MATCH_2} << 48)" OUTPUT_FORMAT HEXADECIMAL)

# The two TORCH_ definitions turn the unstable headers into a compile error.
# The stable CUDA error checks are only declared when USE_CUDA is set.
target_compile_definitions(_C PRIVATE
        TORCH_STABLE_ONLY
        TORCH_TARGET_VERSION=${MORPHO_TORCH_TARGET_HEX}ULL
        USE_CUDA=1
)

# -lineinfo on Debug; full device debug (-G) only when explicitly sanitizing.
option(CUDA_SANITIZE "Build device code with -G for compute-sanitizer" OFF)
target_compile_options(_C PRIVATE
        # The torch headers need relaxed constexpr.
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--threads=0>
        $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>>:-lineinfo>
        $<$<AND:$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>,$<CONFIG:Debug>,$<BOOL:${CUDA_SANITIZE}>>:-G>
)


if(MSVC)
    target_compile_options(_C PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()

target_include_directories(_C PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc
        ${CMAKE_CURRENT_SOURCE_DIR}/csrc/compat
        ${CUDAToolkit_INCLUDE_DIRS}
)

target_include_directories(_C SYSTEM PRIVATE "${TORCH_ROOT}/include" "${KERNELKIT_INCLUDE}")

target_link_libraries(_C PRIVATE
        "${TORCH_CPU_LIBRARY}"
        "${TORCH_CUDA_LIBRARY}"
        CUDA::cudart
)

if(NOT WIN32)
    set_target_properties(_C PROPERTIES
            BUILD_RPATH   "${TORCH_LIB_DIR}"
            INSTALL_RPATH "$ORIGIN/../torch/lib"
    )
endif()

install(TARGETS _C LIBRARY DESTINATION morphottention)
