# Standalone target. The main build still rejects non-Blackwell model kernels.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 89)
project(basalt_muse_sm89 LANGUAGES CXX CUDA)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
add_library(basalt_muse_sm89 SHARED
    linear.cpp bf16.cu selector.cu ../kernels/glue.cu
    "${ROOT}/src/kernels/cuda/logprobs.cu")
target_include_directories(basalt_muse_sm89 PRIVATE "${ROOT}/include" "${ROOT}/src/kernels/cuda")
set_target_properties(basalt_muse_sm89 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON
    CUDA_RUNTIME_LIBRARY Shared)
target_compile_options(basalt_muse_sm89 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(basalt_muse_sm89 PRIVATE CUDA::cublasLt)
