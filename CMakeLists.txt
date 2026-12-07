cmake_minimum_required(VERSION 3.16)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Everything is compiled as position-independent code, so it can go into the
# shared library (libspecdec) that Python loads.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # -O3; Debug builds are ~10x slower
endif()

# The engine itself, as a library the CLI and tests both link against.
add_library(engine src/ops.cpp src/gpt2.cpp src/tokenizer.cpp src/speculative.cpp)
target_include_directories(engine PUBLIC include)
target_compile_options(engine PRIVATE -Wall -Wextra)

# OpenMP spreads work across CPU cores. Optional: without it everything runs
# on one core. Apple's compiler supports OpenMP but doesn't ship the library;
# `brew install libomp` adds it, and the block below points CMake at it.
if(APPLE AND NOT OpenMP_CXX_FLAGS)
  execute_process(COMMAND brew --prefix libomp
                  OUTPUT_VARIABLE LIBOMP_PREFIX
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(LIBOMP_PREFIX AND EXISTS "${LIBOMP_PREFIX}/lib/libomp.dylib")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
  endif()
endif()
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(engine PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP found: multi-threaded build")
else()
  message(STATUS "OpenMP not found: single-threaded build")
endif()

add_executable(gpt2 src/main.cpp)
target_link_libraries(gpt2 PRIVATE engine)
add_executable(bench_speculative tools/bench_speculative.cpp)
target_link_libraries(bench_speculative PRIVATE engine)

# The C interface as a shared library (libspecdec.so / .dylib) for Python.
add_library(specdec SHARED src/c_api.cpp)
target_link_libraries(specdec PRIVATE engine)

# ---- tests: run with `ctest --test-dir build --output-on-failure` ----
enable_testing()
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE engine)
add_executable(test_reference tests/test_reference.cpp)
target_link_libraries(test_reference PRIVATE engine)
add_executable(test_speculative tests/test_speculative.cpp)
target_link_libraries(test_speculative PRIVATE engine)

add_test(NAME ops COMMAND test_ops)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME make_tiny_model
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/make_tiny_model.py
                   ${CMAKE_BINARY_DIR}/tiny)
  set_tests_properties(make_tiny_model PROPERTIES FIXTURES_SETUP tiny)
  add_test(NAME tiny_model_vs_numpy
           COMMAND test_reference ${CMAKE_BINARY_DIR}/tiny/tiny.bin
                   ${CMAKE_BINARY_DIR}/tiny/tiny_ref.bin 1e-4 1e-4)
  set_tests_properties(tiny_model_vs_numpy PROPERTIES FIXTURES_REQUIRED tiny)
  add_test(NAME speculative_decoding
           COMMAND test_speculative ${CMAKE_BINARY_DIR}/tiny/tiny.bin
                   ${CMAKE_BINARY_DIR}/tiny/tiny_draft.bin)
  # Tiny models are too small for threads to help; 1 thread is much faster.
  set_tests_properties(speculative_decoding PROPERTIES FIXTURES_REQUIRED tiny
                       ENVIRONMENT OMP_NUM_THREADS=1)
endif()

# Runs only once you've exported the real weights into models/.
if(EXISTS ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
  add_test(NAME gpt2_vs_huggingface
           COMMAND test_reference ${CMAKE_SOURCE_DIR}/models/gpt2.bin
                   ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
endif()

# ---- GPU (CUDA) build: only when an NVIDIA CUDA compiler is installed ----
# On a Mac or in CI this whole block is skipped and you get a CPU-only build.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)  # Turing = Colab's Tesla T4
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  message(STATUS "CUDA found: building the GPU backend (arch ${CMAKE_CUDA_ARCHITECTURES})")

  add_library(engine_cuda src/cuda/kernels.cu src/cuda/gpt2_cuda.cu)
  target_include_directories(engine_cuda PUBLIC include src/cuda)
  target_link_libraries(engine_cuda PUBLIC engine)
  target_compile_definitions(engine_cuda PUBLIC SPECDEC_CUDA)
  target_compile_options(engine_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

  target_link_libraries(gpt2 PRIVATE engine_cuda)
  target_link_libraries(test_reference PRIVATE engine_cuda)
  target_link_libraries(bench_speculative PRIVATE engine_cuda)
  target_link_libraries(specdec PRIVATE engine_cuda)

  add_executable(test_cuda_ops tests/test_cuda_ops.cu)
  target_link_libraries(test_cuda_ops PRIVATE engine_cuda)
  add_test(NAME cuda_ops COMMAND test_cuda_ops)

  add_executable(bench_kernels tools/bench_kernels.cu)
  target_link_libraries(bench_kernels PRIVATE engine_cuda)

  # GPT-2 XL is only tested on the GPU: on Colab's 2-core CPU it'd be slow.
  if(EXISTS ${CMAKE_SOURCE_DIR}/models/gpt2-xl_ref.bin)
    add_test(NAME gpt2_xl_gpu_vs_huggingface
             COMMAND test_reference --gpu ${CMAKE_SOURCE_DIR}/models/gpt2-xl.bin
                     ${CMAKE_SOURCE_DIR}/models/gpt2-xl_ref.bin)
  endif()
  if(EXISTS ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
    add_test(NAME gpt2_gpu_vs_huggingface
             COMMAND test_reference --gpu ${CMAKE_SOURCE_DIR}/models/gpt2.bin
                     ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
  endif()
else()
  message(STATUS "CUDA not found: CPU-only build")
endif()
