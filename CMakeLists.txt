cmake_minimum_required(VERSION 3.16)
project(llm_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # -O3; Debug builds are ~10x slower
endif()

# The engine itself, as a library the CLI and tests both link against.
add_library(engine src/ops.cpp src/gpt2.cpp src/tokenizer.cpp)
target_include_directories(engine PUBLIC include)
target_compile_options(engine PRIVATE -Wall -Wextra)

# OpenMP spreads work across CPU cores. Optional: Apple's clang doesn't ship
# it (brew install libomp adds it); without it everything runs on one core.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(engine PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP found: multi-threaded build")
else()
  message(STATUS "OpenMP not found: single-threaded build")
endif()

add_executable(gpt2 src/main.cpp)
target_link_libraries(gpt2 PRIVATE engine)

# ---- tests: run with `ctest --test-dir build --output-on-failure` ----
enable_testing()
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE engine)
add_executable(test_reference tests/test_reference.cpp)
target_link_libraries(test_reference PRIVATE engine)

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
endif()

# Runs only once you've exported the real weights into models/.
if(EXISTS ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
  add_test(NAME gpt2_vs_huggingface
           COMMAND test_reference ${CMAKE_SOURCE_DIR}/models/gpt2.bin
                   ${CMAKE_SOURCE_DIR}/models/gpt2_ref.bin)
endif()
