cmake_minimum_required(VERSION 3.21)
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to build for")
endif()
set(VENV_NAME ".venv" CACHE STRING "Name of the virtual environment")
set(PROJ_NAME "fourcell")
set(CMAKE_UTILS_DIR "${CMAKE_CURRENT_LIST_DIR}/../cmake")
include(${CMAKE_UTILS_DIR}/cmakePrologue.cmake)
include(${CMAKE_UTILS_DIR}/utilFuncs.cmake)
project(${PROJ_NAME} LANGUAGES CXX CUDA)
include(${CMAKE_UTILS_DIR}/flashVenv.cmake)

# Exact-row-max timing variants for the four-cell ablation.
# Cells A (r0-r0) and B (r12-r4) with the shared 16-row max already exist as
# ../fwd_scan64/bin/bench-h64-r0-r0 and bench-h64-r12-r4 (built 2026-11-26).
# Here we build cells C and D with #define USE_EXACT_ROW_MAX 1.
function(add_ratio_variant tag src main_src)
  add_executable(${tag} ${main_src} ${src})
  target_compile_options(${tag} PRIVATE --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math)
  target_include_directories(${tag} PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(${tag} PRIVATE ${TORCH_LIBRARIES})
  target_include_directories(${tag} PRIVATE ${CUTLASS_INCLUDE_DIR})
  target_include_directories(${tag} PRIVATE ${CSRC_FLASH_ATTN_SRC_DIR})
  target_include_directories(${tag} PRIVATE ${CUSTOM_API_DIR})
  target_include_directories(${tag} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../fwd_scan64/benches)
  # torch shared libs carry undefined refs to libs absent on this box (libcudnn/libsleef)
  target_link_options(${tag} PRIVATE "-Wl,--allow-shlib-undefined")
  # libsleef.so.3 / libprotobuf.so.29.3.0 / libabsl* only exist in this conda env
  target_link_options(${tag} PRIVATE "-Wl,-rpath,/data/home/xuzz/miniconda3/envs/infini/lib")
endfunction()

add_ratio_variant(bench-h64-r0-r0-exact  benches/hdim64-noncausal-r0-r0-exact.cu  main-bench-h64-r0-r0-exact.cu)
add_ratio_variant(bench-h64-r12-r4-exact benches/hdim64-noncausal-r12-r4-exact.cu main-bench-h64-r12-r4-exact.cu)
add_ratio_variant(bench-h64-r0-r0-exact-redux  benches/hdim64-noncausal-r0-r0-exact-redux.cu  main-bench-h64-r0-r0-exact-redux.cu)
add_ratio_variant(bench-h64-r12-r4-exact-redux benches/hdim64-noncausal-r12-r4-exact-redux.cu main-bench-h64-r12-r4-exact-redux.cu)
