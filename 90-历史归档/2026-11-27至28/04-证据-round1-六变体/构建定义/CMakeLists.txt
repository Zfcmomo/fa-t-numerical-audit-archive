cmake_minimum_required(VERSION 3.21)

if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures to build for")
endif()

set(VENV_NAME ".venv" CACHE STRING "Name of the virtual environment")
set(PROJ_NAME "ratio_sweep")
set(CMAKE_UTILS_DIR "${CMAKE_CURRENT_LIST_DIR}/../cmake")

include(${CMAKE_UTILS_DIR}/cmakePrologue.cmake)
include(${CMAKE_UTILS_DIR}/utilFuncs.cmake)
project(${PROJ_NAME} LANGUAGES CXX CUDA)
include(${CMAKE_UTILS_DIR}/flashVenv.cmake)

function(add_ratio_variant tag src main_src)
  add_executable(${tag} ${main_src} ${src})
  target_compile_options(${tag} PRIVATE --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math)
  target_include_directories(${tag} PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(${tag} PRIVATE ${TORCH_LIBRARIES})
  target_include_directories(${tag} PRIVATE ${CUTLASS_INCLUDE_DIR})
  target_include_directories(${tag} PRIVATE ${CSRC_FLASH_ATTN_SRC_DIR})
  target_include_directories(${tag} PRIVATE ${CUSTOM_API_DIR})
endfunction()

add_ratio_variant(bench-h64-r0-r0 benches/hdim64-noncausal-r0-r0.cu main-bench-h64-r0-r0.cu)

add_ratio_variant(bench-h64-r12-r4 benches/hdim64-noncausal-r12-r4.cu main-bench-h64-r12-r4.cu)

add_ratio_variant(bench-h64-r16-r16 benches/hdim64-noncausal-r16-r16.cu main-bench-h64-r16-r16.cu)

add_ratio_variant(bench-h128-r0-r0 benches/hdim128-noncausal-r0-r0.cu main-bench-h128-r0-r0.cu)

add_ratio_variant(bench-h128-r4-r4 benches/hdim128-noncausal-r4-r4.cu main-bench-h128-r4-r4.cu)

add_ratio_variant(bench-h128-r8-r8 benches/hdim128-noncausal-r8-r8.cu main-bench-h128-r8-r8.cu)
