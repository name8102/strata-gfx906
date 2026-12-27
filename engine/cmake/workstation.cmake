# Single-card Qwen4 development build. The shared .cu sources are compiled as HIP.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  message(FATAL_ERROR "The Workstation engine requires x86-64 Linux")
endif()
set(CMAKE_HIP_ARCHITECTURES "gfx906" CACHE STRING "Workstation GPU architecture")
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
  message(FATAL_ERROR "The Workstation engine requires -DCMAKE_HIP_ARCHITECTURES=gfx906")
endif()
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR STRATA_HIP_GFX906 OR STRATA_ENABLE_SYCL)
  message(FATAL_ERROR "Configure the Workstation engine in a fresh build directory without legacy backend options")
endif()
if((STRATA_GEOMETRY AND NOT STRATA_GEOMETRY STREQUAL "q4_lite") OR STRATA_GEOMETRY_FILE)
  message(FATAL_ERROR "The Workstation engine uses the Qwen4 q4_lite geometry")
endif()
set(geometry_include "${CMAKE_CURRENT_BINARY_DIR}/strata_geometry")
file(GENERATE OUTPUT "${geometry_include}/strata/core/geometry_selected.hpp"
  CONTENT "#pragma once\n#include \"strata/core/geometries/q4_lite.hpp\"\n")
include_directories(BEFORE "${geometry_include}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
find_package(rocblas CONFIG REQUIRED)
find_package(Threads REQUIRED)

# Match the archived gfx906 build. GPU implementation switches do not select a CMake backend.
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}" STRATA_HIP_GFX906=1
  STRATA_VERIFY_MAX_T=8 STRATA_Q6K_EXPERTS=1 STRATA_Q4_OPT=1 STRATA_HAVE_DFLASH2=1)
add_compile_options($<$<COMPILE_LANGUAGE:CXX,HIP>:-Wall> $<$<COMPILE_LANGUAGE:CXX,HIP>:-Wextra>)
set(gfx906_headers "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat")
add_library(strata_hip_runtime INTERFACE)
target_include_directories(strata_hip_runtime INTERFACE include "${gfx906_headers}")
target_compile_definitions(strata_hip_runtime INTERFACE __HIP_PLATFORM_AMD__=1)
target_link_libraries(strata_hip_runtime INTERFACE hip::host)

option(STRATA_BUILD_TESTS "Build the Workstation regression tests" OFF)
set(STRATA_CPU_X86 ON)
set(STRATA_QUANT_NO_GGML ON)
include(${CMAKE_CURRENT_LIST_DIR}/backends/quant.cmake)
strata_quant_layer()
set_target_properties(quant_bench PROPERTIES EXCLUDE_FROM_ALL TRUE)

add_library(strata_expert_layout STATIC src/kernels/cpu/expert_layout.cpp src/kernels/cpu/hadamard.cpp)
target_compile_options(strata_expert_layout PRIVATE -ffunction-sections -fdata-sections)
target_link_libraries(strata_expert_layout PUBLIC strata_quant)

function(strata_hip_sources)
  foreach(source IN LISTS ARGN)
    if(source MATCHES "\\.cu$")
      set_source_files_properties("${source}" PROPERTIES LANGUAGE HIP)
    endif()
  endforeach()
endfunction()

set(device_sources src/core/device.cu src/core/pinned.cu src/platform/memory.cpp
  src/platform/io_priority.cpp src/core/graph.cpp src/core/weights.cpp src/core/layout.cpp)
strata_hip_sources(${device_sources})
add_library(strata_core STATIC ${device_sources})
target_link_libraries(strata_core PUBLIC strata_hip_runtime)

set(kernel_sources
  src/kernels/cuda/dequant_s2.cu
  src/kernels/cuda/s2_gemv.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/s_gemv_pair.cu
  src/kernels/cuda/s2_gemv_quads.cu
  src/kernels/cuda/s2_gemv_fast.cu
  src/kernels/cuda/router_top10.cu
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/s2_expert_grouped.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/bf16_gemv.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_router.cu
  src/kernels/cuda/route_prior.cu
  src/kernels/cuda/native_gdn_preprocess.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_flash_attn.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_qsa_score.cu
  src/kernels/cuda/ple.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_stream.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/cvec.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/qsa_pack_score_i8.cu
  src/kernels/cuda/qsa_pattn.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/dflash2.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp)
strata_hip_sources(${kernel_sources})
# Round the FP32 quotient before ties-to-even INT8 code rounding.
set_property(SOURCE src/kernels/cuda/qsa_pack_score_i8.cu APPEND PROPERTY COMPILE_OPTIONS -fhip-fp32-correctly-rounded-divide-sqrt)
add_library(strata_kernels STATIC ${kernel_sources})
target_compile_definitions(strata_kernels PRIVATE STRATA_WORKSTATION_WINDOW_HC=1)
target_include_directories(strata_kernels PRIVATE third_party/ggml)
target_link_libraries(strata_kernels PUBLIC strata_core strata_quant)

set(prompt_math_sources src/ops/projection.cpp src/ops/projection_gemm.cu src/ops/moe.cpp src/ops/shared_expert.cu src/prefill/kernels.cu
  src/prefill/gdn_wy_gfx906.cu src/backend/hip/rocblas_gemm.cpp)
strata_hip_sources(${prompt_math_sources})
add_library(strata_prompt_math STATIC ${prompt_math_sources})
target_compile_definitions(strata_prompt_math PUBLIC STRATA_PREFILL_FUSED=1)
target_link_libraries(strata_prompt_math PUBLIC strata_kernels strata_quant roc::hipblas PRIVATE roc::rocblas)

add_library(strata_runtime_resources STATIC
  src/core/expert_source.cpp src/core/expert_cache.cpp
  src/core/native_dense.cpp src/core/native_head.cpp
  src/core/conversation_memory.cpp src/core/conversation_file.cpp)
target_compile_options(strata_runtime_resources PRIVATE -ffunction-sections -fdata-sections)
target_link_libraries(strata_runtime_resources PUBLIC strata_kernels strata_expert_layout)
add_executable(strata src/app/main.cpp src/app/serve.cpp src/app/vision_input.cpp src/runtime/engine.cpp
  src/runtime/dflash2.cpp src/runtime/conversations.cpp src/core/dflash2.cpp)
target_compile_options(strata PRIVATE -ffunction-sections -fdata-sections)
target_link_options(strata PRIVATE -Wl,--gc-sections)
target_link_libraries(strata PRIVATE strata_qwen4_execution Threads::Threads)

add_library(strata_qwen4_execution STATIC src/model/qwen4/chunk_attention.cpp src/model/qwen4/chunk_ple.cpp
  src/model/qwen4/window.cpp src/model/qwen4/output.cpp src/model/qwen4/input.cpp src/executor/window/executor.cpp
  src/executor/prefill/chunk_major.cpp src/executor/prefill/chunk_workspace.cpp src/executor/prefill/chunk_experts.cpp
  src/executor/prefill/expert_loan.cpp src/state/resident_sequence.cpp
  src/core/conversation_state.cpp src/core/conversation_snapshot.cpp)
target_compile_definitions(strata_qwen4_execution PRIVATE STRATA_WORKSTATION_WINDOW_HC=1)
target_link_libraries(strata_qwen4_execution PUBLIC strata_prompt_math strata_runtime_resources)
add_executable(workstation_chunk_attention EXCLUDE_FROM_ALL tests/hip/workstation_chunk_attention.cpp)
target_link_options(workstation_chunk_attention PRIVATE -Wl,--gc-sections)
target_link_libraries(workstation_chunk_attention PRIVATE strata_qwen4_execution)

set_source_files_properties(../terminal/tools/hip/replay_rocblas.cpp PROPERTIES LANGUAGE HIP)
add_executable(replay_rocblas EXCLUDE_FROM_ALL ../terminal/tools/hip/replay_rocblas.cpp)
target_include_directories(replay_rocblas PRIVATE include)
target_link_libraries(replay_rocblas PRIVATE hip::host roc::rocblas)
add_executable(replay_hc_inject EXCLUDE_FROM_ALL ../terminal/tools/hip/replay_hc_inject.cpp)
target_link_libraries(replay_hc_inject PRIVATE strata_prompt_math)
add_executable(tune_rocblas EXCLUDE_FROM_ALL ../terminal/tools/hip/tune_rocblas.cpp)
target_link_libraries(tune_rocblas PRIVATE hip::host roc::rocblas)

add_executable(qsa_select_bench EXCLUDE_FROM_ALL src/kernels/qsa_select_bench.cpp src/kernels/cuda/qsa_select.cu)
target_compile_definitions(qsa_select_bench PRIVATE STRATA_QSA_SCORE_BENCH=1)
target_link_libraries(qsa_select_bench PRIVATE strata_hip_runtime)

if(STRATA_BUILD_TESTS)
  enable_testing()
  function(workstation_test name source library)
    strata_hip_sources(${source})
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE ${library})
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endfunction()
  workstation_test(gemm_dequant_side_parity src/prefill/gemm_dequant_side_parity.cu strata_prompt_math)
  add_test(NAME gfx906_router_f32_output COMMAND gemm_dequant_side_parity --gfx906-router-f32)
  set_tests_properties(gfx906_router_f32_output PROPERTIES SKIP_RETURN_CODE 77)
  foreach(mode IN ITEMS f32 f16)
    add_test(NAME gfx906_raw_sliced_${mode} COMMAND gemm_dequant_side_parity --gfx906-raw-sliced ${mode})
    set_tests_properties(gfx906_raw_sliced_${mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  workstation_test(gfx906_gr_upmix_parity src/prefill/gr_upmix_parity.cu strata_prompt_math --max-t 8192)
  workstation_test(prefill_gr_write_norm_parity tests/hip/prefill_gr_write_norm_parity.cpp strata_prompt_math)
  workstation_test(gfx906_gdn_wy_parity tests/hip/gdn_wy_parity.cpp strata_prompt_math)
  workstation_test(kv_host_dma_parity src/prefill/kv_host_dma_parity.cpp strata_prompt_math)
  workstation_test(gfx906_expert_i8 tests/hip/gfx906_expert_i8.cpp strata_prompt_math)
  set(STRATA_GGML_ORACLE_ROOT "" CACHE PATH "Independent ggml prefix for the optional operator oracle")
  if(STRATA_GGML_ORACLE_ROOT)
    find_path(ggml_oracle_include ggml.h PATHS "${STRATA_GGML_ORACLE_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
    find_library(ggml_oracle_library ggml-base PATHS "${STRATA_GGML_ORACLE_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
    workstation_test(gfx906_operator_probe tests/hip/operator_probe.cpp strata_prompt_math mmvq)
    target_include_directories(gfx906_operator_probe PRIVATE "${ggml_oracle_include}")
    target_link_libraries(gfx906_operator_probe PRIVATE "${ggml_oracle_library}")
    add_test(NAME gfx906_expert_q8 COMMAND gfx906_operator_probe expert)
    set_tests_properties(gfx906_expert_q8 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  workstation_test(gdn_window_parity src/kernels/gdn_parity.cpp strata_kernels)
  workstation_test(window_gdn_replay_test tests/core/window_gdn_replay_test.cpp strata_qwen4_execution)
  workstation_test(hc_window_parity src/kernels/gr_parity.cpp strata_kernels)
  workstation_test(qsa_select_long_parity src/kernels/qsa_select_long_parity.cpp strata_kernels)
  workstation_test(qsa_topk_sample tests/hip/qsa_topk_sample.cpp strata_kernels)
  workstation_test(qsa_pattn_parity src/kernels/qsa_pattn_parity.cpp strata_kernels)
  add_test(NAME qsa_decode_parity COMMAND qsa_pattn_parity --decode)
  set_tests_properties(qsa_decode_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  workstation_test(dflash2_q4_parity src/core/dflash2_q4_parity.cpp strata_kernels)
  workstation_test(route_resident_parity src/kernels/route_resident_parity.cu strata_kernels)
  workstation_test(window_route tests/hip/window_route.cpp strata_kernels)
  workstation_test(workstation_resources tests/hip/workstation_resources.cpp strata_qwen4_execution)
  workstation_test(conversation_cache_test src/core/conversation_cache_test.cpp strata_hip_runtime)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  target_link_libraries(conversation_file_test PRIVATE Threads::Threads)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  workstation_test(conversation_copy_test src/core/conversation_copy_test.cpp strata_core)
  target_include_directories(conversation_copy_test PRIVATE src/core)
  target_compile_definitions(conversation_copy_test PRIVATE STRATA_RESOURCE_TEST_HOOKS=1)
  workstation_test(window_rule_test src/spec/window_rule_test.cpp strata_hip_runtime)
  workstation_test(sampler_parity src/kernels/sampler_parity.cpp strata_kernels --selftest)
  workstation_test(prefill_qsa_workspace_test tests/prefill/qsa_workspace_test.cpp strata_qwen4_execution)
  add_executable(rocblas_tuning_layout_test tests/hip/rocblas_tuning_layout_test.cpp)
  target_include_directories(rocblas_tuning_layout_test PRIVATE src/backend/hip)
  add_test(NAME rocblas_tuning_layout COMMAND rocblas_tuning_layout_test
    "${CMAKE_CURRENT_BINARY_DIR}/rocblas-layout-test.txt")
endif()
