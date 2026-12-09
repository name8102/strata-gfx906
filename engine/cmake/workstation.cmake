# Single-card Qwen4 development build. The shared .cu sources are compiled as HIP.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  message(FATAL_ERROR "The Workstation engine requires x86-64 Linux")
endif()
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx906")
  message(FATAL_ERROR "The Workstation engine requires -DCMAKE_HIP_ARCHITECTURES=gfx906")
endif()
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP OR STRATA_HIP_GFX906 OR STRATA_ENABLE_SYCL)
  message(FATAL_ERROR "Configure the Workstation engine in a fresh build directory without legacy backend options")
endif()
if((STRATA_GEOMETRY AND NOT STRATA_GEOMETRY STREQUAL "q4_lite") OR STRATA_GEOMETRY_FILE)
  message(FATAL_ERROR "The Workstation engine uses the Qwen4 q4_lite geometry")
endif()
set(STRATA_GEOMETRY q4_lite CACHE STRING "Workstation model geometry")
include(${CMAKE_CURRENT_LIST_DIR}/strata_geometry.cmake)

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
  STRATA_VERIFY_MAX_T=8 STRATA_Q6K_EXPERTS=1 STRATA_Q4_OPT=1 STRATA_HAVE_DFLASH2=1
  STRATA_WORKSTATION=1)
add_compile_options($<$<COMPILE_LANGUAGE:CXX,HIP>:-Wall> $<$<COMPILE_LANGUAGE:CXX,HIP>:-Wextra>)
set(gfx906_headers "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat")
add_library(strata_hip_runtime INTERFACE)
target_include_directories(strata_hip_runtime INTERFACE include "${gfx906_headers}")
target_compile_definitions(strata_hip_runtime INTERFACE __HIP_PLATFORM_AMD__=1)
target_link_libraries(strata_hip_runtime INTERFACE hip::host)

include(${CMAKE_CURRENT_LIST_DIR}/backends/cpu.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/backends/quant.cmake)
# The inherited CPU build macros also register unrelated tests. Register the Workstation
# tests below, without linking the CPU pool to the ggml test oracle.
set(workstation_tests ${STRATA_BUILD_TESTS})
set(STRATA_BUILD_TESTS OFF)
set(STRATA_CPU_X86 ON)
set(STRATA_NATIVE_EXPERTS ON)
set(STRATA_OWN_CPU_QUANT ON)
strata_cpu_kernels()
strata_quant_layer()
strata_cpu_native_experts()
set(STRATA_BUILD_TESTS ${workstation_tests})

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
target_link_libraries(strata_core PUBLIC strata_hip_runtime ${CMAKE_DL_LIBS})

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
  src/kernels/cuda/shared_expert.cu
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
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/cvec.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_prompt_attn.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/qsa_pattn.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/dflash2.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/rdna_gr.cu
  src/kernels/cuda/rdna_mmvq.cu
  src/kernels/cuda/megakernel_gdn.cu
  src/kernels/cuda/vhead_bitplane.cu
  src/kernels/cuda/dense_i8_tc.cu
  src/kernels/cuda/loop_adapter.cu
  src/kernels/cuda/nvfp4_decode_sm120_absent.cpp
  src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp)
strata_hip_sources(${kernel_sources})
add_library(strata_kernels STATIC ${kernel_sources})
target_include_directories(strata_kernels PRIVATE third_party/ggml)
target_link_libraries(strata_kernels PUBLIC strata_core roc::hipblas)

set(execution_sources src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp
  src/core/remote_experts.cpp src/core/remote_expert_opt.cu src/core/expert_cache.cpp
  src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp
  src/core/dflash2.cpp src/core/conversation_snapshot.cpp src/core/conversation_state.cpp
  src/core/conversation_memory.cpp src/core/peer_experts.cpp src/core/arch_defaults.cpp
  src/core/nv_defaults.cpp src/core/vmm.cpp src/core/conversation_file.cpp)
strata_hip_sources(${execution_sources})
set_source_files_properties(src/core/vmm.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_USE_HIP=1)
add_library(strata_engine STATIC ${execution_sources})
target_link_libraries(strata_engine PUBLIC strata_kernels strata_kernels_cpu)

set(prompt_kernels src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu
  src/prefill/moe_fused_iq_q36.cu src/prefill/moe_helpers.cu src/prefill/moe_f16_kq.cu
  src/prefill/moe_p1a.cu src/prefill/mmq_absent.cpp src/prefill/moe_fp4_tc_absent.cpp
  src/prefill/dense_fp4_tc_absent.cpp src/prefill/moe_fp8_mxf_tc_absent.cpp)
strata_hip_sources(${prompt_kernels})
add_library(strata_pf_own STATIC ${prompt_kernels})
target_include_directories(strata_pf_own PRIVATE third_party/ggml)
target_compile_definitions(strata_pf_own PRIVATE GGML_USE_HIP=1)
target_link_libraries(strata_pf_own PUBLIC strata_quant strata_hip_runtime)

set(prompt_math_sources src/prefill/gemm.cu src/prefill/kernels.cu
  src/prefill/gdn_chunk.cu src/prefill/gdn_wy_gfx906.cu src/prefill/rocblas_gemm.cpp)
strata_hip_sources(${prompt_math_sources})
add_library(strata_prompt_math STATIC ${prompt_math_sources})
target_compile_definitions(strata_prompt_math PUBLIC STRATA_PREFILL_FUSED=1 PRIVATE STRATA_ROCBLAS_AVAILABLE=1)
target_link_libraries(strata_prompt_math PUBLIC strata_kernels strata_pf_own roc::hipblas PRIVATE roc::rocblas)
add_library(strata_prefill STATIC src/prefill/prefill.cpp)
target_compile_definitions(strata_prefill PRIVATE STRATA_ROCBLAS_AVAILABLE=1)
target_link_libraries(strata_prefill PUBLIC strata_engine strata_prompt_math)

add_executable(strata src/program/generate.cpp)
target_link_libraries(strata PRIVATE strata_prefill strata_spec)

# Keep the development entry independent of the old execution and service targets.
# The expert source translation unit still contains unused legacy paths.
add_library(strata_runtime_resources STATIC EXCLUDE_FROM_ALL
  src/core/expert_source.cpp src/core/expert_cache.cpp
  src/core/native_dense.cpp src/core/native_head.cpp src/core/vmm.cpp
  src/core/conversation_memory.cpp src/core/conversation_file.cpp
  src/core/conversation_state.cpp src/core/conversation_snapshot.cpp)
target_compile_options(strata_runtime_resources PRIVATE -ffunction-sections -fdata-sections)
target_link_libraries(strata_runtime_resources PUBLIC strata_kernels strata_kernels_cpu)
add_executable(strata-runtime EXCLUDE_FROM_ALL src/app/main.cpp src/app/serve.cpp src/app/vision_input.cpp src/runtime/engine.cpp
  src/runtime/dflash2.cpp src/runtime/conversations.cpp src/core/dflash2.cpp)
# Bind the drafter to this runtime's borrowed targets, without the legacy
# multi-device head binding or session dispatcher.
target_compile_definitions(strata-runtime PRIVATE STRATA_DF2_NO_BIND=1)
target_compile_options(strata-runtime PRIVATE -ffunction-sections -fdata-sections)
target_link_options(strata-runtime PRIVATE -Wl,--gc-sections)
target_link_libraries(strata-runtime PRIVATE strata_qwen4_execution Threads::Threads)

add_library(strata_qwen4_execution STATIC EXCLUDE_FROM_ALL src/model/qwen4/chunk_attention.cpp src/model/qwen4/chunk_ple.cpp
  src/model/qwen4/window.cpp src/model/qwen4/output.cpp src/model/qwen4/input.cpp src/executor/window/executor.cpp
  src/executor/prefill/chunk_major.cpp src/executor/prefill/chunk_workspace.cpp src/executor/prefill/chunk_experts.cpp
  src/executor/prefill/expert_loan.cpp src/state/resident_sequence.cpp)
target_link_libraries(strata_qwen4_execution PUBLIC strata_prompt_math strata_runtime_resources)
add_executable(workstation_chunk_attention EXCLUDE_FROM_ALL tests/hip/workstation_chunk_attention.cpp)
target_link_options(workstation_chunk_attention PRIVATE -Wl,--gc-sections)
target_link_libraries(workstation_chunk_attention PRIVATE strata_qwen4_execution)

add_executable(replay_rocblas EXCLUDE_FROM_ALL ../terminal/tools/hip/replay_rocblas.cpp)
target_link_libraries(replay_rocblas PRIVATE hip::host roc::rocblas)
add_executable(tune_rocblas EXCLUDE_FROM_ALL ../terminal/tools/hip/tune_rocblas.cpp)
target_link_libraries(tune_rocblas PRIVATE hip::host roc::rocblas)

option(STRATA_BUILD_TESTS "Build the Workstation regression tests" OFF)
if(STRATA_BUILD_TESTS)
  enable_testing()
  function(workstation_test name source library)
    strata_hip_sources(${source})
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE ${library})
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endfunction()
  workstation_test(gemm_dequant_side_parity src/prefill/gemm_dequant_side_parity.cu strata_prefill)
  add_test(NAME gfx906_router_f32_output COMMAND gemm_dequant_side_parity --gfx906-router-f32)
  set_tests_properties(gfx906_router_f32_output PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT "STRATA_HGEMM_GFX906=2;STRATA_ROCBLAS_TUNING=")
  foreach(mode IN ITEMS 1 2)
    add_test(NAME gfx906_raw_sliced_${mode} COMMAND gemm_dequant_side_parity --gfx906-raw-sliced)
    set_tests_properties(gfx906_raw_sliced_${mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120
      ENVIRONMENT "STRATA_HGEMM_GFX906=${mode};STRATA_ROCBLAS_TUNING=")
  endforeach()
  workstation_test(gfx906_gr_upmix_parity src/prefill/gr_upmix_parity.cu strata_prefill --max-t 8192)
  workstation_test(gfx906_gdn_wy_parity tests/hip/gdn_wy_parity.cpp strata_prefill)
  workstation_test(kv_host_dma_parity src/prefill/kv_host_dma_parity.cpp strata_prefill)
  workstation_test(route_resident_parity src/kernels/route_resident_parity.cu strata_kernels)
  workstation_test(conversation_cache_test src/core/conversation_cache_test.cpp strata_hip_runtime)
  workstation_test(conversation_snapshot_test src/core/conversation_snapshot_test.cpp strata_engine)
  workstation_test(conversation_copy_test src/core/conversation_copy_test.cpp strata_engine)
  target_include_directories(conversation_copy_test PRIVATE src/core)
  workstation_test(window_rule_test src/spec/window_rule_test.cpp strata_spec)
  add_executable(rocblas_tuning_layout_test tests/hip/rocblas_tuning_layout_test.cpp)
  target_include_directories(rocblas_tuning_layout_test PRIVATE src/prefill)
  add_test(NAME rocblas_tuning_layout COMMAND rocblas_tuning_layout_test
    "${CMAKE_CURRENT_BINARY_DIR}/rocblas-layout-test.txt")
endif()
