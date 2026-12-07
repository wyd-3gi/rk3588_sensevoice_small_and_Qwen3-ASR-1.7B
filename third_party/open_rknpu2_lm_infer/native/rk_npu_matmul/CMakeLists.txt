cmake_minimum_required(VERSION 3.16)
project(rknpu2_matmul_open LANGUAGES C CXX)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)

option(RK_NPU_ENABLE_TRACE "Enable in-process Perfetto diagnostic traces" OFF)
set(RK_NPU_PERFETTO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/perfetto-v58.2"
    CACHE PATH "Pinned Perfetto v58.2 amalgamated SDK directory")
if(RK_NPU_ENABLE_TRACE)
  if(NOT EXISTS "${RK_NPU_PERFETTO_ROOT}/perfetto.h" OR NOT EXISTS "${RK_NPU_PERFETTO_ROOT}/perfetto.cc")
    message(FATAL_ERROR "Run python3 ${CMAKE_CURRENT_SOURCE_DIR}/tools/bootstrap_perfetto.py first")
  endif()
  find_package(Threads REQUIRED)
  add_library(rk_npu_perfetto_sdk STATIC "${RK_NPU_PERFETTO_ROOT}/perfetto.cc")
  set_target_properties(rk_npu_perfetto_sdk PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(rk_npu_perfetto_sdk PUBLIC "${RK_NPU_PERFETTO_ROOT}")
  target_link_libraries(rk_npu_perfetto_sdk PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  # Both driver variants and their callers use this single category/session
  # owner, even when static and shared driver libraries enter one executable.
  add_library(rk_npu_trace SHARED src/rk_npu_trace.cpp)
  target_include_directories(rk_npu_trace PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${RK_NPU_PERFETTO_ROOT}>
    $<INSTALL_INTERFACE:include>)
  target_compile_definitions(rk_npu_trace PUBLIC RK_NPU_ENABLE_TRACE=1)
  target_link_libraries(rk_npu_trace PRIVATE rk_npu_perfetto_sdk)
endif()

set(RK_NPU_AARCH64_FP16_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  check_cxx_compiler_flag("-march=armv8.2-a+fp16" RK_NPU_HAS_ARMV82_FP16_FLAG)
  if(RK_NPU_HAS_ARMV82_FP16_FLAG)
    set(RK_NPU_AARCH64_FP16_FLAGS "-march=armv8.2-a+fp16")
  endif()
endif()

# ---- module sources (one translation unit per datapath + shared core) ----
set(RK_NPU_SRCS
  src/rk_npu_core.cpp          # device / memory / submit / PC-chain (shared)
  src/rk_npu_cpu_kernels.cpp   # CPU-side layout pack/unpack kernels
  src/rk_npu_dcomp.cpp         # standalone lossless normal codec + basic RTN
  src/rk_npu_kn_plan.cpp       # persistent split-K / multi-core-N plan
  src/rk_npu_i8_dpu_chain.cpp  # optional SDK-style INT32 reduce + NPU dequant
  src/rk_npu_autotune_common.cpp # shared resources, timing and ranking
  src/rk_npu_autotune_cache.cpp  # shared cache paths and atomic I/O
  src/rk_npu_quant_matmul.cpp  # typed single-GEMM autotune/execution API
  src/rk_npu_matmul_i8.cpp     # int8 x int8 -> fp32 matmul
  src/rk_npu_moe_w8.cpp        # routed W8 SwiGLU, shared weights/workspace
  src/rk_npu_moe_cpu.cpp       # fused W4/W8 expert middle and native A8 packing
  src/rk_npu_i4_cpu.cpp        # INT4 packing + INT16 partial reduction
  src/rk_npu_i4_bounds.cpp     # weight-only INT16 bounds and safe K selection
  src/rk_npu_i4_regs.cpp       # native W4A4 register body only
  src/rk_npu_i4_plan.cpp       # persistent K/M/N tiles + shared packed B
  src/rk_npu_i4_executor.cpp   # optional CPU/NPU K-wave pipeline
  src/rk_npu_matmul_i4.cpp     # integer-only C ABI + input producer boundary
  src/rk_npu_flatquant_regs.cpp # FP16 GEMM with fold2 transpose writeback
  src/rk_npu_flatquant_cpu.cpp # initial pack and native-output scan/INT4 packing
  src/rk_npu_flatquant.cpp     # reusable transform weights and double-buffer pipeline
  src/rk_npu_w4a4_linear_cpu.cpp # packed INT4 input producer
  src/rk_npu_w4a4_output.cpp   # native INT32 accumulation and cache-line output
  src/rk_npu_w4a4_linear.cpp   # fused FP32/FP16 W4A4 Linear C ABI
  src/rk_npu_w4a8_quant.cpp    # full-token A8 scale + fused MSD/native packing
  src/rk_npu_w4a8_output.cpp   # partial MSD reconstruction + floating output
  src/rk_npu_w4a8_swiglu.cpp   # fused CPU SwiGLU, two-wave consumption and maxabs
  src/rk_npu_w4a8_chain.cpp    # one per-core PC chain over all K waves
  src/rk_npu_w4a8_npu_reduce.cpp # optional retained-partial INT32 Conv consumer
  src/rk_npu_w4a8.cpp          # shared scaled W4 weights + f32/f16 entry points
  src/rk_npu_w4a8_tune_policy.cpp # weight-aware candidate and cache identity policy
  src/rk_npu_w4a8_tune_data.cpp   # deterministic calibration and independent oracle
  src/rk_npu_w4a8_tune_cache.cpp  # W4 strategy serialization
  src/rk_npu_w4a8_tune.cpp        # W4 complete-call tuning
  src/rk_npu_w4a8_tune_family.cpp # shared K selection across M values
  src/rk_npu_matmul_f16.cpp    # fp16 x fp16 -> fp16 matmul + fused MUL/ADD
  src/rk_npu_gdn.cpp          # scalar GDN C API, workspace and CPU workers
  src/rk_npu_gdn_device.cpp   # native TF32 GEMM / FP32 DPU task chains
  src/rk_npu_gdn_prefill.cpp  # chunked GDN and fused CPU Conv/SiLU/L2 producer
  src/rk_npu_attention_f16.cpp # experimental causal/no-mask/boolean GQA workspace
  src/rk_npu_attention_f16_cache.cpp # persistent native KV and tail staging
  src/rk_npu_attention_f16_pipeline.cpp # two-slot query-block CPU/NPU overlap
  src/rk_npu_mla_f16.cpp      # Ling tiny gated MLA: expanded / absorbed latent cache
  src/rk_npu_mm.cpp           # additive raw MM/BMM descriptor and FP16 executor
  src/rk_npu_mm_gelu.cpp      # fused FP16 GEMM/bias/GELU
  src/rk_npu_mm_tune.cpp      # explicit FP16/BF16 complete-call tuning
  src/rk_npu_float_reduce.cpp # device-resident FP16 partial Add tree
  src/rk_npu_add_rmsnorm_f16.cpp)
if(NOT RK_NPU_ENABLE_TRACE)
  list(APPEND RK_NPU_SRCS src/rk_npu_trace.cpp)
endif()

set(RK_NPU_PUBLIC_HEADERS
  include/rk_npu_common.h
  include/rk_npu_trace.h
  include/rk_npu_matmul.h
  include/rk_npu_moe_w8.h
  include/rk_npu_matmul_i4.h
  include/rk_npu_w4a4_linear.h
  include/rk_npu_w4a8.h
  include/rk_npu_w4a8_tune.h
  include/rk_npu_quant_matmul.h
  include/rk_npu_matmul_f16.h
  include/rk_npu_gdn.h
  include/rk_npu_attention_f16.h
  include/rk_npu_mla_f16.h
  include/rk_npu_mm.h
  include/rk_npu_mm_gelu.h
  include/rk_npu_mm_tune.h
  include/rk_npu_add_rmsnorm_f16.h)

# ---- the C-ABI shared library (callable like librknnrt.so) ----
add_library(rk_npu_matmul SHARED ${RK_NPU_SRCS})
target_include_directories(rk_npu_matmul PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
set_target_properties(rk_npu_matmul PROPERTIES
  PUBLIC_HEADER "${RK_NPU_PUBLIC_HEADERS}")
target_compile_options(rk_npu_matmul PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(rk_npu_matmul PUBLIC OpenMP::OpenMP_CXX Threads::Threads)

# also a static lib for easy embedding
add_library(rk_npu_matmul_static STATIC ${RK_NPU_SRCS})
target_include_directories(rk_npu_matmul_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(rk_npu_matmul_static PROPERTIES OUTPUT_NAME rk_npu_matmul)
target_compile_options(rk_npu_matmul_static PRIVATE ${RK_NPU_AARCH64_FP16_FLAGS})
target_link_libraries(rk_npu_matmul_static PUBLIC OpenMP::OpenMP_CXX Threads::Threads)
set_property(SOURCE src/rk_npu_gdn_prefill.cpp APPEND PROPERTY COMPILE_OPTIONS -O3 -ffp-contract=off)
set_property(SOURCE src/rk_npu_w4a8_swiglu.cpp APPEND PROPERTY COMPILE_OPTIONS -O3)
set_property(SOURCE src/rk_npu_moe_cpu.cpp APPEND PROPERTY COMPILE_OPTIONS -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set_property(SOURCE src/rk_npu_gdn_prefill.cpp APPEND PROPERTY COMPILE_OPTIONS -mtune=cortex-a76)
endif()
if(RK_NPU_ENABLE_TRACE)
  target_link_libraries(rk_npu_matmul PUBLIC rk_npu_trace)
  target_link_libraries(rk_npu_matmul_static PUBLIC rk_npu_trace)
else()
  target_compile_definitions(rk_npu_matmul PUBLIC RK_NPU_ENABLE_TRACE=0)
  target_compile_definitions(rk_npu_matmul_static PUBLIC RK_NPU_ENABLE_TRACE=0)
endif()

# ---- demo executables ----
