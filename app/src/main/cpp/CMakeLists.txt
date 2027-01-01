cmake_minimum_required(VERSION 3.22.1)

project(PhoneLMNative LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(PHONELM_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
set(MNN_ROOT "${PHONELM_ROOT}/third_party/MNN")

option(PHONELM_ENABLE_QNN "Compile the SDK-specific QAIRT/QNN adapter" OFF)
option(PHONELM_ENABLE_HVX_MUON "Compile the W8 FastRPC Original Muon backend" OFF)
set(QAIRT_SDK_ROOT "" CACHE PATH "Root of a locally installed QAIRT SDK")
set(PHONELM_HVX_RPC_GENERATED_DIR "" CACHE PATH "Generated FastRPC stub/header directory")
set(HEXAGON_SDK_ROOT "" CACHE PATH "Root of the explicitly selected Hexagon SDK")
set(PHONELM_EXPECTED_QAIRT_BUILD_ID "" CACHE STRING "Expected QAIRT build id")

if(PHONELM_ENABLE_QNN)
    set(PHONELM_QAIRT_POLICY_FILE "${PHONELM_ROOT}/scripts/qairt_version.ps1")
    if(NOT EXISTS "${PHONELM_QAIRT_POLICY_FILE}")
        message(FATAL_ERROR "Missing QAIRT policy source: ${PHONELM_QAIRT_POLICY_FILE}")
    endif()
    file(READ "${PHONELM_QAIRT_POLICY_FILE}" PHONELM_QAIRT_POLICY_TEXT)
    string(REGEX MATCH "[$]PhoneLmQairtSdkRoot[ \t]*=[ \t]*'([^']+)'"
        _ "${PHONELM_QAIRT_POLICY_TEXT}")
    set(PHONELM_PINNED_QAIRT_SDK_ROOT "${CMAKE_MATCH_1}")
    string(REGEX MATCH "[$]PhoneLmQairtBuildId[ \t]*=[ \t]*'([^']+)'"
        _ "${PHONELM_QAIRT_POLICY_TEXT}")
    set(PHONELM_PINNED_QAIRT_BUILD_ID "${CMAKE_MATCH_1}")
    if(PHONELM_PINNED_QAIRT_SDK_ROOT STREQUAL "" OR
       PHONELM_PINNED_QAIRT_BUILD_ID STREQUAL "")
        message(FATAL_ERROR "Incomplete QAIRT policy source: ${PHONELM_QAIRT_POLICY_FILE}")
    endif()
    file(TO_CMAKE_PATH "${PHONELM_PINNED_QAIRT_SDK_ROOT}"
        PHONELM_PINNED_QAIRT_SDK_ROOT)
    file(TO_CMAKE_PATH "${QAIRT_SDK_ROOT}" QAIRT_SDK_ROOT)
    if(QAIRT_SDK_ROOT STREQUAL "")
        message(FATAL_ERROR "PHONELM_ENABLE_QNN=ON requires explicit QAIRT_SDK_ROOT")
    endif()
    if(NOT QAIRT_SDK_ROOT STREQUAL PHONELM_PINNED_QAIRT_SDK_ROOT)
        message(FATAL_ERROR
            "QAIRT_SDK_ROOT differs from scripts/qairt_version.ps1; fallback is forbidden")
    endif()
    if(PHONELM_EXPECTED_QAIRT_BUILD_ID STREQUAL "")
        message(FATAL_ERROR
            "PHONELM_ENABLE_QNN=ON requires explicit PHONELM_EXPECTED_QAIRT_BUILD_ID")
    endif()
    if(NOT PHONELM_EXPECTED_QAIRT_BUILD_ID STREQUAL PHONELM_PINNED_QAIRT_BUILD_ID)
        message(FATAL_ERROR
            "PHONELM_EXPECTED_QAIRT_BUILD_ID differs from scripts/qairt_version.ps1")
    endif()
endif()

set(PHONELM_QAIRT_SDK_DETECTED 0)
set(PHONELM_QAIRT_SDK_ROOT_TEXT "NOT_SET")
if(NOT QAIRT_SDK_ROOT STREQUAL "" AND EXISTS "${QAIRT_SDK_ROOT}")
    # Header-name discovery is only an installation check. It is deliberately
    # not treated as proof that an Android runtime, HTP libraries, or samples
    # are usable. scripts/check_qairt.* performs the wider inventory.
    file(GLOB_RECURSE PHONELM_QNN_INTERFACE_HEADERS
        LIST_DIRECTORIES FALSE "${QAIRT_SDK_ROOT}/QnnInterface.h")
    file(GLOB_RECURSE PHONELM_QNN_TYPES_HEADERS
        LIST_DIRECTORIES FALSE "${QAIRT_SDK_ROOT}/QnnTypes.h")
    if(PHONELM_QNN_INTERFACE_HEADERS AND PHONELM_QNN_TYPES_HEADERS)
        set(PHONELM_QAIRT_SDK_DETECTED 1)
        set(PHONELM_QAIRT_SDK_ROOT_TEXT "${QAIRT_SDK_ROOT}")
    endif()
endif()

if(PHONELM_ENABLE_QNN AND NOT PHONELM_QAIRT_SDK_DETECTED)
    message(FATAL_ERROR
        "PHONELM_ENABLE_QNN=ON but required QnnInterface.h and QnnTypes.h were not found below "
        "QAIRT_SDK_ROOT='${QAIRT_SDK_ROOT}'. The MNN-only build works with QNN OFF.")
endif()

if(PHONELM_ENABLE_QNN)
    file(READ "${QAIRT_SDK_ROOT}/include/QNN/QnnSdkBuildId.h" _qairt_build_header)
    string(REGEX MATCH "QNN_SDK_BUILD_ID[ \t]+\"v([^\"]+)\"" _ "${_qairt_build_header}")
    if(NOT CMAKE_MATCH_1 STREQUAL PHONELM_EXPECTED_QAIRT_BUILD_ID)
        message(FATAL_ERROR "Mixed QAIRT distribution: expected=${PHONELM_EXPECTED_QAIRT_BUILD_ID}, headers=${CMAKE_MATCH_1}")
    endif()
    message(STATUS "PhoneLM QAIRT SDK: ${QAIRT_SDK_ROOT} (${CMAKE_MATCH_1})")
endif()
# QNN OFF must never compile or link a QAIRT-bound source. Conversely, QNN ON
# must never fall back to the stub: it selects the audited adapter only. The
# adapter is intentionally absent until a locally installed SDK can be read.
set(PHONELM_QNN_RUNTIME_SOURCE qnn/qnn_runtime_stub.cpp)
set(PHONELM_QNN_OPTIONAL_SOURCES "")
if(PHONELM_ENABLE_QNN)
    set(PHONELM_QNN_RUNTIME_QAIRT_SOURCE
        "${CMAKE_CURRENT_LIST_DIR}/qnn/qnn_runtime_qairt.cpp")
    if(NOT EXISTS "${PHONELM_QNN_RUNTIME_QAIRT_SOURCE}")
        message(FATAL_ERROR
            "BLOCKED_BY_QAIRT_ADAPTER_NOT_IMPLEMENTED: QAIRT headers were found, but "
            "qnn_runtime_qairt.cpp does not exist. Audit this installed SDK's headers, "
            "official Android samples, exact libraries, and DSP deployment procedure "
            "before adding the adapter. The stub is never linked into a QNN-enabled build.")
    endif()
    set(PHONELM_QNN_RUNTIME_SOURCE qnn/qnn_runtime_qairt.cpp)
    list(APPEND PHONELM_QNN_OPTIONAL_SOURCES
        qnn/qnn_host_quantization.cpp
        qnn/qnn_hybrid_training.cpp
    )
endif()

if(NOT EXISTS "${MNN_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
        "Pinned MNN source is missing at ${MNN_ROOT}. "
        "Run scripts/fetch_mnn.ps1 from the repository root first.")
endif()

# MNN 3.5.0, commit c35f14f3ab5cb65094863b9a0e888370b027a670.
# A monolithic shared library deliberately avoids static-link dead stripping of
# gradient registrations and GPU RuntimeCreator initializers.
set(MNN_BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(MNN_SEP_BUILD OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_FOR_ANDROID_COMMAND ON CACHE BOOL "" FORCE)
set(MNN_BUILD_TRAIN ON CACHE BOOL "" FORCE)
set(MNN_OPENCL ON CACHE BOOL "" FORCE)
set(MNN_VULKAN ON CACHE BOOL "" FORCE)
set(MNN_VULKAN_IMAGE ON CACHE BOOL "" FORCE)
set(MNN_ARM82 ON CACHE BOOL "" FORCE)

# SME2 and KleidiAI are unrelated to this FP32 GPU-training probe. Keeping them
# off also avoids making the CPU baseline depend on optional new CPU features.
set(MNN_SME2 OFF CACHE BOOL "" FORCE)
set(MNN_KLEIDIAI OFF CACHE BOOL "" FORCE)

set(MNN_USE_SYSTEM_LIB OFF CACHE BOOL "" FORCE)
set(MNN_USE_LOGCAT ON CACHE BOOL "" FORCE)
set(MNN_BUILD_MINI OFF CACHE BOOL "" FORCE)
set(MNN_SKIPBUILD_GEOMETRY OFF CACHE BOOL "" FORCE)
set(MNN_REDUCE_SIZE OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_CONVERTER OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_QUANTOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_OPENCV OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_AUDIO OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_LLM OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_DIFFUSION OFF CACHE BOOL "" FORCE)
set(MNN_JNI OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(MNN_SUPPORT_TRANSFORMER_FUSE OFF CACHE BOOL "" FORCE)
set(MNN_GPU_TIME_PROFILE OFF CACHE BOOL "" FORCE)
set(MNN_GPU_TRACE OFF CACHE BOOL "" FORCE)

# EXCLUDE_FROM_ALL prevents MNN's desktop-oriented train demo executables from
# being built for Android. The MNN target still pulls the official MNNTrain
# object sources into libMNN.so because MNN_BUILD_TRAIN is ON.
add_subdirectory("${MNN_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/mnn" EXCLUDE_FROM_ALL)

add_library(phonelm_native SHARED
    native_bridge.cpp
    benchmark_runner.cpp
    cpu_reference_training.cpp
    tiny_language_model_cpu.cpp
    nicopedia_muon_optimizer.cpp
    nicopedia_htp_muon.cpp
    nicopedia_hvx_muon.cpp
    nicopedia_muon_checkpoint.cpp
    validation_checkpoint.cpp
    mnn_training_test.cpp
    training_engine.cpp
    qnn/qnn_backend_info.cpp
    qnn/qnn_linear_training.cpp
    qnn/qnn_mlp_training.cpp
    qnn/qnn_transformer.cpp
    qnn/qnn_transformer_training.cpp
    qnn/nicopedia_loss1c_headless.cpp
    qnn/qnn_prepared_generation.cpp
    qnn/qnn_first_nonfinite_diagnostics.cpp
    qnn/qnn_reproducibility.cpp
    qnn/qnn_training_benchmark.cpp
    qnn/qnn_graph_shape_validator.cpp
    ${PHONELM_QNN_RUNTIME_SOURCE}
    ${PHONELM_QNN_OPTIONAL_SOURCES}
    qnn/qnn_tensor.cpp
)

# The headless benchmark is packaged in a debuggable APK, but the compared
# optimizer implementations must use production optimization on both CPU and
# host-side HVX packing paths.
set_source_files_properties(
    nicopedia_muon_optimizer.cpp
    nicopedia_htp_muon.cpp
    nicopedia_hvx_muon.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

# Training orchestration and QNN binding/validation are numerical hot paths
# (batch accumulation, poison/finite scans, registry walks and state ownership).
# Keep debug symbols,
# but do not run these loops at -O0 in the debuggable research APK. Disable
# contraction so multiply-then-add retains the established FP32 rounding and
# batch reduction order; finite/poison checks still use ordinary IEEE math.
set_source_files_properties(
    qnn/qnn_transformer_training.cpp
    ${PHONELM_QNN_RUNTIME_SOURCE}
    PROPERTIES COMPILE_OPTIONS "-O2;-ffp-contract=off")

# The parameter registry and parameter lifetime code share the CPU-reference
# translation unit. Optimize these per-sample/mixed-optimizer calls while
# preserving this unit's existing FP contraction policy for the CPU oracle.
set_source_files_properties(tiny_language_model_cpu.cpp
    PROPERTIES COMPILE_OPTIONS "-O2")

if(PHONELM_ENABLE_HVX_MUON)
    if(NOT PHONELM_ENABLE_QNN)
        message(FATAL_ERROR "HVX Muon is only valid in the QNN hybrid-training build")
    endif()
    if(PHONELM_HVX_RPC_GENERATED_DIR STREQUAL "" OR
       NOT EXISTS "${PHONELM_HVX_RPC_GENERATED_DIR}/hexatrain_hvx_probe_stub.c" OR
       NOT EXISTS "${PHONELM_HVX_RPC_GENERATED_DIR}/hexatrain_hvx_probe.h")
        message(FATAL_ERROR "HVX Muon requires explicitly generated QAIC stub/header")
    endif()
    if(HEXAGON_SDK_ROOT STREQUAL "" OR
       NOT EXISTS "${HEXAGON_SDK_ROOT}/incs/rpcmem.h" OR
       NOT EXISTS "${HEXAGON_SDK_ROOT}/ipc/fastrpc/remote/ship/android_aarch64/libcdsprpc.so")
        message(FATAL_ERROR "HVX Muon requires an explicit complete Hexagon SDK root")
    endif()
    target_sources(phonelm_native PRIVATE
        "${PHONELM_HVX_RPC_GENERATED_DIR}/hexatrain_hvx_probe_stub.c")
    target_include_directories(phonelm_native PRIVATE
        "${PHONELM_HVX_RPC_GENERATED_DIR}"
        "${HEXAGON_SDK_ROOT}/incs"
        "${HEXAGON_SDK_ROOT}/incs/stddef")
    target_link_directories(phonelm_native PRIVATE
        "${HEXAGON_SDK_ROOT}/ipc/fastrpc/remote/ship/android_aarch64")
    target_link_libraries(phonelm_native PRIVATE cdsprpc)
endif()

target_include_directories(phonelm_native PRIVATE
    "${MNN_ROOT}/include"
    "${MNN_ROOT}/source"
    "${MNN_ROOT}/express"
    "${MNN_ROOT}/schema/current"
    "${MNN_ROOT}/3rd_party/flatbuffers/include"
    "${MNN_ROOT}/tools/train/source/grad"
    "${MNN_ROOT}/tools/train/source/optimizer"
)
if(PHONELM_ENABLE_QNN)
    target_include_directories(phonelm_native PRIVATE "${QAIRT_SDK_ROOT}/include/QNN")
    target_compile_options(phonelm_native PRIVATE
        "-ffile-prefix-map=${QAIRT_SDK_ROOT}=QAIRT_SDK"
        "-fdebug-prefix-map=${QAIRT_SDK_ROOT}=QAIRT_SDK")
endif()

target_compile_options(phonelm_native PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

target_compile_definitions(phonelm_native PRIVATE
    PHONELM_ENABLE_QNN=$<BOOL:${PHONELM_ENABLE_QNN}>
    PHONELM_ENABLE_HVX_MUON=$<BOOL:${PHONELM_ENABLE_HVX_MUON}>
    PHONELM_QAIRT_SDK_DETECTED=${PHONELM_QAIRT_SDK_DETECTED}
    PHONELM_QAIRT_SDK_ROOT_TEXT="LOCAL_SDK_SELECTED_AT_BUILD_TIME"
)

target_link_libraries(phonelm_native PRIVATE
    MNN
    android
    log
)
