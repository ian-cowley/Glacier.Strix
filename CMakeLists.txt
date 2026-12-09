cmake_minimum_required(VERSION 3.22)
project(GlacierStrix LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(STRIX_NATIVE_ZNVER5 "Compile CPU kernels with -march=znver5 (AMD Zen 5 AVX-512)" ON)

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenMP)

find_program(GLSLC_EXECUTABLE NAMES glslc REQUIRED)

# Common optimization flags
set(STRIX_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter -fPIC)
if(STRIX_NATIVE_ZNVER5)
    list(APPEND STRIX_CXX_FLAGS -march=znver5 -mtune=znver5)
else()
    list(APPEND STRIX_CXX_FLAGS -march=native)
endif()

# ---------------------------------------------------------------------------
# Shader compilation (GLSL 460 -> SPIR-V 1.6 / Vulkan 1.3)
# ---------------------------------------------------------------------------
file(GLOB STRIX_SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
set(STRIX_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${STRIX_SPV_DIR}")

set(STRIX_SPV_OUTPUTS "")
foreach(SHADER_SRC ${STRIX_SHADER_SOURCES})
    get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
    set(SPV_OUT "${STRIX_SPV_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPV_OUT}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -O "${SHADER_SRC}" -o "${SPV_OUT}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling GLSL shader ${SHADER_NAME}.comp -> ${SHADER_NAME}.spv"
        VERBATIM
    )
    list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
endforeach()

add_custom_target(strix_shaders ALL DEPENDS ${STRIX_SPV_OUTPUTS})

# ---------------------------------------------------------------------------
# Core runtime library (owned by core-arch: gguf, vk_runtime, ple_engram, tokenizer)
# ---------------------------------------------------------------------------
set(STRIX_CORE_SOURCES
    src/gguf_loader.cpp
    src/vk_runtime.cpp
    src/ple_engram.cpp
    src/tokenizer.cpp
)

add_library(strix_core STATIC ${STRIX_CORE_SOURCES})
target_include_directories(strix_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(strix_core PRIVATE ${STRIX_CXX_FLAGS})
target_compile_definitions(strix_core PUBLIC STRIX_DEFAULT_SHADER_DIR="${STRIX_SPV_DIR}")
target_link_libraries(strix_core PUBLIC Vulkan::Vulkan Threads::Threads)

# ---------------------------------------------------------------------------
# AVX-512 SIMD kernels library (owned by cpu-avx512-bridge)
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/avx512_kernels.cpp")
    add_library(strix_avx512 STATIC src/avx512_kernels.cpp)
    target_include_directories(strix_avx512 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_avx512 PRIVATE ${STRIX_CXX_FLAGS} -funroll-loops)
    target_link_libraries(strix_avx512 PUBLIC strix_core)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(strix_avx512 PUBLIC OpenMP::OpenMP_CXX)
    endif()
    set(STRIX_HAS_AVX512 TRUE)
else()
    set(STRIX_HAS_AVX512 FALSE)
endif()

# ---------------------------------------------------------------------------
# Vulkan kernel dispatch library (owned by vk-kernels)
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk_kernels.cpp")
    add_library(strix_vk_kernels STATIC src/vk_kernels.cpp)
    target_include_directories(strix_vk_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_vk_kernels PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix_vk_kernels PUBLIC strix_core)
    add_dependencies(strix_vk_kernels strix_shaders)
    set(STRIX_HAS_VK_KERNELS TRUE)
else()
    set(STRIX_HAS_VK_KERNELS FALSE)
endif()

# ---------------------------------------------------------------------------
# Full inference engine library (owned by engine-spec)
# ---------------------------------------------------------------------------
set(STRIX_ENGINE_SOURCES "")
foreach(ENG_SRC
    src/qwen4_runner.cpp
    src/mtp_speculator.cpp
    src/csv_svd_lmhead.cpp
    src/dflash2_drafter.cpp)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${ENG_SRC}")
        list(APPEND STRIX_ENGINE_SOURCES "${ENG_SRC}")
    endif()
endforeach()

if(STRIX_ENGINE_SOURCES AND STRIX_HAS_VK_KERNELS AND STRIX_HAS_AVX512)
    add_library(strix_engine STATIC ${STRIX_ENGINE_SOURCES})
    target_include_directories(strix_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_engine PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix_engine PUBLIC strix_core strix_vk_kernels strix_avx512)

    # Shared library C ABI (libglacier_strix.so) for Glacier.Inference P/Invoke
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_c_api.cpp")
        add_library(glacier_strix SHARED src/strix_c_api.cpp)
        target_include_directories(glacier_strix PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_options(glacier_strix PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(glacier_strix PRIVATE strix_engine)
        set_target_properties(glacier_strix PROPERTIES
            OUTPUT_NAME "glacier_strix"
            CXX_VISIBILITY_PRESET default
        )
    endif()

    # Standalone benchmark & parity verification CLI
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_main.cpp")
        add_executable(strix-bench src/strix_main.cpp)
        target_compile_options(strix-bench PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-bench PRIVATE strix_engine)
    endif()

    # OpenAI-compatible HTTP server for eval_bench V2/V3/Agentic suites
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_server.cpp")
        add_executable(strix-serve src/strix_server.cpp)
        target_compile_options(strix-serve PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-serve PRIVATE strix_engine)
    endif()
endif()

if(STRIX_HAS_AVX512 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hybrid_router.cpp")
    enable_testing()
    add_executable(strix-hybrid-router-tests tests/test_hybrid_router.cpp)
    target_compile_options(strix-hybrid-router-tests PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix-hybrid-router-tests PRIVATE strix_core)
    add_test(NAME strix_hybrid_router_tests COMMAND strix-hybrid-router-tests)
endif()
