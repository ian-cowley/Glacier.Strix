cmake_minimum_required(VERSION 3.22)
project(GlacierStrix VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(WIN32)
    option(STRIX_NATIVE_ZNVER5 "Compile CPU kernels with Zen 5 AVX-512" OFF)
else()
    option(STRIX_NATIVE_ZNVER5 "Compile CPU kernels with -march=znver5 (AMD Zen 5 AVX-512)" ON)
endif()

set(STRIX_PRECOMPILED_SHADER_DIR "" CACHE PATH "Optional directory with precompiled *.spv shaders (fallback when glslc is unavailable)")

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenMP)

# Locate glslc: explicit GLSLC_EXECUTABLE > Vulkan::glslc > VULKAN_SDK / PATH
set(STRIX_GLSLC "")
if(GLSLC_EXECUTABLE AND EXISTS "${GLSLC_EXECUTABLE}")
    set(STRIX_GLSLC "${GLSLC_EXECUTABLE}")
elseif(TARGET Vulkan::glslc)
    get_target_property(_vk_glslc Vulkan::glslc IMPORTED_LOCATION)
    if(_vk_glslc AND EXISTS "${_vk_glslc}")
        set(STRIX_GLSLC "${_vk_glslc}")
    endif()
endif()
if(NOT STRIX_GLSLC)
    find_program(GLSLC_EXECUTABLE
        NAMES glslc glslc.exe
        HINTS
            "$ENV{VULKAN_SDK}/Bin"
            "$ENV{VULKAN_SDK}/bin"
            "${Vulkan_INCLUDE_DIR}/../Bin"
            "${Vulkan_INCLUDE_DIR}/../bin"
    )
    if(GLSLC_EXECUTABLE)
        set(STRIX_GLSLC "${GLSLC_EXECUTABLE}")
    endif()
endif()

# Common optimization flags
set(STRIX_SIMD_EXTRA_FLAGS "")
if(MSVC)
    set(STRIX_CXX_FLAGS $<$<NOT:$<CONFIG:Debug>>:/O2> /W3 /bigobj /EHsc)
    if(STRIX_NATIVE_ZNVER5)
        list(APPEND STRIX_CXX_FLAGS /arch:AVX512)
    else()
        list(APPEND STRIX_CXX_FLAGS /arch:AVX2)
    endif()
else()
    set(STRIX_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter -fPIC)
    if(STRIX_NATIVE_ZNVER5)
        list(APPEND STRIX_CXX_FLAGS -march=znver5 -mtune=znver5)
    else()
        list(APPEND STRIX_CXX_FLAGS -march=native)
    endif()
    set(STRIX_SIMD_EXTRA_FLAGS -funroll-loops)
endif()

# ---------------------------------------------------------------------------
# Shader compilation (GLSL 460 -> SPIR-V 1.6 / Vulkan 1.3)
# ---------------------------------------------------------------------------
file(GLOB STRIX_SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp")
set(STRIX_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${STRIX_SPV_DIR}")

set(STRIX_NOCOOP_SHADERS
    moe_fused_down_combine
    moe_fused_gate_up_swiglu
)

set(STRIX_SPV_OUTPUTS "")
if(STRIX_GLSLC)
    message(STATUS "Glacier.Strix: compiling shaders with ${STRIX_GLSLC}")
    foreach(SHADER_SRC ${STRIX_SHADER_SOURCES})
        get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
        set(SPV_OUT "${STRIX_SPV_DIR}/${SHADER_NAME}.spv")
        add_custom_command(
            OUTPUT "${SPV_OUT}"
            COMMAND "${STRIX_GLSLC}" --target-env=vulkan1.3 -O "${SHADER_SRC}" -o "${SPV_OUT}"
            DEPENDS "${SHADER_SRC}"
            COMMENT "Compiling GLSL shader ${SHADER_NAME}.comp -> ${SHADER_NAME}.spv"
            VERBATIM
        )
        list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
    endforeach()
    foreach(NOCOOP_NAME ${STRIX_NOCOOP_SHADERS})
        set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${NOCOOP_NAME}.comp")
        if(EXISTS "${SHADER_SRC}")
            set(SPV_OUT "${STRIX_SPV_DIR}/${NOCOOP_NAME}_nocoop.spv")
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND "${STRIX_GLSLC}" --target-env=vulkan1.3 -O -DSTRIX_NO_COOPMAT=1 "${SHADER_SRC}" -o "${SPV_OUT}"
                DEPENDS "${SHADER_SRC}"
                COMMENT "Compiling non-coopmat GLSL shader ${NOCOOP_NAME}.comp -> ${NOCOOP_NAME}_nocoop.spv"
                VERBATIM
            )
            list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
        endif()
    endforeach()
elseif(STRIX_PRECOMPILED_SHADER_DIR AND EXISTS "${STRIX_PRECOMPILED_SHADER_DIR}")
    message(STATUS "Glacier.Strix: glslc not found; copying precompiled shaders from ${STRIX_PRECOMPILED_SHADER_DIR}")
    foreach(SHADER_SRC ${STRIX_SHADER_SOURCES})
        get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
        set(SPV_SRC "${STRIX_PRECOMPILED_SHADER_DIR}/${SHADER_NAME}.spv")
        set(SPV_OUT "${STRIX_SPV_DIR}/${SHADER_NAME}.spv")
        if(NOT EXISTS "${SPV_SRC}")
            message(FATAL_ERROR "Missing precompiled shader ${SPV_SRC} for ${SHADER_NAME}.comp")
        endif()
        add_custom_command(
            OUTPUT "${SPV_OUT}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SPV_SRC}" "${SPV_OUT}"
            DEPENDS "${SPV_SRC}"
            COMMENT "Copying precompiled shader ${SHADER_NAME}.spv"
            VERBATIM
        )
        list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
    endforeach()
    foreach(NOCOOP_NAME ${STRIX_NOCOOP_SHADERS})
        set(SPV_SRC "${STRIX_PRECOMPILED_SHADER_DIR}/${NOCOOP_NAME}_nocoop.spv")
        set(SPV_OUT "${STRIX_SPV_DIR}/${NOCOOP_NAME}_nocoop.spv")
        if(EXISTS "${SPV_SRC}")
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${SPV_SRC}" "${SPV_OUT}"
                DEPENDS "${SPV_SRC}"
                COMMENT "Copying precompiled shader ${NOCOOP_NAME}_nocoop.spv"
                VERBATIM
            )
            list(APPEND STRIX_SPV_OUTPUTS "${SPV_OUT}")
        endif()
    endforeach()
else()
    message(FATAL_ERROR "glslc not found! Install Vulkan SDK (glslc) or pass -DSTRIX_PRECOMPILED_SHADER_DIR=<dir>.")
endif()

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
if(WIN32)
    target_compile_definitions(strix_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
endif()
target_link_libraries(strix_core PUBLIC Vulkan::Vulkan Threads::Threads)

# ---------------------------------------------------------------------------
# AVX-512 / AVX2 SIMD kernels library (owned by cpu-avx512-bridge)
# ---------------------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/avx512_kernels.cpp")
    add_library(strix_avx512 STATIC src/avx512_kernels.cpp)
    target_include_directories(strix_avx512 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix_avx512 PRIVATE ${STRIX_CXX_FLAGS} ${STRIX_SIMD_EXTRA_FLAGS})
    target_link_libraries(strix_avx512 PUBLIC strix_core)
    if(WIN32)
        target_link_libraries(strix_avx512 PUBLIC Synchronization)
    endif()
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

    # Shared library C ABI (libglacier_strix.so / glacier_strix.dll) for Glacier.Inference P/Invoke
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_c_api.cpp")
        add_library(glacier_strix SHARED src/strix_c_api.cpp)
        target_include_directories(glacier_strix PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
        target_compile_options(glacier_strix PRIVATE ${STRIX_CXX_FLAGS})
        target_compile_definitions(glacier_strix PRIVATE STRIX_BUILD_SHARED)
        target_link_libraries(glacier_strix PRIVATE strix_engine)
        set_target_properties(glacier_strix PROPERTIES
            OUTPUT_NAME "glacier_strix"
            CXX_VISIBILITY_PRESET default
        )
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_c_api.cpp")
            enable_testing()
            add_executable(test_c_api tests/test_c_api.cpp)
            target_include_directories(test_c_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_options(test_c_api PRIVATE ${STRIX_CXX_FLAGS})
            if(WIN32)
                target_compile_definitions(test_c_api PRIVATE STRIX_USE_SHARED)
                add_custom_command(TARGET test_c_api POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:glacier_strix> $<TARGET_FILE_DIR:test_c_api>)
            endif()
            target_link_libraries(test_c_api PRIVATE glacier_strix)
            add_test(NAME test_c_api COMMAND test_c_api)
        endif()
    endif()

    # Standalone benchmark & parity verification CLI
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_main.cpp")
        add_executable(strix-bench src/strix_main.cpp)
        target_compile_options(strix-bench PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-bench PRIVATE strix_engine)
    endif()

    # OpenAI-compatible HTTP + StrixLink-PQ v1 server for eval_bench + multi-agent --team/--swarm router
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_server.cpp")
        add_executable(strix-serve
            src/strix_server.cpp
            src/team_router.cpp
            src/strix_link.cpp
            src/neuralese.cpp
        )
        target_compile_options(strix-serve PRIVATE ${STRIX_CXX_FLAGS})
        target_link_libraries(strix-serve PRIVATE strix_engine Threads::Threads)
        if(WIN32)
            target_link_libraries(strix-serve PRIVATE ws2_32 bcrypt)
        endif()
    endif()
endif()

# Standalone StrixLink-PQ v1 sidecar reverse proxy (zero Vulkan/engine deps)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link_proxy_main.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    add_executable(strix-link-proxy src/strix_link_proxy_main.cpp src/strix_link.cpp)
    target_include_directories(strix-link-proxy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(strix-link-proxy PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(strix-link-proxy PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(strix-link-proxy PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(strix-link-proxy PRIVATE Threads::Threads)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_strix_link.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/strix_link.cpp")
    enable_testing()
    add_executable(test_strix_link tests/test_strix_link.cpp src/strix_link.cpp)
    target_include_directories(test_strix_link PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_strix_link PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_strix_link PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_strix_link PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_strix_link PRIVATE Threads::Threads)
    add_test(NAME test_strix_link COMMAND test_strix_link)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_neuralese.cpp" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/neuralese.cpp")
    enable_testing()
    add_executable(test_neuralese tests/test_neuralese.cpp src/neuralese.cpp)
    target_include_directories(test_neuralese PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_neuralese PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_neuralese PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
    endif()
    target_link_libraries(test_neuralese PRIVATE Threads::Threads)
    add_test(NAME test_neuralese COMMAND test_neuralese)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_team_router.cpp")
    enable_testing()
    add_executable(test_team_router
        tests/test_team_router.cpp
        src/team_router.cpp
        src/strix_link.cpp
        src/neuralese.cpp
    )
    target_include_directories(test_team_router PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(test_team_router PRIVATE ${STRIX_CXX_FLAGS})
    if(WIN32)
        target_compile_definitions(test_team_router PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _WIN32_WINNT=0x0A00)
        target_link_libraries(test_team_router PRIVATE ws2_32 bcrypt)
    endif()
    target_link_libraries(test_team_router PRIVATE Threads::Threads)
    add_test(NAME test_team_router COMMAND test_team_router)
endif()

if(STRIX_HAS_AVX512 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hybrid_router.cpp")
    enable_testing()
    add_executable(strix-hybrid-router-tests tests/test_hybrid_router.cpp)
    target_compile_options(strix-hybrid-router-tests PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(strix-hybrid-router-tests PRIVATE strix_core)
    add_test(NAME strix_hybrid_router_tests COMMAND strix-hybrid-router-tests)
endif()

if(STRIX_HAS_AVX512 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_simd_parity.cpp")
    enable_testing()
    add_executable(test_simd_parity tests/test_simd_parity.cpp)
    target_compile_options(test_simd_parity PRIVATE ${STRIX_CXX_FLAGS})
    target_link_libraries(test_simd_parity PRIVATE strix_avx512)
    add_test(NAME test_simd_parity COMMAND test_simd_parity)
endif()
