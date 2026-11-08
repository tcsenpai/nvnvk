# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# Tests of nvnvk. Added by nvnvk's own CMakeLists.txt (NVNVK_BUILD_TESTS, standalone) or by the host (nvn-native: src/tests/CMakeLists.txt, YUZU_TESTS); they only depend on the library sources, Catch2, fmt, nvnvk_diag and the shader recompiler target
# (NVNVK_RECOMPILER_TARGET).
#
#   nvn_tests      pure/synthetic tests: no Vulkan device, no game data, no network, deterministic. ctest label "cpu". Includes the
#                  translator tests (synthetic Maxwell programs from tests/support/sass_assembler.h through the shader recompiler).
#   nvn_gpu_tests  tests that need a Vulkan 1.3 device (and the layer's required features). Tagged [gpu], ctest label "gpu".
#                  Without a usable device every test is SKIPPED with the reason (process exit 77 = ctest "Skipped"), never failed.
#                  NVNVK_TEST_DEVICE=<device name substring|index> selects the device, NVNVK_VALIDATION=1 enables the validation layer.
#   bench_*        optional micro-benchmarks, only with -DNVNVK_BUILD_BENCHMARKS=ON (not run by ctest).
#
# Every test case is registered separately with ctest (catch_discover_tests): one process per case, so the mprotect-based
# write-tracker tests cannot interfere with each other. Labels are regular expressions for ctest -L: the CPU tests carry "nvn-cpu", the
# GPU ones "nvn-gpu", so `ctest -L nvn` runs everything, `ctest -L cpu` the quick set, `ctest -L gpu` the device tests.
#
# The source-tree paths compiled in (NVN_TEST_DATA_DIR = tests/data, NVN_VK_SRC_DIR = src) can be overridden at run time with the
# environment variables of the same names, for binaries run on another machine (cross builds pushed to a device, docs/building.md).

set(NVNVK_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(NVNVK_SRC_DIR ${NVNVK_ROOT}/src)
set(NVN_TESTS_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ---- libraries under test ------------------------------------------------------------------------------------------------
# Lean part (no shader recompiler): Vulkan context, formats, texture module (block-linear, ASTC, TIC/TSC, write tracker),
# program ABI parsing. Used by both executables.
include(${NVNVK_SRC_DIR}/texture/texture_sources.cmake)
set(NVN_TEST_LEAN_SOURCES
    ${NVNVK_SRC_DIR}/nvn_vk_async_writer.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_dispatch.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_builder_codec.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_context.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_log.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_formats.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_vma.cpp
    ${NVNVK_SRC_DIR}/texture_layout.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_nvrm.cpp
    ${NVNVK_SRC_DIR}/program/program_abi.cpp
    ${NVNVK_SRC_DIR}/program/used_list.cpp
    ${NVNVK_TEXTURE_SOURCES})

add_library(nvn_vk_testlib STATIC ${NVN_TEST_LEAN_SOURCES})
target_include_directories(nvn_vk_testlib PUBLIC ${NVNVK_ROOT}/include ${NVNVK_SRC_DIR})
target_link_libraries(nvn_vk_testlib PUBLIC nvnvk_diag Vulkan::Headers GPUOpen::VulkanMemoryAllocator Threads::Threads ${CMAKE_DL_LIBS})
# The library and its tests call Vulkan only through nvn_vk_dispatch.h (no loader linked): VK_NO_PROTOTYPES for every test source.
target_compile_definitions(nvn_vk_testlib PUBLIC VK_NO_PROTOTYPES)
set_source_files_properties(${NVN_TEST_LEAN_SOURCES} PROPERTIES COMPILE_OPTIONS "-Wno-conversion;-Wno-shadow")

# Full backend (API layer, executor, program backend + shader recompiler): only the GPU/executor tests need it.
include(${NVNVK_SRC_DIR}/nvnvk_sources.cmake)
set(NVN_TEST_BACKEND_SOURCES ${NVNVK_SOURCES})
list(REMOVE_ITEM NVN_TEST_BACKEND_SOURCES ${NVN_TEST_LEAN_SOURCES})
add_library(nvn_vk_backend_testlib STATIC ${NVN_TEST_BACKEND_SOURCES})
target_link_libraries(nvn_vk_backend_testlib PUBLIC nvn_vk_testlib ${NVNVK_RECOMPILER_TARGET} fmt::fmt)
set_source_files_properties(${NVN_TEST_BACKEND_SOURCES} PROPERTIES COMPILE_OPTIONS "-Wno-conversion;-Wno-shadow")

# Translator under test for the CPU executable: SASS -> SPIR-V needs the shader recompiler, but none of the Vulkan runtime. The same three
# sources are part of nvn_vk_backend_testlib (nvn_gpu_tests); the two libraries are never linked into one executable.
set(NVN_TEST_TRANSLATOR_SOURCES
    ${NVNVK_SRC_DIR}/program/shader_translator_adapter.cpp
    ${NVNVK_SRC_DIR}/program/translator.cpp
    ${NVNVK_SRC_DIR}/program/nvn_environment.cpp)
add_library(nvn_vk_translator_testlib STATIC ${NVN_TEST_TRANSLATOR_SOURCES})
target_link_libraries(nvn_vk_translator_testlib PUBLIC nvn_vk_testlib ${NVNVK_RECOMPILER_TARGET} fmt::fmt)
set_source_files_properties(${NVN_TEST_TRANSLATOR_SOURCES} PROPERTIES COMPILE_OPTIONS "-Wno-conversion;-Wno-shadow")

# ---- helpers -------------------------------------------------------------------------------------------------------------
function(nvn_test_target_setup target kind)
    target_include_directories(${target} PRIVATE ${NVN_TESTS_DIR}/support ${NVN_TESTS_DIR}/units ${NVN_TESTS_DIR}/gpu)
    target_compile_definitions(${target} PRIVATE
        NVN_TESTS_${kind}
        NVN_TEST_DATA_DIR="${NVN_TESTS_DIR}/data"
        NVN_VK_SRC_DIR="${NVNVK_SRC_DIR}")
    if (NOT MSVC)
        target_compile_options(${target} PRIVATE
            -Wno-conversion -Wno-shadow -Wno-unused-function -Wno-unused-variable -Wno-unused-parameter
            -Wno-missing-declarations -Wno-missing-field-initializers)
    endif()
endfunction()

# Catch2's CMake integration (catch_discover_tests); a CPM-added Catch2 keeps it in <source>/extras.
if (NOT COMMAND catch_discover_tests)
    include(Catch OPTIONAL)
endif()
if (NOT COMMAND catch_discover_tests AND Catch2_SOURCE_DIR AND EXISTS ${Catch2_SOURCE_DIR}/extras/Catch.cmake)
    include(${Catch2_SOURCE_DIR}/extras/Catch.cmake)
endif()

# ---- nvn_tests: no GPU -------------------------------------------------------------------------------------------------
set(NVN_CPU_ONLY_TESTS
    units/test_async_writer.cpp
    units/test_barrier_logic.cpp
    units/test_pacing.cpp
    units/test_guest_wait.cpp
    units/test_block_linear.cpp
    units/test_dirty_plan.cpp
    units/test_guest_write_registry.cpp
    units/test_tic_tsc.cpp
    units/test_write_tracker_many.cpp
    units/test_layout_reference.cpp
    units/test_program_abi.cpp
    units/test_builder_codec.cpp
    units/test_nvrm_surface.cpp)
# translator tests: synthetic SASS (support/sass_assembler.h) + the optional developer-only dump test
list(APPEND NVN_CPU_ONLY_TESTS
    units/test_translator_sass.cpp
    units/test_translator_dumps.cpp)
# files holding both TEST and GPU_TEST cases: compiled once per executable (see support/test_framework.h)
set(NVN_MIXED_TESTS
    units/test_astc.cpp
    units/test_depth_convert.cpp
    units/test_sampler_map.cpp
    units/test_tex_format.cpp
    units/test_write_tracker.cpp)
set(NVN_GPU_ONLY_TESTS
    gpu/test_block_linear_gpu.cpp
    gpu/test_texture_content.cpp
    gpu/test_real_textures.cpp
    gpu/test_backing_nvn.cpp
    gpu/test_program_backend.cpp
    gpu/test_executor.cpp
    gpu/test_glue.cpp)
# translator output validated by the driver: SPIR-V of synthetic programs -> VkShaderEXT / VkShaderModule + compute pipeline
list(APPEND NVN_GPU_ONLY_TESTS gpu/test_translator_gpu.cpp)
# harness of the executor tests
list(APPEND NVN_GPU_ONLY_TESTS gpu/harness/env.cpp)

add_executable(nvn_tests ${NVN_CPU_ONLY_TESTS} ${NVN_MIXED_TESTS} support/quiet_log.cpp)
target_link_libraries(nvn_tests PRIVATE nvn_vk_translator_testlib nvn_vk_testlib Catch2::Catch2WithMain)
nvn_test_target_setup(nvn_tests CPU)

add_executable(nvn_gpu_tests ${NVN_MIXED_TESTS} ${NVN_GPU_ONLY_TESTS}
    support/gpu_device.cpp gpu/gpu_main.cpp)
target_link_libraries(nvn_gpu_tests PRIVATE nvn_vk_backend_testlib Catch2::Catch2)
nvn_test_target_setup(nvn_gpu_tests GPU)

if (COMMAND catch_discover_tests)
    catch_discover_tests(nvn_tests TEST_PREFIX "nvn::" DISCOVERY_MODE PRE_TEST
        PROPERTIES LABELS "nvn-cpu" TIMEOUT 300)
    catch_discover_tests(nvn_gpu_tests TEST_PREFIX "nvn_gpu::" DISCOVERY_MODE PRE_TEST
        PROPERTIES LABELS "nvn-gpu" TIMEOUT 600 SKIP_RETURN_CODE 77)
else()
    message(STATUS "nvn tests: catch_discover_tests unavailable, registering one ctest entry per executable")
    add_test(NAME nvn_tests COMMAND nvn_tests)
    set_tests_properties(nvn_tests PROPERTIES LABELS "nvn-cpu" TIMEOUT 600)
    add_test(NAME nvn_gpu_tests COMMAND nvn_gpu_tests)
    set_tests_properties(nvn_gpu_tests PROPERTIES LABELS "nvn-gpu" TIMEOUT 1200 SKIP_RETURN_CODE 77)
endif()

# ---- optional benchmarks (-DNVNVK_BUILD_BENCHMARKS=ON), not registered with ctest ---------------------------------------------------
if (NVNVK_BUILD_BENCHMARKS)
    foreach (bench bench_block_linear bench_astc bench_write_tracker bench_call_boundary)
        add_executable(${bench} bench/${bench}.cpp)
        # Context -> watchdog -> the whole runtime, and the runtime needs the lean library back: repeat it (static library order)
        target_link_libraries(${bench} PRIVATE nvn_vk_backend_testlib nvn_vk_testlib nvn_vk_backend_testlib)
        target_include_directories(${bench} PRIVATE ${NVN_TESTS_DIR}/support ${NVN_TESTS_DIR}/units)
        target_compile_definitions(${bench} PRIVATE NVN_TESTS_CPU NVN_TEST_DATA_DIR="${NVN_TESTS_DIR}/data")
        if (NOT MSVC)
            target_compile_options(${bench} PRIVATE -Wno-conversion -Wno-shadow -Wno-unused-function -Wno-unused-variable
                -Wno-unused-parameter -Wno-missing-declarations)
        endif()
    endforeach()
endif()
