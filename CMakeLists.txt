# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later

# nvnvk: the NVN graphics API implemented on Vulkan (static library, C++20, Linux). See README.md and docs/.
#
#   standalone:   cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build -L cpu     (docs/building.md)
#                 fetches the pinned third-party sources (cmake/NvnvkDeps.cmake; offline: NVNVK_DEPS_DIR) and builds the vendored
#                 shader recompiler (third_party/eden-shader-recompiler).
#   as a subdir:  add_subdirectory(nvnvk)  with -DNVNVK_SHADER_RECOMPILER_PROVIDER=host (za-nvn does: Eden's own shader_recompiler)
#
# Variables / options:
#   NVNVK_SHADER_RECOMPILER_PROVIDER  vendored | host (default: vendored standalone, host as a subdirectory). `vendored`: the snapshot in
#                                     third_party/eden-shader-recompiler is compiled into the nvnvk build (target nvnvk_shader_recompiler).
#                                     `host`: the parent project provides the target named by NVNVK_RECOMPILER_TARGET (default
#                                     `shader_recompiler`), built from Eden's src/shader_recompiler: the recompiler exists once per program.
#   NVNVK_FETCH_DEPS                  fetch Vulkan-Headers, fmt, VMA (and sirit, Catch2) pinned by version and SHA-512 (default ON standalone,
#                                     OFF as a subdirectory: the parent's targets / system packages are used).
#   NVNVK_DEPS_DIR                    directory of pre-downloaded sources <name>/<version> for offline builds (also read from the environment).
#   NVNVK_VMA_IMPLEMENTATION          compile the VulkanMemoryAllocator implementation into the library (default ON standalone, set OFF
#                                     when the program already contains it: it must exist exactly once per process).
#   NVNVK_BUILD_TESTS                 Catch2 tests (default ON standalone; the parent may add tests/ itself, see docs/hosting.md).
#                                     Labels: nvn-cpu / nvn-gpu (ctest -L cpu / gpu / nvn).
#   NVNVK_BUILD_BENCHMARKS            optional micro benchmarks (tests/bench).
# Targets: nvnvk (library), nvnvk_diag (std-only crit_trace / hitch_log, usable without the rest), aliases nvnvk::nvnvk, nvnvk::diag;
#          nvnvk_shader_recompiler (vendored provider), nvnvk_recompiler_canary (EXCLUDE_FROM_ALL: the Profile/RuntimeInfo layout asserts).

cmake_minimum_required(VERSION 3.22)
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(nvnvk VERSION 0.1.0 LANGUAGES C CXX)
    set(NVNVK_IS_TOP_LEVEL ON)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    enable_testing()
    if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (default Release)" FORCE)
    endif()
else()
    set(NVNVK_IS_TOP_LEVEL OFF)
endif()

if (NVNVK_IS_TOP_LEVEL)
    set(NVNVK_DEFAULT_PROVIDER vendored)
else()
    set(NVNVK_DEFAULT_PROVIDER host)
endif()
set(NVNVK_SHADER_RECOMPILER_PROVIDER "${NVNVK_DEFAULT_PROVIDER}" CACHE STRING "Where the shader recompiler comes from: vendored | host")
set_property(CACHE NVNVK_SHADER_RECOMPILER_PROVIDER PROPERTY STRINGS vendored host)
set(NVNVK_RECOMPILER_TARGET "shader_recompiler" CACHE STRING "Name of the host's shader recompiler target (provider host)")
option(NVNVK_FETCH_DEPS "Fetch the pinned third-party sources (cmake/NvnvkDeps.cmake)" ${NVNVK_IS_TOP_LEVEL})
option(NVNVK_VMA_IMPLEMENTATION "Compile the VulkanMemoryAllocator implementation into nvnvk" ${NVNVK_IS_TOP_LEVEL})
option(NVNVK_BUILD_TESTS "Build the nvnvk tests (Catch2)" ${NVNVK_IS_TOP_LEVEL})
option(NVNVK_BUILD_BENCHMARKS "Build the nvnvk micro benchmarks" OFF)

set(NVNVK_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(NVNVK_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(Threads REQUIRED)

# ---- nvnvk_diag: std-only diagnostics (critical-path trace, hitch detector); compiled in, disabled at run time -----------------
add_library(nvnvk_diag STATIC src/diag/crit_trace.cpp src/diag/hitch_log.cpp)
add_library(nvnvk::diag ALIAS nvnvk_diag)
target_include_directories(nvnvk_diag PUBLIC ${NVNVK_INCLUDE_DIR})
target_compile_features(nvnvk_diag PUBLIC cxx_std_20)
target_link_libraries(nvnvk_diag PRIVATE Threads::Threads)

option(NVNVK_DIAG_ONLY "Only define the std-only nvnvk_diag target (hosts that need the diagnostics without Vulkan)" OFF)
if (NVNVK_DIAG_ONLY)
    return()
endif()

