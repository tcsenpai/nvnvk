# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# NVNVK_SHADER_RECOMPILER_PROVIDER=vendored: build the shader recompiler from third_party/eden-shader-recompiler/, a byte-exact snapshot
# of Eden's src/shader_recompiler (SPIR-V subset; commit recorded in SYNC.md) written by tools/maintainer/sync-recompiler.sh.
# Defines the target `nvnvk_shader_recompiler` (static library) and sets NVNVK_RECOMPILER_TARGET to it.
#
# This provider defines Shader::* once, inside the nvnvk build. It must NOT be combined with a program that builds Eden's own
# shader_recompiler (nvn-native uses provider `host`): two copies would violate the one-definition rule.

if (TARGET common OR TARGET shader_recompiler)
    message(FATAL_ERROR
        "nvnvk: NVNVK_SHADER_RECOMPILER_PROVIDER=vendored cannot be used inside a program that has its own `common` or "
        "`shader_recompiler` target (Eden / nvn-native): the compat headers would shadow its common/*.h and two copies of Shader:: would "
        "violate the one-definition rule. Use -DNVNVK_SHADER_RECOMPILER_PROVIDER=host.")
endif()

set(NVNVK_VENDORED_DIR ${CMAKE_CURRENT_LIST_DIR}/../third_party/eden-shader-recompiler)
if (NOT EXISTS ${NVNVK_VENDORED_DIR}/shader_recompiler/frontend/maxwell/translate_program.cpp)
    message(FATAL_ERROR
        "nvnvk: the vendored shader recompiler is missing (${NVNVK_VENDORED_DIR}/shader_recompiler). Restore it with "
        "tools/maintainer/sync-recompiler.sh <eden checkout> <commit>, or build with -DNVNVK_SHADER_RECOMPILER_PROVIDER=host.")
endif()

if (POLICY CMP0167)
    cmake_policy(SET CMP0167 NEW)            # Boost via its own CMake config files (Boost >= 1.70)
endif()
find_package(Boost 1.81 REQUIRED)            # headers only: container, intrusive, unordered
nvnvk_fetch_sirit()                          # SPIR-V builder of the SPIR-V back end (eden-emulator/sirit)

file(GLOB_RECURSE NVNVK_RECOMPILER_SOURCES CONFIGURE_DEPENDS ${NVNVK_VENDORED_DIR}/shader_recompiler/*.cpp)
add_library(nvnvk_shader_recompiler STATIC ${NVNVK_RECOMPILER_SOURCES})
add_library(nvnvk::shader_recompiler ALIAS nvnvk_shader_recompiler)
# Include roots, in this order: our stand-ins for the emulator's common/ headers that the recompiler does not need verbatim
# (src/compat/shim/common: common_types.h logging.h assert.h settings.h), then the snapshot (shader_recompiler/ and the verbatim
# common/ headers it includes). nvnvk's own translator units include the recompiler headers and therefore see the same roots.
target_include_directories(nvnvk_shader_recompiler PUBLIC ${NVNVK_SRC_DIR}/compat/shim ${NVNVK_VENDORED_DIR})
target_compile_features(nvnvk_shader_recompiler PUBLIC cxx_std_20)
target_link_libraries(nvnvk_shader_recompiler PUBLIC fmt::fmt sirit::sirit Boost::headers)
if (NOT MSVC)
    # third-party code, built as upstream builds it minus the warnings (upstream compiles with -Wconversion -Werror on its own compilers)
    target_compile_options(nvnvk_shader_recompiler PRIVATE -w
        $<$<CXX_COMPILER_ID:Clang>:-fbracket-depth=1024> $<$<CXX_COMPILER_ID:AppleClang>:-fbracket-depth=1024>)
endif()
set(NVNVK_RECOMPILER_TARGET nvnvk_shader_recompiler)
