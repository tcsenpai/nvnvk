# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Third-party sources of a STANDALONE nvnvk build, fetched with CMake's FetchContent and pinned by version AND SHA-512 of the source
# archive (the same pins Eden uses; every one is a tagged GitHub release archive, no git submodules, no network access at build time).
#
#   Vulkan-Headers   v1.4.345                   Vulkan::Headers
#   SPIRV-Headers    vulkan-sdk-1.4.341.0       SPIRV-Headers::SPIRV-Headers (find_package(SPIRV-Headers) is redirected to it for sirit)
#   sirit            v1.0.5 (eden-emulator fork) sirit::sirit  (SPIR-V module builder used by the recompiler's SPIR-V back end)
#   fmt              12.1.0                     fmt::fmt
#   VMA              v3.3.0                     GPUOpen::VulkanMemoryAllocator
#   Catch2           v3.13.0                    Catch2::Catch2WithMain   (only with NVNVK_BUILD_TESTS)
#
# Offline builds: point NVNVK_DEPS_DIR (CMake variable or environment variable) at a directory that holds the unpacked sources as
# <lowercase name>/<version>, e.g. $NVNVK_DEPS_DIR/sirit/v1.0.5/CMakeLists.txt, $NVNVK_DEPS_DIR/fmt/12.1.0/..., vulkanheaders/v1.4.345,
# spirv-headers/vulkan-sdk-1.4.341.0, vulkanmemoryallocator/v3.3.0, catch2/v3.13.0 (Eden's .cache/cpm has exactly this layout).
# Entries that exist there are used, the missing ones are downloaded. A dependency whose target already exists (a parent project that
# provides it) is not fetched. Boost (headers only, >= 1.81), the Vulkan loader and the X11/Wayland development headers are system
# packages (docs/building.md).

include(FetchContent)

if (NOT NVNVK_DEPS_DIR AND DEFINED ENV{NVNVK_DEPS_DIR})
    set(NVNVK_DEPS_DIR "$ENV{NVNVK_DEPS_DIR}")
endif()
set(NVNVK_DEPS_DIR "${NVNVK_DEPS_DIR}" CACHE PATH "Directory with pre-downloaded dependency sources (<name>/<version>); empty: download")

# nvnvk_declare(<name> <cache dir name> <version> <github repo> <sha512>)
function(nvnvk_declare name cache_name version repo sha512)
    set(local "${NVNVK_DEPS_DIR}/${cache_name}/${version}")
    if (NVNVK_DEPS_DIR AND EXISTS "${local}/CMakeLists.txt")
        message(STATUS "nvnvk: ${name} ${version} from ${local}")
        FetchContent_Declare(${name} SOURCE_DIR "${local}" ${ARGN})
    else()
        message(STATUS "nvnvk: ${name} ${version} will be downloaded from github.com/${repo}")
        FetchContent_Declare(${name}
            URL "https://github.com/${repo}/archive/${version}.tar.gz"
            URL_HASH SHA512=${sha512}
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            ${ARGN})
    endif()
endfunction()

# ---- Vulkan-Headers ---------------------------------------------------------------------------------------------------------
if (NOT TARGET Vulkan::Headers)
    nvnvk_declare(VulkanHeaders vulkanheaders v1.4.345 KhronosGroup/Vulkan-Headers
        d2846ea228415772645eea4b52a9efd33e6a563043dd3de059e798be6391a8f0ca089f455ae420ff22574939ed0f48ed7c6ff3d5a9987d5231dbf3b3f89b484b
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(VulkanHeaders)
endif()

# ---- fmt --------------------------------------------------------------------------------------------------------------------
if (NOT TARGET fmt::fmt)
    set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
    set(FMT_TEST OFF CACHE BOOL "" FORCE)
    set(FMT_DOC OFF CACHE BOOL "" FORCE)
    nvnvk_declare(fmt fmt 12.1.0 fmtlib/fmt
        f0da82c545b01692e9fd30fdfb613dbb8dd9716983dcd0ff19ac2a8d36f74beb5540ef38072fdecc1e34191b3682a8542ecbf3a61ef287dbba0a2679d4e023f2
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(fmt)
endif()

# ---- VulkanMemoryAllocator (header only; the implementation unit is src/nvn_vk_vma.cpp) ---------------------------------------------
if (NOT TARGET GPUOpen::VulkanMemoryAllocator)
    set(VMA_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    nvnvk_declare(VulkanMemoryAllocator vulkanmemoryallocator v3.3.0 GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator
        deb5902ef8db0e329fbd5f3f4385eb0e26bdd9f14f3a2334823fb3fe18f36bc5d235d620d6e5f6fe3551ec3ea7038638899db8778c09f6d5c278f5ff95c3344b
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(VulkanMemoryAllocator)
endif()

# ---- sirit (+ SPIRV-Headers) -------------------------------------------------------------------------------------------------
# Only needed by the vendored recompiler (provider `host`: the parent provides sirit through its shader_recompiler target).
function(nvnvk_fetch_sirit)
    if (TARGET sirit::sirit OR TARGET sirit)
        return()
    endif()
    set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
    set(SPIRV_HEADERS_SKIP_EXAMPLES ON CACHE BOOL "" FORCE)
    set(SPIRV_HEADERS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    nvnvk_declare(SPIRV-Headers spirv-headers vulkan-sdk-1.4.341.0 KhronosGroup/SPIRV-Headers
        d624371dd455c66a300344c89812598ffe11b5eedba555779f789e85c29dc67317741858c60e0744a1e6755cc0d2759b8659f0674f4cc31479c4cb6fc25ed23b
        EXCLUDE_FROM_ALL OVERRIDE_FIND_PACKAGE)
    set(SIRIT_USE_SYSTEM_SPIRV_HEADERS ON CACHE BOOL "" FORCE) # = find_package(SPIRV-Headers), redirected to the fetched copy
    set(SIRIT_TESTS OFF CACHE BOOL "" FORCE)
    set(SIRIT_INSTALL OFF CACHE BOOL "" FORCE)
    set(SIRIT_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(SIRIT_BUILD_STATIC ON CACHE BOOL "" FORCE)
    nvnvk_declare(sirit sirit v1.0.5 eden-emulator/sirit
        b7cd6885acae3fc8698288d19febba0dd45e4a02a2b6563d2eb995a988d0847046e8d16a5dea7e0bf832b4321bcec134cdbafc553f6ede039e4cf34525c5dce5
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(sirit)
endfunction()

# ---- Catch2 -----------------------------------------------------------------------------------------------------------------
function(nvnvk_fetch_catch2)
    if (TARGET Catch2::Catch2WithMain)
        return()
    endif()
    set(CATCH_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
    set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
    set(CATCH_DEVELOPMENT_BUILD OFF CACHE BOOL "" FORCE)
    nvnvk_declare(Catch2 catch2 v3.13.0 catchorg/Catch2
        7eea385d79d88a5690cde131fe7ccda97d5c54ea09d6f515000d7bf07c828809d61c1ac99912c1ee507cf933f61c1c47ecdcc45df7850ffa82714034b0fccf35
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(Catch2)
endfunction()
