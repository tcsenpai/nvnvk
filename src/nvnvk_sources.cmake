# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Source list of the nvnvk library (everything under src/ except the std-only diagnostics in src/diag and the environment accessor
# nvn_vk_env.cpp, which form the separate target `nvnvk_diag`, and the optional VulkanMemoryAllocator implementation unit). NVNVK_SRC_DIR
# must point at this directory.
# Defines NVNVK_SOURCES and, for the test libraries, NVNVK_TEXTURE_SOURCES.
#
# Include directories: <nvnvk>/src (private) and <nvnvk>/include (public); the Vulkan headers and VulkanMemoryAllocator
# (`vk_mem_alloc.h`) must be visible. The VMA implementation unit nvn_vk_vma.cpp (NVNVK_VMA_SOURCE) is compiled only when the embedding
# program does not contain the implementation itself (it must exist exactly once per process).
set(NVNVK_SOURCES
    ${NVNVK_SRC_DIR}/nvnvk.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_async_writer.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_dispatch.cpp
    ${NVNVK_SRC_DIR}/window_surface.cpp
    ${NVNVK_SRC_DIR}/catalog/nvn_dispatch.cpp
    ${NVNVK_SRC_DIR}/catalog/nvn_timeline.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_builder_codec.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_builder_state.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_canary.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_command_buffer.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_context.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_draw.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_executor.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_formats.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_frame_dump.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_log.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_pace_test.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_problems.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_memory_pool.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_nvrm.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_runtime.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_sampler_prof.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_sync.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_telemetry.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_usage.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_texture.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_watchdog.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_window.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_xfb.cpp
    ${NVNVK_SRC_DIR}/texture_layout.cpp
    ${NVNVK_SRC_DIR}/nvn_vk_api_unimplemented.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_commands.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_device.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_memory.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_program.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_state.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_stubs.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_texture.cpp
    ${NVNVK_SRC_DIR}/api/nvn_vk_api_window.cpp
    ${NVNVK_SRC_DIR}/program/program_abi.cpp
    ${NVNVK_SRC_DIR}/program/nvn_environment.cpp
    ${NVNVK_SRC_DIR}/program/shader_translator_adapter.cpp
    ${NVNVK_SRC_DIR}/program/translator.cpp
    ${NVNVK_SRC_DIR}/program/shader_host.cpp
    ${NVNVK_SRC_DIR}/program/program_device.cpp
    ${NVNVK_SRC_DIR}/program/shader_cache.cpp
    ${NVNVK_SRC_DIR}/program/used_list.cpp
    ${NVNVK_SRC_DIR}/program/shader_manager.cpp
    ${NVNVK_SRC_DIR}/program/descriptors.cpp
    ${NVNVK_SRC_DIR}/program/pool_resources.cpp
    ${NVNVK_SRC_DIR}/program/program_backend.cpp
    ${NVNVK_SRC_DIR}/program/pipeline_cache.cpp
)
set(NVNVK_VMA_SOURCE ${NVNVK_SRC_DIR}/nvn_vk_vma.cpp)

# Texture content module (block-linear de-swizzle, formats, ASTC, TIC/TSC, write tracking, NvnTextureBacking glue).
include(${NVNVK_SRC_DIR}/texture/texture_sources.cmake)
list(APPEND NVNVK_SOURCES ${NVNVK_TEXTURE_SOURCES} ${NVNVK_SRC_DIR}/texture/backing/texture_backing_nvn.cpp)
