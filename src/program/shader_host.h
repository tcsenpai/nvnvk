// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Host description for the translator and the shader binary cache, derived from the NvnVk Vulkan device.

#pragma once

#include <array>
#include <string>

#include "nvn_vk_context.h"
#include "program/program_abi.h"
#include "program/translator.h"

namespace NvnVk::Shaders {

struct ShaderHostInfo {
    TranslatorConfig translator;
    VkDriverId driver_id{};
    std::array<u8, VK_UUID_SIZE> shader_binary_uuid{};
    u32 shader_binary_version{};
    u32 max_bound_descriptor_sets{};
    u64 descriptor_buffer_offset_alignment{};
    u32 combined_image_sampler_descriptor_size{};
    u32 uniform_buffer_descriptor_size{};
    u32 storage_buffer_descriptor_size{};
    u32 storage_image_descriptor_size{};
    u32 max_uniform_buffer_range{};
    u32 max_storage_buffer_range{};
    /// The pipeline backend is active (Context caps program_pipelines): stages are VkShaderModules, the disk cache stores SPIR-V.
    bool pipelines{};
    /// Hash of everything that changes shader binaries: translator ABI, profile, driver binary UUID/version (+ a marker for the
    /// pipeline backend, whose records are SPIR-V).
    Hash128 cache_key;
    std::string summary; ///< human readable one-liner for the log
};

/// Builds the Profile exactly like renderer_vulkan/vk_pipeline_cache.cpp does for the Maxwell path (NVIDIA proprietary driver
/// workarounds included), but from NvnVk's device. Requires `ctx.caps.descriptor_buffer`, and for the shader-object backend
/// shader objects + vertex input + EDS3 dynamic state; returns false (after logging) otherwise.
[[nodiscard]] bool MakeShaderHostInfo(const Context& ctx, ShaderHostInfo& out);

} // namespace NvnVk::Shaders
