// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The ONE place where nvnvk fills the shader recompiler's configuration structures (Shader::Profile, Shader::HostTranslateInfo,
// Shader::RuntimeInfo) from what it knows about the Vulkan device and the NVN program. The recompiler is not ours: it is the
// shader_recompiler of yuzu/Eden, provided by the embedding program (NVNVK_SHADER_RECOMPILER_PROVIDER=host) or vendored, and it
// changes with every sync. A field that is added upstream and silently stays zero would change the emitted SPIR-V without any
// compile error, so shader_translator_adapter.cpp static_asserts sizeof and the number of fields of the three structs: a recompiler
// update that changes either fails the build HERE, with the instruction to review the new field (docs/shader-translation.md).
//
// Nothing else in nvnvk may assign to a member of these structs (translator.cpp and shader_host.cpp call the functions below).

#pragma once

#include <array>

#include "nvn_vk_vulkan.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

namespace NvnVk::Shaders {

class ShaderTranslatorAdapter {
public:
    /// What the Vulkan device offers (queried by MakeShaderHostInfo): features, limits, subgroup / float-control properties.
    struct DeviceFacts {
        const VkPhysicalDeviceFeatures& f;
        const VkPhysicalDeviceLimits& l;
        const VkPhysicalDeviceVulkan11Properties& p11;
        const VkPhysicalDeviceVulkan12Properties& p12;
        const VkPhysicalDeviceVulkan11Features& f11;
        const VkPhysicalDeviceVulkan12Features& f12;
        const VkPhysicalDeviceVulkan13Features& f13;
        const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR& wgl;
        bool workgroup_memory_explicit_layout; ///< VK_KHR_workgroup_memory_explicit_layout enabled on the device
    };

    /// Profile and host translate info for the device, like renderer_vulkan/vk_pipeline_cache.cpp builds them for the Maxwell path
    /// (NVIDIA proprietary driver workarounds included). Both are zeroed first (padding stays zero: the struct bytes enter the shader
    /// cache key) and EVERY member is assigned below.
    static void FillProfile(const DeviceFacts& facts, Shader::Profile& profile, Shader::HostTranslateInfo& host);

    /// Runtime info of a non-compute stage: NVN depth mode NEAR_IS_ZERO == Vulkan [0, 1] (no conversion), origin handling is a viewport
    /// flip in the draw path (no Y negate), every previous-stage output is stored, `generic_input_types[i]` = AttributeType of the generic
    /// input attribute i (vertex stage: from the vertex attribute state; other stages: the default answer). `alpha_func` is the alpha
    /// test answer of program_spec.h (0 = no test, else the NVN AlphaFunc 1..7) with its `alpha_ref`: fragment stages only.
    static void FillRuntimeInfo(Shader::RuntimeInfo& runtime, const std::array<u32, 32>& generic_input_types, u8 alpha_func,
                                float alpha_ref);
};

} // namespace NvnVk::Shaders
