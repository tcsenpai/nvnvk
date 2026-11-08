// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/shader_host.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include "program/shader_translator_adapter.h"

namespace NvnVk::Shaders {

bool MakeShaderHostInfo(const Context& ctx, ShaderHostInfo& out) {
    // Shader-object backend: shader objects + descriptor buffers + vertex input and EDS3 dynamic state (everything is set per draw).
    // Pipeline backend (ctx.caps.program_pipelines, docs/nvn-layer.md "Pipeline backend"): descriptor buffers; dynamic state the device
    // lacks is folded into the pipeline key (pipeline_cache.h).
    if (!ctx.caps.descriptor_buffer) {
        NVNVK_LOG_ERROR("program backend: the device lacks VK_EXT_descriptor_buffer (needed by both the shader-object and the pipeline "
                        "backend)");
        return false;
    }
    if (!ctx.caps.program_pipelines &&
        (!ctx.caps.shader_object || !ctx.caps.vertex_input_dynamic_state || !ctx.caps.extended_dynamic_state3)) {
        NVNVK_LOG_ERROR("program backend: the device lacks VK_EXT_shader_object (%d) / VK_EXT_vertex_input_dynamic_state (%d) / "
                        "VK_EXT_extended_dynamic_state3 (%d) and NVNVK_PIPELINE_BACKEND=0 forbids the pipeline backend",
                        ctx.caps.shader_object, ctx.caps.vertex_input_dynamic_state, ctx.caps.extended_dynamic_state3);
        return false;
    }
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceShaderObjectPropertiesEXT so{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &p11;
    p11.pNext = &p12;
    p12.pNext = &db;
    if (ctx.caps.shader_object) {
        // (a structure of an extension the device does not have must not be chained)
        p12.pNext = &so;
        so.pNext = &db;
    }
    vkGetPhysicalDeviceProperties2(ctx.physical_device, &props);

    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wgl{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    if (ctx.caps.workgroup_memory_explicit_layout) {
        f13.pNext = &wgl;
    }
    vkGetPhysicalDeviceFeatures2(ctx.physical_device, &feats);
    const VkPhysicalDeviceFeatures& f = feats.features;
    const VkPhysicalDeviceLimits& l = props.properties.limits;

    Shader::Profile& p = out.translator.profile;
    Shader::HostTranslateInfo& h = out.translator.host_info;
    const ShaderTranslatorAdapter::DeviceFacts facts{f, l, p11, p12, f11, f12, f13, wgl, ctx.caps.workgroup_memory_explicit_layout};
    ShaderTranslatorAdapter::FillProfile(facts, p, h);

    out.driver_id = p12.driverID;
    std::memcpy(out.shader_binary_uuid.data(), so.shaderBinaryUUID, VK_UUID_SIZE);
    out.shader_binary_version = so.shaderBinaryVersion;
    out.max_bound_descriptor_sets = l.maxBoundDescriptorSets;
    out.descriptor_buffer_offset_alignment = db.descriptorBufferOffsetAlignment;
    out.combined_image_sampler_descriptor_size = static_cast<u32>(db.combinedImageSamplerDescriptorSize);
    out.uniform_buffer_descriptor_size = static_cast<u32>(db.uniformBufferDescriptorSize);
    out.storage_buffer_descriptor_size = static_cast<u32>(db.storageBufferDescriptorSize);
    out.storage_image_descriptor_size = static_cast<u32>(db.storageImageDescriptorSize);
    out.max_uniform_buffer_range = l.maxUniformBufferRange;
    out.max_storage_buffer_range = l.maxStorageBufferRange;
    out.translator.transform_feedback = ctx.caps.transform_feedback;

    // cache key: translator ABI + profile bytes + host info + driver binary identity
    std::vector<u8> blob;
    auto append = [&](const void* data, std::size_t n) {
        const u8* b = static_cast<const u8*>(data);
        blob.insert(blob.end(), b, b + n);
    };
    const u32 abi = kTranslatorAbiVersion;
    append(&abi, sizeof(abi));
    // Profile / HostTranslateInfo are aggregates of scalars and bools; both were memset to zero before the members were
    // assigned, so their padding bytes are deterministic.
    append(&p, sizeof(p));
    append(&h, sizeof(h));
    append(out.shader_binary_uuid.data(), out.shader_binary_uuid.size());
    append(&out.shader_binary_version, sizeof(out.shader_binary_version));
    append(&out.translator.transform_feedback, sizeof(out.translator.transform_feedback));
    const u32 driver = static_cast<u32>(out.driver_id);
    append(&driver, sizeof(driver));
    if (ctx.caps.program_pipelines) {
        // the pipeline backend stores SPIR-V, not driver binaries: its records live in a directory of their own
        const char marker[] = "spirv-pipelines";
        append(marker, sizeof(marker));
    }
    out.cache_key = HashBytes(blob.data(), blob.size(), 0x7a6f6e65);
    out.pipelines = ctx.caps.program_pipelines;

    char line[256];
    std::snprintf(line, sizeof(line), "%s driver %u (shaderBinaryVersion %u) %s, cache key %s", ctx.caps.device_name.c_str(),
                  static_cast<unsigned>(out.driver_id), out.shader_binary_version,
                  out.pipelines ? (ctx.caps.graphics_pipeline_library ? "pipeline backend (GPL)" : "pipeline backend (monolithic)")
                                : "shader objects",
                  out.cache_key.Hex().c_str());
    out.summary = line;
    return true;
}

} // namespace NvnVk::Shaders
