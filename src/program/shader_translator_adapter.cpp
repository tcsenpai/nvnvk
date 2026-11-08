// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/shader_translator_adapter.h"

#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

#include "shader_recompiler/stage.h"

namespace NvnVk::Shaders {

namespace {

/// Number of members of an aggregate (every member of the three structs below is brace-initialisable from anything).
struct AnyMember {
    template <class T>
    constexpr operator T() const noexcept;
};
template <class T, class... Members>
constexpr std::size_t CountMembers() {
    if constexpr (requires { T{Members{}..., AnyMember{}}; }) {
        return CountMembers<T, Members..., AnyMember>();
    } else {
        return sizeof...(Members);
    }
}

// ---- recompiler size canaries ---------------------------------------------------------------------------------------
// Update FillProfile / FillRuntimeInfo for EVERY new member (decide what the value means for NVN; a new `support_*` flag is
// usually the Vulkan feature behind it), then update the constants. The numbers below belong to the recompiler snapshot noted in
// docs/shader-translation.md (Eden fecc1b4 + the shader_recompiler of this tree).
constexpr std::size_t kProfileSize = 104, kProfileMembers = 72;
constexpr std::size_t kHostTranslateInfoSize = 56, kHostTranslateInfoMembers = 19;
#if defined(_LIBCPP_VERSION)
constexpr std::size_t kRuntimeInfoSize = 5304, kRuntimeInfoMembers = 18; // libc++ (Android NDK): smaller std containers
#else
constexpr std::size_t kRuntimeInfoSize = 5328, kRuntimeInfoMembers = 18;
#endif

static_assert(sizeof(Shader::Profile) == kProfileSize && CountMembers<Shader::Profile>() == kProfileMembers,
              "Shader::Profile changed (size or member count): review ShaderTranslatorAdapter::FillProfile for the new member, then "
              "update the canary constants in shader_translator_adapter.cpp");
static_assert(sizeof(Shader::HostTranslateInfo) == kHostTranslateInfoSize &&
                  CountMembers<Shader::HostTranslateInfo>() == kHostTranslateInfoMembers,
              "Shader::HostTranslateInfo changed (size or member count): review ShaderTranslatorAdapter::FillProfile, then update the "
              "canary constants in shader_translator_adapter.cpp");
static_assert(sizeof(Shader::RuntimeInfo) == kRuntimeInfoSize && CountMembers<Shader::RuntimeInfo>() == kRuntimeInfoMembers,
              "Shader::RuntimeInfo changed (size or member count): review ShaderTranslatorAdapter::FillRuntimeInfo and "
              "ApplyXfb in translator.cpp, then update the canary constants in shader_translator_adapter.cpp");

} // namespace

void ShaderTranslatorAdapter::FillProfile(const DeviceFacts& facts, Shader::Profile& p, Shader::HostTranslateInfo& h) {
    const VkPhysicalDeviceFeatures& f = facts.f;
    const VkPhysicalDeviceLimits& l = facts.l;
    const VkPhysicalDeviceVulkan11Properties& p11 = facts.p11;
    const VkPhysicalDeviceVulkan12Properties& p12 = facts.p12;
    const VkPhysicalDeviceVulkan11Features& f11 = facts.f11;
    const VkPhysicalDeviceVulkan12Features& f12 = facts.f12;
    const VkPhysicalDeviceVulkan13Features& f13 = facts.f13;
    const VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR& wgl = facts.wgl;
    const auto stage_bit = [&](VkShaderStageFlags flag, Shader::Stage s) {
        return (p11.subgroupSupportedStages & flag) ? 1u << static_cast<u32>(s) : 0u;
    };
    const u32 subgroup_stages =
        stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexA) |
        stage_bit(VK_SHADER_STAGE_VERTEX_BIT, Shader::Stage::VertexB) |
        stage_bit(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, Shader::Stage::TessellationControl) |
        stage_bit(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, Shader::Stage::TessellationEval) |
        stage_bit(VK_SHADER_STAGE_GEOMETRY_BIT, Shader::Stage::Geometry) |
        stage_bit(VK_SHADER_STAGE_FRAGMENT_BIT, Shader::Stage::Fragment) |
        stage_bit(VK_SHADER_STAGE_COMPUTE_BIT, Shader::Stage::Compute);

    const bool nvidia = p12.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;
    const bool amd_like = p12.driverID == VK_DRIVER_ID_AMD_PROPRIETARY || p12.driverID == VK_DRIVER_ID_AMD_OPEN_SOURCE ||
                          p12.driverID == VK_DRIVER_ID_MESA_RADV;
    std::memset(static_cast<void*>(&p), 0, sizeof(p)); // padding stays zero: the struct bytes enter the cache key
    p.supported_spirv = 0x00010600; // Vulkan 1.3 device (Context requires it)
    p.unified_descriptor_binding = true;
    p.support_descriptor_aliasing = true;
    p.support_int8 = f12.shaderInt8;
    p.support_uniform_and_storage_buffer_8bit = f12.uniformAndStorageBuffer8BitAccess;
    p.support_storage_buffer_8bit = f12.storageBuffer8BitAccess;
    p.support_int16 = f.shaderInt16;
    p.support_uniform_and_storage_buffer_16bit = true; // 16-bit access is core in Vulkan 1.1 (VkPhysicalDeviceVulkan11Features)
    p.support_storage_buffer_16bit = f11.storageBuffer16BitAccess;
    p.support_int64 = f.shaderInt64;
    p.support_vertex_instance_id = false;
    p.support_float_controls = true; // core 1.2
    p.support_separate_denorm_behavior = p12.denormBehaviorIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
    p.support_separate_rounding_mode = p12.roundingModeIndependence == VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL;
    p.support_fp16_denorm_preserve = p12.shaderDenormPreserveFloat16;
    p.support_fp32_denorm_preserve = p12.shaderDenormPreserveFloat32;
    p.support_fp16_denorm_flush = p12.shaderDenormFlushToZeroFloat16;
    p.support_fp32_denorm_flush = p12.shaderDenormFlushToZeroFloat32;
    p.support_fp16_signed_zero_nan_preserve = p12.shaderSignedZeroInfNanPreserveFloat16;
    p.support_fp32_signed_zero_nan_preserve = p12.shaderSignedZeroInfNanPreserveFloat32;
    p.support_fp64_signed_zero_nan_preserve = p12.shaderSignedZeroInfNanPreserveFloat64;
    p.support_explicit_workgroup_layout = facts.workgroup_memory_explicit_layout;
    p.support_workgroup_layout_8bit_access =
        facts.workgroup_memory_explicit_layout && wgl.workgroupMemoryExplicitLayout8BitAccess;
    p.support_workgroup_layout_16bit_access =
        facts.workgroup_memory_explicit_layout && wgl.workgroupMemoryExplicitLayout16BitAccess;
    p.support_shader_quad_control = false; // VK_KHR_shader_quad_control is not enabled on the layer's device
    p.support_quad_shuffles = (p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_QUAD_BIT) != 0;
    p.support_vote = (p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) != 0;
    p.supported_subgroup_stages = subgroup_stages;
    p.support_viewport_index_layer_non_geometry = f12.shaderOutputViewportIndex && f12.shaderOutputLayer;
    p.support_viewport_mask = false;
    p.support_typeless_image_loads = f.shaderStorageImageReadWithoutFormat;
    p.support_demote_to_helper_invocation = f13.shaderDemoteToHelperInvocation;
    p.support_int64_atomics = f12.shaderBufferInt64Atomics;
    p.support_shared_int64_atomics = f12.shaderSharedInt64Atomics;
    p.support_derivative_control = true;
    p.support_geometry_shader_passthrough = false;
    p.support_native_ndc = false;
    p.support_scaled_attributes = true; // vertex input dynamic state with scaled formats: NVIDIA supports them natively
    p.support_multi_viewport = f.multiViewport;
    p.support_geometry_streams = false; // no transform feedback in the game
    p.support_sampled_image_array_nonuniform_indexing = f12.shaderSampledImageArrayNonUniformIndexing;
    p.support_storage_image_array_nonuniform_indexing = f12.shaderStorageImageArrayNonUniformIndexing;
    p.support_uniform_texel_buffer_array_nonuniform_indexing = f12.shaderUniformTexelBufferArrayNonUniformIndexing;
    p.support_storage_texel_buffer_array_nonuniform_indexing = f12.shaderStorageTexelBufferArrayNonUniformIndexing;
    p.warp_size_potentially_larger_than_guest = p11.subgroupSize > 32;
    p.lower_left_origin_mode = false;
    p.need_declared_frag_colors = false;
    p.need_gather_subpixel_offset = amd_like;
    p.has_broken_spirv_clamp = false;
    p.has_broken_spirv_position_input = false;
    p.has_broken_unsigned_image_offsets = false;
    p.has_broken_signed_operations = false;
    p.has_broken_fp16_float_controls = nvidia; // VK_DRIVER_ID_NVIDIA_PROPRIETARY (as the Maxwell path)
    p.has_broken_fp32_denorm_flush = false;    // Qualcomm only
    p.ignore_nan_fp_comparisons = false;
    p.has_broken_spirv_subgroup_mask_vector_extract_dynamic = false;
    p.has_broken_robust = false;
    p.min_ssbo_alignment = l.minStorageBufferOffsetAlignment;
    p.max_user_clip_distances = l.maxClipDistances < 8 ? l.maxClipDistances : 8;
    // OpenGL / GLASM-only members: the SPIR-V backend never reads them (listed so that every member of the struct is accounted for)
    p.support_gl_nv_gpu_shader_5 = false;
    p.support_gl_amd_gpu_shader_half_float = false;
    p.support_gl_texture_shadow_lod = false;
    p.support_gl_warp_intrinsics = false;
    p.support_gl_variable_aoffi = false;
    p.support_gl_sparse_textures = false;
    p.support_gl_derivative_control = false;
    p.need_fastmath_off = false;
    p.has_gl_component_indexing_bug = false;
    p.has_gl_precise_bug = false;
    p.has_gl_cbuf_ftou_bug = false;
    p.has_gl_bool_ref_bug = false;
    p.gl_max_compute_smem_size = 0;

    std::memset(static_cast<void*>(&h), 0, sizeof(h));
    h.min_ssbo_alignment = l.minStorageBufferOffsetAlignment;
    h.max_per_stage_descriptor_sampled_images = l.maxPerStageDescriptorSampledImages;
    h.max_per_stage_resources = l.maxPerStageResources;
    h.max_descriptor_set_samplers = l.maxDescriptorSetSamplers;
    h.max_descriptor_set_uniform_buffers = l.maxDescriptorSetUniformBuffers;
    h.max_descriptor_set_uniform_buffers_dynamic = l.maxDescriptorSetUniformBuffersDynamic;
    h.max_descriptor_set_storage_buffers = l.maxDescriptorSetStorageBuffers;
    h.max_descriptor_set_storage_buffers_dynamic = l.maxDescriptorSetStorageBuffersDynamic;
    h.max_descriptor_set_sampled_images = l.maxDescriptorSetSampledImages;
    h.max_descriptor_set_storage_images = l.maxDescriptorSetStorageImages;
    h.max_descriptor_set_input_attachements = l.maxDescriptorSetInputAttachments;
    h.support_float64 = f.shaderFloat64;
    h.support_float16 = f12.shaderFloat16;
    h.support_int64 = f.shaderInt64;
    h.needs_demote_reorder = p12.driverID == VK_DRIVER_ID_AMD_PROPRIETARY || p12.driverID == VK_DRIVER_ID_AMD_OPEN_SOURCE;
    h.support_snorm_render_buffer = true;
    h.support_viewport_index_layer = p.support_viewport_index_layer_non_geometry;
    h.support_geometry_shader_passthrough = false;
    h.support_conditional_barrier = true;
    h.ApplyDescriptorLimitPolicy();
}

void ShaderTranslatorAdapter::FillRuntimeInfo(Shader::RuntimeInfo& runtime, const std::array<u32, 32>& generic_input_types, u8 alpha_func,
                                               float alpha_ref) {
    runtime.convert_depth_mode = false; // NVN depth mode NEAR_IS_ZERO == Vulkan [0, 1]
    runtime.y_negate = false;           // origin handling is a viewport flip in the draw path
    runtime.previous_stage_stores.mask.set();
    for (u32 i = 0; i < 32; ++i) {
        runtime.generic_input_types[i] = static_cast<Shader::AttributeType>(generic_input_types[i]);
    }
    // NVN AlphaFunc NEVER (1) .. GEQUAL (7) are Shader::CompareFunction Never (0) .. GreaterThanEqual (6) in the same order; no test
    // leaves the optional empty (the recompiler then emits nothing, byte-identical SPIR-V to a shader without alpha test support)
    if (alpha_func >= 1 && alpha_func <= 7) {
        runtime.alpha_test_func = static_cast<Shader::CompareFunction>(alpha_func - 1);
        runtime.alpha_test_reference = alpha_ref;
    }
}

} // namespace NvnVk::Shaders
