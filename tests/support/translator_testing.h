// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Helpers of the translator tests: a translator configuration built WITHOUT a GPU (hand-made Vulkan feature/limit structs run through the
// same ShaderTranslatorAdapter::FillProfile the layer uses), and a Translate() wrapper that runs TranslateStage and validates the SPIR-V
// (structural validator always, spirv-val when installed; see spirv_check.h).

#pragma once

#include <catch2/interfaces/catch_interfaces_capture.hpp>

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#include "program/shader_translator_adapter.h"
#include "program/translator.h"
#include "spirv_check.h"
#include "synthetic_shader.h"
#include "test_framework.h"

namespace nvn_test {

/// The configuration of a desktop-class Vulkan 1.3 device (64-bit integers and floats, 8/16-bit storage, demote, subgroup size 32, sane
/// descriptor limits), no vendor workarounds. Every member of Shader::Profile / HostTranslateInfo is then assigned by FillProfile.
inline NvnVk::Shaders::TranslatorConfig ReferenceTranslatorConfig(bool transform_feedback = false) {
    VkPhysicalDeviceFeatures f{};
    f.shaderInt64 = VK_TRUE;
    f.shaderInt16 = VK_TRUE;
    f.shaderFloat64 = VK_TRUE;
    f.multiViewport = VK_TRUE;
    f.shaderStorageImageReadWithoutFormat = VK_TRUE;
    VkPhysicalDeviceLimits l{};
    l.maxClipDistances = 8;
    l.minStorageBufferOffsetAlignment = 16;
    l.maxPerStageDescriptorSampledImages = 1u << 20;
    l.maxPerStageResources = 0xFFFFFFFFu;
    l.maxDescriptorSetSamplers = 1u << 20;
    l.maxDescriptorSetUniformBuffers = 1u << 20;
    l.maxDescriptorSetUniformBuffersDynamic = 15;
    l.maxDescriptorSetStorageBuffers = 1u << 20;
    l.maxDescriptorSetStorageBuffersDynamic = 16;
    l.maxDescriptorSetSampledImages = 1u << 20;
    l.maxDescriptorSetStorageImages = 1u << 20;
    l.maxDescriptorSetInputAttachments = 1u << 20;
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    p11.subgroupSize = 32;
    p11.subgroupSupportedStages = VK_SHADER_STAGE_ALL;
    p11.subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT |
                                      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.shaderInt8 = VK_TRUE;
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.shaderDemoteToHelperInvocation = VK_TRUE;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wgl{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    const NvnVk::Shaders::ShaderTranslatorAdapter::DeviceFacts facts{f, l, p11, p12, f11, f12, f13, wgl, false};
    NvnVk::Shaders::TranslatorConfig config;
    NvnVk::Shaders::ShaderTranslatorAdapter::FillProfile(facts, config.profile, config.host_info);
    config.transform_feedback = transform_feedback;
    return config;
}

/// SPIR-V execution model of a stage slot.
inline std::uint32_t ExecutionModelOf(NvnVk::Shaders::StageSlot stage) {
    using NvnVk::Shaders::StageSlot;
    switch (stage) {
    case StageSlot::Vertex: return spirv::ExecutionModel::Vertex;
    case StageSlot::TessControl: return spirv::ExecutionModel::TessellationControl;
    case StageSlot::TessEval: return spirv::ExecutionModel::TessellationEvaluation;
    case StageSlot::Geometry: return spirv::ExecutionModel::Geometry;
    case StageSlot::Fragment: return spirv::ExecutionModel::Fragment;
    case StageSlot::Compute: return spirv::ExecutionModel::GLCompute;
    }
    return ~0u;
}

struct Translation {
    std::shared_ptr<NvnVk::Shaders::ShaderBlob> blob;
    std::unique_ptr<NvnVk::Shaders::TranslatedStage> stage; ///< null when the translation failed
    std::string error;                                      ///< blob or translator error
    spirv::Report report;                                   ///< structural report of stage->spirv (empty when it failed)

    [[nodiscard]] bool Ok() const { return stage != nullptr; }
};

/// NVNVK_TEST_SPIRV_OUT=<dir>: every module that goes through ValidateSpirv is also written to <dir>/<test name>-<n>.spv (for spirv-dis /
/// spirv-val by hand; nothing is written by default).
inline void MaybeWriteSpirv(const std::vector<std::uint32_t>& words) {
    const char* dir = std::getenv("NVNVK_TEST_SPIRV_OUT");
    if (dir == nullptr || *dir == '\0') {
        return;
    }
    static unsigned counter = 0;
    std::string name = Catch::getResultCapture().getCurrentTestName();
    for (char& c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c))) {
            c = '_';
        }
    }
    std::ofstream f(std::string(dir) + "/" + name + "-" + std::to_string(counter++) + ".spv", std::ios::binary);
    f.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * sizeof(std::uint32_t)));
}

/// Validates translated SPIR-V: structural validator (always) and spirv-val --target-env vulkan1.3 (when a binary exists; otherwise an
/// INFO line is recorded). Failures are CHECKed.
inline spirv::Report ValidateSpirv(const std::vector<std::uint32_t>& words, NvnVk::Shaders::StageSlot stage) {
    MaybeWriteSpirv(words);
    spirv::Report report = spirv::Check(words, ExecutionModelOf(stage));
    INFO("structural validator: " << report.error);
    CHECK(report.Ok());
    const spirv::SpirvValResult val = spirv::RunSpirvVal(words);
    if (val.ran) {
        INFO("spirv-val: " << val.output);
        CHECK(val.ok);
    } else {
        INFO("spirv-val not found (set NVNVK_SPIRV_VAL or put it on PATH): only the structural validator ran");
    }
    return report;
}

/// The descriptor model of program_abi.h as seen in the SPIR-V: one set per stage (compute: set 0, like the layer's descriptor set
/// array), uniform buffers at bindings [0, kNumUbo), storage buffers at kSsboBase.. (compute uniform buffers read through c[0]: at
/// kGlobalUboBase..), sampled images at kTexBase.. (textures on image handles: kImgTexBase..), storage images at kImgBase.. (CHECKs; the
/// recompiler numbers bindings densely, PatchSpirvDescriptors must have moved every one).
inline void CheckUniversalLayout(const spirv::Report& report, NvnVk::Shaders::StageSlot stage) {
    namespace S = NvnVk::Shaders;
    const std::uint32_t set = stage == S::StageSlot::Compute ? 0u : static_cast<std::uint32_t>(stage);
    const auto in = [](std::uint32_t binding, std::uint32_t base, std::uint32_t count) { return binding >= base && binding < base + count; };
    for (const spirv::Descriptor& d : report.descriptors) {
        INFO("descriptor variable %" << d.variable << " set " << d.set << " binding " << d.binding);
        CHECK_EQ(d.set, set);
        switch (d.storage_class) {
        case spirv::StorageClass::Uniform:
            CHECK(in(d.binding, S::kUboBase, S::kNumUbo));
            break;
        case spirv::StorageClass::StorageBuffer:
            CHECK((in(d.binding, S::kSsboBase, S::kNumSsbo) ||
                   (stage == S::StageSlot::Compute && in(d.binding, S::kGlobalUboBase, S::kNumGlobalUbo))));
            break;
        case spirv::StorageClass::UniformConstant:
            if (d.image && d.image->sampled == 2) {
                CHECK(in(d.binding, S::kImgBase, S::kNumImg));
            } else {
                CHECK((in(d.binding, S::kTexBase, S::kNumTex) || in(d.binding, S::kImgTexBase, S::kNumImgTex)));
            }
            break;
        default:
            CHECK(false);
        }
    }
}

/// MakeBlob + TranslateStage + SPIR-V validation of a successful translation. Never throws; blob/translator problems are in `error`.
inline Translation Translate(const ShaderBytes& bytes, const NvnVk::Shaders::AnswerTable& answers = {},
                             const NvnVk::Shaders::TranslatorConfig& config = ReferenceTranslatorConfig()) {
    Translation t;
    t.blob = bytes.Blob(&t.error);
    if (!t.blob) {
        return t;
    }
    t.stage = NvnVk::Shaders::TranslateStage(config, *t.blob, answers, &t.error);
    if (t.stage) {
        t.report = ValidateSpirv(t.stage->spirv, t.blob->stage);
        CheckUniversalLayout(t.report, t.blob->stage);
    }
    return t;
}

} // namespace nvn_test
