// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The translator's output validated by an independent consumer: the Vulkan driver. Synthetic Maxwell programs (tests/support/
// sass_assembler.h, synthetic_programs.h) are translated with the profile of the REAL device (the layer's ShaderHostInfo), and the SPIR-V
// goes through
//   * vkCreateShadersEXT with the layer's universal descriptor set layouts (the path the layer itself uses for every stage),
//   * for the compute shader additionally vkCreateShaderModule + vkCreateComputePipelines with the layer's universal pipeline layout
//     (descriptor-buffer pipeline), so that a mismatch between the SPIR-V's descriptor bindings and the layout is a driver error.
// Skipped cleanly without a usable device (the GPU_TEST wrapper). Run with NVNVK_VALIDATION=1 to add the validation layer.

#include <vector>

#include "program/program_device.h"
#include "synthetic_programs.h"
#include "translator_testing.h"

namespace S = NvnVk::Shaders;
using namespace NvnVk;

namespace {

struct ShaderObject {
    S::ProgramDevice& device;
    VkShaderEXT handle{};
    ~ShaderObject() {
        if (handle != VK_NULL_HANDLE) {
            device.DestroyShader(handle);
        }
    }
};

/// Translates `bytes` with the device's own translator configuration; the SPIR-V is validated like in the CPU tests.
nvn_test::Translation TranslateForDevice(S::ProgramDevice& device, const nvn_test::ShaderBytes& bytes) {
    nvn_test::Translation t = nvn_test::Translate(bytes, {}, device.host.translator);
    INFO(t.error);
    REQUIRE(t.Ok());
    return t;
}

std::vector<u8> AsBytes(const std::vector<u32>& words) {
    std::vector<u8> out(words.size() * sizeof(u32));
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}

} // namespace

GPU_TEST(TranslatedSpirvIsAcceptedByTheDriver) {
    auto device = S::ProgramDevice::Create(ctx);
    if (!device) {
        SKIP("the program backend cannot run on this device (ProgramDevice::Create failed, reason in the layer log)");
    }

    // --- compute: arithmetic + uniform buffer + storage buffer store
    {
        const nvn_test::Translation t = TranslateForDevice(*device, nvn_test::programs::ComputeArithmeticStore());
        const std::vector<u8> code = AsBytes(t.stage->spirv);
        ShaderObject object{*device};
        object.handle = device->CreateShader(S::StageSlot::Compute, false, code, nullptr);
        CHECK(object.handle != VK_NULL_HANDLE);

        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = code.size();
        mci.pCode = t.stage->spirv.data();
        VkShaderModule module{};
        REQUIRE(vkCreateShaderModule(ctx.device, &mci, nullptr, &module) == VK_SUCCESS);
        VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT; // the universal layout is a descriptor-buffer layout
        pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pci.stage.module = module;
        pci.stage.pName = "main";
        pci.layout = device->pipeline_layout;
        VkPipeline pipeline{};
        const VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);
        INFO("vkCreateComputePipelines: " << VkResultName(r));
        CHECK(r == VK_SUCCESS);
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx.device, pipeline, nullptr);
        }
        vkDestroyShaderModule(ctx.device, module, nullptr);
    }

    // --- fragment: texture sample from a c[2] slot + uniform buffer arithmetic; vertex: attributes
    {
        const nvn_test::Translation t = TranslateForDevice(*device, nvn_test::programs::FragmentTexturedColor(4));
        ShaderObject object{*device};
        object.handle = device->CreateShader(S::StageSlot::Fragment, false, AsBytes(t.stage->spirv), nullptr);
        CHECK(object.handle != VK_NULL_HANDLE);
    }
    {
        const nvn_test::Translation t = TranslateForDevice(*device, nvn_test::programs::VertexAttributes());
        ShaderObject object{*device};
        object.handle = device->CreateShader(S::StageSlot::Vertex, false, AsBytes(t.stage->spirv), nullptr);
        CHECK(object.handle != VK_NULL_HANDLE);
    }
}
