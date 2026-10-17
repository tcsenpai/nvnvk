// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The translator's output validated by an independent consumer: the Vulkan driver. Synthetic Maxwell programs (tests/support/
// sass_assembler.h, synthetic_programs.h) are translated with the profile of the REAL device (the layer's ShaderHostInfo), and the SPIR-V
// goes through
//   * vkCreateShadersEXT with the layer's universal descriptor set layouts (the path the layer itself uses for every stage),
//   * for the compute shaders additionally vkCreateShaderModule + vkCreateComputePipelines with the layer's universal pipeline layout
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
nvn_test::Translation TranslateForDevice(S::ProgramDevice& device, const nvn_test::ShaderBytes& bytes, const S::AnswerTable& answers = {}) {
    nvn_test::Translation t = nvn_test::Translate(bytes, answers, device.host.translator);
    INFO(t.error);
    REQUIRE(t.Ok());
    return t;
}

std::vector<u8> AsBytes(const std::vector<u32>& words) {
    std::vector<u8> out(words.size() * sizeof(u32));
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}

/// A compute translation as a shader object and as a compute pipeline with the universal (descriptor-buffer) pipeline layout.
void CheckComputeAccepted(Context& ctx, S::ProgramDevice& device, const nvn_test::Translation& t) {
    const std::vector<u8> code = AsBytes(t.stage->spirv);
    ShaderObject object{device};
    object.handle = device.CreateShader(S::StageSlot::Compute, false, code, nullptr);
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
    pci.layout = device.pipeline_layout;
    VkPipeline pipeline{};
    const VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &pipeline);
    INFO("vkCreateComputePipelines: " << VkResultName(r));
    CHECK(r == VK_SUCCESS);
    if (pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(ctx.device, pipeline, nullptr);
    }
    vkDestroyShaderModule(ctx.device, module, nullptr);
}

} // namespace

GPU_TEST(TranslatedSpirvIsAcceptedByTheDriver) {
    auto device = S::ProgramDevice::Create(ctx);
    if (!device) {
        SKIP("the program backend cannot run on this device (ProgramDevice::Create failed, reason in the layer log)");
    }

    // --- compute: arithmetic + uniform buffer + storage buffer store
    CheckComputeAccepted(ctx, *device, TranslateForDevice(*device, nvn_test::programs::ComputeArithmeticStore()));
    // --- compute: NVN uniform buffer 6 read through the c[0] uniform buffer table (storage buffer binding kGlobalUboBase + 6)
    CheckComputeAccepted(ctx, *device, TranslateForDevice(*device, nvn_test::programs::ComputeUniformThroughC0(6)));
    // --- compute: imageSize() = TXQ on an image handle (combined image sampler binding kImgTexBase + 3)
    CheckComputeAccepted(ctx, *device, TranslateForDevice(*device, nvn_test::programs::ComputeImageSizeQuery(3)));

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
    // --- fragment with the alpha test specialisation (GREATER 0.5: compare + discard)
    {
        S::SpecInputs in;
        in.alpha_func = 5; // Nvn::AlphaFunc::GREATER
        in.alpha_ref = 0.5f;
        S::AnswerTable answers;
        for (u8 slot = 0; slot < S::kAlphaQueryCount; ++slot) {
            const S::QueryId id{S::QueryKind::AlphaTest, slot};
            answers.queries.push_back(id);
            answers.answers.push_back(S::AnswerFor(in, S::StageSlot::Fragment, id, 0));
        }
        const nvn_test::Translation t = TranslateForDevice(*device, nvn_test::programs::FragmentConstantColor(), answers);
        CHECK_EQ(t.report.Count(nvn_test::spirv::Op::Kill), 1u);
        ShaderObject object{*device};
        object.handle = device->CreateShader(S::StageSlot::Fragment, false, AsBytes(t.stage->spirv), nullptr);
        CHECK(object.handle != VK_NULL_HANDLE);
    }
}
