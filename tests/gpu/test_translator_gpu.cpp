// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The translator's output validated by an independent consumer: the Vulkan driver. Synthetic Maxwell programs (tests/support/
// sass_assembler.h, synthetic_programs.h) are translated with the profile of the REAL device (the layer's ShaderHostInfo), and the SPIR-V
// goes through
//   * ProgramDevice::CreateStage with the layer's universal descriptor set layouts (the path the layer itself uses for every stage:
//     vkCreateShadersEXT, or vkCreateShaderModule with the pipeline backend, NVNVK_PIPELINE_BACKEND=1),
//   * for the compute shaders additionally vkCreateShaderModule + vkCreateComputePipelines with the layer's universal pipeline layout
//     (descriptor-buffer pipeline), so that a mismatch between the SPIR-V's descriptor bindings and the layout is a driver error.
// Also the pipeline backend's PipelineCache (program/pipeline_cache.h): graphics pipelines (libraries + link, or monolithic) and compute
// pipelines built from translated stages, the in-memory key cache, content ids of re-created stages, and the pipeline cache file written
// at shutdown and loaded again. The validation layer checks every create info (NVNVK_PIPELINE_GPL=0 / NVNVK_PIPELINE_DYNAMIC=stock|core
// select the variants).
// Skipped cleanly without a usable device (the GPU_TEST wrapper). Run with NVNVK_VALIDATION=1 to add the validation layer.

#include <unistd.h>

#include <filesystem>
#include <string>
#include <vector>

#include "program/program_device.h"
#include "program/shader_manager.h"
#include "synthetic_programs.h"
#include "translator_testing.h"

namespace S = NvnVk::Shaders;
using namespace NvnVk;

namespace {

struct Stage {
    S::ProgramDevice& device;
    S::StageCode code{};
    ~Stage() {
        if (code.Valid()) {
            device.DestroyStage(code);
        }
    }
    bool Create(S::StageSlot slot, const std::vector<u8>& spirv) { return device.CreateStage(slot, false, spirv, code, nullptr); }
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

/// A compute translation as a stage of the active backend and as a compute pipeline with the universal (descriptor-buffer) pipeline
/// layout.
void CheckComputeAccepted(Context& ctx, S::ProgramDevice& device, const nvn_test::Translation& t) {
    const std::vector<u8> code = AsBytes(t.stage->spirv);
    Stage stage{device};
    CHECK(stage.Create(S::StageSlot::Compute, code));
    CHECK(stage.code.Valid());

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
        Stage stage{*device};
        CHECK(stage.Create(S::StageSlot::Fragment, AsBytes(t.stage->spirv)));
    }
    {
        const nvn_test::Translation t = TranslateForDevice(*device, nvn_test::programs::VertexAttributes());
        Stage stage{*device};
        CHECK(stage.Create(S::StageSlot::Vertex, AsBytes(t.stage->spirv)));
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
        Stage stage{*device};
        CHECK(stage.Create(S::StageSlot::Fragment, AsBytes(t.stage->spirv)));
    }
}

namespace {

struct Module {
    Context& ctx;
    VkShaderModule module{};
    Module(Context& c, const nvn_test::Translation& t) : ctx{c} {
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = t.stage->spirv.size() * sizeof(u32);
        mci.pCode = t.stage->spirv.data();
        REQUIRE(vkCreateShaderModule(ctx.device, &mci, nullptr, &module) == VK_SUCCESS);
    }
    ~Module() { vkDestroyShaderModule(ctx.device, module, nullptr); }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
};

/// The key the draw path would build for a triangle list into `color` (+ D32 depth), the static state filled as SetupDrawState does.
S::GraphicsPipelineKey MakeKey(const S::PipelineCache& cache, const S::StageCode* vs, const S::StageCode* fs, VkFormat color) {
    S::GraphicsPipelineKey key;
    std::memset(static_cast<void*>(&key), 0, sizeof(key));
    key.stage[static_cast<u32>(S::StageSlot::Vertex)] = vs->id;
    key.stage[static_cast<u32>(S::StageSlot::Fragment)] = fs ? fs->id : 0;
    key.color_count = color == VK_FORMAT_UNDEFINED ? 0 : 1;
    key.color_format[0] = color;
    key.depth_format = VK_FORMAT_D32_SFLOAT;
    const S::PipelineDynamicCaps& d = cache.Dynamic();
    key.vertex_input = d.vertex_input ? 0 : 0x1234;
    key.st.topology_class = static_cast<u8>(S::TopologyClass::Triangle);
    if (!d.rasterization_samples) key.st.samples = VK_SAMPLE_COUNT_1_BIT;
    if (!d.sample_mask) key.st.sample_mask = ~0u;
    if (!d.depth_clip) key.st.depth_clip = 1;
    if (!d.color_write_mask && key.color_count) key.st.write_mask = 0xF;
    return key;
}

} // namespace

GPU_TEST(PipelineCacheBuildsAndPersistsPipelines) {
    auto device = S::ProgramDevice::Create(ctx);
    if (!device) {
        SKIP("the program backend cannot run on this device (ProgramDevice::Create failed, reason in the layer log)");
    }
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("nvnvk-pipeline-test-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    const nvn_test::Translation vt = TranslateForDevice(*device, nvn_test::programs::VertexAttributes());
    const nvn_test::Translation ft = TranslateForDevice(*device, nvn_test::programs::FragmentTexturedColor(4));
    const nvn_test::Translation ct = TranslateForDevice(*device, nvn_test::programs::ComputeArithmeticStore());
    const Module vm{ctx, vt}, fm{ctx, ft}, cm{ctx, ct};
    // ids far from the device's own counter (which starts at 1)
    const S::StageCode vs{VK_NULL_HANDLE, vm.module, 0x7e57'0000'0001ull, S::StageSlot::Vertex};
    const S::StageCode fsc{VK_NULL_HANDLE, fm.module, 0x7e57'0000'0002ull, S::StageSlot::Fragment};
    const S::StageCode cs{VK_NULL_HANDLE, cm.module, 0x7e57'0000'0003ull, S::StageSlot::Compute};
    // vertex input for the static case: generic attribute 0 = float4 at binding 0
    VkVertexInputBindingDescription2EXT binding{VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
    binding.stride = 16;
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    binding.divisor = 1;
    VkVertexInputAttributeDescription2EXT attribute{VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
    attribute.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    const S::VertexInputDesc vi{{&binding, 1}, {&attribute, 1}};

    for (int round = 0; round < 2; ++round) {
        INFO("round " << round);
        S::PipelineCache cache(*device, dir.string());
        if (round == 1) {
            CHECK(cache.Stats().loaded_bytes > 0); // written by the first round's destructor
        }
        std::array<const S::StageCode*, S::kGraphicsStageSlotCount> stages{};
        stages[static_cast<u32>(S::StageSlot::Vertex)] = &vs;
        stages[static_cast<u32>(S::StageSlot::Fragment)] = &fsc;
        const S::GraphicsPipelineKey key = MakeKey(cache, &vs, &fsc, VK_FORMAT_R8G8B8A8_UNORM);
        const VkPipeline p = cache.Graphics(key, stages, vi);
        CHECK(p != VK_NULL_HANDLE);
        CHECK(cache.Graphics(key, stages, vi) == p); // the key cache
        const VkPipeline p2 = cache.Graphics(MakeKey(cache, &vs, &fsc, VK_FORMAT_B8G8R8A8_UNORM), stages, vi);
        CHECK(p2 != VK_NULL_HANDLE);
        CHECK(p2 != p);
        // depth only: no fragment shader, no color attachment
        std::array<const S::StageCode*, S::kGraphicsStageSlotCount> depth_only{};
        depth_only[static_cast<u32>(S::StageSlot::Vertex)] = &vs;
        CHECK(cache.Graphics(MakeKey(cache, &vs, nullptr, VK_FORMAT_UNDEFINED), depth_only, vi) != VK_NULL_HANDLE);
        CHECK(cache.Compute(cs) != VK_NULL_HANDLE);
        S::PipelineCacheStats s = cache.Stats();
        CHECK_EQ(s.graphics, 3u);
        CHECK_EQ(s.compute, 1u);
        CHECK_EQ(s.failed, 0u);
        if (cache.Gpl()) {
            // vertex input + pre-rasterization shared by all three; fragment shader x2 (none / textured); output x3
            CHECK_EQ(s.libraries, 7u);
        }
        // a stage the game destroys and creates again has the same content id: its pipelines are found, nothing is built
        if (device->UsesPipelines()) {
            S::StageCode again{};
            REQUIRE(device->CreateStage(S::StageSlot::Fragment, false, AsBytes(ft.stage->spirv), again, nullptr));
            S::StageCode again2{};
            REQUIRE(device->CreateStage(S::StageSlot::Fragment, true, AsBytes(ft.stage->spirv), again2, nullptr));
            CHECK(again.id == again2.id);
            CHECK(again.id != 0);
            device->DestroyStage(again);
            device->DestroyStage(again2);
        }
        CHECK(cache.Graphics(key, stages, vi) == p);
        CHECK_EQ(cache.Stats().graphics, 3u);
        ctx.WaitIdle();
    }
    fs::remove_all(dir);
}

// A variant realised from the disk cache carries the stage interface of its record (bindings, specialisation queries, masks). Without it
// the draw path binds nothing for the stage and every texture / uniform buffer read of a stage loaded from the cache sees no data (both
// program backends; the language-selection screen rendered black or white once its stages came from the cache).
GPU_TEST(StageInterfaceSurvivesTheDiskCache) {
    auto device = S::ProgramDevice::Create(ctx);
    if (!device) {
        SKIP("the program backend cannot run on this device (ProgramDevice::Create failed, reason in the layer log)");
    }
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("nvnvk-stage-cache-test-" + std::to_string(::getpid()));
    fs::remove_all(dir);
    std::string error;
    const auto blob = nvn_test::programs::FragmentTexturedColor(4).Blob(&error);
    INFO(error);
    REQUIRE(blob != nullptr);
    S::ShaderManagerConfig config;
    config.cache_dir = dir.string();
    config.worker_threads = 1;
    config.background_threads = 0;
    config.eager = S::EagerPolicy::None;
    config.use_used_list = false;
    std::vector<u8> translated_iface;
    for (int round = 0; round < 2; ++round) {
        INFO("round " << round);
        auto manager = std::make_shared<S::ShaderManager>(*device, config);
        auto entry = manager->GetStage(blob);
        S::StageVariant* v = entry->DefaultVariant();
        manager->WaitFor(*entry, *v);
        REQUIRE(v->Ready());
        CHECK(v->code.Valid());
        CHECK_EQ(v->from_cache, round == 1);
        CHECK(!v->iface.textures.empty());
        std::vector<u8> iface;
        S::SerializeInterface(v->iface, iface);
        if (round == 0) {
            translated_iface = iface;
            CHECK(manager->Cache().Flush(std::chrono::seconds(10)));
        } else {
            CHECK(iface == translated_iface);
        }
        manager->Shutdown();
        entry.reset();
        manager.reset();
        ctx.WaitIdle();
    }
    fs::remove_all(dir);
}
