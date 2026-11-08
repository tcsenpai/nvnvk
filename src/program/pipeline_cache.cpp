// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The graphics-pipeline-library split (vertex input / pre-rasterization / fragment shader / fragment output libraries plus a fast link)
// and the periodic pipeline-cache writes follow what PokeZ-Android (runtime/nvn/vulkan/exec.c, device.c @ bf51a6d, MIT, Copyright (c)
// 2026 Peiikai) and EoWRecomp measured on Adreno; the code is nvnvk's own (its key, dynamic state model and descriptor buffers differ).

#include "nvn_vk_env.h"
#include "program/pipeline_cache.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "nvnvk/diag/hitch_log.h"
#include "program/program_device.h"

namespace NvnVk::Shaders {

namespace {

using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr u32 kFileMagic = 0x4350564e; // "NVPC"
constexpr u32 kFileVersion = 1;
/// The tessellation state of a pipeline with tessellation stages: NVN's default patch size (the draw path does not track
/// nvnCommandBufferSetPatchSize; no tessellated draw has been seen in the game).
constexpr u32 kPatchControlPoints = 3;

struct FileHeader {
    u32 magic{};
    u32 version{};
    u64 size{};
    u64 hash_lo{};
    u64 hash_hi{};
};

VkPrimitiveTopology RepresentativeTopology(TopologyClass c) {
    switch (c) {
    case TopologyClass::Point: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case TopologyClass::Line: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case TopologyClass::Patch: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    case TopologyClass::Triangle: break;
    }
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

constexpr std::array<VkShaderStageFlagBits, kGraphicsStageSlotCount> kStageBits = {
    VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
    VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};

/// Every create-info structure of one graphics pipeline, filled from its key (the parts a library takes are picked by the caller).
/// Not copyable: the structures point into each other.
struct GraphicsState {
    std::array<VkPipelineShaderStageCreateInfo, kGraphicsStageSlotCount> stages{};
    u32 pre_raster_count{};   ///< stages[0 .. pre_raster_count) are the pre-rasterization stages
    bool has_fragment{};      ///< stages[pre_raster_count] is the fragment stage
    bool tessellation{};
    std::array<VkVertexInputBindingDescription, 33> bindings{};
    std::array<VkVertexInputAttributeDescription, 32> attributes{};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    VkPipelineTessellationStateCreateInfo ts{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT clip{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    VkSampleMask sample_mask[2]{};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    std::array<VkPipelineColorBlendAttachmentState, 8> attachments{};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};      ///< formats (fragment output)
    VkPipelineRenderingCreateInfo view_mask{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};      ///< view mask only (other libraries)

    GraphicsState() = default;
    GraphicsState(const GraphicsState&) = delete;
    GraphicsState& operator=(const GraphicsState&) = delete;

    void Fill(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& codes, const VertexInputDesc& in,
              const PipelineDynamicCaps& dyn, const std::vector<VkDynamicState>& dynamic_states, bool depth_clip_ext) {
        const PipelineStaticState& st = key.st;
        u32 n = 0;
        for (u32 k = 0; k < kGraphicsStageSlotCount; ++k) {
            if (k == static_cast<u32>(StageSlot::Fragment)) {
                pre_raster_count = n;
            }
            if (!codes[k] || !codes[k]->module) {
                continue;
            }
            VkPipelineShaderStageCreateInfo& s = stages[n++];
            s = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            s.stage = kStageBits[k];
            s.module = codes[k]->module;
            s.pName = "main";
            if (k == static_cast<u32>(StageSlot::Fragment)) {
                has_fragment = true;
            }
            if (k == static_cast<u32>(StageSlot::TessControl) || k == static_cast<u32>(StageSlot::TessEval)) {
                tessellation = true;
            }
        }
        if (!dyn.vertex_input) {
            vi.vertexBindingDescriptionCount = static_cast<u32>(std::min<std::size_t>(in.bindings.size(), bindings.size()));
            for (u32 i = 0; i < vi.vertexBindingDescriptionCount; ++i) {
                bindings[i] = {in.bindings[i].binding, in.bindings[i].stride, in.bindings[i].inputRate};
            }
            vi.vertexAttributeDescriptionCount = static_cast<u32>(std::min<std::size_t>(in.attributes.size(), attributes.size()));
            for (u32 i = 0; i < vi.vertexAttributeDescriptionCount; ++i) {
                const auto& a = in.attributes[i];
                attributes[i] = {a.location, a.binding, a.format, a.offset};
            }
            vi.pVertexBindingDescriptions = bindings.data();
            vi.pVertexAttributeDescriptions = attributes.data();
        }
        ia.topology = RepresentativeTopology(static_cast<TopologyClass>(st.topology_class));
        ts.patchControlPoints = kPatchControlPoints;
        // viewport / scissor counts are dynamic (VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT / SCISSOR_WITH_COUNT)
        rs.depthClampEnable = dyn.depth_clamp ? VK_FALSE : st.depth_clamp;
        rs.polygonMode = dyn.polygon_mode ? VK_POLYGON_MODE_FILL : static_cast<VkPolygonMode>(st.polygon_mode);
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        if (depth_clip_ext && !dyn.depth_clip) {
            clip.depthClipEnable = st.depth_clip;
            rs.pNext = &clip;
        }
        ms.rasterizationSamples = dyn.rasterization_samples || st.samples == 0 ? VK_SAMPLE_COUNT_1_BIT
                                                                               : static_cast<VkSampleCountFlagBits>(st.samples);
        sample_mask[0] = sample_mask[1] = st.sample_mask;
        ms.pSampleMask = dyn.sample_mask ? nullptr : sample_mask;
        ms.alphaToCoverageEnable = dyn.alpha_to_coverage ? VK_FALSE : st.alpha_to_coverage;
        // depth / stencil: every field is dynamic state of Vulkan 1.3
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.maxDepthBounds = 1.0f;
        cb.logicOpEnable = dyn.logic_op_enable ? VK_FALSE : st.logic_enable;
        cb.logicOp = dyn.logic_op ? VK_LOGIC_OP_COPY : static_cast<VkLogicOp>(st.logic_op);
        cb.attachmentCount = key.color_count;
        for (u32 i = 0; i < key.color_count && i < attachments.size(); ++i) {
            VkPipelineColorBlendAttachmentState& a = attachments[i];
            a.blendEnable = dyn.color_blend_enable ? VK_FALSE : ((st.blend_enable >> i) & 1);
            const VkColorBlendEquationEXT& eq = st.blend_equation[i];
            if (dyn.color_blend_equation) {
                a.srcColorBlendFactor = a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                a.dstColorBlendFactor = a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                a.colorBlendOp = a.alphaBlendOp = VK_BLEND_OP_ADD;
            } else {
                a.srcColorBlendFactor = eq.srcColorBlendFactor;
                a.dstColorBlendFactor = eq.dstColorBlendFactor;
                a.colorBlendOp = eq.colorBlendOp;
                a.srcAlphaBlendFactor = eq.srcAlphaBlendFactor;
                a.dstAlphaBlendFactor = eq.dstAlphaBlendFactor;
                a.alphaBlendOp = eq.alphaBlendOp;
            }
            a.colorWriteMask = dyn.color_write_mask ? 0xFu : ((st.write_mask >> (i * 4)) & 0xFu);
        }
        cb.pAttachments = attachments.data();
        dy.dynamicStateCount = static_cast<u32>(dynamic_states.size());
        dy.pDynamicStates = dynamic_states.data();
        rendering.colorAttachmentCount = key.color_count;
        rendering.pColorAttachmentFormats = key.color_format.data();
        rendering.depthAttachmentFormat = key.depth_format;
        rendering.stencilAttachmentFormat = key.stencil_format;
    }
};

} // namespace

TopologyClass TopologyClassOf(VkPrimitiveTopology topology) {
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return TopologyClass::Point;
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: return TopologyClass::Line;
    case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: return TopologyClass::Patch;
    default: return TopologyClass::Triangle;
    }
}

template <typename K>
std::size_t PipelineCache::PodHash<K>::operator()(const K& k) const {
    return static_cast<std::size_t>(HashBytes(&k, sizeof(K)).lo);
}

/// What the writer thread needs: the device objects (valid while `alive`) and the save counters.
struct PipelineCache::DiskState {
    std::mutex mutex;
    bool alive{true};
    VkDevice device{};
    VkPipelineCache cache{};
    std::string path;
    std::size_t last_size{};
    std::atomic<u64> saves{0};
    std::atomic<u64> save_bytes{0};
};

PipelineCache::PipelineCache(ProgramDevice& device, const std::string& cache_root) : dev_{device}, ctx_{device.ctx} {
    gpl_ = ctx_.caps.graphics_pipeline_library;
    // ---- which state stays dynamic ----
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void** tail = &feats.pNext;
    if (ctx_.caps.extended_dynamic_state3) {
        *tail = &eds3;
        tail = &eds3.pNext;
    }
    if (ctx_.caps.extended_dynamic_state2) {
        *tail = &eds2;
        tail = &eds2.pNext;
    }
    vkGetPhysicalDeviceFeatures2(ctx_.physical_device, &feats);
    std::string mode = "all";
    if (const char* e = ::NvnVk::GetEnv("NVNVK_PIPELINE_DYNAMIC"); e && *e) {
        mode = e;
        if (mode != "all" && mode != "stock" && mode != "core") {
            NVNVK_LOG_WARN("program backend: NVNVK_PIPELINE_DYNAMIC=%s is not all|stock|core, using all", e);
            mode = "all";
        }
    }
    const bool use_eds3 = mode == "all" && ctx_.caps.extended_dynamic_state3;
    const bool use_eds2 = mode != "core" && ctx_.caps.extended_dynamic_state2;
    dyn_.mode = mode;
    dyn_.vertex_input = mode != "core" && ctx_.caps.vertex_input_dynamic_state;
    dyn_.polygon_mode = use_eds3 && eds3.extendedDynamicState3PolygonMode;
    dyn_.rasterization_samples = use_eds3 && eds3.extendedDynamicState3RasterizationSamples;
    dyn_.sample_mask = use_eds3 && eds3.extendedDynamicState3SampleMask;
    dyn_.alpha_to_coverage = use_eds3 && eds3.extendedDynamicState3AlphaToCoverageEnable;
    dyn_.alpha_to_one = use_eds3 && eds3.extendedDynamicState3AlphaToOneEnable && feats.features.alphaToOne;
    dyn_.logic_op_enable = use_eds3 && eds3.extendedDynamicState3LogicOpEnable;
    dyn_.logic_op = use_eds2 && eds2.extendedDynamicState2LogicOp;
    dyn_.depth_clamp = use_eds3 && eds3.extendedDynamicState3DepthClampEnable;
    dyn_.depth_clip = use_eds3 && eds3.extendedDynamicState3DepthClipEnable;
    dyn_.color_blend_enable = use_eds3 && eds3.extendedDynamicState3ColorBlendEnable;
    dyn_.color_blend_equation = use_eds3 && eds3.extendedDynamicState3ColorBlendEquation;
    dyn_.color_write_mask = use_eds3 && eds3.extendedDynamicState3ColorWriteMask;
    dynamic_states_ = {
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT, VK_DYNAMIC_STATE_LINE_WIDTH,
        VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BOUNDS,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
    auto add = [&](bool on, VkDynamicState s) {
        if (on) dynamic_states_.push_back(s);
    };
    add(dyn_.vertex_input, VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    add(dyn_.polygon_mode, VK_DYNAMIC_STATE_POLYGON_MODE_EXT);
    add(dyn_.rasterization_samples, VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT);
    add(dyn_.sample_mask, VK_DYNAMIC_STATE_SAMPLE_MASK_EXT);
    add(dyn_.alpha_to_coverage, VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT);
    add(dyn_.alpha_to_one, VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT);
    add(dyn_.logic_op_enable, VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT);
    add(dyn_.logic_op, VK_DYNAMIC_STATE_LOGIC_OP_EXT);
    add(dyn_.depth_clamp, VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
    add(dyn_.depth_clip, VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT);
    add(dyn_.color_blend_enable, VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT);
    add(dyn_.color_blend_equation, VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT);
    add(dyn_.color_write_mask, VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT);

    // ---- the VkPipelineCache and its file ----
    const char* cache_env = ::NvnVk::GetEnv("NVNVK_PIPELINE_CACHE");
    if (!cache_root.empty() && !(cache_env && cache_env[0] == '0')) {
        const VkPhysicalDeviceProperties& p = ctx_.properties;
        char name[128];
        std::snprintf(name, sizeof(name), "%04x-%04x-%08x-", p.vendorID, p.deviceID, p.driverVersion);
        std::string file = name;
        for (u8 b : p.pipelineCacheUUID) {
            std::snprintf(name, sizeof(name), "%02x", b);
            file += name;
        }
        path_ = (std::filesystem::path(cache_root) / "pipelines" / (file + ".bin")).string();
    }
    Load();
    disk_ = std::make_shared<DiskState>();
    disk_->device = ctx_.device;
    disk_->cache = cache_;
    disk_->path = path_;
    disk_->last_size = static_cast<std::size_t>(stats_.loaded_bytes);
    last_save_ = Clock::now();
    if (!path_.empty() && cache_) {
        writer_ = std::make_unique<Io::AsyncWriter>("NvnPipeIO", 1u << 20);
        if (Io::AsyncWriter::InlineRequested()) {
            writer_->SetInline(true);
        }
    }
    std::string dyn_list;
    auto name = [&](bool on, const char* n) {
        if (on) dyn_list += std::string(dyn_list.empty() ? "" : " ") + n;
    };
    name(dyn_.vertex_input, "vertex-input");
    name(dyn_.polygon_mode, "polygon-mode");
    name(dyn_.rasterization_samples, "samples");
    name(dyn_.sample_mask, "sample-mask");
    name(dyn_.alpha_to_coverage, "alpha-to-coverage");
    name(dyn_.alpha_to_one, "alpha-to-one");
    name(dyn_.logic_op_enable, "logic-op-enable");
    name(dyn_.logic_op, "logic-op");
    name(dyn_.depth_clamp, "depth-clamp");
    name(dyn_.depth_clip, "depth-clip");
    name(dyn_.color_blend_enable, "blend-enable");
    name(dyn_.color_blend_equation, "blend-equation");
    name(dyn_.color_write_mask, "write-mask");
    NVNVK_LOG_INFO("program backend: pipelines (%s), dynamic beyond Vulkan 1.3 core [%s] (NVNVK_PIPELINE_DYNAMIC=%s), pipeline cache %s "
                   "(%llu bytes loaded)",
                   gpl_ ? "graphics pipeline libraries + fast link" : "monolithic", dyn_list.c_str(), dyn_.mode.c_str(),
                   path_.empty() ? "in memory only" : path_.c_str(), static_cast<unsigned long long>(stats_.loaded_bytes));
}

void PipelineCache::Load() {
    std::vector<u8> initial;
    if (!path_.empty()) {
        std::ifstream f(path_, std::ios::binary);
        if (f) {
            FileHeader h{};
            f.read(reinterpret_cast<char*>(&h), sizeof(h));
            if (f && h.magic == kFileMagic && h.version == kFileVersion && h.size > 0 && h.size < (1ull << 31)) {
                initial.resize(static_cast<std::size_t>(h.size));
                f.read(reinterpret_cast<char*>(initial.data()), static_cast<std::streamsize>(initial.size()));
                const Hash128 hash = f ? HashBytes(initial.data(), initial.size()) : Hash128{};
                if (!f || hash.lo != h.hash_lo || hash.hi != h.hash_hi) {
                    NVNVK_LOG_WARN("program backend: pipeline cache %s is corrupt: ignored", path_.c_str());
                    initial.clear();
                }
            } else if (f) {
                NVNVK_LOG_WARN("program backend: pipeline cache %s has an unknown header: ignored", path_.c_str());
            }
        }
    }
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    ci.initialDataSize = initial.size();
    ci.pInitialData = initial.empty() ? nullptr : initial.data();
    VkResult r = vkCreatePipelineCache(ctx_.device, &ci, nullptr, &cache_);
    if (r != VK_SUCCESS && !initial.empty()) {
        NVNVK_LOG_WARN("program backend: the driver refused the pipeline cache data (%s): starting empty", VkResultName(r));
        initial.clear();
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        r = vkCreatePipelineCache(ctx_.device, &ci, nullptr, &cache_);
    }
    if (r != VK_SUCCESS) {
        NVNVK_LOG_WARN("program backend: vkCreatePipelineCache failed (%s): pipelines are built without a cache", VkResultName(r));
        cache_ = VK_NULL_HANDLE;
        return;
    }
    stats_.loaded_bytes = initial.size();
}

PipelineCache::~PipelineCache() {
    {
        std::scoped_lock lock{mutex_};
        MaybeSave(true);
    }
    if (writer_) {
        writer_->Stop(Io::AsyncWriter::kDefaultStopTimeout);
    }
    {
        // a write stuck in the kernel past the time limit must no longer reach the VkPipelineCache
        std::scoped_lock lock{disk_->mutex};
        disk_->alive = false;
    }
    NVNVK_LOG_INFO("%s", Report().c_str());
    VkDevice d = ctx_.device;
    auto destroy_all = [&](auto& map) {
        for (auto& [key, p] : map) {
            if (p) vkDestroyPipeline(d, p, nullptr);
        }
        map.clear();
    };
    destroy_all(graphics_);
    destroy_all(vertex_input_libs_);
    destroy_all(pre_raster_libs_);
    destroy_all(fragment_libs_);
    destroy_all(output_libs_);
    destroy_all(compute_);
    if (cache_) {
        vkDestroyPipelineCache(d, cache_, nullptr);
    }
}

void PipelineCache::MaybeSave(bool force) {
    if (!writer_) {
        return;
    }
    const auto now = Clock::now();
    if (!force && (!dirty_.load(std::memory_order_relaxed) || now - last_save_ < kSaveInterval)) {
        return;
    }
    dirty_.store(false, std::memory_order_relaxed);
    last_save_ = now;
    // The data is fetched on the writer thread too: vkGetPipelineCacheData copies megabytes (VkPipelineCache is internally synchronised)
    writer_->Submit(
        [disk = disk_] {
            std::vector<u8> data;
            {
                std::scoped_lock lock{disk->mutex};
                if (!disk->alive) {
                    return;
                }
                std::size_t size = 0;
                if (vkGetPipelineCacheData(disk->device, disk->cache, &size, nullptr) != VK_SUCCESS || size == 0 ||
                    size == disk->last_size) {
                    return; // unchanged since the last write
                }
                data.resize(size);
                const VkResult r = vkGetPipelineCacheData(disk->device, disk->cache, &size, data.data());
                if (r != VK_SUCCESS && r != VK_INCOMPLETE) {
                    return;
                }
                data.resize(size);
                disk->last_size = size;
            }
            const Hash128 hash = HashBytes(data.data(), data.size());
            FileHeader h{kFileMagic, kFileVersion, data.size(), hash.lo, hash.hi};
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::create_directories(fs::path(disk->path).parent_path(), ec);
            const std::string tmp = disk->path + ".tmp" + std::to_string(::getpid());
            std::FILE* f = std::fopen(tmp.c_str(), "wb");
            if (!f) {
                return;
            }
            const bool ok = std::fwrite(&h, sizeof(h), 1, f) == 1 && std::fwrite(data.data(), 1, data.size(), f) == data.size();
            if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), disk->path.c_str()) != 0) {
                std::remove(tmp.c_str());
                return;
            }
            disk->saves.fetch_add(1, std::memory_order_relaxed);
            disk->save_bytes.store(data.size(), std::memory_order_relaxed);
        },
        0, "pipeline-cache");
}

void PipelineCache::NoteMiss(double ms, const char* what) {
    stats_.create_ms += ms;
    stats_.max_ms = std::max(stats_.max_ms, ms);
    if (ms > 4.0) ++stats_.over_4ms;
    if (ms > 16.0) ++stats_.over_16ms;
    if (NvnVk::Hitch::g_on && ms >= 1.0) {
        const u64 t1 = NvnVk::Hitch::NowNs();
        NvnVk::Hitch::Event("pipeline_create", t1 - static_cast<u64>(ms * 1e6), t1, "%s", what);
    }
}

VkPipeline PipelineCache::Create(const VkGraphicsPipelineCreateInfo* gci, const VkComputePipelineCreateInfo* cci, const char* what) {
    VkPipelineCreationFeedback feedback{};
    VkPipelineCreationFeedbackCreateInfo fci{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
    fci.pPipelineCreationFeedback = &feedback;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r;
    if (gci) {
        VkGraphicsPipelineCreateInfo ci = *gci;
        fci.pNext = ci.pNext;
        ci.pNext = &fci;
        r = vkCreateGraphicsPipelines(ctx_.device, cache_, 1, &ci, nullptr, &p);
    } else {
        VkComputePipelineCreateInfo ci = *cci;
        fci.pNext = ci.pNext;
        ci.pNext = &fci;
        r = vkCreateComputePipelines(ctx_.device, cache_, 1, &ci, nullptr, &p);
    }
    if (r != VK_SUCCESS) {
        ++stats_.failed;
        NVNVK_LOG_ERROR("program backend: creating the %s failed: %s", what, VkResultName(r));
        return VK_NULL_HANDLE;
    }
    if ((feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) &&
        (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT)) {
        ++stats_.cache_hits;
    }
    return p;
}

VkPipeline PipelineCache::Graphics(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& stages,
                                   const VertexInputDesc& vi) {
    std::scoped_lock lock{mutex_};
    if (auto it = graphics_.find(key); it != graphics_.end()) {
        MaybeSave(false);
        return it->second;
    }
    const auto t0 = Clock::now();
    const VkPipeline p = gpl_ ? CreateLinked(key, stages, vi) : CreateMonolithic(key, stages, vi);
    NoteMiss(MsSince(t0), gpl_ ? "graphics (linked)" : "graphics (monolithic)");
    if (p) {
        ++stats_.graphics;
    }
    graphics_.emplace(key, p); // a failure is remembered too (logged once, the draws using it are skipped)
    dirty_.store(true, std::memory_order_relaxed);
    MaybeSave(false);
    return p;
}

VkPipeline PipelineCache::CreateMonolithic(const GraphicsPipelineKey& key,
                                           const std::array<const StageCode*, kGraphicsStageSlotCount>& stages, const VertexInputDesc& vi) {
    GraphicsState g;
    g.Fill(key, stages, vi, dyn_, dynamic_states_, ctx_.caps.depth_clip_enable);
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &g.rendering;
    ci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    ci.stageCount = g.pre_raster_count + (g.has_fragment ? 1u : 0u);
    ci.pStages = g.stages.data();
    ci.pVertexInputState = &g.vi;
    ci.pInputAssemblyState = &g.ia;
    ci.pTessellationState = g.tessellation ? &g.ts : nullptr;
    ci.pViewportState = &g.vp;
    ci.pRasterizationState = &g.rs;
    ci.pMultisampleState = &g.ms;
    ci.pDepthStencilState = &g.ds;
    ci.pColorBlendState = &g.cb;
    ci.pDynamicState = &g.dy;
    ci.layout = dev_.pipeline_layout;
    return Create(&ci, nullptr, "graphics pipeline");
}

VkPipeline PipelineCache::Library(VkGraphicsPipelineLibraryFlagsEXT part, const GraphicsPipelineKey& key,
                                  const std::array<const StageCode*, kGraphicsStageSlotCount>& stages, const VertexInputDesc& vi) {
    GraphicsState g;
    g.Fill(key, stages, vi, dyn_, dynamic_states_, ctx_.caps.depth_clip_enable);
    VkGraphicsPipelineLibraryCreateInfoEXT li{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT};
    li.flags = part;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &li;
    ci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    ci.pDynamicState = &g.dy;
    const char* what = "pipeline library";
    switch (part) {
    case VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT:
        ci.pVertexInputState = &g.vi;
        ci.pInputAssemblyState = &g.ia;
        what = "vertex input library";
        break;
    case VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT:
        li.pNext = &g.view_mask;
        ci.stageCount = g.pre_raster_count;
        ci.pStages = g.stages.data();
        ci.pTessellationState = g.tessellation ? &g.ts : nullptr;
        ci.pViewportState = &g.vp;
        ci.pRasterizationState = &g.rs;
        ci.layout = dev_.pipeline_layout;
        what = "pre-rasterization library";
        break;
    case VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT:
        li.pNext = &g.view_mask;
        ci.stageCount = g.has_fragment ? 1u : 0u;
        ci.pStages = g.has_fragment ? &g.stages[g.pre_raster_count] : nullptr;
        ci.pDepthStencilState = &g.ds;
        ci.pMultisampleState = &g.ms;
        ci.layout = dev_.pipeline_layout;
        what = "fragment shader library";
        break;
    default: // fragment output interface
        li.pNext = &g.rendering;
        ci.pColorBlendState = &g.cb;
        ci.pMultisampleState = &g.ms;
        what = "fragment output library";
        break;
    }
    // (the time counts in the Graphics() miss that needed the library)
    const VkPipeline p = Create(&ci, nullptr, what);
    if (p) {
        ++stats_.libraries;
    }
    return p;
}

VkPipeline PipelineCache::CreateLinked(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& stages,
                                       const VertexInputDesc& vi) {
    // each part is cached under what it depends on (memset: the keys are compared bytewise, padding included)
    VertexInputKey vk;
    std::memset(static_cast<void*>(&vk), 0, sizeof(vk));
    vk.vertex_input = key.vertex_input;
    vk.topology_class = key.st.topology_class;
    PreRasterKey pk;
    std::memset(static_cast<void*>(&pk), 0, sizeof(pk));
    for (u32 i = 0; i < 4; ++i) {
        pk.stage[i] = key.stage[i];
    }
    pk.polygon_mode = key.st.polygon_mode;
    pk.depth_clamp = key.st.depth_clamp;
    pk.depth_clip = key.st.depth_clip;
    FragmentKey fk;
    std::memset(static_cast<void*>(&fk), 0, sizeof(fk));
    fk.stage = key.stage[static_cast<u32>(StageSlot::Fragment)];
    fk.samples = key.st.samples;
    fk.sample_mask = key.st.sample_mask;
    fk.alpha_to_coverage = key.st.alpha_to_coverage;
    OutputKey ok;
    std::memset(static_cast<void*>(&ok), 0, sizeof(ok));
    ok.color_format = key.color_format;
    ok.depth_format = key.depth_format;
    ok.stencil_format = key.stencil_format;
    ok.color_count = key.color_count;
    ok.st = key.st;
    ok.st.topology_class = ok.st.polygon_mode = ok.st.depth_clamp = ok.st.depth_clip = 0;

    auto get = [&](auto& map, const auto& k, VkGraphicsPipelineLibraryFlagsEXT part) {
        auto it = map.find(k);
        if (it != map.end()) {
            return it->second;
        }
        const VkPipeline p = Library(part, key, stages, vi);
        map.emplace(k, p);
        return p;
    };
    std::array<VkPipeline, 4> libs = {
        get(vertex_input_libs_, vk, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT),
        get(pre_raster_libs_, pk, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT),
        get(fragment_libs_, fk, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT),
        get(output_libs_, ok, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)};
    if (std::any_of(libs.begin(), libs.end(), [](VkPipeline p) { return p == VK_NULL_HANDLE; })) {
        return VK_NULL_HANDLE;
    }
    VkPipelineLibraryCreateInfoKHR li{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    li.libraryCount = static_cast<u32>(libs.size());
    li.pLibraries = libs.data();
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &li;
    ci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT; // fast link (no link-time optimisation)
    ci.layout = dev_.pipeline_layout;
    return Create(&ci, nullptr, "linked graphics pipeline");
}

VkPipeline PipelineCache::Compute(const StageCode& code) {
    std::scoped_lock lock{mutex_};
    if (auto it = compute_.find(code.id); it != compute_.end()) {
        MaybeSave(false);
        return it->second;
    }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = code.module;
    ci.stage.pName = "main";
    ci.layout = dev_.pipeline_layout;
    const auto t0 = Clock::now();
    const VkPipeline p = Create(nullptr, &ci, "compute pipeline");
    NoteMiss(MsSince(t0), "compute");
    if (p) {
        ++stats_.compute;
    }
    compute_.emplace(code.id, p);
    dirty_.store(true, std::memory_order_relaxed);
    MaybeSave(false);
    return p;
}

PipelineCacheStats PipelineCache::Stats() const {
    PipelineCacheStats s;
    {
        std::scoped_lock lock{mutex_};
        s = stats_;
    }
    s.saves = disk_->saves.load(std::memory_order_relaxed);
    s.save_bytes = disk_->save_bytes.load(std::memory_order_relaxed);
    return s;
}

std::string PipelineCache::Report() const {
    const PipelineCacheStats s = Stats();
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "pipeline backend: %llu graphics pipelines (%s), %llu libraries, %llu compute; %llu failed; %llu served by the "
                  "pipeline cache; creation %.1f ms total, max %.1f ms, %llu over 4 ms, %llu over 16 ms; cache file: "
                  "%llu bytes loaded, %llu writes (last %llu bytes)",
                  static_cast<unsigned long long>(s.graphics), gpl_ ? "linked" : "monolithic",
                  static_cast<unsigned long long>(s.libraries), static_cast<unsigned long long>(s.compute),
                  static_cast<unsigned long long>(s.failed), static_cast<unsigned long long>(s.cache_hits), s.create_ms, s.max_ms,
                  static_cast<unsigned long long>(s.over_4ms), static_cast<unsigned long long>(s.over_16ms),
                  static_cast<unsigned long long>(s.loaded_bytes), static_cast<unsigned long long>(s.saves),
                  static_cast<unsigned long long>(s.save_bytes));
    return buf;
}

} // namespace NvnVk::Shaders
