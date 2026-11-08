// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pipeline backend of the program device (docs/nvn-layer.md "Pipeline backend", docs/shader-translation.md "Pipelines"): on a device
// without VK_EXT_shader_object (every Android driver), or with NVNVK_PIPELINE_BACKEND=1, draws bind VkPipelines built from the
// stages' VkShaderModules instead of shader objects. The descriptor model is unchanged (descriptor buffers, the universal pipeline
// layout): pipelines are created with VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT.
//
// Pipeline key = the stage set (StageCode ids: a hash of the stage's SPIR-V, so a stage the game destroys and creates again finds its
// pipelines) + the attachment formats + the draw state the device cannot set dynamically (PipelineStaticState; zero for every part that
// is dynamic). Every graphics pipeline declares the same dynamic state list, so dynamic state set in a command buffer stays valid across
// pipeline binds. Pipelines live until shutdown (they do not reference their shader modules).
//
// With VK_EXT_graphics_pipeline_library the four parts (vertex input, pre-rasterization shaders, fragment shader, fragment output) are
// separate libraries, each cached under the part of the key it depends on, and a new key is a fast link of existing libraries;
// without it every key is one monolithic vkCreateGraphicsPipelines.
//
// One VkPipelineCache backs every creation. It is loaded from <cache dir>/pipelines/ at startup and written back by a background writer
// (never on the replay thread) every kSaveInterval while new pipelines appear (Android kills apps without an exit) and at shutdown.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvn_vk_async_writer.h"
#include "nvn_vk_context.h"
#include "program/program_abi.h"

namespace NvnVk::Shaders {

class ProgramDevice;
struct StageCode;

/// Which draw state the pipelines leave dynamic (the rest is folded into PipelineStaticState). Vulkan 1.3 core dynamic state (cull,
/// front face, topology within its class, depth / stencil, depth bias, rasterizer discard, primitive restart, viewports, scissors,
/// line width, blend constants, depth bounds) is always dynamic.
struct PipelineDynamicCaps {
    bool vertex_input{};          ///< VK_EXT_vertex_input_dynamic_state
    bool polygon_mode{};          ///< extendedDynamicState3PolygonMode
    bool rasterization_samples{}; ///< extendedDynamicState3RasterizationSamples
    bool sample_mask{};           ///< extendedDynamicState3SampleMask
    bool alpha_to_coverage{};     ///< extendedDynamicState3AlphaToCoverageEnable
    bool alpha_to_one{};          ///< extendedDynamicState3AlphaToOneEnable (+ alphaToOne)
    bool logic_op_enable{};       ///< extendedDynamicState3LogicOpEnable
    bool logic_op{};              ///< extendedDynamicState2LogicOp
    bool depth_clamp{};           ///< extendedDynamicState3DepthClampEnable
    bool depth_clip{};            ///< extendedDynamicState3DepthClipEnable
    bool color_blend_enable{};    ///< extendedDynamicState3ColorBlendEnable
    bool color_blend_equation{};  ///< extendedDynamicState3ColorBlendEquation
    bool color_write_mask{};      ///< extendedDynamicState3ColorWriteMask
    /// What NVNVK_PIPELINE_DYNAMIC selected: "all" (what the device has), "stock" (no EDS3: the Thor's stock driver), "core" (no EDS3,
    /// no EDS2 extras, static vertex input).
    std::string mode{"all"};
};

/// Primitive topology classes (pipelines fix the class, dynamic topology picks within it).
enum class TopologyClass : u8 { Point, Line, Triangle, Patch };
[[nodiscard]] TopologyClass TopologyClassOf(VkPrimitiveTopology topology);

/// The draw state that is not dynamic on the device, as part of the pipeline key. Plain data compared with memcmp: fields of state
/// that is dynamic stay zero. Built by the draw path (nvn_vk_draw.cpp) from its DynState.
struct PipelineStaticState {
    u8 topology_class{};
    u8 polygon_mode{};
    u8 depth_clamp{};
    u8 depth_clip{};
    u8 samples{};          ///< VkSampleCountFlagBits
    u8 alpha_to_coverage{};
    u8 logic_enable{};
    u8 logic_op{};
    u32 sample_mask{};
    u32 blend_enable{};    ///< bit per color attachment
    u32 write_mask{};      ///< 4 bits (VkColorComponentFlags) per color attachment
    std::array<VkColorBlendEquationEXT, 8> blend_equation{};
};
static_assert(std::is_trivially_copyable_v<PipelineStaticState>);

struct GraphicsPipelineKey {
    std::array<u64, kGraphicsStageSlotCount> stage{}; ///< StageCode::id per graphics stage, 0 = absent
    std::array<VkFormat, 8> color_format{};           ///< VK_FORMAT_UNDEFINED for an empty slot
    VkFormat depth_format{};
    VkFormat stencil_format{};
    u32 color_count{};                                ///< colorAttachmentCount of the render pass
    u32 reserved{};
    u64 vertex_input{};                               ///< hash of the vertex input description when it is static, 0 when dynamic
    PipelineStaticState st;
};
static_assert(std::is_trivially_copyable_v<GraphicsPipelineKey>);

/// Vertex input description of the draw (used only when vertex input is static: the hash in the key identifies it).
struct VertexInputDesc {
    std::span<const VkVertexInputBindingDescription2EXT> bindings;
    std::span<const VkVertexInputAttributeDescription2EXT> attributes;
};

struct PipelineCacheStats {
    u64 graphics{};          ///< graphics pipelines created (linked or monolithic)
    u64 libraries{};         ///< GPL libraries created
    u64 compute{};
    u64 cache_hits{};        ///< creations the VkPipelineCache served (VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT)
    u64 failed{};
    double create_ms{};      ///< total time in Graphics()/Compute() misses (libraries + link / monolithic)
    double max_ms{};         ///< longest single miss
    u64 over_4ms{};          ///< misses longer than 4 ms (visible hitch at 60 fps when several stack up)
    u64 over_16ms{};         ///< misses longer than 16 ms (a dropped frame)
    u64 saves{};             ///< pipeline cache files written
    u64 save_bytes{};        ///< size of the last write
    u64 loaded_bytes{};      ///< initial data accepted at startup (0: none / rejected)
};

class PipelineCache {
public:
    static constexpr std::chrono::seconds kSaveInterval{30};

    /// `cache_root` empty = no file (the VkPipelineCache still serves this run). The device must have the pipeline backend.
    PipelineCache(ProgramDevice& device, const std::string& cache_root);
    /// Writes the cache file (bounded by AsyncWriter::kDefaultStopTimeout), then destroys every pipeline (the GPU must be idle).
    ~PipelineCache();
    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    [[nodiscard]] const PipelineDynamicCaps& Dynamic() const { return dyn_; }
    [[nodiscard]] bool Gpl() const { return gpl_; }
    [[nodiscard]] VkPipelineCache Handle() const { return cache_; }

    /// The pipeline for `key` (created on a miss; VK_NULL_HANDLE after a logged failure). `stages[i]` = the StageCode of graphics stage
    /// i (null for absent stages; ids must match key.stage). `vi` is read only when vertex input is static.
    [[nodiscard]] VkPipeline Graphics(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& stages,
                                      const VertexInputDesc& vi);
    /// The compute pipeline of a compute stage.
    [[nodiscard]] VkPipeline Compute(const StageCode& code);


    [[nodiscard]] PipelineCacheStats Stats() const;
    [[nodiscard]] std::string Report() const;
    [[nodiscard]] const std::string& FilePath() const { return path_; }

    struct DiskState; ///< shared with the writer thread (outlives the cache when a write is stuck at exit)

private:
    template <typename K>
    struct PodHash {
        std::size_t operator()(const K& k) const;
    };
    template <typename K>
    struct PodEq {
        bool operator()(const K& a, const K& b) const { return std::memcmp(&a, &b, sizeof(K)) == 0; }
    };
    template <typename K>
    using Map = std::unordered_map<K, VkPipeline, PodHash<K>, PodEq<K>>;

    struct VertexInputKey {
        u64 vertex_input{};
        u32 topology_class{};
        u32 reserved{};
    };
    struct PreRasterKey {
        std::array<u64, 4> stage{}; ///< vertex, tess control, tess eval, geometry
        u8 polygon_mode{}, depth_clamp{}, depth_clip{}, reserved[5]{};
    };
    struct FragmentKey {
        u64 stage{};
        u32 samples{}, sample_mask{};
        u32 alpha_to_coverage{}, reserved{};
    };
    struct OutputKey {
        std::array<VkFormat, 8> color_format{};
        VkFormat depth_format{}, stencil_format{};
        u32 color_count{};
        u32 reserved{};
        PipelineStaticState st; ///< topology / raster fields zeroed
    };

    VkPipeline CreateMonolithic(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& stages,
                                const VertexInputDesc& vi);
    VkPipeline CreateLinked(const GraphicsPipelineKey& key, const std::array<const StageCode*, kGraphicsStageSlotCount>& stages,
                            const VertexInputDesc& vi);
    VkPipeline Library(VkGraphicsPipelineLibraryFlagsEXT part, const GraphicsPipelineKey& key,
                       const std::array<const StageCode*, kGraphicsStageSlotCount>& stages, const VertexInputDesc& vi);
    /// vkCreateGraphicsPipelines / vkCreateComputePipelines with creation feedback (cache hit statistics).
    VkPipeline Create(const VkGraphicsPipelineCreateInfo* gci, const VkComputePipelineCreateInfo* cci, const char* what);
    void NoteMiss(double ms, const char* what);
    void MaybeSave(bool force);
    void Load();

    ProgramDevice& dev_;
    Context& ctx_;
    PipelineDynamicCaps dyn_;
    bool gpl_{};
    std::vector<VkDynamicState> dynamic_states_;
    VkPipelineCache cache_{};
    std::string path_;

    mutable std::mutex mutex_;
    Map<GraphicsPipelineKey> graphics_;
    Map<VertexInputKey> vertex_input_libs_;
    Map<PreRasterKey> pre_raster_libs_;
    Map<FragmentKey> fragment_libs_;
    Map<OutputKey> output_libs_;
    std::unordered_map<u64, VkPipeline> compute_;
    PipelineCacheStats stats_;

    std::shared_ptr<DiskState> disk_;
    std::atomic<bool> dirty_{false};
    std::chrono::steady_clock::time_point last_save_;
    std::unique_ptr<Io::AsyncWriter> writer_; ///< destroyed (stopped) first
};

} // namespace NvnVk::Shaders
