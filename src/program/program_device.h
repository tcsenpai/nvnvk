// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Per-Context Vulkan objects of the program backend: extension entry points, the universal descriptor set layout and
// pipeline layout, host-visible buffers (c[1] constants, descriptor ring) and the stage creation helpers (VkShaderEXT for the
// shader-object backend, VkShaderModule + the PipelineCache for the pipeline backend).

#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "nvn_vk_context.h"
#include "nvn_vk_watchdog.h"
#include "program/pipeline_cache.h"
#include "program/program_abi.h"
#include "program/shader_host.h"

namespace NvnVk::Shaders {

/// Entry points the program backend and the draw path need beyond Context::fns (descriptor buffer, shader binaries,
/// the dynamic state shader objects require). Pipeline backend: the shader-object entry points stay null, and so does every dynamic
/// state setter of a state the pipelines keep static (PipelineDynamicCaps): the draw path sets a state when its setter is non-null.
struct ProgramFns {
    PFN_vkGetDescriptorEXT GetDescriptor{};
    PFN_vkGetDescriptorSetLayoutSizeEXT GetDescriptorSetLayoutSize{};
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT GetDescriptorSetLayoutBindingOffset{};
    PFN_vkCmdBindDescriptorBuffersEXT CmdBindDescriptorBuffers{};
    PFN_vkCmdSetDescriptorBufferOffsetsEXT CmdSetDescriptorBufferOffsets{};
    PFN_vkCreateShadersEXT CreateShaders{};
    PFN_vkDestroyShaderEXT DestroyShader{};
    PFN_vkGetShaderBinaryDataEXT GetShaderBinaryData{};
    PFN_vkCmdBindShadersEXT CmdBindShaders{};
    PFN_vkCmdSetVertexInputEXT CmdSetVertexInput{};
    PFN_vkCmdSetPolygonModeEXT CmdSetPolygonMode{};
    PFN_vkCmdSetRasterizationSamplesEXT CmdSetRasterizationSamples{};
    PFN_vkCmdSetSampleMaskEXT CmdSetSampleMask{};
    PFN_vkCmdSetAlphaToCoverageEnableEXT CmdSetAlphaToCoverageEnable{};
    PFN_vkCmdSetAlphaToOneEnableEXT CmdSetAlphaToOneEnable{};
    PFN_vkCmdSetLogicOpEnableEXT CmdSetLogicOpEnable{};
    PFN_vkCmdSetDepthClampEnableEXT CmdSetDepthClampEnable{};
    PFN_vkCmdSetDepthClipEnableEXT CmdSetDepthClipEnable{};
    PFN_vkCmdSetColorBlendEnableEXT CmdSetColorBlendEnable{};
    PFN_vkCmdSetColorBlendEquationEXT CmdSetColorBlendEquation{};
    PFN_vkCmdSetColorWriteMaskEXT CmdSetColorWriteMask{};
    PFN_vkCmdSetTessellationDomainOriginEXT CmdSetTessellationDomainOrigin{};
    PFN_vkCmdSetLogicOpEXT CmdSetLogicOp{};
    PFN_vkCmdSetDepthClipNegativeOneToOneEXT CmdSetDepthClipNegativeOneToOne{};
    PFN_vkCmdSetPatchControlPointsEXT CmdSetPatchControlPoints{};
};

/// A persistently mapped, device-address capable buffer in host-visible coherent memory (device-local BAR memory when the
/// device has it: descriptors and constants are read by the GPU).
struct MappedBuffer {
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    u8* mapped{};
    u64 size{};
    u64 address{};
};

/// Ring of descriptor sets for the draw path. One buffer, bound once per command buffer
/// (vkCmdBindDescriptorBuffersEXT); every draw allocates its per-stage sets from it and selects them with
/// vkCmdSetDescriptorBufferOffsetsEXT. Allocation never overwrites data an unfinished submission may still read.
class DescriptorRing {
public:
    struct Alloc {
        u8* cpu{};
        u64 offset{}; ///< offset from the ring's descriptor buffer address
    };
    /// `retire_value`: the Context timeline value the submission that uses this allocation will signal
    /// (`ctx.LastSubmittedValue() + 1` while recording under Context::submit_mutex).
    [[nodiscard]] Alloc Allocate(u64 size, u64 retire_value);
    [[nodiscard]] u64 Address() const { return buffer_.address; }
    [[nodiscard]] u64 Capacity() const { return buffer_.size; }
    /// Times the head returned to 0 (replay thread only): a set allocated earlier is overwritten once this changed.
    [[nodiscard]] u64 Wraps() const { return wraps_; }
    /// Host pointer of a set at `offset` (Allocate's Alloc::offset).
    [[nodiscard]] const u8* CpuAt(u64 offset) const { return buffer_.mapped + offset; }
    /// Offsets are multiples of the (64-byte multiple) set size from a page-aligned mapping: whole-line copies are possible.
    [[nodiscard]] bool StagedCopyOk() const { return alignment_ % 64 == 0; }
    /// Watchdog report (never blocks on the ring mutex).
    [[nodiscard]] std::string DiagReport();

private:
    friend class ProgramDevice;
    Context* ctx_{};
    MappedBuffer buffer_;
    u64 alignment_{};
    u64 head_{};
    u64 wraps_{};      ///< times head_ returned to 0
    u64 waits_{};      ///< wraps that had to wait for the GPU to finish old descriptors
    u64 self_wraps_{}; ///< wraps onto the submission still being recorded (see Allocate)
    struct Segment {
        u64 begin, end, value;
    };
    std::deque<Segment> inflight_;
    std::mutex mutex_;
};

/// A realised shader stage, what the draw path binds. Shader-object backend: `shader`; pipeline backend: `module` + `id` (a hash of the
/// SPIR-V: the pipeline key names stages by content, so re-created stages reuse their pipelines). Lives in its StageVariant (stable address).
struct StageCode {
    VkShaderEXT shader{};
    VkShaderModule module{};
    u64 id{};
    StageSlot stage{};
    /// Pipeline backend, vertex stages: the Input locations the SPIR-V declares. The translator's interface lists the generic attributes
    /// the program loads; the SPIR-V can declare more, and a pipeline with dynamic vertex input needs an attribute for every declared one
    /// (VUID-vkCmdDraw-Input-07939). 0 for shader objects.
    u32 vertex_inputs{};
    [[nodiscard]] bool Valid() const { return shader != VK_NULL_HANDLE || module != VK_NULL_HANDLE; }
};

class ProgramDevice {
public:
    /// Creates the layouts and buffers (and, for the pipeline backend, the PipelineCache backed by `<pipeline_cache_root>/pipelines/`;
    /// empty = no file). Returns nullptr (after logging) when the device cannot run the program backend.
    static std::unique_ptr<ProgramDevice> Create(Context& ctx, const std::string& pipeline_cache_root = {});
    ~ProgramDevice();

    Context& ctx;
    ShaderHostInfo host;
    ProgramFns fns;
    /// Pipeline backend only (null with shader objects).
    std::unique_ptr<PipelineCache> pipelines;
    [[nodiscard]] bool UsesPipelines() const { return host.pipelines; }

    /// The universal per-stage descriptor set layout (kNumBindings bindings, see program_abi.h) and the pipeline layout
    /// made of kGraphicsStageSlotCount of them (set index = StageSlot, compute uses set 0).
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout pipeline_layout{};
    std::array<VkDescriptorSetLayout, kGraphicsStageSlotCount> set_layouts{};
    u64 set_size{};                                  ///< bytes of one stage's descriptor set (aligned for offsets)
    std::array<u64, kNumBindings> binding_offset{};  ///< offset of each binding inside a set

    DescriptorRing ring;

    /// Bytes of zero that unbound uniform/storage bindings point at (so unbound reads are defined).
    MappedBuffer zero_buffer;
    /// Writable scratch storage buffer for unbound SSBO bindings the shader writes.
    MappedBuffer sink_buffer;

    /// Static constants (c[1]) of programs: copies `size` bytes into a 256-byte aligned slot. Returns the device address
    /// (0 when the arena is exhausted: logged).
    [[nodiscard]] u64 AllocateConstants(std::span<const u8> bytes);

    /// Creates the stage from SPIR-V (`cached` = false) or from a disk-cache record (`cached` = true: a shader binary from a previous run
    /// for shader objects, the stored SPIR-V for pipelines). `incompatible` is set when a binary was rejected (driver update): the caller
    /// falls back to SPIR-V. False after logging a failure.
    [[nodiscard]] bool CreateStage(StageSlot stage, bool cached, std::span<const u8> code, StageCode& out, bool* incompatible);
    /// The disk-cache record of a stage created from `spirv`: the driver binary (shader objects) or the SPIR-V itself (pipelines).
    [[nodiscard]] bool StageRecord(const StageCode& code, std::span<const u8> spirv, std::vector<u8>& out);
    /// Destroys at once (nothing recorded may use it).
    void DestroyStage(StageCode& code);
    /// Destroys once the GPU finished the work submitted so far. The deferred work never touches the ProgramDevice. (Pipelines built
    /// from the stages stay in the PipelineCache: they do not reference the modules.)
    void RetireStages(std::vector<StageCode> codes);

    /// 1x1 zero images the descriptor writer substitutes for unbound / mismatching textures (created on demand, see descriptors.cpp).
    struct FallbackImage {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };
    std::mutex fallback_mutex;
    std::map<u32, FallbackImage> fallback_images;
    VkSampler fallback_sampler{};
    VkSampler fallback_compare_sampler{};

    [[nodiscard]] MappedBuffer CreateMappedBuffer(u64 size, VkBufferUsageFlags usage, bool prefer_device_local, bool prefer_cached = false);
    void DestroyMappedBuffer(MappedBuffer& buffer);

private:
    explicit ProgramDevice(Context& c) : ctx(c) {}
    bool Init(const std::string& pipeline_cache_root);

    std::mutex constants_mutex_;
    std::vector<MappedBuffer> constants_;
    u64 constants_used_{};
};

} // namespace NvnVk::Shaders
