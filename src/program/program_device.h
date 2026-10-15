// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Per-Context Vulkan objects of the program backend: extension entry points, the universal descriptor set layout and
// pipeline layout, host-visible buffers (c[1] constants, descriptor ring) and the VkShaderEXT creation helpers.

#pragma once

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "nvn_vk_context.h"
#include "nvn_vk_watchdog.h"
#include "program/program_abi.h"
#include "program/shader_host.h"

namespace NvnVk::Shaders {

/// Entry points the program backend and the draw path need beyond Context::fns (descriptor buffer, shader binaries,
/// the dynamic state shader objects require).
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

class ProgramDevice {
public:
    /// Creates the layouts and buffers. Returns nullptr (after logging) when the device cannot run the program backend.
    static std::unique_ptr<ProgramDevice> Create(Context& ctx);
    ~ProgramDevice();

    Context& ctx;
    ShaderHostInfo host;
    ProgramFns fns;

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

    /// vkCreateShadersEXT for one stage (SPIR-V or a binary from a previous run). `incompatible` is set when a binary
    /// was rejected (driver update): the caller falls back to SPIR-V.
    [[nodiscard]] VkShaderEXT CreateShader(StageSlot stage, bool binary, std::span<const u8> code, bool* incompatible);
    [[nodiscard]] bool GetShaderBinary(VkShaderEXT shader, std::vector<u8>& out);
    void DestroyShader(VkShaderEXT shader);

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
    bool Init();

    std::mutex constants_mutex_;
    std::vector<MappedBuffer> constants_;
    u64 constants_used_{};
};

} // namespace NvnVk::Shaders
