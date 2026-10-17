// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The interface the draw/dispatch path consumes (docs/shader-translation.md "Interfaces"):
//
//   ProgramPipelineState  what ResolveProgram returns for the currently bound NVNprogram: the VkShaderEXT of every stage
//                         (translated + specialised for the bound textures / vertex attributes), status Ready / Pending / Failed
//   DrawResources         the NVN bindings of a stage (uniform / storage buffers, texture / image handles) as plain data
//   WriteStageDescriptors turns StageResources into the descriptor-buffer bytes of that stage's set
//
// Per draw (graphics): ResolveProgram -> (Ready) vkCmdBindShadersEXT via BindProgramShaders -> per stage with a shader:
// FillC0Table into the stage's c[0] buffer, EmitStageDescriptors (ring allocation + descriptors + set offset), SetDefaultDynamicState once per
// command buffer then the NVN state setters, vkCmdDraw*. No Vulkan descriptor sets, pools or push descriptors are involved.

#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include "nvn_vk_objects.h"
#include "nvn_vk_problems.h"
#include "program/program_device.h"
#include "program/shader_manager.h"

namespace NvnVk::Shaders {

enum class WaitPolicy {
    Block, ///< wait for a shader that is not ready (exact rendering, one-off stall of ~35 ms per shader, p99 130 ms)
    Skip,  ///< report Pending: the draw is skipped (no stall; geometry missing for a few frames)
};

struct StageBinding {
    StageSlot stage{};
    VkShaderEXT shader{};                  ///< null: the program has no such stage
    const StageInterface* iface{};         ///< what the shader reads; valid while the ProgramPipelineState's keep_alive lives
    u64 constants_address{};               ///< device address of the program's static constants c[1] (0: none)
    u32 constants_size{};
    u64 program_hash{};                    ///< low 64 bits of the shader blob hash (problem reports, logs)
};

struct ProgramPipelineState {
    enum class Status { Ready, Pending, Failed };
    Status status{Status::Failed};
    std::string error;
    bool is_compute{};
    std::array<StageBinding, kStageSlotCount> stages{};
    u32 stage_mask{}; ///< bit per StageSlot present in the program
    /// Arguments of vkCmdBindShadersEXT(cmd, 5, bind_stages, bind_shaders) for graphics (null for absent stages).
    std::array<VkShaderStageFlagBits, kGraphicsStageSlotCount> bind_stages{
        VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
        VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
    std::array<VkShaderEXT, kGraphicsStageSlotCount> bind_shaders{};
    u32 vertex_input_mask{};
    std::shared_ptr<void> keep_alive; ///< owns the shader objects; hold it for as long as commands referencing them live
};

/// Record-time hint (nvnCommandBufferBindProgram): the program's stages are about to be drawn with.
void HintProgramBind(Program& program);

/// Resolves the shaders of `program` for the draw state in `inputs`. Never blocks with WaitPolicy::Skip (except for nothing);
/// with Block waits for every not-yet-ready stage variant (urgent priority). Failed: the program cannot render (error says why,
/// already logged).
class ShaderManager;
/// `manager`: the program backend's manager of `ctx` when the caller already holds it (the replay keeps one per Executor: saves the
/// backend mutex and a reference count round trip per draw); null = look it up.
[[nodiscard]] ProgramPipelineState ResolveProgram(Context& ctx, Program& program, const SpecInputs& inputs, WaitPolicy policy,
                                                  ShaderManager* manager = nullptr);

// ---------------------------------------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------------------------------------
struct BufferRange {
    u64 address{};    ///< NVNbufferAddress == Vulkan device address; 0 = nothing bound
    u32 size{};       ///< NVN bound size
    u32 readable{};   ///< bytes after `address` that are valid memory (end of the pool); >= size. 0 = same as size
};

/// NVN binding state of one stage, as set by nvnCommandBufferBindUniformBuffer / BindStorageBuffer / BindTexture / BindImage.
struct StageResources {
    std::array<BufferRange, kNumUserUbo> uniform{};  ///< NVN uniform buffer binding i <-> cbuf 3 + i
    std::array<BufferRange, kNumSsbo> storage{};
    std::array<u32, kNumTex> texture_handle{};        ///< NVNtextureHandle (texture id | sampler id << 20), 0 = unbound
    std::array<u32, kNumImg> image_handle{};
    u64 c0_address{};                                 ///< device address of this stage's c[0] block (kC0Size bytes)
    u32 c0_size{kC0Size};
    /// Bumped by the state tracker whenever a buffer range or texture/image handle of the stage really changes (not on a rebind of the
    /// same value): the draw path skips rebuilding the stage's descriptor set / specialisation lookups while they stay equal.
    u32 res_version{};  ///< any buffer / texture / image binding
    u32 tex_version{};  ///< texture and image handles only (shader specialisation, sampled texture preparation)
};

struct ResolvedTexture {
    VkImageView view{};
    VkSampler sampler{};
    VkImageLayout layout{VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    TexType type{TexType::Color2D}; ///< type of `view` (checked against the shader; a mismatch uses the fallback + error)
};

/// Bound texture/image pool lookup (backed by ResolveTextureHandle in nvn_vk_objects.h).
class ResourceResolver {
public:
    virtual ~ResourceResolver() = default;
    /// A sampled texture handle -> view + sampler. False when the slot is empty.
    virtual bool Texture(StageSlot stage, u32 handle, ResolvedTexture& out) = 0;
    /// Same, for a shader that samples the slot as `wanted`. Maxwell samples a plain 2D texture through an array
    /// instruction (layer 0) and an array texture through a non-array one (layer 0): resolvers adapt the view type when
    /// they can, otherwise `out.type` keeps the real type and the caller reports the mismatch.
    virtual bool TextureAs(StageSlot stage, u32 handle, TexType wanted, ResolvedTexture& out) {
        (void)wanted;
        return Texture(stage, handle, out);
    }
    /// A storage image handle -> view. False when empty.
    virtual bool Image(StageSlot stage, u32 handle, VkImageView& out) = 0;
};

/// A nearest/clamp sampler for texel-fetch handles whose sampler id is empty (TLD/TLDS read the texture only).
[[nodiscard]] VkSampler FallbackSampler(ProgramDevice& device);

/// The NVN handle behind a texture binding of the interface: the texture handle of its slot, or the image handle of its slot for a
/// texture instruction on an image handle (StageInterface::Tex::from_image_table).
[[nodiscard]] inline u32 TextureHandleOf(const StageInterface::Tex& tex, const StageResources& resources) {
    return tex.from_image_table ? resources.image_handle[tex.slot] : resources.texture_handle[tex.slot];
}

/// Zeroes `c0` (kC0Size bytes) and writes the storage-buffer table entries of `resources.storage` for `stage`
/// ({addr lo, addr hi, size}); compute also gets the uniform buffer table (kC0ComputeUboTableBase) from `resources.uniform`. The base
/// vertex / base instance / draw id words are not needed (builtins).
void FillC0Table(std::span<u8> c0, StageSlot stage, const StageResources& resources);

struct DescriptorWriteResult {
    static constexpr u32 kMaxProblems = 24;
    bool ok{true};
    u32 fallbacks{};      ///< bindings that had no usable resource and got a dummy
    u32 writes{};         ///< descriptors written (vkGetDescriptorEXT calls)
    u64 ring_offset{~0ull}; ///< EmitStageDescriptors: offset of the set in the descriptor ring (~0 = none allocated)
    u32 problem_count{};  ///< valid entries of `problem` (more are dropped: the first kMaxProblems matter)
    std::array<Problems::Item, kMaxProblems> problem{};
    void AddProblem(Problems::Kind kind, u32 index, u32 a = 0, u32 b = 0) {
        if (problem_count < kMaxProblems) {
            problem[problem_count++] = {kind, 0, static_cast<u16>(index), a, b};
        }
    }
};

/// Writes the descriptors `binding.iface` reads (UBOs: c[0] from resources.c0_address, c[1] from the program's constants,
/// c[3+] from resources.uniform; SSBOs; textures through `resolver`; images) into `set_memory` (ProgramDevice::set_size bytes of
/// descriptor-buffer memory). Missing / mismatching resources get defined dummies so the draw stays valid.
DescriptorWriteResult WriteStageDescriptors(ProgramDevice& device, const StageBinding& binding,
                                            const StageResources& resources, ResourceResolver& resolver, u8* set_memory);

/// Ring allocation + WriteStageDescriptors + vkCmdSetDescriptorBufferOffsetsEXT for `binding.stage` (set index = stage; compute:
/// set 0). Requires BindDescriptorBuffer(cmd) earlier in the command buffer. `retire_value` as in DescriptorRing::Allocate.
DescriptorWriteResult EmitStageDescriptors(ProgramDevice& device, VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                                           const StageBinding& binding, const StageResources& resources,
                                           ResourceResolver& resolver, u64 retire_value);

/// vkCmdSetDescriptorBufferOffsetsEXT of one stage's set (what EmitStageDescriptors does after writing): selects an existing set of the ring.
void SetStageDescriptorOffset(ProgramDevice& device, VkCommandBuffer cmd, VkPipelineBindPoint bind_point, StageSlot stage, u64 ring_offset);

/// vkCmdBindDescriptorBuffersEXT for the descriptor ring: once per command buffer, before any EmitStageDescriptors.
void BindDescriptorBuffer(ProgramDevice& device, VkCommandBuffer cmd);

/// vkCmdBindShadersEXT for all five graphics stages (or the compute shader).
void BindProgramShaders(ProgramDevice& device, VkCommandBuffer cmd, const ProgramPipelineState& state);

/// Every dynamic state VK_EXT_shader_object draws require, set to the NVN defaults (triangle list, fill, no cull, CCW, no depth /
/// stencil / blend, full write masks, 1 sample, no vertex buffers declared). `vertex_input_mask` declares the generic attributes
/// the vertex shader loads as location i = float4 from binding 0 (the draw path replaces this with the NVN vertex state).
void SetDefaultDynamicState(ProgramDevice& device, VkCommandBuffer cmd, u32 color_attachment_count, u32 vertex_input_mask);

} // namespace NvnVk::Shaders
