// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// TextureQuery / ResourceResolver backed by the NVN texture and sampler pools bound with nvnCommandBufferSetTexturePool /
// SetSamplerPool (TexturePool::Entry carries the texture, its view parameters and the VkImageView). These are the adapters the
// draw path plugs into SpecInputs and EmitStageDescriptors.

#pragma once

#include <array>

#include "nvn_vk_objects.h"
#include "program/program_interface.h"

namespace NvnVk::Shaders {

/// TexType of a VkImageViewType (cube views of 6 layers are ColorCube, cube arrays ColorArrayCube).
[[nodiscard]] TexType TexTypeFromView(VkImageViewType type);
/// True for UINT/SINT formats: the sampled type of the descriptor is an integer type.
[[nodiscard]] bool FormatIsInteger(VkFormat format);

/// A texture pool slot resolved for the draw path (what PoolCache remembers per handle).
struct PooledTexture {
    bool valid{};          ///< the slot names a live texture with a view
    TexType type{};
    bool integer{};
    VkImageView view{};
    std::weak_ptr<NvnVk::Texture> texture; ///< the pool does not own textures; locked by the user (an expired texture counts as no texture)
    ViewParams params;
    /// Raw pointer of `texture` taken when the entry was filled, valid to dereference only while `pinned_by` equals the serial of the
    /// running Executor (its keep_ list holds a reference): the replay then needs no weak_ptr::lock (two atomic operations) per use.
    NvnVk::Texture* raw{};
    mutable u64 pinned_by{};
};

/// Direct-mapped memory of pool lookups (used by the replay under Context::submit_mutex only): the draws resolve the same few hundred
/// texture / sampler ids again and again (specialisation query, sampled-texture preparation, descriptor writes: three lookups per
/// texture and draw, each with a pool mutex, a weak_ptr::lock and copies of the view parameters). An entry is valid while the
/// pool's change counter (TexturePool::epoch / SamplerPool::epoch, bumped by every registration) is the one it was filled under;
/// it holds the texture weakly, so a finalized texture is never kept alive and counts as unbound.
class PoolCache {
public:
    /// null: handle 0 / id out of range / no live texture. Valid until the next call.
    const PooledTexture* Texture(TexturePool& pool, u32 handle);
    /// The VkSampler of sampler id `smp_id`, null when the slot is empty.
    VkSampler Sampler(SamplerPool& pool, u32 smp_id);

private:
    static constexpr std::size_t kSlots = 512; // power of two
    struct TexSlot {
        u32 id{~0u};
        u64 epoch{};
        const TexturePool* pool{};
        PooledTexture value;
    };
    struct SmpSlot {
        u32 id{~0u};
        u64 epoch{};
        const SamplerPool* pool{};
        VkSampler sampler{};
    };
    std::array<TexSlot, kSlots> tex_{};
    std::array<SmpSlot, kSlots> smp_{};
};

struct PoolBindings {
    TexturePool* textures{};
    SamplerPool* samplers{}; ///< may be null (texel fetch only)
    PoolCache* cache{};      ///< optional: per-submission lookup memory
    u64 pin_serial{};        ///< Executor::serial_ (0 = none): entries with PooledTexture::pinned_by == pin_serial need no lock
};

/// Describes the texture/image behind a stage's slot for specialisation: the draw path keeps `resources` current while it
/// processes BindTexture/BindImage and hands this to SpecInputs::textures.
class PoolTextureQuery final : public TextureQuery {
public:
    PoolTextureQuery(PoolBindings pools, const std::array<StageResources, kStageSlotCount>& resources)
        : pools_{pools}, resources_{resources} {}
    TextureAnswer SampledTexture(StageSlot stage, u32 slot) override;
    TextureAnswer StorageImage(StageSlot stage, u32 slot) override;

private:
    TextureAnswer Describe(u32 handle) const;
    PoolBindings pools_;
    const std::array<StageResources, kStageSlotCount>& resources_;
};

class PoolResolver final : public ResourceResolver {
public:
    PoolResolver(ProgramDevice& device, PoolBindings pools) : device_{device}, pools_{pools} {}
    bool Texture(StageSlot stage, u32 handle, ResolvedTexture& out) override;
    bool TextureAs(StageSlot stage, u32 handle, TexType wanted, ResolvedTexture& out) override;
    bool Image(StageSlot stage, u32 handle, VkImageView& out) override;

private:
    ProgramDevice& device_;
    PoolBindings pools_;
};

} // namespace NvnVk::Shaders
