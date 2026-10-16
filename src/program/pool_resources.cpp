// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/pool_resources.h"

namespace NvnVk::Shaders {

TexType TexTypeFromView(VkImageViewType type) {
    switch (type) {
    case VK_IMAGE_VIEW_TYPE_1D: return TexType::Color1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return TexType::ColorArray1D;
    case VK_IMAGE_VIEW_TYPE_2D: return TexType::Color2D;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return TexType::ColorArray2D;
    case VK_IMAGE_VIEW_TYPE_3D: return TexType::Color3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return TexType::ColorCube;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return TexType::ColorArrayCube;
    default: return TexType::Color2D;
    }
}

bool FormatIsInteger(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT:
    case VK_FORMAT_B8G8R8_UINT: case VK_FORMAT_B8G8R8_SINT:
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
    case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_SINT_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
    case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_SINT:
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_S8_UINT:
        return true;
    default:
        return false;
    }
}

namespace {

/// Fills `out` from slot `id` of the pool (pool mutex held by the caller).
void FillPooled(TexturePool& pool, u32 id, PooledTexture& out) {
    out = PooledTexture{};
    if (id >= pool.entries.size()) {
        return;
    }
    const TexturePool::Entry& e = pool.entries[id];
    std::shared_ptr<Texture> tex = e.texture.lock();
    if (!tex || !e.vk_view) {
        return;
    }
    out.valid = true;
    out.view = e.vk_view;
    out.texture = tex;
    out.raw = tex.get();
    out.params = e.view;
    out.type = TexTypeFromView(e.view.type);
    out.integer = FormatIsInteger(e.view.format);
}

/// The pooled texture behind `handle` (null for handle 0 / empty slots). `scratch` backs the result when there is no cache.
const PooledTexture* LookupEntry(const PoolBindings& pools, u32 handle, PooledTexture& scratch) {
    if (!pools.textures || handle == 0) {
        return nullptr;
    }
    if (pools.cache) {
        return pools.cache->Texture(*pools.textures, handle);
    }
    const u32 tex_id = handle & kHandleTextureMask;
    std::scoped_lock lock{pools.textures->mutex};
    FillPooled(*pools.textures, tex_id, scratch);
    return scratch.valid ? &scratch : nullptr;
}

} // namespace

const PooledTexture* PoolCache::Texture(TexturePool& pool, u32 handle) {
    const u32 id = handle & kHandleTextureMask;
    TexSlot& slot = tex_[id & (kSlots - 1)];
    const u64 epoch = pool.epoch.load(std::memory_order_acquire);
    if (slot.id != id || slot.pool != &pool || slot.epoch != epoch) {
        // the epoch is read before the slot content: a registration racing with the fill leaves a stale epoch in the slot => refilled next time
        std::scoped_lock lock{pool.mutex};
        FillPooled(pool, id, slot.value);
        slot.id = id;
        slot.pool = &pool;
        slot.epoch = epoch;
    }
    return slot.value.valid && !slot.value.texture.expired() ? &slot.value : nullptr;
}

VkSampler PoolCache::Sampler(SamplerPool& pool, u32 smp_id) {
    SmpSlot& slot = smp_[smp_id & (kSlots - 1)];
    const u64 epoch = pool.epoch.load(std::memory_order_acquire);
    if (slot.id != smp_id || slot.pool != &pool || slot.epoch != epoch) {
        std::scoped_lock lock{pool.mutex};
        slot.sampler = smp_id < pool.entries.size() && pool.entries[smp_id] ? pool.entries[smp_id]->sampler : VkSampler{};
        slot.id = smp_id;
        slot.pool = &pool;
        slot.epoch = epoch;
    }
    return slot.sampler;
}

TextureAnswer PoolTextureQuery::Describe(u32 handle) const {
    PooledTexture scratch;
    const PooledTexture* e = LookupEntry(pools_, handle, scratch);
    return e ? TextureAnswer{true, e->type, e->integer} : TextureAnswer{false, {}, false};
}

TextureAnswer PoolTextureQuery::SampledTexture(StageSlot stage, u32 slot) {
    return slot < kNumTex ? Describe(resources_[static_cast<u32>(stage)].texture_handle[slot]) : TextureAnswer{};
}

TextureAnswer PoolTextureQuery::StorageImage(StageSlot stage, u32 slot) {
    return slot < kNumImg ? Describe(resources_[static_cast<u32>(stage)].image_handle[slot]) : TextureAnswer{};
}

bool PoolResolver::Texture(StageSlot, u32 handle, ResolvedTexture& out) {
    PooledTexture scratch;
    const PooledTexture* e = LookupEntry(pools_, handle, scratch);
    if (!e) {
        return false;
    }
    std::shared_ptr<NvnVk::Texture> locked;
    const NvnVk::Texture* tex;
    if (pools_.pin_serial != 0 && e->pinned_by == pools_.pin_serial && e->raw) {
        tex = e->raw; // pinned by this submission's keep_ list (PoolCache::Texture already checked that the entry is current)
    } else {
        locked = e->texture.lock();
        if (!locked) {
            return false;
        }
        tex = locked.get();
    }
    out.view = e->view;
    out.type = e->type;
    out.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // a depth buffer sampled while it is also the (read-only) depth attachment of the pass is in that layout
    if (tex->layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        out.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    }
    out.sampler = VK_NULL_HANDLE;
    if (pools_.samplers) {
        const u32 smp_id = (handle >> kHandleSamplerShift) & 0xFFF;
        if (pools_.cache) {
            out.sampler = pools_.cache->Sampler(*pools_.samplers, smp_id);
        } else {
            std::scoped_lock lock{pools_.samplers->mutex};
            if (smp_id < pools_.samplers->entries.size() && pools_.samplers->entries[smp_id]) {
                out.sampler = pools_.samplers->entries[smp_id]->sampler;
            }
        }
    }
    if (!out.sampler) {
        out.sampler = FallbackSampler(device_); // texel fetch handles carry no sampler
    }
    return out.sampler != VK_NULL_HANDLE;
}

bool PoolResolver::TextureAs(StageSlot stage, u32 handle, TexType wanted, ResolvedTexture& out) {
    if (!Texture(stage, handle, out) || out.type == wanted) {
        return out.view != VK_NULL_HANDLE;
    }
    // adapt dimensionality the way Eden's ImageView does for one TIC type (vk_texture_cache.cpp: a 1D/2D TIC gets the plain and the
    // array view, a cube TIC the cube and the cube-array view): 2D <-> 2D array, 1D <-> 1D array (one layer, the layer coordinate is
    // clamped to it), cube <-> cube array (the first cube / all whole cubes). Other pairs (cube instruction on a 2D TIC ...) have no
    // view in Eden either: the caller binds its zero fallback, which reads like Eden's null descriptor (all zeros).
    PooledTexture scratch;
    const PooledTexture* e = LookupEntry(pools_, handle, scratch);
    const std::shared_ptr<NvnVk::Texture> tex = e ? e->texture.lock() : nullptr;
    if (!tex) {
        return true;
    }
    ViewParams p = e->params;
    if (wanted == TexType::ColorArray2D && out.type == TexType::Color2D) {
        p.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    } else if (wanted == TexType::Color2D && out.type == TexType::ColorArray2D) {
        p.type = VK_IMAGE_VIEW_TYPE_2D;
        p.layer_count = 1;
    } else if (wanted == TexType::ColorArray1D && out.type == TexType::Color1D) {
        p.type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    } else if (wanted == TexType::Color1D && out.type == TexType::ColorArray1D) {
        p.type = VK_IMAGE_VIEW_TYPE_1D;
        p.layer_count = 1;
    } else if (wanted == TexType::ColorArrayCube && out.type == TexType::ColorCube && p.layer_count >= 6) {
        p.type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        p.layer_count -= p.layer_count % 6;
    } else if (wanted == TexType::ColorCube && out.type == TexType::ColorArrayCube && p.layer_count >= 6) {
        p.type = VK_IMAGE_VIEW_TYPE_CUBE;
        p.layer_count = 6;
    } else {
        return true; // not adaptable: the caller reports the mismatch and uses its fallback
    }
    if (VkImageView v = tex->GetView(p)) {
        out.view = v;
        out.type = wanted;
    }
    return true;
}

bool PoolResolver::Image(StageSlot, u32 handle, VkImageView& out) {
    PooledTexture scratch;
    const PooledTexture* e = LookupEntry(pools_, handle, scratch);
    out = e ? e->view : VkImageView{};
    return e != nullptr;
}

} // namespace NvnVk::Shaders
