// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Texture builder / texture / texture view / sampler / descriptor pool entry points.

#include <atomic>

#include "api/nvn_vk_api_common.h"
#include "nvn_vk_barrier_stats.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_nvrm.h"

namespace NvnVk::Api {

namespace {

using TB = Guest::TextureBuilderData;

TextureParams ParamsFromBuilder(const TB& b) {
    TextureParams p;
    p.target = b.target;
    p.format = b.format;
    p.width = b.width;
    p.height = b.height;
    p.depth = b.depth;
    p.levels = b.levels;
    p.samples = b.samples;
    p.flags = b.flags;
    p.ds_mode = b.ds_mode;
    p.stride = b.stride;
    p.has_packaged_layout = b.has_packaged_layout;
    std::memcpy(p.packaged_layout, b.packaged_layout, sizeof(p.packaged_layout));
    std::memcpy(p.swizzle, b.swizzle, 4);
    return p;
}

std::shared_ptr<Texture> Tex(std::uint64_t addr, const char* fn) {
    return Need(RT().textures, addr, fn, "texture");
}

} // namespace

// ---- TextureBuilder --------------------------------------------------------------------------------

void nvnTextureBuilderSetDefaults(std::uint64_t builder) {
    if (auto b = SD<TB>(builder, __func__)) {
        b->width = b->height = b->depth = 1;
        b->levels = 1;
        b->target = static_cast<u32>(Nvn::TextureTarget::_2D);
        b->swizzle[0] = static_cast<u8>(Nvn::TextureSwizzle::R);
        b->swizzle[1] = static_cast<u8>(Nvn::TextureSwizzle::G);
        b->swizzle[2] = static_cast<u8>(Nvn::TextureSwizzle::B);
        b->swizzle[3] = static_cast<u8>(Nvn::TextureSwizzle::A);
    }
}

#define TB_SET(fn, field, type)                                                                     \
    void fn(std::uint64_t builder, type value) {                                                    \
        if (auto b = S<TB>(builder, #fn)) b->field = value;                                       \
    }
#define TB_GET(fn, field, type)                                                                     \
    type fn(std::uint64_t builder) {                                                                \
        const auto b = S<TB>(builder, #fn);                                                        \
        return b ? static_cast<type>(b->field) : static_cast<type>(0);                              \
    }
TB_SET(nvnTextureBuilderSetWidth, width, std::int32_t)
TB_SET(nvnTextureBuilderSetHeight, height, std::int32_t)
TB_SET(nvnTextureBuilderSetDepth, depth, std::int32_t)
TB_SET(nvnTextureBuilderSetLevels, levels, std::int32_t)
TB_SET(nvnTextureBuilderSetSamples, samples, std::int32_t)
TB_SET(nvnTextureBuilderSetTarget, target, std::uint32_t)
TB_SET(nvnTextureBuilderSetFormat, format, std::uint32_t)
TB_SET(nvnTextureBuilderSetFlags, flags, std::int32_t)
TB_SET(nvnTextureBuilderSetDepthStencilMode, ds_mode, std::uint32_t)
TB_SET(nvnTextureBuilderSetStride, stride, std::int64_t)
TB_SET(nvnTextureBuilderSetGLTextureName, gl_name, std::uint32_t)
TB_SET(nvnTextureBuilderSetPackagedTextureData, packaged_data, std::uint64_t)
TB_GET(nvnTextureBuilderGetDevice, device, std::uint64_t)
TB_GET(nvnTextureBuilderGetWidth, width, std::int32_t)
TB_GET(nvnTextureBuilderGetHeight, height, std::int32_t)
TB_GET(nvnTextureBuilderGetDepth, depth, std::int32_t)
TB_GET(nvnTextureBuilderGetLevels, levels, std::int32_t)
TB_GET(nvnTextureBuilderGetSamples, samples, std::int32_t)
TB_GET(nvnTextureBuilderGetTarget, target, std::uint32_t)
TB_GET(nvnTextureBuilderGetFormat, format, std::uint32_t)
TB_GET(nvnTextureBuilderGetFlags, flags, std::uint32_t)
TB_GET(nvnTextureBuilderGetDepthStencilMode, ds_mode, std::uint32_t)
TB_GET(nvnTextureBuilderGetStride, stride, std::int64_t)
TB_GET(nvnTextureBuilderGetGLTextureName, gl_name, std::uint32_t)
TB_GET(nvnTextureBuilderGetPackagedTextureData, packaged_data, std::uint64_t)
TB_GET(nvnTextureBuilderGetMemoryPool, pool, std::uint64_t)
TB_GET(nvnTextureBuilderGetMemoryOffset, offset, std::int64_t)
#undef TB_SET
#undef TB_GET

void nvnTextureBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    if (auto b = SDev<TB>(builder, __func__)) b->device = device;
}

void nvnTextureBuilderSetSize1D(std::uint64_t builder, std::int32_t width) {
    if (auto b = S<TB>(builder, __func__)) {
        b->width = width;
        b->height = 1;
        b->depth = 1;
    }
}

void nvnTextureBuilderSetSize2D(std::uint64_t builder, std::int32_t width, std::int32_t height) {
    if (auto b = S<TB>(builder, __func__)) {
        b->width = width;
        b->height = height;
        b->depth = 1;
    }
}

void nvnTextureBuilderSetSize3D(std::uint64_t builder, std::int32_t width, std::int32_t height, std::int32_t depth) {
    if (auto b = S<TB>(builder, __func__)) {
        b->width = width;
        b->height = height;
        b->depth = depth;
    }
}

void nvnTextureBuilderSetStorage(std::uint64_t builder, std::uint64_t pool, std::int64_t offset) {
    if (auto b = S<TB>(builder, __func__)) {
        b->pool = pool;
        b->offset = offset;
    }
}

void nvnTextureBuilderSetSwizzle(std::uint64_t builder, std::uint32_t r, std::uint32_t g, std::uint32_t bl, std::uint32_t a) {
    if (auto b = S<TB>(builder, __func__)) {
        b->swizzle[0] = static_cast<u8>(r);
        b->swizzle[1] = static_cast<u8>(g);
        b->swizzle[2] = static_cast<u8>(bl);
        b->swizzle[3] = static_cast<u8>(a);
    }
}

void nvnTextureBuilderGetSwizzle(std::uint64_t builder, std::uint64_t r, std::uint64_t g, std::uint64_t bl, std::uint64_t a) {
    if (const auto b = S<TB>(builder, __func__)) {
        StoreOut<u32>(r, b->swizzle[0], __func__);
        StoreOut<u32>(g, b->swizzle[1], __func__);
        StoreOut<u32>(bl, b->swizzle[2], __func__);
        StoreOut<u32>(a, b->swizzle[3], __func__);
    }
}

void nvnTextureBuilderSetPackagedTextureLayout(std::uint64_t builder, std::uint64_t layout) {
    auto b = S<TB>(builder, __func__);
    const auto* l = G<Nvn::PackagedTextureLayout>(layout, __func__);
    if (b && l) {
        std::memcpy(b->packaged_layout, l->layout, sizeof(b->packaged_layout));
        b->has_packaged_layout = true;
    }
}

bool nvnTextureBuilderGetPackagedTextureLayout(std::uint64_t builder, std::uint64_t layout) {
    const auto b = S<TB>(builder, __func__);
    auto* l = G<Nvn::PackagedTextureLayout>(layout, __func__);
    if (!b || !l || !b->has_packaged_layout) {
        return false;
    }
    std::memcpy(l->layout, b->packaged_layout, sizeof(b->packaged_layout));
    return true;
}

std::uint64_t nvnTextureBuilderGetStorageSize(std::uint64_t builder) {
    const auto b = S<TB>(builder, __func__);
    if (!b) {
        return 0;
    }
    return Texture::QueryStorage(ParamsFromBuilder(*b)).size;
}

std::uint64_t nvnTextureBuilderGetStorageAlignment(std::uint64_t builder) {
    const auto b = S<TB>(builder, __func__);
    if (!b) {
        return 0;
    }
    return Texture::QueryStorage(ParamsFromBuilder(*b)).alignment;
}

// ---- Texture ---------------------------------------------------------------------------------------

bool nvnTextureInitialize(std::uint64_t texture, std::uint64_t builder) {
    Context* ctx = Ctx(__func__);
    const auto b = S<TB>(builder, __func__);
    if (!ctx || !b) {
        return false;
    }
    auto pool = Need(RT().pools, b->pool, __func__, "memory pool");
    if (!pool) {
        return false;
    }
    auto tex = Texture::Create(*ctx, ParamsFromBuilder(*b), std::move(pool), b->offset);
    if (!tex) {
        return false;
    }
    RT().textures.Insert(texture, std::move(tex));
    return true;
}

void nvnTextureFinalize(std::uint64_t texture) {
    RT().textures.Erase(texture);
}

#define TEX_GET(fn, expr, type)                                                                     \
    type fn(std::uint64_t texture) {                                                                \
        auto t = Tex(texture, #fn);                                                                 \
        return t ? static_cast<type>(expr) : static_cast<type>(0);                                  \
    }
TEX_GET(nvnTextureGetWidth, t->params.width, std::int32_t)
TEX_GET(nvnTextureGetHeight, t->params.height, std::int32_t)
TEX_GET(nvnTextureGetDepth, t->params.depth, std::int32_t)
TEX_GET(nvnTextureGetLevels, t->levels, std::int32_t)
TEX_GET(nvnTextureGetSamples, t->params.samples, std::int32_t)
TEX_GET(nvnTextureGetTarget, t->params.target, std::uint32_t)
TEX_GET(nvnTextureGetFormat, t->params.format, std::uint32_t)
TEX_GET(nvnTextureGetFlags, t->params.flags, std::uint32_t)
TEX_GET(nvnTextureGetDepthStencilMode, t->params.ds_mode, std::uint32_t)
TEX_GET(nvnTextureGetStride, t->params.stride, std::int64_t)
TEX_GET(nvnTextureGetMemoryOffset, t->pool_offset, std::int64_t)
TEX_GET(nvnTextureGetMemoryPool, t->pool->object_addr, std::uint64_t)
TEX_GET(nvnTextureGetTextureAddress, t->Address(), std::uint64_t)
TEX_GET(nvnTextureGetStorageSize, t->storage_size, std::int32_t)
#undef TEX_GET

void nvnTextureGetSwizzle(std::uint64_t texture, std::uint64_t r, std::uint64_t g, std::uint64_t b, std::uint64_t a) {
    if (auto t = Tex(texture, __func__)) {
        StoreOut<u32>(r, t->params.swizzle[0], __func__);
        StoreOut<u32>(g, t->params.swizzle[1], __func__);
        StoreOut<u32>(b, t->params.swizzle[2], __func__);
        StoreOut<u32>(a, t->params.swizzle[3], __func__);
    }
}

bool nvnTextureCompare(std::uint64_t t1, std::uint64_t t2) {
    auto a = Tex(t1, __func__);
    auto b = Tex(t2, __func__);
    if (!a || !b) {
        return false;
    }
    return a == b || (a->Address() == b->Address() && a->params.format == b->params.format &&
                      a->params.target == b->params.target && a->width == b->width && a->height == b->height &&
                      a->levels == b->levels);
}

// ---- Vendor interop (NVX): the texture as a platform surface ---------------------------------------

/// Media libraries ask for the NvRmSurface of a texture and program the guest's video engines (decoder output, image
/// compositor) to write frames straight into its storage: the pool memory, through the pool's platform memory handle. The
/// layer's part: describe the surface exactly like the driver (block-linear geometry of texture_layout.h, colour-format code,
/// handle + offset), and treat the pool memory as authoritative from now on: the engine writes arrive as host writes
/// (Host::CreateNvRmMemHandle), so the texture backing re-uploads the frame at the next draw that samples it.
void nvnTextureGetNvRmSurfaceNVX(std::uint64_t texture, std::uint64_t, std::uint64_t surface) {
    auto* out = G<NvRm::Surface>(surface, __func__);
    if (!out) {
        return;
    }
    *out = NvRm::Surface{};
    auto t = Tex(texture, __func__);
    if (!t || !t->pool) {
        return;
    }
    *out = NvRm::DescribeTexture(Texture::LayoutParams(t->params), t->pool->NvRmHandle(), static_cast<u64>(t->pool_offset));
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        NVNVK_LOG_INFO("%s: texture 0x%llx %ux%u format 0x%x -> handle %u offset 0x%x layout %u pitch %u block height 2^%u "
                       "size 0x%llx colour format 0x%llx%s",
                       __func__, static_cast<unsigned long long>(texture), out->width, out->height, t->params.format,
                       out->mem_handle, out->offset, out->layout, out->pitch, out->block_height_log2,
                       static_cast<unsigned long long>(out->size), static_cast<unsigned long long>(out->color_format),
                       t->pool->kind == MemoryPool::Kind::Imported ? "" : " (pool not host-imported: engine writes do NOT reach the image)");
    }
    if (Context* ctx = RT().Ctx()) {
        // Like nvnTextureFlushTexels: the pool memory is the content from now on, also for a texture the GPU wrote before.
        RT().texture_backing->UploadFromPool(*ctx, *t, nullptr, nullptr);
    }
}

// ---- Texel access (CPU <-> texture, synchronous) ---------------------------------------------------

namespace {

/// Shared body of nvnTexture{Read,Write}Texels[Strided].
void TransferTexels(const char* fn, std::uint64_t texture, std::uint64_t view, std::uint64_t region, std::uint64_t data,
                    s64 row_stride, s64 image_stride, bool write) {
    Context* ctx = Ctx(fn);
    auto tex = Tex(texture, fn);
    if (!ctx || !tex) {
        return;
    }
    if (tex->format.needs_decode) {
        ReportNotImplementedFeature(fn, "texel access on an ASTC/BC texture without native device support");
        return;
    }
    RegionRef rref;
    if (region) {
        const auto* r = G<Nvn::CopyRegion>(region, fn);
        if (!r) return;
        rref.whole = false;
        rref.region = *r;
    }
    std::optional<Guest::TextureViewData> vd;
    if (view) {
        if (const auto* v = S<Guest::TextureViewData>(view, fn)) vd = *v;
    }
    Copy::ResolvedRegion rr;
    if (!Copy::ResolveRegion(*tex, vd, rref, rr)) {
        return;
    }
    if (!Copy::BufferOffsetAligned(*tex, 0)) {
        return;
    }
    const u64 size = Copy::LinearByteSize(*tex, rr, row_stride, image_stride);
    u8* guest = Mem().HostPtr(data, size);
    if (!guest) {
        NVNVK_LOG_ERROR("%s: guest data range 0x%llx+0x%llx is not mapped", fn, static_cast<unsigned long long>(data),
                        static_cast<unsigned long long>(size));
        return;
    }
    HostBuffer staging = ctx->CreateHostBuffer(size, !write);
    if (!staging.buffer) {
        return;
    }
    if (write) {
        std::memcpy(staging.mapped, guest, size);
        ctx->FlushHostBuffer(staging);
        RT().texture_backing->MarkGpuWritten(*tex); // the image is authoritative from now on (not the pool texels)
    }
    const VkImageAspectFlags aspect = Copy::CopyAspect(*tex, vd);
    const VkBufferImageCopy copy = Copy::MakeBufferImageCopy(*tex, 0, row_stride, image_stride, rr, aspect);
    ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
        FullMemoryBarrier(cmd);
        if (write) {
            TransitionTexture(cmd, *tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            vkCmdCopyBufferToImage(cmd, staging.buffer, tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        } else {
            TransitionTexture(cmd, *tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            vkCmdCopyImageToBuffer(cmd, tex->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &copy);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            NoteBarrier(dep);
            vkCmdPipelineBarrier2(cmd, &dep);
        }
    });
    if (!write) {
        ctx->InvalidateHostBuffer(staging);
        std::memcpy(guest, staging.mapped, size);
    }
    ctx->DestroyHostBuffer(staging);
}

} // namespace

void nvnTextureWriteTexels(std::uint64_t texture, std::uint64_t view, std::uint64_t region, std::uint64_t data) {
    TransferTexels(__func__, texture, view, region, data, 0, 0, true);
}

void nvnTextureWriteTexelsStrided(std::uint64_t texture, std::uint64_t view, std::uint64_t region, std::uint64_t data,
                                  std::int64_t row_stride, std::int64_t image_stride) {
    TransferTexels(__func__, texture, view, region, data, row_stride, image_stride, true);
}

void nvnTextureReadTexels(std::uint64_t texture, std::uint64_t view, std::uint64_t region, std::uint64_t data) {
    TransferTexels(__func__, texture, view, region, data, 0, 0, false);
}

void nvnTextureReadTexelsStrided(std::uint64_t texture, std::uint64_t view, std::uint64_t region, std::uint64_t data,
                                 std::int64_t row_stride, std::int64_t image_stride) {
    TransferTexels(__func__, texture, view, region, data, row_stride, image_stride, false);
}

namespace {
void BackingCall(const char* fn, std::uint64_t texture, std::uint64_t view, std::uint64_t region, bool upload) {
    Context* ctx = Ctx(fn);
    auto tex = Tex(texture, fn);
    if (!ctx || !tex) return;
    const Guest::TextureViewData* v = view ? S<Guest::TextureViewData>(view, fn) : nullptr;
    const Nvn::CopyRegion* r = region ? G<Nvn::CopyRegion>(region, fn) : nullptr;
    TextureBacking& backing = *RT().texture_backing;
    if (upload) {
        backing.UploadFromPool(*ctx, *tex, v, r);
    } else {
        backing.DownloadToPool(*ctx, *tex, v, r);
    }
}
} // namespace

void nvnTextureFlushTexels(std::uint64_t texture, std::uint64_t view, std::uint64_t region) { // @note: not yet: forwards to the installed TextureBacking; the default fails loudly (block-linear upload is milestone 2)
    BackingCall(__func__, texture, view, region, true);
}

void nvnTextureInvalidateTexels(std::uint64_t texture, std::uint64_t view, std::uint64_t region) { // @note: not yet: forwards to the installed TextureBacking; the default fails loudly (block-linear download is milestone 2)
    BackingCall(__func__, texture, view, region, false);
}

// ---- TextureView -----------------------------------------------------------------------------------

namespace {
using TV = Guest::TextureViewData;
}

void nvnTextureViewSetDefaults(std::uint64_t view) {
    if (auto* v = SD<TV>(view, __func__)) {
        *v = {};
    }
}

void nvnTextureViewSetLevels(std::uint64_t view, std::int32_t base, std::int32_t count) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::Levels;
        v->base_level = base;
        v->num_levels = count;
    }
}

void nvnTextureViewSetLayers(std::uint64_t view, std::int32_t min_layer, std::int32_t count) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::Layers;
        v->min_layer = min_layer;
        v->num_layers = count;
    }
}

void nvnTextureViewSetFormat(std::uint64_t view, std::uint32_t format) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::Format;
        v->format = format;
    }
}

void nvnTextureViewSetTarget(std::uint64_t view, std::uint32_t target) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::Target;
        v->target = target;
    }
}

void nvnTextureViewSetSwizzle(std::uint64_t view, std::uint32_t r, std::uint32_t g, std::uint32_t b, std::uint32_t a) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::Swizzle;
        v->swizzle[0] = static_cast<u8>(r);
        v->swizzle[1] = static_cast<u8>(g);
        v->swizzle[2] = static_cast<u8>(b);
        v->swizzle[3] = static_cast<u8>(a);
    }
}

void nvnTextureViewSetDepthStencilMode(std::uint64_t view, std::uint32_t mode) {
    if (auto* v = S<TV>(view, __func__)) {
        v->set_mask |= Guest::ViewSet::DsMode;
        v->ds_mode = mode;
    }
}

bool nvnTextureViewGetLevels(std::uint64_t view, std::uint64_t base, std::uint64_t count) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::Levels)) return false;
    StoreOut<s32>(base, v->base_level, __func__);
    StoreOut<s32>(count, v->num_levels, __func__);
    return true;
}

bool nvnTextureViewGetLayers(std::uint64_t view, std::uint64_t min_layer, std::uint64_t count) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::Layers)) return false;
    StoreOut<s32>(min_layer, v->min_layer, __func__);
    StoreOut<s32>(count, v->num_layers, __func__);
    return true;
}

bool nvnTextureViewGetFormat(std::uint64_t view, std::uint64_t format) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::Format)) return false;
    StoreOut<u32>(format, v->format, __func__);
    return true;
}

bool nvnTextureViewGetTarget(std::uint64_t view, std::uint64_t target) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::Target)) return false;
    StoreOut<u32>(target, v->target, __func__);
    return true;
}

bool nvnTextureViewGetSwizzle(std::uint64_t view, std::uint64_t r, std::uint64_t g, std::uint64_t b, std::uint64_t a) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::Swizzle)) return false;
    StoreOut<u32>(r, v->swizzle[0], __func__);
    StoreOut<u32>(g, v->swizzle[1], __func__);
    StoreOut<u32>(b, v->swizzle[2], __func__);
    StoreOut<u32>(a, v->swizzle[3], __func__);
    return true;
}

bool nvnTextureViewGetDepthStencilMode(std::uint64_t view, std::uint64_t mode) {
    const auto* v = S<TV>(view, __func__);
    if (!v || !(v->set_mask & Guest::ViewSet::DsMode)) return false;
    StoreOut<u32>(mode, v->ds_mode, __func__);
    return true;
}

bool nvnTextureViewCompare(std::uint64_t a, std::uint64_t b) {
    const auto* va = S<TV>(a, __func__);
    const auto* vb = S<TV>(b, __func__);
    return va && vb && std::memcmp(va, vb, sizeof(TV)) == 0;
}

// ---- SamplerBuilder / Sampler ----------------------------------------------------------------------

namespace {
using SB = Guest::SamplerBuilderData;

void SetBorder(std::uint64_t builder, std::uint64_t color, u32 kind, const char* fn) {
    auto b = S<SB>(builder, fn);
    const auto* c = G<u32[4]>(color, fn);
    if (b && c) {
        b->border_kind = static_cast<u8>(kind);
        std::memcpy(b->border, *c, sizeof(b->border));
    }
}

void GetBorder(const SB* b, std::uint64_t out, const char* fn) {
    if (b && out) {
        if (auto* o = G<u32[4]>(out, fn)) std::memcpy(*o, b->border, sizeof(b->border));
    }
}

std::shared_ptr<Sampler> Smp(std::uint64_t addr, const char* fn) {
    return Need(RT().samplers, addr, fn, "sampler");
}
} // namespace

void nvnSamplerBuilderSetDefaults(std::uint64_t builder) {
    if (auto b = SD<SB>(builder, __func__)) {
        b->min_filter = static_cast<u8>(Nvn::MinFilter::NEAREST_MIPMAP_LINEAR);
        b->mag_filter = static_cast<u8>(Nvn::MagFilter::LINEAR);
        for (u8& w : b->wrap) w = static_cast<u8>(Nvn::WrapMode::REPEAT);
        b->compare_func = static_cast<u8>(Nvn::CompareFunc::LESS);
        b->lod_max = 1000.0f;
        b->max_anisotropy = 1.0f;
    }
}

void nvnSamplerBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    // single device: nothing to store
    (void)SDev<SB>(builder, __func__);
    (void)device;
}

void nvnSamplerBuilderSetMinMagFilter(std::uint64_t builder, std::uint32_t min, std::uint32_t mag) {
    if (auto b = S<SB>(builder, __func__)) {
        b->min_filter = static_cast<u8>(min);
        b->mag_filter = static_cast<u8>(mag);
    }
}

void nvnSamplerBuilderSetWrapMode(std::uint64_t builder, std::uint32_t s, std::uint32_t t, std::uint32_t r) {
    if (auto b = S<SB>(builder, __func__)) {
        b->wrap[0] = static_cast<u8>(s);
        b->wrap[1] = static_cast<u8>(t);
        b->wrap[2] = static_cast<u8>(r);
    }
}

void nvnSamplerBuilderSetLodClamp(std::uint64_t builder, float min, float max) {
    if (auto b = S<SB>(builder, __func__)) {
        b->lod_min = min;
        b->lod_max = max;
    }
}

void nvnSamplerBuilderSetLodBias(std::uint64_t builder, float bias) {
    if (auto b = S<SB>(builder, __func__)) b->lod_bias = bias;
}

void nvnSamplerBuilderSetLodSnap(std::uint64_t builder, float snap) {
    if (auto b = S<SB>(builder, __func__)) b->lod_snap = snap;
}

void nvnSamplerBuilderSetCompare(std::uint64_t builder, std::uint32_t mode, std::uint32_t func) {
    if (auto b = S<SB>(builder, __func__)) {
        b->compare_mode = static_cast<u8>(mode);
        b->compare_func = static_cast<u8>(func);
    }
}

void nvnSamplerBuilderSetBorderColor(std::uint64_t builder, std::uint64_t color) {
    SetBorder(builder, color, 0, __func__);
}

void nvnSamplerBuilderSetBorderColori(std::uint64_t builder, std::uint64_t color) {
    SetBorder(builder, color, 1, __func__);
}

void nvnSamplerBuilderSetBorderColorui(std::uint64_t builder, std::uint64_t color) {
    SetBorder(builder, color, 2, __func__);
}

void nvnSamplerBuilderSetMaxAnisotropy(std::uint64_t builder, float aniso) {
    if (auto b = S<SB>(builder, __func__)) b->max_anisotropy = aniso;
}

void nvnSamplerBuilderSetReductionFilter(std::uint64_t builder, std::uint32_t filter) {
    if (auto b = S<SB>(builder, __func__)) b->reduction = static_cast<u8>(filter);
}

std::uint64_t nvnSamplerBuilderGetDevice(std::uint64_t builder) {
    return S<SB>(builder, __func__) ? RT().device_address : 0;
}

void nvnSamplerBuilderGetMinMagFilter(std::uint64_t builder, std::uint64_t min, std::uint64_t mag) {
    if (const auto b = S<SB>(builder, __func__)) {
        StoreOut<u32>(min, b->min_filter, __func__);
        StoreOut<u32>(mag, b->mag_filter, __func__);
    }
}

void nvnSamplerBuilderGetWrapMode(std::uint64_t builder, std::uint64_t s, std::uint64_t t, std::uint64_t r) {
    if (const auto b = S<SB>(builder, __func__)) {
        StoreOut<u32>(s, b->wrap[0], __func__);
        StoreOut<u32>(t, b->wrap[1], __func__);
        StoreOut<u32>(r, b->wrap[2], __func__);
    }
}

void nvnSamplerBuilderGetLodClamp(std::uint64_t builder, std::uint64_t min, std::uint64_t max) {
    if (const auto b = S<SB>(builder, __func__)) {
        StoreOut<float>(min, b->lod_min, __func__);
        StoreOut<float>(max, b->lod_max, __func__);
    }
}

float nvnSamplerBuilderGetLodBias(std::uint64_t builder) {
    const auto b = S<SB>(builder, __func__);
    return b ? b->lod_bias : 0.0f;
}

float nvnSamplerBuilderGetLodSnap(std::uint64_t builder) {
    const auto b = S<SB>(builder, __func__);
    return b ? b->lod_snap : 0.0f;
}

void nvnSamplerBuilderGetCompare(std::uint64_t builder, std::uint64_t mode, std::uint64_t func) {
    if (const auto b = S<SB>(builder, __func__)) {
        StoreOut<u32>(mode, b->compare_mode, __func__);
        StoreOut<u32>(func, b->compare_func, __func__);
    }
}

void nvnSamplerBuilderGetBorderColor(std::uint64_t builder, std::uint64_t out) {
    const auto b = S<SB>(builder, __func__);
    GetBorder(b ? &*b : nullptr, out, __func__);
}

void nvnSamplerBuilderGetBorderColori(std::uint64_t builder, std::uint64_t out) {
    const auto b = S<SB>(builder, __func__);
    GetBorder(b ? &*b : nullptr, out, __func__);
}

void nvnSamplerBuilderGetBorderColorui(std::uint64_t builder, std::uint64_t out) {
    const auto b = S<SB>(builder, __func__);
    GetBorder(b ? &*b : nullptr, out, __func__);
}

float nvnSamplerBuilderGetMaxAnisotropy(std::uint64_t builder) {
    const auto b = S<SB>(builder, __func__);
    return b ? b->max_anisotropy : 0.0f;
}

std::uint32_t nvnSamplerBuilderGetReductionFilter(std::uint64_t builder) {
    const auto b = S<SB>(builder, __func__);
    return b ? b->reduction : 0;
}

bool nvnSamplerInitialize(std::uint64_t sampler, std::uint64_t builder) {
    Context* ctx = Ctx(__func__);
    const auto b = S<SB>(builder, __func__);
    if (!ctx || !b) return false;
    auto s = Sampler::Create(*ctx, *b);
    if (!s) return false;
    RT().samplers.Insert(sampler, std::move(s));
    return true;
}

void nvnSamplerFinalize(std::uint64_t sampler) {
    RT().samplers.Erase(sampler);
}

bool nvnSamplerCompare(std::uint64_t a, std::uint64_t b) {
    auto sa = Smp(a, __func__);
    auto sb = Smp(b, __func__);
    return sa && sb && std::memcmp(&sa->data, &sb->data, sizeof(SB)) == 0;
}

void nvnSamplerGetMinMagFilter(std::uint64_t sampler, std::uint64_t min, std::uint64_t mag) {
    if (auto s = Smp(sampler, __func__)) {
        StoreOut<u32>(min, s->data.min_filter, __func__);
        StoreOut<u32>(mag, s->data.mag_filter, __func__);
    }
}

void nvnSamplerGetWrapMode(std::uint64_t sampler, std::uint64_t s_out, std::uint64_t t_out, std::uint64_t r_out) {
    if (auto s = Smp(sampler, __func__)) {
        StoreOut<u32>(s_out, s->data.wrap[0], __func__);
        StoreOut<u32>(t_out, s->data.wrap[1], __func__);
        StoreOut<u32>(r_out, s->data.wrap[2], __func__);
    }
}

void nvnSamplerGetLodClamp(std::uint64_t sampler, std::uint64_t min, std::uint64_t max) {
    if (auto s = Smp(sampler, __func__)) {
        StoreOut<float>(min, s->data.lod_min, __func__);
        StoreOut<float>(max, s->data.lod_max, __func__);
    }
}

float nvnSamplerGetLodBias(std::uint64_t sampler) {
    auto s = Smp(sampler, __func__);
    return s ? s->data.lod_bias : 0.0f;
}

void nvnSamplerGetCompare(std::uint64_t sampler, std::uint64_t mode, std::uint64_t func) {
    if (auto s = Smp(sampler, __func__)) {
        StoreOut<u32>(mode, s->data.compare_mode, __func__);
        StoreOut<u32>(func, s->data.compare_func, __func__);
    }
}

void nvnSamplerGetBorderColor(std::uint64_t sampler, std::uint64_t out) {
    if (auto s = Smp(sampler, __func__)) GetBorder(&s->data, out, __func__);
}

void nvnSamplerGetBorderColori(std::uint64_t sampler, std::uint64_t out) {
    if (auto s = Smp(sampler, __func__)) GetBorder(&s->data, out, __func__);
}

void nvnSamplerGetBorderColorui(std::uint64_t sampler, std::uint64_t out) {
    if (auto s = Smp(sampler, __func__)) GetBorder(&s->data, out, __func__);
}

float nvnSamplerGetMaxAnisotropy(std::uint64_t sampler) {
    auto s = Smp(sampler, __func__);
    return s ? s->data.max_anisotropy : 0.0f;
}

std::uint32_t nvnSamplerGetReductionFilter(std::uint64_t sampler) {
    auto s = Smp(sampler, __func__);
    return s ? s->data.reduction : 0;
}

// ---- TexturePool / SamplerPool ---------------------------------------------------------------------

bool nvnTexturePoolInitialize(std::uint64_t pool, std::uint64_t memory_pool, std::int64_t offset, std::int32_t count) {
    auto mp = Need(RT().pools, memory_pool, __func__, "memory pool");
    if (!mp) return false;
    if (count <= 0 || count > Nvn::DeviceConstantsNX::MAX_TEXTURE_POOL_SIZE || offset < 0 ||
        static_cast<u64>(offset) + static_cast<u64>(count) * Nvn::DeviceConstantsNX::TEXTURE_DESCRIPTOR_SIZE > mp->size) {
        NVNVK_LOG_ERROR("nvnTexturePoolInitialize: %d descriptors at offset 0x%llx do not fit the memory pool", count,
                        static_cast<unsigned long long>(offset));
        return false;
    }
    RT().texture_pools.Insert(pool, std::make_shared<TexturePool>(std::move(mp), offset, count));
    return true;
}

void nvnTexturePoolFinalize(std::uint64_t pool) {
    RT().texture_pools.Erase(pool);
}

namespace {
void RegisterTextureEntry(const char* fn, std::uint64_t pool, std::int32_t id, std::uint64_t texture, std::uint64_t view,
                          bool is_image) {
    auto p = Need(RT().texture_pools, pool, fn, "texture pool");
    auto tex = Need(RT().textures, texture, fn, "texture");
    if (!p || !tex) return;
    if (id < 0 || static_cast<std::size_t>(id) >= p->entries.size()) {
        NVNVK_LOG_ERROR("%s: descriptor id %d out of range (pool has %zu)", fn, id, p->entries.size());
        return;
    }
    if (id < Nvn::DeviceConstantsNX::RESERVED_TEXTURE_DESCRIPTORS) {
        NVNVK_LOG_WARN("%s: descriptor id %d is in the NVN-reserved range", fn, id);
    }
    const Guest::TextureViewData* vd = view ? S<Guest::TextureViewData>(view, fn) : nullptr;
    TexturePool::Entry e;
    e.texture = tex;
    e.view = tex->MakeView(vd, ViewPurpose::Sampled);
    e.vk_view = tex->GetView(e.view);
    e.is_image = is_image;
    std::scoped_lock lock{p->mutex};
    p->entries[static_cast<std::size_t>(id)] = std::move(e);
    p->epoch.fetch_add(1, std::memory_order_release);
}
} // namespace

void nvnTexturePoolRegisterTexture(std::uint64_t pool, std::int32_t id, std::uint64_t texture, std::uint64_t view) {
    RegisterTextureEntry(__func__, pool, id, texture, view, false);
}

void nvnTexturePoolRegisterImage(std::uint64_t pool, std::int32_t id, std::uint64_t texture, std::uint64_t view) {
    RegisterTextureEntry(__func__, pool, id, texture, view, true);
}

std::int32_t nvnTexturePoolGetSize(std::uint64_t pool) {
    auto p = Need(RT().texture_pools, pool, __func__, "texture pool");
    return p ? static_cast<s32>(p->entries.size()) : 0;
}

std::int64_t nvnTexturePoolGetMemoryOffset(std::uint64_t pool) {
    auto p = Need(RT().texture_pools, pool, __func__, "texture pool");
    return p ? p->memory_offset : 0;
}

std::uint64_t nvnTexturePoolGetMemoryPool(std::uint64_t pool) {
    auto p = Need(RT().texture_pools, pool, __func__, "texture pool");
    return p ? p->memory_pool->object_addr : 0;
}

bool nvnSamplerPoolInitialize(std::uint64_t pool, std::uint64_t memory_pool, std::int64_t offset, std::int32_t count) {
    auto mp = Need(RT().pools, memory_pool, __func__, "memory pool");
    if (!mp) return false;
    if (count <= 0 || count > Nvn::DeviceConstantsNX::MAX_SAMPLER_POOL_SIZE || offset < 0 ||
        static_cast<u64>(offset) + static_cast<u64>(count) * Nvn::DeviceConstantsNX::SAMPLER_DESCRIPTOR_SIZE > mp->size) {
        NVNVK_LOG_ERROR("nvnSamplerPoolInitialize: %d descriptors at offset 0x%llx do not fit the memory pool", count,
                        static_cast<unsigned long long>(offset));
        return false;
    }
    RT().sampler_pools.Insert(pool, std::make_shared<SamplerPool>(std::move(mp), offset, count));
    return true;
}

void nvnSamplerPoolFinalize(std::uint64_t pool) {
    RT().sampler_pools.Erase(pool);
}

void nvnSamplerPoolRegisterSampler(std::uint64_t pool, std::int32_t id, std::uint64_t sampler) {
    auto p = Need(RT().sampler_pools, pool, __func__, "sampler pool");
    auto s = Smp(sampler, __func__);
    if (!p || !s) return;
    if (id < 0 || static_cast<std::size_t>(id) >= p->entries.size()) {
        NVNVK_LOG_ERROR("nvnSamplerPoolRegisterSampler: id %d out of range (pool has %zu)", id, p->entries.size());
        return;
    }
    std::scoped_lock lock{p->mutex};
    p->entries[static_cast<std::size_t>(id)] = std::move(s);
    p->epoch.fetch_add(1, std::memory_order_release);
}

void nvnSamplerPoolRegisterSamplerBuilder(std::uint64_t pool, std::int32_t id, std::uint64_t builder) {
    Context* ctx = Ctx(__func__);
    auto p = Need(RT().sampler_pools, pool, __func__, "sampler pool");
    const auto b = S<SB>(builder, __func__);
    if (!ctx || !p || !b) return;
    if (id < 0 || static_cast<std::size_t>(id) >= p->entries.size()) {
        NVNVK_LOG_ERROR("nvnSamplerPoolRegisterSamplerBuilder: id %d out of range (pool has %zu)", id, p->entries.size());
        return;
    }
    auto s = Sampler::Create(*ctx, *b);
    if (!s) return;
    std::scoped_lock lock{p->mutex};
    p->entries[static_cast<std::size_t>(id)] = std::move(s);
    p->epoch.fetch_add(1, std::memory_order_release);
}

std::int32_t nvnSamplerPoolGetSize(std::uint64_t pool) {
    auto p = Need(RT().sampler_pools, pool, __func__, "sampler pool");
    return p ? static_cast<s32>(p->entries.size()) : 0;
}

std::int64_t nvnSamplerPoolGetMemoryOffset(std::uint64_t pool) {
    auto p = Need(RT().sampler_pools, pool, __func__, "sampler pool");
    return p ? p->memory_offset : 0;
}

std::uint64_t nvnSamplerPoolGetMemoryPool(std::uint64_t pool) {
    auto p = Need(RT().sampler_pools, pool, __func__, "sampler pool");
    return p ? p->memory_pool->object_addr : 0;
}

} // namespace NvnVk::Api
