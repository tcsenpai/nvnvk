// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "texture/texture_content.h"
#include "nvn_vk_replay_opt.h"
#include "nvn_vk_barrier_stats.h"
#include "nvn_vk_firstuse.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>

#include "texture/block_linear_cpu.h"

namespace NvnVk::Tex {

namespace {
constexpr u64 kMinStaging = 256 * 1024;
constexpr u64 kMaxIdleStagingBytes = 256ull << 20;
constexpr u64 kArenaChunk = 32ull << 20;      ///< size of one arena chunk
constexpr u64 kArenaMaxRequest = 8ull << 20;  ///< larger requests get their own pow2 buffer
constexpr u64 kArenaAlign = 256;

u64 RoundStaging(u64 size) {
    return std::bit_ceil(std::max(size, kMinStaging));
}
u32 Align16(u32 v) {
    return (v + 15) & ~15u;
}
} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// TextureUploader
// ---------------------------------------------------------------------------------------------------------------------

std::unique_ptr<TextureUploader> TextureUploader::Create(Context& ctx) {
    std::unique_ptr<TextureUploader> u(new TextureUploader(ctx));
    if (const char* e = ::NvnVk::GetEnv("NVNVK_STAGING_ARENA"); e && e[0] == '0') {
        u->arena_ = false;
    }
    u->block_linear_ = BlockLinearGpu::Create(ctx);
    if (!u->block_linear_) {
        return nullptr;
    }
    return u;
}

TextureUploader::~TextureUploader() {
    for (DeviceBuffer& b : free_) {
        b.Destroy(ctx_);
    }
    for (auto& c : chunks_) {
        c->buf.Destroy(ctx_);
    }
}

TextureUploader::Staging TextureUploader::AcquireStaging(u64 size, ResourceScope& scope) {
    if (arena_ && size <= kArenaMaxRequest) {
        const u64 aligned = (std::max<u64>(size, 1) + (kArenaAlign - 1)) & ~(kArenaAlign - 1);
        Chunk* chunk = nullptr;
        u64 offset = 0;
        {
            std::scoped_lock lock{mutex_};
            if (current_ && current_->live == 0) {
                current_->used = 0; // everything handed out was released: start over
            }
            if (!current_ || current_->used + aligned > current_->buf.size) {
                current_ = nullptr;
                for (auto& c : chunks_) { // an idle chunk of the pool
                    if (c->live == 0 && c->buf.buffer) {
                        c->used = 0;
                        current_ = c.get();
                        break;
                    }
                }
            }
            if (!current_ || current_->used + aligned > current_->buf.size) {
                FirstUse::Scope fu_stage{FirstUse::kStaging, "chunk"};
                auto c = std::make_unique<Chunk>();
                if (!DeviceBuffer::Create(ctx_, kArenaChunk, false, c->buf)) {
                    return {};
                }
                ++chunks_created_;
                current_ = c.get();
                chunks_.push_back(std::move(c));
            }
            chunk = current_;
            offset = chunk->used;
            chunk->used += aligned;
            ++chunk->live;
            in_use_ += aligned;
            ++suballocs_;
        }
        scope.Add([this, chunk, aligned] {
            std::scoped_lock lock{mutex_};
            in_use_ -= aligned;
            if (--chunk->live == 0 && chunk != current_) {
                chunk->used = 0;
                u64 idle = 0;
                for (const DeviceBuffer& b : free_) idle += b.size;
                for (const auto& c : chunks_) idle += (c->live == 0 && c.get() != chunk) ? c->buf.size : 0;
                if (idle + chunk->buf.size > kMaxIdleStagingBytes) {
                    chunk->buf.Destroy(ctx_);
                    chunks_.erase(std::remove_if(chunks_.begin(), chunks_.end(), [&](const auto& c) { return c.get() == chunk; }),
                                  chunks_.end());
                }
            }
        });
        return {chunk->buf.buffer, chunk->buf.address + offset, size, aligned, offset};
    }
    const u64 want = RoundStaging(size);
    DeviceBuffer buf;
    {
        std::scoped_lock lock{mutex_};
        auto best = free_.end();
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->size >= want && (best == free_.end() || it->size < best->size)) {
                best = it;
            }
        }
        if (best != free_.end()) {
            buf = *best;
            free_.erase(best);
        }
    }
    if (!buf.buffer) {
        FirstUse::Scope fu_stage{FirstUse::kStaging};
        if (!DeviceBuffer::Create(ctx_, want, false, buf)) {
            return {};
        }
        std::scoped_lock lock{mutex_};
        ++created_;
    }
    {
        std::scoped_lock lock{mutex_};
        in_use_ += buf.size;
    }
    scope.Add([this, buf]() mutable {
        std::scoped_lock lock{mutex_};
        in_use_ -= buf.size;
        u64 idle = buf.size;
        for (const DeviceBuffer& b : free_) idle += b.size;
        for (const auto& c : chunks_) idle += c->live == 0 ? c->buf.size : 0;
        if (idle > kMaxIdleStagingBytes) {
            buf.Destroy(ctx_);
        } else {
            free_.push_back(buf);
        }
    });
    return {buf.buffer, buf.address, size, buf.size, 0};
}

AstcDecoder* TextureUploader::Astc() {
    std::scoped_lock lock{mutex_};
    if (!astc_tried_) {
        FirstUse::Scope fu_k{FirstUse::kKernel, "astc"};
        astc_tried_ = true;
        astc_ = AstcDecoder::Create(ctx_);
        if (!astc_) {
            NVNVK_LOG_ERROR("TextureUploader: the ASTC decoder could not be created; ASTC textures stay empty");
        }
    }
    return astc_.get();
}

DepthConvert* TextureUploader::Depth() {
    std::scoped_lock lock{mutex_};
    if (!depth_tried_) {
        FirstUse::Scope fu_k{FirstUse::kKernel, "depth"};
        depth_tried_ = true;
        depth_ = DepthConvert::Create(ctx_);
        if (!depth_) {
            NVNVK_LOG_ERROR("TextureUploader: the depth/stencil converter could not be created; packed depth textures stay empty");
        }
    }
    return depth_.get();
}

TextureUploader::Stats TextureUploader::GetStats() {
    std::scoped_lock lock{mutex_};
    return {created_, in_use_, chunks_created_, suballocs_};
}

// ---------------------------------------------------------------------------------------------------------------------
// TextureContent
// ---------------------------------------------------------------------------------------------------------------------

std::unique_ptr<TextureContent> TextureContent::Create(TextureUploader& uploader, ContentDesc desc) {
    std::unique_ptr<TextureContent> c(new TextureContent(uploader, std::move(desc)));
    if (!c->Init()) {
        return nullptr;
    }
    return c;
}

TextureContent::~TextureContent() {
    Destroy();
}

void TextureContent::Destroy() {
    std::vector<std::pair<u64, VkImageView>> views;
    {
        std::scoped_lock lock{mutex_};
        views.swap(views_);
    }
    if (!views.empty()) {
        Context& ctx = ctx_;
        ctx.DeferDestroy([&ctx, views = std::move(views)]() {
            for (auto& v : views) vkDestroyImageView(ctx.device, v.second, nullptr);
        });
    }
}

bool TextureContent::Init() {
    const TextureLayout::Layout& l = desc_.layout;
    if (!l.valid || !l.format) {
        NVNVK_LOG_ERROR("TextureContent: invalid storage layout");
        return false;
    }
    if (!desc_.format.fmt || !desc_.format.supported) {
        NVNVK_LOG_ERROR("TextureContent: unsupported texture format");
        return false;
    }
    if (l.buffer) {
        NVNVK_LOG_ERROR("TextureContent: TEXTURE_BUFFER targets have no image content");
        return false;
    }
    if (l.sample_x != 1 || l.sample_y != 1) {
        NVNVK_LOG_ERROR("TextureContent: multisampled textures are never CPU-written");
        return false;
    }
    const TexFormat& f = *desc_.format.fmt;
    if (f.bytes_per_block != l.format->bytes_per_block || f.block_w != l.format->block_w || f.block_h != l.format->block_h) {
        NVNVK_LOG_ERROR("TextureContent: format table (%ux%u/%u B) and layout (%ux%u/%u B) disagree for %s", f.block_w,
                        f.block_h, f.bytes_per_block, l.format->block_w, l.format->block_h, l.format->bytes_per_block, f.name);
        return false;
    }
    const bool uint_view_ok =
        (desc_.image_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) &&
        (!f.IsCompressed() || (desc_.image_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT)) &&
        (!desc_.format.storage_via_uint_view || (desc_.image_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT));
    direct_image_ = !l.linear && desc_.format.emulation == Emulation::None && (desc_.image_usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                    uint_view_ok &&
                    desc_.format.uint_view != VK_FORMAT_UNDEFINED && desc_.image_type != VK_IMAGE_TYPE_1D &&
                    !f.IsDepthStencil() && desc_.format.host_bytes_per_block == f.bytes_per_block;
    for (u32 layer = 0; layer < l.layers; ++layer) {
        for (u32 level = 0; level < l.levels; ++level) {
            Surface s;
            s.level = level;
            s.layer = layer;
            s.offset = TextureLayout::LevelLayerOffset(l, level, layer);
            s.size = l.level[level].size;
            surfaces_.push_back(s);
        }
    }
    return true;
}

BlockLinearSurface TextureContent::BlSurface(u32 level) const {
    const auto& lv = desc_.layout.level[level];
    return {lv.width_blocks, lv.height_blocks, lv.depth, desc_.layout.format->bytes_per_block, lv.tile_h_log2,
            lv.tile_d_log2};
}

VkImageView TextureContent::StorageView(u32 level, u32 layer, VkFormat view_format) {
    const bool is_3d = desc_.image_type == VK_IMAGE_TYPE_3D;
    const u64 key = (static_cast<u64>(view_format) << 48) | (static_cast<u64>(level) << 32) | (is_3d ? 0 : layer);
    std::scoped_lock lock{mutex_};
    for (auto& v : views_) {
        if (v.first == key) return v.second;
    }
    VkImageViewUsageCreateInfo usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.pNext = &usage;
    ci.image = desc_.image;
    ci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ci.format = view_format;
    ci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, is_3d ? 0u : layer, 1};
    VkImageView view{};
    FirstUse::Scope fu_view{FirstUse::kView};
    if (vkCreateImageView(ctx_.device, &ci, nullptr, &view) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("TextureContent: creating the storage view of level %u layer %u failed", level, layer);
        return VK_NULL_HANDLE;
    }
    views_.emplace_back(key, view);
    return view;
}

void TextureContent::Transition(VkCommandBuffer cmd, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 dst_stage,
                                VkAccessFlags2 dst_access) {
    // Conservative source scope: everything before (previous sampling, rendering, copies).
    ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS, from, to,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, dst_stage, dst_access);
}

void TextureContent::MarkCpuWritten(u64 byte_offset, u64 len) {
    const u64 size = desc_.layout.size;
    if (len == 0 || byte_offset + len > size) {
        byte_offset = std::min(byte_offset, size);
        len = size - byte_offset;
    }
    desc_.dirty->MarkDirty(desc_.dirty_base + byte_offset, len);
    gpu_authoritative_.store(false, std::memory_order_release);
}

bool TextureContent::UploadSurface(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const std::vector<DirtyRun>& runs,
                                   bool full) {
    const TextureLayout::Layout& l = desc_.layout;
    const auto& lv = l.level[s.level];
    const TexFormat& f = *desc_.format.fmt;
    const u32 bpb = f.bytes_per_block;
    const Emulation em = desc_.format.emulation;
    if (em != Emulation::None && em != Emulation::AstcToRgba8 && em != Emulation::D24S8ToD24S8Planar &&
        em != Emulation::D24S8ToD32S8 && em != Emulation::D24ToD32) {
        NVNVK_LOG_ERROR("TextureContent: format %s needs the '%s' conversion which is not wired yet (texture stays stale)",
                        f.name, EmulationName(desc_.format.emulation));
        return false;
    }
    ++stats_.surfaces_uploaded;
    VkImageSubresourceLayers sub{desc_.format.aspect, s.level, s.layer, 1};
    const u32 image_depth = desc_.image_type == VK_IMAGE_TYPE_3D ? lv.depth : 1;

    if (l.linear && desc_.format.emulation != Emulation::None) {
        NVNVK_LOG_ERROR("TextureContent: pitch-linear %s textures need the '%s' conversion (unsupported)", f.name,
                        EmulationName(desc_.format.emulation));
        return false;
    }
    if (l.linear) {
        // Pitch-linear: copy straight out of the pool buffer (row pitch = stride).
        const u32 pitch = l.stride;
        if (pitch % bpb != 0) {
            NVNVK_LOG_ERROR("TextureContent: pitch %u is not a multiple of the element size %u", pitch, bpb);
            return false;
        }
        std::vector<LinearRows> rows = full ? std::vector<LinearRows>{{0, lv.height_blocks}}
                                            : PlanLinearRows(pitch, lv.height_blocks, runs);
        for (const LinearRows& r : rows) {
            VkBufferImageCopy cp{};
            cp.bufferOffset = desc_.storage_buffer_offset + s.offset + static_cast<u64>(r.first_row) * pitch;
            cp.bufferRowLength = pitch / bpb * f.block_w;
            cp.imageSubresource = sub;
            cp.imageOffset = {0, static_cast<s32>(r.first_row * f.block_h), 0};
            cp.imageExtent = {lv.width, std::min(lv.height - r.first_row * f.block_h, (r.end_row - r.first_row) * f.block_h), 1};
            vkCmdCopyBufferToImage(cmd, desc_.storage_buffer, desc_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            stats_.bytes_converted += static_cast<u64>(r.end_row - r.first_row) * pitch;
        }
        (full ? stats_.full_surface_uploads : stats_.partial_surface_uploads)++;
        return true;
    }

    const BlockLinearSurface surf = BlSurface(s.level);
    const u64 total = surf.TotalGobs();
    std::vector<GobRange> plan = full ? std::vector<GobRange>{{0, total}} : PlanGobRanges(surf, runs);
    if (plan.empty()) {
        return true;
    }
    if (em == Emulation::D24S8ToD24S8Planar || em == Emulation::D24S8ToD32S8 || em == Emulation::D24ToD32) {
        const bool whole_depth = plan.size() == 1 && plan[0].first == 0 && plan[0].count == total;
        (whole_depth ? stats_.full_surface_uploads : stats_.partial_surface_uploads)++;
        return UploadDepth(cmd, scope, s, surf, plan);
    }
    if (desc_.format.emulation == Emulation::AstcToRgba8) {
        const bool whole_astc = plan.size() == 1 && plan[0].first == 0 && plan[0].count == total;
        (whole_astc ? stats_.full_surface_uploads : stats_.partial_surface_uploads)++;
        return UploadAstc(cmd, scope, s, surf, plan);
    }
    const VkDeviceAddress src = desc_.storage_address + s.offset;
    BlockLinearGpu& bl = uploader_.BlockLinear();
    bool whole = plan.size() == 1 && plan[0].first == 0 && plan[0].count == total;
    (whole ? stats_.full_surface_uploads : stats_.partial_surface_uploads)++;
    for (const GobRange& g : plan) {
        stats_.gobs_converted += g.count;
        stats_.bytes_converted += g.count * kGobBytes;
    }

    if (direct_image_) {
        VkImageView view = StorageView(s.level, s.layer, desc_.format.uint_view);
        if (!view) {
            return false;
        }
        for (const GobRange& g : plan) {
            BlockLinearGpu::ImageJob job;
            job.swizzled = src;
            job.surface = surf;
            job.view = view;
            job.is_3d = desc_.image_type == VK_IMAGE_TYPE_3D;
            job.range = g;
            if (!bl.RecordDeswizzleToImage(cmd, scope, job)) {
                return false;
            }
        }
        return true;
    }

    // Buffer path: tile-row aligned spans into a staging buffer, then buffer -> image copies.
    std::vector<RowSpan> spans = PlanRowSpans(surf, plan);
    LinearLayout lin;
    lin.row_pitch = Align16(surf.WidthBytes());
    lin.slice_pitch = static_cast<u64>(lin.row_pitch) * surf.height_blocks;
    auto staging = uploader_.AcquireStaging(lin.slice_pitch * surf.depth, scope);
    if (!staging.buffer) {
        return false;
    }
    for (const RowSpan& sp : spans) {
        BlockLinearGpu::BufferJob job;
        job.swizzled = src;
        job.surface = surf;
        job.linear = staging.address;
        job.layout = lin;
        job.range = sp.gobs;
        if (!bl.RecordDeswizzleToBuffer(cmd, scope, job)) {
            return false;
        }
    }
    BarrierComputeToTransfer(cmd);
    for (const RowSpan& sp : spans) {
        VkBufferImageCopy cp{};
        cp.bufferOffset = staging.offset + static_cast<u64>(sp.first_row) * lin.row_pitch;
        cp.bufferRowLength = lin.row_pitch / bpb * f.block_w;
        cp.bufferImageHeight = surf.height_blocks * f.block_h;
        cp.imageSubresource = sub;
        cp.imageOffset = {0, static_cast<s32>(sp.first_row * f.block_h), 0};
        const u32 rows_texels = std::min(lv.height - sp.first_row * f.block_h, (sp.end_row - sp.first_row) * f.block_h);
        cp.imageExtent = {lv.width, rows_texels, image_depth};
        vkCmdCopyBufferToImage(cmd, staging.buffer, desc_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    }
    return true;
}

bool TextureContent::UploadDepth(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const BlockLinearSurface& surf,
                                 const std::vector<GobRange>& plan) {
    const Emulation em = desc_.format.emulation;
    const auto& lv = desc_.layout.level[s.level];
    if (surf.depth != 1 || surf.bytes_per_block != 4) {
        NVNVK_LOG_ERROR("TextureContent: unsupported depth/stencil surface geometry");
        return false;
    }
    DepthConvert* conv = uploader_.Depth();
    if (!conv) {
        return false;
    }
    const bool has_stencil = em != Emulation::D24ToD32;
    // block-linear -> linear words (padded rows), then split/convert the whole padded buffer, then aspect copies per row span.
    std::vector<RowSpan> spans = PlanRowSpans(surf, plan);
    LinearLayout lin;
    lin.row_pitch = Align16(surf.WidthBytes());
    lin.slice_pitch = static_cast<u64>(lin.row_pitch) * surf.height_blocks;
    const u64 words = lin.slice_pitch / 4;
    auto src = uploader_.AcquireStaging(lin.slice_pitch, scope);
    auto depth = uploader_.AcquireStaging(lin.slice_pitch, scope); // X8_D24 words or float32, same pitch as the source
    TextureUploader::Staging stencil;
    if (has_stencil) {
        stencil = uploader_.AcquireStaging(words, scope); // one byte per word
    }
    if (!src.buffer || !depth.buffer || (has_stencil && !stencil.buffer)) {
        return false;
    }
    for (const RowSpan& sp : spans) {
        BlockLinearGpu::BufferJob job;
        job.swizzled = desc_.storage_address + s.offset;
        job.surface = surf;
        job.linear = src.address;
        job.layout = lin;
        job.range = sp.gobs;
        if (!uploader_.BlockLinear().RecordDeswizzleToBuffer(cmd, scope, job)) {
            return false;
        }
    }
    BarrierComputeToCompute(cmd);
    for (const RowSpan& sp : spans) {
        // Convert only the word range of the rows of this span.
        const u64 first_word = static_cast<u64>(sp.first_row) * lin.row_pitch / 4;
        const u64 count = static_cast<u64>(sp.end_row - sp.first_row) * lin.row_pitch / 4;
        DepthConvert::Params p;
        p.mode = em == Emulation::D24S8ToD24S8Planar ? DepthConvert::Mode::S8D24ToDepth24AndStencil
                 : em == Emulation::D24S8ToD32S8     ? DepthConvert::Mode::S8D24ToD32FAndStencil
                                                     : DepthConvert::Mode::Depth24ToD32F;
        p.layout = DepthConvert::WordLayout::Z24Hi_S8Lo; // Tegra depth surface 0x14 (NVN DEPTH24_STENCIL8) [INFERENCE, see notes]
        p.src = src.address + first_word * 4;
        p.dst_depth = depth.address + first_word * 4;
        p.dst_stencil = has_stencil ? stencil.address + first_word : 0;
        p.texel_count = count;
        if (!conv->Record(cmd, scope, p)) {
            return false;
        }
    }
    BarrierComputeToTransfer(cmd);
    for (const RowSpan& sp : spans) {
        const u32 rows = std::min(lv.height - sp.first_row, sp.end_row - sp.first_row);
        const u64 first_word = static_cast<u64>(sp.first_row) * lin.row_pitch / 4;
        VkBufferImageCopy cp{};
        cp.bufferRowLength = lin.row_pitch / 4;
        cp.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, s.level, s.layer, 1};
        cp.imageOffset = {0, static_cast<s32>(sp.first_row), 0};
        cp.imageExtent = {lv.width, rows, 1};
        cp.bufferOffset = depth.offset + first_word * 4;
        vkCmdCopyBufferToImage(cmd, depth.buffer, desc_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        if (has_stencil) {
            cp.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
            cp.bufferOffset = stencil.offset + first_word;
            vkCmdCopyBufferToImage(cmd, stencil.buffer, desc_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        }
    }
    return true;
}

bool TextureContent::UploadAstc(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const BlockLinearSurface& surf,
                                const std::vector<GobRange>& plan) {
    const TexFormat& f = *desc_.format.fmt;
    const auto& lv = desc_.layout.level[s.level];
    if (surf.depth != 1) {
        NVNVK_LOG_ERROR("TextureContent: 3D ASTC textures are not supported");
        return false;
    }
    AstcDecoder* astc = uploader_.Astc();
    if (!astc) {
        return false;
    }
    // block-linear -> linear block buffer (tile-row aligned spans), then decode the same rows into the RGBA8 image.
    std::vector<RowSpan> spans = PlanRowSpans(surf, plan);
    LinearLayout lin;
    lin.row_pitch = Align16(surf.WidthBytes()); // multiple of 16 already (16-byte blocks)
    lin.slice_pitch = static_cast<u64>(lin.row_pitch) * surf.height_blocks;
    auto staging = uploader_.AcquireStaging(lin.slice_pitch, scope);
    if (!staging.buffer) {
        return false;
    }
    for (const RowSpan& sp : spans) {
        BlockLinearGpu::BufferJob job;
        job.swizzled = desc_.storage_address + s.offset;
        job.surface = surf;
        job.linear = staging.address;
        job.layout = lin;
        job.range = sp.gobs;
        if (!uploader_.BlockLinear().RecordDeswizzleToBuffer(cmd, scope, job)) {
            return false;
        }
    }
    BarrierComputeToCompute(cmd);
    const bool image_mode = (desc_.image_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0; // view of the RGBA8 image itself
    VkImageView view = image_mode ? StorageView(s.level, s.layer, desc_.format.storage_image) : VK_NULL_HANDLE;
    if (image_mode && !view) {
        return false;
    }
    DeviceBuffer decoded;
    ResourceScope* keep = &scope;
    for (const RowSpan& sp : spans) {
        AstcDecoder::Params p;
        p.src_address = staging.address + static_cast<u64>(sp.first_row) * lin.row_pitch;
        p.block_w = f.block_w;
        p.block_h = f.block_h;
        p.width = lv.width;
        p.height = std::min(lv.height - sp.first_row * f.block_h, (sp.end_row - sp.first_row) * f.block_h);
        p.layers = 1;
        p.src_row_blocks = surf.width_blocks;
        p.src_layer_stride_bytes = lin.slice_pitch;
        p.dst_y = sp.first_row * f.block_h;
        p.srgb = f.Has(TexFlag::Srgb);
        if (image_mode) {
            p.dst = view;
        } else {
            // Decode to a linear RGBA8 buffer, then copy that into the image.
            const u64 bytes = static_cast<u64>(lv.width) * 4 * lv.height;
            auto out = uploader_.AcquireStaging(bytes, *keep);
            if (!out.buffer) {
                return false;
            }
            p.dst_buffer_address = out.address;
            p.dst_row_pitch_bytes = lv.width * 4;
            p.dst_layer_stride_bytes = bytes;
            p.dst_y = 0;
            if (!astc->Record(cmd, scope, p)) {
                return false;
            }
            BarrierComputeToTransfer(cmd);
            VkBufferImageCopy cp{};
            cp.bufferOffset = out.offset;
            cp.bufferRowLength = lv.width;
            cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, s.level, s.layer, 1};
            cp.imageOffset = {0, static_cast<s32>(sp.first_row * f.block_h), 0};
            cp.imageExtent = {lv.width, p.height, 1};
            vkCmdCopyBufferToImage(cmd, out.buffer, desc_.image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
            continue;
        }
        if (!astc->Record(cmd, scope, p)) {
            return false;
        }
    }
    return true;
}

bool TextureContent::NeedsWork() {
    // The flag is an atomic only ever set by the GPU-write notifications (MarkGpuWritten): 116 000 of the 117 000 texture checks of a
    // district run find a GPU-authoritative texture, which needs neither the lock nor the poll (NVNVK_REPLAY_OPT bit 6)
    if (ReplayOptOn(kOptTexHint) && gpu_authoritative_.load(std::memory_order_acquire)) {
        return false;
    }
    std::scoped_lock lock{update_mutex_};
    if (gpu_authoritative_.load(std::memory_order_acquire)) {
        return false;
    }
    if (!uploaded_once_) {
        return true;
    }
    std::vector<DirtyRun> runs;
    for (Surface& s : surfaces_) {
        u64 cursor = s.cursor; // copy: the real cursor is only advanced by EnsureUpToDate
        if (desc_.dirty->PollRuns(desc_.dirty_base + s.offset, s.size, cursor, runs) != 0) {
            return true;
        }
    }
    return false;
}

TextureContent::Result TextureContent::EnsureUpToDate(VkCommandBuffer cmd, ResourceScope& scope, VkImageLayout& layout,
                                                      VkImageLayout final_layout) {
    std::scoped_lock lock{update_mutex_};
    ++stats_.ensure_calls;
    if (gpu_authoritative_.load(std::memory_order_acquire)) {
        ++stats_.skipped_gpu_authoritative;
        return Result::UpToDate;
    }
    struct Work {
        Surface* surface;
        std::vector<DirtyRun> runs;
    };
    std::vector<Work> work;
    std::vector<DirtyRun> runs;
    for (Surface& s : surfaces_) {
        runs.clear();
        const size_t pages = desc_.dirty->PollRuns(desc_.dirty_base + s.offset, s.size, s.cursor, runs);
        if (pages == 0 && uploaded_once_) {
            continue;
        }
        if (pages == 0 && !uploaded_once_) {
            // Never written by the CPU yet but never uploaded either: upload (zeros) so the image has defined contents.
        }
        Work w{&s, {}};
        for (const DirtyRun& r : runs) {
            w.runs.push_back({r.offset - (desc_.dirty_base + s.offset), r.size});
        }
        work.push_back(std::move(w));
    }
    if (work.empty()) {
        return Result::UpToDate;
    }
    ++stats_.uploads;
    const bool first = !uploaded_once_;
    Transition(cmd, first ? VK_IMAGE_LAYOUT_UNDEFINED : layout, VK_IMAGE_LAYOUT_GENERAL,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
               VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    bool ok = true;
    if (first) {
        // Surfaces that were clean when first polled still need their (zero) content: convert all of them.
        for (Surface& s : surfaces_) {
            auto it = std::find_if(work.begin(), work.end(), [&](const Work& w) { return w.surface == &s; });
            if (it == work.end()) {
                work.push_back({&s, {}});
            }
        }
    }
    for (Work& w : work) {
        ok = UploadSurface(cmd, scope, *w.surface, w.runs, first || w.runs.empty()) && ok;
    }
    uploaded_once_ = true;
    ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS,
                 VK_IMAGE_LAYOUT_GENERAL, final_layout,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                 VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    layout = final_layout;
    return ok ? Result::Uploaded : Result::Failed;
}

bool TextureContent::DownloadToPool(VkImageLayout& layout, VkImageLayout final_layout) {
    std::scoped_lock lock{update_mutex_};
    const TexFormat& f = *desc_.format.fmt;
    if (desc_.format.emulation != Emulation::None || f.IsDepthStencil()) {
        NVNVK_LOG_ERROR("TextureContent::DownloadToPool: format %s (%s) cannot be converted back to the guest layout", f.name,
                        EmulationName(desc_.format.emulation));
        return false;
    }
    const TextureLayout::Layout& l = desc_.layout;
    if (l.linear) {
        // Rows are copied straight into the pool buffer.
    }
    ResourceScope scope;
    bool ok = true;
    ctx_.ImmediateSubmit([&](VkCommandBuffer cmd) {
        ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS, layout,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        for (Surface& s : surfaces_) {
            const auto& lv = l.level[s.level];
            const u32 bpb = f.bytes_per_block;
            const u32 image_depth = desc_.image_type == VK_IMAGE_TYPE_3D ? lv.depth : 1;
            VkImageSubresourceLayers sub{desc_.format.aspect, s.level, s.layer, 1};
            if (l.linear) {
                VkBufferImageCopy cp{};
                cp.bufferOffset = desc_.storage_buffer_offset + s.offset;
                cp.bufferRowLength = l.stride / bpb * f.block_w;
                cp.imageSubresource = sub;
                cp.imageExtent = {lv.width, lv.height, 1};
                vkCmdCopyImageToBuffer(cmd, desc_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, desc_.storage_buffer, 1, &cp);
                continue;
            }
            const BlockLinearSurface surf = BlSurface(s.level);
            LinearLayout lin;
            lin.row_pitch = Align16(surf.WidthBytes());
            lin.slice_pitch = static_cast<u64>(lin.row_pitch) * surf.height_blocks;
            auto staging = uploader_.AcquireStaging(lin.slice_pitch * surf.depth, scope);
            if (!staging.buffer) {
                ok = false;
                return;
            }
            VkBufferImageCopy cp{};
            cp.bufferOffset = staging.offset;
            cp.bufferRowLength = lin.row_pitch / bpb * f.block_w;
            cp.bufferImageHeight = surf.height_blocks * f.block_h;
            cp.imageSubresource = sub;
            cp.imageExtent = {lv.width, lv.height, image_depth};
            vkCmdCopyImageToBuffer(cmd, desc_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.buffer, 1, &cp);
            BarrierTransferToCompute(cmd);
            BlockLinearGpu::BufferJob job;
            job.swizzled = desc_.storage_address + s.offset;
            job.surface = surf;
            job.linear = staging.address;
            job.layout = lin;
            ok = uploader_.BlockLinear().RecordSwizzleFromBuffer(cmd, scope, job) && ok;
            BarrierComputeToCompute(cmd);
        }
        ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, final_layout, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });
    scope.Release(ctx_);
    layout = final_layout;
    return ok;
}

TextureContent::AuditResult TextureContent::AuditAgainstPool(VkImageLayout layout, const u8* storage,
                                                             std::vector<AuditMismatch>& out, u64& compared) {
    out.clear();
    compared = 0;
    std::scoped_lock lock{update_mutex_};
    const TexFormat& f = *desc_.format.fmt;
    const TextureLayout::Layout& l = desc_.layout;
    if (!uploaded_once_ || gpu_authoritative_.load(std::memory_order_acquire) || !storage ||
        desc_.format.emulation != Emulation::None || f.IsDepthStencil() || l.linear ||
        desc_.image_type == VK_IMAGE_TYPE_1D) {
        return AuditResult::Skipped;
    }
    std::vector<u64> offs(surfaces_.size());
    u64 total = 0;
    for (std::size_t i = 0; i < surfaces_.size(); ++i) {
        const BlockLinearSurface bs = BlSurface(surfaces_[i].level);
        offs[i] = total;
        total += bs.LinearBytes();
    }
    HostBuffer rb = ctx_.CreateHostBuffer(total, true);
    if (!rb.buffer) {
        return AuditResult::Failed;
    }
    ctx_.ImmediateSubmit([&](VkCommandBuffer cmd) {
        ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS, layout,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        for (std::size_t i = 0; i < surfaces_.size(); ++i) {
            const Surface& s = surfaces_[i];
            const auto& lv = l.level[s.level];
            VkBufferImageCopy cp{};
            cp.bufferOffset = offs[i];
            cp.imageSubresource = {desc_.format.aspect, s.level, s.layer, 1};
            cp.imageExtent = {lv.width, lv.height, desc_.image_type == VK_IMAGE_TYPE_3D ? lv.depth : 1};
            vkCmdCopyImageToBuffer(cmd, desc_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
        }
        ImageBarrier(cmd, desc_.image, desc_.format.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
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
    });
    ctx_.InvalidateHostBuffer(rb);
    const u8* gpu = static_cast<const u8*>(rb.mapped);
    std::vector<u8> cpu;
    AuditResult result = AuditResult::Match;
    CpuConvertOptions opt;
    opt.threads = 1;
    for (std::size_t i = 0; i < surfaces_.size(); ++i) {
        const Surface& s = surfaces_[i];
        const BlockLinearSurface bs = BlSurface(s.level);
        const u64 bytes = bs.LinearBytes();
        cpu.assign(bytes, 0);
        if (!CpuDeswizzle(bs, storage + s.offset, cpu.data(), LinearLayout::Tight(bs), nullptr, opt)) {
            result = AuditResult::Failed;
            break;
        }
        compared += bytes;
        const u8* g = gpu + offs[i];
        if (std::memcmp(g, cpu.data(), bytes) == 0) {
            continue;
        }
        result = AuditResult::Mismatch;
        AuditMismatch m;
        m.level = s.level;
        m.layer = s.layer;
        const u32 wb = bs.WidthBytes();
        const u64 slice = static_cast<u64>(wb) * bs.height_blocks;
        bool first = true;
        for (u64 b = 0; b < bytes; ++b) {
            if (g[b] == cpu[b]) {
                continue;
            }
            ++m.bytes_differ;
            if (g[b] == 0) {
                ++m.gpu_zero_cpu_data;
            }
            if (first) {
                m.first_offset = b;
                m.first_gpu = g[b];
                m.first_cpu = cpu[b];
                first = false;
            }
            const u32 z = static_cast<u32>(b / slice);
            const u32 y = static_cast<u32>((b % slice) / wb);
            const u32 x = static_cast<u32>((b % wb) / bs.bytes_per_block);
            m.x0 = std::min(m.x0, x);
            m.y0 = std::min(m.y0, y);
            m.z0 = std::min(m.z0, z);
            m.x1 = std::max(m.x1, x);
            m.y1 = std::max(m.y1, y);
            m.z1 = std::max(m.z1, z);
        }
        out.push_back(m);
    }
    ctx_.DestroyHostBuffer(rb);
    return result;
}

TextureContent::Stats TextureContent::GetStats() const {
    return stats_;
}

} // namespace NvnVk::Tex
