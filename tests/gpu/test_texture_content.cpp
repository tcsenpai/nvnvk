// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>
#include <random>
#include <vector>

#include <vk_mem_alloc.h>

#include "astc_reference.h"
#include "gpu_test_util.h"
#include "test_framework.h"
#include "catalog/nvn_types.h"
#include "texture/block_linear_cpu.h"
#include "texture/guest_write_registry.h"
#include "texture/texture_content.h"
#include "texture/write_tracker_source.h"
#include "texture_layout.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
namespace TL = NvnVk::TextureLayout;
using tt::HostMem;

namespace {

/// DirtySource that behaves like the write tracker: a log of (sequence, range) writes; the first Poll of a cursor sees all.
class FakeDirty final : public DirtySource {
public:
    size_t PollRuns(u64 offset, u64 len, u64& cursor, std::vector<DirtyRun>& runs) override {
        runs.clear();
        size_t pages = 0;
        const u64 now = seq_;
        for (const Entry& e : log_) {
            if (e.seq <= cursor) continue;
            const u64 a = std::max(e.off, offset), b = std::min(e.off + e.len, offset + len);
            if (a < b) {
                runs.push_back({a, b - a});
                pages += (b - a + 4095) / 4096;
            }
        }
        cursor = now;
        ++polls;
        return pages;
    }
    void MarkDirty(u64 offset, u64 len) override { Write(offset, len); }
    void Write(u64 offset, u64 len) { log_.push_back({++seq_, offset & ~4095ull, ((offset + len + 4095) & ~4095ull) - (offset & ~4095ull)}); }
    u64 polls{};

private:
    struct Entry {
        u64 seq, off, len;
    };
    u64 seq_ = 1;
    std::vector<Entry> log_{{1, 0, ~0ull >> 1}};
};

struct Case {
    const char* name;
    u32 format;
    u32 target;
    s32 w, h, d;
    s32 levels;
    bool linear;
    bool no_storage; // image without STORAGE usage: forces the staging path
};

struct TestTex {
    VkImage image{};
    VmaAllocation alloc{};
    DeviceTexFormat dev;
    TL::Layout layout;
    u32 type_layers{};
    VkImageType image_type{};
    VkImageUsageFlags usage{};
    VkImageCreateFlags flags{};
};

bool MakeImage(Context& ctx, const Case& c, TestTex& t, bool allow_emulated = false) {
    t.dev = ResolveDeviceFormat(ctx, c.format);
    if (!t.dev.supported || (t.dev.emulation != Emulation::None && !allow_emulated)) return false;
    TL::TextureParams p;
    p.target = c.target;
    p.format = c.format;
    p.flags = c.linear ? TL::kFlagLinear : 0;
    p.width = c.w;
    p.height = c.h;
    p.depth = c.d;
    p.levels = c.levels;
    t.layout = TL::ComputeLayout(p);
    if (!t.layout.valid) {
        std::fprintf(stderr, "layout invalid for %s: %s\n", c.name, t.layout.error);
        return false;
    }
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.flags = t.dev.create_flags;
    t.image_type = c.target == TL::kTarget3D ? VK_IMAGE_TYPE_3D : (c.target == TL::kTarget1D || c.target == TL::kTarget1DArray ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D);
    if (c.target == TL::kTargetCubemap) ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    t.flags = ici.flags;
    ici.imageType = t.image_type;
    ici.format = t.dev.storage_image;
    ici.extent = {static_cast<u32>(c.w), static_cast<u32>(std::max(1, c.h)), c.target == TL::kTarget3D ? static_cast<u32>(c.d) : 1u};
    ici.mipLevels = static_cast<u32>(c.levels);
    ici.arrayLayers = c.target == TL::kTarget3D ? 1 : t.layout.layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    t.usage = t.dev.usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (c.no_storage) t.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    t.usage &= ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (t.dev.fmt->IsDepthStencil()) t.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
    ici.usage = t.usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    return vmaCreateImage(ctx.allocator, &ici, &aci, &t.image, &t.alloc, nullptr) == VK_SUCCESS;
}

u64 TightBytes(const TL::Layout& l, u32 level) {
    const auto& lv = l.level[level];
    return static_cast<u64>(lv.width_blocks) * lv.height_blocks * lv.depth * l.format->bytes_per_block;
}

BlockLinearSurface Surf(const TL::Layout& l, u32 level) {
    const auto& lv = l.level[level];
    return {lv.width_blocks, lv.height_blocks, lv.depth, l.format->bytes_per_block, lv.tile_h_log2, lv.tile_d_log2};
}

/// Expected tight linear data of one surface, from the current pool contents (CPU deswizzle: independent of the GPU code).
std::vector<u8> Expected(const TL::Layout& l, const u8* pool, u32 level, u32 layer) {
    std::vector<u8> out(TightBytes(l, level));
    const u8* src = pool + TL::LevelLayerOffset(l, level, layer);
    const auto& lv = l.level[level];
    if (l.linear) {
        const u32 wb = lv.width_blocks * l.format->bytes_per_block;
        for (u32 y = 0; y < lv.height_blocks; ++y) std::memcpy(out.data() + y * wb, src + static_cast<u64>(y) * l.stride, wb);
        return out;
    }
    const BlockLinearSurface s = Surf(l, level);
    CpuDeswizzle(s, src, out.data(), LinearLayout::Tight(s), nullptr, {CpuConvertOptions::Impl::Reference, 1});
    return out;
}

void ReadbackAndCompare(Context& ctx, TestTex& t, const Case& c, const u8* pool, VkImageLayout& layout, const char* what) {
    u64 total = 0;
    std::vector<u64> offs;
    for (u32 layer = 0; layer < t.layout.layers; ++layer)
        for (u32 level = 0; level < t.layout.levels; ++level) {
            offs.push_back(total);
            total += (TightBytes(t.layout, level) + 15) & ~15ull;
        }
    DeviceBuffer rb;
    CHECK(DeviceBuffer::Create(ctx, total, true, rb));
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        ImageBarrier(cmd, t.image, t.dev.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS, layout,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        size_t i = 0;
        for (u32 layer = 0; layer < t.layout.layers; ++layer)
            for (u32 level = 0; level < t.layout.levels; ++level, ++i) {
                const auto& lv = t.layout.level[level];
                VkBufferImageCopy cp{};
                cp.bufferOffset = offs[i];
                cp.imageSubresource = {t.dev.aspect, level, c.target == TL::kTarget3D ? 0u : layer, 1};
                cp.imageExtent = {lv.width, lv.height, c.target == TL::kTarget3D ? lv.depth : 1};
                vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
            }
    });
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    size_t i = 0;
    bool ok = true;
    for (u32 layer = 0; layer < t.layout.layers; ++layer)
        for (u32 level = 0; level < t.layout.levels; ++level, ++i) {
            const std::vector<u8> exp = Expected(t.layout, pool, level, layer);
            if (std::memcmp(exp.data(), static_cast<u8*>(rb.mapped) + offs[i], exp.size()) != 0) {
                std::fprintf(stderr, "  %s [%s]: mismatch at level %u layer %u (%zu bytes)\n", c.name, what, level, layer,
                             exp.size());
                ok = false;
            }
        }
    CHECK(ok);
    rb.Destroy(ctx);
}

void RunCase(Context& ctx, TextureUploader& up, const Case& c) {
    TestTex t;
    if (!MakeImage(ctx, c, t)) {
        std::fprintf(stderr, "  %s: skipped (format unsupported / emulated on this device)\n", c.name);
        return;
    }
    HostMem pool((t.layout.size + 0x3fff) & ~0x1fffull, ctx);
    CHECK(pool.ok);
    if (!pool.ok) return;
    std::mt19937 rng(c.format * 131 + c.w);
    pool.FillRandom(rng, t.layout.size);

    auto dirty = std::make_shared<FakeDirty>();
    ContentDesc d;
    d.image = t.image;
    d.image_type = t.image_type;
    d.image_usage = t.usage;
    d.image_flags = t.flags;
    d.width = c.w;
    d.height = c.h;
    d.depth = c.d;
    d.format = t.dev;
    d.layout = t.layout;
    d.storage_address = pool.buf.address;
    d.storage_buffer = pool.buf.buffer;
    d.dirty = dirty;
    auto content = TextureContent::Create(up, d);
    CHECK(content != nullptr);
    if (!content) return;

    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    auto ensure = [&](TextureContent::Result want) {
        ResourceScope scope;
        TextureContent::Result r{};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            r = content->EnsureUpToDate(cmd, scope, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
        scope.Release(ctx);
        CHECK(r == want);
        return r;
    };
    ensure(TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "first upload");
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    ensure(TextureContent::Result::UpToDate); // nothing written since: nothing recorded

    // CPU rewrites a few pages of the storage: only those are converted, the image matches the new pool contents.
    const auto st0 = content->GetStats();
    for (int k = 0; k < 3; ++k) {
        const u64 off = (rng() % (t.layout.size / 4096 + 1)) * 4096;
        const u64 len = std::min<u64>(4096 * (1 + rng() % 2), t.layout.size - std::min(off, t.layout.size));
        if (!len) continue;
        for (u64 i = 0; i < len; i += 4) {
            const u32 v = rng();
            std::memcpy(pool.ptr + off + i, &v, std::min<u64>(4, len - i));
        }
        dirty->Write(off, len);
    }
    ensure(TextureContent::Result::Uploaded);
    const auto st1 = content->GetStats();
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "partial update");
    if (t.layout.size > 256 * 1024) {
        CHECK(st1.bytes_converted - st0.bytes_converted < t.layout.size);
        CHECK(st1.partial_surface_uploads > st0.partial_surface_uploads);
    }

    // GPU-authoritative: CPU writes are ignored until the game flushes texels.
    content->MarkGpuWritten();
    std::vector<u8> saved(pool.ptr, pool.ptr + t.layout.size);
    for (u64 i = 0; i < 4096 && i < t.layout.size; ++i) pool.ptr[i] ^= 0xff;
    dirty->Write(0, 4096);
    ensure(TextureContent::Result::UpToDate);
    content->MarkCpuWritten(0, 4096);
    ensure(TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "after flush");

    content->Destroy();
    content.reset();
    ctx.WaitIdle();
    vmaDestroyImage(ctx.allocator, t.image, t.alloc);
}

} // namespace

GPU_TEST(TextureContentUploadsAndTracksDirtyPages) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    using F = Nvn::Format;
    const Case cases[] = {
        {"RGBA8 2D 1 level", static_cast<u32>(F::RGBA8), TL::kTarget2D, 256, 192, 1, 1, false, false},
        {"RGBA8 2D mips direct", static_cast<u32>(F::RGBA8), TL::kTarget2D, 301, 177, 1, 9, false, false},
        {"RGBA8 2D mips staged", static_cast<u32>(F::RGBA8), TL::kTarget2D, 301, 177, 1, 9, false, true},
        {"R8 2D", static_cast<u32>(F::R8), TL::kTarget2D, 517, 263, 1, 5, false, false},
        {"RG8 2D staged", static_cast<u32>(F::RG8), TL::kTarget2D, 100, 90, 1, 4, false, true},
        {"RGBA16F", static_cast<u32>(F::RGBA16F), TL::kTarget2D, 128, 128, 1, 6, false, false},
        {"RGBA32F", static_cast<u32>(F::RGBA32F), TL::kTarget2D, 64, 64, 1, 3, false, false},
        {"RGBA8 array", static_cast<u32>(F::RGBA8), TL::kTarget2DArray, 128, 64, 5, 4, false, false},
        {"RGBA8 cube", static_cast<u32>(F::RGBA8), TL::kTargetCubemap, 128, 128, 1, 6, false, false},
        {"RGBA8 cube staged", static_cast<u32>(F::RGBA8), TL::kTargetCubemap, 64, 64, 1, 5, false, true},
        {"RGBA8 3D", static_cast<u32>(F::RGBA8), TL::kTarget3D, 64, 48, 20, 4, false, false},
        {"RGBA8 3D staged", static_cast<u32>(F::RGBA8), TL::kTarget3D, 32, 32, 12, 3, false, true},
        {"RGBA8 1D", static_cast<u32>(F::RGBA8), TL::kTarget1D, 700, 1, 1, 5, false, false},
        {"RGBA8 pitch-linear", static_cast<u32>(F::RGBA8), TL::kTarget2D, 300, 200, 1, 1, true, false},
        {"BC1 2D mips", static_cast<u32>(F::RGB_DXT1), TL::kTarget2D, 512, 512, 1, 10, false, false},
        {"BC1 staged", static_cast<u32>(F::RGB_DXT1), TL::kTarget2D, 300, 150, 1, 7, false, true},
        {"BC7 2D mips", static_cast<u32>(F::BPTC_UNORM), TL::kTarget2D, 1024, 512, 1, 11, false, false},
        {"BC4 2D", static_cast<u32>(F::RGTC1_UNORM), TL::kTarget2D, 256, 256, 1, 9, false, false},
        {"BC5 array", static_cast<u32>(F::RGTC2_UNORM), TL::kTarget2DArray, 128, 128, 3, 6, false, false},
        {"RGBA8 big", static_cast<u32>(F::RGBA8), TL::kTarget2D, 2048, 2048, 1, 1, false, false},
        {"RGBA8 big staged", static_cast<u32>(F::RGBA8), TL::kTarget2D, 2048, 2048, 1, 1, false, true},
    };
    for (const Case& c : cases) {
        std::fprintf(stderr, "  case %s\n", c.name);
        RunCase(ctx, *up, c);
    }
}

// End to end with the real write tracker: mprotect + SIGSEGV marks the pages the "game CPU" wrote, only those are converted.
GPU_TEST(TextureContentWithRealWriteTracker) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    const Case c{"BC7 mips (tracked)", static_cast<u32>(Nvn::Format::BPTC_UNORM), TL::kTarget2D, 1024, 1024, 1, 11, false, false};
    TestTex t;
    if (!MakeImage(ctx, c, t)) {
        CHECK(false);
        return;
    }
    const u64 pool_size = (t.layout.size + 0xfffff) & ~0xfffffull;
    HostMem pool(pool_size, ctx);
    CHECK(pool.ok);
    std::mt19937 rng(99);
    pool.FillRandom(rng, t.layout.size);
    WriteTracker& tracker = WriteTracker::Instance();
    const auto range = tracker.Register(pool.ptr, pool_size);
    CHECK(range != 0);
    if (!range) return;
    auto src = std::make_shared<WriteTrackerSource>(range);
    ContentDesc d;
    d.image = t.image;
    d.image_type = t.image_type;
    d.image_usage = t.usage;
    d.image_flags = t.flags;
    d.width = c.w;
    d.height = c.h;
    d.depth = 1;
    d.format = t.dev;
    d.layout = t.layout;
    d.storage_address = pool.buf.address;
    d.storage_buffer = pool.buf.buffer;
    d.dirty = src;
    auto content = TextureContent::Create(*up, d);
    CHECK(content != nullptr);
    if (!content) return;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    auto ensure = [&]() {
        ResourceScope scope;
        TextureContent::Result r{};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            r = content->EnsureUpToDate(cmd, scope, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
        scope.Release(ctx);
        return r;
    };
    CHECK(ensure() == TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "tracked first upload");
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    CHECK(ensure() == TextureContent::Result::UpToDate); // nothing was written since: no work
    const auto st0 = content->GetStats();
    // The CPU writes a few pages (plain stores through the registered mapping fault once each).
    for (int k = 0; k < 5; ++k) {
        const u64 page = rng() % (t.layout.size / 4096);
        u32 v = rng();
        std::memcpy(pool.ptr + page * 4096 + 8, &v, 4);
    }
    CHECK(ensure() == TextureContent::Result::Uploaded);
    const auto st1 = content->GetStats();
    CHECK(st1.bytes_converted - st0.bytes_converted < t.layout.size / 4);
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "tracked partial update");
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    CHECK(ensure() == TextureContent::Result::UpToDate);
    // a software hint (nvnTextureFlushTexels style) is picked up too
    u32 w = 0x12345678;
    std::memcpy(pool.ptr + 4096 * 3, &w, 4);
    content->MarkCpuWritten(4096 * 3, 4096);
    CHECK(ensure() == TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, t, c, pool.ptr, layout, "tracked hint");
    content->Destroy();
    content.reset();
    ctx.WaitIdle();
    tracker.Unregister(range);
    vmaDestroyImage(ctx.allocator, t.image, t.alloc);
}

// ASTC on a device without ASTC: block-linear blocks -> deswizzle -> compute decode -> RGBA8 image, compared with the
// independent CPU reference decoder (tests/astc_reference.h), full upload and tile-row partial updates.
GPU_TEST(TextureContentAstcEmulation) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    using F = Nvn::Format;
    struct A {
        u32 format;
        u32 bw, bh;
        bool srgb;
        s32 w, h, levels;
        bool no_storage;
    };
    const A cases[] = {
        {static_cast<u32>(F::RGBA_ASTC_4x4), 4, 4, false, 128, 100, 6, false},
        {static_cast<u32>(F::RGBA_ASTC_6x6), 6, 6, false, 300, 250, 6, false},
        {static_cast<u32>(F::RGBA_ASTC_8x8_SRGB), 8, 8, true, 257, 255, 5, false},
        {static_cast<u32>(F::RGBA_ASTC_12x12), 12, 12, false, 400, 330, 4, false},
        {static_cast<u32>(F::RGBA_ASTC_5x4), 5, 4, false, 211, 113, 4, true},
        {static_cast<u32>(F::RGBA_ASTC_10x6_SRGB), 10, 6, true, 333, 301, 3, true},
    };
    for (const A& a : cases) {
        Case c{"astc", a.format, TL::kTarget2D, a.w, a.h, 1, a.levels, false, a.no_storage};
        TestTex t;
        if (!MakeImage(ctx, c, t, true)) {
            std::fprintf(stderr, "  ASTC format %u: device resolves it natively or unsupported: skipped\n", a.format);
            continue;
        }
        CHECK(t.dev.emulation == Emulation::AstcToRgba8);
        HostMem pool((t.layout.size + 0x3fff) & ~0x1fffull, ctx);
        CHECK(pool.ok);
        AstcRef::Rng rng(a.format * 7919);
        // valid random blocks per level, swizzled into the pool; expected RGBA8 per level from the reference decoder
        std::vector<std::vector<u8>> expected(t.layout.levels);
        std::vector<std::vector<u8>> linear(t.layout.levels);
        auto fill_level = [&](u32 level) {
            const auto& lv = t.layout.level[level];
            const BlockLinearSurface s = Surf(t.layout, level);
            linear[level].resize(TightBytes(t.layout, level));
            for (u64 b = 0; b < linear[level].size() / 16; ++b) AstcRef::GenerateBlock(rng, a.bw, a.bh, true, &linear[level][b * 16]);
            ReferenceSwizzle(s, pool.ptr + t.layout.level[level].offset, linear[level].data(), LinearLayout::Tight(s));
            expected[level].resize(static_cast<u64>(lv.width) * lv.height * 4);
            AstcRef::DecodeImage(linear[level].data(), a.bw, a.bh, lv.width, lv.height, lv.width_blocks, a.srgb,
                                 expected[level].data());
        };
        for (u32 level = 0; level < t.layout.levels; ++level) fill_level(level);
        auto dirty = std::make_shared<FakeDirty>();
        ContentDesc d;
        d.image = t.image;
        d.image_type = t.image_type;
        d.image_usage = t.usage;
        d.image_flags = t.flags;
    d.image_flags = t.flags;
        d.width = a.w;
        d.height = a.h;
        d.format = t.dev;
        d.layout = t.layout;
        d.storage_address = pool.buf.address;
        d.storage_buffer = pool.buf.buffer;
        d.dirty = dirty;
        auto content = TextureContent::Create(*up, d);
        CHECK(content != nullptr);
        if (!content) continue;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        auto ensure = [&]() {
            ResourceScope scope;
            TextureContent::Result r{};
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                r = content->EnsureUpToDate(cmd, scope, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            });
            scope.Release(ctx);
            return r;
        };
        auto compare = [&](const char* what) {
            u64 total = 0;
            std::vector<u64> offs;
            for (u32 level = 0; level < t.layout.levels; ++level) {
                offs.push_back(total);
                total += expected[level].size();
            }
            DeviceBuffer rb;
            CHECK(DeviceBuffer::Create(ctx, total, true, rb));
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                ImageBarrier(cmd, t.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS,
                             layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                for (u32 level = 0; level < t.layout.levels; ++level) {
                    const auto& lv = t.layout.level[level];
                    VkBufferImageCopy cp{};
                    cp.bufferOffset = offs[level];
                    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                    cp.imageExtent = {lv.width, lv.height, 1};
                    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
                }
            });
            layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            for (u32 level = 0; level < t.layout.levels; ++level) {
                const bool same = !std::memcmp(expected[level].data(), static_cast<u8*>(rb.mapped) + offs[level], expected[level].size());
                if (!same) std::fprintf(stderr, "  ASTC %ux%u %s: level %u differs [%s]\n", a.bw, a.bh, a.srgb ? "sRGB" : "", level, what);
                CHECK(same);
            }
            rb.Destroy(ctx);
        };
        CHECK(ensure() == TextureContent::Result::Uploaded);
        compare("full");
        // The CPU overwrites two pages of level 0 with arbitrary bytes (mostly invalid blocks -> error colour on both sides).
        const auto st0 = content->GetStats();
        const u64 off0 = t.layout.level[0].offset;
        const u64 size0 = t.layout.level[0].size;
        for (int k = 0; k < 2; ++k) {
            const u64 page_off = off0 + (rng.Below(static_cast<unsigned>(size0 / 4096))) * 4096;
            for (u64 i = 0; i < 4096; ++i) pool.ptr[page_off + i] = static_cast<u8>(rng.Next());
            dirty->Write(page_off, 4096);
        }
        {
            const BlockLinearSurface s0 = Surf(t.layout, 0);
            const auto& lv = t.layout.level[0];
            CpuDeswizzle(s0, pool.ptr + off0, linear[0].data(), LinearLayout::Tight(s0), nullptr,
                         {CpuConvertOptions::Impl::Reference, 1});
            AstcRef::DecodeImage(linear[0].data(), a.bw, a.bh, lv.width, lv.height, lv.width_blocks, a.srgb, expected[0].data());
        }
        CHECK(ensure() == TextureContent::Result::Uploaded);
        const auto st1 = content->GetStats();
        CHECK(st1.bytes_converted - st0.bytes_converted < size0);
        compare("partial rewrite");
        content->Destroy();
        content.reset();
        ctx.WaitIdle();
        vmaDestroyImage(ctx.allocator, t.image, t.alloc);
    }
}

// Depth/stencil: DEPTH24_STENCIL8 needs the plane split (Tegra Z24<<8|S8 words), the others are plain copies.
GPU_TEST(TextureContentDepthStencil) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    using F = Nvn::Format;
    struct D {
        F format;
        s32 w, h, levels;
    };
    for (const D& dcase : {D{F::DEPTH24_STENCIL8, 190, 101, 4}, D{F::DEPTH24, 64, 33, 3}, D{F::DEPTH32F, 100, 50, 3},
                           D{F::DEPTH16, 77, 41, 3}, D{F::STENCIL8, 61, 40, 3}}) {
        Case c{"depth", static_cast<u32>(dcase.format), TL::kTarget2D, dcase.w, dcase.h, 1, dcase.levels, false, true};
        TestTex t;
        if (!MakeImage(ctx, c, t, true)) {
            std::fprintf(stderr, "  depth format %u unsupported here: skipped\n", c.format);
            continue;
        }
        if (t.dev.emulation == Emulation::D32S8ToD32S8Planar) continue;
        HostMem pool((t.layout.size + 0x3fff) & ~0x1fffull, ctx);
        CHECK(pool.ok);
        std::mt19937 rng(c.format);
        pool.FillRandom(rng, t.layout.size);
        auto dirty = std::make_shared<FakeDirty>();
        ContentDesc d;
        d.image = t.image;
        d.image_type = t.image_type;
        d.image_usage = t.usage;
        d.image_flags = t.flags;
        d.width = c.w;
        d.height = c.h;
        d.format = t.dev;
        d.layout = t.layout;
        d.storage_address = pool.buf.address;
        d.storage_buffer = pool.buf.buffer;
        d.dirty = dirty;
        auto content = TextureContent::Create(*up, d);
        CHECK(content != nullptr);
        if (!content) continue;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        ResourceScope scope;
        TextureContent::Result r{};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) { r = content->EnsureUpToDate(cmd, scope, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); });
        scope.Release(ctx);
        CHECK(r == TextureContent::Result::Uploaded);
        // read back every level, per aspect
        const bool has_s = t.dev.aspect & VK_IMAGE_ASPECT_STENCIL_BIT;
        const bool has_d = t.dev.aspect & VK_IMAGE_ASPECT_DEPTH_BIT;
        for (u32 level = 0; level < t.layout.levels; ++level) {
            const auto& lv = t.layout.level[level];
            const u64 texels = static_cast<u64>(lv.width) * lv.height;
            DeviceBuffer rb;
            CHECK(DeviceBuffer::Create(ctx, texels * 8 + 64, true, rb));
            const u64 s_off = texels * 4;
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                ImageBarrier(cmd, t.image, t.dev.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS, layout,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                if (has_d) {
                    VkBufferImageCopy cp{};
                    cp.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, level, 0, 1};
                    cp.imageExtent = {lv.width, lv.height, 1};
                    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
                }
                if (has_s) {
                    VkBufferImageCopy cp{};
                    cp.bufferOffset = s_off;
                    cp.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, level, 0, 1};
                    cp.imageExtent = {lv.width, lv.height, 1};
                    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
                }
            });
            layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            const std::vector<u8> exp = Expected(t.layout, pool.ptr, level, 0); // tight guest words / texels
            bool ok = true;
            const u8* got = static_cast<const u8*>(rb.mapped);
            if (t.dev.emulation == Emulation::D24S8ToD24S8Planar) {
                for (u64 i = 0; i < texels && ok; ++i) {
                    u32 w;
                    std::memcpy(&w, exp.data() + i * 4, 4);
                    u32 gd;
                    std::memcpy(&gd, got + i * 4, 4);
                    ok = (gd & 0xffffff) == (w >> 8) && got[s_off + i] == (w & 0xff); // Z24Hi_S8Lo
                }
            } else if (t.dev.emulation == Emulation::None) {
                const u32 bpt = t.layout.format->bytes_per_block;
                if (t.dev.fmt->nvn_format == static_cast<u32>(F::DEPTH24)) {
                    for (u64 i = 0; i < texels && ok; ++i) {
                        u32 w, gd;
                        std::memcpy(&w, exp.data() + i * 4, 4);
                        std::memcpy(&gd, got + i * 4, 4);
                        ok = (gd & 0xffffff) == (w & 0xffffff);
                    }
                } else if (t.dev.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
                    ok = !std::memcmp(exp.data(), got + s_off, texels);
                } else {
                    ok = !std::memcmp(exp.data(), got, texels * bpt);
                }
            }
            if (!ok) std::fprintf(stderr, "  depth format %u level %u mismatch\n", c.format, level);
            CHECK(ok);
            rb.Destroy(ctx);
        }
        content->Destroy();
        content.reset();
        ctx.WaitIdle();
        vmaDestroyImage(ctx.allocator, t.image, t.alloc);
    }
}

// Placed resources: two textures (different formats/sizes) over the same pool memory, plus a neighbour sharing a 4 KiB page.
// Each keeps its own cursors, so one CPU write updates every texture that covers it, and only those.
GPU_TEST(TextureContentAliasedTexturesAreIndependent) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    using F = Nvn::Format;
    HostMem pool(8u << 20, ctx);
    CHECK(pool.ok);
    std::mt19937 rng(77);
    pool.FillRandom(rng, 8u << 20);
    auto dirty = std::make_shared<FakeDirty>();
    struct T {
        Case c;
        u64 offset;
        TestTex t;
        std::unique_ptr<TextureContent> content;
        VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED};
    };
    // a: RGBA8 128x128 at 0; b: BC7 256x256 at 0 (same bytes, different format); c: R8 64x64 at 0x200 offset after a's first page (shares a page with a).
    std::vector<T> ts(3);
    ts[0].c = {"a", static_cast<u32>(F::RGBA8), TL::kTarget2D, 128, 128, 1, 1, false, true};
    ts[0].offset = 0;
    ts[1].c = {"b", static_cast<u32>(F::BPTC_UNORM), TL::kTarget2D, 256, 256, 1, 1, false, true};
    ts[1].offset = 0;
    ts[2].c = {"c", static_cast<u32>(F::R8), TL::kTarget2D, 64, 64, 1, 1, false, true};
    ts[2].offset = 1u << 20;
    for (T& t : ts) {
        CHECK(MakeImage(ctx, t.c, t.t));
        ContentDesc d;
        d.image = t.t.image;
        d.image_type = t.t.image_type;
        d.image_usage = t.t.usage;
        d.image_flags = t.t.flags;
        d.width = t.c.w;
        d.height = t.c.h;
        d.format = t.t.dev;
        d.layout = t.t.layout;
        d.storage_address = pool.buf.address + t.offset;
        d.storage_buffer = pool.buf.buffer;
        d.storage_buffer_offset = t.offset;
        d.dirty = dirty;
        d.dirty_base = t.offset;
        t.content = TextureContent::Create(*up, d);
        CHECK(t.content != nullptr);
    }
    auto ensure = [&](T& t) {
        ResourceScope scope;
        TextureContent::Result r{};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) { r = t.content->EnsureUpToDate(cmd, scope, t.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); });
        scope.Release(ctx);
        return r;
    };
    for (T& t : ts) CHECK(ensure(t) == TextureContent::Result::Uploaded);
    for (T& t : ts) CHECK(ensure(t) == TextureContent::Result::UpToDate);
    // CPU writes inside the shared bytes: both aliasing textures update, the unrelated one does not.
    pool.ptr[8192] ^= 0x5a;
    dirty->Write(8192, 1);
    CHECK(ensure(ts[0]) == TextureContent::Result::Uploaded);
    CHECK(ensure(ts[1]) == TextureContent::Result::Uploaded);
    CHECK(ensure(ts[2]) == TextureContent::Result::UpToDate);
    // Reading again changes nothing (each cursor advanced independently).
    CHECK(ensure(ts[0]) == TextureContent::Result::UpToDate);
    CHECK(ensure(ts[1]) == TextureContent::Result::UpToDate);
    // The GPU owns texture a now: further CPU writes only reach b.
    ts[0].content->MarkGpuWritten();
    pool.ptr[100] ^= 1;
    dirty->Write(100, 1);
    CHECK(ensure(ts[0]) == TextureContent::Result::UpToDate);
    CHECK(ensure(ts[1]) == TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, ts[1].t, ts[1].c, pool.ptr, ts[1].layout, "aliased b");
    for (T& t : ts) {
        t.content->Destroy();
        t.content.reset();
    }
    ctx.WaitIdle();
    for (T& t : ts) vmaDestroyImage(ctx.allocator, t.t.image, t.t.alloc);
}

// The game's file reads (fsp-srv ReadFile -> HLERequestContext::WriteBuffer -> Core::Memory::WriteBlock) store through the
// physical backing mapping, not through the fastmem arena the tracker protects: the tracker never sees them. The guest write
// registry (fed by Core::Memory's host-memory observer) is the fix; this is the end to end proof with a real texture.
GPU_TEST(TextureContentHostWritesReachTheTrackerThroughTheGuestRegistry) {
    auto up = TextureUploader::Create(ctx);
    CHECK(up != nullptr);
    if (!up) return;
    const Case c{"BC7 streamed", static_cast<u32>(Nvn::Format::BPTC_UNORM), TL::kTarget2D, 512, 512, 1, 4, false, false};
    TestTex t;
    if (!MakeImage(ctx, c, t)) {
        CHECK(false);
        return;
    }
    const u64 pool_size = (t.layout.size + 0xfffff) & ~0xfffffull;
    const int fd = memfd_create("host_write_hook", 0);
    CHECK(fd >= 0 && ftruncate(fd, static_cast<off_t>(pool_size)) == 0);
    u8* arena = static_cast<u8*>(mmap(nullptr, pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));   // tracked, imported
    u8* backing = static_cast<u8*>(mmap(nullptr, pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)); // HLE writes here
    CHECK(arena != MAP_FAILED && backing != MAP_FAILED);
    DeviceBuffer buf;
    CHECK(DeviceBuffer::Import(ctx, arena, pool_size, buf));
    std::mt19937 rng(7);
    for (u64 i = 0; i < t.layout.size; i += 4) {
        const u32 v = rng();
        std::memcpy(backing + i, &v, std::min<u64>(4, pool_size - i));
    }
    constexpr u64 kGuest = 0x20'0000'0000ull;
    WriteTracker& tracker = WriteTracker::Instance();
    const auto range = tracker.Register(arena, pool_size);
    CHECK(range != 0);
    CHECK(GuestWriteRegistry::Instance().Add(kGuest, pool_size, range));
    ContentDesc d;
    d.image = t.image;
    d.image_type = t.image_type;
    d.image_usage = t.usage;
    d.image_flags = t.flags;
    d.width = c.w;
    d.height = c.h;
    d.depth = 1;
    d.format = t.dev;
    d.layout = t.layout;
    d.storage_address = buf.address;
    d.storage_buffer = buf.buffer;
    d.dirty = std::make_shared<WriteTrackerSource>(range);
    auto content = TextureContent::Create(*up, d);
    CHECK(content != nullptr);
    if (!content) return;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    auto ensure = [&]() {
        ResourceScope scope;
        TextureContent::Result r{};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            r = content->EnsureUpToDate(cmd, scope, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        });
        scope.Release(ctx);
        return r;
    };
    CHECK(ensure() == TextureContent::Result::Uploaded);
    ReadbackAndCompare(ctx, t, c, backing, layout, "first upload");
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    CHECK(ensure() == TextureContent::Result::UpToDate);

    // Streaming: the file service overwrites a few ranges of the texture storage (through the backing mapping).
    struct Range {
        u64 off, len;
    };
    const Range streamed[] = {{3 * 4096 + 100, 5000}, {40 * 4096, 4096}, {t.layout.size - 3000, 3000}};
    for (const Range& r : streamed) {
        for (u64 i = 0; i < r.len; ++i) backing[r.off + i] = static_cast<u8>(rng());
    }
    CHECK(ensure() == TextureContent::Result::UpToDate); // before the fix: the image stays stale although memory changed

    const auto s0 = GuestWriteRegistry::Instance().GetStats();
    const auto t0 = content->GetStats();
    for (const Range& r : streamed) GuestWriteRegistry::Instance().OnHostWrite(kGuest + r.off, r.len);
    const auto s1 = GuestWriteRegistry::Instance().GetStats();
    CHECK_EQ(s1.host_writes_hit, s0.host_writes_hit + 3); // "dirty via hook" counters
    CHECK(s1.host_write_pages >= s0.host_write_pages + 3);
    CHECK(ensure() == TextureContent::Result::Uploaded);
    const auto t1 = content->GetStats();
    CHECK(t1.bytes_converted - t0.bytes_converted < t.layout.size / 4); // only the dirty pages were converted
    ReadbackAndCompare(ctx, t, c, backing, layout, "after the hook");
    layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    CHECK(ensure() == TextureContent::Result::UpToDate);

    content->Destroy();
    content.reset();
    ctx.WaitIdle();
    GuestWriteRegistry::Instance().Remove(range);
    tracker.Unregister(range);
    buf.Destroy(ctx);
    vmaDestroyImage(ctx.allocator, t.image, t.alloc);
    munmap(arena, pool_size);
    munmap(backing, pool_size);
    close(fd);
}
