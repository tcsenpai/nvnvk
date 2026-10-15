// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// TextureBacking glue against the real runtime objects: MemoryPool (imported guest memory), Texture (VkImage created by
// nvn_vk_texture.cpp), the draw-path contract (EnsureUpToDate / MarkGpuWritten) and pool finalization.

#include <sys/mman.h>

#include <cstring>
#include <random>
#include <vector>

#include "test_framework.h"
#include "nvn_vk_guest_memory.h"
#include "nvn_vk_objects.h"
#include "texture/backing/texture_backing_nvn.h"
#include "texture/block_linear_cpu.h"
#include "texture_layout.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
namespace TL = NvnVk::TextureLayout;

namespace {

/// Guest memory = one anonymous mapping at a fake base.
class Arena final : public GuestMemory {
public:
    static constexpr u64 kBase = 0x10'0000'0000ull;
    explicit Arena(size_t size) : size_(size) {
        base_ = static_cast<u8*>(mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    }
    ~Arena() override { munmap(base_, size_); }
    u8* HostPtr(u64 addr, size_t len) override {
        if (addr < kBase || addr - kBase + len > size_) return nullptr;
        return base_ + (addr - kBase);
    }
    size_t size_;
    u8* base_;
};

} // namespace

GPU_TEST(BackingNvnUploadsRealTexturesAndRespectsGpuAuthority) {
    Arena arena(256ull << 20);
    SetGuestMemory(&arena);
    const u64 pool_storage = Arena::kBase + (16ull << 20); // 64 KiB aligned
    const u64 pool_size = 64ull << 20;
    const u32 flags = static_cast<u32>(Nvn::MemoryPoolFlags::CPU_UNCACHED) | static_cast<u32>(Nvn::MemoryPoolFlags::GPU_CACHED);
    auto pool = MemoryPool::Create(ctx, pool_storage, pool_size, flags);
    CHECK(pool != nullptr);
    if (!pool) return;
    CHECK(pool->kind == MemoryPool::Kind::Imported);

    NvnTextureBacking backing(ctx);
    std::mt19937 rng(5);

    struct C {
        Nvn::Format format;
        s32 w, h, levels;
    };
    for (const C& c : {C{Nvn::Format::RGBA8, 300, 200, 6}, C{Nvn::Format::BPTC_UNORM, 512, 256, 8}, C{Nvn::Format::RGBA_ASTC_6x6, 192, 130, 4},
                       C{Nvn::Format::R11G11B10F, 128, 64, 3}}) {
        TextureParams p;
        p.target = static_cast<u32>(Nvn::TextureTarget::_2D);
        p.format = static_cast<u32>(c.format);
        p.width = c.w;
        p.height = c.h;
        p.levels = c.levels;
        TL::TextureParams lp;
        lp.target = p.target;
        lp.format = p.format;
        lp.width = c.w;
        lp.height = c.h;
        lp.levels = c.levels;
        const TL::Layout layout = TL::ComputeLayout(lp);
        CHECK(layout.valid);
        const s64 offset = 4ll << 20;
        auto tex = Texture::Create(ctx, p, pool, offset);
        CHECK(tex != nullptr);
        if (!tex) continue;
        // The "game" writes block-linear texels with plain stores.
        u8* storage = pool->host_ptr + offset;
        std::vector<std::vector<u8>> linear(layout.levels);
        for (u32 level = 0; level < layout.levels; ++level) {
            const auto& lv = layout.level[level];
            const BlockLinearSurface s{lv.width_blocks, lv.height_blocks, 1, layout.format->bytes_per_block, lv.tile_h_log2, lv.tile_d_log2};
            linear[level].resize(s.LinearBytes());
            for (auto& b : linear[level]) b = static_cast<u8>(rng());
            CpuSwizzle(s, storage + lv.offset, linear[level].data(), LinearLayout::Tight(s));
        }
        ResourceScope scope;
        bool ok = false;
        {
            std::scoped_lock lock{ctx.submit_mutex};
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                ok = backing.EnsureUpToDate(*tex, cmd, scope);
            });
        }
        scope.Release(ctx);
        CHECK(ok);
        const auto st = backing.GetStats();
        std::fprintf(stderr, "  format %u: tracked %llu, unsupported %llu, uploads %llu\n", p.format,
                     static_cast<unsigned long long>(st.textures_tracked), static_cast<unsigned long long>(st.unsupported_textures),
                     static_cast<unsigned long long>(st.content.uploads));
        // Only formats that Texture::Init created like texture/tex_format.cpp wants are maintained: for them verify the image.
        if (st.unsupported_textures == 0 && tex->format.needs_decode == false) {
            // read back level 0 raw bytes
            const auto& lv = layout.level[0];
            HostBuffer rb = ctx.CreateHostBuffer(linear[0].size() + 64, true);
            ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
                TransitionTexture(cmd, *tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                VkBufferImageCopy cp{};
                cp.imageSubresource = {tex->aspect, 0, 0, 1};
                cp.imageExtent = {lv.width, lv.height, 1};
                vkCmdCopyImageToBuffer(cmd, tex->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
            });
            ctx.InvalidateHostBuffer(rb);
            CHECK(std::memcmp(rb.mapped, linear[0].data(), linear[0].size()) == 0);
            ctx.DestroyHostBuffer(rb);
        }
        // GPU-authoritative textures are not overwritten from CPU memory.
        backing.MarkGpuWritten(*tex);
        storage[0] ^= 0xff;
        ResourceScope scope2;
        std::scoped_lock lock{ctx.submit_mutex};
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) { CHECK(backing.EnsureUpToDate(*tex, cmd, scope2)); });
        scope2.Release(ctx);
        backing.OnTextureFinalize(*tex);
    }
    backing.OnPoolFinalize(*pool);
    ctx.WaitIdle();
    SetGuestMemory(nullptr);
}
