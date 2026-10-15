// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <sys/mman.h>

#include <cstring>
#include <random>
#include <vector>

#include <vk_mem_alloc.h>

#include "gpu_test_util.h"
#include "test_framework.h"
#include "texture/block_linear.h"
#include "texture/block_linear_cpu.h"
#include "texture/block_linear_gpu.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
using namespace tt;

namespace {

std::mt19937 g_rng(2024);

BlockLinearSurface RandomGpuSurface(u32 bpb) {
    BlockLinearSurface s;
    s.bytes_per_block = bpb;
    s.width_blocks = 1 + g_rng() % 300;
    s.height_blocks = 1 + g_rng() % 300;
    s.depth = 1;
    s.tile_h_log2 = g_rng() % 6;
    s.tile_d_log2 = 0;
    return s;
}

} // namespace

GPU_TEST(BlockLinearGpuToBufferMatchesCpu) {
    auto gpu = BlockLinearGpu::Create(ctx);
    CHECK(gpu != nullptr);
    if (!gpu) return;
    HostMem pool(8u << 20, ctx); // imported "pool"
    CHECK(pool.ok);
    for (int it = 0; it < 40; ++it) {
        const u32 bpbs[] = {1, 2, 4, 8, 16};
        BlockLinearSurface s = RandomGpuSurface(bpbs[it % 5]);
        if (it % 4 == 3) {
            s.depth = 1 + g_rng() % 9;
            s.tile_d_log2 = g_rng() % 4;
        }
        if (s.SizeBytes() > pool.size) continue;
        pool.FillRandom(g_rng, s.SizeBytes());
        LinearLayout lin = LinearLayout::Tight(s);
        lin.row_pitch = (s.WidthBytes() + 15) & ~15u;
        lin.slice_pitch = static_cast<u64>(lin.row_pitch) * s.height_blocks;
        const u64 lin_bytes = lin.slice_pitch * s.depth;
        DeviceBuffer dst;
        CHECK(DeviceBuffer::Create(ctx, lin_bytes + 16, true, dst));
        std::memset(dst.mapped, 0, lin_bytes);
        GobRange range{0, ~0ull};
        if (it % 3 == 1) range = {g_rng() % s.TotalGobs(), 1 + g_rng() % 200};
        ResourceScope scope;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            BlockLinearGpu::BufferJob job;
            job.swizzled = pool.buf.address;
            job.surface = s;
            job.linear = dst.address;
            job.layout = lin;
            job.range = range;
            CHECK(gpu->RecordDeswizzleToBuffer(cmd, scope, job));
        });
        scope.Release(ctx);
        std::vector<u8> expect(lin_bytes, 0);
        std::vector<u8> cpu_full(lin_bytes, 0);
        CpuDeswizzle(s, pool.ptr, cpu_full.data(), lin);
        CpuDeswizzle(s, pool.ptr, expect.data(), lin, &range);
        // GPU may write garbage into row padding (only when the range covers the row end); compare element bytes.
        bool same = true;
        const u8* got = static_cast<const u8*>(dst.mapped);
        for (u32 z = 0; z < s.depth && same; ++z)
            for (u32 y = 0; y < s.height_blocks && same; ++y)
                same = !std::memcmp(got + z * lin.slice_pitch + y * lin.row_pitch,
                                    expect.data() + z * lin.slice_pitch + y * lin.row_pitch, s.WidthBytes());
        CHECK(same);
        dst.Destroy(ctx);
    }
}

GPU_TEST(BlockLinearGpuFromBufferMatchesCpu) {
    auto gpu = BlockLinearGpu::Create(ctx);
    CHECK(gpu != nullptr);
    if (!gpu) return;
    HostMem pool(8u << 20, ctx);
    CHECK(pool.ok);
    for (int it = 0; it < 25; ++it) {
        const u32 bpbs[] = {1, 2, 4, 8, 16};
        BlockLinearSurface s = RandomGpuSurface(bpbs[it % 5]);
        if (s.SizeBytes() > pool.size) continue;
        LinearLayout lin = LinearLayout::Tight(s);
        lin.row_pitch = (s.WidthBytes() + 15) & ~15u;
        lin.slice_pitch = static_cast<u64>(lin.row_pitch) * s.height_blocks;
        DeviceBuffer src;
        CHECK(DeviceBuffer::Create(ctx, lin.slice_pitch * s.depth + 16, true, src));
        for (u64 i = 0; i < lin.slice_pitch * s.depth; ++i) static_cast<u8*>(src.mapped)[i] = static_cast<u8>(g_rng());
        std::memset(pool.ptr, 0, s.SizeBytes());
        ResourceScope scope;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            BlockLinearGpu::BufferJob job;
            job.swizzled = pool.buf.address;
            job.surface = s;
            job.linear = src.address;
            job.layout = lin;
            CHECK(gpu->RecordSwizzleFromBuffer(cmd, scope, job));
        });
        scope.Release(ctx);
        // The real elements must match the CPU swizzle (padding bytes of the swizzled surface are unspecified).
        std::vector<u8> cpu(s.SizeBytes(), 0);
        CpuSwizzle(s, cpu.data(), static_cast<const u8*>(src.mapped), lin);
        bool same = true;
        for (u32 y = 0; y < s.height_blocks && same; ++y)
            for (u32 x = 0; x < s.width_blocks && same; ++x) {
                const u64 o = ElementOffset(s, x, y, 0);
                same = !std::memcmp(cpu.data() + o, pool.ptr + o, s.bytes_per_block);
            }
        CHECK(same);
        src.Destroy(ctx);
    }
}

namespace {
struct ImageCase {
    VkFormat format;      // image format
    u32 bpb;
    u32 block_w, block_h;
    bool compressed;
};
} // namespace

GPU_TEST(BlockLinearGpuDirectToImage) {
    auto gpu = BlockLinearGpu::Create(ctx);
    CHECK(gpu != nullptr);
    if (!gpu) return;
    HostMem pool(16u << 20, ctx);
    CHECK(pool.ok);
    const ImageCase cases[] = {
        {VK_FORMAT_R8_UNORM, 1, 1, 1, false},
        {VK_FORMAT_R8G8_UNORM, 2, 1, 1, false},
        {VK_FORMAT_R8G8B8A8_UNORM, 4, 1, 1, false},
        {VK_FORMAT_R16G16B16A16_SFLOAT, 8, 1, 1, false},
        {VK_FORMAT_R32G32B32A32_SFLOAT, 16, 1, 1, false},
        {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, 4, 4, true},
        {VK_FORMAT_BC7_UNORM_BLOCK, 16, 4, 4, true},
    };
    for (const ImageCase& c : cases) {
        const u32 w = 83, h = 61, layers = 3;
        const u32 wb = (w + c.block_w - 1) / c.block_w, hb = (h + c.block_h - 1) / c.block_h;
        BlockLinearSurface s{wb, hb, 1, c.bpb, 3, 0};

        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT | (c.compressed ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0);
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = c.format;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        VkImage image{};
        VmaAllocation alloc{};
        if (vmaCreateImage(ctx.allocator, &ici, &aci, &image, &alloc, nullptr) != VK_SUCCESS) {
            std::fprintf(stderr, "  image creation failed for format %d\n", c.format);
            CHECK(false);
            continue;
        }
        VkImageViewUsageCreateInfo vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        vu.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        std::vector<VkImageView> views(layers);
        for (u32 l = 0; l < layers; ++l) {
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.pNext = &vu;
            vci.image = image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            vci.format = BlockLinearGpu::UintFormat(c.bpb);
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, l, 1};
            CHECK_EQ(vkCreateImageView(ctx.device, &vci, nullptr, &views[l]), VK_SUCCESS);
        }
        const u64 layer_bytes = (s.SizeBytes() + 0x1ff) & ~0x1ffull;
        pool.FillRandom(g_rng, layer_bytes * layers);
        ResourceScope scope;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers, VK_IMAGE_LAYOUT_UNDEFINED,
                         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT);
            for (u32 l = 0; l < layers; ++l) {
                BlockLinearGpu::ImageJob job;
                job.swizzled = pool.buf.address + l * layer_bytes;
                job.surface = s;
                job.view = views[l];
                CHECK(gpu->RecordDeswizzleToImage(cmd, scope, job));
            }
        });
        scope.Release(ctx);
        // read back through a buffer copy
        const u64 lin_bytes = static_cast<u64>(wb) * c.bpb * hb;
        DeviceBuffer rb;
        CHECK(DeviceBuffer::Create(ctx, lin_bytes * layers, true, rb));
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy cp{};
            cp.bufferRowLength = 0;
            cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
            cp.imageExtent = {w, h, 1};
            // layers are tightly packed in the buffer: layer stride = lin_bytes
            for (u32 l = 0; l < layers; ++l) {
                cp.bufferOffset = l * lin_bytes;
                cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
                vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
            }
        });
        bool same = true;
        for (u32 l = 0; l < layers && same; ++l) {
            std::vector<u8> expect(lin_bytes);
            CpuDeswizzle(s, pool.ptr + l * layer_bytes, expect.data(), LinearLayout::Tight(s));
            same = !std::memcmp(expect.data(), static_cast<u8*>(rb.mapped) + l * lin_bytes, lin_bytes);
        }
        if (!same) std::fprintf(stderr, "  mismatch for format %d bpb %u\n", c.format, c.bpb);
        CHECK(same);
        rb.Destroy(ctx);
        for (auto v : views) vkDestroyImageView(ctx.device, v, nullptr);
        vmaDestroyImage(ctx.allocator, image, alloc);
    }
}
