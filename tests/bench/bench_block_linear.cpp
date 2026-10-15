// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Block-linear conversion benchmark: CPU (reference, SSE2, AVX2, AVX2 x N threads) vs GPU (buffer, direct storage image,
// buffer + vkCmdCopyBufferToImage) on 2048x2048 RGBA8, BC7 and ASTC 6x6 surfaces. Throughput = swizzled surface bytes / time.

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#include <vk_mem_alloc.h>

#include "gpu_test_util.h"
#include "texture/block_linear_cpu.h"
#include "texture/block_linear_gpu.h"
#include "texture/thread_pool.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

double Now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double BestOf(int reps, const std::function<void()>& fn) {
    double best = 1e30;
    fn(); // warm up
    for (int i = 0; i < reps; ++i) {
        const double t0 = Now();
        fn();
        best = std::min(best, Now() - t0);
    }
    return best;
}

struct Case {
    const char* name;
    BlockLinearSurface s;
    VkFormat image_format;
    u32 texel_w, texel_h, block_w, block_h;
    bool direct_image; ///< storage-image write is meaningful (the image holds the surface format itself)
};

void Report(const char* label, u64 bytes, double seconds) {
    std::printf("  %-44s %8.3f ms  %7.2f GB/s\n", label, seconds * 1e3, bytes / seconds / 1e9);
}

} // namespace

int main() {
    NvnVk::ContextCreateInfo info;
    info.preferred_device_name = "nvidia";
    auto ctx = Context::Create(info);
    if (!ctx) {
        std::printf("no Vulkan device\n");
        return 1;
    }
    auto gpu = BlockLinearGpu::Create(*ctx);
    if (!gpu) return 1;

    const Case cases[] = {
        {"RGBA8 2048x2048", {2048, 2048, 1, 4, 4, 0}, VK_FORMAT_R8G8B8A8_UNORM, 2048, 2048, 1, 1, true},
        {"BC7 2048x2048", {512, 512, 1, 16, 4, 0}, VK_FORMAT_BC7_UNORM_BLOCK, 2048, 2048, 4, 4, true},
        {"ASTC 6x6 2048x2048", {342, 342, 1, 16, 4, 0}, VK_FORMAT_R8G8B8A8_UNORM, 2048, 2048, 6, 6, false},
        {"RGBA8 256x256 (mip-sized)", {256, 256, 1, 4, 4, 0}, VK_FORMAT_R8G8B8A8_UNORM, 256, 256, 1, 1, true},
    };
    std::mt19937 rng(1);
    const u32 hw = std::thread::hardware_concurrency();
    std::printf("CPU threads in pool: %u (hardware %u), AVX2: %d\n", TaskPool::Global().Threads(), hw, CpuHasAvx2());

    for (const Case& c : cases) {
        const BlockLinearSurface& s = c.s;
        const u64 bytes = s.SizeBytes();
        std::printf("\n== %s: %u x %u blocks of %u B, swizzled %.2f MiB ==\n", c.name, s.width_blocks, s.height_blocks,
                    s.bytes_per_block, bytes / 1048576.0);
        // Rotate over K distinct surfaces (>= 192 MiB of sources) so every run reads cold data (the 4060 has 24 MiB of L2).
        const u32 K = static_cast<u32>(std::max<u64>(2, (192ull << 20) / ((bytes + 4095) & ~4095ull)));
        const u64 stride = (bytes + 4095) & ~4095ull;
        std::vector<u8> sw_all(stride * K);
        for (auto& b : sw_all) b = static_cast<u8>(rng());
        const u8* sw = sw_all.data();
        LinearLayout lin = LinearLayout::Tight(s);
        lin.row_pitch = (s.WidthBytes() + 15) & ~15u;
        lin.slice_pitch = static_cast<u64>(lin.row_pitch) * s.height_blocks;
        const u64 lin_stride = (lin.slice_pitch * s.depth + 4095) & ~4095ull;
        std::vector<u8> out_all(lin_stride * K);
        std::memset(out_all.data(), 1, out_all.size());
        u32 rot = 0;
        const int reps = 30;

        auto cpu = [&](const char* label, CpuConvertOptions::Impl impl, u32 threads, int r, bool swizzle = false) {
            CpuConvertOptions o;
            o.impl = impl;
            o.threads = threads;
            Report(label, bytes, BestOf(r, [&] {
                       rot = (rot + 1) % K;
                       if (swizzle) CpuSwizzle(s, const_cast<u8*>(sw) + rot * stride, out_all.data() + rot * lin_stride, lin, nullptr, o);
                       else CpuDeswizzle(s, sw + rot * stride, out_all.data() + rot * lin_stride, lin, nullptr, o);
                   }));
        };
        cpu("CPU reference scalar, 1 thread", CpuConvertOptions::Impl::Reference, 1, 2);
        cpu("CPU SSE2 sector, 1 thread", CpuConvertOptions::Impl::Sse2, 1, reps);
        if (CpuHasAvx2()) {
            cpu("CPU AVX2 sector, 1 thread", CpuConvertOptions::Impl::Avx2, 1, reps);
            cpu("CPU AVX2 sector, 2 threads", CpuConvertOptions::Impl::Avx2, 2, reps);
            cpu("CPU AVX2 sector, 4 threads", CpuConvertOptions::Impl::Avx2, 4, reps);
            cpu("CPU AVX2 sector, all pool threads", CpuConvertOptions::Impl::Avx2, 0, reps);
        }
        cpu("CPU AVX2 swizzle (linear->BL), all threads", CpuConvertOptions::Impl::Avx2, 0, reps, true);

        // ---- GPU: sources -------------------------------------------------------------------------------------------------
        tt::HostMem pool(stride * K, *ctx);
        if (!pool.ok) continue;
        std::memcpy(pool.ptr, sw_all.data(), stride * K);
        DeviceBuffer vram_src;
        DeviceBuffer::Create(*ctx, stride * K, false, vram_src);
        DeviceBuffer stage;
        DeviceBuffer::Create(*ctx, lin_stride * K, false, stage);
        // upload to the VRAM copy once
        {
            ResourceScope sc;
            ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
                VkBufferCopy r{0, 0, stride * K};
                vkCmdCopyBuffer(cmd, pool.buf.buffer, vram_src.buffer, 1, &r);
            });
        }
        const int N = static_cast<int>(K * 2);
        u32 cur = 0;
        auto gpu_time = [&](const char* label, const std::function<void(VkCommandBuffer, ResourceScope&)>& rec) {
            double best = 1e30;
            for (int rep = 0; rep < 6; ++rep) {
                ResourceScope sc;
                const double t0 = Now();
                ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
                    for (int i = 0; i < N; ++i) {
                        cur = static_cast<u32>(i) % K;
                        rec(cmd, sc);
                        BarrierComputeToCompute(cmd);
                    }
                });
                const double dt = (Now() - t0) / N;
                sc.Release(*ctx);
                if (rep > 0) best = std::min(best, dt);
            }
            Report(label, bytes, best);
        };
        auto to_buffer = [&](VkDeviceAddress src) {
            return [&, src](VkCommandBuffer cmd, ResourceScope& sc) {
                BlockLinearGpu::BufferJob j;
                j.swizzled = src + cur * stride;
                j.surface = s;
                j.linear = stage.address + cur * lin_stride;
                j.layout = lin;
                gpu->RecordDeswizzleToBuffer(cmd, sc, j);
            };
        };
        gpu_time("GPU -> linear buffer, src = imported host pool", to_buffer(pool.buf.address));
        gpu_time("GPU -> linear buffer, src = VRAM", to_buffer(vram_src.address));

        if (c.direct_image) {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT |
                        (c.block_w > 1 ? VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT : 0);
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = c.image_format;
            ici.extent = {c.texel_w, c.texel_h, 1};
            ici.mipLevels = 1;
            ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            VkImage image{};
            VmaAllocation alloc{};
            vmaCreateImage(ctx->allocator, &ici, &aci, &image, &alloc, nullptr);
            VkImageViewUsageCreateInfo vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            vu.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vci.pNext = &vu;
            vci.image = image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            vci.format = BlockLinearGpu::UintFormat(s.bytes_per_block);
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageView view{};
            vkCreateImageView(ctx->device, &vci, nullptr, &view);
            ctx->ImmediateSubmit([&](VkCommandBuffer cmd) {
                ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                             VK_ACCESS_2_MEMORY_WRITE_BIT);
            });
            auto to_image = [&](VkDeviceAddress src) {
                return [&, src](VkCommandBuffer cmd, ResourceScope& sc) {
                    BlockLinearGpu::ImageJob j;
                    j.swizzled = src + cur * stride;
                    j.surface = s;
                    j.view = view;
                    gpu->RecordDeswizzleToImage(cmd, sc, j);
                };
            };
            gpu_time("GPU -> storage image direct, src = host pool", to_image(pool.buf.address));
            gpu_time("GPU -> storage image direct, src = VRAM", to_image(vram_src.address));
            gpu_time("GPU -> linear buffer + vkCmdCopyBufferToImage (host)",
                     [&](VkCommandBuffer cmd, ResourceScope& sc) {
                         to_buffer(pool.buf.address)(cmd, sc);
                         BarrierComputeToTransfer(cmd);
                         VkBufferImageCopy cp{};
                         cp.bufferRowLength = lin.row_pitch / s.bytes_per_block * c.block_w;
                         cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                         cp.imageExtent = {c.texel_w, c.texel_h, 1};
                         cp.bufferOffset = cur * lin_stride;
                         vkCmdCopyBufferToImage(cmd, stage.buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                         BarrierTransferToCompute(cmd);
                     });
            vkDestroyImageView(ctx->device, view, nullptr);
            vmaDestroyImage(ctx->allocator, image, alloc);
        }
        // reverse direction on the GPU (linear buffer -> pool memory)
        gpu_time("GPU linear buffer -> block-linear (host pool)", [&](VkCommandBuffer cmd, ResourceScope& sc) {
            BlockLinearGpu::BufferJob j;
            j.swizzled = pool.buf.address + cur * stride;
            j.surface = s;
            j.linear = stage.address + cur * lin_stride;
            j.layout = lin;
            gpu->RecordSwizzleFromBuffer(cmd, sc, j);
        });
        vram_src.Destroy(*ctx);
        stage.Destroy(*ctx);
    }
    ctx->WaitIdle();
    return 0;
}
