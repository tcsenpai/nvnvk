// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Helpers shared by test_astc.cpp and bench_astc.cpp: RGBA8 test images, decode + read back.

#pragma once

#include <vk_mem_alloc.h>

#include <cstring>
#include <vector>

#include "texture/astc_decoder.h"
#include "texture/vk_util.h"

namespace tt {

using namespace NvnVk; // Vulkan commands are NvnVk:: pointers (nvn_vk_dispatch.h)

struct RgbaImage {
    VkImage image{};
    VmaAllocation alloc{};
    VkImageView view{};
    NvnVk::u32 w{}, h{}, layers{};

    bool Create(NvnVk::Context& ctx, NvnVk::u32 width, NvnVk::u32 height, NvnVk::u32 layer_count) {
        using namespace NvnVk;
        w = width;
        h = height;
        layers = layer_count;
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo aci{};
        aci.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(ctx.allocator, &ici, &aci, &image, &alloc, nullptr) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        return vkCreateImageView(ctx.device, &vci, nullptr, &view) == VK_SUCCESS;
    }
    void Destroy(NvnVk::Context& ctx) {
        if (view) vkDestroyImageView(ctx.device, view, nullptr);
        if (image) vmaDestroyImage(ctx.allocator, image, alloc);
        view = nullptr;
        image = nullptr;
    }
    /// UNDEFINED -> GENERAL, cleared to the sentinel (1,2,3,4).
    void RecordPrepare(VkCommandBuffer cmd) const {
        using namespace NvnVk;
        Tex::ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers, VK_IMAGE_LAYOUT_UNDEFINED,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkClearColorValue c{};
        c.float32[0] = 1.0f / 255.0f;
        c.float32[1] = 2.0f / 255.0f;
        c.float32[2] = 3.0f / 255.0f;
        c.float32[3] = 4.0f / 255.0f;
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
        vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &r);
        Tex::ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    }
    /// Copies GENERAL image contents into `buf` (tightly packed w*h*4 per layer).
    void RecordReadback(VkCommandBuffer cmd, VkBuffer buf) const {
        using namespace NvnVk;
        Tex::ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers, VK_IMAGE_LAYOUT_GENERAL,
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                          VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
        cp.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &cp);
    }
};

/// One decode through the GPU kernel, either into a fresh RGBA8 image (read back through a buffer) or into a linear
/// buffer. `base` carries everything except the source buffer / destination; the destination is pre-filled with the
/// sentinel (1,2,3,4) so untouched texels are detectable. `out` receives layers * dst_h * dst_w * 4 bytes.
inline bool GpuDecode(NvnVk::Context& ctx, NvnVk::Tex::AstcDecoder& dec, NvnVk::Tex::AstcDecoder::Params base,
                      const std::vector<NvnVk::u8>& blocks, NvnVk::u32 dst_w, NvnVk::u32 dst_h, bool buffer_mode,
                      std::vector<NvnVk::u8>& out, double* gpu_ms = nullptr) {
    using namespace NvnVk;
    using namespace NvnVk::Tex;
    DeviceBuffer src;
    if (!DeviceBuffer::Create(ctx, blocks.size(), true, src)) return false;
    std::memcpy(src.mapped, blocks.data(), blocks.size());
    base.src = src.buffer;
    base.src_offset = 0;
    base.src_address = 0;
    const u64 bytes = static_cast<u64>(dst_w) * dst_h * 4 * base.layers;
    out.assign(bytes, 0);
    ResourceScope scope;
    bool ok = true;
    (void)gpu_ms;
    if (buffer_mode) {
        DeviceBuffer dst;
        if (!DeviceBuffer::Create(ctx, bytes, true, dst)) {
            src.Destroy(ctx);
            return false;
        }
        for (u64 i = 0; i < bytes; i += 4) {
            const u8 s[4] = {1, 2, 3, 4};
            std::memcpy(static_cast<u8*>(dst.mapped) + i, s, 4);
        }
        base.dst = VK_NULL_HANDLE;
        base.dst_buffer = dst.buffer;
        base.dst_buffer_offset = 0;
        base.dst_row_pitch_bytes = dst_w * 4;
        base.dst_layer_stride_bytes = static_cast<u64>(dst_w) * dst_h * 4;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            BarrierHostToDevice(cmd);
            ok = dec.Record(cmd, scope, base);
            BarrierComputeToTransfer(cmd);
        });
        std::memcpy(out.data(), dst.mapped, bytes);
        dst.Destroy(ctx);
    } else {
        RgbaImage img;
        if (!img.Create(ctx, dst_w, dst_h, base.layers)) {
            src.Destroy(ctx);
            return false;
        }
        DeviceBuffer rb;
        if (!DeviceBuffer::Create(ctx, bytes, true, rb)) {
            img.Destroy(ctx);
            src.Destroy(ctx);
            return false;
        }
        base.dst = img.view;
        base.dst_buffer = VK_NULL_HANDLE;
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            img.RecordPrepare(cmd);
            BarrierHostToDevice(cmd);
            ok = dec.Record(cmd, scope, base);
            // The layers are read back as one packed block of layers * (w*h*4): copy layer by layer.
            ImageBarrier(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.layers, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT);
            for (u32 l = 0; l < img.layers; ++l) {
                VkBufferImageCopy cp{};
                cp.bufferOffset = static_cast<u64>(l) * dst_w * dst_h * 4;
                cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1};
                cp.imageExtent = {dst_w, dst_h, 1};
                vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &cp);
            }
        });
        std::memcpy(out.data(), rb.mapped, bytes);
        rb.Destroy(ctx);
        img.Destroy(ctx);
    }
    scope.Release(ctx);
    src.Destroy(ctx);
    return ok;
}

} // namespace tt
