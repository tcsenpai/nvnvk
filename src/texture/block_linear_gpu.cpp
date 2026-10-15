// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/block_linear_gpu.h"

#include <algorithm>
#include <bit>

#include "texture/shaders/spirv/bl_deswizzle_buf.spv.inc"
#include "texture/shaders/spirv/bl_deswizzle_img2d.spv.inc"
#include "texture/shaders/spirv/bl_deswizzle_img3d.spv.inc"
#include "texture/shaders/spirv/bl_swizzle_buf.spv.inc"

namespace NvnVk::Tex {

namespace {
struct PushConstants {
    u64 swizzled;
    u64 linear;
    u32 gobs_x, tiles_y, tile_h_log2, tile_d_log2;
    u32 width_bytes, height, depth, row_pitch, slice_pitch;
    u32 gob_begin, gob_count, bpb_log2;
};
static_assert(sizeof(PushConstants) == 64);

template <std::size_t N>
std::unique_ptr<ComputeKernel> MakeKernel(Context& ctx, const char* name, const unsigned int (&spv)[N],
                                          std::vector<VkDescriptorType> bindings) {
    ComputeKernel::Desc d;
    d.name = name;
    d.spirv = spv;
    d.spirv_words = N;
    d.bindings = std::move(bindings);
    d.push_constant_bytes = sizeof(PushConstants);
    return ComputeKernel::Create(ctx, d);
}

constexpr u32 kGroupSize = 128;      // invocations = sectors per workgroup
constexpr u32 kGobsPerGroup = kGroupSize / kSectorsPerGob;
constexpr u32 kMaxGroupsX = 32768;
} // namespace

std::unique_ptr<BlockLinearGpu> BlockLinearGpu::Create(Context& ctx) {
    std::unique_ptr<BlockLinearGpu> g(new BlockLinearGpu(ctx));
    g->to_linear_ = MakeKernel(ctx, "bl_deswizzle_buf", kSpv_bl_deswizzle_buf, {});
    g->to_swizzled_ = MakeKernel(ctx, "bl_swizzle_buf", kSpv_bl_swizzle_buf, {});
    g->to_image2d_ = MakeKernel(ctx, "bl_deswizzle_img2d", kSpv_bl_deswizzle_img2d, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    g->to_image3d_ = MakeKernel(ctx, "bl_deswizzle_img3d", kSpv_bl_deswizzle_img3d, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    if (!g->to_linear_ || !g->to_swizzled_ || !g->to_image2d_ || !g->to_image3d_) {
        return nullptr;
    }
    return g;
}

BlockLinearGpu::~BlockLinearGpu() = default;

VkFormat BlockLinearGpu::UintFormat(u32 bpb) {
    switch (bpb) {
    case 1: return VK_FORMAT_R8_UINT;
    case 2: return VK_FORMAT_R16_UINT;
    case 4: return VK_FORMAT_R32_UINT;
    case 8: return VK_FORMAT_R32G32_UINT;
    case 16: return VK_FORMAT_R32G32B32A32_UINT;
    default: return VK_FORMAT_UNDEFINED;
    }
}

bool BlockLinearGpu::Dispatch(VkCommandBuffer cmd, ResourceScope& scope, ComputeKernel& kernel, const BlockLinearSurface& s,
                              VkDeviceAddress swizzled, VkDeviceAddress linear, const LinearLayout& l, GobRange range,
                              const ComputeKernel::Binding* image) {
    if (!s.Valid()) {
        NVNVK_LOG_ERROR("BlockLinearGpu: invalid surface %ux%ux%u bpb %u", s.width_blocks, s.height_blocks, s.depth,
                        s.bytes_per_block);
        return false;
    }
    const u64 total = s.TotalGobs();
    const u64 first = std::min(range.first, total);
    const u64 count = std::min(range.count, total - first);
    if (count == 0) {
        return true;
    }
    if (total >= (1ull << 32) || l.row_pitch % 16 || l.slice_pitch % 16 || l.slice_pitch >= (1ull << 32)) {
        NVNVK_LOG_ERROR("BlockLinearGpu: unsupported geometry (pitches must be multiples of 16 and < 4 GiB)");
        return false;
    }
    PushConstants pc{};
    pc.swizzled = swizzled;
    pc.linear = linear;
    pc.gobs_x = s.GobsX();
    pc.tiles_y = s.TilesY();
    pc.tile_h_log2 = s.tile_h_log2;
    pc.tile_d_log2 = s.tile_d_log2;
    pc.width_bytes = s.WidthBytes();
    pc.height = s.height_blocks;
    pc.depth = s.depth;
    pc.row_pitch = l.row_pitch;
    pc.slice_pitch = static_cast<u32>(l.slice_pitch);
    pc.bpb_log2 = static_cast<u32>(std::countr_zero(s.bytes_per_block));
    // The shader indexes invocations with 32 bits: split larger GOB ranges.
    const u64 gobs_per_dispatch = 1ull << 26; // keeps groups * 128 invocations below 2^32
    for (u64 done = 0; done < count; done += gobs_per_dispatch) {
        const u64 n = std::min(gobs_per_dispatch, count - done);
        pc.gob_begin = static_cast<u32>(first + done);
        pc.gob_count = static_cast<u32>(n);
        const u64 groups = (n + kGobsPerGroup - 1) / kGobsPerGroup;
        const u32 gx = static_cast<u32>(std::min<u64>(groups, kMaxGroupsX));
        const u32 gy = static_cast<u32>((groups + kMaxGroupsX - 1) / kMaxGroupsX);
        kernel.Record(cmd, scope, &pc, sizeof(pc), image ? std::span<const ComputeKernel::Binding>(image, 1)
                                                  : std::span<const ComputeKernel::Binding>(),
                      gx, gy, 1);
    }
    return true;
}

bool BlockLinearGpu::RecordDeswizzleToBuffer(VkCommandBuffer cmd, ResourceScope& scope, const BufferJob& j) {
    return Dispatch(cmd, scope, *to_linear_, j.surface, j.swizzled, j.linear, j.layout, j.range, nullptr);
}

bool BlockLinearGpu::RecordSwizzleFromBuffer(VkCommandBuffer cmd, ResourceScope& scope, const BufferJob& j) {
    return Dispatch(cmd, scope, *to_swizzled_, j.surface, j.swizzled, j.linear, j.layout, j.range, nullptr);
}

bool BlockLinearGpu::RecordDeswizzleToImage(VkCommandBuffer cmd, ResourceScope& scope, const ImageJob& j) {
    ComputeKernel::Binding b;
    b.view = j.view;
    b.layout = VK_IMAGE_LAYOUT_GENERAL;
    return Dispatch(cmd, scope, j.is_3d ? *to_image3d_ : *to_image2d_, j.surface, j.swizzled, 0, LinearLayout{}, j.range, &b);
}

} // namespace NvnVk::Tex
