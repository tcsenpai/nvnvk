// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/astc_decoder.h"

#include "nvn_vk_log.h"
#include "texture/shaders/spirv/astc_decode.spv.inc"
#include "texture/shaders/spirv/astc_decode_buf.spv.inc"

namespace NvnVk::Tex {

namespace {
struct PushConstants { // mirrors `PC` in shaders/astc_decode_core.glsl
    u64 src;
    u64 dst;
    u64 src_layer_stride;
    u64 dst_layer_stride;
    u32 block_w, block_h;
    u32 width, height;
    u32 dst_x, dst_y;
    u32 layers;
    u32 src_row_blocks;
    u32 dst_row_pitch;
    u32 error_color;
    u32 srgb;
    u32 pad;
};
static_assert(sizeof(PushConstants) == 80);

constexpr u32 kGroup = 8; // 8x8 blocks per workgroup (see local_size in the shader)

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

VkDeviceAddress BufferAddress(Context& ctx, VkBuffer buffer) {
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer;
    return vkGetBufferDeviceAddress(ctx.device, &info);
}
} // namespace

std::unique_ptr<AstcDecoder> AstcDecoder::Create(Context& ctx) {
    std::unique_ptr<AstcDecoder> d(new AstcDecoder(ctx));
    d->to_image_ = MakeKernel(ctx, "astc_decode", kSpv_astc_decode, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE});
    d->to_buffer_ = MakeKernel(ctx, "astc_decode_buf", kSpv_astc_decode_buf, {});
    if (!d->to_image_ || !d->to_buffer_) {
        return nullptr;
    }
    return d;
}

AstcDecoder::~AstcDecoder() = default;

bool AstcDecoder::IsSupportedBlockSize(u32 w, u32 h) {
    static constexpr u32 kSizes[14][2] = {{4, 4},  {5, 4},  {5, 5},  {6, 5},   {6, 6},   {8, 5},  {8, 6},
                                          {8, 8},  {10, 5}, {10, 6}, {10, 8},  {10, 10}, {12, 10}, {12, 12}};
    for (const auto& s : kSizes) {
        if (s[0] == w && s[1] == h) {
            return true;
        }
    }
    return false;
}

bool AstcDecoder::Record(VkCommandBuffer cmd, ResourceScope& scope, const Params& p) {
    auto fail = [](const char* why) {
        NVNVK_LOG_ERROR("AstcDecoder: %s", why);
        return false;
    };
    if (!IsSupportedBlockSize(p.block_w, p.block_h)) {
        return fail("unsupported ASTC block size");
    }
    if (p.width == 0 || p.height == 0 || p.layers == 0) {
        return true; // nothing to decode
    }
    const u32 blocks_x = (p.width + p.block_w - 1) / p.block_w;
    const u32 blocks_y = (p.height + p.block_h - 1) / p.block_h;
    if (p.src_row_blocks < blocks_x) {
        return fail("src_row_blocks smaller than the blocks per row of the decoded region");
    }
    if (p.layers > 1 && (p.src_layer_stride_bytes % 16 || p.src_layer_stride_bytes == 0)) {
        return fail("src_layer_stride_bytes must be a non-zero multiple of 16");
    }
    VkDeviceAddress src = p.src_address;
    if (!src) {
        if (!p.src) {
            return fail("no source buffer");
        }
        src = BufferAddress(ctx_, p.src) + p.src_offset;
    }
    if (src % 16) {
        return fail("source blocks must be 16 byte aligned");
    }
    const bool image_mode = p.dst != VK_NULL_HANDLE;
    const bool buffer_mode = p.dst_buffer != VK_NULL_HANDLE || p.dst_buffer_address != 0;
    if (image_mode == buffer_mode) {
        return fail("exactly one of dst (image) or dst_buffer / dst_buffer_address must be set");
    }
    PushConstants pc{};
    pc.src = src;
    pc.src_layer_stride = p.src_layer_stride_bytes;
    pc.block_w = p.block_w;
    pc.block_h = p.block_h;
    pc.width = p.width;
    pc.height = p.height;
    pc.dst_x = p.dst_x;
    pc.dst_y = p.dst_y;
    pc.layers = p.layers;
    pc.src_row_blocks = p.src_row_blocks;
    pc.error_color = p.error_color;
    pc.srgb = p.srgb ? 1u : 0u;
    const u32 gx = (blocks_x + kGroup - 1) / kGroup;
    const u32 gy = (blocks_y + kGroup - 1) / kGroup;
    if (image_mode) {
        ComputeKernel::Binding b;
        b.view = p.dst;
        b.layout = VK_IMAGE_LAYOUT_GENERAL;
        to_image_->Record(cmd, scope, &pc, sizeof(pc), std::span<const ComputeKernel::Binding>(&b, 1), gx, gy, p.layers);
        return true;
    }
    if (p.dst_row_pitch_bytes % 4 || p.dst_row_pitch_bytes < (p.dst_x + p.width) * 4ull) {
        return fail("dst_row_pitch_bytes must be a multiple of 4 and cover dst_x + width texels");
    }
    if (p.layers > 1 && (p.dst_layer_stride_bytes % 4 || p.dst_layer_stride_bytes == 0)) {
        return fail("dst_layer_stride_bytes must be a non-zero multiple of 4");
    }
    VkDeviceAddress dst = p.dst_buffer_address;
    if (!dst) {
        dst = BufferAddress(ctx_, p.dst_buffer) + p.dst_buffer_offset;
    }
    if (dst % 4) {
        return fail("destination buffer address must be 4 byte aligned");
    }
    pc.dst = dst;
    pc.dst_layer_stride = p.dst_layer_stride_bytes;
    pc.dst_row_pitch = p.dst_row_pitch_bytes;
    to_buffer_->Record(cmd, scope, &pc, sizeof(pc), {}, gx, gy, p.layers);
    return true;
}

} // namespace NvnVk::Tex
