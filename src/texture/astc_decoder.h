// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// GPU decode of ASTC LDR 2D textures (all 14 block sizes 4x4..12x12, UNORM and sRGB flavours, 16 bytes per block)
// into RGBA8 for devices without ASTC support. Input: a LINEAR block buffer (row-major by block, layers back to
// back), i.e. the output of the block-linear de-swizzle pass. Output: an RGBA8 storage image (2D_ARRAY view of the
// layer range, layout GENERAL) or a linear RGBA8 buffer.
//
// Decoding contract (bit-exact, verified texel by texel against tests/astc_reference.h and, as an independent
// oracle, ARM's astcenc over millions of random blocks, see docs/texture-backing.md):
//  * every texel is the 16 bit interpolation C = (C0*(64-w)+C1*w+32)>>6 (C0/C1 = endpoint*257), converted to 8 bit
//    as (C+128)/257 (round to nearest). This is identical to the ASTC sRGB rule ("(e<<8)|0x80, top 8 bits") for
//    all endpoint/weight values, so UNORM and sRGB textures use the same arithmetic; `srgb` only changes void-extent
//    (constant colour) blocks, whose 16 bit colour is reduced to its top 8 bits in sRGB mode (round(C/257) in UNORM
//    mode). The sRGB-ness itself is applied later by sampling/viewing the RGBA8 data as RGBA8_SRGB.
//  * Anything the LDR profile cannot decode yields the ASTC error colour (Params::error_color, default magenta
//    0xFFFF00FF = R 255, G 0, B 255, A 255): illegal/reserved encodings (bad block mode, weight grid larger than the
//    block, <6 colour levels, >18 colour integers, 4 partitions with dual plane, bad void-extent coordinates, ...)
//    and HDR void-extent blocks. A block using an HDR colour endpoint mode (2, 3, 7, 11, 14, 15) yields the error
//    colour for the texels of the partition that uses it. HDR is NOT decoded (documented limitation, not faked).
//  * Texels outside width x height (partial edge blocks) are not written.
//
// Record() does not insert barriers: the caller makes the source buffer writes visible to compute and transitions
// the destination image to GENERAL / orders later reads.

#pragma once

#include <memory>

#include "nvn_vk_context.h"
#include "texture/vk_compute.h"

namespace NvnVk::Tex {

class AstcDecoder {
public:
    static constexpr u32 kErrorColorMagenta = 0xFFFF00FFu; ///< packed RGBA8, R in the low byte

    struct Params {
        /// Source blocks. Either `src` (+ `src_offset`, buffer created with SHADER_DEVICE_ADDRESS usage) or, if
        /// non-zero, `src_address` (the address of block (0,0); `src`/`src_offset` are then ignored). 16 byte aligned.
        VkBuffer src{};
        VkDeviceSize src_offset{};
        VkDeviceAddress src_address{};

        u32 block_w{}, block_h{};   ///< one of the 14 ASTC 2D block sizes
        u32 width{}, height{};      ///< texels of the decoded region (its edge blocks are clipped to this)
        u32 layers{1};
        u32 src_row_blocks{};       ///< blocks per source row, >= ceil(width / block_w)
        u64 src_layer_stride_bytes{}; ///< multiple of 16

        /// Destination, exactly one of:
        ///  * image mode: `dst` = RGBA8 UNORM storage view, VK_IMAGE_VIEW_TYPE_2D_ARRAY of exactly the layer range
        ///    (layer i of the source -> array layer i of the view), layout GENERAL;
        ///  * buffer mode: `dst_buffer` (+ offset) or `dst_buffer_address`: linear RGBA8, `dst_row_pitch_bytes`
        ///    (multiple of 4) per row, `dst_layer_stride_bytes` per layer. Buffer needs SHADER_DEVICE_ADDRESS.
        VkImageView dst{};
        VkBuffer dst_buffer{};
        VkDeviceSize dst_buffer_offset{};
        VkDeviceAddress dst_buffer_address{};
        u32 dst_row_pitch_bytes{};
        u64 dst_layer_stride_bytes{};

        /// Position of the region's texel (0,0) inside the destination surface (partial updates: decode only block
        /// rows [by0, by1) by advancing the source offset and setting dst_y = by0 * block_h, height = rows decoded).
        u32 dst_x{}, dst_y{};

        bool srgb{};
        u32 error_color{kErrorColorMagenta};
    };

    static std::unique_ptr<AstcDecoder> Create(Context& ctx);
    ~AstcDecoder();

    /// Records the decode. Returns false (after logging) on invalid parameters; nothing is recorded then.
    bool Record(VkCommandBuffer cmd, ResourceScope& scope, const Params& params);

    /// True for the 14 supported ASTC 2D block sizes.
    [[nodiscard]] static bool IsSupportedBlockSize(u32 block_w, u32 block_h);

private:
    explicit AstcDecoder(Context& c) : ctx_(c) {}

    Context& ctx_;
    std::unique_ptr<ComputeKernel> to_image_, to_buffer_;
};

} // namespace NvnVk::Tex
