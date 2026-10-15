// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Vulkan compute implementation of the block-linear conversion. The swizzled side is always reached through a buffer
// device address (the imported pool memory or a staging buffer); the linear side is either a buffer (row pitch a
// multiple of 16 bytes) or a storage image written directly as unsigned-integer texels.

#pragma once

#include <memory>

#include "nvn_vk_context.h"
#include "texture/block_linear.h"
#include "texture/vk_compute.h"

namespace NvnVk::Tex {

class BlockLinearGpu {
public:
    static std::unique_ptr<BlockLinearGpu> Create(Context& ctx);
    ~BlockLinearGpu();

    struct BufferJob {
        VkDeviceAddress swizzled{};   ///< address of GOB 0 of the surface (16-byte aligned)
        BlockLinearSurface surface;
        VkDeviceAddress linear{};     ///< 16-byte aligned
        LinearLayout layout{};        ///< row_pitch and slice_pitch multiples of 16; row_pitch >= round_up(WidthBytes, 16)
        GobRange range{0, ~0ull};     ///< GOBs to convert (clamped to the surface)
    };
    /// block-linear -> linear buffer. Bytes between the end of a row and the pitch may be overwritten with garbage.
    bool RecordDeswizzleToBuffer(VkCommandBuffer cmd, ResourceScope& scope, const BufferJob& job);
    /// linear buffer -> block-linear (writes the padding of partially covered 16-byte sectors too).
    bool RecordSwizzleFromBuffer(VkCommandBuffer cmd, ResourceScope& scope, const BufferJob& job);

    struct ImageJob {
        VkDeviceAddress swizzled{};
        BlockLinearSurface surface;
        /// Storage image view (layout GENERAL) with an unsigned-integer format of bytes_per_block (R8/R16/R32/RG32/RGBA32 UI);
        /// 2D_ARRAY (base layer = layer to write) or, if `is_3d`, a 3D view. For BC/ASTC images this is a block-texel
        /// view of one mip level (VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT).
        VkImageView view{};
        bool is_3d{};
        GobRange range{0, ~0ull};
    };
    bool RecordDeswizzleToImage(VkCommandBuffer cmd, ResourceScope& scope, const ImageJob& job);

    /// Unsigned integer view format for a block size (1,2,4,8,16 bytes), VK_FORMAT_UNDEFINED otherwise.
    [[nodiscard]] static VkFormat UintFormat(u32 bytes_per_block);

private:
    explicit BlockLinearGpu(Context& c) : ctx_(c) {}
    bool Dispatch(VkCommandBuffer cmd, ResourceScope& scope, ComputeKernel& kernel, const BlockLinearSurface& s, VkDeviceAddress swizzled,
                  VkDeviceAddress linear, const LinearLayout& l, GobRange range, const ComputeKernel::Binding* image);

    Context& ctx_;
    std::unique_ptr<ComputeKernel> to_linear_, to_swizzled_, to_image2d_, to_image3d_;
};

} // namespace NvnVk::Tex
