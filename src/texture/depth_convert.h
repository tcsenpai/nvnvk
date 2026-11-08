// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Depth/stencil emulation conversions (compute) between the Tegra packed Z24S8 word and what Vulkan buffer<->image
// copies of depth/stencil aspects use. The source is a linear buffer of tightly packed 32-bit words (one per texel); the
// matching vkCmdCopyBufferToImage / vkCmdCopyImageToBuffer with the DEPTH and STENCIL aspects is done by the caller.
//
// Tegra Z24S8 word layouts (verified against Eden's code and deko3d, see docs/texture-backing.md):
//   Z24Hi_S8Lo  (hardware depth format 0x14, NVN DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8): word = Z24 << 8 | S8,
//               i.e. stencil = byte 0 (bits 7:0), depth = bits 31:8;
//   S8Hi_Z24Lo  (hardware depth format 0x16, "S8Z24"): word = S8 << 24 | Z24, stencil = byte 3, depth = bits 23:0.
// X8_D24 (NVN DEPTH24, Vulkan's depth-aspect copy format of D24_UNORM_S8_UINT): word = Z24 in bits 23:0, bits 31:24 unused.
// Depth is UNORM: z = d24 / (2^24 - 1). Stencil is one byte per texel in a separate tightly packed array.
//
// Float conversions are exact and defined independently of the device's fp division (computed with integers):
//   d24 -> float32 :  RN_even(d24 / 16777215)        (IEEE round to nearest even of the exact quotient)
//   float32 -> d24 :  RN_even(f * 16777215) clamped to [0, 16777215]; f <= 0 (incl. -0, denormals), NaN -> 0; f >= 1 -> 16777215
// (Vulkan leaves ties of unorm conversions implementation defined; the reverse direction uses ties-to-even.)
//
// Record() does not insert barriers. src and dst_depth may be the same address (in-place, one word per texel), partial
// overlaps are not allowed. Two kernels with identical results: depth_convert.comp (shaderInt64 + storageBuffer8BitAccess
// + shaderInt8) and depth_convert_u32.comp (32-bit integers only, stencil bytes via word atomics; texel_count < 2^31),
// used when the device lacks one of those (Adreno: the Qualcomm driver has no shaderInt64, Turnip no 8-bit storage) or
// when NVNVK_DEPTH_CONVERT_U32=1.

#pragma once

#include <memory>

#include "nvn_vk_context.h"
#include "texture/vk_compute.h"

namespace NvnVk::Tex {

class DepthConvert {
public:
    enum class Mode : u32 {
        /// src: Tegra Z24S8 words. dst_depth: X8_D24 words (Z24 in bits 23:0, upper byte 0). dst_stencil (optional, 0 =
        /// skip): stencil bytes. For devices with a native D24S8 format.
        S8D24ToDepth24AndStencil = 0,
        /// src: Tegra Z24S8 words. dst_depth: float32 depth = d24 / 16777215. dst_stencil optional. For the
        /// D32_SFLOAT_S8_UINT fallback.
        S8D24ToD32FAndStencil = 1,
        /// src: X8_D24 words (upper byte ignored). dst_depth: float32 words. (DEPTH24 on a D32_SFLOAT fallback.)
        Depth24ToD32F = 2,
        /// Reverse of S8D24ToDepth24AndStencil. src: X8_D24 words; src_stencil: stencil bytes (0 = stencil 0).
        /// dst_depth: Tegra Z24S8 words. (Reading D24S8 back to guest memory.)
        Depth24AndStencilToS8D24 = 3,
        /// Reverse of S8D24ToD32FAndStencil. src: float32 depth; src_stencil bytes (0 = 0); dst_depth: Z24S8 words.
        D32FAndStencilToS8D24 = 4,
        /// Reverse of Depth24ToD32F. src: float32 depth. dst_depth: X8_D24 words (upper byte 0).
        D32FToDepth24 = 5,
    };
    enum class WordLayout : u32 {
        Z24Hi_S8Lo = 0, ///< word = Z24 << 8 | S8 (NVN DEPTH24_STENCIL8)
        S8Hi_Z24Lo = 1, ///< word = S8 << 24 | Z24
    };
    struct Params {
        Mode mode{};
        WordLayout layout{WordLayout::Z24Hi_S8Lo}; ///< only used by the modes involving Z24S8 words
        VkDeviceAddress src{};          ///< 4 byte aligned
        VkDeviceAddress src_stencil{};  ///< pack modes: stencil bytes (0 = all zero)
        VkDeviceAddress dst_depth{};    ///< 4 byte aligned
        VkDeviceAddress dst_stencil{};  ///< split modes: stencil bytes (0 = not written)
        u64 texel_count{};
    };

    /// nullptr (after logging) when the kernel cannot be created.
    static std::unique_ptr<DepthConvert> Create(Context& ctx);
    ~DepthConvert();

    /// Returns false (after logging, nothing recorded) for invalid parameters.
    bool Record(VkCommandBuffer cmd, ResourceScope& scope, const Params& params);

private:
    explicit DepthConvert(Context& c) : ctx_(c) {}

    Context& ctx_;
    std::unique_ptr<ComputeKernel> kernel_;
    bool u32_ = false; ///< the 32-bit kernel (depth_convert_u32.comp) is in use
};

} // namespace NvnVk::Tex
