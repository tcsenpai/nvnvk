// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Vendor interop (NVX) with the platform's resource manager ("NvRm"): the surface description that
// nvnTextureGetNvRmSurfaceNVX hands to media libraries, which program the guest's video engines (decoder output, image
// compositor) to write frames straight into an NVN texture's storage.
//
// The layout of NvRmSurface and the colour-format codes were read from what a real NVN 16.2 driver stores (which bytes it
// writes for which texture); nothing here comes from a header. Fields the driver zeroes and never fills stay reserved.
// Pure functions: no Vulkan, no guest memory (unit-tested).

#pragma once

#include <cstddef>
#include <cstdint>

#include "texture_layout.h"

namespace NvnVk::NvRm {

/// Layout codes of NvRmSurface::layout.
inline constexpr std::uint32_t kLayoutPitch = 1;
inline constexpr std::uint32_t kLayoutBlockLinear = 3;
/// Memory kind the driver reports for block-linear surfaces (generic 16Bx2); pitch surfaces report 0.
inline constexpr std::uint32_t kKindGeneric16Bx2 = 0xfe;

/// The 0x58-byte NvRmSurface as the driver fills it (the driver zeroes all of it first).
struct Surface {
    std::uint32_t width;             ///< 0x00 texels of the base level
    std::uint32_t height;            ///< 0x04
    std::uint64_t color_format;      ///< 0x08 NvColorFormat code (0 for formats the driver does not translate)
    std::uint32_t layout;            ///< 0x10 kLayoutPitch / kLayoutBlockLinear (0: neither, e.g. buffer textures)
    std::uint32_t pitch;             ///< 0x14 bytes per row (block linear: padded to whole 64-byte GOB widths)
    std::uint32_t mem_handle;        ///< 0x18 NvRmMemHandle (the guest OS's nvmap handle) of the texture's memory pool
    std::uint32_t offset;            ///< 0x1c byte offset of the texture inside that memory
    std::uint32_t kind;              ///< 0x20 kKindGeneric16Bx2 for block linear, 0 otherwise
    std::uint32_t block_height_log2; ///< 0x24 tile height of the base level in GOBs (log2)
    std::uint8_t reserved0[0x10];    ///< 0x28 zero
    std::uint64_t size;              ///< 0x38 bytes of the base-level surface (whole tiles)
    std::uint8_t reserved1[0x18];    ///< 0x40 zero
};
static_assert(sizeof(Surface) == 0x58);
static_assert(offsetof(Surface, color_format) == 0x08 && offsetof(Surface, mem_handle) == 0x18 &&
              offsetof(Surface, block_height_log2) == 0x24 && offsetof(Surface, size) == 0x38);

/// NvColorFormat code the driver reports for an NVN format (0 = not translated by the driver).
[[nodiscard]] std::uint64_t ColorFormat(std::uint32_t nvn_format);

/// The surface of the base level of a texture with these parameters, placed at `offset` inside the memory of `mem_handle`.
[[nodiscard]] Surface DescribeTexture(const TextureLayout::TextureParams& params, std::uint32_t mem_handle,
                                      std::uint64_t offset);

} // namespace NvnVk::NvRm
