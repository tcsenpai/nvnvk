// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_nvrm.h"

namespace NvnVk::NvRm {

std::uint64_t ColorFormat(std::uint32_t nvn_format) {
    // The driver's translation table, as observed: only these NVN formats get a code, sRGB variants share the linear code.
    switch (nvn_format) {
    case 0x01: // R8
        return 0x0000000F12400408ull;
    case 0x0D: // RG8
        return 0x0000000F10880710ull;
    case 0x25: // RGBA8
    case 0x38: // RGBA8_SRGB
        return 0x0000000200A62120ull;
    case 0x37: // RGBX8_SRGB
    case 0x6D: // RGBX8
        return 0x0000000214A62120ull;
    case 0x3C: // RGB565
        return 0x0000000215101210ull;
    case 0x9A: // BGRA8
    case 0x9C: // BGRA8_SRGB
        return 0x0000000201A22120ull;
    default:
        return 0;
    }
}

Surface DescribeTexture(const TextureLayout::TextureParams& params, std::uint32_t mem_handle, std::uint64_t offset) {
    Surface s{};
    s.width = params.width > 0 ? static_cast<std::uint32_t>(params.width) : 0;
    s.height = params.height > 0 ? static_cast<std::uint32_t>(params.height) : 0;
    s.color_format = ColorFormat(params.format);
    s.mem_handle = mem_handle;
    s.offset = static_cast<std::uint32_t>(offset);
    const TextureLayout::Layout layout = TextureLayout::ComputeLayout(params);
    if (!layout.valid || layout.buffer) {
        return s;
    }
    const TextureLayout::LevelInfo& base = layout.level[0];
    if (layout.linear) {
        s.layout = kLayoutPitch;
        s.pitch = layout.stride;
        s.size = static_cast<std::uint64_t>(layout.stride) * base.height_blocks;
        return s;
    }
    s.layout = kLayoutBlockLinear;
    s.kind = kKindGeneric16Bx2;
    s.block_height_log2 = base.tile_h_log2;
    s.pitch = base.pitch_bytes;
    const std::uint64_t tile_rows = 8ull << base.tile_h_log2;
    s.size = static_cast<std::uint64_t>(base.pitch_bytes) * ((base.height_blocks + tile_rows - 1) / tile_rows * tile_rows);
    return s;
}

} // namespace NvnVk::NvRm
