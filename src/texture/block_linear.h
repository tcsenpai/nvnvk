// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Tegra X1 (Maxwell) block-linear surface addressing.
//
// Memory model (verified against deko3d dk_image.cpp and Eden's textures/decoders.cpp):
//  * A GOB ("group of bytes") is 64 bytes x 8 rows = 512 bytes. Inside a GOB the byte at (x in 0..63, y in 0..7) lives at
//        offset = x[3:0] | y[0]<<4 | x[4]<<5 | y[1]<<6 | y[2]<<7 | x[5]<<8
//    i.e. 16-byte *sectors* (32 per GOB): sector s = y0 | x4<<1 | y1<<2 | y2<<3 | x5<<4 holds 16 consecutive bytes
//    of one row. (SWIZZLE_X_BITS = 0b100101111, SWIZZLE_Y_BITS = 0b011010000 in Eden.)
//  * A tile (Eden/yuzu: "block") is 1 GOB wide, 2^tile_h_log2 GOBs high and 2^tile_d_log2 GOBs deep; the GOBs of a tile
//    are consecutive in memory, y fastest then z. Tiles are laid out row-major (x fastest, then y, then z).
//  * The element size is bytes_per_block (texel of an uncompressed format or one 4x4/ASTC block): all coordinates here are in
//    *blocks* and the row width in bytes is width_blocks * bytes_per_block.
//  * A surface is one mip level of one array layer (or the whole 3D volume of a level). Offsets of mips and layers inside a
//    texture come from the layout code (texture_layout.h), not from here.

#pragma once

#include <cstddef>

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

inline constexpr u32 kGobWidthBytes = 64;
inline constexpr u32 kGobHeight = 8;
inline constexpr u32 kGobBytes = kGobWidthBytes * kGobHeight; // 512
inline constexpr u32 kSectorBytes = 16;
inline constexpr u32 kSectorsPerGob = kGobBytes / kSectorBytes; // 32

struct BlockLinearSurface {
    u32 width_blocks{1};
    u32 height_blocks{1};
    u32 depth{1};            ///< slices of a 3D level, 1 otherwise
    u32 bytes_per_block{4};  ///< 1, 2, 4, 8 or 16 (the sizes that divide a 16-byte sector)
    u32 tile_h_log2{0};      ///< tile height in GOBs (log2) of THIS level
    u32 tile_d_log2{0};      ///< tile depth in GOBs (log2) of THIS level

    [[nodiscard]] u32 WidthBytes() const { return width_blocks * bytes_per_block; }
    [[nodiscard]] u32 GobsX() const { return (WidthBytes() + kGobWidthBytes - 1) / kGobWidthBytes; }
    [[nodiscard]] u32 GobRows() const { return (height_blocks + kGobHeight - 1) / kGobHeight; }
    [[nodiscard]] u32 TilesY() const { return (GobRows() + (1u << tile_h_log2) - 1) >> tile_h_log2; }
    [[nodiscard]] u32 TilesZ() const { return (depth + (1u << tile_d_log2) - 1) >> tile_d_log2; }
    [[nodiscard]] u32 GobsPerTile() const { return 1u << (tile_h_log2 + tile_d_log2); }
    [[nodiscard]] u64 TileBytes() const { return static_cast<u64>(kGobBytes) << (tile_h_log2 + tile_d_log2); }
    /// Number of GOBs in the (padded to whole tiles) surface.
    [[nodiscard]] u64 TotalGobs() const {
        return static_cast<u64>(GobsX()) * TilesY() * TilesZ() * GobsPerTile();
    }
    /// Bytes the surface occupies in block-linear memory (whole tiles).
    [[nodiscard]] u64 SizeBytes() const { return TotalGobs() * kGobBytes; }
    /// Tightly packed linear size.
    [[nodiscard]] u64 LinearBytes() const {
        return static_cast<u64>(WidthBytes()) * height_blocks * depth;
    }
    [[nodiscard]] bool Valid() const {
        return width_blocks && height_blocks && depth && bytes_per_block && bytes_per_block <= 16 &&
               (16 % bytes_per_block) == 0 && tile_h_log2 <= 5 && tile_d_log2 <= 5;
    }
};

/// Where a GOB sits in the surface (in GOB units).
struct GobCoord {
    u32 x;  ///< GOB column
    u32 y;  ///< GOB row (8 block rows each)
    u32 z;  ///< slice
};

/// GOB index (= byte offset / 512) -> position. Index space is the order of GOBs in memory.
[[nodiscard]] GobCoord GobIndexToCoord(const BlockLinearSurface& s, u64 gob_index);
/// Inverse of GobIndexToCoord.
[[nodiscard]] u64 GobCoordToIndex(const BlockLinearSurface& s, const GobCoord& c);

/// Offset inside a GOB of (x byte 0..63, y row 0..7).
[[nodiscard]] constexpr u32 GobInnerOffset(u32 x, u32 y) {
    return (x & 15u) | ((y & 1u) << 4) | (((x >> 4) & 1u) << 5) | (((y >> 1) & 1u) << 6) | (((y >> 2) & 1u) << 7) |
           (((x >> 5) & 1u) << 8);
}

/// Byte offset of the element (x, y, z) (block coordinates) from the start of the surface. Straight-line
/// formulation of the layout, used as the ground truth by the tests and the slow reference.
[[nodiscard]] u64 ElementOffset(const BlockLinearSurface& s, u32 x, u32 y, u32 z);

/// Linear destination/source description: a tightly or loosely packed 3D array of blocks.
struct LinearLayout {
    u32 row_pitch{};    ///< bytes between block rows
    u64 slice_pitch{};  ///< bytes between slices (rows * row_pitch for tightly packed)
    [[nodiscard]] static LinearLayout Tight(const BlockLinearSurface& s) {
        return {s.WidthBytes(), static_cast<u64>(s.WidthBytes()) * s.height_blocks};
    }
};

/// Range of GOBs in memory order [first, first + count).
struct GobRange {
    u64 first{};
    u64 count{};
};

/// Slow reference implementation, element by element through ElementOffset (any bytes_per_block 1..16).
/// Whole surface or just the GOBs of `range` (elements outside the range are not touched).
void ReferenceDeswizzle(const BlockLinearSurface& s, const u8* swizzled, u8* linear, const LinearLayout& dst,
                        const GobRange* range = nullptr);
void ReferenceSwizzle(const BlockLinearSurface& s, u8* swizzled, const u8* linear, const LinearLayout& src,
                      const GobRange* range = nullptr);

} // namespace NvnVk::Tex
