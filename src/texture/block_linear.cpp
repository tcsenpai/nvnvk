// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/block_linear.h"

#include <algorithm>
#include <cstring>

namespace NvnVk::Tex {

GobCoord GobIndexToCoord(const BlockLinearSurface& s, u64 gob_index) {
    const u32 per_tile = s.GobsPerTile();
    const u64 tile = gob_index / per_tile;
    const u32 in_tile = static_cast<u32>(gob_index % per_tile);
    const u32 y_in = in_tile & ((1u << s.tile_h_log2) - 1);
    const u32 z_in = in_tile >> s.tile_h_log2;
    const u32 gx = s.GobsX();
    const u32 ty_count = s.TilesY();
    GobCoord c;
    c.x = static_cast<u32>(tile % gx);
    const u64 rest = tile / gx;
    const u32 ty = static_cast<u32>(rest % ty_count);
    const u32 tz = static_cast<u32>(rest / ty_count);
    c.y = (ty << s.tile_h_log2) + y_in;
    c.z = (tz << s.tile_d_log2) + z_in;
    return c;
}

u64 GobCoordToIndex(const BlockLinearSurface& s, const GobCoord& c) {
    const u32 y_in = c.y & ((1u << s.tile_h_log2) - 1);
    const u32 z_in = c.z & ((1u << s.tile_d_log2) - 1);
    const u64 ty = c.y >> s.tile_h_log2;
    const u64 tz = c.z >> s.tile_d_log2;
    const u64 tile = (tz * s.TilesY() + ty) * s.GobsX() + c.x;
    return tile * s.GobsPerTile() + (static_cast<u64>(z_in) << s.tile_h_log2) + y_in;
}

u64 ElementOffset(const BlockLinearSurface& s, u32 x, u32 y, u32 z) {
    const u32 xb = x * s.bytes_per_block; // first byte of the element along the row
    const GobCoord g{xb / kGobWidthBytes, y / kGobHeight, z};
    return GobCoordToIndex(s, g) * kGobBytes + GobInnerOffset(xb % kGobWidthBytes, y % kGobHeight);
}

namespace {
template <bool kToLinear>
void ReferenceImpl(const BlockLinearSurface& s, u8* swizzled_rw, const u8* swizzled_ro, u8* linear_rw,
                   const u8* linear_ro, const LinearLayout& lin, const GobRange* range) {
    for (u32 z = 0; z < s.depth; ++z) {
        for (u32 y = 0; y < s.height_blocks; ++y) {
            for (u32 x = 0; x < s.width_blocks; ++x) {
                const u64 off = ElementOffset(s, x, y, z);
                if (range) {
                    const u64 gob = off / kGobBytes;
                    if (gob < range->first || gob >= range->first + range->count) {
                        continue;
                    }
                }
                const u64 lo = z * lin.slice_pitch + static_cast<u64>(y) * lin.row_pitch +
                               static_cast<u64>(x) * s.bytes_per_block;
                if constexpr (kToLinear) {
                    std::memcpy(linear_rw + lo, swizzled_ro + off, s.bytes_per_block);
                } else {
                    std::memcpy(swizzled_rw + off, linear_ro + lo, s.bytes_per_block);
                }
            }
        }
    }
}
} // namespace

void ReferenceDeswizzle(const BlockLinearSurface& s, const u8* swizzled, u8* linear, const LinearLayout& dst,
                        const GobRange* range) {
    ReferenceImpl<true>(s, nullptr, swizzled, linear, nullptr, dst, range);
}

void ReferenceSwizzle(const BlockLinearSurface& s, u8* swizzled, const u8* linear, const LinearLayout& src,
                      const GobRange* range) {
    ReferenceImpl<false>(s, swizzled, nullptr, nullptr, linear, src, range);
}

} // namespace NvnVk::Tex
