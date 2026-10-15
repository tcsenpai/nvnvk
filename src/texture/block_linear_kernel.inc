// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Sector kernel of the CPU block-linear conversion, included by block_linear_cpu.cpp (SSE2 baseline) and
// block_linear_cpu_avx2.cpp (compiled with -mavx2). The including file defines, before the include:
//   BL_KERNEL_NS            namespace name
//   BL_COPY16(dst, src)     copy one 16-byte sector
//   BL_COPY_PAIR_TO_LINEAR(sw, lin_row0, lin_row1)   sw -> two 16-byte row pieces (sw holds sectors s and s+1)
//   BL_COPY_PAIR_FROM_LINEAR(sw, lin_row0, lin_row1)
//
// A GOB holds 32 sectors; sector s = y0 | x4<<1 | y1<<2 | y2<<3 | x5<<4 covers 16 bytes of row y at byte x*16 offset
// (see block_linear.h). Sectors 2k and 2k+1 are the same x piece of rows y and y+1, which the pair macros exploit.

namespace BL_KERNEL_NS {

// Row y (0..7) and byte offset of sector s inside the GOB.
struct SectorPos {
    u8 y;
    u8 x;
};
constexpr std::array<SectorPos, 32> MakeSectorTable() {
    std::array<SectorPos, 32> t{};
    for (u32 s = 0; s < 32; ++s) {
        t[s].y = static_cast<u8>((s & 1) | (((s >> 2) & 1) << 1) | (((s >> 3) & 1) << 2));
        t[s].x = static_cast<u8>((((s >> 1) & 1) << 4) | (((s >> 4) & 1) << 5));
    }
    return t;
}
inline constexpr std::array<SectorPos, 32> kSectors = MakeSectorTable();

template <bool kToLinear>
inline void EdgeSector(u8* lin, const BlockLinearSurface& s, const LinearLayout& l, u8* sw_rw, const u8* sw_ro,
                       u32 gx0, u32 gy0, u32 z, u32 sec) {
    const u32 y = gy0 + kSectors[sec].y;
    if (y >= s.height_blocks) {
        return;
    }
    const u32 xb = gx0 + kSectors[sec].x;
    const u32 wb = s.WidthBytes();
    if (xb >= wb) {
        return;
    }
    const u32 n = std::min<u32>(16, wb - xb);
    u8* lp = lin + z * l.slice_pitch + static_cast<u64>(y) * l.row_pitch + xb;
    if constexpr (kToLinear) {
        std::memcpy(lp, sw_ro + sec * 16, n);
    } else {
        std::memcpy(sw_rw + sec * 16, lp, n);
    }
}

// Converts GOBs [first, last) of the surface. Linear data is addressed through `lin` + layout `l`.
template <bool kToLinear>
void RunGobs(const BlockLinearSurface& s, u8* sw_rw, const u8* sw_ro, u8* lin, const LinearLayout& l, u64 first,
             u64 last) {
    const u32 wb = s.WidthBytes();
    const u32 gobs_x = s.GobsX();
    const u32 per_tile = s.GobsPerTile();
    const u32 th = s.tile_h_log2;
    const u32 td = s.tile_d_log2;
    const u32 ty_count = s.TilesY();
    const u32 h = s.height_blocks;
    const u32 z_count = s.depth;
    u64 g = first;
    // Decode the first GOB, then walk incrementally.
    GobCoord c = GobIndexToCoord(s, g);
    for (; g < last; ++g) {
        const u32 gx0 = c.x * kGobWidthBytes;
        const u32 gy0 = c.y * kGobHeight;
        if (c.z < z_count && gy0 < h && gx0 < wb) {
            u8* sw_w = sw_rw ? sw_rw + g * kGobBytes : nullptr;
            const u8* sw_r = sw_ro ? sw_ro + g * kGobBytes : nullptr;
            u8* base = lin + c.z * l.slice_pitch + static_cast<u64>(gy0) * l.row_pitch + gx0;
            if (gx0 + kGobWidthBytes <= wb && gy0 + kGobHeight <= h) {
                // Fast path: whole GOB inside the surface.
                for (u32 p = 0; p < 16; ++p) {
                    const u32 sec = p * 2;
                    u8* row0 = base + static_cast<u64>(kSectors[sec].y) * l.row_pitch + kSectors[sec].x;
                    u8* row1 = row0 + l.row_pitch;
                    if constexpr (kToLinear) {
                        BL_COPY_PAIR_TO_LINEAR(sw_r + sec * 16, row0, row1);
                    } else {
                        BL_COPY_PAIR_FROM_LINEAR(sw_w + sec * 16, row0, row1);
                    }
                }
            } else {
                for (u32 sec = 0; sec < 32; ++sec) {
                    EdgeSector<kToLinear>(lin, s, l, sw_w, sw_r, gx0, gy0, c.z, sec);
                }
            }
        }
        // Advance to the next GOB in memory order: y within the tile, then z within the tile, then tile x/y/z.
        const u64 next = g + 1;
        const u32 in_tile = static_cast<u32>(next & (per_tile - 1));
        if (in_tile != 0) {
            // Same tile: y_in increments, wrapping into z_in.
            const u32 y_in = in_tile & ((1u << th) - 1);
            const u32 z_in = in_tile >> th;
            c.y = (c.y & ~((1u << th) - 1)) + y_in;
            c.z = (c.z & ~((1u << td) - 1)) + z_in;
        } else {
            c = GobIndexToCoord(s, next);
        }
        (void)gobs_x;
        (void)ty_count;
    }
}

} // namespace BL_KERNEL_NS
