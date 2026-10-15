// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <random>
#include <vector>

#include "test_framework.h"
#include "texture/block_linear.h"
#include "texture/block_linear_cpu.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

// Independent formulation (Eden / yuzu decoders.cpp): parallel-deposit of x and y into the GOB bit positions,
// block_height/depth tile arithmetic. Written from the Eden source with its pdep helper, not shared with the
// implementation under test.
constexpr u32 kSwizzleX = 0b100101111;
constexpr u32 kSwizzleY = 0b011010000;
u32 Pdep(u32 value, u32 mask) {
    u32 result = 0;
    u32 m = mask;
    for (u32 bit = 1; m; bit += bit) {
        if (value & bit) result |= m & (~m + 1);
        m &= m - 1;
    }
    return result;
}
u64 EdenOffset(const BlockLinearSurface& s, u32 x, u32 y, u32 z) {
    const u32 block_height = s.tile_h_log2, block_depth = s.tile_d_log2;
    const u32 stride = s.GobsX() * 64;
    const u32 gobs_in_x = (stride + 63) >> 6;
    const u64 block_size = static_cast<u64>(gobs_in_x) << (9 + block_height + block_depth);
    const u64 slice_size = static_cast<u64>((s.height_blocks + (8u << block_height) - 1) >> (3 + block_height)) * block_size;
    const u64 offset_z = (z >> block_depth) * slice_size + ((z & ((1u << block_depth) - 1)) << (9 + block_height));
    const u32 block_y = y >> 3;
    const u64 offset_y = (block_y >> block_height) * block_size + ((block_y & ((1u << block_height) - 1)) << 9);
    const u32 xb = x * s.bytes_per_block;
    const u64 offset_x = static_cast<u64>(xb >> 6) << (9 + block_height + block_depth);
    return offset_z + offset_y + offset_x + (Pdep(xb & 63, kSwizzleX) | Pdep(y & 7, kSwizzleY));
}

BlockLinearSurface RandomSurface(std::mt19937& rng) {
    static const u32 bpbs[] = {1, 2, 4, 8, 16};
    BlockLinearSurface s;
    s.bytes_per_block = bpbs[rng() % 5];
    s.width_blocks = 1 + rng() % 150;
    s.height_blocks = 1 + rng() % 150;
    s.depth = (rng() % 4 == 0) ? 1 + rng() % 20 : 1;
    s.tile_h_log2 = rng() % 6;
    s.tile_d_log2 = s.depth > 1 ? rng() % 4 : 0;
    return s;
}

} // namespace

TEST(BlockLinearGobInnerOffsetIsBijection) {
    bool seen[512] = {};
    for (u32 y = 0; y < 8; ++y) {
        for (u32 x = 0; x < 64; ++x) {
            const u32 o = GobInnerOffset(x, y);
            CHECK(o < 512);
            CHECK(!seen[o]);
            seen[o] = true;
            CHECK_EQ(o, Pdep(x, kSwizzleX) | Pdep(y, kSwizzleY));
        }
    }
    // The documented sector structure: 16 consecutive x bytes stay consecutive.
    for (u32 y = 0; y < 8; ++y)
        for (u32 x = 0; x < 64; x += 16)
            for (u32 i = 1; i < 16; ++i) CHECK_EQ(GobInnerOffset(x + i, y), GobInnerOffset(x, y) + i);
}

TEST(BlockLinearKnownOffsets) {
    // Hand-computed from the bit layout: (x=17,y=1) -> x[3:0]=1, y0=1 (bit4), x4=1 (bit5) -> 1+16+32 = 49.
    CHECK_EQ(GobInnerOffset(17, 1), 49u);
    // (x=63,y=7) -> all bits set = 511.
    CHECK_EQ(GobInnerOffset(63, 7), 511u);
    CHECK_EQ(GobInnerOffset(0, 1), 16u);
    CHECK_EQ(GobInnerOffset(0, 2), 64u);
    CHECK_EQ(GobInnerOffset(0, 4), 128u);
    CHECK_EQ(GobInnerOffset(16, 0), 32u);
    CHECK_EQ(GobInnerOffset(32, 0), 256u);
    // 64x16 RGBA8... width 16 blocks x 4B = 64 B = one GOB column; tile height 2 GOBs: row 8 is the second GOB.
    BlockLinearSurface s{16, 16, 1, 4, 1, 0};
    CHECK_EQ(ElementOffset(s, 0, 8, 0), 512u);
    CHECK_EQ(ElementOffset(s, 15, 15, 0), 512u + 511u - 3u); // last element starts 4 bytes before the end of the GOB (x=60..63)
    // 2 GOBs wide, tile height 1: second GOB column follows the whole tile (512 B) -> x=16 blocks of 4B -> 512.
    BlockLinearSurface w{32, 8, 1, 4, 0, 0};
    CHECK_EQ(ElementOffset(w, 16, 0, 0), 512u);
    // Tile height 2 on a 2-GOB-wide surface: column 1 starts after 2 GOBs (the whole tile).
    BlockLinearSurface w2{32, 16, 1, 4, 1, 0};
    CHECK_EQ(ElementOffset(w2, 16, 0, 0), 1024u);
    CHECK_EQ(ElementOffset(w2, 0, 8, 0), 512u);
}

TEST(BlockLinearOffsetMatchesEdenFormulation) {
    std::mt19937 rng(1234);
    for (int it = 0; it < 300; ++it) {
        const BlockLinearSurface s = RandomSurface(rng);
        CHECK(s.Valid());
        for (int k = 0; k < 200; ++k) {
            const u32 x = rng() % s.width_blocks, y = rng() % s.height_blocks, z = rng() % s.depth;
            const u64 a = ElementOffset(s, x, y, z);
            const u64 b = EdenOffset(s, x, y, z);
            if (a != b) {
                CHECK_EQ(a, b);
                return;
            }
            CHECK(a + s.bytes_per_block <= s.SizeBytes());
        }
    }
}

TEST(BlockLinearGobIndexRoundTrip) {
    std::mt19937 rng(77);
    for (int it = 0; it < 200; ++it) {
        const BlockLinearSurface s = RandomSurface(rng);
        const u64 total = s.TotalGobs();
        for (int k = 0; k < 300; ++k) {
            const u64 g = rng() % total;
            const GobCoord c = GobIndexToCoord(s, g);
            CHECK_EQ(GobCoordToIndex(s, c), g);
        }
    }
}

namespace {
void RoundTripCase(const BlockLinearSurface& s, std::mt19937& rng, const CpuConvertOptions& opt, bool padded_pitch) {
    LinearLayout lin = LinearLayout::Tight(s);
    if (padded_pitch) {
        lin.row_pitch += 16 * (1 + rng() % 4);
        lin.slice_pitch = static_cast<u64>(lin.row_pitch) * (s.height_blocks + rng() % 3);
    }
    const u64 lin_size = lin.slice_pitch * s.depth + 64;
    std::vector<u8> sw(s.SizeBytes());
    for (auto& b : sw) b = static_cast<u8>(rng());
    std::vector<u8> ref(lin_size, 0xCD), got(lin_size, 0xCD);
    ReferenceDeswizzle(s, sw.data(), ref.data(), lin);
    CHECK(CpuDeswizzle(s, sw.data(), got.data(), lin, nullptr, opt));
    CHECK(ref == got);

    // reverse: linear -> swizzled; padding bytes must stay as they were
    std::vector<u8> sw_ref(s.SizeBytes(), 0xAB), sw_got(s.SizeBytes(), 0xAB);
    ReferenceSwizzle(s, sw_ref.data(), ref.data(), lin);
    CHECK(CpuSwizzle(s, sw_got.data(), ref.data(), lin, nullptr, opt));
    CHECK(sw_ref == sw_got);
}
} // namespace

TEST(BlockLinearCpuMatchesReference) {
    std::mt19937 rng(42);
    const CpuConvertOptions::Impl impls[] = {CpuConvertOptions::Impl::Sse2, CpuConvertOptions::Impl::Avx2,
                                             CpuConvertOptions::Impl::Auto};
    for (auto impl : impls) {
        if (impl == CpuConvertOptions::Impl::Avx2 && !CpuHasAvx2()) continue;
        for (int it = 0; it < 120; ++it) {
            const BlockLinearSurface s = RandomSurface(rng);
            CpuConvertOptions opt;
            opt.impl = impl;
            opt.threads = (it % 3 == 0) ? 1 : 0;
            RoundTripCase(s, rng, opt, it % 2 == 1);
        }
    }
}

TEST(BlockLinearCpuMultithreadedLarge) {
    std::mt19937 rng(5);
    BlockLinearSurface s{1000, 777, 1, 4, 4, 0};
    CpuConvertOptions opt;
    RoundTripCase(s, rng, opt, false);
    BlockLinearSurface s3{70, 33, 40, 8, 3, 3};
    RoundTripCase(s3, rng, opt, true);
}

TEST(BlockLinearCpuGobRange) {
    std::mt19937 rng(9);
    for (int it = 0; it < 60; ++it) {
        const BlockLinearSurface s = RandomSurface(rng);
        const LinearLayout lin = LinearLayout::Tight(s);
        std::vector<u8> sw(s.SizeBytes());
        for (auto& b : sw) b = static_cast<u8>(rng());
        const u64 total = s.TotalGobs();
        GobRange r{rng() % total, 1 + rng() % 40};
        std::vector<u8> ref(lin.slice_pitch * s.depth, 0x11), got(ref);
        ReferenceDeswizzle(s, sw.data(), ref.data(), lin, &r);
        CHECK(CpuDeswizzle(s, sw.data(), got.data(), lin, &r));
        CHECK(ref == got);
        // the full conversion on top of itself is idempotent and complete
        std::vector<u8> full(ref.size(), 0x22);
        CHECK(CpuDeswizzle(s, sw.data(), full.data(), lin));
        for (u32 z = 0; z < s.depth; ++z)
            for (u32 y = 0; y < s.height_blocks; ++y) {
                const u8* a = full.data() + z * lin.slice_pitch + y * lin.row_pitch;
                const u8* b = got.data() + z * lin.slice_pitch + y * lin.row_pitch;
                for (u32 x = 0; x < s.width_blocks; ++x) {
                    const u64 g = ElementOffset(s, x, y, z) / kGobBytes;
                    const bool in = g >= r.first && g < r.first + r.count;
                    if (in && std::memcmp(a + x * s.bytes_per_block, b + x * s.bytes_per_block, s.bytes_per_block)) {
                        CHECK(false);
                        return;
                    }
                    if (!in && b[x * s.bytes_per_block] != 0x11) {
                        CHECK(false);
                        return;
                    }
                }
            }
    }
}

TEST(BlockLinearInvalidSurfaceFails) {
    BlockLinearSurface s{4, 4, 1, 3, 0, 0}; // 3 bytes per element does not divide a sector
    std::vector<u8> a(4096), b(4096);
    CHECK(!s.Valid());
    CHECK(!CpuDeswizzle(s, a.data(), b.data(), LinearLayout::Tight(s)));
}
