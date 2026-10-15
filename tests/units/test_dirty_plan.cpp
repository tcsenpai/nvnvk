// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <random>

#include "test_framework.h"
#include "texture/dirty_plan.h"
#include "texture_layout.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

TEST(DirtyPlanGobRanges) {
    BlockLinearSurface s{256, 256, 1, 4, 4, 0}; // 16 gobs wide.. 16x32 gobs
    const u64 total = s.TotalGobs();
    CHECK(PlanGobRanges(s, {}).empty());
    // one page = 8 GOBs
    auto p = PlanGobRanges(s, {{4096 * 3, 4096}});
    CHECK_EQ(p.size(), 1u);
    CHECK_EQ(p[0].first, 24u);
    CHECK_EQ(p[0].count, 8u);
    // unaligned run touching two gobs
    p = PlanGobRanges(s, {{511, 2}});
    CHECK_EQ(p.size(), 1u);
    CHECK_EQ(p[0].first, 0u);
    CHECK_EQ(p[0].count, 2u);
    // nearby runs merge, far ones do not
    p = PlanGobRanges(s, {{0, 512}, {512 * 10, 512}, {512 * 300, 512}});
    CHECK_EQ(p.size(), 2u);
    CHECK_EQ(p[0].count, 11u);
    // out of range runs are dropped / clamped
    p = PlanGobRanges(s, {{total * 512 + 4096, 4096}});
    CHECK(p.empty());
    p = PlanGobRanges(s, {{(total - 1) * 512, 1 << 20}});
    CHECK_EQ(p.size(), 1u);
    CHECK_EQ(p[0].first + p[0].count, total);
    // most of the surface -> everything
    p = PlanGobRanges(s, {{0, total * 512 * 6 / 10}});
    CHECK_EQ(p.size(), 1u);
    CHECK_EQ(p[0].count, total);
    // too many ranges collapse
    BlockLinearSurface big{2048, 2048, 1, 4, 4, 0};
    std::vector<DirtyRun> many;
    for (int i = 0; i < 40; ++i) many.push_back({static_cast<u64>(i) * 512 * 200, 512});
    DirtyPlanOptions o;
    o.whole_surface_percent = 100;
    p = PlanGobRanges(big, many, o);
    CHECK_EQ(p.size(), 1u);
}

TEST(DirtyPlanTileRows) {
    BlockLinearSurface s{256, 300, 1, 4, 4, 0}; // tile = 16 gobs = 128 rows; 16 gobs wide; 3 tile rows
    const u64 tile_row_gobs = static_cast<u64>(s.GobsX()) * 16;
    RowSpan r = ExpandToTileRows(s, {5, 3});
    CHECK_EQ(r.first_row, 0u);
    CHECK_EQ(r.end_row, 128u);
    CHECK_EQ(r.gobs.first, 0u);
    CHECK_EQ(r.gobs.count, tile_row_gobs);
    r = ExpandToTileRows(s, {tile_row_gobs * 2 + 1, 1}); // last (partial) tile row, clipped to the height
    CHECK_EQ(r.first_row, 256u);
    CHECK_EQ(r.end_row, 300u);
    CHECK_EQ(r.gobs.first, tile_row_gobs * 2);
    // a range crossing two tile rows
    r = ExpandToTileRows(s, {tile_row_gobs - 1, 2});
    CHECK_EQ(r.first_row, 0u);
    CHECK_EQ(r.end_row, 256u);
    // 3D: whole surface
    BlockLinearSurface v{64, 64, 8, 4, 2, 1};
    r = ExpandToTileRows(v, {3, 1});
    CHECK_EQ(r.first_row, 0u);
    CHECK_EQ(r.end_row, 64u);
    CHECK_EQ(r.gobs.count, v.TotalGobs());
    // spans merge when adjacent
    auto spans = PlanRowSpans(s, {{0, 2}, {tile_row_gobs + 1, 2}});
    CHECK_EQ(spans.size(), 1u);
    CHECK_EQ(spans[0].end_row, 256u);
}

TEST(DirtyPlanLinearRows) {
    auto r = PlanLinearRows(256, 100, {{0, 1}, {256 * 5 + 255, 2}, {256 * 99, 256}, {256 * 200, 10}});
    CHECK_EQ(r.size(), 3u);
    CHECK_EQ(r[0].first_row, 0u);
    CHECK_EQ(r[0].end_row, 1u);
    CHECK_EQ(r[1].first_row, 5u);
    CHECK_EQ(r[1].end_row, 7u);
    CHECK_EQ(r[2].first_row, 99u);
    CHECK_EQ(r[2].end_row, 100u);
}

// Pure block-linear math against the layout published by texture_layout.h: every level's size and the tile shape agree.
TEST(BlockLinearSurfaceMatchesTextureLayout) {
    namespace TL = NvnVk::TextureLayout;
    std::mt19937 rng(11);
    int checked = 0;
    for (u32 fmt = 1; fmt < 200; ++fmt) {
        const TL::FormatTraits* ft = TL::GetFormatTraits(fmt);
        if (!ft) continue;
        for (u32 target : {TL::kTarget2D, TL::kTarget3D, TL::kTarget2DArray, TL::kTargetCubemap, TL::kTarget1D}) {
            TL::TextureParams p;
            p.target = target;
            p.format = fmt;
            p.width = 1 + rng() % 700;
            p.height = target == TL::kTarget1D ? 1 : 1 + rng() % 700;
            p.depth = target == TL::kTarget3D ? 1 + rng() % 50 : (target == TL::kTarget2DArray ? 1 + rng() % 5 : 1);
            if (target == TL::kTargetCubemap) p.height = p.width;
            p.levels = 1 + rng() % 8;
            const TL::Layout l = TL::ComputeLayout(p);
            if (!l.valid || l.linear) continue;
            for (u32 i = 0; i < l.levels; ++i) {
                const auto& lv = l.level[i];
                BlockLinearSurface s{lv.width_blocks, lv.height_blocks, lv.depth, ft->bytes_per_block, lv.tile_h_log2,
                                     lv.tile_d_log2};
                if (!s.Valid()) continue; // 3/6/12 byte vertex formats
                CHECK_EQ(s.SizeBytes(), lv.size);
                CHECK_EQ(s.GobsX() * 64, lv.pitch_bytes);
                ++checked;
            }
        }
    }
    CHECK(checked > 500);
}
