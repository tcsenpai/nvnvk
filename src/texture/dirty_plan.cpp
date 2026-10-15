// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/dirty_plan.h"

#include <algorithm>

namespace NvnVk::Tex {

std::vector<GobRange> PlanGobRanges(const BlockLinearSurface& s, const std::vector<DirtyRun>& runs,
                                    const DirtyPlanOptions& opt) {
    const u64 total = s.TotalGobs();
    std::vector<GobRange> out;
    if (runs.empty() || total == 0) {
        return out;
    }
    std::vector<GobRange> ranges;
    ranges.reserve(runs.size());
    for (const DirtyRun& r : runs) {
        if (r.size == 0) {
            continue;
        }
        const u64 first = r.offset / kGobBytes;
        const u64 last = (r.offset + r.size - 1) / kGobBytes; // inclusive
        if (first >= total) {
            continue;
        }
        ranges.push_back({first, std::min(last, total - 1) - first + 1});
    }
    if (ranges.empty()) {
        return out;
    }
    std::sort(ranges.begin(), ranges.end(), [](const GobRange& a, const GobRange& b) { return a.first < b.first; });
    for (const GobRange& r : ranges) {
        if (!out.empty() && r.first <= out.back().first + out.back().count + opt.merge_gap_gobs) {
            const u64 end = std::max(out.back().first + out.back().count, r.first + r.count);
            out.back().count = end - out.back().first;
        } else {
            out.push_back(r);
        }
    }
    if (out.size() > opt.max_ranges) {
        const u64 first = out.front().first;
        const u64 end = out.back().first + out.back().count;
        out = {GobRange{first, end - first}};
    }
    u64 covered = 0;
    for (const GobRange& r : out) {
        covered += r.count;
    }
    if (covered * 100 > total * opt.whole_surface_percent) {
        out = {GobRange{0, total}};
    }
    return out;
}

RowSpan ExpandToTileRows(const BlockLinearSurface& s, const GobRange& r) {
    const u64 total = s.TotalGobs();
    RowSpan span;
    if (s.depth > 1 || r.count == 0) {
        span.first_row = 0;
        span.end_row = s.height_blocks;
        span.gobs = {0, total};
        return span;
    }
    const u64 tile_row_gobs = static_cast<u64>(s.GobsX()) * s.GobsPerTile(); // GOBs of one row of tiles
    const u64 tr0 = r.first / tile_row_gobs;
    const u64 tr1 = (std::min(r.first + r.count, total) - 1) / tile_row_gobs; // inclusive
    const u32 rows_per_tile_row = kGobHeight << s.tile_h_log2;
    span.first_row = static_cast<u32>(tr0 * rows_per_tile_row);
    span.end_row = static_cast<u32>(std::min<u64>((tr1 + 1) * rows_per_tile_row, s.height_blocks));
    span.gobs = {tr0 * tile_row_gobs, (tr1 + 1 - tr0) * tile_row_gobs};
    span.gobs.count = std::min(span.gobs.count, total - span.gobs.first);
    return span;
}

std::vector<RowSpan> PlanRowSpans(const BlockLinearSurface& s, const std::vector<GobRange>& gobs, u32 max_spans) {
    std::vector<RowSpan> out;
    for (const GobRange& g : gobs) {
        RowSpan sp = ExpandToTileRows(s, g);
        if (!out.empty() && sp.first_row <= out.back().end_row) {
            out.back().end_row = std::max(out.back().end_row, sp.end_row);
            const u64 end = std::max(out.back().gobs.first + out.back().gobs.count, sp.gobs.first + sp.gobs.count);
            out.back().gobs.count = end - out.back().gobs.first;
        } else {
            out.push_back(sp);
        }
    }
    if (out.size() > max_spans) {
        RowSpan all = out.front();
        all.end_row = out.back().end_row;
        all.gobs.count = out.back().gobs.first + out.back().gobs.count - all.gobs.first;
        out = {all};
    }
    return out;
}

std::vector<LinearRows> PlanLinearRows(u32 pitch_bytes, u32 rows, const std::vector<DirtyRun>& runs, u32 max_spans) {
    std::vector<LinearRows> out;
    if (!pitch_bytes || !rows) {
        return out;
    }
    std::vector<LinearRows> v;
    for (const DirtyRun& r : runs) {
        if (r.size == 0) {
            continue;
        }
        const u64 r0 = r.offset / pitch_bytes;
        if (r0 >= rows) {
            continue;
        }
        const u64 r1 = std::min<u64>((r.offset + r.size - 1) / pitch_bytes + 1, rows);
        v.push_back({static_cast<u32>(r0), static_cast<u32>(r1)});
    }
    std::sort(v.begin(), v.end(), [](const LinearRows& a, const LinearRows& b) { return a.first_row < b.first_row; });
    for (const LinearRows& r : v) {
        if (!out.empty() && r.first_row <= out.back().end_row) {
            out.back().end_row = std::max(out.back().end_row, r.end_row);
        } else {
            out.push_back(r);
        }
    }
    if (out.size() > max_spans) {
        out = {LinearRows{out.front().first_row, out.back().end_row}};
    }
    return out;
}

} // namespace NvnVk::Tex
