// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure planning helpers: dirty byte runs of a swizzled surface -> GOB ranges / row ranges to convert.

#pragma once

#include <vector>

#include "texture/block_linear.h"

namespace NvnVk::Tex {

struct DirtyRun {
    u64 offset;
    u64 size;
};

struct DirtyPlanOptions {
    /// Gaps shorter than this many GOBs between two dirty ranges are converted too (one dispatch instead of two).
    u64 merge_gap_gobs = 64;
    /// More ranges than this collapse into one range spanning first..last.
    u32 max_ranges = 16;
    /// When the planned GOBs exceed this fraction (percent) of the surface, convert the whole surface.
    u32 whole_surface_percent = 50;
};

/// Byte runs relative to the start of the surface (swizzled layout of `s`) -> GOB ranges, sorted, merged, clamped to the
/// surface. Empty input gives an empty plan. The plan may be the single range [0, TotalGobs()).
[[nodiscard]] std::vector<GobRange> PlanGobRanges(const BlockLinearSurface& s, const std::vector<DirtyRun>& runs,
                                                   const DirtyPlanOptions& opt = {});

/// Rows of blocks that must be converted so that every GOB of `r` is complete for a *row-based* consumer (a buffer
/// -> image copy): expands to whole tile rows. 3D surfaces expand to the whole surface.
struct RowSpan {
    u32 first_row{};  ///< block row
    u32 end_row{};    ///< exclusive
    GobRange gobs{};  ///< the GOB range of the covered tile rows
};
[[nodiscard]] RowSpan ExpandToTileRows(const BlockLinearSurface& s, const GobRange& r);
/// Union of row spans for a plan (sorted, merged when adjacent/overlapping; the whole surface when > `max_spans`).
[[nodiscard]] std::vector<RowSpan> PlanRowSpans(const BlockLinearSurface& s, const std::vector<GobRange>& gobs,
                                                 u32 max_spans = 8);

/// Byte runs of a pitch-linear surface (relative to the surface start) -> row spans [first_row, end_row).
struct LinearRows {
    u32 first_row, end_row;
};
[[nodiscard]] std::vector<LinearRows> PlanLinearRows(u32 pitch_bytes, u32 rows, const std::vector<DirtyRun>& runs,
                                                      u32 max_spans = 8);

} // namespace NvnVk::Tex
