// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure decisions of the pass barrier / deferred counter logic (no Vulkan): what memory dependency a render pass start needs, whether a
// deferred report copy needs one, and what a report reads as. Used by the Executor, unit-tested standalone (nvnvk-test/src/test_barrier_logic.cpp).

#pragma once

#include <cstddef>
#include <cstdint>

namespace NvnVk {

/// Kinds of pending writes behind Executor::barrier_pending_ (bit set).
enum HazardKind : std::uint32_t {
    kHazardAttach = 1,  ///< render pass attachment writes only
    kHazardFull = 2,    ///< anything else (storage / XFB / transfer writes, unknown history): global ALL_COMMANDS dependency
    kHazardCounter = 4, ///< deferred occlusion / timestamp report copies into guest buffers (consumers: conditional rendering, transfers, compute)
};

/// What marked a Full hazard (statistics only: PerfStats::full_why).
enum FullWhy : std::uint32_t {
    kWhyTransfer = 0,   ///< copy / clear / buffer update / report value / unemulated counter
    kWhyXfb,            ///< a pass with transform feedback captures ended
    kWhyShaderWrites,   ///< a pass ended with storage writes pending (no NVN barrier since)
    kWhyDispatch,       ///< compute dispatch
    kWhyCond,           ///< conditional rendering consumes report copies
    kWhyXfbCounter,     ///< transform feedback counter copy
    kWhyNoPrecise,      ///< NVNVK_FULL_BARRIERS=1
    kWhyCount,
};

/// Memory dependency emitted together with the layout transitions at a render pass start.
enum class PassStartBarrier { None, Attachments, Full };

/// `pending`: a memory dependency is owed. `kinds`: HazardKind bits behind it. `attachment_overlap`: this pass attaches a texture
/// that was written since the last barrier. `written_count`: textures tracked as written (bounded: beyond it, be conservative).
[[nodiscard]] constexpr PassStartBarrier ChoosePassStartBarrier(bool precise, bool pending, std::uint32_t kinds, bool attachment_overlap,
                                                                std::size_t written_count) {
    if (!pending) {
        return PassStartBarrier::None;
    }
    if (!precise || (kinds & ~(kHazardAttach | kHazardCounter)) != 0 || written_count > 64) {
        return PassStartBarrier::Full;
    }
    return attachment_overlap ? PassStartBarrier::Attachments : PassStartBarrier::None;
}

/// A deferred report copy (a transfer write into guest memory) needs a full barrier first when a conditional draw read a counter since the
/// last barrier (WAR), when it overwrites an earlier unsynchronised copy (WAW), or when other writes are pending.
[[nodiscard]] constexpr bool CounterCopyNeedsBarrier(bool precise, bool cond_read_unsynced, std::uint32_t kinds, bool dst_overlap) {
    return !precise || cond_read_unsynced || (kinds & kHazardFull) != 0 || dst_overlap;
}

/// What a SAMPLES_PASSED report reads as: `armed` = a Reset was seen in this command buffer, `segments` = queries (with draws, each begun
/// inside one render pass) of the counting interval. One segment is the exact result; none reads 0; several (the interval spanned render
/// passes with draws, a query cannot continue across passes) cannot be summed: the object reads as visible.
enum class CounterReportKind { Zero, Occlusion, Conservative };
[[nodiscard]] constexpr CounterReportKind ClassifyCounterReport(bool armed, std::uint32_t segments) {
    if (!armed || segments == 0) {
        return CounterReportKind::Zero;
    }
    return segments == 1 ? CounterReportKind::Occlusion : CounterReportKind::Conservative;
}

/// Every copy / update of a report writes 8 bytes (the sample count at +0, the timestamp ticks at +8 of the 16-byte report): two writes
/// overlap when their 8-byte ranges do (the two halves of one report do not).
[[nodiscard]] constexpr bool ReportRangesOverlap(std::uint64_t a, std::uint64_t b) {
    return a < b + 8 && b < a + 8;
}

} // namespace NvnVk
