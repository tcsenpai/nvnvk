// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure (no Vulkan) test of the pass-barrier and deferred-counter decisions (nvn_vk_barrier_logic.h).
#include <cstdio>

#include "test_framework.h"
#include "nvn_vk_barrier_logic.h"

using namespace NvnVk;


TEST(BarrierLogicDecisions) {
    // --- pass start barrier ---
    CHECK(ChoosePassStartBarrier(true, false, kHazardFull, true, 0) == PassStartBarrier::None);        // nothing owed
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach, false, 3) == PassStartBarrier::None);       // unrelated attachment writes only
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach, true, 3) == PassStartBarrier::Attachments); // same attachment again
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach | kHazardCounter, false, 3) == PassStartBarrier::None); // report copies: not a pass concern
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach | kHazardCounter, true, 3) == PassStartBarrier::Attachments);
    CHECK(ChoosePassStartBarrier(true, true, kHazardCounter, false, 0) == PassStartBarrier::None);
    CHECK(ChoosePassStartBarrier(true, true, kHazardFull, false, 0) == PassStartBarrier::Full);         // storage / transfer / xfb writes
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach | kHazardFull, false, 1) == PassStartBarrier::Full);
    CHECK(ChoosePassStartBarrier(true, true, kHazardAttach, false, 65) == PassStartBarrier::Full);      // tracking bound exceeded
    CHECK(ChoosePassStartBarrier(false, true, kHazardAttach, false, 0) == PassStartBarrier::Full);      // NVNVK_FULL_BARRIERS=1
    CHECK(ChoosePassStartBarrier(false, false, kHazardAttach, false, 0) == PassStartBarrier::None);

    // --- deferred report copy barrier ---
    CHECK(!CounterCopyNeedsBarrier(true, false, kHazardAttach, false));            // after a plain pass: none
    CHECK(!CounterCopyNeedsBarrier(true, false, kHazardAttach | kHazardCounter, false));
    CHECK(CounterCopyNeedsBarrier(true, true, kHazardAttach, false));              // a conditional draw read a counter (WAR)
    CHECK(CounterCopyNeedsBarrier(true, false, kHazardFull, false));               // other writes pending
    CHECK(CounterCopyNeedsBarrier(true, false, kHazardAttach, true));              // WAW on the same report
    CHECK(CounterCopyNeedsBarrier(false, false, 0, false));                        // full-barrier mode

    // --- what a report reads as ---
    CHECK(ClassifyCounterReport(false, 0) == CounterReportKind::Zero);             // never reset in this command buffer
    CHECK(ClassifyCounterReport(false, 2) == CounterReportKind::Zero);
    CHECK(ClassifyCounterReport(true, 0) == CounterReportKind::Zero);              // no draw since the reset
    CHECK(ClassifyCounterReport(true, 1) == CounterReportKind::Occlusion);         // exact
    CHECK(ClassifyCounterReport(true, 2) == CounterReportKind::Conservative);      // straddled passes
    CHECK(ClassifyCounterReport(true, 9) == CounterReportKind::Conservative);

    // --- report ranges ---
    CHECK(ReportRangesOverlap(0, 0));
    CHECK(ReportRangesOverlap(0, 7));
    CHECK(!ReportRangesOverlap(0, 8));   // the two halves of one report (+0 count, +8 timestamp) do not overlap
    CHECK(ReportRangesOverlap(8, 1));
    CHECK(!ReportRangesOverlap(32, 0));
    CHECK(ReportRangesOverlap(100, 93));
    CHECK(!ReportRangesOverlap(100, 92));

}
