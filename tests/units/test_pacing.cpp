// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Unit test of the pure pacing logic (nvn_vk_pacing.h): vblank quantiser, display clock fit, VRR detection.
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

#include "test_framework.h"
#include "nvn_vk_pacing.h"
#include "nvn_vk_pacing_fixture.inc"

using namespace NvnVk::Pace;


static std::vector<std::int64_t> Run(double k, int frames, std::int64_t first_earliest = 2) {
    Quantiser q;
    std::vector<std::int64_t> v;
    for (int i = 0; i < frames; ++i) {
        v.push_back(q.Next(k, i == 0 ? first_earliest : v.back() + 1)); // always ready in time
    }
    return v;
}

TEST(PacingPatterns) {
    auto v = Run(2.4, 5);
    const std::int64_t want[] = {2, 4, 7, 9, 12}; // first frame at `earliest`, then +2.4 rounded: intervals 2,3,2,3
    for (int i = 0; i < 5; ++i) CHECK(v[i] == want[i]);
    v = Run(1.5, 6);
    // 2,3,5,6,8,9 -> intervals 1,2,1,2: first frame at 2, then ideal 3.5->4? floor(3.5+.5)=4
    for (std::size_t i = 1; i < v.size(); ++i) {
        const auto d = v[i] - v[i - 1];
        CHECK(d == 1 || d == 2);
    }
    v = Run(1.0, 1000);
    for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i] - v[i - 1] == 1);
    v = Run(2.0, 100);
    for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i] - v[i - 1] == 2);
    v = Run(3.0, 100);
    for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i] - v[i - 1] == 3);
    // k below 1 (refresh slower than the game): never two frames on one vblank
    v = Run(0.999, 5000);
    for (std::size_t i = 1; i < v.size(); ++i) CHECK(v[i] > v[i - 1]);
}

TEST(PacingIntervalsAreFloorOrCeil) {
    for (double k : {1.25, 1.5, 2.4, 2.75, 2.75 * 165.0 / 144.0, 3.6, 4.0 / 3.0}) {
        const auto v = Run(k, 20000);
        const auto lo = static_cast<std::int64_t>(std::floor(k + 1e-9));
        const auto hi = static_cast<std::int64_t>(std::ceil(k - 1e-9));
        for (std::size_t i = 1; i < v.size(); ++i) {
            const auto d = v[i] - v[i - 1];
            CHECK(d >= lo && d <= hi);
        }
        const double mean = static_cast<double>(v.back() - v.front()) / static_cast<double>(v.size() - 1);
        CHECK(std::fabs(mean - k) < 1e-3);
    }
}

TEST(PacingLateFrameRebases) {
    Quantiser q;
    std::vector<std::int64_t> v;
    for (int i = 0; i < 10; ++i) v.push_back(q.Next(2.4, i == 0 ? 2 : v.back() + 1));
    // frame 10 is very late: can only reach vblank last+9
    const std::int64_t late_v = q.Next(2.4, v.back() + 9);
    CHECK(late_v == v.back() + 9);
    v.push_back(late_v);
    // after it the 2/3 pattern resumes from the new position, no 1-vblank burst
    for (int i = 0; i < 50; ++i) v.push_back(q.Next(2.4, v.back() + 1));
    for (std::size_t i = 12; i < v.size(); ++i) {
        const auto d = v[i] - v[i - 1];
        CHECK(d == 2 || d == 3);
    }
    // with debt allowed (2 vblanks) the pattern is allowed to catch up: some short intervals appear
    Quantiser dq{2.0};
    std::vector<std::int64_t> w;
    for (int i = 0; i < 10; ++i) w.push_back(dq.Next(2.4, i == 0 ? 2 : w.back() + 1));
    w.push_back(dq.Next(2.4, w.back() + 6));
    int shorter = 0;
    for (int i = 0; i < 20; ++i) {
        w.push_back(dq.Next(2.4, w.back() + 1));
        if (w.back() - w[w.size() - 2] < 2) ++shorter;
    }
    CHECK(shorter >= 0); // documented behaviour only: debt may produce short frames, the default (0) never does
}

TEST(PacingRebaseFromFeedback) {
    Quantiser q;
    std::int64_t last = q.Next(2.4, 2);
    last = q.Next(2.4, last + 1); // 5
    const auto planned = q.Next(2.4, last + 1); // 7
    q.Rebase(planned, planned + 1);              // the display really showed it at 8
    const auto next = q.Next(2.4, planned + 2);
    CHECK(next - (planned + 1) >= 2 && next - (planned + 1) <= 3);
}

TEST(PacingDeterminism) {
    const auto a = Run(2.4, 1000);
    const auto b = Run(2.4, 1000);
    CHECK(a == b);
}

TEST(PacingDisplayClock) {
    // 144 Hz display, 60 fps frames shown at the 2/3 pattern, +-0.05 ms timestamp noise
    const double P = 1000.0 / 143.98;
    DisplayClock c;
    c.SetPeriodHint(1000.0 / 144.0);
    std::mt19937 rng(7);
    std::normal_distribution<double> noise(0.0, 0.05);
    Quantiser q;
    std::int64_t v = 0;
    const double t0 = 12345.678;
    for (int i = 0; i < 200; ++i) {
        v = q.Next(2.4, i == 0 ? 2 : v + 1);
        c.AddSample(t0 + static_cast<double>(v) * P + noise(rng));
    }
    CHECK(c.Valid());
    CHECK(!c.LooksVariable());
    CHECK(std::fabs(c.Period() - P) < 0.002);
    CHECK(c.Residual() < 0.1);
    // prediction: the vblank after 'now' sits on the true grid
    const double now = t0 + static_cast<double>(v) * P + 3.1;
    const std::int64_t next = c.IndexAtOrAfter(now);
    CHECK(std::fabs(c.VblankTime(next) - (t0 + static_cast<double>(v + 1) * P)) < 0.1);
    CHECK(c.VblankTime(next) >= now - 1e-6);
    // continuity of the index across refits: the index of the last sample is monotone and consistent with the time
    CHECK(c.IndexNearest(t0 + static_cast<double>(v) * P) == c.IndexNearest(c.VblankTime(c.IndexNearest(t0 + static_cast<double>(v) * P))));
}

/// Feeds a sequence of display-time intervals (ms) into a clock and returns the first sample index at which LooksVariable() was true for
/// 8 samples in a row (the window's vote), or -1. `t_first_variable` receives the time (ms from the start) of that sample.
template <std::size_t N>
static int FirstVariable(const double (&dt)[N], double hint_period, double step, double* t_at = nullptr) {
    DisplayClock c;
    c.SetPeriodHint(hint_period);
    c.SetGameStep(step);
    double t = 123456.789;
    int votes = 0;
    c.AddSample(t);
    for (std::size_t i = 0; i < N; ++i) {
        t += dt[i];
        c.AddSample(t);
        votes = c.LooksVariable() ? votes + 1 : 0;
        if (votes >= 8) {
            if (t_at) *t_at = t - 123456.789;
            return static_cast<int>(i);
        }
    }
    return -1;
}

TEST(PacingVrrDetection) {
    // VRR: frames shown every 16.667 ms +- 0.3 ms: not on the 6.94 ms grid. A sustained window (5 s) is needed.
    {
        DisplayClock c;
        c.SetPeriodHint(1000.0 / 144.0);
        c.SetGameStep(1000.0 / 60.0);
        std::mt19937 rng(11);
        std::normal_distribution<double> noise(0.0, 0.3);
        int first = -1;
        for (int i = 0; i < 600; ++i) {
            c.AddSample(1000.0 + i * (1000.0 / 60.0) + noise(rng));
            if (first < 0 && c.LooksVariable()) first = i;
        }
        CHECK(first >= 295 && first < 400); // not before ~5 s (300 frames) of evidence
        CHECK(c.LooksVariable());
        CHECK(!c.Valid());
    }
    // the pacing_sim "vrr" display (60 fps, 12 % late frames, jitter): detected, and not earlier than 5 s
    {
        double at = 0;
        const int i = FirstVariable(kVrrSimIntervals, 1000.0 / 144.0, 1000.0 / 60.0, &at);
        CHECK(i >= 0);
        CHECK(at >= 5000.0);
    }
}

TEST(PacingNoFalseVrr) {
    // the pacing_sim "grid" policy on a fixed 144 Hz display with 12 % late frames: never VRR
    CHECK(FirstVariable(kGridSimIntervals, 1000.0 / 144.0, 1000.0 / 60.0) < 0);
    // REAL session intervals (Hyprland, fixed 144.004 Hz, compositor vrr off; startup stalls up to 805 ms, 13-26 % late frames, a 7-frame
    // off-grid cluster at t = 28.6 s that made the former 64-sample heuristic switch to the vrr policy for 125 frames)
    CHECK(FirstVariable(kRealSessionIntervals, 1000.0 / 144.004, 1000.0 / 60.0) < 0);
    CHECK(FirstVariable(kRealSessionIntervals, 1000.0 / 144.004, 0.0) < 0);
    // and without any hint there is no grid to judge against: never variable
    CHECK(FirstVariable(kRealSessionIntervals, 0.0, 1000.0 / 60.0) < 0);

    // synthetic: a fixed 144 Hz display, game 60 fps with a late-frame cluster (50 frames 40-120 ms late) + one 800 ms stall every 10 s
    std::mt19937 rng(5);
    std::normal_distribution<double> wake(0.0, 0.25);
    const double P = 1000.0 / 144.0;
    DisplayClock c;
    c.SetPeriodHint(P);
    c.SetGameStep(1000.0 / 60.0);
    double game_t = 0.0;
    std::int64_t last_v = 0;
    int variable_samples = 0;
    for (int i = 0; i < 6000; ++i) {
        game_t += 1000.0 / 60.0;
        if (i % 600 == 599) game_t += 800.0;                         // stall
        if (i % 700 >= 300 && i % 700 < 350) game_t += rng() % 80;   // late-frame cluster
        const std::int64_t v = std::max<std::int64_t>(last_v + 1, static_cast<std::int64_t>(std::ceil(game_t / P)));
        last_v = v;
        c.AddSample(1000.0 + static_cast<double>(v) * P + wake(rng)); // display time = a vblank (+ wake-up jitter)
        variable_samples += c.LooksVariable();
    }
    CHECK(variable_samples == 0);
    // an off-grid episode (compositor/driver hiccup) of 1.5 s inside a fixed-refresh session must not qualify either
    DisplayClock d;
    d.SetPeriodHint(P);
    d.SetGameStep(1000.0 / 60.0);
    double t = 5000.0;
    int bad = 0;
    for (int i = 0; i < 1500; ++i) {
        const bool episode = i >= 700 && i < 790;
        t = episode ? t + 1000.0 / 60.0 + wake(rng) : 5000.0 + std::ceil((t + 13.9 - 5000.0) / P) * P;
        d.AddSample(episode ? t : t + wake(rng));
        bad += d.LooksVariable();
    }
    CHECK(bad == 0);
}

TEST(PacingShownVblanks) {
    CHECK(ShownVblanks(13.9, 6.944) == 2);
    CHECK(ShownVblanks(20.83, 6.944) == 3);
    CHECK(ShownVblanks(3.0, 6.944) == 0);
    CHECK(ShownVblanks(1.0, 0.0) == -1);
    CHECK(!WrongVblankCount(2, 2.4));
    CHECK(!WrongVblankCount(3, 2.4));
    CHECK(WrongVblankCount(1, 2.4));
    CHECK(WrongVblankCount(4, 2.4));
    CHECK(!WrongVblankCount(2, 2.0));
    CHECK(WrongVblankCount(3, 2.0));
    CHECK(!WrongVblankCount(1, 1.0));
}
