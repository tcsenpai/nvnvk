// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure frame-pacing logic of the presenter (no Vulkan, no threads): the vblank quantiser, the display clock fitted to observed
// display times and the VRR classification. Used by Window::Present (nvn_vk_window.cpp), the telemetry and the unit test
// (tests/units/test_pacing.cpp, run by ctest -L cpu).
// docs/pacing.md describes the policies; tools/perf/pacing_sim.py is the simulation of the same algorithms.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <string>

namespace NvnVk::Pace {

/// Frame presentation policy for a display whose refresh is not an integer multiple of the game's frame rate (see docs/pacing.md).
enum class Policy {
    Grid,      ///< present as soon as the frame is ready, then sleep to the next slot of a fixed 60 Hz-based time grid (the layer's behaviour so far)
    Timed,     ///< VK_EXT_present_timing: every present carries an absolute target time, the display picks the nearest refresh cycle
    Quantised, ///< FIFO + display feedback: the layer decides the vblank of every frame (2/3 pattern, Bresenham) and calls present just before it
};

inline const char* PolicyName(Policy p) {
    switch (p) {
    case Policy::Grid: return "grid";
    case Policy::Timed: return "timed";
    case Policy::Quantised: return "quantised";
    }
    return "?";
}

/// Chooses how many vblanks each frame stays on screen so that the average equals k = S / P (frame step over refresh period) with
/// the smallest possible judder: every frame is shown for floor(k) or ceil(k) vblanks, distributed by the cumulative error
/// (Bresenham: k = 2.4 gives 2,3,2,3,2,...). A frame that cannot make its vblank (`earliest` is later) is shown at the first one it can
/// reach and the pattern restarts from there (no catch-up burst of short frames unless `max_debt` allows some).
class Quantiser {
public:
    explicit Quantiser(double max_debt_vblanks = 0.0) : max_debt_(max_debt_vblanks) {}

    void Reset() { have_ = false; }
    [[nodiscard]] bool HasState() const { return have_; }
    [[nodiscard]] std::int64_t LastVblank() const { return last_v_; }

    /// Vblank index at which the next frame is shown. `earliest`: first vblank it can reach (call time + render time). Never two
    /// frames on one vblank, never earlier than `earliest`.
    std::int64_t Next(double k, std::int64_t earliest) {
        double ideal;
        if (!have_) {
            ideal = static_cast<double>(earliest);
        } else {
            ideal = acc_ + k;
        }
        std::int64_t slot = static_cast<std::int64_t>(std::floor(ideal + 0.5));
        std::int64_t v = slot;
        if (have_) {
            v = std::max(v, last_v_ + 1);
        }
        v = std::max(v, earliest);
        const std::int64_t late = v - slot;
        acc_ = late > 0 ? std::max(ideal, static_cast<double>(v) - max_debt_) : ideal;
        last_v_ = v;
        have_ = true;
        return v;
    }

    /// The display feedback says the frame planned for `planned` was really shown at `actual` > planned (the compositor / driver picked
    /// it up one or more vblanks late): restart the pattern from where the display is.
    void Rebase(std::int64_t planned, std::int64_t actual) {
        if (have_ && actual > planned && last_v_ == planned) {
            acc_ = std::max(acc_, static_cast<double>(actual) - max_debt_);
            last_v_ = actual;
        }
    }

private:
    double max_debt_;
    bool have_{false};
    double acc_{0.0};
    std::int64_t last_v_{0};
};

/// Vblank grid fitted to the observed display times (milliseconds on one monotonic clock). Every sample is the time at which some
/// frame became visible; consecutive samples are an integer number of vblanks apart when the display has a fixed refresh. Vblank
/// indices are absolute and continuous across refits (a sample's index follows from the previous one and the current period).
class DisplayClock {
public:
    static constexpr std::size_t kWindow = 64;

    /// Refresh period from the window system (0 = unknown; then the first samples measure it).
    void SetPeriodHint(double ms) {
        hint_ms_ = ms;
        if (ms > 0.0 && samples_.empty()) {
            period_ms_ = ms;
        }
    }
    [[nodiscard]] double Hint() const { return hint_ms_; }

    void AddSample(double t_ms) {
        if (!samples_.empty()) {
            const Sample& last = samples_.back();
            if (t_ms <= last.t) {
                return; // out of order / duplicate report: ignore
            }
            if (period_ms_ <= 0.0) {
                period_ms_ = std::clamp(t_ms - last.t, 1.0, 1000.0); // first interval as a crude start (refined by the fit)
            }
            index_ = last.n + static_cast<std::int64_t>(std::llround((t_ms - last.t) / period_ms_));
            if (index_ <= last.n) {
                index_ = last.n + 1;
            }
        } else {
            index_ = 0;
        }
        samples_.push_back({t_ms, index_});
        if (samples_.size() > kWindow) {
            samples_.pop_front();
        }
        Fit();
        long_.push_back({t_ms, index_});
        while (long_.size() > kLongMax || (long_.size() > 2 && t_ms - long_.front().t > kLongWindowMs)) {
            long_.pop_front();
        }
        if ((++long_since_eval_ & 7u) == 0) {
            EvalLong();
        }
    }

    [[nodiscard]] std::size_t Samples() const { return samples_.size(); }
    /// The fit is usable for scheduling: enough samples and the residual is small against the period.
    [[nodiscard]] bool Valid() const { return samples_.size() >= kMinSamples && period_ms_ > 0.0 && rms_ < 0.15 * period_ms_ && fixed_ok_; }
    [[nodiscard]] double Period() const { return period_ms_; }
    /// RMS distance (ms) of the samples from the fitted vblank grid.
    [[nodiscard]] double Residual() const { return rms_; }
    /// Fixed-refresh display assumption does not hold: over a sustained window (>= kLongWindowMs, >= kLongMinSamples, at least 4 of the 5 one-second slices) the display times are
    /// NOT on a vblank grid of the hinted period (VRR / no vblank at all). A short cluster of off-grid samples (a stall, a late
    /// compositor pick-up, a loading hitch) never counts: on a fixed-refresh display late frames still land on the grid, and the measured
    /// real case (a 7-frame off-grid cluster inside 64 samples) fooled the former 64-sample test. With SetGameStep(ms) > 0 it additionally
    /// requires the game to be on time (< 25 % of the display intervals longer than 1.5 steps): late frames are no evidence about the display. NVNVK_VRR (compositor
    /// knowledge) overrides this heuristic entirely.
    [[nodiscard]] bool LooksVariable() const {
        if (!long_valid_ || hint_ms_ <= 0.0) { // without a known refresh period there is no grid to be off
            return false;
        }
        if (long_segments_off_ < kLongSegments - 1 || long_segments_off_ < long_used_segments_ - 1) {
            return false;
        }
        return game_step_ms_ <= 0.0 || long_late_ < 0.25;
    }
    /// Diagnostic of the sustained test: mean over the slices of the phase concentration R (1 = on the grid, 0 = no grid).
    [[nodiscard]] double LongGridConcentration() const { return long_r_; }
    /// The game's frame step (0 = unknown): enables the "game on time" condition of LooksVariable().
    void SetGameStep(double ms) { game_step_ms_ = ms; }

    /// Time of vblank `v` (absolute index as returned by IndexAtOrAfter / used by the Quantiser).
    [[nodiscard]] double VblankTime(std::int64_t v) const { return anchor_t_ + static_cast<double>(v - anchor_n_) * period_ms_; }
    /// First vblank at or after time `t_ms`.
    [[nodiscard]] std::int64_t IndexAtOrAfter(double t_ms) const {
        return anchor_n_ + static_cast<std::int64_t>(std::ceil((t_ms - anchor_t_) / period_ms_ - 1e-9));
    }
    /// Vblank index closest to a measured time.
    [[nodiscard]] std::int64_t IndexNearest(double t_ms) const {
        return anchor_n_ + static_cast<std::int64_t>(std::llround((t_ms - anchor_t_) / period_ms_));
    }

private:
    static constexpr std::size_t kMinSamples = 8;
    static constexpr double kLongWindowMs = 5000.0;
    static constexpr std::size_t kLongMinSamples = 240; ///< 5 s of a 48 fps+ game; slower games take longer to qualify
    static constexpr std::size_t kLongMax = 2048;
    static constexpr double kLongMaxR = 0.8; ///< a slice with a mean resultant length below this is "not on a vblank grid"
    static constexpr std::size_t kLongSegments = 5; ///< the long window in 1 s slices: at least kLongSegments - 1 of them must be off-grid (a 1-2 s episode never qualifies)
    struct Sample {
        double t;
        std::int64_t n;
    };

    /// Sustained-window statistics (see LooksVariable). The window is cut into kLongSegments time slices; in every slice the phases of the
    /// display times modulo the (fitted) vblank period are summarised by the mean resultant length R (1 = all on one grid phase, 0 = phases
    /// spread evenly). A fixed-refresh display gives R ~ 1 in every slice whatever the game does (a stall or a late frame still lands on a
    /// vblank; a short off-grid cluster only lowers R slightly); VRR gives R ~ 0 (a 60 fps cadence on a 144 Hz grid cycles through 5 phases).
    /// Phases need no grid fit, so a regime change inside the window cannot corrupt the older slices.
    void EvalLong() {
        long_valid_ = false;
        const std::size_t m = long_.size();
        if (m < kLongMinSamples || period_ms_ <= 0.0 || long_.back().t - long_.front().t < kLongWindowMs * 0.98) {
            return;
        }
        constexpr double kTwoPi = 6.283185307179586;
        // the window system's period (a fit over a regime change can be pulled up to 5 % away from it); a slice is 1 s = ~100 periods, so a
        // 0.1 % error of the hint only smears the phase by 0.1 period
        const double period = hint_ms_ > 0.0 ? hint_ms_ : period_ms_; // (LooksVariable needs the hint anyway)
        const double t_first = long_.front().t;
        const double seg_ms = kLongWindowMs / kLongSegments;
        double sc[kLongSegments] = {}, ss[kLongSegments] = {};
        std::size_t seg_n[kLongSegments] = {}, late = 0;
        for (std::size_t i = 0; i < m; ++i) {
            const Sample& s = long_[i];
            const double ph = kTwoPi * std::fmod(s.t - t_first, period) / period;
            const std::size_t seg = std::min<std::size_t>(kLongSegments - 1, static_cast<std::size_t>((s.t - t_first) / seg_ms));
            sc[seg] += std::cos(ph);
            ss[seg] += std::sin(ph);
            ++seg_n[seg];
            if (i > 0 && game_step_ms_ > 0.0 && s.t - long_[i - 1].t > 1.5 * game_step_ms_) {
                ++late;
            }
        }
        long_segments_off_ = 0;
        double r_sum = 0.0;
        std::size_t used = 0;
        for (std::size_t g = 0; g < kLongSegments; ++g) {
            if (seg_n[g] < 8) {
                continue; // a slice swallowed by a stall carries no information either way
            }
            const double r = std::sqrt(sc[g] * sc[g] + ss[g] * ss[g]) / static_cast<double>(seg_n[g]);
            r_sum += r;
            ++used;
            long_segments_off_ += r < kLongMaxR;
        }
        long_used_segments_ = used;
        long_r_ = used ? r_sum / static_cast<double>(used) : 1.0;
        long_late_ = static_cast<double>(late) / static_cast<double>(m);
        long_valid_ = used >= kLongSegments - 1;
    }

    void Fit() {
        const std::size_t m = samples_.size();
        if (m < 3) {
            anchor_t_ = samples_.back().t;
            anchor_n_ = samples_.back().n;
            rms_ = 0.0;
            fixed_ok_ = false;
            return;
        }
        // least squares t = a + n * P over the window, n relative to the newest sample (numerically safe)
        const std::int64_t n0 = samples_.back().n;
        const double t0 = samples_.back().t;
        double sn = 0, st = 0, snn = 0, snt = 0;
        for (const Sample& s : samples_) {
            const double n = static_cast<double>(s.n - n0);
            const double t = s.t - t0;
            sn += n;
            st += t;
            snn += n * n;
            snt += n * t;
        }
        const double dm = static_cast<double>(m);
        const double den = dm * snn - sn * sn;
        if (den <= 0.0) {
            return;
        }
        double slope = (dm * snt - sn * st) / den;
        // the fitted period is only trusted close to the hint (the display is a fixed-refresh one) or when nothing is known
        const bool plausible = slope > 0.5 && slope < 1000.0 && (hint_ms_ <= 0.0 || std::fabs(slope - hint_ms_) < 0.05 * hint_ms_);
        if (plausible) {
            period_ms_ = slope;
        } else {
            slope = period_ms_; // keep the known period; the residual below then exposes samples that are not on its grid (VRR)
        }
        const double icpt = (st - slope * sn) / dm;
        anchor_t_ = t0 + icpt;
        anchor_n_ = n0;
        double sq = 0.0;
        for (const Sample& s : samples_) {
            const double e = (s.t - t0) - (icpt + slope * static_cast<double>(s.n - n0));
            sq += e * e;
        }
        rms_ = std::sqrt(sq / dm);
        fixed_ok_ = plausible;
        // a hint-less fit that is far off from the true grid shows up as a large residual: Valid() then stays false
    }

    std::deque<Sample> samples_;
    std::deque<Sample> long_;
    std::uint32_t long_since_eval_{0};
    std::size_t long_segments_off_{0};
    bool long_valid_{false};
    std::size_t long_used_segments_{0};
    double long_r_{1.0}, long_late_{0.0}, game_step_ms_{0.0};
    std::int64_t index_{0};
    double hint_ms_{0.0};
    double period_ms_{0.0};
    double anchor_t_{0.0};
    std::int64_t anchor_n_{0};
    double rms_{0.0};
    bool fixed_ok_{false};
};

/// Number of vblanks a frame was on screen, from the display times of the frame and of the next one (0 = replaced within one refresh).
inline int ShownVblanks(double display_dt_ms, double period_ms) {
    if (period_ms <= 0.0) {
        return -1;
    }
    return static_cast<int>(std::llround(display_dt_ms / period_ms));
}

/// Judder: a frame is shown for a wrong number of vblanks when it is neither floor(ideal) nor ceil(ideal) (ideal = refresh * frame step).
inline bool WrongVblankCount(int shown, double ideal) {
    const int lo = static_cast<int>(std::floor(ideal + 1e-9));
    const int hi = static_cast<int>(std::ceil(ideal - 1e-9));
    return shown < lo || shown > hi;
}

} // namespace NvnVk::Pace
