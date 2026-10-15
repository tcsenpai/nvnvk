// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Per-frame presentation telemetry (NVNVK_TELEMETRY=<file>, `za --telemetry`): a compact CSV with one row per game frame (guest present call,
// layer present, actual display time, vblank counts, repeat/duplicate/late flags, replay/GPU/guest times) plus a summary file. Format and
// metric definitions: docs/pacing.md; tools/telemetry_report.py turns the CSV into a one-page report.
#pragma once

#include <string>

#include "nvn_vk_types.h"

namespace NvnVk::Telemetry {

/// Where the display time of a frame came from.
enum class DisplaySource : char {
    None = 0,
    PresentTiming = 1, ///< VK_EXT_present_timing past presentation timing (first pixel visible)
    PresentWait = 2,   ///< completion of vkWaitForPresent2KHR (wake-up time after the image was shown)
};

/// One game frame as seen by the replay thread (Window::Present); times in steady_clock milliseconds (NowMs of the window).
struct FrameRecord {
    u64 frame{};            ///< 0-based game present index (assigned at the guest's nvnQueuePresentTexture call)
    double t_guest_ms{};    ///< guest called nvnQueuePresentTexture
    double t_layer_ms{};    ///< the replay thread started the present
    double t_queued_ms{};   ///< just before vkQueuePresentKHR (0 = never presented)
    double t_done_ms{};     ///< Window::Present finished
    double target_ms{};     ///< requested display time (timed policy), 0 = none
    double guest_ms{};      ///< guest render thread: acquire return -> present call (0 = unknown)
    double acq_wait_ms{};   ///< guest slept in the acquire pacing
    double pace_wait_ms{};  ///< replay thread waited for pacing in this present
    double step_ms{};       ///< the game's frame step (interval x 16.667)
    int repeats{};          ///< extra presents of this frame (vsync lock)
    bool dropped{};
    const char* mode{""};   ///< present mode name
    const char* policy{""}; ///< pacing policy in force
};

/// Key figures of a telemetry session (the synthetic presentation test compares policies with them).
struct Metrics {
    u64 frames{};
    u64 frames_with_display{};
    u64 frames_with_vblanks{};
    u64 wrong{};             ///< frames shown for a vblank count other than floor/ceil(ideal)
    u64 wrong_not_late{};    ///< the same, excluding frames next to a game-late interval
    double ideal_vblanks{};
    double refresh_hz{};
    bool variable{};
    double disp_p50_ms{}, disp_p99_ms{}, disp_max_ms{};
    double latency_p50_ms{}, latency_p99_ms{}; ///< present call -> display (NaN when unknown)
    double fps{};
    u64 late{};
    u64 dropped{};
    [[nodiscard]] double JudderPct() const { return frames_with_vblanks ? 100.0 * static_cast<double>(wrong) / static_cast<double>(frames_with_vblanks) : -1.0; }
    [[nodiscard]] double JudderNotLatePct() const { return frames_with_vblanks ? 100.0 * static_cast<double>(wrong_not_late) / static_cast<double>(frames_with_vblanks) : -1.0; }
};

/// Starts a fresh session writing to `path` (finishes the current one first): the synthetic presentation test writes one file per policy.
void BeginSession(const std::string& path);
/// Finishes the session (all rows written, summary file) and returns its metrics.
Metrics EndSession();

/// True when telemetry is on (env NVNVK_TELEMETRY set or SetPath called).
bool Enabled();
/// Turns telemetry on with this output path (frontends; the env variable does the same).
void SetPath(const std::string& path);
/// Key/value of the CSV header and the summary (device, window system, refresh, swapchain, policy ...); later calls replace the value.
void SetMeta(const std::string& key, const std::string& value);
/// A line `#event t_ms=<t> <text>` in the CSV (swapchain recreated, VRR detected, policy switched ...).
void Event(const std::string& text);
/// Best estimate of the refresh period (ms; 0 = unknown) and whether the display looks variable-refresh (no vblank counts then).
void SetRefresh(double period_ms, bool variable);
/// Maps the present id of the first vkQueuePresentKHR of `frame` to it (before the call: the display time can arrive before it returns).
void NotePresentId(u64 present_id, u64 frame);
/// A frame completed in the replay thread.
void OnFrame(const FrameRecord& record);
/// Display feedback for a present id (any thread).
void OnDisplay(u64 present_id, double t_ms, DisplaySource source);
/// Summary lines, rewritten to <file>.summary.txt every 10 s and at Finish().
std::string SummaryText();
/// Writes everything still pending plus the summary; idempotent. Called at shutdown.
void Finish();

} // namespace NvnVk::Telemetry
