// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Synthetic presentation test (`za --pacing-test`, docs/pacing.md): a moving pattern at the game's 60 fps, presented through the very same
// Window (swapchain, acquire pacing, replay-thread present queue, Window::Present with the pacing policies) as the game, one telemetry
// file per policy. No game, no save. Needs ConfigureContext + UseDefaultBackends before.
#pragma once

#include <atomic>
#include <string>

#include "nvn_vk_types.h"

namespace NvnVk {

struct PaceTestOptions {
    double seconds_per_policy{20.0};
    double warmup_s{2.5};
    std::string directory; ///< pacing-test-<policy>.csv (+ .summary.txt) and pacing-test-report.txt are written here
    u64 native_window{};   ///< value handed to ContextCreateInfo::create_surface
};

/// Runs the test on the calling thread (not the one that pumps window events). Returns the report text; empty when the test could not start
/// (the reason is logged). `stop` aborts it early (window closed).
std::string RunPacingTest(const PaceTestOptions& options, const std::atomic<bool>& stop);

} // namespace NvnVk
