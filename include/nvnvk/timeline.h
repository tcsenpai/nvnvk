// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Per-call timeline of the NVN functions the guest calls: which call, on which guest core, when it started and how long the host
// spent inside it. Used to compare the real driver's latencies (a hook layer that runs the original driver and records the
// calls) with this layer's. Also hosts the artificial per-function latency knob of the layer.
//
//   NVNVK_TIMELINE=<seconds>   record every call; the file is written once, <seconds> after the first call
//   NVNVK_TIMELINE_FILE=<path> (default <cache dir>/nvn_timeline.bin); format: tools/eden/timeline_report.py
//   NVNVK_DELAY=<pattern>:<us>[:pre],...   each call of a matching function additionally takes <us> microseconds of host time
//                                 (busy wait up to 50 us, sleep above), after the call ("completion latency", default) or
//                                 before it (":pre"). Pattern: exact name, prefix with a trailing '*', or '*' for every function.

#pragma once

#include <cstdint>
#include <string_view>

namespace NvnVk::Timeline {

[[nodiscard]] bool Enabled();
/// Monotonic nanoseconds since the first use of the clock.
[[nodiscard]] std::uint64_t NowNs();
/// Returns the id to pass to Record for this function name (stable per name).
[[nodiscard]] std::uint16_t RegisterName(std::string_view name);
void Record(std::uint16_t name_id, std::uint32_t core, std::uint64_t start_ns, std::uint64_t duration_ns, std::uint32_t arg0,
            std::uint32_t arg1 = 0, std::uint32_t result = 0, std::uint32_t thread_id = 0);

struct Delay {
    std::uint32_t ns{0};
    bool pre{false};
};
/// The artificial latency configured for `name` (NVNVK_DELAY), {0, false} when none.
[[nodiscard]] Delay DelayFor(std::string_view name);
/// Spend `ns` nanoseconds of host time.
void Burn(std::uint32_t ns);

} // namespace NvnVk::Timeline
