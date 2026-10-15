// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Hitch detector host side (docs/performance.md). Default OFF: NVNVK_HITCH=<file> enables it; the disabled hot path is one load of a
// plain bool. All times are CLOCK_MONOTONIC ns (the same clock as NVNVK_PACING_LOG t_ms and NVNVK_FIRSTUSE), so tools/hitch/an.py
// can put every line on the frame timeline of a run.
//   E <thread> <cat> t0=<ns> t1=<ns> dur_ms=<ms> <detail>   an event: svc that ran > 1 ms on a guest core without a thread switch,
//                                                           shader-cache writes, the 5 s stats/summary writers, heap/GC style work
//   T t=<ns> <tid> <comm> minflt=<d> majflt=<d> run_ms=<d> wait_ms=<d> st=<c>
//                                                           sampler (NVNVK_HITCH_MS, default 20): per-thread deltas since the last tick,
//                                                           written only when majflt>0 or minflt>=64 or runqueue delay>=2 ms or state D
//   I t=<ns> read=<bytes> write=<bytes>                     /proc/self/io deltas per tick (only >= 128 KiB)
//   V t=<ns> key=<d> ...                                    /proc/vmstat reclaim / compaction / swap counters that moved
//   M t=<ns> rss_mib=<n> d=<n>                              VmRSS moved by >= 48 MiB within one tick
//   L t=<ns> late_ms=<n>                                    the sampler itself woke up > 3 ticks late (whole-process stall)
#pragma once

#include <cstdarg>

#include "nvnvk/types.h"

namespace NvnVk::Hitch {

extern bool g_on;

[[nodiscard]] inline bool Enabled() {
    return g_on;
}

u64 NowNs();

/// Writes one event line (callable from any thread; the caller already decided that the event is worth a line).
void Event(const char* cat, u64 t0, u64 t1, const char* fmt = nullptr, ...) __attribute__((format(printf, 4, 5)));

/// Logs `cat` when the scope lasted at least `min_ns` (default 1 ms). Free when the detector is off.
class Scope {
public:
    explicit Scope(const char* cat, u64 min_ns = 1'000'000) : cat_(cat), min_ns_(min_ns), t0_(g_on ? NowNs() : 0) {}
    ~Scope() {
        if (g_on) {
            const u64 t1 = NowNs();
            if (t1 - t0_ >= min_ns_) {
                Event(cat_, t0_, t1, "%s", detail_);
            }
        }
    }
    void Detail(const char* d) { detail_ = d; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    const char* cat_;
    u64 min_ns_;
    u64 t0_;
    const char* detail_ = "";
};

} // namespace NvnVk::Hitch
