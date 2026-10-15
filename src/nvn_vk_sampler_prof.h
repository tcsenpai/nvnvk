// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVNVK_SAMPLE_PROF=<hz>: statistical profiler of the replay thread (no perf here). A POSIX timer on the thread's CPU-time clock
// delivers a signal at <hz> of the thread's own CPU time; the handler stores the interrupted instruction pointer. The histogram is
// written (with /proc/self/maps) to NVNVK_SAMPLE_PROF_OUT when the final report is built. tools: work/nightB/symb.py.
#pragma once

namespace NvnVk::SampleProf {
/// Starts sampling the calling thread (once per thread; no-op unless NVNVK_SAMPLE_PROF is set).
void StartThisThread();
/// Writes the samples gathered so far (no-op without the env variable).
void Dump();
} // namespace NvnVk::SampleProf
