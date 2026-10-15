// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Critical-path tracing of the emulated game (docs/architecture.md): a lock-free per-host-thread event ring (guest kernel waits,
// guest scheduler switches, NVN calls, the layer's own blocking waits, async-submit jobs) and a guest-PC sampler for the JIT cores.
// Off unless NVNVK_WAITLOG=<file> is set (NVNVK_PCSAMPLE=<hz> adds the sampler). The hot path of a disabled build is one
// load of a plain bool.
//
// File: "CRITTRC1", u64 monotonic ns at open, u64 CLOCK_REALTIME ns at open, then chunks {u32 type, u32 bytes, u32 host tid, u32 0}:
// 1 = records (48 bytes each, see Rec), 2 = names ("N <id> <text>\n"), 3 = host thread name ("T <tid> <comm>\n"), 4 = text snapshot
// (guest thread table), see tools/crit/critpath_report.py.

#pragma once

#include <functional>
#include <string>

#include "nvnvk/types.h"

namespace NvnVk::Crit {

enum class Kind : u8 {
    SvcBegin = 1,    ///< id = svc number, a/b/c = x0..x2, d = object key (0 if none)
    SvcEnd = 2,      ///< id = svc number, a = x0 on return (result), d = object key / signalled index
    Switch = 3,      ///< core, tid = thread scheduled in, a = thread scheduled out, id = 1 when the new thread is the idle thread
    HostBegin = 4,   ///< (unused: the host-call envelope is aggregated, see FuncStat)
    HostEnd = 5,
    HandlerBegin = 6, ///< (unused)
    HandlerEnd = 7,   ///< a long NVN handler call (>= 20 us): t = end, id = name id, a = duration ns, b = x0 on return, c = own time (without layer waits)
    WaitBegin = 8,   ///< layer blocking wait: id = name id, a/b = object / value
    WaitEnd = 9,
    JobBegin = 10,   ///< NvnSubmit job: id = name id
    JobEnd = 11,
    IdleBegin = 12,  ///< guest core has nothing to run
    IdleEnd = 13,
    Sample = 14,     ///< PC sample: a = guest pc (0 when not in JIT code), b = core state kind | arg << 8
    Mark = 15,       ///< id = name id, a/b = values
    ThreadCreate = 16, ///< (unused)
    FuncStat = 17,   ///< aggregated NVN handler calls of one guest thread since the last FuncStat: id = name id, a = calls, b = total ns, c = own ns
};

struct Rec {
    u64 t; ///< CLOCK_MONOTONIC ns
    u64 a, b, c, d;
    u32 tid; ///< guest thread id (0 on host threads that are not guest cores)
    u16 id;
    u8 core;
    u8 kind;
};
static_assert(sizeof(Rec) == 48);

/// What a guest core's host thread is doing (PC sampler: only Jit samples carry a guest PC).
enum CoreKind : u32 { kIdle = 0, kJit = 1, kSvc = 2, kHost = 3, kKernel = 4 };

extern bool g_enabled;
extern bool g_sampling;

[[nodiscard]] inline bool Enabled() {
    return g_enabled;
}
[[nodiscard]] inline bool Sampling() {
    return g_sampling;
}

u64 NowNs();

/// NVN handler timing: HandlerEnter() right before the handler, HandlerLeave() right after (own time = duration minus the
/// layer's WaitScope / BlockScope time inside). Calls are aggregated per (guest thread, name); long calls also get a HandlerEnd record.
u64 HandlerEnter();
void HandlerLeave(u16 id, u64 start, u64 result);

/// Appends one record to the calling host thread's ring (guest thread id / core are the values last set by SetGuestThread).
void Emit(Kind kind, u16 id = 0, u64 a = 0, u64 b = 0, u64 c = 0, u64 d = 0);

/// Interns a string (literals: the pointer is the key of a per-thread cache) and returns its id.
u16 Name(const char* text);
u16 NameStr(const std::string& text);

/// The guest core's host thread starts running guest thread `tid`.
void SetGuestThread(u32 core, u32 tid);
[[nodiscard]] u32 CurrentGuestThread();

void SetCoreState(u32 core, CoreKind kind, u32 arg = 0);

/// PC sampler: `halt(ctx)` must make the core's JIT return from Run soon (Dynarmic HaltExecution with the sample bit); the core's
/// host thread then calls FinishSample(core, pc).
void RegisterHalter(u32 core, void (*halt)(void*), void* ctx);
void FinishSample(u32 core, u64 pc);

/// Called by the flusher thread about every 2 s to append a text snapshot (guest thread table); runs on the flusher thread.
void SetSnapshotProvider(std::function<std::string()> fn);

/// Final flush; called by the emulator shutdown path (also runs at exit).
void Flush();

/// Scoped SVC-style wait record for the layer: WaitBegin/WaitEnd with name id.
class WaitScope {
public:
    WaitScope(const char* what, u64 a = 0, u64 b = 0) : active_(g_enabled), id_(0) {
        if (active_) {
            id_ = Name(what);
            Emit(Kind::WaitBegin, id_, a, b);
        }
    }
    ~WaitScope() {
        if (active_) {
            Emit(Kind::WaitEnd, id_);
        }
    }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

private:
    bool active_;
    u16 id_;
};

} // namespace NvnVk::Crit
