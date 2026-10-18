// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// First-use work accounting (env NVNVK_FIRSTUSE=<file>, NVNVK_FIRSTUSE_MS=<threshold, default 8>; default OFF = one load of a plain
// bool per scope). Every job of the replay FIFO is timed (wall, thread CPU time, queue wait); the time spent in the categories below
// is accounted EXCLUSIVELY (nested scopes subtract) per job, and jobs slower than the threshold are written to the file with their
// breakdown. Waits of guest threads (nvnSyncWait on a never-fenced sync, a full replay backlog, ring waits) are written with absolute
// CLOCK_MONOTONIC ns so a slow job can be matched with the guest wait it caused (work/implD/fu.py). Scopes outside a job (guest threads)
// log themselves when they exceed the threshold.
// NVNVK_TELEMETRY (the per-frame CSV) also switches the accounting on (no file output then): every scope end adds its exclusive time to the
// cumulative Totals() (replay-thread jobs vs all other threads), which the telemetry turns into per-frame columns and the late-frame
// attribution of its summary.

#pragma once

#include "nvn_vk_env.h"
#include "nvn_vk_async_writer.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <time.h>

#include <pthread.h>

#include "nvn_vk_types.h"

namespace NvnVk::FirstUse {

enum Cat : unsigned {
    kTexTrack,     ///< NvnTextureBacking::GetPoolTrack (write-tracker registration of a pool, backing runs)
    kTexContent,   ///< TextureContent::Create (+ layout computation) for a texture sampled the first time
    kTexUpload,    ///< TextureContent::EnsureUpToDate (poll + de-swizzle recording + staging)
    kStaging,      ///< staging / scratch buffer creation of the uploader
    kView,         ///< vkCreateImageView
    kSampler,      ///< vkCreateSampler
    kImage,        ///< vmaCreateImage
    kPoolImport,   ///< memory pool import / device buffer creation
    kShaderWait,   ///< draw blocked on a shader variant
    kShaderBind,   ///< BindProgramShaders (cmd recording of the shader objects)
    kDescRing,     ///< descriptor ring wait / allocation
    kUploadRing,   ///< upload ring wait
    kSubmitLock,   ///< waiting for submit_mutex
    kQueueSubmit,  ///< SubmitSession::Flush (vkQueueSubmit2 + bookkeeping)
    kImmediate,    ///< Context::ImmediateSubmit (synchronous submit + wait)
    kHostWait,     ///< CutForHostWait (sync / event waits of the replay)
    kPresent,      ///< Window::Present
    kTrackWatch,   ///< BuildPoolTrack: guest watch words lookup
    kTrackRegister,///< BuildPoolTrack: WriteTracker::Register
    kTrackRuns,    ///< BuildPoolTrack: guest backing runs
    kTrackRegistry,///< BuildPoolTrack: GuestWriteRegistry::Add
    kKernel,       ///< compute kernel / decoder creation of the texture uploader (first use)
    kGc,           ///< garbage thread: deferred destruction of Vulkan objects / buffers
    kOther,
    kCount
};

inline constexpr const char* kCatName[kCount] = {"tex_track", "tex_content", "tex_upload", "staging", "view", "sampler", "image",
                                                 "pool_import", "shader_wait", "shader_bind", "desc_ring", "upload_ring",
                                                 "submit_lock", "queue_submit", "immediate", "host_wait", "present", "track_watch", "track_register", "track_runs", "track_registry", "kernel", "gc", "other"};

inline u64 MonoNs() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ull + static_cast<u64>(ts.tv_nsec);
}
inline u64 CpuNs() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ull + static_cast<u64>(ts.tv_nsec);
}

struct State {
    Io::AsyncFile file; ///< the scopes end on guest/replay threads: lines are written by the diagnostics writer
    u64 threshold_ns{8'000'000};
    State() {
        if (const char* p = ::NvnVk::GetEnv("NVNVK_FIRSTUSE"); p && *p) {
            file = Io::AsyncFile{Io::DiagWriter(), p, "w"};
        }
        if (const char* m = ::NvnVk::GetEnv("NVNVK_FIRSTUSE_MS"); m && *m) {
            threshold_ns = static_cast<u64>(std::atof(m) * 1e6);
        }
    }
};
inline State& St() {
    static State s;
    return s;
}
inline bool TelemetryRequested() {
    const char* e = ::NvnVk::GetEnv("NVNVK_TELEMETRY");
    return e && *e && !(e[0] == '0' && !e[1]);
}
/// Event log file requested (NVNVK_FIRSTUSE) / accounting on (the log file or the telemetry CSV wants it). Both are decided by Init() at
/// run time, NOT by static initialisers: the `za` launcher sets NVNVK_TELEMETRY inside its own process, after static initialisation, so
/// reading the environment at load time would silently leave the cause columns of the telemetry off.
inline bool g_log = false;
inline bool g_on = false;
/// Reads the environment; call once, after the launcher has set it and before any guest thread runs (Nvn::InstallNative).
inline void Init() {
    g_log = St().file.Valid();
    g_on = g_log || TelemetryRequested();
}
[[nodiscard]] inline bool Enabled() { return g_on; }

/// Cumulative exclusive scope time / counts per category since the start, split into the replay thread (inside a job) and every other
/// thread (guest threads, background workers, the garbage thread), plus the time guest threads waited on the replay thread / GPU.
struct Totals {
    std::atomic<u64> job_ns[kCount]{}, job_n[kCount]{};
    std::atomic<u64> oth_ns[kCount]{}, oth_n[kCount]{};
    std::atomic<u64> guest_wait_ns{}, guest_wait_n{};
};
inline Totals& Tot() {
    static Totals t;
    return t;
}

struct Acc {
    u64 ns[kCount]{};
    u32 n[kCount]{};
    const char* tag{};
    u64 seq{};
    u64 wall0{}, cpu0{}, enq_ns{};
    u64 depth{};
    bool in_job{false};
};
inline thread_local Acc t_acc;

struct Scope;
inline thread_local Scope* t_top = nullptr;

inline const char* ThreadName() {
    static thread_local char name[24];
    if (!name[0]) pthread_getname_np(pthread_self(), name, sizeof(name));
    return name;
}

/// Exclusive-time scope. `detail` is only used by the guest-side single-event log.
struct Scope {
    Cat cat;
    bool on;
    u64 t0{}, child{};
    Scope* parent{};
    const char* detail;
    explicit Scope(Cat c, const char* d = nullptr) : cat(c), on(g_on), detail(d) {
        if (on) {
            t0 = MonoNs();
            parent = t_top;
            t_top = this;
        }
    }
    ~Scope() {
        if (!on) return;
        const u64 t1 = MonoNs();
        const u64 d = t1 - t0;
        t_acc.ns[cat] += d - child;
        ++t_acc.n[cat];
        {
            Totals& tot = Tot();
            auto& ns = t_acc.in_job ? tot.job_ns[cat] : tot.oth_ns[cat];
            auto& n = t_acc.in_job ? tot.job_n[cat] : tot.oth_n[cat];
            ns.fetch_add(d - child, std::memory_order_relaxed);
            n.fetch_add(1, std::memory_order_relaxed);
        }
        if (parent) parent->child += d;
        t_top = parent;
        if (g_log && !t_acc.in_job && d >= St().threshold_ns) {
            char buf[320];
            std::snprintf(buf, sizeof(buf), "G %s cat=%s dur_ms=%.3f t0=%llu t1=%llu %s\n", ThreadName(), kCatName[cat], d / 1e6,
                          static_cast<unsigned long long>(t0), static_cast<unsigned long long>(t1), detail ? detail : "");
            St().file.Append(buf);
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline void JobBegin(const char* tag, u64 seq, u64 enq_ns, u64 depth) {
    if (!g_on) return;
    Acc& a = t_acc;
    for (unsigned i = 0; i < kCount; ++i) {
        a.ns[i] = 0;
        a.n[i] = 0;
    }
    a.tag = tag;
    a.seq = seq;
    a.enq_ns = enq_ns;
    a.depth = depth;
    a.in_job = true;
    a.wall0 = MonoNs();
    a.cpu0 = CpuNs();
}

inline void JobEnd() {
    if (!g_on) return;
    Acc& a = t_acc;
    const u64 t1 = MonoNs();
    const u64 wall = t1 - a.wall0;
    a.in_job = false;
    if (!g_log || wall < St().threshold_ns) return;
    const u64 cpu = CpuNs() - a.cpu0;
    char buf[640];
    int o = std::snprintf(buf, sizeof(buf), "J seq=%llu %s t0=%llu t1=%llu wall_ms=%.3f cpu_ms=%.3f qwait_ms=%.3f depth=%llu",
                          static_cast<unsigned long long>(a.seq), a.tag, static_cast<unsigned long long>(a.wall0),
                          static_cast<unsigned long long>(t1), wall / 1e6, cpu / 1e6, a.enq_ns ? (a.wall0 - a.enq_ns) / 1e6 : 0.0,
                          static_cast<unsigned long long>(a.depth));
    u64 attributed = 0;
    for (unsigned i = 0; i < kCount; ++i) {
        if (a.n[i] && a.ns[i] >= 200'000 && o < static_cast<int>(sizeof(buf)) - 64) {
            o += std::snprintf(buf + o, sizeof(buf) - o, " %s=%.2f/%u", kCatName[i], a.ns[i] / 1e6, a.n[i]);
        }
        attributed += a.ns[i];
    }
    if (o < static_cast<int>(sizeof(buf)) - 32) {
        std::snprintf(buf + o, sizeof(buf) - o, " unattrib=%.2f", (wall > attributed ? wall - attributed : 0) / 1e6);
    }
    St().file.Append(std::string{buf} + "\n");
}

/// A guest thread waited `t1 - t0` ns for `what` (object `obj`, job seq `by_seq` that released it, 0 = unknown).
inline void GuestWait(const char* what, const void* obj, u64 t0, u64 t1, u64 by_seq = 0) {
    if (!g_on) return;
    Tot().guest_wait_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    Tot().guest_wait_n.fetch_add(1, std::memory_order_relaxed);
    if (!g_log || t1 - t0 < St().threshold_ns) return;
    char buf[320];
    std::snprintf(buf, sizeof(buf), "W %s %s obj=%p dur_ms=%.3f t0=%llu t1=%llu by_seq=%llu\n", ThreadName(), what, obj, (t1 - t0) / 1e6,
                  static_cast<unsigned long long>(t0), static_cast<unsigned long long>(t1), static_cast<unsigned long long>(by_seq));
    St().file.Append(buf);
}

} // namespace NvnVk::FirstUse
