// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Stall watchdog of the NVN->Vulkan backend (docs/architecture.md).
//
// Enabled by default (NVNVK_WATCHDOG=0 turns it off, NVNVK_WATCHDOG=<seconds> sets the stall threshold, default 8 s). A
// background thread watches the present counter; when no frame was presented for the threshold (or a trigger file appears)
// it writes ONE full diagnosis (per stall episode) to the log and to <dir>/watchdog_<pid>_<n>.txt:
//   * the last 64 NVN calls of every guest core (name, first four arguments, guest LR, age, still-running flag) and the
//     NVN call each core is inside right now,
//   * the blocking waits of the backend (sync / event / timeline / lock waits with object and value),
//   * every host thread's name, kernel state, wait channel and a symbolised backtrace (signal-based capture, see the .cpp),
//   * every guest thread (kernel state, wait reason, saved PC/LR, backtrace) through a provider the emulator registers,
//   * Vulkan context state: timeline counter vs expected (device lost?), pending submits, deferred destruction and host-op
//     queues, the submit lock, last syncs/events waited on, swapchain state, descriptor ring, shader manager, texture backing,
//     write tracker.
// The hot-path costs are two relaxed stores + one steady_clock read per NVN call and a slot claim per blocking wait.
//
// Environment: NVNVK_WATCHDOG_DIR (default $XDG_CACHE_HOME/nvnvk), NVNVK_WATCHDOG_TRIGGER=<file> (create it to force a
// dump; it is deleted afterwards), NVNVK_WATCHDOG_GDB=1 (additionally run `gdb -p` for full-DWARF stacks into <dump>.gdb.txt).

#pragma once

#include <functional>
#include <string>
#include <vector>

#include "nvn_vk_types.h"

namespace NvnVk::Watchdog {

constexpr unsigned kMaxCores = 8;
constexpr unsigned kCallRingSize = 64;

/// Record that guest core `core` enters NVN function `name` (a string with static lifetime). Returns a token for CallEnd.
u64 CallBegin(unsigned core, const char* name, const u64* args4, u64 guest_lr);
void CallEnd(unsigned core, u64 token);

/// RAII helper for CallBegin/CallEnd.
class CallScope {
public:
    CallScope(unsigned core, const char* name, const u64* args4, u64 lr) : core_(core), token_(CallBegin(core, name, args4, lr)) {}
    ~CallScope() { CallEnd(core_, token_); }
    CallScope(const CallScope&) = delete;
    CallScope& operator=(const CallScope&) = delete;

private:
    unsigned core_;
    u64 token_;
};

/// Marks the calling thread as blocked in `what` (static string) on object `a` / value `b` for the scope's lifetime. The
/// watchdog lists every active scope with its age. Cheap enough for every potentially long wait.
class BlockScope {
public:
    BlockScope(const char* what, u64 a = 0, u64 b = 0);
    ~BlockScope();
    BlockScope(const BlockScope&) = delete;
    BlockScope& operator=(const BlockScope&) = delete;

private:
    int slot_;
};

/// Cumulative NVN-call statistics for performance work: time guest core `i` spent inside NVN calls (includes blocking waits) and
/// time spent in each kind of BlockScope (all threads), both since process start.
struct CoreTimeStat {
    u64 calls{};
    u64 ns{};
};
struct BlockTimeStat {
    const char* what{};
    u64 count{};
    u64 ns{};
};
std::vector<CoreTimeStat> CoreTimeStats();
std::vector<BlockTimeStat> BlockTimeStats();

/// Last sync / event wait of the backend (shown in the diagnosis).
void NoteWait(const char* kind, u64 object, u64 value, s64 result);

/// Extra diagnosis section; `fn` runs on a helper thread with a deadline (a section stuck on a held lock is itself reported).
void AddSection(std::string name, std::function<std::string()> fn);
void RemoveSection(const std::string& name);

/// While this returns true the emulation is intentionally not presenting (paused): no stall is reported.
void SetSuppress(std::function<bool()> fn);

/// Starts the thread (idempotent, no-op when disabled by NVNVK_WATCHDOG=0). Stop() joins it (also waits a bounded time for a dump).
void Start();
void Stop();
[[nodiscard]] bool Enabled();

/// Emulator shutdown: every backend wait made for a guest thread (sync / event / timeline / descriptor-ring waits) returns promptly
/// from now on, so a guest thread blocked inside an NVN call cannot keep the emulation from stopping (before this, closing the
/// window while a guest thread waited on a sync/event that never completes hung the emu-thread stop path).
void AbortBlockedWaits();
[[nodiscard]] bool WaitsAborted();

/// Builds the full diagnosis, logs its headline and writes it to a file (path returned in `path_out` when not null).
/// Used by the stall detector, the trigger file, the guest-abort hook and tests. Safe from any thread.
std::string Dump(const char* reason, std::string* path_out = nullptr);

/// One line of resource counters for leak / growth tracking (soak tests): process RSS / fds / threads, Vulkan memory (VMA), NVN
/// object table sizes with lifetime create/destroy counts and pool bytes, deferred-destruction / host-op queues, descriptor ring
/// wraps, shader manager and texture backing sizes. Logged every 30 s by the native layer ("NVN native: resources: ...").
std::string ResourceSummary();

} // namespace NvnVk::Watchdog
