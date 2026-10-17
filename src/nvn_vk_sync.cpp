// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <string_view>

#include "nvn_vk_firstuse.h"
#include "nvn_vk_guest_wait.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_watchdog.h"

namespace NvnVk {

void Sync::Fence(u64 timeline_value) {
    issued_.store(true, std::memory_order_release);
    {
        std::scoped_lock lock{mutex_};
        value.store(timeline_value);
    }
    cv_.notify_all();
}

void Sync::FenceQueued(u64 timeline_value) {
    issued_.store(true, std::memory_order_release);
    {
        std::scoped_lock lock{mutex_};
        value.store(timeline_value);
        if (pending_.load(std::memory_order_relaxed) != 0) {
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    cv_.notify_all();
}

void Sync::WaitFencedGuest() {
    if (GuestFenced() || !FenceIssued()) {
        return; // never fenced: signalled (see FenceIssued)
    }
    Watchdog::BlockScope scope{"Sync::WaitFencedGuest (waiting for the replay thread / nvnQueueFenceSync to fence the sync)",
                               reinterpret_cast<u64>(this)};
    std::unique_lock lock{mutex_};
    while (!cv_.wait_for(lock, std::chrono::milliseconds(100), [&] { return GuestFenced(); })) {
        if (Watchdog::WaitsAborted()) {
            return;
        }
    }
    Watchdog::NoteWait("Sync::WaitFencedGuest", reinterpret_cast<u64>(this), Value(), 0);
}

void Sync::WaitFenced() {
    if (IsFenced()) {
        return;
    }
    Watchdog::BlockScope scope{"Sync::WaitFenced (sync was never fenced: waiting for nvnQueueFenceSync / a submit)",
                               reinterpret_cast<u64>(this)};
    std::unique_lock lock{mutex_};
    while (!cv_.wait_for(lock, std::chrono::milliseconds(100), [&] { return IsFenced(); })) {
        if (Watchdog::WaitsAborted()) {
            return;
        }
    }
    Watchdog::NoteWait("Sync::WaitFenced", reinterpret_cast<u64>(this), Value(), 0);
}

Nvn::SyncWaitResult Sync::Wait(u64 timeout_ns) {
    using R = Nvn::SyncWaitResult;
    const auto start = std::chrono::steady_clock::now();
    const u64 fu_t0 = FirstUse::Enabled() ? FirstUse::MonoNs() : 0;
    if (!FenceIssued()) {
        Watchdog::NoteWait("nvnSyncWait on a never-fenced sync: already signalled", reinterpret_cast<u64>(this), 0, 0);
        return R::ALREADY_SIGNALED;
    }
    if (!GuestFenced()) {
        Watchdog::BlockScope scope{"nvnSyncWait on a sync whose fence is still queued (waiting for the replay thread)", reinterpret_cast<u64>(this),
                                   timeout_ns};
        std::unique_lock lock{mutex_};
        const auto end = GuestWait::DeadlineAfter(start, timeout_ns); // saturates: "nearly forever" never wraps into the past
        while (!GuestFenced()) {
            if (Watchdog::WaitsAborted()) {
                return R::FAILED;
            }
            auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
            if (until > end) {
                until = end;
            }
            if (cv_.wait_until(lock, until, [&] { return GuestFenced(); })) {
                break;
            }
            if (std::chrono::steady_clock::now() >= end) {
                Watchdog::NoteWait("nvnSyncWait(unfenced) timed out", reinterpret_cast<u64>(this), timeout_ns, 2);
                return R::TIMEOUT_EXPIRED;
            }
        }
        if (fu_t0) FirstUse::GuestWait("nvnSyncWait_unfenced", this, fu_t0, FirstUse::MonoNs());
    }
    const u64 v = Value();
    if (ctx.CompletedValue() >= v) {
        Watchdog::NoteWait("nvnSyncWait already signalled", reinterpret_cast<u64>(this), v, 0);
        return R::ALREADY_SIGNALED;
    }
    u64 remaining = timeout_ns;
    if (timeout_ns != ~0ull) {
        const auto spent = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
        remaining = static_cast<u64>(spent.count()) >= timeout_ns ? 0 : timeout_ns - static_cast<u64>(spent.count());
    }
    Watchdog::BlockScope scope{"nvnSyncWait: waiting for the GPU to reach the sync's timeline value", reinterpret_cast<u64>(this), v};
    const u64 fu_t1 = FirstUse::Enabled() ? FirstUse::MonoNs() : 0;
    const VkResult wr = ctx.WaitTimelineGuest(v, remaining);
    if (fu_t1) FirstUse::GuestWait("nvnSyncWait_gpu", this, fu_t1, FirstUse::MonoNs());
    Watchdog::NoteWait("nvnSyncWait (timeline)", reinterpret_cast<u64>(this), v, static_cast<s64>(wr));
    switch (wr) {
    case VK_SUCCESS: return R::CONDITION_SATISFIED;
    case VK_TIMEOUT: return R::TIMEOUT_EXPIRED;
    default: return R::FAILED;
    }
}

namespace {
/// NVNVK_GUEST_SLEEP parsed once: bit 0 = pacing, bit 1 = nvnSyncWait, bit 2 = "always" (no Policy holds).
int GuestSleepMode() {
    static const int mode = [] {
        const char* e = GetEnv("NVNVK_GUEST_SLEEP");
        const std::string_view v{e ? e : ""};
        if (v == "0") return 0;
        if (v == "pace") return 1;
        if (v == "sync") return 2;
        if (v == "always") return 7;
        return 3;
    }();
    return mode;
}
} // namespace

bool GuestWait::SleepEnabled(Kind kind) {
    return (GuestSleepMode() & (kind == Kind::Pace ? 1 : 2)) != 0;
}

GuestWait::Policy& GuestWait::ActivePolicy() {
    static Policy policy;
    static const bool init = [] {
        Policy::Params p{};
        p.enabled = (GuestSleepMode() & 4) == 0;
        policy.SetParameters(p);
        return true;
    }();
    (void)init;
    return policy;
}

namespace {
/// nvnSyncWait series split into several guest calls by Host::DeferGuestRetry (nvn_vk_guest_wait.h).
GuestWait::Table& GuestWaits() {
    static GuestWait::Table t;
    static const bool init = (t.SetPolicy(&GuestWait::ActivePolicy()), true);
    (void)init;
    return t;
}
} // namespace

u64 SyncGuestWaitRetries() {
    return GuestWaits().Retries();
}

GuestWait::Lateness::Snapshot SyncGuestWaitLateness() {
    return GuestWaits().Late().Get();
}

Nvn::SyncWaitResult Sync::WaitGuest(u64 timeout_ns, u64 sync_address) {
    // timeout 0 = poll: one plain check, never a sleep
    const auto& retry = ctx.create_info.defer_guest_retry;
    const u32 thread = timeout_ns != 0 && retry && GuestWait::SleepEnabled(GuestWait::Kind::Sync) && ctx.create_info.guest_thread_id
                           ? ctx.create_info.guest_thread_id()
                           : 0;
    if (thread == 0) {
        return Wait(timeout_ns);
    }
    GuestWait::Policy& policy = GuestWait::ActivePolicy();
    return GuestWait::Call(
        GuestWaits(), thread, sync_address, timeout_ns, [&](u64 ns) { return Wait(ns); },
        [&](u64 ns) { return policy.UseGuest(thread, GuestWait::Clock::now()) && retry(ns); },
        [] { return GuestWait::Clock::now(); });
}

// ---- Event -----------------------------------------------------------------------------------------

std::atomic_ref<u32> Event::Counter() const {
    u8* base = memory_pool->host_ptr + memory_offset;
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(base));
}

u32 Event::Value() const {
    return Counter().load(std::memory_order_acquire);
}

void Event::Signal(Nvn::EventSignalMode mode, u32 value) {
    {
        std::scoped_lock lock{mutex_};
        auto c = Counter();
        if (mode == Nvn::EventSignalMode::ADD) {
            c.fetch_add(value, std::memory_order_release);
        } else {
            c.store(value, std::memory_order_release);
        }
    }
    cv_.notify_all();
}

bool Event::Satisfied(Nvn::EventWaitMode mode, u32 value) const {
    const u32 cur = Value();
    if (mode == Nvn::EventWaitMode::EQUAL) {
        return cur == value;
    }
    return static_cast<s32>(cur - value) >= 0;
}

void Event::Wait(Nvn::EventWaitMode mode, u32 value) {
    std::unique_lock lock{mutex_};
    if (Satisfied(mode, value)) {
        return;
    }
    Watchdog::BlockScope scope{mode == Nvn::EventWaitMode::EQUAL ? "Event::Wait(EQUAL): counter != value" : "Event::Wait(GEQUAL): counter < value",
                               reinterpret_cast<u64>(this), value};
    // The counter may also be changed by a guest CPU store without notification: poll with a short timeout.
    while (!Satisfied(mode, value)) {
        cv_.wait_for(lock, std::chrono::milliseconds(1));
        if (Watchdog::WaitsAborted()) {
            return;
        }
    }
    Watchdog::NoteWait("Event::Wait", reinterpret_cast<u64>(this), value, 0);
}

} // namespace NvnVk
