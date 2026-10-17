// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure logic of the guest kernel sleeps (no Vulkan). nvnSyncWait from a guest thread: a wait that does not end within a short
// host-side slice continues as a series of guest calls with kernel sleeps of the guest thread in between (Host::DeferGuestRetry),
// so that the waiting thread does not hold its emulated core. Policy: per guest thread, the sleeps (nvnSyncWait and the acquire
// pacing) stay in use only while the thread gets its core back promptly after them. The host wait, the retry request and the clock
// are injected: Sync::WaitGuest (nvn_vk_sync.cpp) passes the real ones, the unit test (tests/units/test_guest_wait.cpp, ctest -L
// cpu) fakes them.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>

#include "catalog/nvn_types.h"

namespace NvnVk::GuestWait {

using Clock = std::chrono::steady_clock;
using R = Nvn::SyncWaitResult;

/// NVN's "wait forever" timeout (NVN_WAIT_TIMEOUT_MAXIMUM). 0 = poll.
constexpr std::uint64_t kInfinite = ~0ull;

/// The two blocking waits of guest calls that can sleep the guest thread in the host's emulated kernel.
enum class Kind {
    Pace, ///< the acquire frame pacing (Window::Acquire)
    Sync, ///< nvnSyncWait (Sync::WaitGuest)
};

/// NVNVK_GUEST_SLEEP (default on): blocking waits of guest calls sleep the guest thread in the host's emulated kernel when the host
/// supports it, instead of waiting on the calling host thread, under the Policy below. "0" = off, "pace" / "sync" = only that wait,
/// "always" = both without the Policy (every thread sleeps, however late it resumes). Defined in nvn_vk_sync.cpp.
bool SleepEnabled(Kind kind);

/// The deadline of a wait of `timeout_ns` that starts at `now`; time_point::max() for kInfinite and for any timeout that does not
/// fit the clock (an NVN timeout is unsigned: "nearly forever" values must not wrap into the past).
inline Clock::time_point DeadlineAfter(Clock::time_point now, std::uint64_t timeout_ns) {
    const auto room = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::time_point::max() - now).count();
    if (timeout_ns == kInfinite || room <= 0 || timeout_ns >= static_cast<std::uint64_t>(room)) {
        return Clock::time_point::max();
    }
    return now + std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(static_cast<std::int64_t>(timeout_ns)));
}

/// Nanoseconds from `now` to `deadline` (0 when passed, kInfinite for time_point::max()).
inline std::uint64_t Remaining(Clock::time_point deadline, Clock::time_point now) {
    if (deadline == Clock::time_point::max()) {
        return kInfinite;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
    return ns > 0 ? static_cast<std::uint64_t>(ns) : 0;
}

/// How much later than asked guest threads came back from their kernel sleeps (their emulated core was busy with other threads).
/// Thread-safe, cumulative (report).
class Lateness {
public:
    void Note(Clock::duration late) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(late).count();
        const std::uint64_t v = ns > 0 ? static_cast<std::uint64_t>(ns) : 0;
        count_.fetch_add(1, std::memory_order_relaxed);
        sum_ns_.fetch_add(v, std::memory_order_relaxed);
        over1_.fetch_add(v > 1'000'000 ? 1 : 0, std::memory_order_relaxed);
        over4_.fetch_add(v > 4'000'000 ? 1 : 0, std::memory_order_relaxed);
        std::uint64_t m = max_ns_.load(std::memory_order_relaxed);
        while (v > m && !max_ns_.compare_exchange_weak(m, v, std::memory_order_relaxed)) {
        }
    }
    struct Snapshot {
        std::uint64_t count, sum_ns, over1, over4, max_ns;
    };
    [[nodiscard]] Snapshot Get() const {
        return {count_.load(std::memory_order_relaxed), sum_ns_.load(std::memory_order_relaxed), over1_.load(std::memory_order_relaxed),
                over4_.load(std::memory_order_relaxed), max_ns_.load(std::memory_order_relaxed)};
    }

private:
    std::atomic<std::uint64_t> count_{0}, sum_ns_{0}, over1_{0}, over4_{0}, max_ns_{0};
};

/// Whether a guest thread's blocking waits sleep in the guest kernel. They do while the thread gets its emulated core back promptly
/// after a sleep. The guest kernel does not time-slice threads of the same priority: on a core whose other threads run long, a woken
/// thread waits until the running one blocks, and each sleep delays the waiting thread (first title: 30 % of the frames late when its
/// render thread slept in every nvnSyncWait; second title: its media decoder threads block quickly, the resumes are prompt). When
/// `trip_count` of a window of `window` sleeps of a thread came back more than `late` after their end, that thread's waits stay on
/// the host for `hold` (they hold the core: the behaviour before 0.4.0), then it sleeps again. Thread-safe.
class Policy {
public:
    struct Params {
        bool enabled = true; ///< false: never hold (NVNVK_GUEST_SLEEP=always)
        std::uint32_t window = 256;
        std::uint32_t trip_count = 4;
        Clock::duration late = std::chrono::milliseconds(1);
        Clock::duration hold = std::chrono::seconds(10);
    };
    void SetParameters(const Params& p) { params_ = p; }
    [[nodiscard]] const Params& Parameters() const { return params_; }

    /// false = the thread's waits stay on the host until its hold ends.
    bool UseGuest(std::uint32_t thread, Clock::time_point now) const {
        std::scoped_lock lock{mutex_};
        const auto it = threads_.find(thread);
        return it == threads_.end() || now >= it->second.host_until;
    }
    /// A kernel sleep of `thread` ended `late` after its planned end (the thread resumed at `now`).
    void NoteResume(std::uint32_t thread, Clock::duration late, Clock::time_point now) {
        if (!params_.enabled) {
            return;
        }
        std::scoped_lock lock{mutex_};
        State& s = threads_[thread];
        if (now < s.host_until) {
            return; // the end of a series that started before the hold
        }
        ++s.count;
        if (late > params_.late) {
            ++s.late;
        }
        if (s.late >= params_.trip_count) {
            s.host_until = now + params_.hold;
            s.count = s.late = 0;
            ++holds_;
        } else if (s.count >= params_.window) {
            s.count = s.late = 0;
        }
    }
    /// Holds started (cumulative; report).
    [[nodiscard]] std::uint64_t Holds() const {
        std::scoped_lock lock{mutex_};
        return holds_;
    }

private:
    struct State {
        std::uint32_t count = 0;
        std::uint32_t late = 0;
        Clock::time_point host_until{};
    };
    Params params_{};
    mutable std::mutex mutex_;
    std::map<std::uint32_t, State> threads_;
    std::uint64_t holds_ = 0;
};

/// The policy of both waits (nvnSyncWait, the acquire pacing). Defined in nvn_vk_sync.cpp.
Policy& ActivePolicy();

struct Params {
    /// Host-side wait before the thread is put to sleep in the guest kernel: most waits end within it, and a kernel round trip
    /// costs more than this much waiting.
    std::uint64_t host_slice_ns = 300'000;
    /// Kernel sleep between two calls of a series (the latency with which the guest sees the condition).
    std::uint64_t guest_sleep_ns = 500'000;
    /// A repeated call comes back after one kernel sleep. An entry whose latest call is older than this is a leftover (the thread
    /// ended inside a series): a new call with the same key then starts a new series. Generous, because a sleeping thread may
    /// wait long for its core; it only bounds how long a leftover can be mistaken for a series.
    Clock::duration series_gap = std::chrono::seconds(5);
    /// Leftovers are pruned when the table reaches this size.
    std::size_t prune_at = 256;
};

/// The open series, by (guest thread id, guest sync address). Thread-safe.
class Table {
public:
    struct Start {
        bool repeated;              ///< the call continues a series (the guest slept in between)
        Clock::time_point deadline; ///< of the series' first call
    };

    /// Looks up the series of a call that starts at `now` with `timeout_ns`. A repeated call reports how late its sleep ended to
    /// the lateness statistics and the policy.
    Start Begin(std::uint32_t thread, std::uint64_t sync, std::uint64_t timeout_ns, Clock::time_point now) {
        std::scoped_lock lock{mutex_};
        if (const auto it = series_.find({thread, sync}); it != series_.end() && now - it->second.last < params_.series_gap) {
            lateness_.Note(now - it->second.wake);
            if (policy_) {
                policy_->NoteResume(thread, now - it->second.wake, now);
            }
            return {true, it->second.deadline};
        }
        return {false, DeadlineAfter(now, timeout_ns)};
    }
    /// The call ends the series (its result goes back to the guest).
    void End(std::uint32_t thread, std::uint64_t sync) {
        std::scoped_lock lock{mutex_};
        series_.erase({thread, sync});
    }
    /// The call asked the guest to sleep `sleep_ns` and call again: the series stays open with its deadline.
    void Continue(std::uint32_t thread, std::uint64_t sync, Clock::time_point deadline, Clock::time_point now, std::uint64_t sleep_ns) {
        std::scoped_lock lock{mutex_};
        if (series_.size() >= params_.prune_at) {
            std::erase_if(series_, [&](const auto& e) { return now - e.second.last >= params_.series_gap; });
        }
        series_[{thread, sync}] = Entry{deadline, now, now + std::chrono::nanoseconds(sleep_ns)};
        retries_.fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t Size() const {
        std::scoped_lock lock{mutex_};
        return series_.size();
    }
    /// Calls that continued a series (cumulative; report).
    [[nodiscard]] std::uint64_t Retries() const { return retries_.load(std::memory_order_relaxed); }
    /// How late the repeated calls came back (report).
    [[nodiscard]] const Lateness& Late() const { return lateness_; }
    [[nodiscard]] const Params& Parameters() const { return params_; }
    void SetParameters(const Params& p) { params_ = p; }
    /// The policy told about every resumed sleep (none by default).
    void SetPolicy(Policy* policy) { policy_ = policy; }

private:
    struct Entry {
        Clock::time_point deadline;
        Clock::time_point last; ///< the latest call of the series
        Clock::time_point wake; ///< when its kernel sleep ends
    };
    Params params_{};
    mutable std::mutex mutex_;
    std::map<std::pair<std::uint32_t, std::uint64_t>, Entry> series_;
    std::atomic<std::uint64_t> retries_{0};
    Lateness lateness_;
    Policy* policy_ = nullptr;
};

/// One nvnSyncWait call of guest thread `thread` (non-zero) with a non-zero `timeout_ns`. `wait(ns)` waits on the host for at most
/// `ns` (kInfinite = forever) and returns the NVN result; `retry(ns)` asks the host to sleep the guest thread `ns` and repeat the
/// call (false = unsupported, or the policy holds the thread); `now()` is the clock. The timeout of the series' first call is kept
/// across the repeated calls. A repeated call reports a met condition as CONDITION_SATISFIED (the guest did wait), like the real
/// driver after a blocking wait. Returns the result for the guest, or TIMEOUT_EXPIRED when a retry was requested (the host discards
/// it).
template <typename Wait, typename Retry, typename Now>
R Call(Table& table, std::uint32_t thread, std::uint64_t sync, std::uint64_t timeout_ns, Wait&& wait, Retry&& retry, Now&& now) {
    const Params& p = table.Parameters();
    const Clock::time_point t0 = now();
    const Table::Start s = table.Begin(thread, sync, timeout_ns, t0);
    const auto done = [&](R r) {
        table.End(thread, sync);
        return s.repeated && r == R::ALREADY_SIGNALED ? R::CONDITION_SATISFIED : r;
    };
    const std::uint64_t left = Remaining(s.deadline, t0);
    const R r = wait(std::min(left, p.host_slice_ns));
    if (r != R::TIMEOUT_EXPIRED || left <= p.host_slice_ns) {
        return done(r);
    }
    const Clock::time_point t1 = now();
    const std::uint64_t rest = Remaining(s.deadline, t1);
    if (rest == 0) {
        return done(R::TIMEOUT_EXPIRED);
    }
    const std::uint64_t sleep = std::min(rest, p.guest_sleep_ns);
    if (!retry(sleep)) {
        return done(wait(rest));
    }
    table.Continue(thread, sync, s.deadline, t1, sleep);
    return R::TIMEOUT_EXPIRED;
}

} // namespace NvnVk::GuestWait
