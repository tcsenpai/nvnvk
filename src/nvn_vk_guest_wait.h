// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure logic of nvnSyncWait from a guest thread (no Vulkan): a wait that does not end within a short host-side slice continues as a
// series of guest calls with kernel sleeps of the guest thread in between (Host::DeferGuestRetry), so that the waiting thread does
// not hold its emulated core. The host wait, the retry request and the clock are injected: Sync::WaitGuest (nvn_vk_sync.cpp) passes
// the real ones, the unit test (tests/units/test_guest_wait.cpp, ctest -L cpu) fakes them.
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

/// NVNVK_GUEST_SLEEP (default on; "0" = off): blocking waits of guest calls (nvnSyncWait, the acquire frame pacing) sleep the guest
/// thread in the host's emulated kernel when the host supports it, instead of waiting on the calling host thread. Defined in
/// nvn_vk_sync.cpp.
bool SleepEnabled();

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

    /// Looks up the series of a call that starts at `now` with `timeout_ns`.
    Start Begin(std::uint32_t thread, std::uint64_t sync, std::uint64_t timeout_ns, Clock::time_point now) {
        std::scoped_lock lock{mutex_};
        if (const auto it = series_.find({thread, sync}); it != series_.end() && now - it->second.last < params_.series_gap) {
            return {true, it->second.deadline};
        }
        return {false, DeadlineAfter(now, timeout_ns)};
    }
    /// The call ends the series (its result goes back to the guest).
    void End(std::uint32_t thread, std::uint64_t sync) {
        std::scoped_lock lock{mutex_};
        series_.erase({thread, sync});
    }
    /// The call asked the guest to sleep and call again: the series stays open with its deadline.
    void Continue(std::uint32_t thread, std::uint64_t sync, Clock::time_point deadline, Clock::time_point now) {
        std::scoped_lock lock{mutex_};
        if (series_.size() >= params_.prune_at) {
            std::erase_if(series_, [&](const auto& e) { return now - e.second.last >= params_.series_gap; });
        }
        series_[{thread, sync}] = Entry{deadline, now};
        retries_.fetch_add(1, std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t Size() const {
        std::scoped_lock lock{mutex_};
        return series_.size();
    }
    /// Calls that continued a series (cumulative; report).
    [[nodiscard]] std::uint64_t Retries() const { return retries_.load(std::memory_order_relaxed); }
    [[nodiscard]] const Params& Parameters() const { return params_; }
    void SetParameters(const Params& p) { params_ = p; }

private:
    struct Entry {
        Clock::time_point deadline;
        Clock::time_point last; ///< the latest call of the series
    };
    Params params_{};
    mutable std::mutex mutex_;
    std::map<std::pair<std::uint32_t, std::uint64_t>, Entry> series_;
    std::atomic<std::uint64_t> retries_{0};
};

/// One nvnSyncWait call of guest thread `thread` (non-zero) with a non-zero `timeout_ns`. `wait(ns)` waits on the host for at most
/// `ns` (kInfinite = forever) and returns the NVN result; `retry(ns)` asks the host to sleep the guest thread `ns` and repeat the
/// call (false = unsupported); `now()` is the clock. The timeout of the series' first call is kept across the repeated calls. A
/// repeated call reports a met condition as CONDITION_SATISFIED (the guest did wait), like the real driver after a blocking wait.
/// Returns the result for the guest, or TIMEOUT_EXPIRED when a retry was requested (the host discards it).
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
    if (!retry(std::min(rest, p.guest_sleep_ns))) {
        return done(wait(rest));
    }
    table.Continue(thread, sync, s.deadline, t1);
    return R::TIMEOUT_EXPIRED;
}

} // namespace NvnVk::GuestWait
