// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Unit test of the pure guest-kernel-sleep logic (nvn_vk_guest_wait.h): deadlines of NVN timeouts (0 = poll is handled by the
// caller, ~0 = forever), the nvnSyncWait retry series keyed by guest thread + sync, the timeout kept across the repeated calls, result
// mapping, the fallback when the host cannot retry, leftovers of a series whose thread ended, the lateness of the resumes, and the
// Policy that keeps a thread's waits on the host while it resumes late. Clock, host wait and host retry are simulated.
#include <chrono>
#include <cstdint>
#include <vector>

#include "nvn_vk_guest_wait.h"
#include "test_framework.h"

using namespace NvnVk::GuestWait;
using namespace std::chrono_literals;

namespace {

/// A simulated guest: a fence that the GPU reaches at `done`, a fake clock, a host that supports (or not) the retry, and the
/// guest's side of the protocol (sleep, then call again).
struct Sim {
    Table table;
    Clock::time_point now = Clock::time_point{} + 1000s;
    Clock::time_point done = Clock::time_point::max(); ///< when the GPU reaches the fence
    Clock::duration wait_overrun{};                    ///< a host wait that returns late (host thread descheduled)
    bool retry_supported = true;
    Policy* policy = nullptr;          ///< asked before every retry, like Sync::WaitGuest does
    Clock::duration resume_late{};     ///< the guest thread gets its core back this long after each sleep
    std::vector<std::uint64_t> waits;  ///< arguments of the host waits
    std::vector<std::uint64_t> sleeps; ///< arguments of the retry requests
    int calls = 0;                     ///< guest calls (first + repeated)

    R Wait(std::uint64_t ns) {
        waits.push_back(ns);
        if (now >= done) {
            return R::ALREADY_SIGNALED;
        }
        const Clock::time_point end = ns == kInfinite ? Clock::time_point::max() : now + std::chrono::nanoseconds(ns);
        if (done <= end) {
            now = done;
            return R::CONDITION_SATISFIED;
        }
        if (end == Clock::time_point::max()) {
            return R::FAILED; // a forever wait on a fence that never comes: the test would hang
        }
        now = end + wait_overrun;
        return R::TIMEOUT_EXPIRED;
    }

    /// One guest call; *retry = the host was asked to sleep and repeat it.
    R CallOnce(std::uint32_t thread, std::uint64_t sync, std::uint64_t timeout_ns, bool* retry) {
        ++calls;
        bool asked = false;
        const R r = Call(
            table, thread, sync, timeout_ns, [&](std::uint64_t ns) { return Wait(ns); },
            [&](std::uint64_t ns) {
                if (!retry_supported || (policy && !policy->UseGuest(thread, now))) {
                    return false;
                }
                sleeps.push_back(ns);
                asked = true;
                return true;
            },
            [&] { return now; });
        *retry = asked;
        return r;
    }

    /// nvnSyncWait as the guest experiences it: repeated calls with the kernel sleeps in between until a result comes back.
    R GuestWait(std::uint32_t thread, std::uint64_t sync, std::uint64_t timeout_ns) {
        for (;;) {
            bool retry = false;
            const R r = CallOnce(thread, sync, timeout_ns, &retry);
            if (!retry) {
                return r;
            }
            CHECK(r == R::TIMEOUT_EXPIRED); // discarded by the host
            now += std::chrono::nanoseconds(sleeps.back()) + resume_late;
        }
    }
};

constexpr std::uint64_t kMs = 1'000'000;

} // namespace

TEST(GuestWaitDeadlines) {
    const Clock::time_point t{Clock::time_point{} + 5s};
    CHECK(DeadlineAfter(t, kInfinite) == Clock::time_point::max());
    // "nearly forever" timeouts do not fit the clock and must not wrap into the past
    CHECK(DeadlineAfter(t, kInfinite - 1) == Clock::time_point::max());
    CHECK(DeadlineAfter(t, std::uint64_t{1} << 63) == Clock::time_point::max());
    CHECK(DeadlineAfter(t, (std::uint64_t{1} << 63) - 1) == Clock::time_point::max());
    CHECK(DeadlineAfter(t, 3 * kMs) == t + 3ms);
    CHECK(DeadlineAfter(t, 0) == t);
    CHECK(Remaining(Clock::time_point::max(), t) == kInfinite);
    CHECK(Remaining(t + 2ms, t) == 2 * kMs);
    CHECK(Remaining(t, t + 1ms) == 0u);
}

TEST(GuestWaitEndsInsideTheHostSlice) {
    Sim s;
    s.done = s.now + 100us;
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.calls == 1);
    CHECK(s.sleeps.empty());
    CHECK(s.waits.size() == 1u);
    CHECK(s.waits[0] == s.table.Parameters().host_slice_ns);
    CHECK(s.table.Size() == 0u);

    Sim a; // already reached
    a.done = a.now;
    CHECK(a.GuestWait(7, 0x1000, 50 * kMs) == R::ALREADY_SIGNALED);
    CHECK(a.sleeps.empty());
}

TEST(GuestWaitLongWaitBecomesASeriesOfKernelSleeps) {
    Sim s;
    const Clock::time_point start = s.now;
    s.done = s.now + 5ms;
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.calls > 2);
    CHECK(s.sleeps.size() == static_cast<std::size_t>(s.calls - 1));
    for (const std::uint64_t ns : s.sleeps) {
        CHECK(ns == s.table.Parameters().guest_sleep_ns);
    }
    // every host wait is bounded by the slice: the guest core is never held longer
    for (const std::uint64_t ns : s.waits) {
        CHECK(ns <= s.table.Parameters().host_slice_ns);
    }
    // the guest saw the condition at most one sleep after the GPU reached it
    CHECK(s.now >= s.done);
    CHECK(s.now - s.done <= std::chrono::nanoseconds(s.table.Parameters().guest_sleep_ns));
    CHECK(s.now - start < 7ms);
    CHECK(s.table.Size() == 0u);
    CHECK(s.table.Retries() == s.sleeps.size());
}

TEST(GuestWaitRepeatedCallReportsConditionSatisfied) {
    // the GPU passes the fence while the guest sleeps: the repeated call finds it signalled, but the guest did wait
    Sim s;
    s.done = s.now + 400us; // after the first 300 us slice, inside the 500 us sleep
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.calls == 2);
    // a fresh call on the same sync afterwards is a new series again
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::ALREADY_SIGNALED);
}

TEST(GuestWaitKeepsTheTimeoutAcrossTheSeries) {
    Sim s;
    const Clock::time_point start = s.now;
    // timeout 3.2 ms on a fence that never comes: the repeated calls (which pass the same 3.2 ms again) must not restart it
    CHECK(s.GuestWait(9, 0x2000, 3'200'000) == R::TIMEOUT_EXPIRED);
    CHECK(s.now - start >= 3200us);
    CHECK(s.now - start <= 3200us + std::chrono::nanoseconds(s.table.Parameters().host_slice_ns));
    // the last sleep is clipped to what is left of the timeout
    CHECK(!s.sleeps.empty());
    CHECK(s.sleeps.back() <= s.table.Parameters().guest_sleep_ns);
    CHECK(s.table.Size() == 0u);

    Sim t; // a timeout inside one slice: one host wait, no sleep
    CHECK(t.GuestWait(9, 0x2000, 200'000) == R::TIMEOUT_EXPIRED);
    CHECK(t.waits.size() == 1u);
    CHECK(t.waits[0] == 200'000u);
    CHECK(t.sleeps.empty());

    Sim u; // the deadline passes while the host wait overruns its slice: timeout, no sleep beyond the deadline
    u.wait_overrun = 2ms;
    CHECK(u.GuestWait(9, 0x2000, kMs) == R::TIMEOUT_EXPIRED);
    CHECK(u.sleeps.empty());
    CHECK(u.table.Size() == 0u);
}

TEST(GuestWaitWithoutHostRetryWaitsOnTheHost) {
    Sim s;
    s.retry_supported = false;
    s.done = s.now + 5ms;
    CHECK(s.GuestWait(7, 0x1000, 50 * kMs) == R::CONDITION_SATISFIED);
    CHECK(s.calls == 1);
    CHECK(s.waits.size() == 2u);
    CHECK(s.waits[1] > 49 * kMs); // the rest of the timeout
    CHECK(s.table.Size() == 0u);

    Sim f; // forever
    f.retry_supported = false;
    f.done = f.now + 5ms;
    CHECK(f.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(f.waits.size() == 2u);
    CHECK(f.waits[1] == kInfinite);
}

TEST(GuestWaitSeriesAreKeyedByThreadAndSync) {
    Sim s;
    bool retry = false;
    // thread 1 starts a 2 ms wait on sync A, thread 2 a forever wait on the same sync, thread 1 another on sync B
    CHECK(s.CallOnce(1, 0xA, 2 * kMs, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(retry);
    CHECK(s.CallOnce(2, 0xA, kInfinite, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(retry);
    CHECK(s.CallOnce(1, 0xB, kInfinite, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(retry);
    CHECK(s.table.Size() == 3u);
    // thread 1's series on A times out at its own deadline; the others stay open
    s.now += 2ms;
    CHECK(s.CallOnce(1, 0xA, 2 * kMs, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(!retry);
    CHECK(s.table.Size() == 2u);
    s.done = s.now;
    CHECK(s.CallOnce(2, 0xA, kInfinite, &retry) == R::CONDITION_SATISFIED);
    CHECK(s.CallOnce(1, 0xB, kInfinite, &retry) == R::CONDITION_SATISFIED);
    CHECK(s.table.Size() == 0u);
}

TEST(GuestWaitLeftoverSeriesExpire) {
    Sim s;
    bool retry = false;
    // the thread ends inside a series (it never calls again): its entry is a leftover
    CHECK(s.CallOnce(5, 0xC, 4 * kMs, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(retry);
    CHECK(s.table.Size() == 1u);
    // much later, a call with the same key (thread id and sync reused) is a new series: fresh timeout, no result mapping
    s.now += s.table.Parameters().series_gap + 1ms;
    s.done = s.now;
    CHECK(s.CallOnce(5, 0xC, 4 * kMs, &retry) == R::ALREADY_SIGNALED);
    CHECK(!retry);
    CHECK(s.table.Size() == 0u);

    // leftovers are pruned once the table is full
    Params p;
    p.prune_at = 4;
    s.table.SetParameters(p);
    s.done = Clock::time_point::max();
    for (std::uint32_t t = 10; t < 14; ++t) {
        CHECK(s.CallOnce(t, 0xD, kInfinite, &retry) == R::TIMEOUT_EXPIRED);
    }
    CHECK(s.table.Size() == 4u);
    s.now += p.series_gap;
    CHECK(s.CallOnce(20, 0xD, kInfinite, &retry) == R::TIMEOUT_EXPIRED);
    CHECK(s.table.Size() == 1u);
}

TEST(GuestWaitResumeLatenessIsMeasured) {
    Sim s;
    s.resume_late = 1500us; // the core was busy with another thread when the sleep ended
    s.done = s.now + 3ms;
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    const Lateness::Snapshot l = s.table.Late().Get();
    CHECK(l.count == s.sleeps.size()); // every repeated call reports its resume
    CHECK(l.count >= 1u);
    CHECK(l.over1 == l.count);
    CHECK(l.over4 == 0u);
    CHECK(l.sum_ns == l.count * 1'500'000u);
    CHECK(l.max_ns == 1'500'000u);
}

TEST(GuestWaitPolicyHoldsAThreadThatResumesLate) {
    Policy policy;
    Sim s;
    s.table.SetPolicy(&policy);
    s.policy = &policy;
    s.resume_late = 2ms;
    s.done = s.now + 30ms;
    // the 4th late resume (trip_count) starts the hold: no 5th sleep, the call waits the rest on the host
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(policy.Holds() == 1u);
    CHECK(s.sleeps.size() == policy.Parameters().trip_count);
    CHECK(s.now == s.done); // the host wait saw the fence at once
    CHECK(!policy.UseGuest(7, s.now));
    CHECK(policy.UseGuest(8, s.now)); // per thread
    // during the hold every wait of the thread stays on the host
    s.done = s.now + 5ms;
    const std::size_t sleeps = s.sleeps.size();
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.sleeps.size() == sleeps);
    // after the hold the thread sleeps again
    s.now += policy.Parameters().hold;
    CHECK(policy.UseGuest(7, s.now));
    s.resume_late = 0us;
    s.done = s.now + 5ms;
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.sleeps.size() > sleeps);
    CHECK(policy.Holds() == 1u);
}

TEST(GuestWaitPolicyKeepsAThreadThatResumesPromptly) {
    Policy policy;
    Sim s;
    s.table.SetPolicy(&policy);
    s.policy = &policy;
    s.resume_late = 100us;
    s.done = s.now + 200ms;
    CHECK(s.GuestWait(7, 0x1000, kInfinite) == R::CONDITION_SATISFIED);
    CHECK(s.sleeps.size() > 200u);
    CHECK(policy.Holds() == 0u);
    CHECK(policy.UseGuest(7, s.now));
}

TEST(GuestWaitPolicyWindow) {
    Policy policy;
    Policy::Params p;
    p.window = 8;
    policy.SetParameters(p);
    Clock::time_point now = Clock::time_point{} + 1000s;
    const auto note = [&](bool late) { policy.NoteResume(3, late ? 2ms : 0ms, now += 1ms); };
    // 3 late in a window of 8 do not trip; the count starts again with the next window
    for (int i = 0; i < 3; ++i) note(true);
    for (int i = 0; i < 5; ++i) note(false);
    for (int i = 0; i < 3; ++i) note(true);
    CHECK(policy.Holds() == 0u);
    CHECK(policy.UseGuest(3, now));
    note(true); // 4 late inside one window
    CHECK(policy.Holds() == 1u);
    CHECK(!policy.UseGuest(3, now));
    // resumes during the hold (series that started before it) are not counted
    for (int i = 0; i < 8; ++i) note(true);
    CHECK(policy.Holds() == 1u);
    // exactly `late` is not late
    now += p.hold;
    for (int i = 0; i < 8; ++i) policy.NoteResume(3, p.late, now += 1ms);
    CHECK(policy.Holds() == 1u);

    Policy off; // NVNVK_GUEST_SLEEP=always: never holds
    Policy::Params q;
    q.enabled = false;
    off.SetParameters(q);
    for (int i = 0; i < 100; ++i) off.NoteResume(3, 50ms, now += 1ms);
    CHECK(off.Holds() == 0u);
    CHECK(off.UseGuest(3, now));
}
