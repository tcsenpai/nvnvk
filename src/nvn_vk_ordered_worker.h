// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// FIFO worker thread of the asynchronous queue submission (NVNVK_ASYNC_SUBMIT, docs/performance.md): nvnQueueSubmitCommands
// hands the command lists to this thread, which replays them into Vulkan in submission order while the guest thread continues
// running game code. Everything that must observe the submission (present, queue finish, fences, idle waits) drains or goes
// through the same FIFO.

#pragma once

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include <pthread.h>

#include "nvnvk/diag/crit_trace.h"
#include "nvn_vk_firstuse.h"
#include "nvn_vk_types.h"
#include "nvn_vk_watchdog.h"

namespace NvnVk {

class OrderedWorker {
public:
    OrderedWorker() = default;
    ~OrderedWorker() { Stop(); }
    OrderedWorker(const OrderedWorker&) = delete;
    OrderedWorker& operator=(const OrderedWorker&) = delete;

    /// Queues `fn`. Blocks while `max_backlog` jobs are already waiting (the guest never runs unboundedly ahead of the replay).
    /// After Stop() the job runs inline. Returns the time the caller spent blocked on a full backlog (ns).
    u64 Enqueue(std::function<void()> fn, std::size_t max_backlog, const char* tag = "job") {
        std::unique_lock lock{m_};
        if (!started_ && !stop_) {
            started_ = true;
            thread_ = std::thread([this] { Loop(); });
        }
        u64 blocked_ns = 0;
        if (!stop_ && q_.size() >= max_backlog) {
            const auto t0 = std::chrono::steady_clock::now();
            const u64 fu_t0 = FirstUse::Enabled() ? FirstUse::MonoNs() : 0;
            Watchdog::BlockScope scope{"submit queue full: waiting for the replay thread", enqueued_};
            while (!stop_ && q_.size() >= max_backlog && !Watchdog::WaitsAborted()) {
                cv_space_.wait_for(lock, std::chrono::milliseconds(100));
            }
            blocked_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            if (fu_t0) FirstUse::GuestWait("enqueue_backlog", this, fu_t0, FirstUse::MonoNs());
        }
        if (stop_) {
            lock.unlock();
            fn();
            return blocked_ns;
        }
        q_.push_back(Job{std::move(fn), tag, NvnVk::Crit::Enabled() ? NvnVk::Crit::NowNs() : (FirstUse::Enabled() ? FirstUse::MonoNs() : 0), q_.size(), enqueued_ + 1});
        ++enqueued_;
        cv_work_.notify_one();
        return blocked_ns;
    }

    /// Returns once every job queued before the call finished (a no-op on the worker thread itself). Returns the time waited (ns).
    u64 Drain() {
        if (t_self == this) {
            return 0;
        }
        std::unique_lock lock{m_};
        const u64 target = enqueued_;
        if (completed_ >= target) {
            return 0;
        }
        const auto t0 = std::chrono::steady_clock::now();
        Watchdog::BlockScope scope{"submit queue drain: waiting for the replay thread", target};
        while (completed_ < target && !Watchdog::WaitsAborted()) {
            cv_done_.wait_for(lock, std::chrono::milliseconds(100));
        }
        return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
    }

    /// Finishes the queued jobs and joins the thread; later Enqueue calls run inline.
    void Stop() {
        std::thread t;
        {
            std::unique_lock lock{m_};
            stop_ = true;
            cv_work_.notify_all();
            cv_space_.notify_all();
            t = std::move(thread_);
        }
        if (t.joinable() && t.get_id() != std::this_thread::get_id()) {
            t.join();
        } else if (t.joinable()) {
            t.detach();
        }
    }

    [[nodiscard]] bool OnWorkerThread() const { return t_self == this; }

private:
    void Loop() {
        t_self = this;
        pthread_setname_np(pthread_self(), "NvnSubmit");
        for (;;) {
            Job job;
            {
                std::unique_lock lock{m_};
                cv_work_.wait(lock, [&] { return stop_ || !q_.empty(); });
                if (stop_ && Watchdog::WaitsAborted()) {
                    q_.clear(); // emulator shutdown: the queued frames are never shown, do not replay them into a dying device
                    cv_done_.notify_all();
                    return;
                }
                if (q_.empty()) {
                    return;
                }
                job = std::move(q_.front());
                q_.pop_front();
                cv_space_.notify_all();
            }
            if (NvnVk::Crit::Enabled()) [[unlikely]] {
                // a = time the job waited in the queue, b = queue depth behind it when it was queued
                const u16 id = NvnVk::Crit::Name(job.tag);
                NvnVk::Crit::Emit(NvnVk::Crit::Kind::JobBegin, id, job.enq_ns ? NvnVk::Crit::NowNs() - job.enq_ns : 0, job.depth);
                job.fn();
                NvnVk::Crit::Emit(NvnVk::Crit::Kind::JobEnd, id);
            } else if (FirstUse::Enabled()) [[unlikely]] {
                FirstUse::JobBegin(job.tag, job.seq, job.enq_ns, job.depth);
                job.fn();
                FirstUse::JobEnd();
            } else {
                job.fn();
            }
            {
                std::scoped_lock lock{m_};
                ++completed_;
            }
            cv_done_.notify_all();
        }
    }

    static inline thread_local const OrderedWorker* t_self = nullptr;
    std::mutex m_;
    std::condition_variable cv_work_, cv_space_, cv_done_;
    struct Job {
        std::function<void()> fn;
        const char* tag{"job"};
        u64 enq_ns{0};
        std::size_t depth{0};
        u64 seq{0};
    };
    std::deque<Job> q_;
    std::thread thread_;
    u64 enqueued_{0}, completed_{0};
    bool started_{false}, stop_{false};
};

} // namespace NvnVk
