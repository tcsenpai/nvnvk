// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "texture/thread_pool.h"

#include <algorithm>
#include <cstdlib>

namespace NvnVk::Tex {

TaskPool::TaskPool(u32 threads) {
    if (threads == 0) {
        if (const char* e = ::NvnVk::GetEnv("NVNVK_TEX_THREADS")) {
            threads = static_cast<u32>(std::max(1, std::atoi(e)));
        } else {
            threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        }
    }
    for (u32 i = 1; i < threads; ++i) {
        workers_.emplace_back([this] { WorkerLoop(); });
    }
}

TaskPool::~TaskPool() {
    {
        std::scoped_lock lock{mutex_};
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& t : workers_) {
        t.join();
    }
}

TaskPool& TaskPool::Global() {
    static TaskPool pool;
    return pool;
}

void TaskPool::Drain() {
    for (;;) {
        const std::size_t i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_) {
            return;
        }
        (*fn_)(i);
    }
}

void TaskPool::WorkerLoop() {
    u64 seen = 0;
    for (;;) {
        {
            std::unique_lock lock{mutex_};
            cv_work_.wait(lock, [&] { return stop_ || (generation_ != seen && helpers_wanted_ > 0); });
            if (stop_) {
                return;
            }
            seen = generation_;
            --helpers_wanted_;
            ++active_;
        }
        Drain();
        {
            std::scoped_lock lock{mutex_};
            --active_;
        }
        cv_done_.notify_all();
    }
}

void TaskPool::Run(std::size_t n, const std::function<void(std::size_t)>& fn, u32 max_threads) {
    if (n == 0) {
        return;
    }
    const u32 want = std::min<u32>({max_threads ? max_threads : Threads(), Threads(), static_cast<u32>(std::min<std::size_t>(n, 1u << 20))});
    if (want <= 1 || workers_.empty()) {
        for (std::size_t i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }
    std::scoped_lock run_lock{run_mutex_};
    {
        std::scoped_lock lock{mutex_};
        fn_ = &fn;
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        helpers_wanted_ = want - 1;
        ++generation_;
    }
    cv_work_.notify_all();
    Drain();
    std::unique_lock lock{mutex_};
    // Helpers that have not woken up yet must not start after we return.
    helpers_wanted_ = 0;
    cv_done_.wait(lock, [&] { return active_ == 0; });
    fn_ = nullptr;
}

} // namespace NvnVk::Tex
