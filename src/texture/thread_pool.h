// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Small persistent worker pool for the CPU texture conversions. Run() executes fn(0..n-1) on the workers plus the
// calling thread and returns when all are done. Thread safe (concurrent Run() calls are serialized).

#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

class TaskPool {
public:
    /// `threads` = total threads including the caller (0 = NVNVK_TEX_THREADS or min(hardware, 8)).
    explicit TaskPool(u32 threads = 0);
    ~TaskPool();
    TaskPool(const TaskPool&) = delete;
    TaskPool& operator=(const TaskPool&) = delete;

    static TaskPool& Global();
    [[nodiscard]] u32 Threads() const { return static_cast<u32>(workers_.size()) + 1; }

    /// Runs fn(i) for i in [0, n). At most `max_threads` threads (0 = all) take part.
    void Run(std::size_t n, const std::function<void(std::size_t)>& fn, u32 max_threads = 0);

private:
    void WorkerLoop();
    void Drain();

    std::vector<std::thread> workers_;
    std::mutex run_mutex_;  // serializes Run()
    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(std::size_t)>* fn_{};
    std::size_t n_{};
    std::atomic<std::size_t> next_{0};
    std::size_t active_{};     ///< workers currently inside Drain for this generation
    u64 generation_{};
    u32 helpers_wanted_{};
    bool stop_{};
};

} // namespace NvnVk::Tex
