// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Sharded reader-writer lock for the guest-address -> host-object tables (ObjectTable, StructTable). Their lookups run on every
// nvn* call of every guest thread and almost never write; with one std::shared_mutex the three RenderWorkers bounce its cache line
// on every call. Readers take the shard owned by their thread (a padded std::shared_mutex of their own, no line sharing), a writer
// takes every shard in order. Same semantics as std::shared_mutex for lock_shared()/lock(); NVNVK_REC_FAST=0 puts every thread on
// shard 0 (the old behaviour).

#pragma once

#include "nvn_vk_env.h"
#include <atomic>
#include <cstdlib>
#include <shared_mutex>

namespace NvnVk {

/// NVNVK_REC_FAST (default on; 0 restores the pre-optimisation recording path everywhere it is consulted).
inline bool RecFastPath() {
    static const bool on = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_REC_FAST");
        return !(e && e[0] == '0');
    }();
    return on;
}

class ShardedSharedMutex {
public:
    static constexpr unsigned kShards = 16;

    void lock_shared() { shards_[Shard()].m.lock_shared(); }
    void unlock_shared() { shards_[Shard()].m.unlock_shared(); }
    void lock() {
        for (unsigned i = 0; i < kShards; ++i) {
            shards_[i].m.lock();
        }
    }
    void unlock() {
        for (unsigned i = kShards; i-- > 0;) {
            shards_[i].m.unlock();
        }
    }

private:
    struct alignas(64) Padded {
        std::shared_mutex m;
    };
    static unsigned Shard() {
        static std::atomic<unsigned> next{0};
        thread_local const unsigned shard =
            RecFastPath() ? next.fetch_add(1, std::memory_order_relaxed) % kShards : 0u;
        return shard;
    }
    Padded shards_[kShards];
};

} // namespace NvnVk
