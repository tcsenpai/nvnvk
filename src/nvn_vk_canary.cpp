// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_canary.h"

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "nvn_vk_guest_memory.h"
#include "nvn_vk_log.h"

namespace NvnVk::Canary {

namespace {

struct Armed {
    GuestType type;
    u32 from;
};

struct State {
    std::mutex mutex;
    std::unordered_map<u64, Armed> armed;
    std::set<std::string> reported;
    std::atomic<u64> detections{0};
    std::atomic<u64> checks{0};
};

State& St() {
    static State s;
    return s;
}

constexpr u8 Pattern(u64 addr, std::size_t i) {
    return static_cast<u8>(0xA5u ^ (static_cast<u32>(i) * 0x1Du) ^ static_cast<u32>(addr >> 4));
}

} // namespace

namespace {
std::atomic<int> g_override{-1}; // -1: environment decides
}

bool Enabled() {
    static const bool from_env = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_CANARY");
        return v && *v && *v != '0';
    }();
    const int o = g_override.load(std::memory_order_relaxed);
    return o < 0 ? from_env : o != 0;
}

void SetEnabledForTesting(bool enabled) {
    g_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

void Arm(u64 addr, GuestType type, u32 from) {
    if (!Enabled() || addr == 0) {
        return;
    }
    const u32 extent = InfoOf(type).extent;
    u8* p = Mem().HostPtr(addr, extent);
    if (!p) {
        return;
    }
    for (u32 i = from; i < extent; ++i) {
        p[i] = Pattern(addr, i);
    }
    State& s = St();
    std::scoped_lock lock{s.mutex};
    s.armed[addr] = Armed{type, from};
}

void Check(u64 addr, GuestType type, const char* fn) {
    if (!Enabled() || addr == 0) {
        return;
    }
    State& s = St();
    u32 from = 0;
    {
        std::scoped_lock lock{s.mutex};
        const auto it = s.armed.find(addr);
        if (it == s.armed.end() || it->second.type != type) {
            return;
        }
        from = it->second.from;
    }
    s.checks.fetch_add(1, std::memory_order_relaxed);
    const u32 extent = InfoOf(type).extent;
    u8* p = Mem().HostPtr(addr, extent);
    if (!p) {
        return;
    }
    u32 first = extent;
    u32 last = 0;
    u32 changed = 0;
    for (u32 i = from; i < extent; ++i) {
        if (p[i] != Pattern(addr, i)) {
            first = std::min(first, i);
            last = i;
            ++changed;
        }
    }
    if (!changed) {
        return;
    }
    s.detections.fetch_add(1, std::memory_order_relaxed);
    const std::string key = std::string(InfoOf(type).name) + "/" + fn;
    bool first_time;
    {
        std::scoped_lock lock{s.mutex};
        first_time = s.reported.insert(key).second;
    }
    if (first_time) {
        NVNVK_LOG_ERROR("CANARY: guest code modified the body of %s at 0x%llx (+0x%x..+0x%x, %u bytes) before %s: "
                        "the game writes into / copies an NVN struct (side table out of sync) or corrupts memory "
                        "(reported once per type+function)",
                        InfoOf(type).name, static_cast<unsigned long long>(addr), first, last, changed, fn);
    }
    for (u32 i = from; i < extent; ++i) {
        p[i] = Pattern(addr, i);
    }
}

void Disarm(u64 addr, GuestType type, const char* fn) {
    if (!Enabled()) {
        return;
    }
    Check(addr, type, fn);
    State& s = St();
    std::scoped_lock lock{s.mutex};
    s.armed.erase(addr);
}

u64 Detections() {
    return St().detections.load(std::memory_order_relaxed);
}

void LogSummary() {
    if (!Enabled()) {
        return;
    }
    State& s = St();
    NVNVK_LOG_INFO("CANARY: %llu body checks, %llu detections (%zu distinct type/function pairs), %zu structs armed",
                   static_cast<unsigned long long>(s.checks.load()),
                   static_cast<unsigned long long>(s.detections.load()), s.reported.size(), s.armed.size());
}

} // namespace NvnVk::Canary
