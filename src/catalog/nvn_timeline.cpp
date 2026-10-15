// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "nvn_vk_log.h"
#include "nvnvk/timeline.h"

namespace NvnVk::Timeline {
namespace {

struct Rec {
    u32 start_us;
    u32 duration_ns;
    u32 arg0;
    u32 arg1;
    u32 result;
    u16 name;
    u8 core;
    u8 thread; // guest thread id (low 8 bits), 0 when unknown
};
static_assert(sizeof(Rec) == 24);

constexpr std::size_t kMaxRecords = std::size_t{16} << 20; // 384 MiB of untouched virtual memory until used

struct State {
    double seconds{0};
    std::string file;
    struct FreeDeleter {
        void operator()(Rec* p) const { std::free(p); }
    };
    std::unique_ptr<Rec[], FreeDeleter> recs;
    std::atomic<std::size_t> next{0};
    std::atomic<u64> base_ns{0};
    std::mutex names_mutex;
    std::vector<std::string> names;
    std::once_flag writer_started;
};

const std::chrono::steady_clock::time_point g_epoch = std::chrono::steady_clock::now();

State& S() {
    static State& s = *[] {
        auto* st = new State{}; // leaked: the writer thread may outlive static destruction
        if (const char* v = ::NvnVk::GetEnv("NVNVK_TIMELINE"); v && *v) {
            st->seconds = std::strtod(v, nullptr);
            const char* f = ::NvnVk::GetEnv("NVNVK_TIMELINE_FILE");
            st->file = f && *f ? std::string{f} : StatePath("nvn_timeline.bin");
            // calloc: pages are only touched by the calls actually recorded
            st->recs.reset(static_cast<Rec*>(std::calloc(kMaxRecords, sizeof(Rec))));
        }
        return st;
    }();
    return s;
}

void WriteFile(State& s) {
    const std::size_t n = std::min(s.next.load(std::memory_order_acquire), kMaxRecords);
    std::FILE* f = std::fopen(s.file.c_str(), "wb");
    if (!f) {
        NVNVK_LOG_ERROR("NVN timeline: cannot open %s", s.file.c_str());
        return;
    }
    std::fwrite("NVNTIML3", 1, 8, f);
    const u64 base = s.base_ns.load(std::memory_order_relaxed) - 1; // NowNs() of the first recorded call
    std::fwrite(&base, 8, 1, f);
    std::vector<std::string> names;
    {
        std::scoped_lock lock{s.names_mutex};
        names = s.names;
    }
    const u32 nn = static_cast<u32>(names.size());
    std::fwrite(&nn, 4, 1, f);
    for (const std::string& name : names) {
        const u16 len = static_cast<u16>(name.size());
        std::fwrite(&len, 2, 1, f);
        std::fwrite(name.data(), 1, len, f);
    }
    const u64 n64 = n;
    std::fwrite(&n64, 8, 1, f);
    std::fwrite(s.recs.get(), sizeof(Rec), n, f);
    std::fclose(f);
    NVNVK_LOG_WARN("NVN timeline: %zu calls written to %s", n, s.file.c_str());
}

} // namespace

bool Enabled() {
    return S().seconds > 0;
}

u64 NowNs() {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - g_epoch).count());
}

u16 RegisterName(std::string_view name) {
    State& s = S();
    std::scoped_lock lock{s.names_mutex};
    for (std::size_t i = 0; i < s.names.size(); ++i) {
        if (s.names[i] == name) {
            return static_cast<u16>(i);
        }
    }
    s.names.emplace_back(name);
    return static_cast<u16>(s.names.size() - 1);
}

void Record(u16 name_id, u32 core, u64 start_ns, u64 duration_ns, u32 arg0, u32 arg1, u32 result, u32 thread_id) {
    State& s = S();
    if (!s.recs) {
        return;
    }
    u64 expected = 0;
    if (s.base_ns.compare_exchange_strong(expected, start_ns + 1, std::memory_order_relaxed)) {
        std::call_once(s.writer_started, [&s] {
            std::thread{[&s] {
                std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<long>(s.seconds * 1000.0)));
                WriteFile(s);
            }}.detach();
        });
    }
    const std::size_t i = s.next.fetch_add(1, std::memory_order_relaxed);
    if (i >= kMaxRecords) {
        return;
    }
    const u64 base = s.base_ns.load(std::memory_order_relaxed) - 1;
    Rec& r = s.recs[i];
    r.start_us = static_cast<u32>((start_ns - base) / 1000);
    r.duration_ns = static_cast<u32>(std::min<u64>(duration_ns, 0xFFFFFFFFu));
    r.arg0 = arg0;
    r.arg1 = arg1;
    r.result = result;
    r.name = name_id;
    r.core = static_cast<u8>(core);
    r.thread = static_cast<u8>(thread_id);
}

namespace {
struct DelayRule {
    std::string pattern;
    bool prefix{false};
    bool all{false};
    Delay delay;
};

const std::vector<DelayRule>& Rules() {
    static const std::vector<DelayRule> rules = [] {
        std::vector<DelayRule> out;
        const char* env = ::NvnVk::GetEnv("NVNVK_DELAY");
        if (!env || !*env) {
            return out;
        }
        std::string_view rest{env};
        while (!rest.empty()) {
            const std::size_t comma = rest.find(',');
            std::string_view item = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
            const std::size_t c1 = item.find(':');
            if (c1 == std::string_view::npos) {
                NVNVK_LOG_ERROR("NVNVK_DELAY: '%.*s' is not <pattern>:<us>[:pre]", static_cast<int>(item.size()), item.data());
                continue;
            }
            DelayRule r;
            std::string_view pat = item.substr(0, c1);
            std::string_view tail = item.substr(c1 + 1);
            const std::size_t c2 = tail.find(':');
            const std::string us{tail.substr(0, c2)};
            r.delay.ns = static_cast<u32>(std::strtod(us.c_str(), nullptr) * 1000.0);
            r.delay.pre = c2 != std::string_view::npos && tail.substr(c2 + 1) == "pre";
            if (pat == "*") {
                r.all = true;
            } else if (!pat.empty() && pat.back() == '*') {
                r.prefix = true;
                pat.remove_suffix(1);
            }
            r.pattern = std::string{pat};
            out.push_back(std::move(r));
            const DelayRule& added = out.back();
            NVNVK_LOG_WARN("NVNVK_DELAY: %s%s +%u ns %s", added.pattern.c_str(),
                           added.prefix ? "*" : (added.all ? "(all)" : ""), added.delay.ns,
                           added.delay.pre ? "before the call" : "after the call");
        }
        return out;
    }();
    return rules;
}
} // namespace

Delay DelayFor(std::string_view name) {
    Delay d;
    for (const DelayRule& r : Rules()) {
        if (r.all || (r.prefix ? name.substr(0, r.pattern.size()) == r.pattern : name == r.pattern)) {
            d = r.delay; // the last matching rule wins
        }
    }
    return d;
}

void Burn(u32 ns) {
    if (ns == 0) {
        return;
    }
    if (ns > 50000) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(ns));
        return;
    }
    const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(ns);
    while (std::chrono::steady_clock::now() < end) {
    }
}

} // namespace NvnVk::Timeline
