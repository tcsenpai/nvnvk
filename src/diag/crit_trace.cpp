// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "nvn_vk_env.h"
#include "nvnvk/diag/crit_trace.h"

namespace NvnVk::Crit {

namespace {

bool EnvSet(const char* name) {
    const char* v = ::NvnVk::GetEnv(name);
    return v && *v;
}

constexpr u64 kRingRecords = u64{1} << 20; // 48 MiB of lazily touched memory per emitting host thread
constexpr u32 kMaxCores = 8;

struct Ring {
    Rec* buf{};
    std::atomic<u64> head{0};
    u64 flushed{0};
    u64 lost{0};
    u32 host_tid{};
    std::string comm;
};

struct alignas(64) CoreSlot {
    std::atomic<u32> kind{kIdle};
    std::atomic<u32> tid{0};
    std::atomic<u32> arg{0};
    std::atomic<u64> pend_t{0};
    std::atomic<u32> pend_tid{0};
    std::atomic<u32> pend_state{0};
    void (*halt)(void*){nullptr};
    void* ctx{nullptr};
};

struct State {
    std::mutex mutex; // rings list, names, `out`
    std::vector<Ring*> rings;
    std::unordered_map<std::string, u16> name_ids;
    std::vector<std::string> names; // names[id - 1]
    std::size_t names_written{0};
    std::FILE* file{};       ///< written only under file_mutex, never under `mutex` (NewRing/NameStr run on game threads)
    std::mutex file_mutex;
    std::string out;         ///< encoded chunks waiting for the file (under `mutex`)
    std::function<std::string()> snapshot;
    std::thread flusher;
    std::thread sampler;
    std::condition_variable cv;
    bool stop{false};
    CoreSlot cores[kMaxCores];
    double sample_hz{0};
    u64 written{0};
    u64 max_bytes{u64{3000} << 20}; ///< NVNVK_WAITLOG_MAX_MB: later records are dropped (a runaway trace must not fill the disk)
};

State& S() {
    static State* s = new State; // never destroyed: threads may emit during static destruction
    return *s;
}

struct Agg {
    u64 calls{0}, total{0}, own{0};
};
thread_local Ring* t_ring = nullptr;
thread_local u64 t_waited = 0;           // ns spent in outermost layer waits since HandlerEnter
thread_local u64 t_wait_start[8];
thread_local int t_wait_depth = 0;
thread_local u64 t_last_stat_flush = 0;
thread_local std::unordered_map<u64, Agg>* t_agg = nullptr;
thread_local u32 t_tid = 0;
thread_local u32 t_core = 0xff;

u32 HostTid() {
    return static_cast<u32>(::gettid());
}

Ring* NewRing() {
    auto* r = new Ring;
    void* p = ::mmap(nullptr, kRingRecords * sizeof(Rec), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        delete r;
        return nullptr;
    }
    r->buf = static_cast<Rec*>(p);
    r->host_tid = HostTid();
    State& s = S();
    {
        std::scoped_lock lock{s.mutex};
        s.rings.push_back(r);
    }
    t_ring = r;
    return r;
}

void Push(const Rec& rec) {
    Ring* r = t_ring ? t_ring : NewRing();
    if (!r) {
        return;
    }
    const u64 h = r->head.load(std::memory_order_relaxed);
    r->buf[h & (kRingRecords - 1)] = rec;
    r->head.store(h + 1, std::memory_order_release);
}

/// Encodes a chunk into s.out; the caller holds s.mutex. WriteOut() does the file I/O without it.
void WriteChunk(State& s, u32 type, u32 host_tid, const void* data, std::size_t bytes) {
    if (s.written > s.max_bytes) {
        return;
    }
    s.written += bytes + 16;
    const u32 hdr[4] = {type, static_cast<u32>(bytes), host_tid, 0};
    s.out.append(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    if (bytes) {
        s.out.append(static_cast<const char*>(data), bytes);
    }
}

/// Writes the encoded chunks (flusher thread / exit). Caller holds no lock.
void WriteOut(State& s) {
    std::string chunk;
    {
        std::scoped_lock lock{s.mutex};
        chunk.swap(s.out);
    }
    std::scoped_lock lock{s.file_mutex};
    if (s.file && !chunk.empty()) {
        std::fwrite(chunk.data(), 1, chunk.size(), s.file);
        std::fflush(s.file);
    }
}

std::string ReadComm(u32 tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%u/comm", tid);
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

/// Writes everything not yet written. Caller holds no lock.
void FlushAll(bool with_threads) {
    State& s = S();
    std::unique_lock lock{s.mutex};
    if (!s.file) {
        return;
    }
    if (s.names_written < s.names.size()) {
        std::string text;
        for (std::size_t i = s.names_written; i < s.names.size(); ++i) {
            text += "N " + std::to_string(i + 1) + " " + s.names[i] + "\n";
        }
        s.names_written = s.names.size();
        WriteChunk(s, 2, 0, text.data(), text.size());
    }
    for (Ring* r : s.rings) {
        if (with_threads) {
            std::string comm = ReadComm(r->host_tid);
            if (!comm.empty() && comm != r->comm) {
                r->comm = comm;
                const std::string text = "T " + std::to_string(r->host_tid) + " " + comm + "\n";
                WriteChunk(s, 3, r->host_tid, text.data(), text.size());
            }
        }
        const u64 head = r->head.load(std::memory_order_acquire);
        u64 from = r->flushed;
        if (head - from > kRingRecords) {
            r->lost += head - from - kRingRecords;
            from = head - kRingRecords;
        }
        if (from == head) {
            continue;
        }
        // contiguous pieces of the ring
        u64 i = from;
        while (i < head) {
            const u64 idx = i & (kRingRecords - 1);
            const u64 n = std::min<u64>(head - i, kRingRecords - idx);
            WriteChunk(s, 1, r->host_tid, r->buf + idx, n * sizeof(Rec));
            i += n;
        }
        r->flushed = head;
    }
    lock.unlock();
    WriteOut(s);
}

void FlusherLoop() {
    State& s = S();
    int rounds = 0;
    std::unique_lock lock{s.mutex};
    while (!s.stop) {
        s.cv.wait_for(lock, std::chrono::milliseconds(200));
        if (s.stop) {
            break;
        }
        lock.unlock();
        const bool snap = (++rounds % 10) == 1;
        FlushAll(snap);
        if (snap) {
            std::function<std::string()> fn;
            {
                std::scoped_lock l2{s.mutex};
                fn = s.snapshot;
            }
            if (fn) {
                const std::string text = fn();
                std::scoped_lock l2{s.mutex};
                if (s.file && !text.empty()) {
                    WriteChunk(s, 4, 0, text.data(), text.size());
                }
            }
            WriteOut(s);
        }
        lock.lock();
    }
}

void SamplerLoop() {
    State& s = S();
    ::pthread_setname_np(::pthread_self(), "CritSampler");
    const auto period = std::chrono::nanoseconds(static_cast<u64>(1e9 / s.sample_hz));
    auto next = std::chrono::steady_clock::now() + period;
    for (;;) {
        std::this_thread::sleep_until(next);
        next += period;
        if (g_enabled == false) {
            return;
        }
        const u64 now = NowNs();
        for (u32 c = 0; c < kMaxCores; ++c) {
            CoreSlot& slot = s.cores[c];
            if (!slot.halt) {
                continue;
            }
            const u32 kind = slot.kind.load(std::memory_order_relaxed);
            const u32 tid = slot.tid.load(std::memory_order_relaxed);
            const u32 arg = slot.arg.load(std::memory_order_relaxed);
            const u32 state = kind | (arg << 8);
            if (kind == kJit) {
                if (slot.pend_t.load(std::memory_order_relaxed) != 0) {
                    continue; // previous halt not taken yet
                }
                slot.pend_tid.store(tid, std::memory_order_relaxed);
                slot.pend_state.store(state, std::memory_order_relaxed);
                slot.pend_t.store(now, std::memory_order_release);
                slot.halt(slot.ctx);
            } else {
                Rec r{};
                r.t = now;
                r.a = 0;
                r.b = state;
                r.tid = tid;
                r.core = static_cast<u8>(c);
                r.kind = static_cast<u8>(Kind::Sample);
                Push(r);
            }
        }
    }
}

struct Init {
    Init() {
        if (!EnvSet("NVNVK_WAITLOG")) {
            return;
        }
        State& s = S();
        const char* path = ::NvnVk::GetEnv("NVNVK_WAITLOG");
        s.file = std::fopen(path, "wb");
        if (!s.file) {
            std::fprintf(stderr, "NVNVK_WAITLOG: cannot open %s\n", path);
            return;
        }
        if (EnvSet("NVNVK_WAITLOG_MAX_MB")) {
            s.max_bytes = static_cast<u64>(std::atof(::NvnVk::GetEnv("NVNVK_WAITLOG_MAX_MB"))) << 20;
        }
        timespec rt{};
        ::clock_gettime(CLOCK_REALTIME, &rt);
        const u64 mono = NowNs();
        const u64 real = static_cast<u64>(rt.tv_sec) * 1000000000ull + static_cast<u64>(rt.tv_nsec);
        std::fwrite("CRITTRC1", 8, 1, s.file);
        std::fwrite(&mono, 8, 1, s.file);
        std::fwrite(&real, 8, 1, s.file);
        g_enabled = true;
        s.flusher = std::thread(FlusherLoop);
        if (EnvSet("NVNVK_PCSAMPLE")) {
            s.sample_hz = std::atof(::NvnVk::GetEnv("NVNVK_PCSAMPLE"));
            if (s.sample_hz >= 1.0) {
                g_sampling = true;
                s.sampler = std::thread(SamplerLoop);
            }
        }
    }
    ~Init() {
        if (!g_enabled) {
            return;
        }
        g_enabled = false;
        State& s = S();
        {
            std::scoped_lock lock{s.mutex};
            s.stop = true;
        }
        s.cv.notify_all();
        if (s.flusher.joinable()) {
            s.flusher.join();
        }
        if (s.sampler.joinable()) {
            s.sampler.join();
        }
        FlushAll(true);
        std::scoped_lock lock{s.mutex, s.file_mutex};
        if (s.file) {
            std::fclose(s.file);
            s.file = nullptr;
        }
    }
};

Init g_init;

} // namespace

bool g_enabled = false;
bool g_sampling = false;

u64 NowNs() {
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<u64>(ts.tv_sec) * 1000000000ull + static_cast<u64>(ts.tv_nsec);
}

void Emit(Kind kind, u16 id, u64 a, u64 b, u64 c, u64 d) {
    Rec r;
    r.t = NowNs();
    if (kind == Kind::WaitBegin) {
        if (t_wait_depth < 8) {
            t_wait_start[t_wait_depth] = r.t;
        }
        ++t_wait_depth;
    } else if (kind == Kind::WaitEnd) {
        if (t_wait_depth > 0) {
            --t_wait_depth;
            if (t_wait_depth == 0) {
                t_waited += r.t - t_wait_start[0];
            }
        }
    }
    r.a = a;
    r.b = b;
    r.c = c;
    r.d = d;
    r.tid = t_tid;
    r.id = id;
    r.core = static_cast<u8>(t_core);
    r.kind = static_cast<u8>(kind);
    Push(r);
}

u64 HandlerEnter() {
    t_waited = 0;
    return NowNs();
}

void HandlerLeave(u16 id, u64 start, u64 result) {
    const u64 now = NowNs();
    const u64 dur = now - start;
    const u64 own = dur > t_waited ? dur - t_waited : 0;
    if (!t_agg) {
        t_agg = new std::unordered_map<u64, Agg>;
        t_agg->reserve(1024);
    }
    Agg& g = (*t_agg)[(static_cast<u64>(t_tid) << 16) | id];
    ++g.calls;
    g.total += dur;
    g.own += own;
    if (dur >= 20'000) {
        Rec r{};
        r.t = now;
        r.a = dur;
        r.b = result;
        r.c = own;
        r.tid = t_tid;
        r.id = id;
        r.core = static_cast<u8>(t_core);
        r.kind = static_cast<u8>(Kind::HandlerEnd);
        Push(r);
    }
    if (now - t_last_stat_flush > 100'000'000) {
        t_last_stat_flush = now;
        for (auto& [key, a] : *t_agg) {
            if (!a.calls) {
                continue;
            }
            Rec r{};
            r.t = now;
            r.a = a.calls;
            r.b = a.total;
            r.c = a.own;
            r.tid = static_cast<u32>(key >> 16);
            r.id = static_cast<u16>(key & 0xffff);
            r.core = static_cast<u8>(t_core);
            r.kind = static_cast<u8>(Kind::FuncStat);
            Push(r);
            a = Agg{};
        }
    }
}

u16 NameStr(const std::string& text) {
    State& s = S();
    std::scoped_lock lock{s.mutex};
    if (const auto it = s.name_ids.find(text); it != s.name_ids.end()) {
        return it->second;
    }
    s.names.push_back(text);
    const u16 id = static_cast<u16>(s.names.size());
    s.name_ids.emplace(text, id);
    return id;
}

u16 Name(const char* text) {
    struct Slot {
        const char* p;
        u16 id;
    };
    static thread_local Slot cache[64];
    Slot& slot = cache[(reinterpret_cast<std::uintptr_t>(text) >> 3) & 63];
    if (slot.p == text) {
        return slot.id;
    }
    slot.id = NameStr(text);
    slot.p = text;
    return slot.id;
}

void SetGuestThread(u32 core, u32 tid) {
    t_tid = tid;
    t_core = core;
    if (core < kMaxCores) {
        S().cores[core].tid.store(tid, std::memory_order_relaxed);
    }
}

u32 CurrentGuestThread() {
    return t_tid;
}

void SetCoreState(u32 core, CoreKind kind, u32 arg) {
    if (core < kMaxCores) {
        CoreSlot& slot = S().cores[core];
        slot.arg.store(arg, std::memory_order_relaxed);
        slot.kind.store(kind, std::memory_order_relaxed);
    }
}

void RegisterHalter(u32 core, void (*halt)(void*), void* ctx) {
    if (core < kMaxCores) {
        CoreSlot& slot = S().cores[core];
        slot.ctx = ctx;
        slot.halt = halt;
    }
}

void FinishSample(u32 core, u64 pc) {
    if (core >= kMaxCores) {
        return;
    }
    CoreSlot& slot = S().cores[core];
    const u64 pt = slot.pend_t.exchange(0, std::memory_order_acq_rel);
    if (pt == 0) {
        return;
    }
    const u64 now = NowNs();
    if (now - pt > 20'000'000) {
        return; // a sticky halt that fired long after the request: no longer a sample of that moment
    }
    Rec r{};
    r.t = pt;
    r.a = pc;
    r.b = slot.pend_state.load(std::memory_order_relaxed);
    r.c = now - pt;
    r.tid = slot.pend_tid.load(std::memory_order_relaxed);
    r.core = static_cast<u8>(core);
    r.kind = static_cast<u8>(Kind::Sample);
    Push(r);
}

void SetSnapshotProvider(std::function<std::string()> fn) {
    State& s = S();
    std::scoped_lock lock{s.mutex};
    s.snapshot = std::move(fn);
}

void Flush() {
    if (g_enabled) {
        FlushAll(true);
    }
}

} // namespace NvnVk::Crit
