// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "nvn_vk_env.h"
#include "nvnvk/diag/hitch_log.h"

namespace NvnVk::Hitch {

bool g_on = false;

namespace {

std::FILE* g_file = nullptr; ///< written only by the sampler thread (and at exit)
std::mutex g_mutex;          ///< guards g_buf
/// Lines waiting for the sampler thread: Event() runs on game and render threads, which must never wait for the disk.
std::string g_buf;
unsigned long long g_dropped = 0;
constexpr std::size_t kMaxBuffered = 16u << 20;

void Append(const char* line) {
    std::scoped_lock lock{g_mutex};
    if (g_buf.size() > kMaxBuffered) {
        ++g_dropped;
        return;
    }
    g_buf += line;
}

/// Sampler thread / exit: writes what is buffered (outside the lock).
void Drain() {
    std::string out;
    unsigned long long dropped;
    {
        std::scoped_lock lock{g_mutex};
        out.swap(g_buf);
        dropped = g_dropped;
        g_dropped = 0;
    }
    if (!g_file) {
        return;
    }
    if (dropped) {
        std::fprintf(g_file, "D dropped=%llu (buffer full: the disk stalled)\n", dropped);
    }
    if (!out.empty()) {
        std::fwrite(out.data(), 1, out.size(), g_file);
    }
    std::fflush(g_file);
}

const char* ThreadName() {
    static thread_local char name[24];
    if (!name[0]) {
        pthread_getname_np(pthread_self(), name, sizeof(name));
    }
    return name;
}

struct ThreadStat {
    int stat_fd{-1};
    int sched_fd{-1};
    char comm[24]{};
    u64 minflt{}, majflt{}, run_ns{}, wait_ns{};
    bool primed{false};
};

bool ReadSmall(int fd, char* buf, std::size_t cap) {
    const ssize_t n = ::pread(fd, buf, cap - 1, 0);
    if (n <= 0) {
        return false;
    }
    buf[n] = 0;
    return true;
}

struct Sampler {
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    bool stop{false};
    u32 tick_ms{20};
    std::map<int, ThreadStat> threads;
    int io_fd{-1};
    int vm_fd{-1};
    int statm_fd{-1};
    u64 last_rd{}, last_wr{};
    std::map<std::string, u64> last_vm;
    long last_rss_pages{-1};

    void Emit(const char* fmt, ...) {
        char buf[512];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, ap);
        va_end(ap);
        Append(buf);
    }

    void Refresh() {
        if (DIR* d = ::opendir("/proc/self/task")) {
            std::map<int, bool> alive;
            while (dirent* e = ::readdir(d)) {
                const int tid = std::atoi(e->d_name);
                if (tid <= 0) {
                    continue;
                }
                alive[tid] = true;
                if (threads.find(tid) == threads.end()) {
                    ThreadStat ts;
                    char p[64];
                    std::snprintf(p, sizeof(p), "/proc/self/task/%d/stat", tid);
                    ts.stat_fd = ::open(p, O_RDONLY | O_CLOEXEC);
                    std::snprintf(p, sizeof(p), "/proc/self/task/%d/schedstat", tid);
                    ts.sched_fd = ::open(p, O_RDONLY | O_CLOEXEC);
                    threads.emplace(tid, ts);
                }
            }
            ::closedir(d);
            for (auto it = threads.begin(); it != threads.end();) {
                if (!alive.count(it->first)) {
                    if (it->second.stat_fd >= 0) ::close(it->second.stat_fd);
                    if (it->second.sched_fd >= 0) ::close(it->second.sched_fd);
                    it = threads.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void SampleThreads(u64 now) {
        char buf[1024];
        for (auto& [tid, ts] : threads) {
            if (ts.stat_fd < 0 || !ReadSmall(ts.stat_fd, buf, sizeof(buf))) {
                continue;
            }
            const char* lp = std::strchr(buf, '(');
            const char* rp = std::strrchr(buf, ')');
            if (!lp || !rp) {
                continue;
            }
            std::size_t cl = static_cast<std::size_t>(rp - lp - 1);
            cl = cl < sizeof(ts.comm) - 1 ? cl : sizeof(ts.comm) - 1;
            std::memcpy(ts.comm, lp + 1, cl);
            ts.comm[cl] = 0;
            char state = '?';
            unsigned long long minflt = 0, majflt = 0, skip;
            // after ") ": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            if (std::sscanf(rp + 2, "%c %llu %llu %llu %llu %llu %llu %llu %llu %llu", &state, &skip, &skip, &skip, &skip, &skip, &skip,
                            &minflt, &skip, &majflt) != 10) {
                continue;
            }
            unsigned long long run = 0, wait = 0, slices = 0;
            if (ts.sched_fd >= 0 && ReadSmall(ts.sched_fd, buf, sizeof(buf))) {
                std::sscanf(buf, "%llu %llu %llu", &run, &wait, &slices);
            }
            if (ts.primed) {
                const u64 dmin = minflt - ts.minflt, dmaj = majflt - ts.majflt, drun = run - ts.run_ns, dwait = wait - ts.wait_ns;
                if (dmaj > 0 || dmin >= 64 || dwait >= 2'000'000 || state == 'D') {
                    Emit("T t=%llu %d %s minflt=%llu majflt=%llu run_ms=%.2f wait_ms=%.2f st=%c\n", static_cast<unsigned long long>(now), tid,
                         ts.comm, static_cast<unsigned long long>(dmin), static_cast<unsigned long long>(dmaj), drun / 1e6, dwait / 1e6,
                         state);
                }
            }
            ts.minflt = minflt;
            ts.majflt = majflt;
            ts.run_ns = run;
            ts.wait_ns = wait;
            ts.primed = true;
        }
    }

    void SampleIo(u64 now) {
        if (io_fd < 0) {
            io_fd = ::open("/proc/self/io", O_RDONLY | O_CLOEXEC);
        }
        char buf[512];
        if (io_fd < 0 || !ReadSmall(io_fd, buf, sizeof(buf))) {
            return;
        }
        unsigned long long rd = 0, wr = 0;
        if (const char* p = std::strstr(buf, "read_bytes: ")) std::sscanf(p, "read_bytes: %llu", &rd);
        if (const char* p = std::strstr(buf, "\nwrite_bytes: ")) std::sscanf(p, "\nwrite_bytes: %llu", &wr);
        if (last_rd || last_wr) {
            const u64 dr = rd - last_rd, dw = wr - last_wr;
            if (dr >= 128 * 1024 || dw >= 128 * 1024) {
                Emit("I t=%llu read=%llu write=%llu\n", static_cast<unsigned long long>(now), static_cast<unsigned long long>(dr),
                     static_cast<unsigned long long>(dw));
            }
        }
        last_rd = rd;
        last_wr = wr;
    }

    void SampleVm(u64 now) {
        static const char* keys[] = {"allocstall_normal", "allocstall_movable", "compact_stall", "pgscan_direct", "pgsteal_direct",
                                     "pswpin",            "pswpout",            "pgmajfault",    "thp_fault_fallback", "numa_hint_faults"};
        if (vm_fd < 0) {
            vm_fd = ::open("/proc/vmstat", O_RDONLY | O_CLOEXEC);
        }
        static char big[16384];
        const ssize_t n = vm_fd >= 0 ? ::pread(vm_fd, big, sizeof(big) - 1, 0) : -1;
        if (n <= 0) {
            return;
        }
        big[n] = 0;
        std::string line;
        for (const char* k : keys) {
            const std::string needle = std::string("\n") + k + " ";
            const char* p = std::strstr(big, needle.c_str());
            if (!p) {
                continue;
            }
            const u64 v = std::strtoull(p + needle.size(), nullptr, 10);
            auto it = last_vm.find(k);
            if (it != last_vm.end() && v > it->second) {
                line += " " + std::string(k) + "=" + std::to_string(v - it->second);
            }
            last_vm[k] = v;
        }
        if (!line.empty()) {
            Emit("V t=%llu%s\n", static_cast<unsigned long long>(now), line.c_str());
        }
    }

    void SampleRss(u64 now) {
        if (statm_fd < 0) {
            statm_fd = ::open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
        }
        char buf[128];
        if (statm_fd < 0 || !ReadSmall(statm_fd, buf, sizeof(buf))) {
            return;
        }
        unsigned long long vsz = 0, rss = 0;
        std::sscanf(buf, "%llu %llu", &vsz, &rss);
        const long pages = static_cast<long>(rss);
        if (last_rss_pages >= 0) {
            const long d = (pages - last_rss_pages) * 4 / 1024;
            if (d >= 48 || d <= -48) {
                Emit("M t=%llu rss_mib=%ld d=%ld\n", static_cast<unsigned long long>(now), pages * 4 / 1024, d);
            }
        }
        last_rss_pages = pages;
    }

    void Run() {
        pthread_setname_np(pthread_self(), "HitchSamp");
        u64 last = NowNs();
        u64 next_refresh = 0, next_vm = 0;
        for (;;) {
            {
                std::unique_lock lock{m};
                if (cv.wait_for(lock, std::chrono::milliseconds(tick_ms), [&] { return stop; })) {
                    return;
                }
            }
            const u64 now = NowNs();
            if (now - last > u64{tick_ms} * 3'000'000 + 10'000'000) {
                Emit("L t=%llu late_ms=%.1f\n", static_cast<unsigned long long>(now), (now - last) / 1e6);
            }
            last = now;
            if (now >= next_refresh) {
                Refresh();
                next_refresh = now + 250'000'000;
            }
            SampleThreads(now);
            SampleIo(now);
            SampleRss(now);
            if (now >= next_vm) {
                SampleVm(now);
                next_vm = now + 100'000'000;
            }
            Drain();
        }
    }
};

Sampler* g_sampler = nullptr;

struct Init {
    Init() {
        const char* p = ::NvnVk::GetEnv("NVNVK_HITCH");
        if (!p || !*p) {
            return;
        }
        g_file = std::fopen(p, "w");
        if (!g_file) {
            return;
        }
        std::setvbuf(g_file, nullptr, _IOFBF, 1 << 16);
        g_on = true;
        g_sampler = new Sampler;
        if (const char* ms = ::NvnVk::GetEnv("NVNVK_HITCH_MS"); ms && *ms && std::atoi(ms) >= 5) {
            g_sampler->tick_ms = static_cast<u32>(std::atoi(ms));
        }
        g_sampler->th = std::thread{[] { g_sampler->Run(); }};
    }
    ~Init() {
        if (g_sampler) {
            {
                std::scoped_lock lock{g_sampler->m};
                g_sampler->stop = true;
            }
            g_sampler->cv.notify_all();
            if (g_sampler->th.joinable()) {
                g_sampler->th.join();
            }
        }
        g_on = false;
        Drain();
        if (g_file) {
            std::fclose(g_file);
            g_file = nullptr;
        }
    }
};
Init g_init;

} // namespace

u64 NowNs() {
    timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<u64>(ts.tv_sec) * 1'000'000'000ull + static_cast<u64>(ts.tv_nsec);
}

void Event(const char* cat, u64 t0, u64 t1, const char* fmt, ...) {
    if (!g_on) {
        return;
    }
    char detail[256];
    detail[0] = 0;
    if (fmt) {
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(detail, sizeof(detail), fmt, ap);
        va_end(ap);
    }
    char line[400];
    std::snprintf(line, sizeof(line), "E %s %s t0=%llu t1=%llu dur_ms=%.3f %s\n", ThreadName(), cat, static_cast<unsigned long long>(t0),
                  static_cast<unsigned long long>(t1), static_cast<double>(t1 - t0) / 1e6, detail);
    Append(line);
}

} // namespace NvnVk::Hitch
