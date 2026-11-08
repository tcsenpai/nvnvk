// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include <filesystem>
#include "nvnvk/diag/crit_trace.h"
#include "nvn_vk_watchdog.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <dirent.h>
#include <malloc.h>
#include <dlfcn.h>
#include "nvn_vk_backtrace.h"
#include <fcntl.h>
#include <link.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include "nvn_vk_async_writer.h"
#include "nvn_vk_draw.h"
#include "nvn_vk_rwlock.h"
#include "nvn_vk_log.h"
#include "nvn_vk_runtime.h"
#include "program/program_backend.h"
#include "program/program_device.h"
#include "texture/backing/texture_backing_nvn.h"

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

namespace NvnVk::Watchdog {

namespace {

using Clock = std::chrono::steady_clock;

u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

#if defined(__x86_64__)
/// Clock of the per-call NVN ring (two reads per NVN call, ~10000 calls per frame): the TSC scaled to steady_clock ns and re-anchored to
/// steady_clock every 0.25 s per thread, so it follows NowNs() to within a few microseconds (the watchdog compares ring timestamps with
/// NowNs(); ages and the per-core "time inside NVN calls" statistic are not sensitive to that). NVNVK_REC_FAST=0 uses steady_clock.
u64 FastNowNs() {
    static const double ns_per_tick = [] {
        const u64 t0 = NowNs();
        const u64 c0 = __builtin_ia32_rdtsc();
        while (NowNs() - t0 < 10'000'000) {
        }
        const u64 t1 = NowNs();
        const u64 c1 = __builtin_ia32_rdtsc();
        return static_cast<double>(t1 - t0) / static_cast<double>(c1 - c0);
    }();
    static const bool fast = RecFastPath();
    if (!fast) {
        return NowNs();
    }
    thread_local u64 base_tsc = 0;
    thread_local u64 base_ns = 0;
    const u64 tsc = __builtin_ia32_rdtsc();
    if (base_ns == 0 || tsc - base_tsc > static_cast<u64>(0.25e9 / ns_per_tick)) {
        base_ns = NowNs();
        base_tsc = tsc;
        return base_ns;
    }
    return base_ns + static_cast<u64>(static_cast<double>(tsc - base_tsc) * ns_per_tick);
}
#elif defined(__aarch64__)
/// The same on arm64 with the generic timer: CNTVCT_EL0 is readable from user space (Linux, Android) and runs at the architectural
/// frequency CNTFRQ_EL0 (19.2 MHz on Snapdragon), so a read costs a few ns instead of the ~140 ns of steady_clock's vDSO fallback on
/// the AYN Thor (measured: docs/android/perf-p3.md in za-nvn). Resolution 52 ns at 19.2 MHz, enough for the ring's ages.
u64 FastNowNs() {
    static const double ns_per_tick = [] {
        u64 freq = 0;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
        return freq ? 1e9 / static_cast<double>(freq) : 0.0;
    }();
    static const bool fast = RecFastPath() && ns_per_tick > 0.0;
    if (!fast) {
        return NowNs();
    }
    u64 cnt = 0;
    asm volatile("isb; mrs %0, cntvct_el0" : "=r"(cnt));
    thread_local u64 base_cnt = 0;
    thread_local u64 base_ns = 0;
    if (base_ns == 0 || cnt - base_cnt > static_cast<u64>(0.25e9 / ns_per_tick)) {
        base_ns = NowNs();
        base_cnt = cnt;
        return base_ns;
    }
    return base_ns + static_cast<u64>(static_cast<double>(cnt - base_cnt) * ns_per_tick);
}
#else
u64 FastNowNs() {
    return NowNs();
}
#endif

/// Seconds from `t` to `now`, clamped at 0 (entries can be written after `now` was taken).
double Sec(u64 now, u64 t) {
    return now > t ? static_cast<double>(now - t) / 1e9 : 0.0;
}

void Appendf(std::string& out, const char* fmt, ...) NVNVK_PRINTF(2, 3);
void Appendf(std::string& out, const char* fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n > 0) {
        out.append(buf, static_cast<std::size_t>(std::min<int>(n, sizeof(buf) - 1)));
    }
}

// ---- NVN call rings ---------------------------------------------------------------------------------------------------

struct CallEntry {
    std::atomic<u64> seq{0}; ///< 1-based call number on this core; 0 while being written
    std::atomic<u64> begin_ns{0};
    std::atomic<u64> end_ns{0}; ///< 0 = still running
    std::atomic<const char*> name{nullptr};
    std::atomic<u64> args[4]{};
    std::atomic<u64> lr{0};
};

struct CoreRing {
    std::atomic<u64> head{0};
    std::array<CallEntry, kCallRingSize> entries;
};

std::array<CoreRing, kMaxCores> g_rings;
std::atomic<u64> g_first_call_ns{0};

// Cumulative time per guest core spent inside NVN calls (performance statistics, docs/performance.md).
struct CoreTime {
    std::atomic<u64> calls{0};
    std::atomic<u64> call_ns{0};
};
std::array<CoreTime, kMaxCores> g_core_time;

// Cumulative time per blocking-scope kind (pointer to the static string; linear table, claimed by CAS).
constexpr int kBlockKinds = 24;
struct BlockKind {
    std::atomic<const char*> what{nullptr};
    std::atomic<u64> count{0};
    std::atomic<u64> ns{0};
};
std::array<BlockKind, kBlockKinds> g_block_kinds;

void AccountBlock(const char* what, u64 ns) {
    if (!what) {
        return;
    }
    for (int i = 0; i < kBlockKinds; ++i) {
        BlockKind& k = g_block_kinds[static_cast<std::size_t>(i)];
        const char* cur = k.what.load(std::memory_order_acquire);
        if (!cur) {
            const char* expected = nullptr;
            if (!k.what.compare_exchange_strong(expected, what, std::memory_order_acq_rel)) {
                cur = expected;
            } else {
                cur = what;
            }
        }
        if (cur == what || std::strcmp(cur, what) == 0) {
            k.count.fetch_add(1, std::memory_order_relaxed);
            k.ns.fetch_add(ns, std::memory_order_relaxed);
            return;
        }
    }
}

// ---- blocking scopes --------------------------------------------------------------------------------------------------

constexpr int kBlockSlots = 128;
struct BlockSlot {
    std::atomic<int> tid{0}; ///< 0 = free
    std::atomic<const char*> what{nullptr};
    std::atomic<u64> a{0};
    std::atomic<u64> b{0};
    std::atomic<u64> since_ns{0};
};
std::array<BlockSlot, kBlockSlots> g_block_slots;

int GetTid() {
    static thread_local const int tid = static_cast<int>(::gettid());
    return tid;
}

struct LastWait {
    std::atomic<const char*> kind{nullptr};
    std::atomic<u64> object{0};
    std::atomic<u64> value{0};
    std::atomic<s64> result{0};
    std::atomic<u64> at_ns{0};
};
LastWait g_last_wait;

// ---- sections ---------------------------------------------------------------------------------------------------------

std::mutex g_sections_mutex;
std::vector<std::pair<std::string, std::function<std::string()>>> g_sections;
std::function<bool()> g_suppress;

// ---- configuration ----------------------------------------------------------------------------------------------------

struct Config {
    bool enabled{true};
    double stall_s{8.0};
    /// Presents continue but the game creates no NVN object (pool/buffer/texture/sampler/program/sync/event) for this long: one
    /// "game not progressing" diagnosis per episode. 0 = off. A menu that idles for minutes triggers it too (diagnostic only).
    double progress_s{90.0};
    std::string dir;
    std::string trigger;
    bool gdb{false};
};

Config ReadConfig() {
    Config c;
    if (const char* v = ::NvnVk::GetEnv("NVNVK_WATCHDOG"); v && *v) {
        char* end = nullptr;
        const double s = std::strtod(v, &end);
        if (end != v) {
            if (s <= 0.0) {
                c.enabled = false;
            } else if (s > 1.0) {
                c.stall_s = s;
            }
        } else if (std::string_view{v} == "off" || std::string_view{v} == "false") {
            c.enabled = false;
        }
    }
    if (const char* v = ::NvnVk::GetEnv("NVNVK_WATCHDOG_PROGRESS"); v && *v) {
        c.progress_s = std::max(0.0, std::strtod(v, nullptr));
    }
    if (const char* v = ::NvnVk::GetEnv("NVNVK_WATCHDOG_DIR"); v && *v) {
        c.dir = v;
    } else {
        std::error_code ec;
        const std::string dir = CacheDir();
        c.dir = !dir.empty() ? dir : std::filesystem::temp_directory_path(ec).string();
    }
    if (const char* v = ::NvnVk::GetEnv("NVNVK_WATCHDOG_TRIGGER"); v && *v) {
        c.trigger = v;
    }
    if (const char* v = ::NvnVk::GetEnv("NVNVK_WATCHDOG_GDB"); v && *v && *v != '0') {
        c.gdb = true;
    }
    return c;
}

const Config& GetConfig() {
    static const Config c = ReadConfig();
    return c;
}

// ---- thread stacks ----------------------------------------------------------------------------------------------------

constexpr int kMaxFrames = 40;
constexpr int kSkipFrames = 2; ///< the signal handler and the kernel's sigreturn trampoline
constexpr int kStackSlots = 512;
struct StackSlot {
    std::atomic<int> tid{0};
    std::atomic<int> state{0}; ///< 0 idle, 1 requested, 2 captured
    int depth{0};
    void* frames[kMaxFrames];
};
std::array<StackSlot, kStackSlots> g_stack_slots;

inline int StackSignal() {
    return SIGRTMAX - 4;
}

void StackHandler(int, siginfo_t*, void*) {
    const int saved_errno = errno;
    const int tid = GetTid();
    for (StackSlot& s : g_stack_slots) {
        if (s.tid.load(std::memory_order_relaxed) == tid && s.state.load(std::memory_order_acquire) == 1) {
            s.depth = ::NvnVk::CaptureStack(s.frames, kMaxFrames);
            s.state.store(2, std::memory_order_release);
            break;
        }
    }
    errno = saved_errno;
}

bool InstallStackHandler() {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
        void* warm[4];
        (void)::NvnVk::CaptureStack(warm, 4); // loads the unwinder (libgcc_s on glibc) now: the handler must not dlopen
        struct sigaction sa{};
        sa.sa_sigaction = &StackHandler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        ok = ::sigaction(StackSignal(), &sa, nullptr) == 0;
    });
    return ok;
}

struct Module {
    std::string path;
    u64 bias{};
    u64 lo{~0ull}, hi{0};
};

std::vector<Module> LoadedModules() {
    std::vector<Module> mods;
    ::dl_iterate_phdr(
        [](dl_phdr_info* info, std::size_t, void* data) -> int {
            auto* out = static_cast<std::vector<Module>*>(data);
            Module m;
            m.path = info->dlpi_name ? info->dlpi_name : "";
            if (m.path.empty()) {
                char buf[4096];
                const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
                if (n > 0) {
                    m.path.assign(buf, static_cast<std::size_t>(n));
                }
            }
            m.bias = info->dlpi_addr;
            for (int i = 0; i < info->dlpi_phnum; ++i) {
                const ElfW(Phdr)& ph = info->dlpi_phdr[i];
                if (ph.p_type == PT_LOAD) {
                    m.lo = std::min<u64>(m.lo, info->dlpi_addr + ph.p_vaddr);
                    m.hi = std::max<u64>(m.hi, info->dlpi_addr + ph.p_vaddr + ph.p_memsz);
                }
            }
            out->push_back(std::move(m));
            return 0;
        },
        &mods);
    return mods;
}

/// addr2line over `addrs` of one module (file offsets as addr2line wants them); returns one line per address.
std::vector<std::string> Addr2Line(const std::string& path, const std::vector<u64>& addrs) {
    std::vector<std::string> out(addrs.size());
    if (addrs.empty()) {
        return out;
    }
    constexpr std::size_t kChunk = 400;
    for (std::size_t begin = 0; begin < addrs.size(); begin += kChunk) {
        const std::size_t end = std::min(addrs.size(), begin + kChunk);
        std::string cmd = "addr2line -f -C -p -e '" + path + "'";
        for (std::size_t i = begin; i < end; ++i) {
            char a[32];
            std::snprintf(a, sizeof(a), " 0x%llx", static_cast<unsigned long long>(addrs[i]));
            cmd += a;
        }
        cmd += " 2>/dev/null";
        std::FILE* p = ::popen(cmd.c_str(), "r");
        if (!p) {
            continue;
        }
        char line[2048];
        std::size_t i = begin;
        while (i < end && std::fgets(line, sizeof(line), p)) {
            std::string s = line;
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) {
                s.pop_back();
            }
            if (s.size() > 220) {
                s.resize(220);
            }
            out[i++] = std::move(s);
        }
        ::pclose(p);
    }
    return out;
}

std::string ReadSmallFile(const std::string& path, std::size_t limit = 512) {
    std::string out;
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
        char buf[512];
        const std::size_t n = std::fread(buf, 1, std::min(sizeof(buf), limit), f);
        out.assign(buf, n);
        std::fclose(f);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string ThreadStacks() {
    std::string out;
    if (!InstallStackHandler()) {
        return "stack capture unavailable: sigaction failed\n";
    }
    struct T {
        int tid;
        std::string comm, state, wchan, syscall;
        int slot{-1};
    };
    std::vector<T> threads;
    if (DIR* d = ::opendir("/proc/self/task")) {
        while (const dirent* e = ::readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') {
                continue;
            }
            T t;
            t.tid = std::atoi(e->d_name);
            const std::string base = std::string("/proc/self/task/") + e->d_name;
            t.comm = ReadSmallFile(base + "/comm");
            const std::string stat = ReadSmallFile(base + "/stat", 400);
            if (const auto rp = stat.rfind(')'); rp != std::string::npos && rp + 2 < stat.size()) {
                t.state = std::string(1, stat[rp + 2]);
            }
            t.wchan = ReadSmallFile(base + "/wchan", 64);
            t.syscall = ReadSmallFile(base + "/syscall", 160);
            threads.push_back(std::move(t));
        }
        ::closedir(d);
    }
    std::sort(threads.begin(), threads.end(), [](const T& a, const T& b) { return a.tid < b.tid; });
    const int self = GetTid();
    // Request every stack, wait once for all of them.
    int next_slot = 0;
    for (T& t : threads) {
        if (t.tid == self || next_slot >= kStackSlots) {
            continue;
        }
        StackSlot& s = g_stack_slots[static_cast<std::size_t>(next_slot)];
        s.depth = 0;
        s.tid.store(t.tid, std::memory_order_relaxed);
        s.state.store(1, std::memory_order_release);
        t.slot = next_slot++;
    }
    for (T& t : threads) {
        if (t.slot >= 0) {
            ::syscall(SYS_tgkill, ::getpid(), t.tid, StackSignal());
        }
    }
    const auto deadline = Clock::now() + std::chrono::milliseconds(2500);
    for (;;) {
        bool all = true;
        for (const T& t : threads) {
            if (t.slot >= 0 && g_stack_slots[static_cast<std::size_t>(t.slot)].state.load(std::memory_order_acquire) == 1) {
                all = false;
            }
        }
        if (all || Clock::now() > deadline) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    // Symbolise: group addresses by module.
    const std::vector<Module> mods = LoadedModules();
    const auto find_module = [&](u64 addr) -> const Module* {
        for (const Module& m : mods) {
            if (addr >= m.lo && addr < m.hi) {
                return &m;
            }
        }
        return nullptr;
    };
    std::map<std::string, std::vector<u64>> per_module; // path -> unique file addresses
    std::map<std::pair<std::string, u64>, std::string> resolved;
    const std::string exe = mods.empty() ? std::string() : mods.front().path;
    const auto skip_addr2line = [&](const std::string& path) {
        return path != exe && (path.rfind("/usr/", 0) == 0 || path.rfind("/lib", 0) == 0);
    };
    for (const T& t : threads) {
        if (t.slot < 0) {
            continue;
        }
        const StackSlot& s = g_stack_slots[static_cast<std::size_t>(t.slot)];
        if (s.state.load(std::memory_order_acquire) != 2) {
            continue;
        }
        for (int i = std::min(s.depth, kSkipFrames); i < s.depth; ++i) {
            const u64 pc = reinterpret_cast<u64>(s.frames[i]);
            if (const Module* m = find_module(pc); m && !skip_addr2line(m->path)) {
                per_module[m->path].push_back(pc - 1 - m->bias);
            }
        }
    }
    for (auto& [path, addrs] : per_module) {
        std::sort(addrs.begin(), addrs.end());
        addrs.erase(std::unique(addrs.begin(), addrs.end()), addrs.end());
        const std::vector<std::string> lines = Addr2Line(path, addrs);
        for (std::size_t i = 0; i < addrs.size(); ++i) {
            resolved[{path, addrs[i]}] = lines[i];
        }
    }
    Appendf(out, "%zu host threads (self tid %d excluded from capture)\n", threads.size(), self);
    for (const T& t : threads) {
        Appendf(out, "-- thread %d '%s' state %s wchan %s syscall [%s]\n", t.tid, t.comm.c_str(), t.state.c_str(),
                t.wchan.c_str(), t.syscall.substr(0, 60).c_str());
        if (t.tid == self) {
            out += "   (watchdog thread)\n";
            continue;
        }
        if (t.slot < 0) {
            out += "   (no capture slot)\n";
            continue;
        }
        const StackSlot& s = g_stack_slots[static_cast<std::size_t>(t.slot)];
        if (s.state.load(std::memory_order_acquire) != 2) {
            out += "   (no response to the stack signal within 2.5 s: signals blocked or the thread cannot be interrupted)\n";
            continue;
        }
        for (int i = std::min(s.depth, kSkipFrames); i < s.depth; ++i) {
            const u64 pc = reinterpret_cast<u64>(s.frames[i]);
            const Module* m = find_module(pc);
            std::string where;
            if (m) {
                const auto it = resolved.find({m->path, pc - 1 - m->bias});
                if (it != resolved.end() && !it->second.empty() && it->second.rfind("??", 0) != 0) {
                    where = it->second;
                } else {
                    Dl_info di{};
                    if (::dladdr(reinterpret_cast<void*>(pc), &di) && di.dli_sname) {
                        where = di.dli_sname;
                    }
                }
                const std::size_t slash = m->path.rfind('/');
                char tail[64];
                std::snprintf(tail, sizeof(tail), " [%s+0x%llx]", m->path.c_str() + (slash == std::string::npos ? 0 : slash + 1),
                              static_cast<unsigned long long>(pc - m->bias));
                where += tail;
            } else {
                char tail[48];
                std::snprintf(tail, sizeof(tail), "0x%llx (no module: fiber/JIT?)", static_cast<unsigned long long>(pc));
                where = tail;
            }
            Appendf(out, "   #%02d %s\n", i - kSkipFrames, where.c_str());
        }
    }
    for (StackSlot& s : g_stack_slots) {
        s.state.store(0, std::memory_order_release);
        s.tid.store(0, std::memory_order_relaxed);
    }
    return out;
}

// ---- NVN call dump ----------------------------------------------------------------------------------------------------

std::string CallsReport(u64 now) {
    std::string out;
    for (unsigned core = 0; core < kMaxCores; ++core) {
        CoreRing& ring = g_rings[core];
        const u64 head = ring.head.load(std::memory_order_acquire);
        if (head == 0) {
            continue;
        }
        Appendf(out, "-- guest core %u: %llu NVN calls so far, last %u (oldest first; age = time before this dump) --\n", core,
                static_cast<unsigned long long>(head), static_cast<unsigned>(std::min<u64>(head, kCallRingSize)));
        const u64 first = head > kCallRingSize ? head - kCallRingSize : 0;
        for (u64 i = first; i < head; ++i) {
            const CallEntry& e = ring.entries[i % kCallRingSize];
            const u64 seq = e.seq.load(std::memory_order_acquire);
            if (seq != i + 1) {
                continue; // being overwritten
            }
            const char* name = e.name.load(std::memory_order_relaxed);
            const u64 b = e.begin_ns.load(std::memory_order_relaxed);
            const u64 en = e.end_ns.load(std::memory_order_relaxed);
            const u64 a0 = e.args[0].load(std::memory_order_relaxed), a1 = e.args[1].load(std::memory_order_relaxed),
                      a2 = e.args[2].load(std::memory_order_relaxed), a3 = e.args[3].load(std::memory_order_relaxed);
            const u64 lr = e.lr.load(std::memory_order_relaxed);
            if (e.seq.load(std::memory_order_acquire) != seq) {
                continue;
            }
            if (en == 0) {
                Appendf(out, "  #%llu %-44s (%#llx, %#llx, %#llx, %#llx) lr=%#llx  started %.3f s ago  ** STILL RUNNING **\n",
                        static_cast<unsigned long long>(seq), name ? name : "?", static_cast<unsigned long long>(a0),
                        static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2), static_cast<unsigned long long>(a3),
                        static_cast<unsigned long long>(lr), Sec(now, b));
            } else {
                Appendf(out, "  #%llu %-44s (%#llx, %#llx, %#llx, %#llx) lr=%#llx  %.3f s ago, took %.3f ms\n",
                        static_cast<unsigned long long>(seq), name ? name : "?", static_cast<unsigned long long>(a0),
                        static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2), static_cast<unsigned long long>(a3),
                        static_cast<unsigned long long>(lr), Sec(now, b), static_cast<double>(en - b) / 1e6);
            }
        }
    }
    return out;
}

std::string BlockReport(u64 now) {
    std::string out;
    int n = 0;
    for (const BlockSlot& s : g_block_slots) {
        const int tid = s.tid.load(std::memory_order_acquire);
        if (tid == 0) {
            continue;
        }
        const char* what = s.what.load(std::memory_order_relaxed);
        const u64 since = s.since_ns.load(std::memory_order_relaxed);
        Appendf(out, "  tid %d blocked in %s (obj %#llx, value %llu) for %.3f s\n", tid, what ? what : "?",
                static_cast<unsigned long long>(s.a.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(s.b.load(std::memory_order_relaxed)),
                since && now > since ? static_cast<double>(now - since) / 1e9 : 0.0);
        ++n;
    }
    if (n == 0) {
        out = "  (no backend wait in progress)\n";
    }
    const char* kind = g_last_wait.kind.load();
    if (kind) {
        Appendf(out, "  last completed sync/event wait: %s obj %#llx value %llu result %lld, %.3f s ago\n", kind,
                static_cast<unsigned long long>(g_last_wait.object.load()), static_cast<unsigned long long>(g_last_wait.value.load()),
                static_cast<long long>(g_last_wait.result.load()),
                Sec(now, g_last_wait.at_ns.load()));
    }
    return out;
}

// ---- vulkan / runtime state -------------------------------------------------------------------------------------------

std::string ContextReport() {
    Context* ctx = Runtime::Get().Ctx();
    if (!ctx) {
        return "no Vulkan context (nvnDeviceInitialize not called or already finalized)\n";
    }
    return ctx->DiagReport();
}

std::string WindowsReport() {
    std::string out;
    Runtime::Get().windows.ForEach([&](u64 addr, Window& w) { Appendf(out, "window %#llx: %s", static_cast<unsigned long long>(addr), w.DiagReport().c_str()); });
    if (out.empty()) {
        out = "no NVN window\n";
    }
    out += PresentReport();
    return out;
}

std::string DescriptorRingReport() {
    Context* ctx = Runtime::Get().Ctx();
    if (!ctx) {
        return "no context\n";
    }
    Shaders::ProgramDevice* dev = Shaders::GetShaderProgramBackend().Device(*ctx);
    if (!dev) {
        return "program backend device not created\n";
    }
    return dev->ring.DiagReport();
}

std::string ShaderReport() {
    Context* ctx = Runtime::Get().Ctx();
    if (!ctx) {
        return "no context\n";
    }
    return Shaders::ProgramBackendReport(*ctx) + "\n";
}

std::string TextureBackingReport() {
    auto* backing = static_cast<Tex::NvnTextureBacking*>(Runtime::Get().owned_texture_backing.get());
    if (!backing) {
        return "no texture backing\n";
    }
    const auto s = backing->GetStats();
    std::string out;
    Appendf(out, "texture backing: %llu textures tracked, %llu unsupported, %llu pools tracked; ensure calls %llu, uploads %llu, "
                 "surfaces %llu, GPU-authoritative skips %llu\n",
            static_cast<unsigned long long>(s.textures_tracked), static_cast<unsigned long long>(s.unsupported_textures),
            static_cast<unsigned long long>(s.pools_tracked), static_cast<unsigned long long>(s.content.ensure_calls),
            static_cast<unsigned long long>(s.content.uploads), static_cast<unsigned long long>(s.content.surfaces_uploaded),
            static_cast<unsigned long long>(s.content.skipped_gpu_authoritative));
    out += backing->DiagReport();
    return out;
}

std::string RunGuarded(const std::string& name, std::function<std::string()> fn, int timeout_ms) {
    struct State {
        std::mutex m;
        std::condition_variable cv;
        bool done{false};
        std::string text;
    };
    auto st = std::make_shared<State>();
    std::thread([st, fn = std::move(fn)] {
        std::string text;
        try {
            text = fn();
        } catch (const std::exception& e) {
            text = std::string("exception: ") + e.what() + "\n";
        } catch (...) {
            text = "unknown exception\n";
        }
        std::scoped_lock lock{st->m};
        st->text = std::move(text);
        st->done = true;
        st->cv.notify_all();
    }).detach();
    std::unique_lock lock{st->m};
    if (!st->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return st->done; })) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "  ** section '%s' did not finish within %d ms: a lock it needs is held by a stuck thread (see the thread stacks) **\n",
                      name.c_str(), timeout_ms);
        return buf;
    }
    return st->text;
}

// ---- dump -------------------------------------------------------------------------------------------------------------

std::mutex g_dump_mutex;
std::atomic<int> g_dump_count{0};

void RunGdb(const std::string& out_path) {
    // `gdb -p` needs ptrace rights: allow it for the duration (Yama ptrace_scope 1 otherwise only permits descendants).
    ::prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    const pid_t pid = ::getpid();
    const pid_t child = ::fork();
    if (child == 0) {
        const std::string pid_s = std::to_string(pid);
        const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            ::dup2(fd, 1);
            ::dup2(fd, 2);
        }
        ::execlp("gdb", "gdb", "-p", pid_s.c_str(), "-batch", "-ex", "set pagination off", "-ex", "thread apply all bt 40", "-ex",
                 "detach", static_cast<char*>(nullptr));
        ::_exit(127);
    }
    if (child > 0) {
        for (int i = 0; i < 1200; ++i) { // up to 2 min
            int status = 0;
            if (::waitpid(child, &status, WNOHANG) != 0) {
                break;
            }
            if (i == 1199) {
                ::kill(child, SIGKILL);
                ::waitpid(child, nullptr, 0);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    ::prctl(PR_SET_PTRACER, 0, 0, 0, 0);
}

std::string HeaderReport(const char* reason, u64 now) {
    std::string out;
    const u64 first = g_first_call_ns.load();
    Appendf(out, "NVN native watchdog diagnosis: %s\n", reason);
    Appendf(out, "pid %d, %.1f s since the first NVN call, %llu presents total\n", static_cast<int>(::getpid()),
            first ? static_cast<double>(now - first) / 1e9 : 0.0, static_cast<unsigned long long>(TotalPresentCount()));
    return out;
}

} // namespace

// ---- public hot path --------------------------------------------------------------------------------------------------

u64 CallBegin(unsigned core, const char* name, const u64* args4, u64 guest_lr) {
    const u64 now = FastNowNs();
    if (g_first_call_ns.load(std::memory_order_relaxed) == 0) {
        u64 zero = 0;
        g_first_call_ns.compare_exchange_strong(zero, now, std::memory_order_relaxed);
    }
    CoreRing& ring = g_rings[core < kMaxCores ? core : kMaxCores - 1];
    // One guest core = one host thread writes its ring: a plain load + store replaces the locked fetch_add.
    const u64 idx = ring.head.load(std::memory_order_relaxed);
    CallEntry& e = ring.entries[idx % kCallRingSize];
    e.seq.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    e.begin_ns.store(now, std::memory_order_relaxed);
    e.end_ns.store(0, std::memory_order_relaxed);
    e.name.store(name, std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) {
        e.args[i].store(args4[i], std::memory_order_relaxed);
    }
    e.lr.store(guest_lr, std::memory_order_relaxed);
    e.seq.store(idx + 1, std::memory_order_release);
    ring.head.store(idx + 1, std::memory_order_release);
    return idx + 1;
}

void CallEnd(unsigned core, u64 token) {
    CoreRing& ring = g_rings[core < kMaxCores ? core : kMaxCores - 1];
    CallEntry& e = ring.entries[(token - 1) % kCallRingSize];
    if (e.seq.load(std::memory_order_acquire) == token) {
        const u64 now = FastNowNs();
        e.end_ns.store(now, std::memory_order_relaxed);
        CoreTime& ct = g_core_time[core < kMaxCores ? core : kMaxCores - 1];
        // single writer per core (see CallBegin): load + store instead of two locked read-modify-writes
        ct.calls.store(ct.calls.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        ct.call_ns.store(ct.call_ns.load(std::memory_order_relaxed) + (now > e.begin_ns.load(std::memory_order_relaxed) ? now - e.begin_ns.load(std::memory_order_relaxed) : 0),
                         std::memory_order_relaxed);
    }
}

BlockScope::BlockScope(const char* what, u64 a, u64 b) : slot_(-1) {
    if (NvnVk::Crit::Enabled()) [[unlikely]] {
        NvnVk::Crit::Emit(NvnVk::Crit::Kind::WaitBegin, NvnVk::Crit::Name(what), a, b);
    }
    const int tid = GetTid();
    static thread_local unsigned hint = 0;
    for (int n = 0; n < kBlockSlots; ++n) {
        const int i = static_cast<int>((hint + static_cast<unsigned>(n)) % kBlockSlots);
        BlockSlot& s = g_block_slots[static_cast<std::size_t>(i)];
        int expected = 0;
        if (s.tid.load(std::memory_order_relaxed) == 0 && s.tid.compare_exchange_strong(expected, -1, std::memory_order_acquire)) {
            s.what.store(what, std::memory_order_relaxed);
            s.a.store(a, std::memory_order_relaxed);
            s.b.store(b, std::memory_order_relaxed);
            s.since_ns.store(NowNs(), std::memory_order_relaxed);
            s.tid.store(tid, std::memory_order_release);
            slot_ = i;
            hint = static_cast<unsigned>(i);
            return;
        }
    }
}

BlockScope::~BlockScope() {
    if (NvnVk::Crit::Enabled()) [[unlikely]] {
        NvnVk::Crit::Emit(NvnVk::Crit::Kind::WaitEnd);
    }
    if (slot_ >= 0) {
        BlockSlot& s = g_block_slots[static_cast<std::size_t>(slot_)];
        AccountBlock(s.what.load(std::memory_order_relaxed), NowNs() - s.since_ns.load(std::memory_order_relaxed));
        s.tid.store(0, std::memory_order_release);
    }
}

std::vector<CoreTimeStat> CoreTimeStats() {
    std::vector<CoreTimeStat> v;
    for (unsigned i = 0; i < kMaxCores; ++i) {
        v.push_back({g_core_time[i].calls.load(std::memory_order_relaxed), g_core_time[i].call_ns.load(std::memory_order_relaxed)});
    }
    return v;
}

std::vector<BlockTimeStat> BlockTimeStats() {
    std::vector<BlockTimeStat> v;
    for (const BlockKind& k : g_block_kinds) {
        if (const char* w = k.what.load(std::memory_order_acquire)) {
            v.push_back({w, k.count.load(std::memory_order_relaxed), k.ns.load(std::memory_order_relaxed)});
        }
    }
    return v;
}

void NoteWait(const char* kind, u64 object, u64 value, s64 result) {
    g_last_wait.object.store(object, std::memory_order_relaxed);
    g_last_wait.value.store(value, std::memory_order_relaxed);
    g_last_wait.result.store(result, std::memory_order_relaxed);
    g_last_wait.at_ns.store(NowNs(), std::memory_order_relaxed);
    g_last_wait.kind.store(kind, std::memory_order_release);
}

void AddSection(std::string name, std::function<std::string()> fn) {
    std::scoped_lock lock{g_sections_mutex};
    std::erase_if(g_sections, [&](const auto& s) { return s.first == name; });
    g_sections.emplace_back(std::move(name), std::move(fn));
}

void RemoveSection(const std::string& name) {
    std::scoped_lock lock{g_sections_mutex};
    std::erase_if(g_sections, [&](const auto& s) { return s.first == name; });
}

void SetSuppress(std::function<bool()> fn) {
    std::scoped_lock lock{g_sections_mutex};
    g_suppress = std::move(fn);
}

bool Enabled() {
    return GetConfig().enabled;
}

namespace {
std::atomic<bool> g_waits_aborted{false};
} // namespace

void AbortBlockedWaits() {
    g_waits_aborted.store(true, std::memory_order_release);
}

bool WaitsAborted() {
    return g_waits_aborted.load(std::memory_order_acquire);
}

std::string ResourceSummary() {
    std::string out;
    // process
    {
        long rss = 0, hwm = 0, swap = 0, threads = 0;
        if (std::FILE* f = std::fopen("/proc/self/status", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                std::sscanf(line, "VmRSS: %ld", &rss);
                std::sscanf(line, "VmHWM: %ld", &hwm);
                std::sscanf(line, "VmSwap: %ld", &swap);
                std::sscanf(line, "Threads: %ld", &threads);
            }
            std::fclose(f);
        }
        long fds = 0;
        if (DIR* d = ::opendir("/proc/self/fd")) {
            while (::readdir(d)) {
                ++fds;
            }
            ::closedir(d);
        }
        Appendf(out, "rss %ld MiB (hwm %ld, swap %ld), threads %ld, fds %ld", rss / 1024, hwm / 1024, swap / 1024, threads, fds - 3);
        // glibc heap: arena = bytes obtained with brk/arena mmaps, in use = live allocations, free = held back by malloc (malloc_trim returns it),
        // mmapped = large blocks served by mmap directly
        const struct mallinfo2 mi = ::mallinfo2();
        Appendf(out, "; malloc arena %.0f MiB (in use %.0f, free %.0f), mmapped %.0f MiB", static_cast<double>(mi.arena) / 1048576.0,
                static_cast<double>(mi.uordblks) / 1048576.0, static_cast<double>(mi.fordblks) / 1048576.0,
                static_cast<double>(mi.hblkhd) / 1048576.0);
    }
    Context* ctx = Runtime::Get().Ctx();
    if (!ctx) {
        return out + "; no Vulkan context";
    }
    Runtime& rt = Runtime::Get();
    // Vulkan memory (VMA)
    {
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
        vmaGetHeapBudgets(ctx->allocator, budgets);
        for (u32 i = 0; i < ctx->memory_properties.memoryHeapCount; ++i) {
            Appendf(out, "; vma heap%u %llu allocs / %.1f MiB (blocks %.1f MiB, driver usage %.1f MiB)", i,
                    static_cast<unsigned long long>(budgets[i].statistics.allocationCount),
                    static_cast<double>(budgets[i].statistics.allocationBytes) / 1048576.0,
                    static_cast<double>(budgets[i].statistics.blockBytes) / 1048576.0, static_cast<double>(budgets[i].usage) / 1048576.0);
        }
    }
    // NVN objects: live (created/destroyed)
    const auto table = [&](const char* name, auto& t) {
        Appendf(out, " %s %zu(+%llu/-%llu)", name, t.Size(), static_cast<unsigned long long>(t.Created()),
                static_cast<unsigned long long>(t.Destroyed()));
    };
    out += "; objects:";
    table("pools", rt.pools);
    table("buffers", rt.buffers);
    table("textures", rt.textures);
    table("samplers", rt.samplers);
    table("texpools", rt.texture_pools);
    table("samplerpools", rt.sampler_pools);
    table("programs", rt.programs);
    table("syncs", rt.syncs);
    table("events", rt.events);
    table("cmdbufs", rt.cmdbufs);
    Appendf(out, " cmdhandles %zu", rt.CommandHandleCount());
    {
        u64 bytes = 0, host_bytes = 0;
        rt.pools.ForEach([&](u64, MemoryPool& p) {
            bytes += p.size;
            host_bytes += p.host_ptr ? p.size : 0;
        });
        Appendf(out, "; pool bytes %.1f MiB (guest-visible %.1f MiB)", static_cast<double>(bytes) / 1048576.0,
                static_cast<double>(host_bytes) / 1048576.0);
    }
    const Context::QueueSizes q = ctx->GetQueueSizes();
    if (q.inflight_cmds != ~std::size_t{0}) {
        Appendf(out, "; queues: garbage %zu, host-ops %zu, cmdbufs in flight %zu free %zu", q.garbage, q.host_ops, q.inflight_cmds, q.free_cmds);
    } else {
        Appendf(out, "; queues: garbage %zu, host-ops %zu", q.garbage, q.host_ops);
    }
    Appendf(out, "; timeline %llu/%llu", static_cast<unsigned long long>(ctx->CompletedValue()),
            static_cast<unsigned long long>(ctx->LastSubmittedValue()));
    if (Shaders::ProgramDevice* dev = Shaders::GetShaderProgramBackend().Device(*ctx)) {
        const std::string ring = dev->ring.DiagReport();
        const std::size_t pos = ring.find("segments");
        const std::size_t w = ring.find(" wraps,");
        if (pos != std::string::npos && w != std::string::npos) {
            Appendf(out, "; descriptor ring: %s", ring.substr(ring.find(", ", 0) + 2, std::min<std::size_t>(ring.size(), 160)).c_str());
            while (!out.empty() && out.back() == '\n') {
                out.pop_back();
            }
        }
    }
    if (auto manager = Shaders::GetShaderProgramBackend().Manager(*ctx)) {
        const Shaders::ShaderManagerStats s = manager->Stats();
        Appendf(out, "; shaders: %llu blobs, %llu variants, %llu queued, %llu failed", static_cast<unsigned long long>(s.blobs),
                static_cast<unsigned long long>(s.variants), static_cast<unsigned long long>(s.queued), static_cast<unsigned long long>(s.failed));
    }
    if (auto* backing = static_cast<Tex::NvnTextureBacking*>(rt.owned_texture_backing.get())) {
        const auto s = backing->GetStats();
        Appendf(out, "; texture backing: %llu textures, %llu pools", static_cast<unsigned long long>(s.textures_tracked),
                static_cast<unsigned long long>(s.pools_tracked));
    }
    return out;
}

std::string Dump(const char* reason, std::string* path_out) {
    std::scoped_lock lock{g_dump_mutex};
    const Config& cfg = GetConfig();
    const u64 now = NowNs();
    std::string out = HeaderReport(reason, now);
    const auto add = [&](const char* title, const std::string& text) {
        Appendf(out, "\n===== %s =====\n", title);
        out += text;
        if (!text.empty() && text.back() != '\n') {
            out += '\n';
        }
    };
    add("NVN calls per guest core (lock-free ring, last 64)", CallsReport(now));
    add("backend waits in progress", BlockReport(now));
    add("Vulkan context / executor", RunGuarded("context", ContextReport, 3000));
    add("swapchain / present", RunGuarded("windows", WindowsReport, 3000));
    add("descriptor ring", RunGuarded("descriptor ring", DescriptorRingReport, 3000));
    add("shader manager", RunGuarded("shaders", ShaderReport, 3000));
    add("texture backing", RunGuarded("texture backing", TextureBackingReport, 3000));
    std::vector<std::pair<std::string, std::function<std::string()>>> sections;
    {
        std::scoped_lock sl{g_sections_mutex};
        sections = g_sections;
    }
    for (auto& [name, fn] : sections) {
        add(name.c_str(), RunGuarded(name, fn, 6000));
    }
    add("host threads (signal-captured stacks)", ThreadStacks());
    add("background file writers", Io::FormatWriterStats(Io::AllWriterStats()));

    // File + log. The file is written by the diagnostics writer: a stall caused by a stuck disk must still be reported (the log line
    // comes first), and the watchdog never joins the stall.
    const int n = g_dump_count.fetch_add(1) + 1;
    std::string path = cfg.dir + "/watchdog_" + std::to_string(::getpid()) + "_" + std::to_string(n) + ".txt";
    if (!Io::WriteFileAsync(Io::DiagWriter(), path, out, /*make_dirs=*/true)) {
        path.clear();
    }
    NVNVK_LOG_ERROR("WATCHDOG: %s -- full diagnosis (%zu bytes) in %s", reason, out.size(),
                    path.empty() ? "(not written: the file writer's queue is full)" : path.c_str());
    // Headline lines in the log itself: the calls still running, the waits, the timeline.
    {
        std::string head = HeaderReport(reason, now) + "\n";
        head += BlockReport(now);
        std::size_t pos = 0;
        while (pos < head.size()) {
            const std::size_t nl = head.find('\n', pos);
            const std::string line = head.substr(pos, (nl == std::string::npos ? head.size() : nl) - pos);
            if (!line.empty()) {
                NVNVK_LOG_ERROR("WATCHDOG: %s", line.c_str());
            }
            if (nl == std::string::npos) {
                break;
            }
            pos = nl + 1;
        }
        std::string running;
        for (unsigned core = 0; core < kMaxCores; ++core) {
            const u64 head_idx = g_rings[core].head.load(std::memory_order_acquire);
            if (head_idx == 0) {
                continue;
            }
            const CallEntry& e = g_rings[core].entries[(head_idx - 1) % kCallRingSize];
            const char* name = e.name.load(std::memory_order_relaxed);
            const u64 en = e.end_ns.load(std::memory_order_relaxed);
            const u64 b = e.begin_ns.load(std::memory_order_relaxed);
            NVNVK_LOG_ERROR("WATCHDOG: core %u: last NVN call %s (%#llx, %#llx) lr=%#llx %s%.3f s ago", core, name ? name : "?",
                            static_cast<unsigned long long>(e.args[0].load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(e.args[1].load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(e.lr.load(std::memory_order_relaxed)), en == 0 ? "STILL RUNNING, started " : "finished/started ",
                            Sec(now, en ? en : b));
        }
        if (Context* ctx = Runtime::Get().Ctx()) {
            NVNVK_LOG_ERROR("WATCHDOG: timeline last submitted %llu, completed %llu",
                            static_cast<unsigned long long>(ctx->LastSubmittedValue()),
                            static_cast<unsigned long long>(ctx->CompletedValue()));
        }
        for (const Io::WriterStats& w : Io::AllWriterStats()) {
            if (w.running_ms > 1000.0 || w.dropped != 0) {
                NVNVK_LOG_ERROR("WATCHDOG: background writer %s: current write running for %.0f ms, %llu queued, %llu dropped (slow disk; "
                                "no game or render thread waits for it)",
                                w.name.c_str(), w.running_ms, static_cast<unsigned long long>(w.pending_ops),
                                static_cast<unsigned long long>(w.dropped));
            }
        }
    }
    if (!path.empty()) {
        if (Context* ctx = Runtime::Get().Ctx()) {
            (void)ctx->MemoryReport((path + ".vma.json").c_str()); // vmaBuildStatsString: every live allocation (leak hunting)
        }
    }
    if (cfg.gdb && !path.empty()) {
        RunGdb(path + ".gdb.txt");
        NVNVK_LOG_ERROR("WATCHDOG: gdb stacks in %s.gdb.txt", path.c_str());
    }
    if (path_out) {
        *path_out = path;
    }
    return out;
}

// ---- the thread -------------------------------------------------------------------------------------------------------

namespace {

std::thread g_thread;
std::atomic<bool> g_stop{false};
std::mutex g_stop_mutex;
std::condition_variable g_stop_cv;
std::atomic<bool> g_started{false};

/// Monotonic "the game did something new" stamp: objects it created so far (not command buffers: the render loop makes those every frame).
u64 GameProgressStamp() { return Runtime::Get().ObjectCreations(); }

void Loop() {
    const Config& cfg = GetConfig();
    u64 last_presents = TotalPresentCount();
    u64 last_change_ns = NowNs();
    u64 last_progress = GameProgressStamp();
    u64 last_progress_ns = last_change_ns;
    bool progress_dumped = false;
    int progress_episodes = 0;
    u64 dumped_at_ns = 0;
    int dumps_this_episode = 0;
    int episodes = 0;
    while (!g_stop.load()) {
        {
            std::unique_lock lock{g_stop_mutex};
            g_stop_cv.wait_for(lock, std::chrono::milliseconds(250), [] { return g_stop.load(); });
        }
        if (g_stop.load()) {
            break;
        }
        const u64 now = NowNs();
        if (!cfg.trigger.empty() && ::access(cfg.trigger.c_str(), F_OK) == 0) {
            ::unlink(cfg.trigger.c_str());
            Dump("trigger file");
            continue;
        }
        const u64 presents = TotalPresentCount();
        if (cfg.progress_s > 0.0 && g_first_call_ns.load() != 0) {
            const u64 progress = GameProgressStamp();
            if (progress != last_progress) {
                last_progress = progress;
                last_progress_ns = now;
                progress_dumped = false;
            } else if (!progress_dumped && progress_episodes < 4 && presents != 0 &&
                       static_cast<double>(now - last_progress_ns) / 1e9 >= cfg.progress_s) {
                bool paused = false;
                {
                    std::function<bool()> sup;
                    {
                        std::scoped_lock lock{g_sections_mutex};
                        sup = g_suppress;
                    }
                    paused = sup && sup();
                }
                if (paused) {
                    last_progress_ns = now;
                } else {
                    progress_dumped = true;
                    ++progress_episodes;
                    char reason[200];
                    std::snprintf(reason, sizeof(reason),
                                  "game not progressing: no NVN object created for %.0f s while %llu presents went by (an idle menu does this too)",
                                  static_cast<double>(now - last_progress_ns) / 1e9, static_cast<unsigned long long>(presents));
                    Dump(reason);
                }
            }
        }
        if (presents != last_presents) {
            if (dumps_this_episode > 0) {
                NVNVK_LOG_WARN("WATCHDOG: presents resumed after %.1f s", static_cast<double>(now - last_change_ns) / 1e9);
            }
            last_presents = presents;
            last_change_ns = now;
            dumps_this_episode = 0;
            continue;
        }
        const u64 first = g_first_call_ns.load();
        if (first == 0) {
            last_change_ns = now; // the game has not called NVN yet
            continue;
        }
        bool suppressed = false;
        {
            std::function<bool()> s;
            {
                std::scoped_lock lock{g_sections_mutex};
                s = g_suppress;
            }
            if (s) {
                try {
                    suppressed = s();
                } catch (...) {
                }
            }
        }
        if (suppressed) {
            last_change_ns = now;
            continue;
        }
        // Before the first present the game may be compiling shaders / loading for a long time: wait longer.
        const double threshold = presents == 0 ? std::max(cfg.stall_s, 90.0) : cfg.stall_s;
        const double stalled = static_cast<double>(now - last_change_ns) / 1e9;
        const bool first_dump = dumps_this_episode == 0 && stalled >= threshold;
        const bool repeat_dump = dumps_this_episode == 1 && static_cast<double>(now - dumped_at_ns) / 1e9 >= 60.0;
        if ((first_dump || repeat_dump) && episodes < 8) {
            char reason[160];
            std::snprintf(reason, sizeof(reason), "no present for %.1f s (%llu presents total)%s", stalled,
                          static_cast<unsigned long long>(presents), repeat_dump ? " [second dump of the same stall]" : "");
            if (first_dump) {
                ++episodes;
            }
            Dump(reason);
            dumped_at_ns = NowNs();
            ++dumps_this_episode;
        }
    }
}

} // namespace

void Start() {
    if (!GetConfig().enabled || g_started.exchange(true)) {
        return;
    }
    g_stop.store(false);
    InstallStackHandler();
    g_thread = std::thread{Loop};
    NVNVK_LOG_INFO("watchdog: stall threshold %.1f s, dumps to %s", GetConfig().stall_s, GetConfig().dir.c_str());
}

void Stop() {
    if (!g_started.exchange(false)) {
        return;
    }
    g_stop.store(true);
    g_stop_cv.notify_all();
    if (g_thread.joinable()) {
        // A dump in progress is bounded (sections 3-6 s, stacks 2.5 s, gdb 2 min): never hang the shutdown on it.
        std::unique_lock lock{g_dump_mutex, std::defer_lock};
        const auto deadline = Clock::now() + std::chrono::seconds(10);
        while (!lock.try_lock()) {
            if (Clock::now() > deadline) {
                g_thread.detach();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        lock.unlock();
        g_thread.join();
    }
}

} // namespace NvnVk::Watchdog
