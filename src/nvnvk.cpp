// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The public entry points of the library (include/nvnvk/nvnvk.h): initialisation, the per-call hot path with its bookkeeping,
// shutdown, the run report / summary, the statistics threads and the synthetic pacing test. Everything that touches the host's
// own types (guest memory implementation, thunks, window system) lives in the host; see docs/hosting.md.

#include "nvn_vk_env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "catalog/nvn_dispatch.h"
#include "nvn_vk_async_writer.h"
#include "nvn_vk_api.h"
#include "nvn_vk_builder_state.h"
#include "nvn_vk_canary.h"
#include "nvn_vk_firstuse.h"
#include "nvn_vk_guest_memory.h"
#include "nvn_vk_log.h"
#include "nvn_vk_pace_test.h"
#include "nvn_vk_rwlock.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_sampler_prof.h"
#include "nvn_vk_telemetry.h"
#include "nvn_vk_watchdog.h"
#include "nvnvk/diag/crit_trace.h"
#include "nvnvk/diag/hitch_log.h"
#include "nvnvk/nvnvk.h"
#include "program/shader_cache.h"
#include "texture/backing/texture_backing_nvn.h"
#include "texture/guest_write_registry.h"
#include "texture/write_tracker.h"
#include "window_surface.h"

namespace NvnVk {

std::string CallContext::ReadCString(std::uint64_t addr, std::size_t max_length) {
    std::string out;
    for (std::size_t i = 0; i < max_length; ++i) {
        const std::uint8_t* const p = GuestPtr(addr + i, 1);
        if (!p || *p == 0) {
            break;
        }
        out.push_back(static_cast<char>(*p));
    }
    return out;
}

const char* VersionString() {
    return "0.4.1";
}

namespace {

template <typename... Args>
void LogAt(LogLevel level, fmt::format_string<Args...> format, Args&&... args) {
    const std::string line = fmt::format(format, std::forward<Args>(args)...);
    Log(level, "%s", line.c_str());
}
#define LOG_I(...) ::NvnVk::LogAt(::NvnVk::LogLevel::Info, __VA_ARGS__)
#define LOG_W(...) ::NvnVk::LogAt(::NvnVk::LogLevel::Warning, __VA_ARGS__)
#define LOG_E(...) ::NvnVk::LogAt(::NvnVk::LogLevel::Error, __VA_ARGS__)

std::atomic<Host*> g_host{nullptr};
Config g_config;
std::atomic<bool> g_shutdown{false};
std::atomic<bool> g_installed{false};
std::chrono::steady_clock::time_point g_t0;

Host& H() {
    return *g_host.load(std::memory_order_acquire);
}

// ---- call bookkeeping ---------------------------------------------------------------------------------------------
/// Call counter bumped by every guest core on every NVN call: one cache line per core (a single shared atomic made the three
/// RenderWorkers bounce its line on each call), summed on load. NVNVK_REC_FAST=0 puts every core on shard 0.
class ShardedCounter {
public:
    void Add(std::size_t core) {
        shards_[RecFastPath() && core < kShards ? core : 0].n.fetch_add(1, std::memory_order_relaxed);
    }
    [[nodiscard]] u64 load() const {
        u64 total = 0;
        for (const Shard& s : shards_) {
            total += s.n.load(std::memory_order_relaxed);
        }
        return total;
    }

private:
    static constexpr std::size_t kShards = 8;
    struct alignas(64) Shard {
        std::atomic<u64> n{0};
    };
    Shard shards_[kShards];
};

/// Per NVN function: calls, first-call order, optional profiling (all lazily relevant, constant-initialised).
struct ApiStat {
    ShardedCounter calls;
    std::atomic<bool> seen{false}; ///< first call of this name happened (first_seq claimed)
    std::atomic<u64> first_seq{~u64{0}};
    std::atomic<u64> ns{0}; ///< NVNVK_CALL_PROFILE=1: time inside the handler
    u16 timeline_id{0};     ///< NVNVK_TIMELINE
    u16 crit_id{0};         ///< NVNVK_WAITLOG (nvnvk/diag/crit_trace.h)
    bool crit_mark{false};  ///< frame-level calls that get a Mark record (present / acquire / submit / fence / sync wait)
    Timeline::Delay delay;  ///< NVNVK_DELAY
};

struct Uncataloged {
    std::string name;
    ShardedCounter calls;
    std::atomic<bool> seen{false};
    std::atomic<u64> first_seq{~u64{0}};
};

std::array<ApiStat, kNvnApiCount> g_stats;
const NvnApiInfo* g_catalog = nullptr;
std::atomic<u64> g_first_seq{0};
ShardedCounter g_total_calls;
std::atomic<u64> g_unknown_calls{0};
bool g_call_profile = false;
bool g_timeline_on = false;
std::mutex g_unc_mutex;
std::map<std::string, std::unique_ptr<Uncataloged>> g_unc;

// nvnDeviceGetInteger(device, which, int* out): distinct (which -> value) pairs, for the report.
std::mutex g_getint_mutex;
std::map<u32, u32> g_getint;

std::string g_report_path;
u64 g_trace_budget = 0; // NVNVK_NATIVE_TRACE_CALLS: write the first N calls (registers + x0 result) to
                        // NVNVK_NATIVE_TRACE_FILE (the host's log may drop lines under dense bursts)
std::atomic<u64> g_trace_used{0};
std::string g_trace_only; // NVNVK_NATIVE_TRACE_ONLY=<name,name,...>: ",name,name," (only these functions are traced and counted against the budget)
std::mutex g_trace_mutex;
Io::AsyncFile g_trace_file; ///< NVNVK_NATIVE_TRACE_CALLS: written on the diagnostics writer (the calls run on guest threads)

// ---- host-side guest memory writes -----------------------------------------------------------------------------
// HLE services (file reads into the game's pools), kernel copies and recompiler hooks write guest memory through the host's own
// memory path, i.e. through the physical backing mapping: the mprotect-based CPU-write tracker of the texture backing, which protects
// the guest's own mapping, never sees them. The host reports them (OnHostWrite / OnRemap) and the registry forwards them as
// MarkDirty / NotifyRemap to the tracker. NVNVK_HOST_WRITE_HOOK=0 disables the hook (measurement/debug).
std::atomic<bool> g_host_write_hook{true};
u64 g_host_write_log_min = ~u64{0};
std::atomic<u32> g_host_write_log_budget{0};
double g_selftest_at = 0.0;
bool g_selftest_done = false;

/// Write tracking setup:
///   NVNVK_HOST_WRITE_HOOK=0          ignore OnHostWrite/OnRemap (HLE writes stay invisible)
///   NVNVK_WT_HOT=off | F,S,C         hot-page demotion: F faults per frame or S consecutive frames with a fault (0 = off),
///                                    promotion after C quiet frames; default "4,0,8"
void ConfigureWriteTracking() {
    if (const char* st = GetEnv("NVNVK_HOST_WRITE_SELFTEST"); st && *st) {
        g_selftest_at = std::strtod(st, nullptr);
    }
    if (const char* n = GetEnv("NVNVK_HOST_WRITE_LOG"); n && *n) {
        g_host_write_log_min = std::strtoull(n, nullptr, 0);
    }
    const char* hook = GetEnv("NVNVK_HOST_WRITE_HOOK");
    if (hook && std::string_view{hook} == "0") {
        g_host_write_hook.store(false);
        LOG_W("NVN native: NVNVK_HOST_WRITE_HOOK=0: host-side guest writes are NOT forwarded to the texture write tracker");
    }
    unsigned f = 4, s = 0, c = 8;
    if (const char* hot = GetEnv("NVNVK_WT_HOT"); hot && *hot) {
        if (std::string_view{hot} == "off") {
            f = 0;
            s = 0;
        } else if (std::sscanf(hot, "%u,%u,%u", &f, &s, &c) < 2) {
            LOG_E("NVN native: NVNVK_WT_HOT='{}' not understood (expected off or F,S,C)", hot);
            f = 4;
            s = 0;
            c = 8;
        }
    }
    Tex::WriteTracker::SetHotPolicy(f, s, c);
    LOG_I("NVN native: hot-page policy: {} faults/frame, {} consecutive frames, cool {} frames (0 = off)", f, s, c);
}

/// NVNVK_HOST_WRITE_SELFTEST=<seconds after start>: proves inside the running game that a write through the host's own write path
/// (what the HLE file service does) into the storage of a live texture reaches the tracker: a clean CPU-written texture gets the
/// first 64 bytes of its storage rewritten with their own content through Host::HostWriteBlock (rendering is unaffected); the hook
/// must count it and the texture backing must then have work for that texture (the same page written through the guest's own
/// mapping would have faulted, a write through the backing mapping alone is invisible: the "before" state of this fix).
/// Returns true when finished (pass or fail), false to retry later.
bool RunHostWriteSelfTest() {
    auto* backing = static_cast<Tex::NvnTextureBacking*>(Runtime::Get().owned_texture_backing.get());
    if (!backing) {
        return false;
    }
    for (int attempt = 0; attempt < 8; ++attempt) {
        u64 addr = 0, size = 0;
        if (!backing->SelfTestPick(addr, size)) {
            if (attempt == 0) {
                LOG_I("NVN native: host-write self-test: no clean CPU-written texture yet, retrying");
            }
            return false;
        }
        std::array<u8, 64> bytes{};
        if (!Mem().ReadBlock(addr, bytes.data(), bytes.size())) {
            continue;
        }
        const auto before = Tex::GuestWriteRegistry::Instance().GetStats();
        const bool write_ok = H().HostWriteBlock(addr, bytes.data(), bytes.size());
        const bool needs_work = backing->SelfTestNeedsWork();
        const auto after = Tex::GuestWriteRegistry::Instance().GetStats();
        if (write_ok && needs_work && after.host_writes_hit > before.host_writes_hit) {
            LOG_I("NVN native: host-write self-test PASSED: a host write of 64 bytes at {:#x} into a texture of {:#x} bytes "
                  "was counted by the hook ({} -> {} hits, {} -> {} pages dirtied) and the texture backing has work for it",
                  addr, size, before.host_writes_hit, after.host_writes_hit, before.host_write_pages, after.host_write_pages);
            return true;
        }
        LOG_W("NVN native: host-write self-test attempt {}: write ok {}, texture needs work {}, hits {} -> {}", attempt, write_ok,
              needs_work, before.host_writes_hit, after.host_writes_hit);
    }
    LOG_E("NVN native: host-write self-test FAILED (8 attempts)");
    return true;
}

std::string WriteTrackingSummary() {
    const auto wt = Tex::WriteTracker::Instance().GetStats();
    const auto gw = Tex::GuestWriteRegistry::Instance().GetStats();
    return fmt::format(
        "write tracking: faults {} ({} spurious, {} chained), re-arm mprotects {} ({} pages), polls {} ({} dirty), "
        "mark-dirty pages {}, ranges {} ({} pages), degraded {}; host writes scanned {} hit {} ({} pages dirtied via hook), "
        "remaps {} (hit {}: {} pages detached, {} reattached), alias maps {}; hot pages now {} (demoted {}, promoted {}, "
        "hashed {}, changed {}); watch bits set {} pages, pages opened by host writes {}; epoch {}",
        wt.faults, wt.spurious_faults, wt.chained_faults, wt.rearm_mprotects, wt.pages_rearmed, wt.polls, wt.polls_dirty,
        wt.mark_dirty_pages, wt.registered_ranges, wt.registered_pages, wt.degraded_ranges, gw.host_writes_scanned,
        gw.host_writes_hit, gw.host_write_pages, gw.remaps, gw.remaps_hit, wt.pages_detached, wt.pages_reattached,
        gw.alias_maps, wt.hot_pages, wt.hot_demotions, wt.hot_promotions, wt.hot_hash_pages, wt.hot_hash_changed,
        wt.watch_sets, wt.host_opens, wt.epoch);
}

// ---- log ----------------------------------------------------------------------------------------------------
void HostLogSink(LogLevel level, const char* message) {
    if (Host* const host = g_host.load(std::memory_order_acquire)) {
        host->Log(level, message);
    }
}

// ---- presentation policy (see docs/pacing.md) -----------------------------------------------------------------
/// NVNVK_PRESENT=fifo|relaxed|mailbox|immediate|unlimited|game|auto. `auto` (default) = what the host says.
std::optional<PresentPolicy> PresentPolicyFromEnv() {
    const char* env = GetEnv("NVNVK_PRESENT");
    if (!env || !*env) {
        return std::nullopt;
    }
    const std::string_view v{env};
    if (v == "fifo") return PresentPolicy::Fifo;
    if (v == "relaxed" || v == "fifo_relaxed") return PresentPolicy::FifoRelaxed;
    if (v == "mailbox") return PresentPolicy::Mailbox;
    if (v == "immediate") return PresentPolicy::Immediate;
    if (v == "unlimited") return PresentPolicy::Unlimited;
    if (v == "game") return PresentPolicy::Game;
    if (v != "auto") {
        LOG_E("NVN native: NVNVK_PRESENT='{}' is not fifo|relaxed|mailbox|immediate|unlimited|game|auto; using auto", v);
    }
    return std::nullopt;
}

/// NVNVK_PRESENT=unlimited, optionally only NVNVK_UNLIMITED_AFTER_S seconds after the first present-policy query (the game's boot
/// needs the paced acquire: an unlimited boot fails in ~50 % of the runs; this is for measurement runs).
bool UnlimitedActive() {
    static const bool env_unlimited = PresentPolicyFromEnv() == PresentPolicy::Unlimited;
    if (!env_unlimited) {
        return false;
    }
    static const double after_s = [] {
        const char* v = GetEnv("NVNVK_UNLIMITED_AFTER_S");
        return v && *v ? std::atof(v) : 0.0;
    }();
    static const auto t0 = std::chrono::steady_clock::now();
    return after_s <= 0.0 || std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= after_s;
}

/// The host's frame limiter; NVNVK_PRESENT=unlimited switches it off.
bool FrameLimitActive() {
    if (UnlimitedActive()) {
        return false;
    }
    return H().FrameLimitActive();
}

PresentPolicy CurrentPresentPolicy() {
    static const std::optional<PresentPolicy> env = PresentPolicyFromEnv();
    if (env && (*env != PresentPolicy::Unlimited || UnlimitedActive())) {
        return *env;
    }
    if (!FrameLimitActive()) {
        return PresentPolicy::Unlimited;
    }
    return H().GetPresentPolicy();
}

std::atomic<double> g_display_refresh_hint{0.0};

/// NVNVK_REFRESH_HZ overrides the window system's value (tests, VRR panels reporting their maximum).
double DisplayRefreshHz() {
    static const double env = [] {
        const char* v = GetEnv("NVNVK_REFRESH_HZ");
        return v && *v ? std::atof(v) : 0.0;
    }();
    if (env > 0.0) {
        return env;
    }
    const double hint = g_display_refresh_hint.load(std::memory_order_relaxed);
    return hint > 0.0 ? hint : H().DisplayRefreshHz();
}

ContextCreateInfo MakeContextInfo(const Config& config, Host& host) {
    ContextCreateInfo info;
    WindowInfo window;
    const bool has_window = host.GetWindowInfo(window);
    info.instance_extensions = WsiInstanceExtensions(has_window ? window.type : WindowInfo::Type::Headless);
    info.create_surface = [](VkInstance instance, u64 native_window) {
        return H().CreateSurface(instance, vkGetInstanceProcAddr, native_window);
    };
    info.present_policy = &CurrentPresentPolicy;
    info.frame_limit = &FrameLimitActive;
    info.window_layout = [](WindowLayout& out) { return H().GetWindowLayout(out); };
    info.frame_displayed = [] { H().OnFrameDisplayed(); };
    info.display_refresh_hz = &DisplayRefreshHz;
    info.create_nvrm_mem_handle = [](u64 address, u64 size) { return H().CreateNvRmMemHandle(address, size); };
    info.free_nvrm_mem_handle = [](u32 handle) { H().FreeNvRmMemHandle(handle); };
    info.defer_guest_sleep = [](u64 ns) { return H().DeferGuestSleep(ns); };
    info.defer_guest_retry = [](u64 ns) { return H().DeferGuestRetry(ns); };
    info.guest_thread_id = [] { return H().CurrentGuestThreadId(); };
    info.preferred_device_index = config.preferred_device_index;
    info.preferred_device_name = config.preferred_device_name;
    info.enable_validation = config.enable_validation;
    info.get_instance_proc_addr = config.vulkan_get_instance_proc_addr;
    return info;
}

// ---- report -------------------------------------------------------------------------------------------------
struct CalledEntry {
    std::string name;
    u64 calls;
    u64 first_seq;
    u64 ns;
    bool cataloged;
};

std::vector<CalledEntry> CalledFunctions() {
    std::vector<CalledEntry> out;
    for (std::size_t i = 0; i < kNvnApiCount; ++i) {
        const ApiStat& t = g_stats[i];
        if (const u64 calls = t.calls.load(); calls != 0) {
            out.push_back({std::string{g_catalog[i].name}, calls, t.first_seq.load(), t.ns.load(), true});
        }
    }
    std::scoped_lock lock{g_unc_mutex};
    for (const auto& [name, u] : g_unc) {
        if (const u64 calls = u->calls.load(); calls != 0) {
            out.push_back({name, calls, u->first_seq.load(), 0, false});
        }
    }
    return out;
}

std::string BuildReportImpl(const char* title) {
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count();
    std::string out = fmt::format("== NVN native report ({}) t={:.1f}s ==\n", title, secs);
    out += fmt::format("hook calls: {}, presents: {}, not-implemented calls: {}, uncataloged calls: {}\n", g_total_calls.load(),
                       TotalPresentCount(), NotImplementedCount(), g_unknown_calls.load());
    if (const std::string memory = Mem().Describe(); !memory.empty()) {
        out += "guest memory: " + memory + "\n";
    }
    out += WriteTrackingSummary() + "\n";
    // NVN functions in order of first call
    std::vector<CalledEntry> called = CalledFunctions();
    std::sort(called.begin(), called.end(), [](const CalledEntry& a, const CalledEntry& b) { return a.first_seq < b.first_seq; });
    out += fmt::format("-- NVN functions called, in order of first call ({}) --\n", called.size());
    for (const CalledEntry& t : called) {
        out += fmt::format("{} x{}{}\n", t.name, t.calls, t.cataloged ? "" : "  [UNCATALOGED]");
    }
    out += "-- not implemented (skipped) in order of first call --\n";
    for (const auto& e : NotImplementedReport()) {
        out += fmt::format("{} x{}\n", e.what, e.calls);
    }
    out += "-- present path --\n" + PresentReport();
    out += "-- NVN call time per guest core / blocking waits (cumulative since start) --\n";
    {
        const auto cores = Watchdog::CoreTimeStats();
        for (std::size_t i = 0; i < cores.size(); ++i) {
            if (cores[i].calls != 0) {
                out += fmt::format("core {}: {} NVN calls, {:.1f} ms inside NVN calls (waits included)\n", i, cores[i].calls,
                                   static_cast<double>(cores[i].ns) / 1e6);
            }
        }
        for (const auto& b : Watchdog::BlockTimeStats()) {
            out += fmt::format("blocked in '{}': {} times, {:.1f} ms\n", b.what, b.count, static_cast<double>(b.ns) / 1e6);
        }
        out += fmt::format("nvnSyncWait: {} calls continued after a guest kernel sleep (Host::DeferGuestRetry)\n",
                           SyncGuestWaitRetries());
        if (const auto l = SyncGuestWaitLateness(); l.count != 0) {
            out += fmt::format("nvnSyncWait guest kernel sleeps: resumed late by {:.3f} ms on average, > 1 ms {} times, > 4 ms {} times, "
                               "max {:.1f} ms\n",
                               static_cast<double>(l.sum_ns) / 1e6 / static_cast<double>(l.count), l.over1, l.over4,
                               static_cast<double>(l.max_ns) / 1e6);
        }
        out += fmt::format("guest kernel sleeps: {} holds (a guest thread resumed late too often: its waits stayed on the host "
                           "for a while, GuestWait::Policy)\n",
                           GuestWait::ActivePolicy().Holds());
    }
    if (g_call_profile) {
        std::vector<CalledEntry> by_time;
        for (CalledEntry& e : called) {
            if (e.ns != 0) {
                by_time.push_back(std::move(e));
            }
        }
        std::sort(by_time.begin(), by_time.end(), [](const CalledEntry& a, const CalledEntry& b) { return a.ns > b.ns; });
        out += "-- NVN handler time per function (NVNVK_CALL_PROFILE, cumulative, waits included) --\n";
        for (std::size_t i = 0; i < by_time.size() && i < 40; ++i) {
            const CalledEntry& t = by_time[i];
            out += fmt::format("{:9.1f} ms  {:9} calls  {:8.0f} ns/call  {}\n", static_cast<double>(t.ns) / 1e6, t.calls,
                               static_cast<double>(t.ns) / static_cast<double>(std::max<u64>(t.calls, 1)), t.name);
        }
    }
    out += "-- draw path / performance / texture backing --\n" + StatsReport();
    out += "-- nvnDeviceGetInteger answers (enum -> value) --\n";
    {
        std::scoped_lock lock{g_getint_mutex};
        for (const auto& [which, value] : g_getint) {
            out += fmt::format("{} -> {}\n", which, value);
        }
    }
    return out;
}

void WriteReportFile(const char* title) {
    if (g_report_path.empty()) {
        return;
    }
    Io::WriteFileAsync(Io::DiagWriter(), g_report_path, BuildReportImpl(title));
}

// ---- end-of-run summary for users (always on) -----------------------------------------------------------------
// <cache dir>/last_run_summary.txt: what a user can attach to a bug report without --debug: the GPU, the draw/problem counters, shader
// translation failures, the write tracker state, the top draw resource problems, the Error-line categories with their counts (Error
// lines are rate limited, the counts are not). Rewritten every 5 s and at exit; the previous run's file is kept as
// previous_run_summary.txt. NVNVK_SUMMARY=<path> (or Config::summary_path) redirects it, =0 disables it.
std::string g_summary_path;

std::string BuildSummaryImpl(const char* title) {
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count();
    const u64 presents = TotalPresentCount();
    std::string out = fmt::format("== NVN native run summary ({}) t={:.0f}s, {} presents (avg {:.1f} fps) ==\n", title, secs, presents,
                                  static_cast<double>(presents) / std::max(secs, 1.0));
    out += "(rewritten every 5 s and at exit; the previous run is previous_run_summary.txt next to this file)\n";
    out += SummaryReport();
    out += fmt::format("hook calls {}, NOT-IMPLEMENTED calls {}, uncataloged calls {}\n", g_total_calls.load(), NotImplementedCount(),
                       g_unknown_calls.load());
    for (const auto& e : NotImplementedReport()) {
        out += fmt::format("  not implemented (skipped): {} x{}\n", e.what, e.calls);
    }
    out += fmt::format("Error log lines: {} ({} suppressed by the 20/s limit); the 10 most frequent categories:\n", ErrorLineCount(),
                       SuppressedErrorCount());
    const auto cats = ErrorCategories();
    for (std::size_t i = 0; i < cats.size() && i < 10; ++i) {
        out += fmt::format("  {:9} x ({} suppressed): {}\n", cats[i].count, cats[i].suppressed, cats[i].example.substr(0, 240));
    }
    out += "background file writers (no game or render thread writes to disk; a full queue drops instead of waiting):\n";
    for (const auto& w : Io::AllWriterStats()) {
        out += "  " + Io::FormatWriterStats({w});
    }
    return out;
}

/// The summary is rewritten every 5 s: on the diagnostics writer (temp file + rename there), a rewrite still queued is replaced.
void WriteSummaryText(const std::string& text) {
    if (g_summary_path.empty()) {
        return;
    }
    Io::WriteFileAsync(Io::DiagWriter(), g_summary_path, text);
}

void WriteSummaryFile(const char* title) {
    if (!g_summary_path.empty()) {
        WriteSummaryText(BuildSummaryImpl(title));
    }
}

std::thread g_stats_thread;
std::atomic<bool> g_stats_stop{false};
std::thread g_perf_thread;

/// NVNVK_PERF_LOG=<file>: one JSON object per interval (NVNVK_PERF_INTERVAL_MS, default 1000) with the deltas of every performance
/// counter: the data the performance notes (docs/performance.md) are computed from (tools/perf/perf_report.py).
void PerfLogLoop(std::string path) {
    Io::AsyncFile f{Io::DiagWriter(), path, "wb"};
    const char* iv = GetEnv("NVNVK_PERF_INTERVAL_MS");
    const int interval_ms = iv ? std::max(50, std::atoi(iv)) : 1000;
    std::map<std::string, u64> last;
    u64 last_presents = 0;
    auto last_t = std::chrono::steady_clock::now();
    while (!g_stats_stop.load()) {
        for (int waited = 0; waited < interval_ms && !g_stats_stop.load(); waited += 50) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - last_t).count();
        const u64 presents = TotalPresentCount();
        const double wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::string line = fmt::format("{{\"wall\":{:.3f},\"t\":{:.3f},\"dt\":{:.4f},\"presents\":{}", wall,
                                       std::chrono::duration<double>(now - g_t0).count(), dt, presents - last_presents);
        auto put = [&](const std::string& key, u64 value) {
            line += fmt::format(",\"{}\":{}", key, value - last[key]);
            last[key] = value;
        };
        for (const auto& [k, v] : PerfCounterList()) {
            put(k, v);
        }
        const auto cores = Watchdog::CoreTimeStats();
        for (std::size_t i = 0; i < cores.size(); ++i) {
            put(fmt::format("core{}_calls", i), cores[i].calls);
            put(fmt::format("core{}_ns", i), cores[i].ns);
        }
        for (const auto& b : Watchdog::BlockTimeStats()) {
            put(fmt::format("blk[{}]_ns", b.what), b.ns);
            put(fmt::format("blk[{}]_n", b.what), b.count);
        }
        line += "}\n";
        f.Append(std::move(line));
        last_presents = presents;
        last_t = now;
    }
    f.Close();
}
u64 g_stats_ticks = 0;

void StatsLoop() {
    u64 last_presents = 0;
    auto last = std::chrono::steady_clock::now();
    u64 last_ni = 0;
    PerfSnapshot last_snap{};
    Tex::WriteTrackerStats last_wt{};
    while (!g_stats_stop.load()) {
        for (int i = 0; i < 50 && !g_stats_stop.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (g_stats_stop.load()) {
            break;
        }
        Hitch::Scope hitch_loop{"statsloop"};
        const auto now = std::chrono::steady_clock::now();
        const u64 presents = TotalPresentCount();
        const double dt = std::chrono::duration<double>(now - last).count();
        const u64 ni = NotImplementedCount();
        LOG_I("NVN native: {} presents total, {:.1f} fps over the last {:.1f}s, {} hook calls, {} "
              "not-implemented calls ({} new)",
              presents, static_cast<double>(presents - last_presents) / dt, dt, g_total_calls.load(), ni, ni - last_ni);
        {
            // interval statistics: what one frame costs right now (the cumulative report mixes in the loading phase)
            const PerfSnapshot snap = TakePerfSnapshot();
            const double frames = static_cast<double>(std::max<u64>(presents - last_presents, 1));
            LOG_I("NVN native: per frame (last interval): {:.1f} draws ({:.1f} skipped), {:.1f} passes, CPU replay {:.3f} ms, "
                  "submit {:.3f} ms, GPU {:.3f} ms",
                  static_cast<double>(snap.draws - last_snap.draws) / frames,
                  static_cast<double>(snap.draws_skipped - last_snap.draws_skipped) / frames,
                  static_cast<double>(snap.passes - last_snap.passes) / frames,
                  static_cast<double>(snap.record_ns - last_snap.record_ns) / 1e6 / frames,
                  static_cast<double>(snap.submit_ns - last_snap.submit_ns) / 1e6 / frames,
                  static_cast<double>(snap.gpu_ns - last_snap.gpu_ns) / 1e6 / frames);
            last_snap = snap;
            // CPU-write tracking (docs/texture-backing.md): per-second rates over the last interval
            const Tex::WriteTrackerStats wt = Tex::WriteTracker::Instance().GetStats();
            LOG_I("NVN native: write tracker (last {:.1f}s): {:.0f} faults/s ({} spurious), {:.0f} re-arm mprotects/s "
                  "({:.0f} pages/s), {:.0f} polls/s ({:.0f} dirty); {} ranges, {} pages",
                  dt, static_cast<double>(wt.faults - last_wt.faults) / dt, wt.spurious_faults - last_wt.spurious_faults,
                  static_cast<double>(wt.rearm_mprotects - last_wt.rearm_mprotects) / dt,
                  static_cast<double>(wt.pages_rearmed - last_wt.pages_rearmed) / dt,
                  static_cast<double>(wt.polls - last_wt.polls) / dt, static_cast<double>(wt.polls_dirty - last_wt.polls_dirty) / dt,
                  wt.registered_ranges, wt.registered_pages);
            last_wt = wt;
            if (const std::string pacing = PresentReport(); !pacing.empty()) {
                LOG_I("NVN native: {}", pacing);
            }
            const Tex::GuestWriteStats gw = Tex::GuestWriteRegistry::Instance().GetStats();
            LOG_I("NVN native: write hook (cumulative): {} host writes passed the range filter, {} hit tracked pool ranges ({} pages "
                  "dirtied); {} remaps ({} hit), {} alias maps; demoted pages {} (demotions {}, promotions {}, hashes {} "
                  "of which changed {})",
                  gw.host_writes_scanned, gw.host_writes_hit, gw.host_write_pages, gw.remaps, gw.remaps_hit, gw.alias_maps,
                  wt.hot_pages, wt.hot_demotions, wt.hot_promotions, wt.hot_hash_pages, wt.hot_hash_changed);
        }
        last_presents = presents;
        last_ni = ni;
        last = now;
        if (g_selftest_at > 0.0 && !g_selftest_done &&
            std::chrono::duration<double>(now - g_t0).count() >= g_selftest_at) {
            g_selftest_done = RunHostWriteSelfTest();
        }
        Canary::LogSummary(); // no-op unless NVNVK_CANARY=1
        if (++g_stats_ticks % 6 == 1) {
            Hitch::Scope hitch_res{"resource_summary"};
            LOG_I("NVN native: resources: {}", Watchdog::ResourceSummary());
        }
        {
            Hitch::Scope hitch_rep{"report_file"};
            WriteReportFile("periodic");
        }
        {
            Hitch::Scope hitch_sum{"summary_file"};
            WriteSummaryFile("periodic");
        }
    }
}

/// One handler per NVN function (all but the ones the host owns: nvnBootstrapLoader / nvnDeviceGetProcAddress).
void RegisterNvnVkHandlers() {
#include "nvn_vk_register.inc"
}

struct FirstCall {
    std::atomic<bool>& seen;
    std::atomic<u64>& first_seq;
    explicit FirstCall(std::atomic<bool>& s, std::atomic<u64>& f) : seen(s), first_seq(f) {}
    void Note() const {
        if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed)) {
            first_seq.store(g_first_seq.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
        }
    }
};

void RecordGetInteger(CallContext& ctx, const CallInfo& info) {
    const u32 which = static_cast<u32>(info.args[1]);
    const u32* const p = ctx.GuestObject<u32>(info.args[2]);
    const u32 value = p ? *p : 0;
    std::scoped_lock lock{g_getint_mutex};
    g_getint.try_emplace(which, value);
}

} // namespace

// ---- public API -------------------------------------------------------------------------------------------------------
bool Initialize(const Config& config, Host& host) {
    if (g_installed.exchange(true)) {
        return false;
    }
    g_host.store(&host, std::memory_order_release);
    g_config = config;
    g_shutdown.store(false);
    SetEnvOverrides(config.allow_env_overrides);
    if (!config.cache_dir.empty()) {
        SetCacheDir(config.cache_dir);
    }
    g_t0 = std::chrono::steady_clock::now();
    SetLogSink(&HostLogSink);
    FirstUse::Init(); // the cause columns of the telemetry: decided now, once the launcher has set NVNVK_TELEMETRY
    if (!config.report_path.empty()) {
        g_report_path = config.report_path;
    } else if (const char* p = GetEnv("NVNVK_NATIVE_REPORT"); p && *p) {
        g_report_path = p;
    }
    {
        const char* s = config.summary_path.empty() ? GetEnv("NVNVK_SUMMARY") : config.summary_path.c_str();
        if (!(s && std::strcmp(s, "0") == 0)) {
            const std::string dir = CacheDir();
            g_summary_path = s && *s ? std::string{s} : (dir.empty() ? std::string{} : dir + "/last_run_summary.txt");
            if (!g_summary_path.empty()) {
                const std::string prev = g_summary_path.substr(0, g_summary_path.find_last_of('/') + 1) + "previous_run_summary.txt";
                // queued before the first rewrite of the summary (one writer: submission order)
                Io::DiagWriter().Submit([from = g_summary_path, to = prev] { std::rename(from.c_str(), to.c_str()); },
                                        g_summary_path.size() + prev.size());
            }
        }
    }
    if (const char* p = GetEnv("NVNVK_NATIVE_TRACE_CALLS"); p && *p) {
        g_trace_budget = std::strtoull(p, nullptr, 0);
        if (const char* only = GetEnv("NVNVK_NATIVE_TRACE_ONLY"); only && *only) {
            g_trace_only = std::string{","} + only + ",";
        }
        const char* tf = GetEnv("NVNVK_NATIVE_TRACE_FILE");
        g_trace_file = Io::AsyncFile{Io::DiagWriter(), tf && *tf ? std::string{tf} : StatePath("nvn_native_trace.txt"), "wb"};
    }
    g_call_profile = GetEnv("NVNVK_CALL_PROFILE") != nullptr;
    BuilderState::Configure(config.nvn_sdk_version);
    g_timeline_on = Timeline::Enabled();
    g_catalog = GetCatalog().data();
    for (std::size_t i = 0; i < kNvnApiCount; ++i) {
        ApiStat& t = g_stats[i];
        const std::string_view name = g_catalog[i].name;
        t.timeline_id = Timeline::RegisterName(name);
        if (Crit::Enabled()) {
            t.crit_id = Crit::NameStr(std::string{name});
            t.crit_mark = name == "nvnQueuePresentTexture" || name == "nvnWindowAcquireTexture" || name == "nvnQueueSubmitCommands" ||
                          name == "nvnQueueFenceSync" || name == "nvnSyncWait" || name == "nvnQueueWaitSync" || name == "nvnQueueFinish" ||
                          name == "nvnQueueFlush";
        }
        t.delay = Timeline::DelayFor(name);
    }

    RegisterNvnVkHandlers();
    SetGuestMemory(&host.Memory());
    ConfigureWriteTracking();
    // SASS -> SPIR-V -> shader objects, block-linear texture upload / GPU-written tracking (created with the Vulkan context).
    UseDefaultBackends(true);
    ConfigureContext(MakeContextInfo(config, host));

    g_stats_thread = std::thread{StatsLoop};
    if (const char* perf_log = GetEnv("NVNVK_PERF_LOG"); perf_log && *perf_log) {
        g_perf_thread = std::thread{PerfLogLoop, std::string(perf_log)};
    }
    // Stall watchdog (nvn_vk_watchdog.h): enabled by default, NVNVK_WATCHDOG=0 disables, =<seconds> sets the threshold.
    Watchdog::AddSection("write tracker", [] { return WriteTrackingSummary() + "\n"; });
    Watchdog::AddSection("guest threads (kernel view)", [] { return H().DescribeGuest(); });
    Watchdog::SetSuppress([] { return H().IsPaused(); });
    Watchdog::Start();
    return true;
}

void SetApiHandler(NvnApi api, ApiHandler handler) {
    NvnDispatcher::Register(api, handler);
}

void Call(NvnApi api, CallContext& ctx, const CallInfo& info) {
    if (g_shutdown.load(std::memory_order_acquire)) {
        ctx.SetReturn(0);
        return;
    }
    const std::size_t index = static_cast<std::size_t>(api);
    ApiStat& t = g_stats[index];
    SampleProf::StartThisThread(); // NVNVK_SAMPLE_PROF: samples the guest core threads too (default off: one thread_local test)
    g_total_calls.Add(info.core_index);
    const char* const name = g_catalog[index].name.data(); // string literal: NUL-terminated, static lifetime
    const Watchdog::CallScope watchdog_call{info.core_index, name, info.args, info.lr};
    t.calls.Add(info.core_index);
    FirstCall{t.seen, t.first_seq}.Note();
    u64 trace_n = ~u64{0};
    u64 trace_args[6]{};
    if (g_trace_budget != 0 && api != NvnApi::nvnDeviceGetProcAddress &&
        (g_trace_only.empty() || g_trace_only.find("," + std::string{name} + ",") != std::string::npos)) {
        const u64 n = g_trace_used.fetch_add(1, std::memory_order_relaxed);
        if (n < g_trace_budget) {
            trace_n = n;
            std::copy_n(info.args, 6, trace_args);
        }
    }

    struct CritHandler {
        const bool on = Crit::Enabled();
        u16 id;
        u64 start{0};
        const u64* ret;
        CritHandler(u16 i, const u64* r) : id(i), ret(r) {
            if (on) {
                start = Crit::HandlerEnter();
            }
        }
        void Mark(const u64* args) const {
            if (on) {
                Crit::Emit(Crit::Kind::Mark, id, args[0], args[1]);
            }
        }
        ~CritHandler() {
            if (on) {
                Crit::HandlerLeave(id, start, *ret);
            }
        }
    } crit_handler{t.crit_id, &info.args[0]};
    if (t.crit_mark) {
        crit_handler.Mark(info.args);
    }
    if (t.delay.pre) {
        Timeline::Burn(t.delay.ns);
    }
    if (g_timeline_on) {
        const u32 arg0 = static_cast<u32>(info.args[0]);
        const u32 arg1 = static_cast<u32>(info.args[1]);
        const u64 start = Timeline::NowNs();
        NvnDispatcher::Dispatch(api, ctx);
        Timeline::Record(t.timeline_id, info.core_index, start, Timeline::NowNs() - start, arg0, arg1,
                         static_cast<u32>(info.args[0]), H().CurrentGuestThreadId());
    } else if (g_call_profile) {
        const auto t0 = std::chrono::steady_clock::now();
        NvnDispatcher::Dispatch(api, ctx);
        t.ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                       std::memory_order_relaxed);
    } else {
        NvnDispatcher::Dispatch(api, ctx);
    }
    if (!t.delay.pre) {
        Timeline::Burn(t.delay.ns);
    }
    if (trace_n != ~u64{0}) {
        const std::string line = fmt::format(
            "nvn#{} t={:.3f}ms c{} {}(x0={:#x} x1={:#x} x2={:#x} x3={:#x} x4={:#x} x5={:#x}) -> x0={:#x} lr={:#x}\n", trace_n,
            static_cast<double>(Timeline::NowNs()) / 1e6, info.core_index, name, trace_args[0], trace_args[1], trace_args[2],
            trace_args[3], trace_args[4], trace_args[5], info.args[0], info.lr);
        TraceWrite(line);
    }
    if (api == NvnApi::nvnDeviceGetInteger) {
        RecordGetInteger(ctx, info);
    }
}

void CallUncataloged(std::string_view name, CallContext& ctx, const CallInfo& info) {
    if (g_shutdown.load(std::memory_order_acquire)) {
        ctx.SetReturn(0);
        return;
    }
    Uncataloged* u;
    {
        std::scoped_lock lock{g_unc_mutex};
        auto& slot = g_unc[std::string{name}];
        if (!slot) {
            slot = std::make_unique<Uncataloged>();
            slot->name = std::string{name};
        }
        u = slot.get();
    }
    g_total_calls.Add(info.core_index);
    const Watchdog::CallScope watchdog_call{info.core_index, u->name.c_str(), info.args, info.lr};
    u->calls.Add(info.core_index);
    FirstCall{u->seen, u->first_seq}.Note();
    if (g_unknown_calls.fetch_add(1, std::memory_order_relaxed) < 3 || u->calls.load() == 1) {
        LOG_E("NVN native: call to uncataloged function {} skipped (returns 0)", u->name);
    }
    ctx.SetReturn(0);
}

void OnHostWrite(std::uint64_t vaddr, std::uint64_t size) noexcept {
    if (!g_host_write_hook.load(std::memory_order_relaxed)) {
        return;
    }
    if (size >= g_host_write_log_min) [[unlikely]] {
        if (g_host_write_log_budget.fetch_add(1) < 400) {
            NVNVK_LOG_INFO("NVN native: host write %#llx+%#llx", static_cast<unsigned long long>(vaddr),
                           static_cast<unsigned long long>(size));
        }
    }
    Tex::GuestWriteRegistry::Instance().OnHostWrite(vaddr, size);
}

void OnRemap(std::uint64_t vaddr, std::uint64_t size, RemapKind kind, std::uint64_t backing_host_addr) noexcept {
    if (!g_host_write_hook.load(std::memory_order_relaxed)) {
        return;
    }
    using Kind = Tex::WriteTracker::RemapKind;
    const Kind k = kind == RemapKind::Unmapped        ? Kind::Unmapped
                   : kind == RemapKind::MappedReadWrite ? Kind::MappedReadWrite
                                                        : Kind::MappedOther;
    Tex::GuestWriteRegistry::Instance().OnRemap(vaddr, size, k, backing_host_addr);
}

void SetDisplayRefreshHint(double hz) {
    g_display_refresh_hint.store(hz, std::memory_order_relaxed);
}

void BeginShutdown() {
    if (!g_installed.load()) {
        return;
    }
    g_shutdown.store(true, std::memory_order_release);
    // No stall report during the teardown: stop the watchdog (waits for a dump in progress, bounded) before the guest system goes away.
    Watchdog::AbortBlockedWaits(); // guest threads blocked inside NVN waits must return so the cores can stop
    Watchdog::Stop();
}

void Shutdown() {
    if (!g_installed.exchange(false)) {
        return;
    }
    g_shutdown.store(true, std::memory_order_release);
    g_stats_stop.store(true);
    if (g_stats_thread.joinable()) {
        g_stats_thread.join();
    }
    if (g_perf_thread.joinable()) {
        g_perf_thread.join();
    }
    const std::string text = BuildReportImpl("final"); // before the context goes away: the draw path statistics need it
    const std::string summary = BuildSummaryImpl("final");
    Telemetry::Finish(); // after the last present, before the layer is torn down (needs the live context for the perf counters)
    ShutdownRuntime();
    WriteSummaryText(summary);
    LOG_I("NVN native final report:\n{}", text);
    if (!g_report_path.empty()) {
        Io::WriteFileAsync(Io::DiagWriter(), g_report_path, text);
    }
    {
        std::scoped_lock lock{g_trace_mutex};
        g_trace_file.Close();
    }
    // The final summary, report, telemetry and dumps reach the disk now, within a time limit: a stuck disk never hangs exit.
    if (!Io::DiagWriter().Flush(Io::AsyncWriter::kDefaultStopTimeout)) {
        LOG_W("NVN native: diagnostics files still being written after {} ms at exit (slow disk): the last summary may be missing",
              Io::AsyncWriter::kDefaultStopTimeout.count());
    }
    SetLogSink(nullptr);
    g_host.store(nullptr, std::memory_order_release);
}

Counters GetCounters() {
    return {g_total_calls.load(), TotalPresentCount(), NotImplementedCount(), g_unknown_calls.load()};
}

std::string BuildReport(const char* title) {
    return BuildReportImpl(title);
}

std::string BuildSummary(const char* title) {
    return BuildSummaryImpl(title);
}

void WriteReports(const char* title) {
    WriteReportFile(title);
    WriteSummaryFile(title);
}

void DumpDiagnosis(const char* reason) {
    Watchdog::Dump(reason);
    // The caller is about to abort (guest nn::diag::detail::Abort): let the queued dump and reports reach the disk, bounded.
    Io::DiagWriter().Flush(Io::AsyncWriter::kDefaultStopTimeout);
}

void TraceWrite(const std::string& line) {
    std::scoped_lock lock{g_trace_mutex};
    if (g_trace_file.Valid()) {
        g_trace_file.Append(line);
    }
}

int RunPacingTest(const Config& config, Host& host, const std::string& directory, double seconds_per_policy,
                  const std::atomic<bool>& stop) {
    WindowInfo window;
    if (!host.GetWindowInfo(window)) {
        return 2;
    }
    g_host.store(&host, std::memory_order_release);
    SetEnvOverrides(config.allow_env_overrides);
    if (!config.cache_dir.empty()) {
        SetCacheDir(config.cache_dir);
    }
    SetLogSink(&HostLogSink);
    UseDefaultBackends(true);
    ConfigureContext(MakeContextInfo(config, host));
    Telemetry::SetPath(directory + "/pacing-test-warmup.csv");
    PaceTestOptions options;
    options.directory = directory;
    options.seconds_per_policy = seconds_per_policy;
    const std::string report = ::NvnVk::RunPacingTest(options, stop);
    Telemetry::Finish();
    ShutdownRuntime();
    SetLogSink(nullptr);
    g_host.store(nullptr, std::memory_order_release);
    if (report.empty()) {
        std::fprintf(stderr, "pacing test: could not run (see the log)\n");
        return 1;
    }
    std::fputs(report.c_str(), stdout);
    std::fflush(stdout);
    LOG_I("pacing test report:\n{}", report);
    return 0;
}

} // namespace NvnVk
