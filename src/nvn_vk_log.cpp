// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_log.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace NvnVk {

namespace {

void DefaultSink(LogLevel level, const char* message) {
    static constexpr const char* kNames[] = {"TRACE", "DEBUG", "INFO", "WARN", "ERROR"};
    std::fprintf(stderr, "[nvn_vk %s] %s\n", kNames[static_cast<int>(level)], message);
}

std::atomic<LogSink> g_sink{&DefaultSink};
std::atomic<u64> g_not_implemented{0};
std::mutex g_ni_mutex;
// Insertion order == order of first call.
std::vector<NotImplementedEntry> g_ni_entries;
std::unordered_map<std::string, std::size_t> g_ni_index;

// ---- Error rate limit and categories --------------------------------------------------------------------------------
constexpr u32 kErrorBudgetPerSecond = 20;
struct ErrCat {
    u64 count{};
    u64 suppressed{};
    std::string example;
};
std::mutex g_err_mutex;
std::unordered_map<std::string, ErrCat> g_err_cats;
std::atomic<u64> g_error_lines{0}, g_error_suppressed{0};
std::chrono::steady_clock::time_point g_window_end{};
u32 g_window_emitted = 0;
u64 g_window_suppressed = 0;

/// Counts the line in its category and decides whether it is emitted (at most kErrorBudgetPerSecond per second over all
/// categories). `flushed` returns the number of lines suppressed in the window that just ended (to be announced once).
bool AdmitError(const char* fmt, const char* message, u64& flushed) {
    // "%s" callers pass arbitrary text: their category is the beginning of the message
    std::string key = std::strcmp(fmt, "%s") == 0 ? std::string(message, std::min<std::size_t>(std::strlen(message), 64)) : std::string(fmt);
    const auto now = std::chrono::steady_clock::now();
    std::scoped_lock lock{g_err_mutex};
    g_error_lines.fetch_add(1, std::memory_order_relaxed);
    ErrCat& cat = g_err_cats[key];
    ++cat.count;
    if (cat.example.empty()) {
        cat.example = message;
    }
    flushed = 0;
    if (now >= g_window_end) {
        flushed = g_window_suppressed;
        g_window_suppressed = 0;
        g_window_emitted = 0;
        g_window_end = now + std::chrono::seconds(1);
    }
    if (g_window_emitted >= kErrorBudgetPerSecond) {
        ++cat.suppressed;
        ++g_window_suppressed;
        g_error_suppressed.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    ++g_window_emitted;
    return true;
}

} // namespace

void SetLogSink(LogSink sink) {
    g_sink.store(sink ? sink : &DefaultSink);
}

void Log(LogLevel level, const char* fmt, ...) {
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    if (level == LogLevel::Error) {
        u64 flushed = 0;
        if (!AdmitError(fmt, buffer, flushed)) {
            return;
        }
        if (flushed != 0) {
            char note[160];
            std::snprintf(note, sizeof(note), "nvn_vk log: %llu Error lines were suppressed in the last second (limit %u/s; counts in the "
                                              "end-of-run summary)",
                          static_cast<unsigned long long>(flushed), kErrorBudgetPerSecond);
            g_sink.load()(LogLevel::Error, note);
        }
    }
    g_sink.load()(level, buffer);
}

u64 ErrorLineCount() { return g_error_lines.load(); }
u64 SuppressedErrorCount() { return g_error_suppressed.load(); }

std::vector<ErrorCategory> ErrorCategories() {
    std::vector<ErrorCategory> out;
    {
        std::scoped_lock lock{g_err_mutex};
        out.reserve(g_err_cats.size());
        for (const auto& [key, c] : g_err_cats) {
            out.push_back({c.example, c.count, c.suppressed});
        }
    }
    std::sort(out.begin(), out.end(), [](const ErrorCategory& a, const ErrorCategory& b) { return a.count > b.count; });
    return out;
}

static void ReportNi(const std::string& key, const char* what) {
    g_not_implemented.fetch_add(1);
    u64 n;
    {
        std::scoped_lock lock{g_ni_mutex};
        auto [it, inserted] = g_ni_index.try_emplace(key, g_ni_entries.size());
        if (inserted) {
            g_ni_entries.push_back({key, 0});
        }
        n = g_ni_entries[it->second].calls++;
    }
    // Once per function (the game runs on, skipping the call), then a heartbeat every 100000 calls.
    if (n == 0) {
        Log(LogLevel::Error, "NOT IMPLEMENTED (skipped, logged once): %s", what);
    } else if (n % 100000 == 0) {
        Log(LogLevel::Error, "NOT IMPLEMENTED: %s (call #%llu)", what, static_cast<unsigned long long>(n + 1));
    }
}

void ReportNotImplemented(const char* nvn_function) {
    ReportNi(nvn_function, nvn_function);
}

void ReportNotImplementedFeature(const char* nvn_function, const char* feature) {
    std::string what = std::string(nvn_function) + ": " + feature;
    ReportNi(what, what.c_str());
}

u64 NotImplementedCount() {
    return g_not_implemented.load();
}

std::vector<NotImplementedEntry> NotImplementedReport() {
    std::scoped_lock lock{g_ni_mutex};
    return g_ni_entries;
}

/// Log line of the vendored shader recompiler (compat/shim/common/logging.h): level 0..4 = Trace, Debug, Info, Warning, Error.
void CompatLog(int level, const char* message) {
    const LogLevel l = level <= 0 ? LogLevel::Trace : level == 1 ? LogLevel::Debug : level == 2 ? LogLevel::Info
                       : level == 3                                                            ? LogLevel::Warning
                                                                                               : LogLevel::Error;
    Log(l, "%s", message);
}

} // namespace NvnVk
