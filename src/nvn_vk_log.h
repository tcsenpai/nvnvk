// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>
#include <vector>

#include "nvn_vk_types.h"
#include "nvnvk/log.h"

namespace NvnVk {

/// Receives every log line (already formatted, no trailing newline). The default sink writes to stderr.
/// Initialize() binds it to Host::Log.
using LogSink = void (*)(LogLevel level, const char* message);
void SetLogSink(LogSink sink);

#if defined(__GNUC__)
#define NVNVK_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define NVNVK_PRINTF(a, b)
#endif

void Log(LogLevel level, const char* fmt, ...) NVNVK_PRINTF(2, 3);
/// Log line of the vendored shader recompiler (compat/shim/common/logging.h): level 0..4 = Trace, Debug, Info, Warning, Error.
void CompatLog(int level, const char* message);

#define NVNVK_LOG_TRACE(...) ::NvnVk::Log(::NvnVk::LogLevel::Trace, __VA_ARGS__)
#define NVNVK_LOG_DEBUG(...) ::NvnVk::Log(::NvnVk::LogLevel::Debug, __VA_ARGS__)
#define NVNVK_LOG_INFO(...) ::NvnVk::Log(::NvnVk::LogLevel::Info, __VA_ARGS__)
#define NVNVK_LOG_WARN(...) ::NvnVk::Log(::NvnVk::LogLevel::Warning, __VA_ARGS__)
#define NVNVK_LOG_ERROR(...) ::NvnVk::Log(::NvnVk::LogLevel::Error, __VA_ARGS__)

/// Called by every NVN entry point that is not implemented (draws, programs, ...): logs an Error naming the
/// NVN function once (then every 100000th call) and bumps NotImplementedCount(); the game keeps running.
/// The caller must abort that call path (return a zero/false value, record nothing).
void ReportNotImplemented(const char* nvn_function);
/// Same for a sub-feature of an otherwise implemented function (e.g. "ClearColor with partial channel mask").
void ReportNotImplementedFeature(const char* nvn_function, const char* feature);
/// Total number of calls that hit a not-implemented path since process start.
u64 NotImplementedCount();

/// One not-implemented function (or sub-feature), in order of first call.
struct NotImplementedEntry {
    std::string what;
    u64 calls{};
};
[[nodiscard]] std::vector<NotImplementedEntry> NotImplementedReport();

/// Error-level lines are limited to 20 per second over all categories (the rest only counts): a flood of identical errors on the
/// draw replay thread would otherwise cost more than the draws. A category is the format string (for "%s": the first 64 characters
/// of the message).
struct ErrorCategory {
    std::string example; ///< first message of the category
    u64 count{};         ///< lines logged or suppressed
    u64 suppressed{};    ///< of which not emitted because of the rate limit
};
[[nodiscard]] std::vector<ErrorCategory> ErrorCategories(); ///< most frequent first
[[nodiscard]] u64 ErrorLineCount();
[[nodiscard]] u64 SuppressedErrorCount();

} // namespace NvnVk
