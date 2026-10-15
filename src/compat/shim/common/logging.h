// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Stand-in for Eden's `common/logging.h` for the VENDORED shader recompiler only (see ../../README.md): the LOG_* macros the recompiler
// uses, forwarded to the library's log sink (Host::Log), and the generic fmt formatter for enums that Eden's header also provides (the
// recompiler formats enum classes in ~100 places and fmt >= 10 refuses them without it).
#pragma once

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <type_traits>
#include <utility>

#if FMT_VERSION >= 80100
template <typename T>
struct fmt::formatter<T, std::enable_if_t<std::is_enum_v<T>, char>> : formatter<std::underlying_type_t<T>> {
    template <typename FormatContext>
    auto format(const T& value, FormatContext& ctx) const -> decltype(ctx.out()) {
        return fmt::formatter<std::underlying_type_t<T>>::format(static_cast<std::underlying_type_t<T>>(value), ctx);
    }
};
#endif

namespace NvnVk {
/// Defined by the library (nvn_vk_log.cpp): level 0..4 = Trace, Debug, Info, Warning, Error.
void CompatLog(int level, const char* message);
} // namespace NvnVk

namespace NvnVkCompat {
template <typename... Args>
void Log(int level, fmt::format_string<Args...> format, Args&&... args) {
    ::NvnVk::CompatLog(level, fmt::format(format, std::forward<Args>(args)...).c_str());
}
} // namespace NvnVkCompat

#define LOG_TRACE(cls, ...) (void(0))
#define LOG_DEBUG(cls, ...) ::NvnVkCompat::Log(1, __VA_ARGS__)
#define LOG_INFO(cls, ...) ::NvnVkCompat::Log(2, __VA_ARGS__)
#define LOG_WARNING(cls, ...) ::NvnVkCompat::Log(3, __VA_ARGS__)
#define LOG_ERROR(cls, ...) ::NvnVkCompat::Log(4, __VA_ARGS__)
#define LOG_CRITICAL(cls, ...) ::NvnVkCompat::Log(4, __VA_ARGS__)
