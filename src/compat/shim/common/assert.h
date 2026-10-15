// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Stand-in for Eden's `common/assert.h` for the VENDORED shader recompiler only (see ../../README.md). Keeps Eden's semantics: a failed
// ASSERT logs a critical line and continues, UNREACHABLE aborts, DEBUG_ASSERT is compiled out.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "common/logging.h"

#define ASSERT_MSG(a, ...)                                                                                                         \
    do {                                                                                                                           \
        if (!(a)) [[unlikely]] {                                                                                                   \
            LOG_CRITICAL(Debug, "assert " __VA_ARGS__);                                                                            \
        }                                                                                                                          \
    } while (0)
#define ASSERT(a) ASSERT_MSG(a, "{}", #a)
#define UNREACHABLE_MSG(...)                                                                                                       \
    do {                                                                                                                           \
        LOG_CRITICAL(Debug, "unreachable " __VA_ARGS__);                                                                           \
        std::abort();                                                                                                              \
    } while (0)
#define UNREACHABLE() UNREACHABLE_MSG("")
#define DEBUG_ASSERT(a)                                                                                                            \
    do {                                                                                                                           \
    } while (0)
#define DEBUG_ASSERT_MSG(a, ...)                                                                                                   \
    do {                                                                                                                           \
    } while (0)
#define UNIMPLEMENTED() ASSERT(false && "Unimplemented!")
#define UNIMPLEMENTED_MSG(...) ASSERT_MSG(false, __VA_ARGS__)
#define UNIMPLEMENTED_IF(c) ASSERT((!(c)) && "Unimplemented!")
#define UNIMPLEMENTED_IF_MSG(c, ...) ASSERT_MSG(!(c), __VA_ARGS__)
#define ASSERT_OR_EXECUTE_MSG(a, b, ...)                                                                                           \
    do {                                                                                                                           \
        ASSERT_MSG(a, __VA_ARGS__);                                                                                                \
        if (!(a)) {                                                                                                                \
            b                                                                                                                      \
        }                                                                                                                          \
    } while (0)
#define ASSERT_OR_EXECUTE(a, b) ASSERT_OR_EXECUTE_MSG(a, b, "{}", #a)
