// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>

#include <catch2/catch_test_macros.hpp>

#include "test_framework.h"
#include "nvn_vk_log.h"

namespace nvn_test {

namespace {

std::mutex g_log_mutex;
std::string g_last_error;
std::atomic<int> g_skipped{0};

void LogCapture(NvnVk::LogLevel level, const char* message) {
    static const bool verbose = std::getenv("NVNVK_TEST_VERBOSE") != nullptr;
    if (verbose && level >= NvnVk::LogLevel::Warning) {
        std::fprintf(stderr, "[nvn_vk] %s\n", message);
    }
    if (level < NvnVk::LogLevel::Error) {
        return;
    }
    std::scoped_lock lock{g_log_mutex};
    g_last_error = message;
}

struct DeviceState {
    std::unique_ptr<NvnVk::Context> ctx;
    std::string reason;
};

DeviceState& State() {
    static DeviceState state = [] {
        DeviceState s;
        NvnVk::SetLogSink(&LogCapture);
        if (const char* want = std::getenv("NVNVK_TEST_DEVICE"); want && *want) {
            // NvnVk::Context reads NVNVK_DEVICE (device-name substring, or an enumeration index)
            ::setenv("NVNVK_DEVICE", want, 1);
        }
        NvnVk::ContextCreateInfo info;
        const char* v = std::getenv("NVNVK_VALIDATION");
        info.enable_validation = v && v[0] == '1';
        s.ctx = NvnVk::Context::Create(info);
        if (!s.ctx) {
            std::scoped_lock lock{g_log_mutex};
            s.reason = g_last_error.empty() ? "Vulkan initialisation failed (no loader or ICD?)" : g_last_error;
        }
        return s;
    }();
    return state;
}

} // namespace

NvnVk::Context* GpuDevice() {
    return State().ctx.get();
}

const std::string& GpuSkipReason() {
    return State().reason;
}

void CountSkipped() {
    ++g_skipped;
}

void CheckValidation(NvnVk::Context& ctx, unsigned long long before) {
    const unsigned long long now = ctx.ValidationErrorCount();
    CHECK(now == before); // validation layer errors raised by this test
}

int SkippedCount() {
    return g_skipped.load();
}

void ReleaseDevice() {
    if (State().ctx) {
        State().ctx->WaitIdle();
        State().ctx.reset();
    }
}

} // namespace nvn_test
