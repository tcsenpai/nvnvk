// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_builder_state.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

#include "nvn_vk_env.h"
#include "nvn_vk_log.h"

namespace NvnVk::BuilderState {

namespace {

std::atomic<Mode> g_mode{Mode::SideTable};
std::atomic<int> g_override{-1};

std::mutex g_report_mutex;
std::set<std::string> g_reported;

bool Measured(const std::string& sdk) {
    for (const char* m : kMeasuredBuilderSdks) {
        if (sdk == m) {
            return true;
        }
    }
    return false;
}

void ReportOnce(const std::string& key, const char* fmt, GuestType type, u64 addr, const char* fn) {
    {
        std::scoped_lock lock{g_report_mutex};
        if (!g_reported.insert(key).second) {
            return;
        }
    }
    NVNVK_LOG_ERROR(fmt, fn, InfoOf(type).name, static_cast<unsigned long long>(addr));
}

} // namespace

void Configure(const std::string& sdk) {
    const char* env = GetEnv("NVNVK_BUILDER_STATE");
    const std::string choice = env && *env ? env : "auto";
    const std::string sdk_text = sdk.empty() ? std::string{"unknown"} : sdk;
    Mode mode = Mode::SideTable;
    if (choice == "sidetable") {
        NVNVK_LOG_INFO("builder state: side tables (NVNVK_BUILDER_STATE=sidetable; NVN SDK %s)", sdk_text.c_str());
    } else if (choice == "body") {
        mode = Mode::Body;
        if (Measured(sdk)) {
            NVNVK_LOG_INFO("builder state: in the guest builder bodies (NVNVK_BUILDER_STATE=body; NVN SDK %s, extents measured)",
                           sdk_text.c_str());
        } else {
            NVNVK_LOG_WARN("builder state: in the guest builder bodies FORCED by NVNVK_BUILDER_STATE=body on NVN SDK %s whose "
                           "builder extents were never measured: the layer may write bytes the game does not own",
                           sdk_text.c_str());
        }
    } else {
        if (choice != "auto") {
            NVNVK_LOG_WARN("NVNVK_BUILDER_STATE='%s' is not sidetable|body|auto: using auto", choice.c_str());
        }
        mode = Measured(sdk) ? Mode::Body : Mode::SideTable;
        NVNVK_LOG_INFO("builder state: %s (auto: NVN SDK %s %s)", mode == Mode::Body ? "in the guest builder bodies" : "side tables",
                       sdk_text.c_str(), Measured(sdk) ? "has measured builder extents" : "has no measured builder extents");
    }
    g_mode.store(mode, std::memory_order_relaxed);
}

Mode Current() {
    const int o = g_override.load(std::memory_order_relaxed);
    return o < 0 ? g_mode.load(std::memory_order_relaxed) : static_cast<Mode>(o);
}

const char* Name(Mode mode) {
    return mode == Mode::Body ? "body" : "sidetable";
}

void SetModeForTesting(std::optional<Mode> mode) {
    g_override.store(mode ? static_cast<int>(*mode) : -1, std::memory_order_relaxed);
}

void ReportMissingBody(GuestType type, u64 addr, const char* fn) {
    ReportOnce(std::string{"missing/"} + fn, "%s: %s at guest address 0x%llx holds no builder state (never passed to SetDefaults, "
               "or hand-built by the game); continuing with zero values (reported once per function)", type, addr, fn);
}

void ReportUnmapped(GuestType type, u64 addr, const char* fn) {
    ReportOnce(std::string{"unmapped/"} + fn, "%s: %s at guest address 0x%llx is not mapped guest memory (reported once per function)",
               type, addr, fn);
}

} // namespace NvnVk::BuilderState
