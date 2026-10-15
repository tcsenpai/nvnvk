// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace NvnVk {

namespace {
std::atomic<bool> g_allowed{true};
std::mutex g_dir_mutex;
std::string g_dir;
} // namespace

const char* GetEnv(const char* name) {
    if (!g_allowed.load(std::memory_order_relaxed) && (std::strncmp(name, "NVNVK_", 6) == 0)) {
        return nullptr;
    }
    return std::getenv(name);
}

void SetEnvOverrides(bool allowed) {
    g_allowed.store(allowed, std::memory_order_relaxed);
}

void SetCacheDir(std::string dir) {
    std::scoped_lock lock{g_dir_mutex};
    g_dir = std::move(dir);
}

std::string CacheDir() {
    {
        std::scoped_lock lock{g_dir_mutex};
        if (!g_dir.empty()) {
            return g_dir;
        }
    }
    namespace fs = std::filesystem;
    if (const char* d = GetEnv("NVNVK_CACHE_DIR")) {
        return d;
    }
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) {
        return (fs::path(x) / "nvnvk").string();
    }
    if (const char* h = std::getenv("HOME"); h && *h) {
        return (fs::path(h) / ".cache" / "nvnvk").string();
    }
    return {};
}

std::string StatePath(const char* file) {
    namespace fs = std::filesystem;
    const std::string dir = CacheDir();
    if (!dir.empty()) {
        return (fs::path(dir) / file).string();
    }
    std::error_code ec;
    return (fs::temp_directory_path(ec) / file).string();
}

} // namespace NvnVk
