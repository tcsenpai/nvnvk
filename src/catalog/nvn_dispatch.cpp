// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <unordered_map>
#include <utility>

#include "catalog/nvn_dispatch.h"
#include "nvn_vk_log.h"

namespace NvnVk {

namespace {

using enum ArgKind;

template <ArgKind... Kinds>
struct ArgList {
    static constexpr std::array<ArgKind, sizeof...(Kinds)> value{Kinds...};
};

constexpr NvnApiInfo kApiTable[] = {
#define NVN_API(name, ret, object, ...)                                                            \
    NvnApiInfo{#name, ret, ObjectKind::object, std::span<const ArgKind>{ArgList<__VA_ARGS__>::value}},
#include "nvnvk/nvn_api_table.inc"
#undef NVN_API
};
static_assert(std::size(kApiTable) == kNvnApiCount);

/// Log the first calls of each name, then every kLogEvery-th one.
constexpr u64 kLogFirstCalls = 3;
constexpr u64 kLogEvery = 1000;

// Constant-initialised (no function-local static guard on the per-call path): null = the default handler.
std::array<ApiHandler, kNvnApiCount> g_handlers{};
std::array<std::atomic<u64>, kNvnApiCount> g_default_calls{};

const std::unordered_map<std::string_view, NvnApi>& ByName() {
    static const std::unordered_map<std::string_view, NvnApi> by_name = [] {
        std::unordered_map<std::string_view, NvnApi> m;
        m.reserve(kNvnApiCount);
        for (std::size_t i = 0; i < kNvnApiCount; ++i) {
            m.emplace(kApiTable[i].name, static_cast<NvnApi>(i));
        }
        return m;
    }();
    return by_name;
}

void DefaultHandle(NvnApi api, CallContext& ctx) {
    const std::size_t index = static_cast<std::size_t>(api);
    const NvnApiInfo& info = kApiTable[index];

    const u64 call = g_default_calls[index].fetch_add(1, std::memory_order_relaxed) + 1;
    if (call <= kLogFirstCalls || call % kLogEvery == 0) {
        bool has_float = false;
        for (const ArgKind kind : info.args) {
            has_float |= kind == FLOAT;
        }
        if (has_float) {
            NVNVK_LOG_INFO("NVN %s(x0=%#llx, x1=%#llx, x2=%#llx, x3=%#llx, x4=%#llx, x5=%#llx, x6=%#llx, x7=%#llx, d0=%g, d1=%g, "
                           "d2=%g, d3=%g) call #%llu",
                           info.name.data(), static_cast<unsigned long long>(ctx.Arg(0)), static_cast<unsigned long long>(ctx.Arg(1)),
                           static_cast<unsigned long long>(ctx.Arg(2)), static_cast<unsigned long long>(ctx.Arg(3)),
                           static_cast<unsigned long long>(ctx.Arg(4)), static_cast<unsigned long long>(ctx.Arg(5)),
                           static_cast<unsigned long long>(ctx.Arg(6)), static_cast<unsigned long long>(ctx.Arg(7)),
                           static_cast<double>(ctx.FArg(0)), static_cast<double>(ctx.FArg(1)), static_cast<double>(ctx.FArg(2)),
                           static_cast<double>(ctx.FArg(3)), static_cast<unsigned long long>(call));
        } else {
            NVNVK_LOG_INFO("NVN %s(x0=%#llx, x1=%#llx, x2=%#llx, x3=%#llx, x4=%#llx, x5=%#llx, x6=%#llx, x7=%#llx) call #%llu",
                           info.name.data(), static_cast<unsigned long long>(ctx.Arg(0)), static_cast<unsigned long long>(ctx.Arg(1)),
                           static_cast<unsigned long long>(ctx.Arg(2)), static_cast<unsigned long long>(ctx.Arg(3)),
                           static_cast<unsigned long long>(ctx.Arg(4)), static_cast<unsigned long long>(ctx.Arg(5)),
                           static_cast<unsigned long long>(ctx.Arg(6)), static_cast<unsigned long long>(ctx.Arg(7)),
                           static_cast<unsigned long long>(call));
        }
    }

    ctx.SetReturn(0);
    if (info.ret == FLOAT) {
        ctx.SetFReturn(0.0f);
    }
}

} // Anonymous namespace

std::span<const NvnApiInfo> GetCatalog() {
    return kApiTable;
}

const NvnApiInfo& GetApiInfo(NvnApi api) {
    return kApiTable[static_cast<std::size_t>(api)];
}

std::optional<NvnApi> FindApi(std::string_view name) {
    const auto& by_name = ByName();
    const auto it = by_name.find(name);
    if (it == by_name.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::span<const NvnApiInfo> NvnDispatcher::ApiTable() {
    return kApiTable;
}

const NvnApiInfo& NvnDispatcher::Info(NvnApi api) {
    return kApiTable[static_cast<std::size_t>(api)];
}

std::optional<NvnApi> NvnDispatcher::Find(std::string_view name) {
    return FindApi(name);
}

bool NvnDispatcher::Register(std::string_view name, ApiHandler handler) {
    const std::optional<NvnApi> api = Find(name);
    if (!api) {
        return false;
    }
    Register(*api, handler);
    return true;
}

void NvnDispatcher::Register(NvnApi api, ApiHandler handler) {
    g_handlers[static_cast<std::size_t>(api)] = handler;
}

void NvnDispatcher::ResetToDefault(NvnApi api) {
    g_handlers[static_cast<std::size_t>(api)] = nullptr;
}

void NvnDispatcher::Dispatch(NvnApi api, CallContext& ctx) {
    if (const ApiHandler handler = g_handlers[static_cast<std::size_t>(api)]) [[likely]] {
        handler(ctx);
    } else {
        DefaultHandle(api, ctx);
    }
}

u64 NvnDispatcher::DefaultCallCount(NvnApi api) {
    return g_default_calls[static_cast<std::size_t>(api)].load(std::memory_order_relaxed);
}

} // namespace NvnVk
