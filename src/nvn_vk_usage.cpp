// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_usage.h"

#include <map>
#include <memory>
#include <mutex>

namespace NvnVk::Usage {

namespace {

std::mutex g_mutex;
// std::map: sorted report; node-stable.
std::map<std::string, Slot, std::less<>>& Table() {
    static std::map<std::string, Slot, std::less<>> table;
    return table;
}

} // namespace

void Add(std::string_view key, u64 n) {
    std::scoped_lock lock{g_mutex};
    auto& t = Table();
    auto it = t.find(key);
    if (it == t.end()) {
        it = t.try_emplace(std::string(key)).first;
    }
    it->second.fetch_add(n, std::memory_order_relaxed);
}

Slot* GetSlot(std::string_view key) {
    std::scoped_lock lock{g_mutex};
    auto& t = Table();
    auto it = t.find(key);
    if (it == t.end()) {
        it = t.try_emplace(std::string(key)).first;
    }
    return &it->second;
}

u64 Get(std::string_view key) {
    std::scoped_lock lock{g_mutex};
    const auto& t = Table();
    const auto it = t.find(key);
    return it == t.end() ? 0 : it->second.load(std::memory_order_relaxed);
}

std::string Report() {
    std::scoped_lock lock{g_mutex};
    std::string out;
    for (const auto& [k, v] : Table()) {
        out += k + ": " + std::to_string(v.load(std::memory_order_relaxed)) + "\n";
    }
    return out;
}

const char* PrimitiveName(u32 m) {
    static const char* kNames[] = {"POINTS", "LINES", "LINE_LOOP", "LINE_STRIP", "TRIANGLES", "TRIANGLE_STRIP", "TRIANGLE_FAN",
                                   "QUADS", "QUAD_STRIP", "POLYGON", "LINES_ADJACENCY", "LINE_STRIP_ADJACENCY",
                                   "TRIANGLES_ADJACENCY", "TRIANGLE_STRIP_ADJACENCY", "PATCHES"};
    return m < 15 ? kNames[m] : "UNKNOWN_PRIMITIVE";
}

const char* BlendEquationName(u32 v) {
    static const char* kNames[] = {"ADD", "SUB", "REVERSE_SUB", "MIN", "MAX"};
    return v >= 1 && v <= 5 ? kNames[v - 1] : "UNKNOWN_EQ";
}

const char* BlendFuncName(u32 v) {
    switch (v) {
    case 0x1: return "ZERO";
    case 0x2: return "ONE";
    case 0x3: return "SRC_COLOR";
    case 0x4: return "ONE_MINUS_SRC_COLOR";
    case 0x5: return "SRC_ALPHA";
    case 0x6: return "ONE_MINUS_SRC_ALPHA";
    case 0x7: return "DST_ALPHA";
    case 0x8: return "ONE_MINUS_DST_ALPHA";
    case 0x9: return "DST_COLOR";
    case 0xA: return "ONE_MINUS_DST_COLOR";
    case 0xB: return "SRC_ALPHA_SATURATE";
    case 0x10: return "SRC1_COLOR";
    case 0x11: return "ONE_MINUS_SRC1_COLOR";
    case 0x12: return "SRC1_ALPHA";
    case 0x13: return "ONE_MINUS_SRC1_ALPHA";
    case 0x61: return "CONSTANT_COLOR";
    case 0x62: return "ONE_MINUS_CONSTANT_COLOR";
    case 0x63: return "CONSTANT_ALPHA";
    case 0x64: return "ONE_MINUS_CONSTANT_ALPHA";
    default: return "UNKNOWN_FUNC";
    }
}

const char* AlphaFuncName(u32 v) {
    static const char* kNames[] = {"NEVER", "LESS", "EQUAL", "LEQUAL", "GREATER", "NOTEQUAL", "GEQUAL", "ALWAYS"};
    return v >= 1 && v <= 8 ? kNames[v - 1] : "UNKNOWN_ALPHA";
}

} // namespace NvnVk::Usage
