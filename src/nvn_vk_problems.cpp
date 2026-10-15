// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_problems.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <iterator>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nvn_vk_log.h"
#include "program/program_abi.h"

namespace NvnVk::Problems {

namespace {

constexpr std::size_t kKinds = static_cast<std::size_t>(Kind::Count);
constexpr std::size_t kMaxDistinct = 4096;

struct Entry {
    u64 program{};
    Item first{};
    std::atomic<u64> count{0};
    std::atomic<u32> a_min{~0u}, a_max{0}, b_min{~0u}, b_max{0};
};

std::array<std::atomic<u64>, kKinds> g_kind_count{};
std::atomic<u64> g_loud{0};
std::atomic<u64> g_overflow{0};
std::mutex g_mutex;
std::unordered_map<u64, Entry*> g_map; // never freed
std::vector<Entry*> g_order;

constexpr const char* kTexTypes[] = {"1D", "1D array", "2D", "2D array", "3D", "cube", "cube array", "buffer", "2D rect"};
const char* TexTypeName(u32 t) { return t < std::size(kTexTypes) ? kTexTypes[t] : "?"; }

u64 Mix(u64 h, u64 v) { return (h ^ v) * 0x100000001b3ull + 0x9E3779B97F4A7C15ull; }

u64 KeyOf(u64 program, const Item& it) {
    u64 h = Mix(program, (static_cast<u64>(it.stage) << 24) | (static_cast<u64>(it.kind) << 16) | it.index);
    // the numbers of these kinds are part of the identity (another shader/view type pair is another problem)
    if (it.kind == Kind::TextureTypeMismatch || it.kind == Kind::TextureNoFallback) {
        h = Mix(Mix(h, it.a), it.b);
    }
    return h;
}

void Widen(std::atomic<u32>& lo, std::atomic<u32>& hi, u32 v) {
    for (u32 cur = lo.load(std::memory_order_relaxed); v < cur && !lo.compare_exchange_weak(cur, v, std::memory_order_relaxed);) {
    }
    for (u32 cur = hi.load(std::memory_order_relaxed); v > cur && !hi.compare_exchange_weak(cur, v, std::memory_order_relaxed);) {
    }
}

void Update(Entry& e, const Item& it) {
    e.count.fetch_add(1, std::memory_order_relaxed);
    Widen(e.a_min, e.a_max, it.a);
    Widen(e.b_min, e.b_max, it.b);
}

struct CacheSlot {
    u64 key{};
    Entry* entry{};
};

} // namespace

const char* KindName(Kind k) {
    switch (k) {
    case Kind::UboSmallerThanDeclared: return "ubo-smaller-than-declared";
    case Kind::UboStaticOverread: return "ubo-static-overread";
    case Kind::UboUnbound: return "ubo-unbound";
    case Kind::SsboUnbound: return "ssbo-unbound";
    case Kind::TextureUnbound: return "texture-unbound";
    case Kind::TextureZeroHandle: return "texture-zero-handle";
    case Kind::TextureTypeMismatch: return "texture-type-mismatch";
    case Kind::TextureNoFallback: return "texture-no-fallback";
    case Kind::ImageUnbound: return "image-unbound";
    case Kind::DescriptorRingFull: return "descriptor-ring-full";
    case Kind::Count: break;
    }
    return "?";
}

std::string Describe(const Item& it) {
    char buf[256];
    switch (it.kind) {
    case Kind::UboSmallerThanDeclared:
        std::snprintf(buf, sizeof(buf), "cbuf %u: NVN size %u < %u bytes the shader may read", it.index, it.a, it.b);
        break;
    case Kind::UboStaticOverread:
        std::snprintf(buf, sizeof(buf), "cbuf %u: NVN size %u < %u bytes the shader provably reads", it.index, it.a, it.b);
        break;
    case Kind::UboUnbound:
        std::snprintf(buf, sizeof(buf), "cbuf %u unbound: reads see zeros", it.index);
        break;
    case Kind::SsboUnbound:
        std::snprintf(buf, sizeof(buf), "storage buffer %u unbound", it.index);
        break;
    case Kind::TextureUnbound:
        std::snprintf(buf, sizeof(buf), "texture slot %u: handle %#x names no live texture (texture id %u): 1x1 zero image bound", it.index,
                      it.a, it.a & 0xFFFFFu);
        break;
    case Kind::TextureZeroHandle:
        std::snprintf(buf, sizeof(buf), "texture slot %u bound with handle 0 (no texture): zero image bound", it.index);
        break;
    case Kind::TextureTypeMismatch:
        std::snprintf(buf, sizeof(buf), "texture slot %u: shader expects type %u (%s), the bound view has type %u (%s): 1x1 zero image bound",
                      it.index, it.a, TexTypeName(it.a), it.b, TexTypeName(it.b));
        break;
    case Kind::TextureNoFallback:
        std::snprintf(buf, sizeof(buf), "texture slot %u: no fallback image for type %u (%s)", it.index, it.b, TexTypeName(it.b));
        break;
    case Kind::ImageUnbound:
        std::snprintf(buf, sizeof(buf), "storage image slot %u unbound", it.index);
        break;
    case Kind::DescriptorRingFull:
        std::snprintf(buf, sizeof(buf), "descriptor ring allocation failed");
        break;
    case Kind::Count:
        buf[0] = 0;
        break;
    }
    return buf;
}

void Note(u64 program, const Item& item) {
    g_kind_count[static_cast<std::size_t>(item.kind)].fetch_add(1, std::memory_order_relaxed);
    if (!IsBenign(item.kind)) {
        g_loud.fetch_add(1, std::memory_order_relaxed);
    }
    const u64 key = KeyOf(program, item);
    static thread_local std::array<CacheSlot, 256> cache{};
    CacheSlot& slot = cache[key & 255];
    if (slot.entry && slot.key == key) {
        Update(*slot.entry, item);
        return;
    }
    Entry* e = nullptr;
    bool created = false;
    {
        std::scoped_lock lock{g_mutex};
        if (const auto it = g_map.find(key); it != g_map.end()) {
            e = it->second;
        } else if (g_map.size() < kMaxDistinct) {
            e = new Entry;
            e->program = program;
            e->first = item;
            g_map.emplace(key, e);
            g_order.push_back(e);
            created = true;
        }
    }
    if (!e) {
        g_overflow.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    slot = {key, e};
    Update(*e, item);
    if (created && !IsBenign(item.kind)) {
        NVNVK_LOG_ERROR("draw problem [%s] program %016llx %s: %s (logged once per program/stage/binding)", KindName(item.kind),
                        static_cast<unsigned long long>(program), Shaders::StageName(static_cast<Shaders::StageSlot>(item.stage)),
                        Describe(item).c_str());
    }
}

u64 Count(Kind kind) { return g_kind_count[static_cast<std::size_t>(kind)].load(std::memory_order_relaxed); }
u64 LoudCount() { return g_loud.load(std::memory_order_relaxed); }

std::string Report(std::size_t top) {
    std::string out = "-- draw resource problems (a draw can count in several kinds; distinct = program + stage + binding) --\n";
    std::vector<Entry*> order;
    {
        std::scoped_lock lock{g_mutex};
        order = g_order;
    }
    std::array<u64, kKinds> distinct{};
    for (const Entry* e : order) {
        ++distinct[static_cast<std::size_t>(e->first.kind)];
    }
    char buf[512];
    for (std::size_t k = 0; k < kKinds; ++k) {
        const u64 n = Count(static_cast<Kind>(k));
        if (n == 0) {
            continue;
        }
        std::snprintf(buf, sizeof(buf), "%s%-26s %12llu occurrences, %llu distinct\n", IsBenign(static_cast<Kind>(k)) ? "    " : "!!  ",
                      KindName(static_cast<Kind>(k)), static_cast<unsigned long long>(n), static_cast<unsigned long long>(distinct[k]));
        out += buf;
    }
    if (const u64 o = g_overflow.load()) {
        std::snprintf(buf, sizeof(buf), "    (%llu occurrences beyond the %zu distinct keys that are kept)\n", static_cast<unsigned long long>(o),
                      kMaxDistinct);
        out += buf;
    }
    // loud problems first, then by count
    std::stable_sort(order.begin(), order.end(), [](const Entry* x, const Entry* y) {
        const bool bx = IsBenign(x->first.kind), by = IsBenign(y->first.kind);
        if (bx != by) {
            return !bx;
        }
        return x->count.load(std::memory_order_relaxed) > y->count.load(std::memory_order_relaxed);
    });
    out += "top problems:\n";
    for (std::size_t i = 0; i < order.size() && i < top; ++i) {
        const Entry& e = *order[i];
        Item shown = e.first;
        if (e.first.kind == Kind::UboSmallerThanDeclared) {
            shown.a = e.a_max.load(); // the largest bound size seen
        }
        std::string extra;
        if (e.first.kind == Kind::UboSmallerThanDeclared) {
            std::snprintf(buf, sizeof(buf), " (bound sizes %u..%u)", e.a_min.load(), e.a_max.load());
            extra = buf;
        }
        std::snprintf(buf, sizeof(buf), "  %10llux [%s] program %016llx %s: ", static_cast<unsigned long long>(e.count.load()),
                      KindName(e.first.kind), static_cast<unsigned long long>(e.program),
                      Shaders::StageName(static_cast<Shaders::StageSlot>(e.first.stage)));
        out += buf + Describe(shown) + extra + "\n";
    }
    // every statically known overread (rare and decisive for the NVNVK_ROBUSTNESS2 question): all of them, not only the top ones
    std::string past;
    std::size_t n_past = 0;
    for (const Entry* e : order) {
        if (e->first.kind != Kind::UboStaticOverread) {
            continue;
        }
        if (n_past++ < 40) {
            std::snprintf(buf, sizeof(buf), "  %10llux program %016llx %s: cbuf %u bound %u..%u < used %u bytes\n",
                          static_cast<unsigned long long>(e->count.load()), static_cast<unsigned long long>(e->program),
                          Shaders::StageName(static_cast<Shaders::StageSlot>(e->first.stage)), e->first.index, e->a_min.load(),
                          e->a_max.load(), e->b_max.load());
            past += buf;
        }
    }
    if (n_past) {
        out += "uniform buffers bound smaller than the shader's statically known read extent (" + std::to_string(n_past) + " distinct):\n" + past;
    }
    return out;
}

} // namespace NvnVk::Problems
