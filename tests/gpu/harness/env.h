// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Test environment: emulates what the game does through the NVN API (guest-memory objects, builders, pools),
// but calls NvnVk::Api::nvn* directly with guest addresses.
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "arena_memory.h"
#include "catalog/nvn_types.h"
#include "nvn_vk_api.h"
#include "nvn_vk_context.h"
#include "nvn_vk_runtime.h"

namespace harness {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;
namespace A = NvnVk::Api;
using Nvn::Format;
using Nvn::TextureTarget;

inline u64 AlignUp(u64 v, u64 a) { return (v + a - 1) & ~(a - 1); }

struct Pool {
    u64 obj{};
    u64 storage{};
    u64 size{};
    u64 addr{}; ///< GPU base address
    u32 flags{};
    u64 cursor{};
    /// Sub-allocates `size` bytes; returns the pool offset.
    u64 Bump(u64 size, u64 align = 256) {
        const u64 off = AlignUp(cursor, align);
        cursor = off + size;
        return off;
    }
};

struct TexDesc {
    TextureTarget target{TextureTarget::_2D};
    Format format{Format::RGBA8};
    int width{64}, height{64}, depth{1};
    int levels{1};
    int samples{0};
    u32 flags{0};
};

struct Tex {
    u64 obj{};
    TexDesc desc;
    u64 offset{}; ///< in its pool
    bool ok{};
};

class Env {
public:
    Env() : arena(1ull << 33) {}

    harness::Arena arena;
    u64 device{};
    u64 queue{};
    Pool gpu;  ///< CPU_NO_ACCESS pool for textures
    Pool host; ///< CPU-visible pool for buffers
    bool ready{};

    bool Init(NvnVk::ContextCreateInfo cfg, u64 gpu_pool_size = 256ull << 20, u64 host_pool_size = 64ull << 20);
    void Shutdown();

    Pool MakePool(u64 size, u32 flags);
    u64 MakeBuffer(Pool& pool, u64 offset, u64 size);
    /// A texture in `pool` (default: the CPU_NO_ACCESS pool `gpu`).
    Tex MakeTexture(const TexDesc& d, Pool* pool = nullptr);
    void DestroyTexture(Tex& t);

    /// Allocates `size` bytes in the host pool; returns {gpu address, guest pointer}.
    struct HostRange {
        u64 addr;
        u64 guest;
        std::uint8_t* ptr;
    };
    HostRange HostAlloc(u64 size, u64 align = 256);

    u64 NewCmdBuf();
    u64 NewSync();
    void Submit(const std::vector<u64>& handles);
    void Finish();
    /// Fence + CPU wait on the queue.
    bool FenceWait(u64 timeout_ns = 5'000'000'000ull);
    std::uint8_t* Host(u64 guest, size_t len) { return arena.HostPtr(guest, len); }
};

// ---- validation-layer error accounting (accumulated over Env::Shutdown calls) ------------------------------------
extern u64 g_validation_errors;
extern u64 g_validation_warnings;
extern bool g_validation_active;

} // namespace harness
