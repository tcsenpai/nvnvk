// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// GPU test helpers: a page-aligned host allocation imported as a device-address buffer (an NVN "pool"). Without
// VK_EXT_external_memory_host (Adreno) the pool is a host-visible coherent buffer and `ptr` is its mapping: the same bytes the
// GPU reads, as with a mirrored pool after its upload (HostPoolStrategy::Mirror).

#pragma once

#include <sys/mman.h>

#include <cstdio>
#include <random>

#include "texture/vk_util.h"

namespace tt {

struct HostMem {
    NvnVk::Tex::DeviceBuffer buf;
    NvnVk::u8* ptr{};
    NvnVk::u64 size{};
    bool ok{};
    bool mmapped{};
    NvnVk::Context* ctx{};

    HostMem(NvnVk::u64 bytes, NvnVk::Context& c) : size(bytes), ctx(&c) {
        if (!c.caps.external_memory_host) {
            ok = NvnVk::Tex::DeviceBuffer::Create(c, bytes, true, buf);
            ptr = ok ? static_cast<NvnVk::u8*>(buf.mapped) : nullptr;
            return;
        }
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return;
        ptr = static_cast<NvnVk::u8*>(p);
        mmapped = true;
        ok = NvnVk::Tex::DeviceBuffer::Import(c, p, bytes, buf);
    }
    ~HostMem() {
        if (ok) buf.Destroy(*ctx);
        if (mmapped) munmap(ptr, size);
    }
    HostMem(const HostMem&) = delete;
    void FillRandom(std::mt19937& rng, NvnVk::u64 n) {
        for (NvnVk::u64 i = 0; i < n; i += 4) {
            const NvnVk::u32 v = rng();
            std::memcpy(ptr + i, &v, std::min<NvnVk::u64>(4, size - i));
        }
    }
};

} // namespace tt
