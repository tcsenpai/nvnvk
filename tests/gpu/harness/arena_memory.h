// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Test harness guest memory: one page-aligned anonymous mapping addressed with a fixed fake guest base.
#pragma once

#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "nvn_vk_guest_memory.h"

namespace harness {

class Arena final : public NvnVk::GuestMemory {
public:
    static constexpr std::uint64_t kBase = 0x10'0000'0000ull;

    explicit Arena(std::size_t size) : size_(size) {
        base_ = static_cast<std::uint8_t*>(
            mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        if (base_ == MAP_FAILED) {
            std::perror("mmap");
            std::abort();
        }
    }
    ~Arena() override { munmap(base_, size_); }

    std::uint8_t* HostPtr(std::uint64_t addr, std::size_t len) override {
        if (addr < kBase || addr - kBase + len > size_ || addr - kBase + len < addr - kBase) {
            return nullptr;
        }
        return base_ + (addr - kBase);
    }

    /// Bump allocation of guest memory (zero filled, never freed).
    std::uint64_t Alloc(std::size_t size, std::size_t align = 16) {
        std::scoped_lock lock{mutex_};
        next_ = (next_ + align - 1) & ~(align - 1);
        const std::uint64_t addr = kBase + next_;
        next_ += size;
        if (next_ > size_) {
            std::fprintf(stderr, "arena exhausted\n");
            std::abort();
        }
        return addr;
    }

    template <typename T>
    T* As(std::uint64_t addr) {
        return reinterpret_cast<T*>(HostPtr(addr, sizeof(T)));
    }

private:
    std::size_t size_;
    std::uint8_t* base_;
    std::size_t next_{0};
    std::mutex mutex_;
};

} // namespace harness
