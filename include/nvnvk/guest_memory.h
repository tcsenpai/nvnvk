// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "nvnvk/types.h"

namespace NvnVk {

/// Access to the guest address space. The host (an emulator) implements it over its own memory; the test harness binds it to a
/// simple arena. Opaque NVN objects, builders, state structs, memory pool storage and command/texel data all
/// live in guest memory, so every API function reads and writes through this interface.
class GuestMemory {
public:
    virtual ~GuestMemory() = default;

    /// Host pointer for [addr, addr+len) if the whole range is mapped and host-contiguous, else nullptr.
    /// The pointer must stay valid (and keep denoting the same physical backing) for as long as the guest
    /// range stays mapped: memory pools import it into Vulkan (VK_EXT_external_memory_host).
    [[nodiscard]] virtual u8* HostPtr(u64 addr, std::size_t len) = 0;

    /// Page-granular write barrier words of the emulator's page table for guest [addr, addr+len) (addr page aligned): the
    /// recompiled game's stores to a page whose word is nonzero are routed to the emulator's Core::Memory write path (and
    /// reach its host-write observer) instead of storing through the physical backing mapping, which the arena protection of
    /// the write tracker cannot see. first_word = word of the first page, stride = bytes between pages' words, bit = the bit
    /// the tracker may set/clear. Default: unsupported.
    struct WatchWords {
        void* first_word = nullptr;
        u64 stride = 0;
        u64 bit = 0;
    };
    virtual bool GetWatchWords(u64 addr, std::size_t len, WatchWords& out) {
        (void)addr;
        (void)len;
        out = {};
        return false;
    }

    /// Runs {host address, bytes} of the *physical backing* of guest [addr, addr+len): the host mapping that emulator-side
    /// writes (HLE, kernel copies) go through, which can differ from HostPtr (the fastmem arena). Two guest ranges whose
    /// runs overlap alias the same memory. Default: unknown (empty), which disables alias detection.
    virtual void BackingRuns(u64 addr, std::size_t len, std::vector<std::pair<u64, u64>>& runs) {
        (void)addr;
        (void)len;
        runs.clear();
    }

    /// A platform buffer that holds the memory of a guest range at one offset: the GPU imports it where it cannot import host
    /// pointers (Android: an AHardwareBuffer, VK_ANDROID_external_memory_android_hardware_buffer, on drivers without
    /// VK_EXT_external_memory_host). It is the same memory the range's host pointers map (CPU and GPU share it; nothing is
    /// copied), and it stays valid for as long as the guest range stays mapped.
    struct PlatformBuffer {
        void* android_hardware_buffer = nullptr; ///< AHardwareBuffer*
        u64 offset = 0;                          ///< byte offset of the range's first byte in the buffer
        u64 size = 0;                            ///< bytes of the whole buffer
    };
    enum class PlatformBufferResult {
        Unavailable, ///< the host has no platform buffers (desktop): nothing to log
        Found,       ///< `out` describes the buffer
        Split,       ///< the host has platform buffers, but the range is not inside one of them (physically discontiguous or
                     ///< crossing a buffer boundary)
    };
    /// The platform buffer of guest [addr, addr+len). Default: Unavailable.
    virtual PlatformBufferResult FindPlatformBuffer(u64 addr, std::size_t len, PlatformBuffer& out) {
        (void)addr;
        (void)len;
        out = {};
        return PlatformBufferResult::Unavailable;
    }

    /// One line for the run report ("guest memory: <this>"): how ranges were resolved, counters. Default: nothing.
    [[nodiscard]] virtual std::string Describe() { return {}; }

    /// Typed access to a guest object; nullptr if unmapped. Guest structs are plain little-endian data.
    template <typename T>
    [[nodiscard]] T* Get(u64 addr) {
        static_assert(std::is_trivially_copyable_v<T>);
        return reinterpret_cast<T*>(HostPtr(addr, sizeof(T)));
    }

    template <typename T>
    [[nodiscard]] bool Read(u64 addr, T& out) {
        const T* p = Get<T>(addr);
        if (!p) {
            return false;
        }
        std::memcpy(&out, p, sizeof(T));
        return true;
    }

    template <typename T>
    [[nodiscard]] bool Write(u64 addr, const T& value) {
        T* p = Get<T>(addr);
        if (!p) {
            return false;
        }
        std::memcpy(p, &value, sizeof(T));
        return true;
    }

    [[nodiscard]] bool ReadBlock(u64 addr, void* dst, std::size_t len) {
        const u8* p = HostPtr(addr, len);
        if (!p) {
            return false;
        }
        std::memcpy(dst, p, len);
        return true;
    }

    [[nodiscard]] bool WriteBlock(u64 addr, const void* src, std::size_t len) {
        u8* p = HostPtr(addr, len);
        if (!p) {
            return false;
        }
        std::memcpy(p, src, len);
        return true;
    }
};

} // namespace NvnVk
