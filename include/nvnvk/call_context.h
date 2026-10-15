// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace NvnVk {

/// What the library needs to know about one intercepted NVN call besides the registers (the hook layer fills it).
struct CallInfo {
    std::uint32_t core_index;        ///< guest core (thread) the call runs on; < 8 for the per-core statistics
    std::uint64_t lr;                ///< guest link register (return address), diagnostics only
    const std::uint64_t* args;       ///< the integer argument registers x0..x7 of the call (at least 8 entries). Read before the call
                                     ///< (diagnostics), and x0 again after it as the return value, so it must point at the LIVE
                                     ///< registers that CallContext::SetReturn writes
};

/// View of one intercepted NVN call. The hook layer implements it over the guest register file.
/// Integer-class arguments are numbered by x register (Arg(0) is x0, the object for methods); floats are numbered by d
/// register (FArg(0) is d0). No known NVN function takes more than 8 integer + 8 float arguments, so there are no stack
/// arguments. Implementations are called on the hot path (about 10 000 calls per frame in a real game): keep them trivial.
class CallContext {
public:
    virtual ~CallContext() = default;

    /// Value of x<index> at the call, index in [0, 8).
    [[nodiscard]] virtual std::uint64_t Arg(int index) const = 0;
    /// Low 32 bits of d<index> at the call interpreted as float, index in [0, 8).
    [[nodiscard]] virtual float FArg(int index) const = 0;
    /// Host pointer for [addr, addr + len) of guest memory, nullptr if unmapped/not contiguous.
    [[nodiscard]] virtual std::uint8_t* GuestPtr(std::uint64_t addr, std::size_t len) = 0;
    /// Write x0 (the upper bits of the register are zero-extended by the implementation as needed).
    virtual void SetReturn(std::uint64_t value) = 0;
    /// Write the low 32 bits of d0 (float return); the rest of the vector register is zeroed.
    virtual void SetFReturn(float value) = 0;
    /// NUL-terminated guest string of at most `max_length` characters (cold paths only). Default: byte by byte through GuestPtr.
    [[nodiscard]] virtual std::string ReadCString(std::uint64_t addr, std::size_t max_length);

    /// Typed view of guest memory (nullptr if unmapped). The object is in guest byte order/layout.
    template <typename T>
    [[nodiscard]] T* GuestObject(std::uint64_t addr) {
        return reinterpret_cast<T*>(GuestPtr(addr, sizeof(T)));
    }
};

/// A handler of one NVN function: runs instead of the generated Vulkan implementation (see SetApiHandler).
using ApiHandler = void (*)(CallContext&);

} // namespace NvnVk
