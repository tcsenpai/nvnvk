// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared helpers of the nvn* API implementation files.

#pragma once

#include <cstring>
#include <memory>

#include "nvn_vk_api.h"
#include "nvn_vk_builder_codec.h"
#include "nvn_vk_builder_state.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_struct_table.h"

namespace NvnVk::Api {

inline Runtime& RT() {
    return Runtime::Get();
}

/// Access to a plain guest parameter block the game hands to a call by pointer (regions, colours, counter data, out
/// parameters ...). NEVER used for NVN object/builder/state structs: those live in side tables (S/SD/SDev below).
/// nullptr + Error log when the address is not mapped.
template <typename T>
T* G(u64 addr, const char* fn) {
    static_assert(!kIsValueStruct<T>, "NVN builder/state/view structs must go through the side tables (S/SD/SDev)");
    T* p = Mem().Get<T>(addr);
    if (!p) {
        NVNVK_LOG_ERROR("%s: guest address 0x%llx (+%zu) is not mapped", fn, static_cast<unsigned long long>(addr),
                        sizeof(T));
    }
    return p;
}

/// A builder of the call (nvn_vk_builder_state.h): in side-table mode a pointer to the host copy; in body mode a decoded copy of
/// the guest body that is encoded back when the handler changed it (non-const access). Use as `auto b = S<T>(...)` /
/// `const auto b = S<T>(...)` (const: never writes the body). Not copyable: lives for the duration of the handler.
template <typename T>
class StructRef {
public:
    StructRef() = default;
    explicit StructRef(T* table_entry) : table_{table_entry} {}
    StructRef(u64 addr, const T& value, bool dirty) : local_{value}, addr_{addr}, body_{true}, dirty_{dirty} {}
    StructRef(const StructRef&) = delete;
    StructRef& operator=(const StructRef&) = delete;
    ~StructRef() {
        if (body_ && dirty_) {
            using C = BuilderCodec::Codec<T>;
            if (u8* p = Mem().HostPtr(addr_, C::kSize)) {
                C::Encode(local_, p);
            }
        }
    }

    explicit operator bool() const { return body_ || table_ != nullptr; }
    T* operator->() {
        dirty_ = true;
        return Ptr();
    }
    const T* operator->() const { return Ptr(); }
    T& operator*() {
        dirty_ = true;
        return *Ptr();
    }
    const T& operator*() const { return *Ptr(); }

private:
    [[nodiscard]] T* Ptr() { return body_ ? &local_ : table_; }
    [[nodiscard]] const T* Ptr() const { return body_ ? &local_ : table_; }

    T* table_{};
    T local_{};
    u64 addr_{};
    bool body_{false};
    bool dirty_{false};
};

enum class BodyOp { Get, Defaults, Device };

/// Body-mode access (BuilderState::Mode::Body) to the builder at `addr`.
template <typename T>
StructRef<T> BodyAccess(u64 addr, const char* fn, BodyOp op) {
    using C = BuilderCodec::Codec<T>;
    const u8* p = Mem().HostPtr(addr, C::kSize);
    if (!p) {
        BuilderState::ReportUnmapped(C::kType, addr, fn);
        return StructRef<T>{};
    }
    T current{};
    const bool valid = C::Decode(p, current);
    switch (op) {
    case BodyOp::Defaults: {
        // SetDefaults: like the real driver it does not touch the device word written by an earlier SetDevice
        T fresh{};
        if constexpr (requires(T t) { t.device; }) {
            if (valid) {
                fresh.device = current.device;
            }
        }
        Canary::Arm(addr, C::kType, static_cast<u32>(C::kSize));
        return StructRef<T>{addr, fresh, true};
    }
    case BodyOp::Device:
        return StructRef<T>{addr, valid ? current : T{}, true};
    case BodyOp::Get:
        break;
    }
    if (!valid) {
        BuilderState::ReportMissingBody(C::kType, addr, fn);
        return StructRef<T>{addr, T{}, false};
    }
    Canary::Check(addr, C::kType, fn);
    return StructRef<T>{addr, current, false};
}

/// Value struct (builder / state / view) of the call. For every function except SetDefaults/SetDevice. nullptr + Error for a
/// null address; a struct that never went through SetDefaults is reported once per function and served with zero values.
/// Builders with an encoding (BuilderCodec) return a StructRef (side table or guest body), the other value structs a pointer
/// to their host copy.
template <typename T>
auto S(u64 addr, const char* fn) {
    if constexpr (BuilderCodec::kHasCodec<T>) {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return StructRef<T>{};
        }
        if (BuilderState::Current() == BuilderState::Mode::Body) {
            return BodyAccess<T>(addr, fn, BodyOp::Get);
        }
        return StructRef<T>{&Structs<T>().Get(addr, fn)};
    } else {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return static_cast<T*>(nullptr);
        }
        return &Structs<T>().Get(addr, fn);
    }
}

/// SetDefaults: (re)creates the state, zero-initialised (the device set by SetDevice survives).
template <typename T>
auto SD(u64 addr, const char* fn) {
    if constexpr (BuilderCodec::kHasCodec<T>) {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return StructRef<T>{};
        }
        if (BuilderState::Current() == BuilderState::Mode::Body) {
            return BodyAccess<T>(addr, fn, BodyOp::Defaults);
        }
        return StructRef<T>{&Structs<T>().Reset(addr)};
    } else {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return static_cast<T*>(nullptr);
        }
        return &Structs<T>().Reset(addr);
    }
}

/// SetDevice: the real SetDevice may run before SetDefaults.
template <typename T>
auto SDev(u64 addr, const char* fn) {
    if constexpr (BuilderCodec::kHasCodec<T>) {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return StructRef<T>{};
        }
        if (BuilderState::Current() == BuilderState::Mode::Body) {
            return BodyAccess<T>(addr, fn, BodyOp::Device);
        }
        return StructRef<T>{&Structs<T>().GetOrCreate(addr)};
    } else {
        if (addr == 0) {
            NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
            return static_cast<T*>(nullptr);
        }
        return &Structs<T>().GetOrCreate(addr);
    }
}

/// Look up a host object by guest address; logs an Error naming `fn` when it does not exist.
template <typename T>
std::shared_ptr<T> Need(const ObjectTable<T>& table, u64 addr, const char* fn, const char* what) {
    auto obj = table.Find(addr, fn);
    if (!obj) {
        NVNVK_LOG_ERROR("%s: no initialized %s at guest address 0x%llx", fn, what,
                        static_cast<unsigned long long>(addr));
    }
    return obj;
}

inline Context* Ctx(const char* fn) {
    Context* ctx = Runtime::Get().Ctx();
    if (!ctx) {
        NVNVK_LOG_ERROR("%s: nvnDeviceInitialize has not been called", fn);
    }
    return ctx;
}

/// Texture handle fields.
template <typename T>
inline void StoreOut(u64 addr, T value, const char* fn) {
    if (addr == 0) {
        return;
    }
    if (T* p = G<T>(addr, fn)) {
        *p = value;
    }
}

} // namespace NvnVk::Api
