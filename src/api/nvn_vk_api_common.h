// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared helpers of the nvn* API implementation files.

#pragma once

#include <cstring>
#include <memory>

#include "nvn_vk_api.h"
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

/// Value struct (builder / state / view) of the call: host copy keyed by the guest address. For every function except
/// SetDefaults/SetDevice. nullptr + Error for a null address; a struct that never went through SetDefaults is reported
/// once per function and served with default values.
template <typename T>
T* S(u64 addr, const char* fn) {
    if (addr == 0) {
        NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
        return nullptr;
    }
    return &Structs<T>().Get(addr, fn);
}

/// SetDefaults: (re)creates the host copy, zero-initialised (the device set by SetDevice survives).
template <typename T>
T* SD(u64 addr, const char* fn) {
    if (addr == 0) {
        NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
        return nullptr;
    }
    return &Structs<T>().Reset(addr);
}

/// SetDevice: the real SetDevice may run before SetDefaults.
template <typename T>
T* SDev(u64 addr, const char* fn) {
    if (addr == 0) {
        NVNVK_LOG_ERROR("%s: null %s pointer", fn, InfoOf(kGuestTypeOf<T>).name);
        return nullptr;
    }
    return &Structs<T>().GetOrCreate(addr);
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
