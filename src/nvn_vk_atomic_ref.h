// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NvnVk::AtomicRef<T>: std::atomic_ref<T> where the standard library has it, else the subset the library and its tests use (load,
// store, exchange, fetch_add, fetch_sub) on the GCC/Clang __atomic builtins, which is what std::atomic_ref compiles to. The libc++ of
// the Android NDK (r27: LLVM 18, r28: an LLVM 19 snapshot) has no std::atomic_ref.
#pragma once

#include <atomic>
#include <type_traits>

namespace NvnVk {

#if defined(__cpp_lib_atomic_ref)

template <class T>
using AtomicRef = std::atomic_ref<T>;

#else

template <class T>
class AtomicRef {
    static_assert(std::is_trivially_copyable_v<T> && std::is_integral_v<T>, "AtomicRef fallback: integral types only");

public:
    explicit AtomicRef(T& obj) noexcept : p_{&obj} {}

    T load(std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return __atomic_load_n(p_, Order(order));
    }
    void store(T v, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        __atomic_store_n(p_, v, Order(order));
    }
    T exchange(T v, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return __atomic_exchange_n(p_, v, Order(order));
    }
    T fetch_add(T v, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return __atomic_fetch_add(p_, v, Order(order));
    }
    T fetch_sub(T v, std::memory_order order = std::memory_order_seq_cst) const noexcept {
        return __atomic_fetch_sub(p_, v, Order(order));
    }

private:
    static constexpr int Order(std::memory_order o) noexcept {
        switch (o) {
        case std::memory_order_relaxed:
            return __ATOMIC_RELAXED;
        case std::memory_order_consume:
            return __ATOMIC_CONSUME;
        case std::memory_order_acquire:
            return __ATOMIC_ACQUIRE;
        case std::memory_order_release:
            return __ATOMIC_RELEASE;
        case std::memory_order_acq_rel:
            return __ATOMIC_ACQ_REL;
        case std::memory_order_seq_cst:
            break;
        }
        return __ATOMIC_SEQ_CST;
    }

    T* p_;
};

#endif

} // namespace NvnVk
