// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Host-side storage of the NVN "value" structs (builders, state objects, texture views).
//
// The game owns these structs (stack, heap, arrays; its NVN is NOT the layout of the reconstructed headers: a texture
// view is 0x10 bytes, a sampler builder 0x40 ... see docs/nvn-layer.md), the backend must therefore never read
// or write their bodies (exception: builders in builder-state body mode, nvn_vk_builder_state.h, which bypass these tables).
// Everything the nvn*Set*/Get*/Bind* functions need lives in a table keyed by the guest address;
// SetDefaults creates (re-initialises) the entry, every other function looks it up. A lookup without a SetDefaults
// before it means the game copied the struct (memcpy) or built it by hand: that is reported once per function as an
// error and the entry is created from defaults so the game keeps running (the canary mode finds the cause).

#pragma once

#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "nvn_vk_canary.h"
#include "nvn_vk_guest_structs.h"
#include "nvn_vk_log.h"
#include "nvn_vk_rwlock.h"

namespace NvnVk {

template <typename T>
inline constexpr GuestType kGuestTypeOf = GuestType::Count; // specialised below

#define NVNVK_GUEST_TYPE(Data, Type)                       \
    template <>                                            \
    inline constexpr GuestType kGuestTypeOf<Guest::Data> = GuestType::Type;
NVNVK_GUEST_TYPE(DeviceBuilderData, DeviceBuilder)
NVNVK_GUEST_TYPE(QueueBuilderData, QueueBuilder)
NVNVK_GUEST_TYPE(MemoryPoolBuilderData, MemoryPoolBuilder)
NVNVK_GUEST_TYPE(BufferBuilderData, BufferBuilder)
NVNVK_GUEST_TYPE(TextureBuilderData, TextureBuilder)
NVNVK_GUEST_TYPE(SamplerBuilderData, SamplerBuilder)
NVNVK_GUEST_TYPE(EventBuilderData, EventBuilder)
NVNVK_GUEST_TYPE(WindowBuilderData, WindowBuilder)
NVNVK_GUEST_TYPE(TextureViewData, TextureView)
NVNVK_GUEST_TYPE(BlendStateData, BlendState)
NVNVK_GUEST_TYPE(ColorStateData, ColorState)
NVNVK_GUEST_TYPE(DepthStencilStateData, DepthStencilState)
NVNVK_GUEST_TYPE(MultisampleStateData, MultisampleState)
NVNVK_GUEST_TYPE(PolygonStateData, PolygonState)
NVNVK_GUEST_TYPE(ChannelMaskStateData, ChannelMaskState)
NVNVK_GUEST_TYPE(VertexAttribStateData, VertexAttribState)
NVNVK_GUEST_TYPE(VertexStreamStateData, VertexStreamState)
#undef NVNVK_GUEST_TYPE

template <typename T>
inline constexpr bool kIsValueStruct = kGuestTypeOf<T> != GuestType::Count;

/// Guest address -> host copy of a value struct. Entries are never erased (value structs have no Finalize; the game
/// reuses stack/heap slots, SetDefaults re-initialises them), so a returned pointer stays valid until Clear().
template <typename T>
class StructTable {
public:
    /// SetDefaults semantics: the entry is reset to `T{}` (the caller fills in the type's defaults); the `device`
    /// field set by an earlier SetDevice survives, as in the real driver whose SetDefaults does not touch it.
    T& Reset(u64 addr) {
        if (RecFastPath()) {
            // Existing entry (SetDefaults on a struct the game reuses, the common case): reset it in place under the shared lock; the
            // map itself does not change, and the game never calls SetDefaults on a struct another call is using.
            std::shared_lock rlock{mutex_};
            if (const auto it = map_.find(addr); it != map_.end()) {
                Slot& slot = *it->second;
                T fresh{};
                if constexpr (requires(T t) { t.device; }) {
                    fresh.device = slot.value.device;
                }
                slot.value = fresh;
                slot.defaulted = true;
                rlock.unlock();
                Canary::Arm(addr, kGuestTypeOf<T>);
                return slot.value;
            }
        }
        std::unique_lock lock{mutex_};
        Slot& slot = Emplace(addr);
        T fresh{};
        if constexpr (requires(T t) { t.device; }) {
            fresh.device = slot.value.device;
        }
        slot.value = fresh;
        slot.defaulted = true;
        lock.unlock();
        Canary::Arm(addr, kGuestTypeOf<T>);
        return slot.value;
    }

    /// Entry for a setter that may legitimately precede SetDefaults (SetDevice). Never reports.
    T& GetOrCreate(u64 addr) {
        {
            std::shared_lock lock{mutex_};
            const auto it = map_.find(addr);
            if (it != map_.end()) {
                return it->second->value;
            }
        }
        std::unique_lock lock{mutex_};
        T& v = Emplace(addr).value;
        lock.unlock();
        Canary::Arm(addr, kGuestTypeOf<T>);
        return v;
    }

    /// Entry for every other function. Missing entry (no SetDefaults at this address): logs once per `fn`, creates one.
    T& Get(u64 addr, const char* fn) {
        {
            std::shared_lock lock{mutex_};
            const auto it = map_.find(addr);
            if (it != map_.end()) {
                Canary::Check(addr, kGuestTypeOf<T>, fn);
                if (it->second->defaulted) {
                    return it->second->value;
                }
                lock.unlock();
                ReportMissing(addr, fn, true);
                return it->second->value;
            }
        }
        ReportMissing(addr, fn, false);
        return GetOrCreate(addr);
    }

    void Clear() {
        std::unique_lock lock{mutex_};
        map_.clear();
    }
    [[nodiscard]] std::size_t Size() const {
        std::shared_lock lock{mutex_};
        return map_.size();
    }

private:
    struct Slot {
        T value{};
        bool defaulted{false};
    };

    Slot& Emplace(u64 addr) {
        auto& p = map_[addr];
        if (!p) {
            p = std::make_unique<Slot>();
        }
        return *p;
    }

    void ReportMissing(u64 addr, const char* fn, bool exists) {
        std::scoped_lock lock{report_mutex_};
        if (reported_.insert(fn).second) {
            NVNVK_LOG_ERROR("%s: %s at guest address 0x%llx %s: the game copied or hand-built this struct; "
                            "continuing with default values (reported once per function)",
                            fn, InfoOf(kGuestTypeOf<T>).name, static_cast<unsigned long long>(addr),
                            exists ? "was only touched by SetDevice, never SetDefaults" : "was never passed to SetDefaults");
        }
    }

    mutable ShardedSharedMutex mutex_;
    std::unordered_map<u64, std::unique_ptr<Slot>> map_;
    std::mutex report_mutex_;
    std::set<std::string> reported_;
};

namespace detail {
void RegisterStructTableClear(void (*clear)());
}

/// The process-wide table of value structs of type T.
template <typename T>
StructTable<T>& Structs() {
    static StructTable<T> table;
    static const bool registered = (detail::RegisterStructTableClear([] { Structs<T>().Clear(); }), true);
    (void)registered;
    return table;
}

/// Clears every value-struct table (Runtime::Shutdown, tests).
void ClearAllStructTables();

} // namespace NvnVk
