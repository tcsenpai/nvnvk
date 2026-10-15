// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Guest-address view of the tracked pool ranges: lets the emulator tell the texture write tracker about changes it makes to
// guest memory itself (HLE/kernel writes through Core::Memory, which store through the physical backing mapping and
// therefore never fault on the protected fastmem arena; map/unmap/protect of the arena). See docs/texture-backing.md.
//
// The WriteTracker (write_tracker.h) is keyed by host pointer ranges; this registry maps guest addresses to them. The
// lookup is lock-free (read-copy-update snapshot, binary search: texture/range_index.h); Add/Remove take a mutex. The hot entry points
// (OnHostWrite / OnRemap) are called by emulated threads and the kernel, after the memory changed, and never block.
// Remove() waits for the callbacks that are in flight, so the RangeId can be unregistered from the tracker right after.

#pragma once

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nvn_vk_types.h"
#include "texture/range_index.h"
#include "texture/write_tracker.h"

namespace NvnVk::Tex {

/// A run of consecutive physical (DRAM) bytes backing part of a registered guest range; used only to detect that the guest
/// maps the same physical memory a second time (an alias: stores through the alias address are invisible to the tracker).
struct PhysRun {
    u64 physical;
    u64 size;
};

struct GuestWriteStats {
    u64 host_writes_scanned; ///< OnHostWrite calls that passed the granule filter (the rest are one bit test)
    u64 host_writes_hit;   ///< ... that overlapped a tracked range
    u64 host_write_pages;  ///< pages MarkDirty'ed (rounded to 4 KiB)
    u64 remaps;            ///< OnRemap calls
    u64 remaps_hit;        ///< ... that overlapped a tracked range
    u64 alias_maps;        ///< maps of physical memory that is also backing a tracked range at another address
    u64 ranges;            ///< currently registered ranges
};

class GuestWriteRegistry {
public:
    // No fixed capacity: the table grows with the number of tracked pools (the game keeps thousands alive).

    static GuestWriteRegistry& Instance();

    /// Registers [guest_base, guest_base+size) (guest virtual addresses, 48 bit) as covered by tracker range `range`
    /// (offset 0 of the tracker range = guest_base). `phys` (optional) = the physical runs backing it, in order.
    /// Returns false if the range overlaps a registered one (or memory ran out); logged.
    bool Add(u64 guest_base, u64 size, WriteTracker::RangeId range, std::vector<PhysRun> phys = {});
    /// Removes the range of `range` and waits until no callback can still use it; call before WriteTracker::Unregister.
    void Remove(WriteTracker::RangeId range);

    /// Host code wrote [vaddr, vaddr+size) (data already in place): MarkDirty the covered pages of every tracked range.
    void OnHostWrite(u64 vaddr, u64 size);
    /// The guest mapping of [vaddr, vaddr+size) changed (page aligned): WriteTracker::NotifyRemap for every tracked
    /// range it overlaps. `physical` = DRAM address newly mapped there (0 for unmap/protect): detects aliasing.
    void OnRemap(u64 vaddr, u64 size, WriteTracker::RemapKind kind, u64 physical);

    [[nodiscard]] GuestWriteStats GetStats() const;
    void ResetStats();

private:
    GuestWriteRegistry() = default;

    // (RangeIndex readers are the in-flight callbacks Remove() waits for)

    static constexpr u32 kGranuleShift = 21;        ///< 2 MiB granules of the pre-filter bitmap
    static constexpr u32 kFilterBits = 8192;        ///< bitmap size (granule index modulo this)
    /// Lock-free pre-filter of the hot path: a bit per (hashed) 2 MiB granule that overlaps a registered range. Almost every
    /// host write (TLS, IPC messages, hook-written structs) misses it and costs one load and one bit test.
    [[nodiscard]] bool MayOverlap(u64 vaddr, u64 vend) const;
    void RebuildFilterLocked();
    void AddFilterBitsLocked(u64 base, u64 end);

    RangeIndex index_; ///< guest [base, end) -> tracker RangeId; written under mutex_
    std::unordered_map<WriteTracker::RangeId, u64> base_of_; ///< RangeId -> guest base (mutex_)
    std::atomic<u64> filter_[kFilterBits / 64]{};
    std::atomic<u32> count_{0};    ///< registered ranges (fast "nothing to do" test)
    std::mutex mutex_;             ///< Add/Remove and phys_
    struct PhysEntry {
        WriteTracker::RangeId range;
        u64 guest_base, guest_size;
        std::vector<PhysRun> runs;
    };
    std::vector<PhysEntry> phys_;

    std::atomic<u64> host_writes_scanned_{0}, host_writes_hit_{0}, host_write_pages_{0}, remaps_{0}, remaps_hit_{0}, alias_maps_{0};
};

} // namespace NvnVk::Tex
