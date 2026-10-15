// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Sorted, non-overlapping address ranges [base, end) -> 32-bit value with lock-free, allocation-free, async-signal-safe readers
// (the SIGSEGV handler of the write tracker, the guest write hook) and mutex-serialised writers.
//
// Why: the first versions of the write tracker / guest write registry were fixed arrays scanned linearly (1024 / 4096 slots).
// A game that keeps thousands of memory pools alive exhausted them and the pools silently lost write tracking. Here the table
// grows without a fixed capacity and a lookup is a binary search.
//
// Mechanism (read-copy-update): writers keep a sorted master vector, build an immutable snapshot (malloc, memcpy: O(n), only on
// Insert/Remove) and publish it with one atomic store. A reader enters a read section (two-parity epoch counter, see below),
// loads the current snapshot, searches it and leaves. After publishing, the writer flips the epoch and waits until the readers of
// the previous parity are gone before it frees the old snapshot; new readers use the other parity, so a continuous stream of
// readers cannot starve the writer. All operations on the epoch/parity counters are seq_cst: reader (inc; load cur) vs writer
// (publish; flip; load count==0) is the classical store-buffer pattern, so a reader that is not seen by the writer sees the new
// snapshot.

#pragma once

#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

class RangeIndex {
    struct Snapshot {
        std::size_t count;
        std::size_t reserved;
    };

public:
    struct Item {
        u64 base;
        u64 end;
        u32 value;
        u32 reserved;
    };

    RangeIndex() = default;
    RangeIndex(const RangeIndex&) = delete;
    RangeIndex& operator=(const RangeIndex&) = delete;
    ~RangeIndex() { std::free(cur_.load()); }

    // ---- writers: callers serialise them with their own mutex ----------------------------------------------------------

    /// First registered range overlapping [base, end), or nullptr.
    [[nodiscard]] const Item* FindOverlap(u64 base, u64 end) const {
        auto it = std::upper_bound(master_.begin(), master_.end(), base, [](u64 v, const Item& i) { return v < i.base; });
        if (it != master_.begin() && std::prev(it)->end > base) {
            return &*std::prev(it);
        }
        if (it != master_.end() && it->base < end) {
            return &*it;
        }
        return nullptr;
    }

    /// Adds the range; false (nothing changed) if it overlaps a registered one or the snapshot cannot be allocated.
    bool Insert(u64 base, u64 end, u32 value) {
        if (base >= end || FindOverlap(base, end)) {
            return false;
        }
        auto it = std::upper_bound(master_.begin(), master_.end(), base, [](u64 v, const Item& i) { return v < i.base; });
        master_.insert(it, Item{base, end, value, 0});
        if (!Publish()) {
            master_.erase(std::lower_bound(master_.begin(), master_.end(), base, [](const Item& i, u64 v) { return i.base < v; }));
            return false;
        }
        return true;
    }

    /// Removes the range starting at `base`; waits until no reader can still use the previous snapshot.
    bool Remove(u64 base) {
        auto it = std::lower_bound(master_.begin(), master_.end(), base, [](const Item& i, u64 v) { return i.base < v; });
        if (it == master_.end() || it->base != base) {
            return false;
        }
        master_.erase(it);
        Publish();
        return true;
    }

    [[nodiscard]] std::size_t Size() const { return master_.size(); }
    /// The sorted master list (writer side only).
    [[nodiscard]] const std::vector<Item>& Master() const { return master_; }

    // ---- readers: any thread, async-signal-safe ------------------------------------------------------------------------

    class Reader {
    public:
        explicit Reader(const RangeIndex& index) : index_(index) {
            parity_ = index_.epoch_.load(std::memory_order_seq_cst) & 1u;
            index_.active_[parity_].fetch_add(1, std::memory_order_seq_cst);
            snap_ = index_.cur_.load(std::memory_order_seq_cst);
        }
        ~Reader() { index_.active_[parity_].fetch_sub(1, std::memory_order_seq_cst); }
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;

        /// The range containing `addr`, or nullptr. Valid until the Reader is destroyed.
        [[nodiscard]] const Item* Find(u64 addr) const {
            const Item* first = Items();
            const Item* last = first + Count();
            const Item* it = std::upper_bound(first, last, addr, [](u64 v, const Item& i) { return v < i.base; });
            if (it != first && addr < std::prev(it)->end) {
                return std::prev(it);
            }
            return nullptr;
        }
        /// First item with end > addr (iterate while item->base < limit to visit every range overlapping [addr, limit)).
        [[nodiscard]] const Item* LowerOverlap(u64 addr) const {
            const Item* first = Items();
            const Item* last = first + Count();
            const Item* it = std::upper_bound(first, last, addr, [](u64 v, const Item& i) { return v < i.base; });
            if (it != first && addr < std::prev(it)->end) {
                return std::prev(it);
            }
            return it;
        }
        [[nodiscard]] const Item* Begin() const { return Items(); }
        [[nodiscard]] const Item* End() const { return Items() + Count(); }

    private:
        [[nodiscard]] const Item* Items() const { return snap_ ? reinterpret_cast<const Item*>(snap_ + 1) : nullptr; }
        [[nodiscard]] std::size_t Count() const { return snap_ ? snap_->count : 0; }
        const RangeIndex& index_;
        const Snapshot* snap_;
        u32 parity_;
    };

private:
    friend class Reader;

    bool Publish() {
        Snapshot* fresh = nullptr;
        if (!master_.empty()) {
            fresh = static_cast<Snapshot*>(std::malloc(sizeof(Snapshot) + master_.size() * sizeof(Item)));
            if (!fresh) {
                return false;
            }
            fresh->count = master_.size();
            fresh->reserved = 0;
            std::memcpy(fresh + 1, master_.data(), master_.size() * sizeof(Item));
        }
        Snapshot* old = cur_.exchange(fresh, std::memory_order_seq_cst);
        // Quiesce: flip the epoch, wait for the readers of the previous parity (they may hold `old`).
        const u32 prev = epoch_.fetch_add(1, std::memory_order_seq_cst);
        u32 spins = 0;
        while (active_[prev & 1u].load(std::memory_order_seq_cst) != 0) {
            if (++spins > 64) {
                sched_yield();
            }
        }
        std::free(old);
        return true;
    }

    std::vector<Item> master_;
    std::atomic<Snapshot*> cur_{nullptr};
    mutable std::atomic<u32> active_[2]{0, 0};
    std::atomic<u32> epoch_{0};
};

} // namespace NvnVk::Tex
