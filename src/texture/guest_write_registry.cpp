// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/guest_write_registry.h"

#include <algorithm>


#include "nvn_vk_log.h"

namespace NvnVk::Tex {

namespace {

constexpr u64 kAddressMask = 0xffff'ffff'ffffULL;


} // namespace

bool GuestWriteRegistry::MayOverlap(u64 vaddr, u64 vend) const {
    const u64 g0 = vaddr >> kGranuleShift;
    const u64 g1 = (vend - 1) >> kGranuleShift;
    if (g1 - g0 >= 64) {
        return true; // huge write: just scan
    }
    for (u64 g = g0; g <= g1; ++g) {
        const u64 bit = g % kFilterBits;
        if (filter_[bit >> 6].load(std::memory_order_acquire) & (u64{1} << (bit & 63))) {
            return true;
        }
    }
    return false;
}

void GuestWriteRegistry::AddFilterBitsLocked(u64 base, u64 end) {
    const u64 g0 = base >> kGranuleShift;
    const u64 g1 = (end - 1) >> kGranuleShift;
    if (g1 - g0 >= kFilterBits) {
        for (auto& w : filter_) {
            w.store(~u64{0}, std::memory_order_release);
        }
        return;
    }
    for (u64 g = g0; g <= g1; ++g) {
        const u64 bit = g % kFilterBits;
        filter_[bit >> 6].fetch_or(u64{1} << (bit & 63), std::memory_order_release);
    }
}

void GuestWriteRegistry::RebuildFilterLocked() {
    for (auto& w : filter_) {
        w.store(0, std::memory_order_release);
    }
    for (const RangeIndex::Item& item : index_.Master()) {
        AddFilterBitsLocked(item.base, item.end);
    }
}

GuestWriteRegistry& GuestWriteRegistry::Instance() {
    static GuestWriteRegistry* const instance = new GuestWriteRegistry; // never destroyed: late guest callbacks at exit
    return *instance;
}

bool GuestWriteRegistry::Add(u64 guest_base, u64 size, WriteTracker::RangeId range, std::vector<PhysRun> phys) {
    guest_base &= kAddressMask;
    if (size == 0 || range == 0) {
        return false;
    }
    std::lock_guard lock(mutex_);
    if (const RangeIndex::Item* o = index_.FindOverlap(guest_base, guest_base + size)) {
        NVNVK_LOG_ERROR("guest write registry: range 0x%llx+0x%llx overlaps the registered range 0x%llx+0x%llx",
                        static_cast<unsigned long long>(guest_base), static_cast<unsigned long long>(size),
                        static_cast<unsigned long long>(o->base), static_cast<unsigned long long>(o->end - o->base));
        return false;
    }
    AddFilterBitsLocked(guest_base, guest_base + size); // before the range is published
    if (!index_.Insert(guest_base, guest_base + size, range)) {
        NVNVK_LOG_ERROR("guest write registry: cannot add a range (out of memory)");
        return false;
    }
    base_of_[range] = guest_base;
    count_.fetch_add(1, std::memory_order_release);
    static std::atomic<u32> logged{0};
    if (logged.fetch_add(1) < 64) {
        NVNVK_LOG_INFO("guest write registry: tracking pool range 0x%llx+0x%llx (%zu physical runs)",
                       static_cast<unsigned long long>(guest_base), static_cast<unsigned long long>(size), phys.size());
    }
    if (!phys.empty()) {
        phys_.push_back({range, guest_base, size, std::move(phys)});
    }
    return true;
}

void GuestWriteRegistry::Remove(WriteTracker::RangeId range) {
    std::lock_guard lock(mutex_);
    const auto it = base_of_.find(range);
    if (it == base_of_.end()) {
        return;
    }
    index_.Remove(it->second); // returns after the callbacks that may still hold the range are gone
    base_of_.erase(it);
    count_.fetch_sub(1, std::memory_order_release);
    RebuildFilterLocked();
    phys_.erase(std::remove_if(phys_.begin(), phys_.end(), [&](const PhysEntry& p) { return p.range == range; }), phys_.end());
}

void GuestWriteRegistry::OnHostWrite(u64 vaddr, u64 size) {
    if (count_.load(std::memory_order_acquire) == 0 || size == 0) {
        return;
    }
    vaddr &= kAddressMask;
    const u64 vend = vaddr + size;
    if (!MayOverlap(vaddr, vend)) {
        return;
    }
    host_writes_scanned_.fetch_add(1, std::memory_order_relaxed);
    const RangeIndex::Reader reader(index_);
    for (const RangeIndex::Item* s = reader.LowerOverlap(vaddr); s != reader.End() && s->base < vend; ++s) {
        const u64 lo = std::max(vaddr, s->base);
        const u64 hi = std::min(vend, s->end);
        WriteTracker::Instance().NoteHostWrite(s->value, lo - s->base, hi - lo);
        host_writes_hit_.fetch_add(1, std::memory_order_relaxed);
        host_write_pages_.fetch_add(((hi - 1) >> 12) - (lo >> 12) + 1, std::memory_order_relaxed);
    }
}

void GuestWriteRegistry::OnRemap(u64 vaddr, u64 size, WriteTracker::RemapKind kind, u64 physical) {
    remaps_.fetch_add(1, std::memory_order_relaxed);
    if (count_.load(std::memory_order_acquire) == 0 || size == 0) {
        return;
    }
    vaddr &= kAddressMask;
    const u64 vend = vaddr + size;
    {
        const RangeIndex::Reader reader(index_);
        for (const RangeIndex::Item* s = reader.LowerOverlap(vaddr); s != reader.End() && s->base < vend; ++s) {
            const u64 lo = std::max(vaddr, s->base);
            const u64 hi = std::min(vend, s->end);
            WriteTracker::Instance().NotifyRemap(s->value, lo - s->base, hi - lo, kind);
            remaps_hit_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (physical == 0 || kind == WriteTracker::RemapKind::Unmapped) {
        return;
    }
    // Aliasing: the same DRAM mapped at an address outside the tracked range that backs it. Guest stores through the alias
    // go through another arena mapping and are invisible to the tracker.
    std::lock_guard lock(mutex_);
    for (const PhysEntry& p : phys_) {
        if (vaddr >= p.guest_base && vend <= p.guest_base + p.guest_size) {
            continue; // remapped inside the range itself
        }
        for (const PhysRun& r : p.runs) {
            if (physical < r.physical + r.size && r.physical < physical + size) {
                if (alias_maps_.fetch_add(1, std::memory_order_relaxed) < 8) {
                    NVNVK_LOG_ERROR("guest write registry: guest range 0x%llx+0x%llx is mapped to DRAM 0x%llx+0x%llx that "
                                    "also backs the tracked pool range 0x%llx+0x%llx: stores through the alias are NOT "
                                    "tracked (texture content written there will not be noticed)",
                                    static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size),
                                    static_cast<unsigned long long>(physical), static_cast<unsigned long long>(size),
                                    static_cast<unsigned long long>(p.guest_base),
                                    static_cast<unsigned long long>(p.guest_size));
                }
                return;
            }
        }
    }
}

GuestWriteStats GuestWriteRegistry::GetStats() const {
    GuestWriteStats s{};
    s.host_writes_scanned = host_writes_scanned_.load();
    s.host_writes_hit = host_writes_hit_.load();
    s.host_write_pages = host_write_pages_.load();
    s.remaps = remaps_.load();
    s.remaps_hit = remaps_hit_.load();
    s.alias_maps = alias_maps_.load();
    s.ranges = count_.load();
    return s;
}

void GuestWriteRegistry::ResetStats() {
    host_writes_scanned_ = 0;
    host_writes_hit_ = 0;
    host_write_pages_ = 0;
    remaps_ = 0;
    remaps_hit_ = 0;
    alias_maps_ = 0;
}

} // namespace NvnVk::Tex
