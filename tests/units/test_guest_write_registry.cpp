// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Host-side guest writes (HLE file reads, kernel copies) and arena remaps reaching the CPU-write tracker through the guest
// write registry, plus the tracker's remap handling and its adaptive demotion of hot pages (see docs/texture-backing.md).
// "Arena" = the protected mapping the game stores through, "backing" = the second mapping of the same memory that
// Core::Memory::WriteBlock & friends write through.

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "nvn_vk_atomic_ref.h"
#include "test_framework.h"
#include "texture/guest_write_registry.h"
#include "texture/write_tracker.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

constexpr u64 kPage = 4096;
constexpr u64 kGuestBase = 0x10'0000'0000ull;

inline void Store(u8* p, u64 v) { ::NvnVk::AtomicRef<u64>(*reinterpret_cast<u64*>(p)).store(v, std::memory_order_relaxed); }
inline u64 Load(const u8* p) { return ::NvnVk::AtomicRef<u64>(*const_cast<u64*>(reinterpret_cast<const u64*>(p))).load(); }

/// memfd mapped twice: `arena` is tracked, `backing` is what the emulator's HLE writes through.
struct DoubleMap {
    int fd{-1};
    size_t n{};
    u8* arena{};
    u8* backing{};
    explicit DoubleMap(size_t pages) : n(pages * kPage) {
        fd = memfd_create("wt_hook", 0);
        if (fd < 0 || ftruncate(fd, static_cast<off_t>(n)) != 0) return;
        arena = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        backing = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        if (arena == MAP_FAILED) arena = nullptr;
        if (backing == MAP_FAILED) backing = nullptr;
    }
    ~DoubleMap() {
        if (arena) munmap(arena, n);
        if (backing) munmap(backing, n);
        if (fd >= 0) close(fd);
    }
    DoubleMap(const DoubleMap&) = delete;
    [[nodiscard]] bool ok() const { return arena && backing; }
};

/// Permission string ("rw-", "r--", "---") of the mapping containing `p` according to /proc/self/maps.
std::string PermAt(const void* p) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    std::string out = "?";
    if (!f) return out;
    char line[512];
    const auto a = reinterpret_cast<unsigned long long>(p);
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) == 3 && a >= lo && a < hi) {
            out.assign(perms, 3);
            break;
        }
    }
    std::fclose(f);
    return out;
}

WriteTracker& WT() { return WriteTracker::Instance(); }
GuestWriteRegistry& Reg() { return GuestWriteRegistry::Instance(); }

WriteTracker::RangeId RegisterExact(void* p, size_t n, bool clean = true) {
    RangeOptions o;
    o.readahead_pages = 1;
    o.assume_clean = clean;
    return WT().Register(p, n, o);
}

std::vector<u64> DirtyPages(WriteTracker::RangeId id, u64 size, u64& cursor) {
    std::vector<ByteRun> runs;
    WT().PollRuns(id, 0, size, cursor, runs);
    std::vector<u64> pages;
    for (auto& r : runs) {
        for (u64 o = r.offset & ~(kPage - 1); o < r.offset + r.len; o += kPage) pages.push_back(o / kPage);
    }
    return pages;
}

struct HotPolicyRestore {
    ~HotPolicyRestore() { WriteTracker::SetHotPolicy(0, 0, 8); }
};

} // namespace

TEST(GuestWriteHookSeesWritesThroughTheBackingMapping) {
    DoubleMap m(32);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(id != 0);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0, cur2 = 0;
    CHECK(DirtyPages(id, m.n, cur).empty() == true); // assume_clean
    CHECK(DirtyPages(id, m.n, cur2).empty() == true);

    // What the HLE file service does: a block written through the backing mapping. Without the hook nobody notices.
    const auto f0 = WT().GetStats().faults;
    std::memset(m.backing + 3 * kPage + 100, 0xAB, 3 * kPage);
    CHECK_EQ(WT().GetStats().faults, f0);
    CHECK(DirtyPages(id, m.n, cur).empty()); // the bug this hook fixes: stale

    // ... the hook (Core::Memory::WriteBlock -> observer -> registry) reports it after the data landed.
    Reg().OnHostWrite(kGuestBase + 3 * kPage + 100, 3 * kPage);
    auto d = DirtyPages(id, m.n, cur);
    CHECK((d == std::vector<u64>{3, 4, 5, 6}));
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK((DirtyPages(id, m.n, cur2) == std::vector<u64>{3, 4, 5, 6})); // every consumer sees it
    CHECK(Load(m.arena + 4 * kPage) == 0xABABABABABABABABull);

    // writes outside / straddling the range are clipped, unrelated addresses do nothing
    const auto s0 = Reg().GetStats();
    Reg().OnHostWrite(kGuestBase - 5 * kPage, 3 * kPage);
    Reg().OnHostWrite(kGuestBase + m.n, 3 * kPage);
    Reg().OnHostWrite(0x7000'0000'0000ull, 4096);
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK_EQ(Reg().GetStats().host_writes_hit, s0.host_writes_hit);
    Reg().OnHostWrite(kGuestBase - kPage, 2 * kPage); // first page of the range
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{0}));
    Reg().OnHostWrite(kGuestBase + m.n - 8, 4 * kPage); // last page
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{31}));
    Reg().OnHostWrite(kGuestBase + 7 * kPage, 0); // empty write
    CHECK(DirtyPages(id, m.n, cur).empty());

    // a write after Remove() is ignored and nothing dangles
    Reg().Remove(id);
    Reg().OnHostWrite(kGuestBase, m.n);
    WT().Unregister(id);
}

TEST(GuestWriteRegistryTwoRangesAndOverlapRejected) {
    DoubleMap a(8), b(8);
    CHECK(a.ok() && b.ok());
    if (!a.ok() || !b.ok()) return;
    const auto ia = RegisterExact(a.arena, a.n);
    const auto ib = RegisterExact(b.arena, b.n);
    CHECK(ia != 0 && ib != 0);
    CHECK(Reg().Add(kGuestBase, a.n, ia));
    CHECK(Reg().Add(kGuestBase + 16 * kPage, b.n, ib));
    CHECK(!Reg().Add(kGuestBase + 4 * kPage, 8 * kPage, 12345)); // overlaps the first range
    u64 ca = 0, cb = 0;
    CHECK(DirtyPages(ia, a.n, ca).empty() && DirtyPages(ib, b.n, cb).empty());
    // one write spanning the gap between the two ranges
    Reg().OnHostWrite(kGuestBase + 6 * kPage, 12 * kPage);
    CHECK((DirtyPages(ia, a.n, ca) == std::vector<u64>{6, 7}));
    CHECK((DirtyPages(ib, b.n, cb) == std::vector<u64>{0, 1}));
    Reg().Remove(ia);
    Reg().OnHostWrite(kGuestBase + 6 * kPage, 12 * kPage); // a is gone, b still tracked
    CHECK((DirtyPages(ib, b.n, cb) == std::vector<u64>{0, 1}));
    Reg().Remove(ib);
    WT().Unregister(ia);
    WT().Unregister(ib);
}

TEST(GuestWriteRegistryRemoveWaitsForCallbacks) {
    // hammer OnHostWrite from several threads while the range is removed and unregistered: no stale RangeId use, no crash
    for (int round = 0; round < 20; ++round) {
        DoubleMap m(16);
        CHECK(m.ok());
        if (!m.ok()) return;
        const auto id = RegisterExact(m.arena, m.n);
        CHECK(Reg().Add(kGuestBase, m.n, id));
        std::atomic<bool> stop{false};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t) {
            th.emplace_back([&, t] {
                u64 i = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    Reg().OnHostWrite(kGuestBase + ((i++ + t) % 16) * kPage, 64);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        Reg().Remove(id);
        WT().Unregister(id); // stale-id use by a late callback would log "invalid/stale RangeId" and is a bug here
        stop = true;
        for (auto& t : th) t.join();
    }
}

TEST(GuestWriteRemapMapRwOverArmedPagesIsNotStale) {
    DoubleMap m(16);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK(PermAt(m.arena + 2 * kPage) == "r--"); // armed

    // svc MapMemory: Core::Memory::MapMemoryRegion mmaps RW over the arena (MAP_FIXED): the tracker's PROT_READ is gone
    void* r = mmap(m.arena + 2 * kPage, 4 * kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, m.fd, 2 * kPage);
    CHECK(r != MAP_FAILED);
    CHECK(PermAt(m.arena + 3 * kPage) == "rw-");
    const auto f0 = WT().GetStats().faults;
    Store(m.arena + 3 * kPage, 1); // no fault: the page is silently untracked now
    CHECK_EQ(WT().GetStats().faults, f0);
    CHECK(DirtyPages(id, m.n, cur).empty()); // stale without the notification

    Reg().OnRemap(kGuestBase + 2 * kPage, 4 * kPage, WriteTracker::RemapKind::MappedReadWrite, 0xdead000);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2, 3, 4, 5})); // the new content must be re-read
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK(PermAt(m.arena + 3 * kPage) == "r--"); // armed again by the Poll above
    CHECK(PermAt(m.arena + 7 * kPage) == "r--"); // pages outside untouched
    Store(m.arena + 3 * kPage, 2);               // tracked again
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{3}));
    Reg().Remove(id);
    WT().Unregister(id);
}

TEST(GuestWriteRemapUnmapDetachesPagesAndKeepsTheHole) {
    DoubleMap m(16);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0, other = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK(DirtyPages(id, m.n, other).empty());
    const auto st0 = WT().GetStats();

    // svc UnmapMemory: arena pages 4..7 become a PROT_NONE hole
    void* r = mmap(m.arena + 4 * kPage, 4 * kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    CHECK(r != MAP_FAILED);
    Reg().OnRemap(kGuestBase + 4 * kPage, 4 * kPage, WriteTracker::RemapKind::Unmapped, 0);
    CHECK_EQ(WT().GetStats().pages_detached, st0.pages_detached + 4);
    // detached pages always report dirty, are never armed (no mprotect over the hole), the rest stays tracked
    auto d = DirtyPages(id, m.n, cur);
    CHECK((d == std::vector<u64>{4, 5, 6, 7}));
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{4, 5, 6, 7}));
    CHECK(PermAt(m.arena + 5 * kPage) == "---");
    CHECK(PermAt(m.arena + 3 * kPage) == "r--");
    CHECK(PermAt(m.arena + 8 * kPage) == "r--");
    // polling only the live pages is clean
    std::vector<ByteRun> runs;
    CHECK_EQ(WT().PollRuns(id, 0, 4 * kPage, other, runs), size_t{0});
    // a store to a live page still faults and is tracked; MarkDirty on the hole does nothing harmful
    Store(m.arena + kPage, 7);
    CHECK_EQ(WT().PollRuns(id, 0, 4 * kPage, other, runs), size_t{1});
    WT().MarkDirty(id, 4 * kPage, 4 * kPage);
    CHECK(PermAt(m.arena + 5 * kPage) == "---");

    // Unregister (and Disarm) must not turn the hole writable
    WT().Disarm(id);
    CHECK(PermAt(m.arena + 5 * kPage) == "---");
    CHECK(PermAt(m.arena + 0) == "rw-");
    WT().Arm(id);
    Reg().Remove(id);
    WT().Unregister(id);
    CHECK(PermAt(m.arena + 5 * kPage) == "---");
    CHECK(PermAt(m.arena + 3 * kPage) == "rw-");
    // the guest maps it again afterwards: a fresh range registered later works as usual
    void* r2 = mmap(m.arena + 4 * kPage, 4 * kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, m.fd, 4 * kPage);
    CHECK(r2 != MAP_FAILED);
    const auto id2 = RegisterExact(m.arena, m.n);
    CHECK(id2 != 0);
    WT().Unregister(id2);
}

TEST(GuestWriteRemapProtectReadOnlyDetaches) {
    DoubleMap m(8);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    // svc SetMemoryPermission(R): not ours to make writable ever again
    CHECK(mprotect(m.arena + 2 * kPage, kPage, PROT_READ) == 0);
    Reg().OnRemap(kGuestBase + 2 * kPage, kPage, WriteTracker::RemapKind::MappedOther, 0);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    WT().Disarm(id);
    CHECK(PermAt(m.arena + 2 * kPage) == "r--");
    CHECK(PermAt(m.arena + 3 * kPage) == "rw-");
    WT().Arm(id);
    (void)DirtyPages(id, m.n, cur); // Arm restamps every page: resynchronise the cursor
    // back to RW (guest SetMemoryPermission(RW)): tracked again
    CHECK(mprotect(m.arena + 2 * kPage, kPage, PROT_READ | PROT_WRITE) == 0);
    Reg().OnRemap(kGuestBase + 2 * kPage, kPage, WriteTracker::RemapKind::MappedReadWrite, 0);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    CHECK(DirtyPages(id, m.n, cur).empty());
    CHECK(PermAt(m.arena + 2 * kPage) == "r--");
    Reg().Remove(id);
    WT().Unregister(id);
    CHECK(PermAt(m.arena + 2 * kPage) == "rw-");
}

TEST(GuestWriteRegistryDetectsAliasMaps) {
    DoubleMap m(8);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    // the pool's physical backing = the backing mapping
    CHECK(Reg().Add(kGuestBase, m.n, id, {{reinterpret_cast<u64>(m.backing), m.n}}));
    const auto a0 = Reg().GetStats().alias_maps;
    // remap inside the range itself: not an alias
    Reg().OnRemap(kGuestBase + kPage, kPage, WriteTracker::RemapKind::MappedReadWrite, reinterpret_cast<u64>(m.backing) + kPage);
    CHECK_EQ(Reg().GetStats().alias_maps, a0);
    // unrelated memory elsewhere: not an alias
    Reg().OnRemap(0x5000'0000, kPage, WriteTracker::RemapKind::MappedReadWrite, reinterpret_cast<u64>(m.backing) + 64 * kPage);
    CHECK_EQ(Reg().GetStats().alias_maps, a0);
    // the same memory at another guest address: alias
    Reg().OnRemap(0x6000'0000, 2 * kPage, WriteTracker::RemapKind::MappedReadWrite, reinterpret_cast<u64>(m.backing) + 3 * kPage);
    CHECK_EQ(Reg().GetStats().alias_maps, a0 + 1);
    Reg().Remove(id);
    WT().Unregister(id);
}

// ---- hot page demotion ---------------------------------------------------------------------------------------------

TEST(HotPageDemotionByFaultsPerEpoch) {
    HotPolicyRestore restore;
    WriteTracker::SetHotPolicy(3, 0, 2);
    DoubleMap m(8);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    u64 cur = 0, cur2 = 0;
    CHECK(DirtyPages(id, m.n, cur).empty() && DirtyPages(id, m.n, cur2).empty());
    const auto st0 = WT().GetStats();
    // the same page written, polled, written ...: faults 1 and 2 are ordinary, the third demotes the page
    for (int i = 0; i < 3; ++i) {
        Store(m.arena + 2 * kPage, 100 + i);
        CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    }
    auto st = WT().GetStats();
    CHECK_EQ(st.faults, st0.faults + 3);
    CHECK_EQ(st.hot_demotions, st0.hot_demotions + 1);
    CHECK_EQ(st.hot_pages, st0.hot_pages + 1);
    CHECK(PermAt(m.arena + 2 * kPage) == "rw-");
    // from now on no more faults: the page is validated by its content
    const auto f1 = WT().GetStats().faults;
    // (the Poll of the demoting iteration above already hashed the page: no baseline hash -> reported changed)
    CHECK(DirtyPages(id, m.n, cur).empty()); // unchanged
    Store(m.arena + 2 * kPage, 7);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    CHECK(DirtyPages(id, m.n, cur).empty());
    Store(m.arena + 2 * kPage, 7); // identical bytes: not a change
    CHECK(DirtyPages(id, m.n, cur).empty());
    Store(m.arena + 2 * kPage, 8);
    CHECK_EQ(WT().GetStats().faults, f1);
    // a consumer with an older cursor still gets the data it has not seen (stamps), exactly once
    CHECK((DirtyPages(id, m.n, cur2) == std::vector<u64>{2}));
    CHECK(DirtyPages(id, m.n, cur2).empty());
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    // software hint on a demoted page (bytes written through another mapping + hint): reported even if the hash matches
    CHECK(DirtyPages(id, m.n, cur).empty());
    WT().MarkDirty(id, 2 * kPage, 16);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{2}));
    CHECK((DirtyPages(id, m.n, cur2) == std::vector<u64>{2}));
    // other pages of the range stay tracked by mprotect
    CHECK(PermAt(m.arena + 3 * kPage) == "r--");
    st = WT().GetStats();
    CHECK(st.hot_hash_pages > st0.hot_hash_pages);
    WT().Unregister(id);
    CHECK_EQ(WT().GetStats().hot_pages, st0.hot_pages); // gauge restored
}

TEST(HotPageCoolsDownAndIsArmedAgain) {
    HotPolicyRestore restore;
    WriteTracker::SetHotPolicy(2, 0, 3);
    DoubleMap m(4);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    const auto st0 = WT().GetStats();
    Store(m.arena, 1);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{0}));
    Store(m.arena, 2); // 2nd fault in the epoch: demoted
    CHECK_EQ(WT().GetStats().hot_demotions, st0.hot_demotions + 1);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{0}));
    CHECK(DirtyPages(id, m.n, cur).empty());
    for (int e = 0; e < 3; ++e) {
        WT().AdvanceEpoch();
        CHECK(DirtyPages(id, m.n, cur).empty());
    }
    // 3 quiet epochs: armed again (read-only) without losing a write that races the promotion window
    CHECK_EQ(WT().GetStats().hot_promotions, st0.hot_promotions + 1);
    CHECK_EQ(WT().GetStats().hot_pages, st0.hot_pages);
    CHECK(PermAt(m.arena) == "r--");
    const auto f = WT().GetStats().faults;
    Store(m.arena, 3);
    CHECK_EQ(WT().GetStats().faults, f + 1);
    CHECK((DirtyPages(id, m.n, cur) == std::vector<u64>{0}));
    WT().Unregister(id);
}

TEST(HotPageDemotionByConsecutiveEpochs) {
    HotPolicyRestore restore;
    WriteTracker::SetHotPolicy(0, 4, 100);
    DoubleMap m(4);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    const auto st0 = WT().GetStats();
    // a page written once per frame (per-frame dynamic texture) in 4 consecutive frames; a page written every other
    // frame never qualifies
    for (int frame = 0; frame < 4; ++frame) {
        Store(m.arena + 1 * kPage, frame + 1);
        if (frame % 2 == 0) Store(m.arena + 2 * kPage, frame + 1);
        CHECK(!DirtyPages(id, m.n, cur).empty());
        WT().AdvanceEpoch();
    }
    const auto st = WT().GetStats();
    CHECK_EQ(st.hot_demotions, st0.hot_demotions + 1);
    CHECK(PermAt(m.arena + 1 * kPage) == "rw-");
    CHECK(PermAt(m.arena + 2 * kPage) == "r--");
    WT().Unregister(id);
}

TEST(HotPageRemapAndDisarmKeepTheGauge) {
    HotPolicyRestore restore;
    WriteTracker::SetHotPolicy(2, 0, 100);
    DoubleMap m(8);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    const auto st0 = WT().GetStats();
    for (int page = 0; page < 3; ++page) {
        Store(m.arena + page * kPage, 1);
        CHECK(!DirtyPages(id, m.n, cur).empty());
        Store(m.arena + page * kPage, 2);
        CHECK(!DirtyPages(id, m.n, cur).empty());
    }
    CHECK_EQ(WT().GetStats().hot_pages, st0.hot_pages + 3);
    // page 0 unmapped, page 1 re-mapped RW: both leave the Hot state
    void* r = mmap(m.arena, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    CHECK(r != MAP_FAILED);
    Reg().OnRemap(kGuestBase, kPage, WriteTracker::RemapKind::Unmapped, 0);
    void* r1 = mmap(m.arena + kPage, kPage, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, m.fd, kPage);
    CHECK(r1 != MAP_FAILED);
    Reg().OnRemap(kGuestBase + kPage, kPage, WriteTracker::RemapKind::MappedReadWrite, 0);
    CHECK_EQ(WT().GetStats().hot_pages, st0.hot_pages + 1);
    WT().Disarm(id);
    CHECK_EQ(WT().GetStats().hot_pages, st0.hot_pages);
    Reg().Remove(id);
    WT().Unregister(id);
}

TEST(GuestWriteRegistryFilterHasNoFalseNegatives) {
    // ranges straddling 2 MiB granule borders (and granule aliases: +16 GiB maps to the same filter bit), random writes of all
    // sizes: every write overlapping a range must dirty exactly the overlapped pages, whatever the pre-filter does
    constexpr int kRanges = 6;
    constexpr u64 kPages = 64;
    std::vector<std::unique_ptr<DoubleMap>> maps;
    std::vector<WriteTracker::RangeId> ids;
    std::vector<u64> bases;
    for (int i = 0; i < kRanges; ++i) {
        maps.push_back(std::make_unique<DoubleMap>(kPages));
        CHECK(maps.back()->ok());
        if (!maps.back()->ok()) return;
        ids.push_back(RegisterExact(maps.back()->arena, maps.back()->n));
        const u64 granule_border = (u64{37} + 5 * i + (i % 2 ? u64{1} << 13 : 0)) << 21; // odd ones alias a filter bit of the even ones
        bases.push_back(granule_border - (kPages / 2) * kPage);
        CHECK(Reg().Add(bases.back(), kPages * kPage, ids.back()));
    }
    std::vector<u64> cur(kRanges, 0);
    for (int i = 0; i < kRanges; ++i) CHECK(DirtyPages(ids[i], kPages * kPage, cur[i]).empty());
    std::mt19937_64 rng(11);
    for (int iter = 0; iter < 3000; ++iter) {
        const int r = static_cast<int>(rng() % kRanges);
        const u64 lo = bases[r] - 40 * kPage;
        const u64 vaddr = lo + rng() % ((kPages + 80) * kPage);
        const u64 size = 1 + (rng() % 4 == 0 ? rng() % (200 * kPage) : rng() % 3000);
        Reg().OnHostWrite(vaddr, size);
        for (int i = 0; i < kRanges; ++i) {
            std::vector<u64> expect;
            for (u64 pg = 0; pg < kPages; ++pg) {
                const u64 pa = bases[i] + pg * kPage;
                if (vaddr < pa + kPage && pa < vaddr + size) expect.push_back(pg);
            }
            CHECK(DirtyPages(ids[i], kPages * kPage, cur[i]) == expect);
        }
        if (iter == 1500) { // remove one range: the filter is rebuilt, the others keep working
            Reg().Remove(ids[2]);
            WT().Unregister(ids[2]);
            ids[2] = 0;
            bases[2] = 1ull << 44; // far away: never written again
            maps[2].reset();
            maps[2] = std::make_unique<DoubleMap>(kPages);
            ids[2] = RegisterExact(maps[2]->arena, maps[2]->n);
            CHECK(Reg().Add(bases[2], kPages * kPage, ids[2]));
            cur[2] = 0;
            CHECK(DirtyPages(ids[2], kPages * kPage, cur[2]).empty());
        }
    }
    for (int i = 0; i < kRanges; ++i) {
        Reg().Remove(ids[i]);
        WT().Unregister(ids[i]);
    }
}

TEST(GuestWriteRegistryHotPathCost) {
    // The observer is called for every Core::Memory write of the application (~10^3..10^6 per second): a miss must stay a
    // few ns, a hit (MarkDirty of 1 armed page) well below a fault.
    DoubleMap m(64);
    CHECK(m.ok());
    if (!m.ok()) return;
    const auto id = RegisterExact(m.arena, m.n);
    CHECK(Reg().Add(kGuestBase, m.n, id));
    u64 cur = 0;
    CHECK(DirtyPages(id, m.n, cur).empty());
    constexpr int kN = 2'000'000;
    auto ns_per = [&](auto&& fn) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kN; ++i) fn(i);
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / kN;
    };
    const double miss = ns_per([&](int i) { Reg().OnHostWrite(0x7f00'0000'0000ull + (i & 0xffff) * 8, 8); });
    const double near_miss = ns_per([&](int i) { Reg().OnHostWrite(kGuestBase + m.n + 64 * kPage + (i & 0xff) * 8, 8); }); // same granule
    const double hit = ns_per([&](int i) { Reg().OnHostWrite(kGuestBase + (i % 64) * kPage, 8); });
    std::fprintf(stderr, "  OnHostWrite: miss %.1f ns, same-granule miss %.1f ns, hit (MarkDirty) %.1f ns\n", miss, near_miss, hit);
    CHECK(miss < 500.0 && hit < 5000.0);
    Reg().Remove(id);
    WT().Unregister(id);
}

// ---- watch-word write barrier (the recompiled game's stores) ---------------------------------------------------------
// The recompiled code stores through the page table (the backing mapping) and sends a store to the host (Core::Memory ->
// HostMemoryObserver) only when the page's watch word is nonzero; the tracker arms pages by setting a bit of that word.

namespace {

struct FakeEntry {
    u64 ptr, block, addr;
    std::atomic<u64> watch;
};
static_assert(sizeof(FakeEntry) == 32);

struct WatchedMap {
    DoubleMap m;
    std::vector<FakeEntry> table;
    std::atomic<u64> hook_calls{0};
    static constexpr u64 kBit = 2;
    explicit WatchedMap(size_t pages) : m(pages), table(pages) {
        for (auto& e : table) e.watch.store(0);
    }
    RangeOptions Options(bool clean = true) {
        RangeOptions o;
        o.readahead_pages = 1;
        o.assume_clean = clean;
        o.watch = {&table[0].watch, sizeof(FakeEntry), kBit};
        return o;
    }
    /// What recomp_store64 + HostStore do: watched page -> the host write path (store, then the observer), else inline.
    void GuestStore(u64 off, u64 v) {
        Store(m.backing + off, v);
        // store -> watch-word load is a Dekker pair with the tracker's arm/poll side: without a full fence the store can still sit in the
        // store buffer while the watch word reads as clear (x86 StoreLoad reordering) and the page is missed (the test flaked ~3 % under load)
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (table[off / kPage].watch.load(std::memory_order_relaxed) != 0) {
            hook_calls.fetch_add(1);
            Reg().OnHostWrite(kGuestBase + off, 8);
        }
    }
    [[nodiscard]] bool Watched(u64 page) const { return (table[page].watch.load() & kBit) != 0; }
};

} // namespace

TEST(WatchWordGuestStoresAreTracked) {
    WatchedMap w(16);
    CHECK(w.m.ok());
    if (!w.m.ok()) return;
    const auto id = WT().Register(w.m.arena, w.m.n, w.Options());
    CHECK(id != 0);
    CHECK(Reg().Add(kGuestBase, w.m.n, id));
    for (u64 p = 0; p < 16; ++p) CHECK(w.Watched(p)); // armed pages are watched
    u64 cur = 0, cur2 = 0;
    CHECK(DirtyPages(id, w.m.n, cur).empty() && DirtyPages(id, w.m.n, cur2).empty());
    const auto f0 = WT().GetStats().faults;

    w.GuestStore(3 * kPage + 8, 1); // first store: slow path, reported
    CHECK_EQ(w.hook_calls.load(), u64{1});
    CHECK(!w.Watched(3));
    w.GuestStore(3 * kPage + 16, 2); // page opened: inline from now on
    w.GuestStore(3 * kPage + 24, 3);
    CHECK_EQ(w.hook_calls.load(), u64{1});
    CHECK_EQ(WT().GetStats().faults, f0); // no SIGSEGV involved: stores go through the backing mapping
    CHECK((DirtyPages(id, w.m.n, cur) == std::vector<u64>{3}));
    CHECK(w.Watched(3)); // the Poll armed it again
    CHECK((DirtyPages(id, w.m.n, cur2) == std::vector<u64>{3}));
    CHECK(DirtyPages(id, w.m.n, cur).empty());
    w.GuestStore(3 * kPage + 8, 9);
    CHECK_EQ(w.hook_calls.load(), u64{2});
    CHECK((DirtyPages(id, w.m.n, cur) == std::vector<u64>{3}));
    // pages of other windows are untouched; a store through the arena still faults and clears the watch bit too
    CHECK(w.Watched(5));
    Store(w.m.arena + 5 * kPage, 7);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    CHECK(!w.Watched(5));
    CHECK((DirtyPages(id, w.m.n, cur) == std::vector<u64>{5}));

    Reg().Remove(id);
    WT().Unregister(id);
    for (u64 p = 0; p < 16; ++p) CHECK(!w.Watched(p)); // Unregister leaves no watch bit behind
}

TEST(WatchWordRemapAndDemotion) {
    HotPolicyRestore restore;
    WriteTracker::SetHotPolicy(3, 0, 100);
    WatchedMap w(8);
    CHECK(w.m.ok());
    if (!w.m.ok()) return;
    const auto id = WT().Register(w.m.arena, w.m.n, w.Options());
    CHECK(Reg().Add(kGuestBase, w.m.n, id));
    u64 cur = 0;
    CHECK(DirtyPages(id, w.m.n, cur).empty());
    // a page written once per Poll cycle three times in one epoch is demoted: stays unwatched and RW, hash validated
    for (int i = 0; i < 3; ++i) {
        w.GuestStore(2 * kPage, 10 + i);
        CHECK((DirtyPages(id, w.m.n, cur) == std::vector<u64>{2}));
    }
    CHECK(!w.Watched(2));
    CHECK(PermAt(w.m.arena + 2 * kPage) == "rw-");
    const auto calls = w.hook_calls.load();
    w.GuestStore(2 * kPage, 99); // no hook any more
    CHECK_EQ(w.hook_calls.load(), calls);
    CHECK((DirtyPages(id, w.m.n, cur) == std::vector<u64>{2})); // found by its hash
    CHECK(DirtyPages(id, w.m.n, cur).empty());
    // unmap / remap clear the bits
    CHECK(w.Watched(4));
    void* r = mmap(w.m.arena + 4 * kPage, kPage, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    CHECK(r != MAP_FAILED);
    Reg().OnRemap(kGuestBase + 4 * kPage, kPage, WriteTracker::RemapKind::Unmapped, 0);
    CHECK(!w.Watched(4));
    Reg().Remove(id);
    WT().Unregister(id);
}

TEST(WatchWordConcurrentStoresAreNeverLost) {
    // 4 guest threads store increasing counters through the watch barrier while a consumer polls and copies dirty pages: at
    // quiescence the copy must equal memory (a store the barrier missed would leave a stale page forever)
    constexpr u64 kPages = 64;
    for (int round = 0; round < 40; ++round) {
        WatchedMap w(kPages);
        CHECK(w.m.ok());
        if (!w.m.ok()) return;
        const auto id = WT().Register(w.m.arena, w.m.n, w.Options(false));
        CHECK(Reg().Add(kGuestBase, w.m.n, id));
        std::vector<u64> shadow(kPages * 4, ~u64{0});
        u64 cur = 0;
        auto sync = [&] {
            std::vector<ByteRun> runs;
            WT().PollRuns(id, 0, w.m.n, cur, runs);
            for (auto& r : runs)
                for (u64 o = r.offset & ~(kPage - 1); o < r.offset + r.len; o += kPage)
                    for (int s = 0; s < 4; ++s) shadow[o / kPage * 4 + s] = Load(w.m.backing + o + s * 8);
        };
        std::atomic<bool> stop{false};
        std::vector<std::thread> th;
        for (int t = 0; t < 4; ++t) {
            th.emplace_back([&, t] {
                std::mt19937 rng(round * 7 + t);
                u64 n = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    w.GuestStore((rng() % kPages) * kPage + t * 8, ++n);
                }
            });
        }
        std::thread consumer([&] {
            while (!stop.load(std::memory_order_relaxed)) sync();
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(6));
        stop = true;
        for (auto& t : th) t.join();
        consumer.join();
        sync();
        sync();
        bool equal = true;
        for (u64 p = 0; p < kPages; ++p)
            for (int s = 0; s < 4; ++s) equal &= shadow[p * 4 + s] == Load(w.m.backing + p * kPage + s * 8);
        CHECK(equal);
        Reg().Remove(id);
        WT().Unregister(id);
    }
}
