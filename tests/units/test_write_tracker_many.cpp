// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Tests of the dynamic range tables (RangeIndex, WriteTracker, GuestWriteRegistry) with far more ranges than the old fixed tables
// (1024 / 4096) could hold, the refusal limit, and the content-hashing fallback source.

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "nvn_vk_atomic_ref.h"
#include "test_framework.h"
#include "texture/guest_write_registry.h"
#include "texture/hash_poll_source.h"
#include "texture/range_index.h"
#include "texture/write_tracker.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

constexpr u64 kPg = 4096;

struct Arena {
    u8* p{};
    size_t n{};
    explicit Arena(size_t pages) : n(pages * kPg) {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        p = m == MAP_FAILED ? nullptr : static_cast<u8*>(m);
    }
    ~Arena() {
        if (p) munmap(p, n);
    }
    Arena(const Arena&) = delete;
};

inline void St(u8* p, u64 v) { ::NvnVk::AtomicRef<u64>(*reinterpret_cast<u64*>(p)).store(v, std::memory_order_relaxed); }
inline u64 Ld(const u8* p) {
    return ::NvnVk::AtomicRef<u64>(*const_cast<u64*>(reinterpret_cast<const u64*>(p))).load(std::memory_order_relaxed);
}

WriteTracker& WT() { return WriteTracker::Instance(); }

/// Range i of the layout: 1..3 pages, separated by one unregistered gap page.
struct Layout {
    std::vector<u64> first_page;
    std::vector<u64> pages;
    u64 total_pages{};
    explicit Layout(u32 count) {
        u64 at = 0;
        for (u32 i = 0; i < count; ++i) {
            const u64 np = 1 + (i * 7 + i / 3) % 3;
            first_page.push_back(at);
            pages.push_back(np);
            at += np + 1;
        }
        total_pages = at;
    }
};

std::vector<u64> DirtyOf(WriteTracker::RangeId id, u64 size, u64& cursor) {
    std::vector<ByteRun> runs;
    WT().PollRuns(id, 0, size, cursor, runs);
    std::vector<u64> pages;
    for (const auto& r : runs) {
        for (u64 o = r.offset; o < r.offset + r.len; o += kPg) pages.push_back(o / kPg);
    }
    return pages;
}

} // namespace

TEST(RangeIndexMatchesReferenceMap) {
    RangeIndex idx;
    std::map<u64, std::pair<u64, u32>> ref; // base -> (end, value)
    std::mt19937_64 rng(1234);
    for (int step = 0; step < 30000; ++step) {
        const u64 base = (rng() % 200000) * 16;
        const u64 end = base + (1 + rng() % 8) * 16;
        const u32 value = static_cast<u32>(rng());
        bool overlap = false;
        auto it = ref.upper_bound(base);
        if (it != ref.begin() && std::prev(it)->second.first > base) overlap = true;
        if (it != ref.end() && it->first < end) overlap = true;
        if (rng() % 3 != 0) {
            const bool ok = idx.Insert(base, end, value);
            CHECK_EQ(ok, !overlap);
            if (ok) ref[base] = {end, value};
        } else if (!ref.empty()) {
            auto victim = ref.lower_bound(rng() % 3200000);
            if (victim == ref.end()) victim = ref.begin();
            CHECK(idx.Remove(victim->first));
            ref.erase(victim);
        }
    }
    CHECK_EQ(idx.Size(), ref.size());
    const RangeIndex::Reader r(idx);
    for (int i = 0; i < 100000; ++i) {
        const u64 a = rng() % 3200000;
        auto it = ref.upper_bound(a);
        const RangeIndex::Item* want = nullptr;
        u32 want_value = 0;
        if (it != ref.begin() && a < std::prev(it)->second.first) {
            want = reinterpret_cast<const RangeIndex::Item*>(1);
            want_value = std::prev(it)->second.second;
        }
        const RangeIndex::Item* got = r.Find(a);
        CHECK_EQ(got != nullptr, want != nullptr);
        if (got && want) CHECK_EQ(got->value, want_value);
    }
}

TEST(RangeIndexConcurrentReadersDuringChurn) {
    RangeIndex idx;
    // stable ranges 0..999 are never touched; the writer churns the odd ones above
    for (u32 i = 0; i < 1000; ++i) CHECK(idx.Insert(u64{i} * 1024, u64{i} * 1024 + 512, i));
    std::atomic<bool> stop{false};
    std::atomic<u64> bad{0}, lookups{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t] {
            std::mt19937_64 rng(77 + t);
            while (!stop.load()) {
                const RangeIndex::Reader r(idx);
                const u32 i = static_cast<u32>(rng() % 1000);
                const RangeIndex::Item* it = r.Find(u64{i} * 1024 + rng() % 512);
                if (!it || it->value != i) bad.fetch_add(1);
                if (r.Find(u64{i} * 1024 + 512 + rng() % 512)) bad.fetch_add(1); // gap
                lookups.fetch_add(1);
            }
        });
    }
    std::mt19937_64 rng(5);
    for (int step = 0; step < 20000; ++step) {
        const u64 base = (1000 + rng() % 5000) * 1024;
        if (rng() & 1) idx.Insert(base, base + 256, 9999);
        else idx.Remove(base);
    }
    stop.store(true);
    for (auto& th : readers) th.join();
    CHECK_EQ(bad.load(), u64{0});
    CHECK(lookups.load() > 1000);
}

TEST(WriteTrackerFarMoreRangesThanTheOldTable) {
    constexpr u32 kN = 12000;
    const Layout lay(kN);
    Arena a(lay.total_pages + 4);
    CHECK(a.p != nullptr);
    const auto before = WT().GetStats();
    std::vector<WriteTracker::RangeId> ids(kN);
    for (u32 i = 0; i < kN; ++i) {
        RangeOptions o;
        o.readahead_pages = 1;
        o.verify_mapping = (i % 1000) == 0; // /proc/self/maps parsing for every range would dominate the test
        ids[i] = WT().Register(a.p + lay.first_page[i] * kPg, lay.pages[i] * kPg, o);
        CHECK(ids[i] != 0);
    }
    auto st = WT().GetStats();
    CHECK(st.registered_ranges >= before.registered_ranges + kN);
    CHECK(st.peak_ranges >= kN);
    CHECK_EQ(st.register_refused, before.register_refused);
    {
        std::vector<WriteTracker::RangeId> sorted = ids;
        std::sort(sorted.begin(), sorted.end());
        CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    }
    // initial poll: everything dirty; then clean and armed
    std::vector<u64> cursor(kN, 0);
    for (u32 i = 0; i < kN; ++i) {
        const auto d = DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]);
        CHECK_EQ(d.size(), size_t{lay.pages[i]});
    }
    // 4 writer threads store into every range (faults), one thread churns Unregister/Register of its own ranges
    std::atomic<u64> write_errors{0};
    std::vector<std::thread> th;
    constexpr int kWriters = 4;
    for (int t = 0; t < kWriters; ++t) {
        th.emplace_back([&, t] {
            for (u32 i = t; i < kN; i += kWriters + 1) { // the 5th residue class belongs to the churn thread
                for (u64 pg = 0; pg < lay.pages[i]; ++pg) {
                    u8* p = a.p + (lay.first_page[i] + pg) * kPg + 64;
                    St(p, 0xA000 + i);
                    if (Ld(p) != 0xA000 + i) write_errors.fetch_add(1);
                }
            }
        });
    }
    th.emplace_back([&] {
        for (u32 i = kWriters; i < kN; i += kWriters + 1) {
            WT().Unregister(ids[i]);
            RangeOptions o;
            o.readahead_pages = 1;
            o.verify_mapping = false;
            ids[i] = WT().Register(a.p + lay.first_page[i] * kPg, lay.pages[i] * kPg, o);
            if (ids[i] == 0) write_errors.fetch_add(1);
            cursor[i] = 0;
            St(a.p + lay.first_page[i] * kPg + 128, 0xB000 + i);
        }
    });
    for (auto& t : th) t.join();
    CHECK_EQ(write_errors.load(), u64{0});
    // every page written by a writer thread is reported dirty exactly there; the churned ranges report dirty (fresh)
    for (u32 i = 0; i < kN; ++i) {
        const auto d = DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]);
        if (i % (kWriters + 1) == kWriters) {
            CHECK(!d.empty());
        } else {
            CHECK_EQ(d.size(), size_t{lay.pages[i]});
        }
        for (u64 pg = 0; pg < lay.pages[i]; ++pg) {
            if (i % (kWriters + 1) != kWriters) CHECK(Ld(a.p + (lay.first_page[i] + pg) * kPg + 64) == 0xA000 + i);
        }
        CHECK(DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]).empty());
    }
    st = WT().GetStats();
    CHECK(st.faults > before.faults);
    for (u32 i = 0; i < kN; ++i) WT().Unregister(ids[i]);
    CHECK_EQ(WT().GetStats().registered_ranges, before.registered_ranges);
}

TEST(WriteTrackerRefusesBeyondTheLimitAndRecovers) {
    const auto before = WT().GetStats();
    WriteTracker::SetMaxRangesForTesting(before.registered_ranges + 300);
    Arena a(1200);
    std::vector<WriteTracker::RangeId> ids;
    u32 refused = 0;
    for (u32 i = 0; i < 400; ++i) {
        RangeOptions o;
        o.verify_mapping = false;
        const auto id = WT().Register(a.p + u64{i} * 2 * kPg, kPg, o);
        if (id) ids.push_back(id);
        else ++refused;
    }
    CHECK_EQ(ids.size(), size_t{300});
    CHECK_EQ(refused, 100u);
    CHECK_EQ(WT().GetStats().register_refused, before.register_refused + 100);
    // a freed slot is usable again
    WT().Unregister(ids.back());
    ids.pop_back();
    RangeOptions o;
    o.verify_mapping = false;
    const auto again = WT().Register(a.p + 800 * kPg, kPg, o);
    CHECK(again != 0);
    ids.push_back(again);
    for (const auto id : ids) WT().Unregister(id);
    WriteTracker::SetMaxRangesForTesting(0);
    CHECK_EQ(WT().GetStats().registered_ranges, before.registered_ranges);
}

TEST(GuestWriteRegistryManyRangesRouteHostWrites) {
    constexpr u32 kN = 9000; // more than the old 4096-slot table
    const Layout lay(kN);
    Arena a(lay.total_pages + 4);
    std::vector<WriteTracker::RangeId> ids(kN);
    std::vector<u64> cursor(kN, 0);
    auto& reg = GuestWriteRegistry::Instance();
    const u64 ranges0 = reg.GetStats().ranges;
    for (u32 i = 0; i < kN; ++i) {
        RangeOptions o;
        o.readahead_pages = 1;
        o.verify_mapping = false;
        ids[i] = WT().Register(a.p + lay.first_page[i] * kPg, lay.pages[i] * kPg, o);
        CHECK(ids[i] != 0);
        const u64 gbase = reinterpret_cast<u64>(a.p) + lay.first_page[i] * kPg; // identity "guest" addresses
        CHECK(reg.Add(gbase, lay.pages[i] * kPg, ids[i]));
        (void)DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]); // arm + clean
    }
    CHECK_EQ(reg.GetStats().ranges, ranges0 + kN);
    std::mt19937_64 rng(3);
    for (int k = 0; k < 3000; ++k) {
        const u32 i = static_cast<u32>(rng() % kN);
        const u64 pg = rng() % lay.pages[i];
        const u64 addr = reinterpret_cast<u64>(a.p) + (lay.first_page[i] + pg) * kPg + 100;
        reg.OnHostWrite(addr, 8);
        const auto d = DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]);
        CHECK(d.size() == 1 && d[0] == pg);
        // a write into the gap page (not registered) touches nothing
        const u64 gap = reinterpret_cast<u64>(a.p) + (lay.first_page[i] + lay.pages[i]) * kPg + 8;
        reg.OnHostWrite(gap, 8);
        CHECK(DirtyOf(ids[i], lay.pages[i] * kPg, cursor[i]).empty());
    }
    // overlapping Add is refused
    CHECK(!reg.Add(reinterpret_cast<u64>(a.p) + lay.first_page[10] * kPg, kPg, 1));
    for (u32 i = 0; i < kN; ++i) {
        reg.Remove(ids[i]);
        WT().Unregister(ids[i]);
    }
    CHECK_EQ(reg.GetStats().ranges, ranges0);
}

TEST(HashPollSourceFindsChangedPagesPerConsumer) {
    Arena a(64);
    HashPollSource src(a.p, a.n);
    std::vector<DirtyRun> runs;
    u64 c1 = 0, c2 = 0;
    CHECK_EQ(src.PollRuns(0, a.n, c1, runs), size_t{64}); // first poll: everything is new
    CHECK_EQ(src.PollRuns(0, a.n, c1, runs), size_t{0});
    CHECK_EQ(src.PollRuns(0, a.n, c2, runs), size_t{64}); // second consumer: its own cursor
    St(a.p + 5 * kPg + 16, 1);
    St(a.p + 6 * kPg, 2);
    CHECK_EQ(src.PollRuns(0, a.n, c1, runs), size_t{2});
    CHECK(runs.size() == 1 && runs[0].offset == 5 * kPg && runs[0].size == 2 * kPg);
    CHECK_EQ(src.PollRuns(0, a.n, c1, runs), size_t{0});
    CHECK_EQ(src.PollRuns(0, a.n, c2, runs), size_t{2}); // c2 sees the same change although c1 consumed it first
    // a window poll only looks at its window
    St(a.p + 30 * kPg, 3);
    CHECK_EQ(src.PollRuns(0, 8 * kPg, c1, runs), size_t{0});
    CHECK_EQ(src.PollRuns(30 * kPg, kPg, c1, runs), size_t{1});
    src.MarkDirty(40 * kPg, 2 * kPg);
    CHECK_EQ(src.PollRuns(0, a.n, c2, runs), size_t{3}); // page 30 (not seen by c2 yet) + the two hinted pages
}

TEST(WriteTrackerFaultCostWithManyRanges) {
    // ns per faulting store with N live ranges: the handler's lookup is a binary search, so it must not grow with N.
    for (const u32 n : {16u, 1024u, 12000u, 40000u}) {
        Arena a(u64{n} * 2 + 4);
        std::vector<WriteTracker::RangeId> ids(n);
        std::vector<u64> cursor(n, 0);
        for (u32 i = 0; i < n; ++i) {
            RangeOptions o;
            o.readahead_pages = 1;
            o.verify_mapping = false;
            ids[i] = WT().Register(a.p + u64{i} * 2 * kPg, kPg, o);
            CHECK(ids[i] != 0);
        }
        for (u32 i = 0; i < n; ++i) (void)DirtyOf(ids[i], kPg, cursor[i]); // arm everything
        const auto t0 = std::chrono::steady_clock::now();
        for (u32 i = 0; i < n; ++i) St(a.p + u64{i} * 2 * kPg + 8, i);
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
        std::printf("  %u ranges: %.0f ns per faulting store (fault + handler + mprotect)\n", n, ns);
        for (u32 i = 0; i < n; ++i) CHECK_EQ(DirtyOf(ids[i], kPg, cursor[i]).size(), size_t{1});
        for (u32 i = 0; i < n; ++i) WT().Unregister(ids[i]);
    }
}
