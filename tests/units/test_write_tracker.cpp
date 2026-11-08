// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csetjmp>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "gpu_test_util.h"
#include "nvn_vk_atomic_ref.h"
#include "test_framework.h"
#include "texture/write_tracker.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

constexpr u64 kPage = 4096;

struct Mem {
    u8* p{};
    size_t n{};
    explicit Mem(size_t pages) : n(pages * kPage) {
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        p = m == MAP_FAILED ? nullptr : static_cast<u8*>(m);
    }
    ~Mem() {
        if (p) munmap(p, n);
    }
    Mem(const Mem&) = delete;
};

inline void Store(u8* p, u64 v) { ::NvnVk::AtomicRef<u64>(*reinterpret_cast<u64*>(p)).store(v, std::memory_order_relaxed); }
inline u64 Load(const u8* p) {
    return ::NvnVk::AtomicRef<u64>(*const_cast<u64*>(reinterpret_cast<const u64*>(p))).load(std::memory_order_relaxed);
}

WriteTracker& WT() { return WriteTracker::Instance(); }

// Register with exact page tracking unless the test asks for readahead explicitly (the library default is on).
WriteTracker::RangeId Reg(void* p, size_t n, RangeOptions o = {}) {
    if (o.readahead_pages == 0) o.readahead_pages = 1;
    return WT().Register(p, n, o);
}

// Poll helper returning the dirty page list of the whole range.
std::vector<u64> DirtyPages(WriteTracker::RangeId id, u64 size, u64& cursor) {
    std::vector<ByteRun> runs;
    WT().PollRuns(id, 0, size, cursor, runs);
    std::vector<u64> pages;
    for (auto& r : runs) {
        for (u64 o = r.offset; o < r.offset + r.len; o += kPage) pages.push_back(o / kPage);
    }
    return pages;
}

struct DefaultsRestore {
    ~DefaultsRestore() { WriteTracker::SetDefaultCoarse(1, 1, WriteTracker::kDefaultReadaheadPages); }
};

} // namespace

TEST(WriteTrackerBasic) {
    Mem m(64);
    const auto id = Reg(m.p, m.n);
    CHECK(id != 0);
    u64 cur = 0;
    CHECK(WT().Poll(id, 0, m.n, cur)); // fresh range: dirty for cursor 0
    CHECK(!WT().Poll(id, 0, m.n, cur));
    CHECK(!WT().Poll(id, 0, m.n, cur));
    const auto f0 = WT().GetStats().faults;
    Store(m.p + 3 * kPage + 8, 42);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    Store(m.p + 3 * kPage + 16, 43); // page is open now: no new fault
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    auto pages = DirtyPages(id, m.n, cur);
    CHECK_EQ(pages.size(), size_t{1});
    CHECK(pages.size() == 1 && pages[0] == 3);
    CHECK(DirtyPages(id, m.n, cur).empty());
    // re-armed: a new write faults again
    Store(m.p + 3 * kPage, 1);
    Store(m.p + 4 * kPage, 1);
    CHECK_EQ(WT().GetStats().faults, f0 + 3);
    pages = DirtyPages(id, m.n, cur);
    CHECK_EQ(pages.size(), size_t{2});
    CHECK(Load(m.p + 3 * kPage + 8) == 42);
    WT().Unregister(id);
}

TEST(WriteTrackerReadahead) {
    Mem m(512);
    // random writes stay exact
    {
        const auto id = Reg(m.p, m.n, {.readahead_pages = 64, .assume_clean = true});
        u64 cur = 0;
        for (u64 pg : {7, 100, 31, 300, 200}) Store(m.p + pg * kPage, 1);
        CHECK_EQ(DirtyPages(id, m.n, cur).size(), size_t{5});
        // a sequential stream doubles its window: 1+2+4+8+16+32+64 = 127 pages need 7 faults, then 64 pages per fault
        WT().ResetStats();
        for (u64 pg = 0; pg < 512; ++pg) Store(m.p + pg * kPage, 2);
        const auto st = WT().GetStats();
        CHECK_EQ(st.faults, u64{14}); // faults at pages 0,1,3,7,15,31,63 then every 64 pages
        auto pages = DirtyPages(id, m.n, cur);
        CHECK_EQ(pages.size(), size_t{512});
        WT().Unregister(id);
    }
    // an interrupted stream restarts at one page
    {
        const auto id = Reg(m.p, m.n, {.readahead_pages = 64, .assume_clean = true});
        u64 cur = 0;
        for (u64 pg = 0; pg < 8; ++pg) Store(m.p + pg * kPage, 2); // opens up to page 8..14 (window 4 at page 3.. etc)
        (void)DirtyPages(id, m.n, cur);
        Store(m.p + 200 * kPage, 1);
        CHECK_EQ(DirtyPages(id, m.n, cur).size(), size_t{1});
        WT().Unregister(id);
    }
    // the library default has readahead on
    {
        const auto id = WT().Register(m.p, m.n, {.assume_clean = true});
        WT().ResetStats();
        for (u64 pg = 0; pg < 256; ++pg) Store(m.p + pg * kPage, 2);
        CHECK(WT().GetStats().faults < 32);
        u64 cur = 0;
        CHECK(DirtyPages(id, m.n, cur).size() >= 256);
        WT().Unregister(id);
    }
}

TEST(WriteTrackerRunsMergeAndClip) {
    Mem m(32);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    u64 cur = 0;
    std::vector<ByteRun> runs;
    CHECK_EQ(WT().PollRuns(id, 0, m.n, cur, runs), size_t{0});
    CHECK(runs.empty());
    for (u64 pg : {5, 6, 7, 10, 20}) Store(m.p + pg * kPage, pg);
    // window with non page aligned bounds clips the first and last run
    u64 cur2 = 0;
    const u64 off = 6 * kPage + 0x200, len = 17 * kPage - 0x300 - off; // window ends inside page 16
    // pages overlapped by the window: 6..16; dirty among them: 6, 7, 10
    CHECK_EQ(WT().PollRuns(id, off, len, cur2, runs), size_t{3});
    CHECK_EQ(runs.size(), size_t{2});
    if (runs.size() == 2) {
        CHECK_EQ(runs[0].offset, off);
        CHECK_EQ(runs[0].len, 2 * kPage - 0x200);
        CHECK_EQ(runs[1].offset, 10 * kPage);
        CHECK_EQ(runs[1].len, kPage);
    }
    WT().Unregister(id);
}

TEST(WriteTrackerAssumeCleanAndInitialDirty) {
    Mem m(16);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    u64 cur = 0;
    CHECK(!WT().Poll(id, 0, m.n, cur)); // never written: clean even for cursor 0
    Store(m.p, 1);
    u64 cur0 = 0;
    CHECK(WT().Poll(id, 0, kPage, cur0));
    WT().MarkDirty(id, 9 * kPage, 1);
    u64 cur9 = 0;
    CHECK(WT().Poll(id, 9 * kPage, kPage, cur9));
    CHECK(!WT().Poll(id, 9 * kPage, kPage, cur9));
    WT().Unregister(id);

    const auto id2 = Reg(m.p, m.n, {.arm_now = true}); // arm_now alone: still "dirty since never"
    u64 c2 = 0;
    CHECK(WT().Poll(id2, 0, m.n, c2));
    CHECK(!WT().Poll(id2, 0, m.n, c2));
    WT().Unregister(id2);
}

TEST(WriteTrackerIndependentConsumers) {
    Mem m(8);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    // textures A and B share page 2 (alignment 0x200): windows [2*4096, +0x200) and [2*4096+0x200, +0x200)
    u64 a = 0, b = 0, other = 0;
    Store(m.p + 2 * kPage + 0x200, 7);
    CHECK(WT().Poll(id, 2 * kPage, 0x200, a)); // shares the page: also dirty
    CHECK(!WT().Poll(id, 2 * kPage, 0x200, a));
    CHECK(WT().Poll(id, 2 * kPage + 0x200, 0x200, b)); // b has not seen it yet
    CHECK(!WT().Poll(id, 2 * kPage + 0x200, 0x200, b));
    CHECK(!WT().Poll(id, 5 * kPage, 0x200, other));
    Store(m.p + 2 * kPage, 8);
    CHECK(WT().Poll(id, 2 * kPage + 0x200, 0x200, b));
    CHECK(WT().Poll(id, 2 * kPage, 0x200, a));
    CHECK(!WT().Poll(id, 5 * kPage, 0x200, other));
    WT().Unregister(id);
}

TEST(WriteTrackerMarkDirty) {
    Mem m(8);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    u64 c1 = 0, c2 = 0;
    CHECK(!WT().Poll(id, 0, m.n, c1));
    CHECK(!WT().Poll(id, 0, m.n, c2));
    const auto f0 = WT().GetStats().faults;
    WT().MarkDirty(id, 3 * kPage + 100, 5000); // pages 3 and 4
    CHECK_EQ(DirtyPages(id, m.n, c1).size(), size_t{2});
    CHECK_EQ(DirtyPages(id, m.n, c2).size(), size_t{2}); // both consumers see it
    CHECK(DirtyPages(id, m.n, c1).empty());
    // a hinted page that is then written via the tracked mapping faults (still read-only) and stays dirty
    WT().MarkDirty(id, 0, 1);
    Store(m.p, 5);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    CHECK_EQ(DirtyPages(id, m.n, c1).size(), size_t{1});
    CHECK(DirtyPages(id, m.n, c1).empty());
    // MarkDirty on a writable (open) page: reported at the next poll
    Store(m.p + kPage, 5);
    WT().MarkDirty(id, kPage, 8);
    CHECK_EQ(DirtyPages(id, m.n, c1).size(), size_t{1});
    WT().Unregister(id);
}

TEST(WriteTrackerCoarseRegions) {
    DefaultsRestore restore;
    Mem m(64);
    {
        // region of 16 pages, every fault unprotects the whole region
        const auto id = Reg(m.p, m.n, {.region_pages = 16, .hot_threshold = 1, .assume_clean = true});
        u64 cur = 0;
        WT().ResetStats();
        Store(m.p + 3 * kPage, 1);
        Store(m.p + 9 * kPage, 1); // same region: no fault
        Store(m.p + 17 * kPage, 1);
        const auto st = WT().GetStats();
        CHECK_EQ(st.faults, u64{2});
        CHECK_EQ(st.coarse_opens, u64{2});
        CHECK_EQ(st.pages_opened, u64{32});
        auto pages = DirtyPages(id, m.n, cur);
        CHECK_EQ(pages.size(), size_t{32}); // two whole regions
        CHECK(DirtyPages(id, m.n, cur).empty());
        // the region is protected again after the poll
        Store(m.p + 3 * kPage, 2);
        CHECK_EQ(WT().GetStats().faults, u64{3});
        WT().Unregister(id);
    }
    {
        // hot threshold 3: the first two faults of a region unprotect one page each, the third the rest
        const auto id = Reg(m.p, m.n, {.region_pages = 16, .hot_threshold = 3, .assume_clean = true});
        u64 cur = 0;
        Store(m.p + 1 * kPage, 1);
        Store(m.p + 5 * kPage, 1);
        CHECK_EQ(DirtyPages(id, m.n, cur).size(), size_t{2}); // poll re-arms and resets the region counter
        Store(m.p + 1 * kPage, 1);
        Store(m.p + 5 * kPage, 1);
        Store(m.p + 7 * kPage, 1); // third fault in the region since the re-arm: whole region
        CHECK_EQ(DirtyPages(id, m.n, cur).size(), size_t{16});
        WT().Unregister(id);
    }
    // invalid configuration fails loudly
    CHECK_EQ(Reg(m.p, m.n, {.region_pages = 3}), 0u);
    CHECK_EQ(Reg(m.p, m.n, {.region_pages = 8192}), 0u);
}

TEST(WriteTrackerRegisterErrors) {
    Mem m(16);
    CHECK_EQ(Reg(nullptr, 4096), 0u);
    CHECK_EQ(Reg(m.p + 1, kPage), 0u);
    CHECK_EQ(Reg(m.p, 100), 0u);
    CHECK_EQ(Reg(m.p, 0), 0u);
    const auto id = Reg(m.p + 4 * kPage, 4 * kPage);
    CHECK(id != 0);
    CHECK_EQ(Reg(m.p, 5 * kPage), 0u);            // overlaps at the tail
    CHECK_EQ(Reg(m.p + 7 * kPage, 4 * kPage), 0u); // overlaps at the head
    CHECK_EQ(Reg(m.p + 5 * kPage, kPage), 0u);     // contained
    const auto id2 = Reg(m.p + 8 * kPage, 4 * kPage);
    CHECK(id2 != 0); // adjacent is fine
    CHECK(id2 != id);
    WT().Unregister(id);
    WT().Unregister(id2);
    // stale ids: Poll reports dirty (loudly), does not crash
    u64 cur = 77;
    CHECK(WT().Poll(id, 0, kPage, cur));
    CHECK_EQ(cur, u64{77});
    // slot reuse gives a different id
    const auto id3 = Reg(m.p + 4 * kPage, 4 * kPage);
    CHECK(id3 != 0 && id3 != id && id3 != id2);
    WT().Unregister(id3);
    // window outside the range
    const auto id4 = Reg(m.p, 4 * kPage);
    u64 c4 = 0;
    CHECK(WT().Poll(id4, 3 * kPage, 2 * kPage, c4));
    CHECK(!WT().Poll(id4, 0, 0, c4)); // empty window is clean
    WT().Unregister(id4);
}

TEST(WriteTrackerUnregisterWhileArmed) {
    Mem m(32);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    u64 cur = 0;
    CHECK(!WT().Poll(id, 0, m.n, cur));
    WT().Unregister(id);
    const auto f0 = WT().GetStats().faults;
    for (u64 i = 0; i < 32; ++i) Store(m.p + i * kPage, i); // armed before: must not fault now
    CHECK_EQ(WT().GetStats().faults, f0);
    CHECK_EQ(WT().GetStats().registered_ranges, u64{0});
    // memory can be unmapped and re-registered at the same address right away
    const auto id2 = Reg(m.p, m.n, {.assume_clean = true});
    CHECK(id2 != 0);
    Store(m.p + kPage, 1);
    u64 c2 = 0;
    CHECK(WT().Poll(id2, 0, m.n, c2));
    WT().Unregister(id2);
}

TEST(WriteTrackerDisarmArm) {
    Mem m(8);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    u64 cur = 0;
    WT().Disarm(id);
    const auto f0 = WT().GetStats().faults;
    Store(m.p, 1);
    CHECK_EQ(WT().GetStats().faults, f0); // writable, no fault
    CHECK(WT().Poll(id, 0, m.n, cur));    // disarmed: always dirty
    CHECK(WT().Poll(id, 0, m.n, cur));
    CHECK(WT().Arm(id));
    CHECK(WT().Poll(id, 0, m.n, cur)); // re-arm restamps the open pages
    CHECK(!WT().Poll(id, 0, m.n, cur));
    Store(m.p + kPage, 1);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    WT().ArmAll();
    u64 c2 = 0;
    CHECK(WT().Poll(id, 0, m.n, c2));
    WT().Unregister(id);
}

TEST(WriteTrackerMprotectFailureDegrades) {
    Mem m(16);
    const auto before = WT().GetStats().degraded_ranges;
    // Case 1: PROT_READ fails during re-arm -> range degrades, Poll always dirty, writes keep working.
    {
        auto prev = WriteTracker::SetMprotectForTesting(+[](void*, size_t, int prot) -> int {
            if (prot == PROT_READ) {
                errno = ENOMEM;
                return -1;
            }
            return 0;
        });
        // the stub also swallows RW calls (returns 0 without doing anything): fine, nothing is protected
        const auto id = Reg(m.p, m.n);
        u64 cur = 0;
        CHECK(WT().Poll(id, 0, m.n, cur));
        CHECK(WT().Poll(id, 0, m.n, cur)); // degraded: always dirty
        CHECK_EQ(WT().GetStats().degraded_ranges, before + 1);
        Store(m.p, 1);
        WT().MarkDirty(id, 0, kPage); // no-op, no crash
        WriteTracker::SetMprotectForTesting(prev);
        WT().Unregister(id);
    }
    // Case 2: unprotecting a single page in the handler fails (e.g. VMA split ENOMEM): the handler makes the whole range
    // writable with one big mprotect and degrades.
    {
        const auto id = Reg(m.p, m.n, {.assume_clean = true});
        const u64 size = m.n;
        static u64 g_whole;
        g_whole = size;
        auto prev = WriteTracker::SetMprotectForTesting(+[](void* a, size_t len, int prot) -> int {
            if (prot == (PROT_READ | PROT_WRITE) && len < g_whole) {
                errno = ENOMEM;
                return -1;
            }
            return mprotect(a, len, prot);
        });
        Store(m.p + 5 * kPage, 1); // faults, single-page unprotect fails, falls back
        CHECK(Load(m.p + 5 * kPage) == 1);
        Store(m.p + 6 * kPage, 1); // whole range is writable now
        WriteTracker::SetMprotectForTesting(prev);
        u64 cur = 0;
        CHECK_EQ(WT().GetStats().degraded_ranges, before + 2);
        CHECK(WT().Poll(id, 0, m.n, cur));
        CHECK(WT().Poll(id, 0, m.n, cur));
        WT().Unregister(id);
    }
}

// Several threads write the same fresh page at the same instant: all must resume.
TEST(WriteTrackerConcurrentFaultsSamePage) {
    Mem m(64);
    const auto id = Reg(m.p, m.n, {.assume_clean = true});
    constexpr int kThreads = 8;
    u64 cur = 0;
    for (int round = 0; round < 200; ++round) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        const u64 pg = round % 64;
        std::vector<std::thread> ts;
        for (int t = 0; t < kThreads; ++t) {
            ts.emplace_back([&, t] {
                ready.fetch_add(1);
                while (!go.load()) {
                }
                Store(m.p + pg * kPage + t * 8, round + 1);
            });
        }
        while (ready.load() != kThreads) {
        }
        go.store(true);
        for (auto& t : ts) t.join();
        for (int t = 0; t < kThreads; ++t) CHECK(Load(m.p + pg * kPage + t * 8) == u64(round + 1));
        auto pages = DirtyPages(id, m.n, cur);
        CHECK(pages.size() == 1 && pages[0] == pg);
    }
    WT().Unregister(id);
}

namespace {

struct StressConfig {
    const char* name;
    u32 region_pages;
    u32 hot;
    bool windows; // consumers poll sub-windows (texture-like) instead of the whole range
    u32 readahead = 0;
    u32 hot_faults = 0;         // hot-page policy: demote pages that fault this often per epoch (0 = off)
    bool advance_epochs = false; // a thread advances the epoch every ~0.3 ms
};

// 8 writer threads store increasing counters into per-thread slots of random pages, consumers poll continuously and keep
// a shadow copy. Strong invariant checked on every poll: if a store completed before the Poll call and after the
// shadow copy of its page, the Poll reports the page; at the end a final poll makes the shadow equal to memory.
void RunStress(const StressConfig& cfg, int rounds) {
    WriteTracker::SetHotPolicy(cfg.hot_faults, 0, 2);
    const u64 hot0 = WT().GetStats().hot_hash_pages;
    constexpr int kWriters = 8;
    constexpr u64 kPages = 192;
    Mem m(kPages);
    const auto id = Reg(m.p, m.n,
                                  {.region_pages = cfg.region_pages, .hot_threshold = cfg.hot, .readahead_pages = cfg.readahead,
                                   .assume_clean = false});
    CHECK(id != 0);
    struct Window {
        u64 offset, len;
    };
    std::vector<Window> wins;
    if (cfg.windows) {
        wins = {{0x200, 70 * kPage + 0x400}, {50 * kPage + 0x600, 100 * kPage - 0x200}, {kPages * kPage - 3 * kPage, 3 * kPage},
                {0, 0x200}};
    } else {
        wins = {{0, kPages * kPage}, {0, kPages * kPage}};
    }
    constexpr int kSlots = kWriters;
    struct Consumer {
        Window w{};
        u64 cursor = 0;
        std::vector<u64> shadow; // kPages * 8 slots (only pages overlapping the window are valid)
        u64 polls = 0;
    };
    std::vector<Consumer> consumers(wins.size());
    for (size_t i = 0; i < wins.size(); ++i) {
        consumers[i].w = wins[i];
        consumers[i].shadow.assign(kPages * kSlots, ~u64{0}); // never equal to live data (counters are small)
    }
    auto pages_of = [](const Window& w) { return std::pair<u64, u64>{w.offset / kPage, (w.offset + w.len + kPage - 1) / kPage}; };

    std::atomic<bool> stop_writers{false};
    std::atomic<u64> total_writes{0};
    std::atomic<int> violations{0};
    std::atomic<bool> stop_consumers{false};

    auto consumer_fn = [&](Consumer& c, bool final_poll_only) {
        std::vector<ByteRun> runs;
        auto [p0, p1] = pages_of(c.w);
        auto step = [&] {
            // 1. read live data BEFORE polling: every difference to the shadow is a completed write that Poll must report
            std::vector<u64> before((p1 - p0) * kSlots);
            for (u64 pg = p0; pg < p1; ++pg) {
                for (int s = 0; s < kSlots; ++s) before[(pg - p0) * kSlots + s] = Load(m.p + pg * kPage + s * 8);
            }
            WT().PollRuns(id, c.w.offset, c.w.len, c.cursor, runs);
            std::vector<bool> dirty(p1 - p0, false);
            for (auto& r : runs) {
                for (u64 o = r.offset & ~(kPage - 1); o < r.offset + r.len; o += kPage) dirty[o / kPage - p0] = true;
            }
            for (u64 pg = p0; pg < p1; ++pg) {
                bool differs = false;
                for (int s = 0; s < kSlots; ++s) {
                    differs |= before[(pg - p0) * kSlots + s] != c.shadow[pg * kSlots + s] &&
                               before[(pg - p0) * kSlots + s] != 0; // 0: untouched memory, shadow ~0 means "never copied"
                }
                // untouched pages (all zero) with a ~0 shadow are dirty only for the initial poll
                if (differs && !dirty[pg - p0]) violations.fetch_add(1);
            }
            // 2. copy the dirty pages
            for (u64 pg = p0; pg < p1; ++pg) {
                if (!dirty[pg - p0]) continue;
                for (int s = 0; s < kSlots; ++s) c.shadow[pg * kSlots + s] = Load(m.p + pg * kPage + s * 8);
            }
            ++c.polls;
        };
        if (final_poll_only) {
            step();
            step();
            return;
        }
        while (!stop_consumers.load(std::memory_order_relaxed)) {
            step();
            if (c.polls % 7 == 0) std::this_thread::yield();
        }
    };

    for (int round = 0; round < rounds; ++round) {
        stop_writers = false;
        stop_consumers = false;
        std::vector<std::thread> writers, cons;
        for (int t = 0; t < kWriters; ++t) {
            writers.emplace_back([&, t] {
                std::mt19937 rng(round * 100 + t);
                std::vector<u64> counter(kPages, 0);
                u64 n = 0;
                while (!stop_writers.load(std::memory_order_relaxed)) {
                    const u64 pg = rng() % kPages;
                    Store(m.p + pg * kPage + t * 8, ++counter[pg]);
                    ++n;
                    if ((n & 0x3F) == 0) std::this_thread::yield();
                }
                total_writes += n;
            });
        }
        for (auto& c : consumers) cons.emplace_back([&] { consumer_fn(c, false); });
        std::atomic<bool> stop_epochs{false};
        std::thread epochs;
        if (cfg.advance_epochs) {
            epochs = std::thread([&] {
                while (!stop_epochs.load(std::memory_order_relaxed)) {
                    WT().AdvanceEpoch();
                    std::this_thread::sleep_for(std::chrono::microseconds(300));
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        stop_epochs = true;
        if (epochs.joinable()) epochs.join();
        stop_writers = true;
        for (auto& w : writers) w.join();
        stop_consumers = true;
        for (auto& c : cons) c.join();
        // quiescent: two polls, then shadows must equal memory for the pages of each window
        for (auto& c : consumers) {
            consumer_fn(c, true);
            auto [p0, p1] = pages_of(c.w);
            for (u64 pg = p0; pg < p1; ++pg) {
                for (int s = 0; s < kSlots; ++s) {
                    const u64 live = Load(m.p + pg * kPage + s * 8);
                    if (live != c.shadow[pg * kSlots + s] && !(live == 0 && c.shadow[pg * kSlots + s] == 0)) {
                        violations.fetch_add(1);
                    }
                }
            }
        }
        // writer counters restart from 1 each round: reset memory through an untracked path (MarkDirty so the consumers
        // refresh their shadows)
        std::memset(m.p, 0, m.n);
        WT().MarkDirty(id, 0, m.n);
        for (auto& c : consumers) {
            std::fill(c.shadow.begin(), c.shadow.end(), ~u64{0});
            consumer_fn(c, true);
        }
    }
    CHECK_EQ(violations.load(), 0);
    if (cfg.hot_faults) {
        const auto st = WT().GetStats();
        CHECK(st.hot_hash_pages > hot0); // the demoted path really ran (hashing validated pages)
        std::fprintf(stderr, "  [%s] demotions %llu promotions %llu hashed %llu changed %llu\n", cfg.name,
                     static_cast<unsigned long long>(st.hot_demotions), static_cast<unsigned long long>(st.hot_promotions),
                     static_cast<unsigned long long>(st.hot_hash_pages), static_cast<unsigned long long>(st.hot_hash_changed));
    }
    WriteTracker::SetHotPolicy(0, 0, 8);
    CHECK(total_writes.load() > 0);
    WT().Unregister(id);
}

int StressRounds() {
    const char* e = std::getenv("WT_STRESS_ROUNDS");
    return e ? std::atoi(e) : 25;
}

} // namespace

TEST(WriteTrackerStressPage) { RunStress({"page", 1, 1, false}, StressRounds()); }
TEST(WriteTrackerStressPageWindows) { RunStress({"page-windows", 1, 1, true}, StressRounds()); }
TEST(WriteTrackerStressCoarse16Hot1) { RunStress({"coarse16", 16, 1, false}, StressRounds()); }
TEST(WriteTrackerStressCoarse16Hot3Windows) { RunStress({"coarse16h3", 16, 3, true}, StressRounds()); }
TEST(WriteTrackerStressCoarse64) { RunStress({"coarse64", 64, 2, false}, StressRounds()); }
TEST(WriteTrackerStressReadahead) { RunStress({"ra64", 1, 1, false, 64}, StressRounds()); }
TEST(WriteTrackerStressReadaheadWindows) { RunStress({"ra16w", 1, 1, true, 16}, StressRounds()); }
// hot-page demotion under load: pages that fault twice per epoch are validated by hash instead; epochs advance every ~0.3 ms
// so pages also cool down and are armed again while writers and consumers run.
TEST(WriteTrackerStressHotDemotion) { RunStress({"hot2", 1, 1, false, 1, 2, true}, StressRounds()); }
TEST(WriteTrackerStressHotDemotionWindows) { RunStress({"hot2w", 1, 1, true, 1, 2, true}, StressRounds()); }
TEST(WriteTrackerStressHotDemotionEagerReadahead) { RunStress({"hot2ra", 1, 1, false, 16, 2, true}, StressRounds()); }

// ------------------------------------------------------------------------------------------------------------
// Signal chaining

namespace {

sigjmp_buf g_jb;
std::atomic<int> g_expect{0};
std::atomic<int> g_hits{0};
std::atomic<void*> g_hit_addr{nullptr};
struct sigaction g_test_prev; // what our test handler forwards unexpected faults to

void TestHandler(int sig, siginfo_t* info, void* ctx) {
    if (g_expect.load()) {
        g_hits.fetch_add(1);
        g_hit_addr = info->si_addr;
        siglongjmp(g_jb, 1);
    }
    // not expected: be transparent like dynarmic does
    if (g_test_prev.sa_flags & SA_SIGINFO) {
        g_test_prev.sa_sigaction(sig, info, ctx);
    } else {
        signal(sig, SIG_DFL);
    }
}

// Touch `p` (write) and report whether the TEST handler caught the fault.
bool FaultsToTestHandler(volatile u8* p) {
    g_expect = 1;
    const int before = g_hits.load();
    if (sigsetjmp(g_jb, 1) == 0) {
        *p = 1;
    }
    g_expect = 0;
    return g_hits.load() == before + 1;
}

} // namespace

TEST(WriteTrackerChainsToPreviousHandler) {
    // Reserve the "fastmem arena" shape: 64 GB PROT_NONE, with mapped islands.
    constexpr u64 kArena = u64{64} << 30;
    void* arena = mmap(nullptr, kArena, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(arena != MAP_FAILED);
    if (arena == MAP_FAILED) return;
    u8* a = static_cast<u8*>(arena);
    CHECK(mprotect(a + (1 << 20), 64 * kPage, PROT_READ | PROT_WRITE) == 0);       // island 1: 64 pages
    CHECK(mprotect(a + (256ull << 20), 1 << 20, PROT_READ | PROT_WRITE) == 0);     // island 2: 1 MiB
    u8* isl1 = a + (1 << 20);
    u8* isl2 = a + (256ull << 20);

    // A register of the whole arena must fail (PROT_NONE holes), a register of an island succeeds.
    CHECK_EQ(Reg(a, kArena), 0u);
    const auto id1 = Reg(isl1, 64 * kPage, {.assume_clean = true});
    const auto id2 = Reg(isl2, 1 << 20, {.assume_clean = true});
    CHECK(id1 != 0 && id2 != 0);

    // Install a test handler AFTER ours that chains to ours (what dynarmic does), then check both worlds.
    struct sigaction cur_ours;
    sigaction(SIGSEGV, nullptr, &cur_ours);
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = &TestHandler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    g_test_prev = cur_ours;
    struct sigaction before_test;
    sigaction(SIGSEGV, &sa, &before_test);

    // (1) tracked fault passes through the test handler (not expected) into the tracker
    const auto f0 = WT().GetStats().faults;
    Store(isl1 + 5 * kPage, 1);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    // (2) faults on the PROT_NONE guard region right next to / around the islands reach the test handler
    CHECK(FaultsToTestHandler(isl1 + 64 * kPage));
    CHECK(FaultsToTestHandler(isl1 - 1));
    CHECK(FaultsToTestHandler(a));
    CHECK(FaultsToTestHandler(a + (1ull << 35)));
    // (3) the tracker keeps working after chained faults
    Store(isl2 + 17 * kPage, 3);
    CHECK_EQ(WT().GetStats().faults, f0 + 2);

    // (4) reinstall: the tracker goes on top of the test handler and forwards to it
    CHECK(WT().ReinstallHandlerIfNeeded());
    CHECK(!WT().ReinstallHandlerIfNeeded()); // already on top
    const auto chained0 = WT().GetStats().chained_faults;
    Store(isl1 + 6 * kPage, 1);
    CHECK_EQ(WT().GetStats().faults, f0 + 3);
    CHECK(FaultsToTestHandler(isl1 + 64 * kPage)); // tracker -> test handler (expected) -> longjmp
    CHECK(FaultsToTestHandler(isl2 + (1 << 20)));
    CHECK(WT().GetStats().chained_faults >= chained0 + 2);
    // repeated chained faults at the same stack position must not trip the cycle guard
    for (int i = 0; i < 50; ++i) CHECK(FaultsToTestHandler(isl1 + 64 * kPage));

    // restore what was there before the test handler: ours (chain target is now the test handler, which is only
    // reached for untracked faults, i.e. never in a healthy run)
    sigaction(SIGSEGV, &before_test, nullptr);
    u64 c1 = 0, c2 = 0;
    auto p1 = DirtyPages(id1, 64 * kPage, c1);
    auto p2 = DirtyPages(id2, 1 << 20, c2);
    CHECK_EQ(p1.size(), size_t{2});
    CHECK_EQ(p2.size(), size_t{1});
    WT().Unregister(id1);
    WT().Unregister(id2);
    // The test handler stays in the tracker's chain: let it behave like "no previous handler" (default action).
    g_test_prev = {};
    g_test_prev.sa_handler = SIG_DFL;
    munmap(arena, kArena);
}

TEST(WriteTrackerHugeRangeAndArenaShape) {
    // 16 GiB writable NORESERVE range: metadata is 32 MiB virtual, nothing resident until touched.
    constexpr u64 kSize = u64{16} << 30;
    void* m = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(m != MAP_FAILED);
    if (m == MAP_FAILED) return;
    u8* p = static_cast<u8*>(m);
    const auto id = Reg(p, kSize, {.assume_clean = true});
    CHECK(id != 0);
    u64 cur = 0;
    CHECK(!WT().Poll(id, 0, kSize, cur));
    Store(p + (u64{9} << 30) + 5 * kPage, 1);
    Store(p + kSize - kPage, 1);
    std::vector<ByteRun> runs;
    CHECK_EQ(WT().PollRuns(id, kSize - (u64{1} << 20), u64{1} << 20, cur, runs), size_t{1});
    CHECK(runs.size() == 1 && runs[0].offset == kSize - kPage);
    u64 c2 = 0;
    CHECK_EQ(WT().PollRuns(id, u64{9} << 30, u64{1} << 30, c2, runs), size_t{1});
    CHECK(!WT().Poll(id, 0, u64{8} << 30, c2)); // other windows unaffected
    WT().Unregister(id);
    munmap(m, kSize);
}

TEST(WriteTrackerSecondMappingIsInvisible) {
    // the emulator maps guest memory twice (physical backing + fastmem arena): only stores through the REGISTERED mapping
    // fault. Writes through the other mapping need MarkDirty.
    const int fd = memfd_create("wt_test", 0);
    CHECK(fd >= 0);
    if (fd < 0) return;
    const size_t n = 16 * kPage;
    CHECK(ftruncate(fd, n) == 0);
    u8* a = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    u8* b = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    CHECK(a != MAP_FAILED && b != MAP_FAILED);
    const auto id = Reg(a, n, {.assume_clean = true});
    CHECK(id != 0);
    u64 cur = 0;
    const auto f0 = WT().GetStats().faults;
    Store(b + 2 * kPage, 0x1234); // through the other mapping: no fault, not seen
    CHECK_EQ(WT().GetStats().faults, f0);
    CHECK(!WT().Poll(id, 0, n, cur));
    CHECK(Load(a + 2 * kPage) == 0x1234); // (the memory itself is shared)
    WT().MarkDirty(id, 2 * kPage, 8);     // the documented workaround
    CHECK(WT().Poll(id, 0, n, cur));
    Store(a + 4 * kPage, 1); // through the registered mapping: seen
    CHECK(WT().Poll(id, 0, n, cur));
    WT().Unregister(id);
    munmap(a, n);
    munmap(b, n);
    close(fd);
}

TEST(WriteTrackerRegisterVerifiesMapping) {
    Mem m(8);
    CHECK(mprotect(m.p + 3 * kPage, kPage, PROT_NONE) == 0);
    CHECK_EQ(Reg(m.p, m.n), 0u); // PROT_NONE hole in the middle
    CHECK(mprotect(m.p + 3 * kPage, kPage, PROT_READ) == 0);
    CHECK_EQ(Reg(m.p, m.n), 0u); // read-only page
    CHECK(mprotect(m.p + 3 * kPage, kPage, PROT_READ | PROT_WRITE) == 0);
    const auto id = Reg(m.p, m.n);
    CHECK(id != 0);
    WT().Unregister(id);
}

TEST(WriteTrackerBig490MB) {
    Mem m((490ull << 20) / kPage);
    const auto id = Reg(m.p, m.n);
    CHECK(id != 0);
    u64 cur = 0;
    CHECK(WT().Poll(id, 0, m.n, cur)); // all dirty initially (one mprotect for the run)
    CHECK(!WT().Poll(id, 0, m.n, cur));
    Store(m.p + 100 * kPage, 1);
    Store(m.p + 90000 * kPage, 1);
    CHECK(WT().Poll(id, 99 * kPage, 3 * kPage, cur) == true);
    std::vector<ByteRun> runs;
    CHECK_EQ(WT().PollRuns(id, 0, m.n, cur, runs), size_t{1}); // page 100 was seen by the window poll, 90000 not
    CHECK(runs.size() == 1 && runs[0].offset == 90000 * kPage);
    WT().Unregister(id);
}

// ------------------------------------------------------------------------------------------------------------
// GPU interplay: the imported pool memory (VK_EXT_external_memory_host) is the tracked memory in the emulator.


GPU_TEST(WriteTrackerImportProbe) {
    // Which kinds of host memory can the driver import? (informational; drives the notes)
    if (!ctx.caps.external_memory_host) {
        SKIP("no VK_EXT_external_memory_host on this device (the library mirrors pools there: HostPoolStrategy::Auto)");
    }
    struct Case {
        const char* name;
        size_t n;
        bool shared;
        bool arena; // MAP_FIXED into a PROT_NONE reservation like the emulator's fastmem arena
    };
    const Case cases[] = {{"anon 2MiB", 2 << 20, false, false},  {"memfd shared 2MiB", 2 << 20, true, false},
                          {"memfd shared 64MiB", 64 << 20, true, false}, {"memfd shared 2MiB in arena", 2 << 20, true, true},
                          {"memfd shared 490MiB in arena", 490 << 20, true, true}};
    for (const Case& c : cases) {
        int fd = -1;
        u8* a;
        u8* res = nullptr;
        size_t res_n = 0;
        if (c.shared) {
            fd = memfd_create("wt_gpu", 0);
            CHECK(ftruncate(fd, c.n) == 0);
        }
        if (c.arena) {
            res_n = (u64{1} << 36);
            res = static_cast<u8*>(mmap(nullptr, res_n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
            a = static_cast<u8*>(mmap(res + (u64{1} << 30), c.n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0));
        } else if (c.shared) {
            a = static_cast<u8*>(mmap(nullptr, c.n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        } else {
            a = static_cast<u8*>(mmap(nullptr, c.n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        }
        NvnVk::Tex::DeviceBuffer b;
        const bool ok = NvnVk::Tex::DeviceBuffer::Import(ctx, a, c.n, b);
        std::printf("  import %-30s writable: %s\n", c.name, ok ? "ok" : "FAILED");
        CHECK(ok);
        if (ok) b.Destroy(ctx);
        munmap(a, c.n);
        if (res) munmap(res, res_n);
        if (fd >= 0) close(fd);
    }
}

GPU_TEST(WriteTrackerWithImportedHostMemory) {
    const size_t n = 2 << 20;
    if (!ctx.caps.external_memory_host) {
        SKIP("no VK_EXT_external_memory_host on this device (the library mirrors pools there: HostPoolStrategy::Auto)");
    }
    const int fd = memfd_create("wt_gpu", 0);
    CHECK(fd >= 0 && ftruncate(fd, n) == 0);
    u8* a = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    CHECK(a != MAP_FAILED);
    // IMPORTANT ordering: import first, Register/arm afterwards. Importing a PROT_READ range FAILS in the NVIDIA driver
    // (it pins the pages for writing) and the failure poisons every later import in the process (measured: all
    // following vkAllocateMemory(host pointer) calls return VK_ERROR_OUT_OF_DEVICE_MEMORY), so it is not probed here.
    NvnVk::Tex::DeviceBuffer imported;
    CHECK(NvnVk::Tex::DeviceBuffer::Import(ctx, a, n, imported));
    if (!imported.buffer) {
        munmap(a, n);
        close(fd);
        return;
    }
    const auto id = Reg(a, n, {.arm_now = true});
    u64 cur = 0;
    CHECK(WT().Poll(id, 0, n, cur)); // fresh range: dirty for cursor 0
    CHECK(!WT().Poll(id, 0, n, cur));

    // 1. GPU writes into the armed range are not CPU writes: no fault, not reported, CPU reads work.
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, imported.buffer, 64 << 10, 64 << 10, 0xABABABABu); });
    CHECK_EQ(Load(a + (64 << 10)), u64{0xABABABABABABABABull});
    CHECK(!WT().Poll(id, 0, n, cur));

    // 2. CPU writes fault and are visible to the GPU through the imported buffer.
    const auto f0 = WT().GetStats().faults;
    Store(a + (300 << 10), 0x1122334455667788ull);
    CHECK_EQ(WT().GetStats().faults, f0 + 1);
    NvnVk::Tex::DeviceBuffer dst;
    CHECK(NvnVk::Tex::DeviceBuffer::Create(ctx, 4096, true, dst));
    if (dst.buffer) {
        ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
            VkBufferCopy c{300 << 10, 0, 4096};
            vkCmdCopyBuffer(cmd, imported.buffer, dst.buffer, 1, &c);
        });
        CHECK_EQ(Load(static_cast<const u8*>(dst.mapped)), u64{0x1122334455667788ull});
        dst.Destroy(ctx);
    }
    u64 c2 = 0;
    std::vector<ByteRun> runs;
    CHECK_EQ(WT().PollRuns(id, 0, n, cur, runs), size_t{1});

    // 3. Re-armed memory keeps working as a GPU target after a poll cycle.
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, imported.buffer, 300 << 10, 4096, 0x01010101u); });
    CHECK_EQ(Load(a + (300 << 10)), u64{0x0101010101010101ull});
    (void)c2;

    ctx.WaitIdle();
    imported.Destroy(ctx);
    WT().Unregister(id);
    munmap(a, n);
    close(fd);
}
