// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Cost model of the write tracker: fault cost per page, mprotect cost per re-arm, Poll cost, and the page-granularity vs
// coarse-region tradeoff. Run: bench_write_tracker [section...]   (sections: fault mprotect poll coarse all)

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "nvn_vk_atomic_ref.h"
#include "texture/write_tracker.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
using Clock = std::chrono::steady_clock;

namespace {

constexpr u64 kPage = 4096;

double Us(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

WriteTracker& WT() { return WriteTracker::Instance(); }

struct Region {
    u8* p{};
    size_t n{};
    int fd{-1};
    bool shared;
    Region(size_t bytes, bool shared_mapping, bool prefault = true) : n(bytes), shared(shared_mapping) {
        if (shared) {
            fd = memfd_create("wt_bench", 0);
            if (fd < 0 || ftruncate(fd, n) != 0) std::abort();
            p = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
        } else {
            p = static_cast<u8*>(mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        }
        if (p == MAP_FAILED) std::abort();
        if (prefault) {
            for (size_t i = 0; i < n; i += kPage) p[i] = 1; // populate page tables so only protection changes are timed
        }
    }
    ~Region() {
        munmap(p, n);
        if (fd >= 0) close(fd);
    }
};

inline void Touch(u8* p) { ::NvnVk::AtomicRef<u8>(*p).store(2, std::memory_order_relaxed); }

double Median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// ---- fault cost -----------------------------------------------------------------------------------------------

void BenchFault() {
    std::printf("\n== fault cost (write to an armed 4 KiB page: SIGSEGV + mprotect(RW) + resume), region=1 page ==\n");
    std::printf("%-28s %8s %12s %12s\n", "case", "pages", "us/fault", "faults/s");
    for (const bool shared : {false, true}) {
        for (const int threads : {1, 4, 8}) {
            const size_t pages = 32768; // 128 MiB
            Region r(pages * kPage, shared);
            const auto id = WT().Register(r.p, r.n, {.readahead_pages = 1, .assume_clean = true});
            std::vector<double> samples;
            for (int rep = 0; rep < 5; ++rep) {
                u64 cur = 0;
                std::vector<ByteRun> runs;
                (void)WT().PollRuns(id, 0, r.n, cur, runs); // re-arm everything
                std::atomic<int> ready{0};
                std::atomic<bool> go{false};
                std::vector<std::thread> ts;
                std::vector<double> times(threads);
                for (int t = 0; t < threads; ++t) {
                    ts.emplace_back([&, t] {
                        const size_t a = pages / threads * t, b = pages / threads * (t + 1);
                        ready.fetch_add(1);
                        while (!go.load()) {
                        }
                        const auto t0 = Clock::now();
                        for (size_t i = a; i < b; ++i) Touch(r.p + i * kPage);
                        times[t] = Us(t0, Clock::now());
                    });
                }
                while (ready.load() != threads) {
                }
                const auto t0 = Clock::now();
                go.store(true);
                for (auto& t : ts) t.join();
                samples.push_back(Us(t0, Clock::now()) / pages); // wall time per page across all threads
            }
            const double us = Median(samples);
            char name[64];
            std::snprintf(name, sizeof(name), "%s, %d thread%s", shared ? "memfd shared" : "anon private", threads,
                          threads > 1 ? "s" : "");
            std::printf("%-28s %8zu %12.2f %12.0f\n", name, pages, us, 1e6 / us);
            WT().Unregister(id);
        }
    }
}

// ---- mprotect cost ---------------------------------------------------------------------------------------------

double RawMprotect(u8* p, size_t bytes, int reps) {
    std::vector<double> s;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = Clock::now();
        mprotect(p, bytes, PROT_READ);
        const auto t1 = Clock::now();
        mprotect(p, bytes, PROT_READ | PROT_WRITE);
        s.push_back(Us(t0, t1));
    }
    return Median(s);
}

void BenchMprotect() {
    std::printf("\n== raw mprotect(PROT_READ) cost (one call; resident pages, RW->RO) ==\n");
    std::printf("%-34s %12s %12s\n", "range", "us/call", "us/page");
    Region small(4 << 20, false);
    for (const u64 pages : {1, 16, 256}) {
        const double us = RawMprotect(small.p + 100 * kPage, pages * kPage, 2000);
        char name[64];
        std::snprintf(name, sizeof(name), "%llu page(s) resident", static_cast<unsigned long long>(pages));
        std::printf("%-34s %12.2f %12.3f\n", name, us, us / pages);
    }
    {
        // a split VMA costs more than a protection change inside an existing one: alternate pages
        std::vector<double> s;
        for (int rep = 0; rep < 20; ++rep) {
            mprotect(small.p, small.n, PROT_READ | PROT_WRITE); // merge back into one VMA
            for (int i = 0; i < 128; ++i) {
                u8* q = small.p + (i * 2) * kPage;
                const auto t0 = Clock::now();
                mprotect(q, kPage, PROT_READ); // every call splits/creates a VMA
                s.push_back(Us(t0, Clock::now()));
            }
        }
        std::printf("%-34s %12.2f %12s\n", "1 page, alternating (VMA split)", Median(s), "-");
        mprotect(small.p, small.n, PROT_READ | PROT_WRITE);
    }
    for (const bool shared : {false, true}) {
        for (const bool touched : {false, true}) {
            const size_t bytes = size_t{1} << 30;
            Region big(bytes, shared, touched);
            const double us = RawMprotect(big.p, bytes, 5);
            char name[64];
            std::snprintf(name, sizeof(name), "1 GiB %s %s", shared ? "memfd" : "anon", touched ? "resident" : "untouched");
            std::printf("%-34s %12.1f %12.4f\n", name, us, us / (bytes / kPage));
        }
    }
    std::printf("\n== tracker re-arm (Poll after dirtying N pages): total time of the faults + the re-arm Poll ==\n");
    std::printf("%-30s %12s %12s %14s\n", "pattern", "fault us/pg", "poll us", "poll us/page");
    for (const bool contiguous : {true, false}) {
        for (const u64 n : {1, 16, 256, 4096}) {
            Region r(64 << 20, false);
            const auto id = WT().Register(r.p, r.n, {.readahead_pages = 1, .assume_clean = true});
            std::vector<double> f, p;
            for (int rep = 0; rep < 9; ++rep) {
                u64 cur = 0;
                std::vector<ByteRun> runs;
                (void)WT().PollRuns(id, 0, r.n, cur, runs);
                const auto t0 = Clock::now();
                for (u64 i = 0; i < n; ++i) Touch(r.p + (contiguous ? i : i * 2) * kPage);
                const auto t1 = Clock::now();
                (void)WT().PollRuns(id, 0, r.n, cur, runs);
                const auto t2 = Clock::now();
                f.push_back(Us(t0, t1) / n);
                p.push_back(Us(t1, t2));
            }
            char name[64];
            std::snprintf(name, sizeof(name), "%llu pages %s", static_cast<unsigned long long>(n),
                          contiguous ? "contiguous" : "every 2nd");
            const double pu = Median(p);
            std::printf("%-30s %12.2f %12.1f %14.3f\n", name, Median(f), pu, pu / n);
            WT().Unregister(id);
        }
    }
}

// ---- poll cost -------------------------------------------------------------------------------------------------

void BenchPoll() {
    std::printf("\n== Poll cost ==\n");
    const size_t size = 490ull << 20;
    Region r(size, true);
    const auto id = WT().Register(r.p, r.n, {.readahead_pages = 1, .assume_clean = true});
    u64 cur = 0;
    std::vector<ByteRun> runs;
    std::printf("%-46s %12s\n", "case", "us");
    auto timeit = [&](const char* name, int reps, auto&& fn) {
        std::vector<double> s;
        for (int i = 0; i < reps; ++i) {
            const auto t0 = Clock::now();
            fn();
            s.push_back(Us(t0, Clock::now()));
        }
        std::printf("%-46s %12.2f\n", name, Median(s));
    };
    timeit("clean 490 MiB (122k pages)", 200, [&] { (void)WT().Poll(id, 0, size, cur); });
    u64 c2 = 0;
    timeit("clean 490 MiB PollRuns", 200, [&] { (void)WT().PollRuns(id, 0, size, c2, runs); });
    for (const u64 bytes : {16ull << 10, 1ull << 20, 64ull << 20}) {
        u64 c = 0;
        char name[64];
        std::snprintf(name, sizeof(name), "clean window %llu KiB", static_cast<unsigned long long>(bytes >> 10));
        timeit(name, 2000, [&] { (void)WT().Poll(id, 100 * kPage, bytes, c); });
    }
    timeit("490 MiB, 1% pages dirty (1.2k faults) + Poll", 5, [&] {
        std::mt19937 rng(1);
        for (int i = 0; i < 1220; ++i) Touch(r.p + (rng() % (size / kPage)) * kPage);
        (void)WT().Poll(id, 0, size, cur);
    });
    {
        std::vector<double> s;
        for (int i = 0; i < 5; ++i) {
            WT().MarkDirty(id, 0, size); // 122k hints, no mprotect
            const auto t0 = Clock::now();
            (void)WT().Poll(id, 0, size, cur); // restamp every page (no mprotect needed for Hint pages)
            s.push_back(Us(t0, Clock::now()));
        }
        std::printf("%-46s %12.2f\n", "490 MiB, every page hinted: Poll only", Median(s));
    }
    {
        std::vector<double> s;
        for (int i = 0; i < 3; ++i) {
            WT().Disarm(id);
            for (size_t o = 0; o < size; o += kPage) Touch(r.p + o);
            WT().ArmAll(); // restamps + one mprotect over the whole 490 MiB (resident)
            const auto t0 = Clock::now();
            (void)WT().Poll(id, 0, size, cur);
            s.push_back(Us(t0, Clock::now()));
        }
        std::printf("%-46s %12.2f\n", "490 MiB: Poll after ArmAll (all restamped)", Median(s));
    }
    WT().Unregister(id);
    // register / arm cost for pool sized ranges
    for (const u64 mb : {64ull, 490ull, 4096ull}) {
        const size_t n = mb << 20;
        Region big(n, true, false);
        const auto t0 = Clock::now();
        const auto rid = WT().Register(big.p, n, {.readahead_pages = 1, .assume_clean = true});
        const auto t1 = Clock::now();
        WT().Unregister(rid);
        const auto t2 = Clock::now();
        std::printf("Register+arm / Unregister %llu MiB (untouched): %.1f us / %.1f us\n",
                    static_cast<unsigned long long>(mb), Us(t0, t1), Us(t1, t2));
    }
}

// ---- coarse regions --------------------------------------------------------------------------------------------

struct CoarseResult {
    double write_ms;
    double poll_ms;
    u64 faults;
    u64 mprotects;
    u64 dirty_pages;
    u64 written_pages;
};

CoarseResult RunCoarse(u32 region, u32 hot, u32 ra, bool sequential, u64 pages, u64 touched_pages) {
    Region r(pages * kPage, true);
    const auto id = WT().Register(r.p, r.n, {.region_pages = region, .hot_threshold = hot, .readahead_pages = ra, .assume_clean = true});
    WT().ResetStats();
    std::vector<u64> order;
    if (sequential) {
        for (u64 i = 0; i < touched_pages; ++i) order.push_back(i);
    } else {
        std::vector<u64> all(pages);
        for (u64 i = 0; i < pages; ++i) all[i] = i;
        std::mt19937 rng(5);
        std::shuffle(all.begin(), all.end(), rng);
        order.assign(all.begin(), all.begin() + touched_pages);
    }
    const auto t0 = Clock::now();
    for (u64 pg : order) {
        u8* p = r.p + pg * kPage;
        // a texture upload writes the whole page; here we write 64 bytes per page to keep memory bandwidth out of the number
        std::memset(p, 7, 64);
    }
    const auto t1 = Clock::now();
    u64 cur = 0;
    std::vector<ByteRun> runs;
    const u64 dirty = WT().PollRuns(id, 0, r.n, cur, runs);
    const auto t2 = Clock::now();
    const auto st = WT().GetStats();
    CoarseResult res{Us(t0, t1) / 1000, Us(t1, t2) / 1000, st.faults, st.handler_mprotects + st.rearm_mprotects, dirty,
                     touched_pages};
    WT().Unregister(id);
    return res;
}

void BenchCoarse() {
    const u64 pages = 16384; // 64 MiB
    std::printf("\n== page granularity vs coarse regions (64 MiB range, memfd shared mapping) ==\n");
    std::printf("Sequential fill of the whole 64 MiB (a texture upload by the game):\n");
    std::printf("%-8s %-4s %-5s %10s %10s %9s %10s %12s\n", "region", "hot", "ra", "write ms", "poll ms", "faults", "mprotects",
                "us/MiB");
    const struct {
        u32 region, hot, ra;
    } cfgs[] = {{1, 1, 1},  {4, 1, 1},  {16, 1, 1},  {16, 2, 1},  {16, 4, 1},   {64, 1, 1},   {64, 4, 1},
                {256, 1, 1}, {256, 4, 1}, {1, 1, 16}, {1, 1, 64}, {1, 1, 256}, {1, 1, 1024}, {16, 4, 64}};
    for (auto c : cfgs) {
        std::vector<CoarseResult> rs;
        for (int i = 0; i < 5; ++i) rs.push_back(RunCoarse(c.region, c.hot, c.ra, true, pages, pages));
        std::sort(rs.begin(), rs.end(), [](auto& a, auto& b) { return a.write_ms + a.poll_ms < b.write_ms + b.poll_ms; });
        const auto& m = rs[2];
        std::printf("%-8u %-4u %-5u %10.2f %10.3f %9llu %10llu %12.1f\n", c.region, c.hot, c.ra, m.write_ms, m.poll_ms,
                    static_cast<unsigned long long>(m.faults), static_cast<unsigned long long>(m.mprotects),
                    (m.write_ms + m.poll_ms) * 1000.0 / 64.0);
    }
    std::printf("\nSparse random writes (2048 of 16384 pages, e.g. small texture updates scattered in a pool): dirty-page\n"
                "over-approximation = reported dirty pages / written pages\n");
    std::printf("%-8s %-4s %-5s %10s %10s %9s %10s %12s\n", "region", "hot", "ra", "write ms", "poll ms", "faults", "dirty pgs",
                "over-approx");
    for (auto c : cfgs) {
        std::vector<CoarseResult> rs;
        for (int i = 0; i < 5; ++i) rs.push_back(RunCoarse(c.region, c.hot, c.ra, false, pages, 2048));
        std::sort(rs.begin(), rs.end(), [](auto& a, auto& b) { return a.write_ms + a.poll_ms < b.write_ms + b.poll_ms; });
        const auto& m = rs[2];
        std::printf("%-8u %-4u %-5u %10.2f %10.3f %9llu %10llu %12.2fx\n", c.region, c.hot, c.ra, m.write_ms, m.poll_ms,
                    static_cast<unsigned long long>(m.faults), static_cast<unsigned long long>(m.dirty_pages),
                    static_cast<double>(m.dirty_pages) / m.written_pages);
    }
    std::printf("\nClustered writes (128 random 1 MiB-aligned 64 KiB blocks written fully = 2048 pages, texture-sized "
                "chunks)\n");
    std::printf("%-8s %-4s %-5s %10s %10s %9s %10s %12s\n", "region", "hot", "ra", "write ms", "poll ms", "faults", "dirty pgs",
                "over-approx");
    for (auto c : cfgs) {
        std::vector<double> w, p;
        u64 faults = 0, dirty = 0;
        for (int rep = 0; rep < 5; ++rep) {
            Region r(pages * kPage, true);
            const auto id = WT().Register(r.p, r.n, {.region_pages = c.region, .hot_threshold = c.hot, .readahead_pages = c.ra, .assume_clean = true});
            WT().ResetStats();
            std::mt19937 rng(9);
            std::vector<u64> blocks(pages / 16);
            for (u64 i = 0; i < blocks.size(); ++i) blocks[i] = i;
            std::shuffle(blocks.begin(), blocks.end(), rng);
            blocks.resize(128);
            const auto t0 = Clock::now();
            for (u64 b : blocks) {
                for (u64 k = 0; k < 16; ++k) std::memset(r.p + (b * 16 + k) * kPage, 7, 64);
            }
            const auto t1 = Clock::now();
            u64 cur = 0;
            std::vector<ByteRun> runs;
            dirty = WT().PollRuns(id, 0, r.n, cur, runs);
            const auto t2 = Clock::now();
            faults = WT().GetStats().faults;
            w.push_back(Us(t0, t1) / 1000);
            p.push_back(Us(t1, t2) / 1000);
            WT().Unregister(id);
        }
        std::printf("%-8u %-4u %-5u %10.2f %10.3f %9llu %10llu %12.2fx\n", c.region, c.hot, c.ra, Median(w), Median(p),
                    static_cast<unsigned long long>(faults), static_cast<unsigned long long>(dirty), dirty / 2048.0);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> sections;
    for (int i = 1; i < argc; ++i) sections.push_back(argv[i]);
    auto want = [&](const char* s) {
        return sections.empty() || std::find(sections.begin(), sections.end(), "all") != sections.end() ||
               std::find(sections.begin(), sections.end(), s) != sections.end();
    };
    std::printf("write tracker bench (%u hardware threads)\n", std::thread::hardware_concurrency());
    if (want("fault")) BenchFault();
    if (want("mprotect")) BenchMprotect();
    if (want("poll")) BenchPoll();
    if (want("coarse")) BenchCoarse();
    return 0;
}
