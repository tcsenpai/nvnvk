// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// See write_tracker.h for the contract. Design summary (the protocol is proven in the comments below):
//
// Per page one atomic 64-bit word: state (3 bits) | stamp << 3. Zero-initialised memory is "all pages Open", so the
// metadata of huge (64 GB arena) ranges costs no RSS until touched.
//
//   Open     page is writable (mprotect RW applied) and has possibly been written since it was last stamped.
//   Armed    page is PROT_READ; `stamp` is the global sequence at which the page was last re-armed (= the sequence the
//            data was current at; every write after this point faults).
//   Hint     Armed + software hint (MarkDirty): page counts as written, no mprotect change (still read-only).
//   Arming   owned by a Poll/Arm: being re-stamped and protected (transient).
//   Opening  owned by a fault handler: being unprotected (transient).
//
// Transitions (every state change that is followed by an mprotect goes through a transient state owned by exactly one
// thread, which makes the mprotect calls on one page totally ordered and keeps "state" and "protection" consistent):
//   handler:   Armed|Hint --CAS--> Opening --mprotect RW--> Open
//   re-arm:    Open|Hint  --CAS--> Arming  --(stamp)--mprotect R--> Armed(stamp)
//   hint:      Armed --CAS--> Hint
// Only the owner of a transient state touches the page's protection. Handlers never touch Arming pages (they wait for
// Armed first), re-armers never touch Opening pages (they leave them; the page is then Open and re-armed by the next
// Poll).
//
// Why no write is ever lost (consumer N, page P):
//  (a) Poll step 1 puts every Open/Hint page of the window into Armed state with stamp s, where s is drawn from the
//      global counter AFTER the page was observed Open (the CAS to Arming precedes the fetch_add). The mprotect
//      completes (TLB shootdown IPI: all CPUs see PROT_READ, store buffers of the writers drain on the IPI) before
//      Armed is published, so every store that is not faulting has finished before a Poll that sees Armed.
//  (b) Poll step 2 loads the cursor c from the global counter BEFORE reading the page words and compares each Armed
//      page's stamp with the consumer's old cursor. A page that is written after the read of its word becomes Open
//      (after the fault) and is then re-stamped by some Poll with s drawn after that read, hence s > c: the next Poll
//      of this consumer (old cursor = c) sees it. No ordering between fetch_add and the later store of the stamp can
//      hide a page: the stamp is stored only while the page is in Arming, and readers wait for Arming to end.
//  (c) Pages that are Open/Opening/Hint when step 2 reads them (written after step 1) are reported dirty without
//      waiting; they are re-stamped by the next Poll with a stamp > c.
//  (d) A store that faults concurrently with a re-arm of the same page: handler state CAS can only succeed from Armed,
//      re-arm CAS only from Open/Hint, the loser re-reads. Two handlers on the same page: one wins Opening, the other
//      waits for Open and returns (the store retries). A stale handler (page re-armed since the fault) sees Armed again
//      and unprotects once more: harmless.
//
// Handler robustness: ranges live in a RangeIndex (range_index.h: sorted snapshot, binary search, read-copy-update) and their
// Entry objects in lazily allocated chunks that are never freed, so the table has no small fixed capacity (kMaxRanges =
// 65536 live ranges, a loud error beyond) and the handler needs no lock and no allocation. Unregister marks the entry dying
// first (handlers then just return, the page being made writable), removes it from the index (which waits for the handlers
// that can still hold it) and then frees the metadata.

#include "texture/write_tracker.h"

#include <algorithm>
#include <bit>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <chrono>
#include <deque>
#include <pthread.h>

#include <sched.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include "nvn_vk_log.h"
#include "texture/range_index.h"

namespace NvnVk::Tex {
namespace {

constexpr u64 kPageShift = 12;
constexpr u64 kPageSize = u64{1} << kPageShift;
constexpr u64 kStateMask = 7;
constexpr u64 kStampShift = 3;
constexpr u32 kMaxRegionPages = 4096;
constexpr u32 kMaxHandlerSpins = 20000;

enum : u64 { kOpen = 0, kArmed = 1, kHint = 2, kArming = 3, kOpening = 4, kDetached = 5, kRemapping = 6, kHot = 7 };
enum : u32 { kFree = 0, kActive = 1, kDying = 2 };

using Word = std::atomic<u64>;
using Hash = std::atomic<u64>;
using Heat = std::atomic<u32>;
using Counter = std::atomic<u8>;

struct Entry {
    std::atomic<u32> state{kFree};
    u32 generation{0};
    std::atomic<std::uintptr_t> base{0};
    std::atomic<std::uintptr_t> end{0};
    std::atomic<bool> degraded{false};
    std::atomic<bool> disarmed{false};
    std::atomic<bool> degraded_logged{false};
    u64 npages{0};
    Word* words{nullptr};
    Counter* counters{nullptr}; // one per region; null when region_shift == 0
    u32 region_shift{0};
    u32 hot_threshold{1};
    u32 readahead{1};
    std::atomic<u64> streams[16]{};
    void* meta{nullptr}; // one mapping holds words | hashes | heat | counters
    size_t meta_bytes{0};
    Hash* hashes{nullptr}; // per page content hash of demoted (Hot) pages, 0 = none
    Heat* heat{nullptr};   // per page: low 16 bits epoch of the last fault (Hot: of the last change), streak, repeats
    unsigned char* watch_base{nullptr}; // watch word of page 0 (null/0 = mprotect only)
    u64 watch_stride{0};
    u64 watch_bit{0};
};

struct AtomicStats {
    std::atomic<u64> faults{0}, spurious{0}, coarse_opens{0}, pages_opened{0}, handler_mprotects{0}, chained{0};
    std::atomic<u64> rearm_mprotects{0}, pages_rearmed{0}, polls{0}, polls_dirty{0}, mark_dirty_pages{0};
    std::atomic<u64> degraded{0};
    std::atomic<u64> remaps{0}, pages_detached{0}, pages_reattached{0}, host_opens{0}, watch_sets{0};
    std::atomic<u64> hot_demotions{0}, hot_promotions{0}, hot_hash_pages{0}, hot_hash_changed{0}, hot_pages{0};
};

// Entries live in chunks allocated on demand and never freed: a RangeId names a slot, consumers dereference the entry without a
// lock, the handler finds it through g_index.
constexpr u32 kChunkShift = 8;
constexpr u32 kChunkSize = 1u << kChunkShift;
constexpr u32 kMaxChunks = WriteTracker::kMaxRanges >> kChunkShift;
constexpr u32 kSlotBits = 16;
constexpr u32 kSlotMask = (1u << kSlotBits) - 1;
constexpr std::size_t kFreeSlotReserve = 256; // freed slots are reused FIFO once this many are waiting (long generation cycle)
static_assert(WriteTracker::kMaxRanges == (1u << kSlotBits), "RangeId = generation << 16 | slot");
std::atomic<Entry*> g_chunks[kMaxChunks];
std::atomic<u32> g_slots_used{0};     // slots ever handed out (fresh slots are taken in order)
std::deque<u32> g_free_slots;         // freed slots, FIFO (g_mutex)
RangeIndex& g_index = *new RangeIndex; // never destroyed: a late fault can still run the handler at process exit
std::atomic<u64> g_active_ranges{0}, g_active_pages{0}, g_peak_ranges{0}, g_register_calls{0}, g_register_ns{0},
    g_register_refused{0};
std::atomic<u32> g_max_live{WriteTracker::kMaxRanges}; // live-range limit (lowered by tests only)

inline Entry* SlotEntry(u32 slot) { return g_chunks[slot >> kChunkShift].load(std::memory_order_acquire) + (slot & (kChunkSize - 1)); }
std::atomic<u64> g_seq{0};            // global write sequence
std::atomic<u32> g_epoch{1};          // frame counter of the hot-page policy
std::atomic<u32> g_hot_faults{0};     // demote a page that faults this often within one epoch (0 = off)
std::atomic<u32> g_hot_streak{0};     // ... or in this many consecutive epochs (0 = off)
std::atomic<u32> g_hot_cool{8};       // promote a demoted page unchanged for this many epochs (0 = never)
std::atomic<u32> g_default_region{1};
std::atomic<u32> g_default_hot{1};
std::atomic<u32> g_default_readahead{WriteTracker::kDefaultReadaheadPages};
AtomicStats g_stats;
std::mutex g_mutex; // Register/Unregister/Install only, never taken by the handler
std::atomic<WriteTracker::MprotectFn> g_mprotect{nullptr};

// Previously installed dispositions (double buffered so Reinstall can swap while handlers read).
struct sigaction g_old[2];
std::atomic<u32> g_old_index{0};
std::atomic<bool> g_handler_installed{false};

// Cycle guard of Chain(): ucontext and stack frame of the fault currently being forwarded. If the forwardee calls us back
// with the same ucontext from a deeper frame, the handlers form a cycle. A stale value (the forwardee longjmp'ed out) is
// never "deeper" than a later forward at the same stack position, so it is harmless.
thread_local const void* t_chain_ctx = nullptr;
thread_local const void* t_chain_frame = nullptr;

inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

inline void Relax(u32& n) {
    if (++n < 128) {
        CpuRelax();
    } else {
        sched_yield();
    }
}

inline int Mprotect(std::uintptr_t addr, u64 len, int prot) {
    const auto fn = g_mprotect.load(std::memory_order_relaxed);
    return fn ? fn(reinterpret_cast<void*>(addr), len, prot) : mprotect(reinterpret_cast<void*>(addr), len, prot);
}

inline u64 State(u64 w) { return w & kStateMask; }
inline u64 Stamp(u64 w) { return w >> kStampShift; }
inline u64 WithState(u64 w, u64 st) { return (w & ~kStateMask) | st; }

// Watch-word write barrier (RangeOptions::Watch): the page table's per-page word, bit set while a page is Armed.
inline Word* WatchWord(const Entry& e, u64 page) { return reinterpret_cast<Word*>(e.watch_base + page * e.watch_stride); }
void WatchSet(Entry& e, u64 a, u64 b) {
    if (e.watch_bit == 0) {
        return;
    }
    for (u64 i = a; i < b; ++i) {
        WatchWord(e, i)->fetch_or(e.watch_bit, std::memory_order_relaxed);
    }
    g_stats.watch_sets.fetch_add(b - a, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst); // visible before the page is published Armed
}
void WatchClear(Entry& e, u64 a, u64 b) {
    if (e.watch_bit == 0) {
        return;
    }
    for (u64 i = a; i < b; ++i) {
        WatchWord(e, i)->fetch_and(~e.watch_bit, std::memory_order_relaxed);
    }
}

// 64-bit content hash of one 4 KiB page (4 independent multiply-rotate lanes: ~0.1 us per page). Never 0 (0 = "no hash").
inline u64 HashPage(const void* page) {
    constexpr u64 kMul = 0x9E3779B97F4A7C15ull;
    constexpr u64 kMul2 = 0xC2B2AE3D27D4EB4Full;
    u64 a = 0x243F6A8885A308D3ull, b = 0x13198A2E03707344ull, c = 0xA4093822299F31D0ull, d = 0x082EFA98EC4E6C89ull;
    const auto* p = static_cast<const unsigned char*>(page);
    for (u64 i = 0; i < kPageSize; i += 32) {
        u64 v[4];
        std::memcpy(v, p + i, 32);
        a = (std::rotl(a ^ v[0], 29)) * kMul;
        b = (std::rotl(b ^ v[1], 29)) * kMul;
        c = (std::rotl(c ^ v[2], 29)) * kMul;
        d = (std::rotl(d ^ v[3], 29)) * kMul;
    }
    u64 h = (a ^ std::rotl(b, 17) ^ std::rotl(c, 34) ^ std::rotl(d, 51)) * kMul2;
    h ^= h >> 32;
    return h ? h : 1;
}

void WriteStderr(const char* msg) {
    // Async-signal-safe diagnostic: write(2) of a literal.
    const size_t n = std::strlen(msg);
    [[maybe_unused]] const auto r = write(STDERR_FILENO, msg, n);
}

// ------------------------------------------------------------------------------------------------------------
// Degradation: mprotect failed (e.g. ENOMEM from the VMA limit), so the page can't be tracked any more. The only safe
// reaction is to stop tracking the whole range: make it writable, Poll then reports "dirty" always.

// MakeWritable: every page that is not Detached (unmapped / non-RW mapping, which must stay as the guest set it) becomes
// PROT_READ|PROT_WRITE, one mprotect per run; with `store_open` the page words go to Open afterwards. Returns false if
// an mprotect failed.
bool MakeWritable(Entry& e, bool store_open) {
    const std::uintptr_t base = e.base.load(std::memory_order_relaxed);
    WatchClear(e, 0, e.npages); // every page, detached ones included: nothing may keep routing stores to the host
    bool ok = true;
    u64 run = ~u64{0};
    for (u64 i = 0; i <= e.npages; ++i) {
        const bool detached = i == e.npages || State(e.words[i].load(std::memory_order_acquire)) == kDetached;
        if (!detached) {
            if (run == ~u64{0}) {
                run = i;
            }
        } else if (run != ~u64{0}) {
            if (Mprotect(base + run * kPageSize, (i - run) * kPageSize, PROT_READ | PROT_WRITE) != 0) {
                ok = false;
            }
            run = ~u64{0};
        }
    }
    if (store_open) {
        for (u64 i = 0; i < e.npages; ++i) {
            const u64 w = e.words[i].load(std::memory_order_relaxed);
            if (State(w) == kDetached) {
                continue;
            }
            if (State(w) == kHot) {
                g_stats.hot_pages.fetch_sub(1, std::memory_order_relaxed);
            }
            e.words[i].store(WithState(w, kOpen), std::memory_order_release);
        }
    }
    return ok;
}

bool Degrade(Entry& e) {
    if (!e.degraded.exchange(true, std::memory_order_acq_rel)) {
        g_stats.degraded.fetch_add(1, std::memory_order_relaxed);
        WriteStderr("[nvn_vk] write tracker: mprotect failed, range tracking disabled (Poll will report dirty)\n");
    }
    if (!MakeWritable(e, false)) {
        WriteStderr("[nvn_vk] write tracker: cannot make a degraded range writable again, aborting fault\n");
        return false;
    }
    return true;
}

// Stores Open into [a, b) (pages owned in a transient state by the caller).
inline void StoreOpen(Entry& e, u64 a, u64 b) {
    for (u64 i = a; i < b; ++i) {
        const u64 w = e.words[i].load(std::memory_order_relaxed);
        e.words[i].store(WithState(w, kOpen), std::memory_order_release);
    }
}

// Heat bookkeeping of the page we just took ownership of in the handler (hot-page policy): counts faults per epoch and
// consecutive epochs with a fault. Returns true if the page should be demoted (stay writable, validated by hash).
bool NoteFaultHeat(Entry& e, u64 page) {
    const u32 faults_thr = g_hot_faults.load(std::memory_order_relaxed);
    const u32 streak_thr = g_hot_streak.load(std::memory_order_relaxed);
    if ((faults_thr | streak_thr) == 0) {
        return false;
    }
    const u32 epoch = g_epoch.load(std::memory_order_relaxed) & 0xFFFF;
    const u32 h = e.heat[page].load(std::memory_order_relaxed);
    const u32 last = h & 0xFFFF;
    u32 streak = (h >> 16) & 0xFF;
    u32 rep = h >> 24;
    if (last == epoch && streak != 0) {
        rep = std::min<u32>(rep + 1, 255); // faulted again in the same epoch (a Poll re-armed it in between)
    } else {
        streak = (last == ((epoch - 1) & 0xFFFF) && streak != 0) ? std::min<u32>(streak + 1, 255) : 1;
        rep = 0;
    }
    e.heat[page].store(epoch | (streak << 16) | (rep << 24), std::memory_order_relaxed);
    return (faults_thr != 0 && rep + 1 >= faults_thr) || (streak_thr != 0 && streak >= streak_thr);
}

// Handler side: unprotect [a, b) (all in Opening, owned by the caller). Page `hot` (if inside) becomes a demoted Hot page
// instead of Open. Returns false if the process cannot continue.
bool UnprotectOwned(Entry& e, u64 a, u64 b, u64 hot = ~u64{0}) {
    const std::uintptr_t base = e.base.load(std::memory_order_relaxed);
    g_stats.handler_mprotects.fetch_add(1, std::memory_order_relaxed);
    const bool failed = Mprotect(base + a * kPageSize, (b - a) * kPageSize, PROT_READ | PROT_WRITE) != 0;
    WatchClear(e, a, b);
    const bool ok = !failed || Degrade(e);
    for (u64 i = a; i < b; ++i) {
        const u64 w = e.words[i].load(std::memory_order_relaxed);
        if (i == hot && !failed) {
            e.hashes[i].store(0, std::memory_order_relaxed); // no baseline: the first refresh reports it changed
            e.heat[i].store(g_epoch.load(std::memory_order_relaxed) & 0xFFFF, std::memory_order_relaxed);
            g_stats.hot_demotions.fetch_add(1, std::memory_order_relaxed);
            g_stats.hot_pages.fetch_add(1, std::memory_order_relaxed);
            e.words[i].store(WithState(w, kHot), std::memory_order_release);
        } else {
            e.words[i].store(WithState(w, kOpen), std::memory_order_release);
        }
    }
    if (!failed) {
        g_stats.pages_opened.fetch_add(b - a, std::memory_order_relaxed);
    }
    return ok;
}

// Tries to claim an Armed/Hint page for a coarse unprotect.
inline bool TryClaim(Entry& e, u64 page) {
    u64 w = e.words[page].load(std::memory_order_acquire);
    while (true) {
        const u64 st = State(w);
        if (st != kArmed && st != kHint) {
            return false;
        }
        if (e.words[page].compare_exchange_weak(w, WithState(w, kOpening), std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
            return true;
        }
    }
}

// Returns true if the fault was handled (the faulting instruction will be retried), false to chain.
// The in-flight counter is held by the caller.
bool HandleFault(Entry& e, std::uintptr_t addr) {
    if (e.state.load(std::memory_order_acquire) != kActive) {
        return true; // dying: Unregister is making everything writable, the retry will succeed
    }
    const u64 page = (addr - e.base.load(std::memory_order_relaxed)) >> kPageShift;
    if (State(e.words[page].load(std::memory_order_acquire)) == kDetached) {
        return false; // unmapped / non-RW mapping: not ours, a foreign fault
    }
    if (e.disarmed.load(std::memory_order_acquire) || e.degraded.load(std::memory_order_acquire)) {
        // Tracking stopped: just make sure it is writable.
        g_stats.handler_mprotects.fetch_add(1, std::memory_order_relaxed);
        const std::uintptr_t base = e.base.load(std::memory_order_relaxed);
        return Mprotect(base + page * kPageSize, kPageSize, PROT_READ | PROT_WRITE) == 0;
    }

    u32 spins = 0;
    u64 w = e.words[page].load(std::memory_order_acquire);
    while (true) {
        const u64 st = State(w);
        if (st == kArmed || st == kHint) {
            if (!e.words[page].compare_exchange_weak(w, WithState(w, kOpening), std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
                continue; // w was refreshed
            }
            break; // we own the page
        }
        if (st == kOpen || st == kHot) {
            // Someone else unprotected it (or a stale fault): just retry the instruction.
            g_stats.spurious.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        if (st == kDetached) {
            return false; // unmapped / non-RW mapping: not ours, a foreign fault
        }
        // Arming (a Poll is protecting it) or Opening (another handler): wait for the transition to finish.
        if (++spins > kMaxHandlerSpins) {
            g_stats.spurious.fetch_add(1, std::memory_order_relaxed);
            return true; // the retry faults again if it is still protected
        }
        Relax(spins);
        w = e.words[page].load(std::memory_order_acquire);
    }

    g_stats.faults.fetch_add(1, std::memory_order_relaxed);
    const bool demote = NoteFaultHeat(e, page);

    u64 rs = page, re = page + 1;
    if (e.region_shift != 0) {
        const u64 region = page >> e.region_shift;
        const u8 n = e.counters[region].load(std::memory_order_relaxed);
        const u32 hits = u32{n} + 1;
        if (n < 255) {
            e.counters[region].store(static_cast<u8>(n + 1), std::memory_order_relaxed);
        }
        if (hits >= e.hot_threshold) {
            rs = region << e.region_shift;
            re = std::min<u64>(rs + (u64{1} << e.region_shift), e.npages);
        }
    }
    if (e.readahead > 1 && re == page + 1) {
        // Sequential-write detection: a fault on the page right after the window opened by the previous fault of a
        // stream doubles the window (1, 2, 4, ... readahead pages); any other fault starts at one page again, so random
        // writes stay exact. Up to 16 streams are tracked (hashed by the 1 MiB block of their last page); the table is a
        // heuristic only (races just pick a different window size).
        u32 streak = 0;
        if (page > 0) {
            const u64 v = e.streams[((page - 1) >> 8) & 15].load(std::memory_order_relaxed);
            if ((v >> 8) == page) {
                streak = static_cast<u32>(v & 0xFF) + 1;
            }
        }
        const u64 w = std::min<u64>(u64{1} << std::min<u32>(streak, 12), e.readahead);
        re = std::min<u64>(page + w, e.npages);
        e.streams[((re - 1) >> 8) & 15].store((re << 8) | std::min<u32>(streak, 255), std::memory_order_relaxed);
    }
    if (re == page + 1 && rs == page) {
        return UnprotectOwned(e, page, page + 1, demote ? page : ~u64{0});
    }
    // Claim every Armed/Hint page of [rs, re) in runs and unprotect each run with one mprotect.
    g_stats.coarse_opens.fetch_add(1, std::memory_order_relaxed);
    bool ok = true;
    u64 run_start = ~u64{0};
    for (u64 j = rs; j < re; ++j) {
        const bool owned = (j == page) || TryClaim(e, j);
        if (owned) {
            if (run_start == ~u64{0}) {
                run_start = j;
            }
        } else if (run_start != ~u64{0}) {
            ok = UnprotectOwned(e, run_start, j, demote ? page : ~u64{0}) && ok;
            run_start = ~u64{0};
        }
    }
    if (run_start != ~u64{0}) {
        ok = UnprotectOwned(e, run_start, re, demote ? page : ~u64{0}) && ok;
    }
    return ok;
}

Entry* FindEntry(const RangeIndex::Reader& reader, std::uintptr_t addr) {
    const RangeIndex::Item* item = reader.Find(addr);
    if (!item) {
        return nullptr;
    }
    Entry* e = SlotEntry(item->value);
    const u32 s = e->state.load(std::memory_order_acquire);
    if (s != kActive && s != kDying) {
        return nullptr;
    }
    if (addr < e->base.load(std::memory_order_relaxed) || addr >= e->end.load(std::memory_order_relaxed)) {
        return nullptr;
    }
    return e;
}

void Chain(int sig, siginfo_t* info, void* ctx) {
    const void* frame = __builtin_frame_address(0);
    g_stats.chained.fetch_add(1, std::memory_order_relaxed);
    const struct sigaction& old = g_old[g_old_index.load(std::memory_order_acquire)];
    const bool cycle = (t_chain_ctx == ctx && frame < t_chain_frame);
    if (cycle || (!(old.sa_flags & SA_SIGINFO) && (old.sa_handler == SIG_DFL || old.sa_handler == SIG_IGN))) {
        // Nobody to forward to (or the forwardee forwards back to us): restore the default action; the faulting
        // instruction re-executes and kills the process with the usual SIGSEGV report.
        struct sigaction dfl;
        std::memset(&dfl, 0, sizeof(dfl));
        dfl.sa_handler = SIG_DFL;
        sigemptyset(&dfl.sa_mask);
        sigaction(sig, &dfl, nullptr);
        return;
    }
    t_chain_ctx = ctx;
    t_chain_frame = frame;
    if (old.sa_flags & SA_NODEFER) {
        // The previous handler ran with its signal unblocked; keep that property.
        sigset_t s;
        sigemptyset(&s);
        sigaddset(&s, sig);
        pthread_sigmask(SIG_UNBLOCK, &s, nullptr);
    }
    if (old.sa_flags & SA_SIGINFO) {
        old.sa_sigaction(sig, info, ctx);
    } else {
        old.sa_handler(sig);
    }
    t_chain_ctx = nullptr;
    t_chain_frame = nullptr;
}

void Handler(int sig, siginfo_t* info, void* ctx) {
    const int saved_errno = errno;
    bool handled = false;
    if (info && info->si_code == SEGV_ACCERR) {
        const auto addr = reinterpret_cast<std::uintptr_t>(info->si_addr);
        // The read section keeps the index snapshot and every entry metadata reachable from it alive (Unregister removes the
        // range from the index and waits for the readers of the previous snapshot before it frees anything).
        const RangeIndex::Reader reader(g_index);
        if (Entry* e = FindEntry(reader, addr)) {
            handled = HandleFault(*e, addr);
        }
    }
    if (!handled) {
        Chain(sig, info, ctx);
    }
    errno = saved_errno;
}

bool InstallHandlerLocked(bool force_reinstall) {
    struct sigaction cur;
    std::memset(&cur, 0, sizeof(cur));
    if (sigaction(SIGSEGV, nullptr, &cur) != 0) {
        NVNVK_LOG_ERROR("write tracker: sigaction query failed (errno %d)", errno);
        return false;
    }
    const bool is_ours = (cur.sa_flags & SA_SIGINFO) && cur.sa_sigaction == &Handler;
    if (is_ours) {
        return false;
    }
    if (g_handler_installed.load() && !force_reinstall) {
        return false;
    }
    // Publish the previous disposition in the inactive slot, then flip.
    const u32 next = g_handler_installed.load() ? 1 - g_old_index.load() : g_old_index.load();
    g_old[next] = cur;
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = &Handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    g_old_index.store(next, std::memory_order_release);
    if (sigaction(SIGSEGV, &sa, nullptr) != 0) {
        NVNVK_LOG_ERROR("write tracker: installing the SIGSEGV handler failed (errno %d)", errno);
        return false;
    }
    g_handler_installed.store(true);
    return true;
}

// ------------------------------------------------------------------------------------------------------------
// Consumer side

struct Run {
    u64 first;
    u64 count;
    bool need_mprotect;
};

struct HotPage {
    u64 page;
    u64 old_word;
    u64 hash;
    bool changed;
};

// Armed again after a quiet period: the page is owned (Arming). Protects it, re-hashes (a write between the first hash and
// the protection must not be lost) and publishes Armed.
bool PromoteHot(Entry& e, u64 page, u64 old_word, u64 hash) {
    const std::uintptr_t base = e.base.load(std::memory_order_relaxed);
    g_stats.rearm_mprotects.fetch_add(1, std::memory_order_relaxed);
    if (Mprotect(base + page * kPageSize, kPageSize, PROT_READ) != 0) {
        NVNVK_LOG_ERROR("write tracker: mprotect(PROT_READ) failed (errno %d): range disabled, Poll reports dirty from "
                        "now on",
                        errno);
        Degrade(e);
        e.words[page].store(old_word, std::memory_order_release);
        return false;
    }
    WatchSet(e, page, page + 1);
    u64 stamp = Stamp(old_word);
    if (HashPage(reinterpret_cast<const void*>(base + page * kPageSize)) != hash) {
        stamp = g_seq.fetch_add(1, std::memory_order_seq_cst) + 1; // changed in between: fresh stamp, drawn after the protection
    }
    e.heat[page].store(g_epoch.load(std::memory_order_relaxed) & 0xFFFF, std::memory_order_relaxed);
    e.words[page].store((stamp << kStampShift) | kArmed, std::memory_order_release);
    g_stats.hot_pages.fetch_sub(1, std::memory_order_relaxed);
    g_stats.hot_promotions.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Re-arms the Open/Hint pages of [p0, p1): claims them (Arming), draws a stamp, protects each coalesced run and
// publishes Armed(stamp). Demoted (Hot) pages of the window are claimed too and validated by content hash: a changed
// hash gets the new stamp (the page stays writable). Returns false if the range got degraded.
bool RearmPages(Entry& e, u64 p0, u64 p1, bool* skipped_owned = nullptr) {
    thread_local std::vector<Run> runs;
    thread_local std::vector<HotPage> hot;
    runs.clear();
    hot.clear();
    u64 owned_pages = 0;
    const std::uintptr_t base = e.base.load(std::memory_order_relaxed);
    for (u64 i = p0; i < p1;) {
        u64 w = e.words[i].load(std::memory_order_acquire);
        const u64 st = State(w);
        if (st == kOpen || st == kHint) {
            if (!e.words[i].compare_exchange_strong(w, WithState(w, kArming), std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
                continue; // changed under us (handler took a Hint page): re-read
            }
            ++owned_pages;
            const bool need = st == kOpen;
            if (!runs.empty() && runs.back().first + runs.back().count == i) {
                ++runs.back().count;
                runs.back().need_mprotect |= need;
            } else {
                runs.push_back({i, 1, need});
            }
        } else if (st == kHot) {
            if (!e.words[i].compare_exchange_strong(w, WithState(w, kArming), std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
                continue;
            }
            // Hashed after the claim, stamped after the hash: a write after this read is caught by the next hash.
            const u64 h = HashPage(reinterpret_cast<const void*>(base + i * kPageSize));
            const bool changed = e.hashes[i].load(std::memory_order_acquire) != h;
            g_stats.hot_hash_pages.fetch_add(1, std::memory_order_relaxed);
            if (changed) {
                g_stats.hot_hash_changed.fetch_add(1, std::memory_order_relaxed);
            }
            hot.push_back({i, w, h, changed});
        }
        if (st == kArming && skipped_owned) {
            *skipped_owned = true; // another poller is validating this page: PollImpl waits and validates it again itself
        }
        ++i; // Armed: nothing to do; Arming/Opening: owned by someone else, left as is
    }
    if (runs.empty() && hot.empty()) {
        return !e.degraded.load(std::memory_order_acquire);
    }
    bool need_stamp = !runs.empty();
    for (const HotPage& h : hot) {
        need_stamp |= h.changed;
    }
    // The stamp is drawn after every page of the batch was observed Open (see the header comment, point (a)).
    const u64 stamp = need_stamp ? g_seq.fetch_add(1, std::memory_order_seq_cst) + 1 : 0;
    bool ok = !e.degraded.load(std::memory_order_acquire);
    for (const Run& r : runs) {
        if (ok && r.need_mprotect) {
            g_stats.rearm_mprotects.fetch_add(1, std::memory_order_relaxed);
            if (Mprotect(base + r.first * kPageSize, r.count * kPageSize, PROT_READ) != 0) {
                NVNVK_LOG_ERROR("write tracker: mprotect(PROT_READ) failed (errno %d): range disabled, Poll reports "
                                "dirty from now on",
                                errno);
                Degrade(e);
                ok = false;
            }
        }
        if (!ok) {
            StoreOpen(e, r.first, r.first + r.count);
            continue;
        }
        if (e.region_shift != 0) {
            for (u64 g = r.first >> e.region_shift; g <= (r.first + r.count - 1) >> e.region_shift; ++g) {
                e.counters[g].store(0, std::memory_order_relaxed);
            }
        }
        WatchSet(e, r.first, r.first + r.count); // after the protection, before Armed is published
        const u64 word = (stamp << kStampShift) | kArmed;
        for (u64 i = r.first; i < r.first + r.count; ++i) {
            e.words[i].store(word, std::memory_order_release);
        }
    }
    if (!hot.empty()) {
        const u32 epoch = g_epoch.load(std::memory_order_relaxed);
        const u32 cool = g_hot_cool.load(std::memory_order_relaxed);
        for (const HotPage& h : hot) {
            if (h.changed) {
                e.hashes[h.page].store(h.hash, std::memory_order_release);
                e.heat[h.page].store(epoch & 0xFFFF, std::memory_order_relaxed);
                e.words[h.page].store((stamp << kStampShift) | kHot, std::memory_order_release);
            } else if (ok && cool != 0 &&
                       ((epoch - e.heat[h.page].load(std::memory_order_relaxed)) & 0xFFFF) >= cool &&
                       PromoteHot(e, h.page, h.old_word, h.hash)) {
                ok = !e.degraded.load(std::memory_order_acquire);
            } else {
                e.words[h.page].store(WithState(h.old_word, kHot), std::memory_order_release);
            }
        }
    }
    g_stats.pages_rearmed.fetch_add(owned_pages, std::memory_order_relaxed);
    return ok;
}

struct RunSink {
    std::vector<ByteRun>* out;
    u64 offset, end; // window in bytes
    mutable u64 pages = 0;

    void AddPage(u64 page) const {
        const u64 b = std::max(page << kPageShift, offset);
        const u64 e = std::min((page + 1) << kPageShift, end);
        ++pages;
        if (!out->empty() && out->back().offset + out->back().len == b) {
            out->back().len += e - b;
        } else {
            out->push_back({b, e - b});
        }
    }
};

struct SampleResult {
    bool dirty = false;
    bool needs_rearm = false;
};

// Reads the window's pages. first_pass: stop at the first Open/Hint page (the caller re-arms and samples again).
SampleResult Sample(Entry& e, u64 p0, u64 p1, u64 last_seen, bool first_pass, const RunSink* sink) {
    SampleResult r;
    for (u64 i = p0; i < p1; ++i) {
        u64 w = e.words[i].load(std::memory_order_acquire);
        if (State(w) == kArmed && Stamp(w) <= last_seen) {
            continue; // the common, clean case
        }
        u32 spins = 0;
        while (State(w) == kArming) { // another consumer is protecting this page: its stamp is not final yet
            Relax(spins);
            w = e.words[i].load(std::memory_order_acquire);
        }
        switch (State(w)) {
        case kArmed:
            if (Stamp(w) <= last_seen) {
                continue;
            }
            break;
        case kHot: // validated by hash in RearmPages (first pass); afterwards stamped like an armed page
            if (first_pass) {
                r.needs_rearm = true;
                return r;
            }
            if (Stamp(w) <= last_seen) {
                continue;
            }
            break;
        case kOpen:
        case kHint:
            if (first_pass) {
                r.needs_rearm = true;
                return r;
            }
            break;
        default: // Opening: a handler is unprotecting it right now, the store is about to happen; Detached/Remapping: dirty
            break;
        }
        r.dirty = true;
        if (sink) {
            sink->AddPage(i);
        } else if (!first_pass) {
            return r; // nothing more to learn
        } else {
            // first pass without runs: keep going, a later Open page must still trigger the re-arm
        }
    }
    return r;
}

Entry* Resolve(WriteTracker::RangeId id) {
    const u32 slot = id & kSlotMask;
    if (id == 0 || slot >= g_slots_used.load(std::memory_order_acquire)) {
        return nullptr;
    }
    Entry* chunk = g_chunks[slot >> kChunkShift].load(std::memory_order_acquire);
    if (!chunk) {
        return nullptr;
    }
    Entry& e = chunk[slot & (kChunkSize - 1)];
    if (e.state.load(std::memory_order_acquire) != kActive || e.generation != (id >> kSlotBits)) {
        return nullptr;
    }
    return &e;
}

void LogInvalid(const char* fn, u32 id) {
    static std::atomic<bool> once{false};
    if (!once.exchange(true)) {
        NVNVK_LOG_ERROR("write tracker: %s with invalid/stale RangeId %u (further occurrences not logged)", fn, id);
    }
}

void LogDegradedOnce(Entry& e) {
    if (!e.degraded_logged.exchange(true)) {
        NVNVK_LOG_ERROR("write tracker: range at %p is degraded (mprotect failed): every Poll reports dirty",
                        reinterpret_cast<void*>(e.base.load()));
    }
}

// Returns the dirty page count if `runs` is given, else 0/1 (dirty).
u64 PollImpl(Entry& e, u64 offset, u64 len, u64& last_seen, std::vector<ByteRun>* runs) {
    g_stats.polls.fetch_add(1, std::memory_order_relaxed);
    if (runs) {
        runs->clear();
    }
    const u64 size = e.npages << kPageShift;
    if (offset > size || len > size - offset) {
        NVNVK_LOG_ERROR("write tracker: Poll window [0x%llx,+0x%llx) outside the range (size 0x%llx)",
                        static_cast<unsigned long long>(offset), static_cast<unsigned long long>(len),
                        static_cast<unsigned long long>(size));
        return 1;
    }
    if (len == 0) {
        return 0;
    }
    const u64 p0 = offset >> kPageShift;
    const u64 p1 = (offset + len + kPageSize - 1) >> kPageShift;
    auto all_dirty = [&]() -> u64 {
        last_seen = g_seq.load(std::memory_order_seq_cst);
        if (runs) {
            runs->push_back({offset, len});
        }
        g_stats.polls_dirty.fetch_add(1, std::memory_order_relaxed);
        return p1 - p0;
    };
    if (e.degraded.load(std::memory_order_acquire)) {
        LogDegradedOnce(e);
        return all_dirty();
    }
    if (e.disarmed.load(std::memory_order_acquire)) {
        return all_dirty();
    }
    RunSink sink{runs, offset, offset + len};
    const RunSink* sinkp = runs ? &sink : nullptr;

    u64 cursor = g_seq.load(std::memory_order_seq_cst);
    SampleResult r = Sample(e, p0, p1, last_seen, true, sinkp);
    if (r.needs_rearm) {
        if (runs) {
            runs->clear();
            sink.pages = 0;
        }
        // A page that another poller owns (Arming) was validated at ITS point in time, which can predate this call: wait until it
        // is published and validate it again (all pages of this batch are published, so waiting cannot deadlock).
        bool skipped = true;
        while (skipped) {
            skipped = false;
            if (!RearmPages(e, p0, p1, &skipped)) {
                LogDegradedOnce(e);
                return all_dirty();
            }
            if (skipped) {
                u32 spins = 0;
                for (u64 i = p0; i < p1; ++i) {
                    while (State(e.words[i].load(std::memory_order_acquire)) == kArming) {
                        Relax(spins);
                    }
                }
            }
        }
        cursor = g_seq.load(std::memory_order_seq_cst);
        r = Sample(e, p0, p1, last_seen, false, sinkp);
    }
    last_seen = cursor;
    if (r.dirty) {
        g_stats.polls_dirty.fetch_add(1, std::memory_order_relaxed);
    }
    return runs ? sink.pages : u64{r.dirty};
}

// /proc/self/maps check: [base, end) fully covered by readable+writable mappings.
bool VerifyWritable(std::uintptr_t base, std::uintptr_t end) {
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) {
        NVNVK_LOG_WARN("write tracker: cannot read /proc/self/maps, skipping the mapping check");
        return true;
    }
    char* line = nullptr;
    size_t cap = 0;
    std::uintptr_t cursor = base;
    bool ok = true;
    while (cursor < end && getline(&line, &cap, f) > 0) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) {
            continue;
        }
        if (hi <= cursor) {
            continue;
        }
        if (lo > cursor) {
            ok = false; // hole
            break;
        }
        if (perms[0] != 'r' || perms[1] != 'w') {
            ok = false;
            break;
        }
        cursor = hi;
    }
    std::free(line);
    std::fclose(f);
    return ok && cursor >= end;
}

void* MapMeta(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

} // namespace

// ------------------------------------------------------------------------------------------------------------

WriteTracker& WriteTracker::Instance() {
    static WriteTracker instance;
    return instance;
}

WriteTracker::RangeId WriteTracker::Register(void* base_ptr, size_t size, const RangeOptions& options) {
    const auto base = reinterpret_cast<std::uintptr_t>(base_ptr);
    if (base_ptr == nullptr || size == 0 || (base & (kPageSize - 1)) || (size & (kPageSize - 1)) ||
        base + size < base) {
        NVNVK_LOG_ERROR("write tracker: Register(%p, 0x%zx): base and size must be non-zero multiples of 4096", base_ptr,
                        size);
        return 0;
    }
    u32 region_pages = options.region_pages ? options.region_pages : g_default_region.load();
    u32 hot = options.hot_threshold ? options.hot_threshold : g_default_hot.load();
    const u32 readahead = options.readahead_pages ? options.readahead_pages : g_default_readahead.load();
    if (readahead > kMaxRegionPages || (readahead & (readahead - 1)) != 0) {
        NVNVK_LOG_ERROR("write tracker: Register: readahead_pages %u must be a power of two <= %u", readahead,
                        kMaxRegionPages);
        return 0;
    }
    if (region_pages > kMaxRegionPages || (region_pages & (region_pages - 1)) != 0 || hot > 255) {
        NVNVK_LOG_ERROR("write tracker: Register: region_pages %u must be a power of two <= %u, hot_threshold %u <= 255",
                        region_pages, kMaxRegionPages, hot);
        return 0;
    }
    const std::uintptr_t end = base + size;
    if (options.verify_mapping && !VerifyWritable(base, end)) {
        NVNVK_LOG_ERROR("write tracker: Register(%p, 0x%zx): range is not fully mapped readable+writable "
                        "(arming a PROT_NONE hole would make it readable)",
                        base_ptr, size);
        return 0;
    }

    const auto t_register0 = std::chrono::steady_clock::now();
    g_register_calls.fetch_add(1, std::memory_order_relaxed);
    const u64 npages = size >> kPageShift;
    const size_t words_bytes = (npages * sizeof(Word) + kPageSize - 1) & ~(kPageSize - 1);
    const u32 shift = region_pages > 1 ? static_cast<u32>(__builtin_ctz(region_pages)) : 0;
    const size_t counters_bytes =
        shift ? ((((npages + region_pages - 1) >> shift) + kPageSize - 1) & ~(kPageSize - 1)) : 0;
    const size_t hashes_bytes = (npages * sizeof(Hash) + kPageSize - 1) & ~(kPageSize - 1);
    const size_t heat_bytes = (npages * sizeof(Heat) + kPageSize - 1) & ~(kPageSize - 1);
    const size_t meta_bytes = words_bytes + hashes_bytes + heat_bytes + counters_bytes;

    std::lock_guard lock(g_mutex);
    if (const RangeIndex::Item* o = g_index.FindOverlap(base, end)) {
        NVNVK_LOG_ERROR("write tracker: Register(%p, 0x%zx) overlaps the registered range [%p, %p)", base_ptr, size,
                        reinterpret_cast<void*>(o->base), reinterpret_cast<void*>(o->end));
        return 0;
    }
    if (g_active_ranges.load() >= g_max_live.load()) {
        NVNVK_LOG_ERROR("write tracker: too many registered ranges (%llu live, limit %u)",
                        static_cast<unsigned long long>(g_active_ranges.load()), g_max_live.load());
        g_register_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // slot: a freed one (FIFO, once enough are waiting, or when no fresh slot is left) or the next fresh one
    bool fresh = false;
    u32 slot = 0;
    const u32 used = g_slots_used.load();
    if (!g_free_slots.empty() && (g_free_slots.size() >= kFreeSlotReserve || used >= WriteTracker::kMaxRanges)) {
        slot = g_free_slots.front();
        g_free_slots.pop_front();
    } else if (used < WriteTracker::kMaxRanges) {
        slot = used;
        fresh = true;
        if (!g_chunks[slot >> kChunkShift].load()) {
            g_chunks[slot >> kChunkShift].store(new (std::nothrow) Entry[kChunkSize], std::memory_order_release);
            if (!g_chunks[slot >> kChunkShift].load()) {
                NVNVK_LOG_ERROR("write tracker: cannot allocate the range table (out of memory)");
                g_register_refused.fetch_add(1, std::memory_order_relaxed);
                return 0;
            }
        }
    } else {
        NVNVK_LOG_ERROR("write tracker: too many registered ranges (%llu live, limit %u)",
                        static_cast<unsigned long long>(g_active_ranges.load()), WriteTracker::kMaxRanges);
        g_register_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    auto give_back_slot = [&] {
        if (!fresh) {
            g_free_slots.push_front(slot);
        }
    };
    void* meta = MapMeta(meta_bytes);
    if (!meta) {
        NVNVK_LOG_ERROR("write tracker: cannot allocate metadata for 0x%zx bytes (%llu pages)", size,
                        static_cast<unsigned long long>(npages));
        give_back_slot();
        g_register_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (!g_handler_installed.load()) {
        if (!InstallHandlerLocked(false)) {
            NVNVK_LOG_ERROR("write tracker: cannot install the SIGSEGV handler, Register fails");
            munmap(meta, meta_bytes);
            give_back_slot();
            g_register_refused.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }

    Entry& e = *SlotEntry(slot);
    e.generation = (e.generation + 1) & 0xFFFF;
    if (e.generation == 0) {
        e.generation = 1;
    }
    e.base.store(base);
    e.end.store(end);
    e.degraded.store(false);
    e.disarmed.store(false);
    e.degraded_logged.store(false);
    e.watch_base = static_cast<unsigned char*>(options.watch.first_word);
    e.watch_stride = options.watch.stride;
    e.watch_bit = options.watch.first_word ? options.watch.bit : 0;
    e.npages = npages;
    auto* bytes = static_cast<unsigned char*>(meta);
    e.words = reinterpret_cast<Word*>(bytes);
    e.hashes = reinterpret_cast<Hash*>(bytes + words_bytes);
    e.heat = reinterpret_cast<Heat*>(bytes + words_bytes + hashes_bytes);
    e.counters = counters_bytes ? reinterpret_cast<Counter*>(bytes + words_bytes + hashes_bytes + heat_bytes) : nullptr;
    e.meta = meta;
    e.meta_bytes = meta_bytes;
    e.region_shift = shift;
    e.hot_threshold = hot;
    e.readahead = readahead;
    for (auto& s : e.streams) {
        s.store(0, std::memory_order_relaxed);
    }
    if (fresh) {
        g_slots_used.store(slot + 1, std::memory_order_release);
    }
    e.state.store(kActive, std::memory_order_seq_cst);
    if (!g_index.Insert(base, end, slot)) {
        NVNVK_LOG_ERROR("write tracker: cannot add the range to the lookup table (out of memory)");
        e.state.store(kFree, std::memory_order_seq_cst);
        e.words = nullptr;
        e.hashes = nullptr;
        e.heat = nullptr;
        e.counters = nullptr;
        e.meta = nullptr;
        munmap(meta, meta_bytes);
        give_back_slot();
        g_register_refused.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    const u64 active = g_active_ranges.fetch_add(1, std::memory_order_relaxed) + 1;
    g_active_pages.fetch_add(npages, std::memory_order_relaxed);
    for (u64 peak = g_peak_ranges.load(std::memory_order_relaxed);
         active > peak && !g_peak_ranges.compare_exchange_weak(peak, active);) {
    }
    const RangeId id = (static_cast<u32>(e.generation) << kSlotBits) | slot;
    g_register_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - t_register0).count()),
                            std::memory_order_relaxed);
    if (options.assume_clean) {
        // Pages start Armed with stamp 0: clean for every cursor (last_seen >= 0). One mprotect over the range.
        const std::uintptr_t b = e.base.load();
        g_stats.rearm_mprotects.fetch_add(1, std::memory_order_relaxed);
        if (Mprotect(b, size, PROT_READ) != 0) {
            NVNVK_LOG_ERROR("write tracker: Register: mprotect(PROT_READ) failed (errno %d), range degraded", errno);
            Degrade(e);
        } else {
            for (u64 i = 0; i < npages; ++i) {
                e.words[i].store(kArmed, std::memory_order_relaxed);
            }
            WatchSet(e, 0, npages);
        }
    } else if (options.arm_now) {
        RearmPages(e, 0, npages);
    }
    return id;
}

void WriteTracker::Unregister(RangeId id) {
    std::lock_guard lock(g_mutex);
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("Unregister", id);
        return;
    }
    // 1. Handlers that still see a fault in this range now just return (the page is about to be writable).
    e->state.store(kDying, std::memory_order_seq_cst);
    // 2. Make everything writable (detached pages - unmapped / non-RW mappings - are left alone).
    MakeWritable(*e, true);
    // 3. Out of the lookup table: Remove waits until no handler can still hold the previous snapshot (and so this entry's
    //    metadata), then nothing finds the range any more.
    g_index.Remove(e->base.load());
    munmap(e->meta, e->meta_bytes);
    g_active_ranges.fetch_sub(1, std::memory_order_relaxed);
    g_active_pages.fetch_sub(e->npages, std::memory_order_relaxed);
    e->meta = nullptr;
    e->words = nullptr;
    e->hashes = nullptr;
    e->heat = nullptr;
    e->counters = nullptr;
    e->state.store(kFree, std::memory_order_seq_cst);
    g_free_slots.push_back(id & kSlotMask);
}

bool WriteTracker::Poll(RangeId id, u64 offset, u64 len, u64& last_seen_sequence) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("Poll", id);
        return true;
    }
    return PollImpl(*e, offset, len, last_seen_sequence, nullptr) != 0;
}

size_t WriteTracker::PollRuns(RangeId id, u64 offset, u64 len, u64& last_seen_sequence, std::vector<ByteRun>& runs) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("PollRuns", id);
        runs.clear();
        runs.push_back({offset, len});
        return (len + kPageSize - 1) >> kPageShift;
    }
    return PollImpl(*e, offset, len, last_seen_sequence, &runs);
}

void WriteTracker::MarkDirty(RangeId id, u64 offset, u64 len) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("MarkDirty", id);
        return;
    }
    const u64 size = e->npages << kPageShift;
    if (offset > size || len > size - offset) {
        NVNVK_LOG_ERROR("write tracker: MarkDirty window outside the range");
        return;
    }
    if (len == 0 || e->disarmed.load(std::memory_order_acquire) || e->degraded.load(std::memory_order_acquire)) {
        return; // such ranges report dirty anyway
    }
    const u64 p0 = offset >> kPageShift;
    const u64 p1 = (offset + len + kPageSize - 1) >> kPageShift;
    g_stats.mark_dirty_pages.fetch_add(p1 - p0, std::memory_order_relaxed);
    for (u64 i = p0; i < p1; ++i) {
        u64 w = e->words[i].load(std::memory_order_acquire);
        u32 spins = 0;
        while (true) {
            const u64 st = State(w);
            if (st == kArmed) {
                if (e->words[i].compare_exchange_weak(w, WithState(w, kHint), std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                    break;
                }
                continue;
            }
            if (st == kHot) { // validated by content hash: invalidate it so the next refresh reports "changed"
                e->hashes[i].store(0, std::memory_order_release);
                w = e->words[i].load(std::memory_order_acquire);
                if (State(w) == kHot) {
                    break;
                }
                continue; // a refresh claimed the page meanwhile: wait for it, then invalidate again
            }
            if (st == kArming) { // a Poll is stamping it: wait, the hint must apply after its stamp
                Relax(spins);
                w = e->words[i].load(std::memory_order_acquire);
                continue;
            }
            break; // Open / Opening / Hint: already pending for the next re-arm
        }
    }
}

bool WriteTracker::Arm(RangeId id) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("Arm", id);
        return false;
    }
    e->disarmed.store(false, std::memory_order_release);
    return RearmPages(*e, 0, e->npages);
}

void WriteTracker::Disarm(RangeId id) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("Disarm", id);
        return;
    }
    e->disarmed.store(true, std::memory_order_seq_cst);
    MakeWritable(*e, true);
}

void WriteTracker::ArmAll() {
    const u32 used = g_slots_used.load(std::memory_order_acquire);
    for (u32 i = 0; i < used; ++i) {
        Entry& e = *SlotEntry(i);
        if (e.state.load(std::memory_order_acquire) == kActive) {
            e.disarmed.store(false, std::memory_order_release);
            RearmPages(e, 0, e.npages);
        }
    }
}

u64 WriteTracker::CurrentSequence() const {
    return g_seq.load(std::memory_order_seq_cst);
}

bool WriteTracker::ReinstallHandlerIfNeeded() {
    std::lock_guard lock(g_mutex);
    if (!g_handler_installed.load()) {
        return false;
    }
    return InstallHandlerLocked(true);
}

WriteTrackerStats WriteTracker::GetStats() const {
    WriteTrackerStats s{};
    s.faults = g_stats.faults.load();
    s.spurious_faults = g_stats.spurious.load();
    s.coarse_opens = g_stats.coarse_opens.load();
    s.pages_opened = g_stats.pages_opened.load();
    s.handler_mprotects = g_stats.handler_mprotects.load();
    s.chained_faults = g_stats.chained.load();
    s.rearm_mprotects = g_stats.rearm_mprotects.load();
    s.pages_rearmed = g_stats.pages_rearmed.load();
    s.polls = g_stats.polls.load();
    s.polls_dirty = g_stats.polls_dirty.load();
    s.mark_dirty_pages = g_stats.mark_dirty_pages.load();
    s.degraded_ranges = g_stats.degraded.load();
    s.remaps = g_stats.remaps.load();
    s.pages_detached = g_stats.pages_detached.load();
    s.pages_reattached = g_stats.pages_reattached.load();
    s.hot_demotions = g_stats.hot_demotions.load();
    s.hot_promotions = g_stats.hot_promotions.load();
    s.hot_hash_pages = g_stats.hot_hash_pages.load();
    s.hot_hash_changed = g_stats.hot_hash_changed.load();
    s.hot_pages = g_stats.hot_pages.load();
    s.epoch = g_epoch.load();
    s.host_opens = g_stats.host_opens.load();
    s.watch_sets = g_stats.watch_sets.load();
    s.registered_ranges = g_active_ranges.load();
    s.registered_pages = g_active_pages.load();
    s.peak_ranges = g_peak_ranges.load();
    s.register_calls = g_register_calls.load();
    s.register_ns = g_register_ns.load();
    s.register_refused = g_register_refused.load();
    return s;
}

void WriteTracker::ResetStats() {
    g_stats.faults = 0;
    g_stats.spurious = 0;
    g_stats.coarse_opens = 0;
    g_stats.pages_opened = 0;
    g_stats.handler_mprotects = 0;
    g_stats.chained = 0;
    g_stats.rearm_mprotects = 0;
    g_stats.pages_rearmed = 0;
    g_stats.polls = 0;
    g_stats.polls_dirty = 0;
    g_stats.mark_dirty_pages = 0;
    g_stats.degraded = 0;
    g_stats.remaps = 0;
    g_stats.pages_detached = 0;
    g_stats.pages_reattached = 0;
    g_stats.hot_demotions = 0;
    g_stats.hot_promotions = 0;
    g_stats.hot_hash_pages = 0;
    g_stats.hot_hash_changed = 0; // hot_pages is a gauge: kept
    g_stats.host_opens = 0;
    g_stats.watch_sets = 0;
}

void WriteTracker::SetDefaultCoarse(u32 region_pages, u32 hot_threshold, u32 readahead_pages) {
    g_default_region.store(region_pages ? region_pages : 1);
    g_default_hot.store(hot_threshold ? hot_threshold : 1);
    g_default_readahead.store(readahead_pages ? readahead_pages : 1);
}

WriteTracker::MprotectFn WriteTracker::SetMprotectForTesting(MprotectFn fn) {
    return g_mprotect.exchange(fn);
}

void WriteTracker::SetMaxRangesForTesting(u32 limit) {
    g_max_live.store(limit ? limit : kMaxRanges);
}

void WriteTracker::SetHotPolicy(u32 faults_per_epoch, u32 streak_epochs, u32 cool_epochs) {
    g_hot_faults.store(faults_per_epoch);
    g_hot_streak.store(streak_epochs);
    g_hot_cool.store(cool_epochs);
}

void WriteTracker::AdvanceEpoch() {
    g_epoch.fetch_add(1, std::memory_order_relaxed);
}

void WriteTracker::NotifyRemap(RangeId id, u64 offset, u64 len, RemapKind kind) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("NotifyRemap", id);
        return;
    }
    const u64 size = e->npages << kPageShift;
    if (len == 0 || offset > size || len > size - offset) {
        NVNVK_LOG_ERROR("write tracker: NotifyRemap window outside the range");
        return;
    }
    g_stats.remaps.fetch_add(1, std::memory_order_relaxed);
    const u64 p0 = offset >> kPageShift;
    const u64 p1 = (offset + len + kPageSize - 1) >> kPageShift;
    // Take ownership of every page (a Poll/handler that owns one finishes first; a page that is protected PROT_READ by
    // a re-arm that ran after the remap is made writable below, one that ran before is overwritten by it), so the
    // protection we apply is ordered after every earlier tracker mprotect on these pages.
    for (u64 i = p0; i < p1; ++i) {
        u32 spins = 0;
        u64 w = e->words[i].load(std::memory_order_acquire);
        while (true) {
            const u64 st = State(w);
            if (st == kArming || st == kOpening || st == kRemapping) {
                Relax(spins);
                w = e->words[i].load(std::memory_order_acquire);
                continue;
            }
            if (e->words[i].compare_exchange_weak(w, WithState(w, kRemapping), std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
                if (st == kHot) {
                    g_stats.hot_pages.fetch_sub(1, std::memory_order_relaxed);
                }
                break;
            }
        }
    }
    WatchClear(*e, p0, p1);
    if (kind == RemapKind::MappedReadWrite) {
        if (Mprotect(e->base.load() + p0 * kPageSize, (p1 - p0) * kPageSize, PROT_READ | PROT_WRITE) != 0) {
            NVNVK_LOG_ERROR("write tracker: NotifyRemap: mprotect(RW) failed (errno %d): range disabled", errno);
            Degrade(*e);
        }
        for (u64 i = p0; i < p1; ++i) {
            e->words[i].store(WithState(e->words[i].load(std::memory_order_relaxed), kOpen), std::memory_order_release);
        }
        g_stats.pages_reattached.fetch_add(p1 - p0, std::memory_order_relaxed);
    } else {
        for (u64 i = p0; i < p1; ++i) {
            e->words[i].store(WithState(e->words[i].load(std::memory_order_relaxed), kDetached), std::memory_order_release);
        }
        g_stats.pages_detached.fetch_add(p1 - p0, std::memory_order_relaxed);
    }
}

// The write already landed (the hook runs after Core::Memory stored): take the page, drop its watch bit (the store that
// reported it is the page's "fault": later stores go the fast path again until the next Poll arms the page) and leave it
// dirty-pending (Hint: the registered mapping stays PROT_READ, so a store through the arena still faults and is handled).
void WriteTracker::NoteHostWrite(RangeId id, u64 offset, u64 len) {
    Entry* e = Resolve(id);
    if (!e) {
        LogInvalid("NoteHostWrite", id);
        return;
    }
    const u64 size = e->npages << kPageShift;
    if (len == 0 || offset >= size) {
        return;
    }
    len = std::min(len, size - offset);
    if (e->disarmed.load(std::memory_order_acquire) || e->degraded.load(std::memory_order_acquire)) {
        return; // such ranges report dirty anyway
    }
    const u64 p0 = offset >> kPageShift;
    const u64 p1 = (offset + len + kPageSize - 1) >> kPageShift;
    for (u64 i = p0; i < p1; ++i) {
        u32 spins = 0;
        u64 w = e->words[i].load(std::memory_order_acquire);
        while (true) {
            const u64 st = State(w);
            if (st == kArmed || st == kHint) {
                if (!e->words[i].compare_exchange_weak(w, WithState(w, kOpening), std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
                    continue;
                }
                g_stats.host_opens.fetch_add(1, std::memory_order_relaxed);
                if (NoteFaultHeat(*e, i)) {
                    // Faults too often: stays writable and unwatched, validated by content hash from now on. The registered
                    // mapping must be writable too (a JIT store through the arena would fault into a Hot page).
                    const bool failed = Mprotect(e->base.load() + i * kPageSize, kPageSize, PROT_READ | PROT_WRITE) != 0;
                    if (failed) {
                        NVNVK_LOG_ERROR("write tracker: mprotect(RW) failed (errno %d): range disabled", errno);
                        Degrade(*e);
                    }
                    WatchClear(*e, i, i + 1);
                    if (failed) {
                        e->words[i].store(WithState(w, kOpen), std::memory_order_release);
                    } else {
                        e->hashes[i].store(0, std::memory_order_relaxed);
                        e->heat[i].store(g_epoch.load(std::memory_order_relaxed) & 0xFFFF, std::memory_order_relaxed);
                        g_stats.hot_demotions.fetch_add(1, std::memory_order_relaxed);
                        g_stats.hot_pages.fetch_add(1, std::memory_order_relaxed);
                        e->words[i].store(WithState(w, kHot), std::memory_order_release);
                    }
                } else {
                    WatchClear(*e, i, i + 1);
                    e->words[i].store(WithState(w, kHint), std::memory_order_release);
                }
                break;
            }
            if (st == kArming && ++spins < kMaxHandlerSpins) { // a Poll is stamping it: the write must be recorded after
                Relax(spins);
                w = e->words[i].load(std::memory_order_acquire);
                continue;
            }
            break; // Open / Hot / Opening / Remapping / Detached: pending, or not tracked
        }
    }
}

} // namespace NvnVk::Tex
