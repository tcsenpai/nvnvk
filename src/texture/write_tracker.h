// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// CPU-write tracking of host memory ranges at 4 KiB page granularity (mprotect + SIGSEGV).
//
// Why: the game writes block-linear texel data into NVN memory-pool memory with plain stores and announces
// nothing. Re-deswizzling ~490 textures every frame is far too expensive, so the texture code needs to know which
// pages of a pool were written since a texture was last uploaded.
//
// Mechanism: tracked pages are kept PROT_READ ("armed"). The first store faults; the SIGSEGV handler records that
// the page is dirty, re-enables PROT_READ|PROT_WRITE and returns, the CPU retries the store. Poll() re-arms dirty
// pages on use (coalescing neighbouring pages into single mprotect calls). Each consumer (texture) keeps its own
// cursor (`last_seen_sequence`), so textures that share a 4 KiB page (texture alignment is 0x200!) are independent.
//
// ---- Consumer protocol (Poll does the first two steps for you) -------------------------------------------------
//   1. re-arm the range's pages that were written (so that any later store faults again),
//   2. sample the page sequences (this is what `last_seen_sequence` is compared with),
//   3. the caller copies/deswizzles the data.
// Guarantee: if a store to the range is executed after step 1 of Poll N, then Poll N+1 (same cursor) returns true,
// even if the store raced with the copy of step 3 of Poll N (the copy may then contain a torn mix of old and new data;
// Poll N+1 reports it so the copy is redone). A store that completed before Poll N is part of the copy of Poll N
// and is reported by Poll N (or an earlier Poll with the same cursor).
//
// ---- Limitations (read these) ---------------------------------------------------------------------------------
//  * Only stores that execute through the REGISTERED virtual addresses fault. Stores through any other mapping of
//    the same physical memory are invisible (an emulator may map guest memory twice: the physical backing mapping used by
//    Core::Memory::WriteBlock & friends (HLE, file loading, memcpy by services) and the fastmem arena used by the
//    recompiled game code; register the arena pointer only. The host forwards the writes of the first kind (its memory observer)
//    through NvnVk::OnHostWrite / GuestWriteRegistry (guest_write_registry.h) as MarkDirty(), and map/unmap/protect of the arena
//    as NotifyRemap(); call MarkDirty() yourself for any other known writer).
//  * The kernel does not raise SIGSEGV for write()/read()/recv() into tracked memory, it fails with EFAULT. Never use
//    an armed range as a syscall buffer (Disarm first).
//  * GPU DMA writes (Vulkan) are not CPU writes and are not tracked, as intended. IMPORT BEFORE YOU REGISTER/ARM:
//    importing PROT_READ memory with VK_EXT_external_memory_host fails on NVIDIA (the driver pins the pages for writing)
//    and, measured on the RTX 4060, the failed import poisons all later host-pointer imports of the process
//    (VK_ERROR_OUT_OF_DEVICE_MEMORY). Disarm() the range around a late import. Imported memfd-shared mappings (an emulator's
//    arena) work, and GPU writes into armed imported memory work (tests/test_write_tracker.cpp, GPU test).
//  * Fault cost is ~1.5 us per faulting page single-threaded and ~3 us when several threads fault (mmap_lock): the first
//    write to every 4 KiB of a freshly armed range pays it. Sequential-write readahead (RangeOptions::readahead_pages,
//    on by default) and coarse regions trade precision for fewer faults; see docs/texture-backing.md.
//
// ---- Thread safety --------------------------------------------------------------------------------------------
//  Register/Unregister are serialized internally. Poll/PollRuns/MarkDirty/Arm/Disarm on different ranges or from
//  different threads for the same range are safe (Poll and MarkDirty: always; Arm/Disarm: not concurrently with
//  Poll of the same range). Unregister must not run concurrently with ANY other call using the same RangeId, and
//  must happen BEFORE the memory is unmapped/remapped.
//
// ---- Signal handler ---------------------------------------------------------------------------------------------
//  Installed lazily by the first Register(). It is async-signal-safe (lock-free binary search in a read-copy-update snapshot of
//  the registered ranges, atomic per-page state, no allocation). Faults that are not write-protection faults on a currently armed page of a
//  registered range are forwarded to the previously installed SIGSEGV disposition (sa_sigaction, sa_handler, or the
//  default action: SIG_DFL is restored and the fault re-executes and kills the process). If another component
//  installs a SIGSEGV handler AFTER ours without chaining to it (so tracked faults would never reach us), call
//  ReinstallHandlerIfNeeded(): it puts our handler back on top and chains to the replacement. Do not call it when the
//  later handler chains to us already (dynarmic does, but it prints "Unhandled SIGSEGV" for every fault it forwards,
//  so in an emulator the order should be: dynarmic/NCE first, then the first Register).

#pragma once

#include <cstddef>
#include <vector>

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

struct RangeOptions {
    /// Granularity of the coarse unprotect: power of two <= 4096 pages. 0 = use the default (SetDefaultCoarse).
    /// 1 = exact page tracking (every dirty page costs one fault).
    u32 region_pages = 0;
    /// Number of faults inside one aligned region (since its pages were last re-armed) after which the handler
    /// unprotects the whole rest of the region and all its pages count as dirty. 0 = default. Ignored if region_pages
    /// is 1. 1 means "every fault unprotects the whole region".
    u32 hot_threshold = 0;
    /// Sequential-write readahead: a fault on the page right after the window opened by the previous fault of a stream
    /// opens twice as many pages (1, 2, 4, ... up to this many, power of two <= 4096); any other fault opens exactly one
    /// page. 0 = default, 1 = off. Pages opened ahead of the writer count as dirty.
    u32 readahead_pages = 0;
    /// Protect all pages immediately (one mprotect). Otherwise the pages stay writable and count as dirty until the
    /// first Poll/Arm of the range re-arms them (re-arm on use).
    bool arm_now = false;
    /// The memory has never held data of interest when registered: all pages start clean (implies arm_now, stamp 0), so a
    /// Poll with last_seen_sequence 0 reports dirty only for pages that were written (fault) or hinted (MarkDirty) since
    /// Register. Default false: pages start dirty because memory written BEFORE Register is invisible to the tracker
    /// (if only part of it holds data, register clean and MarkDirty that part).
    bool assume_clean = false;
    /// Check /proc/self/maps that [base, base+size) is fully mapped readable and writable. Arming a PROT_NONE hole
    /// would silently make it readable, so this is on by default.
    bool verify_mapping = true;
    /// Software write barrier for stores that do not go through the registered mapping: the emulator's page table has a
    /// 64-bit watch word per guest page; the recompiled game's stores to a page whose word is nonzero are routed to the host
    /// (Core::Memory::Write*), which reports them to NoteHostWrite(). While a page is Armed its `bit` is set in its word
    /// (and the registered mapping is PROT_READ, which covers JIT stores through the arena). first_word = word of the
    /// range's first page, stride = bytes between consecutive pages' words. Unset = mprotect only.
    struct Watch {
        void* first_word = nullptr;
        u64 stride = 0;
        u64 bit = 0;
    } watch;
};

/// A dirty byte run, relative to the range base (Poll offsets), clipped to the polled window, adjacent pages merged.
struct ByteRun {
    u64 offset;
    u64 len;
};

struct WriteTrackerStats {
    u64 faults;            ///< faults handled (page went armed -> writable)
    u64 spurious_faults;   ///< faults on pages that were already writable / in transition (retry only)
    u64 coarse_opens;      ///< faults that unprotected a whole region
    u64 pages_opened;      ///< pages unprotected by the handler (incl. coarse extras)
    u64 handler_mprotects; ///< mprotect calls issued by the handler
    u64 chained_faults;    ///< faults forwarded to the previous handler
    u64 rearm_mprotects;   ///< mprotect calls issued by Poll/Arm (after coalescing)
    u64 pages_rearmed;     ///< pages restamped + re-armed
    u64 polls;
    u64 polls_dirty;
    u64 mark_dirty_pages;
    u64 degraded_ranges; ///< ranges that lost tracking after a failed mprotect (Poll then always reports dirty)
    u64 registered_ranges;
    u64 registered_pages;
    u64 remaps;            ///< NotifyRemap calls
    u64 pages_detached;    ///< pages detached by NotifyRemap (Unmapped / MappedOther)
    u64 pages_reattached;  ///< pages made writable again by NotifyRemap (MappedReadWrite)
    u64 hot_demotions;     ///< pages taken out of the mprotect scheme because they faulted too often
    u64 hot_promotions;    ///< demoted pages armed again after staying unchanged
    u64 hot_hash_pages;    ///< page hashes computed by Polls for demoted pages
    u64 hot_hash_changed;  ///< ... of which differed from the previous hash (reported dirty)
    u64 hot_pages;         ///< pages currently demoted
    u64 epoch;             ///< current epoch (frames)
    u64 host_opens;        ///< pages opened by NoteHostWrite (the watch-word equivalent of a fault)
    u64 watch_sets;        ///< pages whose watch bit was set when (re)armed
    u64 peak_ranges;       ///< most ranges registered at the same time
    u64 register_calls;    ///< Register calls that got past argument validation
    u64 register_ns;       ///< time spent inside the successful part of Register (table, metadata)
    u64 register_refused;  ///< Register calls refused by the table (limit reached, out of memory): their pool is NOT tracked
};

class WriteTracker {
public:
    using RangeId = u32;
    static constexpr u64 kPageSize = 4096;
    /// Live ranges at the same time (RangeId = generation << 16 | slot). The table grows on demand; beyond this Register fails
    /// loudly (the caller must fall back to content hashing, see NvnTextureBacking).
    static constexpr u32 kMaxRanges = 65536;
    /// Default sequential-write readahead (pages) for ranges that do not set one; chosen by the measurements in the notes.
    static constexpr u32 kDefaultReadaheadPages = 64;

    static WriteTracker& Instance();

    /// Starts tracking [base, base+size). base and size must be multiples of 4096, size > 0, the memory must be mapped
    /// readable+writable (checked unless disabled) and not overlap another registered range. Returns 0 on failure
    /// (logged). The range starts "dirty": the first Poll with last_seen_sequence 0 returns true.
    [[nodiscard]] RangeId Register(void* base, size_t size, const RangeOptions& options = {});

    /// Stops tracking, makes every page writable again and releases the metadata once no handler can still use it.
    /// Call before munmap/remap of the memory.
    void Unregister(RangeId id);

    /// Consumer step: re-arms the pages of [offset, offset+len) written since they were last armed, then reports
    /// whether any page of the window has been written since `last_seen_sequence` was sampled by this consumer, and
    /// advances `last_seen_sequence` (initialize it with 0: everything is dirty). See the protocol above. An invalid
    /// id / out-of-range window is logged and reported as dirty, cursor untouched. A degraded or disarmed range
    /// always reports dirty.
    [[nodiscard]] bool Poll(RangeId id, u64 offset, u64 len, u64& last_seen_sequence);

    /// Poll that also returns the dirty pages of the window as byte runs (`dirty_runs` is cleared first; offsets are
    /// relative to the registered range, runs are clipped to [offset, offset+len) and merged across adjacent pages).
    /// Returns the number of dirty pages (0 = clean). Same re-arm-first protocol. Cost scales with the pages of the
    /// window only.
    size_t PollRuns(RangeId id, u64 offset, u64 len, u64& last_seen_sequence, std::vector<ByteRun>& dirty_runs);

    /// Software hint: the CPU wrote [offset, offset+len) through a mapping the tracker cannot see (or the kernel
    /// did). The pages report dirty to every consumer at their next Poll. Cheap: no mprotect.
    void MarkDirty(RangeId id, u64 offset, u64 len);

    /// Re-arms the whole range now (restamps dirty pages: every consumer sees them dirty at its next Poll) / stops
    /// tracking it without unregistering (pages writable, Poll always true). Not concurrent with Poll on the range.
    bool Arm(RangeId id);
    void Disarm(RangeId id);
    /// Arm() every registered range (startup).
    void ArmAll();

    /// The global write sequence counter (restamps and Poll samples draw from it; monotonic).
    [[nodiscard]] u64 CurrentSequence() const;

    /// Puts our SIGSEGV handler back on top if a later sigaction() replaced it; the replacement becomes the handler we
    /// chain to. Returns true if it reinstalled. No-op before the first Register.
    bool ReinstallHandlerIfNeeded();

    [[nodiscard]] WriteTrackerStats GetStats() const;
    void ResetStats();

    /// Process-wide defaults for RangeOptions fields left at 0. Initial: region_pages=1 (no static region),
    /// hot_threshold=1, readahead_pages=kDefaultReadaheadPages. Pass readahead_pages=1 for exact page tracking.
    static void SetDefaultCoarse(u32 region_pages, u32 hot_threshold, u32 readahead_pages = kDefaultReadaheadPages);

    /// Test hook: replaces the mprotect used by the tracker (handler and Poll). nullptr restores the real one.
    using MprotectFn = int (*)(void* addr, size_t len, int prot);
    static MprotectFn SetMprotectForTesting(MprotectFn fn);
    /// Test hook: lowers the number of live ranges Register accepts (0 restores kMaxRanges).
    static void SetMaxRangesForTesting(u32 limit);

    /// Adaptive demotion of hot pages. A page that faults `faults_per_epoch` times within one epoch (= frame, see
    /// AdvanceEpoch) or in `streak_epochs` consecutive epochs is taken out of the mprotect scheme: it stays writable (no
    /// more faults, no re-arm) and every Poll validates it by a 64-bit content hash instead (changed hash = dirty to every
    /// consumer). A demoted page whose content stayed unchanged for `cool_epochs` epochs is armed again. 0 disables a
    /// criterion; both criteria 0 disables demotion (initial state: faults_per_epoch 0, streak_epochs 0, cool_epochs 8).
    /// Applies to ranges registered afterwards and to existing ones alike (read at fault time).
    static void SetHotPolicy(u32 faults_per_epoch, u32 streak_epochs, u32 cool_epochs);
    /// Frame boundary for the hot-page policy (call once per presented frame).
    void AdvanceEpoch();

    /// The mapping of [offset, offset+len) of a registered range was changed behind the tracker's back (the guest
    /// unmapped/remapped/re-protected it: mmap(MAP_FIXED)/mprotect over the range drop the tracker's protection).
    /// Call after the change. Unmapped / MappedOther pages are detached: never touched by mprotect again (neither
    /// armed, nor made writable by Unregister), always report dirty, faults on them are forwarded to the previous
    /// handler like any foreign fault. MappedReadWrite pages are made writable, report dirty and are armed again by the
    /// next Poll. Any thread, not concurrent with Unregister of the same id.
    enum class RemapKind { Unmapped, MappedReadWrite, MappedOther };
    void NotifyRemap(RangeId id, u64 offset, u64 len, RemapKind kind);

    /// The emulator wrote [offset, offset+len) of a registered range through a path the arena protection cannot see AND
    /// the data is already in place (Core::Memory::Write*/WriteBlock, which the recompiled game's stores reach through the
    /// watch word). Armed/Hint pages become dirty to every consumer, lose their watch bit (later stores are fast again until
    /// the next Poll arms the page), and count towards the hot-page policy. Cheap: no syscall. Any thread.
    void NoteHostWrite(RangeId id, u64 offset, u64 len);

private:
    WriteTracker() = default;
};

} // namespace NvnVk::Tex
