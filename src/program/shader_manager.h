// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Lazy, deduplicated, multi-threaded realisation of shader stages (SASS -> SPIR-V -> VkShaderEXT, or VkShaderModule for the pipeline backend) with a persistent
// binary cache. See docs/shader-translation.md "Lazy translation, wait policy, disk cache" and docs/shader-translation.md
// "Shader stalls".
//
//   StageEntry  one unique shader blob (dedupe key: blob hash). Holds the immutable ShaderBlob and its variants.
//   StageVariant one specialisation (answers to the translator's runtime queries). Variant 0 = all defaults, created and
//               queued the moment the blob is first seen; further variants only appear when a draw binds
//               textures/attributes whose answers differ from the defaults, and are queued Urgent.
//   ShaderManager worker pool + queues + disk cache. A job realises one variant completely: disk cache hit -> create
//               the stage from the stored record (driver binary / SPIR-V); miss -> translate, create from SPIR-V, store the record.
//               Queues by priority: urgent (a draw waits) > prefetch (blob/variant used by a draw in an earlier session, from
//               the persistent UsedList) > normal (everything else, bulk warm-up on low-priority background workers).

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "program/program_device.h"
#include "program/program_spec.h"
#include "program/shader_cache.h"
#include "program/translator.h"
#include "program/used_list.h"

namespace NvnVk::Shaders {

class ShaderManager;
class StageEntry;

enum class VariantState : u32 { Queued, Working, Ready, Failed };

struct StageVariant {
    std::vector<u8> answers; ///< over StageEntry::Queries(); empty = defaults
    std::atomic<VariantState> state{VariantState::Queued};
    // written by the worker before state becomes Ready/Failed (release), read after (acquire):
    StageCode code;
    StageInterface iface;
    std::string error;
    bool from_cache{};
    std::atomic<bool> used_noted{false}; ///< recorded in the UsedList already
    double translate_ms{};
    double create_ms{};
    [[nodiscard]] bool Ready() const { return state.load(std::memory_order_acquire) == VariantState::Ready; }
    [[nodiscard]] bool Failed() const { return state.load(std::memory_order_acquire) == VariantState::Failed; }
    [[nodiscard]] bool Done() const { return state.load(std::memory_order_acquire) >= VariantState::Ready; }
};

class StageEntry : public std::enable_shared_from_this<StageEntry> {
public:
    StageEntry(std::shared_ptr<ShaderManager> manager, std::shared_ptr<const ShaderBlob> blob);
    ~StageEntry();

    const std::shared_ptr<ShaderManager> manager;
    const std::shared_ptr<const ShaderBlob> blob;

    /// Variant 0 (defaults). Never null.
    [[nodiscard]] StageVariant* DefaultVariant() const { return variants_.front().get(); }
    /// The specialisation queries of this stage; valid once variant 0 is Ready (empty before and on failure).
    [[nodiscard]] std::vector<QueryId> Queries() const;
    /// Device address / size of the static constant buffer c[1] (0 if the shader has none or the arena failed).
    [[nodiscard]] u64 ConstantsAddress() const { return c1_address_.load(); }
    [[nodiscard]] u32 ConstantsSize() const { return blob->info.const_size; }

    /// Variant for the draw state: variant 0 when all answers are defaults, else the matching/created variant (queued
    /// Urgent when new). The query list is only known once variant 0 is Done: with `block_for_default` the call waits for
    /// it, otherwise it returns variant 0 itself (not Done, already prioritised) and the caller treats the stage as pending.
    /// Never null.
    [[nodiscard]] StageVariant* VariantFor(StageSlot stage, const SpecInputs& inputs, bool block_for_default);

    /// Raises the priority of a queued variant.
    void Prioritize(StageVariant* variant);
    /// The guest recorded a bind of a program holding this stage (long before the replay reaches the draw): once per stage entry,
    /// queue the default variant at Prefetch priority when it is not realised yet, so the first draw finds it ready.
    void HintBind();

private:
    friend class ShaderManager;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<StageVariant>> variants_; // variants_[0] is the default; elements never move
    std::vector<QueryId> queries_;
    std::atomic<u64> c1_address_{0};
    std::atomic<bool> hinted_{false};
};

/// What the bulk (normal priority) warm-up of never-used blobs does.
enum class EagerPolicy : u32 {
    All,    ///< every blob is realised in the background and stays resident: later scenes never wait for a compile (~190 KiB of driver memory
            ///< per shader object: 1.6 GB for the game's 8.7k blobs)
    Used,   ///< only blobs of the UsedList are realised ahead of the first draw; everything else compiles at its first draw
    None,   ///< nothing ahead of the first draw except urgent jobs
    Stored, ///< default: the UsedList blobs are realised ahead of the first draw, every other blob is only translated into the disk cache in
            ///< the background (no shader object kept): a first draw of such a blob creates it from the stored binary (~3 ms), never translates
};

struct ShaderManagerConfig {
    std::string cache_dir;  ///< "" = disk cache disabled
    u32 worker_threads{4};  ///< foreground workers: urgent + prefetch jobs (and normal jobs when background_threads is 0)
    u32 background_threads{2}; ///< nice-19 workers that only take normal-priority jobs (0 = foreground workers do them too)
    EagerPolicy eager{EagerPolicy::Stored};
    bool use_used_list{true};   ///< persist/prefetch the used-variants list (needs the disk cache)
    double log_wait_ms{10.0};   ///< a draw that waited longer than this logs the cause (0 = log none)
    bool log_every_stage{};     ///< debug: one line per realised variant
};

struct ShaderManagerStats {
    u64 blobs{};             ///< unique blobs seen
    u64 requests{};          ///< GetStage calls (programs x stages)
    u64 variants{};
    u64 translated{};
    u64 cache_hits{};
    u64 cache_stores{};      ///< records written to disk (by the cache's writer thread)
    ShaderCacheStats cache;  ///< the disk cache in detail (queued/dropped stores, load times, writer state)
    u64 used_list_dropped{}; ///< used-variant lines the writer queue refused
    u64 failed{};
    u64 urgent_jobs{};
    u64 prefetch_jobs{};     ///< variants queued from the UsedList
    u64 used_blobs_loaded{}; ///< UsedList content at startup
    u64 used_variants_loaded{};
    u64 used_variants_new{}; ///< variants recorded for the first time in this session
    u64 bind_hints{};        ///< default variants queued at Prefetch priority by a recorded program bind (NVNVK_SHADER_BIND_HINT)
    u64 draw_waits{};        ///< WaitFor calls that actually had to block
    u64 draw_waits_gt10ms{};
    u64 draw_waits_queued{};   ///< ... of which the job had not started yet (queue latency)
    u64 draw_waits_working{};  ///< ... of which a worker was already compiling it
    double draw_wait_ms{};
    double max_draw_wait_ms{};
    double translate_ms{};   ///< total over workers
    double create_ms{};      ///< total vkCreateShadersEXT / vkCreateShaderModule time
    u64 queued{};            ///< jobs still waiting
};

class ShaderManager : public std::enable_shared_from_this<ShaderManager> {
public:
    ShaderManager(ProgramDevice& device, ShaderManagerConfig config);
    ~ShaderManager();

    ProgramDevice& device;

    /// Dedupes by blob hash. Variant 0 of a new blob is queued with Normal priority.
    [[nodiscard]] std::shared_ptr<StageEntry> GetStage(std::shared_ptr<const ShaderBlob> blob);

    /// Blocks until `variant` is Done (after bumping its priority). Counts as a draw stall in the statistics.
    void WaitFor(StageEntry& entry, StageVariant& variant);
    /// Blocks until every queued job finished (tests, shutdown, "warm up" tools).
    void WaitIdle();
    /// Stops the workers (running jobs finish), destroys the shader objects of every live entry and marks the manager dead:
    /// entries that outlive it only drop their handles. Called from the Context shutdown hook.
    void Shutdown();
    [[nodiscard]] bool Dead() const { return dead_.load(); }

    [[nodiscard]] ShaderManagerStats Stats() const;
    [[nodiscard]] ShaderDiskCache& Cache() { return cache_; }
    [[nodiscard]] const ShaderManagerConfig& Config() const { return config_; }

private:
    friend class StageEntry;
    enum class JobPriority : u32 { Urgent, Prefetch, Normal };
    struct Job {
        std::shared_ptr<StageEntry> entry;
        StageVariant* variant;
        bool warm_only{}; ///< EagerPolicy::Stored: make sure the disk record exists, keep nothing resident
    };
    void Enqueue(const std::shared_ptr<StageEntry>& entry, StageVariant* variant, JobPriority priority, bool warm_only = false);
    void HintDefault(const std::shared_ptr<StageEntry>& entry, StageVariant* variant);
    void WorkerMain(bool background);
    void Realize(const std::shared_ptr<StageEntry>& entry, StageVariant& variant);
    /// Bulk warm-up job of EagerPolicy::Stored: the default variant gets its disk-cache record (translate, create, store) when it has
    /// none; nothing is kept resident until a draw (or the UsedList prefetch) realises it.
    void Warm(const std::shared_ptr<StageEntry>& entry);
    bool FromCache(StageEntry& entry, StageVariant& variant);
    void Finish(StageEntry& entry, StageVariant& variant, bool ok);
    /// A draw used `variant`: remember it for the next session (UsedList).
    void NoteUsed(StageEntry& entry, StageVariant& variant);
    /// After the default variant of a UsedList blob is Ready: queue (prefetch) the other variants earlier sessions used.
    void QueueUsedVariants(const std::shared_ptr<StageEntry>& entry);

    ShaderManagerConfig config_;
    ShaderDiskCache cache_;

    mutable std::mutex mutex_; // queues, map
    std::condition_variable work_cv_;
    std::condition_variable idle_cv_;
    std::deque<Job> urgent_, prefetch_, normal_;
    UsedList used_;
    std::unordered_map<Hash128, std::weak_ptr<StageEntry>, Hash128Hasher> entries_;
    /// Blobs whose default translation failed in a warm-only job: not warmed again this run when a program holding them is
    /// re-created (entries are weak: the game's program churn re-queued one failing translation 33 times in one session).
    /// A draw that needs such a blob still translates it and reports the failure.
    std::unordered_set<Hash128, Hash128Hasher> warm_failed_;
    u32 active_{};
    bool stop_{};
    std::vector<std::thread> workers_;

    mutable std::mutex stats_mutex_;
    ShaderManagerStats stats_;
    std::atomic<bool> dead_{false};
};

} // namespace NvnVk::Shaders
