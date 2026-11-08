// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/shader_manager.h"

#include "nvnvk/diag/hitch_log.h"
#include "nvn_vk_firstuse.h"
#include "nvn_vk_replay_opt.h"
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

namespace NvnVk::Shaders {

namespace {
bool WarmsInBackground(EagerPolicy p) { return p == EagerPolicy::All || p == EagerPolicy::Stored; }
} // namespace

namespace {
using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
} // namespace

// ---------------------------------------------------------------------------------------------------------
// StageEntry
// ---------------------------------------------------------------------------------------------------------
StageEntry::StageEntry(std::shared_ptr<ShaderManager> mgr, std::shared_ptr<const ShaderBlob> b)
    : manager{std::move(mgr)}, blob{std::move(b)} {
    variants_.push_back(std::make_unique<StageVariant>());
}

StageEntry::~StageEntry() {
    if (manager->Dead()) {
        return; // the device is gone (or going): its shader objects are destroyed with it
    }
    std::vector<StageCode> codes;
    for (auto& v : variants_) {
        if (v->code.Valid()) {
            codes.push_back(v->code);
        }
    }
    // The GPU may still execute work that bound these stages: destroyed once it finished (with their pipelines)
    manager->device.RetireStages(std::move(codes));
}

std::vector<QueryId> StageEntry::Queries() const {
    std::scoped_lock lock{mutex_};
    return queries_;
}

void StageEntry::Prioritize(StageVariant* variant) {
    if (variant->state.load() == VariantState::Queued) {
        manager->Enqueue(shared_from_this(), variant, ShaderManager::JobPriority::Urgent);
    }
}

void StageEntry::HintBind() {
    static const bool enabled = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_SHADER_BIND_HINT");
        return !(v && v[0] == '0');
    }();
    if (!enabled || hinted_.load(std::memory_order_relaxed) || hinted_.exchange(true)) {
        return;
    }
    StageVariant* v0 = variants_.front().get();
    if (v0->state.load(std::memory_order_acquire) == VariantState::Queued) {
        manager->HintDefault(shared_from_this(), v0);
    }
}

StageVariant* StageEntry::VariantFor(StageSlot stage, const SpecInputs& inputs, bool block_for_default) {
    StageVariant* v0 = variants_.front().get();
    if (!v0->Done()) {
        if (!block_for_default) {
            Prioritize(v0);
            manager->NoteUsed(*this, *v0);
            return v0;
        }
        manager->WaitFor(*this, *v0);
    }
    if (v0->Failed()) {
        return v0;
    }
    // queries_ is assigned once, by the realisation of the default variant, before that variant is published as Done (acquire above): it
    // is immutable from here on, no lock and no copy (NVNVK_REPLAY_OPT bit 2 keeps the old locked copy when off).
    std::vector<QueryId> queries_copy;
    const std::vector<QueryId>* queries_ptr = &queries_;
    if (!ReplayOptOn(kOptTexOnce)) {
        std::scoped_lock lock{mutex_};
        queries_copy = queries_;
        queries_ptr = &queries_copy;
    }
    const std::vector<QueryId>& queries = *queries_ptr;
    // Variant 0 was translated with the default answers, except where the translator had to overrule them (image atomics): its
    // interface records the answers it actually used.
    const std::vector<u8>& v0_answers = v0->iface.answers;
    // answers of one draw: a stack buffer for the usual handful of queries (no heap allocation per stage and draw)
    constexpr std::size_t kInline = 64;
    std::array<u8, kInline> inline_answers;
    std::vector<u8> heap_answers;
    u8* answer_data = inline_answers.data();
    if (queries.size() > kInline) {
        heap_answers.resize(queries.size());
        answer_data = heap_answers.data();
    }
    for (std::size_t i = 0; i < queries.size(); ++i) {
        answer_data[i] = AnswerFor(inputs, stage, queries[i], i < v0_answers.size() ? v0_answers[i] : DefaultAnswer(queries[i].kind));
    }
    if (queries.size() == v0_answers.size() && std::equal(answer_data, answer_data + queries.size(), v0_answers.begin())) {
        manager->NoteUsed(*this, *v0);
        return v0;
    }
    std::vector<u8> answers(answer_data, answer_data + queries.size());
    StageVariant* variant = nullptr;
    {
        std::scoped_lock lock{mutex_};
        for (auto& v : variants_) {
            if (v->answers == answers) {
                variant = v.get();
                break;
            }
        }
        if (!variant) {
            variants_.push_back(std::make_unique<StageVariant>());
            variant = variants_.back().get();
            variant->answers = std::move(answers);
            std::scoped_lock s{manager->stats_mutex_};
            ++manager->stats_.variants;
        }
    }
    if (!variant->Done()) {
        Prioritize(variant);
    }
    manager->NoteUsed(*this, *variant);
    return variant;
}

// ---------------------------------------------------------------------------------------------------------
// ShaderManager
// ---------------------------------------------------------------------------------------------------------
namespace {
std::string UsedListPath(const ShaderManagerConfig& config, const ShaderDiskCache& cache) {
    if (!config.use_used_list || !cache.Enabled()) {
        return {};
    }
    return (std::filesystem::path(cache.Root()) / "used.list").string();
}
} // namespace

ShaderManager::ShaderManager(ProgramDevice& dev, ShaderManagerConfig config)
    : device{dev}, config_{std::move(config)}, cache_{config_.cache_dir, dev.host.cache_key},
      used_{UsedListPath(config_, cache_), cache_.Writer()} {
    stats_.used_blobs_loaded = used_.BlobCount();
    stats_.used_variants_loaded = used_.LoadedVariants();
    const u32 n = std::max<u32>(config_.worker_threads, 1);
    for (u32 i = 0; i < n; ++i) {
        workers_.emplace_back([this] { WorkerMain(false); });
    }
    if (WarmsInBackground(config_.eager)) {
        for (u32 i = 0; i < config_.background_threads; ++i) {
            workers_.emplace_back([this] { WorkerMain(true); });
        }
    }
}

ShaderManager::~ShaderManager() { Shutdown(); }

void ShaderManager::Shutdown() {
    {
        std::scoped_lock lock{mutex_};
        if (stop_) {
            return;
        }
        stop_ = true;
        urgent_.clear();
        prefetch_.clear();
        normal_.clear();
    }
    work_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    // Every record the workers queued goes to disk now, within a time limit: a stuck disk never hangs exit (what is left is
    // translated again next session).
    cache_.Close(Io::AsyncWriter::kDefaultStopTimeout);
    // Destroy the shader objects of every live entry; the entries themselves may live on in guest Program objects.
    std::vector<std::shared_ptr<StageEntry>> live;
    {
        std::scoped_lock lock{mutex_};
        for (auto& [hash, weak] : entries_) {
            if (auto e = weak.lock()) {
                live.push_back(std::move(e));
            }
        }
        entries_.clear();
    }
    dead_.store(true);
    for (auto& e : live) {
        std::scoped_lock lock{e->mutex_};
        for (auto& v : e->variants_) {
            if (v->code.Valid()) {
                device.DestroyStage(v->code);
            }
        }
    }
    idle_cv_.notify_all();
}

std::shared_ptr<StageEntry> ShaderManager::GetStage(std::shared_ptr<const ShaderBlob> blob) {
    std::shared_ptr<StageEntry> entry;
    {
        std::scoped_lock lock{mutex_};
        ++stats_.requests;
        auto it = entries_.find(blob->hash);
        if (it != entries_.end()) {
            if (auto existing = it->second.lock()) {
                return existing;
            }
        }
        entry = std::make_shared<StageEntry>(shared_from_this(), blob);
        entries_[blob->hash] = entry;
        ++stats_.blobs;
        ++stats_.variants;
    }
    if (blob->info.const_size != 0) {
        entry->c1_address_.store(device.AllocateConstants(
            std::span<const u8>{blob->data.data() + blob->info.ConstOffset(), blob->info.const_size}));
    }
    if (used_.Contains(blob->hash)) {
        {
            std::scoped_lock s{stats_mutex_};
            ++stats_.prefetch_jobs;
        }
        Enqueue(entry, entry->variants_.front().get(), JobPriority::Prefetch);
    } else if (config_.eager == EagerPolicy::All) {
        Enqueue(entry, entry->variants_.front().get(), JobPriority::Normal);
    } else if (config_.eager == EagerPolicy::Stored && cache_.Enabled()) {
        bool failed_before;
        {
            std::scoped_lock lock{mutex_};
            failed_before = warm_failed_.contains(blob->hash);
        }
        if (!failed_before) {
            Enqueue(entry, entry->variants_.front().get(), JobPriority::Normal, true);
        }
    }
    return entry;
}

void ShaderManager::Enqueue(const std::shared_ptr<StageEntry>& entry, StageVariant* variant, JobPriority priority, bool warm_only) {
    {
        std::scoped_lock lock{mutex_};
        if (stop_) {
            return;
        }
        switch (priority) {
        case JobPriority::Urgent: urgent_.push_back({entry, variant, warm_only}); break;
        case JobPriority::Prefetch: prefetch_.push_back({entry, variant, warm_only}); break;
        case JobPriority::Normal: normal_.push_back({entry, variant, warm_only}); break;
        }
        if (priority == JobPriority::Urgent) {
            std::scoped_lock s{stats_mutex_};
            ++stats_.urgent_jobs;
        }
    }
    work_cv_.notify_all();
}

void ShaderManager::HintDefault(const std::shared_ptr<StageEntry>& entry, StageVariant* variant) {
    {
        std::scoped_lock s{stats_mutex_};
        ++stats_.bind_hints;
    }
    Enqueue(entry, variant, JobPriority::Prefetch);
}

void ShaderManager::NoteUsed(StageEntry& entry, StageVariant& variant) {
    if (variant.used_noted.load(std::memory_order_relaxed) || variant.used_noted.exchange(true)) {
        return; // a plain load first: the locked exchange ran once per stage and draw
    }
    if (used_.Add(entry.blob->hash, variant.answers)) {
        std::scoped_lock s{stats_mutex_};
        ++stats_.used_variants_new;
    }
}

void ShaderManager::QueueUsedVariants(const std::shared_ptr<StageEntry>& entry_ptr) {
    StageEntry& entry = *entry_ptr;
    std::vector<std::vector<u8>> known;
    if (!used_.Find(entry.blob->hash, known)) {
        return;
    }
    std::vector<StageVariant*> fresh;
    {
        std::scoped_lock lock{entry.mutex_};
        const std::vector<u8>& v0_answers = entry.variants_.front()->iface.answers;
        for (auto& answers : known) {
            if (answers.empty() || answers.size() != entry.queries_.size() || answers == v0_answers) {
                continue;
            }
            const bool exists = std::any_of(entry.variants_.begin(), entry.variants_.end(),
                                            [&](const auto& v) { return v->answers == answers; });
            if (exists) {
                continue;
            }
            entry.variants_.push_back(std::make_unique<StageVariant>());
            entry.variants_.back()->answers = answers;
            fresh.push_back(entry.variants_.back().get());
        }
    }
    for (StageVariant* v : fresh) {
        {
            std::scoped_lock s{stats_mutex_};
            ++stats_.variants;
            ++stats_.prefetch_jobs;
        }
        Enqueue(entry_ptr, v, JobPriority::Prefetch);
    }
}

void ShaderManager::WorkerMain(bool background) {
    pthread_setname_np(pthread_self(), background ? "NvnShaderBg" : "NvnShaderFg");
    if (background) {
        // Bulk warm-up must not compete with the game or the user's session: lowest CPU priority (per thread on Linux and Android).
        setpriority(PRIO_PROCESS, static_cast<id_t>(::gettid()), 19);
    }
    for (;;) {
        Job job;
        {
            std::unique_lock lock{mutex_};
            // foreground workers take normal jobs only when there are no background workers
            const bool take_normal = background || !WarmsInBackground(config_.eager) || config_.background_threads == 0;
            work_cv_.wait(lock, [&] {
                return stop_ || (!background && (!urgent_.empty() || !prefetch_.empty())) || (take_normal && !normal_.empty());
            });
            if (stop_) {
                return;
            }
            std::deque<Job>* queue = nullptr;
            if (!background && !urgent_.empty()) {
                queue = &urgent_;
            } else if (!background && !prefetch_.empty()) {
                queue = &prefetch_;
            } else {
                queue = &normal_;
            }
            job = std::move(queue->front());
            queue->pop_front();
            ++active_;
        }
        if (!background) {
            // Test hook (the development notes (cold_hang)): NVNVK_SHADER_SLOW_MS=<ms> makes every urgent/prefetch job take that long extra, i.e.
            // gives a warm cache the draw-wait pattern of a cold one without loading the CPU.
            static const long slow_ms = [] {
                const char* v = ::NvnVk::GetEnv("NVNVK_SHADER_SLOW_MS");
                return v && *v ? std::strtol(v, nullptr, 10) : 0L;
            }();
            if (slow_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(slow_ms));
            }
        }
        if (job.warm_only) {
            Warm(job.entry);
        } else {
            Realize(job.entry, *job.variant);
        }
        {
            std::scoped_lock lock{mutex_};
            --active_;
            if (active_ == 0 && urgent_.empty() && prefetch_.empty() && normal_.empty()) {
                idle_cv_.notify_all();
            }
        }
    }
}

void ShaderManager::WaitIdle() {
    std::unique_lock lock{mutex_};
    idle_cv_.wait(lock, [&] { return stop_ || (active_ == 0 && urgent_.empty() && prefetch_.empty() && normal_.empty()); });
}

void ShaderManager::WaitFor(StageEntry& entry, StageVariant& variant) {
    if (variant.Done()) {
        return;
    }
    FirstUse::Scope fu_wait{FirstUse::kShaderWait};
    const auto t0 = Clock::now();
    const bool was_working = variant.state.load() == VariantState::Working;
    std::size_t q_urgent, q_prefetch, q_normal;
    {
        std::scoped_lock lock{mutex_};
        q_urgent = urgent_.size();
        q_prefetch = prefetch_.size();
        q_normal = normal_.size();
    }
    entry.Prioritize(&variant);
    {
        std::unique_lock lock{entry.mutex_};
        entry.cv_.wait(lock, [&] { return variant.Done() || dead_.load(); });
    }
    const double ms = MsSince(t0);
    if (NvnVk::Hitch::g_on && ms >= 1.0) {
        const u64 t1 = NvnVk::Hitch::NowNs();
        NvnVk::Hitch::Event("shader_wait", t1 - static_cast<u64>(ms * 1e6), t1, "%s %s %s q=%zu/%zu/%zu %s", StageName(entry.blob->stage),
                             variant.answers.empty() ? "default" : "SPECIAL", was_working ? "working" : "notstarted", q_urgent, q_prefetch,
                             q_normal, variant.from_cache ? "cache" : "translated");
    }
    {
        std::scoped_lock s{stats_mutex_};
        ++stats_.draw_waits;
        stats_.draw_wait_ms += ms;
        stats_.max_draw_wait_ms = std::max(stats_.max_draw_wait_ms, ms);
        if (ms > 10.0) {
            ++stats_.draw_waits_gt10ms;
        }
        ++(was_working ? stats_.draw_waits_working : stats_.draw_waits_queued);
    }
    if (config_.log_wait_ms > 0 && ms >= config_.log_wait_ms) {
        NVNVK_LOG_INFO("program backend: a draw waited %.1f ms for %s shader %s (%s when requested; queues urgent %zu prefetch %zu "
                       "normal %zu; %s%s, translate %.1f ms, create %.1f ms)",
                       ms, StageName(entry.blob->stage), entry.blob->hash.Hex().c_str(),
                       was_working ? "already compiling" : "not started", q_urgent, q_prefetch, q_normal,
                       variant.from_cache ? "from disk cache" : "translated", variant.answers.empty() ? "" : ", specialised variant",
                       variant.translate_ms, variant.create_ms);
    }
}

ShaderManagerStats ShaderManager::Stats() const {
    ShaderManagerStats s;
    {
        std::scoped_lock lock{stats_mutex_};
        s = stats_;
    }
    {
        std::scoped_lock lock{mutex_};
        s.queued = urgent_.size() + prefetch_.size() + normal_.size();
    }
    const ShaderCacheStats cs = cache_.Stats();
    s.cache = cs;
    s.cache_hits = cs.hits;
    s.cache_stores = cs.stores;
    s.used_list_dropped = used_.Dropped();
    return s;
}

void ShaderManager::Finish(StageEntry& entry, StageVariant& variant, bool ok) {
    {
        std::scoped_lock lock{entry.mutex_};
        variant.state.store(ok ? VariantState::Ready : VariantState::Failed, std::memory_order_release);
    }
    entry.cv_.notify_all();
    std::scoped_lock s{stats_mutex_};
    if (!ok) {
        ++stats_.failed;
    }
    stats_.translate_ms += variant.translate_ms;
    stats_.create_ms += variant.create_ms;
}

bool ShaderManager::FromCache(StageEntry& entry, StageVariant& variant) {
    ShaderDiskCache::Record rec;
    if (!cache_.Load(entry.blob->hash, variant.answers, rec)) {
        return false;
    }
    if (rec.iface.stage != entry.blob->stage) {
        cache_.Erase(entry.blob->hash, variant.answers);
        return false;
    }
    const auto t0 = Clock::now();
    StageCode code;
    bool incompatible = false;
    const bool created = device.CreateStage(entry.blob->stage, true, rec.binary, code, &incompatible);
    variant.create_ms = MsSince(t0);
    if (!created) {
        // rejected binary (driver update) or a driver failure: forget the record and translate again
        cache_.Erase(entry.blob->hash, variant.answers);
        return false;
    }
    variant.code = code;
    variant.iface = std::move(rec.iface);
    variant.from_cache = true;
    return true;
}

void ShaderManager::Realize(const std::shared_ptr<StageEntry>& entry_ptr, StageVariant& variant) {
    StageEntry& entry = *entry_ptr;
    VariantState expected = VariantState::Queued;
    if (!variant.state.compare_exchange_strong(expected, VariantState::Working)) {
        return; // already realised / being realised (a duplicate urgent job)
    }
    const bool is_default = &variant == entry.variants_.front().get();
    static const bool finish_first = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_SHADER_FINISH_FIRST");
        return !(v && v[0] == '0');
    }();
    std::unique_ptr<TranslatedStage> store_after_finish; // the SPIR-V of a stage whose record is stored after Finish
    bool ok = FromCache(entry, variant);
    if (!ok) {
        AnswerTable table;
        if (!is_default) {
            std::scoped_lock lock{entry.mutex_};
            table.queries = entry.queries_;
            table.answers = variant.answers;
        }
        std::string error;
        TranslateStats ts;
        const auto t0 = Clock::now();
        std::unique_ptr<TranslatedStage> translated =
            TranslateStage(device.host.translator, *entry.blob, table, &error, &ts);
        variant.translate_ms = MsSince(t0);
        if (!translated) {
            variant.error = error;
            NVNVK_LOG_ERROR("program backend: translation of %s shader %s failed: %s", StageName(entry.blob->stage),
                            entry.blob->hash.Hex().c_str(), error.c_str());
        } else {
            const auto t1 = Clock::now();
            const std::span<const u8> code{reinterpret_cast<const u8*>(translated->spirv.data()),
                                           translated->spirv.size() * sizeof(u32)};
            StageCode created;
            const bool ok_create = device.CreateStage(entry.blob->stage, false, code, created, nullptr);
            variant.create_ms = MsSince(t1);
            if (!ok_create) {
                variant.error = device.UsesPipelines() ? "vkCreateShaderModule failed" : "vkCreateShadersEXT failed";
                NVNVK_LOG_ERROR("program backend: creating the %s shader %s failed (see above)", StageName(entry.blob->stage),
                                entry.blob->hash.Hex().c_str());
            } else {
                variant.code = created;
                variant.iface = std::move(translated->iface); // (the SPIR-V stays in `translated`)
                {
                    std::scoped_lock s{stats_mutex_};
                    ++stats_.translated;
                }
                if (finish_first && cache_.Enabled()) {
                    store_after_finish = std::move(translated); // a draw waits for the variant, not for the disk write
                } else {
                    std::vector<u8> binary;
                    if (cache_.Enabled() && device.StageRecord(created, code, binary)) {
                        cache_.Store(entry.blob->hash, variant.answers, variant.iface, binary);
                    }
                }
                ok = true;
            }
        }
    }
    if (ok && is_default) {
        {
            std::scoped_lock lock{entry.mutex_};
            entry.queries_ = variant.iface.queries;
        }
        QueueUsedVariants(entry_ptr);
    }
    if (config_.log_every_stage) {
        NVNVK_LOG_INFO("program backend: %s %s variant %s: %s translate %.2f ms create %.2f ms%s",
                       StageName(entry.blob->stage), entry.blob->hash.Hex().c_str(), is_default ? "default" : "special",
                       ok ? "ok" : "FAILED", variant.translate_ms, variant.create_ms, variant.from_cache ? " (cache)" : "");
    }
    Finish(entry, variant, ok);
    if (store_after_finish) {
        // variant.code / iface are immutable once Ready; vkGetShaderBinaryDataEXT is a pure query of a live shader object (the entry
        // keeps it alive: this job holds entry_ptr)
        const std::span<const u8> code{reinterpret_cast<const u8*>(store_after_finish->spirv.data()),
                                       store_after_finish->spirv.size() * sizeof(u32)};
        std::vector<u8> binary;
        if (device.StageRecord(variant.code, code, binary)) {
            cache_.Store(entry.blob->hash, variant.answers, variant.iface, binary);
        }
    }
}

void ShaderManager::Warm(const std::shared_ptr<StageEntry>& entry_ptr) {
    StageEntry& entry = *entry_ptr;
    StageVariant& variant = *entry.variants_.front();
    if (variant.state.load() != VariantState::Queued || !cache_.Enabled() || cache_.Contains(entry.blob->hash, variant.answers)) {
        return; // realised by a draw / the prefetch already, or the record exists: a first draw creates the shader from it
    }
    std::string error;
    TranslateStats ts;
    const auto t0 = Clock::now();
    std::unique_ptr<TranslatedStage> translated = TranslateStage(device.host.translator, *entry.blob, AnswerTable{}, &error, &ts);
    const double translate_ms = MsSince(t0);
    if (!translated) {
        // a draw that needs the blob translates (and reports) it again; warm jobs of re-created entries skip it (warm_failed_)
        NVNVK_LOG_ERROR("program backend: translation of %s shader %s failed: %s", StageName(entry.blob->stage),
                        entry.blob->hash.Hex().c_str(), error.c_str());
        {
            std::scoped_lock lock{mutex_};
            warm_failed_.insert(entry.blob->hash);
        }
        std::scoped_lock s{stats_mutex_};
        ++stats_.failed;
        return;
    }
    const auto t1 = Clock::now();
    const std::span<const u8> code{reinterpret_cast<const u8*>(translated->spirv.data()), translated->spirv.size() * sizeof(u32)};
    double create_ms = 0;
    if (device.UsesPipelines()) {
        // the record is the SPIR-V itself: nothing to create
        std::vector<u8> record(code.begin(), code.end());
        cache_.Store(entry.blob->hash, variant.answers, translated->iface, record);
    } else {
        StageCode created;
        const bool ok_create = device.CreateStage(entry.blob->stage, false, code, created, nullptr);
        create_ms = MsSince(t1);
        if (ok_create) {
            std::vector<u8> binary;
            if (device.StageRecord(created, code, binary)) {
                cache_.Store(entry.blob->hash, variant.answers, translated->iface, binary);
            }
            device.DestroyStage(created); // never bound by any draw: safe to destroy at once
        } else {
            NVNVK_LOG_ERROR("program backend: vkCreateShadersEXT for %s shader %s failed (see above)", StageName(entry.blob->stage),
                            entry.blob->hash.Hex().c_str());
        }
    }
    std::scoped_lock s{stats_mutex_};
    ++stats_.translated;
    stats_.translate_ms += translate_ms;
    stats_.create_ms += create_ms;
}

} // namespace NvnVk::Shaders
