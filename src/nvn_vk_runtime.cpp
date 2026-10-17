// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_replay_opt.h"
#include "nvn_vk_struct_table.h"
#include "program/program_backend.h"
#include "texture/backing/texture_backing_nvn.h"

#include <cstdlib>

namespace NvnVk {

// ---- AddressSpace ----------------------------------------------------------------------------------

bool AddressSpace::Insert(MemoryPool& pool) {
    std::unique_lock lock{mutex_};
    const u64 base = pool.base_address;
    const u64 end = base + pool.size;
    auto it = ranges_.lower_bound(base);
    if (it != ranges_.end() && it->first < end) {
        return false;
    }
    if (it != ranges_.begin()) {
        auto prev = std::prev(it);
        if (prev->first + prev->second->size > base) {
            return false;
        }
    }
    ranges_.emplace(base, &pool);
    return true;
}

void AddressSpace::Remove(const MemoryPool& pool) {
    std::unique_lock lock{mutex_};
    const auto it = ranges_.find(pool.base_address);
    if (it != ranges_.end() && it->second == &pool) {
        ranges_.erase(it);
    }
}

std::optional<AddressSpace::Hit> AddressSpace::Resolve(u64 address, u64 len) const {
    std::shared_lock lock{mutex_};
    auto it = ranges_.upper_bound(address);
    if (it == ranges_.begin()) {
        return std::nullopt;
    }
    --it;
    MemoryPool* pool = it->second;
    const u64 offset = address - it->first;
    if (offset >= pool->size || offset + len > pool->size) {
        return std::nullopt;
    }
    // A pool whose last reference just dropped is still registered until its destructor ran Remove().
    auto owner = pool->weak_from_this().lock();
    if (!owner) {
        return std::nullopt;
    }
    return Hit{std::move(owner), offset};
}

u64 AddressSpace::AllocateSynthetic(u64 size) {
    std::unique_lock lock{mutex_};
    const u64 aligned = (size + 0xFFFF) & ~0xFFFFull;
    const u64 base = next_synthetic_;
    next_synthetic_ += aligned + 0x10000; // guard gap
    return base;
}

u64 AllocateSyntheticAddress(u64 size) {
    return Runtime::Get().addresses.AllocateSynthetic(size);
}

// ---- Runtime ---------------------------------------------------------------------------------------

Runtime& Runtime::Get() {
    static Runtime runtime;
    return runtime;
}

void Runtime::Configure(const ContextCreateInfo& info) {
    std::scoped_lock lock{lifecycle_mutex};
    config = info;
}

bool Runtime::EnsureContext() {
    std::scoped_lock lock{lifecycle_mutex};
    if (ctx) {
        return true;
    }
    ContextCreateInfo info = config;
    if (const char* env = ::NvnVk::GetEnv("NVNVK_VALIDATION"); env && env[0] == '1') {
        info.enable_validation = true;
    }
    ctx = Context::Create(info);
    if (ctx && default_backends) {
        program_backend = &Shaders::GetShaderProgramBackend();
        owned_texture_backing = std::make_unique<Tex::NvnTextureBacking>(*ctx);
        texture_backing = owned_texture_backing.get();
    }
    return ctx != nullptr;
}

namespace detail {
namespace {
std::mutex& ClearMutex() {
    static std::mutex m;
    return m;
}
std::vector<void (*)()>& ClearList() {
    static std::vector<void (*)()> v;
    return v;
}
} // namespace

void RegisterStructTableClear(void (*clear)()) {
    std::scoped_lock lock{ClearMutex()};
    ClearList().push_back(clear);
}
} // namespace detail

void ClearAllStructTables() {
    std::vector<void (*)()> fns;
    {
        std::scoped_lock lock{detail::ClearMutex()};
        fns = detail::ClearList();
    }
    for (auto* fn : fns) {
        fn();
    }
}

void Runtime::Shutdown() {
    std::scoped_lock lock{lifecycle_mutex};
    if (ctx) {
        ctx->WaitIdle();
    }
    // Objects first (they reference the context), the context last. The threads' command buffer lookup caches go before the
    // command buffers: a command buffer still recording (the game stopped mid-frame) would otherwise keep its recorded commands,
    // and the pools / textures they reference, alive past vkDestroyDevice.
    windows.Clear();
    DropCommandBufferCaches();
    cmdbufs.Clear();
    {
        for (auto& shard : handle_shards_) {
            std::scoped_lock hl{shard.mutex};
            shard.map.clear();
        }
        std::scoped_lock ol{owner_mutex_};
        owner_handles_.clear();
    }
    {
        std::scoped_lock dl{deferred_mutex_};
        deferred_.clear();
    }
    programs.Clear();
    events.Clear();
    syncs.Clear();
    texture_pools.Clear();
    sampler_pools.Clear();
    samplers.Clear();
    textures.Clear();
    buffers.Clear();
    queues.Clear();
    pools.Clear();
    {
        std::scoped_lock ml{mirrored_mutex_};
        mirrored_.clear();
    }
    texture_backing = &NotImplementedTextureBacking();
    owned_texture_backing.reset();
    ctx.reset();
    device = {};
    device_address = 0;
    ClearAllStructTables();
    Canary::LogSummary();
}

CommandBufferLookupCache* Runtime::NewCommandBufferCache() {
    auto* cache = new CommandBufferLookupCache; // never freed: a thread exiting must not drop references after Shutdown
    std::scoped_lock lock{cmdbuf_caches_mutex_};
    cmdbuf_caches_.push_back(cache);
    return cache;
}

void Runtime::DropCommandBufferCaches() {
    // Shutdown runs with the guest stopped (or from its nvnDeviceFinalize): no other thread is inside an nvnCommandBuffer* call.
    std::scoped_lock lock{cmdbuf_caches_mutex_};
    for (CommandBufferLookupCache* cache : cmdbuf_caches_) {
        for (auto& e : cache->entries) {
            e = {};
        }
        cache->keep.reset();
    }
}

u64 Runtime::RegisterCommandList(std::shared_ptr<CommandList> list, u64 owner_cmdbuf) {
    const u64 handle = next_handle_.fetch_add(0x10, std::memory_order_relaxed);
    {
        HandleShard& shard = ShardOf(handle);
        std::scoped_lock lock{shard.mutex};
        shard.map.emplace(handle, std::move(list));
    }
    std::scoped_lock lock{owner_mutex_};
    owner_handles_[owner_cmdbuf].push_back(handle);
    return handle;
}

std::shared_ptr<const CommandList> Runtime::FindCommandList(u64 handle) {
    HandleShard& shard = ShardOf(handle);
    std::scoped_lock lock{shard.mutex};
    const auto it = shard.map.find(handle);
    return it == shard.map.end() ? nullptr : it->second;
}

void Runtime::ReleaseCommandHandle(u64 handle) {
    std::shared_ptr<CommandList> dropped;
    {
        HandleShard& shard = ShardOf(handle);
        std::scoped_lock lock{shard.mutex};
        const auto it = shard.map.find(handle);
        if (it != shard.map.end()) {
            dropped = std::move(it->second);
            shard.map.erase(it);
        }
    }
}

void Runtime::ReleaseCommandHandlesOf(u64 owner_cmdbuf, bool keep_owner) {
    // The handles of one owner (normally one); the lists are dropped outside every lock. A list this call holds the last reference
    // of is handed to the replay thread (DrainDeferredFrees) instead of being destroyed here, inside the game's BeginRecording.
    u64 first_handle[4];
    std::size_t n = 0;
    std::vector<u64> overflow;
    {
        std::scoped_lock lock{owner_mutex_};
        const auto it = owner_handles_.find(owner_cmdbuf);
        if (it == owner_handles_.end()) {
            return;
        }
        for (u64 h : it->second) {
            if (n < 4) {
                first_handle[n++] = h;
            } else {
                overflow.push_back(h);
            }
        }
        if (keep_owner && RecFastPath()) {
            it->second.clear();
        } else {
            owner_handles_.erase(it);
        }
    }
    const bool defer = RecFastPath();
    std::shared_ptr<CommandList> dropped[4];
    std::vector<std::shared_ptr<CommandList>> dropped_more;
    const auto take = [&](u64 h) -> std::shared_ptr<CommandList> {
        HandleShard& shard = ShardOf(h);
        std::scoped_lock lock{shard.mutex};
        const auto hit = shard.map.find(h);
        if (hit == shard.map.end()) {
            return nullptr;
        }
        auto list = std::move(hit->second);
        shard.map.erase(hit);
        return list;
    };
    bool any_last = false;
    for (std::size_t i = 0; i < n; ++i) {
        dropped[i] = take(first_handle[i]);
        any_last |= dropped[i] && dropped[i].use_count() == 1;
    }
    for (u64 h : overflow) {
        if (auto list = take(h)) {
            any_last |= list.use_count() == 1;
            dropped_more.push_back(std::move(list));
        }
    }
    if (!(defer && any_last)) {
        return; // destroyed here (the replay or a parent list still holds it, or NVNVK_REC_FAST=0)
    }
    bool drain_here = false;
    {
        std::scoped_lock lock{deferred_mutex_};
        for (auto& l : dropped) {
            if (l && l.use_count() == 1) {
                deferred_.push_back(std::move(l));
            }
        }
        for (auto& l : dropped_more) {
            if (l.use_count() == 1) {
                deferred_.push_back(std::move(l));
            }
        }
        drain_here = deferred_.size() > 8192; // no replay thread draining (synchronous submit): bound the queue
    }
    if (drain_here) {
        DrainDeferredFrees();
    }
}

void Runtime::DrainDeferredFrees() {
    std::vector<std::shared_ptr<CommandList>> victims;
    {
        std::scoped_lock lock{deferred_mutex_};
        victims.swap(deferred_);
    }
    if (!ReplayOptOn(kOptPrefetch)) {
        return;
    }
    // Destroying a list walks every 184-byte command (and drops the references it holds): a cache miss per command when run serially.
    // Prefetch the commands of the next list while the current one is destroyed (replay thread profile: 7 % in the destruction).
    const auto prefetch_list = [](const CommandList& l) {
        for (const Command& c : l.commands) {
            const char* q = reinterpret_cast<const char*>(&c);
            __builtin_prefetch(q);
            __builtin_prefetch(q + 64);
            __builtin_prefetch(q + 128);
            __builtin_prefetch(q + sizeof(Command) - 1);
        }
    };
    if (!victims.empty() && victims[0]) prefetch_list(*victims[0]);
    for (std::size_t i = 0; i < victims.size(); ++i) {
        if (i + 1 < victims.size() && victims[i + 1]) prefetch_list(*victims[i + 1]);
        victims[i].reset();
    }
}

void Runtime::RegisterMirrored(const std::shared_ptr<MemoryPool>& pool) {
    std::scoped_lock lock{mirrored_mutex_};
    mirrored_.push_back(pool);
}

void Runtime::ReadbackMirrored() {
    std::vector<std::shared_ptr<MemoryPool>> live;
    {
        std::scoped_lock lock{mirrored_mutex_};
        std::erase_if(mirrored_, [&](const std::weak_ptr<MemoryPool>& w) {
            auto p = w.lock();
            if (p) {
                live.push_back(std::move(p));
            }
            return !p;
        });
    }
    for (auto& p : live) {
        if (p->gpu_written.exchange(false)) {
            p->ReadbackToGuest(0, p->size);
        }
    }
}

// ---- Embedding API ---------------------------------------------------------------------------------

void SetGuestMemory(GuestMemory* memory) {
    Runtime::Get().memory = memory;
}

GuestMemory& Mem() {
    return *Runtime::Get().memory;
}

void ConfigureContext(const ContextCreateInfo& info) {
    Runtime::Get().Configure(info);
}

Context* GetContext() {
    return Runtime::Get().Ctx();
}

void ShutdownRuntime() {
    Runtime::Get().Shutdown();
}

void UseDefaultBackends(bool enable) {
    Runtime::Get().default_backends = enable;
}

void SetProgramBackend(ProgramBackend* backend) {
    Runtime::Get().program_backend = backend ? backend : &NotImplementedProgramBackend();
}

void SetTextureBacking(TextureBacking* backing) {
    Runtime::Get().texture_backing = backing ? backing : &NotImplementedTextureBacking();
}

// ---- default (loud-failing) milestone-2 back ends --------------------------------------------------

namespace {

class FailingProgramBackend final : public ProgramBackend {
public:
    bool Compile(Context&, Program&, const StageInput*, std::size_t) override {
        ReportNotImplementedFeature("nvnProgramSetShaders", "SASS -> SPIR-V program backend (milestone 2)");
        return false;
    }
};

class FailingTextureBacking final : public TextureBacking {
public:
    bool UploadFromPool(Context&, Texture&, const Guest::TextureViewData*, const Nvn::CopyRegion*) override {
        ReportNotImplementedFeature("nvnTextureFlushTexels", "block-linear texel upload from pool memory (milestone 2)");
        return false;
    }
    bool DownloadToPool(Context&, Texture&, const Guest::TextureViewData*, const Nvn::CopyRegion*) override {
        ReportNotImplementedFeature("nvnTextureInvalidateTexels", "block-linear texel download to pool memory (milestone 2)");
        return false;
    }
};

} // namespace

ProgramBackend& NotImplementedProgramBackend() {
    static FailingProgramBackend backend;
    return backend;
}

namespace {
class SkippingProgramBackend final : public ProgramBackend {
public:
    bool Compile(Context&, Program&, const StageInput*, std::size_t) override {
        ReportNotImplementedFeature("nvnProgramSetShaders*",
                                    "SASS -> SPIR-V (programs are accepted but not translated; draws using them are skipped)");
        return true;
    }
};
} // namespace

ProgramBackend& SkipUnimplementedProgramBackend() {
    static SkippingProgramBackend backend;
    return backend;
}

TextureBacking& NotImplementedTextureBacking() {
    static FailingTextureBacking backing;
    return backing;
}

} // namespace NvnVk
