// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Process-wide state of the NVN->Vulkan backend: the guest memory binding, the Vulkan context (created by
// nvnDeviceInitialize) and the side tables that map guest addresses of opaque NVN structs to host objects.

#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nvn_vk_canary.h"
#include "nvn_vk_commands.h"
#include "nvn_vk_context.h"
#include "nvn_vk_guest_memory.h"
#include "nvn_vk_objects.h"
#include "nvn_vk_rwlock.h"

namespace NvnVk {

/// NVN struct type of the host object classes (for the debug canary and the notes).
template <typename T>
inline constexpr GuestType kObjectGuestType = GuestType::Count;
template <> inline constexpr GuestType kObjectGuestType<MemoryPool> = GuestType::MemoryPool;
template <> inline constexpr GuestType kObjectGuestType<Buffer> = GuestType::Buffer;
template <> inline constexpr GuestType kObjectGuestType<Texture> = GuestType::Texture;
template <> inline constexpr GuestType kObjectGuestType<Sampler> = GuestType::Sampler;
template <> inline constexpr GuestType kObjectGuestType<TexturePool> = GuestType::TexturePool;
template <> inline constexpr GuestType kObjectGuestType<SamplerPool> = GuestType::SamplerPool;
template <> inline constexpr GuestType kObjectGuestType<Program> = GuestType::Program;
template <> inline constexpr GuestType kObjectGuestType<Sync> = GuestType::Sync;
template <> inline constexpr GuestType kObjectGuestType<Event> = GuestType::Event;
template <> inline constexpr GuestType kObjectGuestType<Window> = GuestType::Window;
template <> inline constexpr GuestType kObjectGuestType<Queue> = GuestType::Queue;
template <> inline constexpr GuestType kObjectGuestType<CommandBuffer> = GuestType::CommandBuffer;

/// Guest address -> host object. Lookups take a shared lock; the returned shared_ptr keeps the object alive
/// across a concurrent Finalize. The guest struct body is never read or written (canary mode excepted).
template <typename T>
class ObjectTable {
public:
    static constexpr GuestType kType = kObjectGuestType<T>;

    std::shared_ptr<T> Find(u64 addr) const {
        std::shared_lock lock{mutex_};
        const auto it = map_.find(addr);
        return it == map_.end() ? nullptr : it->second;
    }
    /// Find + canary verification of the guest struct body (fn = the NVN function being served).
    std::shared_ptr<T> Find(u64 addr, const char* fn) const {
        auto obj = Find(addr);
        if constexpr (kType != GuestType::Count) {
            if (obj) {
                Canary::Check(addr, kType, fn);
            }
        }
        return obj;
    }
    /// Replaces an existing entry (re-Initialize of a previously leaked object) and returns the old one.
    std::shared_ptr<T> Insert(u64 addr, std::shared_ptr<T> obj) {
        std::unique_lock lock{mutex_};
        auto& slot = map_[addr];
        auto old = std::move(slot);
        slot = std::move(obj);
        generation_.fetch_add(1, std::memory_order_release);
        inserts_.fetch_add(1, std::memory_order_relaxed);
        lock.unlock();
        if constexpr (kType != GuestType::Count) {
            Canary::Arm(addr, kType);
        }
        return old;
    }
    std::shared_ptr<T> Erase(u64 addr) {
        std::unique_lock lock{mutex_};
        const auto it = map_.find(addr);
        if (it == map_.end()) {
            return nullptr;
        }
        auto obj = std::move(it->second);
        map_.erase(it);
        generation_.fetch_add(1, std::memory_order_release);
        erases_.fetch_add(1, std::memory_order_relaxed);
        lock.unlock();
        if constexpr (kType != GuestType::Count) {
            Canary::Disarm(addr, kType, "Finalize");
        }
        return obj;
    }
    void Clear() {
        std::unordered_map<u64, std::shared_ptr<T>> old;
        {
            std::unique_lock lock{mutex_};
            old.swap(map_);
            generation_.fetch_add(1, std::memory_order_release);
        }
    }
    [[nodiscard]] std::size_t Size() const {
        std::shared_lock lock{mutex_};
        return map_.size();
    }
    /// Calls fn(guest address, object) for every entry (on a snapshot: fn may take other locks and may call into the table).
    template <typename Fn>
    void ForEach(Fn&& fn) const {
        std::vector<std::pair<u64, std::shared_ptr<T>>> snapshot;
        {
            std::shared_lock lock{mutex_};
            snapshot.assign(map_.begin(), map_.end());
        }
        for (auto& [addr, obj] : snapshot) {
            fn(addr, *obj);
        }
    }
    /// Bumped by every Insert / Erase / Clear: a thread-local cache of lookups stays valid while it is unchanged.
    [[nodiscard]] u64 Generation() const { return generation_.load(std::memory_order_acquire); }
    /// Lifetime counters (leak monitoring: Created() - Destroyed() == Size() unless entries were replaced / cleared).
    [[nodiscard]] u64 Created() const { return inserts_.load(std::memory_order_relaxed); }
    [[nodiscard]] u64 Destroyed() const { return erases_.load(std::memory_order_relaxed); }

private:
    mutable ShardedSharedMutex mutex_;
    std::unordered_map<u64, std::shared_ptr<T>> map_;
    std::atomic<u64> generation_{0};
    std::atomic<u64> inserts_{0};
    std::atomic<u64> erases_{0};
};

/// GPU virtual address space: NVNbufferAddress -> memory pool. Real pools use the device address of their
/// VkBuffer; pools the GPU never touches get a synthetic range (so shader code addresses still resolve).
class AddressSpace {
public:
    struct Hit {
        std::shared_ptr<MemoryPool> pool;
        u64 offset{};
    };
    /// Registers [pool->base_address, +size). Fails (false) on overlap.
    bool Insert(MemoryPool& pool);
    void Remove(const MemoryPool& pool);
    [[nodiscard]] std::optional<Hit> Resolve(u64 address, u64 len = 1) const;
    /// Reserve `size` bytes of synthetic address space (never overlaps a Vulkan device address).
    u64 AllocateSynthetic(u64 size);

private:
    mutable ShardedSharedMutex mutex_;
    std::map<u64, MemoryPool*> ranges_;
    u64 next_synthetic_{0x4000'0000'0000'0000ull};
};

/// One thread's cache of command buffer lookups (api/nvn_vk_api_commands.cpp: every nvnCommandBuffer* call resolves its command
/// buffer through it). It owns references, and a thread never destroys it (not even when it exits), so a cached command buffer,
/// with the recorded commands and through them the pools / textures they reference, would outlive the registry: Runtime::Shutdown
/// drops the references of every thread's cache before the objects and the context go.
struct CommandBufferLookupCache {
    struct Entry {
        u64 addr{0};
        u64 generation{0};
        std::shared_ptr<CommandBuffer> cb;
    };
    std::array<Entry, 8> entries;
    std::shared_ptr<CommandBuffer> keep; ///< NVNVK_REC_FAST=0 / canary path: the reference lives to the next call of the thread
};

class Runtime {
public:
    static Runtime& Get();

    /// Configure how the Vulkan context is created by the next nvnDeviceInitialize.
    void Configure(const ContextCreateInfo& info);
    /// Create the context (idempotent). Called by nvnDeviceInitialize.
    bool EnsureContext();
    /// Destroy every object and the context. Used by nvnDeviceFinalize and by tests.
    void Shutdown();

    [[nodiscard]] Context* Ctx() { return ctx.get(); }

    GuestMemory* memory{};
    ContextCreateInfo config;
    std::unique_ptr<Context> ctx;
    DeviceState device;
    u64 device_address{};
    std::mutex lifecycle_mutex;

    /// Pluggable milestone-2 back ends (default: fail loudly). Not owned.
    ProgramBackend* program_backend{&NotImplementedProgramBackend()};
    TextureBacking* texture_backing{&NotImplementedTextureBacking()};
    /// UseDefaultBackends(): the shader program backend and a Tex::NvnTextureBacking are installed when the context is created.
    bool default_backends{false};
    std::unique_ptr<TextureBacking> owned_texture_backing;

    AddressSpace addresses;
    ObjectTable<MemoryPool> pools;
    ObjectTable<Buffer> buffers;
    ObjectTable<Texture> textures;
    ObjectTable<Sampler> samplers;
    ObjectTable<TexturePool> texture_pools;
    ObjectTable<SamplerPool> sampler_pools;
    ObjectTable<Program> programs;
    ObjectTable<Sync> syncs;
    ObjectTable<Event> events;
    ObjectTable<Window> windows;
    ObjectTable<Queue> queues;
    ObjectTable<CommandBuffer> cmdbufs;

    /// Lifetime count of NVN objects the game created (pools, buffers, textures, samplers, pools, programs, syncs, events; command
    /// buffers excluded: the render loop makes those every frame). Monotonic: its growth rate is the game's loading activity.
    [[nodiscard]] u64 ObjectCreations() const {
        return pools.Created() + buffers.Created() + textures.Created() + samplers.Created() + texture_pools.Created() +
               sampler_pools.Created() + programs.Created() + syncs.Created() + events.Created();
    }

    // ---- command handles --------------------------------------------------------------------------
    /// Registers a recorded list; the handle is owned by `owner_cmdbuf` (released at its next BeginRecording /
    /// Finalize) until nvnDeviceFinalizeCommandHandle.
    u64 RegisterCommandList(std::shared_ptr<CommandList> list, u64 owner_cmdbuf);
    std::shared_ptr<const CommandList> FindCommandList(u64 handle);
    void ReleaseCommandHandle(u64 handle);
    /// `keep_owner` (BeginRecording: the same command buffer registers its next handle right away) keeps the owner's slot.
    void ReleaseCommandHandlesOf(u64 owner_cmdbuf, bool keep_owner = false);
    /// Destroys the command lists whose last reference was dropped on a guest thread (NVNVK_REC_FAST): called by the replay thread
    /// after each submission, so the recursive destruction of a recorded list does not run inside nvnCommandBufferBeginRecording.
    void DrainDeferredFrees();
    /// Registered command handles not yet released (leak monitoring).
    [[nodiscard]] std::size_t CommandHandleCount() {
        std::size_t n = 0;
        for (auto& shard : handle_shards_) {
            std::scoped_lock lock{shard.mutex};
            n += shard.map.size();
        }
        return n;
    }

    // ---- mirrored pools ---------------------------------------------------------------------------
    void RegisterMirrored(const std::shared_ptr<MemoryPool>& pool);
    /// Copy GPU-written mirrored pools back to guest memory (after the GPU is known idle).
    void ReadbackMirrored();

    // ---- command buffer lookup caches ---------------------------------------------------------------
    /// The calling thread's cache (created and registered on its first call).
    CommandBufferLookupCache& ThreadCommandBufferCache() {
        static thread_local CommandBufferLookupCache* const cache = NewCommandBufferCache();
        return *cache;
    }

private:
    Runtime() = default;
    CommandBufferLookupCache* NewCommandBufferCache();
    void DropCommandBufferCaches();
    // Command handles: striped by handle so the RenderWorkers registering / resolving / releasing their lists do not share one mutex.
    static constexpr std::size_t kHandleShards = 32;
    struct alignas(64) HandleShard {
        std::mutex mutex;
        std::unordered_map<u64, std::shared_ptr<CommandList>> map;
    };
    HandleShard& ShardOf(u64 handle) { return handle_shards_[RecFastPath() ? (handle >> 4) % kHandleShards : 0]; }
    std::array<HandleShard, kHandleShards> handle_shards_;
    std::mutex owner_mutex_;
    std::unordered_map<u64, std::vector<u64>> owner_handles_;
    std::atomic<u64> next_handle_{0x1000};
    std::mutex deferred_mutex_;
    std::vector<std::shared_ptr<CommandList>> deferred_;
    std::mutex mirrored_mutex_;
    std::vector<std::weak_ptr<MemoryPool>> mirrored_;
    std::mutex cmdbuf_caches_mutex_;
    std::vector<CommandBufferLookupCache*> cmdbuf_caches_; ///< every thread's cache; never freed (see CommandBufferLookupCache)
};

/// Embedding API (SetGuestMemory / Mem live in nvn_vk_guest_memory.h).
/// See Runtime::Configure.
void ConfigureContext(const ContextCreateInfo& info);
/// The live Vulkan context (null before nvnDeviceInitialize / after nvnDeviceFinalize).
[[nodiscard]] Context* GetContext();
/// Destroys every object, the swapchain and the Vulkan context (the public Shutdown() of nvnvk.h wraps it).
void ShutdownRuntime();
/// Plain copy of the draw-path performance counters (for interval statistics, see nvn_vk_draw.h PerfStats).
struct PerfSnapshot {
    u64 submits{}, record_ns{}, submit_ns{}, gpu_ns{}, gpu_samples{}, draws{}, draws_skipped{}, passes{}, barriers{};
    u64 backlog_ns{}; ///< guest time blocked because the replay thread was too far behind
};
[[nodiscard]] PerfSnapshot TakePerfSnapshot();
/// Every cumulative draw-path / texture performance counter by name (the CSV of NVNVK_PERF_LOG prints their per-interval deltas).
[[nodiscard]] std::vector<std::pair<std::string, u64>> PerfCounterList();
/// Multi-line statistics: performance counters (record / submit / GPU time per frame), texture backing, shader manager,
/// validation message counts. Empty before nvnDeviceInitialize.
[[nodiscard]] std::string StatsReport();
/// Compact end-of-run diagnosis for users (GPU, draw/problem counters, shader failures, write tracker, the top draw resource
/// problems). Written to <layer cache dir>/last_run_summary.txt together with the Error-line categories (nvn_native.cpp).
[[nodiscard]] std::string SummaryReport();
/// Frames presented through nvnQueuePresentTexture since process start (all windows).
[[nodiscard]] u64 TotalPresentCount();
/// Frame pacing statistics + present path summary (mode, vsync lock, measured refresh, swapchain counters).
[[nodiscard]] std::string PresentReport();

/// Install the production back ends at nvnDeviceInitialize: Shaders::GetShaderProgramBackend() (SASS -> SPIR-V -> shader objects)
/// and Tex::NvnTextureBacking (block-linear texel upload, GPU-written tracking).
void UseDefaultBackends(bool enable);
void SetProgramBackend(ProgramBackend* backend);   ///< null restores the loud-failing default
void SetTextureBacking(TextureBacking* backing);   ///< null restores the loud-failing default

/// Synthetic address allocation for pools without a GPU mapping.
u64 AllocateSyntheticAddress(u64 size);

} // namespace NvnVk
