// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "texture/backing/texture_backing_nvn.h"
#include "nvn_vk_replay_opt.h"

#include <array>
#include <cstdio>
#include <set>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <cstdlib>
#include <string>

#include <pthread.h>

#include "nvn_vk_firstuse.h"

#include "nvn_vk_guest_memory.h"
#include "texture/guest_write_registry.h"
#include "texture/write_tracker_source.h"
#include "texture/hash_poll_source.h"
#include "texture_layout.h"

namespace NvnVk::Tex {

namespace {
void LogOnce(const std::string& key, const std::string& message) {
    static std::mutex m;
    static std::set<std::string> seen;
    std::scoped_lock lock{m};
    if (seen.insert(key).second) {
        NVNVK_LOG_ERROR("%s", message.c_str());
    }
}

/// Stops tracking a pool range: out of the guest registry first (waits for callbacks in flight), then the tracker.
void ReleaseRange(WriteTracker::RangeId range) {
    GuestWriteRegistry::Instance().Remove(range);
    WriteTracker::Instance().Unregister(range);
}

u64 AuditNowMs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count());
}

/// NVNVK_TEX_TRACE=<substring of "WxH_FORMAT"> (e.g. 2048x2048_R8): logs the content life-cycle events of matching textures.
bool TraceTex(const Texture& tex) {
    static const char* const filter = ::NvnVk::GetEnv("NVNVK_TEX_TRACE");
    if (!filter || !tex.format.info) {
        return false;
    }
    char name[96];
    std::snprintf(name, sizeof(name), "%ux%u_%s", tex.width, tex.height, tex.format.info->name);
    return std::strstr(name, filter) != nullptr;
}
} // namespace

NvnTextureBacking::NvnTextureBacking(Context& ctx) : ctx_(ctx), uploader_(TextureUploader::Create(ctx)) {
    audit_enabled_ = ::NvnVk::GetEnv("NVNVK_TEX_AUDIT") != nullptr;
    prewarm_enabled_ = !(::NvnVk::GetEnv("NVNVK_TEX_PREWARM") && ::NvnVk::GetEnv("NVNVK_TEX_PREWARM")[0] == '0');
    if (!uploader_) {
        NVNVK_LOG_ERROR("NvnTextureBacking: the texture uploader could not be created: CPU-written textures will stay empty");
    }
}

NvnTextureBacking::~NvnTextureBacking() {
    ctx_.WaitIdle();
    {
        std::unique_lock lock{pw_mutex_};
        pw_stop_ = true;
        pw_cv_.notify_all();
    }
    if (pw_thread_.joinable()) {
        pw_thread_.join();
    }
    for (auto& [p, pw] : prewarm_) {
        if (pw->done && pw->track.range) {
            ReleaseRange(pw->track.range);
        }
    }
    prewarm_.clear();
    for (auto& pw : stale_) {
        if (pw->done && pw->track.range) {
            ReleaseRange(pw->track.range);
        }
    }
    stale_.clear();
    {
        std::scoped_lock lock{mutex_};
        textures_.clear();
        for (auto& [p, t] : pools_) {
            if (t.range && !t.finalized) {
                ReleaseRange(t.range);
            }
        }
        pools_.clear();
    }
}

NvnTextureBacking::PoolTrack NvnTextureBacking::BuildPoolTrack(const std::shared_ptr<MemoryPool>& pool) {
    PoolTrack t;
    t.pool = pool;
    // Only host-coherent imported pools can be written by the guest CPU and read by the GPU in place. The import must exist
    // before the range is armed (pinning a read-only mapping for write access would fail).
    if (pool->kind == MemoryPool::Kind::Imported && pool->host_ptr) {
        // The recompiled game's stores go through the page table (physical backing mapping), not the arena the tracker
        // protects: the page table's watch words route them to Core::Memory (the guest write registry hook).
        RangeOptions options;
        GuestMemory::WatchWords watch;
        {
            FirstUse::Scope fu{FirstUse::kTrackWatch};
            if (Mem().GetWatchWords(pool->guest_storage, pool->size, watch)) {
                options.watch = {watch.first_word, watch.stride, watch.bit};
            }
        }
        {
            FirstUse::Scope fu{FirstUse::kTrackRegister};
            t.range = WriteTracker::Instance().Register(pool->host_ptr, pool->size, options);
        }
        if (t.range) {
            // Writes the emulator makes through Core::Memory (HLE file reads into pool memory, kernel copies) do not fault on
            // the protected arena: the registry forwards them (and map/unmap of the arena) to the tracker.
            std::vector<std::pair<u64, u64>> backing;
            {
                FirstUse::Scope fu{FirstUse::kTrackRuns};
                Mem().BackingRuns(pool->guest_storage, pool->size, backing);
            }
            std::vector<PhysRun> runs;
            runs.reserve(backing.size());
            for (const auto& [addr, bytes] : backing) {
                runs.push_back({addr, bytes});
            }
            bool added;
            {
                FirstUse::Scope fu{FirstUse::kTrackRegistry};
                added = GuestWriteRegistry::Instance().Add(pool->guest_storage, pool->size, t.range, std::move(runs));
            }
            if (added) {
                t.source = std::make_shared<WriteTrackerSource>(t.range);
            } else {
                // A tracker that does not hear the emulator's own writes (file reads into the pool) would leave textures stale:
                // drop it and validate the pool by content instead.
                LogOnce("registry-add", "TextureBacking: the guest write registry could not take a pool range (see the error "
                                        "above): that pool is validated by content hashing instead of write tracking");
                ReleaseRange(t.range);
                t.range = 0;
            }
        }
        if (!t.source) {
            // Never silently stale: a pool the tracker refused (range table limit, overlap, metadata allocation, mapping check)
            // keeps its textures current by hashing the polled pages (HashPollSource: slower, always correct).
            LogOnce("pool-hash-fallback",
                    "TextureBacking: write tracking was refused for a pool (see the write tracker error above): the textures of "
                    "such pools are kept up to date by content hashing instead (slower, correct); counted in the report as "
                    "'pools hashed'");
            t.source = std::make_shared<HashPollSource>(static_cast<const unsigned char*>(pool->host_ptr), pool->size);
            pools_hashed_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return t;
}

NvnTextureBacking::PoolTrack* NvnTextureBacking::GetPoolTrack(const std::shared_ptr<MemoryPool>& pool) {
    auto it = pools_.find(pool.get());
    if (it != pools_.end()) {
        if (it->second.pool.lock() == pool) {
            return &it->second;
        }
        // A new pool object at the address of a dead one.
        if (it->second.range && !it->second.finalized) {
            ReleaseRange(it->second.range);
        }
        pools_.erase(it);
    }
    FirstUse::Scope fu_track{FirstUse::kTexTrack};
    PoolTrack t;
    if (const auto pw = TakePrewarm(pool.get())) {
        if (pw->track.pool.lock() == pool) {
            t = std::move(pw->track); // registered in the background since the first texture of the pool was created
        } else {
            if (pw->track.range) {
                ReleaseRange(pw->track.range); // a dead pool's registration at the same address
            }
            t = BuildPoolTrack(pool);
        }
    } else {
        t = BuildPoolTrack(pool);
    }
    return &pools_.emplace(pool.get(), std::move(t)).first->second;
}

// ---- background pool registration (NVNVK_TEX_PREWARM=0 turns it off) ---------------------------------------------------------
// The write-tracker registration of a texture pool (guest watch words, mprotect over the whole range, backing runs, registry) takes
// 5-70 ms for the big pools the game streams textures into while walking. It used to happen on the replay thread at the first draw
// that sampled a texture of the pool, so the guest waited for the replay's fence for that long. The registration does not depend on
// any GPU state: it starts on a worker thread when the first texture of an imported pool is created (the pool import exists then),
// and the first EnsureUpToDate of a texture of the pool takes the result (waiting only if the worker is not done yet).

void NvnTextureBacking::OnTextureCreate(Texture& tex) {
    if (!prewarm_enabled_ || !tex.pool || tex.pool->kind != MemoryPool::Kind::Imported || !tex.pool->host_ptr) {
        return;
    }
    const std::shared_ptr<MemoryPool>& pool = tex.pool;
    std::scoped_lock lock{pw_mutex_};
    if (pw_stop_) {
        return;
    }
    auto& seen = pw_seen_[pool.get()];
    if (seen.lock() == pool) {
        return; // already prepared / claimed
    }
    seen = pool;
    if (auto old = prewarm_.find(pool.get()); old != prewarm_.end()) {
        // an unclaimed registration of a dead pool at this address: the worker finished or will finish it; claim + release it later
        stale_.push_back(std::move(old->second));
        prewarm_.erase(old);
    }
    auto pw = std::make_shared<Prewarm>();
    prewarm_.emplace(pool.get(), pw);
    pw_queue_.emplace_back(pool, pw);
    if (!pw_thread_.joinable()) {
        pw_thread_ = std::thread([this] { PrewarmLoop(); });
    }
    pw_cv_.notify_all();
}

void NvnTextureBacking::PrewarmLoop() {
    pthread_setname_np(pthread_self(), "NvnPrewarm");
    for (;;) {
        std::weak_ptr<MemoryPool> wp;
        std::shared_ptr<Prewarm> pw;
        {
            std::unique_lock lock{pw_mutex_};
            pw_cv_.wait(lock, [&] { return pw_stop_ || !pw_queue_.empty(); });
            if (pw_queue_.empty()) {
                return; // stop requested
            }
            wp = std::move(pw_queue_.front().first);
            pw = std::move(pw_queue_.front().second);
            pw_queue_.pop_front();
        }
        PoolTrack track;
        if (auto pool = wp.lock()) {
            track = BuildPoolTrack(pool);
        }
        std::scoped_lock lock{pw_mutex_};
        pw->track = std::move(track);
        pw->done = true;
        pw_cv_.notify_all();
    }
}

std::shared_ptr<NvnTextureBacking::Prewarm> NvnTextureBacking::TakePrewarm(const MemoryPool* pool) {
    std::unique_lock lock{pw_mutex_};
    auto it = prewarm_.find(pool);
    if (it == prewarm_.end()) {
        return nullptr;
    }
    std::shared_ptr<Prewarm> pw = it->second;
    pw_cv_.wait(lock, [&] { return pw->done; });
    prewarm_.erase(pool);
    return pw;
}

bool NvnTextureBacking::EnsureUpToDate(Texture& tex, VkCommandBuffer cmd, ResourceScope& scope, VkImageLayout final_layout) {
    std::scoped_lock lock{mutex_};
    if (!uploader_) {
        return false;
    }
    auto it = textures_.find(&tex);
    if (it == textures_.end() || it->second.state == Entry::State::Pending) {
        FirstUse::Scope fu_content{FirstUse::kTexContent};
        Entry e;
        e.gpu_written_early = it != textures_.end() && it->second.gpu_written_early;
        const std::shared_ptr<MemoryPool>& pool = tex.pool;
        if (!pool) {
            e.state = Entry::State::Unsupported;
        } else if (pool->kind == MemoryPool::Kind::DeviceLocal) {
            // CPU_NO_ACCESS pool: the CPU can never write texels, the GPU does (render targets).
            e.state = Entry::State::GpuOnly;
        } else if (pool->kind != MemoryPool::Kind::Imported) {
            LogOnce("pool-kind", std::string("TextureBacking: textures in ") +
                                     (pool->kind == MemoryPool::Kind::Mirrored ? "mirrored" : "guest-only") +
                                     " pools (not host-imported) cannot be tracked; their content is NOT maintained");
            e.state = Entry::State::Unsupported;
        } else {
            PoolTrack* pt = GetPoolTrack(pool);
            const DeviceTexFormat dev = ResolveDeviceFormat(ctx_, tex.params.format);
            TextureLayout::TextureParams lp;
            lp.target = tex.params.target;
            lp.format = tex.params.format;
            lp.flags = tex.params.flags;
            lp.width = tex.params.width;
            lp.height = tex.params.height;
            lp.depth = tex.params.depth;
            lp.levels = tex.params.levels;
            lp.samples = tex.params.samples;
            lp.stride = tex.params.stride;
            lp.packaged.present = tex.params.has_packaged_layout;
            std::copy(std::begin(tex.params.packaged_layout), std::end(tex.params.packaged_layout), lp.packaged.bytes.begin());
            ContentDesc d;
            d.layout = TextureLayout::ComputeLayout(lp);
            d.format = dev;
            if (!pt->source) {
                LogOnce("no-range", "TextureBacking: pool write tracking is unavailable (WriteTracker::Register failed); "
                                    "CPU-written texture content is NOT maintained");
                e.state = Entry::State::Unsupported;
            } else if (!d.layout.valid) {
                LogOnce(std::string("layout") + (d.layout.error ? d.layout.error : ""),
                        std::string("TextureBacking: invalid texture layout: ") + (d.layout.error ? d.layout.error : "?"));
                e.state = Entry::State::Unsupported;
            } else if (!dev.supported || dev.storage_image != tex.format.image) {
                LogOnce("fmt" + std::to_string(tex.params.format),
                        std::string("TextureBacking: format table mismatch for ") + (dev.fmt ? dev.fmt->name : "?") +
                            " (nvn format " + std::to_string(tex.params.format) +
                            "): the VkImage was created with a different format than texture/tex_format.cpp resolves; "
                            "the texture content is NOT maintained");
                e.state = Entry::State::Unsupported;
            } else {
                d.image = tex.image;
                d.image_type = tex.is_3d ? VK_IMAGE_TYPE_3D
                                         : (tex.params.target == TextureLayout::kTarget1D ||
                                                    tex.params.target == TextureLayout::kTarget1DArray
                                                ? VK_IMAGE_TYPE_1D
                                                : VK_IMAGE_TYPE_2D);
                d.image_usage = tex.usage;
                // Texture::Init creates images without MUTABLE_FORMAT (except sRGB siblings, with a 2-entry format list), so
                // no uint storage views can exist: the buffer + vkCmdCopyBufferToImage path is used (about 40% slower than
                // the direct storage-image path, see notes). Creating images with dev.create_flags/usage and the uint view in
                // the format list (texture/tex_format.h) enables the direct path: set image_flags accordingly then.
                d.image_flags = 0;
                d.width = tex.width;
                d.height = tex.height;
                d.depth = tex.depth_or_1;
                d.storage_address = pool->base_address + static_cast<u64>(tex.pool_offset);
                d.storage_buffer = pool->buffer;
                d.storage_buffer_offset = static_cast<u64>(tex.pool_offset);
                d.dirty = pt->source;
                d.dirty_base = static_cast<u64>(tex.pool_offset);
                e.content = TextureContent::Create(*uploader_, std::move(d));
                if (TraceTex(tex)) {
                    NVNVK_LOG_INFO("TEX TRACE %p %ux%u %s: content created (pool %p offset 0x%llx size 0x%llx, gpu_written_early %d)",
                                   static_cast<const void*>(&tex), tex.width, tex.height, tex.format.info->name, static_cast<const void*>(pool.get()),
                                   static_cast<unsigned long long>(tex.pool_offset),
                                   static_cast<unsigned long long>(e.content ? e.content->desc().layout.size : 0), e.gpu_written_early);
                }
                e.state = e.content ? Entry::State::Tracked : Entry::State::Unsupported;
                if (e.content && e.gpu_written_early) {
                    e.content->MarkGpuWritten();
                }
            }
        }
        it = textures_.insert_or_assign(&tex, std::move(e)).first;
    }
    Entry& e = it->second;
    if (e.content && e.content->desc().image != tex.image) {
        NVNVK_LOG_ERROR("TEX AUDIT: texture %p %ux%u %s uses the content state of ANOTHER image (content image %p, texture image %p, "
                        "content storage 0x%llx, texture pool offset 0x%llx): stale entry keyed by a recycled Texture address",
                        static_cast<const void*>(&tex), tex.width, tex.height, tex.format.info->name,
                        reinterpret_cast<const void*>(e.content->desc().image), reinterpret_cast<const void*>(tex.image),
                        static_cast<unsigned long long>(e.content->desc().storage_address),
                        static_cast<unsigned long long>(tex.pool_offset));
    }
    if (e.state != Entry::State::Tracked || !e.content) {
        return e.state != Entry::State::Unsupported;
    }
    const bool was_gpu_auth = e.content->GpuAuthoritative();
    const VkImageLayout layout_before = tex.layout;
    TextureContent::Result r;
    {
        FirstUse::Scope fu_up{FirstUse::kTexUpload};
        r = e.content->EnsureUpToDate(cmd, scope, tex.layout, final_layout);
    }
    if (tex.layout != layout_before) {
        BumpLayoutEpoch();
    }
    if (TraceTex(tex) && (r != TextureContent::Result::UpToDate || was_gpu_auth)) {
        const auto st = e.content->GetStats();
        NVNVK_LOG_INFO("TEX TRACE %p %ux%u: EnsureUpToDate -> %s (gpu-authoritative %d) uploads %llu full %llu partial %llu gobs %llu pool+0x%llx",
                       static_cast<const void*>(&tex), tex.width, tex.height,
                       r == TextureContent::Result::Uploaded ? "Uploaded" : r == TextureContent::Result::Failed ? "FAILED" : "UpToDate", was_gpu_auth,
                       static_cast<unsigned long long>(st.uploads), static_cast<unsigned long long>(st.full_surface_uploads),
                       static_cast<unsigned long long>(st.partial_surface_uploads), static_cast<unsigned long long>(st.gobs_converted),
                       static_cast<unsigned long long>(tex.pool_offset));
    }
    if (audit_enabled_) {
        if (r == TextureContent::Result::Uploaded) {
            ++e.audit_uploads;
            e.audit_last_upload_ms = AuditNowMs();
            e.audit_wt_at_upload = WriteTracker::Instance().GetStats();
            e.audit_wt_seq_at_upload = WriteTracker::Instance().CurrentSequence();
        }
        AuditStamp(tex, e);
    }
    return r != TextureContent::Result::Failed;
}

u64 NvnTextureBacking::HashGuest(const u8* p, u64 n) {
    u64 h = 0x9E3779B97F4A7C15ull ^ n;
    const u64 words = n / 8;
    for (u64 i = 0; i < words; ++i) {
        u64 w;
        std::memcpy(&w, p + i * 8, 8);
        h = (h ^ w) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    for (u64 i = words * 8; i < n; ++i) {
        h = (h ^ p[i]) * 0x100000001B3ull;
    }
    return h;
}

void NvnTextureBacking::AuditStamp(Texture& tex, Entry& e) {
    e.audit_valid = false;
    if (!e.content || e.content->GpuAuthoritative() || e.content->NeedsWork() || !tex.pool || !tex.pool->host_ptr) {
        return;
    }
    e.audit_hash = HashGuest(tex.pool->host_ptr + tex.pool_offset, e.content->desc().layout.size);
    e.audit_valid = true;
}

void NvnTextureBacking::AuditCoherence() {
    if (!audit_enabled_) {
        return;
    }
    std::scoped_lock submit_lock{ctx_.submit_mutex}; // lock order of the draw path: submit_mutex, then mutex_
    std::scoped_lock lock{mutex_};
    constexpr u64 kBudgetBytes = 48ull << 20; // hashed per present
    u64 spent = 0;
    // resume after the texture checked last (unordered_map order is stable between insertions; good enough for a rotation)
    auto it = textures_.begin();
    if (audit_cursor_) {
        it = textures_.find(audit_cursor_);
        it = it == textures_.end() ? textures_.begin() : std::next(it);
    }
    for (std::size_t n = 0; n < textures_.size() && spent < kBudgetBytes; ++n, ++it) {
        if (it == textures_.end()) {
            it = textures_.begin();
        }
        audit_cursor_ = it->first;
        Entry& e = it->second;
        Texture& tex = const_cast<Texture&>(*it->first);
        if (e.state == Entry::State::Tracked && e.content && e.content->GpuAuthoritative() && tex.pool && tex.pool->host_ptr) {
            // GPU owns the image; a later CPU write into its guest memory is ignored by design (until FlushTexels)
            const u64 size = e.content->desc().layout.size;
            spent += size;
            const u64 h = HashGuest(tex.pool->host_ptr + tex.pool_offset, size);
            if (e.audit_gpu_valid && h != e.audit_gpu_hash) {
                static std::atomic<u32> logged{0};
                if (logged.fetch_add(1) < 100) {
                    NVNVK_LOG_ERROR("TEX AUDIT: CPU wrote guest memory 0x%llx+0x%llx of the GPU-authoritative texture %s %ux%u "
                                    "levels %u layers %u: the GPU image ignores it",
                                    static_cast<unsigned long long>(tex.pool->guest_storage + tex.pool_offset),
                                    static_cast<unsigned long long>(size), tex.format.info->name, tex.width, tex.height, tex.levels,
                                    tex.layers);
                }
            }
            e.audit_gpu_hash = h;
            e.audit_gpu_valid = true;
            continue;
        }
        if (e.state != Entry::State::Tracked || !e.content || !e.audit_valid || e.content->GpuAuthoritative() ||
            !tex.pool || !tex.pool->host_ptr) {
            continue;
        }
        if (e.content->NeedsWork()) {
            e.audit_valid = false; // the tracker knows: the next upload re-stamps
            continue;
        }
        const u64 size = e.content->desc().layout.size;
        spent += size;
        ++audit_checked_;
        const u64 h = HashGuest(tex.pool->host_ptr + tex.pool_offset, size);
        if (h != e.audit_hash) {
            // data lands before the tracker is told: give an in-flight report a moment before calling it lost
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        if (h != e.audit_hash && !e.content->NeedsWork()) {
            ++audit_stale_;
            NVNVK_LOG_ERROR("TEX AUDIT: STALE texture %s %ux%u levels %u layers %u: guest memory 0x%llx+0x%llx changed since its "
                            "last upload and the write tracker never reported it (%llu stale so far, %llu checks)",
                            tex.format.info->name, tex.width, tex.height, tex.levels, tex.layers,
                            static_cast<unsigned long long>(tex.pool->guest_storage + tex.pool_offset),
                            static_cast<unsigned long long>(size), static_cast<unsigned long long>(audit_stale_),
                            static_cast<unsigned long long>(audit_checked_));
            e.audit_hash = h; // report each change once
        }
    }
    AuditContent();
}

void NvnTextureBacking::AuditNoteSampled(Texture& tex) {
    std::scoped_lock lock{mutex_};
    if (const auto it = textures_.find(&tex); it != textures_.end()) {
        it->second.audit_sampled = true;
    }
}

void NvnTextureBacking::AuditContent() {
    // Caller holds submit_mutex and mutex_. Compares the image of every texture sampled since its last audit with a fresh CPU
    // de-swizzle of the pool memory; only textures the tracker calls clean are compared (a pending upload is not a loss).
    constexpr u64 kBudgetBytes = 8ull << 20; // read back + compared per present
    static const u64 kMinIntervalMs = [] {   // per texture; NVNVK_TEX_AUDIT_MS overrides
        const char* v = ::NvnVk::GetEnv("NVNVK_TEX_AUDIT_MS");
        return v ? static_cast<u64>(std::strtoull(v, nullptr, 10)) : 500ull;
    }();
    static const u64 kMinBytes = [] {        // NVNVK_TEX_AUDIT_MIN_KB: skip small textures (each audit is a synchronous GPU read-back)
        const char* v = ::NvnVk::GetEnv("NVNVK_TEX_AUDIT_MIN_KB");
        return v ? static_cast<u64>(std::strtoull(v, nullptr, 10)) << 10 : 0ull;
    }();
    u64 spent = 0;
    const u64 now = AuditNowMs();
    for (auto& [tp, e] : textures_) {
        if (spent >= kBudgetBytes) {
            break;
        }
        Texture& tex = const_cast<Texture&>(*tp);
        if (!e.audit_sampled || e.state != Entry::State::Tracked || !e.content || e.content->GpuAuthoritative() || !tex.pool ||
            !tex.pool->host_ptr || now - e.audit_last_ms < kMinIntervalMs) {
            continue;
        }
        if (e.content->desc().layout.size < kMinBytes) {
            continue;
        }
        if (e.content->NeedsWork()) {
            ++audit_pending_;
            continue; // the tracker knows about it; compared after the next upload
        }
        e.audit_sampled = false;
        e.audit_last_ms = now;
        std::vector<TextureContent::AuditMismatch> mm;
        u64 compared = 0;
        const u8* storage = tex.pool->host_ptr + tex.pool_offset;
        auto result = e.content->AuditAgainstPool(tex.layout, storage, mm, compared);
        spent += compared;
        ++e.audit_runs;
        ++audit_content_checks_;
        if (audit_content_checks_ % 100 == 0) {
            NVNVK_LOG_INFO("TEX AUDIT: %llu content checks (image vs fresh CPU de-swizzle), %llu stale, %llu deferred (tracker had work)",
                           static_cast<unsigned long long>(audit_content_checks_),
                           static_cast<unsigned long long>(audit_content_stale_), static_cast<unsigned long long>(audit_pending_));
        }
        if (result == TextureContent::AuditResult::Mismatch) {
            // a write may be in flight (data lands before the tracker hears about it): look again after a moment
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            if (e.content->NeedsWork()) {
                ++audit_pending_;
                continue;
            }
            result = e.content->AuditAgainstPool(tex.layout, storage, mm, compared);
            spent += compared;
        }
        if (result != TextureContent::AuditResult::Mismatch) {
            continue;
        }
        if (e.content->NeedsWork()) {
            ++audit_pending_;
            continue;
        }
        ++audit_content_stale_;
        const WriteTrackerStats ws = WriteTracker::Instance().GetStats();
        const u64 seq = WriteTracker::Instance().CurrentSequence();
        for (const auto& m : mm) {
            NVNVK_LOG_ERROR(
                "TEX AUDIT: CONTENT MISMATCH texture %p %s %ux%u levels %u layers %u pool %p guest 0x%llx+0x%llx (pool offset 0x%llx): "
                "level %u layer %u: %llu bytes differ (%llu are 0 on the GPU while the pool has data), blocks x %u..%u y %u..%u z %u..%u, "
                "first at linear byte %llu gpu 0x%02x cpu 0x%02x | tracker says clean; uploads %llu, last upload %llu ms ago, tracker seq "
                "at upload %llu now %llu, faults %llu->%llu host_opens %llu->%llu mark_dirty %llu->%llu hot_demotions %llu->%llu hot_pages %llu, "
                "%llu stale so far (%llu checks, %llu pending)",
                static_cast<const void*>(tp), tex.format.info->name, tex.width, tex.height, tex.levels, tex.layers,
                static_cast<const void*>(tex.pool.get()),
                static_cast<unsigned long long>(tex.pool->guest_storage + tex.pool_offset),
                static_cast<unsigned long long>(e.content->desc().layout.size), static_cast<unsigned long long>(tex.pool_offset),
                m.level, m.layer, static_cast<unsigned long long>(m.bytes_differ),
                static_cast<unsigned long long>(m.gpu_zero_cpu_data), m.x0, m.x1, m.y0, m.y1, m.z0, m.z1,
                static_cast<unsigned long long>(m.first_offset), m.first_gpu, m.first_cpu,
                static_cast<unsigned long long>(e.audit_uploads),
                static_cast<unsigned long long>(now - e.audit_last_upload_ms),
                static_cast<unsigned long long>(e.audit_wt_seq_at_upload), static_cast<unsigned long long>(seq),
                static_cast<unsigned long long>(e.audit_wt_at_upload.faults), static_cast<unsigned long long>(ws.faults),
                static_cast<unsigned long long>(e.audit_wt_at_upload.host_opens), static_cast<unsigned long long>(ws.host_opens),
                static_cast<unsigned long long>(e.audit_wt_at_upload.mark_dirty_pages),
                static_cast<unsigned long long>(ws.mark_dirty_pages),
                static_cast<unsigned long long>(e.audit_wt_at_upload.hot_demotions), static_cast<unsigned long long>(ws.hot_demotions),
                static_cast<unsigned long long>(ws.hot_pages), static_cast<unsigned long long>(audit_content_stale_),
                static_cast<unsigned long long>(audit_content_checks_), static_cast<unsigned long long>(audit_pending_));
        }
    }
}

bool NvnTextureBacking::NeedsUpdate(Texture& tex) {
    std::scoped_lock lock{mutex_};
    if (!uploader_) {
        return false;
    }
    Entry* entry = nullptr;
    if (ReplayOptOn(kOptTexHint) && tex.backing_hint) {
        entry = static_cast<Entry*>(tex.backing_hint); // node address of textures_ remembered by an earlier call (cleared at finalize)
    } else if (const auto it = textures_.find(&tex); it != textures_.end()) {
        entry = &it->second;
        if (ReplayOptOn(kOptTexHint)) {
            tex.backing_hint = entry;
        }
    }
    if (!entry || entry->state == Entry::State::Pending) {
        // Not classified yet: only CPU_NO_ACCESS (render target) pools are known to hold no CPU-written texels.
        return !(tex.pool && tex.pool->kind == MemoryPool::Kind::DeviceLocal);
    }
    if (entry->state != Entry::State::Tracked || !entry->content) {
        return false;
    }
    return entry->content->NeedsWork();
}

void NvnTextureBacking::MarkGpuWritten(Texture& tex) {
    std::scoped_lock lock{mutex_};
    auto it = textures_.find(&tex);
    if (it == textures_.end()) {
        Entry e; // content not created yet: remember that the GPU owns the texels from the start
        e.gpu_written_early = true;
        textures_.emplace(&tex, std::move(e));
        if (TraceTex(tex)) {
            NVNVK_LOG_INFO("TEX TRACE %p %ux%u: MarkGpuWritten before any use (entry created, GPU owns the texels from the start)",
                           static_cast<const void*>(&tex), tex.width, tex.height);
        }
        return;
    }
    if (TraceTex(tex) && (!it->second.content || !it->second.content->GpuAuthoritative())) {
        NVNVK_LOG_INFO("TEX TRACE %p %ux%u: MarkGpuWritten (entry %s, content %s, was gpu-authoritative %d)", static_cast<const void*>(&tex),
                       tex.width, tex.height, "exists", it->second.content ? "yes" : "no",
                       it->second.content ? it->second.content->GpuAuthoritative() : -1);
    }
    it->second.gpu_written_early = true;
    if (it->second.content) {
        it->second.content->MarkGpuWritten();
    }
}

void NvnTextureBacking::OnTextureFinalize(Texture& tex) {
    std::unique_ptr<TextureContent> content;
    {
        std::scoped_lock lock{mutex_};
        auto it = textures_.find(&tex);
        if (it == textures_.end()) {
            return;
        }
        if (TraceTex(tex)) {
            NVNVK_LOG_INFO("TEX TRACE %p %ux%u: texture destroyed (content %s)", static_cast<const void*>(&tex), tex.width, tex.height,
                           it->second.content ? "released" : "none");
        }
        content = std::move(it->second.content);
        tex.backing_hint = nullptr;
        textures_.erase(it);
    }
    if (content) {
        content->Destroy();
    }
}

void NvnTextureBacking::OnPoolFinalize(MemoryPool& pool) {
    {
        // a background registration that was never claimed by a draw: wait for the worker, then drop the range before the guest
        // releases the storage
        std::unique_lock lock{pw_mutex_};
        pw_seen_.erase(&pool);
        if (auto it = prewarm_.find(&pool); it != prewarm_.end()) {
            std::shared_ptr<Prewarm> pw = it->second;
            pw_cv_.wait(lock, [&] { return pw->done; });
            prewarm_.erase(&pool);
            lock.unlock();
            if (pw->track.range) {
                ReleaseRange(pw->track.range);
            }
        }
    }
    std::scoped_lock lock{mutex_};
    auto it = pools_.find(&pool);
    if (it == pools_.end()) {
        return;
    }
    if (it->second.range && !it->second.finalized) {
        ReleaseRange(it->second.range);
    }
    it->second.finalized = true;
    it->second.range = 0;
    // Textures of this pool keep their image contents; they are never polled again.
    for (auto& [t, e] : textures_) {
        if (e.content && e.content->desc().dirty == it->second.source) {
            e.content->MarkGpuWritten();
            e.state = Entry::State::PoolGone;
        }
    }
}

bool NvnTextureBacking::UploadFromPool(Context&, Texture& texture, const Guest::TextureViewData*, const Nvn::CopyRegion*) {
    std::scoped_lock lock{mutex_};
    auto it = textures_.find(&texture);
    if (TraceTex(texture)) {
        NVNVK_LOG_INFO("TEX TRACE %p %ux%u: nvnTextureFlushTexels (entry %s, content %s)", static_cast<const void*>(&texture), texture.width,
                       texture.height, it == textures_.end() ? "missing" : "exists",
                       it != textures_.end() && it->second.content ? "yes" : "no");
    }
    if (it != textures_.end()) {
        // The game says the CPU wrote texels: from now on the pool memory is authoritative again, also for a texture whose content
        // object is created later (an earlier GPU write mark must not make that content GPU-authoritative and ignore the CPU texels).
        it->second.gpu_written_early = false;
    }
    if (it == textures_.end() || !it->second.content) {
        return true; // not created yet: the first EnsureUpToDate uploads everything
    }
    // The region/view only narrow what changed; the tracker has the exact pages already, so conservatively flag the texture.
    it->second.content->MarkCpuWritten();
    return true;
}

bool NvnTextureBacking::DownloadToPool(Context&, Texture& texture, const Guest::TextureViewData*, const Nvn::CopyRegion*) {
    std::scoped_lock lock{mutex_};
    auto it = textures_.find(&texture);
    if (it == textures_.end() || !it->second.content) {
        LogOnce("download-untracked", "TextureBacking: nvnTextureInvalidateTexels on a texture without tracked content");
        return false;
    }
    return it->second.content->DownloadToPool(texture.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

NvnTextureBacking::Stats NvnTextureBacking::GetStats() {
    std::scoped_lock lock{mutex_};
    Stats s;
    s.textures_tracked = textures_.size();
    s.pools_tracked = pools_.size();
    s.pools_hashed = pools_hashed_;
    for (auto& [t, e] : textures_) {
        if (e.state == Entry::State::Unsupported) ++s.unsupported_textures;
        if (e.content) {
            const auto c = e.content->GetStats();
            s.content.ensure_calls += c.ensure_calls;
            s.content.uploads += c.uploads;
            s.content.surfaces_uploaded += c.surfaces_uploaded;
            s.content.gobs_converted += c.gobs_converted;
            s.content.bytes_converted += c.bytes_converted;
            s.content.full_surface_uploads += c.full_surface_uploads;
            s.content.partial_surface_uploads += c.partial_surface_uploads;
            s.content.skipped_gpu_authoritative += c.skipped_gpu_authoritative;
        }
    }
    return s;
}

std::string NvnTextureBacking::DiagReport() {
    std::string out;
    char buf[512];
    std::unique_lock lock{mutex_, std::try_to_lock};
    if (!lock.owns_lock()) {
        out = "backing mutex: HELD by another thread (a texture update/upload is in progress or stuck)\n";
    } else {
        std::array<u64, 5> by_state{};
        u64 pending_work = 0, gpu_authoritative = 0;
        for (const auto& [t, e] : textures_) {
            ++by_state[static_cast<std::size_t>(e.state)];
            if (e.content) {
                pending_work += e.content->NeedsWork() ? 1 : 0;
                gpu_authoritative += e.content->GpuAuthoritative() ? 1 : 0;
            }
        }
        std::snprintf(buf, sizeof(buf),
                      "backing mutex free; %zu textures (pending %llu, tracked %llu, gpu-only %llu, unsupported %llu, pool gone %llu), "
                      "%zu pools; %llu textures have CPU-written pages waiting for upload, %llu are GPU-authoritative\n",
                      textures_.size(), static_cast<unsigned long long>(by_state[0]), static_cast<unsigned long long>(by_state[1]),
                      static_cast<unsigned long long>(by_state[2]), static_cast<unsigned long long>(by_state[3]),
                      static_cast<unsigned long long>(by_state[4]), pools_.size(), static_cast<unsigned long long>(pending_work),
                      static_cast<unsigned long long>(gpu_authoritative));
        out = buf;
    }
    if (uploader_) {
        const auto u = uploader_->GetStats();
        std::snprintf(buf, sizeof(buf), "upload staging: %llu buffers created, %.1f MiB in use\n",
                      static_cast<unsigned long long>(u.staging_buffers_created), static_cast<double>(u.staging_bytes_in_use) / 1048576.0);
        out += buf;
    }
    return out;
}

bool NvnTextureBacking::SelfTestPick(u64& guest_addr, u64& size) {
    std::scoped_lock lock{mutex_};
    selftest_tex_ = nullptr;
    for (auto& [t, e] : textures_) {
        if (e.state != Entry::State::Tracked || !e.content || e.content->GpuAuthoritative() || !t->pool ||
            t->pool->kind != MemoryPool::Kind::Imported || e.content->NeedsWork()) {
            continue;
        }
        selftest_tex_ = t;
        guest_addr = t->pool->guest_storage + static_cast<u64>(t->pool_offset);
        size = e.content->desc().layout.size;
        return true;
    }
    return false;
}

bool NvnTextureBacking::SelfTestNeedsWork() {
    std::scoped_lock lock{mutex_};
    const auto it = textures_.find(selftest_tex_);
    return it != textures_.end() && it->second.content && it->second.content->NeedsWork();
}

} // namespace NvnVk::Tex
