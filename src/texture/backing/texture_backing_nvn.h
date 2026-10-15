// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Glue between the texture-content module (texture/*.h, independent of the NVN object model) and the NVN runtime
// objects (Texture, MemoryPool, TextureBacking plug-in point).
//
// Draw path contract
//   * `EnsureUpToDate(tex, cmd, scope, final_layout)` is called, while recording the replay under Context::submit_mutex and
//     outside a render pass, for every texture that a draw/compute/blit is about to *sample or read*. It updates
//     `tex.layout` and records the upload/de-swizzle of pages the game's CPU wrote. After the submit of `cmd` the caller
//     MUST call `scope.Release(ctx)`.
//   * Executor write paths call `MarkGpuWritten(tex)`: attachments of a render pass, clears, copy/blit/downsample
//     destinations, storage-image writes, nvnTextureWriteTexels. Such textures are never overwritten from CPU memory.
//     (If a path is forgotten, a texture whose pool pages were never written would be overwritten with zeros at its
//     first sampled use.)
//   * `OnPoolFinalize(pool)` MUST run in nvnMemoryPoolFinalize before the guest releases the storage; it stops write tracking
//     of that pool's memory (mprotect restored).
//   * `OnTextureFinalize(tex)` drops the texture's content state.
// The class also implements the TextureBacking interface (nvnTextureFlushTexels / nvnTextureInvalidateTexels): FlushTexels
// marks the texture CPU-written (uploaded lazily at the next use), InvalidateTexels downloads the image to the pool layout
// (synchronous, colour formats without emulation).

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "nvn_vk_objects.h"
#include "texture/texture_content.h"
#include "texture/write_tracker.h"

namespace NvnVk::Tex {

class NvnTextureBacking final : public NvnVk::TextureBacking {
public:
    explicit NvnTextureBacking(Context& ctx);
    ~NvnTextureBacking() override;

    // ---- TextureBacking (nvnTextureFlushTexels / InvalidateTexels) ---------------------------------------------------------
    bool UploadFromPool(Context& ctx, Texture& texture, const Guest::TextureViewData* view,
                        const Nvn::CopyRegion* region) override;
    bool DownloadToPool(Context& ctx, Texture& texture, const Guest::TextureViewData* view,
                        const Nvn::CopyRegion* region) override;

    // ---- draw path -------------------------------------------------------------------------------------------------------
    /// See the contract above. Returns false (logged once per texture) when the texture's content cannot be maintained (the
    /// image stays as it is).
    bool EnsureUpToDate(Texture& tex, VkCommandBuffer cmd, ResourceScope& scope,
                        VkImageLayout final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) override;
    bool NeedsUpdate(Texture& tex) override;
    void MarkGpuWritten(Texture& tex) override;
    void OnTextureFinalize(Texture& tex) override;
    void OnTextureCreate(Texture& tex) override;
    void OnPoolFinalize(MemoryPool& pool) override;
    void AuditCoherence() override;
    void AuditNoteSampled(Texture& tex) override;
    [[nodiscard]] bool AuditEnabled() const override { return audit_enabled_; }

    struct Stats {
        u64 textures_tracked{};
        u64 pools_tracked{};
        u64 pools_hashed{}; ///< pools validated by content hashing because the write tracker refused them
        u64 unsupported_textures{};
        TextureContent::Stats content{}; ///< summed over live textures
    };
    [[nodiscard]] Stats GetStats();
    /// Watchdog (nvn_vk_watchdog.h): table sizes by state, staging buffers, whether the backing lock is held. Never blocks on mutex_.
    [[nodiscard]] std::string DiagReport();

    /// Debug aids of the host-write self-test (nvn_native.cpp, NVNVK_HOST_WRITE_SELFTEST): pick a live, CPU-written, clean
    /// (nothing to upload) texture and report where its storage is in guest memory / whether the tracker has work for it now.
    [[nodiscard]] bool SelfTestPick(u64& guest_addr, u64& size);
    [[nodiscard]] bool SelfTestNeedsWork();

private:
    struct PoolTrack {
        std::weak_ptr<MemoryPool> pool;
        WriteTracker::RangeId range{};
        std::shared_ptr<DirtySource> source;
        bool finalized{};
    };
    struct Entry {
        std::unique_ptr<TextureContent> content; ///< null unless Tracked / PoolGone
        enum class State { Pending, Tracked, GpuOnly, Unsupported, PoolGone } state{State::Pending};
        bool gpu_written_early{}; ///< MarkGpuWritten arrived before the content object existed
        u64 audit_hash{};         ///< NVNVK_TEX_AUDIT: hash of the guest bytes right after the last upload
        bool audit_valid{};
        u64 audit_gpu_hash{};     ///< NVNVK_TEX_AUDIT: GPU-authoritative texture: hash at first sight (a change = CPU write the GPU copy ignores)
        bool audit_gpu_valid{};
        // NVNVK_TEX_AUDIT content audit (image vs fresh CPU de-swizzle of the pool memory)
        bool audit_sampled{};     ///< sampled by a draw since the last audit of this texture
        u64 audit_last_ms{};      ///< steady-clock ms of the last content audit
        u64 audit_uploads{};      ///< EnsureUpToDate calls that uploaded (this texture)
        u64 audit_last_upload_ms{};
        WriteTrackerStats audit_wt_at_upload{}; ///< tracker counters when the last upload was recorded
        u64 audit_wt_seq_at_upload{};
        u64 audit_runs{};         ///< content audits done
    };
    /// Registers the pool with the write tracker / guest write registry (no lock of the backing needed).
    PoolTrack BuildPoolTrack(const std::shared_ptr<MemoryPool>& pool);
    PoolTrack* GetPoolTrack(const std::shared_ptr<MemoryPool>& pool);

    /// Background registration of a pool (see OnTextureCreate).
    struct Prewarm {
        PoolTrack track;
        bool done{false}; ///< guarded by pw_mutex_
    };
    void PrewarmLoop();
    std::shared_ptr<Prewarm> TakePrewarm(const MemoryPool* pool);
    bool prewarm_enabled_{true};
    std::mutex pw_mutex_; ///< lock order: mutex_, then pw_mutex_ (the worker only takes pw_mutex_)
    std::condition_variable pw_cv_;
    std::unordered_map<const MemoryPool*, std::weak_ptr<MemoryPool>> pw_seen_; ///< pools that were queued for a background registration
    std::unordered_map<const MemoryPool*, std::shared_ptr<Prewarm>> prewarm_;  ///< queued/finished, not yet claimed by a draw
    std::vector<std::shared_ptr<Prewarm>> stale_;
    std::deque<std::pair<std::weak_ptr<MemoryPool>, std::shared_ptr<Prewarm>>> pw_queue_;
    std::thread pw_thread_;
    bool pw_stop_{false};

    Context& ctx_;
    std::unique_ptr<TextureUploader> uploader_;
    std::mutex mutex_;
    std::unordered_map<const MemoryPool*, PoolTrack> pools_;
    std::atomic<u64> pools_hashed_{0};
    std::unordered_map<const Texture*, Entry> textures_;
    const Texture* selftest_tex_{nullptr};
    bool audit_enabled_{false};
    const Texture* audit_cursor_{nullptr};
    u64 audit_stale_{0};
    u64 audit_checked_{0};
    [[nodiscard]] static u64 HashGuest(const u8* p, u64 n);
    void AuditStamp(Texture& tex, Entry& e);
    void AuditContent();
    u64 audit_content_checks_{0};
    u64 audit_content_stale_{0};
    u64 audit_pending_{0};
};

} // namespace NvnVk::Tex
