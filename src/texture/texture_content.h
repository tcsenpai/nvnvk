// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Texture content: keeps the VkImage of one NVN texture in sync with the texels the game's CPU wrote into the
// texture's storage in the memory pool (Tegra block-linear or pitch-linear layout).
//
//   * The pool memory is the source of truth for CPU-written textures, the image for textures the GPU renders to.
//   * `EnsureUpToDate(cmd, ...)` (called by the draw path right before a texture is sampled) polls the write tracker for
//     the pages of every (level, layer) surface of the texture, converts only the dirty GOB ranges on the GPU
//     (block-linear -> image, direct storage-image writes when the image allows it, otherwise through a device-local
//     staging buffer and vkCmdCopyBufferToImage) and leaves the image in `final_layout`.
//   * A texture the GPU writes (render target, clear, copy destination, ...) is flagged `MarkGpuWritten()` by the
//     executor and is then never overwritten from CPU memory until the game announces CPU writes with
//     nvnTextureFlushTexels (`MarkCpuWritten()`).
//   * Several textures aliasing the same pool memory (placed resources) each have their own cursors into the tracker and
//     therefore see the same writes independently.
//
// Everything Vulkan-side is recorded into the caller's command buffer; staging buffers and descriptor sets are handed to
// the caller's ResourceScope, which must be Release()d after the command buffer was submitted.

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

#include "texture_layout.h"
#include "texture/astc_decoder.h"
#include "texture/block_linear_gpu.h"
#include "texture/depth_convert.h"
#include "texture/dirty_plan.h"
#include "texture/tex_format.h"
#include "texture/vk_util.h"

namespace NvnVk::Tex {

/// Where the "which pages did the CPU write" answers come from (WriteTracker range adapter in production, a fake in
/// tests). Offsets are relative to an arbitrary base chosen by the implementation (ContentDesc::dirty_base is relative
/// to the same base).
class DirtySource {
public:
    virtual ~DirtySource() = default;
    /// Dirty runs of [offset, offset+len) since `cursor` (updated). Runs relative to the same base as `offset`, clipped
    /// to the window. Returns the number of dirty pages (0 = clean). First call with cursor 0 reports everything dirty
    /// (unless the source knows the memory was never written).
    virtual size_t PollRuns(u64 offset, u64 len, u64& cursor, std::vector<DirtyRun>& runs) = 0;
    /// Software hint that [offset, offset+len) was written (nvnTextureFlushTexels...).
    virtual void MarkDirty(u64 offset, u64 len) = 0;
};

/// Process/device wide helpers shared by all textures: kernels and the staging buffer pool.
class TextureUploader {
public:
    static std::unique_ptr<TextureUploader> Create(Context& ctx);
    ~TextureUploader();

    [[nodiscard]] Context& ctx() { return ctx_; }
    [[nodiscard]] BlockLinearGpu& BlockLinear() { return *block_linear_; }
    /// ASTC decoder (created on first use; nullptr after a logged failure).
    [[nodiscard]] AstcDecoder* Astc();
    /// Depth/stencil word conversion kernel (created on first use; nullptr after a logged failure).
    [[nodiscard]] DepthConvert* Depth();

    struct Staging {
        VkBuffer buffer{};
        VkDeviceAddress address{}; ///< device address of the first byte of THIS allocation (buffer address + offset)
        u64 size{};
        u64 capacity{};
        u64 offset{};              ///< byte offset of the allocation inside `buffer` (Vulkan copies must add it to bufferOffset)
    };
    /// Device-local scratch of at least `size` bytes, returned to the pool when `scope` is released. Small requests are
    /// sub-allocated from big arena chunks (one vkAllocateMemory per 32 MiB instead of one per surface; NVNVK_STAGING_ARENA=0 = one
    /// pow2-sized dedicated buffer per request as before), the allocation address is 256-byte aligned.
    Staging AcquireStaging(u64 size, ResourceScope& scope);

    struct Stats {
        u64 staging_buffers_created{};
        u64 staging_bytes_in_use{};
        u64 staging_chunks_created{};
        u64 staging_suballocs{};
    };
    [[nodiscard]] Stats GetStats();

private:
    explicit TextureUploader(Context& c) : ctx_(c) {}
    struct PoolEntry {
        DeviceBuffer buf;
    };
    Context& ctx_;
    std::unique_ptr<BlockLinearGpu> block_linear_;
    std::unique_ptr<AstcDecoder> astc_;
    bool astc_tried_{};
    std::unique_ptr<DepthConvert> depth_;
    bool depth_tried_{};
    struct Chunk {
        DeviceBuffer buf;
        u64 used{};
        u32 live{};
    };
    std::mutex mutex_;
    std::vector<DeviceBuffer> free_;
    std::vector<std::unique_ptr<Chunk>> chunks_;
    Chunk* current_{};
    u64 created_{};
    u64 in_use_{};
    u64 chunks_created_{};
    u64 suballocs_{};
    bool arena_{true};
};

struct ContentDesc {
    VkImage image{};
    VkImageType image_type{VK_IMAGE_TYPE_2D};
    VkImageUsageFlags image_usage{}; ///< usage the VkImage was created with
    VkImageCreateFlags image_flags{}; ///< flags the VkImage was created with (MUTABLE_FORMAT etc. decide the direct path)
    u32 width{1}, height{1}, depth{1}; ///< level 0 in texels (depth: 3D images only)
    DeviceTexFormat format;
    TextureLayout::Layout layout;     ///< storage layout of the texture in pool memory (valid)
    VkDeviceAddress storage_address{}; ///< device address of the first byte of the texture storage
    VkBuffer storage_buffer{};          ///< buffer holding the texture storage (direct copies of pitch-linear data)
    VkDeviceSize storage_buffer_offset{}; ///< offset of the texture storage in that buffer
    std::shared_ptr<DirtySource> dirty;
    u64 dirty_base{};                   ///< offset of the texture storage inside the DirtySource's address space
};

class TextureContent {
public:
    /// Returns nullptr (after logging why) when the combination of format / layout / image is not supported.
    static std::unique_ptr<TextureContent> Create(TextureUploader& uploader, ContentDesc desc);
    ~TextureContent();

    enum class Result { UpToDate, Uploaded, Failed };
    /// Brings the image in line with the CPU-written pool memory. `layout` is the image's current layout (UNDEFINED
    /// for a fresh image) and is updated to the layout the image is in afterwards: `final_layout` when something was
    /// recorded, unchanged otherwise. Not recorded inside a render pass.
    Result EnsureUpToDate(VkCommandBuffer cmd, ResourceScope& scope, VkImageLayout& layout, VkImageLayout final_layout);

    /// Cheap peek: would EnsureUpToDate record work right now? (polls the tracker with copies of the cursors: nothing is consumed)
    [[nodiscard]] bool NeedsWork();

    /// The GPU wrote the image (attachment, clear, copy/blit destination, storage image, downsample...): from now on the
    /// image is authoritative and CPU memory contents are ignored. Cheap, thread safe.
    void MarkGpuWritten() { gpu_authoritative_.store(true, std::memory_order_release); }
    /// The game says the CPU wrote texels in the pool (nvnTextureFlushTexels): the next EnsureUpToDate uploads them,
    /// even over GPU-written contents. `byte_offset/len` relative to the texture storage (len 0 = everything).
    void MarkCpuWritten(u64 byte_offset = 0, u64 len = 0);
    [[nodiscard]] bool GpuAuthoritative() const { return gpu_authoritative_.load(std::memory_order_acquire); }

    /// The game is going to read the texels from the pool (nvnTextureInvalidateTexels): converts the image back to the pool
    /// layout (block-linear/pitch-linear), waits for completion with ctx.ImmediateSubmit. Colour formats without
    /// emulation only; everything else fails loudly and returns false.
    bool DownloadToPool(VkImageLayout& layout, VkImageLayout final_layout);

    /// NVNVK_TEX_AUDIT: one differing region between the image (read back) and a fresh CPU de-swizzle of the pool memory.
    struct AuditMismatch {
        u32 level{}, layer{};
        u64 bytes_differ{};
        u64 gpu_zero_cpu_data{}; ///< bytes the image holds as 0 while the pool has data (an update that never arrived)
        u32 x0{~0u}, y0{~0u}, z0{~0u}, x1{}, y1{}, z1{}; ///< bounding box (blocks, inclusive) of the differing bytes
        u64 first_offset{};      ///< linear byte offset of the first difference
        u8 first_gpu{}, first_cpu{};
    };
    enum class AuditResult { Skipped, Match, Mismatch, Failed };
    /// Reads the image back (ImmediateSubmit, synchronous) and compares every surface with a CPU de-swizzle of `storage`
    /// (host pointer of the texture storage). Only for colour formats without emulation; others are Skipped. `layout` is
    /// the image's current layout (restored). Never call while the tracker has work for the texture (it reports a
    /// pending upload, not a loss). `compared` receives the bytes compared.
    AuditResult AuditAgainstPool(VkImageLayout layout, const u8* storage, std::vector<AuditMismatch>& out, u64& compared);

    struct Stats {
        u64 ensure_calls{};
        u64 uploads{};          ///< EnsureUpToDate calls that recorded work
        u64 surfaces_uploaded{};
        u64 gobs_converted{};
        u64 bytes_converted{};  ///< swizzled bytes read
        u64 full_surface_uploads{};
        u64 partial_surface_uploads{};
        u64 skipped_gpu_authoritative{};
    };
    [[nodiscard]] Stats GetStats() const;

    [[nodiscard]] const ContentDesc& desc() const { return desc_; }

    /// Releases the cached image views. The image itself belongs to the caller. Views are destroyed with
    /// Context::DeferDestroy.
    void Destroy();

private:
    TextureContent(TextureUploader& u, ContentDesc d) : uploader_(u), ctx_(u.ctx()), desc_(std::move(d)) {}
    bool Init();

    struct Surface {
        u32 level, layer;
        u64 offset;  ///< from the texture storage start
        u64 size;
        u64 cursor{};
    };
    void Transition(VkCommandBuffer cmd, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 dst_stage,
                    VkAccessFlags2 dst_access);
    [[nodiscard]] BlockLinearSurface BlSurface(u32 level) const;
    VkImageView StorageView(u32 level, u32 layer, VkFormat view_format);
    bool UploadDepth(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const BlockLinearSurface& surf,
                     const std::vector<GobRange>& plan);
    bool UploadAstc(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const BlockLinearSurface& surf,
                    const std::vector<GobRange>& plan);
    bool UploadSurface(VkCommandBuffer cmd, ResourceScope& scope, Surface& s, const std::vector<DirtyRun>& runs,
                       bool full);

    TextureUploader& uploader_;
    Context& ctx_;
    ContentDesc desc_;
    std::vector<Surface> surfaces_;
    bool direct_image_{};     ///< block-linear -> storage image write is possible
    bool uploaded_once_{};
    std::atomic<bool> gpu_authoritative_{false};
    std::mutex mutex_;        ///< guards views_
    std::mutex update_mutex_; ///< serializes EnsureUpToDate/DownloadToPool
    std::vector<std::pair<u64, VkImageView>> views_;
    Stats stats_{};
};

} // namespace NvnVk::Tex
