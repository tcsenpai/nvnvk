// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Host-side NVN runtime objects. Each one is created by the matching nvn*Initialize call and found again by the
// guest address of its opaque NVN struct (see nvn_vk_runtime.h). Objects are shared_ptr-owned: recorded commands
// keep the objects they reference alive, and Vulkan resources are released through Context::DeferDestroy so a
// Finalize racing with in-flight GPU work is safe.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>

#include "texture_layout.h"

#include "catalog/nvn_types.h"
#include "nvn_vk_atomic_ref.h"
#include "nvn_vk_context.h"
#include "nvn_vk_formats.h"
#include "nvn_vk_guest_structs.h"
#include "nvn_vk_guest_wait.h"
#include "nvn_vk_pacing.h"
#include "nvn_vk_telemetry.h"

namespace NvnVk {

// =====================================================================================================
// MemoryPool / Buffer
// =====================================================================================================

/// An NVN memory pool. GPU virtual addresses (NVNbufferAddress) are Vulkan device addresses of the pool's
/// VkBuffer, so `address = pool.base_address + offset` arithmetic done by the game works unchanged.
class MemoryPool : public std::enable_shared_from_this<MemoryPool> {
public:
    enum class Kind {
        GuestOnly,   ///< GPU never touches it (GPU_NO_ACCESS / SHADER_CODE): guest memory + a synthetic address range
        DeviceLocal, ///< CPU_NO_ACCESS: VRAM buffer, no CPU mapping
        Imported,    ///< guest memory shared with the GPU, zero copy and coherent: imported with VK_EXT_external_memory_host, or
                     ///< bound inside the host's platform buffer (Android AHardwareBuffer, GuestMemory::FindPlatformBuffer)
        Mirrored,    ///< device-local buffer + staging; guest memory is re-uploaded per use (fallback)
    };

    static std::shared_ptr<MemoryPool> Create(Context& ctx, u64 guest_storage, u64 size, u32 flags);
    ~MemoryPool();

    Context& ctx;
    u64 guest_storage{};
    u64 size{};
    u32 flags{};
    Kind kind{Kind::GuestOnly};
    VkBuffer buffer{};
    u64 base_address{};
    u8* host_ptr{}; ///< host pointer of the guest storage (null for CPU_NO_ACCESS pools without a mapping)
    bool synthetic_address{};
    u64 object_addr{}; ///< guest address of the NVNmemoryPool struct (set by nvnMemoryPoolInitialize)

    [[nodiscard]] bool HasBuffer() const { return buffer != VK_NULL_HANDLE; }
    [[nodiscard]] bool CpuAccessible() const { return !(flags & static_cast<u32>(Nvn::MemoryPoolFlags::CPU_NO_ACCESS)); }

    /// NVNmemoryPool{Flush,Invalidate}MappedRange: make CPU writes visible to the GPU / GPU writes visible to the CPU.
    void Flush(u64 offset, u64 len);
    void Invalidate(u64 offset, u64 len);

    /// Mirrored pools only: record the upload of guest bytes [offset, offset+len) into the device buffer.
    void RecordUpload(VkCommandBuffer cmd, u64 offset, u64 len);
    /// Mirrored pools only: set when the GPU may have written the pool since the last readback.
    std::atomic<bool> gpu_written{false};
    /// Mirrored pools only: copy the device buffer back to guest memory (waits for the GPU).
    void ReadbackToGuest(u64 offset, u64 len);

    /// nvnTextureGetNvRmSurfaceNVX: the platform memory handle (NvRmMemHandle) of this pool's guest storage, created by the host
    /// at the first request and kept until ReleaseNvRmHandle (nvnMemoryPoolFinalize; the destructor as a fallback). 0 when the
    /// host cannot create one (logged once per pool).
    u32 NvRmHandle();
    void ReleaseNvRmHandle();

private:
    explicit MemoryPool(Context& c) : ctx(c) {}
    bool Init(u64 storage, u64 pool_size, u32 pool_flags);
    bool InitImported();
    /// Imported through the host's platform buffer (GuestMemory::FindPlatformBuffer) when the device cannot import host pointers.
    bool InitPlatformImport();
    bool InitDeviceBuffer(bool host_staging);

    VkDeviceMemory memory_{}; ///< own import (host pointer); null for platform-buffer pools (the context owns that import)
    void* allocation_{};     ///< VmaAllocation for DeviceLocal / Mirrored
    void* mapped_{};         ///< Imported non-coherent memory: persistent mapping used by Flush/Invalidate
    bool coherent_{true};
    HostBuffer staging_{};
    std::mutex nvrm_mutex_;
    u32 nvrm_handle_{};
    bool nvrm_requested_{};
    friend class Runtime;
};

struct Buffer {
    std::shared_ptr<MemoryPool> pool;
    s64 offset{};
    u64 size{};
    [[nodiscard]] u64 Address() const { return pool->base_address + static_cast<u64>(offset); }
};

// =====================================================================================================
// Textures
// =====================================================================================================

struct TextureParams {
    u32 target{};  ///< Nvn::TextureTarget
    u32 format{};  ///< Nvn::Format
    s32 width{1};
    s32 height{1};
    s32 depth{1};
    s32 levels{1};
    s32 samples{0};
    u32 flags{};   ///< Nvn::TextureFlags
    u32 ds_mode{};
    s64 stride{};
    bool has_packaged_layout{false}; ///< nvnTextureBuilderSetPackagedTextureLayout was called
    u8 packaged_layout[8]{};         ///< the opaque NVNpackagedTextureLayout (word 0 = tile height/depth, see texture_layout.h)
    u8 swizzle[4]{static_cast<u8>(Nvn::TextureSwizzle::R), static_cast<u8>(Nvn::TextureSwizzle::G),
                  static_cast<u8>(Nvn::TextureSwizzle::B), static_cast<u8>(Nvn::TextureSwizzle::A)};
};

/// Fully resolved description of one image view.
struct ViewParams {
    u32 base_level{};
    u32 level_count{1};
    u32 base_layer{};
    u32 layer_count{1};
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkImageViewType type{VK_IMAGE_VIEW_TYPE_2D};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    VkComponentMapping swizzle{};
    [[nodiscard]] u64 Key() const;
};

enum class ViewPurpose {
    Sampled,      ///< the view type requested by the game (cube, 3D, array ...)
    Attachment,   ///< rendering / clearing: forced to 2D or 2D_ARRAY, one mip level
};

class Texture {
public:
    /// Returns nullptr (after logging why) when the texture cannot be created.
    static std::shared_ptr<Texture> Create(Context& ctx, const TextureParams& params,
                                           std::shared_ptr<MemoryPool> pool, s64 pool_offset);
    /// A texture that only lives on the GPU (no guest memory pool, no content tracking): the synthetic presentation test's window textures.
    static std::shared_ptr<Texture> CreateStandalone(Context& ctx, s32 width, s32 height);
    bool standalone{false};
    ~Texture();

    Context& ctx;
    TextureParams params;
    ResolvedFormat format;
    std::shared_ptr<MemoryPool> pool;
    s64 pool_offset{};
    VkImage image{};
    VkImageAspectFlags aspect{};
    u32 layers{1};   ///< array layers of the VkImage (3D images: 1)
    u32 levels{1};
    u32 width{1}, height{1}, depth_or_1{1};
    VkSampleCountFlagBits samples{VK_SAMPLE_COUNT_1_BIT};
    VkImageUsageFlags usage{};
    bool is_3d{};
    u64 storage_size{};      ///< what nvnTextureBuilderGetStorageSize told the game to reserve
    u64 storage_alignment{};

    /// Tracked image layout. Only touched while holding Context::submit_mutex (replay order == queue order).
    VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED};
    /// Serial of the Executor (queue submission) that last brought this texture up to date / found it clean (replay thread only):
    /// the draws of one submission check each sampled texture once.
    u64 prepared_serial{0};
    /// NvnTextureBacking::Entry of this texture (unordered_map node, stable until the texture is finalized); guarded by the backing mutex.
    void* backing_hint{nullptr};
    u64 kept_serial{0}; ///< Executor::serial_ of the submission whose keep_ list already holds a reference (replay thread only)

    [[nodiscard]] u64 Address() const { return pool ? pool->base_address + static_cast<u64>(pool_offset) : 0; }
    [[nodiscard]] u32 LevelWidth(u32 level) const { return std::max(1u, width >> level); }
    [[nodiscard]] u32 LevelHeight(u32 level) const { return std::max(1u, height >> level); }
    [[nodiscard]] u32 LevelDepth(u32 level) const { return std::max(1u, depth_or_1 >> level); }

    /// View of this image for `view` (a guest NVNtextureView or null for the full texture).
    [[nodiscard]] ViewParams MakeView(const Guest::TextureViewData* view, ViewPurpose purpose) const;
    /// VkImageView for `params` (created on first use, cached, destroyed with the texture).
    VkImageView GetView(const ViewParams& params);

    struct StorageRequirements {
        u64 size{};
        u64 alignment{};
        bool valid{};
    };
    /// Size/alignment the game must reserve for a texture with these parameters (nvnTextureBuilderGetStorage*).
    static StorageRequirements QueryStorage(const TextureParams& params); ///< pure: TextureLayout
    /// The same parameters in the form of the pure layout module (texture_layout.h).
    static TextureLayout::TextureParams LayoutParams(const TextureParams& params);

private:
    explicit Texture(Context& c) : ctx(c) {}
    bool Init();
    void* allocation_{};
    std::mutex views_mutex_;
    std::unordered_map<u64, VkImageView> views_;
};

/// Records a layout transition of the whole image (plus a full memory dependency) and updates `tex.layout`.
/// Caller holds Context::submit_mutex and is outside a dynamic rendering scope.
void TransitionTexture(VkCommandBuffer cmd, Texture& tex, VkImageLayout new_layout);
/// One layout change of a batch (TransitionTextures).
struct LayoutTransition {
    Texture* tex{};
    VkImageLayout layout{};
};
/// Memory dependency that is part of the vkCmdPipelineBarrier2 of TransitionTextures.
enum class TransitionBarrier { None, Attachments, Full };
/// NVNVK_FULL_BARRIERS=1 restores the ALL_COMMANDS -> ALL_COMMANDS barriers everywhere (default: precise stage/access masks).
[[nodiscard]] bool PreciseBarriersEnabled();
/// All transitions of `list` (entries already in their layout are skipped) in ONE vkCmdPipelineBarrier2; with
/// `memory` != None a memory dependency is part of it (Full: everything before -> everything after; Attachments: attachment writes
/// before -> attachment reads / writes after). Updates tex.layout.
void TransitionTextures(VkCommandBuffer cmd, const std::vector<LayoutTransition>& list, TransitionBarrier memory);
/// Global memory dependency: everything before -> everything after.
void FullMemoryBarrier(VkCommandBuffer cmd);
/// Process-wide counter bumped whenever the tracked layout of any texture changes (or a texture was brought up to date): the replay's
/// descriptor / sampled-texture caches are valid only while it is unchanged.
[[nodiscard]] u64 LayoutEpoch();
void BumpLayoutEpoch();

// =====================================================================================================
// Samplers and descriptor pools
// =====================================================================================================

class Sampler {
public:
    static std::shared_ptr<Sampler> Create(Context& ctx, const Guest::SamplerBuilderData& data);
    ~Sampler();
    Context& ctx;
    Guest::SamplerBuilderData data;
    VkSampler sampler{};
private:
    explicit Sampler(Context& c) : ctx(c) {}
};

/// nvnTexturePool: descriptor id -> (texture, view). Ids below Nvn::DeviceConstantsNX::RESERVED_TEXTURE_DESCRIPTORS are
/// reserved by NVN. A bindless handle is `texture_id | sampler_id << 20` (Maxwell TIC/TSC indices).
class TexturePool {
public:
    struct Entry {
        /// Weak: the game owns the texture (nvnTextureInitialize / Finalize). A pool slot the game leaves stale after finalizing the
        /// texture must not keep its VkImage alive (the pool has 28672 slots: with shared ownership every texture ever registered stayed
        /// resident until its slot happened to be overwritten; measured +23 MiB/min device memory in a 30 min soak).
        std::weak_ptr<Texture> texture;
        ViewParams view;
        VkImageView vk_view{};
        bool is_image{}; ///< registered with RegisterImage (storage use) rather than RegisterTexture
    };
    TexturePool(std::shared_ptr<MemoryPool> pool, s64 offset, s32 count)
        : memory_pool(std::move(pool)), memory_offset(offset), entries(static_cast<std::size_t>(count)) {}
    std::shared_ptr<MemoryPool> memory_pool;
    s64 memory_offset;
    std::mutex mutex;
    std::vector<Entry> entries;
    /// Incremented (under `mutex`) by every change of an entry; the replay's descriptor caches compare it.
    std::atomic<u64> epoch{1};
};

class SamplerPool {
public:
    SamplerPool(std::shared_ptr<MemoryPool> pool, s64 offset, s32 count)
        : memory_pool(std::move(pool)), memory_offset(offset), entries(static_cast<std::size_t>(count)) {}
    std::shared_ptr<MemoryPool> memory_pool;
    s64 memory_offset;
    std::mutex mutex;
    std::vector<std::shared_ptr<Sampler>> entries;
    std::atomic<u64> epoch{1}; ///< see TexturePool::epoch
};

inline constexpr u32 kHandleSamplerShift = 20;
inline constexpr u32 kHandleTextureMask = (1u << kHandleSamplerShift) - 1;

/// What a bindless NVNtextureHandle (`texture_id | sampler_id << 20`) denotes under the currently bound pools.
struct ResolvedHandle {
    std::shared_ptr<Texture> texture; ///< null when the descriptor slot is empty
    VkImageView view{};
    std::shared_ptr<Sampler> sampler; ///< null when the sampler slot is empty (e.g. texel-fetch handles)
    VkSampler vk_sampler{};
};
/// Resolves a handle against a texture pool and (optionally) a sampler pool. Used by the draw milestone when it
/// builds descriptor sets / the bindless table from the values the shaders read out of constant buffers.
ResolvedHandle ResolveTextureHandle(TexturePool& textures, SamplerPool* samplers, u64 handle);

// =====================================================================================================
// Texture backing (next milestone)
// =====================================================================================================

/// Interface of the path that makes a texture's VkImage and the Tegra block-linear (GOB) texels in its pool storage
/// agree. NVN gives the guest two ways to put texels in a texture: the linear copy commands / Write/ReadTexels (done:
/// they go through the VkImage) and writing swizzled bytes straight into the pool memory, announced with
/// nvnTextureFlushTexels (CPU wrote) / nvnTextureInvalidateTexels (CPU will read). The milestone-2 backend implements
/// both directions as compute passes over the imported pool buffer (Eden's decoders are the reference).
/// The default backend fails loudly.
namespace Tex {
class ResourceScope;
}

class TextureBacking {
public:
    virtual ~TextureBacking() = default;
    // ---- draw path (the Executor): keep the VkImage of a texture in line with the texels in pool memory ----------
    /// True when EnsureUpToDate may record work for `tex` (a cheap peek): the caller must be outside a render pass then.
    virtual bool NeedsUpdate(Texture&) { return false; }
    /// Records the upload/de-swizzle of CPU-written texels (see texture/backing/texture_backing_nvn.h). `scope` must be
    /// released after the submit. Updates tex.layout when it records something.
    virtual bool EnsureUpToDate(Texture&, VkCommandBuffer, Tex::ResourceScope&, VkImageLayout) { return true; }
    /// The GPU writes `tex` (attachment, clear, copy/blit destination, storage image ...): CPU memory is irrelevant from now on.
    virtual void MarkGpuWritten(Texture&) {}
    virtual void OnTextureFinalize(Texture&) {}
    /// A texture object was created (nvnTextureInitialize, guest thread): the backing may start background preparation (write-tracker
    /// registration of its pool) so that the first draw that samples the texture does not pay for it on the replay thread.
    virtual void OnTextureCreate(Texture&) {}
    virtual void OnPoolFinalize(MemoryPool&) {}
    /// Debug (NVNVK_TEX_AUDIT=1, once per present): verifies that CPU-written textures the tracker calls clean still match the
    /// guest memory they were last uploaded from; a mismatch = a CPU write the tracker never reported (stale texture).
    virtual void AuditCoherence() {}
    /// NVNVK_TEX_AUDIT: the draw path samples `tex`; the next AuditCoherence compares the image of such textures with the
    /// pool memory (read back + fresh CPU de-swizzle). `AuditEnabled()` lets the hot path skip the call.
    virtual void AuditNoteSampled(Texture&) {}
    [[nodiscard]] virtual bool AuditEnabled() const { return false; }
    /// The guest wrote block-linear texels into the texture's pool storage: update the image.
    virtual bool UploadFromPool(Context& ctx, Texture& texture, const Guest::TextureViewData* view,
                                const Nvn::CopyRegion* region) = 0;
    /// The guest is going to read the texture's pool storage: write the image's texels back as block-linear.
    virtual bool DownloadToPool(Context& ctx, Texture& texture, const Guest::TextureViewData* view,
                                const Nvn::CopyRegion* region) = 0;
};
TextureBacking& NotImplementedTextureBacking();

// =====================================================================================================
// Programs (next milestone)
// =====================================================================================================

/// Interface of the SASS -> SPIR-V -> VkShaderEXT pipeline (milestone 2). The Maxwell program bytes live in
/// SHADER_CODE memory pools; the backend reads them through GuestMemory and translates with
/// src/shader_recompiler using a custom Environment (code from pool memory, constant buffer / texture-handle
/// values from the bound state). Until a real backend is installed every call fails loudly.
class Program;
class ProgramBackend {
public:
    virtual ~ProgramBackend() = default;
    struct StageInput {
        u32 stage;        ///< Nvn::ShaderStage, or ~0u when only the control section tells (NVNshaderData has no stage)
        u64 code_address; ///< NVNbufferAddress of the shader code in a SHADER_CODE pool
        u64 control;      ///< guest pointer to the control section
    };
    /// Build the host program for `stages` and attach the result to `program` (Program::backend_data).
    /// Return false after logging why.
    virtual bool Compile(Context& ctx, Program& program, const StageInput* stages, std::size_t count) = 0;
};

/// Default backend: always fails loudly.
ProgramBackend& NotImplementedProgramBackend();

/// Backend for embedders that must keep the guest running before the shader milestone exists: reports once that
/// SASS -> SPIR-V is missing and ACCEPTS the program (returns true: a failed nvnProgramSetShaders* makes the game
/// abort), so draws that would use it are simply skipped (draws are not implemented either).
ProgramBackend& SkipUnimplementedProgramBackend();

class Program {
public:
    Context& ctx;
    explicit Program(Context& c) : ctx(c) {}
    bool compiled{};
    /// Owned by the installed ProgramBackend (the program backend of src/program/ stores its
    /// stage/variant table here); released with the Program.
    std::shared_ptr<void> backend_data;
};

// =====================================================================================================
// Sync / events
// =====================================================================================================

/// nvnSync: a point on the context timeline. Value ~0 means "no fence issued yet".
class Sync {
public:
    static constexpr u64 kUnfenced = ~0ull;
    explicit Sync(Context& c) : ctx(c) {}
    Context& ctx;
    void Fence(u64 timeline_value);
    /// Fence() for a fence that was announced with NotePendingFence (it completes that pending fence).
    void FenceQueued(u64 timeline_value);
    [[nodiscard]] bool IsFenced() const { return value.load() != kUnfenced; }
    [[nodiscard]] u64 Value() const { return value.load(); }
    /// NVNVK_ASYNC_SUBMIT: a fence of this sync was queued behind the replay thread but not applied yet. The guest-side waits
    /// (nvnSyncWait / nvnQueueWaitSync) treat the sync as "not fenced yet" meanwhile (a stale older fence value would make them return
    /// early); the replay thread's own checks (IsFenced / WaitFenced) keep looking at the value, the pending fence comes later in its FIFO.
    void NotePendingFence() {
        issued_.store(true, std::memory_order_release);
        pending_.fetch_add(1, std::memory_order_acq_rel);
    }
    [[nodiscard]] bool GuestFenced() const { return pending_.load(std::memory_order_acquire) == 0 && IsFenced(); }
    /// The guest has issued a fence of this sync (submitted, queued or applied). A sync that was never fenced is signalled: the real
    /// driver answers nvnSyncWait on it with ALREADY_SIGNALED at once (measured in a trace: a game waits every frame on two syncs it never
    /// fences) and a GPU wait on it passes.
    [[nodiscard]] bool FenceIssued() const { return issued_.load(std::memory_order_acquire); }
    /// WaitFenced for guest threads (see NotePendingFence).
    void WaitFencedGuest();
    /// Blocks until fenced (up to timeout) and until the GPU reached the fence.
    Nvn::SyncWaitResult Wait(u64 timeout_ns);
    /// nvnSyncWait from a guest thread (`sync_address`: the guest's NVNsync): Wait, but a wait that does not end within a short
    /// host-side slice continues with kernel sleeps of the guest thread (Host::DeferGuestRetry) instead of holding its emulated
    /// core; the guest repeats the call, recognised by thread id + sync address. Plain Wait() when the host cannot do that.
    Nvn::SyncWaitResult WaitGuest(u64 timeout_ns, u64 sync_address);
    /// Blocks (no timeout) until a fence has been issued.
    void WaitFenced();
private:
    std::atomic<u64> value{kUnfenced};
    std::atomic<u32> pending_{0};
    std::atomic<bool> issued_{false};
    std::mutex mutex_;
    std::condition_variable cv_;
};

/// nvnSyncWait calls that Sync::WaitGuest continued with a guest kernel sleep (cumulative; report).
[[nodiscard]] u64 SyncGuestWaitRetries();
/// How late those calls came back from their kernel sleeps (report).
[[nodiscard]] GuestWait::Lateness::Snapshot SyncGuestWaitLateness();

/// nvnEvent: a 32-bit counter in a memory pool. GPU-side signals are applied when the GPU reaches them
/// (host operation), CPU signals immediately; waits block on the counter.
class Event {
public:
    Event(std::shared_ptr<MemoryPool> pool, s64 offset) : memory_pool(std::move(pool)), memory_offset(offset) {}
    std::shared_ptr<MemoryPool> memory_pool;
    s64 memory_offset;
    [[nodiscard]] u32 Value() const;
    void Signal(Nvn::EventSignalMode mode, u32 value);
    /// Blocks until the wait condition holds.
    void Wait(Nvn::EventWaitMode mode, u32 value);
    [[nodiscard]] bool Satisfied(Nvn::EventWaitMode mode, u32 value) const;
private:
    [[nodiscard]] AtomicRef<u32> Counter() const;
    std::mutex mutex_;
    std::condition_variable cv_;
};

// =====================================================================================================
// Window
// =====================================================================================================

struct PresentStats {
    u64 presents{};
    double last_cpu_ms{};
    // Cumulative wall time spent inside the Vulkan calls of Window::Present (diagnostics).
    double acquire_ms{};       ///< vkAcquireNextImageKHR
    double record_submit_ms{}; ///< blit recording + vkQueueSubmit2
    double queue_present_ms{}; ///< vkQueuePresentKHR
    u64 repeats{};             ///< extra presents of the same frame (FIFO interval > 1 pacing)
    u64 dropped{};             ///< frames not shown (minimised / no image released / swapchain unavailable)
    u64 swapchain_creations{};
    u64 suboptimal{};          ///< VK_SUBOPTIMAL_KHR results (acquire + present)
    u64 out_of_date{};         ///< VK_ERROR_OUT_OF_DATE_KHR results
};

class Queue;

/// What the guest side of one nvnQueuePresentTexture call tells the replay thread (telemetry: docs/pacing.md).
struct GuestPresentInfo {
    u64 frame{};            ///< 0-based game present index
    double call_ms{};       ///< steady-clock ms of the guest's call
    double guest_ms{};      ///< guest render thread: nvnWindowAcquireTexture return -> this call (0 = unknown)
    double acq_wait_ms{};   ///< the guest slept this long in the acquire pacing of the frame
};

class Window;
/// nvnQueuePresentTexture: queues the present behind the frame's submissions on the replay thread (NVNVK_ASYNC_SUBMIT) or runs it inline.
/// Shared by the NVN entry point and the synthetic presentation test (NVNVK_PACING_TEST) so both take exactly the same path.
void QueueWindowPresent(Context& ctx, const std::shared_ptr<Window>& window, s32 index);

/// nvnWindow: NVN textures supplied by the game are blitted into a VkSwapchain image on present
/// (the game's textures keep their own Vulkan images; see docs/architecture.md for why).
class Window {
public:
    static std::shared_ptr<Window> Create(Context& ctx, u64 native_window,
                                          std::vector<std::shared_ptr<Texture>> textures, s32 num_active,
                                          s32 present_interval);
    ~Window();

    Context& ctx;
    std::vector<std::shared_ptr<Texture>> textures;

    /// nvnWindowAcquireTexture: hands out the next texture index; `sync` is fenced at the time that texture is
    /// free again. Returns false when the swapchain is unusable.
    bool Acquire(const std::shared_ptr<Sync>& sync, s32& index);
    /// NVNVK_ASYNC_SUBMIT: nvnQueuePresentTexture(index) was queued behind the replay thread; the slot is not free (and Acquire must
    /// not fence its sync yet) until PresentFinished(index) ran on that thread.
    void NotePresentQueued(s32 index);
    void PresentFinished(s32 index);
    /// nvnQueuePresentTexture.
    /// `crop_snapshot`: the crop that was current when the game called nvnQueuePresentTexture (asynchronous presents run later).
    void Present(s32 index, const Nvn::Rectangle* crop_snapshot = nullptr, const GuestPresentInfo& guest = {});
    /// Guest-side bookkeeping of QueueWindowPresent: numbers the frame and measures the guest render thread's time.
    GuestPresentInfo NoteGuestPresent(s32 index);
    /// Presentation policy of the non-vsync-locked path (NVNVK_PACING at start; the synthetic test switches it while running).
    void SetPacingPolicy(Pace::Policy policy);
    [[nodiscard]] Pace::Policy PacingPolicy() const { return policy_.load(std::memory_order_relaxed); }
    /// Display feedback available (present timing results or present wait) and the vblank clock locked to it.
    [[nodiscard]] bool DisplayClockValid() const { return clock_valid_.load(std::memory_order_relaxed); }
    [[nodiscard]] bool TargetTimesAvailable() const { return timing_active_ && !timing_target_off_; }
    /// Display time source of the current swapchain: "present_timing", "present_wait" or "none".
    [[nodiscard]] const char* FeedbackName() const { return sim_period_ms_ > 0.0 ? "simulated" : fb_pt_ ? "present_timing" : fb_pw_ ? "present_wait" : "none"; }
    [[nodiscard]] bool VrrActive() const { return vrr_.load(std::memory_order_relaxed); }
    /// The effective frame policy label of the last present ("lock", "grid", "timed", "quantised", "vrr", "unpaced").
    /// Test hook: reads the display feedback that is ready (what the next Present would do first).
    void DrainFeedbackForTest();
    [[nodiscard]] const char* LastPolicyName() const { return last_policy_name_.load(std::memory_order_relaxed); }
    void SetCrop(s32 x, s32 y, s32 w, s32 h);
    void GetCrop(Nvn::Rectangle& out) const;
    void SetPresentInterval(s32 interval);
    /// The interval the game sees through nvnWindowGetPresentInterval (what it set; the forced value with NVNVK_FORCE_INTERVAL_VISIBLE=1).
    [[nodiscard]] s32 PresentInterval() const;
    /// The interval the layer paces and presents with (NVNVK_FORCE_INTERVAL / NVNVK_TARGET_FPS override the game's).
    [[nodiscard]] s32 EffectiveInterval() const { return present_interval_; }
    void SetNumActive(s32 n);
    [[nodiscard]] s32 NumActive() const { return num_active_; }
    [[nodiscard]] u64 native_window() const { return native_window_; }
    [[nodiscard]] std::size_t SwapchainImageCount() const { return swap_images_.size(); }
    [[nodiscard]] VkPresentModeKHR CurrentPresentMode() const { return present_mode_; }
    [[nodiscard]] VkExtent2D SwapchainExtent() const { return extent_; }
    [[nodiscard]] PresentStats Stats() const { return stats_; }
    /// Watchdog report: swapchain / acquire / pacing state, whether a present is in progress (never blocks on the window mutex).
    [[nodiscard]] std::string DiagReport();
    /// Test hook (ContextCreateInfo::debug_capture_presented): pixels of the last presented swapchain image.
    bool DebugLastPresented(std::vector<u8>& pixels, VkExtent2D& extent, VkFormat& format) const;

private:
    enum class SwapchainResult { Ok, ZeroExtent, SurfaceLost, Failed };
    bool RecreateSurface();
    explicit Window(Context& c) : ctx(c) {}
    bool Init(u64 native, s32 num_active, s32 interval);
    SwapchainResult CreateSwapchain();
    void DestroySwapchain();
    VkPresentModeKHR ChoosePresentMode() const;
    /// Re-query the present policy and the window layout; marks the swapchain dirty when they changed.
    void UpdateDesiredState();
    bool SuboptimalIsReal();
    /// Acquire + blit + submit + vkQueuePresentKHR of `tex` into one swapchain image. false = frame dropped.
    bool PresentOnce(Texture& tex, bool repeat, u64& timeline_value);
    VkRect2D DestRect() const;
    void PaceTo(double period_count);
    // ---- display feedback + pacing policies (docs/pacing.md) ----
    void DrainFeedback();
    void HandleDisplaySample(u64 present_id, double t_ms, Telemetry::DisplaySource source);
    void StartFeedbackThread();
    void StopFeedback();
    void JoinFeedbackThread();
    void PublishTelemetryMeta();
    void QuerySurfaceTimingCaps(bool& pt_supported, VkPresentStageFlagsEXT& stages, bool& pw_supported, bool& id_supported);
    /// Guest-side frame pacing of nvnWindowAcquireTexture (see Window::Acquire). Returns the milliseconds the guest thread
    /// sleeps in its kernel after the call (Host::DeferGuestSleep), 0 when the wait happened here.
    double PaceAcquire(double period_count);

    u64 native_window_{};
    VkSurfaceKHR surface_{};
    VkSwapchainKHR swapchain_{};
    VkFormat swap_format_{};
    VkExtent2D extent_{};
    std::vector<VkImage> swap_images_;
    std::vector<VkSemaphore> render_done_;   // per swapchain image
    std::vector<VkSemaphore> acquire_sems_;  // per in-flight frame
    std::vector<u64> slot_free_value_;       // per window texture: timeline value when its last present finished
    std::vector<double> slot_acquire_ms_;    // per window texture: when the guest's acquire returned (telemetry; slot_mutex_)
    std::vector<double> slot_acq_wait_ms_;   // per window texture: how long that acquire slept in the pacing (slot_mutex_)
    std::atomic<u64> guest_frames_{0};       // frames numbered at nvnQueuePresentTexture
    VkPresentModeKHR present_mode_{VK_PRESENT_MODE_FIFO_KHR};
    std::vector<VkPresentModeKHR> available_modes_;
    std::mutex mutex_;
    /// Guards the slot bookkeeping Acquire needs (next_slot_, num_active_, slot_free_value_, present_pending_). Separate from mutex_,
    /// which Present holds for the whole (pacing) present: with asynchronous presents the guest must still be able to acquire.
    /// Lock order: mutex_ before slot_mutex_.
    mutable std::mutex slot_mutex_;
    std::vector<u32> present_pending_;       // per window texture: presents queued on the replay thread and not finished
    s32 next_slot_{0};
    u32 frame_{0};
    s32 num_active_{0};
    std::atomic<s32> present_interval_{1}; // lock-free: the game calls SetPresentInterval every frame and must never wait for a present (which holds mutex_ while pacing)
    std::atomic<s32> game_interval_{1};    // what the game set (present_interval_ differs only under NVNVK_FORCE_INTERVAL)
    bool swapchain_dirty_{};
    Nvn::Rectangle crop_{0, 0, 0, 0};        // guarded by slot_mutex_ (SetCrop must not wait for a present in progress)
    Nvn::Rectangle present_crop_{0, 0, 0, 0}; // crop of the present being executed (Present holds mutex_)
    PresentStats stats_{};
    std::vector<u8> captured_;
    VkExtent2D captured_extent_{};
    double refresh_period_ms_{1000.0 / 60.0};
    double last_present_ms_{};
    double deadline_ms_{};                 ///< sleep-pacing grid (modes that do not block on vblank)
    double acquire_deadline_ms_{};         ///< guest-side pacing grid of Acquire (only the guest thread that acquires touches it)
    double acquire_first_ms_{};            ///< time of the first paced Acquire (start of the boot-protection window)
    double boot_textures_ms_{};            ///<   when the NVNVK_BOOT_PACE_TEXTURES count was reached
    bool boot_pace_done_{};                ///<   the boot-protection window is over
    double load_rate_t_ms_{};              ///< loading-burst detector (Window::Acquire): start of the current measuring interval
    u64 load_rate_stamp_{};                ///<   Runtime::ObjectCreations() at its start
    double load_hold_until_ms_{};          ///<   the acquire grid stays at the 30 fps one until this time
    std::atomic<u64> load_paced_acquires_{0}; ///< Acquire calls held at the 30 fps grid by the loading-burst detector
    std::atomic<u64> guest_sleeps_{0};        ///< acquire pacing waits the guest slept in its kernel (PaceAcquire)
    std::atomic<u64> guest_sleep_ns_{0};      ///<   their total length
    bool refresh_learned_{};
    bool refresh_from_hint_{};
    bool extent_follows_layout_{};         ///< the surface has no fixed currentExtent (Wayland): the swapchain follows the window
    bool have_layout_{};
    ContextCreateInfo::WindowLayout layout_{};
    bool acquire_blocked_{};               ///< the compositor stopped releasing images (minimised/occluded): drop frames
    bool zero_extent_{};                   ///< surface currently 0x0 (minimised on X11)
    u32 suboptimal_ignored_{};
    bool surface_lost_{};                  ///< VK_ERROR_SURFACE_LOST_KHR seen: rebuild the surface before the next acquire
    bool calibrating_{};                   ///< measuring the display refresh from FIFO back-pressure (every frame presented twice)
    bool calibration_failed_{};
    bool lock_disabled_{};                 ///< repeat presents are not display-throttled: pacing by time
    double repeat_cost_ms_{};
    u32 repeat_samples_{};
    u32 calib_presents_{};
    std::vector<double> calib_events_;     ///< completion times (ms) of back-pressured acquires
    // ---- NVNVK_PRESENT_TIMING=1: display-target-time presentation (VK_EXT_present_timing); all touched under mutex_ (Present) ----
    bool timing_active_{};                 ///< current swapchain was created with PRESENT_TIMING + PRESENT_ID_2 and has a CLOCK_MONOTONIC time domain
    u64 timing_domain_id_{};               ///< id of the swapchain's CLOCK_MONOTONIC time domain (same clock as NowMs())
    bool timing_domain_id_set_{};
    double timing_refresh_ms_{};           ///< refreshDuration reported by the swapchain (0 = unknown / variable)
    double timing_target_ms_{};            ///< target of the present about to be issued by PresentOnce (0 = none)
    u64 timing_presents_{};                ///< presents issued with a target time
    u64 timing_resyncs_{};                 ///<   of which the target was already in the past at the call (late frame, shown at the next refresh)
    bool timing_local_domain_{};           ///< the swapchain offers no CLOCK_MONOTONIC domain (X11, NVIDIA): targets are given in its SWAPCHAIN_LOCAL domain
    s64 timing_offset_ns_{};               ///<   SWAPCHAIN_LOCAL minus CLOCK_MONOTONIC (vkGetCalibratedTimestampsKHR), refreshed every 256 timed presents
    PFN_vkGetCalibratedTimestampsKHR timing_calibrate_{};
    bool timing_target_off_{};             ///< target times were switched off at run time (present failed / self-check failed)
    u32 timing_check_n_{}, timing_check_ok_{}; ///< self-check: frames of the last window that showed within half a refresh of their target
    // ---- display feedback (present timing results or present wait) and the pacing policies; touched by the replay thread (Present) unless noted ----
    struct Inflight {
        u64 id{};
        double target_ms{};   ///< requested display time (timed), 0 = none
        s64 planned_v{-1};    ///< vblank the quantiser planned (quantised), -1 = none
        double issued_ms{};
    };
    std::atomic<Pace::Policy> policy_{Pace::Policy::Grid};
    std::atomic<const char*> last_policy_name_{"grid"};
    std::atomic<bool> clock_valid_{false};
    std::atomic<bool> vrr_{false};
    int vrr_forced_{-1};                   ///< NVNVK_VRR: 1 / 0 forced, -1 = detect from the display times
    u32 vrr_votes_{0};
    Pace::Quantiser quantiser_{};
    Pace::DisplayClock clock_{};
    double last_clock_hint_ms_{0.0};
    bool ids_enabled_{};                   ///< swapchain created with PRESENT_ID_2: every present carries an id
    bool fb_pt_{};                         ///< display times from past presentation timing
    bool fb_pw_{};                         ///< display times from present wait (a thread waits for every present id)
    VkPresentStageFlagsEXT fb_stage_{};    ///< present stage queried (FIRST_PIXEL_VISIBLE)
    u32 pt_queue_size_{};
    u32 pt_outstanding_{};                 ///< presents with a stage query whose result has not been read yet
    u64 present_id_{0};
    u64 cur_frame_{0};
    double last_queued_ms_{0.0};           ///< steady-clock ms just before the first vkQueuePresentKHR of the frame
    double pace_wait_acc_ms_{0.0};         ///< pacing sleeps of the present in progress
    double present_at_ms_{0.0};            ///< quantised policy: call vkQueuePresentKHR at this time (0 = at once)
    s64 planned_v_{-1};
    std::array<Inflight, 128> inflight_{};
    std::array<VkPastPresentationTimingEXT, 16> pt_results_{};
    std::array<std::array<VkPresentStageTimeEXT, 4>, 16> pt_stages_{};
    PFN_vkGetPastPresentationTimingEXT pt_get_past_{};
    PFN_vkWaitForPresent2KHR pw_wait_{};
    // present-wait thread (display feedback without present timing)
    std::mutex fb_mutex_;                  ///< guards fb_queue_, fb_wait_ids_ and the wake-up of the thread
    std::condition_variable fb_cv_;
    std::vector<std::pair<u64, double>> fb_queue_;      ///< (present id, display time ms) delivered by the present-wait thread
    std::deque<std::pair<u64, double>> fb_wait_ids_;    ///< (present id, issue time) still to wait for
    std::mutex fb_wait_mutex_;             ///< held by the thread while it is inside vkWaitForPresent2KHR (swapchain destruction takes it)
    VkSwapchainKHR fb_swapchain_{};        ///< swapchain the thread waits on (fb_wait_mutex_)
    std::thread fb_thread_;
    std::atomic<bool> fb_stop_{false};
    // ---- statistics of the presenter reported at the end (docs/pacing.md) ----
    u64 stat_timed_{}, stat_quantised_{}, stat_grid_{}, stat_lock_{}, stat_vrr_{};
    u64 stat_quant_late_{};
    double last_target_ms_{0.0};           ///< target display time of the frame's present (telemetry)
    bool timing_flag_{};                   ///< the swapchain was created with PRESENT_TIMING
    VkSwapchainCreateFlagsKHR swapchain_flags_{}; ///< flags of the current swapchain (reused when it is recreated)
    // ---- NVNVK_SIM_VBLANK_HZ (test rig only): a virtual fixed-refresh display for hosts without vblanks (Xvfb). With NVNVK_BENCH_NOPRESENT=1 the layer
    // computes when a FIFO display of that rate would have shown every present (picked up by the first vblank >= call + 0.8 ms, one image per vblank)
    // and feeds it back as display times, so the DisplayClock / quantiser / slot waits / telemetry run closed-loop without a real display.
    double sim_period_ms_{0.0};
    double sim_origin_ms_{0.0};
    s64 sim_last_v_{-1};
    std::deque<std::pair<u64, double>> sim_pending_;
    bool advice_logged_{};
    bool dropped_pt_warned_{};
    bool unconvertible_warned_{};
};

// =====================================================================================================
// Queue / device
// =====================================================================================================

class Queue {
public:
    explicit Queue(Context& c) : ctx(c) {}
    Context& ctx;
    u32 flags{};
    u32 priority{};
};

struct DeviceState {
    u32 flags{};
    Nvn::DepthMode depth_mode{Nvn::DepthMode::NEAR_IS_MINUS_W};
    Nvn::WindowOriginMode origin_mode{Nvn::WindowOriginMode::LOWER_LEFT};
};

} // namespace NvnVk
