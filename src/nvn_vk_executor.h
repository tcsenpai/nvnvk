// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "nvn_vk_barrier_logic.h"
#include "nvn_vk_commands.h"
#include "program/pool_resources.h"
#include "program/program_interface.h"
#include "texture/vk_compute.h"

namespace NvnVk {

/// Helpers shared by command replay and the immediate texel read/write calls.
namespace Copy {
struct ResolvedRegion {
    u32 level{};
    u32 base_layer{};
    u32 layer_count{1};
    VkOffset3D offset{};
    VkExtent3D extent{};
};
/// Level / layer range / offset / extent addressed by (view, region) in `t` (region.whole = no region given).
bool ResolveRegion(const Texture& t, const std::optional<Guest::TextureViewData>& view, const RegionRef& r,
                   ResolvedRegion& out);
VkImageAspectFlags CopyAspect(const Texture& t, const std::optional<Guest::TextureViewData>& view);
bool BufferOffsetAligned(const Texture& t, u64 offset);
/// row_stride/image_stride in bytes of the linear buffer layout (0 = tightly packed).
VkBufferImageCopy MakeBufferImageCopy(const Texture& t, u64 buffer_offset, s64 row_stride, s64 image_stride,
                                       const ResolvedRegion& rr, VkImageAspectFlags aspect);
/// Bytes a linear buffer image of this region occupies for the given strides (0 strides = tight).
u64 LinearByteSize(const Texture& t, const ResolvedRegion& rr, s64 row_stride, s64 image_stride);
} // namespace Copy

/// One queue submission being assembled. Holds Context::submit_mutex for its whole life (except while a host wait
/// is in progress) so that image layout tracking, command buffer recording and vkQueueSubmit2 happen in the same
/// order. Recorded work is submitted by Flush(); everything submitted signals the context timeline.
class SubmitSession {
public:
    explicit SubmitSession(Context& ctx);
    ~SubmitSession();
    SubmitSession(const SubmitSession&) = delete;
    SubmitSession& operator=(const SubmitSession&) = delete;

    Context& ctx;

    /// The command buffer being recorded (begun lazily).
    VkCommandBuffer Cmd();
    /// Incremented every time a new VkCommandBuffer is begun (dynamic state / descriptor buffer binding are per command buffer).
    [[nodiscard]] u64 CmdGeneration() const { return generation_; }
    /// Query slot region of the command buffer being recorded (DrawDevice::BeginCommandBuffer).
    [[nodiscard]] u32 Region() const { return region_; }
    /// Timeline value the command buffer being recorded will signal (descriptor ring retirement).
    [[nodiscard]] u64 RetireValue() const { return ctx.LastSubmittedValue() + 1; }
    /// Fence `sync` with the timeline value of the segment currently being recorded.
    void NoteFence(std::shared_ptr<Sync> sync) { fences_.push_back(std::move(sync)); }
    /// Run `fn` on the worker thread once the segment currently being recorded finished on the GPU.
    void AfterGpu(std::function<void()> fn) { after_gpu_.push_back(std::move(fn)); }
    /// Staging buffers / descriptor sets of texture uploads recorded into this session; released after the submit.
    Tex::ResourceScope& Scope() { return scope_; }
    void AddWait(VkSemaphore sem, VkPipelineStageFlags2 stage) { waits_.push_back({sem, stage}); }
    void AddSignal(VkSemaphore sem) { signals_.push_back(sem); }
    /// Submit the recorded work (no-op when nothing was recorded). Returns the timeline value it signals
    /// (0 if nothing was submitted).
    u64 Flush();
    /// Commands were recorded into a command buffer that is not submitted yet.
    [[nodiscard]] bool HasOpenCommandBuffer() const { return open_; }
    /// Submit what is recorded, drop the submit lock, run `host_wait`, retake the lock. Used by NVN waits on
    /// CPU-signalled events/syncs so other threads can keep submitting meanwhile.
    void CutForHostWait(const std::function<void()>& host_wait);

private:
    std::unique_lock<std::recursive_mutex> lock_;
    VkCommandBuffer cmd_{};
    bool open_{};
    u64 generation_{};
    u32 region_{~0u};
    Tex::ResourceScope scope_;
    std::vector<std::shared_ptr<Sync>> fences_;
    std::vector<std::function<void()>> after_gpu_;
    struct Wait {
        VkSemaphore sem;
        VkPipelineStageFlags2 stage;
    };
    std::vector<Wait> waits_;
    std::vector<VkSemaphore> signals_;
};

/// An attachment of the current render pass.
struct Attachment {
    std::shared_ptr<Texture> tex;
    ViewParams view;
};

struct VertexStreamBinding {
    u64 address{};
    u32 size{};
    std::shared_ptr<void> pool; ///< MemoryPool
};

/// Everything NVN keeps in the GPU between commands (and between queue submissions: the real GPU is stateful too).
/// Lives in the DrawDevice; an Executor works on a copy and stores it back in Finish().
struct GfxState {
    GfxState() {
        for (auto& r : depth_ranges) {
            r = {0.0f, 1.0f};
        }
        color_state.logic_op = static_cast<u32>(Nvn::LogicOp::COPY);
        color_state.alpha_func = static_cast<u32>(Nvn::AlphaFunc::ALWAYS);
    }
    // render targets
    u32 color_count{};
    std::array<Attachment, 8> color;
    Attachment depth;

    // viewport / scissor / depth range
    struct Rect {
        s32 x{}, y{}, w{}, h{};
    };
    std::array<Rect, 16> scissors{};
    std::array<std::array<float, 4>, 16> viewports{};
    std::array<std::array<float, 2>, 16> depth_ranges{};
    u32 viewport_count{};
    u32 scissor_count{};
    bool scissor_set{};

    /// Textures currently left in an attachment layout by earlier passes: BeginRendering moves the ones that are not part of the
    /// new pass back to SHADER_READ_ONLY so that a draw sampling them never has to break the pass.
    std::vector<std::shared_ptr<Texture>> attached;

    // bound programs by StageSlot (Vertex, TessControl, TessEval, Geometry, Fragment)
    std::array<std::shared_ptr<Program>, Shaders::kGraphicsStageSlotCount> programs;
    std::shared_ptr<Program> compute_program;
    std::shared_ptr<TexturePool> texture_pool;
    std::shared_ptr<SamplerPool> sampler_pool;
    std::array<Shaders::StageResources, Shaders::kStageSlotCount> resources;

    // state objects
    std::array<Guest::BlendStateData, 8> blend{};   ///< per render target
    std::array<bool, 8> blend_valid{};
    Guest::ColorStateData color_state{};
    Guest::ChannelMaskStateData channel_mask{0xFFFFFFFFu};
    Guest::DepthStencilStateData depth_stencil{};
    bool depth_stencil_valid{};
    Guest::MultisampleStateData multisample{};
    Guest::PolygonStateData polygon{};
    bool polygon_valid{};
    std::array<Guest::VertexAttribStateData, 32> attribs{};
    u32 attrib_count{};
    std::array<Guest::VertexStreamStateData, 32> streams{};
    u32 stream_count{};
    std::array<VertexStreamBinding, 32> vertex_buffers{};
    /// Change counters of the exact state tracker (Executor::DrawCache compares them): bumped only when the value really changes.
    u32 attrib_version{};    ///< attribs / attrib_count
    u32 stream_version{};    ///< streams / stream_count
    u32 vb_real_version{};   ///< which vertex buffer slots have a buffer (address and size non-zero)
    u32 rt_version{};        ///< color / depth attachments

    // scalar state
    std::array<float, 4> blend_color{};
    float alpha_ref{};
    bool depth_bounds_enable{};
    float depth_bounds_min{0.0f}, depth_bounds_max{1.0f};
    bool depth_clamp{};
    float line_width{1.0f};
    float point_size{1.0f};
    float poly_factor{}, poly_units{}, poly_clamp{};
    bool primitive_restart{};
    u32 primitive_restart_index{};
    bool rasterizer_discard{};
    u32 sample_mask{~0u};
    std::array<u32, 2> stencil_mask{0xFF, 0xFF}; ///< [front, back] write mask
    std::array<u32, 2> stencil_ref{};
    std::array<u32, 2> stencil_value_mask{0xFF, 0xFF};
    // transform feedback (nvn_vk_xfb.cpp)
    struct XfbBinding {
        std::shared_ptr<MemoryPool> pool;
        u64 offset{};
        u64 size{};
        u64 address{}; ///< NVNbufferAddress of the range
    };
    std::array<XfbBinding, 4> xfb_binding{};
    bool xfb_active{};         ///< between nvnCommandBufferBeginTransformFeedback and EndTransformFeedback
    bool xfb_paused{};
    BufRef xfb_counter;        ///< counter buffer named by the latest Begin/Pause/Resume/End (byte count of buffer 0)
    bool xfb_slot0_in_game{};  ///< the byte offset of buffer 0 lives in xfb_counter (else in the scratch counters)
    bool xfb_counts_valid{};   ///< counters hold offsets a resumed capture continues from (false: capture starts at 0)
    u32 xfb_stride0{};         ///< stride of buffer 0 of the latest bound stream-out program (DrawTransformFeedback)
    bool render_disabled{}; ///< nvnCommandBufferSetRenderEnable(false)
    bool conditional{};     ///< SetRenderEnableConditional active
    CmdRenderEnable cond;
};

class DrawDevice;

/// Why a render pass ended before the render targets changed (statistics, the development notes (nvn_native_m3)).
enum class PassBreak : u32 { SetRenderTargets, Transfer, Barrier, Wait, TextureLayout, TextureUpdate, Counter, Dispatch, Finish, Other };
/// NVNVK_INPASS_QUERIES (default on): occlusion / timestamp reports are recorded inside the render pass (see Executor::Do(CmdReportCounter)).
[[nodiscard]] bool InPassQueriesEnabled();

/// Replays recorded command lists onto a SubmitSession's command buffer.
class Executor {
public:
    Executor(Context& ctx, SubmitSession& session, const DeviceState& device);
    ~Executor();
    void Run(const CommandList& list);
    /// End dynamic rendering etc. Must be called before the session is flushed.
    void Finish();

private:
    struct Resolved {
        VkBuffer buffer{};
        u64 offset{};
        bool ok{};
    };

    Resolved ResolveBuf(const BufRef& ref, bool read, bool write, u64 size);
    void PreTransfer();
    void BeginRendering();
    void EndRendering();
    void ProfilePassBegin(VkCommandBuffer cmd);
    void ProfilePassEnd(VkCommandBuffer cmd);
    void EndRenderingFor(PassBreak reason);
    void ApplyViewportsAndScissors();
    VkRect2D ScissorForClear(u32 width, u32 height) const;
    bool ColorAttachmentOk(const Attachment& a) const;
    void MarkAttachmentsWritten();
    /// Source of a transfer: bring a CPU-written texture up to date and put it in `layout`.
    void PrepareTextureRead(Texture& tex, VkImageLayout layout);
    void NoteGpuWrite(Texture& tex);

    // ---- draw path (nvn_vk_draw.cpp) ----
    void ApplyState(const CmdState& c);
    void ApplyBufferBinding(const CmdState& c);
    void ApplyTextureBinding(const CmdState& c);
    void Draw(const CmdDraw& c);
    void SetupDrawState(VkCommandBuffer cmd, const struct DrawStateInput& in);
    /// `cacheable`: no sampled texture is a render target of the pass (the next draw with unchanged inputs may skip this call);
    /// `writes`: a sampled storage image is written.
    bool PrepareSampledTextures(const struct ResolvedProgram& rp, bool& cacheable, bool& has_uses, bool& writes);
    /// True when the next draw may write depth or stencil (depth test+write, or stencil test with a non-KEEP op and write mask).
    [[nodiscard]] bool DepthStencilMayWrite() const;
    void RecordFrameDumpDraw(const CmdDraw& c, const struct ResolvedProgram& rp, const std::string& problems);
    void BeginNewCommandBufferState();
    /// Forgets the descriptor buffer binding, the stage offsets and the compute shader binding when texture kernels were recorded since
    /// they were emitted (Tex::ComputeKernel::RecordEpoch changed): the next draw / dispatch binds them again.
    void ResyncAfterTextureKernels();
    /// NVNVK_REPLAY_OPT bit 8: full-target clears that open a render pass become loadOp CLEAR of the attachments (no load of the old
    /// contents, no vkCmdClearAttachments). `first` is the clear being replayed; the commands right behind it (peek_) that are clears too
    /// are folded into the same pass begin.
    struct PendingClears {
        bool active{};
        u32 color_mask{};
        std::array<VkClearColorValue, 8> color{};
        VkImageAspectFlags aspects{};
        VkClearDepthStencilValue ds{};
        u32 consumed_color{};
        VkImageAspectFlags consumed_aspects{};
    } pend_;
    const Command* peek_{};
    std::size_t peek_n_{};
    void GatherClears(const CmdClearColor* color, const CmdClearDepthStencil* depth);
    [[nodiscard]] VkImageAspectFlags DepthClearAspects(const CmdClearDepthStencil& c) const;
    void FlushQueries();
    /// In-pass occlusion / timestamp counters (NVNVK_INPASS_QUERIES): the deferred vkCmdCopyQueryPoolResults of the reports recorded
    /// inside the render pass that just ended (call outside any pass).
    void FlushPendingCounters();
    /// Records that writes of the given HazardKind bits happened: the next consumer needs a memory dependency.
    /// `why` (FullWhy index) only feeds the statistics of what keeps the global dependency alive.
    void MarkHazard(u32 kinds, u32 why = kWhyTransfer);
    /// Emits the global memory barrier for everything pending (a full ALL_COMMANDS one) and clears the pending state.
    void EmitPendingFullBarrier(VkCommandBuffer cmd, u32 site = 0);
    /// Streaming submission (NVNVK_STREAM_FLUSH_US): at a render pass boundary, hand the command buffer recorded so far to the GPU
    /// when at least that much replay time went by since the last hand-over, so the GPU executes the frame while the replay thread is
    /// still translating the rest of it (submit-to-completion latency max(replay, GPU) instead of replay + GPU).
    void MaybeStreamFlush();

    // ---- transform feedback (nvn_vk_xfb.cpp) ----
    /// Draw-time (inside the pass): make the Vulkan transform feedback state match the NVN one for the program about to
    /// draw. May restart the render pass (resuming a capture from counters written by this pass).
    void SyncXfbForDraw(VkCommandBuffer cmd);
    /// Remember the stream-out stride of the bound program (DrawTransformFeedback).
    void NoteBoundProgramXfb();
    /// Before a draw: when it reads (vertex / index / indirect / uniform / storage buffers) memory a capture of this pass wrote,
    /// end the pass so the next one starts behind the memory barrier.
    void BreakPassOnXfbHazard(const CmdDraw& c);
    void BeginXfbHost(VkCommandBuffer cmd, const Shaders::XfbLayout& layout);
    /// Ends the Vulkan capture (counters of every buffer are written: buffer 0 into the game's counter buffer when there is one).
    void EndXfbHost(VkCommandBuffer cmd, const BufRef* counter0);
    void DrawTransformFeedback(const CmdTransformFeedback& c);

    void Do(const CmdSetRenderTargets&);
    void Do(const CmdClearColor&);
    void Do(const CmdClearDepthStencil&);
    void Do(const CmdClearTexture&);
    void Do(const CmdClearBuffer&);
    void Do(const CmdCopyBufferToBuffer&);
    void Do(const CmdCopyBufferToTexture&);
    void Do(const CmdCopyTextureToBuffer&);
    void Do(const CmdCopyTextureToTexture&);
    void Do(const CmdDownsample&);
    void Do(const CmdBarrier&);
    void Do(const CmdFenceSync&);
    void Do(const CmdWaitSync&);
    void Do(const CmdSignalEvent&);
    void Do(const CmdWaitEvent&);
    void Do(const CmdUpdateBuffer&);
    void Do(const CmdReportValue&);
    void Do(const CmdSetViewports&);
    void Do(const CmdSetScissors&);
    void Do(const CmdSetDepthRanges&);
    void Do(const CmdDraw&);
    void Do(const CmdDispatch&);
    void Do(const CmdReportCounter&);
    void Do(const CmdResetCounter&);
    void Do(const CmdRenderEnable&);
    void Do(const CmdCallCommands&);
    void Do(const CmdTransformFeedback&);
    void Do(const CmdState&);

    Context& ctx_;
    SubmitSession& session_;
    const DeviceState& device_;
    DrawDevice* dd_{};
    GfxState s_;
    /// Bumped whenever a field of s_ that SetupDrawState turns into dynamic state changes (state commands, render targets, viewports,
    /// scissors, depth ranges): a draw that finds it unchanged since the previous one skips building the dynamic state.
    u64 dyn_gen_{1};
    /// The program backend's shader manager (looked up once per Executor, not per draw and program).
    std::shared_ptr<Shaders::ShaderManager> shader_manager_;
    /// SpecInputs::vertex_attribute_types for the attribute state version they were computed for (recomputed only when it changes).
    std::array<u8, 32> attrib_types_{};
    u32 attrib_types_version_{~0u};

    bool rendering_{};
    /// The depth attachment is sampled by a draw of the pass (depth feedback): the pass runs with the depth/stencil attachment in
    /// DEPTH_STENCIL_READ_ONLY_OPTIMAL (also the layout the sampled descriptor declares) and depth/stencil writes forced off.
    bool depth_ro_pass_{};
    bool want_depth_ro_{}; ///< BeginRendering: start the next pass with a read-only depth attachment
    VkRect2D render_area_{};
    u32 render_layers_{1};
    bool barrier_pending_{true};
    /// What the writes behind `barrier_pending_` were (HazardKind bits); EndRendering of a plain pass only adds Attach, so the next
    /// BeginRendering may use a narrow attachment-to-attachment dependency (or none at all) instead of the global memory barrier.
    u32 hazard_kinds_{kHazardFull}; ///< a new Executor knows nothing about earlier work: everything is pending
    /// Textures rendered to since the last memory barrier that covered attachment writes (a pass attaching one of them needs the
    /// attachment-to-attachment dependency; a pass attaching none of them needs no memory barrier for those writes).
    std::vector<const Texture*> attach_written_;
    /// Report copy destinations (buffer, offset) written since the last full barrier, and whether a conditional draw read a counter
    /// since then: the next report copy needs a barrier only against those (and against pending Full hazards).
    std::vector<std::pair<VkBuffer, u64>> counter_dsts_;
    bool cond_read_unsynced_{};

    // per VkCommandBuffer
    u64 cmd_generation_{~0ull};
    u64 kernel_epoch_{}; ///< Tex::ComputeKernel::RecordEpoch() the emitted descriptor / compute bindings are valid for
    bool cond_active_{};         ///< vkCmdBeginConditionalRenderingEXT is open
    bool xfb_host_active_{};     ///< vkCmdBeginTransformFeedbackEXT is open (inside the current render pass)
    bool xfb_counters_in_pass_{}; ///< counters were written by this pass: a capture resuming from them needs a pass restart
    Shaders::XfbLayout xfb_host_layout_;
    std::vector<std::pair<u64, u64>> xfb_written_; ///< [begin, end) NVN addresses captured into by the current pass
    u64 xfb_lo_{~0ull}, xfb_hi_{0};                ///< hull of xfb_written_ (a draw whose buffers lie outside needs no per-range test)
    struct EmittedState;
    std::unique_ptr<EmittedState> emitted_;
    struct DrawCache;
    std::unique_ptr<DrawCache> draw_cache_;
    // per submission
    std::chrono::steady_clock::time_point last_flush_{};
    u64 stream_gap_ns_{0};                      ///< 0: streaming off
    u64 serial_{};                              ///< unique per Executor: Texture::prepared_serial marks textures already brought up to date in this submission
    std::vector<std::shared_ptr<void>> keep_;   ///< objects the recorded commands reference until the submit
    const void* keep_index_{};                  ///< index pool pushed by the latest indexed draw (not pushed again by the next one)
    bool shader_writes_pending_{};              ///< a draw wrote storage resources since the last render pass boundary
    u32 pending_barrier_bits_{};
    struct QueryState;
    std::unique_ptr<QueryState> queries_;
    struct ProfileState;
    std::unique_ptr<ProfileState> profile_;
};

} // namespace NvnVk
