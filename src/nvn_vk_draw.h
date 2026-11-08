// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Internals of the draw path (nvn_vk_draw.cpp): per-Context draw device (upload ring, default vertex attribute, query pools,
// persistent GPU state), the dynamic state shadow of the current VkCommandBuffer and the performance counters.
// See the development notes (nvn_native_m3).

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <string>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nvn_vk_barrier_stats.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_ordered_worker.h"
#include "nvn_vk_usage.h"
#include "program/pipeline_cache.h"
#include "texture/vk_util.h"

namespace NvnVk {

/// Process-wide performance counters (cheap atomics; read by the report / frame dump).
struct PerfStats {
    std::atomic<u64> submits{};
    std::atomic<u64> record_ns{};   ///< Executor replay (CPU) of nvnQueueSubmitCommands
    std::atomic<u64> submit_ns{};   ///< SubmitSession::Flush (vkEnd + vkQueueSubmit2)
    std::atomic<u64> gpu_ns{};      ///< sum of (end - begin) GPU timestamps of every submitted command buffer
    std::atomic<u64> gpu_samples{};
    std::atomic<u64> draws{};
    std::atomic<u64> draws_skipped{};
    std::atomic<u64> passes{};      ///< vkCmdBeginRendering count
    std::atomic<u64> pipeline_barriers{};
    std::atomic<u64> texture_uploads{};
    std::atomic<u64> descriptor_problems{};
    std::atomic<u64> cmd_buffers{};
    std::atomic<u64> xfb_begins{};   ///< nvnCommandBufferBeginTransformFeedback calls replayed
    std::atomic<u64> xfb_captures{}; ///< vkCmdBeginTransformFeedbackEXT count (captures opened inside passes)
    std::atomic<u64> xfb_hazard_breaks{}; ///< passes ended because a draw read memory a capture of the same pass wrote
    std::atomic<u64> xfb_draws{};    ///< draws recorded while a capture was open
    /// Why render passes ended early (indexed by PassBreak).
    std::array<std::atomic<u64>, 10> breaks{};
    // ---- performance baseline counters (docs/performance.md) ----
    std::atomic<u64> shader_binds{};     ///< vkCmdBindShadersEXT (graphics) actually recorded
    std::atomic<u64> shader_bind_skips{};///< graphics draws that found the shaders already bound
    std::atomic<u64> desc_sets{};        ///< descriptor sets written (per stage per draw/dispatch)
    std::atomic<u64> desc_writes{};      ///< vkGetDescriptorEXT calls (individual descriptors written)
    std::atomic<u64> dyn_groups{};       ///< dynamic state groups re-emitted (raster, depth, blend ... each one group)
    std::atomic<u64> dyn_skipped{};      ///< dynamic state groups found unchanged
    std::atomic<u64> submit_wait_ns{};   ///< time guest threads waited for Context::submit_mutex
    std::atomic<u64> submit_waits{};     ///< ... number of contended acquisitions
    std::atomic<u64> async_jobs{};       ///< submissions replayed on the NvnSubmit thread (NVNVK_ASYNC_SUBMIT)
    std::atomic<u64> async_backlog_ns{}; ///< guest time blocked because the replay thread was too far behind
    std::atomic<u64> drain_wait_ns{};    ///< guest time waiting for the replay thread (present / finish / idle)
    std::atomic<u64> problem_draws{};    ///< draws whose descriptor writes produced a problem note (formatted + deduplicated by ReportOnce)
    std::atomic<u64> upload_bytes{};     ///< c[0] / index upload ring bytes allocated
    std::atomic<u64> cmds_replayed{};    ///< Command entries replayed
    std::atomic<u64> lists_replayed{};   ///< command lists (nvn command buffers) replayed
    std::atomic<u64> stream_flushes{};   ///< mid-replay hand-overs of the recorded work to the GPU (NVNVK_STREAM_FLUSH_US)
    // ---- draw caches (Executor::DrawCache) ----
    std::atomic<u64> cache_draw_hits{};  ///< draws that reused the resolved programs + texture preparation of the previous draw
    std::atomic<u64> cache_stage_hits{}; ///< per-stage descriptor sets reused (no c[0] block, no descriptor writes, no offset update)
    std::atomic<u64> cache_vi_hits{};    ///< draws that reused the vertex input description (and skipped vkCmdSetVertexInputEXT)
    std::atomic<u64> cache_verify_checks{};   ///< NVNVK_DRAW_CACHE=verify: cache hits that were re-computed from scratch and compared
    std::atomic<u64> cache_verify_mismatch{}; ///< ... of which the fresh result differed from the cached one (each is a cache bug)
    // ---- per-submission stage descriptor set memo (NVNVK_REPLAY_OPT bit 4, docs/performance.md) ----
    std::atomic<u64> memo_hits{};         ///< stage descriptor sets found in the memo (no c[0] block, no ring allocation, no descriptor writes)
    std::atomic<u64> memo_misses{};       ///< stage sets built and remembered
    std::atomic<u64> memo_checks{};       ///< NVNVK_DESC_VERIFY=1: hits recomputed from scratch and compared with the ring contents
    std::atomic<u64> memo_mismatch{};     ///< ... of which the descriptor bytes differed (each is a memo bug)
    // ---- barrier / counter statistics (docs/performance.md) ----
    std::atomic<u64> barrier_full{};      ///< pass-start / transfer / counter ALL_COMMANDS memory barriers emitted
    std::atomic<u64> barrier_attach{};    ///< pass-start attachment-to-attachment memory barriers (precise path)
    std::atomic<u64> barrier_skipped{};   ///< pass starts that needed no memory barrier (only unrelated attachment writes pending)
    std::atomic<u64> counter_reports{};   ///< SAMPLES_PASSED reports replayed
    std::atomic<u64> counter_inpass{};    ///< ... recorded inside the render pass (copy deferred), no pass break
    std::atomic<u64> counter_legacy{};    ///< ... recorded with the legacy path (pass ended, copy at once)
    std::atomic<u64> counter_straddle{};  ///< ... whose counting interval spanned several passes with draws (answered conservatively)
    std::atomic<u64> counter_flushes{};   ///< deferred copy batches emitted at pass ends
    std::array<std::atomic<u64>, 8> full_why{}; ///< Full hazards marked, by FullWhy (what keeps the ALL_COMMANDS pass-start barrier alive)
    std::array<std::atomic<u64>, 8> barrier_site{}; ///< full barriers by emitting site (transfer, NVN barrier, wait, dispatch, counter copy, legacy report, pass begin, texture break)
};
PerfStats& Perf();

/// NVNVK_REPLAY_PROFILE=1: scoped CPU timers of the replay (per command kind and per draw section). The timers cost two
/// steady_clock reads per scope, so they are only active when requested.
enum class ReplaySection : u32 {
    Usage,
    ResolveProgram,
    PrepareTextures,
    BeginRendering,
    BindShaders,
    DynamicState,
    VertexInput,
    VertexBuffers,
    Descriptors,
    DrawCall,
    Count
};
struct ReplayProf {
    static constexpr std::size_t kKinds = 28; ///< std::variant_size of Command
    std::array<std::atomic<u64>, kKinds> kind_ns{}, kind_calls{};
    std::array<std::atomic<u64>, static_cast<std::size_t>(ReplaySection::Count)> sec_ns{}, sec_calls{};
};
ReplayProf& ReplayProfile();
[[nodiscard]] bool ReplayProfileEnabled();
[[nodiscard]] std::string ReplayProfileReport(u64 frames);

/// Section stopwatch of one draw: Mark(s) ends the running section and starts `s`; the destructor ends the last one (no-op
/// unless NVNVK_REPLAY_PROFILE is set).
class ReplayLap {
public:
    ReplayLap() : on_(ReplayProfileEnabled()) {}
    ~ReplayLap() { End(); }
    ReplayLap(const ReplayLap&) = delete;
    ReplayLap& operator=(const ReplayLap&) = delete;
    void Mark(ReplaySection s) {
        if (!on_) return;
        const auto now = std::chrono::steady_clock::now();
        Close(now);
        cur_ = s;
        open_ = true;
        t0_ = now;
    }
    void End() {
        if (on_ && open_) Close(std::chrono::steady_clock::now());
    }

private:
    void Close(std::chrono::steady_clock::time_point now) {
        if (!open_) return;
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - t0_).count());
        ReplayProfile().sec_ns[static_cast<std::size_t>(cur_)].fetch_add(ns, std::memory_order_relaxed);
        ReplayProfile().sec_calls[static_cast<std::size_t>(cur_)].fetch_add(1, std::memory_order_relaxed);
        open_ = false;
    }
    ReplaySection cur_{};
    bool on_;
    bool open_{};
    std::chrono::steady_clock::time_point t0_{};
};

/// NVNVK_XFB_TRACE=1: one character per replayed transform feedback related event (B begin, E end, P pause, R resume, D draw
/// while a capture is active, d other draw, b barrier, '|' render pass end, 'r' set render targets), logged in lines.
void XfbTrace(char event);


/// Dynamic state of one draw, the unit of comparison with what was already recorded into the VkCommandBuffer.
/// Plain data, zero-initialised (compared with memcmp per group).
struct DynState {
    struct Raster {
        VkCullModeFlags cull{};
        VkFrontFace front{};
        VkBool32 discard{};
        VkBool32 bias_enable{};
        float bias_constant{}, bias_clamp{}, bias_slope{};
        float line_width{};
        VkPolygonMode polygon{};
        VkBool32 depth_clamp{};
        VkBool32 depth_clip{};
    } raster;
    struct Topology {
        VkPrimitiveTopology topology{};
        VkBool32 restart{};
    } topo;
    struct Depth {
        VkBool32 test{}, write{};
        VkCompareOp op{};
        VkBool32 bounds_enable{};
        float bounds_min{}, bounds_max{};
    } depth;
    struct Stencil {
        VkBool32 enable{};
        std::array<VkStencilOp, 2> fail{}, depth_fail{}, pass{};
        std::array<VkCompareOp, 2> func{};
        std::array<u32, 2> compare_mask{}, write_mask{}, reference{};
    } stencil;
    struct Multisample {
        VkSampleCountFlagBits samples{};
        u32 sample_mask{};
        VkBool32 alpha_to_coverage{};
        VkBool32 alpha_to_one{};
    } ms;
    struct Blend {
        VkBool32 logic_enable{};
        VkLogicOp logic{};
        u32 count{};
        std::array<VkBool32, 8> enable{};
        std::array<VkColorBlendEquationEXT, 8> equation{};
        std::array<VkColorComponentFlags, 8> write_mask{};
        std::array<float, 4> constants{};
    } blend;
    struct Viewports {
        u32 count{};
        std::array<VkViewport, 16> viewport{};
        u32 scissor_count{};
        std::array<VkRect2D, 16> scissor{};
    } vp;
};

/// What the current VkCommandBuffer was told (valid=false right after vkBeginCommandBuffer).
struct Executor::EmittedState {
    bool valid{};
    DynState dyn{};
    // inputs of `dyn` outside GfxState at the time it was computed, and the GfxState change counter (Executor::dyn_gen_) it matched
    u64 dyn_gen{};
    VkPrimitiveTopology in_topology{};
    bool in_has_fragment{};
    u32 in_fragment_mask{};
    bool in_depth_ro{};
    u32 in_area_w{}, in_area_h{};
    /// feature usage counters the computation bumped (replayed by a skipped draw)
    std::array<Usage::Slot*, 12> usage_slots{};
    u32 usage_n{};
    std::array<const Shaders::StageCode*, Shaders::kGraphicsStageSlotCount> shaders{}; ///< stages bound (shader objects) / of `pipeline`
    bool shaders_bound{};
    bool descriptor_buffer_bound{};
    bool compute_bound{};
    const Shaders::StageCode* compute_shader{};
    // pipeline backend: the static part of the dynamic state (computed with `dyn`), the key and pipeline bound last
    Shaders::PipelineStaticState pipe_static{};
    Shaders::GraphicsPipelineKey pipe_key{};
    VkPipeline pipeline{};
    // vertex input
    u64 vertex_input_hash{};
    bool vertex_input_valid{};
    // bound buffers
    VkBuffer index_buffer{};
    u64 index_offset{};
    VkIndexType index_type{};
    std::array<VkBuffer, 32> vb_buffer{};
    std::array<u64, 32> vb_offset{};
    std::array<u64, 32> vb_size{};
    /// Descriptor ring offset last selected for each graphics stage's set in this command buffer (~0 = unknown).
    std::array<u64, Shaders::kGraphicsStageSlotCount> stage_offset{~0ull, ~0ull, ~0ull, ~0ull, ~0ull};
};

/// The programs of one draw resolved for the current state (one ProgramPipelineState per distinct program, merged per stage).
struct ResolvedProgram {
    std::array<Shaders::StageBinding, Shaders::kGraphicsStageSlotCount> stages{};
    /// owners of the program data the stages above point into (one per distinct program, at most one per stage): inline storage, no heap
    /// allocation per draw
    std::array<std::shared_ptr<void>, Shaders::kStageSlotCount> keep;
    u32 keep_count{};
    void Keep(std::shared_ptr<void> owner) { keep[keep_count++] = std::move(owner); }
    u32 vertex_input_mask{};
    u32 vertex_input_extra{}; ///< pipeline backend: declared but unloaded vertex inputs (bound to the zero dummy attribute)
    u32 fragment_color_mask{};
    bool has_fragment{};
    bool writes_storage{};
};

/// What the draws of one VkCommandBuffer of an Executor can reuse from the previous draw while the (exactly tracked) inputs stay equal:
///  * the resolved programs + the sampled-texture preparation (inputs: bound programs, vertex attribute formats, texture handles of
///    every stage, the texture / sampler pool contents (epoch), image layouts (layout epoch), the render targets);
///  * per stage the descriptor set already written into the ring and selected with vkCmdSetDescriptorBufferOffsetsEXT (inputs: the
///    stage's shader interface + every buffer range / texture / image binding of the stage, pools, layouts);
///  * the vertex input state already set (attribute / stream formats, which streams have a buffer).
/// Everything is rebuilt when a new VkCommandBuffer begins (descriptor bindings and dynamic state are per command buffer).
struct Executor::DrawCache {
    struct Sig {
        std::array<const void*, Shaders::kGraphicsStageSlotCount> program{};
        std::array<const void*, Shaders::kGraphicsStageSlotCount> backend{};
        std::array<u32, Shaders::kGraphicsStageSlotCount> tex_version{};
        u32 attrib_version{};
        u32 rt_version{};
        const void* texture_pool{};
        const void* sampler_pool{};
        u64 texture_epoch{};
        u64 sampler_epoch{};
        u64 layout_epoch{};
        u32 alpha_func{};     ///< alpha test answer (Shaders::EncodeAlphaFunc; 0 = no test): part of the fragment shader variant
        u32 alpha_ref_bits{}; ///< alpha reference bits while a test is on (0 otherwise)
        bool operator==(const Sig&) const = default;
    };
    struct Stage {
        bool valid{};
        const void* iface{};
        const Shaders::StageCode* shader{};
        u32 res_version{};
        const void* texture_pool{};
        const void* sampler_pool{};
        u64 texture_epoch{};
        u64 sampler_epoch{};
        u64 layout_epoch{};
        bool writes_ssbo{};
        bool descriptor_problem{}; ///< dummies were bound (fallbacks / !ok): counted per draw like a rebuilt set
        u32 problem_count{};
        std::array<Problems::Item, Shaders::DescriptorWriteResult::kMaxProblems> problem{};
        // NVNVK_DRAW_CACHE=verify: the descriptor set / c[0] block computed when the entry was stored, compared again on every hit
        std::vector<u8> verify_set;
        std::vector<u8> verify_c0;
    };
    bool valid{};
    Sig sig;
    bool has_uses{};       ///< the draw samples at least one texture / image
    bool shader_writes{};  ///< a sampled storage image is written by the draws
    ResolvedProgram rp;
    std::array<Stage, Shaders::kGraphicsStageSlotCount> stage{};
    // vertex input (location/binding descriptions of the vertex shader's inputs for the attribute / stream state)
    bool vi_valid{};
    u32 vi_mask{};
    u32 vi_attrib_version{}, vi_stream_version{}, vi_real_version{};
    u32 vi_binding_count{}, vi_attr_count{};
    std::array<VkVertexInputBindingDescription2EXT, 33> vi_bindings{};
    std::array<VkVertexInputAttributeDescription2EXT, 32> vi_attrs{};
    std::array<bool, 32> vi_stream_used{};
    bool vi_dummy_used{};
    u64 vi_hash{};
};

/// Occlusion counter state of the current VkCommandBuffer.
struct Executor::QueryState {
    u32 region{~0u};       ///< query slot region of this command buffer
    u32 next_occ{};        ///< next free occlusion slot in the region
    u32 next_ts{};         ///< next free timestamp slot in the region
    bool active{};         ///< legacy mode: a samples-passed query is open (begun outside any render pass); in-pass mode: counting armed (Reset seen)
    u32 active_slot{};
    // ---- NVNVK_INPASS_QUERIES (default on) ----
    bool seg_open{};       ///< vkCmdBeginQuery issued in the current render pass and not ended yet
    u32 seg_slot{};
    u32 seg_count{};       ///< segments (queries with draws) of the current counting interval
    u32 seg_first{};       ///< slot of the first segment of the interval
    struct Pending {
        enum class Kind : u8 { Occlusion, Zero, Conservative, Timestamp, ConstTimestamp } kind{};
        u32 slot{};
        VkBuffer buffer{};
        u64 offset{};
    };
    std::vector<Pending> pending; ///< reports recorded in the open pass, copied when it ends
};

class DrawDevice {
public:
    explicit DrawDevice(Context& c);
    ~DrawDevice();
    DrawDevice(const DrawDevice&) = delete;
    DrawDevice& operator=(const DrawDevice&) = delete;

    Context& ctx;
    /// FIFO replay thread of NVNVK_ASYNC_SUBMIT (started on the first queued submission). Use SubmitQueue*() helpers below.
    OrderedWorker submit_queue;
    /// True when nvnQueueSubmitCommands replays on the worker (env NVNVK_ASYNC_SUBMIT=1).
    [[nodiscard]] bool AsyncSubmit() const { return async_submit_; }
    /// Waits for every queued submission to be replayed (no-op without NVNVK_ASYNC_SUBMIT).
    void DrainSubmits();
    /// Program backend's per-device objects (descriptor ring, layouts, constants). Null until the backend created them.
    Shaders::ProgramDevice* Program();

    // ---- persistent NVN GPU state -------------------------------------------------------------
    GfxState persistent;
    /// Texture / sampler pool lookups of the replay (only touched under Context::submit_mutex).
    Shaders::PoolCache pool_cache;

    // ---- host-visible upload ring (c[0] blocks, generated indices) ------------------------------
    struct Alloc {
        u8* cpu{};
        u64 address{};
    };
    [[nodiscard]] Alloc AllocateUpload(u64 size, u64 retire_value);
    /// 16 bytes (0,0,0,1) float4 + zeros: the default of a vertex attribute without a buffer.
    [[nodiscard]] VkBuffer DefaultAttributeBuffer() const { return attr_buffer_.buffer; }

    // ---- queries --------------------------------------------------------------------------------
    static constexpr u32 kRegions = 16;
    static constexpr u32 kSlotsPerRegion = 512;
    VkQueryPool occlusion_pool{};
    VkQueryPool timestamp_pool{};
    bool timestamps_valid{};
    /// Memo of the stage descriptor sets written in the current submission (replay thread only; see Executor::Draw): a set is reused by
    /// later draws of the same command buffer whose descriptor inputs are bit-identical.
    struct StageMemo {
        bool valid{};
        bool writes_ssbo{};
        bool descriptor_problem{};
        u8 problem_count{};
        u64 k0{}, k1{};   ///< 128-bit digest of every input of the set
        u64 offset{};     ///< set offset in the descriptor ring
        u64 c0_address{}; ///< c[0] block the set's UBO descriptor points at
        u64 retire{};     ///< submission (command buffer) the set was recorded for
        u64 wraps{};      ///< descriptor ring + upload ring wrap counters at that time
        std::array<Problems::Item, 4> problem{};
    };
    static constexpr u32 kMemoSlots = 2048;
    std::vector<StageMemo> stage_memo = std::vector<StageMemo>(kMemoSlots);
    [[nodiscard]] u64 UploadWraps() const { return upload_wraps_; }
    /// Called by SubmitSession for every VkCommandBuffer it begins / ends. Returns the region.
    u32 BeginCommandBuffer(VkCommandBuffer cmd);
    void EndCommandBuffer(VkCommandBuffer cmd, u32 region);
    /// Host operation after the submission completed: GPU time of the region into Perf().
    void CollectPerf(u32 region);

    // ---- extension entry points -----------------------------------------------------------------
    PFN_vkCmdBeginConditionalRenderingEXT begin_conditional{};
    PFN_vkCmdEndConditionalRenderingEXT end_conditional{};
    PFN_vkCmdBindTransformFeedbackBuffersEXT bind_xfb_buffers{};
    PFN_vkCmdBeginTransformFeedbackEXT begin_xfb{};
    PFN_vkCmdEndTransformFeedbackEXT end_xfb{};
    PFN_vkCmdDrawIndirectByteCountEXT draw_indirect_byte_count{};
    /// Transform feedback scratch: 4 counter slots (16 bytes apart) and a sink buffer bound where the program captures into a
    /// buffer the game did not bind. Same VkBuffer; null without VK_EXT_transform_feedback.
    static constexpr u64 kXfbCounterSlot = 16;
    static constexpr u64 kXfbSinkOffset = 256;
    static constexpr u64 kXfbSinkSize = 1ull << 16;
    [[nodiscard]] VkBuffer XfbScratch() const { return xfb_scratch_.buffer; }

    // ---- GPU pass profile (env NVNVK_GPU_PROFILE=1): timestamps around every render pass --------------
    struct PassRec {
        u32 region{};
        u32 begin_slot{}, end_slot{}; ///< absolute slots of timestamp_pool
        std::string label;
        u32 draws{};
    };
    bool profile_enabled{};
    void ProfileCollect(const std::vector<PassRec>& recs);
    /// "GPU profile" section of StatsReport.
    [[nodiscard]] std::string ProfileReport(u64 frames);

    /// Format feature cache: can this attachment format be blended?
    [[nodiscard]] bool CanBlend(VkFormat format);
    /// Transfer-only colour image (TRANSFER_SRC | TRANSFER_DST) of `format`, at least `extent` x `layers`, for the converting
    /// texture copies: sRGB textures are UNORM images, and vkCmdBlitImage converts with the *image* formats, so a copy between an
    /// sRGB and a linear texture goes through this image created with the sRGB format (see Executor::Do(CmdCopyTextureToTexture)).
    /// One per format, grown on demand; a replaced image is destroyed once the timeline reaches `retire_value` (the value of the
    /// command buffer being recorded, which may use it already). Caller holds Context::submit_mutex. VK_NULL_HANDLE when the image
    /// cannot be created.
    [[nodiscard]] VkImage TransferScratch(VkFormat format, VkExtent3D extent, u32 layers, u64 retire_value);

private:
    void Shutdown();
    friend DrawDevice& GetDrawDevice(Context&);

    Shaders::ProgramDevice* program_{};
    std::mutex mutex_;
    Tex::DeviceBuffer upload_;
    u64 upload_head_{};
    u64 upload_wraps_{};
    struct Segment {
        u64 begin, end, value;
    };
    std::deque<Segment> inflight_;
    Tex::DeviceBuffer attr_buffer_;
    Tex::DeviceBuffer xfb_scratch_;
    u32 next_region_{};
    std::unordered_map<u32, bool> blend_cache_;
    struct Agg {
        u64 count{}, total_ns{}, max_ns{}, draws{};
    };
    std::mutex prof_mutex_;
    std::unordered_map<std::string, Agg> prof_agg_;
    u64 prof_gap_ns_{}, prof_pass_ns_{}, prof_gaps_{};
    bool destroyed_{};
    bool async_submit_{};
    struct Scratch {
        VkImage image{};
        void* alloc{}; ///< VmaAllocation
        VkFormat format{};
        VkExtent3D extent{};
        u32 layers{};
    };
    std::vector<Scratch> scratch_;
    std::vector<std::pair<u64, Scratch>> retired_scratch_; ///< replaced scratch images and the timeline value that frees them
};

/// Per-pass profiling state of the Executor.
struct Executor::ProfileState {
    std::vector<DrawDevice::PassRec> recs;
    u32 draws_in_pass{};
    u32 open_index{~0u};
};

DrawDevice& GetDrawDevice(Context& ctx);

} // namespace NvnVk
