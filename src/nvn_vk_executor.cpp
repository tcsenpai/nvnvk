// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_replay_opt.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "nvn_vk_draw.h"
#include "nvn_vk_firstuse.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_watchdog.h"

namespace NvnVk {

// =====================================================================================================
// SubmitSession
// =====================================================================================================
SubmitSession::SubmitSession(Context& c) : ctx(c), lock_(c.submit_mutex, std::defer_lock) {
    if (!lock_.try_lock()) {
        FirstUse::Scope fu_lock{FirstUse::kSubmitLock};
        const auto t0 = std::chrono::steady_clock::now();
        {
            Watchdog::BlockScope scope{"SubmitSession: waiting for submit_mutex", reinterpret_cast<u64>(&c.submit_mutex)};
            lock_.lock();
        }
        Perf().submit_wait_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                             std::chrono::steady_clock::now() - t0).count()),
                                        std::memory_order_relaxed);
        Perf().submit_waits.fetch_add(1, std::memory_order_relaxed);
    }
}

SubmitSession::~SubmitSession() {
    if (open_) {
        NVNVK_LOG_ERROR("SubmitSession destroyed with unsubmitted work (flushing)");
        Flush();
    }
}

VkCommandBuffer SubmitSession::Cmd() {
    if (!open_) {
        cmd_ = ctx.AcquireCommandBuffer();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        NVNVK_VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
        open_ = true;
        ++generation_;
        region_ = GetDrawDevice(ctx).BeginCommandBuffer(cmd_);
        Perf().cmd_buffers.fetch_add(1, std::memory_order_relaxed);
    }
    return cmd_;
}

u64 SubmitSession::Flush() {
    if (!open_) {
        // Syncs fenced without any GPU work in the segment complete as soon as everything before them did.
        if (!fences_.empty() || !after_gpu_.empty()) {
            Cmd();
        } else {
            return 0;
        }
    }
    FirstUse::Scope fu_flush{FirstUse::kQueueSubmit};
    const auto flush_t0 = std::chrono::steady_clock::now();
    GetDrawDevice(ctx).EndCommandBuffer(cmd_, region_);
    NVNVK_VK_CHECK(vkEndCommandBuffer(cmd_));
    const u64 value = ctx.NextTimelineValue();

    VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbi.commandBuffer = cmd_;
    std::vector<VkSemaphoreSubmitInfo> wait_infos;
    for (const Wait& w : waits_) {
        VkSemaphoreSubmitInfo s{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        s.semaphore = w.sem;
        s.stageMask = w.stage;
        wait_infos.push_back(s);
    }
    std::vector<VkSemaphoreSubmitInfo> signal_infos;
    {
        VkSemaphoreSubmitInfo s{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        s.semaphore = ctx.timeline;
        s.value = value;
        s.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signal_infos.push_back(s);
    }
    for (VkSemaphore sem : signals_) {
        VkSemaphoreSubmitInfo s{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        s.semaphore = sem;
        s.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signal_infos.push_back(s);
    }
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = static_cast<u32>(wait_infos.size());
    si.pWaitSemaphoreInfos = wait_infos.data();
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = static_cast<u32>(signal_infos.size());
    si.pSignalSemaphoreInfos = signal_infos.data();
    const VkResult r = vkQueueSubmit2(ctx.graphics_queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkQueueSubmit2 failed: %s", VkResultName(r));
    }
    ctx.RetireCommandBuffer(cmd_, value);
    scope_.Release(ctx);
    if (const u32 region = region_; region != ~0u) {
        ctx.AddHostOp(value, [c = &ctx, region] { GetDrawDevice(*c).CollectPerf(region); });
    }
    for (auto& s : fences_) {
        s->FenceQueued(value);
    }
    for (auto& fn : after_gpu_) {
        ctx.AddHostOp(value, std::move(fn));
    }
    fences_.clear();
    after_gpu_.clear();
    waits_.clear();
    signals_.clear();
    open_ = false;
    cmd_ = VK_NULL_HANDLE;
    ctx.CollectGarbage();
    Perf().submits.fetch_add(1, std::memory_order_relaxed);
    Perf().submit_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - flush_t0).count()),
                               std::memory_order_relaxed);
    return value;
}

void SubmitSession::CutForHostWait(const std::function<void()>& host_wait) {
    Flush();
    lock_.unlock();
    {
        FirstUse::Scope fu{FirstUse::kHostWait};
        host_wait();
    }
    lock_.lock();
}

// =====================================================================================================
// Executor
// =====================================================================================================

namespace Copy {

bool ResolveRegion(const Texture& t, const std::optional<Guest::TextureViewData>& view, const RegionRef& r,
                   ResolvedRegion& out) {
    using namespace Guest::ViewSet;
    const u32 set = view ? view->set_mask : 0;
    out.level = (set & Levels) ? static_cast<u32>(view->base_level) : 0;
    if (out.level >= t.levels) {
        NVNVK_LOG_ERROR("copy/clear: level %u out of range (%u levels)", out.level, t.levels);
        return false;
    }
    const u32 lw = t.LevelWidth(out.level);
    const u32 lh = t.LevelHeight(out.level);
    const u32 ld = t.LevelDepth(out.level);
    const u32 layer_base = (set & Layers) ? static_cast<u32>(view->min_layer) : 0;
    const u32 layer_total = t.is_3d ? 1 : t.layers;
    const bool one_d_array = static_cast<Nvn::TextureTarget>(t.params.target) == Nvn::TextureTarget::_1D_ARRAY;
    if (r.whole) {
        out.offset = {0, 0, 0};
        out.extent = {lw, lh, t.is_3d ? ld : 1u};
        out.base_layer = layer_base;
        out.layer_count = (set & Layers) ? static_cast<u32>(view->num_layers) : layer_total - layer_base;
        if (t.is_3d) {
            out.base_layer = 0;
            out.layer_count = 1;
        }
    } else {
        const Nvn::CopyRegion& c = r.region;
        out.offset = {c.xoffset, c.yoffset, 0};
        out.extent = {static_cast<u32>(c.width), static_cast<u32>(c.height), 1};
        out.base_layer = layer_base;
        out.layer_count = 1;
        if (t.is_3d) {
            out.offset.z = c.zoffset;
            out.extent.depth = static_cast<u32>(c.depth);
        } else if (one_d_array) {
            out.offset.y = 0;
            out.extent.height = 1;
            out.base_layer = layer_base + static_cast<u32>(c.yoffset);
            out.layer_count = static_cast<u32>(c.height);
        } else if (layer_total > 1) {
            out.base_layer = layer_base + static_cast<u32>(c.zoffset);
            out.layer_count = static_cast<u32>(c.depth);
        }
        if (t.params.target == static_cast<u32>(Nvn::TextureTarget::_1D) ||
            t.params.target == static_cast<u32>(Nvn::TextureTarget::_1D_ARRAY)) {
            out.extent.height = 1;
            out.offset.y = 0;
        }
    }
    if (out.offset.x < 0 || out.offset.y < 0 || out.offset.z < 0 || out.extent.width == 0 || out.extent.height == 0 ||
        out.extent.depth == 0 || out.layer_count == 0 || out.offset.x + out.extent.width > lw ||
        out.offset.y + out.extent.height > lh ||
        (t.is_3d && static_cast<u32>(out.offset.z) + out.extent.depth > ld) ||
        out.base_layer + out.layer_count > layer_total) {
        NVNVK_LOG_ERROR("copy/clear region out of range: off(%d,%d,%d) ext(%u,%u,%u) layers %u+%u in level %u (%ux%ux%u, %u layers)",
                        out.offset.x, out.offset.y, out.offset.z, out.extent.width, out.extent.height, out.extent.depth,
                        out.base_layer, out.layer_count, out.level, lw, lh, ld, layer_total);
        return false;
    }
    return true;
}

VkImageAspectFlags CopyAspect(const Texture& t, const std::optional<Guest::TextureViewData>& view) {
    if (!t.format.info->IsDepthStencil()) {
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
    if (t.aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    const u32 mode = (view && (view->set_mask & Guest::ViewSet::DsMode)) ? view->ds_mode : t.params.ds_mode;
    return mode == static_cast<u32>(Nvn::TextureDepthStencilMode::STENCIL) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                                              : VK_IMAGE_ASPECT_DEPTH_BIT;
}

bool BufferOffsetAligned(const Texture& t, u64 offset) {
    const u64 unit = t.format.info->IsDepthStencil() ? 4 : std::max<u64>(1, t.format.info->bytes_per_block);
    return offset % unit == 0;
}

VkBufferImageCopy MakeBufferImageCopy(const Texture& t, u64 buffer_offset, s64 row_stride, s64 image_stride,
                                       const ResolvedRegion& rr, VkImageAspectFlags aspect) {
    const FormatInfo& f = *t.format.info;
    VkBufferImageCopy c{};
    c.bufferOffset = buffer_offset;
    if (row_stride > 0) {
        c.bufferRowLength = static_cast<u32>(row_stride / f.bytes_per_block) * f.block_w;
        if (image_stride > 0) {
            c.bufferImageHeight = static_cast<u32>(image_stride / row_stride) * f.block_h;
        }
    }
    c.imageSubresource = {aspect, rr.level, rr.base_layer, rr.layer_count};
    c.imageOffset = rr.offset;
    c.imageExtent = rr.extent;
    return c;
}

u64 LinearByteSize(const Texture& t, const ResolvedRegion& rr, s64 row_stride, s64 image_stride) {
    const FormatInfo& f = *t.format.info;
    const u64 blocks_x = BlocksAcross(f, rr.extent.width);
    const u64 blocks_y = BlocksDown(f, rr.extent.height);
    const u64 row = row_stride > 0 ? static_cast<u64>(row_stride) : blocks_x * f.bytes_per_block;
    const u64 image = image_stride > 0 ? static_cast<u64>(image_stride) : row * blocks_y;
    const u64 slices = static_cast<u64>(rr.extent.depth) * rr.layer_count;
    return image * (slices - 1) + row * (blocks_y - 1) + blocks_x * f.bytes_per_block;
}

} // namespace Copy

using namespace Copy;

Executor::Executor(Context& ctx, SubmitSession& session, const DeviceState& device)
    : ctx_(ctx), session_(session), device_(device) {
    static std::atomic<u64> next_serial{1};
    serial_ = next_serial.fetch_add(1, std::memory_order_relaxed);
    dd_ = &GetDrawDevice(ctx);
    s_ = dd_->persistent; // NVN GPU state survives queue submissions
    static const u64 gap_ns = [] {
        // default 1000 us; NVNVK_STREAM_FLUSH_US=0 turns the streaming submission off
        const char* e = ::NvnVk::GetEnv("NVNVK_STREAM_FLUSH_US");
        return (e && *e ? static_cast<u64>(std::atof(e) * 1000.0) : u64{1'000'000});
    }();
    stream_gap_ns_ = gap_ns;
    last_flush_ = std::chrono::steady_clock::now();
}

void Executor::MaybeStreamFlush() {
    // (legacy counters: an open outer occlusion query cannot cross a command buffer; in-pass counters carry their state over)
    if (!stream_gap_ns_ || rendering_ || cond_active_ || (!InPassQueriesEnabled() && queries_ && queries_->active) || !session_.HasOpenCommandBuffer()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_flush_).count()) < stream_gap_ns_) {
        return;
    }
    session_.Flush();
    last_flush_ = std::chrono::steady_clock::now();
    Perf().stream_flushes.fetch_add(1, std::memory_order_relaxed);
}

Executor::~Executor() = default;

void Executor::Run(const CommandList& list) {
    PerfStats& perf = Perf();
    perf.lists_replayed.fetch_add(1, std::memory_order_relaxed);
    perf.cmds_replayed.fetch_add(list.commands.size(), std::memory_order_relaxed);
    MaybeStreamFlush();
    if (!ReplayProfileEnabled()) {
        if (!ReplayOptOn(kOptPrefetch)) {
            for (const Command& c : list.commands) {
                std::visit([this](const auto& cmd) { Do(cmd); }, c);
            }
            return;
        }
        // The lists the game replays every frame are cold in the cache by the time they run again (7 MB of 184-byte commands per frame):
        // the sampling profile put 13 % of the replay thread on the first read of each command and 3 % on the objects the state
        // commands point to. Software prefetch of the next commands (3-4 lines each) and of the pointees of the nearer ones.
        const Command* const cmds = list.commands.data();
        const std::size_t n = list.commands.size();
        constexpr std::size_t kLines = 12, kPointees = 4;
        auto prefetch_cmd = [&](std::size_t j) {
            const char* q = reinterpret_cast<const char*>(cmds + j);
            __builtin_prefetch(q);
            __builtin_prefetch(q + 64);
            __builtin_prefetch(q + 128);
            __builtin_prefetch(q + sizeof(Command) - 1);
        };
        auto prefetch_pointee = [&](std::size_t j) {
            if (const CmdState* st = std::get_if<CmdState>(cmds + j)) {
                if (st->object) __builtin_prefetch(st->object.get());
            }
        };
        for (std::size_t j = 0; j < std::min(n, kLines); ++j) prefetch_cmd(j);
        for (std::size_t j = 0; j < std::min(n, kPointees); ++j) prefetch_pointee(j);
        const bool clear_load = ReplayOptOn(kOptClearLoad);
        for (std::size_t i = 0; i < n; ++i) {
            if (i + kLines < n) prefetch_cmd(i + kLines);
            if (i + kPointees < n) prefetch_pointee(i + kPointees);
            if (clear_load) {
                peek_ = cmds + i + 1;
                peek_n_ = n - i - 1;
            }
            std::visit([this](const auto& cmd) { Do(cmd); }, cmds[i]);
        }
        peek_n_ = 0;
        return;
    }
    ReplayProf& prof = ReplayProfile();
    for (const Command& c : list.commands) {
        const auto t0 = std::chrono::steady_clock::now();
        std::visit([this](const auto& cmd) { Do(cmd); }, c);
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
        prof.kind_ns[c.index()].fetch_add(ns, std::memory_order_relaxed);
        prof.kind_calls[c.index()].fetch_add(1, std::memory_order_relaxed);
    }
}

void Executor::Finish() {
    EndRenderingFor(PassBreak::Finish);
    FlushQueries();
    if (profile_ && !profile_->recs.empty()) {
        session_.AfterGpu([dd = dd_, recs = std::move(profile_->recs)] { dd->ProfileCollect(recs); });
        profile_->recs.clear();
    }
    dd_->persistent = s_;
}

Executor::Resolved Executor::ResolveBuf(const BufRef& ref, bool read, bool write, u64 size) {
    Resolved r;
    if (!ref.Valid()) {
        NVNVK_LOG_ERROR("command references an unresolved/invalid buffer address");
        return r;
    }
    if (ref.pool->kind == MemoryPool::Kind::Mirrored) {
        if (read) {
            ref.pool->RecordUpload(session_.Cmd(), ref.offset, size ? size : ref.size);
            FullMemoryBarrier(session_.Cmd());
        }
        if (write) {
            ref.pool->gpu_written.store(true);
        }
    }
    r.buffer = ref.pool->buffer;
    r.offset = ref.offset;
    r.ok = true;
    return r;
}

void Executor::MarkHazard(u32 kinds, u32 why) {
    barrier_pending_ = true;
    hazard_kinds_ |= kinds;
    if (kinds & kHazardFull) {
        Perf().full_why[why < kWhyCount ? why : 0].fetch_add(1, std::memory_order_relaxed);
    }
}

void Executor::EmitPendingFullBarrier(VkCommandBuffer cmd, u32 site) {
    FullMemoryBarrier(cmd);
    barrier_pending_ = false;
    hazard_kinds_ = 0;
    attach_written_.clear();
    counter_dsts_.clear();
    cond_read_unsynced_ = false;
    Perf().barrier_site[site < 8 ? site : 0].fetch_add(1, std::memory_order_relaxed);
    Perf().barrier_full.fetch_add(1, std::memory_order_relaxed);
}

void Executor::PreTransfer() {
    EndRenderingFor(PassBreak::Transfer);
    if (barrier_pending_) {
        EmitPendingFullBarrier(session_.Cmd());
    }
}

bool Executor::ColorAttachmentOk(const Attachment& a) const {
    if (!a.tex || !(a.tex->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
        NVNVK_LOG_ERROR("render target texture cannot be used as a color attachment (format %s)",
                        a.tex ? a.tex->format.info->name : "<null>");
        return false;
    }
    return true;
}

void Executor::BeginRendering() {
    if (rendering_) {
        return;
    }
    VkCommandBuffer cmd = session_.Cmd();
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState(); // a new VkCommandBuffer: nothing recorded earlier is covered by a dependency in it
    }
    if (s_.color_count == 0 && !s_.depth.tex) {
        NVNVK_LOG_ERROR("render operation without render targets bound");
        return;
    }
    std::array<VkRenderingAttachmentInfo, 8> colors{};
    u32 width = ~0u, height = ~0u, layers = ~0u;
    for (u32 i = 0; i < s_.color_count; ++i) {
        Attachment& a = s_.color[i];
        if (!a.tex) {
            continue; // NVN allows holes in the render target list: unused slot
        }
        if (!ColorAttachmentOk(a)) {
            return;
        }
        width = std::min(width, a.tex->LevelWidth(a.view.base_level));
        height = std::min(height, a.tex->LevelHeight(a.view.base_level));
        layers = std::min(layers, a.view.layer_count);
    }
    if (s_.depth.tex) {
        width = std::min(width, s_.depth.tex->LevelWidth(s_.depth.view.base_level));
        height = std::min(height, s_.depth.tex->LevelHeight(s_.depth.view.base_level));
        layers = std::min(layers, s_.depth.view.layer_count);
    }
    if (width == ~0u) {
        NVNVK_LOG_ERROR("render operation: every bound render target slot is empty");
        return;
    }
    {
        // One barrier: pending memory dependency + attachments to their attachment layouts + every texture an earlier
        // pass left as an attachment (and that this pass does not render to) back to shader-read.
        std::vector<LayoutTransition> tr;
        auto is_current = [&](const Texture* t) {
            if (s_.depth.tex.get() == t) return true;
            for (u32 i = 0; i < s_.color_count; ++i) {
                if (s_.color[i].tex.get() == t) return true;
            }
            return false;
        };
        for (auto it = s_.attached.begin(); it != s_.attached.end();) {
            if (is_current(it->get())) {
                ++it;
            } else {
                tr.push_back({it->get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                it = s_.attached.erase(it);
            }
        }
        auto add_current = [&](const std::shared_ptr<Texture>& t, VkImageLayout layout) {
            tr.push_back({t.get(), layout});
            if (std::find(s_.attached.begin(), s_.attached.end(), t) == s_.attached.end()) {
                s_.attached.push_back(t);
            }
        };
        for (u32 i = 0; i < s_.color_count; ++i) {
            if (s_.color[i].tex) add_current(s_.color[i].tex, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        if (s_.depth.tex) {
            add_current(s_.depth.tex, want_depth_ro_ ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                     : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        }
        // What must precede this pass. Pending writes of other kinds (storage, transfer, transform feedback, query copies, unknown
        // history) keep the global ALL_COMMANDS dependency. When only earlier passes' attachment writes are pending (the usual
        // pass-to-pass case) the dependency is narrowed to the attachment stages, and dropped when this pass attaches none of the
        // textures written since the last barrier (reads of those writes need layout changes, which are in `tr`).
        TransitionBarrier mem = TransitionBarrier::None;
        if (barrier_pending_) {
            // deferred report copies (kHazardCounter) are consumed by conditional draws (the Conditional command ends the pass and
            // marks Full), transfers and dispatches (they emit the full barrier), not by the draws of a pass: they do not force one here
            auto written = [&](const std::shared_ptr<Texture>& t) {
                return t && std::find(attach_written_.begin(), attach_written_.end(), t.get()) != attach_written_.end();
            };
            bool overlap = written(s_.depth.tex);
            for (u32 i = 0; i < s_.color_count && !overlap; ++i) {
                overlap = written(s_.color[i].tex);
            }
            switch (ChoosePassStartBarrier(PreciseBarriersEnabled(), true, hazard_kinds_, overlap, attach_written_.size())) {
            case PassStartBarrier::None: mem = TransitionBarrier::None; break;
            case PassStartBarrier::Attachments: mem = TransitionBarrier::Attachments; break;
            case PassStartBarrier::Full: mem = TransitionBarrier::Full; break;
            }
        }
        TransitionTextures(cmd, tr, mem);
        PerfStats& perf = Perf();
        if (mem == TransitionBarrier::Full) {
            barrier_pending_ = false;
            hazard_kinds_ = 0;
            attach_written_.clear();
            counter_dsts_.clear();
            cond_read_unsynced_ = false;
            perf.barrier_full.fetch_add(1, std::memory_order_relaxed);
            perf.barrier_site[6].fetch_add(1, std::memory_order_relaxed);
        } else if (mem == TransitionBarrier::Attachments) {
            // the attachment writes are covered; deferred report copies stay pending for their own consumers
            hazard_kinds_ &= kHazardCounter;
            barrier_pending_ = hazard_kinds_ != 0;
            attach_written_.clear();
            perf.barrier_attach.fetch_add(1, std::memory_order_relaxed);
        } else if (barrier_pending_) {
            perf.barrier_skipped.fetch_add(1, std::memory_order_relaxed);
        }
        // this pass writes its attachments: tracked until a later barrier covers them
        auto note_written = [&](const std::shared_ptr<Texture>& t) {
            if (t && std::find(attach_written_.begin(), attach_written_.end(), t.get()) == attach_written_.end()) {
                attach_written_.push_back(t.get());
            }
        };
        for (u32 i = 0; i < s_.color_count; ++i) note_written(s_.color[i].tex);
        note_written(s_.depth.tex);
    }
    // the clear folded into this pass begin must cover the whole render area (what vkCmdClearAttachments would have cleared)
    bool full_clear = false;
    if (pend_.active) {
        const VkRect2D r = ScissorForClear(width, height);
        full_clear = r.offset.x == 0 && r.offset.y == 0 && r.extent.width == width && r.extent.height == height;
    }
    for (u32 i = 0; i < s_.color_count; ++i) {
        Attachment& a = s_.color[i];
        VkRenderingAttachmentInfo& ai = colors[i];
        ai = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        if (!a.tex) {
            continue; // VK_NULL_HANDLE view: attachment slot unused
        }
        ai.imageView = a.tex->GetView(a.view);
        ai.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (pend_.active && (pend_.color_mask >> i & 1) && full_clear) {
            ai.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            ai.clearValue.color = pend_.color[i];
            pend_.consumed_color |= 1u << i;
        }
    }
    VkRenderingAttachmentInfo depth_info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo stencil_info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (s_.depth.tex) {
        depth_info.imageView = s_.depth.tex->GetView(s_.depth.view);
        depth_info.imageLayout = want_depth_ro_ ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depth_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        stencil_info = depth_info;
        if (pend_.active && full_clear) {
            if (pend_.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
                depth_info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                depth_info.clearValue.depthStencil = pend_.ds;
                pend_.consumed_aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            if (pend_.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) {
                stencil_info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                stencil_info.clearValue.depthStencil = pend_.ds;
                pend_.consumed_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
        }
        if (s_.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &depth_info;
        if (s_.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &stencil_info;
    }
    render_area_ = {{0, 0}, {width, height}};
    render_layers_ = layers;
    ri.renderArea = render_area_;
    ri.layerCount = layers;
    ri.colorAttachmentCount = s_.color_count;
    ri.pColorAttachments = colors.data();
    vkCmdBeginRendering(cmd, &ri);
    pend_.active = false;
    rendering_ = true;
    depth_ro_pass_ = want_depth_ro_ && s_.depth.tex;
    Perf().passes.fetch_add(1, std::memory_order_relaxed);
    MarkAttachmentsWritten();
    if (dd_->profile_enabled) {
        ProfilePassBegin(cmd);
    }
}

void Executor::MarkAttachmentsWritten() {
    TextureBacking& backing = *Runtime::Get().texture_backing;
    for (u32 i = 0; i < s_.color_count; ++i) {
        if (s_.color[i].tex) {
            backing.MarkGpuWritten(*s_.color[i].tex);
            keep_.push_back(s_.color[i].tex);
        }
    }
    if (s_.depth.tex) {
        backing.MarkGpuWritten(*s_.depth.tex);
        keep_.push_back(s_.depth.tex);
    }
}

void Executor::NoteGpuWrite(Texture& tex) {
    Runtime::Get().texture_backing->MarkGpuWritten(tex);
}

void Executor::PrepareTextureRead(Texture& tex, VkImageLayout layout) {
    VkCommandBuffer cmd = session_.Cmd();
    Runtime::Get().texture_backing->EnsureUpToDate(tex, cmd, session_.Scope(), layout);
}

void Executor::EndRenderingFor(PassBreak reason) {
    if (rendering_) {
        Perf().breaks[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
        EndRendering();
    }
}

void Executor::EndRendering() {
    if (!rendering_) {
        return;
    }
    if (dd_->profile_enabled) {
        ProfilePassEnd(session_.Cmd());
    }
    // anything but attachment writes behind this pass (transform feedback, storage writes of its draws) keeps the global dependency
    const bool xfb_touched = xfb_host_active_ || xfb_counters_in_pass_ || !xfb_written_.empty();
    const bool other_writes = xfb_touched || shader_writes_pending_;
    if (xfb_host_active_) {
        // a capture cannot outlive the render pass: counters (game's buffer for buffer 0) keep the offsets, the next draw resumes
        EndXfbHost(session_.Cmd(), s_.xfb_counter.Valid() ? &s_.xfb_counter : nullptr);
    }
    xfb_counters_in_pass_ = false;
    xfb_written_.clear();
    xfb_lo_ = ~0ull;
    xfb_hi_ = 0;
    XfbTrace('|');
    if (queries_ && queries_->seg_open) {
        // an occlusion segment begun inside this pass ends inside it
        vkCmdEndQuery(session_.Cmd(), dd_->occlusion_pool, queries_->seg_slot);
        queries_->seg_open = false;
    }
    vkCmdEndRendering(session_.Cmd());
    rendering_ = false;
    if (!PreciseBarriersEnabled()) {
        MarkHazard(kHazardFull, kWhyNoPrecise);
    } else if (other_writes) {
        MarkHazard(kHazardFull, xfb_touched ? kWhyXfb : kWhyShaderWrites);
    } else {
        MarkHazard(kHazardAttach);
    }
    FlushPendingCounters();
}

VkRect2D Executor::ScissorForClear(u32 width, u32 height) const {
    // [INFERENCE] NVN clears honour the scissor rectangle (GL semantics); with no scissor set: whole target.
    if (!s_.scissor_set || s_.scissor_count == 0) {
        return {{0, 0}, {width, height}};
    }
    const GfxState::Rect& r = s_.scissors[0];
    const s32 x0 = std::clamp(r.x, 0, static_cast<s32>(width));
    const s32 y0 = std::clamp(r.y, 0, static_cast<s32>(height));
    const s32 x1 = std::clamp(r.x + r.w, 0, static_cast<s32>(width));
    const s32 y1 = std::clamp(r.y + r.h, 0, static_cast<s32>(height));
    return {{x0, y0}, {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}};
}

// ---- command handlers ------------------------------------------------------------------------------

void Executor::Do(const CmdSetRenderTargets& c) {
    const RenderTargetRefs& refs = *c.targets;
    std::array<Attachment, 8> color{};
    for (u32 i = 0; i < 8; ++i) {
        if (i < c.count && refs.color[i].tex) {
            color[i].tex = refs.color[i].tex;
            color[i].view = refs.color[i].tex->MakeView(refs.color[i].view ? &*refs.color[i].view : nullptr, ViewPurpose::Attachment);
        }
    }
    Attachment depth;
    if (refs.depth_stencil.tex) {
        depth.tex = refs.depth_stencil.tex;
        depth.view = depth.tex->MakeView(refs.depth_stencil.view ? &*refs.depth_stencil.view : nullptr, ViewPurpose::Attachment);
        depth.view.aspect = depth.tex->aspect; // attachments always bind every aspect
    }
    // The game re-sets its render targets in nearly every small command buffer: identical targets keep the render pass.
    auto same = [](const Attachment& a, const Attachment& b) {
        return a.tex == b.tex && (!a.tex || a.view.Key() == b.view.Key());
    };
    bool identical = s_.color_count == c.count && same(s_.depth, depth);
    for (u32 i = 0; identical && i < 8; ++i) {
        identical = same(s_.color[i], color[i]);
    }
    if (identical) {
        return;
    }
    EndRenderingFor(PassBreak::SetRenderTargets);
    ++s_.rt_version;
    want_depth_ro_ = false;
    s_.color_count = c.count;
    s_.color = std::move(color);
    s_.depth = std::move(depth);
    ++dyn_gen_;
    MaybeStreamFlush(); // a pass just ended: a natural place to hand the work so far to the GPU
}

VkImageAspectFlags Executor::DepthClearAspects(const CmdClearDepthStencil& c) const {
    VkImageAspectFlags aspects = 0;
    if (!s_.depth.tex) {
        return 0;
    }
    if (c.depth_mask && (s_.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (c.stencil_mask && (s_.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) && (c.stencil_mask & 0xFF) == 0xFF) {
        aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return aspects;
}

void Executor::GatherClears(const CmdClearColor* color, const CmdClearDepthStencil* depth) {
    pend_ = {};
    if (!ReplayOptOn(kOptClearLoad)) {
        return;
    }
    auto add_color = [&](const CmdClearColor& c) {
        if (c.index >= s_.color_count || !s_.color[c.index].tex || (c.mask & 0xF) != 0xF) return false;
        pend_.color_mask |= 1u << c.index;
        pend_.color[c.index] = c.value.value;
        return true;
    };
    auto add_depth = [&](const CmdClearDepthStencil& c) {
        const VkImageAspectFlags a = DepthClearAspects(c);
        if (!a) return false;
        pend_.aspects |= a;
        pend_.ds = {c.depth, c.stencil};
        return true;
    };
    bool ok = color ? add_color(*color) : add_depth(*depth);
    // directly following clears (no command in between, so the state they read is the same) join the pass begin
    for (std::size_t j = 0; ok && j < peek_n_; ++j) {
        if (const auto* cc = std::get_if<CmdClearColor>(peek_ + j)) {
            ok = add_color(*cc);
        } else if (const auto* cd = std::get_if<CmdClearDepthStencil>(peek_ + j)) {
            // a second depth/stencil clear with another value would need per-aspect values: only fold one
            ok = !pend_.aspects && add_depth(*cd);
        } else {
            break;
        }
    }
    pend_.active = ok && (pend_.color_mask || pend_.aspects);
}

void Executor::Do(const CmdClearColor& c) {
    if (c.index >= s_.color_count || !s_.color[c.index].tex) {
        NVNVK_LOG_ERROR("nvnCommandBufferClearColor: render target %u is not bound", c.index);
        return;
    }
    if ((c.mask & 0xF) == 0) {
        return;
    }
    if ((c.mask & 0xF) != 0xF) {
        ReportNotImplementedFeature("nvnCommandBufferClearColor*", "partial channel mask (needs a masked draw)");
        return;
    }
    if (!rendering_) {
        want_depth_ro_ = false;
        GatherClears(&c, nullptr);
    }
    BeginRendering();
    pend_.active = false;
    if (!rendering_) {
        return;
    }
    if (pend_.consumed_color >> c.index & 1) {
        pend_.consumed_color &= ~(1u << c.index); // done by the loadOp of this pass
        return;
    }
    const Attachment& a = s_.color[c.index];
    VkClearAttachment ca{};
    ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ca.colorAttachment = c.index;
    ca.clearValue.color = c.value.value;
    VkClearRect cr{};
    cr.rect = ScissorForClear(render_area_.extent.width, render_area_.extent.height);
    cr.baseArrayLayer = 0;
    cr.layerCount = render_layers_;
    if (cr.rect.extent.width && cr.rect.extent.height) {
        vkCmdClearAttachments(session_.Cmd(), 1, &ca, 1, &cr);
    }
    (void)a;
}

void Executor::Do(const CmdClearDepthStencil& c) {
    if (!s_.depth.tex) {
        NVNVK_LOG_ERROR("nvnCommandBufferClearDepthStencil: no depth/stencil target bound");
        return;
    }
    VkImageAspectFlags aspects = 0;
    if (c.depth_mask && (s_.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (c.stencil_mask && (s_.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT)) {
        if ((c.stencil_mask & 0xFF) != 0xFF) {
            ReportNotImplementedFeature("nvnCommandBufferClearDepthStencil", "partial stencil mask");
        } else {
            aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
    }
    if (!aspects) {
        return;
    }
    if (depth_ro_pass_) {
        EndRenderingFor(PassBreak::TextureLayout); // the pass holds the depth buffer read-only (sampled by a draw)
    }
    want_depth_ro_ = false;
    if (!rendering_) {
        GatherClears(nullptr, &c);
    }
    BeginRendering();
    pend_.active = false;
    if (!rendering_) {
        return;
    }
    {
        const VkImageAspectFlags done = aspects & pend_.consumed_aspects;
        pend_.consumed_aspects &= ~aspects;
        aspects &= ~done;
        if (!aspects) {
            return; // done by the loadOps of this pass
        }
    }
    VkClearAttachment ca{};
    ca.aspectMask = aspects;
    ca.clearValue.depthStencil = {c.depth, c.stencil};
    VkClearRect cr{};
    cr.rect = ScissorForClear(render_area_.extent.width, render_area_.extent.height);
    cr.layerCount = render_layers_;
    if (cr.rect.extent.width && cr.rect.extent.height) {
        vkCmdClearAttachments(session_.Cmd(), 1, &ca, 1, &cr);
    }
}

void Executor::Do(const CmdClearTexture& c) {
    Texture& t = *c.dst.tex;
    if ((c.mask & 0xF) == 0) {
        return;
    }
    if ((c.mask & 0xF) != 0xF) {
        ReportNotImplementedFeature("nvnCommandBufferClearTexture*", "partial channel mask (needs a masked draw)");
        return;
    }
    const bool ds = t.format.info->IsDepthStencil();
    if (!(t.usage & (ds ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))) {
        ReportNotImplementedFeature("nvnCommandBufferClearTexture*", "texture format is not renderable");
        return;
    }
    ResolvedRegion rr;
    if (!ResolveRegion(t, c.dst.view, c.region, rr)) {
        return;
    }
    PreTransfer();
    VkCommandBuffer cmd = session_.Cmd();
    NoteGpuWrite(t);
    TransitionTexture(cmd, t, ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                  : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    ViewParams vp = t.MakeView(c.dst.view ? &*c.dst.view : nullptr, ViewPurpose::Attachment);
    vp.base_level = rr.level;
    vp.level_count = 1;
    vp.base_layer = t.is_3d ? static_cast<u32>(rr.offset.z) : rr.base_layer;
    vp.layer_count = t.is_3d ? rr.extent.depth : rr.layer_count;
    if (ds) vp.aspect = t.aspect;

    VkRenderingAttachmentInfo ai{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ai.imageView = t.GetView(vp);
    ai.imageLayout = ds ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ai.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ai.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{rr.offset.x, rr.offset.y}, {rr.extent.width, rr.extent.height}};
    ri.layerCount = vp.layer_count;
    VkRenderingAttachmentInfo stencil_ai = ai;
    if (ds) {
        if (t.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ri.pDepthAttachment = &ai;
        if (t.aspect & VK_IMAGE_ASPECT_STENCIL_BIT) ri.pStencilAttachment = &stencil_ai;
    } else {
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ai;
    }
    vkCmdBeginRendering(cmd, &ri);
    VkClearAttachment ca{};
    VkClearRect cr{};
    cr.rect = ri.renderArea;
    cr.layerCount = vp.layer_count;
    if (ds) {
        ca.aspectMask = t.aspect;
        // [INFERENCE] depth/stencil textures cleared through ClearTexture*: color[0] = depth, color[1] = stencil.
        const u32 stencil = c.value.kind == ClearValue::Kind::Float ? static_cast<u32>(c.value.value.float32[1])
                                                                     : c.value.value.uint32[1];
        ca.clearValue.depthStencil = {c.value.value.float32[0], stencil};
    } else {
        ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ca.colorAttachment = 0;
        ca.clearValue.color = c.value.value;
    }
    vkCmdClearAttachments(cmd, 1, &ca, 1, &cr);
    vkCmdEndRendering(cmd);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdClearBuffer& c) {
    PreTransfer();
    const Resolved r = ResolveBuf(c.dst, false, true, c.dst.size);
    if (!r.ok) return;
    if (c.dst.size % 4 || r.offset % 4) {
        NVNVK_LOG_ERROR("nvnCommandBufferClearBuffer: offset/size must be 4-byte aligned");
        return;
    }
    vkCmdFillBuffer(session_.Cmd(), r.buffer, r.offset, c.dst.size, c.value);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdCopyBufferToBuffer& c) {
    PreTransfer();
    const Resolved s = ResolveBuf(c.src, true, false, c.size);
    const Resolved d = ResolveBuf(c.dst, false, true, c.size);
    if (!s.ok || !d.ok) return;
    VkBufferCopy region{s.offset, d.offset, c.size};
    vkCmdCopyBuffer(session_.Cmd(), s.buffer, d.buffer, 1, &region);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdCopyBufferToTexture& c) {
    Texture& t = *c.dst.tex;
    if (t.format.needs_decode) {
        ReportNotImplementedFeature("nvnCommandBufferCopyBufferToTexture", "ASTC/BC upload to a decoded fallback texture");
        return;
    }
    ResolvedRegion rr;
    if (!ResolveRegion(t, c.dst.view, c.region, rr)) return;
    if (!BufferOffsetAligned(t, c.src.offset)) {
        ReportNotImplementedFeature("nvnCommandBufferCopyBufferToTexture", "unaligned buffer offset");
        return;
    }
    PreTransfer();
    const Resolved s = ResolveBuf(c.src, true, false, 0);
    if (!s.ok) return;
    VkCommandBuffer cmd = session_.Cmd();
    // A partial copy keeps the rest of the image: bring CPU-written texels over first, then the GPU owns the content.
    PrepareTextureRead(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    NoteGpuWrite(t);
    TransitionTexture(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkBufferImageCopy region = MakeBufferImageCopy(t, s.offset, c.row_stride, c.image_stride, rr,
                                                          CopyAspect(t, c.dst.view));
    vkCmdCopyBufferToImage(cmd, s.buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdCopyTextureToBuffer& c) {
    Texture& t = *c.src.tex;
    if (t.format.needs_decode) {
        ReportNotImplementedFeature("nvnCommandBufferCopyTextureToBuffer", "decoded fallback texture");
        return;
    }
    ResolvedRegion rr;
    if (!ResolveRegion(t, c.src.view, c.region, rr)) return;
    if (!BufferOffsetAligned(t, c.dst.offset)) {
        ReportNotImplementedFeature("nvnCommandBufferCopyTextureToBuffer", "unaligned buffer offset");
        return;
    }
    PreTransfer();
    const Resolved d = ResolveBuf(c.dst, false, true, 0);
    if (!d.ok) return;
    VkCommandBuffer cmd = session_.Cmd();
    PrepareTextureRead(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    TransitionTexture(cmd, t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const VkBufferImageCopy region = MakeBufferImageCopy(t, d.offset, c.row_stride, c.image_stride, rr,
                                                          CopyAspect(t, c.src.view));
    vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.buffer, 1, &region);
    MarkHazard(kHazardFull);
}

namespace {

/// NVN format a copy reads / writes `t` with: the view's format when the view sets one.
const FormatInfo* CopyFormatInfo(const Texture& t, const std::optional<Guest::TextureViewData>& view) {
    if (view && (view->set_mask & Guest::ViewSet::Format)) {
        if (const FormatInfo* f = GetFormatInfo(view->format)) {
            return f;
        }
    }
    return t.format.info;
}

bool SrgbCopyConversionOn() {
    static const bool on = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_SRGB_COPY");
        return !(e && e[0] == '0');
    }();
    return on;
}

void TransferBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags2 src_access,
                     VkAccessFlags2 dst_access, u32 layers) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

void Executor::Do(const CmdCopyTextureToTexture& c) {
    Texture& s = *c.src.tex;
    Texture& d = *c.dst.tex;
    if (s.format.needs_decode || d.format.needs_decode) {
        ReportNotImplementedFeature("nvnCommandBufferCopyTextureToTexture", "decoded fallback texture");
        return;
    }
    ResolvedRegion sr, dr;
    if (!ResolveRegion(s, c.src.view, c.src_region, sr) || !ResolveRegion(d, c.dst.view, c.dst_region, dr)) return;
    if (s.is_3d != d.is_3d) {
        ReportNotImplementedFeature("nvnCommandBufferCopyTextureToTexture", "3D <-> array copies");
        return;
    }
    PreTransfer();
    VkCommandBuffer cmd = session_.Cmd();
    const bool same_size = sr.extent.width == dr.extent.width && sr.extent.height == dr.extent.height &&
                           sr.extent.depth == dr.extent.depth && sr.layer_count == dr.layer_count;
    const bool mirrored = (c.flags & (static_cast<u32>(Nvn::CopyFlags::MIRROR_X_BIT) |
                                      static_cast<u32>(Nvn::CopyFlags::MIRROR_Y_BIT) |
                                      static_cast<u32>(Nvn::CopyFlags::MIRROR_Z_BIT))) != 0;
    const bool linear = (c.flags & static_cast<u32>(Nvn::CopyFlags::LINEAR_FILTER_BIT)) != 0;
    const bool direct = same_size && !mirrored && s.format.image == d.format.image &&
                        s.samples == d.samples;
    PrepareTextureRead(s, &s == &d ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    if (&s != &d && !same_size) {
        PrepareTextureRead(d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL); // partial / scaled write keeps part of the destination
    }
    NoteGpuWrite(d);
    if (&s == &d) {
        TransitionTexture(cmd, s, VK_IMAGE_LAYOUT_GENERAL);
    } else {
        TransitionTexture(cmd, s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        TransitionTexture(cmd, d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    }
    const VkImageLayout src_layout = &s == &d ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout dst_layout = &s == &d ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    // sRGB textures are UNORM images, so the plain paths below move raw bytes. A copy between an sRGB and a linear format converts
    // instead (decode the sRGB source, encode into the sRGB destination), as Eden's emulation of the copy (2D engine blit between
    // views of the two formats) does; measured on EoW, whose last step of a frame copies an R11G11B10F target into the RGBA8_SRGB
    // window texture: raw bytes gave a picture darker by exactly the sRGB curve. vkCmdBlitImage converts with the *image* formats,
    // so the sRGB side goes through a scratch image created with the sRGB format (raw copy to / from the texture). Off-switch:
    // NVNVK_SRGB_COPY=0.
    const FormatInfo* sfi = CopyFormatInfo(s, c.src.view);
    const FormatInfo* dfi = CopyFormatInfo(d, c.dst.view);
    const bool srgb_convert = SrgbCopyConversionOn() && &s != &d && sfi->HasSrgbView() != dfi->HasSrgbView() &&
                              !sfi->IsCompressed() && !dfi->IsCompressed() && !sfi->IsDepthStencil() &&
                              !dfi->IsDepthStencil() && s.samples == VK_SAMPLE_COUNT_1_BIT &&
                              d.samples == VK_SAMPLE_COUNT_1_BIT && sr.layer_count == dr.layer_count;
    if (srgb_convert) {
        const bool to_srgb = dfi->HasSrgbView();
        const Texture& st = to_srgb ? d : s; // the sRGB side
        const FormatInfo* sinfo = to_srgb ? dfi : sfi;
        const ResolvedRegion& srr = to_srgb ? dr : sr;
        const VkFormat scratch_format = sinfo == st.format.info ? st.format.view : sinfo->view;
        const VkImage scratch =
            GetDrawDevice(ctx_).TransferScratch(scratch_format, srr.extent, srr.layer_count, session_.RetireValue());
        if (scratch != VK_NULL_HANDLE) {
            const u32 layers = srr.layer_count;
            const VkOffset3D zero{};
            const VkOffset3D scratch_end{static_cast<s32>(srr.extent.width), static_cast<s32>(srr.extent.height),
                                         static_cast<s32>(srr.extent.depth)};
            // WAR/WAW against the previous use of the scratch image (same queue: the barrier orders earlier submissions too)
            TransferBarrier(cmd, scratch, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, layers);
            VkImageBlit blit{};
            VkImageCopy copy{};
            VkOffset3D d0 = to_srgb ? zero : dr.offset;
            VkOffset3D d1 = to_srgb ? scratch_end
                                    : VkOffset3D{dr.offset.x + static_cast<s32>(dr.extent.width),
                                                 dr.offset.y + static_cast<s32>(dr.extent.height),
                                                 dr.offset.z + static_cast<s32>(dr.extent.depth)};
            if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_X_BIT)) std::swap(d0.x, d1.x);
            if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_Y_BIT)) std::swap(d0.y, d1.y);
            if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_Z_BIT)) std::swap(d0.z, d1.z);
            blit.dstOffsets[0] = d0;
            blit.dstOffsets[1] = d1;
            const VkFilter filter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            if (to_srgb) {
                // texture -> scratch (blit: converts, scales, mirrors) -> destination texture (raw copy)
                blit.srcSubresource = {s.aspect, sr.level, sr.base_layer, sr.layer_count};
                blit.srcOffsets[0] = sr.offset;
                blit.srcOffsets[1] = {sr.offset.x + static_cast<s32>(sr.extent.width), sr.offset.y + static_cast<s32>(sr.extent.height),
                                      sr.offset.z + static_cast<s32>(sr.extent.depth)};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                vkCmdBlitImage(cmd, s.image, src_layout, scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, filter);
                TransferBarrier(cmd, scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, layers);
                copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                copy.dstSubresource = {d.aspect, dr.level, dr.base_layer, dr.layer_count};
                copy.dstOffset = dr.offset;
                copy.extent = dr.extent;
                vkCmdCopyImage(cmd, scratch, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.image, dst_layout, 1, &copy);
            } else {
                // source texture -> scratch (raw copy) -> destination (blit: converts, scales, mirrors)
                copy.srcSubresource = {s.aspect, sr.level, sr.base_layer, sr.layer_count};
                copy.srcOffset = sr.offset;
                copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                copy.extent = sr.extent;
                vkCmdCopyImage(cmd, s.image, src_layout, scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                TransferBarrier(cmd, scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, layers);
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                blit.srcOffsets[0] = zero;
                blit.srcOffsets[1] = scratch_end;
                blit.dstSubresource = {d.aspect, dr.level, dr.base_layer, dr.layer_count};
                vkCmdBlitImage(cmd, scratch, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.image, dst_layout, 1, &blit, filter);
            }
            MarkHazard(kHazardFull);
            return;
        }
    }
    if (direct) {
        VkImageCopy region{};
        region.srcSubresource = {s.aspect, sr.level, sr.base_layer, sr.layer_count};
        region.srcOffset = sr.offset;
        region.dstSubresource = {d.aspect, dr.level, dr.base_layer, dr.layer_count};
        region.dstOffset = dr.offset;
        region.extent = sr.extent;
        vkCmdCopyImage(cmd, s.image, src_layout, d.image, dst_layout, 1, &region);
    } else {
        if (s.samples != VK_SAMPLE_COUNT_1_BIT || d.samples != VK_SAMPLE_COUNT_1_BIT) {
            ReportNotImplementedFeature("nvnCommandBufferCopyTextureToTexture", "scaled/converting multisample copy");
            return;
        }
        if (sr.layer_count != dr.layer_count) {
            NVNVK_LOG_ERROR("blit between different layer counts (%u vs %u)", sr.layer_count, dr.layer_count);
            return;
        }
        VkImageBlit region{};
        region.srcSubresource = {s.aspect, sr.level, sr.base_layer, sr.layer_count};
        region.dstSubresource = {d.aspect, dr.level, dr.base_layer, dr.layer_count};
        VkOffset3D s0 = sr.offset;
        VkOffset3D s1 = {sr.offset.x + static_cast<s32>(sr.extent.width), sr.offset.y + static_cast<s32>(sr.extent.height),
                         sr.offset.z + static_cast<s32>(sr.extent.depth)};
        VkOffset3D d0 = dr.offset;
        VkOffset3D d1 = {dr.offset.x + static_cast<s32>(dr.extent.width), dr.offset.y + static_cast<s32>(dr.extent.height),
                         dr.offset.z + static_cast<s32>(dr.extent.depth)};
        if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_X_BIT)) std::swap(d0.x, d1.x);
        if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_Y_BIT)) std::swap(d0.y, d1.y);
        if (c.flags & static_cast<u32>(Nvn::CopyFlags::MIRROR_Z_BIT)) std::swap(d0.z, d1.z);
        region.srcOffsets[0] = s0;
        region.srcOffsets[1] = s1;
        region.dstOffsets[0] = d0;
        region.dstOffsets[1] = d1;
        const bool filterable = linear && !s.format.info->IsDepthStencil();
        vkCmdBlitImage(cmd, s.image, src_layout, d.image, dst_layout, 1, &region,
                       filterable ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdDownsample& c) {
    Texture& s = *c.src.tex;
    Texture& d = *c.dst.tex;
    if (s.samples == VK_SAMPLE_COUNT_1_BIT || d.samples != VK_SAMPLE_COUNT_1_BIT || s.width != d.width ||
        s.height != d.height) {
        NVNVK_LOG_ERROR("nvnCommandBufferDownsample: need a multisampled source and a same-size single-sample destination");
        return;
    }
    PreTransfer();
    VkCommandBuffer cmd = session_.Cmd();
    NoteGpuWrite(d);
    TransitionTexture(cmd, s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    TransitionTexture(cmd, d, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageResolve region{};
    const u32 layers = std::min(s.layers, d.layers);
    region.srcSubresource = {s.aspect, 0, 0, layers};
    region.dstSubresource = {d.aspect, 0, 0, layers};
    region.extent = {s.width, s.height, 1};
    vkCmdResolveImage(cmd, s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                      &region);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdBarrier& c) {
    // NVN barrier bits: primitive / fragment order and texture invalidation are covered by the layout transitions and the
    // render pass boundaries the replay emits anyway; what a barrier adds is the ordering of *shader writes* (storage
    // buffers / images written by a draw or dispatch) before later reads. Only then is a render pass broken here.
    pending_barrier_bits_ |= c.bits;
    XfbTrace('b');
    if (shader_writes_pending_) {
        EndRenderingFor(PassBreak::Barrier);
        EmitPendingFullBarrier(session_.Cmd(), 1);
        Perf().pipeline_barriers.fetch_add(1, std::memory_order_relaxed);
        shader_writes_pending_ = false;
    }
}

void Executor::Do(const CmdFenceSync& c) {
    session_.Cmd();
    session_.NoteFence(c.sync);
}

void Executor::Do(const CmdWaitSync& c) {
    EndRenderingFor(PassBreak::Wait);
    FlushQueries();
    if (!c.sync->IsFenced()) {
        std::shared_ptr<Sync> sync = c.sync;
        session_.CutForHostWait([sync] { sync->WaitFenced(); });
    }
    EmitPendingFullBarrier(session_.Cmd(), 2);
}

void Executor::Do(const CmdSignalEvent& c) {
    session_.Cmd();
    session_.AfterGpu([ev = c.event, mode = c.mode, value = c.value] { ev->Signal(mode, value); });
}

void Executor::Do(const CmdWaitEvent& c) {
    EndRenderingFor(PassBreak::Wait);
    FlushQueries();
    std::shared_ptr<Event> ev = c.event;
    const auto mode = c.mode;
    const u32 value = c.value;
    session_.CutForHostWait([ev, mode, value] { ev->Wait(mode, value); });
    EmitPendingFullBarrier(session_.Cmd(), 2);
}

void Executor::Do(const CmdUpdateBuffer& c) {
    PreTransfer();
    const Resolved r = ResolveBuf(c.dst, false, true, c.data.size());
    if (!r.ok) return;
    if (c.data.size() % 4 || r.offset % 4) {
        NVNVK_LOG_ERROR("nvnCommandBufferUpdateUniformBuffer: offset/size must be 4-byte aligned");
        return;
    }
    VkCommandBuffer cmd = session_.Cmd();
    for (std::size_t done = 0; done < c.data.size();) {
        const std::size_t n = std::min<std::size_t>(65536, c.data.size() - done);
        vkCmdUpdateBuffer(cmd, r.buffer, r.offset + done, n, c.data.data() + done);
        done += n;
    }
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdReportValue& c) {
    PreTransfer();
    const Resolved r = ResolveBuf(c.dst, false, true, 4);
    if (!r.ok) return;
    vkCmdUpdateBuffer(session_.Cmd(), r.buffer, r.offset, 4, &c.value);
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdSetViewports& c) {
    ++dyn_gen_;
    for (std::size_t i = 0; i < c.rects.size() && c.first + i < s_.viewports.size(); ++i) {
        s_.viewports[c.first + i] = c.rects[i];
    }
    s_.viewport_count = std::max<u32>(s_.viewport_count, std::min<u32>(16, c.first + static_cast<u32>(c.rects.size())));
}

void Executor::Do(const CmdSetScissors& c) {
    ++dyn_gen_;
    for (std::size_t i = 0; i < c.rects.size() && c.first + i < s_.scissors.size(); ++i) {
        s_.scissors[c.first + i] = {c.rects[i][0], c.rects[i][1], c.rects[i][2], c.rects[i][3]};
    }
    s_.scissor_count = std::max<u32>(s_.scissor_count, std::min<u32>(16, c.first + static_cast<u32>(c.rects.size())));
    s_.scissor_set = true;
}

void Executor::Do(const CmdSetDepthRanges& c) {
    ++dyn_gen_;
    for (std::size_t i = 0; i < c.ranges.size() && c.first + i < s_.depth_ranges.size(); ++i) {
        s_.depth_ranges[c.first + i] = c.ranges[i];
    }
}

void Executor::Do(const CmdCallCommands& c) {
    Run(*c.list);
}

} // namespace NvnVk
