// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVN transform feedback on VK_EXT_transform_feedback (design and evidence: docs/nvn-layer.md).
//
// NVN state                                   Vulkan
//   BindTransformFeedbackBuffer(i, addr, size)  GfxState::xfb_binding[i]; bound (vkCmdBindTransformFeedbackBuffersEXT) when
//                                               the capture is opened
//   Begin/Pause/Resume/End(counters)            logical state in GfxState; the Vulkan capture is opened lazily by the first
//                                               draw whose vertex program declares a stream-out layout (SyncXfbForDraw) inside
//                                               the draw's render pass and closed when the NVN capture ends, pauses, or the
//                                               render pass ends (then it is resumed from the counters in the next pass)
//   counters (4 bytes: bytes written into       the Vulkan counter buffer of buffer 0. Counters of buffers 1..3 live in the
//   buffer 0)                                   scratch buffer. Begin starts at byte 0 (no counter read), End/Pause write
//   DrawTransformFeedback(mode, counters)       vkCmdDrawIndirectByteCountEXT (vertex count = counter / stride of buffer 0)
//
// Where the stream-out layout comes from: the control section of the program (program_abi.h), translated into
// XfbBuffer/XfbStride/Offset decorations of the vertex shader (translator.cpp).

#include "nvn_vk_env.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "nvn_vk_draw.h"
#include "nvn_vk_executor.h"
#include "program/program_backend.h"

namespace NvnVk {

namespace {

void ReportXfbOnce(const char* key, const char* what) {
    static std::mutex m;
    static std::vector<std::string> seen;
    std::scoped_lock lock{m};
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) {
        return;
    }
    seen.emplace_back(key);
    NVNVK_LOG_ERROR("transform feedback: %s (reported once)", what);
}

/// Stream-out layout declared by the last vertex-processing stage of the bound programs, nullptr when there is none.
const Shaders::XfbLayout* BoundLayout(const GfxState& s) {
    for (const Shaders::StageSlot slot :
         {Shaders::StageSlot::Geometry, Shaders::StageSlot::TessEval, Shaders::StageSlot::Vertex}) {
        const auto& prog = s.programs[static_cast<u32>(slot)];
        if (!prog) continue;
        // raw pointer: no reference count traffic per call (the program keeps its backend data alive)
        const auto* data = static_cast<const Shaders::ProgramData*>(prog->backend_data.get());
        if (!data) continue;
        const auto& stage = data->stages[static_cast<u32>(slot)];
        if (stage) return &stage->blob->info.xfb;
    }
    return nullptr;
}

bool CounterUsable(const BufRef& ref) {
    return ref.Valid() && ref.pool->kind != MemoryPool::Kind::Mirrored && (ref.offset & 3) == 0;
}

} // namespace

void XfbTrace(char event) {
    static const bool enabled = ::NvnVk::GetEnv("NVNVK_XFB_TRACE") != nullptr;
    if (!enabled) {
        return;
    }
    static std::mutex m;
    static std::string line;
    static u64 lines = 0;
    static bool started = false;
    std::scoped_lock lock{m};
    started = started || event == 'B';
    if (!started) {
        return;
    }
    line += event;
    if (line.size() >= 160 && lines < 400) {
        ++lines;
        NVNVK_LOG_INFO("xfb-trace: %s", line.c_str());
        line.clear();
    } else if (line.size() >= 160) {
        line.clear();
    }
}

void Executor::BeginXfbHost(VkCommandBuffer cmd, const Shaders::XfbLayout& layout) {
    u32 slots = 0;
    for (u32 k = 0; k < Shaders::kXfbBuffers; ++k) {
        if (layout.buffers[k].active) slots = k + 1;
    }
    if (slots == 0) {
        return;
    }
    std::array<VkBuffer, 4> buffers{};
    std::array<VkDeviceSize, 4> offsets{}, sizes{};
    for (u32 k = 0; k < slots; ++k) {
        buffers[k] = dd_->XfbScratch();
        offsets[k] = DrawDevice::kXfbSinkOffset;
        sizes[k] = DrawDevice::kXfbSinkSize;
        if (!layout.buffers[k].active) continue;
        const GfxState::XfbBinding& b = s_.xfb_binding[k];
        const bool usable = b.pool && b.pool->HasBuffer() && b.pool->kind != MemoryPool::Kind::Mirrored && b.size >= 4 &&
                            (b.offset & 3) == 0 && b.offset < b.pool->size;
        if (usable) {
            buffers[k] = b.pool->buffer;
            offsets[k] = b.offset;
            sizes[k] = std::min<u64>(b.size, b.pool->size - b.offset) & ~u64{3};
            keep_.push_back(b.pool);
        } else {
            ReportXfbOnce("buffer", "a program captures into a buffer index with no usable bound transform feedback buffer "
                                    "(unbound, mirrored pool or misaligned): the data goes to a scratch sink");
        }
    }
    // A capture resuming from byte counts needs them to be visible: they were written by an earlier pass (the pass end emitted
    // the memory barrier) unless this pass wrote them itself.
    if (s_.xfb_counts_valid && xfb_counters_in_pass_) {
        EndRenderingFor(PassBreak::Other);
        BeginRendering();
        if (!rendering_) {
            return;
        }
        cmd = session_.Cmd();
    }
    dd_->bind_xfb_buffers(cmd, 0, slots, buffers.data(), offsets.data(), sizes.data());
    std::array<VkBuffer, 4> counters{};
    std::array<VkDeviceSize, 4> counter_offsets{};
    if (s_.xfb_counts_valid) {
        for (u32 k = 0; k < slots; ++k) {
            counters[k] = dd_->XfbScratch();
            counter_offsets[k] = k * DrawDevice::kXfbCounterSlot;
        }
        if (s_.xfb_slot0_in_game && CounterUsable(s_.xfb_counter)) {
            counters[0] = s_.xfb_counter.pool->buffer;
            counter_offsets[0] = s_.xfb_counter.offset;
        }
    }
    dd_->begin_xfb(cmd, 0, slots, s_.xfb_counts_valid ? counters.data() : nullptr,
                   s_.xfb_counts_valid ? counter_offsets.data() : nullptr);
    xfb_host_active_ = true;
    xfb_host_layout_ = layout;
    shader_writes_pending_ = true; // a Barrier after captured draws must order them before later reads
    for (u32 k = 0; k < slots; ++k) {
        const GfxState::XfbBinding& b = s_.xfb_binding[k];
        if (layout.buffers[k].active && b.pool && b.size) {
            xfb_written_.emplace_back(b.address, b.address + b.size);
            xfb_lo_ = std::min(xfb_lo_, b.address);
            xfb_hi_ = std::max(xfb_hi_, b.address + b.size);
        }
    }
    Perf().xfb_captures.fetch_add(1, std::memory_order_relaxed);
}

void Executor::EndXfbHost(VkCommandBuffer cmd, const BufRef* counter0) {
    if (!xfb_host_active_) {
        return;
    }
    u32 slots = 0;
    for (u32 k = 0; k < Shaders::kXfbBuffers; ++k) {
        if (xfb_host_layout_.buffers[k].active) slots = k + 1;
    }
    std::array<VkBuffer, 4> counters{};
    std::array<VkDeviceSize, 4> offsets{};
    for (u32 k = 0; k < slots; ++k) {
        counters[k] = dd_->XfbScratch();
        offsets[k] = k * DrawDevice::kXfbCounterSlot;
    }
    bool in_game = false;
    if (counter0 && CounterUsable(*counter0)) {
        counters[0] = counter0->pool->buffer;
        offsets[0] = counter0->offset;
        keep_.push_back(counter0->pool);
        in_game = true;
    } else if (counter0 && counter0->Valid()) {
        ReportXfbOnce("counter", "counter buffer in a mirrored pool or not 4 byte aligned: the byte count is not written");
    }
    dd_->end_xfb(cmd, 0, slots, counters.data(), offsets.data());
    xfb_host_active_ = false;
    xfb_counters_in_pass_ = true;
    s_.xfb_counts_valid = true;
    s_.xfb_slot0_in_game = in_game;
    if (in_game) {
        s_.xfb_counter = *counter0;
    }
}

void Executor::BreakPassOnXfbHazard(const CmdDraw& c) {
    if (xfb_written_.empty() || !rendering_) {
        return;
    }
    auto overlaps = [&](u64 address, u64 size) {
        if (address == 0 || size == 0 || address >= xfb_hi_ || address + size <= xfb_lo_) return false;
        for (const auto& [begin, end] : xfb_written_) {
            if (address < end && begin < address + size) return true;
        }
        return false;
    };
    bool hazard = false;
    for (u32 i = 0; i < s_.stream_count && i < s_.vertex_buffers.size() && !hazard; ++i) {
        hazard = overlaps(s_.vertex_buffers[i].address, s_.vertex_buffers[i].size);
    }
    for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount && !hazard; ++k) {
        if (!s_.programs[k]) continue;
        for (const auto& r : s_.resources[k].uniform) hazard = hazard || overlaps(r.address, r.size);
        for (const auto& r : s_.resources[k].storage) hazard = hazard || overlaps(r.address, r.size);
    }
    // index / indirect buffers are addressed through BufRef (pool + offset): compare against the XFB pools by address range
    auto buf_overlaps = [&](const BufRef& ref) {
        return ref.pool && overlaps(ref.pool->base_address + ref.offset, std::max<u64>(ref.size, 1));
    };
    hazard = hazard || buf_overlaps(c.index) || buf_overlaps(c.indirect) || buf_overlaps(c.byte_count);
    if (!hazard) {
        return;
    }
    static const bool trace = ::NvnVk::GetEnv("NVNVK_XFB_TRACE") != nullptr;
    if (trace) {
        XfbTrace('H');
    }
    Perf().xfb_hazard_breaks.fetch_add(1, std::memory_order_relaxed);
    EndRenderingFor(PassBreak::Barrier); // EndRendering closes the capture, clears xfb_written_ and requests the barrier
}

void Executor::NoteBoundProgramXfb() {
    const Shaders::XfbLayout* layout = BoundLayout(s_);
    if (layout && layout->any && layout->unsupported.empty()) {
        for (const auto& b : layout->buffers) {
            if (b.active) {
                s_.xfb_stride0 = layout->buffers[0].active ? layout->buffers[0].stride : b.stride;
                break;
            }
        }
    }
}

void Executor::SyncXfbForDraw(VkCommandBuffer cmd) {
    const Shaders::XfbLayout* layout = BoundLayout(s_);
    const bool declared = layout && layout->any;
    const bool capable = dd_->bind_xfb_buffers != nullptr;
    if (s_.xfb_active && !s_.xfb_paused && !declared) {
        ReportXfbOnce("nolayout", "a draw runs while transform feedback is active but the vertex program declares no "
                                  "stream-out layout: nothing is captured for it");
    }
    if (s_.xfb_active && !capable) {
        ReportXfbOnce("unsupported", "VK_EXT_transform_feedback is unavailable: captures are skipped");
    }
    const bool want = s_.xfb_active && !s_.xfb_paused && declared && capable && layout->unsupported.empty();
    if (xfb_host_active_) {
        bool covered = want;
        if (want) {
            for (u32 k = 0; k < Shaders::kXfbBuffers; ++k) {
                covered = covered && (!layout->buffers[k].active || xfb_host_layout_.buffers[k].active);
            }
        }
        if (covered) {
            return;
        }
        EndXfbHost(cmd, s_.xfb_counter.Valid() ? &s_.xfb_counter : nullptr);
    }
    if (want) {
        BeginXfbHost(cmd, *layout);
    }
}

void Executor::Do(const CmdTransformFeedback& c) {
    using Kind = CmdTransformFeedback::Kind;
    XfbTrace("BEPRD"[static_cast<int>(c.kind)]);
    if (c.kind == Kind::Draw) {
        DrawTransformFeedback(c);
        return;
    }
    if (!dd_->bind_xfb_buffers) {
        ReportNotImplementedFeature("nvnCommandBufferBeginTransformFeedback", "VK_EXT_transform_feedback is unavailable");
        return;
    }
    if (c.kind == Kind::Begin) {
        Perf().xfb_begins.fetch_add(1, std::memory_order_relaxed);
        if (s_.xfb_active) {
            ReportXfbOnce("begin-active", "Begin while a capture is active: the previous capture is dropped");
            if (xfb_host_active_) EndXfbHost(session_.Cmd(), nullptr);
        }
        s_.xfb_active = true;
        s_.xfb_paused = false;
        s_.xfb_counts_valid = false; // a new capture starts at byte 0 of every bound buffer
        s_.xfb_slot0_in_game = false;
        s_.xfb_counter = c.counter;
        return;
    }
    if (!s_.xfb_active) {
        ReportXfbOnce("not-active", "End/Pause/Resume without an active capture");
        return;
    }
    if (c.kind == Kind::Resume) {
        if (!s_.xfb_paused) {
            ReportXfbOnce("resume-running", "Resume of a capture that is not paused");
            return;
        }
        s_.xfb_paused = false;
        if (c.counter.Valid() && s_.xfb_slot0_in_game && !(c.counter.pool == s_.xfb_counter.pool && c.counter.offset == s_.xfb_counter.offset)) {
            ReportXfbOnce("resume-counter", "Resume names a different counter buffer than Pause wrote: continuing from the "
                                            "Pause counter");
        }
        return;
    }

    // End / Pause: the byte count goes to the counter buffer
    VkCommandBuffer cmd = session_.Cmd();
    const bool given = c.counter.Valid();
    if (xfb_host_active_) {
        EndXfbHost(cmd, given ? &c.counter : nullptr);
    } else if (given) {
        const bool already = s_.xfb_counts_valid && s_.xfb_slot0_in_game && s_.xfb_counter.pool == c.counter.pool &&
                             s_.xfb_counter.offset == c.counter.offset;
        if (!already && CounterUsable(c.counter)) {
            if (rendering_) {
                // an empty capture inside the pass writes the counter (zero, or the count the capture has so far)
                Shaders::XfbLayout none;
                none.buffers[0].active = true;
                BeginXfbHost(cmd, none);
                if (xfb_host_active_) EndXfbHost(session_.Cmd(), &c.counter);
            } else {
                PreTransfer();
                cmd = session_.Cmd();
                if (s_.xfb_counts_valid) {
                    VkBuffer src = dd_->XfbScratch();
                    u64 src_offset = 0;
                    if (s_.xfb_slot0_in_game && CounterUsable(s_.xfb_counter)) {
                        src = s_.xfb_counter.pool->buffer;
                        src_offset = s_.xfb_counter.offset;
                        keep_.push_back(s_.xfb_counter.pool);
                    }
                    const VkBufferCopy copy{src_offset, c.counter.offset, 4};
                    vkCmdCopyBuffer(cmd, src, c.counter.pool->buffer, 1, &copy);
                } else {
                    const u32 zero = 0;
                    vkCmdUpdateBuffer(cmd, c.counter.pool->buffer, c.counter.offset, 4, &zero);
                }
                keep_.push_back(c.counter.pool);
                MarkHazard(kHazardFull, kWhyXfbCounter);
            }
            s_.xfb_slot0_in_game = true;
            s_.xfb_counter = c.counter;
        }
    }
    if (c.kind == Kind::End) {
        s_.xfb_active = false;
        s_.xfb_paused = false;
        s_.xfb_counts_valid = false;
        s_.xfb_slot0_in_game = false;
        s_.xfb_counter = {};
    } else {
        s_.xfb_paused = true;
    }
}

void Executor::DrawTransformFeedback(const CmdTransformFeedback& c) {
    if (!dd_->draw_indirect_byte_count) {
        ReportNotImplementedFeature("nvnCommandBufferDrawTransformFeedback", "VK_EXT_transform_feedback draw is unavailable");
        return;
    }
    if (!CounterUsable(c.counter)) {
        ReportXfbOnce("draw-counter", "DrawTransformFeedback needs a 4 byte aligned counter buffer in a mapped pool");
        return;
    }
    if (s_.xfb_stride0 == 0) {
        ReportXfbOnce("draw-stride", "DrawTransformFeedback before any bound program declared a stream-out stride");
        return;
    }
    CmdDraw d;
    d.mode = c.mode;
    d.byte_count = c.counter;
    d.byte_stride = s_.xfb_stride0;
    Draw(d);
}

} // namespace NvnVk
