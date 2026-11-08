// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The draw path of the NVN -> Vulkan backend: NVN GPU state tracking (CmdState), program resolution, texture preparation,
// dynamic state (VK_EXT_shader_object + extended dynamic state 1-3 + vertex input dynamic state, or the pipeline backend's
// VkPipelines with the state the device cannot set dynamically folded into their key), descriptors (descriptor buffers, program/),
// draws, dispatch, occlusion counters and conditional rendering. See the development notes (nvn_native_m3).

#include "nvn_vk_env.h"
#include "nvn_vk_firstuse.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <vk_mem_alloc.h>

#include "nvn_vk_draw.h"
#include "nvn_vk_replay_opt.h"
#include "nvn_vk_frame_dump.h"
#include "nvn_vk_problems.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_sampler_prof.h"
#include "nvn_vk_usage.h"
#include "program/program_backend.h"
#include "texture/backing/texture_backing_nvn.h"

namespace NvnVk {

using Shaders::StageSlot;

PerfStats& Perf() {
    static PerfStats stats;
    return stats;
}

PerfSnapshot TakePerfSnapshot() {
    const PerfStats& p = Perf();
    return {p.submits.load(), p.record_ns.load(), p.submit_ns.load(), p.gpu_ns.load(), p.gpu_samples.load(),
            p.draws.load(),   p.draws_skipped.load(), p.passes.load(), p.pipeline_barriers.load(), p.async_backlog_ns.load()};
}

ReplayProf& ReplayProfile() {
    static ReplayProf prof;
    return prof;
}

bool ReplayProfileEnabled() {
    static const bool on = ::NvnVk::GetEnv("NVNVK_REPLAY_PROFILE") != nullptr;
    return on;
}

std::string ReplayProfileReport(u64 frames) {
    if (!ReplayProfileEnabled()) {
        return {};
    }
    static const char* const kKinds[ReplayProf::kKinds] = {
        "SetRenderTargets", "ClearColor", "ClearDepthStencil", "ClearTexture", "ClearBuffer", "CopyBufferToBuffer",
        "CopyBufferToTexture", "CopyTextureToBuffer", "CopyTextureToTexture", "Downsample", "Barrier", "FenceSync", "WaitSync",
        "SignalEvent", "WaitEvent", "UpdateBuffer", "ReportValue", "SetViewports", "SetScissors", "SetDepthRanges", "Draw",
        "Dispatch", "ReportCounter", "ResetCounter", "RenderEnable", "CallCommands", "TransformFeedback", "State"};
    static const char* const kSections[static_cast<std::size_t>(ReplaySection::Count)] = {
        "usage counters", "resolve programs", "prepare sampled textures", "begin rendering (+barrier)", "bind shaders",
        "dynamic state", "vertex input", "vertex buffers", "descriptors + c0", "draw call + rest"};
    ReplayProf& p = ReplayProfile();
    const double f = static_cast<double>(std::max<u64>(frames, 1));
    std::string out = "CPU replay profile per frame (NVNVK_REPLAY_PROFILE; kinds nest: CallCommands includes its callee's commands, Draw includes the sections)\n";
    char buf[256];
    for (std::size_t i = 0; i < ReplayProf::kKinds; ++i) {
        const u64 n = p.kind_calls[i].load(), ns = p.kind_ns[i].load();
        if (n == 0) continue;
        std::snprintf(buf, sizeof(buf), "  kind %-22s %9.1f calls/frame %8.3f ms/frame %7.0f ns/call\n", kKinds[i],
                      static_cast<double>(n) / f, static_cast<double>(ns) / 1e6 / f, static_cast<double>(ns) / static_cast<double>(n));
        out += buf;
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(ReplaySection::Count); ++i) {
        const u64 n = p.sec_calls[i].load(), ns = p.sec_ns[i].load();
        if (n == 0) continue;
        std::snprintf(buf, sizeof(buf), "  draw section %-28s %7.1f calls/frame %8.3f ms/frame %7.0f ns/call\n", kSections[i],
                      static_cast<double>(n) / f, static_cast<double>(ns) / 1e6 / f, static_cast<double>(ns) / static_cast<double>(n));
        out += buf;
    }
    return out;
}

std::vector<std::pair<std::string, u64>> PerfCounterList() {
    const PerfStats& p = Perf();
    std::vector<std::pair<std::string, u64>> v;
    auto add = [&](const char* name, u64 value) { v.emplace_back(name, value); };
    add("submits", p.submits.load());
    add("lists", p.lists_replayed.load());
    add("stream_flushes", p.stream_flushes.load());
    add("cache_draw_hits", p.cache_draw_hits.load());
    add("cache_stage_hits", p.cache_stage_hits.load());
    add("cache_vi_hits", p.cache_vi_hits.load());
    add("cache_verify_checks", p.cache_verify_checks.load());
    add("cache_verify_mismatch", p.cache_verify_mismatch.load());
    add("memo_hits", p.memo_hits.load());
    add("memo_misses", p.memo_misses.load());
    add("memo_checks", p.memo_checks.load());
    add("memo_mismatch", p.memo_mismatch.load());
    add("cmds", p.cmds_replayed.load());
    add("cmdbufs", p.cmd_buffers.load());
    add("draws", p.draws.load());
    add("draws_skipped", p.draws_skipped.load());
    add("passes", p.passes.load());
    add("nvn_barriers", p.pipeline_barriers.load());
    add("barrier_calls", g_barrier_calls.load());
    add("image_barriers", g_image_barriers.load());
    add("barrier_full", p.barrier_full.load());
    add("barrier_attach", p.barrier_attach.load());
    add("barrier_skipped", p.barrier_skipped.load());
    add("counter_reports", p.counter_reports.load());
    add("counter_inpass", p.counter_inpass.load());
    add("counter_legacy", p.counter_legacy.load());
    add("counter_straddle", p.counter_straddle.load());
    add("counter_flushes", p.counter_flushes.load());
    static const char* const kWhy[] = {"fullwhy_transfer", "fullwhy_xfb", "fullwhy_shader_writes", "fullwhy_dispatch", "fullwhy_cond", "fullwhy_xfb_counter", "fullwhy_noprecise"};
    for (std::size_t i = 0; i < 7; ++i) {
        add(kWhy[i], p.full_why[i].load());
    }
    static const char* const kSite[] = {"bsite_transfer", "bsite_cmdbarrier", "bsite_wait", "bsite_dispatch", "bsite_counter", "bsite_legacy_report", "bsite_passbegin", "bsite_texbreak"};
    for (std::size_t i = 0; i < 8; ++i) {
        add(kSite[i], p.barrier_site[i].load());
    }
    add("shader_binds", p.shader_binds.load());
    add("shader_bind_skips", p.shader_bind_skips.load());
    add("desc_sets", p.desc_sets.load());
    add("desc_writes", p.desc_writes.load());
    add("dyn_groups", p.dyn_groups.load());
    add("dyn_skipped", p.dyn_skipped.load());
    add("record_ns", p.record_ns.load());
    add("submit_ns", p.submit_ns.load());
    add("gpu_ns", p.gpu_ns.load());
    add("gpu_samples", p.gpu_samples.load());
    add("submit_wait_ns", p.submit_wait_ns.load());
    add("submit_waits", p.submit_waits.load());
    add("problem_draws", p.problem_draws.load());
    add("async_jobs", p.async_jobs.load());
    add("async_backlog_ns", p.async_backlog_ns.load());
    add("drain_wait_ns", p.drain_wait_ns.load());
    add("upload_bytes", p.upload_bytes.load());
    for (std::size_t i = 0; i < p.breaks.size(); ++i) {
        static const char* kNames[] = {"brk_rt", "brk_transfer", "brk_barrier", "brk_wait", "brk_texlayout", "brk_texupdate",
                                       "brk_counter", "brk_dispatch", "brk_finish", "brk_other"};
        add(kNames[i], p.breaks[i].load());
    }
    if (Runtime::Get().owned_texture_backing) {
        const auto s = static_cast<Tex::NvnTextureBacking*>(Runtime::Get().owned_texture_backing.get())->GetStats();
        add("tex_ensure_calls", s.content.ensure_calls);
        add("tex_uploads", s.content.uploads);
        add("tex_surfaces", s.content.surfaces_uploaded);
        add("tex_bytes_converted", s.content.bytes_converted);
    }
    return v;
}

// =====================================================================================================
// NVN -> Vulkan enum conversions
// =====================================================================================================

namespace {

VkCompareOp ToCompareOp(u32 nvn) {
    // NVN depth/stencil/alpha functions NEVER..ALWAYS = 1..8, Vulkan NEVER..ALWAYS = 0..7 in the same order.
    return static_cast<VkCompareOp>(std::clamp<u32>(nvn, 1, 8) - 1);
}

VkStencilOp ToStencilOp(u32 nvn) {
    // KEEP ZERO REPLACE INCR DECR INVERT INCR_WRAP DECR_WRAP = 1..8 -> KEEP ZERO REPLACE INC_CLAMP DEC_CLAMP INVERT INC_WRAP DEC_WRAP
    return static_cast<VkStencilOp>(std::clamp<u32>(nvn, 1, 8) - 1);
}

VkBlendOp ToBlendOp(u32 nvn) {
    switch (static_cast<Nvn::BlendEquation>(nvn)) {
    case Nvn::BlendEquation::ADD: return VK_BLEND_OP_ADD;
    case Nvn::BlendEquation::SUB: return VK_BLEND_OP_SUBTRACT;
    case Nvn::BlendEquation::REVERSE_SUB: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case Nvn::BlendEquation::MIN: return VK_BLEND_OP_MIN;
    case Nvn::BlendEquation::MAX: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

VkBlendFactor ToBlendFactor(u32 nvn) {
    using F = Nvn::BlendFunc;
    switch (static_cast<F>(nvn)) {
    case F::ZERO: return VK_BLEND_FACTOR_ZERO;
    case F::ONE: return VK_BLEND_FACTOR_ONE;
    case F::SRC_COLOR: return VK_BLEND_FACTOR_SRC_COLOR;
    case F::ONE_MINUS_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case F::SRC_ALPHA: return VK_BLEND_FACTOR_SRC_ALPHA;
    case F::ONE_MINUS_SRC_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case F::DST_ALPHA: return VK_BLEND_FACTOR_DST_ALPHA;
    case F::ONE_MINUS_DST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case F::DST_COLOR: return VK_BLEND_FACTOR_DST_COLOR;
    case F::ONE_MINUS_DST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case F::SRC_ALPHA_SATURATE: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case F::SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR;
    case F::ONE_MINUS_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case F::SRC1_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case F::ONE_MINUS_SRC1_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case F::CONSTANT_COLOR: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case F::ONE_MINUS_CONSTANT_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case F::CONSTANT_ALPHA: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case F::ONE_MINUS_CONSTANT_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}

VkCullModeFlags ToCullMode(u32 nvn) {
    switch (static_cast<Nvn::Face>(nvn)) {
    case Nvn::Face::FRONT: return VK_CULL_MODE_FRONT_BIT;
    case Nvn::Face::BACK: return VK_CULL_MODE_BACK_BIT;
    case Nvn::Face::FRONT_AND_BACK: return VK_CULL_MODE_FRONT_AND_BACK;
    default: return VK_CULL_MODE_NONE;
    }
}

VkIndexType ToIndexType(u32 nvn, bool& ok) {
    ok = true;
    switch (static_cast<Nvn::IndexType>(nvn)) {
    case Nvn::IndexType::UNSIGNED_SHORT: return VK_INDEX_TYPE_UINT16;
    case Nvn::IndexType::UNSIGNED_INT: return VK_INDEX_TYPE_UINT32;
    default: ok = false; return VK_INDEX_TYPE_UINT16;
    }
}

/// Vulkan topology of an NVN primitive. `ok` false: no equivalent (reported by the caller).
VkPrimitiveTopology ToTopology(u32 mode, bool& ok) {
    ok = true;
    switch (static_cast<Nvn::DrawPrimitive>(mode)) {
    case Nvn::DrawPrimitive::POINTS: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case Nvn::DrawPrimitive::LINES: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case Nvn::DrawPrimitive::LINE_STRIP: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case Nvn::DrawPrimitive::TRIANGLES: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case Nvn::DrawPrimitive::TRIANGLE_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case Nvn::DrawPrimitive::TRIANGLE_FAN: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case Nvn::DrawPrimitive::QUAD_STRIP: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; // same vertex order covers the same quads
    case Nvn::DrawPrimitive::POLYGON: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case Nvn::DrawPrimitive::LINES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case Nvn::DrawPrimitive::LINE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case Nvn::DrawPrimitive::TRIANGLES_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case Nvn::DrawPrimitive::TRIANGLE_STRIP_ADJACENCY: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case Nvn::DrawPrimitive::PATCHES: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    default: ok = false; return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; // QUADS (non-indexed handled by the caller), LINE_LOOP
    }
}

bool IsSintFormat(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_A2B10G10R10_SINT_PACK32: case VK_FORMAT_A2R10G10B10_SINT_PACK32:
        return true;
    default:
        return false;
    }
}

Shaders::AttribType AttribTypeOf(VkFormat f) {
    if (f == VK_FORMAT_UNDEFINED) return Shaders::AttribType::Float;
    if (!Shaders::FormatIsInteger(f)) return Shaders::AttribType::Float;
    return IsSintFormat(f) ? Shaders::AttribType::SignedInt : Shaders::AttribType::UnsignedInt;
}

u64 HashMix(u64 h, u64 v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 0x100000001b3ull;
}

/// Per-draw feature usage counters (nvn_vk_usage.h) over a small integer key space: the key string is only built the first time
/// a value is seen, afterwards one relaxed atomic add.
template <std::size_t N>
struct UsageCache {
    std::array<std::atomic<Usage::Slot*>, N> slots{};
    template <class MakeKey>
    Usage::Slot* Bump(std::size_t i, MakeKey&& make) {
        Usage::Slot* slot = slots[i].load(std::memory_order_acquire);
        if (!slot) {
            slot = Usage::GetSlot(make());
            slots[i].store(slot, std::memory_order_release);
        }
        slot->fetch_add(1, std::memory_order_relaxed);
        return slot;
    }
};

/// 128-bit digest (two independent multiply-xorshift chains) of the inputs of one stage's descriptor set.
struct StageKey {
    u64 a{0x243F6A8885A308D3ull}, b{0x13198A2E03707344ull};
    void Mix(u64 v) {
        a = (a ^ v) * 0x9E3779B97F4A7C15ull;
        a ^= a >> 29;
        b = (b + v + 0x7F4A7C15ull) * 0xC2B2AE3D27D4EB4Full;
        b ^= b >> 31;
    }
};

/// Digest of everything WriteStageDescriptors / FillC0Table read for one stage of a draw. The sampled textures are resolved through the
/// pool cache exactly like the descriptor writer does (view, sampler, depth-read-only layout); false = a texture is not pinned by the
/// running Executor, the caller builds the set the normal way.
bool StageDescriptorKey(u32 k, const Shaders::StageBinding& b, const Shaders::StageResources& res, const Shaders::PoolBindings& pools,
                        StageKey& key) {
    const Shaders::StageInterface& iface = *b.iface;
    key.Mix(k);
    key.Mix(reinterpret_cast<u64>(b.iface));
    key.Mix(reinterpret_cast<u64>(b.code));
    key.Mix(b.constants_address);
    key.Mix(b.constants_size);
    bool c0 = false;
    for (const auto& ubo : iface.ubos) {
        if (ubo.cbuf == 0) {
            c0 = true;
        } else if (ubo.cbuf >= Shaders::kUserUboCbufBase && ubo.cbuf - Shaders::kUserUboCbufBase < Shaders::kNumUserUbo) {
            const Shaders::BufferRange& r = res.uniform[ubo.cbuf - Shaders::kUserUboCbufBase];
            key.Mix(r.address);
            key.Mix(u64{r.size} | (u64{r.readable} << 32));
        }
    }
    if (c0) {
        for (u32 i = 0; i < Shaders::kNumSsbo; ++i) { // the c[0] table content
            key.Mix(res.storage[i].address);
            key.Mix(res.storage[i].size);
        }
    }
    for (const auto& ssbo : iface.ssbos) {
        const Shaders::BufferRange& r =
            ssbo.source == Shaders::StageInterface::Ssbo::Source::Uniform ? res.uniform[ssbo.slot] : res.storage[ssbo.slot];
        key.Mix(ssbo.Binding());
        key.Mix(r.address);
        key.Mix(u64{r.size} | (u64{r.readable} << 32));
    }
    for (const auto& tex : iface.textures) {
        const u32 handle = Shaders::TextureHandleOf(tex, res);
        key.Mix(tex.Binding());
        key.Mix(handle);
        if (!handle || !pools.textures || !pools.cache) {
            continue;
        }
        const Shaders::PooledTexture* e = pools.cache->Texture(*pools.textures, handle);
        if (!e) {
            key.Mix(1);
            continue;
        }
        if (pools.pin_serial == 0 || e->pinned_by != pools.pin_serial || !e->raw) {
            return false;
        }
        key.Mix(reinterpret_cast<u64>(e->view));
        key.Mix(reinterpret_cast<u64>(e->raw));
        key.Mix(e->raw->layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ? 3 : 2);
        VkSampler smp{};
        if (pools.samplers) {
            smp = pools.cache->Sampler(*pools.samplers, (handle >> kHandleSamplerShift) & 0xFFF);
        }
        key.Mix(reinterpret_cast<u64>(smp));
    }
    for (const auto& img : iface.images) {
        const u32 handle = res.image_handle[img.slot];
        key.Mix(handle);
        if (!handle || !pools.textures || !pools.cache) {
            continue;
        }
        const Shaders::PooledTexture* e = pools.cache->Texture(*pools.textures, handle);
        key.Mix(e ? reinterpret_cast<u64>(e->view) : 1);
    }
    return true;
}

constexpr u32 kDummyBinding = 31; ///< vertex binding with stride 0 over the (0,0,0,1) default attribute buffer
constexpr u64 kUploadAlign = 256;

} // namespace

// =====================================================================================================
// DrawDevice
// =====================================================================================================

DrawDevice& GetDrawDevice(Context& ctx) {
    static std::mutex mutex;
    std::scoped_lock lock{mutex};
    if (!ctx.draw_device) {
        ctx.draw_device = std::make_shared<DrawDevice>(ctx);
    }
    return *static_cast<DrawDevice*>(ctx.draw_device.get());
}

DrawDevice::DrawDevice(Context& c) : ctx(c) {
    constexpr u64 kUploadSize = 8ull << 20;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!Tex::DeviceBuffer::Create(ctx, kUploadSize, true, upload_, usage)) {
        NVNVK_LOG_ERROR("draw device: cannot create the %llu MiB upload ring: draws will fail",
                        static_cast<unsigned long long>(kUploadSize >> 20));
    }
    if (Tex::DeviceBuffer::Create(ctx, 256, true, attr_buffer_, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        std::memset(attr_buffer_.mapped, 0, attr_buffer_.size);
        const float defaults[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        std::memcpy(attr_buffer_.mapped, defaults, sizeof(defaults));
    }
    // timestamps (perf + counters) / occlusion queries
    const VkQueueFamilyProperties* unused = nullptr;
    (void)unused;
    u32 qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qprops(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical_device, &qn, qprops.data());
    timestamps_valid = ctx.graphics_family < qn && qprops[ctx.graphics_family].timestampValidBits >= 40;
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryCount = kRegions * kSlotsPerRegion;
    qi.queryType = VK_QUERY_TYPE_OCCLUSION;
    NVNVK_VK_CHECK(vkCreateQueryPool(ctx.device, &qi, nullptr, &occlusion_pool));
    if (timestamps_valid) {
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        NVNVK_VK_CHECK(vkCreateQueryPool(ctx.device, &qi, nullptr, &timestamp_pool));
    }
    if (ctx.caps.conditional_rendering) {
        begin_conditional = reinterpret_cast<PFN_vkCmdBeginConditionalRenderingEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkCmdBeginConditionalRenderingEXT"));
        end_conditional = reinterpret_cast<PFN_vkCmdEndConditionalRenderingEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkCmdEndConditionalRenderingEXT"));
    }
    if (ctx.caps.transform_feedback) {
        auto load = [&](auto& fn, const char* name) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(ctx.device, name)); };
        load(bind_xfb_buffers, "vkCmdBindTransformFeedbackBuffersEXT");
        load(begin_xfb, "vkCmdBeginTransformFeedbackEXT");
        load(end_xfb, "vkCmdEndTransformFeedbackEXT");
        load(draw_indirect_byte_count, "vkCmdDrawIndirectByteCountEXT");
        const VkBufferUsageFlags xfb_usage = VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                                             VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT |
                                             VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!Tex::DeviceBuffer::Create(ctx, kXfbSinkOffset + kXfbSinkSize, false, xfb_scratch_, xfb_usage)) {
            NVNVK_LOG_ERROR("draw device: cannot create the transform feedback scratch buffer: transform feedback is unavailable");
            bind_xfb_buffers = nullptr;
        }
    }
    profile_enabled = timestamps_valid && ::NvnVk::GetEnv("NVNVK_GPU_PROFILE") != nullptr;
    if (const char* e = ::NvnVk::GetEnv("NVNVK_ASYNC_SUBMIT"); e && e[0] != '0') {
        async_submit_ = true;
        ctx.drain_submits = [this] { DrainSubmits(); };
        NVNVK_LOG_INFO("draw device: asynchronous queue submission (NvnSubmit replay thread) is ON");
    }
    ctx.AddShutdownHook([this] { Shutdown(); });
}

DrawDevice::~DrawDevice() {
    if (!destroyed_) {
        Shutdown();
    }
}

void DrawDevice::Shutdown() {
    if (destroyed_) {
        return;
    }
    destroyed_ = true;
    ctx.WaitIdle();
    submit_queue.Stop();
    ctx.drain_submits = nullptr;
    persistent = GfxState{}; // drop the textures / programs / pools the GPU state still references
    if (occlusion_pool) vkDestroyQueryPool(ctx.device, occlusion_pool, nullptr);
    if (timestamp_pool) vkDestroyQueryPool(ctx.device, timestamp_pool, nullptr);
    occlusion_pool = timestamp_pool = VK_NULL_HANDLE;
    upload_.Destroy(ctx);
    attr_buffer_.Destroy(ctx);
    for (const Scratch& s : scratch_) {
        vmaDestroyImage(ctx.allocator, s.image, static_cast<VmaAllocation>(s.alloc));
    }
    scratch_.clear();
    for (const auto& r : retired_scratch_) {
        vmaDestroyImage(ctx.allocator, r.second.image, static_cast<VmaAllocation>(r.second.alloc));
    }
    retired_scratch_.clear();
    xfb_scratch_.Destroy(ctx);
}

void DrawDevice::DrainSubmits() {
    if (!async_submit_) {
        return;
    }
    const u64 waited = submit_queue.Drain();
    if (waited) {
        Perf().drain_wait_ns.fetch_add(waited, std::memory_order_relaxed);
    }
}

Shaders::ProgramDevice* DrawDevice::Program() {
    if (!program_) {
        program_ = Shaders::GetShaderProgramBackend().Device(ctx);
    }
    return program_;
}

DrawDevice::Alloc DrawDevice::AllocateUpload(u64 size, u64 retire_value) {
    std::scoped_lock lock{mutex_};
    size = (size + kUploadAlign - 1) / kUploadAlign * kUploadAlign;
    if (!upload_.buffer || size > upload_.size) {
        return {};
    }
    if (upload_head_ + size > upload_.size) {
        upload_head_ = 0;
        ++upload_wraps_;
    }
    const u64 begin = upload_head_, end = upload_head_ + size;
    Perf().upload_bytes.fetch_add(size, std::memory_order_relaxed);
    u64 wait_value = 0;
    // see DescriptorRing::Allocate: the overlapped segments are the oldest ones, a prefix of the queue
    while (!inflight_.empty()) {
        const Segment& front = inflight_.front();
        if (!(front.begin < end && begin < front.end)) {
            break;
        }
        wait_value = std::max(wait_value, front.value);
        inflight_.pop_front();
    }
    if (!ctx.TimelineReached(wait_value)) {
        NVNVK_LOG_WARN("upload ring wrapped onto in-flight data: waiting for timeline value %llu",
                       static_cast<unsigned long long>(wait_value));
        FirstUse::Scope fu_up{FirstUse::kUploadRing};
        ctx.WaitTimeline(wait_value, ~0ull);
    }
    if (!inflight_.empty() && inflight_.back().value == retire_value && inflight_.back().end == begin) {
        inflight_.back().end = end;
    } else {
        inflight_.push_back({begin, end, retire_value});
    }
    upload_head_ = end;
    return {static_cast<u8*>(upload_.mapped) + begin, upload_.address + begin};
}

u32 DrawDevice::BeginCommandBuffer(VkCommandBuffer cmd) {
    u32 region;
    {
        std::scoped_lock lock{mutex_};
        region = next_region_++ % kRegions;
    }
    vkCmdResetQueryPool(cmd, occlusion_pool, region * kSlotsPerRegion, kSlotsPerRegion);
    if (timestamps_valid) {
        vkCmdResetQueryPool(cmd, timestamp_pool, region * kSlotsPerRegion, kSlotsPerRegion);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestamp_pool, region * kSlotsPerRegion);
    }
    return region;
}

void DrawDevice::EndCommandBuffer(VkCommandBuffer cmd, u32 region) {
    if (timestamps_valid && region != ~0u) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamp_pool, region * kSlotsPerRegion + 1);
    }
}

void DrawDevice::CollectPerf(u32 region) {
    if (!timestamps_valid || destroyed_) {
        return;
    }
    u64 t[2]{};
    const VkResult r = vkGetQueryPoolResults(ctx.device, timestamp_pool, region * kSlotsPerRegion, 2, sizeof(t), t, 8,
                                             VK_QUERY_RESULT_64_BIT);
    if (r != VK_SUCCESS || t[1] < t[0]) {
        return;
    }
    Perf().gpu_ns.fetch_add(static_cast<u64>(static_cast<double>(t[1] - t[0]) * ctx.caps.timestamp_period_ns),
                            std::memory_order_relaxed);
    Perf().gpu_samples.fetch_add(1, std::memory_order_relaxed);
}

bool DrawDevice::CanBlend(VkFormat format) {
    std::scoped_lock lock{mutex_};
    const auto it = blend_cache_.find(static_cast<u32>(format));
    if (it != blend_cache_.end()) {
        return it->second;
    }
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device, format, &props);
    const bool ok = (props.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0;
    blend_cache_.emplace(static_cast<u32>(format), ok);
    return ok;
}

VkImage DrawDevice::TransferScratch(VkFormat format, VkExtent3D extent, u32 layers, u64 retire_value) {
    std::erase_if(retired_scratch_, [&](const std::pair<u64, Scratch>& r) {
        if (!ctx.TimelineReached(r.first)) {
            return false;
        }
        vmaDestroyImage(ctx.allocator, r.second.image, static_cast<VmaAllocation>(r.second.alloc));
        return true;
    });
    auto it = std::find_if(scratch_.begin(), scratch_.end(), [&](const Scratch& s) { return s.format == format; });
    if (it != scratch_.end() && it->extent.width >= extent.width && it->extent.height >= extent.height &&
        it->extent.depth >= extent.depth && it->layers >= layers) {
        return it->image;
    }
    Scratch s;
    s.format = format;
    s.extent = extent;
    s.layers = layers;
    if (it != scratch_.end()) { // grow: never shrink below what an earlier copy needed
        s.extent = {std::max(extent.width, it->extent.width), std::max(extent.height, it->extent.height),
                    std::max(extent.depth, it->extent.depth)};
        s.layers = std::max(layers, it->layers);
        retired_scratch_.emplace_back(retire_value, *it); // the command buffer being recorded may use it already
        scratch_.erase(it);
    }
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = s.extent.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = s.extent;
    ci.mipLevels = 1;
    ci.arrayLayers = s.extent.depth > 1 ? 1 : s.layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VmaAllocation alloc{};
    if (vmaCreateImage(ctx.allocator, &ci, &ai, &s.image, &alloc, nullptr) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("converting texture copy: cannot create a %ux%ux%u scratch image (format %d)", s.extent.width,
                        s.extent.height, s.layers, static_cast<int>(format));
        return VK_NULL_HANDLE;
    }
    s.alloc = alloc;
    scratch_.push_back(s);
    return s.image;
}

// =====================================================================================================
// State tracking
// =====================================================================================================

void Executor::ApplyBufferBinding(const CmdState& c) {
    // kOptBindNoCopy: a raw pointer is enough to read the pool (the command holds the reference); the shared_ptr copies (two atomic
    // operations each) are only made where the binding actually keeps one
    const bool nocopy = ReplayOptOn(kOptBindNoCopy);
    const MemoryPool* pool_raw = static_cast<const MemoryPool*>(c.object.get());
    std::shared_ptr<MemoryPool> pool_owned;
    if (!nocopy) {
        pool_owned = std::static_pointer_cast<MemoryPool>(c.object);
        pool_raw = pool_owned.get();
    }
    const u32 index = c.b;
    switch (c.id) {
    case StateId::BindVertexBuffers:
        if (index < s_.vertex_buffers.size()) {
            VertexStreamBinding& old = s_.vertex_buffers[index];
            if ((old.address != 0 && old.size != 0) != (c.p != 0 && c.d != 0)) {
                ++s_.vb_real_version;
            }
            if (nocopy) {
                old.address = c.p;
                old.size = c.d;
                if (old.pool.get() != c.object.get()) {
                    old.pool = c.object;
                }
            } else {
                s_.vertex_buffers[index] = {c.p, c.d, c.object};
            }
        }
        break;
    case StateId::BindUniformBuffers:
    case StateId::BindStorageBuffers: {
        const auto slot = Shaders::StageSlotFromNvn(c.a);
        if (!slot) {
            NVNVK_LOG_ERROR("buffer binding: invalid shader stage %u", c.a);
            return;
        }
        Shaders::StageResources& res = s_.resources[static_cast<u32>(*slot)];
        Shaders::BufferRange range{};
        if (c.p != 0 && pool_raw) {
            range.address = c.p;
            range.size = c.d;
            const u64 end = pool_raw->base_address + pool_raw->size;
            range.readable = static_cast<u32>(std::min<u64>(end - c.p, 0xFFFFFFFFull));
        }
        auto assign = [&](Shaders::BufferRange& dst) {
            if (dst.address != range.address || dst.size != range.size || dst.readable != range.readable) {
                dst = range;
                ++res.res_version;
            }
        };
        if (c.id == StateId::BindUniformBuffers) {
            if (index < Shaders::kNumUserUbo) assign(res.uniform[index]);
        } else {
            if (index < Shaders::kNumSsbo) assign(res.storage[index]);
        }
        break;
    }
    case StateId::BindTransformFeedbackBuffers:
        if (index < s_.xfb_binding.size()) {
            s_.xfb_binding[index] = {};
            if (c.p != 0 && pool_raw) {
                s_.xfb_binding[index] = {pool_owned ? pool_owned : std::static_pointer_cast<MemoryPool>(c.object),
                                         c.p - pool_raw->base_address, c.d, c.p};
            }
        }
        break;
    default:
        break;
    }
}

void Executor::ApplyTextureBinding(const CmdState& c) {
    if (c.id == StateId::BindSeparateTextures || c.id == StateId::BindSeparateSamplers) {
        ReportNotImplementedFeature("nvnCommandBufferBindSeparate{Texture,Sampler}", "separate texture/sampler handles (never called by the game)");
        return;
    }
    const auto slot = Shaders::StageSlotFromNvn(c.a);
    if (!slot) {
        NVNVK_LOG_ERROR("texture binding: invalid shader stage %u", c.a);
        return;
    }
    Shaders::StageResources& res = s_.resources[static_cast<u32>(*slot)];
    const bool image = c.id == StateId::BindImages;
    const u32 limit = image ? Shaders::kNumImg : Shaders::kNumTex;
    auto put = [&](u32 index, u64 handle) {
        if (index >= limit) return;
        // Combined texture handles carry the (opaque) bit 32; the shaders / pools only see the low word.
        u32& dst = image ? res.image_handle[index] : res.texture_handle[index];
        if (dst != static_cast<u32>(handle)) {
            dst = static_cast<u32>(handle);
            ++res.tex_version;
            ++res.res_version;
        }
    };
    if (c.blob.empty()) {
        put(c.b, c.p);
        return;
    }
    for (u32 i = 0; i < c.c && (i + 1) * 8 <= c.blob.size(); ++i) {
        u64 h;
        std::memcpy(&h, c.blob.data() + static_cast<std::size_t>(i) * 8, 8);
        put(c.b + i, h);
    }
}

void Executor::ApplyState(const CmdState& c) {
    // dyn_gen_ counts the changes of the state SetupDrawState turns into dynamic state (kOptDynSkip): a state command that stores the
    // value it already holds changes nothing
    auto copy_state = [&](auto& dst) {
        if (c.blob.size() >= sizeof(dst)) {
            if (std::memcmp(&dst, c.blob.data(), sizeof(dst)) != 0) {
                std::memcpy(&dst, c.blob.data(), sizeof(dst));
                ++dyn_gen_;
            }
            return true;
        }
        return false;
    };
    auto set_value = [&](auto& dst, const auto& value) {
        using T = std::remove_reference_t<decltype(dst)>;
        const T v = value;
        if (std::memcmp(&dst, &v, sizeof(T)) != 0) { // bitwise: 0.0f -> -0.0f is a change
            dst = v;
            ++dyn_gen_;
        }
    };
    switch (c.id) {
    case StateId::BindBlend: {
        Guest::BlendStateData b{};
        if (!copy_state(b)) break;
        const int target = static_cast<int>(b.target) - 1;
        for (u32 i = 0; i < 8; ++i) {
            if (target < 0 || static_cast<u32>(target) == i) {
                if (!s_.blend_valid[i] || std::memcmp(&s_.blend[i], &b, sizeof(b)) != 0) {
                    s_.blend[i] = b;
                    s_.blend_valid[i] = true;
                    ++dyn_gen_;
                }
            }
        }
        if (b.adv_mode != 0) {
            ReportNotImplementedFeature("nvnBlendStateSetAdvancedMode", "advanced blend modes (the game never sets one)");
        }
        break;
    }
    case StateId::BindChannelMask: copy_state(s_.channel_mask); break;
    case StateId::BindColor: copy_state(s_.color_state); break;
    case StateId::BindDepthStencil: {
        const bool was = s_.depth_stencil_valid;
        s_.depth_stencil_valid = copy_state(s_.depth_stencil);
        dyn_gen_ += was != s_.depth_stencil_valid;
        break;
    }
    case StateId::BindMultisample: copy_state(s_.multisample); break;
    case StateId::BindPolygon: {
        const bool was = s_.polygon_valid;
        s_.polygon_valid = copy_state(s_.polygon);
        dyn_gen_ += was != s_.polygon_valid;
        break;
    }
    case StateId::BindVertexAttribs: {
        // entries [n, 32) of the array are always zero, so "same count and same first n entries" means unchanged
        const u32 count = std::min<u32>(c.a, 32);
        const std::size_t n = std::min<std::size_t>(count, c.blob.size() / sizeof(Guest::VertexAttribStateData));
        const std::size_t bytes = n * sizeof(Guest::VertexAttribStateData);
        if (count == s_.attrib_count && (bytes == 0 || std::memcmp(s_.attribs.data(), c.blob.data(), bytes) == 0)) {
            break;
        }
        s_.attribs = {};
        s_.attrib_count = count;
        if (bytes) std::memcpy(s_.attribs.data(), c.blob.data(), bytes);
        ++s_.attrib_version;
        break;
    }
    case StateId::BindVertexStreams: {
        const u32 count = std::min<u32>(c.a, 32);
        const std::size_t n = std::min<std::size_t>(count, c.blob.size() / sizeof(Guest::VertexStreamStateData));
        const std::size_t bytes = n * sizeof(Guest::VertexStreamStateData);
        if (count == s_.stream_count && (bytes == 0 || std::memcmp(s_.streams.data(), c.blob.data(), bytes) == 0)) {
            break;
        }
        s_.streams = {};
        s_.stream_count = count;
        if (bytes) std::memcpy(s_.streams.data(), c.blob.data(), bytes);
        ++s_.stream_version;
        break;
    }
    case StateId::BindVertexBuffers:
    case StateId::BindUniformBuffers:
    case StateId::BindStorageBuffers:
    case StateId::BindTransformFeedbackBuffers:
        ApplyBufferBinding(c);
        break;
    case StateId::BindTextures:
    case StateId::BindSeparateTextures:
    case StateId::BindSeparateSamplers:
    case StateId::BindImages:
        ApplyTextureBinding(c);
        break;
    case StateId::BindProgram: {
        // the game rebinds the same program for every draw: only touch the shared_ptrs (atomic reference counts) on a change
        const Program* raw = static_cast<const Program*>(c.object.get());
        bool changed = false;
        for (u32 bit = 0; bit < 6; ++bit) {
            if (!(c.a & (1u << bit))) continue;
            const auto slot = Shaders::StageSlotFromNvn(bit);
            if (!slot) continue;
            std::shared_ptr<Program>& dst = *slot == StageSlot::Compute ? s_.compute_program : s_.programs[static_cast<u32>(*slot)];
            if (dst.get() != raw) {
                dst = std::static_pointer_cast<Program>(c.object);
                changed = true;
            }
        }
        if (changed) {
            NoteBoundProgramXfb();
        }
        break;
    }
    case StateId::SetTexturePool: s_.texture_pool = std::static_pointer_cast<TexturePool>(c.object); break;
    case StateId::SetSamplerPool: s_.sampler_pool = std::static_pointer_cast<SamplerPool>(c.object); break;
    case StateId::SetShaderScratchMemory: break; // local memory needs no host support (private arrays in the SPIR-V)
    case StateId::SetBlendColor: set_value(s_.blend_color, c.f); break;
    case StateId::SetAlphaRef: s_.alpha_ref = c.f[0]; break;
    case StateId::SetDepthBounds:
        set_value(s_.depth_bounds_enable, c.a != 0);
        set_value(s_.depth_bounds_min, c.f[0]);
        set_value(s_.depth_bounds_max, c.f[1]);
        break;
    case StateId::SetDepthClamp: set_value(s_.depth_clamp, c.a != 0); break;
    case StateId::SetLineWidth: set_value(s_.line_width, c.f[0]); break;
    case StateId::SetPointSize: s_.point_size = c.f[0]; break;
    case StateId::SetPolygonOffsetClamp:
        set_value(s_.poly_factor, c.f[0]);
        set_value(s_.poly_units, c.f[1]);
        set_value(s_.poly_clamp, c.f[2]);
        break;
    case StateId::SetPrimitiveRestart:
        set_value(s_.primitive_restart, c.a != 0);
        s_.primitive_restart_index = c.b;
        break;
    case StateId::SetRasterizerDiscard: set_value(s_.rasterizer_discard, c.a != 0); break;
    case StateId::SetSampleMask: set_value(s_.sample_mask, c.a); break;
    case StateId::SetStencilMask:
    case StateId::SetStencilRef:
    case StateId::SetStencilValueMask: {
        auto& arr = c.id == StateId::SetStencilMask ? s_.stencil_mask
                    : c.id == StateId::SetStencilRef ? s_.stencil_ref
                                                     : s_.stencil_value_mask;
        if (c.a & static_cast<u32>(Nvn::Face::FRONT)) set_value(arr[0], c.b & 0xFF);
        if (c.a & static_cast<u32>(Nvn::Face::BACK)) set_value(arr[1], c.b & 0xFF);
        break;
    }
    case StateId::SetPatchSize:
    case StateId::SetTessLevels:
        ReportNotImplementedFeature("nvnCommandBufferSetPatchSize/TessellationLevels", "tessellation state (the game has no tessellation)");
        break;
    default:
        break;
    }
}

void Executor::Do(const CmdState& c) {
    ApplyState(c);
}

// =====================================================================================================
// Command buffer state
// =====================================================================================================

void Executor::ResyncAfterTextureKernels() {
    // Texture uploads (PrepareSampledTextures, PrepareTextureRead) record the texture backing's kernels into this command buffer:
    // vkCmdBindPipeline(COMPUTE) unbinds the compute shader object and vkCmdBindDescriptorSets invalidates the descriptor buffer
    // binding and offsets. Bind everything again before the next draw / dispatch uses them.
    const u64 epoch = Tex::ComputeKernel::RecordEpoch();
    if (epoch == kernel_epoch_) {
        return;
    }
    kernel_epoch_ = epoch;
    EmittedState& e = *emitted_;
    e.descriptor_buffer_bound = false;
    e.compute_bound = false;
    e.stage_offset.fill(~0ull);
    for (DrawCache::Stage& st : draw_cache_->stage) {
        st.valid = false; // would reuse the offset selected before the kernel ran
    }
}

void Executor::BeginNewCommandBufferState() {
    cmd_generation_ = session_.CmdGeneration();
    emitted_ = std::make_unique<EmittedState>();
    draw_cache_ = std::make_unique<DrawCache>();
    if (!queries_) {
        queries_ = std::make_unique<QueryState>();
    }
    const bool armed = queries_->active;
    const u32 segments = queries_->seg_count;
    *queries_ = {};
    queries_->region = session_.Region();
    queries_->next_ts = 2; // slots 0 and 1 of the timestamp region belong to the submission timing
    if (InPassQueriesEnabled()) {
        // the counting interval of a counter reset in the previous command buffer (streaming flush between two command lists)
        // continues: its queries belong to a region of the previous command buffer, so a report of it cannot name them and reads
        // as visible when draws were counted, 0 otherwise
        queries_->active = armed;
        queries_->seg_count = segments != 0 ? 2 : 0;
    }
    cond_active_ = false;
    // a new VkCommandBuffer starts with no dependency behind it: the first pass / transfer after it brings everything in
    barrier_pending_ = true;
    hazard_kinds_ = kHazardFull;
    attach_written_.clear();
}

namespace {
}

// =====================================================================================================
// Programs, textures
// =====================================================================================================

namespace {

/// The exact draw caches (Executor::DrawCache) are OFF by default (nightC A/B: no measurable gain, 5.34 vs 5.38 us/draw): NVNVK_DRAW_CACHE=1 turns them
/// on; =verify keeps them on and, on every hit, recomputes the cached result from scratch (programs, vertex input, stage descriptor sets and c[0]
/// tables, without the pool lookup memory) and counts / logs every difference (a difference is a cache bug).
int DrawCacheMode() {
    static const int mode = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_DRAW_CACHE");
        if (e && std::string_view(e) == "verify") {
            return 2;
        }
        return e && e[0] == '1' ? 1 : 0;
    }();
    return mode != 0 && !(Runtime::Get().texture_backing && Runtime::Get().texture_backing->AuditEnabled()) ? mode : 0;
}
bool DrawCacheEnabled() {
    return DrawCacheMode() != 0;
}
bool DrawCacheVerify() {
    return DrawCacheMode() == 2;
}

/// NVNVK_ALPHA_TEST=0 turns the alpha test emulation off (fragment shaders ignore nvnColorStateSetAlphaTest, the behaviour before it
/// existed). On by default: the function and reference become a specialisation of fragment shaders that write render target 0.
bool AlphaTestEnabled() {
    static const bool on = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_ALPHA_TEST");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// The alpha test part of the specialisation inputs (SpecInputs::alpha_func / alpha_ref) for the bound color state.
void SetAlphaSpec(Shaders::SpecInputs& spec, u32 alpha_func, float alpha_ref) {
    spec.alpha_func = AlphaTestEnabled() ? alpha_func : Shaders::kNvnAlphaFuncAlways;
    spec.alpha_ref = alpha_ref;
}

void VerifyMismatch(const char* what, u32 stage, u64 program_hash, std::size_t offset) {
    static std::atomic<u32> logged{0};
    PerfStats& perf = Perf();
    perf.cache_verify_mismatch.fetch_add(1, std::memory_order_relaxed);
    if (logged.fetch_add(1, std::memory_order_relaxed) < 40) {
        NVNVK_LOG_ERROR("DRAW CACHE VERIFY MISMATCH: %s (stage %u, program %016llx, first differing byte %llu)", what, stage,
                        static_cast<unsigned long long>(program_hash), static_cast<unsigned long long>(offset));
    }
}

/// Draw-time policy for a shader that is not realised yet: wait (exact image, default) or skip the draw
/// (NVNVK_SHADER_WAIT=skip: no frame stall, the geometry pops in a few frames later). See docs/shader-translation.md.
Shaders::WaitPolicy ShaderWaitPolicy() {
    static const Shaders::WaitPolicy policy = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_WAIT");
        return e && std::string_view(e) == "skip" ? Shaders::WaitPolicy::Skip : Shaders::WaitPolicy::Block;
    }();
    return policy;
}

/// A draw problem worth reporting once per distinct text.
void ReportOnce(const std::string& what) {
    // Called for most draws with the same few texts (descriptor notes): a hash lookup finds the counter of a known text.
    static std::mutex m;
    static std::unordered_map<std::string, Usage::Slot*> seen; // text -> its "problem: <text>" usage counter
    std::scoped_lock lock{m};
    if (const auto it = seen.find(what); it != seen.end()) {
        it->second->fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (seen.size() < 200) {
        Usage::Slot* slot = Usage::GetSlot("problem: " + what);
        slot->fetch_add(1, std::memory_order_relaxed);
        seen.emplace(what, slot);
    } else {
        Usage::Add("problem: " + what);
    }
    NVNVK_LOG_ERROR("draw: %s (reported once)", what.c_str());
}

} // namespace

bool Executor::DepthStencilMayWrite() const {
    if (!s_.depth.tex || !s_.depth_stencil_valid) {
        return false;
    }
    const Guest::DepthStencilStateData& ds = s_.depth_stencil;
    if ((s_.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && ds.depth_test && ds.depth_write) {
        return true;
    }
    if ((s_.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) && ds.stencil_test && (s_.stencil_mask[0] || s_.stencil_mask[1])) {
        const bool keep_front = ToStencilOp(ds.front_fail) == VK_STENCIL_OP_KEEP && ToStencilOp(ds.front_depth_fail) == VK_STENCIL_OP_KEEP &&
                                ToStencilOp(ds.front_depth_pass) == VK_STENCIL_OP_KEEP;
        const bool keep_back = ToStencilOp(ds.back_fail) == VK_STENCIL_OP_KEEP && ToStencilOp(ds.back_depth_fail) == VK_STENCIL_OP_KEEP &&
                               ToStencilOp(ds.back_depth_pass) == VK_STENCIL_OP_KEEP;
        return !(keep_front && keep_back);
    }
    return false;
}

bool Executor::PrepareSampledTextures(const ResolvedProgram& rp, bool& cacheable, bool& has_uses, bool& writes) {
    cacheable = false;
    has_uses = false;
    writes = false;
    struct Use {
        Texture* tex; ///< pinned by keep_ (see lookup below): valid until this Executor is destroyed
        VkImageLayout layout;
        bool written;
    };
    // Reused scratch list (a draw samples a handful of textures): no heap allocation per draw; emptied on every exit.
    static thread_local std::vector<Use> uses;
    struct UsesReset {
        std::vector<Use>& v;
        ~UsesReset() { v.clear(); }
    } uses_reset{uses};
    uses.clear();
    // Textures are pinned (one reference in keep_ per Executor, whatever the number of draws / stages that sample them); the pool cache
    // entry remembers that, so repeated lookups cost neither a weak_ptr::lock nor a keep_ entry (NVNVK_REPLAY_OPT bit 2).
    const bool tex_once = ReplayOptOn(kOptTexOnce);
    auto lookup = [&](u32 handle) -> Texture* {
        if (!handle || !s_.texture_pool) return nullptr;
        const Shaders::PooledTexture* pooled = dd_->pool_cache.Texture(*s_.texture_pool, handle);
        if (!pooled) return nullptr;
        if (!tex_once) {
            auto sp = pooled->texture.lock();
            if (!sp) return nullptr;
            keep_.push_back(sp);
            return sp.get();
        }
        if (pooled->raw && pooled->pinned_by == serial_) {
            return pooled->raw;
        }
        auto sp = pooled->texture.lock();
        if (!sp) return nullptr;
        Texture* raw = sp.get();
        if (raw->kept_serial != serial_) {
            raw->kept_serial = serial_;
            keep_.push_back(std::move(sp));
        }
        pooled->pinned_by = serial_;
        return raw;
    };
    for (u32 k = 0; k < rp.stages.size(); ++k) {
        const auto& b = rp.stages[k];
        if (!b.code || !b.iface) continue;
        const Shaders::StageResources& res = s_.resources[k];
        for (const auto& t : b.iface->textures) {
            if (Texture* tex = lookup(Shaders::TextureHandleOf(t, res))) {
                // a texture instruction on an image handle uses the image in its storage layout (descriptors.cpp)
                uses.push_back({tex, t.from_image_table ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false});
            }
        }
        for (const auto& i : b.iface->images) {
            if (Texture* tex = lookup(res.image_handle[i.slot])) {
                uses.push_back({tex, VK_IMAGE_LAYOUT_GENERAL, i.is_written});
            }
        }
    }
    if (uses.empty()) {
        cacheable = true;
        return true;
    }
    has_uses = true;
    // Depth feedback: the draw samples the depth buffer it is bound to. Valid in Vulkan only with the depth/stencil attachment in
    // DEPTH_STENCIL_READ_ONLY_OPTIMAL (also the layout of the sampled descriptor) and no depth/stencil writes in the pass.
    bool depth_feedback = false;
    if (s_.depth.tex) {
        for (const Use& u : uses) {
            depth_feedback |= u.tex == s_.depth.tex.get() && u.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    }
    const bool writes_depth = DepthStencilMayWrite();
    const bool desire_ro = depth_feedback && !writes_depth;
    if (depth_feedback && writes_depth) {
        std::string fs_hash = "?";
        if (const auto& prog = s_.programs[static_cast<u32>(StageSlot::Fragment)]; prog) {
            if (const auto data = std::static_pointer_cast<Shaders::ProgramData>(prog->backend_data);
                data && data->stages[static_cast<u32>(StageSlot::Fragment)]) {
                fs_hash = data->stages[static_cast<u32>(StageSlot::Fragment)]->blob->hash.Hex();
            }
        }
        ReportOnce(std::string("fragment ") + fs_hash + ": " +
                   std::string(std::string("a draw samples the bound depth buffer and writes depth/stencil (feedback loop, undefined on hardware as well): depth test ") +
                   std::to_string(s_.depth_stencil.depth_test) + " write " + std::to_string(s_.depth_stencil.depth_write) + " stencil test " +
                   std::to_string(s_.depth_stencil.stencil_test) + " masks " + std::to_string(s_.stencil_mask[0]) + "/" +
                   std::to_string(s_.stencil_mask[1])));
    }
    if (desire_ro) {
        for (Use& u : uses) {
            if (u.tex == s_.depth.tex.get() && u.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                u.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            }
        }
    }
    bool pass_mismatch = false;
    if (rendering_ && s_.depth.tex) {
        // a read-only pass can serve any draw that does not write depth/stencil; a writing draw or a draw needing the read-only
        // layout in a read-write pass starts a new pass
        pass_mismatch = depth_ro_pass_ ? writes_depth : desire_ro;
    }
    if (!rendering_ || pass_mismatch) {
        want_depth_ro_ = desire_ro;
    }
    TextureBacking& backing = *Runtime::Get().texture_backing;
    static const bool debug_tex = ::NvnVk::GetEnv("NVNVK_TEX_DEBUG") != nullptr;
    if (debug_tex) {
        static std::mutex dm;
        static std::vector<const Texture*> seen;
        std::scoped_lock lock{dm};
        for (const Use& u : uses) {
            if (std::find(seen.begin(), seen.end(), u.tex) != seen.end()) continue;
            seen.push_back(u.tex);
            const Texture& t = *u.tex;
            NVNVK_LOG_INFO("tex-debug: sampled %s %ux%u levels %u layers %u pool kind %d flags 0x%x offset 0x%llx needs_update %d layout %d",
                           t.format.info->name, t.width, t.height, t.levels, t.layers,
                           t.pool ? static_cast<int>(t.pool->kind) : -1, t.pool ? t.pool->flags : 0,
                           static_cast<unsigned long long>(t.pool_offset), backing.NeedsUpdate(const_cast<Texture&>(t)),
                           static_cast<int>(t.layout));
        }
    }
    auto is_attachment = [&](const Texture* t) {
        if (s_.depth.tex.get() == t) return true;
        for (u32 i = 0; i < s_.color_count; ++i) {
            if (s_.color[i].tex.get() == t) return true;
        }
        return false;
    };
    bool need_break = pass_mismatch;
    PassBreak reason = PassBreak::TextureLayout;
    for (const Use& u : uses) {
        Texture& t = *u.tex;
        const bool prepared = t.prepared_serial == serial_;
        if (t.layout != u.layout) {
            need_break = true;
        } else if (!prepared) {
            if (backing.NeedsUpdate(t)) {
                need_break = true;
                reason = PassBreak::TextureUpdate;
            } else {
                t.prepared_serial = serial_; // checked clean: not looked at again by the draws of this submission
            }
        }
    }
    if (need_break) {
        EndRenderingFor(reason);
    }
    if (need_break) {
        VkCommandBuffer cmd = session_.Cmd();
        // every layout change of this draw's textures goes into ONE vkCmdPipelineBarrier2, together with the memory dependency when
        // one is owed (a dependency on earlier attachment writes is covered by the image barriers of the textures that were rendered to;
        // the other attachment writes are ordered at the next pass start)
        std::vector<LayoutTransition> tr;
        auto flush = [&] {
            TransitionBarrier mem = TransitionBarrier::None;
            if (barrier_pending_ &&
                ChoosePassStartBarrier(PreciseBarriersEnabled(), true, hazard_kinds_, false, attach_written_.size()) == PassStartBarrier::Full) {
                mem = TransitionBarrier::Full;
            }
            TransitionTextures(cmd, tr, mem);
            if (mem == TransitionBarrier::Full) {
                barrier_pending_ = false;
                hazard_kinds_ = 0;
                attach_written_.clear();
                counter_dsts_.clear();
                cond_read_unsynced_ = false;
                Perf().barrier_full.fetch_add(1, std::memory_order_relaxed);
                Perf().barrier_site[7].fetch_add(1, std::memory_order_relaxed);
            }
            tr.clear();
        };
        for (const Use& u : uses) {
            Texture& t = *u.tex;
            if (is_attachment(&t) && u.layout != VK_IMAGE_LAYOUT_GENERAL && u.layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
                ReportOnce(std::string("a bound render target is also sampled by the draw (feedback loop): ") + t.format.info->name + " " +
                           std::to_string(t.width) + "x" + std::to_string(t.height) + ", sampled with the wrong layout");
            }
            if (t.prepared_serial != serial_) {
                backing.EnsureUpToDate(t, cmd, session_.Scope(), u.layout);
                t.prepared_serial = serial_;
            }
            for (const LayoutTransition& x : tr) {
                if (x.tex == &t) {
                    flush(); // one image twice in a dependency: the earlier transition goes out first
                    break;
                }
            }
            tr.push_back({&t, u.layout});
        }
        flush();
    }
    bool no_attachment = true;
    for (const Use& u : uses) {
        if (u.written) {
            backing.MarkGpuWritten(*u.tex);
            shader_writes_pending_ = true;
            writes = true;
        }
        if (backing.AuditEnabled()) {
            backing.AuditNoteSampled(*u.tex);
        }
        no_attachment = no_attachment && !is_attachment(u.tex);
    }
    // a draw with the same inputs may skip this function only when it samples no render target of the pass (those need the feedback
    // loop handling above on every draw)
    cacheable = no_attachment && !depth_feedback;
    return true;
}

// =====================================================================================================
// Dynamic state
// =====================================================================================================

struct DrawStateInput {
    VkPrimitiveTopology topology;
    const ResolvedProgram* rp;
};

namespace {

VkViewport MakeViewport(const GfxState& s, const DeviceState& dev, u32 i, u32 w, u32 h) {
    VkViewport v{};
    if (i >= s.viewport_count) {
        v.x = 0.0f;
        v.y = 0.0f;
        v.width = static_cast<float>(w);
        v.height = static_cast<float>(h);
        v.minDepth = 0.0f;
        v.maxDepth = 1.0f;
        return v;
    }
    const auto& r = s.viewports[i];
    v.x = r[0];
    v.width = r[2];
    // Window coordinates are memory rows in both origin modes (window y = texel row y). The modes differ in where NDC +y lands
    // (as GL's glClipControl): UPPER_LEFT puts NDC +1 at row 0, as Vulkan with a flipped viewport (negative height);
    // LOWER_LEFT (the NVN default, GL) puts NDC -1 at row 0: an unflipped Vulkan viewport. The display shows row 0 at the bottom
    // for LOWER_LEFT: the present blit flips (Window::Present).
    if (dev.origin_mode == Nvn::WindowOriginMode::UPPER_LEFT) {
        v.y = r[1] + r[3];
        v.height = -r[3];
    } else {
        v.y = r[1];
        v.height = r[3];
    }
    v.minDepth = std::clamp(s.depth_ranges[i][0], 0.0f, 1.0f);
    v.maxDepth = std::clamp(s.depth_ranges[i][1], 0.0f, 1.0f);
    return v;
}

VkRect2D MakeScissor(const GfxState& s, u32 i, u32 w, u32 h) {
    if (!s.scissor_set || i >= s.scissor_count) {
        return {{0, 0}, {w, h}};
    }
    const auto& r = s.scissors[i];
    s32 x = std::max(0, r.x);
    s32 y = std::max(0, r.y); // window y = memory row in both origin modes (see MakeViewport)
    const s32 right = std::max(x, r.x + std::max(0, r.w));
    s32 bottom = r.y + std::max(0, r.h);
    bottom = std::max(y, bottom);
    return {{x, y}, {static_cast<u32>(right - x), static_cast<u32>(bottom - y)}};
}

}  // namespace

void Executor::SetupDrawState(VkCommandBuffer cmd, const DrawStateInput& in) {
    Shaders::ProgramDevice& dev = *dd_->Program();
    const Shaders::ProgramFns& f = dev.fns;
    EmittedState& e = *emitted_;
    const GfxState& s = s_;
    const ResolvedProgram& rp = *in.rp;

    // Nothing that enters the dynamic state changed since the previous draw of this command buffer: it would compute and compare the same
    // DynState again (a 1.4 KB memset + build + 8 memcmps per draw). Only the per-draw feature usage counters still have to count.
    const bool skip_on = ReplayOptOn(kOptDynSkip);
    if (skip_on && e.valid && e.dyn_gen == dyn_gen_ && e.in_topology == in.topology && e.in_has_fragment == rp.has_fragment &&
        e.in_fragment_mask == rp.fragment_color_mask && e.in_depth_ro == depth_ro_pass_ &&
        e.in_area_w == render_area_.extent.width && e.in_area_h == render_area_.extent.height) {
        for (u32 i = 0; i < e.usage_n; ++i) {
            e.usage_slots[i]->fetch_add(1, std::memory_order_relaxed);
        }
        Perf().dyn_skipped.fetch_add(7, std::memory_order_relaxed);
        return;
    }
    e.usage_n = 0;
    auto note_usage = [&](Usage::Slot* slot) {
        if (e.usage_n < e.usage_slots.size()) {
            e.usage_slots[e.usage_n++] = slot;
        }
    };
    DynState d{};
    std::memset(static_cast<void*>(&d), 0, sizeof(d)); // padding bytes take part in the memcmp comparisons
    // ---- raster ----
    const Guest::PolygonStateData poly = s.polygon_valid ? s.polygon : Guest::PolygonStateData{};
    d.raster.cull = s.polygon_valid ? ToCullMode(poly.cull) : static_cast<VkCullModeFlags>(VK_CULL_MODE_NONE);
    const bool ccw = s.polygon_valid ? poly.front_face == static_cast<u32>(Nvn::FrontFace::CCW) : true;
    // NVN / GL facing is decided in NDC terms (y up). With the flipped viewport of UPPER_LEFT (see MakeViewport) the Vulkan
    // winding equals it; the unflipped LOWER_LEFT viewport mirrors y, which reverses the winding Vulkan sees: invert.
    const bool lower_left = device_.origin_mode != Nvn::WindowOriginMode::UPPER_LEFT;
    d.raster.front = (ccw != lower_left) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    d.raster.discard = s.rasterizer_discard;
    VkPolygonMode pm = VK_POLYGON_MODE_FILL;
    u32 offset_bit = static_cast<u32>(Nvn::PolygonOffsetEnable::FILL);
    if (s.polygon_valid) {
        switch (static_cast<Nvn::PolygonMode>(poly.mode)) {
        case Nvn::PolygonMode::POINT: pm = VK_POLYGON_MODE_POINT; offset_bit = static_cast<u32>(Nvn::PolygonOffsetEnable::POINT); break;
        case Nvn::PolygonMode::LINE: pm = VK_POLYGON_MODE_LINE; offset_bit = static_cast<u32>(Nvn::PolygonOffsetEnable::LINE); break;
        default: break;
        }
    }
    d.raster.polygon = pm;
    d.raster.bias_enable = s.polygon_valid && (poly.offset_enables & offset_bit) != 0;
    d.raster.bias_constant = s.poly_units;
    d.raster.bias_clamp = s.poly_clamp;
    d.raster.bias_slope = s.poly_factor;
    d.raster.line_width = std::max(s.line_width, 1.0f);
    d.raster.depth_clamp = s.depth_clamp;
    d.raster.depth_clip = !s.depth_clamp;
    // ---- topology ----
    d.topo.topology = in.topology;
    d.topo.restart = s.primitive_restart;
    // ---- depth / stencil ----
    const bool has_depth = s.depth.tex && (s.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT);
    const bool has_stencil = s.depth.tex && (s.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
    const Guest::DepthStencilStateData ds = s.depth_stencil_valid ? s.depth_stencil : Guest::DepthStencilStateData{};
    d.depth.test = has_depth && s.depth_stencil_valid && ds.depth_test;
    d.depth.write = has_depth && s.depth_stencil_valid && ds.depth_write && !depth_ro_pass_;
    d.depth.op = ToCompareOp(s.depth_stencil_valid ? static_cast<u32>(ds.depth_func) : static_cast<u32>(Nvn::DepthFunc::ALWAYS));
    d.depth.bounds_enable = has_depth && s.depth_bounds_enable;
    d.depth.bounds_min = s.depth_bounds_min;
    d.depth.bounds_max = s.depth_bounds_max;
    d.stencil.enable = has_stencil && s.depth_stencil_valid && ds.stencil_test;
    d.stencil.func = {ToCompareOp(ds.front_func), ToCompareOp(ds.back_func)};
    d.stencil.fail = {ToStencilOp(ds.front_fail), ToStencilOp(ds.back_fail)};
    d.stencil.depth_fail = {ToStencilOp(ds.front_depth_fail), ToStencilOp(ds.back_depth_fail)};
    d.stencil.pass = {ToStencilOp(ds.front_depth_pass), ToStencilOp(ds.back_depth_pass)};
    if (!s.depth_stencil_valid) {
        d.stencil.func = {VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_ALWAYS};
        d.stencil.fail = d.stencil.depth_fail = d.stencil.pass = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    }
    d.stencil.compare_mask = s.stencil_value_mask;
    d.stencil.write_mask = s.stencil_mask;
    if (depth_ro_pass_) {
        d.stencil.write_mask = {0, 0}; // read-only depth/stencil attachment (sampled by a draw of this pass)
    }
    d.stencil.reference = s.stencil_ref;
    // ---- multisample ----
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    for (u32 i = 0; i < s.color_count; ++i) {
        if (s.color[i].tex) {
            samples = s.color[i].tex->samples;
            break;
        }
    }
    if (samples == VK_SAMPLE_COUNT_1_BIT && s.depth.tex) {
        samples = s.depth.tex->samples;
    }
    d.ms.samples = samples;
    d.ms.sample_mask = s.sample_mask;
    d.ms.alpha_to_coverage = samples != VK_SAMPLE_COUNT_1_BIT && (s.multisample.flags & Guest::MultisampleFlag::AlphaToCoverage);
    // ---- blend / write masks ----
    const bool logic = s.color_state.logic_op != static_cast<u32>(Nvn::LogicOp::COPY);
    if (s.color_state.alpha_func != static_cast<u32>(Nvn::AlphaFunc::ALWAYS) && !AlphaTestEnabled()) {
        ReportNotImplementedFeature("nvnColorStateSetAlphaTest", "alpha test other than ALWAYS ignored (NVNVK_ALPHA_TEST=0)");
    }
    if (rp.has_fragment) {
        static UsageCache<10> alpha_usage;
        note_usage(alpha_usage.Bump(std::min<u32>(s.color_state.alpha_func, 9),
                                    [&] { return std::string("draw alpha test ") + Usage::AlphaFuncName(s.color_state.alpha_func); }));
        if (logic) {
            static UsageCache<1> logic_usage;
            note_usage(logic_usage.Bump(0, [] { return std::string("draw logic op enabled"); }));
        }
    }
    d.blend.logic_enable = logic;
    d.blend.logic = static_cast<VkLogicOp>(std::min<u32>(s.color_state.logic_op, 15));
    d.blend.count = s.color_count;
    d.blend.constants = s.blend_color;
    for (u32 i = 0; i < s.color_count && i < 8; ++i) {
        const Attachment& a = s.color[i];
        const bool bound = a.tex != nullptr;
        const bool blendable = bound && dd_->CanBlend(a.view.format);
        d.blend.enable[i] = bound && blendable && !logic && ((s.color_state.blend_enable >> i) & 1);
        const Guest::BlendStateData& b = s.blend[i];
        VkColorBlendEquationEXT& eq = d.blend.equation[i];
        if (s.blend_valid[i]) {
            eq.srcColorBlendFactor = ToBlendFactor(b.src_rgb);
            eq.dstColorBlendFactor = ToBlendFactor(b.dst_rgb);
            eq.colorBlendOp = ToBlendOp(b.eq_rgb);
            eq.srcAlphaBlendFactor = ToBlendFactor(b.src_alpha);
            eq.dstAlphaBlendFactor = ToBlendFactor(b.dst_alpha);
            eq.alphaBlendOp = ToBlendOp(b.eq_alpha);
        } else {
            eq.srcColorBlendFactor = eq.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            eq.dstColorBlendFactor = eq.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            eq.colorBlendOp = eq.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        VkColorComponentFlags mask = 0;
        const u32 bits = (s.channel_mask.mask >> (i * 4)) & 0xF;
        if (bits & 1) mask |= VK_COLOR_COMPONENT_R_BIT;
        if (bits & 2) mask |= VK_COLOR_COMPONENT_G_BIT;
        if (bits & 4) mask |= VK_COLOR_COMPONENT_B_BIT;
        if (bits & 8) mask |= VK_COLOR_COMPONENT_A_BIT;
        // Hardware only writes the targets the fragment shader declares (SPH output map); an unwritten output would
        // otherwise overwrite the attachment with undefined values.
        if (!rp.has_fragment || !((rp.fragment_color_mask >> i) & 1) || !bound) {
            mask = 0;
        }
        d.blend.write_mask[i] = mask;
        if (d.blend.enable[i] && rp.has_fragment && mask != 0) {
            char key[160];
            if (b.adv_mode != 0) {
                Usage::Add("draw blend ADVANCED (mode " + std::to_string(b.adv_mode) + ", unimplemented)");
            }
            // the key text is built once per distinct blend equation (cache: packed fields -> counter cell)
            const u64 packed = (u64{b.eq_rgb} & 0xF) | (u64{b.eq_alpha} & 0xF) << 4 | (u64{b.src_rgb} & 0xFF) << 8 |
                               (u64{b.dst_rgb} & 0xFF) << 16 | (u64{b.src_alpha} & 0xFF) << 24 | (u64{b.dst_alpha} & 0xFF) << 32;
            static std::mutex blend_usage_mutex;
            static std::unordered_map<u64, Usage::Slot*> blend_usage;
            Usage::Slot* slot;
            {
                std::scoped_lock lock{blend_usage_mutex};
                Usage::Slot*& cell = blend_usage[packed];
                if (!cell) {
                    std::snprintf(key, sizeof(key), "draw blend rgb %s %s %s | a %s %s %s", Usage::BlendEquationName(b.eq_rgb),
                                  Usage::BlendFuncName(b.src_rgb), Usage::BlendFuncName(b.dst_rgb),
                                  Usage::BlendEquationName(b.eq_alpha), Usage::BlendFuncName(b.src_alpha),
                                  Usage::BlendFuncName(b.dst_alpha));
                    cell = Usage::GetSlot(key);
                }
                slot = cell;
            }
            slot->fetch_add(1, std::memory_order_relaxed);
            note_usage(slot);
        } else if (!d.blend.enable[i] && bound && rp.has_fragment && mask != 0) {
            static UsageCache<1> blend_off_usage;
            note_usage(blend_off_usage.Bump(0, [] { return std::string("draw blend off (render target written)"); }));
        }
    }
    // ---- viewport / scissor ----
    const u32 w = render_area_.extent.width, h = render_area_.extent.height;
    d.vp.count = std::clamp<u32>(std::max(s.viewport_count, s.scissor_set ? s.scissor_count : 0u), 1u, 16u);
    d.vp.scissor_count = d.vp.count;
    for (u32 i = 0; i < d.vp.count; ++i) {
        d.vp.viewport[i] = MakeViewport(s, device_, i, w, h);
        d.vp.scissor[i] = MakeScissor(s, i, w, h);
    }

    // ---- pipeline backend: what the device cannot set dynamically goes into the pipeline key ----
    if (const Shaders::PipelineCache* pc = dev.pipelines.get()) {
        const Shaders::PipelineDynamicCaps& dc = pc->Dynamic();
        Shaders::PipelineStaticState& st = e.pipe_static;
        std::memset(static_cast<void*>(&st), 0, sizeof(st));
        st.topology_class = static_cast<u8>(Shaders::TopologyClassOf(in.topology));
        if (!dc.polygon_mode) st.polygon_mode = static_cast<u8>(d.raster.polygon);
        if (!dc.depth_clamp) st.depth_clamp = static_cast<u8>(d.raster.depth_clamp);
        if (!dc.depth_clip) st.depth_clip = static_cast<u8>(d.raster.depth_clip);
        if (!dc.rasterization_samples) st.samples = static_cast<u8>(d.ms.samples);
        if (!dc.sample_mask) st.sample_mask = d.ms.sample_mask;
        if (!dc.alpha_to_coverage) st.alpha_to_coverage = static_cast<u8>(d.ms.alpha_to_coverage);
        if (!dc.logic_op_enable) st.logic_enable = static_cast<u8>(d.blend.logic_enable);
        if (!dc.logic_op && d.blend.logic_enable) st.logic_op = static_cast<u8>(d.blend.logic);
        for (u32 i = 0; i < d.blend.count && i < 8; ++i) {
            if (!dc.color_blend_enable && d.blend.enable[i]) st.blend_enable |= 1u << i;
            // the equation only matters while blending is (or may be dynamically) on
            if (!dc.color_blend_equation && (dc.color_blend_enable || d.blend.enable[i])) st.blend_equation[i] = d.blend.equation[i];
            if (!dc.color_write_mask) st.write_mask |= (d.blend.write_mask[i] & 0xFu) << (i * 4);
        }
    }

    // ---- emission (diff against the command buffer's shadow) ----
    // (pipeline backend: setters of state its pipelines keep static are null, that state is part of the pipeline key above)
    const DynState& o = e.dyn;
    const bool all = !e.valid;
    u32 groups_emitted = 0, groups_skipped = 0;
    auto changed = [&](const auto& a, const auto& b) {
        const bool differs = all || std::memcmp(&a, &b, sizeof(a)) != 0;
        ++(differs ? groups_emitted : groups_skipped);
        return differs;
    };
    if (changed(d.raster, o.raster)) {
        vkCmdSetCullMode(cmd, d.raster.cull);
        vkCmdSetFrontFace(cmd, d.raster.front);
        vkCmdSetRasterizerDiscardEnable(cmd, d.raster.discard);
        vkCmdSetDepthBiasEnable(cmd, d.raster.bias_enable);
        vkCmdSetDepthBias(cmd, d.raster.bias_constant, d.raster.bias_clamp, d.raster.bias_slope);
        vkCmdSetLineWidth(cmd, d.raster.line_width);
        if (f.CmdSetPolygonMode) f.CmdSetPolygonMode(cmd, d.raster.polygon);
        if (f.CmdSetDepthClampEnable) f.CmdSetDepthClampEnable(cmd, d.raster.depth_clamp);
        if (f.CmdSetDepthClipEnable) f.CmdSetDepthClipEnable(cmd, d.raster.depth_clip);
        if (f.CmdSetDepthClipNegativeOneToOne) f.CmdSetDepthClipNegativeOneToOne(cmd, VK_FALSE);
    }
    if (changed(d.topo, o.topo)) {
        vkCmdSetPrimitiveTopology(cmd, d.topo.topology);
        vkCmdSetPrimitiveRestartEnable(cmd, d.topo.restart);
    }
    if (changed(d.depth, o.depth)) {
        vkCmdSetDepthTestEnable(cmd, d.depth.test);
        vkCmdSetDepthWriteEnable(cmd, d.depth.write);
        vkCmdSetDepthCompareOp(cmd, d.depth.op);
        vkCmdSetDepthBoundsTestEnable(cmd, d.depth.bounds_enable);
        vkCmdSetDepthBounds(cmd, d.depth.bounds_min, d.depth.bounds_max);
    }
    if (changed(d.stencil, o.stencil)) {
        vkCmdSetStencilTestEnable(cmd, d.stencil.enable);
        const VkStencilFaceFlags faces[2] = {VK_STENCIL_FACE_FRONT_BIT, VK_STENCIL_FACE_BACK_BIT};
        for (u32 i = 0; i < 2; ++i) {
            vkCmdSetStencilOp(cmd, faces[i], d.stencil.fail[i], d.stencil.pass[i], d.stencil.depth_fail[i], d.stencil.func[i]);
            vkCmdSetStencilCompareMask(cmd, faces[i], d.stencil.compare_mask[i]);
            vkCmdSetStencilWriteMask(cmd, faces[i], d.stencil.write_mask[i]);
            vkCmdSetStencilReference(cmd, faces[i], d.stencil.reference[i]);
        }
    }
    if (changed(d.ms, o.ms)) {
        if (f.CmdSetRasterizationSamples) f.CmdSetRasterizationSamples(cmd, d.ms.samples);
        const VkSampleMask masks[2] = {d.ms.sample_mask, d.ms.sample_mask};
        if (f.CmdSetSampleMask) f.CmdSetSampleMask(cmd, d.ms.samples, masks);
        if (f.CmdSetAlphaToCoverageEnable) f.CmdSetAlphaToCoverageEnable(cmd, d.ms.alpha_to_coverage);
        if (f.CmdSetAlphaToOneEnable) f.CmdSetAlphaToOneEnable(cmd, VK_FALSE);
    }
    if (changed(d.blend, o.blend)) {
        if (f.CmdSetLogicOpEnable) f.CmdSetLogicOpEnable(cmd, d.blend.logic_enable);
        if (f.CmdSetLogicOp) f.CmdSetLogicOp(cmd, d.blend.logic);
        if (d.blend.count) {
            if (f.CmdSetColorBlendEnable) f.CmdSetColorBlendEnable(cmd, 0, d.blend.count, d.blend.enable.data());
            if (f.CmdSetColorBlendEquation) f.CmdSetColorBlendEquation(cmd, 0, d.blend.count, d.blend.equation.data());
            if (f.CmdSetColorWriteMask) f.CmdSetColorWriteMask(cmd, 0, d.blend.count, d.blend.write_mask.data());
        }
        vkCmdSetBlendConstants(cmd, d.blend.constants.data());
    }
    if (changed(d.vp, o.vp)) {
        vkCmdSetViewportWithCount(cmd, d.vp.count, d.vp.viewport.data());
        vkCmdSetScissorWithCount(cmd, d.vp.scissor_count, d.vp.scissor.data());
    }
    if (groups_emitted != 0) {
        Perf().dyn_groups.fetch_add(groups_emitted, std::memory_order_relaxed);
    }
    if (groups_skipped != 0) {
        Perf().dyn_skipped.fetch_add(groups_skipped, std::memory_order_relaxed);
    }
    e.dyn = d;
    e.valid = true;
    e.dyn_gen = dyn_gen_;
    e.in_topology = in.topology;
    e.in_has_fragment = rp.has_fragment;
    e.in_fragment_mask = rp.fragment_color_mask;
    e.in_depth_ro = depth_ro_pass_;
    e.in_area_w = render_area_.extent.width;
    e.in_area_h = render_area_.extent.height;
}

// =====================================================================================================
// Draw
// =====================================================================================================

void Executor::Do(const CmdDraw& c) {
    Draw(c);
}

void Executor::Draw(const CmdDraw& c) {
    PerfStats& perf = Perf();
    perf.draws.fetch_add(1, std::memory_order_relaxed);
    auto skip = [&](const char* why) {
        perf.draws_skipped.fetch_add(1, std::memory_order_relaxed);
        if (why) ReportOnce(why);
    };
    if (s_.render_disabled) {
        skip(nullptr);
        return;
    }
    ReplayLap lap;
    lap.Mark(ReplaySection::Usage);
    const bool indirect = c.indirect.pool != nullptr;
    const bool by_count = c.byte_count.pool != nullptr;
    if (!indirect && ((c.count == 0 && !by_count) || c.instance_count == 0)) {
        return;
    }
    {
        // feature usage: primitive x call kind (see docs/shader-translation.md)
        static UsageCache<16 * 8> kind_usage;
        static UsageCache<3> index_usage;
        const bool instanced = !indirect && c.instance_count > 1;
        const std::size_t kind = (static_cast<std::size_t>(std::min<u32>(c.mode, 15)) * 2 + (c.indexed ? 1 : 0)) * 4 +
                                 (indirect ? 2 : 0) + (instanced ? 1 : 0);
        kind_usage.Bump(kind, [&] {
            char key[96];
            std::snprintf(key, sizeof(key), "draw %s %s%s%s", Usage::PrimitiveName(c.mode), c.indexed ? "elements" : "arrays",
                          indirect ? " indirect" : "", instanced ? " instanced" : "");
            return std::string(key);
        });
        if (c.indexed) {
            index_usage.Bump(std::min<u32>(c.index_type, 2), [&] {
                return std::string("draw index type ") + (c.index_type == 0 ? "u8" : c.index_type == 1 ? "u16" : "u32");
            });
        }
    }
    if (indirect && c.indirect.pool->kind == MemoryPool::Kind::Mirrored) {
        ReportNotImplementedFeature("nvnCommandBufferDraw*Indirect", "indirect buffer in a mirrored pool");
        skip(nullptr);
        return;
    }
    Shaders::ProgramDevice* pdev = dd_->Program();
    if (!pdev) {
        skip("the program backend is unavailable on this device");
        return;
    }
    bool topo_ok = true;
    const bool quads = static_cast<Nvn::DrawPrimitive>(c.mode) == Nvn::DrawPrimitive::QUADS;
    VkPrimitiveTopology topology = ToTopology(c.mode, topo_ok);
    if (!topo_ok || quads) {
        ReportNotImplementedFeature("nvnCommandBufferDraw*", quads ? "QUADS primitives (the game uses TRIANGLES / TRIANGLE_STRIP only)"
                                                                  : "LINE_LOOP primitives");
        skip(nullptr);
        return;
    }
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    if (c.indexed) {
        bool ok;
        index_type = ToIndexType(c.index_type, ok);
        if (!ok) {
            ReportNotImplementedFeature("nvnCommandBufferDrawElements*", "UNSIGNED_BYTE indices");
            skip(nullptr);
            return;
        }
        if (!c.index.Valid() || c.index.pool->kind == MemoryPool::Kind::Mirrored) {
            ReportNotImplementedFeature("nvnCommandBufferDrawElements*", "index buffer in a mirrored/unmapped pool");
            skip(nullptr);
            return;
        }
    }
    if (s_.color_count == 0 && !s_.depth.tex) {
        skip("draw without render targets");
        return;
    }
    if (!s_.programs[static_cast<u32>(StageSlot::Vertex)]) {
        skip("draw without a bound vertex program");
        return;
    }

    BreakPassOnXfbHazard(c);

    lap.Mark(ReplaySection::ResolveProgram);
    // ---- draw cache: same programs / attribute formats / texture handles / pool contents / layouts / render targets as the previous
    //      draw of this command buffer => its resolved programs and texture preparation are still exact ----
    const bool cache_on = DrawCacheEnabled();
    DrawCache::Sig sig;
    bool hit = false;
    if (cache_on) {
        for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
            const Program* prog = s_.programs[k].get();
            sig.program[k] = prog;
            sig.backend[k] = prog ? prog->backend_data.get() : nullptr;
            sig.tex_version[k] = s_.resources[k].tex_version;
        }
        sig.attrib_version = s_.attrib_version;
        sig.rt_version = s_.rt_version;
        sig.texture_pool = s_.texture_pool.get();
        sig.sampler_pool = s_.sampler_pool.get();
        sig.texture_epoch = s_.texture_pool ? s_.texture_pool->epoch.load(std::memory_order_acquire) : 0;
        sig.sampler_epoch = s_.sampler_pool ? s_.sampler_pool->epoch.load(std::memory_order_acquire) : 0;
        sig.layout_epoch = LayoutEpoch();
        // the alpha test is part of the fragment shader variant: a change of function (or of the reference while a test is on)
        // must resolve the programs again
        sig.alpha_func = AlphaTestEnabled() ? Shaders::EncodeAlphaFunc(s_.color_state.alpha_func) : Shaders::kAlphaFuncAlways;
        if (sig.alpha_func != Shaders::kAlphaFuncAlways) {
            std::memcpy(&sig.alpha_ref_bits, &s_.alpha_ref, sizeof(sig.alpha_ref_bits));
        }
        hit = draw_cache_ && draw_cache_->valid && session_.HasOpenCommandBuffer() && cmd_generation_ == session_.CmdGeneration() &&
              !depth_ro_pass_ && draw_cache_->sig == sig;
    }
    ResolvedProgram local_rp;
    const ResolvedProgram* rpp = nullptr;
    if (hit) {
        rpp = &draw_cache_->rp;
        perf.cache_draw_hits.fetch_add(1, std::memory_order_relaxed);
        if (DrawCacheVerify()) {
            // verify mode: resolve the programs again from scratch (no pool lookup memory) and compare with the cached resolution
            perf.cache_verify_checks.fetch_add(1, std::memory_order_relaxed);
            Shaders::SpecInputs vspec;
            for (u32 i = 0; i < 32; ++i) {
                vspec.vertex_attribute_types[i] = Shaders::AttribType::Float;
                if (i < s_.attrib_count && s_.attribs[i].format != 0) {
                    const FormatInfo* fi = GetFormatInfo(s_.attribs[i].format);
                    if (fi) vspec.vertex_attribute_types[i] = AttribTypeOf(fi->vertex);
                }
            }
            Shaders::PoolBindings vpools{s_.texture_pool.get(), s_.sampler_pool.get(), nullptr};
            Shaders::PoolTextureQuery vquery{vpools, s_.resources};
            vspec.textures = &vquery;
            SetAlphaSpec(vspec, s_.color_state.alpha_func, s_.alpha_ref);
            std::array<Shaders::ProgramPipelineState, 5> vres;
            std::array<const Program*, 5> vfor{};
            bool same = true;
            for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
                const auto& prog = s_.programs[k];
                if (!prog) {
                    same = same && !draw_cache_->rp.stages[k].code;
                    continue;
                }
                u32 reuse = k;
                for (u32 j = 0; j < k; ++j) {
                    if (vfor[j] == prog.get()) {
                        reuse = j;
                        break;
                    }
                }
                if (reuse == k) {
                    vres[k] = Shaders::ResolveProgram(ctx_, *prog, vspec, ShaderWaitPolicy());
                    vfor[k] = prog.get();
                }
                if (vres[reuse].status != Shaders::ProgramPipelineState::Status::Ready ||
                    vres[reuse].stages[k].code != draw_cache_->rp.stages[k].code ||
                    vres[reuse].stages[k].iface != draw_cache_->rp.stages[k].iface) {
                    same = false;
                }
            }
            if (!same) {
                VerifyMismatch("resolved programs", 0, 0, 0);
            }
        }
    } else {
        // ---- resolve the programs bound per stage ----
        Shaders::SpecInputs spec;
        if (ReplayOptOn(kOptTexOnce)) {
            if (attrib_types_version_ != s_.attrib_version) {
                for (u32 i = 0; i < 32; ++i) {
                    Shaders::AttribType t = Shaders::AttribType::Float;
                    if (i < s_.attrib_count && s_.attribs[i].format != 0) {
                        const FormatInfo* fi = GetFormatInfo(s_.attribs[i].format);
                        if (fi) t = AttribTypeOf(fi->vertex);
                    }
                    attrib_types_[i] = static_cast<u8>(t);
                }
                attrib_types_version_ = s_.attrib_version;
            }
            for (u32 i = 0; i < 32; ++i) {
                spec.vertex_attribute_types[i] = static_cast<Shaders::AttribType>(attrib_types_[i]);
            }
            if (!shader_manager_) {
                shader_manager_ = Shaders::GetShaderProgramBackend().Manager(ctx_);
            }
        } else {
            for (u32 i = 0; i < 32; ++i) {
                spec.vertex_attribute_types[i] = Shaders::AttribType::Float;
                if (i < s_.attrib_count && s_.attribs[i].format != 0) {
                    const FormatInfo* fi = GetFormatInfo(s_.attribs[i].format);
                    if (fi) spec.vertex_attribute_types[i] = AttribTypeOf(fi->vertex);
                }
            }
        }
        Shaders::PoolBindings pools{s_.texture_pool.get(), s_.sampler_pool.get(), &dd_->pool_cache};
        Shaders::PoolTextureQuery query{pools, s_.resources};
        spec.textures = &query;
        SetAlphaSpec(spec, s_.color_state.alpha_func, s_.alpha_ref);
        std::array<Shaders::ProgramPipelineState, 5> resolved;
        std::array<const Program*, 5> resolved_for{};
        for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
            const auto& prog = s_.programs[k];
            if (!prog) continue;
            u32 reuse = k;
            for (u32 j = 0; j < k; ++j) {
                if (resolved_for[j] == prog.get()) {
                    reuse = j;
                    break;
                }
            }
            if (reuse == k) {
                resolved[k] = Shaders::ResolveProgram(ctx_, *prog, spec, ShaderWaitPolicy(), shader_manager_.get());
                resolved_for[k] = prog.get();
                if (resolved[k].status == Shaders::ProgramPipelineState::Status::Pending) {
                    // NVNVK_SHADER_WAIT=skip: the shader is still being realised, the draw is dropped instead of stalling the frame
                    Usage::Add("draw skipped: shader pending (NVNVK_SHADER_WAIT=skip)");
                    skip(nullptr);
                    return;
                }
                if (resolved[k].status != Shaders::ProgramPipelineState::Status::Ready) {
                    skip(("program unusable: " + resolved[k].error).c_str());
                    return;
                }
                local_rp.Keep(resolved[k].keep_alive);
            }
            const Shaders::ProgramPipelineState& st = resolved[reuse];
            local_rp.stages[k] = st.stages[k];
        }
        const auto& vs = local_rp.stages[static_cast<u32>(StageSlot::Vertex)];
        if (!vs.code || !vs.iface) {
            skip("the bound program has no vertex stage");
            return;
        }
        // pipeline backend: locations the SPIR-V declares without loading them get the zero dummy attribute (a pipeline with dynamic vertex
        // input needs one for every declared input, VUID-vkCmdDraw-Input-07939; shader objects: vertex_inputs is 0)
        local_rp.vertex_input_extra = vs.code->vertex_inputs & ~vs.iface->vertex_input_mask;
        local_rp.vertex_input_mask = vs.iface->vertex_input_mask | local_rp.vertex_input_extra;
        const auto& fs = local_rp.stages[static_cast<u32>(StageSlot::Fragment)];
        local_rp.has_fragment = fs.code != nullptr && fs.iface;
        if (local_rp.has_fragment) {
            local_rp.fragment_color_mask = fs.iface->fragment_color_mask;
        }
        rpp = &local_rp;
    }
    const ResolvedProgram& rp = *rpp;
    Shaders::PoolBindings pools{s_.texture_pool.get(), s_.sampler_pool.get(), &dd_->pool_cache};
    pools.pin_serial = ReplayOptOn(kOptTexOnce) ? serial_ : 0; // textures sampled by this draw are pinned by PrepareSampledTextures

    if (s_.conditional && !dd_->begin_conditional) {
        ReportNotImplementedFeature("nvnCommandBufferSetRenderEnableConditional", "VK_EXT_conditional_rendering is unavailable");
    }

    // ---- everything that records outside a render pass ----
    lap.Mark(ReplaySection::PrepareTextures);
    bool tex_cacheable = false, tex_has_uses = false, tex_writes = false;
    if (hit) {
        // nothing the preparation looks at changed since the previous draw (the textures are kept alive by this Executor already)
        if (draw_cache_->has_uses && !rendering_) {
            want_depth_ro_ = false; // what PrepareSampledTextures does for a draw that samples textures but no depth buffer
        }
        if (draw_cache_->shader_writes) {
            shader_writes_pending_ = true;
        }
    } else {
        PrepareSampledTextures(rp, tex_cacheable, tex_has_uses, tex_writes);
    }
    lap.Mark(ReplaySection::BeginRendering);
    BeginRendering();
    if (!rendering_) {
        skip(nullptr);
        return;
    }
    VkCommandBuffer cmd = session_.Cmd();
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState();
    }
    ResyncAfterTextureKernels();
    EmittedState& e = *emitted_;
    if (cache_on && !hit) {
        // store what this draw established (after the transitions of the preparation and of BeginRendering)
        DrawCache& dc = *draw_cache_;
        dc.valid = tex_cacheable;
        dc.sig = sig;
        dc.sig.layout_epoch = LayoutEpoch();
        dc.has_uses = tex_has_uses;
        dc.shader_writes = tex_writes;
        dc.rp = rp;
    }
    lap.Mark(ReplaySection::BindShaders);
    if (!e.descriptor_buffer_bound) {
        Shaders::BindDescriptorBuffer(*pdev, cmd);
        e.descriptor_buffer_bound = true;
    }
    // shaders (shader objects; the pipeline backend binds its pipeline once the vertex input is known, below)
    const bool use_pipelines = pdev->pipelines != nullptr;
    std::array<const Shaders::StageCode*, Shaders::kGraphicsStageSlotCount> codes{};
    for (u32 k = 0; k < codes.size(); ++k) {
        codes[k] = rp.stages[k].code;
    }
    bool shaders_rebound = false;
    if (!use_pipelines) {
        if (!e.shaders_bound || codes != e.shaders) {
            shaders_rebound = true;
            static constexpr std::array<VkShaderStageFlagBits, 5> kStages = {
                VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
            std::array<VkShaderEXT, Shaders::kGraphicsStageSlotCount> shaders{};
            for (u32 k = 0; k < shaders.size(); ++k) {
                shaders[k] = codes[k] ? codes[k]->shader : VK_NULL_HANDLE;
            }
            pdev->fns.CmdBindShaders(cmd, 5, kStages.data(), shaders.data());
            e.shaders = codes;
            e.shaders_bound = true;
            perf.shader_binds.fetch_add(1, std::memory_order_relaxed);
        } else {
            perf.shader_bind_skips.fetch_add(1, std::memory_order_relaxed);
        }
    }

    lap.Mark(ReplaySection::DynamicState);
    DrawStateInput in{topology, &rp};
    SetupDrawState(cmd, in);

    lap.Mark(ReplaySection::VertexInput);
    // ---- vertex input: rebuilt only when the attribute / stream formats, the vertex shader's inputs or which streams have a buffer change ----
    DrawCache& dc = *draw_cache_;
    const bool vi_hit_raw = cache_on && dc.vi_valid && dc.vi_mask == rp.vertex_input_mask && dc.vi_attrib_version == s_.attrib_version &&
                            dc.vi_stream_version == s_.stream_version && dc.vi_real_version == s_.vb_real_version;
    const bool verify_vi = vi_hit_raw && DrawCacheVerify(); // verify mode: rebuild anyway and compare with what the entry holds
    const bool vi_hit = vi_hit_raw && !verify_vi;
    const u64 vi_hash_before = dc.vi_hash;
    const u32 vi_bc_before = dc.vi_binding_count, vi_ac_before = dc.vi_attr_count;
    if (!vi_hit) {
        dc.vi_binding_count = dc.vi_attr_count = 0;
        dc.vi_stream_used.fill(false);
        dc.vi_dummy_used = false;
        u64 vi_hash = 0xcbf29ce484222325ull;
        for (u32 loc = 0; loc < 32; ++loc) {
            if (!(rp.vertex_input_mask & (1u << loc))) continue;
            bool real = false;
            VkFormat vkfmt = VK_FORMAT_UNDEFINED;
            if (loc < s_.attrib_count && s_.attribs[loc].format != 0 && !(rp.vertex_input_extra & (1u << loc))) {
                const Guest::VertexAttribStateData& a = s_.attribs[loc];
                const FormatInfo* fi = GetFormatInfo(a.format);
                vkfmt = fi ? fi->vertex : VK_FORMAT_UNDEFINED;
                if (vkfmt == VK_FORMAT_UNDEFINED) {
                    ReportOnce("vertex attribute with a non-vertex NVN format " + std::to_string(a.format));
                } else if (a.stream < 32 && s_.vertex_buffers[a.stream].address != 0 && s_.vertex_buffers[a.stream].size != 0 &&
                           a.stream < s_.stream_count) {
                    real = true;
                }
            }
            VkVertexInputAttributeDescription2EXT& ad = dc.vi_attrs[dc.vi_attr_count++];
            ad = {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
            ad.location = loc;
            if (real) {
                const Guest::VertexAttribStateData& a = s_.attribs[loc];
                ad.binding = a.stream;
                ad.format = vkfmt;
                ad.offset = a.offset;
                dc.vi_stream_used[a.stream] = true;
            } else {
                ad.binding = kDummyBinding;
                ad.format = VK_FORMAT_R32G32B32A32_SFLOAT;
                ad.offset = 0;
                dc.vi_dummy_used = true;
            }
            vi_hash = HashMix(HashMix(HashMix(vi_hash, ad.location), ad.binding), HashMix(ad.format, ad.offset));
        }
        for (u32 b = 0; b < 32; ++b) {
            if (!dc.vi_stream_used[b]) continue;
            VkVertexInputBindingDescription2EXT& bd = dc.vi_bindings[dc.vi_binding_count++];
            bd = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
            bd.binding = b;
            bd.stride = s_.streams[b].stride;
            const u32 divisor = s_.streams[b].divisor;
            bd.inputRate = divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
            bd.divisor = 1;
            if (divisor > 1) {
                ReportOnce("vertex stream divisor > 1 (needs VK_EXT_vertex_attribute_divisor): treated as 1");
            }
            vi_hash = HashMix(HashMix(vi_hash, b), HashMix(bd.stride, divisor));
        }
        if (dc.vi_dummy_used) {
            VkVertexInputBindingDescription2EXT& bd = dc.vi_bindings[dc.vi_binding_count++];
            bd = {VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
            bd.binding = kDummyBinding;
            bd.stride = 0;
            bd.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
            bd.divisor = 1;
            vi_hash = HashMix(vi_hash, 0xdead);
        }
        dc.vi_hash = vi_hash;
        dc.vi_mask = rp.vertex_input_mask;
        dc.vi_attrib_version = s_.attrib_version;
        dc.vi_stream_version = s_.stream_version;
        dc.vi_real_version = s_.vb_real_version;
        dc.vi_valid = true;
        if (verify_vi) {
            perf.cache_verify_checks.fetch_add(1, std::memory_order_relaxed);
            if (dc.vi_hash != vi_hash_before || dc.vi_binding_count != vi_bc_before || dc.vi_attr_count != vi_ac_before) {
                VerifyMismatch("vertex input description", 0, 0, 0);
            }
        }
    } else {
        perf.cache_vi_hits.fetch_add(1, std::memory_order_relaxed);
    }
    const std::array<bool, 32>& stream_used = dc.vi_stream_used;
    const bool dummy_used = dc.vi_dummy_used;
    if (use_pipelines) {
        // ---- pipeline backend: stages + attachment formats + static state (SetupDrawState) + static vertex input ----
        Shaders::GraphicsPipelineKey key;
        std::memset(static_cast<void*>(&key), 0, sizeof(key));
        for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
            key.stage[k] = codes[k] ? codes[k]->id : 0;
        }
        key.color_count = std::min<u32>(s_.color_count, 8);
        for (u32 i = 0; i < key.color_count; ++i) {
            key.color_format[i] = s_.color[i].tex ? s_.color[i].view.format : VK_FORMAT_UNDEFINED;
        }
        if (s_.depth.tex) {
            if (s_.depth.tex->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) key.depth_format = s_.depth.view.format;
            if (s_.depth.tex->aspect & VK_IMAGE_ASPECT_STENCIL_BIT) key.stencil_format = s_.depth.view.format;
        }
        key.vertex_input = pdev->fns.CmdSetVertexInput ? 0 : dc.vi_hash;
        key.st = e.pipe_static;
        if (!e.pipeline || std::memcmp(&key, &e.pipe_key, sizeof(key)) != 0) {
            const Shaders::VertexInputDesc vi{{dc.vi_bindings.data(), dc.vi_binding_count}, {dc.vi_attrs.data(), dc.vi_attr_count}};
            const VkPipeline pipeline = pdev->pipelines->Graphics(key, codes, vi);
            if (!pipeline) {
                e.pipeline = VK_NULL_HANDLE;
                skip("graphics pipeline creation failed (see the log)");
                return;
            }
            if (pipeline != e.pipeline) {
                // vkCmdBindPipeline must not be recorded while transform feedback is active (VUID-vkCmdBindPipeline-None-02323): an
                // open capture is closed here (its byte counts go to the counters) and SyncXfbForDraw below resumes it from them
                if (xfb_host_active_) {
                    EndXfbHost(cmd, s_.xfb_counter.Valid() ? &s_.xfb_counter : nullptr);
                }
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                perf.shader_binds.fetch_add(1, std::memory_order_relaxed);
                shaders_rebound = true; // the vertex input is set again after the bind (the validation layer expects that order)
            }
            e.pipeline = pipeline;
            e.pipe_key = key;
        } else {
            perf.shader_bind_skips.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // The vertex input state is part of the command buffer's dynamic state: it only has to be recorded again when the description
    // changed or the shaders were rebound since (VK_EXT_shader_object ties the vertex input to the bound vertex shader). Pipeline
    // backend without dynamic vertex input (setter null): the description is part of the pipeline key.
    if (pdev->fns.CmdSetVertexInput && !(cache_on && vi_hit && e.vertex_input_valid && !shaders_rebound)) {
        pdev->fns.CmdSetVertexInput(cmd, dc.vi_binding_count, dc.vi_bindings.data(), dc.vi_attr_count, dc.vi_attrs.data());
        e.vertex_input_hash = dc.vi_hash;
        e.vertex_input_valid = true;
    }
    // The transform feedback capture opens after the program is bound (pipeline backend: vkCmdBeginTransformFeedbackEXT needs the
    // capturing pipeline bound and no pipeline may be bound while it is active).
    SyncXfbForDraw(cmd);
    lap.Mark(ReplaySection::VertexBuffers);
    // vertex buffers
    for (u32 b = 0; b < 32; ++b) {
        VkBuffer buffer = VK_NULL_HANDLE;
        u64 offset = 0, size = 0;
        if (b == kDummyBinding) {
            if (!dummy_used) continue;
            buffer = dd_->DefaultAttributeBuffer();
            size = 16;
        } else {
            if (!stream_used[b]) continue;
            const VertexStreamBinding& vb = s_.vertex_buffers[b];
            const MemoryPool* pool = static_cast<const MemoryPool*>(vb.pool.get()); // raw: no reference count traffic per draw
            if (!pool || !pool->HasBuffer() || pool->kind == MemoryPool::Kind::Mirrored || vb.address < pool->base_address) {
                ReportOnce("vertex buffer in a mirrored/unmapped pool");
                continue;
            }
            buffer = pool->buffer;
            offset = vb.address - pool->base_address;
            size = std::min<u64>(vb.size, pool->size - offset);
        }
        if (e.vb_buffer[b] == buffer && e.vb_offset[b] == offset && e.vb_size[b] == size) continue;
        vkCmdBindVertexBuffers2(cmd, b, 1, &buffer, &offset, &size, nullptr);
        e.vb_buffer[b] = buffer;
        e.vb_offset[b] = offset;
        e.vb_size[b] = size;
    }

    lap.Mark(ReplaySection::Descriptors);
    // ---- descriptors ----
    const u64 retire = session_.RetireValue();
    Shaders::PoolResolver resolver(*pdev, pools);
    std::array<Problems::Item, 32> draw_problems; // only turned into text for a frame dump
    u32 draw_problem_count = 0;
    const u64 layout_epoch_now = cache_on ? LayoutEpoch() : 0;
    const u64 tex_epoch_now = cache_on && s_.texture_pool ? s_.texture_pool->epoch.load(std::memory_order_acquire) : 0;
    const u64 smp_epoch_now = cache_on && s_.sampler_pool ? s_.sampler_pool->epoch.load(std::memory_order_acquire) : 0;
    const bool verify = cache_on && DrawCacheVerify();
    // the memo needs the sampled textures pinned by PrepareSampledTextures (their raw pointers are read for the digest) and does not
    // combine with the older previous-draw cache
    const bool memo_on = !cache_on && ReplayOptOn(kOptDescCache) && ReplayOptOn(kOptTexOnce) && ReplayOptOn(kOptDescStage);
    static const bool memo_verify = ::NvnVk::GetEnv("NVNVK_DESC_VERIFY") != nullptr;
    StageKey memo_key;
    for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
        const Shaders::StageBinding& b = rp.stages[k];
        if (!b.code || !b.iface) continue;
        Shaders::StageResources& res = s_.resources[k];
        DrawCache::Stage& sc = dc.stage[k];
        if (cache_on && sc.valid && sc.iface == b.iface && sc.shader == b.code && sc.res_version == res.res_version &&
            sc.texture_pool == s_.texture_pool.get() && sc.sampler_pool == s_.sampler_pool.get() &&
            sc.texture_epoch == tex_epoch_now && sc.sampler_epoch == smp_epoch_now && sc.layout_epoch == layout_epoch_now) {
            // The set bound for this stage by an earlier draw of this command buffer is still exact: neither its inputs nor the
            // descriptor binding changed. Keep the per-draw statistics as if it had been rebuilt.
            perf.cache_stage_hits.fetch_add(1, std::memory_order_relaxed);
            if (verify) {
                perf.cache_verify_checks.fetch_add(1, std::memory_order_relaxed);
                Shaders::PoolBindings vp{s_.texture_pool.get(), s_.sampler_pool.get(), nullptr};
                Shaders::PoolResolver vres(*pdev, vp);
                std::vector<u8> fresh_set(pdev->set_size, 0);
                Shaders::WriteStageDescriptors(*pdev, b, res, vres, fresh_set.data());
                std::vector<u8> fresh_c0(Shaders::kC0Size, 0);
                Shaders::FillC0Table(std::span<u8>(fresh_c0.data(), fresh_c0.size()), static_cast<StageSlot>(k), res);
                if (fresh_set != sc.verify_set) {
                    std::size_t at = 0;
                    while (at < fresh_set.size() && at < sc.verify_set.size() && fresh_set[at] == sc.verify_set[at]) ++at;
                    VerifyMismatch("stage descriptor set", k, b.program_hash, at);
                } else if (fresh_c0 != sc.verify_c0) {
                    std::size_t at = 0;
                    while (at < fresh_c0.size() && fresh_c0[at] == sc.verify_c0[at]) ++at;
                    VerifyMismatch("stage c[0] table", k, b.program_hash, at);
                }
            }
            if (sc.descriptor_problem) {
                perf.descriptor_problems.fetch_add(1, std::memory_order_relaxed);
            }
            for (u32 i = 0; i < sc.problem_count; ++i) {
                Problems::Note(b.program_hash, sc.problem[i]);
                if (draw_problem_count < draw_problems.size()) {
                    draw_problems[draw_problem_count++] = sc.problem[i];
                }
            }
            if (sc.writes_ssbo) shader_writes_pending_ = true;
            continue;
        }
        // ---- stage descriptor set memo: every input of the set (shader interface, buffer ranges, resolved texture views / samplers /
        //      layouts, constants) digested into 128 bits; a later draw of the same command buffer with the same digest selects the set
        //      already written into the ring (valid while neither ring wrapped over it) instead of building it again ----
        DrawDevice::StageMemo* memo = nullptr;
        if (memo_on) {
            StageKey key;
            if (StageDescriptorKey(k, b, res, pools, key)) {
                memo = &dd_->stage_memo[key.a & (DrawDevice::kMemoSlots - 1)];
                const u64 wraps = pdev->ring.Wraps() * 0x100000001ull + dd_->UploadWraps();
                if (memo->valid && memo->k0 == key.a && memo->k1 == key.b && memo->retire == retire && memo->wraps == wraps) {
                    perf.memo_hits.fetch_add(1, std::memory_order_relaxed);
                    res.c0_address = memo->c0_address; // what a rebuild would have left in the stage's resources
                    if (memo_verify) {
                        perf.memo_checks.fetch_add(1, std::memory_order_relaxed);
                        Shaders::PoolBindings vp{s_.texture_pool.get(), s_.sampler_pool.get(), nullptr};
                        Shaders::PoolResolver vres(*pdev, vp);
                        std::vector<u8> fresh(pdev->set_size, 0);
                        Shaders::StageResources vres_in = res;
                        Shaders::WriteStageDescriptors(*pdev, b, vres_in, vres, fresh.data());
                        if (std::memcmp(fresh.data(), pdev->ring.CpuAt(memo->offset), pdev->set_size) != 0) {
                            perf.memo_mismatch.fetch_add(1, std::memory_order_relaxed);
                            VerifyMismatch("memoised stage descriptor set", k, b.program_hash, 0);
                        }
                    }
                    if (e.stage_offset[k] != memo->offset) {
                        Shaders::SetStageDescriptorOffset(*pdev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, static_cast<StageSlot>(k), memo->offset);
                        e.stage_offset[k] = memo->offset;
                    }
                    if (memo->descriptor_problem) {
                        perf.descriptor_problems.fetch_add(1, std::memory_order_relaxed);
                    }
                    for (u32 i = 0; i < memo->problem_count; ++i) {
                        Problems::Note(b.program_hash, memo->problem[i]);
                        if (draw_problem_count < draw_problems.size()) {
                            draw_problems[draw_problem_count++] = memo->problem[i];
                        }
                    }
                    if (memo->writes_ssbo) shader_writes_pending_ = true;
                    continue;
                }
                memo_key = key;
            } else {
                memo = nullptr;
            }
        }
        // c[0] holds nothing but the storage-buffer table: a stage whose shader does not read cbuf 0 needs no block at all, and one
        // without a bound storage buffer reads 0x700 zero bytes, i.e. the same persistent zero buffer every time (no 1.8 KB upload ring
        // allocation + clear per stage and draw; NVNVK_REPLAY_OPT bit 7)
        bool need_c0 = true, zero_c0 = false;
        if (ReplayOptOn(kOptC0Skip)) {
            need_c0 = false;
            for (const auto& u : b.iface->ubos) {
                if (u.cbuf == 0) {
                    need_c0 = true;
                    break;
                }
            }
            if (need_c0) {
                zero_c0 = true;
                for (u32 i = 0; i < Shaders::kNumSsbo; ++i) {
                    if (res.storage[i].address != 0) {
                        zero_c0 = false;
                        break;
                    }
                }
            }
        }
        if (zero_c0) {
            res.c0_address = pdev->zero_buffer.address;
        } else if (need_c0) {
            const DrawDevice::Alloc c0 = dd_->AllocateUpload(Shaders::kC0Size, retire);
            if (!c0.cpu) {
                skip("upload ring allocation failed");
                return;
            }
            res.c0_address = c0.address;
            Shaders::FillC0Table(std::span<u8>(c0.cpu, Shaders::kC0Size), static_cast<StageSlot>(k), res);
        }
        const Shaders::DescriptorWriteResult r =
            Shaders::EmitStageDescriptors(*pdev, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, b, res, resolver, retire);
        perf.desc_sets.fetch_add(1, std::memory_order_relaxed);
        perf.desc_writes.fetch_add(r.writes, std::memory_order_relaxed);
        e.stage_offset[k] = r.ring_offset;
        const bool descriptor_problem = !r.ok || r.fallbacks != 0;
        if (descriptor_problem) {
            perf.descriptor_problems.fetch_add(1, std::memory_order_relaxed); // resources that were missing (dummies bound)
        }
        bool writes_ssbo = false;
        for (u32 i = 0; i < r.problem_count; ++i) {
            Problems::Item item = r.problem[i];
            item.stage = static_cast<u8>(k);
            Problems::Note(b.program_hash, item);
            if (draw_problem_count < draw_problems.size()) {
                draw_problems[draw_problem_count++] = item;
            }
            sc.problem[i] = item;
        }
        for (const auto& s : b.iface->ssbos) {
            if (s.written) {
                shader_writes_pending_ = true;
                writes_ssbo = true;
            }
        }
        if (memo) {
            const bool complete = r.ok && r.ring_offset != ~0ull && r.problem_count <= memo->problem.size() &&
                                  !(r.problem_count != 0 && r.problem[r.problem_count - 1].kind == Problems::Kind::DescriptorRingFull);
            memo->valid = complete;
            if (complete) {
                memo->k0 = memo_key.a;
                memo->k1 = memo_key.b;
                memo->offset = r.ring_offset;
                memo->c0_address = res.c0_address;
                memo->retire = retire;
                memo->wraps = pdev->ring.Wraps() * 0x100000001ull + dd_->UploadWraps();
                memo->writes_ssbo = writes_ssbo;
                memo->descriptor_problem = descriptor_problem;
                memo->problem_count = static_cast<u8>(r.problem_count);
                for (u32 i = 0; i < r.problem_count; ++i) {
                    memo->problem[i] = sc.problem[i];
                }
                perf.memo_misses.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (cache_on) {
            // a set that could not be completed (ring full, no fallback image) is not remembered: the next draw tries again
            sc.valid = r.ok && !(r.problem_count != 0 && r.problem[r.problem_count - 1].kind == Problems::Kind::DescriptorRingFull);
            sc.iface = b.iface;
            sc.shader = b.code;
            sc.res_version = res.res_version;
            sc.texture_pool = s_.texture_pool.get();
            sc.sampler_pool = s_.sampler_pool.get();
            sc.texture_epoch = tex_epoch_now;
            sc.sampler_epoch = smp_epoch_now;
            sc.layout_epoch = layout_epoch_now;
            sc.writes_ssbo = writes_ssbo;
            sc.descriptor_problem = descriptor_problem;
            sc.problem_count = r.problem_count;
            if (verify) {
                // what a fresh computation of this entry gives right now: every later hit must still compute the same
                Shaders::PoolBindings vp{s_.texture_pool.get(), s_.sampler_pool.get(), nullptr};
                Shaders::PoolResolver vres(*pdev, vp);
                sc.verify_set.assign(pdev->set_size, 0);
                Shaders::WriteStageDescriptors(*pdev, b, res, vres, sc.verify_set.data());
                sc.verify_c0.assign(Shaders::kC0Size, 0);
                Shaders::FillC0Table(std::span<u8>(sc.verify_c0.data(), sc.verify_c0.size()), static_cast<StageSlot>(k), res);
            }
        }
    }
    if (draw_problem_count != 0) {
        perf.problem_draws.fetch_add(1, std::memory_order_relaxed);
    }

    lap.Mark(ReplaySection::DrawCall);
    // ---- the draw ----
    if (queries_ && queries_->active && !queries_->seg_open && rendering_ && InPassQueriesEnabled()) {
        // in-pass occlusion counting: the first draw of this pass after a Reset / Report opens a query inside the pass (it ends with the
        // Report or with the pass; the copy of its result is deferred to the end of the pass)
        QueryState& q = *queries_;
        if (q.next_occ < DrawDevice::kSlotsPerRegion) {
            q.seg_slot = q.region * DrawDevice::kSlotsPerRegion + q.next_occ++;
            vkCmdBeginQuery(cmd, dd_->occlusion_pool, q.seg_slot, 0);
            q.seg_open = true;
            if (q.seg_count++ == 0) {
                q.seg_first = q.seg_slot;
            }
        } else {
            ReportOnce("more than 512 occlusion query segments in one command buffer: counters stop");
        }
    }
    const bool cond = s_.conditional && dd_->begin_conditional;
    if (cond) {
        cond_read_unsynced_ = true;
        const auto pool = s_.cond.counter.pool;
        VkConditionalRenderingBeginInfoEXT ci{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
        ci.buffer = pool->buffer;
        ci.offset = s_.cond.counter.offset;
        ci.flags = s_.cond.mode == static_cast<u32>(Nvn::ConditionalRenderMode::RENDER_IF_EQUAL)
                       ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                       : 0;
        dd_->begin_conditional(cmd, &ci);
    }
    if (c.indexed) {
        const VkBuffer ib = c.index.pool->buffer;
        const u64 ioff = c.index.offset;
        if (e.index_buffer != ib || e.index_offset != ioff || e.index_type != index_type) {
            vkCmdBindIndexBuffer(cmd, ib, ioff, index_type);
            e.index_buffer = ib;
            e.index_offset = ioff;
            e.index_type = index_type;
        }
        if (indirect) {
            vkCmdDrawIndexedIndirect(cmd, c.indirect.pool->buffer, c.indirect.offset, 1, 0);
            keep_.push_back(c.indirect.pool);
        } else {
            vkCmdDrawIndexed(cmd, c.count, c.instance_count, 0, c.base_vertex, c.base_instance);
        }
    } else if (by_count) {
        dd_->draw_indirect_byte_count(cmd, c.instance_count, c.base_instance, c.byte_count.pool->buffer, c.byte_count.offset, 0,
                                      c.byte_stride);
        keep_.push_back(c.byte_count.pool);
    } else if (indirect) {
        vkCmdDrawIndirect(cmd, c.indirect.pool->buffer, c.indirect.offset, 1, 0);
        keep_.push_back(c.indirect.pool);
    } else {
        vkCmdDraw(cmd, c.count, c.instance_count, static_cast<u32>(c.first), c.base_instance);
    }
    if (cond) {
        dd_->end_conditional(cmd);
    }
    if (c.indexed && keep_index_ != c.index.pool.get()) {
        keep_.push_back(c.index.pool); // consecutive draws mostly index the same pool
        keep_index_ = c.index.pool.get();
    }
    if (profile_) {
        ++profile_->draws_in_pass;
    }
    if (xfb_host_active_) {
        perf.xfb_draws.fetch_add(1, std::memory_order_relaxed);
    }
    XfbTrace(xfb_host_active_ ? 'D' : 'd');
    if (FrameDump::Active()) {
        std::string problems;
        for (u32 i = 0; i < draw_problem_count; ++i) {
            problems += std::string(Shaders::StageName(static_cast<StageSlot>(draw_problems[i].stage))) + ": " +
                        Problems::Describe(draw_problems[i]) + "; ";
        }
        RecordFrameDumpDraw(c, rp, problems);
    }
}

void Executor::RecordFrameDumpDraw(const CmdDraw& c, const ResolvedProgram& rp, const std::string& problems) {
    FrameDump::DrawInfo d;
    d.mode = c.mode;
    d.indexed = c.indexed;
    d.index_type = c.index_type;
    d.count = c.count;
    d.first = c.first;
    d.base_vertex = c.base_vertex;
    d.base_instance = c.base_instance;
    d.instance_count = c.instance_count;
    for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
        const auto& prog = s_.programs[k];
        if (!prog || !rp.stages[k].code) continue;
        if (const auto data = std::static_pointer_cast<Shaders::ProgramData>(prog->backend_data); data && data->stages[k]) {
            d.shader[k] = data->stages[k]->blob->hash.Hex();
        }
    }
    auto target = [](u32 index, const Attachment& a) {
        FrameDump::DrawInfo::Target t;
        t.index = index;
        t.width = a.tex->LevelWidth(a.view.base_level);
        t.height = a.tex->LevelHeight(a.view.base_level);
        t.format = a.tex->format.info->name;
        t.address = a.tex->Address();
        return t;
    };
    for (u32 i = 0; i < s_.color_count; ++i) {
        if (s_.color[i].tex) {
            d.color.push_back(target(i, s_.color[i]));
            d.render_targets.push_back(s_.color[i].tex);
        }
    }
    if (s_.depth.tex) {
        d.has_depth = true;
        d.depth = target(0, s_.depth);
        d.render_targets.push_back(s_.depth.tex);
    }
    // NVNVK_FRAME_DUMP_SAMPLED=<substring of "WxH_FORMAT">: also dump sampled textures whose name contains it (e.g. 2048x2048_R8)
    static const char* const sampled_filter = ::NvnVk::GetEnv("NVNVK_FRAME_DUMP_SAMPLED");
    for (u32 k = 0; k < Shaders::kGraphicsStageSlotCount; ++k) {
        const auto& b = rp.stages[k];
        if (!b.code || !b.iface) continue;
        for (const auto& t : b.iface->textures) {
            FrameDump::DrawInfo::Tex ti;
            ti.stage = Shaders::StageName(static_cast<StageSlot>(k));
            ti.slot = t.slot;
            ti.handle = Shaders::TextureHandleOf(t, s_.resources[k]);
            ti.sampler = (ti.handle >> kHandleSamplerShift) & 0xFFF;
            if (s_.texture_pool && ti.handle) {
                std::scoped_lock lock{s_.texture_pool->mutex};
                const u32 id = ti.handle & kHandleTextureMask;
                const std::shared_ptr<Texture> pooled = id < s_.texture_pool->entries.size() ? s_.texture_pool->entries[id].texture.lock() : nullptr;
                if (pooled) {
                    const Texture& tx = *pooled;
                    ti.bound = true;
                    ti.width = tx.width;
                    ti.height = tx.height;
                    ti.levels = tx.levels;
                    ti.layers = tx.layers;
                    ti.format = tx.format.info->name;
                    ti.target = std::to_string(tx.params.target);
                    ti.address = tx.Address();
                    if (sampled_filter && *sampled_filter) {
                        const std::string name = std::to_string(tx.width) + "x" + std::to_string(tx.height) + "_" + tx.format.info->name;
                        if (name.find(sampled_filter) != std::string::npos) {
                            d.render_targets.push_back(pooled); // dumped with the targets
                        }
                    }
                }
            }
            d.textures.push_back(std::move(ti));
        }
    }
    const GfxState& s = s_;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "{\"cull\": %u, \"front_ccw\": %u, \"depth_test\": %u, \"depth_write\": %u, \"depth_func\": %u, "
                  "\"stencil\": %u, \"blend_enable_mask\": %u, \"channel_mask\": %u, \"logic_op\": %u, \"samples\": %u, "
                  "\"viewport\": [%g, %g, %g, %g], \"depth_range\": [%g, %g], \"scissor_set\": %u, \"discard\": %u, "
                  "\"depth_clamp\": %u, \"restart\": %u, \"blend0\": [%u, %u, %u, %u, %u, %u], \"cond\": %u}",
                  s.polygon_valid ? static_cast<u32>(s.polygon.cull) : 0u, s.polygon_valid ? static_cast<u32>(s.polygon.front_face) : 1u,
                  static_cast<u32>(s.depth_stencil.depth_test), static_cast<u32>(s.depth_stencil.depth_write),
                  static_cast<u32>(s.depth_stencil.depth_func), static_cast<u32>(s.depth_stencil.stencil_test),
                  static_cast<u32>(s.color_state.blend_enable), s.channel_mask.mask, static_cast<u32>(s.color_state.logic_op),
                  static_cast<u32>(s.color[0].tex ? s.color[0].tex->samples : 1), s.viewports[0][0], s.viewports[0][1],
                  s.viewports[0][2], s.viewports[0][3], s.depth_ranges[0][0], s.depth_ranges[0][1], s.scissor_set ? 1u : 0u,
                  s.rasterizer_discard ? 1u : 0u, s.depth_clamp ? 1u : 0u, s.primitive_restart ? 1u : 0u,
                  static_cast<u32>(s.blend[0].eq_rgb), static_cast<u32>(s.blend[0].src_rgb), static_cast<u32>(s.blend[0].dst_rgb),
                  static_cast<u32>(s.blend[0].eq_alpha), static_cast<u32>(s.blend[0].src_alpha),
                  static_cast<u32>(s.blend[0].dst_alpha), s.conditional ? 1u : 0u);
    d.state = buf;
    d.problems = problems;
    FrameDump::RecordDraw(std::move(d));
}

// =====================================================================================================
// Compute
// =====================================================================================================

void Executor::Do(const CmdDispatch& c) {
    Shaders::ProgramDevice* pdev = dd_->Program();
    if (!pdev || !s_.compute_program) {
        ReportOnce("compute dispatch without a bound compute program");
        return;
    }
    if (s_.render_disabled) {
        return;
    }
    Shaders::SpecInputs spec;
    Shaders::PoolBindings pools{s_.texture_pool.get(), s_.sampler_pool.get(), &dd_->pool_cache};
    Shaders::PoolTextureQuery query{pools, s_.resources};
    spec.textures = &query;
    Shaders::ProgramPipelineState st = Shaders::ResolveProgram(ctx_, *s_.compute_program, spec, Shaders::WaitPolicy::Block);
    {
        const auto& res = s_.resources[static_cast<u32>(StageSlot::Compute)];
        std::string bound;
        for (u32 i = 0; i < Shaders::kNumSsbo; ++i) {
            if (res.storage[i].address) bound += " ssbo" + std::to_string(i) + "=" + std::to_string(res.storage[i].size);
        }
        for (u32 i = 0; i < Shaders::kNumUserUbo; ++i) {
            if (res.uniform[i].address) bound += " ubo" + std::to_string(i) + "=" + std::to_string(res.uniform[i].size);
        }
        const auto data = std::static_pointer_cast<Shaders::ProgramData>(s_.compute_program->backend_data);
        const std::string hash = data && data->stages[5] ? data->stages[5]->blob->hash.Hex() : "?";
        const bool usable = st.status == Shaders::ProgramPipelineState::Status::Ready && st.is_compute;
        Usage::Add("dispatch " + hash + (usable ? "" : " UNUSABLE (skipped)"));
        Usage::Add("dispatch " + hash + " workgroups", u64{c.x} * c.y * c.z);
        Usage::Add("dispatch total");
        std::string idx;
        for (u32 i = 0; i < Shaders::kNumSsbo; ++i) {
            if (res.storage[i].address) idx += " " + std::to_string(i);
        }
        Usage::Add("dispatch " + hash + " bound ssbo slots:" + idx);
        if (::NvnVk::GetEnv("NVNVK_DEBUG_COMPUTE")) {
            NVNVK_LOG_INFO("compute-debug: dispatch %u,%u,%u shader %s status %d bound:%s", c.x, c.y, c.z, hash.c_str(),
                           static_cast<int>(st.status), bound.c_str());
        }
    }
    if (st.status != Shaders::ProgramPipelineState::Status::Ready || !st.is_compute) {
        ReportOnce("compute program unusable: " + st.error);
        return;
    }
    ResolvedProgram rp;
    rp.stages[0] = st.stages[static_cast<u32>(StageSlot::Compute)];
    rp.Keep(st.keep_alive);
    // texture preparation looks at the five graphics slots; compute resources live in slot Compute
    ResolvedProgram view;
    view.stages = {};
    EndRenderingFor(PassBreak::Dispatch); // dispatches are outside render passes
    const auto& b = st.stages[static_cast<u32>(StageSlot::Compute)];
    if (!b.code || !b.iface) {
        return;
    }
    // sampled textures / images of the compute stage
    {
        TextureBacking& backing = *Runtime::Get().texture_backing;
        VkCommandBuffer cmd = session_.Cmd();
        const Shaders::StageResources& res = s_.resources[static_cast<u32>(StageSlot::Compute)];
        auto lookup = [&](u32 handle) -> std::shared_ptr<Texture> {
            if (!handle || !s_.texture_pool) return nullptr;
            std::scoped_lock lock{s_.texture_pool->mutex};
            const u32 id = handle & kHandleTextureMask;
            return id < s_.texture_pool->entries.size() ? s_.texture_pool->entries[id].texture.lock() : nullptr;
        };
        for (const auto& t : b.iface->textures) {
            if (auto tex = lookup(Shaders::TextureHandleOf(t, res))) {
                // a texture instruction on an image handle (imageSize) uses the image in its storage layout (descriptors.cpp)
                const VkImageLayout layout = t.from_image_table ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                backing.EnsureUpToDate(*tex, cmd, session_.Scope(), layout);
                TransitionTexture(cmd, *tex, layout);
                keep_.push_back(tex);
            }
        }
        for (const auto& i : b.iface->images) {
            if (auto tex = lookup(res.image_handle[i.slot])) {
                backing.EnsureUpToDate(*tex, cmd, session_.Scope(), VK_IMAGE_LAYOUT_GENERAL);
                TransitionTexture(cmd, *tex, VK_IMAGE_LAYOUT_GENERAL);
                if (i.is_written) backing.MarkGpuWritten(*tex);
                keep_.push_back(tex);
            }
        }
    }
    VkCommandBuffer cmd = session_.Cmd();
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState();
    }
    ResyncAfterTextureKernels();
    EmittedState& e = *emitted_;
    if (barrier_pending_) {
        EmitPendingFullBarrier(cmd, 3);
    }
    if (!e.descriptor_buffer_bound) {
        Shaders::BindDescriptorBuffer(*pdev, cmd);
        e.descriptor_buffer_bound = true;
    }
    if (!e.compute_bound || e.compute_shader != b.code) {
        if (!Shaders::BindProgramShaders(*pdev, cmd, st)) {
            ReportOnce("compute pipeline creation failed (see the log)");
            return;
        }
        e.compute_bound = true;
        e.compute_shader = b.code;
    }
    const u64 retire = session_.RetireValue();
    Shaders::StageResources& res = s_.resources[static_cast<u32>(StageSlot::Compute)];
    const DrawDevice::Alloc c0 = dd_->AllocateUpload(Shaders::kC0Size, retire);
    if (!c0.cpu) {
        return;
    }
    res.c0_address = c0.address;
    Shaders::FillC0Table(std::span<u8>(c0.cpu, Shaders::kC0Size), StageSlot::Compute, res);
    Shaders::WriteC0ComputeGroupCount(std::span<u8>(c0.cpu, Shaders::kC0Size), c.x, c.y, c.z);
    Shaders::PoolResolver resolver(*pdev, pools);
    const auto r = Shaders::EmitStageDescriptors(*pdev, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, b, res, resolver, retire);
    for (u32 i = 0; i < r.problem_count; ++i) {
        Problems::Item item = r.problem[i];
        item.stage = static_cast<u8>(StageSlot::Compute);
        Problems::Note(b.program_hash, item);
    }
    vkCmdDispatch(cmd, c.x, c.y, c.z);
    MarkHazard(kHazardFull, kWhyDispatch);
    keep_.push_back(st.keep_alive);
}

// =====================================================================================================
// Counters / render enable
// =====================================================================================================

/// NVNVK_INPASS_QUERIES=0 restores the old counter path (every Reset / Report ends the render pass, full barrier, immediate copy).
bool InPassQueriesEnabled() {
    static const bool on = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_INPASS_QUERIES");
        return !(e && e[0] == '0');
    }();
    return on;
}

void Executor::FlushQueries() {
    if (!queries_ || !queries_->active) {
        return;
    }
    if (InPassQueriesEnabled()) {
        return; // segments are begun and ended inside a render pass, and the report copies are emitted when the pass ends
    }
    // the query began outside any render pass: it ends outside one
    EndRenderingFor(PassBreak::Counter);
    vkCmdEndQuery(session_.Cmd(), dd_->occlusion_pool, queries_->active_slot);
    queries_->active = false;
}

void Executor::FlushPendingCounters() {
    if (!queries_ || queries_->pending.empty()) {
        return;
    }
    QueryState& q = *queries_;
    VkCommandBuffer cmd = session_.Cmd();
    const bool precise = PreciseBarriersEnabled();
    // The copies write guest memory that earlier GPU work may still use: earlier copies to the same report (WAW), a conditional draw
    // that read the old value (WAR), anything the pending full hazard stands for. Attachment writes (the pass that just ended) are not
    // among them: query results are made available by WAIT_BIT, so no barrier is needed for those.
    for (const QueryState::Pending& p : q.pending) {
        bool overlap = false;
        const u64 wo = (p.kind == QueryState::Pending::Kind::Timestamp || p.kind == QueryState::Pending::Kind::ConstTimestamp) ? p.offset + 8 : p.offset;
        for (const auto& d : counter_dsts_) {
            if (d.first == p.buffer && ReportRangesOverlap(wo, d.second)) {
                overlap = true;
                break;
            }
        }
        const bool hazard = CounterCopyNeedsBarrier(precise, cond_read_unsynced_, hazard_kinds_, overlap);
        if (hazard) {
            EmitPendingFullBarrier(cmd, 4);
        }
        switch (p.kind) {
        case QueryState::Pending::Kind::Occlusion:
            vkCmdCopyQueryPoolResults(cmd, dd_->occlusion_pool, p.slot, 1, p.buffer, p.offset, 16,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            break;
        case QueryState::Pending::Kind::Zero:
        case QueryState::Pending::Kind::Conservative: {
            // Zero: no draw counted since the reset. Conservative: the counting interval spanned several render passes (a query cannot
            // continue across passes), the exact sum is not available: the object reads as visible.
            const u64 value = p.kind == QueryState::Pending::Kind::Zero ? 0 : 0x7fffffffull;
            vkCmdUpdateBuffer(cmd, p.buffer, p.offset, 8, &value);
            break;
        }
        case QueryState::Pending::Kind::Timestamp:
            // raw timestamp ticks into the second half of the report (nvnDeviceGetTimestampInNanoseconds converts)
            vkCmdCopyQueryPoolResults(cmd, dd_->timestamp_pool, p.slot, 1, p.buffer, p.offset + 8, 16,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            break;
        case QueryState::Pending::Kind::ConstTimestamp: {
            const u64 constant_ticks = 1'000'000'000ull;
            vkCmdUpdateBuffer(cmd, p.buffer, p.offset + 8, 8, &constant_ticks);
            break;
        }
        }
        counter_dsts_.emplace_back(p.buffer, wo);
    }
    q.pending.clear();
    Perf().counter_flushes.fetch_add(1, std::memory_order_relaxed);
    MarkHazard(kHazardCounter);
}

void Executor::Do(const CmdResetCounter& c) {
    if (static_cast<Nvn::CounterType>(c.type) != Nvn::CounterType::SAMPLES_PASSED) {
        // The game resets every counter type each frame (input vertices, shader invocations ...) and never reports them:
        // resetting a counter nothing reads is not observable. Reporting one of these fails loudly (Do(CmdReportCounter)).
        return;
    }
    if (InPassQueriesEnabled()) {
        // no vkCmd at all unless a segment is open: the counting interval restarts, the next draw begins its query inside its pass
        VkCommandBuffer cmd = session_.Cmd();
        if (cmd_generation_ != session_.CmdGeneration()) {
            BeginNewCommandBufferState();
        }
        QueryState& q = *queries_;
        if (q.seg_open) {
            vkCmdEndQuery(cmd, dd_->occlusion_pool, q.seg_slot); // inside the pass that began it; the partial count is discarded
            q.seg_open = false;
        }
        q.active = true;
        q.seg_count = 0;
        return;
    }
    EndRenderingFor(PassBreak::Counter);
    VkCommandBuffer cmd = session_.Cmd();
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState();
    }
    QueryState& q = *queries_;
    if (q.active) {
        vkCmdEndQuery(cmd, dd_->occlusion_pool, q.active_slot);
        q.active = false;
    }
    if (q.next_occ >= DrawDevice::kSlotsPerRegion) {
        ReportOnce("more than 64 occlusion counter resets in one command buffer: counters stop");
        return;
    }
    q.active_slot = q.region * DrawDevice::kSlotsPerRegion + q.next_occ++;
    vkCmdBeginQuery(cmd, dd_->occlusion_pool, q.active_slot, 0);
    q.active = true;
}

void Executor::Do(const CmdReportCounter& c) {
    const auto type = static_cast<Nvn::CounterType>(c.type);
    Usage::Add("report counter type " + std::to_string(c.type));
    const bool emulated = type == Nvn::CounterType::SAMPLES_PASSED || type == Nvn::CounterType::TIMESTAMP ||
                          type == Nvn::CounterType::TIMESTAMP_TOP;
    if (!emulated) {
        ReportNotImplementedFeature("nvnCommandBufferReportCounter",
                                    ("counter type " + std::to_string(c.type) + " (only SAMPLES_PASSED / TIMESTAMP are emulated): reads as 0").c_str());
        PreTransfer();
        const Resolved zr = ResolveBuf(c.dst, false, true, 16);
        if (zr.ok) {
            const u64 zero[2] = {0, 0};
            vkCmdUpdateBuffer(session_.Cmd(), zr.buffer, zr.offset, 16, zero);
            MarkHazard(kHazardFull);
        }
        return;
    }
    // NVNVK_FULL_RESOLUTION=1: every GPU timestamp reads the same value, i.e. the game measures a GPU time of 0. The game's dynamic
    // resolution scaling (it renders into a 1056x592 corner of its 1920x1080 targets when the measured GPU time is over its budget)
    // then always renders at the full 1920x1080, which is what the game does in Eden's own GPU path (see docs/performance.md).
    static const bool zero_timestamps = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_FULL_RESOLUTION");
        return e && e[0] == '1';
    }();
    Perf().counter_reports.fetch_add(type == Nvn::CounterType::SAMPLES_PASSED ? 1 : 0, std::memory_order_relaxed);
    if (InPassQueriesEnabled()) {
        // The query (if any) of this report was begun by a draw of the current pass (or an earlier one): end it here, inside the pass,
        // and defer the vkCmdCopyQueryPoolResults (not allowed inside a render pass) to the end of the pass. NVN's report order is
        // kept: the copies are recorded in report order. GPU consumers of the report (conditional rendering, transfers, compute) are
        // ordered by the hazard bookkeeping; CPU readers by the submission's fence.
        VkCommandBuffer cmd = session_.Cmd();
        if (cmd_generation_ != session_.CmdGeneration()) {
            BeginNewCommandBufferState();
        }
        const Resolved r = ResolveBuf(c.dst, false, true, 16);
        if (!r.ok) return;
        keep_.push_back(c.dst.pool);
        QueryState& q = *queries_;
        const bool in_pass = rendering_;
        if (type == Nvn::CounterType::SAMPLES_PASSED) {
            QueryState::Pending p;
            p.buffer = r.buffer;
            p.offset = r.offset;
            switch (ClassifyCounterReport(q.active, q.seg_count)) {
            case CounterReportKind::Zero: // never reset in this command buffer, or no draw since the reset: reads 0
                p.kind = QueryState::Pending::Kind::Zero;
                break;
            case CounterReportKind::Occlusion:
                p.kind = QueryState::Pending::Kind::Occlusion;
                p.slot = q.seg_first;
                break;
            case CounterReportKind::Conservative:
                p.kind = QueryState::Pending::Kind::Conservative;
                Perf().counter_straddle.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            if (q.seg_open) {
                vkCmdEndQuery(cmd, dd_->occlusion_pool, q.seg_slot);
                q.seg_open = false;
            }
            q.pending.push_back(p);
            q.seg_count = 0; // keep counting (since this report) for a later report without a reset
        }
        if (zero_timestamps && dd_->timestamps_valid) {
            QueryState::Pending p;
            p.kind = QueryState::Pending::Kind::ConstTimestamp;
            p.buffer = r.buffer;
            p.offset = r.offset;
            q.pending.push_back(p);
        } else if (dd_->timestamps_valid && q.next_ts < DrawDevice::kSlotsPerRegion) {
            const u32 ts = q.region * DrawDevice::kSlotsPerRegion + q.next_ts++;
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dd_->timestamp_pool, ts);
            QueryState::Pending p;
            p.kind = QueryState::Pending::Kind::Timestamp;
            p.slot = ts;
            p.buffer = r.buffer;
            p.offset = r.offset;
            q.pending.push_back(p);
        }
        if (in_pass) {
            Perf().counter_inpass.fetch_add(type == Nvn::CounterType::SAMPLES_PASSED ? 1 : 0, std::memory_order_relaxed);
            // a draw of this pass that reads this very report through conditional rendering must see the copy: end the pass here
            if (s_.conditional && s_.cond.counter.pool == c.dst.pool && c.dst.offset < s_.cond.counter.offset + 16 &&
                s_.cond.counter.offset < c.dst.offset + 16) {
                EndRenderingFor(PassBreak::Counter);
                MarkHazard(kHazardFull, kWhyCond);
            }
        } else {
            FlushPendingCounters();
        }
        return;
    }
    EndRenderingFor(PassBreak::Counter);
    VkCommandBuffer cmd = session_.Cmd();
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState();
    }
    const Resolved r = ResolveBuf(c.dst, false, true, 16);
    if (!r.ok) return;
    QueryState& q = *queries_;
    Perf().counter_legacy.fetch_add(type == Nvn::CounterType::SAMPLES_PASSED ? 1 : 0, std::memory_order_relaxed);
    // barrier: earlier draws (that count) must be complete and the destination free
    if (barrier_pending_) {
        EmitPendingFullBarrier(cmd, 5);
    }
    if (type == Nvn::CounterType::SAMPLES_PASSED) {
        u32 slot = ~0u;
        if (q.active) {
            vkCmdEndQuery(cmd, dd_->occlusion_pool, q.active_slot);
            q.active = false;
            slot = q.active_slot;
        }
        if (slot == ~0u) {
            // never reset in this command buffer: the counter reads 0
            const u64 zero[2] = {0, 0};
            vkCmdUpdateBuffer(cmd, r.buffer, r.offset, 8, zero);
        } else {
            vkCmdCopyQueryPoolResults(cmd, dd_->occlusion_pool, slot, 1, r.buffer, r.offset, 16,
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        }
        // keep counting (since this report) for a later report without a reset
        if (q.next_occ < DrawDevice::kSlotsPerRegion && slot != ~0u) {
            q.active_slot = q.region * DrawDevice::kSlotsPerRegion + q.next_occ++;
            vkCmdBeginQuery(cmd, dd_->occlusion_pool, q.active_slot, 0);
            q.active = true;
        }
    }
    if (zero_timestamps && dd_->timestamps_valid) {
        const u64 constant_ticks = 1'000'000'000ull;
        vkCmdUpdateBuffer(cmd, r.buffer, r.offset + 8, 8, &constant_ticks);
    } else if (dd_->timestamps_valid && q.next_ts < DrawDevice::kSlotsPerRegion) {
        const u32 ts = q.region * DrawDevice::kSlotsPerRegion + q.next_ts++;
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dd_->timestamp_pool, ts);
        // raw timestamp ticks into the second half of the report (nvnDeviceGetTimestampInNanoseconds converts)
        vkCmdCopyQueryPoolResults(cmd, dd_->timestamp_pool, ts, 1, r.buffer, r.offset + 8, 16,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    MarkHazard(kHazardFull);
}

void Executor::Do(const CmdRenderEnable& c) {
    switch (c.kind) {
    case CmdRenderEnable::Kind::Enable:
        s_.render_disabled = false;
        s_.conditional = false;
        break;
    case CmdRenderEnable::Kind::Disable:
        s_.render_disabled = true;
        s_.conditional = false;
        break;
    case CmdRenderEnable::Kind::Conditional:
        if (!counter_dsts_.empty() || (queries_ && !queries_->pending.empty())) {
            // the draws that follow read the counter on the GPU (conditional rendering): the report copies of the open pass are emitted
            // at its end and the next pass starts behind a full barrier
            EndRenderingFor(PassBreak::Counter);
            MarkHazard(kHazardFull, kWhyCond);
        }
        s_.render_disabled = false;
        s_.conditional = true;
        s_.cond = c;
        break;
    }
}

} // namespace NvnVk

namespace NvnVk {

// =====================================================================================================
// GPU pass profile
// =====================================================================================================

void Executor::ProfilePassBegin(VkCommandBuffer cmd) {
    if (cmd_generation_ != session_.CmdGeneration()) {
        BeginNewCommandBufferState();
    }
    if (!profile_) {
        profile_ = std::make_unique<ProfileState>();
    }
    QueryState& q = *queries_;
    profile_->open_index = ~0u;
    if (!dd_->timestamps_valid || q.next_ts + 2 > DrawDevice::kSlotsPerRegion) {
        return;
    }
    DrawDevice::PassRec rec;
    rec.region = q.region;
    rec.begin_slot = q.region * DrawDevice::kSlotsPerRegion + q.next_ts++;
    rec.end_slot = q.region * DrawDevice::kSlotsPerRegion + q.next_ts++;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dd_->timestamp_pool, rec.begin_slot);
    profile_->open_index = static_cast<u32>(profile_->recs.size());
    profile_->draws_in_pass = 0;
    profile_->recs.push_back(std::move(rec));
}

void Executor::ProfilePassEnd(VkCommandBuffer cmd) {
    if (!profile_ || profile_->open_index == ~0u) {
        return;
    }
    DrawDevice::PassRec& rec = profile_->recs[profile_->open_index];
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, dd_->timestamp_pool, rec.end_slot);
    rec.draws = profile_->draws_in_pass;
    std::string label;
    for (u32 i = 0; i < s_.color_count; ++i) {
        if (!s_.color[i].tex) continue;
        const Attachment& a = s_.color[i];
        label += (label.empty() ? "" : " + ") + std::to_string(a.tex->LevelWidth(a.view.base_level)) + "x" +
                 std::to_string(a.tex->LevelHeight(a.view.base_level)) + " " + a.tex->format.info->name;
    }
    if (s_.depth.tex) {
        label += std::string(label.empty() ? "" : " + ") + "depth " + std::to_string(s_.depth.tex->width) + "x" +
                 std::to_string(s_.depth.tex->height);
    }
    rec.label = std::move(label);
    profile_->open_index = ~0u;
}

void DrawDevice::ProfileCollect(const std::vector<PassRec>& recs) {
    if (destroyed_ || recs.empty()) {
        return;
    }
    const double period = ctx.caps.timestamp_period_ns;
    u64 prev_end = 0;
    u32 prev_region = ~0u;
    std::scoped_lock lock{prof_mutex_};
    for (const PassRec& r : recs) {
        u64 t[2]{};
        // begin and end slots are consecutive
        if (vkGetQueryPoolResults(ctx.device, timestamp_pool, r.begin_slot, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS ||
            t[1] < t[0]) {
            continue;
        }
        const u64 dur = static_cast<u64>(static_cast<double>(t[1] - t[0]) * period);
        Agg& a = prof_agg_[r.label.empty() ? std::string("(no color/depth)") : r.label];
        ++a.count;
        a.total_ns += dur;
        a.max_ns = std::max(a.max_ns, dur);
        a.draws += r.draws;
        prof_pass_ns_ += dur;
        if (prev_region == r.region && t[0] >= prev_end) {
            prof_gap_ns_ += static_cast<u64>(static_cast<double>(t[0] - prev_end) * period);
            ++prof_gaps_;
        }
        prev_end = t[1];
        prev_region = r.region;
    }
}

std::string DrawDevice::ProfileReport(u64 frames) {
    std::scoped_lock lock{prof_mutex_};
    if (prof_agg_.empty()) {
        return {};
    }
    std::vector<std::pair<std::string, Agg>> v(prof_agg_.begin(), prof_agg_.end());
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.total_ns > b.second.total_ns; });
    char buf[512];
    std::string out;
    const double f = static_cast<double>(std::max<u64>(frames, 1));
    std::snprintf(buf, sizeof(buf), "GPU profile (per frame over %llu presents): inside passes %.3f ms, between passes (barriers, layout changes, copies) %.3f ms in %.1f gaps\n",
                  static_cast<unsigned long long>(frames), static_cast<double>(prof_pass_ns_) / 1e6 / f,
                  static_cast<double>(prof_gap_ns_) / 1e6 / f, static_cast<double>(prof_gaps_) / f);
    out += buf;
    for (std::size_t i = 0; i < v.size() && i < 14; ++i) {
        const Agg& a = v[i].second;
        std::snprintf(buf, sizeof(buf), "  %.3f ms/frame  %5.1f passes %6.1f draws  max %.3f ms  %s\n",
                      static_cast<double>(a.total_ns) / 1e6 / f, static_cast<double>(a.count) / f,
                      static_cast<double>(a.draws) / f, static_cast<double>(a.max_ns) / 1e6, v[i].first.c_str());
        out += buf;
    }
    return out;
}

} // namespace NvnVk

// =====================================================================================================
// Statistics
// =====================================================================================================

namespace NvnVk {


namespace {
std::string TrackerLine(u64 pools_hashed) {
    char buf[1024];
    const Tex::WriteTrackerStats wt = Tex::WriteTracker::Instance().GetStats();
    std::snprintf(buf, sizeof(buf),
                  "write tracker: %llu ranges now (peak %llu, %llu pages), %llu Register calls (%.3f ms each), %llu REFUSED; "
                  "%llu pools validated by content hashing instead; %llu faults, %llu degraded ranges%s\n",
                  static_cast<unsigned long long>(wt.registered_ranges), static_cast<unsigned long long>(wt.peak_ranges),
                  static_cast<unsigned long long>(wt.registered_pages), static_cast<unsigned long long>(wt.register_calls),
                  wt.register_calls ? static_cast<double>(wt.register_ns) / 1e6 / static_cast<double>(wt.register_calls) : 0.0,
                  static_cast<unsigned long long>(wt.register_refused), static_cast<unsigned long long>(pools_hashed),
                  static_cast<unsigned long long>(wt.faults), static_cast<unsigned long long>(wt.degraded_ranges),
                  wt.register_refused || pools_hashed || wt.degraded_ranges ? "  <== TRACKING WAS REFUSED/DEGRADED FOR SOME POOLS" : "");
    return buf;
}
} // namespace
std::string StatsReport() {
    Context* ctx = GetContext();
    if (!ctx) {
        return {};
    }
    char buf[2048];
    const PerfStats& p = Perf();
    const u64 presents = std::max<u64>(TotalPresentCount(), 1);
    const double submits = static_cast<double>(std::max<u64>(p.submits.load(), 1));
    std::snprintf(buf, sizeof(buf),
                  "draw path: %llu draws (%llu skipped), %llu render passes, %llu command buffers, %llu pipeline barriers, "
                  "%llu draws with descriptor problems\n"
                  "per frame (%llu presents): draws %.1f, passes %.1f, CPU replay %.3f ms, CPU vkEnd+vkQueueSubmit2 %.3f ms, "
                  "GPU %.3f ms (%llu timed submissions)\n",
                  static_cast<unsigned long long>(p.draws.load()), static_cast<unsigned long long>(p.draws_skipped.load()),
                  static_cast<unsigned long long>(p.passes.load()), static_cast<unsigned long long>(p.cmd_buffers.load()),
                  static_cast<unsigned long long>(p.pipeline_barriers.load()),
                  static_cast<unsigned long long>(p.descriptor_problems.load()), static_cast<unsigned long long>(presents),
                  static_cast<double>(p.draws.load()) / static_cast<double>(presents),
                  static_cast<double>(p.passes.load()) / static_cast<double>(presents),
                  static_cast<double>(p.record_ns.load()) / 1e6 / static_cast<double>(presents),
                  static_cast<double>(p.submit_ns.load()) / 1e6 / static_cast<double>(presents),
                  static_cast<double>(p.gpu_ns.load()) / 1e6 / static_cast<double>(presents),
                  static_cast<unsigned long long>(p.gpu_samples.load()));
    (void)submits;
    std::string out = buf;
    {
        static const char* kNames[] = {"setRenderTargets", "transfer", "barrier", "wait", "texture layout", "texture update",
                                       "counter", "dispatch", "submit end", "other"};
        out += "render pass ends: ";
        for (std::size_t i = 0; i < p.breaks.size(); ++i) {
            out += std::string(kNames[i]) + " " + std::to_string(p.breaks[i].load()) + (i + 1 < p.breaks.size() ? ", " : "\n");
        }
    }
    std::snprintf(buf, sizeof(buf), "draw cache (NVNVK_DRAW_CACHE=%s): %llu draws reused programs/textures, %llu stage descriptor sets reused, %llu vertex inputs reused; verify: %llu checks, %llu MISMATCHES\n",
                  DrawCacheMode() == 2 ? "verify" : DrawCacheMode() == 1 ? "on" : "0", static_cast<unsigned long long>(p.cache_draw_hits.load()),
                  static_cast<unsigned long long>(p.cache_stage_hits.load()), static_cast<unsigned long long>(p.cache_vi_hits.load()),
                  static_cast<unsigned long long>(p.cache_verify_checks.load()), static_cast<unsigned long long>(p.cache_verify_mismatch.load()));
    out += buf;
    std::snprintf(buf, sizeof(buf), "replay opt (NVNVK_REPLAY_OPT=%x): stage descriptor set memo %llu hits / %llu built; verify (NVNVK_DESC_VERIFY): %llu checks, %llu MISMATCHES\n",
                  ReplayOptMask(), static_cast<unsigned long long>(p.memo_hits.load()), static_cast<unsigned long long>(p.memo_misses.load()),
                  static_cast<unsigned long long>(p.memo_checks.load()), static_cast<unsigned long long>(p.memo_mismatch.load()));
    out += buf;
    std::snprintf(buf, sizeof(buf), "transform feedback: %llu NVN begins, %llu Vulkan captures, %llu captured draws, %llu pass breaks on capture->read hazards\n",
                  static_cast<unsigned long long>(p.xfb_begins.load()), static_cast<unsigned long long>(p.xfb_captures.load()),
                  static_cast<unsigned long long>(p.xfb_draws.load()),
                  static_cast<unsigned long long>(p.xfb_hazard_breaks.load()));
    out += buf;
    if (ctx->ValidationActive()) {
        std::snprintf(buf, sizeof(buf), "validation: %llu errors, %llu warnings\n",
                      static_cast<unsigned long long>(ctx->ValidationErrorCount()),
                      static_cast<unsigned long long>(ctx->ValidationWarningCount()));
        out += buf;
    }
    out += GetDrawDevice(*ctx).ProfileReport(TotalPresentCount());
    out += ReplayProfileReport(TotalPresentCount());
    SampleProf::Dump();
    out += Shaders::ProgramBackendReport(*ctx) + "\n";
    out += "-- feature usage (draw/compute counters, see docs/shader-translation.md) --\n" + Usage::Report();
    out += Problems::Report();
    if (Runtime::Get().owned_texture_backing) {
        const auto s = static_cast<Tex::NvnTextureBacking*>(Runtime::Get().owned_texture_backing.get())->GetStats();
        std::snprintf(buf, sizeof(buf),
                      "texture backing: %llu textures tracked, %llu unsupported, %llu pools tracked; ensure calls %llu, uploads %llu, "
                      "surfaces %llu (full %llu, partial %llu), GPU-authoritative skips %llu, %.1f MiB converted\n",
                      static_cast<unsigned long long>(s.textures_tracked), static_cast<unsigned long long>(s.unsupported_textures),
                      static_cast<unsigned long long>(s.pools_tracked), static_cast<unsigned long long>(s.content.ensure_calls),
                      static_cast<unsigned long long>(s.content.uploads), static_cast<unsigned long long>(s.content.surfaces_uploaded),
                      static_cast<unsigned long long>(s.content.full_surface_uploads),
                      static_cast<unsigned long long>(s.content.partial_surface_uploads),
                      static_cast<unsigned long long>(s.content.skipped_gpu_authoritative),
                      static_cast<double>(s.content.bytes_converted) / (1024.0 * 1024.0));
        out += buf;
        out += TrackerLine(s.pools_hashed);
    }
    return out;
}

std::string SummaryReport() {
    std::string out;
    char buf[1024];
    Context* ctx = GetContext();
    if (ctx) {
        const auto& pr = ctx->properties;
        std::snprintf(buf, sizeof(buf), "GPU: %s (vendor %04x, Vulkan %u.%u.%u, driver %08x)\n", pr.deviceName, pr.vendorID,
                      VK_VERSION_MAJOR(pr.apiVersion), VK_VERSION_MINOR(pr.apiVersion), VK_VERSION_PATCH(pr.apiVersion),
                      pr.driverVersion);
        out += buf;
        const PerfStats& p = Perf();
        const u64 presents = std::max<u64>(TotalPresentCount(), 1);
        std::snprintf(buf, sizeof(buf),
                      "draws %llu (%llu skipped), %llu draws with a resource note (%llu with a missing resource / dummy bound), %.1f "
                      "draws and %.1f passes per frame, CPU replay %.2f ms/frame, GPU %.2f ms/frame\n",
                      static_cast<unsigned long long>(p.draws.load()), static_cast<unsigned long long>(p.draws_skipped.load()),
                      static_cast<unsigned long long>(p.problem_draws.load()),
                      static_cast<unsigned long long>(p.descriptor_problems.load()),
                      static_cast<double>(p.draws.load()) / static_cast<double>(presents),
                      static_cast<double>(p.passes.load()) / static_cast<double>(presents),
                      static_cast<double>(p.record_ns.load()) / 1e6 / static_cast<double>(presents),
                      static_cast<double>(p.gpu_ns.load()) / 1e6 / static_cast<double>(presents));
        out += buf;
        if (ctx->ValidationActive()) {
            std::snprintf(buf, sizeof(buf), "validation: %llu errors, %llu warnings\n",
                          static_cast<unsigned long long>(ctx->ValidationErrorCount()),
                          static_cast<unsigned long long>(ctx->ValidationWarningCount()));
            out += buf;
        }
        out += Shaders::ProgramBackendReport(*ctx) + "\n";
        u64 hashed = 0;
        if (Runtime::Get().owned_texture_backing) {
            const auto s = static_cast<Tex::NvnTextureBacking*>(Runtime::Get().owned_texture_backing.get())->GetStats();
            hashed = s.pools_hashed;
            std::snprintf(buf, sizeof(buf), "texture backing: %llu textures (%llu UNSUPPORTED = content not maintained), %llu pools\n",
                          static_cast<unsigned long long>(s.textures_tracked), static_cast<unsigned long long>(s.unsupported_textures),
                          static_cast<unsigned long long>(s.pools_tracked));
            out += buf;
        }
        out += TrackerLine(hashed);
    }
    out += Problems::Report(10);
    return out;
}

} // namespace NvnVk
