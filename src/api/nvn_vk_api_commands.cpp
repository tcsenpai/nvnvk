// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// nvnCommandBuffer* entry points: commands are recorded into the command buffer's host vector at call time
// (thread-safe per command buffer) and replayed by the Executor when the list is submitted.

#include "api/nvn_vk_api_common.h"
#include "program/program_interface.h"

namespace NvnVk::Api {

namespace {

/// Command buffer of a guest address (nullptr + Error when none). The recording thread of a command buffer calls this for every
/// nvnCommandBuffer* function: a per-thread cache (keyed by guest address, validated by the table's generation counter, which every
/// Insert / Erase bumps) replaces the shared lock + hash lookup + shared_ptr copy of the table. The cache owns a reference, so the
/// returned pointer stays valid for the rest of the call; entries are never destroyed with their thread (a leaked 8-entry array).
CommandBuffer* CbLookup(std::uint64_t addr, const char* fn) {
    if (!RecFastPath() || Canary::Enabled()) {
        static thread_local std::shared_ptr<CommandBuffer> keep; // old path: one lookup per call, the reference lives to the next call
        keep = Need(RT().cmdbufs, addr, fn, "command buffer");
        return keep.get();
    }
    struct Entry {
        u64 addr{0};
        u64 generation{0};
        std::shared_ptr<CommandBuffer> cb;
    };
    static thread_local Entry* const cache = new Entry[8];
    Entry& e = cache[(addr >> 3 ^ addr >> 8) & 7];
    const u64 generation = RT().cmdbufs.Generation();
    if (e.cb && e.addr == addr && e.generation == generation) {
        return e.cb.get();
    }
    auto cb = Need(RT().cmdbufs, addr, fn, "command buffer");
    if (!cb) {
        e.cb.reset();
        return nullptr;
    }
    e.addr = addr;
    e.generation = generation; // read before the lookup: a concurrent Insert / Erase makes the entry stale, never wrong
    e.cb = std::move(cb);
    return e.cb.get();
}

CommandBuffer* Cb(std::uint64_t addr, const char* fn) {
    CommandBuffer* cb = CbLookup(addr, fn);
    if (cb && !cb->recording) {
        NVNVK_LOG_ERROR("%s: command buffer 0x%llx is not recording", fn, static_cast<unsigned long long>(addr));
        return nullptr;
    }
    return cb;
}

/// Resolve an NVNbufferAddress range into a BufRef (pool + offset); empty BufRef (and an Error) on failure.
BufRef Buf(u64 address, u64 size, const char* fn) {
    BufRef ref;
    const auto hit = RT().addresses.Resolve(address, size ? size : 1);
    if (!hit) {
        NVNVK_LOG_ERROR("%s: GPU address 0x%llx (+0x%llx) does not belong to any memory pool", fn,
                        static_cast<unsigned long long>(address), static_cast<unsigned long long>(size));
        return ref;
    }
    ref.pool = hit->pool;
    ref.offset = hit->offset;
    ref.size = size;
    if (!ref.pool->HasBuffer()) {
        NVNVK_LOG_ERROR("%s: memory pool 0x%llx has no GPU mapping (GPU_NO_ACCESS / shader code pool)", fn,
                        static_cast<unsigned long long>(ref.pool->object_addr));
        ref.pool.reset();
    }
    return ref;
}

bool TexRefOf(u64 texture, u64 view, TexRef& out, const char* fn) {
    out.tex = Need(RT().textures, texture, fn, "texture");
    if (!out.tex) return false;
    if (view) {
        if (const auto* v = S<Guest::TextureViewData>(view, fn)) {
            out.view = *v;
        } else {
            return false;
        }
    }
    return true;
}

bool RegionOf(u64 region, RegionRef& out, const char* fn) {
    if (!region) {
        out.whole = true;
        return true;
    }
    const auto* r = G<Nvn::CopyRegion>(region, fn);
    if (!r) return false;
    out.whole = false;
    out.region = *r;
    return true;
}

bool ReadColor(u64 color, ClearValue::Kind kind, ClearValue& out, const char* fn) {
    const auto* c = G<u32[4]>(color, fn);
    if (!c) return false;
    out.kind = kind;
    std::memcpy(&out.value, *c, sizeof(u32) * 4);
    return true;
}

} // namespace

// ---- lifecycle -------------------------------------------------------------------------------------

bool nvnCommandBufferInitialize(std::uint64_t cmd, std::uint64_t) {
    Context* ctx = Ctx(__func__);
    if (!ctx) return false;
    RT().cmdbufs.Insert(cmd, std::make_shared<CommandBuffer>(*ctx));
    return true;
}

void nvnCommandBufferFinalize(std::uint64_t cmd) {
    RT().cmdbufs.Erase(cmd);
    RT().ReleaseCommandHandlesOf(cmd);
}

void nvnCommandBufferBeginRecording(std::uint64_t cmd) {
    CommandBuffer* cb = CbLookup(cmd, __func__);
    if (!cb) return;
    RT().ReleaseCommandHandlesOf(cmd, /*keep_owner=*/true);
    cb->Begin();
}

std::uint64_t nvnCommandBufferEndRecording(std::uint64_t cmd) {
    CommandBuffer* cb = CbLookup(cmd, __func__);
    if (!cb) return 0;
    if (!cb->recording) {
        NVNVK_LOG_ERROR("nvnCommandBufferEndRecording: command buffer 0x%llx is not recording", static_cast<unsigned long long>(cmd));
        return 0;
    }
    return RT().RegisterCommandList(cb->End(), cmd);
}

bool nvnCommandBufferIsRecording(std::uint64_t cmd) {
    auto cb = Need(RT().cmdbufs, cmd, __func__, "command buffer");
    return cb && cb->recording;
}

void nvnCommandBufferCallCommands(std::uint64_t cmd, std::int32_t count, std::uint64_t handles) {
    auto cb = Cb(cmd, __func__);
    if (!cb || count <= 0) return;
    u64 small[32];
    std::vector<u64> big;
    u64* hv = small;
    const std::size_t n = static_cast<std::size_t>(count);
    if (!RecFastPath() || n > 32) {
        big.resize(n);
        hv = big.data();
    }
    if (!Mem().ReadBlock(handles, hv, n * sizeof(u64))) {
        NVNVK_LOG_ERROR("nvnCommandBufferCallCommands: handle array not mapped");
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const u64 h = hv[i];
        auto list = RT().FindCommandList(h);
        if (!list) {
            NVNVK_LOG_ERROR("nvnCommandBufferCallCommands: unknown command handle 0x%llx", static_cast<unsigned long long>(h));
            continue;
        }
        cb->Add(CmdCallCommands{std::move(list)});
    }
}

void nvnCommandBufferCopyCommands(std::uint64_t cmd, std::int32_t count, std::uint64_t handles) {
    nvnCommandBufferCallCommands(cmd, count, handles);
}

void nvnCommandBufferSetCopyRowStride(std::uint64_t cmd, std::int64_t stride) {
    if (auto cb = Cb(cmd, __func__)) cb->copy_row_stride = stride;
}

void nvnCommandBufferSetCopyImageStride(std::uint64_t cmd, std::int64_t stride) {
    if (auto cb = Cb(cmd, __func__)) cb->copy_image_stride = stride;
}

std::int64_t nvnCommandBufferGetCopyRowStride(std::uint64_t cmd) {
    auto cb = Need(RT().cmdbufs, cmd, __func__, "command buffer");
    return cb ? cb->copy_row_stride : 0;
}

std::int64_t nvnCommandBufferGetCopyImageStride(std::uint64_t cmd) {
    auto cb = Need(RT().cmdbufs, cmd, __func__, "command buffer");
    return cb ? cb->copy_image_stride : 0;
}

// ---- render targets, viewport, scissor ------------------------------------------------------------

void nvnCommandBufferSetRenderTargets(std::uint64_t cmd, std::int32_t count, std::uint64_t colors, std::uint64_t color_views,
                                      std::uint64_t depth, std::uint64_t depth_view) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    if (count < 0 || count > 8) {
        NVNVK_LOG_ERROR("nvnCommandBufferSetRenderTargets: %d color targets (max 8)", count);
        return;
    }
    CmdSetRenderTargets c;
    c.count = static_cast<u32>(count);
    auto refs = std::make_shared<RenderTargetRefs>();
    for (s32 i = 0; i < count; ++i) {
        u64 t = 0, v = 0;
        if (!Mem().Read(colors + 8ull * i, t)) {
            NVNVK_LOG_ERROR("nvnCommandBufferSetRenderTargets: color array not mapped");
            return;
        }
        if (color_views && !Mem().Read(color_views + 8ull * i, v)) {
            NVNVK_LOG_ERROR("nvnCommandBufferSetRenderTargets: view array not mapped");
            return;
        }
        if (t && !TexRefOf(t, v, refs->color[static_cast<std::size_t>(i)], __func__)) return;
    }
    if (depth && !TexRefOf(depth, depth_view, refs->depth_stencil, __func__)) return;
    c.targets = std::move(refs);
    cb->Add(std::move(c));
}

void nvnCommandBufferSetViewport(std::uint64_t cmd, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) {
    if (auto cb = Cb(cmd, __func__)) {
        cb->Add(CmdSetViewports{0, {{static_cast<float>(x), static_cast<float>(y), static_cast<float>(w), static_cast<float>(h)}}});
    }
}

void nvnCommandBufferSetViewports(std::uint64_t cmd, std::int32_t first, std::int32_t count, std::uint64_t rects) {
    auto cb = Cb(cmd, __func__);
    if (!cb || count <= 0 || first < 0) return;
    CmdSetViewports c;
    c.first = static_cast<u32>(first);
    c.rects.resize(static_cast<std::size_t>(count));
    if (!Mem().ReadBlock(rects, c.rects.data(), c.rects.size() * 16)) {
        NVNVK_LOG_ERROR("nvnCommandBufferSetViewports: array not mapped");
        return;
    }
    cb->Add(std::move(c));
}

void nvnCommandBufferSetScissor(std::uint64_t cmd, std::int32_t x, std::int32_t y, std::int32_t w, std::int32_t h) {
    if (auto cb = Cb(cmd, __func__)) cb->Add(CmdSetScissors{0, {{x, y, w, h}}});
}

void nvnCommandBufferSetScissors(std::uint64_t cmd, std::int32_t first, std::int32_t count, std::uint64_t rects) {
    auto cb = Cb(cmd, __func__);
    if (!cb || count <= 0 || first < 0) return;
    CmdSetScissors c;
    c.first = static_cast<u32>(first);
    c.rects.resize(static_cast<std::size_t>(count));
    if (!Mem().ReadBlock(rects, c.rects.data(), c.rects.size() * 16)) {
        NVNVK_LOG_ERROR("nvnCommandBufferSetScissors: array not mapped");
        return;
    }
    cb->Add(std::move(c));
}

void nvnCommandBufferSetDepthRange(std::uint64_t cmd, float n, float f) {
    if (auto cb = Cb(cmd, __func__)) cb->Add(CmdSetDepthRanges{0, {{n, f}}});
}

void nvnCommandBufferSetDepthRanges(std::uint64_t cmd, std::int32_t first, std::int32_t count, std::uint64_t ranges) {
    auto cb = Cb(cmd, __func__);
    if (!cb || count <= 0 || first < 0) return;
    CmdSetDepthRanges c;
    c.first = static_cast<u32>(first);
    c.ranges.resize(static_cast<std::size_t>(count));
    if (!Mem().ReadBlock(ranges, c.ranges.data(), c.ranges.size() * 8)) {
        NVNVK_LOG_ERROR("nvnCommandBufferSetDepthRanges: array not mapped");
        return;
    }
    cb->Add(std::move(c));
}

// ---- clears ----------------------------------------------------------------------------------------

namespace {
void ClearColorImpl(const char* fn, std::uint64_t cmd, std::int32_t index, std::uint64_t color, std::int32_t mask,
                    ClearValue::Kind kind) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    CmdClearColor c;
    c.index = static_cast<u32>(index);
    c.mask = static_cast<u32>(mask);
    if (!ReadColor(color, kind, c.value, fn)) return;
    cb->Add(std::move(c));
}

void ClearTextureImpl(const char* fn, std::uint64_t cmd, std::uint64_t texture, std::uint64_t view, std::uint64_t region,
                      std::uint64_t color, std::int32_t mask, ClearValue::Kind kind) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    CmdClearTexture c;
    c.mask = static_cast<u32>(mask);
    if (!TexRefOf(texture, view, c.dst, fn) || !RegionOf(region, c.region, fn) || !ReadColor(color, kind, c.value, fn)) return;
    cb->Add(std::move(c));
}
} // namespace

void nvnCommandBufferClearColor(std::uint64_t cmd, std::int32_t index, std::uint64_t color, std::int32_t mask) {
    ClearColorImpl(__func__, cmd, index, color, mask, ClearValue::Kind::Float);
}

void nvnCommandBufferClearColori(std::uint64_t cmd, std::int32_t index, std::uint64_t color, std::int32_t mask) {
    ClearColorImpl(__func__, cmd, index, color, mask, ClearValue::Kind::Int);
}

void nvnCommandBufferClearColorui(std::uint64_t cmd, std::int32_t index, std::uint64_t color, std::int32_t mask) {
    ClearColorImpl(__func__, cmd, index, color, mask, ClearValue::Kind::Uint);
}

void nvnCommandBufferClearDepthStencil(std::uint64_t cmd, float depth, bool depth_mask, std::int32_t stencil,
                                       std::int32_t stencil_mask) {
    if (auto cb = Cb(cmd, __func__)) {
        cb->Add(CmdClearDepthStencil{depth, depth_mask, static_cast<u32>(stencil), static_cast<u32>(stencil_mask)});
    }
}

void nvnCommandBufferClearTexture(std::uint64_t cmd, std::uint64_t texture, std::uint64_t view, std::uint64_t region,
                                  std::uint64_t color, std::int32_t mask) {
    ClearTextureImpl(__func__, cmd, texture, view, region, color, mask, ClearValue::Kind::Float);
}

void nvnCommandBufferClearTexturei(std::uint64_t cmd, std::uint64_t texture, std::uint64_t view, std::uint64_t region,
                                   std::uint64_t color, std::int32_t mask) {
    ClearTextureImpl(__func__, cmd, texture, view, region, color, mask, ClearValue::Kind::Int);
}

void nvnCommandBufferClearTextureui(std::uint64_t cmd, std::uint64_t texture, std::uint64_t view, std::uint64_t region,
                                    std::uint64_t color, std::int32_t mask) {
    ClearTextureImpl(__func__, cmd, texture, view, region, color, mask, ClearValue::Kind::Uint);
}

void nvnCommandBufferClearBuffer(std::uint64_t cmd, std::uint64_t address, std::uint64_t size, std::uint32_t value) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    BufRef dst = Buf(address, size, __func__);
    if (!dst.pool) return;
    cb->Add(CmdClearBuffer{std::move(dst), value});
}

// ---- copies ----------------------------------------------------------------------------------------

void nvnCommandBufferCopyBufferToBuffer(std::uint64_t cmd, std::uint64_t src, std::uint64_t dst, std::uint64_t size,
                                        std::int32_t) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdCopyBufferToBuffer c;
    c.src = Buf(src, size, __func__);
    c.dst = Buf(dst, size, __func__);
    c.size = size;
    if (!c.src.pool || !c.dst.pool) return;
    cb->Add(std::move(c));
}

void nvnCommandBufferCopyBufferToTexture(std::uint64_t cmd, std::uint64_t buffer, std::uint64_t texture, std::uint64_t view,
                                         std::uint64_t region, std::int32_t flags) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdCopyBufferToTexture c;
    c.src = Buf(buffer, 0, __func__);
    c.row_stride = cb->copy_row_stride;
    c.image_stride = cb->copy_image_stride;
    c.flags = static_cast<u32>(flags);
    if (!c.src.pool || !TexRefOf(texture, view, c.dst, __func__) || !RegionOf(region, c.region, __func__)) return;
    cb->Add(std::move(c));
}

void nvnCommandBufferCopyTextureToBuffer(std::uint64_t cmd, std::uint64_t texture, std::uint64_t view, std::uint64_t region,
                                         std::uint64_t buffer, std::int32_t flags) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdCopyTextureToBuffer c;
    c.dst = Buf(buffer, 0, __func__);
    c.row_stride = cb->copy_row_stride;
    c.image_stride = cb->copy_image_stride;
    c.flags = static_cast<u32>(flags);
    if (!c.dst.pool || !TexRefOf(texture, view, c.src, __func__) || !RegionOf(region, c.region, __func__)) return;
    cb->Add(std::move(c));
}

void nvnCommandBufferCopyTextureToTexture(std::uint64_t cmd, std::uint64_t src, std::uint64_t src_view,
                                          std::uint64_t src_region, std::uint64_t dst, std::uint64_t dst_view,
                                          std::uint64_t dst_region, std::int32_t flags) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdCopyTextureToTexture c;
    c.flags = static_cast<u32>(flags);
    if (!TexRefOf(src, src_view, c.src, __func__) || !TexRefOf(dst, dst_view, c.dst, __func__) ||
        !RegionOf(src_region, c.src_region, __func__) || !RegionOf(dst_region, c.dst_region, __func__)) {
        return;
    }
    cb->Add(std::move(c));
}

namespace {
void DownsampleImpl(const char* fn, std::uint64_t cmd, std::uint64_t src, std::uint64_t src_view, std::uint64_t dst,
                    std::uint64_t dst_view) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    CmdDownsample c;
    if (!TexRefOf(src, src_view, c.src, fn) || !TexRefOf(dst, dst_view, c.dst, fn)) return;
    cb->Add(std::move(c));
}
} // namespace

void nvnCommandBufferDownsample(std::uint64_t cmd, std::uint64_t src, std::uint64_t dst) {
    DownsampleImpl(__func__, cmd, src, 0, dst, 0);
}

void nvnCommandBufferTiledDownsample(std::uint64_t cmd, std::uint64_t src, std::uint64_t dst) {
    DownsampleImpl(__func__, cmd, src, 0, dst, 0);
}

void nvnCommandBufferDownsampleTextureView(std::uint64_t cmd, std::uint64_t src, std::uint64_t src_view, std::uint64_t dst,
                                           std::uint64_t dst_view) {
    DownsampleImpl(__func__, cmd, src, src_view, dst, dst_view);
}

void nvnCommandBufferTiledDownsampleTextureView(std::uint64_t cmd, std::uint64_t src, std::uint64_t src_view,
                                                std::uint64_t dst, std::uint64_t dst_view) {
    DownsampleImpl(__func__, cmd, src, src_view, dst, dst_view);
}

void nvnCommandBufferUpdateUniformBuffer(std::uint64_t cmd, std::uint64_t buffer, std::uint64_t buffer_size,
                                         std::int64_t offset, std::uint64_t size, std::uint64_t data) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    if (offset < 0 || static_cast<u64>(offset) + size > buffer_size) {
        NVNVK_LOG_ERROR("nvnCommandBufferUpdateUniformBuffer: [%lld, +%llu) exceeds the buffer (%llu)",
                        static_cast<long long>(offset), static_cast<unsigned long long>(size),
                        static_cast<unsigned long long>(buffer_size));
        return;
    }
    CmdUpdateBuffer c;
    c.dst = Buf(buffer + static_cast<u64>(offset), size, __func__);
    if (!c.dst.pool) return;
    c.data.resize(size);
    if (!Mem().ReadBlock(data, c.data.data(), size)) {
        NVNVK_LOG_ERROR("nvnCommandBufferUpdateUniformBuffer: source data not mapped");
        return;
    }
    cb->Add(std::move(c));
}

void nvnCommandBufferReportValue(std::uint64_t cmd, std::uint32_t value, std::uint64_t address) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    BufRef dst = Buf(address, 4, __func__);
    if (!dst.pool) return;
    cb->Add(CmdReportValue{std::move(dst), value});
}

// ---- barriers, fences, events ---------------------------------------------------------------------

void nvnCommandBufferBarrier(std::uint64_t cmd, std::int32_t bits) {
    if (auto cb = Cb(cmd, __func__)) cb->Add(CmdBarrier{static_cast<u32>(bits)});
}

void nvnCommandBufferFenceSync(std::uint64_t cmd, std::uint64_t sync, std::uint32_t condition, std::int32_t flags) {
    auto cb = Cb(cmd, __func__);
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (cb && s) cb->Add(CmdFenceSync{std::move(s), condition, static_cast<u32>(flags)});
}

void nvnCommandBufferWaitSync(std::uint64_t cmd, std::uint64_t sync) {
    auto cb = Cb(cmd, __func__);
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (cb && s) cb->Add(CmdWaitSync{std::move(s)});
}

void nvnCommandBufferSignalEvent(std::uint64_t cmd, std::uint64_t event, std::uint32_t mode, std::uint32_t, std::int32_t,
                                 std::uint32_t value) {
    auto cb = Cb(cmd, __func__);
    auto e = Need(RT().events, event, __func__, "event");
    if (cb && e) cb->Add(CmdSignalEvent{std::move(e), static_cast<Nvn::EventSignalMode>(mode), value});
}

void nvnCommandBufferWaitEvent(std::uint64_t cmd, std::uint64_t event, std::uint32_t mode, std::uint32_t value) {
    auto cb = Cb(cmd, __func__);
    auto e = Need(RT().events, event, __func__, "event");
    if (cb && e) cb->Add(CmdWaitEvent{std::move(e), static_cast<Nvn::EventWaitMode>(mode), value});
}

// ---- draw-time state and bindings ------------------------------------------------------------------
// Recorded as CmdState and applied to the executor's persistent graphics state at replay (Executor::Do(CmdState)).
// State objects (blend, color, ...) are NOT read from guest memory (the backend never touches NVN struct bodies):
// the host copy in the side table is snapshotted into the command at record time.

namespace {

void AddState(const char* fn, std::uint64_t cmd, StateId id, u32 a = 0, u32 b = 0, u32 c = 0, u32 d = 0, u64 p = 0,
              std::array<float, 4> f = {}, SmallBlob blob = {}, std::shared_ptr<void> object = {}) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    CmdState s;
    s.id = id;
    s.a = a;
    s.b = b;
    s.c = c;
    s.d = d;
    s.p = p;
    s.f = f;
    s.blob = std::move(blob);
    s.object = std::move(object);
    cb->Add(std::move(s));
}

SmallBlob ReadBlob(u64 addr, std::size_t size, const char* fn) {
    SmallBlob v(size);
    if (size && !Mem().ReadBlock(addr, v.data(), size)) {
        NVNVK_LOG_ERROR("%s: array 0x%llx (+%zu) is not mapped", fn, static_cast<unsigned long long>(addr), size);
        return {};
    }
    return v;
}

template <typename T>
SmallBlob Snapshot(const T& value) {
    SmallBlob v(sizeof(T));
    std::memcpy(v.data(), &value, sizeof(T));
    return v;
}

template <typename T>
void BindStateObject(const char* fn, std::uint64_t cmd, StateId id, std::uint64_t ptr) {
    if (const T* s = S<T>(ptr, fn)) {
        AddState(fn, cmd, id, 0, 0, 0, 0, 0, {}, Snapshot(*s));
    }
}

/// Buffer binding: the pool is resolved now (so a later finalize cannot dangle); address 0 / size 0 = unbind.
void AddBufferBinding(const char* fn, std::uint64_t cmd, StateId id, u32 stage, s32 index, u64 address, u64 size) {
    std::shared_ptr<void> pool;
    if (address != 0 && size != 0) {
        BufRef ref = Buf(address, size, fn);
        if (!ref.pool) return;
        pool = std::move(ref.pool);
    } else {
        address = 0;
        size = 0;
    }
    AddState(fn, cmd, id, stage, static_cast<u32>(index), 1, static_cast<u32>(std::min<u64>(size, 0xFFFFFFFFull)), address,
             {}, {}, std::move(pool));
}

void AddBufferBindings(const char* fn, std::uint64_t cmd, StateId id, u32 stage, s32 first, s32 count, u64 ranges) {
    if (count <= 0) return;
    const SmallBlob blob = ReadBlob(ranges, static_cast<std::size_t>(count) * sizeof(Nvn::BufferRange), fn);
    if (blob.empty()) return;
    for (s32 i = 0; i < count; ++i) {
        Nvn::BufferRange r;
        std::memcpy(&r, blob.data() + static_cast<std::size_t>(i) * sizeof(r), sizeof(r));
        AddBufferBinding(fn, cmd, id, stage, first + i, r.address, r.size);
    }
}

} // namespace

void nvnCommandBufferBindBlendState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::BlendStateData>(__func__, cmd, StateId::BindBlend, ptr);
}
void nvnCommandBufferBindChannelMaskState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::ChannelMaskStateData>(__func__, cmd, StateId::BindChannelMask, ptr);
}
void nvnCommandBufferBindColorState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::ColorStateData>(__func__, cmd, StateId::BindColor, ptr);
}
void nvnCommandBufferBindDepthStencilState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::DepthStencilStateData>(__func__, cmd, StateId::BindDepthStencil, ptr);
}
void nvnCommandBufferBindMultisampleState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::MultisampleStateData>(__func__, cmd, StateId::BindMultisample, ptr);
}
void nvnCommandBufferBindPolygonState(std::uint64_t cmd, std::uint64_t ptr) {
    BindStateObject<Guest::PolygonStateData>(__func__, cmd, StateId::BindPolygon, ptr);
}

void nvnCommandBufferBindVertexAttribState(std::uint64_t cmd, std::int32_t count, std::uint64_t attribs) {
    if (count < 0 || count > 32) {
        NVNVK_LOG_ERROR("%s: %d attributes (max 32)", __func__, count);
        return;
    }
    SmallBlob blob(static_cast<std::size_t>(count) * sizeof(Guest::VertexAttribStateData));
    for (s32 i = 0; i < count; ++i) {
        const auto* s = S<Guest::VertexAttribStateData>(attribs + static_cast<u64>(i) * Nvn::kVertexAttribStateSize, __func__);
        if (!s) return;
        std::memcpy(blob.data() + static_cast<std::size_t>(i) * sizeof(*s), s, sizeof(*s));
    }
    AddState(__func__, cmd, StateId::BindVertexAttribs, static_cast<u32>(count), 0, 0, 0, 0, {}, std::move(blob));
}

void nvnCommandBufferBindVertexStreamState(std::uint64_t cmd, std::int32_t count, std::uint64_t streams) {
    if (count < 0 || count > 32) {
        NVNVK_LOG_ERROR("%s: %d streams (max 32)", __func__, count);
        return;
    }
    SmallBlob blob(static_cast<std::size_t>(count) * sizeof(Guest::VertexStreamStateData));
    for (s32 i = 0; i < count; ++i) {
        const auto* s = S<Guest::VertexStreamStateData>(streams + static_cast<u64>(i) * Nvn::kVertexStreamStateSize, __func__);
        if (!s) return;
        std::memcpy(blob.data() + static_cast<std::size_t>(i) * sizeof(*s), s, sizeof(*s));
    }
    AddState(__func__, cmd, StateId::BindVertexStreams, static_cast<u32>(count), 0, 0, 0, 0, {}, std::move(blob));
}

void nvnCommandBufferBindVertexBuffer(std::uint64_t cmd, std::int32_t index, std::uint64_t address, std::uint64_t size) {
    AddBufferBinding(__func__, cmd, StateId::BindVertexBuffers, 0, index, address, size);
}

void nvnCommandBufferBindVertexBuffers(std::uint64_t cmd, std::int32_t first, std::int32_t count, std::uint64_t ranges) {
    AddBufferBindings(__func__, cmd, StateId::BindVertexBuffers, 0, first, count, ranges);
}

void nvnCommandBufferBindUniformBuffer(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t address,
                                       std::uint64_t size) {
    AddBufferBinding(__func__, cmd, StateId::BindUniformBuffers, stage, index, address, size);
}

void nvnCommandBufferBindUniformBuffers(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count,
                                        std::uint64_t ranges) {
    AddBufferBindings(__func__, cmd, StateId::BindUniformBuffers, stage, first, count, ranges);
}

void nvnCommandBufferBindStorageBuffer(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t address,
                                       std::uint64_t size) {
    AddBufferBinding(__func__, cmd, StateId::BindStorageBuffers, stage, index, address, size);
}

void nvnCommandBufferBindStorageBuffers(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count,
                                        std::uint64_t ranges) {
    AddBufferBindings(__func__, cmd, StateId::BindStorageBuffers, stage, first, count, ranges);
}

void nvnCommandBufferBindTransformFeedbackBuffer(std::uint64_t cmd, std::int32_t index, std::uint64_t address, std::uint64_t size) {
    AddBufferBinding(__func__, cmd, StateId::BindTransformFeedbackBuffers, 0, index, address, size);
}

void nvnCommandBufferBindTransformFeedbackBuffers(std::uint64_t cmd, std::int32_t first, std::int32_t count, std::uint64_t ranges) {
    AddBufferBindings(__func__, cmd, StateId::BindTransformFeedbackBuffers, 0, first, count, ranges);
}

void nvnCommandBufferBindTexture(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t handle) {
    AddState(__func__, cmd, StateId::BindTextures, stage, static_cast<u32>(index), 1, 0, handle);
}

void nvnCommandBufferBindTextures(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count, std::uint64_t handles) {
    AddState(__func__, cmd, StateId::BindTextures, stage, static_cast<u32>(first), static_cast<u32>(std::max(0, count)), 0, 0, {},
             ReadBlob(handles, static_cast<std::size_t>(std::max(0, count)) * 8, __func__));
}

void nvnCommandBufferBindSeparateTexture(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t handle) {
    AddState(__func__, cmd, StateId::BindSeparateTextures, stage, static_cast<u32>(index), 1, 0, handle);
}

void nvnCommandBufferBindSeparateTextures(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count,
                                          std::uint64_t handles) {
    AddState(__func__, cmd, StateId::BindSeparateTextures, stage, static_cast<u32>(first), static_cast<u32>(std::max(0, count)), 0, 0, {},
             ReadBlob(handles, static_cast<std::size_t>(std::max(0, count)) * 8, __func__));
}

void nvnCommandBufferBindSeparateSampler(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t handle) {
    AddState(__func__, cmd, StateId::BindSeparateSamplers, stage, static_cast<u32>(index), 1, 0, handle);
}

void nvnCommandBufferBindSeparateSamplers(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count,
                                          std::uint64_t handles) {
    AddState(__func__, cmd, StateId::BindSeparateSamplers, stage, static_cast<u32>(first), static_cast<u32>(std::max(0, count)), 0, 0, {},
             ReadBlob(handles, static_cast<std::size_t>(std::max(0, count)) * 8, __func__));
}

void nvnCommandBufferBindImage(std::uint64_t cmd, std::uint32_t stage, std::int32_t index, std::uint64_t handle) {
    AddState(__func__, cmd, StateId::BindImages, stage, static_cast<u32>(index), 1, 0, handle);
}

void nvnCommandBufferBindImages(std::uint64_t cmd, std::uint32_t stage, std::int32_t first, std::int32_t count, std::uint64_t handles) {
    AddState(__func__, cmd, StateId::BindImages, stage, static_cast<u32>(first), static_cast<u32>(std::max(0, count)), 0, 0, {},
             ReadBlob(handles, static_cast<std::size_t>(std::max(0, count)) * 8, __func__));
}

void nvnCommandBufferBindProgram(std::uint64_t cmd, std::uint64_t program, std::int32_t stages) {
    auto p = RT().programs.Find(program);
    if (!p && program == 0) {
        // The game unbinds stages with a null program (e.g. no fragment stage for depth-only passes).
        AddState(__func__, cmd, StateId::BindProgram, static_cast<u32>(stages));
        return;
    }
    if (!p) {
        NVNVK_LOG_ERROR("nvnCommandBufferBindProgram: no initialized program at 0x%llx", static_cast<unsigned long long>(program));
        return;
    }
    Shaders::HintProgramBind(*p);
    AddState(__func__, cmd, StateId::BindProgram, static_cast<u32>(stages), 0, 0, 0, program, {}, {}, std::move(p));
}

void nvnCommandBufferSetTexturePool(std::uint64_t cmd, std::uint64_t pool) {
    auto p = pool ? Need(RT().texture_pools, pool, __func__, "texture pool") : nullptr;
    if (pool && !p) return;
    AddState(__func__, cmd, StateId::SetTexturePool, 0, 0, 0, 0, pool, {}, {}, std::move(p));
}

void nvnCommandBufferSetSamplerPool(std::uint64_t cmd, std::uint64_t pool) {
    auto p = pool ? Need(RT().sampler_pools, pool, __func__, "sampler pool") : nullptr;
    if (pool && !p) return;
    AddState(__func__, cmd, StateId::SetSamplerPool, 0, 0, 0, 0, pool, {}, {}, std::move(p));
}

void nvnCommandBufferSetShaderScratchMemory(std::uint64_t cmd, std::uint64_t pool, std::int64_t offset, std::uint64_t size) {
    auto p = Need(RT().pools, pool, __func__, "memory pool");
    if (!p) return;
    AddState(__func__, cmd, StateId::SetShaderScratchMemory, 0, 0, 0, 0, size, {{static_cast<float>(offset)}}, {}, std::move(p));
}

void nvnCommandBufferSetBlendColor(std::uint64_t cmd, std::uint64_t color) {
    const auto* c = G<float[4]>(color, __func__);
    if (c) AddState(__func__, cmd, StateId::SetBlendColor, 0, 0, 0, 0, 0, {(*c)[0], (*c)[1], (*c)[2], (*c)[3]});
}

void nvnCommandBufferSetAlphaRef(std::uint64_t cmd, float ref) {
    AddState(__func__, cmd, StateId::SetAlphaRef, 0, 0, 0, 0, 0, {ref});
}

void nvnCommandBufferSetDepthBounds(std::uint64_t cmd, bool enable, float n, float f) {
    AddState(__func__, cmd, StateId::SetDepthBounds, enable, 0, 0, 0, 0, {n, f});
}

void nvnCommandBufferSetDepthClamp(std::uint64_t cmd, bool clamp) {
    AddState(__func__, cmd, StateId::SetDepthClamp, clamp);
}

void nvnCommandBufferSetLineWidth(std::uint64_t cmd, float width) {
    AddState(__func__, cmd, StateId::SetLineWidth, 0, 0, 0, 0, 0, {width});
}

void nvnCommandBufferSetPointSize(std::uint64_t cmd, float size) {
    AddState(__func__, cmd, StateId::SetPointSize, 0, 0, 0, 0, 0, {size});
}

void nvnCommandBufferSetPolygonOffsetClamp(std::uint64_t cmd, float factor, float units, float clamp) {
    AddState(__func__, cmd, StateId::SetPolygonOffsetClamp, 0, 0, 0, 0, 0, {factor, units, clamp});
}

void nvnCommandBufferSetPrimitiveRestart(std::uint64_t cmd, bool enable, std::int32_t index) {
    AddState(__func__, cmd, StateId::SetPrimitiveRestart, enable, static_cast<u32>(index));
}

void nvnCommandBufferSetRasterizerDiscard(std::uint64_t cmd, bool discard) {
    AddState(__func__, cmd, StateId::SetRasterizerDiscard, discard);
}

void nvnCommandBufferSetRenderEnable(std::uint64_t cmd, bool enable) {
    if (auto cb = Cb(cmd, __func__)) {
        CmdRenderEnable c;
        c.kind = enable ? CmdRenderEnable::Kind::Enable : CmdRenderEnable::Kind::Disable;
        cb->Add(std::move(c));
    }
}

void nvnCommandBufferSetRenderEnableConditional(std::uint64_t cmd, std::uint32_t mode, std::uint64_t address) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdRenderEnable c;
    c.kind = CmdRenderEnable::Kind::Conditional;
    c.mode = mode;
    c.counter = Buf(address, 16, __func__);
    if (!c.counter.pool) return;
    cb->Add(std::move(c));
}

void nvnCommandBufferSetSampleMask(std::uint64_t cmd, std::int32_t mask) {
    AddState(__func__, cmd, StateId::SetSampleMask, static_cast<u32>(mask));
}

void nvnCommandBufferSetStencilMask(std::uint64_t cmd, std::uint32_t faces, std::int32_t mask) {
    AddState(__func__, cmd, StateId::SetStencilMask, faces, static_cast<u32>(mask));
}

void nvnCommandBufferSetStencilRef(std::uint64_t cmd, std::uint32_t faces, std::int32_t ref) {
    AddState(__func__, cmd, StateId::SetStencilRef, faces, static_cast<u32>(ref));
}

void nvnCommandBufferSetStencilValueMask(std::uint64_t cmd, std::uint32_t faces, std::int32_t mask) {
    AddState(__func__, cmd, StateId::SetStencilValueMask, faces, static_cast<u32>(mask));
}

void nvnCommandBufferSetPatchSize(std::uint64_t cmd, std::int32_t size) {
    AddState(__func__, cmd, StateId::SetPatchSize, static_cast<u32>(size));
}

void nvnCommandBufferSetInnerTessellationLevels(std::uint64_t cmd, std::uint64_t levels) {
    const auto* l = G<float[2]>(levels, __func__);
    if (l) AddState(__func__, cmd, StateId::SetTessLevels, 0, 0, 0, 0, 0, {(*l)[0], (*l)[1]});
}

void nvnCommandBufferSetOuterTessellationLevels(std::uint64_t cmd, std::uint64_t levels) {
    const auto* l = G<float[4]>(levels, __func__);
    if (l) AddState(__func__, cmd, StateId::SetTessLevels, 1, 0, 0, 0, 0, {(*l)[0], (*l)[1], (*l)[2], (*l)[3]});
}

// ---- draws, dispatch, counters ---------------------------------------------------------------------

namespace {
void AddDraw(const char* fn, std::uint64_t cmd, CmdDraw d, u64 index_address) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    if (d.indexed) {
        d.index = Buf(index_address, 0, fn);
        if (!d.index.pool) return;
    }
    cb->Add(std::move(d));
}
} // namespace

void nvnCommandBufferDrawArrays(std::uint64_t cmd, std::uint32_t mode, std::int32_t first, std::int32_t count) {
    CmdDraw d;
    d.mode = mode;
    d.first = first;
    d.count = static_cast<u32>(count);
    AddDraw(__func__, cmd, std::move(d), 0);
}

void nvnCommandBufferDrawArraysInstanced(std::uint64_t cmd, std::uint32_t mode, std::int32_t first, std::int32_t count,
                                         std::int32_t base_instance, std::int32_t instance_count) {
    CmdDraw d;
    d.mode = mode;
    d.first = first;
    d.count = static_cast<u32>(count);
    d.base_instance = static_cast<u32>(base_instance);
    d.instance_count = static_cast<u32>(instance_count);
    AddDraw(__func__, cmd, std::move(d), 0);
}

void nvnCommandBufferDrawElements(std::uint64_t cmd, std::uint32_t mode, std::uint32_t type, std::int32_t count,
                                  std::uint64_t index_buffer) {
    CmdDraw d;
    d.mode = mode;
    d.indexed = true;
    d.index_type = type;
    d.count = static_cast<u32>(count);
    AddDraw(__func__, cmd, std::move(d), index_buffer);
}

void nvnCommandBufferDrawElementsBaseVertex(std::uint64_t cmd, std::uint32_t mode, std::uint32_t type, std::int32_t count,
                                            std::uint64_t index_buffer, std::int32_t base_vertex) {
    CmdDraw d;
    d.mode = mode;
    d.indexed = true;
    d.index_type = type;
    d.count = static_cast<u32>(count);
    d.base_vertex = base_vertex;
    AddDraw(__func__, cmd, std::move(d), index_buffer);
}

void nvnCommandBufferDrawElementsInstanced(std::uint64_t cmd, std::uint32_t mode, std::uint32_t type, std::int32_t count,
                                           std::uint64_t index_buffer, std::int32_t base_vertex, std::int32_t base_instance,
                                           std::int32_t instance_count) {
    CmdDraw d;
    d.mode = mode;
    d.indexed = true;
    d.index_type = type;
    d.count = static_cast<u32>(count);
    d.base_vertex = base_vertex;
    d.base_instance = static_cast<u32>(base_instance);
    d.instance_count = static_cast<u32>(instance_count);
    AddDraw(__func__, cmd, std::move(d), index_buffer);
}

void nvnCommandBufferDrawArraysIndirect(std::uint64_t cmd, std::uint32_t mode, std::uint64_t buffer) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdDraw d;
    d.mode = mode;
    d.indirect = Buf(buffer, 16, __func__);
    if (!d.indirect.pool) return;
    cb->Add(std::move(d));
}

void nvnCommandBufferDrawElementsIndirect(std::uint64_t cmd, std::uint32_t mode, std::uint32_t type, std::uint64_t index_buffer,
                                          std::uint64_t buffer) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdDraw d;
    d.mode = mode;
    d.indexed = true;
    d.index_type = type;
    d.index = Buf(index_buffer, 0, __func__);
    d.indirect = Buf(buffer, 20, __func__);
    if (!d.index.pool || !d.indirect.pool) return;
    cb->Add(std::move(d));
}

void nvnCommandBufferDispatchCompute(std::uint64_t cmd, std::int32_t x, std::int32_t y, std::int32_t z) {
    if (auto cb = Cb(cmd, __func__)) {
        cb->Add(CmdDispatch{static_cast<u32>(x), static_cast<u32>(y), static_cast<u32>(z)});
    }
}

void nvnCommandBufferReportCounter(std::uint64_t cmd, std::uint32_t counter, std::uint64_t address) {
    auto cb = Cb(cmd, __func__);
    if (!cb) return;
    CmdReportCounter c;
    c.type = counter;
    c.dst = Buf(address, 16, __func__);
    if (!c.dst.pool) return;
    cb->Add(std::move(c));
}

void nvnCommandBufferResetCounter(std::uint64_t cmd, std::uint32_t counter) {
    if (auto cb = Cb(cmd, __func__)) cb->Add(CmdResetCounter{counter});
}

namespace {

void AddTransformFeedback(const char* fn, std::uint64_t cmd, CmdTransformFeedback::Kind kind, u32 mode, std::uint64_t counter) {
    auto cb = Cb(cmd, fn);
    if (!cb) return;
    CmdTransformFeedback c;
    c.kind = kind;
    c.mode = mode;
    if (counter != 0) {
        c.counter = Buf(counter, 4, fn);
        if (!c.counter.pool) return;
    }
    cb->Add(std::move(c));
}

} // namespace

void nvnCommandBufferBeginTransformFeedback(std::uint64_t cmd, std::uint64_t counters) {
    AddTransformFeedback(__func__, cmd, CmdTransformFeedback::Kind::Begin, 0, counters);
}
void nvnCommandBufferEndTransformFeedback(std::uint64_t cmd, std::uint64_t counters) {
    AddTransformFeedback(__func__, cmd, CmdTransformFeedback::Kind::End, 0, counters);
}
void nvnCommandBufferPauseTransformFeedback(std::uint64_t cmd, std::uint64_t counters) {
    AddTransformFeedback(__func__, cmd, CmdTransformFeedback::Kind::Pause, 0, counters);
}
void nvnCommandBufferResumeTransformFeedback(std::uint64_t cmd, std::uint64_t counters) {
    AddTransformFeedback(__func__, cmd, CmdTransformFeedback::Kind::Resume, 0, counters);
}
void nvnCommandBufferDrawTransformFeedback(std::uint64_t cmd, std::uint32_t mode, std::uint64_t counters) {
    AddTransformFeedback(__func__, cmd, CmdTransformFeedback::Kind::Draw, mode, counters);
}

} // namespace NvnVk::Api
