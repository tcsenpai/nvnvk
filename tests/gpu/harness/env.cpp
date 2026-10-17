// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "env.h"

#include <chrono>

namespace harness {

bool Env::Init(NvnVk::ContextCreateInfo cfg, u64 gpu_pool_size, u64 host_pool_size) {
    NvnVk::SetGuestMemory(&arena);
    NvnVk::ConfigureContext(cfg);
    device = arena.Alloc(Nvn::kDeviceSize, 4096);
    const u64 builder = arena.Alloc(Nvn::kDeviceBuilderSize);
    A::nvnDeviceBuilderSetDefaults(builder);
    A::nvnDeviceBuilderSetFlags(builder, 0);
    if (!A::nvnDeviceInitialize(device, builder)) {
        return false;
    }
    queue = arena.Alloc(Nvn::kQueueSize, 4096);
    const u64 qb = arena.Alloc(Nvn::kQueueBuilderSize);
    A::nvnQueueBuilderSetDefaults(qb);
    A::nvnQueueBuilderSetDevice(qb, device);
    if (!A::nvnQueueInitialize(queue, qb)) {
        return false;
    }
    using F = Nvn::MemoryPoolFlags;
    gpu = MakePool(gpu_pool_size, static_cast<u32>(F::CPU_NO_ACCESS) | static_cast<u32>(F::GPU_CACHED));
    host = MakePool(host_pool_size, static_cast<u32>(F::CPU_UNCACHED) | static_cast<u32>(F::GPU_CACHED));
    ready = gpu.obj && host.obj;
    return ready;
}

u64 g_validation_errors = 0;
u64 g_validation_warnings = 0;
bool g_validation_active = false;

void Env::Shutdown() {
    // The context's own count plus what the teardown reports (vkDestroyDevice: objects still alive), counted process-wide.
    const u64 before_teardown = NvnVk::Context::ProcessValidationErrorCount();
    if (NvnVk::Context* c = NvnVk::GetContext()) {
        g_validation_errors += c->ValidationErrorCount();
        g_validation_warnings += c->ValidationWarningCount();
        g_validation_active = g_validation_active || c->ValidationActive();
    }
    NvnVk::ShutdownRuntime();
    g_validation_errors += NvnVk::Context::ProcessValidationErrorCount() - before_teardown;
    ready = false;
}

Pool Env::MakePool(u64 size, u32 flags) {
    Pool p;
    p.size = size;
    p.flags = flags;
    p.storage = arena.Alloc(size, 65536);
    p.obj = arena.Alloc(Nvn::kMemoryPoolSize, 64);
    const u64 b = arena.Alloc(Nvn::kMemoryPoolBuilderSize);
    A::nvnMemoryPoolBuilderSetDefaults(b);
    A::nvnMemoryPoolBuilderSetDevice(b, device);
    A::nvnMemoryPoolBuilderSetFlags(b, static_cast<int>(flags));
    A::nvnMemoryPoolBuilderSetStorage(b, p.storage, size);
    if (!A::nvnMemoryPoolInitialize(p.obj, b)) {
        p.obj = 0;
        return p;
    }
    p.addr = A::nvnMemoryPoolGetBufferAddress(p.obj);
    return p;
}

u64 Env::MakeBuffer(Pool& pool, u64 offset, u64 size) {
    const u64 b = arena.Alloc(Nvn::kBufferBuilderSize);
    A::nvnBufferBuilderSetDefaults(b);
    A::nvnBufferBuilderSetDevice(b, device);
    A::nvnBufferBuilderSetStorage(b, pool.obj, static_cast<std::int64_t>(offset), size);
    const u64 buf = arena.Alloc(Nvn::kBufferSize, 16);
    if (!A::nvnBufferInitialize(buf, b)) {
        return 0;
    }
    return buf;
}

Tex Env::MakeTexture(const TexDesc& d, Pool* in) {
    Pool& pool = in ? *in : gpu;
    Tex t;
    t.desc = d;
    const u64 b = arena.Alloc(Nvn::kTextureBuilderSize);
    A::nvnTextureBuilderSetDefaults(b);
    A::nvnTextureBuilderSetDevice(b, device);
    A::nvnTextureBuilderSetTarget(b, static_cast<u32>(d.target));
    A::nvnTextureBuilderSetFormat(b, static_cast<u32>(d.format));
    A::nvnTextureBuilderSetFlags(b, static_cast<int>(d.flags));
    A::nvnTextureBuilderSetLevels(b, d.levels);
    A::nvnTextureBuilderSetSamples(b, d.samples);
    switch (d.target) {
    case TextureTarget::_1D:
        A::nvnTextureBuilderSetSize1D(b, d.width);
        break;
    case TextureTarget::_1D_ARRAY:
        A::nvnTextureBuilderSetSize2D(b, d.width, d.height);
        break;
    case TextureTarget::_2D:
    case TextureTarget::RECTANGLE:
    case TextureTarget::_2D_MULTISAMPLE:
    case TextureTarget::CUBEMAP:
        A::nvnTextureBuilderSetSize2D(b, d.width, d.height);
        break;
    default:
        A::nvnTextureBuilderSetSize3D(b, d.width, d.height, d.depth);
        break;
    }
    const u64 size = A::nvnTextureBuilderGetStorageSize(b);
    const u64 align = std::max<u64>(A::nvnTextureBuilderGetStorageAlignment(b), 4096);
    if (size == 0) {
        return t;
    }
    const u64 off = pool.Bump(size, align);
    if (off + size > pool.size) {
        std::fprintf(stderr, "test texture pool exhausted\n");
        return t;
    }
    t.offset = off;
    A::nvnTextureBuilderSetStorage(b, pool.obj, static_cast<std::int64_t>(off));
    t.obj = arena.Alloc(Nvn::kTextureSize, 64);
    t.ok = A::nvnTextureInitialize(t.obj, b);
    return t;
}

void Env::DestroyTexture(Tex& t) {
    if (t.ok) {
        A::nvnTextureFinalize(t.obj);
        t.ok = false;
    }
}

Env::HostRange Env::HostAlloc(u64 size, u64 align) {
    const u64 off = host.Bump(size, align);
    if (off + size > host.size) {
        std::fprintf(stderr, "test host pool exhausted\n");
        std::abort();
    }
    return {host.addr + off, host.storage + off, arena.HostPtr(host.storage + off, size)};
}

u64 Env::NewCmdBuf() {
    const u64 c = arena.Alloc(Nvn::kCommandBufferSize, 64);
    A::nvnCommandBufferInitialize(c, device);
    return c;
}

u64 Env::NewSync() {
    const u64 s = arena.Alloc(Nvn::kSyncSize, 64);
    A::nvnSyncInitialize(s, device);
    return s;
}

void Env::Submit(const std::vector<u64>& handles) {
    const u64 arr = arena.Alloc(handles.size() * 8, 8);
    std::memcpy(arena.HostPtr(arr, handles.size() * 8), handles.data(), handles.size() * 8);
    A::nvnQueueSubmitCommands(queue, static_cast<int>(handles.size()), arr);
}

void Env::Finish() {
    A::nvnQueueFinish(queue);
}

bool Env::FenceWait(u64 timeout_ns) {
    const u64 s = NewSync();
    A::nvnQueueFenceSync(queue, s, static_cast<u32>(Nvn::SyncCondition::ALL_GPU_COMMANDS_COMPLETE), 1);
    A::nvnQueueFlush(queue);
    const u32 r = A::nvnSyncWait(s, timeout_ns);
    A::nvnSyncFinalize(s);
    return r == static_cast<u32>(Nvn::SyncWaitResult::ALREADY_SIGNALED) ||
           r == static_cast<u32>(Nvn::SyncWaitResult::CONDITION_SATISFIED);
}

} // namespace harness
