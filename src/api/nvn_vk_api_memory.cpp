// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Memory pool and buffer entry points.

#include "api/nvn_vk_api_common.h"

namespace NvnVk::Api {

// ---- MemoryPoolBuilder -----------------------------------------------------------------------------

void nvnMemoryPoolBuilderSetDefaults(std::uint64_t builder) {
    if (auto b = SD<Guest::MemoryPoolBuilderData>(builder, __func__)) {
        b->flags = static_cast<u32>(Nvn::MemoryPoolFlags::CPU_UNCACHED) | static_cast<u32>(Nvn::MemoryPoolFlags::GPU_CACHED);
    }
}

void nvnMemoryPoolBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    if (auto b = SDev<Guest::MemoryPoolBuilderData>(builder, __func__)) {
        b->device = device;
    }
}

void nvnMemoryPoolBuilderSetFlags(std::uint64_t builder, std::int32_t flags) {
    if (auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__)) {
        b->flags = static_cast<u32>(flags);
    }
}

void nvnMemoryPoolBuilderSetStorage(std::uint64_t builder, std::uint64_t memory, std::uint64_t size) {
    if (auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__)) {
        b->storage = memory;
        b->size = size;
    }
}

std::uint64_t nvnMemoryPoolBuilderGetDevice(std::uint64_t builder) {
    const auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__);
    return b ? b->device : 0;
}

std::uint32_t nvnMemoryPoolBuilderGetFlags(std::uint64_t builder) {
    const auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__);
    return b ? b->flags : 0;
}

std::uint64_t nvnMemoryPoolBuilderGetMemory(std::uint64_t builder) {
    const auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__);
    return b ? b->storage : 0;
}

std::uint64_t nvnMemoryPoolBuilderGetSize(std::uint64_t builder) {
    const auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__);
    return b ? b->size : 0;
}

// ---- MemoryPool ------------------------------------------------------------------------------------

bool nvnMemoryPoolInitialize(std::uint64_t pool, std::uint64_t builder) {
    Context* ctx = Ctx(__func__);
    const auto b = S<Guest::MemoryPoolBuilderData>(builder, __func__);
    if (!ctx || !b) {
        return false;
    }
    auto p = MemoryPool::Create(*ctx, b->storage, b->size, b->flags);
    if (!p) {
        return false;
    }
    p->object_addr = pool;
    if (!RT().addresses.Insert(*p)) {
        NVNVK_LOG_ERROR("nvnMemoryPoolInitialize: GPU address range 0x%llx+0x%llx overlaps an existing pool",
                        static_cast<unsigned long long>(p->base_address), static_cast<unsigned long long>(p->size));
        return false;
    }
    if (p->kind == MemoryPool::Kind::Mirrored) {
        RT().RegisterMirrored(p);
    }
    auto old = RT().pools.Insert(pool, p);
    if (old) {
        RT().addresses.Remove(*old);
    }
    return true;
}

void nvnMemoryPoolFinalize(std::uint64_t pool) {
    if (auto p = RT().pools.Find(pool)) {
        RT().texture_backing->OnPoolFinalize(*p); // before the guest releases the storage: stops write tracking
        p->ReleaseNvRmHandle();                   // likewise: the media engines must stop addressing that storage
    }
    if (auto p = RT().pools.Erase(pool)) {
        RT().addresses.Remove(*p);
    }
}

std::uint64_t nvnMemoryPoolMap(std::uint64_t pool) {
    auto p = Need(RT().pools, pool, __func__, "memory pool");
    return p && p->CpuAccessible() ? p->guest_storage : 0;
}

void nvnMemoryPoolFlushMappedRange(std::uint64_t pool, std::int64_t offset, std::uint64_t size) {
    if (auto p = Need(RT().pools, pool, __func__, "memory pool")) {
        p->Flush(static_cast<u64>(offset), size);
    }
}

void nvnMemoryPoolInvalidateMappedRange(std::uint64_t pool, std::int64_t offset, std::uint64_t size) {
    if (auto p = Need(RT().pools, pool, __func__, "memory pool")) {
        p->Invalidate(static_cast<u64>(offset), size);
    }
}

std::uint64_t nvnMemoryPoolGetBufferAddress(std::uint64_t pool) {
    auto p = Need(RT().pools, pool, __func__, "memory pool");
    return p ? p->base_address : 0;
}

std::uint32_t nvnMemoryPoolGetFlags(std::uint64_t pool) {
    auto p = Need(RT().pools, pool, __func__, "memory pool");
    return p ? p->flags : 0;
}

std::uint64_t nvnMemoryPoolGetSize(std::uint64_t pool) {
    auto p = Need(RT().pools, pool, __func__, "memory pool");
    return p ? p->size : 0;
}

// ---- BufferBuilder ---------------------------------------------------------------------------------

void nvnBufferBuilderSetDefaults(std::uint64_t builder) {
    (void)SD<Guest::BufferBuilderData>(builder, __func__);
}

void nvnBufferBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    if (auto b = SDev<Guest::BufferBuilderData>(builder, __func__)) {
        b->device = device;
    }
}

void nvnBufferBuilderSetStorage(std::uint64_t builder, std::uint64_t pool, std::int64_t offset, std::uint64_t size) {
    if (auto b = S<Guest::BufferBuilderData>(builder, __func__)) {
        b->pool = pool;
        b->offset = offset;
        b->size = size;
    }
}

std::uint64_t nvnBufferBuilderGetDevice(std::uint64_t builder) {
    const auto b = S<Guest::BufferBuilderData>(builder, __func__);
    return b ? b->device : 0;
}

std::uint64_t nvnBufferBuilderGetMemoryPool(std::uint64_t builder) {
    const auto b = S<Guest::BufferBuilderData>(builder, __func__);
    return b ? b->pool : 0;
}

std::int64_t nvnBufferBuilderGetMemoryOffset(std::uint64_t builder) {
    const auto b = S<Guest::BufferBuilderData>(builder, __func__);
    return b ? b->offset : 0;
}

std::uint64_t nvnBufferBuilderGetSize(std::uint64_t builder) {
    const auto b = S<Guest::BufferBuilderData>(builder, __func__);
    return b ? b->size : 0;
}

// ---- Buffer ----------------------------------------------------------------------------------------

bool nvnBufferInitialize(std::uint64_t buffer, std::uint64_t builder) {
    const auto b = S<Guest::BufferBuilderData>(builder, __func__);
    if (!b) {
        return false;
    }
    auto pool = Need(RT().pools, b->pool, __func__, "memory pool");
    if (!pool) {
        return false;
    }
    if (b->offset < 0 || static_cast<u64>(b->offset) + b->size > pool->size) {
        NVNVK_LOG_ERROR("nvnBufferInitialize: range [0x%llx, +0x%llx) exceeds the pool (size 0x%llx)",
                        static_cast<unsigned long long>(b->offset), static_cast<unsigned long long>(b->size),
                        static_cast<unsigned long long>(pool->size));
        return false;
    }
    auto buf = std::make_shared<Buffer>();
    buf->pool = std::move(pool);
    buf->offset = b->offset;
    buf->size = b->size;
    RT().buffers.Insert(buffer, std::move(buf));
    return true;
}

void nvnBufferFinalize(std::uint64_t buffer) {
    RT().buffers.Erase(buffer);
}

std::uint64_t nvnBufferMap(std::uint64_t buffer) {
    auto b = Need(RT().buffers, buffer, __func__, "buffer");
    return b && b->pool->CpuAccessible() ? b->pool->guest_storage + static_cast<u64>(b->offset) : 0;
}

std::uint64_t nvnBufferGetAddress(std::uint64_t buffer) {
    auto b = Need(RT().buffers, buffer, __func__, "buffer");
    return b ? b->Address() : 0;
}

std::uint64_t nvnBufferGetSize(std::uint64_t buffer) {
    auto b = Need(RT().buffers, buffer, __func__, "buffer");
    return b ? b->size : 0;
}

std::int64_t nvnBufferGetMemoryOffset(std::uint64_t buffer) {
    auto b = Need(RT().buffers, buffer, __func__, "buffer");
    return b ? b->offset : 0;
}

std::uint64_t nvnBufferGetMemoryPool(std::uint64_t buffer) {
    auto b = Need(RT().buffers, buffer, __func__, "buffer");
    return b ? b->pool->object_addr : 0;
}

void nvnBufferFlushMappedRange(std::uint64_t buffer, std::int64_t offset, std::uint64_t size) {
    if (auto b = Need(RT().buffers, buffer, __func__, "buffer")) {
        b->pool->Flush(static_cast<u64>(b->offset + offset), size);
    }
}

void nvnBufferInvalidateMappedRange(std::uint64_t buffer, std::int64_t offset, std::uint64_t size) {
    if (auto b = Need(RT().buffers, buffer, __func__, "buffer")) {
        b->pool->Invalidate(static_cast<u64>(b->offset + offset), size);
    }
}

} // namespace NvnVk::Api
