// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <cstring>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include "nvn_vk_firstuse.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_barrier_stats.h"

namespace NvnVk {

namespace {

constexpr VkBufferUsageFlags kPoolBufferUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

VkBufferUsageFlags PoolUsage(const Context& ctx) {
    VkBufferUsageFlags u = kPoolBufferUsage;
    if (ctx.caps.transform_feedback) {
        u |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
             VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
    }
    if (ctx.caps.conditional_rendering) {
        u |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT; // nvnCommandBufferSetRenderEnableConditional reads counters from pools
    }
    return u;
}

} // namespace

std::shared_ptr<MemoryPool> MemoryPool::Create(Context& ctx, u64 guest_storage, u64 size, u32 flags) {
    std::shared_ptr<MemoryPool> pool{new MemoryPool(ctx)};
    if (!pool->Init(guest_storage, size, flags)) {
        return nullptr;
    }
    return pool;
}

bool MemoryPool::Init(u64 storage, u64 pool_size, u32 pool_flags) {
    FirstUse::Scope fu_pool{FirstUse::kPoolImport, "memory pool init"};
    guest_storage = storage;
    size = pool_size;
    flags = pool_flags;
    using F = Nvn::MemoryPoolFlags;
    if (size == 0) {
        NVNVK_LOG_ERROR("nvnMemoryPoolInitialize: zero-size pool");
        return false;
    }
    if (flags & static_cast<u32>(F::VIRTUAL)) {
        ReportNotImplementedFeature("nvnMemoryPoolInitialize", "VIRTUAL memory pool (needs sparse buffer binding)");
        return false;
    }
    const bool cpu_no_access = (flags & static_cast<u32>(F::CPU_NO_ACCESS)) != 0;
    const bool gpu_no_access = (flags & static_cast<u32>(F::GPU_NO_ACCESS)) != 0;
    const bool shader_code = (flags & static_cast<u32>(F::SHADER_CODE)) != 0;

    host_ptr = Mem().HostPtr(storage, size);
    if (!cpu_no_access && !host_ptr) {
        NVNVK_LOG_ERROR("nvnMemoryPoolInitialize: guest storage 0x%llx+0x%llx is not mapped/contiguous",
                        static_cast<unsigned long long>(storage), static_cast<unsigned long long>(size));
        return false;
    }

    if (gpu_no_access || shader_code) {
        kind = Kind::GuestOnly;
        base_address = AllocateSyntheticAddress(size);
        synthetic_address = true;
        return true;
    }
    // CPU_NO_ACCESS only says nvnMemoryPoolMap is not offered: on the Switch the storage is shared memory the game still
    // fills with plain stores (the game's block-linear BCn textures live in CPU_NO_ACCESS pools). A pool whose storage is
    // addressable is therefore imported like any other; only a pool without a host pointer becomes a VRAM buffer.
    if (cpu_no_access && !host_ptr) {
        kind = Kind::DeviceLocal;
        return InitDeviceBuffer(false);
    }

    // CPU-visible and GPU-visible: import the guest memory if possible, else mirror it.
    const u64 align = ctx.caps.min_imported_host_pointer_alignment;
    const bool can_import = ctx.caps.external_memory_host && ctx.fns.GetMemoryHostPointerProperties && align &&
                            (reinterpret_cast<std::uintptr_t>(host_ptr) % align == 0) && (size % align == 0);
    if (ctx.host_pool_strategy != HostPoolStrategy::Mirror && can_import) {
        if (InitImported()) {
            kind = Kind::Imported;
            return true;
        }
        if (ctx.host_pool_strategy == HostPoolStrategy::Import) {
            return false;
        }
        NVNVK_LOG_WARN("host pointer import failed for pool 0x%llx, falling back to a mirrored pool",
                       static_cast<unsigned long long>(storage));
    } else if (ctx.host_pool_strategy == HostPoolStrategy::Import) {
        NVNVK_LOG_ERROR("pool 0x%llx cannot be imported (alignment/size/extension) and strategy is Import",
                        static_cast<unsigned long long>(storage));
        return false;
    }
    kind = Kind::Mirrored;
    if (!InitDeviceBuffer(true)) {
        return false;
    }
    return true;
}

bool MemoryPool::InitImported() {
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &ext;
    bi.size = size;
    bi.usage = PoolUsage(ctx);
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &buffer) != VK_SUCCESS) {
        buffer = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, buffer, &req);
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    const VkResult r = ctx.fns.GetMemoryHostPointerProperties(
        ctx.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &hp);
    if (r != VK_SUCCESS) {
        NVNVK_LOG_WARN("vkGetMemoryHostPointerPropertiesEXT: %s", VkResultName(r));
        vkDestroyBuffer(ctx.device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        return false;
    }
    const u32 bits = req.memoryTypeBits & hp.memoryTypeBits;
    // Prefer coherent so no explicit flush is needed; accept anything host visible.
    u32 type = ctx.FindMemoryType(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == ~0u) {
        type = ctx.FindMemoryType(bits, 0, 0);
    }
    if (type == ~0u) {
        vkDestroyBuffer(ctx.device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        return false;
    }
    coherent_ = (ctx.memory_properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        NVNVK_LOG_INFO("host pointer import uses memory type %u (property flags 0x%x, %s)", type,
                       ctx.memory_properties.memoryTypes[type].propertyFlags, coherent_ ? "coherent" : "NON-coherent");
    }

    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = host_ptr;
    VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags_info.pNext = &import;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags_info;
    ai.allocationSize = (req.size + ctx.caps.min_imported_host_pointer_alignment - 1) &
                        ~(ctx.caps.min_imported_host_pointer_alignment - 1);
    if (ai.allocationSize > size) {
        ai.allocationSize = size; // import size must not exceed the host allocation
    }
    ai.memoryTypeIndex = type;
    VkResult ar = vkAllocateMemory(ctx.device, &ai, nullptr, &memory_);
    if (ar != VK_SUCCESS) {
        NVNVK_LOG_WARN("importing host memory failed: %s", VkResultName(ar));
        vkDestroyBuffer(ctx.device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        memory_ = VK_NULL_HANDLE;
        return false;
    }
    NVNVK_VK_CHECK(vkBindBufferMemory(ctx.device, buffer, memory_, 0));
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = buffer;
    base_address = vkGetBufferDeviceAddress(ctx.device, &dai);
    if (!coherent_) {
        NVNVK_VK_CHECK(vkMapMemory(ctx.device, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_));
    }
    return true;
}

bool MemoryPool::InitDeviceBuffer(bool host_staging) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = PoolUsage(ctx);
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    ai.priority = 0.5f;
    VmaAllocation alloc{};
    if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &buffer, &alloc, nullptr) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("device buffer for pool of %llu bytes failed", static_cast<unsigned long long>(size));
        buffer = VK_NULL_HANDLE;
        return false;
    }
    allocation_ = alloc;
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = buffer;
    base_address = vkGetBufferDeviceAddress(ctx.device, &dai);
    if (host_staging) {
        staging_ = ctx.CreateHostBuffer(size, true);
        if (!staging_.buffer) {
            vmaDestroyBuffer(ctx.allocator, buffer, alloc);
            buffer = VK_NULL_HANDLE;
            allocation_ = nullptr;
            return false;
        }
    }
    return true;
}

MemoryPool::~MemoryPool() {
    ReleaseNvRmHandle();
    Runtime::Get().addresses.Remove(*this); // idempotent: finalized pools are already gone
    Context* c = &ctx;
    VkBuffer b = buffer;
    VkDeviceMemory m = memory_;
    void* alloc = allocation_;
    bool unmap = mapped_ != nullptr;
    HostBuffer st = staging_;
    if (!b && !m && !st.buffer) {
        return;
    }
    c->DeferDestroy([c, b, m, alloc, unmap, st]() mutable {
        if (alloc) {
            vmaDestroyBuffer(c->allocator, b, static_cast<VmaAllocation>(alloc));
        } else if (b) {
            vkDestroyBuffer(c->device, b, nullptr);
        }
        if (m) {
            if (unmap) vkUnmapMemory(c->device, m);
            vkFreeMemory(c->device, m, nullptr);
        }
        c->DestroyHostBuffer(st);
    });
}

u32 MemoryPool::NvRmHandle() {
    std::scoped_lock lock(nvrm_mutex_);
    if (!nvrm_requested_) {
        nvrm_requested_ = true;
        if (ctx.create_info.create_nvrm_mem_handle) {
            nvrm_handle_ = ctx.create_info.create_nvrm_mem_handle(guest_storage, size);
        }
        if (nvrm_handle_ != 0) {
            NVNVK_LOG_INFO("memory pool 0x%llx (+0x%llx bytes): platform memory handle %u for media engines",
                           static_cast<unsigned long long>(guest_storage), static_cast<unsigned long long>(size),
                           nvrm_handle_);
        } else {
            NVNVK_LOG_ERROR("memory pool 0x%llx (+0x%llx bytes): the host cannot create a platform memory handle; media "
                            "engines (video decode) cannot write textures of this pool",
                            static_cast<unsigned long long>(guest_storage), static_cast<unsigned long long>(size));
        }
    }
    return nvrm_handle_;
}

void MemoryPool::ReleaseNvRmHandle() {
    std::scoped_lock lock(nvrm_mutex_);
    if (nvrm_handle_ != 0 && ctx.create_info.free_nvrm_mem_handle) {
        ctx.create_info.free_nvrm_mem_handle(nvrm_handle_);
    }
    nvrm_handle_ = 0;
}

void MemoryPool::Flush(u64 offset, u64 len) {
    if (kind == Kind::Imported && !coherent_ && memory_) {
        const u64 atom = ctx.caps.non_coherent_atom_size;
        const u64 begin = offset & ~(atom - 1);
        const u64 end = std::min(size, (offset + len + atom - 1) & ~(atom - 1));
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = memory_;
        range.offset = begin;
        range.size = end - begin;
        vkFlushMappedMemoryRanges(ctx.device, 1, &range);
    }
    // Mirrored pools are re-uploaded from guest memory when a command reads them; nothing to do here.
}

void MemoryPool::Invalidate(u64 offset, u64 len) {
    if (kind == Kind::Imported && !coherent_ && memory_) {
        const u64 atom = ctx.caps.non_coherent_atom_size;
        const u64 begin = offset & ~(atom - 1);
        const u64 end = std::min(size, (offset + len + atom - 1) & ~(atom - 1));
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = memory_;
        range.offset = begin;
        range.size = end - begin;
        vkInvalidateMappedMemoryRanges(ctx.device, 1, &range);
    } else if (kind == Kind::Mirrored) {
        if (gpu_written.exchange(false)) {
            ReadbackToGuest(offset, len);
        }
    }
}

void MemoryPool::RecordUpload(VkCommandBuffer cmd, u64 offset, u64 len) {
    if (kind != Kind::Mirrored || !host_ptr) {
        return;
    }
    if (len == 0 || offset + len > size) {
        len = size - offset;
    }
    std::memcpy(static_cast<u8*>(staging_.mapped) + offset, host_ptr + offset, len);
    vmaFlushAllocation(ctx.allocator, staging_.allocation, offset, len);
    VkBufferCopy region{offset, offset, len};
    vkCmdCopyBuffer(cmd, staging_.buffer, buffer, 1, &region);
}

void MemoryPool::ReadbackToGuest(u64 offset, u64 len) {
    if (kind != Kind::Mirrored || !host_ptr) {
        return;
    }
    if (len == 0 || offset + len > size) {
        len = size - offset;
    }
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        FullMemoryBarrier(cmd);
        VkBufferCopy region{offset, offset, len};
        vkCmdCopyBuffer(cmd, buffer, staging_.buffer, 1, &region);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        NoteBarrier(dep);
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    vmaInvalidateAllocation(ctx.allocator, staging_.allocation, offset, len);
    std::memcpy(host_ptr + offset, static_cast<u8*>(staging_.mapped) + offset, len);
}

} // namespace NvnVk
