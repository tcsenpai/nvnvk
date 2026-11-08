// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/vk_util.h"
#include "nvn_vk_barrier_stats.h"

#include <vk_mem_alloc.h>

namespace NvnVk::Tex {

bool DeviceBuffer::Create(Context& ctx, u64 size, bool host_visible, DeviceBuffer& out, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    if (host_visible) {
        ai.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        // Callers write through `mapped` without flushing. Desktop drivers expose only coherent host-visible types, but Adreno also
        // has a cached NON-coherent one (DEVICE_LOCAL|HOST_VISIBLE|HOST_CACHED), which VMA would otherwise pick first.
        ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    } else {
        ai.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        ai.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }
    VmaAllocation alloc{};
    VmaAllocationInfo info{};
    if (vmaCreateBuffer(ctx.allocator, &bi, &ai, &out.buffer, &alloc, &info) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("DeviceBuffer: allocation of %llu bytes failed", static_cast<unsigned long long>(size));
        out = {};
        return false;
    }
    out.allocation = alloc;
    out.size = size;
    out.mapped = info.pMappedData;
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = out.buffer;
    out.address = vkGetBufferDeviceAddress(ctx.device, &dai);
    return true;
}

bool DeviceBuffer::Import(Context& ctx, void* host_ptr, u64 size, DeviceBuffer& out, VkBufferUsageFlags usage) {
    if (!ctx.fns.GetMemoryHostPointerProperties) {
        // Zero-copy aliasing is impossible without the extension, so this cannot fall back by itself. The library's pools do not
        // come here (MemoryPool::Init imports on its own and mirrors without the extension); the test helper tt::HostMem uses a
        // host-visible buffer instead.
        NVNVK_LOG_ERROR("DeviceBuffer::Import: VK_EXT_external_memory_host is not available");
        return false;
    }
    VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext = &ext;
    bi.size = size;
    bi.usage = usage;
    DeviceBuffer b;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &b.buffer) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, b.buffer, &req);
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (ctx.fns.GetMemoryHostPointerProperties(ctx.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                               host_ptr, &hp) != VK_SUCCESS) {
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
        return false;
    }
    const u32 type = ctx.FindMemoryType(req.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == ~0u) {
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
        return false;
    }
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = host_ptr;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.pNext = &import;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &b.memory) != VK_SUCCESS) {
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
        return false;
    }
    vkBindBufferMemory(ctx.device, b.buffer, b.memory, 0);
    VkBufferDeviceAddressInfo dai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    dai.buffer = b.buffer;
    b.address = vkGetBufferDeviceAddress(ctx.device, &dai);
    b.size = size;
    b.mapped = host_ptr;
    out = b;
    return true;
}

void DeviceBuffer::Destroy(Context& ctx) {
    if (allocation) {
        vmaDestroyBuffer(ctx.allocator, buffer, static_cast<VmaAllocation>(allocation));
    } else if (buffer) {
        vkDestroyBuffer(ctx.device, buffer, nullptr);
        if (memory) {
            vkFreeMemory(ctx.device, memory, nullptr);
        }
    }
    *this = {};
}

namespace {
void MemBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds,
                VkAccessFlags2 da) {
    VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    b.srcStageMask = ss;
    b.srcAccessMask = sa;
    b.dstStageMask = ds;
    b.dstAccessMask = da;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &b;
    NoteBarrier(d);
    vkCmdPipelineBarrier2(cmd, &d);
}
} // namespace

void BarrierComputeToCompute(VkCommandBuffer cmd) {
    MemBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}
void BarrierComputeToTransfer(VkCommandBuffer cmd) {
    MemBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}
void BarrierTransferToCompute(VkCommandBuffer cmd) {
    MemBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}
void BarrierHostToDevice(VkCommandBuffer cmd) {
    MemBarrier(cmd, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, u32 base_mip, u32 mips, u32 base_layer,
                  u32 layers, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 src_stage,
                  VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = old_layout;
    b.newLayout = new_layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, base_mip, mips, base_layer, layers};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1;
    d.pImageMemoryBarriers = &b;
    NoteBarrier(d);
    vkCmdPipelineBarrier2(cmd, &d);
}

} // namespace NvnVk::Tex
