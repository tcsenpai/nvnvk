// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Small Vulkan helpers of the texture module: buffers with a device address (staging / scratch / tests) and imported
// host memory.

#pragma once

#include "nvn_vk_context.h"

namespace NvnVk::Tex {

inline constexpr VkBufferUsageFlags kScratchUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                     VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

/// A buffer with a device address. Destroy() is immediate; use Context::DeferDestroy for in-flight buffers.
struct DeviceBuffer {
    VkBuffer buffer{};
    void* allocation{};     ///< VmaAllocation (null for imported memory)
    VkDeviceMemory memory{}; ///< imported memory
    VkDeviceAddress address{};
    u64 size{};
    void* mapped{};          ///< host pointer when host visible

    /// host_visible: CPU writable (sequential write) mapped memory; otherwise device local.
    static bool Create(Context& ctx, u64 size, bool host_visible, DeviceBuffer& out,
                       VkBufferUsageFlags usage = kScratchUsage);
    /// Imports host memory (page aligned) as a buffer; the memory must stay valid while the buffer lives.
    static bool Import(Context& ctx, void* host_ptr, u64 size, DeviceBuffer& out,
                       VkBufferUsageFlags usage = kScratchUsage);
    void Destroy(Context& ctx);
};

/// Buffer -> shader read/write barrier helpers (all-purpose, compute <-> transfer).
void BarrierComputeToCompute(VkCommandBuffer cmd);
void BarrierComputeToTransfer(VkCommandBuffer cmd);
void BarrierTransferToCompute(VkCommandBuffer cmd);
void BarrierHostToDevice(VkCommandBuffer cmd);

/// Image barrier for one subresource range.
void ImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, u32 base_mip, u32 mips, u32 base_layer,
                  u32 layers, VkImageLayout old_layout, VkImageLayout new_layout, VkPipelineStageFlags2 src_stage,
                  VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

} // namespace NvnVk::Tex
