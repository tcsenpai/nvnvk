// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Minimal compute-kernel helper shared by the texture modules: SPIR-V (embedded, see tools/gen_shaders.sh) ->
// VkPipeline with one descriptor set layout (binding i = bindings[i]) and a push-constant block. Buffers are
// normally reached through buffer device addresses passed in push constants (GL_EXT_buffer_reference), images
// through the descriptor set. Descriptor sets are allocated per Record() and freed through Context::DeferDestroy,
// so recording is safe while earlier submissions are still in flight.

#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "nvn_vk_context.h"

namespace NvnVk::Tex {

/// Collects what a recorded command buffer needs alive until the GPU finished it (descriptor sets, staging buffers).
/// Contract: `Release(ctx)` is called AFTER the command buffer was submitted (it defers the cleanups until everything
/// submitted so far completed). Context::DeferDestroy at record time would be wrong: it runs immediately while
/// nothing is in flight, before the recorded commands are submitted.
class ResourceScope {
public:
    ResourceScope() = default;
    ~ResourceScope();
    ResourceScope(const ResourceScope&) = delete;
    ResourceScope& operator=(const ResourceScope&) = delete;
    void Add(std::function<void()> cleanup) { cleanups_.push_back(std::move(cleanup)); }
    [[nodiscard]] bool Empty() const { return cleanups_.empty(); }
    /// Call after vkQueueSubmit of the recorded work.
    void Release(Context& ctx);
    /// Moves the pending cleanups of `other` into this scope.
    void Absorb(ResourceScope& other);

private:
    std::vector<std::function<void()>> cleanups_;
    bool warned_{};
};

class ComputeKernel {
public:
    struct Desc {
        const char* name{"kernel"};
        const u32* spirv{};
        std::size_t spirv_words{};
        std::vector<VkDescriptorType> bindings; ///< binding i of set 0
        u32 push_constant_bytes{};              ///< <= 128
    };
    struct Binding {
        VkBuffer buffer{};
        VkDeviceSize offset{};
        VkDeviceSize range{VK_WHOLE_SIZE};
        VkImageView view{};
        VkImageLayout layout{VK_IMAGE_LAYOUT_GENERAL};
    };

    /// nullptr (after logging) on failure.
    static std::unique_ptr<ComputeKernel> Create(Context& ctx, const Desc& desc);
    /// Destroys the Vulkan objects immediately: the caller guarantees no recorded work uses them any more
    /// (Context::DeferDestroy for in-flight kernels). The kernel must also outlive the deferred descriptor-set
    /// releases of its own Record() calls, i.e. destroy it through Context::DeferDestroy as well.
    ~ComputeKernel();
    ComputeKernel(const ComputeKernel&) = delete;
    ComputeKernel& operator=(const ComputeKernel&) = delete;

    /// Binds the pipeline, the freshly written descriptor set (returned through `scope`) and the push constants, then
    /// dispatches.
    /// `bindings.size()` must equal Desc::bindings.size(). Does NOT record any barrier.
    /// Also bumps RecordEpoch().
    void Record(VkCommandBuffer cmd, ResourceScope& scope, const void* push, u32 push_bytes,
                std::span<const Binding> bindings, u32 gx, u32 gy, u32 gz);

    /// Number of Record() calls so far (any kernel, any command buffer). A kernel binds a compute pipeline (which unbinds the compute
    /// shader object) and a classic descriptor set (which invalidates descriptor buffer offsets, VUID-vkCmdSetDescriptorBufferOffsetsEXT-
    /// pBufferIndices-08065): the draw path compares this epoch to rebind its descriptor buffer and shaders after texture uploads.
    [[nodiscard]] static u64 RecordEpoch();

private:
    explicit ComputeKernel(Context& c) : ctx_(c) {}
    bool AllocateSet(VkDescriptorSet& set, std::size_t& pool_index);

    Context& ctx_;
    std::string name_;
    std::vector<VkDescriptorType> types_;
    VkShaderModule module_{};
    VkDescriptorSetLayout set_layout_{};
    VkPipelineLayout layout_{};
    VkPipeline pipeline_{};
    std::mutex mutex_;
    std::vector<VkDescriptorPool> pools_;
    std::size_t pool_cursor_{};
    std::vector<u32> pool_used_;
};

} // namespace NvnVk::Tex
