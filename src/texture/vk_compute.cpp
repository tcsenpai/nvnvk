// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/vk_compute.h"

#include <algorithm>
#include <atomic>
#include <map>

namespace NvnVk::Tex {

namespace {
constexpr u32 kSetsPerPool = 128;
}

std::unique_ptr<ComputeKernel> ComputeKernel::Create(Context& ctx, const Desc& desc) {
    std::unique_ptr<ComputeKernel> k(new ComputeKernel(ctx));
    k->name_ = desc.name;
    k->types_ = desc.bindings;

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = desc.spirv_words * 4;
    smci.pCode = desc.spirv;
    if (vkCreateShaderModule(ctx.device, &smci, nullptr, &k->module_) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("ComputeKernel %s: vkCreateShaderModule failed", desc.name);
        return nullptr;
    }
    std::vector<VkDescriptorSetLayoutBinding> lb(desc.bindings.size());
    for (u32 i = 0; i < lb.size(); ++i) {
        lb[i] = {i, desc.bindings[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = static_cast<u32>(lb.size());
    dlci.pBindings = lb.data();
    if (vkCreateDescriptorSetLayout(ctx.device, &dlci, nullptr, &k->set_layout_) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("ComputeKernel %s: descriptor set layout failed", desc.name);
        return nullptr;
    }
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, desc.push_constant_bytes};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &k->set_layout_;
    plci.pushConstantRangeCount = desc.push_constant_bytes ? 1 : 0;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &k->layout_) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("ComputeKernel %s: pipeline layout failed", desc.name);
        return nullptr;
    }
    VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                 k->module_, "main", nullptr};
    pci.layout = k->layout_;
    if (vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pci, nullptr, &k->pipeline_) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("ComputeKernel %s: vkCreateComputePipelines failed", desc.name);
        return nullptr;
    }
    return k;
}

ComputeKernel::~ComputeKernel() {
    if (pipeline_) vkDestroyPipeline(ctx_.device, pipeline_, nullptr);
    if (layout_) vkDestroyPipelineLayout(ctx_.device, layout_, nullptr);
    if (set_layout_) vkDestroyDescriptorSetLayout(ctx_.device, set_layout_, nullptr);
    if (module_) vkDestroyShaderModule(ctx_.device, module_, nullptr);
    for (VkDescriptorPool p : pools_) {
        vkDestroyDescriptorPool(ctx_.device, p, nullptr);
    }
}

bool ComputeKernel::AllocateSet(VkDescriptorSet& set, std::size_t& pool_index) {
    std::scoped_lock lock{mutex_};
    for (std::size_t attempt = 0; attempt < 2; ++attempt) {
        for (std::size_t i = 0; i < pools_.size(); ++i) {
            const std::size_t p = (pool_cursor_ + i) % pools_.size();
            if (pool_used_[p] >= kSetsPerPool) {
                continue;
            }
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            ai.descriptorPool = pools_[p];
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &set_layout_;
            if (vkAllocateDescriptorSets(ctx_.device, &ai, &set) == VK_SUCCESS) {
                ++pool_used_[p];
                pool_cursor_ = p;
                pool_index = p;
                return true;
            }
        }
        std::map<VkDescriptorType, u32> counts;
        for (VkDescriptorType t : types_) {
            counts[t] += kSetsPerPool;
        }
        std::vector<VkDescriptorPoolSize> sizes;
        for (auto [t, c] : counts) {
            sizes.push_back({t, c});
        }
        VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pci.maxSets = kSetsPerPool;
        pci.poolSizeCount = static_cast<u32>(sizes.size());
        pci.pPoolSizes = sizes.data();
        VkDescriptorPool pool{};
        if (vkCreateDescriptorPool(ctx_.device, &pci, nullptr, &pool) != VK_SUCCESS) {
            NVNVK_LOG_ERROR("ComputeKernel %s: descriptor pool creation failed", name_.c_str());
            return false;
        }
        pools_.push_back(pool);
        pool_used_.push_back(0);
    }
    NVNVK_LOG_ERROR("ComputeKernel %s: descriptor allocation failed", name_.c_str());
    return false;
}

ResourceScope::~ResourceScope() {
    if (!cleanups_.empty()) {
        NVNVK_LOG_ERROR("ResourceScope destroyed with %zu pending cleanups (Release() after submit missing); running them now",
                        cleanups_.size());
        for (auto& f : cleanups_) f();
    }
}

void ResourceScope::Release(Context& ctx) {
    if (cleanups_.empty()) {
        return;
    }
    ctx.DeferDestroy([fns = std::move(cleanups_)]() {
        for (auto& f : fns) f();
    });
    cleanups_.clear();
}

void ResourceScope::Absorb(ResourceScope& other) {
    for (auto& f : other.cleanups_) cleanups_.push_back(std::move(f));
    other.cleanups_.clear();
}

namespace {
std::atomic<u64> g_record_epoch{0};
} // namespace

u64 ComputeKernel::RecordEpoch() {
    return g_record_epoch.load(std::memory_order_relaxed);
}

void ComputeKernel::Record(VkCommandBuffer cmd, ResourceScope& scope, const void* push, u32 push_bytes,
                           std::span<const Binding> bindings, u32 gx, u32 gy, u32 gz) {
    if (bindings.size() != types_.size()) {
        NVNVK_LOG_ERROR("ComputeKernel %s: %zu bindings given, %zu expected", name_.c_str(), bindings.size(),
                        types_.size());
        return;
    }
    VkDescriptorSet set{};
    std::size_t pool_index = 0;
    if (!types_.empty() && !AllocateSet(set, pool_index)) {
        return;
    }
    if (set) {
        std::vector<VkWriteDescriptorSet> writes(types_.size());
        std::vector<VkDescriptorBufferInfo> binfo(types_.size());
        std::vector<VkDescriptorImageInfo> iinfo(types_.size());
        for (u32 i = 0; i < types_.size(); ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = types_[i];
            const bool is_buffer = types_[i] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                   types_[i] == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if (is_buffer) {
                binfo[i] = {bindings[i].buffer, bindings[i].offset, bindings[i].range};
                writes[i].pBufferInfo = &binfo[i];
            } else {
                iinfo[i] = {VK_NULL_HANDLE, bindings[i].view, bindings[i].layout};
                writes[i].pImageInfo = &iinfo[i];
            }
        }
        vkUpdateDescriptorSets(ctx_.device, static_cast<u32>(writes.size()), writes.data(), 0, nullptr);
        scope.Add([this, set, pool_index]() {
            std::scoped_lock lock{mutex_};
            vkFreeDescriptorSets(ctx_.device, pools_[pool_index], 1, &set);
            --pool_used_[pool_index];
        });
    }
    g_record_epoch.fetch_add(1, std::memory_order_relaxed);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    if (set) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    }
    if (push_bytes) {
        vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
}

} // namespace NvnVk::Tex
