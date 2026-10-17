// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/program_device.h"

#include "nvn_vk_firstuse.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace NvnVk::Shaders {

namespace {

constexpr u64 kRingSize = 64ull << 20;
constexpr u64 kConstantsChunk = 4ull << 20;
constexpr u64 kConstantsAlign = 256;
constexpr u64 kZeroBufferSize = 64 * 1024;

template <typename F>
bool Load(VkDevice device, F& fn, const char* name) {
    fn = reinterpret_cast<F>(vkGetDeviceProcAddr(device, name));
    if (!fn) {
        NVNVK_LOG_ERROR("program backend: %s is not available on the device", name);
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------
// DescriptorRing
// ---------------------------------------------------------------------------------------------------------
DescriptorRing::Alloc DescriptorRing::Allocate(u64 size, u64 retire_value) {
    std::scoped_lock lock{mutex_};
    size = (size + alignment_ - 1) / alignment_ * alignment_;
    if (size > buffer_.size) {
        NVNVK_LOG_ERROR("descriptor ring: allocation of %llu bytes exceeds the ring", static_cast<unsigned long long>(size));
        return {};
    }
    if (head_ + size > buffer_.size) {
        head_ = 0; // wrap
        ++wraps_;
    }
    // Everything overlapping [head_, head_ + size) must have been consumed by the GPU.
    const u64 begin = head_, end = head_ + size;
    u64 wait_value = 0;
    // Segments are in allocation order and the head only moves forward (or wraps to 0), so what [begin, end) overlaps are the oldest
    // segments: a prefix of the queue. Stop at the first one that does not overlap (a full scan per allocation cost ~7 % of the replay).
    while (!inflight_.empty()) {
        const Segment& front = inflight_.front();
        if (!(front.begin < end && begin < front.end)) {
            break;
        }
        wait_value = std::max(wait_value, front.value);
        inflight_.pop_front();
    }
    if (wait_value >= retire_value) {
        // The ring wrapped onto descriptors of the command buffer still being recorded (one submission holding more draws than
        // fit the ring): waiting for its timeline value would wait for work only this thread can submit (a deadlock). The
        // overwritten descriptors belong to draws recorded earlier in the same buffer: they will read the newer data.
        NVNVK_LOG_ERROR("descriptor ring (%llu MiB) wrapped onto descriptors of the submission being recorded (value %llu): one "
                        "submission has more draws than the ring holds; earlier draws of it will read overwritten descriptors",
                        static_cast<unsigned long long>(buffer_.size >> 20), static_cast<unsigned long long>(retire_value));
        ++self_wraps_;
        wait_value = 0;
    }
    if (!ctx_->TimelineReached(wait_value)) {
        ++waits_;
        if (waits_ <= 8 || waits_ % 1000 == 0) {
            NVNVK_LOG_WARN("descriptor ring wrapped onto in-flight data: waiting for timeline value %llu (wait #%llu)",
                           static_cast<unsigned long long>(wait_value), static_cast<unsigned long long>(waits_));
        }
        Watchdog::BlockScope scope{"descriptor ring wrap: waiting for the GPU to consume old descriptors", reinterpret_cast<u64>(this), wait_value};
        FirstUse::Scope fu_ring{FirstUse::kDescRing};
        ctx_->WaitTimelineGuest(wait_value, ~0ull);
    }
    if (!inflight_.empty() && inflight_.back().value == retire_value && inflight_.back().end == begin) {
        inflight_.back().end = end; // extend the segment of the same submission
    } else {
        inflight_.push_back({begin, end, retire_value});
    }
    head_ = end;
    return {buffer_.mapped + begin, begin};
}

std::string DescriptorRing::DiagReport() {
    char buf[640];
    std::unique_lock lock{mutex_, std::try_to_lock};
    if (!lock.owns_lock()) {
        return "descriptor ring: Allocate in progress or stuck (mutex held)\n";
    }
    const u64 oldest = inflight_.empty() ? 0 : inflight_.front().value;
    const u64 newest = inflight_.empty() ? 0 : inflight_.back().value;
    std::snprintf(buf, sizeof(buf),
                  "descriptor ring: capacity %llu MiB, head at %llu (%.1f%%), %zu in-flight segments (timeline values %llu..%llu, GPU "
                  "completed %llu), %llu wraps, %llu wraps that waited for the GPU, %llu wraps onto the submission being recorded\n",
                  static_cast<unsigned long long>(buffer_.size >> 20), static_cast<unsigned long long>(head_),
                  buffer_.size ? 100.0 * static_cast<double>(head_) / static_cast<double>(buffer_.size) : 0.0, inflight_.size(),
                  static_cast<unsigned long long>(oldest), static_cast<unsigned long long>(newest),
                  static_cast<unsigned long long>(ctx_ ? ctx_->CompletedValue() : 0), static_cast<unsigned long long>(wraps_),
                  static_cast<unsigned long long>(waits_), static_cast<unsigned long long>(self_wraps_));
    return buf;
}

// ---------------------------------------------------------------------------------------------------------
// ProgramDevice
// ---------------------------------------------------------------------------------------------------------
std::unique_ptr<ProgramDevice> ProgramDevice::Create(Context& ctx) {
    std::unique_ptr<ProgramDevice> dev{new ProgramDevice(ctx)};
    if (!dev->Init()) {
        return nullptr;
    }
    return dev;
}

MappedBuffer ProgramDevice::CreateMappedBuffer(u64 size, VkBufferUsageFlags usage, bool prefer_device_local, bool prefer_cached) {
    MappedBuffer b;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (vkCreateBuffer(ctx.device, &bi, nullptr, &b.buffer) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("program backend: vkCreateBuffer(%llu) failed", static_cast<unsigned long long>(size));
        return {};
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, b.buffer, &req);
    const VkMemoryPropertyFlags host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    u32 type = ~0u;
    if (prefer_device_local) {
        type = ctx.FindMemoryType(req.memoryTypeBits, host_flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (type == ~0u) {
        type = ctx.FindMemoryType(req.memoryTypeBits, host_flags, prefer_cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0);
    }
    if (type == ~0u) {
        NVNVK_LOG_ERROR("program backend: no host-visible coherent memory type");
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
        return {};
    }
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    void* mapped = nullptr;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &b.memory) != VK_SUCCESS ||
        vkBindBufferMemory(ctx.device, b.buffer, b.memory, 0) != VK_SUCCESS ||
        vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("program backend: allocating %llu bytes of host-visible memory failed",
                        static_cast<unsigned long long>(size));
        if (b.memory) {
            vkFreeMemory(ctx.device, b.memory, nullptr);
        }
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
        return {};
    }
    b.mapped = static_cast<u8*>(mapped);
    b.size = size;
    VkBufferDeviceAddressInfo di{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    di.buffer = b.buffer;
    b.address = vkGetBufferDeviceAddress(ctx.device, &di);
    return b;
}

void ProgramDevice::DestroyMappedBuffer(MappedBuffer& b) {
    if (b.buffer) {
        vkDestroyBuffer(ctx.device, b.buffer, nullptr);
    }
    if (b.memory) {
        vkFreeMemory(ctx.device, b.memory, nullptr);
    }
    b = {};
}

bool ProgramDevice::Init() {
    if (!MakeShaderHostInfo(ctx, host)) {
        return false;
    }
    VkDevice d = ctx.device;
    bool ok = true;
    ok &= Load(d, fns.GetDescriptor, "vkGetDescriptorEXT");
    ok &= Load(d, fns.GetDescriptorSetLayoutSize, "vkGetDescriptorSetLayoutSizeEXT");
    ok &= Load(d, fns.GetDescriptorSetLayoutBindingOffset, "vkGetDescriptorSetLayoutBindingOffsetEXT");
    ok &= Load(d, fns.CmdBindDescriptorBuffers, "vkCmdBindDescriptorBuffersEXT");
    ok &= Load(d, fns.CmdSetDescriptorBufferOffsets, "vkCmdSetDescriptorBufferOffsetsEXT");
    ok &= Load(d, fns.CreateShaders, "vkCreateShadersEXT");
    ok &= Load(d, fns.DestroyShader, "vkDestroyShaderEXT");
    ok &= Load(d, fns.GetShaderBinaryData, "vkGetShaderBinaryDataEXT");
    ok &= Load(d, fns.CmdBindShaders, "vkCmdBindShadersEXT");
    ok &= Load(d, fns.CmdSetVertexInput, "vkCmdSetVertexInputEXT");
    ok &= Load(d, fns.CmdSetPolygonMode, "vkCmdSetPolygonModeEXT");
    ok &= Load(d, fns.CmdSetRasterizationSamples, "vkCmdSetRasterizationSamplesEXT");
    ok &= Load(d, fns.CmdSetSampleMask, "vkCmdSetSampleMaskEXT");
    ok &= Load(d, fns.CmdSetAlphaToCoverageEnable, "vkCmdSetAlphaToCoverageEnableEXT");
    ok &= Load(d, fns.CmdSetLogicOpEnable, "vkCmdSetLogicOpEnableEXT");
    ok &= Load(d, fns.CmdSetDepthClampEnable, "vkCmdSetDepthClampEnableEXT");
    ok &= Load(d, fns.CmdSetColorBlendEnable, "vkCmdSetColorBlendEnableEXT");
    ok &= Load(d, fns.CmdSetColorBlendEquation, "vkCmdSetColorBlendEquationEXT");
    ok &= Load(d, fns.CmdSetColorWriteMask, "vkCmdSetColorWriteMaskEXT");
    // Optional state: setting (and, with shader objects, *having to set*) a dynamic state depends on the enabled feature, not on the
    // entry point being resolvable (vkGetDeviceProcAddr returns pointers for extensions that are not enabled).
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feats.pNext = &eds3;
    vkGetPhysicalDeviceFeatures2(ctx.physical_device, &feats);
    auto optional = [&](auto& fn, const char* name, bool feature) {
        if (feature) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(d, name));
        }
    };
    optional(fns.CmdSetAlphaToOneEnable, "vkCmdSetAlphaToOneEnableEXT", eds3.extendedDynamicState3AlphaToOneEnable && feats.features.alphaToOne);
    optional(fns.CmdSetDepthClipEnable, "vkCmdSetDepthClipEnableEXT", eds3.extendedDynamicState3DepthClipEnable);
    optional(fns.CmdSetTessellationDomainOrigin, "vkCmdSetTessellationDomainOriginEXT", eds3.extendedDynamicState3TessellationDomainOrigin);
    optional(fns.CmdSetDepthClipNegativeOneToOne, "vkCmdSetDepthClipNegativeOneToOneEXT", false); // VK_EXT_depth_clip_control is not enabled
    optional(fns.CmdSetLogicOp, "vkCmdSetLogicOpEXT", true);
    optional(fns.CmdSetPatchControlPoints, "vkCmdSetPatchControlPointsEXT", true);
    if (!ok) {
        return false;
    }
    if (host.max_bound_descriptor_sets < kGraphicsStageSlotCount) {
        NVNVK_LOG_ERROR("program backend: maxBoundDescriptorSets %u < %u", host.max_bound_descriptor_sets,
                        kGraphicsStageSlotCount);
        return false;
    }

    // universal set layout
    std::array<VkDescriptorSetLayoutBinding, kNumBindings> bindings{};
    for (u32 i = 0; i < kNumBindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
        if (i < kSsboBase) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        } else if (i < kTexBase) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        } else if (i < kImgBase) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        } else if (i < kGlobalUboBase) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        } else if (i < kImgTexBase) {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; // compute uniform buffers read with global loads
        } else {
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; // texture instructions on image handles
        }
    }
    VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    lci.bindingCount = kNumBindings;
    lci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(d, &lci, nullptr, &set_layout) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("program backend: vkCreateDescriptorSetLayout failed");
        return false;
    }
    VkDeviceSize size = 0;
    fns.GetDescriptorSetLayoutSize(d, set_layout, &size);
    const u64 align = std::max<u64>(host.descriptor_buffer_offset_alignment, 1);
    set_size = (size + align - 1) / align * align;
    for (u32 i = 0; i < kNumBindings; ++i) {
        VkDeviceSize off = 0;
        fns.GetDescriptorSetLayoutBindingOffset(d, set_layout, i, &off);
        binding_offset[i] = off;
    }
    set_layouts.fill(set_layout);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.flags = 0;
    plci.setLayoutCount = kGraphicsStageSlotCount;
    plci.pSetLayouts = set_layouts.data();
    if (vkCreatePipelineLayout(d, &plci, nullptr, &pipeline_layout) != VK_SUCCESS) {
        NVNVK_LOG_ERROR("program backend: vkCreatePipelineLayout failed");
        return false;
    }

    // descriptor ring
    ring.ctx_ = &ctx;
    ring.alignment_ = std::max<u64>(set_size, 256);
    // NVNVK_DESC_RING=sys keeps the ring in cached system memory instead of the BAR (write-combined VRAM): replay A/B experiment
    const char* ring_env = ::NvnVk::GetEnv("NVNVK_DESC_RING");
    const bool ring_sys = ring_env && std::string_view(ring_env) == "sys";
    ring.buffer_ = CreateMappedBuffer(kRingSize, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT, !ring_sys, ring_sys);
    if (!ring.buffer_.buffer) {
        return false;
    }
    zero_buffer = CreateMappedBuffer(kZeroBufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    if (!zero_buffer.buffer) {
        return false;
    }
    std::memset(zero_buffer.mapped, 0, zero_buffer.size);
    sink_buffer = CreateMappedBuffer(kZeroBufferSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false);
    if (!sink_buffer.buffer) {
        return false;
    }
    NVNVK_LOG_INFO("program backend: %s; stage descriptor set %llu bytes (%u bindings), descriptor ring %llu MiB",
                   host.summary.c_str(), static_cast<unsigned long long>(set_size), kNumBindings,
                   static_cast<unsigned long long>(kRingSize >> 20));
    return true;
}

ProgramDevice::~ProgramDevice() {
    ctx.WaitIdle();
    for (auto& [key, f] : fallback_images) {
        vkDestroyImageView(ctx.device, f.view, nullptr);
        vkDestroyImage(ctx.device, f.image, nullptr);
        vkFreeMemory(ctx.device, f.memory, nullptr);
    }
    if (fallback_sampler) {
        vkDestroySampler(ctx.device, fallback_sampler, nullptr);
    }
    if (fallback_compare_sampler) {
        vkDestroySampler(ctx.device, fallback_compare_sampler, nullptr);
    }
    for (auto& c : constants_) {
        DestroyMappedBuffer(c);
    }
    DestroyMappedBuffer(ring.buffer_);
    DestroyMappedBuffer(zero_buffer);
    DestroyMappedBuffer(sink_buffer);
    if (pipeline_layout) {
        vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
    }
    if (set_layout) {
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    }
}

u64 ProgramDevice::AllocateConstants(std::span<const u8> bytes) {
    std::scoped_lock lock{constants_mutex_};
    const u64 size = (std::max<u64>(bytes.size(), 16) + kConstantsAlign - 1) / kConstantsAlign * kConstantsAlign;
    if (size > kConstantsChunk) {
        NVNVK_LOG_ERROR("program backend: constant buffer of %zu bytes is too large", bytes.size());
        return 0;
    }
    if (constants_.empty() || constants_used_ + size > kConstantsChunk) {
        MappedBuffer chunk = CreateMappedBuffer(kConstantsChunk, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
        if (!chunk.buffer) {
            return 0;
        }
        constants_.push_back(chunk);
        constants_used_ = 0;
    }
    MappedBuffer& chunk = constants_.back();
    u8* dst = chunk.mapped + constants_used_;
    std::memset(dst, 0, size);
    std::memcpy(dst, bytes.data(), bytes.size());
    const u64 address = chunk.address + constants_used_;
    constants_used_ += size;
    return address;
}

VkShaderEXT ProgramDevice::CreateShader(StageSlot stage, bool binary, std::span<const u8> code, bool* incompatible) {
    if (incompatible) {
        *incompatible = false;
    }
    VkShaderCreateInfoEXT ci{VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT};
    ci.flags = 0;
    switch (stage) {
    case StageSlot::Vertex:
        ci.stage = VK_SHADER_STAGE_VERTEX_BIT;
        ci.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        break;
    case StageSlot::TessControl:
        ci.stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        ci.nextStage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        break;
    case StageSlot::TessEval:
        ci.stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        ci.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
        break;
    case StageSlot::Geometry:
        ci.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        ci.nextStage = VK_SHADER_STAGE_FRAGMENT_BIT;
        break;
    case StageSlot::Fragment:
        ci.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        break;
    case StageSlot::Compute:
        ci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        break;
    }
    ci.codeType = binary ? VK_SHADER_CODE_TYPE_BINARY_EXT : VK_SHADER_CODE_TYPE_SPIRV_EXT;
    ci.codeSize = code.size();
    ci.pCode = code.data();
    ci.pName = "main";
    ci.setLayoutCount = kGraphicsStageSlotCount;
    ci.pSetLayouts = set_layouts.data();
    VkShaderEXT shader{};
    const VkResult r = fns.CreateShaders(ctx.device, 1, &ci, nullptr, &shader);
    if (r == VK_INCOMPATIBLE_SHADER_BINARY_EXT && binary) {
        if (incompatible) {
            *incompatible = true;
        }
        return VK_NULL_HANDLE;
    }
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("program backend: vkCreateShadersEXT (%s, %s) failed: %s", StageName(stage),
                        binary ? "binary" : "SPIR-V", VkResultName(r));
        return VK_NULL_HANDLE;
    }
    return shader;
}

bool ProgramDevice::GetShaderBinary(VkShaderEXT shader, std::vector<u8>& out) {
    size_t size = 0;
    if (fns.GetShaderBinaryData(ctx.device, shader, &size, nullptr) != VK_SUCCESS || size == 0) {
        return false;
    }
    out.resize(size);
    if (fns.GetShaderBinaryData(ctx.device, shader, &size, out.data()) != VK_SUCCESS) {
        return false;
    }
    out.resize(size);
    return true;
}

void ProgramDevice::DestroyShader(VkShaderEXT shader) {
    if (shader) {
        fns.DestroyShader(ctx.device, shader, nullptr);
    }
}

} // namespace NvnVk::Shaders
