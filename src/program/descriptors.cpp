// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>

#include "nvn_vk_replay_opt.h"
#include "program/program_interface.h"

namespace NvnVk::Shaders {

namespace {

constexpr u32 kFallbackBufferRange = 64 * 1024;

u32 FallbackKey(TexType type, bool integer, bool depth, bool ms) {
    return static_cast<u32>(type) | (integer ? 0x10u : 0u) | (depth ? 0x20u : 0u) | (ms ? 0x40u : 0u);
}

bool TypesCompatible(TexType shader, TexType view) {
    if (shader == view) {
        return true;
    }
    // Maxwell "2D rect" is sampled through a 2D view.
    return (shader == TexType::Color2DRect && view == TexType::Color2D) ||
           (shader == TexType::Color2D && view == TexType::Color2DRect);
}

/// Both fallback samplers; fallback_mutex held by the caller.
bool EnsureFallbackSamplers(ProgramDevice& dev) {
    if (dev.fallback_sampler && dev.fallback_compare_sampler) {
        return true;
    }
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (!dev.fallback_sampler && vkCreateSampler(dev.ctx.device, &si, nullptr, &dev.fallback_sampler) != VK_SUCCESS) {
        return false;
    }
    si.compareEnable = VK_TRUE;
    si.compareOp = VK_COMPARE_OP_ALWAYS;
    return vkCreateSampler(dev.ctx.device, &si, nullptr, &dev.fallback_compare_sampler) == VK_SUCCESS;
}

/// 1x1 zero image of `type` for unbound texture slots.
bool GetFallbackView(ProgramDevice& dev, TexType type, bool integer, bool depth, bool ms, VkImageView& view, VkSampler& sampler) {
    std::scoped_lock lock{dev.fallback_mutex};
    Context& ctx = dev.ctx;
    if (!EnsureFallbackSamplers(dev)) {
        return false;
    }
    // depth textures are sampled with a comparison sampler (sampler2DShadow); everything else with a plain one
    sampler = depth ? dev.fallback_compare_sampler : dev.fallback_sampler;
    const u32 key = FallbackKey(type, integer, depth, ms);
    if (auto it = dev.fallback_images.find(key); it != dev.fallback_images.end()) {
        view = it->second.view;
        return true;
    }
    if (type == TexType::Buffer) {
        return false;
    }
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.extent = {1, 1, 1};
    ii.arrayLayers = 1;
    switch (type) {
    case TexType::Color1D: ii.imageType = VK_IMAGE_TYPE_1D; view_type = VK_IMAGE_VIEW_TYPE_1D; break;
    case TexType::ColorArray1D: ii.imageType = VK_IMAGE_TYPE_1D; view_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY; break;
    case TexType::Color2D:
    case TexType::Color2DRect: break;
    case TexType::ColorArray2D: view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; break;
    case TexType::Color3D: ii.imageType = VK_IMAGE_TYPE_3D; view_type = VK_IMAGE_VIEW_TYPE_3D; break;
    case TexType::ColorCube:
        ii.arrayLayers = 6;
        ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        break;
    case TexType::ColorArrayCube:
        ii.arrayLayers = 6;
        ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        break;
    case TexType::Buffer: return false;
    }
    ii.format = depth ? VK_FORMAT_D32_SFLOAT : integer ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_UNORM;
    const VkImageAspectFlags aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    ii.mipLevels = 1;
    ii.samples = ms ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
    if (ms && (type != TexType::Color2D && type != TexType::ColorArray2D && type != TexType::Color2DRect)) {
        return false;
    }
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ProgramDevice::FallbackImage f;
    if (vkCreateImage(ctx.device, &ii, nullptr, &f.image) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(ctx.device, f.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == ~0u || vkAllocateMemory(ctx.device, &ai, nullptr, &f.memory) != VK_SUCCESS ||
        vkBindImageMemory(ctx.device, f.image, f.memory, 0) != VK_SUCCESS) {
        vkDestroyImage(ctx.device, f.image, nullptr);
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = f.image;
    vi.viewType = view_type;
    vi.format = ii.format;
    vi.subresourceRange = {aspect, 0, 1, 0, ii.arrayLayers};
    if (vkCreateImageView(ctx.device, &vi, nullptr, &f.view) != VK_SUCCESS) {
        vkFreeMemory(ctx.device, f.memory, nullptr);
        vkDestroyImage(ctx.device, f.image, nullptr);
        return false;
    }
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = f.image;
        b.subresourceRange = vi.subresourceRange;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
        if (depth) {
            const VkClearDepthStencilValue zero_ds{};
            vkCmdClearDepthStencilImage(cmd, f.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero_ds, 1, &vi.subresourceRange);
        } else {
            const VkClearColorValue zero{};
            vkCmdClearColorImage(cmd, f.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &vi.subresourceRange);
        }
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    dev.fallback_images.emplace(key, f);
    view = f.view;
    return true;
}

void PutUniform(ProgramDevice& dev, u8* set, u32 binding, u64 address, u32 range) {
    VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT};
    ai.address = address;
    ai.range = range;
    VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    gi.data.pUniformBuffer = &ai;
    dev.fns.GetDescriptor(dev.ctx.device, &gi, dev.host.uniform_buffer_descriptor_size, set + dev.binding_offset[binding]);
}

void PutStorage(ProgramDevice& dev, u8* set, u32 binding, u64 address, u32 range) {
    VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT};
    ai.address = address;
    ai.range = range;
    VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gi.data.pStorageBuffer = &ai;
    dev.fns.GetDescriptor(dev.ctx.device, &gi, dev.host.storage_buffer_descriptor_size, set + dev.binding_offset[binding]);
}

void PutCombined(ProgramDevice& dev, u8* set, u32 binding, VkSampler sampler, VkImageView view, VkImageLayout layout) {
    VkDescriptorImageInfo ii{sampler, view, layout};
    VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    gi.data.pCombinedImageSampler = &ii;
    dev.fns.GetDescriptor(dev.ctx.device, &gi, dev.host.combined_image_sampler_descriptor_size,
                          set + dev.binding_offset[binding]);
}

void PutStorageImage(ProgramDevice& dev, u8* set, u32 binding, VkImageView view) {
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorGetInfoEXT gi{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    gi.data.pStorageImage = &ii;
    dev.fns.GetDescriptor(dev.ctx.device, &gi, dev.host.storage_image_descriptor_size, set + dev.binding_offset[binding]);
}

} // namespace

VkSampler FallbackSampler(ProgramDevice& dev) {
    std::scoped_lock lock{dev.fallback_mutex};
    return EnsureFallbackSamplers(dev) ? dev.fallback_sampler : VK_NULL_HANDLE;
}

void FillC0Table(std::span<u8> c0, StageSlot stage, const StageResources& resources) {
    std::fill(c0.begin(), c0.begin() + std::min<std::size_t>(c0.size(), kC0Size), u8{0});
    for (u32 i = 0; i < kNumSsbo; ++i) {
        const BufferRange& r = resources.storage[i];
        if (r.address != 0) {
            WriteC0StorageEntry(c0, stage, i, r.address, r.size);
        }
    }
    if (stage == StageSlot::Compute) {
        for (u32 i = 0; i < kNumUserUbo; ++i) {
            const BufferRange& r = resources.uniform[i];
            if (r.address != 0) {
                WriteC0ComputeUniformEntry(c0, i, r.address, r.size);
            }
        }
    }
}

DescriptorWriteResult WriteStageDescriptors(ProgramDevice& dev, const StageBinding& binding,
                                            const StageResources& res, ResourceResolver& resolver, u8* set) {
    DescriptorWriteResult out;
    const StageInterface& iface = *binding.iface;
    const u32 max_ubo = std::min<u32>(dev.host.max_uniform_buffer_range, 65536);

    for (const auto& ubo : iface.ubos) {
        u64 address = 0;
        u32 range = 0;
        const u32 declared = std::max<u32>(ubo.declared_size, 16);
        if (ubo.cbuf == 0) {
            address = res.c0_address;
            range = std::min(res.c0_size, max_ubo);
        } else if (ubo.cbuf == 1) {
            address = binding.constants_address;
            // constants live in 256-byte slots (ProgramDevice::AllocateConstants)
            range = std::max<u32>((binding.constants_size + 255) & ~255u, 256);
        } else if (ubo.cbuf >= kUserUboCbufBase && ubo.cbuf - kUserUboCbufBase < kNumUserUbo) {
            const BufferRange& r = res.uniform[ubo.cbuf - kUserUboCbufBase];
            address = r.address;
            if (address != 0) {
                const u32 readable = std::max(r.readable, r.size);
                if (dev.ctx.caps.robust_buffer_access2) {
                    // Out-of-range reads return 0 (robustBufferAccess2), as on Maxwell: bind exactly what NVN bound.
                    range = std::min((r.size + 15) & ~15u, readable);
                } else {
                    range = std::min(std::max(r.size, declared), readable);
                }
                if (ubo.declared_size >= 65536) {
                    // a dynamic offset: the shader may read anything up to 64 KiB (counter only; the read may stay inside the bound size)
                    if (r.size < declared) {
                        out.AddProblem(Problems::Kind::UboSmallerThanDeclared, ubo.cbuf, r.size, declared);
                    }
                } else {
                    // every read has an immediate offset: the exact end is known (static_end), or for an interface from an older cache
                    // record only up to the 16-byte rounding of declared_size (then only a certain overread is reported)
                    const u32 end = ubo.static_end != 0 ? ubo.static_end : (declared > 15 ? declared - 15 : 1);
                    if (r.size < end) {
                        out.AddProblem(Problems::Kind::UboStaticOverread, ubo.cbuf, r.size, ubo.static_end != 0 ? ubo.static_end : declared);
                    }
                }
            }
        }
        if (address == 0 || range == 0) {
            if (ubo.cbuf != 1 || iface.c1_bytes != 0) {
                out.AddProblem(Problems::Kind::UboUnbound, ubo.cbuf);
                ++out.fallbacks;
            }
            address = dev.zero_buffer.address;
            range = std::min(max_ubo, kFallbackBufferRange);
        }
        range = std::min(range, max_ubo);
        PutUniform(dev, set, kUboBase + ubo.cbuf, address, range);
        ++out.writes;
    }

    for (const auto& ssbo : iface.ssbos) {
        if (ssbo.source == StageInterface::Ssbo::Source::Uniform) {
            // compute: NVN uniform buffer binding `slot` read with global loads (read-only): a storage buffer descriptor over the
            // uniform buffer's memory, bound like a uniform buffer (exact NVN size rounded to 16 within the readable bytes)
            const BufferRange& r = res.uniform[ssbo.slot];
            u64 address = r.address;
            u32 range = std::min((r.size + 15) & ~15u, std::max(r.readable, r.size));
            if (address == 0 || range == 0) {
                out.AddProblem(Problems::Kind::UboUnbound, kUserUboCbufBase + ssbo.slot);
                ++out.fallbacks;
                address = dev.zero_buffer.address;
                range = kFallbackBufferRange;
            }
            PutStorage(dev, set, ssbo.Binding(), address, range);
            ++out.writes;
            continue;
        }
        const BufferRange& r = res.storage[ssbo.slot];
        u64 address = r.address;
        u32 range = r.size;
        if (address == 0 || range == 0) {
            out.AddProblem(Problems::Kind::SsboUnbound, ssbo.slot);
            ++out.fallbacks;
            address = dev.sink_buffer.address; // writable scratch, never aliases real data
            range = kFallbackBufferRange;
        }
        PutStorage(dev, set, ssbo.Binding(), address, range);
        ++out.writes;
    }

    for (const auto& tex : iface.textures) {
        ResolvedTexture rt;
        const u32 handle = TextureHandleOf(tex, res);
        bool ok = handle != 0 && resolver.TextureAs(binding.stage, handle, tex.type, rt) && rt.view && rt.sampler;
        bool mismatch = false;
        if (ok && !TypesCompatible(tex.type, rt.type)) {
            out.AddProblem(Problems::Kind::TextureTypeMismatch, tex.slot, static_cast<u32>(tex.type), static_cast<u32>(rt.type));
            ok = false;
            mismatch = true;
        }
        if (ok && tex.from_image_table) {
            // the image of an image slot (storage image layout, no sampler of its own: queries and texel fetches only)
            rt.layout = VK_IMAGE_LAYOUT_GENERAL;
            rt.sampler = FallbackSampler(dev);
            ok = rt.sampler != VK_NULL_HANDLE;
        }
        if (!ok) {
            if (!mismatch) {
                // handle 0 = NVN's reserved texture/sampler id 0: the game binds "nothing"; any other handle that resolves to no live texture
                // (pool entry never registered, finalized texture) is a real problem
                if (handle == 0) {
                    out.AddProblem(Problems::Kind::TextureZeroHandle, tex.slot);
                } else {
                    out.AddProblem(Problems::Kind::TextureUnbound, tex.slot, handle);
                }
            }
            VkImageView view{};
            VkSampler sampler{};
            if (!GetFallbackView(dev, tex.type, tex.is_integer, tex.is_depth, tex.is_multisample, view, sampler)) {
                out.AddProblem(Problems::Kind::TextureNoFallback, tex.slot, 0, static_cast<u32>(tex.type));
                out.ok = false;
                continue;
            }
            rt.view = view;
            rt.sampler = sampler;
            rt.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            ++out.fallbacks;
        }
        PutCombined(dev, set, tex.Binding(), rt.sampler, rt.view, rt.layout);
        ++out.writes;
    }

    for (const auto& img : iface.images) {
        VkImageView view{};
        const u32 handle = res.image_handle[img.slot];
        if (handle == 0 || !resolver.Image(binding.stage, handle, view) || !view) {
            out.AddProblem(Problems::Kind::ImageUnbound, img.slot);
            out.ok = false;
            continue;
        }
        PutStorageImage(dev, set, kImgBase + img.slot, view);
        ++out.writes;
    }
    return out;
}

DescriptorWriteResult EmitStageDescriptors(ProgramDevice& dev, VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                                           const StageBinding& binding, const StageResources& resources,
                                           ResourceResolver& resolver, u64 retire_value) {
    const DescriptorRing::Alloc a = dev.ring.Allocate(dev.set_size, retire_value);
    if (!a.cpu) {
        DescriptorWriteResult r;
        r.ok = false;
        r.AddProblem(Problems::Kind::DescriptorRingFull, 0);
        return r;
    }
    DescriptorWriteResult r;
    constexpr u64 kScratchBytes = 4096;
    if (ReplayOptOn(kOptDescStage) && dev.set_size <= kScratchBytes && dev.ring.StagedCopyOk()) {
        // The ring lives in write-combining (BAR) memory: the driver's descriptor writes are small scattered stores that leave partial
        // lines in the WC buffers, and the next locked instruction (the following mutex / reference count) stalls until they drain.
        // Build the set in cached memory and move it with full-line stores.
        alignas(64) static thread_local u8 scratch[kScratchBytes];
        std::memset(scratch, 0, dev.set_size);
        r = WriteStageDescriptors(dev, binding, resources, resolver, scratch);
        std::memcpy(a.cpu, scratch, dev.set_size);
    } else {
        r = WriteStageDescriptors(dev, binding, resources, resolver, a.cpu);
    }
    r.ring_offset = a.offset;
    SetStageDescriptorOffset(dev, cmd, bind_point, binding.stage, a.offset);
    return r;
}

void SetStageDescriptorOffset(ProgramDevice& dev, VkCommandBuffer cmd, VkPipelineBindPoint bind_point, StageSlot stage, u64 ring_offset) {
    const u32 set = stage == StageSlot::Compute ? 0u : static_cast<u32>(stage);
    const u32 buffer_index = 0;
    const VkDeviceSize offset = ring_offset;
    dev.fns.CmdSetDescriptorBufferOffsets(cmd, bind_point, dev.pipeline_layout, set, 1, &buffer_index, &offset);
}

void BindDescriptorBuffer(ProgramDevice& dev, VkCommandBuffer cmd) {
    VkDescriptorBufferBindingInfoEXT bi{VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT};
    bi.address = dev.ring.Address();
    bi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
    dev.fns.CmdBindDescriptorBuffers(cmd, 1, &bi);
}

void BindProgramShaders(ProgramDevice& dev, VkCommandBuffer cmd, const ProgramPipelineState& state) {
    if (state.is_compute) {
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        dev.fns.CmdBindShaders(cmd, 1, &stage, &state.stages[static_cast<u32>(StageSlot::Compute)].shader);
        return;
    }
    dev.fns.CmdBindShaders(cmd, kGraphicsStageSlotCount, state.bind_stages.data(), state.bind_shaders.data());
}

void SetDefaultDynamicState(ProgramDevice& dev, VkCommandBuffer cmd, u32 color_attachment_count, u32 vertex_input_mask) {
    const ProgramFns& f = dev.fns;
    vkCmdSetRasterizerDiscardEnable(cmd, VK_FALSE);
    vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
    vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
    vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    vkCmdSetPrimitiveRestartEnable(cmd, VK_FALSE);
    vkCmdSetDepthTestEnable(cmd, VK_FALSE);
    vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
    vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_ALWAYS);
    vkCmdSetDepthBoundsTestEnable(cmd, VK_FALSE);
    vkCmdSetStencilTestEnable(cmd, VK_FALSE);
    vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                      VK_COMPARE_OP_ALWAYS);
    vkCmdSetDepthBiasEnable(cmd, VK_FALSE);
    vkCmdSetLineWidth(cmd, 1.0f);
    f.CmdSetPolygonMode(cmd, VK_POLYGON_MODE_FILL);
    f.CmdSetRasterizationSamples(cmd, VK_SAMPLE_COUNT_1_BIT);
    const VkSampleMask mask = ~0u;
    f.CmdSetSampleMask(cmd, VK_SAMPLE_COUNT_1_BIT, &mask);
    f.CmdSetAlphaToCoverageEnable(cmd, VK_FALSE);
    if (f.CmdSetAlphaToOneEnable) f.CmdSetAlphaToOneEnable(cmd, VK_FALSE);
    f.CmdSetLogicOpEnable(cmd, VK_FALSE);
    f.CmdSetDepthClampEnable(cmd, VK_FALSE);
    if (f.CmdSetDepthClipEnable) f.CmdSetDepthClipEnable(cmd, VK_TRUE);
    if (f.CmdSetDepthClipNegativeOneToOne) f.CmdSetDepthClipNegativeOneToOne(cmd, VK_FALSE);
    if (color_attachment_count != 0) {
        std::array<VkBool32, 8> blend{};
        std::array<VkColorComponentFlags, 8> write{};
        write.fill(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
        const u32 n = std::min<u32>(color_attachment_count, 8);
        f.CmdSetColorBlendEnable(cmd, 0, n, blend.data());
        f.CmdSetColorWriteMask(cmd, 0, n, write.data());
    }
    // vertex input: generic attribute i = float4 at binding 0 offset 16 * i
    VkVertexInputBindingDescription2EXT binding{VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT};
    binding.binding = 0;
    binding.stride = 16 * 32;
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    binding.divisor = 1;
    std::array<VkVertexInputAttributeDescription2EXT, 32> attrs{};
    u32 count = 0;
    for (u32 i = 0; i < 32; ++i) {
        if (vertex_input_mask & (1u << i)) {
            attrs[count] = {VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT};
            attrs[count].location = i;
            attrs[count].binding = 0;
            attrs[count].format = VK_FORMAT_R32G32B32A32_SFLOAT;
            attrs[count].offset = 16 * i;
            ++count;
        }
    }
    f.CmdSetVertexInput(cmd, count ? 1 : 0, &binding, count, attrs.data());
}

} // namespace NvnVk::Shaders
