// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/depth_convert.h"

#include <algorithm>
#include <cstdlib>

#include "nvn_vk_env.h"
#include "nvn_vk_log.h"
#include "texture/shaders/spirv/depth_convert.spv.inc"
#include "texture/shaders/spirv/depth_convert_u32.spv.inc"

namespace NvnVk::Tex {

namespace {
struct PushConstants { // mirrors `PC` in shaders/depth_convert.comp
    u64 src, src_stencil, dst_depth, dst_stencil, count;
    u32 mode, layout;
};
static_assert(sizeof(PushConstants) == 48);

struct PushConstantsU32 { // mirrors `PC` in shaders/depth_convert_u32.comp (addresses as uvec2: lo, hi)
    u64 src, src_stencil, dst_depth, dst_stencil;
    u32 count, mode, layout, pad;
};
static_assert(sizeof(PushConstantsU32) == 48);

constexpr u32 kGroupSize = 256;
constexpr u64 kGroupsX = 32768;
constexpr u64 kMaxGroupsY = 65535;
constexpr u64 kMaxTexelsU32 = u64{1} << 31; // the 32-bit kernel indexes texels with uint
} // namespace

std::unique_ptr<DepthConvert> DepthConvert::Create(Context& ctx) {
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(ctx.physical_device, &f2);
    const bool has_wide = f2.features.shaderInt64 && f12.storageBuffer8BitAccess && f12.shaderInt8;
    const char* force = GetEnv("NVNVK_DEPTH_CONVERT_U32");
    const bool use_u32 = !has_wide || (force && std::atoi(force) != 0);
    if (!has_wide) {
        NVNVK_LOG_INFO("DepthConvert: no shaderInt64 / storageBuffer8BitAccess / shaderInt8 (%d/%d/%d): 32-bit kernel",
                       f2.features.shaderInt64, f12.storageBuffer8BitAccess, f12.shaderInt8);
    }
    ComputeKernel::Desc d;
    if (use_u32) {
        d.name = "depth_convert_u32";
        d.spirv = kSpv_depth_convert_u32;
        d.spirv_words = sizeof(kSpv_depth_convert_u32) / sizeof(kSpv_depth_convert_u32[0]);
        d.push_constant_bytes = sizeof(PushConstantsU32);
    } else {
        d.name = "depth_convert";
        d.spirv = kSpv_depth_convert;
        d.spirv_words = sizeof(kSpv_depth_convert) / sizeof(kSpv_depth_convert[0]);
        d.push_constant_bytes = sizeof(PushConstants);
    }
    std::unique_ptr<DepthConvert> c(new DepthConvert(ctx));
    c->u32_ = use_u32;
    c->kernel_ = ComputeKernel::Create(ctx, d);
    if (!c->kernel_) {
        return nullptr;
    }
    return c;
}

DepthConvert::~DepthConvert() = default;

bool DepthConvert::Record(VkCommandBuffer cmd, ResourceScope& scope, const Params& p) {
    auto fail = [](const char* why) {
        NVNVK_LOG_ERROR("DepthConvert: %s", why);
        return false;
    };
    if (static_cast<u32>(p.mode) > static_cast<u32>(Mode::D32FToDepth24)) {
        return fail("invalid mode");
    }
    if (p.texel_count == 0) {
        return true;
    }
    if (!p.src || !p.dst_depth || (p.src & 3) || (p.dst_depth & 3)) {
        return fail("src and dst_depth are required and must be 4 byte aligned");
    }
    if (p.src_stencil && !(p.mode == Mode::Depth24AndStencilToS8D24 || p.mode == Mode::D32FAndStencilToS8D24)) {
        return fail("src_stencil is only used by the pack modes");
    }
    if (p.dst_stencil && !(p.mode == Mode::S8D24ToDepth24AndStencil || p.mode == Mode::S8D24ToD32FAndStencil)) {
        return fail("dst_stencil is only used by the split modes");
    }
    PushConstants pc{};
    pc.src = p.src;
    pc.src_stencil = p.src_stencil;
    pc.dst_depth = p.dst_depth;
    pc.dst_stencil = p.dst_stencil;
    pc.count = p.texel_count;
    pc.mode = static_cast<u32>(p.mode);
    pc.layout = static_cast<u32>(p.layout);
    const u64 groups = (p.texel_count + kGroupSize - 1) / kGroupSize;
    const u64 gy = (groups + kGroupsX - 1) / kGroupsX;
    if (gy > kMaxGroupsY) {
        return fail("texel_count too large for one dispatch");
    }
    const u32 gx = static_cast<u32>(std::min<u64>(groups, kGroupsX));
    if (u32_) {
        if (p.texel_count >= kMaxTexelsU32) {
            return fail("texel_count too large for the 32-bit kernel");
        }
        PushConstantsU32 pc32{};
        pc32.src = pc.src;
        pc32.src_stencil = pc.src_stencil;
        pc32.dst_depth = pc.dst_depth;
        pc32.dst_stencil = pc.dst_stencil;
        pc32.count = static_cast<u32>(pc.count);
        pc32.mode = pc.mode;
        pc32.layout = pc.layout;
        kernel_->Record(cmd, scope, &pc32, sizeof(pc32), {}, gx, static_cast<u32>(gy), 1);
        return true;
    }
    kernel_->Record(cmd, scope, &pc, sizeof(pc), {}, gx, static_cast<u32>(gy), 1);
    return true;
}

} // namespace NvnVk::Tex
