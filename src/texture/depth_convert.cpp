// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/depth_convert.h"

#include <algorithm>

#include "nvn_vk_log.h"
#include "texture/shaders/spirv/depth_convert.spv.inc"

namespace NvnVk::Tex {

namespace {
struct PushConstants { // mirrors `PC` in shaders/depth_convert.comp
    u64 src, src_stencil, dst_depth, dst_stencil, count;
    u32 mode, layout;
};
static_assert(sizeof(PushConstants) == 48);

constexpr u32 kGroupSize = 256;
constexpr u64 kGroupsX = 32768;
constexpr u64 kMaxGroupsY = 65535;
} // namespace

std::unique_ptr<DepthConvert> DepthConvert::Create(Context& ctx) {
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(ctx.physical_device, &f2);
    if (!f2.features.shaderInt64 || !f12.storageBuffer8BitAccess || !f12.shaderInt8) {
        NVNVK_LOG_ERROR("DepthConvert: device lacks shaderInt64 / storageBuffer8BitAccess / shaderInt8");
        return nullptr;
    }
    ComputeKernel::Desc d;
    d.name = "depth_convert";
    d.spirv = kSpv_depth_convert;
    d.spirv_words = sizeof(kSpv_depth_convert) / sizeof(kSpv_depth_convert[0]);
    d.push_constant_bytes = sizeof(PushConstants);
    std::unique_ptr<DepthConvert> c(new DepthConvert(ctx));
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
    kernel_->Record(cmd, scope, &pc, sizeof(pc), {}, gx, static_cast<u32>(gy), 1);
    return true;
}

} // namespace NvnVk::Tex
