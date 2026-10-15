// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_formats.h"

#include <array>
#include <mutex>
#include <unordered_map>

#include "catalog/nvn_types.h"
#include "nvn_vk_context.h"

namespace NvnVk {

namespace {

using namespace FormatFlag;

#define FMT(name, image, view, vertex, bw, bh, bytes, aspect, flags)                               \
    FormatInfo{#name, image, view, vertex, bw, bh, bytes, static_cast<VkImageAspectFlags>(aspect), flags}

constexpr FormatInfo kFormats[] = {
#include "nvn_vk_format_table.inc"
};
#undef FMT

static_assert(std::size(kFormats) == static_cast<std::size_t>(Nvn::Format::BGRA8_SRGB) + 1,
              "format table must cover every NVNformat in enum order");
static_assert(std::string_view(kFormats[static_cast<std::size_t>(Nvn::Format::RGBA8_SRGB)].name) == "RGBA8_SRGB");
static_assert(std::string_view(kFormats[static_cast<std::size_t>(Nvn::Format::RGBA_ASTC_4x4)].name) == "RGBA_ASTC_4x4");
static_assert(std::string_view(kFormats[static_cast<std::size_t>(Nvn::Format::BGRA8_SRGB)].name) == "BGRA8_SRGB");

struct Cache {
    std::mutex mutex;
    std::unordered_map<u32, ResolvedFormat> map;
};

Cache& CacheFor(const Context& ctx) {
    return *static_cast<Cache*>(ctx.format_cache.get());
}

VkFormatFeatureFlags OptimalFeatures(Context& ctx, VkFormat f) {
    VkFormatProperties props;
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device, f, &props);
    return props.optimalTilingFeatures;
}

VkImageUsageFlags UsageFor(VkFormatFeatureFlags feat, bool depth) {
    VkImageUsageFlags u = 0;
    if (feat & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) u |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (feat & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) u |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) u |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!depth && (feat & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) u |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (depth && (feat & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) u |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (!depth && (feat & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) u |= VK_IMAGE_USAGE_STORAGE_BIT;
    return u;
}

} // namespace

std::shared_ptr<void> MakeFormatCache() {
    return std::make_shared<Cache>();
}

const FormatInfo* GetFormatInfo(u32 nvn_format) {
    if (nvn_format >= std::size(kFormats)) {
        return nullptr;
    }
    return &kFormats[nvn_format];
}

ResolvedFormat ResolveFormat(Context& ctx, u32 nvn_format) {
    Cache& cache = CacheFor(ctx);
    {
        std::scoped_lock lock{cache.mutex};
        if (auto it = cache.map.find(nvn_format); it != cache.map.end()) {
            return it->second;
        }
    }
    ResolvedFormat r;
    r.info = GetFormatInfo(nvn_format);
    if (!r.info || r.info->image == VK_FORMAT_UNDEFINED || (r.info->flags & VertexOnly)) {
        std::scoped_lock lock{cache.mutex};
        return cache.map[nvn_format] = r;
    }
    r.image = r.info->image;
    r.view = r.info->view;
    const bool depth = r.info->IsDepthStencil();
    VkFormatFeatureFlags feat = OptimalFeatures(ctx, r.image);
    if (!(feat & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) || !(feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        // Depth fallbacks (D24 is not universal) and decoded fallbacks for compressed formats.
        if (r.image == VK_FORMAT_X8_D24_UNORM_PACK32) {
            r.image = r.view = VK_FORMAT_D32_SFLOAT;
            r.substituted = true;
        } else if (r.image == VK_FORMAT_D24_UNORM_S8_UINT) {
            r.image = r.view = VK_FORMAT_D32_SFLOAT_S8_UINT;
            r.substituted = true;
        } else if (r.info->flags & Compressed) {
            const bool srgb = r.info->HasSrgbView();
            r.image = VK_FORMAT_R8G8B8A8_UNORM;
            r.view = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            r.needs_decode = true;
        }
        feat = OptimalFeatures(ctx, r.image);
    }
    r.usage = UsageFor(feat, depth);
    r.supported = (r.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) && (r.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (!r.supported) {
        NVNVK_LOG_ERROR("format %s (VkFormat %d) is not supported by %s", r.info->name, static_cast<int>(r.image),
                        ctx.caps.device_name.c_str());
    } else if (r.needs_decode) {
        NVNVK_LOG_WARN("format %s has no native support on %s: stored as RGBA8 (ASTC/BC decode needed to upload data)",
                       r.info->name, ctx.caps.device_name.c_str());
    }
    std::scoped_lock lock{cache.mutex};
    return cache.map[nvn_format] = r;
}

} // namespace NvnVk
