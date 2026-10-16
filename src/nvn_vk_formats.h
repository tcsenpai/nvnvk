// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>

#include "nvn_vk_types.h"
#include "nvn_vk_vulkan.h"

namespace NvnVk {

class Context;

namespace FormatFlag {
inline constexpr u32 AlphaOne = 1u << 0;   ///< X channel formats: alpha reads as 1 (view swizzle)
inline constexpr u32 Compressed = 1u << 1;
inline constexpr u32 Astc = 1u << 2;
inline constexpr u32 VertexOnly = 1u << 3; ///< NVN vertex formats that are not valid texture formats
inline constexpr u32 Depth = 1u << 4;
inline constexpr u32 Stencil = 1u << 5;
inline constexpr u32 Srgb = 1u << 6;       ///< view format is the sRGB sibling of the image format
} // namespace FormatFlag

/// Static description of an NVNformat (independent of the device).
struct FormatInfo {
    const char* name;
    VkFormat image;  ///< format of the VkImage (the UNORM sibling for sRGB formats: raw bytes on blit/copy)
    VkFormat view;   ///< format of the default image view (sRGB sibling when the NVN format is sRGB)
    VkFormat vertex; ///< vertex attribute format (UNDEFINED if not a vertex format)
    u8 block_w, block_h;
    u8 bytes_per_block;
    VkImageAspectFlags aspect;
    u32 flags;

    [[nodiscard]] bool IsDepthStencil() const { return (flags & (FormatFlag::Depth | FormatFlag::Stencil)) != 0; }
    [[nodiscard]] bool IsCompressed() const { return (flags & FormatFlag::Compressed) != 0; }
    [[nodiscard]] bool HasSrgbView() const { return view != image; }
};

/// Per-context resolution cache (created by Context::Init).
std::shared_ptr<void> MakeFormatCache();

/// nullptr for out-of-range values.
const FormatInfo* GetFormatInfo(u32 nvn_format);

/// Device-specific resolution of an NVNformat.
struct ResolvedFormat {
    const FormatInfo* info{};
    VkFormat image{VK_FORMAT_UNDEFINED};     ///< VkImage creation format after fallbacks
    VkFormat view{VK_FORMAT_UNDEFINED};      ///< default view format after fallbacks
    VkImageUsageFlags usage{};               ///< usage flags valid for this format
    /// What each NVN channel (R,G,B,A) reads from `view` (IDENTITY = the same channel). Non-identity only when the image format
    /// comes from texture/tex_format (16-bit packed formats: the NVN LSB-first channel order, possibly through a sibling format
    /// plus remap); composed with the NVN view swizzle by Texture::MakeView.
    VkComponentMapping base_swizzle{};
    bool supported{};                        ///< usable as an image format at all
    bool needs_decode{};                     ///< stored decoded in RGBA8 because the device lacks the format (ASTC/BC)
    bool substituted{};                      ///< a different (compatible) depth format was chosen
    bool gpu_only{};                         ///< resolved for a texture whose texels the CPU never sees (see ResolveFormat)
};

/// Resolve `nvn_format` against `ctx` (cached per context; thread safe). `gpu_only`: the texture lives in a CPU_NO_ACCESS pool, so
/// renderability wins over the CPU-visible channel order where the device cannot render to the exact 16-bit packed format.
ResolvedFormat ResolveFormat(Context& ctx, u32 nvn_format, bool gpu_only = false);

/// Row/image geometry helpers (all in texels / bytes of the *NVN* format, i.e. of the data in guest buffers).
inline u32 BlocksAcross(const FormatInfo& f, u32 texels) { return (texels + f.block_w - 1) / f.block_w; }
inline u32 BlocksDown(const FormatInfo& f, u32 texels) { return (texels + f.block_h - 1) / f.block_h; }

} // namespace NvnVk
