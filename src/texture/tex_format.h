// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVNformat -> Vulkan mapping for texture contents (guest memory layout, host image/view formats, channel
// semantics, device specific emulation decisions).
//
// Naming rule of NVN (verified against deko3d's TIC format table and Eden's TIC->VkFormat table, see
// docs/texture-backing.md): the channels of an NVN format are listed from the LEAST significant end,
// exactly like the byte order of RGBA8 (R is byte 0). Packed formats follow the same rule: RGB565 has R in
// bits 4:0 and B in bits 15:11 (= VK_FORMAT_B5G6R5_UNORM_PACK16), BGRA8 is B,G,R,A bytes. This is the opposite of
// the OpenGL packed type names, and of the old nvn_vk_format_table.inc for the 16-bit packed formats.

#pragma once

#include <span>

#include "nvn_vk_types.h"
#include "nvn_vk_vulkan.h"

namespace NvnVk {
class Context;
}

namespace NvnVk::Tex {

/// Data transformation (or substitution of the host format) a format needs on a given device.
/// `TexFormat::emulation` is the device independent part (e.g. depth/stencil plane split), `DeviceTexFormat::emulation`
/// the final decision for the device. Everything but None requires a pass over the data between the guest
/// layout (after block-linear de-swizzle) and `vkCmdCopyBufferToImage` (and the reverse for downloads).
enum class Emulation : u8 {
    None,
    /// ASTC LDR block -> RGBA8: the image is RGBA8_UNORM (sRGB variants are viewed as RGBA8_SRGB; the decoder
    /// writes the sRGB *encoded* 8-bit values). Device has no (usable) ASTC.
    AstcToRgba8,
    /// BC1-5/BC7 block -> RGBA8 (sRGB siblings like ASTC). Only when the device lacks BC. Decoder not written
    /// yet (no known device without BC; the RTX 4060 has it): ResolveDeviceFormat marks these `supported = false`.
    BcToRgba8,
    /// BC6H -> RGBA16F. Same remark as BcToRgba8.
    Bc6hToRgba16F,
    /// DEPTH24 (Tegra X8Z24 word, depth in bits 23:0) -> D32_SFLOAT; device has no X8_D24_UNORM_PACK32.
    D24ToD32,
    /// DEPTH24_STENCIL8 (Tegra Z24S8 word [INFERENCE until a capture confirms]: depth bits 31:8, stencil bits 7:0 =
    /// the GL_UNSIGNED_INT_24_8 layout) split into an X8_D24 plane (4 B per texel, depth in bits 23:0) and an S8
    /// plane (1 B per texel) because Vulkan copies depth and stencil aspects separately. Native D24_UNORM_S8_UINT image.
    D24S8ToD24S8Planar,
    /// Same split, but the depth plane is converted to D32_SFLOAT_S8_UINT (device has no D24_UNORM_S8_UINT).
    D24S8ToD32S8,
    /// DEPTH32F_STENCIL8 (Tegra ZF32_X24S8, 8 B per texel: f32 depth then a word with the stencil in bits 7:0)
    /// split into a D32 plane (4 B per texel) and an S8 plane (1 B per texel).
    D32S8ToD32S8Planar,
};

[[nodiscard]] const char* EmulationName(Emulation e);

namespace TexFlag {
inline constexpr u32 Srgb = 1u << 0;        ///< view format is the sRGB sibling of the (UNORM) image format
inline constexpr u32 Depth = 1u << 1;       ///< has a depth aspect
inline constexpr u32 Stencil = 1u << 2;     ///< has a stencil aspect
inline constexpr u32 Astc = 1u << 3;        ///< ASTC LDR block compression
inline constexpr u32 Bc = 1u << 4;          ///< BC1-7 block compression
inline constexpr u32 Etc2 = 1u << 5;        ///< ETC2/EAC (no NVN format of this build uses it; reserved)
inline constexpr u32 Packed = 1u << 6;      ///< bit-packed channels (not a plain array of components)
inline constexpr u32 Unorm = 1u << 7;
inline constexpr u32 SignedNorm = 1u << 8;
inline constexpr u32 Int = 1u << 9;         ///< UINT or SINT components (no filtering, integer samplers)
inline constexpr u32 Signed = 1u << 10;     ///< components are signed (SNORM, SINT, SFLOAT-like)
inline constexpr u32 Float = 1u << 11;
inline constexpr u32 Scaled = 1u << 12;     ///< vertex "integer to float" formats (*_UI2F / *_I2F)
inline constexpr u32 VertexOnly = 1u << 13; ///< not a valid texture format: no TIC format exists for it
inline constexpr u32 AlphaOne = 1u << 14;   ///< X-channel formats: alpha reads as 1 (applied by view_swizzle)
inline constexpr u32 Compressed = Astc | Bc | Etc2; ///< mask
} // namespace TexFlag

/// Static description of an NVNformat, independent of the device.
struct TexFormat {
    u32 nvn_format;          ///< Nvn::Format value (== index in the table)
    const char* name;        ///< NVN enumerator name without prefix, e.g. "RGBA8_SRGB"
    VkFormat image;          ///< VkImage format; the UNORM sibling for sRGB formats (copies move raw bytes)
    VkFormat view;           ///< default view format; the sRGB sibling for sRGB formats (else == image)
    u8 block_w, block_h;     ///< texels per block (1x1 for uncompressed)
    u8 bytes_per_block;      ///< bytes of ONE block in guest memory (the Tegra block-linear "element" size)
    VkImageAspectFlags aspect; ///< aspects of the image
    VkComponentMapping view_swizzle; ///< applied to `view` so that sampling yields the NVN channel semantics
    u32 flags;               ///< TexFlag
    Emulation emulation;     ///< device independent transformation (D/S plane split); None otherwise

    [[nodiscard]] bool Has(u32 flag) const { return (flags & flag) != 0; }
    [[nodiscard]] bool IsCompressed() const { return (flags & TexFlag::Compressed) != 0; }
    [[nodiscard]] bool IsDepthStencil() const { return (flags & (TexFlag::Depth | TexFlag::Stencil)) != 0; }
    [[nodiscard]] bool IsVertexOnly() const { return (flags & TexFlag::VertexOnly) != 0; }
    [[nodiscard]] bool HasSrgbView() const { return (flags & TexFlag::Srgb) != 0; }
};

/// View swizzle of the STENCIL aspect view of a depth/stencil image (stencil replicates to all channels, deko3d
/// dkImageDescriptorInitialize); TexFormat::view_swizzle of depth formats is (R,R,R,1) for the depth aspect view.
inline constexpr VkComponentMapping kStencilViewSwizzle{VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                                        VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R};

/// nullptr when `nvn_format` is not an NVN format (> BGRA8_SRGB). NONE (0) has an entry (zero sized, VertexOnly).
[[nodiscard]] const TexFormat* FindTexFormat(u32 nvn_format);
/// All entries in NVN enum order (index == nvn_format).
[[nodiscard]] std::span<const TexFormat> AllTexFormats();

/// Blocks (== Tegra block-linear elements) across / down for a level of `width` x `height` texels.
[[nodiscard]] inline u32 BlocksX(const TexFormat& f, u32 width) {
    return f.block_w ? (width + f.block_w - 1) / f.block_w : 0;
}
[[nodiscard]] inline u32 BlocksY(const TexFormat& f, u32 height) {
    return f.block_h ? (height + f.block_h - 1) / f.block_h : 0;
}
/// Bytes of a tightly packed (pitch = blocks * bytes, no alignment) level in guest layout.
[[nodiscard]] inline u64 LevelBytesLinear(const TexFormat& f, u32 width, u32 height, u32 depth = 1) {
    return static_cast<u64>(BlocksX(f, width)) * BlocksY(f, height) * depth * f.bytes_per_block;
}
/// Same with an explicit row pitch in bytes (>= BlocksX*bytes_per_block).
[[nodiscard]] inline u64 LevelBytesPitched(const TexFormat& f, u32 height, u32 depth, u64 pitch_bytes) {
    return pitch_bytes * BlocksY(f, height) * depth;
}

/// Resolution of an NVNformat against a device.
struct DeviceTexFormat {
    const TexFormat* fmt{};        ///< null when the NVN value is out of range
    VkFormat storage_image{VK_FORMAT_UNDEFINED}; ///< VkImage format on this device (after emulation)
    VkFormat storage_view{VK_FORMAT_UNDEFINED};  ///< default view format on this device
    VkComponentMapping view_swizzle{}; ///< fmt->view_swizzle composed with the sibling-format fallback swizzle
    Emulation emulation{Emulation::None};
    bool supported{};              ///< the format can be created and used; when false see `reason`
    const char* reason{};          ///< why unsupported (static string), nullptr when supported
    /// Usage that is valid for the VkImage together with `create_flags` (SAMPLED/TRANSFER_SRC/DST always when
    /// supported; COLOR/DEPTH_STENCIL_ATTACHMENT when the device allows; STORAGE directly on the image format
    /// or through `uint_view`). Views created on the image must carry a VkImageViewUsageCreateInfo with the usage of
    /// that view (sampled view: SAMPLED; uint view: STORAGE).
    VkImageUsageFlags usage{};
    /// Flags to create the VkImage with (MUTABLE_FORMAT for sRGB / uint views, BLOCK_TEXEL_VIEW_COMPATIBLE for
    /// compressed images with a uint view, EXTENDED_USAGE when STORAGE is only available through the uint view).
    VkImageCreateFlags create_flags{};
    /// Unsigned integer format of the same size as one host block (R8/R16/R32/R32G32/R32G32B32A32_UINT): a storage view
    /// of this format writes raw texel / block bytes into any colour image (also compressed ones through
    /// BLOCK_TEXEL_VIEW_COMPATIBLE: one texel = one block). The image is created with `create_flags` (MUTABLE_FORMAT)
    /// and a VkImageFormatListCreateInfo containing storage_image, storage_view and uint_view. UNDEFINED when the
    /// device rejects the combination, for depth/stencil and for 12-byte formats.
    VkFormat uint_view{VK_FORMAT_UNDEFINED};
    /// STORAGE usage is valid on `uint_view` only, not on the image format itself (create_flags has EXTENDED_USAGE).
    bool storage_via_uint_view{};
    /// Host layout of the image: block size in texels and bytes of one block of the first plane (compressed formats
    /// keep their 4x4 / ASTC geometry; ASTC emulation has 1x1 blocks of 4 bytes). For D/S formats the depth plane.
    u8 host_block_w{1}, host_block_h{1};
    u8 host_bytes_per_block{};
    u8 host_stencil_bytes{};       ///< bytes per texel of the separate stencil plane (0 when none)
    VkImageAspectFlags aspect{};   ///< aspects of the VkImage

    [[nodiscard]] bool Emulated() const { return emulation != Emulation::None; }
    /// Bytes of one host level in the *upload staging layout* the emulation expects (depth plane only for D/S;
    /// the stencil plane follows with HostStencilBytes()).
    [[nodiscard]] u64 HostLevelBytes(u32 width, u32 height, u32 depth = 1) const {
        const u64 bx = (width + host_block_w - 1) / host_block_w;
        const u64 by = (height + host_block_h - 1) / host_block_h;
        return bx * by * depth * host_bytes_per_block;
    }
    [[nodiscard]] u64 HostStencilBytes(u32 width, u32 height, u32 depth = 1) const {
        return static_cast<u64>(width) * height * depth * host_stencil_bytes;
    }
};

/// Resolve `nvn_format` for the device of `ctx` (queries vkGetPhysicalDeviceFormatProperties/ImageFormatProperties2,
/// cached per Context; thread safe). Unsupported formats are logged once with NVNVK_LOG_ERROR and returned with
/// supported=false (never silently substituted).
[[nodiscard]] DeviceTexFormat ResolveDeviceFormat(Context& ctx, u32 nvn_format);

/// Drops the cached resolutions of `ctx` (call from the owner of the Context before destroying it).
void ReleaseDeviceFormatCache(const Context& ctx);

/// Pure resolution used by ResolveDeviceFormat and by CPU tests: `query` reports the optimal-tiling feature flags of
/// a VkFormat (and `*_can_storage_via_uint` image-format capability), `astc_ldr`/`bc` the enabled device features.
struct FormatQuery {
    virtual ~FormatQuery() = default;
    virtual VkFormatFeatureFlags OptimalFeatures(VkFormat format) = 0;
    /// True when an image of `image_format` created with `flags` and `usage` (+ view formats `views`) is valid.
    virtual bool ImageSupported(VkFormat image_format, VkImageCreateFlags flags, VkImageUsageFlags usage,
                                std::span<const VkFormat> views) = 0;
    bool astc_ldr{};
    bool bc{};
};
[[nodiscard]] DeviceTexFormat ResolveDeviceFormat(FormatQuery& query, u32 nvn_format);

} // namespace NvnVk::Tex
