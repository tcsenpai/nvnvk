// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-FileCopyrightText: Copyright yuzu Emulator Project / Eden Emulator Project (format lookup / swizzle tables)
// SPDX-License-Identifier: GPL-3.0-or-later AND GPL-2.0-or-later

// The table below was derived from (and cross-checked against):
//  * deko3d (zlib license, (c) fincs / devkitPro; only facts - format words and swizzles - were used): source/maxwell/format_traits.inc - one row per DkImageFormat with the Tegra TIC format,
//    component types and TIC swizzle of each NVN-equivalent format.
//  * Eden/yuzu (GPL-2.0-or-later): video_core/texture_cache/format_lookup_table.cpp (TIC format -> PixelFormat),
//    renderer_vulkan/maxwell_to_vk.cpp (PixelFormat -> VkFormat) and renderer_vulkan/vk_texture_cache.cpp
//    (TryTransformSwizzleIfNeeded: the channel swaps Eden needs for A1B5G5R5/A5B5G5R1/B5G6R5/A4B4G4R4).
// See docs/texture-backing.md for the derivation of every packed / compressed / depth entry.

#include "texture/tex_format.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "catalog/nvn_types.h"
#include "nvn_vk_context.h"

namespace NvnVk::Tex {

const char* EmulationName(Emulation e) {
    switch (e) {
    case Emulation::None: return "None";
    case Emulation::AstcToRgba8: return "AstcToRgba8";
    case Emulation::BcToRgba8: return "BcToRgba8";
    case Emulation::Bc6hToRgba16F: return "Bc6hToRgba16F";
    case Emulation::D24ToD32: return "D24ToD32";
    case Emulation::D24S8ToD24S8Planar: return "D24S8ToD24S8Planar";
    case Emulation::D24S8ToD32S8: return "D24S8ToD32S8";
    case Emulation::D32S8ToD32S8Planar: return "D32S8ToD32S8Planar";
    }
    return "?";
}

namespace {

using namespace TexFlag;

constexpr VkComponentSwizzle kIdentity = VK_COMPONENT_SWIZZLE_IDENTITY;
constexpr VkComponentMapping kId{kIdentity, kIdentity, kIdentity, kIdentity};
/// X-channel formats (RGBX8, BGR5, BC1_RGB, BC6H, ...): alpha reads 1 (1.0 for float/norm, 1 for integer formats).
constexpr VkComponentMapping kAlphaOne{kIdentity, kIdentity, kIdentity, VK_COMPONENT_SWIZZLE_ONE};
/// Depth textures sample as (d, d, d, 1) (deko3d dkImageDescriptorInitialize: swizzle R,R,R,One for depth views).
constexpr VkComponentMapping kDepth{VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R,
                                    VK_COMPONENT_SWIZZLE_ONE};

#define ROW(name, image, view, bw, bh, bpb, aspect, flags, emu, swz)                                          \
    TexFormat{static_cast<u32>(Nvn::Format::name), #name, image, view, bw, bh, bpb,                           \
              static_cast<VkImageAspectFlags>(aspect), swz, static_cast<u32>(flags), Emulation::emu}

// One row per Nvn::Format in enum order (0x00 .. 0x9C). Channel order = least significant first (see header).
constexpr TexFormat kTable[] = {
    ROW(NONE, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 0, 0, 0, 0, VertexOnly, None, kId),
    ROW(R8, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(R8SN, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_SNORM, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(R8UI, VK_FORMAT_R8_UINT, VK_FORMAT_R8_UINT, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(R8I, VK_FORMAT_R8_SINT, VK_FORMAT_R8_SINT, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(R16F, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(R16, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_UNORM, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(R16SN, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_SNORM, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(R16UI, VK_FORMAT_R16_UINT, VK_FORMAT_R16_UINT, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(R16I, VK_FORMAT_R16_SINT, VK_FORMAT_R16_SINT, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(R32F, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(R32UI, VK_FORMAT_R32_UINT, VK_FORMAT_R32_UINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(R32I, VK_FORMAT_R32_SINT, VK_FORMAT_R32_SINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RG8, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(RG8SN, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_SNORM, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(RG8UI, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_UINT, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RG8I, VK_FORMAT_R8G8_SINT, VK_FORMAT_R8G8_SINT, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RG16F, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_SFLOAT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(RG16, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_UNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(RG16SN, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_SNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(RG16UI, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_UINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RG16I, VK_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RG32F, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(RG32UI, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_UINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RG32I, VK_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_SINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RGB8, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, Unorm | VertexOnly, None, kId),
    ROW(RGB8SN, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed | VertexOnly, None, kId),
    ROW(RGB8UI, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, Int | VertexOnly, None, kId),
    ROW(RGB8I, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed | VertexOnly, None, kId),
    ROW(RGB16F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed | VertexOnly, None, kId),
    ROW(RGB16, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Unorm | VertexOnly, None, kId),
    ROW(RGB16SN, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed | VertexOnly, None, kId),
    ROW(RGB16UI, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Int | VertexOnly, None, kId),
    ROW(RGB16I, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed | VertexOnly, None, kId),
    ROW(RGB32F, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, 1, 1, 12, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(RGB32UI, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_UINT, 1, 1, 12, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RGB32I, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32_SINT, 1, 1, 12, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RGBA8, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(RGBA8SN, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(RGBA8UI, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RGBA8I, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RGBA16F, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(RGBA16, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(RGBA16SN, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_SNORM, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed, None, kId),
    ROW(RGBA16UI, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RGBA16I, VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(RGBA32F, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed, None, kId),
    ROW(RGBA32UI, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Int, None, kId),
    ROW(RGBA32I, VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SINT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed, None, kId),
    ROW(STENCIL8, VK_FORMAT_S8_UINT, VK_FORMAT_S8_UINT, 1, 1, 1, VK_IMAGE_ASPECT_STENCIL_BIT, Stencil | Int, None, kId),
    ROW(DEPTH16, VK_FORMAT_D16_UNORM, VK_FORMAT_D16_UNORM, 1, 1, 2, VK_IMAGE_ASPECT_DEPTH_BIT, Depth | Unorm, None, kDepth),
    ROW(DEPTH24, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_X8_D24_UNORM_PACK32, 1, 1, 4, VK_IMAGE_ASPECT_DEPTH_BIT, Depth | Unorm | Packed, None, kDepth),
    ROW(DEPTH32F, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT, 1, 1, 4, VK_IMAGE_ASPECT_DEPTH_BIT, Depth | Float | Signed, None, kDepth),
    ROW(DEPTH24_STENCIL8, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, 1, 1, 4, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, Depth | Stencil | Unorm | Packed, D24S8ToD24S8Planar, kDepth),
    ROW(DEPTH32F_STENCIL8, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, 1, 1, 8, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, Depth | Stencil | Float | Signed, D32S8ToD32S8Planar, kDepth),
    ROW(RGBX8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Srgb | Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGBA8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Srgb | Unorm, None, kId),
    ROW(RGBA4, VK_FORMAT_A4B4G4R4_UNORM_PACK16, VK_FORMAT_A4B4G4R4_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(RGB5, VK_FORMAT_A1B5G5R5_UNORM_PACK16, VK_FORMAT_A1B5G5R5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGB5A1, VK_FORMAT_A1B5G5R5_UNORM_PACK16, VK_FORMAT_A1B5G5R5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(RGB565, VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_B5G6R5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(RGB10A2, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(RGB10A2UI, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Int, None, kId),
    ROW(R11G11B10F, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Float, None, kId),
    ROW(RGB9E5F, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Float, None, kId),
    ROW(RGB_DXT1, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGB_UNORM_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGBA_DXT1, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(RGBA_DXT3, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(RGBA_DXT5, VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(RGB_DXT1_SRGB, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC1_RGB_SRGB_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Srgb | Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGBA_DXT1_SRGB, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Srgb | Unorm, None, kId),
    ROW(RGBA_DXT3_SRGB, VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_BC2_SRGB_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Srgb | Unorm, None, kId),
    ROW(RGBA_DXT5_SRGB, VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Srgb | Unorm, None, kId),
    ROW(RGTC1_UNORM, VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(RGTC1_SNORM, VK_FORMAT_BC4_SNORM_BLOCK, VK_FORMAT_BC4_SNORM_BLOCK, 4, 4, 8, VK_IMAGE_ASPECT_COLOR_BIT, Bc | SignedNorm | Signed, None, kId),
    ROW(RGTC2_UNORM, VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(RGTC2_SNORM, VK_FORMAT_BC5_SNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | SignedNorm | Signed, None, kId),
    ROW(BPTC_UNORM, VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Unorm, None, kId),
    ROW(BPTC_UNORM_SRGB, VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC7_SRGB_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Srgb | Unorm, None, kId),
    ROW(BPTC_SFLOAT, VK_FORMAT_BC6H_SFLOAT_BLOCK, VK_FORMAT_BC6H_SFLOAT_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Float | Signed | AlphaOne, None, kAlphaOne),
    ROW(BPTC_UFLOAT, VK_FORMAT_BC6H_UFLOAT_BLOCK, VK_FORMAT_BC6H_UFLOAT_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Bc | Float | AlphaOne, None, kAlphaOne),
    ROW(R8_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(R8_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 1, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(R16_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(R16_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(R32_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(R32_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RG8_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RG8_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RG16_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RG16_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RG32_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RG32_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGB8_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGB8_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 3, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGB16_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGB16_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 6, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGB32_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 12, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGB32_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 12, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGBA8_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGBA8_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGBA16_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGBA16_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGBA32_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly, None, kId),
    ROW(RGBA32_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Scaled | VertexOnly | Signed, None, kId),
    ROW(RGB10A2SN, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | SignedNorm | Signed | VertexOnly, None, kId),
    ROW(RGB10A2I, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Int | Signed | VertexOnly, None, kId),
    ROW(RGB10A2_UI2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Scaled | VertexOnly, None, kId),
    ROW(RGB10A2_I2F, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Scaled | Signed | VertexOnly, None, kId),
    ROW(RGBX8, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGBX8SN, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX8UI, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int | AlphaOne, None, kAlphaOne),
    ROW(RGBX8I, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SINT, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX16F, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX16, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Unorm | AlphaOne, None, kAlphaOne),
    ROW(RGBX16SN, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_SNORM, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, SignedNorm | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX16UI, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int | AlphaOne, None, kAlphaOne),
    ROW(RGBX16I, VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SINT, 1, 1, 8, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX32F, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Float | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBX32UI, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Int | AlphaOne, None, kAlphaOne),
    ROW(RGBX32I, VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SINT, 1, 1, 16, VK_IMAGE_ASPECT_COLOR_BIT, Int | Signed | AlphaOne, None, kAlphaOne),
    ROW(RGBA_ASTC_4x4, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_5x4, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, 5, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_5x5, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, 5, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_6x5, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, 6, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_6x6, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, 6, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_8x5, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, 8, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_8x6, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, 8, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_8x8, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, 8, 8, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_10x5, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, 10, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_10x6, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, 10, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_10x8, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, 10, 8, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_10x10, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, 10, 10, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_12x10, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, 12, 10, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_12x12, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, 12, 12, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm, None, kId),
    ROW(RGBA_ASTC_4x4_SRGB, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_4x4_SRGB_BLOCK, 4, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_5x4_SRGB, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_SRGB_BLOCK, 5, 4, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_5x5_SRGB, VK_FORMAT_ASTC_5x5_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_SRGB_BLOCK, 5, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_6x5_SRGB, VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x5_SRGB_BLOCK, 6, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_6x6_SRGB, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_SRGB_BLOCK, 6, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_8x5_SRGB, VK_FORMAT_ASTC_8x5_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_SRGB_BLOCK, 8, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_8x6_SRGB, VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x6_SRGB_BLOCK, 8, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_8x8_SRGB, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_SRGB_BLOCK, 8, 8, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_10x5_SRGB, VK_FORMAT_ASTC_10x5_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_SRGB_BLOCK, 10, 5, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_10x6_SRGB, VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x6_SRGB_BLOCK, 10, 6, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_10x8_SRGB, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_SRGB_BLOCK, 10, 8, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_10x10_SRGB, VK_FORMAT_ASTC_10x10_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_SRGB_BLOCK, 10, 10, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_12x10_SRGB, VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x10_SRGB_BLOCK, 12, 10, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(RGBA_ASTC_12x12_SRGB, VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_SRGB_BLOCK, 12, 12, 16, VK_IMAGE_ASPECT_COLOR_BIT, Astc | Unorm | Srgb, None, kId),
    ROW(BGR565, VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_R5G6B5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(BGR5, VK_FORMAT_A1R5G5B5_UNORM_PACK16, VK_FORMAT_A1R5G5B5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm | AlphaOne, None, kAlphaOne),
    ROW(BGR5A1, VK_FORMAT_A1R5G5B5_UNORM_PACK16, VK_FORMAT_A1R5G5B5_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(A1BGR5, VK_FORMAT_R5G5B5A1_UNORM_PACK16, VK_FORMAT_R5G5B5A1_UNORM_PACK16, 1, 1, 2, VK_IMAGE_ASPECT_COLOR_BIT, Packed | Unorm, None, kId),
    ROW(BGRX8, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Unorm | AlphaOne, None, kAlphaOne),
    ROW(BGRA8, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Unorm, None, kId),
    ROW(BGRX8_SRGB, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Srgb | Unorm | AlphaOne, None, kAlphaOne),
    ROW(BGRA8_SRGB, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB, 1, 1, 4, VK_IMAGE_ASPECT_COLOR_BIT, Srgb | Unorm, None, kId),
};
#undef ROW

constexpr std::size_t kFormatCount = static_cast<std::size_t>(Nvn::Format::BGRA8_SRGB) + 1;
static_assert(std::size(kTable) == kFormatCount, "table must cover every NVNformat in enum order");
constexpr bool TableIndexed() {
    for (std::size_t i = 0; i < std::size(kTable); ++i) {
        if (kTable[i].nvn_format != i) {
            return false;
        }
    }
    return true;
}
static_assert(TableIndexed(), "table index must equal the NVN format value");
static_assert(std::string_view(kTable[static_cast<std::size_t>(Nvn::Format::RGBA8_SRGB)].name) == "RGBA8_SRGB");
static_assert(std::string_view(kTable[static_cast<std::size_t>(Nvn::Format::RGBA_ASTC_12x12_SRGB)].name) ==
              "RGBA_ASTC_12x12_SRGB");
static_assert(std::string_view(kTable[static_cast<std::size_t>(Nvn::Format::BGRA8_SRGB)].name) == "BGRA8_SRGB");

} // namespace

const TexFormat* FindTexFormat(u32 nvn_format) {
    return nvn_format < kFormatCount ? &kTable[nvn_format] : nullptr;
}

std::span<const TexFormat> AllTexFormats() {
    return {kTable, kFormatCount};
}

namespace {

constexpr bool kBcEmulationImplemented = false; ///< no BC -> RGBA8 / RGBA16F decoder exists (all known GPUs have BC)

constexpr VkFormatFeatureFlags kBasicFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                 VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
                                                 VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

bool HasAll(VkFormatFeatureFlags have, VkFormatFeatureFlags want) {
    return (have & want) == want;
}

VkFormat UintViewFor(u32 bytes_per_block) {
    switch (bytes_per_block) {
    case 1: return VK_FORMAT_R8_UINT;
    case 2: return VK_FORMAT_R16_UINT;
    case 4: return VK_FORMAT_R32_UINT;
    case 8: return VK_FORMAT_R32G32_UINT;
    case 16: return VK_FORMAT_R32G32B32A32_UINT;
    default: return VK_FORMAT_UNDEFINED;
    }
}

/// Vulkan formats with the same bit layout as an optional 16-bit packed format but another channel naming:
/// sampling through `remap` (what each NVN channel R,G,B,A must read from the sibling) gives the NVN semantics.
struct Sibling {
    VkFormat from;
    VkFormat to;
    std::array<VkComponentSwizzle, 4> remap; ///< index = NVN channel (R,G,B,A), value = channel of `to` to read
};
constexpr VkComponentSwizzle R = VK_COMPONENT_SWIZZLE_R, G = VK_COMPONENT_SWIZZLE_G, B = VK_COMPONENT_SWIZZLE_B,
                             A = VK_COMPONENT_SWIZZLE_A;
constexpr Sibling kSiblings[] = {
    // NVN RGBA4 (R = bits 3:0). R4G4B4A4 has R in 15:12: everything reversed (Eden: std::ranges::reverse).
    {VK_FORMAT_A4B4G4R4_UNORM_PACK16, VK_FORMAT_R4G4B4A4_UNORM_PACK16, {A, B, G, R}},
    // NVN RGB5A1/RGB5 (A1B5G5R5): A1R5G5B5 with red and blue swapped (Eden: SwapBlueRed).
    {VK_FORMAT_A1B5G5R5_UNORM_PACK16, VK_FORMAT_A1R5G5B5_UNORM_PACK16, {B, G, R, A}},
    // NVN RGB565 (B5G6R5): R5G6B5 with red and blue swapped (Eden emulate_bgr565).
    {VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_R5G6B5_UNORM_PACK16, {B, G, R, A}},
    // NVN BGR565 (R5G6B5): optional-format fallback in the other direction.
    {VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_B5G6R5_UNORM_PACK16, {B, G, R, A}},
    // NVN A1BGR5 (R5G5B5A1): B5G5R5A1 with red and blue swapped.
    {VK_FORMAT_R5G5B5A1_UNORM_PACK16, VK_FORMAT_B5G5R5A1_UNORM_PACK16, {B, G, R, A}},
};

VkComponentMapping ComposeSwizzle(const VkComponentMapping& base, const std::array<VkComponentSwizzle, 4>& remap) {
    const VkComponentSwizzle in[4] = {base.r, base.g, base.b, base.a};
    VkComponentSwizzle out[4];
    for (int p = 0; p < 4; ++p) {
        VkComponentSwizzle v = in[p];
        if (v == VK_COMPONENT_SWIZZLE_IDENTITY) {
            v = static_cast<VkComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + p);
        }
        if (v >= VK_COMPONENT_SWIZZLE_R && v <= VK_COMPONENT_SWIZZLE_A) {
            v = remap[v - VK_COMPONENT_SWIZZLE_R];
        }
        out[p] = v;
    }
    return {out[0], out[1], out[2], out[3]};
}

} // namespace

DeviceTexFormat ResolveDeviceFormat(FormatQuery& q, u32 nvn_format) {
    DeviceTexFormat r;
    const TexFormat* f = FindTexFormat(nvn_format);
    r.fmt = f;
    if (!f) {
        r.reason = "not an NVN format value";
        return r;
    }
    if (f->IsVertexOnly()) {
        r.reason = "vertex-only format: no texture (TIC) format exists for it";
        return r;
    }

    VkFormat image = f->image;
    VkFormat view = f->view;
    VkComponentMapping swizzle = f->view_swizzle;
    Emulation emu = f->emulation;
    u32 host_bw = f->block_w, host_bh = f->block_h, host_bytes = f->bytes_per_block, stencil_bytes = 0;
    const bool depth_stencil = f->IsDepthStencil();
    bool emulated_ok = true; // false when the substitute needs a decoder that does not exist

    auto feats = [&](VkFormat fm) { return q.OptimalFeatures(fm); };
    auto native_ok = [&] {
        if (!HasAll(feats(image), kBasicFeatures)) {
            return false;
        }
        if (view != image && !HasAll(feats(view), VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
            return false;
        }
        return true;
    };

    if (f->Has(Astc)) {
        if (!q.astc_ldr || !native_ok()) {
            emu = Emulation::AstcToRgba8;
            image = VK_FORMAT_R8G8B8A8_UNORM;
            view = f->HasSrgbView() ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
            host_bw = host_bh = 1;
            host_bytes = 4;
        }
    } else if (f->Has(Bc)) {
        if (!q.bc || !native_ok()) {
            const bool hdr = f->Has(Float);
            emu = hdr ? Emulation::Bc6hToRgba16F : Emulation::BcToRgba8;
            image = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
            view = hdr ? image : (f->HasSrgbView() ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
            host_bw = host_bh = 1;
            host_bytes = hdr ? 8 : 4;
            emulated_ok = kBcEmulationImplemented;
        }
    } else if (depth_stencil) {
        const VkFormatFeatureFlags ds = kBasicFeatures | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
        if (f->emulation == Emulation::D24S8ToD24S8Planar) {
            host_bytes = 4; // X8_D24 plane; the S8 plane follows
            stencil_bytes = 1;
            if (!HasAll(feats(image), ds)) {
                emu = Emulation::D24S8ToD32S8;
                image = view = VK_FORMAT_D32_SFLOAT_S8_UINT;
            }
        } else if (f->emulation == Emulation::D32S8ToD32S8Planar) {
            host_bytes = 4;
            stencil_bytes = 1;
        } else if (image == VK_FORMAT_X8_D24_UNORM_PACK32 && !HasAll(feats(image), ds)) {
            emu = Emulation::D24ToD32;
            image = view = VK_FORMAT_D32_SFLOAT;
        }
    } else if (!native_ok()) {
        // Optional 16-bit packed formats: same bits through a sibling format and a channel remap.
        for (const Sibling& s : kSiblings) {
            if (s.from == image && HasAll(feats(s.to), kBasicFeatures)) {
                image = view = s.to;
                swizzle = ComposeSwizzle(swizzle, s.remap);
                break;
            }
        }
    }

    r.emulation = emu;
    r.storage_image = image;
    r.storage_view = view;
    r.view_swizzle = swizzle;
    r.host_block_w = static_cast<u8>(host_bw);
    r.host_block_h = static_cast<u8>(host_bh);
    r.host_bytes_per_block = static_cast<u8>(host_bytes);
    r.host_stencil_bytes = static_cast<u8>(stencil_bytes);
    r.aspect = f->aspect;

    const VkFormatFeatureFlags image_feat = feats(image);
    if (!HasAll(image_feat, kBasicFeatures) ||
        (view != image && !HasAll(feats(view), VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))) {
        r.reason = "device lacks sampled/transfer support for the image format";
        return r;
    }
    if (depth_stencil && !(image_feat & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        r.reason = "device lacks depth/stencil attachment support for the image format";
        return r;
    }
    if (!emulated_ok) {
        r.reason = "no decoder for the BC emulation format exists (device lacks BC)";
        return r;
    }

    // ---- usage / create flags ------------------------------------------------------------------------
    // Candidates from most to least capable; the first one the device accepts wins (checked with
    // vkGetPhysicalDeviceImageFormatProperties2 on the exact flags/usage/view list).
    const VkImageUsageFlags base_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkFormat uint_view = depth_stencil ? VK_FORMAT_UNDEFINED : UintViewFor(host_bytes);
    const bool block_compressed = f->Has(Compressed) && host_bw > 1;
    VkImageUsageFlags attach_bit = 0;
    if (depth_stencil) {
        attach_bit = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else if (!block_compressed && HasAll(image_feat, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) &&
               (view == image || HasAll(feats(view), VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))) {
        attach_bit = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    const bool storage_direct = !depth_stencil && !block_compressed && HasAll(image_feat, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
    const VkImageCreateFlags srgb_flags = (view != image) ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;

    // The unsigned-integer view is the way compute shaders write raw texel/block bytes (block-linear deswizzle, ASTC
    // decode) into every colour image, including compressed ones (BLOCK_TEXEL_VIEW_COMPATIBLE) and formats without
    // storage support (EXTENDED_USAGE: usage allowed because the uint view supports it).
    struct Candidate {
        VkImageUsageFlags usage;
        VkImageCreateFlags flags;
        bool with_uint;
    };
    std::array<Candidate, 4> candidates{};
    u32 ncand = 0;
    auto add_uint = [&](VkImageUsageFlags attach) {
        if (uint_view == VK_FORMAT_UNDEFINED) {
            return;
        }
        VkImageCreateFlags uflags = srgb_flags | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (block_compressed) {
            uflags |= VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
        }
        if (!storage_direct) {
            uflags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }
        candidates[ncand++] = {base_usage | attach | VK_IMAGE_USAGE_STORAGE_BIT, uflags, true};
    };
    if (attach_bit) {
        add_uint(attach_bit);
        candidates[ncand++] = {base_usage | attach_bit | (storage_direct ? VK_IMAGE_USAGE_STORAGE_BIT : 0), srgb_flags, false};
    }
    add_uint(0);
    candidates[ncand++] = {base_usage | (storage_direct ? VK_IMAGE_USAGE_STORAGE_BIT : 0), srgb_flags, false};

    for (u32 i = 0; i < ncand; ++i) {
        const Candidate& c = candidates[i];
        std::array<VkFormat, 3> views{image};
        u32 nviews = 1;
        if (view != image) {
            views[nviews++] = view;
        }
        if (c.with_uint) {
            views[nviews++] = uint_view;
        }
        const std::span<const VkFormat> list = nviews > 1 ? std::span<const VkFormat>{views.data(), nviews}
                                                          : std::span<const VkFormat>{};
        if (q.ImageSupported(image, c.flags, c.usage, list)) {
            r.usage = c.usage;
            r.create_flags = c.flags;
            r.uint_view = c.with_uint ? uint_view : VK_FORMAT_UNDEFINED;
            r.storage_via_uint_view = c.with_uint && !storage_direct;
            r.supported = true;
            return r;
        }
    }
    r.reason = "device rejects the image format with the required usage/flags";
    return r;
}

namespace {

class ContextQuery final : public FormatQuery {
public:
    explicit ContextQuery(Context& c) : ctx(c) {
        astc_ldr = c.caps.astc_ldr;
        bc = c.caps.bc;
    }
    VkFormatFeatureFlags OptimalFeatures(VkFormat format) override {
        VkFormatProperties props;
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, format, &props);
        return props.optimalTilingFeatures;
    }
    bool ImageSupported(VkFormat image_format, VkImageCreateFlags flags, VkImageUsageFlags usage,
                        std::span<const VkFormat> views) override {
        VkImageFormatListCreateInfo list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
        info.format = image_format;
        info.type = VK_IMAGE_TYPE_2D;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage;
        info.flags = flags;
        if (!views.empty()) {
            list.viewFormatCount = static_cast<u32>(views.size());
            list.pViewFormats = views.data();
            info.pNext = &list;
        }
        VkImageFormatProperties2 props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
        return vkGetPhysicalDeviceImageFormatProperties2(ctx.physical_device, &info, &props) == VK_SUCCESS;
    }

private:
    Context& ctx;
};

struct DeviceCache {
    VkPhysicalDevice physical_device{};
    VkDevice device{};
    bool astc{}, bc{};
    std::unordered_map<u32, DeviceTexFormat> map;
};

std::mutex g_cache_mutex;
std::unordered_map<const Context*, DeviceCache> g_caches;

} // namespace

void ReleaseDeviceFormatCache(const Context& ctx) {
    std::scoped_lock lock{g_cache_mutex};
    g_caches.erase(&ctx);
}

DeviceTexFormat ResolveDeviceFormat(Context& ctx, u32 nvn_format) {
    std::scoped_lock lock{g_cache_mutex};
    DeviceCache& cache = g_caches[&ctx];
    if (cache.device != ctx.device || cache.physical_device != ctx.physical_device || cache.astc != ctx.caps.astc_ldr ||
        cache.bc != ctx.caps.bc) {
        // First use, or a new Context at the address of a destroyed one.
        cache = DeviceCache{ctx.physical_device, ctx.device, ctx.caps.astc_ldr, ctx.caps.bc, {}};
    }
    if (auto it = cache.map.find(nvn_format); it != cache.map.end()) {
        return it->second;
    }
    ContextQuery query{ctx};
    DeviceTexFormat r = ResolveDeviceFormat(query, nvn_format);
    if (!r.supported && r.fmt && !r.fmt->IsVertexOnly()) {
        NVNVK_LOG_ERROR("texture format %s (NVN 0x%X) is unusable on %s: %s (image %d view %d, emulation %s)", r.fmt->name,
                        nvn_format, ctx.caps.device_name.c_str(), r.reason ? r.reason : "?",
                        static_cast<int>(r.storage_image), static_cast<int>(r.storage_view), EmulationName(r.emulation));
    } else if (r.supported && r.emulation != Emulation::None) {
        NVNVK_LOG_INFO("texture format %s is emulated on %s: %s (image VkFormat %d)", r.fmt->name,
                       ctx.caps.device_name.c_str(), EmulationName(r.emulation), static_cast<int>(r.storage_image));
    }
    cache.map.emplace(nvn_format, r);
    return r;
}

} // namespace NvnVk::Tex
