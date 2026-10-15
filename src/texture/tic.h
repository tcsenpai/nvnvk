// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Enum names/values and the field semantics follow yuzu/Eden video_core/textures/texture.h (and maxwell_to_vk.cpp for
// the sampler rules):
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Maxwell (Tegra X1) texture image control (TIC) descriptor: the 32-byte record NVN writes into the texture pool
// (nvnTexturePoolRegisterTexture / RegisterImage) and the shaders' bound/bindless texture handles index (low 20
// bits of the handle).
//
// Bit layout: written from scratch and verified against two independent definitions (the test re-derives every field
// with explicit shifts from Eden's TICEntry): deko3d source/maxwell/texture_image_control_block.h (zlib, fincs /
// devkitPro) and Eden/yuzu video_core/textures/texture.h (GPL-2.0-or-later, Copyright 2018 yuzu Emulator Project;
// the field names/values of the enums below follow it). Both derive from envytools gm200_texture.xml.
//
// TicDescriptor is the pure parsed form; Parse() -> Encode() is lossless for all 256 bits (reserved bits are kept
// in `reserved_*`, the colour-key overlay of word 7 in `color_key_value`).
//
// The second half of this header is the table NVN format <-> (hardware image format, component types, swizzle)
// that the real driver produces for each texture-capable NVNformat. It is derived from deko3d's NVN-like format
// table (source/maxwell/format_traits.inc, which maps DkImageFormat ~1:1 onto NVNformat; zlib) and cross-checked
// against Eden's PixelFormatFromTextureInfo (video_core/texture_cache/format_lookup_table.cpp): every NVN row but
// RGB32UI/RGB32I is a key Eden decodes, and Eden's extra depth keys are accepted by the reverse lookup.

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>

#include "catalog/nvn_types.h"
#include "nvn_vk_types.h"

namespace NvnVk::Tex {

// ===== hardware enums =====================================================================================

/// TIC word 0 bits 0..6. Names follow envytools/Eden (MSB-first channel order: A8B8G8R8 = R in the low byte, i.e.
/// NVN RGBA8; deko3d calls the same 0x08 `A8R8G8B8`). Any 7-bit value is representable (unknown values round-trip).
enum class ImageFormat : u8 {
    R32_G32_B32_A32 = 0x01,
    R32_G32_B32 = 0x02,
    R16_G16_B16_A16 = 0x03,
    R32_G32 = 0x04,
    R32_B24G8 = 0x05,
    ETC2_RGB = 0x06,
    X8B8G8R8 = 0x07,
    A8B8G8R8 = 0x08,
    A2B10G10R10 = 0x09,
    ETC2_RGB_PTA = 0x0A,
    ETC2_RGBA = 0x0B,
    R16_G16 = 0x0C,
    G8R24 = 0x0D,
    G24R8 = 0x0E,
    R32 = 0x0F,
    BC6H_SF16 = 0x10,
    BC6H_UF16 = 0x11,
    A4B4G4R4 = 0x12,
    A5B5G5R1 = 0x13,
    A1B5G5R5 = 0x14,
    B5G6R5 = 0x15,
    B6G5R5 = 0x16,
    BC7U = 0x17,
    G8R8 = 0x18,
    EAC = 0x19,
    EACX2 = 0x1A,
    R16 = 0x1B,
    Y8_VIDEO = 0x1C,
    R8 = 0x1D,
    G4R4 = 0x1E,
    R1 = 0x1F,
    E5B9G9R9_SHAREDEXP = 0x20,
    BF10GF11RF11 = 0x21,
    G8B8G8R8 = 0x22,
    B8G8R8G8 = 0x23,
    DXT1 = 0x24,
    DXT23 = 0x25,
    DXT45 = 0x26,
    DXN1 = 0x27,
    DXN2 = 0x28,
    Z24S8 = 0x29,
    X8Z24 = 0x2A,
    S8Z24 = 0x2B,
    X4V4Z24__COV4R4V = 0x2C,
    X4V4Z24__COV8R8V = 0x2D,
    V8Z24__COV4R12V = 0x2E,
    ZF32 = 0x2F,
    ZF32_X24S8 = 0x30,
    X8Z24_X20V4S8__COV4R4V = 0x31,
    X8Z24_X20V4S8__COV8R8V = 0x32,
    ZF32_X20V4X8__COV4R4V = 0x33,
    ZF32_X20V4X8__COV8R8V = 0x34,
    ZF32_X20V4S8__COV4R4V = 0x35,
    ZF32_X20V4S8__COV8R8V = 0x36,
    X8Z24_X16V8S8__COV4R12V = 0x37,
    ZF32_X16V8X8__COV4R12V = 0x38,
    ZF32_X16V8S8__COV4R12V = 0x39,
    Z16 = 0x3A,
    V8Z24__COV8R24V = 0x3B,
    X8Z24_X16V8S8__COV8R24V = 0x3C,
    ZF32_X16V8X8__COV8R24V = 0x3D,
    ZF32_X16V8S8__COV8R24V = 0x3E,
    ASTC_2D_4X4 = 0x40,
    ASTC_2D_5X5 = 0x41,
    ASTC_2D_6X6 = 0x42,
    ASTC_2D_8X8 = 0x44,
    ASTC_2D_10X10 = 0x45,
    ASTC_2D_12X12 = 0x46,
    ASTC_2D_5X4 = 0x50,
    ASTC_2D_6X5 = 0x51,
    ASTC_2D_8X6 = 0x52,
    ASTC_2D_10X8 = 0x53,
    ASTC_2D_12X10 = 0x54,
    ASTC_2D_8X5 = 0x55,
    ASTC_2D_10X5 = 0x56,
    ASTC_2D_10X6 = 0x57,
};

/// Per-channel interpretation (3 bits each: R, G, B, A). 0 is invalid but round-trips.
enum class ComponentType : u8 {
    SNORM = 1,
    UNORM = 2,
    SINT = 3,
    UINT = 4,
    SNORM_FORCE_FP16 = 5,
    UNORM_FORCE_FP16 = 6,
    FLOAT = 7,
};

/// What the shader's X/Y/Z/W component reads (3 bits each). 1 is invalid but round-trips.
enum class SwizzleSource : u8 {
    ZERO = 0,
    R = 2,
    G = 3,
    B = 4,
    A = 5,
    ONE_INT = 6,
    ONE_FLOAT = 7,
};

enum class TicHeaderVersion : u8 {
    ONE_D_BUFFER = 0,
    PITCH_COLOR_KEY = 1,
    PITCH = 2,
    BLOCK_LINEAR = 3,
    BLOCK_LINEAR_COLOR_KEY = 4,
};

/// "Resource view type" (texture_type, word 4 bits 23..26).
enum class ResourceViewType : u8 {
    _1D = 0,
    _2D = 1,
    _3D = 2,
    CUBE = 3,
    _1D_ARRAY = 4,
    _2D_ARRAY = 5,
    _1D_BUFFER = 6,
    _2D_NO_MIPMAP = 7,
    CUBE_ARRAY = 8,
};

enum class MsaaMode : u8 {
    MSAA_1X1 = 0,
    MSAA_2X1 = 1,
    MSAA_2X2 = 2,
    MSAA_4X2 = 3,
    MSAA_4X2_D3D = 4,
    MSAA_2X1_D3D = 5,
    MSAA_4X4 = 6,
    MSAA_2X2_VC4 = 8,
    MSAA_2X2_VC12 = 9,
    MSAA_4X2_VC8 = 10,
    MSAA_4X2_VC24 = 11,
};

enum class LodQuality : u8 { LOW = 0, HIGH = 1 };
enum class SectorPromotion : u8 { NONE = 0, TO_2V = 1, TO_2H = 2, TO_4 = 3 };
enum class BorderSize : u8 { ONE = 0, TWO = 1, FOUR = 2, EIGHT = 3, SAMPLER_COLOR = 7 };
enum class AnisoSpreadModifier : u8 { NONE = 0, ONE = 1, TWO = 2, SQRT = 3 };
enum class AnisoSpreadFunc : u8 { HALF = 0, ONE = 1, TWO = 2, MAX = 3 };
/// TIC-side max anisotropy ratio (same encoding as the TSC field).
enum class MaxAnisotropy : u8 {
    _1_TO_1 = 0,
    _2_TO_1 = 1,
    _4_TO_1 = 2,
    _6_TO_1 = 3,
    _8_TO_1 = 4,
    _10_TO_1 = 5,
    _12_TO_1 = 6,
    _16_TO_1 = 7,
};

/// Short name of a hardware image format ("A8B8G8R8"), nullptr for values the enum does not name.
[[nodiscard]] const char* ImageFormatName(ImageFormat format);

// ===== the descriptor ====================================================================================

using TicBytes = std::array<u8, 32>;

struct TicDescriptor {
    // ---- word 0
    ImageFormat format{};
    ComponentType r_type{}, g_type{}, b_type{}, a_type{};
    SwizzleSource x_source{}, y_source{}, z_source{}, w_source{};
    bool pack{}; ///< word 0 bit 31 (named `pack` by deko3d, unused by every writer we know)

    // ---- words 1, 2
    u64 address{};                 ///< 48 bit GPU virtual address (word1 | word2[0:16] << 32)
    u32 layer_base{};              ///< 11 bit view base layer: word4[16:19] | word2[16:21] << 3 | word2[29:32] << 8
    TicHeaderVersion header_version{};
    bool load_store_hint{};        ///< word2 bit 24 (deko3d: set when the view is used with load/store)
    u8 view_coherency_hash{};      ///< word2 [25:29]

    // ---- word 3 low half (meaning depends on header_version)
    // block linear (BLOCK_LINEAR, BLOCK_LINEAR_COLOR_KEY):
    u8 tile_width_log2{};          ///< gobs, [0:3]
    u8 tile_height_log2{};         ///< gobs, [3:6]
    u8 tile_depth_log2{};          ///< gobs, [6:9]
    u8 sparse_tile_width_log2{};   ///< [10:13]
    bool gob_3d{};                 ///< bit 13
    u16 reserved_w3_low{};         ///< unknown bits 9, 14, 15 in place (block linear only; 0 otherwise)
    // pitch linear (PITCH, PITCH_COLOR_KEY): word3[0:16] = pitch / 32
    u32 pitch{};                   ///< bytes, multiple of 32, < 2^21
    // 1D buffer: word3[0:16] are the high 16 bits of width-1 (see width_minus_one)

    // ---- word 3 high half
    bool lod_aniso_quality_2{};    ///< bit 16
    LodQuality lod_aniso_quality{};///< bit 17
    LodQuality lod_iso_quality{};  ///< bit 18
    AnisoSpreadModifier aniso_coarse_spread_modifier{}; ///< [19:21]
    u8 aniso_spread_scale{};       ///< [21:26]
    bool use_header_opt_control{}; ///< bit 26
    bool depth_texture{};          ///< bit 27
    u8 max_mip_level{};            ///< [28:32], highest level index of the image: levels = max_mip_level + 1

    // ---- word 4
    u32 width_minus_one{};         ///< word4[0:16]; for ONE_D_BUFFER also word3[0:16] << 16 (32 bit)
    u8 aniso_spread_max_log2{};    ///< [19:22]
    bool srgb_conversion{};        ///< bit 22
    ResourceViewType view_type{};  ///< [23:27]
    SectorPromotion sector_promotion{}; ///< [27:29]
    BorderSize border_size{};      ///< [29:32]

    // ---- word 5
    u32 height_minus_one{};        ///< [0:16]
    u32 depth_minus_one{};         ///< [16:30]: depth of 3D, layers of arrays (cube array: number of cubes)
    bool is_sparse{};              ///< bit 30
    bool normalized_coords{};      ///< bit 31

    // ---- word 6
    bool color_key_op{};           ///< bit 0
    u8 trilin_opt{};               ///< [1:6]
    u16 mip_lod_bias{};            ///< 13 bit two's complement, 1/256 units [6:19]
    u8 aniso_bias{};               ///< [19:23]
    AnisoSpreadFunc aniso_fine_spread_func{};   ///< [23:25]
    AnisoSpreadFunc aniso_coarse_spread_func{}; ///< [25:27]
    MaxAnisotropy max_anisotropy{};             ///< [27:30]
    AnisoSpreadModifier aniso_fine_spread_modifier{}; ///< [30:32]

    // ---- word 7 (colour-key header versions overlay the whole word with the key value)
    u32 color_key_value{};         ///< whole word 7; authoritative (and the only word-7 content) when IsColorKey()
    u8 view_min_mip_level{};       ///< [0:4]
    u8 view_max_mip_level{};       ///< [4:8]
    MsaaMode msaa_mode{};          ///< [8:12]
    u16 min_lod_clamp{};           ///< [12:24], 1/256 units
    u8 reserved_w7_high{};         ///< unknown bits [24:32]

    /// Parse every field from 32 little-endian bytes. Never fails: unknown/invalid values are preserved.
    [[nodiscard]] static TicDescriptor Parse(const u8 (&bytes)[32]);
    [[nodiscard]] static TicDescriptor Parse(const TicBytes& bytes);
    /// Inverse of Parse (fields are masked to their width; Parse(Encode(Parse(x))) == Parse(x) and
    /// Encode(Parse(x)) == x for every 32 byte x).
    [[nodiscard]] TicBytes Encode() const;

    bool operator==(const TicDescriptor&) const = default;

    // ---- derived values
    [[nodiscard]] bool IsBuffer() const { return header_version == TicHeaderVersion::ONE_D_BUFFER; }
    [[nodiscard]] bool IsPitchLinear() const {
        return header_version == TicHeaderVersion::PITCH || header_version == TicHeaderVersion::PITCH_COLOR_KEY;
    }
    [[nodiscard]] bool IsBlockLinear() const {
        return header_version == TicHeaderVersion::BLOCK_LINEAR ||
               header_version == TicHeaderVersion::BLOCK_LINEAR_COLOR_KEY;
    }
    [[nodiscard]] bool IsColorKey() const {
        return header_version == TicHeaderVersion::PITCH_COLOR_KEY ||
               header_version == TicHeaderVersion::BLOCK_LINEAR_COLOR_KEY;
    }
    /// Width in texels (1..2^32 for buffers, 1..65536 otherwise).
    [[nodiscard]] u64 Width() const { return static_cast<u64>(width_minus_one) + 1; }
    [[nodiscard]] u32 Height() const { return height_minus_one + 1; }
    [[nodiscard]] u32 Depth() const { return depth_minus_one + 1; }
    /// Mip levels of the image (max_mip_level + 1).
    [[nodiscard]] u32 MipLevels() const { return static_cast<u32>(max_mip_level) + 1; }
    /// Mip levels of the view (view_max - view_min + 1, 0 if the range is empty).
    [[nodiscard]] u32 ViewMipLevels() const {
        return view_max_mip_level >= view_min_mip_level ? view_max_mip_level - view_min_mip_level + 1u : 0u;
    }
    /// Array layers the view addresses: array types -> depth, cube -> 6, cube array -> depth * 6, others 1.
    [[nodiscard]] u32 Layers() const;
    /// Signed LOD bias in 1/256 units sign-extended to float.
    [[nodiscard]] float LodBias() const;
    [[nodiscard]] float MinLod() const { return static_cast<float>(min_lod_clamp) / 256.0f; }
    /// Anisotropy ratio of the max_anisotropy field (1,2,4,6,8,10,12,16).
    [[nodiscard]] u32 AnisotropyRatio() const;
    /// Samples per texel of msaa_mode (1,2,4,8,16); the VC (coverage) variants report their colour sample count.
    [[nodiscard]] u32 SampleCount() const;
};

// ===== NVNformat <-> TIC format ==========================================================================

/// One hardware format key: the image format and the four component types (+ the sRGB conversion flag).
struct TicFormatEntry {
    ImageFormat format{};
    ComponentType r{}, g{}, b{}, a{};
    bool srgb{};

    constexpr bool operator==(const TicFormatEntry&) const = default;
};

/// Everything the NVNformat contributes to a TIC.
struct TicFormat {
    TicFormatEntry key{};
    std::array<SwizzleSource, 4> swizzle{}; ///< x, y, z, w sources of an identity NVN swizzle (R,G,B,A)
};

/// One row of the NVN texture format table.
struct NvnTicRow {
    Nvn::Format nvn{};
    TicFormatEntry key{};
    std::array<SwizzleSource, 4> swizzle{}; ///< identity-swizzle sources (depth rows: the depth view)
    bool raw_int{};        ///< OneInt (not OneFloat) is the "1" of an NVN swizzle ONE (integer formats)
    bool depth{};          ///< sampled through the depth/stencil swizzle rules (Z16, Z24X8, ZF32, Z24S8, ZF32_X24S8)
    bool depth_is_d24{};   ///< depth row whose depth lives in the G component (Z24X8/Z24S8)
    bool reverse_preferred{true}; ///< NvnFormatFromTic prefers this row among rows with identical TIC contents
};

/// All 119 texture-capable NVNformats, in NVNformat enum order. Vertex-only formats (RGB8/RGB16/..., *_UI2F/_I2F),
/// RGB10A2SN/RGB10A2I (no hardware texture format) and NONE are absent.
[[nodiscard]] std::span<const NvnTicRow> NvnTicTable();
[[nodiscard]] const NvnTicRow* FindNvnTicRow(Nvn::Format format);

/// TIC format of `format` for an NVN view with identity swizzle. Depth/stencil formats follow deko3d's
/// dkImageDescriptorInitialize: the depth view reads G for Z24 variants and R otherwise, the stencil view the other
/// one; `w` is ONE_FLOAT for depth, the same channel for stencil. nullopt for formats that are not texture-capable.
[[nodiscard]] std::optional<TicFormat> TicFormatFromNvn(Nvn::Format format,
                                                       Nvn::TextureDepthStencilMode ds = Nvn::TextureDepthStencilMode::DEPTH);

/// Applies an NVN swizzle (R,G,B,A,ZERO,ONE per output component) on top of the format's identity swizzle, like the
/// driver does when it registers a texture/view. Depth formats ignore `swizzle` (hardware: the depth view is fixed).
[[nodiscard]] std::optional<TicFormat> TicFormatFromNvn(Nvn::Format format, Nvn::TextureDepthStencilMode ds,
                                                       const std::array<Nvn::TextureSwizzle, 4>& swizzle);

struct NvnFormatMatch {
    Nvn::Format format{};
    /// true: the swizzle equals the row's identity swizzle (or its stencil-view swizzle for depth rows);
    /// false: the TIC contents match a row, but the swizzle was changed by the user (the row is the best guess,
    /// ties between rows are resolved by the table order: RGBA before BGRA, color before depth, DEPTH24_STENCIL8
    /// before DEPTH24).
    bool exact{};
};

/// Reverse lookup: NVNformat whose TIC (format, component types, sRGB) matches, preferring the row whose swizzle
/// also matches. Also accepts the extra depth encodings other drivers emit (Eden's keys: Z16/X8Z24/Z32 with
/// integer G/B/A, S8Z24, G24R8, R32B24G8, Z24S8 with UINT B/A). nullopt when no NVNformat produces this key.
[[nodiscard]] std::optional<NvnFormatMatch> NvnFormatFromTic(const TicFormatEntry& key,
                                                            const std::array<SwizzleSource, 4>& swizzle);
[[nodiscard]] std::optional<NvnFormatMatch> NvnFormatFromTic(const TicDescriptor& tic);

// ===== building a TIC the way the NVN driver does ========================================================

/// Inputs of nvnTexturePoolRegisterTexture/RegisterImage for one texture + view (deko3d: dkImageDescriptorInitialize).
struct TicBuildParams {
    Nvn::Format format{};              ///< view format (the texture's unless the view overrides it)
    Nvn::TextureTarget target{Nvn::TextureTarget::_2D}; ///< view target
    Nvn::TextureDepthStencilMode ds_mode{Nvn::TextureDepthStencilMode::DEPTH};
    std::array<Nvn::TextureSwizzle, 4> swizzle{Nvn::TextureSwizzle::R, Nvn::TextureSwizzle::G, Nvn::TextureSwizzle::B,
                                               Nvn::TextureSwizzle::A};
    u64 gpu_address{};                 ///< address of layer 0 level 0 of the *texture*
    u32 width{1}, height{1};           ///< base level, in texels (1D: height ignored)
    u32 depth{1};                      ///< 3D depth, array layers (cubemap array: number of cubes), else ignored
    u32 levels{1};                     ///< mip levels of the texture
    u32 samples{0};                    ///< NVN sample count (0/1 = none, 2, 4, 8)
    bool pitch_linear{};               ///< NVN_TEXTURE_FLAGS_LINEAR
    u32 pitch{};                       ///< bytes, for pitch_linear
    u8 tile_height_log2{};             ///< gobs (log2) of the base level, block linear
    u8 tile_depth_log2{};              ///< gobs (log2) of the base level, block linear
    u64 layer_stride{};                ///< bytes between array layers (the view's min_layer offsets the address)
    u32 view_base_level{}, view_level_count{0};  ///< 0 count = all levels from base
    u32 view_base_layer{}, view_layer_count{0};  ///< 0 count = all layers from base (cube array: cubes*6)
    bool image{};                      ///< registered with RegisterImage (load/store use)
};

/// nullopt (after logging once) for formats without a TIC format or unsupported targets. Rectangle textures use the
/// 2D header with unnormalized coordinates; 2D-multisample targets use the 2D header with the msaa mode set.
[[nodiscard]] std::optional<TicDescriptor> BuildTic(const TicBuildParams& params);

} // namespace NvnVk::Tex
