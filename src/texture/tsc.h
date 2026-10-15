// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Enum names/values and the field semantics follow yuzu/Eden video_core/textures/texture.h (and maxwell_to_vk.cpp for
// the sampler rules):
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Maxwell texture sampler control (TSC) descriptor: the 32-byte record NVN writes into the sampler pool
// (nvnSamplerPoolRegisterSampler); bits 20..31 of a texture handle index it.
//
// Bit layout: written from scratch, verified against deko3d source/maxwell/texture_sampler_control_block.h (zlib,
// fincs / devkitPro; originally envytools g80_texture.xml) and Eden/yuzu video_core/textures/texture.h TSCEntry
// (GPL-2.0-or-later, Copyright 2018 yuzu Emulator Project). The tests re-derive every field with explicit shifts.
// Encode(Parse(x)) == x for all 256 bits (unknown bits are kept in reserved_*).

#pragma once

#include <array>

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

/// 3 bit address mode; hardware order (also deko3d DkWrapMode, Eden Tegra::Texture::WrapMode).
enum class TscWrapMode : u8 {
    WRAP = 0,                      ///< NVN REPEAT
    MIRROR = 1,                    ///< NVN MIRRORED_REPEAT
    CLAMP_TO_EDGE = 2,             ///< NVN CLAMP_TO_EDGE
    BORDER = 3,                    ///< NVN CLAMP_TO_BORDER
    CLAMP = 4,                     ///< NVN CLAMP (GL_CLAMP: clamp, border blended by linear filters)
    MIRROR_ONCE_CLAMP_TO_EDGE = 5, ///< NVN MIRROR_CLAMP_TO_EDGE
    MIRROR_ONCE_BORDER = 6,        ///< NVN MIRROR_CLAMP_TO_BORDER
    MIRROR_ONCE_CLAMP_OGL = 7,     ///< NVN MIRROR_CLAMP (GL_MIRROR_CLAMP_EXT)
};

/// 3 bit depth compare function (NVN CompareFunc - 1).
enum class TscCompareFunc : u8 {
    NEVER = 0,
    LESS = 1,
    EQUAL = 2,
    LESS_EQUAL = 3,
    GREATER = 4,
    NOT_EQUAL = 5,
    GREATER_EQUAL = 6,
    ALWAYS = 7,
};

/// 2 bit mag/min filter. 0 and 3 are invalid but round-trip.
enum class TscFilter : u8 { NEAREST = 1, LINEAR = 2 };
/// 2 bit mip filter. 0 is invalid but round-trips.
enum class TscMipFilter : u8 { NONE = 1, NEAREST = 2, LINEAR = 3 };
enum class TscReduction : u8 { WEIGHTED_AVERAGE = 0, MIN = 1, MAX = 2 };

using TscBytes = std::array<u8, 32>;

struct TscDescriptor {
    // ---- word 0
    TscWrapMode wrap_u{}, wrap_v{}, wrap_p{};
    bool depth_compare{};              ///< bit 9
    TscCompareFunc depth_compare_func{}; ///< [10:13]
    bool srgb_conversion{};            ///< bit 13 (deko3d sets it always)
    u8 font_filter_width{};            ///< [14:17]
    u8 font_filter_height{};           ///< [17:20]
    u8 max_anisotropy{};               ///< [20:23], ratio code: 0..7 = 1,2,4,6,8,10,12,16 (see AnisotropyRatio)
    u32 reserved_w0{};                 ///< unknown bits [23:32] in place

    // ---- word 1
    TscFilter mag_filter{};            ///< [0:2]
    TscFilter min_filter{};            ///< [4:6]
    TscMipFilter mip_filter{};         ///< [6:8]
    bool cubemap_anisotropy{};         ///< bit 8
    bool cubemap_interface_filtering{};///< bit 9: seamless cube map edges
    TscReduction reduction_filter{};   ///< [10:12]
    u16 mip_lod_bias{};                ///< [12:25] 13 bit two's complement, 1/256 units
    bool float_coord_normalization{};  ///< bit 25
    u8 trilin_opt{};                   ///< [26:31] "lod snap" index (see LodSnapForTrilinOpt)
    u32 reserved_w1{};                 ///< unknown bits 2,3,31 in place

    // ---- word 2
    u16 min_lod_clamp{};               ///< [0:12], 4.8 fixed point (value / 256)
    u16 max_lod_clamp{};               ///< [12:24]
    u8 srgb_border_color_r{};          ///< [24:32]

    // ---- word 3
    u8 srgb_border_color_g{};          ///< [12:20]
    u8 srgb_border_color_b{};          ///< [20:28]
    u32 reserved_w3{};                 ///< unknown bits [0:12] and [28:32] in place

    // ---- words 4..7: raw border colour words (the hardware reinterprets them as float or integer per format)
    std::array<u32, 4> border_color{};

    [[nodiscard]] static TscDescriptor Parse(const u8 (&bytes)[32]);
    [[nodiscard]] static TscDescriptor Parse(const TscBytes& bytes);
    [[nodiscard]] TscBytes Encode() const;
    bool operator==(const TscDescriptor&) const = default;

    /// Anisotropy ratio of the max_anisotropy code (1,2,4,6,8,10,12,16). NB: Eden computes 1 << code instead, which
    /// matches only codes 0..2; deko3d/envytools define the table below.
    [[nodiscard]] u32 AnisotropyRatio() const;
    [[nodiscard]] float MinLod() const { return static_cast<float>(min_lod_clamp) / 256.0f; }
    [[nodiscard]] float MaxLod() const { return static_cast<float>(max_lod_clamp) / 256.0f; }
    /// Signed LOD bias (1/256 units, sign extended) as float.
    [[nodiscard]] float LodBias() const;
    /// The bias baked into mip_lod_bias by the trilinear optimisation: LodSnapForTrilinOpt(trilin_opt).
    [[nodiscard]] float TrilinOptOffset() const;
};

/// Hardware code for a max anisotropy ratio (deko3d dkSamplerDescriptorInitialize table over round(ratio) in 1..16).
[[nodiscard]] u8 AnisotropyCodeFromRatio(float ratio);
/// deko3d's lodSnapTable: the (negative) LOD offset the trilinear-optimisation index `i` (0..31) stands for.
[[nodiscard]] float LodSnapForTrilinOpt(u32 index);
/// Index (0..31) whose snap value is the first with -table[i] >= snap (deko3d's search); `snap` clamped to >= 0.
[[nodiscard]] u32 TrilinOptFromLodSnap(float snap);
/// sRGB encode a linear float into 8 bits (deko3d floatToSrgb8) for the srgb_border_color_* fields.
[[nodiscard]] u8 FloatToSrgb8(float linear);

} // namespace NvnVk::Tex
