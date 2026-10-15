// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Enum names/values and the field semantics follow yuzu/Eden video_core/textures/texture.h (and maxwell_to_vk.cpp for
// the sampler rules):
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Sampler state -> VkSamplerCreateInfo.
//
// SamplerDesc is a neutral description that is filled either from a TSC (SamplerDescFromTsc: what the game's real
// driver would have written / what a descriptor read from pool memory means) or from the parameters of an NVN
// sampler builder (SamplerDescFromNvn). MapSampler() is a pure function (it only reads its arguments, plus a
// once-per-feature error log when it has to approximate) producing the Vulkan create info.
//
// Semantics decided here (cross-checked against Eden's renderer_vulkan/maxwell_to_vk.cpp Sampler:: and
// vk_texture_cache.cpp Sampler::Sampler, GPL-2.0-or-later, Copyright yuzu/Eden Emulator Project; deko3d
// tsc_generate.cpp for the TSC encoding):
//
// Wrap modes (hardware TscWrapMode <- NVN WrapMode):
//   WRAP                      -> REPEAT                      (NVN REPEAT)
//   MIRROR                    -> MIRRORED_REPEAT             (NVN MIRRORED_REPEAT)
//   CLAMP_TO_EDGE             -> CLAMP_TO_EDGE               (NVN CLAMP_TO_EDGE)
//   BORDER                    -> CLAMP_TO_BORDER             (NVN CLAMP_TO_BORDER)
//   CLAMP (GL_CLAMP)          -> CLAMP_TO_BORDER when mag_filter is LINEAR, else CLAMP_TO_EDGE. GL_CLAMP clamps the
//                                coordinate but a linear filter at the edge blends in the border colour; nearest never
//                                reaches it. This is Eden's rule (it keys on the mag filter); min filter is ignored.
//   MIRROR_ONCE_CLAMP_TO_EDGE -> MIRROR_CLAMP_TO_EDGE        (NVN MIRROR_CLAMP_TO_EDGE; needs samplerMirrorClampToEdge,
//                                else CLAMP_TO_EDGE + error log)
//   MIRROR_ONCE_CLAMP_OGL     -> MIRROR_CLAMP_TO_EDGE        (NVN MIRROR_CLAMP = GL_MIRROR_CLAMP_EXT; Eden does the
//                                same; differs from the real thing only by border blending at the edge)
//   MIRROR_ONCE_BORDER        -> MIRROR_CLAMP_TO_EDGE        (NVN MIRROR_CLAMP_TO_BORDER; Vulkan has no such mode:
//                                approximated, error log once, SamplerMapInfo::wrap_approximated)
//
// Filters: Vulkan has no "mip filter NONE": mip_filter NONE becomes mipmapMode NEAREST with minLod 0 / maxLod 0.25
// (the spec-recommended GL emulation, also Eden's); the descriptor's lod clamps are then irrelevant.
// Anisotropy: enabled when ratio > 1 and the device supports it, clamped to the device maximum.
// LOD bias: clamped to +-maxSamplerLodBias. Compare: enable + op. Reduction MIN/MAX needs samplerFilterMinmax and is
// dropped (error log, info.reduction_dropped) when unsupported or when compare is enabled (VUID
// VkSamplerCreateInfo-compareEnable-01423).
//
// Border colour (only consulted when an effective address mode is CLAMP_TO_BORDER):
//   1. colour exactly (0,0,0,0) / (0,0,0,1) / (1,1,1,1) (float: by value; int: by value) -> the matching standard
//      Vulkan colour of the matching type (FLOAT_* for float kind, INT_* for int/uint kind): no extension needed, no
//      custom-border-sampler budget used.
//   2. any other colour and caps.custom_border_color -> *_CUSTOM_EXT + VkSamplerCustomBorderColorCreateInfoEXT with
//      format UNDEFINED (the raw 4 words are copied, float or int per kind).
//   3. any other colour without the extension -> nearest standard colour (error log once, info.border_approximated):
//      float kind: alpha < 0.5 -> transparent black, else white if the mean of r,g,b > 0.5 else opaque black;
//      int/uint kind: alpha == 0 -> transparent black, else white if any of r,g,b != 0 else opaque black.
// The TSC's second, sRGB-encoded border colour (srgb_border_color_r/g/b: what the hardware uses for sRGB views) has no
// Vulkan counterpart in a view-independent sampler and is ignored. The sampler is bound to ONE border type: an
// integer-format view needs the INT variant (set border_kind accordingly and create a second sampler).

#pragma once

#include <array>
#include <optional>

#include "nvn_vk_types.h"
#include "nvn_vk_vulkan.h"
#include "texture/tsc.h"

namespace NvnVk {
class Context;
}

namespace NvnVk::Tex {

enum class SamplerFilter : u8 { NEAREST, LINEAR };
enum class SamplerMipFilter : u8 { NONE, NEAREST, LINEAR };
/// How the raw border words are to be read.
enum class BorderKind : u8 { FLOAT = 0, INT = 1, UINT = 2 };

struct SamplerDesc {
    SamplerFilter min_filter{SamplerFilter::NEAREST};
    SamplerFilter mag_filter{SamplerFilter::NEAREST};
    SamplerMipFilter mip_filter{SamplerMipFilter::NONE};
    std::array<TscWrapMode, 3> wrap{TscWrapMode::WRAP, TscWrapMode::WRAP, TscWrapMode::WRAP}; ///< s, t, r
    bool compare_enable{};
    TscCompareFunc compare_func{TscCompareFunc::LESS};
    float max_anisotropy{1.0f};     ///< ratio, 1 = off
    float lod_bias{0.0f};
    float lod_min{0.0f};
    float lod_max{1000.0f};
    float lod_snap{0.0f};           ///< NVN lod snap (only the TSC trilinear-optimisation field uses it)
    std::array<u32, 4> border{};    ///< raw bits r, g, b, a
    BorderKind border_kind{BorderKind::FLOAT};
    TscReduction reduction{TscReduction::WEIGHTED_AVERAGE};
    bool cubemap_seamless{true};

    bool operator==(const SamplerDesc&) const = default;
};

/// The parameters of an NVN sampler builder, field for field what Guest::SamplerBuilderData stores (values are the raw
/// NVN enum numbers of nvn_types.h: Nvn::MinFilter, MagFilter, WrapMode, CompareMode, CompareFunc, SamplerReduction).
struct NvnSamplerParams {
    float lod_bias{0.0f};
    float lod_min{0.0f};
    float lod_max{1000.0f};
    float lod_snap{0.0f};
    float max_anisotropy{1.0f};
    u32 border[4]{};
    u8 min_filter{};     ///< Nvn::MinFilter
    u8 mag_filter{};     ///< Nvn::MagFilter
    u8 wrap[3]{};        ///< Nvn::WrapMode s, t, r
    u8 compare_mode{};   ///< Nvn::CompareMode
    u8 compare_func{};   ///< Nvn::CompareFunc (only validated when compare_mode enables it)
    u8 reduction{};      ///< Nvn::SamplerReduction
    u8 border_kind{};    ///< 0 float, 1 int, 2 uint
};

/// nullopt (logged once per kind) for values outside the NVN enums.
[[nodiscard]] std::optional<SamplerDesc> SamplerDescFromNvn(const NvnSamplerParams& params);
/// NVN WrapMode (nvn_types.h numbering) -> hardware wrap mode; nullopt for invalid values.
[[nodiscard]] std::optional<TscWrapMode> TscWrapFromNvn(u32 nvn_wrap_mode);
/// NVN CompareFunc (1..8) -> hardware compare function; nullopt for invalid values.
[[nodiscard]] std::optional<TscCompareFunc> TscCompareFromNvn(u32 nvn_compare_func);

/// What a TSC means. A TSC does not say whether its border words are float or integer: the caller decides (FLOAT for
/// float/normalised views, INT/UINT for integer views).
[[nodiscard]] SamplerDesc SamplerDescFromTsc(const TscDescriptor& tsc, BorderKind border_kind = BorderKind::FLOAT);
/// What nvnSamplerPoolRegisterSampler writes (deko3d dkSamplerDescriptorInitialize: lod clamps limited to 0..15,
/// srgb_conversion/font filters/cubemap bits set like the real driver, sRGB border derived from a float border).
[[nodiscard]] TscDescriptor TscFromSamplerDesc(const SamplerDesc& desc);

/// Device capabilities MapSampler depends on.
struct SamplerCaps {
    bool anisotropy{};            ///< samplerAnisotropy
    float max_anisotropy{1.0f};   ///< limits.maxSamplerAnisotropy
    float max_lod_bias{2.0f};     ///< limits.maxSamplerLodBias (the spec minimum is 2)
    bool custom_border_color{};   ///< VK_EXT_custom_border_color with customBorderColors + customBorderColorWithoutFormat
    bool reduction{};             ///< samplerFilterMinmax (VK_EXT_sampler_filter_minmax / 1.2)
    bool mirror_clamp_to_edge{};  ///< samplerMirrorClampToEdge
    bool non_seamless_cube_map{}; ///< VK_EXT_non_seamless_cube_map enabled on the device
};

/// Queries physical-device features/limits of `ctx` (custom border colour from Context::caps).
[[nodiscard]] SamplerCaps QuerySamplerCaps(Context& ctx);

/// What MapSampler had to approximate (all false = exact translation).
struct SamplerMapInfo {
    bool uses_custom_border{};     ///< the create info carries *_CUSTOM_EXT (one of the device's limited slots)
    bool border_used{};            ///< an effective address mode is CLAMP_TO_BORDER at all
    bool border_approximated{};
    bool wrap_approximated{};
    bool reduction_dropped{};
    bool aniso_limited{};          ///< anisotropy disabled/clamped by the device
    bool lod_bias_clamped{};
    bool non_seamless_dropped{};
    [[nodiscard]] bool Exact() const {
        return !border_approximated && !wrap_approximated && !reduction_dropped && !non_seamless_dropped;
    }
};

/// Pure translation. `custom_border` / `reduction` are caller-provided storage that is initialised and linked into the
/// returned create info's pNext chain only when needed (both must stay alive until vkCreateSampler returns).
[[nodiscard]] VkSamplerCreateInfo MapSampler(const SamplerDesc& desc, const SamplerCaps& caps,
                                            VkSamplerCustomBorderColorCreateInfoEXT* custom_border,
                                            VkSamplerReductionModeCreateInfo* reduction,
                                            SamplerMapInfo* info = nullptr);

} // namespace NvnVk::Tex
