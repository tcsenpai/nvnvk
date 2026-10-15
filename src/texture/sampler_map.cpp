// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// See sampler_map.h.

#include "texture/sampler_map.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>

#include "catalog/nvn_types.h"
#include "nvn_vk_context.h"
#include "nvn_vk_log.h"

namespace NvnVk::Tex {

namespace {

enum class Once : unsigned {
    Border,
    MirrorBorder,
    MirrorClampUnsupported,
    Reduction,
    ReductionWithCompare,
    Aniso,
    LodBias,
    NonSeamless,
    InvalidNvn,
    Count,
};
std::atomic<bool> g_once[static_cast<unsigned>(Once::Count)];

bool FirstTime(Once what) {
    return !g_once[static_cast<unsigned>(what)].exchange(true);
}

float AsFloat(u32 bits) {
    return std::bit_cast<float>(bits);
}

VkCompareOp MapCompare(TscCompareFunc f) {
    switch (f) {
    case TscCompareFunc::NEVER: return VK_COMPARE_OP_NEVER;
    case TscCompareFunc::LESS: return VK_COMPARE_OP_LESS;
    case TscCompareFunc::EQUAL: return VK_COMPARE_OP_EQUAL;
    case TscCompareFunc::LESS_EQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case TscCompareFunc::GREATER: return VK_COMPARE_OP_GREATER;
    case TscCompareFunc::NOT_EQUAL: return VK_COMPARE_OP_NOT_EQUAL;
    case TscCompareFunc::GREATER_EQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case TscCompareFunc::ALWAYS: return VK_COMPARE_OP_ALWAYS;
    }
    return VK_COMPARE_OP_ALWAYS;
}

VkFilter MapFilter(SamplerFilter f) {
    return f == SamplerFilter::LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

struct Wrap {
    VkSamplerAddressMode mode;
    bool approximated;
};

Wrap MapWrap(TscWrapMode mode, SamplerFilter mag, const SamplerCaps& caps) {
    switch (mode) {
    case TscWrapMode::WRAP: return {VK_SAMPLER_ADDRESS_MODE_REPEAT, false};
    case TscWrapMode::MIRROR: return {VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, false};
    case TscWrapMode::CLAMP_TO_EDGE: return {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, false};
    case TscWrapMode::BORDER: return {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, false};
    case TscWrapMode::CLAMP:
        return {mag == SamplerFilter::LINEAR ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                             : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                false};
    case TscWrapMode::MIRROR_ONCE_CLAMP_TO_EDGE:
    case TscWrapMode::MIRROR_ONCE_CLAMP_OGL:
    case TscWrapMode::MIRROR_ONCE_BORDER: {
        const bool approx = mode == TscWrapMode::MIRROR_ONCE_BORDER;
        if (approx && FirstTime(Once::MirrorBorder)) {
            NVNVK_LOG_ERROR("sampler wrap mode MIRROR_CLAMP_TO_BORDER has no Vulkan equivalent: using "
                            "MIRROR_CLAMP_TO_EDGE");
        }
        if (!caps.mirror_clamp_to_edge) {
            if (FirstTime(Once::MirrorClampUnsupported)) {
                NVNVK_LOG_ERROR("samplerMirrorClampToEdge unsupported by the device: mirror-clamp wrap modes use "
                                "CLAMP_TO_EDGE");
            }
            return {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, true};
        }
        return {VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE, approx};
    }
    }
    return {VK_SAMPLER_ADDRESS_MODE_REPEAT, true};
}

} // namespace

// ===== NVN -> neutral =====================================================================================

std::optional<TscWrapMode> TscWrapFromNvn(u32 mode) {
    using W = Nvn::WrapMode;
    switch (static_cast<W>(mode)) {
    case W::REPEAT: return TscWrapMode::WRAP;
    case W::MIRRORED_REPEAT: return TscWrapMode::MIRROR;
    case W::CLAMP_TO_EDGE: return TscWrapMode::CLAMP_TO_EDGE;
    case W::CLAMP_TO_BORDER: return TscWrapMode::BORDER;
    case W::CLAMP: return TscWrapMode::CLAMP;
    case W::MIRROR_CLAMP_TO_EDGE: return TscWrapMode::MIRROR_ONCE_CLAMP_TO_EDGE;
    case W::MIRROR_CLAMP_TO_BORDER: return TscWrapMode::MIRROR_ONCE_BORDER;
    case W::MIRROR_CLAMP: return TscWrapMode::MIRROR_ONCE_CLAMP_OGL;
    default: return std::nullopt;
    }
}

std::optional<TscCompareFunc> TscCompareFromNvn(u32 func) {
    using C = Nvn::CompareFunc;
    switch (static_cast<C>(func)) {
    case C::NEVER: return TscCompareFunc::NEVER;
    case C::LESS: return TscCompareFunc::LESS;
    case C::EQUAL: return TscCompareFunc::EQUAL;
    case C::LEQUAL: return TscCompareFunc::LESS_EQUAL;
    case C::GREATER: return TscCompareFunc::GREATER;
    case C::NOTEQUAL: return TscCompareFunc::NOT_EQUAL;
    case C::GEQUAL: return TscCompareFunc::GREATER_EQUAL;
    case C::ALWAYS: return TscCompareFunc::ALWAYS;
    default: return std::nullopt;
    }
}

std::optional<SamplerDesc> SamplerDescFromNvn(const NvnSamplerParams& p) {
    SamplerDesc d;
    bool ok = true;
    using M = Nvn::MinFilter;
    switch (static_cast<M>(p.min_filter)) {
    case M::NEAREST: d.min_filter = SamplerFilter::NEAREST; d.mip_filter = SamplerMipFilter::NONE; break;
    case M::LINEAR: d.min_filter = SamplerFilter::LINEAR; d.mip_filter = SamplerMipFilter::NONE; break;
    case M::NEAREST_MIPMAP_NEAREST: d.min_filter = SamplerFilter::NEAREST; d.mip_filter = SamplerMipFilter::NEAREST; break;
    case M::LINEAR_MIPMAP_NEAREST: d.min_filter = SamplerFilter::LINEAR; d.mip_filter = SamplerMipFilter::NEAREST; break;
    case M::NEAREST_MIPMAP_LINEAR: d.min_filter = SamplerFilter::NEAREST; d.mip_filter = SamplerMipFilter::LINEAR; break;
    case M::LINEAR_MIPMAP_LINEAR: d.min_filter = SamplerFilter::LINEAR; d.mip_filter = SamplerMipFilter::LINEAR; break;
    default: ok = false; break;
    }
    switch (static_cast<Nvn::MagFilter>(p.mag_filter)) {
    case Nvn::MagFilter::NEAREST: d.mag_filter = SamplerFilter::NEAREST; break;
    case Nvn::MagFilter::LINEAR: d.mag_filter = SamplerFilter::LINEAR; break;
    default: ok = false; break;
    }
    for (int i = 0; i < 3; ++i) {
        if (auto w = TscWrapFromNvn(p.wrap[i])) {
            d.wrap[i] = *w;
        } else {
            ok = false;
        }
    }
    switch (static_cast<Nvn::CompareMode>(p.compare_mode)) {
    case Nvn::CompareMode::NONE: d.compare_enable = false; break;
    case Nvn::CompareMode::COMPARE_R_TO_TEXTURE:
        d.compare_enable = true;
        if (auto f = TscCompareFromNvn(p.compare_func)) {
            d.compare_func = *f;
        } else {
            ok = false;
        }
        break;
    default: ok = false; break;
    }
    switch (static_cast<Nvn::SamplerReduction>(p.reduction)) {
    case Nvn::SamplerReduction::AVERAGE: d.reduction = TscReduction::WEIGHTED_AVERAGE; break;
    case Nvn::SamplerReduction::MIN: d.reduction = TscReduction::MIN; break;
    case Nvn::SamplerReduction::MAX: d.reduction = TscReduction::MAX; break;
    default: ok = false; break;
    }
    if (p.border_kind > 2) {
        ok = false;
    }
    if (!ok) {
        if (FirstTime(Once::InvalidNvn)) {
            NVNVK_LOG_ERROR("sampler builder holds invalid NVN enum values (min %u mag %u wrap %u/%u/%u compare %u/%u "
                            "reduction %u border kind %u)",
                            p.min_filter, p.mag_filter, p.wrap[0], p.wrap[1], p.wrap[2], p.compare_mode,
                            p.compare_func, p.reduction, p.border_kind);
        }
        return std::nullopt;
    }
    d.max_anisotropy = p.max_anisotropy;
    d.lod_bias = p.lod_bias;
    d.lod_min = p.lod_min;
    d.lod_max = p.lod_max;
    d.lod_snap = p.lod_snap;
    for (int i = 0; i < 4; ++i) {
        d.border[i] = p.border[i];
    }
    d.border_kind = static_cast<BorderKind>(p.border_kind);
    return d;
}

// ===== TSC <-> neutral ====================================================================================

SamplerDesc SamplerDescFromTsc(const TscDescriptor& t, BorderKind kind) {
    SamplerDesc d;
    d.min_filter = t.min_filter == TscFilter::LINEAR ? SamplerFilter::LINEAR : SamplerFilter::NEAREST;
    d.mag_filter = t.mag_filter == TscFilter::LINEAR ? SamplerFilter::LINEAR : SamplerFilter::NEAREST;
    switch (t.mip_filter) {
    case TscMipFilter::NEAREST: d.mip_filter = SamplerMipFilter::NEAREST; break;
    case TscMipFilter::LINEAR: d.mip_filter = SamplerMipFilter::LINEAR; break;
    default: d.mip_filter = SamplerMipFilter::NONE; break;
    }
    d.wrap = {t.wrap_u, t.wrap_v, t.wrap_p};
    d.compare_enable = t.depth_compare;
    d.compare_func = t.depth_compare_func;
    d.max_anisotropy = static_cast<float>(t.AnisotropyRatio());
    d.lod_bias = t.LodBias();
    d.lod_min = t.MinLod();
    d.lod_max = t.MaxLod();
    d.lod_snap = 0.0f;
    d.border = t.border_color;
    d.border_kind = kind;
    d.reduction = t.reduction_filter <= TscReduction::MAX ? t.reduction_filter : TscReduction::WEIGHTED_AVERAGE;
    d.cubemap_seamless = t.cubemap_interface_filtering;
    return d;
}

TscDescriptor TscFromSamplerDesc(const SamplerDesc& d) {
    const auto clampf = [](float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); };
    TscDescriptor t;
    const u32 snap = TrilinOptFromLodSnap(d.lod_snap);
    float lod_min = clampf(d.lod_min, 0.0f, 15.0f);
    float lod_max = clampf(d.lod_max, 0.0f, 15.0f);
    if (lod_max < lod_min) {
        lod_max = lod_min;
    }
    t.wrap_u = d.wrap[0];
    t.wrap_v = d.wrap[1];
    t.wrap_p = d.wrap[2];
    t.depth_compare = d.compare_enable;
    t.depth_compare_func = d.compare_func;
    t.srgb_conversion = true;
    t.font_filter_width = 1;
    t.font_filter_height = 1;
    t.max_anisotropy = AnisotropyCodeFromRatio(d.max_anisotropy);
    t.mag_filter = d.mag_filter == SamplerFilter::LINEAR ? TscFilter::LINEAR : TscFilter::NEAREST;
    t.min_filter = d.min_filter == SamplerFilter::LINEAR ? TscFilter::LINEAR : TscFilter::NEAREST;
    switch (d.mip_filter) {
    case SamplerMipFilter::NONE: t.mip_filter = TscMipFilter::NONE; break;
    case SamplerMipFilter::NEAREST: t.mip_filter = TscMipFilter::NEAREST; break;
    case SamplerMipFilter::LINEAR: t.mip_filter = TscMipFilter::LINEAR; break;
    }
    t.cubemap_anisotropy = true;
    t.cubemap_interface_filtering = d.cubemap_seamless;
    t.reduction_filter = d.reduction;
    const float bias = clampf(LodSnapForTrilinOpt(snap) + d.lod_bias, -15.0f, 15.0f);
    t.mip_lod_bias = static_cast<u16>(static_cast<u32>(static_cast<s32>(bias * 256.0f)) & 0x1FFFu);
    t.float_coord_normalization = false;
    t.trilin_opt = static_cast<u8>(snap);
    t.min_lod_clamp = static_cast<u16>(static_cast<u32>(lod_min * 256.0f));
    t.max_lod_clamp = static_cast<u16>(static_cast<u32>(lod_max * 256.0f));
    if (d.border_kind == BorderKind::FLOAT) {
        t.srgb_border_color_r = FloatToSrgb8(AsFloat(d.border[0]));
        t.srgb_border_color_g = FloatToSrgb8(AsFloat(d.border[1]));
        t.srgb_border_color_b = FloatToSrgb8(AsFloat(d.border[2]));
    }
    t.border_color = d.border;
    return t;
}

// ===== device caps ========================================================================================

SamplerCaps QuerySamplerCaps(Context& ctx) {
    SamplerCaps caps;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    vkGetPhysicalDeviceFeatures2(ctx.physical_device, &f2);
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &props);
    // The context enables every supported feature of these structs on the device (nvn_vk_context.cpp).
    caps.anisotropy = f2.features.samplerAnisotropy != VK_FALSE;
    caps.max_anisotropy = props.limits.maxSamplerAnisotropy;
    caps.max_lod_bias = props.limits.maxSamplerLodBias;
    caps.reduction = f12.samplerFilterMinmax != VK_FALSE;
    caps.mirror_clamp_to_edge = f12.samplerMirrorClampToEdge != VK_FALSE;
    caps.custom_border_color = ctx.caps.custom_border_color;
    caps.non_seamless_cube_map = false; // VK_EXT_non_seamless_cube_map is not enabled by the context
    return caps;
}

// ===== MapSampler =========================================================================================

namespace {

struct StdBorder {
    bool exact;
    bool opaque;
    bool white;
};

// Classifies the colour against the three standard ones; when no exact match, the nearest one (see sampler_map.h).
StdBorder ClassifyBorder(const SamplerDesc& d) {
    if (d.border_kind == BorderKind::FLOAT) {
        const float r = AsFloat(d.border[0]), g = AsFloat(d.border[1]), b = AsFloat(d.border[2]),
                    a = AsFloat(d.border[3]);
        if (r == 0.0f && g == 0.0f && b == 0.0f && a == 0.0f) return {true, false, false};
        if (r == 0.0f && g == 0.0f && b == 0.0f && a == 1.0f) return {true, true, false};
        if (r == 1.0f && g == 1.0f && b == 1.0f && a == 1.0f) return {true, true, true};
        const bool opaque = a >= 0.5f;
        const bool white = (r + g + b) / 3.0f > 0.5f;
        return {false, opaque, opaque && white};
    }
    const u32 r = d.border[0], g = d.border[1], b = d.border[2], a = d.border[3];
    if (r == 0 && g == 0 && b == 0 && a == 0) return {true, false, false};
    if (r == 0 && g == 0 && b == 0 && a == 1) return {true, true, false};
    if (r == 1 && g == 1 && b == 1 && a == 1) return {true, true, true};
    const bool opaque = a != 0;
    const bool white = (r | g | b) != 0;
    return {false, opaque, opaque && white};
}

VkBorderColor StandardBorder(const StdBorder& s, bool is_int) {
    if (!s.opaque) {
        return is_int ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (s.white) {
        return is_int ? VK_BORDER_COLOR_INT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    }
    return is_int ? VK_BORDER_COLOR_INT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
}

} // namespace

VkSamplerCreateInfo MapSampler(const SamplerDesc& d, const SamplerCaps& caps,
                               VkSamplerCustomBorderColorCreateInfoEXT* custom_border,
                               VkSamplerReductionModeCreateInfo* reduction, SamplerMapInfo* info_out) {
    SamplerMapInfo info;
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = MapFilter(d.mag_filter);
    ci.minFilter = MapFilter(d.min_filter);

    // address modes
    const Wrap wu = MapWrap(d.wrap[0], d.mag_filter, caps);
    const Wrap wv = MapWrap(d.wrap[1], d.mag_filter, caps);
    const Wrap ww = MapWrap(d.wrap[2], d.mag_filter, caps);
    ci.addressModeU = wu.mode;
    ci.addressModeV = wv.mode;
    ci.addressModeW = ww.mode;
    info.wrap_approximated = wu.approximated || wv.approximated || ww.approximated;

    // mip filtering / LOD range
    if (d.mip_filter == SamplerMipFilter::NONE) {
        ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        ci.minLod = 0.0f;
        ci.maxLod = 0.25f;
    } else {
        ci.mipmapMode = d.mip_filter == SamplerMipFilter::LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                                 : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        const float lo = std::isnan(d.lod_min) ? 0.0f : std::clamp(d.lod_min, 0.0f, 1000.0f);
        const float hi = std::isnan(d.lod_max) ? 1000.0f : std::clamp(d.lod_max, 0.0f, 1000.0f);
        ci.minLod = lo;
        ci.maxLod = std::max(lo, hi);
    }

    // LOD bias
    float bias = std::isnan(d.lod_bias) ? 0.0f : d.lod_bias;
    const float max_bias = std::max(caps.max_lod_bias, 0.0f);
    if (bias > max_bias || bias < -max_bias) {
        bias = std::clamp(bias, -max_bias, max_bias);
        info.lod_bias_clamped = true;
        if (FirstTime(Once::LodBias)) {
            NVNVK_LOG_WARN("sampler LOD bias %.3f exceeds the device limit %.3f: clamped", d.lod_bias, max_bias);
        }
    }
    ci.mipLodBias = bias;

    // anisotropy
    if (d.max_anisotropy > 1.0f) {
        if (caps.anisotropy && caps.max_anisotropy > 1.0f) {
            ci.anisotropyEnable = VK_TRUE;
            ci.maxAnisotropy = std::min(d.max_anisotropy, caps.max_anisotropy);
            if (ci.maxAnisotropy < d.max_anisotropy) {
                info.aniso_limited = true;
            }
        } else {
            info.aniso_limited = true;
        }
        if (info.aniso_limited && FirstTime(Once::Aniso)) {
            NVNVK_LOG_WARN("sampler anisotropy %.1fx limited by the device (supported %d, max %.1f)", d.max_anisotropy,
                           caps.anisotropy ? 1 : 0, caps.max_anisotropy);
        }
    }
    if (!ci.anisotropyEnable) {
        ci.maxAnisotropy = 1.0f;
    }

    // depth compare
    if (d.compare_enable) {
        ci.compareEnable = VK_TRUE;
        ci.compareOp = MapCompare(d.compare_func);
    }

    // reduction
    VkSamplerReductionModeCreateInfo* tail_reduction = nullptr;
    if (d.reduction != TscReduction::WEIGHTED_AVERAGE) {
        if (!caps.reduction) {
            info.reduction_dropped = true;
            if (FirstTime(Once::Reduction)) {
                NVNVK_LOG_ERROR("sampler reduction filter MIN/MAX unsupported by the device: using weighted average");
            }
        } else if (d.compare_enable) {
            info.reduction_dropped = true;
            if (FirstTime(Once::ReductionWithCompare)) {
                NVNVK_LOG_ERROR("sampler reduction filter MIN/MAX together with depth compare is invalid in Vulkan: "
                                "using weighted average");
            }
        } else if (reduction) {
            *reduction = VkSamplerReductionModeCreateInfo{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
            reduction->reductionMode = d.reduction == TscReduction::MIN ? VK_SAMPLER_REDUCTION_MODE_MIN
                                                                        : VK_SAMPLER_REDUCTION_MODE_MAX;
            tail_reduction = reduction;
        } else {
            info.reduction_dropped = true; // no storage supplied
        }
    }

    // cube map seamlessness
    if (!d.cubemap_seamless) {
        if (caps.non_seamless_cube_map) {
            ci.flags |= VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
        } else {
            info.non_seamless_dropped = true;
            if (FirstTime(Once::NonSeamless)) {
                NVNVK_LOG_ERROR("non-seamless cube map sampling unsupported by the device: sampler stays seamless");
            }
        }
    }

    // border colour
    const bool is_int = d.border_kind != BorderKind::FLOAT;
    info.border_used = ci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                       ci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                       ci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    ci.borderColor = is_int ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    const void* head = tail_reduction;
    if (info.border_used) {
        const StdBorder cls = ClassifyBorder(d);
        if (cls.exact) {
            ci.borderColor = StandardBorder(cls, is_int);
        } else if (caps.custom_border_color && custom_border) {
            *custom_border = VkSamplerCustomBorderColorCreateInfoEXT{
                VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
            std::memcpy(&custom_border->customBorderColor, d.border.data(), sizeof(d.border));
            custom_border->format = VK_FORMAT_UNDEFINED;
            custom_border->pNext = head;
            head = custom_border;
            ci.borderColor = is_int ? VK_BORDER_COLOR_INT_CUSTOM_EXT : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
            info.uses_custom_border = true;
        } else {
            ci.borderColor = StandardBorder(cls, is_int);
            info.border_approximated = true;
            if (FirstTime(Once::Border)) {
                NVNVK_LOG_ERROR("sampler border colour is not one of the 3 standard colours and "
                                "VK_EXT_custom_border_color is unavailable: approximated by the nearest standard colour");
            }
        }
    }
    ci.pNext = head;
    if (info_out) {
        *info_out = info;
    }
    return ci;
}

} // namespace NvnVk::Tex
