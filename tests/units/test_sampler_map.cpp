// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Table-driven tests of SamplerDesc <-> NVN/TSC and MapSampler (CPU), plus a GPU matrix that creates the resulting
// samplers on the real device with validation.
#include <cstring>

#include <bit>
#include <cmath>
#include <random>
#include <string>

#include "test_framework.h"
#include "catalog/nvn_types.h"
#include "texture/sampler_map.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

SamplerCaps FullCaps() {
    SamplerCaps c;
    c.anisotropy = true;
    c.max_anisotropy = 16.0f;
    c.max_lod_bias = 15.0f;
    c.custom_border_color = true;
    c.reduction = true;
    c.mirror_clamp_to_edge = true;
    c.non_seamless_cube_map = false;
    return c;
}

struct Mapped {
    VkSamplerCreateInfo ci;
    VkSamplerCustomBorderColorCreateInfoEXT border;
    VkSamplerReductionModeCreateInfo red;
    SamplerMapInfo info;
};
// The create info points into `border`/`red` of the same object: never copy a Mapped (use the Mapped constructor).
struct MappedHolder : Mapped {
    MappedHolder(const SamplerDesc& d, const SamplerCaps& caps) : Mapped{} {
        ci = MapSampler(d, caps, &border, &red, &info);
    }
    MappedHolder(const MappedHolder&) = delete;
};
void Remap(MappedHolder& m, const SamplerDesc& d, const SamplerCaps& caps) {
    m.ci = MapSampler(d, caps, &m.border, &m.red, &m.info);
}
u32 F(float f) {
    return std::bit_cast<u32>(f);
}

} // namespace

TEST(sampler_nvn_wrap_mode_table) {
    struct Case {
        Nvn::WrapMode nvn;
        TscWrapMode tsc;
        VkSamplerAddressMode nearest_vk;
        VkSamplerAddressMode linear_vk;
    };
    const Case cases[] = {
        {Nvn::WrapMode::REPEAT, TscWrapMode::WRAP, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT},
        {Nvn::WrapMode::MIRRORED_REPEAT, TscWrapMode::MIRROR, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
         VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT},
        {Nvn::WrapMode::CLAMP_TO_EDGE, TscWrapMode::CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE},
        {Nvn::WrapMode::CLAMP_TO_BORDER, TscWrapMode::BORDER, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER},
        // GL_CLAMP: edge for nearest, border for linear (Eden's rule, keyed on the mag filter)
        {Nvn::WrapMode::CLAMP, TscWrapMode::CLAMP, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
         VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER},
        {Nvn::WrapMode::MIRROR_CLAMP_TO_EDGE, TscWrapMode::MIRROR_ONCE_CLAMP_TO_EDGE,
         VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE},
        {Nvn::WrapMode::MIRROR_CLAMP_TO_BORDER, TscWrapMode::MIRROR_ONCE_BORDER,
         VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE},
        {Nvn::WrapMode::MIRROR_CLAMP, TscWrapMode::MIRROR_ONCE_CLAMP_OGL, VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
         VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE},
    };
    for (const Case& c : cases) {
        const auto t = TscWrapFromNvn(static_cast<u32>(c.nvn));
        CHECK(t.has_value() && *t == c.tsc);
        for (int pass = 0; pass < 2; ++pass) {
            SamplerDesc d;
            d.wrap = {c.tsc, c.tsc, c.tsc};
            d.mag_filter = pass ? SamplerFilter::LINEAR : SamplerFilter::NEAREST;
            d.min_filter = SamplerFilter::LINEAR; // ignored by the CLAMP rule
            const MappedHolder m(d, FullCaps());
            const VkSamplerAddressMode expect = pass ? c.linear_vk : c.nearest_vk;
            CHECK(m.ci.addressModeU == expect && m.ci.addressModeV == expect && m.ci.addressModeW == expect);
            CHECK_EQ(m.info.wrap_approximated, c.tsc == TscWrapMode::MIRROR_ONCE_BORDER);
        }
    }
    CHECK(!TscWrapFromNvn(0x7FFFFFFF).has_value());
    CHECK(!TscWrapFromNvn(8).has_value());
    // hardware numbering of TscWrapMode
    CHECK_EQ(static_cast<u32>(TscWrapMode::WRAP), 0u);
    CHECK_EQ(static_cast<u32>(TscWrapMode::BORDER), 3u);
    CHECK_EQ(static_cast<u32>(TscWrapMode::MIRROR_ONCE_CLAMP_OGL), 7u);
    // without samplerMirrorClampToEdge the mirror modes fall back to CLAMP_TO_EDGE and say so
    SamplerCaps caps = FullCaps();
    caps.mirror_clamp_to_edge = false;
    SamplerDesc d;
    d.wrap = {TscWrapMode::MIRROR_ONCE_CLAMP_TO_EDGE, TscWrapMode::WRAP, TscWrapMode::MIRROR_ONCE_CLAMP_OGL};
    const MappedHolder m(d, caps);
    CHECK(m.ci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    CHECK(m.ci.addressModeV == VK_SAMPLER_ADDRESS_MODE_REPEAT);
    CHECK(m.ci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
    CHECK(m.info.wrap_approximated && !m.info.Exact());
}

TEST(sampler_nvn_compare_func_table) {
    const std::pair<Nvn::CompareFunc, VkCompareOp> table[] = {
        {Nvn::CompareFunc::NEVER, VK_COMPARE_OP_NEVER},       {Nvn::CompareFunc::LESS, VK_COMPARE_OP_LESS},
        {Nvn::CompareFunc::EQUAL, VK_COMPARE_OP_EQUAL},       {Nvn::CompareFunc::LEQUAL, VK_COMPARE_OP_LESS_OR_EQUAL},
        {Nvn::CompareFunc::GREATER, VK_COMPARE_OP_GREATER},   {Nvn::CompareFunc::NOTEQUAL, VK_COMPARE_OP_NOT_EQUAL},
        {Nvn::CompareFunc::GEQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL}, {Nvn::CompareFunc::ALWAYS, VK_COMPARE_OP_ALWAYS},
    };
    u32 tsc_code = 0;
    for (const auto& [nvn, vk] : table) {
        const auto t = TscCompareFromNvn(static_cast<u32>(nvn));
        CHECK(t.has_value() && static_cast<u32>(*t) == tsc_code); // NVN value - 1
        CHECK_EQ(static_cast<u32>(nvn) - 1, tsc_code);
        ++tsc_code;
        SamplerDesc d;
        d.compare_enable = true;
        d.compare_func = *t;
        const MappedHolder m(d, FullCaps());
        CHECK(m.ci.compareEnable == VK_TRUE && m.ci.compareOp == vk);
        d.compare_enable = false;
        CHECK(MappedHolder(d, FullCaps()).ci.compareEnable == VK_FALSE);
    }
    CHECK(!TscCompareFromNvn(0).has_value());
    CHECK(!TscCompareFromNvn(9).has_value());
}
TEST(sampler_nvn_filters_and_lod) {
    struct Case {
        Nvn::MinFilter min;
        SamplerFilter vk_min;
        SamplerMipFilter mip;
        VkSamplerMipmapMode vk_mip;
        bool mips;
    };
    const Case cases[] = {
        {Nvn::MinFilter::NEAREST, SamplerFilter::NEAREST, SamplerMipFilter::NONE, VK_SAMPLER_MIPMAP_MODE_NEAREST, false},
        {Nvn::MinFilter::LINEAR, SamplerFilter::LINEAR, SamplerMipFilter::NONE, VK_SAMPLER_MIPMAP_MODE_NEAREST, false},
        {Nvn::MinFilter::NEAREST_MIPMAP_NEAREST, SamplerFilter::NEAREST, SamplerMipFilter::NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, true},
        {Nvn::MinFilter::LINEAR_MIPMAP_NEAREST, SamplerFilter::LINEAR, SamplerMipFilter::NEAREST,
         VK_SAMPLER_MIPMAP_MODE_NEAREST, true},
        {Nvn::MinFilter::NEAREST_MIPMAP_LINEAR, SamplerFilter::NEAREST, SamplerMipFilter::LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, true},
        {Nvn::MinFilter::LINEAR_MIPMAP_LINEAR, SamplerFilter::LINEAR, SamplerMipFilter::LINEAR,
         VK_SAMPLER_MIPMAP_MODE_LINEAR, true},
    };
    for (const Case& c : cases) {
        for (Nvn::MagFilter mag : {Nvn::MagFilter::NEAREST, Nvn::MagFilter::LINEAR}) {
            NvnSamplerParams p;
            p.min_filter = static_cast<u8>(c.min);
            p.mag_filter = static_cast<u8>(mag);
            p.wrap[0] = p.wrap[1] = p.wrap[2] = static_cast<u8>(Nvn::WrapMode::REPEAT);
            p.lod_min = 1.5f;
            p.lod_max = 9.0f;
            p.compare_func = static_cast<u8>(Nvn::CompareFunc::LESS);
            const auto d = SamplerDescFromNvn(p);
            CHECK(d.has_value());
            if (!d) continue;
            CHECK(d->min_filter == c.vk_min && d->mip_filter == c.mip);
            CHECK(d->mag_filter == (mag == Nvn::MagFilter::LINEAR ? SamplerFilter::LINEAR : SamplerFilter::NEAREST));
            const MappedHolder m(*d, FullCaps());
            CHECK(m.ci.minFilter == (c.vk_min == SamplerFilter::LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST));
            CHECK(m.ci.magFilter == (mag == Nvn::MagFilter::LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST));
            CHECK(m.ci.mipmapMode == c.vk_mip);
            if (c.mips) {
                CHECK(m.ci.minLod == 1.5f && m.ci.maxLod == 9.0f);
            } else {
                // no mip filter: lod range collapses to level 0 (maxLod 0.25), whatever the clamp says
                CHECK(m.ci.minLod == 0.0f && m.ci.maxLod == 0.25f);
            }
        }
    }
    // invalid enum values -> nullopt
    NvnSamplerParams bad;
    bad.min_filter = 6;
    CHECK(!SamplerDescFromNvn(bad).has_value());
    bad = NvnSamplerParams{};
    bad.mag_filter = 2;
    CHECK(!SamplerDescFromNvn(bad).has_value());
    bad = NvnSamplerParams{};
    bad.compare_mode = 1;
    bad.compare_func = 0;
    CHECK(!SamplerDescFromNvn(bad).has_value());
    bad.compare_mode = 0; // compare func is not validated when compare is off
    bad.compare_func = 0;
    CHECK(SamplerDescFromNvn(bad).has_value());
    bad = NvnSamplerParams{};
    bad.reduction = 3;
    CHECK(!SamplerDescFromNvn(bad).has_value());
    bad = NvnSamplerParams{};
    bad.border_kind = 3;
    CHECK(!SamplerDescFromNvn(bad).has_value());
    bad = NvnSamplerParams{};
    bad.wrap[1] = 9;
    CHECK(!SamplerDescFromNvn(bad).has_value());

    // lod bounds: max below min is lifted to min; min is not negative
    SamplerDesc d;
    d.mip_filter = SamplerMipFilter::LINEAR;
    d.lod_min = 4.0f;
    d.lod_max = 2.0f;
    MappedHolder m(d, FullCaps());
    CHECK(m.ci.minLod == 4.0f && m.ci.maxLod == 4.0f);
    d.lod_min = -3.0f;
    d.lod_max = 1000.0f;
    Remap(m, d, FullCaps());
    CHECK(m.ci.minLod == 0.0f && m.ci.maxLod == 1000.0f);
    d.lod_min = NAN;
    d.lod_max = NAN;
    Remap(m, d, FullCaps());
    CHECK(m.ci.minLod == 0.0f && m.ci.maxLod == 1000.0f);
}

TEST(sampler_anisotropy_and_bias) {
    SamplerDesc d;
    d.mip_filter = SamplerMipFilter::LINEAR;
    struct Case {
        float ratio;
        bool aniso_supported;
        float dev_max;
        bool enable;
        float expect;
        bool limited;
    };
    const Case cases[] = {
        {1.0f, true, 16.0f, false, 1.0f, false},  {0.5f, true, 16.0f, false, 1.0f, false},
        {2.0f, true, 16.0f, true, 2.0f, false},   {16.0f, true, 16.0f, true, 16.0f, false},
        {16.0f, true, 8.0f, true, 8.0f, true},    {4.0f, false, 16.0f, false, 1.0f, true},
        {32.0f, true, 16.0f, true, 16.0f, true},
    };
    for (const Case& c : cases) {
        SamplerCaps caps = FullCaps();
        caps.anisotropy = c.aniso_supported;
        caps.max_anisotropy = c.dev_max;
        d.max_anisotropy = c.ratio;
        const MappedHolder m(d, caps);
        CHECK_EQ(m.ci.anisotropyEnable == VK_TRUE, c.enable);
        CHECK(m.ci.maxAnisotropy == c.expect);
        CHECK_EQ(m.info.aniso_limited, c.limited);
    }
    // LOD bias is clamped to the device limit
    d.max_anisotropy = 1.0f;
    for (float bias : {0.0f, 1.5f, -1.5f, 100.0f, -100.0f}) {
        SamplerCaps caps = FullCaps();
        caps.max_lod_bias = 2.0f;
        d.lod_bias = bias;
        const MappedHolder m(d, caps);
        CHECK(m.ci.mipLodBias == std::fmax(-2.0f, std::fmin(2.0f, bias)));
        CHECK_EQ(m.info.lod_bias_clamped, std::fabs(bias) > 2.0f);
    }
}

TEST(sampler_reduction_cube_and_flags) {
    SamplerDesc d;
    d.mip_filter = SamplerMipFilter::LINEAR;
    // average: no reduction struct
    MappedHolder m(d, FullCaps());
    CHECK(m.ci.pNext == nullptr);
    for (auto [mode, vk] : {std::pair{TscReduction::MIN, VK_SAMPLER_REDUCTION_MODE_MIN},
                            std::pair{TscReduction::MAX, VK_SAMPLER_REDUCTION_MODE_MAX}}) {
        d.reduction = mode;
        Remap(m, d, FullCaps());
        CHECK(m.ci.pNext == &m.red);
        CHECK(m.red.sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO && m.red.reductionMode == vk);
        CHECK(m.red.pNext == nullptr && !m.info.reduction_dropped);
        // unsupported device -> dropped, loudly flagged
        SamplerCaps caps = FullCaps();
        caps.reduction = false;
        Remap(m, d, caps);
        CHECK(m.ci.pNext == nullptr && m.info.reduction_dropped && !m.info.Exact());
        // together with depth compare Vulkan forbids it (VUID ...compareEnable-01423)
        d.compare_enable = true;
        Remap(m, d, FullCaps());
        CHECK(m.ci.pNext == nullptr && m.info.reduction_dropped && m.ci.compareEnable == VK_TRUE);
        d.compare_enable = false;
        // no storage supplied: dropped, no crash
        VkSamplerCreateInfo ci = MapSampler(d, FullCaps(), nullptr, nullptr);
        CHECK(ci.pNext == nullptr);
    }
    // seamless cube maps are Vulkan's default; non-seamless needs the extension
    d = SamplerDesc{};
    d.cubemap_seamless = false;
    Remap(m, d, FullCaps());
    CHECK(m.info.non_seamless_dropped && (m.ci.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) == 0);
    SamplerCaps caps = FullCaps();
    caps.non_seamless_cube_map = true;
    Remap(m, d, caps);
    CHECK(!m.info.non_seamless_dropped && (m.ci.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) != 0);
    // fixed fields
    CHECK(m.ci.unnormalizedCoordinates == VK_FALSE);
    CHECK(m.ci.sType == VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
}

TEST(sampler_border_colour_mapping) {
    struct Case {
        u32 b[4];
        BorderKind kind;
        VkBorderColor std_vk;      // expected without/with custom support when the colour is standard
        bool standard;
        VkBorderColor approx_vk;   // expected when not standard and no custom border support
        bool custom_expected;
    };
    const u32 z = 0, one = F(1.0f);
    const Case cases[] = {
        {{z, z, z, z}, BorderKind::FLOAT, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true, {}, false},
        {{z, z, z, one}, BorderKind::FLOAT, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true, {}, false},
        {{one, one, one, one}, BorderKind::FLOAT, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, true, {}, false},
        {{z, z, z, z}, BorderKind::INT, VK_BORDER_COLOR_INT_TRANSPARENT_BLACK, true, {}, false},
        {{0, 0, 0, 1}, BorderKind::INT, VK_BORDER_COLOR_INT_OPAQUE_BLACK, true, {}, false},
        {{1, 1, 1, 1}, BorderKind::UINT, VK_BORDER_COLOR_INT_OPAQUE_WHITE, true, {}, false},
        // non standard colours: custom when available, else the nearest standard colour
        {{F(0.25f), F(0.5f), F(0.75f), F(1.0f)}, BorderKind::FLOAT, {}, false, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true},
        {{F(0.9f), F(0.8f), F(0.7f), F(1.0f)}, BorderKind::FLOAT, {}, false, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, true},
        {{F(1.0f), F(1.0f), F(1.0f), F(0.25f)}, BorderKind::FLOAT, {}, false, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, true},
        {{F(0.5f), F(0.5f), F(0.5f), F(0.5f)}, BorderKind::FLOAT, {}, false, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, true},
        {{F(1.0f), F(1.0f), F(1.0f), F(0.5f)}, BorderKind::FLOAT, {}, false, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, true},
        {{7, 0, 0, 0}, BorderKind::INT, {}, false, VK_BORDER_COLOR_INT_TRANSPARENT_BLACK, true},
        {{200, 100, 50, 255}, BorderKind::UINT, {}, false, VK_BORDER_COLOR_INT_OPAQUE_WHITE, true},
        {{0, 0, 0, 255}, BorderKind::INT, {}, false, VK_BORDER_COLOR_INT_OPAQUE_BLACK, true},
    };
    for (const Case& c : cases) {
        SamplerDesc d;
        d.wrap = {TscWrapMode::BORDER, TscWrapMode::BORDER, TscWrapMode::BORDER};
        d.border = {c.b[0], c.b[1], c.b[2], c.b[3]};
        d.border_kind = c.kind;
        const bool is_int = c.kind != BorderKind::FLOAT;
        // with the extension
        MappedHolder m(d, FullCaps());
        CHECK(m.info.border_used && !m.info.border_approximated);
        if (c.standard) {
            CHECK(m.ci.borderColor == c.std_vk && !m.info.uses_custom_border && m.ci.pNext == nullptr);
        } else {
            CHECK(m.info.uses_custom_border);
            CHECK(m.ci.borderColor == (is_int ? VK_BORDER_COLOR_INT_CUSTOM_EXT : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT));
            CHECK(m.ci.pNext == &m.border);
            CHECK(m.border.sType == VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT);
            CHECK(m.border.format == VK_FORMAT_UNDEFINED);
            CHECK(std::memcmp(&m.border.customBorderColor, c.b, 16) == 0);
        }
        // without the extension
        SamplerCaps caps = FullCaps();
        caps.custom_border_color = false;
        Remap(m, d, caps);
        CHECK(!m.info.uses_custom_border && m.ci.pNext == nullptr);
        if (c.standard) {
            CHECK(m.ci.borderColor == c.std_vk && !m.info.border_approximated);
        } else {
            CHECK(m.ci.borderColor == c.approx_vk && m.info.border_approximated && !m.info.Exact());
        }
    }
    // the border colour is irrelevant (and must not consume a custom-border slot) without a border address mode
    SamplerDesc d;
    d.border = {F(0.1f), F(0.2f), F(0.3f), F(0.4f)};
    d.wrap = {TscWrapMode::WRAP, TscWrapMode::MIRROR, TscWrapMode::CLAMP_TO_EDGE};
    MappedHolder m(d, FullCaps());
    CHECK(!m.info.border_used && !m.info.uses_custom_border && m.ci.pNext == nullptr);
    // GL_CLAMP + linear filter reaches the border
    d.wrap = {TscWrapMode::CLAMP, TscWrapMode::WRAP, TscWrapMode::WRAP};
    d.mag_filter = SamplerFilter::LINEAR;
    Remap(m, d, FullCaps());
    CHECK(m.info.border_used && m.info.uses_custom_border);
    d.mag_filter = SamplerFilter::NEAREST;
    Remap(m, d, FullCaps());
    CHECK(!m.info.border_used);
    // custom border + reduction chain together
    d.wrap = {TscWrapMode::BORDER, TscWrapMode::BORDER, TscWrapMode::BORDER};
    d.reduction = TscReduction::MAX;
    Remap(m, d, FullCaps());
    CHECK(m.ci.pNext == &m.border && m.border.pNext == &m.red && m.red.pNext == nullptr);
}

TEST(sampler_tsc_mapping) {
    // a TSC as the real driver writes it for a typical sampler -> neutral -> TSC again
    SamplerDesc d;
    d.min_filter = SamplerFilter::LINEAR;
    d.mag_filter = SamplerFilter::LINEAR;
    d.mip_filter = SamplerMipFilter::LINEAR;
    d.wrap = {TscWrapMode::MIRROR, TscWrapMode::CLAMP_TO_EDGE, TscWrapMode::BORDER};
    d.compare_enable = true;
    d.compare_func = TscCompareFunc::GREATER_EQUAL;
    d.max_anisotropy = 8.0f;
    d.lod_bias = -0.5f;
    d.lod_min = 1.0f;
    d.lod_max = 7.5f;
    d.border = {F(0.5f), F(0.25f), F(1.0f), F(1.0f)};
    d.reduction = TscReduction::WEIGHTED_AVERAGE;
    const TscDescriptor t = TscFromSamplerDesc(d);
    CHECK(t.wrap_u == TscWrapMode::MIRROR && t.wrap_v == TscWrapMode::CLAMP_TO_EDGE && t.wrap_p == TscWrapMode::BORDER);
    CHECK(t.depth_compare && t.depth_compare_func == TscCompareFunc::GREATER_EQUAL);
    CHECK(t.mag_filter == TscFilter::LINEAR && t.min_filter == TscFilter::LINEAR && t.mip_filter == TscMipFilter::LINEAR);
    CHECK_EQ(t.max_anisotropy, 4); // 8:1
    CHECK_EQ(t.min_lod_clamp, 256);
    CHECK_EQ(t.max_lod_clamp, 7 * 256 + 128);
    CHECK(t.LodBias() == -0.5f);
    CHECK(t.srgb_conversion && t.font_filter_width == 1 && t.font_filter_height == 1 && t.cubemap_anisotropy &&
          t.cubemap_interface_filtering);
    CHECK_EQ(t.srgb_border_color_r, FloatToSrgb8(0.5f));
    CHECK_EQ(t.srgb_border_color_g, FloatToSrgb8(0.25f));
    CHECK_EQ(t.srgb_border_color_b, 255);
    CHECK(t.border_color == d.border);
    // back: everything but the clamped/rounded values is the same
    const SamplerDesc back = SamplerDescFromTsc(t);
    CHECK(back == d);
    // int borders get no sRGB border
    d.border_kind = BorderKind::INT;
    d.border = {1, 2, 3, 4};
    const TscDescriptor ti = TscFromSamplerDesc(d);
    CHECK(ti.srgb_border_color_r == 0 && ti.border_color[3] == 4);
    CHECK(SamplerDescFromTsc(ti, BorderKind::INT).border_kind == BorderKind::INT);
    // dko3d-style limits: lod clamps limited to 0..15, max never below min
    d = SamplerDesc{};
    d.lod_min = -3.0f;
    d.lod_max = 1000.0f;
    CHECK_EQ(TscFromSamplerDesc(d).min_lod_clamp, 0);
    CHECK_EQ(TscFromSamplerDesc(d).max_lod_clamp, 15 * 256);
    d.lod_min = 9.0f;
    d.lod_max = 2.0f;
    CHECK_EQ(TscFromSamplerDesc(d).max_lod_clamp, 9 * 256);
    // lod snap goes into the trilinear optimisation field and the bias
    d = SamplerDesc{};
    d.lod_snap = 0.1f;
    d.lod_bias = 0.5f;
    const TscDescriptor ts = TscFromSamplerDesc(d);
    CHECK_EQ(ts.trilin_opt, 2);
    CHECK(std::fabs(ts.LodBias() - (0.5f - 0.1f)) < 1.0f / 256.0f);
    // invalid TSC filter codes map to nearest / no mip
    TscDescriptor inv;
    const SamplerDesc di = SamplerDescFromTsc(inv);
    CHECK(di.min_filter == SamplerFilter::NEAREST && di.mip_filter == SamplerMipFilter::NONE);
    // reduction codes
    for (auto r : {TscReduction::MIN, TscReduction::MAX}) {
        TscDescriptor tr;
        tr.reduction_filter = r;
        CHECK(SamplerDescFromTsc(tr).reduction == r);
    }
    // random TSC -> desc -> TSC keeps the sampling-relevant fields
    std::mt19937 rng(11);
    for (int i = 0; i < 20000; ++i) {
        TscDescriptor r;
        r.wrap_u = static_cast<TscWrapMode>(rng() & 7);
        r.wrap_v = static_cast<TscWrapMode>(rng() & 7);
        r.wrap_p = static_cast<TscWrapMode>(rng() & 7);
        r.depth_compare = rng() & 1;
        r.depth_compare_func = static_cast<TscCompareFunc>(rng() & 7);
        r.mag_filter = static_cast<TscFilter>(1 + (rng() & 1));
        r.min_filter = static_cast<TscFilter>(1 + (rng() & 1));
        r.mip_filter = static_cast<TscMipFilter>(1 + rng() % 3);
        r.reduction_filter = static_cast<TscReduction>(rng() % 3);
        r.max_anisotropy = rng() & 7;
        r.min_lod_clamp = rng() & 0xFFF;
        r.max_lod_clamp = rng() & 0xFFF;
        r.mip_lod_bias = rng() & 0x1FFF;
        r.border_color = {static_cast<u32>(rng()), static_cast<u32>(rng()), static_cast<u32>(rng()), static_cast<u32>(rng())};
        r.cubemap_interface_filtering = rng() & 1;
        const SamplerDesc s = SamplerDescFromTsc(r);
        CHECK(s.wrap[0] == r.wrap_u && s.wrap[1] == r.wrap_v && s.wrap[2] == r.wrap_p);
        CHECK(s.compare_enable == r.depth_compare && s.compare_func == r.depth_compare_func);
        CHECK(s.border == r.border_color && s.reduction == r.reduction_filter);
        CHECK_EQ(static_cast<u32>(s.max_anisotropy), r.AnisotropyRatio());
        CHECK(s.cubemap_seamless == r.cubemap_interface_filtering);
        CHECK(s.lod_bias == r.LodBias());
    }
}

TEST(sampler_nvn_defaults_and_border_kinds) {
    // nvnSamplerBuilderSetDefaults: nearest-mip-linear min, linear mag, repeat, no compare
    NvnSamplerParams p;
    p.min_filter = static_cast<u8>(Nvn::MinFilter::NEAREST_MIPMAP_LINEAR);
    p.mag_filter = static_cast<u8>(Nvn::MagFilter::LINEAR);
    p.wrap[0] = p.wrap[1] = p.wrap[2] = static_cast<u8>(Nvn::WrapMode::REPEAT);
    p.border_kind = 2;
    p.border[0] = 3;
    const auto d = SamplerDescFromNvn(p);
    CHECK(d.has_value());
    CHECK(d->border_kind == BorderKind::UINT && d->border[0] == 3);
    CHECK(d->min_filter == SamplerFilter::NEAREST && d->mip_filter == SamplerMipFilter::LINEAR);
    CHECK(!d->compare_enable && d->reduction == TscReduction::WEIGHTED_AVERAGE);
    p.compare_mode = 1;
    p.compare_func = static_cast<u8>(Nvn::CompareFunc::LEQUAL);
    p.reduction = static_cast<u8>(Nvn::SamplerReduction::MIN);
    const auto e = SamplerDescFromNvn(p);
    CHECK(e && e->compare_enable && e->compare_func == TscCompareFunc::LESS_EQUAL && e->reduction == TscReduction::MIN);
}

// ===== GPU: create the samplers on the device with validation ===========================================

GPU_TEST(sampler_create_matrix) {
    const SamplerCaps caps = QuerySamplerCaps(ctx);
    std::fprintf(stderr, "  caps: aniso %d (%.0f) bias %.1f custom_border %d reduction %d mirror_clamp %d\n",
                 caps.anisotropy, caps.max_anisotropy, caps.max_lod_bias, caps.custom_border_color, caps.reduction,
                 caps.mirror_clamp_to_edge);
    CHECK(caps.max_lod_bias >= 2.0f);
    const SamplerFilter filters[2] = {SamplerFilter::NEAREST, SamplerFilter::LINEAR};
    const SamplerMipFilter mips[3] = {SamplerMipFilter::NONE, SamplerMipFilter::NEAREST, SamplerMipFilter::LINEAR};
    const float anisos[3] = {1.0f, 4.0f, 16.0f};
    const std::array<u32, 4> borders[4] = {
        std::array<u32, 4>{0, 0, 0, 0},
        std::array<u32, 4>{F(1.0f), F(1.0f), F(1.0f), F(1.0f)},
        std::array<u32, 4>{F(0.2f), F(0.4f), F(0.6f), F(0.8f)},
        std::array<u32, 4>{200, 100, 7, 255},
    };
    const BorderKind kinds[4] = {BorderKind::FLOAT, BorderKind::FLOAT, BorderKind::FLOAT, BorderKind::UINT};
    const TscReduction reductions[3] = {TscReduction::WEIGHTED_AVERAGE, TscReduction::MIN, TscReduction::MAX};
    u32 created = 0, custom = 0, approximated = 0;
    for (int mag = 0; mag < 2; ++mag) {
        for (int min = 0; min < 2; ++min) {
            for (int mip = 0; mip < 3; ++mip) {
                for (int w = 0; w < 8; ++w) {
                    for (float aniso : anisos) {
                        for (int bi = 0; bi < 4; ++bi) {
                            for (int red = 0; red < 3; ++red) {
                                for (int cmp = 0; cmp < 3; ++cmp) { // off, LESS, ALWAYS
                                    SamplerDesc d;
                                    d.mag_filter = filters[mag];
                                    d.min_filter = filters[min];
                                    d.mip_filter = mips[mip];
                                    // rotate the wrap mode over the three axes so all pairs get exercised
                                    d.wrap = {static_cast<TscWrapMode>(w), static_cast<TscWrapMode>((w + 3) & 7),
                                              static_cast<TscWrapMode>((w + 5) & 7)};
                                    d.max_anisotropy = aniso;
                                    d.border = borders[bi];
                                    d.border_kind = kinds[bi];
                                    d.reduction = reductions[red];
                                    d.compare_enable = cmp != 0;
                                    d.compare_func = cmp == 2 ? TscCompareFunc::ALWAYS : TscCompareFunc::LESS;
                                    d.lod_bias = (w & 1) ? -1.25f : 0.75f;
                                    d.lod_min = 0.5f;
                                    d.lod_max = 11.0f;
                                    d.cubemap_seamless = true;
                                    Mapped m{};
                                    m.ci = MapSampler(d, caps, &m.border, &m.red, &m.info);
                                    VkSampler s = VK_NULL_HANDLE;
                                    const VkResult r = vkCreateSampler(ctx.device, &m.ci, nullptr, &s);
                                    if (r != VK_SUCCESS) {
                                        CHECK(false);
                                        std::fprintf(stderr,
                                                     "  vkCreateSampler failed (%d) mag %d min %d mip %d wrap %d aniso %.0f "
                                                     "border %d red %d cmp %d\n",
                                                     static_cast<int>(r), mag, min, mip, w, aniso, bi, red, cmp);
                                        return;
                                    }
                                    ++created;
                                    custom += m.info.uses_custom_border;
                                    approximated += !m.info.Exact();
                                    vkDestroySampler(ctx.device, s, nullptr);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std::fprintf(stderr, "  %u samplers created (%u custom border, %u approximated)\n", created, custom, approximated);
    CHECK(created == 2 * 2 * 3 * 8 * 3 * 4 * 3 * 3);
}

GPU_TEST(sampler_create_from_nvn_and_tsc) {
    const SamplerCaps caps = QuerySamplerCaps(ctx);
    std::mt19937 rng(5);
    u32 ok = 0;
    for (int i = 0; i < 2000; ++i) {
        // random TSC as a game's pool memory could hold it
        TscDescriptor t;
        t.wrap_u = static_cast<TscWrapMode>(rng() & 7);
        t.wrap_v = static_cast<TscWrapMode>(rng() & 7);
        t.wrap_p = static_cast<TscWrapMode>(rng() & 7);
        t.depth_compare = rng() & 1;
        t.depth_compare_func = static_cast<TscCompareFunc>(rng() & 7);
        t.mag_filter = static_cast<TscFilter>(1 + (rng() & 1));
        t.min_filter = static_cast<TscFilter>(1 + (rng() & 1));
        t.mip_filter = static_cast<TscMipFilter>(1 + rng() % 3);
        t.reduction_filter = static_cast<TscReduction>(rng() % 3);
        t.max_anisotropy = rng() & 7;
        t.min_lod_clamp = rng() & 0xFFF;
        t.max_lod_clamp = rng() & 0xFFF;
        t.mip_lod_bias = rng() & 0x1FFF;
        t.border_color = {F(static_cast<float>(rng() % 100) / 100.0f), F(static_cast<float>(rng() % 100) / 100.0f),
                          F(static_cast<float>(rng() % 100) / 100.0f), F(static_cast<float>(rng() % 100) / 100.0f)};
        const SamplerDesc d = SamplerDescFromTsc(TscDescriptor::Parse(t.Encode()), (i & 3) == 3 ? BorderKind::INT : BorderKind::FLOAT);
        Mapped m{};
        m.ci = MapSampler(d, caps, &m.border, &m.red, &m.info);
        VkSampler s = VK_NULL_HANDLE;
        const VkResult r = vkCreateSampler(ctx.device, &m.ci, nullptr, &s);
        CHECK(r == VK_SUCCESS);
        if (r == VK_SUCCESS) {
            ++ok;
            vkDestroySampler(ctx.device, s, nullptr);
        }
    }
    CHECK_EQ(ok, 2000u);
}
