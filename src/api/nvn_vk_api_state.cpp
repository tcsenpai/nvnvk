// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Value-type state objects (blend, color, depth/stencil, multisample, polygon, channel mask, vertex attrib/stream).
// The data lives in the guest struct itself (see nvn_vk_guest_structs.h).

#include "api/nvn_vk_api_common.h"

namespace NvnVk::Api {

namespace {
using Nvn::Face;

constexpr bool Front(u32 faces) { return faces & static_cast<u32>(Face::FRONT); }
constexpr bool Back(u32 faces) { return faces & static_cast<u32>(Face::BACK); }
} // namespace

#define STATE_SET(fn, T, field, type)                                                               \
    void fn(std::uint64_t obj, type value) {                                                        \
        if (auto* s = S<T>(obj, #fn)) s->field = value;                                            \
    }
#define STATE_GET(fn, T, field, type)                                                               \
    type fn(std::uint64_t obj) {                                                                    \
        const auto* s = S<T>(obj, #fn);                                                             \
        return s ? static_cast<type>(s->field) : static_cast<type>(0);                              \
    }

// ---- BlendState ------------------------------------------------------------------------------------

namespace {
using BS = Guest::BlendStateData;
}

void nvnBlendStateSetDefaults(std::uint64_t blend) {
    if (auto* s = SD<BS>(blend, __func__)) {
        s->eq_rgb = s->eq_alpha = static_cast<u32>(Nvn::BlendEquation::ADD);
        s->src_rgb = s->src_alpha = static_cast<u32>(Nvn::BlendFunc::ONE);
        s->dst_rgb = s->dst_alpha = static_cast<u32>(Nvn::BlendFunc::ZERO);
        s->target = 1; // blend target 0 (stored +1): the real driver's zeroed encoding is target 0
    }
}

void nvnBlendStateSetBlendTarget(std::uint64_t blend, std::int32_t target) {
    if (auto* s = S<BS>(blend, __func__)) s->target = static_cast<u64>(target + 1);
}

std::int32_t nvnBlendStateGetBlendTarget(std::uint64_t blend) {
    const auto* s = S<BS>(blend, __func__);
    return s ? static_cast<s32>(s->target) - 1 : -1;
}

void nvnBlendStateSetBlendFunc(std::uint64_t blend, std::uint32_t src_rgb, std::uint32_t dst_rgb, std::uint32_t src_a,
                               std::uint32_t dst_a) {
    if (auto* s = S<BS>(blend, __func__)) {
        s->src_rgb = src_rgb;
        s->dst_rgb = dst_rgb;
        s->src_alpha = src_a;
        s->dst_alpha = dst_a;
    }
}

void nvnBlendStateGetBlendFunc(std::uint64_t blend, std::uint64_t src_rgb, std::uint64_t dst_rgb, std::uint64_t src_a,
                               std::uint64_t dst_a) {
    if (const auto* s = S<BS>(blend, __func__)) {
        StoreOut<u32>(src_rgb, static_cast<u32>(s->src_rgb), __func__);
        StoreOut<u32>(dst_rgb, static_cast<u32>(s->dst_rgb), __func__);
        StoreOut<u32>(src_a, static_cast<u32>(s->src_alpha), __func__);
        StoreOut<u32>(dst_a, static_cast<u32>(s->dst_alpha), __func__);
    }
}

void nvnBlendStateSetBlendEquation(std::uint64_t blend, std::uint32_t rgb, std::uint32_t alpha) {
    if (auto* s = S<BS>(blend, __func__)) {
        s->eq_rgb = rgb;
        s->eq_alpha = alpha;
    }
}

void nvnBlendStateGetBlendEquation(std::uint64_t blend, std::uint64_t rgb, std::uint64_t alpha) {
    if (const auto* s = S<BS>(blend, __func__)) {
        StoreOut<u32>(rgb, static_cast<u32>(s->eq_rgb), __func__);
        StoreOut<u32>(alpha, static_cast<u32>(s->eq_alpha), __func__);
    }
}

STATE_SET(nvnBlendStateSetAdvancedMode, BS, adv_mode, std::uint32_t)
STATE_GET(nvnBlendStateGetAdvancedMode, BS, adv_mode, std::uint32_t)
STATE_SET(nvnBlendStateSetAdvancedOverlap, BS, adv_overlap, std::uint32_t)
STATE_GET(nvnBlendStateGetAdvancedOverlap, BS, adv_overlap, std::uint32_t)
STATE_SET(nvnBlendStateSetAdvancedPremultipliedSrc, BS, adv_premultiplied, bool)
STATE_GET(nvnBlendStateGetAdvancedPremultipliedSrc, BS, adv_premultiplied, bool)
STATE_SET(nvnBlendStateSetAdvancedNormalizedDst, BS, adv_normalized, bool)
STATE_GET(nvnBlendStateGetAdvancedNormalizedDst, BS, adv_normalized, bool)

// ---- ColorState ------------------------------------------------------------------------------------

namespace {
using CS = Guest::ColorStateData;
}

void nvnColorStateSetDefaults(std::uint64_t color) {
    if (auto* s = SD<CS>(color, __func__)) {
        s->logic_op = static_cast<u32>(Nvn::LogicOp::COPY);
        s->alpha_func = static_cast<u32>(Nvn::AlphaFunc::ALWAYS);
    }
}

void nvnColorStateSetBlendEnable(std::uint64_t color, std::int32_t index, bool enable) {
    if (auto* s = S<CS>(color, __func__); s && index >= 0 && index < 8) {
        s->blend_enable = (s->blend_enable & ~(1u << index)) | (enable ? 1u << index : 0u);
    }
}

bool nvnColorStateGetBlendEnable(std::uint64_t color, std::int32_t index) {
    const auto* s = S<CS>(color, __func__);
    return s && index >= 0 && index < 8 && ((s->blend_enable >> index) & 1);
}

STATE_SET(nvnColorStateSetLogicOp, CS, logic_op, std::uint32_t)
STATE_GET(nvnColorStateGetLogicOp, CS, logic_op, std::uint32_t)
STATE_SET(nvnColorStateSetAlphaTest, CS, alpha_func, std::uint32_t)
STATE_GET(nvnColorStateGetAlphaTest, CS, alpha_func, std::uint32_t)

// ---- DepthStencilState -----------------------------------------------------------------------------

namespace {
using DS = Guest::DepthStencilStateData;
}

void nvnDepthStencilStateSetDefaults(std::uint64_t ds) { // @note: [INFERENCE] defaults: depth test+write on, LESS; stencil off, ALWAYS/KEEP
    if (auto* s = SD<DS>(ds, __func__)) {
        s->depth_func = static_cast<u32>(Nvn::DepthFunc::LESS);
        s->depth_test = 1;
        s->depth_write = 1;
        s->front_func = s->back_func = static_cast<u32>(Nvn::StencilFunc::ALWAYS);
        s->front_fail = s->front_depth_fail = s->front_depth_pass = static_cast<u32>(Nvn::StencilOp::KEEP);
        s->back_fail = s->back_depth_fail = s->back_depth_pass = static_cast<u32>(Nvn::StencilOp::KEEP);
    }
}

STATE_SET(nvnDepthStencilStateSetDepthFunc, DS, depth_func, std::uint32_t)
STATE_GET(nvnDepthStencilStateGetDepthFunc, DS, depth_func, std::uint32_t)
STATE_SET(nvnDepthStencilStateSetDepthTestEnable, DS, depth_test, bool)
STATE_GET(nvnDepthStencilStateGetDepthTestEnable, DS, depth_test, bool)
STATE_SET(nvnDepthStencilStateSetDepthWriteEnable, DS, depth_write, bool)
STATE_GET(nvnDepthStencilStateGetDepthWriteEnable, DS, depth_write, bool)
STATE_SET(nvnDepthStencilStateSetStencilTestEnable, DS, stencil_test, bool)
STATE_GET(nvnDepthStencilStateGetStencilTestEnable, DS, stencil_test, bool)

void nvnDepthStencilStateSetStencilFunc(std::uint64_t ds, std::uint32_t faces, std::uint32_t func) {
    if (auto* s = S<DS>(ds, __func__)) {
        if (Front(faces)) s->front_func = func;
        if (Back(faces)) s->back_func = func;
    }
}

std::uint32_t nvnDepthStencilStateGetStencilFunc(std::uint64_t ds, std::uint32_t faces) {
    const auto* s = S<DS>(ds, __func__);
    if (!s) return 0;
    return Front(faces) ? static_cast<u32>(s->front_func) : static_cast<u32>(s->back_func);
}

void nvnDepthStencilStateSetStencilOp(std::uint64_t ds, std::uint32_t faces, std::uint32_t fail, std::uint32_t depth_fail,
                                      std::uint32_t depth_pass) {
    if (auto* s = S<DS>(ds, __func__)) {
        if (Front(faces)) {
            s->front_fail = fail;
            s->front_depth_fail = depth_fail;
            s->front_depth_pass = depth_pass;
        }
        if (Back(faces)) {
            s->back_fail = fail;
            s->back_depth_fail = depth_fail;
            s->back_depth_pass = depth_pass;
        }
    }
}

void nvnDepthStencilStateGetStencilOp(std::uint64_t ds, std::uint32_t faces, std::uint64_t fail, std::uint64_t depth_fail,
                                      std::uint64_t depth_pass) {
    if (const auto* s = S<DS>(ds, __func__)) {
        const bool f = Front(faces);
        StoreOut<u32>(fail, static_cast<u32>(f ? s->front_fail : s->back_fail), __func__);
        StoreOut<u32>(depth_fail, static_cast<u32>(f ? s->front_depth_fail : s->back_depth_fail), __func__);
        StoreOut<u32>(depth_pass, static_cast<u32>(f ? s->front_depth_pass : s->back_depth_pass), __func__);
    }
}

// ---- MultisampleState ------------------------------------------------------------------------------

namespace {
using MS = Guest::MultisampleStateData;

void SetFlag(std::uint64_t obj, u8 flag, bool on, const char* fn) {
    if (auto* s = S<MS>(obj, fn)) s->flags = static_cast<u8>(on ? (s->flags | flag) : (s->flags & ~flag));
}
bool GetFlag(std::uint64_t obj, u8 flag, const char* fn) {
    const auto* s = S<MS>(obj, fn);
    return s && (s->flags & flag);
}
} // namespace

void nvnMultisampleStateSetDefaults(std::uint64_t ms) {
    if (auto* s = SD<MS>(ms, __func__)) {
        s->flags = Guest::MultisampleFlag::Enable;
    }
}

STATE_SET(nvnMultisampleStateSetSamples, MS, samples, std::int32_t)
STATE_GET(nvnMultisampleStateGetSamples, MS, samples, std::int32_t)
STATE_SET(nvnMultisampleStateSetRasterSamples, MS, raster_samples, std::int32_t)
STATE_GET(nvnMultisampleStateGetRasterSamples, MS, raster_samples, std::int32_t)
STATE_SET(nvnMultisampleStateSetCoverageToColorOutput, MS, coverage_to_color_output, std::int32_t)
STATE_GET(nvnMultisampleStateGetCoverageToColorOutput, MS, coverage_to_color_output, std::int32_t)
STATE_SET(nvnMultisampleStateSetCoverageModulationMode, MS, coverage_modulation, std::uint32_t)
STATE_GET(nvnMultisampleStateGetCoverageModulationMode, MS, coverage_modulation, std::uint32_t)

#define MS_FLAG_SET(fn, flag)                                                                       \
    void fn(std::uint64_t ms, bool on) { SetFlag(ms, Guest::MultisampleFlag::flag, on, #fn); }
#define MS_FLAG_GET(fn, flag)                                                                       \
    bool fn(std::uint64_t ms) { return GetFlag(ms, Guest::MultisampleFlag::flag, #fn); }
MS_FLAG_SET(nvnMultisampleStateSetMultisampleEnable, Enable)
MS_FLAG_GET(nvnMultisampleStateGetMultisampleEnable, Enable)
MS_FLAG_SET(nvnMultisampleStateSetAlphaToCoverageEnable, AlphaToCoverage)
MS_FLAG_GET(nvnMultisampleStateGetAlphaToCoverageEnable, AlphaToCoverage)
MS_FLAG_SET(nvnMultisampleStateSetAlphaToCoverageDither, AlphaToCoverageDither)
MS_FLAG_GET(nvnMultisampleStateGetAlphaToCoverageDither, AlphaToCoverageDither)
MS_FLAG_SET(nvnMultisampleStateSetCoverageToColorEnable, CoverageToColor)
MS_FLAG_GET(nvnMultisampleStateGetCoverageToColorEnable, CoverageToColor)
MS_FLAG_SET(nvnMultisampleStateSetSampleLocationsEnable, SampleLocations)
MS_FLAG_GET(nvnMultisampleStateGetSampleLocationsEnable, SampleLocations)
MS_FLAG_SET(nvnMultisampleStateSetSampleLocationsGridEnable, SampleLocationsGrid)
MS_FLAG_GET(nvnMultisampleStateGetSampleLocationsGridEnable, SampleLocationsGrid)
#undef MS_FLAG_SET
#undef MS_FLAG_GET

// ---- PolygonState ----------------------------------------------------------------------------------

namespace {
using PS = Guest::PolygonStateData;
}

void nvnPolygonStateSetDefaults(std::uint64_t polygon) { // @note: [INFERENCE] defaults: cull NONE, front face CCW, FILL
    if (auto* s = SD<PS>(polygon, __func__)) {
        s->cull = static_cast<u32>(Nvn::Face::NONE);
        s->front_face = static_cast<u32>(Nvn::FrontFace::CCW);
        s->mode = static_cast<u32>(Nvn::PolygonMode::FILL);
    }
}

STATE_SET(nvnPolygonStateSetCullFace, PS, cull, std::uint32_t)
STATE_GET(nvnPolygonStateGetCullFace, PS, cull, std::uint32_t)
STATE_SET(nvnPolygonStateSetFrontFace, PS, front_face, std::uint32_t)
STATE_GET(nvnPolygonStateGetFrontFace, PS, front_face, std::uint32_t)
STATE_SET(nvnPolygonStateSetPolygonMode, PS, mode, std::uint32_t)
STATE_GET(nvnPolygonStateGetPolygonMode, PS, mode, std::uint32_t)
STATE_SET(nvnPolygonStateSetPolygonOffsetEnables, PS, offset_enables, std::int32_t)
STATE_GET(nvnPolygonStateGetPolygonOffsetEnables, PS, offset_enables, std::uint32_t)

// ---- ChannelMaskState ------------------------------------------------------------------------------

void nvnChannelMaskStateSetDefaults(std::uint64_t cm) {
    if (auto* s = SD<Guest::ChannelMaskStateData>(cm, __func__)) s->mask = 0xFFFFFFFFu;
}

void nvnChannelMaskStateSetChannelMask(std::uint64_t cm, std::int32_t index, bool r, bool g, bool b, bool a) {
    if (auto* s = S<Guest::ChannelMaskStateData>(cm, __func__); s && index >= 0 && index < 8) {
        const u32 bits = (r ? 1u : 0u) | (g ? 2u : 0u) | (b ? 4u : 0u) | (a ? 8u : 0u);
        s->mask = (s->mask & ~(0xFu << (index * 4))) | (bits << (index * 4));
    }
}

void nvnChannelMaskStateGetChannelMask(std::uint64_t cm, std::int32_t index, std::uint64_t r, std::uint64_t g,
                                       std::uint64_t b, std::uint64_t a) {
    const auto* s = S<Guest::ChannelMaskStateData>(cm, __func__);
    if (!s || index < 0 || index >= 8) return;
    const u32 bits = (s->mask >> (index * 4)) & 0xF;
    StoreOut<u8>(r, bits & 1, __func__);
    StoreOut<u8>(g, (bits >> 1) & 1, __func__);
    StoreOut<u8>(b, (bits >> 2) & 1, __func__);
    StoreOut<u8>(a, (bits >> 3) & 1, __func__);
}

// ---- Vertex attrib / stream state ------------------------------------------------------------------

namespace {
using VA = Guest::VertexAttribStateData;
using VSS = Guest::VertexStreamStateData;
} // namespace

void nvnVertexAttribStateSetDefaults(std::uint64_t attrib) {
    if (auto* s = SD<VA>(attrib, __func__)) *s = {};
}

void nvnVertexAttribStateSetFormat(std::uint64_t attrib, std::uint32_t format, std::int64_t relative_offset) {
    if (auto* s = S<VA>(attrib, __func__)) {
        if (relative_offset < 0 || relative_offset >= (1 << 19)) {
            NVNVK_LOG_ERROR("nvnVertexAttribStateSetFormat: relative offset %lld out of range", static_cast<long long>(relative_offset));
            return;
        }
        s->format = format;
        s->offset = static_cast<u32>(relative_offset);
    }
}

void nvnVertexAttribStateGetFormat(std::uint64_t attrib, std::uint64_t format, std::uint64_t relative_offset) {
    if (const auto* s = S<VA>(attrib, __func__)) {
        StoreOut<u32>(format, s->format, __func__);
        StoreOut<s64>(relative_offset, static_cast<s64>(s->offset), __func__);
    }
}

STATE_SET(nvnVertexAttribStateSetStreamIndex, VA, stream, std::int32_t)
STATE_GET(nvnVertexAttribStateGetStreamIndex, VA, stream, std::int32_t)

void nvnVertexStreamStateSetDefaults(std::uint64_t stream) {
    if (auto* s = SD<VSS>(stream, __func__)) *s = {};
}

void nvnVertexStreamStateSetStride(std::uint64_t stream, std::int64_t stride) {
    if (auto* s = S<VSS>(stream, __func__)) s->stride = static_cast<u32>(stride);
}

std::int64_t nvnVertexStreamStateGetStride(std::uint64_t stream) {
    const auto* s = S<VSS>(stream, __func__);
    return s ? s->stride : 0;
}

STATE_SET(nvnVertexStreamStateSetDivisor, VSS, divisor, std::int32_t)
STATE_GET(nvnVertexStreamStateGetDivisor, VSS, divisor, std::int32_t)

#undef STATE_SET
#undef STATE_GET

} // namespace NvnVk::Api
