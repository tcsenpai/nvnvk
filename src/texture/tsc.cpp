// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// See tsc.h. The lod-snap table, the anisotropy code table and the sRGB border encode follow deko3d's
// tsc_generate.cpp (zlib licence, Copyright (C) 2018-2020 fincs).

#include "texture/tsc.h"

#include <cmath>
#include <cstring>

namespace NvnVk::Tex {

namespace {

constexpr u32 Bits(u32 word, unsigned lo, unsigned count) {
    return (word >> lo) & ((1u << count) - 1u);
}
constexpr u32 Put(u32 value, unsigned lo, unsigned count) {
    return (value & ((1u << count) - 1u)) << lo;
}
u32 LoadWord(const u8* p) {
    return static_cast<u32>(p[0]) | static_cast<u32>(p[1]) << 8 | static_cast<u32>(p[2]) << 16 |
           static_cast<u32>(p[3]) << 24;
}
void StoreWord(u8* p, u32 v) {
    p[0] = static_cast<u8>(v);
    p[1] = static_cast<u8>(v >> 8);
    p[2] = static_cast<u8>(v >> 16);
    p[3] = static_cast<u8>(v >> 24);
}
template <typename E>
constexpr E As(u32 v) {
    return static_cast<E>(v);
}
template <typename E>
constexpr u32 Raw(E e) {
    return static_cast<u32>(e);
}

constexpr u32 kReservedW0 = 0xFF800000u;  // [23:32]
constexpr u32 kReservedW1 = 0x8000000Cu;  // bits 2, 3, 31
constexpr u32 kReservedW3 = 0xF0000FFFu;  // [0:12], [28:32]

constexpr u8 kAnisoCode[16] = {0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7};

constexpr float kLodSnap[32] = {
    0.0f,     -0.055556f, -0.1f,      -0.13636f, -0.16667f, -0.19231f, -0.21429f, -0.23333f,
    -0.25f,   -0.27778f,  -0.3f,      -0.31818f, -0.33333f, -0.34615f, -0.35714f, -0.36667f,
    -0.375f,  -0.38889f,  -0.4f,      -0.40909f, -0.41667f, -0.42308f, -0.42857f, -0.43333f,
    -0.4375f, -0.44444f,  -0.45f,     -0.45455f, -0.45833f, -0.46154f, -0.46429f, -0.46667f,
};

} // namespace

TscDescriptor TscDescriptor::Parse(const TscBytes& bytes) {
    u32 w[8];
    for (int i = 0; i < 8; ++i) {
        w[i] = LoadWord(bytes.data() + 4 * i);
    }
    TscDescriptor d;
    d.wrap_u = As<TscWrapMode>(Bits(w[0], 0, 3));
    d.wrap_v = As<TscWrapMode>(Bits(w[0], 3, 3));
    d.wrap_p = As<TscWrapMode>(Bits(w[0], 6, 3));
    d.depth_compare = Bits(w[0], 9, 1) != 0;
    d.depth_compare_func = As<TscCompareFunc>(Bits(w[0], 10, 3));
    d.srgb_conversion = Bits(w[0], 13, 1) != 0;
    d.font_filter_width = static_cast<u8>(Bits(w[0], 14, 3));
    d.font_filter_height = static_cast<u8>(Bits(w[0], 17, 3));
    d.max_anisotropy = static_cast<u8>(Bits(w[0], 20, 3));
    d.reserved_w0 = w[0] & kReservedW0;

    d.mag_filter = As<TscFilter>(Bits(w[1], 0, 2));
    d.min_filter = As<TscFilter>(Bits(w[1], 4, 2));
    d.mip_filter = As<TscMipFilter>(Bits(w[1], 6, 2));
    d.cubemap_anisotropy = Bits(w[1], 8, 1) != 0;
    d.cubemap_interface_filtering = Bits(w[1], 9, 1) != 0;
    d.reduction_filter = As<TscReduction>(Bits(w[1], 10, 2));
    d.mip_lod_bias = static_cast<u16>(Bits(w[1], 12, 13));
    d.float_coord_normalization = Bits(w[1], 25, 1) != 0;
    d.trilin_opt = static_cast<u8>(Bits(w[1], 26, 5));
    d.reserved_w1 = w[1] & kReservedW1;

    d.min_lod_clamp = static_cast<u16>(Bits(w[2], 0, 12));
    d.max_lod_clamp = static_cast<u16>(Bits(w[2], 12, 12));
    d.srgb_border_color_r = static_cast<u8>(Bits(w[2], 24, 8));

    d.srgb_border_color_g = static_cast<u8>(Bits(w[3], 12, 8));
    d.srgb_border_color_b = static_cast<u8>(Bits(w[3], 20, 8));
    d.reserved_w3 = w[3] & kReservedW3;

    for (int i = 0; i < 4; ++i) {
        d.border_color[i] = w[4 + i];
    }
    return d;
}

TscDescriptor TscDescriptor::Parse(const u8 (&bytes)[32]) {
    TscBytes b;
    std::memcpy(b.data(), bytes, 32);
    return Parse(b);
}

TscBytes TscDescriptor::Encode() const {
    u32 w[8];
    w[0] = Put(Raw(wrap_u), 0, 3) | Put(Raw(wrap_v), 3, 3) | Put(Raw(wrap_p), 6, 3) | Put(depth_compare, 9, 1) |
           Put(Raw(depth_compare_func), 10, 3) | Put(srgb_conversion, 13, 1) | Put(font_filter_width, 14, 3) |
           Put(font_filter_height, 17, 3) | Put(max_anisotropy, 20, 3) | (reserved_w0 & kReservedW0);
    w[1] = Put(Raw(mag_filter), 0, 2) | Put(Raw(min_filter), 4, 2) | Put(Raw(mip_filter), 6, 2) |
           Put(cubemap_anisotropy, 8, 1) | Put(cubemap_interface_filtering, 9, 1) | Put(Raw(reduction_filter), 10, 2) |
           Put(mip_lod_bias, 12, 13) | Put(float_coord_normalization, 25, 1) | Put(trilin_opt, 26, 5) |
           (reserved_w1 & kReservedW1);
    w[2] = Put(min_lod_clamp, 0, 12) | Put(max_lod_clamp, 12, 12) | Put(srgb_border_color_r, 24, 8);
    w[3] = Put(srgb_border_color_g, 12, 8) | Put(srgb_border_color_b, 20, 8) | (reserved_w3 & kReservedW3);
    for (int i = 0; i < 4; ++i) {
        w[4 + i] = border_color[i];
    }
    TscBytes out;
    for (int i = 0; i < 8; ++i) {
        StoreWord(out.data() + 4 * i, w[i]);
    }
    return out;
}

u32 TscDescriptor::AnisotropyRatio() const {
    static constexpr u32 kRatio[8] = {1, 2, 4, 6, 8, 10, 12, 16};
    return kRatio[max_anisotropy & 7];
}

float TscDescriptor::LodBias() const {
    const s32 v = static_cast<s32>(mip_lod_bias ^ 0x1000u) - 0x1000;
    return static_cast<float>(v) / 256.0f;
}

float TscDescriptor::TrilinOptOffset() const {
    return LodSnapForTrilinOpt(trilin_opt);
}

u8 AnisotropyCodeFromRatio(float ratio) {
    if (!(ratio > 1.0f)) {
        return 0;
    }
    if (ratio > 16.0f) {
        ratio = 16.0f;
    }
    const u32 rounded = static_cast<u32>(ratio + 0.5f); // 1..16
    return kAnisoCode[rounded - 1];
}

float LodSnapForTrilinOpt(u32 index) {
    return kLodSnap[index & 31];
}

u32 TrilinOptFromLodSnap(float snap) {
    if (!(snap > 0.0f)) {
        snap = 0.0f;
    }
    for (u32 i = 0; i < 32; ++i) {
        if (-kLodSnap[i] >= snap) {
            return i;
        }
    }
    return 31;
}

u8 FloatToSrgb8(float f) {
    float s;
    if (!(f > 0.0f)) {
        s = 0.0f;
    } else if (f <= 0.0031308f) {
        s = 12.92f * f;
    } else if (f < 1.0f) {
        s = 1.055f * std::pow(f, 1.0f / 2.4f) - 0.055f;
    } else {
        s = 1.0f;
    }
    return static_cast<u8>(static_cast<u32>(s * 255.0f + 0.5f));
}

} // namespace NvnVk::Tex
