// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// See tic.h. The NVN format table below is generated from deko3d's source/maxwell/format_traits.inc (zlib licence,
// Copyright (C) 2018-2020 fincs; only the facts - hardware format, component types, swizzle, sRGB/raw-int flags - are
// used) and verified against Eden's format_lookup_table.cpp (see the test and docs/texture-backing.md).

#include "texture/tic.h"

#include <atomic>
#include <cstring>

#include "nvn_vk_log.h"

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

// word 3 low half, block-linear bits with an unknown meaning (9, 14, 15)
constexpr u32 kBlockLinearReservedMask = (1u << 9) | (3u << 14);

} // namespace

const char* ImageFormatName(ImageFormat format) {
    switch (format) {
#define TIC_NAME(x) case ImageFormat::x: return #x;
        TIC_NAME(R32_G32_B32_A32) TIC_NAME(R32_G32_B32) TIC_NAME(R16_G16_B16_A16) TIC_NAME(R32_G32)
        TIC_NAME(R32_B24G8) TIC_NAME(ETC2_RGB) TIC_NAME(X8B8G8R8) TIC_NAME(A8B8G8R8) TIC_NAME(A2B10G10R10)
        TIC_NAME(ETC2_RGB_PTA) TIC_NAME(ETC2_RGBA) TIC_NAME(R16_G16) TIC_NAME(G8R24) TIC_NAME(G24R8) TIC_NAME(R32)
        TIC_NAME(BC6H_SF16) TIC_NAME(BC6H_UF16) TIC_NAME(A4B4G4R4) TIC_NAME(A5B5G5R1) TIC_NAME(A1B5G5R5)
        TIC_NAME(B5G6R5) TIC_NAME(B6G5R5) TIC_NAME(BC7U) TIC_NAME(G8R8) TIC_NAME(EAC) TIC_NAME(EACX2) TIC_NAME(R16)
        TIC_NAME(Y8_VIDEO) TIC_NAME(R8) TIC_NAME(G4R4) TIC_NAME(R1) TIC_NAME(E5B9G9R9_SHAREDEXP)
        TIC_NAME(BF10GF11RF11) TIC_NAME(G8B8G8R8) TIC_NAME(B8G8R8G8) TIC_NAME(DXT1) TIC_NAME(DXT23) TIC_NAME(DXT45)
        TIC_NAME(DXN1) TIC_NAME(DXN2) TIC_NAME(Z24S8) TIC_NAME(X8Z24) TIC_NAME(S8Z24) TIC_NAME(X4V4Z24__COV4R4V)
        TIC_NAME(X4V4Z24__COV8R8V) TIC_NAME(V8Z24__COV4R12V) TIC_NAME(ZF32) TIC_NAME(ZF32_X24S8)
        TIC_NAME(X8Z24_X20V4S8__COV4R4V) TIC_NAME(X8Z24_X20V4S8__COV8R8V) TIC_NAME(ZF32_X20V4X8__COV4R4V)
        TIC_NAME(ZF32_X20V4X8__COV8R8V) TIC_NAME(ZF32_X20V4S8__COV4R4V) TIC_NAME(ZF32_X20V4S8__COV8R8V)
        TIC_NAME(X8Z24_X16V8S8__COV4R12V) TIC_NAME(ZF32_X16V8X8__COV4R12V) TIC_NAME(ZF32_X16V8S8__COV4R12V)
        TIC_NAME(Z16) TIC_NAME(V8Z24__COV8R24V) TIC_NAME(X8Z24_X16V8S8__COV8R24V) TIC_NAME(ZF32_X16V8X8__COV8R24V)
        TIC_NAME(ZF32_X16V8S8__COV8R24V) TIC_NAME(ASTC_2D_4X4) TIC_NAME(ASTC_2D_5X5) TIC_NAME(ASTC_2D_6X6)
        TIC_NAME(ASTC_2D_8X8) TIC_NAME(ASTC_2D_10X10) TIC_NAME(ASTC_2D_12X12) TIC_NAME(ASTC_2D_5X4)
        TIC_NAME(ASTC_2D_6X5) TIC_NAME(ASTC_2D_8X6) TIC_NAME(ASTC_2D_10X8) TIC_NAME(ASTC_2D_12X10)
        TIC_NAME(ASTC_2D_8X5) TIC_NAME(ASTC_2D_10X5) TIC_NAME(ASTC_2D_10X6)
#undef TIC_NAME
    }
    return nullptr;
}

// ===== Parse / Encode =====================================================================================

TicDescriptor TicDescriptor::Parse(const TicBytes& bytes) {
    u32 w[8];
    for (int i = 0; i < 8; ++i) {
        w[i] = LoadWord(bytes.data() + 4 * i);
    }
    TicDescriptor d;
    d.format = As<ImageFormat>(Bits(w[0], 0, 7));
    d.r_type = As<ComponentType>(Bits(w[0], 7, 3));
    d.g_type = As<ComponentType>(Bits(w[0], 10, 3));
    d.b_type = As<ComponentType>(Bits(w[0], 13, 3));
    d.a_type = As<ComponentType>(Bits(w[0], 16, 3));
    d.x_source = As<SwizzleSource>(Bits(w[0], 19, 3));
    d.y_source = As<SwizzleSource>(Bits(w[0], 22, 3));
    d.z_source = As<SwizzleSource>(Bits(w[0], 25, 3));
    d.w_source = As<SwizzleSource>(Bits(w[0], 28, 3));
    d.pack = Bits(w[0], 31, 1) != 0;

    d.address = static_cast<u64>(w[1]) | static_cast<u64>(Bits(w[2], 0, 16)) << 32;
    d.layer_base = Bits(w[4], 16, 3) | Bits(w[2], 16, 5) << 3 | Bits(w[2], 29, 3) << 8;
    d.header_version = As<TicHeaderVersion>(Bits(w[2], 21, 3));
    d.load_store_hint = Bits(w[2], 24, 1) != 0;
    d.view_coherency_hash = static_cast<u8>(Bits(w[2], 25, 4));

    const u32 low = Bits(w[3], 0, 16);
    d.width_minus_one = Bits(w[4], 0, 16);
    switch (d.header_version) {
    case TicHeaderVersion::BLOCK_LINEAR:
    case TicHeaderVersion::BLOCK_LINEAR_COLOR_KEY:
        d.tile_width_log2 = static_cast<u8>(Bits(low, 0, 3));
        d.tile_height_log2 = static_cast<u8>(Bits(low, 3, 3));
        d.tile_depth_log2 = static_cast<u8>(Bits(low, 6, 3));
        d.sparse_tile_width_log2 = static_cast<u8>(Bits(low, 10, 3));
        d.gob_3d = Bits(low, 13, 1) != 0;
        d.reserved_w3_low = static_cast<u16>(low & kBlockLinearReservedMask);
        break;
    case TicHeaderVersion::PITCH:
    case TicHeaderVersion::PITCH_COLOR_KEY:
        d.pitch = low << 5;
        break;
    case TicHeaderVersion::ONE_D_BUFFER:
        d.width_minus_one |= low << 16;
        break;
    default: // unknown header version: keep the half word opaque
        d.reserved_w3_low = static_cast<u16>(low);
        break;
    }
    d.lod_aniso_quality_2 = Bits(w[3], 16, 1) != 0;
    d.lod_aniso_quality = As<LodQuality>(Bits(w[3], 17, 1));
    d.lod_iso_quality = As<LodQuality>(Bits(w[3], 18, 1));
    d.aniso_coarse_spread_modifier = As<AnisoSpreadModifier>(Bits(w[3], 19, 2));
    d.aniso_spread_scale = static_cast<u8>(Bits(w[3], 21, 5));
    d.use_header_opt_control = Bits(w[3], 26, 1) != 0;
    d.depth_texture = Bits(w[3], 27, 1) != 0;
    d.max_mip_level = static_cast<u8>(Bits(w[3], 28, 4));

    d.aniso_spread_max_log2 = static_cast<u8>(Bits(w[4], 19, 3));
    d.srgb_conversion = Bits(w[4], 22, 1) != 0;
    d.view_type = As<ResourceViewType>(Bits(w[4], 23, 4));
    d.sector_promotion = As<SectorPromotion>(Bits(w[4], 27, 2));
    d.border_size = As<BorderSize>(Bits(w[4], 29, 3));

    d.height_minus_one = Bits(w[5], 0, 16);
    d.depth_minus_one = Bits(w[5], 16, 14);
    d.is_sparse = Bits(w[5], 30, 1) != 0;
    d.normalized_coords = Bits(w[5], 31, 1) != 0;

    d.color_key_op = Bits(w[6], 0, 1) != 0;
    d.trilin_opt = static_cast<u8>(Bits(w[6], 1, 5));
    d.mip_lod_bias = static_cast<u16>(Bits(w[6], 6, 13));
    d.aniso_bias = static_cast<u8>(Bits(w[6], 19, 4));
    d.aniso_fine_spread_func = As<AnisoSpreadFunc>(Bits(w[6], 23, 2));
    d.aniso_coarse_spread_func = As<AnisoSpreadFunc>(Bits(w[6], 25, 2));
    d.max_anisotropy = As<MaxAnisotropy>(Bits(w[6], 27, 3));
    d.aniso_fine_spread_modifier = As<AnisoSpreadModifier>(Bits(w[6], 30, 2));

    if (d.IsColorKey()) {
        d.color_key_value = w[7];
    } else {
        d.view_min_mip_level = static_cast<u8>(Bits(w[7], 0, 4));
        d.view_max_mip_level = static_cast<u8>(Bits(w[7], 4, 4));
        d.msaa_mode = As<MsaaMode>(Bits(w[7], 8, 4));
        d.min_lod_clamp = static_cast<u16>(Bits(w[7], 12, 12));
        d.reserved_w7_high = static_cast<u8>(Bits(w[7], 24, 8));
    }
    return d;
}

TicDescriptor TicDescriptor::Parse(const u8 (&bytes)[32]) {
    TicBytes b;
    std::memcpy(b.data(), bytes, 32);
    return Parse(b);
}

TicBytes TicDescriptor::Encode() const {
    u32 w[8]{};
    w[0] = Put(Raw(format), 0, 7) | Put(Raw(r_type), 7, 3) | Put(Raw(g_type), 10, 3) | Put(Raw(b_type), 13, 3) |
           Put(Raw(a_type), 16, 3) | Put(Raw(x_source), 19, 3) | Put(Raw(y_source), 22, 3) |
           Put(Raw(z_source), 25, 3) | Put(Raw(w_source), 28, 3) | Put(pack, 31, 1);
    w[1] = static_cast<u32>(address);
    w[2] = Put(static_cast<u32>(address >> 32), 0, 16) | Put(layer_base >> 3, 16, 5) | Put(Raw(header_version), 21, 3) |
           Put(load_store_hint, 24, 1) | Put(view_coherency_hash, 25, 4) | Put(layer_base >> 8, 29, 3);

    u32 low = 0;
    u32 width_low = width_minus_one;
    switch (header_version) {
    case TicHeaderVersion::BLOCK_LINEAR:
    case TicHeaderVersion::BLOCK_LINEAR_COLOR_KEY:
        low = Put(tile_width_log2, 0, 3) | Put(tile_height_log2, 3, 3) | Put(tile_depth_log2, 6, 3) |
              Put(sparse_tile_width_log2, 10, 3) | Put(gob_3d, 13, 1) | (reserved_w3_low & kBlockLinearReservedMask);
        break;
    case TicHeaderVersion::PITCH:
    case TicHeaderVersion::PITCH_COLOR_KEY:
        low = Put(pitch >> 5, 0, 16);
        break;
    case TicHeaderVersion::ONE_D_BUFFER:
        low = Put(width_minus_one >> 16, 0, 16);
        break;
    default:
        low = reserved_w3_low;
        break;
    }
    w[3] = Put(low, 0, 16) | Put(lod_aniso_quality_2, 16, 1) | Put(Raw(lod_aniso_quality), 17, 1) |
           Put(Raw(lod_iso_quality), 18, 1) | Put(Raw(aniso_coarse_spread_modifier), 19, 2) |
           Put(aniso_spread_scale, 21, 5) | Put(use_header_opt_control, 26, 1) | Put(depth_texture, 27, 1) |
           Put(max_mip_level, 28, 4);
    w[4] = Put(width_low, 0, 16) | Put(layer_base, 16, 3) | Put(aniso_spread_max_log2, 19, 3) |
           Put(srgb_conversion, 22, 1) | Put(Raw(view_type), 23, 4) | Put(Raw(sector_promotion), 27, 2) |
           Put(Raw(border_size), 29, 3);
    w[5] = Put(height_minus_one, 0, 16) | Put(depth_minus_one, 16, 14) | Put(is_sparse, 30, 1) |
           Put(normalized_coords, 31, 1);
    w[6] = Put(color_key_op, 0, 1) | Put(trilin_opt, 1, 5) | Put(mip_lod_bias, 6, 13) | Put(aniso_bias, 19, 4) |
           Put(Raw(aniso_fine_spread_func), 23, 2) | Put(Raw(aniso_coarse_spread_func), 25, 2) |
           Put(Raw(max_anisotropy), 27, 3) | Put(Raw(aniso_fine_spread_modifier), 30, 2);
    if (IsColorKey()) {
        w[7] = color_key_value;
    } else {
        w[7] = Put(view_min_mip_level, 0, 4) | Put(view_max_mip_level, 4, 4) | Put(Raw(msaa_mode), 8, 4) |
               Put(min_lod_clamp, 12, 12) | Put(reserved_w7_high, 24, 8);
    }
    TicBytes out;
    for (int i = 0; i < 8; ++i) {
        StoreWord(out.data() + 4 * i, w[i]);
    }
    return out;
}

u32 TicDescriptor::Layers() const {
    switch (view_type) {
    case ResourceViewType::_1D_ARRAY:
    case ResourceViewType::_2D_ARRAY:
        return Depth();
    case ResourceViewType::CUBE:
        return 6;
    case ResourceViewType::CUBE_ARRAY:
        return Depth() * 6;
    default:
        return 1;
    }
}

float TicDescriptor::LodBias() const {
    const s32 v = static_cast<s32>(mip_lod_bias ^ 0x1000u) - 0x1000;
    return static_cast<float>(v) / 256.0f;
}

u32 TicDescriptor::AnisotropyRatio() const {
    static constexpr u32 kRatio[8] = {1, 2, 4, 6, 8, 10, 12, 16};
    return kRatio[Raw(max_anisotropy) & 7];
}

u32 TicDescriptor::SampleCount() const {
    switch (msaa_mode) {
    case MsaaMode::MSAA_2X1:
    case MsaaMode::MSAA_2X1_D3D:
        return 2;
    case MsaaMode::MSAA_2X2:
    case MsaaMode::MSAA_2X2_VC4:
    case MsaaMode::MSAA_2X2_VC12:
        return 4;
    case MsaaMode::MSAA_4X2:
    case MsaaMode::MSAA_4X2_D3D:
    case MsaaMode::MSAA_4X2_VC8:
    case MsaaMode::MSAA_4X2_VC24:
        return 8;
    case MsaaMode::MSAA_4X4:
        return 16;
    default:
        return 1;
    }
}

// ===== NVNformat table ====================================================================================

namespace {

using F = ImageFormat;
using N = Nvn::Format;
using S = SwizzleSource;
constexpr ComponentType SN = ComponentType::SNORM;
constexpr ComponentType UN = ComponentType::UNORM;
constexpr ComponentType SI = ComponentType::SINT;
constexpr ComponentType UI = ComponentType::UINT;
constexpr ComponentType FL = ComponentType::FLOAT;

constexpr NvnTicRow Row(N nvn, F fmt, ComponentType r, ComponentType g, ComponentType b, ComponentType a, bool srgb,
                        S x, S y, S z, S w, bool raw_int, bool depth, bool d24, bool preferred) {
    return NvnTicRow{nvn, TicFormatEntry{fmt, r, g, b, a, srgb}, {x, y, z, w}, raw_int, depth, d24, preferred};
}

// Row(nvn, hw format, R,G,B,A types, srgb, identity swizzle x,y,z,w, raw_int, depth, depth_is_d24, reverse_preferred)
constexpr NvnTicRow kRows[] = {
    Row(N::R8, F::R8, UN, UN, UN, UN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R8SN, F::R8, SN, SN, SN, SN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R8UI, F::R8, UI, UI, UI, UI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::R8I, F::R8, SI, SI, SI, SI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::R16F, F::R16, FL, FL, FL, FL, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R16, F::R16, UN, UN, UN, UN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R16SN, F::R16, SN, SN, SN, SN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R16UI, F::R16, UI, UI, UI, UI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::R16I, F::R16, SI, SI, SI, SI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::R32F, F::R32, FL, FL, FL, FL, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::R32UI, F::R32, UI, UI, UI, UI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::R32I, F::R32, SI, SI, SI, SI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG8, F::G8R8, UN, UN, UN, UN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG8SN, F::G8R8, SN, SN, SN, SN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG8UI, F::G8R8, UI, UI, UI, UI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG8I, F::G8R8, SI, SI, SI, SI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG16F, F::R16_G16, FL, FL, FL, FL, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG16, F::R16_G16, UN, UN, UN, UN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG16SN, F::R16_G16, SN, SN, SN, SN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG16UI, F::R16_G16, UI, UI, UI, UI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG16I, F::R16_G16, SI, SI, SI, SI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG32F, F::R32_G32, FL, FL, FL, FL, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RG32UI, F::R32_G32, UI, UI, UI, UI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RG32I, F::R32_G32, SI, SI, SI, SI, false, S::R, S::G, S::ZERO, S::ONE_INT, true, false, false, true),
    Row(N::RGB32F, F::R32_G32_B32, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGB32UI, F::R32_G32_B32, UI, UI, UI, UI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGB32I, F::R32_G32_B32, SI, SI, SI, SI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBA8, F::A8B8G8R8, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA8SN, F::A8B8G8R8, SN, SN, SN, SN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA8UI, F::A8B8G8R8, UI, UI, UI, UI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::RGBA8I, F::A8B8G8R8, SI, SI, SI, SI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::RGBA16F, F::R16_G16_B16_A16, FL, FL, FL, FL, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA16, F::R16_G16_B16_A16, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA16SN, F::R16_G16_B16_A16, SN, SN, SN, SN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA16UI, F::R16_G16_B16_A16, UI, UI, UI, UI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::RGBA16I, F::R16_G16_B16_A16, SI, SI, SI, SI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::RGBA32F, F::R32_G32_B32_A32, FL, FL, FL, FL, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA32UI, F::R32_G32_B32_A32, UI, UI, UI, UI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::RGBA32I, F::R32_G32_B32_A32, SI, SI, SI, SI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::STENCIL8, F::R8, UI, UI, UI, UI, false, S::R, S::ZERO, S::ZERO, S::ONE_INT, false, false, false, true),
    Row(N::DEPTH16, F::Z16, UN, UN, UN, UN, false, S::R, S::R, S::R, S::ONE_FLOAT, false, true, false, true),
    Row(N::DEPTH24, F::Z24S8, UI, UN, UN, UN, false, S::G, S::G, S::G, S::ONE_FLOAT, false, true, true, false),
    Row(N::DEPTH32F, F::ZF32, FL, FL, FL, FL, false, S::R, S::R, S::R, S::ONE_FLOAT, false, true, false, true),
    Row(N::DEPTH24_STENCIL8, F::Z24S8, UI, UN, UN, UN, false, S::G, S::G, S::G, S::ONE_FLOAT, false, true, true, true),
    Row(N::DEPTH32F_STENCIL8, F::ZF32_X24S8, FL, UI, UN, UN, false, S::R, S::R, S::R, S::ONE_FLOAT, false, true, false, true),
    Row(N::RGBX8_SRGB, F::A8B8G8R8, UN, UN, UN, UN, true, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBA8_SRGB, F::A8B8G8R8, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA4, F::A4B4G4R4, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGB5, F::A1B5G5R5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGB5A1, F::A1B5G5R5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGB565, F::B5G6R5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGB10A2, F::A2B10G10R10, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGB10A2UI, F::A2B10G10R10, UI, UI, UI, UI, false, S::R, S::G, S::B, S::A, true, false, false, true),
    Row(N::R11G11B10F, F::BF10GF11RF11, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGB9E5F, F::E5B9G9R9_SHAREDEXP, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGB_DXT1, F::DXT1, UN, UN, UN, UN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBA_DXT1, F::DXT1, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_DXT3, F::DXT23, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_DXT5, F::DXT45, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGB_DXT1_SRGB, F::DXT1, UN, UN, UN, UN, true, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBA_DXT1_SRGB, F::DXT1, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_DXT3_SRGB, F::DXT23, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_DXT5_SRGB, F::DXT45, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGTC1_UNORM, F::DXN1, UN, UN, UN, UN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGTC1_SNORM, F::DXN1, SN, SN, SN, SN, false, S::R, S::ZERO, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGTC2_UNORM, F::DXN2, UN, UN, UN, UN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGTC2_SNORM, F::DXN2, SN, SN, SN, SN, false, S::R, S::G, S::ZERO, S::ONE_FLOAT, false, false, false, true),
    Row(N::BPTC_UNORM, F::BC7U, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::BPTC_UNORM_SRGB, F::BC7U, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::BPTC_SFLOAT, F::BC6H_SF16, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::BPTC_UFLOAT, F::BC6H_UF16, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX8, F::A8B8G8R8, UN, UN, UN, UN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX8SN, F::A8B8G8R8, SN, SN, SN, SN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX8UI, F::A8B8G8R8, UI, UI, UI, UI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBX8I, F::A8B8G8R8, SI, SI, SI, SI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBX16F, F::R16_G16_B16_A16, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX16, F::R16_G16_B16_A16, UN, UN, UN, UN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX16SN, F::R16_G16_B16_A16, SN, SN, SN, SN, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX16UI, F::R16_G16_B16_A16, UI, UI, UI, UI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBX16I, F::R16_G16_B16_A16, SI, SI, SI, SI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBX32F, F::R32_G32_B32_A32, FL, FL, FL, FL, false, S::R, S::G, S::B, S::ONE_FLOAT, false, false, false, true),
    Row(N::RGBX32UI, F::R32_G32_B32_A32, UI, UI, UI, UI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBX32I, F::R32_G32_B32_A32, SI, SI, SI, SI, false, S::R, S::G, S::B, S::ONE_INT, true, false, false, true),
    Row(N::RGBA_ASTC_4x4, F::ASTC_2D_4X4, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_5x4, F::ASTC_2D_5X4, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_5x5, F::ASTC_2D_5X5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_6x5, F::ASTC_2D_6X5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_6x6, F::ASTC_2D_6X6, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x5, F::ASTC_2D_8X5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x6, F::ASTC_2D_8X6, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x8, F::ASTC_2D_8X8, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x5, F::ASTC_2D_10X5, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x6, F::ASTC_2D_10X6, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x8, F::ASTC_2D_10X8, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x10, F::ASTC_2D_10X10, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_12x10, F::ASTC_2D_12X10, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_12x12, F::ASTC_2D_12X12, UN, UN, UN, UN, false, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_4x4_SRGB, F::ASTC_2D_4X4, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_5x4_SRGB, F::ASTC_2D_5X4, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_5x5_SRGB, F::ASTC_2D_5X5, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_6x5_SRGB, F::ASTC_2D_6X5, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_6x6_SRGB, F::ASTC_2D_6X6, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x5_SRGB, F::ASTC_2D_8X5, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x6_SRGB, F::ASTC_2D_8X6, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_8x8_SRGB, F::ASTC_2D_8X8, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x5_SRGB, F::ASTC_2D_10X5, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x6_SRGB, F::ASTC_2D_10X6, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x8_SRGB, F::ASTC_2D_10X8, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_10x10_SRGB, F::ASTC_2D_10X10, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_12x10_SRGB, F::ASTC_2D_12X10, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::RGBA_ASTC_12x12_SRGB, F::ASTC_2D_12X12, UN, UN, UN, UN, true, S::R, S::G, S::B, S::A, false, false, false, true),
    Row(N::BGR565, F::B5G6R5, UN, UN, UN, UN, false, S::B, S::G, S::R, S::ONE_FLOAT, false, false, false, true),
    Row(N::BGR5, F::A1B5G5R5, UN, UN, UN, UN, false, S::B, S::G, S::R, S::ONE_FLOAT, false, false, false, true),
    Row(N::BGR5A1, F::A1B5G5R5, UN, UN, UN, UN, false, S::B, S::G, S::R, S::A, false, false, false, true),
    Row(N::A1BGR5, F::A5B5G5R1, UN, UN, UN, UN, false, S::A, S::B, S::G, S::R, false, false, false, true),
    Row(N::BGRX8, F::A8B8G8R8, UN, UN, UN, UN, false, S::B, S::G, S::R, S::ONE_FLOAT, false, false, false, true),
    Row(N::BGRA8, F::A8B8G8R8, UN, UN, UN, UN, false, S::B, S::G, S::R, S::A, false, false, false, true),
    Row(N::BGRX8_SRGB, F::A8B8G8R8, UN, UN, UN, UN, true, S::B, S::G, S::R, S::ONE_FLOAT, false, false, false, true),
    Row(N::BGRA8_SRGB, F::A8B8G8R8, UN, UN, UN, UN, true, S::B, S::G, S::R, S::A, false, false, false, true),
};
static_assert(sizeof(kRows) / sizeof(kRows[0]) == 119);

struct AliasRow {
    TicFormatEntry key;
    N nvn;
};
// Encodings other guest drivers emit for depth formats (Eden's format_lookup_table.cpp keys); reverse lookup only.
constexpr AliasRow kAliases[] = {
    {{F::ZF32, FL, UI, UI, UI, false}, N::DEPTH32F},
    {{F::Z16, UN, UI, UI, UI, false}, N::DEPTH16},
    {{F::X8Z24, UN, UN, UN, UN, false}, N::DEPTH24},
    {{F::X8Z24, UN, UI, UI, UI, false}, N::DEPTH24},
    {{F::Z24S8, UI, UN, UI, UI, false}, N::DEPTH24_STENCIL8},
    {{F::G24R8, UI, UN, UN, UN, false}, N::DEPTH24_STENCIL8},
    {{F::S8Z24, UN, UI, UI, UI, false}, N::DEPTH24_STENCIL8},
    {{F::R32_B24G8, FL, UI, UN, UN, false}, N::DEPTH32F_STENCIL8},
};

std::array<SwizzleSource, 4> StencilSwizzle(const NvnTicRow& row) {
    const S s = row.depth_is_d24 ? S::R : S::G;
    return {s, s, s, s};
}

} // namespace

std::span<const NvnTicRow> NvnTicTable() {
    return kRows;
}

const NvnTicRow* FindNvnTicRow(Nvn::Format format) {
    for (const NvnTicRow& row : kRows) {
        if (row.nvn == format) {
            return &row;
        }
    }
    return nullptr;
}

std::optional<TicFormat> TicFormatFromNvn(Nvn::Format format, Nvn::TextureDepthStencilMode ds) {
    const NvnTicRow* row = FindNvnTicRow(format);
    if (!row) {
        return std::nullopt;
    }
    TicFormat out{row->key, row->swizzle};
    if (row->depth && ds == Nvn::TextureDepthStencilMode::STENCIL) {
        out.swizzle = StencilSwizzle(*row);
    }
    return out;
}

std::optional<TicFormat> TicFormatFromNvn(Nvn::Format format, Nvn::TextureDepthStencilMode ds,
                                          const std::array<Nvn::TextureSwizzle, 4>& swizzle) {
    auto base = TicFormatFromNvn(format, ds);
    if (!base) {
        return std::nullopt;
    }
    const NvnTicRow* row = FindNvnTicRow(format);
    if (row->depth) {
        return base;
    }
    TicFormat out{base->key, {}};
    for (std::size_t i = 0; i < 4; ++i) {
        switch (swizzle[i]) {
        case Nvn::TextureSwizzle::ZERO:
            out.swizzle[i] = S::ZERO;
            break;
        case Nvn::TextureSwizzle::ONE:
            out.swizzle[i] = row->raw_int ? S::ONE_INT : S::ONE_FLOAT;
            break;
        case Nvn::TextureSwizzle::R:
            out.swizzle[i] = row->swizzle[0];
            break;
        case Nvn::TextureSwizzle::G:
            out.swizzle[i] = row->swizzle[1];
            break;
        case Nvn::TextureSwizzle::B:
            out.swizzle[i] = row->swizzle[2];
            break;
        case Nvn::TextureSwizzle::A:
            out.swizzle[i] = row->swizzle[3];
            break;
        default:
            return std::nullopt;
        }
    }
    return out;
}

std::optional<NvnFormatMatch> NvnFormatFromTic(const TicFormatEntry& key, const std::array<SwizzleSource, 4>& swizzle) {
    const NvnTicRow* first_exact = nullptr;
    const NvnTicRow* first_preferred = nullptr;
    const NvnTicRow* first = nullptr;
    for (const NvnTicRow& row : kRows) {
        if (!(row.key == key)) {
            continue;
        }
        const bool exact = row.swizzle == swizzle || (row.depth && StencilSwizzle(row) == swizzle);
        if (!first) {
            first = &row;
        }
        if (row.reverse_preferred && !first_preferred) {
            first_preferred = &row;
        }
        if (exact && row.reverse_preferred && !first_exact) {
            first_exact = &row;
        }
    }
    if (first_exact) {
        return NvnFormatMatch{first_exact->nvn, true};
    }
    if (first) {
        return NvnFormatMatch{(first_preferred ? first_preferred : first)->nvn, false};
    }
    for (const AliasRow& alias : kAliases) {
        if (alias.key == key) {
            return NvnFormatMatch{alias.nvn, false};
        }
    }
    return std::nullopt;
}

std::optional<NvnFormatMatch> NvnFormatFromTic(const TicDescriptor& tic) {
    return NvnFormatFromTic(
        TicFormatEntry{tic.format, tic.r_type, tic.g_type, tic.b_type, tic.a_type, tic.srgb_conversion},
        {tic.x_source, tic.y_source, tic.z_source, tic.w_source});
}

// ===== BuildTic ===========================================================================================

namespace {

std::atomic<bool> g_logged_format{false};
std::atomic<bool> g_logged_target{false};
std::atomic<bool> g_logged_params{false};

bool IsArrayTarget(Nvn::TextureTarget t) {
    return t == Nvn::TextureTarget::_1D_ARRAY || t == Nvn::TextureTarget::_2D_ARRAY ||
           t == Nvn::TextureTarget::_2D_MULTISAMPLE_ARRAY || t == Nvn::TextureTarget::CUBEMAP_ARRAY;
}

MsaaMode MsaaFromSamples(u32 samples) {
    switch (samples) {
    case 2:
        return MsaaMode::MSAA_2X1_D3D;
    case 4:
        return MsaaMode::MSAA_2X2;
    case 8:
        return MsaaMode::MSAA_4X2_D3D;
    default:
        return MsaaMode::MSAA_1X1;
    }
}

} // namespace

std::optional<TicDescriptor> BuildTic(const TicBuildParams& p) {
    const std::optional<TicFormat> fmt = TicFormatFromNvn(p.format, p.ds_mode, p.swizzle);
    if (!fmt) {
        if (!g_logged_format.exchange(true)) {
            NVNVK_LOG_ERROR("BuildTic: NVNformat 0x%x has no hardware texture format (vertex-only or unsupported)",
                            static_cast<unsigned>(p.format));
        }
        return std::nullopt;
    }
    const bool buffer_target = p.target == Nvn::TextureTarget::BUFFER;
    if (p.width == 0 || p.height == 0 || p.depth == 0 || p.levels == 0 || (!buffer_target && p.width > 65536) ||
        p.height > 65536 || p.depth > 16384 || (p.pitch_linear && (p.pitch % 32 != 0 || p.pitch >= (1u << 21)))) {
        if (!g_logged_params.exchange(true)) {
            NVNVK_LOG_ERROR("BuildTic: invalid size/pitch (%ux%ux%u levels %u pitch %u)", p.width, p.height, p.depth,
                            p.levels, p.pitch);
        }
        return std::nullopt;
    }

    TicDescriptor d;
    d.format = fmt->key.format;
    d.r_type = fmt->key.r;
    d.g_type = fmt->key.g;
    d.b_type = fmt->key.b;
    d.a_type = fmt->key.a;
    d.srgb_conversion = fmt->key.srgb;
    d.x_source = fmt->swizzle[0];
    d.y_source = fmt->swizzle[1];
    d.z_source = fmt->swizzle[2];
    d.w_source = fmt->swizzle[3];

    using T = Nvn::TextureTarget;
    const T target = p.target;
    const bool is_buffer = target == T::BUFFER;
    ResourceViewType view_type = ResourceViewType::_2D;
    if (is_buffer) {
        d.header_version = TicHeaderVersion::ONE_D_BUFFER;
        view_type = ResourceViewType::_1D_BUFFER;
    } else {
        switch (target) {
        case T::_1D: view_type = ResourceViewType::_1D; break;
        case T::_2D:
        case T::_2D_MULTISAMPLE:
        case T::RECTANGLE: view_type = ResourceViewType::_2D; break;
        case T::_3D: view_type = ResourceViewType::_3D; break;
        case T::_1D_ARRAY: view_type = ResourceViewType::_1D_ARRAY; break;
        case T::_2D_ARRAY:
        case T::_2D_MULTISAMPLE_ARRAY: view_type = ResourceViewType::_2D_ARRAY; break;
        case T::CUBEMAP: view_type = ResourceViewType::CUBE; break;
        case T::CUBEMAP_ARRAY: view_type = ResourceViewType::CUBE_ARRAY; break;
        default:
            if (!g_logged_target.exchange(true)) {
                NVNVK_LOG_ERROR("BuildTic: unsupported texture target %u", static_cast<unsigned>(target));
            }
            return std::nullopt;
        }
        if (p.pitch_linear) {
            d.header_version = TicHeaderVersion::PITCH;
            view_type = ResourceViewType::_2D_NO_MIPMAP;
            d.pitch = p.pitch;
        } else {
            d.header_version = TicHeaderVersion::BLOCK_LINEAR;
            if (p.image && (target == T::CUBEMAP || target == T::CUBEMAP_ARRAY)) {
                view_type = ResourceViewType::_2D_ARRAY;
            }
            d.sector_promotion = SectorPromotion::TO_2V;
            d.lod_aniso_quality_2 = true;
            d.lod_aniso_quality = LodQuality::HIGH;
            d.lod_iso_quality = LodQuality::HIGH;
            d.tile_width_log2 = 0;
            d.tile_height_log2 = p.tile_height_log2 & 7;
            d.tile_depth_log2 = p.tile_depth_log2 & 7;
        }
        d.normalized_coords = target != T::RECTANGLE;
        d.border_size = BorderSize::SAMPLER_COLOR;
    }
    d.view_type = view_type;

    if (is_buffer) {
        d.width_minus_one = p.width - 1;
    } else {
        d.msaa_mode = MsaaFromSamples(p.samples);
        u32 height = (target == T::_1D || target == T::_1D_ARRAY) ? 1 : p.height;
        u32 depth = p.depth;
        if (IsArrayTarget(target)) {
            const u32 image_layers = target == T::CUBEMAP_ARRAY ? p.depth * 6 : p.depth;
            const u32 layer_count = p.view_layer_count ? p.view_layer_count
                                                       : (image_layers > p.view_base_layer ? image_layers - p.view_base_layer : 1);
            depth = (target != T::CUBEMAP_ARRAY || p.image) ? layer_count : layer_count / 6;
            if (depth == 0) {
                depth = 1;
            }
        } else if (target == T::CUBEMAP) {
            depth = p.image ? 6 : 1;
        } else if (target != T::_3D) {
            depth = 1;
        }
        d.width_minus_one = p.width - 1;
        d.height_minus_one = height - 1;
        d.depth_minus_one = depth - 1;
        d.aniso_coarse_spread_modifier = AnisoSpreadModifier::NONE;
        d.aniso_spread_scale = 0;
        d.aniso_fine_spread_func = AnisoSpreadFunc::TWO;
        d.aniso_coarse_spread_func = AnisoSpreadFunc::ONE;
        d.aniso_fine_spread_modifier = AnisoSpreadModifier::NONE;

        const u32 max_level = (p.levels >= 16 ? 16u : p.levels) - 1;
        u32 min_view = p.view_base_level > max_level ? max_level : p.view_base_level;
        u32 max_view = max_level;
        if (p.view_level_count) {
            max_view = min_view + p.view_level_count - 1;
            if (max_view > max_level) {
                max_view = max_level;
            }
        }
        d.view_min_mip_level = static_cast<u8>(min_view);
        d.view_max_mip_level = static_cast<u8>(max_view);
        d.max_mip_level = static_cast<u8>(max_level);
    }

    u64 address = p.gpu_address;
    if (IsArrayTarget(target)) {
        address += static_cast<u64>(p.view_base_layer) * p.layer_stride;
    }
    d.address = address & ((1ull << 48) - 1);
    d.load_store_hint = p.image;
    d.layer_base = p.view_base_layer & 0x7FF;
    return d;
}

} // namespace NvnVk::Tex
