// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Tests of TIC/TSC descriptors, the NVN format table and the texture-handle encoding (pure CPU).
// The reference decoders below are an independent second definition: explicit (word, shift, width) triples copied from
// Eden's TICEntry/TSCEntry (video_core/textures/texture.h, GPL-2.0-or-later, Copyright 2018 yuzu Emulator Project).

#include <cstring>
#include <random>
#include <set>

#include "test_framework.h"
#include "texture/texture_handle.h"
#include "texture/tic.h"
#include "texture/tsc.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

u32 Word(const TicBytes& b, int i) {
    return static_cast<u32>(b[4 * i]) | static_cast<u32>(b[4 * i + 1]) << 8 | static_cast<u32>(b[4 * i + 2]) << 16 |
           static_cast<u32>(b[4 * i + 3]) << 24;
}
void SetWord(TicBytes& b, int i, u32 v) {
    for (int k = 0; k < 4; ++k) b[4 * i + k] = static_cast<u8>(v >> (8 * k));
}
constexpr u32 BF(u32 w, unsigned pos, unsigned size) {
    return (w >> pos) & ((1u << size) - 1u);
}

TicBytes RandomBytes(std::mt19937_64& rng) {
    TicBytes b;
    for (auto& x : b) x = static_cast<u8>(rng());
    return b;
}

// ---- field table (word, bit offset, width) from the Eden header; independent of tic.cpp --------------------
struct TicField {
    const char* name;
    int word, lo, width;
    u32 (*get)(const TicDescriptor&);
    void (*set)(TicDescriptor&, u32);
};
#define TF(nm, word, lo, width, member)                                                              \
    {                                                                                                \
        #nm, word, lo, width, [](const TicDescriptor& d) { return static_cast<u32>(d.member); },     \
            [](TicDescriptor& d, u32 v) { d.member = static_cast<decltype(d.member)>(v); }           \
    }
const TicField kTicFields[] = {
    TF(format, 0, 0, 7, format),
    TF(r_type, 0, 7, 3, r_type),
    TF(g_type, 0, 10, 3, g_type),
    TF(b_type, 0, 13, 3, b_type),
    TF(a_type, 0, 16, 3, a_type),
    TF(x_source, 0, 19, 3, x_source),
    TF(y_source, 0, 22, 3, y_source),
    TF(z_source, 0, 25, 3, z_source),
    TF(w_source, 0, 28, 3, w_source),
    TF(pack, 0, 31, 1, pack),
    TF(load_store_hint, 2, 24, 1, load_store_hint),
    TF(view_coherency_hash, 2, 25, 4, view_coherency_hash),
    TF(tile_width_log2, 3, 0, 3, tile_width_log2),
    TF(tile_height_log2, 3, 3, 3, tile_height_log2),
    TF(tile_depth_log2, 3, 6, 3, tile_depth_log2),
    TF(sparse_tile_width_log2, 3, 10, 3, sparse_tile_width_log2),
    TF(gob_3d, 3, 13, 1, gob_3d),
    TF(lod_aniso_quality_2, 3, 16, 1, lod_aniso_quality_2),
    TF(lod_aniso_quality, 3, 17, 1, lod_aniso_quality),
    TF(lod_iso_quality, 3, 18, 1, lod_iso_quality),
    TF(aniso_coarse_spread_modifier, 3, 19, 2, aniso_coarse_spread_modifier),
    TF(aniso_spread_scale, 3, 21, 5, aniso_spread_scale),
    TF(use_header_opt_control, 3, 26, 1, use_header_opt_control),
    TF(depth_texture, 3, 27, 1, depth_texture),
    TF(max_mip_level, 3, 28, 4, max_mip_level),
    TF(width_minus_one, 4, 0, 16, width_minus_one),
    TF(aniso_spread_max_log2, 4, 19, 3, aniso_spread_max_log2),
    TF(srgb_conversion, 4, 22, 1, srgb_conversion),
    TF(view_type, 4, 23, 4, view_type),
    TF(sector_promotion, 4, 27, 2, sector_promotion),
    TF(border_size, 4, 29, 3, border_size),
    TF(height_minus_one, 5, 0, 16, height_minus_one),
    TF(depth_minus_one, 5, 16, 14, depth_minus_one),
    TF(is_sparse, 5, 30, 1, is_sparse),
    TF(normalized_coords, 5, 31, 1, normalized_coords),
    TF(color_key_op, 6, 0, 1, color_key_op),
    TF(trilin_opt, 6, 1, 5, trilin_opt),
    TF(mip_lod_bias, 6, 6, 13, mip_lod_bias),
    TF(aniso_bias, 6, 19, 4, aniso_bias),
    TF(aniso_fine_spread_func, 6, 23, 2, aniso_fine_spread_func),
    TF(aniso_coarse_spread_func, 6, 25, 2, aniso_coarse_spread_func),
    TF(max_anisotropy, 6, 27, 3, max_anisotropy),
    TF(aniso_fine_spread_modifier, 6, 30, 2, aniso_fine_spread_modifier),
    TF(view_min_mip_level, 7, 0, 4, view_min_mip_level),
    TF(view_max_mip_level, 7, 4, 4, view_max_mip_level),
    TF(msaa_mode, 7, 8, 4, msaa_mode),
    TF(min_lod_clamp, 7, 12, 12, min_lod_clamp),
    TF(reserved_w7_high, 7, 24, 8, reserved_w7_high),
};

TicDescriptor BlockLinearBase() {
    TicDescriptor d;
    d.header_version = TicHeaderVersion::BLOCK_LINEAR;
    return d;
}
constexpr u32 kHeaderBits = 3u << 21; // word 2: BLOCK_LINEAR

// ---- Eden-style reference decode of everything (version aware) ---------------------------------------------
void CheckAgainstEden(const TicBytes& bytes) {
    u32 w[8];
    for (int i = 0; i < 8; ++i) w[i] = Word(bytes, i);
    const TicDescriptor d = TicDescriptor::Parse(bytes);
    const u32 version = BF(w[2], 21, 3);
    CHECK_EQ(static_cast<u32>(d.header_version), version);
    CHECK_EQ(static_cast<u32>(d.format), BF(w[0], 0, 7));
    CHECK_EQ(static_cast<u32>(d.r_type), BF(w[0], 7, 3));
    CHECK_EQ(static_cast<u32>(d.g_type), BF(w[0], 10, 3));
    CHECK_EQ(static_cast<u32>(d.b_type), BF(w[0], 13, 3));
    CHECK_EQ(static_cast<u32>(d.a_type), BF(w[0], 16, 3));
    CHECK_EQ(static_cast<u32>(d.x_source), BF(w[0], 19, 3));
    CHECK_EQ(static_cast<u32>(d.y_source), BF(w[0], 22, 3));
    CHECK_EQ(static_cast<u32>(d.z_source), BF(w[0], 25, 3));
    CHECK_EQ(static_cast<u32>(d.w_source), BF(w[0], 28, 3));
    // Eden: address() = address_high << 32 | address_low; layer base = 0_2 | 3_7 << 3 | 8_10 << 8
    CHECK_EQ(d.address, (static_cast<u64>(BF(w[2], 0, 16)) << 32) | w[1]);
    CHECK_EQ(d.layer_base, BF(w[4], 16, 3) | BF(w[2], 16, 5) << 3 | BF(w[2], 29, 3) << 8);
    CHECK_EQ(d.load_store_hint ? 1u : 0u, BF(w[2], 24, 1));
    CHECK_EQ(static_cast<u32>(d.view_coherency_hash), BF(w[2], 25, 4));
    // Eden Width(): buffers (buffer_high_width_minus_one << 16 | buffer_low_width_minus_one) + 1, else width_minus_one + 1
    if (version == 0) {
        CHECK_EQ(d.Width(), static_cast<u64>((BF(w[3], 0, 16) << 16 | BF(w[4], 0, 16)) + 1ull));
    } else {
        CHECK_EQ(d.Width(), static_cast<u64>(BF(w[4], 0, 16)) + 1);
    }
    if (version == 2 || version == 1) {
        CHECK_EQ(d.pitch, BF(w[3], 0, 16) << 5); // Eden Pitch()
    }
    if (version == 3 || version == 4) {
        CHECK_EQ(static_cast<u32>(d.tile_width_log2), BF(w[3], 0, 3));
        CHECK_EQ(static_cast<u32>(d.tile_height_log2), BF(w[3], 3, 3));
        CHECK_EQ(static_cast<u32>(d.tile_depth_log2), BF(w[3], 6, 3));
        CHECK_EQ(static_cast<u32>(d.sparse_tile_width_log2), BF(w[3], 10, 3)); // Eden: tile_width_spacing
    }
    CHECK_EQ(static_cast<u32>(d.max_mip_level), BF(w[3], 28, 4));
    CHECK_EQ(d.depth_texture ? 1u : 0u, BF(w[3], 27, 1));
    CHECK_EQ(d.use_header_opt_control ? 1u : 0u, BF(w[3], 26, 1));
    CHECK_EQ(d.srgb_conversion ? 1u : 0u, BF(w[4], 22, 1));
    CHECK_EQ(static_cast<u32>(d.view_type), BF(w[4], 23, 4));
    CHECK_EQ(static_cast<u32>(d.border_size), BF(w[4], 29, 3));
    CHECK_EQ(d.Height(), BF(w[5], 0, 16) + 1);
    CHECK_EQ(d.Depth(), BF(w[5], 16, 14) + 1);
    CHECK_EQ(d.is_sparse ? 1u : 0u, BF(w[5], 30, 1));
    CHECK_EQ(d.normalized_coords ? 1u : 0u, BF(w[5], 31, 1));
    CHECK_EQ(static_cast<u32>(d.mip_lod_bias), BF(w[6], 6, 13));
    CHECK_EQ(static_cast<u32>(d.max_anisotropy), BF(w[6], 27, 3));
    if (version != 1 && version != 4) {
        CHECK_EQ(static_cast<u32>(d.view_min_mip_level), BF(w[7], 0, 4)); // Eden res_min_mip_level
        CHECK_EQ(static_cast<u32>(d.view_max_mip_level), BF(w[7], 4, 4));
        CHECK_EQ(static_cast<u32>(d.msaa_mode), BF(w[7], 8, 4));
        CHECK_EQ(static_cast<u32>(d.min_lod_clamp), BF(w[7], 12, 12));
    } else {
        CHECK_EQ(d.color_key_value, w[7]);
    }
}

} // namespace

TEST(tic_random_round_trip) {
    std::mt19937_64 rng(0x7101);
    for (int i = 0; i < 400000; ++i) {
        const TicBytes b = RandomBytes(rng);
        const TicDescriptor d = TicDescriptor::Parse(b);
        const TicBytes e = d.Encode();
        if (e != b) {
            CHECK(false);
            std::fprintf(stderr, "  round trip mismatch at iteration %d\n", i);
            return;
        }
        CHECK(TicDescriptor::Parse(e) == d);
    }
    CHECK(true);
}

TEST(tic_matches_eden_bit_layout) {
    std::mt19937_64 rng(0x7102);
    for (int i = 0; i < 60000; ++i) {
        TicBytes b = RandomBytes(rng);
        // cycle through all header versions incl. the invalid ones
        SetWord(b, 2, (Word(b, 2) & ~kHeaderBits) | ((static_cast<u32>(i) % 8u) << 21));
        CheckAgainstEden(b);
    }
}

TEST(tic_every_field_lands_on_its_bits) {
    for (const TicField& f : kTicFields) {
        const u32 max = f.width >= 32 ? 0xFFFFFFFFu : (1u << f.width) - 1u;
        std::set<u32> values{0, 1, max, max >> 1, max - (max > 1 ? 1 : 0)};
        for (unsigned bit = 0; bit < static_cast<unsigned>(f.width); ++bit) values.insert(1u << bit);
        for (u32 v : values) {
            TicDescriptor d = BlockLinearBase();
            f.set(d, v);
            CHECK_EQ(f.get(d), v);
            const TicBytes e = d.Encode();
            for (int wi = 0; wi < 8; ++wi) {
                u32 expect = wi == 2 ? kHeaderBits : 0u;
                if (wi == f.word) expect |= v << f.lo;
                if (Word(e, wi) != expect) {
                    CHECK(false);
                    std::fprintf(stderr, "  field %s value %u: word %d is %08x expected %08x\n", f.name, v, wi,
                                 Word(e, wi), expect);
                }
            }
            const TicDescriptor p = TicDescriptor::Parse(e);
            CHECK_EQ(f.get(p), v);
            CHECK(p == d);
        }
    }
}

TEST(tic_composite_fields) {
    // address: word1 + word2[0:16]
    {
        TicDescriptor d = BlockLinearBase();
        d.address = 0x1234'5678'9ABCull;
        const TicBytes e = d.Encode();
        CHECK_EQ(Word(e, 1), 0x56789ABCu);
        CHECK_EQ(BF(Word(e, 2), 0, 16), 0x1234u);
        CHECK_EQ(TicDescriptor::Parse(e).address, d.address);
    }
    // layer base: 11 bits spread over word4[16:19], word2[16:21], word2[29:32]
    for (u32 v : {0u, 1u, 7u, 8u, 0xFFu, 0x100u, 0x7FFu, 0x555u, 0x2AAu}) {
        TicDescriptor d = BlockLinearBase();
        d.layer_base = v;
        const TicBytes e = d.Encode();
        CHECK_EQ(BF(Word(e, 4), 16, 3), v & 7u);
        CHECK_EQ(BF(Word(e, 2), 16, 5), (v >> 3) & 31u);
        CHECK_EQ(BF(Word(e, 2), 29, 3), (v >> 8) & 7u);
        CHECK_EQ(TicDescriptor::Parse(e).layer_base, v);
    }
    // pitch linear: word3[0:16] = pitch / 32
    for (u32 pitch : {32u, 64u, 7680u, 0x1FFFE0u}) {
        TicDescriptor d;
        d.header_version = TicHeaderVersion::PITCH;
        d.pitch = pitch;
        const TicBytes e = d.Encode();
        CHECK_EQ(BF(Word(e, 3), 0, 16), pitch >> 5);
        CHECK_EQ(TicDescriptor::Parse(e).pitch, pitch);
    }
    // 1D buffer: 32 bit width - 1 across word3[0:16] (high) and word4[0:16] (low)
    for (u32 wm1 : {0u, 0xFFFFu, 0x10000u, 0x12345678u, 0xFFFFFFFFu}) {
        TicDescriptor d;
        d.header_version = TicHeaderVersion::ONE_D_BUFFER;
        d.width_minus_one = wm1;
        const TicBytes e = d.Encode();
        CHECK_EQ(BF(Word(e, 3), 0, 16), wm1 >> 16);
        CHECK_EQ(BF(Word(e, 4), 0, 16), wm1 & 0xFFFFu);
        const TicDescriptor p = TicDescriptor::Parse(e);
        CHECK_EQ(p.width_minus_one, wm1);
        CHECK_EQ(p.Width(), static_cast<u64>(wm1) + 1);
    }
    // colour key header versions: word 7 is the key value
    for (auto ver : {TicHeaderVersion::PITCH_COLOR_KEY, TicHeaderVersion::BLOCK_LINEAR_COLOR_KEY}) {
        TicDescriptor d;
        d.header_version = ver;
        d.color_key_value = 0xA5C3'1E7Fu;
        const TicBytes e = d.Encode();
        CHECK_EQ(Word(e, 7), 0xA5C31E7Fu);
        CHECK(TicDescriptor::Parse(e) == d);
        CHECK(d.IsColorKey());
    }
    // derived values
    {
        TicDescriptor d;
        d.mip_lod_bias = 0x1FFF; // -1/256
        CHECK(d.LodBias() == -1.0f / 256.0f);
        d.mip_lod_bias = 0x0100;
        CHECK(d.LodBias() == 1.0f);
        d.mip_lod_bias = 0x1000; // most negative: -16
        CHECK(d.LodBias() == -16.0f);
        d.max_mip_level = 9;
        CHECK_EQ(d.MipLevels(), 10u);
        d.view_min_mip_level = 2;
        d.view_max_mip_level = 5;
        CHECK_EQ(d.ViewMipLevels(), 4u);
        d.view_type = ResourceViewType::CUBE_ARRAY;
        d.depth_minus_one = 3;
        CHECK_EQ(d.Layers(), 24u);
        d.view_type = ResourceViewType::CUBE;
        CHECK_EQ(d.Layers(), 6u);
        d.view_type = ResourceViewType::_2D_ARRAY;
        CHECK_EQ(d.Layers(), 4u);
        d.view_type = ResourceViewType::_2D;
        CHECK_EQ(d.Layers(), 1u);
        const u32 ratios[8] = {1, 2, 4, 6, 8, 10, 12, 16};
        for (u32 i = 0; i < 8; ++i) {
            d.max_anisotropy = static_cast<MaxAnisotropy>(i);
            CHECK_EQ(d.AnisotropyRatio(), ratios[i]);
        }
    }
}

TEST(tic_known_word0_values) {
    // RGBA8 UNORM: format 0x08, components 2, swizzle R G B A = 2 3 4 5  (matches Eden's A8B8G8R8 + UNORM + RGBA)
    const auto f = TicFormatFromNvn(Nvn::Format::RGBA8);
    CHECK(f.has_value());
    TicDescriptor d;
    d.format = f->key.format;
    d.r_type = f->key.r;
    d.g_type = f->key.g;
    d.b_type = f->key.b;
    d.a_type = f->key.a;
    d.x_source = f->swizzle[0];
    d.y_source = f->swizzle[1];
    d.z_source = f->swizzle[2];
    d.w_source = f->swizzle[3];
    const u32 expect = 0x08u | 2u << 7 | 2u << 10 | 2u << 13 | 2u << 16 | 2u << 19 | 3u << 22 | 4u << 25 | 5u << 28;
    CHECK_EQ(Word(d.Encode(), 0), expect);
    CHECK_EQ(expect, 0x5 << 28 | 0x4 << 25 | 0x3 << 22 | 0x2 << 19 | 0x2 << 16 | 0x2 << 13 | 0x2 << 10 | 0x2 << 7 | 0x08);
    CHECK(std::string(ImageFormatName(ImageFormat::BC7U)) == "BC7U");
    CHECK(ImageFormatName(static_cast<ImageFormat>(0x41 + 0x3F)) == nullptr);
    CHECK_EQ(static_cast<u32>(ImageFormat::ASTC_2D_12X12), 0x46u);
    CHECK_EQ(static_cast<u32>(ImageFormat::ASTC_2D_10X6), 0x57u);
}

// ===== NVN format table ====================================================================================

TEST(nvn_tic_table_shape) {
    const auto table = NvnTicTable();
    CHECK_EQ(table.size(), 119u);
    std::set<u32> seen;
    u32 prev = 0;
    for (const NvnTicRow& r : table) {
        CHECK(seen.insert(static_cast<u32>(r.nvn)).second);
        CHECK(static_cast<u32>(r.nvn) > prev); // enum order
        prev = static_cast<u32>(r.nvn);
        CHECK(ImageFormatName(r.key.format) != nullptr);
        for (auto c : {r.key.r, r.key.g, r.key.b, r.key.a}) {
            CHECK(static_cast<u32>(c) >= 1 && static_cast<u32>(c) <= 7);
        }
        for (auto s : r.swizzle) CHECK(static_cast<u32>(s) != 1);
        CHECK(FindNvnTicRow(r.nvn) == &r);
    }
    // vertex-only and unsupported formats are absent
    for (Nvn::Format f : {Nvn::Format::NONE, Nvn::Format::RGB8, Nvn::Format::RGB16F, Nvn::Format::R8_UI2F,
                          Nvn::Format::RGBA32_I2F, Nvn::Format::RGB10A2SN, Nvn::Format::RGB10A2I,
                          Nvn::Format::RGB10A2_UI2F}) {
        CHECK(FindNvnTicRow(f) == nullptr);
        CHECK(!TicFormatFromNvn(f).has_value());
    }
    // everything from the enum: 0x01..0x9C, 156 formats, 119 textureable + 37 absent
    u32 present = 0;
    for (u32 v = 1; v <= 0x9C; ++v) present += FindNvnTicRow(static_cast<Nvn::Format>(v)) != nullptr;
    CHECK_EQ(present, 119u);
}

TEST(nvn_tic_table_spot_checks) {
    struct Case {
        Nvn::Format f;
        ImageFormat hw;
        ComponentType t;
        bool srgb;
        SwizzleSource sw[4];
    };
    using S = SwizzleSource;
    const Case cases[] = {
        {Nvn::Format::RGBA8, ImageFormat::A8B8G8R8, ComponentType::UNORM, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::BGRA8, ImageFormat::A8B8G8R8, ComponentType::UNORM, false, {S::B, S::G, S::R, S::A}},
        {Nvn::Format::RGBX8, ImageFormat::A8B8G8R8, ComponentType::UNORM, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::RGBA8_SRGB, ImageFormat::A8B8G8R8, ComponentType::UNORM, true, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGBA8UI, ImageFormat::A8B8G8R8, ComponentType::UINT, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGBX8UI, ImageFormat::A8B8G8R8, ComponentType::UINT, false, {S::R, S::G, S::B, S::ONE_INT}},
        {Nvn::Format::R8, ImageFormat::R8, ComponentType::UNORM, false, {S::R, S::ZERO, S::ZERO, S::ONE_FLOAT}},
        {Nvn::Format::R8I, ImageFormat::R8, ComponentType::SINT, false, {S::R, S::ZERO, S::ZERO, S::ONE_INT}},
        {Nvn::Format::RG16F, ImageFormat::R16_G16, ComponentType::FLOAT, false, {S::R, S::G, S::ZERO, S::ONE_FLOAT}},
        {Nvn::Format::RGBA32F, ImageFormat::R32_G32_B32_A32, ComponentType::FLOAT, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGB32F, ImageFormat::R32_G32_B32, ComponentType::FLOAT, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::R11G11B10F, ImageFormat::BF10GF11RF11, ComponentType::FLOAT, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::RGB9E5F, ImageFormat::E5B9G9R9_SHAREDEXP, ComponentType::FLOAT, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::RGB10A2, ImageFormat::A2B10G10R10, ComponentType::UNORM, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGBA_DXT5, ImageFormat::DXT45, ComponentType::UNORM, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGBA_DXT5_SRGB, ImageFormat::DXT45, ComponentType::UNORM, true, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGB_DXT1, ImageFormat::DXT1, ComponentType::UNORM, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::RGTC1_UNORM, ImageFormat::DXN1, ComponentType::UNORM, false, {S::R, S::ZERO, S::ZERO, S::ONE_FLOAT}},
        {Nvn::Format::RGTC2_SNORM, ImageFormat::DXN2, ComponentType::SNORM, false, {S::R, S::G, S::ZERO, S::ONE_FLOAT}},
        {Nvn::Format::BPTC_UNORM, ImageFormat::BC7U, ComponentType::UNORM, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::BPTC_SFLOAT, ImageFormat::BC6H_SF16, ComponentType::FLOAT, false, {S::R, S::G, S::B, S::ONE_FLOAT}},
        {Nvn::Format::RGBA_ASTC_8x6, ImageFormat::ASTC_2D_8X6, ComponentType::UNORM, false, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::RGBA_ASTC_12x12_SRGB, ImageFormat::ASTC_2D_12X12, ComponentType::UNORM, true, {S::R, S::G, S::B, S::A}},
        {Nvn::Format::DEPTH16, ImageFormat::Z16, ComponentType::UNORM, false, {S::R, S::R, S::R, S::ONE_FLOAT}},
        {Nvn::Format::DEPTH32F, ImageFormat::ZF32, ComponentType::FLOAT, false, {S::R, S::R, S::R, S::ONE_FLOAT}},
        {Nvn::Format::DEPTH24_STENCIL8, ImageFormat::Z24S8, ComponentType::UINT, false, {S::G, S::G, S::G, S::ONE_FLOAT}},
        {Nvn::Format::DEPTH32F_STENCIL8, ImageFormat::ZF32_X24S8, ComponentType::FLOAT, false, {S::R, S::R, S::R, S::ONE_FLOAT}},
    };
    for (const Case& c : cases) {
        const auto f = TicFormatFromNvn(c.f);
        CHECK(f.has_value());
        if (!f) continue;
        CHECK(f->key.format == c.hw);
        CHECK(f->key.srgb == c.srgb);
        if (c.f == Nvn::Format::RGBA_DXT5_SRGB || c.f == Nvn::Format::DEPTH24_STENCIL8 ||
            c.f == Nvn::Format::DEPTH32F_STENCIL8) {
            continue; // component types checked below
        }
        CHECK(f->key.r == c.t);
        for (int i = 0; i < 4; ++i) CHECK(f->swizzle[i] == c.sw[i]);
    }
    // depth/stencil component types (deko3d table): Z24S8 = {UINT, UNORM, UNORM, UNORM}, ZF32_X24S8 = {FLOAT, UINT, UNORM, UNORM}
    const auto z24 = *TicFormatFromNvn(Nvn::Format::DEPTH24_STENCIL8);
    CHECK(z24.key.r == ComponentType::UINT && z24.key.g == ComponentType::UNORM && z24.key.b == ComponentType::UNORM &&
          z24.key.a == ComponentType::UNORM);
    const auto z32 = *TicFormatFromNvn(Nvn::Format::DEPTH32F_STENCIL8);
    CHECK(z32.key.r == ComponentType::FLOAT && z32.key.g == ComponentType::UINT && z32.key.b == ComponentType::UNORM);
    // stencil views: Z24S8 -> R (the UINT stencil), ZF32_X24S8 -> G
    const auto s24 = *TicFormatFromNvn(Nvn::Format::DEPTH24_STENCIL8, Nvn::TextureDepthStencilMode::STENCIL);
    for (auto s : s24.swizzle) CHECK(s == S::R);
    const auto s32 = *TicFormatFromNvn(Nvn::Format::DEPTH32F_STENCIL8, Nvn::TextureDepthStencilMode::STENCIL);
    for (auto s : s32.swizzle) CHECK(s == S::G);
}

TEST(nvn_tic_round_trip_every_format) {
    // formats whose TIC contents are identical to an earlier row: expected alias results
    const auto alias = [](Nvn::Format f) -> Nvn::Format {
        if (f == Nvn::Format::STENCIL8) return Nvn::Format::R8UI;
        if (f == Nvn::Format::DEPTH24) return Nvn::Format::DEPTH24_STENCIL8;
        return f;
    };
    for (const NvnTicRow& row : NvnTicTable()) {
        for (auto ds : {Nvn::TextureDepthStencilMode::DEPTH, Nvn::TextureDepthStencilMode::STENCIL}) {
            const auto fmt = TicFormatFromNvn(row.nvn, ds);
            CHECK(fmt.has_value());
            const auto back = NvnFormatFromTic(fmt->key, fmt->swizzle);
            CHECK(back.has_value());
            if (!back) continue;
            const bool alias_row = alias(row.nvn) != row.nvn;
            if (alias_row) {
                CHECK(back->format == alias(row.nvn));
            } else {
                CHECK(back->format == row.nvn);
            }
            CHECK(back->exact);
            // through a full descriptor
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
            const auto via = NvnFormatFromTic(TicDescriptor::Parse(d.Encode()));
            CHECK(via.has_value() && via->format == back->format);
        }
    }
    // the identity-swizzle rows of different NVN formats never collide except the two documented aliases
    std::set<std::string> keys;
    u32 collisions = 0;
    for (const NvnTicRow& row : NvnTicTable()) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "%u/%u%u%u%u/%d/%u%u%u%u", static_cast<u32>(row.key.format),
                      static_cast<u32>(row.key.r), static_cast<u32>(row.key.g), static_cast<u32>(row.key.b),
                      static_cast<u32>(row.key.a), row.key.srgb, static_cast<u32>(row.swizzle[0]),
                      static_cast<u32>(row.swizzle[1]), static_cast<u32>(row.swizzle[2]),
                      static_cast<u32>(row.swizzle[3]));
        collisions += keys.insert(buf).second ? 0 : 1;
    }
    CHECK_EQ(collisions, 2u);
}

TEST(nvn_tic_swizzle_composition) {
    using TS = Nvn::TextureSwizzle;
    using S = SwizzleSource;
    // identity
    auto f = TicFormatFromNvn(Nvn::Format::RGBA8, Nvn::TextureDepthStencilMode::DEPTH, {TS::R, TS::G, TS::B, TS::A});
    CHECK(f && f->swizzle[0] == S::R && f->swizzle[3] == S::A);
    // BGRA8 (hardware A8B8G8R8 with B,G,R,A) + user swizzle (A,R,G,B): x gets the format's A, y R-source=B, ...
    f = TicFormatFromNvn(Nvn::Format::BGRA8, Nvn::TextureDepthStencilMode::DEPTH, {TS::A, TS::R, TS::G, TS::B});
    CHECK(f && f->swizzle[0] == S::A && f->swizzle[1] == S::B && f->swizzle[2] == S::G && f->swizzle[3] == S::R);
    // ZERO / ONE: ONE is integer one for integer formats, float one otherwise
    f = TicFormatFromNvn(Nvn::Format::R32UI, Nvn::TextureDepthStencilMode::DEPTH, {TS::ZERO, TS::ONE, TS::R, TS::ONE});
    CHECK(f && f->swizzle[0] == S::ZERO && f->swizzle[1] == S::ONE_INT && f->swizzle[2] == S::R && f->swizzle[3] == S::ONE_INT);
    f = TicFormatFromNvn(Nvn::Format::R8, Nvn::TextureDepthStencilMode::DEPTH, {TS::ONE, TS::ONE, TS::ONE, TS::ONE});
    CHECK(f && f->swizzle[0] == S::ONE_FLOAT);
    // depth formats ignore the swizzle (hardware depth view is fixed)
    f = TicFormatFromNvn(Nvn::Format::DEPTH32F, Nvn::TextureDepthStencilMode::DEPTH, {TS::ZERO, TS::ZERO, TS::ZERO, TS::ZERO});
    CHECK(f && f->swizzle[0] == S::R && f->swizzle[3] == S::ONE_FLOAT);
    // invalid swizzle value
    f = TicFormatFromNvn(Nvn::Format::RGBA8, Nvn::TextureDepthStencilMode::DEPTH,
                         {static_cast<TS>(9), TS::G, TS::B, TS::A});
    CHECK(!f.has_value());
    // a user-modified swizzle is still found, flagged inexact
    const auto m = NvnFormatFromTic(TicFormatEntry{ImageFormat::A8B8G8R8, ComponentType::UNORM, ComponentType::UNORM,
                                                  ComponentType::UNORM, ComponentType::UNORM, false},
                                    {S::A, S::A, S::A, S::A});
    CHECK(m && m->format == Nvn::Format::RGBA8 && !m->exact);
    const auto bgra = NvnFormatFromTic(TicFormatEntry{ImageFormat::A8B8G8R8, ComponentType::UNORM, ComponentType::UNORM,
                                                      ComponentType::UNORM, ComponentType::UNORM, false},
                                       {S::B, S::G, S::R, S::A});
    CHECK(bgra && bgra->format == Nvn::Format::BGRA8 && bgra->exact);
}

TEST(nvn_tic_reverse_aliases_and_unknown) {
    using C = ComponentType;
    using S = SwizzleSource;
    const std::array<S, 4> any{S::R, S::R, S::R, S::ONE_FLOAT};
    struct Alias {
        ImageFormat f;
        C r, g, b, a;
        Nvn::Format expect;
    };
    const Alias aliases[] = {
        {ImageFormat::ZF32, C::FLOAT, C::UINT, C::UINT, C::UINT, Nvn::Format::DEPTH32F},
        {ImageFormat::Z16, C::UNORM, C::UINT, C::UINT, C::UINT, Nvn::Format::DEPTH16},
        {ImageFormat::X8Z24, C::UNORM, C::UNORM, C::UNORM, C::UNORM, Nvn::Format::DEPTH24},
        {ImageFormat::X8Z24, C::UNORM, C::UINT, C::UINT, C::UINT, Nvn::Format::DEPTH24},
        {ImageFormat::Z24S8, C::UINT, C::UNORM, C::UINT, C::UINT, Nvn::Format::DEPTH24_STENCIL8},
        {ImageFormat::G24R8, C::UINT, C::UNORM, C::UNORM, C::UNORM, Nvn::Format::DEPTH24_STENCIL8},
        {ImageFormat::S8Z24, C::UNORM, C::UINT, C::UINT, C::UINT, Nvn::Format::DEPTH24_STENCIL8},
        {ImageFormat::R32_B24G8, C::FLOAT, C::UINT, C::UNORM, C::UNORM, Nvn::Format::DEPTH32F_STENCIL8},
    };
    for (const Alias& a : aliases) {
        const auto m = NvnFormatFromTic(TicFormatEntry{a.f, a.r, a.g, a.b, a.a, false}, any);
        CHECK(m.has_value() && m->format == a.expect && !m->exact);
    }
    // no NVN format: G4R4, ETC2, nonsense component types, unknown format values
    CHECK(!NvnFormatFromTic(TicFormatEntry{ImageFormat::G4R4, C::UNORM, C::UNORM, C::UNORM, C::UNORM, false}, any));
    CHECK(!NvnFormatFromTic(TicFormatEntry{ImageFormat::ETC2_RGB, C::UNORM, C::UNORM, C::UNORM, C::UNORM, false}, any));
    CHECK(!NvnFormatFromTic(TicFormatEntry{ImageFormat::A8B8G8R8, C::FLOAT, C::UNORM, C::UNORM, C::UNORM, false}, any));
    CHECK(!NvnFormatFromTic(TicFormatEntry{static_cast<ImageFormat>(0x7F), C::UNORM, C::UNORM, C::UNORM, C::UNORM, false}, any));
}


// ===== cross-check against Eden's PixelFormatFromTextureInfo ================================================

TEST(nvn_tic_table_matches_eden_format_lookup) {
    using C = ComponentType;
    constexpr C SN = C::SNORM, UN = C::UNORM, SI = C::SINT, UI = C::UINT, FL = C::FLOAT;
    struct EdenKey {
        u32 format;
        C r, g, b, a;
        bool srgb;
    };
    // every `case Hash(...)` of Eden's video_core/texture_cache/format_lookup_table.cpp (extracted mechanically, 111 keys)
    static const EdenKey kEden[] = {
    {0x01, FL, FL, FL, FL, false},
    {0x01, SI, SI, SI, SI, false},
    {0x01, UI, UI, UI, UI, false},
    {0x02, FL, FL, FL, FL, false},
    {0x03, FL, FL, FL, FL, false},
    {0x03, SI, SI, SI, SI, false},
    {0x03, SN, SN, SN, SN, false},
    {0x03, UI, UI, UI, UI, false},
    {0x03, UN, UN, UN, UN, false},
    {0x04, FL, FL, FL, FL, false},
    {0x04, SI, SI, SI, SI, false},
    {0x04, UI, UI, UI, UI, false},
    {0x05, FL, UI, UN, UN, false},
    {0x06, UN, UN, UN, UN, false},
    {0x06, UN, UN, UN, UN, true},
    {0x08, SI, SI, SI, SI, false},
    {0x08, SN, SN, SN, SN, false},
    {0x08, UI, UI, UI, UI, false},
    {0x08, UN, UN, UN, UN, false},
    {0x08, UN, UN, UN, UN, true},
    {0x09, UI, UI, UI, UI, false},
    {0x09, UN, UN, UN, UN, false},
    {0x0A, UN, UN, UN, UN, false},
    {0x0A, UN, UN, UN, UN, true},
    {0x0B, UN, UN, UN, UN, false},
    {0x0B, UN, UN, UN, UN, true},
    {0x0C, FL, FL, FL, FL, false},
    {0x0C, SI, SI, SI, SI, false},
    {0x0C, SN, SN, SN, SN, false},
    {0x0C, UI, UI, UI, UI, false},
    {0x0C, UN, UN, UN, UN, false},
    {0x0E, UI, UN, UN, UN, false},
    {0x0F, FL, FL, FL, FL, false},
    {0x0F, SI, SI, SI, SI, false},
    {0x0F, UI, UI, UI, UI, false},
    {0x10, FL, FL, FL, FL, false},
    {0x11, FL, FL, FL, FL, false},
    {0x12, UN, UN, UN, UN, false},
    {0x13, UN, UN, UN, UN, false},
    {0x14, UN, UN, UN, UN, false},
    {0x15, UN, UN, UN, UN, false},
    {0x17, UN, UN, UN, UN, false},
    {0x17, UN, UN, UN, UN, true},
    {0x18, SI, SI, SI, SI, false},
    {0x18, SN, SN, SN, SN, false},
    {0x18, UI, UI, UI, UI, false},
    {0x18, UN, UN, UN, UN, false},
    {0x19, SN, SN, SN, SN, false},
    {0x19, UN, UN, UN, UN, false},
    {0x1A, SN, SN, SN, SN, false},
    {0x1A, UN, UN, UN, UN, false},
    {0x1B, FL, FL, FL, FL, false},
    {0x1B, SI, SI, SI, SI, false},
    {0x1B, SN, SN, SN, SN, false},
    {0x1B, UI, UI, UI, UI, false},
    {0x1B, UN, UN, UN, UN, false},
    {0x1D, SI, SI, SI, SI, false},
    {0x1D, SN, SN, SN, SN, false},
    {0x1D, UI, UI, UI, UI, false},
    {0x1D, UN, UN, UN, UN, false},
    {0x1E, UN, UN, UN, UN, false},
    {0x20, FL, FL, FL, FL, false},
    {0x21, FL, FL, FL, FL, false},
    {0x24, UN, UN, UN, UN, false},
    {0x24, UN, UN, UN, UN, true},
    {0x25, UN, UN, UN, UN, false},
    {0x25, UN, UN, UN, UN, true},
    {0x26, UN, UN, UN, UN, false},
    {0x26, UN, UN, UN, UN, true},
    {0x27, SN, SN, SN, SN, false},
    {0x27, UN, UN, UN, UN, false},
    {0x28, SN, SN, SN, SN, false},
    {0x28, UN, UN, UN, UN, false},
    {0x29, UI, UN, UI, UI, false},
    {0x29, UI, UN, UN, UN, false},
    {0x2A, UN, UI, UI, UI, false},
    {0x2A, UN, UN, UN, UN, false},
    {0x2B, UN, UI, UI, UI, false},
    {0x2F, FL, FL, FL, FL, false},
    {0x2F, FL, UI, UI, UI, false},
    {0x30, FL, UI, UN, UN, false},
    {0x3A, UN, UI, UI, UI, false},
    {0x3A, UN, UN, UN, UN, false},
    {0x40, UN, UN, UN, UN, false},
    {0x40, UN, UN, UN, UN, true},
    {0x41, UN, UN, UN, UN, false},
    {0x41, UN, UN, UN, UN, true},
    {0x42, UN, UN, UN, UN, false},
    {0x42, UN, UN, UN, UN, true},
    {0x44, UN, UN, UN, UN, false},
    {0x44, UN, UN, UN, UN, true},
    {0x45, UN, UN, UN, UN, false},
    {0x45, UN, UN, UN, UN, true},
    {0x46, UN, UN, UN, UN, false},
    {0x46, UN, UN, UN, UN, true},
    {0x50, UN, UN, UN, UN, false},
    {0x50, UN, UN, UN, UN, true},
    {0x51, UN, UN, UN, UN, false},
    {0x51, UN, UN, UN, UN, true},
    {0x52, UN, UN, UN, UN, false},
    {0x52, UN, UN, UN, UN, true},
    {0x53, UN, UN, UN, UN, false},
    {0x53, UN, UN, UN, UN, true},
    {0x54, UN, UN, UN, UN, false},
    {0x54, UN, UN, UN, UN, true},
    {0x55, UN, UN, UN, UN, false},
    {0x55, UN, UN, UN, UN, true},
    {0x56, UN, UN, UN, UN, false},
    {0x56, UN, UN, UN, UN, true},
    {0x57, UN, UN, UN, UN, false},
    {0x57, UN, UN, UN, UN, true},
    };
    CHECK_EQ(sizeof(kEden) / sizeof(kEden[0]), 111u);
    const auto in_eden = [&](const TicFormatEntry& k) {
        for (const EdenKey& e : kEden) {
            if (e.format == static_cast<u32>(k.format) && e.r == k.r && e.g == k.g && e.b == k.b && e.a == k.a &&
                e.srgb == k.srgb) {
                return true;
            }
        }
        return false;
    };
    // (1) every NVN texture format decodes in Eden, except RGB32UI/RGB32I (Eden only has R32G32B32 float)
    u32 missing = 0;
    for (const NvnTicRow& row : NvnTicTable()) {
        if (!in_eden(row.key)) {
            ++missing;
            CHECK(row.nvn == Nvn::Format::RGB32UI || row.nvn == Nvn::Format::RGB32I);
        }
    }
    CHECK_EQ(missing, 2u);
    // (2) every Eden key maps back to an NVNformat, except G4R4 and the ETC2/EAC keys (no NVNformat: 1 + 6 + 4 keys)
    u32 unmapped = 0;
    for (const EdenKey& e : kEden) {
        const TicFormatEntry k{static_cast<ImageFormat>(e.format), e.r, e.g, e.b, e.a, e.srgb};
        const auto m = NvnFormatFromTic(k, {SwizzleSource::R, SwizzleSource::G, SwizzleSource::B, SwizzleSource::A});
        if (!m) {
            ++unmapped;
            // NVN has no ETC2/EAC formats and no 4-bit G4R4
            const bool no_nvn = k.format == ImageFormat::G4R4 || k.format == ImageFormat::ETC2_RGB ||
                                k.format == ImageFormat::ETC2_RGB_PTA || k.format == ImageFormat::ETC2_RGBA ||
                                k.format == ImageFormat::EAC || k.format == ImageFormat::EACX2;
            CHECK(no_nvn);
        }
    }
    CHECK_EQ(unmapped, 11u);
}

// ===== BuildTic ============================================================================================

TEST(build_tic_2d_block_linear) {
    TicBuildParams p;
    p.format = Nvn::Format::RGBA8;
    p.target = Nvn::TextureTarget::_2D;
    p.gpu_address = 0x4'0123'4000ull;
    p.width = 1920;
    p.height = 1080;
    p.levels = 1;
    p.tile_height_log2 = 4;
    const auto d = BuildTic(p);
    CHECK(d.has_value());
    if (!d) return;
    CHECK(d->header_version == TicHeaderVersion::BLOCK_LINEAR);
    CHECK(d->view_type == ResourceViewType::_2D);
    CHECK_EQ(d->address, 0x4'0123'4000ull);
    CHECK_EQ(d->Width(), 1920u);
    CHECK_EQ(d->Height(), 1080u);
    CHECK_EQ(d->Depth(), 1u);
    CHECK_EQ(d->tile_width_log2, 0);
    CHECK_EQ(d->tile_height_log2, 4);
    CHECK_EQ(d->tile_depth_log2, 0);
    CHECK_EQ(d->MipLevels(), 1u);
    CHECK_EQ(d->ViewMipLevels(), 1u);
    CHECK(d->normalized_coords);
    CHECK(d->border_size == BorderSize::SAMPLER_COLOR);
    CHECK(d->sector_promotion == SectorPromotion::TO_2V);
    CHECK(d->lod_aniso_quality_2 && d->lod_aniso_quality == LodQuality::HIGH && d->lod_iso_quality == LodQuality::HIGH);
    CHECK(d->aniso_fine_spread_func == AnisoSpreadFunc::TWO && d->aniso_coarse_spread_func == AnisoSpreadFunc::ONE);
    CHECK(d->msaa_mode == MsaaMode::MSAA_1X1);
    CHECK(!d->srgb_conversion && !d->load_store_hint);
    CHECK(TicDescriptor::Parse(d->Encode()) == *d);
    const auto m = NvnFormatFromTic(*d);
    CHECK(m && m->format == Nvn::Format::RGBA8 && m->exact);
}

TEST(build_tic_variants) {
    TicBuildParams base;
    base.format = Nvn::Format::RGBA8_SRGB;
    base.width = 256;
    base.height = 128;
    base.gpu_address = 0x4'0000'0000ull;
    {   // sRGB + mips + view range
        TicBuildParams p = base;
        p.levels = 9;
        p.view_base_level = 2;
        p.view_level_count = 3;
        const auto d = BuildTic(p);
        CHECK(d && d->srgb_conversion);
        CHECK_EQ(d->MipLevels(), 9u);
        CHECK_EQ(d->view_min_mip_level, 2);
        CHECK_EQ(d->view_max_mip_level, 4);
        p.view_level_count = 100; // clamped to the image
        CHECK_EQ(BuildTic(p)->view_max_mip_level, 8);
        p.view_base_level = 50;   // clamped to the last level
        CHECK_EQ(BuildTic(p)->view_min_mip_level, 8);
        p.levels = 40;            // 4 bit field: 16 levels max
        CHECK_EQ(BuildTic(p)->MipLevels(), 16u);
    }
    {   // 2D array with a view of layers 2..4 (address offset by the layer stride, base layer recorded)
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::_2D_ARRAY;
        p.depth = 8;
        p.layer_stride = 0x20000;
        p.view_base_layer = 2;
        p.view_layer_count = 3;
        const auto d = BuildTic(p);
        CHECK(d && d->view_type == ResourceViewType::_2D_ARRAY);
        CHECK_EQ(d->Depth(), 3u);
        CHECK_EQ(d->address, 0x4'0000'0000ull + 2 * 0x20000);
        CHECK_EQ(d->layer_base, 2u);
        p.view_layer_count = 0; // rest of the array
        CHECK_EQ(BuildTic(p)->Depth(), 6u);
    }
    {   // cube map: depth 1 for sampling, 6 faces as 2D array for image use
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::CUBEMAP;
        const auto d = BuildTic(p);
        CHECK(d && d->view_type == ResourceViewType::CUBE && d->Depth() == 1);
        p.image = true;
        const auto i = BuildTic(p);
        CHECK(i && i->view_type == ResourceViewType::_2D_ARRAY && i->Depth() == 6 && i->load_store_hint);
    }
    {   // cube array of 3 cubes: TIC depth is the cube count when sampled
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::CUBEMAP_ARRAY;
        p.depth = 3;
        const auto d = BuildTic(p);
        CHECK(d && d->view_type == ResourceViewType::CUBE_ARRAY && d->Depth() == 3 && d->Layers() == 18);
    }
    {   // 3D
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::_3D;
        p.depth = 64;
        p.tile_depth_log2 = 3;
        const auto d = BuildTic(p);
        CHECK(d && d->view_type == ResourceViewType::_3D && d->Depth() == 64 && d->tile_depth_log2 == 3);
    }
    {   // 1D forces height 1
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::_1D;
        const auto d = BuildTic(p);
        CHECK(d && d->Height() == 1 && d->view_type == ResourceViewType::_1D);
    }
    {   // rectangle: unnormalised coordinates
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::RECTANGLE;
        const auto d = BuildTic(p);
        CHECK(d && !d->normalized_coords && d->view_type == ResourceViewType::_2D);
    }
    {   // multisample
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::_2D_MULTISAMPLE;
        p.samples = 4;
        CHECK(BuildTic(p)->msaa_mode == MsaaMode::MSAA_2X2);
        p.samples = 2;
        CHECK(BuildTic(p)->msaa_mode == MsaaMode::MSAA_2X1_D3D);
        p.samples = 8;
        CHECK(BuildTic(p)->msaa_mode == MsaaMode::MSAA_4X2_D3D);
        CHECK_EQ(BuildTic(p)->SampleCount(), 8u);
    }
    {   // pitch linear
        TicBuildParams p = base;
        p.pitch_linear = true;
        p.pitch = 1024;
        const auto d = BuildTic(p);
        CHECK(d && d->header_version == TicHeaderVersion::PITCH && d->pitch == 1024 &&
              d->view_type == ResourceViewType::_2D_NO_MIPMAP);
        p.pitch = 100; // not a multiple of 32
        CHECK(!BuildTic(p).has_value());
    }
    {   // buffer: 32 bit width
        TicBuildParams p = base;
        p.target = Nvn::TextureTarget::BUFFER;
        p.format = Nvn::Format::R32F;
        p.width = 1u << 20;
        const auto d = BuildTic(p);
        CHECK(d && d->IsBuffer() && d->view_type == ResourceViewType::_1D_BUFFER && d->Width() == (1u << 20));
    }
    {   // swizzle + depth stencil mode
        TicBuildParams p = base;
        p.format = Nvn::Format::DEPTH24_STENCIL8;
        p.ds_mode = Nvn::TextureDepthStencilMode::STENCIL;
        const auto d = BuildTic(p);
        CHECK(d && d->x_source == SwizzleSource::R && d->w_source == SwizzleSource::R);
    }
    {   // failures: vertex-only format, zero size, oversize
        TicBuildParams p = base;
        p.format = Nvn::Format::RGB8;
        CHECK(!BuildTic(p).has_value());
        p = base;
        p.width = 0;
        CHECK(!BuildTic(p).has_value());
        p = base;
        p.width = 70000;
        CHECK(!BuildTic(p).has_value());
    }
}

// ===== TSC ================================================================================================

namespace {

struct TscField {
    const char* name;
    int word, lo, width;
    u32 (*get)(const TscDescriptor&);
    void (*set)(TscDescriptor&, u32);
};
#define SF(nm, word, lo, width, member)                                                              \
    {                                                                                                \
        #nm, word, lo, width, [](const TscDescriptor& d) { return static_cast<u32>(d.member); },     \
            [](TscDescriptor& d, u32 v) { d.member = static_cast<decltype(d.member)>(v); }           \
    }
const TscField kTscFields[] = {
    SF(wrap_u, 0, 0, 3, wrap_u),
    SF(wrap_v, 0, 3, 3, wrap_v),
    SF(wrap_p, 0, 6, 3, wrap_p),
    SF(depth_compare, 0, 9, 1, depth_compare),
    SF(depth_compare_func, 0, 10, 3, depth_compare_func),
    SF(srgb_conversion, 0, 13, 1, srgb_conversion),
    SF(font_filter_width, 0, 14, 3, font_filter_width),
    SF(font_filter_height, 0, 17, 3, font_filter_height),
    SF(max_anisotropy, 0, 20, 3, max_anisotropy),
    SF(mag_filter, 1, 0, 2, mag_filter),
    SF(min_filter, 1, 4, 2, min_filter),
    SF(mip_filter, 1, 6, 2, mip_filter),
    SF(cubemap_anisotropy, 1, 8, 1, cubemap_anisotropy),
    SF(cubemap_interface_filtering, 1, 9, 1, cubemap_interface_filtering),
    SF(reduction_filter, 1, 10, 2, reduction_filter),
    SF(mip_lod_bias, 1, 12, 13, mip_lod_bias),
    SF(float_coord_normalization, 1, 25, 1, float_coord_normalization),
    SF(trilin_opt, 1, 26, 5, trilin_opt),
    SF(min_lod_clamp, 2, 0, 12, min_lod_clamp),
    SF(max_lod_clamp, 2, 12, 12, max_lod_clamp),
    SF(srgb_border_color_r, 2, 24, 8, srgb_border_color_r),
    SF(srgb_border_color_g, 3, 12, 8, srgb_border_color_g),
    SF(srgb_border_color_b, 3, 20, 8, srgb_border_color_b),
    SF(border_color_r, 4, 0, 32, border_color[0]),
    SF(border_color_g, 5, 0, 32, border_color[1]),
    SF(border_color_b, 6, 0, 32, border_color[2]),
    SF(border_color_a, 7, 0, 32, border_color[3]),
};

} // namespace

TEST(tsc_random_round_trip_and_eden_layout) {
    std::mt19937_64 rng(0x7203);
    for (int i = 0; i < 300000; ++i) {
        TscBytes b;
        for (auto& x : b) x = static_cast<u8>(rng());
        const TscDescriptor d = TscDescriptor::Parse(b);
        if (d.Encode() != b) {
            CHECK(false);
            return;
        }
        CHECK(TscDescriptor::Parse(d.Encode()) == d);
        if (i % 5 == 0) {
            u32 w[8];
            for (int k = 0; k < 8; ++k) w[k] = Word(b, k);
            // Eden TSCEntry
            CHECK_EQ(static_cast<u32>(d.wrap_u), BF(w[0], 0, 3));
            CHECK_EQ(static_cast<u32>(d.wrap_v), BF(w[0], 3, 3));
            CHECK_EQ(static_cast<u32>(d.wrap_p), BF(w[0], 6, 3));
            CHECK_EQ(d.depth_compare ? 1u : 0u, BF(w[0], 9, 1));
            CHECK_EQ(static_cast<u32>(d.depth_compare_func), BF(w[0], 10, 3));
            CHECK_EQ(d.srgb_conversion ? 1u : 0u, BF(w[0], 13, 1));
            CHECK_EQ(static_cast<u32>(d.max_anisotropy), BF(w[0], 20, 3));
            CHECK_EQ(static_cast<u32>(d.mag_filter), BF(w[1], 0, 2));
            CHECK_EQ(static_cast<u32>(d.min_filter), BF(w[1], 4, 2));
            CHECK_EQ(static_cast<u32>(d.mip_filter), BF(w[1], 6, 2)); // Eden mipmap_filter
            CHECK_EQ(d.cubemap_anisotropy ? 1u : 0u, BF(w[1], 8, 1));
            CHECK_EQ(d.cubemap_interface_filtering ? 1u : 0u, BF(w[1], 9, 1));
            CHECK_EQ(static_cast<u32>(d.reduction_filter), BF(w[1], 10, 2));
            CHECK_EQ(static_cast<u32>(d.mip_lod_bias), BF(w[1], 12, 13));
            CHECK_EQ(d.float_coord_normalization ? 1u : 0u, BF(w[1], 25, 1));
            CHECK_EQ(static_cast<u32>(d.trilin_opt), BF(w[1], 26, 5));
            CHECK_EQ(static_cast<u32>(d.min_lod_clamp), BF(w[2], 0, 12));
            CHECK_EQ(static_cast<u32>(d.max_lod_clamp), BF(w[2], 12, 12));
            CHECK_EQ(static_cast<u32>(d.srgb_border_color_r), BF(w[2], 24, 8));
            CHECK_EQ(static_cast<u32>(d.srgb_border_color_g), BF(w[3], 12, 8));
            CHECK_EQ(static_cast<u32>(d.srgb_border_color_b), BF(w[3], 20, 8));
            for (int k = 0; k < 4; ++k) CHECK_EQ(d.border_color[k], w[4 + k]);
        }
    }
}

TEST(tsc_every_field_lands_on_its_bits) {
    for (const TscField& f : kTscFields) {
        const u32 max = f.width >= 32 ? 0xFFFFFFFFu : (1u << f.width) - 1u;
        std::set<u32> values{0, 1, max, max >> 1};
        for (int bit = 0; bit < f.width; ++bit) values.insert(1u << bit);
        for (u32 v : values) {
            TscDescriptor d;
            f.set(d, v);
            const TscBytes e = d.Encode();
            for (int wi = 0; wi < 8; ++wi) {
                const u32 expect = wi == f.word ? (v << f.lo) : 0u;
                if (Word(e, wi) != expect) {
                    CHECK(false);
                    std::fprintf(stderr, "  field %s value %u: word %d is %08x expected %08x\n", f.name, v, wi,
                                 Word(e, wi), expect);
                }
            }
            CHECK_EQ(f.get(TscDescriptor::Parse(e)), v);
        }
    }
}

TEST(tsc_derived_values) {
    TscDescriptor d;
    d.mip_lod_bias = 0x1FFF;
    CHECK(d.LodBias() == -1.0f / 256.0f);
    d.mip_lod_bias = 0x0F00; // 15.0
    CHECK(d.LodBias() == 15.0f);
    d.min_lod_clamp = 256;
    d.max_lod_clamp = 0xFFF;
    CHECK(d.MinLod() == 1.0f);
    CHECK(d.MaxLod() == 4095.0f / 256.0f);
    const u32 ratios[8] = {1, 2, 4, 6, 8, 10, 12, 16};
    for (u8 i = 0; i < 8; ++i) {
        d.max_anisotropy = i;
        CHECK_EQ(d.AnisotropyRatio(), ratios[i]);
    }
    // deko3d anisoTable over round(ratio)
    const u8 expect_code[17] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7};
    for (int r = 1; r <= 16; ++r) CHECK_EQ(AnisotropyCodeFromRatio(static_cast<float>(r)), expect_code[r]);
    CHECK_EQ(AnisotropyCodeFromRatio(0.0f), 0);
    CHECK_EQ(AnisotropyCodeFromRatio(100.0f), 7);
    CHECK_EQ(AnisotropyCodeFromRatio(15.6f), 7);
    CHECK_EQ(AnisotropyCodeFromRatio(1.4f), 0);
    // lod snap
    CHECK_EQ(TrilinOptFromLodSnap(0.0f), 0u);
    CHECK_EQ(TrilinOptFromLodSnap(0.1f), 2u);
    CHECK_EQ(TrilinOptFromLodSnap(10.0f), 31u);
    CHECK(LodSnapForTrilinOpt(2) == -0.1f);
    // sRGB encode
    CHECK_EQ(FloatToSrgb8(0.0f), 0);
    CHECK_EQ(FloatToSrgb8(-1.0f), 0);
    CHECK_EQ(FloatToSrgb8(1.0f), 255);
    CHECK_EQ(FloatToSrgb8(2.0f), 255);
    CHECK_EQ(FloatToSrgb8(0.5f), 188);
    CHECK_EQ(FloatToSrgb8(0.002f), 7); // linear segment: 12.92 * 0.002 * 255 + 0.5
}

// ===== texture handles =====================================================================================

TEST(texture_handle_traced_values) {
    struct Triple {
        u32 tex, smp;
        u64 handle;
    };
    // every (nvnDeviceGetTextureHandle args, return) pair of the title-screen traces (4 identical runs)
    const Triple traced[] = {
    {289, 258, 0x110200121ull}, {291, 258, 0x110200123ull}, {292, 258, 0x110200124ull}, {293, 258, 0x110200125ull},
    {294, 256, 0x110000126ull}, {295, 256, 0x110000127ull}, {296, 256, 0x110000128ull}, {299, 258, 0x11020012bull},
    {300, 258, 0x11020012cull}, {301, 256, 0x11000012dull}, {312, 258, 0x110200138ull}, {313, 258, 0x110200139ull},
    {314, 258, 0x11020013aull}, {315, 258, 0x11020013bull}, {316, 258, 0x11020013cull}, {317, 258, 0x11020013dull},
    {318, 258, 0x11020013eull}, {319, 258, 0x11020013full}, {320, 258, 0x110200140ull}, {322, 258, 0x110200142ull},
    {323, 258, 0x110200143ull}, {324, 258, 0x110200144ull}, {325, 258, 0x110200145ull}, {326, 258, 0x110200146ull},
    {327, 258, 0x110200147ull}, {332, 256, 0x11000014cull}, {333, 258, 0x11020014dull}, {334, 256, 0x11000014eull},
    {335, 258, 0x11020014full}, {336, 256, 0x110000150ull}, {337, 258, 0x110200151ull}, {338, 256, 0x110000152ull},
    {339, 258, 0x110200153ull}, {370, 256, 0x110000172ull}, {371, 266, 0x110a00173ull}, {372, 258, 0x110200174ull}
    };
    CHECK_EQ(sizeof(traced) / sizeof(traced[0]), 36u);
    for (const Triple& t : traced) {
        CHECK_EQ(MakeTextureHandle(t.tex, t.smp), t.handle);
        const HandleParts p = SplitTextureHandle(t.handle);
        CHECK_EQ(p.texture_id, t.tex);
        CHECK_EQ(p.sampler_id, t.smp);
        CHECK(p.Flag32());
        CHECK_EQ(JoinTextureHandle(p), t.handle);
        CHECK_EQ(ShaderHandleWord(t.handle), static_cast<u32>(t.smp << 20 | t.tex));
    }
    // handles the game passed to nvnCommandBufferBindTexture (34 distinct, incl. the null handle)
    const u64 bound[] = {
    0x0ull, 0x110000126ull, 0x110000127ull, 0x110000128ull,
    0x11000012dull, 0x11000014eull, 0x110000150ull, 0x110000152ull,
    0x110200121ull, 0x110200123ull, 0x110200124ull, 0x110200125ull,
    0x11020012bull, 0x11020012cull, 0x110200138ull, 0x110200139ull,
    0x11020013aull, 0x11020013bull, 0x11020013cull, 0x11020013dull,
    0x11020013eull, 0x11020013full, 0x110200140ull, 0x110200142ull,
    0x110200143ull, 0x110200144ull, 0x110200145ull, 0x110200146ull,
    0x110200147ull, 0x11020014full, 0x110200151ull, 0x110200153ull,
    0x110200174ull, 0x110a00173ull
    };
    for (u64 h : bound) {
        const HandleParts p = SplitTextureHandle(h);
        CHECK_EQ(JoinTextureHandle(p), h);
        if (h == 0) {
            CHECK(!p.Flag32());
        } else {
            CHECK(p.Flag32());
            CHECK_EQ(p.upper, 1u);
            CHECK_EQ(MakeTextureHandle(p.texture_id, p.sampler_id), h);
        }
    }
    // image handles: 302 -> 0x12e, 304 -> 0x130, no bit 32
    CHECK_EQ(MakeImageHandle(302), 0x12eull);
    CHECK_EQ(MakeImageHandle(304), 0x130ull);
    CHECK(!SplitTextureHandle(MakeImageHandle(302)).Flag32());
}

TEST(texture_handle_properties) {
    // lossless over arbitrary 64-bit values
    std::mt19937_64 rng(0x7301);
    for (int i = 0; i < 100000; ++i) {
        const u64 v = rng();
        CHECK_EQ(JoinTextureHandle(SplitTextureHandle(v)), v);
        const HandleParts p = SplitTextureHandle(v);
        CHECK(p.texture_id < (1u << 20) && p.sampler_id < (1u << 12));
        CHECK_EQ(ShaderHandleWord(v), static_cast<u32>(v));
    }
    // ids are masked to their width
    CHECK_EQ(MakeTextureHandle(0x1FFFFF, 0x1FFF), kTextureHandleFlag | (0xFFFull << 20) | 0xFFFFFull);
    CHECK_EQ(MakeTextureHandle(0, 0), kTextureHandleFlag);
    // separate handles OR into the shader-visible combined word  [INFERENCE encodings]
    for (u32 tex : {0u, 300u, 0xFFFFFu}) {
        for (u32 smp : {0u, 256u, 0xFFFu}) {
            CHECK_EQ(CombineSeparateHandles(MakeSeparateTextureHandle(tex), MakeSeparateSamplerHandle(smp)),
                     ShaderHandleWord(MakeTextureHandle(tex, smp)));
        }
    }
    CHECK_EQ(MakeSeparateSamplerHandle(256), 256ull << 20);
    CHECK_EQ(ShaderHandleWord(MakeTexelFetchHandle(301)), 301u);
    CHECK_EQ(SplitTextureHandle(MakeTexelFetchHandle(301)).sampler_id, 0u);
    CHECK_EQ(kHandleCbufTextureBase + 31 * kHandleCbufStride, 0x118u);
    CHECK_EQ(kHandleCbufImageBase + 1 * kHandleCbufStride, 0x128u);
    CHECK_EQ(kHandleCbufImageBase + 2 * kHandleCbufStride, 0x130u);
}
