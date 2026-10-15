// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVN texture storage layout (NvnVk::TextureLayout) against an INDEPENDENT re-implementation written in this file from the
// documented algorithm: the Tegra X1 block-linear layout as described by deko3d's dk_image.cpp (zlib licence; the math is
// re-derived here in a different formulation: closed forms instead of the shift loops) and by the layout facts documented in
// texture_layout.h. No driver-reported sizes and no game data are used: the expected values are computed, over a generated
// grid of formats x targets x sizes x mip counts x flags plus a seeded random sweep.
//
// Reference algorithm (all quantities in GOBs = 64 B x 8 rows = 512 B, "block" = compression block, 1x1 for plain formats):
//   level l:  w = max(1, (width*sx) >> l), h = max(1, (height*sy) >> l), d = max(1, depth >> l)  (3D only)
//             blocks_x = ceil(w / block_w), blocks_y = ceil(h / block_h), gobs_x = ceil(blocks_x * bytes_per_block / 64),
//             gobs_y = ceil(blocks_y / 8)
//   base tile height (2D, block-linear) th0 = largest power of two <= min(16, ceil((1.5 * blocks_y_base) / 8)); 3D: tile depth td0 =
//             largest power of two <= min(16, 1.5 * depth); video-decode textures use th0 = 2; a packaged layout supplies th0/td0.
//   level tile height th = min(th0, ceil_pow2(gobs_y)), level tile depth td = min(td0, ceil_pow2(d))
//   level size = gobs_x * round_up(gobs_y, th) * round_up(d, td) * 512; levels are packed back to back.
//   layered targets: layer stride = round_up(sum of level sizes, 512 * th' * td') with th' = min(th0, ceil_pow2(ceil(base blocks_y / 8))),
//             td' = min(td0, ceil_pow2(layers)); total = stride * layers.
//   a texture with the compressible flag whose format has a compression kind (depth/stencil or 4/8/16 bytes per block) is rounded to
//             a 64 KiB big page and aligned to it; everything else is aligned to one GOB (512 B).
//   pitch-linear: stride = given, else round_up(bytes_per_block * width, 32) (128 for linear render targets); size = stride * rows.
//   buffer textures: size = bytes_per_block * width, alignment = bytes_per_block (4 for the 12 byte format).

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include "test_framework.h"
#include "catalog/nvn_types.h"
#include "texture_layout.h"

namespace TL = NvnVk::TextureLayout;

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---- independent format table (names from nvn.h, geometry from the format definitions) -----------------------------------
struct RefFormat {
    Nvn::Format format;
    u32 block_w, block_h, bytes;
    bool depth_or_stencil;
};

const RefFormat kRefFormats[] = {
    {Nvn::Format::R8, 1, 1, 1, false},
    {Nvn::Format::RG8, 1, 1, 2, false},
    {Nvn::Format::RGB8, 1, 1, 3, false},
    {Nvn::Format::RGBA8, 1, 1, 4, false},
    {Nvn::Format::RG16F, 1, 1, 4, false},
    {Nvn::Format::R11G11B10F, 1, 1, 4, false},
    {Nvn::Format::RGBA16F, 1, 1, 8, false},
    {Nvn::Format::RGB32F, 1, 1, 12, false},
    {Nvn::Format::RGBA32F, 1, 1, 16, false},
    {Nvn::Format::DEPTH16, 1, 1, 2, true},
    {Nvn::Format::DEPTH32F, 1, 1, 4, true},
    {Nvn::Format::DEPTH24_STENCIL8, 1, 1, 4, true},
    {Nvn::Format::DEPTH32F_STENCIL8, 1, 1, 8, true},
    {Nvn::Format::STENCIL8, 1, 1, 1, true},
    {Nvn::Format::RGB_DXT1, 4, 4, 8, false},
    {Nvn::Format::RGBA_DXT5, 4, 4, 16, false},
    {Nvn::Format::BPTC_UNORM, 4, 4, 16, false},
    {Nvn::Format::RGBA_ASTC_4x4, 4, 4, 16, false},
    {Nvn::Format::RGBA_ASTC_10x5, 10, 5, 16, false},
    {Nvn::Format::RGBA_ASTC_12x12, 12, 12, 16, false},
};

// ---- reference layout -------------------------------------------------------------------------------------------------------
struct RefLevel {
    u64 offset{}, size{};
};
struct RefLayout {
    bool valid{};
    u64 size{}, alignment{}, layer_stride{};
    u32 layers{1}, stride{};
    std::vector<RefLevel> levels;
};

u64 RoundUp(u64 v, u64 a) {
    return (v + a - 1) / a * a;
}
u64 CeilDiv(u64 a, u64 b) {
    return (a + b - 1) / b;
}
u32 CeilPow2(u64 v) {
    u32 p = 1;
    while (p < v) p *= 2;
    return p;
}
u32 FloorPow2Capped(u64 v, u32 cap) {
    u32 p = 1;
    while (p * 2 <= v && p * 2 <= cap) p *= 2;
    return p;
}

struct RefInput {
    u32 target, flags;
    long long width, height, depth, levels, samples, stride;
    bool packaged = false;
    u32 packaged_word0 = 0;
    RefFormat fmt;
};

RefLayout Reference(const RefInput& in) {
    RefLayout r;
    if ((in.flags & TL::kFlagSparse) || in.width < 1 || in.height < 0 || in.depth < 0 || in.levels < 1 || in.levels > 20) {
        return r; // invalid
    }
    const RefFormat& f = in.fmt;
    const u32 t = in.target;
    const bool is_1d = t == TL::kTarget1D || t == TL::kTarget1DArray || t == TL::kTargetBuffer;
    const bool is_3d = t == TL::kTarget3D;
    const bool layered = t == TL::kTarget1DArray || t == TL::kTarget2DArray || t == TL::kTarget2DMultisampleArray ||
                         t == TL::kTargetCubemap || t == TL::kTargetCubemapArray;
    u64 w = static_cast<u64>(in.width);
    u64 h = std::max<long long>(1, in.height);
    u64 d = std::max<long long>(1, in.depth);
    u32 layers = 1;
    if (t == TL::kTarget1DArray) {
        layers = static_cast<u32>(h);
        h = 1;
    } else if (t == TL::kTarget2DArray || t == TL::kTarget2DMultisampleArray) {
        layers = static_cast<u32>(d);
    } else if (t == TL::kTargetCubemap) {
        layers = 6;
    } else if (t == TL::kTargetCubemapArray) {
        layers = static_cast<u32>(d) * 6;
    }
    if (is_1d) h = 1;
    const u64 depth_dim = layered ? layers : (is_3d ? d : 1);
    u32 levels = static_cast<u32>(in.levels);
    const bool ms = t == TL::kTarget2DMultisample || t == TL::kTarget2DMultisampleArray;
    if (ms || t == TL::kTargetRectangle || t == TL::kTargetBuffer) levels = 1;
    u32 sx = 1, sy = 1;
    if (ms) {
        sx = in.samples == 2 ? 2 : in.samples == 4 ? 2 : in.samples == 8 ? 4 : 1;
        sy = in.samples == 4 ? 2 : in.samples == 8 ? 2 : 1;
    }
    r.layers = layers;

    if (t == TL::kTargetBuffer) {
        r.size = static_cast<u64>(f.bytes) * w;
        r.layer_stride = r.size;
        r.alignment = f.bytes == 12 ? 4 : f.bytes;
        r.levels.push_back({0, r.size});
        r.valid = true;
        return r;
    }
    if (in.flags & TL::kFlagLinear) {
        if (is_1d || is_3d || layered || levels > 1) return r; // not representable
        const u64 align = (in.flags & TL::kFlagLinearRenderTarget) ? 128 : 32;
        const u64 stride = in.stride > 0 ? static_cast<u64>(in.stride) : RoundUp(f.bytes * w, align);
        r.stride = static_cast<u32>(stride);
        r.size = stride * CeilDiv(h, f.block_h);
        r.layer_stride = r.size;
        r.alignment = align;
        r.levels.push_back({0, r.size});
        r.valid = true;
        return r;
    }

    // base tile sizes
    u32 th0 = 1, td0 = 1;
    if (in.packaged) {
        th0 = 1u << (in.packaged_word0 & 0xF);
        td0 = 1u << ((in.packaged_word0 >> 4) & 0xF);
        if ((in.packaged_word0 & 0xF) > 5 || ((in.packaged_word0 >> 4) & 0xF) > 5) return r;
    } else if (in.flags & TL::kFlagVideoDecode) {
        th0 = 2;
    } else if (!is_1d && !is_3d) {
        u64 rows = h * sy;
        if (f.block_h > 1) rows = CeilDiv(rows, f.block_h);
        th0 = FloorPow2Capped(CeilDiv(rows + rows / 2, 8), 16);
    } else if (is_3d) {
        td0 = FloorPow2Capped(d + d / 2, 16);
    }

    u64 offset = 0;
    for (u32 l = 0; l < levels; ++l) {
        const u64 lw = std::max<u64>(1, (w * sx) >> l);
        const u64 lh = is_1d ? 1 : std::max<u64>(1, (h * sy) >> l);
        const u64 ld = is_3d ? std::max<u64>(1, d >> l) : 1;
        const u64 bx = CeilDiv(lw, f.block_w);
        const u64 by = CeilDiv(lh, f.block_h);
        const u64 gx = CeilDiv(bx * f.bytes, 64);
        const u64 gy = CeilDiv(by, 8);
        const u32 th = std::min<u32>(th0, CeilPow2(gy));
        const u32 td = std::min<u32>(td0, CeilPow2(ld));
        const u64 size = gx * RoundUp(gy, th) * RoundUp(ld, td) * 512;
        r.levels.push_back({offset, size});
        offset += size;
    }
    u64 layer_size = offset;
    if (layered) {
        const u32 th = std::min<u32>(th0, CeilPow2(CeilDiv(CeilDiv(h, f.block_h), 8)));
        const u32 td = std::min<u32>(td0, CeilPow2(depth_dim));
        layer_size = RoundUp(layer_size, 512ull * th * td);
    }
    r.layer_stride = layer_size;
    r.size = layered ? layer_size * layers : layer_size;
    const bool has_kind = f.depth_or_stencil || f.bytes == 4 || f.bytes == 8 || f.bytes == 16;
    if ((in.flags & TL::kFlagCompressible) && has_kind) {
        r.size = RoundUp(r.size, 0x10000);
        r.alignment = 0x10000;
    } else {
        r.alignment = 512;
    }
    r.valid = true;
    return r;
}

TL::TextureParams ToParams(const RefInput& in) {
    TL::TextureParams p;
    p.target = in.target;
    p.format = static_cast<u32>(in.fmt.format);
    p.flags = in.flags;
    p.width = static_cast<std::int32_t>(in.width);
    p.height = static_cast<std::int32_t>(in.height);
    p.depth = static_cast<std::int32_t>(in.depth);
    p.levels = static_cast<std::int32_t>(in.levels);
    p.samples = static_cast<std::int32_t>(in.samples);
    p.stride = in.stride;
    if (in.packaged) {
        p.packaged.present = true;
        for (int i = 0; i < 4; ++i) p.packaged.bytes[i] = static_cast<std::uint8_t>(in.packaged_word0 >> (8 * i));
    }
    return p;
}

/// Compares everything the layout promises; returns the number of mismatching fields (also CHECKed).
bool Compare(const RefInput& in, int& reported) {
    const RefLayout want = Reference(in);
    const TL::Layout got = TL::ComputeLayout(ToParams(in));
    bool ok = got.valid == want.valid;
    if (ok && want.valid) {
        ok = got.size == want.size && got.alignment == want.alignment && got.layers == want.layers &&
             got.layer_stride == want.layer_stride && got.stride == want.stride;
        const bool block_linear = !got.linear && !got.buffer;
        if (ok && block_linear) {
            for (u32 l = 0; l < want.levels.size() && ok; ++l) {
                ok = got.level[l].offset == want.levels[l].offset && got.level[l].size == want.levels[l].size;
            }
        }
    }
    if (!ok && reported < 10) {
        ++reported;
        UNSCOPED_INFO("mismatch: target=" << in.target << " format=" << static_cast<u32>(in.fmt.format) << " flags=" << in.flags
                      << " " << in.width << "x" << in.height << "x" << in.depth << " levels=" << in.levels << " samples=" << in.samples
                      << " valid ours/ref " << got.valid << "/" << want.valid << " size ours/ref " << got.size << "/" << want.size
                      << " align " << got.alignment << "/" << want.alignment << " layer_stride " << got.layer_stride << "/"
                      << want.layer_stride);
    }
    return ok;
}

} // namespace

TEST(LayoutFormatTableMatchesIndependentTable) {
    for (const RefFormat& f : kRefFormats) {
        const TL::FormatTraits* t = TL::GetFormatTraits(static_cast<u32>(f.format));
        REQUIRE(t != nullptr);
        CHECK(t->block_w == f.block_w);
        CHECK(t->block_h == f.block_h);
        CHECK(t->bytes_per_block == f.bytes);
        CHECK((t->depth || t->stencil) == f.depth_or_stencil);
    }
    CHECK(TL::GetFormatTraits(0) == nullptr);
    CHECK(TL::GetFormatTraits(0xFFFF) == nullptr);
}

TEST(LayoutMatchesReferenceGrid) {
    static const u32 targets[] = {TL::kTarget1D,      TL::kTarget2D,          TL::kTarget3D,
                                  TL::kTarget1DArray, TL::kTarget2DArray,     TL::kTarget2DMultisample,
                                  TL::kTargetRectangle, TL::kTargetCubemap,   TL::kTargetCubemapArray,
                                  TL::kTargetBuffer};
    static const u32 flag_sets[] = {0, TL::kFlagCompressible, TL::kFlagDisplay | TL::kFlagCompressible, TL::kFlagVideoDecode,
                                    TL::kFlagImage | TL::kFlagMinimalLayout};
    static const long long sizes[] = {1, 2, 3, 4, 7, 8, 9, 16, 17, 33, 64, 100, 127, 256, 257, 500, 1080, 1920};
    static const long long depths[] = {1, 2, 3, 6, 9, 17, 40};
    static const long long levels[] = {1, 2, 5, 11};
    static const long long samples[] = {0, 2, 4, 8};
    int reported = 0;
    u64 cases = 0, failures = 0;
    for (const RefFormat& fmt : kRefFormats) {
        for (u32 target : targets) {
            for (u32 flags : flag_sets) {
                for (long long w : sizes) {
                    for (long long h : sizes) {
                        // restrict the product: square-ish and the extreme aspect ratios only
                        if (w != h && w != 1 && h != 1 && w != 1920 && h != 1080 && w != 100 && w != 500) continue;
                        for (long long d : depths) {
                            for (long long lv : levels) {
                                for (long long s : samples) {
                                    if (s != 0 && target != TL::kTarget2DMultisample) continue;
                                    if (d != 1 && d != 6 && d != 17 && target != TL::kTarget3D && target != TL::kTarget2DArray) continue;
                                    RefInput in{target, flags, w, h, d, lv, s, 0};
                                    in.fmt = fmt;
                                    ++cases;
                                    if (!Compare(in, reported)) ++failures;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    INFO("compared " << cases << " layouts");
    CHECK(cases > 100000);
    CHECK(failures == 0);
}

TEST(LayoutMatchesReferenceLinearAndPackaged) {
    int reported = 0;
    u64 failures = 0;
    for (const RefFormat& fmt : kRefFormats) {
        for (long long w : {1, 4, 5, 31, 32, 33, 1920}) {
            for (long long h : {1, 3, 8, 540}) {
                for (long long stride : {0, 4096, 8192}) {
                    for (u32 flags : {TL::kFlagLinear, TL::kFlagLinear | TL::kFlagLinearRenderTarget}) {
                        RefInput in{TL::kTarget2D, flags, w, h, 1, 1, 0, stride};
                        in.fmt = fmt;
                        if (stride > 0 && static_cast<long long>(fmt.bytes) * w > stride) continue; // stride must cover the row
                        failures += !Compare(in, reported);
                    }
                }
            }
        }
        // packaged layouts carry the tile sizes (log2 GOBs: bits 0-3 height, bits 4-7 depth)
        for (u32 word0 : {0x00u, 0x01u, 0x03u, 0x05u, 0x22u, 0x40u}) {
            for (u32 target : {TL::kTarget2D, TL::kTarget3D, TL::kTarget2DArray, TL::kTargetCubemap}) {
                for (long long w : {1, 33, 512}) {
                    RefInput in{target, 0, w, w, 5, 4, 0, 0};
                    in.fmt = fmt;
                    in.packaged = true;
                    in.packaged_word0 = word0;
                    failures += !Compare(in, reported);
                }
            }
        }
    }
    CHECK(failures == 0);
}

TEST(LayoutMatchesReferenceRandom) {
    std::mt19937_64 rng(0x4e564e4c415954ull); // fixed seed: deterministic
    static const u32 targets[] = {TL::kTarget1D,       TL::kTarget2D,           TL::kTarget3D,
                                  TL::kTarget1DArray,  TL::kTarget2DArray,      TL::kTarget2DMultisampleArray,
                                  TL::kTargetRectangle, TL::kTargetCubemap,     TL::kTargetCubemapArray, TL::kTargetBuffer};
    int reported = 0;
    u64 failures = 0;
    for (int i = 0; i < 150000; ++i) {
        RefInput in{};
        in.fmt = kRefFormats[rng() % std::size(kRefFormats)];
        in.target = targets[rng() % std::size(targets)];
        in.flags = static_cast<u32>(rng() % 0x800) & ~TL::kFlagSparse;
        if (rng() % 4 == 0) in.flags = 0;
        in.width = 1 + static_cast<long long>(rng() % (rng() % 2 ? 4200 : 70));
        in.height = 1 + static_cast<long long>(rng() % (rng() % 2 ? 4200 : 70));
        in.depth = 1 + static_cast<long long>(rng() % (rng() % 3 ? 20 : 300));
        in.levels = 1 + static_cast<long long>(rng() % 14);
        in.samples = static_cast<long long>(std::array<int, 4>{0, 2, 4, 8}[rng() % 4]);
        in.stride = (in.flags & TL::kFlagLinear) && rng() % 2 ? in.fmt.bytes * in.width + static_cast<long long>(rng() % 64) : 0;
        if (rng() % 8 == 0) {
            in.packaged = true;
            in.packaged_word0 = static_cast<u32>(rng() % 0x66);
        }
        failures += !Compare(in, reported);
    }
    CHECK(failures == 0);
}

TEST(LayoutRejectsInvalidParameters) {
    TL::TextureParams p;
    p.format = static_cast<u32>(Nvn::Format::RGBA8);
    p.width = 16;
    p.height = 16;
    CHECK(TL::ComputeLayout(p).valid);
    TL::TextureParams bad = p;
    bad.format = 0;
    CHECK(!TL::ComputeLayout(bad).valid);
    bad = p;
    bad.width = 0;
    CHECK(!TL::ComputeLayout(bad).valid);
    bad = p;
    bad.levels = 21;
    CHECK(!TL::ComputeLayout(bad).valid);
    bad = p;
    bad.flags = TL::kFlagSparse;
    CHECK(!TL::ComputeLayout(bad).valid);
    bad = p;
    bad.target = 11;
    CHECK(!TL::ComputeLayout(bad).valid);
    bad = p;
    bad.flags = TL::kFlagLinear;
    bad.levels = 2;
    CHECK(!TL::ComputeLayout(bad).valid);
    CHECK(TL::StorageSize(bad) == 0);
}

TEST(LayoutHandDerivedPoints) {
    // 1920x1080 RGBA8, display + compressible: 7680 B per row = 120 GOBs wide; 1080 rows = 135 GOB rows, tile height 16 GOBs
    // (1.5 * 135 >= 16) -> 9 tiles = 144 GOB rows; 120 * 144 * 512 = 0x870000 (already a multiple of 64 KiB).
    TL::TextureParams p;
    p.target = TL::kTarget2D;
    p.format = static_cast<u32>(Nvn::Format::RGBA8);
    p.width = 1920;
    p.height = 1080;
    p.flags = TL::kFlagDisplay | TL::kFlagCompressible;
    CHECK(TL::StorageSize(p) == 0x870000);
    CHECK(TL::StorageAlignment(p) == 0x10000);
    // 4x4 RGBA8 without flags: one GOB, 512 B, aligned to one GOB, tile height 1
    p.flags = 0;
    p.width = p.height = 4;
    const TL::Layout l = TL::ComputeLayout(p);
    CHECK(l.valid);
    CHECK(l.size == 0x200);
    CHECK(l.alignment == 0x200);
    CHECK(l.tile_h_log2 == 0);
    // 4x4 pitch-linear RGBA8 with stride 32: 4 rows * 32 B
    TL::TextureParams lin;
    lin.target = TL::kTarget2D;
    lin.format = static_cast<u32>(Nvn::Format::RGBA8);
    lin.flags = TL::kFlagLinear;
    lin.width = lin.height = 4;
    lin.stride = 32;
    CHECK(TL::StorageSize(lin) == 0x80);
    CHECK(TL::StorageAlignment(lin) == 0x20);
    // tile adjustment: an 8-row level fits one GOB row
    CHECK(TL::AdjustTileLog2(4, 8, 8) == 0);
    CHECK(TL::AdjustTileLog2(4, 8, 9) == 1);
    CHECK(TL::AdjustTileLog2(0, 8, 1000) == 0);
    // queue memory: command + control memory are added unchanged, the rest is a multiple of the 4 KiB page
    for (std::uint32_t compute : {0x10000u, 0x40000u, 0x123456u}) {
        const std::uint64_t q = TL::QueueMemorySize(0x100000, compute, 0x80000);
        CHECK(q >= 0x180000);
        CHECK((q - 0x180000) % 4096 == 0);
    }
}
