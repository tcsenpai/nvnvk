// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// ASTC tests: CPU reference sanity (hand-made blocks with known results, real-encoder golden data), and the GPU decoder
// compared texel by texel against the reference (random valid blocks for all 14 block sizes, partial blocks, layers,
// partial updates, both output modes, hand-made blocks, real-encoder blocks).

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "astc_reference.h"
#include "astc_test_util.h"
#include "gpu_test_util.h"
#include "test_framework.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
namespace ref = NvnVk::Tex::AstcRef;
using tt::GpuDecode;

namespace {

/// NVNVK_ASTC_FUZZ_SCALE=n multiplies the number of fuzzed blocks (default 8192 per size/profile/output mode).
unsigned FuzzScale() {
    const char* e = std::getenv("NVNVK_ASTC_FUZZ_SCALE");
    return e ? std::max(1, std::atoi(e)) : 1;
}

constexpr unsigned kSizes[14][2] = {{4, 4},  {5, 4},  {5, 5},  {6, 5},   {6, 6},   {8, 5},  {8, 6},
                                    {8, 8},  {10, 5}, {10, 6}, {10, 8},  {10, 10}, {12, 10}, {12, 12}};

/// tests/data of the source tree, or $NVN_TEST_DATA_DIR at run time (a test binary run on another machine, e.g. pushed to a device).
std::filesystem::path DataDir() {
    if (const char* e = std::getenv("NVN_TEST_DATA_DIR"); e && *e) {
        return std::filesystem::path(e);
    }
    return std::filesystem::path(NVN_TEST_DATA_DIR);
}

// ---- hand-made block builder (plain-bit weight ranges, 8-bit colour endpoints) --------------------------------

struct BitWriter {
    u8 b[16]{};
    void Put(unsigned pos, unsigned n, u64 v) {
        for (unsigned i = 0; i < n; ++i) {
            if ((v >> i) & 1) b[(pos + i) >> 3] |= static_cast<u8>(1u << ((pos + i) & 7));
        }
    }
};

struct Spec {
    unsigned gw{}, gh{}, wrange{}; ///< weight grid, BISE range index of the weights (plain bits: 1, 3, 6, 9, 12)
    bool dual{};
    unsigned partitions{1};
    unsigned seed{};
    unsigned cem{};
    unsigned ccs{};
    std::vector<unsigned> endpoints; ///< 8-bit endpoint integers in stream order
    std::vector<unsigned> weights;   ///< raw weight values in stream order (interleaved for dual plane)
};

bool Build(const Spec& s, u8* out) {
    unsigned mode = ~0u;
    for (unsigned m = 0; m < 2048 && mode == ~0u; ++m) {
        if ((m & 0x1FF) == 0x1FC) continue;
        unsigned gw, gh, wr;
        bool d;
        if (ref::detail::ParseBlockMode(m, gw, gh, wr, d) && gw == s.gw && gh == s.gh && wr == s.wrange && d == s.dual) {
            mode = m;
        }
    }
    if (mode == ~0u) return false;
    BitWriter w;
    w.Put(0, 11, mode);
    w.Put(11, 2, s.partitions - 1);
    unsigned pos;
    if (s.partitions == 1) {
        w.Put(13, 4, s.cem);
        pos = 17;
    } else {
        w.Put(13, 10, s.seed);
        w.Put(23, 2, 0); // all partitions share the CEM
        w.Put(25, 4, s.cem);
        pos = 29;
    }
    const unsigned nweights = s.gw * s.gh * (s.dual ? 2 : 1);
    const auto& range = ref::detail::kRanges[s.wrange];
    if (range.kind != 0 || s.weights.size() != nweights) return false;
    const unsigned weight_bits = nweights * range.bits;
    if (pos + 8 * s.endpoints.size() + weight_bits + (s.dual ? 2 : 0) > 128) return false;
    for (std::size_t i = 0; i < s.endpoints.size(); ++i) w.Put(pos + 8 * static_cast<unsigned>(i), 8, s.endpoints[i]);
    if (s.dual) w.Put(128 - weight_bits - 2, 2, s.ccs);
    for (unsigned i = 0; i < nweights; ++i) {
        for (unsigned k = 0; k < range.bits; ++k) {
            const unsigned bit = 127 - (i * range.bits + k);
            if ((s.weights[i] >> k) & 1) w.b[bit >> 3] |= static_cast<u8>(1u << (bit & 7));
        }
    }
    std::memcpy(out, w.b, 16);
    return true;
}

struct HandCase {
    std::string name;
    unsigned bw, bh;
    u8 block[16];
    std::vector<u8> expect; ///< empty: only cross-check GPU vs reference
    std::vector<std::array<u8, 4>> allowed; ///< if non-empty every texel must be one of these
    bool srgb{};
};

void VoidExtentBlock(u8* out, bool hdr, unsigned r, unsigned g, unsigned b, unsigned a, bool all_ones, bool good_extent) {
    BitWriter w;
    w.Put(0, 9, 0x1FC);
    w.Put(9, 1, hdr);
    w.Put(10, 2, 3);
    if (all_ones) {
        w.Put(12, 13, 0x1FFF); w.Put(25, 13, 0x1FFF); w.Put(38, 13, 0x1FFF); w.Put(51, 13, 0x1FFF);
    } else if (good_extent) {
        w.Put(12, 13, 100); w.Put(25, 13, 4000); w.Put(38, 13, 7); w.Put(51, 13, 8000);
    } else {
        w.Put(12, 13, 4000); w.Put(25, 13, 100); w.Put(38, 13, 7); w.Put(51, 13, 8000);
    }
    w.Put(64, 16, r); w.Put(80, 16, g); w.Put(96, 16, b); w.Put(112, 16, a);
    std::memcpy(out, w.b, 16);
}

std::vector<HandCase> MakeHandCases() {
    std::vector<HandCase> cases;
    auto add = [&](const char* name, unsigned bw, unsigned bh, const u8* blk, std::vector<u8> expect = {},
                   bool srgb = false) {
        HandCase c;
        c.name = name;
        c.bw = bw;
        c.bh = bh;
        std::memcpy(c.block, blk, 16);
        c.expect = std::move(expect);
        c.srgb = srgb;
        cases.push_back(std::move(c));
        return &cases.back();
    };
    auto fill = [](unsigned n, u8 r, u8 g, u8 b, u8 a) {
        std::vector<u8> v;
        for (unsigned i = 0; i < n; ++i) { v.push_back(r); v.push_back(g); v.push_back(b); v.push_back(a); }
        return v;
    };

    u8 blk[16];
    // void extents: UNORM = round(C/257), sRGB = C >> 8 (all channels)
    VoidExtentBlock(blk, false, 0xFFFF, 0x0000, 0x8080, 0x4000, true, true);
    add("void_extent_unorm", 6, 6, blk, fill(36, 255, 0, 128, 64));
    add("void_extent_srgb", 6, 6, blk, fill(36, 255, 0, 128, 64), true);
    VoidExtentBlock(blk, false, 0x80FF, 0x7F80, 0x0100, 0x00FF, false, true);
    add("void_extent_with_extent_unorm", 5, 5, blk, fill(25, 128, 127, 1, 1)); // 0x80FF/257 = 128.99, 0x7F80/257 = 127.50, 256/257 +.5, 255/257 + .5
    VoidExtentBlock(blk, false, 0x80FF, 0x7F80, 0x0100, 0x00FF, false, true);
    add("void_extent_with_extent_srgb", 5, 5, blk, fill(25, 0x80, 0x7F, 0x01, 0x00), true);
    VoidExtentBlock(blk, true, 1, 2, 3, 4, true, true);
    add("void_extent_hdr_is_error", 4, 4, blk, fill(16, 255, 0, 255, 255));
    VoidExtentBlock(blk, false, 1, 2, 3, 4, false, false);
    add("void_extent_bad_extent_is_error", 4, 4, blk, fill(16, 255, 0, 255, 255));
    std::memset(blk, 0, 16);
    add("zero_block_is_error", 8, 8, blk, fill(64, 255, 0, 255, 255));

    Spec s;
    // 1 partition, luminance direct, equal endpoints: constant colour whatever the weights
    s.gw = 8; s.gh = 4; s.wrange = 1; s.cem = 0; s.endpoints = {100, 100};
    s.weights.resize(32);
    for (unsigned i = 0; i < 32; ++i) s.weights[i] = (i * 7) & 1;
    CHECK(Build(s, blk));
    add("solid_luminance", 8, 8, blk, fill(64, 100, 100, 100, 255));

    // blue contract (CEM 8, sum(e1) < sum(e0)): weight 0 -> e0 = bc(e1 ints), weight 64 -> e1 = bc(e0 ints)
    s.cem = 8; s.endpoints = {200, 100, 180, 90, 160, 80};
    s.weights.assign(32, 0);
    CHECK(Build(s, blk));
    add("blue_contract_w0", 8, 8, blk, fill(64, 90, 85, 80, 255));
    s.weights.assign(32, 1);
    CHECK(Build(s, blk));
    add("blue_contract_w1", 8, 8, blk, fill(64, 180, 170, 160, 255));

    // dual plane RGBA direct: CCS selects the channel that uses the second weight plane
    Spec d;
    d.gw = 4; d.gh = 4; d.wrange = 1; d.dual = true; d.cem = 12;
    d.endpoints = {10, 210, 20, 220, 30, 230, 40, 240};
    d.weights.resize(32);
    for (unsigned ccs = 0; ccs < 4; ++ccs) {
        d.ccs = ccs;
        for (unsigned i = 0; i < 32; ++i) d.weights[i] = (i & 1) ? 0 : 1; // plane0 = 1 (64), plane1 = 0
        CHECK(Build(d, blk));
        // plane0 weight 64 selects e1, plane1 weight 0 selects e0
        u8 px[4] = {210, 220, 230, 240};
        px[ccs] = static_cast<u8>(10 + 10 * ccs);
        const std::string nm = "dual_plane_ccs" + std::to_string(ccs);
        add(nm.c_str(), 8, 8, blk, fill(64, px[0], px[1], px[2], px[3]));
    }

    // 4 partitions with 4 different solid luminances: every texel is one of the four colours
    Spec p4;
    p4.gw = 8; p4.gh = 4; p4.wrange = 1; p4.partitions = 4; p4.cem = 0; p4.seed = 0x155;
    p4.endpoints = {50, 50, 100, 100, 150, 150, 200, 200};
    p4.weights.assign(32, 0);
    for (p4.seed = 0; p4.seed < 1024; ++p4.seed) { // a seed whose partitioning uses all four partitions in 8x8
        CHECK(Build(p4, blk));
        std::set<unsigned> used;
        for (unsigned y = 0; y < 8; ++y)
            for (unsigned x = 0; x < 8; ++x) used.insert(ref::detail::PartitionOf(p4.seed, x, y, 4, 8, 8));
        if (used.size() == 4) break;
    }
    CHECK(Build(p4, blk));
    HandCase* hc = add("four_partitions", 8, 8, blk);
    hc->allowed = {{50, 50, 50, 255}, {100, 100, 100, 255}, {150, 150, 150, 255}, {200, 200, 200, 255}};
    p4.partitions = 2; p4.endpoints = {30, 30, 220, 220}; p4.seed = 0x2a3;
    CHECK(Build(p4, blk));
    hc = add("two_partitions", 8, 8, blk);
    hc->allowed = {{30, 30, 30, 255}, {220, 220, 220, 255}};
    p4.partitions = 3; p4.endpoints = {1, 1, 120, 120, 250, 250}; p4.seed = 0x3b7;
    p4.gw = 6; p4.gh = 4; p4.weights.assign(24, 0);
    CHECK(Build(p4, blk));
    hc = add("three_partitions_small_block", 6, 5, blk); // 30 texels < 32: the doubled-coordinate partition hash
    hc->allowed = {{1, 1, 1, 255}, {120, 120, 120, 255}, {250, 250, 250, 255}};

    // HDR endpoint mode (CEM 11) cannot be decoded by LDR: error colour
    Spec h;
    h.gw = 8; h.gh = 4; h.wrange = 1; h.cem = 11; h.endpoints = {1, 2, 3, 4, 5, 6};
    h.weights.assign(32, 0);
    CHECK(Build(h, blk));
    add("hdr_endpoint_mode_is_error", 8, 8, blk, fill(64, 255, 0, 255, 255));
    // CEM 4 (luminance+alpha direct): endpoints (l0, l1, a0, a1)
    Spec la;
    la.gw = 8; la.gh = 4; la.wrange = 1; la.cem = 4; la.endpoints = {10, 90, 200, 50};
    la.weights.assign(32, 1);
    CHECK(Build(la, blk));
    add("luminance_alpha_w1", 8, 8, blk, fill(64, 90, 90, 90, 50));
    return cases;
}

bool LoadGolden(const std::filesystem::path& path, unsigned& w, unsigned& h, unsigned& bw, unsigned& bh, bool& srgb,
                std::vector<u8>& blocks, std::vector<u8>& golden) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    unsigned hdr[5];
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    w = hdr[0]; h = hdr[1]; bw = hdr[2]; bh = hdr[3]; srgb = hdr[4] != 0;
    const unsigned nb = ((w + bw - 1) / bw) * ((h + bh - 1) / bh);
    blocks.resize(16ull * nb);
    golden.resize(4ull * w * h);
    f.read(reinterpret_cast<char*>(blocks.data()), static_cast<std::streamsize>(blocks.size()));
    f.read(reinterpret_cast<char*>(golden.data()), static_cast<std::streamsize>(golden.size()));
    return static_cast<bool>(f);
}

/// Index of the first differing byte or -1.
long FirstDiff(const std::vector<u8>& a, const std::vector<u8>& b) {
    if (a.size() != b.size()) return 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return static_cast<long>(i);
    }
    return -1;
}

} // namespace

// ============================================================================================================
// CPU: reference decoder sanity
// ============================================================================================================

TEST(AstcRefHandMadeBlocks) {
    for (const HandCase& c : MakeHandCases()) {
        std::vector<u8> out(c.bw * c.bh * 4);
        const auto info = ref::DecodeBlock(c.block, c.bw, c.bh, c.srgb, out.data());
        (void)info;
        if (!c.expect.empty()) {
            const long d = FirstDiff(out, c.expect);
            if (d >= 0) std::fprintf(stderr, "  hand case %s: first diff at byte %ld (got %d want %d)\n", c.name.c_str(), d, out[d], c.expect[d]);
            CHECK(d < 0);
        }
        if (!c.allowed.empty()) {
            std::set<std::array<u8, 4>> seen;
            for (std::size_t t = 0; t < out.size(); t += 4) {
                std::array<u8, 4> px{out[t], out[t + 1], out[t + 2], out[t + 3]};
                seen.insert(px);
                CHECK(std::find(c.allowed.begin(), c.allowed.end(), px) != c.allowed.end());
            }
            if (c.name == "four_partitions") CHECK_EQ(seen.size(), 4u);
        }
    }
}

TEST(AstcRefRealEncoderGolden) {
    // Blocks produced by ARM's astcenc (-thorough) for a synthetic 45x29 image, with the decode_unorm8 output of
    // astcenc as golden data: the reference decoder's 16 bit values (Convert::Top8) must match it exactly; the
    // contract's rounding (round(C/257)) may differ from the golden by at most one level (floor vs round).
    int files = 0;
    for (const auto& sz : kSizes) {
        for (const char* profile : {"ldr", "srgb"}) {
            const std::string name = "astc_" + std::to_string(sz[0]) + "x" + std::to_string(sz[1]) + "_" + profile + ".bin";
            unsigned w, h, bw, bh;
            bool srgb;
            std::vector<u8> blocks, golden;
            if (!LoadGolden(DataDir() / name, w, h, bw, bh, srgb, blocks, golden)) {
                std::fprintf(stderr, "  missing golden file %s\n", name.c_str());
                CHECK(false);
                continue;
            }
            ++files;
            const unsigned bx = (w + bw - 1) / bw;
            std::vector<u8> top8(4ull * w * h), contract(4ull * w * h);
            // astcenc's sRGB decode takes the top 8 bits of (e<<8|0x80) interpolations, which is the contract's
            // rule; its LDR decode_unorm8 mode takes the top 8 bits of the 257-replicated interpolation (Top8).
            ref::DecodeImage(blocks.data(), bw, bh, w, h, bx, srgb, top8.data(),
                             srgb ? ref::Convert::Default : ref::Convert::Top8);
            ref::DecodeImage(blocks.data(), bw, bh, w, h, bx, srgb, contract.data());
            const long d = FirstDiff(top8, golden);
            if (d >= 0) std::fprintf(stderr, "  %s: Top8 differs from astcenc at byte %ld\n", name.c_str(), d);
            CHECK(d < 0);
            int worst = 0;
            for (std::size_t i = 0; i < golden.size(); ++i) {
                worst = std::max(worst, std::abs(static_cast<int>(golden[i]) - static_cast<int>(contract[i])));
            }
            CHECK(worst <= 1);
        }
    }
    CHECK_EQ(files, 28);
}

TEST(AstcFuzzGeneratorCoverage) {
    // The random block generator must exercise every feature of the format, otherwise "fuzz passed" means little.
    for (const auto& sz : {std::pair{4u, 4u}, std::pair{8u, 8u}, std::pair{12u, 12u}}) {
        ref::Rng rng(99 + sz.first);
        std::set<unsigned> cems, parts, wranges, cranges;
        unsigned dual = 0, voidx = 0, invalid = 0, total = 6000;
        std::vector<u8> tmp(sz.first * sz.second * 4);
        for (unsigned i = 0; i < total; ++i) {
            u8 blk[16];
            const auto info = ref::GenerateBlock(rng, sz.first, sz.second, true, blk);
            if (info.void_extent) { ++voidx; continue; }
            if (!(info.status == ref::Status::Ok)) { ++invalid; continue; }
            for (unsigned p = 0; p < info.partitions; ++p) cems.insert(info.cem[p]);
            parts.insert(info.partitions);
            wranges.insert(info.weight_range_index);
            cranges.insert(info.color_range_index);
            dual += info.dual_plane;
        }
        std::fprintf(stderr, "  %ux%u: %zu CEMs, partitions {", sz.first, sz.second, cems.size());
        for (unsigned p : parts) std::fprintf(stderr, "%u", p);
        std::fprintf(stderr, "}, %zu weight ranges, %zu colour ranges, %u dual, %u void, %u invalid of %u\n",
                     wranges.size(), cranges.size(), dual, voidx, invalid, total);
        // LDR endpoint modes 0 1 4 5 6 8 9 10 12 13
        for (unsigned m : {0u, 1u, 4u, 5u, 6u, 8u, 9u, 10u, 12u, 13u}) CHECK(cems.count(m));
        CHECK(parts.count(1) && parts.count(2) && parts.count(3));
        if (sz.first >= 8) CHECK(parts.count(4));
        CHECK(dual > 0);
        CHECK(voidx > 0);
        CHECK(wranges.size() >= 8);
        CHECK(cranges.size() >= 8);
    }
}

TEST(AstcRefErrorColor) {
    // The reference always produces magenta; sanity of its constants.
    u8 blk[16] = {};
    std::vector<u8> out(16 * 4);
    ref::DecodeBlock(blk, 4, 4, false, out.data());
    CHECK_EQ(out[0], 255);
    CHECK_EQ(out[1], 0);
    CHECK_EQ(out[2], 255);
    CHECK_EQ(out[3], 255);
}

// ============================================================================================================
// GPU
// ============================================================================================================

GPU_TEST(AstcGpuParamValidation) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    ResourceScope scope;
    AstcDecoder::Params p;
    p.block_w = 7; p.block_h = 7; p.width = 7; p.height = 7; p.src_row_blocks = 1;
    CHECK(!dec->Record(VK_NULL_HANDLE, scope, p)); // unsupported block size
    p.block_w = 4; p.block_h = 4; p.width = 16; p.height = 16; p.src_row_blocks = 3;
    CHECK(!dec->Record(VK_NULL_HANDLE, scope, p)); // row too short
    p.src_row_blocks = 4;
    CHECK(!dec->Record(VK_NULL_HANDLE, scope, p)); // no source
    p.src_address = 0x1000;
    CHECK(!dec->Record(VK_NULL_HANDLE, scope, p)); // no destination
    p.src_address = 0x1008;
    p.dst_buffer_address = 0x2000;
    p.dst_row_pitch_bytes = 64;
    CHECK(!dec->Record(VK_NULL_HANDLE, scope, p)); // misaligned source
    CHECK(AstcDecoder::IsSupportedBlockSize(12, 10));
    CHECK(!AstcDecoder::IsSupportedBlockSize(10, 12));
}

namespace {

// Decodes `nblocks` generated blocks (grid blocks_x wide) on the GPU and compares with the reference.
void FuzzOne(Context& ctx, AstcDecoder& dec, unsigned bw, unsigned bh, bool srgb, bool buffer_mode, u64 seed,
             unsigned blocks_x, unsigned blocks_y, unsigned layers, const char* label) {
    ref::Rng rng(seed);
    const unsigned nb = blocks_x * blocks_y;
    std::vector<u8> blocks(16ull * nb * layers);
    for (unsigned i = 0; i < nb * layers; ++i) {
        (void)ref::GenerateBlock(rng, bw, bh, rng.Below(2) == 0, &blocks[16ull * i]);
    }
    const unsigned w = blocks_x * bw, h = blocks_y * bh;
    AstcDecoder::Params p;
    p.block_w = bw; p.block_h = bh; p.width = w; p.height = h; p.layers = layers;
    p.src_row_blocks = blocks_x;
    p.src_layer_stride_bytes = 16ull * nb;
    p.srgb = srgb;
    std::vector<u8> got;
    CHECK(GpuDecode(ctx, dec, p, blocks, w, h, buffer_mode, got));
    std::vector<u8> want(4ull * w * h * layers);
    for (unsigned l = 0; l < layers; ++l) {
        ref::DecodeImage(blocks.data() + 16ull * nb * l, bw, bh, w, h, blocks_x, srgb, want.data() + 4ull * w * h * l);
    }
    const long d = FirstDiff(got, want);
    if (d >= 0) {
        const u64 texel = d / 4, layer = texel / (static_cast<u64>(w) * h), in = texel % (static_cast<u64>(w) * h);
        const u64 x = in % w, y = in / w;
        const u64 blk = layer * nb + (y / bh) * blocks_x + x / bw;
        std::fprintf(stderr, "  %s %ux%u srgb=%d buf=%d: first mismatch layer %llu texel (%llu,%llu) block %llu: got %d,%d,%d,%d want %d,%d,%d,%d\n",
                     label, bw, bh, srgb, buffer_mode, static_cast<unsigned long long>(layer),
                     static_cast<unsigned long long>(x), static_cast<unsigned long long>(y),
                     static_cast<unsigned long long>(blk), got[d / 4 * 4], got[d / 4 * 4 + 1], got[d / 4 * 4 + 2],
                     got[d / 4 * 4 + 3], want[d / 4 * 4], want[d / 4 * 4 + 1], want[d / 4 * 4 + 2], want[d / 4 * 4 + 3]);
        std::fprintf(stderr, "    block bytes:");
        for (int i = 0; i < 16; ++i) std::fprintf(stderr, " %02x", blocks[16 * blk + i]);
        std::fprintf(stderr, "\n");
    }
    CHECK(d < 0);
}

} // namespace

GPU_TEST(AstcGpuFuzzAllBlockSizesImage) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    u64 total = 0;
    for (const auto& sz : kSizes) {
        for (int srgb = 0; srgb < 2; ++srgb) {
            FuzzOne(ctx, *dec, sz[0], sz[1], srgb, false, 1000 + sz[0] * 31 + sz[1] + srgb * 7, 128, 64 * FuzzScale(), 1, "fuzz");
            total += 128ull * 64 * FuzzScale();
        }
    }
    std::fprintf(stderr, "  %llu random blocks decoded and compared texel by texel (image output)\n",
                 static_cast<unsigned long long>(total));
}

GPU_TEST(AstcGpuFuzzAllBlockSizesBuffer) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    u64 total = 0;
    for (const auto& sz : kSizes) {
        for (int srgb = 0; srgb < 2; ++srgb) {
            FuzzOne(ctx, *dec, sz[0], sz[1], srgb, true, 5000 + sz[0] * 17 + sz[1] + srgb * 3, 128, 64 * FuzzScale(), 1, "fuzz");
            total += 128ull * 64 * FuzzScale();
        }
    }
    std::fprintf(stderr, "  %llu random blocks decoded and compared texel by texel (buffer output)\n",
                 static_cast<unsigned long long>(total));
}

GPU_TEST(AstcGpuMultiLayerImageAndBuffer) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    for (const auto& sz : kSizes) {
        for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
            FuzzOne(ctx, *dec, sz[0], sz[1], false, buffer_mode, 777 + sz[0] + sz[1] * 13, 13, 9, 5, "layers");
        }
    }
}

GPU_TEST(AstcGpuPartialEdgesStridesAndOffsets) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    ref::Rng rng(31337);
    for (const auto& sz : kSizes) {
        const unsigned bw = sz[0], bh = sz[1];
        for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
            // Region of 3 layers whose size is not a multiple of the block size, source rows padded to row_blocks,
            // layer stride larger than tight, destination region offset inside a larger surface.
            const unsigned width = 3 * bw + 1 + rng.Below(bw - 1);
            const unsigned height = 2 * bh + 1 + rng.Below(bh - 1);
            const unsigned bx = (width + bw - 1) / bw, by = (height + bh - 1) / bh;
            const unsigned row_blocks = bx + 3;
            const u64 layer_stride = 16ull * (row_blocks * by + 5);
            const unsigned layers = 3;
            std::vector<u8> blocks(layer_stride * layers, 0xA5);
            for (unsigned l = 0; l < layers; ++l)
                for (unsigned y = 0; y < by; ++y)
                    for (unsigned x = 0; x < bx; ++x)
                        ref::GenerateBlock(rng, bw, bh, true, &blocks[l * layer_stride + 16ull * (y * row_blocks + x)]);
            const unsigned dst_x = 7, dst_y = 5;
            const unsigned dst_w = dst_x + width + 3, dst_h = dst_y + height + 2;
            AstcDecoder::Params p;
            p.block_w = bw; p.block_h = bh; p.width = width; p.height = height; p.layers = layers;
            p.src_row_blocks = row_blocks;
            p.src_layer_stride_bytes = layer_stride;
            p.dst_x = dst_x;
            p.dst_y = dst_y;
            std::vector<u8> got;
            CHECK(GpuDecode(ctx, *dec, p, blocks, dst_w, dst_h, buffer_mode, got));
            // expected: sentinel everywhere except the region
            std::vector<u8> want(4ull * dst_w * dst_h * layers);
            for (std::size_t i = 0; i < want.size(); i += 4) {
                want[i] = 1; want[i + 1] = 2; want[i + 2] = 3; want[i + 3] = 4;
            }
            std::vector<u8> region(4ull * width * height);
            for (unsigned l = 0; l < layers; ++l) {
                ref::DecodeImage(blocks.data() + l * layer_stride, bw, bh, width, height, row_blocks, false, region.data());
                for (unsigned y = 0; y < height; ++y)
                    std::memcpy(&want[4ull * (static_cast<u64>(l) * dst_w * dst_h + (y + dst_y) * dst_w + dst_x)],
                                &region[4ull * y * width], 4ull * width);
            }
            const long d = FirstDiff(got, want);
            if (d >= 0) std::fprintf(stderr, "  partial %ux%u buf=%d: diff at byte %ld\n", bw, bh, buffer_mode, d);
            CHECK(d < 0);
        }
    }
}

GPU_TEST(AstcGpuHandMadeBlocks) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    for (const HandCase& c : MakeHandCases()) {
        for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
            AstcDecoder::Params p;
            p.block_w = c.bw; p.block_h = c.bh; p.width = c.bw; p.height = c.bh; p.layers = 1;
            p.src_row_blocks = 1;
            p.srgb = c.srgb;
            std::vector<u8> blocks(c.block, c.block + 16), got;
            CHECK(GpuDecode(ctx, *dec, p, blocks, c.bw, c.bh, buffer_mode, got));
            std::vector<u8> want(c.bw * c.bh * 4);
            ref::DecodeBlock(c.block, c.bw, c.bh, c.srgb, want.data());
            const long d = FirstDiff(got, want);
            if (d >= 0) std::fprintf(stderr, "  hand case %s buf=%d: GPU != reference at byte %ld\n", c.name.c_str(), buffer_mode, d);
            CHECK(d < 0);
            if (!c.expect.empty()) CHECK(FirstDiff(got, c.expect) < 0);
        }
    }
}

GPU_TEST(AstcGpuErrorColorParameter) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    u8 zero[16] = {};
    AstcDecoder::Params p;
    p.block_w = 4; p.block_h = 4; p.width = 4; p.height = 4; p.src_row_blocks = 1;
    p.error_color = 0x11223344u; // R=0x44 G=0x33 B=0x22 A=0x11
    std::vector<u8> blocks(zero, zero + 16), got;
    for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
        CHECK(GpuDecode(ctx, *dec, p, blocks, 4, 4, buffer_mode, got));
        for (unsigned t = 0; t < 16; ++t) {
            CHECK_EQ(got[4 * t + 0], 0x44);
            CHECK_EQ(got[4 * t + 1], 0x33);
            CHECK_EQ(got[4 * t + 2], 0x22);
            CHECK_EQ(got[4 * t + 3], 0x11);
        }
    }
}

GPU_TEST(AstcGpuRealEncoderData) {
    auto dec = AstcDecoder::Create(ctx);
    CHECK(dec != nullptr);
    if (!dec) return;
    int files = 0;
    for (const auto& sz : kSizes) {
        for (const char* profile : {"ldr", "srgb"}) {
            const std::string name = "astc_" + std::to_string(sz[0]) + "x" + std::to_string(sz[1]) + "_" + profile + ".bin";
            unsigned w, h, bw, bh;
            bool srgb;
            std::vector<u8> blocks, golden;
            if (!LoadGolden(DataDir() / name, w, h, bw, bh, srgb, blocks, golden)) {
                CHECK(false);
                continue;
            }
            ++files;
            AstcDecoder::Params p;
            p.block_w = bw; p.block_h = bh; p.width = w; p.height = h;
            p.src_row_blocks = (w + bw - 1) / bw;
            p.srgb = srgb;
            std::vector<u8> want(4ull * w * h), got;
            ref::DecodeImage(blocks.data(), bw, bh, w, h, p.src_row_blocks, srgb, want.data());
            for (int buffer_mode = 0; buffer_mode < 2; ++buffer_mode) {
                CHECK(GpuDecode(ctx, *dec, p, blocks, w, h, buffer_mode, got));
                const long d = FirstDiff(got, want);
                if (d >= 0) std::fprintf(stderr, "  %s buf=%d: GPU != reference at byte %ld\n", name.c_str(), buffer_mode, d);
                CHECK(d < 0);
                // and within one level of astcenc's own decode_unorm8 output
                int worst = 0;
                for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(int(got[i]) - int(golden[i])));
                CHECK(worst <= 1);
            }
        }
    }
    CHECK_EQ(files, 28);
}
