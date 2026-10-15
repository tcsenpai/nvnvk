// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Depth/stencil conversion kernel vs an independent CPU reference (IEEE float division / double arithmetic), bit exact.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gpu_test_util.h"
#include "test_framework.h"
#include "texture/depth_convert.h"
#include "texture/vk_util.h"

using namespace NvnVk;
using namespace NvnVk::Tex;
using Mode = DepthConvert::Mode;
using Layout = DepthConvert::WordLayout;

namespace {

// ---- CPU reference (independent of the shader's integer algorithms) ----------------------------------------

u32 FloatBits(float f) {
    u32 b;
    std::memcpy(&b, &f, 4);
    return b;
}
float BitsFloat(u32 b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

/// RN_even(d24 / 16777215): both operands are exact floats, IEEE division is correctly rounded.
u32 RefD24ToF32(u32 d24) {
    return FloatBits(static_cast<float>(d24) / 16777215.0f);
}

/// RNE(f * 16777215) clamped; f * 16777215 is exact in double (24 bit mantissa * 24 bit integer).
u32 RefF32ToD24(u32 bits) {
    const float f = BitsFloat(bits);
    if (!(f > 0.0f)) return 0; // negative, zero, NaN
    if (f >= 1.0f) return 0xFFFFFFu;
    return static_cast<u32>(std::nearbyint(static_cast<double>(f) * 16777215.0)); // default mode: ties to even
}

void Split(u32 w, Layout layout, u32& z, u32& s) {
    if (layout == Layout::Z24Hi_S8Lo) {
        z = w >> 8;
        s = w & 0xFF;
    } else {
        z = w & 0xFFFFFF;
        s = w >> 24;
    }
}
u32 Pack(u32 z, u32 s, Layout layout) {
    return layout == Layout::Z24Hi_S8Lo ? (z << 8) | s : (s << 24) | z;
}

/// Expected outputs of one texel.
struct Expect {
    u32 depth;
    u32 stencil; ///< only meaningful for split modes
};
Expect RefConvert(Mode mode, Layout layout, u32 src, u32 src_stencil) {
    u32 z, s;
    switch (mode) {
    case Mode::S8D24ToDepth24AndStencil:
        Split(src, layout, z, s);
        return {z, s};
    case Mode::S8D24ToD32FAndStencil:
        Split(src, layout, z, s);
        return {RefD24ToF32(z), s};
    case Mode::Depth24ToD32F:
        return {RefD24ToF32(src & 0xFFFFFF), 0};
    case Mode::Depth24AndStencilToS8D24:
        return {Pack(src & 0xFFFFFF, src_stencil, layout), 0};
    case Mode::D32FAndStencilToS8D24:
        return {Pack(RefF32ToD24(src), src_stencil, layout), 0};
    case Mode::D32FToDepth24:
        return {RefF32ToD24(src), 0};
    }
    return {};
}

bool UsesStencilIn(Mode m) {
    return m == Mode::Depth24AndStencilToS8D24 || m == Mode::D32FAndStencilToS8D24;
}
bool UsesStencilOut(Mode m) {
    return m == Mode::S8D24ToDepth24AndStencil || m == Mode::S8D24ToD32FAndStencil;
}

/// Runs the kernel over host arrays and returns the results. Guard words after the destination detect overruns.
struct RunResult {
    std::vector<u32> depth;
    std::vector<u8> stencil;
    bool guard_ok{true};
    bool ok{};
};
RunResult Run(Context& ctx, DepthConvert& conv, Mode mode, Layout layout, const std::vector<u32>& src,
              const std::vector<u8>& src_stencil, bool want_stencil_out, bool in_place = false) {
    RunResult r;
    const u64 n = src.size();
    constexpr u64 kGuard = 64;
    DeviceBuffer sbuf, stbuf, dbuf, dstbuf;
    if (!DeviceBuffer::Create(ctx, n * 4 + 16, true, sbuf)) return r;
    std::memcpy(sbuf.mapped, src.data(), n * 4);
    const bool use_in = UsesStencilIn(mode);
    const bool use_out = UsesStencilOut(mode) && want_stencil_out;
    if (use_in) {
        if (!DeviceBuffer::Create(ctx, n + 16, true, stbuf)) return r;
        std::memcpy(stbuf.mapped, src_stencil.data(), n);
    }
    if (!in_place) {
        if (!DeviceBuffer::Create(ctx, (n + kGuard) * 4, true, dbuf)) return r;
        std::memset(dbuf.mapped, 0xCD, (n + kGuard) * 4);
    }
    if (use_out) {
        if (!DeviceBuffer::Create(ctx, n + kGuard, true, dstbuf)) return r;
        std::memset(dstbuf.mapped, 0xCD, n + kGuard);
    }
    DepthConvert::Params p;
    p.mode = mode;
    p.layout = layout;
    p.src = sbuf.address;
    p.src_stencil = use_in ? stbuf.address : 0;
    p.dst_depth = in_place ? sbuf.address : dbuf.address;
    p.dst_stencil = use_out ? dstbuf.address : 0;
    p.texel_count = n;
    ResourceScope scope;
    bool ok = true;
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        BarrierHostToDevice(cmd);
        ok = conv.Record(cmd, scope, p);
        BarrierComputeToTransfer(cmd);
    });
    scope.Release(ctx);
    r.ok = ok;
    const u32* out = static_cast<const u32*>(in_place ? sbuf.mapped : dbuf.mapped);
    r.depth.assign(out, out + n);
    if (!in_place) {
        for (u64 i = 0; i < kGuard; ++i) {
            if (out[n + i] != 0xCDCDCDCDu) r.guard_ok = false;
        }
    }
    if (use_out) {
        const u8* s = static_cast<const u8*>(dstbuf.mapped);
        r.stencil.assign(s, s + n);
        for (u64 i = 0; i < kGuard; ++i) {
            if (s[n + i] != 0xCD) r.guard_ok = false;
        }
    }
    sbuf.Destroy(ctx);
    if (use_in) stbuf.Destroy(ctx);
    if (!in_place) dbuf.Destroy(ctx);
    if (use_out) dstbuf.Destroy(ctx);
    return r;
}

const char* ModeName(Mode m) {
    switch (m) {
    case Mode::S8D24ToDepth24AndStencil: return "S8D24ToDepth24AndStencil";
    case Mode::S8D24ToD32FAndStencil: return "S8D24ToD32FAndStencil";
    case Mode::Depth24ToD32F: return "Depth24ToD32F";
    case Mode::Depth24AndStencilToS8D24: return "Depth24AndStencilToS8D24";
    case Mode::D32FAndStencilToS8D24: return "D32FAndStencilToS8D24";
    case Mode::D32FToDepth24: return "D32FToDepth24";
    }
    return "?";
}

constexpr Mode kModes[] = {Mode::S8D24ToDepth24AndStencil, Mode::S8D24ToD32FAndStencil, Mode::Depth24ToD32F,
                           Mode::Depth24AndStencilToS8D24, Mode::D32FAndStencilToS8D24, Mode::D32FToDepth24};

} // namespace

// ============================================================================================================
// CPU
// ============================================================================================================

TEST(DepthRefWordLayouts) {
    u32 z, s;
    Split(0x11223344u, Layout::Z24Hi_S8Lo, z, s); // stencil = byte 0
    CHECK_EQ(z, 0x112233u);
    CHECK_EQ(s, 0x44u);
    Split(0x11223344u, Layout::S8Hi_Z24Lo, z, s); // stencil = byte 3
    CHECK_EQ(z, 0x223344u);
    CHECK_EQ(s, 0x11u);
    CHECK_EQ(Pack(0xABCDEF, 0x12, Layout::Z24Hi_S8Lo), 0xABCDEF12u);
    CHECK_EQ(Pack(0xABCDEF, 0x12, Layout::S8Hi_Z24Lo), 0x12ABCDEFu);
}

TEST(DepthRefFloatConversion) {
    CHECK_EQ(RefD24ToF32(0), 0u);
    CHECK_EQ(RefD24ToF32(0xFFFFFF), 0x3F800000u); // exactly 1.0
    CHECK_EQ(BitsFloat(RefD24ToF32(0x800000)) == 0.5f, false); // 8388608 / 16777215 is just above 0.5
    CHECK(BitsFloat(RefD24ToF32(0x800000)) > 0.5f);
    CHECK_EQ(RefF32ToD24(FloatBits(0.0f)), 0u);
    CHECK_EQ(RefF32ToD24(FloatBits(-0.0f)), 0u);
    CHECK_EQ(RefF32ToD24(FloatBits(-1.0f)), 0u);
    CHECK_EQ(RefF32ToD24(FloatBits(1.0f)), 0xFFFFFFu);
    CHECK_EQ(RefF32ToD24(FloatBits(2.0f)), 0xFFFFFFu);
    CHECK_EQ(RefF32ToD24(0x7FC00000u), 0u);           // NaN
    CHECK_EQ(RefF32ToD24(0x7F800000u), 0xFFFFFFu);    // +inf
    CHECK_EQ(RefF32ToD24(0x00000001u), 0u);           // denormal
    // d24 -> f32 -> d24 is the identity for every 24 bit value
    u32 bad = 0;
    for (u32 d = 0; d < (1u << 24); ++d) bad += RefF32ToD24(RefD24ToF32(d)) != d;
    CHECK_EQ(bad, 0u);
}

// ============================================================================================================
// GPU
// ============================================================================================================

GPU_TEST(DepthGpuParamValidation) {
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    ResourceScope scope;
    DepthConvert::Params p;
    p.mode = Mode::Depth24ToD32F;
    p.texel_count = 4;
    CHECK(!conv->Record(VK_NULL_HANDLE, scope, p)); // no addresses
    p.src = 0x1004;
    p.dst_depth = 0x2002;
    CHECK(!conv->Record(VK_NULL_HANDLE, scope, p)); // misaligned
    p.dst_depth = 0x2000;
    p.dst_stencil = 0x3000;
    CHECK(!conv->Record(VK_NULL_HANDLE, scope, p)); // stencil output on a non-split mode
    p.dst_stencil = 0;
    p.mode = static_cast<Mode>(99);
    CHECK(!conv->Record(VK_NULL_HANDLE, scope, p));
    p.mode = Mode::Depth24ToD32F;
    p.texel_count = 0;
    CHECK(conv->Record(VK_NULL_HANDLE, scope, p)); // nothing to do is success
}

GPU_TEST(DepthGpuD24ToFloatExhaustive) {
    // every 24 bit depth value (2^24 texels, 2D dispatch), both the X8_D24 mode and the split Z24S8 mode
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    constexpr u32 kN = 1u << 24;
    std::vector<u32> src(kN);
    std::mt19937 rng(5);
    for (u32 i = 0; i < kN; ++i) src[i] = i | (rng() & 0xFF000000u); // upper byte junk must be ignored
    {
        const RunResult r = Run(ctx, *conv, Mode::Depth24ToD32F, Layout::Z24Hi_S8Lo, src, {}, false);
        CHECK(r.ok && r.guard_ok);
        u64 bad = 0;
        for (u32 i = 0; i < kN; ++i) bad += r.depth[i] != RefD24ToF32(i);
        CHECK_EQ(bad, 0ull);
    }
    for (Layout layout : {Layout::Z24Hi_S8Lo, Layout::S8Hi_Z24Lo}) {
        // build words whose depth field enumerates all values
        std::vector<u32> words(kN);
        for (u32 i = 0; i < kN; ++i) words[i] = Pack(i, rng() & 0xFF, layout);
        const RunResult r = Run(ctx, *conv, Mode::S8D24ToD32FAndStencil, layout, words, {}, true);
        CHECK(r.ok && r.guard_ok);
        u64 bad = 0, bad_s = 0;
        for (u32 i = 0; i < kN; ++i) {
            bad += r.depth[i] != RefD24ToF32(i);
            u32 z, s;
            Split(words[i], layout, z, s);
            bad_s += r.stencil[i] != s;
        }
        CHECK_EQ(bad, 0ull);
        CHECK_EQ(bad_s, 0ull);
    }
}

GPU_TEST(DepthGpuFloatToD24) {
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    std::mt19937 rng(11);
    // 1. all mantissas for a set of exponents (including the 0.5..1 binade and the ones feeding ties / tiny values)
    for (u32 exp : {96u, 100u, 103u, 104u, 110u, 115u, 120u, 123u, 124u, 125u, 126u}) {
        std::vector<u32> src(1u << 23);
        for (u32 m = 0; m < (1u << 23); ++m) src[m] = (exp << 23) | m;
        const RunResult r = Run(ctx, *conv, Mode::D32FToDepth24, Layout::Z24Hi_S8Lo, src, {}, false);
        CHECK(r.ok && r.guard_ok);
        u64 bad = 0;
        for (u32 m = 0; m < (1u << 23); ++m) bad += r.depth[m] != RefF32ToD24(src[m]);
        if (bad) std::fprintf(stderr, "  exponent %u: %llu mismatches\n", exp, static_cast<unsigned long long>(bad));
        CHECK_EQ(bad, 0ull);
    }
    // 2. random bit patterns (negative numbers, denormals, huge, inf, NaN) plus the special values
    std::vector<u32> src(1u << 22);
    for (auto& v : src) v = rng();
    const u32 specials[] = {0u, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                            0x7F800001u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x33800000u, 0x33000000u,
                            0x3F7FFFFFu, 0x3F000000u, 0x3EFFFFFFu};
    for (std::size_t i = 0; i < std::size(specials); ++i) src[i] = specials[i];
    const RunResult r = Run(ctx, *conv, Mode::D32FToDepth24, Layout::Z24Hi_S8Lo, src, {}, false);
    CHECK(r.ok && r.guard_ok);
    u64 bad = 0;
    for (std::size_t i = 0; i < src.size(); ++i) bad += r.depth[i] != RefF32ToD24(src[i]);
    CHECK_EQ(bad, 0ull);
    // 3. the only exact tie of f * 16777215 is f = 0.5 (8388607.5): ties go to even
    CHECK_EQ(RefF32ToD24(FloatBits(0.5f)), 8388608u);
    {
        const std::vector<u32> half = {FloatBits(0.5f)};
        const RunResult rt = Run(ctx, *conv, Mode::D32FToDepth24, Layout::Z24Hi_S8Lo, half, {}, false);
        CHECK(rt.ok);
        CHECK_EQ(rt.depth[0], 8388608u);
    }
}

GPU_TEST(DepthGpuRoundTripD24) {
    // d24 -> f32 (GPU) -> d24 (GPU) must be the identity for all 2^24 values
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    constexpr u32 kN = 1u << 24;
    std::vector<u32> src(kN);
    for (u32 i = 0; i < kN; ++i) src[i] = i;
    const RunResult f = Run(ctx, *conv, Mode::Depth24ToD32F, Layout::Z24Hi_S8Lo, src, {}, false);
    CHECK(f.ok);
    const RunResult back = Run(ctx, *conv, Mode::D32FToDepth24, Layout::Z24Hi_S8Lo, f.depth, {}, false);
    CHECK(back.ok);
    u64 bad = 0;
    for (u32 i = 0; i < kN; ++i) bad += back.depth[i] != i;
    CHECK_EQ(bad, 0ull);
}

GPU_TEST(DepthGpuAllModesRandom) {
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    std::mt19937 rng(77);
    for (Mode mode : kModes) {
        for (Layout layout : {Layout::Z24Hi_S8Lo, Layout::S8Hi_Z24Lo}) {
            for (u32 n : {1u, 255u, 256u, 257u, 1000003u}) {
                std::vector<u32> src(n);
                std::vector<u8> st(n);
                for (u32 i = 0; i < n; ++i) {
                    src[i] = rng();
                    st[i] = static_cast<u8>(rng());
                    // float-source modes: make most inputs ordinary depth values in [-0.1, 1.1]
                    if ((mode == Mode::D32FToDepth24 || mode == Mode::D32FAndStencilToS8D24) && (i % 8)) {
                        src[i] = FloatBits(static_cast<float>(rng() % 1200000u) / 1000000.0f - 0.1f);
                    }
                }
                const RunResult r = Run(ctx, *conv, mode, layout, src, st, true);
                CHECK(r.ok);
                CHECK(r.guard_ok);
                u64 bad = 0, bad_s = 0;
                for (u32 i = 0; i < n; ++i) {
                    const Expect e = RefConvert(mode, layout, src[i], st[i]);
                    bad += r.depth[i] != e.depth;
                    if (UsesStencilOut(mode)) bad_s += r.stencil[i] != e.stencil;
                }
                if (bad || bad_s) {
                    std::fprintf(stderr, "  %s layout %u n=%u: %llu depth / %llu stencil mismatches\n", ModeName(mode),
                                 static_cast<u32>(layout), n, static_cast<unsigned long long>(bad),
                                 static_cast<unsigned long long>(bad_s));
                }
                CHECK_EQ(bad, 0ull);
                CHECK_EQ(bad_s, 0ull);
            }
        }
    }
}

GPU_TEST(DepthGpuInPlaceAndStencilSkipped) {
    auto conv = DepthConvert::Create(ctx);
    CHECK(conv != nullptr);
    if (!conv) return;
    std::mt19937 rng(3);
    std::vector<u32> src(5000);
    for (auto& v : src) v = rng();
    // in place split without stencil output
    const RunResult r = Run(ctx, *conv, Mode::S8D24ToD32FAndStencil, Layout::Z24Hi_S8Lo, src, {}, false, true);
    CHECK(r.ok);
    u64 bad = 0;
    for (std::size_t i = 0; i < src.size(); ++i) bad += r.depth[i] != RefConvert(Mode::S8D24ToD32FAndStencil, Layout::Z24Hi_S8Lo, src[i], 0).depth;
    CHECK_EQ(bad, 0ull);
    // pack without a stencil source: stencil 0
    const RunResult p = Run(ctx, *conv, Mode::Depth24AndStencilToS8D24, Layout::Z24Hi_S8Lo, src, std::vector<u8>(src.size(), 0), false);
    CHECK(p.ok);
    for (std::size_t i = 0; i < src.size(); ++i) {
        CHECK_EQ(p.depth[i], Pack(src[i] & 0xFFFFFF, 0, Layout::Z24Hi_S8Lo));
    }
}
