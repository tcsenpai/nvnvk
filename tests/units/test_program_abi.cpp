// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure tests of the NVN shader program ABI (program_abi.h): control-section / data parsing, transform-feedback layout, blob
// identity, hashing, descriptor-model constants. Everything here is SYNTHETIC: control sections are built by SyntheticCtl() from the
// structural fields the parser reads; no shader of any game is used or stored.

#include <cstring>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "test_framework.h"
#include "program/program_abi.h"
#include "synthetic_ctl.h"

namespace S = NvnVk::Shaders;
using u8 = std::uint8_t;
using u32 = std::uint32_t;

namespace {

using nvn_test::SyntheticCtl; // tests/support/synthetic_ctl.h: a structurally valid control section (kCtl* fields only)

// Transform-feedback section of a control blob, written with the documented field positions (independent of the
// kCtlXfb* constants of the implementation, which are checked against them below): for buffer k in 0..3
//   vector (first generic attribute + 0x20) u32 at 0x0dc + 0x80*k, component count u32 at 0x4dc + 0x80*k,
//   stride in bytes u16 at 0x6dc + 2*k, active flag u8 at 0x6e8 + k.
struct XfbBufferSpec {
    bool active;
    u32 generic;    ///< first generic attribute
    u32 components; ///< 32-bit components captured
};
std::vector<u8> MakeXfbControl(const XfbBufferSpec (&buffers)[4]) {
    std::vector<u8> ctl = SyntheticCtl(0x30, 0x1000, 0, 0x800);
    for (u32 k = 0; k < 4; ++k) {
        if (!buffers[k].active) {
            continue;
        }
        const u32 vector = 0x20 + buffers[k].generic;
        std::memcpy(ctl.data() + 0x0dc + 0x80 * k, &vector, 4);
        std::memcpy(ctl.data() + 0x4dc + 0x80 * k, &buffers[k].components, 4);
        const std::uint16_t stride = static_cast<std::uint16_t>(buffers[k].components * 4);
        std::memcpy(ctl.data() + 0x6dc + 2 * k, &stride, 2);
        ctl[0x6e8 + k] = 1;
    }
    return ctl;
}

} // namespace

TEST(ProgramControlSectionParsing) {
    // the implementation's field offsets match the documented layout
    static_assert(S::kCtlXfbStrideOffset == 0x6dc && S::kCtlXfbActiveOffset == 0x6e8);
    static_assert(S::kCtlXfbCountOffset == 0x4dc && S::kCtlXfbVectorOffset == 0x0dc);
    static_assert(S::kCtlXfbBlock == 0x80 && S::kCtlXfbVectorBias == 0x20);
    // --- synthetic control sections
    {
        auto ctl = SyntheticCtl(0x30, 0x1000, 100, 0x800);
        std::string err;
        auto info = S::ParseControl(ctl, &err);
        CHECK(info.has_value());
        if (info) {
            CHECK_EQ(info->data_size, 0x1000u);
            CHECK_EQ(info->const_size, 100u);
            CHECK_EQ(info->total_size, 0x1100u);
            CHECK(!info->IsCompute());
            CHECK_EQ(info->ConstOffset(), 0x1000u);
        }
        auto c = SyntheticCtl(0x100, 0x1000, 0, 0x700);
        auto cinfo = S::ParseControl(c, &err);
        CHECK(cinfo.has_value() && cinfo->IsCompute());
        if (cinfo) {
            CHECK_EQ(cinfo->workgroup[0], 8u);
            CHECK_EQ(cinfo->workgroup[2], 1u);
        }
        // rejections
        auto bad = ctl;
        bad[0] ^= 1;
        CHECK(!S::ParseControl(bad, &err).has_value());
        bad = ctl;
        const u32 wrong_total = 0x1234;
        std::memcpy(bad.data() + S::kCtlTotalSizeOffset, &wrong_total, 4);
        CHECK(!S::ParseControl(bad, &err).has_value());
        bad = SyntheticCtl(0x100, 0x1000, 0, 0x700);
        const u32 zero = 0;
        std::memcpy(bad.data() + S::kCtlWorkgroupOffset, &zero, 4);
        CHECK(!S::ParseControl(bad, &err).has_value());
        bad = SyntheticCtl(0x30, 0x1000, 0, 0x2000); // code beyond the data section
        CHECK(!S::ParseControl(bad, &err).has_value());
        CHECK(!S::ParseControl(std::span<const u8>{ctl.data(), 0x100}, &err).has_value());
        CHECK_EQ(S::PeekControlSize(std::span<const u8>{ctl.data(), 0x24}), 0x880u);
        CHECK_EQ(S::PeekControlSize(std::span<const u8>{ctl.data(), 0x10}), 0u);
    }
}

TEST(ProgramTransformFeedbackLayout) {
    std::string err;
    auto plain = S::ParseControl(SyntheticCtl(0x30, 0x1000, 0, 0x800), &err);
    CHECK(plain.has_value());
    CHECK(plain && !plain->xfb.any && plain->xfb.unsupported.empty());
    // the common stream-out shape: buffer 0 = generic 0 xyz (stride 12), buffers 1 and 2 = generic 1 / generic 2 x (stride 4)
    const XfbBufferSpec three[4] = {{true, 0, 3}, {true, 1, 1}, {true, 2, 1}, {false, 0, 0}};
    auto info = S::ParseControl(MakeXfbControl(three), &err);
    CHECK(info.has_value());
    if (info) {
        CHECK(info->xfb.any);
        CHECK(info->xfb.unsupported.empty());
        CHECK(info->xfb.buffers[0].active && info->xfb.buffers[1].active && info->xfb.buffers[2].active);
        CHECK(!info->xfb.buffers[3].active);
        CHECK_EQ(info->xfb.buffers[0].stride, 12u);
        CHECK_EQ(info->xfb.buffers[0].generic, 0u);
        CHECK_EQ(info->xfb.buffers[0].components, 3u);
        CHECK_EQ(info->xfb.buffers[1].stride, 4u);
        CHECK_EQ(info->xfb.buffers[1].generic, 1u);
        CHECK_EQ(info->xfb.buffers[1].components, 1u);
        CHECK_EQ(info->xfb.buffers[2].stride, 4u);
        CHECK_EQ(info->xfb.buffers[2].generic, 2u);
    }
    // a single wide buffer and the last buffer slot
    const XfbBufferSpec wide[4] = {{false, 0, 0}, {false, 0, 0}, {false, 0, 0}, {true, 7, 4}};
    auto w = S::ParseControl(MakeXfbControl(wide), &err);
    CHECK(w.has_value() && w->xfb.any && w->xfb.unsupported.empty());
    if (w) {
        CHECK(!w->xfb.buffers[0].active);
        CHECK(w->xfb.buffers[3].active);
        CHECK_EQ(w->xfb.buffers[3].stride, 16u);
        CHECK_EQ(w->xfb.buffers[3].generic, 7u);
        CHECK_EQ(w->xfb.buffers[3].components, 4u);
    }
    // layouts the parser does not understand are reported, not guessed
    auto odd = SyntheticCtl(0x30, 0x1000, 0, 0x800);
    auto put = [&](u32 off, u32 v) { std::memcpy(odd.data() + off, &v, 4); };
    put(S::kCtlXfbActiveOffset, 1);
    put(S::kCtlXfbVectorOffset, S::kCtlXfbVectorBias + 5);
    put(S::kCtlXfbCountOffset, 2);
    odd[S::kCtlXfbStrideOffset] = 8;
    auto ok = S::ParseControl(odd, &err);
    CHECK(ok.has_value() && ok->xfb.any && ok->xfb.unsupported.empty());
    if (ok) {
        CHECK_EQ(ok->xfb.buffers[0].generic, 5u);
        CHECK_EQ(ok->xfb.buffers[0].components, 2u);
    }
    put(S::kCtlXfbVectorOffset + 4, 7); // a word inside the table that no known field explains
    auto bad = S::ParseControl(odd, &err);
    CHECK(bad.has_value() && !bad->xfb.unsupported.empty());
    odd[S::kCtlXfbStrideOffset] = 12; // stride != 4 * components
    put(S::kCtlXfbVectorOffset + 4, 0);
    auto bad2 = S::ParseControl(odd, &err);
    CHECK(bad2.has_value() && !bad2->xfb.unsupported.empty());
    // an out-of-range vector (below the bias) is unsupported too
    auto low = MakeXfbControl(three);
    const u32 below = 3;
    std::memcpy(low.data() + 0x0dc, &below, 4);
    auto lowp = S::ParseControl(low, &err);
    CHECK(lowp.has_value() && !lowp->xfb.unsupported.empty());
}

TEST(ProgramBlobIdentity) {
    // --- blob identity: volatile header bytes do not change the hash, code does
    {
        auto ctl = SyntheticCtl(0x30, 0x1000, 0, 0x800);
        std::vector<u8> data(0x1000, 0);
        const u32 sph0 = 5u << 10; // pixel shader
        std::memcpy(data.data() + 0x30, &sph0, 4);
        std::string err;
        auto a = S::MakeBlob(data, ctl, &err);
        CHECK(a != nullptr);
        auto data2 = data;
        data2[8] = 0xAB;
        data2[0x2c] = 0xCD; // driver-written header bytes
        auto b = S::MakeBlob(data2, ctl, &err);
        CHECK(a && b && a->hash == b->hash);
        auto data3 = data;
        data3[0x100] = 1;
        auto c = S::MakeBlob(data3, ctl, &err);
        CHECK(a && c && !(a->hash == c->hash));
        if (a) {
            CHECK(a->stage == S::StageSlot::Fragment);
        }
        // VertexA is refused loudly
        const u32 sph_a = 0;
        std::memcpy(data.data() + 0x30, &sph_a, 4);
        CHECK(S::MakeBlob(data, ctl, &err) == nullptr);
        CHECK(err.find("VertexA") != std::string::npos);
        // short snapshot
        CHECK(S::MakeBlob(std::span<const u8>{data.data(), 0x800}, ctl, &err) == nullptr);
    }
}

TEST(ProgramHashSanity) {
    // --- hash sanity: different lengths / tails differ, deterministic
    {
        std::vector<u8> buf(100);
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<u8>(i * 7 + 1);
        std::set<std::string> seen;
        for (std::size_t n = 0; n <= buf.size(); ++n) {
            seen.insert(S::HashBytes(buf.data(), n).Hex());
        }
        CHECK_EQ(seen.size(), buf.size() + 1);
        CHECK(S::HashBytes(buf.data(), 50) == S::HashBytes(buf.data(), 50));
    }
}

TEST(ProgramDescriptorModelConstants) {
    // --- model constants / offset mapping
    {
        CHECK_EQ(S::kNumBindings, 95u);
        CHECK_EQ(S::kTexBase, 33u);
        CHECK_EQ(S::kImgBase, 65u);
        CHECK_EQ(S::kGlobalUboBase, 73u);
        CHECK_EQ(S::kImgTexBase, 87u);
        CHECK_EQ(S::C0SsboWindowBase(S::StageSlot::Vertex), 0x110u);
        CHECK_EQ(S::C0SsboWindowBase(S::StageSlot::Fragment), 0x510u);
        CHECK_EQ(S::C0SsboWindowBase(S::StageSlot::Compute), 0x310u);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Vertex, 0x200), 15);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Vertex, 0x1e0), 13);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Fragment, 0x510), 0);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Fragment, 0x514), -1);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Compute, 0x380), 7);
        CHECK_EQ(S::StorageSlotFromC0Offset(S::StageSlot::Compute, 0x260), -1);
        // compute uniform buffer table (NVN driver: binding i at 0x210 + 0x10 * i, compute only)
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x210), 0);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x270), 6);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x2c0), 11);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x2e0), 13);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x2f0), -1); // only 14 NVN uniform buffer bindings
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x274), -1);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x200), -1);
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Compute, 0x310), -1); // the storage buffer window
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::TessControl, 0x210), -1); // graphics: the tess control SSBO window
        CHECK_EQ(S::ComputeUniformSlotFromC0Offset(S::StageSlot::Vertex, 0x270), -1);
        CHECK_EQ(S::TextureSlotFromC2Offset(0x20), 0);
        CHECK_EQ(S::TextureSlotFromC2Offset(0x118), 31);
        CHECK_EQ(S::TextureSlotFromC2Offset(0x120), -1);
        CHECK_EQ(S::TextureSlotFromC2Offset(0x24), -1);
        CHECK_EQ(S::ImageSlotFromC2Offset(0x128), 1);
        CHECK_EQ(S::ImageSlotFromC2Offset(0x130), 2);
        CHECK_EQ(S::ImageSlotFromC2Offset(0x118), -1);
        for (u32 n = 0; n < 6; ++n) {
            const auto slot = static_cast<S::StageSlot>(n);
            CHECK(S::StageSlotFromNvn(S::NvnStageFromSlot(slot)) == slot);
        }
        CHECK(!S::StageSlotFromNvn(6).has_value());
    }
    // --- compute c[0] writers: uniform buffer table entries and the work group counts
    {
        std::vector<u8> c0(S::kC0Size, 0xEE);
        S::WriteC0ComputeUniformEntry(c0, 6, 0x0000001234567800ull, 0x400);
        S::WriteC0ComputeGroupCount(c0, 22, 12, 1);
        S::WriteC0ComputeUniformEntry(c0, S::kNumUserUbo, 0x1000, 16); // out of range: ignored
        u32 w[4];
        std::memcpy(w, c0.data() + 0x270, sizeof(w));
        CHECK_EQ(w[0], 0x34567800u);
        CHECK_EQ(w[1], 0x12u);
        CHECK_EQ(w[2], 0x400u);
        CHECK_EQ(w[3], 0u);
        std::memcpy(w, c0.data() + 0x200, 12);
        CHECK_EQ(w[0], 22u);
        CHECK_EQ(w[1], 12u);
        CHECK_EQ(w[2], 1u);
        CHECK_EQ(c0[0x20c], 0xEE); // nothing else touched
        CHECK_EQ(c0[0x2f0], 0xEE);
        CHECK_EQ(c0[0x26f], 0xEE);
        std::vector<u8> tiny(0x100, 0);
        S::WriteC0ComputeGroupCount(tiny, 1, 2, 3); // too small: ignored, no overflow
        S::WriteC0ComputeUniformEntry(tiny, 0, 0x1000, 16);
        bool untouched = true;
        for (u8 b : tiny) untouched = untouched && b == 0;
        CHECK(untouched);
    }
}
