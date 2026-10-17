// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure tests of the NvRmSurface description of a texture (nvn_vk_nvrm.h, nvnTextureGetNvRmSurfaceNVX): byte layout of the
// structure, geometry of block-linear and pitch-linear surfaces derived from texture_layout.h, colour-format codes, and the
// handle/offset pass-through. The one absolute number, the 1920x1080 video-decode size, is what a real driver reported for
// such a texture (0x7f8000 = 7680 bytes x 1088 rows: tiles of 2 GOBs).

#include <cstring>

#include "catalog/nvn_types.h"
#include "nvn_vk_nvrm.h"
#include "test_framework.h"

namespace TL = NvnVk::TextureLayout;
namespace NvRm = NvnVk::NvRm;

namespace {

TL::TextureParams Tex2D(Nvn::Format format, int w, int h, std::uint32_t flags = 0) {
    TL::TextureParams p;
    p.target = TL::kTarget2D;
    p.format = static_cast<std::uint32_t>(format);
    p.width = w;
    p.height = h;
    p.flags = flags;
    return p;
}

} // namespace

TEST(NvRmSurfaceLayoutOfTheStructure) {
    NvRm::Surface s{};
    s.width = 0x11111111;
    s.height = 0x22222222;
    s.color_format = 0x3333333333333333ull;
    s.layout = 0x44444444;
    s.pitch = 0x55555555;
    s.mem_handle = 0x66666666;
    s.offset = 0x77777777;
    s.kind = 0x88888888;
    s.block_height_log2 = 0x99999999;
    s.size = 0xaaaaaaaaaaaaaaaaull;
    unsigned char b[sizeof(s)];
    std::memcpy(b, &s, sizeof(s));
    CHECK_EQ(sizeof(s), 0x58u);
    CHECK_EQ(b[0x00], 0x11);
    CHECK_EQ(b[0x04], 0x22);
    CHECK_EQ(b[0x08], 0x33);
    CHECK_EQ(b[0x0f], 0x33);
    CHECK_EQ(b[0x10], 0x44);
    CHECK_EQ(b[0x14], 0x55);
    CHECK_EQ(b[0x18], 0x66);
    CHECK_EQ(b[0x1c], 0x77);
    CHECK_EQ(b[0x20], 0x88);
    CHECK_EQ(b[0x24], 0x99);
    CHECK_EQ(b[0x38], 0xaa);
    CHECK_EQ(b[0x3f], 0xaa);
}

TEST(NvRmSurfaceVideoDecodeRgba8IsBlockLinearWithTwoGobTiles) {
    const NvRm::Surface s = NvRm::DescribeTexture(Tex2D(Nvn::Format::RGBA8, 1920, 1080, TL::kFlagVideoDecode), 0x1234, 0x10000);
    CHECK_EQ(s.width, 1920u);
    CHECK_EQ(s.height, 1080u);
    CHECK_EQ(s.layout, NvRm::kLayoutBlockLinear);
    CHECK_EQ(s.kind, NvRm::kKindGeneric16Bx2);
    CHECK_EQ(s.block_height_log2, 1u);
    CHECK_EQ(s.pitch, 7680u);
    CHECK_EQ(s.size, 0x7f8000ull);
    CHECK_EQ(s.mem_handle, 0x1234u);
    CHECK_EQ(s.offset, 0x10000u);
    CHECK_EQ(s.color_format, 0x0000000200A62120ull);
}

TEST(NvRmSurfaceBlockLinearGeometryFollowsTheTextureLayout) {
    // Not a video-decode texture: the base tile height of texture_layout.h, size = whole tiles of the base level.
    for (const int h : {1, 7, 8, 64, 100, 720, 1080, 2048}) {
        const TL::TextureParams p = Tex2D(Nvn::Format::R8, 333, h);
        const TL::Layout layout = TL::ComputeLayout(p);
        const NvRm::Surface s = NvRm::DescribeTexture(p, 1, 0);
        CHECK_EQ(s.layout, NvRm::kLayoutBlockLinear);
        CHECK_EQ(s.block_height_log2, static_cast<std::uint32_t>(layout.level[0].tile_h_log2));
        CHECK_EQ(s.pitch, 384u); // 333 bytes padded to whole 64-byte GOB widths
        CHECK_EQ(s.size, layout.level[0].size);
    }
}

TEST(NvRmSurfacePitchLinear) {
    TL::TextureParams p = Tex2D(Nvn::Format::RGBA8, 100, 50, TL::kFlagLinear);
    p.stride = 512;
    const NvRm::Surface s = NvRm::DescribeTexture(p, 7, 0x200);
    CHECK_EQ(s.layout, NvRm::kLayoutPitch);
    CHECK_EQ(s.pitch, 512u);
    CHECK_EQ(s.kind, 0u);
    CHECK_EQ(s.block_height_log2, 0u);
    CHECK_EQ(s.size, 512ull * 50);
    CHECK_EQ(s.offset, 0x200u);
}

TEST(NvRmSurfaceColourFormatCodes) {
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::R8)), 0x0000000F12400408ull);
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RG8)), 0x0000000F10880710ull);
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RGBA8)),
             NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RGBA8_SRGB)));
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RGBX8)),
             NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RGBX8_SRGB)));
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::BGRA8)),
             NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::BGRA8_SRGB)));
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::RGB565)), 0x0000000215101210ull);
    // Formats the driver does not translate still get the full geometry.
    CHECK_EQ(NvRm::ColorFormat(static_cast<std::uint32_t>(Nvn::Format::R11G11B10F)), 0ull);
    const NvRm::Surface s = NvRm::DescribeTexture(Tex2D(Nvn::Format::R11G11B10F, 64, 64), 3, 0);
    CHECK_EQ(s.color_format, 0ull);
    CHECK_EQ(s.layout, NvRm::kLayoutBlockLinear);
    CHECK_EQ(s.pitch, 256u);
}

TEST(NvRmSurfaceInvalidTextureHasNoGeometry) {
    const NvRm::Surface s = NvRm::DescribeTexture(Tex2D(Nvn::Format::NONE, 16, 16), 5, 0x40);
    CHECK_EQ(s.layout, 0u);
    CHECK_EQ(s.pitch, 0u);
    CHECK_EQ(s.size, 0ull);
    CHECK_EQ(s.mem_handle, 5u);
    CHECK_EQ(s.offset, 0x40u);
}
