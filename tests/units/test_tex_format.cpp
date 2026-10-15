// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Tests of the NVNformat -> Vulkan table (tex_format.h): every format against independent sources (the Vulkan-Hpp
// generated format traits, i.e. the Vulkan spec format tables, and the NVN naming rules), the resolver decisions with
// fake device capabilities, and the real device (format properties, image/view creation with validation).

#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>

#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_format_traits.hpp>

#include "test_framework.h"
#include "catalog/nvn_types.h"
#include "texture/shaders/spirv/fmt_probe_f.spv.inc"
#include "texture/shaders/spirv/fmt_probe_u.spv.inc"
#include "texture/vk_compute.h"
#include "texture/vk_util.h"
#include "texture/tex_format.h"

using namespace NvnVk;
using namespace NvnVk::Tex;

namespace {

vk::Format H(VkFormat f) {
    return static_cast<vk::Format>(f);
}

bool StartsWith(std::string_view s, std::string_view p) {
    return s.substr(0, p.size()) == p;
}

/// Independent size expectation derived from the NVN format *name* (not from the table).
struct Expect {
    u32 bw, bh, bytes;
};

Expect ExpectedGeometry(std::string_view name) {
    static const std::map<std::string_view, u32> special = {
        {"RGBA4", 2},   {"RGB5", 2},     {"RGB5A1", 2},  {"RGB565", 2},    {"BGR565", 2},  {"BGR5", 2},
        {"BGR5A1", 2},  {"A1BGR5", 2},   {"RGB10A2", 4}, {"RGB10A2UI", 4}, {"R11G11B10F", 4}, {"RGB9E5F", 4},
        {"RGB10A2SN", 4}, {"RGB10A2I", 4}, {"RGB10A2_UI2F", 4}, {"RGB10A2_I2F", 4},
        {"STENCIL8", 1}, {"DEPTH16", 2}, {"DEPTH24", 4}, {"DEPTH32F", 4}, {"DEPTH24_STENCIL8", 4},
        {"DEPTH32F_STENCIL8", 8}, {"BGRX8", 4}, {"BGRA8", 4}, {"BGRX8_SRGB", 4}, {"BGRA8_SRGB", 4},
    };
    if (name == "NONE") {
        return {0, 0, 0};
    }
    if (auto it = special.find(name); it != special.end()) {
        return {1, 1, it->second};
    }
    if (StartsWith(name, "RGBA_ASTC_")) {
        u32 w = 0, h = 0;
        std::sscanf(std::string(name.substr(10)).c_str(), "%ux%u", &w, &h);
        return {w, h, 16};
    }
    if (StartsWith(name, "RGB_DXT1") || StartsWith(name, "RGBA_DXT1") || StartsWith(name, "RGTC1")) {
        return {4, 4, 8};
    }
    if (StartsWith(name, "RGBA_DXT") || StartsWith(name, "RGTC2") || StartsWith(name, "BPTC")) {
        return {4, 4, 16};
    }
    // R, RG, RGB, RGBA, RGBX followed by the component bit size (8/16/32), then a type suffix.
    u32 channels = 0;
    std::size_t pos = 0;
    while (pos < name.size() && (name[pos] == 'R' || name[pos] == 'G' || name[pos] == 'B' || name[pos] == 'A' ||
                                 name[pos] == 'X')) {
        ++channels;
        ++pos;
    }
    if (channels == 4 && name[3] == 'X') {
        channels = 4; // RGBX = 4 stored channels
    }
    const u32 bits = static_cast<u32>(std::atoi(std::string(name.substr(pos)).c_str()));
    return {1, 1, channels * bits / 8};
}

/// What a numeric format string of Vulkan-Hpp must be for the flags.
const char* ExpectedNumeric(const TexFormat& f, bool view) {
    if (f.Has(TexFlag::Srgb) && view) {
        return "SRGB";
    }
    if (f.Has(TexFlag::Unorm) || f.Has(TexFlag::Srgb)) {
        return "UNORM";
    }
    if (f.Has(TexFlag::SignedNorm)) {
        return "SNORM";
    }
    if (f.Has(TexFlag::Int)) {
        return f.Has(TexFlag::Signed) ? "SINT" : "UINT";
    }
    if (f.Has(TexFlag::Float)) {
        return f.Has(TexFlag::Signed) ? "SFLOAT" : "UFLOAT";
    }
    return nullptr;
}

// ---- packed layout, independent of the table -----------------------------------------------------------------------

struct Field {
    char ch;   // 'R','G','B','A'
    u32 shift;
    u32 bits;
};

/// Bit layout of a packed Vulkan format from the Vulkan-Hpp traits: components are listed from the most significant
/// bit (the Vulkan naming rule for *_PACK16/_PACK32).
std::vector<Field> VkPackedLayout(VkFormat format) {
    const vk::Format f = H(format);
    std::vector<Field> out;
    u32 total = vk::blockSize(f) * 8;
    u32 shift = total;
    for (u8 i = 0; i < vk::componentCount(f); ++i) {
        const u32 bits = vk::componentBits(f, i);
        shift -= bits;
        out.push_back({vk::componentName(f, i)[0], shift, bits});
    }
    return out;
}

/// NVN layout: channels listed from the least significant bit (NVN naming rule, see tex_format.h).
std::vector<Field> NvnPackedLayout(std::string_view spec) {
    // spec like "R4G4B4A4" (LSB first)
    std::vector<Field> out;
    u32 shift = 0;
    for (std::size_t i = 0; i < spec.size();) {
        const char ch = spec[i++];
        u32 bits = 0;
        while (i < spec.size() && std::isdigit(static_cast<unsigned char>(spec[i]))) {
            bits = bits * 10 + (spec[i++] - '0');
        }
        out.push_back({ch, shift, bits});
        shift += bits;
    }
    return out;
}

struct PackedCase {
    const char* nvn_name;
    const char* lsb_first; ///< fields from bit 0 upwards
};
constexpr PackedCase kPacked[] = {
    {"RGBA4", "R4G4B4A4"},       {"RGB5", "R5G5B5"},           {"RGB5A1", "R5G5B5A1"},
    {"RGB565", "R5G6B5"},        {"BGR565", "B5G6R5"},         {"BGR5", "B5G5R5"},
    {"BGR5A1", "B5G5R5A1"},      {"A1BGR5", "A1B5G5R5"},       {"RGB10A2", "R10G10B10A2"},
    {"RGB10A2UI", "R10G10B10A2"}, {"R11G11B10F", "R11G11B10"},
};

/// Shift/bits of the Vulkan channel that NVN channel `nvn_ch` reads through `format` + `swz`.
bool ResolveChannel(VkFormat format, const VkComponentMapping& swz, char nvn_ch, Field& out) {
    const auto layout = VkPackedLayout(format);
    const int p = nvn_ch == 'R' ? 0 : nvn_ch == 'G' ? 1 : nvn_ch == 'B' ? 2 : 3;
    const VkComponentSwizzle comp[4] = {swz.r, swz.g, swz.b, swz.a};
    VkComponentSwizzle s = comp[p];
    if (s == VK_COMPONENT_SWIZZLE_IDENTITY) {
        s = static_cast<VkComponentSwizzle>(VK_COMPONENT_SWIZZLE_R + p);
    }
    if (s < VK_COMPONENT_SWIZZLE_R || s > VK_COMPONENT_SWIZZLE_A) {
        return false;
    }
    const char want = "RGBA"[s - VK_COMPONENT_SWIZZLE_R];
    for (const Field& fld : layout) {
        if (fld.ch == want) {
            out = fld;
            return true;
        }
    }
    return false;
}

// ---- fake device ---------------------------------------------------------------------------------------------------

constexpr VkFormatFeatureFlags kAllFeatures =
    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
    VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
    VK_FORMAT_FEATURE_TRANSFER_DST_BIT;

struct FakeQuery : FormatQuery {
    std::set<VkFormat> missing;                       // no features at all
    std::map<VkFormat, VkFormatFeatureFlags> remove;  // features removed
    bool allow_extended_usage = true;
    int image_checks = 0;
    VkFormatFeatureFlags OptimalFeatures(VkFormat f) override {
        if (missing.count(f)) {
            return 0;
        }
        VkFormatFeatureFlags feat = kAllFeatures;
        if (auto it = remove.find(f); it != remove.end()) {
            feat &= ~it->second;
        }
        return feat;
    }
    bool ImageSupported(VkFormat fmt, VkImageCreateFlags flags, VkImageUsageFlags, std::span<const VkFormat>) override {
        ++image_checks;
        if (missing.count(fmt)) {
            return false;
        }
        if ((flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT) && !allow_extended_usage) {
            return false;
        }
        return true;
    }
};

u32 Id(Nvn::Format f) {
    return static_cast<u32>(f);
}

} // namespace

TEST(tex_format_table_is_complete_and_indexed) {
    const auto all = AllTexFormats();
    CHECK_EQ(all.size(), 157u);
    CHECK_EQ(static_cast<u32>(Nvn::Format::BGRA8_SRGB) + 1, 157u);
    std::set<std::string> names;
    for (u32 i = 0; i < all.size(); ++i) {
        CHECK_EQ(all[i].nvn_format, i);
        CHECK(FindTexFormat(i) == &all[i]);
        CHECK(all[i].name != nullptr && all[i].name[0] != 0);
        CHECK(names.insert(all[i].name).second); // unique
    }
    CHECK(FindTexFormat(157) == nullptr);
    CHECK(FindTexFormat(0x7FFFFFFF) == nullptr);
    CHECK(FindTexFormat(~0u) == nullptr);
    CHECK_EQ(FindTexFormat(Id(Nvn::Format::RGBA8_SRGB))->name == std::string("RGBA8_SRGB"), true);
    CHECK_EQ(FindTexFormat(Id(Nvn::Format::DEPTH24_STENCIL8))->nvn_format, 0x35u);
    CHECK_EQ(FindTexFormat(Id(Nvn::Format::BGRA8_SRGB))->nvn_format, 0x9Cu);
}

TEST(tex_format_names_match_the_nvn_enum) {
    // The enum itself is the independent source: spot-check enumerators whose names have underscores / digits.
    const std::pair<Nvn::Format, const char*> expect[] = {
        {Nvn::Format::NONE, "NONE"},
        {Nvn::Format::R8, "R8"},
        {Nvn::Format::DEPTH32F_STENCIL8, "DEPTH32F_STENCIL8"},
        {Nvn::Format::RGBX8_SRGB, "RGBX8_SRGB"},
        {Nvn::Format::RGB10A2, "RGB10A2"},
        {Nvn::Format::RGB_DXT1, "RGB_DXT1"},
        {Nvn::Format::BPTC_UFLOAT, "BPTC_UFLOAT"},
        {Nvn::Format::R8_UI2F, "R8_UI2F"},
        {Nvn::Format::RGB10A2SN, "RGB10A2SN"},
        {Nvn::Format::RGBX32I, "RGBX32I"},
        {Nvn::Format::RGBA_ASTC_10x8, "RGBA_ASTC_10x8"},
        {Nvn::Format::RGBA_ASTC_12x12_SRGB, "RGBA_ASTC_12x12_SRGB"},
        {Nvn::Format::BGR565, "BGR565"},
        {Nvn::Format::A1BGR5, "A1BGR5"},
    };
    for (const auto& [f, n] : expect) {
        CHECK_EQ(std::string(FindTexFormat(Id(f))->name) == n, true);
    }
}

TEST(tex_format_block_geometry_against_independent_sources) {
    for (const TexFormat& f : AllTexFormats()) {
        // 1. NVN name rules.
        const Expect e = ExpectedGeometry(f.name);
        if (!(f.block_w == e.bw && f.block_h == e.bh && f.bytes_per_block == e.bytes)) {
            std::fprintf(stderr, "  geometry mismatch %s: table %ux%u/%u, expected %ux%u/%u\n", f.name, f.block_w,
                         f.block_h, f.bytes_per_block, e.bw, e.bh, e.bytes);
        }
        CHECK_EQ(f.block_w, e.bw);
        CHECK_EQ(f.block_h, e.bh);
        CHECK_EQ(f.bytes_per_block, e.bytes);
        // 2. the Vulkan spec tables (Vulkan-Hpp format traits) for the formats whose guest layout equals the VkFormat's.
        if (f.IsVertexOnly()) {
            CHECK(f.image == VK_FORMAT_UNDEFINED && f.view == VK_FORMAT_UNDEFINED);
            continue;
        }
        const bool plain_layout = !f.Has(TexFlag::Stencil); // D/S: the guest word != the VkFormat's texel (split planes)
        for (VkFormat vkf : {f.image, f.view}) {
            const vk::Format h = H(vkf);
            const auto ext = vk::blockExtent(h);
            CHECK_EQ(ext[0], f.block_w);
            CHECK_EQ(ext[1], f.block_h);
            CHECK_EQ(ext[2], 1);
            if (plain_layout) {
                CHECK_EQ(vk::blockSize(h), f.bytes_per_block);
            }
        }
        if (f.Has(TexFlag::Compressed)) {
            CHECK(vk::isCompressed(H(f.image)));
            CHECK_EQ(vk::blockSize(H(f.image)), 16 >> (f.bytes_per_block == 8));
        }
    }
    // Compressed families.
    for (const TexFormat& f : AllTexFormats()) {
        if (f.Has(TexFlag::Bc)) {
            CHECK_EQ(f.block_w, 4u);
            CHECK_EQ(f.block_h, 4u);
            CHECK(std::string(vk::compressionScheme(H(f.image))) == "BC");
            const bool bc1_or_4 = StartsWith(f.name, "RGB_DXT1") || StartsWith(f.name, "RGBA_DXT1") || StartsWith(f.name, "RGTC1");
            CHECK_EQ(f.bytes_per_block, bc1_or_4 ? 8u : 16u);
        }
        if (f.Has(TexFlag::Astc)) {
            CHECK_EQ(f.bytes_per_block, 16u);
            CHECK(std::string(vk::compressionScheme(H(f.image))) == "ASTC LDR");
            CHECK(f.block_w >= 4 && f.block_w <= 12 && f.block_h >= 4 && f.block_h <= 12);
        }
    }
}

TEST(tex_format_numeric_class_and_srgb_siblings) {
    for (const TexFormat& f : AllTexFormats()) {
        if (f.IsVertexOnly() || f.IsDepthStencil()) {
            continue;
        }
        const char* want_img = ExpectedNumeric(f, false);
        const char* want_view = ExpectedNumeric(f, true);
        CHECK(want_img != nullptr);
        if (!want_img) {
            continue;
        }
        const char* got_img = vk::componentNumericFormat(H(f.image), 0);
        const char* got_view = vk::componentNumericFormat(H(f.view), 0);
        if (std::strcmp(got_img, want_img) != 0 || std::strcmp(got_view, want_view) != 0) {
            std::fprintf(stderr, "  numeric class mismatch %s: image %s/%s view %s/%s\n", f.name, got_img, want_img,
                         got_view, want_view);
        }
        CHECK(std::strcmp(got_img, want_img) == 0);
        CHECK(std::strcmp(got_view, want_view) == 0);
        // sRGB view <=> UNORM image sibling, view differs from image only then.
        CHECK_EQ(f.HasSrgbView(), f.view != f.image);
        if (f.HasSrgbView()) {
            CHECK(std::strcmp(got_img, "UNORM") == 0);
            CHECK(std::strcmp(got_view, "SRGB") == 0);
            std::string a = vk::to_string(H(f.image));
            std::string b = vk::to_string(H(f.view));
            const auto pa = a.find("Unorm");
            CHECK(pa != std::string::npos);
            if (pa != std::string::npos) {
                a.replace(pa, 5, "Srgb");
            }
            CHECK(a == b); // same format apart from the numeric class: mutable-format compatible
        } else {
            CHECK(f.view == f.image);
        }
    }
    // The set of sRGB formats is exactly the NVN *_SRGB names (independent list).
    for (const TexFormat& f : AllTexFormats()) {
        const bool name_srgb = std::string_view(f.name).find("SRGB") != std::string_view::npos;
        CHECK_EQ(f.HasSrgbView(), name_srgb);
    }
}

TEST(tex_format_alpha_one_swizzles) {
    for (const TexFormat& f : AllTexFormats()) {
        if (f.IsVertexOnly()) {
            continue;
        }
        const std::string_view n = f.name;
        const bool expect_one = StartsWith(n, "RGBX") || StartsWith(n, "BGRX") || n == "RGB5" || n == "BGR5" ||
                                StartsWith(n, "RGB_DXT1") || n == "BPTC_SFLOAT" || n == "BPTC_UFLOAT";
        CHECK_EQ(f.Has(TexFlag::AlphaOne), expect_one);
        CHECK_EQ(f.view_swizzle.a == VK_COMPONENT_SWIZZLE_ONE, expect_one || f.Has(TexFlag::Depth));
        if (!f.IsDepthStencil()) {
            CHECK(f.view_swizzle.r == VK_COMPONENT_SWIZZLE_IDENTITY);
            CHECK(f.view_swizzle.g == VK_COMPONENT_SWIZZLE_IDENTITY);
            CHECK(f.view_swizzle.b == VK_COMPONENT_SWIZZLE_IDENTITY);
        }
    }
    CHECK(FindTexFormat(Id(Nvn::Format::RGBX8UI))->view_swizzle.a == VK_COMPONENT_SWIZZLE_ONE); // integer ONE
    CHECK(FindTexFormat(Id(Nvn::Format::RGBA8))->view_swizzle.a == VK_COMPONENT_SWIZZLE_IDENTITY);
}

TEST(tex_format_packed_formats_match_nvn_lsb_first_layout) {
    for (const PackedCase& pc : kPacked) {
        const TexFormat* f = nullptr;
        for (const TexFormat& t : AllTexFormats()) {
            if (std::string_view(t.name) == pc.nvn_name) {
                f = &t;
            }
        }
        CHECK(f != nullptr);
        if (!f) {
            continue;
        }
        CHECK(f->Has(TexFlag::Packed));
        const auto nvn = NvnPackedLayout(pc.lsb_first);
        for (const Field& want : nvn) {
            Field got{};
            const bool ok = ResolveChannel(f->view, f->view_swizzle, want.ch, got);
            CHECK(ok);
            if (ok && (got.shift != want.shift || got.bits != want.bits)) {
                std::fprintf(stderr, "  %s channel %c: VK %u:%u, NVN %u:%u\n", pc.nvn_name, want.ch, got.shift,
                             got.bits, want.shift, want.bits);
            }
            if (ok) {
                CHECK_EQ(got.shift, want.shift);
                CHECK_EQ(got.bits, want.bits);
            }
        }
    }
}

TEST(tex_format_packed_sibling_fallbacks_keep_the_layout) {
    // A device without the optional 16-bit packed formats: the resolver picks a sibling + channel remap; the NVN channel
    // positions must be unchanged.
    for (const PackedCase& pc : kPacked) {
        const TexFormat* f = nullptr;
        for (const TexFormat& t : AllTexFormats()) {
            if (std::string_view(t.name) == pc.nvn_name) {
                f = &t;
            }
        }
        if (!f || vk::blockSize(H(f->image)) != 2) {
            continue;
        }
        FakeQuery q;
        q.astc_ldr = q.bc = true;
        q.missing.insert(f->image); // native format absent
        const DeviceTexFormat d = ResolveDeviceFormat(q, f->nvn_format);
        const bool has_sibling = f->image != VK_FORMAT_A1R5G5B5_UNORM_PACK16; // A1R5G5B5 has no fallback (mandatory)
        if (!has_sibling) {
            CHECK(!d.supported);
            continue;
        }
        CHECK(d.supported);
        if (!d.supported) {
            continue;
        }
        CHECK(d.storage_image != f->image);
        CHECK(d.storage_view == d.storage_image);
        CHECK_EQ(vk::blockSize(H(d.storage_image)), 2);
        const auto nvn = NvnPackedLayout(pc.lsb_first);
        for (const Field& want : nvn) {
            Field got{};
            const bool ok = ResolveChannel(d.storage_view, d.view_swizzle, want.ch, got);
            CHECK(ok);
            if (ok) {
                CHECK_EQ(got.shift, want.shift);
                CHECK_EQ(got.bits, want.bits);
            }
        }
        // Alpha-one formats keep alpha ONE.
        if (f->Has(TexFlag::AlphaOne)) {
            CHECK(d.view_swizzle.a == VK_COMPONENT_SWIZZLE_ONE);
        }
    }
}

TEST(tex_format_depth_stencil_table) {
    auto F = [](Nvn::Format x) { return FindTexFormat(Id(x)); };
    CHECK(F(Nvn::Format::STENCIL8)->image == VK_FORMAT_S8_UINT);
    CHECK_EQ(F(Nvn::Format::STENCIL8)->aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK(F(Nvn::Format::DEPTH16)->image == VK_FORMAT_D16_UNORM);
    CHECK_EQ(F(Nvn::Format::DEPTH16)->bytes_per_block, 2u);
    CHECK(F(Nvn::Format::DEPTH24)->image == VK_FORMAT_X8_D24_UNORM_PACK32);
    CHECK_EQ(F(Nvn::Format::DEPTH24)->bytes_per_block, 4u);
    CHECK(F(Nvn::Format::DEPTH24)->emulation == Emulation::None);
    CHECK(F(Nvn::Format::DEPTH32F)->image == VK_FORMAT_D32_SFLOAT);
    CHECK(F(Nvn::Format::DEPTH24_STENCIL8)->image == VK_FORMAT_D24_UNORM_S8_UINT);
    CHECK_EQ(F(Nvn::Format::DEPTH24_STENCIL8)->aspect,
             static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK_EQ(F(Nvn::Format::DEPTH24_STENCIL8)->bytes_per_block, 4u);
    CHECK(F(Nvn::Format::DEPTH24_STENCIL8)->emulation == Emulation::D24S8ToD24S8Planar);
    CHECK(F(Nvn::Format::DEPTH32F_STENCIL8)->image == VK_FORMAT_D32_SFLOAT_S8_UINT);
    CHECK_EQ(F(Nvn::Format::DEPTH32F_STENCIL8)->bytes_per_block, 8u);
    CHECK(F(Nvn::Format::DEPTH32F_STENCIL8)->emulation == Emulation::D32S8ToD32S8Planar);
    for (const TexFormat& f : AllTexFormats()) {
        const bool name_ds = StartsWith(f.name, "DEPTH") || std::string_view(f.name) == "STENCIL8";
        CHECK_EQ(f.IsDepthStencil(), name_ds);
        if (name_ds) {
            CHECK(f.aspect != VK_IMAGE_ASPECT_COLOR_BIT);
            CHECK_EQ(f.Has(TexFlag::Stencil), f.aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? true : false);
            CHECK_EQ(f.Has(TexFlag::Depth), f.aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? true : false);
        } else {
            CHECK(f.IsVertexOnly() || f.aspect == VK_IMAGE_ASPECT_COLOR_BIT);
        }
    }
}

TEST(tex_format_level_size_helpers) {
    auto F = [](Nvn::Format x) -> const TexFormat& { return *FindTexFormat(Id(x)); };
    CHECK_EQ(BlocksX(F(Nvn::Format::RGBA8), 13), 13u);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA8), 13, 7), 13u * 7 * 4);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA8), 13, 7, 5), 13u * 7 * 5 * 4);
    CHECK_EQ(BlocksX(F(Nvn::Format::RGBA_DXT1), 1), 1u);
    CHECK_EQ(BlocksY(F(Nvn::Format::RGBA_DXT1), 5), 2u);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA_DXT1), 1, 1), 8u);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA_DXT5), 1920, 1080), 480ull * 270 * 16);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGTC1_UNORM), 216, 216), 54ull * 54 * 8);
    CHECK_EQ(BlocksX(F(Nvn::Format::RGBA_ASTC_12x12), 13), 2u);
    CHECK_EQ(BlocksY(F(Nvn::Format::RGBA_ASTC_12x10), 11), 2u);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA_ASTC_5x4), 17, 9), 4ull * 3 * 16);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::RGBA_ASTC_8x8), 64, 64, 3), 8ull * 8 * 3 * 16);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::NONE), 64, 64), 0ull);
    CHECK_EQ(LevelBytesLinear(F(Nvn::Format::DEPTH32F_STENCIL8), 33, 17), 33ull * 17 * 8);
    CHECK_EQ(LevelBytesPitched(F(Nvn::Format::RGBA_DXT1), 5, 1, 1024), 1024ull * 2);
}

// ---- resolver decisions with fake devices ------------------------------------------------------------------------

TEST(tex_format_resolve_fully_capable_device) {
    FakeQuery q;
    q.astc_ldr = q.bc = true;
    for (const TexFormat& f : AllTexFormats()) {
        const DeviceTexFormat d = ResolveDeviceFormat(q, f.nvn_format);
        CHECK(d.fmt == &f);
        if (f.IsVertexOnly()) {
            CHECK(!d.supported);
            CHECK(d.reason != nullptr);
            CHECK(d.storage_image == VK_FORMAT_UNDEFINED);
            continue;
        }
        CHECK(d.supported);
        CHECK(d.reason == nullptr);
        CHECK(d.storage_image == f.image);
        CHECK(d.storage_view == f.view);
        CHECK(d.emulation == f.emulation);
        CHECK(d.usage & VK_IMAGE_USAGE_SAMPLED_BIT);
        CHECK(d.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        CHECK(d.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        CHECK_EQ(d.HostLevelBytes(f.block_w, f.block_h), f.Has(TexFlag::Depth) && f.Has(TexFlag::Stencil) ? 4ull : f.bytes_per_block);
        if (f.HasSrgbView()) {
            CHECK(d.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        }
        // Raw access: every colour format with a 1/2/4/8/16 byte block has a same-size uint storage view.
        const bool has_uint = !f.IsDepthStencil() && f.bytes_per_block != 12;
        CHECK_EQ(d.uint_view != VK_FORMAT_UNDEFINED, has_uint);
        if (has_uint) {
            CHECK(d.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
            CHECK(d.usage & VK_IMAGE_USAGE_STORAGE_BIT);
            CHECK_EQ(vk::blockSize(H(d.uint_view)), d.host_bytes_per_block);
            CHECK(std::string(vk::componentNumericFormat(H(d.uint_view), 0)) == "UINT");
            CHECK_EQ(!!(d.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT), f.Has(TexFlag::Compressed));
        }
    }
}

TEST(tex_format_resolve_depth_fallbacks) {
    {
        FakeQuery q;
        q.astc_ldr = q.bc = true;
        const auto d = ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24_STENCIL8));
        CHECK(d.supported);
        CHECK(d.emulation == Emulation::D24S8ToD24S8Planar);
        CHECK(d.storage_image == VK_FORMAT_D24_UNORM_S8_UINT);
        CHECK_EQ(d.host_bytes_per_block, 4);
        CHECK_EQ(d.host_stencil_bytes, 1);
        CHECK_EQ(d.HostLevelBytes(8, 8), 8ull * 8 * 4);
        CHECK_EQ(d.HostStencilBytes(8, 8), 8ull * 8);
        CHECK(d.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        CHECK_EQ(d.create_flags, 0u);
        CHECK(d.uint_view == VK_FORMAT_UNDEFINED);
        const auto d24 = ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24));
        CHECK(d24.emulation == Emulation::None);
        CHECK(d24.storage_image == VK_FORMAT_X8_D24_UNORM_PACK32);
        const auto d32s8 = ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH32F_STENCIL8));
        CHECK(d32s8.emulation == Emulation::D32S8ToD32S8Planar);
        CHECK_EQ(d32s8.host_bytes_per_block, 4);
        CHECK_EQ(d32s8.host_stencil_bytes, 1);
    }
    {
        FakeQuery q; // AMD-like: no D24 at all
        q.astc_ldr = q.bc = true;
        q.missing = {VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D24_UNORM_S8_UINT};
        const auto d = ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24_STENCIL8));
        CHECK(d.supported);
        CHECK(d.emulation == Emulation::D24S8ToD32S8);
        CHECK(d.storage_image == VK_FORMAT_D32_SFLOAT_S8_UINT);
        CHECK(d.storage_view == VK_FORMAT_D32_SFLOAT_S8_UINT);
        CHECK_EQ(d.host_bytes_per_block, 4);
        CHECK_EQ(d.host_stencil_bytes, 1);
        const auto d24 = ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24));
        CHECK(d24.supported);
        CHECK(d24.emulation == Emulation::D24ToD32);
        CHECK(d24.storage_image == VK_FORMAT_D32_SFLOAT);
        CHECK_EQ(d24.host_bytes_per_block, 4);
        // D32 itself missing as well: loud failure, no substitution.
        q.missing.insert(VK_FORMAT_D32_SFLOAT);
        CHECK(!ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24)).supported);
    }
    {
        FakeQuery q; // D24 present but without depth attachment support is as good as missing
        q.astc_ldr = q.bc = true;
        q.remove[VK_FORMAT_D24_UNORM_S8_UINT] = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
        CHECK(ResolveDeviceFormat(q, Id(Nvn::Format::DEPTH24_STENCIL8)).emulation == Emulation::D24S8ToD32S8);
    }
}

TEST(tex_format_resolve_astc_emulation) {
    FakeQuery q;
    q.astc_ldr = false;
    q.bc = true;
    q.missing = {};
    for (const TexFormat& f : AllTexFormats()) {
        if (!f.Has(TexFlag::Astc)) {
            continue;
        }
        const auto d = ResolveDeviceFormat(q, f.nvn_format);
        CHECK(d.supported);
        CHECK(d.emulation == Emulation::AstcToRgba8);
        CHECK(d.storage_image == VK_FORMAT_R8G8B8A8_UNORM);
        CHECK(d.storage_view == (f.HasSrgbView() ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM));
        CHECK_EQ(d.host_block_w, 1);
        CHECK_EQ(d.host_block_h, 1);
        CHECK_EQ(d.host_bytes_per_block, 4);
        CHECK_EQ(d.HostLevelBytes(f.block_w * 2, f.block_h), static_cast<u64>(f.block_w) * 2 * f.block_h * 4);
        CHECK(d.usage & VK_IMAGE_USAGE_STORAGE_BIT); // the decoder writes the image
        CHECK(!d.storage_via_uint_view);
        CHECK(d.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    }
    // ASTC feature on but the format itself unsupported (e.g. sampled bit missing): still emulated.
    FakeQuery q2;
    q2.astc_ldr = true;
    q2.bc = true;
    q2.remove[VK_FORMAT_ASTC_6x6_UNORM_BLOCK] = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    CHECK(ResolveDeviceFormat(q2, Id(Nvn::Format::RGBA_ASTC_6x6)).emulation == Emulation::AstcToRgba8);
    CHECK(ResolveDeviceFormat(q2, Id(Nvn::Format::RGBA_ASTC_5x5)).emulation == Emulation::None);
}

TEST(tex_format_resolve_bc_without_device_support_fails_loudly) {
    FakeQuery q;
    q.astc_ldr = true;
    q.bc = false;
    for (const TexFormat& f : AllTexFormats()) {
        if (!f.Has(TexFlag::Bc)) {
            continue;
        }
        const auto d = ResolveDeviceFormat(q, f.nvn_format);
        CHECK(!d.supported);
        CHECK(d.reason != nullptr);
        CHECK(d.emulation == (f.Has(TexFlag::Float) ? Emulation::Bc6hToRgba16F : Emulation::BcToRgba8));
        CHECK(d.storage_image == (f.Has(TexFlag::Float) ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM));
    }
}

TEST(tex_format_resolve_storage_via_uint_view) {
    FakeQuery q;
    q.astc_ldr = q.bc = true;
    for (VkFormat bc : {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK,
                        VK_FORMAT_BC7_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK}) {
        q.remove[bc] = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    }
    const auto bc1 = ResolveDeviceFormat(q, Id(Nvn::Format::RGBA_DXT1));
    CHECK(bc1.supported);
    CHECK(bc1.storage_via_uint_view);
    CHECK(bc1.uint_view == VK_FORMAT_R32G32_UINT);
    CHECK(bc1.usage & VK_IMAGE_USAGE_STORAGE_BIT);
    CHECK(!(bc1.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT));
    CHECK(bc1.create_flags & VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
    CHECK(bc1.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    CHECK(bc1.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
    const auto bc7s = ResolveDeviceFormat(q, Id(Nvn::Format::BPTC_UNORM_SRGB));
    CHECK(bc7s.uint_view == VK_FORMAT_R32G32B32A32_UINT);
    CHECK(bc7s.storage_image == VK_FORMAT_BC7_UNORM_BLOCK);
    CHECK(bc7s.storage_view == VK_FORMAT_BC7_SRGB_BLOCK);
    // Device that rejects the extended-usage combination: usable, but no storage and no uint view advertised.
    q.allow_extended_usage = false;
    const auto no = ResolveDeviceFormat(q, Id(Nvn::Format::RGBA_DXT5));
    CHECK(no.supported);
    CHECK(!no.storage_via_uint_view);
    CHECK(!(no.usage & VK_IMAGE_USAGE_STORAGE_BIT));
    CHECK(no.uint_view == VK_FORMAT_UNDEFINED);
    CHECK(!(no.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT));
    // Direct storage: no trick.
    FakeQuery q2;
    q2.astc_ldr = q2.bc = true;
    const auto rgba8 = ResolveDeviceFormat(q2, Id(Nvn::Format::RGBA8_SRGB));
    CHECK(rgba8.usage & VK_IMAGE_USAGE_STORAGE_BIT);
    CHECK(!rgba8.storage_via_uint_view);
    CHECK(rgba8.uint_view == VK_FORMAT_R32_UINT);
    CHECK(!(rgba8.create_flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT));
    CHECK(rgba8.create_flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
    // Depth formats never get a uint view.
    CHECK(ResolveDeviceFormat(q2, Id(Nvn::Format::DEPTH32F)).uint_view == VK_FORMAT_UNDEFINED);
}

TEST(tex_format_resolve_rejects_garbage) {
    FakeQuery q;
    q.astc_ldr = q.bc = true;
    const auto d = ResolveDeviceFormat(q, 0x1234);
    CHECK(d.fmt == nullptr);
    CHECK(!d.supported);
    CHECK(d.reason != nullptr);
    const auto none = ResolveDeviceFormat(q, 0);
    CHECK(none.fmt != nullptr);
    CHECK(!none.supported);
    const auto rgb10 = ResolveDeviceFormat(q, Id(Nvn::Format::RGB10A2SN));
    CHECK(!rgb10.supported);
    CHECK(rgb10.reason != nullptr);
    // Unsupported base format => unsupported, not substituted.
    q.missing.insert(VK_FORMAT_R16_UNORM);
    const auto r16 = ResolveDeviceFormat(q, Id(Nvn::Format::R16));
    CHECK(!r16.supported);
    CHECK(r16.storage_image == VK_FORMAT_R16_UNORM);
}

// ---- the real device -----------------------------------------------------------------------------------------------

namespace {

VkFormatFeatureFlags RealFeatures(Context& ctx, VkFormat f) {
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device, f, &p);
    return p.optimalTilingFeatures;
}

std::string Vkn(VkFormat f) {
    return vk::to_string(H(f));
}

} // namespace

GPU_TEST(tex_format_gpu_resolve_all_and_report) {
    std::printf("device: %s (vendor 0x%x, api %u.%u) astc_ldr=%d bc=%d\n", ctx.caps.device_name.c_str(),
                ctx.caps.vendor_id, VK_API_VERSION_MAJOR(ctx.caps.api_version), VK_API_VERSION_MINOR(ctx.caps.api_version),
                ctx.caps.astc_ldr, ctx.caps.bc);
    int supported = 0, vertex_only = 0, emulated = 0, unusable = 0;
    for (const TexFormat& f : AllTexFormats()) {
        const DeviceTexFormat d = ResolveDeviceFormat(ctx, f.nvn_format);
        CHECK(d.fmt == &f);
        if (f.IsVertexOnly()) {
            ++vertex_only;
            CHECK(!d.supported);
            continue;
        }
        if (!d.supported) {
            ++unusable;
            std::printf("  UNUSABLE %-22s image %s: %s\n", f.name, Vkn(f.image).c_str(), d.reason ? d.reason : "?");
            CHECK(d.reason != nullptr);
            continue;
        }
        ++supported;
        emulated += d.emulation != Emulation::None;
        std::printf("  %-22s %-34s view %-34s emu %-19s usage 0x%03x flags 0x%x uint %s%s\n", f.name, Vkn(d.storage_image).c_str(),
                    d.storage_view == d.storage_image ? std::string("=").c_str() : Vkn(d.storage_view).c_str(), EmulationName(d.emulation), d.usage,
                    d.create_flags, (d.uint_view == VK_FORMAT_UNDEFINED ? std::string("-") : Vkn(d.uint_view)).c_str(),
                    d.storage_via_uint_view ? " (storage via uint view)" : "");
        // Resolution is cached and stable.
        const DeviceTexFormat d2 = ResolveDeviceFormat(ctx, f.nvn_format);
        CHECK(d2.storage_image == d.storage_image && d2.usage == d.usage && d2.emulation == d.emulation);
    }
    std::printf("%d texture formats usable (%d emulated), %d unusable, %d vertex-only\n", supported, emulated, unusable,
                vertex_only);
    CHECK_EQ(supported + unusable + vertex_only, 157);
    // Hardware expectations of the RTX 4060 target (any NVIDIA GPU): everything the game uses must be usable.
    if (ctx.caps.vendor_id == 0x10de) {
        for (const char* n : {"R8", "RG8", "RGBA8", "RGBA8_SRGB", "RGBA16F", "R11G11B10F", "RGB10A2", "RGTC1_UNORM",
                              "RGTC2_UNORM", "RGBA_DXT5", "RGBA_DXT5_SRGB", "RGBA_DXT1", "BPTC_UNORM", "BPTC_UNORM_SRGB",
                              "BPTC_SFLOAT", "DEPTH32F", "DEPTH24_STENCIL8", "DEPTH32F_STENCIL8", "STENCIL8", "R32UI"}) {
            for (const TexFormat& f : AllTexFormats()) {
                if (std::strcmp(f.name, n) == 0) {
                    CHECK(ResolveDeviceFormat(ctx, f.nvn_format).supported);
                }
            }
        }
        CHECK(ResolveDeviceFormat(ctx, Id(Nvn::Format::RGBA_DXT5)).emulation == Emulation::None);
    }
    // ASTC follows the device feature exactly.
    const auto astc = ResolveDeviceFormat(ctx, Id(Nvn::Format::RGBA_ASTC_4x4_SRGB));
    CHECK(astc.supported);
    CHECK_EQ(astc.emulation == Emulation::AstcToRgba8, !ctx.caps.astc_ldr);
}

GPU_TEST(tex_format_gpu_features_back_the_resolution) {
    for (const TexFormat& f : AllTexFormats()) {
        const DeviceTexFormat d = ResolveDeviceFormat(ctx, f.nvn_format);
        if (!d.supported) {
            continue;
        }
        const VkFormatFeatureFlags fi = RealFeatures(ctx, d.storage_image);
        CHECK(fi & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
        CHECK(fi & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT);
        CHECK(fi & VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
        CHECK(RealFeatures(ctx, d.storage_view) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
        if (d.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
            CHECK(fi & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT);
            CHECK(RealFeatures(ctx, d.storage_view) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT);
        }
        if (d.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            CHECK(fi & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
        }
        if ((d.usage & VK_IMAGE_USAGE_STORAGE_BIT) && !d.storage_via_uint_view) {
            CHECK(fi & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        }
        if (d.storage_via_uint_view) {
            CHECK(RealFeatures(ctx, d.uint_view) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
        }
        // Emulation implies the table's native format really lacks what we need.
        if (d.emulation == Emulation::AstcToRgba8) {
            CHECK(!ctx.caps.astc_ldr || !(RealFeatures(ctx, f.image) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT));
        }
        if (d.emulation == Emulation::D24S8ToD32S8 || d.emulation == Emulation::D24ToD32) {
            CHECK(!(RealFeatures(ctx, f.image) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT));
        }
    }
}

GPU_TEST(tex_format_gpu_unusable_vulkan_formats_report) {
    // Formats NVN lists but that no TIC/Vulkan sampled path exists for: print what the device offers anyway.
    for (VkFormat f : {VK_FORMAT_A2B10G10R10_SNORM_PACK32, VK_FORMAT_A2B10G10R10_SINT_PACK32,
                       VK_FORMAT_A2B10G10R10_USCALED_PACK32, VK_FORMAT_A2B10G10R10_SSCALED_PACK32,
                       VK_FORMAT_R8G8B8_UNORM, VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT,
                       VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT, VK_FORMAT_X8_D24_UNORM_PACK32,
                       VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_A4B4G4R4_UNORM_PACK16, VK_FORMAT_A1B5G5R5_UNORM_PACK16,
                       VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_R5G5B5A1_UNORM_PACK16}) {
        VkFormatProperties p;
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, f, &p);
        std::printf("  %-36s optimal 0x%08x (sampled %d transfer %d%d storage %d color %d ds %d) buffer 0x%x\n", Vkn(f).c_str(),
                    p.optimalTilingFeatures, !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
                    !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT),
                    !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT),
                    !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT),
                    !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
                    !!(p.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT), p.bufferFeatures);
    }
    // The two NVN vertex-only 10:10:10:2 formats fail loudly with a reason (not a Vulkan limitation of this device).
    for (Nvn::Format nf : {Nvn::Format::RGB10A2SN, Nvn::Format::RGB10A2I, Nvn::Format::RGBA8_UI2F}) {
        const auto d = ResolveDeviceFormat(ctx, Id(nf));
        CHECK(!d.supported);
        CHECK(d.reason != nullptr);
    }
}

GPU_TEST(tex_format_gpu_create_images_and_views) {
    // Every usable format: create the VkImage exactly as resolved (usage, flags, view-format list), bind memory, create
    // the default view with the composed swizzle and the uint view. Validation errors fail the test (test_main).
    int created = 0;
    for (const TexFormat& f : AllTexFormats()) {
        const DeviceTexFormat d = ResolveDeviceFormat(ctx, f.nvn_format);
        if (!d.supported) {
            continue;
        }
        std::array<VkFormat, 3> list{d.storage_image};
        u32 nlist = 1;
        if (d.storage_view != d.storage_image) {
            list[nlist++] = d.storage_view;
        }
        if (d.uint_view != VK_FORMAT_UNDEFINED) {
            list[nlist++] = d.uint_view;
        }
        VkImageFormatListCreateInfo fl{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        fl.viewFormatCount = nlist;
        fl.pViewFormats = list.data();
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.pNext = nlist > 1 ? &fl : nullptr;
        ci.flags = d.create_flags;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = d.storage_image;
        ci.extent = {37, 21, 1};
        ci.mipLevels = 3;
        ci.arrayLayers = 2;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = d.usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage image{};
        const VkResult r = vkCreateImage(ctx.device, &ci, nullptr, &image);
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "  vkCreateImage failed for %s: %s\n", f.name, VkResultName(r));
        }
        CHECK(r == VK_SUCCESS);
        if (r != VK_SUCCESS) {
            continue;
        }
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(ctx.device, image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = ctx.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory mem{};
        CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &mem) == VK_SUCCESS);
        CHECK(vkBindImageMemory(ctx.device, image, mem, 0) == VK_SUCCESS);
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = d.storage_view;
        vi.components = d.view_swizzle;
        // Sampled views of combined depth/stencil images select one aspect.
        vi.subresourceRange = {static_cast<VkImageAspectFlags>((d.aspect & VK_IMAGE_ASPECT_DEPTH_BIT)
                                                                   ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                                                   : d.aspect),
                               0, 3, 0, 2};
        VkImageViewUsageCreateInfo vu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        vu.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        vi.pNext = &vu;
        VkImageView view{};
        CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &view) == VK_SUCCESS);
        VkImageView uview{};
        if (d.uint_view != VK_FORMAT_UNDEFINED && (d.usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
            VkImageViewCreateInfo ui{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            VkImageViewUsageCreateInfo uu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            uu.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            ui.pNext = &uu;
            ui.image = image;
            ui.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            ui.format = d.uint_view;
            ui.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            const VkResult ur = vkCreateImageView(ctx.device, &ui, nullptr, &uview);
            if (ur != VK_SUCCESS) {
                std::fprintf(stderr, "  uint view failed for %s: %s\n", f.name, VkResultName(ur));
            }
            CHECK(ur == VK_SUCCESS);
        }
        vkDestroyImageView(ctx.device, uview, nullptr);
        vkDestroyImageView(ctx.device, view, nullptr);
        vkDestroyImage(ctx.device, image, nullptr);
        vkFreeMemory(ctx.device, mem, nullptr);
        ++created;
    }
    std::printf("created %d images + views\n", created);
    CHECK(created >= 100);
}

// ---- sampling semantics on the real device -----------------------------------------------------------------------
// Writes raw guest bytes into an image of the resolved format, samples it through the resolved view + swizzle and
// compares with the NVN channel semantics decoded on the CPU from the NVN names (LSB-first fields).

namespace {

using Texel4 = std::array<float, 4>;

struct ProbeResult {
    bool ok{};
    std::vector<std::array<u32, 4>> texels;
};

ProbeResult ProbeImage(Context& ctx, VkFormat image_fmt, VkFormat view_fmt, const VkComponentMapping& swz, u32 w, u32 h,
                       const std::vector<u8>& raw, bool uint_kernel) {
    ProbeResult res;
    const u32 count = w * h;
    DeviceBuffer staging, out;
    if (!DeviceBuffer::Create(ctx, raw.size(), true, staging) || !DeviceBuffer::Create(ctx, count * 16ull, true, out)) {
        return res;
    }
    std::memcpy(staging.mapped, raw.data(), raw.size());
    std::memset(out.mapped, 0xCD, count * 16ull);

    std::array<VkFormat, 2> list{image_fmt, view_fmt};
    VkImageFormatListCreateInfo fl{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    fl.viewFormatCount = 2;
    fl.pViewFormats = list.data();
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    if (view_fmt != image_fmt) {
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ci.pNext = &fl;
    }
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = image_fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImage image{};
    if (vkCreateImage(ctx.device, &ci, nullptr, &image) != VK_SUCCESS) {
        return res;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(ctx.device, image, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = ctx.FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkDeviceMemory mem{};
    vkAllocateMemory(ctx.device, &mai, nullptr, &mem);
    vkBindImageMemory(ctx.device, image, mem, 0);
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = view_fmt;
    vi.components = swz;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView view{};
    vkCreateImageView(ctx.device, &vi, nullptr, &view);

    ComputeKernel::Desc desc;
    desc.name = uint_kernel ? "fmt_probe_u" : "fmt_probe_f";
    desc.spirv = uint_kernel ? kSpv_fmt_probe_u : kSpv_fmt_probe_f;
    desc.spirv_words = uint_kernel ? std::size(kSpv_fmt_probe_u) : std::size(kSpv_fmt_probe_f);
    desc.bindings = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE};
    desc.push_constant_bytes = 16;
    auto kernel = ComputeKernel::Create(ctx, desc);
    if (!kernel) {
        return res;
    }
    struct {
        u64 addr;
        u32 width;
        u32 count;
    } push{out.address, w, count};
    ResourceScope scope;
    ctx.ImmediateSubmit([&](VkCommandBuffer cmd) {
        ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        ImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        ComputeKernel::Binding b;
        b.view = view;
        b.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        kernel->Record(cmd, scope, &push, sizeof(push), {&b, 1}, (count + 63) / 64, 1, 1);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    scope.Release(ctx);
    res.texels.resize(count);
    std::memcpy(res.texels.data(), out.mapped, count * 16ull);
    res.ok = true;
    kernel.reset();
    vkDestroyImageView(ctx.device, view, nullptr);
    vkDestroyImage(ctx.device, image, nullptr);
    vkFreeMemory(ctx.device, mem, nullptr);
    staging.Destroy(ctx);
    out.Destroy(ctx);
    return res;
}

float SrgbToLinear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

struct SampleCase {
    Nvn::Format format;
    u32 w, h;
    std::vector<u8> raw;
    std::vector<Texel4> expect; // per texel
};

std::vector<u8> Le16(std::initializer_list<u32> words) {
    std::vector<u8> v;
    for (u32 w : words) {
        v.push_back(w & 0xFF);
        v.push_back((w >> 8) & 0xFF);
    }
    return v;
}
std::vector<u8> Le32(std::initializer_list<u32> words) {
    std::vector<u8> v;
    for (u32 w : words) {
        for (int i = 0; i < 4; ++i) {
            v.push_back((w >> (8 * i)) & 0xFF);
        }
    }
    return v;
}

std::vector<SampleCase> BuildSampleCases() {
    std::vector<SampleCase> c;
    auto u8c = [](u32 x) { return x / 255.0f; };
    c.push_back({Nvn::Format::RGBA8, 2, 1, {10, 20, 30, 40, 255, 0, 128, 1},
                 {{u8c(10), u8c(20), u8c(30), u8c(40)}, {1, 0, u8c(128), u8c(1)}}});
    c.push_back({Nvn::Format::BGRA8, 1, 1, {10, 20, 30, 40}, {{u8c(30), u8c(20), u8c(10), u8c(40)}}});
    c.push_back({Nvn::Format::RGBX8, 1, 1, {10, 20, 30, 40}, {{u8c(10), u8c(20), u8c(30), 1}}});
    c.push_back({Nvn::Format::BGRX8, 1, 1, {10, 20, 30, 40}, {{u8c(30), u8c(20), u8c(10), 1}}});
    c.push_back({Nvn::Format::R8, 1, 1, {200}, {{u8c(200), 0, 0, 1}}});
    c.push_back({Nvn::Format::RG8, 1, 1, {200, 100}, {{u8c(200), u8c(100), 0, 1}}});
    c.push_back({Nvn::Format::RGBA8_SRGB, 1, 1, {64, 128, 192, 100},
                 {{SrgbToLinear(u8c(64)), SrgbToLinear(u8c(128)), SrgbToLinear(u8c(192)), u8c(100)}}});
    c.push_back({Nvn::Format::RGBX8_SRGB, 1, 1, {64, 128, 192, 100},
                 {{SrgbToLinear(u8c(64)), SrgbToLinear(u8c(128)), SrgbToLinear(u8c(192)), 1}}});
    c.push_back({Nvn::Format::BGRA8_SRGB, 1, 1, {64, 128, 192, 100},
                 {{SrgbToLinear(u8c(192)), SrgbToLinear(u8c(128)), SrgbToLinear(u8c(64)), u8c(100)}}});
    // 16-bit packed, LSB-first fields.
    c.push_back({Nvn::Format::RGBA4, 2, 1, Le16({3u | 7u << 4 | 11u << 8 | 15u << 12, 1u | 2u << 4 | 3u << 8 | 4u << 12}),
                 {{3 / 15.f, 7 / 15.f, 11 / 15.f, 1.f}, {1 / 15.f, 2 / 15.f, 3 / 15.f, 4 / 15.f}}});
    c.push_back({Nvn::Format::RGB5, 1, 1, Le16({5u | 17u << 5 | 31u << 10 | 0u << 15}), {{5 / 31.f, 17 / 31.f, 1.f, 1.f}}});
    c.push_back({Nvn::Format::RGB5A1, 2, 1, Le16({5u | 17u << 5 | 30u << 10 | 1u << 15, 5u | 17u << 5 | 30u << 10}),
                 {{5 / 31.f, 17 / 31.f, 30 / 31.f, 1.f}, {5 / 31.f, 17 / 31.f, 30 / 31.f, 0.f}}});
    c.push_back({Nvn::Format::RGB565, 1, 1, Le16({21u | 50u << 5 | 9u << 11}), {{21 / 31.f, 50 / 63.f, 9 / 31.f, 1.f}}});
    c.push_back({Nvn::Format::BGR565, 1, 1, Le16({21u | 50u << 5 | 9u << 11}), {{9 / 31.f, 50 / 63.f, 21 / 31.f, 1.f}}});
    c.push_back({Nvn::Format::BGR5, 1, 1, Le16({21u | 18u << 5 | 9u << 10 | 0u << 15}), {{9 / 31.f, 18 / 31.f, 21 / 31.f, 1.f}}});
    c.push_back({Nvn::Format::BGR5A1, 2, 1, Le16({21u | 18u << 5 | 9u << 10 | 1u << 15, 21u | 18u << 5 | 9u << 10}),
                 {{9 / 31.f, 18 / 31.f, 21 / 31.f, 1.f}, {9 / 31.f, 18 / 31.f, 21 / 31.f, 0.f}}});
    c.push_back({Nvn::Format::A1BGR5, 2, 1, Le16({1u | 21u << 1 | 18u << 6 | 9u << 11, 0u | 21u << 1 | 18u << 6 | 9u << 11}),
                 {{9 / 31.f, 18 / 31.f, 21 / 31.f, 1.f}, {9 / 31.f, 18 / 31.f, 21 / 31.f, 0.f}}});
    // 32-bit packed.
    c.push_back({Nvn::Format::RGB10A2, 1, 1, Le32({1000u | 500u << 10 | 250u << 20 | 2u << 30}),
                 {{1000 / 1023.f, 500 / 1023.f, 250 / 1023.f, 2 / 3.f}}});
    // R11G11B10F: R=1.0 (exp 15), G=0.5 (exp 14), B=2.0 (exp 16, 5-bit mantissa).
    c.push_back({Nvn::Format::R11G11B10F, 1, 1, Le32({(15u << 6) | ((14u << 6) << 11) | ((16u << 5) << 22)}), {{1.f, 0.5f, 2.f, 1.f}}});
    // Block compressed: one block (4x4 texels), every texel the same.
    // BC1, c0 = 0 < c1 = 0xFFFF (3 colour mode), all indices 3 = transparent black: RGB variant has alpha forced to 1.
    const std::vector<u8> bc1_block = {0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    c.push_back({Nvn::Format::RGB_DXT1, 4, 4, bc1_block, std::vector<Texel4>(16, Texel4{0, 0, 0, 1})});
    c.push_back({Nvn::Format::RGBA_DXT1, 4, 4, bc1_block, std::vector<Texel4>(16, Texel4{0, 0, 0, 0})});
    // BC4: red0 = 255, indices 0.
    const std::vector<u8> bc4_block = {255, 0, 0, 0, 0, 0, 0, 0};
    c.push_back({Nvn::Format::RGTC1_UNORM, 4, 4, bc4_block, std::vector<Texel4>(16, Texel4{1, 0, 0, 1})});
    std::vector<u8> bc5_block = bc4_block;
    const std::vector<u8> bc5_g = {128, 0, 0, 0, 0, 0, 0, 0};
    bc5_block.insert(bc5_block.end(), bc5_g.begin(), bc5_g.end());
    c.push_back({Nvn::Format::RGTC2_UNORM, 4, 4, bc5_block, std::vector<Texel4>(16, Texel4{1, 128 / 255.f, 0, 1})});
    return c;
}

void RunSampleCase(Context& ctx, const SampleCase& sc, const DeviceTexFormat& d, const char* what) {
    ProbeResult r = ProbeImage(ctx, d.storage_image, d.storage_view, d.view_swizzle, sc.w, sc.h, sc.raw, false);
    CHECK(r.ok);
    if (!r.ok) {
        return;
    }
    for (std::size_t i = 0; i < sc.expect.size(); ++i) {
        float got[4];
        std::memcpy(got, r.texels[i].data(), 16);
        for (int ch = 0; ch < 4; ++ch) {
            const bool ok = std::fabs(got[ch] - sc.expect[i][ch]) < 2.5e-3f;
            if (!ok) {
                std::fprintf(stderr, "  %s [%s] texel %zu ch %d: got %.5f expected %.5f (image %s view %s)\n", d.fmt->name,
                             what, i, ch, got[ch], sc.expect[i][ch], Vkn(d.storage_image).c_str(), Vkn(d.storage_view).c_str());
            }
            CHECK(ok);
        }
    }
}

} // namespace

GPU_TEST(tex_format_gpu_sampling_matches_nvn_channel_semantics) {
    int run = 0;
    for (const SampleCase& sc : BuildSampleCases()) {
        const DeviceTexFormat d = ResolveDeviceFormat(ctx, static_cast<u32>(sc.format));
        CHECK(d.supported);
        if (!d.supported) {
            continue;
        }
        RunSampleCase(ctx, sc, d, "native");
        ++run;
    }
    std::printf("sampled %d native format cases\n", run);
}

GPU_TEST(tex_format_gpu_sibling_fallbacks_sample_like_native) {
    // Resolve with a fake device that lacks the optional packed formats, then run the same cases on the real GPU with
    // the sibling image format + composed swizzle: proves the channel remap, not only its bookkeeping.
    int run = 0;
    for (const SampleCase& sc : BuildSampleCases()) {
        const TexFormat* f = FindTexFormat(static_cast<u32>(sc.format));
        if (!f->Has(TexFlag::Packed) || vk::blockSize(H(f->image)) != 2) {
            continue;
        }
        FakeQuery q;
        q.astc_ldr = q.bc = true;
        q.missing.insert(f->image);
        const DeviceTexFormat d = ResolveDeviceFormat(q, f->nvn_format);
        if (!d.supported) {
            continue; // A1R5G5B5 (BGR5, BGR5A1) is mandatory in Vulkan: no fallback exists or is needed
        }
        CHECK(d.storage_image != f->image);
        RunSampleCase(ctx, sc, d, "sibling");
        ++run;
    }
    std::printf("sampled %d sibling fallback cases\n", run);
    CHECK(run >= 5);
}

GPU_TEST(tex_format_gpu_integer_alpha_one) {
    // RGBX8UI: alpha reads integer 1 (VK_COMPONENT_SWIZZLE_ONE on a UINT format), RGBA8UI keeps the stored alpha.
    for (auto [nf, alpha] : {std::pair{Nvn::Format::RGBX8UI, 1u}, std::pair{Nvn::Format::RGBA8UI, 4u}}) {
        const DeviceTexFormat d = ResolveDeviceFormat(ctx, static_cast<u32>(nf));
        CHECK(d.supported);
        ProbeResult r = ProbeImage(ctx, d.storage_image, d.storage_view, d.view_swizzle, 1, 1, {1, 2, 3, 4}, true);
        CHECK(r.ok);
        if (r.ok) {
            CHECK_EQ(r.texels[0][0], 1u);
            CHECK_EQ(r.texels[0][1], 2u);
            CHECK_EQ(r.texels[0][2], 3u);
            CHECK_EQ(r.texels[0][3], alpha);
        }
    }
}
