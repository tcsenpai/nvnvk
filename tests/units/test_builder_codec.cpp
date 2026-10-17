// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Pure tests of the in-body builder encoding (nvn_vk_builder_codec.h): every builder round-trips through its encoding, the
// encoding never writes past its size (which is within the real driver's extent), a memcpy of the bytes carries the complete
// state (the reason the encoding exists), headers of other types / versions / garbage are rejected.

#include <array>
#include <cstring>
#include <vector>

#include "nvn_vk_builder_codec.h"
#include "test_framework.h"

using namespace NvnVk;
namespace BC = NvnVk::BuilderCodec;

namespace {

constexpr u8 kGuard = 0xEE;

/// Encodes `in` into a buffer of the type's REAL extent + 16 guard bytes; checks the bytes past kSize are untouched.
template <typename T>
std::vector<u8> EncodeChecked(const T& in) {
    using C = BC::Codec<T>;
    std::vector<u8> buf(InfoOf(C::kType).extent + 16, kGuard);
    C::Encode(in, buf.data());
    for (std::size_t i = C::kSize; i < buf.size(); ++i) {
        CHECK_EQ(buf[i], kGuard);
    }
    // the last encoded byte is really written (kSize is not larger than what Encode produces): a second encode over another
    // guard value changes the byte at kSize-1 only if Encode reaches it, which it must, since kSize is the exact sum of fields
    std::vector<u8> buf2(buf.size(), 0x11);
    C::Encode(in, buf2.data());
    CHECK(std::memcmp(buf.data(), buf2.data(), C::kSize) == 0);
    return buf;
}

Guest::TextureBuilderData SampleTexture() {
    Guest::TextureBuilderData t{};
    t.device = 0x213bc26020;
    t.pool = 0x213bc30e78;
    t.offset = 0x1950000;
    t.stride = 0x20;
    t.packaged_data = 0x1234567890;
    t.has_packaged_layout = true;
    for (int i = 0; i < 8; ++i) t.packaged_layout[i] = static_cast<u8>(0xA0 + i);
    t.width = 1920;
    t.height = 1080;
    t.depth = 1;
    t.levels = 11;
    t.samples = 0;
    t.target = 1;
    t.format = 0x35;
    t.flags = 0xc;
    t.ds_mode = 1;
    t.gl_name = 77;
    t.swizzle[0] = 2;
    t.swizzle[1] = 3;
    t.swizzle[2] = 4;
    t.swizzle[3] = 5;
    return t;
}

bool SameTexture(const Guest::TextureBuilderData& a, const Guest::TextureBuilderData& b) {
    return a.device == b.device && a.pool == b.pool && a.offset == b.offset && a.stride == b.stride &&
           a.packaged_data == b.packaged_data && a.has_packaged_layout == b.has_packaged_layout &&
           std::memcmp(a.packaged_layout, b.packaged_layout, 8) == 0 && a.width == b.width && a.height == b.height &&
           a.depth == b.depth && a.levels == b.levels && a.samples == b.samples && a.target == b.target && a.format == b.format &&
           a.flags == b.flags && a.ds_mode == b.ds_mode && a.gl_name == b.gl_name && std::memcmp(a.swizzle, b.swizzle, 4) == 0;
}

} // namespace

TEST(BuilderCodecSizesFitRealExtents) {
    CHECK(BC::Codec<Guest::DeviceBuilderData>::kSize <= 0x18);
    CHECK(BC::Codec<Guest::QueueBuilderData>::kSize <= 0x3c);
    CHECK(BC::Codec<Guest::MemoryPoolBuilderData>::kSize <= 0x40);
    CHECK(BC::Codec<Guest::BufferBuilderData>::kSize <= 0x28);
    CHECK(BC::Codec<Guest::TextureBuilderData>::kSize <= 0x68);
    CHECK(BC::Codec<Guest::SamplerBuilderData>::kSize <= 0x30);
    CHECK(!BC::kHasCodec<Guest::WindowBuilderData>);
    CHECK(!BC::kHasCodec<Guest::EventBuilderData>);
    CHECK(!BC::kHasCodec<Guest::TextureViewData>);
    CHECK(!BC::kHasCodec<Guest::BlendStateData>);
}

TEST(BuilderCodecTextureRoundTripAndCopy) {
    const Guest::TextureBuilderData t = SampleTexture();
    std::vector<u8> body = EncodeChecked(t);
    Guest::TextureBuilderData out{};
    CHECK(BC::Codec<Guest::TextureBuilderData>::Decode(body.data(), out));
    CHECK(SameTexture(t, out));

    // the game's pattern: memcpy the configured builder, change the size in the copy, copy again, initialise from the last copy
    std::vector<u8> copy1(body.size(), 0), copy2(body.size(), 0);
    std::memcpy(copy1.data(), body.data(), InfoOf(GuestType::TextureBuilder).extent);
    Guest::TextureBuilderData c{};
    CHECK(BC::Codec<Guest::TextureBuilderData>::Decode(copy1.data(), c));
    c.width = 1280;
    c.height = 720;
    BC::Codec<Guest::TextureBuilderData>::Encode(c, copy1.data());
    std::memcpy(copy2.data(), copy1.data(), InfoOf(GuestType::TextureBuilder).extent);
    Guest::TextureBuilderData last{};
    CHECK(BC::Codec<Guest::TextureBuilderData>::Decode(copy2.data(), last));
    CHECK_EQ(last.width, 1280);
    CHECK_EQ(last.height, 720);
    CHECK_EQ(last.format, 0x35u);
    CHECK_EQ(last.flags, 0xcu);
    CHECK_EQ(last.pool, t.pool);
    // the source is unaffected by the change of the copy
    Guest::TextureBuilderData src{};
    CHECK(BC::Codec<Guest::TextureBuilderData>::Decode(body.data(), src));
    CHECK_EQ(src.width, 1920);
}

TEST(BuilderCodecOtherBuildersRoundTrip) {
    {
        Guest::QueueBuilderData q{};
        q.device = 0x1000;
        q.flags = 3;
        q.priority = 100;
        q.set_mask = Guest::QueueSet::Command | Guest::QueueSet::Control;
        q.command_memory_size = 0x100000;
        q.compute_memory_size = 0x40000;
        q.control_memory_size = 0x80000;
        q.command_flush_threshold = 0x8000;
        q.queue_memory = 0x2000000;
        q.queue_memory_size = 0x1ca000;
        const auto body = EncodeChecked(q);
        Guest::QueueBuilderData o{};
        CHECK(BC::Codec<Guest::QueueBuilderData>::Decode(body.data(), o));
        CHECK(o.device == q.device && o.flags == q.flags && o.priority == q.priority && o.set_mask == q.set_mask &&
              o.command_memory_size == q.command_memory_size && o.compute_memory_size == q.compute_memory_size &&
              o.control_memory_size == q.control_memory_size && o.command_flush_threshold == q.command_flush_threshold &&
              o.queue_memory == q.queue_memory && o.queue_memory_size == q.queue_memory_size);
    }
    {
        Guest::MemoryPoolBuilderData p{0x1000, 0x80000000, 0x400000, 0x9};
        const auto body = EncodeChecked(p);
        Guest::MemoryPoolBuilderData o{};
        CHECK(BC::Codec<Guest::MemoryPoolBuilderData>::Decode(body.data(), o));
        CHECK(o.device == p.device && o.storage == p.storage && o.size == p.size && o.flags == p.flags);
    }
    {
        Guest::BufferBuilderData b{0x1000, 0x2000, -16, 0x300};
        const auto body = EncodeChecked(b);
        Guest::BufferBuilderData o{};
        CHECK(BC::Codec<Guest::BufferBuilderData>::Decode(body.data(), o));
        CHECK(o.device == b.device && o.pool == b.pool && o.offset == b.offset && o.size == b.size);
    }
    {
        Guest::DeviceBuilderData d{0x15};
        const auto body = EncodeChecked(d);
        Guest::DeviceBuilderData o{};
        CHECK(BC::Codec<Guest::DeviceBuilderData>::Decode(body.data(), o));
        CHECK_EQ(o.flags, 0x15u);
    }
    {
        Guest::SamplerBuilderData s{};
        s.lod_bias = -0.5f;
        s.lod_min = 1.0f;
        s.lod_max = 1000.0f;
        s.lod_snap = 0.25f;
        s.max_anisotropy = 16.0f;
        s.border[0] = 0x3f800000;
        s.border[3] = 0xffffffff;
        s.min_filter = 6;
        s.mag_filter = 2;
        s.wrap[0] = 1;
        s.wrap[1] = 7;
        s.wrap[2] = 4;
        s.compare_mode = 1;
        s.compare_func = 8; // ALWAYS: the largest compare function
        s.reduction = 2;
        s.border_kind = 2;
        const auto body = EncodeChecked(s);
        Guest::SamplerBuilderData o{};
        CHECK(BC::Codec<Guest::SamplerBuilderData>::Decode(body.data(), o));
        CHECK(o.lod_bias == s.lod_bias && o.lod_min == s.lod_min && o.lod_max == s.lod_max && o.lod_snap == s.lod_snap &&
              o.max_anisotropy == s.max_anisotropy && std::memcmp(o.border, s.border, 16) == 0 && o.min_filter == s.min_filter &&
              o.mag_filter == s.mag_filter && std::memcmp(o.wrap, s.wrap, 3) == 0 && o.compare_mode == s.compare_mode &&
              o.compare_func == s.compare_func && o.reduction == s.reduction && o.border_kind == s.border_kind);
    }
}

TEST(BuilderCodecRejectsForeignBodies) {
    const auto body = EncodeChecked(SampleTexture());
    Guest::TextureBuilderData out{};
    out.width = 42;
    // a texture builder body is not a buffer builder
    Guest::BufferBuilderData b{};
    CHECK(!BC::Codec<Guest::BufferBuilderData>::Decode(body.data(), b));
    // garbage / zeroed / the real driver's own layout (never starts with the magic) are rejected and leave `out` alone
    std::array<u8, 0x68> zero{};
    CHECK(!BC::Codec<Guest::TextureBuilderData>::Decode(zero.data(), out));
    CHECK_EQ(out.width, 42);
    std::vector<u8> wrong_version = body;
    wrong_version[2] = static_cast<u8>(BC::kVersion + 1);
    CHECK(!BC::Codec<Guest::TextureBuilderData>::Decode(wrong_version.data(), out));
    CHECK_EQ(out.width, 42);
    CHECK(BC::HasHeader(body.data(), GuestType::TextureBuilder));
    CHECK(!BC::HasHeader(body.data(), GuestType::QueueBuilder));
}
