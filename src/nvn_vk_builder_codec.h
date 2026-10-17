// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// In-body encoding of the NVN builder structs ("body" builder-state mode, nvn_vk_builder_state.h).
//
// Some games (nn::gfx based ones, e.g. one that memcpy's a configured NVNtextureBuilder into a stack temporary, changes the
// size, copies it again and initialises the texture from the last copy) treat builders as plain values. A side table keyed
// by the guest address cannot follow such a copy. In body mode the layer therefore keeps the complete builder state INSIDE
// the guest struct, in its own compact encoding: a copy of the bytes is a copy of the state, exactly as with the real driver.
//
// Encoding: 4-byte header {u16 magic 0x564B, u8 version, u8 GuestType} followed by the fields, little endian, unaligned.
// Every encoding is static_assert'ed to fit the type's REAL extent (nvn_vk_real_sizes.h, the bytes the real driver itself
// writes), so the layer never writes guest memory the real driver would not write. Types whose state does not fit (window
// and event builders) or whose real struct is too small for a header (state objects, texture views) stay in side tables.
//
// Pure functions (no guest memory, no logging): unit-tested in tests/units/test_builder_codec.cpp.

#pragma once

#include <cstddef>

#include "nvn_vk_guest_structs.h"
#include "nvn_vk_real_sizes.h"

namespace NvnVk::BuilderCodec {

inline constexpr u16 kMagic = 0x564B;
inline constexpr u8 kVersion = 1;
inline constexpr std::size_t kHeaderSize = 4;

/// Codec<T>::kSize = encoded bytes (header included); Encode writes exactly kSize bytes; Decode returns false (and leaves
/// `out` untouched) when the header is not a valid header of this type and version.
template <typename T>
struct Codec;

#define NVNVK_BUILDER_CODEC(Data, Type, Size)                                                                                   \
    template <>                                                                                                             \
    struct Codec<Guest::Data> {                                                                                             \
        static constexpr GuestType kType = GuestType::Type;                                                                \
        static constexpr std::size_t kSize = Size;                                                                         \
        static_assert(kSize <= InfoOf(kType).extent, "the encoding must stay inside the real driver's extent");            \
        static void Encode(const Guest::Data& in, u8* out);                                                                \
        [[nodiscard]] static bool Decode(const u8* in, Guest::Data& out);                                                  \
    };
// sizes: header 4 + the fields listed in nvn_vk_builder_codec.cpp
NVNVK_BUILDER_CODEC(DeviceBuilderData, DeviceBuilder, 4 + 4)
NVNVK_BUILDER_CODEC(QueueBuilderData, QueueBuilder, 4 + 8 + 4 + 4 + 1 + 16 + 8 + 4)
NVNVK_BUILDER_CODEC(MemoryPoolBuilderData, MemoryPoolBuilder, 4 + 8 + 8 + 8 + 4)
NVNVK_BUILDER_CODEC(BufferBuilderData, BufferBuilder, 4 + 8 + 8 + 8 + 8)
NVNVK_BUILDER_CODEC(TextureBuilderData, TextureBuilder, 4 + 5 * 8 + 1 + 8 + 5 * 4 + 5 * 4 + 4)
NVNVK_BUILDER_CODEC(SamplerBuilderData, SamplerBuilder, 4 + 5 * 4 + 16 + 2 + 3 + 2)
#undef NVNVK_BUILDER_CODEC

template <typename T>
inline constexpr bool kHasCodec = requires { Codec<T>::kSize; };

/// True when `in` starts with a valid header of `type` (any payload).
[[nodiscard]] bool HasHeader(const u8* in, GuestType type);

} // namespace NvnVk::BuilderCodec
