// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Specialisation of translated shaders. The SPIR-V of a stage depends on exactly three things besides the blob itself:
//   * the type / integer-ness of the textures and images the shader samples through c[2] slots that the translator asks
//     about (TXQ shaders, integer images; Eden asks IsTexturePixelFormatInteger for every sampled texture),
//   * the vertex attribute data types of the generic attributes a vertex shader loads,
//   * the host profile (device features; fixed per process, part of the disk cache key instead).
// Everything else (c[0], c[2] handle *values*, user UBO contents, blend/depth/raster state, render target formats) never reaches
// the translator, so one blob normally has exactly one variant ("default": every answer is the default).

#pragma once

#include <array>
#include <compare>
#include <vector>

#include "nvn_vk_types.h"
#include "program/program_abi.h"

namespace NvnVk::Shaders {

/// Same numbering as Shader::TextureType (static_asserted in translator.cpp).
enum class TexType : u8 {
    Color1D, ColorArray1D, Color2D, ColorArray2D, Color3D, ColorCube, ColorArrayCube, Buffer, Color2DRect,
};

/// Same numbering as Shader::AttributeType.
enum class AttribType : u8 { Float, SignedInt, UnsignedInt, SignedScaled, UnsignedScaled, Disabled };

enum class QueryKind : u8 { Texture, Image, VertexAttribute };

struct QueryId {
    QueryKind kind{};
    u8 slot{};
    auto operator<=>(const QueryId&) const = default;
};

/// One answer, encoded in a byte: textures/images `type | integer << 4`, attributes the AttribType.
inline constexpr u8 EncodeTexture(TexType type, bool is_integer) {
    return static_cast<u8>(static_cast<u8>(type) | (is_integer ? 0x10u : 0u));
}
inline constexpr TexType DecodeTexType(u8 answer) { return static_cast<TexType>(answer & 0xf); }
inline constexpr bool DecodeIsInteger(u8 answer) { return (answer & 0x10) != 0; }
inline constexpr u8 kDefaultTextureAnswer = EncodeTexture(TexType::Color2D, false);
inline constexpr u8 kDefaultAttributeAnswer = static_cast<u8>(AttribType::Float);
inline constexpr u8 DefaultAnswer(QueryKind kind) {
    return kind == QueryKind::VertexAttribute ? kDefaultAttributeAnswer : kDefaultTextureAnswer;
}

/// What the draw path knows about the resource behind a texture / image slot. `valid = false`: nothing (usable) is bound; the
/// default answer is used then.
struct TextureAnswer {
    bool valid{};
    TexType type{TexType::Color2D};
    bool is_integer{};
};

/// Draw-time knowledge the specialisation key is built from. The draw path implements it (it resolves the handle of the
/// texture bound at `slot` of `stage` through the bound texture pool and describes the texture) or uses TextureQueryState.
class TextureQuery {
public:
    virtual ~TextureQuery() = default;
    virtual TextureAnswer SampledTexture(StageSlot stage, u32 slot) = 0;
    virtual TextureAnswer StorageImage(StageSlot stage, u32 slot) = 0;
};

/// Array-backed TextureQuery: the draw path (or a test) fills the slots when it binds textures.
struct TextureQueryState final : TextureQuery {
    std::array<std::array<TextureAnswer, kNumTex>, kStageSlotCount> sampled{};
    std::array<std::array<TextureAnswer, kNumImg>, kStageSlotCount> images{};
    TextureAnswer SampledTexture(StageSlot stage, u32 slot) override {
        return slot < kNumTex ? sampled[static_cast<u32>(stage)][slot] : TextureAnswer{};
    }
    TextureAnswer StorageImage(StageSlot stage, u32 slot) override {
        return slot < kNumImg ? images[static_cast<u32>(stage)][slot] : TextureAnswer{};
    }
};

/// Everything draw state contributes to shader specialisation.
struct SpecInputs {
    /// Data type of each generic vertex attribute location (from the bound NVNvertexAttribState formats);
    /// `Disabled`/unbound locations are treated as Float.
    std::array<AttribType, 32> vertex_attribute_types{};
    TextureQuery* textures{}; ///< null: every texture answers "unknown" (default)
};

} // namespace NvnVk::Shaders
