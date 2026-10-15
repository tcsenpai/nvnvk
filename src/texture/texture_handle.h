// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Encoding of NVN's 64-bit texture/image/separate handles, exactly as the game's real NVN driver returns them.
//
// Ground truth = call traces of the real driver (a hook layer that records the arguments and results of every NVN call), four runs
// of the same scene, all identical:
//   nvnDeviceGetTextureHandle(dev, tex, smp): 36 distinct (tex, smp, return) triples, ALL equal
//       0x1'0000'0000 | smp << 20 | tex      e.g. (301, 256) -> 0x11000012d, (371, 266) -> 0x110a00173
//   nvnDeviceGetImageHandle(dev, tex):       tex 302 -> 0x12e, tex 304 -> 0x130  (NO bit 32)
//   nvnCommandBufferBindTexture(cb, stage, slot, handle): 34 distinct handles, every non-null one has bit 32 set
//       (the game passes the value it stored); the null/unbound handle is 0 (no bit 32)
//   nvnCommandBufferBindImage(cb, stage, slot, handle): 0x12e / 0x130 (slots 1, 2)
// nvnDeviceGetTexelFetchHandle / GetSeparateTextureHandle / GetSeparateSamplerHandle were NEVER called (they are only
// resolved through nvnDeviceGetProcAddress), so their encodings below are [INFERENCE].
//
// What the shaders see: bound-style texture instructions read a 32-bit word from c[2] (textures at
// 0x20 + 8 * slot, images at 0x120 + 8 * slot - see shader_translation_report.md section 6); only the LOW 32 bits of
// the handle are used: bits 0..19 index the texture pool (TIC), bits 20..31 the sampler pool (TSC), i.e. Eden's
// Tegra::Texture::TextureHandle {tic_id:20, tsc_id:12}. Bit 32 is invisible to the shader.
//
// Bit 32: what it is is UNKNOWN. Evidence: set on every combined texture handle (and nothing else observed), clear
// on image handles and on the null handle. It is consistent with a "this is a texture handle (not an image
// handle)" tag the driver's debug layer / BindTexture can check, or with a "valid" marker; nothing in the traces
// distinguishes the two. The code keeps it as an opaque flag that round-trips (HandleParts::upper).
// Because the game stores the 64-bit value and hands it back to BindTexture/DrawTexture, the host must return the
// same value (bit 32 included) and ignore bit 32 when resolving. nvn_vk_objects.h (kHandleSamplerShift) and
// api/nvn_vk_api_device.cpp currently return the value WITHOUT bit 32: a discrepancy, harmless for the shader path
// (low 32 bits equal) but visible to the game if it ever compares/validates handles.

#pragma once

#include "nvn_vk_types.h"

namespace NvnVk::Tex {

inline constexpr u32 kHandleTextureBits = 20;
inline constexpr u32 kHandleSamplerBits = 12;
inline constexpr u64 kHandleTextureMask = (1ull << kHandleTextureBits) - 1;
inline constexpr u64 kHandleSamplerMask = (1ull << kHandleSamplerBits) - 1;
/// Bit 32 of texture handles (opaque flag, see above).
inline constexpr u64 kTextureHandleFlag = 1ull << 32;

/// Offsets of the handle slots inside the per-stage driver constant buffer c[2] (what the shaders read).
inline constexpr u32 kHandleCbufTextureBase = 0x20;  ///< BindTexture(stage, slot < 32): 0x20 + 8 * slot (measured)
inline constexpr u32 kHandleCbufImageBase = 0x120;   ///< BindImage slot 1 -> 0x128, slot 2 -> 0x130 (two data points)
inline constexpr u32 kHandleCbufStride = 8;

/// Decoded handle. `upper` = handle >> 32 (bit 0 is the flag above); round-trips every 64-bit value.
struct HandleParts {
    u32 texture_id{}; ///< 20 bits: texture pool descriptor index
    u32 sampler_id{}; ///< 12 bits: sampler pool descriptor index (0 for image/texel-fetch/separate-texture)
    u32 upper{};      ///< bits 32..63

    [[nodiscard]] constexpr bool Flag32() const { return (upper & 1u) != 0; }
    constexpr bool operator==(const HandleParts&) const = default;
};

/// nvnDeviceGetTextureHandle(tex, smp). [OBSERVED]
[[nodiscard]] constexpr u64 MakeTextureHandle(u32 texture_id, u32 sampler_id) {
    return kTextureHandleFlag | ((sampler_id & kHandleSamplerMask) << kHandleTextureBits) |
           (texture_id & kHandleTextureMask);
}
/// nvnDeviceGetImageHandle(tex): the bare texture id. [OBSERVED: 302 -> 0x12e, 304 -> 0x130]
[[nodiscard]] constexpr u64 MakeImageHandle(u32 texture_id) {
    return texture_id & kHandleTextureMask;
}
/// nvnDeviceGetTexelFetchHandle(tex): a NVNtextureHandle without sampler = the combined encoding with sampler 0.
/// [INFERENCE] same return type as GetTextureHandle (consumed by BindTexture), the sampler is irrelevant for
/// fetches; whether the driver really sets bit 32 here is unobserved (the shader-visible low word is the same).
[[nodiscard]] constexpr u64 MakeTexelFetchHandle(u32 texture_id) {
    return kTextureHandleFlag | (texture_id & kHandleTextureMask);
}
/// nvnDeviceGetSeparateTextureHandle(tex). [INFERENCE] texture id in the low bits with the texture tag; a shader
/// that combines a separate texture and sampler ORs the two c[2] words (Eden: lhs | rhs), so the low word must be
/// the plain texture id.
[[nodiscard]] constexpr u64 MakeSeparateTextureHandle(u32 texture_id) {
    return kTextureHandleFlag | (texture_id & kHandleTextureMask);
}
/// nvnDeviceGetSeparateSamplerHandle(smp). [INFERENCE] sampler id in the TSC bits (<< 20), no texture tag.
[[nodiscard]] constexpr u64 MakeSeparateSamplerHandle(u32 sampler_id) {
    return (sampler_id & kHandleSamplerMask) << kHandleTextureBits;
}
/// The word a shader gets by combining a separate texture and a separate sampler handle (OR of the low words).
[[nodiscard]] constexpr u32 CombineSeparateHandles(u64 separate_texture, u64 separate_sampler) {
    return static_cast<u32>(separate_texture | separate_sampler);
}

[[nodiscard]] constexpr HandleParts SplitTextureHandle(u64 handle) {
    return HandleParts{static_cast<u32>(handle & kHandleTextureMask),
                       static_cast<u32>((handle >> kHandleTextureBits) & kHandleSamplerMask),
                       static_cast<u32>(handle >> 32)};
}
/// Inverse of SplitTextureHandle (lossless).
[[nodiscard]] constexpr u64 JoinTextureHandle(const HandleParts& parts) {
    return (static_cast<u64>(parts.upper) << 32) | ((parts.sampler_id & kHandleSamplerMask) << kHandleTextureBits) |
           (parts.texture_id & kHandleTextureMask);
}

/// The 32-bit word a shader reads from c[2] for `handle` (bit 32 and above are not stored where shaders look).
[[nodiscard]] constexpr u32 ShaderHandleWord(u64 handle) {
    return static_cast<u32>(handle);
}

// ---- traced values (static ground truth) --------------------------------------------------------------
static_assert(MakeTextureHandle(301, 256) == 0x11000012dull);
static_assert(MakeTextureHandle(294, 256) == 0x110000126ull);
static_assert(MakeTextureHandle(289, 258) == 0x110200121ull);
static_assert(MakeTextureHandle(371, 266) == 0x110a00173ull);
static_assert(MakeTextureHandle(372, 258) == 0x110200174ull);
static_assert(MakeImageHandle(302) == 0x12eull);
static_assert(MakeImageHandle(304) == 0x130ull);
static_assert(SplitTextureHandle(0x11000012dull) == HandleParts{301, 256, 1});
static_assert(JoinTextureHandle(SplitTextureHandle(0xDEADBEEFCAFEF00Dull)) == 0xDEADBEEFCAFEF00Dull);

} // namespace NvnVk::Tex
