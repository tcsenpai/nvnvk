// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Structured record of the resource problems of draws / dispatches (a bound uniform buffer smaller than the shader may read, an
// unbound texture slot, a texture whose type the shader does not expect ...).
//
// The first version formatted one text per draw ("fragment: cbuf 3: NVN size 4536 < 65536 ...") and deduplicated by the whole
// text: the sizes are part of it and vary from draw to draw, so hundreds of distinct variants were logged at Error level (a flood
// that costs formatting, a log sink and file I/O on the replay thread). Here a problem is a small POD (kind, binding index, two
// numbers), deduplicated by (program, stage, kind, binding) - the numbers are only remembered as first / min / max - and counted
// per kind. Only kinds that can change the picture are logged (once per key); the benign one is a counter in the report.

#pragma once

#include <string>

#include "nvn_vk_types.h"

namespace NvnVk::Problems {

enum class Kind : u8 {
    /// A uniform buffer bound with fewer bytes than the shader's declared (64 KiB) array: benign unless the shader really reads past
    /// the bound size (Maxwell returns 0 there). Counter only.
    UboSmallerThanDeclared,
    /// A uniform buffer bound with fewer bytes than the end of the highest immediate-offset read of the shader (every read of the cbuf
    /// has an immediate offset; the exact, unrounded end from the translator: StageInterface::Ubo::static_end): reads past the NVN size
    /// return 0 on Maxwell, but see the neighbouring memory when robustBufferAccess2 is off (NVNVK_ROBUSTNESS2=0 or not available). `a` =
    /// bound size, `b` = read end. Counter only
    /// (the read may be on a path that is not taken).
    UboStaticOverread,
    UboUnbound,          ///< cbuf with nothing bound: the shader reads zeros
    SsboUnbound,         ///< storage buffer with nothing bound: reads/writes go to a scratch buffer
    /// A texture slot whose handle is non-zero but names no live texture (pool entry never registered, or the texture was finalized):
    /// a 1x1 zero image is bound. `a` = the handle.
    TextureUnbound,
    /// A texture slot bound with handle 0 (texture id 0 / sampler id 0 are NVN's reserved pool entries): the game means "no texture"
    /// (e.g. the coarsest levels of its bloom pyramid have no coarser level to add); the zero image gives the zero contribution the
    /// reserved descriptor gives on hardware and in Eden. Counter only.
    TextureZeroHandle,
    TextureTypeMismatch, ///< the bound view has another dimensionality than the shader samples: a 1x1 zero image is bound
    TextureNoFallback,   ///< no fallback image could be made: the descriptor is left unwritten
    ImageUnbound,        ///< storage image slot with nothing bound
    DescriptorRingFull,  ///< the descriptor ring had no room: the stage's descriptors are not written (draw garbage)
    Count,
};

struct Item {
    Kind kind{};
    u8 stage{};   ///< Shaders::StageSlot
    u16 index{};  ///< cbuf / storage buffer / texture / image slot
    u32 a{};      ///< UboSmaller: bound size; TextureTypeMismatch: shader type (TexType); TextureUnbound: the handle
    u32 b{};      ///< UboSmaller: declared size; TextureTypeMismatch: view type (TexType); TextureNoFallback: TexType
};

[[nodiscard]] constexpr bool IsBenign(Kind k) {
    return k == Kind::UboSmallerThanDeclared || k == Kind::UboStaticOverread || k == Kind::TextureZeroHandle;
}
[[nodiscard]] const char* KindName(Kind k);

/// Records one problem of one draw of the program with blob hash `program` (the low 64 bits). Cheap for a known key (thread-local
/// cache, one relaxed add); logs a new non-benign key once at Error level.
void Note(u64 program, const Item& item);

/// "cbuf 3: NVN size 4536 < 65536 bytes the shader may read" style text of one problem.
[[nodiscard]] std::string Describe(const Item& item);

/// Draws (or dispatches) that had at least one problem of that kind.
[[nodiscard]] u64 Count(Kind kind);
/// Draws with a non-benign problem.
[[nodiscard]] u64 LoudCount();
/// Multi-line section for the report: per-kind totals and the `top` most frequent distinct problems.
[[nodiscard]] std::string Report(std::size_t top = 10);

} // namespace NvnVk::Problems
