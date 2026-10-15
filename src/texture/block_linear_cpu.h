// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// CPU block-linear <-> linear conversion: 16-byte sector copies (SSE2 baseline, AVX2 when the CPU has it),
// multithreaded over ranges of whole tiles. Works on the whole surface or on a range of GOBs (dirty-range uploads).

#pragma once

#include "texture/block_linear.h"

namespace NvnVk::Tex {

struct CpuConvertOptions {
    enum class Impl { Auto, Reference, Sse2, Avx2 };
    Impl impl{Impl::Auto};
    u32 threads{0}; ///< 0 = all workers of TaskPool::Global(), 1 = calling thread only
};

[[nodiscard]] bool CpuHasAvx2();

/// block-linear -> linear. `range` null = the whole surface. Returns false (after logging) for an invalid surface or an
/// unavailable implementation.
bool CpuDeswizzle(const BlockLinearSurface& s, const u8* swizzled, u8* linear, const LinearLayout& dst,
                  const GobRange* range = nullptr, const CpuConvertOptions& opt = {});
/// linear -> block-linear (the reverse; padding bytes of the swizzled surface are not written).
bool CpuSwizzle(const BlockLinearSurface& s, u8* swizzled, const u8* linear, const LinearLayout& src,
                const GobRange* range = nullptr, const CpuConvertOptions& opt = {});

namespace Detail {
// Implemented per ISA (block_linear_cpu.cpp / block_linear_cpu_avx2.cpp).
void Sse2Deswizzle(const BlockLinearSurface&, const u8*, u8*, const LinearLayout&, u64 first, u64 last);
void Sse2Swizzle(const BlockLinearSurface&, u8*, const u8*, const LinearLayout&, u64 first, u64 last);
void Avx2Deswizzle(const BlockLinearSurface&, const u8*, u8*, const LinearLayout&, u64 first, u64 last);
void Avx2Swizzle(const BlockLinearSurface&, u8*, const u8*, const LinearLayout&, u64 first, u64 last);
} // namespace Detail

} // namespace NvnVk::Tex
