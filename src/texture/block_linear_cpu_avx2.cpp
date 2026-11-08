// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// AVX2 build of the sector kernel (only called after CpuHasAvx2()). x86 only: on other architectures this translation unit is empty and
// CpuHasAvx2() is false (block_linear_cpu.cpp), so no x86 header is reached there.
#if defined(__x86_64__) || defined(__i386__)

#include <algorithm>
#include <array>
#include <cstring>

// The AVX2 target is enabled by pragma (not by a per-file compiler flag) so that embedders that replace the file's
// COMPILE_OPTIONS (a host's CMake may do that for the whole library) cannot lose it.
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2")
#endif
#include <immintrin.h>

#include "texture/block_linear_cpu.h"

namespace NvnVk::Tex {

namespace Avx2Impl {
// One 32-byte load covers sectors s and s+1 = the same 16-byte column piece of two adjacent rows.
#define BL_KERNEL_NS Avx2Kernel
#define BL_COPY_PAIR_TO_LINEAR(sw, r0, r1)                                                            \
    do {                                                                                              \
        const __m256i v_ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sw));                  \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r0), _mm256_castsi256_si128(v_));                 \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r1), _mm256_extracti128_si256(v_, 1));            \
    } while (0)
#define BL_COPY_PAIR_FROM_LINEAR(sw, r0, r1)                                                          \
    do {                                                                                              \
        const __m256i v_ = _mm256_inserti128_si256(                                                   \
            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0))),            \
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1)), 1);                                \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sw), v_);                                      \
    } while (0)
#include "texture/block_linear_kernel.inc"
} // namespace Avx2Impl

namespace Detail {
void Avx2Deswizzle(const BlockLinearSurface& s, const u8* sw, u8* lin, const LinearLayout& l, u64 first, u64 last) {
    Avx2Impl::Avx2Kernel::RunGobs<true>(s, nullptr, sw, lin, l, first, last);
}
void Avx2Swizzle(const BlockLinearSurface& s, u8* sw, const u8* lin, const LinearLayout& l, u64 first, u64 last) {
    Avx2Impl::Avx2Kernel::RunGobs<false>(s, sw, nullptr, const_cast<u8*>(lin), l, first, last);
}
} // namespace Detail

} // namespace NvnVk::Tex

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif // x86
