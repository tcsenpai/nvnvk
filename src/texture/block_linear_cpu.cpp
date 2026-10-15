// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "texture/block_linear_cpu.h"

#include <algorithm>
#include <array>
#include <cstring>

#include <emmintrin.h>

#include "nvn_vk_log.h"
#include "texture/thread_pool.h"

namespace NvnVk::Tex {

namespace Sse2Impl {
#define BL_KERNEL_NS Sse2Kernel
#define BL_COPY_PAIR_TO_LINEAR(sw, r0, r1)                                                            \
    do {                                                                                              \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r0), _mm_loadu_si128(reinterpret_cast<const __m128i*>(sw)));      \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(r1), _mm_loadu_si128(reinterpret_cast<const __m128i*>((sw) + 16))); \
    } while (0)
#define BL_COPY_PAIR_FROM_LINEAR(sw, r0, r1)                                                          \
    do {                                                                                              \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sw), _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0)));      \
        _mm_storeu_si128(reinterpret_cast<__m128i*>((sw) + 16), _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1))); \
    } while (0)
#include "texture/block_linear_kernel.inc"
#undef BL_KERNEL_NS
#undef BL_COPY_PAIR_TO_LINEAR
#undef BL_COPY_PAIR_FROM_LINEAR
} // namespace Sse2Impl

namespace Detail {
void Sse2Deswizzle(const BlockLinearSurface& s, const u8* sw, u8* lin, const LinearLayout& l, u64 first, u64 last) {
    Sse2Impl::Sse2Kernel::RunGobs<true>(s, nullptr, sw, lin, l, first, last);
}
void Sse2Swizzle(const BlockLinearSurface& s, u8* sw, const u8* lin, const LinearLayout& l, u64 first, u64 last) {
    Sse2Impl::Sse2Kernel::RunGobs<false>(s, sw, nullptr, const_cast<u8*>(lin), l, first, last);
}
} // namespace Detail

bool CpuHasAvx2() {
    static const bool has = __builtin_cpu_supports("avx2");
    return has;
}

namespace {

constexpr u64 kChunkBytes = 1u << 20; // work unit per task: ~1 MiB of swizzled data (rounded to whole tiles)

using DeswizzleFn = void (*)(const BlockLinearSurface&, const u8*, u8*, const LinearLayout&, u64, u64);
using SwizzleFn = void (*)(const BlockLinearSurface&, u8*, const u8*, const LinearLayout&, u64, u64);

CpuConvertOptions::Impl Resolve(CpuConvertOptions::Impl impl) {
    if (impl == CpuConvertOptions::Impl::Auto) {
        return CpuHasAvx2() ? CpuConvertOptions::Impl::Avx2 : CpuConvertOptions::Impl::Sse2;
    }
    return impl;
}

bool Validate(const BlockLinearSurface& s, const char* what) {
    if (!s.Valid()) {
        NVNVK_LOG_ERROR("%s: invalid block-linear surface %ux%ux%u bpb %u tile %u/%u", what, s.width_blocks,
                        s.height_blocks, s.depth, s.bytes_per_block, s.tile_h_log2, s.tile_d_log2);
        return false;
    }
    return true;
}

GobRange Clamp(const BlockLinearSurface& s, const GobRange* r) {
    const u64 total = s.TotalGobs();
    if (!r) {
        return {0, total};
    }
    const u64 first = std::min(r->first, total);
    const u64 end = std::min(r->first + r->count, total);
    return {first, end - first};
}

template <class Fn, class Call>
void Parallel(const BlockLinearSurface& s, const GobRange& r, u32 threads, Call&& call) {
    if (r.count == 0) {
        return;
    }
    const u64 per_tile = s.GobsPerTile();
    u64 chunk_gobs = std::max<u64>(per_tile, (kChunkBytes / kGobBytes) / per_tile * per_tile);
    const u64 end = r.first + r.count;
    const u64 chunks = (r.count + chunk_gobs - 1) / chunk_gobs;
    if (threads == 1 || chunks == 1) {
        call(r.first, end);
        return;
    }
    TaskPool::Global().Run(
        chunks,
        [&](std::size_t i) {
            const u64 a = r.first + i * chunk_gobs;
            call(a, std::min(end, a + chunk_gobs));
        },
        threads);
}

} // namespace

bool CpuDeswizzle(const BlockLinearSurface& s, const u8* swizzled, u8* linear, const LinearLayout& dst,
                  const GobRange* range, const CpuConvertOptions& opt) {
    if (!Validate(s, "CpuDeswizzle")) {
        return false;
    }
    const GobRange r = Clamp(s, range);
    const auto impl = Resolve(opt.impl);
    if (impl == CpuConvertOptions::Impl::Reference) {
        ReferenceDeswizzle(s, swizzled, linear, dst, &r);
        return true;
    }
    DeswizzleFn fn = &Detail::Sse2Deswizzle;
    if (impl == CpuConvertOptions::Impl::Avx2) {
        if (!CpuHasAvx2()) {
            NVNVK_LOG_ERROR("CpuDeswizzle: AVX2 requested but the CPU has none");
            return false;
        }
        fn = &Detail::Avx2Deswizzle;
    }
    Parallel<DeswizzleFn>(s, r, opt.threads, [&](u64 a, u64 b) { fn(s, swizzled, linear, dst, a, b); });
    return true;
}

bool CpuSwizzle(const BlockLinearSurface& s, u8* swizzled, const u8* linear, const LinearLayout& src,
                const GobRange* range, const CpuConvertOptions& opt) {
    if (!Validate(s, "CpuSwizzle")) {
        return false;
    }
    const GobRange r = Clamp(s, range);
    const auto impl = Resolve(opt.impl);
    if (impl == CpuConvertOptions::Impl::Reference) {
        ReferenceSwizzle(s, swizzled, linear, src, &r);
        return true;
    }
    SwizzleFn fn = &Detail::Sse2Swizzle;
    if (impl == CpuConvertOptions::Impl::Avx2) {
        if (!CpuHasAvx2()) {
            NVNVK_LOG_ERROR("CpuSwizzle: AVX2 requested but the CPU has none");
            return false;
        }
        fn = &Detail::Avx2Swizzle;
    }
    Parallel<SwizzleFn>(s, r, opt.threads, [&](u64 a, u64 b) { fn(s, swizzled, linear, src, a, b); });
    return true;
}

} // namespace NvnVk::Tex
