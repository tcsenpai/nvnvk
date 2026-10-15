// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Independent CPU ASTC LDR decoder, used ONLY by the tests as ground truth for the GPU kernel. Written from the
// Khronos Data Format Specification (ASTC chapter, 2D LDR profile), deliberately NOT derived from the GPU shader
// (different structure: scalar bit reader, enumerated block-mode table, table-free BISE decoding) and validated
// against ARM's astcenc (Apache-2.0) used as an external oracle during development (see notes).
//
// Decoding contract (identical to the GPU kernel, see astc_decoder.h):
//  * LDR: 16 bit interpolation result C = (C0*(64-w) + C1*w + 32) >> 6 with C0/C1 = endpoint*257; output byte =
//    round(C / 257) = (C + 128) / 257 for all four channels (== the 16-bit UNORM value rounded to 8 bit).
//  * sRGB: RGB endpoints are (e << 8) | 0x80, output RGB byte = C >> 8 (spec: "top 8 bits"), alpha is linear and
//    handled as in LDR.
//  * Anything the LDR profile cannot decode (invalid block, HDR void-extent) yields the spec error colour
//    magenta (255,0,255,255); an HDR colour endpoint mode makes every texel of THAT partition magenta.

#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace NvnVk::Tex::AstcRef {

enum class Status {
    Ok,           ///< valid LDR block
    Invalid,      ///< reserved/illegal encoding -> all texels error colour
    HdrVoidExtent ///< void extent with the HDR flag -> all texels error colour
};

struct BlockInfo {
    Status status{Status::Invalid};
    bool void_extent{};
    bool has_hdr_partition{}; ///< at least one partition uses an HDR endpoint mode (those texels are magenta)
    unsigned partitions{};
    bool dual_plane{};
    unsigned grid_w{}, grid_h{};
    unsigned weight_range_index{}; ///< index into the BISE range table (1 = 2 values .. 12 = 32 values)
    unsigned color_range_index{};
    unsigned color_values{};  ///< number of colour endpoint integers
    unsigned weight_count{};  ///< number of weight integers (grid_w*grid_h*planes)
    unsigned cem[4]{};
};

namespace detail {

struct Bits {
    std::uint8_t b[16]{};
    unsigned Get(unsigned pos) const { return pos < 128 ? (b[pos >> 3] >> (pos & 7)) & 1u : 0u; }
    unsigned Field(unsigned pos, unsigned n) const {
        unsigned v = 0;
        for (unsigned i = 0; i < n; ++i) v |= Get(pos + i) << i;
        return v;
    }
};

// One BISE range: levels = (trit ? 3 : quint ? 5 : 1) << bits.
struct Range {
    unsigned bits;
    unsigned kind; ///< 0 plain, 1 quint, 2 trit
    unsigned levels;
};
inline constexpr Range kRanges[] = {
    {0, 0, 1},  {1, 0, 2},  {0, 2, 3},  {2, 0, 4},  {0, 1, 5},  {1, 2, 6},   {3, 0, 8},   {1, 1, 10},
    {2, 2, 12}, {4, 0, 16}, {2, 1, 20}, {3, 2, 24}, {5, 0, 32}, {3, 1, 40},  {4, 2, 48},  {6, 0, 64},
    {4, 1, 80}, {5, 2, 96}, {7, 0, 128}, {5, 1, 160}, {6, 2, 192}, {8, 0, 256},
};
inline constexpr unsigned kNumRanges = sizeof(kRanges) / sizeof(kRanges[0]);

/// Number of bits to store `n` BISE values of the given range.
inline unsigned IseBits(unsigned range, unsigned n) {
    const Range& r = kRanges[range];
    unsigned total = r.bits * n;
    if (r.kind == 2) total += (8 * n + 4) / 5;
    if (r.kind == 1) total += (7 * n + 2) / 3;
    return total;
}

/// Reads one bit stream (lsb first) from `get(i)` limited to `limit` bits (reads beyond the limit give 0).
struct Stream {
    const Bits* src;
    unsigned base;      ///< first bit position inside the block
    unsigned limit;     ///< number of valid bits
    bool reversed;      ///< weights: stream bit i is block bit 127 - i
    unsigned pos{0};
    unsigned Take(unsigned n) {
        unsigned v = 0;
        for (unsigned i = 0; i < n; ++i, ++pos) {
            unsigned bit = 0;
#ifdef ASTC_REF_READ_PAST_END // oracle cross-check only: astcenc reads the neighbouring field instead of zeros
            const bool in_range = !reversed || pos < limit;
#else
            const bool in_range = pos < limit;
#endif
            if (in_range) bit = reversed ? src->Get(127 - (base + pos)) : src->Get(base + pos);
            v |= bit << i;
        }
        return v;
    }
};

/// Decodes `count` values: out_bits[i] = the raw low bits, out_tq[i] = trit/quint digit.
inline void DecodeIse(Stream& s, unsigned range, unsigned count, unsigned* out_bits, unsigned* out_tq) {
    const Range& r = kRanges[range];
    unsigned i = 0;
    if (r.kind == 0) {
        for (; i < count; ++i) {
            out_bits[i] = s.Take(r.bits);
            out_tq[i] = 0;
        }
        return;
    }
    if (r.kind == 2) { // 5 trits in 8 bits, interleaved with 5 bit fields
        while (i < count) {
            unsigned m[5], t[5];
            unsigned T = 0;
            m[0] = s.Take(r.bits);
            T |= s.Take(2) << 0;
            m[1] = s.Take(r.bits);
            T |= s.Take(2) << 2;
            m[2] = s.Take(r.bits);
            T |= s.Take(1) << 4;
            m[3] = s.Take(r.bits);
            T |= s.Take(2) << 5;
            m[4] = s.Take(r.bits);
            T |= s.Take(1) << 7;
            auto bit = [](unsigned v, unsigned k) { return (v >> k) & 1u; };
            unsigned C;
            if (((T >> 2) & 7) == 7) {
                C = (((T >> 5) & 7) << 2) | (T & 3);
                t[4] = 2;
                t[3] = 2;
            } else {
                C = T & 0x1F;
                if (((T >> 5) & 3) == 3) {
                    t[4] = 2;
                    t[3] = bit(T, 7);
                } else {
                    t[4] = bit(T, 7);
                    t[3] = (T >> 5) & 3;
                }
            }
            if ((C & 3) == 3) {
                t[2] = 2;
                t[1] = bit(C, 4);
                t[0] = (bit(C, 3) << 1) | (bit(C, 2) & (bit(C, 3) ^ 1));
            } else if (((C >> 2) & 3) == 3) {
                t[2] = 2;
                t[1] = 2;
                t[0] = C & 3;
            } else {
                t[2] = bit(C, 4);
                t[1] = (C >> 2) & 3;
                t[0] = (bit(C, 1) << 1) | (bit(C, 0) & (bit(C, 1) ^ 1));
            }
            for (unsigned k = 0; k < 5 && i < count; ++k, ++i) {
                out_bits[i] = m[k];
                out_tq[i] = t[k];
            }
        }
        return;
    }
    while (i < count) { // 3 quints in 7 bits
        unsigned m[3], q[3];
        unsigned Q = 0;
        m[0] = s.Take(r.bits);
        Q |= s.Take(3) << 0;
        m[1] = s.Take(r.bits);
        Q |= s.Take(2) << 3;
        m[2] = s.Take(r.bits);
        Q |= s.Take(2) << 5;
        auto bit = [](unsigned v, unsigned k) { return (v >> k) & 1u; };
        if (((Q >> 1) & 3) == 3 && ((Q >> 5) & 3) == 0) {
            q[2] = (bit(Q, 0) << 2) | ((bit(Q, 4) & (bit(Q, 0) ^ 1)) << 1) | (bit(Q, 3) & (bit(Q, 0) ^ 1));
            q[1] = 4;
            q[0] = 4;
        } else {
            unsigned C;
            if (((Q >> 1) & 3) == 3) {
                q[2] = 4;
                C = (((Q >> 3) & 3) << 3) | ((((Q >> 5) & 3) ^ 3) << 1) | bit(Q, 0);
            } else {
                q[2] = (Q >> 5) & 3;
                C = Q & 0x1F;
            }
            if ((C & 7) == 5) {
                q[1] = 4;
                q[0] = (C >> 3) & 3;
            } else {
                q[1] = (C >> 3) & 3;
                q[0] = C & 7;
            }
        }
        for (unsigned k = 0; k < 3 && i < count; ++k, ++i) {
            out_bits[i] = m[k];
            out_tq[i] = q[k];
        }
    }
}

inline unsigned ReplicateToBits(unsigned v, unsigned from, unsigned to) {
    if (from == 0) return 0;
    unsigned out = 0;
    int shift = static_cast<int>(to) - static_cast<int>(from);
    for (; shift > -static_cast<int>(from); shift -= static_cast<int>(from)) {
        out |= shift >= 0 ? v << shift : v >> -shift;
    }
    return out & ((1u << to) - 1);
}

/// Endpoint value (0..255) of a colour BISE value.
inline unsigned UnquantColor(unsigned range, unsigned bits_v, unsigned tq) {
    const Range& r = kRanges[range];
    if (r.kind == 0) return ReplicateToBits(bits_v, r.bits, 8);
    const unsigned a = bits_v & 1;
    const unsigned A = a ? 0x1FF : 0;
    const unsigned n = r.bits;
    const unsigned rest = bits_v >> 1; // bits b, c, d, e, f (low to high)
    unsigned B = 0, C = 0;
    auto bt = [&](unsigned k) { return (rest >> k) & 1u; };
    if (r.kind == 2) {
        switch (n) {
        case 1: C = 204; B = 0; break;
        case 2: C = 93; B = (bt(0) << 8) | (bt(0) << 4) | (bt(0) << 2) | (bt(0) << 1); break;
        case 3: C = 44; B = (bt(1) << 8) | (bt(0) << 7) | (bt(1) << 3) | (bt(0) << 2) | (bt(1) << 1) | bt(0); break;
        case 4: C = 22; B = (bt(2) << 8) | (bt(1) << 7) | (bt(0) << 6) | (bt(2) << 2) | (bt(1) << 1) | bt(0); break;
        case 5: C = 11; B = (bt(3) << 8) | (bt(2) << 7) | (bt(1) << 6) | (bt(0) << 5) | (bt(3) << 1) | bt(2); break;
        case 6: C = 5; B = (bt(4) << 8) | (bt(3) << 7) | (bt(2) << 6) | (bt(1) << 5) | (bt(0) << 4) | bt(4); break;
        }
    } else {
        switch (n) {
        case 1: C = 113; B = 0; break;
        case 2: C = 54; B = (bt(0) << 8) | (bt(0) << 3) | (bt(0) << 2); break;
        case 3: C = 26; B = (bt(1) << 8) | (bt(0) << 7) | (bt(1) << 2) | (bt(0) << 1) | bt(1); break;
        case 4: C = 13; B = (bt(2) << 8) | (bt(1) << 7) | (bt(0) << 6) | (bt(2) << 1) | bt(1); break;
        case 5: C = 6; B = (bt(3) << 8) | (bt(2) << 7) | (bt(1) << 6) | (bt(0) << 5) | bt(3); break;
        }
    }
    unsigned T = tq * C + B;
    T ^= A;
    return (A & 0x80) | (T >> 2);
}

/// Weight value 0..64 of a weight BISE value.
inline unsigned UnquantWeight(unsigned range, unsigned bits_v, unsigned tq) {
    const Range& r = kRanges[range];
    unsigned w;
    if (r.kind == 0) {
        w = ReplicateToBits(bits_v, r.bits, 6);
    } else if (r.bits == 0) {
        w = r.kind == 2 ? tq * 32 : tq * 16;
        return w; // 0/32/64 and 0/16/32/48/64 are final values
    } else {
        const unsigned a = bits_v & 1;
        const unsigned A = a ? 0x7F : 0;
        const unsigned rest = bits_v >> 1;
        unsigned B = 0, C = 0;
        auto bt = [&](unsigned k) { return (rest >> k) & 1u; };
        if (r.kind == 2) {
            if (r.bits == 1) { C = 50; B = 0; }
            if (r.bits == 2) { C = 23; B = (bt(0) << 6) | (bt(0) << 2) | bt(0); }
            if (r.bits == 3) { C = 11; B = (bt(1) << 6) | (bt(0) << 5) | (bt(1) << 1) | bt(0); }
        } else {
            if (r.bits == 1) { C = 28; B = 0; }
            if (r.bits == 2) { C = 13; B = (bt(0) << 6) | (bt(0) << 1); }
        }
        unsigned T = tq * C + B;
        T ^= A;
        w = (A & 0x20) | (T >> 2);
    }
    return w > 32 ? w + 1 : w;
}

inline unsigned Hash52(unsigned p) {
    p ^= p >> 15; p -= p << 17; p += p << 7; p += p << 4;
    p ^= p >> 5;  p += p << 16; p ^= p >> 7; p ^= p >> 3;
    p ^= p << 6;  p ^= p >> 17;
    return p;
}

inline unsigned PartitionOf(unsigned seed, unsigned x, unsigned y, unsigned count, unsigned bw, unsigned bh) {
    if (count == 1) return 0;
    if (bw * bh < 32) { x <<= 1; y <<= 1; }
    seed += (count - 1) * 1024;
    const unsigned rnum = Hash52(seed);
    unsigned s[8];
    for (unsigned i = 0; i < 8; ++i) {
        s[i] = (rnum >> (4 * i)) & 0xF;
        s[i] *= s[i];
    }
    const unsigned sa = (seed & 1) ? ((seed & 2) ? 4u : 5u) : (count == 3 ? 6u : 5u);
    const unsigned sb = (seed & 1) ? (count == 3 ? 6u : 5u) : ((seed & 2) ? 4u : 5u);
    unsigned v[4];
    for (unsigned i = 0; i < 4; ++i) {
        v[i] = ((s[2 * i] >> sa) * x + (s[2 * i + 1] >> sb) * y + (rnum >> (14 - 4 * i))) & 0x3F;
    }
    if (count < 4) v[3] = 0;
    if (count < 3) v[2] = 0;
    unsigned best = 0;
    for (unsigned i = 1; i < count; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

struct Rgba {
    int c[4];
};

inline int Clamp255(int v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
inline Rgba BlueContract(int r, int g, int b, int a) { return {{(r + b) >> 1, (g + b) >> 1, b, a}}; }
inline void BitTransferSigned(int& a, int& b) { // a: offset byte, b: base byte
    b = (b >> 1) | (a & 0x80);
    a = (a >> 1) & 0x3F;
    if (a & 0x20) a -= 0x40;
}

/// Decodes the endpoint pair of one partition. Returns false for HDR modes (error colour endpoints are set).
inline bool Endpoints(unsigned cem, const unsigned* v, Rgba& e0, Rgba& e1) {
    auto S = [&](int i) { return static_cast<int>(v[i]); };
    switch (cem) {
    case 0: e0 = {{S(0), S(0), S(0), 255}}; e1 = {{S(1), S(1), S(1), 255}}; return true;
    case 1: {
        const int l0 = (S(0) >> 2) | (S(1) & 0xC0);
        const int l1 = Clamp255(l0 + (S(1) & 0x3F));
        e0 = {{l0, l0, l0, 255}}; e1 = {{l1, l1, l1, 255}};
        return true;
    }
    case 4: e0 = {{S(0), S(0), S(0), S(2)}}; e1 = {{S(1), S(1), S(1), S(3)}}; return true;
    case 5: {
        int l = S(0), dl = S(1), a = S(2), da = S(3);
        BitTransferSigned(dl, l);
        BitTransferSigned(da, a);
        e0 = {{Clamp255(l), Clamp255(l), Clamp255(l), Clamp255(a)}};
        e1 = {{Clamp255(l + dl), Clamp255(l + dl), Clamp255(l + dl), Clamp255(a + da)}};
        return true;
    }
    case 6:
        e0 = {{(S(0) * S(3)) >> 8, (S(1) * S(3)) >> 8, (S(2) * S(3)) >> 8, 255}};
        e1 = {{S(0), S(1), S(2), 255}};
        return true;
    case 8: {
        if (S(1) + S(3) + S(5) >= S(0) + S(2) + S(4)) {
            e0 = {{S(0), S(2), S(4), 255}}; e1 = {{S(1), S(3), S(5), 255}};
        } else {
            e0 = BlueContract(S(1), S(3), S(5), 255); e1 = BlueContract(S(0), S(2), S(4), 255);
        }
        return true;
    }
    case 9: {
        int r = S(0), dr = S(1), g = S(2), dg = S(3), b = S(4), db = S(5);
        BitTransferSigned(dr, r); BitTransferSigned(dg, g); BitTransferSigned(db, b);
        if (dr + dg + db >= 0) {
            e0 = {{Clamp255(r), Clamp255(g), Clamp255(b), 255}};
            e1 = {{Clamp255(r + dr), Clamp255(g + dg), Clamp255(b + db), 255}};
        } else {
            Rgba hi = BlueContract(r + dr, g + dg, b + db, 255);
            Rgba lo = BlueContract(r, g, b, 255);
            for (int i = 0; i < 4; ++i) { hi.c[i] = Clamp255(hi.c[i]); lo.c[i] = Clamp255(lo.c[i]); }
            e0 = hi; e1 = lo;
        }
        return true;
    }
    case 10:
        e0 = {{(S(0) * S(3)) >> 8, (S(1) * S(3)) >> 8, (S(2) * S(3)) >> 8, S(4)}};
        e1 = {{S(0), S(1), S(2), S(5)}};
        return true;
    case 12: {
        if (S(1) + S(3) + S(5) >= S(0) + S(2) + S(4)) {
            e0 = {{S(0), S(2), S(4), S(6)}}; e1 = {{S(1), S(3), S(5), S(7)}};
        } else {
            e0 = BlueContract(S(1), S(3), S(5), S(7)); e1 = BlueContract(S(0), S(2), S(4), S(6));
        }
        return true;
    }
    case 13: {
        int r = S(0), dr = S(1), g = S(2), dg = S(3), b = S(4), db = S(5), a = S(6), da = S(7);
        BitTransferSigned(dr, r); BitTransferSigned(dg, g); BitTransferSigned(db, b); BitTransferSigned(da, a);
        if (dr + dg + db >= 0) {
            e0 = {{Clamp255(r), Clamp255(g), Clamp255(b), Clamp255(a)}};
            e1 = {{Clamp255(r + dr), Clamp255(g + dg), Clamp255(b + db), Clamp255(a + da)}};
        } else {
            Rgba hi = BlueContract(r + dr, g + dg, b + db, a + da);
            Rgba lo = BlueContract(r, g, b, a);
            for (int i = 0; i < 4; ++i) { hi.c[i] = Clamp255(hi.c[i]); lo.c[i] = Clamp255(lo.c[i]); }
            e0 = hi; e1 = lo;
        }
        return true;
    }
    default: // 2, 3, 7, 11, 14, 15: HDR
        e0 = e1 = {{255, 0, 255, 255}};
        return false;
    }
}

} // namespace detail

namespace detail {

/// Block mode (11 bits, not void extent) -> weight grid size, weight BISE range index (1 = 2 levels .. 12 = 32 levels)
/// and dual-plane flag (spec table "2D block mode"). False for reserved modes.
inline bool ParseBlockMode(unsigned mode, unsigned& grid_w, unsigned& grid_h, unsigned& weight_range, bool& D) {
    unsigned R;
    bool H;
    if ((mode & 3) != 0) {
        R = ((mode & 3) << 1) | ((mode >> 4) & 1);
        const unsigned A = (mode >> 5) & 3, B = (mode >> 7) & 3;
        switch ((mode >> 2) & 3) {
        case 0: grid_w = B + 4; grid_h = A + 2; break;
        case 1: grid_w = B + 8; grid_h = A + 2; break;
        case 2: grid_w = A + 2; grid_h = B + 8; break;
        default:
            if (mode & 0x100) { grid_w = ((mode >> 7) & 1) + 2; grid_h = A + 2; }
            else { grid_w = A + 2; grid_h = ((mode >> 7) & 1) + 6; }
            break;
        }
        H = (mode >> 9) & 1;
        D = (mode >> 10) & 1;
    } else {
        R = (((mode >> 2) & 3) << 1) | ((mode >> 4) & 1);
        if (((mode >> 2) & 3) == 0) return false; // reserved
        const unsigned sel = (mode >> 6) & 7;
        const unsigned A = (mode >> 5) & 3;
        H = (mode >> 9) & 1;
        D = (mode >> 10) & 1;
        switch (sel >> 1) {
        case 0: grid_w = 12; grid_h = A + 2; break;      // bits 8:7 = 00
        case 1: grid_w = A + 2; grid_h = 12; break;      // bits 8:7 = 01
        case 2: // bits 8:7 = 10: 6 + A, 6 + B (B = bits 10:9), no H/D
            grid_w = A + 6; grid_h = ((mode >> 9) & 3) + 6; H = false; D = false;
            break;
        default: // bits 8:7 = 11
            if ((mode >> 6) & 1) return false; // bits 8:6 = 111 reserved
            grid_w = (mode >> 5) & 1 ? 10 : 6;
            grid_h = (mode >> 5) & 1 ? 6 : 10;
            break;
        }
    }
    // R in 2..7 -> 2,3,4,5,6,8 levels (H=0) / 10,12,16,20,24,32 (H=1)
    weight_range = R - 1 + (H ? 6 : 0);
    return true;
}

} // namespace detail

/// 16 bit -> 8 bit conversion. Default: LDR channels round(C/257), sRGB RGB top 8 bits (the contract above).
/// Top8 (all channels C >> 8) is ASTC's "decode_unorm8" behaviour; only used to cross-check the 16 bit values
/// against astcenc, whose decode_unorm8 mode implements exactly that.
enum class Convert { Default, Top8 };

/// Decodes one 16-byte block of size bw x bh into `out` (bw*bh RGBA8, row major). Returns what was found.
inline BlockInfo DecodeBlock(const std::uint8_t* blk, unsigned bw, unsigned bh, bool srgb, std::uint8_t* out,
                             Convert conv = Convert::Default) {
    using namespace detail;
    BlockInfo info{};
    Bits bits;
    std::memcpy(bits.b, blk, 16);
    auto fill_error = [&] {
        for (unsigned i = 0; i < bw * bh; ++i) {
            out[4 * i + 0] = 255; out[4 * i + 1] = 0; out[4 * i + 2] = 255; out[4 * i + 3] = 255;
        }
    };
    auto to8 = [&](unsigned c16, bool rgb_srgb) -> std::uint8_t {
        return static_cast<std::uint8_t>(rgb_srgb || conv == Convert::Top8 ? (c16 >> 8) : (c16 + 128) / 257);
    };

    const unsigned mode = bits.Field(0, 11);
    if ((mode & 0x1FF) == 0x1FC) {
        info.void_extent = true;
        if (bits.Get(9)) {
            info.status = Status::HdrVoidExtent;
            fill_error();
            return info;
        }
        const unsigned s_lo = bits.Field(12, 13), s_hi = bits.Field(25, 13);
        const unsigned t_lo = bits.Field(38, 13), t_hi = bits.Field(51, 13);
        const bool all_ones = s_lo == 0x1FFF && s_hi == 0x1FFF && t_lo == 0x1FFF && t_hi == 0x1FFF;
        if (bits.Field(10, 2) != 3 || ((s_lo >= s_hi || t_lo >= t_hi) && !all_ones)) {
            fill_error();
            return info;
        }
        std::uint8_t px[4];
        for (unsigned c = 0; c < 4; ++c) px[c] = to8(bits.Field(64 + 16 * c, 16), srgb);
        for (unsigned i = 0; i < bw * bh; ++i) std::memcpy(out + 4 * i, px, 4);
        info.status = Status::Ok;
        return info;
    }

    // ---- block mode -> weight grid, weight range, dual plane ----
    unsigned grid_w, grid_h, weight_range;
    bool D;
    if (!ParseBlockMode(mode, grid_w, grid_h, weight_range, D)) return fill_error(), info;
    info.grid_w = grid_w; info.grid_h = grid_h; info.dual_plane = D; info.weight_range_index = weight_range;
    const unsigned nweights = grid_w * grid_h * (D ? 2 : 1);
    if (grid_w > bw || grid_h > bh || nweights > 64) return fill_error(), info;
    const unsigned weight_bits = IseBits(weight_range, nweights);
    if (weight_bits < 24 || weight_bits > 96) return fill_error(), info;

    const unsigned partitions = bits.Field(11, 2) + 1;
    info.partitions = partitions;
    if (D && partitions == 4) return fill_error(), info;

    unsigned cem[4]{};
    unsigned seed = 0;
    unsigned pos_after_cfg;
    unsigned extra = 0;
    if (partitions == 1) {
        cem[0] = bits.Field(13, 4);
        pos_after_cfg = 17;
    } else {
        seed = bits.Field(13, 10);
        const unsigned base = bits.Field(23, 2);
        pos_after_cfg = 29;
        if (base == 0) {
            for (unsigned i = 0; i < partitions; ++i) cem[i] = bits.Field(25, 4);
        } else {
            extra = 3 * partitions - 4;
            const unsigned low4 = bits.Field(25, 4);
            const unsigned high = bits.Field(128 - weight_bits - extra, extra);
            const unsigned all = low4 | (high << 4); // C bits then M bits, in order
            for (unsigned i = 0; i < partitions; ++i) {
                const unsigned c = (all >> i) & 1;
                const unsigned m = (all >> (partitions + 2 * i)) & 3;
                cem[i] = ((base - 1 + c) << 2) | m;
            }
        }
    }
    unsigned nvalues = 0;
    for (unsigned i = 0; i < partitions; ++i) nvalues += 2 * ((cem[i] >> 2) + 1);
    if (nvalues > 18) return fill_error(), info;

    const int color_bits = 128 - static_cast<int>(weight_bits) - static_cast<int>(pos_after_cfg) -
                           static_cast<int>(extra) - (D ? 2 : 0);
    if (color_bits < 0) return fill_error(), info;
    int color_range = -1;
    for (unsigned r = 0; r < kNumRanges; ++r) {
        if (IseBits(r, nvalues) <= static_cast<unsigned>(color_bits)) color_range = static_cast<int>(r);
    }
    if (color_range < 5) return fill_error(), info; // fewer than 6 levels is illegal
    info.color_range_index = static_cast<unsigned>(color_range);
    info.color_values = nvalues;
    info.weight_count = nweights;
    for (unsigned i = 0; i < 4; ++i) info.cem[i] = cem[i];

    // ---- colour endpoint values ----
    unsigned cv[32];
    {
        // Exactly the ISE size: spare bits of the colour region are NOT part of the sequence (bits of a partial
        // trit/quint group beyond the last value read as zero).
        Stream s{&bits, pos_after_cfg, IseBits(static_cast<unsigned>(color_range), nvalues), false};
        unsigned vb[32], vt[32];
        DecodeIse(s, static_cast<unsigned>(color_range), nvalues, vb, vt);
        for (unsigned i = 0; i < nvalues; ++i) cv[i] = UnquantColor(static_cast<unsigned>(color_range), vb[i], vt[i]);
    }
    Rgba ep0[4], ep1[4];
    bool hdr[4]{};
    {
        unsigned at = 0;
        for (unsigned p = 0; p < partitions; ++p) {
            hdr[p] = !Endpoints(cem[p], cv + at, ep0[p], ep1[p]);
            at += 2 * ((cem[p] >> 2) + 1);
            info.has_hdr_partition |= hdr[p];
        }
    }

    // ---- weights ----
    unsigned ccs = 0;
    if (D) ccs = bits.Field(128 - weight_bits - extra - 2, 2);
    unsigned wv[64]{};
    {
        Stream s{&bits, 0, weight_bits, true};
        unsigned wb[64], wt[64];
        DecodeIse(s, weight_range, nweights, wb, wt);
        for (unsigned i = 0; i < nweights; ++i) wv[i] = UnquantWeight(weight_range, wb[i], wt[i]);
    }

    const unsigned Ds = (1024 + bw / 2) / (bw - 1);
    const unsigned Dt = (1024 + bh / 2) / (bh - 1);
    const unsigned planes = D ? 2 : 1;
    auto grid = [&](unsigned idx, unsigned plane) -> unsigned {
        return idx < grid_w * grid_h ? wv[idx * planes + plane] : 0;
    };
    for (unsigned y = 0; y < bh; ++y) {
        for (unsigned x = 0; x < bw; ++x) {
            const unsigned gs = (Ds * x * (grid_w - 1) + 32) >> 6;
            const unsigned gt = (Dt * y * (grid_h - 1) + 32) >> 6;
            const unsigned js = gs >> 4, fs = gs & 15, jt = gt >> 4, ft = gt & 15;
            const unsigned v0 = js + jt * grid_w;
            const unsigned w11 = (fs * ft + 8) >> 4;
            const unsigned w10 = ft - w11, w01 = fs - w11, w00 = 16 - fs - ft + w11;
            unsigned w[2];
            for (unsigned pl = 0; pl < planes; ++pl) {
                w[pl] = (grid(v0, pl) * w00 + grid(v0 + 1, pl) * w01 + grid(v0 + grid_w, pl) * w10 +
                         grid(v0 + grid_w + 1, pl) * w11 + 8) >> 4;
            }
            const unsigned part = PartitionOf(seed, x, y, partitions, bw, bh);
            std::uint8_t* px = out + 4 * (y * bw + x);
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned wt = (D && c == ccs) ? w[1] : w[0];
                const bool rgb_srgb = srgb && c < 3;
                unsigned c0, c1;
                if (rgb_srgb && !hdr[part]) {
                    c0 = (static_cast<unsigned>(ep0[part].c[c]) << 8) | 0x80;
                    c1 = (static_cast<unsigned>(ep1[part].c[c]) << 8) | 0x80;
                } else {
                    c0 = static_cast<unsigned>(ep0[part].c[c]) * 257;
                    c1 = static_cast<unsigned>(ep1[part].c[c]) * 257;
                }
                const unsigned C = (c0 * (64 - wt) + c1 * wt + 32) >> 6;
                px[c] = hdr[part] ? static_cast<std::uint8_t>(ep0[part].c[c]) : to8(C, rgb_srgb);
            }
        }
    }
    info.status = Status::Ok;
    return info;
}

/// Decodes a whole level: `blocks` is row-major with `src_row_blocks` blocks per row; `out` is width*height RGBA8.
inline void DecodeImage(const std::uint8_t* blocks, unsigned bw, unsigned bh, unsigned width, unsigned height,
                        unsigned src_row_blocks, bool srgb, std::uint8_t* out,
                        Convert conv = Convert::Default) {
    std::vector<std::uint8_t> tmp(bw * bh * 4);
    for (unsigned by = 0; by * bh < height; ++by) {
        for (unsigned bx = 0; bx * bw < width; ++bx) {
            DecodeBlock(blocks + 16ull * (by * src_row_blocks + bx), bw, bh, srgb, tmp.data(), conv);
            for (unsigned y = 0; y < bh && by * bh + y < height; ++y) {
                for (unsigned x = 0; x < bw && bx * bw + x < width; ++x) {
                    std::memcpy(out + 4ull * ((by * bh + y) * width + bx * bw + x), &tmp[4 * (y * bw + x)], 4);
                }
            }
        }
    }
}


/// Small deterministic RNG (splitmix64) for the test block generators.
struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t Next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    unsigned Below(unsigned n) { return static_cast<unsigned>(Next() % n); }
};

/// Generates one block biased towards VALID encodings for the given block size (rejection sampling against the
/// reference decoder). `ldr_only` additionally rejects blocks with HDR endpoint modes. Roughly 3% of the output
/// is raw random data (mostly invalid) and ~3% void-extent blocks. Returns the decoder's verdict for the block.
inline BlockInfo GenerateBlock(Rng& rng, unsigned bw, unsigned bh, bool ldr_only, std::uint8_t* blk) {
    std::vector<std::uint8_t> scratch(bw * bh * 4);
    auto random_bits = [&] {
        for (int i = 0; i < 16; i += 8) {
            const std::uint64_t v = rng.Next();
            std::memcpy(blk + i, &v, 8);
        }
    };
    const unsigned kind = rng.Below(100);
    if (kind < 3) {
        random_bits();
        return DecodeBlock(blk, bw, bh, false, scratch.data());
    }
    if (kind < 6) { // void extent: LDR, reserved bits 11, extent either all ones or lo < hi
        random_bits();
        std::uint64_t lo = 0x1FC | (3ull << 10);
        if (rng.Below(2)) {
            lo |= 0x1FFFull << 12 | 0x1FFFull << 25 | 0x1FFFull << 38 | 0x1FFFFull << 51;
        } else {
            const std::uint64_t sl = rng.Below(0x1000), sh = sl + 1 + rng.Below(0x0FFF);
            const std::uint64_t tl = rng.Below(0x1000), th = tl + 1 + rng.Below(0x0FFF);
            lo |= sl << 12 | sh << 25 | tl << 38 | th << 51;
        }
        std::memcpy(blk, &lo, 8); // bits 0..63 (13+13+13+13+12 = 64)
        return DecodeBlock(blk, bw, bh, false, scratch.data());
    }
    for (int attempt = 0; attempt < 4096; ++attempt) {
        random_bits();
        const unsigned mode = rng.Below(2048);
        blk[0] = static_cast<std::uint8_t>(mode);
        blk[1] = static_cast<std::uint8_t>((blk[1] & ~7) | (mode >> 8));
        // bias the partition count / CEM selectors so all of 1..4 partitions and most formats appear
        BlockInfo info = DecodeBlock(blk, bw, bh, false, scratch.data());
        if (info.status != Status::Ok || info.void_extent) continue;
        if (ldr_only && info.has_hdr_partition) continue;
        return info;
    }
    random_bits();
    return DecodeBlock(blk, bw, bh, false, scratch.data());
}

} // namespace NvnVk::Tex::AstcRef
