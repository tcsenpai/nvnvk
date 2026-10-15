// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Licensing: the yuzu/Eden shader carries GPL-2.0-or-later (yuzu) and GPL-3.0-or-later (Eden's 2026 edits); both are
// compatible with nvnvk's GPL-3.0-or-later (GPL-2.0-or-later allows redistribution under version 3). The shader file
// has no further notices. Its decode logic follows yuzu's CPU decoder (textures/astc.cpp), which derives from FasTC
// (University of North Carolina at Chapel Hill, Apache-2.0, also GPLv3-compatible); that lineage is noted here for
// attribution. ARM's astcenc (Apache-2.0) was only used as an external test oracle, none of its code is included.
//
// ASTC LDR 2D decoder, one invocation per 16-byte block. Ported from yuzu/Eden's host_shaders/astc_decoder.comp
// (GPL-2.0-or-later, Copyright yuzu Emulator Project; Eden's copy is GPL-3.0-or-later). The block parsing, integer
// sequence (trit/quint) decoding, endpoint modes, weight unquantisation/infill and partition hash follow that shader;
// what changed (all verified against the CPU reference in tests/astc_reference.h and against ARM's astcenc):
//   * the input is a LINEAR block buffer reached by device address (no block-linear addressing in here: the
//     block-linear de-swizzle pass runs before), the output is an RGBA8 storage image OR a linear RGBA8 buffer;
//   * output bytes are computed in integers: C = (C0*(64-w)+C1*w+32)>>6 with C0 = e*257, byte = (C+128)/257
//     (identical to the spec's sRGB "(e<<8)|0x80, top 8 bits" for all e0,e1,w - checked exhaustively);
//   * the colour endpoint ISE is limited to exactly its bit count (Eden also read the spare bits of the colour
//     region as the trit/quint bits of a partial last group);
//   * illegal encodings (reserved block modes, <6 colour levels, >18 colour integers, 4 partitions + dual plane,
//     bad void-extent coordinates, ...) and HDR void extents write the ASTC error colour (push constant, default
//     magenta; Eden wrote transparent black); HDR endpoint modes make that partition's texels the error colour (the
//     LDR profile cannot decode them; Eden has a separate HDR path writing fp16);
//   * the sRGB flag only matters for void-extent blocks (top 8 bits of the 16 bit colour), see astc_decoder.h.
//
// Defines: ASTC_OUT_BUFFER selects the linear buffer output (otherwise binding 0 = writeonly image2DArray rgba8).

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer BlockBuf { uvec4 d[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer TexelBuf { uint d[]; };

layout(push_constant) uniform PC {
    uint64_t src;              // address of block (0,0) of layer 0
    uint64_t dst;              // buffer mode: address of texel (0,0) of layer 0
    uint64_t src_layer_stride; // bytes
    uint64_t dst_layer_stride; // bytes (buffer mode)
    uint block_w;
    uint block_h;
    uint width;                // texels of the decoded region (this level, or the rows being updated)
    uint height;
    uint dst_x;                // position of region texel (0,0) in the destination surface
    uint dst_y;
    uint layers;
    uint src_row_blocks;
    uint dst_row_pitch;        // bytes (buffer mode)
    uint error_color;          // packed RGBA8 (R in the low byte)
    uint srgb;
} pc;

#ifndef ASTC_OUT_BUFFER
layout(binding = 0, rgba8) uniform writeonly image2DArray dest_image;
#endif

uint g_x0;
uint g_y0;
uint g_layer;

void Put(uint i, uint j, uint rgba) {
    const uint x = g_x0 + i;
    const uint y = g_y0 + j;
    if (x >= pc.width || y >= pc.height) {
        return;
    }
#ifdef ASTC_OUT_BUFFER
    const uint64_t off = g_layer * pc.dst_layer_stride + uint64_t(y + pc.dst_y) * pc.dst_row_pitch +
                         uint64_t(x + pc.dst_x) * 4ul;
    TexelBuf(pc.dst + off).d[0] = rgba;
#else
    const vec4 v = vec4(uvec4(rgba & 0xFFu, (rgba >> 8) & 0xFFu, (rgba >> 16) & 0xFFu, rgba >> 24)) * (1.0 / 255.0);
    imageStore(dest_image, ivec3(int(x + pc.dst_x), int(y + pc.dst_y), int(g_layer)), v);
#endif
}

void FillBlock(uint rgba) {
    for (uint j = 0; j < pc.block_h; j++) {
        for (uint i = 0; i < pc.block_w; i++) {
            Put(i, j, rgba);
        }
    }
}

const uint JUST_BITS = 0u;
const uint QUINT = 1u;
const uint TRIT = 2u;

// ASTC encodings (bits | trit/quint), sorted by ascending bit length (see GetBitLength)
const uint encoding_values[22] = uint[](
    (JUST_BITS), (JUST_BITS | (1u << 8u)), (TRIT), (JUST_BITS | (2u << 8u)),
    (QUINT), (TRIT | (1u << 8u)), (JUST_BITS | (3u << 8u)), (QUINT | (1u << 8u)),
    (TRIT | (2u << 8u)), (JUST_BITS | (4u << 8u)), (QUINT | (2u << 8u)), (TRIT | (3u << 8u)),
    (JUST_BITS | (5u << 8u)), (QUINT | (3u << 8u)), (TRIT | (4u << 8u)), (JUST_BITS | (6u << 8u)),
    (QUINT | (4u << 8u)), (TRIT | (5u << 8u)), (JUST_BITS | (7u << 8u)), (QUINT | (5u << 8u)),
    (TRIT | (6u << 8u)), (JUST_BITS | (8u << 8u)));

// Input block globals
int total_bitsread = 0;
uvec4 local_buff;

// Colour / weight integer sequence stream (colour data, later the bit-reversed weight data)
uvec4 color_endpoint_data;
int color_bitsread = 0;

#define MAX_WEIGHT_VALUES 64
uint result_vector[MAX_WEIGHT_VALUES];

int result_index = 0;
uint result_vector_max_index;
bool result_limit_reached = false;

// EncodingData: encoding | num_bits << 8 | bit_value << 16 | quint_trit_value << 24
uint Encoding(uint data) {
    return bitfieldExtract(data, 0, 8);
}
uint NumBits(uint data) {
    return bitfieldExtract(data, 8, 8);
}
uint BitValue(uint data) {
    return bitfieldExtract(data, 16, 8);
}
uint QuintTritValue(uint data) {
    return bitfieldExtract(data, 24, 8);
}
uint CreateEncodingData(uint encoding, uint num_bits, uint bit_val, uint quint_trit_val) {
    return encoding | (num_bits << 8u) | (bit_val << 16u) | (quint_trit_val << 24u);
}

void ResultEmplaceBack(uint val) {
    if (result_index >= int(result_vector_max_index)) {
        // Alert callers to avoid decoding more than needed by this phase
        result_limit_reached = true;
        return;
    }
    result_vector[result_index] = val;
    ++result_index;
}

uint ReplicateBitTo7(uint value) {
    return value * 127;
}

uint ReplicateBitTo9(uint value) {
    return value * 511;
}

uint ReplicateBits(uint value, uint num_bits, uint to_bit) {
    if (value == 0 || num_bits == 0) {
        return 0;
    }
    if (num_bits >= to_bit) {
        return value;
    }
    const uint v = value & uint((1 << num_bits) - 1);
    uint res = v;
    uint reslen = num_bits;
    while (reslen < to_bit) {
        const uint num_dst_bits_to_shift_up = min(num_bits, to_bit - reslen);
        const uint num_src_bits_to_shift_down = num_bits - num_dst_bits_to_shift_up;

        res <<= num_dst_bits_to_shift_up;
        res |= (v >> num_src_bits_to_shift_down);
        reslen += num_bits;
    }
    return res;
}

uint Div3Floor(uint v) {
    return (v * 0x5556) >> 16;
}

uint Div3Ceil(uint v) {
    return Div3Floor(v + 2);
}

uint Div5Floor(uint v) {
    return (v * 0x3334) >> 16;
}

uint Div5Ceil(uint v) {
    return Div5Floor(v + 4);
}

uint Hash52(uint p) {
    p ^= p >> 15;
    p -= p << 17;
    p += p << 7;
    p += p << 4;
    p ^= p >> 5;
    p += p << 16;
    p ^= p >> 7;
    p ^= p >> 3;
    p ^= p << 6;
    p ^= p >> 17;
    return p;
}

uint Select2DPartition(uint seed, uint x, uint y, uint partition_count) {
    if ((pc.block_h * pc.block_w) < 32) {
        x <<= 1;
        y <<= 1;
    }

    seed += (partition_count - 1) * 1024;

    const uint rnum = Hash52(uint(seed));
    uint seed1 = uint(rnum & 0xF);
    uint seed2 = uint((rnum >> 4) & 0xF);
    uint seed3 = uint((rnum >> 8) & 0xF);
    uint seed4 = uint((rnum >> 12) & 0xF);
    uint seed5 = uint((rnum >> 16) & 0xF);
    uint seed6 = uint((rnum >> 20) & 0xF);
    uint seed7 = uint((rnum >> 24) & 0xF);
    uint seed8 = uint((rnum >> 28) & 0xF);

    seed1 = (seed1 * seed1);
    seed2 = (seed2 * seed2);
    seed3 = (seed3 * seed3);
    seed4 = (seed4 * seed4);
    seed5 = (seed5 * seed5);
    seed6 = (seed6 * seed6);
    seed7 = (seed7 * seed7);
    seed8 = (seed8 * seed8);

    uint sh1, sh2;
    if ((seed & 1) > 0) {
        sh1 = (seed & 2) > 0 ? 4 : 5;
        sh2 = (partition_count == 3) ? 6 : 5;
    } else {
        sh1 = (partition_count == 3) ? 6 : 5;
        sh2 = (seed & 2) > 0 ? 4 : 5;
    }
    seed1 >>= sh1;
    seed2 >>= sh2;
    seed3 >>= sh1;
    seed4 >>= sh2;
    seed5 >>= sh1;
    seed6 >>= sh2;
    seed7 >>= sh1;
    seed8 >>= sh2;

    uint a = seed1 * x + seed2 * y + (rnum >> 14);
    uint b = seed3 * x + seed4 * y + (rnum >> 10);
    uint c = seed5 * x + seed6 * y + (rnum >> 6);
    uint d = seed7 * x + seed8 * y + (rnum >> 2);

    a &= 0x3F;
    b &= 0x3F;
    c &= 0x3F;
    d &= 0x3F;

    if (partition_count < 4) {
        d = 0;
    }
    if (partition_count < 3) {
        c = 0;
    }

    if (a >= b && a >= c && a >= d) {
        return 0;
    } else if (b >= c && b >= d) {
        return 1;
    } else if (c >= d) {
        return 2;
    } else {
        return 3;
    }
}

// Reads `bits` (<= 32) bits starting at bit `offset` of a 128 bit payload; bits past the payload read as zero.
uint ExtractBits(uvec4 payload, int offset, int bits) {
    if (bits <= 0 || offset >= 128) {
        return 0;
    }
    const int word = offset >> 5;
    const int shift = offset & 31;
    uint v = payload[word] >> shift;
    if (shift != 0 && word < 3) {
        v |= payload[word + 1] << (32 - shift);
    }
    return bits >= 32 ? v : (v & ((1u << bits) - 1u));
}

uint StreamBits(uint num_bits) {
    const int int_bits = int(num_bits);
    const uint ret = ExtractBits(local_buff, total_bitsread, int_bits);
    total_bitsread += int_bits;
    return ret;
}

void SkipBits(uint num_bits) {
    total_bitsread += int(num_bits);
}

uint StreamColorBits(uint num_bits) {
    const int int_bits = int(num_bits);
    const uint ret = ExtractBits(color_endpoint_data, color_bitsread, int_bits);
    color_bitsread += int_bits;
    return ret;
}

// Clears every bit >= nbits of the 128 bit value.
void ClearBitsFrom(inout uvec4 v, uint nbits) {
    for (uint w = 0; w < 4; ++w) {
        const uint lo = w * 32;
        if (nbits <= lo) {
            v[w] = 0u;
        } else if (nbits < lo + 32) {
            v[w] &= (1u << (nbits - lo)) - 1u;
        }
    }
}

// Returns the number of bits required to encode n_vals values.
uint GetBitLength(uint n_vals, uint encoding_index) {
    const uint encoding_value = encoding_values[encoding_index];
    const uint encoding = Encoding(encoding_value);
    uint total_bits = NumBits(encoding_value) * n_vals;
    if (encoding == TRIT) {
        total_bits += Div5Ceil(n_vals * 8);
    } else if (encoding == QUINT) {
        total_bits += Div3Ceil(n_vals * 7);
    }
    return total_bits;
}

uint GetNumWeightValues(uvec2 size, bool dual_plane) {
    uint n_vals = size.x * size.y;
    if (dual_plane) {
        n_vals *= 2;
    }
    return n_vals;
}

uint GetPackedBitSize(uvec2 size, bool dual_plane, uint max_weight) {
    const uint n_vals = GetNumWeightValues(size, dual_plane);
    return GetBitLength(n_vals, max_weight);
}

uint BitsBracket(uint bits, uint pos) {
    return ((bits >> pos) & 1);
}

uint BitsOp(uint bits, uint start, uint end) {
    const uint mask = (1 << (end - start + 1)) - 1;
    return ((bits >> start) & mask);
}

void DecodeQuintBlock(uint num_bits) {
    uvec3 m;
    uvec4 qQ;
    m[0] = StreamColorBits(num_bits);
    qQ.w = StreamColorBits(3);
    m[1] = StreamColorBits(num_bits);
    qQ.w |= StreamColorBits(2) << 3;
    m[2] = StreamColorBits(num_bits);
    qQ.w |= StreamColorBits(2) << 5;
    if (BitsOp(qQ.w, 1, 2) == 3 && BitsOp(qQ.w, 5, 6) == 0) {
        qQ.x = 4;
        qQ.y = 4;
        qQ.z = (BitsBracket(qQ.w, 0) << 2) | ((BitsBracket(qQ.w, 4) & ~BitsBracket(qQ.w, 0)) << 1) |
              (BitsBracket(qQ.w, 3) & ~BitsBracket(qQ.w, 0));
    } else {
        uint C = 0;
        if (BitsOp(qQ.w, 1, 2) == 3) {
            qQ.z = 4;
            C = (BitsOp(qQ.w, 3, 4) << 3) | ((~BitsOp(qQ.w, 5, 6) & 3) << 1) | BitsBracket(qQ.w, 0);
        } else {
            qQ.z = BitsOp(qQ.w, 5, 6);
            C = BitsOp(qQ.w, 0, 4);
        }
        if (BitsOp(C, 0, 2) == 5) {
            qQ.y = 4;
            qQ.x = BitsOp(C, 3, 4);
        } else {
            qQ.y = BitsOp(C, 3, 4);
            qQ.x = BitsOp(C, 0, 2);
        }
    }
    for (uint i = 0; i < 3; i++) {
        ResultEmplaceBack(CreateEncodingData(QUINT, num_bits, m[i], qQ[i]));
    }
}

void DecodeTritBlock(uint num_bits) {
    uvec4 m;
    uvec4 t;
    uvec3 Tm5t5;
    m[0] = StreamColorBits(num_bits);
    Tm5t5.x = StreamColorBits(2);
    m[1] = StreamColorBits(num_bits);
    Tm5t5.x |= StreamColorBits(2) << 2;
    m[2] = StreamColorBits(num_bits);
    Tm5t5.x |= StreamColorBits(1) << 4;
    m[3] = StreamColorBits(num_bits);
    Tm5t5.x |= StreamColorBits(2) << 5;
    Tm5t5.y = StreamColorBits(num_bits);
    Tm5t5.x |= StreamColorBits(1) << 7;
    uint C = 0;
    if (BitsOp(Tm5t5.x, 2, 4) == 7) {
        C = (BitsOp(Tm5t5.x, 5, 7) << 2) | BitsOp(Tm5t5.x, 0, 1);
        Tm5t5.z = 2;
        t[3] = 2;
    } else {
        C = BitsOp(Tm5t5.x, 0, 4);
        if (BitsOp(Tm5t5.x, 5, 6) == 3) {
            Tm5t5.z = 2;
            t[3] = BitsBracket(Tm5t5.x, 7);
        } else {
            Tm5t5.z = BitsBracket(Tm5t5.x, 7);
            t[3] = BitsOp(Tm5t5.x, 5, 6);
        }
    }
    if (BitsOp(C, 0, 1) == 3) {
        t[2] = 2;
        t[1] = BitsBracket(C, 4);
        t[0] = (BitsBracket(C, 3) << 1) | (BitsBracket(C, 2) & ~BitsBracket(C, 3));
    } else if (BitsOp(C, 2, 3) == 3) {
        t[2] = 2;
        t[1] = 2;
        t[0] = BitsOp(C, 0, 1);
    } else {
        t[2] = BitsBracket(C, 4);
        t[1] = BitsOp(C, 2, 3);
        t[0] = (BitsBracket(C, 1) << 1) | (BitsBracket(C, 0) & ~BitsBracket(C, 1));
    }
    for (uint i = 0; i < 4; i++) {
        ResultEmplaceBack(CreateEncodingData(TRIT, num_bits, m[i], t[i]));
    }
    ResultEmplaceBack(CreateEncodingData(TRIT, num_bits, Tm5t5.y, Tm5t5.z));
}

void DecodeIntegerSequence(uint max_range, uint num_values) {
    uint val = encoding_values[max_range];
    const uint encoding = Encoding(val);
    const uint num_bits = NumBits(val);
    uint vals_decoded = 0;
    while (vals_decoded < num_values && !result_limit_reached) {
        switch (encoding) {
        case QUINT:
            DecodeQuintBlock(num_bits);
            vals_decoded += 3;
            break;
        case TRIT:
            DecodeTritBlock(num_bits);
            vals_decoded += 5;
            break;
        case JUST_BITS:
            val = (val & 0xFF00FFFFu) | (StreamColorBits(num_bits) << 16u);
            ResultEmplaceBack(val);
            vals_decoded++;
            break;
        }
    }
}

// Decodes and unquantises the colour endpoint integers. Returns false when the block has fewer than 6 colour
// levels (illegal). color_endpoint_data holds the raw colour region on entry.
bool DecodeColorValues(uvec4 modes, uint num_partitions, uint color_data_bits, out uint color_values[32]) {
    uint num_values = 0;
    for (uint i = 0; i < num_partitions; i++) {
        num_values += ((modes[i] >> 2) + 1) << 1;
    }
    // Find the largest encoding that's within color_data_bits
    int range = 0;
    while (++range < encoding_values.length()) {
        const uint bit_length = GetBitLength(num_values, range);
        if (bit_length > color_data_bits) {
            break;
        }
    }
    range -= 1;
    if (range < 5) {
        return false;
    }
    // Only the sequence's own bits belong to it: spare bits of the colour region must read as zero.
    ClearBitsFrom(color_endpoint_data, GetBitLength(num_values, range));
    DecodeIntegerSequence(range, num_values);
    uint out_index = 0;
    for (int itr = 0; itr < result_index; ++itr) {
        if (out_index >= num_values) {
            break;
        }
        const uint val = result_vector[itr];
        const uint encoding = Encoding(val);
        const uint bitlen = NumBits(val);
        const uint bitval = BitValue(val);
        uint A = 0, B = 0, C = 0, D = 0;
        A = ReplicateBitTo9((bitval & 1));
        switch (encoding) {
        case JUST_BITS:
            color_values[out_index++] = ReplicateBits(bitval, bitlen, 8);
            break;
        case TRIT: {
            D = QuintTritValue(val);
            switch (bitlen) {
            case 1:
                C = 204;
                break;
            case 2: {
                C = 93;
                const uint b = (bitval >> 1) & 1;
                B = (b << 8) | (b << 4) | (b << 2) | (b << 1);
                break;
            }
            case 3: {
                C = 44;
                const uint cb = (bitval >> 1) & 3;
                B = (cb << 7) | (cb << 2) | cb;
                break;
            }
            case 4: {
                C = 22;
                const uint dcb = (bitval >> 1) & 7;
                B = (dcb << 6) | dcb;
                break;
            }
            case 5: {
                C = 11;
                const uint edcb = (bitval >> 1) & 0xF;
                B = (edcb << 5) | (edcb >> 2);
                break;
            }
            case 6: {
                C = 5;
                const uint fedcb = (bitval >> 1) & 0x1F;
                B = (fedcb << 4) | (fedcb >> 4);
                break;
            }
            }
            break;
        }
        case QUINT: {
            D = QuintTritValue(val);
            switch (bitlen) {
            case 1:
                C = 113;
                break;
            case 2: {
                C = 54;
                const uint b = (bitval >> 1) & 1;
                B = (b << 8) | (b << 3) | (b << 2);
                break;
            }
            case 3: {
                C = 26;
                const uint cb = (bitval >> 1) & 3;
                B = (cb << 7) | (cb << 1) | (cb >> 1);
                break;
            }
            case 4: {
                C = 13;
                const uint dcb = (bitval >> 1) & 7;
                B = (dcb << 6) | (dcb >> 1);
                break;
            }
            case 5: {
                C = 6;
                const uint edcb = (bitval >> 1) & 0xF;
                B = (edcb << 5) | (edcb >> 3);
                break;
            }
            }
            break;
        }
        }
        if (encoding != JUST_BITS) {
            uint T = (D * C) + B;
            T ^= A;
            T = (A & 0x80) | (T >> 2);
            color_values[out_index++] = T;
        }
    }
    return true;
}

ivec2 BitTransferSigned(int a, int b) {
    ivec2 transferred;
    transferred.y = b >> 1;
    transferred.y |= a & 0x80;
    transferred.x = a >> 1;
    transferred.x &= 0x3F;
    if ((transferred.x & 0x20) > 0) {
        transferred.x -= 0x40;
    }
    return transferred;
}

uvec4 ClampByte(ivec4 color) {
    return uvec4(clamp(color, 0, 255));
}

ivec4 BlueContract(int a, int r, int g, int b) {
    return ivec4(a, (r + b) >> 1, (g + b) >> 1, b);
}

// Endpoints are (A, R, G, B). HDR endpoint modes (2, 3, 7, 11, 14, 15) cannot be decoded by the LDR profile: both
// endpoints become the error colour magenta, so every texel of the partition is magenta.
void ComputeEndpoints(out uvec4 ep1, out uvec4 ep2, uint color_endpoint_mode, uint color_values[32],
                      inout uint colvals_index) {
#define READ_UINT_VALUES(N)                                                                        \
    uvec4 V[2];                                                                                    \
    for (uint i = 0; i < N; i++) {                                                                 \
        V[i / 4][i % 4] = color_values[colvals_index++];                                           \
    }
#define READ_INT_VALUES(N)                                                                         \
    ivec4 V[2];                                                                                    \
    for (uint i = 0; i < N; i++) {                                                                 \
        V[i / 4][i % 4] = int(color_values[colvals_index++]);                                      \
    }

    switch (color_endpoint_mode) {
    case 0: {
        READ_UINT_VALUES(2)
        ep1 = uvec4(0xFF, V[0].x, V[0].x, V[0].x);
        ep2 = uvec4(0xFF, V[0].y, V[0].y, V[0].y);
        break;
    }
    case 1: {
        READ_UINT_VALUES(2)
        const uint L0 = (V[0].x >> 2) | (V[0].y & 0xC0);
        const uint L1 = min(L0 + (V[0].y & 0x3F), 0xFFU);
        ep1 = uvec4(0xFF, L0, L0, L0);
        ep2 = uvec4(0xFF, L1, L1, L1);
        break;
    }
    case 4: {
        READ_UINT_VALUES(4)
        ep1 = uvec4(V[0].z, V[0].x, V[0].x, V[0].x);
        ep2 = uvec4(V[0].w, V[0].y, V[0].y, V[0].y);
        break;
    }
    case 5: {
        READ_INT_VALUES(4)
        ivec2 transferred = BitTransferSigned(V[0].y, V[0].x);
        V[0].y = transferred.x;
        V[0].x = transferred.y;
        transferred = BitTransferSigned(V[0].w, V[0].z);
        V[0].w = transferred.x;
        V[0].z = transferred.y;
        ep1 = ClampByte(ivec4(V[0].z, V[0].x, V[0].x, V[0].x));
        ep2 = ClampByte(ivec4(V[0].z + V[0].w, V[0].x + V[0].y, V[0].x + V[0].y, V[0].x + V[0].y));
        break;
    }
    case 6: {
        READ_UINT_VALUES(4)
        ep1 = uvec4(0xFF, (V[0].x * V[0].w) >> 8, (V[0].y * V[0].w) >> 8, (V[0].z * V[0].w) >> 8);
        ep2 = uvec4(0xFF, V[0].x, V[0].y, V[0].z);
        break;
    }
    case 8: {
        READ_UINT_VALUES(6)
        if ((V[0].y + V[0].w + V[1].y) >= (V[0].x + V[0].z + V[1].x)) {
            ep1 = uvec4(0xFF, V[0].x, V[0].z, V[1].x);
            ep2 = uvec4(0xFF, V[0].y, V[0].w, V[1].y);
        } else {
            ep1 = uvec4(BlueContract(0xFF, int(V[0].y), int(V[0].w), int(V[1].y)));
            ep2 = uvec4(BlueContract(0xFF, int(V[0].x), int(V[0].z), int(V[1].x)));
        }
        break;
    }
    case 9: {
        READ_INT_VALUES(6)
        ivec2 transferred = BitTransferSigned(V[0].y, V[0].x);
        V[0].y = transferred.x;
        V[0].x = transferred.y;
        transferred = BitTransferSigned(V[0].w, V[0].z);
        V[0].w = transferred.x;
        V[0].z = transferred.y;
        transferred = BitTransferSigned(V[1].y, V[1].x);
        V[1].y = transferred.x;
        V[1].x = transferred.y;
        if ((V[0].y + V[0].w + V[1].y) >= 0) {
            ep1 = ClampByte(ivec4(0xFF, V[0].x, V[0].z, V[1].x));
            ep2 = ClampByte(ivec4(0xFF, V[0].x + V[0].y, V[0].z + V[0].w, V[1].x + V[1].y));
        } else {
            ep1 = ClampByte(BlueContract(0xFF, V[0].x + V[0].y, V[0].z + V[0].w, V[1].x + V[1].y));
            ep2 = ClampByte(BlueContract(0xFF, V[0].x, V[0].z, V[1].x));
        }
        break;
    }
    case 10: {
        READ_UINT_VALUES(6)
        ep1 = uvec4(V[1].x, (V[0].x * V[0].w) >> 8, (V[0].y * V[0].w) >> 8, (V[0].z * V[0].w) >> 8);
        ep2 = uvec4(V[1].y, V[0].x, V[0].y, V[0].z);
        break;
    }
    case 12: {
        READ_UINT_VALUES(8)
        if ((V[0].y + V[0].w + V[1].y) >= (V[0].x + V[0].z + V[1].x)) {
            ep1 = uvec4(V[1].z, V[0].x, V[0].z, V[1].x);
            ep2 = uvec4(V[1].w, V[0].y, V[0].w, V[1].y);
        } else {
            ep1 = uvec4(BlueContract(int(V[1].w), int(V[0].y), int(V[0].w), int(V[1].y)));
            ep2 = uvec4(BlueContract(int(V[1].z), int(V[0].x), int(V[0].z), int(V[1].x)));
        }
        break;
    }
    case 13: {
        READ_INT_VALUES(8)
        ivec2 transferred = BitTransferSigned(V[0].y, V[0].x);
        V[0].y = transferred.x;
        V[0].x = transferred.y;
        transferred = BitTransferSigned(V[0].w, V[0].z);
        V[0].w = transferred.x;
        V[0].z = transferred.y;

        transferred = BitTransferSigned(V[1].y, V[1].x);
        V[1].y = transferred.x;
        V[1].x = transferred.y;

        transferred = BitTransferSigned(V[1].w, V[1].z);
        V[1].w = transferred.x;
        V[1].z = transferred.y;

        if ((V[0].y + V[0].w + V[1].y) >= 0) {
            ep1 = ClampByte(ivec4(V[1].z, V[0].x, V[0].z, V[1].x));
            ep2 = ClampByte(ivec4(V[1].w + V[1].z, V[0].x + V[0].y, V[0].z + V[0].w, V[1].x + V[1].y));
        } else {
            ep1 = ClampByte(BlueContract(V[1].z + V[1].w, V[0].x + V[0].y, V[0].z + V[0].w, V[1].x + V[1].y));
            ep2 = ClampByte(BlueContract(V[1].z, V[0].x, V[0].z, V[1].x));
        }
        break;
    }
    default: {
        // HDR modes 2, 3, 7, 11, 14, 15: skip their integers, endpoints = error colour (A,R,G,B) = (255,255,0,255)
        colvals_index += ((color_endpoint_mode >> 2) + 1) << 1;
        ep1 = uvec4(0xFF, 0xFF, 0, 0xFF);
        ep2 = uvec4(0xFF, 0xFF, 0, 0xFF);
        break;
    }
    }
#undef READ_UINT_VALUES
#undef READ_INT_VALUES
}

uint UnquantizeTexelWeight(uint val) {
    uint encoding = Encoding(val), bitlen = NumBits(val), bitval = BitValue(val);
    uint w;
    if (encoding == JUST_BITS) {
        w = ReplicateBits(bitval, bitlen, 6);
    } else {
        uint B = 0, C = 0, D = 0;
        uint b_mask = (0x3100 >> (bitlen * 4)) & 0xf;
        uint b = (bitval >> 1) & b_mask;
        D = QuintTritValue(val);
        if (encoding == TRIT) {
            switch (bitlen) {
            case 0: return D * 32; // 0,32,64
            case 1: C = 50; break;
            case 2: C = 23; B = (b << 6) | (b << 2) | b; break;
            case 3: C = 11; B = (b << 5) | b; break;
            }
        } else {
            switch (bitlen) {
            case 0: return D * 16; // 0, 16, 32, 48, 64
            case 1: C = 28; break;
            case 2: C = 13; B = (b << 6) | (b << 1); break;
            }
        }
        uint A = ReplicateBitTo7(bitval & 1);
        w = (A & 0x20) | (((D * C + B) ^ A) >> 2);
    }
    return w + (w > 32 ? 1 : 0);
}

void UnquantizeTexelWeights(uvec2 size, bool is_dual_plane) {
    const uint num_planes = is_dual_plane ? 2 : 1;
    const uint area = size.x * size.y;
    const uint loop_count = min(uint(result_index), area * num_planes);
    for (uint itr = 0; itr < loop_count; ++itr) {
        result_vector[itr] = UnquantizeTexelWeight(result_vector[itr]);
    }
}

uint GetUnquantizedTexelWeight(uint offset_base, uint plane, bool is_dual_plane) {
    const uint offset = is_dual_plane ? 2 * offset_base + plane : offset_base;
    return result_vector[offset];
}

// Channel order of the returned weights is (A, R, G, B) like the endpoints.
uvec4 GetUnquantizedWeightVector(uint t, uint s, uvec2 size, uint plane_index, bool is_dual_plane) {
    const uint Ds = (1024u + (pc.block_w >> 1)) / (pc.block_w - 1u);
    const uint Dt = (1024u + (pc.block_h >> 1)) / (pc.block_h - 1u);
    const uint area = size.x * size.y;

    const uint cs = Ds * s;
    const uint ct = Dt * t;
    const uint gs = (cs * (size.x - 1) + 32) >> 6;
    const uint gt = (ct * (size.y - 1) + 32) >> 6;
    const uint js = gs >> 4;
    const uint fs = gs & 0xF;
    const uint jt = gt >> 4;
    const uint ft = gt & 0x0F;
    const uint w11 = (fs * ft + 8) >> 4;
    const uint w10 = ft - w11;
    const uint w01 = fs - w11;
    const uint w00 = 16 - fs - ft + w11;
    const uvec4 w = uvec4(w00, w01, w10, w11);
    const uint v0 = jt * size.x + js;

    uvec4 p0 = uvec4(0);
    uvec4 p1 = uvec4(0);

    if (v0 < area) {
        p0.x = GetUnquantizedTexelWeight(v0, 0, is_dual_plane);
        p1.x = GetUnquantizedTexelWeight(v0, 1, is_dual_plane);
    }
    if ((v0 + 1) < (area)) {
        p0.y = GetUnquantizedTexelWeight(v0 + 1, 0, is_dual_plane);
        p1.y = GetUnquantizedTexelWeight(v0 + 1, 1, is_dual_plane);
    }
    if ((v0 + size.x) < (area)) {
        p0.z = GetUnquantizedTexelWeight(v0 + size.x, 0, is_dual_plane);
        p1.z = GetUnquantizedTexelWeight(v0 + size.x, 1, is_dual_plane);
    }
    if ((v0 + size.x + 1) < (area)) {
        p0.w = GetUnquantizedTexelWeight(v0 + size.x + 1, 0, is_dual_plane);
        p1.w = GetUnquantizedTexelWeight(v0 + size.x + 1, 1, is_dual_plane);
    }

    const uint primary_weight = (p0.x * w.x + p0.y * w.y + p0.z * w.z + p0.w * w.w + 8) >> 4;

    uvec4 weight_vec = uvec4(primary_weight);

    if (is_dual_plane) {
        const uint secondary_weight = (p1.x * w.x + p1.y * w.y + p1.z * w.z + p1.w * w.w + 8) >> 4;
        for (uint c = 0; c < 4; c++) {
            const bool is_secondary = ((plane_index + 1u) & 3u) == c;
            weight_vec[c] = is_secondary ? secondary_weight : primary_weight;
        }
    }
    return weight_vec;
}

int FindLayout(uint mode) {
    if ((mode & 3) != 0) {
        if ((mode & 8) != 0) {
            if ((mode & 4) != 0) {
                if ((mode & 0x100) != 0) {
                    return 4;
                }
                return 3;
            }
            return 2;
        }
        if ((mode & 4) != 0) {
            return 1;
        }
        return 0;
    }
    if ((mode & 0x100) != 0) {
        if ((mode & 0x80) != 0) {
            if ((mode & 0x20) != 0) {
                return 8;
            }
            return 7;
        }
        return 9;
    }
    if ((mode & 0x80) != 0) {
        return 6;
    }
    return 5;
}

uint ErrorColor() {
    return pc.error_color;
}

uint Color16To8(uint c16) {
    // sRGB: top 8 bits of the 16 bit value; otherwise the 16 bit UNORM value rounded to 8 bits
    return pc.srgb != 0u ? (c16 >> 8) : ((c16 + 128u) / 257u);
}

void DecodeVoidExtent(uint mode) {
    // bit 9: HDR (not decodable by the LDR profile), bits 11:10 reserved = 11
    if ((mode & 0x200) != 0 || ExtractBits(local_buff, 10, 2) != 3) {
        FillBlock(ErrorColor());
        return;
    }
    const uint s_lo = ExtractBits(local_buff, 12, 13);
    const uint s_hi = ExtractBits(local_buff, 25, 13);
    const uint t_lo = ExtractBits(local_buff, 38, 13);
    const uint t_hi = ExtractBits(local_buff, 51, 13);
    const bool all_ones = s_lo == 0x1FFFu && s_hi == 0x1FFFu && t_lo == 0x1FFFu && t_hi == 0x1FFFu;
    if ((s_lo >= s_hi || t_lo >= t_hi) && !all_ones) {
        FillBlock(ErrorColor());
        return;
    }
    const uint r = Color16To8(local_buff.z & 0xFFFFu);
    const uint g = Color16To8(local_buff.z >> 16);
    const uint b = Color16To8(local_buff.w & 0xFFFFu);
    const uint a = Color16To8(local_buff.w >> 16);
    FillBlock(r | (g << 8) | (b << 16) | (a << 24));
}

uvec2 DecodeBlockSize(uint mode) {
    uint A, B;
    switch (FindLayout(mode)) {
    case 0:
        A = (mode >> 5) & 0x3;
        B = (mode >> 7) & 0x3;
        return uvec2(B + 4, A + 2);
    case 1:
        A = (mode >> 5) & 0x3;
        B = (mode >> 7) & 0x3;
        return uvec2(B + 8, A + 2);
    case 2:
        A = (mode >> 5) & 0x3;
        B = (mode >> 7) & 0x3;
        return uvec2(A + 2, B + 8);
    case 3:
        A = (mode >> 5) & 0x3;
        B = (mode >> 7) & 0x1;
        return uvec2(A + 2, B + 6);
    case 4:
        A = (mode >> 5) & 0x3;
        B = (mode >> 7) & 0x1;
        return uvec2(B + 2, A + 2);
    case 5:
        A = (mode >> 5) & 0x3;
        return uvec2(12, A + 2);
    case 6:
        A = (mode >> 5) & 0x3;
        return uvec2(A + 2, 12);
    case 7:
        return uvec2(6, 10);
    case 8:
        return uvec2(10, 6);
    case 9:
        A = (mode >> 5) & 0x3;
        B = (mode >> 9) & 0x3;
        return uvec2(A + 6, B + 6);
    default:
        return uvec2(0);
    }
}

uint DecodeMaxWeight(uint mode) {
    const uint mode_layout = FindLayout(mode);
    uint weight_index = (mode & 0x10) != 0 ? 1 : 0;
    if (mode_layout < 5) {
        weight_index |= (mode & 0x3) << 1;
    } else {
        weight_index |= (mode & 0xc) >> 1;
    }
    weight_index -= 2;
    if ((mode_layout != 9) && ((mode & 0x200) != 0)) {
        weight_index += 6;
    }
    return weight_index + 1;
}

void DecompressBlock() {
    const uint error_rgba = ErrorColor();
    uint mode = StreamBits(11);
    if ((mode & 0x1ff) == 0x1fc) {
        DecodeVoidExtent(mode);
        return;
    }
    // reserved block modes
    if ((mode & 0xf) == 0 || ((mode & 3) == 0 && (mode & 0x1c0) == 0x1c0)) {
        FillBlock(error_rgba);
        return;
    }
    const uvec2 size_params = DecodeBlockSize(mode);
    if ((size_params.x > pc.block_w) || (size_params.y > pc.block_h)) {
        FillBlock(error_rgba);
        return;
    }
    const uint num_partitions = StreamBits(2) + 1;
    const uint mode_layout = FindLayout(mode);
    const bool dual_plane = (mode_layout != 9) && ((mode & 0x400) != 0);
    if (num_partitions > 4 || (num_partitions == 4 && dual_plane)) {
        FillBlock(error_rgba);
        return;
    }
    if (GetNumWeightValues(size_params, dual_plane) > MAX_WEIGHT_VALUES) {
        FillBlock(error_rgba);
        return;
    }
    uint partition_index = 1;
    uvec4 color_endpoint_mode = uvec4(0);
    uint base_cem = 0;
    if (num_partitions == 1) {
        color_endpoint_mode.x = StreamBits(4);
        partition_index = 0;
    } else {
        partition_index = StreamBits(10);
        base_cem = StreamBits(6);
    }
    const uint base_mode = base_cem & 3;
    const uint max_weight = DecodeMaxWeight(mode);
    const uint weight_bits = GetPackedBitSize(size_params, dual_plane, max_weight);
    if (weight_bits < 24 || weight_bits > 96) {
        FillBlock(error_rgba);
        return;
    }
    uint remaining_bits = 128 - weight_bits - uint(total_bitsread);
    uint extra_cem_bits = 0;
    if (base_mode > 0) {
        switch (num_partitions) {
        case 2:
            extra_cem_bits += 2;
            break;
        case 3:
            extra_cem_bits += 5;
            break;
        case 4:
            extra_cem_bits += 8;
            break;
        default:
            FillBlock(error_rgba);
            return;
        }
    }
    remaining_bits -= extra_cem_bits;
    const uint plane_selector_bits = dual_plane ? 2 : 0;
    remaining_bits -= plane_selector_bits;
    if (remaining_bits > 128) {
        // underflow: not enough room for any colour data
        FillBlock(error_rgba);
        return;
    }
    // Read colour data...
    const uint color_data_bits = remaining_bits;
    color_endpoint_data = uvec4(0);
    {
        uint ced_pointer = 0;
        while (remaining_bits > 0) {
            const uint nb = min(remaining_bits, 32U);
            color_endpoint_data[ced_pointer] = StreamBits(nb);
            ++ced_pointer;
            remaining_bits -= nb;
        }
    }
    const uint plane_index = uint(StreamBits(plane_selector_bits));
    if (base_mode > 0) {
        const uint extra_cem = StreamBits(extra_cem_bits);
        uint cem = (extra_cem << 6) | base_cem;
        cem >>= 2;
        uvec4 C = uvec4(0);
        for (uint i = 0; i < num_partitions; i++) {
            C[i] = (cem & 1);
            cem >>= 1;
        }
        uvec4 M = uvec4(0);
        for (uint i = 0; i < num_partitions; i++) {
            M[i] = cem & 3;
            cem >>= 2;
        }
        for (uint i = 0; i < num_partitions; i++) {
            color_endpoint_mode[i] = base_mode;
            if (C[i] == 0) {
                --color_endpoint_mode[i];
            }
            color_endpoint_mode[i] <<= 2;
            color_endpoint_mode[i] |= M[i];
        }
    } else if (num_partitions > 1) {
        const uint cem = base_cem >> 2;
        for (uint i = 0; i < num_partitions; i++) {
            color_endpoint_mode[i] = cem;
        }
    }

    // At most 18 colour integers are legal
    uint num_color_values = 0;
    for (uint i = 0; i < num_partitions; i++) {
        num_color_values += ((color_endpoint_mode[i] >> 2) + 1) << 1;
    }
    if (num_color_values > 18) {
        FillBlock(error_rgba);
        return;
    }

    uvec4 endpoints0[4];
    uvec4 endpoints1[4];
    {
        // This decode phase should at most push 32 elements into the vector
        result_vector_max_index = 32;
        uint color_values[32];
        uint colvals_index = 0;
        if (!DecodeColorValues(color_endpoint_mode, num_partitions, color_data_bits, color_values)) {
            FillBlock(error_rgba);
            return;
        }
        for (uint i = 0; i < num_partitions; i++) {
            ComputeEndpoints(endpoints0[i], endpoints1[i], color_endpoint_mode[i], color_values,
                             colvals_index);
        }
    }

    // The weights are stored bit-reversed from the top of the block; bits past the sequence read as zero.
    color_endpoint_data = bitfieldReverse(local_buff).wzyx;
    ClearBitsFrom(color_endpoint_data, weight_bits);

    // Re-init vector variables for next decode phase
    result_index = 0;
    color_bitsread = 0;
    result_limit_reached = false;

    // The limit for the Unquantize phase, avoids decoding more data than needed.
    result_vector_max_index = size_params.x * size_params.y;
    if (dual_plane) {
        result_vector_max_index *= 2;
    }
    DecodeIntegerSequence(max_weight, GetNumWeightValues(size_params, dual_plane));

    UnquantizeTexelWeights(size_params, dual_plane);
    for (uint j = 0; j < pc.block_h; j++) {
        for (uint i = 0; i < pc.block_w; i++) {
            uint local_partition = 0;
            if (num_partitions > 1) {
                local_partition = Select2DPartition(partition_index, i, j, num_partitions);
            }
            const uvec4 weight_vec = GetUnquantizedWeightVector(j, i, size_params, plane_index, dual_plane);
            const uvec4 C0 = endpoints0[local_partition] * 257u;
            const uvec4 C1 = endpoints1[local_partition] * 257u;
            const uvec4 C = (C0 * (uvec4(64) - weight_vec) + C1 * weight_vec + uvec4(32)) >> 6;
            const uvec4 c8 = (C + uvec4(128)) / 257u; // (A, R, G, B)
            Put(i, j, c8.y | (c8.z << 8) | (c8.w << 16) | (c8.x << 24));
        }
    }
}

void main() {
    const uint bx = gl_GlobalInvocationID.x;
    const uint by = gl_GlobalInvocationID.y;
    g_layer = gl_GlobalInvocationID.z;
    g_x0 = bx * pc.block_w;
    g_y0 = by * pc.block_h;
    if (g_x0 >= pc.width || g_y0 >= pc.height || g_layer >= pc.layers) {
        return;
    }
    const uint64_t off = g_layer * pc.src_layer_stride + (uint64_t(by) * pc.src_row_blocks + bx) * 16ul;
    local_buff = BlockBuf(pc.src + off).d[0];
    DecompressBlock();
}
