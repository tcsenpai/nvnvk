// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Shared part of the Tegra block-linear conversion kernels. One invocation moves one 16-byte sector of a GOB; 32
// consecutive invocations read/write one 512-byte GOB of the swizzled surface, so accesses to the swizzled side are fully
// coalesced. Layout reference: block_linear.h.
//
// Defines expected before inclusion: none. Provides: push constants, SectorInfo decode().

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_scalar_block_layout : require

layout(local_size_x = 128) in;

layout(buffer_reference, std430, buffer_reference_align = 16) buffer SectorBuf { uvec4 d[]; };

layout(push_constant) uniform PC {
    uint64_t swizzled;   // address of the surface (GOB 0)
    uint64_t linear;     // address of the linear surface (buffer variants)
    uint gobs_x;
    uint tiles_y;
    uint tile_h_log2;
    uint tile_d_log2;
    uint width_bytes;
    uint height;
    uint depth;
    uint row_pitch;      // bytes, multiple of 16 (buffer variants)
    uint slice_pitch;    // bytes, multiple of 16 (buffer variants)
    uint gob_begin;
    uint gob_count;
    uint bpb_log2;       // log2(bytes per block) (image variants)
} pc;

struct Sector {
    bool valid;
    uint xb;   // byte offset of the sector's first byte along the row
    uint y;    // block row
    uint z;
    uint index; // sector index in the swizzled surface (16-byte units from the surface start)
};

Sector decode() {
    Sector r;
    uint wg = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
    uint t = wg * 128u + gl_LocalInvocationID.x;
    uint gob_rel = t >> 5u;
    uint s = t & 31u;
    r.valid = false;
    r.xb = r.y = r.z = 0u;
    r.index = 0u;
    if (gob_rel >= pc.gob_count) {
        return r;
    }
    uint gob = pc.gob_begin + gob_rel;
    uint ptl = pc.tile_h_log2 + pc.tile_d_log2;
    uint tile = gob >> ptl;
    uint in_tile = gob & ((1u << ptl) - 1u);
    uint y_in = in_tile & ((1u << pc.tile_h_log2) - 1u);
    uint z_in = in_tile >> pc.tile_h_log2;
    uint gx = tile % pc.gobs_x;
    uint rest = tile / pc.gobs_x;
    uint ty = rest % pc.tiles_y;
    uint tz = rest / pc.tiles_y;
    uint gy = (ty << pc.tile_h_log2) + y_in;
    r.z = (tz << pc.tile_d_log2) + z_in;
    uint sy = (s & 1u) | (((s >> 2u) & 1u) << 1u) | (((s >> 3u) & 1u) << 2u);
    uint sx = (((s >> 1u) & 1u) << 4u) | (((s >> 4u) & 1u) << 5u);
    r.y = gy * 8u + sy;
    r.xb = gx * 64u + sx;
    r.valid = r.y < pc.height && r.z < pc.depth && r.xb < pc.width_bytes;
    r.index = gob * 32u + s;
    return r;
}
