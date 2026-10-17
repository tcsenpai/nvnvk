// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/program_abi.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace NvnVk::Shaders {

namespace {

u32 Rd32(std::span<const u8> bytes, u32 offset) {
    u32 v{};
    if (offset + 4 <= bytes.size()) {
        std::memcpy(&v, bytes.data() + offset, 4);
    }
    return v;
}

void SetError(std::string* error, const char* fmt, auto... args) {
    if (!error) {
        return;
    }
    if constexpr (sizeof...(args) == 0) {
        *error = fmt;
    } else {
        char buf[256];
        std::snprintf(buf, sizeof(buf), fmt, args...);
        *error = buf;
    }
}

constexpr u64 Rotl(u64 x, int r) { return (x << r) | (x >> (64 - r)); }
constexpr u64 FMix(u64 k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
}

} // namespace

const char* StageName(StageSlot slot) {
    switch (slot) {
    case StageSlot::Vertex: return "vertex";
    case StageSlot::TessControl: return "tess_control";
    case StageSlot::TessEval: return "tess_eval";
    case StageSlot::Geometry: return "geometry";
    case StageSlot::Fragment: return "fragment";
    case StageSlot::Compute: return "compute";
    }
    return "?";
}

std::optional<StageSlot> StageSlotFromNvn(u32 nvn_stage) {
    switch (nvn_stage) {
    case 0: return StageSlot::Vertex;
    case 1: return StageSlot::Fragment;
    case 2: return StageSlot::Geometry;
    case 3: return StageSlot::TessControl;
    case 4: return StageSlot::TessEval;
    case 5: return StageSlot::Compute;
    default: return std::nullopt;
    }
}

u32 NvnStageFromSlot(StageSlot slot) {
    switch (slot) {
    case StageSlot::Vertex: return 0;
    case StageSlot::Fragment: return 1;
    case StageSlot::Geometry: return 2;
    case StageSlot::TessControl: return 3;
    case StageSlot::TessEval: return 4;
    case StageSlot::Compute: return 5;
    }
    return 0;
}

u32 PeekControlSize(std::span<const u8> head) {
    if (head.size() < kCtlSizeOffset + 4 || Rd32(head, 0) != kCtlMagic) {
        return 0;
    }
    const u32 size = Rd32(head, kCtlSizeOffset);
    return size >= kCtlMinSize && size <= kCtlMaxSize ? size : 0;
}

namespace {

/// Decodes the transform feedback tables of a graphics control section (see program_abi.h).
XfbLayout ParseXfb(std::span<const u8> ctl) {
    XfbLayout x;
    if (ctl.size() < kCtlXfbActiveOffset + 4) {
        return x;
    }
    auto problem = [&](const char* what, u32 value) {
        if (x.unsupported.empty()) {
            char text[160];
            std::snprintf(text, sizeof(text), "transform feedback declaration not understood: %s (0x%x)", what, value);
            x.unsupported = text;
        }
    };
    // every table word that is not a known field must be zero
    auto is_known = [](u32 offset) {
        for (u32 k = 0; k < kXfbBuffers; ++k) {
            if (offset == kCtlXfbCountOffset + kCtlXfbBlock * k || offset == kCtlXfbVectorOffset + kCtlXfbBlock * k) {
                return true;
            }
        }
        return false;
    };
    for (u32 base : {kCtlXfbVectorOffset - 0x5c, kCtlXfbCountOffset - 0x5c}) {
        for (u32 off = base; off < base + kXfbBuffers * kCtlXfbBlock && off + 4 <= ctl.size(); off += 4) {
            if (!is_known(off) && Rd32(ctl, off) != 0) {
                problem("unexpected table word", off);
            }
        }
    }
    for (u32 k = 0; k < kXfbBuffers; ++k) {
        XfbBufferLayout& b = x.buffers[k];
        b.active = ctl[kCtlXfbActiveOffset + k] != 0;
        b.stride = static_cast<u32>(ctl[kCtlXfbStrideOffset + 2 * k]) | (static_cast<u32>(ctl[kCtlXfbStrideOffset + 2 * k + 1]) << 8);
        b.components = Rd32(ctl, kCtlXfbCountOffset + kCtlXfbBlock * k);
        const u32 vector = Rd32(ctl, kCtlXfbVectorOffset + kCtlXfbBlock * k);
        if (!b.active) {
            if (b.stride || b.components || vector) problem("inactive buffer with a layout", k);
            continue;
        }
        x.any = true;
        if (vector < kCtlXfbVectorBias || vector >= kCtlXfbVectorBias + 32) {
            problem("captured attribute is not a generic vector", vector);
            continue;
        }
        b.generic = vector - kCtlXfbVectorBias;
        if (b.components == 0 || b.components > 4 || b.stride != b.components * 4) {
            problem("stride / component count", b.stride);
        }
    }
    return x;
}

} // namespace

std::optional<ControlInfo> ParseControl(std::span<const u8> ctl, std::string* error) {
    if (ctl.size() < kCtlMinSize) {
        SetError(error, "control section too small (%zu bytes)", ctl.size());
        return std::nullopt;
    }
    if (Rd32(ctl, 0) != kCtlMagic) {
        SetError(error, "bad control magic 0x%08x", Rd32(ctl, 0));
        return std::nullopt;
    }
    ControlInfo c;
    c.control_size = Rd32(ctl, kCtlSizeOffset);
    if (c.control_size < kCtlMinSize || c.control_size > ctl.size()) {
        SetError(error, "control size field 0x%x invalid for a %zu byte section", c.control_size, ctl.size());
        return std::nullopt;
    }
    c.code_size = Rd32(ctl, kCtlCodeSizeOffset);
    c.const_size = Rd32(ctl, kCtlConstSizeOffset);
    c.data_size = Rd32(ctl, kCtlDataSizeOffset);
    c.total_size = Rd32(ctl, kCtlTotalSizeOffset);
    c.code_offset = Rd32(ctl, kCtlCodeOffsetOffset);
    c.shared_size = Rd32(ctl, kCtlSharedSizeOffset);
    for (u32 i = 0; i < 3; ++i) {
        c.workgroup[i] = Rd32(ctl, kCtlWorkgroupOffset + 4 * i);
    }
    if (c.data_size == 0 || c.data_size > kMaxDataSize || c.total_size < c.data_size || c.total_size > kMaxDataSize) {
        SetError(error, "bad data sizes (data 0x%x, total 0x%x)", c.data_size, c.total_size);
        return std::nullopt;
    }
    const u32 aligned_const = (c.const_size + 0xff) & ~0xffu;
    if (c.total_size != c.data_size + aligned_const) {
        SetError(error, "total size 0x%x != data 0x%x + align256(c1 0x%x)", c.total_size, c.data_size, c.const_size);
        return std::nullopt;
    }
    if (c.IsCompute()) {
        if (c.code_offset == 0 || c.code_offset >= c.data_size || (c.code_offset & 7) != 0) {
            SetError(error, "bad compute code offset 0x%x", c.code_offset);
            return std::nullopt;
        }
        if (c.workgroup[0] == 0 || c.workgroup[1] == 0 || c.workgroup[2] == 0) {
            SetError(error, "compute workgroup size %ux%ux%u has a zero dimension", c.workgroup[0], c.workgroup[1],
                     c.workgroup[2]);
            return std::nullopt;
        }
    } else if (c.data_size < kGraphicsCodeOffset + kSphSize) {
        SetError(error, "graphics data section too small (0x%x)", c.data_size);
        return std::nullopt;
    }
    if (c.code_offset + c.code_size > c.data_size) {
        SetError(error, "code (offset 0x%x size 0x%x) exceeds data section 0x%x", c.code_offset, c.code_size, c.data_size);
        return std::nullopt;
    }
    if (!c.IsCompute()) {
        c.xfb = ParseXfb(ctl);
    }
    return c;
}

std::optional<StageSlot> StageFromData(const ControlInfo& info, std::span<const u8> data, std::string* error) {
    if (info.IsCompute()) {
        return StageSlot::Compute;
    }
    if (data.size() < kGraphicsCodeOffset + 4) {
        SetError(error, "data section too small for an SPH");
        return std::nullopt;
    }
    const u32 sph0 = Rd32(data, kGraphicsCodeOffset);
    switch ((sph0 >> 10) & 0xf) {
    case 1: return StageSlot::Vertex;
    case 2: return StageSlot::TessControl;
    case 3: return StageSlot::TessEval;
    case 4: return StageSlot::Geometry;
    case 5: return StageSlot::Fragment;
    case 0: SetError(error, "VertexA (dual vertex program) is not supported"); return std::nullopt;
    default: SetError(error, "unknown SPH shader type %u", (sph0 >> 10) & 0xf); return std::nullopt;
    }
}

std::string Hash128::Hex() const {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx", static_cast<unsigned long long>(hi),
                  static_cast<unsigned long long>(lo));
    return buf;
}

Hash128 HashBytes(const void* data, std::size_t size, u64 seed) {
    const u8* p = static_cast<const u8*>(data);
    const std::size_t nblocks = size / 16;
    u64 h1 = seed, h2 = seed;
    constexpr u64 c1 = 0x87c37b91114253d5ull, c2 = 0x4cf5ad432745937full;
    for (std::size_t i = 0; i < nblocks; ++i) {
        u64 k1, k2;
        std::memcpy(&k1, p + i * 16, 8);
        std::memcpy(&k2, p + i * 16 + 8, 8);
        k1 *= c1; k1 = Rotl(k1, 31); k1 *= c2; h1 ^= k1;
        h1 = Rotl(h1, 27); h1 += h2; h1 = h1 * 5 + 0x52dce729;
        k2 *= c2; k2 = Rotl(k2, 33); k2 *= c1; h2 ^= k2;
        h2 = Rotl(h2, 31); h2 += h1; h2 = h2 * 5 + 0x38495ab5;
    }
    const u8* tail = p + nblocks * 16;
    u64 k1 = 0, k2 = 0;
    switch (size & 15) {
    case 15: k2 ^= static_cast<u64>(tail[14]) << 48; [[fallthrough]];
    case 14: k2 ^= static_cast<u64>(tail[13]) << 40; [[fallthrough]];
    case 13: k2 ^= static_cast<u64>(tail[12]) << 32; [[fallthrough]];
    case 12: k2 ^= static_cast<u64>(tail[11]) << 24; [[fallthrough]];
    case 11: k2 ^= static_cast<u64>(tail[10]) << 16; [[fallthrough]];
    case 10: k2 ^= static_cast<u64>(tail[9]) << 8; [[fallthrough]];
    case 9: k2 ^= static_cast<u64>(tail[8]); k2 *= c2; k2 = Rotl(k2, 33); k2 *= c1; h2 ^= k2; [[fallthrough]];
    case 8: k1 ^= static_cast<u64>(tail[7]) << 56; [[fallthrough]];
    case 7: k1 ^= static_cast<u64>(tail[6]) << 48; [[fallthrough]];
    case 6: k1 ^= static_cast<u64>(tail[5]) << 40; [[fallthrough]];
    case 5: k1 ^= static_cast<u64>(tail[4]) << 32; [[fallthrough]];
    case 4: k1 ^= static_cast<u64>(tail[3]) << 24; [[fallthrough]];
    case 3: k1 ^= static_cast<u64>(tail[2]) << 16; [[fallthrough]];
    case 2: k1 ^= static_cast<u64>(tail[1]) << 8; [[fallthrough]];
    case 1: k1 ^= static_cast<u64>(tail[0]); k1 *= c1; k1 = Rotl(k1, 31); k1 *= c2; h1 ^= k1; break;
    default: break;
    }
    h1 ^= size;
    h2 ^= size;
    h1 += h2;
    h2 += h1;
    h1 = FMix(h1);
    h2 = FMix(h2);
    h1 += h2;
    h2 += h1;
    return {h1, h2};
}

Hash128 HashCombine(const Hash128& a, const Hash128& b) {
    const u64 words[4] = {a.lo, a.hi, b.lo, b.hi};
    return HashBytes(words, sizeof(words), 0x5eed);
}

std::shared_ptr<ShaderBlob> MakeBlob(std::span<const u8> data, std::span<const u8> ctl, std::string* error) {
    auto info = ParseControl(ctl, error);
    if (!info) {
        return nullptr;
    }
    if (data.size() < info->total_size) {
        SetError(error, "data snapshot has %zu bytes, control announces 0x%x", data.size(), info->total_size);
        return nullptr;
    }
    auto blob = std::make_shared<ShaderBlob>();
    blob->info = *info;
    blob->ctl.assign(ctl.begin(), ctl.begin() + info->control_size);
    blob->data.assign(data.begin(), data.begin() + info->total_size);
    if (blob->data.size() >= kDataHeaderSize) {
        std::fill(blob->data.begin() + kDataHeaderVolatileBegin, blob->data.begin() + kDataHeaderSize, u8{0});
    }
    const auto stage = StageFromData(*info, blob->data, error);
    if (!stage) {
        return nullptr;
    }
    blob->stage = *stage;
    blob->hash = HashBytes(blob->ctl.data(), blob->ctl.size(), HashBytes(blob->data.data(), blob->data.size()).lo);
    return blob;
}

void WriteC0StorageEntry(std::span<u8> c0, StageSlot stage, u32 slot, u64 address, u32 size) {
    const u32 offset = C0SsboWindowBase(stage) + slot * kC0SsboEntrySize;
    if (slot >= kNumSsbo || offset + kC0SsboEntrySize > c0.size()) {
        return;
    }
    const u32 words[4] = {static_cast<u32>(address), static_cast<u32>(address >> 32), size, 0};
    std::memcpy(c0.data() + offset, words, sizeof(words));
}

void WriteC0ComputeUniformEntry(std::span<u8> c0, u32 slot, u64 address, u32 size) {
    const u32 offset = kC0ComputeUboTableBase + slot * kC0SsboEntrySize;
    if (slot >= kNumUserUbo || offset + kC0SsboEntrySize > c0.size()) {
        return;
    }
    const u32 words[4] = {static_cast<u32>(address), static_cast<u32>(address >> 32), size, 0};
    std::memcpy(c0.data() + offset, words, sizeof(words));
}

void WriteC0ComputeGroupCount(std::span<u8> c0, u32 x, u32 y, u32 z) {
    const u32 words[3] = {x, y, z};
    if (kC0ComputeGroupCount + sizeof(words) <= c0.size()) {
        std::memcpy(c0.data() + kC0ComputeGroupCount, words, sizeof(words));
    }
}

} // namespace NvnVk::Shaders
