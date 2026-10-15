// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// See texture_layout.h. The algorithm follows deko3d's dk_image.cpp (zlib licence, (c) fincs et al.), which models the
// Tegra X1 block-linear layout exactly the way NVN does; where NVN differs (decided against the real driver's answers
// for the several hundred pool-backed textures of the traced game) the difference is called out:
//   * a texture carrying an NVNpackagedTextureLayout takes its tile height/depth from the packaged layout word 0
//     (bits 0-3 = log2 tile height in GOBs, bits 4-7 = log2 tile depth in GOBs) instead of the size heuristic;
//   * only textures whose format has a hardware compression kind (depth/stencil, 4/8/16 byte colour formats) and that
//     carry NVN_TEXTURE_FLAGS_COMPRESSIBLE get the special memory kind, i.e. 64 KiB (big page) size and alignment.

#include "texture_layout.h"

#include <algorithm>

namespace NvnVk::TextureLayout {

namespace {

constexpr FormatTraits MakeTraits(std::uint8_t bw, std::uint8_t bh, std::uint8_t bpb, bool c, bool d, bool s) {
    return FormatTraits{bw, bh, bpb, c, d, s};
}

#define TRAIT(name, bw, bh, bpb, c, d, s) MakeTraits(bw, bh, bpb, c, d, s)
constexpr FormatTraits kTraits[] = {
#include "texture_layout_formats.inc"
};
#undef TRAIT

constexpr std::uint64_t kGobBytes = 512;
constexpr std::uint64_t kBigPage = 0x10000;

constexpr std::uint32_t PickTileLog2(std::uint32_t gobs) {
    if (gobs >= 16) return 4;
    if (gobs >= 8) return 3;
    if (gobs >= 4) return 2;
    if (gobs >= 2) return 1;
    return 0;
}

constexpr std::uint32_t AdjustMip(std::uint32_t size, std::uint32_t level) {
    size = level >= 32 ? 0 : size >> level;
    return size ? size : 1;
}

constexpr std::uint32_t DivCeil(std::uint32_t a, std::uint32_t b) {
    return (a + b - 1) / b;
}

constexpr std::uint64_t AlignUp(std::uint64_t v, std::uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

/// True when the driver picks a compressed memory kind for this format (deko3d pickImageMemoryKind: depth/stencil
/// formats and colour formats of 4/8/16 bytes per texel/block; 1/2/3/6/12 byte formats have none).
bool HasCompressionKind(const FormatTraits& f) {
    if (f.depth || f.stencil) {
        return true;
    }
    return f.bytes_per_block == 4 || f.bytes_per_block == 8 || f.bytes_per_block == 16;
}

Layout Fail(Layout l, const char* why) {
    l.valid = false;
    l.error = why;
    return l;
}

} // namespace

const FormatTraits* GetFormatTraits(std::uint32_t nvn_format) {
    if (nvn_format == 0 || nvn_format >= sizeof(kTraits) / sizeof(kTraits[0])) {
        return nullptr;
    }
    return &kTraits[nvn_format];
}

std::uint32_t AdjustTileLog2(std::uint32_t base_log2, std::uint32_t unit_rows_per_gob, std::uint32_t extent) {
    std::uint32_t shift = base_log2;
    if (!shift) {
        return 0;
    }
    std::uint32_t x = unit_rows_per_gob << (shift - 1);
    if (x >= extent) {
        while (--shift) {
            x >>= 1;
            if (x < extent) {
                break;
            }
        }
    }
    return shift;
}

Layout ComputeLayout(const TextureParams& p) {
    Layout out{};
    out.valid = false;
    const FormatTraits* fmt = GetFormatTraits(p.format);
    if (!fmt) {
        return Fail(out, "invalid or NONE texture format");
    }
    out.format = fmt;
    if (p.target > kTargetBuffer) {
        return Fail(out, "invalid texture target");
    }
    if (p.width < 1 || p.height < 0 || p.depth < 0 || p.levels < 1 || p.levels > static_cast<int>(kMaxLevels)) {
        return Fail(out, "invalid texture size or level count");
    }
    if (p.flags & kFlagSparse) {
        return Fail(out, "sparse textures are not supported");
    }

    const std::uint32_t target = p.target;
    std::uint32_t dims = 2;
    if (target == kTarget1D || target == kTarget1DArray || target == kTargetBuffer) {
        dims = 1;
    } else if (target == kTarget3D) {
        dims = 3;
    }
    bool has_layers = target == kTarget1DArray || target == kTarget2DArray || target == kTarget2DMultisampleArray ||
                      target == kTargetCubemapArray;
    std::uint32_t width = static_cast<std::uint32_t>(p.width);
    std::uint32_t height = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(p.height));
    std::uint32_t depth = std::max<std::uint32_t>(1, static_cast<std::uint32_t>(p.depth));
    std::uint32_t layers = 1;
    switch (target) {
    case kTarget1DArray:
        layers = height; // 1D arrays carry their layer count in the height
        height = 1;
        break;
    case kTarget1D:
    case kTargetBuffer:
        height = 1;
        break;
    case kTarget2DArray:
    case kTarget2DMultisampleArray:
        layers = depth;
        break;
    case kTargetCubemap:
        layers = 6;
        has_layers = true;
        break;
    case kTargetCubemapArray:
        layers = depth * 6;
        break;
    default:
        break;
    }
    if (target != kTarget3D && !has_layers) {
        depth = 1;
    }
    if (has_layers) {
        depth = layers; // deko3d keeps the layer count in dimension 2; alignLayerSize uses it as the "depth"
    }

    std::uint32_t levels = static_cast<std::uint32_t>(p.levels);
    if (target == kTarget2DMultisample || target == kTarget2DMultisampleArray || target == kTargetRectangle ||
        target == kTargetBuffer) {
        levels = 1;
    }

    switch (p.samples) {
    case 2:
        out.sample_x = 2;
        out.sample_y = 1;
        break;
    case 4:
        out.sample_x = 2;
        out.sample_y = 2;
        break;
    case 8:
        out.sample_x = 4;
        out.sample_y = 2;
        break;
    default:
        out.sample_x = 1;
        out.sample_y = 1;
        break;
    }
    if (target != kTarget2DMultisample && target != kTarget2DMultisampleArray) {
        out.sample_x = out.sample_y = 1;
    }

    out.levels = levels;
    out.layers = layers;
    out.buffer = target == kTargetBuffer;
    const std::uint32_t bpb = fmt->bytes_per_block;

    if (target == kTargetBuffer) {
        out.size = static_cast<std::uint64_t>(bpb) * width;
        out.layer_stride = out.size;
        out.alignment = bpb == 12 ? 4 : bpb;
        out.level[0] = LevelInfo{0, out.size, width, 1, 1, width, 1, 0, 0, 0};
        out.valid = true;
        return out;
    }

    if (p.flags & kFlagLinear) {
        if (dims != 2 || has_layers) {
            return Fail(out, "pitch-linear textures must be 2D and not layered");
        }
        if (levels > 1) {
            return Fail(out, "pitch-linear textures cannot have mip levels");
        }
        out.linear = true;
        out.alignment = (p.flags & kFlagLinearRenderTarget) ? 128 : 32;
        std::uint64_t stride = p.stride > 0 ? static_cast<std::uint64_t>(p.stride) : AlignUp(static_cast<std::uint64_t>(bpb) * width, out.alignment);
        out.stride = static_cast<std::uint32_t>(stride);
        out.layer_stride = stride * DivCeil(height, fmt->block_h);
        out.size = out.layer_stride;
        out.level[0] = LevelInfo{0, out.size, width, height, 1, DivCeil(width, fmt->block_w), DivCeil(height, fmt->block_h),
                                 out.stride, 0, 0};
        out.valid = true;
        return out;
    }

    // ---- block linear ----
    std::uint32_t tile_h = 0;
    std::uint32_t tile_d = 0;
    if (p.packaged.present) {
        const std::uint32_t word0 = static_cast<std::uint32_t>(p.packaged.bytes[0]) |
                                    (static_cast<std::uint32_t>(p.packaged.bytes[1]) << 8) |
                                    (static_cast<std::uint32_t>(p.packaged.bytes[2]) << 16) |
                                    (static_cast<std::uint32_t>(p.packaged.bytes[3]) << 24);
        tile_h = word0 & 0xF;
        tile_d = (word0 >> 4) & 0xF;
        if (tile_h > 5 || tile_d > 5) {
            return Fail(out, "packaged texture layout carries an out-of-range tile size");
        }
    } else if (p.flags & kFlagVideoDecode) {
        tile_h = 1;
    } else if (dims == 2) {
        std::uint32_t actual_height = height * out.sample_y;
        if (fmt->block_h > 1) {
            actual_height = DivCeil(actual_height, fmt->block_h);
        }
        const std::uint32_t height_and_half = actual_height + actual_height / 2;
        tile_h = PickTileLog2((height_and_half + 7) / 8);
    } else if (dims == 3) {
        const std::uint32_t depth_and_half = depth + depth / 2;
        tile_d = PickTileLog2(depth_and_half);
    }
    out.tile_h_log2 = static_cast<std::uint8_t>(tile_h);
    out.tile_d_log2 = static_cast<std::uint8_t>(tile_d);

    std::uint64_t offset = 0;
    for (std::uint32_t i = 0; i < levels; ++i) {
        LevelInfo& lv = out.level[i];
        lv.width = AdjustMip(width, i);
        lv.height = dims >= 2 ? AdjustMip(height, i) : 1;
        lv.depth = dims >= 3 ? AdjustMip(depth, i) : 1;
        lv.width_blocks = DivCeil(AdjustMip(width * out.sample_x, i), fmt->block_w);
        lv.height_blocks = dims >= 2 ? DivCeil(AdjustMip(height * out.sample_y, i), fmt->block_h) : 1;
        const std::uint32_t level_depth = lv.depth;
        const std::uint32_t width_bytes = lv.width_blocks * bpb;
        const std::uint32_t lt_h = AdjustTileLog2(tile_h, 8, lv.height_blocks);
        const std::uint32_t lt_d = AdjustTileLog2(tile_d, 1, level_depth);
        const std::uint32_t width_gobs = (width_bytes + 63) / 64;
        const std::uint32_t height_gobs = (lv.height_blocks + 7) / 8;
        const std::uint32_t width_tiles = width_gobs;
        const std::uint32_t height_tiles = (height_gobs + (1u << lt_h) - 1) >> lt_h;
        const std::uint32_t depth_tiles = (level_depth + (1u << lt_d) - 1) >> lt_d;
        lv.tile_h_log2 = static_cast<std::uint8_t>(lt_h);
        lv.tile_d_log2 = static_cast<std::uint8_t>(lt_d);
        lv.pitch_bytes = width_gobs * 64;
        lv.offset = offset;
        lv.size = (static_cast<std::uint64_t>(width_tiles) * height_tiles * depth_tiles) << (9 + lt_h + lt_d);
        offset += lv.size;
    }

    std::uint64_t layer_size = offset;
    if (has_layers) {
        std::uint32_t lt_h = tile_h;
        const std::uint32_t base_blocks_h = DivCeil(height, fmt->block_h);
        while (lt_h != 0 && base_blocks_h <= (8u << (lt_h - 1))) {
            --lt_h;
        }
        std::uint32_t lt_d = tile_d;
        while (lt_d != 0 && depth <= (1u << (lt_d - 1))) {
            --lt_d;
        }
        layer_size = AlignUp(layer_size, kGobBytes << (lt_h + lt_d));
    }
    out.layer_stride = layer_size;
    out.size = has_layers ? layer_size * layers : layer_size;

    out.compressible = (p.flags & kFlagCompressible) != 0 && HasCompressionKind(*fmt);
    if (out.compressible) {
        out.size = AlignUp(out.size, kBigPage);
        out.alignment = kBigPage;
    } else {
        out.alignment = kGobBytes;
    }
    out.valid = true;
    return out;
}

std::uint64_t StorageSize(const TextureParams& params) {
    const Layout l = ComputeLayout(params);
    return l.valid ? l.size : 0;
}

std::uint64_t StorageAlignment(const TextureParams& params) {
    const Layout l = ComputeLayout(params);
    return l.valid ? l.alignment : 0;
}

std::uint64_t LevelLayerOffset(const Layout& layout, std::uint32_t level, std::uint32_t layer) {
    return static_cast<std::uint64_t>(layer) * layout.layer_stride + layout.level[level].offset;
}

std::uint64_t QueueMemorySize(std::uint32_t command_memory, std::uint32_t compute_memory, std::uint32_t control_memory) {
    // Decoded from the real nvnQueueBuilderGetQueueMemorySize (nnSdk .text+0x4b9c80, unset sizes default to
    // 0x10000 / 0x40000 / 0x4000, see the caller):
    //   total = command + control + AlignUp(fixed' + (compute / (K + 0x600)) * (0x600 + K), 4096)
    //   fixed' = AlignUp(P, 256) where P = (queue builder flag bit0 ? 0 : AlignUp((l2words << 10) + 4 * recommended + 252, 256))
    //            + (device capability bit 0x100 ? 0x9400 : 0x7b00) + zcull save/restore area (flag bit1 clears it);
    //   K = capability bit 0x100 ? 0x700 : 0x200. recommended = SHADER_SCRATCH_MEMORY_SCALE_FACTOR_RECOMMENDED (256),
    //   zcull alignment 32 (retail DeviceConstantsNX). The remaining device words (the zcull area size, the capability
    //   bit, one scratch word) are not observable; the single point the game exercises
    //   (0x100000 / 0x40000 / 0x80000 -> 0x1ca000) pins the sum to AlignUp(fixed' + 0x40000, 4096) = 0x4a000, i.e.
    //   fixed' in (0x9000, 0xa000]; 0xa000 is used. Queue builder flags other than 0 are not modelled (logged by the caller).
    constexpr std::uint64_t kK = 0x200;
    constexpr std::uint64_t kFixed = 0xa000;
    const std::uint64_t unit = kK + 0x600;
    const std::uint64_t compute_part = (static_cast<std::uint64_t>(compute_memory) / unit) * unit;
    return static_cast<std::uint64_t>(command_memory) + control_memory + AlignUp(AlignUp(kFixed, 256) + compute_part, 4096);
}

} // namespace NvnVk::TextureLayout
