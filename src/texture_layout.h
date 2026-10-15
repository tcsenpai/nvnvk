// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVN-compatible texture storage layout: the exact sizes, alignments, strides and mip/layer offsets the real NVN driver
// of the game (Tegra X1, block-linear / pitch-linear) reports and uses for pool-backed textures. Pure functions, no
// Vulkan, no guest memory, no global state: shared by the NVN query handlers (nvnTextureBuilderGetStorageSize,
// nvnTextureGetStorageSize, ...), by the pool<->Vulkan-image texel conversion (TextureBacking) and by the tests.
//
// Ground truth: call traces of the real driver for several hundred pool-backed textures of the traced game (answers of
// nvnTextureBuilderGetStorageSize & co., see docs/nvn-layer.md). Reference algorithm: deko3d dk_image.cpp
// (zlib), eden src/video_core/textures/decoders.cpp.
//
// Terminology: GOB = 64 bytes x 8 rows = 512 bytes ("group of bytes"). A tile (a.k.a. block) is 1 GOB wide,
// 2^tile_h GOBs high, 2^tile_d GOBs deep. All "texels" quantities are in texels, "blocks" in compression blocks
// (1x1 for uncompressed formats), "bytes" in bytes of the guest memory layout. Mip levels are packed one after the
// other inside one layer; layers (array slices / cube faces) are `layer_stride` apart.

#pragma once

#include <array>
#include <cstdint>

namespace NvnVk::TextureLayout {

// NVNtextureTarget values (nvn.h)
inline constexpr std::uint32_t kTarget1D = 0;
inline constexpr std::uint32_t kTarget2D = 1;
inline constexpr std::uint32_t kTarget3D = 2;
inline constexpr std::uint32_t kTarget1DArray = 3;
inline constexpr std::uint32_t kTarget2DArray = 4;
inline constexpr std::uint32_t kTarget2DMultisample = 5;
inline constexpr std::uint32_t kTarget2DMultisampleArray = 6;
inline constexpr std::uint32_t kTargetRectangle = 7;
inline constexpr std::uint32_t kTargetCubemap = 8;
inline constexpr std::uint32_t kTargetCubemapArray = 9;
inline constexpr std::uint32_t kTargetBuffer = 10;

// NVNtextureFlags bits (nvn.h)
inline constexpr std::uint32_t kFlagDisplay = 0x1;
inline constexpr std::uint32_t kFlagVideoDecode = 0x2;
inline constexpr std::uint32_t kFlagImage = 0x4;
inline constexpr std::uint32_t kFlagCompressible = 0x8;
inline constexpr std::uint32_t kFlagLinear = 0x10;
inline constexpr std::uint32_t kFlagSparse = 0x20;
inline constexpr std::uint32_t kFlagLinearRenderTarget = 0x40;
inline constexpr std::uint32_t kFlagAdaptiveZcull = 0x80;
inline constexpr std::uint32_t kFlagDepth16PreferFastClear = 0x100;
inline constexpr std::uint32_t kFlagMinimalLayout = 0x200;
inline constexpr std::uint32_t kFlagZcullSupportStencil = 0x400;

inline constexpr std::uint32_t kMaxLevels = 20;

/// Static description of an NVNformat as laid out in memory.
struct FormatTraits {
    std::uint8_t block_w;          ///< texels per compression block, horizontally (1 for uncompressed)
    std::uint8_t block_h;
    std::uint8_t bytes_per_block;  ///< bytes per texel (uncompressed) or per block (BC/ASTC)
    bool compressed;
    bool depth;                    ///< has a depth aspect
    bool stencil;                  ///< has a stencil aspect
};

/// nullptr for NONE and for values outside the NVNformat enum.
[[nodiscard]] const FormatTraits* GetFormatTraits(std::uint32_t nvn_format);

/// The 8 opaque bytes of NVNpackagedTextureLayout (nvnTextureBuilderSetPackagedTextureLayout).
struct PackagedLayout {
    std::array<std::uint8_t, 8> bytes{};
    bool present{false};
};

/// Everything the layout depends on = the parameters of an NVNtextureBuilder.
struct TextureParams {
    std::uint32_t target{kTarget2D};
    std::uint32_t format{0};
    std::uint32_t flags{0};
    std::int32_t width{1};
    std::int32_t height{1};
    std::int32_t depth{1}; ///< depth of a 3D texture, number of layers of array targets (cubemap array: cubes)
    std::int32_t levels{1};
    std::int32_t samples{0};
    std::int64_t stride{0}; ///< pitch of LINEAR textures in bytes; 0 = driver picks
    PackagedLayout packaged{};
};

/// Geometry of one mip level inside a layer.
struct LevelInfo {
    std::uint64_t offset{};        ///< byte offset of the level from the start of the layer
    std::uint64_t size{};          ///< bytes the level occupies (whole tiles)
    std::uint32_t width{};         ///< texels (multisample: before sample expansion)
    std::uint32_t height{};
    std::uint32_t depth{};         ///< 3D depth of this level (1 for others)
    std::uint32_t width_blocks{};  ///< compression blocks, includes the sample expansion of multisampled targets
    std::uint32_t height_blocks{};
    std::uint32_t pitch_bytes{};   ///< bytes of one block row, padded to whole GOB widths (block-linear)
    std::uint8_t tile_h_log2{};    ///< tile height of THIS level in GOBs (log2): base tile shrunk for small levels
    std::uint8_t tile_d_log2{};    ///< tile depth of this level in GOBs (log2)
};

struct Layout {
    bool valid{false};              ///< false: unsupported/invalid parameters (error says why)
    const char* error{nullptr};
    bool linear{false};             ///< pitch-linear (NVN_TEXTURE_FLAGS_LINEAR_BIT)
    bool buffer{false};             ///< NVN_TEXTURE_TARGET_BUFFER
    const FormatTraits* format{nullptr};
    std::uint32_t levels{1};
    std::uint32_t layers{1};        ///< 6 for cubemaps, depth for arrays/cube arrays*6, 1 otherwise
    std::uint32_t sample_x{1};      ///< multisample expansion of the width (1,2,4)
    std::uint32_t sample_y{1};
    std::uint8_t tile_h_log2{};     ///< base-level tile height in GOBs (log2); 0 for linear
    std::uint8_t tile_d_log2{};     ///< base-level tile depth in GOBs (log2)
    std::uint64_t layer_stride{};   ///< bytes between layers (== total size / layers when layered)
    std::uint64_t size{};           ///< NVN storage size: what nvn*GetStorageSize returns
    std::uint64_t alignment{};      ///< NVN storage alignment: what nvn*GetStorageAlignment returns
    std::uint32_t stride{};         ///< pitch in bytes for LINEAR textures (what nvnTextureGetStride returns), 0 otherwise
    bool compressible{false};       ///< sector/kind compression (NVN_TEXTURE_FLAGS_COMPRESSIBLE_BIT honoured)
    std::array<LevelInfo, kMaxLevels> level{};
};

/// Computes the layout of a texture exactly as the real NVN driver does. Never throws, never allocates.
[[nodiscard]] Layout ComputeLayout(const TextureParams& params);

/// Shortcuts equal to ComputeLayout(p).size / .alignment (0 for invalid parameters).
[[nodiscard]] std::uint64_t StorageSize(const TextureParams& params);
[[nodiscard]] std::uint64_t StorageAlignment(const TextureParams& params);

/// Offset of (level, layer) from the texture start: layer * layer_stride + level[level].offset.
[[nodiscard]] std::uint64_t LevelLayerOffset(const Layout& layout, std::uint32_t level, std::uint32_t layer);

/// Tile height (GOBs, log2) of `level` for a base tile height of `base_log2` (deko3d adjustTileSize(shift, 8, rows)).
[[nodiscard]] std::uint32_t AdjustTileLog2(std::uint32_t base_log2, std::uint32_t unit_rows_per_gob, std::uint32_t extent);

// ----- device / pool / queue sizing queries (nvnDeviceGetInteger and friends) ---------------------------------

/// NVNmemoryPool storage alignment / size granularity / minimum size: every one of the game's 190 pools has a 4 KiB
/// aligned storage address and a size that is a multiple of 4 KiB (smallest: 4 KiB).
inline constexpr std::uint64_t kMemoryPoolAlignment = 0x1000;
/// Alignment of the storage of every non-compressible block-linear texture (one GOB; verified: all 490 placements).
inline constexpr std::uint64_t kTextureMinAlignment = 0x200;
/// Alignment/size granularity of compressible textures (the GPU big page).
inline constexpr std::uint64_t kTextureBigPage = 0x10000;

/// Result of nvnQueueBuilderGetQueueMemorySize for queue builder flags 0 and the given sizes in bytes (decoded from the
/// real driver, see texture_layout.cpp and docs/nvn-layer.md; exact for the game's queue, the fixed overhead is
/// calibrated on that one data point).
[[nodiscard]] std::uint64_t QueueMemorySize(std::uint32_t command_memory, std::uint32_t compute_memory,
                                            std::uint32_t control_memory);

} // namespace NvnVk::TextureLayout
