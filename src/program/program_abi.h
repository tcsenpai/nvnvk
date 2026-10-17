// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// NVN shader program ABI: layout of the control/data sections the game hands to nvnProgramSetShaders[Ext] and the
// constants of the descriptor model (see docs/shader-translation.md). Pure logic, no Vulkan, no shader_recompiler: unit
// tested in nvnvk-test (program_tests).

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "nvn_vk_types.h"

namespace NvnVk::Shaders {

// ---------------------------------------------------------------------------------------------------------
// Control / data section layout (verified on 8592 unique stage blobs of the game, docs/shader-translation.md)
// ---------------------------------------------------------------------------------------------------------
inline constexpr u32 kCtlMagic = 0x98761234;
inline constexpr u32 kDataMagic = 0x12345678;
inline constexpr u32 kCtlSizeOffset = 0x20;       ///< u32: size of the control section (0x880 on 8511/8592 shaders)
inline constexpr u32 kCtlCodeSizeOffset = 0x6f8;  ///< u32: bytes of shader body (from the SPH for graphics, from the first insn for compute)
inline constexpr u32 kCtlConstSizeOffset = 0x6fc; ///< u32: bytes of the per-shader constant buffer c[1]
inline constexpr u32 kCtlDataSizeOffset = 0x700;  ///< u32: bytes of the data section in the pool (0x100 aligned)
inline constexpr u32 kCtlTotalSizeOffset = 0x704; ///< u32: data size + align256(c[1] size): c[1] lives right behind the data
inline constexpr u32 kCtlCodeOffsetOffset = 0x708; ///< u32: 0x30 = graphics (SPH at data+0x30), else compute (first insn, 0x100)
inline constexpr u32 kCtlSharedSizeOffset = 0x710; ///< u32: compute shared memory bytes [INFERENCE, 3/27 shaders declare it]
inline constexpr u32 kCtlWorkgroupOffset = 0x748;  ///< 3 x u32: compute workgroup size
inline constexpr u32 kCtlMinSize = kCtlWorkgroupOffset + 12;
inline constexpr u32 kCtlMaxSize = 0x400000;
inline constexpr u32 kMaxDataSize = 0x400000;
inline constexpr u32 kGraphicsCodeOffset = 0x30;   ///< offset of the SPH in the data section of graphics shaders
inline constexpr u32 kSphSize = 0x50;
/// The driver stores run-time values (program pointer ...) in data[4..0x30) at SetShaders time. Zeroed in the blob so
/// identical shaders get identical hashes (the same normalization NvnTrace used for the 8592 dumps).
inline constexpr u32 kDataHeaderVolatileBegin = 4;
inline constexpr u32 kDataHeaderSize = 0x30;

/// Pipeline stage slot. Same numbering as shader_recompiler's `Shader::Stage` (VertexB..Compute) and the NVN driver's
/// c[0] layout (`0x110 + 0x100 * slot` = storage buffer table of that stage).
enum class StageSlot : u32 { Vertex = 0, TessControl = 1, TessEval = 2, Geometry = 3, Fragment = 4, Compute = 5 };
inline constexpr u32 kStageSlotCount = 6;
inline constexpr u32 kGraphicsStageSlotCount = 5;

[[nodiscard]] const char* StageName(StageSlot slot);
/// Nvn::ShaderStage (VERTEX 0, FRAGMENT 1, GEOMETRY 2, TESS_CONTROL 3, TESS_EVALUATION 4, COMPUTE 5) -> slot.
[[nodiscard]] std::optional<StageSlot> StageSlotFromNvn(u32 nvn_stage);
[[nodiscard]] u32 NvnStageFromSlot(StageSlot slot);

// ---------------------------------------------------------------------------------------------------------
// Transform feedback (stream-out) layout of a graphics program, found in the control section (derived from the 28 vertex
// blobs of the game that use it, all cross-checked against the SPH output map; docs/nvn-layer.md). Four buffers, k = 0..3:
//   u16 stride[k]   at 0x6dc + 2k        bytes per captured vertex in buffer k
//   u8  active[k]   at 0x6e8 + k         buffer k captures something
//   u32 count[k]    at 0x4dc + 0x80 * k  number of 32-bit components captured into buffer k
//   u32 vector[k]   at 0x0dc + 0x80 * k  0x20 + index of the generic output vector whose components 0..count-1 are captured
// (every other word of the two 0x200 byte tables is 0 on all 8592 blobs; anything else is reported as unsupported).
// ---------------------------------------------------------------------------------------------------------
inline constexpr u32 kXfbBuffers = 4;
inline constexpr u32 kCtlXfbStrideOffset = 0x6dc;
inline constexpr u32 kCtlXfbActiveOffset = 0x6e8;
inline constexpr u32 kCtlXfbCountOffset = 0x4dc;
inline constexpr u32 kCtlXfbVectorOffset = 0x0dc;
inline constexpr u32 kCtlXfbBlock = 0x80;
inline constexpr u32 kCtlXfbVectorBias = 0x20;

struct XfbBufferLayout {
    bool active{};
    u32 stride{};     ///< bytes per vertex
    u32 generic{};    ///< generic output vector index (Generic<n>X = attribute 32 + 4n)
    u32 components{}; ///< components x.. captured, each 4 bytes
};
struct XfbLayout {
    std::array<XfbBufferLayout, kXfbBuffers> buffers{};
    bool any{};
    std::string unsupported; ///< non-empty: the control section declares something this parser does not understand
};

struct ControlInfo {
    u32 control_size{};
    u32 code_size{};
    u32 const_size{};   ///< c[1] bytes
    u32 data_size{};
    u32 total_size{};   ///< data + c[1] (what must be snapshotted from the pool)
    u32 code_offset{};  ///< 0x30 graphics / 0x100 compute
    u32 shared_size{};
    std::array<u32, 3> workgroup{};
    XfbLayout xfb;      ///< graphics only
    [[nodiscard]] bool IsCompute() const { return code_offset != kGraphicsCodeOffset; }
    /// Offset of the c[1] constants inside the snapshot (right behind the data section).
    [[nodiscard]] u32 ConstOffset() const { return data_size; }
};

/// Parses and validates a control section. On failure returns nullopt and describes why in `error`.
[[nodiscard]] std::optional<ControlInfo> ParseControl(std::span<const u8> ctl, std::string* error);

/// The first 0x24 bytes are enough to learn the control size: returns it (validated) or 0.
[[nodiscard]] u32 PeekControlSize(std::span<const u8> head);

/// Graphics: stage from the SPH (`common0.shader_type`, bits 10..13: 0 VertexA, 1 VertexB, 2 TessControl, 3 TessEval,
/// 4 Geometry, 5 Pixel) found at data+0x30. VertexA (dual vertex programs) is reported as nullopt (unsupported, the
/// game has none). Compute blobs have no SPH.
[[nodiscard]] std::optional<StageSlot> StageFromData(const ControlInfo& info, std::span<const u8> data,
                                                     std::string* error);

// ---------------------------------------------------------------------------------------------------------
// Blob identity
// ---------------------------------------------------------------------------------------------------------
struct Hash128 {
    u64 lo{};
    u64 hi{};
    bool operator==(const Hash128&) const = default;
    [[nodiscard]] std::string Hex() const;
};
struct Hash128Hasher {
    std::size_t operator()(const Hash128& h) const noexcept { return static_cast<std::size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ull)); }
};
/// MurmurHash3 x64 128 (public domain algorithm), seeded.
[[nodiscard]] Hash128 HashBytes(const void* data, std::size_t size, u64 seed = 0);
[[nodiscard]] Hash128 HashCombine(const Hash128& a, const Hash128& b);

/// An immutable snapshot of one shader stage as the game provided it.
struct ShaderBlob {
    std::vector<u8> data; ///< `total_size` bytes: data section + c[1] constants; header bytes [4, 0x30) zeroed
    std::vector<u8> ctl;
    ControlInfo info;
    StageSlot stage{StageSlot::Vertex};
    Hash128 hash;         ///< over data + control
};

/// Builds a blob from raw bytes (data may be longer than `total_size`; it is truncated). Validates everything the
/// translator relies on and determines the stage; returns nullptr and fills `error` otherwise.
[[nodiscard]] std::shared_ptr<ShaderBlob> MakeBlob(std::span<const u8> data, std::span<const u8> ctl, std::string* error);

// ---------------------------------------------------------------------------------------------------------
// Descriptor model (see docs/shader-translation.md "Descriptor model")
//
// Every stage owns one descriptor set (set index = StageSlot, compute: set 0 of the same 5-set layout array) and *all* sets
// use the same universal VkDescriptorSetLayout, so all shader objects of a draw have identical set-layout arrays and push
// constant ranges (VUID-vkCmdDraw-None-08878/08879). Binding numbers are fixed per NVN slot:
//   UBO       binding = cbuf index (0..16): c[0] driver table, c[1] static constants, c[2] handle table, c[3+i] NVN UBO i
//   SSBO      binding = kSsboBase + i  (NVN storage buffer i = c[0] table entry 0x110 + 0x100*stage + 0x10*i)
//   texture   binding = kTexBase + i   (c[2][0x20 + 8*i], combined image sampler)
//   image     binding = kImgBase + i   (c[2][0x120 + 8*i], storage image)
//   global UBO binding = kGlobalUboBase + i (compute only: NVN uniform buffer i read with global loads through its c[0] entry
//              0x210 + 0x10*i, a storage buffer descriptor over the uniform buffer's memory)
//   image texture binding = kImgTexBase + i (a texture instruction whose handle is image slot i, c[2][0x120 + 8*i]: the image
//              bound at that slot as a combined image sampler; the compiler emits TXQ on the image descriptor for imageSize())
// shader_recompiler numbers bindings densely per stage; ProgramTranslator rewrites the SPIR-V decorations afterwards.
// ---------------------------------------------------------------------------------------------------------
inline constexpr u32 kNumUbo = 17;
inline constexpr u32 kUboBase = 0;
inline constexpr u32 kNumUserUbo = 14;       ///< NVN uniform buffer bindings 0..13 = cbuf 3..16
inline constexpr u32 kUserUboCbufBase = 3;
inline constexpr u32 kNumSsbo = 16;
inline constexpr u32 kSsboBase = kUboBase + kNumUbo;
inline constexpr u32 kNumTex = 32;
inline constexpr u32 kTexBase = kSsboBase + kNumSsbo;
inline constexpr u32 kNumImg = 8;
inline constexpr u32 kImgBase = kTexBase + kNumTex;
inline constexpr u32 kNumGlobalUbo = kNumUserUbo;
inline constexpr u32 kGlobalUboBase = kImgBase + kNumImg;
inline constexpr u32 kNumImgTex = kNumImg;
inline constexpr u32 kImgTexBase = kGlobalUboBase + kNumGlobalUbo;
inline constexpr u32 kNumBindings = kImgTexBase + kNumImgTex;

// c[0]: NVN driver constants
inline constexpr u32 kC0SsboTableBase = 0x110;  ///< + 0x100 * StageSlot + 0x10 * i  (compute uses the TessEval window, 0x310)
inline constexpr u32 kC0SsboStageStride = 0x100;
inline constexpr u32 kC0SsboEntrySize = 0x10;   ///< {u32 addr_lo, u32 addr_hi, u32 size, u32 unused}
/// Compute only: uniform buffer table, entry i = NVN uniform buffer binding i {addr lo, addr hi, size, 0} at 0x210 + 0x10 * i. The NVN
/// driver's compute path (nvnCommandBufferBindUniformBuffer with the compute stage) writes every binding there and additionally binds
/// bindings 0..4 as hardware constant buffers c[3..7] (a compute launch has 8 of them); compiled compute shaders read bindings >= 5 with
/// global loads through this entry. Found by static analysis of the NVN driver (identical in SDK 16.2 and 19.3; docs/shader-translation.md).
inline constexpr u32 kC0ComputeUboTableBase = 0x210;
/// Compute only: the dispatch's work group counts x, y, z (u32 each), what compiled shaders read for gl_NumWorkGroups (the driver's
/// DispatchCompute stores them there before it uploads c[0]; same driver analysis).
inline constexpr u32 kC0ComputeGroupCount = 0x200;
inline constexpr u32 kC0BaseVertex = 0x640;
inline constexpr u32 kC0BaseInstance = 0x644;
inline constexpr u32 kC0DrawId = 0x648;
inline constexpr u32 kC0Size = 0x700;           ///< size the draw path allocates for a stage's c[0]
// c[2]: bound texture / image handle table
inline constexpr u32 kC2TextureBase = 0x20;
inline constexpr u32 kC2TextureStride = 8;
inline constexpr u32 kC2ImageBase = 0x120;
inline constexpr u32 kC2Size = 0x160;

/// First offset of the stage's SSBO window in c[0].
[[nodiscard]] constexpr u32 C0SsboWindowBase(StageSlot stage) {
    return kC0SsboTableBase + kC0SsboStageStride * (stage == StageSlot::Compute ? 2u : static_cast<u32>(stage));
}
/// NVN storage buffer index of a c[0] offset for `stage`, or -1 when the offset is not an entry start of the window.
[[nodiscard]] constexpr int StorageSlotFromC0Offset(StageSlot stage, u32 offset) {
    const u32 base = C0SsboWindowBase(stage);
    if (offset < base || offset >= base + kNumSsbo * kC0SsboEntrySize || (offset - base) % kC0SsboEntrySize != 0) {
        return -1;
    }
    return static_cast<int>((offset - base) / kC0SsboEntrySize);
}
/// Compute: NVN uniform buffer binding of a c[0] offset inside the compute uniform buffer table, or -1 (other stages: always -1).
[[nodiscard]] constexpr int ComputeUniformSlotFromC0Offset(StageSlot stage, u32 offset) {
    if (stage != StageSlot::Compute || offset < kC0ComputeUboTableBase || offset >= kC0ComputeUboTableBase + kNumUserUbo * kC0SsboEntrySize ||
        (offset - kC0ComputeUboTableBase) % kC0SsboEntrySize != 0) {
        return -1;
    }
    return static_cast<int>((offset - kC0ComputeUboTableBase) / kC0SsboEntrySize);
}
/// Texture binding slot from a c[2] offset, or -1.
[[nodiscard]] constexpr int TextureSlotFromC2Offset(u32 offset) {
    if (offset < kC2TextureBase || offset >= kC2TextureBase + kNumTex * kC2TextureStride ||
        (offset - kC2TextureBase) % kC2TextureStride != 0) {
        return -1;
    }
    return static_cast<int>((offset - kC2TextureBase) / kC2TextureStride);
}
/// Image binding slot from a c[2] offset, or -1.
[[nodiscard]] constexpr int ImageSlotFromC2Offset(u32 offset) {
    if (offset < kC2ImageBase || offset >= kC2ImageBase + kNumImg * kC2TextureStride ||
        (offset - kC2ImageBase) % kC2TextureStride != 0) {
        return -1;
    }
    return static_cast<int>((offset - kC2ImageBase) / kC2TextureStride);
}

/// Pseudo texture handles the Environment hands to the translator for c[2] reads so that ReadTextureType & co can
/// identify the binding slot (the real handle values are only known at draw time and never enter the SPIR-V).
inline constexpr u32 kPseudoHandleTag = 0x7C000000;
[[nodiscard]] constexpr u32 PseudoTextureHandle(u32 slot) { return kPseudoHandleTag | slot; }
[[nodiscard]] constexpr u32 PseudoImageHandle(u32 slot) { return kPseudoHandleTag | 0x100 | slot; }

/// Writes one c[0] storage-buffer table entry ({addr lo, addr hi, size, 0}) for NVN storage buffer `slot` of `stage`.
void WriteC0StorageEntry(std::span<u8> c0, StageSlot stage, u32 slot, u64 address, u32 size);
/// Compute: writes the c[0] uniform buffer table entry ({addr lo, addr hi, size, 0}) of NVN uniform buffer binding `slot`.
void WriteC0ComputeUniformEntry(std::span<u8> c0, u32 slot, u64 address, u32 size);
/// Compute: writes the work group counts of a dispatch (kC0ComputeGroupCount).
void WriteC0ComputeGroupCount(std::span<u8> c0, u32 x, u32 y, u32 z);

} // namespace NvnVk::Shaders
