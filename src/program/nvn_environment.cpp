// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "program/nvn_environment.h"

#include <algorithm>
#include <cstring>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/program_header.h"

namespace NvnVk::Shaders {

NvnEnvironment::NvnEnvironment(const ShaderBlob& blob, const AnswerTable& answers) : blob_{blob}, answers_{answers} {
    is_proprietary_driver = true; // folds every immediate c[1] read into the SPIR-V (BRX jump tables, constants)
    start_address = blob.info.code_offset;
    switch (blob.stage) {
    case StageSlot::Vertex: stage = Shader::Stage::VertexB; break;
    case StageSlot::TessControl: stage = Shader::Stage::TessellationControl; break;
    case StageSlot::TessEval: stage = Shader::Stage::TessellationEval; break;
    case StageSlot::Geometry: stage = Shader::Stage::Geometry; break;
    case StageSlot::Fragment: stage = Shader::Stage::Fragment; break;
    case StageSlot::Compute: stage = Shader::Stage::Compute; break;
    }
    if (blob.stage == StageSlot::Compute) {
        cfg_start_ = blob.info.code_offset;
        workgroup_size_ = blob.info.workgroup;
        shared_memory_size_ = blob.info.shared_size;
    } else {
        std::memcpy(&sph, blob.data.data() + kGraphicsCodeOffset, sizeof(sph));
        cfg_start_ = kGraphicsCodeOffset + static_cast<u32>(sizeof(Shader::ProgramHeader));
        local_memory_size_ = static_cast<u32>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
    }
}

void NvnEnvironment::Problem(std::string text) {
    if (std::find(problems_.begin(), problems_.end(), text) == problems_.end()) {
        problems_.push_back(std::move(text));
    }
}

u64 NvnEnvironment::ReadInstruction(u32 address) {
    // The code lives in the data section; the c[1] constants behind it are not code.
    if (address + sizeof(u64) > blob_.info.data_size) {
        ++oob_reads_;
        // Not "return 0": the recompiler decodes a zero word as a NOP and its control-flow walk has no upper bound, so a stage whose code
        // never reaches an EXIT / unconditional branch would run through the zero padding for minutes instead of failing. TranslateOnce
        // reports the exception as the translation error.
        throw Shader::InvalidArgument("instruction read outside the data section at 0x{:x} (code size 0x{:x})", address,
                                      blob_.info.data_size);
    }
    u64 value;
    std::memcpy(&value, blob_.data.data() + address, sizeof(value));
    return value;
}

u32 NvnEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    if (cbuf_index == 1) {
        // c[1]: per-shader constants, static, uploaded by the NVN driver right behind the data section.
        if (cbuf_offset + 4 <= blob_.info.const_size) {
            u32 value;
            std::memcpy(&value, blob_.data.data() + blob_.info.ConstOffset() + cbuf_offset, 4);
            return value;
        }
        ++unbacked_c1_reads_;
        return 0;
    }
    if (cbuf_index == 2) {
        // c[2]: bound texture/image handle table. The values are only known at draw time and never enter the SPIR-V;
        // the translator only needs *which binding slot* a handle comes from, so hand out a slot token.
        if (const int slot = TextureSlotFromC2Offset(cbuf_offset); slot >= 0) {
            return PseudoTextureHandle(static_cast<u32>(slot));
        }
        if (const int slot = ImageSlotFromC2Offset(cbuf_offset); slot >= 0) {
            return PseudoImageHandle(static_cast<u32>(slot));
        }
        Problem("c[2] read at unmapped offset 0x" + std::to_string(cbuf_offset));
        return 0;
    }
    return 0; // c[0] and c[3..] stay runtime uniform buffer reads
}

bool NvnEnvironment::DecodePseudoHandle(u32 raw, QueryKind& kind, u32& slot) {
    if ((raw & 0xFFFFF000u) != kPseudoHandleTag) {
        return false;
    }
    const bool image = (raw & 0x100) != 0;
    slot = raw & 0xff;
    if (slot >= (image ? kNumImg : kNumTex)) {
        return false;
    }
    kind = image ? QueryKind::Image : QueryKind::Texture;
    return true;
}

u8 NvnEnvironment::Answer(u32 raw_handle) {
    QueryKind kind;
    u32 slot;
    if (!DecodePseudoHandle(raw_handle, kind, slot)) {
        Problem("texture handle is not a c[2] slot token (bindless handle outside c[2])");
        return kDefaultTextureAnswer;
    }
    const QueryId id{kind, static_cast<u8>(slot)};
    queries_.insert(id);
    return answers_.Lookup(id);
}

Shader::TextureType NvnEnvironment::ReadTextureType(u32 raw_handle) {
    return static_cast<Shader::TextureType>(DecodeTexType(Answer(raw_handle)));
}

Shader::TexturePixelFormat NvnEnvironment::ReadTexturePixelFormat(u32 raw_handle) {
    // Only asked for when the host cannot fetch SNORM texel buffers (HostTranslateInfo::support_snorm_render_buffer = true).
    (void)Answer(raw_handle);
    Problem("ReadTexturePixelFormat was called although support_snorm_render_buffer is set");
    return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
}

bool NvnEnvironment::IsTexturePixelFormatInteger(u32 raw_handle) { return DecodeIsInteger(Answer(raw_handle)); }

std::optional<Shader::ReplaceConstant> NvnEnvironment::GetReplaceConstBuffer(u32 bank, u32 offset) {
    if (bank != 0) {
        return std::nullopt;
    }
    switch (offset) {
    case kC0BaseVertex: return Shader::ReplaceConstant::BaseVertex;
    case kC0BaseInstance: return Shader::ReplaceConstant::BaseInstance;
    case kC0DrawId: return Shader::ReplaceConstant::DrawID;
    default: return std::nullopt;
    }
}

} // namespace NvnVk::Shaders
