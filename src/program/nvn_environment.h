// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Shader::Environment for NVN shader blobs (docs/shader-translation.md "Environment"). One instance per translation:
// it owns mutable caches of the recompiler and the record of every runtime input the translator asked for.

#pragma once

#include <set>

#include "shader_recompiler/environment.h"
#include "program/translator.h"

namespace NvnVk::Shaders {

class NvnEnvironment final : public Shader::Environment {
public:
    NvnEnvironment(const ShaderBlob& blob, const AnswerTable& answers);

    u64 ReadInstruction(u32 address) override;
    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;
    Shader::TextureType ReadTextureType(u32 raw_handle) override;
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override;
    bool IsTexturePixelFormatInteger(u32 raw_handle) override;
    u32 ReadViewportTransformState() override { return 1; } // NVN: scale/offset viewports only
    u32 TextureBoundBuffer() const override { return 2; }   // handles live in c[2]
    u32 LocalMemorySize() const override { return local_memory_size_; }
    u32 SharedMemorySize() const override { return shared_memory_size_; }
    std::array<u32, 3> WorkgroupSize() const override { return workgroup_size_; }
    bool HasHLEMacroState() const override { return true; } // c[0] base vertex/instance/draw id become builtins
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override;
    void Dump(u64, u64) override {}

    /// Offset the control-flow graph must start at (graphics: behind the SPH, compute: the first instruction).
    [[nodiscard]] u32 CfgStart() const { return cfg_start_; }
    [[nodiscard]] bool IsCompute() const { return stage == Shader::Stage::Compute; }

    // ---- what the translator asked for ---------------------------------------------------------------
    [[nodiscard]] const std::set<QueryId>& Queries() const { return queries_; }
    /// Problems that make the result unusable under the descriptor model (empty when fine).
    [[nodiscard]] const std::vector<std::string>& Problems() const { return problems_; }
    [[nodiscard]] u32 OutOfRangeInstructionReads() const { return oob_reads_; }
    [[nodiscard]] u32 UnbackedC1Reads() const { return unbacked_c1_reads_; }

private:
    const ShaderBlob& blob_;
    const AnswerTable& answers_;
    u32 cfg_start_{};
    u32 local_memory_size_{};
    u32 shared_memory_size_{};
    std::array<u32, 3> workgroup_size_{};
    std::set<QueryId> queries_;
    std::vector<std::string> problems_;
    u32 oob_reads_{};
    u32 unbacked_c1_reads_{};

    void Problem(std::string text);
    bool DecodePseudoHandle(u32 raw, QueryKind& kind, u32& slot);
    u8 Answer(u32 raw_handle);
};

} // namespace NvnVk::Shaders
