// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Program object lifecycle and shader upload. The SASS -> SPIR-V translation belongs to the shader milestone and is
// reached through the installed ProgramBackend: the default one fails loudly (returns false), the emulator
// installs one that accepts the program and skips the draws that would use it (see SkipUnimplementedProgramBackend).

#include "api/nvn_vk_api_common.h"

namespace NvnVk::Api {

namespace {

/// Reads `count` shader stage descriptors of `stride` bytes each ({data address, control pointer, ...}) and hands
/// them to the program backend.
bool SetShaderStages(const char* fn, std::uint64_t program, std::int32_t count, std::uint64_t array,
                     std::size_t stride) {
    Context* ctx = Ctx(fn);
    auto p = Need(RT().programs, program, fn, "program");
    if (!ctx || !p || count <= 0 || count > 6) {
        return false;
    }
    std::vector<ProgramBackend::StageInput> stages;
    for (std::int32_t i = 0; i < count; ++i) {
        Nvn::ShaderData d{};
        if (!Mem().ReadBlock(array + static_cast<std::uint64_t>(i) * stride, &d, sizeof(d))) {
            NVNVK_LOG_ERROR("%s: stage data array 0x%llx is not mapped", fn, static_cast<unsigned long long>(array));
            return false;
        }
        stages.push_back({~0u, d.data, d.control});
    }
    p->compiled = RT().program_backend->Compile(*ctx, *p, stages.data(), stages.size());
    return p->compiled;
}

} // namespace

bool nvnProgramInitialize(std::uint64_t program, std::uint64_t) { // @note: object only; shader translation goes through the ProgramBackend
    Context* ctx = Ctx(__func__);
    if (!ctx) return false;
    RT().programs.Insert(program, std::make_shared<Program>(*ctx));
    return true;
}

void nvnProgramFinalize(std::uint64_t program) {
    RT().programs.Erase(program);
}

bool nvnProgramSetShaders(std::uint64_t program, std::int32_t count, std::uint64_t stage_data) { // @note: forwards to the installed ProgramBackend (NVNshaderData, stride 16); the default backend fails loudly (SASS -> SPIR-V is milestone 2)
    return SetShaderStages(__func__, program, count, stage_data, sizeof(Nvn::ShaderData));
}

bool nvnProgramSetShadersExt(std::uint64_t program, std::int32_t count, std::uint64_t stage_data) { // @note: forwards to the installed ProgramBackend (NVNshaderDataExt = {data, control, reserved}, stride 24); the game uses this one
    return SetShaderStages(__func__, program, count, stage_data, 24);
}

} // namespace NvnVk::Api
