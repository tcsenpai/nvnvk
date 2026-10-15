// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The real NvnVk::ProgramBackend: nvnProgramSetShaders[Ext] -> shader blobs -> lazy background translation / VkShaderEXT
// creation (shader_manager.h). Install with `NvnVk::SetProgramBackend(&Program::GetShaderProgramBackend())` before the game
// calls nvnProgramSetShaders; the draw path then uses program_interface.h.

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "nvn_vk_objects.h"
#include "program/program_interface.h"

namespace NvnVk::Shaders {

/// What a Program holds after a successful Compile (Program::backend_data).
struct ProgramData {
    std::array<std::shared_ptr<StageEntry>, kStageSlotCount> stages;
    bool is_compute{};
    [[nodiscard]] u32 StageMask() const {
        u32 m = 0;
        for (u32 i = 0; i < kStageSlotCount; ++i) {
            m |= stages[i] ? 1u << i : 0u;
        }
        return m;
    }
};

struct ProgramBackendOptions {
    /// Shader binary cache directory; default ShaderDiskCache::DefaultDirectory() (env NVNVK_CACHE_DIR, else
    /// ~/.cache/nvnvk). Empty string disables the disk cache. Env NVNVK_SHADER_CACHE=0 also disables it.
    std::optional<std::string> cache_dir;
    /// Worker threads (default: env NVNVK_SHADER_THREADS, else clamp(hardware_concurrency / 4, 2, 4), foreground only).
    u32 worker_threads{0};
    bool log_every_stage{};
};

/// Reads the control section at guest pointer `ctl` and the data section at NVNbufferAddress `data_address` (inside a
/// memory pool registered in the Runtime) into a validated ShaderBlob. nullptr + `error` on failure.
[[nodiscard]] std::shared_ptr<ShaderBlob> ReadShaderBlob(u64 data_address, u64 ctl, std::string* error);

class ShaderProgramBackend final : public ProgramBackend {
public:
    ShaderProgramBackend();
    ~ShaderProgramBackend() override;

    /// Options apply to the next device runtime that gets created (set before the first Compile).
    void SetOptions(ProgramBackendOptions options);

    bool Compile(Context& ctx, Program& program, const StageInput* stages, std::size_t count) override;

    /// The per-Context device objects / manager (created on first use; null when the device cannot run the backend).
    [[nodiscard]] ProgramDevice* Device(Context& ctx);
    [[nodiscard]] std::shared_ptr<ShaderManager> Manager(Context& ctx);

private:
    struct DeviceRuntime;
    DeviceRuntime* Ensure(Context& ctx);

    std::mutex mutex_;
    ProgramBackendOptions options_;
    std::shared_ptr<DeviceRuntime> runtime_;
    Context* failed_ctx_{}; ///< a Context ProgramDevice::Create already failed for (logged once)
};

/// Process-wide instance (what the embedder installs).
[[nodiscard]] ShaderProgramBackend& GetShaderProgramBackend();

/// Human readable multi-line statistics (translations, cache hits, draw waits ...) for logs and tests.
[[nodiscard]] std::string ProgramBackendReport(Context& ctx);

} // namespace NvnVk::Shaders
