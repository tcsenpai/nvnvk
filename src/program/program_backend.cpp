// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "program/program_backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "nvn_vk_guest_memory.h"
#include "nvn_vk_runtime.h"
#include "program/pipeline_cache.h"

namespace NvnVk::Shaders {

struct ShaderProgramBackend::DeviceRuntime {
    Context* ctx{};
    std::unique_ptr<ProgramDevice> device;
    std::shared_ptr<ShaderManager> manager;
};

namespace {

std::string Format(const char* fmt, auto... args) {
    char buf[320];
    std::snprintf(buf, sizeof(buf), fmt, args...);
    return buf;
}

u32 DefaultThreads() {
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_THREADS")) {
        const int n = std::atoi(e);
        if (n > 0) {
            return static_cast<u32>(std::min(n, 64));
        }
    }
    const u32 hw = std::max(1u, std::thread::hardware_concurrency());
    return std::clamp(hw / 4, 2u, 4u);
}

} // namespace

std::shared_ptr<ShaderBlob> ReadShaderBlob(u64 data_address, u64 ctl, std::string* error) {
    GuestMemory& mem = Mem();
    std::vector<u8> head(kCtlSizeOffset + 4);
    if (!mem.ReadBlock(ctl, head.data(), head.size())) {
        if (error) *error = Format("control section 0x%llx is not mapped", static_cast<unsigned long long>(ctl));
        return nullptr;
    }
    const u32 ctl_size = PeekControlSize(head);
    if (ctl_size == 0) {
        if (error) *error = Format("control section 0x%llx has no valid header", static_cast<unsigned long long>(ctl));
        return nullptr;
    }
    std::vector<u8> ctl_bytes(ctl_size);
    if (!mem.ReadBlock(ctl, ctl_bytes.data(), ctl_bytes.size())) {
        if (error) *error = "control section unreadable";
        return nullptr;
    }
    std::string parse_error;
    const auto info = ParseControl(ctl_bytes, &parse_error);
    if (!info) {
        if (error) *error = parse_error;
        return nullptr;
    }
    // The data section (and the c[1] constants behind it) live in a SHADER_CODE memory pool.
    const auto hit = Runtime::Get().addresses.Resolve(data_address, info->total_size);
    if (!hit || !hit->pool) {
        if (error) *error = Format("shader data 0x%llx (+0x%x) is not inside a memory pool", static_cast<unsigned long long>(data_address), info->total_size);
        return nullptr;
    }
    const u8* data = hit->pool->host_ptr ? hit->pool->host_ptr + hit->offset
                                         : mem.HostPtr(hit->pool->guest_storage + hit->offset, info->total_size);
    if (!data) {
        if (error) *error = "shader data is not host-addressable";
        return nullptr;
    }
    return MakeBlob(std::span<const u8>{data, info->total_size}, ctl_bytes, error);
}

ShaderProgramBackend::ShaderProgramBackend() = default;

ShaderProgramBackend::~ShaderProgramBackend() {
    std::shared_ptr<DeviceRuntime> rt;
    {
        std::scoped_lock lock{mutex_};
        rt = std::move(runtime_);
    }
    // If the Context is still alive its shutdown hook will find an empty runtime; tear down here.
    if (rt && rt->manager) {
        rt->manager->Shutdown();
    }
}

void ShaderProgramBackend::SetOptions(ProgramBackendOptions options) {
    std::scoped_lock lock{mutex_};
    options_ = std::move(options);
}

ShaderProgramBackend::DeviceRuntime* ShaderProgramBackend::Ensure(Context& ctx) {
    std::scoped_lock lock{mutex_};
    if (runtime_ && runtime_->ctx == &ctx) {
        return runtime_.get();
    }
    if (failed_ctx_ == &ctx) {
        return nullptr;
    }
    if (runtime_) {
        // a different Context (tests re-create it): the old one's shutdown hook already ran or is about to
        runtime_->manager->Shutdown();
        runtime_.reset();
    }
    auto rt = std::make_shared<DeviceRuntime>();
    rt->ctx = &ctx;
    const bool cache_off = [&] {
        const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_CACHE");
        return e && e[0] == '0';
    }();
    const std::string cache_dir = cache_off ? std::string{} : options_.cache_dir.value_or(ShaderDiskCache::DefaultDirectory());
    rt->device = ProgramDevice::Create(ctx, cache_dir); // (the pipeline backend keeps its VkPipelineCache under the same directory)
    if (!rt->device) {
        failed_ctx_ = &ctx;
        return nullptr;
    }
    ShaderManagerConfig config;
    config.cache_dir = cache_dir;
    config.worker_threads = options_.worker_threads ? options_.worker_threads : DefaultThreads();
    config.log_every_stage = options_.log_every_stage || (::NvnVk::GetEnv("NVNVK_SHADER_LOG") != nullptr);
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_EAGER")) {
        const std::string v = e;
        if (v == "used") config.eager = EagerPolicy::Used;
        else if (v == "none") config.eager = EagerPolicy::None;
        else if (v == "all") config.eager = EagerPolicy::All;
        else if (v != "stored") NVNVK_LOG_WARN("program backend: NVNVK_SHADER_EAGER=%s is not stored|all|used|none, using stored", e);
    }
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_BG_THREADS")) {
        config.background_threads = static_cast<u32>(std::clamp(std::atoi(e), 0, 16));
    }
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_USED_LIST"); e && e[0] == '0') {
        config.use_used_list = false;
    }
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SHADER_WAIT_LOG_MS")) {
        config.log_wait_ms = std::atof(e);
    }
    rt->manager = std::make_shared<ShaderManager>(*rt->device, config);
    NVNVK_LOG_INFO("program backend: %u foreground + %u background (nice 19) shader worker threads, eager=%s, binary cache %s, "
                   "used list %zu blobs / %zu variants",
                   config.worker_threads,
                   config.eager == EagerPolicy::All || config.eager == EagerPolicy::Stored ? config.background_threads : 0u,
                   config.eager == EagerPolicy::All      ? "all"
                   : config.eager == EagerPolicy::Stored ? "stored"
                   : config.eager == EagerPolicy::Used   ? "used"
                                                         : "none",
                   rt->manager->Cache().Enabled() ? rt->manager->Cache().Root().c_str() : "disabled",
                   static_cast<std::size_t>(rt->manager->Stats().used_blobs_loaded),
                   static_cast<std::size_t>(rt->manager->Stats().used_variants_loaded));
    runtime_ = rt;
    std::weak_ptr<DeviceRuntime> weak = rt;
    // Context teardown: stop the workers and destroy every Vulkan object while the device is still alive.
    ctx.AddShutdownHook([this, weak] {
        std::shared_ptr<DeviceRuntime> r = weak.lock();
        if (!r) {
            return;
        }
        r->manager->Shutdown();
        {
            std::scoped_lock l{mutex_};
            if (runtime_ == r) {
                runtime_.reset();
            }
        }
        r->device.reset(); // ProgramDevice::~ProgramDevice needs the device: still valid inside the hook
    });
    return runtime_.get();
}

ProgramDevice* ShaderProgramBackend::Device(Context& ctx) {
    DeviceRuntime* rt = Ensure(ctx);
    return rt ? rt->device.get() : nullptr;
}

std::shared_ptr<ShaderManager> ShaderProgramBackend::Manager(Context& ctx) {
    DeviceRuntime* rt = Ensure(ctx);
    return rt ? rt->manager : nullptr;
}

bool ShaderProgramBackend::Compile(Context& ctx, Program& program, const StageInput* stages, std::size_t count) {
    DeviceRuntime* rt = Ensure(ctx);
    if (!rt) {
        return false; // reason logged by ProgramDevice::Create
    }
    std::shared_ptr<ShaderManager> manager = rt->manager;
    auto data = std::make_shared<ProgramData>();
    for (std::size_t i = 0; i < count; ++i) {
        std::string error;
        std::shared_ptr<ShaderBlob> blob = ReadShaderBlob(stages[i].code_address, stages[i].control, &error);
        if (!blob) {
            NVNVK_LOG_ERROR("nvnProgramSetShaders: stage %zu rejected: %s", i, error.c_str());
            return false;
        }
        if (stages[i].stage != ~0u) {
            const auto slot = StageSlotFromNvn(stages[i].stage);
            if (!slot || *slot != blob->stage) {
                NVNVK_LOG_ERROR("nvnProgramSetShaders: stage %zu declared as NVN stage %u but the shader is a %s shader", i,
                                stages[i].stage, StageName(blob->stage));
                return false;
            }
        }
        const u32 slot = static_cast<u32>(blob->stage);
        if (data->stages[slot]) {
            NVNVK_LOG_ERROR("nvnProgramSetShaders: two %s shaders in one program", StageName(blob->stage));
            return false;
        }
        data->stages[slot] = manager->GetStage(std::move(blob));
    }
    data->is_compute = data->stages[static_cast<u32>(StageSlot::Compute)] != nullptr;
    const u32 mask = data->StageMask();
    if (data->is_compute && mask != (1u << static_cast<u32>(StageSlot::Compute))) {
        NVNVK_LOG_ERROR("nvnProgramSetShaders: a compute shader cannot be combined with graphics stages");
        return false;
    }
    if (!data->is_compute && !data->stages[static_cast<u32>(StageSlot::Vertex)]) {
        NVNVK_LOG_ERROR("nvnProgramSetShaders: graphics program without a vertex shader (mask 0x%x)", mask);
        return false;
    }
    program.backend_data = std::move(data);
    return true;
}

ShaderProgramBackend& GetShaderProgramBackend() {
    static ShaderProgramBackend backend;
    return backend;
}

void HintProgramBind(Program& program) {
    if (auto data = std::static_pointer_cast<ProgramData>(program.backend_data)) {
        for (auto& stage : data->stages) {
            if (stage) {
                stage->HintBind();
            }
        }
    }
}

ProgramPipelineState ResolveProgram(Context& ctx, Program& program, const SpecInputs& inputs, WaitPolicy policy, ShaderManager* manager_hint) {
    ProgramPipelineState out;
    const ProgramData* const data = static_cast<const ProgramData*>(program.backend_data.get());
    if (!data) {
        out.error = "program has no shaders (nvnProgramSetShaders failed or was never called)";
        return out;
    }
    std::shared_ptr<ShaderManager> manager_owner;
    ShaderManager* manager = manager_hint;
    if (!manager) {
        manager_owner = GetShaderProgramBackend().Manager(ctx);
        manager = manager_owner.get();
    }
    if (!manager) {
        out.error = "program backend unavailable on this device";
        return out;
    }
    out.keep_alive = program.backend_data; // one reference count change (was: a typed copy plus this one)
    out.is_compute = data->is_compute;
    out.stage_mask = data->StageMask();
    struct Pick {
        StageSlot slot;
        StageEntry* entry;
        StageVariant* variant;
    };
    std::array<Pick, kStageSlotCount> picks{};
    u32 n = 0;
    for (u32 i = 0; i < kStageSlotCount; ++i) {
        if (data->stages[i]) {
            picks[n++] = {static_cast<StageSlot>(i), data->stages[i].get(),
                          data->stages[i]->VariantFor(static_cast<StageSlot>(i), inputs, policy == WaitPolicy::Block)};
        }
    }
    bool pending = false;
    for (u32 i = 0; i < n; ++i) {
        Pick& p = picks[i];
        if (!p.variant->Done()) {
            if (policy == WaitPolicy::Block) {
                manager->WaitFor(*p.entry, *p.variant);
            } else {
                pending = true;
                continue;
            }
        }
        if (p.variant->Failed()) {
            out.error = Format("%s shader %s failed: %s", StageName(p.slot), p.entry->blob->hash.Hex().c_str(),
                               p.variant->error.c_str());
            out.status = ProgramPipelineState::Status::Failed;
            return out;
        }
    }
    if (pending) {
        out.status = ProgramPipelineState::Status::Pending;
        return out;
    }
    for (u32 i = 0; i < n; ++i) {
        const Pick& p = picks[i];
        const u32 slot = static_cast<u32>(p.slot);
        StageBinding& b = out.stages[slot];
        b.stage = p.slot;
        b.code = &p.variant->code;
        b.iface = &p.variant->iface;
        b.constants_address = p.entry->ConstantsAddress();
        b.constants_size = p.entry->ConstantsSize();
        b.program_hash = p.entry->blob->hash.lo;
        if (slot < kGraphicsStageSlotCount) {
            out.bind_shaders[slot] = p.variant->code.shader;
        }
    }
    out.vertex_input_mask = out.stages[static_cast<u32>(StageSlot::Vertex)].iface
                                ? out.stages[static_cast<u32>(StageSlot::Vertex)].iface->vertex_input_mask
                                : 0;
    out.status = ProgramPipelineState::Status::Ready;
    return out;
}

std::string ProgramBackendReport(Context& ctx) {
    auto manager = GetShaderProgramBackend().Manager(ctx);
    if (!manager) {
        return "program backend unavailable";
    }
    const ShaderManagerStats s = manager->Stats();
    char buf[1800];
    const ShaderCacheStats& c = s.cache;
    std::snprintf(buf, sizeof(buf),
                  "program backend: %llu stage requests, %llu unique blobs, %llu variants; translated %llu, disk cache hits "
                  "%llu stores %llu, failed %llu; urgent jobs %llu, prefetch jobs %llu (used list at start: %llu blobs / %llu "
                  "variants, %llu new variants this session); draw waits %llu (total %.1f ms, max %.1f ms, %llu over 10 ms; "
                  "%llu had not started, %llu already compiling); worker time translate %.0f ms, vkCreateShadersEXT %.0f ms; "
                  "queued %llu; bind hints %llu; cache writes (background thread): %llu queued, %llu written, stores_dropped %llu "
                  "(queue full), %llu failed, %llu still queued (peak %.1f MiB), longest write %.0f ms; cache loads %llu (max %.1f ms, "
                  "%llu over 10 ms), %llu served from the write queue; used list lines dropped %llu",
                  static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.blobs),
                  static_cast<unsigned long long>(s.variants), static_cast<unsigned long long>(s.translated),
                  static_cast<unsigned long long>(s.cache_hits), static_cast<unsigned long long>(s.cache_stores),
                  static_cast<unsigned long long>(s.failed), static_cast<unsigned long long>(s.urgent_jobs),
                  static_cast<unsigned long long>(s.prefetch_jobs), static_cast<unsigned long long>(s.used_blobs_loaded),
                  static_cast<unsigned long long>(s.used_variants_loaded), static_cast<unsigned long long>(s.used_variants_new),
                  static_cast<unsigned long long>(s.draw_waits), s.draw_wait_ms, s.max_draw_wait_ms,
                  static_cast<unsigned long long>(s.draw_waits_gt10ms), static_cast<unsigned long long>(s.draw_waits_queued),
                  static_cast<unsigned long long>(s.draw_waits_working), s.translate_ms, s.create_ms,
                  static_cast<unsigned long long>(s.queued), static_cast<unsigned long long>(s.bind_hints),
                  static_cast<unsigned long long>(c.stores_queued), static_cast<unsigned long long>(c.stores),
                  static_cast<unsigned long long>(c.stores_dropped), static_cast<unsigned long long>(c.store_failed),
                  static_cast<unsigned long long>(c.writer.pending_ops), static_cast<double>(c.writer.peak_pending_bytes) / 1048576.0,
                  c.writer.max_op_ms, static_cast<unsigned long long>(c.loads), c.load_ms_max,
                  static_cast<unsigned long long>(c.loads_over_10ms), static_cast<unsigned long long>(c.hits_from_queue),
                  static_cast<unsigned long long>(s.used_list_dropped));
    std::string out = buf;
    if (manager->device.pipelines) {
        out += "\n" + manager->device.pipelines->Report();
    }
    return out;
}

} // namespace NvnVk::Shaders
