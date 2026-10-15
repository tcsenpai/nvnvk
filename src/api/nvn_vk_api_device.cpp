// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Device, queue, sync and event entry points.

#include <chrono>

#include "api/nvn_vk_api_common.h"
#include "nvn_vk_draw.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_frame_dump.h"
#include "nvn_vk_sampler_prof.h"
#include "texture_layout.h"

namespace NvnVk::Api {

// ---- DeviceBuilder ---------------------------------------------------------------------------------

void nvnDeviceBuilderSetDefaults(std::uint64_t builder) {
    (void)SD<Guest::DeviceBuilderData>(builder, __func__);
}

void nvnDeviceBuilderSetFlags(std::uint64_t builder, std::int32_t flags) {
    if (auto* b = S<Guest::DeviceBuilderData>(builder, __func__)) {
        b->flags = static_cast<u32>(flags);
    }
}

std::int32_t nvnDeviceBuilderGetFlags(std::uint64_t builder) {
    const auto* b = S<Guest::DeviceBuilderData>(builder, __func__);
    return b ? static_cast<std::int32_t>(b->flags) : 0;
}

// ---- Device ----------------------------------------------------------------------------------------

bool nvnDeviceInitialize(std::uint64_t device, std::uint64_t builder) {
    const auto* b = S<Guest::DeviceBuilderData>(builder, __func__);
    if (!b) {
        return false;
    }
    if (!RT().memory) {
        NVNVK_LOG_ERROR("nvnDeviceInitialize: SetGuestMemory() was not called");
        return false;
    }
    if (!RT().EnsureContext()) {
        return false;
    }
    RT().device = {};
    RT().device.flags = b->flags;
    RT().device_address = device;
    Canary::Arm(device, GuestType::Device);
    return true;
}

void nvnDeviceFinalize(std::uint64_t device) {
    Canary::Disarm(device, GuestType::Device, __func__);
    ShutdownRuntime();
}

std::uint32_t nvnDeviceGetDepthMode(std::uint64_t) {
    return static_cast<u32>(RT().device.depth_mode);
}

void nvnDeviceSetDepthMode(std::uint64_t, std::uint32_t mode) {
    RT().device.depth_mode = static_cast<Nvn::DepthMode>(mode);
}

std::uint32_t nvnDeviceGetWindowOriginMode(std::uint64_t) {
    return static_cast<u32>(RT().device.origin_mode);
}

void nvnDeviceSetWindowOriginMode(std::uint64_t, std::uint32_t mode) {
    RT().device.origin_mode = static_cast<Nvn::WindowOriginMode>(mode);
}

void nvnDeviceGetInteger(std::uint64_t, std::uint32_t pname, std::uint64_t out) { // @note: answers are the retail Switch values (DeviceConstantsNX)
    s32 value = 0;
    switch (static_cast<Nvn::DeviceInfo>(pname)) {
    case Nvn::DeviceInfo::API_MAJOR_VERSION:
        value = 53;
        break;
    case Nvn::DeviceInfo::API_MINOR_VERSION:
        value = 105;
        break;
#define DEVICE_INFO(name)                                                                          \
    case Nvn::DeviceInfo::name:                                                                    \
        value = Nvn::DeviceConstantsNX::name;                                                      \
        break;
#include "nvn_vk_device_info.inc"
#undef DEVICE_INFO
    case Nvn::DeviceInfo::SUPPORTS_DEBUG_LAYER:
    case Nvn::DeviceInfo::DEBUG_GROUPS_MAX_DOMAIN_ID:
    case Nvn::DeviceInfo::EVENTS_SUPPORT_REDUCTION_OPERATIONS:
        value = 0;
        break;
    default:
        NVNVK_LOG_WARN("nvnDeviceGetInteger: unknown pname 0x%x", pname);
        break;
    }
    StoreOut<s32>(out, value, __func__);
}

std::uint64_t nvnDeviceGetTextureHandle(std::uint64_t, std::int32_t texture_id, std::int32_t sampler_id) {
    return (static_cast<u64>(static_cast<u32>(texture_id)) & kHandleTextureMask) |
           (static_cast<u64>(static_cast<u32>(sampler_id)) << kHandleSamplerShift);
}

std::uint64_t nvnDeviceGetTexelFetchHandle(std::uint64_t, std::int32_t texture_id) { // @note: [INFERENCE] sampler id 0
    return static_cast<u64>(static_cast<u32>(texture_id)) & kHandleTextureMask;
}

std::uint64_t nvnDeviceGetImageHandle(std::uint64_t, std::int32_t texture_id) { // @note: [INFERENCE] same encoding as texel fetch
    return static_cast<u64>(static_cast<u32>(texture_id)) & kHandleTextureMask;
}

std::uint64_t nvnDeviceGetSeparateTextureHandle(std::uint64_t, std::int32_t texture_id) { // @note: [INFERENCE] texture id only; OR with a separate sampler handle gives the combined handle
    return static_cast<u64>(static_cast<u32>(texture_id)) & kHandleTextureMask;
}

std::uint64_t nvnDeviceGetSeparateSamplerHandle(std::uint64_t, std::int32_t sampler_id) { // @note: [INFERENCE] sampler id << 20
    return static_cast<u64>(static_cast<u32>(sampler_id)) << kHandleSamplerShift;
}

std::uint64_t nvnDeviceGetCurrentTimestampInNanoseconds(std::uint64_t) {
    using namespace std::chrono;
    return static_cast<u64>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

std::uint64_t nvnDeviceGetTimestampInNanoseconds(std::uint64_t, std::uint64_t counter_data) { // @note: GPU timestamp ticks * timestampPeriod
    Context* ctx = Ctx(__func__);
    const auto* c = G<Nvn::CounterData>(counter_data, __func__);
    if (!ctx || !c) {
        return 0;
    }
    return static_cast<u64>(static_cast<double>(c->timestamp) * ctx->caps.timestamp_period_ns);
}

void nvnDeviceFinalizeCommandHandle(std::uint64_t, std::uint64_t handle) {
    RT().ReleaseCommandHandle(handle);
}

// ---- QueueBuilder ----------------------------------------------------------------------------------

void nvnQueueBuilderSetDefaults(std::uint64_t builder) {
    if (auto* b = SD<Guest::QueueBuilderData>(builder, __func__)) {
        b->priority = 100; // real SetDefaults: str w8(=100), [builder+56]; the sizes stay unset (device defaults)
    }
}

void nvnQueueBuilderSetDevice(std::uint64_t builder, std::uint64_t device) {
    if (auto* b = SDev<Guest::QueueBuilderData>(builder, __func__)) b->device = device;
}

#define QUEUE_BUILDER_SET(fn, field, type)                                                          \
    void fn(std::uint64_t builder, type value) {                                                    \
        if (auto* b = S<Guest::QueueBuilderData>(builder, #fn)) b->field = value;                   \
    }
#define QUEUE_BUILDER_SET_SIZE(fn, field, bit)                                                      \
    void fn(std::uint64_t builder, std::uint64_t value) {                                           \
        if (auto* b = S<Guest::QueueBuilderData>(builder, #fn)) {                                  \
            b->field = static_cast<u32>(value);                                                     \
            b->set_mask |= Guest::QueueSet::bit;                                                    \
        }                                                                                           \
    }
QUEUE_BUILDER_SET(nvnQueueBuilderSetFlags, flags, std::int32_t)
QUEUE_BUILDER_SET_SIZE(nvnQueueBuilderSetCommandMemorySize, command_memory_size, Command)
QUEUE_BUILDER_SET_SIZE(nvnQueueBuilderSetComputeMemorySize, compute_memory_size, Compute)
QUEUE_BUILDER_SET_SIZE(nvnQueueBuilderSetControlMemorySize, control_memory_size, Control)
QUEUE_BUILDER_SET_SIZE(nvnQueueBuilderSetCommandFlushThreshold, command_flush_threshold, FlushThreshold)
QUEUE_BUILDER_SET(nvnQueueBuilderSetQueuePriority, priority, std::uint32_t)
#undef QUEUE_BUILDER_SET
#undef QUEUE_BUILDER_SET_SIZE

void nvnQueueBuilderSetQueueMemory(std::uint64_t builder, std::uint64_t memory, std::uint64_t size) {
    if (auto* b = S<Guest::QueueBuilderData>(builder, __func__)) {
        b->queue_memory = memory;
        b->queue_memory_size = static_cast<u32>(size);
    }
}

// Like the real driver: the NVNboolean result tells whether the size was set explicitly, *out is the stored value
// (0 when unset).
#define QUEUE_BUILDER_GET_SIZE(fn, field, bit)                                                      \
    bool fn(std::uint64_t builder, std::uint64_t out) {                                             \
        const auto* b = S<Guest::QueueBuilderData>(builder, #fn);                                  \
        if (!b) return false;                                                                       \
        StoreOut<s32>(out, static_cast<s32>(b->field), #fn);                                        \
        return (b->set_mask & Guest::QueueSet::bit) != 0;                                           \
    }
QUEUE_BUILDER_GET_SIZE(nvnQueueBuilderGetCommandMemorySize, command_memory_size, Command)
QUEUE_BUILDER_GET_SIZE(nvnQueueBuilderGetComputeMemorySize, compute_memory_size, Compute)
QUEUE_BUILDER_GET_SIZE(nvnQueueBuilderGetControlMemorySize, control_memory_size, Control)
QUEUE_BUILDER_GET_SIZE(nvnQueueBuilderGetCommandFlushThreshold, command_flush_threshold, FlushThreshold)
#undef QUEUE_BUILDER_GET_SIZE

std::uint64_t nvnQueueBuilderGetDevice(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    return b ? b->device : 0;
}

std::int32_t nvnQueueBuilderGetFlags(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    return b ? static_cast<s32>(b->flags) : 0;
}

std::uint64_t nvnQueueBuilderGetMemory(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    return b ? b->queue_memory : 0;
}

std::int32_t nvnQueueBuilderGetMemorySize(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    return b ? static_cast<s32>(b->queue_memory_size) : 0;
}

// The queue memory the game must supply: command + control + AlignUp(fixed + compute scratch, 4096); formula decoded
// from the real driver (TextureLayout::QueueMemorySize), unset sizes use the device defaults like the real code.
std::uint64_t nvnQueueBuilderGetQueueMemorySize(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    if (!b) return 0;
    namespace DeviceConstantsNX = Nvn::DeviceConstantsNX;
    const u32 command = (b->set_mask & Guest::QueueSet::Command) ? b->command_memory_size
                                                                  : DeviceConstantsNX::QUEUE_COMMAND_MEMORY_DEFAULT_SIZE;
    const u32 compute = (b->set_mask & Guest::QueueSet::Compute) ? b->compute_memory_size
                                                                  : DeviceConstantsNX::QUEUE_COMPUTE_MEMORY_DEFAULT_SIZE;
    const u32 control = (b->set_mask & Guest::QueueSet::Control) ? b->control_memory_size
                                                                  : DeviceConstantsNX::QUEUE_CONTROL_MEMORY_DEFAULT_SIZE;
    if (b->flags != 0) {
        NVNVK_LOG_ERROR("nvnQueueBuilderGetQueueMemorySize: queue builder flags 0x%x change the real driver's "
                        "result (fragment interlock / zcull scratch) by an unknown amount; using the flags=0 value",
                        b->flags);
    }
    return TextureLayout::QueueMemorySize(command, compute, control);
}

std::uint32_t nvnQueueBuilderGetQueuePriority(std::uint64_t builder) {
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    return b ? b->priority : 0;
}

// ---- Queue -----------------------------------------------------------------------------------------

bool nvnQueueInitialize(std::uint64_t queue, std::uint64_t builder) { // @note: one VkQueue serves all NVN queues; queue memory sizes are ignored
    Context* ctx = Ctx(__func__);
    const auto* b = S<Guest::QueueBuilderData>(builder, __func__);
    if (!ctx || !b) {
        return false;
    }
    auto q = std::make_shared<Queue>(*ctx);
    q->flags = b->flags;
    q->priority = b->priority;
    RT().queues.Insert(queue, std::move(q));
    return true;
}

void nvnQueueFinalize(std::uint64_t queue) {
    if (Context* ctx = RT().Ctx()) {
        ctx->WaitIdle();
    }
    RT().queues.Erase(queue);
}

/// NVNVK_ASYNC_SUBMIT: every nvnCommandBufferFenceSync in the lists (nested calls included) will fence its sync when the replay reaches
/// it; until then guest-side waits must not trust the sync's previous fence value.
static void NotePendingFences(const CommandList& list) {
    if (!list.has_fences) {
        return;
    }
    for (const Command& c : list.commands) {
        if (const auto* f = std::get_if<CmdFenceSync>(&c)) {
            if (f->sync) f->sync->NotePendingFence();
        } else if (const auto* call = std::get_if<CmdCallCommands>(&c)) {
            if (call->list) NotePendingFences(*call->list);
        }
    }
}

/// Replays recorded command lists into one Vulkan submission (the body of nvnQueueSubmitCommands).
static void ReplaySubmission(Context& ctx, const std::vector<std::shared_ptr<const CommandList>>& lists) {
    SampleProf::StartThisThread();
    const auto t0 = std::chrono::steady_clock::now();
    SubmitSession session(ctx);
    Executor executor(ctx, session, RT().device);
    for (const auto& l : lists) {
        executor.Run(*l);
    }
    executor.Finish();
    Perf().record_ns.fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - t0).count()),
                               std::memory_order_relaxed);
    session.Flush();
    FrameDump::NoteSubmit(lists.size());
    RT().DrainDeferredFrees(); // lists the guest threads released since the last replay (destroyed here, not in BeginRecording)
}

void nvnQueueSubmitCommands(std::uint64_t queue, std::int32_t count, std::uint64_t handles) {
    Context* ctx = Ctx(__func__);
    if (!ctx || !Need(RT().queues, queue, __func__, "queue")) {
        return;
    }
    if (count <= 0) {
        return;
    }
    std::vector<u64> hv(static_cast<std::size_t>(count));
    if (!Mem().ReadBlock(handles, hv.data(), hv.size() * sizeof(u64))) {
        NVNVK_LOG_ERROR("nvnQueueSubmitCommands: handle array 0x%llx is not mapped", static_cast<unsigned long long>(handles));
        return;
    }
    std::vector<std::shared_ptr<const CommandList>> lists;
    for (u64 h : hv) {
        auto list = RT().FindCommandList(h);
        if (!list) {
            NVNVK_LOG_ERROR("nvnQueueSubmitCommands: unknown command handle 0x%llx", static_cast<unsigned long long>(h));
            continue;
        }
        lists.push_back(std::move(list));
    }
    DrawDevice& dd = GetDrawDevice(*ctx);
    if (dd.AsyncSubmit()) {
        // NVNVK_ASYNC_SUBMIT: the replay runs on the NvnSubmit thread in submission order while the guest keeps running game code.
        // The lists (shared, immutable) keep every object they reference alive until the replay finished.
        Perf().async_jobs.fetch_add(1, std::memory_order_relaxed);
        for (const auto& l : lists) {
            NotePendingFences(*l);
        }
        const u64 blocked = dd.submit_queue.Enqueue(
            [ctx, lists = std::move(lists)] { ReplaySubmission(*ctx, lists); }, /*max_backlog=*/6, "submit(replay)");
        if (blocked) {
            Perf().async_backlog_ns.fetch_add(blocked, std::memory_order_relaxed);
        }
        return;
    }
    ReplaySubmission(*ctx, lists);
}

void nvnQueueFlush(std::uint64_t) { // @note: submissions are issued to Vulkan immediately; nothing is batched
}

void nvnQueueFinish(std::uint64_t queue) {
    Context* ctx = Ctx(__func__);
    if (!ctx || !Need(RT().queues, queue, __func__, "queue")) {
        return;
    }
    GetDrawDevice(*ctx).DrainSubmits();
    ctx->WaitTimelineGuest(ctx->LastSubmittedValue(), ~0ull);
    ctx->CollectGarbage();
    RT().ReadbackMirrored();
}

void nvnQueueFenceSync(std::uint64_t queue, std::uint64_t sync, std::uint32_t, std::int32_t) {
    Context* ctx = Ctx(__func__);
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (!ctx || !s || !Need(RT().queues, queue, __func__, "queue")) {
        return;
    }
    // Everything submitted so far signals a timeline value <= LastSubmittedValue (submits are immediate).
    DrawDevice& dd = GetDrawDevice(*ctx);
    if (dd.AsyncSubmit()) {
        // behind the queued submissions: the replay thread fences it once everything the game submitted before this call ran
        s->NotePendingFence();
        dd.submit_queue.Enqueue(
            [ctx, s] {
                std::scoped_lock lock{ctx->submit_mutex};
                s->FenceQueued(ctx->LastSubmittedValue());
            },
            /*max_backlog=*/64, "fence-sync");
        return;
    }
    std::scoped_lock lock{ctx->submit_mutex};
    s->Fence(ctx->LastSubmittedValue());
}

bool nvnQueueWaitSync(std::uint64_t queue, std::uint64_t sync) { // @note: single VkQueue: ordering is implicit; a not-yet-fenced sync blocks the calling thread until it is
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (!s || !Need(RT().queues, queue, __func__, "queue")) {
        return false;
    }
    s->WaitFencedGuest();
    return true;
}

void nvnQueuePresentTexture(std::uint64_t queue, std::uint64_t window, std::int32_t index) {
    auto w = Need(RT().windows, window, __func__, "window");
    if (!w || !Need(RT().queues, queue, __func__, "queue")) {
        return;
    }
    if (Context* ctx = RT().Ctx()) {
        QueueWindowPresent(*ctx, w, index); // async (replay thread) or inline, see nvn_vk_window.cpp; shared with the synthetic presentation test
        return;
    }
    w->Present(index);
}

// ---- Sync ------------------------------------------------------------------------------------------

bool nvnSyncInitialize(std::uint64_t sync, std::uint64_t) {
    Context* ctx = Ctx(__func__);
    if (!ctx) {
        return false;
    }
    RT().syncs.Insert(sync, std::make_shared<Sync>(*ctx));
    return true;
}

void nvnSyncFinalize(std::uint64_t sync) {
    RT().syncs.Erase(sync);
}

std::uint32_t nvnSyncWait(std::uint64_t sync, std::uint64_t timeout_ns) {
    auto s = Need(RT().syncs, sync, __func__, "sync");
    if (!s) {
        return static_cast<u32>(Nvn::SyncWaitResult::FAILED);
    }
    return static_cast<u32>(s->Wait(timeout_ns));
}

// ---- EventBuilder / Event --------------------------------------------------------------------------

void nvnEventBuilderSetDefaults(std::uint64_t builder) {
    (void)SD<Guest::EventBuilderData>(builder, __func__);
}

void nvnEventBuilderSetStorage(std::uint64_t builder, std::uint64_t pool, std::int64_t offset) { // @note: [INFERENCE] third argument is the byte offset of the 32-bit event word
    if (auto* b = S<Guest::EventBuilderData>(builder, __func__)) {
        b->pool = pool;
        b->offset = offset;
    }
}

std::uint64_t nvnEventBuilderGetStorage(std::uint64_t builder, std::uint64_t offset_out) {
    const auto* b = S<Guest::EventBuilderData>(builder, __func__);
    if (!b) {
        return 0;
    }
    StoreOut<s64>(offset_out, b->offset, __func__);
    return b->pool;
}

std::uint64_t nvnEventBuilderGetMemoryPool(std::uint64_t builder) {
    const auto* b = S<Guest::EventBuilderData>(builder, __func__);
    return b ? b->pool : 0;
}

std::int64_t nvnEventBuilderGetMemoryOffset(std::uint64_t builder) {
    const auto* b = S<Guest::EventBuilderData>(builder, __func__);
    return b ? b->offset : 0;
}

bool nvnEventInitialize(std::uint64_t event, std::uint64_t builder) {
    const auto* b = S<Guest::EventBuilderData>(builder, __func__);
    if (!b) {
        return false;
    }
    auto pool = Need(RT().pools, b->pool, __func__, "memory pool");
    if (!pool) {
        return false;
    }
    if (!pool->host_ptr || b->offset < 0 || static_cast<u64>(b->offset) + 4 > pool->size || (b->offset & 3)) {
        NVNVK_LOG_ERROR("nvnEventInitialize: bad storage (pool CPU access %d, offset %lld)", pool->host_ptr != nullptr,
                        static_cast<long long>(b->offset));
        return false;
    }
    RT().events.Insert(event, std::make_shared<Event>(pool, b->offset));
    return true;
}

void nvnEventFinalize(std::uint64_t event) {
    RT().events.Erase(event);
}

std::uint32_t nvnEventGetValue(std::uint64_t event) {
    auto e = Need(RT().events, event, __func__, "event");
    return e ? e->Value() : 0;
}

void nvnEventSignal(std::uint64_t event, std::uint32_t mode, std::uint32_t value) {
    if (auto e = Need(RT().events, event, __func__, "event")) {
        e->Signal(static_cast<Nvn::EventSignalMode>(mode), value);
    }
}

std::uint64_t nvnEventGetMemoryPool(std::uint64_t event) {
    auto e = Need(RT().events, event, __func__, "event");
    return e ? e->memory_pool->object_addr : 0;
}

std::int64_t nvnEventGetMemoryOffset(std::uint64_t event) {
    auto e = Need(RT().events, event, __func__, "event");
    return e ? e->memory_offset : 0;
}

} // namespace NvnVk::Api
