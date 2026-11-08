// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nvn_vk_types.h"
#include "nvn_vk_vulkan.h"
#include "nvnvk/host.h"

struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;
struct VmaAllocation_T;
using VmaAllocation = VmaAllocation_T*;

namespace NvnVk {

/// How memory pools that the CPU can touch are made visible to the GPU.
enum class HostPoolStrategy {
    Auto,   ///< import guest memory with VK_EXT_external_memory_host when possible, else mirror
    Import, ///< require import (pool init fails if the guest range cannot be imported)
    Mirror, ///< always use a device-local buffer + staging re-upload
};

struct ContextCreateInfo {
    /// Enable VK_LAYER_KHRONOS_validation when installed (a warning is logged otherwise).
    bool enable_validation = false;
    /// The Vulkan entry point every command is loaded through (Config::vulkan_get_instance_proc_addr); null = the platform
    /// loader, opened at run time (nvn_vk_dispatch.h).
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    /// Extra instance extensions (the WSI ones needed by `create_surface`, e.g. VK_KHR_xcb_surface).
    std::vector<const char*> instance_extensions;
    /// Creates a VkSurfaceKHR for the NVN native window value the game passes to
    /// nvnWindowBuilderSetNativeWindow. Without it nvnWindowInitialize fails (loudly).
    std::function<VkSurfaceKHR(VkInstance, u64 native_window)> create_surface;
    /// Physical device selection: substring of the device name (case-insensitive); empty = prefer a
    /// discrete NVIDIA GPU, then any discrete GPU, then the rest. Env NVNVK_DEVICE overrides.
    std::string preferred_device_name;
    /// Physical device selection by enumeration index (vkEnumeratePhysicalDevices order, sorted like an emulator's GPU
    /// list: Config::preferred_device_index). >= 0: that device wins over the heuristic when it is usable (the heuristic is
    /// the fallback with a warning); -1 = heuristic. NVNVK_DEVICE (a name substring or an index) overrides both.
    int preferred_device_index = -1;
    /// Which VkPresentModeKHR the swapchain uses (re-queried at every present, a change recreates the swapchain).
    using PresentPolicy = ::NvnVk::PresentPolicy;
    std::function<PresentPolicy()> present_policy;
    /// false = do not pace presents to the game's present interval (the host's speed limiter is off / turbo). Default true.
    std::function<bool()> frame_limit;
    /// Refresh rate (Hz) of the display the window is on, 0 = unknown (then it is measured from FIFO back-pressure,
    /// which is less reliable). Used to decide whether FIFO can pace the game's interval exactly (see Window::Present).
    std::function<double()> display_refresh_hz;
    /// Where the frame goes inside the window: the render area in device pixels and the destination rectangle of the
    /// game image inside it (letterbox from the host's aspect-ratio setting). Returns false when unknown. Without it the
    /// image is stretched over the whole swapchain.
    using WindowLayout = ::NvnVk::WindowLayout;
    std::function<bool(WindowLayout&)> window_layout;
    /// Called on the presenting thread after every game present (the emulator's frame-displayed notification: first-frame
    /// handling of the frontend, TAS frame clock). Optional.
    std::function<void()> frame_displayed;
    /// Platform memory handle (NvRmMemHandle: the guest OS's nvmap handle) for guest memory [address, address + size), so that the
    /// guest's own media engines (video decoder, image compositor) can address an NVN memory pool: nvnTextureGetNvRmSurfaceNVX
    /// reports it. Returns 0 when the host cannot create one. Optional (absent: surfaces report handle 0).
    std::function<u32(u64 address, u64 size)> create_nvrm_mem_handle;
    /// Releases a handle of create_nvrm_mem_handle (nvnMemoryPoolFinalize, before the guest frees the storage).
    std::function<void(u32 handle)> free_nvrm_mem_handle;
    /// Sleeps the calling guest thread for `ns` in the host's emulated kernel after the current NVN call returns (Host::
    /// DeferGuestSleep); false = unsupported (the caller then waits on its own host thread). Only from a guest call. Optional.
    std::function<bool(u64 ns)> defer_guest_sleep;
    /// Same, then the guest repeats the current NVN call with the same arguments (Host::DeferGuestRetry). Optional.
    std::function<bool(u64 ns)> defer_guest_retry;
    /// Id of the calling guest thread, 0 = unknown (Host::CurrentGuestThreadId). Optional.
    std::function<u32()> guest_thread_id;
    HostPoolStrategy host_pool_strategy = HostPoolStrategy::Auto;
    /// Test hook: every nvnQueuePresentTexture copies the presented swapchain image to host memory
    /// (Window::DebugLastPresented). Stalls the GPU; never enable outside tests.
    bool debug_capture_presented = false;
};

struct DeviceCaps {
    std::string device_name;
    u32 vendor_id{};
    u32 api_version{};
    bool is_discrete{};
    bool shader_object{};
    /// The program backend builds VkPipelines instead of using shader objects (docs/nvn-layer.md "Pipeline backend"): the device lacks
    /// VK_EXT_shader_object, or NVNVK_PIPELINE_BACKEND=1 forces it. NVNVK_PIPELINE_BACKEND=0 keeps shader objects only.
    bool program_pipelines{};
    bool graphics_pipeline_library{};        ///< VK_EXT_graphics_pipeline_library + VK_KHR_pipeline_library enabled (pipeline backend only)
    bool depth_clip_enable{};                ///< VK_EXT_depth_clip_enable enabled with depthClipEnable
    bool descriptor_buffer{};                ///< VK_EXT_descriptor_buffer enabled (program/ descriptor model)
    bool vertex_input_dynamic_state{};       ///< VK_EXT_vertex_input_dynamic_state enabled (shader-object draws need it)
    bool workgroup_memory_explicit_layout{}; ///< VK_KHR_workgroup_memory_explicit_layout enabled
    bool extended_dynamic_state3{};
    bool extended_dynamic_state2{};
    bool transform_feedback{};
    bool conditional_rendering{};            ///< VK_EXT_conditional_rendering (SetRenderEnableConditional)
    bool robust_buffer_access2{};            ///< VK_EXT_robustness2 robustBufferAccess2 enabled (NVNVK_ROBUSTNESS2=1)
    bool external_memory_host{};
    bool android_hardware_buffer{};          ///< Android: VK_ANDROID_external_memory_android_hardware_buffer + VK_EXT_queue_family_foreign
                                             ///< enabled (pools inside the host's AHardwareBuffer blocks are imported; NVNVK_POOL_AHB=0: off)
    bool custom_border_color{};
    bool descriptor_indexing{};
    bool swapchain_maintenance1{};
    bool present_timing{};                   ///< VK_EXT_present_timing + VK_KHR_present_id2 + VK_KHR_calibrated_timestamps enabled (PresentFeedbackWanted())
    bool present_wait2{};                    ///< VK_KHR_present_wait2 + VK_KHR_present_id2 enabled (display feedback by waiting for presents)
    bool surface_capabilities2{};            ///< instance has VK_KHR_get_surface_capabilities2 (present timing / wait surface queries)
    bool astc_ldr{};
    bool bc{};
    bool sparse_binding{};
    u64 min_imported_host_pointer_alignment{};
    u64 max_buffer_size{};
    u32 max_sampler_anisotropy_x100{};
    float max_sampler_anisotropy{};
    u64 non_coherent_atom_size{};
    u32 timestamp_period_x1000{};
    float timestamp_period_ns{};
};

/// NVNVK_PRESENT_TIMING=1 (alias of NVNVK_PACING=timed): present with display target times (VK_EXT_present_timing) when the device and surface allow it.
bool PresentTimingWanted();
/// The presenter needs display feedback or target times: NVNVK_TELEMETRY, NVNVK_PRESENT_TIMING=1, NVNVK_PACING=timed|quantised or the
/// synthetic NVNVK_PACING_TEST. Only then the device is created with VK_EXT_present_timing / VK_KHR_present_id2 / VK_KHR_present_wait2
/// (default behaviour of every other run is unchanged).
bool PresentFeedbackWanted();

/// A persistently mapped host-visible buffer (staging / readback).
struct HostBuffer {
    VkBuffer buffer{};
    VmaAllocation allocation{};
    void* mapped{};
    u64 size{};
};

/// Owns the Vulkan instance/device/queues, the timeline semaphore all submissions signal, deferred object
/// destruction and the host-operation worker (work that must run when the GPU reaches a given point).
class Context {
public:
    static std::unique_ptr<Context> Create(const ContextCreateInfo& info);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    VkInstance instance{};
    VkPhysicalDevice physical_device{};
    int device_index = -1; ///< vkEnumeratePhysicalDevices index of `physical_device`
    VkDevice device{};
    u32 graphics_family{};
    u32 transfer_family{};
    VkQueue graphics_queue{};
    VkQueue transfer_queue{};      ///< == graphics_queue when the device offers no second queue
    bool transfer_is_graphics{};
    VmaAllocator allocator{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    VkPhysicalDeviceProperties properties{};
    DeviceCaps caps;
    DeviceFns fns;
    ContextCreateInfo create_info;
    HostPoolStrategy host_pool_strategy{};
    std::shared_ptr<void> format_cache; ///< owned by nvn_vk_formats.cpp
    std::shared_ptr<void> draw_device;  ///< owned by nvn_vk_draw.cpp (DrawDevice)
    std::shared_ptr<void> platform_imports; ///< owned by nvn_vk_memory_pool.cpp (imported platform buffers, created at first use)
    std::mutex platform_imports_mutex;

    // ---- timeline ---------------------------------------------------------------------------------
    /// Serializes everything that touches the graphics queue or the tracked image layouts
    /// (replay + vkQueueSubmit2 + vkQueuePresentKHR).
    std::recursive_mutex submit_mutex;
    VkSemaphore timeline{};
    /// Allocate the value the next submission will signal. Caller holds submit_mutex.
    u64 NextTimelineValue() { return ++last_submitted_value_; }
    [[nodiscard]] u64 LastSubmittedValue() const { return last_submitted_value_.load(); }
    [[nodiscard]] u64 CompletedValue() const;
    /// True when the timeline reached `value`. Remembers the highest completed value seen, so the ring allocators (which compare against
    /// old values on every draw) only call vkGetSemaphoreCounterValue (an ioctl + clock reads in the NVIDIA driver, ~half of the replay
    /// thread's time before this existed) when the value is newer than anything seen.
    [[nodiscard]] bool TimelineReached(u64 value) const;
    /// Wait until the timeline reached `value` (timeout in ns, ~0 = forever). Returns VK_SUCCESS / VK_TIMEOUT.
    VkResult WaitTimeline(u64 value, u64 timeout_ns) const;
    /// WaitTimeline for waits made on behalf of a guest thread (nvnSyncWait, nvnQueueFinish, descriptor ring wraps ...): sliced, and
    /// returns VK_ERROR_DEVICE_LOST as soon as Watchdog::AbortBlockedWaits() was called (emulator shutdown), so a blocked guest
    /// thread never keeps the emulation from stopping.
    VkResult WaitTimelineGuest(u64 value, u64 timeout_ns) const;
    /// Set by the draw device when queue submissions are replayed asynchronously (NVNVK_ASYNC_SUBMIT): WaitIdle first waits for the
    /// replay thread to finish what the guest queued.
    std::function<void()> drain_submits;
    /// Wait until everything submitted so far has completed and run due garbage collection.
    void WaitIdle();

    // ---- diagnostics ----------------------------------------------------------------------------------
    /// Watchdog report: timeline last-submitted vs GPU counter (device lost?), pending submits, submit lock state, deferred
    /// destruction / host-op queues, command buffers in flight. Never blocks on a lock another thread may hold.
    [[nodiscard]] std::string DiagReport();
    /// Vulkan memory: per-heap usage/budget and VMA allocation counts / bytes (vmaGetHeapBudgets, vmaCalculateStatistics).
    /// `json_path` non-empty additionally writes vmaBuildStatsString (detailed, JSON) there.
    [[nodiscard]] std::string MemoryReport(const char* json_path = nullptr);
    /// Sizes of the deferred-destruction and host-operation queues (leak monitoring).
    struct QueueSizes {
        std::size_t garbage{}, host_ops{}, inflight_cmds{}, free_cmds{};
    };
    [[nodiscard]] QueueSizes GetQueueSizes();

    // ---- deferred destruction ---------------------------------------------------------------------
    /// Run `fn` once the GPU passed everything submitted so far (never before it is safe to destroy
    /// resources recorded in already submitted work). Runs immediately when nothing is pending.
    void DeferDestroy(std::function<void()> fn);
    /// Moves every entry the GPU is done with out of the deferred queue. By default the destroy functions run on the "NvnGarbage"
    /// thread (they were 1-300 ms on the replay thread inside SubmitSession::Flush: NVNVK_GC_THREAD=0 = inline as before);
    /// `sync` runs them inline and first waits until the thread has drained (WaitIdle, shutdown).
    void CollectGarbage(bool sync = false);

    // ---- host operations --------------------------------------------------------------------------
    /// Run `fn` on the worker thread once the timeline reached `value` (FIFO, in submission order).
    void AddHostOp(u64 value, std::function<void()> fn);

    // ---- command buffers / one-shot work ---------------------------------------------------------
    /// Reusable primary command buffer (graphics family). Caller holds submit_mutex; `done_value` is the
    /// timeline value that retires it (set via RetireCommandBuffer after the submit).
    VkCommandBuffer AcquireCommandBuffer();
    void RetireCommandBuffer(VkCommandBuffer cmd, u64 done_value);
    /// Records with `record`, submits to the graphics queue (ordered after everything submitted before) and
    /// waits for completion. Used by the synchronous NVN calls (texel read/write, mirrored pool sync).
    void ImmediateSubmit(const std::function<void(VkCommandBuffer)>& record);

    // ---- allocation helpers ----------------------------------------------------------------------
    HostBuffer CreateHostBuffer(u64 size, bool readback);
    void DestroyHostBuffer(HostBuffer& buffer);
    /// Make GPU writes visible to the CPU / CPU writes visible to the GPU for non-coherent host memory.
    void InvalidateHostBuffer(const HostBuffer& buffer);
    void FlushHostBuffer(const HostBuffer& buffer);
    /// Index of a memory type in `type_bits` with all of `required` properties; ~0u if none.
    u32 FindMemoryType(u32 type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const;

    // ---- validation -------------------------------------------------------------------------------
    [[nodiscard]] bool ValidationActive() const { return validation_active_; }
    [[nodiscard]] u64 ValidationErrorCount() const { return validation_errors_.load(); }
    /// Validation errors of every context of the process, including those reported while a context is destroyed (objects still
    /// alive at vkDestroyDevice), which no context counter outlives (tests).
    [[nodiscard]] static u64 ProcessValidationErrorCount();
    [[nodiscard]] u64 ValidationWarningCount() const { return validation_warnings_.load(); }
    void OnValidationMessage(bool is_error, bool is_warning, const char* text);

    // ---- shutdown hooks -----------------------------------------------------------------------------
    /// Runs `fn` first thing in ~Context (device still alive, nothing destroyed yet), in registration order, exactly once.
    /// Used by plug-in backends (src/program) that own Vulkan objects and threads.
    void AddShutdownHook(std::function<void()> fn);

    VkSurfaceKHR CreateSurface(u64 native_window);
    void DestroySurface(VkSurfaceKHR surface);

private:
    Context() = default;
    bool Init(const ContextCreateInfo& info);
    bool CreateInstance();
    bool PickPhysicalDevice();
    bool CreateDevice();
    void StartWorker();

    struct Garbage {
        u64 value;
        std::function<void()> fn;
    };
    struct HostOp {
        u64 value;
        std::function<void()> fn;
    };
    struct InFlightCmd {
        VkCommandBuffer cmd;
        u64 value;
    };

    std::atomic<u64> last_submitted_value_{0};
    mutable std::atomic<u64> completed_cache_{0}; ///< highest timeline value seen completed (monotonic)
    VkDebugUtilsMessengerEXT messenger_{};
    bool validation_active_{};
    std::atomic<u64> validation_errors_{0};
    std::atomic<u64> validation_warnings_{0};

    std::mutex garbage_mutex_;
    std::deque<Garbage> garbage_;
    std::thread gc_thread_;
    std::mutex gc_mutex_;
    std::condition_variable gc_cv_;
    std::condition_variable gc_idle_cv_;
    std::deque<std::function<void()>> gc_queue_;
    bool gc_stop_{};
    bool gc_busy_{};
    bool gc_async_{};
    void StartGarbageThread();
    void StopGarbageThread();

    std::thread worker_;
    std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    std::deque<HostOp> host_ops_;
    bool worker_stop_{};

    VkCommandPool command_pool_{};
    std::vector<VkCommandBuffer> free_cmds_;
    std::deque<InFlightCmd> inflight_cmds_;
    VkCommandPool immediate_pool_{};
    std::mutex immediate_mutex_;
    std::mutex hooks_mutex_;
    std::vector<std::function<void()>> shutdown_hooks_;
};

} // namespace NvnVk
