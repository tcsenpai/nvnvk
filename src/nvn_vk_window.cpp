// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <vk_mem_alloc.h>

#include "nvnvk/diag/crit_trace.h"
#include "nvn_vk_async_writer.h"
#include "nvn_vk_draw.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_frame_dump.h"
#include "nvn_vk_guest_wait.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_telemetry.h"
#include "nvn_vk_usage.h"
#include "nvn_vk_watchdog.h"
#include "texture/write_tracker.h"

namespace NvnVk {

namespace {

std::atomic<u64> g_total_presents{0};

double NowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

/// Offset (ns) of the swapchain-local time domain relative to CLOCK_MONOTONIC from one calibrated sample of both (VK_KHR_calibrated_timestamps +
/// VK_EXT_present_timing). Used when the swapchain offers no CLOCK_MONOTONIC domain of its own.
bool CalibrateSwapchainLocal(VkDevice device, PFN_vkGetCalibratedTimestampsKHR fn, VkSwapchainKHR swapchain, u64 domain_id, s64& offset_ns) {
    VkSwapchainCalibratedTimestampInfoEXT local{VK_STRUCTURE_TYPE_SWAPCHAIN_CALIBRATED_TIMESTAMP_INFO_EXT};
    local.swapchain = swapchain;
    local.presentStage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
    local.timeDomainId = domain_id;
    VkCalibratedTimestampInfoKHR infos[2]{};
    infos[0].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[0].timeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    infos[1].sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
    infos[1].pNext = &local;
    infos[1].timeDomain = VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT;
    u64 stamps[2]{};
    u64 max_deviation = 0;
    if (!fn || fn(device, 2, infos, stamps, &max_deviation) != VK_SUCCESS) {
        return false;
    }
    offset_ns = static_cast<s64>(stamps[1]) - static_cast<s64>(stamps[0]);
    return true;
}

/// NVNVK_FORCE_INTERVAL=N (N >= 1): the layer paces and presents every frame with interval N (N/60 s) whatever the game
/// passes to nvnWindowSetPresentInterval (the game asks for 2 = 30 fps every frame). 0 / unset: the game's value.
s32 ForcedInterval() {
    static const s32 forced = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_FORCE_INTERVAL");
        const long n = v && *v ? std::strtol(v, nullptr, 10) : 0;
        return n >= 1 ? static_cast<s32>(n) : 0;
    }();
    return forced;
}

/// NVNVK_FORCE_INTERVAL_VISIBLE=1: nvnWindowGetPresentInterval returns the forced interval instead of the game's own value.
bool ForcedIntervalVisible() {
    static const bool visible = [] {
        const char* v = ::NvnVk::GetEnv("NVNVK_FORCE_INTERVAL_VISIBLE");
        return v && *v && *v != '0';
    }();
    return visible;
}

bool getenv_nonempty(const char* name) {
    const char* e = ::NvnVk::GetEnv(name);
    return e && *e && !(e[0] == '0' && !e[1]);
}

/// NVNVK_PACING=grid|timed|quantised (default grid = the layer's behaviour so far; NVNVK_PRESENT_TIMING=1 is the old name of `timed`).
Pace::Policy PolicyFromEnv() {
    if (const char* e = ::NvnVk::GetEnv("NVNVK_PACING"); e && *e) {
        if (std::strcmp(e, "timed") == 0) return Pace::Policy::Timed;
        if (std::strcmp(e, "quantised") == 0 || std::strcmp(e, "quantized") == 0) return Pace::Policy::Quantised;
        if (std::strcmp(e, "grid") != 0) {
            NVNVK_LOG_WARN("NVNVK_PACING=%s is not grid|timed|quantised: using grid", e);
        }
        return Pace::Policy::Grid;
    }
    return PresentTimingWanted() ? Pace::Policy::Timed : Pace::Policy::Grid;
}

/// NVNVK_VRR=1|0 forces the variable-refresh assumption (the `za` launcher exports it from the compositor); -1 = detect from the display times.
int VrrFromEnv() {
    if (const char* e = ::NvnVk::GetEnv("NVNVK_VRR"); e && *e) {
        if (e[0] == '1') return 1;
        if (e[0] == '0') return 0;
    }
    return -1;
}

/// Lead of the quantised policy: vkQueuePresentKHR is called this long before the target vblank (default 0.65 refresh periods: the optimum of
/// the pacing_sim.py lead sweep, 0.6-0.7 P, where a call has the widest margin against both an early and a late wake-up; INFERRED, not measured).
double QuantLeadMs(double period_ms) {
    static const double env = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_PACE_LEAD_MS");
        return e && *e ? std::atof(e) : 0.0;
    }();
    return env > 0.0 ? env : 0.65 * period_ms;
}

/// NVNVK_FRAME_LOG=<file>[,every=N][,w=W]: measurement aid (the development notes (fps60)). Every Nth game present (default 1) the presented
/// picture is downscaled on the GPU to W x W*9/16 (default 320 wide), read back, converted to luma and appended to <file> as
/// records { f64 host_ms (unix epoch ms, at the present), u64 present_index, u32 w, u32 h, w*h luma bytes }. The readback waits for
/// the frame's GPU work on the present thread: it costs fps; it is for motion / pacing analysis, not for benchmarks.
class FrameLog {
public:
    static FrameLog& Get() {
        static FrameLog log;
        return log;
    }
    /// Counts this present; true when it must be recorded.
    bool Wants() { return file_.Valid() && (counter_++ % every_) == 0; }

    /// Records the downscale + readback into `cmd` (the presented picture is in TRANSFER_SRC_OPTIMAL).
    bool Record(Context& ctx, VkCommandBuffer cmd, VkImage src, VkRect2D src_rect) {
        if (!EnsureResources(ctx)) {
            return false;
        }
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        b.oldLayout = first_ ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image_;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
        first_ = false;
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {src_rect.offset.x, src_rect.offset.y, 0};
        blit.srcOffsets[1] = {src_rect.offset.x + static_cast<s32>(src_rect.extent.width),
                              src_rect.offset.y + static_cast<s32>(src_rect.extent.height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<s32>(w_), static_cast<s32>(h_), 1};
        vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                       VK_FILTER_LINEAR);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
        vkCmdPipelineBarrier2(cmd, &dep);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {w_, h_, 1};
        vkCmdCopyImageToBuffer(cmd, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer_.buffer, 1, &region);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo md{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        md.memoryBarrierCount = 1;
        md.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &md);
        return true;
    }

    /// After the submit: waits for the GPU copy, writes the record.
    void Finish(Context& ctx, u64 timeline_value, double host_ms, u64 present_index) {
        ctx.WaitTimeline(timeline_value, ~0ull);
        ctx.InvalidateHostBuffer(buffer_);
        const auto* rgba = static_cast<const u8*>(buffer_.mapped);
        std::string rec(sizeof(host_ms) + sizeof(present_index) + sizeof(w_) + sizeof(h_) + static_cast<std::size_t>(w_) * h_, '\0');
        char* p = rec.data();
        std::memcpy(p, &host_ms, sizeof(host_ms));
        p += sizeof(host_ms);
        std::memcpy(p, &present_index, sizeof(present_index));
        p += sizeof(present_index);
        std::memcpy(p, &w_, sizeof(w_));
        p += sizeof(w_);
        std::memcpy(p, &h_, sizeof(h_));
        p += sizeof(h_);
        for (std::size_t i = 0; i < static_cast<std::size_t>(w_) * h_; ++i) {
            p[i] = static_cast<char>(static_cast<u8>((rgba[i * 4] * 77 + rgba[i * 4 + 1] * 150 + rgba[i * 4 + 2] * 29) >> 8));
        }
        file_.Append(std::move(rec)); // present path: the diagnostics writer does the I/O (a full queue drops the record)
    }

private:
    FrameLog() {
        const char* env = ::NvnVk::GetEnv("NVNVK_FRAME_LOG");
        if (!env || !*env) {
            return;
        }
        std::string spec{env};
        std::size_t pos = 0;
        std::string path;
        while (pos <= spec.size()) {
            const std::size_t comma = spec.find(',', pos);
            const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (item.rfind("every=", 0) == 0) {
                every_ = std::max<u64>(1, std::strtoull(item.c_str() + 6, nullptr, 10));
            } else if (item.rfind("w=", 0) == 0) {
                w_ = std::max<u32>(16, static_cast<u32>(std::strtoul(item.c_str() + 2, nullptr, 10)));
            } else if (path.empty()) {
                path = item;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        h_ = w_ * 9 / 16;
        file_ = Io::AsyncFile{Io::DiagWriter(), path, "wb"};
    }

    bool EnsureResources(Context& ctx) {
        if (image_) {
            return true;
        }
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {w_, h_, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo ai{};
        ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        if (vmaCreateImage(ctx.allocator, &ci, &ai, &image_, &alloc_, nullptr) != VK_SUCCESS) {
            NVNVK_LOG_ERROR("NVNVK_FRAME_LOG: cannot create the capture image");
            image_ = VK_NULL_HANDLE;
            return false;
        }
        buffer_ = ctx.CreateHostBuffer(static_cast<u64>(w_) * h_ * 4, true);
        return buffer_.buffer != VK_NULL_HANDLE;
    }

    Io::AsyncFile file_;
    u64 every_{1};
    u64 counter_{};
    u32 w_{320}, h_{180};
    VkImage image_{};
    VmaAllocation alloc_{};
    HostBuffer buffer_{};
    bool first_{true};
};

/// The guest's logical display refresh: an NVN present interval N holds a frame for N/60 s.
constexpr double kGuestRefreshHz = 60.0;
/// How long one vkAcquireNextImageKHR may wait for the compositor before the window is considered hidden.
constexpr u64 kAcquireTimeoutNs = 250'000'000;
/// A display whose refresh is within this fraction of an integer multiple of the guest interval is vsync-locked.
constexpr double kLockTolerance = 0.02;
/// Presents with FIFO back-pressure used to measure the display refresh (game presents; each is shown twice).
constexpr u32 kCalibrationPresents = 48;
constexpr std::size_t kCalibrationEvents = 24;

const char* ModeName(VkPresentModeKHR m) {
    switch (m) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return "IMMEDIATE";
    case VK_PRESENT_MODE_MAILBOX_KHR: return "MAILBOX";
    case VK_PRESENT_MODE_FIFO_KHR: return "FIFO";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
    default: return "?";
    }
}

/// Process-wide frame pacing statistics (one game window per process): the interval between the ends of consecutive
/// game presents, as seen by the game thread. NVNVK_PACING_LOG=<file> additionally writes every interval as CSV
/// (t_ms,dt_ms,mode,interval,shown,locked_vblanks) for offline analysis (tools/wayland/pacing_stats.py).
class Pacing {
public:
    void Record(double t_ms, double dt_ms, VkPresentModeKHR mode, s32 interval, bool shown, long locked) {
        std::scoped_lock lock{m_};
        ring_[pos_ % ring_.size()] = static_cast<float>(dt_ms);
        ++pos_;
        ++n_;
        sum_ += dt_ms;
        sumsq_ += dt_ms * dt_ms;
        max_ = std::max(max_, dt_ms);
        if (interval >= 1 && dt_ms > 1.25 * interval * (1000.0 / 60.0)) ++late_;
        if (!log_.Valid() && !log_tried_) {
            log_tried_ = true;
            if (const char* path = ::NvnVk::GetEnv("NVNVK_PACING_LOG"); path && *path) {
                log_ = Io::AsyncFile{Io::DiagWriter(), path, "w"};
                log_.Append("t_ms,dt_ms,mode,interval,shown,locked_vblanks\n");
            }
        }
        if (log_.Valid()) {
            char line[128];
            std::snprintf(line, sizeof(line), "%.3f,%.3f,%s,%d,%d,%ld\n", t_ms, dt_ms, ModeName(mode), interval, shown ? 1 : 0, locked);
            log_.Append(line);
        }
    }

    std::string Report() {
        std::scoped_lock lock{m_};
        if (n_ == 0) return {};
        const std::size_t count = static_cast<std::size_t>(std::min<u64>(n_, ring_.size()));
        std::vector<float> v(ring_.begin(), ring_.begin() + static_cast<std::ptrdiff_t>(count));
        std::sort(v.begin(), v.end());
        const auto pct = [&](double p) { return v[std::min(count - 1, static_cast<std::size_t>(p * static_cast<double>(count)))]; };
        double mean = 0.0;
        for (float x : v) mean += x;
        mean /= static_cast<double>(count);
        double var = 0.0;
        for (float x : v) var += (x - mean) * (x - mean);
        var /= static_cast<double>(count);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "present pacing (last %zu of %llu game presents): interval mean %.2f ms (%.2f fps), median %.2f, p5 %.2f, p95 %.2f, "
                      "p99 %.2f, min %.2f, max %.2f (all time %.1f), stddev %.2f ms\n",
                      count, static_cast<unsigned long long>(n_), mean, mean > 0 ? 1000.0 / mean : 0.0, pct(0.5), pct(0.05), pct(0.95),
                      pct(0.99), v.front(), v.back(), max_, std::sqrt(var));
        char missed[256];
        std::snprintf(missed, sizeof(missed), "present deadlines: %llu of %llu game presents (%.2f %%) took longer than 1.25 x the game's interval (late, i.e. not at the display refresh the game asked for)\n",
                      static_cast<unsigned long long>(late_), static_cast<unsigned long long>(n_), 100.0 * static_cast<double>(late_) / static_cast<double>(n_));
        return std::string{buf} + missed;
    }

private:
    std::mutex m_;
    std::array<float, 1024> ring_{};
    std::size_t pos_{};
    u64 n_{};
    double sum_{}, sumsq_{}, max_{};
    u64 late_{};
    Io::AsyncFile log_;
    bool log_tried_{};
};

Pacing& GetPacing() {
    static Pacing p;
    return p;
}

std::mutex g_report_mutex;
std::string g_window_report; ///< per-window summary, updated at every swapchain (re)creation and at the present counters

/// Least-squares fit of the vblank period to the completion times of back-pressured acquires: consecutive events are
/// an integer number of vblanks apart. Returns false when the data does not look like a regular refresh.
bool FitRefreshPeriod(const std::vector<double>& t, double& period) {
    std::vector<double> d;
    for (std::size_t i = 1; i < t.size(); ++i) {
        const double x = t[i] - t[i - 1];
        if (x >= 2.0 && x <= 120.0) d.push_back(x);
    }
    if (d.size() < 8) return false;
    std::sort(d.begin(), d.end());
    const double p0 = d[d.size() / 4];
    double num = 0.0, den = 0.0;
    for (std::size_t i = 1; i < t.size(); ++i) {
        const double dt = t[i] - t[0];
        const double n = std::round(dt / p0);
        if (n < 1.0) continue;
        num += n * dt;
        den += n * n;
    }
    if (den <= 0.0) return false;
    period = num / den;
    // residual of the fit: the events must sit on a vblank grid, otherwise the "refresh" is only scheduling noise
    double sq = 0.0;
    std::size_t used = 0;
    for (std::size_t i = 1; i < t.size(); ++i) {
        const double dt = t[i] - t[0];
        const double n = std::round(dt / period);
        if (n < 1.0) continue;
        sq += (dt - n * period) * (dt - n * period);
        ++used;
    }
    return period >= 2.0 && period <= 120.0 && used > 0 && std::sqrt(sq / static_cast<double>(used)) < 1.0;
}

} // namespace

std::string PresentReport() {
    std::string out = GetPacing().Report();
    std::scoped_lock lock{g_report_mutex};
    return out + g_window_report;
}

std::shared_ptr<Window> Window::Create(Context& ctx, u64 native_window, std::vector<std::shared_ptr<Texture>> textures,
                                       s32 num_active, s32 present_interval) {
    std::shared_ptr<Window> w{new Window(ctx)};
    w->textures = std::move(textures);
    if (!w->Init(native_window, num_active, present_interval)) {
        return nullptr;
    }
    return w;
}

bool Window::Init(u64 native, s32 num_active, s32 interval) {
    native_window_ = native;
    num_active_ = num_active;
    game_interval_ = interval;
    present_interval_ = ForcedInterval() > 0 ? ForcedInterval() : interval;
    if (textures.empty()) {
        NVNVK_LOG_ERROR("nvnWindowInitialize: no textures");
        return false;
    }
    for (const auto& t : textures) {
        if (!t || t->samples != VK_SAMPLE_COUNT_1_BIT || !(t->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            t->format.info->IsDepthStencil() || t->format.info->IsCompressed()) {
            NVNVK_LOG_ERROR("nvnWindowInitialize: window textures must be single-sample color textures");
            return false;
        }
    }
    surface_ = ctx.CreateSurface(native);
    if (!surface_) {
        NVNVK_LOG_ERROR("nvnWindowInitialize: no VkSurfaceKHR for native window 0x%llx",
                        static_cast<unsigned long long>(native));
        return false;
    }
    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(ctx.physical_device, ctx.graphics_family, surface_, &supported);
    if (!supported) {
        // PRIME / hybrid graphics: the display can hang off a GPU that is not the one rendering. The NVIDIA and
        // Mesa WSIs present from a render-offload device to the compositor's GPU themselves, so this check normally
        // passes; when it does not, name the way out instead of failing silently.
        NVNVK_LOG_ERROR("nvnWindowInitialize: the graphics queue family of '%s' (device %d) cannot present to this surface. "
                        "On a hybrid-graphics system run the layer on the GPU that drives the display "
                        "(NVNVK_DEVICE=<index|name>, or the host's GPU setting, Config::preferred_device_index).",
                        ctx.properties.deviceName, ctx.device_index);
        return false;
    }
    slot_free_value_.assign(textures.size(), 0);
    slot_acquire_ms_.assign(textures.size(), 0.0);
    slot_acq_wait_ms_.assign(textures.size(), 0.0);
    present_pending_.assign(textures.size(), 0);
    policy_.store(PolicyFromEnv());
    if (const char* e = ::NvnVk::GetEnv("NVNVK_SIM_VBLANK_HZ"); e && *e && std::atof(e) >= 20.0) {
        sim_period_ms_ = 1000.0 / std::atof(e);
        sim_origin_ms_ = NowMs();
        clock_.SetPeriodHint(sim_period_ms_);
        NVNVK_LOG_WARN("NVNVK_SIM_VBLANK_HZ=%s: a VIRTUAL fixed-refresh display feeds the pacing logic (test rig, no real display times)", e);
    }
    vrr_forced_ = VrrFromEnv();
    vrr_.store(vrr_forced_ == 1);
    last_policy_name_.store("grid");
    const SwapchainResult sr = CreateSwapchain();
    return sr == SwapchainResult::Ok || sr == SwapchainResult::ZeroExtent; // a 0x0 surface (minimised at startup) is not an error
}

VkPresentModeKHR Window::ChoosePresentMode() const {
    using Policy = ContextCreateInfo::PresentPolicy;
    auto has = [&](VkPresentModeKHR m) {
        return std::find(available_modes_.begin(), available_modes_.end(), m) != available_modes_.end();
    };
    Policy policy = Policy::Game;
    if (ctx.create_info.present_policy) {
        policy = ctx.create_info.present_policy();
    }
    switch (policy) {
    case Policy::Game:
        if (present_interval_ <= 0) {
            if (has(VK_PRESENT_MODE_IMMEDIATE_KHR)) return VK_PRESENT_MODE_IMMEDIATE_KHR;
            if (has(VK_PRESENT_MODE_MAILBOX_KHR)) return VK_PRESENT_MODE_MAILBOX_KHR;
            if (has(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        }
        break;
    case Policy::Fifo:
        break;
    case Policy::FifoRelaxed:
        if (has(VK_PRESENT_MODE_FIFO_RELAXED_KHR)) return VK_PRESENT_MODE_FIFO_RELAXED_KHR;
        break;
    case Policy::Mailbox:
        if (has(VK_PRESENT_MODE_MAILBOX_KHR)) return VK_PRESENT_MODE_MAILBOX_KHR;
        break;
    case Policy::Immediate:
        if (has(VK_PRESENT_MODE_IMMEDIATE_KHR)) return VK_PRESENT_MODE_IMMEDIATE_KHR;
        if (has(VK_PRESENT_MODE_MAILBOX_KHR)) return VK_PRESENT_MODE_MAILBOX_KHR;
        break;
    case Policy::Unlimited:
        if (has(VK_PRESENT_MODE_MAILBOX_KHR)) return VK_PRESENT_MODE_MAILBOX_KHR;
        if (has(VK_PRESENT_MODE_IMMEDIATE_KHR)) return VK_PRESENT_MODE_IMMEDIATE_KHR;
        break;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

void Window::UpdateDesiredState() {
    have_layout_ = ctx.create_info.window_layout && ctx.create_info.window_layout(layout_) && layout_.width > 0 &&
                   layout_.height > 0;
    if (ctx.create_info.display_refresh_hz) {
        const double hz = ctx.create_info.display_refresh_hz();
        if (hz >= 20.0 && hz <= 1000.0 && (!refresh_from_hint_ || std::fabs(1000.0 / hz - refresh_period_ms_) > 1e-6)) {
            refresh_period_ms_ = 1000.0 / hz;
            refresh_learned_ = true;
            refresh_from_hint_ = true;
            calibrating_ = false;
            lock_disabled_ = false;
            repeat_samples_ = 0;
            NVNVK_LOG_INFO("display refresh from the window system: %.3f Hz", hz);
            clock_.SetPeriodHint(refresh_period_ms_);
            if (Telemetry::Enabled()) {
                Telemetry::SetRefresh(clock_.Valid() ? clock_.Period() : refresh_period_ms_, vrr_.load());
                PublishTelemetryMeta();
            }
        }
    }
    if (!swapchain_ || swapchain_dirty_) {
        return;
    }
    if (!available_modes_.empty() && ChoosePresentMode() != present_mode_) {
        swapchain_dirty_ = true; // present policy (the host's vsync setting / NVNVK_PRESENT) or the game's interval changed
    }
    if (extent_follows_layout_ && have_layout_ && (layout_.width != extent_.width || layout_.height != extent_.height)) {
        swapchain_dirty_ = true; // the window was resized (Wayland has no currentExtent: the swapchain follows the window)
    }
}

/// vkQueuePresentKHR / vkAcquireNextImageKHR report VK_SUBOPTIMAL_KHR for reasons a new swapchain would not fix
/// (a Wayland compositor that scales the buffer, a transform mismatch it will keep reporting). Recreating on every
/// such result would stall the GPU every frame, so only a real change of the surface counts.
bool Window::SuboptimalIsReal() {
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physical_device, surface_, &caps) != VK_SUCCESS) {
        return true;
    }
    bool real = false;
    if (caps.currentExtent.width != 0xFFFFFFFFu) {
        real = caps.currentExtent.width != extent_.width || caps.currentExtent.height != extent_.height;
    } else if (have_layout_) {
        real = layout_.width != extent_.width || layout_.height != extent_.height;
    }
    if (!real) {
        if (suboptimal_ignored_++ == 0) {
            NVNVK_LOG_INFO("swapchain reported VK_SUBOPTIMAL_KHR but the surface (%ux%u) matches it: not recreating "
                           "(further occurrences are counted, not logged)", extent_.width, extent_.height);
        }
    }
    return real;
}

Window::SwapchainResult Window::CreateSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    if (const VkResult cr = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physical_device, surface_, &caps); cr != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: %s", VkResultName(cr));
        return cr == VK_ERROR_SURFACE_LOST_KHR ? SwapchainResult::SurfaceLost : SwapchainResult::Failed;
    }
    u32 n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical_device, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical_device, surface_, &n, formats.data());
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical_device, surface_, &n, nullptr);
    available_modes_.resize(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physical_device, surface_, &n, available_modes_.data());

    // Non-sRGB UNORM: blits between UNORM images copy the stored bytes of the game's (UNORM storage) textures.
    VkSurfaceFormatKHR chosen{};
    for (VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM}) {
        for (const auto& f : formats) {
            if (f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen = f;
                break;
            }
        }
        if (chosen.format != VK_FORMAT_UNDEFINED) break;
    }
    if (chosen.format == VK_FORMAT_UNDEFINED) {
        NVNVK_LOG_ERROR("surface offers no UNORM 8-bit format");
        return SwapchainResult::Failed;
    }
    swap_format_ = chosen.format;
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        NVNVK_LOG_ERROR("surface does not support TRANSFER_DST swapchain images");
        return SwapchainResult::Failed;
    }
    have_layout_ = ctx.create_info.window_layout && ctx.create_info.window_layout(layout_) && layout_.width > 0 &&
                   layout_.height > 0;
    extent_follows_layout_ = caps.currentExtent.width == 0xFFFFFFFFu;
    extent_ = caps.currentExtent;
    if (extent_follows_layout_) {
        // Wayland (and any WSI without a fixed surface extent): the swapchain is the window's buffer; size it to the
        // render area in device pixels (HiDPI: logical size * scale), else to the game's image.
        extent_ = have_layout_ ? VkExtent2D{layout_.width, layout_.height} : VkExtent2D{textures[0]->width, textures[0]->height};
    }
    extent_.width = std::clamp(extent_.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent_.height = std::clamp(extent_.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    if (extent_.width == 0 || extent_.height == 0) {
        return SwapchainResult::ZeroExtent; // minimised
    }
    present_mode_ = ChoosePresentMode();
    u32 image_count = std::max<u32>(caps.minImageCount + (present_mode_ == VK_PRESENT_MODE_FIFO_KHR ? 0 : 1),
                                    static_cast<u32>(textures.size()));
    image_count = std::max<u32>(image_count, 3); // queue depth for the vsync-locked repeat presents
    if (caps.maxImageCount) image_count = std::min(image_count, caps.maxImageCount);

    VkSwapchainKHR old = swapchain_;
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_;
    ci.minImageCount = image_count;
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = extent_;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ctx.create_info.debug_capture_presented && (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
#if defined(__ANDROID__)
    // Android reports the panel's rotation against its native orientation as currentTransform (ROTATE_90 on the AYN Thor in landscape).
    // Passing it would promise pre-rotated images, but the present blit does not rotate: the picture came out turned by 90 degrees and
    // squeezed. With the identity transform the compositor rotates (what Eden's own renderer does on Android).
    ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                                                                                         : caps.currentTransform;
    NVNVK_LOG_INFO("swapchain: surface transform 0x%x, pre-transform 0x%x", static_cast<unsigned>(caps.currentTransform),
                   static_cast<unsigned>(ci.preTransform));
#else
    ci.preTransform = caps.currentTransform;
#endif
    ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                            ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                            : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = present_mode_;
    ci.clipped = VK_TRUE;
    // Display feedback / target times (NVNVK_TELEMETRY, NVNVK_PACING=timed|quantised, NVNVK_PRESENT_TIMING=1): a swapchain with present ids,
    // present timing (target times + past presentation timing) and/or present wait. The first swapchain tries them and falls back to a plain
    // one; a recreation keeps the flags of the swapchain it replaces (an old swapchain must not be retired by a failed attempt).
    VkPresentStageFlagsEXT surface_stages = 0;
    bool try_feedback = false;
    if (old) {
        ci.flags = swapchain_flags_;
        try_feedback = swapchain_flags_ != 0;
        surface_stages = fb_stage_;
    } else if (PresentFeedbackWanted() && (ctx.caps.present_timing || ctx.caps.present_wait2)) {
        bool pt_ok = ctx.caps.present_timing && !ctx.caps.surface_capabilities2; // without the surface query: only the old target-time attempt
        bool pw_ok = false, id_ok = !ctx.caps.surface_capabilities2;
        if (ctx.caps.surface_capabilities2) {
            bool pt_surface = false, pw_surface = false;
            QuerySurfaceTimingCaps(pt_surface, surface_stages, pw_surface, id_ok);
            pt_ok = ctx.caps.present_timing && pt_surface;
            pw_ok = ctx.caps.present_wait2 && pw_surface;
        }
        const bool pt_feedback = pt_ok && (surface_stages & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT);
        if (!pt_feedback) {
            surface_stages = 0;
        } else {
            surface_stages = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
        }
        pw_ok = pw_ok && !pt_feedback; // one display time source: present timing when it can report the first visible pixel
        if (pt_ok && !pt_feedback && policy_.load() != Pace::Policy::Timed && Telemetry::Enabled() == false && !getenv_nonempty("NVNVK_PACING_TEST")) {
            pt_ok = false; // no use for present timing: it can neither report display times here nor is a target-time policy requested
        }
        if (id_ok && (pt_ok || pw_ok)) {
            ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
            if (pt_ok) ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
            if (pw_ok) ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
            try_feedback = true;
        }
    }
    ci.oldSwapchain = old;
    VkSwapchainKHR fresh{};
    VkResult r = vkCreateSwapchainKHR(ctx.device, &ci, nullptr, &fresh);
    if (r != VK_SUCCESS && try_feedback && !old) {
        NVNVK_LOG_WARN("vkCreateSwapchainKHR with present timing / present wait failed (%s): this surface cannot report display times or "
                       "take target times, using a plain swapchain", VkResultName(r));
        ci.flags = 0;
        surface_stages = 0;
        r = vkCreateSwapchainKHR(ctx.device, &ci, nullptr, &fresh);
    }
    if (r != VK_SUCCESS) {
        NVNVK_LOG_ERROR("vkCreateSwapchainKHR failed: %s", VkResultName(r));
        return SwapchainResult::Failed;
    }
    if (old) {
        // Drop the old swapchain and its semaphores once the GPU is done with them.
        ctx.WaitIdle();
        vkDeviceWaitIdle(ctx.device);
        StopFeedback(); // the present-wait thread must not touch the swapchain that is destroyed below
        DestroySwapchain();
        vkDestroySwapchainKHR(ctx.device, old, nullptr);
    }
    swapchain_ = fresh;
    swapchain_flags_ = ci.flags;
    timing_flag_ = (ci.flags & VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT) != 0;
    ids_enabled_ = (ci.flags & VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR) != 0;
    fb_stage_ = surface_stages;
    fb_pt_ = false;
    fb_pw_ = false;
    pt_outstanding_ = 0;
    pt_queue_size_ = 0;
    timing_active_ = false;
    timing_domain_id_set_ = false;
    timing_local_domain_ = false;
    timing_offset_ns_ = 0;
    timing_target_ms_ = 0.0;
    timing_refresh_ms_ = 0.0;
    if (ci.flags & VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT) {
        const auto set_queue = reinterpret_cast<PFN_vkSetSwapchainPresentTimingQueueSizeEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkSetSwapchainPresentTimingQueueSizeEXT"));
        const auto get_props = reinterpret_cast<PFN_vkGetSwapchainTimingPropertiesEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkGetSwapchainTimingPropertiesEXT"));
        const auto get_domains = reinterpret_cast<PFN_vkGetSwapchainTimeDomainPropertiesEXT>(
            vkGetDeviceProcAddr(ctx.device, "vkGetSwapchainTimeDomainPropertiesEXT"));
        if (set_queue && get_props && get_domains) {
            pt_queue_size_ = 16;
            VkResult qr = set_queue(ctx.device, swapchain_, pt_queue_size_);
            VkSwapchainTimeDomainPropertiesEXT td{VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT};
            u64 td_counter = 0;
            VkResult dr = get_domains(ctx.device, swapchain_, &td, &td_counter);
            std::vector<VkTimeDomainKHR> domains(td.timeDomainCount);
            std::vector<u64> domain_ids(td.timeDomainCount);
            if (dr >= 0 && td.timeDomainCount) {
                td.pTimeDomains = domains.data();
                td.pTimeDomainIds = domain_ids.data();
                dr = get_domains(ctx.device, swapchain_, &td, &td_counter);
            }
            std::string listed;
            for (u32 i = 0; i < td.timeDomainCount && i < domains.size(); ++i) {
                listed += (i ? "," : "") + std::to_string(static_cast<long long>(domains[i]));
                if (domains[i] == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR && !timing_domain_id_set_) {
                    timing_domain_id_ = domain_ids[i];
                    timing_domain_id_set_ = true;
                }
                if (domains[i] == VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT && !timing_local_domain_ && !timing_domain_id_set_) {
                    timing_local_domain_ = true; // used only when no CLOCK_MONOTONIC domain follows in the list
                    timing_domain_id_ = domain_ids[i];
                }
            }
            VkSwapchainTimingPropertiesEXT tp{VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT};
            u64 tp_counter = 0;
            const VkResult pr2 = get_props(ctx.device, swapchain_, &tp, &tp_counter);
            if (pr2 == VK_SUCCESS && tp.refreshDuration) {
                timing_refresh_ms_ = static_cast<double>(tp.refreshDuration) / 1.0e6;
            }
            if (timing_domain_id_set_) {
                timing_local_domain_ = false;
            } else if (timing_local_domain_) {
                timing_calibrate_ = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(vkGetDeviceProcAddr(ctx.device, "vkGetCalibratedTimestampsKHR"));
                timing_offset_ns_ = 0;
                timing_domain_id_set_ = CalibrateSwapchainLocal(ctx.device, timing_calibrate_, swapchain_, timing_domain_id_, timing_offset_ns_);
            }
            timing_active_ = qr == VK_SUCCESS && dr >= 0 && timing_domain_id_set_;
            pt_get_past_ = reinterpret_cast<PFN_vkGetPastPresentationTimingEXT>(vkGetDeviceProcAddr(ctx.device, "vkGetPastPresentationTimingEXT"));
            fb_pt_ = timing_active_ && fb_stage_ != 0 && pt_get_past_ != nullptr;
            NVNVK_LOG_INFO("present timing: swapchain accepts target times: %s (queue size %s, time domains [%s] -> %s, "
                           "refreshDuration %.3f ms, display times from present timing: %s)", timing_active_ ? "yes" : "NO, presenting without",
                           VkResultName(qr), listed.c_str(),
                           timing_local_domain_ ? (timing_domain_id_set_ ? "SWAPCHAIN_LOCAL calibrated against CLOCK_MONOTONIC" : "SWAPCHAIN_LOCAL, calibration FAILED")
                                                : (timing_domain_id_set_ ? "CLOCK_MONOTONIC" : "no usable domain"),
                           timing_refresh_ms_, fb_pt_ ? "yes" : "no");
        } else {
            NVNVK_LOG_WARN("present timing entry points missing; presenting without target times");
        }
    }
    if ((ci.flags & VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR) && !fb_pt_) {
        pw_wait_ = reinterpret_cast<PFN_vkWaitForPresent2KHR>(vkGetDeviceProcAddr(ctx.device, "vkWaitForPresent2KHR"));
        fb_pw_ = pw_wait_ != nullptr;
        NVNVK_LOG_INFO("display feedback: waiting for present ids (VK_KHR_present_wait2): %s", fb_pw_ ? "yes" : "NO (entry point missing)");
        if (fb_pw_) {
            std::scoped_lock wl{fb_wait_mutex_};
            fb_swapchain_ = swapchain_;
        }
    }
    if (fb_pw_) {
        StartFeedbackThread();
    }
    if (Telemetry::Enabled()) {
        Telemetry::Event("swapchain " + std::to_string(extent_.width) + "x" + std::to_string(extent_.height) + " mode " + ModeName(present_mode_) +
                         " feedback " + (fb_pt_ ? "present_timing" : fb_pw_ ? "present_wait" : "none"));
    }
    vkGetSwapchainImagesKHR(ctx.device, swapchain_, &n, nullptr);
    swap_images_.resize(n);
    vkGetSwapchainImagesKHR(ctx.device, swapchain_, &n, swap_images_.data());
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    render_done_.resize(n);
    for (auto& s : render_done_) NVNVK_VK_CHECK(vkCreateSemaphore(ctx.device, &sci, nullptr, &s));
    acquire_sems_.resize(std::max<std::size_t>(n, textures.size()) + 1);
    for (auto& s : acquire_sems_) NVNVK_VK_CHECK(vkCreateSemaphore(ctx.device, &sci, nullptr, &s));
    swapchain_dirty_ = false;
    ++stats_.swapchain_creations;
    NVNVK_LOG_INFO("swapchain %ux%u%s, %u images, present mode %s (interval %d), format %d, window layout %s", extent_.width,
                   extent_.height, extent_follows_layout_ ? " (follows the window)" : "", n, ModeName(present_mode_),
                   present_interval_.load(), static_cast<int>(swap_format_),
                   have_layout_ ? (std::to_string(layout_.width) + "x" + std::to_string(layout_.height) + ", picture " +
                                   std::to_string(layout_.w) + "x" + std::to_string(layout_.h) + "+" + std::to_string(layout_.x) +
                                   "+" + std::to_string(layout_.y)).c_str()
                                : "unknown");
    PublishTelemetryMeta();
    return SwapchainResult::Ok;
}

void Window::DestroySwapchain() {
    // Caller guarantees the GPU no longer uses the swapchain's semaphores.
    for (VkSemaphore s : render_done_) vkDestroySemaphore(ctx.device, s, nullptr);
    for (VkSemaphore s : acquire_sems_) vkDestroySemaphore(ctx.device, s, nullptr);
    render_done_.clear();
    acquire_sems_.clear();
    swap_images_.clear();
}

Window::~Window() {
    if (!ctx.device) {
        return;
    }
    ctx.WaitIdle();
    vkDeviceWaitIdle(ctx.device);
    StopFeedback();
    JoinFeedbackThread();
    DestroySwapchain();
    if (swapchain_) {
        vkDestroySwapchainKHR(ctx.device, swapchain_, nullptr);
    }
    ctx.DestroySurface(surface_);
}

namespace {

/// CPU pressure of the whole machine: the "some" avg10 line of /proc/pressure/cpu (percent of the last 10 s in which at least one
/// runnable task waited for a CPU); -1 when the kernel has no PSI. Cached for 250 ms.
double CpuPressureAvg10() {
    static std::atomic<s64> next_ns{0};
    static std::atomic<double> cached{-1.0};
    const s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (now < next_ns.load(std::memory_order_relaxed)) {
        return cached.load(std::memory_order_relaxed);
    }
    double value = -1.0;
    if (std::FILE* f = std::fopen("/proc/pressure/cpu", "r")) {
        char line[160];
        if (std::fgets(line, sizeof(line), f) && std::strncmp(line, "some", 4) == 0) {
            if (const char* p = std::strstr(line, "avg10=")) {
                value = std::strtod(p + 6, nullptr);
            }
        }
        std::fclose(f);
    }
    cached.store(value, std::memory_order_relaxed);
    next_ns.store(now + 250'000'000, std::memory_order_relaxed);
    return value;
}

} // namespace

bool Window::Acquire(const std::shared_ptr<Sync>& sync, s32& index) {
    double acq_wait_ms = 0.0;
    double deferred_ms = 0.0; // pacing time the guest sleeps in its kernel after this call (PaceAcquire)
    static const bool kNoAcquirePacing = ::NvnVk::GetEnv("NVNVK_NO_ACQUIRE_PACING") != nullptr; // A/B switch
    if (present_interval_ >= 1 && (ctx.create_info.frame_limit ? ctx.create_info.frame_limit() : true) &&
        !kNoAcquirePacing) {
        // Boot protection: the boot race (the development notes (boot_race)) is lost when the render thread sleeps too little per frame while the
        // game loads. A game at interval 1 (NVNVK_TARGET_FPS=60) would only sleep ~16 ms: during the first NVNVK_BOOT_PACE_MS
        // (default 12000, 0 = off) the acquire grid is never shorter than the 30 fps one the boot was validated with.
        // NVNVK_BOOT_PACE_TEXTURES=<n> (default 0 = off) ends the hold earlier, NVNVK_BOOT_PACE_AFTER_MS (default 1000) after the game has
        // created n textures (the race is decided once the game's second load wave is under way: the failing boots of the note
        // crashed with 117 textures created, the good ones had 281 when the race window closed).
        static const double kBootPaceMs = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_BOOT_PACE_MS");
            return e && *e ? std::atof(e) : 12000.0;
        }();
        static const double kBootPaceTextures = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_BOOT_PACE_TEXTURES");
            return e && *e ? std::atof(e) : 0.0;
        }();
        static const double kBootPaceAfterMs = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_BOOT_PACE_AFTER_MS");
            return e && *e ? std::atof(e) : 1000.0;
        }();
        double periods = static_cast<double>(present_interval_);
        if (periods < 2.0 && kBootPaceMs > 0.0 && !boot_pace_done_) {
            const double now = NowMs();
            if (acquire_first_ms_ <= 0.0) {
                acquire_first_ms_ = now;
            }
            const u64 textures = Runtime::Get().textures.Created();
            if (kBootPaceTextures > 0.0 && boot_textures_ms_ <= 0.0 && static_cast<double>(textures) >= kBootPaceTextures) {
                boot_textures_ms_ = now;
            }
            const bool by_textures = boot_textures_ms_ > 0.0 && now - boot_textures_ms_ >= kBootPaceAfterMs;
            if (now - acquire_first_ms_ < kBootPaceMs && !by_textures) {
                periods = 2.0;
            } else {
                boot_pace_done_ = true;
                NVNVK_LOG_INFO("boot protection (30 fps acquire grid) ended %.0f ms after the first paced acquire (%s), %llu textures created",
                               now - acquire_first_ms_, by_textures ? "texture count reached + NVNVK_BOOT_PACE_AFTER_MS" : "NVNVK_BOOT_PACE_MS",
                               static_cast<unsigned long long>(textures));
            }
        }
        // Loading bursts on a CPU-starved host (the development notes (cold_hang)). The title -> station load can stall for good (all job threads
        // idle, the main thread waiting in the job system) when the host is short of CPU - same family as the boot race: the real
        // driver blocks the render thread in nvnWindowAcquireTexture for the display period, which is what gives the lower-priority
        // loader threads their guest CPU time, and at interval 1 the layer sleeps only ~16 ms. While (a) the machine is CPU-saturated
        // (PSI "some" avg10 >= NVNVK_LOAD_PACE_PSI percent, default 10, 0 = off) and (b) the game creates NVN objects faster than
        // NVNVK_LOAD_PACE_RATE per second (default 30), the acquire grid is held at the 30 fps one until NVNVK_LOAD_PACE_HOLD_MS
        // (default 2500) after the last such interval. On an unloaded host the hold is *not* applied: it measurably made early
        // title -> station loads fail there (5/20 vs 0/23), see the note.
        static const double kLoadRate = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_LOAD_PACE_RATE");
            return e && *e ? std::atof(e) : 30.0;
        }();
        static const double kLoadHoldMs = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_LOAD_PACE_HOLD_MS");
            return e && *e ? std::atof(e) : 2500.0;
        }();
        static const double kLoadPsi = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_LOAD_PACE_PSI");
            return e && *e ? std::atof(e) : 10.0;
        }();
        if (periods < 2.0 && kLoadRate > 0.0) {
            const double now = NowMs();
            if (load_rate_t_ms_ <= 0.0) {
                load_rate_t_ms_ = now;
                load_rate_stamp_ = Runtime::Get().ObjectCreations();
            } else if (now - load_rate_t_ms_ >= 500.0) {
                const u64 stamp = Runtime::Get().ObjectCreations();
                const double per_s = static_cast<double>(stamp - load_rate_stamp_) * 1000.0 / (now - load_rate_t_ms_);
                if (per_s >= kLoadRate && (kLoadPsi <= 0.0 || CpuPressureAvg10() >= kLoadPsi)) {
                    load_hold_until_ms_ = now + kLoadHoldMs;
                }
                load_rate_t_ms_ = now;
                load_rate_stamp_ = stamp;
            }
            if (now < load_hold_until_ms_) {
                periods = 2.0;
                load_paced_acquires_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        const double pace_t0 = NowMs();
        deferred_ms = PaceAcquire(periods);
        acq_wait_ms = NowMs() - pace_t0 + deferred_ms;
    }
    s32 slot;
    bool pending = false;
    {
        std::scoped_lock lock{slot_mutex_};
        const s32 active = (num_active_ > 0 && num_active_ <= static_cast<s32>(textures.size()))
                               ? num_active_
                               : static_cast<s32>(textures.size());
        if (next_slot_ >= active) {
            next_slot_ = 0;
        }
        slot = next_slot_;
        next_slot_ = (next_slot_ + 1) % active;
        if (static_cast<std::size_t>(slot) < slot_acquire_ms_.size()) {
            slot_acquire_ms_[static_cast<std::size_t>(slot)] = NowMs() + deferred_ms; // the guest resumes after the sleep
            slot_acq_wait_ms_[static_cast<std::size_t>(slot)] = acq_wait_ms;
        }
        pending = present_pending_[static_cast<std::size_t>(slot)] != 0;
        if (pending) {
            sync->NotePendingFence(); // guest waits on it until the replay thread finished the present that owns the slot
        } else {
            sync->Fence(slot_free_value_[static_cast<std::size_t>(slot)]);
        }
    }
    if (pending) {
        // queued behind that present (FIFO): the slot's free value is known by then
        GetDrawDevice(ctx).submit_queue.Enqueue(
            [this, sync, slot] {
                std::scoped_lock lock{slot_mutex_};
                sync->FenceQueued(slot_free_value_[static_cast<std::size_t>(slot)]);
            },
            /*max_backlog=*/64, "acquire-fence");
    }
    index = slot;
    return true;
}

void Window::NotePresentQueued(s32 index) {
    std::scoped_lock lock{slot_mutex_};
    if (index >= 0 && static_cast<std::size_t>(index) < present_pending_.size()) {
        ++present_pending_[static_cast<std::size_t>(index)];
    }
}

void Window::PresentFinished(s32 index) {
    std::scoped_lock lock{slot_mutex_};
    if (index >= 0 && static_cast<std::size_t>(index) < present_pending_.size() && present_pending_[static_cast<std::size_t>(index)] != 0) {
        --present_pending_[static_cast<std::size_t>(index)];
    }
}

bool Window::DebugLastPresented(std::vector<u8>& pixels, VkExtent2D& extent, VkFormat& format) const {
    if (captured_.empty()) {
        return false;
    }
    pixels = captured_;
    extent = captured_extent_;
    format = swap_format_;
    return true;
}

void Window::SetCrop(s32 x, s32 y, s32 w, s32 h) {
    std::scoped_lock lock{slot_mutex_};
    crop_ = {x, y, w, h};
}

void Window::GetCrop(Nvn::Rectangle& out) const {
    std::scoped_lock lock{slot_mutex_};
    out = crop_;
}

void Window::SetPresentInterval(s32 interval) {
    game_interval_.store(interval, std::memory_order_relaxed);
    // the present mode follows the interval under the Game policy: UpdateDesiredState
    present_interval_.store(ForcedInterval() > 0 ? ForcedInterval() : interval, std::memory_order_relaxed);
}

s32 Window::PresentInterval() const {
    return ForcedInterval() > 0 && ForcedIntervalVisible() ? ForcedInterval() : game_interval_.load(std::memory_order_relaxed);
}

void Window::SetNumActive(s32 n) {
    std::scoped_lock lock{mutex_};
    std::scoped_lock slots{slot_mutex_};
    num_active_ = n;
}

bool Window::RecreateSurface() {
    // The compositor/X server destroyed the window the surface was made for (e.g. the host rebuilt its render widget).
    // The emulator window hands out a fresh native handle: build a new surface + swapchain on it.
    NVNVK_LOG_WARN("VK_ERROR_SURFACE_LOST_KHR: recreating the surface from the emulator window");
    ctx.WaitIdle();
    vkDeviceWaitIdle(ctx.device);
    StopFeedback();
    DestroySwapchain();
    if (swapchain_) {
        vkDestroySwapchainKHR(ctx.device, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    ctx.DestroySurface(surface_);
    surface_ = ctx.CreateSurface(native_window_);
    swapchain_dirty_ = true;
    if (!surface_) {
        NVNVK_LOG_ERROR("surface recreation failed; frames are dropped until the window comes back");
        return false;
    }
    return true;
}

VkRect2D Window::DestRect() const {
    VkRect2D full{{0, 0}, extent_};
    if (!have_layout_ || layout_.w == 0 || layout_.h == 0 || layout_.width == 0 || layout_.height == 0) {
        return full;
    }
    const double sx = static_cast<double>(extent_.width) / layout_.width;
    const double sy = static_cast<double>(extent_.height) / layout_.height;
    const s32 x = std::clamp(static_cast<s32>(std::lround(layout_.x * sx)), 0, static_cast<s32>(extent_.width) - 1);
    const s32 y = std::clamp(static_cast<s32>(std::lround(layout_.y * sy)), 0, static_cast<s32>(extent_.height) - 1);
    const s32 w = std::clamp(static_cast<s32>(std::lround(layout_.w * sx)), 1, static_cast<s32>(extent_.width) - x);
    const s32 h = std::clamp(static_cast<s32>(std::lround(layout_.h * sy)), 1, static_cast<s32>(extent_.height) - y);
    return {{x, y}, {static_cast<u32>(w), static_cast<u32>(h)}};
}

/// NVNVK_PACE_CATCHUP (default ON since ImplB's A/B, docs/performance.md; 0 = off, the old behaviour): after a late frame the 60 fps grids of PaceAcquire / PaceTo keep the lost time
/// (at most NVNVK_PACE_CATCHUP_FRAMES frames, default 2) as debt and the next frames are not delayed until it is paid back. Only at
/// present interval 1 (period_count <= 1: the 60 fps mode); the 30 fps / boot / load pacing is unchanged. Returns the debt bound in ms (0 = off).
static double PaceCatchupLagMs(double period_count) {
    static const double kLag = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_PACE_CATCHUP");
        if (e && e[0] == '0') return 0.0;
        const char* f = ::NvnVk::GetEnv("NVNVK_PACE_CATCHUP_FRAMES");
        const double frames = f && *f ? std::atof(f) : 2.0;
        return std::max(0.0, frames) * (1000.0 / kGuestRefreshHz);
    }();
    return period_count <= 1.0 + 1e-9 ? kLag : 0.0;
}

void Window::PaceTo(double period_count) {
    // Time-based frame limiter on a fixed grid (no drift): used when the present mode does not block on the display
    // (MAILBOX / IMMEDIATE), when the display is not a multiple of the guest's 60 Hz, and for dropped frames.
    const double step = period_count * (1000.0 / kGuestRefreshHz);
    const double now = NowMs();
    double target = deadline_ms_ + step;
    const double catchup_lag = PaceCatchupLagMs(period_count);
    if (catchup_lag > 0.0 && deadline_ms_ > 0.0 && target < now - 1000.0 / kGuestRefreshHz && target <= now + 2.0 * step + 50.0) {
        // NVNVK_PACE_CATCHUP: a late frame leaves the grid in the past (at most `catchup_lag` ms of debt): the following frames
        // present as soon as they are ready until the debt is paid, instead of restarting the grid at `now` and losing the time.
        target = std::max(target, now - catchup_lag);
    } else if (deadline_ms_ <= 0.0 || target < now - 1000.0 / kGuestRefreshHz || target > now + 2.0 * step + 50.0) {
        // fell behind by a frame or more, or the grid ran ahead (stale base): resync, no catch-up burst and never a long sleep
        target = now + (deadline_ms_ <= 0.0 ? 0.0 : step);
    }
    if (target > now) {
        NvnVk::Crit::WaitScope crit_wait{"Window::PaceTo: replay-thread frame pacing", 0, static_cast<u64>(target - now)};
        if (target - now > 0.5) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(target - now - 0.4));
        }
        while (NowMs() < target) {
            std::this_thread::yield();
        }
        pace_wait_acc_ms_ += NowMs() - now;
    }
    deadline_ms_ = target;
}

double Window::PaceAcquire(double period_count) {
    // The real NVN driver blocks the game's render thread in nvnWindowAcquireTexture until the display has released a
    // window buffer, i.e. at the game's present interval (a 30 fps title spends ~28 ms of every frame there: the trace of
    // the original driver, the development notes (boot_race)). This layer returns the buffer as soon as the GPU is done with it, and the
    // presents are paced on the replay thread, so without this wait a game that renders faster than its interval runs
    // ahead and keeps every guest core busy; the guest threads that run at a lower priority (the loader / parallel
    // workers) are then starved for the whole burst and the game's boot job system loses a race it never loses on
    // hardware. Same fixed grid as PaceTo; a frame that is already late is never delayed and restarts the grid.
    const double step = period_count * (1000.0 / kGuestRefreshHz);
    const double now = NowMs();
    double target = acquire_deadline_ms_ <= 0.0 ? now : acquire_deadline_ms_ + step;
    if (const double lag = PaceCatchupLagMs(period_count); lag > 0.0 && acquire_deadline_ms_ > 0.0) {
        target = std::max(target, now - lag); // NVNVK_PACE_CATCHUP: keep up to `lag` ms of debt instead of restarting at `now`
    } else if (target < now) {
        target = now;
    }
    acquire_deadline_ms_ = target;
    if (target <= now) {
        return 0.0;
    }
    // Like the real driver, block the render thread in the guest kernel when the host can do that: the other guest threads of
    // its emulated core keep running during the wait (a host-side sleep here holds the whole core: a media library whose decoder
    // threads share the render thread's core then decodes only between frames, falls behind its clock and drops every frame).
    // Only a wait longer than one 60 Hz period sleeps (a 30 fps grid: the boot hold, a 30 fps game or its movies). A shorter one
    // is the slack of a 60 fps frame: as a kernel sleep it handed the core to the other threads for the slack every frame and the
    // first title's frame structure changed (its render thread then ran 4 ms after the acquire instead of 15, with episodes of
    // 25-40 ms frames). The guest thread is also held on the host while it resumes late from its sleeps (GuestWait::Policy).
    // NVNVK_GUEST_SLEEP=0: wait on the host thread (the behaviour before 0.4.0).
    const auto& defer = ctx.create_info.defer_guest_sleep;
    const double left = target - now;
    if (defer && left > 1000.0 / kGuestRefreshHz && GuestWait::SleepEnabled(GuestWait::Kind::Pace)) {
        const u32 thread = ctx.create_info.guest_thread_id ? ctx.create_info.guest_thread_id() : 0;
        if (GuestWait::ActivePolicy().UseGuest(thread, GuestWait::Clock::now()) && defer(static_cast<u64>(left * 1e6))) {
            guest_sleeps_.fetch_add(1, std::memory_order_relaxed);
            guest_sleep_ns_.fetch_add(static_cast<u64>(left * 1e6), std::memory_order_relaxed);
            return left;
        }
    }
    Watchdog::BlockScope scope{"Window::Acquire: frame pacing (display release)", reinterpret_cast<u64>(this),
                               static_cast<u64>(target - now)};
    while (!Watchdog::WaitsAborted()) {
        const double left = target - NowMs();
        if (left <= 0.0) {
            break;
        }
        if (left > 0.5) {
            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::min(left - 0.4, 20.0)));
        } else {
            std::this_thread::yield();
        }
    }
    return 0.0;
}

/// NVNVK_BENCH_NOPRESENT (benchmark only, default off): no swapchain acquire / vkQueuePresentKHR (see PresentOnce). "1" = always;
/// any other value is a path: the presents are skipped from the moment that file exists (so a scripted run can boot with real
/// presents, which its screenshots need, and measure without the X11 present copy afterwards).
static bool BenchNoPresent() {
    static const char* const e = ::NvnVk::GetEnv("NVNVK_BENCH_NOPRESENT");
    if (!e || !*e || (e[0] == '0' && !e[1])) return false;
    if (e[0] == '1' && !e[1]) return true;
    static std::atomic<bool> on{false};
    static std::atomic<u32> n{0};
    if (!on.load(std::memory_order_relaxed) && (n.fetch_add(1, std::memory_order_relaxed) & 15) == 0 &&
        ::access(e, F_OK) == 0) {
        on.store(true);
    }
    return on.load(std::memory_order_relaxed);
}

bool Window::PresentOnce(Texture& tex, bool repeat, u64& value) {
    // ---- swapchain + image -------------------------------------------------------------------------
    u32 image = 0;
    VkSemaphore acquire_sem{};
    bool have_image = false;
    const bool bench_nopresent = BenchNoPresent();
    for (int attempt = 0; attempt < 3 && !have_image; ++attempt) {
        if (surface_lost_) {
            surface_lost_ = false;
            if (!RecreateSurface()) return false;
        }
        if (swapchain_dirty_ || !swapchain_) {
            SwapchainResult sr = surface_ ? CreateSwapchain() : SwapchainResult::SurfaceLost;
            if (sr == SwapchainResult::SurfaceLost && RecreateSurface()) {
                sr = CreateSwapchain();
            }
            if (sr == SwapchainResult::ZeroExtent) {
                if (!zero_extent_) {
                    zero_extent_ = true;
                    NVNVK_LOG_INFO("window surface has no area (minimised?): frames are dropped until it is restored");
                }
                return false;
            }
            if (sr != SwapchainResult::Ok) {
                NVNVK_LOG_ERROR("nvnQueuePresentTexture: swapchain unavailable, frame dropped");
                return false;
            }
            if (zero_extent_) {
                zero_extent_ = false;
                NVNVK_LOG_INFO("window surface is back (%ux%u)", extent_.width, extent_.height);
            }
        }
        if (bench_nopresent) {
            // NVNVK_BENCH_NOPRESENT=1 (benchmark only): no swapchain acquire and no vkQueuePresentKHR (on a software X11 server the
            // present copy costs ~70 ms), but the frame is still blitted into a swapchain image and the submission completes as usual.
            image = static_cast<u32>(frame_ % swap_images_.size());
            ++frame_;
            have_image = true;
            continue;
        }
        acquire_sem = acquire_sems_[frame_ % acquire_sems_.size()];
        ++frame_;
        const double ta = NowMs();
        VkResult r;
        {
            // vkWaitForPresent2KHR (the present-wait thread) externally synchronizes the swapchain with acquire / present / destroy
            std::unique_lock<std::mutex> sc_lock{fb_wait_mutex_, std::defer_lock};
            if (fb_pw_) sc_lock.lock();
            Watchdog::BlockScope scope{"vkAcquireNextImageKHR", reinterpret_cast<u64>(swapchain_), frame_};
            r = vkAcquireNextImageKHR(ctx.device, swapchain_, acquire_blocked_ ? 0 : kAcquireTimeoutNs, acquire_sem, VK_NULL_HANDLE,
                                      &image);
        }
        const double tb = NowMs();
        stats_.acquire_ms += tb - ta;
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
            if (r == VK_SUBOPTIMAL_KHR) {
                ++stats_.suboptimal;
                if (SuboptimalIsReal()) swapchain_dirty_ = true;
            }
            if (acquire_blocked_) {
                acquire_blocked_ = false;
                NVNVK_LOG_INFO("swapchain images are being released again: presenting resumed");
            }
            if (calibrating_ && tb - ta > 1.5) {
                calib_events_.push_back(tb); // a back-pressured acquire returns on a vblank
            }
            have_image = true;
        } else if (r == VK_TIMEOUT || r == VK_NOT_READY) {
            if (!acquire_blocked_) {
                acquire_blocked_ = true;
                NVNVK_LOG_WARN("no swapchain image was released within %llu ms (window hidden or occluded? compositor not "
                               "sending frame callbacks): dropping frames until images come back",
                               static_cast<unsigned long long>(kAcquireTimeoutNs / 1'000'000));
            }
            return false;
        } else if (r == VK_ERROR_OUT_OF_DATE_KHR) {
            ++stats_.out_of_date;
            swapchain_dirty_ = true;
        } else if (r == VK_ERROR_SURFACE_LOST_KHR) {
            swapchain_dirty_ = true;
            surface_lost_ = true;
        } else {
            NVNVK_LOG_ERROR("vkAcquireNextImageKHR failed: %s", VkResultName(r));
            return false;
        }
    }
    if (!have_image) {
        return false;
    }

    if (!repeat) {
        FrameDump::OnPresent(ctx, tex); // no-op unless NVNVK_FRAME_DUMP asks for this frame
        Runtime::Get().texture_backing->AuditCoherence(); // no-op unless NVNVK_TEX_AUDIT
        Tex::WriteTracker::Instance().AdvanceEpoch(); // frame boundary of the hot-page policy (texture/write_tracker.h)
    }
    const double t_submit = NowMs();
    bool presented = false;
    {
        SubmitSession session(ctx);
        VkCommandBuffer cmd = session.Cmd();
        FullMemoryBarrier(cmd);
        TransitionTexture(cmd, tex, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = swap_images_[image];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);

        Nvn::Rectangle src = present_crop_;
        if (src.width <= 0 || src.height <= 0) {
            src = {0, 0, static_cast<s32>(tex.width), static_cast<s32>(tex.height)};
        }
        src.x = std::clamp(src.x, 0, static_cast<s32>(tex.width) - 1);
        src.y = std::clamp(src.y, 0, static_cast<s32>(tex.height) - 1);
        src.width = std::clamp(src.width, 1, static_cast<s32>(tex.width) - src.x);
        src.height = std::clamp(src.height, 1, static_cast<s32>(tex.height) - src.y);
        // Aspect-ratio letterbox (the host's aspect-ratio setting): the picture goes into DestRect(), the rest is black.
        const VkRect2D dst = DestRect();
        if (dst.offset.x != 0 || dst.offset.y != 0 || dst.extent.width != extent_.width || dst.extent.height != extent_.height) {
            const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, swap_images_[image], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_BLIT_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            VkDependencyInfo cd{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            cd.memoryBarrierCount = 1;
            cd.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &cd);
        }
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        // LOWER_LEFT origin (the NVN default): row 0 of the window texture is the bottom of the display (see MakeViewport in
        // nvn_vk_draw.cpp): present it flipped.
        const bool flip_y = Runtime::Get().device.origin_mode != Nvn::WindowOriginMode::UPPER_LEFT;
        blit.srcOffsets[0] = {src.x, flip_y ? src.y + src.height : src.y, 0};
        blit.srcOffsets[1] = {src.x + src.width, flip_y ? src.y : src.y + src.height, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {dst.offset.x, dst.offset.y, 0};
        blit.dstOffsets[1] = {dst.offset.x + static_cast<s32>(dst.extent.width), dst.offset.y + static_cast<s32>(dst.extent.height), 1};
        // Eden's default scaling filter is nearest-neighbour (sharper, aliased when the window is smaller than the game's 1080p frame);
        // the layer defaults to a linear blit. NVNVK_PRESENT_FILTER=nearest reproduces Eden's look.
        static const bool nearest_when_scaled = [] {
            const char* e = ::NvnVk::GetEnv("NVNVK_PRESENT_FILTER");
            return e && std::string_view{e} == "nearest";
        }();
        const bool scaled = src.width != static_cast<s32>(dst.extent.width) || src.height != static_cast<s32>(dst.extent.height);
        vkCmdBlitImage(cmd, tex.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swap_images_[image],
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                       scaled && !nearest_when_scaled ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);

        const bool frame_logged =
            !repeat && FrameLog::Get().Wants() &&
            FrameLog::Get().Record(ctx, cmd, tex.image,
                                   {{src.x, src.y}, {static_cast<u32>(src.width), static_cast<u32>(src.height)}});

        HostBuffer capture{};
        VkImageLayout cur = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        if (ctx.create_info.debug_capture_presented) {
            capture = ctx.CreateHostBuffer(static_cast<u64>(extent_.width) * extent_.height * 4, true);
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
            b.oldLayout = cur;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            vkCmdPipelineBarrier2(cmd, &dep);
            cur = b.newLayout;
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent_.width, extent_.height, 1};
            vkCmdCopyImageToBuffer(cmd, swap_images_[image], cur, capture.buffer, 1, &region);
        }
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstAccessMask = 0;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.oldLayout = cur;
        b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        vkCmdPipelineBarrier2(cmd, &dep);

        if (!bench_nopresent) {
            session.AddWait(acquire_sem, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            session.AddSignal(render_done_[image]);
        }
        value = session.Flush();
        stats_.record_submit_ms += NowMs() - t_submit;
        if (bench_nopresent) {
            presented = true;
        }

        // Quantised policy: hold the call to vkQueuePresentKHR until the slot chosen for this frame (shortly before its vblank). The submit lock is
        // dropped while waiting (other threads may still submit); the blit above is already on the GPU.
        if (!repeat && present_at_ms_ > 0.0 && (!bench_nopresent || sim_period_ms_ > 0.0)) {
            const double at = present_at_ms_;
            present_at_ms_ = 0.0;
            const double w0 = NowMs();
            if (at > w0 + 0.05) {
                session.CutForHostWait([&] {
                    Watchdog::BlockScope wscope{"Window::Present: waiting for the vblank slot", reinterpret_cast<u64>(this), static_cast<u64>(at - w0)};
                    while (!Watchdog::WaitsAborted()) {
                        const double left = at - NowMs();
                        if (left <= 0.0) break;
                        if (left > 0.6) {
                            std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::min(left - 0.5, 20.0)));
                        } else {
                            std::this_thread::yield();
                        }
                    }
                });
                pace_wait_acc_ms_ += NowMs() - w0;
            }
        }
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &render_done_[image];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &image;
        VkPresentTimingInfoEXT timing_info{VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
        VkPresentTimingsInfoEXT timings{VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT};
        VkPresentId2KHR present_id{VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};
        u64 present_id_value = 0;
        const bool timed = timing_active_ && !timing_target_off_ && timing_target_ms_ > 0.0 && !repeat;
        const bool query = timing_flag_ && fb_pt_ && fb_stage_ != 0 && pt_outstanding_ + 2 < pt_queue_size_;
        if (ids_enabled_ && !bench_nopresent) {
            present_id_value = ++present_id_;
            present_id.swapchainCount = 1;
            present_id.pPresentIds = &present_id_value;
            pi.pNext = &present_id;
        } else if (sim_period_ms_ > 0.0) {
            present_id_value = ++present_id_;
        }
        if (timing_flag_ && timing_active_ && (timed || query) && !bench_nopresent) {
            if (timed) {
                // Absolute target in the swapchain's CLOCK_MONOTONIC domain (NowMs() is steady_clock = CLOCK_MONOTONIC): the display shows the
                // frame at the refresh cycle nearest to it, so the wake-up jitter of this thread no longer reaches the screen.
                timing_info.flags = VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT;
                timing_info.targetTime = static_cast<u64>(static_cast<s64>(timing_target_ms_ * 1.0e6) + timing_offset_ns_);
                timing_info.targetTimeDomainPresentStage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT;
                ++timing_presents_;
            }
            timing_info.timeDomainId = timing_domain_id_;
            timing_info.presentStageQueries = query ? fb_stage_ : 0;
            timings.swapchainCount = 1;
            timings.pTimingInfos = &timing_info;
            timings.pNext = present_id_value ? static_cast<const void*>(&present_id) : nullptr;
            pi.pNext = &timings;
            if (query) ++pt_outstanding_;
        }
        last_target_ms_ = timed ? timing_target_ms_ : 0.0;
        timing_target_ms_ = 0.0;
        const double tp = NowMs();
        if (!repeat) {
            last_queued_ms_ = tp;
        }
        if (present_id_value) {
            Inflight& e = inflight_[present_id_value % inflight_.size()];
            e = {present_id_value, last_target_ms_, repeat ? -1 : planned_v_, tp};
            if (!repeat) {
                Telemetry::NotePresentId(present_id_value, cur_frame_);
            }
        }
        VkResult pr;
        {
            std::unique_lock<std::mutex> sc_lock{fb_wait_mutex_, std::defer_lock};
            if (fb_pw_) sc_lock.lock();
            Watchdog::BlockScope scope{"vkQueuePresentKHR", reinterpret_cast<u64>(swapchain_), image};
            pr = bench_nopresent ? VK_SUCCESS : vkQueuePresentKHR(ctx.graphics_queue, &pi);
        }
        if (present_id_value && fb_pw_ && !bench_nopresent && (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR)) {
            // only now: vkWaitForPresent2KHR must not be asked for an id that was never handed to vkQueuePresentKHR
            {
                std::scoped_lock fl{fb_mutex_};
                fb_wait_ids_.emplace_back(present_id_value, tp);
            }
            fb_cv_.notify_one();
        }
        if (present_id_value && sim_period_ms_ > 0.0) {
            // virtual FIFO display: picked up by the first vblank at least 0.8 ms after the call, one image per vblank
            s64 v = static_cast<s64>(std::ceil((tp + 0.8 - sim_origin_ms_) / sim_period_ms_ - 1e-9));
            v = std::max(v, sim_last_v_ + 1);
            sim_last_v_ = v;
            sim_pending_.emplace_back(present_id_value, sim_origin_ms_ + static_cast<double>(v) * sim_period_ms_);
        }
        stats_.queue_present_ms += NowMs() - tp;
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
            ++stats_.out_of_date;
            swapchain_dirty_ = true;
            if (query && pt_outstanding_) --pt_outstanding_;
        } else if (pr == VK_SUBOPTIMAL_KHR) {
            ++stats_.suboptimal;
            presented = true;
            if (SuboptimalIsReal()) swapchain_dirty_ = true;
        } else if (pr == VK_ERROR_SURFACE_LOST_KHR) {
            surface_lost_ = true;
            swapchain_dirty_ = true;
            if (query && pt_outstanding_) --pt_outstanding_;
        } else if (pr != VK_SUCCESS) {
            NVNVK_LOG_ERROR("vkQueuePresentKHR failed: %s", VkResultName(pr));
            if (query && pt_outstanding_) --pt_outstanding_;
            if (timed || query) {
                timing_target_off_ = true; // the driver refuses target times / timing queries: plain presents from now on
                fb_pt_ = false;
                NVNVK_LOG_WARN("present with a target time / timing query failed, target times and present-timing feedback switched off");
            }
        } else {
            presented = true;
        }
        if (capture.buffer) {
            ctx.WaitTimeline(value, ~0ull);
            ctx.InvalidateHostBuffer(capture);
            captured_.assign(static_cast<u8*>(capture.mapped),
                             static_cast<u8*>(capture.mapped) + static_cast<std::size_t>(extent_.width) * extent_.height * 4);
            captured_extent_ = extent_;
            ctx.DestroyHostBuffer(capture);
        }
        if (frame_logged) {
            FrameLog::Get().Finish(ctx, value,
                                   std::chrono::duration<double, std::milli>(std::chrono::system_clock::now().time_since_epoch()).count(),
                                   stats_.presents);
        }
    }
    return presented;
}

void Window::Present(s32 index, const Nvn::Rectangle* crop_snapshot, const GuestPresentInfo& guest) {
    if (index < 0 || index >= static_cast<s32>(textures.size())) {
        NVNVK_LOG_ERROR("nvnQueuePresentTexture: invalid texture index %d", index);
        return;
    }
    GetDrawDevice(ctx).DrainSubmits(); // NVNVK_ASYNC_SUBMIT: the frame's submissions must be replayed before it is blitted / presented
    const double t0 = NowMs();
    std::unique_lock wlock{mutex_, std::defer_lock};
    {
        Watchdog::BlockScope scope{"Window::Present: waiting for the window mutex", reinterpret_cast<u64>(this), static_cast<u64>(index)};
        wlock.lock();
    }
    Texture& tex = *textures[static_cast<std::size_t>(index)];
    {
        std::scoped_lock slots{slot_mutex_};
        present_crop_ = crop_snapshot ? *crop_snapshot : crop_;
    }
    UpdateDesiredState();
    DrainFeedback();
    pace_wait_acc_ms_ = 0.0;
    last_queued_ms_ = 0.0;
    last_target_ms_ = 0.0;
    cur_frame_ = guest.frame;

    // ---- pacing plan -------------------------------------------------------------------------------
    // The game's present interval N means "show this frame for N/60 s". FIFO blocks on the display, which gives the
    // right pacing only when the display refresh is (close to) an integer multiple of the guest's: then the frame is
    // presented k = N*refresh/60 times (vsync-locked, judder free: every frame is shown for exactly k vblanks). Any
    // other case (MAILBOX/IMMEDIATE, a 144 Hz display, dropped frames) is paced by time on a fixed 60 Hz-based grid, or, with a
    // pacing policy (NVNVK_PACING, docs/pacing.md), by display target times (timed) or by vblank-aligned calls (quantised).
    const bool limit = ctx.create_info.frame_limit ? ctx.create_info.frame_limit() : true;
    const bool fifo_like = present_mode_ == VK_PRESENT_MODE_FIFO_KHR || present_mode_ == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
    const s32 interval = present_interval_;
    long locked = 0; // vblanks per game frame when vsync-locked, else 0
    if (limit && interval >= 1 && fifo_like && refresh_learned_ && !lock_disabled_) {
        const double k = interval * (1000.0 / kGuestRefreshHz) / refresh_period_ms_;
        const long kr = std::lround(k);
        if (kr >= 1 && std::fabs(k - static_cast<double>(kr)) / k < kLockTolerance) {
            locked = kr;
        }
    }
    // Measure the display refresh once: FIFO with every game frame presented twice keeps the swapchain queue full, so
    // acquires return on vblanks (a vblank fit over the completion times gives the period).
    const bool was_calibrating = calibrating_;
    calibrating_ = limit && fifo_like && !refresh_learned_ && !calibration_failed_ && present_interval_ != 0;
    if (calibrating_ && !was_calibrating) {
        calib_events_.clear();
        calib_presents_ = 0;
    }
    const long total = calibrating_ ? 2 : std::max(locked, 1L);
    timing_target_ms_ = 0.0;
    present_at_ms_ = 0.0;
    planned_v_ = -1;
    const bool vrr = vrr_forced_ >= 0 ? vrr_forced_ == 1 : vrr_.load(std::memory_order_relaxed);
    const char* policy_name = !limit || interval < 1 ? "unpaced" : locked ? "lock" : calibrating_ ? "calibrate" : vrr ? "vrr" : "grid";
    bool skip_pace_to = false;
    if (limit && interval >= 1 && locked == 0 && !calibrating_ && total == 1 && fifo_like && refresh_learned_ && !advice_logged_ && !vrr) {
        advice_logged_ = true;
        const double k = interval * (1000.0 / kGuestRefreshHz) / refresh_period_ms_;
        NVNVK_LOG_WARN("display refresh %.2f Hz is not a multiple of the game's %.0f fps (%.3f vblanks per frame): every frame is shown for %d or %d "
                       "refreshes alternately, which is visible judder that no presenter can remove on a fixed-refresh display. Smooth options: a "
                       "120 Hz or 60 Hz mode, or variable refresh (VRR / adaptive sync); see docs/pacing.md. The pacing policy only "
                       "decides how regular that 2/3 pattern is (NVNVK_PACING=%s now)", 1000.0 / refresh_period_ms_, 1000.0 / (interval * (1000.0 / kGuestRefreshHz)),
                       k, static_cast<int>(std::floor(k)), static_cast<int>(std::ceil(k)), Pace::PolicyName(policy_.load()));
    }
    if (limit && interval >= 1 && locked == 0 && !calibrating_ && total == 1 && !vrr) {
        const Pace::Policy want = policy_.load(std::memory_order_relaxed);
        const double step = interval * (1000.0 / kGuestRefreshHz);
        const bool use_timed = want == Pace::Policy::Timed && timing_active_ && !timing_target_off_;
        const bool use_quant = !use_timed && want != Pace::Policy::Grid && (fb_pt_ || fb_pw_ || sim_period_ms_ > 0.0) && clock_.Valid();
        if (use_timed) {
            // Display target time: the frame's slot on the same (unjittered) 60 Hz-based grid PaceTo sleeps on, plus one lead (one refresh period).
            // The display shows the frame at the refresh cycle nearest to the target, so the wake-up jitter of the thread that calls present (and
            // the replay time) no longer reaches the screen: the refresh cycles per game frame come out as the unavoidable 2/3 pattern.
            // tools/perf/pacing_sim.py policy "layer" models exactly this. A target that is already in the past at the call (late frame) is
            // counted and shown at the next refresh.
            static const double lead_env = [] {
                const char* e = ::NvnVk::GetEnv("NVNVK_PRESENT_TIMING_LEAD_MS");
                return e && *e ? std::strtod(e, nullptr) : 0.0;
            }();
            const double lead = lead_env > 0.0 ? lead_env : (timing_refresh_ms_ > 0.0 ? timing_refresh_ms_ : (clock_.Valid() ? clock_.Period() : 7.0));
            const double now_t = NowMs();
            double nominal = deadline_ms_ <= 0.0 ? now_t : deadline_ms_ + step; // same derivation as PaceTo (run after this present)
            if (deadline_ms_ > 0.0 && (nominal < now_t - 1000.0 / kGuestRefreshHz || nominal > now_t + 2.0 * step + 50.0)) {
                nominal = now_t + step;
            }
            double target = nominal + lead;
            if (target <= now_t) {
                ++timing_resyncs_;
                target = now_t;
            }
            timing_target_ms_ = target;
            policy_name = "timed";
            ++stat_timed_;
            if (timing_local_domain_ && (timing_presents_ & 255) == 255) {
                CalibrateSwapchainLocal(ctx.device, timing_calibrate_, swapchain_, timing_domain_id_, timing_offset_ns_); // follow clock drift
            }
        } else if (use_quant) {
            // Quantised: the quantiser picks the vblank this frame is shown at (2/3 pattern for 2.4 vblanks per frame); the replay thread calls
            // vkQueuePresentKHR just before it (FIFO shows the image at the first vblank after the call).
            const double period = clock_.Period();
            const double now_t = NowMs();
            const double submit_est = stats_.presents ? std::max(0.5, (stats_.acquire_ms + stats_.record_submit_ms) / static_cast<double>(stats_.presents)) : 1.0;
            const double lead = QuantLeadMs(period);
            static const double buffer_ms = [] {
                const char* e = ::NvnVk::GetEnv("NVNVK_PACE_BUFFER_MS"); // standing slack between "frame ready" and its call (work/paceA/qsim_table.md: 0-1 ms is enough)
                return e && *e ? std::atof(e) : 1.0;
            }();
            const s64 earliest = clock_.IndexAtOrAfter(now_t + submit_est + lead + buffer_ms);
            s64 v = quantiser_.Next(step / period, earliest);
            double at = clock_.VblankTime(v) - lead;
            if (at > now_t + 3.0 * step + 20.0) {
                // the slot ran far ahead of the clock (stale state after a pause / a clock re-anchoring): restart the pattern from the earliest vblank
                quantiser_.Reset();
                v = quantiser_.Next(step / period, earliest);
                at = clock_.VblankTime(v) - lead;
            }
            present_at_ms_ = at;
            planned_v_ = v;
            policy_name = "quantised";
            skip_pace_to = true;
            ++stat_quantised_;
        } else {
            ++stat_grid_;
        }
    } else if (locked) {
        ++stat_lock_;
    } else if (vrr) {
        ++stat_vrr_;
    }
    if (const char* prev = last_policy_name_.load(std::memory_order_relaxed); std::strcmp(prev, policy_name) != 0) {
        NVNVK_LOG_INFO("pacing policy in force: %s (was %s; requested %s)", policy_name, prev, Pace::PolicyName(policy_.load()));
        if (Telemetry::Enabled()) {
            Telemetry::Event(std::string{"policy "} + policy_name);
        }
    }
    last_policy_name_.store(policy_name, std::memory_order_relaxed);

    u64 value = 0;
    bool shown = false;
    const double loop_start = NowMs();
    long done = 0;
    for (long i = 0; i < total; ++i) {
        u64 v = 0;
        const bool ok = PresentOnce(tex, i > 0, v);
        if (!ok) {
            break;
        }
        shown = true;
        value = v;
        ++done;
        if (i > 0) ++stats_.repeats;
    }
    present_at_ms_ = 0.0;
    if (done > 1) {
        // average cost of one present of a repeated frame (one display refresh when FIFO throttles)
        const double each = (NowMs() - loop_start) / static_cast<double>(done);
        repeat_cost_ms_ = repeat_samples_++ == 0 ? each : repeat_cost_ms_ * 0.9 + each * 0.1;
    }
    // The vsync lock assumes a repeat present costs one display refresh (FIFO back-pressure). A software X server
    // (Xvfb: ~40 ms per present, no vblank) or a compositor that is not throttling breaks that: pace by time instead.
    if (total > 1 && !calibrating_ && repeat_samples_ >= 16 && repeat_cost_ms_ > 1.2 * refresh_period_ms_ && !lock_disabled_) {
        lock_disabled_ = true;
        NVNVK_LOG_WARN("a present of a repeated frame takes %.1f ms, more than the display refresh (%.1f ms): the present path is not "
                       "vsync-throttled (software X server?); pacing the game's interval by time instead of vsync",
                       repeat_cost_ms_, refresh_period_ms_);
    }
    if (shown) {
        std::scoped_lock slots{slot_mutex_};
        slot_free_value_[static_cast<std::size_t>(index)] = value;
    } else {
        ++stats_.dropped;
    }

    if (calibrating_) {
        ++calib_presents_;
        double period = 0.0;
        if (calib_events_.size() >= kCalibrationEvents && FitRefreshPeriod(calib_events_, period)) {
            refresh_period_ms_ = period;
            refresh_learned_ = true;
            calibrating_ = false;
            clock_.SetPeriodHint(period);
            NVNVK_LOG_INFO("display refresh measured from FIFO back-pressure: %.3f ms = %.2f Hz (%zu vblank events)", period,
                           1000.0 / period, calib_events_.size());
        } else if (calib_presents_ >= kCalibrationPresents || (zero_extent_ || acquire_blocked_)) {
            if (calib_presents_ >= kCalibrationPresents) {
                calibration_failed_ = true; // acquires never blocked (no back-pressure): time-based pacing only
                NVNVK_LOG_WARN("display refresh could not be measured (%zu back-pressured acquires in %u presents): "
                               "pacing by time instead of vsync", calib_events_.size(), calib_presents_);
            }
            calibrating_ = false;
        }
    }

    // Time-based pacing when not vsync-locked (and for dropped frames: a hidden window must not spin the game).
    // The quantised policy already waited for its vblank slot before the present call: no second wait (no double pacing, no drift).
    if (limit && interval >= 1 && (locked == 0 || !shown) && !calibrating_) {
        if (skip_pace_to && shown) {
            deadline_ms_ = 0.0; // the grid restarts when the grid policy resumes
        } else {
            PaceTo(static_cast<double>(interval));
        }
    } else if (!limit || interval < 1 || locked != 0) {
        deadline_ms_ = 0.0; // grid restarts when pacing by time resumes
    }

    const double end = NowMs();
    if (last_present_ms_ > 0.0) {
        // frame-time histogram of the game's presents (stall analysis, see docs/shader-translation.md)
        const double dt = end - last_present_ms_;
        const char* bucket = dt <= 20.0 ? "present interval <= 20 ms" : dt <= 40.0 ? "present interval 20-40 ms"
                             : dt <= 70.0 ? "present interval 40-70 ms" : dt <= 100.0 ? "present interval 70-100 ms"
                             : dt <= 200.0 ? "present interval 100-200 ms" : "present interval > 200 ms";
        Usage::Add(bucket);
        if (dt > 50.0) {
            Usage::Add("present hitch excess (ms above 33 ms, intervals over 50 ms)", static_cast<u64>(dt - 33.0));
        }
        GetPacing().Record(end, dt, present_mode_, interval, shown, locked);
    }
    last_present_ms_ = end;
    if (NvnVk::Crit::Enabled()) {
        NvnVk::Crit::Emit(NvnVk::Crit::Kind::Mark, NvnVk::Crit::Name("present finished (replay thread)"), static_cast<u64>(index), static_cast<u64>(done));
    }
    ++stats_.presents;
    g_total_presents.fetch_add(1, std::memory_order_relaxed);
    if (ctx.create_info.frame_displayed) {
        ctx.create_info.frame_displayed();
    }
    stats_.last_cpu_ms = last_present_ms_ - t0;
    if (Telemetry::Enabled()) {
        Telemetry::FrameRecord rec;
        rec.frame = guest.frame;
        rec.t_guest_ms = guest.call_ms > 0.0 ? guest.call_ms : t0;
        rec.t_layer_ms = t0;
        rec.t_queued_ms = last_queued_ms_;
        rec.t_done_ms = end;
        rec.target_ms = last_target_ms_;
        rec.guest_ms = guest.guest_ms;
        rec.acq_wait_ms = guest.acq_wait_ms;
        rec.pace_wait_ms = pace_wait_acc_ms_;
        rec.step_ms = interval >= 1 ? interval * (1000.0 / kGuestRefreshHz) : 0.0;
        rec.repeats = done > 1 ? static_cast<int>(done - 1) : 0;
        rec.dropped = !shown;
        rec.mode = ModeName(present_mode_);
        rec.policy = policy_name;
        Telemetry::OnFrame(rec);
    }
    if ((stats_.presents & 15) == 0) {
        char buf[896];
        std::snprintf(buf, sizeof(buf),
                      "present path: mode %s, interval %d, %s, swapchain %ux%u%s (%llu creations), display refresh %s%.3f ms (%.2f Hz); "
                      "%llu presents, %llu repeat presents, %llu dropped, %llu suboptimal, %llu out-of-date; "
                      "per present: acquire %.3f ms, record+submit %.3f ms, vkQueuePresentKHR %.3f ms; "
                      "%llu acquires held at the 30 fps grid by loading bursts; %llu acquire pacing waits slept in the guest kernel "
                      "(%.1f ms)\n",
                      ModeName(present_mode_), interval,
                      locked ? ("vsync-locked x" + std::to_string(locked)).c_str() : (limit ? "time-paced" : "unpaced"), extent_.width,
                      extent_.height, extent_follows_layout_ ? " (follows window)" : "",
                      static_cast<unsigned long long>(stats_.swapchain_creations), refresh_from_hint_ ? "(window system) " : refresh_learned_ ? "(measured) " : "(default) ",
                      refresh_period_ms_, 1000.0 / refresh_period_ms_, static_cast<unsigned long long>(stats_.presents),
                      static_cast<unsigned long long>(stats_.repeats), static_cast<unsigned long long>(stats_.dropped),
                      static_cast<unsigned long long>(stats_.suboptimal), static_cast<unsigned long long>(stats_.out_of_date),
                      stats_.acquire_ms / static_cast<double>(stats_.presents), stats_.record_submit_ms / static_cast<double>(stats_.presents),
                      stats_.queue_present_ms / static_cast<double>(stats_.presents),
                      static_cast<unsigned long long>(load_paced_acquires_.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(guest_sleeps_.load(std::memory_order_relaxed)),
                      static_cast<double>(guest_sleep_ns_.load(std::memory_order_relaxed)) / 1e6);
        std::scoped_lock lock{g_report_mutex};
        g_window_report = buf;
        char pb[512];
        std::snprintf(pb, sizeof(pb),
                      "pacing policy: requested %s, in force %s; frames: grid %llu, timed %llu, quantised %llu, vsync-lock %llu, vrr %llu; display feedback %s, "
                      "vblank clock %s (period %.4f ms, residual %.3f ms, %zu samples), VRR %s\n",
                      Pace::PolicyName(policy_.load()), policy_name, static_cast<unsigned long long>(stat_grid_), static_cast<unsigned long long>(stat_timed_),
                      static_cast<unsigned long long>(stat_quantised_), static_cast<unsigned long long>(stat_lock_), static_cast<unsigned long long>(stat_vrr_),
                      fb_pt_ ? "present timing" : fb_pw_ ? "present wait" : "none", clock_.Valid() ? "locked" : "not locked",
                      clock_.Period(), clock_.Residual(), clock_.Samples(), vrr ? "yes" : "no");
        g_window_report += pb;
        if (PresentTimingWanted()) {
            char tb[256];
            std::snprintf(tb, sizeof(tb), "present timing (NVNVK_PRESENT_TIMING=1): %s, %llu presents with a target time, %llu of them already late at the call, lead %.2f ms\n",
                          timing_active_ && !timing_target_off_ ? "active" : "NOT active (plain presents)", static_cast<unsigned long long>(timing_presents_),
                          static_cast<unsigned long long>(timing_resyncs_), timing_refresh_ms_ > 0.0 ? timing_refresh_ms_ : 7.0);
            g_window_report += tb;
        }
    }
}

// ---- guest side of a present -------------------------------------------------------------------------------------------

GuestPresentInfo Window::NoteGuestPresent(s32 index) {
    GuestPresentInfo info;
    info.frame = guest_frames_.fetch_add(1, std::memory_order_relaxed);
    info.call_ms = NowMs();
    std::scoped_lock lock{slot_mutex_};
    if (index >= 0 && static_cast<std::size_t>(index) < slot_acquire_ms_.size() && slot_acquire_ms_[static_cast<std::size_t>(index)] > 0.0) {
        info.guest_ms = info.call_ms - slot_acquire_ms_[static_cast<std::size_t>(index)];
        info.acq_wait_ms = slot_acq_wait_ms_[static_cast<std::size_t>(index)];
    }
    return info;
}

void QueueWindowPresent(Context& ctx, const std::shared_ptr<Window>& w, s32 index) {
    const GuestPresentInfo info = w->NoteGuestPresent(index);
    if (GetDrawDevice(ctx).AsyncSubmit()) {
        // NVNVK_ASYNC_SUBMIT: the present (blit, pacing, vkQueuePresentKHR) runs on the replay thread right after the frame's submissions;
        // the guest continues with the next frame and is throttled by the acquire sync of the slot it gets next (Window::Acquire).
        DrawDevice& dd = GetDrawDevice(ctx);
        Nvn::Rectangle crop{};
        w->GetCrop(crop); // the present uses the crop of this call, not whatever the game sets for the next frame
        w->NotePresentQueued(index);
        const u64 blocked = dd.submit_queue.Enqueue(
            [w, index, crop, info] {
                w->Present(index, &crop, info);
                w->PresentFinished(index);
            },
            /*max_backlog=*/6, "present");
        if (blocked) {
            Perf().async_backlog_ns.fetch_add(blocked, std::memory_order_relaxed);
        }
        return;
    }
    w->Present(index, nullptr, info);
}

// ---- pacing policy / display feedback ----------------------------------------------------------------------------------------

void Window::SetPacingPolicy(Pace::Policy policy) {
    if (policy_.exchange(policy) == policy) {
        return;
    }
    // takes effect at the next present (Present holds mutex_ while pacing; the state below is only touched there)
    NVNVK_LOG_INFO("pacing policy requested: %s", Pace::PolicyName(policy));
    if (Telemetry::Enabled()) {
        Telemetry::Event(std::string{"policy_request "} + Pace::PolicyName(policy));
    }
    std::scoped_lock lock{mutex_};
    quantiser_.Reset();
    deadline_ms_ = 0.0;
    timing_target_off_ = false;
    timing_check_n_ = timing_check_ok_ = 0;
    PublishTelemetryMeta();
}

void Window::HandleDisplaySample(u64 present_id, double t_ms, Telemetry::DisplaySource source) {
    Telemetry::OnDisplay(present_id, t_ms, source);
    clock_.AddSample(t_ms);
    const bool valid = clock_.Valid();
    clock_valid_.store(valid, std::memory_order_relaxed);
    if (Telemetry::Enabled()) {
        Telemetry::SetRefresh(valid ? clock_.Period() : (clock_.Hint() > 0.0 ? clock_.Hint() : refresh_period_ms_), vrr_.load(std::memory_order_relaxed));
    }
    // VRR / variable refresh: the display times are not on a vblank grid of the window system's refresh. Only a SUSTAINED condition counts
    // (>= 5 s of display times, nearly all 1 s slices off the grid, game on time: DisplayClock::LooksVariable); a late-frame cluster or a stall
    // never switches the policy. The compositor's own knowledge (NVNVK_VRR from the launcher) takes precedence over this heuristic.
    if (vrr_forced_ < 0) {
        const s32 interval = present_interval_.load(std::memory_order_relaxed);
        clock_.SetGameStep(interval >= 1 ? interval * (1000.0 / kGuestRefreshHz) : 0.0);
        const bool variable = clock_.LooksVariable();
        if (variable != vrr_.load(std::memory_order_relaxed)) {
            if (++vrr_votes_ >= 8) {
                vrr_votes_ = 0;
                vrr_.store(variable, std::memory_order_relaxed);
                NVNVK_LOG_INFO("display feedback says the refresh is %s (display times %s a %.3f ms vblank grid over the last 5 s, grid concentration %.2f)",
                               variable ? "VARIABLE (VRR / adaptive sync): presenting at the game's own cadence, no vblank alignment" : "fixed",
                               variable ? "are not on" : "sit on", clock_.Period(), clock_.LongGridConcentration());
                if (Telemetry::Enabled()) {
                    Telemetry::Event(std::string{"vrr "} + (variable ? "detected" : "cleared"));
                    Telemetry::SetMeta("vrr", variable ? "1 (detected from display times)" : "0");
                }
            }
        } else {
            vrr_votes_ = 0;
        }
    }
    const Inflight& e = inflight_[present_id % inflight_.size()];
    if (e.id != present_id) {
        return;
    }
    if (e.planned_v >= 0 && valid) {
        const s64 actual = clock_.IndexNearest(t_ms);
        if (actual > e.planned_v) {
            ++stat_quant_late_;
            quantiser_.Rebase(e.planned_v, actual); // picked up a vblank late: the pattern restarts from where the display is
        }
    }
    if (e.target_ms > 0.0 && valid) {
        // self-check of the target times: the frame must be visible within half a refresh (+ timestamp slack) of its target
        ++timing_check_n_;
        if (std::fabs(t_ms - e.target_ms) <= 0.5 * clock_.Period() + 1.5) {
            ++timing_check_ok_;
        }
        if (timing_check_n_ >= 60) {
            if (timing_check_ok_ * 10 < timing_check_n_ * 8 && !timing_target_off_) {
                timing_target_off_ = true;
                NVNVK_LOG_WARN("present timing self-check FAILED: only %u of the last %u frames became visible within half a refresh of their "
                               "target time; the compositor/driver does not honour target times here. Switching to %s",
                               timing_check_ok_, timing_check_n_, fb_pt_ || fb_pw_ ? "the quantised policy" : "the grid policy");
                if (Telemetry::Enabled()) {
                    Telemetry::Event("timed self-check failed: target times off");
                }
            } else {
                NVNVK_LOG_INFO("present timing self-check: %u of the last %u frames became visible within half a refresh of their target time",
                               timing_check_ok_, timing_check_n_);
            }
            timing_check_n_ = timing_check_ok_ = 0;
        }
    }
}

void Window::DrainFeedbackForTest() {
    std::scoped_lock lock{mutex_};
    DrainFeedback();
}

void Window::DrainFeedback() {
    if (sim_period_ms_ > 0.0) {
        const double now = NowMs();
        while (!sim_pending_.empty() && sim_pending_.front().second <= now) {
            const auto [id, t] = sim_pending_.front();
            sim_pending_.pop_front();
            HandleDisplaySample(id, t, Telemetry::DisplaySource::PresentWait);
        }
    }
    if (!fb_pt_ && !fb_pw_) {
        return;
    }
    if (fb_pw_) {
        std::vector<std::pair<u64, double>> got;
        {
            std::scoped_lock lock{fb_mutex_};
            got.swap(fb_queue_);
        }
        for (const auto& [id, t] : got) {
            HandleDisplaySample(id, t, Telemetry::DisplaySource::PresentWait);
        }
    }
    if (fb_pt_ && pt_get_past_ && swapchain_) {
        for (int round = 0; round < 4 && fb_pt_; ++round) {
            for (std::size_t i = 0; i < pt_results_.size(); ++i) {
                pt_results_[i] = {};
                pt_results_[i].sType = VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_EXT;
                pt_stages_[i] = {};
                pt_results_[i].presentStageCount = static_cast<u32>(pt_stages_[i].size());
                pt_results_[i].pPresentStages = pt_stages_[i].data();
            }
            VkPastPresentationTimingInfoEXT info{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_INFO_EXT};
            info.swapchain = swapchain_;
            VkPastPresentationTimingPropertiesEXT props{VK_STRUCTURE_TYPE_PAST_PRESENTATION_TIMING_PROPERTIES_EXT};
            props.presentationTimingCount = static_cast<u32>(pt_results_.size());
            props.pPresentationTimings = pt_results_.data();
            const VkResult r = pt_get_past_(ctx.device, &info, &props);
            if (r < 0) {
                NVNVK_LOG_WARN("vkGetPastPresentationTimingEXT failed (%s): display times from present timing switched off", VkResultName(r));
                fb_pt_ = false;
                break;
            }
            for (u32 i = 0; i < props.presentationTimingCount && i < pt_results_.size(); ++i) {
                const VkPastPresentationTimingEXT& res = pt_results_[i];
                if (pt_outstanding_) --pt_outstanding_;
                if (!res.reportComplete) continue;
                const u32 count = std::min<u32>(res.presentStageCount, static_cast<u32>(pt_stages_[i].size()));
                u64 t_ns = 0;
                for (u32 j = 0; j < count; ++j) {
                    if (res.pPresentStages[j].stage & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT) {
                        t_ns = res.pPresentStages[j].time;
                    }
                }
                if (t_ns == 0 && count > 0) {
                    t_ns = res.pPresentStages[count - 1].time;
                }
                if (t_ns == 0) continue;
                double ms;
                if (res.timeDomain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR) {
                    ms = static_cast<double>(t_ns) / 1.0e6;
                } else if (res.timeDomain == VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT && timing_local_domain_) {
                    ms = static_cast<double>(static_cast<s64>(t_ns) - timing_offset_ns_) / 1.0e6;
                } else {
                    if (!unconvertible_warned_) {
                        unconvertible_warned_ = true;
                        NVNVK_LOG_WARN("present timing reports times in time domain %d which cannot be converted to the steady clock: display times unavailable",
                                       static_cast<int>(res.timeDomain));
                    }
                    continue;
                }
                HandleDisplaySample(res.presentId, ms, Telemetry::DisplaySource::PresentTiming);
            }
            if (r != VK_INCOMPLETE) break;
        }
    }
}

void Window::StartFeedbackThread() {
    if (fb_thread_.joinable()) {
        return;
    }
    fb_stop_.store(false);
    fb_thread_ = std::thread{[this] {
        int errors = 0;
        while (!fb_stop_.load(std::memory_order_relaxed)) {
            u64 id = 0;
            double issued = 0.0;
            {
                std::unique_lock lock{fb_mutex_};
                fb_cv_.wait_for(lock, std::chrono::milliseconds(50), [this] { return fb_stop_.load() || !fb_wait_ids_.empty(); });
                if (fb_stop_.load() || fb_wait_ids_.empty()) {
                    continue;
                }
                id = fb_wait_ids_.front().first;
                issued = fb_wait_ids_.front().second;
            }
            VkResult r = VK_ERROR_UNKNOWN;
            double t = 0.0;
            bool have_swapchain = false;
            {
                std::scoped_lock wl{fb_wait_mutex_};
                if (fb_swapchain_) {
                    have_swapchain = true;
                    VkPresentWait2InfoKHR wi{VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR};
                    wi.presentId = id;
                    wi.timeout = 0; // poll: the call must not hold the swapchain (externally synchronized with acquire / present) for long
                    r = pw_wait_(ctx.device, fb_swapchain_, &wi);
                    t = NowMs();
                }
            }
            std::unique_lock lock{fb_mutex_};
            if (!have_swapchain) {
                fb_wait_ids_.clear();
                continue;
            }
            if (r == VK_SUCCESS) {
                if (!fb_wait_ids_.empty() && fb_wait_ids_.front().first == id) fb_wait_ids_.pop_front();
                fb_queue_.emplace_back(id, t);
            } else if (r == VK_TIMEOUT || r == VK_NOT_READY) {
                if (NowMs() - issued > 300.0 && !fb_wait_ids_.empty() && fb_wait_ids_.front().first == id) {
                    fb_wait_ids_.pop_front(); // never presented (failed present): do not wait for it forever
                } else {
                    lock.unlock();
                    std::this_thread::sleep_for(std::chrono::microseconds(150)); // polling period = timestamp resolution of the display times
                }
            } else {
                if (!fb_wait_ids_.empty() && fb_wait_ids_.front().first == id) fb_wait_ids_.pop_front();
                if (++errors >= 20) {
                    NVNVK_LOG_WARN("vkWaitForPresent2KHR keeps failing (%s): display feedback by present wait stopped", VkResultName(r));
                    fb_wait_ids_.clear();
                    break;
                }
            }
        }
    }};
}

void Window::StopFeedback() {
    {
        std::scoped_lock wl{fb_wait_mutex_}; // waits for a wait in progress (<= 8 ms)
        fb_swapchain_ = VK_NULL_HANDLE;
    }
    {
        std::scoped_lock lock{fb_mutex_};
        fb_wait_ids_.clear();
        fb_queue_.clear();
    }
}

void Window::JoinFeedbackThread() {
    fb_stop_.store(true);
    fb_cv_.notify_all();
    if (fb_thread_.joinable()) {
        fb_thread_.join();
    }
}

void Window::QuerySurfaceTimingCaps(bool& pt_supported, VkPresentStageFlagsEXT& stages, bool& pw_supported, bool& id_supported) {
    pt_supported = pw_supported = id_supported = false;
    stages = 0;
    const auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR>(
        vkGetInstanceProcAddr(ctx.instance, "vkGetPhysicalDeviceSurfaceCapabilities2KHR"));
    if (!fn) {
        return;
    }
    VkPresentTimingSurfaceCapabilitiesEXT pt{VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
    VkSurfaceCapabilitiesPresentWait2KHR pw{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR};
    VkSurfaceCapabilitiesPresentId2KHR pid{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_PRESENT_ID_2_KHR};
    void* chain = nullptr;
    if (ctx.caps.present_timing) {
        pt.pNext = chain;
        chain = &pt;
    }
    if (ctx.caps.present_wait2) {
        pw.pNext = chain;
        chain = &pw;
    }
    pid.pNext = chain;
    chain = &pid;
    VkPhysicalDeviceSurfaceInfo2KHR si{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR};
    si.surface = surface_;
    VkSurfaceCapabilities2KHR caps2{VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
    caps2.pNext = chain;
    if (fn(ctx.physical_device, &si, &caps2) != VK_SUCCESS) {
        return;
    }
    pt_supported = ctx.caps.present_timing && pt.presentTimingSupported && pt.presentAtAbsoluteTimeSupported;
    stages = ctx.caps.present_timing ? pt.presentStageQueries : 0;
    pw_supported = ctx.caps.present_wait2 && pw.presentWait2Supported;
    id_supported = pid.presentId2Supported;
    NVNVK_LOG_INFO("surface present timing caps: present timing %d (absolute %d, stage queries 0x%x), present wait2 %d, present id2 %d",
                   ctx.caps.present_timing ? pt.presentTimingSupported : -1, ctx.caps.present_timing ? pt.presentAtAbsoluteTimeSupported : -1,
                   static_cast<unsigned>(stages), ctx.caps.present_wait2 ? pw.presentWait2Supported : -1, pid.presentId2Supported);
}

void Window::PublishTelemetryMeta() {
    if (!Telemetry::Enabled()) {
        return;
    }
    auto num = [](double v, int prec) {
        char b[48];
        std::snprintf(b, sizeof(b), "%.*f", prec, v);
        return std::string{b};
    };
    Telemetry::SetMeta("device", ctx.properties.deviceName);
    Telemetry::SetMeta("driver_version", std::to_string(ctx.properties.driverVersion));
    std::string wsys = "unknown";
    for (const char* e : ctx.create_info.instance_extensions) {
        if (std::strstr(e, "wayland")) wsys = "wayland";
        else if (std::strstr(e, "xcb") || std::strstr(e, "xlib")) wsys = "x11";
    }
    Telemetry::SetMeta("window_system", wsys);
    std::string comp;
    for (const char* name : {"XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP", "WAYLAND_DISPLAY", "DISPLAY", "SDL_VIDEO_DRIVER"}) {
        if (const char* v = ::NvnVk::GetEnv(name); v && *v) {
            comp += std::string{comp.empty() ? "" : " "} + name + "=" + v;
        }
    }
    if (::NvnVk::GetEnv("HYPRLAND_INSTANCE_SIGNATURE")) comp = "hyprland " + comp;
    else if (const char* d = ::NvnVk::GetEnv("XDG_CURRENT_DESKTOP"); d && *d) comp = std::string{d} + " " + comp;
    Telemetry::SetMeta("compositor", comp);
    Telemetry::SetMeta("refresh_hz_hint", refresh_from_hint_ ? num(1000.0 / refresh_period_ms_, 3) : "unknown");
    Telemetry::SetMeta("refresh_period_ms", num(refresh_period_ms_, 4));
    Telemetry::SetMeta("swapchain", std::to_string(extent_.width) + "x" + std::to_string(extent_.height));
    Telemetry::SetMeta("swapchain_images", std::to_string(swap_images_.size()));
    Telemetry::SetMeta("present_mode", ModeName(present_mode_));
    Telemetry::SetMeta("game_interval", std::to_string(present_interval_.load()));
    Telemetry::SetMeta("policy_requested", Pace::PolicyName(policy_.load()));
    Telemetry::SetMeta("vrr", vrr_forced_ < 0 ? (vrr_.load() ? "1 (detected)" : "0 or unknown (detected from display times)") : (vrr_forced_ ? "1 (NVNVK_VRR)" : "0 (NVNVK_VRR)"));
    Telemetry::SetMeta("display_feedback", FeedbackName());
    if (sim_period_ms_ > 0.0) Telemetry::SetMeta("simulated_vblank_hz", num(1000.0 / sim_period_ms_, 3));
    Telemetry::SetMeta("target_times", timing_active_ ? "available" : "no");
    Telemetry::SetMeta("game_step_ms", num(present_interval_.load() * (1000.0 / kGuestRefreshHz), 3));
}

u64 TotalPresentCount() {
    return g_total_presents.load(std::memory_order_relaxed);
}

std::string Window::DiagReport() {
    char buf[1536];
    std::unique_lock lock{mutex_, std::try_to_lock};
    const bool busy = !lock.owns_lock();
    const double now = NowMs();
    std::string slots;
    for (std::size_t i = 0; i < slot_free_value_.size() && i < 8; ++i) {
        slots += (i ? "," : "") + std::to_string(slot_free_value_[i]);
    }
    std::snprintf(buf, sizeof(buf),
                  "%s; swapchain %ux%u, %zu images, present mode %s, interval %d, window textures %zu (active %d, next slot %d), slot-free "
                  "timeline values [%s]; flags: dirty %d, acquire_blocked %d, zero_extent %d, surface_lost %d, lock_disabled %d, "
                  "calibrating %d; last present finished %.3f s ago; %llu presents (%llu repeat, %llu dropped, %llu suboptimal, %llu "
                  "out-of-date, %llu swapchain creations); per present: acquire %.3f ms, record+submit %.3f ms, vkQueuePresentKHR %.3f ms\n",
                  busy ? "window mutex HELD (a present is in progress or stuck)" : "window mutex free", extent_.width, extent_.height,
                  swap_images_.size(), ModeName(present_mode_), present_interval_.load(), textures.size(), num_active_, next_slot_, slots.c_str(),
                  swapchain_dirty_, acquire_blocked_, zero_extent_, surface_lost_, lock_disabled_, calibrating_,
                  last_present_ms_ > 0.0 ? (now - last_present_ms_) / 1000.0 : -1.0, static_cast<unsigned long long>(stats_.presents),
                  static_cast<unsigned long long>(stats_.repeats), static_cast<unsigned long long>(stats_.dropped),
                  static_cast<unsigned long long>(stats_.suboptimal), static_cast<unsigned long long>(stats_.out_of_date),
                  static_cast<unsigned long long>(stats_.swapchain_creations),
                  stats_.presents ? stats_.acquire_ms / static_cast<double>(stats_.presents) : 0.0,
                  stats_.presents ? stats_.record_submit_ms / static_cast<double>(stats_.presents) : 0.0,
                  stats_.presents ? stats_.queue_present_ms / static_cast<double>(stats_.presents) : 0.0);
    return buf;
}

} // namespace NvnVk
