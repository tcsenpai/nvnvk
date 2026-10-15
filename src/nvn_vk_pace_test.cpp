// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_env.h"
#include "nvn_vk_pace_test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "nvn_vk_draw.h"
#include "nvn_vk_executor.h"
#include "nvn_vk_log.h"
#include "nvn_vk_objects.h"
#include "nvn_vk_runtime.h"
#include "nvn_vk_telemetry.h"

namespace NvnVk {

namespace {

constexpr u32 kW = 1920, kH = 1080;
constexpr u32 kStripW = 3840;
constexpr u32 kBarPeriod = 240;      ///< pixels per bar period
constexpr u32 kPixelsPerFrame = 24;  ///< 1440 px/s at 60 fps: fast enough that judder is visible

double NowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

/// The pattern: vertical bars (alternating saturated colours) with a white tick every second bar; the copy of a 1920-pixel window of
/// a 3840-pixel strip at a moving offset scrolls it at constant speed.
class PatternRenderer {
public:
    explicit PatternRenderer(Context& c) : ctx(c) {}
    ~PatternRenderer() { ctx.DestroyHostBuffer(buffer_); }

    bool Init() {
        buffer_ = ctx.CreateHostBuffer(static_cast<u64>(kStripW) * kH * 4, false);
        if (!buffer_.buffer) {
            return false;
        }
        auto* px = static_cast<u32*>(buffer_.mapped);
        static const u32 colors[4] = {0xFF2020F0u, 0xFF20C020u, 0xFFF08020u, 0xFFF0F0F0u}; // ABGR
        for (u32 y = 0; y < kH; ++y) {
            for (u32 x = 0; x < kStripW; ++x) {
                const u32 bar = (x / (kBarPeriod / 2)) & 3;
                u32 c = colors[bar];
                if (y > kH - 80 && (x % kBarPeriod) < 6) c = 0xFF000000u; // black ticks at the bottom: easy to track by eye
                px[static_cast<std::size_t>(y) * kStripW + x] = c;
            }
        }
        ctx.FlushHostBuffer(buffer_);
        return true;
    }

    void Render(Texture& tex, u64 frame) {
        SubmitSession session(ctx);
        VkCommandBuffer cmd = session.Cmd();
        TransitionTexture(cmd, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy region{};
        region.bufferOffset = static_cast<u64>((frame * kPixelsPerFrame) % kBarPeriod) * 4; // the strip repeats every kBarPeriod pixels
        region.bufferRowLength = kStripW;
        region.bufferImageHeight = kH;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kW, kH, 1};
        vkCmdCopyBufferToImage(cmd, buffer_.buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        session.Flush();
    }

private:
    Context& ctx;
    HostBuffer buffer_{};
};

struct PolicyRun {
    Pace::Policy policy;
    Telemetry::Metrics metrics;
    bool ran{false};
    std::string note;
    std::string csv;
    std::string frame_policy; ///< policy label the frames carried
};

std::string F(double v, int prec = 2) {
    char b[48];
    if (std::isnan(v)) return "n/a";
    std::snprintf(b, sizeof(b), "%.*f", prec, v);
    return b;
}

} // namespace

std::string RunPacingTest(const PaceTestOptions& options, const std::atomic<bool>& stop) {
    if (!Runtime::Get().EnsureContext()) {
        NVNVK_LOG_ERROR("pacing test: Vulkan context creation failed");
        return {};
    }
    Context& ctx = *Runtime::Get().Ctx();
    // The game's boot protection (30 fps acquire grid for the first 12 s) is meant for the loading phase only.
    ::setenv("NVNVK_BOOT_PACE_MS", "0", 0);
    std::vector<std::shared_ptr<Texture>> textures;
    for (int i = 0; i < 3; ++i) {
        auto t = Texture::CreateStandalone(ctx, static_cast<s32>(kW), static_cast<s32>(kH));
        if (!t) {
            NVNVK_LOG_ERROR("pacing test: cannot create the window textures");
            return {};
        }
        textures.push_back(std::move(t));
    }
    auto window = Window::Create(ctx, options.native_window, std::move(textures), 3, /*present_interval=*/1);
    if (!window) {
        NVNVK_LOG_ERROR("pacing test: cannot create the window / swapchain");
        return {};
    }
    PatternRenderer renderer{ctx};
    if (!renderer.Init()) {
        NVNVK_LOG_ERROR("pacing test: cannot create the pattern buffer");
        return {};
    }

    u64 frame_counter = 0;
    const double jitter_ms = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_PACE_TEST_JITTER_MS");
        return e && *e ? std::atof(e) : 0.0;
    }();
    std::mt19937 rng{12345};
    std::normal_distribution<double> jitter{0.0, std::max(jitter_ms, 1e-6)};
    // One game-like frame: acquire (acquire pacing = the game's frame limiter), wait for the slot's fence like the guest does, render, queue the present.
    auto run_frames = [&](double seconds) {
        const double end = NowMs() + seconds * 1000.0;
        while (NowMs() < end && !stop.load()) {
            auto sync = std::make_shared<Sync>(ctx);
            s32 index = 0;
            if (!window->Acquire(sync, index)) {
                break;
            }
            sync->WaitFencedGuest();
            if (jitter_ms > 0.0) {
                // NVNVK_PACE_TEST_JITTER_MS: ready-time jitter of the synthetic game (the replay work of the real game varies by ~2-3 ms)
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::fabs(jitter(rng)) ));
            }
            renderer.Render(*window->textures[static_cast<std::size_t>(index)], frame_counter++);
            QueueWindowPresent(ctx, window, index);
        }
    };

    std::string report;
    report += "NVN presentation test (synthetic moving pattern, 60 fps, same Window/present path as the game)\n";
    report += "  device: " + std::string{ctx.properties.deviceName} + "\n";
    Telemetry::SetMeta("test", "pacing-test");

    // Warm-up under the default policy: swapchain, display feedback, vblank clock.
    window->SetPacingPolicy(Pace::Policy::Grid);
    run_frames(options.warmup_s + 1.5);
    const bool locked = std::strcmp(window->LastPolicyName(), "lock") == 0;
    const bool vrr = window->VrrActive();
    const bool timed_ok = window->TargetTimesAvailable();
    const bool feedback = window->DisplayClockValid();
    report += std::string{"  display feedback: "} + window->FeedbackName() + (feedback ? " (vblank clock locked)" : " (vblank clock NOT locked: display times are missing or not on a vblank grid)") +
              "; target times: " + (timed_ok ? "available" : "not available") + "; VRR: " + (vrr ? "detected" : "no / unknown") +
              "; frame policy after warm-up: " + window->LastPolicyName() + "\n";

    std::vector<Pace::Policy> policies{Pace::Policy::Grid};
    if (locked) {
        report += "  the display refresh is an integer multiple of 60 Hz: the layer vsync-locks (every frame is shown for exactly k refreshes); the pacing policies are not used here.\n";
    } else if (vrr) {
        report += "  variable refresh detected: frames are presented at the game's own cadence (policies grid/timed/quantised are not used).\n";
    } else {
        if (timed_ok) policies.push_back(Pace::Policy::Timed);
        if (feedback) policies.push_back(Pace::Policy::Quantised);
    }

    std::vector<PolicyRun> runs;
    for (Pace::Policy p : policies) {
        if (stop.load()) break;
        PolicyRun run;
        run.policy = p;
        window->SetPacingPolicy(p);
        run_frames(options.warmup_s); // settle (quantiser pattern, target times) before the measured window
        run.csv = options.directory + "/pacing-test-" + Pace::PolicyName(p) + ".csv";
        Telemetry::BeginSession(run.csv);
        run_frames(options.seconds_per_policy);
        GetDrawDevice(ctx).DrainSubmits();
        std::this_thread::sleep_for(std::chrono::milliseconds(400)); // late display feedback of the last frames
        run.frame_policy = window->LastPolicyName();
        window->DrainFeedbackForTest();
        run.metrics = Telemetry::EndSession();
        run.ran = true;
        runs.push_back(run);
    }
    GetDrawDevice(ctx).DrainSubmits();

    report += "\n  policy      frames  fps    judder%  (excl. late)  p50/p99/max display interval ms  latency p50/p99 ms  frames labelled\n";
    const PolicyRun* best = nullptr;
    for (const PolicyRun& r : runs) {
        const Telemetry::Metrics& m = r.metrics;
        char line[256];
        std::snprintf(line, sizeof(line), "  %-10s %7llu %5.1f %9s %12s   %6s / %6s / %6s          %6s / %6s         %s\n", Pace::PolicyName(r.policy),
                      static_cast<unsigned long long>(m.frames), m.fps, F(m.JudderPct() < 0 ? NAN : m.JudderPct()).c_str(),
                      F(m.JudderNotLatePct() < 0 ? NAN : m.JudderNotLatePct()).c_str(), F(m.disp_p50_ms).c_str(), F(m.disp_p99_ms).c_str(),
                      F(m.disp_max_ms).c_str(), F(m.latency_p50_ms).c_str(), F(m.latency_p99_ms).c_str(), r.frame_policy.c_str());
        report += line;
        if (m.JudderNotLatePct() >= 0.0 && m.frames_with_vblanks >= 600) {
            // lower judder wins; a tie (within 0.5 %) goes to the policy with the lower latency, then to the simpler one (the earlier in the list)
            if (!best || m.JudderNotLatePct() < best->metrics.JudderNotLatePct() - 0.5 ||
                (m.JudderNotLatePct() <= best->metrics.JudderNotLatePct() + 0.5 && m.latency_p50_ms < best->metrics.latency_p50_ms - 0.5)) {
                best = &r;
            }
        }
    }
    report += "\n  csv files: ";
    for (const PolicyRun& r : runs) report += r.csv + "  ";
    report += "\n";
    if (runs.empty()) {
        report += "RESULT: the test did not run\n";
    } else if (locked) {
        report += "RESULT: vsync-locked display: nothing to choose. The report above shows the judder of the locked path.\n";
    } else if (vrr) {
        report += "RESULT: variable refresh: nothing to choose (cadence = the game's own).\n";
    } else if (!best) {
        report += "RESULT: no display times were available, so policies cannot be ranked here; keep the default (za without --pacing). "
                  "Send the csv files for analysis.\n";
    } else {
        report += std::string{"RESULT: best policy on this display: "} + Pace::PolicyName(best->policy) + " (judder " + F(best->metrics.JudderNotLatePct()) +
                  " % excluding late frames). Use: za --pacing " + Pace::PolicyName(best->policy) + "\n";
    }
    report += "  Note: on a fixed-refresh display whose refresh is not a multiple of 60 Hz some judder (2/3 refresh pattern) is unavoidable; the judder % above\n"
              "  counts only frames shown for a vblank count outside floor/ceil(refresh/60), i.e. the irregular ones a better pacing policy can remove.\n";

    if (!options.directory.empty()) {
        const std::string path = options.directory + "/pacing-test-report.txt";
        if (std::FILE* f = std::fopen(path.c_str(), "w")) {
            std::fwrite(report.data(), 1, report.size(), f);
            std::fclose(f);
        }
    }
    window.reset();
    return report;
}

} // namespace NvnVk
