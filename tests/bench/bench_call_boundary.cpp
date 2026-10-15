// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Cost of the host/library boundary of one NVN call: what NvnVk::Call() adds around the handler (shutdown gate, per-core call counters,
// watchdog call ring, first-call bookkeeping, crit/timeline switches) compared with dispatching the handler directly.
//
//   fixed call pattern over all catalogue functions (10 300 calls per "frame", repeated), every handler is the same trivial function
//   that reads three arguments through the virtual CallContext and writes the return value, exactly the shape of the generated handlers.
//     dispatch   NvnDispatcher::Dispatch(api, ctx)               (handler table + indirect call)
//     watchdog   Watchdog::CallScope + Dispatch                  (the part of Call() that existed before the library had a public API:
//                                                                 the stall watchdog's call ring, one steady_clock read per call)
//     call       NvnVk::Call(api, ctx, info)                     (the whole hot path of the library)
//   call - dispatch is the per-call cost of the library's bookkeeping, call - watchdog what is not the watchdog ring. A fixed pattern keeps the branch predictors warm:
//   a lower bound; the real game (4 800 distinct call sites) mispredicts more. Run: bench_call_boundary [frames]

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "catalog/nvn_dispatch.h"
#include "nvn_vk_watchdog.h"
#include "nvnvk/nvnvk.h"

using namespace NvnVk;
using Clock = std::chrono::steady_clock;

namespace {

class NullMemory final : public GuestMemory {
public:
    u8* HostPtr(u64, std::size_t) override { return nullptr; }
};

class BenchHost final : public Host {
public:
    GuestMemory& Memory() override { return memory_; }
    void Log(LogLevel, const char*) override {}

private:
    NullMemory memory_;
};

class Ctx final : public CallContext {
public:
    std::uint64_t Arg(int i) const override { return x[i]; }
    float FArg(int) const override { return 0.0f; }
    std::uint8_t* GuestPtr(std::uint64_t, std::size_t) override { return nullptr; }
    void SetReturn(std::uint64_t v) override { x[0] = v; }
    void SetFReturn(float) override {}
    std::uint64_t x[8]{1, 2, 3, 4, 5, 6, 7, 8};
};

void TrivialHandler(CallContext& c) {
    c.SetReturn(c.Arg(0) + c.Arg(1) + c.Arg(2));
}

double Ns(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::nano>(b - a).count(); }

} // namespace

int main(int argc, char** argv) {
    const int frames = argc > 1 ? std::atoi(argv[1]) : 20000;
    constexpr std::size_t kCallsPerFrame = 10300;
    BenchHost host;
    Config config;
    config.summary_path = "0"; // no summary file from a benchmark
    if (!Initialize(config, host)) {
        std::fprintf(stderr, "Initialize failed\n");
        return 1;
    }
    for (std::size_t i = 0; i < kNvnApiCount; ++i) {
        SetApiHandler(static_cast<NvnApi>(i), &TrivialHandler);
    }
    std::mt19937 rng(12345);
    std::vector<NvnApi> pattern(kCallsPerFrame);
    for (NvnApi& a : pattern) {
        a = static_cast<NvnApi>(rng() % kNvnApiCount);
    }
    Ctx ctx;
    const CallInfo info{0, 0x1000, ctx.x};
    double best_dispatch = 1e18, best_call = 1e18, best_watchdog = 1e18;
    for (int round = 0; round < 5; ++round) {
        auto t0 = Clock::now();
        for (int f = 0; f < frames; ++f) {
            for (const NvnApi a : pattern) {
                NvnDispatcher::Dispatch(a, ctx);
            }
        }
        auto t1 = Clock::now();
        for (int f = 0; f < frames; ++f) {
            for (const NvnApi a : pattern) {
                const Watchdog::CallScope scope{0, "bench", ctx.x, 0x1000};
                NvnDispatcher::Dispatch(a, ctx);
            }
        }
        auto t1c = Clock::now();
        for (int f = 0; f < frames; ++f) {
            for (const NvnApi a : pattern) {
                Call(a, ctx, info);
            }
        }
        auto t2 = Clock::now();
        const double calls = static_cast<double>(frames) * static_cast<double>(kCallsPerFrame);
        best_dispatch = std::min(best_dispatch, Ns(t0, t1) / calls);
        best_watchdog = std::min(best_watchdog, Ns(t1, t1c) / calls);
        best_call = std::min(best_call, Ns(t1c, t2) / calls);
    }
    std::printf("catalogue %zu functions, %zu calls/frame pattern, %d frames x 5 rounds (best round)\n", kNvnApiCount, kCallsPerFrame, frames);
    std::printf("dispatch only : %7.2f ns/call\n", best_dispatch);
    std::printf("watchdog scope: %7.2f ns/call  (+%.2f ns over dispatch: the stall watchdog's call ring)\n", best_watchdog, best_watchdog - best_dispatch);
    std::printf("Call()        : %7.2f ns/call  (+%.2f ns over dispatch = %.1f us per 10 300-call frame; +%.2f ns over the watchdog scope)\n", best_call,
                best_call - best_dispatch, (best_call - best_dispatch) * kCallsPerFrame / 1000.0, best_call - best_watchdog);
    BeginShutdown();
    Shutdown();
    return 0;
}
