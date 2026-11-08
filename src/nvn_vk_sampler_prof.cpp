// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "nvn_vk_backtrace.h"
#include "nvn_vk_env.h"
#include "nvn_vk_sampler_prof.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <signal.h>
#include <string>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <vector>

#include <pthread.h>

namespace NvnVk::SampleProf {
namespace {

constexpr std::size_t kMaxSamples = 256u << 10;
constexpr int kDepth = 10; ///< frames kept per sample (frame 0 = the interrupted instruction)
std::uint64_t* g_samples = nullptr; ///< kMaxSamples * kDepth
std::atomic<std::size_t> g_count{0};
std::atomic<bool> g_started{false};

/// The interrupted instruction of the signal context.
std::uint64_t InterruptedPc(const ucontext_t* uc) {
#if defined(__x86_64__)
    return static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
#elif defined(__aarch64__)
    return static_cast<std::uint64_t>(uc->uc_mcontext.pc);
#else
    (void)uc;
    return 0;
#endif
}

void Handler(int, siginfo_t*, void* ucv) {
    const auto* uc = static_cast<const ucontext_t*>(ucv);
    const std::size_t i = g_count.fetch_add(1, std::memory_order_relaxed);
    if (i < kMaxSamples) {
        std::uint64_t* out = g_samples + i * kDepth;
        void* frames[kDepth];
        // CaptureStack unwinds from the handler: frames[0..1] are the handler / signal trampoline; the interrupted pc is in the context
        const int n = ::NvnVk::CaptureStack(frames, kDepth);
        out[0] = InterruptedPc(uc);
        int w = 1;
        bool past_trampoline = false;
        for (int k = 0; k < n && w < kDepth; ++k) {
            const auto a = reinterpret_cast<std::uint64_t>(frames[k]);
            if (!past_trampoline) {
                // skip the handler and the kernel's sigreturn trampoline, continue from the frame of the interrupted code
                if (k >= 3) past_trampoline = true; else continue;
            }
            out[w++] = a;
        }
    }
}

int Hz() {
    static const int hz = [] {
        const char* e = ::NvnVk::GetEnv("NVNVK_SAMPLE_PROF");
        return e && *e ? std::atoi(e) : 0;
    }();
    return hz;
}

} // namespace

void StartThisThread() {
    static thread_local bool done = false;
    if (done || Hz() <= 0) {
        return;
    }
    done = true;
    bool expected = false;
    if (g_started.compare_exchange_strong(expected, true)) {
        g_samples = static_cast<std::uint64_t*>(std::calloc(kMaxSamples * kDepth, sizeof(std::uint64_t)));
        void* warm[2];
        ::NvnVk::CaptureStack(warm, 2); // loads the unwinder (libgcc_s on glibc) outside the signal handler
        struct sigaction sa{};
        sa.sa_sigaction = Handler;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGPROF, &sa, nullptr);
    }
    clockid_t cid{};
    if (pthread_getcpuclockid(pthread_self(), &cid) != 0) {
        return;
    }
    sigevent sev{};
    sev.sigev_notify = SIGEV_THREAD_ID;
    sev.sigev_signo = SIGPROF;
    sev._sigev_un._tid = static_cast<pid_t>(::gettid());
    timer_t timer{};
    if (timer_create(cid, &sev, &timer) != 0) {
        return;
    }
    itimerspec its{};
    const long period_ns = 1000000000L / Hz();
    its.it_interval.tv_nsec = period_ns % 1000000000L;
    its.it_interval.tv_sec = period_ns / 1000000000L;
    its.it_value = its.it_interval;
    timer_settime(timer, 0, &its, nullptr);
}

void Dump() {
    if (Hz() <= 0 || !g_samples) {
        return;
    }
    const char* out = ::NvnVk::GetEnv("NVNVK_SAMPLE_PROF_OUT");
    if (!out || !*out) {
        return;
    }
    const std::size_t n = std::min<std::size_t>(g_count.load(), kMaxSamples);
    std::FILE* f = std::fopen(out, "w");
    if (!f) {
        return;
    }
    std::fprintf(f, "# samples %zu hz %d depth %d\n", n, Hz(), kDepth);
    if (std::FILE* m = std::fopen("/proc/self/maps", "r")) {
        char line[1024];
        while (std::fgets(line, sizeof(line), m)) {
            std::fprintf(f, "M %s", line);
        }
        std::fclose(m);
    }
    for (std::size_t i = 0; i < n; ++i) {
        std::fprintf(f, "T");
        for (int k = 0; k < kDepth; ++k) {
            const std::uint64_t a = g_samples[i * kDepth + k];
            if (a == 0) break;
            std::fprintf(f, " %llx", static_cast<unsigned long long>(a));
        }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
}

} // namespace NvnVk::SampleProf
