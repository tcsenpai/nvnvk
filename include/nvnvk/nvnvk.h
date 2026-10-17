// SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// nvnvk: the NVN graphics API (the Nintendo Switch's GPU API, 53.x) implemented on Vulkan.
//
// The library does not hook anything itself. A host (an emulator with a way to intercept the guest's calls) resolves the
// function names the guest asks for, and for every intercepted call runs Call(api, context, info) with a view of the
// call's registers. Everything else (guest memory, window, logging, pause state) is provided through Host.
//
//   NvnVk::Config cfg;  MyHost host;
//   if (!NvnVk::Initialize(cfg, host)) ...
//   auto api = NvnVk::FindApi("nvnQueueSubmitCommands");           // once per name the guest resolves
//   ...                                                            // per intercepted call:
//   NvnVk::Call(*api, ctx, {core_index, lr, x_registers});
//   ...                                                            // host memory observers forward guest-memory writes:
//   NvnVk::OnHostWrite(guest_address, size);
//   NvnVk::BeginShutdown();  /* stop the guest */  NvnVk::Shutdown();
//
// Thread contract: Initialize once, before the first Call. Call from any guest core thread concurrently. OnHostWrite/OnRemap
// from any thread, never blocking. BeginShutdown from any thread; Shutdown once, after the guest threads stopped and while the
// window is still alive. The API is C++20, static, without ABI promise; the version below changes on every incompatible change
// of Host/Config/Call.

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

#include "nvnvk/call_context.h"
#include "nvnvk/catalog.h"
#include "nvnvk/config.h"
#include "nvnvk/host.h"
#include "nvnvk/timeline.h"

namespace NvnVk {

inline constexpr int kApiVersionMajor = 0;
inline constexpr int kApiVersionMinor = 2;
/// "0.3.0" (the library's own version string).
[[nodiscard]] const char* VersionString();

/// Bind the library to the host: log sink, guest memory, window callbacks, the Vulkan context settings, the handler of every NVN
/// function, the statistics and watchdog threads. False when called twice. Vulkan itself is initialised lazily by the first NVN call
/// that needs it (nvnDeviceInitialize).
bool Initialize(const Config& config, Host& host);

/// Replace the generated Vulkan implementation of one NVN function by `handler` (for example the host's own
/// nvnDeviceGetProcAddress, which hands out host thunks). Before the first Call.
void SetApiHandler(NvnApi api, ApiHandler handler);

/// THE hot path: one intercepted NVN call. Runs the per-call bookkeeping (shutdown gate, watchdog, counters) and the handler of `api`.
/// Not virtual, no allocation; `ctx` and `info` are only used during the call.
void Call(NvnApi api, CallContext& ctx, const CallInfo& info);
/// A call of a function the guest resolved that is not in the catalogue: counted, logged, returns 0.
void CallUncataloged(std::string_view name, CallContext& ctx, const CallInfo& info);

/// Guest-memory writes that did not go through the guest's own stores (HLE file reads into pools, kernel copies): the texture
/// write tracker protects the guest's own mapping and cannot see these. Cheap, any thread, must not block.
void OnHostWrite(std::uint64_t vaddr, std::uint64_t size) noexcept;
enum class RemapKind { Unmapped, MappedReadWrite, MappedOther };
/// The host changed the mapping of [vaddr, vaddr + size); `backing_host_addr` is the new host address of the first byte (0 when unmapped).
void OnRemap(std::uint64_t vaddr, std::uint64_t size, RemapKind kind, std::uint64_t backing_host_addr) noexcept;

/// Push variant of Host::DisplayRefreshHz(): the refresh rate (Hz) of the display the window is on, 0 = unknown.
void SetDisplayRefreshHint(double hz);

/// First half of the shutdown: from now on every Call returns 0 without touching Vulkan, blocked waits return, the watchdog stops.
void BeginShutdown();
/// Second half: destroys every NVN object, the swapchain/surface and the Vulkan instance, writes the final report. Idempotent.
void Shutdown();

struct Counters {
    std::uint64_t calls;            ///< intercepted calls since Initialize
    std::uint64_t presents;
    std::uint64_t not_implemented;  ///< calls that hit a path the layer does not implement (logged once each)
    std::uint64_t uncataloged;
};
[[nodiscard]] Counters GetCounters();

/// Full text report (call counts in order of first call, present path, guest-core time, draw path statistics, ...).
[[nodiscard]] std::string BuildReport(const char* title);
/// Short summary for a bug report (GPU, problem counters, translation failures, most frequent error categories).
[[nodiscard]] std::string BuildSummary(const char* title);
/// Rewrites the report and summary files now (the host calls it when the guest aborts, before the watchdog dump).
void WriteReports(const char* title);
/// A stall-style diagnosis (threads, waits, Vulkan state) written to the log and the watchdog directory.
void DumpDiagnosis(const char* reason);
/// Append one line to the call trace file (NVNVK_NATIVE_TRACE_CALLS) when it is active.
void TraceWrite(const std::string& line);

/// Synthetic pacing test: presents a moving pattern at 60 fps through the same swapchain/pacing/present code as a game (no guest)
/// under every pacing policy the display allows, writes pacing-test-<policy>.csv + pacing-test-report.txt into `directory` and prints
/// the report. Blocking (run it on a thread while the host pumps the window events). 0 = ran, 1 = could not run, 2 = no window.
int RunPacingTest(const Config& config, Host& host, const std::string& directory, double seconds_per_policy,
                  const std::atomic<bool>& stop);

} // namespace NvnVk
