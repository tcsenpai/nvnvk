<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Hosting nvnvk: how to write a host

nvnvk implements the NVN API on Vulkan. It does **not** run a Switch program and it does not intercept anything: a *host* does that, and
hands every intercepted NVN call to the library. This page is the guide for writing a host: a minimal example against the real headers, the
thread contract, what a hook layer has to provide, the CMake integration, and a checklist for bringing up another game.

Everything below is read from the public headers in `include/nvnvk/` (`nvnvk.h`, `host.h`, `config.h`, `call_context.h`, `catalog.h`,
`guest_memory.h`, `timeline.h`, `log.h`, `types.h`, `diag/*`). The reference host is nvn-native, an Eden fork with a JIT hook layer; its glue is
`nvn-native: src/video_core/nvn_glue/nvn_native.cpp`. Game-specific data (verified hook sites, patches) is not part of that host either: it
comes from game packs in per-game repositories built on nvn-native, for example za-nvn. How a host starts and stops the library is in [architecture.md](architecture.md#6-start-up-and-shutdown).

Labels: **[header]** = stated by the public headers; **[code]** = read from the library or the reference host source; **[inferred]** = derived
from either, not run.

Contents: [1. The boundary](#1-the-boundary) · [2. A minimal host](#2-a-minimal-host) · [3. What a hook layer must provide](#3-what-a-hook-layer-must-provide) ·
[4. CMake integration](#4-cmake-integration) · [5. Checklist for a new game](#5-checklist-for-a-new-game)

## 1. The boundary

| Direction | What crosses | Cost |
|---|---|---|
| host to library, per NVN call | `NvnVk::Call(api, CallContext&, CallInfo)`; one non-virtual function, then a function-pointer slot | about 1 ns of boundary overhead per call, 10 000 calls per frame in the measured title **[measured]** |
| library to host, per NVN call | `CallContext` virtuals (`Arg`, `FArg`, `GuestPtr`, `SetReturn`, `SetFReturn`): they read and write the guest register file | trivial: they are on the hot path, keep them trivial **[header]** |
| library to host, per frame or rarely | `Host` virtuals: window, layout, refresh rate, present policy, frame limiter, frame displayed, log, pause state, guest description | never once per NVN call **[header]** |
| host to library, rarely | `Initialize`, `SetApiHandler`, `OnHostWrite`, `OnRemap`, `SetDisplayRefreshHint`, `BeginShutdown`, `Shutdown`, report functions | - |

The library includes no header of the host. It sees guest memory only through `GuestMemory`, the window only through `WindowInfo`, and the
host's settings only through `Config`.

## 2. A minimal host

This host runs headless over a flat arena. It passes a syntax check against the real headers (`g++ -std=c++20 -fsyntax-only -Wall -Wextra -Iinclude host.cpp`; the
Vulkan headers must be installed); it was **not linked or run**. It does not intercept a program: `OnGuestCall` is what a thunk of a real hook layer runs.

```cpp
#include <sys/mman.h>
#include <cstdio>
#include <optional>
#include <string>
#include <unordered_map>
#include "nvnvk/nvnvk.h"

class Arena final : public NvnVk::GuestMemory {        // the guest address space: one anonymous mapping, guest address = offset
public:
    static constexpr std::size_t kSize = std::size_t{1} << 32;
    Arena() : base_(static_cast<NvnVk::u8*>(mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0))) {}
    NvnVk::u8* HostPtr(NvnVk::u64 addr, std::size_t len) override { return addr <= kSize && len <= kSize - addr ? base_ + addr : nullptr; }
private:
    NvnVk::u8* base_;
};

class MyHost final : public NvnVk::Host {              // everything but Memory() and Log() has a default: no window = headless
public:
    NvnVk::GuestMemory& Memory() override { return arena; }
    void Log(NvnVk::LogLevel level, const char* line) override { std::fprintf(stderr, "[nvnvk %d] %s\n", static_cast<int>(level), line); }
    Arena arena;
};

struct Regs { std::uint64_t x[32]; float d[8]; };      // the guest register file at the call (AAPCS64: x0-x7, d0-d7, lr = x30)

class RegContext final : public NvnVk::CallContext {   // what the hook layer implements, per intercepted call
public:
    RegContext(Regs& regs, Arena& memory) : r(regs), m(memory) {}
    std::uint64_t Arg(int i) const override { return r.x[i]; }
    float FArg(int i) const override { return r.d[i]; }
    std::uint8_t* GuestPtr(std::uint64_t addr, std::size_t len) override { return m.HostPtr(addr, len); }
    void SetReturn(std::uint64_t v) override { r.x[0] = v; }
    void SetFReturn(float v) override { r.d[0] = v; }
private:
    Regs& r;
    Arena& m;
};

void OnGuestCall(MyHost& host, const std::string& name, Regs& regs, std::uint32_t core) {   // run by the thunk of `name`
    static std::unordered_map<std::string, std::optional<NvnVk::NvnApi>> apis;               // fill under a lock in real code
    const auto it = apis.try_emplace(name, NvnVk::FindApi(name)).first;
    RegContext ctx{regs, host.arena};
    const NvnVk::CallInfo info{core, regs.x[30], regs.x};     // x must be the LIVE registers: x0 is read again as the return value
    if (it->second) NvnVk::Call(*it->second, ctx, info);
    else NvnVk::CallUncataloged(name, ctx, info);
}

int main() {
    MyHost host;
    if (!NvnVk::Initialize(NvnVk::Config{}, host)) return 1;     // once, before the first call
    Regs regs{};
    OnGuestCall(host, "nvnDeviceGetProcAddress", regs, 0);
    NvnVk::BeginShutdown();                                        // ... stop the guest here ...
    NvnVk::Shutdown();                                             // ... then this, while the window is still alive
}
```

What is missing for a real host: a window (`GetWindowInfo`), an interceptor that produces the thunks (section 3), a guest memory that is
host-contiguous for every pool (see 3.3), and the observer that calls `OnHostWrite` / `OnRemap` (3.5).

## 3. What a hook layer must provide

### 3.1 Thunks and the loader

The guest does not link to NVN functions. It imports one loader, `nvnBootstrapLoader`, fetches `nvnDeviceGetProcAddress` through it and asks
for every other function by name. A hook layer therefore has to:

1. intercept the guest's call of `nvnBootstrapLoader` (in nvn-native: a patched import stub that runs a host call; Dynarmic has no external
   dispatcher, so the hook is an `svc` in guest code) and return a **thunk** for the requested name: a guest address that, when called, runs
   the host function for that name;
2. make `nvnDeviceGetProcAddress` a thunk too, and **replace its handler** with `NvnVk::SetApiHandler(NvnApi::nvnDeviceGetProcAddress, handler)`
   so that it resolves the name argument to another thunk. The library registers a default (stub) handler for every name, including this one
   and `nvnBootstrapLoader`, which just returns 0 **[code]**. `SetApiHandler` must run before the first `Call`;
3. resolve names with `NvnVk::FindApi(name)` once per name (`std::optional<NvnApi>`), then run `NvnVk::Call(api, ctx, info)` per call. A
   name that is not in the catalogue gets a thunk that runs `NvnVk::CallUncataloged(name, ctx, info)`: it is counted, logged once and
   returns 0.

In nvn-native this is `HandleBootstrap`, `GetProcAddressHandler`, `GetOrCreateThunk` and `HandleCall` in `nvn_native.cpp`; verifying that a hook
armed at the right guest instruction is the job of the host's *game profile* code (`game_profile*`, fed by the game pack), not of the library.

### 3.2 Reading arguments: AAPCS64 through `CallContext` and `CallInfo`

`CallContext` is a view of the guest registers of one call **[header]**:

- `Arg(i)` is `x<i>`, `i` in [0, 8): the object pointer of a method is `Arg(0)`. `FArg(i)` is the low 32 bits of `d<i>` as a float, `i` in
  [0, 8); floats are numbered separately from integers, exactly as AAPCS64 numbers them.
- No known NVN function takes more than 8 integer plus 8 float arguments, so there are **no stack arguments**, and none returns a struct
  through `x8`; the two 8-byte handle structs come back in `x0` **[header]**.
- `SetReturn(v)` writes `x0` (zero-extended as needed); `SetFReturn(f)` writes the low 32 bits of `d0` and zeroes the rest of the register.
- `GuestPtr(addr, len)` is a host pointer into guest memory or `nullptr`; `ReadCString` has a default built on it.
- The catalogue (`GetCatalog()`, `ArgKind`, `ObjectKind`) tells how each argument is classified (`BOOL` low byte, `INT32`/`UINT32`/`ENUM` low 32
  bits, pointers as guest addresses); the library already decodes them, a host needs the catalogue only for its own tracing.

`CallInfo{core_index, lr, args}`: `core_index` is the guest core (thread) the call runs on and must be below 8 (per-core statistics); `lr` is
the guest link register (diagnostics only); `args` points at the **live** integer registers `x0..x7` (at least 8 entries). The library reads
them before the call (diagnostics) and `x0` again afterwards as the return value, so it must be the same storage `SetReturn` writes.

### 3.3 Guest memory with host-contiguous `HostPtr`

`GuestMemory::HostPtr(addr, len)` returns a host pointer for `[addr, addr + len)` if the whole range is mapped **and host-contiguous**, else
`nullptr`. The pointer must stay valid, and keep denoting the same physical backing, for as long as the guest range stays mapped: **memory
pools are imported into Vulkan** (`VK_EXT_external_memory_host`), zero copy. Consequences **[header/code]**:

- the pointer and size of a pool must be multiples of the device's `minImportedHostPointerAlignment` (4096 on the tested GPU); otherwise the
  pool is mirrored (device-local buffer plus a host staging copy: correct but slower), see [nvn-layer.md](nvn-layer.md#63-optional-extensions-and-features-what-happens-without-them);
- an emulator whose guest-contiguous ranges are not host-contiguous in its page table needs a second answer: nvn-native falls back to its fastmem
  arena (guest address `v` at `arena + v`, contiguous by construction), which is also the mapping the write tracker protects;
- optional overrides: `GetWatchWords` (a page-granular write-barrier word of the host's page table; default unsupported), `BackingRuns`
  (runs of the physical backing, so that two guest ranges that alias the same memory are detected; default unknown, which disables alias
  detection), `FindPlatformBuffer` (below) and `Describe` (one line for the run report).

**Platform buffers (Android).** Where the device cannot import host pointers (Adreno: no `VK_EXT_external_memory_host`), the host can
make its guest memory out of AHardwareBuffers and answer `FindPlatformBuffer(addr, len, out)`: `Found` with the `AHardwareBuffer*`, the
range's byte offset in it and the buffer's size when the whole range lies in one buffer at consecutive offsets; `Split` when it has such
buffers but the range is not inside one (the pool is then mirrored, with a warning); `Unavailable` (the default) when it has none. The
buffer must be the very memory the range's `HostPtr` maps, for as long as the range stays mapped. The layer imports each buffer once and
binds pools inside it at their offsets ([nvn-layer.md](nvn-layer.md#96-memory-pools)). nvn-native does this on Android: its backing
memory is a run of 1 GiB BLOB AHardwareBuffers whose dma-bufs it maps wherever it mapped its memfd (`src/common/host_memory.cpp`,
switches `EDEN_NVN_AHB`, `EDEN_NVN_AHB_BLOCK_MIB`).

### 3.4 The window and the other `Host` callbacks

Required: `Memory()` and `Log(level, line)` (any thread). Everything else has a default **[header]**:

| Callback | Default | When to override |
|---|---|---|
| `GetWindowInfo(WindowInfo&)` | false: headless, nothing is presented | to present: type (`X11`, `Wayland`, `Windows`, `Android`), display connection, render surface (`ANativeWindow*` on Android, `VK_KHR_android_surface`; report `Android` even while the app has no surface, with a null render surface: the instance gets the right extensions, surface creation fails cleanly and is retried at the next present; on Android the swapchain uses the identity pre-transform and the compositor rotates the picture to the panel) |
| `CreateSurface(instance, get_instance_proc_addr, guest_native_window)` | creates the surface from `GetWindowInfo()` | a toolkit that owns surface creation; the library owns (destroys) the returned surface |
| `GetWindowLayout(WindowLayout&)` | false: the image is stretched over the swapchain | letterboxing inside a larger render area |
| `DisplayRefreshHz()` | 0: unknown, measured from FIFO back-pressure (less reliable) | when the windowing system knows it; a host that learns it asynchronously calls `NvnVk::SetDisplayRefreshHint(hz)` instead |
| `GetPresentPolicy()` | `Game`: from the game's present interval | `Fifo`, `FifoRelaxed`, `Mailbox`, `Immediate`, `Unlimited`; re-queried at every present |
| `FrameLimitActive()` | true | false = do not pace to the game's present interval (turbo) |
| `OnFrameDisplayed()` | nothing | called on the presenting thread after every game present |
| `IsPaused()` | false | while true, a missing present is not a stall (the watchdog is quiet) |
| `DescribeGuest()` | empty | text for the "guest threads" section of a stall dump |
| `CurrentGuestThreadId()` | 0 | the id of the guest thread on the calling core: the call timeline, and the recognition of repeated calls of a guest-kernel wait (section 3.8); 0 disables that |
| `HostWriteBlock(addr, src, len)` | false | write guest memory through the host's *own* write path, for the write-tracking self test |
| `DeferGuestSleep(ns)` / `DeferGuestRetry(ns)` | false: unsupported | sleep the calling guest thread in the host's kernel after the current call (section 3.8) |
| `CreateNvRmMemHandle(address, size)` / `FreeNvRmMemHandle(handle)` | 0: none | a platform memory handle for a pool, for media libraries (section 3.9) |

`Config` (plain data, copied by `Initialize`): `cache_dir`, `preferred_device_index` / `preferred_device_name`, `enable_validation`,
`report_path`, `summary_path`, `allow_env_overrides`, `nvn_sdk_version` (the game's NVN SDK version, e.g. `"16.2.0"`, read by the host from
the guest's nnSdk; decides where builder state lives). See [dev-switches.md](dev-switches.md#config-fields).

### 3.5 Guest writes the library cannot see: `OnHostWrite` and `OnRemap`

The texture **write tracker** protects the guest's own mapping (`mprotect` plus `SIGSEGV`), so it sees the guest's stores. It does **not** see
writes the host performs on the guest's behalf through another mapping: HLE file reads into a pool, kernel copies, service calls. The host
must push them **[header]**:

- `NvnVk::OnHostWrite(vaddr, size)` after the data landed: cheap, any thread, must not block;
- `NvnVk::OnRemap(vaddr, size, kind, backing_host_addr)` when a guest range is mapped, unmapped or changes permissions (`RemapKind::Unmapped`,
  `MappedReadWrite`, `MappedOther`); `backing_host_addr` is the new host address of the first byte, 0 when unmapped.

In nvn-native a `Core::Memory::HostMemoryObserver` adapter forwards both. Without it, textures that the game loads through HLE reads show stale
content. The library's `SIGSEGV` handler is installed when the first memory range is tracked (not at `Initialize`) and chains faults it
does not own to the handler that was installed before it **[code: texture/write_tracker.cpp]**: create the JIT (and its handler) before the first NVN pool is created.

### 3.6 Thread contract

**[header]** `Initialize` once, before the first `Call`; it returns false when called twice. `Call` from any guest core thread, concurrently.
`OnHostWrite` and `OnRemap` from any thread and never blocking. `Host` callbacks are invoked from library threads (the replay, present and
watchdog threads) and from guest core threads (`Memory()`), so every virtual must be **thread-safe**. `BeginShutdown` from any thread.
`Shutdown` once, from the thread that stops the system.

### 3.7 Shutdown order

```
NvnVk::BeginShutdown();   // from now on every Call returns 0 without touching Vulkan; blocked waits return; the watchdog stops
/* stop the guest threads and the memory observer */
NvnVk::Shutdown();        // waits for the device, destroys every NVN object, then swapchain, surface, instance; writes the final report
```

`Shutdown` must run while the window (and whatever `CreateSurface` used) is still alive. It is idempotent. A guest thread blocked inside an
NVN call must not keep the host from stopping the guest: that is what `BeginShutdown` is for.

### 3.8 Guest scheduling: `DeferGuestSleep` and `DeferGuestRetry`

`Call` runs on the host thread of the emulated core that made the call. A wait inside `Call` therefore holds the **whole emulated core**: no
other guest thread of that core runs until it returns, while the real driver would block only the calling thread in a kernel wait. The
library has two such waits, the acquire frame pacing and `nvnSyncWait`. A host whose kernel can put a guest thread to sleep implements
**[header]**:

- `DeferGuestSleep(ns)`: after the current call returns to the guest, the calling guest thread sleeps `ns` nanoseconds in the host's
  kernel; the guest then sees the call return (with its result). Several requests in one call add up.
- `DeferGuestRetry(ns)`: the same sleep, then the guest calls the **same function again with the same arguments** (the current call's
  result is discarded). The library recognises the repeated call by `CurrentGuestThreadId()` plus the arguments, so the host must also
  implement that.

Both are only called from a guest core thread inside `Call`; returning false means "unsupported" and the library waits on the calling host
thread instead (the behaviour before nvnvk 0.4.0, also selected by `NVNVK_GUEST_SLEEP=0`). nvn-native implements them with two pieces of
guest code in its hook trampoline page (`svcSleepThread`, then a return to the caller or a branch back to the NVN thunk), selected after
`Call` returns. The library decides per wait whether to ask: pacing waits up to one 60 Hz period and all waits of a guest thread that
keeps resuming late from its sleeps stay on the host (`GuestWait::Policy`). Why it matters, with measurements:
[nvn-layer.md](nvn-layer.md#99-blocking-waits-and-the-guest-scheduler).

### 3.9 Media interop: `CreateNvRmMemHandle`

`nvnTextureGetNvRmSurfaceNVX` gives the guest's media library the platform description of a texture, including a platform memory handle
of its pool (on the console an nvmap handle). `CreateNvRmMemHandle(address, size)` must return such a handle for guest memory
`[address, address + size)`, valid for the guest's own memory-handle services and engines (video decoder, image converter); 0 = none (the
surface then carries handle 0). The library asks once per pool and calls `FreeNvRmMemHandle` in `nvnMemoryPoolFinalize`, before the guest frees
the storage. The engines write frames into that memory behind the guest's back: the host must report those writes with `OnHostWrite`
(section 3.5) after they land. See [nvn-layer.md](nvn-layer.md#98-vendor-interop-nvx-media-libraries).

### 3.10 Other entry points

`GetCounters()` (calls, presents, not-implemented, uncataloged), `BuildReport(title)` / `BuildSummary(title)` (text), `WriteReports(title)`
(rewrite the report files now; a host calls it when the guest aborts), `DumpDiagnosis(reason)` (a stall-style diagnosis into the log and the
watchdog directory), `TraceWrite(line)` (append to the call trace) and `RunPacingTest(config, host, directory, seconds_per_policy, stop)` (a
synthetic presentation test with no guest: blocking, run it on a thread while the host pumps window events).

## 4. CMake integration

nvnvk is a CMake project (`CMakeLists.txt` at its root; [building.md](building.md) has the standalone build, the offline cache layout, the
tests and how to update the vendored recompiler). Its targets are `nvnvk` (static, alias `nvnvk::nvnvk`) and `nvnvk_diag` (alias
`nvnvk::diag`). As a subdirectory of a host the usual settings are:

```cmake
# host CMakeLists.txt: after the host's own externals (the shader recompiler target must exist by the end of configure)
set(NVNVK_SHADER_RECOMPILER_PROVIDER host CACHE STRING "" FORCE)    # the ONE copy of the recompiler is the host's
set(NVNVK_VMA_IMPLEMENTATION OFF CACHE BOOL "" FORCE)               # the host program already defines VMA_IMPLEMENTATION once
set(NVNVK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/nvnvk)                                  # wherever the host keeps it (submodule, copy, FetchContent)
target_link_libraries(host_glue PUBLIC nvnvk::nvnvk)
```

Options **[code]** (all of them, with their defaults standalone and as a subdirectory, are in [building.md](building.md#3-cmake-options)):

| Option | Default | Meaning |
|---|---|---|
| `NVNVK_SHADER_RECOMPILER_PROVIDER` | `vendored` standalone, `host` as a subdirectory | `vendored`: build the byte-exact Eden snapshot in `third_party/eden-shader-recompiler`; `host`: link the parent's target |
| `NVNVK_RECOMPILER_TARGET` | `shader_recompiler` | name of the host's recompiler target (provider `host`) |
| `NVNVK_FETCH_DEPS` | ON standalone, OFF as a subdirectory | fetch the pinned third-party sources; OFF = the parent's targets and system packages |
| `NVNVK_VMA_IMPLEMENTATION` | ON when top-level, else OFF | compile the VulkanMemoryAllocator implementation unit (`nvn_vk_vma.cpp`) into the library |
| `NVNVK_BUILD_TESTS` | ON when top-level, else OFF | the Catch2 tests; a host may add `tests/` itself, as nvn-native does from its own `src/tests/CMakeLists.txt` |
| `NVNVK_BUILD_BENCHMARKS` | OFF | micro-benchmarks |
| `NVNVK_DIAG_ONLY` | OFF | define only `nvnvk_diag` |

Rules that must hold **[code, inferred where noted]**:

1. **The recompiler exists once per program.** With provider `host`, `nvnvk` links the target named `NVNVK_RECOMPILER_TARGET`, built from
   yuzu/Eden's `src/shader_recompiler`; CMake checks at the end of the configure step that it exists and stops with a message if not. The
   library builds against the recompiler's headers (`shader_recompiler/profile.h`, `runtime_info.h`, ...) as the host builds them, so a
   recompiler update that changes `Profile`, `HostTranslateInfo` or `RuntimeInfo` shows up as a failed `static_assert` in
   `program/shader_translator_adapter.cpp` (the canary, see [building.md](building.md#7-updating-the-vendored-recompiler)). A host without
   a recompiler of its own uses the default provider, `vendored`, which builds the snapshot in `third_party/eden-shader-recompiler`.
2. **`vendored` refuses to run inside an Eden program.** `NvnvkVendoredRecompiler.cmake` stops with a message when a target named `common` or
   `shader_recompiler` already exists, because two copies of `Shader::` in one program violate the one-definition rule and the stand-in
   headers would shadow the program's own `common/*.h`. Use `host` there.
3. **Compat headers are never on the include path in host mode.** `src/compat/shim/common/*.h` stand in for four of the emulator's `common/`
   headers for the vendored recompiler only ([src/compat/README.md](../src/compat/README.md)). The library's own sources include only `nvnvk/...`
   (public) and prefix-less private headers, never `common/`, `core/` or `video_core/`.
4. **VMA is implemented exactly once per process.** Either the host defines `VMA_IMPLEMENTATION` in one translation unit and sets
   `NVNVK_VMA_IMPLEMENTATION=OFF`, or the library provides it and the host does not. Two definitions fail at link time; none fails with
   unresolved `vma*` symbols. The library includes `vk_mem_alloc.h` with `VMA_STATIC_VULKAN_FUNCTIONS 0` and `VMA_DYNAMIC_VULKAN_FUNCTIONS 1`
   (`nvn_vk_vma.cpp`); a host that defines the implementation itself needs the same settings **[code]**.
5. **Dependencies**: C++20, Threads, `Vulkan::Headers`, VulkanMemoryAllocator (target `GPUOpen::VulkanMemoryAllocator`), `fmt::fmt`; each is
   taken from the parent's target when it exists and found as a system package otherwise (with `NVNVK_FETCH_DEPS=ON` they are fetched).
   Catch2 3 for the tests; Boost headers for the vendored recompiler. The Vulkan loader is **not linked**: the library calls Vulkan through
   its own command table (`src/nvn_vk_dispatch.h`, compiled with `VK_NO_PROTOTYPES`), loaded from `Config::vulkan_get_instance_proc_addr`
   when the host has its own driver (Android with a custom driver), else from `libvulkan` opened at run time. One driver per process.
6. **Warnings**: the library is written against plain `-Wall -Wextra`; it adds `-Wno-conversion -Wno-shadow` to its own sources, so a host's
   `-Werror=conversion` does not apply to it.
7. **No shared build, no forced PIC**: the library is C++ with no ABI promise; build it static and with the same compiler and standard
   library as the host. Position-independent code is *not* forced because `-fPIC` measurably slows the replay and call paths; a host that
   links the library into a shared object sets `CMAKE_POSITION_INDEPENDENT_CODE=ON` before `add_subdirectory`.

**Environment variables.** The library reads `NVNVK_*` developer switches ([dev-switches.md](dev-switches.md)). Earlier versions read
`EDEN_NVN_*` and `EDEN_HITCH*` names; they are gone. A host whose users or scripts still use the old names has to map them (`EDEN_NVN_<X>`
to `NVNVK_<X>`, `EDEN_HITCH[_MS]` to `NVNVK_HITCH[_MS]`) before `Initialize`; the launcher of nvn-native sets the `NVNVK_*` names directly.

## 5. Checklist for a new game

Nothing in nvnvk changes to host another title: the library is written against the NVN API, not against one game. What changes is the host's
interceptor and its per-game knowledge. What is known: **two titles have been run; the first calls 251 of its 535 catalogued functions, the
rest are untested** (428 of the 538 catalogued names have an implementation, 87 are no-op stubs and 23 are loud skips, see [nvn-layer.md](nvn-layer.md#5-what-is-implemented-stubbed-and-not-implemented);
an implementation that was never called is still untested). A title with pre-rendered movies needs the host's media interop (section 3.9).

1. **Find and verify the loader hook.** Locate the guest's `nvnBootstrapLoader` import (it is an imported symbol, so it can be found
   generically) and verify the instruction words at the patch site *before* arming anything; a hook that fires on the wrong build can corrupt
   the guest. In nvn-native this is the game profile (`nvn-native: docs/dev/game-profiles.md`), which a game repository ships in its game pack (`nvn-native: docs/dev/game-packs.md`).
2. **Check the NVN build.** The catalogue is NVN 53.105 reconstructed from public headers; `nvnDeviceGetInteger` answers retail-Switch
   constants and API version 53.105. A game that links another NVN build may use other struct sizes: the library never reads or writes the
   body of an NVN object (all state is in host tables keyed by the guest address), and the canary mode (`NVNVK_CANARY=1`) reports guest writes
   into the bodies of structs ([nvn-layer.md](nvn-layer.md#4-memory-layout-of-guest-visible-structs)). Run with it.
3. **Run and read the report.** The report lists every function called in order of first call, the ones that hit a not-implemented path
   (the report section `not implemented (skipped)`: the 21 loud stubs and unsupported sub-features), calls to names that are not in the catalogue
   (`UNCATALOGED`), and the draw-path problem counters. `last_run_summary.txt` in the cache directory is the short form to attach to a bug
   report. Every function that is called for the first time by the new game is untested territory: expect to find bugs there.
4. **Validate.** Run under `NVNVK_VALIDATION=1` with synchronization validation, and with `NVNVK_TEX_AUDIT=1` and `NVNVK_DESC_VERIFY=1`
   (see [testing.md](testing.md#5-layer-self-checks-inside-the-layer-these-need-the-game)). Their results for the first title (0 errors, 0 stale
   textures) are a baseline, not a guarantee for another game.
5. **Pacing.** Check that the game's present interval and the host's present policy produce what you expect ([pacing.md](pacing.md)); the
   first seconds of boot are paced to a 30 fps grid by default (`NVNVK_BOOT_PACE_MS`), a measure that was needed for one title.
6. **Per-game behaviour stays out of the library.** Patches, hooks at game offsets, frame-rate options: none belongs in the library; with
   nvn-native they belong in the game's own repository (its game pack), not in the host either.

---

*Sources: include/nvnvk/{nvnvk,host,config,call_context,catalog,guest_memory,timeline}.h; CMakeLists.txt; cmake/NvnvkVendoredRecompiler.cmake; cmake/NvnvkDeps.cmake; src/compat/README.md; nvnvk.cpp (Initialize, Call, SetApiHandler); nvn-native: src/video_core/nvn_glue/nvn_native.cpp, nvn_hooks.h; nvn-native: src/core/arm/host_hooks/host_hooks.h (HostHookCall); nvn-native: src/yuzu_cmd/launcher/launcher.cpp, layer_env.cpp*
