<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Architecture: the whole picture

> This repository is the NVN layer library, but this page describes the whole system it runs in: the pieces that live in the host program (here: the reference host `nvn-native`, a generic Eden fork: JIT hook glue, launcher, game profiles and game packs) are described briefly and named as `nvn-native: <path>`; they are documented in the nvn-native tree (`docs/dev/`), not here. What is specific to one game (verified hook sites, a frame-rate patch) lives in a per-game repository built on nvn-native, for example za-nvn. The library never sees Eden's types: everything it needs comes through `NvnVk::Host`, see [hosting.md](hosting.md).

This page is the map for a new contributor. It explains what runs where, how an NVN call from the game becomes Vulkan work, which threads exist, what happens during one frame, and where each piece of code lives. Details are in the pages it links to.

Labels: **[measured]** = observed in a run described in the sources; **[inferred]** = derived from code or an argument, not observed; **[unverified]** = not checked at all. Every measured number comes from **one machine**: RTX 4060 Laptop GPU (NVIDIA driver 595.x), AMD Zen 5 CPU, Fedora 44. Benchmarks ran on a headless X server with the layer's "no present" benchmark mode (the frames are still rendered and submitted, but nothing is really presented), unless stated. Other GPUs are untested.

Contents: [1. The idea in one paragraph](#1-the-idea-in-one-paragraph) · [2. Diagram](#2-diagram) · [3. The layers, bottom to top](#3-the-layers-bottom-to-top) · [4. Threads](#4-threads) · [5. Life of a frame](#5-life-of-a-frame) · [6. Start-up and shutdown](#6-start-up-and-shutdown) · [7. Locks and ordering](#7-locks-and-ordering) · [8. What is Eden's and what is ours](#8-what-is-edens-and-what-is-ours) · [9. Where is the code](#9-where-is-the-code) · [10. Design decisions and their reasons](#10-design-decisions-and-their-reasons) · [11. Limits](#11-limits) · [12. Related pages](#12-related-pages)

## 1. The idea in one paragraph

The Switch game draws with **NVN**, Nintendo's own low-level graphics API. Eden normally emulates the Switch GPU at the level of the hardware command stream (Maxwell registers). For a game whose hook sites are verified (by its game profile, or by locating its `nvnBootstrapLoader` import) we go a level higher: Eden's **Dynarmic JIT** still runs the game's AArch64 code, but we **intercept the game's NVN calls** and implement them directly on **Vulkan** (dynamic rendering, shader objects, extended dynamic state 3, descriptor buffers). Eden's kernel, services, audio and input are used unchanged. Shaders are translated with Eden's own Maxwell shader recompiler (SASS to SPIR-V). The game keeps writing textures into memory pools with plain CPU stores; a **write tracker** notices those writes so that textures are re-uploaded (block-linear de-swizzled on the GPU, ASTC decoded on the GPU if the device cannot) only when the game changed them.

## 2. Diagram

```mermaid
flowchart TB
    subgraph EDEN["Eden core (nvn-native)"]
        K["HLE kernel, services, audio, input"]
        JIT["Dynarmic JIT<br/>guest AArch64 -> x86-64<br/>one Jit per emulated core"]
    end

    subgraph HOOK["Hook layer (nvn-native)"]
        SVC["svc-stub page + patched PLT stub<br/>(instruction-cache invalidated)"]
        HH["HostHooks registry<br/>Handle / Observe / thunks"]
        OBS["Host-memory observer<br/>OnHostWrite / OnRemap"]
    end

    subgraph NVN["NVN layer (nvnvk library)"]
        DSP["NvnDispatcher<br/>538 names, one handler each"]
        API["NvnVk::Api<br/>428 implemented, 87 stubs, 23 loud"]
        OBJ["Object model keyed by guest address<br/>device, queue, pools, buffers, textures,<br/>samplers, programs, command buffers, syncs"]
        REC["Command recording<br/>(guest threads, host vectors)"]
        RPL["Replay: SubmitSession + Executor<br/>(thread NvnSubmit)"]
        PRG["Program backend<br/>SASS -> SPIR-V -> shader objects"]
        TEX["Texture backing<br/>GOB de-swizzle (GPU), ASTC decode"]
        WT["Write tracker<br/>mprotect + SIGSEGV, host-write hook"]
        XFB["Transform feedback"]
        WIN["Window / present / pacing"]
        DIAG["Watchdog, problems log, canary, telemetry"]
    end

    VK["Vulkan 1.3 driver<br/>(imported pool memory, timeline semaphore, swapchain)"]
    SR["Eden shader_recompiler<br/>(unmodified)"]

    JIT -- "guest calls an NVN thunk" --> SVC --> HH --> DSP --> API
    API --> OBJ
    API --> REC --> RPL
    RPL --> PRG --> SR
    RPL --> TEX --> WT
    RPL --> XFB
    RPL --> VK
    WIN --> VK
    K -- "HLE / kernel writes guest memory" --> OBS --> WT
    JIT -- "guest stores (fastmem arena)" --> WT
    DIAG -.-> API
    DIAG -.-> RPL
```

Plain-text version (the same thing):

```
 game (AArch64)  --runs on-->  Dynarmic JIT (one Jit per emulated core: CPUCore_0..3)
      |  calls an NVN function pointer = a "thunk": a guest address that holds `svc #0x1xxx`
      v
 host-call SVC  -->  HostHooks::RunSvc  -->  NvnVk::Call(api, ctx, info)       (host: nvn-native core/arm + video_core/nvn_glue; library: this repository)
      v
 NvnVk::Api::nvnXxx(...)      objects keyed by GUEST ADDRESS (ObjectTable / StructTable)
      |  nvnCommandBuffer*: append a Command to a host vector      (on the guest thread, no Vulkan)
      |  nvnQueueSubmitCommands: enqueue a replay job              (FIFO)
      v
 thread "NvnSubmit":  SubmitSession + Executor
      |  per draw: resolve shader variant (program backend)  -> Eden shader_recompiler (SASS -> SPIR-V) -> VkShaderEXT
      |            bring sampled textures up to date (texture backing: write-tracker poll, GPU de-swizzle / ASTC decode)
      |            dynamic rendering, extended dynamic state 3, descriptor buffers, vkCmdDraw*
      |  vkQueueSubmit2 -> signals the next value of ONE timeline semaphore
      |  present job: blit the game's display texture into the swapchain image, pace, vkQueuePresentKHR
      v
 Vulkan driver / GPU                                      guest stores into pools are caught by the write tracker
                                                          (mprotect + SIGSEGV on the fastmem arena; HLE writes via the host-memory observer)
```

*Sources: nvn-native: src/video_core/nvn_glue/nvn_native.cpp (header comment, InstallNative); nvn-native: src/core/arm/host_hooks/host_hooks.h; nvnvk.cpp (Call); src/nvn_vk_executor.h; src/api/nvn_vk_api_device.cpp (nvnQueueSubmitCommands); counts from [nvn-layer.md](nvn-layer.md#5-what-is-implemented-stubbed-and-not-implemented)*

## 3. The layers, bottom to top

### 3.1 Eden core and the Dynarmic JIT

Eden provides the emulated Switch: the HLE kernel and services, audio, input, and the **Dynarmic** JIT that translates guest AArch64 basic blocks to x86-64. Guest threads run on **fibers**; four emulated cores exist, each with its own host thread (`CPUCore_0..3`) and its own `Jit` and code cache. In native mode Eden's own Maxwell GPU renderer stays alive but headless (it does not own a surface or swapchain); the layer owns the window's presentation.

We changed Dynarmic in two ways that matter for performance (TSO-aware atomics and cache-line-padded exclusive monitors); see nvn-native: `docs/dev/jit-hooks.md`.

### 3.2 The hook layer (`nvn-native`)

Dynarmic has no external dispatcher, so hooks must look like guest code. We map a few guest pages holding `svc #imm` words (the **stub page**) before the first guest instruction runs, and overwrite the first instruction of the guest's `nvnBootstrapLoader` import stub with an `svc`. Every cache of translated code is invalidated for the patched words. A host call runs inside the JIT callback with the guest registers copied in and out; it costs about 0.16 µs of envelope per call **[measured]**. Details, pitfalls, and the *verified-before-armed* policy: nvn-native: `docs/dev/jit-hooks.md`. Which sites are hooked, and for which game build, is data in a **game profile** (compiled in from the **game pack** of a game repository, or read from a user profile file): nvn-native: `docs/dev/game-profiles.md` and `docs/dev/game-packs.md`.

### 3.3 The NVN call entry and the API table (`nvnvk`)

The game gets a **thunk** per NVN function name (the host makes them). Calling a thunk ends in `NvnVk::Call(api, ctx, info)`: the per-call bookkeeping (shutdown gate, watchdog, counters), then the handler of that name, registered from generated code (`nvn_vk_register.inc`), which calls `NvnVk::Api::nvnXxx(...)`. The set of 538 names comes from a generated catalogue (`include/nvnvk/catalog.h`). Of them 428 are implemented, 87 are stubs (debug labels, hardware cache hints, ...), and 23 are loud "not implemented" stubs that log once and return 0. See [nvn-layer.md](nvn-layer.md). A handler runs on the host thread of the emulated core that called it, so a long wait inside a handler would hold that whole core: the layer's blocking waits sleep the guest thread in the host's emulated kernel instead when the host supports it ([nvn-layer.md](nvn-layer.md#99-blocking-waits-and-the-guest-scheduler)).

### 3.4 The object model

NVN objects are opaque structs in guest memory. The layer keeps **host objects in tables keyed by the guest address** and never reads or writes the guest struct bodies (the game's NVN structs are smaller than the reconstructed headers say, and an early version that wrote header-sized data aborted the game). Runtime objects (device, queue, memory pool, buffer, texture, sampler, texture pool, sampler pool, program, sync, event, window, command buffer) are `shared_ptr`s in `ObjectTable<T>`; value objects (builders, state objects, texture views) are host copies in `StructTable<T>`. There is exactly one device. `NVNbufferAddress` is the Vulkan device address. See [nvn-layer.md](nvn-layer.md#3-the-object-model).

### 3.5 Recording, replay and the executor

`nvnCommandBuffer*` calls only **append** high-level `Command` records (a `std::variant` of 28 kinds) to a vector, on the guest thread that records; no Vulkan, no global lock. `nvnCommandBufferEndRecording` returns a handle to an immutable `CommandList`.

`nvnQueueSubmitCommands` hands the lists to the **replay**: a `SubmitSession` (which holds `Context::submit_mutex`) and an `Executor` replay them onto one `VkCommandBuffer` and call `vkQueueSubmit2`. With **async submit** (`NVNVK_ASYNC_SUBMIT=1`, which the launcher turns on; the code default is off) the replay runs on a dedicated FIFO thread, `NvnSubmit`, while the guest keeps running game code. Fences, presents and idle waits all go through the same FIFO so they observe submissions in order. The executor uses:

- **dynamic rendering** (no `VkRenderPass`); a pass begins lazily and identical `SetRenderTargets` keep it;
- **shader objects** (`vkCmdBindShadersEXT`), not pipelines;
- **extended dynamic state 3** for blend, polygon, sample and logic-op state, with a shadow copy so unchanged state is not re-emitted (96 % of the state groups were skipped in an early measurement **[measured]**);
- **descriptor buffers** (one universal per-stage set layout, written into a ring);
- hazard-driven pipeline barriers, and in-pass occlusion and timestamp queries.

GPU state persists across submissions, like the real GPU. See [nvn-layer.md](nvn-layer.md#9-nvn-semantics-worth-knowing).

### 3.6 Programs: shader translation

`nvnProgramSetShaders[Ext]` reads the control and data sections of the game's shader blobs from guest memory, hashes them, and registers them with the **ShaderManager**. Worker threads translate a blob with **Eden's `shader_recompiler`** (used unmodified) through our `NvnEnvironment`, create a `VkShaderEXT`, and store the driver's binary in an on-disk cache. At draw time `ResolveProgram` picks the variant for the current state, waiting if it is not ready. See [shader-translation.md](shader-translation.md).

### 3.7 Textures: backing, tracking, decoding

A `Texture` owns a dedicated `VkImage`; it does not alias pool storage. The game writes block-linear texels into pools with plain stores. The **texture backing** decides at the first sampled use, and again whenever the write tracker says pages changed, to **de-swizzle the dirty pages on the GPU** (compute shaders; a CPU path with AVX2 exists as well) and, when the device lacks native ASTC, to **decode ASTC on the GPU** into RGBA8. The layout rules (GOB = 64 B x 8 rows, tile heights, alignments) are written from public facts about the Maxwell format. See [texture-backing.md](texture-backing.md).

### 3.8 The write tracker

Tracked pages are kept `PROT_READ` on the fastmem arena. The first guest store faults; the `SIGSEGV` handler marks the page dirty, makes it writable and lets the store retry; `Poll` re-arms. Eden's own writes (HLE file reads, kernel copies, hooks) go through a different mapping and never fault, so `Core::Memory` reports them to a **host-memory observer**, which forwards them to the tracker as "dirty", and reports map/unmap/protect changes as "remap". "Hot" pages that fault several times per frame are demoted to content-hash validation. Details: [texture-backing.md](texture-backing.md) and nvn-native: `docs/dev/jit-hooks.md`.

### 3.9 Transform feedback

The game uses stream-out (a vertex shader writes its outputs to buffers, and compute shaders and indirect draws consume them). It maps to `VK_EXT_transform_feedback`: the stream-out layout is parsed from the program control section, turned into `Xfb*` decorations by the translator, captures start at the first draw of a stream-out program and can span passes and submissions, and the counter is written straight into the game's counter buffer. See [nvn-layer.md](nvn-layer.md#97-textures-window-and-present-transform-feedback-short) and [shader-translation.md](shader-translation.md).

### 3.10 Presentation, pacing and the window

The game creates its display textures itself. A present **blits** the game's texture into the acquired swapchain image (crop, scale, letterbox) and presents it. Pacing keeps the game's frame interval: a 60 Hz-based time grid with catch-up debt of at most two frames, and optional policies for displays whose refresh is not a multiple of 60 Hz. See [pacing.md](pacing.md).

### 3.11 Watchdog and diagnostics

A stall watchdog (on by default) writes one full diagnosis per stall: the last 64 NVN calls of every guest core, blocking waits, every host and guest thread's state, Vulkan state. A problems log records resource problems of draws; a canary mode checks that the game never modifies NVN struct bodies; optional per-frame telemetry is written locally on request. See [nvn-layer.md](nvn-layer.md#8-how-problems-are-reported).

*Sources: the directories `src/` and `include/` of this repository; `nvn-native: src/video_core/nvn_glue/` and `nvn-native: src/core/arm/host_hooks/` (the host side)*

## 4. Threads

The table lists the threads that exist while the game runs in native mode. "Name" is the host thread name as set in the code, where there is one.

| Thread | Count | What it does | Notes |
|---|---|---|---|
| Frontend / main thread | 1 | creates the SDL3 window, pumps window events, runs the launcher's main loop (`yuzu_cmd`) | the pacing test runs on a helper thread while this one pumps events |
| `CPUCore_0 .. CPUCore_3` | 4 emulated cores | run the guest in the JIT, **and run the NVN hooks and handlers**; also record command buffers and call submit/fence/present, because those are guest calls | in the measured runs the game used cores 0-2. Three cores were 70-80 % busy: 10.4-11.6 ms of CPU per core per frame idle, 13-15 ms walking (sum for the three cores, with the replay thread: 2.83 host cores, 41.8 ms CPU per frame, early perf profile) **[measured]**. Idle host-PC profile of these cores: 81.6 % translated guest code, 7.3 % NVN handlers, 5.9 % libc, 1.2 % Dynarmic runtime and compile, 1.2 % kernel emulation and SVC **[measured]**. |
| guest threads | about 10 or more | the game's own threads (a main thread, job threads, render workers, audio/physics helpers) on fibers, multiplexed over the cores by Eden's scheduler | game specific; the critical path of a frame in the open district runs through a *chain* of main thread, two job threads and the render workers, bounded by guest CPU time, not by the layer **[measured]** |
| **`NvnSubmit`** | 1 (when async submit is on) | the **replay thread**: a FIFO of jobs `submit(replay)`, `fence-sync` and `present`; replays command lists into Vulkan, submits, presents, paces | backlog limit 6 jobs (64 for fence jobs), after which the guest blocks. Cost: 9.4 to 7.9 ms per frame idle and 9.6 to 7.5 ms walking after the replay optimisations (n = 5, interleaved) **[measured]**; hidden behind the guest chain, so it shows up as CPU headroom, not as fps |
| host-op worker | 1 | `Context::worker_`: runs host operations once the GPU reached a timeline value (`SignalEvent` into guest memory, `AfterGpu` callbacks) | no thread name |
| `NvnGarbage` | 1 (default on) | destroys Vulkan objects whose timeline value has passed (`DeferDestroy` batches); `NVNVK_GC_THREAD=0` does it inline | it exists because these destructions were 1-300 ms events on the replay thread |
| `NvnShaderFg` / `NvnShaderBg` | foreground: `clamp(cores / 4, 2, 4)` by default; background: separate count | translate shader blobs and create shader objects; the background workers run at nice 19 for bulk warm-up | `NVNVK_SHADER_THREADS`, `NVNVK_SHADER_BG_THREADS`; see [shader-translation.md](shader-translation.md) |
| `NvnPrewarm` | 1, started on demand | registers a new texture pool's pages with the write tracker in the background (it was 25-68 ms per new pool on the replay thread) | walking frames over 50 ms went 24 to 3 in a 3-run interleaved A/B **[measured]**; `NVNVK_TEX_PREWARM=0` restores the lazy registration |
| texture task pool | up to `min(hardware threads, 8) - 1` helpers, plus the caller | the CPU block-linear conversion path (`TaskPool::Run`) | `NVNVK_TEX_THREADS`; no thread name |
| watchdog | 1 | polls the present counter every 250 ms, writes the diagnosis | `NVNVK_WATCHDOG=0` turns it off |
| stats loop | 1 | every 5 s: fps, per-frame counters, write-tracker rates, pacing report; every 30 s the resource summary; rewrites the report and summary files | |
| present-feedback thread | 0 or 1 | only when display feedback by present wait is wanted: polls `vkWaitForPresent2KHR` | see [pacing.md](pacing.md) |
| audio, input, SDL | Eden's own | unchanged | audio probe and sink creation run on bounded helper threads with a timeout and a fallback sink (a hang there stalled start-up for 40+ seconds once) |
| developer instrumentation | optional | the hitch sampler, critical-path sampler and host-stats writer exist only when the matching `NVNVK_*` switches are set | not part of normal runs |

**What this means.** The layer's own work is split between the guest cores (recording, about 12 % of guest time before the recording optimisation, about 2.6 ms per frame over the three render threads after it **[measured]**) and the replay thread (7.5-8 ms per frame). The frame rate in the district benchmark is bounded by the *guest* chain, not by the GPU (6.7 ms per frame) or the replay: pinning cores, accuracy modes and many layer optimisations did not change that.

*Sources: src/nvn_vk_ordered_worker.h; src/nvn_vk_context.cpp (StartWorker, StartGarbageThread); src/program/shader_manager.cpp (WorkerMain); src/program/program_backend.cpp (DefaultThreads); src/texture/backing/texture_backing_nvn.cpp (PrewarmLoop); src/texture/thread_pool.cpp; src/nvn_vk_watchdog.h; nvnvk.cpp (StatsLoop)*

## 5. Life of a frame

This walks one frame of the game through the system. NVN function names are the real ones. Numbers are from the open-district benchmark (60 fps mode, async submit on, one machine) and are meant to give a sense of scale **[measured]**: about 1 800 draws, about 10 300 NVN calls (across the three render threads), about 5 command buffers handed to the GPU; guest-core CPU about 30-32 ms per frame summed over three cores; replay thread about 7.9 ms; GPU about 6.7 ms; frame time 16.7 ms.

The real per-frame NVN call loop recorded from the game's own driver is: `nvnWindowAcquireTexture`, `nvnQueueFenceSync`, `nvnSyncWait`, `nvnQueueSubmitCommands`, `nvnQueuePresentTexture`, then `nvnWindowSetPresentInterval` and `nvnWindowSetCrop` **[measured: reference trace]**. In between, the render threads call `nvnCommandBuffer*` thousands of times.

```mermaid
sequenceDiagram
    participant G as guest threads (CPUCore_x)
    participant L as layer on the guest thread
    participant R as NvnSubmit (replay)
    participant V as Vulkan / GPU
    G->>L: nvnWindowAcquireTexture (paced to the frame grid)
    loop thousands of times, on several guest threads
        G->>L: nvnCommandBuffer* (svc -> handler)
        L-->>L: append Command to the buffer's vector
    end
    G->>L: nvnCommandBufferEndRecording -> handle
    G->>L: nvnQueueSubmitCommands(handles)
    L->>R: enqueue submit(replay) (returns at once)
    G->>L: nvnQueueFenceSync(sync)
    L->>R: enqueue fence-sync
    G->>L: nvnSyncWait(previous frame's sync) (usually already signalled)
    G->>L: nvnQueuePresentTexture
    L->>R: enqueue present
    Note over G: the guest goes on with the next frame
    R->>R: replay lists: resolve shaders, update textures, record draws
    R->>V: vkQueueSubmit2 (signals timeline value N)
    R->>R: fence the syncs with N
    R->>V: blit display texture into swapchain image, vkQueuePresentKHR
    R->>R: pace to the grid, release the display slot
```

Step by step:

1. **Acquire.** `nvnWindowAcquireTexture` hands out the next display texture round-robin and fences its sync behind the slot's previous present (no CPU blocking). This is where the guest is **throttled to the frame grid** (`PaceAcquire`), so that a game that renders faster than its interval does not run ahead; with a host that supports it the pacing is a kernel sleep of the render thread after the call, so the other guest threads of its core keep running. A frame that is already late is never delayed and restarts the grid, except for a small *catch-up debt* (at most two frames) that lets the game recover lost time. See [pacing.md](pacing.md).
2. **Record.** The game's render threads call `nvnCommandBuffer*`. Each call is `svc`, a handler, and an append of a `Command` (blob of state, bindings, a draw, a copy, a counter report, ...). Commands hold `shared_ptr`s to the objects they reference, so the game may finalize them before the replay. The guest sees `Get*MemoryFree` as huge, so it never runs out of "command memory".
3. **Submit.** `nvnCommandBufferEndRecording` returns handles; `nvnQueueSubmitCommands(count, handles)` looks the immutable lists up, marks the fences they contain as pending, and **enqueues** a replay job, then returns. If six jobs are already waiting the guest blocks (this is counted as "backlog" time and was 0 in the benchmark).
4. **Fence and wait.** `nvnQueueFenceSync` is queued behind the replays; the sync carries a pending-fence count so a guest wait never sees a stale value. `nvnSyncWait` on an older sync is almost always `ALREADY_SIGNALED` (6843 of 6846 in a reference trace).
5. **Present request.** `nvnQueuePresentTexture` snapshots the crop rectangle of this call and queues the present behind the frame's submissions; the guest continues. (Without async submit, the same work happens inline on the guest thread, which cost fps: the station scene went from 24 to 29 fps with async submit in an early measurement **[measured, early build]**.)
6. **Replay** (on `NvnSubmit`). `ReplaySubmission` opens a `SubmitSession` (taking `submit_mutex`) and an `Executor` with a copy of the persistent GPU state. For every draw:
   - resolve the program of each stage (`ResolveProgram`): pick the shader variant for the state; if a first-use translation is not ready, wait (see [shader-translation.md](shader-translation.md));
   - for every sampled texture, `TextureBacking::EnsureUpToDate`: poll the write tracker; if pages changed, de-swizzle (and ASTC-decode) them on the GPU; layout transitions go into one `vkCmdPipelineBarrier2`;
   - begin dynamic rendering if needed (lazily), apply the **diffed** dynamic state, build the vertex input, write the per-stage descriptors into the descriptor ring and the constant-buffer table into an upload ring, `vkCmdDraw*`;
   - counters become in-pass queries; transform-feedback captures open and close around draws as needed.
   At the end `Flush` ends the command buffer and `vkQueueSubmit2` signals the next timeline value. A long replay may hand work to the GPU in several pieces (streaming flushes) so the GPU starts while the replay continues.
7. **Fence the syncs.** The queued `fence-sync` job gives each sync the last submitted timeline value. Later `nvnSyncWait`s on it become waits on the timeline semaphore.
8. **Present** (also on `NvnSubmit`). `Window::Present` acquires a swapchain image (FIFO back-pressure blocks here, on the replay thread, not on the guest), records a blit of the game's display texture (crop, scale, letterbox), submits it with the acquire and render-done semaphores, queues the present, then sleeps to the next slot of the grid (`PaceTo`) or follows the chosen policy. `PresentFinished` frees the display slot, which unblocks the next acquire.
9. **Clean-up.** Vulkan objects the guest finalized are destroyed on `NvnGarbage` once the timeline passed their last use; command lists the guest released are destroyed on the replay thread.

*Sources: src/api/nvn_vk_api_device.cpp (nvnQueueSubmitCommands, nvnQueueFenceSync, nvnSyncWait); src/nvn_vk_window.cpp (Acquire, PaceAcquire, PaceTo, Present, QueueWindowPresent); src/nvn_vk_executor.{h,cpp}; src/nvn_vk_draw.cpp; src/nvn_vk_ordered_worker.h*

## 6. Start-up and shutdown

**Start-up.** The host does steps 1 and 2; the library does the rest. The reference host is `src/video_core/nvn_glue/nvn_native.cpp` of nvn-native; [hosting.md](hosting.md) is the generic recipe.

1. The host builds a `NvnVk::Config` and calls `NvnVk::Initialize(config, host)` **once, before the first NVN call**. `Initialize` registers a handler for every catalogue name, binds the log sink, the guest-memory accessor and the window callbacks (all through `NvnVk::Host`), configures the Vulkan context (WSI extensions, present-policy callbacks, preferred GPU), selects the production back ends (the program backend and the texture backing; they are created together with the Vulkan context) and starts the stats thread and the watchdog. It does not touch Vulkan yet. In nvn-native this runs from `Nvn::InstallHooksFromEnv(&emu_window, system)` in `video_core.cpp`; the hook mode `EDEN_NVN` defaults to `auto`, which activates the layer only for a game whose profile is recognised or whose `nvnBootstrapLoader` import verifies (`off` disables it).
2. The host installs what it needs to intercept the guest: in nvn-native the host-memory observer (forwarding to `NvnVk::OnHostWrite` / `OnRemap`), `NvnVk::SetApiHandler(nvnDeviceGetProcAddress, ...)` and the **registered** hooks (the bootstrap import stub, the SDK abort logger, the hooks of the game pack, if it has any). At the first `RunThread` of the application process, `ActivateHostCalls` maps the stub pages, fills them with `svc` words and arms every registered hook (after verifying its instruction words, if it has any). Nothing of the guest has run yet.
3. The game runs; its first NVN calls go through `nvnBootstrapLoader` and `nvnDeviceGetProcAddress` and receive thunks. Every thunk runs `NvnVk::FindApi(name)` once and then `NvnVk::Call(api, ctx, info)` per call.
4. `nvnDeviceInitialize` creates the **Vulkan context** lazily (instance, device selection, device, VMA allocator, timeline semaphore, command pools, the host-op worker and garbage thread) and installs the production back ends for that context. If this fails the call returns false (see the requirements and messages in [nvn-layer.md](nvn-layer.md#6-vulkan-requirements)).
5. The program backend, the draw device and the swapchain are created lazily at the first program, first submit and first window initialisation respectively.

**Shutdown:** the host calls `NvnVk::BeginShutdown()` first (nvn-native: `System::Impl::ShutdownMainProcess` calls `Nvn::NativeBeginShutdown()`): from then on every NVN call returns 0 without touching Vulkan, every backend wait made for a guest thread returns promptly (`AbortBlockedWaits`), and the watchdog stops, so a guest thread blocked in an NVN call cannot keep the host from stopping its guest. Queued replay jobs are dropped. After the guest threads stopped and while the window still exists, the host calls `NvnVk::Shutdown()` (nvn-native: `Nvn::NativeShutdown()`, after removing its host-write observer): it stops the stats thread, builds the final report and summary, waits for the device, destroys every NVN object, then the context (swapchain, surface, instance). The order is **BeginShutdown, stop the guest, Shutdown**.

*Sources: include/nvnvk/nvnvk.h; nvnvk.cpp (Initialize, BeginShutdown, Shutdown); nvn-native: src/video_core/video_core.cpp; nvn-native: src/core/core.cpp; nvn-native: src/video_core/nvn_glue/nvn_native.cpp (InstallNative, NativeBeginShutdown, NativeShutdown); nvn-native: src/video_core/nvn_glue/nvn_hooks.cpp (InstallHooksFromEnv, EDEN_NVN); nvn-native: src/core/arm/dynarmic/arm_dynarmic_64.cpp (ActivateHostCalls); src/nvn_vk_runtime.cpp (EnsureContext, Shutdown); src/nvn_vk_ordered_worker.h*

## 7. Locks and ordering

- **`Context::submit_mutex`** (recursive) serialises everything that touches the graphics queue or the tracked image layouts: replay, layout tracking, `vkQueueSubmit2`, `vkQueuePresentKHR`, one-shot immediate submits. It is held for the life of a `SubmitSession` and is dropped only inside `SubmitSession::CutForHostWait` (a wait on an event or sync that is not yet signalled). Lock order: `Window::mutex_` before `submit_mutex`; nothing takes them the other way round. Measured contention in the benchmark: 0.
- The object tables use **shared locks** (readers on every call, writers on `Initialize`/`Finalize`); the command-handle table is sharded.
- **Recording is lock-light by design**: a guest thread appends to its own command buffer's vector; a per-thread cache avoids even the table lookup in the common case.
- `Runtime::Shutdown` (from `nvnDeviceFinalize`) must not race other calls; the game finalizes the device last.
- The log sink and the guest-memory implementation must be thread-safe. Event writes from the host-op worker use atomic stores into guest memory.
- The write tracker's signal handler is async-signal-safe: a lock-free binary search in a read-copy-update snapshot of the registered ranges, atomic per-page state, no allocation. It chains faults it does not own to Dynarmic's handler.

*Sources: src/nvn_vk_executor.h (SubmitSession); src/nvn_vk_context.h; src/nvn_vk_runtime.cpp; src/texture/write_tracker.h*

## 8. What is Eden's and what is ours

| Part | Origin | Notes |
|---|---|---|
| HLE kernel, services, audio, input, the SDL3 frontend skeleton | **Eden** (upstream base `fecc1b4`) | host side (nvn-native); credited in [CREDITS.md](../CREDITS.md) |
| Dynarmic JIT | **Eden's in-tree copy** (MerryMage's Dynarmic) | host side; our hunks: TSO-aware ordering, exclusive-monitor padding (nvn-native: `docs/dev/jit-hooks.md`) |
| Shader recompiler (SASS to IR to SPIR-V) | **Eden**, used unmodified | vendored in this repository as a byte-exact snapshot (`third_party/eden-shader-recompiler`, Eden commit `fecc1b4`, see its `SYNC.md`), or, in a host that already builds Eden's own `shader_recompiler` (nvn-native), taken from the host (provider `host`, see [hosting.md](hosting.md#4-cmake-integration)); never modified here **[measured: `MANIFEST.sha256`]**; credited in [CREDITS.md](../CREDITS.md) |
| Host hooks, host-memory observer | ours, host side | `nvn-native: src/core/arm/host_hooks`, `nvn-native: src/core/host_memory_observer.h` |
| NVN dispatcher, catalogue, Vulkan implementation of NVN | ours, **the library** | this repository; the catalogue is generated from nnheaders ([nvn-layer.md](nvn-layer.md#1-the-generated-catalogue)) |
| Texture module (layout, TIC/TSC, formats, ASTC, write tracker) | ours, following public facts, **the library** | the ASTC decode shader is derived from Eden/yuzu's `astc_decoder.comp`; layout facts follow deko3d as a reference; see [texture-backing.md](texture-backing.md) and [CREDITS.md](../CREDITS.md) |
| Launcher, first-run setup, config file | ours, host side | `nvn-native: src/yuzu_cmd/launcher` (see the nvn-native user docs, `docs/user/`) |
| Game profile and game-pack mechanism | ours, host side | nvn-native: `docs/dev/game-profiles.md`, `docs/dev/game-packs.md` |
| Game packs (verified sites of one game, its patches) | ours, game repositories | one repository per game built on nvn-native, for example za-nvn |

How much of Eden did the host integration touch? The hunks fall into a few groups: host-call SVC dispatch in `arm_dynarmic_64.cpp`; host-memory observer calls in `core/memory.cpp`; the headless Maxwell renderer (window info, swapchain-less construction, an empty surface); the hook install call in `video_core.cpp` and the shutdown calls in `core.cpp`; Dynarmic ordering and exclusive-monitor changes; the null audio sink that plays in real time and bounded audio probing; the SDL3 frontend (window size, title prefix, plain main loop); and developer instrumentation. The list of Eden files touched is in nvn-native: `docs/dev/jit-hooks.md`. None of those hunks is part of the library. The library includes no `common/`, `core/` or `video_core/` header of the host (only the shader recompiler's own headers, through the target the host provides) and copies no Eden source file; the files derived from yuzu/Eden code (the ASTC decode shader, the TIC format enum) keep their upstream notice blocks, see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## 9. Where is the code

Paths are relative to the root of this repository. Rows that start with `nvn-native:` are files of the reference host, which live in the nvn-native tree, not here.

| Directory | Responsibility |
|---|---|
| `nvn-native: src/core/arm/host_hooks/` | the hook registry: `Register`, `RegisterModuleRelative`, `AllocateThunk`, stub pages, trampolines, SVC table, instruction verification |
| `nvn-native: src/core/arm/dynarmic/arm_dynarmic_64.{h,cpp}` | `CallSVC`/`HostCall` (host calls inside the JIT callback), `ProcessPatcher` (map pages, write code, invalidate caches), `ActivateHostCalls` |
| `nvn-native: src/core/host_memory_observer.h`, `src/core/memory.{h,cpp}` | write and remap notifications, `GetFastmemArena()` |
| `nvn-native: src/dynarmic/` | Eden's Dynarmic; our hunks are in `backend/x64/{emit_x64_memory.h, a64_emit_x64.cpp, fast_fences.h}`, `common/fast_ordered.h`, `frontend/A64/translate/impl/system.cpp`, `interface/exclusive_monitor.h` |
| `third_party/eden-shader-recompiler/` | Eden's Maxwell shader recompiler and the `common/` headers it needs, byte-exact (`SYNC.md`, `MANIFEST.sha256`, `NOTICE.md`); not compiled when the host provides its own |
| `src/compat/` | our stand-ins for four Eden `common/` headers, used only with the vendored recompiler ([README](../src/compat/README.md)) |
| `cmake/` | `NvnvkDeps.cmake` (pinned FetchContent dependencies), `NvnvkVendoredRecompiler.cmake` |
| `include/nvnvk/` | the **public API** and nothing else a host may include: `nvnvk.h` (`Initialize`, `Call`, `BeginShutdown`, `Shutdown`, `OnHostWrite`, `OnRemap`, reports), `host.h`, `config.h`, `call_context.h`, `catalog.h` + generated `nvn_api_table.inc`, `guest_memory.h`, `timeline.h`, `log.h`, `types.h`, `diag/crit_trace.h`, `diag/hitch_log.h` |
| `nvnvk.cpp` (in `src/`) | `Initialize` / `Call` / `Shutdown`, the per-call prologue and epilogue, the stats and perf-log loops, write-tracking and present-policy configuration, `BuildReport` / `BuildSummary` |
| `src/catalog/` | `nvn_dispatch` (API table and dispatcher), `nvn_timeline` (developer call timeline), generated `nvn_types.h` |
| `src/diag/` | `crit_trace`, `hitch_log`: **optional diagnostics** (target `nvnvk_diag`, std-only, namespace `NvnVk::Crit` / `NvnVk::Hitch`, public headers `include/nvnvk/diag/*.h`). Compiled in but disabled at run time unless `NVNVK_WAITLOG` / `NVNVK_HITCH` are set; the hot path of a disabled build is one load of a plain `bool`. The host's JIT and kernel call sites use them through those headers. |
| `src/` (top level) | the Vulkan implementation of NVN: `nvn_vk_context` (instance, device, queues, timeline, VMA, deferred destruction, host-op worker), `nvn_vk_runtime` (object tables, address space, command handles), `nvn_vk_objects.h` (object classes), `nvn_vk_command_buffer`, `nvn_vk_commands.h` (recorded commands), `nvn_vk_executor` and `nvn_vk_draw` (replay: dynamic rendering, state, draws, counters), `nvn_vk_barrier_logic.h`, `nvn_vk_memory_pool`, `nvn_vk_texture`, `nvn_vk_sync`, `nvn_vk_window` (window, present, pacing), `window_surface` (VkSurface from the host's `WindowInfo`), `nvn_vk_pacing.h`, `nvn_vk_xfb`, `nvn_vk_formats` + `nvn_vk_format_table.inc`, `texture_layout`, `nvn_vk_env` (environment switches, cache directory), `nvn_vk_watchdog`, `nvn_vk_problems`, `nvn_vk_canary`, `nvn_vk_telemetry`, `nvn_vk_usage`, `nvn_vk_frame_dump`, `nvn_vk_log`, `nvn_vk_pace_test` (synthetic presentation test), `nvn_vk_ordered_worker.h` (replay FIFO), generated `nvn_vk_api.h`, `nvn_vk_register.inc`, `nvn_vk_api_unimplemented.cpp` |
| `src/api/` | the hand-written NVN function definitions, grouped: `device` (device, queue, sync, event), `memory` (pools, buffers), `texture` (textures, samplers, pools), `window`, `commands` (command buffer), `state` (state objects), `program`, `stubs` |
| `src/program/` | shader translation and programs: `program_abi` (control section parser), `nvn_environment`, `translator`, `shader_host` (profile from the real device), `shader_manager`, `shader_cache` (disk cache), `used_list`, `program_device` (descriptor layout, ring), `descriptors`, `pool_resources`, `program_backend` |
| `src/texture/` | the texture module: `block_linear*` (de-swizzle, CPU/AVX2/GPU), `astc_decoder`, `tic`/`tsc`/`sampler_map`, `tex_format`, `depth_convert`, `texture_content`, `write_tracker`, `guest_write_registry`, `dirty_plan`, `thread_pool`, `shaders/` (GLSL sources and generated SPIR-V), `backing/` (the glue to the NVN objects) |
| `tools/` | generators (`gen_nvn_catalog.py`, `gen_nvn_vk_api.py`, `gen_format_table.py`, `gen_device_info.py`, `gen_shaders.sh`, ASTC vectors) and `regen-check.sh`; see `tools/README.md` |
| `tests/` | the library's tests (`units/`, `gpu/`, `support/`, `bench/`, `data/` synthetic vectors); see [testing.md](testing.md) |
| `nvn-native: src/video_core/nvn_glue/` | the nvn-native **host glue**: `nvn_native` (install, thunks, `CoreGuestMemory`, host-write observer adapter, `NativeHost`: Settings/EmuWindow to `NvnVk::Host`, shutdown order, pacing-test entry), `nvn_hooks` (trace mode), `game_profile*` (profile parser, site discovery and verification, the compiled-in pack profiles), `pack_hooks.h` (what a game pack's hook code may use), `nvn_guest_diag` (guest thread and stack diagnostics) |
| `nvn-native: src/video_core/renderer_vulkan/`, `vulkan_common/` | Eden's renderer; small hunks make it run headless when native NVN owns presentation |
| `nvn-native: src/yuzu_cmd/` | the SDL3 frontend; `launcher/` holds first-run setup, config, diagnostics |
| `nvn-native: src/audio_core/sink/` | Eden's audio sinks; hunks for the real-time null sink and bounded probing |
| `docs/` | documentation of the library (`nvn-native: docs/user/`, `nvn-native: docs/dev/` document the host) |

Tests: the library's tests live under `tests/`, and the JIT litmus harness under `nvn-native: src/tests/jit_litmus/` (host side). See [testing.md](testing.md), which is authoritative. How the numbers in these pages were produced: [performance.md](performance.md).

## 10. Design decisions and their reasons

| Decision | Reason | Cost or limit |
|---|---|---|
| Implement NVN, not the Maxwell command stream | the game's calls carry intent (render passes, resource lifetimes) that is lost once they become register writes; shader programs, pools and textures can be handled with the real Vulkan model | only functions the games use are tested; 23 are loud stubs; two titles have been run on it |
| Hooks are real guest code (`svc` words) | Dynarmic has no external dispatcher | patched words must be verified per game build; see nvn-native: `docs/dev/jit-hooks.md` |
| Host objects keyed by guest address, struct bodies never touched | the game's NVN structs are smaller than the headers; a header-sized write corrupted the game | the game must never copy or hand-build value structs (checked on 2.2 M calls); the canary mode checks it |
| Import pool memory with `VK_EXT_external_memory_host` | zero copy, always coherent, no dirty tracking | shader reads cross PCIe (about 1/5 of VRAM bandwidth); needs fastmem; mirrored fallback is untested for this game |
| Dedicated `VkImage` per texture and explicit de-swizzle | NVN textures live in pools before any Vulkan image exists, and block-linear data cannot be sampled directly | needs write tracking and an upload path |
| Write tracking with `mprotect` + `SIGSEGV` on the fastmem arena | there is no other way to intercept guest stores without a JIT change | about 1.5-3 µs per fault; Eden's own writes need a separate observer |
| Shader objects + descriptor buffers + EDS3 | no pipeline cache explosion, state changes are cheap, one universal set layout | needs four recent extensions; no fallback |
| Replay on a separate thread (async submit) | guest cores are the bottleneck; moving ~7-10 ms of replay off them | the guest runs up to ~2 frames ahead of the host; latency up to about one frame **[inferred]** |
| One `VkQueue` and one timeline semaphore | NVN queues are logical; simplest correct sync | a GPU-side wait becomes a CPU wait on the submitting thread |
| Eden's shader recompiler unmodified | no second recompiler to maintain | its limits are inherited (for example no 2D-rect `TXQ`, noted in the shader docs) |

## 11. Limits

Be honest with yourself about what this system is:

- **One game.** Only one title has been run on the layer, and the numbers are for that title and one build, measured with the za-nvn game executable on nvn-native. The verified hook sites and the frame-rate patch of that title live in its game repository (za-nvn), not in nvnvk or nvn-native. Other games are untested; how a game is recognised and verified: nvn-native: `docs/dev/game-profiles.md`.
- **One machine measured.** RTX 4060 Laptop (NVIDIA 595.x), Zen 5, Fedora 44. AMD, Intel and older NVIDIA GPUs are untested; the one early try on an AMD GPU did not render. The Vulkan requirements are listed exactly in [nvn-layer.md](nvn-layer.md#6-vulkan-requirements).
- **Linux x86-64 only.** The JIT changes rest on x86-TSO.
- **Short runs.** Soak tests were minutes, not hours; the loading-card hang (about 1 boot in 18, also seen with unmodified Eden) is a game-side race, not fixed here; see [performance.md](performance.md).
- **Real-display pacing** on a 144 Hz Wayland panel has been run once; most pacing policy claims are simulated or unverified; see [pacing.md](pacing.md).

## 12. Related pages

[nvn-layer.md](nvn-layer.md) · nvn-native: `docs/dev/jit-hooks.md` · [shader-translation.md](shader-translation.md) · [texture-backing.md](texture-backing.md) · [pacing.md](pacing.md) · [testing.md](testing.md) · [performance.md](performance.md) · nvn-native: `docs/dev/game-profiles.md`, `docs/dev/game-packs.md` · [contributing.md](../CONTRIBUTING.md) · [CREDITS.md](../CREDITS.md)
