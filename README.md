<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# nvnvk

**nvnvk** is the NVN graphics API (the Nintendo Switch's GPU API, version 53.x) implemented on **Vulkan**, as a C++20 static library for
Linux.

A *host* program that can run a Switch program's AArch64 code and intercept its calls (an emulator with a hook layer) resolves the NVN
function names the program asks for, and hands every intercepted call to `NvnVk::Call(api, context, info)`. nvnvk implements the call on
Vulkan: objects, command recording and replay, memory pools, textures (block-linear de-swizzling, ASTC), shaders (SASS to SPIR-V, shader
objects, descriptor buffers), transform feedback, synchronisation, presentation and pacing. It does not emulate the Maxwell command stream
and it does not hook anything itself: guest memory, the window, logging and pause state come from the host through the `NvnVk::Host`
interface. The reference host is **nvn-native**, a fork of the Eden emulator (JIT hook layer, host glue, launcher, game-pack and game-profile
machinery), which uses this library as its graphics layer. Game-specific parts (verified hook sites, patches such as a frame-rate option)
live in per-game repositories (*game packs*) built on nvn-native, for example za-nvn. Three levels: **nvnvk** (this library) <- **nvn-native**
(the generic host; contains nvnvk as a submodule) <- **game repositories** (contain nvn-native as a submodule). nvnvk was developed inside the
Eden fork za-nvn and cut out of it as its own repository; nvn-native is the game-neutral rest of that fork.

> **This code base was written by AI coding agents under human direction**, and verified by unit tests on synthetic data, GPU tests under the
> Vulkan validation layer, and measurements. Every commit carries an `Assisted-by` trailer. See [LEGAL.md](LEGAL.md) and
> [AI-assisted development](#ai-assisted-development).

## Status

- **Pre-1.0** (`kApiVersion` 0.3; the C++ API has no ABI promise and changes with the version). Linux x86-64 only: the write tracker uses
  `mprotect` and `SIGSEGV`, the watchdog reads `/proc`. Built and tested with GCC 16.2.1 only.
- **Two titles have been run on it** (each through a game repository on nvn-native: za-nvn and eow-nvn). The first calls 251 of the 535 NVN
  functions of the main catalogue, the second 191 of them plus one vendor-interop function; functions neither calls are **untested**. Of
  the 538 catalogued names (535 + three NVIDIA video-interop names the second title resolves), 428 have an implementation, 87 are documented
  no-op or constant-answer stubs (debug labels, hardware cache hints, ...), and 23 are loud stubs that log one "not implemented" error and
  return 0 so that the program keeps running ([docs/nvn-layer.md](docs/nvn-layer.md#5-what-is-implemented-stubbed-and-not-implemented)).
  The second title's pre-rendered movies play (its title movie measured against Eden's own GPU path).
- Measured on **one machine** (an NVIDIA RTX 4060 laptop GPU, one driver version, one CPU, one Linux distribution), with the za-nvn and
  eow-nvn game executables on nvn-native. Other GPUs and drivers are untested; one early try on an AMD GPU did not render. The numbers and
  their conditions are in [docs/performance.md](docs/performance.md).
- The standalone build compiles and runs the synthetic tests; running a real program needs a host that intercepts it
  ([docs/hosting.md](docs/hosting.md)).

### What is not claimed

- It is **not the first** NVN reimplementation, and not the first NVN-on-Vulkan layer (see [Related work](#related-work)).
- It is **not novel** as a technique: handing out host thunks from the loader, recording and replaying commands, GPU de-swizzling, dirty-page
  tracking and frame pacing all exist elsewhere.
- It is **not faster** than the emulator's own Maxwell path: on the one scene where both were measured under the same cap (za-nvn game
  executable on nvn-native) they were at parity (30.0 vs 29.9 fps, about 8 % less CPU), and the uncapped comparison was never measured.
- It does **not work for any game**. Two titles have been run on it; everything else is untested.

What is offered instead: a reusable implementation of the NVN API with a narrow, documented host interface; a call-level differential
against the real driver's behaviour; transform feedback implemented from the layout decoded out of the shader control section;
synthetic tests that run under the validation layer; pacing and telemetry tooling; and written-down
[NVN semantics](docs/semantics/README.md) that anyone may reuse (CC0).

**Optional diagnostics.** `crit_trace` (critical-path event ring) and `hitch_log` (hitch detector) are separate from the NVN implementation: target `nvnvk_diag`, standard library only, namespace `NvnVk::Crit` / `NvnVk::Hitch`, headers `include/nvnvk/diag/*.h`. They are compiled in but disabled at run time unless `NVNVK_WAITLOG` / `NVNVK_HITCH` are set; the hot path of a disabled build is one load of a plain `bool`. A host's JIT and kernel call sites can use them through the public headers (nvn-native does).

## How it works, in one picture

```
 guest NVN call  ->  host hook (thunk)  ->  NvnVk::Call(api, CallContext, CallInfo)     the host's part ends here
                                                  |
                                     handler of that NVN function (generated glue)
                                                  |
       record into host command lists  ->  replay thread  ->  Vulkan 1.3 (dynamic rendering, shader objects, descriptor buffers)
       memory pools: imported into Vulkan (VK_EXT_external_memory_host); guest stores caught by a write tracker
       shaders: SASS -> SPIR-V through Eden's shader recompiler (vendored here, or the host's own copy)
```

[docs/architecture.md](docs/architecture.md) is the map; [docs/hosting.md](docs/hosting.md) is the guide for writing a host.

## Quick start for hosts

A host implements `NvnVk::Host` (guest memory, window, log; everything but `Memory()` and `Log()` has a default), a `NvnVk::CallContext`
that reads and writes the guest registers of one call, and its own thunks: a guest address per NVN function name that, when called, runs
the host function for that name.

```cpp
NvnVk::Config config;                       // plain data: cache dir, preferred GPU, validation, report paths
MyHost host;                                // derives from NvnVk::Host: guest memory, window, log, ...
NvnVk::Initialize(config, host);            // once, before the first NVN call
// per name the guest resolves:  auto api = NvnVk::FindApi(name);
// per intercepted call:         NvnVk::Call(*api, context, {core_index, lr, x_registers});
// host memory observer:         NvnVk::OnHostWrite(guest_address, size);
NvnVk::BeginShutdown();                     // then stop the guest ...
NvnVk::Shutdown();                          // ... then this, while the window is still alive
```

[docs/hosting.md](docs/hosting.md) has a minimal host (about 55 lines; it passes a syntax check against the real headers, it was not linked
or run), the thread contract, what a hook layer must provide (the `nvnBootstrapLoader` / `nvnDeviceGetProcAddress` thunks, AAPCS64 argument
access, host-contiguous guest memory, write notifications) and a checklist for another game. In nvn-native the host glue is
`nvn-native: src/video_core/nvn_glue/` (Settings and the emulator window become `Host`, Core::Memory becomes `GuestMemory`, the JIT hooks become
thunks that call `NvnVk::Call`).

## Building

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -L cpu            # no GPU needed
ctest --test-dir build -L gpu            # needs a Vulkan 1.3 device; skips cleanly (exit 77) without one
```

**Requirements:** Linux x86-64 (Android arm64 builds, see [docs/building.md](docs/building.md)); a C++20 compiler (verified only with GCC
16.2.1 on the desktop); CMake 3.28 or newer; Boost headers 1.81 or newer (`container`, `intrusive`, `unordered`; system package); the Vulkan
headers and, at run time, a Vulkan loader or driver (the library opens `libvulkan` itself or uses the host's `vkGetInstanceProcAddr`); the
Vulkan platform headers for X11 and Wayland; Python 3 only for the generators; Ninja and SPIR-V Tools (`spirv-val`) are optional. At run
time the layer needs Vulkan 1.3 with `dynamicRendering`, `synchronization2`, `maintenance4`, `timelineSemaphore` and `bufferDeviceAddress`,
and for shaders `VK_EXT_descriptor_buffer` plus either `VK_EXT_shader_object` with `VK_EXT_vertex_input_dynamic_state` and
`VK_EXT_extended_dynamic_state3`, or the pipeline backend ([docs/nvn-layer.md](docs/nvn-layer.md#6-vulkan-requirements)).

The first configure downloads Vulkan-Headers v1.4.345, SPIRV-Headers vulkan-sdk-1.4.341.0, sirit v1.0.5, fmt 12.1.0, VulkanMemoryAllocator
v3.3.0 and Catch2 v3.13.0 as tag archives, each pinned by version **and** SHA-512 (no git submodules). **Offline:** set `NVNVK_DEPS_DIR` (CMake
variable or environment variable) to a directory with `<lowercase name>/<version>` subdirectories (`sirit/v1.0.5`, `fmt/12.1.0`,
`vulkanheaders/v1.4.345`, `spirv-headers/vulkan-sdk-1.4.341.0`, `vulkanmemoryallocator/v3.3.0`, `catch2/v3.13.0`); entries that exist are used, the
others are downloaded. All of this, the options and the test labels are in [docs/building.md](docs/building.md).

| Option | Standalone default | Meaning |
|---|---|---|
| `NVNVK_SHADER_RECOMPILER_PROVIDER` | `vendored` | `vendored`: compile the byte-exact Eden snapshot in `third_party/eden-shader-recompiler`; `host`: the parent project provides a target named `shader_recompiler` |
| `NVNVK_FETCH_DEPS` | ON (OFF as a subdirectory) | fetch the pinned third-party sources; OFF = the parent's targets and system packages |
| `NVNVK_VMA_IMPLEMENTATION` | ON (OFF as a subdirectory) | compile the VulkanMemoryAllocator implementation into the library; it must exist **exactly once per process** |
| `NVNVK_BUILD_TESTS` | ON (OFF as a subdirectory) | the Catch2 tests; ctest labels `cpu`, `gpu`, `nvn` ([docs/testing.md](docs/testing.md)). Without a usable Vulkan device the GPU tests are skipped with their reason, not failed |
| `NVNVK_BUILD_BENCHMARKS` | OFF | micro-benchmarks, not run by ctest |
| `NVNVK_DIAG_ONLY` | OFF | define only `nvnvk_diag` |

As a subdirectory of a host project: `add_subdirectory(nvnvk)`, `NVNVK_SHADER_RECOMPILER_PROVIDER=host` when the host already builds Eden's
`shader_recompiler`, `NVNVK_VMA_IMPLEMENTATION=OFF` when the host contains VMA's implementation, and `target_link_libraries(host PRIVATE nvnvk::nvnvk)`
([docs/hosting.md](docs/hosting.md#4-cmake-integration)).

### The shader recompiler: two providers

nvnvk translates Maxwell shader programs with the shader recompiler of Eden (yuzu). By default (`vendored`) it compiles a **byte-exact snapshot**
kept in `third_party/eden-shader-recompiler/`: Eden commit `fecc1b4`, 196 files (the SPIR-V subset of `src/shader_recompiler` and eight `src/common/`
headers), recorded in `SYNC.md` and `MANIFEST.sha256`, with the upstream licence headers intact (GPL-2.0-or-later and GPL-3.0-or-later; see its
`NOTICE.md`). Four other Eden headers are replaced by our own stand-ins in `src/compat/shim/`. `tools/maintainer/sync-recompiler.sh` re-syncs
the snapshot and re-runs a canary that pins the layout of `Shader::Profile`, `Shader::HostTranslateInfo` and `Shader::RuntimeInfo`. A host that already contains Eden's recompiler
(as nvn-native does) uses `host`; the recompiler must exist exactly once per program, so CMake refuses `vendored` next to a target named `common` or
`shader_recompiler`. Details: [docs/building.md](docs/building.md#7-updating-the-vendored-recompiler).

### Generated files and generators

Some sources are generated and committed, so a normal build needs none of the tools. The NVN catalogue is generated from an external checkout
of [nnheaders](https://github.com/open-ead/nnheaders) that you supply:

```sh
python3 tools/gen_nvn_catalog.py --nnheaders /path/to/nnheaders
python3 tools/gen_nvn_vk_api.py  --nnheaders /path/to/nnheaders
tools/regen-check.sh --nnheaders /path/to/nnheaders       # regenerate into a temp dir and compare with the tree
```

See [tools/README.md](tools/README.md). nnheaders has no licence file; it is never stored here (see [LEGAL.md](LEGAL.md)).

## Developer switches

The public configuration is `NvnVk::Config`. About 100 environment variables, all named `NVNVK_*`, remain as developer switches, listed in
[docs/dev-switches.md](docs/dev-switches.md); a host can close them with `Config::allow_env_overrides = false`. Earlier versions, written inside the
Eden fork, read `EDEN_NVN_*` and `EDEN_HITCH*` names; those are gone and a host that still sets them must map them to the `NVNVK_*` names
([CHANGELOG.md](CHANGELOG.md)).

## Documentation

| Page | Contents |
|---|---|
| [docs/README.md](docs/README.md) | index |
| [docs/building.md](docs/building.md) | requirements, build, offline cache, options, tests, subdirectory use, updating the vendored recompiler |
| [docs/hosting.md](docs/hosting.md) | how to write a host, checklist for a new game, CMake integration |
| [docs/architecture.md](docs/architecture.md) | the whole picture, threads, life of a frame |
| [docs/nvn-layer.md](docs/nvn-layer.md) | catalogue, object model, Vulkan requirements, problem reporting |
| [docs/shader-translation.md](docs/shader-translation.md), [docs/texture-backing.md](docs/texture-backing.md), [docs/pacing.md](docs/pacing.md) | the subsystems |
| [docs/testing.md](docs/testing.md), [docs/performance.md](docs/performance.md) | tests; measured numbers with their conditions |
| [docs/dev-switches.md](docs/dev-switches.md) | every developer environment switch, `Config`, cache-directory rules |
| [docs/semantics/](docs/semantics/README.md) | observed NVN behaviour and formats, CC0-1.0 |
| [CHANGELOG.md](CHANGELOG.md), [LEGAL.md](LEGAL.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CREDITS.md](CREDITS.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | release notes, legal statement, contribution rules, credits, third-party licences |

## Related work

nvnvk is not the first project to implement NVN on a host graphics API, and this list is not a ranking. It was assembled from public
sources on 2026-10-15; the landscape moves weekly, and the search is incomplete (private forks, chats and code search could not be read). Other
work, in no order of merit:

- **d2r-mobile** (MIT, NVN to Metal) and projects derived from it: Switch programs run natively on Apple hardware with the NVN API
  implemented on Metal, through thunks handed out from the loader, several titles. <https://github.com/jhaizhou-ops/d2r-mobile>
- **LASRecomp** (MIT): static recompilation of one game to native macOS / Windows / Linux with NVN on Metal and Vulkan. Its README says it was
  written largely with an AI coding assistant (Claude Code). <https://github.com/peiikai/LASRecomp>
- **Belmante's native ports** of two titles (NVN on Vulkan and Metal): announced in videos and press, not released at the time of the
  search; the author says they plan to release their layer and NVN documentation.
- **mk8-recomp** (a native runtime built on a yuzu-lineage emulator, work in progress, synthetic fixtures) <https://github.com/dougchansan/mk8-recomp>, and
  **HWDER** (MIT), whose author describes trying NVN at the API level for one title and retiring that prototype in favour of a Maxwell command
  processor <https://github.com/sonsegajp/HWDER>.
- Emulators that emulate the Switch GPU at the hardware level (Maxwell registers and a command processor): **Ryujinx / Ryubing**
  (which also replaces popular driver *macros* by host code), the **yuzu** family including **Eden**, **Citron**, **Sudachi** and **Torzu**,
  **Skyline** (discontinued) and **NeXium**. Eden's and yuzu's Maxwell path is also where nvnvk's shader recompiler comes from.
- Homebrew and tooling around the real API: **deko3d** (a low-level GPU API for the Tegra X1, used here as layout documentation),
  **nnheaders** (reconstructed SDK headers, used to generate the catalogue), **uam / uam-nvn** (shader compilers), and projects that port
  Mesa's NVK driver to the Switch.
- The same architectural choice for other consoles: **Vita3K** (`sceGxm` on OpenGL/Vulkan, API level), **Cemu** (GX2 produces command packets
  that a Latte command processor consumes) and Wii U native-port projects that implement GX2 on Metal; **RT64** as a shared GPU layer for
  recompiled N64 games.

Several of these are MIT-licensed; nvnvk is GPL-3.0-or-later, so their authors cannot link it into permissively licensed code. That is why
the [semantics notes](docs/semantics/README.md) are CC0: the knowledge is free to reuse even where the code is not.

## AI-assisted development

**This code base was written by AI coding agents under human direction.** The maintainers set the design and the goals, reviewed the work, and
verified it with unit tests on synthetic data, GPU tests under the Vulkan validation layer (including synchronization validation), and measurements
whose conditions are written next to the numbers. The maintainers take responsibility for the result; "an agent wrote it" is never an excuse for
a bug or a licence problem. Every commit of this repository carries the trailer `Assisted-by: AI coding agents (see LEGAL.md)`.

Contributions that were written or substantially shaped with AI tools must say so in the pull request; that is a request for honesty, not a ban
([CONTRIBUTING.md](CONTRIBUTING.md#ai-assistance-policy)). **No game data of any kind is accepted**: no game images, keys, firmware,
Nintendo code, screenshots or dumps. You bring your own legally obtained game to any host that uses this library. More in [LEGAL.md](LEGAL.md).

## Licence

- **Code: GPL-3.0-or-later.** The library embeds an ASTC shader and a texture-header enumeration derived from yuzu/Eden and is built together
  with yuzu/Eden's shader recompiler, so reuse needs GPL-3 compatibility. Some files keep an upstream GPL-2.0-or-later block in front of ours.
- **Documentation: GPL-3.0-or-later; `docs/semantics/`: CC0-1.0** (public-domain dedication; knowledge only, no code, no game data). The
  observed NVN semantics may be reused by anyone.
- **Upstream notices are kept.** `third_party/eden-shader-recompiler/` is an unmodified copy of Eden files that keep their own licence headers
  (GPL-2.0-or-later, GPL-3.0-or-later, and a few headers with BSD-3-Clause, CC0-1.0, BSL-1.0 and WTFPL notices of their own origin). The licences
  and notices of every third-party component, with exact versions, are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the texts are in
  `LICENSES/`; the reasoning is in [docs/licensing.md](docs/licensing.md).
- The NVN catalogue is generated from nnheaders' reconstructed headers, which have no licence file (only `nvn.h` carries an MIT notice); the
  generated files carry the attribution and that notice, and nnheaders itself is never stored here ([LEGAL.md](LEGAL.md)).

## Contributing and credits

Bug reports, fixes, tests, documentation, measurements on other hardware: see [CONTRIBUTING.md](CONTRIBUTING.md) (workflow, SPDX headers, the
AI-assistance policy, the no-game-data rule, `tools/check-release.sh`). nvnvk builds on the work of many projects: [CREDITS.md](CREDITS.md).

"Nintendo", "Switch", "NVN" and the names of games are trademarks of their respective owners. This project is not affiliated with,
endorsed by or associated with Nintendo, NVIDIA or any emulator project.
