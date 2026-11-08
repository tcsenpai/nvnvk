<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Changelog

All notable changes are recorded here, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the project
is pre-1.0 and **does not follow semantic versioning**: the C++ API (`NvnVk::kApiVersion`) and the developer switches can change in any release.

## [Unreleased]

### Added

- **Pipeline program backend** for devices without `VK_EXT_shader_object` (Adreno with Turnip or the Qualcomm driver): keyed graphics
  pipelines with graphics pipeline libraries + fast link when available, monolithic pipelines otherwise, one compute pipeline per
  program, a `VkPipelineCache` persisted under the cache dir (written every 30 s while new pipelines appear and at shutdown).
  Chosen automatically when shader objects are missing; `NVNVK_PIPELINE_BACKEND=1/0` forces / forbids it, `NVNVK_PIPELINE_GPL`,
  `NVNVK_PIPELINE_DYNAMIC`, `NVNVK_PIPELINE_CACHE` tune it ([docs/nvn-layer.md](docs/nvn-layer.md) §6.5). The shader-object path stays
  the default where it exists.
- **32-bit depth/stencil conversion kernel** (`texture/shaders/depth_convert_u32.comp`) for devices without `shaderInt64` or 8-bit
  storage access; bit-exact with the 64-bit one. `NVNVK_DEPTH_CONVERT_U32=1` forces it.
- A one-time warning when a bound storage buffer is larger than `maxStorageBufferRange` (128 MiB on Adreno).
- **Android (arm64) builds.** The library and both test executables cross-build with the NDK (r27 and r28, API 33; [docs/building.md](docs/building.md#2a-cross-build-for-android-arm64)).
  `NvnVk::AtomicRef` (`src/nvn_vk_atomic_ref.h`) stands in for `std::atomic_ref`, which the NDK's libc++ lacks; the recompiler canary
  knows the libc++ size of `Shader::RuntimeInfo`.
  The 16-byte block-linear kernel (`CpuConvertOptions::Impl::Sse2`) uses NEON on arm64 and plain 16-byte copies elsewhere (same output);
  the AVX2 kernel is compiled on x86 only and `CpuHasAvx2()` is false elsewhere. The watchdog and the sampling profiler capture stacks
  through `backtrace(3)` (glibc, Bionic API >= 33) or `<unwind.h>` (older Bionic, `src/nvn_vk_backtrace.h`); the profiler reads the
  interrupted pc on arm64. Background writers lower only their CPU priority on Android (no raw `ioprio_set`).
- **Android window:** `WindowInfo::Type::Android` (`render_surface` = `ANativeWindow*`), surfaces through `VK_KHR_android_surface`. A null
  window fails surface creation cleanly (the app is in the background) and is retried at the next present.
- **Memory pools imported through AHardwareBuffers** where the device has no `VK_EXT_external_memory_host` (Android, Adreno). New
  optional `GuestMemory::FindPlatformBuffer`: a host whose guest memory is made of AHardwareBuffers reports the buffer and offset of a
  guest range; the layer imports each buffer once (`VK_ANDROID_external_memory_android_hardware_buffer` + `VK_EXT_queue_family_foreign`,
  enabled on Android only) and binds each pool's `VkBuffer` inside it, so such pools are `Imported` (zero copy, coherent: texture
  backing, index/vertex/indirect buffers work) instead of mirrored. Pools that are not inside one buffer stay mirrored (warning).
  `NVNVK_POOL_AHB=0` turns it off ([docs/nvn-layer.md](docs/nvn-layer.md#96-memory-pools), [docs/hosting.md](docs/hosting.md) §3.3).
  Desktop behaviour is unchanged (the default `FindPlatformBuffer` answers "unavailable").
- Tests: `NVN_TEST_DATA_DIR` and `NVN_VK_SRC_DIR` can be overridden by environment variables of the same names (binaries run on a
  device). Without `VK_EXT_external_memory_host` the GPU test pools (`tt::HostMem`) are host-visible coherent buffers, and the two import
  probes of the write tracker are skipped.

### Changed

- **The Vulkan loader is no longer linked.** Every command goes through the library's own table (`src/nvn_vk_dispatch.h`, list generated
  by `tools/gen_vk_dispatch.py`, compiled with `VK_NO_PROTOTYPES`), loaded from `Config::vulkan_get_instance_proc_addr` (new: the host's
  driver, e.g. a Turnip build loaded through adrenotools on Android) or from `libvulkan` opened at run time.
- The five diagnostics switches (`NVNVK_HITCH`, `NVNVK_HITCH_MS`, `NVNVK_WAITLOG`, `NVNVK_WAITLOG_MAX_MB`, `NVNVK_PCSAMPLE`) are read
  through `GetEnv` like every other switch; `nvn_vk_env.cpp` moved from `nvnvk` into the std-only `nvnvk_diag` target. They are still read
  at static initialisation ([dev-switches.md](docs/dev-switches.md#how-the-library-reads-them)).
- `Tex::DeviceBuffer::Create(host_visible = true)` requires a `HOST_COHERENT` memory type (callers write without flushing; Adreno also
  has a cached non-coherent type that would have been picked first). No change on the RTX 4060: all its host-visible types are coherent
  (`vulkaninfo`).

### Fixed

- **Stages loaded from the shader disk cache had no interface** (regression of the pipeline-backend change above, both program backends):
  `ShaderManager::FromCache` dropped the record's `StageInterface`, so the draw path bound no uniform buffer, texture or storage buffer
  for such a stage. Every stage that came from the cache read no data: black (shader objects, warm cache) or white (pipelines, stages
  stored and reloaded within the run) pictures, e.g. the first title's language-selection screen; on the AYN Thor (prefetched used-list
  stages from the cache) every frame was black.
  Regression test `StageInterfaceSurvivesTheDiskCache` (`nvn_gpu_tests`).
- Pipeline backend: the transform feedback capture opens after the draw's pipeline is bound, and a pipeline change during an open capture
  closes it first (resumed from the counters); `vkCmdBindPipeline` was recorded inside active captures (VUID-vkCmdBindPipeline-None-02323).
- Android: swapchains are created with the identity pre-transform when the surface supports it (the compositor rotates). The surface's
  `currentTransform` (ROTATE_90 on the AYN Thor in landscape) promised pre-rotated images that the present blit does not produce: the
  picture was turned by 90 degrees and squeezed. Eden's own renderer does the same on Android.

## [0.4.1] - 2026-10-18

Fixes freezes when the disk is slow while new shaders are cached (seen on a user's machine with the first title: the picture froze about
30 s into play, every run). No thread that gates rendering or the guest writes a file any more. `kApiVersion` unchanged (0.3). Same
performance as 0.4.0 on the first title ([docs/performance.md section 5e](docs/performance.md#5e-release-041-background-file-writers-the-first-title-against-040)).

### Fixed

- **Freezes when the disk is slow while new shaders are cached**: shader-cache records, `used.list`, the run summary and report, the
  telemetry CSV, watchdog dumps and every debug log file are now written by background writer threads (`NvnCacheIO`, `NvnDiagIO`,
  `NvnDumpIO`; `src/nvn_vk_async_writer.h`) with bounded queues: a full queue drops the write and counts it (`stores_dropped`,
  `background file writers` in the summary, `CSV rows dropped`), and at exit each writer gets 2 s. Before, the shader workers, the present
  path and the replay thread wrote themselves; on btrfs a slow transaction commit blocked all six workers in `open(O_CREAT)`, a draw
  waited 10.7 s for a shader while holding the submit lock, and the picture froze. Cache loads use `O_NOATIME` and are timed; records still
  queued are served from memory; temp files of killed sessions are removed at startup. `NVNVK_ASYNC_IO=0` restores the old threading,
  `NVNVK_TEST_STORE_DELAY_MS` / `NVNVK_TEST_IO_DELAY_MS` simulate a stalling disk, `NVNVK_SHADER_STORE_QUEUE_MB` bounds the record
  queue. `NVNVK_USEDLIST_REOPEN` is gone. Unit tests `AsyncWriter*` (bounded queue, drops, keyed replace, flush/stop time limits with a
  sink that blocks); the disk-cache GPU test covers queued stores, stale temp files and drops.

## [0.4.0] - 2026-10-18

Pre-rendered movies of the second title (eow-nvn) play: its media library gets the platform description of its movie textures, and the
layer's long blocking waits no longer hold the guest's emulated core (title movie: 98 % of the frames Eden's own GPU path shows in the
first 28 s, SSIM 0.986 against it). The first title (za-nvn) keeps its measured behaviour (A/B below). `kApiVersion` 0.3 (new optional
`Host` calls).

### Added

- **Vendor interop (NVX)**: `nvnTextureGetNvRmSurfaceNVX` fills the 0x58-byte `NvRmSurface` of a texture (geometry, colour-format code,
  layout, pitch, kind, block height, size and the pool's platform memory handle from the new optional `Host::CreateNvRmMemHandle` /
  `FreeNvRmMemHandle`, released in `nvnMemoryPoolFinalize`); the pool memory becomes authoritative for that texture, so frames the video
  engines write (reported by the host with `OnHostWrite`) reach the image. `nvnSyncGetNvRmSyncNVX` and `nvnSyncInitializeFromNvRmSyncNVX`
  are catalogued as loud not-implemented (false). The catalogue has 538 rows (generator source `observed` for the three NVX names).
  Unit tests `NvRmSurface*`, GPU test `ExecutorNvRmSurfaceInterop`.
- **Guest kernel sleeps for blocking waits**: new optional `Host::DeferGuestSleep(ns)` / `DeferGuestRetry(ns)`. A host-side wait inside
  a call holds the whole emulated core: on the second title's title movie the decoder threads that share the render thread's core then
  decoded at the game's frame rate and every movie frame was dropped (2 shown; wake-up latency of a decoder wait 15.9 ms, 0.5 ms with
  guest sleeps). Now an acquire frame-pacing wait longer than one 60 Hz period (the 30 fps grid: boot hold, 30 fps games, their movies)
  sleeps the render thread in the host's kernel after the call, and `nvnSyncWait` waits at most 0.3 ms on the host before it continues
  as 0.5 ms kernel sleeps with the call repeated by the guest (series keyed by guest thread id and sync address, the first call's deadline
  kept, a met condition on a repeated call reported as `CONDITION_SATISFIED`). A per-thread policy keeps a thread's waits on the host for
  10 s when 4 of a window of 256 of its sleeps came back more than 1 ms late (`GuestWait::Policy`; logic in `src/nvn_vk_guest_wait.h`):
  sleeping in every wait made 28-35 % of the first title's frame intervals longer than 1.25 frames (its core's other threads run long and
  are not time-sliced, so its render thread resumed late). `NVNVK_GUEST_SLEEP=0` restores the host-thread waits; `pace` / `sync` select
  one wait, `always` turns the policy off. Report lines: acquire pacing waits slept in the guest kernel, `nvnSyncWait` calls continued
  after a guest kernel sleep with their resume lateness, policy holds. Unit tests `GuestWait*`, GPU test `ExecutorSyncGuestRetry`.

### Measured

- Second title, title movie (first 28 s, n = 1): 921 movie frames rendered vs 938 on Eden's own GPU path (98 %; 0.3.0: black), SSIM
  against that path at matched seconds median 0.986 (n = 9 shots); 4 boots to gameplay, gameplay SSIM 0.993-0.994; gameplay A/B against
  0.3.0 (n = 2 per arm, idle): 48.3 / 46.6 vs 48.9 / 46.6 fps, CPU per frame at parity; Vulkan validation with synchronisation checks
  from the title movie through about 320 s of gameplay: 0 errors, 0 warnings.
- First title, district benchmark without presentation (n = 4 interleaved against 0.3.0, warm caches): idle 60.0 fps in both (one 0.3.0
  run 57.2), frame intervals longer than 1.25 frames median 0.56 % vs 2.48 %, p99 19.5-21.3 vs 19.7-28.3 ms; walking 59.70 vs 59.57 fps
  (n = 3 vs 4), p99 24.5 vs 24.9 ms; validation 100 s: 0 errors, 0 warnings. 20 boots with empty caches: no early-boot crash (the boot
  race, estimated at 1-3 % of boots, had hit 1 of 58 runs of the development builds); 19 reached the district 12.5-16.6 s after
  Continue, one was still loading when the run ended 27 s after it (a known slow-load stall: presents had just resumed).

### Fixed

- `nvnSyncWait` with a timeout that does not fit the clock (large values other than `~0`) no longer wraps into the past and times out at
  once: such timeouts saturate to "forever".

### Documentation

- `hosting.md` sections 3.8 (guest scheduling) and 3.9 (media interop) and the `Host` table; `nvn-layer.md` sections 9.8 (vendor interop)
  and 9.9 (blocking waits and the guest scheduler), catalogue counts; `pacing.md` (how the acquire wait blocks); `dev-switches.md`
  (`NVNVK_GUEST_SLEEP`); `testing.md`.

## [0.3.0] - 2026-10-17

A second title runs on the layer (through the eow-nvn game repository): its gameplay picture matches Eden's own GPU path (SSIM 0.99)
and the validation layer reports no error while it runs. The first title (through the za-nvn game repository)
keeps its measured behaviour: frame rate and frame-time percentiles at parity with 0.2.0 in the district benchmark (n = 6 vs 5,
interleaved, each with a warm cache of its own translator version) and the same picture; see `docs/performance.md` section 5c.

### Added

- Builder state inside the guest builder (`NVNVK_BUILDER_STATE=body|sidetable|auto`, default `auto`): device, queue, memory pool, buffer,
  texture and sampler builders keep their complete state in the guest struct, in the layer's own encoding bounded by the real driver's
  measured extent, so a guest `memcpy` of a builder carries its state as with the real driver (a game built on nn::gfx copies texture and
  queue builders: its render targets were created with format NONE). `auto` chooses it for NVN SDKs with measured builder extents
  (`Config::nvn_sdk_version`, new); `sidetable` restores the previous behaviour. Unit tests of the encoding (`BuilderCodec*`) and of the
  body mode in `ExecutorGuestStructs`.
- **Compute uniform buffers through c[0]**: a compute launch has 8 hardware constant buffers, so the NVN driver binds uniform buffer
  bindings 0..4 as c[3..7] and writes every binding as `{addr, size}` at c[0] `0x210 + 0x10 * i`; compiled shaders read bindings >= 5
  with global loads through that entry. Such loads now map to a read-only storage buffer over the uniform buffer (new bindings
  `kGlobalUboBase..`), and the dispatch fills the table. Found by static analysis of the NVN driver; identical in SDK 16.2 and 19.3.
- **Work group counts** at c[0] `0x200..0x208` for every dispatch (what compiled shaders read for `gl_NumWorkGroups`).
- **Texture instructions on image handles** (TXQ for `imageSize()`, handle at c[2] `0x120 + 8 * i`): the image of that slot is bound as
  a sampled image (new bindings `kImgTexBase..`, layout GENERAL) instead of failing translation.
- **Alpha test** (`nvnColorStateSetAlphaTest` + `nvnCommandBufferSetAlphaRef`, all functions): a specialisation of fragment shaders that
  write render target 0, emitted by the recompiler's `RuntimeInfo::alpha_test_*` (compare + discard). `NVNVK_ALPHA_TEST=0` turns it off.

### Fixed

- `nvnCommandBufferCopyTextureToTexture` between an sRGB and a linear colour format converts (decodes an sRGB source, encodes into an
  sRGB destination) instead of moving raw bytes; sRGB textures are UNORM images, so the sRGB side goes through a scratch image of the
  sRGB format (`NVNVK_SRGB_COPY=0` = old behaviour). A game that ends its frame with a copy of an `R11G11B10F` target into its
  `RGBA8_SRGB` window texture was darker by exactly the sRGB curve (gameplay SSIM against Eden's own GPU path 0.41 -> 0.99). GPU test
  in `ExecutorCopies`.
- Texture uploads recorded into a command buffer between draws or dispatches (block-linear de-swizzle, ASTC decode: compute pipelines
  with classic descriptor sets) no longer leave the draw path believing its descriptor buffer, its stage offsets and its compute shader
  object are still bound: they are bound again (`VUID-vkCmdSetDescriptorBufferOffsetsEXT-pBufferIndices-08065` at scene loads, and a
  game dispatch in the same command buffer could have run with the upload kernel's pipeline).
- `nvnSyncWait` / `nvnQueueWaitSync` on a sync that was never fenced return at once (`ALREADY_SIGNALED`), as the real driver does; they
  waited for a fence (up to the timeout) before: a game that waits every frame on two never-fenced syncs lost 76 s of guest-thread time
  in a 170 s run.
- `LOWER_LEFT` window origin (the NVN default; the first game used `UPPER_LEFT`): NDC -1 maps to memory row 0 (unflipped viewport,
  inverted front face, scissors not flipped) and the present blit flips the picture. Before, every offscreen pass that a later pass
  sampled with texture coordinates came out vertically mirrored (title text upside down, scene mirrored about its centre line).
- Shutdown with command buffers still recording (a game stopped mid-frame) destroys every Vulkan object before the device: the
  per-thread command buffer lookup caches kept those command buffers, their recorded commands and the pools / textures these
  reference alive past `vkDestroyDevice` (`VUID-vkDestroyDevice-device-05137`: VkBuffer / VkImage / VkDeviceMemory not destroyed;
  a later drop of such a reference would have used the destroyed context). `Runtime::Shutdown` now drops the references of every
  thread's cache. GPU test `ExecutorShutdownWhileRecording`; the GPU test harness now also counts validation errors reported during
  the teardown (`Context::ProcessValidationErrorCount`).

### Changed
- Universal descriptor set layout: 95 bindings (was 73). Translator ABI version 3 (new cache directory: the first run re-translates).
- `kApiVersion` 0.2 (was 0.1): `Config::nvn_sdk_version` is new (hosts that do not set it keep the side-table builder state).

### Known issues
- With an **empty shader cache**, Vulkan validation reports `VUID-RuntimeSpirv-OpEntryPoint-08743` (a fragment shader input at
  Location 3 that the bound vertex shader does not write) and a fragment output at Location 0 without a colour attachment, for a few
  frames when the first title (za-nvn) first enters the game. Present in 0.2.0 too (same run, same counts); not seen with a warm
  cache. Cause not diagnosed.
- The second title (eow-nvn) can crash at its first scene load: 2 of 24 runs on the layer, 0 of about 16 on Eden's own GPU path,
  which cannot be told apart. The crash is in the game's own code; it is not attributed to the layer. A/B with
  `NVNVK_BUILDER_STATE=sidetable` against the default (6 and 8 runs) showed no crash in either arm.

## [0.2.0] - 2026-10-17

The reference host is now **nvn-native**, the generic Eden-fork host cut out of za-nvn; game-specific parts (verified hook sites, the
frame-rate patch) live in per-game repositories built on it (for example za-nvn). Nothing in the library's API changed for this.

### Added

- `NVNVK_BOOT_PACE_TEXTURES` / `NVNVK_BOOT_PACE_AFTER_MS`: the boot protection of the acquire grid can also end a set time after the game
  has created a number of textures (off by default); one log line says when and why the protection ended.

### Changed

- `robustBufferAccess2` (`VK_EXT_robustness2`) is enabled by default when the device has it: out-of-range buffer reads return 0 as on
  Maxwell and uniform buffers are bound with their NVN size. Measured on the reference machine (n=3 per arm): no GPU or CPU cost per frame,
  district pixels within the run-to-run noise. `NVNVK_ROBUSTNESS2=0` turns it off.

### Fixed

- Packed 16-bit colour formats (`RGBA4`, `RGB5`, `RGB5A1`, `RGB565`, `BGR565`, `BGR5`, `BGR5A1`, `A1BGR5`): textures are created with the
  LSB-first channel order the content backing uploads with; their CPU-written content was not maintained before ("format table mismatch").
- `ubo-static-overread` no longer reports uniform buffers whose size is not a multiple of 16 (the recompiler's 16-byte rounding of the used
  size); the exact end of the highest immediate-offset read is recorded per cbuf.
- A shader whose warm-up translation failed is not re-translated every time the game re-creates a program holding it.
- Cube textures sampled as cube arrays (and back) get an adapted view, as in Eden, instead of the zero stand-in.

## [0.1.0] - 2026-10-15

First public release: the NVN graphics API implemented on Vulkan, cut out of the za-nvn tree (an Eden fork, where it was developed) into its own
repository. Everything below was written by AI coding agents under human direction ([LEGAL.md](LEGAL.md)); the claims about what was
measured, and where, are in [docs/performance.md](docs/performance.md) and [docs/testing.md](docs/testing.md).

### Added

**The library**

- The NVN catalogue (535 function names, API 53.x) generated from user-supplied nnheaders, with a dispatcher: `NvnVk::Call`, `FindApi`,
  `CallUncataloged`, `SetApiHandler`. 427 functions are implemented, 87 are documented no-op or constant-answer stubs, 21 are loud stubs
  that log one error and return 0 ([docs/nvn-layer.md](docs/nvn-layer.md#5-what-is-implemented-stubbed-and-not-implemented)).
- The host interface: `NvnVk::Host` (guest memory, window, log, present policy, frame limiter, pause state), `CallContext`, `GuestMemory`,
  `Config`, `OnHostWrite` / `OnRemap`, `BeginShutdown` / `Shutdown`, reports ([docs/hosting.md](docs/hosting.md)). A headless host is possible.
- An object model on host side tables keyed by guest address (struct bodies are never read or written), with a canary mode that reports guest
  writes into struct bodies.
- Command recording into host command lists and replay on a separate thread onto Vulkan 1.3: dynamic rendering, shader objects, descriptor
  buffers, extended dynamic state 3, hazard-driven barriers, in-pass counters and queries, compute, streaming submission.
- Memory pools imported into Vulkan with `VK_EXT_external_memory_host` (zero copy), with a mirrored fallback; a write tracker (`mprotect` and
  `SIGSEGV`, host-write and remap notifications) that keeps textures coherent with the guest's stores.
- Textures: dedicated images per texture, block-linear de-swizzling on the CPU (AVX2) and on the GPU with partial updates by dirty ranges,
  ASTC LDR decoding on the GPU (a port of a yuzu/Eden shader), depth/stencil conversions, TIC/TSC decoding, sampler mapping.
- Shaders: SASS to SPIR-V through Eden's shader recompiler, with an NVN-specific environment (control-section parser, constant-buffer and
  handle conventions), a shader manager with variants compiled on a worker pool, and an on-disk shader binary cache keyed by device and
  translator ABI.
- Transform feedback on `VK_EXT_transform_feedback`, driven by the stream-out layout decoded from the shader control section.
- Synchronisation: queues, fences, syncs and events on one `VkQueue` and a timeline semaphore.
- Presentation and pacing: swapchain, blit of the game's texture, interval pacing (grid, timed and quantised policies), VRR detection, a
  synthetic pacing test (`RunPacingTest`) that needs no game, per-frame telemetry, a stall watchdog, periodic run reports and a run summary.
- Optional diagnostics in a std-only target, `nvnvk_diag`: `crit_trace` (critical-path event ring) and `hitch_log` (hitch detector).
- About 100 developer switches, all named `NVNVK_*` ([docs/dev-switches.md](docs/dev-switches.md)).

**Build and tests**

- Standalone CMake build (CMake 3.28, C++20, verified only with GCC 16.2.1) with the pinned third-party sources fetched by
  `cmake/NvnvkDeps.cmake`: Vulkan-Headers v1.4.345, SPIRV-Headers vulkan-sdk-1.4.341.0, sirit v1.0.5, fmt 12.1.0, VulkanMemoryAllocator v3.3.0,
  Catch2 v3.13.0, each pinned by version and SHA-512; an offline cache through `NVNVK_DEPS_DIR` ([docs/building.md](docs/building.md)).
- Two shader-recompiler providers: `vendored` (default standalone) and `host` (default as a subdirectory, used by za-nvn).
- Synthetic tests (Catch2): ctest labels `cpu`, `gpu`, `nvn`; GPU tests skip with exit status 77 when no usable Vulkan 1.3 device exists;
  `NVNVK_TEST_DEVICE` and `NVNVK_VALIDATION` for the GPU tests; optional micro-benchmarks.
- Translator tests on hand-assembled Maxwell programs (SASS written by an in-test assembler, no game data; checked against the recompiler's decoder, translated to SPIR-V, validated structurally and, with a GPU, accepted by the driver); an optional developer-only test over a directory of shader dumps (`NVNVK_TEST_SHADER_DUMPS`).
- The translator refuses code that runs off the end of the data section with an error instead of looping (`NvnEnvironment::ReadInstruction`).
- Generators for the committed generated files and `tools/regen-check.sh` ([tools/README.md](tools/README.md)); maintainer tools
  `tools/maintainer/sync-recompiler.sh`, `tools/maintainer/make_nvnvk_repo.sh` and `tools/check-release.sh`.

**Documentation**

- Architecture, hosting guide, NVN layer, shader translation, texture backing, pacing, testing, performance and developer-switch pages, and the
  NVN semantics notes under CC0-1.0 (`docs/semantics/`).
- [LEGAL.md](LEGAL.md) (AI-assistance disclosure, what the repository does and does not contain, trademarks, privacy),
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [CREDITS.md](CREDITS.md), [CONTRIBUTING.md](CONTRIBUTING.md), `LICENSES/` and `REUSE.toml`.

### The vendored shader recompiler (record)

- `third_party/eden-shader-recompiler/` is a byte-exact snapshot of Eden (<https://git.eden-emu.dev/eden-emu/eden>) commit
  `fecc1b4ee32bc06f736f2d138680ec948cf13ab1` (2026-10-11): `src/shader_recompiler` without `backend/glsl` and `backend/glasm` (SPIR-V subset) and
  eight `src/common/` headers, 196 files, no local patches (`SYNC.md`, `MANIFEST.sha256`, `NOTICE.md`). Upstream licence headers are intact:
  GPL-2.0-or-later and GPL-3.0-or-later, plus the notices of derived common headers (BSD-3-Clause, CC0-1.0, BSL-1.0) and one WTFPL script.
- Four other Eden headers (`common_types.h`, `logging.h`, `assert.h`, `settings.h`) are replaced by stand-ins of our own in `src/compat/shim/common/`.
- The layout canary (`nvnvk_recompiler_canary`) pins `Shader::Profile` (104 bytes, 72 members), `Shader::HostTranslateInfo` (56 bytes,
  19 members) and `Shader::RuntimeInfo` (5328 bytes, 18 members); a recompiler update that changes one of them fails the build until the
  translator adapter is reviewed.
- Providers are exclusive: CMake refuses `vendored` in a program that already has a target named `common` or `shader_recompiler`, because the
  recompiler must exist exactly once per program.

### Changed

- **Environment variables.** The library reads only `NVNVK_*` names. The names inherited from the host it was written in are gone:
  `EDEN_NVN_<X>` is now `NVNVK_<X>` (for example `NVNVK_CACHE_DIR`, `NVNVK_WAITLOG`, `NVNVK_TIMELINE`, `NVNVK_SUMMARY`, `NVNVK_SHADER_*`), and
  `EDEN_HITCH` and `EDEN_HITCH_MS` are now `NVNVK_HITCH` and `NVNVK_HITCH_MS`. A host whose users or scripts still set the old names has to map
  them before `Initialize` (za-nvn does this on its side). `Config::allow_env_overrides = false` closes the `NVNVK_*` names.
- The default state directory (shader cache, run summary) is `$XDG_CACHE_HOME/nvnvk`, else `$HOME/.cache/nvnvk` (it was under `eden/nvn`).
  A host can set `Config::cache_dir`.

### Known limitations

- **One title has been run**, and it calls 251 of the 535 functions; the other 284 are untested, whether implemented or not.
- Linux x86-64 only; measured on one machine (an NVIDIA RTX 4060 laptop GPU, one driver version); other GPUs and drivers are untested, and one
  early try on an AMD GPU did not render.
- Parity with the emulator's own Maxwell path was measured on one scene under a frame cap only (30.0 vs 29.9 fps, about 8 % less CPU); the
  uncapped comparison was never measured. Real-display pacing claims are mostly simulated or unverified ([docs/pacing.md](docs/pacing.md)).
- The recompiler's own limits are inherited (for example 2D-rect texture queries), see [docs/shader-translation.md](docs/shader-translation.md).
- The minimal host in [docs/hosting.md](docs/hosting.md) passes a syntax check only; it was not linked or run. The standalone CMake build is new
  in this release.
- No ABI promise; the C++ API and the developer switches may change in any release.
