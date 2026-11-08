<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Developer switches, `Config` and the cache directory

The supported way to configure the library is `NvnVk::Config` and the `NvnVk::Host` interface ([hosting.md](hosting.md)). On top of that the
library reads about 100 **environment variables**. They are **developer switches**: not a stable interface, they may be renamed or removed,
and every one of them defaults to the safe, tested behaviour.

**Naming.** Every variable the library reads starts with `NVNVK_` (the process variables `HOME`, `XDG_CACHE_HOME`, `TMPDIR` and a few
window-system names used for telemetry metadata are the only others). Earlier versions of this code, written inside the Eden fork,
used `EDEN_NVN_*` and `EDEN_HITCH*` names: they are **not read any more**. A host that still sets the old names must map them to the new
ones itself (`EDEN_NVN_<X>` became `NVNVK_<X>`, `EDEN_HITCH` and `EDEN_HITCH_MS` became `NVNVK_HITCH` and `NVNVK_HITCH_MS`; the launcher
of nvn-native sets the `NVNVK_*` names directly). The hook-mode switch of that host (`EDEN_NVN=auto|native|trace|off`) belongs to the host, not to the library, and is not
listed here.

**How the table below was made.** Every environment name that appears in a `GetEnv("...")` call under `src` (the diagnostics of `src/diag`
included) was collected by a script (2026-10-15); the default and the meaning of each were then reviewed by hand against the code around
its first use. A name that is added to the code without a row here is a documentation bug; the check is
`grep -rhoE 'GetEnv\("[A-Z_0-9]+' src include | sort -u` against the first column.

## How the library reads them

- All reads go through `NvnVk::GetEnv(name)` (`nvn_vk_env.h`), which is `getenv` except that names starting with `NVNVK_` read as
  **unset** after `Initialize` was given `Config::allow_env_overrides = false`. `HOME`, `XDG_*` and `TMPDIR` are always visible. There is
  no direct `getenv` in the library; `nvn_vk_env.cpp` is compiled into `nvnvk_diag` (std-only) so that the diagnostics use it too.
- Most switches are read **once**, at first use, into a function-local `static`: changing the variable later in the process has no effect, and
  a host that sets one must do so before `Initialize`.
- **Read before `Initialize`:** the five variables `NVNVK_HITCH`, `NVNVK_HITCH_MS`, `NVNVK_WAITLOG`, `NVNVK_WAITLOG_MAX_MB` and
  `NVNVK_PCSAMPLE` are read by `nvnvk_diag` during **static initialisation** (through `GetEnv`, but before any `Config` exists), so
  `allow_env_overrides` cannot close them: they are only "closed" in a process that never sets them. For the same reason a host that sets
  variables at run time (Android: the app writes them with `setenv` from its settings or an `env.txt` before the core starts) reaches these
  five only if they are in the environment **before the library is loaded**; static initialisation runs when the shared object that
  contains nvnvk is loaded (`System.loadLibrary` on Android). Every other switch is read later and works when set before `Initialize`.
- Boolean switches differ in what counts as "on": some test only that the variable is set (`!= nullptr`), some require a non-empty value,
  some treat a leading `0` as off. The table says which.

## `Config` fields

`NvnVk::Config` is plain data, copied by `Initialize` (`include/nvnvk/config.h`):

| Field | Default | Meaning | Environment counterpart (the field wins) |
|---|---|---|---|
| `cache_dir` | empty | directory of the shader binary cache, the run summary and the default place of developer dump files | `NVNVK_CACHE_DIR` |
| `preferred_device_index` | -1 | physical device by enumeration order (Eden's GPU order: see [nvn-layer.md](nvn-layer.md#7-device-selection)); -1 = heuristic (discrete NVIDIA first) | `NVNVK_DEVICE` (the variable **overrides** the field) |
| `preferred_device_name` | empty | case-insensitive substring of the device name | `NVNVK_DEVICE` |
| `enable_validation` | false | enable `VK_LAYER_KHRONOS_validation` when installed | `NVNVK_VALIDATION=1` |
| `report_path` | empty | file the full text report is rewritten to every 5 s and at exit; empty = none | `NVNVK_NATIVE_REPORT` |
| `summary_path` | empty | run summary for bug reports; empty = `<cache dir>/last_run_summary.txt`, `"0"` = off | `NVNVK_SUMMARY` |
| `allow_env_overrides` | true | false = every `NVNVK_*` variable read through `GetEnv` after `Initialize` reads as unset (a closed configuration for embedders) | - |
| `nvn_sdk_version` | empty | the game's NVN SDK version (`"16.2.0"`; the host reads `NintendoSDK_NVN-x_y_z` from the guest's nnSdk); empty = unknown. Decides where builder state lives in `auto` mode | `NVNVK_BUILDER_STATE` (the variable **overrides** the choice) |

## Cache directory and temporary files

`CacheDir()` (`nvn_vk_env.cpp`) resolves the library's **state directory**, in this order:

1. `Config::cache_dir`, when not empty;
2. `$NVNVK_CACHE_DIR` (read through `GetEnv`, so it is ignored when `allow_env_overrides` is false);
3. `$XDG_CACHE_HOME/nvnvk`;
4. `$HOME/.cache/nvnvk`;
5. none (empty).

On **Android** an app process has no `XDG_CACHE_HOME`, and `HOME` is not the app's private directory (not verified in an app process), so
the host passes `Config::cache_dir` (for example the app's `getCacheDir()` path); it is the first rule, so nothing else is needed. Without it
the dump files fall back to `std::filesystem::temp_directory_path()`, which is `/tmp` (absent on Android) unless `TMPDIR` is set.

The directory holds the **shader binary cache** (`shaders/<host key>/`; the pipeline backend's shader records use a key of their own),
the pipeline backend's **pipeline cache** (`pipelines/<vendor>-<device>-<driver>-<pipelineCacheUUID>.bin`), `last_run_summary.txt` and
`previous_run_summary.txt`, and is where stall dumps (`watchdog_<pid>_<n>.txt`) go unless `NVNVK_WATCHDOG_DIR` says otherwise. A host
that wants a private location (for example a profile directory of its own) passes it as `Config::cache_dir`.

`StatePath(file)` is `<CacheDir()>/<file>`, and **when there is no cache directory `<temporary directory>/<file>`**, where the temporary
directory is `std::filesystem::temp_directory_path()`, i.e. **`$TMPDIR`** when set, else `/tmp`. The developer dump files that have a
default name (`nvn_native_trace.txt`, `nvn_timeline.bin`, and the watchdog dumps) use it, so **no developer dump file defaults to a fixed
name in `/tmp`**. Every other file switch (`NVNVK_TELEMETRY`, `NVNVK_FIRSTUSE`, `NVNVK_FRAME_LOG`, `NVNVK_PACING_LOG`, `NVNVK_PERF_LOG`,
`NVNVK_HITCH`, `NVNVK_WAITLOG`, ...) has **no default at all**: it takes the path you give it, and writes nothing without one. Point such
paths at a directory you own (for example under `$XDG_RUNTIME_DIR`), not at a predictable name in a shared `/tmp`.

Never commit or attach these files without reading them first: they can contain GPU and driver names, window-system environment and
(in call traces) guest addresses.

**No game or render thread writes these files itself.** Every file the library writes while a game runs goes through a background writer
thread (`src/nvn_vk_async_writer.h`): `NvnCacheIO` (shader cache records and `used.list`, 64 MiB queue), `NvnDiagIO` (summary, report,
telemetry, watchdog dumps, call trace, first-use, frame and pacing logs, 32 MiB) and `NvnDumpIO` (frame dumps, 1 GiB). A file system can
stall any write-side call for seconds (on btrfs `open(O_CREAT)`, `rename`, `unlink` and the mtime update of a plain `write` wait for the
running transaction commit); the writers absorb that. A queue that is full drops the write and counts it (`background file writers` in the
run summary and in watchdog dumps, `stores_dropped` in the program backend line, `CSV rows dropped` in the telemetry summary). At exit each
writer gets 2 s to finish, then it is abandoned, so a stuck disk never hangs the exit. The opt-in research recorders write from threads of
their own: `NVNVK_TIMELINE` (one detached thread, once), `NVNVK_HITCH` and `NVNVK_WAITLOG` (buffered in memory, written by their
sampler/flusher threads); `NVNVK_SAMPLE_PROF_OUT` is written when the report is built (statistics thread or exit).

## The switches

A name in the **File** column is the first file(s) under `src` that read it. "Any value" means the variable only has to be set.

### Output files, reports and traces

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_CACHE_DIR` | unset | `nvn_vk_env.cpp` | State directory (shader binary cache, run summary, default place of developer dump files). `Config::cache_dir` wins; see the directory rules below. |
| `NVNVK_NATIVE_REPORT` | unset | `nvnvk.cpp` | File the full text report is rewritten to every 5 s and at exit. `Config::report_path` wins. |
| `NVNVK_SUMMARY` | `<cache dir>/last_run_summary.txt` | `nvnvk.cpp` | Path of the always-on run summary for bug reports (the previous run is rotated to `previous_run_summary.txt` next to it); `0` disables it. `Config::summary_path` wins. |
| `NVNVK_NATIVE_TRACE_CALLS` | unset (off) | `nvnvk.cpp` | `<n>`: write the first n NVN calls with their registers to the call trace file. |
| `NVNVK_NATIVE_TRACE_ONLY` | unset (all functions) | `nvnvk.cpp` | Comma-separated function names the call trace is restricted to. |
| `NVNVK_NATIVE_TRACE_FILE` | `<cache dir or $TMPDIR>/nvn_native_trace.txt` | `nvnvk.cpp` | File of the call trace. |
| `NVNVK_TIMELINE` | unset (off) | `catalog/nvn_timeline.cpp` | `<seconds>`: record every NVN call (function, guest core, start, duration) and write the file once, that many seconds after the first call. |
| `NVNVK_TIMELINE_FILE` | `<cache dir or $TMPDIR>/nvn_timeline.bin` | `catalog/nvn_timeline.cpp` | File of the call timeline. |
| `NVNVK_DELAY` | unset | `catalog/nvn_timeline.cpp` | `<pattern>:<us>[:pre],...`: every call of a matching function additionally takes `<us>` microseconds of host time (busy wait up to 50 us, sleep above), after the call, or before it with `:pre`. Pattern: exact name, a prefix ending in `*`, or `*`. For latency experiments. |
| `NVNVK_CALL_PROFILE` | unset (off) | `nvnvk.cpp` | Any value: time spent inside each NVN handler, listed per function in the report. |
| `NVNVK_PERF_LOG` | unset (off) | `nvnvk.cpp` | `<file>`: per-interval counters of the draw path and the pacing, one line per interval. |
| `NVNVK_PERF_INTERVAL_MS` | 1000 (minimum 50) | `nvnvk.cpp` | Interval of `NVNVK_PERF_LOG`. |
| `NVNVK_FRAME_LOG` | unset (off) | `nvn_vk_window.cpp` | `<file>[,every=N][,w=W]`: every Nth present (default 1) the picture is downscaled on the GPU to W x W*9/16 (default W 320), read back as luma and appended to the file. The read-back waits for the frame, so it costs fps: for motion and pacing analysis, not for benchmarks. |
| `NVNVK_PACING_LOG` | unset (off) | `nvn_vk_window.cpp` | `<file>`: CSV of every present interval (`t_ms,dt_ms,mode,interval,shown,locked_vblanks`). |
| `NVNVK_TELEMETRY` | unset (off) | `nvn_vk_context.cpp`, `nvn_vk_firstuse.h` ... | `<file>` (not `0`): per-frame presentation CSV plus `<file>.summary.txt`. Also switches the first-use accounting on and asks for display-time feedback (present timing) when the device has it. Format: [pacing.md](pacing.md). |
| `NVNVK_FIRSTUSE` | unset (off) | `nvn_vk_firstuse.h` | `<file>`: log of first-use work (replay-FIFO jobs slower than the threshold, with the time per category, and the guest waits they caused). |
| `NVNVK_FIRSTUSE_MS` | 8 | `nvn_vk_firstuse.h` | Threshold of `NVNVK_FIRSTUSE` in milliseconds. |
| `NVNVK_FRAME_DUMP` | unset (off) | `nvn_vk_frame_dump.cpp` | `<dir>[,frame\|first-last,...]`: per-draw JSON and PNG dump of the chosen frames (default frame 180). Reading back stalls the GPU. |
| `NVNVK_FRAME_DUMP_TRIGGER` | unset | `nvn_vk_frame_dump.cpp` | `<file>`: the appearance of this file arms a dump of the next frames. If `NVNVK_FRAME_DUMP` is unset the dumps go next to the file. |
| `NVNVK_FRAME_DUMP_SAMPLED` | unset | `nvn_vk_draw.cpp` | Substring of `"WxH_FORMAT"` (for example `2048x2048_R8`): also dump the sampled textures whose name contains it. |
| `NVNVK_TEX_TRACE` | unset | `texture/backing/texture_backing_nvn.cpp` | Substring of `"WxH_FORMAT"`: log the content life-cycle events of matching textures. |
| `NVNVK_TEX_DEBUG` | unset (off) | `nvn_vk_draw.cpp` | Any value: log every sampled texture once (format, size, pool kind, offset, whether it needs an update, layout). |
| `NVNVK_DEBUG_COMPUTE` | unset (off) | `nvn_vk_draw.cpp` | Any value: log every compute dispatch with the shader hash and the bound storage-buffer slots. |
| `NVNVK_XFB_TRACE` | unset (off) | `nvn_vk_xfb.cpp` | Any value: compact event trace of transform-feedback captures (at most 400 lines). |
| `NVNVK_WAITLOG` | unset (off) | `diag/crit_trace.cpp` | `<file>`: critical-path trace (a lock-free per-thread event ring: guest kernel waits, scheduler switches, NVN calls, the layer's own waits). Format: `include/nvnvk/diag/crit_trace.h`. **Read through `GetEnv` at static initialisation (library load): not closed by `allow_env_overrides`, and must be set before the library is loaded.** |
| `NVNVK_WAITLOG_MAX_MB` | 3000 | `diag/crit_trace.cpp` | Size cap of the critical-path file in MiB; later records are dropped. Read like `NVNVK_WAITLOG`. |
| `NVNVK_PCSAMPLE` | unset (off) | `diag/crit_trace.cpp` | `<hz>` (needs `NVNVK_WAITLOG`): adds a guest-PC sampler for the JIT cores. Read like `NVNVK_WAITLOG`. |
| `NVNVK_HITCH` | unset (off) | `diag/hitch_log.cpp` | `<file>`: hitch detector: events (svc > 1 ms without a thread switch, shader-cache writes, the 5 s writers) and a per-thread / `/proc` sampler, on the frame timeline. Format: `include/nvnvk/diag/hitch_log.h`. **Read through `GetEnv` at static initialisation (library load): not closed by `allow_env_overrides`, and must be set before the library is loaded.** |
| `NVNVK_HITCH_MS` | 20 (minimum 5) | `diag/hitch_log.cpp` | Tick of the hitch sampler in milliseconds. Read like `NVNVK_HITCH`. |
| `NVNVK_SAMPLE_PROF` | 0 (off) | `nvn_vk_sampler_prof.cpp` | `<hz>`: statistical profiler of the replay thread (a POSIX timer on the thread's CPU clock stores the interrupted instruction pointer). |
| `NVNVK_SAMPLE_PROF_OUT` | unset | `nvn_vk_sampler_prof.cpp` | File the profiler histogram (with `/proc/self/maps`) is written to when the final report is built. |
| `NVNVK_GPU_PROFILE` | unset (off) | `nvn_vk_draw.cpp` | Any value: GPU timestamps around every render pass (needs valid timestamps on the queue). |
| `NVNVK_REPLAY_PROFILE` | unset (off) | `nvn_vk_draw.cpp` | Any value: scoped CPU timers of the replay (per command kind and draw section). |
| `NVNVK_ASYNC_IO` | on | `nvn_vk_async_writer.cpp` | `0`: every background writer runs its writes on the calling thread instead (the behaviour before 0.4.1: shader workers, the present path and the replay thread write files themselves). A/B and reproduction switch only. |
| `NVNVK_TEST_IO_DELAY_MS` | 0 | `nvn_vk_async_writer.cpp` | Test hook: every write of every background writer sleeps that many milliseconds first (a disk that stalls each write). |

### Watchdog

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_WATCHDOG` | on, stall threshold 8 s | `nvn_vk_watchdog.cpp` | `0` or `off`: no watchdog; a number above 1: the stall threshold in seconds (a stall = no frame presented for that long; at least 90 s before the first present). |
| `NVNVK_WATCHDOG_PROGRESS` | 90 | `nvn_vk_watchdog.cpp` | Seconds during which presents continue but the game creates no NVN object before a "not progressing" diagnosis is written; `0` = off. |
| `NVNVK_WATCHDOG_DIR` | cache directory, else `$TMPDIR` | `nvn_vk_watchdog.cpp` | Directory of `watchdog_<pid>_<n>.txt` dumps. |
| `NVNVK_WATCHDOG_TRIGGER` | unset | `nvn_vk_watchdog.cpp` | `<file>`: when it appears the watchdog writes a dump on demand and deletes the file. |
| `NVNVK_WATCHDOG_GDB` | off | `nvn_vk_watchdog.cpp` | Any value except `0`: also run `gdb -p` in batch mode and write the backtraces of all threads to `<dump>.gdb.txt`. |

### Device and Vulkan context

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_DEVICE` | unset | `nvn_vk_context.cpp` | `<index\|name substring>`: physical device selection; overrides `Config::preferred_device_index` / `preferred_device_name`. |
| `NVNVK_VALIDATION` | off | `nvn_vk_runtime.cpp` | `1`: enable `VK_LAYER_KHRONOS_validation` when installed (same as `Config::enable_validation`). |
| `NVNVK_ROBUSTNESS2` | on | `nvn_vk_context.cpp` | `0`: do not enable `robustBufferAccess2` (default: enabled when the device has it, so out-of-range buffer reads return 0 like Maxwell and uniform buffers are bound with their NVN size; measured on the reference machine: no GPU/CPU cost, no pixel change). |
| `NVNVK_POOL_AHB` | on | `nvn_vk_context.cpp` | Android only. `0`: do not enable `VK_ANDROID_external_memory_android_hardware_buffer`; pools that the host places in AHardwareBuffer blocks are mirrored instead of imported ([nvn-layer.md](nvn-layer.md#96-memory-pools)). Default: enabled when the device has it and lacks `VK_EXT_external_memory_host`. |
| `NVNVK_CANARY` | off | `nvn_vk_canary.cpp` | Any value except `0`: struct-body canary; detects guest writes into the opaque NVN structs ([nvn-layer.md](nvn-layer.md#4-memory-layout-of-guest-visible-structs)). |
| `NVNVK_BUILDER_STATE` | `auto` | `nvn_vk_builder_state.cpp` | Where builder state lives: `body` = inside the guest builder (within its measured real extent; follows a guest `memcpy` of the builder), `sidetable` = host copies keyed by the guest address (the old behaviour), `auto` = `body` when the NVN SDK the host reports (`Config::nvn_sdk_version`) has measured builder extents, else `sidetable` ([nvn-layer.md](nvn-layer.md#builder-state-side-tables-or-inside-the-guest-builder)). |
| `NVNVK_SRGB_COPY` | on | `nvn_vk_executor.cpp` | `0`: `nvnCommandBufferCopyTextureToTexture` between an sRGB and a linear colour format moves raw bytes (the old behaviour) instead of converting (decode the sRGB source / encode into the sRGB destination, through a scratch image of the sRGB format). |
| `NVNVK_ALPHA_TEST` | on | `nvn_vk_draw.cpp` | `0`: ignore the alpha test of the colour state (fragment shaders are not specialised with the compare + discard). |
| `NVNVK_ASYNC_SUBMIT` | off in the library | `nvn_vk_draw.cpp` | Any value not starting with `0`: replay `nvnQueueSubmitCommands` on the `NvnSubmit` thread. The reference host's launcher turns it on. |
| `NVNVK_GC_THREAD` | on | `nvn_vk_context.cpp` | `0`: destroy deferred Vulkan objects inline instead of on the `NvnGarbage` thread. |
| `NVNVK_FULL_BARRIERS` | off | `nvn_vk_texture.cpp` | `1`: `ALL_COMMANDS` barriers everywhere instead of precise stage/access masks. |
| `NVNVK_INPASS_QUERIES` | on | `nvn_vk_draw.cpp` | `0`: the old counter path (every reset/report ends the render pass). |
| `NVNVK_REC_FAST` | on | `nvn_vk_rwlock.h` | `0`: the pre-optimisation recording path. |
| `NVNVK_REPLAY_OPT` | all except `ClearLoad` | `nvn_vk_replay_opt.h` | Hex bit mask of the replay optimisations (`nvn_vk_replay_opt.h`); unset = default set. |
| `NVNVK_DRAW_CACHE` | off | `nvn_vk_draw.cpp` | `1`: exact draw caches on (no measurable gain was found); `verify`: on, and every hit is recomputed from scratch and compared. |
| `NVNVK_DESC_VERIFY` | off | `nvn_vk_draw.cpp` | Any value: every hit of the descriptor-set memo is recomputed and compared with the ring contents (counter `memo_mismatch` must be 0). |
| `NVNVK_DESC_RING` | unset | `program/program_device.cpp` | `sys`: keep the descriptor ring in cached system memory instead of the write-combined BAR (A/B experiment). |
| `NVNVK_PIPELINE_BACKEND` | auto | `nvn_vk_context.cpp` | Program backend: unset = shader objects when the device has `VK_EXT_shader_object`, VkPipelines otherwise; `1` = force the pipeline backend (desktop development of the Android path, [nvn-layer.md](nvn-layer.md#65-pipeline-backend)); `0` = shader objects only (no rendering without them). |
| `NVNVK_PIPELINE_GPL` | on | `nvn_vk_context.cpp` | Pipeline backend only. `0`: do not enable `VK_EXT_graphics_pipeline_library`; every pipeline is one monolithic `vkCreateGraphicsPipelines` (default: libraries + fast link when the device has the extension). |
| `NVNVK_PIPELINE_DYNAMIC` | `all` | `program/pipeline_cache.cpp` | Pipeline backend only. Which state the pipelines leave dynamic: `all` = every extended dynamic state 2/3 and vertex-input state the device has; `stock` = no EDS3 (what the Thor's stock Adreno driver offers); `core` = Vulkan 1.3 core dynamic state only (static vertex input too). The rest is part of the pipeline key. Unknown values warn and use `all`. |
| `NVNVK_PIPELINE_CACHE` | on | `program/pipeline_cache.cpp` | Pipeline backend only. `0`: no `<cache dir>/pipelines/*.bin` file (the `VkPipelineCache` still serves the run). Default: loaded at start, written by a background thread every 30 s while new pipelines appear and at shutdown. |
| `NVNVK_FULL_RESOLUTION` | off | `nvn_vk_draw.cpp` | `1`: every GPU timestamp counter report reads the same value, i.e. the guest measures 0 GPU time, so a title that scales its resolution from measured GPU time stays at full resolution. |
| `NVNVK_ANISO_FORCE` | unset (the game's own value) | `nvn_vk_texture.cpp` | `<ratio>`: anisotropic filtering of every trilinear/bilinear mip-mapped colour sampler at least at that ratio. |
| `NVNVK_STAGING_ARENA` | on | `texture/texture_content.cpp` | `0`: one allocation per staging surface instead of 32 MiB arena chunks. |
| `NVNVK_STREAM_FLUSH_US` | 1000 | `nvn_vk_executor.cpp` | Streaming submission: while a long replay runs, the open command buffer is submitted to the GPU between passes whenever this many microseconds passed since the last submit; `0` turns it off. |

### Textures and write tracking

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_TEX_THREADS` | min(hardware threads, 8) | `texture/thread_pool.cpp` | Total threads of the CPU block-linear task pool (at least 1). |
| `NVNVK_TEX_PREWARM` | on | `texture/backing/texture_backing_nvn.cpp` | `0`: register a new texture pool's pages with the write tracker lazily instead of on the `NvnPrewarm` thread. |
| `NVNVK_TEX_AUDIT` | off | `texture/backing/texture_backing_nvn.cpp` | Any value: once per present, re-read the guest memory of textures believed clean and compare with a fresh CPU de-swizzle (counter `stale` must be 0). |
| `NVNVK_TEX_AUDIT_MS` | 500 | `texture/backing/texture_backing_nvn.cpp` | Minimum interval per texture between audits, ms. |
| `NVNVK_TEX_AUDIT_MIN_KB` | 0 | `texture/backing/texture_backing_nvn.cpp` | Skip textures smaller than this (each audit is a synchronous GPU read-back). |
| `NVNVK_DEPTH_CONVERT_U32` | off (automatic) | `texture/depth_convert.cpp` | `1`: force the 32-bit depth/stencil conversion kernel (`texture/shaders/depth_convert_u32.comp`). It is chosen automatically when the device lacks `shaderInt64`, `storageBuffer8BitAccess` or `shaderInt8` (Qualcomm 1.3.128: no int64; Turnip 26: no 8-bit storage); the results are the same bit for bit (`tests/units/test_depth_convert.cpp` passes with both kernels). |
| `NVNVK_WT_HOT` | `4,0,8` | `nvnvk.cpp` | `off` or `F,S,C`: hot-page demotion of the write tracker: F faults per frame or S consecutive frames with a fault (0 = off) demote a page to content hashing; C quiet frames promote it back. |
| `NVNVK_HOST_WRITE_HOOK` | on | `nvnvk.cpp` | `0`: ignore `OnHostWrite` / `OnRemap` (host-side guest writes stay invisible to the tracker; measurement only). |
| `NVNVK_HOST_WRITE_LOG` | off | `nvnvk.cpp` | `<min bytes>`: log host writes of at least that size. |
| `NVNVK_HOST_WRITE_SELFTEST` | off | `nvnvk.cpp` | `<seconds after start>`: prove inside the running program that a write through `Host::HostWriteBlock` into a live texture reaches the tracker. |

### Shader translation and cache

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_SHADER_CACHE` | on | `program/program_backend.cpp` | `0`: no on-disk shader binary cache. |
| `NVNVK_CACHE_SEED` | unset | `program/shader_cache.cpp` | Colon-separated directories; when the shader cache directory is still empty, compatible entries are copied from them once. |
| `NVNVK_SHADER_THREADS` | `clamp(hardware threads / 4, 2, 4)` | `program/program_backend.cpp` | Foreground translation threads (`NvnShaderFg`), 1..64. |
| `NVNVK_SHADER_BG_THREADS` | 2 | `program/program_backend.cpp` | Background translation threads (`NvnShaderBg`, nice 19), 0..16; 0 = the foreground threads do the bulk work too. |
| `NVNVK_SHADER_EAGER` | `stored` | `program/program_backend.cpp` | Bulk warm-up policy of never-used shaders: `stored` (translate into the disk cache only), `used`, `all` (every blob stays resident: about 190 KiB of driver memory per shader object) or `none`. |
| `NVNVK_SHADER_USED_LIST` | on | `program/program_backend.cpp` | `0`: do not persist / prefetch the list of used shader variants. |
| `NVNVK_SHADER_LOG` | off | `program/program_backend.cpp` | Any value: one log line per realised shader variant. |
| `NVNVK_SHADER_WAIT` | block | `nvn_vk_draw.cpp` | `skip`: a draw whose shader is not realised yet is skipped instead of waiting (no stall; the geometry pops in later). |
| `NVNVK_SHADER_WAIT_LOG_MS` | 10 | `program/program_backend.cpp` | A draw that waited longer than this logs the cause; `0` = never. |
| `NVNVK_SHADER_SLOW_MS` | 0 | `program/shader_manager.cpp` | Test hook: every urgent or prefetch translation job takes this many milliseconds longer. |
| `NVNVK_SHADER_BIND_HINT` | on | `program/shader_manager.cpp` | `0`: do not queue the default variant at prefetch priority when a program bind is recorded. |
| `NVNVK_SHADER_FINISH_FIRST` | on | `program/shader_manager.cpp` | `0`: store the driver binary in the disk cache before a finished shader variant is released to the draw that waits for it (default: the draw does not wait for the disk write). |
| `NVNVK_SHADER_STORE_QUEUE_MB` | 64 | `program/shader_cache.cpp` | Bound of the shader-cache records waiting for the `NvnCacheIO` writer; a store that does not fit is dropped (`stores_dropped`) and the shader is translated again next session. |
| `NVNVK_TEST_STORE_DELAY_MS` | 0 | `program/shader_cache.cpp` | Test hook: every shader-cache record write sleeps that many milliseconds first (with `NVNVK_ASYNC_IO=0` the sleep is on the shader workers, which reproduces the 0.4.0 freeze on a slow disk). |

### Presentation and pacing

| Variable | Default | File | Meaning |
|---|---|---|---|
| `NVNVK_PRESENT` | `auto` (what the host says) | `nvnvk.cpp` | `fifo`, `relaxed`, `mailbox`, `immediate`, `unlimited`, `game` or `auto`: present policy, overriding `Host::GetPresentPolicy`. |
| `NVNVK_UNLIMITED_AFTER_S` | 0 | `nvnvk.cpp` | With `NVNVK_PRESENT=unlimited`: switch to unlimited only this many seconds after the first query (measurement runs; one title needed a paced boot). |
| `NVNVK_PACING` | `grid` | `nvn_vk_context.cpp`, `nvn_vk_window.cpp` | `grid`, `timed` or `quantised`: the pacing policy ([pacing.md](pacing.md)). |
| `NVNVK_PRESENT_TIMING` | off | `nvn_vk_context.cpp` | `1`: the old name of `NVNVK_PACING=timed` (also asks for display-time feedback). |
| `NVNVK_PRESENT_TIMING_LEAD_MS` | 0 (one refresh period) | `nvn_vk_window.cpp` | Lead of the `timed` policy's display target time. |
| `NVNVK_PACE_LEAD_MS` | 0 (0.65 refresh periods) | `nvn_vk_window.cpp` | Lead of the `quantised` policy: `vkQueuePresentKHR` is called this long before the target vblank. |
| `NVNVK_PACE_BUFFER_MS` | 1 | `nvn_vk_window.cpp` | Standing slack between "frame ready" and its present call. |
| `NVNVK_PACE_CATCHUP` | on | `nvn_vk_window.cpp` | `0`: no catch-up debt after a late frame (the old behaviour). |
| `NVNVK_PACE_CATCHUP_FRAMES` | 2 | `nvn_vk_window.cpp` | Largest catch-up debt, in frames. |
| `NVNVK_VRR` | `auto` | `nvn_vk_window.cpp` | `1` / `0`: force the variable-refresh assumption; otherwise detected from the display times. |
| `NVNVK_REFRESH_HZ` | 0 (the window system's value) | `nvnvk.cpp` | Overrides the display refresh rate (tests, VRR panels reporting their maximum). |
| `NVNVK_PRESENT_FILTER` | linear | `nvn_vk_window.cpp` | `nearest`: nearest-neighbour blit when the window is smaller than the game image. |
| `NVNVK_FORCE_INTERVAL` | 0 (the game's value) | `nvn_vk_window.cpp` | `n >= 1`: the present interval the layer uses instead of what the game passes to `nvnWindowSetPresentInterval`. |
| `NVNVK_FORCE_INTERVAL_VISIBLE` | off | `nvn_vk_window.cpp` | `1`: `nvnWindowGetPresentInterval` also returns the forced interval. |
| `NVNVK_NO_ACQUIRE_PACING` | off | `nvn_vk_window.cpp` | Any value: do not pace `nvnWindowAcquireTexture` (A/B switch). |
| `NVNVK_GUEST_SLEEP` | on | `nvn_vk_sync.cpp`, `nvn_vk_window.cpp` | Default: `nvnSyncWait` and acquire pacing waits longer than one 60 Hz period sleep the guest thread in the host's kernel (`Host::DeferGuestSleep` / `DeferGuestRetry`, see [hosting.md](hosting.md#38-guest-scheduling-deferguestsleep-and-deferguestretry)), except for a guest thread that keeps resuming late from them (its waits stay on the host for 10 s, `GuestWait::Policy`). `0`: both wait on the host thread of the emulated core (the behaviour before 0.4.0); `pace` / `sync`: only that wait sleeps; `always`: both sleep without the policy. No effect when the host does not implement the calls. |
| `NVNVK_BOOT_PACE_MS` | 12000 | `nvn_vk_pace_test.cpp`, `nvn_vk_window.cpp` | For this long after the first acquire the acquire grid is never shorter than the 30 fps one (a boot protection needed by one title); `0` = off. |
| `NVNVK_BOOT_PACE_TEXTURES` | 0 | `nvn_vk_window.cpp` | `n > 0`: the boot protection also ends `NVNVK_BOOT_PACE_AFTER_MS` after the game has created `n` textures (whichever comes first); `0` = time only. |
| `NVNVK_BOOT_PACE_AFTER_MS` | 1000 | `nvn_vk_window.cpp` | Delay after the `NVNVK_BOOT_PACE_TEXTURES` count is reached. |
| `NVNVK_LOAD_PACE_RATE` | 30 | `nvn_vk_window.cpp` | Object creations per second above which a CPU-saturated host is treated as loading; `0` = off. |
| `NVNVK_LOAD_PACE_PSI` | 10 | `nvn_vk_window.cpp` | CPU pressure (PSI `some` avg10, percent) needed for the load pacing; `0` = ignore the pressure. |
| `NVNVK_LOAD_PACE_HOLD_MS` | 2500 | `nvn_vk_window.cpp` | How long the 30 fps acquire grid is held after the last loading interval. |
| `NVNVK_BENCH_NOPRESENT` | off | `nvn_vk_window.cpp` | Benchmark only: `1` = no swapchain acquire / present at all; any other value is a path: presents are skipped from the moment that file exists. |
| `NVNVK_SIM_VBLANK_HZ` | unset | `nvn_vk_window.cpp` | `>= 20`: a VIRTUAL fixed-refresh display feeds the pacing logic (test rig). |
| `NVNVK_PACING_TEST` | off | `nvn_vk_context.cpp`, `nvn_vk_window.cpp` | Any value except `0`: asks for display-time feedback (the reference host's `--pacing-test` sets it). |
| `NVNVK_PACE_TEST_JITTER_MS` | 0 | `nvn_vk_pace_test.cpp` | Synthetic pacing test: random wake-up jitter added to every frame. |

### Other process variables read

| Variable | Default | File | Meaning |
|---|---|---|---|
| `HOME` | - | `nvn_vk_env.cpp` | Last fallback of the cache directory (`$HOME/.cache/nvnvk`). |
| `XDG_CACHE_HOME` | - | `nvn_vk_env.cpp` | Cache directory `$XDG_CACHE_HOME/nvnvk` when set. |
| `XDG_CURRENT_DESKTOP` | - | `nvn_vk_window.cpp` | Telemetry metadata only (compositor name). |
| `HYPRLAND_INSTANCE_SIGNATURE` | - | `nvn_vk_window.cpp` | Telemetry metadata only (compositor name). |

---

*Sources: grep and review of `GetEnv`/`getenv` in src (nvn_vk_env.{h,cpp}, nvnvk.cpp, the files of diag/, nvn_vk_window.cpp, nvn_vk_context.cpp, nvn_vk_draw.cpp, nvn_vk_watchdog.cpp, the files of program/ and texture/, catalog/nvn_timeline.cpp); include/nvnvk/config.h*
