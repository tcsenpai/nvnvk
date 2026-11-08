<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Building, testing and maintaining nvnvk

How to build the library on its own, how to run its tests, how to use it as a subdirectory of a host project, and the maintenance
procedures (updating the vendored shader recompiler, regenerating generated files). Claims are labelled **[code]** (read from the CMake
files) or **[measured]** (run on the machine named in the text).

Contents: [1. Requirements](#1-requirements) · [2. Standalone build](#2-standalone-build) · [2a. Cross build for Android](#2a-cross-build-for-android-arm64) · [3. CMake options](#3-cmake-options) ·
[4. Offline builds and the dependency cache](#4-offline-builds-and-the-dependency-cache) · [5. Running the tests and benchmarks](#5-running-the-tests-and-benchmarks) ·
[6. Using nvnvk as a subdirectory](#6-using-nvnvk-as-a-subdirectory) · [7. Updating the vendored recompiler](#7-updating-the-vendored-recompiler) ·
[8. Regenerating generated files](#8-regenerating-generated-files) · [9. Maintainer tools](#9-maintainer-tools)

## 1. Requirements

| Need | Version | Notes |
|---|---|---|
| Operating system | Linux x86-64; Android arm64 as a cross build ([section 2a](#2a-cross-build-for-android-arm64)) | the write tracker uses `mprotect` and `SIGSEGV`, the watchdog reads `/proc` |
| C++ compiler | C++20 | verified only with **GCC 16.2.1** (host) and the clang of **NDK r28c** (Android cross build); other compilers and versions are untested |
| CMake | 3.28 or newer for the standalone (fetching) build | `CMakeLists.txt` itself declares 3.22 as the minimum and stops with a message when `NVNVK_FETCH_DEPS=ON` and CMake is older than 3.28 |
| Boost | headers only, 1.81 or newer (`container`, `intrusive`, `unordered`) | a system package; needed by the vendored shader recompiler |
| Vulkan loader | `libvulkan` at run time | not linked: opened with `dlopen` when the host passes no `Config::vulkan_get_instance_proc_addr` (`src/nvn_vk_dispatch.h`) |
| Vulkan platform headers | X11 and Wayland | for the window-system integration (`src/window_surface.cpp`) |
| Python 3 | any recent 3 | only for the generators in `tools/`; a normal build does not need it |
| Ninja | optional | the commands below use it, `-G "Unix Makefiles"` works as well |
| SPIR-V Tools (`spirv-val`) | optional | used by a maintainer check only |
| Network | for the first configure | the pinned sources are downloaded; see [section 4](#4-offline-builds-and-the-dependency-cache) for the offline layout |

At run time the library needs a Vulkan 1.3 device with specific features and extensions; they are listed, with what happens without them, in
[nvn-layer.md](nvn-layer.md#6-vulkan-requirements). The GPU tests need such a device; without one they are skipped.

Fetched automatically (pinned by version and SHA-512, [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#3-fetched-at-build-time-not-stored-in-this-repository)):
Vulkan-Headers v1.4.345, SPIRV-Headers vulkan-sdk-1.4.341.0, sirit v1.0.5 (the eden-emulator fork), fmt 12.1.0, VulkanMemoryAllocator
v3.3.0 and, for the tests, Catch2 v3.13.0. There are no git submodules.

## 2. Standalone build

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -L cpu          # the tests that need no GPU
ctest --test-dir build -L gpu          # the tests that need a Vulkan 1.3 device; they skip cleanly (exit 77) without one
```

This builds the static library `nvnvk` (alias `nvnvk::nvnvk`), `nvnvk_diag` (the std-only diagnostics), the vendored shader recompiler
(`nvnvk_shader_recompiler`) and the two test executables. A host links `nvnvk::nvnvk`; see [hosting.md](hosting.md) for what the host must
provide. The default provider of a standalone build is `vendored` **[code]**: Eden's recompiler is compiled from
`third_party/eden-shader-recompiler/` and nothing has to be installed besides the system packages of section 1.

## 2a. Cross build for Android (arm64)

The library and both test executables cross-build with the Android NDK **[measured: NDK r28c 28.2.13676358 and r27c 27.2.12479018, API 33,
on Fedora 44]**; Eden's Android app uses r28 (`src/android/app/build.gradle.kts`, `ndkVersion`). Neither NDK's libc++ has
`std::atomic_ref`: the code uses `NvnVk::AtomicRef` (`src/nvn_vk_atomic_ref.h`), which falls back to the `__atomic` builtins there. libc++
also changes the size of one recompiler structure, which the canary knows ([section 7](#7-updating-the-vendored-recompiler)).

```sh
NDK=$HOME/Android/Sdk/ndk/28.2.13676358
cmake -S . -B build-android -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 \
      -DBoost_DIR=<dir with a BoostConfig.cmake for headers only, see below>
cmake --build build-android -j6
```

- **Vulkan:** nothing is linked. The library loads every command through the `vkGetInstanceProcAddr` the host passes in
  `Config::vulkan_get_instance_proc_addr` (nvn-native's Android frontend passes the one of the driver it loaded with libadrenotools, so a
  custom Turnip is used), or through the platform loader `libvulkan.so` opened at run time. Test binaries run on a device use the latter,
  i.e. the **system driver**.
- **Boost** (headers only, for the vendored recompiler): the NDK has none, and pointing CMake at the host's `/usr/include` would mix the
  host's C library headers into the sysroot. Give it a directory that holds only `include/boost` (a symlink to the host's
  `/usr/include/boost` works: the headers are portable) and a `BoostConfig.cmake` that defines `Boost::headers` as an `INTERFACE IMPORTED`
  target with that include directory (plus a `BoostConfigVersion.cmake` reporting the version, >= 1.81).
- **What differs on arm64 [code]:** the block-linear 16-byte kernel (`CpuConvertOptions::Impl::Sse2`) is built with NEON, the AVX2 kernel
  is not built (`CpuHasAvx2()` is false), no x86 header is included; stacks are captured with `backtrace(3)` from Bionic (API >= 33) or
  `<unwind.h>` below that; the background writers skip `ioprio_set`; the window is `WindowInfo::Type::Android` (`VK_KHR_android_surface`).
- **Running the tests on a device:** the executables link libc++ statically (the NDK default), so they run from `/data/local/tmp` without
  other files. The test data are found through environment variables that override the compiled-in source-tree paths:

```sh
adb shell mkdir -p /data/local/tmp/nvnvk-tests
adb push build-android/tests/nvn_tests build-android/tests/nvn_gpu_tests /data/local/tmp/nvnvk-tests/
adb push tests/data /data/local/tmp/nvnvk-tests/data
adb push src/nvn_vk_register.inc /data/local/tmp/nvnvk-tests/src/nvn_vk_register.inc     # only for the glue GPU test
adb shell 'cd /data/local/tmp/nvnvk-tests && NVN_TEST_DATA_DIR=$PWD/data ./nvn_tests'
adb shell 'cd /data/local/tmp/nvnvk-tests && NVN_TEST_DATA_DIR=$PWD/data NVN_VK_SRC_DIR=$PWD/src ./nvn_gpu_tests'
```

## 3. CMake options

Defaults are given for a standalone build (nvnvk is the top-level project) and for use as a subdirectory **[code: `CMakeLists.txt`]**.

| Option | Standalone | As a subdirectory | Meaning |
|---|---|---|---|
| `NVNVK_SHADER_RECOMPILER_PROVIDER` | `vendored` | `host` | where the shader recompiler comes from: `vendored` = the byte-exact Eden snapshot in `third_party/eden-shader-recompiler` is compiled into the nvnvk build (target `nvnvk_shader_recompiler`); `host` = the parent project provides the target named by `NVNVK_RECOMPILER_TARGET` |
| `NVNVK_RECOMPILER_TARGET` | `shader_recompiler` (set to `nvnvk_shader_recompiler` by the vendored provider) | `shader_recompiler` | name of the recompiler target the library links |
| `NVNVK_FETCH_DEPS` | ON | OFF | fetch the pinned third-party sources (`cmake/NvnvkDeps.cmake`); OFF = use the parent's targets and system packages (`Vulkan::Headers`, `GPUOpen::VulkanMemoryAllocator`, `fmt::fmt`, Catch2 3) |
| `NVNVK_DEPS_DIR` | empty | empty | directory of pre-downloaded sources for offline builds (CMake variable or environment variable, [section 4](#4-offline-builds-and-the-dependency-cache)) |
| `NVNVK_VMA_IMPLEMENTATION` | ON | OFF | compile the VulkanMemoryAllocator implementation unit into the library; it must exist **exactly once per process** |
| `NVNVK_BUILD_TESTS` | ON | OFF | the Catch2 tests (`tests/`), ctest labels `cpu`, `gpu`, `nvn` |
| `NVNVK_BUILD_BENCHMARKS` | OFF | OFF | the micro-benchmarks (not run by ctest) |
| `NVNVK_DIAG_ONLY` | OFF | OFF | define only the `nvnvk_diag` target and return |

Targets: `nvnvk`, `nvnvk_diag`, aliases `nvnvk::nvnvk` and `nvnvk::diag`, `nvnvk_shader_recompiler` (vendored provider), and
`nvnvk_recompiler_canary` (an `EXCLUDE_FROM_ALL` object library: the layout canary of [section 7](#7-updating-the-vendored-recompiler)).

Compile flags: the library uses `-Wall -Wextra -Wno-conversion -Wno-shadow`; the vendored recompiler is built with `-w` (third-party code,
built as upstream builds it minus the warnings). Position-independent code is **not** forced ([hosting.md](hosting.md#4-cmake-integration), rule 7).

## 4. Offline builds and the dependency cache

By default FetchContent downloads each dependency as the GitHub tag archive and checks its SHA-512. To build without network access, put the
unpacked sources in a directory laid out as `<lowercase name>/<version>/` and point `NVNVK_DEPS_DIR` at it, either as a CMake variable or as an
environment variable:

```text
$NVNVK_DEPS_DIR/
  vulkanheaders/v1.4.345/                    (contains CMakeLists.txt)
  spirv-headers/vulkan-sdk-1.4.341.0/
  sirit/v1.0.5/
  fmt/12.1.0/
  vulkanmemoryallocator/v3.3.0/
  catch2/v3.13.0/                            (only with NVNVK_BUILD_TESTS=ON)
```

```sh
NVNVK_DEPS_DIR=$HOME/nvnvk-deps cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
# or: cmake -S . -B build -DNVNVK_DEPS_DIR=$HOME/nvnvk-deps ...
```

An entry is used when `<dir>/<name>/<version>/CMakeLists.txt` exists; the entries that are missing are downloaded, so a partial cache works.
The CMake output says for each dependency whether it came from the directory or will be downloaded. The archives are the ones
`https://github.com/<owner>/<repo>/archive/<version>.tar.gz` serves; verify them against the SHA-512 values in `cmake/NvnvkDeps.cmake`
before trusting a cache you did not make yourself (a directory is **not** hash-checked). A dependency whose target already exists (a parent
project that provides it) is not fetched at all.

## 5. Running the tests and benchmarks

Every test case is registered separately with ctest (one process per case, so the `mprotect`-based write-tracker tests cannot interfere with each
other). Labels are regular expressions for `ctest -L` **[code: `tests/CMakeLists.txt`]**:

| Label | What | Needs |
|---|---|---|
| `cpu` (`nvn-cpu`) | pure, synthetic, deterministic tests: block-linear layouts, ASTC reference, TIC/TSC, dirty plans, write tracker, barrier logic, pacing model, program ABI | no GPU, no network, no game data |
| `gpu` (`nvn-gpu`) | tests that create a Vulkan device: GPU de-swizzle, ASTC decode, texture backing, program backend, executor, glue | a Vulkan 1.3 device with the layer's required features |
| `nvn` | both of the above | |

- **Skipped, not failed.** Without a usable device every GPU test reports SKIPPED with the reason, the process prints one clear line and exits
  with status **77**, which ctest shows as "Skipped" (`SKIP_RETURN_CODE`). A skipped run proves nothing about the GPU paths.
- **`NVNVK_TEST_DEVICE=<name substring|index>`** selects the physical device for the GPU tests (it is passed to the library as `NVNVK_DEVICE`; unset, the library's own device heuristic applies, see [nvn-layer.md](nvn-layer.md#7-device-selection)).
- **`NVNVK_VALIDATION=1`** enables `VK_LAYER_KHRONOS_validation` (when the layer is installed) for the GPU tests; run the GPU tests with it whenever a change touches
  recording, barriers or presentation. For synchronization validation also set `VK_LAYER_VALIDATE_SYNC=1` ([testing.md](testing.md#51-validation-layer-and-synchronization-validation)).
- On a machine with several GPUs, pick one explicitly, for example `NVNVK_TEST_DEVICE=NVIDIA ctest --test-dir build -L gpu`.
- What the tests cover, what they cannot show, and the procedures that need a game: [testing.md](testing.md).

**Benchmarks** (`-DNVNVK_BUILD_BENCHMARKS=ON`): `bench_block_linear`, `bench_astc`, `bench_write_tracker` and `bench_call_boundary` are plain
executables in the build tree, not registered with ctest. Treat a number as meaningful only with its conditions (hardware, driver, run count,
spread); see [performance.md](performance.md) and [CONTRIBUTING.md](../CONTRIBUTING.md#code-and-commits).

## 6. Using nvnvk as a subdirectory

A host that already has a CMake build adds nvnvk with `add_subdirectory` and links `nvnvk::nvnvk`:

```cmake
set(NVNVK_SHADER_RECOMPILER_PROVIDER host CACHE STRING "" FORCE)   # the parent provides the recompiler target
set(NVNVK_VMA_IMPLEMENTATION OFF CACHE BOOL "" FORCE)              # the parent already contains VMA's implementation
set(NVNVK_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/nvnvk)
target_link_libraries(my_host PRIVATE nvnvk::nvnvk)
```

What the parent has to provide, with `NVNVK_FETCH_DEPS=OFF` (the default as a subdirectory) **[code]**:

- the targets `Vulkan::Headers` (or a CMake that finds Vulkan), `GPUOpen::VulkanMemoryAllocator` (or the `VulkanMemoryAllocator` CMake package),
  `fmt::fmt`, Threads; Catch2 3 only when the parent builds the tests (the Vulkan loader is not linked: section 1);
- with provider `host`: a target named by `NVNVK_RECOMPILER_TARGET` (default `shader_recompiler`) that builds **Eden's** (or yuzu's)
  `src/shader_recompiler`, defined by the end of the configure step (CMake checks it then). The library compiles against that target's
  headers, so the recompiler's layout must match the canary of section 7. nvn-native does exactly this;
- with provider `vendored` inside a parent: do not. CMake refuses it when a target named `common` or `shader_recompiler` exists, because the
  recompiler must be defined **exactly once per program** (two copies of `Shader::` violate the one-definition rule, and the stand-in headers
  in `src/compat/shim/common/` would shadow the parent's own `common/*.h`). A parent without a recompiler may use `vendored` with
  `NVNVK_FETCH_DEPS=ON`, or provide sirit and Boost itself.

**`NVNVK_VMA_IMPLEMENTATION`** (VulkanMemoryAllocator is header-only; exactly one translation unit of a process contains its implementation):
ON compiles `src/nvn_vk_vma.cpp` into nvnvk (with `VMA_STATIC_VULKAN_FUNCTIONS 0` and `VMA_DYNAMIC_VULKAN_FUNCTIONS 1`); OFF when the parent
has its own. Two implementations fail at link time, none fails with unresolved `vma*` symbols. If the parent defines it, it needs the same two
settings. More rules and the host contract: [hosting.md](hosting.md#4-cmake-integration).

## 7. Updating the vendored recompiler

`third_party/eden-shader-recompiler/` is a byte-exact copy of Eden's `src/shader_recompiler` (SPIR-V subset) and eight `src/common/` headers
(commit and file count: `SYNC.md`; checksums: `MANIFEST.sha256`; explanation: `NOTICE.md`). Never edit a file in it by hand. To move to another Eden commit:

```sh
tools/maintainer/sync-recompiler.sh /path/to/eden-checkout [<commit>]     # default: the checkout's HEAD
```

What the script does **[code]**: reads the files with `git archive` (the checkout's working tree is not touched), drops `backend/glsl`,
`backend/glasm` and the upstream `CMakeLists.txt`, checks that every `common/...` header the recompiler includes is either copied or
stood in for by `src/compat/shim/common/`, replaces the directory contents, rewrites `SYNC.md` and `MANIFEST.sha256`, and builds the **canary**.

The canary is the CMake target `nvnvk_recompiler_canary`: it compiles only `src/program/shader_translator_adapter.cpp`, whose `static_assert`s
pin `sizeof` and the member count of three recompiler structures (current values: `Shader::Profile` 104 bytes / 72 members,
`Shader::HostTranslateInfo` 56 / 19, `Shader::RuntimeInfo` 5328 / 18 with libstdc++ and 5304 / 18 with libc++, the Android NDK's: the
standard containers inside it differ in size). The procedure after a sync:

1. If the script reports a missing `common/` header, add it to `COMMON_FILES` in the script (verbatim copy) or write a shim in
   `src/compat/shim/common/` (ours), then re-run.
2. If the canary fails, upstream added or changed a member. Read it in `ShaderTranslatorAdapter::FillProfile` / `FillRuntimeInfo`: the member must be assigned **on
   purpose** (a value the nvnvk translator needs), not left zero. Then update the asserted numbers and re-run the canary.
3. If the compile fails on a `Settings::values` field, add the field to `src/compat/shim/common/settings.h` with the value nvnvk needs
   ([src/compat/README.md](../src/compat/README.md)).
4. Build everything and run `ctest -L cpu`, then the GPU tests (`-L gpu`) where a device exists: they translate real programs through the recompiler.
5. Recount the licences with the command in `third_party/eden-shader-recompiler/NOTICE.md`, update
   [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#11-the-vendored-shader-recompiler-third_partyeden-shader-recompiler) if a new identifier or holder appears
   (every identifier needs a text in `LICENSES/`), and record the sync in [CHANGELOG.md](../CHANGELOG.md).

## 8. Regenerating generated files

Some sources are generated and committed, so a normal build needs none of the generators: the NVN catalogue and dispatch glue, the format
tables, the device-info table, the SPIR-V of the texture shaders and the ASTC test vectors. The inputs, outputs and commands of every generator, and
`tools/regen-check.sh` (regenerate into a temporary directory and compare with the tree), are in [tools/README.md](../tools/README.md). The
catalogue generators need a checkout of [nnheaders](https://github.com/open-ead/nnheaders) that you supply (`--nnheaders DIR`); it has no licence
file and is never stored here ([LEGAL.md](../LEGAL.md#the-nvn-function-catalogue-and-nnheaders)).

```sh
python3 tools/gen_nvn_catalog.py --nnheaders /path/to/nnheaders
python3 tools/gen_nvn_vk_api.py  --nnheaders /path/to/nnheaders
tools/regen-check.sh --nnheaders /path/to/nnheaders       # must report no difference
```

## 9. Maintainer tools

| Tool | Purpose |
|---|---|
| `tools/maintainer/sync-recompiler.sh` | update the vendored recompiler (section 7) |
| `tools/check-release.sh` | publication-hygiene gate: SPDX headers and licence texts, personal paths, game-data patterns, links, vendored-checksum check; see [CONTRIBUTING.md](../CONTRIBUTING.md#running-the-release-check) |
| `tools/maintainer/make_nvnvk_repo.sh <source-tree> <new-dir>` | builds the git history of a fresh repository from a prepared tree (used once, for the first release) |
