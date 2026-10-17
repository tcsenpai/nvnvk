<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Testing

This page explains how the project is tested, which tests anybody can run (no game, no keys, no GPU required for most), which checks need a real game and are for maintainers only, and what each check can and cannot tell you.

**Two scopes.** The project is split into the NVN->Vulkan **layer** (the library `nvnvk`, this repository) and the **Eden side**: the reference host `nvn-native` (a separate repository that embeds the layer: core, JIT, launcher, game-profile and game-pack machinery), on which per-game repositories (for example za-nvn) build their game executables. This page covers both because the Eden-side checks exercise the layer: every section is tagged **[layer]** or **[Eden side]** (or both), and sections 2, 3 and 11 list the two scopes separately. The procedures that need a game were run with the za-nvn game executable on nvn-native. The layer tests depend only on the layer's own code, Catch2, fmt and the shader recompiler (vendored in `third_party/eden-shader-recompiler/`, or the target the host provides: `NVNVK_RECOMPILER_TARGET`, default `shader_recompiler`).

> **Paths:** the CMake files are the source of truth: `CMakeLists.txt` (options, `NVNVK_BUILD_TESTS`) and `tests/CMakeLists.txt` (layer tests) in this repository; for the Eden side `nvn-native: src/tests/CMakeLists.txt` (hooks the layer tests in and holds the game-profile test) and `nvn-native: src/tests/jit_litmus/CMakeLists.txt`. In the **[Eden side]** sections a path without a prefix is relative to the nvn-native tree. If a name below does not exist in your tree, grep those files.

Labels: **[measured]** = observed in a run described in the sources; **[inferred]** = argued, not observed; **[unverified]** = not run.

## 1. Ground rules

1. **The default test set needs no game.** Everything in CI-style runs (`ctest -L cpu`, `tools/check-release.sh`) uses synthetic data generated or committed in the tree. No game file, key, firmware, save, shader dump, texture dump or screenshot is needed or allowed.
2. **User dumps never go into git.** Two tests can use real data and both read a directory **you** name through an environment variable and skip themselves cleanly when it is absent: the real-texture test (`TEXTURE_REAL_DIR`) and the shader-dump translation test (`NVNVK_TEST_SHADER_DUMPS`, section 4.1). The data stays on your disk. `tools/check-release.sh` is the safety net that fails on game-derived data, keys, personal paths and similar.
3. **Tests that need a Vulkan device skip, they do not fail,** when none is usable (exit code 77, which ctest reports as "Skipped"). A skipped GPU test is not a pass: read the reason.
4. **Game-driven procedures (boot gates, A/B benchmarks, pixel comparisons, the differential test) are for maintainers.** They need a legally obtained game dump and keys, take minutes per run and are **never run in CI**.
5. **No network access** in any test.

*Sources: tests/CMakeLists.txt; tools/check-release.sh*

## 2. Layout of the tests

### 2.1 [layer] Layer tests: `tests/`

| Location | What | Needs |
|---|---|---|
| `units/` | pure/synthetic unit tests: barrier logic, pacing logic, block-linear layout and layout reference, dirty plan, write registry, write tracker, TIC/TSC, tex-format tables, ASTC reference, sampler map, depth conversion, program ABI, and the **translator tests on hand-assembled Maxwell code** (`test_translator_sass.cpp`, section 4.1) plus the optional developer-only dump test (`test_translator_dumps.cpp`) | nothing |
| `gpu/` | tests that use a Vulkan 1.3 device: block-linear on the GPU, texture content, the texture backing, the real-texture comparison, the program backend, and the **executor tests** (the NVN API surface driven with guest-memory objects as a game would: object lifecycle, clears, copies, synchronisation, threads, memory-pool mirroring, struct canaries, format sweep; the helper is in `gpu/harness/`) | a Vulkan 1.3 device; `TEXTURE_REAL_DIR` only for the real-texture test |
| `support/` | the small test framework, the GPU-device helper, quiet logging, and the translator test support: `sass_assembler.h` (Maxwell assembler), `synthetic_shader.h` (SPH / control / data section builders), `synthetic_programs.h`, `spirv_check.h` (structural SPIR-V validator, `spirv-val` runner), `translator_testing.h` | - |
| `data/` | **synthetic** ASTC golden files (`astc_<w>x<h>_{ldr,srgb}.bin`) | - |
| `../tools/` (`tools/`) | `gen_astc_vectors.sh` / `.py` regenerate the golden files (fetches and builds `astcenc`, a test oracle, needs network once) | only to regenerate |
| `bench/` | micro-benchmarks (block-linear, ASTC, write tracker), built only with `-DNVNVK_BUILD_BENCHMARKS=ON`, not run by ctest | - |

### 2.2 [Eden side] Tests outside the layer

| Location | What | Needs |
|---|---|---|
| `src/tests/jit_litmus/` | TSO/atomics litmus harness for the JIT (`nvn_jit_litmus`), built only with `-DNVN_JIT_LITMUS=ON`; `gen.py` regenerates the committed `code.inc` | x86-64 host, at least 4 usable CPUs |
| `tools/run-dynarmic-tests.sh` | builds and runs Dynarmic's own unit tests from the in-tree build | nothing |
| game-profile test (own Catch2 executable declared in `nvn-native: src/tests/CMakeLists.txt`) | the profile selection and instruction-word verification logic against a **fake memory of synthetic words** and the synthetic test pack (see `nvn-native: docs/dev/game-profiles.md`); the target is `game_profile_tests`; every test case is its own ctest entry `game_profile::<case>` with the labels `nvn-cpu` and `game-profile`, so `ctest -L cpu` runs it | nothing |
| launcher / config tests | whatever the launcher work registers in `src/tests/CMakeLists.txt` | nothing |
| `tools/*.py`, `tools/perf/` | Python unit tests of the telemetry report, the telemetry analysis and the pacing simulator, registered as ctest entries `nvn_py_telemetry` and `nvn_py_pacing_sim` (label `nvn-cpu-py`) when Python 3 with numpy is found | Python 3 + numpy |
| `src/tests/` (Eden's own `tests` executable) | upstream Eden tests, unchanged | - |
| `tools/check-release.sh`, `tools/ci-build-test.sh` | the publication-hygiene gate (section 10), and a CI-style fresh configure + build + `ctest` of the non-GPU set | git, bash, GNU grep |

Earlier, the layer's tests lived in a standalone suite (which depended on a sibling checkout, absolute paths and local game shader dumps) and next to the texture module. The pure and synthetic parts moved to the layout above. The old game-dump-driven shader tests were replaced by the synthetic translator tests of section 4.1 (nothing captured is committed) and the optional developer-only dump test.

*Sources: the CMake files named above; tests/ and tools/ of this repository; nvn-native: src/tests/*

## 3. Building and running

### 3.1 [layer]

The standalone build of this repository is the default way to run the layer tests (full commands, labels, exit status 77 and the device variables: [building.md](building.md#5-running-the-tests-and-benchmarks)):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build -L cpu --output-on-failure       # quick, game-free, GPU-free
ctest --test-dir build -L gpu --output-on-failure       # needs a Vulkan 1.3 device; skips cleanly without one
```

A host that embeds the layer (`nvn-native`) hooks `tests` in itself (`nvn-native: src/tests/CMakeLists.txt`, Eden's test option `YUZU_TESTS`); typical, in the host tree:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DYUZU_TESTS=ON
cmake --build build --target nvn_tests nvn_gpu_tests
ctest --test-dir build -L cpu --output-on-failure       # the quick, game-free, GPU-free set (also the Python tests)
ctest --test-dir build -L gpu --output-on-failure       # needs a Vulkan 1.3 device; skips cleanly without one
ctest --test-dir build -L nvn                           # everything of the layer
tools/ci-build-test.sh [--with-gpu] [--with-bench] [--check-release]   # the same, from a fresh configure
```

`CMakeLists.txt` adds `tests/` itself when `NVNVK_BUILD_TESTS=ON` (the default when nvnvk is the top-level project); the default shader recompiler provider for a standalone configure is `vendored` (see [hosting.md](hosting.md#4-cmake-integration)).

Details (verified in `tests/CMakeLists.txt`):

* Two Catch2 executables: **`nvn_tests`** (no Vulkan device; ctest label `nvn-cpu`) and **`nvn_gpu_tests`** (needs a device and the shader recompiler, so a much bigger build; label `nvn-gpu`; `SKIP_RETURN_CODE 77`). In a host build the host's Python entries (section 2.2) carry the label `nvn-cpu-py`. `ctest -L` takes a regular expression, so `-L cpu` matches both `nvn-cpu` and `nvn-cpu-py`, `-L gpu` the device tests and `-L nvn` all of them. Every Catch2 test case is registered **separately** (names `nvn::<case>` and `nvn_gpu::<case>`), one process per case, so the `mprotect`-based write-tracker tests cannot interfere with each other. Use `ctest -R <pattern>` for one case.
* GPU tests: `NVNVK_TEST_DEVICE=<device name substring|index>` picks the device; `NVNVK_VALIDATION=1` turns the validation layer on (section 5.1); `NVNVK_TEST_VERBOSE=1` shows the layer's log, which is silenced otherwise.
* Knobs for long runs: `WT_STRESS_ROUNDS` (write-tracker stress), `NVNVK_ASTC_FUZZ_SCALE` (random ASTC blocks).
* `-DNVNVK_BUILD_BENCHMARKS=ON` builds the three `bench_*` programs (not run by ctest).
* Python by hand (host tree): `cd tools && python3 -m unittest test_telemetry_report test_telemetry_analyze` and `cd tools/perf && python3 -m unittest test_pacing_sim`.
* The pure pacing and barrier tests were originally single-file programs (`g++ -std=c++20 -I<repo>/src <test>.cpp` printing "all checks passed"). They are now Catch2 cases in `units/test_pacing.cpp` and `units/test_barrier_logic.cpp`; use `ctest -R` or `nvn_tests "<case>"`.

### 3.2 [Eden side]

* JIT litmus: `-DNVN_JIT_LITMUS=ON`, then `cmake --build build --target nvn_jit_litmus` and `ctest --test-dir build -R nvn_jit_litmus --output-on-failure` (section 6.1). It also works with `YUZU_TESTS=OFF`.
* Dynarmic's own tests: `tools/run-dynarmic-tests.sh` (env: `BUILD_DIR`, `JOBS`, `CPM_SOURCE_CACHE`, `BUILD_TYPE`, `TEST_ENV`, `CATCH_ARGS`; exit status is the test run's).
* Game-profile and launcher tests: they are part of the normal `YUZU_TESTS` build in `src/tests/CMakeLists.txt`; run them with `ctest -N` to list and `ctest -R <name>` to run.

*Sources: tests/CMakeLists.txt; [building.md](building.md) section 5; nvn-native: src/tests/CMakeLists.txt, src/tests/jit_litmus/CMakeLists.txt, tools/ci-build-test.sh, tools/run-dynarmic-tests.sh*

## 4. [layer] What the game-free tests cover

What each area checks, and the evidence level the notes give. Test counts are from the old standalone layout (the ctest layout registers per case, so the number you see will differ).

| Area | What is checked | Evidence in the notes |
|---|---|---|
| **Pass barrier and counter logic** (`test_barrier_logic`) | the pure decisions: when a pass start needs a barrier, when a counter copy needs one, whether a report is exact or conservative, report-range overlap | 29 checks pass; no Vulkan needed. **[measured]** |
| **Pacing logic** (`test_pacing`) | the vblank quantiser (k = 2.4 gives 2,3,2,3,2 at the expected vblanks; k = 1.5, 1.0, 2.0, 3.0; k < 1 never puts two frames on one vblank; floor/ceil bound and long-run mean = k within 1e-3 over 20 000 frames for 7 values of k; a late frame rebases without a burst of 1-vblank frames; feedback rebase; determinism); the display clock (fits the true period within 0.002 ms, residual, vblank prediction, index continuity across refits); VRR classification; shown-vblank helpers | all checks pass **[measured]**. The VRR false-positive fix is covered by the cases `PacingVrrDetection` and `PacingNoFalseVrr`: they replay 3000 real display intervals (intervals only, no game data), a simulated fixed display that must never look variable, late-frame clusters and 800 ms stalls that must never look variable, and a pure VRR cadence that must be detected after 5-6.5 s |
| **Guest-kernel waits** (`test_guest_wait`, GPU case `ExecutorSyncGuestRetry`) | the `nvnSyncWait` series of `nvn_vk_guest_wait.h` with a simulated clock, host wait and host retry: NVN timeout deadlines (forever, saturating values), waits inside the host slice, long waits as series of kernel sleeps with every host wait bounded by the slice, `CONDITION_SATISFIED` on a repeated call, the first call's timeout kept across the series (also when a host wait overruns), the host-wait fallback without retry support, series keyed by thread and sync, leftovers of a thread that ended inside a series, the measured lateness of the resumes, and `GuestWait::Policy` (a thread whose sleeps resume late is held on the host after 4 late resumes in a window and sleeps again after the hold; per thread; a prompt thread is never held; `always` never holds); on the GPU: the same through `nvnSyncWait` on a queued fence, a poll inside a series, finalize while the waiter sleeps, no thread id, a real GPU fence. The host's sleep/retry stubs are tested on the JIT in nvn-native (`host_hook_stub_tests`) | all pass **[measured]** |
| **Block-linear layout** | GOB addressing, tile geometry, bijection of the in-GOB map, hand-computed offsets, equality with an independent bit-deposit formulation of Eden's swizzle on 60 k random cases | unit-tested **[measured]**; "independent oracle" is a re-statement, not Eden's code |
| **Dirty plan, guest write registry, write tracker** | dirty byte runs -> GOB ranges, tile-row and pitch-linear spans; the `mprotect` + SIGSEGV tracker: 26 tests including an 8-writer/2-consumer stress ("every completed store is reported by the next poll"), handler chaining, a 64 GB `PROT_NONE` arena, `mprotect` failure injection; ASAN/UBSAN/TSAN runs | **[measured]** (counts from the old layout) |
| **TIC / TSC, tex-format tables, sampler map, depth conversion** | Maxwell texture-image and sampler-control descriptor decoding; format and swizzle tables; sampler state mapping (10 368 matrix samplers plus 2 000 random TSC-derived ones created with validation in the GPU build); depth-format conversion | **[measured]** |
| **ASTC** | an independent CPU reference written from the Khronos spec, checked against ARM's `astcenc` as an external oracle over 4.2 M random blocks (0 mismatching texels); GPU decoder vs reference texel-exact (458 k blocks per output mode per run); 28 real-encoder golden files; the full pool -> swizzled blocks -> dirty-range upload -> image pipeline | **[measured]**; HDR modes and invalid blocks give the ASTC error colour (documented, not faked); `astcenc` is a **test oracle only** and no code from it is in the tree (credits in [CREDITS.md](../CREDITS.md)) |
| **Texture content on the GPU** (`[gpu]`) | texture module with synthetic data on an RTX 4060 with validation layers: 115 tests, 4.6 M checks in the old standalone run | **[measured]** on one GPU; other GPUs **[unverified]** |
| **Real textures** (`[gpu]`, `TEXTURE_REAL_DIR`) | with a dump of real texel bytes you extracted yourself: the computed layout size equals the real storage size, GPU de-swizzle == CPU de-swizzle, a smoothness heuristic | skipped without a dump; in the notes it held for all 72 non-linear textures checked, the heuristic held for 22 of 31 large ones (the rest are noise or block data). It validates the GOB interleave only as far as spatial coherence shows: **no ground-truth decoded images exist** |
| **Program ABI and program backend** | parsing of the shader control section and the used-list; c[0] descriptor table, SPIR-V descriptor patching, stage interface serialisation, shader disk-cache records (synthetic data only) | the shader-translation path itself is covered by the synthetic translator tests below |
| **Translator on synthetic Maxwell code** (`test_translator_sass.cpp`, `test_translator_gpu.cpp`) | see section 4.1 | 29 CPU cases + 1 GPU case; the GPU case passed on one NVIDIA device, other drivers **[unverified]** |

**What these tests do not show.** They do not run the game and do not exercise the full draw path, the presenter on a real display or the JIT with the game's code. The standalone suite did not implement draws, so it exercised neither queries nor passes; the replay paths changed in the performance work are not reachable from it. That is why section 5 exists.

*Sources: tests/units/test_pacing.cpp; tests/units/test_barrier_logic.cpp; the maintainers' measurement logs (the raw logs are not part of this repository).*

### 4.1 [layer] Translator tests on synthetic Maxwell code

Until these tests existed only game runs exercised `translator.cpp` / `nvn_environment.cpp`. Now `tests/units/test_translator_sass.cpp` (29 cases, label `cpu`) translates **hand-assembled** programs with the layer's own `TranslateStage` and the shader recompiler; no game shader is involved.

* **The assembler** (`tests/support/sass_assembler.h`): emits Maxwell (sm_50/52/53) 64-bit instruction words (EXIT, NOP, MOV/MOV32I, FADD, FMUL, FFMA, IADD, S2R, LDC, LDG/STG, ALD/AST/IPA, TEX/TEX.B/TXQ) and groups them as the hardware wants: one scheduling control word, then three instructions (4 qwords per group, last group padded with NOPs; the layout is documented in the header and cross-checked against the recompiler's `Location`). `synthetic_shader.h` builds the graphics program header (SPH: stage type, input/output maps, colour targets), the graphics data section (SPH at `data+0x30`), the compute data section (code at `0x100`), optional c[1] constants and the control section (`synthetic_ctl.h`, shared with `test_program_abi.cpp`).
* **Where the encodings come from.** There is no vendor ISA document. The bit patterns and field positions were read as facts from the opcode table and the instruction translators of the vendored decoder (`third_party/eden-shader-recompiler/.../frontend/maxwell/maxwell.inc`, `translate/impl/*.cpp`); the same encodings are documented by the open gm107 tooling (envytools, Mesa NAK, uam), cited as projects and not verified line by line. They are **proven** by `SassEncodingsDecodeBack`: every emitted word is decoded with `Shader::Maxwell::Decode` (opcode identity, guard predicate, operand fields at the positions the translators read), and the translator tests check the meaning end to end. Nothing comes from a dump.
* **What is checked.** EXIT-only compute / fragment / vertex stages (workgroup, stage, colour mask); arithmetic through constant buffers (`ubos`, binding = cbuf index, SPIR-V `OpFAdd`/`OpFMul`); c[1] constants folded into the code; fragment interpolants and vertex attributes (with the vertex-attribute answer changing the SPIR-V); textures whose handle comes from `c[2][0x20 + 8 * slot]` (slot, binding `kTexBase + slot`, descriptor set = stage slot, image type, integer and type answers selecting variants, several textures keeping their bindings, `TEX.B` bindless handles); storage buffers through the c[0] window (`ssbos` slot, `c0_offset`, `written`, binding `kSsboBase + slot`, per-stage window); and refusals (nullptr + error text, never a crash): bindless handles outside c[2], storage buffers outside the stage window, an unimplemented instruction, stream-out without the device feature, malformed sections, code running off the data section.
* **SPIR-V validation.** (1) A structural validator written for the recompiler's SPIR-V subset (`tests/support/spirv_check.h`: header, word counts, unique result ids, defined ids, one `main` entry point of the right model, terminators, DescriptorSet + Binding on every descriptor variable, the universal layout of `program_abi.h`) always runs, and has its own corruption tests. (2) When a `spirv-val` binary exists (env `NVNVK_SPIRV_VAL` or on `PATH`) every module is also validated with `--target-env vulkan1.3`; without it an INFO line is recorded and nothing else happens (it was **not installed** on the machine these tests were developed on, so that branch is **[unverified]**). (3) The GPU case `nvn_gpu::TranslatedSpirvIsAcceptedByTheDriver` (`tests/gpu/test_translator_gpu.cpp`) translates a compute, a fragment and a vertex program with the real device's profile and hands the SPIR-V to the driver (`vkCreateShadersEXT` with the layer's universal set layouts; for compute also `vkCreateShaderModule` + a descriptor-buffer compute pipeline on the universal pipeline layout). `NVNVK_TEST_SPIRV_OUT=<dir>` writes every validated module to `<dir>` for `spirv-dis` by hand.
* **Adding a program.** Write the instructions with `sass::Program` (end with `Exit()`; results nothing reads are removed by the recompiler, so store them to a storage buffer, or write the fragment colour), wrap them with `BuildCompute` / `BuildGraphics` (+ `Sph::Fragment().ColorTarget(...)` etc.), call `Translate(bytes, answers)` (it validates the SPIR-V) and assert on `t.stage->iface` and `t.report`. Reference programs shared by several tests live in `tests/support/synthetic_programs.h`.
* **Developer-only dump test.** `NVNVK_TEST_SHADER_DUMPS=<dir>` with pairs `<name>.ctl` (control section) + `<name>.data` (data section incl. c[1]) runs every pair through `MakeBlob` + `TranslateStage` (default answers) and the validators; without the variable the case `nvn::TranslatorShaderDumps` is **skipped**. A translation the translator refuses is reported but does not fail unless `NVNVK_TEST_SHADER_DUMPS_STRICT=1`. Captured shaders are game data: never commit or share them. **[unverified]**: this path has only been exercised in its skipped state in this tree.
* **Recompiler behaviour worth knowing.** A word that matches no table entry decodes as NOP (the recompiler only logs it), so a corrupt instruction is not a translation error; an instruction stream that never ends used to make the translation spin, and is now refused because `NvnEnvironment::ReadInstruction` throws on a read outside the data section; with descriptor aliasing one descriptor appears as several SPIR-V variables (u32 / f32 views) sharing a (set, binding); c[0] is read as a uniform buffer next to the storage buffer entry it names.

## 5. [layer] Self-checks inside the layer (these need the game)

The layer carries opt-in self-checks that run **while the game runs**. They are how the large changes were gated. They need a game and a save, so they are maintainer procedures.

### 5.1 Validation layer and synchronization validation

`NVNVK_VALIDATION=1` enables `VK_LAYER_KHRONOS_validation`. If the layer is not installed the layer logs a warning ("validation requested but VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH?)"). Install it from your distribution (for example the `vulkan-validation-layers` package on Fedora) or point `VK_LAYER_PATH` at a build of it; the release repository does **not** ship the validation layer binary.

For synchronization validation also set `VK_LAYER_VALIDATE_SYNC=1` (or `VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`; both were used). Messages appear as `VALIDATION:` lines in the log, and the layer's end-of-run report ends with `validation: N errors, M warnings`. The target for a candidate build is **0 errors and 0 warnings** on a title -> in-game scene -> idle -> walk run of about 100 s with real presents.

**[measured]** results: the perf5 candidate, 103 s run, validation + sync validation: 0 errors, 0 warnings. Earlier runs: 0 hazards in 14 950 command buffers / 1 459 presents / 1.10 M draws (sync validation, streaming submission), 0/0 in 100-110 s district runs of the perf3 and perf4 candidates.
Known, harmless findings, so you do not chase them:

* one Warning about a fragment shader writing an output location with no colour attachment ("this write is unused"), seen with **freshly translated shaders on a cold shader cache** and gone on a warm cache;
* three `WRITE_AFTER_PRESENT` hazards, one per swapchain image, at the moment the benchmark-only no-present switch turns on (an artefact of that switch);
* a few startup notes on shader translation failures for one dynamically-indexed shader, which are logged errors of the layer's own log and not validation messages.

**Limits.** Sync validation does not watch descriptor-buffer reads, so storage-buffer and uniform-buffer hazards across passes are **not** covered by it. GPU-assisted validation was not run. Validation was run on NVIDIA only.

### 5.2 `NVNVK_TEX_AUDIT=1`

Once per present, within a byte budget, the layer re-reads the guest memory of textures it believes are clean and compares the GPU image with a fresh CPU de-swizzle of that memory. It reports `TEX AUDIT: N content checks (image vs fresh CPU de-swizzle), S stale, D deferred` (**S must be 0**) and logs an error if the CPU wrote memory of a texture whose GPU image is authoritative. **[measured]**: 87 400 checks, 0 stale on the perf5 candidate (105 s); 150 600 checks, 0 stale for the write-tracker change; 120 k checks, 0 stale for the streaming submission.
Limit: it checks what the tracker declares clean; texture content is only as covered as the scene visited.

### 5.3 `NVNVK_DESC_VERIFY=1`

Every hit of the descriptor-set memo is recomputed from scratch and compared byte for byte with the ring; the counter `memo_mismatch` **must be 0**. **[measured]**: 1 405 726 verify checks (4 286 374 sets built), 0 mismatches on the perf5 candidate; 354 278 checks, 0 mismatches in the original replay work.

### 5.4 `NVNVK_DRAW_CACHE=verify`

Turns the (off by default) exact draw cache on and recomputes every hit to compare: 7 458 166 checks, 0 mismatches on the perf5 candidate; earlier 4.59 M (district) and 0.96 M (another scene) with 0 mismatches, plus a **positive control**: a deliberately broken build (a cache that ignores a version counter) produced 1 878 942 mismatches in 4 159 816 checks, proving the verifier can see a stale set. In that mode the replay memo is bypassed (0 hits).

### 5.5 The stall watchdog

On by default; a boot that triggers a dump counts as a failure in the boot gate (section 8). See [pacing.md](pacing.md), section 11.

*Sources: src/nvn_vk_context.cpp (validation layer lookup); src/texture/backing/texture_backing_nvn.cpp (AuditCoherence); src/nvn_vk_draw.cpp (verify counters, report lines); the maintainers' measurement logs (the raw logs are not part of this repository).*

## 6. [Eden side] JIT correctness checks

The JIT changes (the TSO-aware memory ordering, exclusive-monitor padding) change how guest atomics and fences execute, so they have their own checks. Everything here was validated on **one CPU model (Zen 5)** only.

### 6.1 The atomics litmus test

**Concept.** Litmus tests are tiny multi-thread programs with a result that the ARM memory model forbids. If the JIT ever lets that result happen, something is broken. Each guest thread is its **own Dynarmic A64 JIT instance** (own code cache, own host thread, pinned to a separate physical core) sharing one fast-memory guest memory, configured like the emulator's real CPU setup. The guest programs are assembled AArch64 code (`gen.py` produces `code.inc`, which is committed, so building the harness does not need clang). An in-guest loop with a spin barrier per iteration lines the threads up, with a small reproducible skew. Two modes: `auto` (the emulator's default accuracy flags) and `accurate` (no unsafe flags).

**The set.** 28 litmus tests and 6 program tests: message passing (MP) with `STLR` / `DMB ISHST` / `DMB ISH` writers and `LDAR` / `LDAXR` / `LDAR` 64-bit / `LDARB` / `DMB ISHLD` / `DMB ISH` readers (10); store buffering (SB) with `DMB ISH`, `STLR`+`LDAR`, `STLR`+`DMB`, `DSB`, `STLR`+`LDAXR`, `DMB`+`LDAR` (6 forbidden-outcome tests) plus 3 **controls whose outcome ARM allows** (plain, `DMB ISHST`, `DMB ISHLD`); load buffering (5); 2+2W (2); IRIW (2); in-guest `LDAXR/STLXR` and `LDXR/STXR` counters (32 and 64 bit, 3 threads) and 3 spin-lock programs (acquire/release variants, plain critical-section counter). `LDAPR` was dropped: Dynarmic's A64 decoder does not decode it at all (the Switch CPU is ARMv8.0 without RCpc).

**Running.**

```sh
cmake -S . -B build -DYUZU_TESTS=ON -DNVN_JIT_LITMUS=ON
cmake --build build --target nvn_jit_litmus
ctest --test-dir build -R nvn_jit_litmus --output-on-failure      # short run, about 20-30 s
NVN_JIT_LITMUS_ITERS=100000000 ctest --test-dir build -R nvn_jit_litmus   # long run
build/bin/nvn_jit_litmus --help
```

Exit status: 0 pass; 1 a forbidden outcome, an invariant violation or a timeout; 2 usage; **77 skipped** (fewer than four usable CPUs). Label `slow;jit`. x86-64 only. The tree switch that restores the old (stronger, slower) fences, where it still exists, is a developer environment variable; the harness prints whether it is set.

**What it proved [measured].** With the TSO-aware ordering and with the old fences, in `auto` and `accurate` modes: **0 forbidden outcomes and 0 invariant violations** in 4 runs of 280 756 224 litmus iterations each (28 tests x about 10 million iterations per test), all counters and locks exact; and a re-run on the merged perf5 tree with 280 756 224 iterations in each mode and 0 failures. In addition 100 007 936 iterations per SB test with the TSO-aware ordering: 0 hits on the 6 forbidden SB tests. **The harness can see reordering:** the allowed plain-SB control was hit in about 4.6-6.3 % of iterations, and the `DMB ISHST` / `DMB ISHLD` controls were hit 518 429 / 490 936 times with the weak (no-code) fences and **0 times** with the old `mfence`, which is exactly the claim: the dropped fences really are weaker, and ARM allows that. The forbidden SB tests with a full `DMB`, `STLR`+`LDAR` and the others stay at 0 with the weak fences, and they are the tests that would fail if `lock or [rsp],0` or `STLR` were not full barriers.

**What it cannot prove.**

* x86 hardware **cannot exhibit** MP, LB, 2+2W or IRIW reorderings. Those 19 tests only show that the JIT does not introduce a reordering of its own (the compiled block keeps program order, no hoisting of the acquire load); they do not prove the TSO argument complete. **SB is the only pattern with detection power**, and it passes.
* One CPU model, cores 2/4/6/8 pinned (SMT siblings not exercised); no non-fastmem (page-table or callback) configuration; no 128-bit `LDAXP` litmus; no real-game logic bug hunt beyond clean boots.
* A bug in the ordering would show up as rare lost wake-ups, deadlocks or data corruption, not as a crash.

### 6.2 Dynarmic's own unit tests

`tools/run-dynarmic-tests.sh` builds the `dynarmic_tests` target and runs it. **[measured]**: 131 test cases, 201 931 assertions; **130 pass in all four environment configurations** tried (defaults, lean frame, forward links, and a combination). The one failure is `A64: CLZ` (`CLZ V4.8H` wrong on an AVX-512 host, `tests/A64/a64.cpp:91`), a **pre-existing** failure that is identical on the unmodified tree: a baseline bug worth a separate look. The matrix did not cover the experimental link-compaction and block-alignment switches.

### 6.3 The differential test (maintainers, needs the game's code)

`difft` loads the game's main module and runs **3 000 of its functions with 3 seeded random register/heap inputs each** (8 996 cases) through a fresh, emulator-configured JIT per case, hashing registers, FP/vector state and the memory written. It compares configurations of the same JIT against each other. Because it executes the game's code it **cannot be part of the repository's CI and no game bytes may be committed**. **[measured]**: baseline reruns, lean frame, forward links and all three combined switches: 0 register/status mismatches and 0 memory mismatches over 8 347 identical cases each (649 cases are skipped by timeout in every configuration); see [performance.md](performance.md), section 4.2, for the one unexplained batch. The harness also found, as a by-product, that a reused JIT instance leaks state between cases (baseline behaviour, not investigated).

*Sources: nvn-native: src/tests/jit_litmus/harness.cpp and CMakeLists.txt; nvn-native: tools/run-dynarmic-tests.sh; the maintainers' measurement logs (the raw logs are not part of this repository).*

## 7. [layer] Pixel equivalence with SSIM, and its limits

**What it is for.** A change that is meant to be output-neutral (barrier reduction, replay optimisations, recording changes) must not change what is drawn. We compare frames of the new build with frames of the old one.

**The method (the maintainers' rig scripts `cmp_scenes.py`, `compare_frames.py`; not published, because they drive the game).**

1. Run the same scripted scene on both builds on a private Xvfb display (`run_session.py`), capturing PNGs of the render area at fixed points (title, station, menu, gameplay and so on). Frames are pooled per **scene group**.
2. For every test frame find the most similar frame of the pooled reference group (luma SSIM at 1/4 resolution), then score the best pair at full resolution (overall and a 4x4 grid). This is "**best-match SSIM**": the scene is never exactly in the same animation phase, so frame-to-frame matching is by best candidate.
3. Compute the **noise floor** the same way for runs of **one** build against each other (old vs old, new vs new).
4. The change passes a group if its test-vs-reference minimum and median sit **inside the floor**, i.e. the new build is not further from the old one than two runs of the old build are from each other. Then look at the worst pair by eye.

**[measured]** example (perf5 vs perf4, best-match SSIM minimum / median, 2 runs each): title 0.898 / 0.958 (floors 0.864 / 0.935 and 0.860 / 0.943); station 0.958 / 0.966 (floors 0.953 / 0.955, 0.903 / 0.918); menu 0.951 / 0.963; district gameplay 0.906 / 0.977 (0.905 / 0.977, 0.892 / 0.975): all within the floor, worst pair inspected by eye: only animation phase and clouds differ.

**Limits, stated plainly.**

* The method is **not discriminating for small differences**: even one binary compared with itself gives 0.83-0.98 on end-of-walk frames, because positions and animation phase differ. A real regression smaller than that floor would not be seen.
* **Stills only.** Popping, flicker, temporal artefacts and motion cannot be judged from still frames; no frame-sequence comparison was done.
* Dialogue and menu groups are not comparable pixel by pixel when the game state diverges (floors 0.52-0.61).
* One of the groups (menu, n = 4) sat between the two floors' minima (0.951 against 0.961 and 0.942), which the notes record as "not outside, not clearly inside".
* Therefore pixel equivalence is **one piece of evidence next to** structural counters (draws, passes, barriers, descriptor sets per frame unchanged), the validation layer and the self-checks of section 5. For the changes that do not touch what is recorded, those are the stronger evidence.
* It needs the game running. It is a maintainer procedure, and reference frames of the game must never be committed (they are game imagery).

*Sources: the docstring of the maintainers' `cmp_scenes.py` (not published); the maintainers' measurement logs (the raw logs are not part of this repository).*

## 8. [Eden side + layer] Boot and gate procedure (maintainers, needs a game)

A candidate build is gated with scripted boots on a private virtual display with a private profile and a throwaway copy of the test save. **Never run it in CI. Never run it against your own save or display.**

**One boot.** Start the game with a fresh private profile and a warm shader cache (copied per run); wait for the title (recognised by an SSIM template); wait 8 s; press the confirm key; wait for the next scene (the **station** scene or the **in-game scene**, each recognised by an SSIM template) within 90-120 s; take a few screenshots. The maintainers' `boot_loop.py` (a rig script, not published) is the loop driver: it runs N short boots and counts a boot as failed on a null jump ("Cannot execute instruction at unmapped address"), a watchdog firing, the process dying, or fewer than a minimum number of presents.

**Per-run pass criteria.** The scene template is reached; **0 panics** (log scanned for panic, abort, segfault, terminate); **0 watchdog dumps** (dump directory empty); the `Audio sink in use` line is present (no audio-startup stall); the intended GPU is used; the number of `<Error>` log lines equals the previous gate's (they are deterministic startup lines, not new problems); no host-pressure abort; the kernel log is free of `flip_done`, hung-task, `NVRM`/`Xid`, OOM and "blocked for more than" messages.

**Host guards.** Before each run: CPU and IO pressure (PSI, 10 s average) below 8 %, enough free memory, load below 3; during the run a watchdog kills it if pressure stays high or memory runs short. One game at a time. Everything through a low-priority wrapper.

**Gate size.** For a performance candidate: 3 + 3 boots (district + station) for the small rounds, **15/15 clean boots (10 district, 5 station) plus 22 more default runs** for the perf5 candidate (all with 0 panics, 0 dumps, the audio line, the known error counts, PSI maxima cpu 0.97 / io 1.2); one validation run with sync validation (section 5.1); the self-checks of 5.2-5.4; the litmus test (6.1) for any JIT change; pixel equivalence (section 7); an interleaved A/B (section 9).

**What a clean gate does not say.** 15 boots cannot bound a rare failure: **the loading-card hang (about 1 in 18) is a game-side race that also happens in unmodified Eden** (see [performance.md](performance.md), section 7), and the separate boot race (estimated at 1-3 % **[inferred]**; never claimed to be 0) cannot be ruled out by a few boots either. Count hangs separately and do not attribute one to a change at n = 1. Short boots (about a minute) say nothing about endurance.

*Sources: the docstring of the maintainers' `boot_loop.py` (not published); the maintainers' measurement logs (the raw logs are not part of this repository).*

## 9. [both] Reproducing the measurements

* **Without a game:** the pure tests (`ctest -L cpu`), the Python tests, the litmus test, the Dynarmic tests, `tools/check-release.sh`, and the synthetic **presentation test** (`<launcher> --pacing-test`, see [pacing.md](pacing.md), section 9) need none. The pacing test prints which pacing policy is best on *your* display and is the right first measurement on a new machine.
* **Telemetry reports:** `<launcher> --telemetry` then `python3 tools/telemetry_report.py <file>` (host tree, nvn-native). The Python tests of the tool use synthetic CSVs generated by `tools/telemetry_synth.py` (the real CSVs of the notes are not in the repository).
* **The district benchmark (needs a game dump and a save):** the rig is a set of scripts around a scripted session. In outline: private Xvfb, private profile, reflink copy of the save per run, title -> Continue -> in-game scene, a marker that switches presents off (`NVNVK_BENCH_NOPRESENT=<file>`), an idle window and a walking window, counters from the layer's performance log and pacing CSV. A/B runs are **interleaved** (A B A B ...), n >= 5 per arm, with host guards (section 8); compare medians **and** ranges, and call something a gain only if it beats the run-to-run spread of its own baseline. The rig itself is not in the repository because it depends on the local game dump; [performance.md](performance.md), section 5, lists what it measures and why.
* **Pixel comparisons, boot gates, the differential test:** as in sections 6-8, with your own dump.
* **Telemetry and benchmark files you create are yours.** They stay local. If you attach one to a bug report, read its header first ([pacing.md](pacing.md), section 10).

## 10. [both] Rules for test data

1. **Synthetic only in the tree.** The ASTC golden files are `astcenc` encodings of a generated synthetic image (gradients, flat patches, a disc, a block of hash noise, a grey ramp, an alpha ramp: no game imagery), stored as `u32 width, height, block w, block h, srgb` + the compressed 16-byte blocks + the RGBA8 golden. `tools/gen_astc_vectors.sh` regenerates them (it builds an `astcenc`, which is a **test oracle only**; no `astcenc` code is in the tree). Texture-layout tables, TIC/TSC vectors and write-tracker scenarios are generated or hand-written.
2. **A user's dump never goes into git.** Real texel dumps, shader dumps, traces, frames, screenshots, save data, keys and firmware stay on the user's disk. The real-texture test names its directory through `TEXTURE_REAL_DIR` and the shader-dump test through `NVNVK_TEST_SHADER_DUMPS`; both are skipped when the variable is unset.
3. **No game identifiers in test data or test names** beyond what a game profile needs (see `nvn-native: docs/dev/game-profiles.md`; real game data lives only in the game pack of a game repository). The profile's verification logic (title id, build id, expected instruction words) is tested with a **fake memory of synthetic words**, so CI needs no game (Eden-side test, see section 2.2).
4. **No personal paths, no absolute home paths, no network.** `tools/check-release.sh` scans the tree for game-derived data, keys, personal paths, ROM file names and size/type anomalies (usage: `tools/check-release.sh [--root DIR] [--base REV] [--strict] [--list-only] [--json]`; exit 0 = no FAIL, 1 = FAIL or, with `--strict`, WARN). Run it before every release and whenever you add data files; its allowlist file documents each exception.
5. **Debug traces are local.** The layer's trace and dump switches write into a directory on your disk by explicit switch; never commit their output.

## 11. The split: what runs where

| Scope | Set | Contents | Needs a game? | Where it runs |
|---|---|---|---|---|
| layer | **Game-free CI set** | `ctest -L cpu` (`nvn_tests`; in a host build also the host's Python tests), `tools/check-release.sh`, a build of everything | no | CI and your machine |
| layer | **Needs a Vulkan device, no game** | `ctest -L gpu` (`nvn_gpu_tests`, including the executor tests) | no | a machine with a GPU; skips without one |
| Eden side | **Game-free** | game-profile and launcher tests (synthetic memory), `tools/run-dynarmic-tests.sh` | no | CI and your machine |
| Eden side | **Needs CPU features, no game** | `nvn_jit_litmus` (x86-64, >= 4 CPUs; label `slow;jit`) | no | a dedicated machine |
| both | **Needs a display, no game** | `<launcher> --pacing-test` ([pacing.md](pacing.md) section 9) | no | a machine with a real display |
| both | **Needs the game (maintainers only)** | boot gate, validation and sync-validation runs, `NVNVK_TEX_AUDIT`, `NVNVK_DESC_VERIFY`, `NVNVK_DRAW_CACHE=verify`, district benchmark A/B, pixel comparison, differential test | **yes**, your own legally obtained dump and keys | a private machine, never CI |

*Sources: tests/CMakeLists.txt; tools/check-release.sh (header)*
