<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Shader translation: from guest GPU programs to Vulkan shaders

This page explains how the shaders a game hands to the NVN API become Vulkan shader objects on the host GPU. It covers the program format the layer has to understand, the translator we reuse, the glue we wrote around it, how compiled shaders are cached on disk, and what is known to go wrong.

It is written for developers. Players only need to know that the first run compiles shaders (see [First run and cold-cache stutter](#8-first-run-and-cold-cache-stutter)) and that the shader cache lives in a directory they can delete at any time.

Related pages: [architecture](architecture.md), [the NVN layer](nvn-layer.md), [texture backing](texture-backing.md), game profiles (nvn-native: `docs/dev/game-profiles.md`), [performance](performance.md), [testing](testing.md).

**How to read the evidence tags.** **[measured]** means a number from our own measurement records, taken on one machine (RTX 4060 Laptop GPU, NVIDIA driver 595.x, AMD Zen 5 CPU, Fedora 44) with the conditions given. **[inferred]** means we reasoned it from code or from the structure of data, but did not prove it. **[unverified]** means we believe it but have not checked it. Other GPUs and drivers are untested.

## Contents

1. [Overview](#1-overview)
2. [Guest side: NVN programs and shader blobs](#2-guest-side-nvn-programs-and-shader-blobs)
3. [The constant-buffer model (the "program ABI")](#3-the-constant-buffer-model-the-program-abi)
4. [The descriptor model on the host](#4-the-descriptor-model-on-the-host)
5. [The translator and our glue](#5-the-translator-and-our-glue)
6. [Specialisation: variants of one shader](#6-specialisation-variants-of-one-shader)
7. [Shader objects, and the pipeline backend](#7-shader-objects-and-the-pipeline-backend)
8. [First run and cold-cache stutter](#8-first-run-and-cold-cache-stutter)
9. [The shader manager: threads, priorities, policies](#9-the-shader-manager-threads-priorities-policies)
10. [The on-disk cache and `used.list`](#10-the-on-disk-cache-and-usedlist)
11. [What fails to translate, and other limits](#11-what-fails-to-translate-and-other-limits)
12. [Developer switches](#12-developer-switches)
13. [Credits](#13-credits)

## 1. Overview

The game talks NVN. Its shaders are Maxwell machine code (SASS) plus a small header. We never run that code on a GPU. Instead:

```mermaid
flowchart LR
    G["game: nvnProgramSetShaders[Ext]"] --> RB["ReadShaderBlob / MakeBlob<br/>validate + snapshot + hash"]
    RB --> GS["ShaderManager::GetStage<br/>one entry per unique blob"]
    GS -->|"background / urgent job"| RZ["Realize variant"]
    RZ -->|"cache hit"| FB["vkCreateShadersEXT(binary)"]
    RZ -->|"cache miss"| TR["TranslateStage<br/>NvnEnvironment + Eden shader_recompiler<br/>SASS -> IR -> SPIR-V"]
    TR --> FS["vkCreateShadersEXT(SPIR-V)"]
    FS --> ST["vkGetShaderBinaryDataEXT -> cache record"]
    D["draw / dispatch"] --> RP["ResolveProgram<br/>pick variant, wait if needed"]
    RP --> BD["vkCmdBindShadersEXT +<br/>descriptor buffer offsets"]
```

Plain-text fallback:

```
nvnProgramSetShaders[Ext]
   -> ReadShaderBlob: read control + data sections, validate, snapshot, hash (program_abi.cpp)
   -> ShaderManager::GetStage: one StageEntry per unique blob (shader_manager.cpp)
        worker thread:  disk-cache hit  -> vkCreateShadersEXT from the stored binary
                        disk-cache miss -> TranslateStage (translator.cpp, NvnEnvironment)
                                           -> vkCreateShadersEXT from SPIR-V
                                           -> vkGetShaderBinaryDataEXT -> write cache record
draw / dispatch
   -> ResolveProgram: choose the variant for the current draw state, wait if it is not ready
   -> vkCmdBindShadersEXT + per-stage descriptor sets (descriptor buffer)
```

Everything lives in `src/program/` (namespace `NvnVk::Shaders`). The translator itself is Eden's `src/shader_recompiler`, used **unmodified**: the vendored copy in `third_party/eden-shader-recompiler/` is byte-identical to upstream commit `fecc1b4` (`MANIFEST.sha256`; `tools/check-release.sh` verifies it) **[measured]**. A host that builds Eden's own copy (provider `host`) uses that one instead; the two must never both be linked ([building.md](building.md#6-using-nvnvk-as-a-subdirectory)).

*Sources: src/program/{program_backend,shader_manager,translator}.cpp*

## 2. Guest side: NVN programs and shader blobs

An NVN *program* is a set of shader stages (vertex, optional tessellation control/evaluation, optional geometry, optional fragment) or a single compute shader. The game calls `nvnProgramSetShaders` / `nvnProgramSetShadersExt` with, per stage, a **data** address (inside a memory pool that has the shader-code flag) and a pointer to a **control** section in ordinary guest memory. Our `ShaderProgramBackend::Compile` (`program_backend.cpp`) turns each stage into an immutable `ShaderBlob` (`program_abi.h`).

The NVN shader container format is not publicly documented. Everything below was worked out by inspecting the shaders of one game and checking each rule against all of them. It matches what Eden's recompiler already assumes for NVN titles. Treat the field meanings as **[inferred]** unless the table says otherwise.

### 2.1 Control section

All values are little-endian `u32` unless noted. Offsets are bytes from the start of the control section (constants named in `program_abi.h`).

| Offset | Constant | Meaning |
|---|---|---|
| `0x00` | `kCtlMagic` | Must be `0x98761234`. |
| `0x20` | `kCtlSizeOffset` | Size of the control section. Validated against the bytes we can read (maximum accepted: `0x400000`). |
| `0x6f8` | `kCtlCodeSizeOffset` | Bytes of shader code. Counted from the program header for graphics, from the first instruction for compute. |
| `0x6fc` | `kCtlConstSizeOffset` | Size in bytes of the shader's private constant buffer, **c[1]**. |
| `0x700` | `kCtlDataSizeOffset` | Size of the data section inside the pool. |
| `0x704` | `kCtlTotalSizeOffset` | Must equal `data size + align256(c[1] size)`. |
| `0x708` | `kCtlCodeOffsetOffset` | `0x30` means graphics (program header at data + `0x30`); anything else is the code offset of a compute shader (`0x100` in practice). |
| `0x710` | `kCtlSharedSizeOffset` | Compute shared-memory bytes. **[inferred]**: only a few compute shaders set it and none of them uses shared memory. |
| `0x748` | `kCtlWorkgroupOffset` | Three `u32`: compute workgroup size. A zero dimension is rejected. |
| `0x0dc`, `0x4dc`, `0x6dc`, `0x6e8` | `kCtlXfb*` | Transform-feedback layout tables (see [5.5](#55-transform-feedback)). |

`ParseControl` rejects a section whose sizes are inconsistent, whose code does not fit into the data section, or whose compute workgroup is empty. It reports why, and `nvnProgramSetShaders` then returns failure, as the real driver would.

### 2.2 Data section

* Graphics shaders start with a Maxwell **shader program header** (SPH, `0x50` bytes) at data + `0x30`; instructions follow at data + `0x80`. Eden's `ProgramHeader` decodes this header as is. The pipeline stage comes from the SPH `shader_type` field (bits 10..13): 1 vertex, 2 tessellation control, 3 tessellation evaluation, 4 geometry, 5 pixel. Type 0 ("vertex A", the dual-vertex-program form) is rejected as unsupported.
* Compute shaders have no SPH. Code starts at the offset in the control section.
* Scheduling words sit at 32-byte multiples relative to the (`0x100`-aligned) program address. That is the convention Eden's control-flow analysis uses, and 0 undecodable instructions were seen over about 5.4 million instructions of one game's shaders **[measured]**.
* Bytes `[4, 0x30)` of the data header hold values the driver writes at run time. We zero them in our snapshot so that two identical shaders get the same hash.
* The c[1] constants are stored in pool memory right behind the data section.

`MakeBlob` copies `total size` bytes (data + c[1]), hashes data plus control with MurmurHash3-x64-128, and fixes the stage. The pool memory of a shader is treated as immutable for the life of the program: reads happen once, at `SetShaders` time.

### 2.3 Program rules

A graphics program needs a vertex stage; a compute program is exactly one compute stage and cannot be mixed with graphics stages. Duplicates, a mismatch between the stage the game declares and the stage the SPH says, and unreadable memory all fail `nvnProgramSetShaders` loudly (a log line plus a false return).

*Sources: src/program/program_abi.h, program_abi.cpp (`ParseControl`, `MakeBlob`, `StageFromData`), program_backend.cpp (`ReadShaderBlob`, `Compile`)*

## 3. The constant-buffer model (the "program ABI")

Maxwell shaders read constants from numbered constant buffers, written `c[bank][offset]`. NVN fixes what each bank means. The translator never sees the *contents* of most banks, so the layer has to reproduce the convention exactly.

**Compute differs (from static analysis of the NVN driver's compute path, identical in SDK 16.2 and 19.3 [measured, two drivers]).** A
compute launch has only 8 hardware constant buffers. The driver records compute binds as control tokens and, at submit, builds the
compute c[0]: storage buffer `i` at `0x310 + 0x10 * i` (as above), **every uniform buffer binding `i` as `{addr lo, addr hi, size}` at
`0x210 + 0x10 * i`**, bindings 0..4 additionally as hardware `c[3 + i]`, and the dispatch's **work group counts at `0x200..0x208`**
(`gl_NumWorkGroups`). Compiled compute shaders read uniform buffer bindings >= 5 with global loads through their `0x210` entry; the
translator maps those to a read-only storage buffer over the uniform buffer (`Ssbo::Source::Uniform`, binding `kGlobalUboBase + i`),
`FillC0Table` writes the table for compute and the dispatch writes the group counts. A **texture instruction whose handle is an image
slot** (`c[2][0x120 + 8 * i]`; the compiler emits TXQ on the image descriptor for `imageSize()`, Maxwell has no surface size query) binds
the image of that slot as a sampled image (`Tex::from_image_table`, binding `kImgTexBase + i`, layout GENERAL, fallback sampler). The
universal layout therefore has 95 bindings: 0..72 as in section 4.1, 73..86 storage buffers (compute uniform buffers), 87..94 combined
image samplers (image-slot textures).

| Bank | Content | How the layer provides it |
|---|---|---|
| `c[0]` | Driver constants. In practice: the **storage-buffer table** and three draw-parameter words. | Rebuilt per stage and draw (`FillC0Table`) and bound as a uniform buffer. |
| `c[1]` | The shader's own constants (immediates, jump tables). Static per shader. | Folded into the SPIR-V where the index is constant (see below) **and** uploaded once per program into a constants arena, bound as a uniform buffer for dynamic reads. |
| `c[2]` | The **handle table** for bound-style texture and image instructions. | Never a real buffer. See below. |
| `c[3]` .. `c[16]` | The game's uniform buffers: NVN binding `i` (0..13) is `c[3 + i]`. | Bound per draw as whole-range uniform buffers. |

**c[0] details.**

* Storage-buffer table entry `i` of a stage is 16 bytes `{address low, address high, size, unused}` at `0x110 + 0x100 * stage + 0x10 * i`. Stage numbers follow `StageSlot` (vertex 0, tess control 1, tess evaluation 2, geometry 3, fragment 4); compute uses the window at `0x310`, which is the tessellation-evaluation window (`C0SsboWindowBase`).
* Words `0x640`, `0x644`, `0x648` are base vertex, base instance and draw id. `NvnEnvironment::GetReplaceConstBuffer` tells the recompiler to replace them with the Vulkan draw-parameter built-ins, so no uniform write is needed.
* The generated code still *reads* the table to compute `offset = address - (c0_lo & ~0xF)` for every storage-buffer access, so we really write the table, even though the storage buffer is also bound as a descriptor.
* We allocate `kC0Size = 0x700` bytes per stage.

**c[1] details.** The environment reports `is_proprietary_driver = true`, which makes the recompiler fold every immediate-offset c[1] read to the real constant. Dynamic reads (for example indirect-branch jump tables, which the recompiler lowers to compare chains) are still emitted as buffer reads, so c[1] must also exist as a bound buffer.

**c[2] details.** Texture handles are 32-bit words at `0x20 + 8 * slot` (32 slots) and image handles at `0x120 + 8 * slot` (8 slots). Real handle values change from draw to draw, so they must never be baked into the SPIR-V. `NvnEnvironment::ReadCbufValue(2, off)` returns a *slot token* (`0x7C000000 | slot`) instead. Later questions the recompiler asks about "this handle" (texture type, integer format) carry that token, which tells the environment which slot is meant. At draw time the real handle for the slot is looked up in the bound texture and sampler pools (`pool_resources.h`).

A handle's low 32 bits are `texture id | sampler id << 20` (20 bits and 12 bits), the same split as Eden's `TextureHandle`.

**Mapping of uniform-buffer indices (`c[3 + i]`) is [inferred]**: it fits every size and slot comparison we made (for example a shader's used size of one bank was 8 bytes larger than the bound size of NVN binding 0), but it was not proven.

*Sources: src/program/program_abi.h (constants `kC0*`, `kC2*`, `kPseudoHandleTag`), nvn_environment.cpp, descriptors.cpp (`FillC0Table`); src/texture/texture_handle.h*

## 4. The descriptor model on the host

### 4.1 One universal layout

Vulkan validation rule `VUID-vkCmdDraw-None-08878/08879` says that **all shader objects bound for one draw must have identical descriptor-set-layout arrays and identical push-constant ranges**. The recompiler, left alone, numbers bindings densely per pipeline (vertex first, then fragment), so a vertex shader and a fragment shader would end up with incompatible layouts.

Our answer: every shader of every stage is created with the same five set layouts (one set per graphics stage slot) and no push constants. Binding numbers are fixed per NVN slot, and after translation we patch the `Binding` and `DescriptorSet` decorations in the SPIR-V (`PatchSpirvDescriptors`) from the recompiler's dense numbers to the fixed ones. Any vertex, tessellation, geometry and fragment shader can therefore be bound together without a pipeline-layout cache.

| Bindings | Descriptor type | Meaning |
|---|---|---|
| 0..16 | uniform buffer | binding = bank index: c[0], c[1], (c[2] unused), c[3 + i] = NVN uniform buffer `i` |
| 17..32 | storage buffer | NVN storage buffer `i` (16 slots) |
| 33..64 | combined image sampler | texture slot `i` (32 slots) |
| 65..72 | storage image | image slot `i` (8 slots) |

That is 73 bindings per stage set (`kNumBindings`). Compute uses set 0 of the same layout array.

### 4.2 Why descriptor buffers

Descriptors are written into a persistently mapped **descriptor buffer** (`VK_EXT_descriptor_buffer`), a 64 MiB ring (`kRingSize` in `program_device.cpp`), and selected per stage with `vkCmdSetDescriptorBufferOffsetsEXT`. One stage's set is one ring allocation; on the test GPU it is **576 bytes** because NVIDIA's descriptors are small bindless handles **[measured]**. The ring tracks timeline values, so it never overwrites data a running submission still reads; if it must wait, it waits and logs a warning.

We compared four mechanisms in a micro-benchmark (descriptor sets, push descriptors, descriptor buffer, descriptor buffer with cached texture descriptors). With the load of one scene (70 draws per frame, 300 texture binds and 270 uniform binds per frame) every variant cost 12 to 24 microseconds of CPU per frame and the GPU time was identical **[measured]**. So the choice is structural, not a speed claim. Descriptor buffers fit the five-set layout, are plain memory writes, need no pool-exhaustion handling, and are easy to test. Runtime-indexed descriptor arrays were not needed: in the shaders of the game we studied no texture is indexed dynamically (with one exception listed in [section 11](#11-what-fails-to-translate-and-other-limits)).

### 4.3 What the draw path does

Per draw (`program_interface.h`, `descriptors.cpp`):

1. `ResolveProgram` picks (or waits for) the shader variants for the current draw state.
2. `BindProgramShaders` calls `vkCmdBindShadersEXT` for all five graphics stages (null for absent ones).
3. For each stage with a shader, the stage's resources (NVN uniform buffers 0..13, storage buffers 0..15, texture handles 0..31, image handles 0..7) are collected, the c[0] table is filled, and `EmitStageDescriptors` writes exactly the descriptors the shader declares (`StageInterface`) into the ring.
4. The draw is recorded. When consecutive draws in one submission produce identical inputs, a per-submission **stage descriptor-set memo** reuses a set already in the ring (a 128-bit digest of every input). `NVNVK_DESC_VERIFY` recomputes every memo hit from scratch and compares bytes (see [texture backing, audits](texture-backing.md#12-audits)).

**Resource policy (deliberate deviations).** A uniform buffer, storage buffer, texture or image that the game did not bind gets a defined stand-in so that the draw stays valid: a zero uniform buffer, a writable sink storage buffer, a 1x1 zero image of the type the shader declared (including integer, depth and multisample variants) and a comparison sampler for depth. A warning-grade "problem" string is recorded. A uniform buffer is bound with `range = min(max(NVN size, bytes the shader may read), readable bytes in the pool)`; on the real GPU reads past the NVN size return zero, here they read neighbouring pool bytes **[inferred]**. A bound texture whose view type differs from the type the shader was compiled for is adapted when possible (2D to 2D array, 2D array to 2D with one layer, and the same for 1D); any other mismatch is reported as a problem and the stand-in is used (`PoolResolver::TextureAs`).

*Sources: src/program/{program_abi.h,program_device.cpp,descriptors.cpp,program_interface.h,pool_resources.h}; src/nvn_vk_draw.cpp (memo)*

## 5. The translator and our glue

### 5.1 Eden's shader_recompiler

The translator is the `shader_recompiler` library from the Eden emulator (which inherits it from yuzu). It decodes Maxwell SASS, builds control flow, lifts the code into its own SSA intermediate representation (IR), runs optimisation passes, and emits SPIR-V through the **sirit** library. We use it exactly as Eden's Vulkan renderer does, which is why the output is the same kind of SPIR-V that Eden's own Maxwell path produces. See [CREDITS](../CREDITS.md) for the authors and licences.

The steps in `TranslateStage` (`translator.cpp`):

1. Build the environment (`NvnEnvironment`, below).
2. `Flow::CFG` starting at the right offset (graphics: behind the SPH; compute: first instruction).
3. `TranslateProgram` (front end, SASS to IR, with the passes).
4. `BuildRemap`: map the recompiler's dense bindings to our universal bindings, or fail with a precise message if the shader needs something the model cannot express.
5. `ConvertLegacyToGeneric` (graphics) and `EmitSPIRV`.
6. `PatchSpirvDescriptors` rewrites the decorations.
7. Fill the `StageInterface`: which uniform buffers, storage buffers, textures and images the shader uses, with types, plus vertex inputs, fragment outputs and similar facts. This structure is stored in the disk cache next to the binary, so a cache hit never needs the SPIR-V.

If the shader uses image atomics, the translation is repeated once with integer-image answers, because the SPIR-V for an atomic on an image must use an integer sampled type.

Run-time settings: `convert_depth_mode = false` (NVN's depth range is zero-to-one, like Vulkan), `y_negate = false` (origin handling is a viewport flip in the draw path), `previous_stage_stores = all` (the fragment shader is translated per blob, never per vertex shader), and `generic_input_types` from the vertex-attribute answers. Resolution scaling must be off: a shader that needs the render-area or rescaling uniforms fails translation instead of rendering wrongly.

### 5.2 NvnEnvironment

`Shader::Environment` is the interface through which the recompiler asks about everything it cannot see in the code. `NvnEnvironment` (`nvn_environment.cpp`) answers from the blob. A fresh one is created per translation, so translation is thread-safe.

| Recompiler asks for | Answer |
|---|---|
| `ReadInstruction(a)` | The snapshot's data section at byte `a`. Reads outside it are counted and make the translation fail. |
| `ReadCbufValue(1, off)` | The c[1] constants behind the data section (reads beyond them count as "unbacked" and return 0). |
| `ReadCbufValue(2, off)` | A slot token for the texture table (`0x20 + 8*i`, i < 32) or image table (`0x120 + 8*i`, i < 8); anything else is a recorded problem. |
| `ReadCbufValue(0 or 3+, ...)` | 0: these banks stay run-time uniform-buffer reads. |
| `ReadTextureType`, `IsTexturePixelFormatInteger` | The *specialisation answer* for that slot (default: 2D, not integer). |
| `ReadTexturePixelFormat` | Never expected: the host info says SNORM buffers are supported. If it is called, the translation fails loudly. |
| `ReadViewportTransformState` | 1 (scale/offset viewports only). |
| `TextureBoundBuffer` | 2 (handles live in c[2]). |
| `GetReplaceConstBuffer(0, 0x640/0x644/0x648)` | Base vertex, base instance, draw id built-ins. |
| `LocalMemorySize`, `SharedMemorySize`, `WorkgroupSize` | From the SPH (local memory) or the control section (compute). |
| `HasHLEMacroState` | true. |

### 5.3 Profile and host info from the real device

`MakeShaderHostInfo` (`shader_host.cpp`) builds Eden's `Profile` and `HostTranslateInfo` from the actual Vulkan device, the same way Eden's `vk_pipeline_cache.cpp` does: float-control capabilities, subgroup stages, 8/16/64-bit integer support, demote, viewport-index in non-geometry stages, descriptor limits, and so on. One NVIDIA-specific workaround is kept (`has_broken_fp16_float_controls`). A profile that claims a feature the device lacks makes the recompiler emit SPIR-V the validation layer rejects (we hit this once with a hand-built profile **[measured]**), so the profile always comes from the device.

The same function computes the **host key**: a hash of the translator ABI version (`kTranslatorAbiVersion`, currently 2), the profile and host-info bytes, the driver id, the shader-binary UUID and version, and the transform-feedback capability. It names the cache directory (section 10).

The layer needs these device features. If one is missing, `MakeShaderHostInfo` logs which ones and the program backend cannot start, so every `nvnProgramSetShaders` call fails: `VK_EXT_shader_object`, `VK_EXT_descriptor_buffer`, `VK_EXT_vertex_input_dynamic_state`, `VK_EXT_extended_dynamic_state3`. `VK_EXT_transform_feedback` is optional but needed for stream-out programs.

### 5.4 SPIR-V size and capabilities

For the shaders we studied, SPIR-V averaged 44 KiB per stage (largest 217 KiB) and used a handful of optional capabilities (16-bit integers, demote-to-helper-invocation, draw parameters, subgroup shuffle/quad/vote/ballot, float16, a few others) **[measured]**. All were available on the test GPU. SPIR-V is never persisted (see section 10).

### 5.5 Transform feedback

Some programs capture vertex output into buffers ("stream-out"). The declaration is in the control section, derived by us from the blobs that use it and cross-checked against each program header's output map, so treat it as **[inferred]**:

| Field | Location | Meaning |
|---|---|---|
| stride of buffer `k` | `u16` at `0x6dc + 2k` | bytes per captured vertex (`k` = 0..3) |
| active flag of buffer `k` | `u8` at `0x6e8 + k` | the buffer captures something |
| component count of buffer `k` | `u32` at `0x4dc + 0x80k` | 32-bit components captured (1..4; stride must equal 4 x count) |
| captured vector of buffer `k` | `u32` at `0x0dc + 0x80k` | `0x20` + index of the generic output vector |

Every other word of the two `0x200`-byte tables must be zero; anything else is reported as "not understood" and the translation fails rather than guessing. `ApplyXfb` turns the layout into `XfbBuffer/XfbStride/Offset` decorations and, because Vulkan requires a statically written point size when drawing points, sets a fixed point size for stream-out vertex shaders that do not write one. Without `VK_EXT_transform_feedback` such programs fail to translate.

*Sources: src/program/{translator.cpp,translator.h,nvn_environment.cpp,shader_host.cpp,program_abi.cpp}*

### 5.6 The recompiler adapter and its size canaries

`ShaderTranslatorAdapter` (`src/program/shader_translator_adapter.{h,cpp}`) is the **only place that assigns members** of `Shader::Profile`, `Shader::HostTranslateInfo` and `Shader::RuntimeInfo`. `shader_host.cpp` and `translator.cpp` call `FillProfile` / `FillRuntimeInfo`; the one exception is `ApplyXfb` in `translator.cpp`, which still fills the transform-feedback fields of `RuntimeInfo` and is therefore named in the canary message.

**Canaries.** The adapter `static_assert`s both `sizeof` and the **number of members** (counted with an aggregate-initialisation member counter) of the three structs. For this snapshot (Eden `fecc1b4` plus the tree it was built in):

| Struct | `sizeof` | Members |
|---|---|---|
| `Shader::Profile` | 104 | 72 |
| `Shader::HostTranslateInfo` | 56 | 19 |
| `Shader::RuntimeInfo` | 5328 | 18 |

13 OpenGL/GLASM-only `Profile` members are listed explicitly in `FillProfile` as unused (the SPIR-V backend never reads them), so that every member is accounted for.

**Why.** A new upstream field that nobody sets stays zero. That silently changes the emitted SPIR-V, and the struct's bytes also enter the shader cache key (the host key, section 5.3), so the disk cache would be keyed on a configuration nobody reviewed. A compile-time failure is cheaper than a wrong picture.

**When an assert fires:** (1) read the upstream change and review the new member; (2) decide what it means for NVN (a new `support_*` flag usually mirrors the Vulkan feature behind it); (3) set it in `FillProfile` / `FillRuntimeInfo` (or list it as unused); (4) update the constants in `shader_translator_adapter.cpp`, the table above and, if the translator ABI changed, `kTranslatorAbiVersion`.

**`src/compat/`** holds shims for the **vendored** provider only (`NVNVK_SHADER_RECOMPILER_PROVIDER=vendored`, the default of a standalone build): `shim/common/{common_types,logging,assert,settings}.h` stand in for four of the emulator's `common/` headers that the recompiler includes (`NvnVk::CompatLog` is defined by the library and forwards to `Host::Log`); the other eight `common/` headers it needs are copied verbatim into `third_party/eden-shader-recompiler/common/`. The shim directory must **never** be on the include path of a host that has its own `common/` (it would shadow it); CMake refuses `vendored` when a target named `common` or `shader_recompiler` exists. `tools/maintainer/sync-recompiler.sh` re-syncs the snapshot and runs the canary above. See [building.md](building.md#7-updating-the-vendored-recompiler) and [hosting.md](hosting.md#4-cmake-integration).

## 6. Specialisation: variants of one shader

A translated shader depends on a few things that are only known from draw state. The translator records every such question it asks (`QueryId`: a texture slot, an image slot or a vertex-attribute location). The **answers** are one byte each: for textures `type | integer << 4`, for attributes the attribute type (float, signed int, unsigned int, signed scaled, unsigned scaled).

* **Variant 0** is translated with default answers (2D, float) as soon as a blob is first seen.
* At draw time `StageEntry::VariantFor` turns the draw state (what is bound at each queried slot, the vertex attribute types) into an answer vector. If it equals variant 0's answers, variant 0 is used. Otherwise a variant for that exact vector is created (once, at urgent priority).
* An unbound slot answers "unknown", which reuses variant 0's answer, so unbound slots never create variants.
* **Alpha test.** Every fragment shader that writes render target 0 carries five `QueryKind::AlphaTest` queries: the function
  (`nvnColorStateSetAlphaTest`, 0 = ALWAYS = no test, else the NVN value NEVER 1 .. GEQUAL 7) and the four bytes of the
  `nvnCommandBufferSetAlphaRef` reference (0 while the function is ALWAYS, so the reference creates no variants then). A non-ALWAYS answer
  sets the recompiler's `RuntimeInfo::alpha_test_func / alpha_test_reference`: compare RT0 alpha with the baked reference, discard on
  failure. ALWAYS gives byte-identical SPIR-V to the old default. The draw cache signature includes the effective function and reference.
  `NVNVK_ALPHA_TEST=0` disables it (alpha tests are then reported as not implemented and ignored).
* Everything else (blend, depth, stencil, cull, render-target formats, viewport, sampler state, vertex strides) is **dynamic state** with shader objects and never reaches the compiler.
* Contents of constant buffers c[0], c[2] and c[3+] never enter the SPIR-V, so changing uniform data or texture handles never invalidates a shader.

Variants are rare. One note counts 43 non-default variants among about 8.8 thousand blobs in one session of a district scene **[measured]**, so speculative multi-key precompilation was judged not worth it.

Cache and `used.list` keys are `(blob hash, answers)`.

*Sources: src/program/{program_spec.h,shader_manager.cpp (`VariantFor`),translator.cpp (`AnswerFor`)}*

## 7. Shader objects, and the pipeline backend

NVN programs are bound separately from render state, and a game can bind thousands of combinations. With classic Vulkan pipelines every combination of shaders and fixed-function state is its own compile. Where the device has it we instead use **`VK_EXT_shader_object`**:

* One `VkShaderEXT` per *stage* (unlinked), created with the universal set-layout array, `nextStage` hints filled in.
* All fixed-function state is dynamic: the draw path (`SetupDrawState` in `nvn_vk_draw.cpp`) sets every dynamic state at the first draw of each command buffer and then only the groups that changed.
* So the compile count follows the number of unique *stages* (about 1.0 variants per stage in practice), not the number of state combinations.

With shader objects the layer creates no `VkPipeline` for NVN programs, graphics or compute. (The texture module has its own small compute pipelines for de-swizzle and ASTC kernels; see [texture backing](texture-backing.md).)

We can also read a shader object's compiled **binary** back (`vkGetShaderBinaryDataEXT`) and later recreate the object from it (`VK_SHADER_CODE_TYPE_BINARY_EXT`). That is the basis of the disk cache. A binary is only valid for the same driver, so a rejected binary (`VK_INCOMPATIBLE_SHADER_BINARY_EXT`) deletes the record and falls back to translating again.

**Pipeline backend.** Devices without `VK_EXT_shader_object` (every Android driver; forced on a desktop with `NVNVK_PIPELINE_BACKEND=1`) use pipelines instead (`program/pipeline_cache.{h,cpp}`; requirements and switches in [nvn-layer.md, section 6.5](nvn-layer.md#65-pipeline-backend)). A stage is a `VkShaderModule` (`ProgramDevice::CreateStage`); the disk-cache record holds its SPIR-V (`ProgramDevice::StageRecord`), and the stage's id in the pipeline key is a hash of that SPIR-V. A graphics pipeline is looked up per draw by stage ids + attachment formats + the state the device cannot set dynamically; it is built at the first draw that needs it, from graphics-pipeline-library parts (fast link) when the device has `VK_EXT_graphics_pipeline_library`, otherwise as one pipeline. A compute program gets one compute pipeline. Every creation goes through one `VkPipelineCache`, persisted under `<cache dir>/pipelines/`. The descriptor model (section 4) is unchanged. The first measurements are in nvn-layer.md, section 6.5: about 1 s of pipeline creation in the first 150 s of a cold boot, 77 ms with a warm pipeline cache.

Why shader objects where possible? On the test machine the cost of compiling a vertex+fragment pair with all state fixed was already dominated by the driver (mean 35 ms **[measured]**), and a pipeline-per-state design multiplies that by the number of distinct render states; the pipeline backend keeps that number small by leaving as much state dynamic as the device allows.

*Sources: src/program/program_device.cpp (`CreateStage`, `StageRecord`), pipeline_cache.cpp, shader_host.cpp*

## 8. First run and cold-cache stutter

Translation is cheap; the *driver* compile is what costs time.

| What | Result | Conditions |
|---|---|---|
| Translation per stage, 1 thread | mean 0.98 ms, p50 0.46, p99 9.2, max 20.6 ms; about 1.3 us per SASS instruction | 8592 unique stages of one game, Eden's recompiler, **[measured]** |
| Whole library translated | 8.4 s of CPU | same |
| Driver compile of a vertex+fragment pair, cold | mean 35 ms, p50 29, p99 132, max 189 ms | 2815 pairs, one thread, `vkCreateGraphicsPipelines`; shader objects (unlinked) 36.7 ms mean, **[measured]** |
| Same with NVIDIA's own disk cache warm | 0.15 ms (pipelines), 2.9 ms (shader objects) | same machine, second pass |
| Recreate a pair from our stored binary | 2.0 ms mean (p99 5.4), about 50 KB per pair | first 400 pairs, **[measured]** |
| Create one stage, cold vs from our cache | 33 ms vs 1.3 ms | 1000 stages, 6 workers; earlier build, **[measured]** |

The game creates all of its programs while it loads, but only a small fraction is ever drawn. One title-screen trace issued 25195 `SetShaders` calls (8592 unique stages) and bound only 50 programs in 3428 frames **[measured]**. Gameplay scenes bind many more.

### 8.1 What a first launch looks like

With an empty cache (or after a driver update, which changes the host key):

1. During loading, every unique blob is registered with the shader manager. Under the default `Stored` policy a low-priority background thread pair translates each blob, compiles it, writes the cache record and destroys the shader object again (section 9).
2. The first draw that needs a shader which has no ready variant waits for an **urgent** job: translation plus a driver compile, 20 to 35 ms typical, p99 around 130 ms.
3. The next launch finds records for everything the first run warmed up, and `used.list` tells the manager which shaders to have ready before the first draw (section 10).

Measured on earlier builds of this layer (scripted title-to-first-scene runs, GPU and CPU shared with other jobs, so absolute times are noisy):

| Case | Draw waits | Total wait | Worst wait | Notes |
|---|---|---|---|---|
| Both caches cold (ours and the driver's), eager-all policy | 159 | 4.6 s over 110 s | 133 ms | older policy; background queue still had thousands of jobs at the end |
| Our cache cold, driver cache warm, old equal-worker policy | 94 | 5.0 s | 369 ms | the old policy let bulk work occupy every worker |
| Our cache cold, driver cache warm, three-priority policy | 77 | 0.26 s | 22 ms | |
| Our cache cold, same, drop draws until ready (`NVNVK_SHADER_WAIT=skip`) | 0 | 0 | - | 310 draws were dropped in a cold run; geometry pops in a few frames later |
| First launch, normal load (cold-start experiment) | 159-190 | 3.5-14 s | 178 ms | start to first scene took about 4.5 s longer once; warming all 8653 blobs finished after about 170 s with 2 background threads; cache about 260 MB |

**Limits of these numbers.** They were taken with the earlier `All` policy; the shipped default is `Stored`. The `Stored` policy changes the cold-start picture (translation and compile still happen, but no shader object is kept), and **the first-run behaviour of the final default build with a completely cold cache was not measured** **[unverified]**. The notes of the final integration test say the same: nothing was measured with a cold shader cache on the real display. Treat "a few hundred milliseconds to a few seconds of stutter spread over the first minutes" as the honest expectation, not a promise.

## 9. The shader manager: threads, priorities, policies

`ShaderManager` (`shader_manager.h/.cpp`) owns the worker threads, the three job queues and the disk cache. It holds one `StageEntry` per unique blob hash. An entry holds the immutable blob and its variants (`Queued`, `Working`, `Ready`, `Failed`). Programs keep `shared_ptr<StageEntry>`, and an entry nobody holds dies with its program. Deduplication is by blob hash: the guest thread only reads, validates and hashes a blob and never waits for a compile (4.3 microseconds per two-stage `nvnProgramSetShadersExt` on the test machine **[measured]**).

### 9.1 Priorities

| Queue | Filled by | Served by |
|---|---|---|
| **Urgent** | A draw needs a variant that is not ready (`WaitFor` / `Prioritize`), or a new specialisation. | Foreground workers, always first. |
| **Prefetch** | A blob the `used.list` knows about, seen at `SetShaders`; a program bound by the guest (bind-time hint, below); the other known variants of a used blob once its default variant is ready. | Foreground workers, after urgent jobs. |
| **Normal** | Bulk warm-up of everything else, depending on the policy. | Background workers (or foreground ones when there are none). |

### 9.2 Threads

| Pool | Count | Notes |
|---|---|---|
| Foreground (`NvnShaderFg`) | `clamp(hardware threads / 4, 2, 4)`, or `NVNVK_SHADER_THREADS` (1..64) | Take urgent and prefetch jobs only, so an urgent request always finds a free worker. |
| Background (`NvnShaderBg`) | 2, or `NVNVK_SHADER_BG_THREADS` (0..16) | Run at nice 19 (lowest CPU priority). Only exist for the `Stored` and `All` policies. |

The log line `program backend: N foreground + M background (nice 19) shader worker threads, eager=...` states what is in use. The translator keeps per-thread object pools, so workers never share translator state. With 24 busy threads we saw per-shader CPU time inflate (mean 3.1 ms, p99 40 ms) because of cache and SMT contention, which is why the pool is small **[measured]**.

### 9.2.1 The "Stored" and "eager" policies

`EagerPolicy` controls the Normal queue (`NVNVK_SHADER_EAGER`):

| Value | What happens to blobs that no draw has asked for yet |
|---|---|
| `stored` (**default**) | Only blobs in `used.list` are made ready before their first draw. Every other blob is translated, compiled and stored in the disk cache in the background and the shader object is destroyed immediately (`ShaderManager::Warm`). A first draw of such a blob creates the object from the stored binary, which costs about 3 ms and never translates. |
| `all` ("eager") | Every blob is realised in the background and stays resident, so later scenes never wait. Costs about 190 KiB of driver memory per shader object (about 1.6 GB for the game's 8.7 thousand blobs, a code-comment estimate). |
| `used` | Only `used.list` blobs are prepared; the rest compile at their first draw. |
| `none` | Nothing ahead of the first draw except urgent jobs. |

Measured effect of `stored` against `all`, warm cache and `used.list`, district scene, 60 fps mode, three interleaved runs each, medians **[measured]**:

| | `all` | `stored` |
|---|---|---|
| Process peak RSS | 10013 MB | 8370 MB (-1.64 GB) |
| CPU seconds in the first 60 s | 111 | 87 |
| `vkCreateShadersEXT` worker time | 26 s | 1 s |
| fps and replay time | no difference seen | |

The cost shows up when shaders are *not* in `used.list` (a new area, or no list): in one run without a list, 287 draws waited 815 ms in total (mean 2.8 ms, max 26.6 ms, one wait above 10 ms) over 70 s. That run is **n = 1**.

### 9.3 Bind-time hint

`nvnCommandBufferBindProgram` runs when the guest *records* a command buffer, a frame or more before the draw replays. `HintProgramBind` (`program_backend.cpp`, called from `nvn_vk_api_commands.cpp`) queues each stage's default variant once at Prefetch priority if it is not ready yet. In one warm district run this took urgent jobs from 5 to 0 and draw waits from 5 (21 ms total) to 0. Single run, warm cache; the effect with a cold cache was **not measured** **[measured, n = 1]**. Switch: `NVNVK_SHADER_BIND_HINT=0`.

### 9.4 Draw wait policy

`ResolveProgram` is called per draw with a `WaitPolicy`:

* `Block` (default): wait for a variant that is not ready, at urgent priority, so the picture is exact. The stall is the urgent job's latency: one free worker plus its own compile.
* `Skip` (`NVNVK_SHADER_WAIT=skip`): report `Pending` and drop the draw until the shader is ready. No stall, but geometry is missing for a few frames.

A variant that failed to translate makes `ResolveProgram` return `Failed`; the draw path then skips the draw and logs "program unusable" with the reason. A variant is marked ready before its cache record is written (`NVNVK_SHADER_FINISH_FIRST`, default on), so a draw waits for the compile, not for disk IO.

### 9.5 Shutdown

The Context shutdown hook stops the workers (running jobs finish), destroys the shader objects while the device is still alive, and marks the manager dead; entries that outlive it only drop their handles.

*Sources: src/program/{shader_manager.h,shader_manager.cpp,program_backend.cpp}; src/nvn_vk_draw.cpp (`ShaderWaitPolicy`, program unusable)*

## 10. The on-disk cache and `used.list`

### 10.1 Where and what

Default directory: `$NVNVK_CACHE_DIR`, else `$XDG_CACHE_HOME/nvnvk`, else `~/.cache/nvnvk`. [unverified] whether the launcher exposes or overrides the path through its config file; see the user documentation. Layout:

```
<cache dir>/shaders/<host key, 16 hex digits>/<last 2 hex digits of the blob hash>/<blob hash>-<answers hash or "default">.nvs
<cache dir>/shaders/<host key, 16 hex digits>/used.list
```

One record is: magic `NVSC`, format version 1, host key, blob hash, the answers, the serialised `StageInterface`, the driver binary, and a 128-bit checksum of everything before it. A record that fails any of those checks counts as a miss: the shader is translated again and the record is overwritten. A record whose binary the driver rejects (or whose stage does not match) is deleted. Records are written to a unique temporary name and renamed, so concurrent writers and readers never see a partial file. A record is about 25 KB on average **[measured]**; the whole library was 260 MB for about 8.65 thousand blobs and 263 MB for 8.8 thousand **[measured]**. We never evict records.

**The host key changes with** the translator ABI version, the profile and host info bytes, the driver id, and the shader-binary UUID and version. After a driver update or a translator change the new key names a new directory and the old one becomes dead weight; delete it by hand.

NVIDIA's own driver cache is independent of ours and has a default size limit that can evict entries. Ours avoids depending on it, and also works on other vendors in principle **[unverified]**.

With shader objects SPIR-V is deliberately never stored: a hit does not need it, a miss re-translates in about a millisecond, and not keeping it avoids SPIR-V versioning problems. The pipeline backend has no driver binary to store, so its records hold the SPIR-V (under a host key of their own, which includes a marker for that backend); the driver-specific compiled code is kept by the `VkPipelineCache` file instead (section 7).

### 10.2 `used.list`

A text file, one line per shader variant a draw or dispatch really used in an earlier session: `<32 hex digits blob hash> <answers as hex, or "-" for the default variant>`. It is read at startup; new variants are appended once, by the cache's writer thread (one `O_APPEND` write per line through a descriptor it keeps open; the draw that noted the variant only queues the line). A torn last line from a crashed session is ignored. At `SetShaders` time every blob in the list is queued at Prefetch priority, and when its default variant is ready the other known variants of that blob follow. This is why the second run of the same scenes sees almost no waits: in a measured two-run pair with a warm cache, the run without a list yet had 26 draw waits (35 ms total) and the second run with the list had 0 **[measured]**. Those were the same scenes the list had been built from, so it says nothing about scenes not seen before.

### 10.3 Seeding

If the cache directory has no files and `NVNVK_CACHE_SEED` lists other cache directories (colon separated), the first one that has a subdirectory for the same host key is hard-linked (records) and copied (`used.list`) into place. A cache from a different driver or translator version has a different key and is never used. Because the key contains the driver version, a cache cannot be shipped with the program.

### 10.4 Writes never block a worker or a draw

Record writes (temp file, rename), removals of rejected records and `used.list` appends run on one low-priority thread per cache, `NvnCacheIO` (`src/nvn_vk_async_writer.h`); translation workers and warm-up jobs only encode the record and queue it. Records still in the queue are answered from memory by `Load` and `Contains`, so a variant stored a moment ago is never translated twice. The queue holds at most 64 MiB (`NVNVK_SHADER_STORE_QUEUE_MB`); a record that does not fit is dropped and counted (`stores_dropped` in the program backend line), and the shader is translated again in a later session. At shutdown the writer gets 2 s, then whatever is left is abandoned (the exit never waits for a stuck disk). Loads stay on the workers, read with `O_NOATIME` (with relatime the first read of a fresh record would dirty its inode, which on btrfs joins the transaction commit), and are timed (`cache loads ..., max ... ms`). At startup the writer removes the temp files (`<record>.tmp<n>.<pid>`) of sessions that were killed.

Why: in 0.4.0 the workers wrote the records themselves. On a btrfs file system whose transaction commit was slow (other processes writing), every `open(O_CREAT)` of a record waited for seconds; with all six workers stuck, a draw that needed a new shader waited (10.7 s observed) while holding the submit lock, and the guest core waiting on its fence froze the picture (audio went on). A version whose shader ABI changed re-translates and stores about 2000 shaders during the first minutes of play, which made it happen on every run. `NVNVK_TEST_STORE_DELAY_MS` makes every record write sleep, and `NVNVK_ASYNC_IO=0` puts the writes back on the callers: together they reproduce the freeze.

*Sources: src/program/{shader_cache.h,shader_cache.cpp,used_list.h,used_list.cpp,shader_host.cpp}*

## 11. What fails to translate, and other limits

Everything on this list comes from one game's shaders and from our own bring-up. "Fails" means the shader gets no variant, the program is reported as "program unusable", and draws or dispatches that use it are skipped with a log line.

### 11.1 Things that fail by design

| Case | Why | Status |
|---|---|---|
| A texture handle read dynamically from c[2] (a texture *array* indexed at run time) | The descriptor model supports static slots only. Message: "c[2] (texture handle table) is read dynamically as a uniform buffer". | One fragment shader of one game; not drawn in any scene we reached **[measured]**. Will matter where it is first drawn **[inferred]**. |
| Compute shaders whose storage-buffer table is outside the compute window at `c[0][0x310..]` | The compute window is taken from Eden's convention; some shaders read the table at lower offsets (`0x260` and up). | 8 compute shaders of one game fail; none was dispatched in the reached scenes **[measured]**. An older note counted 6 (and another 1); the latest count is 8. The right index-to-binding mapping for compute is **[unverified]**: no such dispatch ever ran. |
| Texture buffers, image buffers, descriptor arrays, separate sampler handles, bindless handles outside c[2] | No place for them in the model. Each gives a specific message. | 0 occurrences in the shaders studied. |
| Dual vertex programs ("vertex A") | Rejected when the blob is read. | None in the game. |
| Shaders needing render-area or resolution-rescaling uniforms | Reported instead of rendered wrongly; run with resolution scaling off. | |
| Stream-out program without `VK_EXT_transform_feedback`, or an undecodable stream-out declaration | See section 5.5. | |
| `ReadTexturePixelFormat` reached | Not expected; fails loudly. | 0 times. |

### 11.2 Known limits that do not fail

* **Semantics are not proven.** The recompiler accepted and produced valid SPIR-V for all 8592 stage blobs of one game (8591 passed `spirv-val`; the one failure was an environment default in the test harness, fixed by the image-atomic rule) and the NVIDIA driver compiled them under the validation layer with 0 messages on the sampled programs **[measured]**. That proves "valid SPIR-V", not "computes what the game expects". Image comparison against Eden's own Maxwell path found boot, title, intro and menus within about 0.01 SSIM of the Eden-versus-Eden noise floor, and a real, reproducible difference in station floors and walls (SSIM 0.889 against a floor of 0.985-0.987) **[measured]**. We suspect the layer's anisotropic filtering is the more faithful of the two there **[inferred]** (Eden decodes the sampler's anisotropy field as `1 << code`, the hardware table is 1, 2, 4, 6, 8, 10, 12, 16), but this was not proven.
* **Rectangle textures.** Eden's recompiler produces invalid `OpImageQuerySize` result types for 2D-rect textures in texture-query shaders (947 shaders of one game would be affected if a rect texture were ever bound). Whether the game binds one is unknown.
* **Tessellation and geometry shaders** are accepted by the code but untested: the game we studied has none.
* **Undefined interpolants.** 794 of 14072 vertex+fragment combinations have a fragment shader reading an input the vertex shader never writes. We link per blob, so such inputs are undefined; harmless on NVIDIA **[measured]**, untested elsewhere.
* **Uniform buffer sizes.** The shader may declare more uniform bytes than the NVN buffer holds; the GPU then reads neighbouring pool memory instead of zeros. The draw path notes it as "cbuf N: NVN size < declared".
* **Unbound-resource stand-ins** are 1x1 images; there is no stand-in for a cube-array or 3D depth combination.
* **Fallback ring and arena** are created lazily and never shrink.
* **Tests.** The repository tests the pure-logic parts of `program/` on synthetic data (`tests/units/test_program_abi.cpp`: control-section parsing; `tests/gpu/test_program_backend.cpp`: the c[0] table, SPIR-V descriptor patching, stage-interface serialisation, shader-cache records and files; `tests/gpu/test_executor.cpp` for the replay path). Translating **real game shaders** is not tested here: those checks need a game and are described as maintainer procedures in [testing](testing.md). The earlier test programs that depended on dumps of game shaders are not part of this repository.
* **Hardware.** One GPU (an NVIDIA laptop GPU) and one driver family. AMD, Intel and open-source drivers have not been run, so the `needs_demote_reorder`, `need_gather_subpixel_offset` and similar profile switches for those drivers are inherited from Eden and untested here.

*Sources: src/program/{translator.cpp,descriptors.cpp}*

## 12. Developer switches

These environment variables exist in the code today (each verified with `grep` in `src/`). They are for developers, **they may change or disappear**, and none is part of the supported user interface (the host's own configuration, and `NvnVk::Config`, are).

| Variable | Effect |
|---|---|
| `NVNVK_SHADER_CACHE=0` | Disable the disk cache. |
| `NVNVK_CACHE_DIR=<dir>` | Cache root. |
| `NVNVK_CACHE_SEED=<dir>:<dir>` | Seed an empty cache from a compatible one (section 10.3). |
| `NVNVK_SHADER_USED_LIST=0` | Do not read or write `used.list`. |
| `NVNVK_SHADER_EAGER=stored\|all\|used\|none` | Background policy (section 9.2.1). An unknown value warns and uses `stored`. |
| `NVNVK_SHADER_THREADS=<n>` | Foreground workers. |
| `NVNVK_SHADER_BG_THREADS=<n>` | Background workers (0 makes the foreground workers do bulk jobs too). |
| `NVNVK_SHADER_WAIT=skip` | Drop a draw whose shader is not ready instead of waiting. |
| `NVNVK_SHADER_LOG=1` | One log line per realised variant (translate and create times, cache hit or miss). |
| `NVNVK_SHADER_WAIT_LOG_MS=<ms>` | Log every draw wait at or above this length, with the cause (default 10; 0 logs none). |
| `NVNVK_SHADER_SLOW_MS=<ms>` | Test hook: make every urgent or prefetch job take this much longer, to reproduce cold-cache waits on a warm cache. |
| `NVNVK_SHADER_BIND_HINT=0` | Turn the bind-time hint off. |
| `NVNVK_SHADER_FINISH_FIRST=0` | Write the cache record before publishing the variant. |
| `NVNVK_SHADER_STORE_QUEUE_MB=<n>` | Bound of the records queued for the cache writer thread (default 64). |
| `NVNVK_DESC_RING=sys` | Keep the descriptor ring in cached system memory instead of write-combined BAR memory (an experiment). |
| `NVNVK_VALIDATION=1` | Create the Vulkan device with the Khronos validation layer (needs the layer installed). |
| `NVNVK_DESC_VERIFY` | Recompute memoised descriptor sets and compare (a debug check; see [texture backing](texture-backing.md#12-audits)). |
| `NVNVK_NATIVE_REPORT=<file>` | Write the end-of-run report, which includes the shader-manager statistics line (translations, cache hits and stores, urgent and prefetch jobs, draw waits, bind hints). |

A short last-run summary is also written next to the shader cache (`last_run_summary.txt`; `NVNVK_SUMMARY=0` disables it).

`EDEN_NVN=trace` records NVN calls and writes the shader blobs it sees to disk. **Those files are game data: never attach them to an issue or commit them.**

*Sources: src/program/{program_backend.cpp,shader_manager.cpp,shader_cache.cpp,used_list.cpp,program_device.cpp}; src/nvn_vk_draw.cpp; src/nvn_vk_runtime.cpp; nvnvk.cpp*

## 13. Credits

* **Eden `shader_recompiler`** (Maxwell SASS to IR to SPIR-V) and its **sirit** SPIR-V emitter are the translator; they come from the Eden emulator and, before it, yuzu. We changed nothing in them.
* The Maxwell shader program header layout and the NVN constant-buffer conventions (c[0] storage-buffer table, c[1], c[2] handle table) are interoperability facts that Eden's recompiler already encodes for NVN titles; we confirmed them against the shaders of the game we support.
* Vulkan validation rules and `VK_EXT_shader_object` / `VK_EXT_descriptor_buffer` are Khronos specifications.

Full attribution and licences: [CREDITS](../CREDITS.md).
