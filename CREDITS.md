<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Credits

nvnvk implements the NVN graphics API on Vulkan. It exists because of a long chain of open-source work by other people. **Thank you.**

Nothing below claims that any person or project endorses this one. They are credited because their work is in, under, or behind this
library. The legal licence notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Other projects that implement or document NVN are
named, neutrally, in the "Related work" section of the [README](README.md).

## Emulator work this library leans on

- **yuzu** (yuzu Emulator Project and contributors) and **Eden** (Eden Emulator Project and its contributors;
  <https://git.eden-emu.dev/eden-emu/eden>), the emulators the reference host is built on. Three things of theirs matter to this library:
  the **Maxwell shader recompiler** (`src/shader_recompiler`) that translates Switch GPU programs to SPIR-V, which nvnvk **vendors unmodified**
  in `third_party/eden-shader-recompiler/` (Eden commit `fecc1b4`, with eight `src/common/` headers, upstream licence headers intact:
  GPL-2.0-or-later and GPL-3.0-or-later; see its [NOTICE.md](third_party/eden-shader-recompiler/NOTICE.md)) or uses through the host; the **ASTC decoder** shader (`astc_decoder.comp`), of which the GPU decoder in the texture module
  is a port (GPL-2.0-or-later / GPL-3.0-or-later); and the enum names and values of the texture header (`textures/texture.h`) that `tic.h` /
  `tsc.h` follow. **nvnvk is an independent project: Eden's maintainers did not write, review or endorse it, and it is not offered to them**
  (Eden's AI policy prohibits AI-assisted contributions).
- **sirit** (ReinUsesLisp and the Eden fork, v1.0.5), the SPIR-V emitter used by the shader recompiler; fetched at build time.
- The authors of the code that yuzu and Eden themselves inherited and whose notices travel with the vendored `common/` headers: the **Dolphin Emulator Project**
  and Tony Wasserka (`bit_field.h`), the **PPSSPP Project** and the Dolphin Emulator Project (`swap.h`), Jannik Vogel (`alignment.h`), Daniel James
  and Austin Appleby (`container_hash.h`), and degasus (a lookup-table generator script).
- **FasTC** (University of North Carolina at Chapel Hill), the ASTC decoding approach inherited through yuzu. Apache-2.0.

## Reference work for the Tegra X1 / NVN ABI

- **deko3d / libdeko3d** (fincs, devkitPro; <https://github.com/devkitPro/deko3d>, zlib) is the best public description of the Tegra X1 GPU as
  seen from a Switch program. **How it was used, exactly:** it was read as *documentation* of hardware layouts: the bit layout of the 32-byte
  texture image control (TIC) and texture sampler control (TSC) entries, the hardware format words and swizzles, the block-linear (GOB)
  layout and the depth/stencil word layouts. Those facts were implemented independently in `src/texture/` and `src/texture_layout.*`. A
  line-level comparison found no copied source text from deko3d. The zlib licence does not require an acknowledgement ("appreciated but not
  required"); we give one anyway.
- **nnheaders** (open-ead; a fork of ultimate-research/nnheaders; <https://github.com/open-ead/nnheaders>). Community-reconstructed Nintendo
  SDK headers. Its README credits **Shadow** (Skyline), **Shibbo** (OdysseyReversed) and **SciresM** (libvapours); the NVN header `nvn.h`
  carries an MIT notice by **h1k421** (2020), who reconstructed the NVN types from public debug information. The NVN function / enum / struct
  catalogue (`include/nvnvk/nvn_api_table.inc`, `src/catalog/nvn_types.h`) is **generated** by `tools/gen_nvn_catalog.py` from a checkout of that
  repository that you supply (`--nnheaders DIR`). **No nnheaders text is shipped**, and the JSON catalogue is not committed. The repository
  has no licence file; see [LEGAL.md](LEGAL.md), [docs/licensing.md](docs/licensing.md) and the draft request in
  [docs/upstream-issue-nnheaders.md](docs/upstream-issue-nnheaders.md).
- **The list of NVN function names** (`tools/data/nvn_main.txt`): the public strings that an application passes to `nvnDeviceGetProcAddress`.
- **switchbrew** (<https://switchbrew.org>), the community documentation of the Switch: GPU texture formats, nvdrv, kernel and services. We
  consulted it for facts.
- **envytools / Nouveau / Mesa (NVK, NAK)**: hardware register documentation that deko3d and Eden themselves derive from (for example the
  Maxwell texture header descriptions). No Mesa source is included.
- **Vulkan** and **SPIR-V**: the Khronos Group specifications, headers, utility libraries and validation layers (Khronos, Valve, LunarG), and
  the Vulkan loader and driver teams whose implementations the library runs on.

## Libraries we build with

**fmt** (Victor Zverovich), **VulkanMemoryAllocator** (AMD), **Vulkan-Headers** and **SPIRV-Headers** (Khronos Group), **Boost** (headers, for the
vendored shader recompiler), **glslang** (Khronos Group, to generate the committed SPIR-V), and for the tests **Catch2** (Catch2 authors). Exact versions, licences and notices:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Test oracles and references

- **ARM astcenc** (5.7.0), used *outside* the tree as an independent ASTC encoder/decoder to validate the reference decoder. The checked-in golden
  files are its **output** for a synthetic test image; no astcenc code is included. Apache-2.0.
- **Khronos Data Format Specification**, the ASTC chapter that the reference decoder (`tests/units/astc_reference.h`) was written from.

## This project

- The project maintainers: the design and direction of the NVN layer, texture backing, program/shader backend, pacing and tooling, and
  responsibility for the result.
- **AI coding agents** wrote this code base under the maintainers' direction ([README](README.md#ai-assisted-development), [LEGAL.md](LEGAL.md)). They are
  tools, not authors in a legal sense; the work was checked by tests and measurements, and every commit carries an `Assisted-by` trailer.
- Everyone who contributes to this repository; see the git history.

## One title today, maybe others later

The layer is written against the NVN API, not against one title. Only one title has been run on it, and that title exercises 251 of the 535
NVN functions; the other 284 have never been called by it and are untested. Supporting another title is a host-side matter (a hook layer and
a per-game profile in the host) plus testing, not a change of the library. See [docs/hosting.md](docs/hosting.md).
