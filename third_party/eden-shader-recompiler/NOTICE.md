<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Notice: the vendored Eden shader recompiler

This directory is **not nvnvk code**. It is a copy of third-party source files, kept so that a standalone nvnvk build contains the one
component it cannot do without: the Maxwell (Switch GPU) shader recompiler that translates SASS to SPIR-V.

## What it is

| | |
|---|---|
| Upstream | Eden emulator, <https://git.eden-emu.dev/eden-emu/eden> (which inherits this code from yuzu) |
| Commit | `fecc1b4ee32bc06f736f2d138680ec948cf13ab1`, 2026-10-11 |
| `shader_recompiler/` | `src/shader_recompiler` of that commit, without `backend/glsl` and `backend/glasm` (the OpenGL back ends, which nvnvk does not use) and without the upstream `CMakeLists.txt` |
| `common/` | eight headers of `src/common`: `alignment.h`, `bit_field.h`, `common_funcs.h`, `container_hash.h`, `div_ceil.h`, `swap.h`, `container/unordered_map.h`, `container/unordered_set.h` |
| Files | 196 (SHA-256 of every one in `MANIFEST.sha256`; the sync record is `SYNC.md`) |

## The files are unmodified copies

Every file here is **byte-identical** to the upstream file at that commit. Nothing is edited, reformatted, renamed or relicensed. Check it
with `cd third_party/eden-shader-recompiler && sha256sum -c MANIFEST.sha256`. What nvnvk needs to adapt (four other `common/` headers that
the recompiler includes) is done **outside** this directory, with stand-ins of our own in `src/compat/shim/common/`
([src/compat/README.md](../../src/compat/README.md)). If a change to a file here is ever needed, it has to be made upstream or recorded as a
patch in `SYNC.md`; today there are none.

## Licences

Each file carries its own SPDX header, which is the authority. What occurs (counted over the 196 files):

- `GPL-2.0-or-later` (yuzu Emulator Project): 126 files;
- `GPL-2.0-or-later` and `GPL-3.0-or-later` (yuzu's original block plus Eden's later edits): 64 files;
- `GPL-3.0-or-later` (Eden Emulator Project, 2026): 2 files;
- common headers derived from other projects, each with Eden's `GPL-3.0-or-later` block in front: `alignment.h` (`CC0-1.0`, 2014 Jannik Vogel),
  `bit_field.h` (`BSD-3-Clause AND GPL-2.0-or-later`, 2014 Tony Wasserka and the Dolphin Emulator Project) and `container_hash.h`
  (`BSL-1.0`, 2005-2014 Daniel James and 2016 Austin Appleby); `swap.h` is `GPL-2.0-or-later` from the PPSSPP and Dolphin Emulator projects (2012);
- `WTFPL` (2022 degasus): one Python generator script, `shader_recompiler/frontend/maxwell/translate/impl/logic_operation_three_input_lut3.py`.

All of these are compatible with distributing the combined work under GPL-3.0-or-later. The licence texts are in `LICENSES/` at the repository
root. Holders, credits and
the other third-party components: [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md), [CREDITS.md](../../CREDITS.md). To recount the licences
after a sync:

```sh
grep -rhoE 'SPDX-License-Identifier: .*' third_party/eden-shader-recompiler --include='*.h' --include='*.cpp' --include='*.inc' --include='*.py' | sort | uniq -c
```

nvnvk is an independent project: the Eden and yuzu projects did not write, review or endorse it.

## How to re-sync

```sh
tools/maintainer/sync-recompiler.sh /path/to/eden-checkout [<commit>]
```

The script reads the files with `git archive` (the working tree of the checkout is not used), replaces this directory's contents, rewrites
`SYNC.md` and `MANIFEST.sha256` and then builds the layout canary (CMake target `nvnvk_recompiler_canary`): the `static_assert`s on `sizeof`
and the member count of `Shader::Profile`, `Shader::HostTranslateInfo` and `Shader::RuntimeInfo` in
`src/program/shader_translator_adapter.cpp`. A failure of the canary means upstream changed one of those structures: review the new member in
the adapter, update the asserted numbers and record the sync in `CHANGELOG.md`. The whole procedure is in
[docs/building.md](../../docs/building.md#7-updating-the-vendored-recompiler).

The vendored copy is used only by `NVNVK_SHADER_RECOMPILER_PROVIDER=vendored` (the default of a standalone build). A host program that
already builds Eden's own recompiler (such as the Eden fork nvn-native) uses provider `host` and this directory is not compiled; the recompiler
must exist exactly once per program.
