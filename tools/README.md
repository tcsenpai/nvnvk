<!-- SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Generators

Several source files of nvnvk are generated and committed, so a normal build needs none of the tools below. Every generator is
deterministic: regenerating from the same inputs rewrites byte-identical files. All paths are relative to the repository root; every
script finds its outputs relative to its own location and accepts an output directory option for dry runs.

| Generator | Inputs | Outputs | Regenerate |
|---|---|---|---|
| `gen_nvn_catalog.py` | an `nnheaders` checkout (`--nnheaders`, read only; nothing of it is stored here), `tools/data/nvn_main.txt` (`--main-names`) | `include/nvnvk/nvn_api_table.inc` (`--out-table`), `src/catalog/nvn_types.h` (`--out-types`); opt-in `--emit-json FILE`, `--emit-notes DIR` | `python3 tools/gen_nvn_catalog.py --nnheaders ~/nnheaders` |
| `gen_nvn_vk_api.py` | the same nnheaders catalogue (built in memory through `gen_nvn_catalog.py`), the definitions found in `src/api/*.cpp` | `src/nvn_vk_api.h`, `src/nvn_vk_api_unimplemented.cpp`, `src/nvn_vk_register.inc` (`--out-dir`); opt-in `--status-table FILE` splices the implemented/stub/not-yet table between `<!-- BEGIN API TABLE -->` and `<!-- END API TABLE -->` | `python3 tools/gen_nvn_vk_api.py --nnheaders ~/nnheaders` (re-run after adding or removing an `nvn*` definition in `src/api/`: the unimplemented stubs depend on it) |
| `gen_format_table.py` | the `Format` enum of `src/catalog/nvn_types.h` | `src/nvn_vk_format_table.inc`, `src/texture_layout_formats.inc` | `python3 tools/gen_format_table.py` |
| `gen_device_info.py` | `DeviceInfo` enum and `DeviceConstantsNX` of `src/catalog/nvn_types.h` | `src/nvn_vk_device_info.inc` | `python3 tools/gen_device_info.py` |
| `gen_shaders.sh` | `src/texture/shaders/*.comp` (+ `*.glsl`), `glslangValidator` in `PATH` | `src/texture/shaders/spirv/*.spv.inc` | `bash tools/gen_shaders.sh [name...]` |
| `gen_astc_vectors.sh` / `.py` | none (a synthetic 45x29 image made by the script); ARM `astcenc` (Apache-2.0, fetched and built at the pinned tag by the `.sh`, or `--astcenc PATH`) | `tests/data/astc_*.bin` (format and provenance: `tests/data/README.md`) | `bash tools/gen_astc_vectors.sh` (needs git, cmake, a C++ compiler, network) |

Run `gen_nvn_catalog.py` first: the later generators read the `nvn_types.h` it writes.

The first three generators read the nnheaders repository (https://github.com/open-ead/nnheaders, no licence file; its `nvn.h` is MIT,
(c) 2020 h1k421). It is an external input: clone it yourself, it is never copied into this repository. What the generated files
contain is interface facts (function names and argument classes, enum names and values, struct sizes, parameter names);
`tools/data/nvn_main.txt` is the list of the 535 NVN function names that applications request through `nvnDeviceGetProcAddress`.

Other scripts in this directory are developer tools, not generators: `extract_real_textures.py` and `view_texture.py` work on
dumps of the user's own game (they need a trace reader that is not part of this repository and must never be committed with data).

Not reproducible offline: `src/nvn_vk_pacing_fixture.inc` (display intervals of a real telemetry recording, written by
`nvn-native: tools/perf/gen_pacing_fixture.py` of the host tree from a CSV that is not stored).

## regen-check.sh

`tools/regen-check.sh --nnheaders DIR [--astcenc PATH] [--keep]` regenerates everything that can be regenerated offline into a
temporary directory and compares each file with the tree (`cmp`; the first differing lines are printed, exit status 1 if any
file differs). The SPIR-V files are compared only when `glslangValidator` is installed (their words depend on the glslang
version; the committed ones reproduce with glslang 16.2.0), the ASTC vectors only when `--astcenc` is given; otherwise those two
steps print `skip`. It never touches the tree.

## Maintainer tools

| Tool | What it does |
|---|---|
| `maintainer/sync-recompiler.sh <eden checkout> [<commit>]` | re-syncs `third_party/eden-shader-recompiler/` from an Eden checkout (byte-exact copy, `SYNC.md` and `MANIFEST.sha256` rewritten) and re-runs the layout canary; see [docs/building.md](../docs/building.md#7-updating-the-vendored-recompiler) |
| `maintainer/make_nvnvk_repo.sh` | builds the git history of this repository from a prepared tree (used once, for the first public release) |
| `check-release.sh` | release gate: licence and SPDX headers, personal paths, game-data patterns, links; run it before every release and before a pull request that touches licences or docs ([CONTRIBUTING.md](../CONTRIBUTING.md#running-the-release-check)) |

