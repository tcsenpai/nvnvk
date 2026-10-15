<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Legal information

This page says plainly how nvnvk was made, what this repository contains and does not contain, and under which terms it is offered. It is
information, not legal advice; the licence texts and the per-file SPDX headers are authoritative.

Contents: [AI-assistance disclosure](#ai-assistance-disclosure) · [What the repository contains, and what it does not](#what-the-repository-contains-and-what-it-does-not) ·
[The NVN function catalogue and nnheaders](#the-nvn-function-catalogue-and-nnheaders) · [Trademarks and affiliation](#trademarks-and-affiliation) ·
[Licences](#licences) · [Code derived from Eden and yuzu](#code-derived-from-eden-and-yuzu) · [Privacy](#privacy) · [No warranty](#no-warranty)

## AI-assistance disclosure

**This code base was written by AI coding agents under human direction.** Concretely:

- The code, the tests, the build files and the documentation were produced by AI coding agents (large language models used as agents that
  read the repository, edit files, run builds and tests, and report results). The maintainers wrote the goals and constraints, decided the
  design, reviewed the results and corrected or rejected them.
- **How it was verified.** Unit tests on synthetic data (no game data); GPU tests that run under the Vulkan validation layer, including
  synchronization validation; reference implementations written independently from public specifications for the layout and ASTC code;
  generators that reproduce the committed generated files byte for byte; and measurements, with their conditions written next to each number
  in the documentation. Claims in the documentation are labelled measured, inferred or unverified. What the tests cannot show is listed in
  [docs/testing.md](docs/testing.md).
- **Human responsibility.** The maintainers take responsibility for the content of this repository as if they had typed every line. An AI
  tool is not an author in a legal sense and is not responsible for anything; "the agent wrote it" is not an excuse for a defect, a licence
  problem or a false claim. If you find one, report it ([CONTRIBUTING.md](CONTRIBUTING.md#reporting-issues)).
- **Every commit carries the trailer `Assisted-by: AI coding agents (see LEGAL.md)`.** The history was prepared with
  `tools/maintainer/make_nvnvk_repo.sh` as a short series of logical commits; the working history of the project is not kept.
- **Contributions** that were written or substantially shaped by AI tools must say so ([CONTRIBUTING.md](CONTRIBUTING.md#ai-assistance-policy)).
- **Copyright of AI-generated code is unsettled** in several jurisdictions: whether, and for whom, copyright exists in such output differs from
  country to country. The files carry the holder line `Copyright 2026 nvnvk contributors`, offered under the licences below to the extent
  rights exist. We make no claim beyond that. Nothing was knowingly copied from other projects except what is listed in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); if you recognise code of yours that should be attributed, please tell us.

## What the repository contains, and what it does not

**It contains** the source code of an implementation of the NVN graphics API on Vulkan, its tests (synthetic data only), generators, build
files, documentation, written-down observations of how NVN behaves (`docs/semantics/`, CC0-1.0), and an unmodified copy of Eden's shader recompiler
(`third_party/eden-shader-recompiler/`, with its upstream licence headers).

**It does not contain, and will not accept:**

- no game, no game image, no game data of any kind (textures, shader binaries or dumps, control sections, hash lists, audio, saves), no
  screenshots or videos of a game, no game names beyond what is needed to say "one title";
- no encryption keys, no tickets, no firmware, no system files, no tools that obtain any of them;
- no Nintendo code, no SDK headers or documentation text, no code recovered from a console or a game binary;
- no links to, or names of, sites that distribute games.

nvnvk is a library. It does not load, decrypt or run a game by itself. A **host** program does that, and you must **bring your own legally
obtained title and your own dump of it**, for example from a console you own, for any host that uses this library. The offsets, build ids and
hook sites of a particular game build belong to the host's per-game profile, not here.

## The NVN function catalogue and nnheaders

The list of NVN functions, their argument classes, the enum names and values and the struct sizes (`include/nvnvk/nvn_api_table.inc`,
`src/catalog/nvn_types.h`, and the files derived from them) are **generated** by `tools/gen_nvn_catalog.py` and `tools/gen_nvn_vk_api.py` from a
checkout of [open-ead/nnheaders](https://github.com/open-ead/nnheaders) that **you supply** (`--nnheaders DIR`):

- the NVN header there (`include/nvn/nvn.h`) is MIT-licensed, **Copyright (c) 2020 h1k421**; that notice is kept verbatim in the generated files
  and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
- the repository nnheaders itself **has no licence file**, and the other headers in it carry no notice. For that reason nnheaders is **never
  copied into this repository**; only interface facts generated from it (names, argument classes, enumerator values, sizes) are committed, with
  attribution, and no header text. A draft of the request to its maintainers for a licence is in
  [docs/upstream-issue-nnheaders.md](docs/upstream-issue-nnheaders.md);
- `tools/data/nvn_main.txt` is the list of the 535 NVN function names that a program passes to `nvnDeviceGetProcAddress`.

If the maintainers of nnheaders ask us not to use their headers, the generated parts will be removed and rebuilt from our own observations.

## Trademarks and affiliation

Nintendo, Switch, NVN and the names of games are trademarks or registered trademarks of their respective owners. NVIDIA, Vulkan and the other
product names that occur are likewise the property of their owners. nvnvk is **not affiliated with, endorsed by or associated with** Nintendo,
NVIDIA, the Khronos Group, or any emulator project (including Eden and yuzu). Names are used only to describe interoperability. nvnvk is an
independent project: the Eden and yuzu projects did not write, review or endorse it, and it is not offered to them.

## Licences

| Part | Licence |
|---|---|
| Source code, tools, tests, build files, documentation (`include/`, `src/`, `tools/`, `tests/`, `cmake/`, `docs/` except `docs/semantics/`) | **GPL-3.0-or-later** (`LICENSE`, `LICENSES/GPL-3.0-or-later.txt`) |
| `docs/semantics/` (observed NVN behaviour and formats) | **CC0-1.0**: a public-domain dedication; anyone may reuse it without conditions |
| `third_party/eden-shader-recompiler/` | **per file, as upstream**: GPL-2.0-or-later and GPL-3.0-or-later, and for a few headers BSD-3-Clause, CC0-1.0, BSL-1.0 and WTFPL notices of their origin; the files are unmodified |
| Generated catalogue files | the licence of the generator, plus the attribution and the MIT notice of `nvn.h` in the file header |
| Test vectors (`tests/data/*.bin`) | GPL-3.0-or-later; synthetic (ARM astcenc output for a generated image) |
| Fetched dependencies (fmt, VulkanMemoryAllocator, Vulkan-Headers, SPIRV-Headers, sirit, Catch2) | their own licences, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); not stored in this repository |

The code is GPL-3.0-or-later because it embeds code derived from yuzu/Eden and is built together with Eden's shader recompiler; a program that
links it is a combined work under the GPL. Permissively licensed projects cannot link nvnvk, which is why the semantics notes are CC0.
The reasoning is in [docs/licensing.md](docs/licensing.md); every licence used has its text in `LICENSES/`, named by its SPDX identifier;
`REUSE.toml` annotates the files that cannot carry a header.

## Code derived from Eden and yuzu

- `third_party/eden-shader-recompiler/`: a byte-exact snapshot (Eden commit `fecc1b4`, 196 files) of the Maxwell shader recompiler and eight
  `common/` headers, with the upstream notices untouched (GPL-2.0-or-later: yuzu Emulator Project; GPL-3.0-or-later: Eden Emulator Project; and
  the notices of the projects some headers derive from, for example Dolphin, PPSSPP and Boost). See its
  [NOTICE.md](third_party/eden-shader-recompiler/NOTICE.md) and `SYNC.md`.
- `src/texture/shaders/astc_decode_core.glsl` and its generated SPIR-V: a port of Eden/yuzu's ASTC decoder compute shader; the file keeps the
  upstream blocks (GPL-2.0-or-later and GPL-3.0-or-later) in front of ours and says what changed.
- `src/texture/tic.h`, `tsc.h`, `sampler_map.h`: enumeration names and values of the texture header, as in yuzu/Eden.
- `src/compat/shim/common/*.h`: our own small stand-ins for four Eden headers; they contain no Eden code.

## Privacy

nvnvk contains **no network code** and **no telemetry upload**. It does not send anything anywhere. The optional diagnostics (run reports and
summaries, the per-frame telemetry CSV, call traces, stall dumps) are written to files on your own disk, only when enabled, and only to the
locations you choose or to the cache directory ([docs/dev-switches.md](docs/dev-switches.md#cache-directory-and-temporary-files)). They can contain GPU and driver names,
window-system environment variables and, in call traces, guest addresses: **read them before you attach them to an issue**. The build itself
downloads the pinned dependencies from GitHub on the first configure, unless you use an offline cache ([docs/building.md](docs/building.md#4-offline-builds-and-the-dependency-cache)).

## No warranty

nvnvk is provided **as is**, without warranty of any kind, as stated in the GPL. It is pre-1.0 software that has been run with one title on
one machine ([README.md](README.md#status)).
