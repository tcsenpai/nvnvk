<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# nvnvk documentation

nvnvk is the NVN graphics API implemented on Vulkan, as a library: see the [README](../README.md) for what it is, its status, what is not
claimed, and the related work.

## Start here

| Page | For whom | Contents |
|---|---|---|
| [building.md](building.md) | everyone | requirements, the standalone build, the offline dependency cache, every CMake option, running the tests and benchmarks, using nvnvk as a subdirectory, updating the vendored recompiler, regenerating generated files |
| [hosting.md](hosting.md) | whoever embeds the library | how to write a host: a minimal example against the real headers, the thread contract, what a hook layer must provide, the CMake integration, a checklist for another game |
| [architecture.md](architecture.md) | new contributors | the whole picture: layers, threads, life of a frame, start-up and shutdown, locks, where the code is, design decisions, limits |
| [nvn-layer.md](nvn-layer.md) | contributors | the generated catalogue, calls from guest to Vulkan, the object model, what is implemented, **Vulkan requirements**, device selection, how problems are reported, NVN semantics as implemented |
| [shader-translation.md](shader-translation.md) | contributors | program format, translator, descriptor model, the shader cache, known failures |
| [texture-backing.md](texture-backing.md) | contributors | texture layouts, block-linear de-swizzling, ASTC, write tracking, audits |
| [pacing.md](pacing.md) | contributors | when a finished frame goes to the screen: policies, VRR detection, the synthetic pacing test, telemetry |
| [testing.md](testing.md) | contributors | the tests, what they cover and what they cannot show, maintainer procedures that need a game |
| [performance.md](performance.md) | everyone | measured numbers with their conditions and limits |
| [dev-switches.md](dev-switches.md) | developers | every developer environment switch, the `Config` fields, the cache-directory and temporary-file rules |
| [licensing.md](licensing.md) | everyone | why GPL-3.0-or-later, why the semantics notes are CC0 |
| [upstream-issue-nnheaders.md](upstream-issue-nnheaders.md) | the maintainers | draft of the request to the nnheaders project for a licence |

## Knowledge, not code: the semantics notes

[semantics/](semantics/README.md) is **CC0-1.0**: what we know about how NVN behaves (the control section of compiled shaders, handle
encodings, constant-buffer conventions, queue/sync/event and present semantics), labelled by how we know it. Anyone may reuse it.

## Conventions of these pages

- Claims are labelled **[measured]** (observed, with conditions), **[inferred]** (derived, not observed) or **[unverified]** (not checked).
  Every measured number comes from **one machine** (an NVIDIA RTX 4060 laptop GPU, one driver version) unless said otherwise. Every number
  that needs a game (a scene, a boot, a play session) was measured with the za-nvn game executable (a game repository) on nvn-native, see
  [performance.md](performance.md#0-read-this-first).
- A trailing italic line `*Sources: ...*` names the files of this repository the statements were checked against; an entry written
  `nvn-native: <path>` is a file of the reference host nvn-native (the generic Eden fork), which is a different repository, and an entry
  written `za-nvn: <path>` is a file of the za-nvn game repository, an example game repository built on nvn-native. Where a measured number
  comes from a run, the line says that the raw logs of the maintainers are not part of this repository.
- The pages describe the library **and** the host it runs in, because the two were developed together: nvnvk was written inside the Eden
  fork za-nvn and later cut out of it; the generic host part of that fork is now nvn-native, and the game-specific parts live in game
  repositories (see the [README](../README.md)). Which part is which is said in [architecture.md](architecture.md#9-where-is-the-code). The
  documentation of the host (user guide, launcher, game profiles and game packs, JIT hooks) lives in the nvn-native repository under
  `docs/`; what is specific to one game (verified hook sites, the frame-rate patch, its measurements) lives in that game's repository.

## Other files

[README.md](../README.md) · [CHANGELOG.md](../CHANGELOG.md) · [CONTRIBUTING.md](../CONTRIBUTING.md) · [LEGAL.md](../LEGAL.md) ·
[CREDITS.md](../CREDITS.md) · [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) · [LICENSE](../LICENSE) · [tools/README.md](../tools/README.md)
(the generators) · [src/compat/README.md](../src/compat/README.md) (stand-ins for four Eden headers) ·
[third_party/eden-shader-recompiler/NOTICE.md](../third_party/eden-shader-recompiler/NOTICE.md) (the vendored recompiler)
