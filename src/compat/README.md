<!-- SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# compat: stand-ins for four headers of the Eden emulator

nvnvk translates NVN shader programs with the `shader_recompiler` of yuzu/Eden. That code includes a few of the emulator's `common/`
headers. There are two ways to build it (`NVNVK_SHADER_RECOMPILER_PROVIDER`, see [docs/building.md](../../docs/building.md#3-cmake-options)):

* **`vendored`** (the default for a standalone build): the recompiler is compiled from the byte-exact snapshot in
  `third_party/eden-shader-recompiler/` (Eden commit `fecc1b4`; [SYNC.md](../../third_party/eden-shader-recompiler/SYNC.md),
  [NOTICE.md](../../third_party/eden-shader-recompiler/NOTICE.md)). The snapshot contains the SPIR-V subset of `src/shader_recompiler` and
  eight of Eden's `src/common/` headers (`alignment.h`, `bit_field.h`, `common_funcs.h`, `container_hash.h`, `div_ceil.h`, `swap.h`,
  `container/unordered_map.h`, `container/unordered_set.h`), all unmodified. The four other `common/` headers the recompiler includes are
  **not** copied: `shim/common/{common_types,logging,assert,settings}.h` here stand in for them, with `shim/` in front of the snapshot on the
  include path.
* **`host`** (the embedding program is an Eden fork, for example nvn-native): the host already builds `shader_recompiler` with its own `common/`.
  Nothing in this directory is used.

Rules (rule 1 is enforced by CMake, the others are review rules):

1. `shim/` is an include root **only** for the vendored recompiler. CMake refuses `vendored` when a target named `common` or
   `shader_recompiler` exists (a host build), because `shim/common/*.h` would shadow the host's own headers and two copies of the recompiler
   would violate the one-definition rule.
2. No file outside `compat/` may include a header with the `common/`, `core/` or `video_core/` prefix. nvnvk's own code uses only
   `nvnvk/...` (public) and prefix-less private headers.
3. The shims are ours (small, no Eden code), under GPL-3.0-or-later with our holder line. The verbatim Eden headers keep their upstream notices
   and are never edited; they are updated only by `tools/maintainer/sync-recompiler.sh`.
4. `NvnVk::CompatLog` (declared in `shim/common/logging.h`) is defined by the library and forwards to `Host::Log`.

The values `Settings::values` provides are exactly the read sites of the recompiler: loop-safety checks (on), bloom fix (off), renderer
debug (off), resolution scaling (off). A recompiler update that reads another setting fails to compile against the shim: add the field in
`shim/common/settings.h` with the value nvnvk needs and say why in the commit message. Likewise a recompiler update that changes the layout
of `Shader::Profile`, `Shader::HostTranslateInfo` or `Shader::RuntimeInfo` fails the canary (`nvnvk_recompiler_canary`, docs/building.md,
section 7).
