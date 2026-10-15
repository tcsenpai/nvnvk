#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Re-syncs the vendored shader recompiler (third_party/eden-shader-recompiler/) from an Eden checkout, then re-runs the canary.
#
#   tools/maintainer/sync-recompiler.sh <eden-checkout> [<commit>] [--no-canary] [--build-dir DIR]
#
# <commit> defaults to the checkout's HEAD. The files are read with `git archive` (the working tree of the checkout is irrelevant,
# nothing in it is modified). What is copied, byte for byte (upstream licence headers and SPDX lines are never touched):
#   * src/shader_recompiler/**   without backend/glsl and backend/glasm (the OpenGL back ends nvnvk does not use)
#   * the src/common/ headers listed in COMMON_FILES below (the ones the recompiler includes and nvnvk does not stand in for)
# Then it rewrites third_party/eden-shader-recompiler/SYNC.md (commit, date, subject, file list) and MANIFEST.sha256.
#
# The canary: the CMake target nvnvk_recompiler_canary compiles src/program/shader_translator_adapter.cpp, whose static_asserts pin
# sizeof and the member count of Shader::Profile, Shader::HostTranslateInfo and Shader::RuntimeInfo. A recompiler update that adds
# a member fails THAT compile: review the new member in ShaderTranslatorAdapter::FillProfile / FillRuntimeInfo (it must be assigned
# on purpose, not left zero), update the asserted numbers, and record the change in CHANGELOG.md.
set -euo pipefail

usage() { sed -n '4,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dest="$repo/third_party/eden-shader-recompiler"
canary=1
build_dir="$repo/build"
args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --no-canary) canary=0 ;;
        --build-dir) build_dir="$2"; shift ;;
        -h|--help) usage ;;
        *) args+=("$1") ;;
    esac
    shift
done
[ ${#args[@]} -ge 1 ] || usage
eden="${args[0]}"
rev="${args[1]:-HEAD}"

# Eden headers the recompiler includes. common_types.h, logging.h, assert.h and settings.h are NOT copied: nvnvk stands in for them
# (src/compat/shim/common/), see src/compat/README.md.
COMMON_FILES=(
    common/alignment.h
    common/bit_field.h
    common/common_funcs.h
    common/container_hash.h
    common/div_ceil.h
    common/swap.h
    common/container/unordered_map.h
    common/container/unordered_set.h
)

git -C "$eden" rev-parse --git-dir >/dev/null 2>&1 || { echo "sync-recompiler: $eden is not a git checkout" >&2; exit 1; }
sha="$(git -C "$eden" rev-parse --verify "$rev^{commit}")"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/nvnvk-sync.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

paths=(src/shader_recompiler)
for f in "${COMMON_FILES[@]}"; do paths+=("src/$f"); done
git -C "$eden" archive "$sha" "${paths[@]}" | tar -x -C "$tmp"

rm -rf "$tmp/src/shader_recompiler/backend/glsl" "$tmp/src/shader_recompiler/backend/glasm" "$tmp/src/shader_recompiler/CMakeLists.txt"

# every quoted include of the recompiler that names a common/ header must be either copied here or stood in for by the shims
shim="$repo/src/compat/shim"
missing=0
while IFS= read -r inc; do
    if [ -e "$tmp/src/$inc" ] || [ -e "$shim/$inc" ]; then continue; fi
    echo "sync-recompiler: the recompiler now includes \"$inc\": add it to COMMON_FILES or write a shim in src/compat/shim" >&2
    missing=1
done < <(grep -rhoE '#include "common/[^"]+"' "$tmp/src/shader_recompiler" "$tmp/src/common" | sed -E 's/#include "([^"]+)"/\1/' | sort -u)
[ "$missing" = 0 ] || exit 1

rm -rf "$dest/shader_recompiler" "$dest/common"
mkdir -p "$dest"
cp -a "$tmp/src/shader_recompiler" "$dest/shader_recompiler"
if [ -d "$tmp/src/common" ]; then cp -a "$tmp/src/common" "$dest/common"; fi

nfiles=$(find "$dest/shader_recompiler" "$dest/common" -type f | wc -l)
( cd "$dest" && find shader_recompiler common -type f | LC_ALL=C sort | xargs sha256sum > MANIFEST.sha256 )
{
    echo "<!-- SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors -->"
    echo "<!-- SPDX-License-Identifier: GPL-3.0-or-later -->"
    echo
    echo "# Sync record of the vendored shader recompiler"
    echo
    echo "Written by \`tools/maintainer/sync-recompiler.sh\`; do not edit by hand."
    echo
    echo "| | |"
    echo "|---|---|"
    echo "| Upstream | Eden (https://git.eden-emu.dev/eden-emu/eden), \`src/shader_recompiler\` and the \`src/common\` headers listed in the script |"
    echo "| Commit | \`$sha\` |"
    echo "| Commit date | $(git -C "$eden" show -s --format=%cI "$sha") |"
    echo "| Subject | $(git -C "$eden" show -s --format=%s "$sha" | sed 's/|/\\|/g') |"
    echo "| Files | $nfiles (checksums: \`MANIFEST.sha256\`) |"
    echo "| Not copied | \`backend/glsl\`, \`backend/glasm\`, the upstream CMakeLists.txt |"
    echo "| Local patches | none (the tree is byte-identical to upstream apart from the omitted files) |"
} > "$dest/SYNC.md"
echo "sync-recompiler: $nfiles files from $sha"

if [ "$canary" = 1 ]; then
    if [ ! -f "$build_dir/CMakeCache.txt" ]; then
        cmake -S "$repo" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DNVNVK_SHADER_RECOMPILER_PROVIDER=vendored -DNVNVK_BUILD_TESTS=OFF
    fi
    echo "sync-recompiler: canary (adapter static_asserts) ..."
    if ! cmake --build "$build_dir" --target nvnvk_recompiler_canary; then
        echo "sync-recompiler: CANARY FAILED: a Profile / HostTranslateInfo / RuntimeInfo layout changed; see the header comment of this script" >&2
        exit 1
    fi
    echo "sync-recompiler: canary passed"
fi
