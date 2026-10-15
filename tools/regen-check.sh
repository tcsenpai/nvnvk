#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Regenerates every generated file that can be regenerated offline into a temporary directory and compares it with the tree.
# Exit status 0 = all compared files are byte-identical, 1 = at least one differs (or a generator failed), 2 = usage error.
#
#   regen-check.sh --nnheaders DIR [--astcenc PATH] [--keep]
#     --nnheaders  checkout of https://github.com/open-ead/nnheaders (required; read only)
#     --astcenc    also rebuild tests/data/astc_*.bin with this astcenc executable (default: skipped; the pinned version is
#                  recorded in tests/data/README.md and built by gen_astc_vectors.sh)
#     --keep       keep the temporary directory and print its path
#   The SPIR-V files (src/texture/shaders/spirv/*.spv.inc) are compared only when glslangValidator is in PATH; the words
#   depend on the glslang version (the committed files were built with glslang 16.2.0, `glslangValidator --version`).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG="$(cd "$HERE/.." && pwd)"
NNHEADERS=""
ASTCENC=""
KEEP=0
while [ $# -gt 0 ]; do
    case "$1" in
        --nnheaders) NNHEADERS="${2:?--nnheaders needs a directory}"; shift 2 ;;
        --astcenc) ASTCENC="${2:?--astcenc needs a path}"; shift 2 ;;
        --keep) KEEP=1; shift ;;
        -h|--help) sed -n '5,14p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
[ -n "$NNHEADERS" ] || { echo "regen-check.sh: --nnheaders DIR is required" >&2; exit 2; }
[ -f "$NNHEADERS/include/nvn/nvn.h" ] || { echo "regen-check.sh: $NNHEADERS/include/nvn/nvn.h not found" >&2; exit 2; }
NNHEADERS="$(cd "$NNHEADERS" && pwd)"

T="$(mktemp -d "${TMPDIR:-/tmp}/nvnvk-regen.XXXXXX")"
if [ "$KEEP" -eq 1 ]; then echo "regenerating into $T"; else trap 'rm -rf "$T"' EXIT; fi
mkdir -p "$T/include/nvnvk" "$T/src/catalog" "$T/src/texture/shaders/spirv" "$T/tests/data"
ln -s "$PKG/src/api" "$T/src/api"   # gen_nvn_vk_api.py reads the api/*.cpp definitions to decide what is unimplemented

rc=0
checked=0
fail=0
compare() { # relative path of a generated file
    checked=$((checked + 1))
    if cmp -s "$T/$1" "$PKG/$1"; then
        echo "ok      $1"
    else
        echo "DIFFERS $1"
        diff -u "$PKG/$1" "$T/$1" | head -n 20 || true
        fail=$((fail + 1))
    fi
}
run() { # a generator that must succeed
    if ! "$@" >"$T/gen.log" 2>&1; then
        echo "FAILED  $*" >&2
        cat "$T/gen.log" >&2
        rc=1
    fi
}

run python3 "$HERE/gen_nvn_catalog.py" --nnheaders "$NNHEADERS" \
    --out-table "$T/include/nvnvk/nvn_api_table.inc" --out-types "$T/src/catalog/nvn_types.h"
run python3 "$HERE/gen_nvn_vk_api.py" --nnheaders "$NNHEADERS" --out-dir "$T/src"
run python3 "$HERE/gen_format_table.py" --out-dir "$T/src"
run python3 "$HERE/gen_device_info.py" --out-dir "$T/src"

for f in include/nvnvk/nvn_api_table.inc src/catalog/nvn_types.h src/nvn_vk_api.h src/nvn_vk_api_unimplemented.cpp \
         src/nvn_vk_register.inc src/nvn_vk_format_table.inc src/texture_layout_formats.inc src/nvn_vk_device_info.inc; do
    [ -f "$T/$f" ] && compare "$f"
done

if command -v glslangValidator >/dev/null; then
    run bash "$HERE/gen_shaders.sh" --out "$T/src/texture/shaders/spirv"
    for f in "$PKG"/src/texture/shaders/spirv/*.spv.inc; do
        compare "src/texture/shaders/spirv/$(basename "$f")"
    done
else
    echo "skip    gen_shaders.sh: glslangValidator not found (src/texture/shaders/spirv/*.spv.inc not compared)"
fi

if [ -n "$ASTCENC" ]; then
    run python3 "$HERE/gen_astc_vectors.py" --astcenc "$ASTCENC" --out "$T/tests/data"
    for f in "$PKG"/tests/data/astc_*.bin; do
        compare "tests/data/$(basename "$f")"
    done
else
    echo "skip    gen_astc_vectors: no --astcenc given (tests/data/astc_*.bin not compared)"
fi

echo "compared $checked files, $fail differ"
[ "$rc" -eq 0 ] && [ "$fail" -eq 0 ]
