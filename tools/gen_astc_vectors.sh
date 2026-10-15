#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Regenerates tests/data/astc_*.bin (ASTC golden vectors of the NVN layer tests) from a synthetic image with ARM's astcenc.
# Provenance and file format: gen_astc_vectors.py and tests/data/README.md. Needs git, cmake, a C++ compiler, python3 and
# network access (only to fetch astcenc, Apache-2.0, from its public repository).
#
#   gen_astc_vectors.sh [--out DIR] [--tag TAG] [--astcenc PATH]
#     --tag       astc-encoder release tag to build (default ${ASTCENC_TAG:-5.7.0})
#     --astcenc   use an existing astcenc executable instead of fetching/building
#     --out       output directory (default: tests/data, next to tools/)
#   env: JOBS (default 2) parallel build jobs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(cd "$HERE/../tests/data" && pwd)"
TAG="${ASTCENC_TAG:-5.7.0}"
ASTCENC=""
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --astcenc) ASTCENC="$2"; shift 2 ;;
        -h|--help) sed -n '5,13p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

WORK=""
cleanup() { [ -n "$WORK" ] && rm -rf "$WORK"; return 0; }
trap cleanup EXIT

if [ -z "$ASTCENC" ]; then
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/astcenc.XXXXXX")"
    git clone --quiet --depth 1 --branch "$TAG" https://github.com/ARM-software/astc-encoder "$WORK/src"
    # SSE4.1 build: slower than AVX2 but runs everywhere; astcenc output is invariant across ISAs by default
    cmake -S "$WORK/src" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DASTCENC_ISA_SSE41=ON -DASTCENC_CLI=ON \
        -DASTCENC_UNITTEST=OFF >/dev/null
    cmake --build "$WORK/build" --parallel "${JOBS:-2}" >/dev/null
    ASTCENC="$(find "$WORK/build" -type f -name 'astcenc-*' -perm -u+x | head -n 1)"
    [ -n "$ASTCENC" ] || { echo "astcenc executable not found after build" >&2; exit 1; }
    echo "astcenc $TAG built: $("$ASTCENC" -version 2>&1 | head -n 1)"
fi

exec python3 "$HERE/gen_astc_vectors.py" --astcenc "$ASTCENC" --out "$OUT" ${ASTC_DECODE_UNORM8:+--unorm8}
