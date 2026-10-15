<!-- SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Test data of the NVN layer tests

Everything in this directory is **synthetic**: no game data, no driver dumps, no shader dumps, no textures of any title.

## `astc_<bw>x<bh>_{ldr,srgb}.bin` (28 files, 163 KB)

ASTC golden vectors for `test_astc.cpp` (CPU reference decoder) and the GPU decoder test (`AstcGpuRealEncoderData`).

Provenance (reproducible, `tools/gen_astc_vectors.sh`):

1. `tools/gen_astc_vectors.py` generates a deterministic 45x29 RGBA test image with no external input (gradients, flat
   patches, a disc with soft alpha, one block of xorshift32 noise, a grey ramp and an alpha ramp).
2. ARM's reference encoder **astcenc 5.7.0** (<https://github.com/ARM-software/astc-encoder>, Apache-2.0, built with
   `-DASTCENC_ISA_SSE41=ON`; its output is ISA-invariant) compresses it for the 14 two-dimensional block sizes (4x4 .. 12x12)
   with `-thorough`, in the linear (`-cl`) and sRGB (`-cs`) profile.
3. `astcenc -dl` / `-ds` decodes the result to an uncompressed TGA: the golden RGBA8 data. (Check done while documenting
   this: the golden data of the previous generation of these files was byte-identical to astcenc's own decode of the stored
   blocks, with and without `-decode_unorm8`.)
4. File format (little endian): `u32 width, height, block_w, block_h, srgb`, then the compressed blocks exactly as in the `.astc`
   file (row-major, 16 bytes each), then `width*height*4` bytes of golden RGBA8 (row-major, top row first).

Regenerating needs git, cmake, a C++ compiler, python3 and network access (to fetch astcenc); it is deterministic: running the
script twice gives byte-identical files. The tests never run astcenc themselves.

The files are GPL-3.0-or-later, `Copyright 2026 nvnvk contributors` (binary data, so no in-file header). The generated
data is the project's own; astcenc's licence does not extend to its output.

## Not stored here (on purpose)

* Texture layout vectors: `test_layout_reference.cpp` compares the layer against an independent reference formula over a generated
  grid, there is no table of driver-reported sizes.
* Shader control sections: `test_program_abi.cpp` builds synthetic control blobs (`SyntheticCtl`, `MakeXfbControl`).
* Real texel data: the optional local-only test `gpu/test_real_textures.cpp` reads a dump directory named by the environment
  variable `TEXTURE_REAL_DIR`; it is skipped when unset and a user's own dumps must never be committed.
* Shader dumps: the old dump-driven program tests (translation of a game's shaders, descriptor model on real shaders) are not part of the
  tree; they need a game's shader dumps.
