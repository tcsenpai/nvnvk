<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# The control section and the data section of an NVN shader program

Licence: CC0-1.0 (see [README.md](README.md)). Provenance labels: **[header]**, **[trace]**, **[measured]**, **[inference]**.

## What is handed to the API

A shader program in NVN is created from stages that were compiled offline (by the NVN GLSL compiler or by a shader tool) and are shipped
with the program. For every stage the program hands the API **two blocks of memory** **[header]**:

- a **data section**, which lives in a **memory pool** (the GPU reads it): the shader's code and its header. It is given as a buffer address;
- a **control section**, which is ordinary CPU memory (the driver reads it): metadata that tells the driver how to place and run the data
  section. It is given as a pointer.

`nvnProgramSetShaders(program, count, array)` takes `count` entries of `{data address, control pointer}`, 16 bytes each. `nvnProgramSetShadersExt`
takes entries of 24 bytes: the same two fields followed by one more 8-byte word whose use was not observed **[trace]**; the driver only needs
the first 16 bytes of each entry **[inference]**. An implementation can accept 1 to 6 stages per program **[inference]**. Both
functions return a boolean; `false` means the program was not accepted.

The compiler writes both blocks at the same time. The driver does not recompute anything from the code: **every field below is read from
the control section, not derived** **[inference]**.

All multi-byte values are little-endian. Offsets are in bytes from the start of the respective block.

## The control section

| Offset | Size | Field | Meaning |
|---|---|---|---|
| `0x00` | u32 | magic | `0x98761234`. **[trace]** (present in every observed control section) |
| `0x20` | u32 | control size | size of the control section in bytes. It was the same for most observed shaders but not for all, so a reader must use the field, not a constant **[trace]** |
| `0x6f8` | u32 | code size | bytes of shader code. For a graphics stage it is counted from the start of the shader program header (below), for a compute stage from its first instruction **[trace]** |
| `0x6fc` | u32 | constant size | bytes of the shader's **private constant buffer**, bank `c[1]` (see [constant-buffers.md](constant-buffers.md)) **[trace]** |
| `0x700` | u32 | data size | bytes of the data section inside the pool; a multiple of `0x100` **[trace]** |
| `0x704` | u32 | total size | `data size + align256(constant size)`: the private constants live **in the same pool block, right behind the data section** **[trace]**; the equality held for every observed shader |
| `0x708` | u32 | code offset | where the code starts inside the data section: `0x30` for a **graphics** stage (the shader program header starts there), anything else for a **compute** stage. The observed compute value was `0x100` (the program address is `0x100`-aligned) **[trace]** |
| `0x710` | u32 | shared memory | compute shared-memory bytes. **[inference]**: only a minority of compute stages set it and none of the observed ones evidently used shared memory, so the meaning is a guess |
| `0x748` | 3 x u32 | workgroup size | compute local size x, y, z; every observed compute stage had no zero dimension **[trace]** |
| `0x0dc`, `0x4dc`, `0x6dc`, `0x6e8` | | transform feedback tables | see below **[inference]** |

Fields between the listed offsets were not needed to run a program; they are not described here and a reader must not assume they are zero.

A control section is **plausible** when: the magic matches; the control size is at least `0x754` (it must contain the workgroup field) and not
absurd; `data size` is non-zero and `total size >= data size`; `total size == data size + align256(constant size)`; the code lies inside the
data section (`code offset + code size <= data size`); for a graphics stage `data size >= 0x30 + 0x50`; for a compute stage the code offset
is non-zero, 8-byte aligned and inside the data section and the workgroup has no zero dimension. These checks are what an implementation
needs so that it never reads outside the blocks; whether the real driver rejects exactly these cases is **[inference]**.

## The data section

**Graphics stages.** The data section starts with a driver-owned header; at offset `0x30` there is the **shader program header** (SPH), `0x50`
bytes, a Maxwell (Tegra X1 / GM20B) hardware structure that describes the stage's inputs, outputs and resource use; the instructions follow
behind it, at `0x30 + 0x50`. The stage kind is in the first word of the SPH (`common0`), bits 10..13 **[trace]**:

| Value | Stage |
|---|---|
| 0 | vertex A (the first half of a dual vertex program; not observed in any program) |
| 1 | vertex B (the ordinary vertex shader) |
| 2 | tessellation control |
| 3 | tessellation evaluation |
| 4 | geometry |
| 5 | pixel (fragment) |

The structure of the SPH itself is hardware documentation (it is the same structure the Maxwell shader compiler of yuzu-derived emulators
decodes); it is not repeated here.

**Compute stages** have no SPH; the code starts at `code offset`.

**Volatile words.** The driver writes run-time values (for example a pointer to the program) into bytes `[4, 0x30)` of a graphics data section
when the shader is set. A consumer that hashes or compares data sections must ignore those bytes **[trace]**: two identical shaders
differ there.

**Instruction scheduling words.** Maxwell code carries one scheduling word per group of three instructions, so scheduling words sit at
32-byte multiples relative to the (`0x100`-aligned) program address; the instruction stream is decoded with that convention. No
undecodable instruction was found over several million instructions of one title's shaders **[measured]**.

**Immutability.** A program's pool memory is read once, when the shaders are set; an implementation may snapshot it then **[inference]**
(whether the real driver re-reads the data section later was not observed).

## Program-level rules

- A graphics program needs a vertex stage; a compute program is exactly one compute stage and cannot be mixed with graphics stages
  **[inference]** (every observed program followed it).
- The kind of every stage comes from the SPH (graphics) or is compute (no SPH); the entries of `nvnProgramSetShaders` do not carry a stage
  kind **[inference]**. For reference, NVN's shader-stage enumeration is vertex 0, fragment 1, geometry 2, tessellation control 3,
  tessellation evaluation 4, compute 5 **[header]**.
- Duplicated stages, a mix of graphics and compute, or unreadable memory make an implementation return `false` from `nvnProgramSetShaders`
  **[inference]**. Returning `false` where the real driver returns `true` is dangerous: one title aborted at start-up when an implementation
  did so **[measured]**.

## Transform feedback tables (stream-out)

A vertex stage can capture some of its outputs into up to **4 buffers** (transform feedback). The declaration is in the control section.
This was derived from the shader blobs that use it and cross-checked against the SPH output map of each; no driver source was involved, so
treat all of it as **[inference]**:

| Field (buffer `k` = 0..3) | Location | Meaning |
|---|---|---|
| stride | u16 at `0x6dc + 2k` | bytes per captured vertex in buffer `k` |
| active | u8 at `0x6e8 + k` | buffer `k` captures something |
| component count | u32 at `0x4dc + 0x80 * k` | number of 32-bit components captured into buffer `k` (1 to 4) |
| captured vector | u32 at `0x0dc + 0x80 * k` | `0x20 + n`, where `n` is the index of the **generic output vector** (attribute `Generic<n>`) whose components `0 .. count-1` are captured |

Observed constraints: the two `0x200`-byte tables (they start at `0x080` and `0x480`; each is four `0x80`-byte blocks, one per buffer) are
zero except for the single words listed above (the word at offset `0x5c` of each block); the stride was always `4 * component count`; only one
generic vector per buffer, starting at component 0, was ever captured; position capture
and several vectors per buffer were never observed. A reader that meets something else should report it rather than guess.

## How this was checked

The layout is implemented in nvnvk (`src/program/program_abi.*`) and exercised by unit tests that build control sections from these fields
(synthetic: no shader of any game is used). The fields were validated on every distinct stage blob of one title (several thousand blobs, graphics
and compute) captured from the program's shader pools: all passed the plausibility checks above, and the stage of every blob derived from the
SPH matched the stage the program declared. One NVN build, one compiler version: other compiler versions may add fields or move them.
