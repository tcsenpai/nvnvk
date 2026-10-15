<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# Constant-buffer conventions of the NVN driver

Licence: CC0-1.0 (see [README.md](README.md)). Provenance labels: **[header]**, **[trace]**, **[measured]**, **[inference]**.

Maxwell shaders read constants from numbered **constant-buffer banks**, written `c[bank][offset]`. NVN fixes what each bank means; a
compiled shader hard-codes those conventions. An implementation that runs compiled shaders has to reproduce the contents of the banks
exactly. This note lists what is known about each bank. All offsets are in bytes; all words are little-endian.

The conventions are **per pipeline stage**: every stage (vertex, tessellation control, tessellation evaluation, geometry, fragment, compute)
has its own `c[0]`, `c[1]`, `c[2]`, and sees the uniform buffers bound for that stage as `c[3..16]`.

| Bank | What it is | Who fills it |
|---|---|---|
| `c[0]` | driver constants: the **storage-buffer table** and three draw-parameter words | the driver, from the storage-buffer bindings and the draw call |
| `c[1]` | the shader's **private constants** (immediates, jump tables) | the compiler: they ship with the shader |
| `c[2]` | the **handle table** for bound-style texture and image instructions | the driver, from `BindTexture` / `BindImage` |
| `c[3]` .. `c[16]` | the application's **uniform buffers**: NVN binding `i` is `c[3 + i]` | the application, through `nvnCommandBufferBindUniformBuffer` |

Stage numbers used below: **vertex 0, tessellation control 1, tessellation evaluation 2, geometry 3, fragment 4** (and compute, see below)
**[trace]** for the use in the `c[0]` table of the graphics stages; this numbering is the order of the Maxwell pipeline stages and is the
same as in yuzu-derived emulators. It is **not** the order of NVN's `ShaderStage` enumeration (vertex 0, fragment 1, geometry 2,
tessellation control 3, tessellation evaluation 4, compute 5 **[header]**).

## c[0]: driver constants

### The storage-buffer table

NVN lets an application bind **storage buffers** (`nvnCommandBufferBindStorageBuffer(cb, stage, index, address, size)`): up to **16 per
stage** (`SHADER_STORAGE_BUFFER_BINDINGS_PER_STAGE = 16`) **[header]**. A shader does not receive them through descriptors. It reads
their **address and size from `c[0]`**, and then loads and stores through the 64-bit address.

Entry `i` of stage `s` is **16 bytes**: **[trace]**

```
offset = 0x110 + 0x100 * s + 0x10 * i
   u32 address_low
   u32 address_high
   u32 size
   u32 unused
```

- Entries of one stage are consecutive; stages are `0x100` bytes apart; so the table of the 16 entries fills the `0x100` bytes of its stage window
  completely. **[trace]**
- **Compute** has no number in the series above. The window that was used for compute is the one of stage 2 (tessellation evaluation), at
  `0x310` **[inference]**: it follows the convention of yuzu-derived emulators and is consistent with the compute shaders that were dispatched
  with storage buffers, but a few compute shaders read their table at lower offsets (from `0x260`), and **the mapping from table offset to
  storage-buffer index for compute is [unverified]**: no such dispatch ever ran.
- A shader reads the **64-bit address and the size from the table** and accesses memory with that address. An implementation that maps
  storage buffers to host-API buffer bindings therefore has to **write the table** with the real GPU address (and size) of each binding, not
  only expose the buffer another way: the translated access recovers its offset inside the host binding from the address it reads. The low
  4 bits of the address are significant (yuzu-derived recompilers compute the offset relative to `address_low & ~0xF`) **[inference]**.

### Draw parameters

| Word | Offset | Meaning |
|---|---|---|
| base vertex | `0x640` | base vertex of the current draw **[trace]** |
| base instance | `0x644` | base instance of the current draw **[trace]** |
| draw id | `0x648` | draw id of the current draw **[trace]** |

These are the words the compiler reads for base vertex, base instance and draw id. An implementation may map them to its host API's built-ins
(Vulkan: `BaseVertex`, `BaseInstance`, `DrawIndex`) instead of writing them. The convention matches the one that yuzu-derived emulators'
recompilers encode for NVN titles; it was confirmed against the shaders of one title.

### Size

An implementation can allocate `0x700` bytes per stage (the highest word of the conventions above is at `0x648`) **[inference]**; the exact
extent of `c[0]` was not determined.

Everything else in `c[0]` was not needed to run the observed shaders and is not described here.

## c[1]: the shader's private constants

The compiler places a program's **immediate constant data** (large constant arrays, jump tables, literal pools) into a constant buffer
that ships with the shader. Its size is in the control section (`constant size`, see [control-section.md](control-section.md)); its bytes
are stored **in the pool, right behind the shader's data section**, at `data size`, with the whole block (`data size + align256(constant size)`)
described by the control section's `total size` **[trace]**.

Reads of `c[1]` come in two kinds:

- **immediate-offset reads** (`c[1][0x40]`): the constant's value is fixed by the shader and the program, so a translator may replace the read
  by the value itself **[inference]**;
- **dynamic reads** (an index computed at run time, for example an indirect-branch jump table): the bank must exist as a bound buffer that
  holds the constants **[inference]**.

A read beyond `constant size` has no defined value; implementations return 0 **[inference]**.

## c[2]: the handle table

`c[2]` is **not a real constant buffer**. It is where the driver puts the 32-bit **handle words** that bound-style texture and image
instructions use:

| Offset | Contents |
|---|---|
| `0x20 + 8 * i` | handle word of texture slot `i`, `i` = 0..31 |
| `0x120 + 8 * i` | handle word of image slot `i`, `i` = 0..7 |

Encoding of the handles and the observation that only the low 32 bits are stored: [handles.md](handles.md). A shader that reads the table
**dynamically** (indexing a texture array at run time) cannot be handled by an implementation that binds textures statically; none was
observed in a drawn shader **[measured]**.

## c[3] .. c[16]: the application's uniform buffers

NVN has **14 uniform-buffer bindings per stage** (`UNIFORM_BUFFER_BINDINGS_PER_STAGE = 14`; maximum size 65 536 bytes, alignment 256)
**[header]**. They map to banks **3 to 16**: NVN binding `i` is `c[3 + i]` **[inference]**. This mapping fits every size and slot comparison
that was made (for example a shader's used size of one bank exceeded the bound size of NVN binding 0 by 8 bytes), but it was not proven by a trace
of the driver.

A shader may **declare** more uniform bytes than the bound NVN buffer holds. On hardware the excess reads whatever follows the buffer in
memory. An implementation that binds the buffer with its exact NVN size must define the excess (zeros, or a larger binding)
**[inference]**.

## What is never constant-buffer content

Constants of banks `c[0]`, `c[2]` and `c[3..16]` do **not** belong in a translated shader: they change from draw to draw. A shader
translation is therefore valid for any contents of these banks, and a cache of translated shaders needs no key on them **[inference]**.

## What was checked

The offsets of `c[0]` (storage-buffer table, draw parameters) and `c[2]` were confirmed against the shaders of one title (several thousand
stage blobs), and match the conventions that yuzu-derived recompilers already encode for NVN titles. The compute window, the `c[3 + i]` mapping and
reads of `c[0]` beyond `0x700` were not confirmed. One NVN build, one compiler version.
