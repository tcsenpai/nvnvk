<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# Texture, sampler and image handles

Licence: CC0-1.0 (see [README.md](README.md)). Provenance labels: **[header]**, **[trace]**, **[measured]**, **[inference]**.

NVN programs do not bind texture objects to shaders. They put **descriptors** into **pools** (a texture pool and a sampler pool), refer to a
descriptor by its **index** (its id), and give the shader a **handle**: a number that names an index pair. This note is about those numbers.

## Pools and descriptors

- A **texture pool** is a block of a memory pool that holds texture descriptors; a **sampler pool** holds sampler descriptors. A pool is
  created from a memory pool, an offset and a **count** of descriptors (`nvnTexturePoolInitialize`, `nvnSamplerPoolInitialize`) **[header]**.
- `nvnTexturePoolRegisterTexture(pool, id, texture, view)` writes the descriptor of a texture (or texture view) into slot `id` of the pool;
  `nvnSamplerPoolRegisterSampler(pool, id, sampler)` (or `...RegisterSamplerBuilder`) does the same for a sampler **[header]**.
- Both descriptor kinds are **32 bytes** (`nvnDeviceGetInteger` answers `TEXTURE_DESCRIPTOR_SIZE = 32` and `SAMPLER_DESCRIPTOR_SIZE = 32`),
  and the device reports **256 reserved descriptors** at the start of each kind (`RESERVED_TEXTURE_DESCRIPTORS`,
  `RESERVED_SAMPLER_DESCRIPTORS`). These retail-device values come from the reconstructed headers **[header]**; the real driver gave the same
  answer to every `nvnDeviceGetInteger` query the observed title made **[trace]**. Every texture id and sampler id observed in a handle was
  at least 256 **[trace]**, which is consistent with the reserved range being unavailable to the program **[inference]**.
- The largest pools are `MAX_TEXTURE_POOL_SIZE = 1 048 576` (2^20) and `MAX_SAMPLER_POOL_SIZE = 4096` (2^12) descriptors **[header]**, which is exactly
  what the 20-bit texture id and the 12-bit sampler id of a handle (below) can index.
- The descriptors have a **hardware format**: the texture image control (TIC) and texture sampler control (TSC) of the Tegra X1 / Maxwell GPU.
  Their bit layouts are public hardware documentation (the open-source deko3d library and the envytools documentation describe them; so do
  the yuzu-derived emulators). They are not repeated here. What matters for NVN semantics: **the pool memory is read by the GPU as the
  application wrote it**, so an implementation that does not read pool memory must keep its own table from the `Register*` calls instead
  **[inference]**.
- A draw uses the pools that are **currently bound** to the command buffer (`nvnCommandBufferSetTexturePool`, `nvnCommandBufferSetSamplerPool`):
  a handle means different textures under different bound pools. Resolution of a handle happens at draw time **[inference]**.

## The 64-bit handle

`nvnDeviceGetTextureHandle(device, textureId, samplerId)` returns a 64-bit **combined texture handle** **[header]** (the arguments are
**ids**, not objects). From traces of a real driver, over several runs of one scene, every observed (textureId, samplerId, return) triple obeyed
**[trace]**:

```
handle = 0x1'0000'0000  |  (samplerId << 20)  |  textureId        (textureId < 2^20, samplerId < 2^12)
```

| Bits | Field |
|---|---|
| 0..19 | texture id: index into the texture pool (20 bits) |
| 20..31 | sampler id: index into the sampler pool (12 bits) |
| 32 | set on every combined texture handle observed (see below) |
| 33..63 | zero in every observed handle |

For example (synthetic values), texture id `0x123` with sampler id `0x105` gives `0x1'1050'0123`.

**Image handles** (storage images) are different: `nvnDeviceGetImageHandle(device, textureId)` returned the **bare texture id**, with **no
bit 32** and no sampler field **[trace]**.

**The null handle** is `0`: the value the application stores for "nothing bound" has no bit 32 set **[trace]**.

**Bit 32.** What it means is **unknown**. It was set on every combined texture handle and on nothing else that was observed. It is consistent
with a "this is a texture handle, not an image handle" tag, and equally with a "valid" marker; the traces do not tell the two apart.
The shader never sees it (see below). The application stores the 64-bit value and passes it back to `nvnCommandBufferBindTexture` and to
other calls, so an implementation should return the same value the driver returns, **including bit 32**, and ignore bit 32 when it
resolves a handle **[inference]**. (An implementation that omits the bit is harmless for rendering as far as is known, but the application
could compare or validate handles.)

**Never observed.** These functions were resolved but never called in any trace, so their encodings are **[inference]**:

| Function | Encoding that is consistent with the others |
|---|---|
| `nvnDeviceGetTexelFetchHandle(device, textureId)` | like the combined handle with sampler id 0 |
| `nvnDeviceGetSeparateTextureHandle(device, textureId)` | texture id in bits 0..19, with the texture tag |
| `nvnDeviceGetSeparateSamplerHandle(device, samplerId)` | sampler id in bits 20..31, no texture tag |

A shader that combines a separate texture handle with a separate sampler handle bitwise-ORs the two 32-bit words, so the low word of a
separate texture handle must be the plain texture id and the low word of a separate sampler handle must be `samplerId << 20`.

## How a shader sees a handle

`nvnCommandBufferBindTexture(cb, stage, slot, handle)` and `nvnCommandBufferBindImage(cb, stage, slot, handle)` do not touch the shader.
They store the handle in the **driver's per-stage constant buffer, bank `c[2]`** (see [constant-buffers.md](constant-buffers.md)), and
**bound-style texture instructions read a 32-bit word from there**:

| What | Where in `c[2]` | Slots |
|---|---|---|
| texture handle of slot `i` | `0x20 + 8 * i` | `i` = 0..31 **[trace]** for the base and stride; the slot count is **[inference]** |
| image handle of slot `i` | `0x120 + 8 * i` | `i` = 0..7; only slots 1 and 2 were observed (`0x128`, `0x130`), the rest is **[inference]** |

Only the **low 32 bits** of the handle are stored where the shader reads: bit 32 and above are invisible to the shader. The word is split as
`textureId = word & 0xFFFFF`, `samplerId = word >> 20`, which is the same split as the `TextureHandle` of yuzu-derived emulators
(`tic_id : 20`, `tsc_id : 12`) **[trace]**.

Consequence for translators: a handle's value changes from draw to draw, so a shader translator must **not bake the handle into the
translated shader**. What the shader needs to know ahead of time (the texture's dimensionality, whether it is an integer format) must come
from what is bound at the slot when the draw happens **[inference]**.

## What was checked

The encodings above are implemented in nvnvk (`src/texture/texture_handle.h`, `src/nvn_vk_objects.h`) with static assertions on the
traced triples. The combined-handle triples and the two image handles come from four runs of one scene on one NVN build, all identical.
The bit-32 question, the three never-called functions and the image-slot count are open.
