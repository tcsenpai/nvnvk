<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Texture backing: from guest texel memory to Vulkan images

This page explains how texture data the game writes into NVN memory pools becomes `VkImage` content on the host GPU, and how the layer notices that the game changed it. It covers the texture module (`src/texture/` and `texture_layout.*`): descriptor layouts, formats, the Maxwell block-linear (GOB) layout and its GPU and CPU kernels, ASTC and depth/stencil emulation, sampler mapping, content tracking, the pool resolver, audits, and memory use.

Related pages: [architecture](architecture.md), [the NVN layer](nvn-layer.md), [shader translation](shader-translation.md), game profiles (nvn-native: `docs/dev/game-profiles.md`), [performance](performance.md), [testing](testing.md).

**Evidence tags.** **[measured]** is a number from our measurement records, taken on one machine (RTX 4060 Laptop GPU, NVIDIA driver 595.x, AMD Zen 5 CPU, Fedora 44), with the conditions given. **[inferred]** is something we reasoned from code or data but did not prove. **[unverified]** is believed but not checked. Other GPUs and drivers are untested.

## Contents

1. [Big picture](#1-big-picture)
2. [Memory model: pools and images](#2-memory-model-pools-and-images)
3. [Texture storage layout](#3-texture-storage-layout)
4. [TIC and TSC descriptors](#4-tic-and-tsc-descriptors)
5. [Formats](#5-formats)
6. [Block-linear (GOB) layout and the de-swizzle kernels](#6-block-linear-gob-layout-and-the-de-swizzle-kernels)
7. [The upload path](#7-the-upload-path)
8. [ASTC emulation](#8-astc-emulation)
9. [Depth and stencil conversions](#9-depth-and-stencil-conversions)
10. [Samplers and handles](#10-samplers-and-handles)
11. [Content tracking: knowing when the game wrote a texture](#11-content-tracking-knowing-when-the-game-wrote-a-texture)
12. [Audits](#12-audits)
13. [Pool resolver and descriptor memo](#13-pool-resolver-and-descriptor-memo)
14. [Memory and VRAM notes](#14-memory-and-vram-notes)
15. [Limits and open issues](#15-limits-and-open-issues)
16. [Developer switches](#16-developer-switches)
17. [Credits](#17-credits)

## 1. Big picture

An NVN game assumes unified memory. It owns a memory pool (CPU storage it supplied), places textures inside it at offsets, and then *writes the texels with the CPU* in the hardware's tiled "block-linear" layout. Nothing tells the driver when. Later the GPU samples the texture.

Our layer cannot sample the guest's tiled bytes directly in the hardware's way, so each NVN texture owns a normal, persistent **`VkImage`**. Before a draw samples a texture, the layer asks "did the CPU write this texture since I last looked?" and, if so, converts the changed part of the tiled data into the image on the GPU.

```mermaid
flowchart LR
    GW["guest CPU stores<br/>block-linear texels into pool memory"] --> TR["write tracking<br/>(mprotect + SIGSEGV, host-write hook,<br/>or page hashing)"]
    D["draw samples texture T"] --> EU["EnsureUpToDate(T)"]
    TR -->|"dirty page runs since T's cursor"| EU
    EU --> PL["dirty plan:<br/>pages -> GOB ranges -> tile rows"]
    PL --> K["GPU compute kernel<br/>de-swizzle (+ ASTC / depth convert)<br/>reads the imported pool by device address"]
    K --> IM["VkImage of T"]
    IM --> S["sampled by the shader"]
    R["render target, clear, copy, blit"] -->|"MarkGpuWritten(T)"| EU
```

Plain-text fallback:

```
game writes tiled texels into pool memory
   -> write tracking records which 4 KiB pages changed (per texture surface cursor)
draw samples texture T
   -> NvnTextureBacking::EnsureUpToDate(T)
        - GPU-authoritative texture (rendered to)?  skip
        - poll dirty runs for each (mip level, layer) surface
        - plan: dirty bytes -> GOB ranges -> whole tile rows
        - GPU compute: block-linear -> linear staging buffer (-> ASTC decode / depth split) -> vkCmdCopyBufferToImage
        - leave the image in the layout the draw needs
```

Module map:

| File(s) | What it is |
|---|---|
| `texture_layout.{h,cpp}`, `texture_layout_formats.inc` | NVN storage size, alignment, stride, mip and layer offsets (pure functions). |
| `texture/block_linear.{h,cpp}` | GOB addressing, per-surface geometry, reference swizzle. |
| `texture/block_linear_cpu*.{h,cpp}`, `block_linear_kernel.inc`, `thread_pool.*` | CPU kernels (SSE2, AVX2 with runtime dispatch, multithreaded). |
| `texture/block_linear_gpu.*`, `texture/shaders/bl_*.comp` | Vulkan compute de-swizzle and swizzle. |
| `texture/dirty_plan.*` | Dirty byte runs to GOB ranges and tile-row spans (pure). |
| `texture/texture_content.*` | `TextureUploader` (kernels, staging) and `TextureContent` (one per texture). |
| `texture/write_tracker.*`, `guest_write_registry.*`, `range_index.h`, `hash_poll_source.h` | Content tracking. |
| `texture/tex_format.*` | NVN format table (157 rows) and device resolution. |
| `texture/astc_decoder.*`, `shaders/astc_decode*.{comp,glsl}` | ASTC GPU decoder. |
| `texture/depth_convert.*`, `shaders/depth_convert.comp` | Z24S8 / depth plane conversions. |
| `texture/tic.*`, `tsc.*`, `texture_handle.h`, `sampler_map.*` | Hardware descriptor layouts, handle encoding, sampler mapping. |
| `texture/vk_compute.*`, `vk_util.*` | Compute-kernel helper, device-address buffers, barriers. |
| `texture/backing/texture_backing_nvn.*` | Glue to the NVN `Texture` and `MemoryPool` objects (`NvnTextureBacking`). |
| `program/pool_resources.*` | Pool-backed texture/sampler lookup for the draw path. |
| `texture/tests/`, `texture/tools/` | Tests, benchmarks, shader build script. See [testing](testing.md). |

SPIR-V for the module's own compute kernels is embedded as `shaders/spirv/*.spv.inc`, regenerated with `texture/tools/gen_shaders.sh` (glslang), so the build does not need a shader compiler.

*Sources: src/texture/texture_content.h, backing/texture_backing_nvn.h*

## 2. Memory model: pools and images

| NVN pool kind | Host representation | CPU texel writes | Texture content |
|---|---|---|---|
| CPU+GPU (the default) | **Imported**: the guest's memory is imported into a `VkBuffer` with `VK_EXT_external_memory_host` (zero copy, buffer device address); on Android without that extension, a `VkBuffer` bound inside the host's AHardwareBuffer block that holds the pool ([nvn-layer.md](nvn-layer.md#96-memory-pools)) | Guest memory *is* the buffer | Tracked and converted (this page). |
| `CPU_NO_ACCESS` | `DeviceLocal` buffer | none | GPU-only (render targets). |
| `GPU_NO_ACCESS` / shader code | `GuestOnly`, no buffer | n/a | n/a |
| Import impossible | `Mirrored` | re-uploaded per use | **Not supported** for textures: logged, content not maintained. |

Import is the default because it removes copies and keeps CPU and GPU coherent. In a memory-pool micro-benchmark on this machine, host-pool-to-device-pool copies reached about 12 GiB/s imported versus 6.6-6.8 GiB/s mirrored (256 MiB, PCIe-bound, median of 7 runs) **[measured]**. The cost of import is that *shader reads* of imported memory cross PCIe; that matters for large static data, not for textures, which are copied into their own images.

A texture owns a dedicated `VkImage` (VMA allocation, optimal tiling, device local). **It does not alias the pool storage.** The pool offset is bookkeeping: the layout code decides sizes, alignments and offsets, and the pool bytes keep the game's tiled layout.

`NvnTextureBacking` keeps one `Entry` per texture, in one of these states:

| State | Meaning |
|---|---|
| `Pending` | Not yet looked at; decided at first `EnsureUpToDate`. |
| `Tracked` | Has a `TextureContent`; content maintained. |
| `GpuOnly` | Lives in a pool the CPU cannot touch. |
| `Unsupported` | Cannot be maintained (invalid layout, format mismatch with the image, pool kind, tracking unavailable). Logged once; the image stays as it is. |
| `PoolGone` | Its pool was finalized. |

*Sources: src/texture/backing/texture_backing_nvn.{h,cpp} (`EnsureUpToDate`)*

## 3. Texture storage layout

`texture_layout.{h,cpp}` answers the questions the game asks the driver before it places a texture: how many bytes, what alignment, what stride, where does each mip level and array layer start. The game then writes texels at exactly those offsets, so we must answer like the real driver. `ComputeLayout(TextureParams)` is a pure function of the texture-builder parameters (target, format, flags, size, levels, samples, stride, optional packaged layout).

Rules it implements (all following deko3d's `dk_image.cpp` model of the Tegra X1; see [credits](#17-credits)):

* A **GOB** is 64 bytes x 8 rows = 512 bytes. A **tile** is 1 GOB wide and `2^tile_h` GOBs high (and `2^tile_d` deep for 3D). Tile height of the base level comes from the packaged layout word when the game supplies one, otherwise from a size heuristic on 1.5 times the height in rows; each smaller mip level shrinks its tile (`AdjustTileLog2`).
* Level size is the number of whole tiles. Layers (array slices, cube faces) are `layer_stride` apart, which is the packed level chain aligned to the tile size.
* Pitch-linear textures (`LINEAR` flag) have a stride aligned to 32 bytes (128 for linear render targets), no mips, no layers.
* Storage alignment is one GOB (`0x200`); a texture whose format has a compressed memory kind (depth/stencil and 4, 8 or 16 byte colour formats) *and* carries the compressible flag is aligned and sized to a 64 KiB big page.
* Sparse textures, TEXTURE_BUFFER targets and unusual combinations fail loudly instead of guessing.

In a comparison with answers recorded from the real driver, size, alignment, stride and per-level tile shape agreed for every texture of a trace of about 500 pool-backed textures of the supported game **[measured]**; a second, independent implementation written during the project also agreed on 6205 random levels over formats, targets and mip counts **[measured]**. Cases the game never used (for example the multisample and rectangle corners) are **[unverified]**.

*Sources: src/texture_layout.{h,cpp}*

## 4. TIC and TSC descriptors

On real hardware a texture and a sampler are described by 32-byte descriptors in memory: a **TIC** (texture image control) and a **TSC** (texture sampler control). The bit layouts follow the Maxwell hardware, and they are documented by deko3d, envytools and the yuzu/Eden emulators, which is where we took them from (see [credits](#17-credits)). `tic.{h,cpp}` and `tsc.{h,cpp}` implement lossless parse and encode over all 256 bits.

TIC (eight little-endian words), summary:

| Word | Fields (bit ranges) |
|---|---|
| 0 | format [0:7], component types r/g/b/a [7:19], swizzle sources x/y/z/w [19:31], pack [31] |
| 1 | address low |
| 2 | address high [0:16], layer base part, header version [21:24], other hints |
| 3 | by header version: block-linear tile width/height/depth and flags, or pitch-linear pitch >> 5, or 1D-buffer width |
| 4 | width-1 [0:16], layer base part, sRGB [22], view type [23:27], border size |
| 5 | height-1 [0:16], depth-1 [16:30], sparse, normalised coordinates |
| 6 | colour key, trilinear optimisation, LOD bias [6:19], anisotropy bias, max anisotropy [27:30] |
| 7 | view min/max mip, MSAA mode, min LOD [12:24] (or colour key value) |

TSC: word 0 wrap modes u/v/p, depth compare, sRGB, font filters, max anisotropy; word 1 mag/min/mip filters, reduction, LOD bias [12:25], trilinear optimisation; word 2 min LOD, max LOD, sRGB border red; word 3 sRGB border green/blue; words 4-7 raw border colour. Reserved bits are preserved.

How they were checked: the test suite re-decodes 60 thousand random 32-byte inputs with an independent field table (Eden's `TICEntry`/`TSCEntry` word, shift, width triples), sets every field to 0, 1, its maximum and each single bit and checks which bits change, and round-trips 400 thousand random TICs and 300 thousand random TSCs **[measured, at the time of writing the module]**. A third definition (deko3d's bitfield structs) was checked by hand.

Two deliberate differences from Eden: the TSC maximum-anisotropy codes are decoded with the envytools/deko3d table (1, 2, 4, 6, 8, 10, 12, 16), where Eden computes `1 << code`, which is right only for codes 0 to 2.

There is also an **NVN format to TIC format table** (`NvnTicTable`, 119 texture-capable formats), derived mechanically from deko3d's format traits and cross-checked against all 111 keys of Eden's `PixelFormatFromTextureInfo`. `BuildTic` produces the bytes that `nvnTexturePoolRegisterTexture` would write.

> **Status, honestly.** At this commit the TIC/TSC parsing, the NVN-to-TIC table, `BuildTic`, `TscFromSamplerDesc` and `sampler_map` are compiled into the library and exercised by the test suite, but **the live draw path does not read TIC or TSC bytes**. The game registers textures and samplers through NVN API calls that already carry the parameters, so the layer stores those parameters in `TexturePool` and `SamplerPool` entries and never decodes descriptor memory. We have no TIC or TSC bytes recorded from the real driver, so the layouts are validated against other implementations, not against ground truth **[unverified]**. Some fields (`trilin_opt`, anisotropy spread) follow deko3d's choices; `BuildTic` writing the base layer into both the address and `layer_base` is **[inferred]** from deko3d.

*Sources: src/texture/{tic.h,tic.cpp,tsc.h,tsc.cpp}*

## 5. Formats

`tex_format.{h,cpp}` has one row for each of the 157 NVN format values (`FindTexFormat`, `AllTexFormats`; the table index equals the NVN value, enforced by `static_assert`). A row has the Vulkan image and view formats, block size, bytes per block, aspect, default view swizzle, flags and the emulation to use. `ResolveDeviceFormat(Context&, format)` decides what this device can do: it validates usage and create flags with `vkGetPhysicalDeviceImageFormatProperties2`, picks a storage format and, if needed, an emulation. It never silently substitutes anything except the documented emulations; an unusable format is reported once with a reason.

**The channel-order rule.** NVN names the channels of a format from the *least significant* end, also for packed formats: `RGB565` has red in bits 4:0. That is the opposite of Vulkan's `*_PACK16` names. Three independent sources agree (deko3d's format traits, Eden's TIC to Vulkan table, and a GPU test that samples LSB-first bit patterns through the resolved view). Consequences: `RGBA4`, `RGB5`, `RGB5A1`, `RGB565`, `BGR565`, `BGR5*` and `A1BGR5` map to different Vulkan formats than a naive reading suggests, with sibling formats plus swizzle as fallbacks.

| NVN format group | Resolution |
|---|---|
| 8/16/32-bit R, RG, RGBA (unorm, snorm, int, float) | Plain Vulkan formats. |
| sRGB formats | UNORM image plus sRGB view (mutable format); a texture copy between an sRGB and a linear format converts through an sRGB scratch image ([nvn-layer.md](nvn-layer.md)). |
| RGBX* | RGBA formats with alpha forced to one by the view swizzle. |
| BC1 to BC7 | Native when the device supports BC; there is no BC decoder, so a device without BC resolves to "unsupported". |
| ASTC, all 28 formats | Native when `textureCompressionASTC_LDR` is set, otherwise emulated: see [section 8](#8-astc-emulation). |
| `DEPTH24_STENCIL8` | `D24_UNORM_S8_UINT` with plane split; `D32_SFLOAT_S8_UINT` with conversion on devices without D24S8: see [section 9](#9-depth-and-stencil-conversions). |
| `DEPTH32F_STENCIL8` | Table entry exists; its plane split is **not wired** (logged, texture stays as is). |
| RGB8, RGB16 (12), `*_UI2F`/`*_I2F`, `RGB10A2SN/I` | Vertex-only: no TIC format exists for them. |
| `RGB32F/UI/I` | Texture-capable in the table; unsupported by this GPU (no sampled support for three 32-bit channels). |

On this machine: 116 of the 157 values are usable as textures, 38 are vertex-only and 3 unusable **[measured]**. This GPU has no ASTC, supports BC and both depth formats, and the optional 16-bit packed formats are sampled and copied but cannot be colour attachments **[measured]**, so a game rendering into one of those would need a render-target emulation that does not exist. No ETC2/EAC format exists in this NVN enumeration.

> **Status, honestly.** `Texture::Init` resolves the VkImage through `ResolveFormat` in `nvn_vk_formats.cpp`, which for colour formats takes the image format, view format and base swizzle from `tex_format` (the same resolution the backing uploads with); the generated `nvn_vk_format_table.inc` still provides block geometry, vertex formats and the depth/compressed rows. Before this change the generated table, which names the seven packed 16-bit formats MSB-first, chose the image, so for those formats `EnsureUpToDate` logged "format table mismatch" and the texture content was not maintained (3 `RGB565` textures in one user session **[measured]**). One exception remains: a texture in a `CPU_NO_ACCESS` pool keeps the generated table's channel-swapped format when the exact one cannot be a colour attachment on the device (NVIDIA: `B5G6R5` is sampled/transfer only, `R5G6B5` is renderable **[measured]**); its texels never reach the CPU, so the bit order is internal. An `RGB565` render target in a CPU-visible pool is therefore not renderable on such a device (logged). The `GPU` test `ExecutorFormats` checks that both resolutions agree for every colour format.

*Sources: src/texture/{tex_format.h,tex_format.cpp}, nvn_vk_formats.cpp*

## 6. Block-linear (GOB) layout and the de-swizzle kernels

**Layout.** Inside a 64 x 8 byte GOB, byte `(x, y)` lives at `x[3:0] | y0<<4 | x4<<5 | y1<<6 | y2<<7 | x5<<8`. Sixteen consecutive bytes of a row stay consecutive, so a GOB is 32 *sectors* of 16 bytes; sectors `2k` and `2k+1` are the same column piece of two adjacent rows. A tile is `2^tile_h` GOBs high (and `2^tile_d` deep); the GOBs of a tile are consecutive (y fastest, then z); tiles are laid out row-major. The unit element is a texel or one compression block (1, 2, 4, 8 or 16 bytes, all of which divide a sector). GOB index equals byte offset / 512, which is also the unit used to turn dirty bytes into work. The bit positions equal Eden's `SWIZZLE_X_BITS = 0b100101111` and `SWIZZLE_Y_BITS = 0b011010000` and deko3d's model.

It was tested for bijectivity, against hand-computed offsets, against an independent re-statement of Eden's formulation on 60 thousand random coordinates, and as GPU == CPU == reference on random surfaces, block sizes, 3D volumes and GOB ranges **[measured]**.

**GPU kernels** (`block_linear_gpu.*`, `shaders/bl_*.comp`): one invocation moves one 16-byte sector, and 32 consecutive invocations move one GOB, so reads of the swizzled side are coalesced. The swizzled side is addressed through a buffer device address (the imported pool, or a staging buffer); the linear side is either a linear buffer (row pitch a multiple of 16) or a storage image written directly as unsigned-integer texels (a block-texel view for BC and ASTC). The reverse direction (linear to block-linear) exists for downloads.

**CPU kernels** (`block_linear_cpu*`): a 16-byte-sector kernel built twice, with SSE2 as the baseline and AVX2 selected at run time (the AVX2 target is enabled by pragma in `block_linear_cpu_avx2.cpp`, so that build systems which replace per-file compile options cannot lose it). Work is split over whole tiles on a small `TaskPool` (default `clamp(hardware threads, 1, 8)`, `NVNVK_TEX_THREADS`). GOB-range conversion is supported. The layer's upload and download paths use the GPU kernels; in the running layer the CPU de-swizzle is only used by the content audit (section 12), which makes it the independent oracle, and by the tests, where it is also the oracle for the GPU kernels.

Measured throughput (`bench_block_linear`, cold data: 192 MiB of distinct surfaces rotated so nothing stays in cache; GB/s of swizzled surface bytes; this machine) **[measured]**:

| Path | RGBA8 2048x2048 (16 MiB) | BC7 2048x2048 (4 MiB) | RGBA8 256x256 |
|---|---|---|---|
| CPU scalar reference, 1 thread | 0.66 | 1.31 | 0.88 |
| CPU AVX2, 1 thread | 5.5 | 5.5 | 8.9 |
| CPU AVX2, 8 threads | 14.5 | 12.1 | 8.8 |
| GPU to linear buffer, source = imported host pool | 13.3 | 13.1 | 10.8 |
| GPU to linear buffer, source in VRAM | 113 | 111 | 50 |
| GPU to storage image directly, host pool | 13.3 | 13.1 | 10.4 |
| GPU to linear buffer plus `vkCmdCopyBufferToImage`, host pool | 9.1 | 8.9 | 6.7 |

Reading: reading the pool over PCIe caps both the GPU and the multithreaded CPU at about 12-15 GB/s, but the CPU route must then push the linear result over PCIe again and costs 4-8 guest-visible cores. The GPU route is asynchronous and uses no CPU, which is why it is the default. (With hot caches the kernels report much higher figures; those are cache artefacts.)

**Dirty planning** (`dirty_plan.*`, pure and unit-tested). `PlanGobRanges` turns dirty byte runs of one surface into sorted, merged GOB ranges: gaps shorter than 64 GOBs are merged, more than 16 ranges collapse into one span, and if the plan covers more than 50 percent of the surface the whole surface is converted. `ExpandToTileRows` and `PlanRowSpans` grow ranges to whole tile rows, because the buffer-to-image copy is row based (3D surfaces expand to the whole surface). `PlanLinearRows` does the same for pitch-linear surfaces.

*Sources: src/texture/{block_linear.h,block_linear_cpu.h,block_linear_cpu_avx2.cpp,block_linear_gpu.h,dirty_plan.h,thread_pool.cpp}, shaders/bl_common.glsl*

## 7. The upload path

`NvnTextureBacking::EnsureUpToDate(tex, cmd, scope, final_layout)` is called while recording the replay, outside a render pass, for every texture a draw, dispatch or blit is about to sample. For a `Tracked` texture it calls `TextureContent::EnsureUpToDate`, which:

1. Returns at once if the texture is **GPU-authoritative** (see section 11).
2. Polls the dirty source once per *surface* (one mip level of one layer), each with its own cursor, so textures sharing a 4 KiB page, and aliasing textures, are independent.
3. On the first call, converts **every** surface even if the CPU never wrote it (zeros), so the image has defined content.
4. Per dirty surface: plan, then record kernels (below). Barriers move the image to `GENERAL` for the writes and to the requested layout afterwards.

Per surface and format class:

| Surface | Path |
|---|---|
| Pitch-linear | `vkCmdCopyBufferToImage` straight out of the pool buffer, only the dirty rows. |
| Block-linear colour, no emulation | GPU de-swizzle of the dirty tile rows into a device-local **staging buffer**, a compute-to-transfer barrier, then `vkCmdCopyBufferToImage` per row span. |
| ASTC (emulated) | De-swizzle into a staging buffer, compute barrier, decode into the RGBA8 image (section 8). |
| `DEPTH_STENCIL` / `DEPTH24` emulations | De-swizzle, split or convert planes, copy depth and stencil aspects separately (section 9). |

There is also a **direct** path (de-swizzle straight into a storage-image view of the image, about 40 percent faster in an earlier measurement). It needs `MUTABLE_FORMAT` (plus block-texel and extended-usage flags for compressed formats) on the image. Because `Texture::Init` does not create images that way today, `NvnTextureBacking` passes `image_flags = 0`, the direct path is **disabled**, and the staged path above is what runs **[inferred from code; the old measurement was not repeated]**.

**Staging arena.** Staging buffers are sub-allocated, 256-byte aligned, out of 32 MiB device-local chunks for requests up to 8 MiB (`NVNVK_STAGING_ARENA=0` returns to one power-of-two buffer per request); idle chunks are kept up to 256 MiB, and everything is released through a `ResourceScope` after the submit. The arena was added after a loading frame spent 0.5-0.9 s creating about 10 thousand dedicated staging buffers; in one run it took that job's staging time from 572 ms to 3 ms **[measured, n = 1]**. A later five-run A/B of a longer window did **not** reproduce a gain on the loading frames **[measured]**, so treat it as safe, not proven useful.

**Download.** `nvnTextureInvalidateTexels` (the game is about to read texels from the pool) runs `DownloadToPool`, a synchronous submit. It works for colour formats without emulation only; anything else fails loudly. `nvnTextureFlushTexels` marks the texture CPU-written and the next use uploads it.

*Sources: src/texture/texture_content.{h,cpp}, backing/texture_backing_nvn.cpp*

## 8. ASTC emulation

The test GPU has no ASTC support (`textureCompressionASTC_LDR` is false **[measured]**), so the 28 NVN ASTC formats (14 2D block sizes from 4x4 to 12x12, in UNORM and sRGB flavours) are emulated: the image is `R8G8B8A8_UNORM` (sRGB formats are viewed as `R8G8B8A8_SRGB`) and the blocks are decoded on the GPU. On a device with native ASTC the format table resolves to the native format and no decoder runs.

Pipeline for a dirty tile-row span: block-linear de-swizzle to a linear buffer of 16-byte blocks, then the decoder (one invocation per block) writes RGBA8 either into the image's storage view or into a linear buffer that is then copied. The decoder is `shaders/astc_decode_core.glsl`, **ported from the yuzu/Eden `astc_decoder.comp` shader**; the block parsing, trit/quint integer-sequence decoding, endpoint modes, weight unquantisation and infill and the partition hash follow it. The decode logic in turn follows yuzu's CPU decoder, which comes from the FasTC project. Both upstream licence headers are kept in the file; see [credits](#17-credits).

What we changed from the Eden shader (found by code reading and by fuzzing against ARM's astcenc; Eden's shader itself was not run **[inferred]**):

* Input is a linear block buffer by device address (no block-linear addressing in the shader); output is an RGBA8 storage image or a linear buffer (two kernels from one source).
* Output bytes are computed in integers: `C = (C0*(64-w) + C1*w + 32) >> 6` with `C0 = endpoint * 257`, byte `(C + 128) / 257`. This equals the specification's sRGB rule for all endpoint and weight values (checked exhaustively), so UNORM and sRGB share the arithmetic and the sRGB-ness comes from viewing the data as `RGBA8_SRGB`.
* **Bug fix**: the colour-endpoint integer sequence decoder read spare bits of the colour region as the trit/quint bits of a partial last group, giving wrong endpoints in about 0.2 percent of random valid blocks (never in real encoder output). We clear every bit past the exact bit count.
* Added legality checks (colour levels, integer counts, void-extent coordinates). **Invalid blocks and HDR give the ASTC error colour magenta** (the specification's error colour), where Eden wrote transparent black. The error colour is a parameter.
* HDR endpoint modes are not decoded (LDR profile only); NVN has no HDR ASTC formats. 3D ASTC is not supported.

Verification, all synthetic **[measured]**: an independent CPU reference decoder written from the Khronos Data Format specification (`texture/tests/astc_reference.h`) matched ARM's astcenc on 4.2 million random blocks (14 sizes x LDR and sRGB x 150 thousand) with 0 mismatching texels, and the GPU decoder matched the reference texel for texel on 458 thousand blocks per run (a 11 million block run once). The **golden vectors** (`texture/tests/data/astc_*.bin`, 28 files) are blocks encoded by astcenc from a *generated* test image plus astcenc's own decode; they contain no game data. The decoder's output for a texel equals astcenc's 16-bit value; converting to 8 bits is a convention: ours rounds, astcenc's default LDR path goes through fp16 and differs by exactly one level in about 16 percent of bytes (sRGB is exactly equal).

Speed (`bench_astc`, GPU timestamps, 2048x2048 texels, image output, best of 5; this machine) **[measured]**:

| Block size | Content | ms | Mblocks/s |
|---|---|---|---|
| 4x4 | real encoder output | 3.03 | 86.5 |
| 6x6 | real encoder output | 2.20 | 53.3 |
| 8x8 | real encoder output | 1.97 | 33.3 |
| 12x12 | real encoder output | 1.62 | 18.0 |

The kernel is ALU and local-memory bound and roughly independent of content. **The game profile we support does not appear to use ASTC** (its texture formats in a title-screen trace were BC formats, float formats, packed formats and depth; no ASTC) **[measured in one trace]**, so on this GPU the decoder is validated by tests and has not decoded a real game texture in a run **[unverified]**.

*Sources: src/texture/{astc_decoder.h,astc_decoder.cpp,shaders/astc_decode_core.glsl}, src/texture/texture_content.cpp (`UploadAstc`)*

## 9. Depth and stencil conversions

Vulkan copies the depth and stencil aspects of a combined depth-stencil image through separate buffer regions and separate data, but the Tegra format packs both in one 32-bit word. Eden's Vulkan backend passes the raw buffer to both aspects and relies on NVIDIA's native packing; we split the planes explicitly so the result does not depend on the driver.

`DepthConvert` (`depth_convert.*`, `shaders/depth_convert.comp`) has six modes: Z24S8 words to X8_D24 depth plus stencil bytes (native D24S8 devices), Z24S8 to float32 depth plus stencil (the `D32_SFLOAT_S8_UINT` fallback), X8_D24 to float32 (`DEPTH24` on a D32 fallback), and the three reverse directions. Float conversions are exact: `d24 -> float` is the round-to-nearest-even of `d24 / 16777215` computed with integers; `float -> d24` rounds to nearest even and clamps. Verified exhaustively over all 2^24 depth values and over 4 million random and special float bit patterns **[measured]**.

**Word layout is [inferred].** We take NVN `DEPTH24_STENCIL8` to be the hardware depth format whose word is `Z24 << 8 | S8` (stencil in byte 0), because deko3d pairs its `Z24S8` with that format and Eden's OpenGL path treats it as native `GL_UNSIGNED_INT_24_8`. The other possibility, `S8 << 24 | Z24`, is supported by `WordLayout` but not selected (`UploadDepth` uses `Z24Hi_S8Lo`). It was **never confirmed with a real capture**. In the supported game, depth-stencil textures are GPU render targets, so the CPU-side conversion runs only in tests and in downloads **[measured in one trace]**.

Not done: the `DEPTH32F_STENCIL8` plane split, and download conversions of emulated formats (the reverse kernels exist, `DownloadToPool` is not wired to them).

*Sources: src/texture/{depth_convert.h,depth_convert.cpp}, src/texture/texture_content.cpp (`UploadDepth`)*

## 10. Samplers and handles

**Handles.** An NVN texture handle is 64 bits; shaders only see the low 32: `texture id | sampler id << 20` (20 and 12 bits, the same split as Eden's `TextureHandle`). `texture_handle.h` documents the encoding of the real driver as recorded in traces: combined handles also have bit 32 set; image handles do not; the null handle is 0. Bit 32's purpose is unknown (we keep it as an opaque flag). The encodings of texel-fetch and separate texture/sampler handles were never called by the game and are **[inferred]**.

> **Known discrepancy.** `nvnDeviceGetTextureHandle` and its siblings in `api/nvn_vk_api_device.cpp` still return the value *without* bit 32. Shaders are unaffected (they read the low word), but the game stores and returns the 64-bit value, and the real driver's value includes the bit. The `Tex::Make*Handle` helpers that do it right are used by tests only.

**Samplers.** Two code paths exist:

* The **live** path is `Sampler::Create` in `nvn_vk_texture.cpp`: it maps the NVN sampler builder's parameters to a `VkSamplerCreateInfo` (filters, wrap modes, LOD bias and clamps, anisotropy, compare, reduction, border colour), logs each distinct combination once, and by default samples with exactly the anisotropy the game requested, clamped to the device maximum. `NVNVK_ANISO_FORCE=<ratio>` raises it for mip-mapped colour samplers.
* The **library** path `sampler_map.*` (`SamplerDescFromNvn`, `SamplerDescFromTsc`, `MapSampler`) is a pure, documented, tested mapping meant to replace it. Its rules: NVN wrap numbering differs from the hardware's and is mapped explicitly; `CLAMP` (GL_CLAMP) becomes border when the **mag** filter is linear (Eden's rule); mirror-clamp variants map to `MIRROR_CLAMP_TO_EDGE` (the border variant is approximated and reported); mip filter NONE becomes nearest with `minLod 0, maxLod 0.25`; standard border colours use the standard Vulkan enums and others use custom borders when the device has them, otherwise the nearest standard colour; reduction min/max needs `samplerFilterMinmax`; every approximation is reported in `SamplerMapInfo` and logged once. It was exercised with 10,368 matrix samplers and 2,000 random TSC-derived samplers under validation (0 messages) **[measured]**.

The live path differs from the library path in places (it keys `CLAMP` on the **min** filter, and a sampler without mip filtering can get `minLod > maxLod` when the requested minimum LOD exceeds 0.25), read from code, not shown to matter for the supported game **[inferred]**. Sampler pool entries hold one `VkSampler` each, so a TSC cannot say whether its border is float or integer; the stand-in comparison sampler handles depth.

Anisotropy and Eden: at the station scene, floors at grazing angles were reproducibly sharper in Eden's own renderer than in ours (far-floor Laplacian variance about 265 versus about 152) **[measured]**. We suspect the cause is Eden's `1 << code` decode over-filtering relative to the hardware table (1, 2, 4, 6, 8, 10, 12, 16), which would make ours the more faithful, but we did not prove it **[inferred]**.

*Sources: src/texture/{texture_handle.h,sampler_map.h,sampler_map.cpp}, nvn_vk_texture.cpp (`Sampler::Create`), api/nvn_vk_api_device.cpp*

## 11. Content tracking: knowing when the game wrote a texture

This is the part that keeps stale textures away. The aim: **never miss a CPU write, and do not pay for writes that did not happen**.

### 11.1 Sources of writes

| Writer | How we see it |
|---|---|
| Guest code running in the JIT stores through the **fastmem arena** (the mapping the GPU also imports) | The tracker protects tracked pages read-only; the first store faults, is recorded, and retried. |
| The host itself writes guest memory (HLE file reads, kernel copies, host hooks) via the **physical backing mapping** | The host's own memory observer (in nvn-native: hunks in `core/memory.cpp` that call a `HostMemoryObserver` after the data landed) forwards each write to `NvnVk::OnHostWrite(vaddr, size)`; `GuestWriteRegistry` maps the guest address to a tracker range and calls `MarkDirty`. |
| `svc` map, unmap, set-permission change the arena mapping under a tracked range | The host reports them through `NvnVk::OnRemap(vaddr, size, kind, backing_host_addr)` and the tracker detaches or re-arms the affected pages. |
| `nvnTextureFlushTexels` | The game says it wrote texels: `UploadFromPool` marks the **whole** texture CPU-written (a software hint, `MarkDirty`; the region argument is ignored, conservatively) and clears its GPU-authoritative flag. (`nvnMemoryPoolFlushMappedRange` does nothing for coherent imported pools and does not feed the tracker.) |
| GPU writes | Not CPU writes: not tracked, by design. |

Eden's page table has no per-page "watch word" (a per-page write-barrier word that an earlier, experimental code path of this project used; the tracker and the `GuestMemory` interface still have the hook for it, and `RangeOptions::Watch` stays unset). `GuestMemory::GetWatchWords` therefore returns "unsupported" and the tracker relies on the arena protection plus the host-write observer **[inferred from code]**. The observer costs one relaxed atomic load per host write when it is not installed. Raw pointers obtained with `GetPointer`/`GetSpan` and some raw kernel copies are not observed (documented limit).

### 11.2 `WriteTracker`

`WriteTracker` (`write_tracker.*`, singleton) tracks host ranges at 4 KiB pages with `mprotect` and a SIGSEGV handler:

* Each page has one 64-bit atomic word (`state | stamp << 3`): `Open` (writable), `Armed`, `Hint` (armed plus a software hint), and the transient `Arming` and `Opening` owned by one thread.
* **Cursors.** A consumer (one per texture surface) keeps an opaque cursor, initially 0. `Poll`/`PollRuns` re-arm the pages written since they were last armed (one `mprotect` per coalesced run), then report pages whose stamp is newer than the cursor.
* **Guarantee** (stress-tested): a store executed after step 1 of poll N is reported by poll N+1 of the same cursor, even if it raced with the copy; a store that completed before poll N is in the copy of poll N.
* A fresh range is "dirty since never", because memory written before registration is invisible: the first poll with cursor 0 reports everything dirty.
* **Sequential readahead** (default 64 pages): a fault on the page after the window of the previous fault doubles the window up to 64 pages, so a sequential fill costs about `log2(64) + size/64` faults instead of one per page. Pages opened ahead count as dirty (over-approximation; nothing is ever missed). Random writes stay exact.
* **Hot pages.** A page that faults 4 times in one frame (`NVNVK_WT_HOT=F,S,C`, default `4,0,8`; `off` disables) is demoted: it stays writable, is validated by a 64-bit content hash at each poll, and is armed again after 8 quiet frames. `AdvanceEpoch` is called once per presented frame.
* **Remaps.** Unmapped or non-read-write pages are *detached* (never touched by `mprotect`, always dirty); read-write remaps make pages writable and dirty, and the next poll arms them.
* **Failure is loud and safe.** A failed `mprotect` (for example the kernel's per-process map limit, `vm.max_map_count`) degrades the range to "always dirty" with a log line.
* **Signal handler**: async-signal-safe (lock-free snapshot lookup, atomics, `mprotect` and `write(2)` only), installed at the first `Register`, so it sits on top of the JIT's handler and **forwards** everything that is not a write fault on an armed page of a registered range to the previous disposition, including `SIG_DFL` (restore the default and re-execute, so a genuine crash is reported normally).

Measured on this machine (`bench_write_tracker`, quiet host) **[measured]**:

| Operation | Cost |
|---|---|
| Write fault, one thread | 1.5-1.6 us per page |
| Write fault, 4-8 threads | 3.0-3.5 us per page (`mmap_lock` contention) |
| Re-arm, 1 page / 256 coalesced pages | 0.7 us / 4.4 us |
| Clean poll of a 16 KiB window / the whole 490 MiB pool | 30 ns / 51 us |
| Sequential 64 MiB fill, per MiB: one fault per page / readahead 64 | 339 us / 21.7 us |

Registration itself (watch words, `mprotect` over the whole pool, backing runs, registry) took 5-70 ms for the big pools the game streams textures into. It used to run on the replay thread at the first draw that sampled a texture of a new pool, and in one profile the walking-time frame spikes were this registration (26 jobs of 38-81 ms, plus most of the long guest waits). It now runs on a background thread (`NvnPrewarm`, started when the first texture of an imported pool is created; `NVNVK_TEX_PREWARM=0` restores the lazy behaviour). In an interleaved A/B (n = 3, scripted district walk, no real presents, medians) frames over 50 ms went from 24 to 3, p99 from 66 to 29 ms and time in slow frames from 2205 to 389 ms **[measured]**. The cost is that more pools are registered earlier (peak live ranges about 1.1 thousand before, about 2.0 thousand after, in that run; the table limit is 65,536), including pools that only hold render targets.

### 11.3 `GuestWriteRegistry` and `RangeIndex`

The registry maps guest virtual ranges to tracker ranges. Its hot entry points, `OnHostWrite` and `OnRemap`, run on emulated threads, so they must be cheap and must never block: a lock-free 2 MiB-granule bitmap pre-filter rejects almost every write (TLS, IPC messages and so on) with one load and one bit test, and a hit does a binary search in a `RangeIndex`. `RangeIndex` is a sorted, non-overlapping range table with read-copy-update snapshots, an epoch counter with two parities so a stream of readers cannot starve a writer, and async-signal-safe readers (the SIGSEGV handler uses it too). It replaced fixed arrays of 1,024 and 4,096 slots that a game with thousands of memory pools exhausted, which silently left pools untracked. The registry also detects when the guest maps the same physical memory a second time at another address (an alias; stores through it would be invisible) and logs it loudly. A hit costs about 40 ns versus 1.5-3 us for a fault **[measured, noisy machine]**.

### 11.4 Hash polling fallback

If the tracker refuses a pool (range table full, overlap, metadata allocation failure, mapping check) or the registry cannot take it, the textures of that pool are kept current by **hashing**: `HashPollSource` hashes each polled 4 KiB page, compares with the hash stored by the last poll, and hands out fresh sequence stamps when it differs, using the same cursor protocol as the tracker. There are no signals and no `mprotect`; it costs one pass over the polled window per poll (the header estimates about 0.1 us per cached 4 KiB page) and is **slower but never stale**. The number of such pools is reported as "pools hashed".

### 11.5 GPU-authoritative textures

A texture the GPU writes (attachment, clear, copy, blit or storage-image destination, downsample, `nvnTextureWriteTexels`) is marked with `MarkGpuWritten`. Its image is then authoritative and CPU memory is ignored until the game announces CPU writes with `nvnTextureFlushTexels` (`MarkCpuWritten`). **Every executor write path must call `MarkGpuWritten`**: a texture whose pool pages the CPU never wrote would otherwise be overwritten with zeros at its first sampled use. In one scene, 116 of 117 thousand "does this texture need work" checks hit a GPU-authoritative texture, so that check is lock-free **[measured]**.

Aliasing (placed resources): each texture polls its own windows, so two sampled textures over the same memory both see CPU writes. A texture the GPU wrote and that aliases memory later read as a *different* texture is not supported.

*Sources: src/texture/{write_tracker.h,write_tracker.cpp,guest_write_registry.h,range_index.h,hash_poll_source.h,dirty_plan.h}, backing/texture_backing_nvn.cpp; nvn-native: src/video_core/nvn_glue/nvn_native.cpp (observer adapter); nvnvk.cpp (ConfigureWriteTracking, hot policy)*

## 12. Audits

Two debugging modes verify the machinery above against ground truth. Both are developer switches and add noticeable overhead.

### 12.1 `NVNVK_TEX_AUDIT=1`

`AuditCoherence` runs once per presented frame and does three checks:

1. **Hash audit ("STALE").** After each upload the backing stamps a 64-bit hash of the texture's guest bytes. Later, for a texture the tracker calls clean, it re-hashes (budget about 48 MiB per frame, rotating through textures). If the bytes changed and the tracker still reports nothing after a 3 ms grace period (a write may be in flight: the data lands before the tracker hears about it), it logs `TEX AUDIT: STALE texture ...` with the format, size and guest address.
2. **GPU-owned textures.** For a GPU-authoritative texture it hashes the guest bytes at first sight and logs when they later change: the CPU wrote memory that the GPU image ignores by design.
3. **Content audit ("CONTENT MISMATCH").** For textures *sampled since their last audit* it reads the image back (a synchronous submit) and compares every surface with a **fresh CPU de-swizzle** of the pool memory. Only colour formats without emulation are compared; others are skipped. Only textures the tracker calls clean are compared (a pending upload is not a loss). Budget about 8 MiB compared per frame, at most once per 500 ms per texture (`NVNVK_TEX_AUDIT_MS`), optionally skipping small textures (`NVNVK_TEX_AUDIT_MIN_KB`). A mismatch is re-checked after 3 ms, and the log lists differing bytes, the bounding box, bytes that are zero on the GPU while the pool has data (an update that never arrived), and the tracker counters at the last upload.

Every 100 content checks it logs a progress line: `TEX AUDIT: N content checks (image vs fresh CPU de-swizzle), S stale, D deferred`.

Evidence **[measured]**:

| Run | Result | Conditions |
|---|---|---|
| Audit plus descriptor verify (final integration candidate) | **87,400 content checks, 0 stale** | 105 s, district scene, real presents, `NVNVK_TEX_AUDIT=1 NVNVK_DESC_VERIFY=1` |
| Eden-port validation run | 33,600 content checks, 0 stale, 0 deferred | 206 s, Xvfb (software presents, about 6 fps), Khronos validation layer on |
| Earlier build, district | 150,600 content checks, 0 stale | 108 s |

**Limits.** In the scenes we reached, no game code streamed new texels into a texture after its first use, so a clean audit proves "no missed write in what actually happened", not that a missed write would always be caught. The in-game host-write self-test (`NVNVK_HOST_WRITE_SELFTEST=<seconds>`) rewrites the first 64 bytes of a clean live texture through `Memory::WriteBlock` and checks that the hook counts it and the backing then has work; it passed on an earlier build. The audit cannot see anything the game never samples.

### 12.2 `NVNVK_DESC_VERIFY=1`

The stage-descriptor-set memo (section 13) reuses a descriptor set already written into the descriptor ring when a 128-bit digest of all inputs matches. With `NVNVK_DESC_VERIFY` every memo hit is recomputed from scratch (`WriteStageDescriptors`) and compared byte for byte with the ring contents, and a difference is counted as a memo mismatch (a memo bug). The end-of-run report prints `stage descriptor set memo N hits / M built; verify: K checks, X MISMATCHES`.

Evidence **[measured]**: 1,405,726 verify checks (4,286,374 sets built) with **0 mismatches** in the same 105 s run as above; 354,278 checks with 0 mismatches in the memo's own development run.

A separate mode, `NVNVK_DRAW_CACHE=verify`, checks the older whole-draw cache (itself off by default): 7,458,166 checks, 0 mismatches in a 103 s run.

*Sources: src/texture/backing/texture_backing_nvn.cpp (`AuditCoherence`, `AuditContent`); src/texture/texture_content.h (`AuditAgainstPool`); src/nvn_vk_draw.cpp (memo verify)*

## 13. Pool resolver and descriptor memo

At draw time the layer needs the `VkImageView` and `VkSampler` behind each texture handle the game bound. `program/pool_resources.*` provides it:

* **`PoolCache`**: a direct-mapped memory of pool lookups (512 slots each for textures and samplers), used by the replay under the submit lock only. A draw resolves the same few hundred texture and sampler ids again and again (specialisation query, texture preparation, descriptor writes). An entry is valid while the pool's change counter (`TexturePool::epoch`, `SamplerPool::epoch`, bumped by every registration) equals the one it was filled under; it holds the texture weakly, so a finalized texture counts as unbound. Entries pinned by the running executor skip even the weak-pointer lock.
* **`PoolTextureQuery`**: answers the shader specialisation question "what is bound at this slot, and is it an integer or depth format?" (see [shader translation](shader-translation.md#6-specialisation-variants-of-one-shader)).
* **`PoolResolver`**: produces the view, its type, the image layout (read-only depth layout when a depth buffer is sampled while also the read-only attachment) and the sampler. `TextureAs` adapts the *dimensionality* of a view to what the shader was compiled for, the same pairs Eden's `ImageView` creates for one TIC type: 2D to 2D array, 2D array to 2D (one layer), 1D to 1D array and back, cube to cube array and back (whole cubes). Anything else (for example a cube instruction on a 2D texture) is reported as a mismatch and uses a zero stand-in, which reads like Eden's null descriptor (all zeros).
* **Stage descriptor-set memo** (in `nvn_vk_draw.cpp`, 2048 slots): per submission, a 128-bit digest of every input of a stage's descriptor set (shader interface, uniform and storage buffer ranges, texture handle, view, sampler and layout, constants) selects a set that an earlier draw already wrote into the ring, valid while the retire value is unchanged and the ring has not wrapped. A hit skips the c[0] block, the ring allocation and the descriptor writes. It is one of several replay-throughput switches (`NVNVK_REPLAY_OPT`; the memo needs the bits `kOptDescCache`, `kOptTexOnce` and `kOptDescStage`). We measured the **whole switch set together, not the memo alone**: with it, the replay thread went from 9.4 to 7.9 ms per frame at idle and from 9.6 to 7.5 ms while walking (medians of 5 interleaved runs, scripted district scene, no real presents), with no fps change because that scene is capped at 60 fps **[measured]**.

*Sources: src/program/pool_resources.{h,cpp}; src/nvn_vk_draw.cpp; src/nvn_vk_replay_opt.h*

## 14. Memory and VRAM notes

* **Host memory.** Imported pools are the game's own memory, so texture data is not duplicated on the host except for transient staging. In an early comparison, process RSS of the layer was about 2.4 GB higher than Eden's own renderer at the station scene (peak 9.5 versus 7.1 GB; 8.15-9.6 GB across runs) **[measured]**. That comparison was made at the Eden-port stage, which by our reading of the notes was before the `Stored` shader policy became the default (that policy later removed about 1.6 GB of peak RSS in a district scene by not keeping every shader object resident; see [shader translation](shader-translation.md#921-the-stored-and-eager-policies)). We did not repeat the comparison with Eden afterwards and did not break the difference down, so the current gap may be smaller **[inferred]**.
* **VRAM.** Every NVN texture has a persistent `VkImage`, plus a 64 MiB descriptor ring and staging chunks. The process's VRAM (as reported by `nvidia-smi pmon`) was about 1.7 GiB in the station scene versus about 1.1 GiB for Eden's own renderer (+0.6 GiB), which the notes attribute to the Vulkan images of every NVN texture and the descriptor ring **[measured; attribution inferred]**. The layer's own VMA statistics were flat over a run: 4180 allocations, 918 MiB, from the first minute to the end of a 300 s run, with no growth in RSS or VRAM **[measured]**.
* **Budgets.** There is **no VRAM budget manager, eviction or texture streaming policy**: images stay resident for the life of the texture. `Context::MemoryReport` prints VMA heap statistics and the driver's reported budget but nothing acts on them. On a GPU with much less VRAM than the laptop GPU we tested, or in scenes much larger than the ones we reached, running out of device memory is possible and would show up as a Vulkan allocation failure **[unverified]**.
* **Staging.** At most 256 MiB of idle staging is kept; chunk size 32 MiB (section 7).
* **Texture memory is not shared with the Eden GPU path**: in native mode Eden's own texture cache is not used.

*Sources: src/nvn_vk_context.cpp (`MemoryReport`), texture/texture_content.cpp*

## 15. Limits and open issues

* Packed 16-bit render targets in CPU-visible pools are not renderable on devices without attachment support for the exact format (section 5). The direct upload path is disabled until `Texture::Init` creates mutable-format images (section 7).
* TIC/TSC decoding, the NVN-to-TIC table, `BuildTic` and `sampler_map` are not used by the live path (sections 4, 10). Real-driver descriptor bytes were never captured.
* Handle encoding returned to the game lacks bit 32 (section 10).
* Z24S8 word layout is inferred, `DEPTH32F_STENCIL8` is not wired, download of emulated and depth formats is not wired, BC emulation (a decoder for devices without BC) does not exist, 3D and HDR ASTC are unsupported.
* Mirrored and guest-only pools: textures there are not maintained. Multisampled textures and TEXTURE_BUFFER targets have no CPU content.
* Pitch-linear textures in emulated formats are rejected.
* Tracking limits: writes through `GetPointer`/`GetSpan` and some raw kernel copies are invisible; `read(2)`/`recv(2)` into an armed range would fail with `EFAULT` (tracked memory must not be used as a syscall buffer); a failed pool import of read-only memory poisons later host-pointer imports on NVIDIA (so import happens before the range is armed); the per-process map limit can degrade a range to always-dirty; transparent-huge-page interaction was not measured; the ARM64 host path is untested.
* Content audit coverage is the scenes we reached; none streamed textures after first use (section 12).
* No VRAM budget (section 14).
* Real-game texture data was used only in private checks (layout sizes, a smoothness heuristic on de-swizzled data); nothing in the repository depends on it. The golden test vectors are synthetic.
* One GPU vendor tested. The ASTC emulation, depth fallbacks and sibling-format fallbacks exist for other devices but ran only against fake-device tests there.

*Sources: src/{nvn_vk_texture.cpp,api/nvn_vk_api_device.cpp}; texture/backing/texture_backing_nvn.cpp*

## 16. Developer switches

Environment variables that exist in the code today (verified with `grep`). They are for developers, **may change or disappear**, and are not part of the supported user interface.

| Variable | Effect |
|---|---|
| `NVNVK_TEX_AUDIT=1` | Content and hash audits (section 12.1). |
| `NVNVK_TEX_AUDIT_MS=<ms>` | Minimum interval between content audits of one texture (default 500). |
| `NVNVK_TEX_AUDIT_MIN_KB=<kB>` | Skip content audit of textures smaller than this. |
| `NVNVK_DESC_VERIFY=1` | Verify descriptor-set memo hits (section 12.2). |
| `NVNVK_TEX_TRACE=<substring>` | Log content creation and uploads of textures whose `WxH_FORMAT` name contains the substring. |
| `NVNVK_TEX_PREWARM=0` | Register pools with the tracker lazily on the replay thread instead of in the background. |
| `NVNVK_STAGING_ARENA=0` | One power-of-two staging buffer per request. |
| `NVNVK_TEX_THREADS=<n>` | Threads of the CPU de-swizzle pool. |
| `NVNVK_WT_HOT=off\|F,S,C` | Hot-page policy of the write tracker (default `4,0,8`). |
| `NVNVK_HOST_WRITE_HOOK=0` | Do not install the host-write observer (HLE writes then stay invisible). |
| `NVNVK_HOST_WRITE_SELFTEST=<seconds>` | In-game proof that a host write reaches the tracker. |
| `NVNVK_HOST_WRITE_LOG=<n>` | Log host writes of at least this many bytes. |
| `NVNVK_ANISO_FORCE=<ratio>` | Minimum anisotropy for mip-mapped colour samplers. |
| `NVNVK_REPLAY_OPT=<hex mask>` | Replay throughput switches, including the descriptor memo (see `nvn_vk_replay_opt.h`). |
| `NVNVK_VALIDATION=1` | Enable the Khronos validation layer. |

The standalone texture tests read a few more variables of their own (`NVNVK_DEVICE`, `NVNVK_ASTC_FUZZ_SCALE`, `WT_STRESS_ROUNDS`); see [testing](testing.md).

*Sources: grep of getenv in src/texture/, nvn_vk_texture.cpp, nvn_vk_draw.cpp, nvnvk.cpp*

## 17. Credits

This module is our own code, but it describes hardware and file formats that other projects documented first, and one shader is a port:

* **deko3d** (devkitPro, zlib licence) was the reference for the Tegra X1 block-linear layout, the TIC/TSC bit fields, the NVN-format-to-hardware-format traits and the descriptor swizzle conventions. We re-derived the facts into new code; the table provenance is named in the source comments.
* **envytools** documents the Maxwell descriptor and format names and the anisotropy code table.
* **yuzu and Eden** (`video_core/textures/decoders.cpp`, `texture.h`, `maxwell_to_vk.cpp`) were the cross-check for the bit layouts, GOB swizzle masks, format keys and the sampler rules. A 14-line enumeration in `tic.h` follows Eden's `texture.h`.
* **The ASTC GPU decoder** `shaders/astc_decode_core.glsl` is a port of yuzu/Eden's `astc_decoder.comp`; its decode logic follows yuzu's CPU decoder, which derives from **FasTC** (University of North Carolina at Chapel Hill, Apache-2.0). ARM's **astcenc** (Apache-2.0) was used only as an external test oracle; none of its code is included. The golden test data are astcenc *output* for a generated image.
* **nnheaders** (the NVN header catalogue) was the reference for the names and values of the NVN enumerations (formats, texture targets, texture flags).
* The Vulkan Memory Allocator (VMA) manages image and buffer memory.

Full attribution and licences: [CREDITS](../CREDITS.md).
