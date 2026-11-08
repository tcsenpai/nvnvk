<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# The NVN layer: how the NVN API is represented and implemented

> This page is about the NVN layer library. It refers to the hook mechanism, which is the host's business (in the reference host, the `nvn-native` Eden fork: `nvn-native: docs/dev/jit-hooks.md`); what a host must provide is in [hosting.md](hosting.md).

NVN is the low-level graphics API of the Nintendo Switch. The game calls it directly. This page describes how we represent that API in C++, how a guest call arrives at a host function, how the NVN objects are modelled on Vulkan, what is implemented and what is not, **which Vulkan features and extensions the layer needs and what happens when one is missing**, and how problems are reported.

Other pages: the big picture is in [architecture.md](architecture.md); how the hook mechanism works is in the host's documentation (`nvn-native: docs/dev/jit-hooks.md`); shaders in [shader-translation.md](shader-translation.md); textures in [texture-backing.md](texture-backing.md); presentation in [pacing.md](pacing.md). Game-specific details live in a *game profile* (the mechanism: `nvn-native: docs/dev/game-profiles.md`), shipped in the game pack of a per-game repository. This page is generic: it contains no game offsets, no shader hashes, and no game data.

Labels: **[measured]** = observed in a run described in the sources; **[inferred]** = derived from code, a model or an argument; **[unverified]** = not checked at all. Measured numbers come from one machine (RTX 4060 Laptop GPU, NVIDIA driver 595.x, AMD Zen 5, Fedora 44, mostly on a headless X server with a benchmark mode that does not really present); other GPUs are untested.

Contents: [1. The generated catalogue](#1-the-generated-catalogue) · [2. From a guest call to a Vulkan call](#2-from-a-guest-call-to-a-vulkan-call) · [3. The object model](#3-the-object-model) · [4. Memory layout of guest-visible structs](#4-memory-layout-of-guest-visible-structs) · [5. What is implemented, stubbed, and not implemented](#5-what-is-implemented-stubbed-and-not-implemented) · [6. Vulkan requirements](#6-vulkan-requirements) · [7. Device selection](#7-device-selection) · [8. How problems are reported](#8-how-problems-are-reported) · [9. NVN semantics worth knowing](#9-nvn-semantics-worth-knowing) · [10. Changing the API surface](#10-changing-the-api-surface) · [11. Developer switches](#11-developer-switches-may-change) · [12. Credits](#12-credits)

## 1. The generated catalogue

The layer does not hand-write 538 function signatures. They are **generated** from a description of the NVN API.

```mermaid
flowchart LR
    NH["nnheaders checkout<br/>(external, not in this repo)"] --> G1["tools/gen_nvn_catalog.py"]
    NM["nvn_main.txt<br/>535 names the game references"] --> G1
    G1 --> T["nvn_types.h<br/>structs, enums, sizes"]
    G1 --> A["nvn_api_table.inc<br/>NVN_API(name, ret, object, args...)"]
    G1 -- "catalogue, in memory" --> G2["tools/gen_nvn_vk_api.py"]
    D["api/*.cpp<br/>hand-written definitions"] --> G2
    G2 --> H["nvn_vk_api.h<br/>one declaration per function"]
    G2 --> R["nvn_vk_register.inc<br/>dispatcher registration"]
    G2 --> U["nvn_vk_api_unimplemented.cpp<br/>loud stubs"]
```

| File | Where | What it is |
|---|---|---|
| `tools/data/nvn_main.txt` | input of the generator | The 535 NVN function names the first supported game references. Their order is the order of the X-macro table, and an enumerator `NvnVk::NvnApi::<name>` exists for each. Three vendor-interop names (`INTEROP_OBSERVED` in `gen_nvn_catalog.py`, see [section 9.8](#98-vendor-interop-nvx-media-libraries)) are appended after them: 538 rows. |
| `tools/gen_nvn_catalog.py` | generator | Reads the NVN headers from an **external** `nnheaders` checkout and `nvn_main.txt`; writes the two files below. Deterministic: rerunning rewrites byte-identical files. The JSON catalogue is not committed; `--emit-json FILE` writes it on request. |
| `nvn_types.h` | `src/catalog/` (generated) | A self-contained C++ view of the NVN types: scalar aliases with guest ABI widths, enums (enumerator names without the `NVN_<ENUM>_` prefix), bit-flag helpers, opaque object structs with their **header** sizes, plain structs, and the table of `nvnDeviceGetInteger` answers of a retail Switch. |
| `nvn_api_table.inc` | `include/nvnvk/` (generated) | The X-macro `NVN_API(name, ret_kind, object_kind, arg_kinds...)`, included by the public `catalog.h`. Argument kinds say which register class an argument is in: `VOID BOOL INT32 UINT32 INT64 UINT64 FLOAT ENUM PTR FUNC_PTR OBJ_PTR STRUCT_PTR STRUCT_BY_VALUE`, or `UNKNOWN_SIG`. |
| `nvn_vk_api.h`, `nvn_vk_register.inc`, `nvn_vk_api_unimplemented.cpp` | `src/` (generated) | See [section 2](#2-from-a-guest-call-to-a-vulkan-call). Produced by `tools/gen_nvn_vk_api.py`. |
| `nvn_vk_format_table.inc` | `src/` (generated) | NVN format to `VkFormat` rows (157 formats), produced by `tools/gen_format_table.py` from the `Format` enum of `nvn_types.h`. |

**How to run the generators.** The catalogue generator needs the NVN headers of the `nnheaders` project, which this repository does not contain (see [section 12](#12-credits) and [LEGAL.md](../LEGAL.md)). Both generators take the checkout location with `--nnheaders DIR`; all paths are relative to the repository root and are found from the script's own location (see `tools/README.md`):

```sh
python3 tools/gen_nvn_catalog.py --nnheaders /path/to/nnheaders
python3 tools/gen_nvn_vk_api.py  --nnheaders /path/to/nnheaders
```

`tools/regen-check.sh --nnheaders DIR` regenerates everything that can be regenerated offline into a temporary directory and compares it with the tree.

**Where the signatures come from**, in order of trust (the `sig_source` field of the generator's catalogue), with the counts for the 538 names **[measured for the 535 of `nvn_main.txt`: counted in the catalogue before the JSON was dropped from the tree; the 3 `observed` rows were added afterwards]**:

| Source | Names | Meaning |
|---|---|---|
| `c_inline` | 475 | full C signature with parameter names from `nvn_FuncPtrInline.h` |
| `cpp_typedef` | 21 | C++ typedef in `nvn_Cpp.h` (parameter names lost) |
| `cpp_decl` | 6 | a C++ class method declaration whose definition is commented out in the headers |
| `bootstrap` | 1 | `nvnBootstrapLoader`, the import of the SDK, not an NVN function |
| `unknown` | 32 | in **no** header: the game's NVN is newer than the reconstructed headers (version **53.105**). They are declared `UNKNOWN_SIG`; a few with an obvious meaning (window and event getters, checkpoints) have **inferred** signatures in `OVERRIDES` of `gen_nvn_vk_api.py`, marked `// @note: [INFERENCE]`. |
| `observed` | 3 | the NVX interop names `nvnTextureGetNvRmSurfaceNVX`, `nvnSyncGetNvRmSyncNVX`, `nvnSyncInitializeFromNvRmSyncNVX`: in no header; signatures from static analysis of the real driver (SDK 16.2) and of the media library that calls them |

For `UNKNOWN_SIG` names, the default dispatcher handler logs registers `x0..x7` on the first calls (first 3 calls of each name, then every 1000th) and returns 0. That is how their real argument values were found.

**Credits and licence.** The catalogue is derived from the NVN headers of **nnheaders** (a community reconstruction of the NVN API from public sources). We do not redistribute nnheaders text; what we ship are interface facts generated by our script: function names (which are the strings applications pass to the loader), argument classes, enum names and values, struct sizes, parameter names. nnheaders carries no explicit licence we could find (only `nvn.h` has an MIT notice), so the status of this dependency is called out in the release audit and in [licensing.md](licensing.md). Credit and links: [CREDITS.md](../CREDITS.md).

*Sources: include/nvnvk/nvn_api_table.inc, src/catalog/nvn_types.h (generated headers; the counts by `sig_source` are those of the generator's in-memory catalogue); tools/gen_nvn_catalog.py, gen_nvn_vk_api.py, README.md*

## 2. From a guest call to a Vulkan call

### How the guest gets function pointers

The guest does not link to NVN functions. It imports one loader, `nvnBootstrapLoader`, and uses it to fetch `nvnDeviceGetProcAddress`, then asks for every other NVN function by name. We hook the guest's stub for that import and hand out **thunks**: guest addresses that hold an `svc` instruction. Calling one runs a host function. The details, including the trace mode that records instead of replacing, are in nvn-native: `docs/dev/jit-hooks.md`.

For this page, the facts that matter:

- `nvnBootstrapLoader` and `nvnDeviceGetProcAddress` are **owned by the host**. Their `NvnVk::Api::` definitions exist only as stubs that return 0 (`// @note: n/a`); the host replaces the second one with `NvnVk::SetApiHandler(NvnApi::nvnDeviceGetProcAddress, ...)` so that it hands out its own thunks, and never calls `Call` for the first.
- One thunk exists per **name**. The game resolves about 535 names, so about 535 thunks.
- A name that is not in the catalogue still gets a thunk: one error ("the game resolved '...', which is not in the NVN catalog; calls return 0"), then calls return 0.

### Dispatch

```
guest blr thunk  ->  svc  ->  HostHooks::RunSvc  ->  HandleCall(NameThunk)          (host: video_core/nvn_glue/nvn_native.cpp)
   -> NvnVk::Call(api, ctx, info)                                                   (nvnvk.cpp)
   -> NvnDispatcher slot of `api`                                                   (catalog/nvn_dispatch.cpp)
   -> handler registered from nvn_vk_register.inc (a lambda per function)
   -> NvnVk::Api::nvnFoo(u64 / int / float arguments)                             (api/*.cpp)
   -> result written to x0 (or d0)
```

- `CallContext` (host side: `HostNvnCallContext` over the guest register file) reads the AAPCS64 argument registers: integer-class arguments are numbered by `x` register (`Arg(0)` is `x0`, the object for a method), floats by `d` register (`FArg(0)` is `d0`). `BOOL` is the low byte, `INT32`/`UINT32`/`ENUM` the low 32 bits. **No known NVN function takes more than 8 integer plus 8 float arguments, so there are no stack arguments.** No NVN function returns a struct through `x8`; the two 8-byte handle structs are returned in `x0`. `CallInfo` adds the guest core index, the link register and the live argument registers.
- `NvnDispatcher` holds one function-pointer slot (`ApiHandler`) per API name. Slots start with the default logging handler. Registration is **not synchronised with dispatch**: all handlers are installed (by `Initialize` and `SetApiHandler`) before the guest runs.
- `Call` also does the per-call bookkeeping: bumps per-core sharded counters, opens a watchdog `CallScope` (name, first four arguments, guest link register), feeds the call timeline and the optional artificial delay, and during shutdown returns 0 without touching Vulkan.

### Registration and the generated glue

`RegisterNvnVkHandlers()` in `nvnvk.cpp` includes `nvn_vk_register.inc` inside a function body. The file has one `NvnDispatcher::Register("nvnFoo", [](CallContext& c) { ... })` line per function (533 lines: everything except the two host-owned names) that casts the registers to the typed arguments of `NvnVk::Api::nvnFoo` declared in `nvn_vk_api.h`. All of `NvnVk::Api::*` take plain integers: guest addresses are `uint64_t`.

`gen_nvn_vk_api.py` derives each function's **status from the sources**:

- a definition in `api/nvn_vk_api_stubs.cpp` is a **stub** (documented no-op or constant answer),
- a definition in any other `api/*.cpp` is **implemented**,
- no definition at all gets a **generated loud stub** in `nvn_vk_api_unimplemented.cpp` that calls `ReportNotImplemented("nvnFoo")` and returns 0.

A trailing `// @note: text` comment on a definition line is copied into the generator's status table.

*Sources: src/catalog/nvn_dispatch.{h,cpp}; nvnvk.cpp (Call, RegisterNvnVkHandlers); nvn-native: src/video_core/nvn_glue/nvn_native.cpp (HandleCall, GetOrCreateThunk); src/nvn_vk_register.inc; tools/gen_nvn_vk_api.py*

## 3. The object model

NVN objects are **opaque, fixed-size structs in guest memory**: the game allocates them (on its stack, in arrays, inside its own records) and passes their addresses. The layer keeps its own state in host tables **keyed by the guest address**. It never reads or writes the struct bodies.

```mermaid
flowchart TD
    DEV["Device (one)"] --> Q["Queue"]
    DEV --> CB["CommandBuffer"]
    DEV --> MP["MemoryPool"]
    MP --> BUF["Buffer"]
    MP --> TEX["Texture"]
    MP --> TP["TexturePool"]
    MP --> SP["SamplerPool"]
    MP --> EV["Event (a 32-bit word)"]
    DEV --> SMP["Sampler"]
    DEV --> PRG["Program"]
    DEV --> SYN["Sync"]
    DEV --> WIN["Window"]
    CB -. "records commands that hold shared_ptr to" .-> BUF
    CB -.-> TEX
    CB -.-> PRG
```

### Two storage strategies

| Strategy | Which objects | Table | Lifetime |
|---|---|---|---|
| **Runtime objects**: own Vulkan resources, never copied by the game | Device (`Runtime::device` plus the `Context`), Queue, MemoryPool, Buffer, Texture, Sampler, TexturePool, SamplerPool, Program, Sync, Event, Window, CommandBuffer | `ObjectTable<T>` | created by `nvn*Initialize`, erased by `nvn*Finalize`. Tables hand out `shared_ptr`, so a recorded command, a window or a pool entry keeps an object alive across a concurrent `Finalize`. Vulkan handles are released through `Context::DeferDestroy`, after the timeline value of everything submitted so far, so finalizing right after a submit is safe. |
| **Value objects**: copied freely by the game | all builders, the 8 state objects (blend, color, depth/stencil, multisample, polygon, channel mask, vertex attribute, vertex stream), texture views | `StructTable<T>` | `SetDefaults` creates or resets the entry (a device set by an earlier `SetDevice` survives, like in the real `SetDefaults`); every other function looks it up. Entries are never erased (value structs have no `Finalize`). A lookup without a previous `SetDefaults` means the game copied or hand-built the struct: one error per function, then it is served with defaults. |

The game was checked to never memcpy or hand-build these structs: **0 uses of a value struct without a preceding `SetDefaults` at the same address in 2.2 million recorded calls** (including the first 240 frames of state binds, render-target setting and copies) **[measured: reference trace of the original driver]**. Address-keyed tables are therefore exact for the supported game, and the fallback exists for others.

### Addresses and handles

- **`NVNbufferAddress` equals the Vulkan device address.** `AddressSpace` maps address ranges to pools; every command that takes a raw address resolves through it.
- Pools the GPU never touches (`GPU_NO_ACCESS`, `SHADER_CODE`) get a **synthetic range** starting at `0x4000'0000'0000'0000` (each range rounded up to 64 KiB plus a 64 KiB guard gap), so shader code addresses still resolve to a pool.
- `NVNtextureAddress` = pool base + texture offset.
- **Bindless handles**: `nvnDeviceGetTextureHandle(texId, smpId) = texId | smpId << 20` (the Maxwell TIC/TSC indices as shaders read them from constant buffers; `kHandleSamplerShift = 20`). The texel-fetch, image and separate-texture handles are `texId` only, and the separate-sampler handle is `smpId << 20`. **[inferred]** for everything except the combined handle: no recorded call contradicted it, but the encodings of the others were not confirmed against the real driver. `TexturePool`/`SamplerPool` hold `descriptor id -> (Texture, view params, VkImageView)` and `-> Sampler`.
- **Command handles**: `nvnCommandBufferEndRecording` returns the id of an immutable `CommandList`, kept in a sharded handle table (sharding was added to remove lock contention between guest cores). It lives until the command buffer's next `BeginRecording` or `Finalize`, or `nvnDeviceFinalizeCommandHandle`; destruction is handed to the replay thread (`DrainDeferredFrees`) instead of happening inside the game's `BeginRecording`.

*Sources: src/nvn_vk_runtime.{h,cpp}; src/nvn_vk_struct_table.h; src/nvn_vk_objects.h (kHandleSamplerShift); src/api/nvn_vk_api_device.cpp (handle functions)*

## 4. Memory layout of guest-visible structs

### The "real sizes" problem

The reconstructed NVN 53.105 headers describe struct sizes, and the layer's generated `nvn_types.h` carries them. **The NVN build the supported game links is different**: many structs are *smaller* than the header says, one is *bigger*. The game allocates exactly what its own SDK needs. If the layer wrote the header-sized layout into a game-sized struct, it would overwrite the neighbours. That happened early in development: a texture view was stored as 0x24 bytes inside what is really a 0x10-byte struct kept in 32-byte records of a view cache; the corrupted neighbour made the game abort at start-up after 57 397 hook calls and no presents **[measured: reproduced by temporarily re-enabling the old write]**. The same class of bug had already hit the sampler builder (a 0x50-byte layout over a 0x40-byte stack slot).

The rule that came out of it, enforced in code: **no handler reads or writes the body of an NVN object, state or view, and a builder body only within its measured real extent** (see "Builder state" below) (`Api::G<T>`, plain guest-memory access, is `static_assert`ed to refuse these types). The only guest memory handlers touch are *parameters* passed by pointer (copy regions, colours, counter data, handle and pointer arrays, out values with their documented ABI size).

The table below is `kGuestTypes` in `nvn_vk_real_sizes.h`. `extent` is the highest byte the **real driver** reads or writes through a pointer to that struct, found by a static scan of the real implementation. It is a **lower bound** of the real size: every game allocation is at least that big, none is guaranteed bigger. Header sizes are the reconstructed 53.105 values.

| NVN type | header size | real extent | | NVN type | header size | real extent |
|---|---|---|---|---|---|---|
| `NVNdevice` | 0x3000 | 0x1b60 | | `NVNsamplerPool` | 0x20 | 0x20 |
| `NVNdeviceBuilder` | 0x40 | 0x18 | | `NVNprogram` | 0xc0 | 0x80 |
| `NVNqueue` | 0x2000 | 0x1798 | | `NVNsync` | 0x40 | 0x38 |
| `NVNqueueBuilder` | 0x40 | 0x3c | | `NVNevent` | 0x40 | 0x28 |
| `NVNcommandBuffer` | 0xa0 | 0xa0 | | `NVNeventBuilder` | 0x20 | 0x10 |
| `NVNmemoryPool` | 0x100 | 0x100 | | `NVNwindow` | 0x180 | 0x148 |
| `NVNmemoryPoolBuilder` | 0x40 | 0x40 | | `NVNwindowBuilder` | 0x40 | 0x30 |
| `NVNbuffer` | 0x30 | 0x30 | | `NVNblendState` | 0x8 | 0x8 |
| `NVNbufferBuilder` | 0x40 | 0x28 | | `NVNcolorState` | 0x4 | 0x4 |
| `NVNtexture` | 0xc0 | 0x80 | | `NVNdepthStencilState` | 0x8 | 0x8 |
| `NVNtextureBuilder` | 0x80 | 0x68 | | `NVNmultisampleState` | 0x18 | 0x18 |
| `NVNtextureView` | 0x28 | **0x10** | | `NVNpolygonState` | 0x4 | 0x4 |
| `NVNsampler` | 0x30 | 0x40 (larger) | | `NVNchannelMaskState` | 0x4 | 0x4 |
| `NVNsamplerBuilder` | 0x60 | 0x30 | | `NVNvertexAttribState` | 0x4 | 0x4 |
| `NVNtexturePool` | 0x20 | 0x20 | | `NVNvertexStreamState` | 0x8 | 0x8 |

The extents were measured on two NVN drivers (two SDK versions, among them NVN 16.2.0) and the builder extents are identical in both; object extents differ slightly (`NVNqueue` 0x1780 in 16.2.0). A different SDK may differ **[inferred]**.

### Builder state: side tables or inside the guest builder

Builders are values to the game. A game built on nn::gfx was seen to `memcpy` a configured `NVNtextureBuilder` into a stack temporary, change its size there, copy it again and initialise the texture from the last copy (59 of 2155 texture initialisations in a 136 s trace, among them the 1920x1080 render targets); the same game copies its queue builder. A side table keyed by the guest address cannot follow that: the copy is "unknown" and the texture gets format NONE. The real driver keeps the state in the struct, so a copy just works.

The layer therefore has two modes (`nvn_vk_builder_state.h`):

* **body** (default when the NVN SDK has measured builder extents, `kMeasuredBuilderSdks`): the device, queue, memory pool, buffer, texture and sampler builders keep their complete state *inside* the guest struct, in the layer's own encoding (`nvn_vk_builder_codec.h`: 4-byte header `{u16 0x564B, u8 version, u8 type}` + the fields). Each encoding is `static_assert`ed to fit the type's real extent (texture builder 97 of 0x68 bytes, sampler builder 47 of 0x30, queue builder 49 of 0x3c), so the layer never writes a byte the real driver would not write. `SetDefaults` keeps the device of an earlier `SetDevice` (as the real driver); a builder used without a valid header (hand-built, or never set to defaults) is reported once per function and served with zero values. The host tells the layer the SDK in `Config::nvn_sdk_version` (nvn-native reads `NintendoSDK_NVN-<x_y_z>` from the guest's nnSdk module).
* **sidetable**: the previous behaviour, host copies keyed by the address; used for SDKs without measured extents.

`NVNVK_BUILDER_STATE=sidetable|body|auto` overrides (body on an unmeasured SDK is logged as a warning). Window and event builders (state larger than the real struct), the eight state objects and texture views (4 to 0x18 bytes: no room for a header; never copied by the games seen) always use side tables. In body mode the canary covers the bytes between the encoding and the extent.

**Canary mode** (`NVNVK_CANARY=1`): at creation (`SetDefaults` or `Initialize`) the first `extent` bytes of the guest struct (for a builder in body mode: the bytes after the encoding) are filled with a recognisable pattern; every later NVN call that receives the struct verifies it. A difference is reported once per (type, function) as `CANARY: guest code modified the body of NVNxxx at ... (+a..+b)`: the game poked a field, copied or memset the struct, or is corrupting memory. A summary is logged at shutdown. Costs nothing when off.

### Structs the layer *does* read

These arrive by pointer as parameters and have fixed layouts in `nvn_types.h`:

| Struct | Size | Layout |
|---|---|---|
| `NVNshaderData` | 0x10 | `u64 data` (address of the code in a `SHADER_CODE` pool), `u64 control` (guest pointer to the control section) |
| `NVNshaderDataExt` | 24 (stride) | `data`, `control`, one reserved word (not in `nvn_types.h`: the layout is a code comment in `api/nvn_vk_api_program.cpp`); used by `nvnProgramSetShadersExt` (the layer reads the first 16 bytes of each 24-byte entry) |
| `NVNbufferRange` | 0x10 | `u64 address`, `u64 size` |
| `NVNcounterData` (report) | 0x10 | `u64 counter` (sample count), `u64 timestamp` |
| `NVNrectangle` | 0x10 | `s32 x, y, width, height` |
| `NVNcopyRegion` | 0x18 | `s32 xoffset, yoffset, zoffset, width, height, depth` |
| `NVNpackagedTextureLayout` | 8 | opaque; the game's value carries the log2 tile height and depth in the first word (see [texture-backing.md](texture-backing.md)) |
| separate texture / sampler handle | 8 | one `u64` each |

### Other facts that come from the real driver

- `nvnDeviceGetInteger` answers **retail Switch constants** (`DeviceConstantsNX` in `nvn_types.h`, applied through the generated `nvn_vk_device_info.inc`) and reports API version 53.105. Every query the game made had the same answer as the real driver **[measured: call-sequence diff against a trace of the real driver]**. Unknown queries log a warning and answer 0.
- `nvnQueueBuilderGetQueueMemorySize` is computed by a formula decoded from the real function (command + control + a part that depends on compute memory and device words); for the game's queue it is exact (0x1ca000) and unit-tested, for other sizes the linear terms are exact and the rest follows the decoded slope. Builder flags other than 0 change the real answer by an unknown amount; the layer logs an error once.
- Texture storage sizes, alignments and strides (`nvnTextureBuilderGetStorageSize` and friends) come from `texture_layout.{h,cpp}` and were exact for all 490 texture builders of the game's trace (size 490/490, alignment 104/104 of the ones the game asked for); see [texture-backing.md](texture-backing.md).

*Sources: src/nvn_vk_real_sizes.h; src/nvn_vk_canary.h; src/nvn_vk_struct_table.h; src/catalog/nvn_types.h; src/api/nvn_vk_api_device.cpp (nvnDeviceGetInteger)*

## 5. What is implemented, stubbed, and not implemented

Of the **538** catalogued names **[measured: scan of the sources with the generator's own status rules; the 3 interop rows counted by hand]**:

| Status | Count | What it means |
|---|---|---|
| **Implemented** | 428 | a real definition under `api/` (also counted: the two forwards `nvnTextureFlushTexels` / `nvnTextureInvalidateTexels`, which go to the texture backing the layer installs at device creation; the generator's own table labels those two "not yet", which is the old milestone wording) |
| **Stub** | 87 | `api/nvn_vk_api_stubs.cpp`: nothing to do on Vulkan. Debug labels, markers, checkpoints, memory statistics and callbacks of the guest-visible command/control memory (commands are recorded in host vectors), hardware cache hints (ZCull, tiled cache, sub-pixel precision, conservative raster, color reduction, ...), storage-class ABI hints, GL interop, and the two hook-owned names. `nvnDeviceRegisterFastClear*` return true. Anything that changes rendering results is *not* in this file. |
| **Not implemented** | 23 | generated loud stubs (below) |

The **23 not-implemented functions** (`nvn_vk_api_unimplemented.cpp`) are: `nvnCommandBufferBind{Images,SeparateSamplers,SeparateTextures,StorageBuffers,Textures,UniformBuffers}Deferred`, `nvnCommandBufferDispatchComputeIndirect`, `nvnCommandBufferDrawTexture`, `nvnCommandBufferMultiDrawArraysIndirectCount`, `nvnCommandBufferMultiDrawElementsIndirectCount`, `nvnCommandBufferSetProgramSubroutines`, `nvnCommandBufferSetProvokingVertexMode`, `nvnMemoryPoolMapVirtual`, `nvnMultisampleStateGetSampleLocationsGrid`, `nvnMultisampleStateSetSampleLocations`, `nvnProgramSetSampleShading`, `nvnProgramSetSubroutineLinkage`, `nvnSyncGetNvRmSyncNVX`, `nvnSyncInitializeFromNvRmSyncNVX`, `nvnTextureBuilderGetSparseTileLayout`, `nvnTextureBuilderGetViewOffset`, `nvnTextureGetSparseTileLayout`, `nvnTextureGetViewOffset`. The "Deferred" bind variants, `SetProvokingVertexMode` and `TextureBuilderGetViewOffset` are among the 32 names with no header signature; the two NvRmSync names return false (see [section 9.8](#98-vendor-interop-nvx-media-libraries)).

**What "not implemented" does**: `ReportNotImplemented` logs an **error naming the function once** (then every 100 000th call), bumps a counter that appears in the periodic log line and in the final report, and the generated stub returns 0/false. The call is skipped; **the game keeps running**. The report lists the unimplemented functions in order of first call.

**Implemented functions with unimplemented sub-features.** Several implemented functions fail loudly for particular arguments (`ReportNotImplementedFeature`, same logging):

| Function | Not handled |
|---|---|
| `nvnMemoryPoolInitialize` | `VIRTUAL` pools (need sparse buffer binding); the call fails |
| `nvnTextureInitialize` | `TEXTURE_BUFFER` targets (texel buffer views) |
| draws | `QUADS` and `LINE_LOOP` primitives (skipped); `UNSIGNED_BYTE` indices; indirect, index or vertex buffers in a mirrored or unmapped pool; vertex stream divisor greater than 1 (treated as 1); separate texture/sampler handle binds; tessellation state; advanced blend modes (the alpha test is a fragment shader specialisation, see [shader-translation.md](shader-translation.md#6-specialisation-variants-of-one-shader)) |
| clears | partial colour channel masks and partial stencil masks (they would need a masked draw); clears of non-renderable formats |
| copies | ASTC/BC textures that are stored decoded (as a fallback), unaligned buffer offsets, 3D <-> array copies, scaled or format-converting multisample copies |
| counters | counter types other than `SAMPLES_PASSED`, `TIMESTAMP` and `TIMESTAMP_TOP`: reads as 0 |
| `nvnCommandBufferSetRenderEnableConditional` | when `VK_EXT_conditional_rendering` is unavailable |

The "(the game never ...)" comments next to several of these in the code record that the **supported game** does not use them; they are gaps for other titles, not known bugs for this one. Which functions the game really uses was counted on its first scenes (title, loading, station, open district) **[measured, limited to those scenes]**; features outside what was exercised are *implemented from derivation and unexercised*, such as the `NEAR_IS_MINUS_W` depth mode (the `LOWER_LEFT` window origin is exercised by a second game since 2026-10-17).

*Sources: src/nvn_vk_api_unimplemented.cpp; src/api/nvn_vk_api_stubs.cpp; src/nvn_vk_log.cpp; grep of ReportNotImplementedFeature in nvn_vk_draw.cpp, nvn_vk_executor.cpp, nvn_vk_memory_pool.cpp, nvn_vk_texture.cpp*

## 6. Vulkan requirements

**This is the authoritative list; the user documentation links here.** Everything below was read from `nvn_vk_context.cpp`, `program/shader_host.cpp` and `program/program_device.cpp`. The sections are: what is needed to start, what the shader backend needs on top, and what is optional.

### 6.1 What is needed to create a device (otherwise: no layer)

| Requirement | Where it is checked | What happens if it is missing |
|---|---|---|
| Vulkan **instance** version >= 1.3 | `CreateInstance` | Error `Vulkan instance version <a>.<b> < 1.3`; context creation fails, `nvnDeviceInitialize` returns false |
| `vkCreateInstance` succeeds with the window system's instance extensions | `CreateInstance` | Error `vkCreateInstance failed: <VkResult>` (for example `VK_ERROR_EXTENSION_NOT_PRESENT`), context creation fails |
| A physical device with API version >= 1.3 **and** the features `dynamicRendering`, `synchronization2`, `maintenance4` (Vulkan 1.3 feature struct) and `timelineSemaphore`, `bufferDeviceAddress` (Vulkan 1.2 feature struct) | `PickPhysicalDevice`, `RequiredFeaturesPresent` | The device is **skipped** with an info line (`skipping device N <name>: Vulkan x.y < 1.3` or `...: required features missing`). If no device remains: Error `no Vulkan 1.3 device with dynamic rendering / sync2 / timeline / BDA found`, context creation fails |
| A queue family with both graphics and compute | `CreateDevice` | Error `no graphics+compute queue family`, context creation fails |
| `vkCreateDevice` succeeds (this includes `VK_KHR_swapchain` whenever the window system gave surface extensions) | `CreateDevice` | Error `vkCreateDevice failed: <VkResult>`; a device that lacks `VK_KHR_swapchain` ends here with `VK_ERROR_EXTENSION_NOT_PRESENT` |
| `vmaCreateAllocator` succeeds | `CreateDevice` | Error `vmaCreateAllocator failed` |

When context creation fails, the guest sees `nvnDeviceInitialize` return false. What the game does then is its own business (it most likely aborts); there is no "friendly dialog" inside the layer. A launcher can and should check the same conditions up front (`za --doctor`, `za --list-gpus`, see the user docs).

**Instance extensions** come from the embedder, per window system: X11 `VK_KHR_surface` + `VK_KHR_xlib_surface`, XCB `VK_KHR_surface` + `VK_KHR_xcb_surface`, Wayland `VK_KHR_surface` + `VK_KHR_wayland_surface` (Windows, Android and Cocoa have analogous entries in the code, but only Linux is built or tested). A headless window type gives no surface extensions; then there is no swapchain and `nvnWindowInitialize` fails with `no VkSurfaceKHR for native window 0x...`.

**Features that are turned on.** The layer queries the physical device's features and enables **every core 1.0, 1.1, 1.2 and 1.3 feature the device reports**, except that `robustBufferAccess` is forced **off**. (That includes `bufferDeviceAddress`, `scalarBlockLayout`, descriptor indexing, 8/16-bit storage, `drawIndirectCount`, `shaderDemoteToHelperInvocation`.) Extension feature structs are chained only for extensions the device lists.

### 6.2 What the shader backend needs on top (otherwise: no rendering)

The program backend (SASS to SPIR-V to shader objects or pipelines, see [shader-translation.md](shader-translation.md)) is created
lazily at the first `nvnProgramSetShaders[Ext]` (or draw). It comes in two forms, chosen when the device is created
(`caps.program_pipelines`, printed as `program=shader objects` or `program=pipelines (GPL|monolithic)` in the "device ready" line):

- **shader objects** (default whenever the device has `VK_EXT_shader_object`): every fixed-function state is dynamic, one
  `VkShaderEXT` per stage;
- **pipelines** (the device lacks `VK_EXT_shader_object`, as every Android driver does, or `NVNVK_PIPELINE_BACKEND=1`): see
  [section 6.5](#65-pipeline-backend).

Device extensions it needs, with the feature bit where the code checks one:

| Extension | Feature bit checked | Shader objects | Pipelines |
|---|---|---|---|
| `VK_EXT_descriptor_buffer` | `descriptorBuffer` | required | required |
| `VK_EXT_shader_object` | `shaderObject` | required | not used |
| `VK_EXT_vertex_input_dynamic_state` | `vertexInputDynamicState` | required | optional: without it the vertex input description is part of the pipeline key |
| `VK_EXT_extended_dynamic_state3` | shader objects: none checked here (extension must be listed). Individual `extendedDynamicState3*` feature bits are queried only for the optional commands `AlphaToOneEnable`, `DepthClipEnable`, `TessellationDomainOrigin`; the other EDS3 commands the backend always uses (`PolygonMode`, `RasterizationSamples`, `SampleMask`, `AlphaToCoverageEnable`, `LogicOpEnable`, `DepthClampEnable`, `ColorBlendEnable`, `ColorBlendEquation`, `ColorWriteMask`) are only checked for a resolvable entry point **[inferred from the code; all four extensions are present on the tested NVIDIA driver]**. Pipelines: every `extendedDynamicState3*` bit is checked one by one | required | optional, per state: a state without its bit is part of the pipeline key |
| `VK_EXT_graphics_pipeline_library` + `VK_KHR_pipeline_library` | `graphicsPipelineLibrary` | not enabled | optional: without it every pipeline is monolithic |

Further hard requirements of the backend (`ProgramDevice::Init`):

- every function pointer it needs must resolve, otherwise Error `program backend: <function> is not available on the device` (the list covers descriptor buffers and, for shader objects, shader objects, vertex input and the EDS3 commands above);
- `maxBoundDescriptorSets >= 5` (one descriptor set per graphics stage), otherwise Error `program backend: maxBoundDescriptorSets <n> < 5`;
- creation of the universal set layout, the pipeline layout, the descriptor ring and two small scratch buffers must succeed.

**If a required extension is missing**, the device is still created, but the backend is not, and the log says one of:

```
program backend: the device lacks VK_EXT_descriptor_buffer (needed by both the shader-object and the pipeline backend)
program backend: the device lacks VK_EXT_shader_object (0) / VK_EXT_vertex_input_dynamic_state (1) / VK_EXT_extended_dynamic_state3 (1) and NVNVK_PIPELINE_BACKEND=0 forbids the pipeline backend
```

From then on `nvnProgramSetShaders` and `nvnProgramSetShadersExt` return **false** (and the draw path finds no program device). In an early test of this project, a false return from `nvnProgramSetShaders` made the game abort **[measured, earlier build]**. So the effective behaviour is: a clear error line in the log, no rendering, most likely a game abort. A device without descriptor buffers has no fallback yet (classic descriptor sets are a later plan item, `docs/android/ayn-thor-plan.md` D2b in the game repository).

### 6.3 Optional extensions and features (what happens without them)

Enabled whenever the device lists them (and the feature bit named, where there is one). `caps` is the layer's `DeviceCaps` structure.

| Extension / feature | Condition for `caps` | Used for | If missing |
|---|---|---|---|
| `VK_EXT_external_memory_host` | listed | importing the guest's memory pool memory straight into a `VkBuffer`: zero copy, always coherent | pools become **mirrored** (device-local buffer plus a host staging copy re-uploaded on use): correct but slower. A pool is also mirrored if its host pointer or size is not a multiple of `minImportedHostPointerAlignment` (4096 on the tested device) or if import fails (warning `host pointer import failed for pool ..., falling back to a mirrored pool`). Whether the game runs well on mirrored pools was **not tested** **[unverified]**, and some draw features fail loudly for mirrored pools (indirect/index/vertex buffers). On Android, pools inside the host's AHardwareBuffer blocks are imported through `VK_ANDROID_external_memory_android_hardware_buffer` instead ([9.6](#96-memory-pools)). |
| `VK_EXT_transform_feedback` | listed **and** `transformFeedback` | the game's stream-out passes (`nvnCommandBuffer*TransformFeedback`) | the translator is told there is no XFB; a program with a stream-out layout **fails translation loudly** and its draws are skipped; pools lack the XFB usage bits. Picture impact for the game: **[unverified]** (the stream-out output feeds skinned characters in the game's scenes, so expect missing geometry). |
| `VK_EXT_custom_border_color` | listed **and** `customBorderColors` **and** `customBorderColorWithoutFormat` | sampler border colours that are not one of Vulkan's three standard colours | the border colour is approximated by the nearest standard colour (transparent black, opaque black or opaque white); one error `sampler border colour is not one of the 3 standard colours and VK_EXT_custom_border_color is unavailable: approximated by the nearest standard colour` |
| `VK_EXT_conditional_rendering` | listed **and** `conditionalRendering` | `nvnCommandBufferSetRenderEnableConditional` (occlusion culling from counters) | the call is reported as not implemented (`VK_EXT_conditional_rendering is unavailable`). What the draws do next was not verified **[unverified]**. Pools lack the conditional-rendering usage bit. |
| `VK_KHR_workgroup_memory_explicit_layout` | listed **and** `workgroupMemoryExplicitLayout` | compute shaders that declare shared memory with explicit layout; also its 8-bit and 16-bit access bits | the translator profile says unsupported; compute shaders that need it may fail to translate **[unverified]** |
| `VK_EXT_extended_dynamic_state2` | listed | `vkCmdSetLogicOpEXT`, `vkCmdSetPatchControlPointsEXT` | shader objects: **not checked individually.** The backend resolves these two entry points unconditionally and calls them when the pointer is non-null. A device with shader objects but without EDS2 would be used illegally **[inferred risk; no such device known]**. Pipelines: the logic op is dynamic only with `extendedDynamicState2LogicOp`, otherwise part of the pipeline key |
| `VK_EXT_depth_clip_enable` | listed (`caps.depth_clip_enable` also needs `depthClipEnable`) | `vkCmdSetDepthClipEnableEXT` (needs `extendedDynamicState3DepthClipEnable`); pipelines without that bit put the depth-clip state into the key (`VkPipelineRasterizationDepthClipStateCreateInfoEXT`) | the depth-clip state is simply not set (clipping follows `depthClampEnable`) |
| `VK_KHR_maintenance5` | listed | some 16-bit packed and `A8` formats outside Vulkan 1.4 | nothing is checked; formats are resolved by format-feature queries (`ResolveFormat`), unsupported ones fail at texture creation |
| `VK_EXT_robustness2` | `robustBufferAccess2` (plus core `robustBufferAccess`, which it requires), unless `NVNVK_ROBUSTNESS2=0` | out-of-range buffer reads return 0 like Maxwell, so uniform buffers are bound with their exact NVN size (rounded up to 16 bytes, the robust-access alignment of the tested driver). Measured on the reference machine: GPU and CPU time per frame unchanged, district pixels within the run-to-run noise | uniform buffers are bound with the shader's declared size (reads past the NVN size see the neighbouring memory); log line `robustBufferAccess2 NOT available` |
| `VK_EXT_present_timing`, `VK_KHR_present_id2`, `VK_KHR_calibrated_timestamps` | only when display feedback is wanted (`NVNVK_TELEMETRY`, `NVNVK_PRESENT_TIMING`, `NVNVK_PACING_TEST`, or `NVNVK_PACING=timed\|quantised`) **and** all three listed **and** the features `presentTiming`, `presentAtAbsoluteTime`, `presentId2` **and** a window system | display-time feedback and the `timed` pacing policy | warning `presentation telemetry / timing requested: the device lacks VK_EXT_present_timing / VK_KHR_present_id2 / VK_KHR_calibrated_timestamps; no display times from present timing` (plus a note if present wait is available); the pacing policy falls back, see [pacing.md](pacing.md) |
| `VK_KHR_present_wait2` | same condition, with `presentWait2` and `presentId2` | display feedback by present wait | as above |
| instance `VK_KHR_get_surface_capabilities2` | display feedback wanted **and** `VK_KHR_surface` enabled | surface queries of the two features above | feedback unavailable |
| instance layer `VK_LAYER_KHRONOS_validation` (+ `VK_EXT_debug_utils`) | `NVNVK_VALIDATION=1` | validation | warning `validation requested but VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH?)` |
| `textureCompressionASTC_LDR` | physical-device feature | native ASTC textures | ASTC is **decoded on the GPU** by a compute shader into RGBA8 (sRGB sampled as RGBA8 sRGB); HDR ASTC endpoints are not decoded and give the ASTC error colour (magenta). See [texture-backing.md](texture-backing.md). |
| `textureCompressionBC` | physical-device feature | native BC textures | **no BC fallback decoder exists** (`kBcEmulationImplemented = false`): BC textures fail at creation on a device without BC. All known GPUs have it. |
| descriptor indexing set (`descriptorIndexing`, `runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, `shaderSampledImageArrayNonUniformIndexing`) | physical-device feature | recorded as `caps.descriptor_indexing` and printed in the "device ready" line | no code path depends on it today |

The "device ready" log line prints the outcome: `device ready: <name> | ext_host=<0/1> (align <n>) shader_object=<0/1> program=<shader objects|pipelines (GPL)|pipelines (monolithic)> eds3=<0/1> xfb=<0/1> border=<0/1> bindless=<0/1> astc=<0/1> bc=<0/1> | transfer queue ...`. If a bug report says nothing else, ask for that line.

**Queues.** One graphics-plus-compute queue serves every NVN queue (NVN queues are logical and every submission is serialised). A transfer queue (a dedicated family if present, else a second queue of the graphics family when there is one) is created but **not used**: all copies go through the graphics queue because images use exclusive ownership.

### 6.4 What we know about drivers

- **NVIDIA proprietary 595.x**: the tested configuration; everything above is available.
- **AMD (Mesa RADV)**: the extension *names* are advertised on the tested machine's integrated GPU, but **the game was only run there once on an early build**, where the present path worked and the game did not render (black, thousands of not-implemented calls). Treat AMD as **[unverified]**.
- **llvmpipe** (software): selectable only as a last resort (score 0), far too slow.
- Intel and older GPUs: **[unverified]**.

### 6.5 Pipeline backend

Android drivers (Qualcomm's own and Mesa Turnip) have no `VK_EXT_shader_object`, so the program backend can also bind
`VkPipeline`s (`src/program/pipeline_cache.{h,cpp}`). It is chosen automatically when the device lacks shader objects;
`NVNVK_PIPELINE_BACKEND=1` forces it on a desktop GPU (development and A/B checks), `=0` forbids it.

- **Stages** become `VkShaderModule`s instead of `VkShaderEXT`s. The disk cache stores the SPIR-V (its records live under a host
  key of their own) and a stage's id is a hash of its SPIR-V, so a program the game destroys and creates again finds its pipelines.
- **Descriptors are unchanged**: descriptor buffers, the universal pipeline layout, `VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT`.
  A device without descriptor buffers is not supported yet.
- **Pipeline key** = the five stage ids + the attachment formats (and count) + the state the device cannot set dynamically.
  Vulkan 1.3 core dynamic state is always dynamic; each extended-dynamic-state-3 state, the EDS2 logic op and the vertex input
  are dynamic when the device has the feature and folded into the key otherwise (`NVNVK_PIPELINE_DYNAMIC=stock` / `core`
  imitate drivers without EDS3 / without anything beyond 1.3 on a desktop GPU). The topology class (point / line / triangle /
  patch) is always in the key. All pipelines declare the same dynamic state list, so dynamic state survives pipeline binds.
- **Creation**: with `VK_EXT_graphics_pipeline_library` four libraries (vertex input, pre-rasterization shaders, fragment shader,
  fragment output), each cached under the part of the key it depends on, plus a fast link per key (no link-time optimisation);
  without it (or `NVNVK_PIPELINE_GPL=0`) one monolithic pipeline per key. Pipelines are built on the recording thread at the
  first draw that needs them (a hitch on first use); compute programs get one compute pipeline each.
- **`VkPipelineCache`**: one for every creation, loaded from `<cache dir>/pipelines/<vendor>-<device>-<driver>-<pipelineCacheUUID>.bin`
  (own header with a 128-bit checksum; a bad file is ignored) and written by the `NvnPipeIO` background thread every 30 s while
  new pipelines appear (Android kills apps without an exit) and at shutdown. `NVNVK_PIPELINE_CACHE=0` keeps it in memory.
- **Statistics** (end-of-run report and log): `pipeline backend: <n> graphics pipelines (linked|monolithic), <n> libraries, <n>
  compute; ... served by the pipeline cache; creation <ms> total, max <ms>, <n> over 4 ms, <n> over 16 ms; cache file ...`.

**Measured on the reference machine** (RTX 4060, `NVNVK_PIPELINE_BACKEND=1`, GPL, validation layer on, first 150 s of a boot
from launch) **[measured, n = 1 each]**: cold (empty caches) 53 graphics pipelines, 91 libraries, creation 1027 ms in total,
longest 76.8 ms, 51 creations over 4 ms and 21 over 16 ms; warm (pipeline cache file of 2.7 MB loaded) 53 pipelines, 88
libraries, 73 to 76 creations served by the cache, 10.9 to 76.9 ms in total, longest 0.7 to 39.8 ms, at most 3 over 4 ms.
Validation: 0 errors; 10 warnings (`vkCmdDraw(): Inside the fragment shader, it writes to output Location 0 but there is no
VkRenderingInfo::pColorAttachments[0]`, the layer's report limit), which the shader-object backend does not get because the
layer checks shader-object draws differently.

**Declared vertex inputs.** A vertex shader's SPIR-V can declare input locations the translator's interface does not list as
loaded; a pipeline with dynamic vertex input needs an attribute for every declared one (`VUID-vkCmdDraw-Input-07939`). The pipeline
backend reads the declared locations from the SPIR-V (`StageCode::vertex_inputs`) and binds the zero dummy attribute to the extra
ones. The shader-object path is unchanged.

**Open [measured]**: pixel equivalence with the shader-object backend is not shown. On the test rig (Xvfb, a profile without
save data, no input) every dumped frame of both backends (`NVNVK_FRAME_DUMP`, frames 100 to 3600) is uniformly black. The images
of the two backends are identical, but that proves nothing. Not run on an Android device yet.

*Sources: src/nvn_vk_context.cpp (CreateInstance, PickPhysicalDevice, FeatureChain, CreateDevice); src/program/shader_host.cpp (MakeShaderHostInfo); src/program/program_device.cpp (Init, Load); src/nvn_vk_memory_pool.cpp; src/nvn_vk_texture.cpp; src/texture/{sampler_map,tex_format}.cpp; src/nvn_vk_draw.cpp; src/window_surface.cpp (WsiInstanceExtensions)*

## 7. Device selection

`Context::PickPhysicalDevice` lists the devices in **Eden's own GPU order**: by name descending, discrete GPUs first, NVIDIA before AMD before Intel before the rest, Microsoft's Dozen last. The index in Eden's setting `Renderer.vulkan_device` (and the launcher's `video.device`) therefore means the same device for Eden and for the layer; the host passes it as `Config::preferred_device_index`. (The function that implements the order is named after the earlier prototype it was copied from.)

Each device that passes the checks of [section 6.1](#61-what-is-needed-to-create-a-device-otherwise-no-layer) gets a score; the highest score wins:

| Score component | Points |
|---|---|
| base | 1 |
| discrete GPU | +1000 |
| CPU (software) device | score forced to 0 |
| NVIDIA **and** discrete | +500 |
| device name contains the requested name (case-insensitive) | +100 000 |
| device has the requested index | +200 000 |

The request comes from `Config::preferred_device_index` / `preferred_device_name` (the nvn-native host fills the index from Eden's `vulkan_device` setting) and can be overridden by **`NVNVK_DEVICE=<index|name substring>`** (all digits means an index, anything else a name). If the requested index cannot be used, the layer warns `requested Vulkan device index N is not usable (missing/too old/features); using M instead` and carries on with the best-scoring device. Every candidate is logged with its score (`candidate device N <name> (score S)`), followed by `using device N: <name> (vendor ..., Vulkan x.y.z)`.

**Hybrid graphics.** At `nvnWindowInitialize` the layer checks that the graphics queue family can present to the surface. If it cannot (a display driven by another GPU), it logs an error that names the way out (`NVNVK_DEVICE`, or the vulkan_device setting) and fails the window. On the tested hybrid laptop (NVIDIA renders, AMD drives the panel) the NVIDIA WSI presents across devices itself, so the check passes **[measured]**. A true PRIME topology that triggers the error is **[unverified]**.

Eden's own renderer also creates a Vulkan device (without a window) while the layer owns presentation. Its requirements are Eden's own, and whether they are stricter than the list above is **[unverified]**.

*Sources: src/nvn_vk_context.cpp (device sort, PickPhysicalDevice); include/nvnvk/config.h; nvn-native: src/video_core/nvn_glue/nvn_native.cpp (MakeConfig); src/nvn_vk_window.cpp (nvnWindowInitialize surface-support check)*

## 8. How problems are reported

| Mechanism | What it tells you | How to see it |
|---|---|---|
| **Log sink** | Every layer message goes to `Host::Log(level, line)` (levels trace/debug/info/warning/error, any thread); the nvn-native host writes it to Eden's log under the `Render_Vulkan` category, prefixed `nvn_vk:`. Error lines are **rate limited to 20 per second** over all categories (the rest are only counted), because a flood of identical errors on the replay thread would cost more than the draws. | the host's log; the report file |
| **Not-implemented counter** | functions and sub-features that were hit, in order of first call, with counts | periodic log line (`... N not-implemented calls (M new)`), final report |
| **Problems log** (`nvn_vk_problems`) | resource problems of draws and dispatches as small records, de-duplicated by (program, stage, kind, binding): a uniform buffer bound smaller than the shader declares, a uniform buffer with nothing bound, a texture slot with a handle that names no live texture, a texture whose dimensionality differs from what the shader samples, a storage buffer or image with nothing bound, a full descriptor ring. Kinds that cannot change the picture (a buffer smaller than the declared 64 KiB, a statically provable over-read, a zero handle) are counters only; the others log once per key at error level. | log, report file "feature usage" section |
| **Stall watchdog** (`nvn_vk_watchdog`) | On by default. A thread watches the present counter; when no frame was presented for the threshold (default 8 s; at least 90 s before the first present, for boot and shader warm-up) it writes **one** full diagnosis per stall episode to the log and to `<dir>/watchdog_<pid>_<n>.txt`: the last 64 NVN calls of every guest core (name, first four arguments, guest link register, age, still-running flag), the backend's blocking waits, every host thread's name, kernel state and backtrace, every guest thread through a provider the emulator registers, and Vulkan state (timeline value against the expected one, pending submits, deferred destruction, swapchain, descriptor ring, shader manager, texture backing, write tracker). Also triggered by a trigger file and by a guest `nn::diag::detail::Abort`. Hot-path cost: two relaxed stores and one clock read per NVN call. | `NVNVK_WATCHDOG=0` off, `=<seconds>` threshold, `NVNVK_WATCHDOG_DIR`, `NVNVK_WATCHDOG_TRIGGER=<file>`, `NVNVK_WATCHDOG_GDB=1`; see also [pacing.md](pacing.md#11-the-watchdog) |
| **Guest abort hook** | not part of the library: a host that can hook the SDK's abort function (nvn-native does, at a site its game profile verifies, in Observe mode) logs the `nn::Result` (module and description) and calls `NvnVk::WriteReports` and `NvnVk::DumpDiagnosis` | log (`nn::diag::detail::Abort(...)`) |
| **Canary** | game code modified the body of an NVN struct ([section 4](#4-memory-layout-of-guest-visible-structs)) | `NVNVK_CANARY=1` |
| **Resource summary** | one line every 30 s: process memory, file descriptors, threads, Vulkan memory, object table sizes with create/destroy counts, queues, ring wraps, shader manager and texture backing sizes. Meant for leak and growth tracking. | log line `NVN native: resources: ...` |
| **Report and summary files** | a periodic report (draw, pass and barrier counts, per-frame replay/submit/GPU times, pass-end reasons, texture backing and shader manager statistics) and a run summary kept in the cache directory (`last_run_summary.txt`, the previous run is rotated to `previous_run_summary.txt`) | `NVNVK_NATIVE_REPORT=<file>`, `NVNVK_SUMMARY=0` to disable the summary |
| **Validation layer** | with `NVNVK_VALIDATION=1` and the Khronos layer installed, warnings and errors are counted and logged | `NVNVK_VALIDATION=1` (+ `VK_LAYER_PATH`) |

Validation status of the shipped code **[measured]**: the standard Khronos validation layer and its synchronization validation reported **0 errors and 0 warnings** over about 100-second runs of the open district in the final integrated build (short runs; not a soak). The texture content audit (`NVNVK_TEX_AUDIT=1`) found 0 stale textures in 87 400 checks, and the descriptor-set memo self-check (`NVNVK_DESC_VERIFY=1`) 0 mismatches in 1.4 million checks. How to run these is in [testing.md](testing.md).

*Sources: src/nvn_vk_log.{h,cpp}; src/nvn_vk_problems.h; src/nvn_vk_watchdog.{h,cpp}; src/nvn_vk_canary.h; nvnvk.cpp (StatsLoop, WriteReports, summary files); nvn-native: src/video_core/nvn_glue/nvn_native.cpp (abort hook)*

## 9. NVN semantics worth knowing

These notes explain *how NVN concepts map onto Vulkan* in this layer. They are the things you need before changing the executor.

### 9.1 Command buffer model

- `nvnCommandBuffer*` calls **append to a per-command-buffer `std::vector<Command>`** on the calling guest thread; there is no Vulkan work and no global lock besides shared locks on the object tables. `Command` is a `std::variant` of 28 high-level command kinds (render targets, clears, copies, barriers, syncs and events, state, draw, dispatch, counters, calls, transform feedback). Commands hold `shared_ptr`s to the host objects they use.
- The guest's own command and control memory is **not used**: `AddCommandMemory`, the memory callbacks and the `Get*MemoryFree/Size/Used` functions are stubs, and the free-memory getters report a huge value so the game never believes it ran out.
- A recording is **single-threaded per command buffer** (an NVN rule); different command buffers record concurrently on different guest threads.
- `EndRecording` returns a handle for an immutable `CommandList`. `CallCommands` / `CopyCommands` embed the callee list.
- The recorded commands are **replayed** when the game calls `nvnQueueSubmitCommands`: one `SubmitSession` (which owns `Context::submit_mutex`) and one `Executor` replay all lists onto one `VkCommandBuffer`, then one `vkQueueSubmit2` signals the context timeline. With async submit on (`NVNVK_ASYNC_SUBMIT=1`, set by the launcher; the code default is off) the replay runs on a dedicated FIFO thread, `NvnSubmit`; see [architecture.md](architecture.md).
- GPU state (render targets, viewports, programs per stage, pools, bindings, blend and depth state, vertex state, ...) **persists across submissions**, like the real GPU, in the `DrawDevice`; an `Executor` works on a copy and stores it back in `Finish()`. State objects are snapshotted from the host tables at `Bind*State`.

### 9.2 Queue, sync and fence mapping

| NVN | Vulkan side |
|---|---|
| Queue | logical; all share the one `VkQueue`; submission is immediate (`nvnQueueFlush` is a no-op) |
| `nvnQueueSubmitCommands` | one `vkQueueSubmit2` that signals the next value of one monotonically increasing **timeline semaphore** |
| `Sync` | a point on that timeline (`kUnfenced` until fenced) |
| `nvnQueueFenceSync` | fences with the last submitted value; with async submit it is queued **behind** the pending replays, and the sync carries a "pending fence" count so guest waits never see a stale value |
| `nvnCommandBufferFenceSync` | fenced with the timeline value of the submission that contains it (may complete slightly later than the exact command, never earlier) |
| `nvnSyncWait` | CPU wait on the timeline; results `ALREADY_SIGNALED` / `CONDITION_SATISFIED` / `TIMEOUT_EXPIRED` / `FAILED`. In the reference trace, 6843 of 6846 waits were already signalled. Timeout 0 polls, `~0` waits forever. From a guest thread a wait longer than a short host-side slice continues as kernel sleeps of that thread when the host supports it ([section 9.9](#99-blocking-waits-and-the-guest-scheduler)). |
| `nvnQueueWaitSync` | does not touch the GPU (one queue plus a global barrier at every batch start order everything); blocks the calling thread until the sync has been fenced |
| `nvnQueueFinish` | drains the replay queue, waits for the last submitted value, collects garbage, reads back mirrored pools |
| `Event` | a 32-bit word in a CPU-visible pool. A CPU `nvnEventSignal` writes it immediately; a `SignalEvent` in a command buffer runs on the context's **host-op worker thread** once the GPU finished that submission. |
| `WaitEvent` / `WaitSync` on something not yet signalled | the replay **cuts**: the work so far is submitted, the submit lock is released, the submitting thread blocks until the condition holds, then recording continues in a fresh `VkCommandBuffer` while other threads keep submitting |

Consequence: a GPU-side wait becomes a wait on the submitting CPU thread. A wait whose signal only comes from a *later submit by the same thread* would deadlock (it would hang the real GPU queue too).

### 9.3 Render passes: dynamic rendering

No `VkRenderPass` or framebuffer objects exist. Rendering uses **dynamic rendering**:

- A pass begins lazily at the first clear or draw, and ends before transfers, barriers or render-target changes.
- **Identical `SetRenderTargets` calls keep the pass** (the game sets them again in every small command buffer).
- When a pass begins, every texture an earlier pass left as an attachment and that this pass samples moves to `SHADER_READ_ONLY` in a single barrier, so draws that sample earlier outputs do not break passes.
- A pass is only broken by a barrier when a draw wrote storage (`shader_writes_pending_`).
- Pass counts are dictated mostly by the game's render-target switching (57 of 124 pass ends per frame in an early station scene were `SetRenderTargets`).

Conventions: window coordinates (viewports, scissors) are memory rows in both window origin modes; the modes differ in where NDC +y lands, as with GL's `glClipControl`. `UPPER_LEFT` puts NDC +1 at row 0: flipped Vulkan viewport (y+h, -h), front face as NVN's (verified on the title screen of a game using `UPPER_LEFT`). `LOWER_LEFT`, the NVN default, puts NDC -1 at row 0: unflipped viewport (y, h), inverted front face, and row 0 is the bottom of the display, so the present blit flips (verified on a game using the default: before, every offscreen pass sampled with texture coordinates came out mirrored); depth mode `NEAR_IS_ZERO` is Vulkan [0,1]; depth clamp = `depthClamp` with clipping disabled; polygon offset (units, factor, clamp) is gated by the polygon-offset enable of the current polygon mode; blend is per render target from `BlendState::target`; blend is disabled for non-blendable formats; logic op goes through EDS3; the **colour write mask is the channel mask AND the fragment shader's written outputs** (the hardware only writes the targets the shader header declares); stencil is per face. `LOWER_LEFT` and `NEAR_IS_MINUS_W` are implemented from derivation and **unexercised by the game**.

### 9.4 Barriers: hazard-driven logic

The first version emitted `ALL_COMMANDS -> ALL_COMMANDS` memory barriers everywhere. The current logic tracks the **kind of pending write** behind a barrier and only emits what that kind needs (the pure decision functions are in `nvn_vk_barrier_logic.h` and unit-tested without Vulkan):

| Pending write kind | At the next pass start |
|---|---|
| `Attach`: render-pass attachment writes only | **no memory barrier**, unless this pass attaches a texture that was rendered to since the last barrier (then an attachment-to-attachment barrier in the same `vkCmdPipelineBarrier2` as the layout transitions) |
| `Counter`: deferred report copies into guest buffers | treated like `Attach` for pass starts; report copies themselves need a barrier only against pending full writes, a conditional draw that read a counter (write-after-read), or an overlapping earlier copy (write-after-write, 8-byte ranges) |
| `Full`: everything else (transfers, clears, buffer updates, compute, storage writes, transform feedback captures and counter copies, unknown history of a new executor or command buffer) | the old global `ALL_COMMANDS` dependency |

Layout transitions use per-layout stage masks (attachment stages, shader stages, transfer stages; `ALL_COMMANDS` only for `GENERAL`/`UNDEFINED`). A new `VkCommandBuffer` always starts with `Full` pending. `NVNVK_FULL_BARRIERS=1` restores the old behaviour everywhere.

Measured effect in the open-district benchmark, per frame, old to new **[measured, with limits]**: render passes 160 to 86, `vkCmdPipelineBarrier2` calls 305 to 141, `ALL_COMMANDS` barriers 255 to 32, pass ends caused by counters 77 to 1, GPU time 7.6 to 6.7 ms idle and 7.5 to 6.1 ms walking. The frame rate gain was **not proven** (2 runs of the new build against 5 of the old, run-to-run spread 44-57 fps). Synchronization validation over about 110 s in 3 runs reported 0 hazards except 3 `WRITE_AFTER_PRESENT` caused by the benchmark-only "no present" switch. Passes with transform feedback, storage writes, compute or transfers keep the full barrier (about 32 per frame).

### 9.5 In-pass counters and occlusion queries

NVN counters (`ResetCounter`, `ReportCounter`) become Vulkan queries **inside the render pass**, without breaking it:

- `Reset` records no Vulkan command. The first draw of a pass inside a counting interval does a lazy `vkCmdBeginQuery`, so intervals without draws cost nothing and read 0.
- `ReportCounter(SAMPLES_PASSED)` ends the query and writes a timestamp (`vkCmdWriteTimestamp2`) inside the pass, and queues the copy into the game's 16-byte report (`u64 count`, `u64 timestamp`). The queued `vkCmdCopyQueryPoolResults` are emitted right after the pass ends, in report order, before the next pass.
- **Exactness**: an interval with draws in **one** pass is exact. An interval with draws in **two or more** passes cannot be summed (a query cannot span passes; there is no GPU-side add), so the report reads **0x7fffffff, "visible"**: it never culls. That affected about 1 of 76-80 reports per frame in the open district **[measured]**. No draw since the reset reads 0. An armed counting interval survives a streaming flush into a new `VkCommandBuffer`.
- `TIMESTAMP` and `TIMESTAMP_TOP` report **real device timestamps** (not scaled).
- Consumers: CPU reads after the fence; conditional rendering (`VK_EXT_conditional_rendering`) in later draws ends the open pass first and the next pass starts behind a full barrier.
- Limits: 512 occlusion query segments and 64 counter resets per command buffer (beyond that counters stop, with an error). `NVNVK_INPASS_QUERIES=0` restores the old path (a pass end, a full barrier and a waiting copy per reset or report).

### 9.6 Memory pools

NVN pools are CPU storage supplied by the guest (`MemoryPoolBuilderSetStorage(void*, size)`). The game assumes unified memory: the CPU writes through the pointer, the GPU reads and writes through the buffer address, there is no copy API.

| Pool flags | Kind | Vulkan | CPU access |
|---|---|---|---|
| `GPU_NO_ACCESS` or `SHADER_CODE` | guest-only | no buffer, synthetic address range | guest memory directly |
| anything with a host pointer (including `CPU_NO_ACCESS`, see below) | **imported** (default) | the guest range imported with `VK_EXT_external_memory_host` into a `VkBuffer`; without that extension (Android, Adreno), a `VkBuffer` bound inside the host's AHardwareBuffer block that holds the range (below) | guest memory *is* the buffer |
| no host pointer and `CPU_NO_ACCESS` | device-local | VMA-allocated `VkBuffer` | none |
| import impossible, or strategy `Mirror` | mirrored | device-local buffer plus same-size staging buffer; each command that reads a mirrored range re-uploads exactly the bytes it touches; GPU-written pools are copied back at `Finish`/invalidate | guest memory |
| `VIRTUAL` | none | needs sparse binding: **not implemented** | |

Why import: zero copy, always coherent (NVIDIA exposes a host-coherent type for imported memory), and no dirty tracking, which matters because there is no way to intercept guest stores to a mirror. Measured on the RTX 4060 Laptop over PCIe: host pool to device pool 12.4 GiB/s (256 MiB, imported) against 6.6 GiB/s (mirrored); the price of import is that *shader* reads of imported memory cross PCIe, about one fifth of VRAM copy bandwidth **[measured, standalone benchmark]**; pool creation pays pinning (about 41 ms for 256 MiB). `CPU_NO_ACCESS` only means `nvnMemoryPoolMap` is not offered: on the Switch the storage is shared memory the game still fills with plain stores (the game's block-linear BCn textures live in such pools), so every pool with an addressable host pointer is imported. The host pointer comes from the **fastmem arena** (guest address `v` at `arena + v`), which is host-contiguous by construction and is also the mapping the write tracker protects; fastmem must therefore be on (the default). Requirements checked per pool: the extension, a pointer and size that are multiples of `minImportedHostPointerAlignment`, and one contiguous host pointer for the whole range.

**Imported through a platform buffer (Android).** Adreno's drivers (Qualcomm's and Mesa Turnip) have no `VK_EXT_external_memory_host`, but they import AHardwareBuffers (`VK_ANDROID_external_memory_android_hardware_buffer`). A host whose guest memory is made of BLOB AHardwareBuffers (nvn-native on Android: `common/host_memory.cpp`, 1 GiB blocks back to back) reports, through `GuestMemory::FindPlatformBuffer`, the buffer and offset that hold a guest range. The layer imports each block once (not dedicated, with a device address; the context owns the import and frees it at shutdown) and binds each pool's own `VkBuffer` to it at the pool's offset, so the pool is **imported** like a host-pointer import: the CPU stores through the guest's mapping of the same pages, nothing is copied, and the texture backing and index/vertex/indirect buffers work as on the desktop. Coherence without cache maintenance in both directions was measured on the Adreno 740 with both drivers on every memory type the buffer allows (za-nvn `docs/android/probes.md`), so `Flush`/`Invalidate` do nothing for these pools. A pool is mirrored instead (warning `... is not inside one AHardwareBuffer block ...: mirrored`, the first 16 and then powers of two) when its guest pages are not consecutive in the physical backing or when it crosses a block boundary. The device extension (plus its dependency `VK_EXT_queue_family_foreign`) is enabled only on Android and only without `VK_EXT_external_memory_host`; `NVNVK_POOL_AHB=0` leaves those pools mirrored. Log lines: `AHardwareBuffer pool import: enabled`, `AHardwareBuffer block ... imported: <n> MiB, memory type ...`, `memory pool ... imported through AHardwareBuffer ...`.

### 9.7 Textures, window and present, transform feedback (short)

- A `Texture` owns a **dedicated `VkImage`** (VMA, optimal tiling, device local). It does *not* alias the pool storage it was initialised with: the pool offset is bookkeeping. Texels the game writes into pool memory (block-linear data, or `LINEAR` textures) reach the image through the texture backing (GPU de-swizzle, ASTC decode, write tracking), see [texture-backing.md](texture-backing.md). sRGB formats are stored as the UNORM sibling in a mutable-format image, so same-format copies and presents move the raw bytes while attachments encode and samplers decode. `nvnCommandBufferCopyTextureToTexture` between an sRGB and a linear format converts like any other format pair (decodes an sRGB source, encodes into an sRGB destination; Eden's emulation of the copy does the same): the sRGB side goes through a scratch image created with the sRGB format, because `vkCmdBlitImage` converts with the image formats. Measured on the second title (the eow-nvn game repository), whose frame ends with a copy of an `R11G11B10F` target into the `RGBA8_SRGB` window texture: raw bytes made the picture darker by exactly the sRGB curve (`NVNVK_SRGB_COPY=0` restores that).
- The game creates its display textures as ordinary pool-backed textures and gives them to the window builder; the swapchain images are separate. Each present **blits** the game's texture into the acquired swapchain image (crop rectangle = source rect, scaled to the swapchain extent, letterboxed to the aspect ratio setting). Pacing, present modes, VRR: [pacing.md](pacing.md).
- Transform feedback maps to `VK_EXT_transform_feedback`: `BindTransformFeedbackBuffer` records bindings, `Begin`/`End` are logical state, a capture opens at the first draw of a program with a stream-out layout (the layout is read from the program control section and turned into `Xfb*` decorations by the translator, see [shader-translation.md](shader-translation.md)), counter 0 is written straight into the game's counter buffer, and a capture can span passes and submissions (closed at a pass end, resumed from the counters at the next draw). Stream-out programs are drawn as `POINTS` and need a statically written `PointSize`. `DrawTransformFeedback` uses `vkCmdDrawIndirectByteCountEXT`; the byte-count semantic of the counter is **[inferred]** (the supported game never calls `DrawTransformFeedback`, `Pause` or `Resume`; they are covered only by a standalone GPU test). Layouts the parser does not understand (several vectors per buffer, a start component, position capture) are reported and the stage fails to translate rather than guess.

*Sources: src/nvn_vk_commands.h; src/nvn_vk_executor.{h,cpp}; src/nvn_vk_barrier_logic.h; src/nvn_vk_draw.cpp; src/nvn_vk_memory_pool.cpp; src/nvn_vk_xfb.cpp; src/api/nvn_vk_api_device.cpp (submit, fence, wait)*

### 9.8 Vendor interop (NVX): media libraries

A game's media library (video playback) does not draw movie frames through NVN: it asks NVN for the platform description of a texture and
lets the console's video decoder and image converter write the frames straight into the texture's memory. The real driver's calls
were read from the driver and the media library of one SDK (16.2) **[static analysis; trace of the real driver]**:

| Name | Here |
|---|---|
| `nvnTextureGetNvRmSurfaceNVX(texture, unused, out)` | fills the 0x58-byte `NvRmSurface` (`src/nvn_vk_nvrm.{h,cpp}`): width/height, the `NvColorFormat` code of the texture format (8 formats have codes, others 0), layout (pitch or block linear), pitch, the pool's platform memory handle (`Host::CreateNvRmMemHandle`, created once per pool, released at `nvnMemoryPoolFinalize`), offset, kind, block height and size, with the geometry of `texture_layout.h`. The pool memory becomes authoritative for that texture (like `nvnTextureFlushTexels`): the frames the engines write reach the image through the texture backing once the host reports the writes (`NvnVk::OnHostWrite`). |
| `nvnSyncGetNvRmSyncNVX`, `nvnSyncInitializeFromNvRmSyncNVX` | not implemented (loud, return false): the media library resolves them but calls them only through a callback slot the observed title never sets |

The movie textures are created with `VIDEO_DECODE` (tiles of 2 GOBs) in pools without CPU access; the host side (nvn-native) creates the
handle with the guest's own memory-handle service and forwards the engines' writes after they land.

### 9.9 Blocking waits and the guest scheduler

The real driver blocks a waiting thread in a kernel wait; the other threads of its CPU core run meanwhile. A layer call runs on the host
thread of the emulated core that made it, so a host-side wait inside a call holds the **whole emulated core**. With a host that implements
`Host::DeferGuestSleep` / `DeferGuestRetry` ([hosting.md](hosting.md#38-guest-scheduling-deferguestsleep-and-deferguestretry)) the layer's two
long waits can sleep the guest thread in the host's emulated kernel instead:

- **acquire frame pacing** (`nvnWindowAcquireTexture`, [pacing.md](pacing.md)): a wait longer than one 60 Hz period is requested as a
  sleep after the call (the window slot is stamped with the resume time); a shorter one stays on the host;
- **`nvnSyncWait`**: up to 0.3 ms on the host, then the guest sleeps 0.5 ms and calls again (the host repeats the call with the original
  arguments). The library recognises the repeated call by guest thread id and sync address, keeps the first call's deadline (a finite
  timeout is not restarted by the repeats) and reports a met condition as `CONDITION_SATISFIED`. Timeout 0 polls and never sleeps.

A guest thread resumes after a kernel sleep only when its emulated core is free, and the guest kernel does not time-slice threads of the
same priority: when the core's other threads run long, every sleep delays the sleeper. So the sleeps are used per thread only while they
are cheap: a repeated `nvnSyncWait` call measures how late its thread came back, and when 4 of a window of 256 sleeps of a thread came back
more than 1 ms late, that thread's waits (both kinds) stay on the host for 10 s, then it sleeps again (`GuestWait::Policy`). The logic is
`src/nvn_vk_guest_wait.h` (unit test `tests/units/test_guest_wait.cpp`).

Measured on the title movie of the second title (eow-nvn): with host-side waits its render thread spent 24.9 of 29 s inside NVN calls on
the core where the movie decoder threads live, the decoder ran at the game's frame rate, every frame arrived late and was dropped (2
frames shown); with guest sleeps the wake-up latency of a decoder wait dropped from 15.9 ms to 0.5 ms (the value of Eden's own GPU path).
It needs both waits off the core: in the first 28 s Eden's own GPU path shows 938 movie frames, guest sleeps for both waits 933, for the
pacing only 446, for `nvnSyncWait` only 4; its resumes are prompt (0.07 ms late on average, none of ~18000 more than 1.5 ms), so the
policy never holds its threads **[measured, n = 1 run per variant]**. The first title (za-nvn, 60 fps) ran at the same frame rate with
sleeps in every wait, but 28-35 % of its frame intervals were longer than 1.25 frames (0.2-4 % with host waits): its render thread's
sleeps came back 0.3-0.4 ms late on average and 5-11 % of them more than 1 ms late, ~7 per frame, more than the frame's slack; and a
kernel sleep for the 60 fps pacing slack changed its frame structure (episodes of 25-40 ms frames). Neither a longer first host slice
(2 ms) nor waking early from the pacing sleep helped (34-40 % in 4 of 6 runs); the policy plus the one-period limit for pacing sleeps did
(A/B against 0.3.0: [performance.md section 5d](performance.md#5d-release-040-guest-kernel-sleeps-the-first-title-against-030-the-second-titles-movies)). `NVNVK_GUEST_SLEEP=0` restores the host-thread waits; `pace`, `sync` and `always` select
the variants above.

*Sources: src/nvn_vk_nvrm.{h,cpp}; src/api/nvn_vk_api_texture.cpp; src/nvn_vk_memory_pool.cpp; src/nvn_vk_sync.cpp; src/nvn_vk_guest_wait.h; src/nvn_vk_window.cpp (PaceAcquire)*

## 10. Changing the API surface

To implement a function that is currently a loud stub, or to add a new one:

1. Write the definition in the right `api/nvn_vk_api_*.cpp` file with the exact signature declared in `nvn_vk_api.h` (all arguments are plain integers and floats; guest addresses are `uint64_t`). Add a trailing `// @note: ...` on the definition line if it helps the status table. Use `[INFERENCE]` in the note when the behaviour is guessed.
2. Use the typed accessors, not raw guest memory: `S<T>`/`SD<T>` for value structs, `Need(RT().table, address, fn, "what")` for runtime objects, `Mem()` for parameters passed by pointer, `StoreOut<T>` for out values. Never read or write the body of an NVN struct.
3. Re-run `python3 tools/gen_nvn_vk_api.py --nnheaders DIR` (from the repository root). It re-derives status from the sources, rewrites `nvn_vk_api.h`, `nvn_vk_register.inc` and `nvn_vk_api_unimplemented.cpp`, and (only with `--status-table FILE`, for a markdown file that contains the `API TABLE` markers) refreshes a status table there. Commit the regenerated files.
4. If the function can fail for some arguments, call `ReportNotImplementedFeature(fn, "what")` and skip, rather than doing a wrong thing quietly. The game keeps running, and the report tells you it happened.
5. If you need a new signature (the name is in no header), edit `OVERRIDES` in `gen_nvn_vk_api.py` and say so in a note: it is a guess until a trace confirms it.

*Sources: tools/gen_nvn_vk_api.py; src/api/nvn_vk_api_common.h; src/nvn_vk_log.h*

## 11. Developer switches (may change)

The user-facing surface of the library is `NvnVk::Config` and `NvnVk::Host`; of the reference host, its launcher's config file and command line (not part of this repository). The environment variables that the library reads (about 100, all developer switches: they may be renamed or removed) are listed with file, default and meaning in [dev-switches.md](dev-switches.md), together with the `Config` fields and the cache-directory rules. The host may close them all with `Config::allow_env_overrides = false`. The launcher of the reference host sets some of them for you (for example `EDEN_NVN=native`, which is a host switch and not read by the library, and `NVNVK_ASYNC_SUBMIT=1`).

Shader-cache switches are also described in [shader-translation.md](shader-translation.md); texture-backing switches (`NVNVK_TEX_AUDIT`, `NVNVK_TEX_THREADS`, `NVNVK_WT_HOT`) in [texture-backing.md](texture-backing.md); presentation switches in [pacing.md](pacing.md).

*Sources: docs/dev-switches.md (generated from `GetEnv(` in src)*

## 12. Credits

- **nnheaders** (community NVN headers): source of the catalogue's facts (names, signatures, enums, struct sizes). See [CREDITS.md](../CREDITS.md) and [licensing.md](licensing.md) for the licence status.
- **deko3d** (fincs, zlib licence): used as a *layout reference* for Maxwell texture formats and block-linear layout, with facts only and no copied code; see [texture-backing.md](texture-backing.md) and [CREDITS.md](../CREDITS.md).
- **Eden** (and yuzu before it): the emulator core and the Dynarmic JIT the reference host is built on, and the shader recompiler the library builds from a vendored snapshot (or uses through the host); see [CREDITS.md](../CREDITS.md).
- **Vulkan Memory Allocator** (AMD, MIT licence): device memory allocation in `nvn_vk_context.cpp` and friends; see [CREDITS.md](../CREDITS.md).

*Sources: CREDITS.md; THIRD_PARTY_NOTICES.md*
