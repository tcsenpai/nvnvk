<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# Windows: acquiring and presenting textures

Licence: CC0-1.0 (see [README.md](README.md)). Provenance labels: **[header]**, **[trace]**, **[measured]**, **[inference]**.

How a frame gets on the screen in NVN: the **window** object, its set of display textures, `nvnWindowAcquireTexture`,
`nvnQueuePresentTexture`, the present interval and the crop rectangle.

**What was exercised.** The traced title called `nvnWindowBuilder{SetDefaults, SetDevice, SetNativeWindow, SetTextures}`, `nvnWindowInitialize`,
`nvnWindowAcquireTexture`, `nvnQueuePresentTexture`, `nvnWindowSetPresentInterval` and `nvnWindowSetCrop`. It **never called**
`nvnWindowFinalize`, `nvnWindowGetCrop`, `nvnWindowGetPresentInterval`, `nvnWindowGetNativeWindow`, `nvnWindowGetNumTextures`,
`nvnWindowGetNumActiveTextures` and `nvnWindowSetNumActiveTextures` **[trace]**; for those, and for every function whose signature is marked
"inferred" in the reconstructed headers, the statements below are **[inference]**.

## The window and its textures

- The application creates the **display textures itself**: ordinary NVN textures in a memory pool, like any other texture (the texture
  flags include a `DISPLAY` bit **[header]**, which is the obvious flag for them **[inference]**), and gives them to a **window builder**:
  `nvnWindowBuilderSetTextures(builder, count, textures)`. At most `MAX_TEXTURES_PER_WINDOW` (4) textures per window **[header]**. The
  application also gives the builder the **native window** it got from the platform's display service (`nvnWindowBuilderSetNativeWindow`) and,
  optionally, a present interval (`nvnWindowBuilderSetPresentInterval`) **[header]**.
- `nvnWindowBuilderSetDefaults` resets the builder; the default present interval is **1** and the default texture count is 0
  **[inference]** (the traced title never called `nvnWindowBuilderSetPresentInterval`; it sets the interval on the window every frame).
- `nvnWindowInitialize(window, builder)` returns a boolean **[header]**.
- A host that presents through another graphics API does not have to show those textures directly. It may copy (blit) each presented texture
  to its own swapchain image; the display textures are just where the application renders **[inference]**.
- `nvnWindowSetNumActiveTextures(window, n)` limits how many of the textures are in rotation (signature inferred) **[inference]**; unused by
  the traced title.

## Acquire

`nvnWindowAcquireTexture(window, sync, &index)` **[header]** hands the application the **index** of the display texture to render the next
frame into, and arranges for `sync` to be signalled when that texture is free to be written:

- The result is `SUCCESS` (0) or `NATIVE_ERROR` (1) **[header]**. An implementation that returned `SUCCESS` for every call ran the title
  **[measured]**; what makes the real driver return `NATIVE_ERROR` was not observed.
- `index` is a position in the array given to `SetTextures`. The textures are handed out **round-robin** over the active textures
  **[inference]** (the implementation does so and the title ran).
- `sync` is an NVN sync object (see [queues-and-sync.md](queues-and-sync.md)). The application passes it to `nvnQueueWaitSync` or
  `nvnSyncWait` (or fences and waits on its own) before it renders into the texture. It is **signalled** once the earlier present of that same
  texture is finished with it **[inference]**. An implementation must not leave `sync` unfenced (a wait on it would block forever), and must not
  signal it before the previous presentation of the texture has released it (the application would overwrite the picture on screen)
  **[inference]**.
- **Acquire is where the application is throttled to the display rate.** The real driver blocks the calling thread inside
  `nvnWindowAcquireTexture` for about a display period, which is also what gives lower-priority threads of the application their share of CPU
  time; an implementation that returns at once lets a program that renders faster than its interval run ahead **[inference]**. One title
  failed to boot in a fraction of the runs when an implementation did not block long enough during loading **[measured]**, so the blocking
  matters for more than the frame rate. How an implementation should pace it is [../pacing.md](../pacing.md) (implementation notes).

## Present

`nvnQueuePresentTexture(queue, window, index)` **[header]** queues the texture `index` for display after **all work submitted to the queue
before it**. It returns at once (the application continues with the next frame). The traced title called it once per frame, after
`nvnQueueSubmitCommands`; the per-frame sequence recorded from the real driver is: `nvnWindowAcquireTexture`, `nvnQueueFenceSync`,
`nvnSyncWait` (on the previous frame's sync), `nvnQueueSubmitCommands`, `nvnQueuePresentTexture`, then `nvnWindowSetPresentInterval` and
`nvnWindowSetCrop` **[measured]**.

## The present interval

`nvnWindowSetPresentInterval(window, interval)` sets how long a presented texture stays on screen, in **vertical refreshes of a 60 Hz
display**: **interval N shows each frame for N/60 s** **[inference]**. The traced title set interval **2** and its frame rate was 30 fps, and
interval 1 gives 60 fps **[measured]**. Interval **0** means "do not wait for the display" (tearing allowed) **[inference]**; it was not
observed.

- The application sets the interval **every frame** (in the traced title, right after the present) **[trace]**.
- The interval is expressed against a **60 Hz** display, not the host's. On a host whose refresh rate is not a multiple of 60 Hz (for example 144 Hz)
  an implementation has to choose between locking to whole refreshes (uneven frame times) and keeping time on its own clock **[inference]**;
  see the implementation notes in [../pacing.md](../pacing.md).
- `nvnWindowGetPresentInterval` returns the last interval set **[inference]**; never called in the observed title.

## The crop rectangle

`nvnWindowSetCrop(window, x, y, w, h)` selects the **part of the display texture that is shown**, in texels of the texture (a rectangle
`{x, y, width, height}`, four 32-bit integers, 16 bytes **[header]**). The display is that rectangle scaled to the output; applications use it to
render at a lower resolution into a part of a larger texture and still fill the screen **[inference]**. The traced title calls it every
frame **[trace]**.

The crop in effect **at the time of the `nvnQueuePresentTexture` call** applies to that present, not the crop set afterwards
**[inference]**: in the real frame loop the application sets the crop for the next frame *after* presenting this one, so an implementation that
replays presents later (on another thread) must **snapshot the crop at the present call**.

`nvnWindowGetCrop(window, out)` writes the rectangle back **[inference]**; never called.

## What was checked

The sequence above is implemented in nvnvk (`src/api/nvn_vk_api_window.cpp`, `src/nvn_vk_window.cpp`) and runs one title at its native
frame rate; the per-frame call sequence was compared with the real driver's trace and matched. Not verified: how the real driver
behaves when the interval changes between frames, when acquire fails, with more than one window, when `SetNumActiveTextures` is used, and
what the display does with a crop that is partly outside the texture.
