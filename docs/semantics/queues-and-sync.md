<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: CC0-1.0
-->

# Queues, syncs, events and waits

Licence: CC0-1.0 (see [README.md](README.md)). Provenance labels: **[header]**, **[trace]**, **[measured]**, **[inference]**.

This note describes how work is ordered and how an application learns that work finished: the semantics of `nvnQueueSubmitCommands`,
`nvnQueueFenceSync`, `nvnSyncWait`, `nvnQueueWaitSync`, `nvnQueueFinish`, `nvnQueueFlush`, `nvnCommandBufferFenceSync`, `nvnCommandBufferWaitSync`
and the event functions. It covers what an implementation must get right so that an application that was written for the real driver keeps working.

**What was exercised.** One title was traced. It called `nvnQueueSubmitCommands`, `nvnQueueFenceSync`, `nvnSyncWait`,
`nvnCommandBufferFenceSync` and `nvnCommandBufferWaitSync`, `nvnWindowAcquireTexture` and `nvnQueuePresentTexture`. It **never called**
`nvnQueueFinish`, `nvnQueueFlush`, `nvnQueueWaitSync`, `nvnCommandBufferSignalEvent`, `nvnCommandBufferWaitEvent`, or any `nvnEvent*` /
`nvnEventBuilder*` function **[trace]**. What is said about those is **[inference]** at best (the signatures and enumerations are
**[header]**); do not treat it as observed behaviour.

## Recording and submitting

- `nvnCommandBufferBeginRecording(cb)` starts a recording; `nvnCommandBufferEndRecording(cb)` ends it and **returns a 64-bit command handle**
  **[header]**. A recording belongs to **one command buffer and one thread at a time**; different command buffers record concurrently on
  different threads **[inference]** (observed titles record on several threads at once).
- The handle is **opaque**: the application stores it and passes it to `nvnQueueSubmitCommands(queue, count, handles)` (and to
  `nvnCommandBufferCallCommands` / `CopyCommands` to embed one list in another) **[header]**. The real driver returned values that look like
  encoded addresses; an implementation that returned small integers ran a title without a problem **[measured]**, so any unique value
  works **[inference]**.
- **Command memory.** An application hands command and control memory to a command buffer (`AddCommandMemory`, `AddControlMemory`, and the
  out-of-memory callbacks) and asks how much is free (`GetCommandMemoryFree` and friends) **[header]**. An implementation that records into its
  own structures instead of guest memory can ignore the memory and report a **very large amount free**, so that the application never believes
  it ran out and never calls the callbacks **[measured]** (worked for a title that records thousands of commands per frame).
- `nvnQueueSubmitCommands` executes the lists **in the order given and after everything submitted earlier to the same queue**
  **[inference]** (every observed frame loop is consistent with it).
- **GPU state persists across submissions**, like on the real GPU: render targets, viewports, bound programs, bound pools, blend and depth
  state set in one command buffer are still in effect at the start of the next one on the same queue, unless the application resets them
  **[inference]** (consistent with every title observed: they set state once and rely on it across small command buffers).

## Fences: `nvnQueueFenceSync` and `nvnCommandBufferFenceSync`

A **sync** object is created with `nvnSyncInitialize` and finalised with `nvnSyncFinalize`.

- `nvnQueueFenceSync(queue, sync, condition, flags)`: the sync becomes **signalled when the work submitted to the queue so far has
  completed** **[inference]**. `condition` is `ALL_GPU_COMMANDS_COMPLETE` (0) or `GRAPHICS_WORLD_SPACE_COMPLETE` (1) **[header]**; the observed
  calls used the first, with `flags` 0 **[trace]**. An implementation that ignores the condition ran the title **[measured]**.
- `nvnCommandBufferFenceSync(cb, sync, condition, flags)` records the same thing **inside** a command buffer (observed with
  `ALL_GPU_COMMANDS_COMPLETE` and flags 0 **[trace]**): the sync is signalled when the commands recorded **before** it have completed. An
  implementation may signal it a little late (when the submission that contains it completed) but **never early** **[inference]**.
- A sync object can be fenced again after it was signalled (applications reuse sync objects frame after frame) **[inference]**.
- **Never fenced.** A sync that was initialised but never fenced is **signalled**: `nvnSyncWait` returns `ALREADY_SIGNALED` at once
  **[trace: a second game waits every frame, with a 1 s timeout, on two syncs it never fences; the real driver answered
  `ALREADY_SIGNALED` all 5914 times]**.
- **Fence pending.** A sync whose fence the application issued but the implementation has not applied yet counts as unsignalled. This
  matters when work is replayed on another thread: the guest may call `nvnSyncWait` right after `nvnQueueFenceSync`, before the
  implementation has issued the fence **[inference]**.

## Waiting on the CPU: `nvnSyncWait`

`nvnSyncWait(sync, timeoutNs)` blocks until the sync is signalled or the timeout expires. The timeout is in **nanoseconds**; the value
`0xFFFFFFFFFFFFFFFF` means "no timeout" and was the timeout in the observed waits **[trace]**. The result is **[header]**:

| Result | Value | Meaning |
|---|---|---|
| `ALREADY_SIGNALED` | 0 | the sync was already signalled on entry |
| `CONDITION_SATISFIED` | 1 | it became signalled while waiting |
| `TIMEOUT_EXPIRED` | 2 | the timeout passed |
| `FAILED` | 3 | the wait could not be performed (invalid sync, or the system is shutting down) |

In traces of the real driver, with an infinite timeout, the result was `ALREADY_SIGNALED` when the GPU had finished, and `CONDITION_SATISFIED`
(1) when the call had to wait **[trace]**. In a recording of a title's frame loop almost every wait (all but a few) was
`ALREADY_SIGNALED`, because the application waits for the **previous frame's** sync **[measured]**.

An implementation that returns `0` where the driver returns `1` or vice versa is **not known to matter**: no title was observed to branch on
the difference **[inference]**. A `TIMEOUT_EXPIRED` result must be real, though: an application that polls with a small timeout relies on it.

## Waiting on the GPU: `nvnQueueWaitSync` and `nvnCommandBufferWaitSync`

- `nvnQueueWaitSync(queue, sync)` (never called) is expected to make **later work on the queue wait for the sync**, without blocking the CPU
  **[inference]**; it returns a boolean **[header]**.
- `nvnCommandBufferWaitSync(cb, sync)` (observed **[trace]**) does the same from inside a command buffer.
- **Consequence for an implementation that has a single execution queue** **[inference]**: because everything on one queue is already ordered,
  a wait for a sync that was fenced earlier on the same queue costs nothing. A wait for a sync that has **not been fenced yet** (the
  signal comes from another thread or queue) cannot be expressed as an ordering; an implementation can only block the submitting thread until the
  sync is fenced. A wait that depends on a signal which only a **later submission by the same thread** would produce can never complete, and
  would hang the real GPU queue too, so applications do not do it.

## `nvnQueueFinish` and `nvnQueueFlush`

- `nvnQueueFinish(queue)` (never called) is expected to return **after all work submitted to the queue has completed** **[inference]**. Memory
  the GPU wrote is then visible to the CPU; an implementation that keeps a CPU-visible copy of GPU-written memory (a mirror) must copy it back
  here **[inference]**.
- `nvnQueueFlush(queue)` (never called) is expected to push the commands submitted so far to the GPU without waiting. An implementation that
  issues every submission at once may make it a no-op **[inference]**.

## Events

An **event** is a **32-bit word in memory that the CPU can read and write**, used for finer-grained synchronisation than syncs
**[inference]**. **No event function was called by the traced title: everything in this section is [inference], except the enumerations.**

- `nvnEventBuilderSetStorage(builder, memoryPool, offset)`: the word lives in the given **memory pool** at the byte `offset` (4-byte aligned);
  the pool must be CPU-accessible **[inference]**. `nvnEventGetMemoryPool` / `GetMemoryOffset` return what was set.
- `nvnEventGetValue(event)` reads the word. `nvnEventSignal(event, mode, value)` writes it **immediately, from the CPU**: mode `WRITE` (0) stores
  `value`, mode `ADD` (1) adds `value` (the enumeration is **[header]**).
- `nvnCommandBufferSignalEvent(cb, event, mode, location, flags, value)` does the same **from the GPU timeline**, after the work recorded before
  it has reached the stage named by `location` (`TOP` 0, `VERTEX_PIPE` 1, `BOTTOM` 2, **[header]**). An implementation may perform it when the
  whole submission that contains the command has completed (later, never earlier).
- `nvnCommandBufferWaitEvent(cb, event, mode, value)`: later work waits until the word satisfies the condition: `EQUAL` (0): word == value;
  `GEQUAL_WRAP` (1): word >= value **compared with wraparound** (the signed difference `(int32)(word - value) >= 0` is the only reading
  that fits the name).
- An event word may be changed by an ordinary **CPU store** into the pool, with no API call and so no notification. An implementation that
  waits for an event must **poll** the memory (or use a conservative timeout), not only wait for its own signals **[inference]**.

## The per-frame call pattern

The calls of one frame of the observed title, recorded from the real driver, in order **[measured]**: `nvnWindowAcquireTexture`,
`nvnQueueFenceSync`, `nvnSyncWait` (on the previous frame's sync), `nvnQueueSubmitCommands`, `nvnQueuePresentTexture`, then
`nvnWindowSetPresentInterval` and `nvnWindowSetCrop`; between acquire and submit, several threads record command buffers
(thousands of calls). See [present.md](present.md) for the window side.

## What was checked

The call sequence of an implementation (nvnvk) running the title was compared with the real driver's trace over a window of the first 200 000
calls: the same functions appeared, in the same order of first appearance for the first 166 of them, with call counts that were comparable
while both were in the same phase; the returned values agreed except for pool addresses, command handles, timestamps and the result of
`nvnSyncWait` (the real driver returned `CONDITION_SATISFIED` where the implementation had already completed the work and returned
`ALREADY_SIGNALED`; no title behaviour was observed to depend on it) **[measured]**. Not covered: queues other than the one the title uses,
error reporting (`nvnQueueGetError`), compute-to-graphics ordering inside one command buffer, and everything in the "never called" list above.
