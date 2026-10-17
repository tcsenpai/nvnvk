<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Frame pacing and presentation

This page explains how the NVN->Vulkan layer decides **when** a finished game frame goes to the screen, why a 60 fps game on a 144 Hz panel can never be perfectly smooth, what the three pacing policies do, how variable refresh (VRR) is detected, what the synthetic `--pacing-test` and the telemetry file are for, and, just as important, which parts of all this have been **measured**, which only **simulated**, and which are still **unverified** on a real display.

In this page, *launcher* is the launcher of the reference host (nvn-native); its options (`--pacing`, `--vrr`, `--telemetry`, `--pacing-test`) are not part of this repository, and the environment variables they set are in [dev-switches.md](dev-switches.md).

Read this together with [performance.md](performance.md) (numbers) and [testing.md](testing.md) (how to run the checks). Game-specific parts (the optional "60 fps" patch) live in the game's own repository (its game pack), for example za-nvn; how a game profile is selected and verified: nvn-native: `docs/dev/game-profiles.md`.

Labels used below: **[measured]** = observed in a run described in the sources; **[inferred]** = derived from code, a model or an argument, not observed; **[unverified]** = not run at all on the hardware that matters.

## 1. The short version

* The game is a fixed-step simulation: every frame advances game time by exactly one step (`interval / 60` s). So the **present rate is the game speed**. The layer must therefore hit 60 presents per second, not "as many as possible" and not "fewer when late". **[measured]** (the game's own delta time was read from the guest: 16.667 ms, min = max, in every block of every run; game seconds per wall second were 1.000-1.003 wherever 60 fps was held).
* On a display whose refresh is an integer multiple of 60 Hz (60, 120, 180, 240) the layer **vsync-locks**: each frame is shown for exactly *k* refreshes. Nothing else is needed.
* On 144 Hz each frame is shown for 2.4 refreshes on average, so frames alternate between 2 and 3 refreshes (13.9 ms / 20.8 ms). That "telecine" pattern is visible judder and **no presenter can remove it**. Only the display mode can: 60 Hz, 120 Hz, 180/240 Hz, or VRR.
* What the layer *can* influence at 144 Hz is how **regular** the 2/3 pattern is (no 1- or 4-refresh frames caused by wake-up jitter). That is what the policies `grid` (default), `timed` and `quantised` are about. Whether they help on a real compositor is **[unverified]**; the default stays `grid`.
* Everything that depends on the real display (Wayland compositor, NVIDIA WSI, a 144 Hz panel, VRR through a hybrid-GPU copy path) is **[unverified]** until somebody runs `--pacing-test` and a telemetry session on it and looks at the result.

*Sources: src/nvn_vk_pacing.h*

## 2. The path of a frame

```mermaid
flowchart TD
    G["Guest render thread<br/>nvnWindowAcquireTexture"] --> PA["PaceAcquire<br/>60 fps time grid, debt &lt;= 2 frames"]
    PA --> R["Game renders / records<br/>(guest threads)"]
    R --> Q["nvnQueuePresentTexture<br/>queued to the replay thread"]
    Q --> P["Window::Present (replay thread)<br/>picks the policy per frame"]
    P -->|"refresh = k x 60 Hz"| L["lock: present k times<br/>(FIFO back-pressure)"]
    P -->|"VRR"| V["vrr: present at the game's own cadence"]
    P -->|"otherwise"| POL{"grid / timed / quantised"}
    POL -->|"grid"| PG["present now, then PaceTo<br/>(sleep to the next 60 Hz slot)"]
    POL -->|"timed"| PT["present with an absolute target time,<br/>then PaceTo"]
    POL -->|"quantised"| PQ["wait for the chosen vblank,<br/>then present (replaces PaceTo)"]
    L --> S["vkQueuePresentKHR"]
    V --> S
    PG --> S
    PT --> S
    PQ --> S
    S --> D["Display feedback (optional):<br/>present timing or present wait"]
    D -->|"display times"| C["DisplayClock + VRR detector + telemetry"]
    C -.-> P
```

Plain-text version of the same picture:

```
guest render thread --> PaceAcquire (60 fps grid) --> game renders --> nvnQueuePresentTexture
   --> replay thread: Window::Present
         refresh is k x 60 Hz ........ lock    : present each frame k times (FIFO throttles)
         VRR ......................... vrr     : present at the game's own cadence
         otherwise ................... grid    : present, then sleep to the next 60 Hz slot
                                       timed   : present with an absolute target time, then sleep
                                       quantised: wait for the planned vblank, then present
   --> vkQueuePresentKHR --> (optional) display feedback --> DisplayClock / VRR detector / telemetry
```

Two waits exist on purpose:

1. **Acquire pacing** (`Window::PaceAcquire`, on the *guest* render thread). The real NVN driver blocks `nvnWindowAcquireTexture` until the display has released a buffer, i.e. for about one present interval. This layer would return immediately and let the game run ahead and starve its own loader threads. So the layer holds the render thread to a fixed time grid of `interval x 16.667 ms`. A frame that is already late is never delayed.
2. **Present pacing** (`Window::PaceTo`, on the *replay* thread, after the present). Same grid, same rule. For `quantised` this wait moves *before* the present and replaces `PaceTo`, so there is never a double wait.

### Catch-up debt (<= 2 frames)

Before this was added, a late frame **restarted** the grid at "now", so the time lost in a streaming spike was never paid back and the game ran slow for the rest of the walk. Now both grids keep up to **2 frames of lost time as debt**: the frames after a late one are not delayed until the debt is paid, they go out as soon as they are ready (bounded by the swapchain: FIFO still throttles at the display rate). It only applies at present interval 1 (the 60 fps mode); boot, load and 30 fps pacing are unchanged. Developer switch: `NVNVK_PACE_CATCHUP=0` turns it off, `NVNVK_PACE_CATCHUP_FRAMES=<n>` changes the bound (default 2).

**[measured]** (district benchmark without real presents, n = 3 per arm, interleaved, one machine, see [performance.md](performance.md) for the rig): walking **52.58 -> 56.59 fps** (runs 52.2-52.9 vs 55.4-56.7, no overlap), idle p99 frame 36.5 -> 21.7 ms, at the price of 2.2 % short (< 12 ms) frames while walking (catch-up bursts). Because the game is fixed-step, fps / 60 is the game speed: walking 0.876 -> 0.943 (+7.6 %). A check of the default-on binary (n = 1): idle 60.0 fps, walking 56.7 fps.
**[unverified]**: catch-up on the real 144 Hz Wayland display (the measurement records list this as not checked in every round).

### Boot and load protection (not display pacing, but it lives in the same function)

Two extra rules make the acquire grid *slower* than the game's own interval at times, because the game's job system can lose a race when the render thread sleeps too little during loading:

* **Boot protection**: for the first 12 s after the first paced acquire the grid is never shorter than 2 frames (`NVNVK_BOOT_PACE_MS`, 0 = off). The background is in the game's repository (za-nvn: `docs/re/boot-race.md`; not part of this repository). Evidence (za-nvn game executable): at 60 fps mode 2 null-jump crashes in 37 boots against 0 in 55 at 30 fps mode, one-sided Fisher p = 0.16, i.e. **not significant**; 30/30 clean boots afterwards. The measurement records themselves say this restores the validated boot conditions and is *not proven* to be the cause.
* **Load protection**: while the host CPU is saturated (PSI `some` avg10 >= 10 %) *and* the game creates NVN objects faster than 30 per second, the grid is held at the 30 fps one for 2.5 s after the last such interval (`NVNVK_LOAD_PACE_*`). On an unloaded host it is deliberately not applied, because there an ungated hold made early title -> station loads fail (5/20 vs 0/45 in the notes, p = 0.002; the cause of that is unknown). Under artificial CPU starvation (16-32 busy loops) cold-cache boots hung in 6 of 21 runs without the hold and in 1 of 22 with its variants (the PSI-gated one: 1 of 6; Fisher p = 0.04 / 0.02 for the ungated variants); at normal load no hang was seen in 45 cold boots. The exact lost hand-off inside the game is **not identified**.

**How the acquire wait blocks.** With a host that implements `Host::DeferGuestSleep` (nvn-native does) a pacing wait **longer than one
60 Hz period** (a 30 fps grid: the boot hold, a 30 fps game, its movies) is a kernel sleep of the render thread after the call: the other
guest threads of its emulated core run meanwhile, as on the console, where the real driver blocks the thread in a kernel wait. Shorter
waits (the slack of a 60 fps frame) stay on the host thread of the emulated core, and so do all waits of a guest thread that keeps
resuming late from its kernel sleeps (`GuestWait::Policy`). Before 0.4.0 (and with `NVNVK_GUEST_SLEEP=0`) every wait slept on the host
thread, which held every guest thread of that core for the length of the wait; the boot and load protection above were measured that way. See
[nvn-layer.md](nvn-layer.md#99-blocking-waits-and-the-guest-scheduler).

*Sources: src/nvn_vk_window.cpp (Acquire, PaceAcquire, PaceTo, PaceCatchupLagMs)*

## 3. The 60 fps mode and the game's frame-rate selector

> **Game side.** This section describes something the **game pack** of one game repository (za-nvn) does through the host, not the library: nvnvk never patches a guest, and neither does nvn-native on its own. It is kept here because the pacing numbers below depend on it.

The game decides its own frame interval (30 fps by default; an optional 60 fps mode exists in the engine's own configuration; the behavioural facts are in the game's repository, za-nvn: `docs/re/frame-rate-governor.md`). The layer does not fake 60 fps: presenting a 30 fps game twice as fast would simply run it twice as fast, because the step is fixed per frame. The only correct way to get 60 fps is to make the **game itself** run in its 60 fps mode, which sets both the step (16.667 ms) and the present interval it requests (1).

For that game it is an **optional game-pack patch**: a small, verified patch of one configuration value in guest memory, applied only when the running game's title id, build id and the expected neighbouring instruction words all match, and never written to disk. How a profile is selected and verified is described in nvn-native: `docs/dev/game-profiles.md`; the patch itself in za-nvn: `docs/frame-rate.md`. The layer and the pacing code know nothing about the game: they only see "present interval 1" or "present interval 2".

What was measured about it (the za-nvn game executable, older build, nested KWin with a 60 Hz virtual output and real NVIDIA presentation, n = 3 per cell, so **[measured]** but not on the current build): the idle station, dialogue, menu and title held 60.0 fps with 97.9-99.5 % of intervals on time (<= 1.5 x 16.7 ms); walking held 57.3 fps because of guest-side asset streaming. Because the simulation is fixed-step, a drop below 60 shows up as **slow motion** (game seconds per wall second = fps / 60), not as dropped frames.
Not tested: battles, long sessions, audio sync, physics tuned in frames. Those are the reasons this stays opt-in.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 4. Why 144 Hz is hard: the refresh-rate table

A fixed-refresh panel shows each frame for *k = refresh / 60* vblanks. With the quantiser model (frame *i* is shown at vblank `round(i * k)`):

| Refresh (Hz) | Vblanks per frame (k) | Pattern (vblanks, ms) | Verdict |
|---|---|---|---|
| 59.94 | 0.999 | 1 (16.7) | OK (a rare drop, about one frame per 17 s at most) |
| 60 | 1.0 | 1 (16.7) | OK |
| 75 | 1.25 | 1,1,1,2 (13.3 / 26.7) | judder |
| 90 | 1.5 | 1,2 (11.1 / 22.2) | judder |
| 100 | 1.667 | 2,2,1 (20.0 / 10.0) | judder |
| 120 | 2.0 | 2 (16.7) | OK |
| 144 | 2.4 | 2,3,2,3,2 (13.9 / 20.8) | judder, **unavoidable at a fixed 144 Hz** |
| 165 | 2.75 | 3,3,3,2 (18.2 / 12.1) | judder |
| 180 | 3.0 | 3 (16.7) | OK |
| 240 | 4.0 | 4 (16.7) | OK |
| VRR, 60 fps inside the range | n/a | each frame shown 16.7 ms | OK |

The layer treats a refresh within **2 %** of an integer multiple of the game's rate as "lockable" (`kLockTolerance` in `nvn_vk_window.cpp`), so 59.94 and 119.88 Hz are fine.

On the machine these measurements were made on (a hybrid laptop: the panel is driven by the AMD iGPU, the game renders on the NVIDIA dGPU, Hyprland), the panel lists only 144 Hz and 60 Hz modes (no 120 Hz), and its EDID advertises adaptive sync from 48 to 144 Hz. Whether VRR actually works across the dGPU-render -> iGPU-scanout path is **[unverified]**. How to switch modes or enable VRR in Hyprland, KDE and X11 is a user topic: see the display setup page in `docs/user/`.

What the layer does for you: when it has learned the refresh and it is not lockable it logs **one warning** explaining the 2/3 pattern and the ways out (a 120 or 60 Hz mode, or VRR). The launcher prints a similar one-line hint and never changes any display setting.

*Sources: src/nvn_vk_window.cpp (kLockTolerance, advice_logged_)*

## 5. The pacing policies

`Window::Present` decides **per frame** which policy label is in force. The decision order is:

1. **unpaced**: the emulator's speed limiter is off or the interval is 0.
2. **lock**: FIFO-like present mode, display refresh learned, and the refresh is within 2 % of *k x* the game's rate. The frame is presented *k* times; FIFO back-pressure makes exactly *k* vblanks per frame, with no beating between the game clock and the display. The lock is switched off with a warning if a repeated present costs more than 1.2 refresh periods (a software X server such as Xvfb, or a compositor that does not throttle).
3. **calibrate**: the refresh is unknown (no hint from the window system); the layer presents each frame twice and fits the vblank period from the acquire completion times. This measurement is unreliable on a virtual compositor, so a residual check rejects bad fits and falls back to time pacing.
4. **vrr**: variable refresh is forced or detected (section 7). Frames go out at the game's own cadence; no vblank alignment is attempted.
5. otherwise **grid**, **timed** or **quantised**, as requested with `NVNVK_PACING` (launcher option: `--pacing`).

| Policy | What it does | Needs | Status |
|---|---|---|---|
| `grid` (default) | Present as soon as the replay thread is done, then sleep to the next slot of the fixed 60 Hz time grid. The display shows the frame at the first vblank after the call, so jitter in the replay work (about 2-3 ms sigma in the game) can flip a frame between 2 and 3 refreshes, sometimes 1 or 4. | nothing | the behaviour before any pacing work; used in all benchmarks |
| `timed` | `vkQueuePresentKHR` carries an **absolute target time** (the frame's slot + one refresh) and `PRESENT_AT_NEAREST_REFRESH_CYCLE`; the display picks the cycle, so thread wake-up jitter does not reach the screen. Self-check against the display feedback; switches itself off for good if a timed present fails. | `VK_EXT_present_timing` with absolute-time support, a usable time domain (calibrated against `CLOCK_MONOTONIC` if needed) | **[unverified]** on a real compositor |
| `quantised` | The layer picks the vblank of every frame with a Bresenham rule (k = 2.4 gives 2,3,2,3,2) and calls present just before it. If a frame misses its vblank the pattern restarts from where the display is (no burst of short frames unless debt is allowed). | a fixed refresh and a **locked display clock** (display times from feedback) | **[unverified]** on a real compositor |

Implementation notes (all in `nvn_vk_pacing.h`, which is pure logic with no Vulkan and no threads, so it is unit-tested):

* **Quantiser**: cumulative-error rule, never two frames on one vblank, never earlier than the first vblank the frame can reach. `Rebase()` restarts the pattern when the feedback says the compositor picked a frame up one vblank late.
* **DisplayClock**: least-squares fit of the observed display times to a vblank grid over a 64-sample window. It is only trusted when the fitted period is within 5 % of the window-system hint and the RMS residual is below 15 % of the period. A fit that fails this check is *not* used for scheduling. Whether the display is *variable* (VRR) is **not** decided from this short window: it has its own sustained 5 s test, see section 7.
* **Lead and buffer**: the quantised call is placed `0.65 x refresh` before its vblank (`NVNVK_PACE_LEAD_MS` overrides; the simulation's optimum is flat at 0.6-0.7 and clearly worse below 0.4 or above 0.8) plus a 1.0 ms standing buffer (`NVNVK_PACE_BUFFER_MS`).
* If the display clock is not valid (no feedback, a mode change, a compositor stall of about a second), `quantised` and `timed` fall back to `grid` until it is again. The fallbacks are automatic and logged; **none of them has been exercised on a real compositor**.

**Why `grid` stays the default.** Policies only improve the *irregular* frames, and only if the replay-work jitter is as large as the measured interval standard deviation. With a quiet wake-up all three are within noise of each other, so the policy that equals the old behaviour is kept until `--pacing-test` and a real session on the panel say otherwise.

*Sources: src/nvn_vk_pacing.h; src/nvn_vk_window.cpp (Present, QuantLeadMs, PolicyFromEnv)*

## 6. Display feedback: present timing and present wait

To know when a frame *really* became visible, the layer can ask the driver:

1. **`VK_EXT_present_timing`**: `vkGetPastPresentationTimingEXT` reports the first-pixel-visible time, when the surface supports that stage query. Preferred, because it needs no extra thread.
2. **`VK_KHR_present_wait2` + `VK_KHR_present_id2`**: a small feedback thread waits for each present id; the wake-up time after the image was shown is the display time (a little late, and it polls every 150 us, about a fraction of one core).
3. Neither: the display columns are empty and the report analyses the layer's own present intervals instead, labelled as such.

These extensions are **only enabled when needed**: the device and swapchain are created with them only if telemetry, a non-default policy or the pacing test is requested. A plain run is unchanged apart from a few atomics per frame.

What was seen on **Xvfb with NVIDIA driver 595.91** **[measured]**: present timing supported, absolute target times **not** supported, stage query mask `0x1` (queue-ops-end only, no first-pixel-visible), present wait 2 and present id 2 supported. So there the layer correctly chose present wait for display times and no target times. With `NVNVK_PRESENT_TIMING=1` (old name of `timed`) on X11/NVIDIA the swapchain flag, the calibration of `SWAPCHAIN_LOCAL` against `CLOCK_MONOTONIC` and 624 timed presents ran without a single failed present. What a Wayland WSI offers is **[unverified]**.

Validation caught and fixed one real bug here: `vkWaitForPresent2KHR` on the feedback thread ran concurrently with `vkAcquireNextImageKHR` on the same swapchain, a threading violation. The feedback thread now polls with a zero timeout under a mutex that acquire, present and swapchain destruction also take. A second smaller one (waiting for a present id before the present was accepted) was fixed by registering ids only after `vkQueuePresentKHR` succeeded. Both re-validated with 0 messages (Xvfb, validation + synchronization validation, virtual and forced-144 Hz runs).

*Sources: src/nvn_vk_window.cpp (QuerySurfaceTimingCaps, feedback thread)*

## 7. VRR detection

Wayland has no portable way for a client to ask "is variable refresh on?". So the layer uses three sources, in this order:

1. **Forced**: `NVNVK_VRR=0|1` (launcher: `--vrr on|off`). The launcher exports it when the compositor can tell (for example from `hyprctl monitors -j` or `kscreen-doctor`). A forced value bypasses the heuristic.
2. **Detected from the display feedback**: with a hinted refresh, a fixed-refresh display puts all display times on a vblank grid of that period. A 60 fps cadence on a VRR display does not, so the samples scatter over the phases of the grid. The detector (`DisplayClock::LooksVariable()`) is **sustained** by construction, see below; the layer logs "display feedback says the refresh is VARIABLE" and switches to the `vrr` label only when the classification holds for 8 consecutive display samples, which can only happen after the 5 s window has filled.
3. **Unknown** otherwise: treated as fixed.

How the sustained test works (all in `nvn_vk_pacing.h`, pure logic, unit-tested):

* It needs the window system's refresh **hint** (without a known period there is no grid to be off) and a window of **at least 240 display samples spanning at least 4.9 s**. A game that presents slower than about 48 fps therefore takes longer to qualify.
* The window is cut into **five 1 s slices**. For each slice with at least 8 samples it computes the phase concentration *R* of the display times modulo the hinted period (mean resultant length; 1 = every sample on the same grid phase, about 0 = phases spread evenly). A fixed display gives *R* close to 1 whatever the game does, because a stall or a late frame still lands on a vblank; VRR with a 60 fps cadence on a 144 Hz grid cycles through five phases and gives *R* close to 0. No grid fit is needed, so a regime change inside the window cannot corrupt the older slices.
* **Variable** only if at least 4 of the 5 slices (and all but one of the slices that carried data) have *R* < 0.8 **and** the game is on time: fewer than 25 % of the display intervals are longer than 1.5 game steps (a late or stalling game scatters its display times for reasons that have nothing to do with the panel).
* `LongGridConcentration()` (mean *R* over the slices) is what the log line prints as "grid concentration".

### A false positive found on a real display, and the fix

A real session on a fixed 144 Hz Hyprland display (compositor VRR off) was called "vrr" at t = 28.6 s for 125 frames. Replaying the recorded display times through the old detector reproduced it exactly: a cluster of 7 frames whose display times were about 2 ms off the 6.944 ms grid (a compositor or driver hiccup) pushed the RMS over the 20 % bar, and 8 consecutive votes switched the policy. It cleared by itself when the cluster left the window. **[measured]** (replay of one CSV).

The fix is the sustained test described above (5 s window, five 1 s slices, phase concentration, game on time). The real session replayed through the new detector gave **0 detections**; of its 101 one-second slices only two have *R* < 0.8 (the 29 s cluster, *R* = 0.60, and the last second or two of the log, *R* = 0.11: the user probably toggled something at the end), and 4 of 5 slices are needed, so neither qualifies (an off-grid tail that lasted 5 s or more would). **[measured]** (replay of one CSV).
The launcher additionally exports `NVNVK_VRR=0|1` when the compositor knows: for Hyprland, monitor `vrr` false *and* `misc:vrr` = 0 means "off for good" (`NVNVK_VRR=0`), an active VRR monitor exports `NVNVK_VRR=1`; with `misc:vrr` = 2 or 3 (fullscreen-only modes, the state flips with the game window) the state stays unknown and the layer decides from the sustained observation. The layer itself has no portable way to read the compositor's VRR state.
The unit tests (`units/test_pacing.cpp`, cases `PacingVrrDetection` and `PacingNoFalseVrr`) use the intervals of that real session (**intervals only, no game data**; fixture generated by `nvn-native: tools/perf/gen_pacing_fixture.py`), the `pacing_sim` "grid" display with 12 % late frames (never variable), the `pacing_sim` "vrr" display (detected, and not before 5 s), a synthetic fixed 144 Hz display with a late-frame cluster and 800 ms stalls (never variable), a 1.5 s off-grid episode (never variable), pure VRR (detected after 5-6.5 s) and the no-hint case (never).

*Sources: src/nvn_vk_pacing.h (LooksVariable); src/nvn_vk_window.cpp (HandleDisplaySample, VrrFromEnv)*

## 8. Present modes

`NVNVK_PRESENT=fifo|relaxed|mailbox|immediate|unlimited|game|auto` (developer switch; default `auto` follows the emulator's own vsync setting, as Eden's Vulkan renderer does). Unavailable modes fall back (immediate -> mailbox -> fifo). The mode is re-read at every present and a change recreates the swapchain.

| Mode | Meaning | Pacing in this layer |
|---|---|---|
| `fifo` | classic vsync queue; blocks on the display | vsync lock when the refresh is a multiple of the game's rate; the intended mode |
| `relaxed` (`FIFO_RELAXED`) | like FIFO, but a late frame is shown at once instead of waiting for the next vblank (can tear) | as FIFO |
| `mailbox` | newest image wins, no blocking | time grid (nothing throttles) |
| `immediate` | present at once, tearing possible | time grid |
| `unlimited` | mailbox, else immediate, **speed limiter off** | no pacing at all; for measurements only. The game runs faster than real time, and the code comment states an unlimited *boot* fails in about half of the runs |
| `game` | follows the game's interval (0 -> immediate/mailbox, else FIFO) | as above |

**[measured]** (nested KWin 6.7 virtual 60 Hz output, NVIDIA 595.71, an older build, 30 fps mode): FIFO auto vsync-locked x2 gave a `wl_surface.commit` cadence of 60.00 per second with stddev 0.77 ms, i.e. every frame exactly 2 vblanks; time-paced with a forced 144 Hz hint gave 33.33 ms with stddev 0.00 on the game thread; mailbox and immediate (both available on NVIDIA Wayland) gave 33.33 ms; `unlimited` gave 123 fps. **[unverified]**: a physical output, real vblank timing, fractional scale on a real output, tearing, VRR and 120/144 Hz panels.

*Sources: src/nvn_vk_window.cpp (ChoosePresentMode); nvnvk.cpp (PresentPolicyFromEnv)*

## 9. The synthetic `--pacing-test`

`<launcher> --pacing-test` (a command-line option of the host, nvn-native; the library entry point is `NvnVk::RunPacingTest`, `src/nvn_vk_pace_test.cpp`) is a presentation test that needs **no game and no save**. It:

1. creates the Vulkan context and a standalone window with three 1920x1080 textures;
2. runs a moving pattern (vertical coloured bars, a white tick every second bar, 24 pixels per frame = 1440 px/s at 60 fps, fast enough that judder is visible) through **the very same** `Window` as the game: acquire pacing, replay-thread present queue, `Window::Present` with all policies;
3. warms up under `grid` to learn the swapchain, the display feedback and the vblank clock, then reports what it found: feedback source, whether the vblank clock locked, whether target times are available, VRR yes/no;
4. if the display is **locked** (refresh a multiple of 60 Hz) or **VRR**, there is nothing to choose and it says so; otherwise it runs `grid`, then `timed` (if target times exist), then `quantised` (if the clock is locked) for `--pacing-seconds` each (default 20 s, 2.5 s warm-up before each), one telemetry CSV per policy;
5. prints a table (frames, fps, judder %, judder % excluding frames next to a late interval, display-interval p50/p99/max, present->display latency p50/p99) and a line `RESULT: best policy on this display: <name>` plus the flag to use. The winner has the lowest judder-excluding-late (a 0.5 % tie goes to the lower latency, then to the simpler policy); it needs at least 600 frames with vblank counts to be ranked. If no display times exist it says policies cannot be ranked and to keep the default.

Options: `--pacing-test-dir DIR` (where the CSVs and `pacing-test-report.txt` go), `--pacing-seconds N`. Total run time is about 65-75 s. It sets the boot protection off for itself (the 30 fps boot grid is meant for loading only). The report text says explicitly that on a non-multiple refresh the judder counted is only the *avoidable* part (frames shown for a vblank count outside floor/ceil(refresh/60)).

Developer-only knobs for test rigs: `NVNVK_PACE_TEST_JITTER_MS` adds ready-time jitter to the synthetic game (the real game's replay work varies by about 2-3 ms); `NVNVK_SIM_VBLANK_HZ` with `NVNVK_BENCH_NOPRESENT=1` replaces the compositor by a **virtual FIFO display** (a call is picked up by the first vblank at least 0.8 ms later, one image per vblank, an [inferred] model) so the quantiser, display clock, slot waits and telemetry code run on a machine without vblanks. That validates the closed loop and the code (no hang, bounded waits, sane pattern), not the compositor.

What has been run **[measured]** (Xvfb, NVIDIA 595.91, no vblank, no compositor): the whole chain (context, swapchain, replay-thread present queue, telemetry CSV, report tool) works end to end without a game; with validation + synchronization validation 0 messages after the two fixes above; the launcher copy ran to rc = 0 on Xvfb (there the present-wait feedback reads as VRR, so nothing is "chosen" and the results were deliberately not judged). Closed loop on a virtual 144 Hz FIFO display, 20 s per policy, synthetic game with 2.7 ms one-sided ready jitter: `grid` 2.83 % of frames on a wrong vblank count (1.33 % excluding frames next to a late interval), `quantised` 0.00 % (0 of 1200 frames outside 2/3; histogram 2: 60.0 %, 3: 40.0 %); with 0.5 ms jitter both gave 0.00 % and the test's own rule picked `grid`.
That is a model display. **[unverified]**: the result on any real display.

*Sources: src/nvn_vk_pace_test.cpp, nvn_vk_pace_test.h*

## 10. Telemetry (local only)

Telemetry is **off by default**. `NVNVK_TELEMETRY=<file>` (launcher: `--telemetry [FILE]`) writes a per-frame CSV and, next to it, `<file>.summary.txt` (rewritten every 10 s and at exit). Nothing is ever sent anywhere: the layer has no network code of its own and the files stay on your disk. If you want help from someone, **you** attach the files; read them first (below).

**What a row is.** One row per game frame (one guest `nvnQueuePresentTexture`). Times are milliseconds since the first frame. Columns of the version in this tree (`telemetry_version=2`; the first 21 columns are version 1, the rest were appended and readers that go by column name are unaffected):

| Column | Meaning |
|---|---|
| `frame` | 0-based game present index |
| `t_guest_ms` | the guest called present |
| `t_layer_ms` | the replay thread started the present |
| `t_queued_ms` | just before `vkQueuePresentKHR` (empty = never presented) |
| `t_done_ms` | `Window::Present` finished |
| `t_display_ms`, `disp_src` | the frame became visible; source `pt` (present timing), `pw` (present wait) or `none` |
| `tgt_ms` | requested display time (`timed` policy only) |
| `disp_dt_ms` | time this frame stayed on screen (next display time minus this one) |
| `shown_vblanks` | `disp_dt_ms` in vblanks (empty on VRR or unknown refresh) |
| `layer_repeats` | extra presents of this frame (vsync lock) |
| `late`, `dropped` | game-late flag (guest interval > 1.25 x step), dropped flag |
| `replay_ms`, `gpu_ms`, `cpu_ms` | replay-thread time, approximate GPU time, whole-process CPU per frame |
| `guest_ms` | guest render thread: acquire return -> present call |
| `acq_wait_ms`, `pace_wait_ms` | time slept in acquire pacing, and in present pacing |
| `mode`, `policy` | present mode name, pacing label in force (`lock`, `grid`, `timed`, `quantised`, `vrr`, ...) |
| `jit_ms`, `jit_n` | Dynarmic block compile time and block count, all guest cores |
| `minflt` | process minor + major page faults |
| `bklg_ms` | guest blocked because the replay thread was behind (backlog) |
| `gwait_ms` | all guest waits on the replay thread / GPU (`nvnSyncWait`, backlog, immediate submit) |
| `shw_ms`, `shw_n` | replay thread: waits for shaders on first use |
| `upl_ms`, `upl_n` | replay thread: texture content, upload, kernel conversions |
| `stg_ms`, `stg_n` | replay thread: staging |
| `pool_ms`, `pool_n` | replay thread: memory-pool import + write-tracker registration |
| `obj_ms` | replay thread: image / view / sampler creation |
| `ring_ms` | replay thread: descriptor / upload ring and submit lock |
| `sub_ms` | replay thread: queue submit, immediate submit, host wait |
| `gc_ms` | garbage-collection thread |
| `oth_ms` | every other thread's scopes (guest threads and background workers) |

The cause columns are **deltas since the previous layer frame**. The replay thread runs behind the guest by up to the backlog, so the cause of a guest-late frame can show up one to three rows later. The first-use scope timing (two `clock_gettime` per scope) is on whenever telemetry (or `NVNVK_FIRSTUSE`) is enabled and off otherwise, so a normal run keeps the unchanged hot path; the header line `cause_columns=` says whether it was on (when it is off only `jit_*`, `minflt` and `bklg_ms` are valid).

Header comment lines (`# key=value`) carry the context: telemetry file version, start wall-clock time (with timezone offset), GPU device name and driver version number, window system (`wayland`/`x11`), the **values** of `XDG_SESSION_TYPE`, `XDG_CURRENT_DESKTOP`, `WAYLAND_DISPLAY`, `DISPLAY` and `SDL_VIDEO_DRIVER` if set, refresh hint and fitted period, swapchain size and image count, present mode, game interval, requested policy, VRR state and source, feedback source, whether target times exist. `#event` lines record swapchain recreations, policy switches, "vrr detected", and the timed-present self-check. No user name, home path, save data or game data is written by this code. Look through the header before you share a file.

**The summary file** ends with a **late-frame attribution** section (below). It also has percentiles of the display interval and of the guest present interval, a **judder %** (frames shown for a vblank count outside floor/ceil(refresh / 60), also given excluding frames next to a late interval), short/long/lost frame counts, a shown-vblanks histogram, game-late and dropped counts, present->display latency, the policy and present-mode frame counts, the five longest display intervals, and a 30 s timeline (fps, p99 display interval, judder %, replay ms, GPU ms, late %).

**Reading it.** `nvn-native: tools/telemetry_report.py FILE [--png OUT.png] [--no-plot] [--hz R] [--json]` produces a one-page text report (and a 4-panel figure if matplotlib is available, else an ASCII plot) with the same metric definitions as the C++ summary. It tolerates missing columns and a truncated last line, and analyses the layer's present intervals (labelled so) when there are no display times. `nvn-native: tools/telemetry_synth.py` generates synthetic CSVs. The Python tests are described in [testing.md](testing.md).

**Cost.** A mutex and a few hundred ns per frame; the process CPU column is whole-process, the GPU time per frame is approximate (collected lazily). The extension flags on the swapchain can change driver behaviour slightly; the present-wait feedback thread polls every 150 us.

**Late-frame attribution.** The summary ends with a section that splits the excess of every game-late frame (guest interval minus the step) into pacing / guest CPU / JIT compile / shader wait / texture upload / pool import + tracking / replay draw + submit / GPU / outside the render call, for the whole run and for every 30 s, plus whole-run totals of the cause columns. `nvn-native: tools/telemetry_analyze.py FILE` gives the same numbers (checked on a rig session) plus per-window medians late vs on time, correlations of the guest interval with each cause column, a stall table and a display-grid check; its unit test is `nvn-native: tools/test_telemetry_analyze.py` (ctest `nvn_py_telemetry` of the host). The attribution is a **heuristic**: the measured times overlap, see the comment in `nvn_vk_telemetry.cpp` and the tool's docstring. It was verified on Xvfb only (a real-display session with the cause columns has not been looked at yet). **[inferred]** from one NOPRESENT district rig session: the guest interval correlated +0.76 with `jit_ms` after the first 25 s, i.e. first-execution block compilation is the leading suspect for the slow middle minutes of a cold session; the real-session CSV recorded before the columns existed cannot confirm it.

*Sources: src/nvn_vk_telemetry.h, nvn_vk_telemetry.cpp; src/nvn_vk_window.cpp (PublishTelemetryMeta); nvn-native: tools/telemetry_report.py (docstring)*

## 11. The watchdog

A stall watchdog is **on by default** (`NVNVK_WATCHDOG=0` turns it off, `NVNVK_WATCHDOG=<seconds>` sets the threshold, default 8 s). A background thread watches the present counter. When no frame was presented for the threshold (or a trigger file appears), it writes **one** full diagnosis per stall episode to the log and to a dump file in a cache directory (`NVNVK_WATCHDOG_DIR`, default under the user cache directory; the exact location is printed in the log). The dump contains the last 64 NVN calls of every guest core, the blocking waits of the backend, every host thread's state and a symbolised backtrace, every guest thread's kernel state and saved PC/LR (through a provider the emulator registers), and the state of the Vulkan context (timeline value vs expected, pending submits, queues, swapchain, descriptor ring, shader manager, texture backing, write tracker). Hot-path cost: two relaxed stores and one clock read per NVN call, plus a slot claim per blocking wait.

It matters for pacing because (a) it is what turns "the screen froze" into something a bug report can contain, and (b) the benchmark mode without real presents (`NVNVK_BENCH_NOPRESENT`) trips it by design: one benchmark run logged a "no present for 8 s" dump while frames kept coming, which was the benchmark switch itself and not a hang. Intentional pauses suppress it. On emulator shutdown every backend wait made on behalf of a guest thread returns promptly, so a hung guest cannot keep the window from closing.

*Sources: src/nvn_vk_watchdog.h*

## 12. What is measured, what is simulated, what is unverified

| Claim | Status | Evidence / limit |
|---|---|---|
| Catch-up debt keeps the idle district on the 60 fps grid and gains about 4 fps while walking | **[measured]** | n = 3 interleaved, Xvfb district benchmark without real presents, one machine |
| The game is fixed-step: present rate = game speed | **[measured]** | game delta time read in the guest, speed ratios 1.000-1.003 where 60 fps held |
| A 144 Hz panel cannot show 60 fps without a 2/3 cadence | arithmetic | 144 / 60 = 2.4; not a measurement |
| Vsync lock on a 60 Hz output gives exactly 2 vblanks per frame (at a 30 fps game) | **[measured]** | nested KWin, virtual 60 Hz output, `wl_surface.commit` cadence |
| Present timing / present wait2 work on X11 + NVIDIA 595.91; timed presents succeed | **[measured]** | Xvfb: no vblank, no compositor |
| Display times, target times, stage queries on a **Wayland** WSI | **[unverified]** | not run |
| `quantised` removes irregular frames (0.00 % vs 2.83 % at 2.7 ms jitter) | **simulated** | virtual FIFO display driven by the real layer code; the pickup model (0.8 ms) is an [inferred] assumption |
| `grid` 12.3 % vs `timed` 2.2 % irregular frames at 144 Hz, 2.7 ms jitter, 1.5 % late frames | **simulated** | `nvn-native: tools/perf/pacing_sim.py`, parameters all inferred (0.8 ms pickup, depth-2 back-pressure, 120 ppm drift, late frames U(8,30) ms); the python port matches the C++ quantiser |
| `timed` adds latency, `quantised` adds less in one model and about the same as `grid` in another | **simulated** | matrix model (call jitter 2.7 ms): present->display latency +8.6 ms for `timed`, +5.6 ms for `quantised`; separate split-jitter model: quantised 10.3-16.3 ms vs grid 5.3 ms mean; closed loop on the virtual display: p50 4.5 ms (quantised, constant, = the 0.65 refresh lead) vs 4.2 ms (grid). The models disagree on the size: treat latency as **[unverified]** |
| VRR detection no longer fires on a fixed 144 Hz display (sustained 5 s test) | **[measured]** | replay of one real fixed-144 Hz session: 0 detections (the old heuristic: 1); synthetic fixed displays with late-frame clusters, 800 ms stalls and a 1.5 s off-grid episode: 0; unit-tested |
| VRR detection on a real VRR-**on** session | **[unverified]** | detection is tested on the `pacing_sim` model and pure-VRR synthetic data only (found after 5-6.5 s); a real VRR-on session has not been analysed |
| VRR across NVIDIA render -> AMD scanout | **[unverified]** | no primary source found either |
| The default policy choice, `grid` | decision | no policy has been shown better on a real panel |
| Real-session frame rate | **[measured]**, one session | see [performance.md](performance.md) section 2: 50.9 fps average over the first 103 s (loading included), 59.6 fps at steady state; 11.5 % judder frames, 1.98 % when frames next to a late interval are excluded; display feedback source `present_wait`, no target times |

The honest summary: the presentation code runs end to end on a software X server and against model displays, passes validation there, and the pure logic is unit-tested. **Nobody has yet shown, on a real 144 Hz Wayland display, that `timed` or `quantised` is better than `grid`**, or that VRR detection behaves in a VRR-on session. The way to close that gap is in section 13.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 13. How to validate on your own display

1. Pick your display mode (60 / 120 / 144 Hz, VRR on or off) and keep it fixed for the run.
2. `<launcher> --pacing-test` (about a minute, no game). Look at the lines about the feedback source, "vblank clock locked", target times and VRR, then the table and the `RESULT:` line.
3. A real session: `<launcher> --telemetry`, play for a few minutes, then `python3 tools/telemetry_report.py <file>` (a tool of the host tree, `nvn-native: tools/telemetry_report.py`).
4. If the test names `timed` or `quantised`, try it for real with `NVNVK_PACING=<name>` (launcher: `--pacing <name>`), then compare judder %, the p99 display interval and the late-frame share in a second telemetry session.
5. Repeat per display mode you care about. Log lines worth reading: `present timing: swapchain accepts target times`, `display feedback: ...`, `surface present timing caps ...`, `pacing policy in force`, `display feedback says the refresh is VARIABLE`, `present timing self-check`.

If you share files, attach the CSV, the `.summary.txt` and the report, after reading the header lines as described in section 10.

## 14. Developer switches (may change)

The user-facing surface is the config file and the launcher's command line (see the user docs). These environment variables exist in the layer, all verified in the sources, and may be renamed or removed.

| Variable | Effect |
|---|---|
| `NVNVK_PACING=grid\|timed\|quantised` | pacing policy (default `grid`); `NVNVK_PRESENT_TIMING=1` is the old name of `timed` |
| `NVNVK_VRR=0\|1` | force the VRR assumption (unset = detect) |
| `NVNVK_REFRESH_HZ=<hz>` | override the refresh from the window system (tests, panels that report their maximum) |
| `NVNVK_PRESENT=fifo\|relaxed\|mailbox\|immediate\|unlimited\|game\|auto` | present mode policy |
| `NVNVK_PACE_CATCHUP=0`, `NVNVK_PACE_CATCHUP_FRAMES=<n>` | catch-up pacing off / debt bound |
| `NVNVK_PACE_LEAD_MS`, `NVNVK_PACE_BUFFER_MS`, `NVNVK_PRESENT_TIMING_LEAD_MS` | lead and standing buffer of `quantised`; lead of `timed` |
| `NVNVK_BOOT_PACE_MS`, `NVNVK_LOAD_PACE_RATE`, `NVNVK_LOAD_PACE_HOLD_MS`, `NVNVK_LOAD_PACE_PSI` | boot and load protection (0 disables the corresponding rule) |
| `NVNVK_NO_ACQUIRE_PACING=1` | A/B switch: no acquire pacing at all (not for normal play: see boot race) |
| `NVNVK_GUEST_SLEEP=0\|pace\|sync\|always` | `0`: pacing and `nvnSyncWait` wait on the host thread of the emulated core instead of a guest kernel sleep; `pace` / `sync`: only that wait sleeps; `always`: no policy holds (nvn-layer.md section 9.9) |
| `NVNVK_TELEMETRY=<file>`, `NVNVK_PACING_LOG=<csv>` | telemetry CSV; the older per-present log |
| `NVNVK_BENCH_NOPRESENT=1\|<file>` | benchmark only: no acquire and no `vkQueuePresentKHR` (from the moment `<file>` exists); the frame is still blitted and the 60 fps grid kept |
| `NVNVK_SIM_VBLANK_HZ`, `NVNVK_PACE_TEST_JITTER_MS` | test rigs, see section 9 |
| `NVNVK_WATCHDOG=0\|<seconds>`, `NVNVK_WATCHDOG_DIR`, `NVNVK_WATCHDOG_TRIGGER=<file>` | stall watchdog |

*Sources: grep of `getenv` in src/nvn_vk_window.cpp, nvn_vk_context.cpp, nvn_vk_watchdog.h, nvnvk.cpp*

Credits: the policies and the display clock are this project's own work. The display-timing extensions are Khronos Vulkan extensions; see [CREDITS.md](../CREDITS.md) for the projects this fork builds on.
