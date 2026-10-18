<!--
SPDX-FileCopyrightText: Copyright 2026 nvnvk contributors
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Performance: measured numbers, conditions and honest limits

This page collects the performance numbers of the project, each with the conditions it was measured under, and says plainly what they **do not** show. It is not a promise: your machine, your display and your game dump will differ.

## 0. Read this first

**Hardware.** Every number here was measured on **one machine**: an RTX 4060 Laptop GPU (NVIDIA driver 595.x), an AMD Zen 5 laptop CPU (4 fast and 8 compact cores, 24 threads), Fedora 44. Other GPUs, other CPUs, AMD and Intel Vulkan drivers are **untested**.

**Host and game.** The numbers that need a game were measured with the za-nvn game executable: the za-nvn game repository (an example game repository) built on the reference host nvn-native. The runs were made while host and game pack were still one repository (za-nvn), before nvn-native was split out of it. The game, the scene and its measurements belong to that game repository; they are kept here because they are the only measurements of the layer under a real program.

**Two kinds of numbers, kept apart.**

| | Benchmark (sections 1, 3-5) | Real session (section 2) |
|---|---|---|
| What | a scripted scenario run on a private Xvfb display with real game code and a copy of a save | one hand-played session on the real 144 Hz Wayland display, recorded with the telemetry file |
| Presents | **none** (`NVNVK_BENCH_NOPRESENT`: the frame is still rendered and blitted, nothing is acquired or presented) | real |
| Frame cap | the 60 fps grid | the 60 fps grid, on a 144 Hz panel |
| Why | repeatable, the display cannot interfere | it is what a player gets |
| Weakness | small n, one scene, a shared machine, no real compositor | n = 1, includes loading and walking, not repeatable |

The benchmark **cannot show gains above 60 fps** (it is capped) and it is limited by the guest CPU chain (section 3), so changes that only make the graphics layer cheaper appear as CPU headroom, not as fps.

**Labels.** **[measured]** = observed, with the n and the spread given where the source has them. **[inferred]** = derived from a profile, a model or an argument. **[unverified]** = not run on the hardware that matters.

**Credits.** Part of what is measured is code derived from other projects (Eden's CPU emulation and shader recompiler, Dynarmic, yuzu's ASTC decoder algorithm); see [CREDITS.md](../CREDITS.md). The numbers are about this fork's changes on top of them.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 1. Headline numbers: the district benchmark, by version step

The benchmark scenario: boot to the in-game HUD in one outdoor district, then an **idle** window (standing still, 25-40 s depending on the round) and a **walking** window (walk forward and back, four 5 s legs, 20-32 s depending on the round). It is capped at 60 fps and runs without real presents. Frame times come from the layer's pacing log. "p99" = the 99th percentile frame time. The method is in section 5.

The build steps (each contains the previous):

| Step | Adds |
|---|---|
| **P1** | the baseline: native layer + Eden JIT + the benchmark switch (already contains the earlier replay-thread work, about -18 % replay time vs the very first build: 12.06 -> 9.88 ms/frame, n = 3-4) |
| **perf3** | in-pass occlusion/timestamp counters + hazard-driven barriers; cheaper recording on the guest threads + catch-up pacing; exclusive-monitor cache-line padding + wake-up fix |
| **perf4** | background write-tracker registration; TSO-aware JIT memory ordering |
| **perf5** | replay-thread optimisations; staging arena, garbage thread, shader bind hint; telemetry and pacing code (default off); the JIT experiments, all switched off |

### 1.1 End to end: P1 vs perf5

Interleaved pairs, **n = 3 each** (P1 runs vs perf5 runs); medians as given in the source.

| Window | Metric | P1 | perf5 | Conditions |
|---|---|---|---|---|
| idle | fps | 57.54 | **60.00** | NOPRESENT, Xvfb, n = 3, shared machine |
| idle | p99 frame / frames > 33 ms | 35.9 ms / 26 | **19.7 ms / 0** | |
| walking | fps | 50.48 | **59.76** | |
| walking | p99 / max frame | 75.7 / 118.6 ms | **25.5 / 75.4 ms** | |
| walking | frames > 50 ms | 28 | **1** | |
| walking | time spent in frames > 33 ms | 5.2 s | **173 ms** | |
| first 90 s after the rig's HUD mark | fps | 44.95 | 50.39 | includes the loading card (the mark fires early), see 1.3 |
| first 90 s | p99 / max | 82.4 / 2460 ms | 55.4 / 1188 ms | |
| first 90 s | frames > 50 ms / time in slow frames | 224 / 26.9 s | 51 / 16.9 s | |
| per frame (idle / walking) | replay thread | 9.83 / 10.86 ms | 8.63 / 7.48 ms | |
| per frame (idle / walking) | GPU | 7.10 / 7.34 ms | 6.66 / 6.37 ms | |
| per frame (idle / walking) | guest cores, 3 summed | 33.7 / 42.3 ms | 32.1 / 35.0 ms | |

Which step caused which part is **[inferred]** from the earlier measurement records, not separated in this run: the P1 -> perf5 step is mostly the perf3 and perf4 work (catch-up pacing, write-tracker prewarm, TSO JIT); the perf5 round adds the replay-thread part.

### 1.2 Step by step (each against its predecessor)

These come from **different sessions** with different n, so the rows are not additive.

| Step | Window | Predecessor | New | n, conditions |
|---|---|---|---|---|
| P1 -> perf3 | idle fps | 56.92 mean (median 58.28; runs 53.87-58.60) | **60.00** (59.99-60.00) | n = 3 interleaved; the third baseline run (53.87) was a loaded outlier |
| P1 -> perf3 | idle p99 | 35.5 ms | 17.8 ms | |
| P1 -> perf3 | walking fps | 51.86 | **56.13** (+8 %) | spread about 3 fps per arm: **indicative** |
| P1 -> perf3 | walking p99 | 75.3 ms | 70.6 ms | hitch-dominated; **not separable** at n = 3 |
| perf3 -> perf4 | walking fps | 56.49 | **59.50** | n = 3, not strictly interleaved (one run was re-queued) |
| perf3 -> perf4 | walking p99 / max | 74.9 / 127.4 ms | **27.4 / 82.3 ms** | |
| perf3 -> perf4 | walking frames > 50 ms | 25 | **1** | the write-tracker change alone measured 24 -> 3 (section 4) |
| perf3 -> perf4 | idle fps | 59.98 | 60.00 | both at the cap |
| perf4 -> perf5 | fps, idle and walking | 60.00 / 59.25 (55.5-59.6) | 60.00 / 59.54 (59.0-59.6) | **no fps change**: capped and guest-bound |
| perf4 -> perf5 | **replay thread**, idle / walking | 9.37 / 9.59 ms per frame | **7.94 / 7.52** (-15.3 % / -21.6 %) | n = 5 interleaved, medians |
| perf4 -> perf5 | per-draw replay cost, idle / walking | 5.17 / 5.68 us | 4.36 / 4.44 us | |
| perf4 -> perf5 | tails (p99, frames > 50 ms) | walking 28.0 ms / 2 | 27.8 ms / 2 | equal within the run-to-run spread |

The detailed perf4 -> perf5 table (medians, range in parentheses):

| Window | Arm | fps | p95 / p99 | max | frames > 33 / > 50 ms | guest cores (3) ms/frame | replay ms/frame | GPU ms/frame |
|---|---|---|---|---|---|---|---|---|
| idle (1322 frames) | perf4 | 60.00 | 16.7 / 18.0 | 23.5 | 0 / 0 | 29.6 (28.2-31.8) | 9.37 (9.34-9.40) | 6.63 |
| idle | perf5 | 60.00 | 16.7 / 19.3 | 22.2 | 0 / 0 | 31.9 (28.0-32.0) | 7.94 (7.21-8.52) | 6.67 |
| walking (about 1700 frames) | perf4 | 59.25 (55.5-59.6) | 20.8 / 28.0 | 74.3 | 7 / 2 | 35.9 (33.7-36.8) | 9.59 (9.46-10.29) | 6.34 |
| walking | perf5 | 59.54 (59.0-59.6) | 20.3 / 27.8 | 77.4 | 5 / 2 | 35.6 (33.7-38.8) | 7.52 (7.47-7.64) | 6.36 |

Reading: the guest-core CPU is **not separable** (idle spread of +-8 %). The loading-card improvements the staging-arena and garbage-thread changes were designed for were **not reproduced** in this round's first-90-s window (frames > 50 ms 55 -> 49, time in slow frames 17.9 -> 17.2 s, inside the spread; the max frame 850 vs 1159 ms is one outlier run each side).

### 1.3 A warning about the "first 90 s" rows

The old rig's "HUD mark" fires before the real HUD, so a "first 60/90 s after the HUD" window is in fact **the loading card plus the start of the district**. After the real HUD the district already ran at 59-59.5 fps (max frame 75-92 ms) in the run that found this. Treat the first-90-s rows as "loading + start", not as district performance.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 2. Real-session telemetry (one session, kept separate on purpose)

One hand-played session recorded with the telemetry file, on the **real display: Hyprland, a fixed 144.004 Hz panel, compositor VRR off**, real presents. This is **n = 1**, it includes loading and walking into new areas, and the build is not recorded in the source note (a perf5-lineage build with the pacing code, **[inferred]**). It is not comparable with the benchmark above.

| Window | fps | late % | excess time of late frames | frames > 100 ms |
|---|---|---|---|---|
| 0-15 s (loading) | 23 | 72 | 9420 ms | 25 |
| 15-30 s | 57.8 | 7.5 | 825 ms | 0 |
| 30-60 s | 54.3 | 13 | 2419 ms | 0 |
| 60-90 s | 54.3 | 11.5 | 2665 ms | 3 |
| 90-103 s (steady state) | **59.6** | 1.6 | 180 ms | 0 |

* **Average over the first 103 s: 50.9 fps** (loading and walking included). **Steady state (90-103 s): 59.6 fps**, p99 27.7 ms, GPU 5.3 ms, replay 6.8 ms per frame.
* **The late frames are guest-CPU frames, not layer frames.** Correlation of the guest present interval with the guest call time was 0.97-0.98 (with replay 0.19, GPU 0.26, acquire wait -0.07, pace wait -0.17). A late frame has a guest call of 22-25 ms versus 15-16 ms on time, while replay (+0.6 ms) and GPU barely move and the layer's pacing waits are 0. In the bad 5 s stretches the process used 3.3-3.5 cores against 2.65-2.8 in the good ones.
* **Why the guest is slower in those minutes is a hypothesis [inferred]:** Dynarmic translating guest code the process runs for the first time (the JIT cache is empty at every launch). Older Xvfb sessions showed 0.5-0.7 core of compile time in the first 30 s and bursts later; the session had no JIT column, so this could not be checked. Smaller side loads were visible: 46 shader draw waits totalling 841 ms (max 79 ms) and 166 newly translated shader variants.
* **Loading (first 15 s):** about 4 fps of the game's own loading-card cadence, plus real stalls of 805 ms at 8.2 s (process CPU 815 ms in that frame, replay 0.3 ms, GPU 2.4 ms: CPU-bound, not blocked) and 444 / 409 / 312 / 306 ms at 9.2 / 7.8 / 12.2 / 14.3 s.
* **Judder:** 11.5 % of frames (589) were shown for a vblank count outside 2 or 3; 1.98 % when frames next to a late interval are excluded. The 2/3 pattern itself is physical (see [pacing.md](pacing.md)). Display feedback was `present_wait` without target times; present call -> display latency p50 9.3 ms, p99 21.2 ms.
* **Conclusion the note draws:** the 50.9 fps average is **guest-bound** (three Zen 5 cores of JIT), not display-bound, and the pacing policy itself is fine; the late intervals are lateness.

**[unverified]:** any per-cause breakdown on the real display. The newer telemetry columns (JIT compile time, page faults, shader and upload scopes) were only checked on Xvfb; a real session with them has not been analysed.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 3. Where the time goes

**The district at 60 fps is limited by the guest CPU chain, not by the GPU, the replay thread or sync waits.** This was measured on the P1 build (the idle window, 1146 frames, 17.45 ms per frame = 57.3 fps) with the wait log of the critical path:

| Chain segment (ms of 17.45 per frame) | |
|---|---|
| Main thread compute | 4.17 (23.9 %) |
| Job thread 1 compute | 3.90 (22.3 %) |
| Job thread 2 compute | 3.76 (21.6 %) |
| Render workers 0 / 1 / 2 compute | 1.81 / 1.27 / 0.86 |
| Wake-up latency (futex waits) | 1.28 |
| **External: waiting for the layer** (GPU / replay / fence) | **0.22** |

Chain compute 15.96 ms + wake 1.28 ms = 17.24 ms > 16.67 ms: about 3-4 % over the budget in idle, and 8-12 % over while walking. The GPU (7.1 ms per frame) and the replay thread (10.0 ms, about 55 % duty on its own thread) both overlap the next frame's guest work. The three guest cores were 70-80 % busy; parallel efficiency 2.34 of 3 usable cores.

What the chain is made of:

* **The guest code is memory-latency bound, not code-generation bound [measured, one profile]:** IPC **0.84**, **41.5 %** of all guest-core samples are retire stalls right after a guest data load (the game's own pointer chasing: cache and TLB misses), about 8.2 L1D fills from beyond L1 per 1000 instructions, about 1.0 page walks per 1000 instructions (about 3 % of cycles). The JIT-controllable glue (dispatch stubs 5.7 %, block entry about 11.5 %, halt checks 2.75 %) is worth 1-3 % per candidate. The profile is flat: the hottest guest function is 2.1 % of translated samples; there are no copy/spin loops.
* **Guest-core host time (idle, 997 Hz profile):** translated guest code **81.6 %**, the NVN layer handlers 7.3 %, libc 5.9 %, vDSO clock reads 1.4 %, kernel/scheduler/host hooks 1.2 %, Dynarmic compile and runtime 1.2 %, software-FP fallbacks 0.9 %. The kernel emulation is **not** a lever: 475 supervisor calls per frame cost 0.48 ms per frame in total.
* **The layer on the guest chain:** about 12 % of the guest time was the layer itself (4.7 ms per frame of NVN handler time summed over the render workers) before the recording work; the game makes about 10 300 NVN calls per frame, and the host-call envelope alone costs about 0.16 us per call (1.6 ms per frame summed, about 0.6 ms on the chain).
* **The replay thread** is memory-latency bound in our own code: the driver is only 14.7 % of it; about 15 % are write-combining stalls after descriptor writes into the BAR-mapped ring and about 16 % cache misses on the command stream (7 MB of commands per frame). It runs about 5.4-5.8 us per draw with about 1800 draws per frame in the district.
* **The GPU** takes 6.3-7.1 ms per frame in the district (after the barrier work: 5.27 ms inside passes + 1.19 ms in 77.6 gaps of about 15 us). Clocks were 1.08-1.41 GHz at about 17 W with no throttling; SM utilisation 31-41 %. It is hidden behind the guest chain. Dynamic resolution is **not a factor** here: with it forced off the GPU time was 6.98 vs 7.1 ms.
* **Ranked, district at 60:** 1. the guest chain (96 % of the budget); 2. walking spikes (guest asset streaming and, before the write-tracker fix, replay-thread first-use work); 3. replay (hidden, would become the limit if the chain dropped below about 11 ms); 4. GPU (43 %, hidden); 5. sync waits and acquire pacing (1-6 %); 6. present (0 with NOPRESENT; real presents 0.08 ms in one log).

**Honest limits.** Profiles are single runs on a shared machine; the chain split is from one wait-log run (w1); the IPC and stall shares are from one idle profile (pJ0/pA1); the percentages of "what kind of function" are static instruction mixes, not time-weighted. The "chain was 3-4 % over budget" statement is for the P1 build; the later steps shortened the chain (section 4) and the idle district now holds the cap.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 4. What worked, and what did not

### 4.1 Worked (kept)

"Not separable" means the effect is smaller than the run-to-run spread of the same configuration; it is never rounded up into a gain.

| Change | What it does | Result | n and conditions |
|---|---|---|---|
| **Hazard-driven barriers + in-pass counters** (perf3) | occlusion/timestamp counters recorded inside the render pass instead of a pass break + full barrier; barriers only where a hazard exists | per frame: passes **161 -> 86**, `vkCmdPipelineBarrier2` calls **305 -> 141**, full (ALL_COMMANDS) barriers **255 -> 32**; GPU time 7.62 -> 6.74 ms (idle), 7.50 -> 6.12 ms (walking); replay 10.94 -> 9.77 ms | structural counts are deterministic; time figures n = 2 new vs 5 old. **The fps change is NOT significant** (the old arm alone spans 44-57 fps). Sync validation: 0 hazards; 29 unit checks pass. Cost: a counting interval with draws in 2+ passes reads "visible" instead of the exact sum (about 1 of 80 reports per frame) |
| **Cheaper recording on the guest threads** (perf3) | sharded reader locks, per-thread command-buffer cache, inline state blobs, striped handle table, list destruction on the replay thread, cheaper host call | NVN handler own time **4.33 -> 2.61 ms per frame** summed over the render workers (about 1.48 -> 0.92 ms on the chain, an estimate) | wait-log runs of about 1000 frames each, idle; structural counters unchanged. By itself idle 57.8 -> 59.2 fps and p99 36.5 -> 21.5 ms, n = 3, ranges overlap by one baseline outlier |
| **Catch-up pacing** (perf3) | see [pacing.md](pacing.md) | walking **52.58 -> 56.59 fps** (+7.6 % game speed), idle p99 36.5 -> 21.7 ms | n = 3 interleaved, no overlap of the walking runs (52.2-52.9 vs 55.4-56.7) |
| **Exclusive-monitor padding + notify after unlock** (perf3) | the 3-4 cores' exclusive-monitor slots shared one cache line and every `ldxr` wrote it; padded to one line per core; the woken core no longer blocks on the mutex the notifier still holds | idle 55.62 (51.55-58.00) -> **59.16** fps, late frames 7.7 % -> 1.45 %; walking 51.32 -> 53.57 fps | n = 3 baseline vs 1-2 runs per arm, on a loaded machine (the baseline alone spans 6 fps). The padding alone (one run) gave most of it. **Indicative, not precise** |
| **Background write-tracker registration** (perf4) | every walking spike was `WriteTracker::Register` for a newly used texture pool on the replay thread (25-68 ms per job); moved to a worker thread | walking: frames > 50 ms **24 -> 3**, p99 66.3 -> 29.3 ms, time in frames > 33 ms 2205 -> 389 ms (-82 %), fps 56.92 -> 58.99 | n = 3 interleaved, medians. Side effect: the tracker holds about 65 % more ranges (1112 -> about 1870 live, 0 refused, limit 65 536) and an extra thread costs about 1.9 ms per frame (+0.16 cores) |
| **TSO-aware JIT memory ordering** (perf4) | ARM acquire loads emitted as a plain `mov` instead of `xor; lock xadd`; `DMB ISH` as `lock or [rsp],0` instead of `mfence` (17.5 ns -> 4.05 ns); `DMB LD`/`ST` emit nothing; `STLR` still a full barrier | own A/B (n = 3): walking guest CPU **-11.9 %** (37.17 -> 32.76 ms/frame), +1.6 fps, idle -1.7 % | **Not reproduced separably in the later gate:** -3.5 % idle / -3.8 % walking, run-to-run spread +-4 ms (n = 3). Treat it as a small gain of 3-12 %. Backed by a litmus test (section 6.1 of [testing.md](testing.md)) and clean boots, not just an argument; x86 cannot show most reorderings, so the litmus test has limited detection power (see there) |
| **Replay-thread optimisations** (perf5) | descriptor sets built in thread-local scratch and copied whole into the write-combined ring, a per-submission descriptor-set memo, prefetch of the command stream, fewer `shared_ptr` copies, skipped redundant state setup | replay thread **-15.3 % idle / -21.6 % walking** (9.4 -> 7.9, 9.6 -> 7.5 ms per frame) | n = 5 interleaved. **fps unchanged** (capped). The design estimate was -25 to -40 %: **not reached**. Checks: 1.4 M descriptor-set verify checks 0 mismatches, 87 400 texture content checks 0 stale |
| **Staging arena, garbage thread, shader bind hint** (perf5) | sub-allocated staging buffers; destroy-lists freed on a thread; a shader variant queued when the program is bound | in the original run: loading job staging 572 -> 3 ms, a 898 + 338 ms loading frame -> 366 ms, replay-thread garbage collection 336 events / 1346 ms -> 0, warm shader draw waits 5 (21 ms) -> 0 | **n = 1** in the original run; **not reproduced** in the n = 5 perf5 A/B. Verdict: safe, **not proven useful** |

### 4.2 Tried, not kept (nothing in the release tree)

These changes were built and measured and either showed no gain or were never worth their risk. Their code lives on archive branches (`nvn-jitE`, `nvn-thpF`) and is **not part of the release tree**. They are listed so that nobody repeats the experiments blindly.

| Experiment | Result | n and conditions |
|---|---|---|
| **Huge pages for guest memory** (several routes, rootless included) | **no measurable gain.** Only 13-17 % of the 2.7 GB guest memory is huge-page-shaped (odd-sized, 4 KiB-granular guest allocations and write-tracker islands); about 90 % of fault-time allocations fall back. Collapse engaged 176-315 MiB (page walks -9..-24 %, L2 dTLB misses -17..-40 %, RSS -226..-296 MiB) but **IPC changed by -0.3..+2.4 %** (noise +-2 %) and guest-core ms/frame stayed inside the +-10 % run-to-run range | n = 1-5 per arm, one scene, Xvfb; the system-wide `shmem_enabled` route was never measured (it needs root and stayed `never`) |
| **JIT code-quality switches** (forward direct links, lean frame, compact link stubs, block alignment, dispatch-table huge pages) | nominal guest-core change -3..-14 %, but **not reproducible across windows and combinations** (forward links alone -13.5 % idle / -4.1 % walking; lean frame alone -8.4 / -10.9 %; all three together -2.9 % idle). The effect is no larger than the baseline's own sd (about 6 %, n = 12 baseline runs) | n = 3-4 per arm; fps and p99 identical to baseline (capped scene). **Block alignment crashed the process within 2 s of launch, 3 of 3 runs.** A differential test (below) showed one unexplained 19 + 2969-mismatch batch for the compact-links arm that did not repeat in two reruns |
| **TSC-based wall clock** (Eden falls back to `steady_clock` on AMD because CPUID leaf 0x15 is absent) | flat (+1.3 %, noise); the vDSO share of the guest cores is 0.14-0.18 % either way | n = 2 |
| **Host core pinning** (taskset / affinity of the guest threads) | no pinned variant beat the unpinned baseline; the all-fast-logical-CPU mask was clearly worse (idle 43.7 fps; two hot threads on one core's SMT pair); 1:1 on fast cores 57.2 / 47.7 fps vs unpinned runs 57.5-58.9 / 49.9-52.5 | one run each; the unpinned baseline alone spans 52-59 fps. Needs an idle machine and n >= 5 to say more |
| **`Accurate` CPU accuracy** | **+65 % guest CPU** (19.2 / 18.2 / 18.2 vs 11.2-11.6 / 10.2-10.6 / 10.1-10.5 ms per core), idle 38.7 fps, walking 36.6; in a station scene +43 % (37.0 vs 25.8 ms) and still 59.7 fps because that scene is not CPU-bound at 60. **Never use for play.** It is the exclusive-monitor spin lock plus exact FP | n = 1 each |
| **`Unsafe` CPU accuracy** (reduced-error FP estimates, inexact NaN) | not separable from noise (idle -0.9 %, walking worse in one arm; -9 % in an n = 1 station cell); FRECPE/FRSQRTE low bits and NaN payloads differ from the ARM reference, a risk for physics-like code. Kept `Auto` | n = 1-2 |
| **Idle-spin before sleeping** (poll 60 us for a wake-up) | caught 73-79 % of wake-ups (a sleeping core's median wake latency is 2-4 us; caught ones took 1.4 us) but **no fps gain** and +4-5 % process CPU: removed from the defaults, then from the tree | n = 2 |
| **A 4th guest core** | boots, no gain (the Main -> Job -> Job relay is serial) | n = 1 |
| **Draw cache** (reuse of resolved programs, texture preparation and stage descriptor sets) | proven exact (4.59 M and later 7.46 M verify checks, **0 mismatches**; a deliberately broken mutant was caught: 1.88 M of 4.16 M mismatches) but **no speed gain**: 5.34 us (on) vs 5.38 us per draw (off); it hit 21 % of draws and 14 % of stage sets. Off by default; the code was still in the tree this page was written against, as an opt-in self-check mode | n = 2 per arm |
| **Rejected by analysis, never implemented:** parallel replay, draw merging, a global descriptor table | parallel replay: the parallelisable part is at most 25 % of replay minus secondary-buffer overhead; draw merging: only about 14 % of consecutive draws share all stage sets; global descriptor table: at most about 0.5 ms for a large risky change | [inferred] from profiles, not measured |
| **Exact AVX-512 FRECPE/FRECPS or NaN-lane-aware FMA paths** | upper bound 0.8-0.9 % of the guest cores (software-FP fallbacks); not implemented | [inferred] |

**The differential test** behind the JIT switches ran 3 000 functions of the game's main module with 3 seeded random inputs each (8 996 cases; registers, FP/vector state and written memory hashed) through a fresh Eden-configured JIT per case. Baseline against baseline reruns, lean frame, forward links, and lean + forward + compact links together: 0 register and 0 memory mismatches, 8 347 identical cases each (649 cases timed out in every config). Compact links alone showed one batch with 19 register/status and 2 969 memory-only mismatches that did not repeat in two reruns; the same signature had appeared once in an earlier batch of a different config. It looks like a flake of the test rig or the host state, **but that is not proven**, and it is one more reason the switches stayed off. (The test needs the game's code, so it is a maintainer-only procedure.)

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 5. How it was measured, and the caveats

**The rig** (it is not in the release repo: it needs a game dump and a save, see [testing.md](testing.md) for what can be reproduced without them):

* A **private Xvfb display** and a **private profile** under a scratch directory, one game instance at a time, the NVIDIA Vulkan ICD only. It never touches the user's own display or save.
* A **throwaway reflink copy of a save** per run (deleted afterwards), a warm shader cache copied per run.
* A scripted session: title screen (recognised by an SSIM template) -> Continue -> in-game HUD (SSIM template again) -> a marker that switches presents off -> a settle period -> the **idle** window -> the **walking** window (key presses). Each window starts 3 s after the marker.
* Counters: the layer's per-second performance log and its per-present pacing CSV (frame times), a per-thread `schedstat` sampler of the guest cores, optional wait-log and GPU-timestamp profiles. **Guest-core ms/frame** = summed run time of the three guest core threads per presented frame (the replay thread's prewarm worker not included).
* **Interleaved A/B**: runs of the two arms alternate (A B A B ...) so that slow drift of the machine hits both. Medians and ranges are reported.
* **Guards:** a run starts only if CPU and IO pressure (PSI `some`, 10 s average) are below 8 %, at least 10 GB of memory are free and the load is below 3; a watchdog kills a run if the pressure stays above 20 % for 15 s or memory pressure/availability gets bad. The kernel log is checked between runs. In the series described here the pressure never tripped (PSI maxima: cpu 0.84-1.4, io 0.88-2.38).
* The benchmark switch (`NVNVK_BENCH_NOPRESENT`) removes the X11 present copy. At the moment it switches on the layer logs three `WRITE_AFTER_PRESENT` validation hazards (one per swapchain image): an artefact of the switch, not of any change measured.

**Caveats, all of which apply to every row above:**

1. **n is small**: 3 in most A/B pairs, 5 in the last one. The identical configuration spans 52-59 fps and 10.4-14.5 ms of guest time per core and frame between runs, which is larger than most effects.
2. **One scene**: one outdoor district, idle and walking. Station, menus, battles, city streaming are not benchmarked.
3. **One machine** (section 0), **shared**: other work ran on it, so the guards and the interleaving are the only protection.
4. **Capped at 60 fps**: replay-thread savings show as headroom (relevant on a slower GPU/CPU or at a higher cap), not as fps. 
5. **Guest threads ran at nice 10** in the rig (the scope's `RLIMIT_NICE`); in a normal desktop session Eden asks for a higher priority (nice -10 with the usual limit). The effect of that was not measured.
6. **SSIM is not discriminating at frame level** in this scenario (the same binary compared with itself gives 0.83-0.98 because the end frame depends on where the scripted walk ended and on animation phase), see [testing.md](testing.md).
7. **Xvfb has no real vblank and no compositor**: it cannot show present behaviour, and its software present path is GPU/present-bound (about 25-30 fps with real presents).

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 5b. Cost of the host/library boundary

`tests/bench/bench_call_boundary.cpp` (configure with `-DNVNVK_BUILD_BENCHMARKS=ON`, target `bench_call_boundary`) times `NvnVk::Call` over a fixed pattern of 10 300 calls (one frame's worth) spread over all 535 catalogue functions, with trivial handlers. **[measured]** in the build tree of the za-nvn game executable (nvnvk as a subdirectory of the host, Release, the NVIDIA machine, 3 runs, best round of 5 each; the spread between runs is about +-1 ns):

| What | ns per call |
|---|---|
| dispatch only (function-pointer slot) | 1.05 |
| `Watchdog::CallScope` + dispatch | 17.5 (16.4 beyond dispatch) |
| full `NvnVk::Call` | 18.5 to 20.3 (1.0 to 1.8 beyond the watchdog scope) |

The watchdog's call ring costs about 15 to 17 ns per call (one `steady_clock` read); that cost existed before the library split. At 10 300 calls per frame it is about 160 to 175 µs, roughly 1 % of a 16.7 ms frame. Everything else `Call` does (shutdown gate, per-core counters, first-call bookkeeping, the crit-trace and timeline switches) adds 1 to 2 ns, about 10 to 20 µs per frame. The public entry is a plain function call: the only virtual calls are the `CallContext` accessors, and handlers are plain function pointers (the earlier `std::function` slots are gone).

Limits: a **fixed** pattern is a lower bound (no cache misses from varied access), handlers are trivial, and this is a micro-benchmark. Obvious follow-up, not done: replace the 15 ns clock read by a cheaper timestamp.

**Whole game, before and after the split [measured].** NOPRESENT district benchmark (idle 25 s, walking 32 s), the pre-split binary (nvn-rel0) against the split build, n = 5 each, interleaved (one extra pre-split run was dropped: it hit the loading-card hang of section 7 before the window started), medians [min..max]:

| window | arm | fps | p99 frame ms | replay ms/frame | time inside NVN calls, 3 guest cores, ms/frame (waits included) |
|---|---|---|---|---|---|
| idle | before | 60.00 [55.68..60.00] | 16.7 [16.7..28.8] | 7.46 [7.08..8.47] | 5.2 [4.6..5.4] |
| idle | after | 60.00 [59.95..60.01] | 16.8 [16.7..23.1] | 7.21 [7.05..7.35] | 5.4 [5.2..5.5] |
| walking | before | 59.42 [55.71..59.73] | 26.7 [25.6..29.9] | 7.45 [7.36..8.14] | 4.8 [4.6..5.0] |
| walking | after | 59.60 [59.50..59.70] | 25.9 [24.0..27.1] | 7.42 [7.33..7.46] | 4.8 [4.7..4.9] |

Parity: no regression beyond the run-to-run spread (the idle "time inside NVN calls" median is 0.2 ms higher with overlapping ranges; walking is equal). This A/B caught one real regression of an earlier build of the split: the library target had been given `-fPIC`, which made the time inside NVN calls 0.3 ms per frame higher (+4 to 7 % per call); the library now follows the parent's `CMAKE_POSITION_INDEPENDENT_CODE` instead of forcing it. Keep the compile flags of moved code identical when moving sources between targets.

## 5c. Release 0.3.0: the first title against 0.2.0, and the second title

**First title (za-nvn 0.2.1 on 0.3.0 vs za-nvn 0.2.0 on 0.2.0), district benchmark** **[measured]**: 960x540, no presents,
interleaved, each build with a warm shader cache of its own translator version (0.3.0 uses translator version 3, so 0.2.0's cache
is not reused: a cache written by 0.2.0 makes the first runs of 0.3.0 translate in the background, which is not a parity run).
Medians [range]:

| Window | Metric | 0.2.0 (n = 5) | 0.3.0 (n = 6) |
|---|---|---|---|
| idle | fps | 59.87 [56.62..60.00] | 59.97 [41.54..60.00] |
| idle | p99 frame | 21.0 ms | 21.0 ms |
| idle | replay thread / GPU per frame | 7.83 / 6.62 ms | 7.68 / 6.63 ms |
| walking | fps | 58.99 [57.27..59.68] | 59.22 [52.64..59.88] |
| walking | p99 frame | 28.2 ms | 25.3 ms |
| walking | replay thread / GPU per frame | 6.90 / 6.13 ms | 7.00 / 6.22 ms |
| walking | process CPU per frame | 45.2 ms | 45.1 ms |

**Parity.** An earlier series (n = 4 each) had shown 0.3.0 walking at 55.3 fps against 59.6; the larger series does not repeat
it, and the low runs of both series are explained by the host, not by the layer:

* Two low 0.3.0 runs (51.2 and 52.6 fps walking) each had one 5-6 s stretch where the emulated cores and the replay thread all
  ran about 35 % slower at the same CPU time per second and the same draw count per frame: less work done per CPU second, the
  signature of slower cores, not of more layer work. Across 10 runs sampled once a second, the walking frame rate of a run
  tracked the share of those four threads placed on the CPU's 4 fast cores rather than its 8 compact cores (correlation 0.95,
  both builds; the two lowest 0.2.0 runs had the fewest fast-core samples) **[measured]**; that the placement causes the spread
  is **[inferred]**.
* One 0.3.0 run had a 13 s draw wait for a shader and later a 29 s stall: the layer's shader workers and its replay thread were
  blocked in the kernel waiting for a filesystem transaction (the game's process runs at the lowest I/O priority on a shared
  machine); a 0.2.0 run had the same kind of stall.
* The 0.3.0 changes that could have cost time on this title were checked on the runs: the number of shader variants is the same
  as 0.2.0 (the alpha-test specialisation creates none here), there are no draw waits for shaders outside such stalls, the
  draws per frame are the same, and the descriptor rebinding after texture upload kernels runs only when a kernel was recorded
  (about 1 300 texture uploads in a whole run).

**Second title (eow-nvn 0.1.0)**: gameplay, the layer against Eden's own GPU path in the same binary, 3 runs per path, empty
caches at start, Xvfb at 960x540, standing still 50-110 s and walking 118-235 s after launch **[measured]**: standing still 48.8
[46.8..49.1] vs 42.2 [41.9..44.9] fps, walking 45.2 [43.9..49.4] vs 41.6 [41.6..44.6] fps; process CPU per frame 30.8 vs 32.6 ms
(standing) and 34.5 vs 34.1 ms (walking). Neither path reaches the game's 60 fps target; the layer's own work is about 1.3 ms of
replay and 6-7 ms of GPU per frame, so the limit is the emulated CPU **[inferred]**. Frame intervals come from different sources
on the two paths (the layer's telemetry vs Eden's compositor), so only fps and CPU per frame are compared. n = 3 is small: this
is not a claim that the layer is faster in general.

## 5d. Release 0.4.0: guest kernel sleeps (the first title against 0.3.0, the second title's movies)

0.4.0 lets the acquire pacing (waits longer than one 60 Hz period) and `nvnSyncWait` sleep the guest thread in the emulated kernel
instead of holding its emulated core, with a per-thread policy that keeps a thread's waits on the host while its sleeps resume late
([nvn-layer.md section 9.9](nvn-layer.md#99-blocking-waits-and-the-guest-scheduler)).

**First title (za-nvn 0.2.2 on 0.4.0 vs za-nvn 0.2.1 on 0.3.0), district benchmark** **[measured]**: 960x540, no presents, warm caches,
interleaved, n = 4 per arm (walking: 4 runs of 0.3.0, 3 of 0.4.0). Medians [range]:

| Window | Metric | 0.3.0 | 0.4.0 |
|---|---|---|---|
| idle | fps | 59.93 [57.17..60.01] | 60.00 [59.99..60.00] |
| idle | p99 frame | 21.1 [20.6..28.3] ms | 20.3 [19.5..21.3] ms |
| idle | frame intervals > 1.25 frames | 2.48 [0.78..10.45] % | 0.56 [0.20..3.92] % |
| walking | fps | 59.57 | 59.70 |
| walking | p99 frame | 24.9 ms | 24.5 ms |

**Parity** (the 0.3.0 range includes one run with a host stall). The first version of the change slept in every wait and kept the
frame rate but made 28-35 % of the idle frame intervals late; the policy and the one-period limit for pacing sleeps removed that.
20 boots with empty caches: no early-boot crash; 19 reached the district 12.5-16.6 s after Continue, one was in a slow-load stall
(seen on 0.3.0 as well) when its run ended.

**Second title (eow-nvn 0.2.0)**: title movie frames rendered in the first 28 s 921 vs 938 on Eden's own GPU path (0.3.0: none), SSIM
against that path 0.986; gameplay against 0.3.0, standing still, n = 2 per arm: 48.3 / 46.6 vs 48.9 / 46.6 fps, CPU per frame 30.7 /
33.2 vs 31.2 / 33.0 ms: parity **[measured]**.

## 5e. Release 0.4.1: background file writers (the first title against 0.4.0)

0.4.1 moves every file write (shader-cache records, `used.list`, summaries, telemetry, dumps, logs) to bounded background writer
threads ([shader-translation.md section 10.4](shader-translation.md), [dev-switches.md](dev-switches.md)); the host (nvn-native 0.3.1)
does the same for its logger.

**First title (za-nvn 0.2.3 on 0.4.1 vs za-nvn 0.2.2 on 0.4.0), district benchmark** **[measured]**: 960x540, no presents, warm caches,
interleaved, n = 3 per arm. Medians [range]:

| Window | Metric | 0.4.0 | 0.4.1 |
|---|---|---|---|
| idle | fps | 60.00 [57.29..60.00] | 60.00 [60.00..60.01] |
| idle | p99 frame | 21.2 [19.6..27.9] ms | 21.2 [21.1..21.3] ms |
| idle | GPU / guest per frame | 6.71 / 16.66 ms | 6.67 / 16.65 ms |
| walking | fps | 59.78 [59.23..59.79] | 59.12 [58.86..59.83] |
| walking | p99 frame | 24.5 [24.3..26.0] ms | 23.8 [22.2..27.3] ms |

**Parity** (walking windows are 24-27 s; the ranges overlap). In normal conditions nothing was dropped: 0 telemetry rows, 0 shader-cache
stores, 0 log lines; shader-cache loads (with `O_NOATIME`) took at most 31 ms. In one of these runs a single diagnostics write took
7.1 s on the host's btrfs file system (host pressure was not recorded for that run): the writer absorbed it, and the frame rate of that
run is inside the range above; before 0.4.1 that write ran on the present path. Reproduction of the field freeze (empty cache,
`NVNVK_TEST_STORE_DELAY_MS=15000`): with `NVNVK_ASYNC_IO=0` the title is never
reached in 150 s and draws wait 15 s; with the writers the district is reached A+13.5 s after Continue as usual.

## 6. What is not verified

* **The real Wayland 144 Hz display**: the pacing policies, target times, display times, VRR detection and catch-up pacing under real presents are **[unverified]**; only one real session has been recorded (section 2).
* **A cold shader cache**: all benchmark runs used a warm cache (a cold one only changes loading, and no cold-cache A/B with n >= 3 exists). The shader bind-hint effect on a cold cache was **not measured**.
* **Other GPUs**: AMD and Intel Vulkan drivers are untested for this layer. The one trial on the integrated AMD GPU (RADV) rendered nothing usable in an early round because of a layer feature gap (about 4500 unimplemented NVN calls per 5 s); that was before many later fixes and has not been repeated.
* **Other CPUs**: everything is Zen 5. The TSO-aware memory-ordering change was only tested there (the litmus tests pass; x86 cannot exhibit message-passing, load-buffering or IRIW reorderings, so those only show the JIT introduces none of its own).
* **Long sessions**: sessions of 100 s to a few minutes only; no endurance run, no restart-after-play.
* **Other scenes**: station and menus under validation were run only in some rounds; battles, wild zones, cutscenes with audio are not benchmarked.
* **Audio sync** at 60 fps is untested (dummy audio device in the rigs).
* **Pixel equivalence of motion**: popping cannot be judged from stills; only stills were compared.

## 7. The loading-card hang (about 1 in 18 boots, not our bug)

After pressing Continue the game occasionally never gets past its loading phase: the screen stays on the loading card, or shows a black 3D scene with an in-game tutorial overlay, and presents keep going. The behavioural description is in the game's repository (za-nvn: `docs/re/loading-hang.md`); this section only gives the counts. A three-arm control compared the project's build, an earlier installed build and **unmodified Eden** (own GPU path) with the same scripted boot (title -> Continue -> in-game scene within 90 s; hang = no scene in 90 s and the end screen is not the title):

| Arm | Boots | Hangs | Rate | Wilson 95 % interval |
|---|---|---|---|---|
| candidate (the layer, pre-perf3) | 12 | 1 | 8.3 % | [1.5, 35.4] % |
| installed earlier build | 12 | 0 | 0.0 % | [0.0, 24.2] % |
| **unmodified Eden** | 13 | 1 | 7.7 % | [1.4, 33.3] % |
| ours pooled (candidate + installed) | 24 | 1 | 4.2 % | [0.7, 20.2] % |
| all arms | 37 | **2** | **5.4 % (about 1 in 18)** | [1.5, 17.7] % |

* The project's hang and the unmodified-Eden hang ended on the **same screen**, and unmodified Eden runs without our layer, so this is **not specific to the layer**. The arms are statistically indistinguishable (Fisher exact p = 1); about 70 boots per arm would be needed to bound a 5 % rate to +-5 %.
* Earlier estimates: about 2 hangs in 15 station boots (13 %) in the night rounds; 0 in 12 plus 6 boots in the morning rounds; all inside the intervals above.
* In the perf5 gate: **1 hang in 76 rig runs, and it had a non-default JIT switch on**; 0 hangs in the 37 default-build runs that reached the in-game scene. One hang with n = 1 cannot be attributed to a switch.
* Under artificial CPU starvation (16-32 busy loops) a cold-cache boot hung in 6 of 21 runs; at normal load 0 of 45. In the starved variant that was diagnosed, the game's whole job system, including the main thread, waited for a "next generation" signal nobody sent, and the layer held nothing the game could wait on. It is a **game-side job-system stall**, not fully root-caused, and **not mitigated** beyond the load pacing described in [pacing.md](pacing.md). Whether the no-starvation hangs have exactly the same mechanism is [inferred], not shown.
* **Limits:** 37 boots, title -> station scenario only, host load and guest clock not controlled (both hangs happened late in the series), the hang pictures were described from screenshots. If you meet it: close and start again.

*Sources: the maintainers' measurement logs (the raw logs are not part of this repository).*

## 8. Reproducing

The parts that need no game (unit tests, the pacing logic, the pacing test, the litmus and differential harnesses with synthetic input) are described in [testing.md](testing.md). The district benchmark itself needs a legally obtained game dump and a save and is a maintainer procedure; the numbers above should be re-measured on your own hardware with interleaved A/B and n >= 5 before you trust a small difference. A change that does not beat the run-to-run spread of its own baseline is not a gain, and this page does not count it as one.
