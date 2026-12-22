# Continuum C-02 pipelined steady-throughput proof — Wave O G4s

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave O **G4s**
(fresh **release** build of the exact 100k zero-copy/shared-content path; submit consecutive
frames without a per-frame completion wait, bounded in-flight depth 2, measure steady throughput
and verify step→render semantics, correctness hashes and alive counts)

## Verdict — **G2 is NOT closed by this evidence**

A genuinely pipelined schedule works, is correct and (on a less-contended stretch) reaches the
60 Hz budget: repeat **A** passes every throughput window. But the gate is **not reproducible**
on this loaded host: three further release repeats of the same measurement protocol (later
proof builds only added diagnostic aggregates; the timed path is unchanged) fail the p95
cadence, with host CPU-side encode stalls (p95 11–55 ms) while native GPU busy stays at 5–8 ms.
The literal gate result is **1 PASS / 3 FAIL across 4 repeats** → do not close G2 by
cherry-picking repeat A.

| repeat (receipt) | load avg start→end | checks | post-seed inter-submit p95 (steps 3–120) | 100k-heavy post-fill p95 (steps 4–24) | min steady fps | encode p95 (steps 2–120) | GPU busy union p95 (all 120) | G2-P |
|---|---|---|---:|---:|---:|---:|---:|---|
| **A** — [receipt-repeat-a.json](receipt-repeat-a.json) | 27.5 → 25.3 | 24/24 | **11.848 ms** | **12.305 ms** | **143.29** | 9.048 ms | 6.396 ms | **PASS** |
| **B** — [receipt-repeat-b.json](receipt-repeat-b.json) | 28.7 → 27.1 | 24/24 | 59.820 ms | 41.228 ms | 56.84 | 54.867 ms | 7.566 ms | FAIL |
| **C** — [receipt-repeat-c.json](receipt-repeat-c.json) | 26.3 → 31.2 | 24/24 | 38.911 ms | 17.637 ms | 78.40 | 35.556 ms | 7.389 ms | FAIL |
| **D (final)** — [receipt.json](receipt.json) | 30.7 → 27.0 | 24/24 | 16.861 ms | 43.887 ms | 100.82 | 11.550 ms | 5.263 ms | FAIL |

* `load avg` is macOS `sysctl vm.loadavg` (1-min value) before → after the run; other agents were
  building throughout (G4r recorded the same condition at 31–36).
* "min steady fps" is the minimum over the three measurement rounds of
  `119 / (last observed completion − submit_start(step 2))` (post-seed completion rate).
* "encode p95" is the pooled host wall of `step_frame + unified_scene_input + policy +
  render_scene_unified_zero_copy` (no GPU wait) over steps 2–120, i.e. excluding the one-time
  seed frame.

**Failure mechanism.** The GPU numbers are stable across repeats: GPU busy union p95 6.4 / 7.6 /
7.4 / 5.3 ms, and `slot_wait_ms` p95 is small except when CPU is late. The failed repeats' CPU
encode p95 jumps to **54.87 / 35.56 / 11.55 ms** (p50 stays 4.3–7.2 ms), with the same
`player`-side code path that measured 9.05 ms p95 in repeat A. The excess is therefore
host-scheduling / CPU-preemption noise on the shared loaded machine, not GPU work.

**The original synchronous gate still fails.** The awaited serial control over the same steps
(the same `wait_complete_since` semantics as G4r) gives a G4r-comparable **24-step** frame-wall
p95 of **31.28 / 31.71 / 23.07 / 45.19 ms** across repeats A/B/C/D — all above 16.67 ms. Its
120-step p95 (11.68 / 31.71 / 23.07 / 21.42 ms) is diluted by the decaying workload and must not
be used as the 24-step gate. Pipelining does not reduce a single frame's wait-inclusive latency.

**G3 is not re-validated by pipelined per-frame windows.** The same awaited serial control keeps
its original G4o definition and passes in all repeats: `particle_step` p95 **1.456 / 1.388 /
1.520 / 1.458 ms** (< 2 ms). A pipelined frame's per-command-buffer GPU window is *not* the same
measurement: adjacent in-flight frames' command-buffer windows overlap/contend, so the
pipelined per-frame `particle_step` p95 is 2.53 / 1.40 / 1.63 / 1.86 ms over all 120 frames and
3.13 / 1.62 / 2.14 / 2.62 ms in the 100k-heavy steps 4–24 window. Do not cite these as a G3 pass
or fail; use the serial-control value.

## The defined measure that repeat A passes (G2-P)

"100k particles 60 Hz" is a throughput claim, and throughput with pipelining is a **steady
submission/completion cadence**, not per-frame wait latency. The proof therefore defines:

> **G2-P (pipelined steady throughput, depth 2).** After the one-time seed frame (step 1) and the
> 2-frame pipeline fill (steps 2–3), submit consecutive frames with at most `depth` in flight and
> no per-frame completion wait. PASS requires **all** of: inter-submission p95 ≤ 16.666668 ms over
> steps 4–24 (the 100k-heavy window, alive 100,000 → 47,420); p95 ≤ budget over steps 3–24;
> p95 ≤ budget over post-seed steps 3–120; p95 ≤ budget over all post-fill frames 4–120;
> p95 ≤ budget over all 120 frame intervals (steps 2–120, seed-transition intervals included);
> min per-round post-seed completion rate ≥ 60 fps; and all 24 measurement-trust checks pass.

This definition **excludes the one-time seed and the 2-frame pipeline fill**, which is
disclosed, not hidden. Windows that include the seed/fill (steps 1–24; and in 3 of 4 repeats
even steps 3–24) are reported and fail:

| window inter-submission p95 | A | B | C | D |
|---|---:|---:|---:|---:|
| all 120 frames (steps 2–120) | 12.532 | 66.865 | 46.812 | 24.290 |
| post-seed steps 3–120 | 11.848 | 59.820 | 38.911 | 16.861 |
| steps 3–24 (post-seed, still contains the fill interval) | 15.692 | 44.585 | 23.922 | 57.943 |
| **steps 4–24 (post-fill 100k-heavy)** | **12.305** | **41.228** | **17.637** | **43.887** |
| steps 1–24 (seed + fill) | 50.936 | 81.445 | 59.102 | 140.008 |
| steps 4–120 (post-fill) | 11.669 | 59.285 | 38.605 | 16.680 |

The original G2 wording never defined a measurement; G4r applied a synchronous wait-inclusive
frame wall and it failed. G2-P is a **different, narrower** measure: it accepts pipelined
sustained cadence and excludes the seed/fill. Even under G2-P the gate is 1 PASS / 3 FAIL here.

## What the pipelining does prove (identical in every repeat; 24/24 checks)

**The runtime submit is genuinely async.** `render_scene_unified_zero_copy` returns after its
`queue.submit`; the only waits in that runtime call are `pollster::block_on(scope.pop())` wgpu
error-scope futures, which resolve from CPU-side validation state (`ready(scope.error)` in wgpu
30's core backend), not from GPU completion. The G4r per-frame wait was proof-side
`mt::wait_complete_since`; this proof simply does not call it in the loop.

**Measured in-flight semantics (final receipt, steps 1–120):**

* every round: `in_flight_after_submit` histogram `{1: 1, 2: 119}` → 119 of 120 frames are
  submitted with a previous frame still outstanding; max in-flight = 2, never exceeds the bound;
* 115–120 of 120 frames (per round across all repeats; repeat D: 117–118) return from the
  submit with ≥1 native Metal command buffer not yet completed; max outstanding command
  buffers after submit is 98 in repeat D (55–98 across all repeats);
* 109–115 of 120 frames in repeat D (106–119 across all repeats) see
  `incomplete_cb_before_submit > 0` (previous frame's GPU work still outstanding at the next
  submit);
* all submits go to the **one** `wgpu::Queue` of `PlayerRuntime::render_device`; in every frame
  `max seq(ParticleStep CB) < min seq(Overlay CB)` (same-queue submission order is the
  step→render dependency — no host sync is used); every command buffer completed successfully;
* no blocking readback/map in the loop: process-wide blocking map probe delta **0** on every
  frame, CPU output vectors (`rgba8`/`hdr_rgba32f`/`depth_ndc`) empty; post-seed frames upload
  0 particle/trail state, 0 counter resets, 0 seeds, create 0 buffers/textures/bind groups/bytes,
  and do 1 uniform upload + 1 resident step each (step 1 carries the single seed upload);
* the loop's only wait is the depth-bound retirement poll: `Device::poll(PollType::Poll)`
  (wgpu's non-blocking poll) plus a 50 µs sleep; no `wait_indefinitely` / `wait_complete_since`
  call inside the pipelined loop. Verification readbacks run only after the ring is drained.

**Correctness (all repeats):**

| checkpoint | value |
|---|---|
| off render (tick 3, before enable) | RGBA8 `6d586e61…` = G4q off reference |
| step 1 awaited serial control | RGBA8 `9f26554f…` = G4q step-1 reference |
| **pipelined checkpoint, step 24** | RGBA8 `7f81dd83…` = G4q step-24 reference, alive **47,420** (== seed-lifetime predicate), args consistent, alive/trail index lists ascending |
| serial control, every step 1..120 | GPU alive == independent seed-lifetime predicate (100,000 … 47,420 at step 24 … 0), args consistent |
| final step 120, all pipelined rounds | RGBA8 `6d586e61…` (all dead) == awaited serial-control final hash (bit-identical), alive 0 == predicate |
| final off/on reset | serial control step-24 alive 47,420, final alive 0 |

The pipelined checkpoint is a separate 24-step pipelined run (depth 2) whose RGBA8 hash equals the
G4q shared-content step-24 reference; the serial control independently confirms the alive curve
on every step (pipelined frames do not read alive per step, because that would synchronise).
The producer emitted exactly one frame input per step (120 per measurement round; 24 checkpoint;
120 serial).

## Protocol (exactly what was run)

```text
release binary, CARGO_TARGET_DIR=/tmp/foreplay-c02-pipeline-target
PlayerRuntime::new(scene with persistent ContinuumEffect3D node, enabled=false)   // exact 100k recipe
  3 x off warm-up frame (awaited, wait_complete_since) + verification RGBA8 readback
  set_continuum_particle_effect_enabled(true)
  for step 1..=120:                                   // 3 independent measurement rounds
      // before submit: if `depth` (2) frames outstanding, retire the OLDEST
      //   by Device::poll(PollType::Poll) until its [boundary_start,boundary_end)
      //   Metal command buffers all completed; then submit (no per-frame wait)
      step_frame(1/60) -> unified_scene_input(192,192)
        -> config.apply_zero_copy_shared_content_policy()
        -> render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)
      record: step/input/encode ms, submit-start interval, slot wait, in-flight counts,
              incomplete command buffers, residency/alloc deltas, blocking-map probe,
              native Metal GPUStartTime/GPUEndTime windows (per-frame [boundary) range)
  after the last submit: drain the ring with the same poll predicate
  verification-only: particle_compaction_readback_with_device, readback_rgba8 (final hash)
separate: pipelined checkpoint round, 24 steps, depth 2
separate: serial control, steps 1..=120, awaited (wait_complete_since) every frame,
          per-step compaction readback (alive) + step 1/24/120 hashes
```

* exact recipe `continuum.ember_shell.runtime_100k.v1`, sha256 `8e8b1c6e…`, seed 1337,
  100,000 particles, trail capacity 8, ribbon sections 6, radius scale 0.16, dt = 1/60 s;
* 192×192 offscreen `ZeroCopyViewportBridge` `Rgba8Unorm` target; **no window, swapchain or
  present**;
* shared-content policy (opt-in): SSGI/SSR blocking-only stages disabled (G4q scope). This is
  the same zero-copy/shared path as G4q/G4r; the default BlockingCapture content is not measured;
* nearest-rank percentiles, pooled over 3 rounds unless noted; `loadavg` is `sysctl vm.loadavg`.

**Important recipe caveat.** The exact recipe is a finite-lifetime seed burst: alive is 100,000
through step 7, 47,420 at step 24, and 0 by ~step 40 (all lifetimes ≤ 0.65 s). A 120-frame p95 is
therefore diluted by decaying-load frames. That is why the proof reports the 100k-heavy windows
(3–24, 4–24) separately; a pass on the all-120 window alone is not a "100k for 2 s" claim. No
continuous re-spawn / steady 100k-alive recipe was synthesized (out of scope; that would be a
different workload).

## Files

* [README.md](README.md) — this document.
* [receipt.json](receipt.json), [series.json](series.json) — **repeat D**, the final measurement
  run (3 rounds × 120 frames + pipelined 24-step checkpoint + 120-step serial control; 24/24
  measurement-trust checks; G2-P **FAIL**).
* [receipt-repeat-a.json](receipt-repeat-a.json), [series-repeat-a.json](series-repeat-a.json) —
  repeat A, the one passing repeat (same binary/protocol; produced before the windowed-aggregate
  section was added to the proof, so its receipt /series lack the `windowed_aggregates` block;
  its per-frame series carries all data; its older sync-gate field was computed on the diluted
  120-step window and is superseded by the 24-step value in this README).
* [receipt-repeat-b.json](receipt-repeat-b.json), [series-repeat-b.json](series-repeat-b.json) —
  repeat B (FAIL).
* [receipt-repeat-c.json](receipt-repeat-c.json), [series-repeat-c.json](series-repeat-c.json) —
  repeat C (FAIL).
* [manifest.json](manifest.json) — sha256/bytes of evidence + source files at the run.
* Source: `crates/foreplay-player/src/bin/continuum_c02_pipelined_throughput_proof.rs` (new);
  additive proof-side predicate `all_completed_in_range` in
  `crates/foreplay-player/src/continuum_metal_timing.rs` (lock-only, never polls).
  No runtime/renderer change was needed: the zero-copy submit already returns without a GPU
  wait, so the only change from G4r is **outside** the runtime (poll-based ring retirement).

## Tests / checks run (same isolated target dir)

| command | result |
|---|---|
| `cargo build --release -p foreplay-player --bin continuum_c02_pipelined_throughput_proof` | OK (release) |
| proof run × 4 (3 × 120 frames, depth 2, 192² + 24-step checkpoint + 120-step serial control) | **24/24 measurement-trust checks in every repeat**; G2-P 1 PASS / 3 FAIL |
| `cargo test --release -p foreplay-render --lib gpu_particles_advanced` | **11 passed**, 0 failed |
| `cargo test --release -p foreplay-render --lib zero_copy_shared_content_policy_matches_blocking_capture_pixels` | **1 passed** |
| `cargo test --release -p foreplay-render --lib zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks` | **1 passed** |

The render tests were run before the last proof-only gate-field edits; render/producer code is
unchanged since. The G4r-documented release-player seed-hash constants (10 pass / 3 fail on
debug-build hashes) were not re-run; the proof's correctness checks (hashes above) are the
semantic check for this wave. No `foreplay-player` library code was changed.

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-pipeline-target

cargo build --release -p foreplay-player --bin continuum_c02_pipelined_throughput_proof
/tmp/foreplay-c02-pipeline-target/release/continuum_c02_pipelined_throughput_proof \
    --out docs/design/continuum-c02-pipelined-throughput-v1 --repo-root . \
    --rounds 3 --frames 120 --depth 2 --size 192 --label pipelined

cargo test --release -p foreplay-render --lib gpu_particles_advanced
cargo test --release -p foreplay-render --lib zero_copy_shared_content_policy_matches_blocking_capture_pixels
cargo test --release -p foreplay-render --lib zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks
```

## Limits / NOT claimed

* **G2 NOT CLOSED.** 1 PASS / 3 FAIL across identical repeats; the pass is not a reproducible
  gate on this host (load average ~25–31 from other agents throughout). A quiet-host rerun is
  required before any closure.
* **Offscreen only.** 192×192, no window/swapchain/present. Per-frame wait latency is not
  improved by pipelining; only steady cadence.
* **The gate definition is narrower than the original G2 wording**: steady throughput after the
  one-time seed and 2-frame fill; the seed/fill window itself fails; the synchronous 24-step
  window still fails.
* **G3 (p95 GPU sim < 2 ms) is not established by pipelined windows.** Its serial-control value
  is 1.39–1.52 ms p95; do not use the pipelined per-frame windows (they can exceed 2 ms).
* **Finite-lifetime workload**: the exact recipe decays to zero alive by ~step 40; the 120-frame
  all-frames p95 is diluted. No sustained 100k-alive workload was created.
* Single host/backend: Apple M5 / Metal / `IntegratedGpu`, macOS 27.0.1, wgpu 30. GPU busy
  union is command-buffer granularity and per-frame windows may overlap across in-flight frames;
  overlapping command buffers are never summed.
* The release seed-byte hash is codegen-dependent (G4r documented debug/release difference);
  the verified RGBA8 checkpoints above are the invariant.
