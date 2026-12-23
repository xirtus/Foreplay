# Continuum unified GPU timing v1 — Wave G G4f

**Date:** 2026-12-21/22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave G **G4f**
(`UnifiedEncoderTimestamps` Metal `Invalid GPU timestamps for geometry_shadows`; measure
unified encoder-level GPU time for the 100k indirect particle path and off control)

**Status: PARTIAL — the deterministic empty-pass bug is fixed and a valid receipt exists for a
small control, but the 100k encoder-level timing is still NOT_MEASURED because this Apple
M5 / macOS 27 host's Metal pass-boundary counter samples are intermittently stale/inverted
even after the fix (exact errors below). The G4f closure condition (valid timestamp receipt for
the 100k path) is NOT met.**

Authority: [closure board](../continuum-tessera-closure-board.md) · earlier `NOT_MEASURED`:
[continuum-indirect-scale-v1/README.md](../continuum-indirect-scale-v1/README.md) ·
proof binary: [continuum_gpu_timing_proof.rs](../../../crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs).

Evidence in this directory: [receipt.json](receipt.json) (valid 64×64 / 1,000-particle control,
11/11 checks), [manifest.json](manifest.json), [attempts-100k.json](attempts-100k.json)
(reproduced 100k failures with exact errors and raw ticks).

## 1. Root cause of the original error

`UnifiedEncoderTimestamps` writes timestamp markers on backends without
`TIMESTAMP_QUERY_INSIDE_ENCODERS` (Apple Metal) as **empty compute passes** with
`ComputePassTimestampWrites { beginning_of_pass_write_index: Some(query), end_of_pass_write_index: None }`.

That is invalid on Metal: **Metal drops a compute encoder with no work, so its timestamp
samples read back 0** (the same class as wgpu issue
[#9414](https://github.com/gfx-rs/wgpu/issues/9414) / wgpu-native #625, "an empty compute pass
with timestampWrites resolves zeros on macOS 26"). `resolve()` then saw `begin == 0` and returned
the exact G4f error:

```
Hardware execution error: Invalid GPU timestamps for geometry_shadows
```

## 2. Fix — `crates/foreplay-render/src/unified_pipeline.rs` (timing code only)

1. **Non-empty marker pass.** `UnifiedEncoderTimestamps` now owns a trivial compute pipeline
   (`@compute @workgroup_size(1) fn main() {}`) and every marker pass does
   `set_pipeline(marker); dispatch_workgroups(1, 1, 1)`. This removes the empty-pass zero sample.
2. **End-of-pass sample for the end marker.** After (1) the same error family became
   `... begin=N end=0` / `end < begin`; the end marker now uses
   `end_of_pass_write_index` (it was a second `beginning_of_pass_write_index` marker), which is
   the documented stage-boundary use of a pass. This change made a 64×64/1,000-particle and a
   64×64/30-frame/1,000-particle run produce valid timestamps.
3. **`TIMESTAMP_QUERY_INSIDE_PASSES` path prepared.** If a backend exposes it (this host does
   **not**: `inside_encoders=false, inside_passes=false`), the marker uses barrier-scoped
   `ComputePass::write_timestamp` inside the no-op marker pass
   (`timestamp_mode = "pass_internal_write_timestamp"`).
4. **Validation + late re-resolve.** `resolve()` validates `begin != 0 && end >= begin` for every
   pair, and on failure waits for queue-completion (`Queue::on_submitted_work_done` + poll) and
   re-resolves the same query set, up to 8 times. Error text now includes raw ticks.
5. **Query-set exhaustion guarded.** `begin()` returns `Option<u32>`; after `MAX_ENCODERS = 5`
   the encoder is left unmeasured (`skipped_encoders`) instead of writing an out-of-range query
   slot (which would invalidate the command encoder).
6. **Receipt fields.** `UnifiedGpuProfileFrame` now reports `timestamp_mode`, `query_capacity`,
   `queries_written`, `marker_dispatches`, `skipped_encoders`, `resolve_retries`.
   New constants: `UNIFIED_GPU_TIMESTAMP_MODE_ENCODER`,
   `UNIFIED_GPU_TIMESTAMP_MODE_PASS_BOUNDARY_MARKER`, `UNIFIED_GPU_TIMESTAMP_MODE_PASS_INTERNAL`.

`gpu_particles_advanced.rs` was not touched. `step_resident_timed`'s per-pass timestamps are a
separate mechanism and are not covered by this receipt.

## 3. What the fixed profiler reports (valid control: 64×64, 1,000 particles)

[receipt.json](receipt.json): `status: pass`, **11/11 checks**, one round, `--frames 120`
(1 warmup + 119 measured), `--particles 1000`, `--size 64`, seed 20261221, dt 1/60 s,
trail capacity 2, 1 ribbon section, radius scale 0.16. Same scene/camera and seed recipe as
Wave E G4c. On-series alive: **900 → 0** over the 120 frames (measured window 119 frames).

Host: Apple M5, Metal, IntegratedGpu, `TIMESTAMP_QUERY=true`,
`TIMESTAMP_QUERY_INSIDE_ENCODERS=false`, `TIMESTAMP_QUERY_INSIDE_PASSES=false`,
`timestamp_period_ns=1`.
Timestamp mode: `pass_boundary_marker_dispatch`. **Query accounting:** query-set capacity 10
(5 encoders × begin/end); per measured frame off **6** slots / on **8** slots; totals
**714/714** (off, 119 frames × 6) and **952/952** (on, 119 × 8) written slots and marker
dispatches; `skipped_encoders_total = 0`; `resolve_retries = 0`; no failed profile attempts.
Off has 3 encoders (`geometry_shadows`, `deferred_lighting`, `hdr_resolve_and_tonemap`); on has
a 4th, `surface_overlay` (the BlockingCapture-only encoder that issues both `draw_indirect`
particle/ribbon draws). `profile_frame` (ZeroCopyGpuOnly, 11 measured frames) also recorded
valid timestamps (3 encoders, no surface_overlay by existing design).

| command (pooled, 119 frames) | off p50 | off p95 | on p50 | on p95 | on max |
|---|---:|---:|---:|---:|---:|
| geometry_shadows | 0.1918 | 1.9118 | 0.3150 | 1.6583 | 18.342 |
| deferred_lighting | 0.0321 | 0.4195 | 0.0787 | 1.7239 | 16.868 |
| **surface_overlay** (indirect particles) | — | — | **0.0875** | **0.6428** | 4.978 |
| hdr_resolve_and_tonemap | 0.0164 | 1.1688 | 0.0161 | 0.7325 | 24.637 |
| encoder sum | 0.3624 | 11.798 | 0.5541 | 10.137 | 25.649 |
| gpu_timeline_span_ms | 5.703 | 69.061 | 8.790 | 46.206 | 78.189 |

**These are NOT trustworthy timings** and are not a scale claim: the "valid"
(ordered) samples still carry huge outliers — e.g. off `geometry_shadows` max **253.99 ms** at
64×64, on `surface_overlay` max 4.98 ms, encoder-sum p95 11.8 ms — and the alive-vs-overlay
Pearson r is **0.136** (1,000-particle decay from 900 to 0). The data is consistent with
Metal's *positive but stale/mixed* timestamp bug (see §4): validation only rejects zeros and
inversions, not a plausible-looking stale value. This receipt proves the original deterministic
`Invalid GPU timestamps for geometry_shadows` failure is fixed on this path and that the new
fields/query accounting work; it is **not** a p50/p95 measurement of the 100k particle path.

No 3-round stability could be collected: the 100k path fails (below).

## 4. The 100k path is still NOT_MEASURED (exact errors)

After the fix, the **100,000-particle / 192×192** proof fails intermittently with a different
Metal symptom, reproduced several times (see [attempts-100k.json](attempts-100k.json)):

```
Hardware execution error: Invalid GPU timestamps for geometry_shadows:
  begin=4617154140958791 end=4617154140570333 (expected a nonzero begin and end >= begin);
  8 late re-resolve attempt(s) after GPU completion also failed

Hardware execution error: Invalid GPU timestamps for deferred_lighting:
  begin=4617278295335958 end=4617278295285625 (expected a nonzero begin and end >= begin);
  8 late re-resolve attempt(s) after GPU completion also failed

Hardware execution error: Invalid GPU timestamps for deferred_lighting:
  begin=4617297486494000 end=4617297486353750 (expected a nonzero begin and end >= begin);
  8 late re-resolve attempt(s) after GPU completion also failed
```

Runs: 192×192/100k/120 frames/3 rounds (failed after ~16 s), same with frame-level retry
(12 attempts/frame) failed after ~85 s, 64×64/100k/30 frames/1 round failed after ~8 s.
The raw error above comes from the profiler's validated `resolve()`; the whole query set stays
bad, so re-resolving it after a queue-completion wait does not heal it.

For reference: `gpu_timeline_span_ms` includes blocking-capture CPU readback gaps (that is why
it is much bigger than the encoder sum) and is not a GPU-busy metric.

**This matches a known Metal/wgpu driver bug:** on macOS 27.0.1 (26A434) / Apple M3–M5,
pass `timestampWrites` / pass-boundary counter samples can hold the **previous timed
submission's values**, can be zero, or can give an end before its begin — see Mozilla
[bug 2088073](https://bugzilla.mozilla.org/show_bug.cgi?id=2088073) ("WebGPU on macOS (Metal):
a pass's timestampWrites often hold the previous timed submission's values after resolveQuerySet",
exact same OS build, 25/80 readbacks with a repeated slot, render end before begin; "positive
duration alone was insufficient validation"), and the wgpu issue
[#9414](https://github.com/gfx-rs/wgpu/issues/9414) / wgpu-native #625 for the empty-pass zero
behaviour. The wgpu 30.0.2 Metal backend used here has no `MTL4CounterHeap` path yet.
A workaround exists upstream (shared query sets with disjoint per-frame ranges + resolve only
after the `Queue::on_submitted_work_done` callback reports completion; all 96 frames matched
late re-resolves bit-for-bit in that report) but it needs a persistent range/query-set pool
in the renderer and was **not** implemented here (out of the time budget for this slice;
pure in-`unified_pipeline` fix was attempted first).

## 5. What the fallback looks like

* `profile_frame` / `profile_frame_blocking_capture` return a **typed error** with the raw
  begin/end ticks instead of returning invalid numbers; they never fabricate a timing.
* Callers that want a non-failing probe must treat `Err(...)` as `NOT_MEASURED` for that frame
  (the proof records `failed_profile_attempts` / `resolve_retries`).
* The proof fails the run (`exit 1`) when a 100k measurement cannot be collected, so no
  `status: pass` receipt is emitted for 100k.

## 6. What remains (open)

* **G4f not closed:** no valid, stable 100k unified encoder-level p50/p95 receipt on this host.
* A reliable Metal workaround: persistent query set(s) with disjoint frame ranges, resolve after
  `Queue::on_submitted_work_done` completion callback (per the Mozilla report), or a wgpu/Metal
  version that adopts `MTL4CounterHeap` (macOS 26+ API); alternative backend (Vulkan/MoltenVK)
  cross-check.
* Even when samples are ordered, positive-duration staleness must be detected (e.g. two
  independent late resolves that match bit-for-bit), not just `end >= begin`.
* Cross-backend / cross-GPU validation; presentation/zero-copy timing; particle compute stages
  remain separate (measured by the G4c runner proof); uploads, pipeline creation, queue gaps and
  the overlay texture copy-out included in `surface_overlay` are not separated.
* No changes to `gpu_particles_advanced.rs`, Tessera, editor, IR, ContinuumWorld, spawn path.

## 7. Commands (isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-timing-target

cargo check -p foreplay-render --lib
cargo build -p foreplay-player --bin continuum_gpu_timing_proof
cargo build -p foreplay-player --bin continuum_indirect_scale_proof   # old proof also rebuilds

# valid fix receipt (64x64, 1,000 particles, 120 frames, 1 round) — the checked-in receipt:
target/debug/continuum_gpu_timing_proof --out docs/design/continuum-gpu-timing-v1 \
    --particles 1000 --size 64 --frames 120 --rounds 1

# the requested 100k measurement (currently fails on this host with the error in §4):
target/debug/continuum_gpu_timing_proof --out /tmp/ct-100k \
    --particles 100000 --size 192 --frames 120 --rounds 3
```

## 8. Files

* `crates/foreplay-render/src/unified_pipeline.rs` — `UnifiedEncoderTimestamps` marker
  pipeline/dispatch, end-of-pass sample, validation + late re-resolve, query-capacity guard,
  new `UnifiedGpuProfileFrame` fields.
* `crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs` — new proof binary (measures
  off/on per encoder, p50/p95, query counts, retries, alive series, pixel parity).
* `docs/design/continuum-gpu-timing-v1/README.md` (this), `receipt.json` (64×64/1k control),
  `manifest.json`, `attempts-100k.json`.
