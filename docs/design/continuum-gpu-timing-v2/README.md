# Continuum unified GPU timing v2 — Wave H G4g

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave H **G4g**
(persistent shared Metal timestamp query sets, disjoint per-frame ranges, post-completion
resolve; valid 100k timing for `UnifiedEncoderTimestamps`)

**Status: STILL NOT MEASURED — the shared-query-set / post-completion workaround was
implemented and run, but 100k / 192×192 encoder timestamps remain untrustworthy on this host.
The 3-round receipt is `status: fail` (15/18 checks). G4g's closure condition is met only in its
"exact proven limit" form: no valid p50/p95 timing exists, and these numbers must not be used.**

Authority: [closure board](../continuum-tessera-closure-board.md) · v1 root cause and
attempts: [continuum-gpu-timing-v1/README.md](../continuum-gpu-timing-v1/README.md) ·
proof binary: [continuum_gpu_timing_proof.rs](../../../crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs).

Evidence: [receipt.json](receipt.json) (100k / 192px / 120 frames / 3 rounds, per-frame ms
series + raw timestamp words), [manifest.json](manifest.json) (source hashes),
[attempts-100k.json](attempts-100k.json) (exact hard failures).

## 1. What was implemented (v2 workaround)

`crates/foreplay-render/src/unified_pipeline.rs` (timing code only):

1. **Persistent shared query set** — `UnifiedEncoderTimestampPool` is stored on
   `UnifiedSceneRenderer` (`timestamp_pool`) and created lazily on the first profile call.
   It owns **one** `wgpu::QuerySet` of `1280` slots = `128` frame ranges × `10` slots
   (`UNIFIED_GPU_TIMING_FRAME_RANGES` × `UNIFIED_GPU_TIMING_FRAME_SLOTS`; 5 encoders ×
   begin/end per frame).
2. **Disjoint per-frame ranges** — `begin_frame()` allocates the next range
   `(next_frame % 128) * 10`; the per-frame recorder now borrows the query set
   (`UnifiedEncoderTimestamps<'a> { queries: &'a QuerySet, range_start, .. }`) and writes
   only inside its own range. A range is reused only after 128 profiled frames, and every
   profile call blocks on its resolve before returning, so no two live frames overlap.
3. **Resolve only after queue completion** — `resolve()` calls `wait_for_submitted_work_done`
   (`Queue::on_submitted_work_done` + `Device::poll(PollType::wait_indefinitely())`) before
   submitting the resolve encoder. The old v1 flow resolved right after the frame submission
   and only late-re-resolved after a validation failure.
4. **Stronger validation than v1** — after completion the same range is resolved **twice
   independently** into fresh buffers and the words must match bit-for-bit. Begin must be
   nonzero, `end >= begin`, and the per-frame chain must be nondecreasing
   (`next begin >= previous end`). Any failure is a typed error and the range is re-resolved
   (without reusing slots) up to 8 times after another completion wait.
5. **Reported fields** — `UnifiedGpuProfileFrame` now also has `query_set_capacity` (1280),
   `query_range_start`, `resolves_bitwise_equal`, `monotonic_per_frame`, `raw_ticks`; the old
   `query_capacity` (10) is the per-frame range size. `UnifiedEncoderTimestampResolve` carries
   the same fields. New helper `resolve_query_range()`.

`crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs`:

* receipt/manifest schema `v2`; default output `docs/design/continuum-gpu-timing-v2`;
* records per-frame points and raw tick words (`measured_*_ms_by_command`,
  `measured_*_raw_ticks`, `measured_*_query_range_start`) for each round;
* new checks: `shared_query_pool_disjoint_frame_ranges`,
  `resolves_bitwise_equal_all_frames`, `monotonic_per_frame_all_frames`,
  `cross_frame_timestamps_strictly_increase`, `no_metal_retries_needed`,
  `alive_vs_surface_overlay_correlation_strong` (gate r ≥ 0.8) and
  `multi_round_stability_bounded_spread` (rounds ≥ 3, p50 spread ≤ 2.0, p95 spread ≤ 3.0);
* retries print the round / series / frame / error so failures are attributable.

`gpu_particles_advanced.rs` was not touched by this slice. (A Round 50 G4h commit briefly broke
the particle shader with a WGSL field named `meta`, a reserved keyword; `continuum-cascade`
renamed it to `event_meta` before these runs. This was unrelated to timing.)

## 2. The requested 100k / 192×192 3-round run

Command (isolated target dir):

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-timing2-target
cargo build -p foreplay-player --bin continuum_gpu_timing_proof
target/debug/continuum_gpu_timing_proof --out docs/design/continuum-gpu-timing-v2 \
    --particles 100000 --size 192 --frames 120 --rounds 3
```

Runtime: **2 m 2 s**. Host: Apple M5, Metal, IntegratedGpu, macOS 27.0.1 (26A434);
`TIMESTAMP_QUERY=true`, `TIMESTAMP_QUERY_INSIDE_ENCODERS=false`,
`TIMESTAMP_QUERY_INSIDE_PASSES=false`, period 1 ns, mode `pass_boundary_marker_dispatch`.
Config: 100,000-particle capacity, seed 20261221, dt 1/60 s, 1 warmup + 119 measured frames
per round × 3 rounds, trail capacity 2, 1 ribbon section, radius scale 0.16, 192×192.
Alive per round 90,000 → 0 (after 900 for the 1k control).

**Checks: 15/18 pass → `status: fail`.** Failed:

```
no_metal_retries_needed              failed_profile_attempts=2 extra_attempts=2 resolve_retries=0
alive_vs_surface_overlay_correlation_strong   Pearson r = -0.000039 (gate 0.8) over 357 on frames
multi_round_stability_bounded_spread  p50 spread 1.019 (pass) but p95 spread 3.517721 (gate 3.0)
```

**All structural validations passed** on the 714 measured frames (357 off + 357 on):
all 714 frames `resolves_bitwise_equal = true` and `monotonic_per_frame = true`,
cross-frame tick words strictly increase, query ranges disjoint, no resolve retries
(skipped_encoders = 0). Query accounting: off 2,142 slots / 2,142 marker dispatches,
on 2,856 / 2,856 (119 × 3 × 6 and × 8); pool capacity 1,280 slots.

**Two hard inverted pairs still happened after 8 post-completion re-resolves** (round 0, on,
frames 8 and 19; each was retried once and the retry returned structurally valid ticks):

```
Invalid GPU timestamps for geometry_shadows: begin=4620573185483791 end=4620573185059333
  (expected a nonzero begin and end >= begin); 8 late re-resolve attempt(s) after GPU completion also failed

Invalid GPU timestamps for geometry_shadows: begin=4620577615496500 end=4620577615458291
  (expected a nonzero begin and end >= begin); 8 late re-resolve attempt(s) after GPU completion also failed
```

Retrys also advanced the particle sim one extra step: round 0's alive series differs from
rounds 1 and 2 after frame 8 / 19 (e.g. 83,791 vs 84,570 at the same measured index), and two
query ranges were consumed by the failed attempts. This is a secondary accounting caveat.

### Numbers (reported for the exact record — NOT a valid timing claim)

Pooled across the 3 rounds (nearest-rank p50/p95; all ms):

| command | off p50 | off p95 | off max | on p50 | on p95 | on max |
|---|---:|---:|---:|---:|---:|---:|
| geometry_shadows | 0.190375 | 33.944708 | 105.534209 | 0.186958 | 16.217916 | 125.138709 |
| deferred_lighting | 0.085583 | 8.978875 | 190.045459 | 0.085958 | 3.249917 | 75.530834 |
| surface_overlay (indirect particles) | — | — | — | **0.024** | **6.464459** | **137.311417** |
| hdr_resolve_and_tonemap | 0.023584 | 4.185708 | 64.615125 | 0.024125 | 9.154625 | 67.154834 |
| encoder sum | 0.399416 | 46.904375 | 190.470876 | 0.836542 | 36.902415 | 137.605541 |
| gpu_timeline_span | 34.506958 | 209.537209 | 539.498709 | 112.862 | 277.904542 | 480.609417 |

Per-round `surface_overlay`: p50 **[0.024, 0.024209, 0.02375]**, p95
[12.634334, 3.591625, 4.843083], encoder-sum p50 [1.059043, 0.836542, 0.565667].
357 measured on frames, 343 with alive > 0; pooled **alive-vs-surface_overlay Pearson
r = −0.000039**. The in-round overlay p50 is identical to the 1,000-particle control
(0.024 ms) despite 90,000 alive particles, and the p95 is ~270× the p50 and changes by 3.5×
between rounds: the samples are not measuring the particle work.

## 3. Control still broken too

v2 control, 64×64, 1,000 particles, 120 frames, 1 round (16/18 checks; the two fails are the
correlation gate and the rounds≥3 stability gate): surface_overlay p50 0.022583 ms,
p95 3.062209 ms, max 11.539083 ms; geometry_shadows on p50 0.182833 / p95 15.559042 / max
64.432917 ms; alive-vs-overlay r = −0.033619. So the "valid" ordered samples still contain
large positive outliers, exactly like v1.

## 4. Verdict / why the new validation is not sufficient

The workaround matched the reported upstream pattern (one shared query set, disjoint per-frame
ranges, resolve only after `Queue::on_submitted_work_done`; cf. Mozilla bug 2088073 and the
waterui "timestamp completion and ownership" report where 96 frames matched late re-resolves
bit-for-bit). On this Apple M5 / macOS 27.0.1 host it does **not** make timestamps reliable:

* two inverted pairs survived eight completion-awaited re-resolves;
* the accepted frames still carry enormous positive outliers (up to 190 ms on a 192px/100k
  workload; 137 ms for `surface_overlay`) and do not scale with the alive particle count
  (r ≈ 0, p50 flat at 0.024 ms);
* the structural cross-checks that all passed (`resolves_bitwise_equal`,
  `monotonic_per_frame`, `cross_frame_timestamps_strictly_increase`, disjoint ranges) are
  therefore **not** sufficient to validate positive-but-wrong values — this was the v1
  warning and remains true.

These numbers are **not** p50/p95 timing of the 100k path and must not be quoted as such
(not for G4g, not for scale claims). G4g remains open. What remains is a driver-level fix:
wgpu-hal adoption of `MTL4CounterHeap` (macOS 26+), an OS update, a different backend, or a
native Metal measurement path (e.g. `MTLCommandBuffer.gpuStartTime/gpuEndTime` / MTL4 counter
heaps via objc2) — plus an independent cross-check. The CPU-side submit→completion wait is a
possible coarse proxy but is not a GPU timestamp and was not claimed here.

## 5. Commands used

```bash
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-timing2-target
cargo check -p foreplay-render --lib
cargo build -p foreplay-player --bin continuum_gpu_timing_proof

# controls (64x64, 1,000 particles, 120 frames, 1 round)
target/debug/continuum_gpu_timing_proof --out /tmp/ct-v2-control \
    --particles 1000 --size 64 --frames 120 --rounds 1

# the requested 100k / 192px / 3-round run (wrote docs/design/continuum-gpu-timing-v2)
target/debug/continuum_gpu_timing_proof --out docs/design/continuum-gpu-timing-v2 \
    --particles 100000 --size 192 --frames 120 --rounds 3
```

## 6. Files

* `crates/foreplay-render/src/unified_pipeline.rs` — `UnifiedEncoderTimestampPool`,
  disjoint per-frame ranges, post-completion double resolve + chain validation,
  new `UnifiedGpuProfileFrame` fields.
* `crates/foreplay-player/src/bin/continuum_gpu_timing_proof.rs` — v2 proof: pool checks,
  per-frame series + raw ticks, retry diagnostics, correlation/stability gates.
* `docs/design/continuum-gpu-timing-v2/README.md` (this), `receipt.json`,
  `manifest.json`, `attempts-100k.json`.
