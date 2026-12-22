# Continuum indirect / scale v1 — Wave E G4c

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave E **G4c**
(Continuum indirect/scale: alive compaction + indirect draw for `AdvancedParticlesGpuRunner`)
**Status:** **PASS — 22/22 checks** in [receipt.json](receipt.json).

The unified particle draw is now **GPU-driven**: a deterministic three-pass compute compaction
writes the alive/trail slot lists and both `draw_indirect` argument blocks on the GPU, and the
renderer consumes them with `draw_indirect`. The old full-array
`rpass.draw(0..count*6)` (and full ribbon range) is gone. At 100k particles the four particle
compute stages measure **p50 0.665 ms / p95 0.733 ms** with hardware timestamp queries
(60 Hz step budget passes; the stricter 2 ms p95 target is **not robust** across runs — see
[GPU timing](#gpu-timing) ).

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[next-wave brief §2](../continuum-tessera-next-wave-brief.md) ·
[Wave D producer](../continuum-production-producer-v1/README.md) ·
[Wave C persistent runtime](../continuum-persistent-runtime-v1/README.md).
Machine receipt: [receipt.json](receipt.json) · hash manifest: [manifest.json](manifest.json).

![effect off](capture-off.png) ![seeded on, 90,000 alive](capture-on.png) ![sqrt-tonemapped HDR delta](capture-on-minus-off.png)

Same camera/scene, **real unified renderer** (`UnifiedSceneRenderer::render_frame`,
192×192, Apple M5 / Metal). Off = no particles. On = seeded frame after 1 resident step
(90,000 alive, indirect `vertex_count = 540,000`). Right = sqrt-tonemapped `|HDR(on) − HDR(off)|`.

## What landed

### 1. Deterministic GPU alive compaction — `gpu_particles_advanced.rs`

New WGSL module `GPU_PARTICLES_COMPACT_WGSL` with **three compute entry points per step**
(no atomics, no CPU upload, no order nondeterminism):

| pass | what | output |
|---|---|---|
| `cs_compact_block_counts` | per 64-particle block counts alive slots and alive trail emitters | `pt_block_counts[2*block .. 2*block+2]` |
| `cs_compact_scan_blocks` | one workgroup, chunked Hillis–Steele exclusive scan of the block counts; writes both indirect argument blocks from the totals | `pt_block_counts` ← exclusive prefixes, `pt_args`, `pt_ribbon_args` |
| `cs_compact_scatter` | rank of each lane inside its block; scatters slot indices | `pt_alive` (u32), `pt_trail_alive` (u32) — ascending slot order |

Per-step dispatch order (one `ComputeEncoderHelper` submission, ordered): `cs_particles_step`
→ `cs_consume_sub_emitters` → block counts → block scan → scatter → `cs_build_trail_geometry`.
Compaction runs after the step/sub-emitter updates (newly spawned particles are in the same
frame's list) and before trail geometry.

* Indirect args are the non-indexed `draw_indirect` layout
  `[vertex_count, instance_count, first_vertex, first_instance]`:
  * billboards: `vertex_count = alive_count * 6`, `instance_count = 1`, `first_vertex = 0`, `first_instance = 0`;
  * ribbons: `vertex_count = trail_count * sections * 6`, `instance_count = 1`.
* New GPU buffers (allocated at the seed, reused every frame):
  `pt_alive`, `pt_trail_alive` (`STORAGE|COPY_SRC`), `pt_args`, `pt_ribbon_args`
  (`STORAGE|INDIRECT|COPY_SRC`), `pt_block_counts` (`STORAGE`). **None is ever written from the
  CPU** — the scan pass writes the args itself.
* New public API (additive):
  * `step_resident_timed(...) -> (AdvancedParticleSimOutput, Option<ParticleGpuStepTimings>)`
    — `ParticleGpuStepTimings { particle_step_ms, sub_emitter_ms, alive_compaction_ms, trail_geometry_ms, total_ms }`
    using `wgpu::QueryType::Timestamp`. Uses `encoder.write_timestamp` when
    `TIMESTAMP_QUERY_INSIDE_ENCODERS` exists, otherwise per-compute-pass
    `ComputePassTimestampWrites` (12 query slots, begin/end per pass); returns `None` when the
    device lacks `TIMESTAMP_QUERY` (explicit NOT_MEASURED, no fabricated number).
  * `read_compaction_state(...) -> ParticleCompactionReadback { billboard_args, ribbon_args, alive_indices, trail_indices, particle_slots, sections }`
    plus `args_consistent()` — verification-only readback (maps staging buffers); the frame path
    never calls it.
  * `compaction_metrics() -> ParticleCompactionMetrics { alive_compaction_steps, compaction_dispatches, indirect_arg_cpu_uploads, compaction_readbacks }`.
  * `render_radius_scale: f32` field on `AdvancedParticleSimInput` (`new()` = `1.0`) and
    `with_render_radius_scale(...)`. The unified billboard radius is
    `max(clamp(w, 0.05, 1.5), 0.18) * render_radius_scale` — with the default `1.0` this is
    **exactly** the historic clamp (so the earlier Wave C/D proofs keep their pixels); the 100k
    proof opts into `0.16` so 100k billboards are ~0.029 m instead of 0.18 m. It is a renderer
    knob, never uploaded into `pt_p`, and does not change particle digests.
* `run()` / `run_with_readback()` remain the **stateless CPU-readback oracle** (re-upload whole
  state + reset counters each call); they now also compact. `step_resident` still rejects
  `sub_emitter.is_some()`; the stateless oracle keeps sub-emitters.
* `draw_resource_generation()` (crate-private) hashes exactly `pt_p, pt_ribbon, pt_alive,
  pt_trail_alive` so readback staging buffers cannot invalidate the unified bind group.

### 2. Unified renderer consumes the compacted lists — `unified_pipeline.rs`

* `UNIFIED_PARTICLE_HDR_WGSL`:
  * billboards: `slot = vid / 6; pi = pt_alive[slot]; p = pt_particles[pi]` (the in-shader
    `state_meta & 1` dead test is gone — the compacted list is the alive set);
  * ribbons: `slot = vid / params.x (sections*6); pi = pt_trail_alive[slot]; vertex = pi*params.x + vid % params.x`.
* `particle_bgl` gains binding 3 = `pt_alive`, binding 4 = `pt_trail_alive`
  (both vertex-stage read-only storage; `bg_particle` fills them).
* `UnifiedParticleCamUniform` gains `params: [u32; 4]` = `[ribbon verts per particle, 0, f32::to_bits(render_radius_scale), 0]`.
* Draw calls replace the full-array draws:

  ```rust
  rpass.draw_indirect(runner.particle_indirect_buffer().expect("pt_args"), 0);       // billboards
  rpass.draw_indirect(runner.ribbon_indirect_buffer().expect("pt_ribbon_args"), 0);   // ribbons
  ```

  (`telemetry.draw_calls` still counts both draws; **`telemetry.triangles` no longer includes
  GPU-driven particle triangles** — the vertex count lives on the GPU; use the readback args.
  This is what changed the earlier proof's on-frame `triangles` from 2264 to 24.)
* New public accessors: `UnifiedSceneRenderer::particle_compaction_readback(Option<&WgpuRenderDevice>)`,
  `particle_compaction_metrics()`, and `profile_frame_blocking_capture(...)`
  (a `UnifiedGpuProfileFrame` for the BlockingCapture path that includes the surface-overlay
  encoder; this path's GPU profiling is **NOT_MEASURED** on this Metal host, see below).
* Bind-group generation is keyed on the draw-buffer generations + sizes, **not**
  `runner.metrics().buffers_created` (so a verification readback cannot recreate `bg_particle`).

### 3. New proof binary — `crates/foreplay-player/src/bin/continuum_indirect_scale_proof.rs`

One run (default) does:

1. **100k runner benchmark** — deterministic SplitMix64 seed (`seed 20261221`): 100,000 slots,
   every 10th slot `AdvancedGpuParticle::dead()` (90,000 alive), lifetimes uniform in
   `[0.05, 1.95]` s at dt = 1/60 s, `trail_capacity = 2`, `sections = 1`, emit trail on every
   8th slot, `render_radius_scale = 0.16`, `resident_state = true`.
   Seed once (`step_resident_timed`), then 119 more timed resident steps; compaction readback at
   steps 1/30/60/90/120; a fresh runner stepped 20 times with a readback to compare the compacted
   set against the CPU `is_alive()` predicate while the count is still non-zero; a seed state
   readback verifying the seed upload.
2. **Unified renderer** — same scene/camera as Wave C/D (`hardware cube slab + directional light`),
   192×192 BlockingCapture frames: 2 off warmups → off capture → seeded on frame (step 1) →
   118 further resident frames to step 120 (checkpoints at 30/60/90/120) → off after sequence →
   all-dead frame vs off byte comparison. Per-frame `GpuAllocMetrics` deltas and
   `ParticleResidencyMetrics` / `ParticleCompactionMetrics` deltas.
3. **Static source check** — reads `unified_pipeline.rs` and asserts `rpass.draw_indirect(` and
   `pt_alive[slot]` are present and the old `rpass.draw(0..(gpu_particle_count * 6), 0..1)` is gone.

It refuses to emit a `status: pass` unless `is_hardware_accelerated()` is true and all checks pass
(exit 1 otherwise); it also records `not_claimed` and `not_measured`.

## Evidence (recorded run — receipt.json)

| item | value |
|---|---|
| adapter | `Apple M5`, backend `Metal`, `IntegratedGpu`, `is_hardware_accelerated() == true` |
| device features | `timestamp_query = true`, `timestamp_query_inside_encoders = false` (→ per-pass timestamp fallback) |
| config | **100,000 particles**, 120 steps, dt 1/60 s, seed 20261221, capture 192×192, trail cap 2, ribbon 1 section, radius scale 0.16 |
| seed step | state upload **1** (6,400,000 B), trail upload 1, counter reset 1, seed 1, uniform 1; runner pool seed alloc = 15 buffers / 42,413,056 B / 3 bind groups |
| **alive checkpoints** | step 1 **90,000** (trail 10,000) → 30 **68,845** (7,613) → 60 **45,066** (4,969) → 90 **21,484** (2,352) → 120 **0** (0) |
| **indirect args** (billboard / ribbon) | step 1 `[540000,1,0,0]` / `[60000,1,0,0]` → 30 `[413070,1,0,0]` / `[45678,1,0,0]` → 60 `[270396,1,0,0]` / `[29814,1,0,0]` → 90 `[128904,1,0,0]` / `[14112,1,0,0]` → 120 `[0,1,0,0]` / `[0,1,0,0]`; `args_consistent` at all 5 |
| alive set vs CPU predicate | fresh runner after **20** steps: alive **76,747 == 76,747**, trail **8,518 == 8,518**, no duplicates, all in range, args `[460482,1,0,0]` / `[51108,1,0,0]` |
| steady window (steps 2..120, 119 steps) | `particle_state_uploads 0`, `trail_ring_uploads 0`, `counter_resets 0`, `resident_seeds 0`, `indirect_arg_cpu_uploads 0`, `uniform_uploads 119`, `resident_steps 119` |
| steady window allocations | `buffers_created 0`, `textures_created 0`, `bind_groups_created 0`, `buffer_bytes_allocated 0`; reuses: buffer 1325 / bind-group 357 |
| compaction counters | 119 steps → **357** raw dispatches (3 per step), 4 readbacks |
| unified seed frame | alloc delta 17 buffers / 42,708,080 B / 4 bind groups / 1 texture; residency 1 state upload + 1 trail + 1 reset + 1 seed + 1 step; `draw_calls 3` (1 scene + 2 indirect), `triangles 12` (telemetry excludes indirect particle triangles) |
| unified steady (119 frames) | zero alloc (buffers/textures/bind-groups/bytes), state uploads 0, trail 0, resets 0, seeds 0, uniform uploads 119, resident steps 119, compaction dispatches 357, arg CPU uploads 0 |
| unified checkpoints | same alive series as the runner (90,000 → 68,845 → 45,066 → 21,484 → 0) and same args, `args_consistent` on all |
| off frame HDR / RGBA8 | `64a35fd4…7242cb9e` / `c1edd655…bf712` (hash in receipt) |
| seeded-on HDR (step 1) | `4e279205…12da42` (192×192) |
| **off→on pixel diff** | **22,481 / 36,864 pixels changed (60.98 %)**; mean abs channel Δ **4.0447**, max **31.125**; on peak 31.125 vs off peak 1.0 |
| final frame (step 120, alive 0) | HDR **`64a35fd4…7242cb9e` == off** (byte-identical), RGBA8 equal; 0 changed pixels; `vertices = 0` from the GPU-written args |
| checks | **22 passed, 0 failed** |

### GPU timing

Hardware `QueryType::Timestamp` (12 slots, per-pass begin/end via
`ComputePassTimestampWrites` because Metal lacks `TIMESTAMP_QUERY_INSIDE_ENCODERS`), 120 samples
(seed step + 119), readback/wait excluded from the span:

| stage | p50 (ms) | p95 (ms) | max (ms) |
|---|---|---|---|
| particle step | 0.1206 | 0.1383 | 0.9793 |
| sub-emitters | 0.1105 | 0.1116 | 0.20 |
| alive compaction (count→scan→scatter) | 0.0 | 0.0 | 10.627 |
| trail geometry | 0.4322 | 0.443 | 0.6256 |
| **total** | **0.6654** | **0.7325** | **13.0171** |

* Recorded run: total mean 0.7813 ms, min 0.0, **max 13.017 ms**, 1 zero-span sample and 1
  outlier > 2 ms. `scale_gate.p95_within_60hz_step_budget = true`,
  `scale_gate.p95_within_2ms_target = true` for this run.
* **Variance (honest):** three consecutive runs of the same binary gave total p95
  **0.8022 ms**, **2.2598 ms**, **0.7325 ms** (p50 0.6657 / 0.6668 / 0.6654 ms). The strict
  **2 ms p95 target is not robust** on this host under concurrent build load: 1 of the 3 runs
  missed it. The 60 Hz step budget (16.667 ms) passed in all three runs. The recorded receipt is
  the third run (`--out` to a scratch dir, then copied here byte-for-byte). The per-stage
  attribution is low-confidence on the Metal pass-timestamp fallback (compaction frequently
  reads 0.0 and occasional huge outliers); the total span is consistent with the stage sums and is
  what the gate uses.
* **NOT_MEASURED / blocker:** the unified renderer's encoder-level GPU profile
  (`profile_frame_blocking_capture`, including a `surface_overlay` timing for the indirect draw)
  **failed** on this host with the pre-existing `UnifiedEncoderTimestamps`:
  `"Hardware execution error: Invalid GPU timestamps for geometry_shadows"`.
  The receipt records `unified.gpu_profile.status = NOT_MEASURED` with that exact reason and a
  top-level `not_measured` entry; no render-encoder GPU ms is claimed. The particle compute
  timings above are from the runner's own queries and are independent of that profiler.
* These are GPU **compute** timings for the particle stages only — not a full-frame or
  presentation claim (the unified frame additionally renders the scene, overlay and tonemap).

## Captures

| file | what |
|---|---|
| [capture-off.png](capture-off.png) | unified off frame (192×192) |
| [capture-on.png](capture-on.png) | seeded on frame after 1 resident step — 90,000 alive, args `[540000,1,0,0]` |
| [capture-on-minus-off.png](capture-on-minus-off.png) | sqrt-tonemapped `abs(HDR(on) − HDR(off))` |
| [capture-on-mid.png](capture-on-mid.png) | frame step 60 — 45,066 alive, args `[270396,1,0,0]` |
| [capture-on-final.png](capture-on-final.png) | frame step 120 — alive 0, args `[0,1,0,0]`; byte-identical to off |

## Commands (this session, isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-indirect-target

cargo check -p foreplay-render --lib
cargo check -p foreplay-player --bin continuum_indirect_scale_proof

cargo test -p foreplay-render --lib gpu_particles_advanced::tests
cargo test -p foreplay-render --lib unified_particles_indirect_alive_compaction_and_dead_control_metal
cargo test -p foreplay-render --lib unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal

cargo run -p foreplay-player --bin continuum_indirect_scale_proof -- \
    --out docs/design/continuum-indirect-scale-v1

# regression confirmation for the earlier producer proof (its output was written to /tmp,
# leaving its own docs dir untouched)
cargo run -p foreplay-player --bin continuum_production_producer_proof -- \
    --out /tmp/continuum-indirect-producer-recheck --steps 12
```

Results:

* `gpu_particles_advanced::tests` → **5 passed, 0 failed** (includes the new
  `gpu_runner_alive_compaction_indirect_args_match_index_lists`, which asserts the compacted
  lists are ascending slot order and identical for the resident path and a fresh stateless
  oracle — stable compaction).
* `unified_particles_indirect_alive_compaction_and_dead_control_metal` → **1 passed**
  (indirect args 36/18 with 6 alive of 8 slots; count drops after 4 frames; steady frames zero
  alloc; an all-dead seed has `vertex_count 0` and its frame equals the off frame byte-for-byte).
* `unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal` → **1 passed**
  (the pre-existing single-particle golden glow with the new indirect path and ribbon
  compaction).
* proof → **PASS, 22/22 checks** (receipt.json).
* previous Wave D producer proof (rerun after this change) → **PASS, 13/13**; strict
  `deterministic_replay` restored; off→on back to the documented 12,399/25,600 px, mean
  Δ 0.089441, max Δ 1.643. This is what the deterministic stable compaction + default
  `render_radius_scale = 1.0` fix. The only intentional difference in that proof is
  `telemetry.triangles` for GPU-indirect particle draws.

Not rerun: the full `foreplay-render` test suite and other crates (host load; out of this
slice's scope). The earlier `gpu_particles_advanced` 4 tests remain passing inside the 5 above.

## Files changed by this slice

* `crates/foreplay-render/src/gpu_particles_advanced.rs` — compaction WGSL, 3 pipelines/buffers,
  timed step, compaction readback/metrics, `render_radius_scale`, tests.
* `crates/foreplay-render/src/unified_pipeline.rs` — compacted-index particle shader bindings,
  `draw_indirect`, params/radius scale, `particle_compaction_readback` /
  `particle_compaction_metrics` / `profile_frame_blocking_capture`, new unified test.
* `crates/foreplay-player/src/bin/continuum_indirect_scale_proof.rs` — new proof binary.
* `docs/design/continuum-indirect-scale-v1/` — this README, `receipt.json`, `manifest.json`,
  5 PNG captures.

## Remaining blockers / NOT claimed

* **Unified encoder-level GPU timing is NOT_MEASURED** (profiler timestamp error above); particle
  test of scale is GPU timestamp measured, render-encoder breakdown is not.
* **Strict p95 < 2 ms is not robust** — 3 runs: 0.80 / 2.26 / 0.73 ms; 60 Hz step budget
  (16.67 ms) passed all 3. The recorded run's `scale_gate` boolean reflects only that run.
* **No cross-backend validation** — Apple M5 Metal only (`device_type IntegratedGpu`).
* **Compaction is compute-slot-order stable** but has no stable *sort* beyond that (not needed:
  ascending slot order is exactly the old full-array draw order, which is why replay hashes match
  again). The 3-pass scan is deterministic, not the atomics of the first draft.
* **No spawn / burst channel**; the 100k seed is uploaded once and stepped in place.
  `step_resident` still rejects `sub_emitter.is_some()` (stateless oracle supports sub-emitters;
  compaction would include their spawned slots because it runs after `cs_consume_sub_emitters`).
* **`telemetry.triangles` excludes GPU-driven particle triangles** (indirect count is GPU-side);
  `telemetry.draw_calls` still counts the two indirect draws. Read `billboard_args` /
  `ribbon_args` via the verification readback for the actual vertex counts.
* `step_resident_timed` resolves timestamp queries by mapping a staging buffer after the step —
  harness-only; the unified frame path calls the untimed `step_resident` and the steady-state
  measurements show zero state/arg uploads and zero allocations.
* **Per-stage timing attribution is low-confidence** on the Metal per-pass fallback (see above);
  total span is the gate number.
* **No Tessera / editor / IR / ContinuumWorld / Tier 0–2 changes.** No game-event / WorldField
  input channel and no C-02 closure beyond this scale/indirect slice.
