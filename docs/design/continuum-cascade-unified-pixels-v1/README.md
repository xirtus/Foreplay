# Continuum cascade unified pixels v1 — Wave K G4l

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave K **G4l**
(Cascade unified pixels: show cascade-generated gen2 particles in a unified renderer capture with
off/on and pixel diff; no invisible-only proof)

**Status:** **PASS — 19/19 checks** in [receipt.json](receipt.json), hashes in
[manifest.json](manifest.json).

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[Wave H G4h cascade](../continuum-subemitter-cascade-v1/README.md) ·
[Wave I G4i 100k runtime](../continuum-100k-runtime-v1/README.md).

Wave H proved the resident sub-emitter cascade only at the particle-runner level (no unified
pixels). This slice puts the same generation-tagged `gen0 -> gen1 -> gen2` cascade through the
**production unified path** and captures the pixels:

```text
PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer)
PlayerRuntime::set_continuum_particle_effect_enabled(true)
PlayerRuntime::step_frame(1/60)
PlayerRuntime::render_offscreen_unified_hdr(256, 256)
  -> PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input
       -> UnifiedRenderFrameInput.particles = Some(seed with resident_state, sub_emitter, capacity 54)
  -> WgpuRenderDevice::render_scene_unified_hdr
       -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
```

![step 10: 1 gen0 + 8 gen1 + 4 gen2 alive](capture-step10-coexist.png)
![step 10: gen2-only contribution (cascade minus same-tick max_generation=1 control)](capture-step10-gen2-diff.png)
![step 23: gen2-only frame (4 gen2 alive, gen0=gen1=0)](capture-step23-gen2-only.png)
![step 23: gen2-only minus aligned off control](capture-step23-gen2-minus-off.png)

## Setup (small, deterministic, no regular spawn)

* **Recipe:** [continuum.cascade_pixels.v1.json](continuum.cascade_pixels.v1.json), sha256
  `f029586d…c350`, a validated `foreplay.ir.continuum-recipe/v1` document derived data-only from
  `ContinuumRecipe::ember()` (differences vs ember by JSON path are in `receipt.recipe`):
  6 generation-0 parents, lifetime `[0.04, 0.24]` s, no trails (`emit_trail=false`,
  `trail_capacity=2`, `ribbon.sections=1`), emissive orange `[0.90, 0.30, 0.08]`,
  radius `[0.06, 0.09]` m, seed 1337, `dt = 1/60`. Budget cap 54.
* **Cascade (renderer-side):** OnDeath, `spawn_count=2`, `inherit_velocity=0.35`,
  `speed_spread=2.0`, `child_lifetime = 4.5·dt = 0.075` s, `child_radius=0.055`,
  `child_color=[0.18, 0.85, 0.35]`, shared child ring `[6..54)` (48 slots),
  `max_generation=2`; resident capacity 54 (6 parents + 48 child slots). Ring never wraps
  (36 children total).
* **Timing:** deterministic seed gives parent death steps 5, 7, 7, 9, 9, 14 → gen1 births; gen1
  dies 5 steps after birth → gen2 births; gen2 dies 5 steps later and emits nothing.
* **View:** 256×256 offscreen unified HDR, same IrScene/camera as the 100k proof
  (camera eye `[0,0.55,3.6]`, target `[0,0.2,0]`, fov 45; FloorSlab, Key light). 3 producer-off
  warm-up frames → 24 enabled steps (one `step_frame(1/60)` before each render) → 2 disabled frames.
* **Control (`max_generation=1`):** same recipe, same seed, same scene/tick sequence, same
  `spawn_count`/ring; only the generation cap differs. It shares gen0/gen1 counts with the
  cascade at every step and never has a gen2 particle.
* **Aligned off control:** a fresh runtime with the producer attached but never enabled, stepped
  to the same tick (same temporal history length).

No regular spawn: the producer's frame input has empty `resident_spawns` / `resident_bursts`
and the final `ParticleSpawnMetrics` are all zero (`spawn_requests=0`, `spawn_slots_appended=0`,
`burst_dispatches=0`, `burst_descriptor_uploads=0`, `spawn_rejections=0`). Children are generated
only by the resident sub-emitter and carry the `state_meta[0]` high-24-bit generation tag.

## Generation counts (GPU readback, per step)

`generation_alive` is counted from the unified runner's post-step particle storage
(`AdvancedGpuParticle::generation()`), read back through the opt-in `debug_readback` path; it is
cross-checked against the generation of each slot in the GPU-compacted `alive_indices` list.

| step | gen0 | gen1 | gen2 | queued events | spawned children | child cursor |
|---|---|---|---|---|---|---|
| 1 | 6 | 0 | 0 | 0 | 0 | 0 |
| 5 | 5 | 2 | 0 | 1 | 2 | 2 |
| 7 | 3 | 6 | 0 | 2 | 4 | 6 |
| 9 | 1 | 10 | 0 | 2 | 4 | 10 |
| **10** | **1** | **8** | **4** | 2 | 4 | 14 |
| 12 | 1 | 4 | 12 | 4 | 8 | 22 |
| 14 | 0 | 2 | 20 | 5 | 10 | 32 |
| 19 | 0 | 0 | 4 | 2 | 4 | 36 |
| 23 | **0** | **0** | **4** | 0 | 0 | 36 |
| 24 | 0 | 0 | 0 | 0 | 0 | 36 |

* **Three-generation coexistence at step 10:** 1 gen0 + 8 gen1 + 4 gen2.
* **Gen2-only at step 23:** 0 gen0 + 0 gen1 + 4 gen2.
* **Exhausted at step 24:** zero alive; the 4 gen2 deaths emit 0 events (generation cap), cursor
  stays 36. Step 24+ stays empty.
* Totals over 24 steps: sum `queued_spawn_events=18` (gen0 6 + gen1 12), sum
  `spawned_children=36`, final `next_child_cursor=36`, `overflow_children=0`,
  sum `parent_deaths=42` (cascade mode counts every death in the widened emitter window:
  gen0 6 + gen1 12 + gen2 24). The 18 queued events are the generations that pass the gate.
* All 24 steps: state generation counts == generation counts of the GPU-compacted alive index
  list; `alive_state == alive_compaction`; `alive_indices` strictly ascending and in range;
  `billboard_args == [alive*6, 1, 0, 0]` (`args_consistent=true`).
* All 24 steps match the CPU oracle `step_advanced_particles_cpu` (generation counts, queued
  events, spawned children, overflow, child cursor) on the same capacity-54 input.

## Pixel evidence

### A. Gen2 contribution at matched gen0/gen1 counts (step 10)

Cascade-on `[1 gen0, 8 gen1, 4 gen2]` versus the same-tick `max_generation=1` control
`[1 gen0, 8 gen1, 0 gen2]`: the other generations (and camera, lights, frame index) are
identical, so the HDR difference is exactly the 4 cascade gen2 particles.

| quantity | value |
|---|---|
| cascade HDR sha256 | `754a8d02a2f5289d13889b2796103ee9d4a36d626da2860d8e583c6fe88a0f80` |
| control HDR sha256 | `865052125d5d50339b7c5af2bbdd1a1a5e893c8355937773e7262e601fe0af13` |
| cascade RGBA8 sha256 | `452e6ec6539de4e343710a80c13dbc375b8a407b1b7a3c9ff4051443ac2bf615` |
| control RGBA8 sha256 | `4ac03a6c6ec996cef898737d026b9e7b1e1bbc3801898cff92722b6ede2d4d2d` |
| changed pixels | **481 / 65,536 (0.734 %)** (HDR channel Δ > 1e-5) |
| mean abs channel Δ | 0.005061 |
| max abs channel Δ | 1.699 |
| on / off peak channel | 3.691 / 3.691 (gen0+gen1 already saturate the peak; the diff is the gen2 pixels) |

Control of the baseline: at **step 1** both runs have `[6,0,0]` and identical HDR
(`d6b36aaa…`), changed pixels 0 — the runs are aligned before the cascade can differ.
The rendered normalised PNGs are [cascade step 10](capture-step10-coexist.png) and
[control step 10](capture-step10-control-maxgen1.png); the diff image is
[capture-step10-gen2-diff.png](capture-step10-gen2-diff.png).

### B. Gen2-only frame versus aligned off (step 23)

Cascade `[0, 0, 4]` (only the 4 cascade gen2 particles alive) versus the never-enabled aligned
off control at the same tick. There are no other particle generations in the frame.

| quantity | value |
|---|---|
| cascade HDR sha256 | `af1ecd6ac1038fb947e5ca03014e8209a8017070337478eb83905dd45ee55589` |
| aligned off HDR sha256 | `79fc2e9866fd4a6aae5dacf4de09884f35df1e48c921bd9f8acb714c5bc06d21` |
| cascade RGBA8 sha256 | `b7fd8a3c68032d74145f7f9e35ad7d969cec7bc0448fb3d8a75e760dcd7a1057` |
| aligned off RGBA8 sha256 | `4861c82e842fbbc01db6ddf10818a441f63344dd7684b9c36f932e8d4be474bb` |
| changed pixels | **1426 / 65,536 (2.176 %)** |
| mean abs channel Δ | 0.019733 |
| max abs channel Δ | 3.398 |
| on / off peak channel | 3.418 / 1.000 |

The `max_generation=1` control at step 23 has `[0, 0, 0]` alive and its HDR equals the aligned
off control (0 changed pixels). Exhausted step 24: `[0,0,0]`, queued events 0, HDR
`dda33d77…` ≠ gen2-only HDR. `draw_calls` on an enabled frame = 4 vs off = 2 (the two
GPU-indirect particle draws — billboard + ribbon — appear even though no trail vertices are
emitted).

## Residency / determinism

* Seed frame (step 1): `particle_state_uploads=1` (3,456 B = 54 slots × 64),
  `trail_ring_uploads=1`, `counter_resets=1`, `resident_seeds=1`,
  `particle_state_bytes=3456`. Steps 2..24: 0 state uploads, 0 trail uploads, 0 counter resets,
  0 resident seeds; `uniform_uploads=1`, `resident_steps=1` per step (cumulative
  `resident_steps=24`, `uniform_uploads=24`). No state is uploaded again while children are
  created by the GPU.
* `compaction_dispatches=72` (3/step), `indirect_arg_cpu_uploads=0`,
  `compaction_readbacks=24` (harness-only, one per step).
* Deterministic replay (fresh `PlayerRuntime` + fresh producer, same sequence): all 24 per-step
  HDR and RGBA8 hashes match, generation counts + cursor + sub-emitter counters match, off frame
  matches. After disabling: 2 off frames do not step (`resident_steps` stays 24,
  `frames_emitted=24`, no `particles_output`), and the off-again frame equals the never-enabled
  twin at the same tick (29).
* `off_control_matches_runtime_off`: a never-enabled twin at tick 3 reproduces the runtime's
  off frame (`29d6284f…`).
* Harness-only details: the proof opts into `debug_readback`, so the unified renderer calls
  `step_resident_with_readback` for these frames (the default frame path still calls the
  zero-readback `step_resident`). That readback allocates staging buffers; no zero-alloc claim is
  made. The readback-inclusive wall clock is recorded in `receipt.timing` (loaded host, debug
  build) — **not** a GPU timing claim.

## What changed (minimal additive runtime/producer)

| file | change |
|---|---|
| [crates/foreplay-player/src/bin/continuum_cascade_unified_pixels_proof.rs](../../../crates/foreplay-player/src/bin/continuum_cascade_unified_pixels_proof.rs) | **new** proof binary: runs cascade-on, `max_generation=1` control, aligned never-enabled off control and a deterministic replay through `PlayerRuntime`; records HDR/RGBA8 hashes, diffs, generation tags, counters, residency/spawn metrics; writes receipt, manifest and PNGs |
| [crates/foreplay-player/src/continuum_producer.rs](../../../crates/foreplay-player/src/continuum_producer.rs) | additive `set_sub_emitter(Option<SubEmitterConfig>)`, `sub_emitter()`, `resident_capacity()`, `debug_readback_enabled()`, `set_debug_readback_enabled(bool)`; `frame_input` now carries the opt-in debug flag (default false, unchanged path). `set_sub_emitter` validates before mutating, reserves `max(particle_count, child_pool_offset+child_pool_len)` resident capacity, and never changes `seed_sha256` / recipe hash. New unit test. |
| [crates/foreplay-render/src/unified_pipeline.rs](../../../crates/foreplay-render/src/unified_pipeline.rs) | stage 3 resident path honours the existing `AdvancedParticleSimInput::debug_readback` opt-in by calling `step_resident_with_readback`; default (`false`) still calls `step_resident`. No other pipeline change. |
| [docs/design/continuum-cascade-unified-pixels-v1/](.) | this README, [receipt.json](receipt.json), [manifest.json](manifest.json), recipe + 10 PNG captures |

No `gpu_particles_advanced.rs` change (the Wave H cascade machinery is reused as-is), no IR schema
change, no editor/nanite/Tessera change. The sub-emitter config is a producer-side runtime
opt-in because the IR recipe schema has no sub-emitter fields.

## Commands (isolated target dir)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-cascade-pixels-target

cargo test -p foreplay-player --lib continuum_producer
# -> 7 passed; 0 failed; 472 filtered out

cargo run -p foreplay-player --bin continuum_cascade_unified_pixels_proof -- \
    --out docs/design/continuum-cascade-unified-pixels-v1
# -> PASS: 19 checks (receipt.json + manifest.json + PNGs)
```

The proof refuses `status: pass` (exit 1) unless the adapter is hardware-accelerated and every
check passes. `--steps` must be at least 24 and `--size` at least 32.

## Limits / NOT claimed

* **No GPU timing claim** — only a harness CPU wall clock around
  `render_offscreen_unified_hdr` (includes pixel readback, opt-in debug readback and the
  per-frame producer seed clone). No GPU timestamp query is recorded.
* **Apple M5 / Metal only** (hardware adapter); no cross-backend validation.
* **Not C-02 / not 60 Hz**: this is a small 6-parent existence/pixel-attribution proof, not the
  100k timing gate.
* The resident producer path consumes **gravity + drag only** (`AdvancedParticleSimInput`);
  curl/bounce/fluid/SDF fields convert into `ContinuumEmitterConfig` but are not consumed here.
* No trails (`emit_trail=false`): the particle billboard channel is the only visual; the ribbon
  indirect draw is still recorded with 0 vertices. No `emit_trail=true` case is exercised.
* **Coexist-stage peak channels are equal (3.691)** — gen0+gen1 already saturate the billboard
  peak, so the gen2 attribution at step 10 is the changed-pixel diff against a control with the
  same gen0/gen1 counts, not a peak increase; the gen2-only step 23 frame does show a peak rise
  (1.000 → 3.418).
* The opt-in debug readback is a harness path (`step_resident_with_readback`); the default
  unified frame path is still zero-readback `step_resident`. The staging buffers allocate on
  first use (no zero-alloc claim).
* Sub-emitter configuration is the additive producer runtime setter; the IR recipe has no
  sub-emitter schema fields. `seed_sha256` (`f711e5cc…`) and the recipe hash (`f029586d…`) are
  unchanged by `set_sub_emitter`; `set_sub_emitter` reserves `resident_capacity=54`.
* CPU-oracle parity is over generation counts / sub-emitter counters / cursor (not a claim of
  bit-identical full particle state).
* Generation tags live in the high 24 bits of `state_meta[0]` (Wave H); code using those bits for
  anything else would conflict.
* No editor/catalog/cook/registry/scene-node binding: attached/enabled through the public
  `PlayerRuntime` API. Windowed zero-copy path not captured. Tessera/nanite/ContinuumWorld
  untouched.
