# Continuum production producer v1 — Wave D G4b

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave D **G4b**
(Continuum production producer, the slice after Wave C's G4)
**Status:** **PASS — 13/13 checks** in [receipt.json](receipt.json). The authored Continuum effect
now reaches the unified view through the production `PlayerRuntime::unified_scene_input`
frame-input builder: the runtime owns a `ContinuumParticleProducer`, sets
`UnifiedRenderFrameInput.particles = Some(...)` with `resident_state = true`, and the cached
`AdvancedParticlesGpuRunner::step_resident` seeds once and then steps GPU-resident state in
place.

This closes the **producer leg** of C-02 at proof level only. It is **not** the full C-02 gate
(no 100k/60 Hz/timing, no alive compaction/indirect draw, no spawn channel, no IR recipe). See
[Residuals](#residuals--not-claimed).

Authority: [closure board](../continuum-tessera-closure-board.md) · [next-wave brief §2](../continuum-tessera-next-wave-brief.md) ·
[Wave C predecessor](../continuum-persistent-runtime-v1/README.md) · machine receipt:
[receipt.json](receipt.json) · hash manifest: [manifest.json](manifest.json) ·
authored effect: [authored_effect.json](../continuum-persistent-runtime-v1/authored_effect.json)
(sha256 `41454f24…7436e9`, compiled into the player as `AUTHORED_EFFECT_JSON`).

![effect off](capture-off.png) ![effect on](capture-on.png)

Same runtime, same scene, same camera, **the production player offscreen unified path**
(`PlayerRuntime::render_offscreen_unified_hdr`, 160×160, Apple M5 / Metal). Off is the tick-3
baseline before enabling. On is the tick-15 frame after the seed frame plus 11 resident steps
(12 resident steps total, 160 authored particles).

## What landed

### 1. Production owner — `crates/foreplay-player/src/continuum_producer.rs`

* `ContinuumEffectRecipe` — strict-serde (`deny_unknown_fields`) authored data document. It is
  the same Wave C recipe schema (`continuum.persistent-effect-recipe/v1`) with validation; **not**
  a `foreplay-ir` `ContinuumRecipe`.
* `ContinuumParticleProducer` — the persistent owner stored by `PlayerRuntime`:
  * holds the recipe, its sha256, and the **immutable authored seed** `AdvancedParticleSimInput`
    (`resident_state = true`) + seed sha256;
  * `enabled` defaults to `false`;
  * `frame_input(camera_pos, frame_index) -> Option<AdvancedParticleSimInput>` returns `None`
    while disabled, otherwise a clone of the seed with only the per-frame camera position and
    frame index refreshed (uniform-block inputs — **not** a particle-state write);
  * `ContinuumProducerStats { frames_emitted, last_frame_index }` counts the frames the runtime
    builder actually asked for the effect.
* `AUTHORED_EFFECT_JSON` is `include_str!` of the Wave C recipe, so the default effect has no
  runtime file dependency.

### 2. Runtime integration — `crates/foreplay-player/src/runtime.rs`

* New `PlayerRuntime` field `continuum_particles: Option<ContinuumParticleProducer>` (attached
  once; `None` by default, so existing players are unaffected).
* Public API: `attach_continuum_particle_effect(producer)`,
  `detach_continuum_particle_effect()`, `continuum_particle_effect[_mut]()`,
  `set_continuum_particle_effect_enabled(bool)` (returns `false` when none attached).
* `unified_scene_input` (the real builder used by `render_offscreen_unified_hdr`,
  `profile_offscreen_unified` and `render_windowed_raster`) now ends with:

  ```rust
  if let Some(producer) = self.continuum_particles.as_mut() {
      input.particles = producer.frame_input(camera_position, self.tick_count as u32);
  }
  ```

* The producer is owned by the runtime across frames: one attach, one toggle. Disabling is a
  **pause** — the cached runner keeps its seeded GPU buffers and counters; re-enabling continues
  the resident state without a re-seed/re-upload.

### 3. Proof binary — `crates/foreplay-player/src/bin/continuum_production_producer_proof.rs`

It drives only the production path, on a normal `IrScene` (slab + key light + `Camera3D`):

```
PlayerRuntime::new(scene)
PlayerRuntime::attach_continuum_particle_effect(producer)        // once, disabled
 3 × (step_frame(1/60) -> render_offscreen_unified_hdr(160,160)) // off warm-up + capture
PlayerRuntime::set_continuum_particle_effect_enabled(true)
 12 × (step_frame -> render_offscreen_unified_hdr)
      -> unified_scene_input -> producer.frame_input -> input.particles = Some(...)
      -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
PlayerRuntime::set_continuum_particle_effect_enabled(false)
 2 × (step_frame -> render_offscreen_unified_hdr)
```

It records per-frame `GpuAllocMetrics` + the cached runner's `ParticleResidencyMetrics` deltas,
hashes every enabled frame, captures off/seed/final pixels, runs a **twin never-enabled runtime**
for the same tick/frame-index sequence (the aligned off control for the pixel diff), and replays
the whole sequence on a fresh runtime + fresh producer for determinism.

## Evidence (this run, `--steps 12`, 160×160)

| item | value |
|---|---|
| adapter | `Apple M5 (Metal) - Driver:  [IntegratedGpu]`, `is_hardware_accelerated() == true` |
| adapter_info | name `Apple M5`, backend `Metal`, device_type `IntegratedGpu` |
| recipe / seed | `continuum.ember_shell.resident.v1` seed 1337 · 160 particles · dt 1/60 s · trail cap 8 · ribbon 6 · tier `spike_not_100k` |
| recipe sha256 | `41454f24a0c7942f0eb835073cd43482889108888aff2c073d2ac97efc7436e9` |
| producer seed sha256 | `b6095cfaa277465f14e7df425f1b463f1828869921df06fbd478b16166e1552a` |
| off frame (tick 3) | hdr `52c54272…b35a7e`, rgba8 `315b897d…e87c2a`, draw_calls 2, triangles 24, particles_output absent, no particle runner |
| seed frame (tick 4, resident step 1) | state uploads **1** (10,240 B), trail uploads **1**, counter resets **1**, seeds **1**, uniform uploads 1; the runner/particle-path caches are created here (`buffers_created 12`, `textures_created 1`, `bind_groups_created 3`, `buffer_bytes_allocated 517728`); draw_calls 2 → 4, triangles 24 → 2264 |
| on frame (tick 15, resident step 12) | hdr `c01405a2…68e672`, rgba8 `4c419b57…0f990`, draw_calls 4, triangles 2264, `particles_output` present |
| 11 post-seed frames (ticks 5–15) | `particle_state_uploads = 0`, `trail_ring_uploads = 0`, `counter_resets = 0`, `resident_seeds = 0`; `resident_steps = 1` + `uniform_uploads = 1` each; `buffers_created = 0`, `textures_created = 0`, `bind_groups_created = 0`, `buffer_bytes_allocated = 0`; pipeline cache counts constant at render/compute/shader = 6/7/12 |
| final residency (12 steps) | `particle_state_uploads 1`, `particle_state_bytes_uploaded 10240`, `trail_ring_uploads 1`, `counter_resets 1`, `uniform_uploads 12`, `resident_seeds 1`, `resident_steps 12` |
| statefulness | 12 enabled frames → **12 distinct** HDR hashes; seed `5ddb2ccb…` → final `c01405a2…` |
| aligned off control (twin, tick 15) | hdr `606416ff…21195`, rgba8 `14845062…fc97335`, draw_calls 2, triangles 24; tick-3 twin off equals runtime off (`52c54272…`) |
| off→on HDR diff (aligned tick 15) | **12,399 / 25,600 pixels changed** (48.4%); mean abs channel delta **0.089441**; max **1.643**; on peak 1.658 vs off peak 1.000 |
| off again (tick 17, after 2 disabled frames) | particles_output absent; residency frozen at 12 steps; frame hdr `1debd864…b7be2e` **== same-tick never-enabled control** |
| deterministic replay | fresh runtime + fresh producer: same off hash, same 12 per-step hashes, same final on HDR + RGBA8 hashes |
| checks | **13 passed, 0 failed** |

`receipt.json` also contains the full per-step HDR/RGBA8 digests, the per-frame steady-state
deltas, and the harness wall-clock array. Timing is **harness-only CPU wall clock around
`render_offscreen_unified_hdr` including its normal pixel readback** (this run min 38.0 ms, max
2308 ms; the max is the first warm-up frame). **No GPU timestamps exist in this path** → GPU sim
ms / 60 Hz / p95 are `NOT_MEASURED`.

## Captures

| file | what |
|---|---|
| [capture-off.png](capture-off.png) | runtime A, tick 3, producer attached but disabled |
| [capture-off-control.png](capture-off-control.png) | twin runtime, tick 15, producer never enabled — the aligned off baseline for the pixel diff |
| [capture-on-step01.png](capture-on-step01.png) | runtime A, tick 4, seed frame / resident step 1 |
| [capture-on.png](capture-on.png) | runtime A, tick 15, after 12 resident steps |
| [capture-on-minus-off.png](capture-on-minus-off.png) | sqrt-tonemapped `abs(HDR(on) − HDR(aligned off control))` |

`off_control_matches_runtime_off` and `deterministic_replay` are the evidence that the twin
control and the replayed sequence are the same rendering sequence (only the particle effect
differs); the pixel delta at tick 15 is therefore attributed to the Continuum effect.

## Checks in `receipt.json` (all pass)

`hardware_adapter` · `off_frame_has_no_particle_runner` · `seed_frame_uploads_state_once` ·
`runtime_builder_sets_particles_some` · `steady_frames_no_state_upload_or_counter_reset` ·
`steady_frames_zero_gpu_alloc` · `steady_frames_pipeline_counts_constant` ·
`on_frames_progress_statefully` · `off_control_matches_runtime_off` ·
`effect_on_visible_pixel_delta` · `deterministic_replay` ·
`disabled_frames_do_not_step_or_emit_particles` ·
`effect_off_again_matches_same_tick_control`

The proof refuses to report `status: pass` if any check fails or `is_hardware_accelerated()` is
false (`hardware_adapter` is a check; exit code 1 on failure).

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-producer-target

# proof: writes receipt.json, manifest.json + 5 PNGs into this directory
cargo run -p foreplay-player --bin continuum_production_producer_proof -- \
    --out docs/design/continuum-production-producer-v1 --steps 12

# the stateful runner's existing tests (Wave C)
cargo test -p foreplay-render --lib gpu_particles_advanced::tests

# producer unit tests (recipe validation, deterministic seed, disabled/enabled emission)
cargo test -p foreplay-player --lib continuum_producer

# compile checks
cargo check -p foreplay-player --bin continuum_production_producer_proof
```

## Manifest

[manifest.json](manifest.json) lists sha256 + bytes for this directory's evidence files, the four
source files of this slice (`continuum_producer.rs`, `runtime.rs`, `lib.rs`,
`continuum_production_producer_proof.rs`), and the linked authored recipe; it also records the
`HEAD` at generation (`b59fcc9…`) and the check count. Regenerate it with the proof command; verify
with any sha256 checker, e.g.:

```bash
python3 - <<'EOF'
import json, hashlib
m = json.load(open("docs/design/continuum-production-producer-v1/manifest.json"))
for group, prefix in (("evidence_files", "docs/design/continuum-production-producer-v1/"),
                      ("source_files", ""), ("linked_inputs", "")):
    for e in m[group]:
        h = hashlib.sha256(open(prefix + e["path"], "rb").read()).hexdigest()
        assert h == e["sha256"], e["path"]
print("manifest OK")
EOF
```

## Residuals / NOT claimed

* **Not full C-02.** 160 particles is the authored spike, not 100k. No GPU timestamp / sim ms /
  60 Hz / p95 measurement (`NOT_MEASURED`); only harness wall clock incl. the renderer's normal
  pixel readback is recorded.
* **No alive compaction / indirect draw.** The unified draw is still full-array
  (`0..count*6` + full ribbon range); dead particles are degenerate in-shader.
* **No spawn / burst input channel.** The authored initial state is uploaded once; later frames
  only upload per-step uniforms and step state in place. No persistent sub-emitter
  (`step_resident` rejects `sub_emitter.is_some()`; the stateless oracle keeps it).
* **No IR recipe.** The authored document is still the proof-local
  `continuum.persistent-effect-recipe/v1`, not `foreplay-ir`'s `ContinuumRecipe`.
* **Trigger is API, not scene data.** The producer is attached/enabled through public
  `PlayerRuntime` methods (owner: `PlayerRuntime.continuum_particles`); there is no
  `IrScene`/node-property trigger yet. This is the real runtime frame-input builder, not a
  test-only builder, but the *effect attachment* is explicit.
* **Captured view is `PlayerRuntime::render_offscreen_unified_hdr`** (the player offscreen HDR
  view). `profile_offscreen_unified` and `render_windowed_raster` share `unified_scene_input`
  and would also receive `particles: Some(...)`, but they were not captured here; no editor
  viewport capture.
* **Disabling is a pause, not a reset.** The runner's seeded GPU state is kept (documented
  semantics). After disabling we measured: no further steps, and at the same tick the frame
  equals the never-enabled control; the initial-off hash is at a different tick/frame index, so
  it is not compared for equality.
* **Wall-clock numbers vary per run** (receipt.json is regenerated by the proof).
* **No Tessera / nanite / `ContinuumWorld` / Tier 0–2 changes**; no claim about "Continuum is
  live" beyond this opt-in runtime producer path.

## Files changed by this slice

* `crates/foreplay-player/src/continuum_producer.rs` (new)
* `crates/foreplay-player/src/runtime.rs` (additive: field + public toggle API + `unified_scene_input` hook)
* `crates/foreplay-player/src/lib.rs` (`pub mod continuum_producer;`)
* `crates/foreplay-player/src/bin/continuum_production_producer_proof.rs` (new)
* `docs/design/continuum-production-producer-v1/` (this README, `receipt.json`, `manifest.json`, 5 PNGs)
