# Continuum 100k production runtime v1 — Wave I G4i

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave I **G4i**
(Continuum 100k production runtime: scale `PlayerRuntime`'s `ContinuumParticleProducer` path to
100k capacity and measure state/alloc/perf honestly)
**Status:** **PASS — 19/19 checks** in [receipt.json](receipt.json).

The actual player runtime path now runs a **100,000-particle IR-authored effect** for **24
resident steps** through `PlayerRuntime::unified_scene_input`:

```text
PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer)     // once, disabled
PlayerRuntime::set_continuum_particle_effect_enabled(true)
PlayerRuntime::step_frame(1/60)
PlayerRuntime::render_offscreen_unified_hdr(192, 192)
  -> PlayerRuntime::unified_scene_input(...)
       -> ContinuumParticleProducer::frame_input(camera_pos, tick)   // particles: Some
  -> WgpuRenderDevice::render_scene_unified_hdr(...)
       -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
```

It seeds once (6,400,000 B of particle state), then on 23 post-seed frames uploads **0** particle
state, **0** trail ring, **0** counter resets, allocates **0** GPU buffers/textures/bind groups,
while the GPU compaction alive count moves **100,000 → 47,420** and renderer draw calls go
**2 → 4** (the two GPU-indirect particle draws).

This is a proof-level 100k runtime path, not full C-02. **No valid full-frame GPU timing is
claimed** (see [Timing](#timing)). GPU particle-compute timestamps exist only
in the standalone [Wave E indirect-scale proof](../continuum-indirect-scale-v1/README.md), whose
trail layout differs (see below).

Authorities: [closure board](../continuum-tessera-closure-board.md) ·
[Wave E IR consumer](../continuum-ir-recipe-consumer-v1/README.md) ·
[Wave D production producer](../continuum-production-producer-v1/README.md) ·
[Wave E indirect scale](../continuum-indirect-scale-v1/README.md) ·
machine receipt [receipt.json](receipt.json) · hash manifest [manifest.json](manifest.json) ·
100k IR recipe [continuum.ember_shell.runtime_100k.v1.json](continuum.ember_shell.runtime_100k.v1.json).

![effect off](capture-off.png) ![effect on, step 24, 47,420 alive](capture-on.png)
![sqrt-tonemapped HDR delta](capture-on-minus-off.png)

Same runtime, same scene, same camera, 192×192, Apple M5 / Metal. Off = tick 3 before enabling.
On = tick 27 after 24 resident steps (47,420 of 100,000 alive; GPU indirect billboard args
`[284520, 1, 0, 0]`, ribbon args `[1707120, 1, 0, 0]`). The on frame saturates at the centre
because 100k ember-coloured additive billboards/trails are 625× the 160-particle spike — the
capture is an existence/pixel-delta receipt, not an art-directed exposure.

## What landed

| file | change |
|---|---|
| [crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs](../../../crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs) | **new** proof binary. Drives only the production `PlayerRuntime` path; records per-step `ParticleResidencyMetrics` / `ParticleCompactionMetrics` / `GpuAllocMetrics` deltas, renderer draw calls, HDR+RGBA8 hashes, verification compaction readback (alive set + indirect args), aligned off control and a deterministic replay. |
| [crates/foreplay-player/src/continuum_producer.rs](../../../crates/foreplay-player/src/continuum_producer.rs) | additive `render_radius_scale()` / `set_render_radius_scale(f32)` (the same renderer-only knob `AdvancedParticleSimInput::with_render_radius_scale` already exposed; never simulation state, never changes the seed sha) + `hundred_k_ir_recipe_builds_a_100k_resident_seed_without_schema_fork` test |
| [crates/foreplay-render/src/unified_pipeline.rs](../../../crates/foreplay-render/src/unified_pipeline.rs) | additive `UnifiedSceneRenderer::particle_compaction_readback_with_device(&Device, &Queue)`; existing `particle_compaction_readback(Some(&WgpuRenderDevice))` delegates to it (same verification-only staging readback; the frame path never calls it) |
| [continuum.ember_shell.runtime_100k.v1.json](continuum.ember_shell.runtime_100k.v1.json) | **new** validated `foreplay.ir.continuum-recipe/v1` document, sha256 `8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e` (1744 B) |
| [docs/design/continuum-100k-runtime-v1/](.) | this README, receipt, manifest, 6 PNG captures |

No Tessera, nanite, editor, or `gpu_particles_advanced.rs` changes. The write scope was
`runtime`/`producer`/proof plus the two small additive renderer/producer accessors above.
Both `foreplay-ir` and the recipe schema are unchanged (no schema fork).

### The 100k IR recipe (data-only)

Derived from `ContinuumRecipe::ember()`; only these JSON paths differ (also listed in the receipt
as `recipe.data_only_differences_from_ember_json_paths`):

| path | ember (160 spike) | 100k runtime recipe | why |
|---|---|---|---|
| `asset_id` | `continuum.ember_shell.resident.v1` | `continuum.ember_shell.runtime_100k.v1` | distinct IR identity |
| `source_revision` | `continuum-persistent-runtime-v1/authored_effect.json` | `continuum-100k-runtime-v1` | provenance |
| `particle_count` | 160 | **100,000** | the scale gate |
| `budget.particle_cap` | 160 | **100,000** | cap ≥ count |
| `budget.tier` | `spike_not_100k` | **`target_100k_60hz`** | validated 100k tier (declaration only, not a measured 60 Hz claim) |
| `budget.target_frame_time_ms` | null | 16.666668 | authored budget declaration, not enforced/measured |
| `emitter.lifetime_s` | `[2.5, 4.5]` | **`[0.12, 0.65]`** | so the 24-step (~0.4 s) window crosses deaths and the GPU-compacted alive count visibly falls |

Everything else is ember: `seed = 1337`, `dt = 1/60`, `trail_capacity = 8`, `ribbon.sections = 6`,
the same sphere-shell emitter, forces and colours. The renderer radius is **not** an IR field: the
proof opts into the existing renderer-only billboard multiplier **`render_radius_scale = 0.16`**
via the additive producer setter (the same 0.16 the Wave E indirect-scale proof used for its
100k billboards). `set_render_radius_scale` changes only the billboard size; `seed_sha256` stays
`05dd768c1b637635c3f2f85c56033a04e1e7a5e95c805866a94a705d4d66c1f5`.

## Measured result (this run)

`Apple M5 (Metal) - Driver: [IntegratedGpu]`, `hardware_accelerated=true`; 192×192; 3 off warm-up
frames → capture off → enable → **24 enabled steps** (ticks 4–27) → 2 off frames.

| item | value |
|---|---|
| capacity / count / layout | **100,000** particle slots (`readback.particle_slots == 100000` every step), trail capacity 8, ribbon sections 6, dt 1/60, seed 1337 |
| IR recipe | `foreplay.ir.continuum-recipe/v1`, format 1, `continuum.ember_shell.runtime_100k.v1`, sha256 `8e8b1c6e…`, matches on disk |
| seed frame (tick 4, step 1) | `particle_state_uploads=1`, **6,400,000 B** (100000×64); `trail_ring_uploads=1` (100000×8×16 = 12,800,000 B layout); `counter_resets=1`; `resident_seeds=1`; `resident_steps=1`; `uniform_uploads=1`; alloc delta **17 buffers / 197,908,112 B / 4 bind groups / 1 texture** |
| verification readback (harness only) | after the seed snapshot: +4 staging buffers / 800,032 B (400,016 u32 + 400,016 u32 + two 16 B args); not part of the frame path |
| 23 post-seed frames (steps 2–24) | **particle_state_uploads 0, trail_ring_uploads 0, counter_resets 0, resident_seeds 0**, uniform_uploads 1 + resident_steps 1 each; **buffers/textures/bind-groups created 0, buffer bytes 0** (incl. readback); pipeline cache counts constant 6/7/12 |
| final residency (24 steps) | state uploads **1**, state bytes **6,400,000**, trail uploads **1**, counter resets **1**, seeds **1**, uniform uploads **24**, resident steps **24** |
| enabled-window alloc delta | 21 buffers / 198,708,144 B / 4 bind groups / 1 texture (17 seed buffers + 4 readback staging); seed baseline 47/17,342,336 before enabling |
| **GPU-compacted alive count** | step 1 **100,000** → step 7 100,000 → step 8 97,547 → step 12 85,049 → step 24 **47,420** (monotonic; equals the independent seed-lifetime predicate at every step) |
| **indirect args** | step 1 billboard `[600000, 1, 0, 0]` / ribbon `[3600000, 1, 0, 0]` → step 24 `[284520, 1, 0, 0]` / `[1707120, 1, 0, 0]`; `args_consistent=true` every step; alive & trail index lists strictly ascending, in range; trail_count == alive_count (ember emits trails) |
| compaction | 24 steps → **72 dispatches** (3 per step: block counts → scan → scatter), **0 CPU indirect-arg uploads**, 24 harness-only readbacks; per-step frame-path delta `alive_compaction_steps=1, compaction_dispatches=3, indirect_arg_cpu_uploads=0` |
| **renderer draw calls** | off **2** → seed **4** → on **4** (one extra billboard `draw_indirect` + one ribbon `draw_indirect`); CPU triangle telemetry stays 24 (GPU-driven particle triangles are not CPU-counted) |
| on frame (tick 27, step 24) | hdr `15359df1…d5e174`, rgba8 `65608ef8…622bd68`, `particles_output` present; 24 enabled frames → 24 distinct HDR hashes (step1 `5d004dd2…`) |
| aligned off control (twin, tick 27) | hdr `7ee966a5…`, rgba8 `490dbc34…`, draw_calls 2; off→on **19,842 / 36,864 px changed (53.82 %)**, mean abs channel Δ **0.868690**, max **13.329**, on peak 13.344 vs off 1.000 |
| off again (tick 29) | `particles_output` absent, residency frozen at 24 steps, hdr **equals the same-tick never-enabled twin** |
| deterministic replay | fresh `PlayerRuntime` + fresh producer: off hash, all 24 per-step HDR hashes, final on HDR + RGBA8, alive series all match exactly |
| checks | **19 passed, 0 failed** |

Alive series (`receipt.json` → `alive_checkpoints`, one per step):
`100000, 100000, 100000, 100000, 100000, 100000, 100000, 97547, 94358, 91218, 88146, 85049,
81913, 78817, 75600, 72389, 69344, 66323, 63148, 60018, 56937, 53842, 50705, 47420`.
The count is the GPU compaction output (`billboard_args[0] / 6`), read back only after the
per-step metrics snapshot; it matched the independent seed-lifetime predicate at all 24 steps.
Every step's row is in `receipt.json` → `step_rows` (residency delta, compaction delta,
verification-readback delta, allocation delta, alive/trail counts, args, draw calls, hashes, wall).

### Timing

* **GPU full-frame timing: NOT_MEASURED — no valid full-frame timing is claimed.** The unified
  renderer's encoder-level GPU profile failed on this host in Wave E (`Invalid GPU timestamps for
  geometry_shadows`) and the Wave G/H timestamp retries found the Metal query values unreliable
  (hard inversions, correlation ≈ 0); none of those numbers is used or re-labelled here.
* **GPU particle-compute timing for this runtime path: NOT_MEASURED.** This frame path calls the
  untimed `step_resident`; no timestamp query is recorded.
* **Reference only — standalone Wave E indirect-scale proof** (different config: 100,000 particles,
  90,000 alive at step 1, seed 20261221, **trail_capacity 2, ribbon_sections 1**, 120 samples):
  GPU `QueryType::Timestamp` particle compute **p50 0.665417 ms / p95 0.732458 ms** (total of the
  four particle compute stages only — not a frame claim). It was not robust: three runs of that
  binary gave p95 **0.8022 / 2.2598 / 0.7325 ms**; the 60 Hz *step* budget passed all three, the
  strict 2 ms p95 target did not. That is a standalone runner with a 36× smaller trail geometry
  (trail 2 / 1 section vs trail 8 / 6 sections here), so it is **not** this path's timing.
* **Harness CPU wall clock** around `PlayerRuntime::render_offscreen_unified_hdr` (includes the
  normal pixel readback and the producer's per-frame seed clone; dev profile, host was building
  other targets concurrently). Recorded receipt: full 29-frame sequence count 29, **p50 134.08 ms,
  p95 747.89 ms**, min 76.67, max 1655.43, mean 222.66; seed frame 747.89 ms; 23 steady frames
  p50 **140.74 ms**, p95 **242.25 ms**, max 433.99. Earlier in-session runs of the same binary
  gave steady p50 258.8 / 367.1 ms — the host was loaded and the numbers are noisy. These are CPU
  wall measurements **not GPU or 60 Hz claims**.
* `AdvancedParticleSimOutput::dispatch_ms` (recorded per step as
  `particle_step_encode_cpu_ms`) is a CPU encode elapsed, not GPU time.

## Commands (isolated target)

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-100k-runtime-target

# proof (dev profile): writes receipt.json, manifest.json + 6 PNGs into this directory
cargo run -p foreplay-player --bin continuum_100k_runtime_proof -- \
    --out docs/design/continuum-100k-runtime-v1 --steps 24 --size 192

# producer unit tests (now 6, incl. the 100k IR recipe test)
cargo test -p foreplay-player --lib continuum_producer

# compile check
cargo check -p foreplay-player --bin continuum_100k_runtime_proof
```

The proof refuses `status: pass` if any check fails or the adapter is not hardware-accelerated
(exit 1). It defaults to `--steps 24 --size 192 --capture-step <last>`; `--capture-step n` lets a
longer run keep the aligned on capture at a still-alive frame.

Recorded results of these commands (same isolated target):

* 100k proof → **PASS, 19/19 checks**, receipt `status: "pass"`.
* `cargo test -p foreplay-player --lib continuum_producer` → **6 passed, 0 failed** (472
  filtered out) — the 5 existing tests plus
  `hundred_k_ir_recipe_builds_a_100k_resident_seed_without_schema_fork`.
* Regression: the earlier 160-particle binary
  (`cargo run -p foreplay-player --bin continuum_production_producer_proof -- --out /tmp/continuum-100k-producer-regression --steps 12`)
  → **13/13 checks pass**, same hashes and 12,399/25,600 px diff as its Wave E receipt; the
  additive `render_radius_scale` default (1.0) does not change the old path.

## Checks in `receipt.json` (all 19 pass)

`hardware_adapter` · `recipe_is_validated_100k_ir_recipe` · `off_frame_has_no_particle_runner` ·
`seed_frame_uploads_100k_state_once` · `runtime_builder_sets_particles_some` ·
`two_indirect_particle_draw_calls` · `steady_frames_no_state_upload_or_counter_reset` ·
`steady_frames_zero_gpu_alloc` · `steady_frames_pipeline_counts_constant` ·
`gpu_compaction_alive_matches_seed_lifetime_predicate` ·
`alive_starts_at_100k_and_gpu_compaction_decays_it` ·
`compaction_args_consistent_stable_and_trail_parity` ·
`compaction_three_dispatches_per_step_zero_arg_uploads` · `on_frames_progress_statefully` ·
`off_control_matches_runtime_off` · `effect_on_visible_pixel_delta` · `deterministic_replay` ·
`disabled_frames_do_not_step_or_emit_particles` · `effect_off_again_matches_same_tick_control`

## Captures

| file | what |
|---|---|
| [capture-off.png](capture-off.png) | runtime A, tick 3, producer attached but disabled |
| [capture-off-control.png](capture-off-control.png) | twin never-enabled runtime at tick 27 — aligned off baseline for the pixel diff |
| [capture-on-step01.png](capture-on-step01.png) | runtime A, tick 4, seed frame / resident step 1, 100,000 alive |
| [capture-on.png](capture-on.png) | runtime A, tick 27, after 24 resident steps, 47,420 alive |
| [capture-on-final.png](capture-on-final.png) | final enabled frame (same image as `capture-on.png` when capture step == last step) |
| [capture-on-minus-off.png](capture-on-minus-off.png) | sqrt-tonemapped abs HDR difference at tick 27 |

## Manifest

[manifest.json](manifest.json) lists sha256 + bytes for the evidence files (6 PNGs, recipe,
receipt, README) and the source files of this slice, plus the recipe sha256, parameters, base
commit and check count. Verify with:

```bash
python3 - <<'EOF'
import json, hashlib
m = json.load(open("docs/design/continuum-100k-runtime-v1/manifest.json"))
for group, prefix in (("evidence_files", "docs/design/continuum-100k-runtime-v1/"),
                      ("source_files", ""), ("linked_inputs", "")):
    for e in m[group]:
        if "sha256" not in e:
            continue
        h = hashlib.sha256(open(prefix + e["path"], "rb").read()).hexdigest()
        assert h == e["sha256"], e["path"]
print("manifest OK")
EOF
```

## Limits / NOT claimed

* **Not full C-02 / not 60 Hz.** No valid full-frame GPU timing (see above); the harness CPU wall
  clock is loaded/noisy and includes readback. The 100k recipe's `target_100k_60hz` tier is an
  authored declaration, not a measured 60 Hz claim.
* **Apple M5 Metal only** (`IntegratedGpu`); no cross-backend validation.
* **The on capture is saturated** (100k additive ember-colour billboards/trails at the ember
  colour/radius scale with billboard multiplier 0.16). It proves presence and a pixel delta; it
  is not an art-directed look.
* **Radius scale is a runtime knob, not IR data.** `render_radius_scale = 0.16` is set through the
  additive producer setter; the IR recipe has no field for it. The recipe counts/budget/lifetime
  are data-only; a future IR visual field would remove this setter step.
* **Per-frame CPU seed clone remains.** `ContinuumParticleProducer::frame_input` still clones the
  authored seed each enabled frame (6.4 MB particles + 12.8 MB trail ring = 19.2 MB); the "no
  state upload" claim is about GPU buffers, not CPU copy traffic. The measured wall includes it.
  `AdvancedParticleSimInput` also refills the whole runner scratch trail ring each step in
  `gpu_particles_advanced.rs` (CPU work, not an upload); not optimised in this slice.
* **Alive counts come from a verification-only readback.** `particle_compaction_readback_with_device`
  maps staging buffers and submits a copy after the step; it is harness-only, not in the frame
  path, and it added 4 staging buffers / 800,032 B on the seed step.
* **Forces**: `AdvancedParticleSimInput` carries gravity + drag only; the 13-field
  `ContinuumEmitterConfig` converts but curl/bounce/fluid/SDF are not consumed by this resident
  path. **No spawn/burst/sub-emitter channel** exercised here; no `emit_trail=false` case.
* **No editor/catalog/cook/scene-node binding.** The effect is attached/enabled through public
  `PlayerRuntime` methods; the offscreen unified HDR entry point is captured; the windowed
  zero-copy path (which shares `unified_scene_input`) and the editor viewport are not.
* **Tessera / nanite / ContinuumWorld / Tier 0-2**: untouched. **No full C-02 closure** claim.

### Residuals for a later wave

* A frame-path GPU compute timing receipt for this 100k trail layout (8 cap / 6 sections) is still
  missing — the only GPU numbers are the standalone Wave E run (trail 2 / 1 section) and the
  Metal timestamp path has been unreliable.
* The 19.2 MB per-frame CPU seed clone and the per-step trail scratch copy are obvious next
  costs to remove (e.g. borrow/cached frame input instead of cloning the seed in `frame_input`).
* A release-profile timing run on an idle host would make the CPU wall numbers meaningful; this
  receipt deliberately reports no valid full-frame GPU time.
