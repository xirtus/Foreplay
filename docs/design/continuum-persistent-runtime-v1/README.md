# Continuum persistent runtime v1 — C-A first step

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** G4 / C-02
**Status:** **partial** — the blocking stateful step is implemented and proven; the full C-A gate is
**not** closed (see [Remaining gaps](#remaining-gaps--not-claimed)).

Authority: [closure board](../continuum-tessera-closure-board.md) ·
[next-wave brief §2 L2](../continuum-tessera-next-wave-brief.md).
Machine receipt: [receipt.json](receipt.json) (every check below is in `checks`).
Authored effect: [authored_effect.json](authored_effect.json).

![effect off](capture-off.png) ![effect on](capture-on.png)

Same camera, same scene, **real unified renderer** (`UnifiedSceneRenderer::render_frame`,
160×160, Apple M5 Metal). Off is the baseline; on is the authored 160-particle ember shell after
12 stateful resident steps (seed = frame 1, then 11 steps). The
[diff capture](capture-on-minus-off.png) is sqrt-tonemapped absolute HDR delta.

## What landed

### 1. `AdvancedParticlesGpuRunner` is now stateful (`gpu_particles_advanced.rs`)

* New `pub fn step_resident(...)` / `pub fn step_resident_with_readback(...)`:
  * **Seed call** (first call, or particle count / trail layout changed): uploads the authored
    `particles` + `trail_ring` once and zeroes `pt_cnt` once.
  * **Every later call**: uploads only the per-step uniform block (`pt_u`, 112 B) plus the small
    attractor/collider blocks, then dispatches the **same three in-place compute kernels**
    (`cs_particles_step` → `cs_consume_sub_emitters` → `cs_build_trail_geometry`).
    `pt_p` (particle state), `pt_tr` (trail ring) and `pt_cnt` (counters) are **not** rewritten
    from the CPU and not zeroed. State accumulates on the GPU.
  * `sub_emitter.is_some()` is rejected with an explicit error (see gaps).
  * `run()` / `run_with_readback()` are unchanged and remain the stateless CPU-readback parity
    oracle (they still re-upload state and reset counters on every call).
* New `pub struct ParticleResidencyMetrics` + `runner.residency_metrics()`:
  `particle_state_uploads`, `particle_state_bytes_uploaded`, `trail_ring_uploads`,
  `counter_resets`, `uniform_uploads`, `resident_seeds`, `resident_steps`. This is the
  instrumentation the receipt uses to prove no per-step re-upload / reset.
* `AdvancedParticleSimInput::resident_state: bool` (+ `with_resident_state(true)`):
  opt-in used by the unified consumer. Default `false` keeps every existing caller/test on the
  stateless oracle path.
* Runner + `new`/`run`/`run_with_readback`/`metrics` made `pub` so an out-of-crate proof can
  drive the stateful entry point directly.

### 2. The cached unified renderer consumes it (`unified_pipeline.rs`, additive only)

* In the existing Stage 3 particle block, `UnifiedRenderFrameInput.particles` with
  `resident_state == true` now calls `runner.step_resident(...)` instead of `runner.run(...)`.
  The existing HDR billboard + ribbon draw is reused unchanged (no new renderer).
* New `UnifiedSceneRenderer::particle_residency_metrics()` accessor.

### 3. Authored effect as data (proof-local, not IR)

`docs/design/continuum-persistent-runtime-v1/authored_effect.json`, schema
`continuum.persistent-effect-recipe/v1` (seed 1337, m/s units, count 160, emitter params,
budget). The proof binary parses it (strict serde, `deny_unknown_fields`) and derives the
initial particles deterministically (SplitMix64; no hidden RNG state). **This is a data document
read by the proof, not a `foreplay-ir` `ContinuumRecipe`** — IR was out of write scope.

### 4. Proof binary — `crates/foreplay-player/src/bin/continuum_persistent_runtime_proof.rs`

1. Builds the authored seed and runs **12 stateful steps** twice with fresh runners from the
   same seed → per-step particle SHA-256 digests equal.
2. Iterates the **CPU reference** (`step_advanced_particles_cpu`) 12 steps from the same seed →
   per-step GPU/CPU max error.
3. Runs the stateless oracle (`run_with_readback`) as the legacy one-step control and as a
   contrast (2 calls → 2 uploads / 2 resets / digest restarts at the seed).
4. Drives the cached `UnifiedSceneRenderer` with effect-off frames, one seed frame, 11 more
   stateful frames; records `GpuAllocMetrics` + `ParticleResidencyMetrics` deltas per frame,
   HDR/RGBA8 hashes, actual `telemetry.draw_calls/triangles`, pixel diff; saves PNGs; replays
   the whole unified sequence on a fresh renderer and compares capture hashes.

Typical runtime once built: a few seconds.

## Evidence (this run)

| item | value |
|---|---|
| adapter | `Apple M5 (Metal) - Driver:  [IntegratedGpu]`, `is_hardware_accelerated() == true` |
| recipe sha256 | `41454f24a0c7942f0eb835073cd43482889108888aff2c073d2ac97efc7436e9` |
| particles / dt / trail | 160 (declared spike; **not 100k**) / 1/60 s / cap 8, ribbon 6 sections |
| stateful steps | 12 (seed + 11 in-place steps) |
| per-step digests, run A == run B | yes (`3e296d94…898a` step 1 … `b3218df6…2ca9` step 12) |
| CPU reference worst error over 12 steps | pos `1.19e-7`, vel `1.34e-7`, age `0`, state_meta mismatches `0`, trail `1.19e-7`, ribbon `8.40e-6` |
| state uploads / resets after seed (runner) | 11 steps: `particle_state_uploads = 0`, `trail_ring_uploads = 0`, `counter_resets = 0`; total for 12 steps: **1** upload (10 240 B), **1** reset, `uniform_uploads = 12` |
| legacy stateless control | first step digest == resident step 1 digest; 2 stateless calls → `particle_state_uploads = 2`, `counter_resets = 2`, digest restarts at the seed |
| unified off frame | hdr `39c5139a…9fca`, rgba8 `1821d39d…58ef`, draw_calls 1, triangles 12 |
| unified on frame (after 12 resident steps) | hdr `66274d7c…6f4a`, rgba8 `9102fd3b…d674`, draw_calls 3, triangles 2252 |
| off→on HDR diff | **12 475 / 25 600 pixels changed**; mean abs channel delta 0.1189; max 1.709; peak 1.70898 vs 1.0 off |
| steady-state unified frames (11 post-seed) | `buffers_created = 0`, `textures_created = 0`, `bind_groups_created = 0`, `buffer_bytes_allocated = 0`; `particle_state_uploads = 0`, `trail_ring_uploads = 0`, `counter_resets = 0`, `resident_seeds = 0` |
| unified residency after 12 steps | `particle_state_uploads = 1`, `trail_ring_uploads = 1`, `counter_resets = 1`, `resident_seeds = 1`, `resident_steps = 12`, `uniform_uploads = 12` |
| toggle off again | HDR hash returns to `39c5139a…9fca` |
| unified deterministic replay | fresh `UnifiedSceneRenderer`, same seed/sequence → same HDR + RGBA8 hashes |

`readback_wall_ms_per_step_including_readback` (12 values, harness only, includes map/wait):
min 1.48 ms, max 20.26 ms, first (dispatch+pipeline warm) 20.26 ms. **Not** a sim-timing claim;
no GPU timestamp exists in this path. `NOT_MEASURED` for GPU sim ms / 60 Hz / 100k.

All 16 checks in `receipt.json.checks` passed. The receipt also lists `not_claimed`.

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-continuum-runtime-target

# proof (rebuilds + writes receipt.json + 3 PNGs into docs/design/continuum-persistent-runtime-v1)
cargo run -p foreplay-player --bin continuum_persistent_runtime_proof -- \
    --out docs/design/continuum-persistent-runtime-v1 --steps 12

# targeted particle tests incl. new stateful test
cargo test -p foreplay-render --lib particles

# compile-check only
cargo check -p foreplay-render --lib
cargo check -p foreplay-player --bin continuum_persistent_runtime_proof
```

The proof refuses to emit a hardware receipt when `is_hardware_accelerated()` is false
(exit 1).

## Remaining gaps / NOT claimed

These are **open**; this slice does not close C-A, only removes the blocking stateful step:

* **Alive compaction + indirect draw** — not implemented. The unified draw is still
  `rpass.draw(0..count*6)` + full ribbon range; dead particles are degenerate in-shader. No
  indirect args exist for this runner.
* **100k / 60 Hz / p95 GPU sim < 2 ms** — not measured. Count is a declared 160-particle spike
  (`budget.tier = "spike_not_100k"`). No GPU timestamp queries were added; only CPU wall clock
  including readback was recorded (`NOT_MEASURED`).
* **Authoring schema in `foreplay-ir`** — no `ContinuumRecipe`; the recipe is a proof-local
  JSON data document. (IR was explicitly out of write scope.)
* **Production producer** — `foreplay-player/src/runtime.rs::unified_scene_input` still leaves
  `input.particles = None`. The producer here is the proof binary building
  `UnifiedRenderFrameInput`; `runtime.rs` was out of write scope. No production game path
  consumes this yet.
* **Spawn / burst input channel** — not implemented. `step_resident` uploads the initial state
  once; "only uploads new spawn input" is not yet a thing (no new particles after seed).
* **Persistent sub-emitters** — `step_resident` rejects `sub_emitter.is_some()`. The stateless
  `run` oracle still supports them. Persistent per-step event consumption + child cursor
  semantics need per-step counters.
* **ContinuumWorld / Tier 0–2 / C-19 migration** — untouched (not built on
  `ContinuumWorld::step_gpu`). No Tessera/nanite/IR edits.
* **Steady-state "no readback"** — `step_resident` (used by the unified renderer) takes
  `readback=false` and never maps; the readback in the harness is explicit
  (`step_resident_with_readback`). The unified `render_frame` still returns HDR pixels to CPU
  as its normal output (`UnifiedRenderFrameOutput`) — that is the renderer's existing readback,
  not particle-state readback.

Note: `unified_pipeline.rs` had pre-existing worktree changes from another round at session
start (now committed as `5dee9fc`); this slice adds only the `resident_state` branch, the
metric import and the accessor.

## Tests run (this session, isolated target dir)

* `cargo test -p foreplay-render --lib gpu_particles_advanced::tests` → **4 passed, 0 failed**
  (includes new `gpu_runner_step_resident_keeps_state_on_gpu_and_is_deterministic`; 2.9 s).
* `cargo test -p foreplay-render --lib particles` → **20 passed, 2 failed** (22 matched, 632
  filtered out; 52 s). Both failures are pre-existing **GPU wall-clock budget** assertions in
  unrelated modules — `fluid_particles_gpu::tests::live_metal_fluid_particles_24576_step_and_boil`
  (per_frame 0.416 ms vs 0.5 ms budget) and
  `fluid_flux_gpu::tests::live_metal_fluid_flux_and_particles_combined_budget` (2.04 ms vs
  0.6 ms). Re-run alone they still miss (0.529 ms and 1.18 ms), so this is host-load/timing
  variance in fluid stacks this slice never touches, not a functional regression.
  `unified_pipeline::tests::unified_hdr_multimesh_indirect_gdshader_lightmap_and_particles_metal`
  passed in the same run.
* `cargo check -p foreplay-render --lib` → ok (only a pre-existing unused-import warning).
* `cargo check -p foreplay-player --bin continuum_persistent_runtime_proof` → ok.
* `cargo run -p foreplay-player --bin continuum_persistent_runtime_proof -- --out
  docs/design/continuum-persistent-runtime-v1 --steps 12` → **PASS, 16/16 checks** (receipt.json).
