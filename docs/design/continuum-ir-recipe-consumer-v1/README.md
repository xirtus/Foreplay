# Continuum IR recipe consumer v1 — Wave E G1c

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave E **G1c**
(Consume `ContinuumRecipe` as the real `ContinuumParticleProducer` source)
**Status:** **PASS — 13/13 proof checks** in [receipt.json](receipt.json); 5 producer lib tests and
7 `foreplay-ir` recipe tests passed. The real player-runtime producer now owns a validated
data-only `foreplay_ir::ContinuumRecipe` instead of the proof-local
`ContinuumEffectRecipe` / `AUTHORED_EFFECT_JSON` document.

This closes the **IR consumer leg** at proof level. It is not a full C-02 gate (no 100k / 60 Hz,
no GPU timing, no editor/catalog/cook binding, no scene node). See [Limits](#limits--not-claimed).

Authorities: [closure board](../continuum-tessera-closure-board.md) ·
[Wave D producer proof](../continuum-production-producer-v1/README.md) ·
[Wave D IR recipes](../continuum-tessera-ir-recipes-v1/README.md) ·
[IR recipe document](continuum.ember_shell.resident.v1.json) ·
[machine receipt](receipt.json) · [hash manifest](manifest.json).

![effect off](capture-off.png) ![effect on](capture-on.png)

## What landed

| file | change |
|---|---|
| [crates/foreplay-player/src/continuum_producer.rs](../../../crates/foreplay-player/src/continuum_producer.rs) | removed proof-local `ContinuumEffectRecipe` / `EffectUnits` / `EffectRibbon` / `EffectEmitter` / `EffectBudget` and `AUTHORED_EFFECT_JSON`; producer field is now `foreplay_ir::ContinuumRecipe`; added IR-to-render conversions, load-time validation and tests |
| [crates/foreplay-player/src/bin/continuum_production_producer_proof.rs](../../../crates/foreplay-player/src/bin/continuum_production_producer_proof.rs) | default source is the compiled-in IR recipe document; receipt/manifest record IR schema, format, source revision, asset id and recipe sha256; deterministic-replay check accounts for the concurrent G4c indirect-draw ordering (see below) |
| [continuum.ember_shell.resident.v1.json](continuum.ember_shell.resident.v1.json) | compiled-in `foreplay.ir.continuum-recipe/v1` document equal to `ContinuumRecipe::ember()`, **sha256 `0c709133ca01e6befd3ae9256bd9b0467cfc1425d4d34db8409827f75fc62887`**, 1752 bytes |
| [docs/design/continuum-tessera-ir-recipes-v1/README.md](../continuum-tessera-ir-recipes-v1/README.md) | added a consumer-status note pointing here; the earlier "no runtime consumer" text is historical |

No Tessera file, `unified_pipeline.rs`, or shader was edited by this slice. The concurrent G4c
lane completed its stable-compaction / indirect-draw changes in `gpu_particles_advanced.rs` /
`unified_pipeline.rs` before the final proof run. After that landed, the producer proof's HDR,
RGBA8, pixel-diff and replay values are again identical to the Wave D baseline; the visible
intentional difference is that `telemetry.triangles` no longer counts GPU-indirect particle
triangles (the particle count is GPU-side), and the compaction pass adds a few seed-frame
allocation counters. See [G4c and the proof](#g4c-indirect-draw-and-the-proof).

### Producer API

`ContinuumParticleProducer` now exposes:

* `from_json_str(&str)` — parses/validates a `foreplay.ir.continuum-recipe/v1` document, stores the
  SHA-256 of those bytes. (`from_json_str` no longer accepts the legacy schema.)
* `from_path(&Path)`, `from_embedded_recipe()` — file / compiled-in IR document.
* `from_recipe(ContinuumRecipe)` — validates, stores the SHA-256 of canonical `to_json()`.
* `from_recipe_with_digest(ContinuumRecipe, String)` — caller-supplied document digest (validated
  again before seed generation).
* `from_legacy_authored_effect_json_str(&str)` — explicit backward-compatible importer for the
  Wave C/D `continuum.persistent-effect-recipe/v1` document. It calls
  `ContinuumRecipe::from_authored_effect_slice`, then runs the same validated IR path; **there is no
  second producer schema**. The old document remains on disk for the older proof binaries.
* `recipe() -> &ContinuumRecipe`, `recipe_id() -> &str` (now the IR `asset_id`),
  `recipe_sha256()`, `seed_sha256()`, plus the unchanged `frame_input`, `seed_input`,
  `set_enabled`, `enabled`, `stats`, `particle_count`, `trail_capacity` surface.

New player-side conversion API (in `foreplay_player::continuum_producer`, so `foreplay-ir` keeps no
renderer dependency):

* `validate_recipe_for_producer(&ContinuumRecipe)` — `ContinuumRecipe::validate()` plus the resident
  GPU producer capability contract: `compute_shader`, `storage_buffer_read_write`,
  `resident_particles_v1`; `emit_trail` requires `trail_ribbon_meshes_v1` (also enforced by IR
  validation). A recipe lacking these is rejected at load; this producer has no CPU-reference path.
* `continuum_recipe_emitter_config(&ContinuumRecipe) -> ContinuumEmitterConfig` — lossless mapping
  of all 13 `ContinuumForces` fields through `ContinuumEmitterConfigValues` (gravity, drag,
  curl amplitude/frequency, floor, restitution, friction, water surface/flow/splash, SDF sphere
  center/radius, `vertices_per_particle`).
* `continuum_recipe_seed_input(&ContinuumRecipe) -> Result<AdvancedParticleSimInput, String>` —
  validates, then builds the immutable resident seed: deterministic SplitMix64 draws (unchanged
  order), dt, gravity, drag, ribbon mesh, `resident_state = true`.
* `ContinuumRecipePlayerBridge` trait with `to_emitter_config()` and `to_particle_seed_input()` for
  the same two conversions.

`CONTINUUM_IR_RECIPE_JSON` and `CONTINUUM_IR_RECIPE_PATH` name the compiled-in IR document;
`CONTINUUM_PRODUCER_RECIPE_SCHEMA` re-exports `foreplay.ir.continuum-recipe/v1`.

### Validation at load

Every constructor validates before building any particle state. `ContinuumRecipe::validate()`
checks the IR schema version, asset id, units, ordered ranges, emitter/ribbon/dt/trail/budget
consistency and finite values; serde rejects unknown fields and invalid enum spellings. The player
adds the GPU capability requirements above. Loading an IR recipe missing `resident_particles_v1`,
with `dt_seconds = 1.0`, or with an extra unknown field fails (covered by
`ir_recipe_is_validated_at_load`). Loading a valid recipe from JSON and from the struct produces
the same seed sha256 and recipe sha256.

### The source conversion

The compiled-in [IR recipe document](continuum.ember_shell.resident.v1.json) is parsed as
`ContinuumRecipe::from_json` and equals `ContinuumRecipe::ember()` (asset id
`continuum.ember_shell.resident.v1`, format 1, source revision
`continuum-persistent-runtime-v1/authored_effect.json`). Its seed generation is byte-identical to
Wave D: the producer `seed_sha256` is still
`b6095cfaa277465f14e7df425f1b463f1828869921df06fbd478b16166e1552a`. The new recipe-document
digest (`0c709133…`) is distinct from the Wave D proof-local JSON digest (`41454f24…`): the source
format changed, the authored effect identity did not.

`AdvancedParticleSimInput` carries only `gravity` and `drag` from `dynamics`; the full 13-field
`ContinuumEmitterConfig` conversion is exposed, but the `gpu_particles_advanced` resident path does
not consume curl, bounce, fluid or SDF fields. That is an existing renderer limitation, recorded
in the receipt's `not_claimed`, not a recipe field loss.

## Commands and measured result

All commands used the isolated target `CARGO_TARGET_DIR=/tmp/foreplay-ir-consumer-target`:

```text
cargo test -p foreplay-player --lib continuum_producer
  → 5 passed; 0 failed (467 filtered out)

cargo test -p foreplay-ir continuum_recipe
  → 7 passed; 0 failed (54 filtered out)

cargo run -p foreplay-player --bin continuum_production_producer_proof -- \
    --out docs/design/continuum-ir-recipe-consumer-v1 --steps 12
  → recipe: continuum.ember_shell.resident.v1 schema=foreplay.ir.continuum-recipe/v1 format=1 seed=1337 count=160 ir_sha=0c709133ca01
  → PASS: continuum production producer (PlayerRuntime::unified_scene_input -> step_resident)
  → 13/13 checks passed, receipt status "pass"
```

### Producer tests (5)

1. `embedded_ir_recipe_builds_the_same_deterministic_resident_seed` — embedded doc equals
   `ContinuumRecipe::ember()`, recipe sha prefix, 160 particles × 8 trail ring, unchanged seed
   sha, disabled-by-default, zero frames emitted.
2. `producer_emits_only_when_enabled_and_refreshes_per_frame_uniforms` — unchanged old producer
   behavior (disabled ⇒ `None`; enabled frame sets camera/frame/resident/debug flags; counters).
3. `ir_recipe_is_validated_at_load` — unknown field, `dt_seconds` out of range and missing
   `resident_particles_v1` all fail at load.
4. `all_five_canonical_ir_recipes_convert_to_resident_seeds` — all `ContinuumRecipe::canonical_effects()`
   (rain, splash, ember, waterfall, pollen): JSON and struct paths give the same recipe/seed
   digests, particle/trail sizes, particle-input fields and all 13 force-config fields; 5 distinct
   ids and 5 distinct seed hashes.
5. `legacy_authored_effect_imports_through_the_ir_recipe` — legacy `authored_effect.json` hydrates
   to `ContinuumRecipe::ember()`, same seed sha, legacy document digest recorded.

The 7 `foreplay-ir` recipe tests were already green and are unchanged by this slice.

### Proof receipt (this run, `--steps 12`, 160×160)

| item | value |
|---|---|
| adapter | `Apple M5 (Metal) - Driver:  [IntegratedGpu]`, `hardware_accelerated=true` |
| IR recipe | `foreplay.ir.continuum-recipe/v1`, format 1, `continuum.ember_shell.resident.v1`, source revision `continuum-persistent-runtime-v1/authored_effect.json` |
| IR recipe document | 1752 B, sha256 **`0c709133ca01e6befd3ae9256bd9b0467cfc1425d4d34db8409827f75fc62887`**, embedded and on-disk match |
| producer seed | sha256 **`b6095cfaa277465f14e7df425f1b463f1828869921df06fbd478b16166e1552a`** (same as Wave D), 160 particles, 160×8 trail ring, resident |
| off frame tick 3 | hdr `52c54272…b35a7e`, rgba8 `315b897d…e87c2a`, draw_calls 2, triangles 24, particles_output absent |
| seed frame tick 4 | state uploads **1** (10,240 B), trail uploads **1**, counter resets **1**, resident seeds **1**, uniform uploads 1; alloc delta buffers_created 17, textures_created 1, bind_groups_created 4, buffer_bytes_allocated 519,088; draw_calls 2→4 |
| on frame tick 15 (step 12) | hdr `c01405a2…68e672`, rgba8 `4c419b57…0f990`, draw_calls 4, triangles 24 (particle/ribbon draws are indirect — not added to CPU telemetry) |
| 11 steady frames (ticks 5–15) | particle_state_uploads 0, trail_ring_uploads 0, counter_resets 0, resident_seeds 0, uniform_uploads 1, resident_steps 1; buffers/textures/bind_groups created 0, bytes allocated 0; pipeline cache 6/7/12 constant |
| final residency (12 steps) | state uploads 1, 10,240 B, trail uploads 1, counter resets 1, uniform uploads 12, resident seeds 1, steps 12 |
| off→on aligned diff tick 15 | **12,312 / 25,600 px (48.09%)** changed at 1e-5; mean abs channel delta 0.083681, max 1.6275781; on peak 1.6425781 vs off 1.0 |
| replay (fresh runtime + producer) | **exact**: off hash, all 12 per-step HDR hashes, final on HDR and RGBA8 all match (`off_hdr_matches`, `per_step_hdr_matches`, `on_hdr_matches`, `on_rgba8_matches` = true) |
| off again tick 17 | particles_output absent, residency frozen at 12 steps; hdr equals same-tick never-enabled twin |
| timing | harness CPU wall around `render_offscreen_unified_hdr` incl. readback is in the receipt `timing` block (first warm-up dominates the max); GPU timing NOT_MEASURED |

`receipt.json` carries all per-step hashes, per-frame steady deltas and the replay metrics;
`manifest.json` records `recipe_schema`, `recipe_format_version`, `recipe_asset_id`,
`recipe_source_revision`, `recipe_sha256`, `recipe_matches_on_disk`, the recipe document hash and
hashes of the proof evidence, the producer/proof/player-runtime sources, the IR recipe source and
`foreplay-ir` sources. Verify with `sha256sum` against the manifest's `recipe_sha256`.

### G4c indirect draw and the proof

The concurrent Wave E G4c lane landed GPU alive compaction + indirect particle draws in
`gpu_particles_advanced.rs` / `unified_pipeline.rs` while this slice was in flight. Its first
`cs_compact_alive` version appended indices in GPU atomic-scheduling order, which made additive
float rounding differ on replay. G4c then replaced that with a deterministic three-pass
block-count → exclusive scan → rank-ordered scatter (ascending slot order) and restored the old
radius clamp; after that stable point the proof again passes the **strict byte-hash**
`deterministic_replay` check (no tolerance). No tolerance or rounding allowance remains in this
slice.

The two intentional observables from G4c that differ from the Wave D receipt are: on/seed
`telemetry.triangles` is **24** instead of 2,264 because particle/ribbon draws are now indirect
and their vertex counts are GPU-side (draw_calls is still 4); and the seed-frame allocation delta
includes the new compaction buffers (`buffers_created` 17, `bind_groups_created` 4,
`buffer_bytes_allocated` 519,088 vs Wave D 12 / 3 / 517,728). HDR/RGBA8 hashes, off/on pixel diff
(12,399 / 25,600 px, mean 0.089441, max 1.643) and all replay booleans match the Wave D baseline.
The G4c files were not edited by this slice.

## Captures

| file | what |
|---|---|
| [capture-off.png](capture-off.png) | runtime A, tick 3, producer attached but disabled |
| [capture-off-control.png](capture-off-control.png) | twin runtime, tick 15, producer never enabled — aligned off baseline |
| [capture-on-step01.png](capture-on-step01.png) | runtime A, tick 4, seed frame / resident step 1 |
| [capture-on.png](capture-on.png) | runtime A, tick 15, after 12 resident steps |
| [capture-on-minus-off.png](capture-on-minus-off.png) | sqrt-tonemapped abs HDR difference at tick 15 |

## Limits / not claimed

* **No 100k / 60 Hz / GPU timing.** This remains the 160-particle ember spike; the 4,096/2,048/
  1,024-particle canonical recipes are tested for conversion only, not rendered as a performance
  gate.
* **No editor/catalog/cook/registry.** Only the player producer seed path consumes
  `ContinuumRecipe`; there is no `NodeClassSpec`, `EditorCommand`, inspector, cook artifact,
  content-addressed cache, asset registry, migration or scene-authored trigger. The producer is
  attached through the public `PlayerRuntime` API.
* **Forces are converted but not all consumed.** `AdvancedParticleSimInput` carries only gravity
  and drag; `ContinuumEmitterConfig` carries all 13 fields but the advanced resident path ignores
  curl/bounce/fluid/SDF. `max_state_bytes` / `target_frame_time_ms` are authored declarations, not
  enforced budgets or measured times.
* **G4c is separate.** After its stable deterministic compaction landed, the proof's HDR/RGBA8
  hashes, 12,399-px diff and replay booleans match the Wave D receipt; only particle-draw triangle
  telemetry (2,264→24, because draws are indirect and the count is GPU-side) and the extra seed
  compaction-buffer allocation counters differ. This slice did not touch
  `gpu_particles_advanced.rs`, `unified_pipeline.rs`, or Tessera.
* **Single emitter shape.** Only `sphere_shell` is representable in the IR; no spawn/burst channel,
  persistent sub-emitters, lifecycle expressions or emitter collections. Existing `step_resident`
  constraints apply.
* **Canonical recipes are authoring examples.** Only ember's values were originally proof-derived;
  rain/splash/waterfall/pollen are validated/converted here and now proof-rendered through the
  same producer/runtime path in [continuum-five-effects-v1](../continuum-five-effects-v1/README.md)
  (Wave I G4j).
* **No Tessera recipe consumer.** `TesseraGeometryRecipe` remains data-only in this slice.
