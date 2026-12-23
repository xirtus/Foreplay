# Continuum / Tessera authoring IR recipes v1 (Wave D P-01)

**Date:** 2026-12-21 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave D P-01
**Status:** data-only authoring schemas landed in `foreplay-ir`; roundtrip and validation tests
pass. This is **not** a runtime, editor, cook, or closure claim.

> **Consumer update (Wave E G1c):** the player `ContinuumParticleProducer` now consumes
> `ContinuumRecipe` directly (compiled-in IR document, load validation, conversion to particle
> input/forces, 5 canonical-effect tests). See
> [continuum-ir-recipe-consumer-v1](../continuum-ir-recipe-consumer-v1/README.md). The "no runtime
> consumer" statements below describe the Wave D state and are superseded for the player producer;
> editor/catalog/cook and Tessera consumer remain open.
>
> **Five-effect render (Wave I G4j):** all five canonical recipes (rain, splash, ember, waterfall,
> pollen) are rendered through that same player producer/runtime path with distinct per-effect pixel
> receipts in [continuum-five-effects-v1](../continuum-five-effects-v1/README.md).

Authorities: [closure board](../continuum-tessera-closure-board.md) ·
[completion report §2.3 P-01](../continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../continuum-tessera-next-wave-brief.md) ·
[proof-local authored ember](../continuum-persistent-runtime-v1/authored_effect.json) ·
[Tessera GPU first slice](../tessera-gpu-first-slice-v1/README.md).

## What landed

New files only, plus additive `lib.rs` exports:

| file | content |
|---|---|
| [`crates/foreplay-ir/src/continuum_recipe.rs`](../../../crates/foreplay-ir/src/continuum_recipe.rs) | `ContinuumRecipe`, canonical rain/splash/ember/waterfall/pollen constructors, proof-local importer, `ContinuumEmitterConfigValues` mirror, validation, tests |
| [`crates/foreplay-ir/src/tessera_recipe.rs`](../../../crates/foreplay-ir/src/tessera_recipe.rs) | `TesseraGeometryRecipe`, `beech_budget()` recipe, cluster/LOD/VRAM budget mirrors, validation, tests |
| [`crates/foreplay-ir/src/lib.rs`](../../../crates/foreplay-ir/src/lib.rs) | 18 additive lines: two `pub mod` declarations and two `pub use` blocks; no existing lines changed |

No `wgpu`, renderer, buffer, pipeline, or particle-GPU type is referenced from either module.
Both documents are plain `serde` data with `#[serde(deny_unknown_fields)]` on every struct.

## Public API

Root re-exports added through `foreplay-ir/src/lib.rs`:

* Continuum: `ContinuumRecipe`, `ContinuumRecipeError`, `ContinuumUnits`,
  `ContinuumLengthUnit`, `ContinuumTimeUnit`, `ContinuumCapability`, `ContinuumFallback`,
  `ContinuumBudgetTier`, `ContinuumBudget`, `ContinuumRibbonRecipe`,
  `ContinuumEmitterShape`, `ContinuumEmitterRecipe`, `ContinuumEmitterConfigValues`,
  `ContinuumForces`, plus `CONTINUUM_RECIPE_FORMAT_VERSION`, `CONTINUUM_RECIPE_SCHEMA`,
  `CONTINUUM_RECIPE_KIND`, `CONTINUUM_CANONICAL_SOURCE_REVISION`,
  `CONTINUUM_PROOF_SOURCE_REVISION`, `AUTHORED_EFFECT_SCHEMA`.
* Tessera: `TesseraGeometryRecipe`, `TesseraRecipeError`, `TesseraUnits`,
  `TesseraLengthUnit`, `TesseraScreenUnit`, `TesseraCapability`, `TesseraFallback`,
  `TesseraVertexProfile`, `TesseraSourceGeometry`, `TesseraClusterBuildConfig`,
  `TesseraEncodeConfig`, `TesseraLodConfig`, `TesseraVramBudget`,
  `TesseraGeometryBudget`, plus `TESSERA_GEOMETRY_RECIPE_FORMAT_VERSION`,
  `TESSERA_GEOMETRY_RECIPE_SCHEMA`, `TESSERA_GEOMETRY_RECIPE_KIND`,
  `TESSERA_CANONICAL_SOURCE_REVISION`.

Each module also exposes the literal `FORMAT_VERSION` and `SCHEMA` constants and its
prefixed aliases. `ContinuumRecipe` and `TesseraGeometryRecipe` provide
`validate()`, `from_json(&str)`, `to_json()`, and `serde` `Serialize`/`Deserialize`.
`from_json` validates after parsing; `to_json` validates before serializing.

### ContinuumRecipe v1

`format_version` must be `1`; `asset_id` is a stable identifier matching
`[a-z0-9][a-z0-9._:-]{0,127}`; `source_revision` is a non-empty immutable revision
label; `seed` is recorded for deterministic runtime interpretation. `units` is
explicit (`{length: "m", time: "s"}`, the only supported pair). `owner` names the
owning authority (`continuum` for the canonical recipes). `fallback` is
`cpu_reference` or `omit`. `capabilities` is a sorted, duplicate-free set drawn from:

`compute_shader`, `storage_buffer_read_write`, `resident_particles_v1`,
`trail_ribbon_meshes_v1`, `cpu_reference_simulation`.

Effect fields and validation:

| field | shape / range |
|---|---|
| `particle_count` | `1..=1_000_000` |
| `dt_seconds` | finite, positive, `<= 0.25` |
| `trail_capacity` | `2..=32` |
| `ribbon.sections` | `1..trail_capacity` |
| `ribbon.size_m` | finite, positive, `<= 100` |
| `emitter.shape` | `sphere_shell` only (the shape consumed by the current proof) |
| `emitter.center_m` | finite `[-1e6, 1e6]` per component |
| `emitter.shell_radius_m` | finite, positive, `<= 100_000` |
| `emitter.shell_jitter`, `emitter.color_jitter` | `[0, 1]` |
| `emitter.radial_speed_mps`, `emitter.tangential_speed_mps` | ordered pair, components `[0, 100]` |
| `emitter.lifetime_s` | ordered pair, finite, positive, `<= 3600` |
| `emitter.radius_m` | ordered pair, finite, positive, `<= 1000` |
| `emitter.color_linear` | three finite components in `[0, 1000]` (linear-light RGB) |
| `emitter.emit_trail` | bool; `true` requires the `trail_ribbon_meshes_v1` capability |
| `dynamics.*` | the 13 unit-suffixed fields mirroring `ContinuumEmitterConfig`; all finite, `gravity` within `±1000 m/s²`, restitution/friction in `[0, 1]`, non-negative drag/curl/splash values, positive `vertices_per_particle` in `1..=24` |
| `budget.particle_cap` | `1..=1_000_000`, must be `>= particle_count` |
| `budget.trail_capacity` | `2..=32`, must equal `trail_capacity` |
| `budget.tier` | `spike_not_100k` (cap `< 100_000`), `interactive`, or `target_100k_60hz` (cap `>= 100_000`); a label, not a measurement |
| `budget.max_state_bytes` | optional, must be positive when present |
| `budget.target_frame_time_ms` | optional, finite in `(0, 1000]`; an authoring goal, not GPU time |

`fallback: cpu_reference` requires `cpu_reference_simulation` in `capabilities`.
`particle_cap` is a cap, not required to equal the authored `particle_count`.

Canonical data constructors (all seed `1337`, units `m`/`s`, owner `continuum`,
fallback `cpu_reference`):

| constructor | `asset_id` | particles | trail | tier | source revision |
|---|---|---:|---:|---|---|
| `ContinuumRecipe::rain()` | `continuum.effect.rain.v1` | 4096 | 6 | `interactive` | `continuum-tessera-ir-recipes-v1` |
| `ContinuumRecipe::splash()` | `continuum.effect.splash.v1` | 512 | 6 | `interactive` | `continuum-tessera-ir-recipes-v1` |
| `ContinuumRecipe::ember()` | `continuum.ember_shell.resident.v1` | 160 | 8 | `spike_not_100k` | `continuum-persistent-runtime-v1/authored_effect.json` |
| `ContinuumRecipe::waterfall()` | `continuum.effect.waterfall.v1` | 2048 | 12 | `interactive` | `continuum-tessera-ir-recipes-v1` |
| `ContinuumRecipe::pollen()` | `continuum.effect.pollen.v1` | 1024 | 4 | `interactive` | `continuum-tessera-ir-recipes-v1` |

`ContinuumRecipe::canonical_effects()` returns all five in that order. These are
authoring examples, not measured runtime results; only the ember values come from an
existing proof document.

#### Proof-local authored effect import

`ContinuumRecipe::from_authored_effect_slice(source)` parses the existing
`continuum.persistent-effect-recipe/v1` document (strict, unknown fields rejected) and
returns a validated v1 recipe. The unit test reads the real
[`authored_effect.json`](../continuum-persistent-runtime-v1/authored_effect.json) and
asserts equality with `ContinuumRecipe::ember()`.

| proof-local JSON | ContinuumRecipe |
|---|---|
| `schema` | must equal `continuum.persistent-effect-recipe/v1` |
| `id` | `asset_id` |
| `seed`, `units`, `particle_count`, `dt_seconds`, `trail_capacity`, `ribbon`, `emitter` | same meaning and shape |
| `gravity_mps2` | `dynamics.gravity_mps2` |
| `damping_per_second` | `dynamics.drag_per_second` |
| `budget.particle_cap`, `budget.trail_capacity`, `budget.tier` | same |

Hydrated fields: `format_version = 1`; `source_revision =
CONTINUUM_PROOF_SOURCE_REVISION`; `owner = "continuum"`; `fallback = cpu_reference`;
capabilities are `compute_shader`, `storage_buffer_read_write`,
`resident_particles_v1`, `cpu_reference_simulation`, plus `trail_ribbon_meshes_v1`
when `emit_trail`; `dynamics` starts from `ContinuumForces::default()` (the
`ContinuumEmitterConfig::default()` values) with gravity/drag overridden and
`curl_amplitude_mps2 = 0.0` because the proof runner applies no curl force; optional
budget fields are `None`. This is an import, not a byte-preserving rewrite to the
proof schema.

#### Current `ContinuumEmitterConfig` shape conversion

`ContinuumEmitterConfigValues` is a data-only mirror of the 13 fields of
`foreplay_render::continuum_vfx::ContinuumEmitterConfig` (same field names/types,
including `Default` values). In the render crate:

```rust
let values = foreplay_ir::ContinuumEmitterConfigValues {
    gravity: config.gravity,
    drag: config.drag,
    curl_amplitude: config.curl_amplitude,
    curl_frequency: config.curl_frequency,
    floor_y: config.floor_y,
    bounce_restitution: config.bounce_restitution,
    bounce_friction: config.bounce_friction,
    water_surface_y: config.water_surface_y,
    water_flow_xz: config.water_flow_xz,
    water_splash_boost: config.water_splash_boost,
    sdf_sphere_center: config.sdf_sphere_center,
    sdf_sphere_radius: config.sdf_sphere_radius,
    vertices_per_particle: config.vertices_per_particle,
};
let forces = foreplay_ir::ContinuumForces::try_from(values)?; // validates ranges/finiteness
// reverse (infallible):
let values = foreplay_ir::ContinuumEmitterConfigValues::from(&forces);
```

| `ContinuumEmitterConfig` / `ContinuumEmitterConfigValues` | `ContinuumForces` |
|---|---|
| `gravity` | `gravity_mps2` |
| `drag` | `drag_per_second` |
| `curl_amplitude` | `curl_amplitude_mps2` |
| `curl_frequency` | `curl_frequency_rad_per_m` |
| `floor_y` | `floor_y_m` |
| `bounce_restitution` | `bounce_restitution` |
| `bounce_friction` | `bounce_friction` |
| `water_surface_y` | `water_surface_y_m` |
| `water_flow_xz` | `water_flow_xz_mps` |
| `water_splash_boost` | `water_splash_boost_mps` |
| `sdf_sphere_center` | `sdf_sphere_center_m` |
| `sdf_sphere_radius` | `sdf_sphere_radius_m` |
| `vertices_per_particle` | `vertices_per_particle` |

The direct `From<ContinuumEmitterConfig>` impl cannot live in `foreplay-ir` because
`foreplay-render` depends on `foreplay-ir`; the renderer-side field copy above is the
intended hook. No existing render file was edited in this slice.

### TesseraGeometryRecipe v1

`TesseraGeometryRecipe` carries `format_version` (must be `1`), stable `asset_id`
(same identifier rule), `source_revision`, `seed` (reserved for deterministic
ordering, not consumed yet), explicit units `{length: "m", screen: "px"}`, `owner`
(`tessera`), `fallback` (`source_lod0_mesh` or `omit`), and a sorted `capabilities`
set drawn from:

`cluster_dag_v1`, `packed_cluster_codec_v1`, `compressed_visbuf_v1`,
`virtual_geometry_streaming_v1`, `meshlet_lod_selection_v1`.

| field | shape / validation |
|---|---|
| `source.source_asset` | non-empty source-relative locator (e.g. `rainline/data/beech-2.glb`) |
| `source.triangle_count`, `source.vertex_count` | positive |
| `cluster_build.max_tris_per_cluster` | `1..=128` (matches `MAX_MESHLET_TRIS`) |
| `cluster_build.max_verts_per_cluster` | `3..=128` (the `ClusterDagBuilder` clamp) |
| `cluster_build.max_lod_levels` | `1..=16` |
| `cluster_build.group_size` | `2..=8` (the builder's clamp) |
| `encode.vertex_profile` | one of the five profile keys below |
| `encode.global_grid_snap_m` | optional, finite, positive, `<= 1_000_000` |
| `lod.full_meshlet_min_px`, `coarse_meshlet_min_px`, `impostor_min_px` | finite, positive, ordered `full >= coarse >= impostor` |
| `vram.page_size_bytes` | positive power of two |
| `vram.max_vram_bytes` | positive, `>= page_size_bytes`, a whole number of pages |
| `vram.virtual_geometry_bytes` | positive, `>= max_vram_bytes`, a whole number of pages |
| `budget.max_visible_triangles` | `1..=source.triangle_count` |
| `budget.max_resident_clusters` | `1..=budget.max_visible_triangles` |
| `budget.max_draws_per_frame` | `1..=2` (mirrors `VELOCLUSTER_MAX_INDIRECT_DRAWS`) |
| `budget.target_frame_time_ms` | optional, finite in `(0, 1000]`; authoring goal only |

`TesseraVramBudget` additionally provides `max_resident_pages()`,
`total_virtual_pages()`, and `oversubscription_ratio()`.

Canonical geometry budget recipe `TesseraGeometryRecipe::beech_budget()`:

* `asset_id = tessera.geometry.beech_budget.v1`, `source_revision = tessera-gpu-first-slice-v1`,
  `seed = 1337`, owner `tessera`, fallback `source_lod0_mesh`, all five capabilities.
* Source: `rainline/data/beech-2.glb`, `5708` triangles, `5708` vertices.
* Cluster build: 128 tris / 128 verts / 4 LOD levels / group size 4;
  encode profile `full_12b`, no global grid snap.
* LOD pixels: full 128, coarse 36, impostor 1.
* VRAM: 256 MiB cap / 128 KiB pages / 20 GiB virtual (`2048` resident pages,
  `163840` virtual pages, 80× oversubscription).
* Geometry budget: 5708 visible triangles, 2048 resident clusters, 2 draws per frame,
  `target_frame_time_ms = 16.666668`.

The `5708` triangle/vertex counts and the `2048` compressed-work-item cap are quoted
from the [Tessera GPU first-slice evidence](../tessera-gpu-first-slice-v1/README.md).
This recipe does not re-run that proof or promise its 46-cluster result.

#### Current Tessera config-shape conversions

`foreplay-ir` cannot name the render types because of dependency direction, so the
helpers take the current scalar fields:

| current render config | IR helper | reverse |
|---|---|---|
| `ClusterBuildConfig { max_tris_per_cluster, max_verts_per_cluster, max_lod_levels, group_size }` (`usize`) | `TesseraClusterBuildConfig::from_cluster_build_fields(...)` | `to_cluster_build_fields() -> (usize, usize, usize, usize)` |
| `ClusterEncodeOptions { profile, global_grid_snap }` | `TesseraVertexProfile::from_current_variant(profile name)`, plus `TesseraEncodeConfig { vertex_profile, global_grid_snap_m }`; renderer uses `GlobalGridSnap::new(step)` for `Some(step)` | `TesseraVertexProfile::current_variant()`; `global_grid_snap_m` maps to `Option<GlobalGridSnap>` (`None` = local AABB) |
| `VeloClusterConfig { full_meshlet_min_px, coarse_meshlet_min_px, impostor_min_px }` | `TesseraLodConfig::from_velo_cluster_fields(...)` | `to_velo_cluster_fields() -> (f32, f32, f32)` |
| `VramPoolBudget { max_vram_bytes, page_size_bytes, virtual_geometry_bytes }` | `TesseraVramBudget::from_vram_pool_fields(...)` | `to_vram_pool_fields() -> (u64, u64, u64)` |

Profile mapping (keys are serde spellings; `current_variant()` returns the Rust
variant name):

| `ClusterVertexProfile` / `current_variant()` | IR key | bytes/vertex |
|---|---|---:|
| `Full12B` | `full_12b` | 12 |
| `DepthOnly8B` | `depth_only_8b` | 8 |
| `CompactFull8B` | `compact_full_8b` | 8 |
| `PositionOnly4B` | `position_only_4b` | 4 |
| `HighPrecision16B` | `high_precision_16b` | 16 |

`max_verts_per_cluster` is validated against the `ClusterDagBuilder` clamp (128),
not the separate `ClusterHeader` 256-vertex codec ceiling used by the ad-hoc GPU
first-slice proof. A recipe validated here is therefore builder-consumable, but it
is not a byte-level description of that proof's 256-vertex path.

## Validation and serialization behavior

* Every struct uses `#[serde(deny_unknown_fields)]`; required fields are not filled
  from defaults. Only the optional `global_grid_snap_m`, `max_state_bytes`, and
  `target_frame_time_ms` fields have `#[serde(default)]` (so `null`/omission means
  `None`).
* All floats must be finite; ranges are checked after deserialization. NaN,
  infinity, reversed ranges, zero/negative sizes, out-of-range counts, and
  inconsistent budgets fail `validate()` with a typed field error
  (`ContinuumRecipeError::Invalid { field, message }` or
  `TesseraRecipeError::Invalid { field, message }`).
* Unsupported serde enum spellings are rejected by serde before validation (tests
  cover emitter shape, budget tier, capability, units, vertex profile, and fallback).
* Unsupported `format_version` and malformed `asset_id` fail validation. No
  migration path exists yet because v1 is the first format.
* JSON helpers wrap parse/serialize failures as `Json(String)` and validation
  failures as field errors. A successful `to_json()` followed by `from_json()`
  reproduces the same value (tested for all five effects and the Tessera recipe,
  including deterministic re-serialization).
  Direct `serde_json::from_str::<ContinuumRecipe>` / `TesseraGeometryRecipe`
  deserialization bypasses `validate()`; callers using raw serde should call
  `validate()` explicitly (or use `from_json`).
* `ContinuumForces::try_from(ContinuumEmitterConfigValues)` and the Tessera
  `from_*_fields` constructors validate before returning.

## Tests and evidence

Command (isolated target):

```text
CARGO_TARGET_DIR=/tmp/foreplay-ir-recipes-target cargo test -p foreplay-ir
```

Result on 2026-12-21: **61 unit tests passed, 0 failed; 4 integration tests passed,
0 failed; 0 doc tests.** The new tests are 7 in `continuum_recipe::tests` and 5 in
`tessera_recipe::tests`; the remaining 49 unit tests and the integration tests are
pre-existing. The new modules do not edit pre-existing behavior.

Continuum (`7`):

1. `canonical_effects_roundtrip_and_validate` — all five IDs/constructors, helpers,
   validation, serde roundtrip, deterministic pretty JSON.
2. `proof_local_authored_effect_imports_as_canonical_ember` — reads the real
   proof-local `authored_effect.json`, validates the hydrated recipe, and compares
   it to `ContinuumRecipe::ember()`.
3. `proof_local_import_rejects_wrong_schema`
4. `unknown_fields_and_enum_values_are_rejected` — top-level unknown field and
   invalid shape/tier/capability/unit spellings.
5. `non_finite_and_out_of_range_values_are_rejected` — NaN/infinity, counts, trail,
   ribbon, positive radii/sizes, ordered ranges, jitter, vertices.
6. `budget_and_capability_consistency_is_enforced` — cap/trail/tier consistency,
   optional budget ranges, capability requirements, version, asset ID.
7. `emitter_config_shape_conversion_is_validated_and_lossless` — default mirror
   conversion roundtrip plus validation failures.

Tessera (`5`):

1. `beech_geometry_budget_roundtrips_and_has_expected_budget` — source counts,
   budget values, page arithmetic (2048 resident pages / 163840 virtual / 80×),
   serde roundtrip.
2. `unknown_fields_and_enum_values_are_rejected` — unknown field and invalid
   profile/capability/fallback/unit spellings.
3. `cluster_and_lod_ranges_are_validated`
4. `vram_and_geometry_budget_ranges_are_validated` — page alignment, power of two,
   budget relationships, version/capabilities/source checks.
5. `current_config_shape_conversions_are_trivial_and_checked` — current struct
   field tuples, validation, profile variant and stride mapping.

## Not claimed / remaining work

* **No editor or catalog binding.** There is no `NodeClassSpec` catalog entry, no
  `EditorCommand`, no inspector, and no `IrValue`/node-property helper in this
  slice. Those remain P-01/P-02 work; existing code outside `lib.rs` was left
  untouched as required.
* **No runtime consumer and no cook.** Nothing in `foreplay-render`,
  `foreplay-player`, `foreplay-editor`, `foreplay-harness`, or `foreplay-export`
  reads these types yet. No cook artifact, content-addressed cache, invalidation,
  or migration exists. P-01's report-level catalog/editor sentence, P-02, and P-03
  are still open; C-01/C-02/C-05 and Tessera T-* runtime gates are not advanced by
  this data-only slice.
* **Mapping is IR-side only.** The render crates must map their configs into the
  provided scalar helpers. No existing render file was changed to call them.
* **Single emitter shape.** Only `sphere_shell` is representable; it is the only
  shape consumed by the current persistent proof. There are no burst/loop/curve/
  lifecycle modules, expression graphs, or emitter collections.
* **No seed semantics here.** `seed` is persisted data; deterministic particle
  generation and RNG stability remain runtime responsibilities. The proof-local
  import adds metadata and defaults and is not a schema migration for all possible
  future v1 producers.
* **Budgets are declarations.** `max_state_bytes`, `target_frame_time_ms`,
  `max_visible_triangles`, `max_resident_clusters`, and VRAM figures are authored
  limits/goals. None is a measured GPU time, allocation, or performance claim; the
  canonical tiers (`spike_not_100k`, `interactive`, `target_100k_60hz`) are labels
  only.
* **Capabilities are labels.** They are not probed against a `wgpu` adapter or any
  machine; no adapter/requirement negotiation is implemented.
* **Tessera is not proof parity.** `beech_budget()` quotes source counts from the
  GPU slice and uses the builder-clamped 128-vertex limit; it does not recreate that
  proof's 256-vertex cluster cap, 46-cluster count, or compressed byte result.
* **Stable IDs are syntax-checked, not registered.** Uniqueness across assets,
  content-hash binding, revision provenance signatures, and a migration registry
  are not implemented. No proptest/fuzz coverage; validation is covered by the
  deterministic unit cases above.
