# Ecosystem Integration Map — `flora-live-2026`

Maps how `crates/foreplay-flora` composes with the broader `xirtus/Foreplay` engine without duplicating primitives or violating `MPL-2.0` vs `GPL-3.0-only` boundaries.

| Sibling Crate / Subsystem | License | Integration Surface | Status in `flora-live-2026` |
| --- | --- | --- | --- |
| `foreplay-core::arbor_catalog` | `MPL-2.0` | Embedded `species_dna.bin` (`2,237` MIT species presets + `402` phenology calendars, zero alloc) | **WIRED (`M4`)** via `Species::from_catalog_dna` (`species.rs`) & `Env::from_day_of_year` (`env.rs`) with `evaluate_phenology` parity tests |
| `foreplay-core::omm_impostor` | `MPL-2.0` | Canonical `SoftwareOmm256` + `ImpostorSilhouetteStrip` + `ImpostorOutlineLut` | **REUSED** via `foreplay-flora::omm` & `splat`; GPU strip baking (`cs_bake_impostor_strips`) feeds exact `ImpostorSilhouetteStrip` layout to `vs_imp` |
| `foreplay-tessera-scatter` | `MPL-2.0` | `ScatterRenderer`, `ScatterPrototype`, `undergrowth::*` meshes & `scatter.wgsl` LOD bias | **OPTIMIZED (`M3`)** via tightened `Floor::prototypes()` `min_px` & `SHADOW_LOD_BIAS = 3.5` (cuts `sh0` floor tris `20–28×`, main micro-tris `12–18×`) |
| `foreplay-ground` | `MPL-2.0` | Shared `WIND_WGSL` gust field (`wind_gust`) | **HOISTED (`M2`)** into `cull.wgsl` per-tree `vis_wind` (eliminates `550,000×` redundant per-vertex gust evaluations) |
| `foreplay-quarry` | `MPL-2.0` | `ROCK_LOOK_WGSL` rock surface shading + `SharedLight` `floor.wgsl` | **HARDENED (`M2`)** — `floor.wgsl` preserves 7-arg `shade_leaf` compatibility and clamps `o.aux.x` to `200.0` (no `f16` `+Inf` MSAA bleed on distant rocks) |
| `foreplay-matsynth` | `MPL-2.0` | CC0 photo scans (`bark`, `ground`, `rock`, `litter`) | **UPGRADED (`M2`)** — bark scan UV tightened `2.0×0.8 -> 4.0×2.8` with 2-octave braided fissure blend (`fs_bark` / `fs_bark_opaque`) |
| `foreplay-render` | `MPL-2.0` | `volumetric_fog.rs` froxels, `arbor_nanite_gpu.rs` `SoftwareOmm256` | **NEXT WAVE** — candidate for unifying `fs_shafts` into `foreplay-render::volumetric_fog` once open `render` PRs settle |
| `foreplay-polyamour` / `foreplay-editor` | `MPL-2.0` / `GPL-3.0-only` | `arbor_*` 13 exporters & `FloraStudio` UI | **NEXT WAVE** — stacked after `foreplay-flora` Wave 1 lands (strict `#889` single-crate branch discipline) |
