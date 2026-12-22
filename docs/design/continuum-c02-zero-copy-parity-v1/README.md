# Continuum C-02 zero-copy parity — Wave M G4q

**Date:** 2026-12-22 · **Mode:** ENGINE R&D, Track X convergence · **Board item:** Wave M **G4q**
(reduce the feature gap between `ZeroCopyGpuOnly` and `BlockingCapture`, or quantify the exact
difference with a stage matrix + per-pixel measurement)

**Status:** **PASS — 17/17 checks** in [receipt.json](receipt.json). Measured: with the new
opt-in `UnifiedPipelineConfig::apply_zero_copy_shared_content_policy()` the production 100k
Continuum frame is **bit-identical between zero-copy and BlockingCapture on all 29 frames**
(`RGBA8` **and** pre-tonemap `Rgba16Float` HDR). Without that policy the two modes differ on
**9,275 / 36,864 px (25.16 %)** at step 24 — all of it the blocking-only **SSGI/SSR** stage.
This is content parity for the shared subset only; SSGI/SSR is **not** implemented in
zero-copy and is **not** claimed as parity.

## The result in one table

| 192×192, 24 enabled steps, 100k recipe | zero-copy | BlockingCapture | equal? |
|---|---|---|---|
| default `UnifiedPipelineConfig` (production config) | step 24 `7f81dd83…` | step 24 `65608ef8…` | **no — 9,275 px (25.16 %) differ**, mean \|Δ\| 3.2613, max Δ 57 |
| + `apply_zero_copy_shared_content_policy()` | step 24 `7f81dd83…` | step 24 `7f81dd83…` | **yes — 0 px differ on all 29 frames, HDR f16 also identical** |
| blocking-only flags toggled, zero-copy output | `7f81dd83…` | n/a | zero-copy is invariant to the flags (identical all frames) |
| blocking default vs blocking shared | n/a | same 9,275 px differ | the whole default gap = the SSGI/SSR stage |

Both default hashes reproduce the Wave L G4n receipt exactly (zero-copy off `6d586e61…`,
step 1 `9f26554f…`, step 24 `7f81dd83…`; blocking step 24 `65608ef8…`), so the measurement
is on the same production scene/recipe/clock and a different result would have been visible.

## Stage / pass coverage (exact, read from `unified_pipeline.rs` at this revision)

Both modes share the same `UnifiedRenderFrameInput` built by
`PlayerRuntime::unified_scene_input()` (now `pub`): same camera, draws, lights, producer frame
and clock. `blocking_cpu = readback_mode == UnifiedReadbackMode::BlockingCapture`.

| Stage (source) | GPU passes / work | ZeroCopyGpuOnly | BlockingCapture | production 100k scene, **default config** |
|---|---|---|---|---|
| 1. frustum + masked HOC (CPU) | — | runs | runs | runs (occluders empty → frustum only) |
| 2. MultiMesh indirect cull | multimesh cull compute + args | runs; its own cull readback is a **blocking map in both modes** | same | skipped (no multimeshes) |
| 3. GPU particles + compaction + trails | `cs_particles_step_pass`, `cs_compact_block_counts_pass`, `cs_compact_scan_blocks_pass`, `cs_compact_scatter_pass`, `cs_build_trail_geometry_pass` | runs (resident, 0 readback) | runs (resident, 0 readback) | runs after enable (24 steps) |
| 4. cached pipeline acquisition | — | runs | runs | runs |
| 5. cluster bin, shadow atlas, G-buffer MRT, unpack | `unified_cluster_bin_pass`, `unified_shadow_layer_pass`×layers, `unified_gbuffer_mrt_pass`, `unified_gbuffer_unpack_pass` | runs | runs | cluster/G-buffer/unpack run; **0 shadow layers** (Key `shadow_enabled=false`) |
| 6. clustered decals | `cs_bin_decals_clusters`, `cs_evaluate_clustered_decals` | **skipped** (blocking-only gate) | only if `enable_decals && !decals.is_empty()` | skipped: flag true, **decals input empty** (runtime never fills it) |
| 7. direct PBR, probe GI, baked LM GI | `unified_direct_pbr_pass`, `unified_probe_gi_pass`, `unified_baked_lightmap_gi_pass` (conditional) | runs | runs | direct + probe run; no baked lightmap/probe |
| 8. `.gdshader` draws + CPU particle overlay | `unified_gdshader_particle_pass`, `unified_post_gdshader_depth_unpack` (cond.), CPU overlay readback | **skipped**; particles go through stage 13 GPU overlay | runs when `gdshader_draws` and/or particles/ribbons present | blocking draws particles here; gdshader empty; zero-copy at stage 13 |
| 9. Hi-Z + visibility-bitmask GTAO/SSIL + Hi-Z SSR | `cs_hiz_init`, `cs_hiz_downsample`, `cs_visibility_bitmask_gi_pass`, `cs_hiz_ssr_pass`, `cs_ssr_temporal_resolve_pass` + CPU composite | **skipped** | only if `enable_ssgi || enable_ssr` | **RUNS — the only live blocking-only stage; the entire content gap** |
| 10. separable SSS | `cs_sss_separable` (H+V) | **skipped** | only if `enable_sss && any sss_strength > 1e-4` | skipped: flag true, all `sss_strength == 0` |
| 11. froxel volumetric fog | `cs_fog_inject`, `cs_fog_temporal_reproject`, `cs_fog_raymarch_integrate` | **skipped** | only if `enable_volumetric_fog && !fog_volumes.is_empty()` | skipped: flag true, **fog_volumes empty** |
| 12. TAA + RCAS | `cs_taa_resolve`, `cs_taa_rcas` | **skipped** (jitter still keyed off `enable_taa` for both) | only if `enable_taa` | skipped: default **false** |
| 12B. Rays House pre-tonemap | `unified_pack_rays_house_surface`, `unified_pre_rays_hdr_combine` (zero-copy only), `RayPipeline::execute_pre_tonemap` | runs rays; **particle overlay gated OFF when rays applied** | runs rays (particles already at stage 8) | skipped: `UnifiedRayConfig::default()` enables nothing |
| 13. transparent material pass | `unified_source_alpha_pass` | **runs when alpha-blended draws exist** (not gated) | runs | skipped (no transparent draw) |
| 13. authored grooms | `AuthoredGroomPass` draws | **runs when authored_grooms non-empty** (not gated) | runs | skipped (no groom) |
| 13. GPU HDR combine | `unified_gpu_hdr_combine_pass` → `s_linear_hdr` + `u_final_hdr` | runs | **does not run**: CPU `combined_hdr` + pack + `write_texture` | zero-copy only |
| 13. GPU-only particle/trail overlay | `unified_particle_overlay_gpu_only_pass` (billboard + ribbon indirect) | runs when `!rays_applied` && particles | **does not run** (particles are stage 8) | zero-copy only (Wave L G4n) |
| 13. HDR tonemap resolve | `unified_tonemap_resolve_pass` | runs | runs | both |
| 13. GPU copy to `ZeroCopyViewportBridge` | `copy_texture_to_texture` (`u_ldr`→`Rgba8Unorm`) | runs | does not run | zero-copy only |

**Correction to the G4n README.** The Wave L G4n section “What the zero-copy path renders — and
what it skips” lists *transparent* and *authored grooms* as skipped in zero-copy. At this
revision that is **not** true: the transparent pass (`if !transparent_depths.is_empty()`) and the
authored-groom loop run in both readback modes (they are not inside a `blocking_cpu` branch).
Only `transparent_capture` (the HDR/depth readback copy) is blocking-only. The matrix above is
the corrected reading. `zero_copy_content_gaps()` reports the input-side gap that has no config
toggle (`gdshader_draws`; the production 100k scene has none).

### Production configuration audit

`PlayerRuntime::unified_scene_input` uses `UnifiedPipelineConfig::default()` +
`self.ray_config` (default: every ray feature false). The default flags:

| flag | default | executes in the 100k proof scene? |
|---|---|---|
| `enable_ssgi` | **true** | **yes — blocking only** (with `enable_ssr`) |
| `enable_ssr` | **true** | **yes — blocking only** |
| `enable_sss` | true | no (`sss_strength == 0` on every draw extras; default) |
| `enable_volumetric_fog` | true | no (`fog_volumes` never populated by the runtime) |
| `enable_decals` | true | no (`decals` never populated by the runtime) |
| `enable_taa` | false | no |
| rays (all) | false | no |
| `.gdshader`, `authored_grooms`, transparent, multimeshes, occluders | — | empty / none in the proof scene |

`runtime.rs` never assigns `decals`, `fog_volumes`, `gdshader_draws`, `multimeshes`, `occluders`,
`baked_lighting_receivers`, `lightmap_bake`, `tetrahedral_probes`. So for the production
Continuum 100k scene **the whole default content difference is the SSGI/SSR stack** (Hi-Z
pyramid + visibility-bitmask AO/SSIL + Hi-Z SSR + its temporal resolve, and the CPU composite
`direct * ao^0.25 + ind_diff * ao + ssil * albedo + ssr-mixed spec`). This is directly measured:
blocking default vs blocking shared-content changes exactly the same 9,275 px / same mean/max
delta as zero-copy default vs blocking default; all other output-presence flags are false.

## What was changed (small)

| file | change |
|---|---|
| [crates/foreplay-render/src/unified_pipeline.rs](../../../crates/foreplay-render/src/unified_pipeline.rs) | **new** `UnifiedPipelineConfig::apply_zero_copy_shared_content_policy()` (clears `enable_decals/enable_ssgi/enable_ssr/enable_sss/enable_volumetric_fog/enable_taa`, `rays = default`), `zero_copy_blocking_only_features()` (names the enabled gap flags), `UnifiedRenderFrameInput::zero_copy_content_gaps()` (`gdshader_draws`). **new** blocking shared-content f16 pass-through (below) and a parity unit test. |
| [crates/foreplay-player/src/runtime.rs](../../../crates/foreplay-player/src/runtime.rs) | `unified_scene_input()` made `pub` (+ doc): the parity harness submits the same frame input to both readback modes. No behavior change. |
| [crates/foreplay-player/src/bin/continuum_c02_zero_copy_parity_proof.rs](../../../crates/foreplay-player/src/bin/continuum_c02_zero_copy_parity_proof.rs) | **new** proof binary: four fresh runtimes, 100k recipe, 24 steps × 192², per-frame RGBA8 + HDR-f16 diffs, map probes, alive cross-checks, PNG captures, receipt + manifest. |

### The one-ULP residual and the blocking f16 pass-through fix

After the policy alone the shared comparison was identical on the off frames and the seed frame
but **not bit-exact on the enabled frames**: 0–2 pixels/frame differed by 1 LSB (e.g. step 24:
1 px, max Δ 1; HDR f16 diagnostic: 96 px / 97 values at step 24 differed by exactly one f16
word). A cube-only scene (no particles) had identical HDR bits, which localised the residual to
the particle-overlay path, not to the HDR combine:

* zero-copy: GPU `unified_gpu_hdr_combine_pass` writes f16 `u_final_hdr`, then the GPU
  additive particle overlay blends straight onto it (as f16).
* blocking: the f16 overlay `u_overlay` is read back and **decomposed** into
  `direct = (overlay - ind_diff - ind_spec).max(0)`, then re-combined to f32 `combined_hdr`
  and re-encoded to f16 by `pack_rgba32f_to_rgba16f_bytes_into`. That subtract/re-add round trip
  can lose the last f16 bit on some particle pixels.

Fix (`unified_pipeline.rs`): when `blocking_cpu` has **no blocking-only post stage
enabled** (`enable_ssgi/ssr/sss/volumetric_fog/taa` all false, rays disabled) and
`gdshader_draws_executed == 0`, the f16 overlay readback **is** the final pre-tonemap HDR; the
blocking path now stores those exact decoded f16 values into `combined_hdr` and skips the
subtract/re-indirect recombine (`overlay_f16_is_final`). Every other case — default
BlockingCapture (SSGI/SSR on), gdshader draws, post effects, rays — takes the old path
unchanged. Result: the blocking shared-content capture hash moved `1e0e132e…` → `7f81dd83…`
(equal to zero-copy); the blocking default capture hash is still `65608ef8…` and the zero-copy
hashes are unchanged.

## Measurement method

[continuum_c02_zero_copy_parity_proof.rs](../../../crates/foreplay-player/src/bin/continuum_c02_zero_copy_parity_proof.rs)
runs four fresh `PlayerRuntime`s on the same `IrScene` (EffectStage, FloorSlab, Key,
ProofCamera — the G4n scene) and the validated
[`continuum.ember_shell.runtime_100k.v1` recipe](../continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json)
(100,000 particles, trail 8, ribbon sections 6, seed 1337, radius scale 0.16, dt 1/60):

```
zero_copy_default       ZeroCopyGpuOnly   UnifiedPipelineConfig::default()
blocking_default        BlockingCapture   UnifiedPipelineConfig::default()
zero_copy_shared        ZeroCopyGpuOnly   default + apply_zero_copy_shared_content_policy()
blocking_shared         BlockingCapture   default + apply_zero_copy_shared_content_policy()
```

Each: 3 off warm-up frames (ticks 1–3) → enable producer → 24 step+render frames (ticks 4–27,
step 1 = 100,000 alive, step 24 = 47,420 alive) → disable → 2 off-again frames (ticks 28–29).
Every frame goes through the public `unified_scene_input()` builder (so `frame_index`,
`time_seconds`, producer frame and config are identical between modes); zero-copy renders into
the `ZeroCopyViewportBridge` (`Rgba8Unorm`) and is verified by `readback_rgba8` **after** its
render call. All 29 frames of every run are hashed and compared. A verification-only
`u_final_hdr` (`Rgba16Float`) readback is taken after each render for the HDR-f16 comparison.
The HDR diagnostic readback is not counted in the render-call map probe.

### Per-pixel differences (default config gap, 192×192)

| frame | changed px | % | mean \|Δ\| (RGBA) | max Δ (channel) | per-pixel peak p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| off (tick 3) | 9,074 / 36,864 | 24.61 % | 4.4126 | 74 | 43 | 51 |
| step 1 (tick 4, 100k alive) | 9,192 | 24.93 % | 3.7473 | 57 | 43 | 51 |
| step 24 (tick 27, 47,420 alive) | 9,275 | 25.16 % | 3.2613 | 57 | 40 | 51 |
| off again (tick 29) | 9,081 | 24.63 % | 4.4512 | 73 | 43 | 51 |

All 29 frames differ (9,067–9,280 px, min–max). The difference is quiet-floor/haze from the
SSGI AO/SSIL/SSR composite, not the ember particle geometry: default zero-copy vs default
blocking and blocking default vs blocking shared have identical changed counts and deltas
(25.16 %, 9,275 px).

### Shared-content parity result (after the fix)

* `zero_copy_shared` vs `blocking_shared`: **29 / 29 frames byte-identical** RGBA8
  (`changed_pixels = 0`, max Δ 0), **and** HDR f16 all frames equal (0 differing values).
* `zero_copy_default` vs `zero_copy_shared`: identical on all 29 frames — the blocking-only
  flags are invisible to the zero-copy path (expected: those branches are `blocking_cpu` gated).
* zero-copy frames return empty `rgba8` / `hdr_rgba32f` / `depth_ndc` (no CPU pixels).
* Per-frame render-call blocking map probe: **0** map batches for all 58 zero-copy render calls;
  blocking default **5 batches / 11 mapped buffers per enabled step**; blocking shared
  **4 / 9** per step (the SSGI readback is gone). Only `bridge.readback_rgba8` verification
  (after the render call) adds maps in the proof.
* The zero-copy shared content still shows the Continuum effect: off → step 24 changes
  **19,612 / 36,864 px (53.20 %)**, matching the G4n off→on figure.
* Alive counts match in all four runs: 100,000 at step 1, 47,420 at step 24; producer emitted
  24 frames. Telemetry: draw_calls 4 after enable; particles output present every enabled step;
  gdshader_draws_executed 0; `ssgi_output_present` true only in blocking default
  (hiz_mip_count 9), false in zero-copy and blocking shared.
* Timings: host CPU wall around the render call is recorded per run in
  `receipt.json` → `runs.*.step_wall_ms`. It is **noisy** — back-to-back runs of the same
  binary on this loaded host moved p50 by 2–10× (zero-copy default p50 15–27 ms; blocking
  default p50 92–195 ms; G4n recorded 82 ms for zero-copy) — so no speed, GPU-time or 60 Hz
  claim is made. The blocking walls include its blocking readbacks; the zero-copy wall
  excludes the separate verification bridge readback. Only the map counts are controlled.

## Options and costs

| option | what it gives | cost / verdict |
|---|---|---|
| **A — shared-content policy** (implemented, measured) | bit-exact zero-copy ↔ BlockingCapture pixels for the shared subset (default 100k content minus SSGI/SSR); captures/tests and live path are comparable | opt-in; **loses SSGI/SSR** (25 % of pixels change on the proof scene, mean 3.26, max 57). Default config and its hashes are untouched. No new GPU pass; blocking shared saves 1 map batch + 2 mapped buffers/step. |
| **B — GPU-resident SSGI/SSR in zero-copy** | would make default-config parity | **not implemented**: today the SSGI/SSR runner takes CPU depth/surface/HDR arrays (maps + rebuilds them each frame) and composites AO/SSIL/SSR on the CPU. A zero-copy port needs new GPU shaders that read `u_depth_stor`/`u_surf_stor`/`u_direct_out` directly, Hi-Z on device, and a GPU AO/SSIL/SSR composite folded into `unified_gpu_hdr_combine_pass`. Medium/large; must be a separate wave. |
| **C — offline-only effects / separate tier** | keep SSGI etc. only in the offline reference and declare zero-copy the live content tier | honest but needs an explicit C-02 scope statement; `zero_copy_blocking_only_features()` must be empty before any pixel parity claim. |
| **D — CPU-fed SSGI in zero-copy** | pixel parity for SSGI | reintroduces blocking readbacks into the live frame path — defeats G4. Reject. |
| **E — make the runtime defaults the shared subset** | one default config everywhere | would change BlockingCapture default output (`65608ef8…` breaks); only with an explicit product decision. The windowed entrypoint `render_windowed_raster` already turns off SSGI/SSR/fog for its zero-copy path (but not SSS/TAA), so windowed and offscreen-capture content are already different. |

## What C-02's “one production scene path” needs

A single frame input **and** a single feature policy, not just a shared builder:

1. both the live zero-copy entrypoint and the capture/verification entrypoint must submit the
   same `UnifiedRenderFrameInput` (they do via `unified_scene_input`), and
2. the frame's `UnifiedPipelineConfig` must be in the shared content subset — i.e.
   `zero_copy_blocking_only_features().is_empty()` and `zero_copy_content_gaps().is_empty()`
   (call `apply_zero_copy_shared_content_policy()`; leave `gdshader_draws` empty), **or** the
   missing stages must be implemented GPU-resident in zero-copy (option B).
3. the windowed path (`render_windowed_raster`) must follow the same policy: it currently sets
   `rays=default`, `enable_ssgi=false`, `enable_ssr=false`, `enable_volumetric_fog=false` but
   leaves SSS/TAA flags from the default config — it should call the shared-content policy.
4. capture/verification hashes must be taken from the same readback-free path (the bridge
   target), not from a default `BlockingCapture` frame, unless the shared policy is applied.

With (1)+(2)+(4) the proof measures **bit-identical** output for the 100k scene, so “one
production scene path” can be claimed for that scene/config. The default-flag SSGI/SSR reference
remains a separate, higher-quality offline tier until option B lands. (Effect attachment via a
scene node, windowed/present at 100k and 60 Hz remain separate C-02 gaps — not touched here.)

## Commands

```bash
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
export CARGO_TARGET_DIR=/tmp/foreplay-c02-zero-parity-target

# build + run the parity proof (writes receipt.json, manifest.json + PNGs into the directory)
cargo build -p foreplay-player --bin continuum_c02_zero_copy_parity_proof
/tmp/foreplay-c02-zero-parity-target/debug/continuum_c02_zero_copy_parity_proof \
    --out docs/design/continuum-c02-zero-copy-parity-v1 --steps 24 --size 192

# parity unit test (simple cube scene, shared policy → 0 changed pixels)
cargo test -p foreplay-render --lib zero_copy_shared_content_policy_matches_blocking_capture_pixels

# regression tests rerun after the change (all pass)
cargo test -p foreplay-render --lib zero_copy_gpu_only_and_async_ring_eliminate_blocking_readbacks
cargo test -p foreplay-render --lib unified_particles_indirect_alive_compaction_and_dead_control_metal
```

## Captures

[capture-zero-copy-default.png](capture-zero-copy-default.png),
[capture-blocking-default.png](capture-blocking-default.png) (the default gap — SSGI/SSR haze on
the floor), [capture-zero-copy-shared.png](capture-zero-copy-shared.png),
[capture-blocking-shared.png](capture-blocking-shared.png) (identical),
[off-zero-copy-default.png](off-zero-copy-default.png),
[off-blocking-default.png](off-blocking-default.png),
[diff-default-zero-copy-vs-blocking.png](diff-default-zero-copy-vs-blocking.png),
[diff-shared-zero-copy-vs-blocking.png](diff-shared-zero-copy-vs-blocking.png) (black),
[diff-blocking-default-vs-shared.png](diff-blocking-default-vs-shared.png),
[diff-zero-copy-off-vs-capture.png](diff-zero-copy-off-vs-capture.png) (ember visibility).

## Limits / NOT claimed

* **No SSGI/SSR parity.** Those stages exist only in BlockingCapture; the shared policy
  disables them. The default-config gap is measured, not closed.
* Shared-content parity is measured for the production 100k proof scene/config at 192×192 for
  24 steps. Not measured: windowed/present path, other scenes, other sizes/backends.
* RGBA8 (Rgba8Unorm) post-tonemap plus pre-tonemap HDR f16; zero-copy does not materialise
  `hdr_rgba32f`/depth CPU vectors (compared via the u_final_hdr texture readback only).
* Host CPU wall only; **no GPU timing, no 60 Hz claim**. Run order was fixed, host load varied.
* The shared content policy is opt-in. `UnifiedPipelineConfig::default()` still enables the
  blocking-only flags, and the `render_windowed_raster` gap noted above is not changed.
* `gdshader_draws` remain a zero-copy gap that has no config toggle (`zero_copy_content_gaps()`
  reports it); the production 100k scene has none. Decals/SSS/fog/rays remain shared-content
  exclusions; transparent and authored grooms run in both paths (G4n note corrected).
* MultiMesh indirect culling still performs a blocking map in both readback modes when
  multimeshes are present; the production 100k scene has none. Zero-copy “0 maps” is for this
  scene/config.
* Effect attachment via scene node, windowed editor capture and 60 Hz remain outside this
  receipt (other C-02 gates).

## Files

* [receipt.json](receipt.json) — machine receipt: 17 checks, stage matrix, four run summaries
  with 24 step rows, comparisons (RGBA8 + HDR f16), timings, limits.
* [manifest.json](manifest.json) — sha256/bytes of evidence, source files and the recipe.
* [continuum_c02_zero_copy_parity_proof.rs](../../../crates/foreplay-player/src/bin/continuum_c02_zero_copy_parity_proof.rs)
  — proof binary.
* PNG captures listed above.
