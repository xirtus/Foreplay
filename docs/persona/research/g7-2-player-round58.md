# G7-2 Player GPU capture — round 58 (1280×720, FOV 60, actual tiers)

**Status: FAIL against the predeclared round-57 tolerance contract — 1 of 5
checks fails at all three boundaries (boundary-pop cluster).** No threshold
was changed after capture. This is the actual Player camera path, not the
Studio 512² preview and not the CPU fallback.

## Harness and evidence

- Harness: `crates/foreplay-player/examples/g7_2_player_lod_capture.rs`
  (`cargo run -p foreplay-player --example g7_2_player_lod_capture`).
- Captures: `port_mounts/persona-g7-2-player-round58/` — 19 GPU captures
  (13 main ladder, 3 previous-tier at the boundary, 3 groomless baselines),
  each 1280×720 PNG + raw RGBA8. Receipt:
  `player-capture-receipt.json`; metrics: `metrics.json`.
- Metrics script: `scripts/g7_2_player_lod_metrics.py`.
- Contract: `docs/persona/gates/G7-2-tolerance-contract-round57.json`
  (unchanged; IoU ≥ .99, gap bbox ≤2×2, hole ≤0.05%, outside-LOD delta
  ≤8/255, boundary pop cluster ≤2×2).
- Scene: `port_mounts/persona-tina-g1-runtime/Scene.fscn` → `Tina.persona.json`
  revision 0, through the generic `PortablePersonaScene::load` loader. No
  Fernbank/synthetic shortcut.
- Camera: scene `Camera3D` added by the harness with `fov = 60.0`, target =
  instance placement origin `(0, 0.8422838, 0)`, position =
  origin + (0, 0, d), `look_at(target, Vec3::Y)` inside
  `PlayerRuntime::unified_scene_input`. Measured origin distances equal the
  requested distances exactly (3.0 … 60.0 m).
- Viewport: 1280×720, vertical FOV 60. Renderer: **hardware GPU** —
  `Apple M5 (Metal) - Driver: [IntegratedGpu]`, all 19 captures
  `used_hardware_gpu=true`, backend `Metal/wgpu30-Unified`. No
  SoftwareFallback frame is used (a fallback frame would have been rejected by
  the harness).
- Budget ladder (round-57 conservative ladder): HeroLod0 68,005 / NearLod1
  60,000 / CrowdLod2 50,000 / ImpostorLod3 40,000 curves. Ladder is set via
  `PortablePersonaScene::set_authored_groom_lod_budget_ladder`; the full
  frame path then applies it in `update_lod_tiers` →
  `PortableGroom::set_lod_tier`.

## Tier assignment (both directions, actual thresholds)

Ascending main captures through the real frame path
(`PlayerRuntime::render_offscreen_unified_hdr` → `unified_scene_input`):

| distance | tier | groom budget | triangles |
|---:|---|---:|---:|
| 3.0 | HeroLod0 | 68,005 | 12,328,232 |
| 5.9 | HeroLod0 | 68,005 | 12,328,232 |
| 6.0 | NearLod1 | 60,000 | 10,893,520 |
| 6.1 | NearLod1 | 60,000 | 10,893,520 |
| 12.0 | NearLod1 | 60,000 | 10,893,520 |
| 17.9 | NearLod1 | 60,000 | 10,893,520 |
| 18.0 | CrowdLod2 | 50,000 | 9,101,164 |
| 18.1 | CrowdLod2 | 50,000 | 9,101,164 |
| 30.0 | CrowdLod2 | 50,000 | 9,101,164 |
| 44.9 | CrowdLod2 | 50,000 | 9,101,164 |
| 45.0 | ImpostorLod3 | 40,000 | 7,308,924 |
| 45.1 | ImpostorLod3 | 40,000 | 7,308,924 |
| 60.0 | ImpostorLod3 | 40,000 | 7,308,924 |

A descending pass (same `update_lod_tiers`) gives the matching tier at every
distance. `revision=0`, `source_skins=2`, `source_clips=3`, controls={} (Tina
scene has no live-control overrides), no body-control state, groom counts
(68005,68005) are identical in every capture. The scene has no
`persona_cloth_playback`, so there is no cloth playback state to alter.
Draw calls stay 12 for all groom tiers (10 for groomless baselines); only
triangles/groom segments change.

## Contract metrics at actual boundary distances (1280×720)

Each boundary compares the higher-tier budget capture and the new-tier budget
capture at the **same distance and camera**; the hair/LOD mask is the union of
the tier and previous-tier diffs against the same-distance groomless baseline.
Gap ignores pixels adjacent (8-neighbour) to the new mask (1 px AA band).
Hole = enclosed background components in the new-tier character mask.
Boundary pop = connected components of pixels changing >2/255 between the
same-distance adjacent-tier frames.

| boundary | prev→new | masks prev/new px | silhouette IoU | symdiff | hair mask px | gap comps / px | hole px (pct) | boundary changed px / comps / largest bbox | outside-hair max δ / px>8 | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 6 m | Hero→Near | 4336 / 4331 | 0.998386 | 7 | 291 | 0 / 0 | 1 (0.0231%) bbox 1×1 | 76 / 37 / 5×3 (area 9) | 1 / 0 | **FAIL pop only** |
| 18 m | Near→Crowd | 496 / 495 | 0.997984 | 1 | 50 | 0 / 0 | 0 (0%) | 25 / 14 / 3×3 (area 6) | 1 / 0 | **FAIL pop only** |
| 45 m | Crowd→Impostor | 82 / 82 | 1.000000 | 0 | 12 | 0 / 0 | 0 (0%) | 10 / 1 / 4×4 (area 10) | 0 / 0 | **FAIL pop only** |

Threshold checks: silhouette IoU ≥ .99 **PASS** all; gap ≤2×2 **PASS** all
(0 gap pixels); hole ≤0.05% **PASS** all; outside-LOD delta ≤8/255 **PASS**
all (max 1); boundary pop cluster ≤2×2 **FAIL** all (5×3, 3×3, 4×4).

Actual distance-crossing frames (0.1 m camera step, ascending) include normal
perspective change and are worse: 5.9→6.0 changed 3,237 px, 103 components,
largest 96×170 (area 2,773); 17.9→18.0 changed 261 px, 36 components, largest
10×23; 44.9→45.0 changed 28 px, 10 components, largest 4×3. Reverse-direction
difference masks are symmetric. These also fail the 2×2 pop rule.

## What passes / what remains

- First actual-Player 1280×720 FOV60 GPU evidence: tier selection at both
  sides of 6/18/45 m, real groom ladder 68,005→60,000→50,000→40,000 curves,
  measured segment/triangle cost drop, full-character silhouette IoU ≥ .998,
  zero uncovered gaps after 1px AA, zero interior holes at 18/45 m (1 px /
  0.023% at 6 m), outside-hair delta max 1/255.
- The predeclared boundary-pop rule (largest changed-pixel cluster ≤2×2 px)
  still fails at all three boundaries (5×3 / 3×3 / 4×4 at the same-distance
  tier switch). Per contract this is a **G7-2 FAIL**; no candidate change.
- CPU/headless fallback unchanged: SoftwareFallback only clears the colour and
  does not rasterize Persona; `run_headless_ticks` has no camera and stays
  HeroLod0. Not used as evidence.

## Reproduce

```sh
cargo run -p foreplay-player --example g7_2_player_lod_capture
python3 scripts/g7_2_player_lod_metrics.py port_mounts/persona-g7-2-player-round58
```
