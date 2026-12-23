# G7-2 slice — Player published-revision LOD tier selection (round 51)

Status: **bounded implementation**. The generic published-revision Player path
(`foreplay-player/src/portable_persona.rs`) now selects the four canonical
Persona LOD tiers by camera distance and keeps the loaded character state
intact. This does **not** close G7-2: published documents carry one authored
resolution, so there is no alternate LOD mesh/groom budget/impostor billboard
to switch to yet; tier selection is not geometry decimation.

## Inventory (before round 51)

- `PortablePersonaScene::load(scene_path, scene)` walks scene nodes with
  `persona_document` + integer `persona_document_revision`, and calls
  `CharacterDocument::read_scene_source_with_groom(scene_path, reference,
  revision)`. That loader checks the exact published revision (a missing
  revision errors with the current revision). It is a generic file-backed
  loader; there is no Fernbank/synthetic pack path in `portable_persona`.
- `portable_persona.rs` had a camera-driven `PersonaTissueQuality` selector
  for secondary motion but **no** `PersonaLodTier` and no
  Hero/Near/Crowd/Impostor tier selection. `PersonaLodTier` existed only in the
  separate managed `persona_runtime` pack path.
- `runtime.rs::unified_scene_input` calls `PortablePersonaScene` for draws and
  grooms. Player headless ticks do not call the render path.

## Round-51 changes

- `PersonaInstance` has a public `lod_tier: PersonaLodTier` (starts
  `HeroLod0`, or the optional scene-reference `persona_lod_tier` value seeded
  by the G7-1 round-51 placement path). It is view state, not document state.
- `PortablePersonaScene::update_lod_tiers(scene, camera_position)` computes the
  distance from each instance's node placement (`placement(node, height).origin`)
  to the camera and assigns `persona_runtime::select_lod_tier(distance)` — the
  shared canonical thresholds: `<6 m` HeroLod0, `<18 m` NearLod1, `<45 m`
  CrowdLod2, otherwise ImpostorLod3. It returns the chosen tier per `NodeId`.
- `PortablePersonaScene::lod_tiers()` exposes the current map.
- `runtime.rs::unified_scene_input` calls `update_lod_tiers` after
  `set_tissue_view(cam, …)` each time it builds the frame input.
- `update_lod_tiers` writes **only** `lod_tier`. Revision, live controls,
  body-control state/summary/rest positions, source skin/clip counts,
  authored-groom fields, cloth playback and draw source mapping are untouched.

### Round 52 — real authored-groom cost ladder

`update_lod_tiers` now also calls `PortableGroom::set_lod_tier(tier)` when an
instance has authored groom. The HeroLod0 groom budget (default all authored
curves; legacy env flag 8,000) is reduced to: **Hero full, Near 1/2,
Crowd 1/4, Impostor 0 strands**. `strands_at_pose` already samples the stored
curve order evenly across the packet, so density drops without leaving a bald
strip. A budget change invalidates the cached posed groom so the next
`groom_draw` uses the new budget; the groom source counts/root count and all
non-groom state are untouched.

Measured cost metric: `UnifiedAuthoredGroomDraw::segment_count()` (the
hero-strand pass input). For a 16-curve authored-groom fixture loaded through
the generic published-revision loader: **Hero 16 curves/16 segments → Near
8/8 → Crowd 4/4 → Impostor 0/0 → Hero restores 16/16**. This is a real
reduction of hero-strand geometry sent to the pass, proportional to the curve
budget. It is the only measured LOD cost drop: the body/skin GLB draws, cloth
playback and tissue draws are still shared across tiers (no alternate LOD
mesh, no cloth sample reduction, no impostor billboard/cull). No screenshot
parity was measured; no-visible-gap is only supported by the existing
even-curve sampling plus unchanged non-groom geometry.

## Test

`crates/foreplay-player/src/portable_persona.rs`:

```sh
cargo test -p foreplay-player --lib portable_persona
# 27 passed; 0 failed; 1 ignored; 448 filtered out
```

New test
`portable_persona::tests::portable_persona_lod_tiers_select_by_distance_and_preserve_loaded_state`:

- builds a temporary `CharacterDocument` from the animated skinned triangle
  fixture and loads it through the generic published-revision
  `PortablePersonaScene::load` path (revision 0);
- also writes an `FPCLOTH1` sidecar and sets `persona_cloth_playback`, so the
  loaded state includes a cloth playback field; asserts the fixture has
  `source_skins > 0`, `source_clips > 0`, and `cloth_playback.is_some()`;
- at distances 0 / 5.999 / 6 / 17.999 / 18 / 44.999 / 45 m (relative to the
  node placement origin) asserts exact tier results HeroLod0, HeroLod0,
  NearLod1, NearLod1, CrowdLod2, CrowdLod2, ImpostorLod3;
- after every transition compares a snapshot of revision, controls,
  source_skins, source_clips, body-control state/summary/rest positions,
  authored-groom counts/budget, cloth playback metadata and draw sources, and
  compares the staged vertex positions — all equal;
- the triangle fixture has no authored-groom sidecar, so its groom state is
  `None` throughout (the code does not read or mutate `groom` in the tier
  update). A groom-bearing real reference was not part of this bounded slice.

`portable_persona_lod_tiers_reduce_authored_groom_cost_and_restore_on_hero`
(round 52) builds a 16-root/16-curve valid PGBIND01/PGDRAW01 groom attached to a
temporary CharacterDocument (persisted at revision 1), loads it via
`PortablePersonaScene::load`, and asserts the budget/segment ladder above plus
Hero restoration. Test result: **28 passed, 0 failed, 1 ignored, 449 filtered**
(`cargo test -p foreplay-player --lib portable_persona`, rerun). The first full
run hit the pre-existing temp-dir collision in
`take_tests::portable_take_layers_channels_over_pinned_controls_and_keeps_clip_playing`
(`AlreadyExists`); that test passes isolated and the module rerun is green.
The ignored test is the authored Tina/Halloween take fixture test.

## CPU / headless fallback (explicit report)

- `PlayerRuntime::new` creates `WgpuRenderDevice::new_or_fallback()`. With no
  probe-able hardware adapter this returns an empty hardware-less device;
  `adapter_summary()` reports `Foreplay Deterministic Software Fallback Bridge`
  and `is_hardware_accelerated()` is false.
- In that state `UnifiedSceneRenderer::render_frame` takes the
  `render_unified_software_fallback` branch. It returns a valid RGBA8/HDR/depth
  frame filled with the scene clear color (depth 1.0) and telemetry
  `backend = "SoftwareFallback"`, `used_hardware_gpu = false`; `draw_calls` /
  `triangles` are counted from the visible list but the Persona triangles are
  **not rasterized**. This is an explicit CPU fallback, not image parity for
  Persona/portable characters. A CPU-only visual screenshot must not be used
  as evidence for a Persona LOD gap.
- `PlayerRuntime::run_headless_ticks` only runs `step_frame` simulation ticks
  (no rendering); `foreplay-player --headless --ticks N` and
  `--run-fscn-headless path [ticks]` use that path. The LOD tier defaults to
  HeroLod0 there because no camera view is supplied.
- No software rasterizer renders portable Persona geometry in the Player.

## Residual / what would still block G7-2

- No authored alternate LOD draw sets or impostor proxy; tier changes are state
  only (no cost drop and no visual difference to measure).
- No groom LOD budget selection; groom state preservation is verified only for
  the absent-groom fixture.
- No evidence for skin/groom material changes across tiers beyond unchanged
  loaded state; no screenshot parity at a real GPU.
- G7-2 is therefore still a partial, not a pass.
