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

### What the tier currently does to rendering

Nothing yet beyond selection state: all four tiers are handed the same
authored single-resolution draws with the same groom and cloth playback. This
is by construction visually gap-free across a tier change (the geometry array
is identical), but it is also **not a real LOD reduction** and ImpostorLod3 has
no billboard/cull rule. A real G7-2 pass needs authored alternate LOD geometry,
groom LOD and an impostor proxy. This slice is the selection/preservation
foundation only.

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

The existing portable-persona tests all still pass (27 passed; the one ignored
test is the pre-existing authored Tina/Halloween take fixture test).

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
