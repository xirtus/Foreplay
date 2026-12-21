# G3-3 bounded production consumer — `DnaV28Character` preview (round 34)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [G3-rig-receipt.md](../gates/G3-rig-receipt.md) (round 33 G3-3 FAIL) ·
[mhpkg-dna-v28.md](../mhpkg-dna-v28.md) · [mhpkg-mc-tina.md](../mhpkg-mc-tina.md)

**Status: bounded production module wired, not a full G3-3 close.**
`crates/foreplay-editor/src/dna_v28_preview.rs` is a library module in the
Studio (`foreplay-editor`) that loads the official MC Tina DNA 2.8 face into
the owned `DnaV28Character`, calls its `evaluate` and `skin` paths, assembles a
render-ready LOD0 layout mesh and renders it through the existing Persona
offscreen wgpu path. It is not an example or a render-only fixture script.
The interactive Studio checkbox/Player main-runtime wiring is **not** added in
this round; `foreplay-player` still calls the legacy `PersonaRigSolver`. The
G3-3 clause should be re-audited, not assumed passed.

## Availability (actual)

| fixture | path | bytes | status |
| --- | --- | ---: | --- |
| MC Tina face DNA 2.8 | `port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna` | 11,046,526 | present (sha256 `a57db121…2fed` per [mhpkg-mc-tina.md](../mhpkg-mc-tina.md)) |
| MC Tina body DNA 2.8 | `port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna` | 4,563,067 | present (sha256 `b168d79b…17eb`) |
| MC Tina author DNA 2.5 | `port_mounts/persona-mc-tina-author-dna/head.dna`, `body.dna` | 55,034,085 / 4,590,097 | present (not a `DnaReader` stream either) |

`foreplay_editor::dna_v28_preview::locate_mc_tina_dna_fixture()` reads
`FOREPLAY_MC_TINA_FACE_DNA` / `FOREPLAY_MC_TINA_BODY_DNA` (when set and a
file) and otherwise falls back to the git-ignored workspace path above. When
neither exists, tests print a skip and the loader returns an error naming the
env variables and path — no panic. No fixture bytes are committed.

## What the module does

`evaluate_dna_v28_preview(&DnaV28Character, raw_controls, lod)`:

1. `character.evaluate(raw, lod)` — joint/PSD/RBF/animated-map outputs, counts.
2. `character.skin(raw, lod)` — skinned meshes (owned runtime `DnaV28Character`).
3. `character.skin(zero_raw, lod)` — movement baseline.
4. Assembles all LOD meshes into layout-vertex order in preview metres
   (`to_preview_meters`: -X mirror, ×0.01), UVs (V flipped), triangle index
   buffer (n-gon fan + normal-aligned global winding, as the DCC adapter).

`DnaV28PreviewFrame` reports: `lod`, `mesh_count`, `position_count`,
`layout_vertex_count`, `triangle_count`, `raw_control_count`,
`joint_output_count`, `nonzero_joint_outputs`, `psd_count`,
`nonzero_psd_values`, `moved_vertices` (vs zero-raw skin), `max_displacement_m`,
bounds, plus the `positions`/`uvs`/`indices` render arrays.

`render_dna_v28_preview_rgba(&frame, w, h)` sends those arrays through
`foreplay_render::WgpuRenderDevice::render_persona_mesh_offscreen_rgba`
(Clay look, recomputed area-weighted normals). No example code is involved.

`compare_dna_v28_character_to_direct(character, raw, lod)` re-runs the
pre-existing direct path (`DnaV28Evaluator::evaluate_lod` + `skin_dna_v28`) on
the same document and reports joint/vertex deltas. `legacy_output_metrics`
reports the `PersonaRigOutput` interop projection
(`DnaV28Character::evaluate_persona_output`): 808 PSD slots, one
`PersonaJointDelta9` per evaluation joint, zero blendshape weights.

## Measured (fixture-backed tests, all pass)

- face LOD0: **33,845** DNA positions, **9** meshes, 263 raw controls, 7,830
  joint outputs (870×9 at LOD0; same buffer length as the reference check);
  `jawOpen=1` moves vertices with a nonzero max displacement; zero-raw skin is
  the movement baseline (0 moved).
- body LOD0: **30,455** positions, 176 raw controls, 3,078 joint outputs
  (342×9).
- direct `DnaV28Evaluator`+`skin_dna_v28` path: max joint-output delta **0**,
  33,845 positions, max/mean position delta **0**, 0 differing positions.
- legacy `PersonaRigOutput` projection: `psd_values=808`, `joint_deltas=870`
  (face LOD0), `blendshape_weights=0`.
- wgpu clay render: RGBA8 frame produced from the `DnaV28Character` skin.

These assertions pass in the fixture-backed test run (4 passed).

## Legacy 263→808 comparison — exact blocker

A same-fixture legacy `PersonaRigSolver` comparison was attempted, but the
legacy decoder cannot read the MC Tina streams at all:

```
DnaReader::new(bytes).parse_full_layers()
  SKM_Face_DNA.dna                     -> Err(LayerOutOfBounds { index: 1,
        offset: 1684366958, end: 1684432495, stream_len: 11046526 })
  SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna -> Err(LayerOutOfBounds … )
  persona-mc-tina-author-dna/head.dna  -> Err(LayerOutOfBounds … )
  persona-mc-tina-author-dna/body.dna  -> Err(LayerOutOfBounds … )
```

The legacy `DnaReader`/`PersonaRigSolver` expects its older synthetic DNA
layer layout; the 2.8 (and the 2.5 creator-DCC) MC Tina streams are indexed
layer directories whose layer byte offsets trip `LayerOutOfBounds`. Therefore
no legacy 263→808 solver state can be built from either official MC Tina
fixture (nor is a legacy MC Tina `PersonaCookedPack` present), so a
same-character legacy-vs-v2.8 parity metric cannot be produced from these
files. What is measured instead is the direct v2.8 evaluator parity above and
the legacy-layout projection dimensions; the legacy path stays labelled and is
not silently substituted. This is a fixture/decode blocker, not an evaluation
failure.

## Tests

```sh
FOREPLAY_MC_TINA_FACE_DNA=port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna \
FOREPLAY_MC_TINA_BODY_DNA=port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna \
cargo test -p foreplay-editor --lib dna_v28_preview -- --nocapture
# 4 passed, 0 failed (235 filtered out)
```

Without the fixture the same 4 tests print a skip and pass (no panic).

Tests:
- `official_mc_tina_face_dna_v28_character_evaluate_skin_preview_metrics`
  — face LOD0 33,845 positions / 9 meshes / 7,830 joint outputs; zero-raw
  baseline has 0 moved; `jawOpen` moves skin with nonzero max displacement;
  bounds finite.
- `dna_v28_character_preview_matches_direct_evaluator_and_legacy_output_shape`
  — v2.8 direct path deltas are 0; legacy projection shape is 808 / 870 / 0;
  asserts legacy `DnaReader` rejects the face+body fixture (documents the
  blocker).
- `dna_v28_character_preview_renders_clay_rgba_from_the_owned_character`
  — wgpu render produces non-empty 384×384 RGBA (skips only the wgpu
  assertion if no adapter).
- `official_mc_tina_body_dna_v28_character_preview_metrics`
  — body LOD0 30,455 positions, 3,078 joint outputs, neutral 0 moved.

## Honest scope / limits

- This is the preview-module consumer path only; no interactive Studio
  checkbox/UI wiring and no Player/main-scene adoption this round. `G3-3`
  remains untriaged until an audit; no signed candidate is claimed.
- LOD0 only (`lod=0`), no LOD selection UI; Clay untextured render only (no
  authored materials/SRMF/SSS); no blend-shape channel data in these
  references (empty, as recorded), ML not evaluated.
- The zero-raw skin is the movement baseline (same neutral convention as the
  DCC target exporter); `moved_vertices` is a layout-vertex count.
- Module depends on the git-ignored fixture for tests; production code skips
  gracefully via `locate_mc_tina_dna_fixture()` and names the env vars.

---

## Round 35 — Studio UI opt-in path

The module is now reachable from the Studio Body tab:
**DnaV28Character preview — MC Tina DNA 2.8 (opt-in)** (below the MHR body
preview). Checkbox
`DnaV28Character evaluate/skin preview (official MC Tina DNA 2.8 · Clay)`.

- Default **false** (`super_persona_dna_v28_preview: bool`): the existing MHR
  body-controls / Humanoit-macro preview remains the untouched default. The
  DnaV28 state is editor memory only, never persisted.
- Enabling (`set_super_persona_dna_v28_preview(true)`, the checkbox's entry
  point) locates the official fixture via
  `locate_mc_tina_dna_fixture()` (env overrides `FOREPLAY_MC_TINA_FACE_DNA` /
  `FOREPLAY_MC_TINA_BODY_DNA` or the git-ignored repository path), loads
  `DnaV28Character`, calls `evaluate(neutral_raw, 0)` + `skin(neutral_raw, 0)`,
  checks the expected 9-mesh / 33,845-position face LOD0 shape, renders RGBA
  at the existing preview size (default 768×768) through
  `render_dna_v28_preview_rgba` (Clay, existing Persona offscreen wgpu path),
  and stores the `DnaV28PreviewFrame`.
- UI summary: LOD, meshes, DNA positions, layout vertices, triangles, raw
  controls, joint outputs (and nonzero), PSD count, moved vertices/fraction,
  max displacement (mm), plus the source label
  `DnaV28 source: <face DNA path> · official MC Tina face DNA 2.8 ·
  DnaV28Character::evaluate + skin (neutral raw=0, LOD0)`.
  The image is drawn in the preview section at 384 pt from the same RGBA.
- Missing fixture: enabling returns a named error (env variables + path) and
  the checkbox falls back to off; no project change, no panic.
- Unchecking clears the DnaV28 frame/rgba/texture and leaves the existing
  preview UI state as it was.

Headless test
`persona_studio::tests::studio_dna_v28_preview_is_opt_in_and_renders_via_checkbox_path`:
asserts default false/no frame, enables via the same setter the checkbox
calls, checks `frame.mesh_count == 9`, `position_count == 33_845`,
`layout_vertex_count == positions.len()`, 263 raw controls, 7,830 joint
outputs, the source path, and `rgba.len() == 768*768*4`; runs a headless
`egui::Context::run_ui` Body-tab draw (shapes non-empty, texture uploaded);
then disables and asserts all DnaV28 state cleared. Fixture-gated (skips with
message when absent).

Tests (own run, current tree, with fixture): `cargo test -p foreplay-editor
--lib dna_v28_preview` → **5 passed, 0 failed** (4 module + 1 Studio test
matched by the filter); `cargo test -p foreplay-editor --lib super_persona` →
**41 passed, 0 failed**. Uncommitted, not re-audited. Player/default-runtime
adoption is a separate round-35 change and not part of this Studio preview
claim; G3-3 remains pending re-audit.
