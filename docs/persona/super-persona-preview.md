# Super Persona → MHR body-control preview (Studio)

**Status: verified narrow slice.** The Studio's revisioned Super Persona body
controls now drive real, visible geometry on the owned MHR Full Body Starter.
This closes the "controls are persisted/revisioned but affect no preview" gap
for one base (the MHR starter) and one evaluation path
(`foreplay_persona::body_controls::evaluate_body_controls`). It is **not**
character-document, LOD, or real-time parity; see [Residual gaps](#residual-gaps).

## What is visible now

Studio → **Body** → **Super Persona project** → **MHR body preview (derived,
never saved)** (below the Super Persona undo/redo row):

1. A local path field plus **Load MHR base + preview**, **Find local MHR
   starter**, **Render MHR preview**, and **Clear preview** buttons.
2. A derived summary for the current revision:
   `19,455 verts / 36,874 tris · moved · % · max Δ mm · overrides`.
3. A headless-rendered 768×768 image of the **deformed MHR geometry** (the
   full 19,455-vertex / 36,874-triangle body, Persona character shading),
   displayed at 384 pt in the panel.
4. Evaluation follows **every committed apply / undo / redo / reset / symmetry
   change** (the session re-evaluates on the new revision). Once an image has
   been rendered, these commits also re-render it, so the visible geometry
   follows the revision ledger. Reopening a project keeps the selected base
   and re-evaluates the newly opened project.
5. A base-load / evaluation error (bad path, wrong GLB shape) is shown in the
   panel and never mutates the project.
6. A **Skin look (procedural albedo + normal + SRMF, 512 px tile)** checkbox.
   When on, the same deformed geometry is rendered with deterministic
   `foreplay-persona::skin_synthesis` maps (albedo, normal, SRMF) sampled via
   the MHR `TEXCOORD_0` UVs; when off, the round-5 untextured clay look is the
   fallback. Toggling re-renders. The checkbox is disabled when the loaded
   base has no UVs.
7. A **Humanoit macro preview (official MHR v1.2.2 static NPZ)** checkbox
   (round 24). When on, the derived frame evaluates the project's persisted
   29-control `humanoit_macro` state through `MhrStaticModel`, maps the
   official 18,439 LOD1 vertices into the 19,455 Studio GLB order and renders
   through the same clay/skin renderer. It loads the local official NPZ files
   from `FOREPLAY_MHR_RIG_NPZ` / `FOREPLAY_MHR_LOD1_NPZ`; with either unset it
   leaves the body-controls preview active and shows the env hints (no project
   change). The checkbox is enabled only when the project carries a
   `humanoit_macro` snapshot.
8. A **DnaV28Character preview — MC Tina DNA 2.8 (opt-in)** checkbox (round
   35), below the MHR body preview. Default off, so the body-controls/macro
   previews above are unchanged. When on it loads the official MC Tina face
   DNA 2.8 fixture (or `FOREPLAY_MC_TINA_FACE_DNA`), calls the owned
   `DnaV28Character` `evaluate` + `skin` (neutral raw=0, LOD0) and renders
   Clay at the same 768×768 preview size; it shows the source path and a
   summary (9 meshes · 33,845 DNA positions · layout verts/tris · joint
   outputs/PSD · moved/max mm). See
   [research/g3-3-dna-v28-preview-consumer.md](research/g3-3-dna-v28-preview-consumer.md).

The base GLB is read-only and the preview is **editor memory only**: it is not
in `SuperPersonaProject`, not in the project JSON, does not bump the revision,
does not make `dirty` true, and is not written into the revision ledger.

## Exact paths

| Thing | Path |
| --- | --- |
| Base GLB (Apache-2.0 MHR v1.2.2 starter) | `/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb` · 9,157,360 bytes · SHA-256 `e20b0c2301121889e4773b84468a8ecc8b8d718636a78e0e65c6295c1aab8708` |
| Base geometry | 1 mesh (`mesh`), 1 triangle primitive, 19,455 POSITION vertices, 110,622 indices → 36,874 triangles; rest pose raw POSITION accessor |
| Shared runtime base (MPL-2.0) | `crates/foreplay-persona/src/body_controls_base.rs` — `BodyControlBaseMesh` (`load` / `from_glb_bytes` / `evaluate`) also consumed by `foreplay-player/src/portable_persona/glb.rs` (`find_documented_mhr_starter`) |
| Preview module | `crates/foreplay-editor/src/super_persona_preview.rs` |
| Session integration | `crates/foreplay-editor/src/super_persona_session.rs` (`load_preview_base`, `set_preview_base`, `refresh_preview`, `preview`, `preview_base`, `preview_error`, `clear_preview`) |
| Studio integration | `crates/foreplay-editor/src/persona_studio.rs` (`super_persona_base_input`, `load_super_persona_preview_base`, `render_super_persona_preview`, `draw_super_persona_mhr_preview`) |
| Headless example | `crates/foreplay-editor/examples/super_persona_preview.rs` |
| Ignored evidence artifacts | `port_mounts/persona-super-persona-preview/` (see below) |

`super_persona_preview::locate_local_mhr_starter()` also accepts the
`FOREPLAY_PERSONA_MHR_STARTER` environment override and otherwise looks for the
workspace-adjacent checkout
`../../../../persona/Persona-Native-Starter/MHR Full Body Starter.glb` relative
to the editor crate. The Studio path field is always explicit.

### Data path

```
SuperPersonaProgram.body_controls()          (authored, revisioned state)
        │  cloned, read-only
        ▼
BodyControlState  ──evaluate_body_controls(BodyControlBase, &state)──►  BodyControlEvaluation
        │                                                                  vertices / measurements / moved_vertices / max_displacement_m
        ▼
MhrPreviewBase (thin newtype over the shared MPL BodyControlBaseMesh)
        │  BodyControlBaseMesh::evaluate(&state) → evaluate_body_controls(BodyControlBase, &state)
        │
        ▼
SuperPersonaPreview { revision, vertices, moved_vertices, max_displacement_m,
                      bounds_min, bounds_max, override_count, symmetry, ... }
        ├─► render_preview_rgba / _look → WgpuRenderDevice::render_persona_mesh_offscreen_rgba → Studio egui texture / PNG
        │      Clay: no maps.  Skin: skin_preview_textures(size) → PersonaMeshInput albedo/normal/srmf
        └─► write_preview_obj     → evaluated triangle mesh (v/f) for external tools
```

`MhrPreviewBase` is a thin Studio wrapper over the shared MPL-2.0
`foreplay_persona::body_controls_base::BodyControlBaseMesh` — the same type
the Player uses. `MhrPreviewBase::load` / `from_glb_bytes` delegate to
`BodyControlBaseMesh::{load, from_glb_bytes}` (canonicalisation, `.glb`
extension, 64 MiB read cap, bounds-checked accessors,
`MAX_BODY_BASE_VERTICES = 500,000`, `MAX_BODY_BASE_INDICES = 1,500,000`) and
`evaluate_preview` calls the shared `BodyControlBaseMesh::evaluate`, which is
the canonical `evaluate_body_controls` call Player makes. The editor no
longer carries its own GLB reader or evaluator; it only adds Studio
presentation data (derived frame, bounds, UV bbox, render and skin path) and
re-exports the shared constants/locator. GPL boundary: the shared base lives
in the MPL-2.0 `foreplay-persona` crate and the GPL editor depends on it; no
GPL crate is added to the runtime dependency graph.

Only a single-mesh, single-triangle-primitive GLB is accepted by the shared
strict constructor (the starter shape); Player's multi-primitive path uses
`find_documented_mhr_starter` (for example Studio Shorts), which is not part
of this Studio single-body preview slice. No API in this slice writes to the
base path, and the example writes only into an explicit output directory.

## Procedural skin look (round 6)

`MhrPreviewBase` now also reads the starter's `NORMAL` (19,455 unit VEC3) and
`TEXCOORD_0` (19,455 VEC2, all in `[0, 1]`; observed bounds
`[0.00293, 0.00293] .. [0.99675, 0.99669]`) accessors. Both are count-checked
against POSITION (a mismatch is rejected; a GLB without them still loads and
keeps the clay path). `MhrPreviewBase::normals()`, `uvs()`, `has_uvs()` and
`uv_bounds()` expose them.

The generated skin tile is deterministic and original:

- `skin_preview_textures(size)` (cached per process and size via `OnceLock` +
  `Mutex`; allowed `64..=1024`, default `SKIN_PREVIEW_TEXTURE_SIZE = 512`)
  synthesizes one square `PersonaSkinSurfaceSpec::new(size, size, [0.08,
  0.08], PersonaSkinRegion::Body, SKIN_PREVIEW_SEED = 0x5EED_5B0D_7A11_0001)`
  with `foreplay-persona::skin_synthesis`.
- **albedo** (`albedo_rgba`, sRGB RGBA8): `PersonaSkinSurface::albedo_with_swatch`
  with `PersonaSkinAlbedoSwatch::default()`, linear RGB encoded to sRGB bytes
  because the renderer uploads albedo as `Rgba8UnormSrgb`.
- **normal** (`normal_rgba`, linear RGBA8): `channels.normal_xyz` renormalised
  and packed as `0.5 + 0.5*n` (OpenGL/glTF tangent space, +Y up; B = z). The
  renderer already negates green for the top-left UV origin.
- **SRMF** (`srmf_rgba`, linear RGBA8): R = `specular`, G = `roughness`,
  B = `microcavity`, A = `flush` — the exact channel layout
  `PersonaMeshInput::srmf_rgba` / the Persona mesh shader documents.
- `SkinPreviewTextures` also carries the `PersonaSkinSurface` manifest digest
  (`surface_digest_sha256`), pore grid, seed and region for provenance.

`render_preview_rgba_look(base, preview, w, h, look, skin_texture_size)` takes
`PreviewLook::{Clay, Skin}`; `render_preview_skin_rgba` and
`render_preview_rgba_look(.., Skin, ..)` pass the three maps in
`PersonaMeshInput::{albedo_rgba, normal_rgba, srmf_rgba}` (no external
images). The skin path samples the generated tile with
`TEXCOORD_0 * SKIN_PREVIEW_UV_TILE_REPEAT` (`16.0`) through the renderer's
existing Repeat sampler. `render_preview_rgba` stays the byte-identical clay
path; a `Skin` request on a base without UVs returns an explicit error and
the clay look is the fallback. The Studio has a `super_persona_preview_skin`
flag + checkbox; the render stamp includes the look so switching look
invalidates the previous image. The headless example adds `--skin`,
`--skin-size <px>` and writes `skin-albedo.png`, `skin-normal.png`,
`skin-srmf.png` plus the skin metadata in `preview.json`.

## Shared evaluator alignment and source-of-truth flow (round 8)

### Studio and Player evaluate the identical canonical body geometry

`super_persona_preview::tests::studio_preview_and_player_evaluate_the_same_character_document_body_controls`
(real MHR starter; skips when absent):

- copies the starter GLB, `CharacterDocument::create`, then
  `CharacterDocument::publish_body_controls(&document, 0, state)` with
  `build.muscle_mass = 1.0` + `proportions.height = 4.0`;
- Studio side: `MhrPreviewBase::load(&Hero.glb).evaluate_preview(document.body_controls(), document.revision())`;
- Player side: an `IrScene` node with `persona_document = "Hero.persona.json"`
  and `persona_document_revision = document.revision()`, staged through
  `foreplay_player::portable_persona::PortablePersonaScene::load`;
- asserts `instance.body_controls == document.body_controls`,
  `instance.body_control_summary == PersonaBodyControlSummary { moved_vertices:
  studio.moved_vertices, max_displacement_m: studio.max_displacement_m }`, and
  `instance.body_control_rest_positions() == studio.vertices` element-for-element.

`PersonaInstance::body_control_rest_positions()` (new public accessor in
`foreplay-player`) returns exactly the Player `evaluate_body_controls` output
for the canonical body primitive, before staging normalization, morphs,
skinning or animation, so the test compares the same rest positions both paths
produce. The Studio frame also equals
`MhrPreviewBase::shared().evaluate(&document_state)`; `shared()` is the shared
`BodyControlBaseMesh`, `is_documented_mhr_starter()` with the canonical
POSITION/index digests. Both sides therefore go through one MPL-2.0 loader
(`BodyControlBaseMesh`) and one evaluator (`evaluate_body_controls`): no
divergent Studio copy remains.

### Source of truth after publish

- **Authored state:** `SuperPersonaProgram.body_controls` (append-only
  revision ledger). The Studio preview always evaluates this snapshot at
  `program.revision()`; it is derived editor state and never persisted.
- **Runtime state:** the pinned `CharacterDocument` snapshot
  (`CharacterDocument.body_controls`), read by Player through
  `CharacterDocument::read_scene_source_with_groom` and applied via the shared
  base (`find_documented_mhr_starter` +
  `evaluate_body_controls_with_attachment`). A scene pins its own
  `persona_document_revision`.
- **Bridge:** `SuperPersonaCommand::PublishBodyControlsToCharacterDocument`
  (`SuperPersonaSession::publish_body_controls_to_character_document`, Studio
  button **Publish body controls to CharacterDocument**) copies the program
  snapshot into the attached document via
  `CharacterDocument::with_revised_body_controls`; the program revision always
  advances, the document revision only when its content changed, and the
  program-level snapshot is unchanged by the publish.
- **After publish:** `program.body_controls == attached
  CharacterDocument.body_controls`. The Studio preview evaluates that same
  snapshot at the new program revision, and
  `SuperPersonaSession::preview_document_agreement()` returns
  `PreviewDocumentAgreement::Matches`.
- **After a later program-only `SetBodyControls`:** this is an unpublished
  draft. The preview follows the program (what the user is authoring) while
  the attached document still holds the previously published state → the
  agreement returns `PreviewDocumentAgreement::Differs`, and the Studio
  preview section shows “Draft differs from the attached
  CharacterDocument.body_controls — publish to sync the Player snapshot.”
  Publishing again returns to `Matches`.
- Before any publish, `preview_document_agreement()` reports `NoDocument`
  (no document attached) or `DocumentHasNoBodyControls` (document without
  `body_controls` — the Player legacy path).

Test:
`super_persona_session::tests::preview_source_matches_the_published_character_document_body_controls`
uses the real starter and an attached CharacterDocument: attach →
`DocumentHasNoBodyControls`; program body edit → still
`DocumentHasNoBodyControls` (document untouched); publish → `Matches`; the
preview equals evaluating the document snapshot through the shared base at
the reported revision and is geometry-identical to the draft; a second
program-only edit → `Differs` (preview moves, document keeps the old value);
publish → `Matches` again; save/reopen keeps both snapshots aligned.

## Humanoit macro preview (round 24)

**Report:** [research/mhr-static-macro-preview.md](research/mhr-static-macro-preview.md)
· [probe JSON](research/mhr-static-macro-preview-probe.json).

The same Studio preview can evaluate the persisted **29-control Humanoit
macro** state through the native, official MHR v1.2.2 static evaluator
(`foreplay_persona::mhr_static::MhrStaticModel`) and render it with the same
`PreviewLook::Clay` / `PreviewLook::Skin` renderer.

- Studio: **Humanoit macro preview (official MHR v1.2.2 static NPZ)** checkbox
  below the skin checkbox. On enable it loads the local NPZ files from
  `FOREPLAY_MHR_RIG_NPZ` / `FOREPLAY_MHR_LOD1_NPZ`; if either is unset the
  status line says what to set and the body-controls preview stays active.
  With the model loaded the summary is a macro frame and the 768×768 render
  uses the macro geometry; every committed macro/apply/undo/redo/reset/clear
  re-evaluates the derived frame.
- Session: `preview_geometry_source()`, `set_preview_geometry_source(...)`,
  `load_mhr_static_model(rig, lod1)`, `load_mhr_static_model_from_env()`,
  `mhr_static_model()`, `macro_preview()`. The source is editor memory only.
  The default remains `PreviewGeometrySource::BodyControls` (round-5 path
  unchanged).
- Example: `--humanoit-macro` plus optional `--rig` / `--lod1` (falling back
  to the env paths) and `--set-humanoit-macro '<json>'` (canonical
  `SetHumanoitMacro` command).
- The macro state is independent of `body_controls` and the two are never
  combined. While the macro source is active `session.preview()` is `None`
  and `session.macro_preview()` is `Some`; the body-controls preview is
  unchanged whenever the default source is active.

### The GLB-order mapping (important correction)

`MhrStaticModel` evaluates the official **18,439-vertex LOD1** order, and
`expand_vertices_to_uv_split` expands to the official **19,455-vertex TEXCOORD
order** derived from `texcoord_faces`. **That is not the local
`MHR Full Body Starter.glb` POSITION order.** Verified in the round-24 probe:
the GLB `TEXCOORD_0` multiset equals the NPZ texcoord set exactly (19,455
unique pairs) but the index order differs (GLB vertex 0 `0.410656, 0.250982`
vs NPZ vertex 0 `0.416434, 0.193558`), and `texcoord_faces` is not the GLB
index buffer. Rendering `expand_vertices_to_uv_split` against `MhrPreviewBase`
UVs/indices would therefore be the wrong mesh (garbage triangles/UVs).

`map_mhr_static_to_glb_order(base, model)` derives the missing map from rest
positions with the round-13 probe algorithm: zero identity / zero model
parameters → 18,439 LOD1 rest vertices; quantise both to 1e-5 m and hash-match,
using the 26 neighbouring quantisation cells for rounding-boundary vertices
(full nearest scan as a last resort). It then validates, failing closed on:

- max rest-position error ≤ 1e-4 m (actual **8.57e-7 m** in the capture, 580
  neighbour fallbacks);
- all 18,439 LOD1 vertices are covered;
- every mapped GLB triangle corner equals `MhrStaticModel::triangle_indices()`
  in order (36,874 triangles) — a mismatch is an error, never a rendered guess.

The derived map is `MhrStaticGlbOrderMap { glb_to_lod1: [u32; 19_455],
max_position_error_m, neighbor_fallback_vertices }`, owned by
`MhrStaticPreviewModel` (loaded `MhrStaticModel` + map for one base). This is
the same bijection the round-13 probe proved against the starter
POSITION/NORMAL/TEXCOORD_0 accessors.

### Data path

```
program.humanoit_macro()                 (persisted HumanoitMacroState, 29 controls)
   │  mhr_mapping() → identity[45], model_parameters[204]
   ▼
MhrStaticModel::evaluate_mapping         → 18,439 LOD1 vertices (metres)
   │  glb_to_lod1 map (rest-position-derived, triangle-validated) applied to both
   ▼
19,455 Studio-GLB-order vertices == CharacterDocument::evaluate_humanoit_macro(...)
   │  recompute_normals + base.indices() / base.uvs()
   ▼
existing PreviewLook::Clay / PreviewLook::Skin renderer → RGBA8 PNG
```

`evaluate_humanoit_macro_preview(base, model, state, revision)` returns
`SuperPersonaMacroPreview` (`vertices: Vec<Vec3>` ready in the 19,455 Studio GLB
order, bounds, `moved_vertices` / `max_displacement_m` vs the starter rest,
`override_count`, `lod1_vertex_count = 18_439`, `uv_split_extra_vertices =
1_016`, `mapping_max_error_m`). The frame is never persisted. `render_macro_
preview_rgba_look` and `write_macro_preview_obj` reuse the shared
vertex-level renderer/OBJ helper with `PreviewLook::{Clay, Skin}`.

### Reproduce (macro)

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
cargo run -p foreplay-editor --example super_persona_preview -- \
  port_mounts/persona-super-persona-preview/macro/project \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  port_mounts/persona-super-persona-preview/macro/clay \
  --set-humanoit-macro '{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50,"muscle":30,"shoulders":-20,"hips":15,"legLength":20}}' \
  --humanoit-macro --size 768

# read-only (same project/revision), skin look:
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
cargo run -p foreplay-editor --example super_persona_preview -- \
  port_mounts/persona-super-persona-preview/macro/project \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  port_mounts/persona-super-persona-preview/macro/skin --humanoit-macro --skin
```

Without the env paths the example fails with the two variable names; tests
**skip with a message**. Studio's checkbox reports the missing env vars and
keeps the body-controls preview. No NPZ bytes are committed anywhere.

### Captured macro evidence (`port_mounts/.../macro/`, git-ignored)

Run: project revision 1, macro
`{frame:50, muscle:30, shoulders:-20, hips:15, legLength:20}` (5 overrides),
MHR Full Body Starter, 768×768. `preview-neutral.png` is the
`HumanoitMacroState::default()` evaluation (`moved 19,447 / max 3.278 mm`).
`moved_vertices = 19,455` (100.0%) vs starter rest, `max_displacement_m =
0.024222713` (24.223 mm), bounds `(-0.6584957, -0.023303857, -0.13277741) ..
(0.65849584, 1.728099, 0.25757813)` m, `mapping_max_error_m = 8.5665476e-7`,
580 neighbour fallbacks. Project JSON SHA-256
`7e52c347ba91a8b6b6b395bb7d9fa29ce1ce66fd29a4942b68d6c043c4b2ab42` (1,985 B;
`humanoit_macro.values` = the five overrides, `body_controls` absent);
`preview.obj` is byte-identical clay/skin (geometry-only), 1,359,250 B,
19,455 `v` / 36,874 `f` lines.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `clay/preview.png` (macro, clay) | 218,913 | `94dc4af55ed701cbfcb0a87d57bc20e869dcec916c59f49f106da5ca4286d3b3` |
| `clay/preview-neutral.png` (default macro, clay) | 220,613 | `7149fd5a778306b904e7e35c156b3a42da6c091da33710758f746bd0306d6a3b` |
| `clay/preview.obj` | 1,359,250 | `52a72fa37a070060f55aa4ec6068400b462367ddba9d4f4ad3c858c31dc427a3` |
| `clay/preview.json` | 2,273 | `8ccd2bd102af12b1d25fe5964190f5d7914d3af31fc565d8e36089c00b12cf47` |
| `skin/preview.png` (macro, skin) | 211,388 | `beeed6c7e926b0e259ecbc20a40a088444e6a8196cc589662ad45c8a7c2ad0ef` |
| `skin/preview-neutral.png` (default macro, skin) | 213,027 | `b324cb7cf2da35adeaeb03a728d340c60e31763e86086c8a8a9b60095722ddd7` |
| `skin/preview.obj` | 1,359,250 | `52a72fa37a070060f55aa4ec6068400b462367ddba9d4f4ad3c858c31dc427a3` |
| `skin/preview.json` | 3,267 | `fa744427b1c314498cb97013d5d421ebe09c51f104a0d3bae617109200dc481e` |
| `skin/skin-albedo.png` | 147,691 | `fe8d4c4e71c724ba4291ccb5f860c033e6cf9aa943d3b1b6f6d73d01072676d6` |
| `skin/skin-normal.png` | 231,764 | `836b10ecf0e865aaa61ad824d874245bd0556b713fcdb2718b7889ae64d951a8` |
| `skin/skin-srmf.png` | 320,716 | `3ae20bcece8c8da6e7e86176a7d29aa95a76acf9fe3071519523962e5bca0b7e` |

`clay/preview.json`: `changed_pixels_vs_neutral = 82,734` of 589,824;
`skin/preview.json`: 82,186; skin vs clay macro captures differ in 83,784
pixels (same geometry). The skin tile hashes/seed/pore grid are byte-identical
to round 6 (the look is independent of geometry source). Actual PNG readback
was verified in the test by decoding the written PNG and comparing every RGBA
byte to the render (`image` crate decode, 384×384 capture).

## Reproduce

Create (or reuse) a saved Super Persona project, commit one canonical body
control, and render the artifacts headlessly:

```sh
cd /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine
cargo run -p foreplay-editor --example super_persona_preview -- \
  port_mounts/persona-super-persona-preview/project \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  port_mounts/persona-super-persona-preview \
  --set build.muscle_mass=1.0
```

The example creates the project when the path is missing, commits `--set`
through `SuperPersonaSession::apply_body_control` → `SuperPersonaProgram::apply`
(canonical `SetBodyControls`, one new revision), loads the MHR GLB read-only,
evaluates, and writes `preview.png`, `preview-neutral.png`, `preview.obj` and
`preview.json` into the output directory. Without `--set` it only reads the
project (re-running the command above left the project JSON byte-identical and
revision 1). `--size <px>` changes the render size (default 768).

Add `--skin` for the procedural skin look (same project, same revision):

```sh
cargo run -p foreplay-editor --example super_persona_preview -- \
  port_mounts/persona-super-persona-preview/project \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  port_mounts/persona-super-persona-preview/skin \
  --skin
```

Studio: open the same project in the Studio Body tab, paste the GLB path in
the **MHR body preview** field, click **Load MHR base + preview** (or **Find
local MHR starter** first), then drag body-control sliders or use the Super
Persona undo/redo buttons — the summary and image follow each committed
revision. Tick **Skin look (procedural albedo + normal + SRMF, 512 px tile)**
for the textured render, untick it for clay.

### Captured evidence (`port_mounts/` is git-ignored)

Run: project revision 1, `build.muscle_mass = 1.0`, 768×768, MHR Full Body
Starter (SHA-256 `e20b0c23…`). Project JSON SHA-256
`b81465f3630324994d7d3e675c109927b9cd8e6fbabea8c3ba164250626d4ffd`.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `preview.png` (deformed) | 227,009 | `2f927e3a767fae36d40c9f0db25c52b325c6f187cf6acf461143c2c1ad3ce9ce` |
| `preview-neutral.png` (default state) | 221,077 | `01f612ca1ef31643b07af3048e36c6e6f1471aaa78a35bdc093fb49b3c47a61e` |
| `preview.obj` | 1,361,718 | `da79ca1752f9bd02ac1bc3526763b83a1b982f92aeca38974868ac3ffbd0e1f6` |
| `preview.json` | 1,367 | `12bdfe26dc87b63a1f33832acca408ee98574f2d3d59cb62502db5806f7e0a14` |

Measured on that run: `moved_vertices = 19,455` (100.0%),
`max_displacement_m = 0.026885187` (26.885 mm), `override_count = 1`,
bounds `[-0.6725732, -0.0005858335, -0.14722207] .. [0.6725732, 1.7262287,
0.25613192]` m, and **92,314 of 589,824 pixels** differ from the neutral
render. `preview.obj` has 19,455 `v` lines and 36,874 `f` lines. The values
match the probe expectations (`build.muscle_mass = 1.0`: all vertices moved,
max ≈ 26.885 mm; [body-controls-probe](body-controls-mhr-starter-probe.json)).

### Captured skin-look evidence (round 6, `port_mounts/.../skin/`)

Same revision-1 project (`build.muscle_mass = 1.0`), `--skin`, 768×768 render,
512 px generated tile. The read-only `--skin` run left the project JSON at
SHA-256 `b81465f3…` / revision 1.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `preview.png` (deformed, skin look) | 219,779 | `52865db3ad2e6ba8e6d7621e95aca205900b4f44fb9c6018bcea17cc9ab674c4` |
| `preview-neutral.png` (default state, skin look) | 213,650 | `20e9899b6ea703743ef549432755152ac6be1abafb12feb201b3b810c84002d1` |
| `preview.obj` | 1,361,718 | `da79ca1752f9bd02ac1bc3526763b83a1b982f92aeca38974868ac3ffbd0e1f6` (same as clay) |
| `preview.json` | 2,603 | `3b36e33bd0eb4ea6437184fceefdec19c96ded31be975093003501635af50ca9` |
| `skin-albedo.png` | 147,691 | `fe8d4c4e71c724ba4291ccb5f860c033e6cf9aa943d3b1b6f6d73d01072676d6` |
| `skin-normal.png` | 231,764 | `836b10ecf0e865aaa61ad824d874245bd0556b713fcdb2718b7889ae64d951a8` |
| `skin-srmf.png` | 320,716 | `3ae20bcece8c8da6e7e86176a7d29aa95a76acf9fe3071519523962e5bca0b7e` |

Tile provenance from `preview.json`: 512×512, `PersonaSkinRegion::Body`, seed
6840223522486288385 (`0x5EED_5B0D_7A11_0001`), pore grid 36×36, manifest
digest `70aa3dac7a22df3e7ca515864575722265a056f863eec346cc9f742a50f0f541`;
`changed_pixels_vs_neutral = 91,418`. Compared with the clay capture above
(same geometry/camera), **92,334 of 589,824 pixels differ**; the body reads as
a darker skin-tinted surface rather than the light peach clay. `preview.obj`
is byte-identical to clay (the look changes textures only, not evaluated
geometry). Both preview tests and Studio tests were re-run after the recent
renderer mip-filter change and stayed green.

## Tests

```sh
cargo test -p foreplay-editor --lib super_persona_preview -- --nocapture
cargo test -p foreplay-editor --lib super_persona_session -- --nocapture
cargo test -p foreplay-editor --lib persona_studio::tests -- --nocapture
```

New tests (all use the real MHR starter when it is available and **skip with
a message** when the local Apache-2.0 asset is absent):

- `super_persona_preview::tests::synthetic_glb_parses_positions_and_triangles`
  — synthetic GLB → `MhrPreviewBase`, neutral == base exactly, real
  `ProportionHeight` control produces moved vertices.
- `super_persona_preview::tests::synthetic_glb_reads_normal_and_texcoord_accessors`
  — NORMAL/TEXCOORD_0 parsed and count-checked, UV bounds; a base without UVs
  rejects `PreviewLook::Skin` with a clear error (clay fallback), and
  mismatched NORMAL/TEXCOORD counts are rejected.
- `super_persona_preview::tests::skin_textures_are_deterministic_non_empty_and_match_the_renderer_layout`
  — 128 px tile: four-channel lengths, non-empty albedo/SRMF variance, alpha
  255, front-facing normal z, digest/seed/region/pore grid, cached determinism
  (same `Arc` + equal maps), size outside `64..=1024` rejected.
- `super_persona_preview::tests::glb_reader_rejects_malformed_or_unsupported_inputs_without_panicking`
  — bad magic/version/truncation/out-of-range indices/second primitive.
- `super_persona_preview::tests::mhr_base_load_is_read_only_and_validates_the_path`
  — canonical path, bytes unchanged after load, non-`.glb`/directory/missing
  rejected.
- `super_persona_preview::tests::real_mhr_starter_evaluates_project_body_controls_into_real_geometry`
  — 19,455 verts / 36,874 tris / 110,622 indices; NORMAL/TEXCOORD_0 at 19,455
  with unit normals and UV bounds in `[0,1]`; neutral exact; muscle-mass 1.0
  displacement (26.885 mm); linked vs independent breast projection (190/0
  side check, `-X` is anatomical left).
- `super_persona_preview::tests::real_mhr_preview_renders_headless_and_deformation_changes_pixels`
  — real wgpu RGBA8 clay render; neutral vs deformed differs in > 100 pixels;
  PNG write and OBJ vertex/triangle counts.
- `super_persona_preview::tests::real_mhr_skin_look_renders_textured_deformed_preview_distinct_from_clay`
  — real `PreviewLook::Skin` render (256 px synthesized tile) differs from
  clay in > 500 pixels; explicit Clay is byte-identical to the round-5 entry
  point; preview revision/displacement unchanged.
- `super_persona_preview::tests::studio_preview_and_player_evaluate_the_same_character_document_body_controls`
  — the round-8 alignment test above (Studio preview vertices == Player
  `body_control_rest_positions()`; summary, shared evaluator and digests).
- `super_persona_session::tests::preview_evaluates_the_current_body_controls_without_touching_the_revision_ledger`
  — open → load base → preview; revision/dirty/file bytes unchanged by the
  preview; apply→revision 1 preview follows; undo→revision 2 neutral; redo→
  revision 3; save/reopen has no preview in project JSON and re-derives the
  same delta.
- `super_persona_session::tests::invalid_preview_base_is_rejected_and_keeps_the_program_untouched`
- `super_persona_session::tests::preview_source_matches_the_published_character_document_body_controls`
  — the round-8 source-of-truth test above (`DocumentHasNoBodyControls` →
  publish → `Matches` → draft → `Differs` → publish → `Matches`, plus
  save/reopen).
- `persona_studio::tests::studio_mhr_preview_follows_apply_undo_redo_and_renders_headless`
  — panel-level: load base, apply, undo, redo, headless Body-tab draw uploads
  the staged 768×768 RGBA into an egui texture; enable the skin look → render
  → stamp records `skin = true`; toggle back to clay; project JSON has no
  preview.

Round-24 (Humanoit macro preview) additions — all skip with a message when
the MHR starter GLB or the two NPZ env paths are absent:

- `super_persona_preview::tests::humanoit_macro_preview_maps_lod1_into_glb_order_and_renders`
  — with the official NPZ: map covers 18,439 LOD1 vertices (max rest error
  < 1e-5 m); official UV-split source map has 1,003 duplicated sources, 1,016
  seam copies, max 4; a 2-override macro yields 19,455 vertices/36,874 tris;
  every Studio-order vertex equals the official evaluation at its mapped LOD1
  source, both via `MhrStaticModel::evaluate_mapping` and
  `CharacterDocument::evaluate_humanoit_macro`; clay + skin wgpu renders
  non-empty and differ (>500 px); written PNG decodes byte-for-byte to the
  rendered RGBA; OBJ has 19,455 `v` / 36,874 `f` lines.
- `super_persona_session::tests::humanoit_macro_preview_source_follows_macro_state_revisions`
  — macro source without a macro state is an error; set JSON → rev1 preview;
  load static model from env; rev2 edit changes geometry; undo/redo/reset
  follow; no preview fields in project JSON; clear reports and switching back
  restores the body-controls frame.
- `persona_studio::tests::studio_humanoit_macro_preview_renders_and_follows_the_committed_revision`
  — panel-level: macro source stamps `PreviewGeometrySource::HumanoitMacro`
  and 768×768 RGBA; skin toggle stamps skin; a body-controls commit bumps
  revision 2 while macro geometry is unchanged; headless Body-tab draw; switch
  back to body controls; no `macro_preview` persisted.

Round-24 runs here: with
`FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz`
`cargo test -p foreplay-editor --lib super_persona` → **33 passed** (7.70 s);
with both variables unset the same 33 pass and the 3 new tests print their
skip messages. Round-8 runs here (shared-base dedup + alignment +
source-of-truth tests): `--lib super_persona_preview` → 9 passed; `--lib
persona_studio::tests` → 12 passed; `--lib super_persona_session` → 10 passed;
Player `--lib body_controls` → 7 passed; render `--lib persona` → 35 passed.

## Residual gaps

- **Humanoit macro preview (round 24) is a rest-pose static-evaluation
  slice, not a full MHR runtime:** it evaluates the persisted
  `program.humanoit_macro` state (the 29-control macro path → identity-45 +
  skeleton-68) through `MhrStaticModel::evaluate_mapping`; pose parameters
  stay zero (no pose correctives — the official 664 MB blend-shape tensor is
  not read), no skinning/animation, no expression, no height rescale (the
  `height` control is documented inactive for the MHR parameter mapping). It
  does not combine with `body_controls`, does not check/publish against a
  `CharacterDocument`, and reports no document agreement line. The official
  NPZ files are caller-local (never shipped); the Studio loads them on demand
  from the env variables and the cache/map lives only in panel memory (a new
  base or `clear_preview()` drops the loaded model).
- **Macro vertex order:** the official NPZ UV-split (texcoord) order is not
  the starter GLB order; the round-24 GLB→LOD1 map is derived from rest
  positions, so it depends on the exact starter GLB (re-validate for any other
  base; the topology check rejects a mismatch). Only that one base is covered.

- **LOD:** one hero surface only. No LOD chain, no importer LOD selection, no
  streaming or GPU budget decision; `render_persona_mesh_offscreen_rgba` is
  called at the default `HeroLod0` dispatch.
- **Real-time:** evaluation is synchronous CPU (`evaluate_body_controls`) on
  each committed edit, and the image is re-rendered synchronously offscreen
  when it was already visible. No GPU skinning, no per-frame deformation, no
  rubber-banding while dragging before commit, no interactive orbit/zoom
  (fixed renderer camera 18°/4°), no debounce. The preview follows committed
  revisions, not uncommitted slider motion.
- **Character document:** the Studio preview evaluates
  `program.body_controls` (the authored snapshot); it does not read
  `CharacterDocument.body_controls` directly. After
  `PublishBodyControlsToCharacterDocument` they are equal and
  `preview_document_agreement()` reports `Matches` (the alignment test above
  verifies exact Studio↔Player vertices); an unpublished edit reports
  `Differs`. This is separate from the round-6
  [CharacterDocument body-control contract](character-document-body-controls.md):
  `CharacterDocument.body_controls` exists and Player consumes it for the
  canonical MHR starter (`foreplay-player/src/portable_persona/glb.rs`). The
  Studio preview adds no glTF / CharacterDocument export or publish path
  beyond the existing program command, and its derived frame is never saved.
- **Mesh/material fidelity:** rest-pose raw POSITION/NORMAL/TEXCOORD_0
  accessors of the first primitive only — node transforms, skin weights,
  animation clips, MHR's 117 morph targets, source materials and source
  textures are ignored. Shading uses recomputed area-weighted normals and
  either the Persona clay path (untextured, default) or the procedural
  skin-synthesis tile described below; it is not the authored source look and
  not a look-dev or groom/garment preview. There is no `Studio Shorts` /
  multi-primitive support.
- **Skin look is a procedural tile over the MHR UV atlas, not an authored UV
  atlas:** one square `PersonaSkinRegion::Body` tile (8 cm physical chart) is
  synthesized from hashes/analytic fields and repeated 16× across the
  starter's `TEXCOORD_0` atlas (`uv * 16`, renderer Repeat sampler). There
  are no per-chart authored regions, no per-region masks, no pore chart
  alignment to anatomy, no control over the UV mapping; tiling can show seams
  or stretching across the starter's UV islands. Albedo comes from
  `PersonaSkinAlbedoSwatch::default()` + melanin/flush/cavity masks, not
  measured skin colour or captured textures. Shading still applies
  `SkinComplexionParams::default()`.
- **No SSS (thickness/scatter) map:** SRMF packs only specular, roughness,
  microcavity and flush. The renderer's subsurface path uses its uniform
  scatter parameters; there is no per-texel thickness/SSS/transmission map,
  albedo lookup map, or mip chain. The skin tile is single-resolution
  (64..=1024, default 512) and synthesized/cached per process and size; the
  first request is synchronous CPU work (cached afterwards for the process);
  the Studio test exercises a 512² tile and the module test a 128 px tile.
- **Anthropometric reference:** `BodyMeasurements::default()` is used as the
  reference (the same assumption as `body_controls_probe`), not measurements
  taken from the mesh. `age.skin_elasticity` is dermal (no geometry).
- **Persistence:** the preview frame and selected base are not persisted in
  the project (the Studio keeps the base across a project reopen in panel
  memory only). Clearing the panel drops it.
- **Rendering availability:** the PNG path needs a wgpu adapter
  (`WgpuRenderDevice::new_or_fallback`); without one the Studio still shows
  the evaluated vertex/displacement summary and a render error, and the
  render test skips its pixel assertions. OBJ/JSON need no GPU.
- **Not parity:** this is a narrow end-to-end preview slice, not Super Persona
  release clearance or visual parity sign-off.
