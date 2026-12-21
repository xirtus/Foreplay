# Persisted Humanoit macro → Studio wgpu preview (round 24)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [mhr-static-document-cli.md](mhr-static-document-cli.md) ·
[mhr-static-evaluator.md](mhr-static-evaluator.md) ·
[humanoit-macro-persistence.md](humanoit-macro-persistence.md)

**Status:** the Studio preview now evaluates the persisted 29-control
`humanoit_macro` state through `MhrStaticModel` and renders the resulting
geometry with the existing `PreviewLook::{Clay, Skin}` wgpu path. The Studio
checkbox, the session API and the `super_persona_preview` example's
`--humanoit-macro` mode all use the same path. Captured: 19,455 Studio-order
vertices, 36,874 triangles, 768×768 clay/skin PNGs, decoded-PNG readback equals
the rendered RGBA. No asset bytes committed; the official NPZ files remain
local (`/tmp`).

**Artifacts**

- preview module: [`crates/foreplay-editor/src/super_persona_preview.rs`](../../../crates/foreplay-editor/src/super_persona_preview.rs)
  (`SuperPersonaMacroPreview`, `MhrStaticPreviewModel`, `MhrStaticGlbOrderMap`,
  `map_mhr_static_to_glb_order`, `evaluate_humanoit_macro_preview`,
  `render_macro_preview_rgba_look`, `write_macro_preview_obj`)
- session: [`crates/foreplay-editor/src/super_persona_session.rs`](../../../crates/foreplay-editor/src/super_persona_session.rs)
  (`PreviewGeometrySource`, `load_mhr_static_model[_from_env]`,
  `set_preview_geometry_source`, `macro_preview`)
- Studio: [`crates/foreplay-editor/src/persona_studio.rs`](../../../crates/foreplay-editor/src/persona_studio.rs)
- example: [`crates/foreplay-editor/examples/super_persona_preview.rs`](../../../crates/foreplay-editor/examples/super_persona_preview.rs)
- detail: [super-persona-preview.md §Humanoit macro preview (round 24)](../super-persona-preview.md#humanoit-macro-preview-round-24)
- aggregate receipt: [mhr-static-macro-preview-probe.json](mhr-static-macro-preview-probe.json)

---

## 1. What was wired

```
program.humanoit_macro()            (persisted HumanoitMacroState, 29 controls)
  → mhr_mapping()                   (identity[45], model_parameters[204])
  → MhrStaticModel::evaluate_mapping  → 18,439 LOD1 vertices (rest pose, metres)
  → glb_to_lod1 map                  → 19,455 Studio GLB-order vertices
  → recompute_normals + base.indices()/base.uvs()
  → PreviewLook::Clay / PreviewLook::Skin → RGBA8 → PNG
```

* `evaluate_humanoit_macro_preview(base, model, state, revision)` is the
  one geometry path. Its vertices equal the result of
  `CharacterDocument::evaluate_humanoit_macro(&model)` at the mapped LOD1
  index for every Studio-order vertex (asserted in the test).
* `SuperPersonaSession::set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)`
  switches the derived preview; the default `BodyControls` source is
  unchanged. `load_mhr_static_model_from_env()` reads
  `FOREPLAY_MHR_RIG_NPZ` / `FOREPLAY_MHR_LOD1_NPZ`; when either is unset it
  returns `Ok(false)` (skip, no state change).
* Studio adds the checkbox **Humanoit macro preview (official MHR v1.2.2
  static NPZ)** (enabled only with a macro state). Example adds
  `--humanoit-macro`, `--rig`, `--lod1`, `--set-humanoit-macro '<json>'`.
* Derived only: the preview/macro model is editor memory (never in the project
  JSON), no revision bump, no `dirty`.

## 2. Key finding: official UV-split order ≠ starter GLB order

Round 22 documented `expand_vertices_to_uv_split` as "19,455 GLB/TEXCOORD
order". The round-24 probe found that this order is **not** the local
`MHR Full Body Starter.glb` POSITION/TEXCOORD_0 vertex order:

* GLB `TEXCOORD_0` multiset equals the NPZ texcoord set exactly (19,455 unique
  pairs) but the permutation differs (GLB vertex 0 = `0.410656, 0.250982`,
  NPZ vertex 0 = `0.416434, 0.193558`).
* `texcoord_faces` (36,874×3) is not the GLB index buffer; a direct
  UV-split expansion into `MhrPreviewBase` indices/UVs would be wrong.

Round 24 therefore derives the missing map from rest positions with the
round-13 probe algorithm and validates it fail-closed:

* zero identity / zero model parameters → 18,439 LOD1 rest vertices;
* quantise both sides to 1e-5 m, hash-match with 26-neighbour cell fallback
  (full nearest scan last);
* max rest error ≤ 1e-4 m (actual **8.5665476e-7 m**, 580 neighbor fallbacks);
* all 18,439 LOD1 vertices covered;
* every mapped GLB triangle corner equals `MhrStaticModel::triangle_indices()`
  in order across all 36,874 triangles.

The official UV-split map stats were also asserted: 19,455 sources → 18,439
distinct, 1,003 duplicated sources, 1,016 seam copies, max 4 copies/source
(source-map SHA-256 `6ee37b41…12461e2`, as in round 22).

## 3. Captured geometry and render

Project: revision 1, macro `{frame:50, muscle:30, shoulders:-20, hips:15,
legLength:20}` (5 overrides), `body_controls` absent. `preview-neutral.png` is
the `HumanoitMacroState::default()` evaluation.

| quantity | value |
| --- | ---: |
| Studio preview vertices | **19,455** |
| LOD1 vertices before mapping | 18,439 |
| triangles | **36,874** |
| moved vs starter rest | 19,455 (100.0%) |
| max displacement | 24.222713 mm |
| bounds min / max (m) | (-0.6584957, -0.023303857, -0.13277741) / (0.65849584, 1.728099, 0.25757813) |
| overrides | 5 |
| map max rest error | 8.5665476e-7 m |
| clay changed pixels vs default macro | 82,734 |
| skin changed pixels vs default macro | 82,186 |
| clay vs skin macro changed pixels | 83,784 |

Hashes (768×768 PNG, SHA-256):

| `clay/preview.png` | 218,913 | `94dc4af55ed701cbfcb0a87d57bc20e869dcec916c59f49f106da5ca4286d3b3` |
| `clay/preview-neutral.png` | 220,613 | `7149fd5a778306b904e7e35c156b3a42da6c091da33710758f746bd0306d6a3b` |
| `clay/preview.obj` | 1,359,250 | `52a72fa37a070060f55aa4ec6068400b462367ddba9d4f4ad3c858c31dc427a3` |
| `clay/preview.json` | 2,273 | `8ccd2bd102af12b1d25fe5964190f5d7914d3af31fc565d8e36089c00b12cf47` |
| `skin/preview.png` | 211,388 | `beeed6c7e926b0e259ecbc20a40a088444e6a8196cc589662ad45c8a7c2ad0ef` |
| `skin/preview-neutral.png` | 213,027 | `b324cb7cf2da35adeaeb03a728d340c60e31763e86086c8a8a9b60095722ddd7` |
| `skin/preview.obj` | 1,359,250 | `52a72fa37a070060f55aa4ec6068400b462367ddba9d4f4ad3c858c31dc427a3` |
| `skin/preview.json` | 3,267 | `fa744427b1c314498cb97013d5d421ebe09c51f104a0d3bae617109200dc481e` |
| `skin/skin-albedo.png` | 147,691 | `fe8d4c4e71c724ba4291ccb5f860c033e6cf9aa943d3b1b6f6d73d01072676d6` |
| `skin/skin-normal.png` | 231,764 | `836b10ecf0e865aaa61ad824d874245bd0556b713fcdb2718b7889ae64d951a8` |
| `skin/skin-srmf.png` | 320,716 | `3ae20bcece8c8da6e7e86176a7d29aa95a76acf9fe3071519523962e5bca0b7e` |
| `project/super-persona.project.json` | 1,985 | `7e52c347ba91a8b6b6b395bb7d9fa29ce1ce66fd29a4942b68d6c043c4b2ab42` |

Readback: the macro test renders clay and skin at 384×384 via the same
`render_macro_preview_rgba_look`, writes `preview.png`, then decodes it with
the `image` crate and asserts the decoded RGBA bytes equal the in-memory
render; the OBJ writer emits 19,455 `v` / 36,874 `f` lines.

## 4. Tests

```sh
cargo test -p foreplay-editor --lib super_persona_preview
cargo test -p foreplay-editor --lib super_persona_session
cargo test -p foreplay-editor --lib persona_studio::tests

FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
  cargo test -p foreplay-editor --lib super_persona
# 33 passed (with env); the same 33 pass with env unset — the 3 new tests skip
# with messages; the other macro UI test skips its wgpu assertion if no adapter.
```

New tests: `humanoit_macro_preview_maps_lod1_into_glb_order_and_renders`
(preview module), `humanoit_macro_preview_source_follows_macro_state_revisions`
(session), `studio_humanoit_macro_preview_renders_and_follows_the_committed_revision`
(Studio). See the preview doc for per-test assertions.

## 5. Reproduce

```sh
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
cargo run -p foreplay-editor --example super_persona_preview -- \
  port_mounts/persona-super-persona-preview/macro/project \
  "/Users/xmacbookm5/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
  port_mounts/persona-super-persona-preview/macro/clay \
  --set-humanoit-macro '{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50,"muscle":30,"shoulders":-20,"hips":15,"legLength":20}}' \
  --humanoit-macro --size 768
# read-only skin rerun (same revision):
... --humanoit-macro --skin --size 768
```

## 6. Honest limits

* Rest pose only: pose parameters left zero; no pose correctives (the 664 MB
  blend-shape tensor is not read), no skinning/animation/expression; the
  `height` macro is inactive in the MHR parameter mapping.
* Independent of `body_controls` (never combined); no CharacterDocument
  agreement line for the macro source yet (publish path exists separately).
* Official NPZ assets are local-only, loaded on demand from env paths (never
  committed). The derived GLB→LOD1 map is tied to this starter GLB and
  validated at load; a different base requires fresh validation.
* One base, one hero surface; no LOD/streaming/real-time; same renderer
  availability caveats as the body-controls preview.
