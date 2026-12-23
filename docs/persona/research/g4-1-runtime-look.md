# G4-1 — typed runtime look document (round 37)

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [G4-look-receipt.md](../gates/G4-look-receipt.md) (round 36 G4-1
FAIL) · [mhpkg-look-import.md](../mhpkg-look-import.md) ·
[probe JSON](g4-1-runtime-look-probe.json)

**Status: standalone typed runtime look mapping added (partial G4-1; no G4
claim).** `crates/foreplay-persona/src/runtime_look.rs` turns the parsed
`MhpkgLookSpec` into a real typed layer/value/mask/texture-role document via
`MhpkgLookSpec::to_runtime_look()`. It is not an example and does not call the
legacy two-field `to_skin_complexion_params` shortcut. It is a data/document
layer only — the runtime shader/eye/teeth consumers and the G4-2 channel
contract are separate (not claimed here).

## Public API

- `MhpkgLookSpec::to_runtime_look() -> RuntimeLookDocument`
- `RuntimeLookDocument { schema, asset_name, layers, texture_roles,
  active_fields, inactive_fields, coverage, unavailable }`
- `RuntimeLookLayer { id, family, values: BTreeMap<String, RuntimeLookValue>,
  mask: Option<RuntimeLookMask>, texture_roles, source_fields }`
- `RuntimeLookValue::{Scalar(f32), Integer(i32), Bool(bool), Text(String),
  Color(RgbaColor)}`
- `RuntimeLookMask { kind, selector, source_path }`
- `RuntimeLookTextureRole { id, kind: RequestedResolution | ExplicitOverride,
  value, enabled, source_fields }`
- `RuntimeLookCoverage { authored_fields, active_fields, inactive_fields,
  layers, texture_roles }`; `family_field_counts()`, `layer(id)`,
  `is_active(path)`.
- `RuntimeLookUnavailable { group, reason }` for families with no authored
  source field.

## Exact MC Tina coverage (fixture-backed)

Fixture: `port_mounts/persona-mc-tina-look.json` (git-ignored, parse via
`MhpkgLookSpec::from_json_str`).

| measure | value |
| --- | ---: |
| serialized `MhpkgLookSpec` leaf fields (typed colors = one leaf) | **359** |
| active runtime fields | **158** |
| inactive/context fields (tracked, not runtime look layers) | **201** |
| layers | **26** |
| texture roles | **13** |

Per-family active fields (layers + authored mask fields):

| family | fields | layers |
| --- | ---: | ---: |
| skin | 9 | 1 (`skin.base`) |
| nails | 8 | 2 (`nails.fingernail`, `nails.toenail`) |
| freckles | 5 | 1 (`freckles`, incl. mask) |
| accents | 24 | 8 (one per region) |
| makeup | 21 | 4 (foundation, eyes, blush, lips) |
| eye iris | 30 | 2 (left/right) |
| eye pupil | 4 | 2 |
| eye cornea | 6 | 2 |
| eye sclera | 14 | 2 |
| eyelashes | 8 | 1 |
| teeth | 16 | 1 |
| **sum** | **145** | **26** |

145 layer fields + 13 texture-role fields = **158** active fields. 359 − 158 =
201 inactive/context fields (viewport, assembly, collection, texture-info
metadata, asset/schema/preview flags) that are tracked by path in
`inactive_fields` so the active report partitions every authored leaf exactly
once.

### Values (no clamping/defaulting)

`RuntimeLookValue` carries the authored values exactly, e.g.
`skin.base.values["roughness"] == Scalar(1.0)` (not clamped),
`nails.fingernail["fingernail_tint_color"] == Color(RgbaColor)` (typed),
`skin.base["bool"]` → `Bool`, texture indices → `Integer`, labels →
`Text`. f32 values are copied, not re-derived from `SkinComplexionParams`.
Out-of-range authored values would remain as authored.

### Masks

- `freckles.mask = "Type2"` → `RuntimeLookMask { kind: "freckle_mask",
  selector: "Type2", source_path: "skin_settings.freckles.mask" }`.
- 8 accent regions → `kind: "accent_region", selector: <region>`.
- eyes → `kind: "eye_side", selector: left|right`; iris layers get
  `kind: "iris_pattern", selector: "Iris006"` (source path to
  `eyes_settings.eye_left.iris.pattern`).
- makeup layers with `type` → `kind: "makeup_type", selector:
  "ThinLiner"` etc.; eyelashes → `kind: "eyelash_type", selector: "LongCurl"`.

### Texture roles (13 on MC Tina)

- 8 `RequestedResolution` roles: `face.albedo`, `face.normal`, `face.cavity`,
  `face.animated_maps`, `body.albedo`, `body.normal`, `body.cavity`,
  `body.masks` — all authored as `Res4k` on MC Tina.
- 5 `ExplicitOverride` roles from `texture_overrides`:
  `face.override.Basecolor` → `/Game/Tina/Tex/head/Head.Head`,
  `face.override.Normal` → `/Game/Tina/Tex/head/2.2`,
  `body.override.Body_Basecolor` → `/Game/Tina/Tex/Body/Body.Body`,
  `body.override.Chest_Normal` → `/Game/Tina/Tex/Body/2.2`,
  `body.override.Body_Underwear_Mask` → `/Engine/EngineResources/Black.Black`.
  `enable_texture_overrides=true` → enabled. (This is role naming/typing only,
  not the final 9-face/11-body resolver of G4-3.)

### Unavailable families (explicit, not invented)

| group | status | reason |
| --- | --- | --- |
| `tears` | **unavailable** | no authored tear / tearline field exists in `MhpkgLookSpec` or the MC Tina look JSON; only the authored eye layers exist |
| `wetness` | **unavailable** | no authored wetness field; `SkinComplexionParams::sweat_amount` default 0.0 has no source value here |

No layer, value, mask or texture role is fabricated for either. `dry`/absent
is recorded in `RuntimeLookDocument.unavailable` with the exact reason.

## Legacy shortcut

`MhpkgLookSpec::to_skin_complexion_params()` is kept for compatibility only
(one clamp of freckle density → `SkinComplexionParams::freckle_density`,
everything else default). `to_runtime_look()` never calls it; a test asserts
the old shortcut still leaves melanin at 0.25 while the runtime document
carries `skin_settings.skin.roughness`, `makeup_settings.lips.opacity`, etc. as
active fields. The new document is the G4-1 production path.

## Tests

```sh
cargo test -p foreplay-persona --lib runtime_look -- --nocapture
# 2 passed, 0 failed (270 filtered out)
```

- `mc_tina_runtime_look_has_typed_layers_masks_texture_roles_and_lossless_tracking`
  — layer-family inventory (26 layers in 11 families), exact values
  (scalars/bools/colors/indices), freckles/accent/makeup/iris/eyelash masks,
  13 texture roles (8 resolution + 5 override), representative active fields
  from every required family, inactive viewport/assembly/asset fields, exact
  active+inactive partition of all serialized leaves (disjoint union =
  359), `coverage` counts, unavailable tears/wetness, JSON round-trip equality.
  Prints `RUNTIME_LOOK_COVERAGE authored=359 active=158 inactive=201 layers=26
  texture_roles=13` and the family breakdown.
- `legacy_complexion_shortcut_remains_distinct_from_the_runtime_look_document`
  — the old freckle-only shortcut stays defaulted for melanin while the
  runtime document has active skin/makeup fields.

Tests skip with a message when the git-ignored fixture is absent.

## Not claimed

- No shader / `SkinComplexionParams` uniform / eye / teeth render consumer is
  wired to this document; G4-2 channel contract (SRMF R/G/B/A, Scatter,
  micro-masks) and G4-4 render receipt are untouched.
- The 201 context fields are tracked, not mapped into runtime layers
  (viewport/assembly/collection are not runtime look values by design).
- No signed G4 gate, no G4-1 PASS claim; this is the smallest typed mapping gap
  from the round-36 receipt.

---

## Round 38 — RuntimeLookDocument → preview consumer

`crates/foreplay-editor/src/super_persona_preview.rs` now consumes the typed
document's preview parameter subset and applies it to the existing Persona
skin preview/material path.

- `RuntimeLookPreviewParams` (`foreplay_persona::runtime_look`):
  `skin_roughness`, `freckle_density`, `accent_redness_mean`,
  `foundation_linear_rgb`, `foundation_intensity`.
- `RuntimeLookDocument::preview_params()` / `preview_summary()`:
  applied fields and unsupported-by-family counts.
- `skin_preview_textures_with_look(size, Option<&params>)`:
  `skin_roughness → PersonaSkinSurfaceSpec.base_roughness` (SRMF roughness
  channel); `accent_redness_mean → base_flush`; foundation color × intensity
  blends `PersonaSkinAlbedoSwatch.base_linear_rgb`. `None`/empty params
  delegate to the unchanged `skin_preview_textures(size)` cache entry.
- `preview_look_complexion(params)`:
  `freckle_density → SkinComplexionParams.freckle_density`;
  `accent_redness_mean → SkinComplexionParams.hemoglobin_flush` (clamped).
  All other complexion fields remain defaults.
- `render_preview_rgba_look_with_look_params(..., Option<&params>)` and
  `render_preview_rgba_look_from_runtime_look(..., &RuntimeLookDocument)`
  wire params into `PersonaGpuFrameDispatch::from_persona` and the
  synthesized skin maps. `None` is the legacy byte-identical path.

### Exact round-38 coverage (MC Tina fixture)

- active fields: 158; **applied source fields: 12**; unsupported: **146**
- applied: `skin_settings.skin.roughness` (1), `skin_settings.freckles.density`
  (1), all 8 `skin_settings.accents.*.redness`, and
  `makeup_settings.foundation.color` + `.intensity` (2). 4 applied mapping lines.
- unsupported_by_family (146 total): accents 16, eye_cornea 6, eye_iris 30,
  eye_pupil 4, eye_sclera 14, eyelashes 8, freckles 4, makeup 19, nails 8,
  skin 8, teeth 16, texture_roles 13.
- unavailable: tears, wetness.

Applied mappings are preview approximations on the one-tile MHR preview
(global mean accent redness; foundation color blended into base swatch).
Everything regional/material-specific (makeup masks/colors beyond foundation
tint, eyes, tears, teeth, nails, freckle mask/strength/tone, nail colors,
texture roles) stays typed in the document and is explicitly reported
unsupported; no defaults are invented.

Tests: `cargo test -p foreplay-persona --lib runtime_look` → 3 passed (adds
preview params/summary test). `cargo check -p foreplay-editor --lib` →
finished OK after wiring. Round-39 retry:
`cargo test -p foreplay-editor --lib preview_look_params_apply_the_runtime_look -- --nocapture`
→ **1 passed, 0 failed** (240 filtered out; 14.11 s), confirming the authored
look changes the synthesized SRMF/albedo and the rendered preview pixels while
`None` equals the legacy path.

---

## Round 40 — bounded Studio opt-in control (consumer proof)

`crates/foreplay-editor/src/persona_studio.rs`:

- State `super_persona_preview_use_runtime_look: bool`, initialized **false**
  everywhere (default path unchanged).
- Header/checkbox in the Body preview controls: "Use RuntimeLook preview
  params (authored look JSON → typed layer consumer)", enabled only when a
  look is attached and the skin look is on. Hover text names the 12/158
  applied fields. Changing it calls `render_super_persona_preview()` when a
  frame exists and sets `last_status`.
- `set_super_persona_runtime_look_preview(enabled)` public toggle;
  `runtime_look_preview_summary() -> Option<RuntimeLookPreviewSummary>`.
- `render_super_persona_preview()`: when the flag is on (and Skin look is on)
  it builds `self.super_persona.look().map(|l| l.to_runtime_look())` and calls
  `render_preview_rgba_look_from_runtime_look(...)`; otherwise the exact
  legacy `render_preview_rgba_look(...)` path. Clay look ignores the flag.
- Under the checkbox the Studio shows
  `RuntimeLook preview · RuntimeLook preview params: applied 4/158 active fields (12 source fields); unsupported 146 active fields; unavailable: tears, wetness`
  plus the 4 applied mapping lines.

Headless test:
`persona_studio::tests::studio_runtime_look_preview_is_opt_in_and_renders_with_authored_params`
— **1 passed, 0 failed (241 filtered out, 26.81 s)**.
It opens a temp Super Persona project, attaches the MC Tina look JSON via
`replace_look_from_path`, asserts default flag false + no summary, summary
applied 12 / active 158 / unsupported 146, renders legacy Skin look, enables
the control → >500 px change, disables → byte-identical legacy frame, then
runs the headless Body-tab egui draw (checkbox + summary label path).
`cargo check -p foreplay-editor --lib` was clean after the edits.
