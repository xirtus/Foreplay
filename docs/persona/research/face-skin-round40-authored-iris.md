# Round 40 — authored iris material path (G4-4)

**Status: partial wiring + explicit no-go for a faithful Iris006 image.**
The authored numeric iris fields are now carried into the corneal eye pass and
change the rendered iris; `eye-refined-v40-authored-iris` keeps every
eye-band-v2 gate from Round 38 green. But the actual `Iris006` pattern and the
MetaHuman U/V colour-palette lookup are not in the package, so this is an
owned procedural interpretation, **not** an authored-pattern parity claim.
G4-4 is still not passed. No committed assets, no core geometry/head swap.

## Inputs audited

`eyes_settings.eye_left/right.iris` has **15 JSON keys = 21 leaves** per eye
(the brief said 30; the actual probe JSON is 21 leaves = **19 numeric
components** — two RGBA colours count 4 each — plus `pattern` and
`blend_method` labels):

`pattern, rotation, primary_color_u, primary_color_v, secondary_color_u,
secondary_color_v, color_blend, color_blend_softness, blend_method,
shadow_details, limbal_ring_size, limbal_ring_softness, limbal_ring_color.r/g/b/a,
global_saturation, global_tint.r/g/b/a`.

MC Tina both eyes: `Iris006`, `Radial`, primary uv (0.861722, 0.807813),
secondary uv (0.985646, 1.0), blend 0.837016, softness 0.5, rotation 0,
shadow_details 0.999775, limbal size 0.775, softness 0.085849, limbal colour
(0.628125,0.628125,0.628125,1), global saturation 4.0, global tint
(0.99559,1,0.366984,1).

## What is wired into the eye pass

New `PersonaEyeIrisAuthored` (exported from foreplay-render) carries all 19
numeric components plus `pattern_id` (parsed `Iris006`→6) and `radial_blend`
(`Radial`→true). `PersonaEyeLookOverride.iris_authored` defaults `None`, so
all earlier tiles remain byte-identical. `PersonaEyeUniforms` grows **384→464
bytes** with 5 new vec4 fields after `iris_detail_controls`; the dispatch fills
them from the look. WGSL consumes the following when
`iris_detail_controls.y=1`:

| authored field(s) | shader consumption (owned interpretation) |
| --- | --- |
| `rotation`, `pattern_id` | rotates the procedural fibre angle; pattern id is a deterministic phase offset (not the missing Iris006 map) |
| `global_tint.r/g/b/a`, `primary_color_v` | authored tint/value apply to the procedural base (`mix` by tint alpha) |
| `secondary_color_v`, `color_blend`, `color_blend_softness` | radial primary→secondary brightness blend; softness sets the smoothstep width |
| `blend_method` | `Radial` selects radial blend, otherwise structural fibre blend |
| `shadow_details` | authored fibre contrast (overrides `iris_fiber_contrast`) |
| `limbal_ring_size`, `limbal_ring_softness` | limbal mask start/width |
| `limbal_ring_color.r/g/b/a` | authored multiply colour weighted by the ring mask/alpha |
| `global_saturation` | bounded [0,4] saturation of the authored iris colour |
| `primary_color_u`, `secondary_color_u` | **not decoded** — UE iris-picker palette coordinates (no LUT); kept in the uniform for the receipt only |

So 17/19 numeric values drive the shader; the two U coordinates and the
`Iris006` / palette assets are exact missing inputs. `T_Gray_Eyes_D` is a
generic gray default (not Iris006) and remains unbound. Eye normal/SRMF,
limbus/cornea maps, and per-texel eye channels are also absent; the eye
shader's procedural path is used. No fabricated map, no parity claim.

## Final eye-surface receipt — 1280 neutral tile

| channel | value/source | status |
| --- | --- | --- |
| authored iris numeric | MC Tina look JSON (19 numerics, avg both eyes) | 17 used; 2 U coordinates no-go |
| iris pattern | `Iris006` label only; no pattern atlas/palette | **missing asset → procedural fallback** |
| eye albedo / normal / SRMF | `T_Gray_Eyes_D` generic gray; no supplied eye normal/SRMF | fallback, no authored map |
| iris base tint | auth global tint × primary_v on owned base; `v38-cal` sclera/pupil | **v40 candidate** |
| sclera | authored tint chroma at calibrated luma (v38-cal) | pass |
| catchlight | eye shader corneal reflection (no authored map) | 606 unchanged |

| metric | v38-cal | v40-authored-iris | delta |
| --- | ---: | ---: | ---: |
| eye-band-v2 lit-right | 140 | **140** | 0 — ≤300 pass |
| eye-band-v2 shadow-left | 29 | **29** | 0 — ≤40 pass |
| lid mean / frac<60 | 18.3 / 1.00 | **18.3 / 1.00** | 0 — ≤20/.95 pass |
| catchlight peak sum | 606 @ (764,523) | 606 @ (764,523) | unchanged |
| eye-band sclera-like n / mean RGB | 169 / (108.4,100.0,98.1) | same | unchanged |
| band mean RGB | 38.9 | **39.0** | +0.1 |
| HF cheek / forehead | 4.50 / 8.26 | 4.50 / 8.26 | 0 |
| iris-detail ROI HF lit/shadow | 6.91 / 6.94 | 7.27 / 6.82 | proxy only (pupil .955) |

Diff: `v38-cal → v40-authored-iris` **795 px >6** (max 110, mean 13.10),
bbox (483,530)-(775,557) = iris regions only; `v18 → v40` 2,513 px >6 (max
135), still in both eyes. Previous candidate hashes preserve: v18 `0519d80b…`,
v16 `5f213791…`, v15 `7977e69e…`, v38-cal `1a9dd35e…`.

Outputs (git-ignored board dir): `face-refinement-eye-refined-v40-authored-iris.png`
809,772 B `ed9d11fa5f952ca28c863a9f3950021d79c988003d9538809ae0f5a746b0a430`;
`face-refinement-eye-v40-authored-iris-board.png` 826,217 B
`e446340643a04c4483709b7c0b0cbbf068e445abc164a3d9ad6bd01f375d5f39`. Board
columns: UE | v38-cal | v40-authored-iris | v18. Full stdout:
`face-refinement-round40-run.log`.

Tests: `cargo test --locked -p foreplay-render --example persona_face_refinement`
→ **13 passed, 0 failed** (new
`round40_authored_iris_transports_all_numeric_fields`). WGSL compiled and ran
on device in the example (v40 tile rendered). Core WGSL default/layout tests
also pass: `eye_shape_uniform_defaults` 1 passed (653 filtered) and
`gpu_uniforms_and_structs_16_byte_aligned` 1 passed.

## No-go inputs to close the authored Iris006 path

1. **`Iris006` pattern texture / iris gradient atlas / U-V palette LUT** — no
   file in `port_mounts/persona-mc-tina-texture-pixels`, repo, or 97-asset
   list; `synthesized_face_textures` is empty. The two `_color_u` coordinates
   cannot be turned into RGB without it. Pattern id is only a phase in the
   owned procedural iris, not the authored pattern.
2. **Eye normal / SRMF / roughness maps** — absent; `T_Gray_Eyes_D` is a
   generic gray default only.
3. **Authored limbus/cornea material maps** — absent; current field usage is
   an owned procedural interpretation.
4. Teeth/skin gaps from Round 38 remain (no teeth SRMF/normal, scalar face
   SRMF/MFP).

Closing G4-4 faithfully therefore needs the missing MetaHuman iris map/palette
asset (or documented acceptance of this procedural fallback); code alone can
only wire the numeric fields, which is what this round did. **Do not mark
G4-4 passed from this candidate.**
