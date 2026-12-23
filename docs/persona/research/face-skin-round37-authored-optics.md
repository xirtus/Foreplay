# Round 37 — G4-4 authored eye/teeth/skin optics transport (2026-12-21)

**Status: partial — raw authored eye transport is in the render path and is
numerically receipted, but it does not pass the previously calibrated
eye-band-v2 gates; teeth/skin stay mostly fallback. No signed G4-4 pass.**
This round changed only
[`persona_face_refinement.rs`](../../../crates/foreplay-render/examples/persona_face_refinement.rs);
no source asset or generated board is committed (the board dir is git-ignored).
The typed `MhpkgLookSpec` is the sole authored source. It is read from
`port_mounts/persona-mc-tina-look.json`; all output is in
`port_mounts/persona-mc-tina-visual-board/face-refinement/`.

## Wired this round

- **Authored eye transport** — `authored_eye_look()` feeds
  `PersonaEyeLookOverride` from the look, not from the old hand-calibrated
  values: `pupil.dilation 0.9550`, `iris.limbal_ring_size 0.7750` →
  limbus darkening, `sclera.tint` `(0.878125, 0.837268, 0.816840)`,
  `iris.shadow_details 0.999775` → iris fibre contrast. The measured eyelid
  aperture `[0.302, -0.470, 0.387, 0.42]`, rim darkening 0.5, collarette
  0.15, cornea gain 0.45, socket AO 0.90, round-14 shadow 1.0 and iris
  detail 1.0 are the same geometry/lighting settings as v18. New tiles:
  `eye-refined-v37-authored-eye` and `eye-refined-v37-authored`.
- **Authored skin fields** — `skin_settings.freckles.density
  0.12000015` now reaches `SkinComplexionParams.freckle_density` (through
  `MhpkgLookSpec::to_skin_complexion_params()`) instead of the hardcoded 0.
  `skin.roughness = 1.0` is consumed as the SRMF roughness multiplier (a
  numeric no-op at 1.0). The other authored skin fields are not present as
  shader inputs and emit warnings (below).
- **Authored teeth surface** — the supplied 1024² RGBA atlas
  `T_Gray_Teeth_D` (4,194,304 bytes) is bound as the teeth submesh albedo and
  `head_model_settings.teeth.teeth_color (1,1,1,1)` is the submesh tint only
  on `eye-refined-v37-authored`. The old tiles keep their clay constants and
  byte-identical hashes.
- **Missing-channel fallback warnings** — 8 `authored-optics WARN:` lines are
  emitted by `authored_channel_warnings()` (tested):
  1. no authored iris pattern map: pattern `Iris006`, UV picker
     `(0.8617, 0.8078)` is not an RGB/mask texture → procedural iris fallback;
  2. `color_blend`, `global_saturation`, `limbal_ring_color`,
     `limbus_color/softness`, `cornea.size`, `pupil.feather`,
     `sclera.vascularity/transmission` stay typed, not consumed;
  3. `T_Gray_Eyes_D` is a generic 1024² gray default (mean ~155), not the
     authored Iris006 → not bound;
  4. no authored eye normal/SRMF map;
  5. no runtime-synthesised head SRMF in the package → authored
     `T_Body_SRMF` mean (spec 0.602, rough 0.718) is a scalar prior;
  6. freckles strength/saturation/tone_shift/mask and all 8 accent regions
     have no per-region `SkinComplexionParams` counterpart;
  7. no authored teeth normal/SRMF/roughness map → neutral SRMF fallback;
  8. `T_Body_Scatter` MFP is compiled (mean ~0.511 in source bytes) but the
     preview SSS still uses scalar `scatter_radius_mm`, no per-texel MFP.

## Numeric render receipt (1280 tile)

| metric | v18 | `v37-authored-eye` | `v37-authored` | delta raw authored vs v18 |
| --- | ---: | ---: | ---: | ---: |
| eye-band-v2 lit-right | 188 | **372** | **372** | fails ≤300 gate |
| eye-band-v2 shadow-left | 36 | **166** | **166** | fails ≤40 gate |
| lid-strip mean / frac<60 | 18.6 / 1.00 | 19.5 / 1.00 | 19.5 / 1.00 | mean still ≤20 |
| catchlight peak sum | 606 @ (764,523) | 606 @ (764,523) | 606 @ (764,523) | unchanged |
| eye-band sclera-like n / mean RGB | 224 / (111.5,95.3,88.2) | 538 / (128.2,114.3,111.2) | same | lit exposure up |
| band mean RGB | 39.1 | 39.5 | 39.5 | +0.4 |
| HF cheek / forehead | 4.50 / 8.26 | 4.50 / 8.26 | 4.50 / 8.26 | unchanged |
| iris-detail ROI HF (lit) | 13.56 | 8.36 | 8.36 | not comparable (pupil covers iris) |

The authored look is brighter: `sclera.tint` 0.878 vs the old calibrated
0.55 and pupil dilation 0.955 vs 0.22. It moves the visible sclera-like
counts far past the earlier gates. That is a real gate delta, not a numeric
win: the previous gates were tuned to the hand-calibrated look. Raw authored
eye values **cannot be declared green** without redefining/re-measuring the
gate against a matched UE reference. Prior v18 stays the passing candidate.

Diff receipts (sum RGB >6 of 3-channel):

- `v18 → v37-authored-eye`: **3,117 px**, mean 16.72 on changed, max 135,
  bbox x 466..799 / y 527..558 (both eye regions).
- `v18 → v37-authored`: **3,119 px**, bbox extends only to 2 extra pixels at
  x 947..949, y 1166..1169.
- `v37-authored-eye → v37-authored`: **2 px** (max 7) — the authored teeth
  atlas + freckle density change is not visibly verifiable in this
  closed-mouth neutral board. Need a jaw-open/teeth-visible render (or a
  teeth-only surface check) before claiming the teeth channel.
- `before → v37-authored`: 248,476 px (15.17 %), mean 5.446, max 163;
  `before → v18`: 248,656 px (15.18 %), mean 5.514, max 165.
- Preserved hashes: v18 `0519d80b…`; v16 `5f213791…`; v15 `7977e69e…`;
  v14 `1719bed2…`; v13 `42e53d4c…`; eye-refined `5fd5b03b…`.

New outputs (git-ignored board dir):

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v37-authored-eye.png` | 810,092 | `da9f0fdf0733c4a0567d84b8abbddb65dfa0af42ccc54f9219356b67a328f671` |
| `face-refinement-eye-refined-v37-authored.png` | 810,016 | `d0f22249264ba70de4bb26275531897d55f4028d47ad5fc23ef9317bb38649bd` |
| `face-refinement-eye-v37-authored-board.png` (UE \| before \| v18 \| authored) | 793,956 | `8a22675ed1e98c2c6875b3900ed7cfa983500176e4eb2fb9dc2391ddabb90261` |
| `face-refinement-eye-v37-authored-ablation-board.png` (v18 \| authored-eye \| authored) | 583,106 | `1b1b689a864d6866f23ebc9be59eb48f589961b91adcd89f0e145c30c38a1200` |
| `face-refinement-eye-v37-authored-zoom.png` (UE \| before \| v18 \| authored) | 1,448,344 | `5bded06c908c34ead6e045329c8d21e32c1bca6a3ee9224f219491d186291c38` |

Full stdout: `face-refinement-round37-run.log` (8 warning lines included).
Tests: `cargo test --locked -p foreplay-render --example persona_face_refinement`
→ **10 passed** (new `round37_authored_eye_transport_and_missing_channel_warnings`
asserts the exact authored values, freckle density, warning text; skips when
the look JSON is absent). Existing eye-shader override tests re-run:
`eye_look_override_changes_eye_pass_and_default_keeps_legacy_values` **1 passed**
and `eye_refined_shading_override_changes_procedural_eye_pass` **1 passed**
(648 filtered); no core shader file was changed this round.

## Still blocking G4-4 (honest gaps)

1. **No authored iris pattern/albedo map** (Iris006 is a shader parameter
   picker, not a texture; `T_Gray_Eyes_D` is a generic default) and no eye
   normal/SRMF. Procedural iris/sclera remains.
2. **No face SRMF/normal/Scatter per-texel path on head**: the authored body
   maps are only mean priors; `T_Body_Scatter` MFP is carried but not shaded.
3. **Teeth/freckle channel is not visible** on the closed-mouth neutral board.
   The teeth albedo binding is wired but needs a jaw-open board to evaluate;
   gum colour is not separated from the supplied atlas.
4. **Authored eye values regress old eye-band-v2 gates** (see table) — decide
   whether the old hand-calibrated thresholds are still normative; do not
   promote v37 raw-authored as a pass.
5. Many authored eye/cornea fields stay unmapped (listed in warnings); they
   are carried typed, not consumed. Skin accents/masks and freckle strength
   also stay unmapped.

No real outside-surface fallback is silently called authored; all missing
channels produce an explicit warning. G4-4 remains **not passed**.
