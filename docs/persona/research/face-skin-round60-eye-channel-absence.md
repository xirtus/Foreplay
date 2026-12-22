# Round 60 — eye roughness / metallic / fuzz / SRMF source audit (G4-4)

**Result: explicit absence. No authored MetaHuman eye roughness, metallic,
fuzz or SRMF map/numeric parameter exists in the captured source material
data.** The only numeric `roughnessFactor`/`metallicFactor` on the eye GLBs
(0.22 / 0) is hardcoded by Persona's own DCC preview attach script, not a
source-material value. No G4-4 closure, no promotion.

## What was re-inspected

- `.../MC Tina - Persona Official DCC Eye Bake/README.md`, `Eye Material
  Receipt.json`, `Studio Eye Pose Receipt.json`, `Unreal Bake Receipt.txt`,
  both `Engine Eye Maps` PNGs and `Character.glb` materials.
- `.../MC Tina - Persona Iris006 Eye Study/README.md`, `Eye Material
  Receipt.json`, `Source Adaptation.json`, `Tina - Creator Look.json`,
  all `raw/` files and `adapt_eye_sources.py`, plus `Character.glb`.
- `scripts/ue_persona_eye_bake_src/PersonaEyeBake.cpp` + README and
  `scripts/attach_persona_dcc_eyes.py`.

## Findings

1. **Look JSON has no eye roughness/metal/fuzz/SRMF.** The whole
   `eyes_settings.eye_left/right` payload has only `iris` (21 leaves),
   `pupil` (2), `cornea` (4), `sclera` (7) as listed in the Round-40 audit.
   String search over the creator look finds roughness only in unrelated
   places: eyelashes .25, makeup blush .60/eyes .75/foundation .10/lips .25,
   skin .1; no eye material scalar.
2. **Official DCC bake exports colour only.** The README says the commandlet
   bakes "two local color PNGs". `PersonaEyeBake.cpp` loops
   `OutputSettingsMap` and returns only for `Label == "Out_BaseColor"`
   (line ~65); no roughness/metal/fuzz/SRMF outputs are requested or saved.
   `Eye Material Receipt.json` contains `base_color` only for each eye.
   It says "Persona applies its native eye material and corneal highlights".
3. **No such raw maps exist.** The 9 Iris006 raw files are named/vetted as
   `T_EyeSclera_N`, `T_Iris_F_N`, `T_Iris_F_M`, `T_EyeSclera_D`,
   `T_iris_color_picker`, `T_EyeEdge_Masks`, `T_Eye_N`, `T_lacrimal_N`,
   `tear_normal`. There is no `SRMF`, `roughness`, `metallic`, `fuzz` file;
   the `_M` in `T_Iris_F_M` is the fibre mask/gain (R/G/B weights used by the
   supplied colour adaptation), **not** metallic. Channel stats in Round 55
   confirm these are normal/mask/albedo data.
4. **`Character.glb` 0.22 roughness is not authored.** Both GLBs contain
   `eyeLeft_lod0_mesh`/`eyeRight_lod0_mesh` with
   `metallicFactor: 0, roughnessFactor: 0.22`; the Iris006 one also has a
   normalTexture. But `scripts/attach_persona_dcc_eyes.py` lines 85–86
   hardcode exactly `metallicFactor: 0, roughnessFactor: 0.22` when it
   embeds exported maps, and the GLB `asset.generator` is
   `Persona Creator DCC preview`. It is **our preview attachment constant**,
   not a captured MetaHuman material parameter. It can be a fallback label
   but must not be cited as authored roughness/metal.
5. The eye shader has analytic corneal/sclera specular and no roughness /
   metallic / fuzz / SRMF input; the `PersonaEyeGpuPass` bindings are
   `u_eye`, albedo, albedo sampler, shadow map/sampler, normal (Round 55).
   Adding an authored eye-roughness path would require a source value first.

**Explicit absence / unavailable channels:** `eye.roughness`,
`eye.metallic`, `eye.fuzz`, `eye.specular/SRMF`, `eye.srmf_map`,
`eye.roughness_map` = absent in captured look + DCC bake receipt + raw set.
The only numbers are not authored (item 4). Do not invent them from the
preview script constant.

## Fail-closed hero gate (bounded, implemented)

Round 60 adds a pure `authored_hero_output_allowed(warnings: &[String]) ->
bool` in `persona_face_refinement.rs`: it is `true` only when the missing-
channel warning list is empty. `authored_channel_warnings(&look, spec, rough)`
returns **8 blockers** for MC Tina (Iris006 atlas/palette, eye map missing,
eye SRMF/normal gaps, face SRMF, scatter scalar, unmapped accents, teeth
normal/SRMF, etc). The example now prints:

`authored-optics HERO GATE: FAIL (8 missing-channel blockers; hero/final
output is blocked while any authored channel falls back)`

New test `round60_missing_channel_warnings_fail_closed_hero_gate` asserts
non-empty warnings → `false`, empty → `true`; output: **1 passed**
(13 filtered). This is a fail-closed decision for the authored-optics receipt
path, not a retrofit of every renderer surface. It does not call G4 passed.

## Status / next

- G4-4 remains **FAIL**; v55 authored eye maps still have the old
  eye-band-v2 sclera count collapse (lit 140→5, shadow 29→1, sclera-like
  169→6; Round 55). Prior candidates hashes/boards unchanged.
- To close the remaining eye-channel gap, an authored UE eye material
  **roughness/metal/fuzz/SRMF** source must be exported or a literal captured
  parameter must be supplied. None exists today; absent is the honest result.
- No new local map copies were added this round. `round55-eye-inputs` remain
  git-ignored local-only as previously documented.
