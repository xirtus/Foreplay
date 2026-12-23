# G4-4 channel-coverage audit — Round 40 (MC Tina real assets)

Evidence base: `port_mounts/persona-mc-tina-texture-pixels.json` (97 texture
assets, 87 unique source ids), `port_mounts/persona-mc-tina-textures.json`
(28 materials, 168 texture bindings), and `port_mounts/persona-mc-tina-look.json`
(texture overrides / logical key sets). Code table:
`foreplay_persona::mhpkg_material::MC_TINA_SURFACE_CHANNEL_COVERAGE`
(16 rows). Warnings: `mc_tina_unbacked_channel_warnings()` (7 lines, printed by
`persona_mc_tina_clay`). Tests: `mhpkg_material` **11 passed** (new
`mc_tina_surface_channel_coverage_reports_missing_face_teeth_eye_srmf_and_scatter`).

## Per-surface channel coverage

| surface | basecolor | normal | SRMF | scatter |
| --- | --- | --- | --- | --- |
| face | **override** `Head.png` 4096, sha `cd75245f…d2e9` (wired) | **override** `2__5a7ff111.png` 4096 sha `8615be1f…4ae0` (wired, green inverted) | **none** — instance `SRMF Baked` = `T_Flat_Black_M` 32² all-zero placeholder | **none** — instance `Scatter Baked` = `T_Flat_White_C` 32² all-255 placeholder |
| teeth | gray default `T_Gray_Teeth_D` 1024 sRGB sha `52ff2fd9…b8fb` | gray default `T_Gray_N` 64² TC_NORMALMAP sha `76f711ec…4376` (`MF_GrayNormal`) | **none** (no asset) | **none** |
| eyes | gray default `T_Gray_Eyes_D` 1024 sRGB sha `7df5f4d9…3a75` | **none** (procedural eye shader only) | **none** | **none** |
| body | override `Body.png` 4096 | override `2__7db508b9.png` 4096 flat (128,128,255) | **authored** `T_Body_SRMF` 4096 sha `362aa8a2…bc5b` | **authored** `T_Body_Scatter` 512 sha `7382997c…8477` |

Look JSON confirms the same: face overrides = {Basecolor, Normal}; body
overrides = {Body_Basecolor, Chest_Normal, Body_Underwear_Mask}. Face logical
keys (9) contain no SRMF/Scatter; body keys (11) have no SRMF/Scatter logical
key either — those are reached only through the baked instance bindings.

- `T_Flat_Black_M` is RGBA all 0 (not a dark SRMF). `T_Flat_White_C` is RGB
  255. `T_Flat_N` is a 16² flat normal (127,127,255). They are material
  placeholders, not authored skin data and must not be cited as such.
- Only one texture asset in the 97 is named `*SRMF` (`T_Body_SRMF`) and only
  one `*Scatter` (`T_Body_Scatter`); there is no face/teeth/eye SRMF or
  scatter texture to wire.
- `T_Gray_*` are the default gray-material textures referenced by
  `M_GrayTexture_Eyes` / `_Head` / `_Teeth` (0 exposed texture parameters,
  hard-referenced; `T_Gray_N` via `MF_GrayNormal` on the Head and Teeth
  materials). They are not authored beauty maps.

## What exists and was wired

- Face **normal** override (4096) is present and is consumed by the textured
  path (`chosen_head_normal`, green inverted for Persona's +Y convention);
  face **basecolor** override is consumed as `head_albedo`.
- Body SRMF (R/G shaded + B metallic/A fuzz carried and shaded from Round 38)
  and body scatter MFP (Round 38) remain the only per-texel authored skin
  channel data.
- Round 40 adds the machine-readable coverage table, the 7 explicit warning
  lines, and prints them in the example. No per-texel face SRMF was added: no
  source exists.

## Missing authored channels (7 warnings, not fabricated)

`face srmf`, `face scatter`, `teeth srmf`, `teeth scatter`, `eyes normal`,
`eyes srmf`, `eyes scatter`.

Preview fallbacks for these are constants already in the diagnostic path:
constant `CLAY_SRMF [112,184,255,0]`, scalar `scatter_radius_mm 0.06`, the
procedural eye shader; `T_Flat_*` placeholders are not used as authored data.

## G4-4 blocker: missing source data vs code

- **Missing source data (cannot be fixed by code).** The package has no
  authored per-texel face SRMF or face Scatter texture, and no teeth/eye SRMF
  or eye normal / teeth authored normal maps. Any "authored channels for every
  final surface" clause therefore cannot pass for face SRMF/Scatter or
  teeth/eye SRMF/normal from this package. The gate should record these as
  explicitly unavailable and accept the documented fallback (or narrow the
  clause), not expect fabricated channels.
- **Code-side work that remains.** (1) the gray default teeth/eye albedo
  textures (`T_Gray_Teeth_D`, `T_Gray_Eyes_D`) and teeth `T_Gray_N` normal are
  present but the textured diagnostic still renders the teeth+eyes rest
  submesh with the constant clay albedo — they are not sampled yet; (2) the
  per-surface availability is now a coverage table + warnings but not yet a
  signed render receipt; (3) the eye look/optics parameters remain the
  procedural iris path.
- So the remaining G4-4 blocker is **primarily missing source data for
  face SRMF/Scatter and teeth/eye SRMF/normal**, with a smaller code slice
  for wiring the existing gray teeth/eye default maps and producing the final
  channel receipt. Round 38 already removed the `has_metallic`/`has_fuzz`
  data-consumption blocker for the body.
