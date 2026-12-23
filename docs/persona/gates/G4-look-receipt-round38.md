# G4 — Look / skin / material (all settings) — round 38 re-audit receipt

- **Spec:** [super-persona.md §5 G4](../super-persona.md#g4--look--skin--material-all-settings).
- **Attempted:** 2026-12-21T21:38:16Z; recorded 21:43:00Z.
- **Result:** **G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS,
  G4-3 PASS, **G4-4 FAIL**. No candidate.
- **Snapshot:** commit `c9ac8203d350733fb32905cfb8a1814562fcebe6`
  ("Round 37: G4 look layer document, channel consumption, logical-key
  resolver, authored optics") — clean tree at start; content digest
  `e134a16207b3fe694f12060268c67bcdab27593918cb7d670ffe6d0221f67b25`
  at 21:41:34Z (4,684 files / 832,342,619 B, `git archive` of commit tree).
  Concurrent uncommitted round-38 edits landed during the audit (21:40–21:41Z)
  and are excluded. Prior receipt: [round 36](G4-look-receipt-round36.md).
- **Receipt:** [G4-look-receipt.json](G4-look-receipt.json).

## G4-1 — PASS (data-only)

New `foreplay-persona/src/runtime_look.rs`:
`MhpkgLookSpec::to_runtime_look()` returns a typed `RuntimeLookDocument`.
MC Tina fixture (checked-in fixture-backed test): **359 authored leaves →
158 active + 201 inactive/context**, exact disjoint partition of every
serialized leaf; **26 layers** over 11 families (skin 1, nails 2, freckles 1,
accents 8, makeup 4, eye iris/pupil/cornea/sclera each 2, eyelashes 1,
teeth 1); **13 texture roles** (8 requested resolution + 5 explicit
overrides); typed Scalar/Integer/Bool/Text/Color values; masks for freckle,
accent region, makeup type, eye side/iris pattern, eyelash type. `tears` and
`wetness` are explicitly unavailable (no authored field exists; no default
invented). Legacy `to_skin_complexion_params` remains compatibility-only
(freckle density only) and is not called by the new mapping.

`runtime_look` **2 tests pass**. Data-only is enough for this clause; shading
of these fields remains G4-4.

## G4-2 — PASS (channel data contract)

`mhpkg_material.rs` now carries exact per-texel channel arrays instead of
booleans:

- SRMF: `rgba.r` specular, `rgba.g` roughness; **`metallic[]` = authored B,
  `fuzz[]` = authored A**, per-channel stats. `T_Body_SRMF.B=0` gives an
  all-zero metallic plane via `metallic_is_zero()` (test
  `srmf_b_zero_yields_zero_metallic_channel_not_a_flag`).
- Scatter RGB → `mfp_rgb[]` (linear, no sRGB), stats, anisotropy 0.0.
- Micro mask order MaskA..D, body strengths [1,1,0,0], head [0,0,0,1];
  head mask 10-entry slice order 0..9; separate runtime UI setter and baked
  material/parameter family name tables.
- `mhpkg_material` **10 tests pass**.

`MH_SKIN_SRMF_PREVIEW_COVERAGE` explicitly records metallic/fuzz as
carried-not-shaded (and MFP/micro masks not shaded yet). Those visual gaps are
G4-4, not this channel-data contract clause.

## G4-3 — PASS (resolver/emission)

New `super-persona/src/look_import.rs` + `tests/look_texture_keys.rs`
(**3 tests pass**): `resolve_look_texture_keys(look, plan)` always emits
exactly **9 face / 11 body** logical keys in canonical order, equal to the
MC Tina fixture maps. Enabled non-empty overrides are final (2 face + 3 body
= 5), remaining 7+8 are HighResolution. With high-res info missing a slot is
`UnresolvedHighResolution` plus an explicit warning (never a placeholder);
disabling overrides yields all HighResolution; missing plan asset keeps final
override and warns. Exactly one known unsupported VT parameter is reported:
`Chest_Cavity` → supported `Cavity_Chest` runtime param plus
`Unsupported("Cavity_Chest VT")`.

Resolver/emission is complete; actual renderer consumption remains G4-4.

## G4-4 — FAIL (authored-optics attempt still partial)

Round37 `persona_face_refinement.rs` adds authored eye transport (pupil
dilation .955, limbal ring .775, sclera tint .878/.837/.817, iris fiber
contrast .9998), freckle density .12000015, a bound `T_Gray_Teeth_D` albedo
atlas + teeth_color tint, and 8 `authored-optics WARN` lines via
`authored_channel_warnings`. However the checked-in numeric receipt says:

- eye-band-v2 lit-right **372 > 300 gate**; shadow-left **166 > 40 gate**
  (raw authored look; old v18 stayed passing);
- 3,117 changed pixels authored-eye vs v18;
- no authored iris pattern/albedo map (Iris006 is a picker; generic
  `T_Gray_Eyes_D` not bound), no eye normal/SRMF;
- no per-texel face SRMF/normal/Scatter shading; MFP carried only;
- teeth/freckle change not visible on the closed-mouth board (2 px) — needs
  jaw-open; gum colour not separated;
- many eye/cornea/freckle/accent fields stay unmapped and warn.

**Smallest next step:** add a jaw-open authored-teeth board/receipt (or
teeth-only surface check) proving the bound `T_Gray_Teeth_D` albedo and tint
appear. Then authored iris/eye-map shading and per-texel skin SRMF/Scatter
shading remain; do not promote raw authored eye values until eye-band-v2
gates are re-based against matched UE evidence.

## Round-38 test runs

| Run | Result |
| --- | ---: |
| [runtime_look + mhpkg_material](logs/G4-look-r38-persona-tests-20261221T2140Z.log) | **2 + 10 passed** |
| [look_texture_keys](logs/G4-look-r38-texture-key-tests-20261221T2140Z.log) | **3 passed** |

No slow all-targets/re-render was run. G4-4 numeric receipt is carried from
the checked-in round37 research doc; the example suite was not re-run here.
Digest: [G4-look-r38-tree-digest.txt](logs/G4-look-r38-tree-digest.txt).
