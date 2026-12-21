# G4 — Look / skin / material (all settings) — round 36 audit receipt

- **Spec:** [super-persona.md §5 G4](../super-persona.md#g4--look--skin--material-all-settings).
- **Attempted:** 2026-12-21T20:26:00Z; recorded 20:55:00Z.
- **Result:** **FAIL — 0 PASS / 4 FAIL (partial evidence only).** No candidate.
- **Snapshot:** `5fb12a6deb0ebaedadcc50fd92b41dd32d6b9d35d9fadeb03b13e3c6d93812a1`
  at 20:50:25Z (4,652 files / 0 missing / 824,474,902 B); HEAD
  `a7192f7ace553520447604d0cb7a5e1446937b64`, dirty tree. The dirty slice
  includes concurrent unrelated material/doc/design edits. No G4 code was
  changed by this audit. Evidence: [G4-look-receipt.json](G4-look-receipt.json).

## G4-1 — FAIL: typed look document exists, but no full lossless layer mapping

`MhpkgLookSpec` parses the full typed payload and preserves the captured fields
(`foreplay-persona --lib mhpkg_look`: **11 passed**, including real MC Tina
fixture parsing). However `MhpkgLookSpec::import_report()` says the **only
active field is `skin_settings.freckles.density`**. Skin roughness, accents,
freckle strength/saturation/mask, texture overrides, eyes, makeup, teeth,
viewport, assembly and collection settings are all listed as unsupported.

`to_skin_complexion_params()` remains the only look→runtime conversion and
maps only freckle density (clamped), leaving all other `SkinComplexionParams`
at defaults. There is no production mapping to explicit layers, values, masks
and texture roles. **Smallest gap:** add that typed mapping and retire the
single-value complexion shortcut as the only path.

**Round 37 post-audit note (uncommitted, not re-audited):**
[crates/foreplay-persona/src/runtime_look.rs](../../../crates/foreplay-persona/src/runtime_look.rs)
adds the typed runtime look document requested by the smallest gap:
`MhpkgLookSpec::to_runtime_look() -> RuntimeLookDocument` (26 layers / 158
active fields / 13 texture roles on the MC Tina fixture; 359 authored leaves
partitioned into active+inactive; masks for freckles, 8 accents, eyes, makeup
types, eyelashes; explicit unavailable `tears`/`wetness`). The legacy
`to_skin_complexion_params` stays compatibility-only and is not called by the
document. Tests: `cargo test -p foreplay-persona --lib runtime_look` → 2
passed, 0 failed. This is a data/document layer only (no shader/render
consumer, no G4-2/G4-4 claim) and G4-1 is not re-audited; G4 remains FAIL.
See [research/g4-1-runtime-look.md](../research/g4-1-runtime-look.md).

## G4-2 — FAIL: exact MC Tina channel contract not consumed

The UE-reflection study correctly documents `SRMF.R→Specular, G→Roughness,
B→Metallic, A→Fuzz`, `Scatter RGB→Opacity→Mean Free Path`, array slice order
0..9 and micro-mask roles. The only runtime decoder is
`compile_baked_skin_srmf_preview` (2 tests pass): it keeps R/G, writes neutral
cavity and zero flush, and **collapses B into `has_metallic: bool` and A into
`has_fuzz: bool`** (values discarded). `T_Body_SRMF.B=0` only sets a flag; it
does not apply a metallic-zero channel.

No code consumer was found for `T_Body_Scatter`, `T_skinMicro3`/
`T_Skin_Microtiling_M` channel roles, `T_head_wm_msk_Array` slices 0..9, or
runtime UI setter / baked family names. **Smallest gap:** carry the per-channel
authored values (B metallic, A fuzz), Scatter→opacity→MFP, slice order, micro
mask roles and name-family mapping into the material path with numeric tests.

## G4-3 — FAIL: final texture-override key resolution missing

The real look fixture parses **2 face overrides** (Basecolor, Normal), **3
body overrides** (Body_Basecolor, Chest_Normal, Body_Underwear_Mask), **9 face**
and **11 body** logical keys. `unresolved_look_texture_warnings` can warn about
unmatched override paths. But no function was found that emits the final
9-face/11-body logical key set, resolves overrides as final for the enabled
look, keeps unresolved high-res slots out of the grey placeholder, or reports
`Cavity_Chest VT` as unsupported in code. **Smallest gap:** implement that
resolver and exact-key tests.

## G4-4 — FAIL: no final channel render receipt / authored optics wiring

Partial pass: `srmf_texture_modulates_roughness_cavity_and_flush_and_eye_routes_pass2c`
passes (1; 649 filtered) and `skin_optics` has 5 passing tests. But
[mhpkg-visual-board.md](../mhpkg-visual-board.md) records teeth/eyes as simple
clay with constant albedo and no eye/teeth textures; no final board/receipt
demonstrates real supplied channels for every final surface.
`MhpkgLookSpec` feeds only freckle density into `SkinComplexionParams`; no
authored channel-input receipt or missing-channel fallback-warning path was
found.

**Smallest gap:** render a final board from authored channels for every surface
(including teeth/eyes), emit missing-channel fallback warnings, and wire
authored skin/eye parameters into the shader path instead of defaults.

## Tests run this round

| Run | Result |
| --- | ---: |
| [mhpkg_look / mhpkg_material / skin_optics](logs/G4-look-r36-persona-tests-20261221T2030Z.log) | **11 / 2 / 5 passed** |
| [mhpkg_mc_tina_reference + SRMF/eye-route test](logs/G4-look-r36-render-reference-tests-20261221T2039Z.log) | **1 + 1 passed** |
| Eye look override tests | did not complete (building >10 min; job cancelled) |

These tests validate parsing and partial render paths; they do not establish the
G4 clauses. No all-targets run, no fresh UE probe, no signed gate, no G4
candidate. Digest: [G4-look-r36-tree-digest.txt](logs/G4-look-r36-tree-digest.txt);
inventory: [G4-look-r36-inventory.txt](logs/G4-look-r36-inventory.txt).
