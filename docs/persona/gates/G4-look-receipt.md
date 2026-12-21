# G4 — Look / skin / material (all settings) — round 39 re-audit receipt

- **Spec:** [super-persona.md §5 G4](../super-persona.md#g4--look--skin--material-all-settings).
- **Attempted:** 2026-12-21T22:51:16Z; recorded 23:13:00Z.
- **Result:** **G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS,
  G4-3 PASS, **G4-4 FAIL**. No candidate; no G5.
- **Snapshot:** HEAD `169b2b3af2ff57ea672f1e919bf006c3e1d84180` (includes
  round-38 commits `5dee9fc` and `e8e98ab`); clean commit-tree digest
  `32eb10d708c8ac08f85a675b8f0c6f5126178a983bd6edf390c1dc9a5609fae1`
  at 23:10:20Z, **4,790 files / 858,698,452 B**. Unrelated concurrent
  worktree edits were excluded. Prior receipt:
  [round 38](G4-look-receipt-round38.md).

## G4-1 — PASS (data-only, retained)

`RuntimeLookDocument`: 359 authored leaves → 158 active + 201 inactive,
26 layers/11 families, 13 texture roles, typed values/masks; tears/wetness
explicit unavailable; legacy freckle-only shortcut not called by
`to_runtime_look`. Now consumed by preview: **12/158** fields (`RuntimeLookPreviewParams`:
skin roughness, freckle density, 8 accent rednesses, foundation color+intensity);
**146 unsupported** are explicit. Prior `runtime_look` 2 tests pass.

## G4-2 — PASS (channel data contract, retained)

Per-texel `metallic[]`/`fuzz[]`, Scatter `mfp_rgb[]`, micro-mask order,
head-mask slices 0..9, separate UI-setter/baked family names; T_Body_SRMF.B=0
zero metallic. Round 38 now actually shades metallic/fuzz/MFP luminance in
WGSL: `authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader`
docs report metallic=1 changed 3,477 px, fuzz=1 2,939 px, MFP=0 3,171 px;
metallic/fuzz=0 and MFP=1 exactly equal legacy. `mhpkg_material` 10 tests pass.

## G4-3 — PASS (resolver/emission, retained)

`resolve_look_texture_keys` emits exactly 9 face + 11 body keys; 5 explicit
overrides final; missing high-res → explicit unresolved + warning (never
placeholder); `Cavity_Chest VT` reported unsupported. `look_texture_keys`
3 tests pass.

## G4-4 — FAIL (materially moved, not closed)

Round-38 follow-up evidence added:

- **Channel shader consumption:** numeric 96×96 test
  `authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader`
  passes (metallic=1 3,477 px changed, mean luma 83.32→34.67; fuzz=1 2,939 px,
  83.32→86.66; MFP=0 3,171 px; metallic/fuzz=0 and MFP=1 equal legacy).
- **Authored-eye calibration:** `v38-cal` uses authored pupil .955 and authored
  sclera chroma with bounded luma gain .57242; passes all eye-band-v2 gates —
  lit-right **140≤300**, shadow **29≤40**, lid mean **18.3≤20**, frac **1.00**,
  catchlight **606**. This is bounded luma calibration, not full authored-eye
  parity; prior raw-authored v37 failed (372/166).
- **Jaw-open teeth atlas:** `T_Gray_Teeth_D` 1024² atlas now visibly sampled;
  jaw clay→authored teeth **8,872 px >6** (6,176 >16), bbox mouth/teeth only.
- **Preview look consumer:** 12/158 active fields applied; 146 unsupported
  (explicitly reported, no invented defaults). Lead reports preview-look test
  passes 1/240 (not re-run by this audit).

**Still blocking G4-4 (exact residual):** no authored iris pattern/material map
(Iris006 is a picker; procedural iris fallback), no authored eye or teeth
SRMF/normal maps (teeth use neutral dielectric SRMF), no per-texel face
SRMF/normal/Scatter path (MFP only luminance-scales scalar scatter; chroma
partial), micro masks/microdetail not shaded, 146/158 active look fields
unconsumed (eyes, teeth, nails, regional makeup), no final board showing real
supplied channels for every final surface, and no fail-closed hero-output gate
on missing-channel warnings.

**One smallest next step:** replace the procedural iris fallback with an actual
authored Iris006 color/material texture path and record that final eye-surface
receipt. Then close eye/teeth SRMF/normal and per-texel skin SRMF/Scatter.
Do not promote G4-4 until every final surface has a supplied-channel receipt
and missing channels can fail hero output.

## Verification this round

Round-39 test attempt was blocked by another agent's cargo lock (log
[G4-look-r39-tests-…2253Z](logs/G4-look-r39-tests-20261221T2253Z.log)); no
round-39 result from that attempt. Evidence above is checked-in tests/numeric
receipts in round38 commits plus lead-reported preview test 1/240. No G4
candidate, no G5. Snapshot digest
[G4-look-r39-tree-digest.txt](logs/G4-look-r39-tree-digest.txt).
