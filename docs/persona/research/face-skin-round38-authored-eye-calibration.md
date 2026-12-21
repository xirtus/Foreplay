# Round 38 — bounded authored-eye calibration + jaw-open teeth atlas (G4-4)

**Status: candidate found; G4-4 still not signed.** All prior eye-band-v2 gates
(all ≤300 / shadow ≤40 / lid ≤20 / frac ≥.95 / catchlight present) pass for
`eye-refined-v38-cal`, which consumes the authored pupil dilation and the
authored sclera-tint chroma. Jaw-open teeth rendering is now verified
(8,872 px change). No prior candidate hash moved; no core shader changed.
See [Round 37](face-skin-round37-authored-optics.md) for the raw-authored FAIL
and the original missing-channel warnings. This doc + the updated example are
the Round 38 evidence; there is no signed G4-4 pass.

## What changed

In `persona_face_refinement.rs` only:

- **Isolation probes** — `eye-refined-v38-pupil-only` changes only
  `pupil_dilation 0.22→0.9550`; `eye-refined-v38-sclera-only` changes only
  `sclera_tint_rgb` to authored `(0.878125, 0.837268, 0.816840)`.
- **Calibration candidate** — `eye-refined-v38-cal` uses authored pupil
  0.9550 and the authored sclera-tint **chroma** scaled by a bounded global
  luma gain: authored luma 0.84448 → prior v18 luma 0.48340, gain
  **0.57242**, calibrated sclera `(0.502657, 0.479270, 0.467576)`. This is
  the same authored channel ratio (R:G:B), at the v18 sclera luminance, not a
  flat fallback; `calibrate_sclera_tint_to_luma()` is a pure, tested helper.
  Luma is Rec.709 `0.2126R+0.7152G+0.0722B`.
- **Jaw-open / teeth verification** — reused the `persona_mc_tina_clay`
  `.jawOpen = 0.77` control (`CTRL_expressions.jawOpen`). Jaw head 24,408
  verts / 48,004 tris; jaw teeth 4,595 verts / 8,350 tris. Two tiles:
  `eye-refined-v38-jaw-clay` and `eye-refined-v38-jaw-authored-teeth`
  (v18 look, same jaw pose; second binds `T_Gray_Teeth_D`).
  Crucially, the label must satisfy `uses_authored_teeth_atlas(label)`; the
  first attempt missed this and gave an identical image (the error is now
  covered by a test). Geometry/pixel evidence after the fix is below.
- All 8 authored missing-channel warnings from Round 37 still print.

## Gate delta table (1280 tile)

| tile | lit-right | shadow-left | lid mean / frac<60 | catchlight | sclera-like n / mean RGB | band mean RGB | HF cheek/forehead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eye-refined-v18 | 188 | 36 | 18.6 / 1.00 | 606 | 224 / (111.5,95.3,88.2) | 39.1 | 4.50 / 8.26 |
| v38-pupil-only | 188 | 36 | 18.6 / 1.00 | 606 | 224 / (111.5,95.3,88.2) | 38.9 | 4.50 / 8.26 |
| v38-sclera-only | 372 | 166 | 19.5 / 1.00 | 606 | 538 / (128.2,114.3,111.2) | 39.7 | 4.50 / 8.26 |
| **v38-cal candidate** | **140** | **29** | **18.3 / 1.00** | **606** | **169 / (108.4,100.0,98.1)** | **38.9** | **4.50 / 8.26** |

- Isolation shows the regression is entirely the sclera tint; authored pupil
  dilation alone leaves all gates passing (band mean moves 39.1→38.9).
- The candidate passes **lit ≤300, shadow ≤40, lid mean ≤20, frac ≥.95,
  catchlight present**. On count metrics it is even lower than v18
  (140<188, 29<36); band mean 38.9 is 0.2 closer to UE's 33.9 than v18.
  HF is unchanged. Iris-detail proxy 13.56→6.91 (pupil covers the iris ROI;
  not a gate / not comparable).
- Diff: v18→cal **2,293 px >6**, max 135, mean 9.60, bbox (476,527)-(793,558)
  (eye regions only). v18→pupil-only 1,511 px; v18→sclera-only 1,606 px.
  `before → v38-cal` is in the log. Prior hashes stay: v18 `0519d80b…`,
  v16 `5f213791…`, v15 `7977e69e…`.
- Visual check: `face-refinement-eye-v38-ablation-board.png` =
  pupil-only | sclera-only | calibrated candidate. The candidate is a visible
  authored-chroma sclera at v18 brightness, not the raw 0.878 look.
- Limits of the calibration: it is a bounded *global* luma calibration (one
  number), not an authored light-exposure solve; it does not match UE's
  sclera mean (v18 mean 111.5,95.3,88.2 is closer to UE 115.1,96.5,88.2 than
  candidate 108.4,100.0,98.1). If an exact physical tint is wanted, keep raw
  v37 FAIL or redefine the gate against a matched UE exposure; do not call
  the candidate full authored-eye parity.

## Jaw-open teeth atlas verification

- `jaw-clay → jaw-authored-teeth`: **8,872 px >6** (6,176 px >16), max 70,
  mean 6.78 on changed, bbox (552,826)-(708,902) = mouth/teeth only. This
  proves the authored `T_Gray_Teeth_D` 1024² atlas is now actually sampled.
- Jaw-open tile own band metrics: lit 190, shadow 36, lid 19.8 / 1.00,
  catchlight 606, sclera-like 226, band 38.8 — the jaw pose changes the face;
  these eye-band numbers are for context, not the neutral gate.
- The teeth still use the neutral dielectric SRMF fallback (no authored
  teeth normal/SRMF), and only the combined atlas is bound (gum color is not
  separately addressable). Teeth are dark under this lighting; the evidence
  is the measured atlas delta and board, not a photoreal teeth claim.

## Artifacts (git-ignored `.../face-refinement/`)

| file | bytes | sha-256 |
| --- | ---: | --- |
| `face-refinement-eye-refined-v38-pupil-only.png` | 809,713 | `4eaf491da4ea3e7df7980cbb2aad9f37af0839d599feab4f6339ed3c4626f49f` |
| `face-refinement-eye-refined-v38-sclera-only.png` | 811,764 | `6a5bbd8dd72724cc7f2e7395759ed5f75b7b224663fe1e0c1560dd7d442b16b5` |
| `face-refinement-eye-refined-v38-cal.png` | 809,710 | `1a9dd35e23491c6efe4316ae9ef491a5f2c17a098fea63092c984e82101c8dfe` |
| `face-refinement-eye-v38-board.png` (UE \| before \| v18 \| cal) | 793,806 | `322a59912826d73daeca305a62a84b13cb60d036d1146bb9f8f3844a1d2d8200` |
| `face-refinement-eye-v38-ablation-board.png` (pupil \| sclera \| cal) | 582,955 | `916db51a63aabf8a6269662e387b62ab98769755605d515c50032d101100fa39` |
| `face-refinement-eye-v38-zoom.png` (UE \| before \| v18 \| cal) | 1,446,387 | `f5be07f5ef30d5a31dcb8a4202a5d487c2d1d3c1da0708c79f40eb54bd5ddbce` |
| `face-refinement-eye-v38-jaw-teeth-board.png` (clay teeth \| authored atlas) | 390,256 | `33469584ebf3151f1205ed2899e7c5a04677c2e5b7ca55e1257c6a1526fc1ace` |
| `face-refinement-eye-refined-v38-jaw-clay.png` | 805,750 | `dd45500d45e821fec2e6f61e1d927887e8b1d696148f3bd30b55a4d5bf1ed071` |
| `face-refinement-eye-refined-v38-jaw-authored-teeth.png` | 807,061 | `3b2d5d2c4a5d3bb64760a4d71364e542f6c65caf670416d328d5b57097d45e5f` |

Full stdout: `face-refinement-round38-run.log`. Tests added:
`round38_jaw_authored_teeth_tile_uses_the_atlas_allowlist` and
`round38_sclera_luma_calibration_preserves_chroma_and_gain`.
`cargo test --locked -p foreplay-render --example persona_face_refinement`
→ **12 passed, 0 failed** (includes the Round-37 authored-transport test).

## Recommendation / what remains

- **Choose `eye-refined-v38-cal` as the authored-param candidate** for the
  next G4-4 comparison: it supplies the authored pupil and authored sclera
  chroma while passing every prior eye-band-v2 gate. Do **not** promote the
  raw v37 tile; do **not** call G4-4 passed.
- Still blocking: no authored iris/Iris006 map (procedural iris fallback), no
  eye/teeth SRMF/normal maps, no face SRMF/Scatter per-texel consumption
  (scalar prior only), many authored eye/cornea/skin fields unmapped, and
  G4-1/2/3 remainder. Teeth atlas is verified only by delta; no authored
  teeth material response exists.

## Round 39 — G4-4 closure check (no change)

Re-read the current [G4 round-38 re-audit receipt](../gates/G4-look-receipt.md)
after the v38-cal/teeth evidence. Nothing is both **simple and sufficient**
to close G4-4; no code or artifact changed this round.

- The two smallest Audit asks are already answered by Round 38: (a) the
  bounded calibrated eye candidate passes every prior eye-band-v2 gate, and
  (b) the jaw-open authored `T_Gray_Teeth_D` atlas is bound and changes
  8,872 px in the mouth ROI. The re-audit snapshot `c9ac8203…` was taken
  before these uncommitted Round-38 edits, so G4-4's text is still the
  Round-37 FAIL; a fresh audit should read this doc but still record FAIL.
- Remaining G4-4 blockers are missing authored data, not missing wiring:
  no authored Iris006 pattern/albedo map, no eye normal/SRMF, no
  runtime-synthesised face SRMF, no per-texel head SRMF/normal/Scatter
  shading (MFP is scalar), no authored teeth normal/SRMF/roughness (teeth
  albedo is real but response is the neutral dielectric fallback), no
  separate gum color surface, and many eye/cornea/freckle/accent fields
  stay unmapped. No supplied teeth SRMF exists in the decoded sources, so
  inventing one would fail the "authored" requirement.
- The 8 `authored-optics WARN` lines are explicit and tested, but they are
  stdout diagnostics only: there is no typed hero-gate refusal yet. That is
  a small optional polish, not a closure of G4-4 and not done while the
  re-audit is running.
- Recommendation for the re-audit: mark G4-4 **FAIL, partial-improved** with
  Round 38 candidate accepted for the next comparison; do not promote v38-cal
  or mark G4-4 pass. Round 38 tests **12 passed, 0 failed**; no prior hashes
  moved; no new assets committed.
