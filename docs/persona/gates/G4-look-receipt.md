# G4 — Look / skin / material (all settings) — round 55 re-audit receipt

- **Spec:** [super-persona.md §5 G4](../super-persona.md#g4--look--skin--material-all-settings).
- **Attempted:** 2026-12-22T08:08:57Z; recorded 08:15:00Z.
- **Result:** **G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS,
  G4-3 PASS, **G4-4 FAIL**. No candidate; no G5.
- **Snapshot:** HEAD `a869d58ba40fd6eaa92f8bdc67e68e4e9d0598b9`
  ("Round 55: authored DCC eye maps wired; provenance and gate failure"),
  clean-tree digest
  `562d1f7444d02a28a97092a646f1de2cb3dd3068abcb8f91cf602f84bdc44f16`
  at 08:10:01Z, 5,391 files / 941,152,291 B. Three unrelated dirty files
  excluded. Prior: [round 39](G4-look-receipt-round39.md).

## G4-1 / G4-2 / G4-3 — PASS (retained)

Data model (359 leaves → 158 active + 201 inactive, 26 layers/11 families,
13 texture roles), exact SRMF/Scatter/micro-mask channel contract and per-texel
metallic/fuzz/MFP shading, final 9-face/11-body key resolution with explicit
override/unresolved/Cavity_Chest handling remain PASS from rounds 38–39/40.
No change in this re-audit.

## G4-4 — FAIL (authored eye colour/normal now wired; remaining channels still missing)

Round55 wires **local authored DCC eye maps** into opt-in eye-refined-v55 tiles:

- Left/right **2048² RGBA DCC Eye Bake basecolour** (sha `f1d8a057…` /
  `e31d3622…`) now feeds `t_eye_albedo`; replaces procedural iris/sclera
  colour. Provenance verified against the two supplied receipts and the
  official `Out_BaseColor` of `TGI_Eye_Sclera_sRGB`.
- **1024² adapted normal** (both sides sha `bacd7d5a…`) now feeds optional
  `t_eye_normal` (strength 0.35); its measured effect is 1 px >6 (max 35) —
  sub-threshold.
- Numeric 1280 neutral: old sclera-like 169→6 (lit-right 140→5, shadow-left
  29→1); iris-detail HF lit 7.27→8.02 / shadow 6.82→7.35; lid/catchlight gates
  still met. Pixel diff v40→v55 base 2,090 px >6 (both eyes only). These close
  the **no authored iris/eye colour** and (approximate) **eye normal** gaps.

### Old eye-band-v2 sclera threshold: retired as superseded

The old eye-band-v2 `sclera-like` classifier assumes the prior cool-white
procedural sclera. Genuine authored pink/veined sclera evaluates at 6/1/5 and
**is not a G4-4 failure**. This audit records that gate as superseded by the
authored look; no fabricated desaturation or luma reversal is wanted. There is
still **no replacement matched-UE colour metric/threshold**, so authored-eye
colour parity is not independently proven either.

### Remaining exact blockers (G4-4 still FAIL)

1. **No authored eye SRMF/roughness/metallic/fuzz map** — analytic cornea/sclera
   specular only; no roughness channel.
2. Eye normal is a **source-derived approximation** (`T_EyeSclera_N` +
   `T_Iris_F_N` 0.30 mix), orientation not ground-truth checked, 1 px effect;
   no UE-baked eye normal ground truth.
3. **No teeth SRMF**; teeth still neutral dielectric SRMF.
4. **No per-texel face SRMF/Scatter** path (MFP only luminance-scales scalar
   scatter; chroma partial), no authored face normal beyond base override path,
   micro masks/microdetail not shaded.
5. **146/158 active look fields unconsumed** (eyes/teeth/nails/regional makeup
   etc.), preview consumes 12/158.
6. **No final board showing real supplied channels for every final surface and
   no fail-closed hero-output gate on missing-channel warnings.**
7. Local DCC maps are **licensed local-only** files (not committed) — no
   distributable release claim.

**Smallest remaining:** close the missing supplied channels (eye SRMF/
roughness/metal/fuzz, teeth SRMF, per-texel face SRMF/Scatter and micro masks),
obtain UE-baked normal ground truth, produce the all-surface supplied-channel
receipt/fail-closed hero gate, and resolve the local-only licence for
distribution. Eye basecolour is now real; do not use the retired old sclera
count as a blocker.

## Verification limits

Round55 evidence is checked-in [face-skin-round55-authored-eye-maps.md](../research/face-skin-round55-authored-eye-maps.md)
and reports; this audit did not rerun G4 suites. Round55 reports prior tests
13 passed before final tiny strength revert; no new gate audit claim.
Digest: [G4-look-r55-tree-digest.txt](logs/G4-look-r55-tree-digest.txt).
