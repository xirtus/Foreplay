# G5 — Groom / garment / cloth / material — round 80 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T12:31:15Z; recorded 12:38:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** G5-1 PASS; G5-2 FAIL, G5-3 FAIL, G5-4 FAIL. No G5 candidate; no G6.
- **Snapshot:** HEAD `c0df942f29ec3d06a558962d3ef3fd538bb55939`
  ("Round 79: posed contact correction passes same rest thresholds at pose9 and neck"),
  clean-tree digest
  `d9efc9d2ef1e31580816c9ebab9be60a3d5de1fdc9e5e9b2aa3982f0340333ce`
  at 12:32:09Z (5,629 files / 969,795,849 B). Prior:
  [round 79](G5-groom-cloth-receipt-round79.md).

## G5-1 — PASS (retained)

All three MC Tina grooms authenticate with full source counts (281,867
strands/3,380 guides/11,475,378 vertices) and rendered assembled.

## G5-2 — FAIL (unchanged)

Real Studio-seat cards exist (68,005 strands / 715 pgdraw guide IDs; 8,564
quads; geometry f2f5b33f…; atlas 8962f7d0… r20; 5 mm; melanin .55; redness
1.0; persisted/4 reopen tests). But round70 connected-hole metric fails:
front **11 holes / 689 px** vs strands 3 / 75; profile **36 / 6,145** vs
22 / 2,272; largest profile hole 2,959 vs 623; broader/cross variants worse
(reverted). XPBD state (16 guide strands/288 particles/13,824 B) persists and
re-injects with next GPU step, but example-only/not Studio render path.
a* 8.90 vs 13.81, spec 6.74 vs 7.58. See round 79 receipt for full evidence.

## G5-3 — FAIL (unchanged)

Second-shape static G1 121/121; seam `.36`→.992 mm passes, but frame0 area
ratios .771–1.199 fail predeclared .80; gravity 114/121 with 13 flips;
synthetic shoulder 33/121 fail.

## G5-4 — FAIL (posed rest contract passes after an in-memory correction only)

Round79 skinned GLB geometry: TurnRig **pose9** head turn and **Persona neck
check 0.6 s** (neck_01 +15°), 100 strands / 4,515 control points, all 11,216
cloth verts, head+body 108,820 tris. Same frozen round77 contract, 0.25 mm
in-memory correction:

| state | before → after hair deep / worst / root / cloth deep / worst |
| --- | --- |
| rest (R78) | 3 →0 / −1.0257→+.2500 mm / .1801→.0001 mm /134→0 / −1.724→+.2488 mm |
| pose9 | 3→0 / −1.0262→+.2500 mm / .1801→.0001 mm /134→0 / −1.724→+.2487 mm |
| neck clip | 3→0 / −1.0265→+.2500 mm / .1760→.0001 mm /135→0 / −1.724→+.2469 mm |

Fit: 10 hair controls pushed (max ~1.276 mm), 100/100 roots snapped,
`hair_contact_probe` **3 passed** (92.78 s). All rest/pose thresholds pass.

**Still FAIL — exact remaining**

- **Corrections are in-memory/test-only**; authored groom/sidecar/GLB are
  unchanged and no runtime application path consumes the fit.
- **Sampling reduced from the contract's 1000 strands to 100** (4,515 points
  =1.47 % of 68,005) before measurement; thresholds unchanged. Limited
  coverage, not the full predeclared sample.
- **Normal-sign nearest-triangle proxy**, not watertight/parity; surface
  excludes **eyes/teeth/cartilage**.
- No **combined hair+cloth pair** intersection; only rest/pose9/neck states.
- **No contact at any LOD and no posed-LOD check.** G7-2 round59 Player
  1280×720 FOV60 four-tier groom-budget LOD proves neutral-rest silhouette
  no-pop only (hair; no cloth LOD); it cannot satisfy G5-4's contact or
  posed-LOD clauses.

**Smallest remaining:** persist/apply the correction in authored assets +
runtime, restore the predeclared 1000-strand sample, and measure contact/LOD
at posed states including combined hair+cloth-body intersection (cover
omitted surfaces or explicitly scope them). G7-2 LOD does not close G5-4.

## Limits

Round80 evidence is checked-in round79 report/probe and code review; no G5
suites rerun. Round79 reports hair_contact_probe 3 passed. G7-2 round59
candidate PASS4/4 remains separate; G6 remains2/4; no G5 candidate; no G6.
Digest: [G5-groom-cloth-r80-tree-digest.txt](logs/G5-groom-cloth-r80-tree-digest.txt).

**Round 82 note (uncommitted, not re-audited):** GroomReceipt gained optional
persisted `contact_correction` (ContactCorrectionReceipt; validated). Source
intake preview applies it to hair/roots via sampled-budget mapping and cloth
via top+shorts global vertex order; save→reopen→preview log test passed with
124 hair offsets + 1000 root offsets (68005 strands) and 459 cloth offsets
(11216 vertices). Live Player runtime not wired; proxy only. G5-4 still FAIL.
