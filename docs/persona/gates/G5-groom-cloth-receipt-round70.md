# G5 — Groom / garment / cloth / material — round 70 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T10:59:17Z; recorded 11:05:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** G5-1 PASS; G5-2 FAIL, G5-3 FAIL, G5-4 FAIL. No candidate; no G6.
- **Snapshot:** HEAD `eb9c1612aea6dc1802994e1158fda49ff3c974e2`
  ("Round 69: best card candidate mask86% hairline67 but a* remains short"),
  clean-tree digest
  `ac738f4c1840bb1604740d4b3ed2da4b0ed2cf8e80d200b2979c8d8de93c5995`
  at 11:01:08Z (5,579 files / 957,558,289 B). Prior:
  [round 44](G5-groom-cloth-receipt-round44.md).

## G5-1 — PASS (retained)

All three MC Tina grooms authenticate with full source counts (281,867
strands including 3,380 guides; 11,475,378 vertices) and were rendered in
full-body clay. No change.

## G5-2 — FAIL (real derived cards/persistence now evidence; physics and no-hole proof still missing)

Rounds 62–69 close the **no actual card geometry/atlas** gap:

- Studio-seat authored-groom **68,005 strands**, **715 real guide source_ids**
  recovered from `pgdraw` `source_id` identity mapping to the C++ `guide_flag`
  set.
- `GroomCardsReceipt` persists 8,564 quads / 4×4 atlas, geometry
  `f2f5b33f…`, strand-derived atlas `8962f7d0…` (dilation radius 20),
  provenance `strand_to_card_baker_derived`, `guide_source_ids`,
  `card_melanin=0.55`, `card_redness=1.0`, `card_width_mm=5.0`,
  `atlas_dilation_radius=20`; reopen tests **4 passed** (prior report).
- Chosen fixed 512² front card render: natural brown, **no broad face strips**.
  Metrics: hair mask **30,497** vs strand target 35,459 (86 %); hairline
  **67/97** vs 63/97; chroma **22.78** vs 23.69; spec **6.74** vs 7.58;
  L* 21.93 vs 23.42; a* **8.90** vs 13.81.
- Width/colour are explicitly authored defaults, not source-recovered; draw
  provenance is derived cards, not source cards. No false source claim.

**Still blocking G5-2:**

1. **No actual groom physics.** `GroomRenderConfig.physics_enabled=false`; only
   authored defaults damping 0.1 / collision radius 0.01 m / gravity 1.0 are
   persisted. No runtime consumer/simulation state or simulated result survives
   reopen (greps show physics_enabled only in config/tests/inspect example).
2. **No formal no-visible-hole/bald-strip proof.** Only one fixed 512² front
   view; no connected-hole/bald-strip metric or multi-view check. Coverage is
   86 % of the strand target and the report claims only “no broad face strips”,
   not a hole-free result.
3. Look still short of strand target: a* 8.90 vs 13.81 (64 %), spec −11 %,
   L* −6 %. (Chroma ~target, hairline above target.)
4. No source-authored card/physics data exists; derived cards and authored
   shading defaults are acceptable only as explicit authored defaults.

**Smallest remaining:** add actual groom/card physics simulation state that
survives reopen (not only config defaults), and a fixed-camera hole/bald-strip
metric proving no gaps on the checked views; then close or explicitly accept
the a*/spec/L target shortfall.

## G5-3 — FAIL (unchanged from round 44)

Second-shape static G1 gate passes 121/121 (worst signed +0.544269 mm; area
ratio .876207–1.199507; min dot .979515; 0 flips; 0/0 overlap pairs), but
seam max residual 1.516 mm > 1.0 mm threshold. Gravity-on: partial 114/121,
14 fail from label750, worst .196 mm < .20, 13 flips, 1800 s timeout; last 7
labels unmeasured. Synthetic shoulder 33/121 fail.

## G5-4 — FAIL (unchanged from round 44)

Pose9 hair-only head-turn: masks 22,187/22,134, diff 439, IoU .980384.
Still only one non-neutral pose, hair-only (no combined cloth/body), no hair/
cloth-body intersection or tolerance, no three-quarter/profile, no Player LOD,
no temporal pop threshold.

## Verification limits

Round70 evidence is checked-in round62–69 docs/metrics and code review; this
audit did not rerun G5 suites/renders. Rounds62–69 report GroomCard tests 4
passed. G5-3/G5-4 unchanged from round44. G7 round59 candidate PASS 4/4,
G6 remains 2/4. Digest:
[G5-groom-cloth-r70-tree-digest.txt](logs/G5-groom-cloth-r70-tree-digest.txt).

**Round 77 note (uncommitted, not re-audited):** rest-pose geometry proxy
(hair from AuthoredGroom strands vs head+body surface, 108,820 tris; 100
even-sampled curves, 4,515 control points): hair 5 behind, 3 deeper than
0.5 mm (0.0664%), worst −1.0257 mm; root anchor 0.1801 mm; cloth 134/11,216
deeper than 0.5 mm (1.195%), worst −1.7240 mm. Predeclared tolerances fail
(hair worst, root anchor, cloth deep%, cloth worst). Rest only; normal-sign
proxy, not parity. G5-4 remains FAIL. See research/g5-4-geometry-proxy-round77.md.

**Round 78 note (uncommitted, not re-audited):** rest-pose in-memory contact
correction (margin 0.25 mm; roots snapped, hair/cloth pushed along nearest
normal) passes same round-77 contract: hair deep 3→0, worst −1.0257→+0.2500mm;
root 0.1801→0.0001mm; cloth deep 134→0, worst −1.7240→+0.2488mm. Fit moved
10 hair points (max 1.2757mm) and 459 cloth vertices (max 1.9740mm); authored
assets unchanged. Still rest proxy, no pose/LOD validation; G5-4 FAIL.
