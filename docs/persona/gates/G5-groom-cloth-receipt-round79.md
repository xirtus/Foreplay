# G5 — Groom / garment / cloth / material — round 79 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T12:26:07Z; recorded 12:36:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** G5-1 PASS; G5-2 FAIL, G5-3 FAIL, G5-4 FAIL. No G5 candidate; no G6.
- **Snapshot:** HEAD `beb80e59cb1f2a16fbf422f6a0eabd32badcd19e`
  ("Round 78: in-memory contact correction fit passes G5-4 rest contract"),
  clean-tree digest
  `7d41eedc96c972cf03d8749427e01e5a1567a3c5c79938834dd44685decff123`
  at 12:26:56Z (5,624 files / 966,108,237 B). Four unrelated dirty files
  excluded. Prior: [round 70](G5-groom-cloth-receipt-round70.md).

## G5-1 — PASS (retained)

All three MC Tina grooms authenticate with full source counts (281,867
strands/3,380 guides/11,475,378 vertices) and rendered in assembled clay.

## G5-2 — FAIL (card hole metric fails; XPBD state persists but example-only)

- Real Studio-seat **68,005 strands / 715 guide IDs from pgdraw** cards exist
  and persist: 8,564 quads, 4×4 atlas, geometry `f2f5b33f…`, strand-derived
  atlas `8962f7d0…` (dilation20), `card_width_mm=5.0`, `card_melanin=.55`,
  `card_redness=1.0`, provenance `strand_to_card_baker_derived`, guide ids;
  reopen tests 4 pass. Width/colour are explicit authored defaults, not
  source-recovered.
- **Round70 connected-hole/bald-strip metric fails** (mask = diff from no-hair
  baseline >8; holes ≥20 px): cards front **11 holes / 689 px** vs strands
  3 / 75; profile **36 / 6,145** vs strands 22 / 2,272; largest profile hole
  2,959 vs 623. Profile visibly has bald strips through the ponytail. Wider
  and cross-card variants worsen front holes and were rejected; reverted to
  5 mm non-cross `f2f5b33f…`. (Round69 raw mask 30,497/hairline67/97 vs strand
  target 35,459/63; hole-metric raw-diff mask 29,004/hairline47; a*8.90 vs
  13.81, spec6.74 vs7.58, L21.93 vs23.42, chroma22.78 vs23.69.)
- Round70–73 full XPBD state: 16 guide strands / 288 particles / 13,824 B
  state sha `b8f02459…` persisted and re-injected on reopen (one more GPU step
  → `852cae03…`; tests 4 pass). But consumer is **example-only, not Studio/
  render path** and only 16 guide strands.
- **Still FAIL:** connected-hole/bald-strip proof fails; physics state not
  consumed by Studio/Player; a*/spec/L remain short of strand target.

**Smallest remaining:** consume XPBD state in the Studio/Player render path and
reach no-hole coverage at front+profile (currently 11/689 and 36/6,145 px;
mask/spec/a* short), then re-audit G5-2.

## G5-3 — FAIL (unchanged since round 44/75)

Second-shape static G1 121/121 accepted, seam `.36`→0.992 mm PASS, but frame0
area ratios .771–1.199 fail the predeclared .80 threshold; seam-only/+area/
+strain variants fail; gravity-on partial 114/121, 13 flips; synthetic
shoulder 33/121 fail. No completed gravity/zero-flip pass.

## G5-4 — FAIL (rest-contact contract passes only in-memory rest proxy)

Round77 predeclared `G5-4-tolerance-contract-round77.json`: hair penetration
>0.5 mm fraction≤0.5 %, worst≤1.0 mm, root anchor≤0.05 mm, cloth >0.5 mm
fraction≤0.5 %, worst≤1.0 mm.

- Round77 initial: hair 5 behind/3 deep (.0664 %), worst −1.0257 mm; root
  .1801 mm; cloth 134 deep (1.195 %), worst −1.7240 mm → FAIL.
- Round78 **in-memory correction fit** (0.25 mm outward margin) on the same
  sample (100 evenly sampled strands of 68,005; 4,515 control points; all
  11,216 top+shorts vertices; head+body 108,820 tris; normal-sign proxy):
  hair deep 3→**0**, worst −1.0257→**+0.2500 mm**; root .1801→**.0001 mm**;
  cloth deep 134→**0**, worst −1.7240→**+.2488 mm**. All predeclared **rest**
  thresholds pass. Fit pushed 10 hair control points (max 1.2757 mm) and 459
  cloth vertices (max1.974 mm), roots snapped100/100. Test
  `mc_tina_rest_pose_contact_correction_fit_passes_same_contract` passes;
  report: hair_contact_probe 2 passed / 24.22 s.
- **Still FAIL:** corrections are **in-memory only** — authored groom/sidecar/
  GLB unchanged; rest-pose raw accessor positions only, no skinning/morph;
  nearest-triangle normal-sign proxy not parity; excludes eyes/teeth/cartilage;
  only 100 of 68,005 strands sampled; **no posed or LOD recheck**, no combined
  hair+cloth pair intersection, no attachment stability across pose changes.

**Does G7-2 make G5-4 pass? No.** Round59 G7-2 supplies actual Player
1280×720 FOV60 Metal captures for four groom-budget tiers on one neutral rest
pose with no silhouette pop; it is **hair-only groom-budget LOD**, not cloth
LOD and not posed attachment/contact evidence. It cannot cover G5-4's posed
stability/combined-intersection requirement.

**Smallest remaining:** persist/apply the contact correction into actual
authored assets/runtime; re-run the contract at posed/clip states and combined
hair+cloth-body intersection with a LOD recheck, covering more than100 strands;
show posed attachment stability. Rest-only pass is insufficient.

## Limits

Round79 evidence is checked-in round70–78 reports/probes and code review; no
G5 suites rerun by this audit. G7-2 round59 candidate PASS4/4 is separate
Player LOD evidence; G6 remains2/4; no G5 candidate; no G6.
Digest: [G5-groom-cloth-r79-tree-digest.txt](logs/G5-groom-cloth-r79-tree-digest.txt).

**Round 79 note (uncommitted, not re-audited):** posed GLB-skinned contact probe
(pose9 TurnRig head turn, neck clip 0.6s): same frozen thresholds, before
correction hair deep 3 / worst −1.0262 (pose9) or −1.0265 (neck) mm, root
0.1801/0.1760, cloth deep 134/135; after same 0.25mm fit 0/deep, worst
+0.2500, root 0.0001, cloth 0/0. So posed states match rest. Still proxy, no
new LOD measurement, G5-4 FAIL. See research/g5-4-posed-contact-round79.md.
