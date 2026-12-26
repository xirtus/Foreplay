# G5 — Groom / garment / cloth / material — round 83 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T13:24:12Z; recorded 13:33:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** G5-1 PASS; G5-2 FAIL, G5-3 FAIL, G5-4 FAIL. No G5 candidate; no G6.
- **Snapshot:** HEAD `611076fa498aedc10836854eab3a536ec25d243b`
  ("Round 83: Player runtime consumes persisted contact correction (hair + available cloth)"),
  clean-tree digest
  `9ba8ea7ea3e9761beffd0b3b03404be17956e53e6d93cdab86259ffa6b99211b`
  at 13:24:44Z (5,703 files / 995,369,085 B). Prior:
  [round 80](G5-groom-cloth-receipt-round80.md).

## G5-1 — PASS (retained)

All three MC reference grooms authenticate with full source counts (281,867
strands/3,380 guides/11,475,378 vertices) and rendered assembled.

## G5-2 — FAIL (unchanged)

Real Studio-seat cards persist (68,005 strands/715 pgdraw guide IDs; 8,564
quads; geometry f2f5b33f…; atlas8962f7d0… r20; 5mm; melanin.55; redness1.0).
Round70 connected-hole metric fails: front 11 holes/689px vs strands3/75;
profile36/6,145 vs22/2,272 (largest2,959 vs623); cross/wider variants worse.
XPBD state16 guides/288 particles persisted/re-injected but example-only, not
Studio render path. a*8.90 vs13.81, spec6.74 vs7.58. See round79 receipt.

## G5-3 — FAIL (unchanged)

Second-shape static121/121, seam .36→.992mm passes, but frame0 area ratios
.771–1.199 fail predeclared .80; gravity114/121,13 flips; shoulder33/121.

## G5-4 — FAIL (runtime consumption now real, but coverage incomplete and proxy)

Rounds80–83 accepted progress:

- **Round80:** restored full predeclared **1000-strand sample (44,838 control
  points)** and added all Head primitives (eyes/teeth/cartilage); same frozen
  .25mm correction still passes rest/pose9/neck: after deep0, worst
  +.1916/.1917 mm, roots .0001 mm, cloth deep0/worst+.2485 mm. The earlier
  100-strand and omitted-surface gaps are closed.
- **Round81:** production ContactCorrectionReceipt hook; LOD-contact checks at
  rest/pose9/neck × Hero/Near/Crowd/Impostor using representative
  **1000/500/250/0** samples pass after correction (deep0), but these are
  density proxies, not actual budgets 68,005/34,002/17,001/0.
- **Round82:** optional `contact_correction` persisted in `GroomReceipt`;
  Editor source-intake applies **124 hair +1000 root offsets to 68,005
  strands** and all **459 cloth offsets across top+shorts**; save/reopen/preview
  logs tested (1 pass).
- **Round83:** Player `PortablePersonaScene` loads the persisted receipt:
  hair Hero 68,005 gets 124 point+1000 root offsets; cloth playback (top draw)
  applies **300 offsets**; 2 Player contact tests passed (reported).

**Still FAIL — exact remaining**

1. **Player applies only 300 of 459 cloth offsets**; **159 shorts offsets are
   skipped** (reported, not silent). Only the top cloth draw has playback
   correction; Editor preview applies all459 but live Player does not.
2. **Player hair contact is verified only at Hero 68,005**; no Player contact
   test at Near/Crowd/Impostor actual budgets. Round81 tier samples are
   representative (1000/500/250/0), not actual budgets.
3. **Normal-sign nearest-triangle proxy**, not watertight parity (root sign
   flips11/1000); no combined hair+cloth pair intersection; no broader pose/
   clip sweep beyond rest/pose9/neck; no watertight-parity acceptance.
4. G7-2 round59 Player four-tier groom-budget LOD covers neutral-rest
   **silhouette no-pop** only, not contact; it does not close these gaps.

**Smallest remaining:** apply the remaining159 shorts cloth offsets in live
Player, verify hair contact at actual Near/Crowd/Impostor budgets, and close/
agree proxy parity, combined hair+cloth pair and broader pose coverage.

## Limits

Round83 evidence is checked-in rounds80–83 reports and code review; no G5
suites rerun. Reports: hair_contact_probe3 pass R80, LOD-contact pass R81,
document preview1 pass R82, Player contact2 pass R83. G6 remains2/4; G7
round59 candidate PASS4/4; no G5 candidate; no G6.
Digest: [G5-groom-cloth-r83-tree-digest.txt](logs/G5-groom-cloth-r83-tree-digest.txt).

**Round 84 note (uncommitted, not re-audited):** actual LOD budgets generated
(68,005/34,002/17,001/0; deterministic ~1000-strand subset): hair deep 57/38/115
rest hero/near/crowd, worst −4.8715/−7.7260/−7.4518 mm, root 0.2816/0.2909/0.2720
mm; after same 0.25mm point push deep=0, worst≈+0.25mm. pose9/neck/forearm
similar (forearm == rest contact stats). Hair↔cloth pair proxy rest hero:
44,838 pts vs 17,304 cloth tris, nearest 52.4925mm, 0 within 0.5mm.
Sampling/normal-sign proxy limits remain; G5-4 FAIL.
