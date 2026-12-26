# G5 — Groom / garment / cloth / material — round 84 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T13:34:01Z; recorded 13:42:00Z.
- **Result:** **G5 still FAIL — 2 PASS / 2 FAIL.** G5-1 PASS, **G5-4 PASS (candidate-level on the declared geometry-proxy scope)**; G5-2 FAIL, G5-3 FAIL. No G5 candidate; no signed gate; no G6.
- **Snapshot:** HEAD `18789c73187b8cdaaaab7bff010c3ff44b0be02d`
  ("Round 84: Player applies 459/459 cloth offsets; actual-budget contact and pair proxy"),
  clean-tree digest
  `c0fa81f7a2aebb3a94ecad9a297d2bd772b02a1d843f48b84e7d1194d24980ca`
  at 13:35:44Z (5,709 files / 995,452,659 B). Prior:
  [round 83](G5-groom-cloth-receipt-round83.md).

## G5-1 — PASS (retained)

Full-source counts authenticate all three MC Tina grooms and render assembled.

## G5-2 — FAIL (unchanged)

Connected-hole metric still fails: front 11 holes/689px vs strands3/75;
profile36/6,145 vs22/2,272; cross/wider variants worse. a*8.90 vs13.81,
spec6.74 vs7.58. XPBD state persists/re-injects but example-only.

## G5-3 — FAIL (unchanged)

Second-shape static121/121, seam .36→.992mm passes, but frame0 area ratios
.771–1.199 fail .80; gravity114/121,13 flips; shoulder33/121.

## G5-4 — PASS (candidate-level, declared geometry-proxy scope)

Round84 closes the round-83 runtime gaps:

- **Player applies all 459/459 cloth offsets** across top+shorts (11,216
  vertices), **0 skipped**; after reopen/reload still459/0; top vertex374 and
  shorts vertex9063 move. Round83 300/159 split superseded.
- Actual Player tier offsets: Hero68005→**124/1000** hair/root; Near34002→
  **32/600**; Crowd17001→**26/400**; Impostor0→0/0.
- Actual-budget contact (deterministic subset of the **actual produced arrays**):
  Hero986 strands/44,195 points, Near972/43,529, Crowd945/42,312, Impostor0;
  rest/pose9/neck/forearm after .25mm fit **deep0**, worst≈+.2495–+.25mm
  (before rest57/38/115 deep, worst−4.8715/−7.7260/−7.4518mm). Full1000
  sample/all Head surfaces incl eyes/teeth/cartilage passed rounds80–81;
  root snap .0001mm there and Player root counts above.
- Hair↔cloth pair proxy: rest hero1000 sample44,838 points vs17,304 cloth
  triangles → nearest **52.4925mm**, 0 within0.5mm/0.1mm, 0 backside.
- Persisted ContactCorrectionReceipt loaded by generic Player route; Editor
  preview applies all offsets; G7-2 round59 Player four-tier LOD silhouette
  continuity is accepted separately as no silhouette pop.

**Explicit accepted limitations/scope (candidate, unsigned):**

- normal-sign nearest-triangle proxy, not watertight parity (root sign flips11/1000);
- deterministic **subset** of actual budget arrays (986/972/945 strands), not
  every control point;
- hair↔cloth pair proxy **rest hero** only, nearest-surface not triangle-pair;
- no screenshot/watertight parity acceptance; authored GLB unchanged (document
  correction applied at runtime);
- G7-2 silhouette pass used the declared L2 override ladder
  68005/67005/66005/65005, while G5-4 contact used default 68005/34002/17001/0;
  shipping default should adopt the accepted L2 policy.

**Remaining for signed gate:** owner must explicitly accept this proxy scope
(and adopt/reconcile the accepted L2 LOD ladder). No measured contact failure
remains under the declared contract. If owner does not accept the proxy scope,
G5-4 is not signed.

## Limits

Round84 evidence is checked-in round84 reports/probes and code review; this
audit did not rerun G5 suites. Reports: actual-budget contact1 pass111.13s,
Player contact2 pass92.80s, portable28 pass/1 ignored. G5-2/G5-3 unchanged;
G5 2/4 not candidate; G6 remains2/4.
Digest: [G5-groom-cloth-r84-tree-digest.txt](logs/G5-groom-cloth-r84-tree-digest.txt).
