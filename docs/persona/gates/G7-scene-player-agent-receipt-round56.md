# G7 — Scene / Player / Agent — round 56 criterion-clarification receipt

- **Spec:** [super-persona.md §5 G7](../super-persona.md#g7--scene--player--agent).
- **Attempted:** 2026-12-22T08:12:21Z; recorded 08:18:00Z.
- **Result:** **G7 still FAIL — 3 PASS / 1 FAIL** (gate unchanged). G7-1 PASS, G7-3 PASS, G7-4 PASS; G7-2 FAIL. No candidate; no G8. G6 remains FAIL 2/4.
- **Snapshot:** HEAD `1aedb582e24f1346a5d8605da147e1e6a0f750a4`, clean-tree digest `ca13976cd89b38235b79ea31cf9e54ff9129cf6a025fb897119c10fd20875021` at 08:12:52Z (5,392 files / 941,235,697 B). Six unrelated dirty files excluded. Prior: [round 54](G7-scene-player-agent-receipt-round54.md).
- **G7-2 criteria:** [G7-2-acceptance-criteria.md](G7-2-acceptance-criteria.md).

## G7-1 / G7-3 / G7-4 — PASS (retained)

- G7-1: full Studio placement→save/reopen→delete+undo→Player reload lifecycle proof.
- G7-3: UDP loopback SuperPersona OSC using shared selection token and same
  CAS/facade; stale/wrong-token rejects; Studio-visible undo proof.
- G7-4: provider capability grant/revoke before transport + fresh-process
  mid-job restart reconciliation/no duplicate cost/no token logging.

## G7-2 — FAIL (criterion clarified; actual-distance evidence still absent)

**Ruling:** a predeclared, distance-scaled no-visible-gap comparison **can
suffice**, and **shared non-groom draws are allowed**. G7-2 says transitions
must *preserve* identity, skin, groom and cloth with no visible gap; it does
**not** require a separate alternate body/cloth mesh or impostor billboard.
At least one genuine tier-differentiated delta must exist — the measured
authored-groom budget ladder (68,005→34,002→17,001→0 curves; segments
6,094,372→3,047,218→1,523,620→0) satisfies that. Shared body/skin/cloth/tissue
draws must be reported as invariant, not counted as LOD reduction.

**Required evidence (full contract in [G7-2-acceptance-criteria.md](G7-2-acceptance-criteria.md)):**

1. generic published-revision Player path and actual distance thresholds
   (`<6 / <18 / <45 / ≥45 m`), tier assignment at both sides of boundaries;
2. per-tier actual delta (groom budget/segments/bytes) plus invariant proof
   for shared body/skin/cloth/tissue draws and revision/controls/cloth state;
3. a **machine-readable tolerance contract committed before capture**: actual
   shipping resolution/FOV/camera, same-frame adjacent-tier comparisons at
   actual tier distances and boundary distances, numeric per-tier thresholds
   for full-character silhouette IoU/symmetric difference, uncovered gap/hole
   pixels, non-LOD color delta and boundary-crossing pop;
4. **GPU** no-visible-gap receipts (CPU SoftwareFallback fills clear colour and
   does not rasterize Persona; headless defaults HeroLod0 — report only);
5. not acceptable: current fixed 512² close-view only, hair-mask IoU
   .904/.818/0 vs hero with **no declared tolerance**, no actual-distance
   comparison, no boundary-pop test.

Suggested contract defaults (proposal, not a spec number): silhouette IoU ≥.99
vs previous tier at nearest utility distance; no connected uncovered hole
>2×2 px at shipping viewport and total hole area ≤.05% character mask; no
>8/255 channel change outside hair/LOD region; no boundary-crossing
cluster >2×2 px. Thresholds must be predeclared and applied symmetrically.

**Smallest remaining:** produce the predeclared actual-distance GPU capture
and metric receipt above; do not block on body/cloth alternate meshes or an
impostor proxy unless the distance evidence shows a visible hole that requires
one.

## Limits

Round56 is criterion clarification only: no new captures, no suite rerun.
Current statuses remain from the round54 evidence review. No G7 candidate; no G8.
Digest: [G7-scene-player-agent-r56-tree-digest.txt](logs/G7-scene-player-agent-r56-tree-digest.txt).
