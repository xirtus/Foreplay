# G5 — Groom / garment / cloth / material — round 43 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T02:45:50Z; recorded 02:50:00Z.
- **Result:** **G5 still FAIL — 1 PASS / 3 FAIL.** **G5-1 now PASS**; G5-2,
  G5-3, G5-4 FAIL. No candidate; no G6.
- **Snapshot:** HEAD `93d6a32db1ba98b9c142509373fcbfcdacf4fa2d` (includes
  round-42 G5 commit `62cf79d4`), clean-tree digest
  `32609f0d5e48afed161c61870e674e2d1ef5d0ddf462f43d7dfaf5020eba12f6`
  at 02:46:56Z (4,995 files / 878,686,235 B). Four unrelated dirty files
  excluded. Prior: [round 42](G5-groom-cloth-receipt-round42.md).

## G5-1 — PASS (count auth + all-three full-follower assembled renders)

`verify_g5_groom_full_counts.py` authenticates every per-strand record from
the C++ dump: vertex-count sum, guide flag, group index, manifest bytes/hash.
All checks pass:

| groom | strands | guides | vertices | guide vertices |
| --- | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | 54,911 |
| HighPonytail | 101,071 | 1,578 | 2,657,543 | 34,991 |
| MessyWavy | 68,005 | 715 | 3,115,191 | 9,279 |
| **total** | **281,867** | **3,380** | **11,475,378** | **99,181** |

All three **full-follower** grooms now render in full-body clay assembly
(`load_groom_full_strands`, subdiv=1; subdiv=2 hit the 1 GiB Updo buffer):
Updo 112,791; High 101,071; MessyWavy 68,005. Board
`g5-full-three-groom-fullbody-board.png` 1920×960, 715,282 B, sha
`0c9afc1e…`; individual PNGs 232,032 / 241,289 / 244,869 B with sha
`e25d0e7b…` / `076e9505…` / `f62aa138…`; `clay-r42b.log` lines 239–246,
example exit 0. Full follower counts, not guide subset. The prior guide-only
right-scalp sparse look is filled (visual; no formal hole metric claimed).

## G5-2 — FAIL (no cards/LOD/physics persistence or hole metric)

One MessyWavy `.pgbind`/`.pgdraw` packet persists/reopens through
CharacterDocument (serde + save/open + undo tests) storing width, per-strand
tint and geometry. Still no cards, no strand LOD, no physics fields in the
packet; round-24 subdiv is a transient Studio option; StrandToCardBaker is
separate. No reopen evidence for those fields and no formal no-hole/bald-strip
metric.

**Smallest gap:** add one persisted cards/LOD/physics field set + reopen test,
plus a fixed-camera hole metric.

## G5-3 — FAIL (no two-body-shape cloth settlement)

Round-42 second-shape attachments/shift WIP only; **no cloth settlement was
run on shape2** (static gate timed out per commit message). Muscle-mass 1.0
moved 32,334 body verts, max 0.0285648 m; baseline/G1 top shifts
0.0139591/0.0142473 m. Thresholds were predeclared but no two-shape result
satisfies them. Cloth arrays remain verified (60,196 vertices / 106,891
triangles; `CA_Casual_M_Outfit` all 4 LODs simPatterns=0); one-shape 121/121
passes, synthetic shoulder clip still 33/121 fail.

**Smallest gap:** run/settle the accepted garment on prepared shape2 under the
predeclared thresholds and record the receipt.

## G5-4 — FAIL (hair-only front IoU evidence only)

Hair-only fixed neutral front Studio LOD0 (subdiv2) vs LOD1 (subdiv1):
masks 35,362 / 35,260; intersection 34,886 / union 35,736; diff 850;
IoU **0.976214**; bbox shift [0,0,−1,0]. Still no combined hair+cloth pose
stability, intersection tolerance, multi-pose/profile, or silhouette-identity
LOD continuity; earlier test compile had not returned.

**Smallest gap:** run a fixed pose/LOD sweep on the assembled character with
predeclared intersection tolerance and silhouette continuity.

## Limits

No heavy fixtures/renders re-run; evidence read from round-42 commit output/log
and round-41 evidence. G5-1 accepted from authenticated counts and rendered
full-follower boards; no formal hole metric claimed for G5-2. Digest:
[G5-groom-cloth-r43-tree-digest.txt](logs/G5-groom-cloth-r43-tree-digest.txt).
