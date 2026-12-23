# G5 — Groom / garment / cloth / material — round 42 re-audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-22T02:08:10Z; recorded 02:19:00Z.
- **Result:** **FAIL — 0 PASS / 4 FAIL (partial evidence only).** No candidate.
- **Snapshot:** HEAD `c62278bca656f3764aadaa02287d630257111029` (round-41 commit),
  clean-tree digest
  `7281e121a780e2196d9bd9f6d235280390fcdc6b324d62172485b90ef2482dda`
  at 02:18:49Z (4,843 files / 861,851,229 B). Round-42 uncommitted WIP excluded.
  Prior: [round 41 note](G5-groom-cloth-receipt-round41.md).

## G5-1 — FAIL (count auth now done; all-three full-count render still blocked)

Round-41 script `verify_g5_groom_full_counts.py` recomputed per-strand data
from the C++ dump and all checks passed:

| groom | strands | guides | vertices | guide vertices |
| --- | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | 54,911 |
| HighPonytail | 101,071 | 1,578 | 2,657,543 | 34,991 |
| MessyWavy | 68,005 | 715 | 3,115,191 | 9,279 |
| **total** | **281,867** | **3,380** | **11,475,378** | **99,181** |

One full-follower assembled capture exists: MessyWavy **68,005 curves**
(512² 118,643 B, Studio). Updo/HighPonytail still have no `.pgbind`/`.pgdraw`
packet. The round-42 clay full-count path reached the G5 block, then **failed
on Updo**: `persona_hero_strand_bg` buffer binding range **1,610,612,736**
exceeds `max_*_buffer_binding_size` **1,073,741,824**. No `g5-full-*` output.
A fixed 42b rerun started but was still pre-G5 at wrap.

**Smallest gap:** fix the >1 GiB hero-strand buffer (split/chunk the binding)
and render all three full-follower grooms assembled.

## G5-2 — FAIL (one packet persists; no cards/LOD/physics)

One MessyWavy `.pgbind`/`.pgdraw` packet persists/reopens through
CharacterDocument (existing grooms tests cover serde, save/open and undo).
It stores widths, per-strand tint and geometry. **No cards, no strand LOD, no
physics fields** in the packet; round-24 subdiv is transient; StrandToCardBaker
is separate. No no-hole/bald-strip re-validation.

**Smallest gap:** add persisted cards/LOD/physics fields to the packet and
reopen-test it with a fixed-camera no-hole check.

## G5-3 — FAIL (second-shape WIP only; no cloth settlement)

Round-41 second-shape work: `build.muscle_mass=1.0` on Tina via the public
direct evaluator moved **32,334 body vertices**, max displacement
**0.028564823791384697 m**; baseline-top max shift 0.01395909208804369 m, G1-top
max shift 0.014247341081500053 m. Thresholds declared before measurement
(0.20 mm, 0 overlap, 0 flips, area [0.80,1.35], max edge 1.1, seam 1.0 mm),
but **no cloth settlement was run on shape2**. Player body_controls rejects
Tina's non-MHR GLB; direct evaluator used.

Cloth arrays remain verified: **60,196 vertices / 106,891 triangles**, 18
render patterns, geometry/material refs. `CA_Casual_M_Outfit` all 4 LODs
`simPatterns=0`. One-shape original clip 121/121 passes; synthetic shoulder
clip still fails (best 33/121 failures, 33 flips; round22 35/121).

**Smallest gap:** run/settle the accepted garment on the prepared shape2 with
the predeclared thresholds and record the result.

## G5-4 — FAIL (hair-only front LOD IoU only)

Round-41 hair-only front LOD continuity: masks LOD0 **35,362**, LOD1
**35,260**; intersection 34,886 / union 35,736; symmetric difference **850**;
**IoU 0.976214**; bbox shift [0,0,−1,0] px. Still FAIL: one neutral front
pose only, hair only (no cloth), Studio-only LOD0/1 (Player already 1 subdiv);
no intersection tolerance, combined hair+cloth pose stability, multi-pose or
silhouette identity acceptance. Targeted test compile had not returned at
round-41 wrap.

**Smallest gap:** run a fixed pose/LOD sweep on the assembled character with a
predeclared intersection tolerance and silhouette continuity.

## Limits

No heavy fixtures/renders re-run by this audit; evidence is round-41 output
plus round-42 logs (count-auth JSON, MessyWavy capture, shape2 evaluation,
hair-LOD probe, failed clay-r42.log). Round-42 uncommitted fix/rerun is in
progress and not included in the snapshot digest. No G5 candidate; no G6.
Digest: [G5-groom-cloth-r42-tree-digest.txt](logs/G5-groom-cloth-r42-tree-digest.txt).
