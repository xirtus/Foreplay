# G5 — Groom / garment / cloth / material — round 40 audit receipt

- **Spec:** [super-persona.md §5 G5](../super-persona.md#g5--groom--garment--cloth--material).
- **Attempted:** 2026-12-21T23:16:13Z; recorded 23:22:00Z.
- **Result:** **FAIL — 0 PASS / 4 FAIL, partial evidence only.** No candidate.
- **Snapshot:** HEAD `0afa961f8a2a2a3354c147ed2102d82de7633012`,
  clean-tree digest
  `33b10a124151e41c06d9c2746bb9c390f0ab8bd0ba15bce4368c00c693727495`
  at 23:21:17Z (4,809 files / 859,582,001 B). Eight unrelated dirty files
  excluded. Receipt: [G5-groom-cloth-receipt.json](G5-groom-cloth-receipt.json).

## G5-1 — FAIL (full counts exist; no all-three assembled render)

The external UE C++ probe recorded all three grooms: **281,867 strands**
including **3,380 guides**, **11,475,378 vertices**, with per-strand vertex
counts, guide flags and groups authenticated against the dumps/manifest
([groom C++ findings](../mhpkg-groom-cpp-findings.md)). Guide-only boards show
all 3,380 guides for three alternative styles; a later diagnostic rendered all
68,005 MessyWavy strands. There is **no assembled-character render of all three
full-count grooms**; full-follower rendering is MessyWavy-only, and the
guide-only combined board shows right-scalp see-through/cheek curves. No single
checked test authenticates all per-strand counts directly.

**Smallest gap:** render all three full-count (follower) grooms in the
assembled character and record per-strand count/guide/group authentication.

## G5-2 — FAIL (no cards/LOD/physics/authored-colour reopen evidence)

Round-8 mapping covers source Width/Color/root-normal (zero-width/zero-colour
documented fallbacks; no recovered claim). But there is no reopen evidence for
cards, strand LODs, physics and authored colour. The guide boards explicitly
exclude hair cards, textures, clumping/collision/physics and dynamic
deformation, and show right-scalp see-through and cheek crossers. No
fixed-camera all-three no-hole/bald-strip validation exists.

**Smallest gap:** persist/reopen one authored groom packet carrying
cards/LOD/physics/authored colour, then capture fixed-camera assembled views
showing no holes/bald strips.

## G5-3 — FAIL (one-shape cloth gates pass; no two-shape settlement)

The cloth C++ probe verifies **60,196 render vertices / 106,891 triangles**,
18 render patterns, geometry/material references, and per-LOD `hasSim`.
`CA_Casual_M_Outfit` all 4 LODs report **simPatterns=0** (missing simulation
data, not simulated). The accepted top passes the original 121-frame
one-shape gate and gravity-on 121/121; the independent synthetic shoulder clip
still fails (best strain 33/121 fail, 33 flips; round-22 35/121 fail). No
two-body-shape settlement exists. Thresholds (0.20 mm clearance, area
[0.80,1.35], etc.) are recorded but no two-shape run satisfies them.
See [cloth research §13–22](../research/cloth-research.md).

**Smallest gap:** run/settle the accepted garment on a second body shape with
the predeclared thresholds and report the result (plus missing-sim LOD note).

## G5-4 — FAIL (no combined pose stability, intersection or LOD continuity proof)

Only isolated pieces exist: one groom root anchor moved 7.092 mm in a neck pose
and returned; Studio hair LOD1 compact halves segments with near-lossless
front-view metrics (both 68,005 curves), and is Studio-only. There is no
pose-change stability test for head/body cloth+hair attachments together, no
agreed tolerance for garment/hair-card intersections with the body (the
synthetic cloth shoulder failure remains), and no silhouette-pop/identity LOD
continuity evidence across views/poses.

**Smallest gap:** run a fixed pose/LOD sweep on one assembled character,
measure hair/cloth-body intersections against a predeclared tolerance, and
record silhouette continuity across LOD transitions.

## Limits of this audit

No heavy cloth/groom fixtures or renders were re-run; evidence is from existing
checked-in UE C++ probe findings, docs, receipts and code reads (heavy probes
are ignored/fixture-gated). No G5 candidate; no G6.

**Round 41 note (uncommitted, not re-audited):** bounded hair-only silhouette
check added in `crates/foreplay-editor/src/hair_lod_continuity.rs` using the
existing pinned round-24 LOD0/LOD1 512² front captures: hair masks 35,362 vs
35,260; intersection 34,886; union 35,736; symmetric difference 850; IoU
0.976214; bbox [96,49,410,431] → [96,49,409,431]. Still **G5-4 FAIL**: only
one fixed front pose, hair only (no cloth), no intersection/tolerance, no
multi-pose or Player LOD continuity. See
[research/g5-4-hair-lod-continuity.md](../research/g5-4-hair-lod-continuity.md).
