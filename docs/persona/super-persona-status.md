# Super Persona status

**Snapshot:** 2026-12-21 **20:49 CST**, round-43 status refresh (after the
round-43 G5 re-audit). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL; no candidate. G5
round-43 re-audit: still FAIL — 1 PASS / 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3
FAIL, G5-4 FAIL; no candidate.** No G6–G8 receipt; no signed gate, parity or
release-clearance claim. **Keep current gate states; no G4 or G5 pass.**

**G5-1 now PASS** (count authentication + all-three full-follower assembled
renders). G5-2/G5-3/G5-4 remain the open G5 clauses; **G5 is not passed.**

## G5 round-43 re-audit receipt (current G5 gate record)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md) / [JSON](gates/G5-groom-cloth-receipt.json):
**G5 still FAIL — 1 PASS / 3 FAIL. G5-1 PASS; G5-2,G5-3,G5-4 FAIL. No
candidate; no G6.** Attempted 2026-12-22T02:45:50Z; recorded 02:50:00Z.
Snapshot HEAD `93d6a32…` (includes round42 G5 commit `62cf79d4`); clean-tree
digest `32609f0d…` at02:46:56Z (4,995 files / 878,686,235 B); four unrelated
dirty files excluded. Prior:
[round42](gates/G5-groom-cloth-receipt-round42.md) archived.

### G5-1 — PASS (count auth + all-three full-follower assembled renders)

`verify_g5_groom_full_counts.py` authenticates every per-strand record from the
C++ dump (vertex-count sum, guide flag, group index, manifest bytes/hash; all
checks pass):

| groom | strands | guides | vertices | guide vertices |
| --- | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | 54,911 |
| HighPonytail | 101,071 | 1,578 | 2,657,543 | 34,991 |
| MessyWavy | 68,005 | 715 | 3,115,191 | 9,279 |
| **total** | **281,867** | **3,380** | **11,475,378** | **99,181** |

All three **full-follower** grooms render in full-body clay assembly
(`load_groom_full_strands`,subdiv1; subdiv2 hit the1GiB Updo buffer).
Individual PNGs 640×960: updo232,032B sha`e25d0e7b…`; high241,289B
sha`076e9505…`; messywavy244,869B sha`f62aa138…`. Board
`g5-full-three-groom-fullbody-board.png`1920×960,715,282B,
sha`0c9afc1e…`;`clay-r42b.log` lines239–246, example exit0. Full follower
counts, not a guide subset; previous guide-only right-scalp sparse look is
filled (visual; no formal hole metric claimed).

### G5-2 — FAIL (packet persists, but no cards/LOD/physics/no-hole metric)

One MessyWavy `.pgbind`/`.pgdraw` packet persists/reopens through
CharacterDocument (serde+save/open+undo) storing width, per-strand tint and
geometry. **No cards,no strand LOD,no physics fields** in the packet;
round24 subdiv is transient Studio option; StrandToCardBaker separate. No
reopen evidence for those fields and no formal no-hole/bald-strip metric.
Smallest gap: add one persisted cards/LOD/physics field set + reopen test,
plus fixed-camera hole metric.

### G5-3 — FAIL (no two-body-shape cloth settlement)

Round42 second-shape attachments/shift WIP only; **no cloth settlement was run
on shape2** (static gate timed out per commit message). Muscle-mass1.0 moved
32,334 body verts,max0.0285648m;baseline/G1 top shifts0.0139591/0.0142473m.
Thresholds predeclared but no two-shape result satisfies them. Cloth arrays
verified (60,196vertices/106,891triangles; `CA_Casual_M_Outfit` all4 LODs
simPatterns=0); one-shape121/121 passes; synthetic shoulder33/121 fail.
Smallest gap: run/settle accepted garment on prepared shape2 under predeclared
thresholds and record receipt.

### G5-4 — FAIL (hair-only front IoU evidence only)

Hair-only fixed neutral front Studio LOD0(subdiv2)/LOD1(subdiv1): masks35,362/
35,260;intersection34,886/union35,736;diff850;IoU**0.976214**;bbox shift
[0,0,−1,0]. Still no combined hair+cloth pose stability,intersection tolerance,
multi-pose/profile or silhouette-identity LOD continuity; earlier test compile
had not returned. Smallest gap: fixed pose/LOD sweep on assembled character
with predeclared intersection tolerance and silhouette continuity.

**Limits:** no heavy fixtures/renders re-run; evidence from round42 commit
output/log and round41 evidence. G5-1 accepted from authenticated counts and
rendered full-follower boards; no formal hole metric claimed for G5-2. Digest:
[G5-groom-cloth-r43-tree-digest.txt](gates/logs/G5-groom-cloth-r43-tree-digest.txt).

## G4 status (unchanged; current record round39)

[G4-look-receipt.md](gates/G4-look-receipt.md): **FAIL3/4,no candidate**:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; HEAD`169b2b3…`,digest`32eb10d7…` at
23:10:20Z (4,790 files/858,698,452 B). **G4-4 is primarily missing source
data:** no authored face SRMF/Scatter or teeth/eye SRMF/normal (7 explicit
warnings; no fabrication); face basecolor/normal overrides+all body channels
exist; gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D are defaults, not authored
beauty data and not sampled yet. Round40 authored iris wires17/19 numeric
fields but Iris006 pattern/palette is missing (procedural interpretation
only);`mhpkg_material`11 passed,`face_refinement`13 passed. No G4-4 pass;
G4 remains3/4.

## Evidence and test counts (reported round 43)

| Check | Result | Scope |
| --- | ---: | --- |
| G5 round43 re-audit | **FAIL 1 PASS /3 FAIL** | G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6 |
| G5 round43 snapshot | HEAD`93d6a32…`; digest`32609f0d…` at02:46:56Z | 4,995 files/878,686,235 B; includes round42 G5 commit62cf79d4 |
| G5-1 counts auth | **all checks pass** | totals281,867/3,380/11,475,378/99,181 |
| G5-1 all-three renders | **112,791 +101,071+68,005 strands** | all full-follower clay full-body; board1920×960/715,282B/sha0c9afc1e… |
| G5 round42 prior | **FAIL0/4 archived** | [round42 receipt](gates/G5-groom-cloth-receipt-round42.md) |
| G5-4 hair LOD | IoU0.976214;diff850px | hair-only neutral front;Studio LOD0/1 only |
| G5-3 second shape | WIP only;no settlement | body shift0.0285648m;no cloth run |
| G4 round39 receipt | **FAIL3/4,no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL |
| Round40 G4 coverage | mhpkg_material **11 passed** | missing authored7 channels; no G4 pass |
| Round40 face_refinement | **13 passed** | authored iris17/19 numeric;Iris006 missing |
| Round40 Studio runtime-look | **1 passed** | default false;12/158 active |
| G3 round35 | **candidate PASS4/4,signed:false** | Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4,signed:false** | focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39 receipt): G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL. No candidate.
- **G5:** **FAIL — 1 PASS / 3 FAIL** (round43 receipt, HEAD`93d6a32…`):
  G5-1 PASS;G5-2,G5-3,G5-4 FAIL. No candidate.
- **G6–G8:** no receipt; no G6 claim.

## Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.** G5-2: persist/reopen
   cards,LOD,physics,+ fixed-camera no-hole metric still absent (packet
   width/tint/geometry only). G5-3: two-shape cloth settlement still not run;
   run on prepared shape2 under predeclared thresholds. G5-4: combined
   hair+cloth multi-pose/intersection/silhouette LOD continuity still pending
   (hair-only front IoU0.976214 partial). No G5 candidate.
2. **G4-4 missing data is the only G4 blocker.** Record explicitly unavailable
   face SRMF/Scatter and teeth/eye SRMF/normal + documented fallback or narrow
   clause; code slice samples gray maps + final signed receipt. Iris006
   pattern/palette missing→procedural numeric iris only. No G4 pass. Owner
   signatures G0–G3 remain.
3. **G0/G1/G2/G3 candidate PASS await owner signatures.** G2/G3 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips, no adopted solver; ANSUR A3 fails; H06 opt-in; LOD1 Studio-only;
   iris opt-in/procedural; no authored maps/parity.
6. **Release:** no G6–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts all-three full-follower renders and count auth → **G5-1
  PASS**, though G5 overall still FAIL1/3. The round42 receipt is archived.
- Pre-round42 G5 text says counts/no all-three untouched; count auth done
  round41, Wavy full-body round41, hair LOD round41, second shape WIP.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt is FAIL0/4.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette + authored face/teeth/eye
  SRMF/Scatter remain missing source data. G4 stays FAIL3/4.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale; old
  body-controls docs limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
