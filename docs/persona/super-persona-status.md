# Super Persona status

**Snapshot:** 2026-12-21 **20:11 CST**, round-42 status refresh (after
round-41 partial G5 groom/LOD/second-shape work). [super-persona.md](super-persona.md)
is the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL. No G4 candidate. G5
round-40 audit remains FAIL — 0 PASS / 4 FAIL (partial evidence only), no
candidate.** No G6–G8 receipt; no signed gate, parity or release-clearance
claim. **Round-41 G5 work is partial and not re-audited; gate states are
unchanged. Keep current states; no G4 or G5 pass.**

**G4-4 is primarily missing source data.** No authored face SRMF/Scatter or
teeth/eye SRMF/normal (7 explicit warnings; no fabrication). Face
basecolor/normal overrides and all body channels exist; gray
T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D are defaults, not authored beauty data
and not yet sampled by the textured diagnostic. Code cannot manufacture the
missing channels; record them explicitly unavailable and accept documented
fallback or narrow the clause. Round40 authored iris wires17/19 numeric
fields but the Iris006 pattern/palette is absent (procedural interpretation
only). **G4 remains 3/4.**

## Round-41 G5 partial work (not re-audited; G5 still 0/4)

Source: [tina-hair-round41-g5-groom.md](tina-hair-round41-g5-groom.md) and
[research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md).
Round-40 G5 receipt still says **FAIL0/4**; the round41 note appended there
covers only the bounded hair-LOD continuity probe. No new gate receipt exists.

### G5-1 — count authentication DONE; Wavy full-body ONLY; still FAIL

**All counts authenticated** by new `scripts/verify_g5_groom_full_counts.py`
against the round-8 UE C++ dump/records and manifest (manifest byte sizes and
two SHA-256 digests checked). Receipt sha `a5b7e7c5…`; meta sha
`e31de655…`, vertices sha `5fce6f92…`.

| groom | strands | guides | vertices | guide vertices | groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hair_M_UpdoDutchBraid | 112,791 | 1,087 | 5,702,644 | 54,911 | 2 |
| Hair_L_HighPonytail | 101,071 | 1,578 | 2,657,543 | 34,991 | 2 |
| G_Hair_F_Ponytail_MessyWavy_01 | 68,005 | 715 | 3,115,191 | 9,279 | 1 |
| **total** | **281,867** | **3,380** | **11,475,378** | **99,181** | |

**One assembled full-follower capture: MessyWavy 68,005 curves.**
`studio-wavy-fullbody-front.png` 512×512,118,643 B,sha `299024bb…`; log:
`Authored groom · 68005 rendered curves · 68005 packed · 68005 pinned roots`;
6,094,372 packed segments,585,059,712 bytes,capacity805,306,368. Not all
three: no `.pgbind`/`.pgdraw` packet exists for UpdoDutchBraid or HighPonytail,
the clay diagnostic's all-three block compiles but the run was stopped after
158 pre-G5 log lines and wrote no `g5-full-*.png`. Right-scalp see-through not
rechecked. **G5-1 still FAIL — no all-three full-count assembled render.**

### G5-2 — still FAIL

One authored groom packet (MessyWavy `.pgbind`+`.pgdraw`) persists/reopens
through CharacterDocument and existing groom receipt tests (binding/curve
SHA/bytes; serde+program/undo). It stores width, per-strand tint and geometry
only — **no cards, no strand-LOD, no physics fields**; structured groom LOD is
absent; StrandToCardBaker is a separate library; round24 compact tier is a
transient render option. No persist/reopen evidence for those three.
**G5-2 still FAIL.**

### G5-3 — second-shape WIP; no settlement result

Round-41 second-shape artifacts exist (`g5_3_second_shape.rs`,
`shape2_evaluation.json`, GLBs/scenes, thresholds declared before
measurement): `build.muscle_mass=1.0` direct public evaluator on Tina;
body32,334 vertices, moved32,334, max displacement **0.028564823791384697 m**,
baseline top max shift **0.01395909208804369 m**, G1 top max shift
**0.014247341081500053 m**. Warning: Player's body_controls branch rejects the
Tina GLB (not canonical MHR starter digest); direct evaluator used. Thresholds were declared before measurement (121frames,31,808 samples/frame,
0.20mm clearance,0 overlap,0 flipped,area[0.80,1.35],max edge1.1,max seam
1.0mm), but **no two-body-shape cloth settlement was run/satisfied**. G5-3 remains FAIL — 33/121 synthetic
shoulder fails; one-shape121/121 only; CA_Casual_M_Outfit all4 LOD
simPatterns=0.

### G5-4 — bounded hair-LOD continuity measured; still FAIL

New `crates/foreplay-editor/src/hair_lod_continuity.rs`; existing pinned
round24 LOD0(subdiv2)/LOD1(subdiv1) 512² front neutral captures, hair mask
from groomless baseline >2/255: LOD0 **35,362**,LOD1 **35,260**; intersection
**34,886**,union **35,736**,symmetric difference **850**, **IoU 0.976214**,
area ratio0.997116(−0.29%),bbox shift [0,0,−1,0]px. **Still FAIL:** one fixed
neutral front pose, hair only/no cloth, Studio-only LOD0/1 (not Player), no
intersection/tolerance/no multi-pose/no silhouette identity acceptance.
Targeted cargo test compiled >20 min under shared cargo-lock contention and
had not returned a test result at round41 wrap; numbers came independently from
same PNGs via ffmpeg raw-RGBA probe. No G5-4 pass.

## G4 round-39 receipt (current G4 record)

[G4-look-receipt.md](gates/G4-look-receipt.md)/JSON: **FAIL 3 PASS /1 FAIL:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; no candidate.** Attempted22:51:16Z,
recorded23:13:00Z; snapshot HEAD`169b2b3…`, digest`32eb10d7…` at23:10:20Z
(4,790 files/858,698,452 B). Round39 test attempt blocked by cargo lock; no
round39 test result from that attempt. Accepted round38 evidence: v38-cal140/
29/18.3/1.00/606,teeth8,872px>6,channel shading metallic/fuzz/MFP, preview
consumer12/158. Round40 channel coverage: `MC_TINA_SURFACE_CHANNEL_COVERAGE`16
rows, `mhpkg_material`11 pass; missing authored face SRMF,face Scatter,teeth
SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter; gray teeth/eye maps
not authored beauty data and not sampled yet. Round40 authored iris:
`face_refinement`13 pass,17/19 numeric components, but Iris006 pattern/palette
missing; no authored-pattern parity. Round40 Studio runtime-look opt-in
control:1 pass(241 filtered),defaultfalse,12/158. **No G4-4 pass; G4 remains
3/4.**

## G5 round-40 audit receipt (current G5 gate record)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md) / [JSON](gates/G5-groom-cloth-receipt.json):
**FAIL — 0 PASS / 4 FAIL, partial evidence only. No candidate; no G6.**
Attempted23:16:13Z; recorded23:22:00Z. HEAD `0afa961…`; clean-tree digest
`33b10a12…` at23:21:17Z (4,809 files/859,582,001 B);8 unrelated dirty files
excluded. No heavy cloth/groom fixtures/renders were re-run; evidence is
existing checked-in UE probes/docs/code reads.

- **G5-1 FAIL:** counts exist (281,867 strands incl3,380 guides;11,475,378
  vertices; per-strand/guide/group authentication now complete in round41),
  but no all-three assembled full-count render (round41 adds MessyWavy-only
  full-body capture; see above).
- **G5-2 FAIL:** no cards/LOD/physics/authored-colour reopen evidence; round41
  confirms packet stores width/tint/geometry only (no cards/LOD/physics).
- **G5-3 FAIL:** cloth60,196 render vertices/106,891 triangles; one-shape
  121/121 pass and gravity-on121/121; synthetic shoulder33/121 fail; no
  two-body-shape settlement (round41 second-shape evaluator only WIP).
- **G5-4 FAIL:** only isolated probe evidence; round41 hair-LOD front IoU
  0.976214 is bounded, hair-only, Studio-only; no combined cloth+hair pose/
  intersection/full-character LOD continuity proof.

## Evidence and test counts (reported round 42)

| Check | Result | Scope |
| --- | ---: | --- |
| G5 round40 audit | **FAIL 0 PASS /4 FAIL** | no candidate; no G6; still current |
| G5 round41 count auth | **all checks pass** | 281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts |
| G5 round41 Wavy full-body | **68,005 curves rendered** | one full-follower,512²,118,643B; not all three |
| G5 round41 hair LOD | **IoU0.976214; diff850px** | bounded front hair-only; no test-result return |
| G5 round41 second shape | **WIP only** | body shift0.02856m; no cloth settlement |
| G4 round39 receipt | **FAIL3/4, no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL |
| G4 round40 channel coverage | `mhpkg_material` **11 passed** | 7 missing authored channels; no fabrication |
| Round40 face_refinement | **13 passed** | authored iris17/19 numeric;Iris006 missing |
| Round40 Studio runtime-look | **1 passed** | default false;12/158 fields |
| G3 round35 | **candidate PASS4/4, signed:false** | snapshot0b386904…; Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39 receipt): G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL. No candidate.
- **G5:** **FAIL — 0 PASS / 4 FAIL** (round40 audit, `0afa961…`): no candidate.
  Round41 partial evidence is not re-audited; gate unchanged.
- **G6–G8:** no receipt; no G6 claim.

## Top remaining gates / latest priorities

1. **G5 after 0/4, now with round41 partial evidence.** G5-1: render all three
   full-count grooms assembled with per-strand/guide/group authentication
   (MessyWavy alone done; Updo/High full-follower still absent). G5-2:
   persist/reopen authored packet with cards/LOD/physics/authored colour +
   fixed-camera all-three no-hole views (currently width/tint/geometry only).
   G5-3: complete second-shape cloth settlement against predeclared thresholds
   (WIP evaluator only). G5-4: combined hair+cloth multi-pose intersection/
   silhouette LOD continuity (hair-only front IoU is partial). No G5 candidate.
2. **G4-4 missing data is the only G4 blocker.** Record explicitly unavailable
   face SRMF/Scatter and teeth/eye SRMF/normal + documented fallback or narrow
   clause; code slice samples gray teeth/eye maps + final signed receipt.
   Round40 Iris006 pattern/palette missing → procedural numeric iris only. No
   G4 pass. Owner signatures G0–G3 remain required.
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

- Pre-round42 G5 text says counts/no all-three untouched; round41 has count
  authentication + MessyWavy full-body + bounded hair-LOD numbers + second-
  shape WIP, but **G5 still FAIL0/4** and no gate receipt changes.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt is **FAIL0/4**.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette and authored face/teeth/eye
  SRMF/Scatter remain missing source data. G4 stays FAIL3/4.
- Pre-round39 G4-4 text says raw authored eyes fail372/166; round38 v38-cal
  passes prior eye gates but gates unchanged. Older snapshots historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; pre-round38 G4 “in progress”/round36 FAIL0/4 is historical.
- Studio doc old “no cross-process file freshness/lock check” stale; round22
  lock/CAS (revalidated round32); old body-controls docs limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
