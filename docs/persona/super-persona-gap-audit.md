# Super Persona gap audit

**Snapshot:** 2026-12-21 **20:49 CST**, round-43 status refresh (after the
round-43 G5 re-audit). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-39 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS,
G4-3 PASS, G4-4 FAIL; no candidate. G5 round-43 re-audit: still FAIL — 1 PASS
/ 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3 FAIL, G5-4 FAIL; no candidate.** No
G6–G8 receipt; no signed gate, parity or release-clearance claim. **Keep
current gate states; no G4 or G5 pass.**

**G5-1 PASS** from authenticated per-strand counts and all-three full-follower
assembled clay renders. **G5-2/G5-3/G5-4 remain FAIL; G5 is not passed.**
**G4-4 remains primarily missing source data** (no authored face
SRMF/Scatter or teeth/eye SRMF/normal;7 warnings; no fabrication). Record
explicitly unavailable + fallback or narrow clause; code slice samples gray
maps + final signed receipt. Iris006 pattern/palette absent; v40 numeric iris
is procedural only. **G4 remains3/4.**

## Evidence run (reported round 43)

```text
G5 round43 re-audit: attempted 2026-12-22T02:45:50Z; recorded 02:50:00Z
snapshot HEAD93d6a32… (includes round42 G5 commit62cf79d4)
clean-tree digest32609f0d… at02:46:56Z (4,995 files /878,686,235 B)
four unrelated dirty files excluded; prior round42 archived
RESULT: G5 FAIL — 1 PASS /3 FAIL; G5-1 PASS; G5-2,G5-3,G5-4 FAIL; no candidate; no G6
G5-1 PASS:
  verify_g5_groom_full_counts.py all checks pass (vertex sum,guide flag,group index,manifest bytes/hash)
  Updo112,791 strands/1,087guides/5,702,644verts/54,911guide verts
  High101,071/1,578/2,657,543/34,991
  Wavy68,005/715/3,115,191/9,279
  totals281,867/3,380/11,475,378/99,181
  all3 full-follower clay full-body subdiv1; updo232,032B sha e25d0e7b…;
  high241,289B sha076e9505…;wavy244,869B shaf62aa138…;
  board1920x960 715,282B sha0c9afc1e…;clay-r42b.log lines239–246,exit0
  no formal hole metric;visual right-scalp sparse look filled
G5-2 FAIL: one Wavy packet persists/reopens width/tint/geometry only;no cards/LOD/physics;no hole metric
G5-3 FAIL: round42 second-shape WIP only;no cloth settlement(static gate timed out);
  muscle_mass1.0 moved32,334 vertices max0.0285648m;baseline/G1 top shifts0.0139591/0.0142473m;
  thresholds predeclared;cloth60,196verts/106,891tris;CA_Casual_M_Outfit all4 simPatterns0;
  one-shape121/121 pass;synthetic33/121 fail
G5-4 FAIL: hair-only front Studio LOD0/LOD1 masks35,362/35,260;intersection34,886;
  union35,736;diff850;IoU0.976214;bbox shift[0,0,−1,0]px;
  no combined hair+cloth/multi-pose/intersection tolerance/silhouette identity proof
no heavy fixtures/renders rerun; evidence round42 commit/log + round41 evidence
G4 round39 receipt: FAIL3/4 (G4-1,G4-2,G4-3 PASS;G4-4 FAIL)
  HEAD169b2b3…/digest32eb10d7… at23:10:20Z;4,790 files/858,698,452 B
  round40 channel coverage:7 missing authored;mhpkg_material11;face_refinement13
G3 round35 candidate PASS4/4 signed:false snapshot0b386904…;Player9,assets5,Studio5
G2 round32 candidate PASS4/4 signed:false snapshot232bcd89…;focused56,Studio41,harness20
exposure CLI28/harness30 tools/Studio25;25 command variants
last full super-persona all-targets83 passed/0 failed/1 ignored (round25)
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7(library252/7),super62/1,assets86,
licence-boundary1,Python rights18. No full all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | G0 `17eeb21f…`; G1 `803d2ed1…` (four bullets). | signedfalse, trees not frozen; G1 thin second fixtures/no general-format, only freckle density active, source_assets/canonical_units absent; owner signatures; no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`; G2-1,G2-2(minimal-example),G2-3,G2-4 PASS;25 variants all surfaces; focused56,Studio41,harness20. | Owner signature required; candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — candidate PASS4/4, signed:false (round35)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md): snapshot `0b386904…`; G3-1,G3-2,G3-3,G3-4 PASS; Player persona_runtime9,assets persona_pack5,Studio dna_v28_preview5. | Owner signature required; candidate only. No-DNA packs keep labelled legacy263→808 fallback. |
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B); G4-1,G4-2,G4-3 PASS;G4-4 FAIL. Round40 missing-data+iris evidence; no new G4 re-audit. | G4-4 only remaining clause; primarily missing source data (below). No G4 candidate. |
| **G4-1/G4-2/G4-3 PASS (retained)** | G4-1 RuntimeLookDocument/preview12/158/Studio opt-in1; G4-2 exact per-texel channels,WGSL metallic/fuzz/MFP consumed,mhpkg_material11; G4-3 exact9/11 resolver,look_texture_keys3. | Data/resolver clauses pass; shading and missing channels are G4-4. |
| **G4-4 — FAIL; missing source data** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: no authored face SRMF,face Scatter,teeth SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter (7 warnings;coverage16rows,mhpkg_material11 pass); placeholders T_Flat_Black_M/allzero/T_Flat_White_C/all255 not data. Face basecolor/normal overrides+all body channels exist; gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty data and not sampled yet. v40 iris17/19 numeric fields;Iris006 pattern/palette missing;face_refinement13. | **Missing source data cannot be fixed by code:** record explicitly unavailable+fallback or narrow clause;no fabrication. Code slice:gray teeth/eye maps+final signed channel receipt. Micro masks/microdetail unshaded,146/158 unconsumed,no fail-closed missing-channel gate. **No G4-4 pass;G4 remains3/4.** |
| **G5 — FAIL1/3 (round43), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: attempted02:45:50Z,recorded02:50:00Z;HEAD`93d6a32…`/digest`32609f0d…` at02:46:56Z (4,995 files/878,686,235 B); four unrelated dirty excluded; prior round42 archived. G5-1 PASS;G5-2,G5-3,G5-4 FAIL. No candidate;no G6. No heavy fixtures/renders rerun. | G5-1 PASS. G5-2/G5-3/G5-4 open below. **G5 not passed.** |
| **G5-1 — PASS** | Count auth all checks pass (per-strand vertex sum,guide flag,group index,manifest bytes/hash):Updo112,791/1,087/5,702,644/54,911;High101,071/1,578/2,657,543/34,991;Wavy68,005/715/3,115,191/9,279;totals281,867/3,380/11,475,378/99,181. All3 full-follower clay full-body subdiv1:PNG sizes232,032/241,289/244,869B,sha e25d0e7b…/076e9505…/f62aa138…;board1920×960,715,282B,sha0c9afc1e…;clay-r42b.log239–246,exit0. | PASS. Prior guide-only right-scalp sparse look filled (visual; no formal hole metric). Clay diagnostic,not G6 material appearance. |
| **G5-2 — FAIL** | One MessyWavy packet persists/reopens through CharacterDocument (serde/save/open/undo) width,tint,geometry. | No cards,no strand-LOD,no physics fields;round24 subdiv transient;StrandToCardBaker separate;no no-hole/bald-strip metric. Smallest: persisted cards/LOD/physics + reopen + fixed-camera hole metric. |
| **G5-3 — FAIL** | Round42 second-shape WIP only;no cloth settlement(static gate timed out per commit message). muscle_mass1.0 moved32,334 verts,max0.0285648m;baseline/G1 top shifts0.0139591/0.0142473m;thresholds predeclared. Cloth arrays60,196verts/106,891tris;CA_Casual_M_Outfit all4 LOD simPatterns0;one-shape121/121 passes;synthetic33/121 fail. | No two-shape settlement satisfies thresholds. Smallest: run/settle accepted garment on prepared shape2 under predeclared thresholds and record receipt. |
| **G5-4 — FAIL** | Hair-only fixed neutral front Studio LOD0(subdiv2)/LOD1(subdiv1):masks35,362/35,260;intersection34,886,union35,736;diff850;IoU**0.976214**;bbox shift[0,0,−1,0]. | No combined hair+cloth pose stability,intersection tolerance,multi-pose/profile or silhouette-identity LOD continuity; earlier test compile no result. Smallest: fixed pose/LOD sweep on assembled character with tolerance+silhouette. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G6–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.** G5-2: persist/reopen
   cards,LOD,physics,+ fixed-camera no-hole metric still absent (packet width/
   tint/geometry only). G5-3: two-shape cloth settlement not run; run on
   prepared shape2 under predeclared thresholds. G5-4: combined hair+cloth
   multi-pose/intersection/silhouette LOD continuity pending (hair-only front
   IoU0.976214 partial). No G5 candidate.
2. **G4-4 missing data is the only G4 blocker.** Record explicitly unavailable
   face SRMF/Scatter and teeth/eye SRMF/normal + fallback or narrow clause.
   Code slice: gray teeth/eye maps + final signed receipt. Iris006 pattern/
   palette missing→procedural numeric iris. No G4 pass. Owner signatures
   G0–G3 remain.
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

## 3. Stale lines in other docs (not rewritten here)

- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts all-three count auth+renders → **G5-1 PASS**, but G5 overall
  still FAIL1/3. Round42 receipt is archived.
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

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round43](gates/G5-groom-cloth-receipt.md) · [G5 round42 prior](gates/G5-groom-cloth-receipt-round42.md)
- [G5 round42 groom results + all-three update](tina-hair-round41-g5-groom.md) · [G5 round41 LOD continuity](research/g5-4-hair-lod-continuity.md)
- [G5 round43 digest](gates/logs/G5-groom-cloth-r43-tree-digest.txt) · [G5 round42 digest](gates/logs/G5-groom-cloth-r42-tree-digest.txt)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 round40 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
