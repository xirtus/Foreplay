# Super Persona gap audit

**Snapshot:** 2026-12-21 **20:11 CST**, round-42 status refresh (after round-41
partial G5 groom/LOD/second-shape work). This is the gap register for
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
G4-3 PASS, G4-4 FAIL; no candidate. G5 round-40 audit remains FAIL — 0 PASS /
4 FAIL (partial evidence only); no candidate.** No G6–G8 receipt; no signed
gate, parity or release-clearance claim. **Round-41 G5 work is partial and not
re-audited; gate states unchanged. Keep current states; no G4 or G5 pass.**

**G4-4 is now primarily missing source data.** No authored face SRMF or face
Scatter and no teeth/eye SRMF/normal exist (7 explicit warnings; no
fabrication). Code cannot manufacture them; record explicitly unavailable and
accept documented fallback or narrow the clause. Smaller code slice: sample
existing gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D and produce final signed
per-surface channel receipt. Round40 authored iris wires17/19 numeric fields
but the Iris006 pattern/palette is absent (procedural interpretation only).
**G4 remains 3/4.**

**Round-41 G5 partial:** count authentication now passes for all three grooms;
one MessyWavy full-follower assembled capture exists (68,005 curves); hair-only
Studio LOD0/LOD1 front silhouette IoU0.976214; second-shape evaluation is WIP
with no cloth settlement. These do **not** change G5 FAIL0/4.

## Evidence run (reported round 42)

```text
G5 round40 audit remains current: FAIL0 PASS/4 FAIL; no candidate; no G6
  HEAD0afa961…/digest33b10a12… at23:21:17Z;4,809 files/859,582,001 B
  both round40 receipt and appended round41 partial note (not re-audited)
ROUND41 G5-1:
  counts auth ALL PASS: strands281,867;guides3,380;verts11,475,378;guide verts99,181
  Updo112,791/1,087/5,702,644/54,911/2 groups
  HighPonytail101,071/1,578/2,657,543/34,991/2 groups
  Wavy68,005/715/3,115,191/9,279/1 group
  meta sha e31de655…,vertices sha5fce6f92…;receipt sha a5b7e7c5…
  one assembled full-follower: Wavy68,005 curves;512²;118,643B;sha299024bb…
  6,094,372 segments;585,059,712 bytes;capacity805,306,368
  Updo/High packets missing;all-three clay diagnostic stopped at158 lines;no g5-full-*.png
ROUND41 G5-2:
  one Wavy authored packet persists/reopens (width,tint,geometry)
  no cards,no strand-LOD,no physics fields;no persist/reopen evidence for them
ROUND41 G5-3 WIP only:
  muscle_mass1.0;body32,334 moved32,334;max body shift0.028564823791384697m
  baseline top0.01395909208804369m;G1 top0.014247341081500053m
  thresholds declared23:49Z (121 frames,31,808 samples/frame,0.20mm,etc)
  NO two-shape cloth settlement; CA_Casual_M_Outfit simPatterns=0;still FAIL
ROUND41 G5-4:
  hair masks35,362 vs35,260;intersection34,886;union35,736;diff850;IoU0.976214
  area ratio0.997116(-0.29%);bbox shift[0,0,-1,0]px
  fixed neutral front,hair only,Studio LOD0/1;cargo test no result(>20min lock)
  no multi-pose/no cloth/no intersection/no Player LOD proof
G4 round39 receipt: FAIL3/4 (G4-1,G4-2,G4-3 PASS;G4-4 FAIL)
  HEAD169b2b3…/digest32eb10d7… at23:10:20Z (4,790 files/858,698,452 B)
G4 round40 missing-data: MC_TINA_SURFACE_CHANNEL_COVERAGE16 rows;mhpkg_material11
  missing authored7; face basecolor/normal + all body channels exist;no G4 pass
G3 round35 candidate PASS4/4 signed:false snapshot0b386904…; Player9,assets5,Studio5
G2 round32 candidate PASS4/4 signed:false snapshot232bcd89…; focused56,Studio41,harness20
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
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B); G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL. No round40 G4 re-audit; round39 test attempt blocked by cargo lock. | G4-4 only remaining clause. Round40 missing-data findings below don't change gate state. |
| **G4-1/G4-2/G4-3 PASS (retained)** | G4-1 RuntimeLookDocument359→158 active/201 inactive,26 layers/13 roles,preview12/158,Studio opt-in1 passed. G4-2 exact per-texel channels; WGSL consumes metallic/fuzz/MFP; metallic1 3,477px/fuzz1 2,939px/MFP0 3,171px; mhpkg_material11 at round40. G4-3 resolver9face/11body,look_texture_keys3 pass. | Data/resolver clauses pass; shading and missing channels are G4-4. |
| **G4-4 — FAIL (round39); missing source data** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: **missing authored face SRMF,face Scatter,teeth SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter** (7 warnings;MC_TINA_SURFACE_CHANNEL_COVERAGE16 rows,mhpkg_material11 pass). Placeholder T_Flat_Black_M/allzero,T_Flat_White_C/all255 not authored data. Face basecolor/normal override+all body channels exist; gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults exist but not authored beauty data and not sampled yet. v40-authored-iris17/19 numeric components;Iris006 pattern/palette missing,two color_u undecoded;eye-band140/29/18.3/1.00/606,band39.0,v38-cal→v40 795px>6;face_refinement13 passed. | **Missing source data cannot be fixed by code:** record explicitly unavailable+fallback or narrow clause; no fabrication. Code slice: sample gray teeth/eye maps + final signed per-surface receipt. Iris006 missing→procedural interpretation only. Micro masks/microdetail unshaded,146/158 active fields unconsumed,no fail-closed missing-channel gate. **No G4-4 pass.** |
| **G5 — FAIL0/4 (round40), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: HEAD`0afa961…`/digest`33b10a12…` at23:21:17Z (4,809 files/859,582,001 B); eight unrelated dirty excluded. All four bullets FAIL: no all-three full-count groom render; no cards/LOD/physics/authored-colour reopen/no-hole views; no two-shape cloth settlement; no combined pose/intersection/LOD proof. No heavy fixtures/renders rerun. | All four FAIL; partial evidence only. **Round41 partial work below is not re-audited; gate remains 0/4.** No G6 claim. |
| **G5-1 round41 partial — count auth DONE; Wavy full body ONLY; still FAIL** | [tina-hair-round41-g5-groom.md](tina-hair-round41-g5-groom.md): count script all checks pass (manifest byte sizes+meta/vertices SHA match): totals281,867 strands,3,380 guides,11,475,378 vertices,99,181 guide vertices. Updo112,791/1,087/5,702,644/54,911/2groups; HighPonytail101,071/1,578/2,657,543/34,991/2; Wavy68,005/715/3,115,191/9,279/1. One assembled full-follower MessyWavy capture 68,005 curves,512²,118,643B,sha299024bb…; log6,094,372 segments/585,059,712B. | Counts authenticated but no all-three assembled full-count render: Updo/High lack `.pgbind`/`.pgdraw`; all-three clay block compiles but run stopped after158 lines before G5/no `g5-full-*.png`. Right-scalp see-through not rechecked. Still FAIL. Next: render all three assembled full-count with per-strand auth. |
| **G5-2 round41 partial — reopen exists for one packet; still FAIL** | One authored Wavy packet persists/reopens via CharacterDocument and groom receipt tests (width,per-strand tint,geometry; binding/curve sha pinned). | No cards,no strand-LOD,no physics fields; structured LOD absent;StrandToCardBaker separate;round24 compact tier transient. No reopen evidence for those three. Still FAIL. |
| **G5-3 round41 partial — second-shape WIP; no settlement; FAIL** | `g5_3_second_shape.rs`,shape2_evaluation.json,GLBs/scenes,thresholds declared23:49Z: muscle_mass1.0,body32,334 moved32,334,max shift0.028564823791384697m;baseline top0.01395909208804369m;G1 top0.014247341081500053m. Warning: Player body_controls branch rejects Tina GLB (not canonical MHR starter);direct evaluator used. | No two-shape cloth settlement was run/satisfied. Thresholds121frames/31,808 samples per frame/0.20mm clearance/0 overlap/0 flipped/area0.80–1.35/max edge1.1/max seam1.0mm recorded only. 33/121 synthetic shoulder fails;one-shape121/121;CA_Casual_M_Outfit all4 simPatterns0. Still FAIL. |
| **G5-4 round41 partial — bounded hair-LOD numbers; still FAIL** | [g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md): hair masks LOD035,362/LOD135,260;intersection34,886;union35,736;diff850;IoU0.976214;area ratio0.997116(−0.29%);bbox shift[0,0,−1,0]px. Existing pinned round24 front neutral captures,hair-only,Studio LOD0/1. | One fixed front pose,hair only/no cloth,no intersection/tolerance,no multi-pose/no Player LOD/no full-character silhouette proof. Targeted cargo test compiled>20min under shared lock,no result returned; metrics independent ffmpeg raw-RGBA probe. Still FAIL. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired; Hair LOD1 Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G6–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G5 after FAIL0/4, with round41 partial evidence (not re-audited).**
   G5-1: render all three full-count grooms assembled (count auth all pass;
   Wavy full-body only; Updo/High full-follower absent). G5-2: persist/reopen
   cards/LOD/physics/authored colour and fixed-camera no-hole views (currently
   width/tint/geometry only). G5-3: complete second-shape cloth settlement
   against predeclared thresholds (WIP evaluator only). G5-4: combined
   hair+cloth multi-pose intersections/silhouette LOD continuity (hair-only
   Studio front IoU0.976214 partial). No G5 candidate.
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

## 3. Stale lines in other docs (not rewritten here)

- Pre-round42 G5 text says counts/no all-three untouched; round41 has count
  authentication + MessyWavy full-body + bounded hair-LOD numbers + second-
  shape WIP, but **G5 still FAIL0/4** and no gate receipt changes.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt is FAIL0/4.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette and authored face/teeth/eye
  SRMF/Scatter remain missing source data. G4 stays FAIL3/4.
- Pre-round39 G4-4 text says raw authored eyes fail372/166; round38 v38-cal
  passes prior eye gates but gates unchanged. Older snapshots historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; pre-round38 G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale; old
  body-controls docs limits.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round40](gates/G5-groom-cloth-receipt.md)
- [G5 round41 groom results](tina-hair-round41-g5-groom.md) · [G5 round41 LOD continuity](research/g5-4-hair-lod-continuity.md)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 round40 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md)
- [G5 round40 inventory](gates/logs/G5-groom-cloth-r40-inventory.txt) · [G5 round40 digest](gates/logs/G5-groom-cloth-r40-tree-digest.txt)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
