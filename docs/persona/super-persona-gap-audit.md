# Super Persona gap audit

**Snapshot:** 2026-12-21 **21:36 CST**, round-44 status refresh (after the
round-44 G5 re-audit accepting round-43 follow-ups: second-shape seam/
gravity, pose9 LOD and persisted render config). This is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-39 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS,G4-2 PASS,
G4-3 PASS,G4-4 FAIL; no candidate. G5 round-44 re-audit: still FAIL — 1 PASS
/ 3 FAIL: G5-1 PASS; G5-2 FAIL,G5-3 FAIL,G5-4 FAIL; no candidate.** No G6–G8
receipt; no signed gate, parity or release-clearance claim. **Keep current
gate states; no G4 or G5 pass.**

**Round-44 G5 re-audit accepts the round-43 follow-ups, but G5 remains1/3:**
shape2 static gate PASS121/121 but **seam FAIL** and **gravity-on partial
FAIL**; pose9 head-turn hair-only LOD IoU **0.980384**; persisted render_config
accepted (3 tests pass) but cards/physics remain placeholders; G5-2 still
FAIL. No candidate; no G6.

**G4-4 remains primarily missing source data** (no authored face SRMF/Scatter
or teeth/eye SRMF/normal;7 explicit warnings;no fabrication). Record
explicitly unavailable + fallback or narrow clause; code slice samples gray
maps + final signed receipt. Iris006 pattern/palette absent; v40 numeric iris
is procedural only. **G4 remains3/4.**

## Evidence run (reported round 44)

```text
G5 round44 receipt (current gate record): attempted03:31:42Z,recorded03:35:00Z
snapshot HEAD8b0c1cfa…/digest5f46545c… at03:34:56Z;5,050 files/893,961,461 B
RESULT: G5 FAIL — 1 PASS /3 FAIL; G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6
ROUND43 FOLLOW-UPS (accepted in round44 re-audit):
G5-2 config: GroomRenderConfig{strand_lod_subdivisions1..4 default2,cards_enabled false,physics_enabled false};
  serde default legacy valid; with_render_config path; Studio reads persisted LOD if no explicit CLI override.
  character_document_groom 3 passed. cards/physics are intent placeholders no effect;no source card/physics data.
  editor rebuild/capture to verify3047186 segments was still compiling at wrap:not verified.
G5-3 second shape RESULTS: static G1 gate PASS121/121:
  worst signed clearance+0.544269mm;area0.876207–1.199507;min normal dot0.979515;
  0 flips,0 head/0 body overlap;top changed121/121;non-top same363/363;677.4s.
  seam FAIL:2.757mm before→1.516mm after0.55 scale; threshold1.0mm.
  gravity-on partial FAIL:1800s timeout,114/121 measured(0..942);14 fail labels from750:
    750,833,842,850,858,867,875,883,892,900,908,917,925,942;
    worst signed0.196mm(<.20),area0.820–1.199,max stretch1.0761,13 flips,0/0 overlap;
    labels950..1000 unmeasured,no final receipt. synthetic shoulder33/121 fail.
G5-4 pose9: head frame9≈0.56rad yaw,512²,all68,005 curves,groomless baseline:
  masks22,187/22,134;intersection21,941;union22,380;diff439;IoU0.980384;
  area ratio0.997611(−0.24%);bbox both[54,43,298,347],shift0;
  pose change:groomless pose9 vs neutral116,686RGBpx;neutral mask35,362 vs22,187;
  pose-vs-neutral hair mask IoU0.143888,symdiff43,071.
  still one non-neutral head-turn,hair-only,no cloth/intersection/Player LOD/temporal pop;
  test blocked on shared cargo lock at wrap(no result);metrics via ffmpeg raw-RGBA.
G4 round39 receipt remains: FAIL3/4;HEAD169b2b3…/digest32eb10d7…;G4-1,G4-2,G4-3 PASS;G4-4 FAIL
G4 round40: missing authored face SRMF/Scatter,teeth/eye SRMF/normal(7 warnings);mhpkg_material11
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
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B); G4-1,G4-2,G4-3 PASS;G4-4 FAIL. Round40 missing-data+iris evidence. | G4-4 only remaining clause; primarily missing source data. No G4 candidate. |
| **G4-4 — FAIL; missing source data** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: no authored face SRMF,face Scatter,teeth SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter (7 warnings;coverage16rows,mhpkg_material11 pass);placeholders T_Flat_Black_M allzero/T_Flat_White_C all255 not data. Face basecolor/normal overrides+all body channels exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty data and not sampled yet. v40 iris17/19 numeric;Iris006 pattern/palette missing;face_refinement13. | **Missing data cannot be fixed by code:** record explicitly unavailable+fallback/narrow clause;no fabrication. Code slice:gray maps+final signed receipt. Micro masks/microdetail unshaded,146/158 unconsumed,no fail-closed missing-channel gate. **No G4-4 pass;G4 remains3/4.** |
| **G5 — FAIL1/3 (round44), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: HEAD`8b0c1cfa…`/digest`5f46545c…` at03:34:56Z (5,050 files/893,961,461 B); G5-1 PASS;G5-2,G5-3,G5-4 FAIL; no candidate;no G6. No heavy fixtures/renders rerun. | G5-1 PASS. G5-2/G5-3/G5-4 open below. **G5 not passed.** |
| **G5-1 — PASS** | Count auth all pass,totals281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts;all3 full-follower clay full-body via subdiv1 accepted(board1920×960,715,282B,sha0c9afc1e…;PNG232,032/241,289/244,869B;sha e25d0e7b…/076e9505…/f62aa138…;clay-r42b.log239–246,exit0). | PASS. No formal hole metric;clay diagnostic not G6 material. |
| **G5-2 — FAIL; render_config partial** | [tina-hair-round43-g5-2-config.md](tina-hair-round43-g5-2-config.md):`CharacterGroomReceipt.render_config` persists `strand_lod_subdivisions`1..=4(default2),`cards_enabled=false`,`physics_enabled=false` authored defaults;serde default legacy valid;with_render_config via existing revision path;Studio reads persisted subdiv if no explicit CLI override. `character_document_groom` **3 passed**(defaults,serde legacy,reject5,save→open). | cards/physics flags are intent placeholders no effect;no card geometry/atlas,no groom sim state,no source-recovered card/physics data,no no-hole fixed-camera validation;editor rebuild/capture to verify persisted log/3047186 segments still compiling at wrap:not verified. Still FAIL. |
| **G5-3 — FAIL; shape2 seam+gravity fail** | [port_mounts … RESULTS.md](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md): shape2 muscle_mass1.0 direct evaluator,head included after16.263mm gap;thresholds predeclared. **Static G1 PASS121/121:** worst signed clearance+0.544269mm,area0.876207–1.199507,min normal dot0.979515,0 flips,0/0 overlap,top changed121/121,non-top same363/363,677.4s. **Seam FAIL:**2.757mm before→1.516mm after0.55 scale vs1.0mm threshold. **Gravity-on partial FAIL:**1800s timeout,114/121 measured(0..942),14 fails from750,worst signed0.196mm(<.20),area0.820–1.199,max stretch1.0761,13 flips,0/0 overlap;labels750,833,842,850,858,867,875,883,892,900,908,917,925,942;labels950..1000 unmeasured/final receipt missing. | Static gate passes but seam fails before dynamics;gravity timeout partial fails. Synthetic shoulder33/121 fail unchanged. Smallest: seam within1.0mm;complete remaining/rerun settlement+receipt. **Fail.** |
| **G5-4 — FAIL; pose9 LOD numbers** | [g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md): pose9 TurnRig head frame9≈0.56rad yaw,512²,all68,005 curves,groomless baseline;masks22,187/22,134,intersection21,941,union22,380,diff439,IoU**0.980384**,area ratio0.997611(−0.24%),bbox both[54,43,298,347],shift0. Pose really changed:groomless pose9 vs neutral116,686px;neutral mask35,362 vs22,187;pose-vs-neutral hair mask IoU0.143888,symdiff43,071. Logs:68005 curves,segments LOD0 6,094,372/LOD1 3,047,186;exit0. | Still one non-neutral head-turn,hair-only/no cloth,no intersection tolerance,no three-quarter/profile,no Player LOD1,no temporal pop threshold,no predeclared acceptance. Test added but blocked on shared cargo lock at wrap(no result);metrics via ffmpeg probe. **Still FAIL.** |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial:source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G6–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.** G5-2: persisted
   render_config done, but cards/physics are placeholders/no effect/no source
   data/no no-hole metric; verify persisted subdiv capture. G5-3: shape2
   static PASS yet seam1.516mm>1.0mm and gravity-on timeout114/121 with14
   fails,13 flips; fix seam, finish/rerun settlement and receipt. G5-4: pose9
   IoU0.980384 still hair-only/one non-neutral/front/no cloth/intersection/
   Player proof. No G5 candidate.
2. **G4-4 missing data is the only G4 blocker.** Record unavailable face
   SRMF/Scatter+teeth/eye SRMF/normal and fallback/narrow clause; code slice
   gray maps + final signed receipt. Iris006 pattern/palette missing→procedural
   numeric iris. No G4 pass. Owner signatures G0–G3 remain.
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

- Pre-round44 G5 text says no two-shape settlement run and hair-only neutral
  LOD only; round44 accepts shape2 static PASS but seam FAIL and gravity-on
  partial FAIL, pose9 IoU0.980384, persisted render_config (G5-2 still FAIL).
  **Gate states unchanged: G5 still FAIL1/3.**
- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts count auth+all-three → G5-1 PASS, but G5 stillFAIL1/3.
- Pre-round42 G5 text says counts/no all-three untouched; count auth done
  round41,Wavy full-body round41,hair LOD round41,second shape WIP.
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round44](gates/G5-groom-cloth-receipt.md)
- [G5-2 config](tina-hair-round43-g5-2-config.md) · [G5-4 pose9 LOD](research/g5-4-hair-lod-continuity.md)
- [G5-3 shape2 RESULTS](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md) · [G5-3 static gate receipt](../../port_mounts/persona-tina-g5-3-second-shape/static_gate_receipt.json) · [G5-3 partial results](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_second_shape_results.json)
- [G5 round44 digest](gates/logs/G5-groom-cloth-r44-tree-digest.txt) · [G5 round42 groom results](tina-hair-round41-g5-groom.md)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
