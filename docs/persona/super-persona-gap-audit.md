# Super Persona gap audit

**Snapshot:** 2026-12-21 **22:08 CST**, round-45 status refresh (after the
round-44 G5 follow-ups: negative hole metric, pose27 LOD, seam .36 boundary;
G6 attempt starting). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-39 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS,G4-2 PASS,
G4-3 PASS,G4-4 FAIL; no candidate. G5 round-44 re-audit remains FAIL — 1 PASS
/ 3 FAIL: G5-1 PASS; G5-2 FAIL,G5-3 FAIL,G5-4 FAIL; no candidate.** No signed
gate, parity or release-clearance claim. **G6 attempt is starting (lead-reported):
r45 tree digest at commit1237d72e… (5,074 files/900,604,234 B,source
sha017b7567… at04:07:28Z) and a test log header at04:08:42Z exist; no G6
receipt/result yet. No G6–G8 receipt.**

**Round-44 G5 follow-ups are post-audit; gate unchanged:** G5-2 hole metric is
negative (15–25% root hit;bare crown all three), G5-4 pose27 adds opposite-yaw
fixed pose IoU0.979102 (3 fixed head poses total), G5-3 seam .36 passes seam
but rest area fails from frame0. **G5 still FAIL1/3.**

**G4-4 remains primarily missing source data** (no authored face SRMF/Scatter
or teeth/eye SRMF/normal;7 explicit warnings;no fabrication). Record explicitly
unavailable + fallback or narrow clause; code slice gray maps + final signed
receipt. Iris006 pattern/palette missing→procedural numeric iris. **G4
remains3/4.**

## Evidence run (reported round 45)

```text
G5 round44 receipt (current gate record): attempted03:31:42Z,recorded03:35:00Z
HEAD8b0c1cfa…/digest5f46545c… at03:34:56Z;5,050 files/893,961,461 B
RESULT: G5 FAIL — 1 PASS /3 FAIL;G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6
ROUND44 G5 FOLLOW-UPS (post-audit;gate unchanged):
G5-2 hole metric NEGATIVE:
  Updo mask3,515(0.572%),roots6,487,hit974,15.0%,unhit127rows(82–208)
  High mask7,492(1.219%),roots5,912,hit1,236,20.9%,unhit108rows(84–193)
  Wavy mask7,650(1.245%),roots5,551,hit1,385,25.0%,unhit102rows(82–183)
  mask=RGB diff>8/255 vs same-camera no-hair baseline;hit=mask in3×3 of root pixel
  crown2× top/right crown reads bare all3;not no-hole proof;subpixel widths may inflate shortfall
  G5-2 FAIL
  persisted-LOD Studio capture still not verified (build compiling at wrap,binary mtime12:53)
G5-3 seam .36:
  shape2 only G13_SEAM_SCALE=0.36;seam2.757→0.992mm PASS threshold1.0
  rest area FAIL frame0 ratio0.771–1.199(thr.80);first25 measured frames0..200 all fail area
  worst clearance0.478mm,0 flips,max edge stretch1.0557,0/0 pairs;stopped label200/no full121 run
  per-residual clamp/additional iterations not completed;G5-3 FAIL
  earlier:shape2 static PASS121/121;seam.55 1.516mm FAIL;gravity-on timeout114/121,
    14 fails,worst0.196mm,13 flips;labels950..1000 unmeasured/no final receipt
G5-4 pose27:
  TurnRig head frame27 of36,yaw−0.56rad(~−32.1°),roll−0.06rad;512² front;all68,005 curves
  masks22,642/22,531;intersection22,348;union22,825;diff477;IoU0.979102;area ratio0.995098
  bbox [209,43,454,345]→[209,43,453,345],shift[0,0,−1,0]
  pose27 groomless vs neutral116,980px;pose27 vs pose9 baseline143,209px
  logs segments LOD0 6,094,372/LOD1 3,047,186;exit0
  fixed head poses now neutral,pose9 +yaw,pose27 −yaw;still no neck/shoulder/arm/cloth/
    intersection/Player LOD/temporal pop;test blocked on shared cargo lock,metrics ffmpeg
G5 round43 evidence: G5-1 PASS; config accepted subdiv1..4 default2,cards/physics placeholder;
  pose9 IoU0.980384;shape2 static PASS121/121 but seam1.516 and gravity partial fail
G4 round39 receipt: FAIL3/4;HEAD169b2b3…/digest32eb10d7… at23:10:20Z;G4-4 missing source data
G3 round35 candidate PASS4/4 signed:false snapshot0b386904…;Player9,assets5,Studio5
G2 round32 candidate PASS4/4 signed:false snapshot232bcd89…;focused56,Studio41,harness20
exposure CLI28/harness30 tools/Studio25;25 command variants
last full super-persona all-targets83 passed/0 failed/1 ignored (round25)
G6: attempt starting (lead-reported);tree digest1237d72e…,5,074 files/900,604,234 B;
  test log header04:08:42Z;no G6 receipt/result
```

The one ignored super-persona test is fixture-gated Humanoit handoff. G0
snapshot counts: persona all-targets274/0/7(library252/7),super62/1,assets86,
licence-boundary1,Python rights18. No full all-targets run.

## 1. Gates and evidence

| Gate / slice | Current evidence | Gap / next step |
| --- | --- | --- |
| **G0/G1 candidate PASS — unsigned** | G0 `17eeb21f…`; G1 `803d2ed1…` (four bullets). | signedfalse,trees not frozen;G1 thin second fixtures/no general-format,only freckle density active,source_assets/canonical_units absent;owner signatures;no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`;G2-1,G2-2(minimal-example),G2-3,G2-4 PASS;25 variants all surfaces;focused56,Studio41,harness20. | Owner signature required;candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — candidate PASS4/4, signed:false (round35)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md): snapshot `0b386904…`;G3-1,G3-2,G3-3,G3-4 PASS;Player persona_runtime9,assets persona_pack5,Studio dna_v28_preview5. | Owner signature required;candidate only. No-DNA packs keep labelled legacy263→808 fallback. |
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B);G4-1,G4-2,G4-3 PASS;G4-4 FAIL. Round40 missing-data+iris evidence. | G4-4 only remaining clause;primarily missing source data. No G4 candidate. |
| **G4-4 — FAIL; missing source data** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: no authored face SRMF,face Scatter,teeth SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter (7 warnings;coverage16rows,mhpkg_material11 pass);placeholders allzero/all255 not data. Face basecolor/normal overrides+all body channels exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty data and not sampled yet. v40 iris17/19 numeric;Iris006 pattern/palette missing;face_refinement13. | **Missing data cannot be fixed by code:** record unavailable+fallback/narrow clause;no fabrication. Code slice gray maps+final signed receipt. Micro masks/microdetail unshaded,146/158 unconsumed,no fail-closed missing-channel gate. **No G4-4 pass;G4 remains3/4.** |
| **G5 — FAIL1/3 (round44), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: HEAD`8b0c1cfa…`/digest`5f46545c…` at03:34:56Z (5,050 files/893,961,461 B);G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6. No heavy fixtures/renders rerun. | G5-1 PASS. G5-2/G5-3/G5-4 open below. **G5 not passed.** |
| **G5-1 — PASS (retained)** | Count auth all pass (281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts);all3 full-follower clay full-body accepted (board1920×960,715,282B,sha0c9afc1e…;png232,032/241,289/244,869B;sha e25d0e7b…/076e9505…/f62aa138…;clay-r42b.log239–246,exit0). | PASS. No formal hole metric;clay diagnostic not G6 material. |
| **G5-2 — FAIL; config accepted but hole metric NEGATIVE** | persisted GroomRenderConfig accepted (subdiv1..4 default2,cards_enabled=false,physics_enabled=false);cards/physics placeholder only;one Wavy packet persists widths/tint/geometry. Round44 hole metric (`g5_hole_metric.json`,script):mask>8/255 vs same-camera no-hair;root hit3×3 Updo974/6,487=15.0%,High1,236/5,912=20.9%,Wavy1,385/5,551=25.0%;mask frac0.572/1.219/1.245%;unhit rows127/108/102. crown2× top/right crown bare all3. | **NOT hole-free:** 0.57–1.25% mask;15–25% root hit;crown bare;subpixel strand dropout may inflate but not no-hole proof. No actual cards/LOD/persisted physics data/no effect. Persisted-LOD Studio capture build still pending(binary mtime12:53). G5-2 FAIL. |
| **G5-3 — FAIL; seam .36 area fails** | round43 shape2 static PASS121/121(worst+0.544269mm,area0.876207–1.199507,min dot0.979515,0 flips,0/0 overlap,top121/121,non-top363/363,677.4s). seam .55 2.757→1.516mm>1.0 FAIL. gravity-on partial114/121,timeout1800s,14 fails from750,worst0.196mm,13 flips,area0.820–1.199,stretch1.0761;labels950..1000 unmeasured/no final receipt. **Round44 seam .36:** seam2.757→0.992mm PASS;but frame0 area0.771–1.199<0.80,first25 measured frames0..200 all fail area,worst clearance0.478mm,0 flips,max stretch1.0557,0/0 pairs;stopped label200/no full121 run. | Seam .36 meets seam but breaks rest area from frame0;per-residual clamp/additional iterations not completed. Synthetic shoulder33/121 fail unchanged. Still FAIL. |
| **G5-4 — FAIL; 3 fixed head poses** | neutral IoU0.976214;pose9 +yaw IoU0.980384(masks22,187/22,134,diff439);**pose27 −yaw IoU0.979102**(masks22,642/22,531,diff477,area0.995098,bbox shift[0,0,−1,0]);mask intersection22,348/union22,825;pose27 vs pose9 baseline143,209px,vs neutral116,980px;segments6,094,372/3,047,186;all68,005 curves,exit0. | Three fixed head poses (neutral,pose9,pose27) but no neck/shoulder/arm(only TurnRig);hair only/no cloth/assembled;no intersection/tolerance/no3-quarter/profile/no Player LOD/temporal pop/acceptance threshold. Test blocked on shared cargo lock at wrap;metrics ffmpeg. Still FAIL. |
| **G6 — attempt starting (lead-reported)** | r45 tree digest at commit`1237d72e…` (5,074 files/900,604,234 B,sha`017b7567…` at04:07:28Z) and test log header at04:08:42Z exist; no G6 receipt/result. | No G6 claim. Record actual G6 audit evidence when it appears. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial:source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G7–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.** G5-2 hole metric
   negative (mask0.57–1.25%,root hit15–25%,bare crown);config accepted but
   cards/physics placeholders/no actual data;persisted LOD capture unverified.
   G5-3 seam .36 passes seam but rest area fails from frame0 (0.771–1.199);
   per-residual clamp/iterations not done;prior gravity-on partial114/121,
   14 fails,13 flips. G5-4 pose9/pose27 add two fixed head-turn poses but
   still hair-only/no cloth/intersection/Player LOD/temporal pop. No candidate.
2. **G6 attempt is starting (lead-reported).** r45 tree digest`1237d72e…` and a
   test log header exist; no G6 receipt/result yet. Do not claim a G6 result;
   record its receipt when it appears. G4-4 missing data remains
   the only G4 blocker;owner signatures G0–G3 required.
3. **G4-4:** record explicitly unavailable face SRMF/Scatter+teeth/eye
   SRMF/normal and fallback/narrow clause;code slice gray maps+final signed
   receipt;Iris006 pattern/palette absent→procedural numeric iris. No pass.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;
   groom editing;garment layer/seams/grading/fit/cloth simulation;animation
   retarget/face curves/playback;notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips,no adopted solver;ANSUR A3 fails;H06 opt-in;LOD1 Studio-only;iris
   opt-in/procedural;no authored maps/parity.
6. **Release:** no G6–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Pre-round45 G5 text says round44 hole metric untested/pose9 only/seam .55
  only; round44 now has negative hole metric,pose27 LOD IoU0.979102,seam .36
  attempt. **Gate states unchanged: G5 still FAIL1/3.**
- Pre-round44 G5 text says no two-shape settlement run and hair-only neutral
  LOD only; round44 accepts shape2 static PASS but seam/gravity fail,pose9
  IoU0.980384,render_config;G5 still1/3.
- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts count auth+all-three → G5-1 PASS,G5 stillFAIL1/3.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt FAIL0/4.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette + face/teeth/eye SRMF/Scatter
  remain missing source data. G4 staysFAIL3/4.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale; old
  body-controls docs limits.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round44](gates/G5-groom-cloth-receipt.md)
- [G5-2 hole metric](tina-hair-round44-g5-2-hole-metric.md) · [G5-4 pose27 LOD](research/g5-4-hair-lod-continuity.md) · [G5-2 config](tina-hair-round43-g5-2-config.md)
- [G5-3 shape2 RESULTS](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md) · [G5-3 seam36 boundary](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round44_seam_boundary.json) · [G5-3 static receipt](../../port_mounts/persona-tina-g5-3-second-shape/static_gate_receipt.json)
- [G5 round44 digest](gates/logs/G5-groom-cloth-r44-tree-digest.txt) · [G5 round43 digest](gates/logs/G5-groom-cloth-r43-tree-digest.txt)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
