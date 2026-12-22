# Super Persona gap audit

**Snapshot:** 2026-12-21 **22:38 CST**, round-46 status refresh (after the
round-45 G6 audit and round-45 G5 geometry-coverage / clip-pose work). This is
the gap register for [super-persona.md](super-persona.md);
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
G4-3 PASS,G4-4 FAIL; no candidate. G5 round-44 re-audit remains FAIL — 1 PASS
/ 3 FAIL: G5-1 PASS; G5-2 FAIL,G5-3 FAIL,G5-4 FAIL; no candidate. G6
round-46 re-audit: FAIL — 1 PASS / 3 FAIL: G6-4 PASS; G6-1, G6-2, G6-3
FAIL; no candidate; no G7.** No G7–G8 receipt; no signed gate, parity or release-clearance claim.
**Keep current gate states; no G4/G5/G6 pass.**

**Round-45 G5 findings do not change G5=1/3:** projected-strand geometry
coverage is consistent with sub-pixel rasterisation rather than missing
strands (high-resolution capture still not run); persisted-LOD Studio capture
still unverified (build error); clip pose evaluator code added but **not
compiled** and no captures. **G6 fails 1/3: G6-4 PASS; no G7.**

## Evidence run (reported round 46)

```text
G6 round46 re-audit: attempted2026-12-22T04:31:50Z;recorded04:40:00Z
HEAD9881e8d3…;clean-tree digesta50458d1… at04:35:52Z;5,137 files/902,715,046 B
RESULT: G6 FAIL — 1 PASS /3 FAIL: G6-4 PASS;G6-1,G6-2,G6-3 FAIL;no candidate;no G7
  G6-1 FAIL: no fixed-rig complete-character 3view×4state matrix/truthful channel readout
  G6-2 FAIL: export is in-memory receipt only,not self-contained package;no empty-process reopen/byte audit
  G6-3 FAIL: no export→fresh-import evaluated parity roundtrip;no external-reference embedding proof
  G6-4 PASS:15-row re-audit complete;4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified (bookkeeping only)
  focused export test blocked behind shared cargo lock >5min and cancelled:no round45 result
  evidence checked-in code/docs/tests review;no heavy render/export suite rerun
G5 round44 receipt (current):FAIL1/3;G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6
  HEAD8b0c1cfa…/digest5f46545c… at03:34:56Z;5,050 files/893,961,461 B
  no new G5 receipt round45
ROUND45 G5 geometry coverage (post-audit;no gate change):
  script g5_full_groom_geometry_coverage.py;receipt g5_geometry_coverage.json
  G=projected source strand centreline mask;M=rendered hair mask>8/255 vs no-hair
  Updo G10,440/M3,515;G∩M3,476(98.9%);G with M in3×3 3,887(37.2%);verts5,702,644
  High G16,926/M7,492;G∩M7,430(99.2%);G with M in3×3 8,161(48.2%);verts2,657,543
  Wavy G14,555/M7,650;G∩M7,620(99.6%);G with M in3×3 8,407(57.8%);verts3,115,191
  rendered mask lies on projected strands98.9–99.6%;G2–3× larger;42–63% G no rendered
  hair within3×3→consistent subpixel strand widths not absent;root hit15–25% not alone bald;
  high-res1280×1920 capture still not produced→no no-hole claim;G5-2 FAIL
  persisted-LOD Studio capture still not verified:retry build failed on unrelated
    PersonaSourceHair::VolumetricGroomClip Eq derive;removed Eq;still compiling at wrap
  cards:only atlas textures/counts,no cached card quad/index/UV dump;placeholder only
ROUND45 G5 clip pose evaluator (added;not compiled/no captures):
  PersonaSourceHair::VolumetricGroomClip{clip,time};tokens clip:neck→neck check@.6s,
  clip:forearm→forearm check@.6s;source_intake::sample_glb_clip_world samples named clip
  translation/rotation/scale linear/step+quaternion slerp,writes posed_world;turn_frame
  None;morph tracks rejected. cargo check blocked file lock EXIT124;background build
  still waiting at wrap;no clip neck/forearm LOD0/1 silhouette produced.
G4 round39 receipt:FAIL3/4;HEAD169b2b3…/digest32eb10d7…;G4-4 missing source data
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
| **G0/G1 candidate PASS — unsigned** | G0 `17eeb21f…`; G1 `803d2ed1…` (four bullets). | signedfalse,trees not frozen;G1 thin second fixtures/no general-format,only freckle density active,source_assets/canonical_units absent;owner signatures;no legal clearance. |
| **G2 — candidate PASS4/4, signed:false (round32)** | [G2-edit-receipt.md](gates/G2-edit-receipt.md): snapshot `232bcd89…`;G2-1,G2-2(minimal-example),G2-3,G2-4 PASS;25 variants all surfaces;focused56,Studio41,harness20. | Owner signature required;candidate only. Deeper features beyond minimal standard remain partial. |
| **G3 — candidate PASS4/4, signed:false (round35)** | [G3-rig-receipt.md](gates/G3-rig-receipt.md): snapshot `0b386904…`;G3-1,G3-2,G3-3,G3-4 PASS;Player persona_runtime9,assets persona_pack5,Studio dna_v28_preview5. | Owner signature required;candidate only. No-DNA packs keep labelled legacy263→808 fallback. |
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B);G4-1,G4-2,G4-3 PASS;G4-4 FAIL. Round40 missing-data+iris evidence. | G4-4 only remaining clause;primarily missing source data. No G4 candidate. |
| **G4-4 — FAIL; missing source data** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: no authored face SRMF,face Scatter,teeth SRMF,teeth Scatter,eyes normal,eyes SRMF,eyes Scatter (7 warnings;coverage16rows,mhpkg_material11 pass);placeholders allzero/all255 not data. Face basecolor/normal overrides+all body channels exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty data and not sampled yet. v40 iris17/19 numeric;Iris006 pattern/palette missing;face_refinement13. | **Missing data cannot be fixed by code:** record unavailable+fallback/narrow clause;no fabrication. Code slice gray maps+final signed receipt. Micro masks/microdetail unshaded,146/158 unconsumed,no fail-closed missing-channel gate. **No G4-4 pass;G4 remains3/4.** |
| **G5 — FAIL1/3 (round44), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: HEAD`8b0c1cfa…`/digest`5f46545c…` at03:34:56Z (5,050 files/893,961,461 B);G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6. No new G5 receipt round45. | G5-1 PASS;G5-2/G5-3/G5-4 open below. **G5 not passed.** |
| **G5-1 — PASS (retained)** | Count auth all pass (281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts);all3 full-follower clay full-body accepted(board1920×960,715,282B,sha0c9afc1e…;png232,032/241,289/244,869B;subdiv1 for G5 calls only). | PASS. No formal hole metric;clay diagnostic not G6 material. |
| **G5-2 — FAIL; geometry coverage consistent with subpixel, not no-hole** | Round44 hole metric negative15–25% root hit,bare crown,mask0.57–1.25%. Round45 `g5_geometry_coverage.json`:G=projected centreline;M=rendered hair>8/255;Updo G10,440/M3,515/G∩M3,476=98.9%/G with M3×3 3,887=37.2%;High16,926/7,492/7,430=99.2%/8,161=48.2%;Wavy14,555/7,650/7,620=99.6%/8,407=57.8%;all vertices in frame. | 98.9–99.6% rendered mask lies on projected hair;G2–3× larger;42–63% G no rendered hair3×3→consistent subpixel widths losing pixels,not absent strands;root-hit15–25% not alone bald evidence. **High-res1280×1920 capture not produced→no no-hole claim.** persisted LOD capture still unverified;cards/physics placeholder/no dump. FAIL. |
| **G5-3 — FAIL; seam .36 area fails** | round43 static121/121 PASS; seam.55 1.516mm>1.0;gravity-on114/121 partial,14 fails,worst0.196mm,13 flips. Round44 seam.36:seam0.992mm PASS;rest area frame0 0.771–1.199<0.80,first25 measured frames0..200 all fail;worst clearance0.478mm,0 flips,max stretch1.0557,stoppedlabel200/no full121 run;per-residual clamp/iterations not completed. | Still FAIL. Need per-residual seam clamp/additional iterations; complete/rerun settlement to121/121 zero flips. Synthetic shoulder33/121 unchanged. |
| **G5-4 — FAIL; clip evaluator added-not-compiled** | neutral IoU0.976214;pose9 0.980384;pose27 0.979102; masks22,642/22,531,diff477,bbox shift[0,0,−1,0],three fixed head poses. Round45 `VolumetricGroomClip{clip,time}`;tokens clip:neck,clip:forearm;sample_glb_clip_world named clip tracks linear/step+slerp→posed_world;turn_frameNone;morph tracks rejected. | `cargo check -p foreplay-editor --lib` build lock EXIT124;background build still waiting at wrap: **not compiled,no captures**. No clip neck/forearm LOD0/1 silhouette;verified sweep remains neutral+pose9+pose27;no cloth/intersection/tolerance/profile/Player LOD1/temporal pop/acceptance. Still FAIL. |
| **G6 — FAIL1/3 (round46), no candidate** | [G6-render-export-receipt.md](gates/G6-render-export-receipt.md)/JSON: HEAD`9881e8d3…`/digest`a50458d1…` at04:35:52Z (5,137 files/902,715,046 B);G6-1 FAIL no fixed-rig3view×4state complete-character matrix/truthful readout;G6-2 FAIL export in-memory receipt only,no self-contained package/empty-process/byte audit;G6-3 FAIL no export→fresh-import evaluated parity/external-reference proof;G6-4 PASS (15 rows:4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified;bookkeeping only). | G6-1/G6-2/G6-3 FAIL;G6-4 PASS. Focused export test blocked shared cargo lock>5min cancelled;no heavy rerun. **G6 still FAIL1/3;no candidate;no G7.** |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial:source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G7–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G6 at FAIL1/3 — G6-4 PASS; G6-1/G6-2/G6-3 FAIL:** fixed-rig3-view×4-state
   assembled-character board with truthful per-channel readout;real self-
   contained export from a saved revision + empty-process reopen/digest compare
   + byte-level reference audit;evaluated export→fresh-import parity + every
   external-reference embedding/rejection proof. No G6 candidate;no G7.
2. **G5-1 PASS; remaining G5-2/G5-3/G5-4.** G5-2 hole metric negative;
   round45 geometry coverage suggests subpixel rasterisation but high-res
   capture missing;cards/physics placeholders;persisted LOD capture unverified.
   G5-3 seam .36 passes seam yet rest area fails frame0;per-residual clamp not
   done;prior gravity partial114/121. G5-4 pose9/pose27 exist but clip
   evaluator added-not-compiled/no captures;no cloth/intersection/Player LOD/
   temporal pop. No candidate.
3. **G4-4 missing data** only G4 blocker: record explicitly unavailable face
   SRMF/Scatter+teeth/eye SRMF/normal;fallback/narrow clause;gray maps+final
   signed receipt;Iris006 absent→procedural numeric iris. No G4 pass. Owner
   signatures G0–G3 remain.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;
   groom editing;garment layer/seams/grading/fit/cloth simulation;animation
   retarget/face curves/playback;notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips,no adopted solver;ANSUR A3 fails;H06 opt-in;LOD1 Studio-only;iris
   opt-in/procedural;no authored maps/parity.
6. **Release:** no G7–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Pre-round47 G6 text says round45 FAIL0/4; round46 re-audit now **FAIL1/3**:
  G6-4 PASS (15-row re-audit),G6-1,G6-2,G6-3 FAIL;no candidate/no G7.
- Pre-round46 G5 hole text says round44 negative result unresolved; round45
  geometry coverage shows rendered mask lies on projected strands,likely
  subpixel rasterisation;high-res capture missing. G5 still1/3.
- Pre-round45 G5 text says round44 hole metric untested/pose9 only/seam .55
  only; round44 now has negative hole,pose27,seam .36.
- Pre-round44 G5 text says no two-shape settlement run and hair-only neutral
  LOD only; round44 accepts shape2 static PASS but seam/gravity fail,pose9
  IoU0.980384,render_config;G5 still1/3.
- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts count auth+all-three→G5-1 PASS,G5 still1/3.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt FAIL0/4.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette+face/teeth/eye SRMF/Scatter
  remain missing source data. G4 stays3/4.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale; old
  body-controls docs limits.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round44](gates/G5-groom-cloth-receipt.md) · [G6 round46](gates/G6-render-export-receipt.md)
- [G5-2 hole metric](tina-hair-round44-g5-2-hole-metric.md) · [G5-2 round45 coverage](tina-hair-round45-g5-2-coverage.md) · [G5-4 LOD/clip evaluator](research/g5-4-hair-lod-continuity.md) · [G5-2 config](tina-hair-round43-g5-2-config.md)
- [G5-3 shape2 RESULTS](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md) · [G5-3 seam36 boundary](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round44_seam_boundary.json)
- [G6 round46 digest](gates/logs/G6-render-export-r46-tree-digest.txt) · [G6 round45 inventory](gates/logs/G6-render-export-r45-inventory.txt) · [G5 round44 digest](gates/logs/G5-groom-cloth-r44-tree-digest.txt)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
