# Super Persona gap audit

**Snapshot:** 2026-12-21 **23:27 CST**, round-48 status refresh (after round47
G6 reference-byte gate and profile/studio LOD captures; round48 G6 re-audit in
progress). This
is the gap register for [super-persona.md](super-persona.md);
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
round-47 re-audit: FAIL — 2 PASS / 2 FAIL: G6-3 PASS,G6-4 PASS; G6-1 FAIL,
G6-2 FAIL; no candidate; no G7.** No G7–G8 receipt; no signed gate, parity or
release-clearance claim. **Keep current gate states; no G4/G5/G6 pass.**

**Round-47 change:** G6-3 moves to PASS (export→fresh-import evaluated-summary
parity,2 package tests pass); G6-4 PASS retained. G6-2 is partially moved
(self-contained package load works) but remains FAIL for native cooked-pack
provenance,byte-level zero-UE-EULA audit and material digest. G5 remains1/3:
round46 persisted-LOD Studio capture and clip:neck/forearm sweeps are verified
post-audit. **Round48 in progress:** round47 exact-byte reference gate and
profile/studio LOD captures recorded;round48 G6 re-audit has a byte-ledger test
log header05:26:54Z but no receipt yet;G6 remains2 PASS/2FAIL.

## Evidence run (reported round 47)

```text
G6 round47 re-audit: attempted2026-12-22T05:07:24Z;recorded05:15:00Z
HEAD9b986d02…;clean-tree digest1cec84a5… at05:09:01Z;5,169 files/905,198,125 B
7 unrelated dirty excluded
RESULT: G6 FAIL — 2 PASS /2 FAIL:G6-3 PASS,G6-4 PASS;G6-1 FAIL,G6-2 FAIL;no candidate;no G7
  G6-1 FAIL: no fixed-rig complete-character3view×4state matrix/truthful readout
  G6-2 FAIL: self-contained package load works,but not PersonaCookedPack/FPPERS01 native cook,
    no zero-UE-EULA/reference-byte audit,no material digest in manifest/package
  G6-3 PASS: export→fresh-import evaluated summary parity;2 export_package tests passed05:08Z,
    0.07s,EXIT0;source tree deleted;fresh child same revision/canonical/editable/evaluated
    digest/exact counts+capabilities/cleared ids/roles;tamper/refusal/escape pass.
    CAVEAT: evaluated_digest is stored evaluation summary(counts,geometry fingerprint,
    capabilities),not new DnaV28Evaluator run.
  G6-4 PASS:15 rows re-audited;4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified;bookkeeping only
  receipt inconsistency: G6-4 paragraph still says 'G6-1/G6-2/G6-3 remain FAIL' and Limits
    still mentions round45;Result+G6-3 section are authoritative: G6-3 PASS,G6-2 FAIL.
  evidence checked-in code/docs/tests review;no heavy render/export suite rerun
ROUND47 G6-2 reference-byte gate (post-audit;not a G6 pass/legal clearance):
  ReferenceByteLedger/Audit;built-in ledger 2,009 unique SHA-256 (370,787B;sha0dda6770…)
  from2,522 regular reference files(12,909,853,122B) across24 classes
  staging audit after all writes before rename→match removes staging RightsViolation;
  loader audits before accept;manifest optional reference_byte_ledger_sha256 must match
  reference_bytes lib6 passed incl opt-in probe;export_package2 passed;builder --write/--check
  scope:only whole-file exact copies;no re-encode/crop/subset/merge/derived/embedded/new-ref;
  no GLB chunk/external URI/texture pixel/brand/licence insight;no legal opinion;G6-2 FAIL
ROUND47 G5 clip:neck profile/studio:
  profile90° masks109,426/109,339;inter109,224;union109,541;symdiff317;IoU0.997106;
    bbox[94,69,466,511];area0.999205;shift0;profile vs front123,092px.
  studio18°yaw4°pitch masks87,017/86,966;inter86,835;union87,148;diff313;IoU0.996408;
    bbox[95,100,474,511];area0.999414;shift0;studio vs front109,721px.
  clip inventory exactly3;wardrobe fit check has no CLI token;no explicit shoulder/upperarm clip.
  sweep5 poses×2LOD×3views where available;G5-4 FAIL.
ROUND48 G6 re-audit: in progress,byte-ledger test log header05:26:54Z,no receipt.
ROUND46 G6 export package (basis of G6-3):
  super_persona::export_package; export_revision_package/load_revision_package
  manifest+project+CharacterDocument+sourceGLB+groom/garment sidecars;stages/renames;
  checks freshness/rights gate/hashes/receipts;loader rehash/regrade/reopen package-local.
  Pack minimal JSON+GLB,not PersonaCookedPack; only CharacterDocument GLB+groom+garment
  sidecars embedded;no look/materials/provider/.mhpkg;no FPPERS01 cook;stored summary digest.
ROUND46 G5 persistent-LOD capture VERIFIED:
  editor build completed binary22:46 build=0;same-binary front-head512².
  lod1 doc: 'strand LOD ·1(persisted render_config)';68005 curves;3,047,186 segments;
    292,529,856B;cap402,653,184;PNGsha6283814a8fc99d39…=round24 subdiv1.
  default: 'strand LOD ·2(persisted render_config)';6,094,372 segments;585,059,712B;
    cap805,306,368;PNGshad21635aad7a084a1…=round15 default.
  persisted config reaches Studio hero draw,halves segments/bytes;high-res coverage NOT run.
ROUND46 G5 clip poses VERIFIED (build exit0,6m58s,fresh binary22:59;512² front;68005):
  clip:neck:masks38,812→38,763;intersection38,353;union39,222;diff869;IoU0.977844;
    area0.998738;bbox same[122,44,445,445];baseline vs neutral89,576px.
  clip:forearm:masks35,362→35,260;inter34,886;union35,736;diff850;IoU0.976214;
    area0.997116;bbox[96,49,410,431]→[96,49,409,431];shift[0,0,−1,0];
    LOD0 vs neutral4,953px(arm moved),hair mask=neutral;baseline vs neutral4,980px,
    vs neck89,576px.
  sweep now5 fixed poses×2 LODs front:neutral,pose9,pose27,clip:neck,clip:forearm.
  still no shoulder/cloth/inter/PoT/profile/Player LOD/temporal threshold. G5-4 FAIL.
G4 round39 receipt:FAIL3/4;HEAD169b2b3…/digest32eb10d7…;G4-4 missing source data
G3 round35 candidate PASS4/4 signed:false;G2 round32 PASS4/4 signed:false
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
| **G5 — FAIL1/3 (round44), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: HEAD`8b0c1cfa…`/digest`5f46545c…` at03:34:56Z (5,050 files/893,961,461 B);G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6. No new G5 receipt since round44. | G5-1 PASS;G5-2/G5-3/G5-4 open below. Round46 LOD/clips post-audit. **G5 not passed.** |
| **G5-1 — PASS (retained)** | Count auth all pass (281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts);all3 full-follower clay full-body accepted(board1920×960,715,282B,sha0c9afc1e…;png232,032/241,289/244,869B;subdiv1 for G5 calls only). | PASS. No formal hole metric;clay diagnostic not G6 material. |
| **G5-2 — FAIL; persisted LOD VERIFIED, hole still unproven** | hole metric15–25% root-hit;round45 geometry coverage98.9–99.6% mask-on-geometry consistent subpixel;high-res capture missing. **Round46 persisted LOD verified:** lod1 doc→`strand LOD ·1(persisted render_config)`,68,005 curves,3,047,186 segments,292,529,856B,PNGsha6283814a…=round24 LOD1;default→subdiv2,6,094,372 segments,585,059,712B,PNGshad21635aa…=round15;halves segment/bytes. | Persisted config reaches Studio hero draw;still no no-hole proof/no high-res/card actual geometry/physics state/no source card dump. Still FAIL. |
| **G5-3 — FAIL; seam .36 area fails** | round43 static121/121 PASS;seam.55 1.516mm>1.0;gravity-on114/121 partial,14 fails,worst0.196mm,13 flips. Round44 seam.36:0.992mm PASS;area frame0 0.771–1.199<0.80,first25 measured frames0..200 all fail;worst clearance0.478mm,0 flips,max stretch1.0557,stoppedlabel200/no full121 run. | Per-residual clamp/additional iterations not completed;still need seam≤1.0 and complete121/121,zero flips. Synthetic shoulder33/121 unchanged. FAIL. |
| **G5-4 — FAIL; five poses×two LODs×three views where available** | neutral IoU0.976214;pose9 0.980384;pose27 0.979102;clip:neck front0.977844(diff869);clip:forearm front0.976214(diff850); **round47 profile clip:neck IoU0.997106(diff317,masks109,426/109,339) and studio18°yaw4°pitch0.996408(diff313,masks87,017/86,966),bbox shift0,all exit0;profile vs front123,092px,studio vs front109,721px.** GLB clips3;no explicit shoulder/upperarm clip,wardrobe fit check tokenless/not rendered. | Still no shoulder-girdle,combined hair+cloth,intersection/tolerance,Player LOD continuity,temporal pop/acceptance threshold. **Still FAIL.** |
| **G6 — FAIL 2 PASS /2 FAIL (round47), no candidate** | [G6-render-export-receipt.md](gates/G6-render-export-receipt.md)/JSON: HEAD`9b986d02…`/digest`1cec84a5…` at05:09:01Z (5,169 files/905,198,125 B); **G6-3 PASS,G6-4 PASS;G6-1,G6-2 FAIL**;no candidate;no G7. G6-1 no fixed-rig3view×4state matrix/truthful readout. G6-2 native cooked-pack provenance/byte-level zero-UE-EULA audit/material digest missing. G6-3 export→fresh-import evaluated summary parity (2 package tests pass). G6-4 bookkeeping pass(15 rows). | G6-1 FAIL,G6-2 FAIL. G6-3 PASS (caveat stored summary not new DnaV28 run). G6-4 PASS bookkeeping. **No G6 candidate;no G7.** |
| **G6-2/G6-3 export package (round46; now G6-3 PASS)** | [super-persona-g6-2-3-round46.md](super-persona-g6-2-3-round46.md):`export_revision_package`/`load_revision_package`;self-contained JSON+GLB dir with manifest revision/digests/rights policy+cleared ids/evaluation summary/file roles/provenance;export stages/renames/checks;loader only package rehash/re-gate/reopen. `cargo test ... export_package`→2 passed. Round47 G6-3 PASS. | **G6-2 still FAIL:** minimal package only,not PersonaCookedPack/FPPERS01;no cook from DNA;no byte-level zero-UE-EULA/reference audit;no material digest;look/materials/provider/.mhpkg not embedded;evaluation equality stored summary,not new DnaV28 run. |
| **G6-2 round47 reference-byte gate** | [super-persona-g6-2-byte-provenance-round47.md](super-persona-g6-2-byte-provenance-round47.md):`ReferenceByteLedger` built-in **2,009 digests**(370,787B,sha0dda6770…) from2,522 regular files(12,909,853,122B);staging audit before rename→match removes staging+RightsViolation;loader audit before accept;optional manifest `reference_byte_ledger_sha256` must match. `reference_bytes` lib6 passed incl opt-in probe;export_package2 passed;builder --write/--check. | **Exact whole-file copies only.** No re-encoded/cropped/subsetted/merged/derived/embedded/new reference detection;no GLB chunk/external URI/texture-pixel/brand-token/licence proof;no legal opinion;ledger mutable-tree snapshot. Post-audit/not re-audited;G6-2 still FAIL. |
| **G6-4 — PASS (round46 retained)** | [G6-not-matched-reaudit.md](gates/G6-not-matched-reaudit.md) covers all15 mhpkg-visual-board rows:4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified. CLOSED raw bind-pose geometry(G3),no body(full-body boards),guide-only groom(G5-1),no authored colour(round8 tint). | Bookkeeping-only pass;G4-4/G5-2/3/4 remain FAIL,G6-1/G6-2 remain FAIL. No final G6 claim. Receipt G6-4 paragraph stale says G6-3 FAIL;Result/G6-3 section say G6-3 PASS. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial:source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G7–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G6 at FAIL 2 PASS /2 FAIL: G6-3/G6-4 PASS;G6-1/G6-2 FAIL. Round48
   G6 re-audit in progress.** Need fixed-rig3-view×4-state complete-character
   matrix/truthful readout (G6-1);native PersonaCookedPack/FPPERS01 provenance
   or real pack,byte-level zero-UE-EULA/reference audit and material digest
   comparison(G6-2). Round47 exact-byte ledger does not close this. No G6
   candidate;no G7.
2. **G5-1 PASS; G5-2/G5-3/G5-4 remain FAIL.** Round46 verified persisted LOD
   and clip:neck/forearm sweeps (5 poses front),round47 adds profile+studio
   clip:neck(IoU0.997106/0.996408);no high-res no-hole proof,no cards/physics,
   G5-3 seam .36 area fail;no shoulder-girdle/cloth/intersection/Player LOD/
   temporal threshold. No G5 candidate.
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

- Pre-round48 G6 text says G6-2 lacks any reference-byte audit;round47 adds
  exact-byte ledger gate(post-audit,not re-audited;not a G6 pass/legal
  clearance). Round48 G6 re-audit log exists/no receipt.
- Pre-round48 G5 text says no profile/three-quarter LOD;round47 adds
  clip:neck profile/studio(IoU0.997106/0.996408);G5 still1/3,G5-4 FAIL.
- Pre-round47 G6 text says G6 1/3 or implementation-only; round47 re-audit is
  **FAIL 2 PASS /2 FAIL (G6-3/G6-4 PASS;G6-1/G6-2 FAIL)**. Receipt G6-4 paragraph has
  stale “G6-3 remain FAIL” line;Result/G6-3 section: G6-3 PASS.
- Pre-round47 G5 text says persisted LOD unverified/clip evaluator uncompiled;
  round46 now VERIFIED both (segments/bytes halved;5 poses front);no G5 pass.
- Pre-round46 G6 text says FAIL0/4;round46 FAIL1/3 (G6-4 PASS),round47
  FAIL2 PASS/2 FAIL (G6-3/G6-4 PASS).
- Pre-round45 G5 text says round44 hole metric unresolved;round45 geometry
  coverage consistent with subpixel;high-res missing;G5 still1/3.
- Pre-round44 G5 text says no two-shape settlement/hair-only neutral LOD;
  round44 accepts shape2 static PASS but seam/gravity fail,pose9 0.980384,
  render_config;G5 still1/3.
- Pre-round43 G5 text says all-three full-follower renders pending/G5 0/4;
  round43 accepts count auth+all-three→G5-1 PASS,G5 still1/3.
- Pre-round41 G4-4 text says no authored iris at all;round40 wires17/19
  numeric fields but Iris006 pattern/palette+face/teeth/eye SRMF/Scatter
  remain missing source data. G4 stays3/4.
- Pre-round35 G3 text says round34 FAIL3/4;round35 candidate PASS4/4
  supersedes it;old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale;old
  body-controls docs limits.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round44](gates/G5-groom-cloth-receipt.md) · [G6 round47](gates/G6-render-export-receipt.md) · [G6 round46 prior](gates/G6-render-export-receipt-round46.md) · [G6-4 reaudit](gates/G6-not-matched-reaudit.md) · [G6-2 byte gate](super-persona-g6-2-byte-provenance-round47.md)
- [G6-2/G6-3 round46 export package](super-persona-g6-2-3-round46.md) · [G5 round45 coverage and round46 persisted LOD](tina-hair-round45-g5-2-coverage.md) · [G5-4 round46 clips](research/g5-4-hair-lod-continuity.md) · [G5-2 hole metric](tina-hair-round44-g5-2-hole-metric.md)
- [G5-2 round43 config](tina-hair-round43-g5-2-config.md) · [G5-3 shape2 RESULTS](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md) · [G5-3 seam36 boundary](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round44_seam_boundary.json)
- [G6 round47 digest](gates/logs/G6-render-export-r47-tree-digest.txt) · [G6 round48 byte-ledger test](gates/logs/G6-render-export-r48-byteledger-tests-20261222T0529Z.log) · [G6 round47 export-package test](gates/logs/G6-render-export-r47-export-package-test-20261222T0512Z.log) · [G5 round44 digest](gates/logs/G5-groom-cloth-r44-tree-digest.txt)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md) · [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
