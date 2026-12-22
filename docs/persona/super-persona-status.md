# Super Persona status

**Snapshot:** 2026-12-21 **22:38 CST**, round-46 status refresh (after the
round-46 G6 re-audit: G6-4 PASS; and round-45 G5 geometry-coverage/clip-pose
work).
[super-persona.md](super-persona.md) is the target specification;
[super-persona-gap-audit.md](super-persona-gap-audit.md) is the gap register.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified. “Verified” is component evidence, not a
signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL; no candidate. G5
round-44 re-audit remains FAIL — 1 PASS / 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3
FAIL, G5-4 FAIL; no candidate. G6 round-46 re-audit: FAIL — 1 PASS / 3 FAIL:
G6-4 PASS; G6-1, G6-2, G6-3 FAIL; no candidate; no G7.** No G7–G8 receipt; no signed
gate, parity or release-clearance claim. Keep current gate states; no G4/G5/G6
pass.

**Round-45 G5 findings do not change G5=1/3:** projected-strand geometry
coverage is consistent with sub-pixel rasterisation, not missing strands
(high-res capture still not run); persisted-LOD Studio capture still
unverified (build error); clip pose evaluator code added but **not compiled**
and no captures produced.

## G6 round-46 re-audit receipt (current G6 gate record)

[G6-render-export-receipt.md](gates/G6-render-export-receipt.md) / [JSON](gates/G6-render-export-receipt.json):
**FAIL — 1 PASS / 3 FAIL. G6-4 PASS (line-by-line re-audit); G6-1, G6-2,
G6-3 FAIL. No candidate; no G7.** Attempted 2026-12-22T04:31:50Z; recorded
04:40:00Z. Snapshot HEAD `9881e8d3…` ("Round45: G6 audit0/4; hair geometry
coverage and clip-pose evaluator"); clean-tree digest `a50458d1…` at
04:35:52Z (5,137 files /902,715,046 B). G6-4 source table:
[G6-not-matched-reaudit.md](gates/G6-not-matched-reaudit.md). Digest:
[G6-render-export-r46-tree-digest.txt](gates/logs/G6-render-export-r46-tree-digest.txt).

- **G6-1 FAIL:** no single fixed camera/light rig matrix of the complete
  assembled character (head+body+eyes+teeth+groom+outfit+material) at
  front/three-quarter/profile × neutral/blink/jaw/turn with truthful
  per-channel/texture/groom/cloth readout. Partial boards exist but G4-4 and
  G5 remain FAIL; earlier boards are clay-only/missing textures/partial groom.
  Smallest gap: fixed-rig3-view×4-state matrix with explicit unresolved/partial
  readout.
- **G6-2 FAIL:** export returns only in-memory `SuperPersonaExportReceipt
  {revision,canonical_digest,asset_ids}` after rights gate; no exporter
  materializes a self-contained package. `g1_import_probe` reopens a saved
  project JSON, not source-tree-free package; provenance validates metadata/
  tokens, not byte-level zero-UE-EULA/reference-byte proof. Need real export→
  empty-process reopen, geometry/evaluation/material digest compare, byte
  reference audit.
- **G6-3 FAIL:** no export→fresh-import evaluated parity roundtrip (evaluated
  hash,counts,capability report); relocation tests are document-folder only;
  no external-reference embedding/rejection proof for a distributable package.
- **G6-4 PASS (bookkeeping only):** [G6-not-matched-reaudit.md](gates/G6-not-matched-reaudit.md)
  classifies all15 rows of mhpkg-visual-board lines1241–1265 (commit1ef2b16ea):
  **4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified.** CLOSED: raw bind-pose
  geometry (G3 pass supersedes), no body (full-body boards exist), guide-only
  groom (G5-1 full-follower PASS), no authored colour (round8 tint mapping).
  11 accepted limitations (carried, not waived): clay-only material/SRMF
  placeholder, teeth/eyes texture gaps, no eye optics/occlusion, no cards/
  physics/textures, Messy seat, library provenance, all-parts overlap, no
  direct .mhpkg render, shape differences, optional missing content.
  **This closes the G6-4 recordkeeping requirement only:** G4-4 and
  G5-2/G5-3/G5-4 remain FAIL; G6-1/G6-2/G6-3 remain FAIL. No final G6 claim.

**Limits:** focused export test blocked behind shared cargo build lock (>5min)
and cancelled; no round45 result from that attempt. Evidence is checked-in
code/docs/tests review; no heavy render/export suite re-run. **G6 remains
FAIL1/3; no candidate; no G7.**

## G5 round-44 receipt (current G5 gate record; unchanged)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON:
**FAIL — 1 PASS /3 FAIL: G5-1 PASS; G5-2,G5-3,G5-4 FAIL; no candidate; no
G6.** Attempted03:31:42Z,recorded03:35:00Z; HEAD`8b0c1cfa…`/digest`5f46545c…`
at03:34:56Z (5,050 files/893,961,461 B);8 unrelated dirty excluded; prior
round43 archived. No new G5 receipt since round44.

- **G5-1 PASS:** count auth all pass (281,867 strands/3,380 guides/11,475,378
  verts/99,181 guide verts) and all3 full-follower clay full-body renders
  accepted: Updo112,791/High101,071/Wavy68,005;board1920×960,715,282B,
  sha0c9afc1e…;subdiv1 for G5 calls only. No formal hole metric/no-hole claim;
  clay diagnostic not G6 material.
- **G5-2 FAIL:** GroomRenderConfig accepted (subdiv1..4 default2,cards_enabled=
  false,physics_enabled=false);cards/physics placeholder no effect/no source
  data/no actual card geometry/atlas/groom sim state. Round44 hole metric
  negative (mask0.57–1.25%,root-hit15–25%,bare crown). Round45 geometry
  coverage below explains this as consistent with sub-pixel rasterisation; not
  proof of no holes. Persisted-LOD Studio capture still not verified (build
  error). No G5-2 pass.
- **G5-3 FAIL:** shape2 static PASS121/121 (worst+0.544269mm,area0.876207–
  1.199507,min dot0.979515,0 flips,0/0 overlap,top121/121,non-top363/363,
  677.4s); seam.55 1.516mm>1.0 fail; gravity-on114/121 partial fail (worst
  0.196mm,13 flips,labels950..1000 unmeasured). Round44 seam .36 gives0.992mm
  PASS but rest area fails frame0 0.771–1.199 (<0.80);25 measured frames all
  fail area;stoppedlabel200/no full121 run;per-residual clamp not completed.
- **G5-4 FAIL:** neutral IoU0.976214,pose9 IoU0.980384,pose27 IoU0.979102 —
  3 fixed head poses (neutral,±yaw),hair-only/Studio LOD0-1;still no
  neck/shoulder/arm,cloth,intersection/tolerance,three-quarter/profile,Player
  LOD1,temporal pop,predeclared acceptance threshold. Round45 clip evaluator
  below not compiled/no captures. Test compile blocked on shared cargo lock;
  metrics via ffmpeg.

## Round-45 G5 findings (post-audit; G5 still1/3)

### Geometry coverage — consistent with sub-pixel rasterisation, no no-hole claim

[tina-hair-round45-g5-2-coverage.md](tina-hair-round45-g5-2-coverage.md):
script `g5_full_groom_geometry_coverage.py`, receipt
`g5_geometry_coverage.json`. Every source strand vertex (all in frame) projected
with the same round44 camera; consecutive vertices per strand linked with
Bresenham1-px centreline→geometry mask G; rendered hair mask M=>8/255 vs
no-hair baseline.

| style | G px | M px | G∩M exact | G px with M in3×3 | vertices in frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 10,440 | 3,515 | 3,476 (98.9%) | 3,887 (37.2%) | 5,702,644 |
| HighPonytail | 16,926 | 7,492 | 7,430 (99.2%) | 8,161 (48.2%) | 2,657,543 |
| MessyWavy | 14,555 | 7,650 | 7,620 (99.6%) | 8,407 (57.8%) | 3,115,191 |

98.9–99.6% of rendered mask lies on projected geometry; geometry centreline
mask is2–3× larger and42–63% of geometry pixels lack rendered hair within3×3 —
consistent with sub-pixel strand widths (~0.00001–0.00025m,≈1.7mm/px at
640×960) losing pixels, not missing strands. Round44 root-hit15–25% is not by
itself evidence of a bald hole. **Still open:** higher-resolution same-camera
capture(e.g.1280×1920) not produced; no “no visible holes” claim. G5-2 remains
FAIL. Cards: only CardsAtlas textures/cached counts, no card quad/index/UV
dump; probe serialises no card buffers; cards_enabled=false placeholder.

**Persisted-LOD Studio capture still not verified:** retry build failed on
unrelated `PersonaSourceHair::VolumetricGroomClip` Eq derive at
persona_studio.rs:338; removed Eq (kept PartialEq), build still compiling at
wrap (0 errors so far). Prepared `Tina.g5-lod1.persona.json` expects3,047,186
packed segments vs6,094,372 and persisted render_config line. Not captured.

### Clip pose evaluator — implementation added, build blocked, no captures

[research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md)
Round45: `PersonaSourceHair::VolumetricGroomClip{clip:&'static str,time:f32}`;
`main.rs` tokens `clip:neck`→“Persona neck check”@0.6s,`clip:forearm`→
“Persona forearm check”@0.6s. `source_intake.rs::sample_glb_clip_world` samples
named clip translation/rotation/scale with linear/step and quaternion slerp,
computes node world matrices, uses posed_world for existing skinning;turn_frame
None for clip poses;morph-weight tracks rejected. **NOT VERIFIED/NO CAPTURES:**
`cargo check -p foreplay-editor --lib` blocked on build-directory file lock
(EXIT124);background cargo build still waiting at wrap. No clip:neck/forearm
LOD0/LOD1 silhouette (IoU/symdiff/bbox) produced; verified sweep remains
neutral+pose9+pose27. No three-quarter/profile capture. G5-4 still FAIL.

## G4 status (unchanged; current record round39)

[G4-look-receipt.md](gates/G4-look-receipt.md): **FAIL3/4,no candidate**:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; HEAD`169b2b3…`,digest`32eb10d7…` at
23:10:20Z (4,790 files/858,698,452 B). **G4-4 is primarily missing source
data:** no authored face SRMF/Scatter or teeth/eye SRMF/normal (7 explicit
warnings;no fabrication);face basecolor/normal overrides+all body channels
exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty
data and not sampled yet. Round40 authored iris wires17/19 numeric fields but
Iris006 pattern/palette missing (procedural only);mhpkg_material11 passed,
face_refinement13 passed. **No G4-4 pass;G4 remains3/4.**

## Evidence and test counts (reported round 46)

| Check | Result | Scope |
| --- | ---: | --- |
| G6 round46 re-audit | **FAIL 1 PASS /3 FAIL** | G6-4 PASS;G6-1,G6-2,G6-3 FAIL;no candidate;no G7 |
| G6 round46 snapshot | HEAD`9881e8d3…`;digest`a50458d1…` at04:35:52Z | 5,137 files/902,715,046 B |
| G6-4 | **PASS** | 15 rows:4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified;bookkeeping only |
| G6 export focused test | **blocked/cancelled (>5min cargo lock)** | no round45 result from that attempt |
| G5 round44 audit | **FAIL1/3** | G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6 |
| G5 round45 geometry coverage | **G∩M98.9–99.6%;G with M in3×3 37.2–57.8%** | consistent subpixel,not missing strands;no high-res capture/no-hole claim |
| G5 round44 hole metric | **15–25% root hit** | negative;round45 coverage explains;G5-2 FAIL |
| G5 round45 clip evaluator | **added, not compiled; no captures** | build lock/EXIT124;verified sweep neutral+pose9+pose27 only |
| G4 round39 receipt | **FAIL3/4,no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL;missing source data |
| Round40 G4 coverage | mhpkg_material11 passed | missing authored7 channels;no G4 pass |
| G3 round35 | **candidate PASS4/4,signed:false** | Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4,signed:false** | focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`);G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39 receipt): G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL. No candidate.
- **G5:** **FAIL — 1 PASS / 3 FAIL** (round44 receipt, HEAD`8b0c1cfa…`):
  G5-1 PASS;G5-2,G5-3,G5-4 FAIL. No candidate.
- **G6:** **FAIL — 1 PASS / 3 FAIL** (round46 receipt, HEAD`9881e8d3…`):
  G6-4 PASS;G6-1,G6-2,G6-3 FAIL. No candidate; no G7.
- **G7–G8:** no receipt. No G6/G7 claim; no signed gate/release clearance.

## Top remaining gates / latest priorities

1. **G6 at FAIL1/3 — G6-4 PASS, G6-1/G6-2/G6-3 still FAIL:** fixed-rig
   3-view×4-state assembled-character board with truthful per-channel readout;
   real self-contained export from a saved revision + empty-process reopen/
   digest compare + byte-level reference audit; evaluated export→fresh-import
   parity + every external-reference embedding/rejection proof. No G6
   candidate; no G7.
2. **G5-1 PASS; remaining G5-2/G5-3/G5-4.** G5-2 hole metric negative;
   round45 geometry coverage suggests subpixel rasterisation but high-res
   capture missing;cards/physics placeholders;persisted LOD capture
   unverified. G5-3 seam .36 passes seam yet rest area fails frame0;
   per-residual clamp/iterations not done; prior gravity partial114/121.
   G5-4 pose9/pose27 exist but clip evaluator added-not-compiled/no captures;
   no cloth/intersection/Player LOD/temporal pop. No candidate.
3. **G4-4 missing data** remains only G4 blocker: explicitly unavailable face
   SRMF/Scatter+teeth/eye SRMF/normal;fallback/narrow clause;gray maps+final
   signed receipt. Iris006 absent→procedural numeric iris. No G4 pass. Owner
   signatures G0–G3 remain.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;
   groom editing;garment layer/seams/grading/fit/cloth simulation;animation
   retarget/face curves/playback;notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips,no adopted solver;ANSUR A3 fails;H06 opt-in;LOD1 Studio-only;iris
   opt-in/procedural;no authored maps/parity.
6. **Release:** no G7–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round47 G6 text says round45 FAIL0/4; round46 re-audit now **FAIL1/3**:
  G6-4 PASS (15-row re-audit),G6-1,G6-2,G6-3 FAIL; no candidate/no G7.
- Pre-round46 G5 hole text says round44 negative result unresolved; round45
  geometry coverage shows rendered mask lies on projected strands, likely
  subpixel rasterisation — high-res capture still missing. G5 still1/3.
- Pre-round45 G5 text says round44 hole metric untested/pose9 only/seam .55
  only; round44 now has negative hole,pose27,seam .36.
- Pre-round44 G5 text says no two-shape settlement run and hair-only neutral
  LOD only; round44 accepts shape2 static PASS but seam/gravity fail,pose9
  IoU0.980384,render_config;G5 still1/3.
- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts count auth+all-three →G5-1 PASS,G5 still1/3.
- Pre-round41 G5 text says “audit starting”; round40 G5 receipt FAIL0/4.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette+face/teeth/eye SRMF/Scatter
  remain missing source data. G4 stays3/4.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale; old
  body-controls docs limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
