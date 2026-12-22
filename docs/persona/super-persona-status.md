# Super Persona status

**Snapshot:** 2026-12-21 **21:36 CST**, round-44 status refresh (after the
round-44 G5 re-audit accepting the round-43 follow-ups: second-shape seam/
gravity, pose9 LOD and persisted render config). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL; no candidate. G5
round-44 re-audit: still FAIL — 1 PASS / 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3
FAIL, G5-4 FAIL; no candidate.** No G6–G8 receipt; no signed gate, parity or
release-clearance claim. **Keep current gate states; no G4 or G5 pass.**

**Round-44 G5 re-audit accepts the round-43 follow-ups, but G5 remains
1 PASS / 3 FAIL:** second-shape static gate PASS but **seam FAIL** and
**gravity-on partial FAIL**; pose9 head-turn hair-only LOD IoU **0.980384**;
persisted `render_config` accepted with **3 tests pass** but G5-2 still FAIL.
No candidate; no G6. G5 remains1/3.

## G5 round-44 receipt (current G5 gate record)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md) / [JSON](gates/G5-groom-cloth-receipt.json):
**G5 still FAIL — 1 PASS / 3 FAIL. G5-1 PASS; G5-2,G5-3,G5-4 FAIL. No
candidate; no G6.** Attempted 2026-12-22T03:31:42Z; recorded03:35:00Z.
Snapshot HEAD `8b0c1cfa…` (includes round43 G5 work349ca9c9 and follow-up);
digest `5f46545c…` at03:34:56Z (5,050 files /893,961,461 B); eight unrelated
dirty files excluded. Prior:
[round43](gates/G5-groom-cloth-receipt-round43.md) archived.

### G5-1 PASS (count auth + all-three full-follower renders)

Counts all authenticate (281,867 strands,3,380 guides,11,475,378 vertices,
99,181 guide vertices; per-groom Updo112,791/1,087/5,702,644/54,911;
High101,071/1,578/2,657,543/34,991;Wavy68,005/715/3,115,191/9,279) and all3
full-follower clay full-body renders are accepted (subdiv1 for G5 calls only;
board1920×960,715,282B,sha`0c9afc1e…`;PNG232,032/241,289/244,869B,sha
`e25d0e7b…`/`076e9505…`/`f62aa138…`;clay-r42b.log239–246,exit0). No formal
hole metric; clay diagnostic not G6 material. **G5-1 PASS.**

### G5-2 FAIL — persisted render_config added; cards/physics still placeholders

[tina-hair-round43-g5-2-config.md](tina-hair-round43-g5-2-config.md):
`CharacterGroomReceipt` now carries persisted `render_config`:
`strand_lod_subdivisions`1..=4 (default2),`cards_enabled=false`,
`physics_enabled=false` explicit authored defaults; serde default keeps
legacy docs valid; accessor/`with_render_config` go through existing
`with_revised_authored_groom`/SetCharacterAuthoredGroom. Studio reads persisted
subdivision if no explicit CLI look override and logs it. Tests
`cargo test --locked -q -p super-persona --test character_document_groom`
→**3 passed** (defaults,1→roundtrip/legacy defaults,reject5,save→open retains
subdiv1+placeholder flags). **Still G5-2 FAIL:** cards_enabled/physics_enabled
are intent placeholders with no effect; no card geometry/atlas,no groom
simulation state,no source-recovered card/physics data,no no-hole fixed-camera
validation. Editor rebuild/capture to verify `3047186 packed segments` and
persisted-config log was still compiling at wrap — not recorded verified.

### G5-3 FAIL — shape2 static PASS but seam FAIL + gravity-on partial FAIL

[port_mounts/…/RESULTS.md](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md):
Tina with `build.muscle_mass=1.0` direct evaluator (Player rejects non-MHR
GLB), head included after16.263mm gap; thresholds predeclared.
- **Static G1 gate PASS121/121:** worst signed clearance **+0.544269mm**,
  area0.876207–1.199507,min normal dot0.979515,0 flips,0 head/0 body overlap
  pairs,top changed121/121,non-top same363/363,677.4s.
- **Seam FAIL threshold:** max seam residual **2.757mm** before and
  **1.516mm** after0.55 seam scale; predeclared threshold **1.0mm**. Fails even
  before dynamics (static gate test itself does not check seam).
- **Gravity-on partial FAIL:** accepted profile,1800s timeout stopped after
  **114/121** measured frames(0..942);14 fail frames from label750: worst
  signed clearance **0.196mm** (<0.20),area0.820–1.199,max stretch1.0761,
  **13 flips**,0/0 overlap; fail labels750,833,842,850,858,867,875,883,892,
  900,908,917,925,942;last7 labels950..1000 not measured/final receipt not
  written. Synthetic shoulder still33/121 fail (round21).
**G5-3 still FAIL/NOT PASSED.** Next: seam within threshold; complete
remaining gravity-on labels/final receipt.

### G5-4 FAIL — pose9 head-turn hair-only LOD numbers; still partial

[research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md):
new fixed camera512² pose9 (TurnRig head frame9≈0.56rad yaw;all68,005 curves;
groomless baseline). LOD0(subdiv2) hair mask**22,187**,LOD1(subdiv1)**22,134**;
intersection21,941,union22,380,symmetric diff**439**,**IoU0.980384**,area
ratio0.997611(−0.24%),bbox both[54,43,298,347],shift[0,0,0,0]. Pose really
changed: groomless pose9 vs neutral **116,686** RGB px;neutral hair mask35,362
vs pose9 22,187;pose-vs-neutral hair mask IoU0.143888,symdiff43,071. Logs:
68005 curves,segments LOD0 6,094,372/LOD1 3,047,186;all3 renders exit0.
**Still FAIL/un-audited:** only one non-neutral head-turn;no neck/shoulder/
arm;hair only/no cloth;no hair/cloth-body intersection or tolerance;no
three-quarter/profile;no Player LOD1;no temporal pop threshold;no predeclared
acceptance threshold. New pose9 test added but cargo test still blocked on
shared lock at wrap — not recorded passing;metrics via ffmpeg raw-RGBA probe.

## G4 status (unchanged; current record round39)

[G4-look-receipt.md](gates/G4-look-receipt.md): **FAIL3/4,no candidate**:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; HEAD`169b2b3…`,digest`32eb10d7…` at
23:10:20Z (4,790 files/858,698,452 B). **G4-4 is primarily missing source
data:** no authored face SRMF/Scatter or teeth/eye SRMF/normal (7 explicit
warnings;no fabrication);face basecolor/normal overrides+all body channels
exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D are defaults,not authored
beauty data and not sampled yet. Round40 authored iris wires17/19 numeric
fields but Iris006 pattern/palette missing (procedural only);
`mhpkg_material`11 passed,`face_refinement`13 passed. **No G4-4 pass;G4
remains3/4.**

## Evidence and test counts (reported round 44)

| Check | Result | Scope |
| --- | ---: | --- |
| G5 round44 re-audit | **FAIL 1 PASS /3 FAIL** | G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6 |
| G5 round44 snapshot | HEAD`8b0c1cfa…`;digest`5f46545c…` at03:34:56Z | 5,050 files/893,961,461 B |
| G5-1 | **PASS** | counts auth;all3 full-follower clay renders;board715,282B sha0c9afc1e… |
| G5-2 | FAIL | persisted render_config;`character_document_groom` **3 passed**;cards/physics placeholders only |
| G5-3 shape2 static | **PASS121/121** | worst clearance+0.544269mm;area0.876207–1.199507;0 flips,0 overlap;677.4s |
| G5-3 seam | **FAIL** | 2.757→1.516mm after0.55 scale vs1.0mm threshold |
| G5-3 gravity-on | **partial FAIL** | 114/121 measured;timeout1800s;14 fails;worst0.196mm;13 flips;labels950..1000 unmeasured |
| G5-4 pose9 | **IoU0.980384;diff439px** | hair-only head-turn,Studio LOD0/1;no cloth/multi-pose/Player proof |
| G4 round39 receipt | **FAIL3/4,no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL;missing source data |
| Round40 G4 coverage | mhpkg_material **11 passed** | missing authored7 channels;no G4 pass |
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
  (`0b386904…`);G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39 receipt): G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL. No candidate.
- **G5:** **FAIL — 1 PASS / 3 FAIL** (round44 receipt, HEAD`8b0c1cfa…`):
  G5-1 PASS;G5-2,G5-3,G5-4 FAIL. No candidate.
- **G6–G8:** no receipt; no G6 claim.

## Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.**
   G5-2: persisted render_config done but cards/physics are placeholders,
   no source data/no effect/no no-hole metric; need actual fields/no-hole
   fixed-camera proof. G5-3: shape2 static PASS yet seam1.516mm>1.0mm and
   gravity-on timeout at114/121 with14 fails,13 flips; fix seam, finish/
   rerun settlement and record receipt. G5-4: pose9 IoU0.980384 still
   hair-only/one non-neutral pose/front/no cloth/intersection/Player proof.
   No G5 candidate.
2. **G4-4 missing data is the only G4 blocker.** Record explicitly unavailable
   face SRMF/Scatter and teeth/eye SRMF/normal + fallback/narrow clause; code
   slice gray maps + final signed receipt. Iris006 pattern/palette missing→
   procedural numeric iris. No G4 pass. Owner signatures G0–G3 remain.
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

- Pre-round44 G5 text says no two-shape settlement run and hair-only neutral
  LOD only; round44 accepts shape2 static PASS but seam FAIL and gravity-on
  partial FAIL, pose9 IoU0.980384, persisted render_config (G5-2 still FAIL).
  **Gate states unchanged: G5 still FAIL1/3.**
- Pre-round43 G5 text says all-three full-follower renders pending or G5 0/4;
  round43 accepts all-three full-follower renders + count auth → G5-1 PASS,
  but G5 overall still FAIL1/3. Round42 receipt archived.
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

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
