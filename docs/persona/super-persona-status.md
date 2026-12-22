# Super Persona status

**Snapshot:** 2026-12-21 **22:08 CST**, round-45 status refresh (after the
round-44 G5 follow-ups: negative hole metric, pose27 LOD, seam .36 boundary;
G6 attempt starting). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL; no candidate. G5
round-44 re-audit remains FAIL — 1 PASS / 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3
FAIL, G5-4 FAIL; no candidate.** No signed gate, parity or release-clearance
claim. **G6 attempt is starting (lead-reported):** G6 tree digest now exists at
commit1237d72e… (5,074 files/900,604,234 B,source sha017b7567… at04:07:28Z) and
a G6 test log header at04:08:42Z; no G6 receipt/result yet. No G6–G8 receipt.
Keep current gate states; no G4 or G5 pass.

**Round-44 G5 follow-ups (post-audit; no gate change):**
- **G5-2 hole metric is negative — NOT hole-free.** Full-follower masks only
  0.57–1.25% of full-body pixels; projected root pixels have hair evidence
  within3×3 only **15–25%**. Crown crop shows bare top/right crown for all3
  grooms. G5-2 FAIL remains.
- **G5-4 pose27** (opposite yaw): LOD0 masks22,642/LOD1 22,531, intersection
  22,348/union22,825,diff477,IoU**0.979102**,area ratio0.995098,bbox shift
  [0,0,−1,0]. Pose sweep now three fixed poses: neutral,pose9 +yaw,pose27
  −yaw; still head-only.
- **G5-3 seam .36:** uniform stronger seam scale gives residual2.757→**0.992mm**
  (≤1.0 threshold PASS) but rest area fails from frame0: ratio0.771–1.199;
  first25 measured frames0..200 all fail area; worst clearance0.478mm,0 flips,
  max stretch1.0557; stopped at label200/no full121 run. Still FAIL.

## G5 round-44 re-audit receipt (current G5 gate record)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md) / [JSON](gates/G5-groom-cloth-receipt.json):
**G5 still FAIL — 1 PASS / 3 FAIL. G5-1 PASS; G5-2,G5-3,G5-4 FAIL. No
candidate; no G6.** Attempted 2026-12-22T03:31:42Z; recorded03:35:00Z.
Snapshot HEAD `8b0c1cfa…` (includes round43 G5 work349ca9c9 and follow-up);
digest `5f46545c…` at03:34:56Z (5,050 files /893,961,461 B); eight unrelated
dirty files excluded. Prior:
[round43](gates/G5-groom-cloth-receipt-round43.md) archived. No round45 G5
receipt has appeared.

- **G5-1 PASS:** count auth all pass (281,867 strands,3,380 guides,
  11,475,378 vertices,99,181 guide vertices) and all3 full-follower clay
  full-body renders accepted: Updo112,791/High101,071/Wavy68,005 strands;
  board1920×960,715,282B,sha0c9afc1e…; PNG232,032/241,289/244,869B; subdiv1
  for G5 calls only. No formal hole metric/no-hole claim; clay diagnostic.
- **G5-2 FAIL:** persisted GroomRenderConfig accepted (subdiv1..4 default2,
  cards_enabled=false,physics_enabled=false); cards/physics are placeholder
  flags no effect/no source data/no actual card geometry/atlas/groom sim
  state. One Wavy packet persists widths/tint/geometry. Round44 hole metric
  negative (above); no-hole validation still FAIL. Persisted-LOD Studio capture
  still not verified: build was compiling at wrap, binary mtime12:53 (retry;
  unrelated errors fixed). 
- **G5-3 FAIL:** round43 shape2 static gate PASS121/121 (worst signed
  +0.544269mm,area0.876207–1.199507,min dot0.979515,0 flips,0/0 overlap,top
  changed121/121,non-top same363/363,677.4s). Seam2.757→1.516mm after.55 vs
  1.0mm normal attempt FAIL. Gravity-on partial FAIL:1800s timeout after
  114/121 measured frames(0..942),14 fails from750,worst0.196mm(<.20),
  area0.820–1.199,stretch1.0761,13 flips,0/0 pairs;labels950..1000
  unmeasured/no final receipt. Round44 seam .36 attempt is in the follow-up
  above (area fails from frame0); per-residual clamp/additional iterations
  not completed. Synthetic shoulder33/121 fail.
- **G5-4 FAIL:** round43 neutral front IoU0.976214;pose9 head-turn IoU0.980384
  (masks22,187/22,134,diff439); round44 pose27 opposite-yaw IoU0.979102
  (masks22,642/22,531,diff477); three fixed head poses (neutral,+yaw,−yaw).
  Still no neck/shoulder/arm pose,no cloth,no hair/cloth-body intersection/
  tolerance,no three-quarter/profile,no Player LOD1,no temporal pop threshold.
  Test compile still blocked on shared cargo lock at wrap: not recorded passed;
  metrics via ffmpeg raw-RGBA.

**Limits:** no heavy fixtures/renders re-run by that audit. The new round44
follow-up evidence is post-audit; G5 remains1/3 until re-audited. Round43
follow-ups (config, seam/gravity, pose9) were accepted in the round44 receipt.

## Round-44 G5 follow-up details (post-audit)

- **Hole metric** — [tina-hair-round44-g5-2-hole-metric.md](tina-hair-round44-g5-2-hole-metric.md):
  mask = RGB diff>8/255 vs same-camera no-hair baseline; expected root pixels
  unique projected source roots; hit = mask in3×3 neighborhood.
  Updo: mask3,515(0.572%),roots6,487,hit974,**15.0%**,unhit rows127(82–208).
  HighPonytail: mask7,492(1.219%),roots5,912,hit1,236,**20.9%**,unhit rows108
  (84–193). MessyWavy: mask7,650(1.245%),roots5,551,hit1,385,**25.0%**,unhit
  rows102(82–183). Crown2× crop board: top/right crown reads bare for all3;
  source widths0.00001–0.00025m are sub-pixel at640×960(~1.7mm/px), so some
  shortfall may be rasterization, but image is **not a no-hole proof**.
  `g5_hole_metric.json`,script `g5_full_groom_hole_metric.py`,crown board.
  G5-2 no-hole validation remains FAIL.
- **Pose27 LOD** — [research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md):
  TurnRig head frame27 of36, yaw−0.56rad(≈−32.1°),roll−0.06rad;512² front;
  files lod0-subdiv2-pose27 sha9db155ad…,lod1-subdiv1-pose27 sha aff8ac33…,
  baseline-pose27 sha a8338815…; all3 exit0,68,005 curves,subdiv2/1;LOD0/1
  segments6,094,372/3,047,186. Masks22,642/22,531;intersection22,348;union
  22,825;diff477;IoU0.979102;area ratio0.995098(−0.49%);bbox LOD0
  [209,43,454,345]/LOD1[209,43,453,345],shift[0,0,−1,0]. Pose27 groomless vs
  neutral116,980px;pose27 vs pose9 baseline143,209px (distinct). Only head
  TurnRig; no neck/shoulder/arm (GLB clips not evaluated by path). Still no
  cloth/intersection/Player LOD/temporal pop/acceptance threshold. Test added
  but blocked on shared cargo lock; metrics ffmpeg.
- **Seam .36** — [g5_3_round44_seam_boundary.json](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round44_seam_boundary.json)
  and RESULTS round44 note: `G13_SEAM_SCALE=0.36` shape2-only; seam
  2.757→**0.992mm** pass threshold, but rest render area frame0 ratio
  **0.771–1.199** (threshold0.80), first25 measured frames0..200 all fail;
  worst clearance0.478mm,0 flips,max edge stretch1.0557,0/0 pairs;stopped at
  label200/no full121 run. Per-residual clamp/additional iterations not
  completed. **G5-3 still FAIL.**
- **G6 attempt starting** — lead-reported; G6 r45 tree digest exists
  (commit1237d72e…,5,074 files/900,604,234 B,sha017b7567… at04:07:28Z) and a
  test log header at04:08:42Z; **no G6 receipt/result** at snapshot. No G6
  claim.

## G4 status (unchanged; current record round39)

[G4-look-receipt.md](gates/G4-look-receipt.md): **FAIL3/4,no candidate**:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; HEAD`169b2b3…`,digest`32eb10d7…` at
23:10:20Z (4,790 files/858,698,452 B). **G4-4 is primarily missing source
data:** no authored face SRMF/Scatter or teeth/eye SRMF/normal (7 explicit
warnings;no fabrication);face basecolor/normal overrides+all body channels
exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty
data and not sampled yet. Round40 authored iris wires17/19 numeric fields but
Iris006 pattern/palette missing (procedural only);`mhpkg_material`11 passed,
`face_refinement`13 passed. **No G4-4 pass;G4 remains3/4.**

## Evidence and test counts (reported round 45)

| Check | Result | Scope |
| --- | ---: | --- |
| G5 round44 re-audit | **FAIL 1 PASS /3 FAIL** | G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6 |
| G5 round44 snapshot | HEAD`8b0c1cfa…`;digest`5f46545c…` at03:34:56Z | 5,050 files/893,961,461 B |
| G5-1 | **PASS** | counts auth;all3 full-follower clay renders;board715,282B sha0c9afc1e… |
| G5-2 hole metric | **negative;15.0/20.9/25.0% root hit3×3** | NOT hole-free;crown bare all3;G5-2 FAIL |
| G5-3 seam .36 | seam0.992mm PASS;area fails from frame0 | ratio0.771–1.199;25/25 frames fail area;stopped label200 |
| G5-4 pose27 | **IoU0.979102;diff477px** | LOD0/1 masks22,642/22,531;head-turn only;3 fixed poses total |
| G4 round39 receipt | **FAIL3/4,no candidate** | G4-1,G4-2,G4-3 PASS;G4-4 FAIL;missing source data |
| Round40 G4 coverage | mhpkg_material **11 passed** | missing authored7 channels;no G4 pass |
| Round40 face_refinement | **13 passed** | authored iris17/19 numeric;Iris006 missing |
| Round40 Studio runtime-look | **1 passed** | default false;12/158 active |
| G3 round35 | **candidate PASS4/4,signed:false** | Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4,signed:false** | focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |
| G6 attempt | **starting, lead-reported** | tree digest1237d72e…;5,074 files/900,604,234 B;test log header04:08:42Z;no receipt/result |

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
- **G6:** attempt starting (lead-reported); r45 tree digest1237d72e… + test
  log header04:08:42Z exist; no G6 receipt/result yet.
- **G7–G8:** no receipt. No G6–G8 claim; no signed gate/release clearance.

## Top remaining gates / latest priorities

1. **G5-1 PASS; remaining G5 clauses G5-2/G5-3/G5-4.**
   G5-2: hole metric negative (15–25% root hit, bare crown); persisted config
   accepted but cards/physics placeholders/no actual data; no no-hole proof.
   G5-3: seam .36 passes1.0mm but rest area fails from frame0 (0.771);
   per-residual clamp/iterations not done; prior gravity-on partial114/121
   with14 fails,13 flips. G5-4: three fixed head poses now(neutral,pose9,
   pose27), best head-turn IoU0.979102; still hair-only/no cloth/intersection/
   Player LOD/temporal pop. No G5 candidate.
2. **G6 attempt is starting (lead-reported; no artifact yet).** Do not claim a
   G6 result; record its receipt when present. G4-4 missing data remains the
   only G4 blocker; owner signatures G0–G3 required.
3. **G4-4:** record explicitly unavailable face SRMF/Scatter+teeth/eye
   SRMF/normal and fallback/narrow clause; code slice gray maps + final signed
   receipt. Iris006 pattern/palette missing→procedural numeric iris. No pass.
4. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
5. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips,no adopted solver;ANSUR A3 fails;H06 opt-in;LOD1 Studio-only;iris
   opt-in/procedural;no authored maps/parity.
6. **Release:** no G6–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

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

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
