# Super Persona gap audit

**Snapshot:** 2026-12-22 **05:47 CST**, round-76 status refresh (after round74
G6 re-audit 2/4,round75 cloth combo,round73 XPBD state;G7 candidate PASS4/4
unsigned;G4 3/4,G5 1/4,G6 2/4;no G8). This
is the gap register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; the round-76 verification run below re-ran `super-persona --all-targets` and `foreplay-persona --lib`.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

**Round-59 G7 candidate PASS — 4/4 unsigned (current):** attempted08:59:06Z,
recorded09:05:00Z;HEAD`7bd19e50…`/digest`42fd8371…` at09:01:11Z (5,438 files/
944,989,415 B);six unrelated dirty excluded;prior round57. **G7 candidate PASS
—4 PASS/0 FAIL,unsigned;G7-1,G7-2,G7-3,G7-4 PASS;no G8.** G7-2 on predeclared
round59 contract(thresholds identical round57),L2 budgets68,005/67,005/66,005/
65,005:6m IoU.999769,symdiff1,gap0,hole1px.0231%,pop1×2,δ1;18m IoU1.0,
gap0,hole0,pop1×1,δ0;45m IoU1.0,gap0,hole0,pop0,δ0. L1 68,005/66,005/64,005/
62,005 failed only6m pop3×4(area6). 19 actual Player1280×720/FOV60 Metal
hardware captures per candidate;tier assignments both directions;state rev0,
skins2,clips3,controls{};triangles12,328,232/12,148,976/11,969,860/11,790,576;
groom−1,000/tier;shared non-groom draws invariant.0.1m camera steps descriptive
only. Residual:small groom-only LOD,no alternate body/cloth LOD. Receipt
metadata says round58/contract-round57 while metrics cite round59(thresholds
identical);contract+probe same commit. **Gate-order: gate candidate allowed
with prior gates open;program/release candidate requires G0–G7 and G8 only after
all pass. G6 FAIL2/4,G4 3/4,G5 1/3 → not overall release candidate,no G8
attempt,no signed gate.**

**Round-57 G7 criterion/source clarification (prior):** attempted08:20:13Z,
recorded08:27:00Z;HEAD`e0fb57b2…`/digest`2f0008ce…` at08:22:57Z (5,395 files/
941,463,964 B);3 dirty excluded;prior round56. **Gate unchanged FAIL3 PASS/
1FAIL;G7-1/G7-3/G7-4 PASS;G7-2 FAIL;no candidate/no G8.** Authoritative
shipping resolution/FOV/camera:Player default1280×720 (Oxide/trial1280×720,
temple1152×648,generic800×600;Resized actual);active scene first Camera3D
position/target/fov(default60°,clamp15–120),else default position(0,5,10),
fov_y60°;tier distance after look_at to instance origin. Studio preview512²/
FOV35 own camera is not authoritative;round56 512×6/d has no projection
metadata(sanity only). Round56 hair IoU≥.98+symdiff≤1% not qualifying
(post-measurement,no FOV info,forbids groom reduction).
**Round57 predeclared contract first:** IoU≥.99,gap≤2×2,hole≤.05%,outside-hair
δ≤8,boundary pop≤2×2. Conservative Studio512²/FOV35 full-body ladder (not
Player):budgets68,005/60,000/50,000/40,000;segments6,094,372/5,377,016/
4,480,838/3,584,718;bytes585,059,712/516,193,536/430,160,448/344,132,928.
Scaled boundaries:IoU1.0 all,gaps0;hole passes6m(1px.0238%) but FAIL18m
(6px1.1719%);boundary pop FAIL6m(8×6),18m(3×3),pass45m(2×1);outside-hair
FAIL all3(maxδ12/14/15,counts1/3/5). Still not actual Player1280×720/FOV60;
even approximation fails contract. **G7-2 FAIL,no candidate.**

**Round-56 G7 criterion clarification (prior):** attempted08:12:21Z,recorded
08:18:00Z;HEAD`1aedb582…`/digest`ca13976c…` at08:12:52Z (5,392 files/
941,235,697 B);six dirty excluded;prior round54. **Gate unchanged:FAIL3 PASS/
1FAIL;G7-1/G7-3/G7-4 PASS;G7-2 FAIL;no candidate/no G8.** G7-2 ruling:
predeclared distance-scaled no-visible-gap comparison may suffice;shared
non-groom draws allowed;alternate body/cloth mesh/impostor billboard not
required. Genuine tier delta=groom budget ladder;shared draws must be
reported invariant,not LOD reduction. **Required:** generic published-revision
Player path+actual tiers<6/<18/<45/≥45m and boundary assignments;per-tier
delta+shared-draw invariant proof;machine-readable tolerance contract before
capture(actual viewport/FOV/camera/pose;actual and boundary distances;
silhouette IoU/symdiff,gap/hole pixels,non-LOD colour delta,boundary pop);
GPU no-visible-gap receipts. **FAIL now:**fixed512² close view;hair mask IoU
.904/.818/0 with no declared tolerance;no actual-distance/boundary-pop test;
no GPU acceptance. CPU SoftwareFallback report only. No need to block on alt
meshes if the actual-distance evidence passes.

**Round-54 G7 re-audit (prior):** FAIL — 3 PASS /1 FAIL; G7-1 PASS,G7-3
PASS,G7-4 PASS;G7-2 FAIL;no candidate/no G8. Attempted07:53:03Z,recorded
07:56:00Z;HEAD`ba41d4a7…`/digest`1931d606…` at07:53:35Z (5,378 files/
939,574,099 B);G6 remains2/4. G7-2 four-tier Studio captures:budgets68,005/
34,002/17,001/0;segments6,094,372/3,047,218/1,523,620/0;bytes585,059,712/
292,532,928/146,267,520/0;hair mask IoU .904019/.817876/0;loss3,396/6,443/
all;outside hair ≤4 levels Near/Crowd,2 Impostor;shared non-groom draws
invariant;round56 clarifies alt mesh not required,blocker is missing actual-
distance GPU tolerance receipt. G7-3 PASS:UDP loopback OSC bound to shared
selection token;set_title/undo with expected_revision,stale/old-token reject;
round53 Studio undo proof carries. No G7 candidate/no G8.

**Round-58 actual Player capture (post-audit;no new gate receipt;gate unchanged):**
[report](research/g7-2-player-round58.md)/probe. `foreplay-player/examples/
g7_2_player_lod_capture.rs`;19 GPU captures at1280×720 FOV60 in
`port_mounts/persona-g7-2-player-round58/` (PNG+RGBA8,receipt,metrics);generic
PortablePersonaScene::load,Tina rev0,scene Camera3D fov60,distances3..60m;
Apple M5 Metal hardware all19 used_hardware_gpu=true,no SoftwareFallback.
Tiers both directions at6/18/45;budgets68,005/60,000/50,000/40,000;triangles
12,328,232/10,893,520/9,101,164/7,308,924;same rev/skins/clips/controls/groom
counts;draw calls12/10 groomless;no cloth playback state. Round57 contract
unchanged. Same-distance boundaries:Hero→Near@6m masks4,336/4,331,IoU.998386,
symdiff7,hair291,gap0,hole1px.0231%,pop76px/37comps/largest5×3,outside maxδ1;
Near→Crowd@18m 496/495,IoU.997984,gap0,hole0,pop25/14/largest3×3,outside1;
Crowd→Impostor@45m82/82,IoU1.0,gap0,hole0,pop10/1/largest4×4,outside0.
**4/5 checks PASS all:**IoU≥.99,gap≤2×2=0,hole≤.05%,outside-hairδ≤8(max1).
**boundary-pop≤2×2 FAIL all3**(5×3,3×3,4×4). 0.1m crossings worse:3237px/
103/largest96×170;261/36/10×23;28/10/4×3. **G7-2 FAIL only boundary-pop;
no gate change/no candidate/no G8.**

**Round-59 predeclared tolerance contract (prior;fulfilled by G7-2 candidate PASS):**
[G7-2-tolerance-contract-round59.json](gates/G7-2-tolerance-contract-round59.json):
declared before round59 captures;thresholds/metrics byte-identical to round57,
unchanged. Supersedes only budget ladder after round58 boundary-pop failure.
L1 68,005/66,005/64,005/62,005;L2 68,005/67,005/66,005/65,005;L3 68,005/
67,505/67,005/66,505;run L1 then L2 if fail then L3,report first passing all3;
thresholds never change. Round59 L1 failed6m pop3×4;L2 passed all boundaries;G7 candidate PASS4/4 unsigned.

**Round-55 G4 re-audit (current):** FAIL — 3 PASS /1 FAIL;G4-1/G4-2/G4-3 PASS;
G4-4 FAIL;no candidate. Attempted08:08:57Z,recorded08:15:00Z;HEAD`a869d58b…`/
digest`562d1f74…` at08:10:01Z (5,391 files/941,152,291 B). Authored local DCC
2048² eye basecolour L/R wired to t_eye_albedo (sha f1d8a057…/e31d3622…);
adapted1024² normal wired(t_eye_normal,strength.35);old eye-band-v2 sclera-like
gate169→6 retired superseded. Still FAIL:no authored eye SRMF/roughness/
metallic/fuzz;normal approximate/no orientation ground truth;no teeth SRMF;no
per-texel face SRMF/Scatter/micro masks;146/158 active fields unconsumed;no
all-surface supplied-channel receipt (round60 bounded fail-closed hero gate
exists);local-only licence.

**Round-60 G4-4 eye-channel absence+hero gate (no new receipt):**
[face-skin-round60-eye-channel-absence.md](research/face-skin-round60-eye-channel-absence.md):
no authored eye roughness/metallic/fuzz/SRMF map or value in look JSON,DCC
bake receipts/raw set,PersonaEyeBake.cpp,both GLBs. Character.glb .22 roughness/
0 metal is hardcode in attach_persona_dcc_eyes.py,not authored;eye shader has
analytic specular only. Adds pure fail-closed authored_hero_output_allowed:
true only empty;MC Tina8 blockers;example HERO GATE FAIL;round60 test1 passed;
bounded example-level,not whole-renderer retrofit. G4-4 FAIL3/4.
**Round-60 G5-3 solver boundary:** 16×4/seam.55 measured labels0–217(27/121),
0fail,worst.367,area.819–1.199,dot.731,flips0,stretch1.0359;16×2 same range
worst.411,area.82–1.199,dot.537,stretch1.0557;no full run. Seam topology fixed
1.516mm,unaffected by substeps;needs seam-geometry change. 32×2/alternate
ordering not run;defaults unchanged. G5-3 FAIL.

**Round-61 G5-3 shorts simulation alternative — FAIL (no new receipt):**
[shorts boundary JSON](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round61_shorts_boundary.json):
CA_ARCJ_SHORTS LOD0(ChaosClothAsset_1;render6032/sim5459,10648 sim faces,10
patterns);nearest map covers5459 sim verts,seam residual0.000mm(≤1.0 PASS;
avoids top1.516mm seam). Lenient loader16 non-manifold edges;16112 edges/296
boundary/15800 interior. **Static shorts 0/121 pass both shapes:**shape1
worst−1.485mm,43,543 body pairs;shape2 worst−1.563mm,48,787 pairs;head0,
area1.0,dot1.0,flips0. One-step shape2 gravity-on:flips266,dot−.999,area
.733–1.217,worst.459mm,stretch1.2141;gravity-off:flips275,dot−.999,area
.781–1.215,worst.467mm,stretch1.2128. No full gravity run;needs prepared
shorts fit/settle;`garment_sim_tina_shorts_static_gate` FAILED(2 tests,exit101;
305.2s/524.5s logs). **G5-3 remains FAIL;G5 1/4.**

**Round-62 G5-2 derived cards — persistence PASS,quality FAIL (no new receipt):**
[tina-hair-round62-g5-2-cards.md](tina-hair-round62-g5-2-cards.md):68,005
MessyWavy strands/3,115,191 verts,715 guides→`StrandToCardBaker::bake_cards`
8,564 quads,4×4 atlas;geometry sha bc6b8610…,atlas sha2ffe8be1…;provenance
`strand_to_card_baker_derived`(not source cards). GroomCardsReceipt persisted
on CharacterGroomReceipt.cards;Tina copy reopen verified;physics defaults
damping.1/collision.01/gravity1.0 persisted,physics_enabled false;
`character_document_groom`4 passed incl round62 save/reopen;Eq dropped for
f32. Env-opt-in Studio card-only capture512²:mask85,873 vs strands35,459(2.4×),
spec41.356 vs7.583,meanL12.79 vs23.42,chroma11.65 vs23.69,hairline97/97 vs
63/97;broad dark face/eye/temple strips→over-coverage not quality. Physics is
persisted defaults only/no solver. **G5-2 FAIL;G5 1/4.**

**Round-70 G5 re-audit — current G5 gate record, still FAIL1/3:** attempted
10:59:17Z,recorded11:05:00Z;HEAD`eb9c1612…`/digest`ac738f4c…` at11:01:08Z
(5,579 files/957,558,289 B);prior round44. G5-1 PASS;G5-2/G5-3/G5-4 FAIL;no
candidate. G5-2 best candidate mask30,497/35,459(86%),hairline67/97,chroma
22.78/23.69,spec6.74/7.58,L21.93/23.42,a*8.90/13.81;5mm non-cross;geometry
f2f5b33f…,atlas8962f7d0…;no formal hole proof:front11/689 vs3/75,profile
36/6,145 vs22/2,272. **Round73 XPBD state:** full13,824B particle state
(288×48B,16 guide strands) persisted sha b8f02459…;reopen verifies+re-injects
288 particles+one GPU step→852cae03… changed;tests4 pass;example-only,not
Studio render. Cross widths3.5/4.0/4.5mm worsen front holes13–14/2.36–3.53k
vs689;reverted5mm. **Round75 cloth combo:** seam.36→.992mm PASS;frame0
ratio .771–1.199/.772–1.199/.772–1.200/.771–1.199 fail area.80 for seam-only/
+area.25/+area.5/+strain.95/1.2;worst.781,flips0;no121/gravity continuation;
area/strain no-op on unchanged sim rest. G5-3 FAIL. **G5 remains1/4;no new
receipt after round70.**

**Round-74 G6 re-audit — current G6 gate record, still FAIL2/4:** [receipt](gates/G6-render-export-receipt.md)
attempted11:35:10Z,recorded11:45:00Z;HEAD`da4469d0…`/digest`09a8eb88…` at
11:39:27Z (5,602 files/960,122,065 B);prior round49. G6-3/G6-4 PASS;G6-1/G6-2
FAIL;no candidate. G6-1 truthful declaration readout but1536×2048/12×512²
board is PARTIAL head-focused not full-body;teeth_lod0_mesh+cartilage_lod0_mesh
unassigned,missing channels/lighting;not final. G6-2 byte_level_zero_ue_eula_
verified still false,metadata flags only,exact-file ledger;DCC maps local-only,
card atlas/XPBD not exported. G6-3 export_package **3 passed**(110.30s;not
card geometry);G6-4 retained15 rows. **No G6 candidate/no G8.**

**Round-53 G7 re-audit (prior):** FAIL — 2 PASS /2 FAIL; G7-1 PASS,G7-4
PASS;G7-2 FAIL,G7-3 FAIL; no candidate,no G8. Attempted2026-12-22T07:40:56Z,
recorded07:44:00Z;HEAD`ad21f078…`(includes round52`b0890030`)/digest
`38a028a9…` at07:41:59Z (5,309 files/937,495,549 B);four dirty excluded.
G7-2 real per-tier groom budget Hero→Near1/2→Crowd1/4→Impostor0,16→8→4→0→16
segments,still no body/skin/cloth/impostor LOD/GPU gap proof. G7-3 MCP36 tools
selection-default+real staged export,plus round53 cross-surface2 passed+dedicated
Studio undo report1 passed,but no SuperPersona OSC/release-approval surface.
G7 remains2/4. G6 remains2/4.

**Round-51 G7 re-audit:** FAIL — 2 PASS /2 FAIL; G7-1 PASS,G7-4 PASS;G7-2
FAIL,G7-3 FAIL; no candidate,no G8. HEAD51e9c35b…/digestf0307805… at07:04:58Z
(5,266 files/934,263,864 B). G7-1 full lifecycle roundtrip PASS (NearLod1,
revision1,digest,controls survive save/reopen/delete+undo/Player reload);
G7-4 capability grant/revoke+restart PASS (provider_http14 tests). G7-2
selection only/no real alternate LOD assets;G7-3 MCP partial/no SuperPersona
OSC or selection-target mutation/publish-release;35 harness tools with5 added
(provider_job_status,export_gate_status,select_character,get_selection,
clear_selection) with persisted selection snapshot;legacy sandbox OSC separate.

**Round-52 G7-3 response (included in round53 re-audit;still FAIL):** harness `path` is optional and
defaults to the persistent selected snapshot's project path; attach/select
remember `character_document_path`; `super_persona_export_revision_package`
performs the real staged core `export_revision_package` write and returns
path/manifest/digests (36 harness tools). Stale `expected_revision` still
rejects before mutation/export. SuperPersona OSC remains unimplemented and
the existing editor sandbox OSC is separate;round52 lacked Studio-visible undo
proof (round53 supplies it below). G7-3 still cannot be claimed PASS without
SuperPersona OSC.

**Round-53 G7-3 cross-surface proof (component; G7-3 still FAIL):**
`crates/foreplay-editor/tests/g2_cross_surface_probe.rs`
`mcp_selected_default_edit_is_visible_and_undoable_in_studio_session` proves
the MCP selected-default `set_title` edit (rev2) is visible in a fresh
`SuperPersonaSession` opened from the same saved project, Studio `undo()`
creates rev3 restoring the pre-edit title from the shared ledger, `redo()`
creates rev4 restoring the MCP edit, and MCP `show` via the default target
sees rev4 while stale expected_revision1 is rejected. Test command: 
`cargo test -p foreplay-editor --test g2_cross_surface_probe` → **2 passed**.
No SuperPersona OSC bridge exists yet; the separate editor sandbox OSC was not
reused. Round53 G7 re-audit still FAILs G7-3 for missing OSC;no PASS.

**Round-53 G7-3 dedicated undo report (component;G7-3 still FAIL):**
[g7-3-studio-undo-round53.md](g7-3-studio-undo-round53.md) adds
`PersonaStudioPanel::reload_super_persona_project()` + **Reload from disk**
button. `g7_3_studio_undo_agent_edit` test **1 passed**:MCP selected-default
set_title rev1→rev2;stale rev1 rejected;Studio stale session does not
overwrite;reload reads rev2/title synced/can_undo;Studio undo→rev3 restores
prior title;redo→rev4;fresh program open reads rev3;get_selection snapshot
stays rev1;reselect atrev3 succeeds. Also g7_scene_reload_integrity1 passed;
super_persona_session19;persona_studio42 passed/3 ignored;harness
super_persona24. **Closes Studio-visible undo proof only;**still no
SuperPersona OSC bridge,selection remains snapshot,reload explicit not
automatic,no publish-release semantic change. Round53 G7 still FAIL2/4.

**Round-54 G7-3 SuperPersona OSC endpoint (G7-3 PASS in round54 receipt):**
new `crates/foreplay-harness/src/super_persona_osc.rs`: UDP loopback
`SuperPersonaOscEndpoint::bind_loopback(port)` + `recv_and_apply(&SuperPersonaMcp)`.
Typed OSC messages `/super_persona/<selection_token>/set_title` (` ,is`: int32
expected_revision, string title) or `/super_persona/<selection_token>/undo`
(` ,i`: int32 expected_revision) validate the persistent selection snapshot
token (returned by select/get_selection) and route through the same shared
dispatch/SuperPersonaProgram CAS path; the endpoint stores no separate state.
`super_persona_osc_set_title_undo_loopback_roundtrip` sends real UDP loopback
datagrams: set_title rev1→2 receipt → MCP show, stale rev1 reject with
unchanged bytes, reselect new token/old-token reject, OSC undo rev2→3 + reopen.
Harness super_persona **25 passed**; full harness **110 passed/1 ignored**.
Round54 receipt now records G7-3 PASS. OSC exposes only set_title/undo;no release
approval/notice-consent layer(not required by G7-3).

**Round-54 G7-2 four-tier capture/cost (included in round54 re-audit;still FAIL):**
[g7-2-lod-tier-preview-round54.md](research/g7-2-lod-tier-preview-round54.md)/probe.
Same revision0 Studio --persona-source captures:budgets68,005/34,002/17,001/0;
segments6,094,372/3,047,218/1,523,620/0;bytes585,059,712/292,532,928/
146,267,520/0;single-shot capture ms2724.8/2496.9/2153.0/667.7(not benchmark).
Hair mask px35,362/32,006/28,949/0;IoU .904019/.817876/0;loss3,396/6,443/all;
changed outside Hero hair at most4 levels(Near/Crowd),2(Impostor),0>10.
**Round56 clarifies:** shared non-groom draws allowed;no alternate mesh/cloth
LOD/impostor required. G7-2 still FAIL:fixed512² close view only;hair IoU
.904/.818/0 with no declared tolerance;no actual-distance comparison/boundary
pop/GPU no-visible-gap acceptance.

**Round-52 G7-2 response (included in round53 re-audit;still FAIL):** [player-lod-tier-selection.md](player-lod-tier-selection.md)
`update_lod_tiers` now calls `PortableGroom::set_lod_tier(tier)`. HeroLod0
budget all authored curves(default;legacy env8,000),Near1/2,Crowd1/4,
Impostor0;`strands_at_pose` samples curve order evenly;budget change invalidates
cached posed groom;source counts/root/non-groom state untouched. On a16-curve
authored-groom fixture,`UnifiedAuthoredGroomDraw::segment_count()` is
**Hero16/16→Near8/8→Crowd4/4→Impostor0/0→Hero restores16/16**;module rerun
**28 passed,0 failed,1 ignored,449 filtered**. **Still FAIL:** only measured
LOD cost drop is hero-strand geometry;body/skin GLB draws,cloth playback,
tissue draws shared;no alternate LOD mesh,no cloth sample reduction,no impostor
billboard/cull,no screenshot parity/GPU no-gap proof. G7-2 remains FAIL.
Round56 says shared draws allowed/alt mesh not required;remaining blocker is
predeclared actual-distance GPU no-visible-gap receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-55 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS,G4-2 PASS,
G4-3 PASS,G4-4 FAIL; no candidate. G5 round-70 re-audit remains FAIL — 1 PASS
/ 3 FAIL: G5-1 PASS; G5-2 FAIL,G5-3 FAIL,G5-4 FAIL; no candidate. G6
round-74 re-audit: FAIL — 2 PASS / 2 FAIL: G6-3 PASS,G6-4 PASS; G6-1 FAIL,
G6-2 FAIL; no candidate. G7 round-59 re-audit: candidate PASS — 4 PASS / 0 FAIL,
unsigned: G7-1,G7-2,G7-3,G7-4 PASS; no G8.** G7 candidate is unsigned and G4/G5/G6
remain FAIL, so not a program/release candidate;G8 not attempted. No signed gate,
parity or release-clearance claim. **G7 candidate PASS 4/4 unsigned;G4/G5/G6
still FAIL;no overall release candidate.**

**Round-50 state:** G6 round49 last audited at2 PASS/2FAIL (G6-3/G6-4 PASS,
G6-1/G6-2 FAIL). Round49 G6-1 PARTIAL3×4 board still FAIL;G5-2 cards attempt
blocked(missing UE5Rules.dll,EXIT6;no dump). **G7 round59 candidate PASS4 PASS/0FAIL unsigned (G7-1/G7-2/G7-3/G7-4);G4/G5/G6 remain FAIL;no G8.** **Round50 correction:** captures since round43 used the
4-mesh assembled source GLB—Head incl teeth/eyes,body,top,shorts—so they
included **static cloth geometry,not hair-only**;cloth is skinned source
geometry,not simulation. Round50 adds blink/jaw front LOD1/baseline + LOD0→
LOD1 for4 front states. G5 still1/4,G5-4 FAIL.

## Evidence run (reported round 49)

```text
ROUND49 G6-1 partial matrix(PARTIAL only;G6-1 FAIL):board1536×2048 sha28e54db3…,
  rows neutral/blink/jaw/turn×columns front/studio18°yaw4°pitch/profile;12 cells512²,
  68,005 curves,subdiv2;all cells present/labeled PARTIAL. GLB4meshes/1,190nodes/
  2skins(870/342joints)/8materials/12textures/12images/3clips;Head7primitives incl teeth,
  body_lod0_mesh,top+shorts ChaosCloth0/1;68,005 rendered curves,6,094,372segments,
  585,059,712B. UNRESOLVED:teeth_lod0_mesh+cartilage_lod0_mesh no material assignment;
  G4-4 FAIL incomplete skin/eye/teeth;no cloth receipt/no channel audit;Studio18/4 only
  three-quarter;not fixed light rig. no final claim.
ROUND49 G5-2 cards attempt:blocked before compile. UBT missing engine precompiled-rules
  UE5Rules.dll(Engine/Intermediate/Build),OtherCompilationError EXIT6;probe extended
  but not compiled;no card data/no GroomCardsAsset;cards_enabled=false placeholder.
G7 round51 re-audit: attempted2026-12-22T07:04:07Z;recorded07:08:00Z
HEAD51e9c35b…/digestf0307805… at07:04:58Z;5,266 files/934,263,864 B
RESULT:G7 FAIL — 2 PASS /2 FAIL:G7-1 PASS,G7-4 PASS;G7-2 FAIL,G7-3 FAIL;no candidate;no G8
  G7-1 PASS:placement selected_lod/set_selected_lod + persona_lod_tier InsertNode;
    full lifecycle test 1 passed:override rev1→place→save/reopen→delete/undo exact
    scene text→digest.rev1.controls NearLod1→PortablePersonaScene::load stages rev1,
    controls/bodycontrols/lod_tier; invalid tier rejected. No gap.
  G7-2 FAIL:PersonaLodTier distance thresholds<6mHero,<18mNear,<45mCrowd,else Impostor;
    preserves revision/controls/skin-clip counts/bodycontrols/groom metadata/cloth
    playback/draw sources. SoftwareFallback clear-colour only/headless HeroLod0.
    Still all tiers same single-res draws/groom/cloth playback;no alternate LOD mesh/
    groom budget/impostor/cost drop/GPU no-gap;groom fixture has no authored groom.
  G7-3 FAIL:MCP35 tools incl provider_job_status,export_gate_status,select/get/clear
    character selection with persisted snapshot/fresh reload/stale revision;no
    SuperPersona OSC/legacy sandbox separate/selection snapshot not target/no
    publish-release/Studio-visible undo proof.
  G7-4 PASS:persisted job-scoped ProviderCapabilityLedger grant/revoke;require_
    capability before transport;revoke survives reopen,CapabilityRevoked zero loopback;
    approve after revoke no bypass;lost sidecar CapabilityNotGranted;provider_http14 pass;
    fresh-child mid-job restart duplicate blocked before second call,task-a recovered,
    no token logging;loopback only,no paid network.
  round51 evidence checked reports/tests atHEAD51e9c35b;audit did not rerun suites.
G7 round50 audit: attempted2026-12-22T06:09:06Z;recorded06:16:00Z
HEAD8b65c857…;cleandigest c8d9dacc… at06:11:41Z;5,226 files/932,481,991 B
4 unrelated dirty excluded
RESULT:G7 FAIL — 0 PASS /4 FAIL(partial evidence only);no candidate;no G8
  G7-1 FAIL:scene_placement_command builds InsertNode only;no apply/lifecycle/save/
    reopen/delete+undo/Player reload/digest-LOD-state roundtrip.
  G7-2 FAIL:generic PortablePersonaScene::load exists revision-pinned;no Hero/Near/
    Crowd/Impostor PersonaLodTier implementation/test;no identity/skin/groom/cloth
    preservation or headless CPU fallback report.
  G7-3 FAIL:MCP30 tools all25 commands,expected_revision stale rejection,undo;no OSC/
    job-status/publish-release/export-gate,no persistent selected revision.
  G7-4 FAIL:provider approval/duplicate UnresolvedDuplicate guards;no capability grant/
    revoke model;no fresh-process mid-job restart reconciliation;no full network-path approval.
  no suites rerun;checked-in code/docs/tests review at HEAD8b65c857.
ROUND50 G5 correction+front LOD sweep:
  correction:4-mesh assembled source Head incl teeth/eyes,body,top(ChaosCloth_0),shorts
    (ChaosCloth_1) since round43;captures include static cloth geometry—not hair-only.
  neutral35,362/35,260 inter34,886 union35,736 diff850 IoU0.976214 bbox shift[-1,0]
  blink35,446/35,345 inter34,958 union35,833 diff875 IoU0.975581
  jaw35,020/34,882 inter34,499 union35,403 diff904 IoU0.974465 bbox[95,49,408,432]
  turn22,187/22,134 inter21,941 union22,380 diff439 IoU0.980384
  new baseline/LOD1 blinks/jaw files;all exit0,68,005curves,subdiv2/1;no threshold.
  hair/cloth intersection not performed;cloth-root removal images byte-identical→invalid
  comparison not used;still no cloth sim/intersection/tolerance. G5-4 FAIL.
G6 round49 re-audit: attempted2026-12-22T05:52:04Z;recorded05:56:00Z
HEAD363617bc…/digest9bb54660… at05:52:59Z;5,216 files/932,341,911 B
2 unrelated dirty excluded
RESULT: G6 FAIL — 2 PASS /2 FAIL:G6-3 PASS,G6-4 PASS;G6-1 FAIL,G6-2 FAIL;no candidate;no G7
  G6-1 FAIL no complete assembled-character fixed-rig matrix/readout.
  G6-2 FAIL: metadata_provenance_check_passed=true,pack_metadata_clean_room_verified=true,
    pack_metadata_zero_ue_eula=true BUT manifest.cooked.byte_level_zero_ue_eula_verified
    always false and loader rejects true;whole-file ledger catches exact files only,
    not re-encoded/resampled/combined/derived;not independent zero-UE/legal proof.
  G6-3 PASS retained:stored eval summary digest (round46 tests+round48 cooked roundtrip).
  G6-4 PASS retained:15 rows 4 CLOSED,11 ACCEPTED LIMITATION.
  round49 evidence docs/tests review of commit363617bc;no G6-1 render rerun;
  round48 export_package3 passed in round48 worktree run(101.60s). No G6 candidate/no G7.
ROUND48 G6-2 material digest+FPPERS01:
  schema /2;material Option<SuperPersonaMaterialDigest>;cooked provenance;role cooked_persona_pack
  material digest = look_spec,runtime_look,preview_params,preview_summary,
    texture_key_resolution digests+counts;MC Tina26layers,13roles,158active,201inactive,
    9/11 keys,5 overrides,15 high-res,0unresolved,1unsupported,4 applied,146 unsupported.
    logical look only,not pixel/GPU/no G4-4 receipt;no look→None,no plan→Validation.
  export_revision_package_with_cook(DNA face/body sha match);cook_persona_pack_from_dna_v28;
    real cooked/face.fppers,cooked/body.fppers +manifest flags/counts;loader reparses and
    re-cooks from embedded DNA byte-identical;no DNA→unavailable_reason;byte flag always false.
ROUND48 G5 clip:wardrobe:build EXIT0 5m03s;512²,68005 curves,subdiv2|1,all exit0.
  front masks35,362/35,260;inter34,886;union35,736;diff850;IoU0.976214;bbox
    [96,49,410,431]→[96,49,409,431];area0.997116;shift[0,0,-1,0].
  profile masks103,270/103,205;inter103,136;union103,339;diff203;IoU0.998036;
    bbox[96,80,464,511];area0.999371;shift0.
  studio masks78,553/78,501;inter78,305;union78,749;diff444;IoU0.994362;
    bbox[75,103,453,511];area0.999338;shift0.
  front pose changes8,990px vs neutral(baseline9,014) yet front hair metrics=neutral.
  shoulder-girdle pose captured but front hair silhouette unchanged;no cloth/inter/
  tolerance/Player LOD/temporal. G5-4 FAIL.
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
G4 round39 prior receipt:FAIL3/4;HEAD169b2b3…/digest32eb10d7…;G4-4 missing source data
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
| **G4 — FAIL3/4 (round55), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md)/JSON:HEAD`a869d58b…`/digest`562d1f74…` at08:10:01Z (5,391 files/941,152,291 B);G4-1/G4-2/G4-3 PASS;G4-4 FAIL. Authored DCC2048² eye basecolor L/R+adapted1024² normal wired;old sclera-like169→6 superseded. | G4-4 remains missing eye SRMF/roughness/metallic/fuzz,teeth SRMF,per-texel face SRMF/Scatter,micro masks,146/158 fields,all-surface gate,local-only licence. No G4 candidate. |
| **G4-4 — FAIL after round55 eye maps** | Round55 wired local DCC2048² eye basecolor L/R(t_eye_albedo) and adapted1024² normal(t_eye_normal,strength.35);numeric sclera-like169→6,old gate retired;v40→v55-base2,090px>6 both eyes only. | Still missing eye SRMF/roughness/metallic/fuzz,teeth SRMF,per-texel face SRMF/Scatter/micro masks,146/158 fields,no all-surface supplied-channel receipt (round60 bounded fail-closed hero gate exists),local-only licence. **G4 remains3/4.** |
| **Round60 G4-4 eye-channel absence+hero gate** | eye roughness/metallic/fuzz/SRMF explicitly absent;GLB .22/0 is hardcoded preview attach constant;adds bounded `authored_hero_output_allowed` true only empty warnings,MC Tina8 blockers,test1 pass. | G4-4 still FAIL3/4;bounded example-level fail-closed gate,not whole-renderer. |
| **G5 — FAIL1/3 (round70), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON:HEAD`eb9c1612…`/digest`ac738f4c…` at11:01:08Z (5,579 files/957,558,289 B);prior round44;G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6. | G5-1 PASS;G5-2 best card mask86% but a*8.90/13.81+hole fail;G5-3 fails;G5-4 fail. No newer G5 receipt. **G5 not passed.** |
| **Round73 XPBD / cross widths** | full13,824B state(288×48B,16 guide strands) sha b8f02459…;reopen verifies/reinjects288 particles+one GPU step→852cae03…;tests4 pass;example-only. Cross widths3.5/4.0/4.5mm front holes13–14/2.36–3.53k vs689;reverted5mm. | G5-2 still FAIL;no Studio consumer. |
| **Round75 seam.36 combo** | [boundary](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round75_seam36_combo_boundary.json):seam.992mm PASS;frame0 ratios .771–.772 (<.80) for seam-only/+area.25/+area.5/+strain.95/1.2;worst.781,flips0;no121/gravity run. | G5-3 FAIL;area/strain no-op at sim rest. |
| **G5-1 — PASS (retained)** | Count auth all pass (281,867 strands/3,380 guides/11,475,378 verts/99,181 guide verts);all3 full-follower clay full-body accepted(board1920×960,715,282B,sha0c9afc1e…;png232,032/241,289/244,869B;subdiv1 for G5 calls only). | PASS. No formal hole metric;clay diagnostic not G6 material. |
| **G5-2 — FAIL; persisted LOD VERIFIED, hole still unproven** | hole metric15–25% root-hit;round45 geometry coverage98.9–99.6% mask-on-geometry consistent subpixel;high-res capture missing. **Round46 persisted LOD verified:** lod1 doc→`strand LOD ·1(persisted render_config)`,68,005 curves,3,047,186 segments,292,529,856B,PNGsha6283814a…=round24 LOD1;default→subdiv2,6,094,372 segments,585,059,712B,PNGshad21635aa…=round15;halves segment/bytes. | Persisted config reaches Studio hero draw;still no no-hole proof/no high-res/card actual geometry/physics state/no source card dump. Still FAIL. |
| **Round62 G5-2 derived cards** | [report](tina-hair-round62-g5-2-cards.md):8,564 quads4×4 atlas from68,005 strands/715 guides;GroomCardsReceipt persisted,Tina copy reopen verified,4 tests passed;opt-in card render spec41.356 vs7.583,mask85,873 vs35,459,meanL12.79,over-covers face;provenance derived;physics defaults only. | Persistence PASS;quality FAIL;G5-2 remains FAIL. |
| **G5-3 — FAIL; seam .36 area fails** | round43 static121/121 PASS;seam.55 1.516mm>1.0;gravity-on114/121 partial,14 fails,worst0.196mm,13 flips. Round44 seam.36:0.992mm PASS;area frame0 0.771–1.199<0.80,first25 measured frames0..200 all fail;worst clearance0.478mm,0 flips,max stretch1.0557,stoppedlabel200/no full121 run. | Per-residual clamp/additional iterations not completed;still need seam≤1.0 and complete121/121,zero flips. Synthetic shoulder33/121 unchanged. FAIL. |
| **Round60 G5-3 solver-quality boundary** | 16×4 shape2 labels0–217(27/121):0 fail,worst.367mm,area.819–1.199,min_dot.731,flips0,stretch1.0359;16×2 worst.411,dot.537,stretch1.0557;no full run;seam topology1.516mm unaffected by substeps;32×2/ordering not run;defaults unchanged. | G5-3 still FAIL;seam needs geometry change. |
| **Round61 G5-3 shorts boundary** | shorts seam0.000mm PASS;raw static0/121 both shapes,worst−1.485/−1.563mm,43,543/48,787 body pairs;one-step flips266/275;no full run;needs fit/settle pipeline. | G5-3 FAIL;no new receipt. |
| **G5-4 — FAIL; wardrobe clip + five poses×two LODs×3views** | neutral0.976214;pose9 0.980384;pose27 0.979102;clip:neck front0.977844;clip:forearm0.976214;round47 clip:neck profile0.997106/studio0.996408; **round48 clip:wardrobe front0.976214(diff850,masks35,362/35,260),profile0.998036(diff203,103,270/103,205),studio0.994362(diff444,78,553/78,501),all3 views,build EXIT0,all exit0;front pose changes8,990px but hair mask equals neutral;profile/studio distinct.** | Round50 correction:captures include static cloth geometry,not hair-only;adds blink/jaw LOD1+baseline and LOD0→LOD1 4 front states: blink35,446/35,345 diff875 IoU0.975581;jaw35,020/34,882 diff904 IoU0.974465;turn0.980384. No threshold;intersection not performed(root removal invalid). Still no cloth simulation/intersection tolerance/Player LOD/temporal. **Still FAIL.** |
| **G6 — FAIL 2 PASS /2 FAIL (round74), no candidate** | [G6-render-export-receipt.md](gates/G6-render-export-receipt.md)/JSON:HEAD`da4469d0…`/digest`09a8eb88…` at11:39:27Z (5,602 files/960,122,065 B);prior round49;G6-3/G6-4 PASS;G6-1/G6-2 FAIL;no candidate;no G8. Round49 board PARTIAL head-focused;tooth/cartilage unassigned;no full channel/light. Byte proof false;DCC/card/XPBD not exported. | G6-1/G6-2 FAIL;G6-3/G6-4 PASS retained;export_package3 passed110.30s. **No G6 candidate.** |
| **G6-2/G6-3 export package (round46; now G6-3 PASS)** | [super-persona-g6-2-3-round46.md](super-persona-g6-2-3-round46.md):`export_revision_package`/`load_revision_package`;self-contained JSON+GLB dir with manifest revision/digests/rights policy+cleared ids/evaluation summary/file roles/provenance;export stages/renames/checks;loader only package rehash/re-gate/reopen. `cargo test ... export_package`→2 passed. Round47 G6-3 PASS. | **G6-2 still FAIL:** minimal package only,not PersonaCookedPack/FPPERS01;no cook from DNA;no byte-level zero-UE-EULA/reference audit;no material digest;look/materials/provider/.mhpkg not embedded;evaluation equality stored summary,not new DnaV28 run. |
| **G6-2 round47 reference-byte gate** | [super-persona-g6-2-byte-provenance-round47.md](super-persona-g6-2-byte-provenance-round47.md):`ReferenceByteLedger` built-in **2,009 digests**(370,787B,sha0dda6770…) from2,522 regular files(12,909,853,122B);staging audit before rename→match removes staging+RightsViolation;loader audit before accept;optional manifest `reference_byte_ledger_sha256` must match. `reference_bytes` lib6 passed incl opt-in probe;export_package2 passed;builder --write/--check. | **Exact whole-file copies only.** No re-encoded/cropped/subsetted/merged/derived/embedded/new reference detection;no GLB chunk/external URI/texture-pixel/brand-token/licence proof;no legal opinion;ledger mutable-tree snapshot. Post-audit/not re-audited;G6-2 still FAIL. |
| **G6-2 round48 material digest+FPPERS01** | [super-persona-g6-2-round48.md](super-persona-g6-2-round48.md):schema /2;material digest over evaluated logical look inputs(26layers/13roles,158active/201inactive,9/11 keys,etc;not pixel/GPU);optional cooked face/body FPPERS01 via `export_revision_package_with_cook`,DNA SHA match,loader reverify+recook byte-identical;no DNA→unavailable_reason;`byte_level_zero_ue_eula_verified=false`. | Round48 export_package3 pass total(101.60s) after dependency fix;still **G6-2 FAIL**:byte flag false,ledger exact whole-file only,no derived-byte/legal proof;no pixel/G4-4 digest. |
| **G6 round49 prior receipt / byte-flag result** | HEAD`363617bc…`/digest`9bb54660…`;5,216 files/932,341,911 B;2 unrelated dirty excluded;attempted05:52:04Z,recorded05:56:00Z;G6-3/G6-4 PASS retained;G6-1/G6-2 FAIL. Pack metadata flags true;`byte_level_zero_ue_eula_verified=false`;not derived-byte/zero-UE/legal proof. | No change to gate state;no G6 candidate/no G7;no round49 tests rerun. |
| **G6-4 — PASS (round46 retained)** | [G6-not-matched-reaudit.md](gates/G6-not-matched-reaudit.md) covers all15 mhpkg-visual-board rows:4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified. CLOSED raw bind-pose geometry(G3),no body(full-body boards),guide-only groom(G5-1),no authored colour(round8 tint). | Bookkeeping-only pass;G4-4/G5-2/3/4 remain FAIL,G6-1/G6-2 remain FAIL. No final G6 claim. Receipt G6-4 paragraph stale says G6-3 FAIL;Result/G6-3 section say G6-3 PASS. |
| **G6-1 round49 partial matrix** | [g6-1-partial-matrix.md](research/g6-1-partial-matrix.md)/probe JSON:board1536×2048 sha28e54db3…;rows neutral/blink/jaw/turn×front/studio18°yaw4°pitch/profile;12cells512²;68,005 curves,subdiv2;4 meshes/1,190nodes/8materials/12textures/12images/3clips;G4-4 FAIL,teeth/cartilage no material assignment,no cloth/channel/light audit. | **PARTIAL only;not final;G6-1 FAIL**;doc stale cites G6-3 open but current receipt G6-3 PASS;no G6 candidate. |
| **G5-2 round49 cards attempt** | [tina-hair-round49-g5-2-cards-attempt.md](tina-hair-round49-g5-2-cards-attempt.md):UE5.9 restage+C++ probe extended;UBT failed missing engine UE5Rules.dll,EXIT6;probe not compiled;no card data/no GroomCardsAsset. | Blocked environment;cards_enabled=false placeholder;G5-2 FAIL. |
| **G7 candidate PASS — 4 PASS /0 FAIL, unsigned (round59)** | [G7 round59 receipt](gates/G7-scene-player-agent-receipt.md)/JSON·[contract](gates/G7-2-tolerance-contract-round59.json)·[report](research/g7-2-player-round59.md):HEAD`7bd19e50…`/digest`42fd8371…` at09:01:11Z (5,438 files/944,989,415 B);G7-1,G7-2,G7-3,G7-4 PASS;L2 budgets68,005/67,005/66,005/65,005,IoU.999769/1.0/1.0,pop1×2/1×1/0 all pass;L1 fail only6m pop3×4. | **Candidate PASS4/4 unsigned;no G8**;G6 round74 FAIL2/4,G4 3/4,G5 1/3 → not release candidate/no signed gate. |
| **G7 — FAIL3 PASS /1 FAIL (round57 prior receipt), no candidate** | [G7 round57 receipt](gates/G7-scene-player-agent-receipt.md)/JSON·[criteria](gates/G7-2-acceptance-criteria.md)·[contract](gates/G7-2-tolerance-contract-round57.json)·[attempt](research/g7-2-acceptance-round57.md):HEAD`e0fb57b2…`/digest`2f0008ce…` at08:22:57Z (5,395 files/941,463,964 B);G7-1/G7-3/G7-4 PASS;G7-2 FAIL. Predeclared contract+Studio512²/FOV35 ladder attempt (not Player):hole fail18m1.1719%,pop fail6m8×6/18m3×3,outside-hair δ12/14/15;IoU1.0,passes silhouette/gap. | Gate unchanged3/4;no candidate/no G8;no G7-2 pass. |
| **G7-2 round58 actual Player capture (post-audit)** | [report](research/g7-2-player-round58.md)/probe:1280×720 FOV60 Metal hardware19 captures,tiers both sides6/18/45,budgets68,005/60,000/50,000/40,000;IoU.998386/.997984/1.0;gap0;hole pass;outside-hair max1; **boundary-pop FAIL5×3/3×3/4×4**. | **4/5 checks PASS;G7-2 FAIL only boundary-pop**;no gate change/no new receipt. |
| **Round59 predeclared tolerance contract** | [contract](gates/G7-2-tolerance-contract-round59.json):thresholds/metrics identical to round57;supersedes only budget ladder;L1 68,005/66,005/64,005/62,005;L2/L3 smooth alternatives;no round59 capture result yet. | Contract only;no new receipt;gate unchanged3/4. |
| **G7 — FAIL3 PASS /1 FAIL (round56 prior receipt), no candidate** | [G7 round56 prior receipt](gates/G7-scene-player-agent-receipt.md)/JSON·[criteria](gates/G7-2-acceptance-criteria.md):HEAD`1aedb582…`/digest`ca13976c…` at08:12:52Z (5,392 files/941,235,697 B);G7-1 PASS,G7-3 PASS,G7-4 PASS;G7-2 FAIL. Clarified:shared non-groom draws allowed/alt mesh not required;need predeclared actual-distance GPU tolerance receipts;fixed512 close view insufficient. | Gate unchanged 3/4;no candidate/no G8;no new captures/suites rerun. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial:source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired;HairLOD1Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim;A3 8-name unmeasurable;no pose correctives/main runtime;no authored maps/parity;G7–G8 no receipt;no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G6 at FAIL 2 PASS /2 FAIL: G6-3/G6-4 PASS;G6-1/G6-2 FAIL (round49
   re-audit).** Need fixed-rig3-view×4-state complete-character matrix/truthful
   readout (G6-1). G6-2 has material digest+cooked FPPERS01 now but still
   byte_level_zero_ue_eula_verified=false;need derived/partial-byte provenance,
   resolve flag,owner/legal acceptance. No G6 candidate;no G7.
2. **G7 candidate PASS 4/4 unsigned (round59 receipt); no G8.** L2
   68,005/67,005/66,005/65,005 passes all boundaries:IoU.999769/1.0/1.0,
   gap0,hole pass,pop1×2/1×1/0,outsideδ1/0/0;L1 failed only6m pop3×4.
   G7-1/G7-3/G7-4 retained. G4 3/4,G5 1/3,G6 round74 2/4 still block
   program/release candidate and G8.
3. **G5-1 PASS; G5-2/G5-3/G5-4 remain FAIL.** Round70 receipt1/3:best card
   mask30,497/35,459(86%),a*8.90/13.81,hole proof fail;round73 full XPBD state
   13,824B persists/reinjects but example-only,width sweep worsens holes;round75
   seam.992 PASS,frame0 area.771–.772<.80 for area/strain combos;G5-3 FAIL.
   No G5 candidate.
4. **G4-4 only blocker after round55 eye maps:** authored local DCC2048² eye
   basecolour L/R+adapted1024² normal wired. Round60 proves eye roughness/
   metallic/fuzz/SRMF absent from captured source;GLB .22/0 is preview attach
   hardcode. Bounded fail-closed hero gate added(8 blockers;test1 pass).
   Still missing teeth SRMF,per-texel face SRMF/Scatter,micro masks,146/158
   fields,all-surface supplied-channel receipt;local-only licence. No G4 pass.
   Owner signatures G0–G3 remain.
5. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;
   groom editing;garment layer/seams/grading/fit/cloth simulation;animation
   retarget/face curves/playback;notice/export policy/generic publish.
6. **Cloth generality / MHR-ANSUR / hair / face:** cloth best35/121 fail/
   35flips,no adopted solver;ANSUR A3 fails;H06 opt-in;LOD1 Studio-only;iris
   opt-in/procedural;no authored maps/parity.
7. **Release:** G7 candidate PASS4/4 unsigned;G4 3/4,G5 1/3,G6 2/4 remain FAIL,no G8;no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- g7-3-studio-undo-round53.md header still cites round51 as current/no re-audit;
  round53 G7 receipt now exists:FAIL2/4,G7-3 FAIL for missing SuperPersona OSC.
- Pre-round59 G7 text says round57 actual-distance capture still missing;
  round58 actual Player1280×720/FOV60 Metal hardware19 captures:4/5 checks
  pass,only boundary-pop fails all3;gate unchanged3/4,no new receipt.
- Pre-round76 gate text cites G5 round44/G6 round49 as current;current receipts
  are G5 round70(1/3),G6 round74(2/4);round73 XPBD state persists/reinjects but
  example-only;round75 cloth area/strain combos fail frame0;G7 remains candidate
  PASS4/4 unsigned;no G8.
- Pre-round63 G5-2 text says no actual cards;round62 bakes8,564 derived quads
  and persists/reopen verifies them(4 tests pass)but card look over-covers
  face(spec41.36 vs7.58,mask85,873 vs35,459),so G5-2 still FAIL;no new receipt.
- Pre-round62 G5-3 text stops at round60 solver boundary;round61 shorts seam
  PASS0.000mm but raw static overlap0/121 both shapes,worst−1.485/−1.563mm,
  43,543/48,787 pairs;one-step flips266/275;G5-3 FAIL/no new receipt.
- Pre-round60 G7 text says FAIL3/4 pending boundary-pop fix;round59 re-audit
  is candidate PASS4/4 unsigned,L2 passes all boundaries;HEAD7bd19e50…/
  digest42fd8371… at09:01:11Z (5,438 files/944,989,415 B);G4/G5/G6 still
  FAIL,no G8.
- Pre-round58 G7 text says round56 criteria pending;round57 predeclared contract+
  Studio512²/FOV35 ladder attempt still not actual Player,gate unchanged3/4:
  HEADe0fb57b2…/digest2f0008ce… at08:22:57Z (5,395 files/941,463,964 B).
  round57 receipt footer still says Round56/digest r56—header and r57 digest
  are authority.
- Pre-round56 round56 G7 text says alternate body/cloth mesh/impostor required;
  round56 criterion clarifies they are not required;G7-2 still FAIL for no
  predeclared actual-distance GPU tolerance receipt. Gate unchanged3/4.
- Pre-round56 G7 text says 2/4 pending OSC;round54 receipt is **FAIL3
  PASS/1FAIL**:G7-1/G7-3/G7-4 PASS;G7-2 FAIL;HEADba41d4a7…/digest1931d606…
  at07:53:35Z (5,378 files/939,574,099 B). Pre-round56 G4 text says missing eye
  maps;round55 wires local DCC eye basecolor+adapted normal but G4 still3/4
  (HEADa869d58b…/digest562d1f74…).
- Pre-round54 G7-3 text says no Studio-visible undo proof;round53 dedicated
  undo report(reload_super_persona_project+Reload from disk;test1 passed)+
  cross-surface2 prove it;still no SuperPersona OSC;G7 remains2/4.
- Pre-round53 G7 text says round51 receipt is last;round53 re-audit now exists:
  FAIL2 PASS/2FAIL onHEADad21f078…/digest38a028a9… at07:41:59Z (5,309
  files/937,495,549 B);G7-1/G7-4 PASS,G7-2/G7-3 FAIL;no candidate/no G8.
- Pre-round52 G7 text says round50 0/4 is last;round51 re-audit is **FAIL2
  PASS/2FAIL**:G7-1 PASS,G7-4 PASS;G7-2,G7-3 FAIL;HEAD51e9c35b…/digest
  f0307805… at07:04:58Z (5,266 files/934,263,864 B);no candidate/no G8.
- Pre-round51 G7 text says attempt starting/no artifact;round50 G7 is FAIL0/4,
  no candidate,no G8;HEAD8b65c857…/digestc8d9dacc….
- Pre-round51 G5 text says captures hair-only;correction:4-mesh assembled source
  includes static cloth geometry(not sim);round50 blink/jaw LOD metrics added;G5 1/4.
- Pre-round50 G6-1 text says no partial matrix;round49 adds PARTIAL3×4 board
  (12 cells) but remains FAIL;G5-2 cards attempt blocked before compile
  (missing UE5Rules.dll);G7 round50 audit FAIL0/4;no candidate;no G8.
- Pre-round50 G6 text says round48 receipt is last;round49 exists:FAIL2 PASS/
  2FAIL,G6-3/G6-4 PASS,G6-1/G6-2 FAIL;HEAD363617bc…/digest9bb54660… at
  05:52:59Z(5,216 files/932,341,911 B). Pack metadata flags true;byte flag false.
- Pre-round49 G6 text says round48 G6 re-audit in progress;round48 receipt is
  **FAIL2 PASS/2FAIL**,G6-3/G6-4 PASS,G6-1/G6-2 FAIL;HEADa1903e96…+23dirty.
  Pre-round49 G6-2 text says no material digest/FPPERS01;round48 adds both but
  byte flag false/G6-2 still FAIL. Pre-round49 G5 text says wardrobe tokenless/
  not rendered;round48 clip:wardrobe front/profile/studio;G5-4 FAIL.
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round55](gates/G4-look-receipt.md) · [G5 round70](gates/G5-groom-cloth-receipt.md) · [G6 round74](gates/G6-render-export-receipt.md) · [G6 round46 prior](gates/G6-render-export-receipt-round46.md) · [G6-4 reaudit](gates/G6-not-matched-reaudit.md) · [G6-2 byte gate](super-persona-g6-2-byte-provenance-round47.md) · [G6-2 round48 material/FPPERS](super-persona-g6-2-round48.md)
- [G6-2/G6-3 round46 export package](super-persona-g6-2-3-round46.md) · [G5 round45 coverage and round46 persisted LOD](tina-hair-round45-g5-2-coverage.md) · [G5-4 clips](research/g5-4-hair-lod-continuity.md) · [G6-1 partial matrix](research/g6-1-partial-matrix.md) · [G5-2 cards attempt](tina-hair-round49-g5-2-cards-attempt.md) · [G5-2 hole metric](tina-hair-round44-g5-2-hole-metric.md)
- [G5-2 round43 config](tina-hair-round43-g5-2-config.md) · [G5-3 shape2 RESULTS](../../port_mounts/persona-tina-g5-3-second-shape/RESULTS.md) · [G5-3 seam36 boundary](../../port_mounts/persona-tina-g5-3-second-shape/g5_3_round44_seam_boundary.json)
- [G6 round74 digest](gates/logs/G6-render-export-r74-tree-digest.txt) · [G6 round49 prior digest](gates/logs/G6-render-export-r49-tree-digest.txt) · [G7 round59 receipt](gates/G7-scene-player-agent-receipt.md) · [G7 digest](gates/logs/G7-scene-player-agent-r59-tree-digest.txt) · [round59 contract](gates/G7-2-tolerance-contract-round59.json) · [round59 capture report](research/g7-2-player-round59.md) · [G7-2 round57 contract](gates/G7-2-tolerance-contract-round57.json) · [round57 attempt](research/g7-2-acceptance-round57.md) · [round58 actual Player capture](research/g7-2-player-round58.md) · [G7-2 criteria](gates/G7-2-acceptance-criteria.md) · [G7-1 report](g7-1-scene-reload-round51.md) · [LOD tiers](player-lod-tier-selection.md) · [G7-4 report](super-persona-g7-4-round51.md) · [G7-3 undo report](g7-3-studio-undo-round53.md) · [G4 round55 report](research/face-skin-round55-authored-eye-maps.md) · [G4 round55 digest](gates/logs/G4-look-r55-tree-digest.txt) · [G6 round48 tests](gates/logs/G6-render-export-r48-tests-20261222T0534Z.log) · [G6 round47 export-package test](gates/logs/G6-render-export-r47-export-package-test-20261222T0512Z.log) · [G5 round70 digest](gates/logs/G5-groom-cloth-r70-tree-digest.txt) · [G5 round44 prior digest](gates/logs/G5-groom-cloth-r44-tree-digest.txt)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 runtime look](research/g4-1-runtime-look.md) · [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md)
- [G3 owner runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)

## Round 76 full-suite verification (no gate change)

- Snapshot at run start: HEAD `d17855c941a65f0679bcd94775d35dc5855243c2`
  (tree `e3f9814b567e2851a3e21b3d461930e8b2dd0c6a`), worktree clean.
  A concurrent commit (`19ed5a69`, docs/scripts only) landed during the run;
  no Rust source under test changed (`git diff d17855c9..19ed5a69 -- crates/super-persona crates/foreplay-persona` empty).
- `cargo test --locked -p super-persona --all-targets` (started 11:47:48Z,
  ended 12:04:55Z): **EXIT 0 — 110 passed, 0 failed, 1 ignored**, 33 test-result
  lines. The ignored test is
  `local_humanoit_archive_round_trips_real_gaze_and_keeps_full_recipe`
  (requires local paired .humanoit + rigged GLB). No compile errors/warnings.
  Log: [verify-super-persona-all-targets-r76-20261222T1147Z.log](gates/logs/verify-super-persona-all-targets-r76-20261222T1147Z.log).
- `cargo test --locked -p foreplay-persona --lib` (12:05:02Z–12:05:06Z):
  **EXIT 0 — 269 passed, 0 failed, 8 ignored** in 2.32 s.
  Log: [verify-foreplay-persona-lib-r76-20261222T1205Z.log](gates/logs/verify-foreplay-persona-lib-r76-20261222T1205Z.log).
- Verification only: **no gate change** (G4 3/4, G5 1/3, G6 2/4, G7 candidate PASS 4/4 unsigned; no G8).

