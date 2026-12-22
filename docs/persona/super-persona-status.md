# Super Persona status

**Snapshot:** 2026-12-21 **23:27 CST**, round-48 status refresh (after the
round-47 G6 reference-byte gate and profile/studio LOD captures; round-48 G6
re-audit in progress).
[super-persona.md](super-persona.md) is the target specification;
[super-persona-gap-audit.md](super-persona-gap-audit.md) is the gap register.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified. “Verified” is component evidence, not a
signed gate.

## Bottom line

**G0–G3 candidate PASS, unsigned. G4 round-39 re-audit remains FAIL — 3 PASS /
1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL; no candidate. G5
round-44 re-audit remains FAIL — 1 PASS / 3 FAIL: G5-1 PASS; G5-2 FAIL, G5-3
FAIL, G5-4 FAIL; no candidate. G6 round-47 re-audit: FAIL — 2 PASS / 2 FAIL:
G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL; no candidate; no G7.** No
G7–G8 receipt; no signed gate, parity or release-clearance claim. **Keep
current gate states; no G4/G5/G6 pass.**

**Round-47 G6 receipt:** G6-3 PASS from export→fresh-import evaluated-summary
parity (2 package tests pass, source tree deleted); G6-4 PASS retained. G6-1
(fixed-rig board matrix/readout) and G6-2 (native cooked-pack provenance,
byte-level zero-UE-EULA audit, material digest) remain FAIL. G5 remains1/3.

**Round-47 post-audit evidence:** a deterministic exact-byte reference deny
ledger gate was added (2,009 digests;6 ref-byte tests+2 export_package tests
pass) but is **not a G6 pass or legal clearance**; G6-2 remains FAIL. Hair LOD
**profile and studio (three-quarter-like) view captures** were produced for
clip:neck: profile IoU0.997106,studio IoU0.996408. G5 still1/3. **Round-48 G6
re-audit in progress:** byte-ledger test log header at05:26:54Z; no round48
receipt yet.

## G6 round-47 re-audit receipt (current G6 gate record)

[G6-render-export-receipt.md](gates/G6-render-export-receipt.md) / [JSON](gates/G6-render-export-receipt.json):
**FAIL — 2 PASS / 2 FAIL. G6-3 PASS, G6-4 PASS; G6-1 FAIL, G6-2 FAIL. No
candidate; no G7.** Attempted 2026-12-22T05:07:24Z; recorded05:15:00Z.
Snapshot HEAD `9b986d02…`, clean-tree digest `1cec84a5…` at05:09:01Z
(5,169 files /905,198,125 B); seven unrelated dirty files excluded. Digest:
[G6-render-export-r47-tree-digest.txt](gates/logs/G6-render-export-r47-tree-digest.txt).
Prior round46 archived as [receipt](gates/G6-render-export-receipt-round46.md).

- **G6-1 FAIL:** no single fixed camera/light rig matrix of the complete
  assembled character (head+body+eyes+teeth+groom+outfit+material) at
  front/three-quarter/profile × neutral/blink/jaw/turn with truthful
  per-channel/texture/groom/cloth readout. Partial boards exist;G4-4 and G5
  remain FAIL. Smallest gap unchanged: fixed-rig3-view×4-state matrix with
  truthful readout.
- **G6-2 FAIL (partially moved):** round46 self-contained package load works
  (source-tree-deleted fresh child). But it is not a `PersonaCookedPack`/
  FPPERS01 native cook, has no zero-UE-EULA/reference-byte audit, and no
  material digest in manifest/package (only evaluation summary+geometry
  digest). PersonaCookedPack metadata provenance remains separate/unproven.
  Need native provenance or real FPPERS01 pack with byte-level reference audit
  and material digest comparison. Round47 exact-byte ledger below partially
  addresses byte audit; not re-audited and not a pass.
- **G6-3 PASS:** export→fresh-import evaluated-summary parity. `export_package`
  2 tests passed 05:08Z (0.07s,EXIT0): export a saved revision, delete the
  complete source fixture tree, spawn fresh child with only package path;
  load returns same revision,canonical_digest,editable_digest,evaluated_digest,
  exact counts/capabilities,cleared asset ids and file roles. Loader re-verifies
  manifest/file hashes,evaluation summary,rights gate,package-local source/
  groom/garment refs. Tampered source byte,evaluation digest,changed rights
  policy,`../escape` path,missing groom sidecar all rejected. **Caveat:** the
  evaluated digest is the stored evaluation summary (counts,geometry
  fingerprint,capabilities), **not a new DnaV28Evaluator run**.
- **G6-4 PASS (bookkeeping only):** 15 rows re-audited: **4 CLOSED,11 ACCEPTED
  LIMITATION,0 unclassified**. CLOSED raw bind-pose geometry (G3),no body
  (full-body boards),guide-only groom (G5-1),no authored colour (round8 tint).
  11 carried limitations. G4-4 and G5-2/G5-3/G5-4 remain FAIL; no final G6
  claim.

### Round-47 reference-byte gate (post-audit; not G6-2 pass, no legal clearance)

[super-persona-g6-2-byte-provenance-round47.md](super-persona-g6-2-byte-provenance-round47.md):
new `ReferenceByteLedger`/`ReferenceByteAudit`/`audit_export_package_reference_bytes`/
`enforce_export_package_reference_bytes`; built-in ledger has **2,009 unique
SHA-256 digests** (370,787 bytes;sha`0dda6770…`),built from2,522 regular
reference files(12,909,853,122B) across24 coarse classes;builder script with
--write/--check. Export audits complete staging after writing every file and
before rename; a match removes staging and returns RightsViolation. Loader
audits package before accepting; manifest optional
`reference_byte_ledger_sha256` must match built-in if present (legacy absent
is still audited). Tests:`reference_bytes` lib **6 passed** incl opt-in local
probe (matched correctly);`export_package` **2 passed**. **Scope:** detects
ONLY whole-file exact copies of the 2,009 known reference digests; does not
detect re-encoded/resampled/cropped/subsetted/merged/derived reference bytes,
content embedded in a larger container,new unseen reference,GLB chunk/external
URI/texture-pixel/brand-token/licence issues. No UE-EULA-free/legal conclusion;
ledger is a fixed mutable-tree snapshot. G6-2 still FAIL. Round48 byte-ledger
test log header05:26:54Z at
[G6-render-export-r48-byteledger-tests-20261222T0529Z.log](gates/logs/G6-render-export-r48-byteledger-tests-20261222T0529Z.log);
no round48 receipt yet.

**Receipt text inconsistency:** the G6-4 paragraph still ends “...G6-1/G6-2/
G6-3 remain FAIL”, which conflicts with the receipt Result line and its G6-3
section. Treat **G6-3 as PASS** per Result and G6-3; G6-1/G6-2 without
pass. The Limits paragraph also still mentions a “round-45” focused test; the
round47 log shows 2 passed/0 failed,EXIT0 at05:08:34Z.

**Limits:** evidence is checked-in code/docs/tests review; no heavy render/
export suite re-run. G6 remains FAIL2/2 clauses; no candidate; no G7.

## Round-46 export package now used by G6-3 (remaining G6-2 scope)

[super-persona-g6-2-3-round46.md](super-persona-g6-2-3-round46.md):
`super_persona::export_package` adds `export_revision_package` (free fn and
method wrapper) and `load_revision_package`. Export checks freshness→existing
rights gate→source GLB hash/groom/garment/animation receipts→embeds external
refs→stages sibling directory and renames; existing destination refused.
Loader reads only package,re-hashes files,rejects duplicate/non-portable paths/
traversal,checks revision/digests/evaluation summary,re-runs rights gate from
embedded ledger,reopens package-local document and verifies receipts.

Package: `super-persona.export.json` (revision/digests,rights policy+cleared
asset ids,evaluation summary,file sha256/bytes/role,provenance digest) plus
project snapshot,CharacterDocument,source GLB,authored groom/garment sidecars.
**2 tests passed:** source-tree-deleted fresh child roundtrip; tamper/rights/
destination/`../escape` rejection. **G6-3 PASS; G6-2 still FAIL.**

Limits: minimal JSON+GLB,not PersonaCookedPack/FPPERS01;evaluation equality is
stored summary digest,not new DnaV28 run;only CharacterDocument source GLB+
groom/garment sidecars embedded (no look/materials/provider/`.mhpkg`);no
FPPERS01 cook from DNA;no zero-UE-EULA/reference-byte proof;no material digest;
no G6-1 render board.

## G5 round-44 receipt (current G5 gate record; unchanged)

[G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON:
**FAIL — 1 PASS /3 FAIL: G5-1 PASS; G5-2,G5-3,G5-4 FAIL; no candidate; no
G6.** Attempted03:31:42Z,recorded03:35:00Z; HEAD`8b0c1cfa…`/digest`5f46545c…`
at03:34:56Z (5,050 files/893,961,461 B); prior round43 archived. No new G5
receipt; round46 results below are post-audit.

- **G5-1 PASS:** count auth all pass (281,867 strands/3,380 guides/11,475,378
  verts/99,181 guide verts); all3 full-follower clay full-body accepted
  (Updo112,791/High101,071/Wavy68,005; board715,282B sha0c9afc1e…; subdiv1 for
  G5 calls only). Clay diagnostic; no no-hole/G6 material claim.
- **G5-2 FAIL:** persisted GroomRenderConfig (subdiv1..4 default2,cards_enabled
  false,physics_enabled false);cards/physics placeholders no effect/no data/
  no card quad dump. Hole metric negative15–25% root-hit;round45 geometry
  coverage suggests subpixel rasterisation,high-res capture still missing.
  **Round46 persisted-LOD Studio capture VERIFIED (below); still no no-hole
  proof/no actual cards or physics.**
- **G5-3 FAIL:** shape2 static PASS121/121;seam.55 1.516mm>1.0;gravity-on
  partial114/121 (worst0.196mm,13 flips);round44 seam.36→0.992mm PASS but
  area0.771–1.199 fails frame0;per-residual clamp/iterations not completed.
- **G5-4 FAIL:** neutral IoU0.976214,pose9 0.980384,pose27 0.979102; **round46
  adds clip:neck0.977844 and clip:forearm0.976214 (neutral-equivalent hair)**:
  5 fixed poses×2 LODs front; round47 clip:neck profile+studio views below.
  Still no shoulder/cloth/intersection/tolerance/Player LOD/temporal pop/
  acceptance threshold.

## Round-46 G5 persistent LOD and clip results (post-audit; G5 still1/3)

### Persisted LOD — Studio capture VERIFIED

[tina-hair-round45-g5-2-coverage.md](tina-hair-round45-g5-2-coverage.md)
round46 section: editor build completed (binary22:46,build=0). Same-binary
front-head512² captures:
- `Tina.g5-lod1.persona.json` (`render_config.strand_lod_subdivisions=1`):
  log `Authored groom strand LOD · 1 subdivisions (persisted render_config)`;
  68,005 curves, **3,047,186 packed segments**,292,529,856 bytes,capacity
  402,653,184; PNG sha256 `6283814a8fc99d39…`, equal to round24
  `--hair-look subdiv=1` LOD1.
- default `Tina.persona.json` (render_config default2): log subdivisions2;
  **6,094,372 segments**,585,059,712 bytes,capacity805,306,368; PNG sha256
  `d21635aad7a084a1…`, equal to round15 default.

So persisted `render_config.strand_lod_subdivisions` reaches the Studio hero
draw, halves segment/bytes — not just a stored field. Logs
`studio-lod1-persisted.log`, `studio-default-ctl.log`; PNGs
`studio-lod1-persisted.png`, `studio-default-ctl.png` under
`port_mounts/persona-tina-g5-1-g5-2/`. Higher-res geometry coverage NOT run.

### Clip-pose sweep VERIFIED — 5 fixed poses×2 LODs (front)

[research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md):
editor build EXIT0,Finished dev profile6m58s,fresh binary22:59;
`clip:neck`/`clip:forearm` tokens accepted;512² front head,68,005 curves.

- **clip:neck** (`Persona neck check`, neck_01+15°X@0.6s): masks38,812→38,763;
  intersection38,353;union39,222;symdiff**869**;IoU**0.977844**;area ratio
  0.998738;bbox both[122,44,445,445],shift0;neck baseline vs neutral89,576
  changed px. PNGs shas75427c88…/76b4e13a…/58261eaa….
- **clip:forearm** (`Persona forearm check`, lowerarm_l+35°Z@0.6s): masks
  35,362→35,260;intersection34,886;union35,736;symdiff**850**;IoU**0.976214**;
  area ratio0.997116;bbox[96,49,410,431]→[96,49,409,431],shift[0,0,−1,0];
  forearm LOD0 vs neutral LOD0 changed4,953 px (arm moved) but hair mask
  metrics exactly neutral;baseline vs neutral4,980px;vs neck89,576px. PNGs
  shas5c505c66…/a72e0c0d…/b8759d6f….

**Verified sweep now 5 fixed poses×2 LODs (front): neutral,pose9,pose27,
clip:neck,clip:forearm.** Still no shoulder,combined hair+cloth,intersection/
tolerance,profile/three-quarter LOD capture,Player LOD continuity or temporal
threshold. **G5-4 remains FAIL/not re-audited.**

### Round-47 profile and studio (three-quarter-like) views — clip:neck

[research/g5-4-hair-lod-continuity.md](research/g5-4-hair-lod-continuity.md):
CLI angles front[0,0],profile[90,0],studio[18,4] (only three-quarter-like
option; `three_quarter` token does not exist);clip:neck,512²,68,005 curves,
subdiv2|1,strand-budget0 baseline;all exit0 under
`port_mounts/persona-mc-tina-hair-round47/`.
- profile90°: masks109,426/109,339;inter109,224;union109,541;symdiff**317**;
  IoU**0.997106**;bbox both[94,69,466,511];area0.999205;shift0. Hash lod0
  8ae00c26…,lod1 9889233f…,baseline dc90948e…;profile LOD0 vs front LOD0
  123,092 changed px.
- studio18°yaw4°pitch:masks87,017/86,966;inter86,835;union87,148;symdiff**313**;
  IoU**0.996408**;bbox both[95,100,474,511];area0.999414;shift0. Hash lod0
  21826ec1…,lod1 cc107f74…,baseline 48cd01cb…;studio LOD0 vs front109,721px.
- GLB clip inventory exactly3:forearm,neck,"Persona wardrobe fit check"
  (clavicle_l+thigh_l rotations). **No explicit shoulder/upperarm clip;**
  wardrobe check has no CLI token and was not rendered.
**Verified sweep 5 poses×2LOD×3views where available** (front all5;clip:neck
profile+studio). Still missing shoulder-girdle capture,combined hair+cloth,
intersections/tolerance,Player LOD continuity,temporal pop threshold. G5-4 FAIL.

## G4 status (unchanged; current record round39)

[G4-look-receipt.md](gates/G4-look-receipt.md): **FAIL3/4,no candidate**:
G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL; HEAD`169b2b3…`,digest`32eb10d7…` at
23:10:20Z (4,790 files/858,698,452 B). **G4-4 is primarily missing source
data:** no authored face SRMF/Scatter or teeth/eye SRMF/normal (7 explicit
warnings;no fabrication); face basecolor/normal overrides+all body channels
exist;gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D defaults not authored beauty
data and not sampled yet. Round40 authored iris wires17/19 numeric fields but
Iris006 pattern/palette missing (procedural only);mhpkg_material11 passed,
face_refinement13 passed. **No G4-4 pass;G4 remains3/4.**

## Evidence and test counts (reported round 47)

| Check | Result | Scope |
| --- | ---: | --- |
| G6 round47 re-audit | **FAIL 2 PASS /2 FAIL** | G6-3 PASS,G6-4 PASS;G6-1,G6-2 FAIL;no candidate;no G7 |
| G6 round47 snapshot | HEAD`9b986d02…`;digest`1cec84a5…` at05:09:01Z | 5,169 files/905,198,125 B;7 unrelated dirty excluded |
| G6 export package tests | **2 passed;EXIT0** | 0.07s;source-tree-deleted fresh child parity;tamper/refusal;05:08:34Z |
| G6-3 export→fresh-import | **PASS** | stored evaluation-summary digest parity;not new DnaV28 run |
| G6-4 not-matched re-audit | **PASS** | 15 rows:4 CLOSED,11 ACCEPTED LIMITATION,0 unclassified;bookkeeping only |
| G6-2 round47 reference-byte gate | **post-audit;6 ref tests+2 export tests pass** | 2,009 digests;exact whole-file only;not legal clearance;not re-audited;G6-2 remains FAIL |
| G5 round47 profile clip:neck | **IoU0.997106;diff317px** | masks109,426/109,339;90°profile;front-separated view |
| G5 round47 studio clip:neck | **IoU0.996408;diff313px** | masks87,017/86,966;18°yaw4°pitch;only three-quarter-like option |
| G5 round44 audit | **FAIL1/3** | G5-1 PASS;G5-2,G5-3,G5-4 FAIL;no candidate;no G6 |
| G5 round46 persisted LOD | **VERIFIED** | subdiv1 3,047,186 segments vs default6,094,372;halved;PNG matches LOD1/default |
| G5 round46 clip:neck | **IoU0.977844;diff869px** | masks38,812/38,763;5-pose sweep front |
| G5 round46 clip:forearm | **IoU0.976214;diff850px** | masks35,362/35,260;neutral-equivalent hair (arm moved4,953px) |
| G5-4 sweep | **5 poses×2LOD×3views where available** | front all5;clip:neck profile+studio;no shoulder-girdle/cloth/intersection/Player proof |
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
- **G6:** **FAIL — 2 PASS / 2 FAIL** (round47 receipt, HEAD`9b986d02…`):
  G6-3 PASS,G6-4 PASS;G6-1,G6-2 FAIL. No candidate; no G7.
- **G7–G8:** no receipt. No G6/G7 claim; no signed gate/release clearance.

## Top remaining gates / latest priorities

1. **G6 at FAIL 2 PASS /2 FAIL: G6-3/G6-4 PASS; G6-1/G6-2 FAIL. Round48
   G6 re-audit in progress.** Need fixed-rig3-view×4-state complete-character
   matrix with truthful readout (G6-1); native PersonaCookedPack/FPPERS01
   provenance or real pack,byte-level zero-UE-EULA/reference audit and
   material digest comparison (G6-2). Round47 exact-byte ledger does not
   close this. No G6 candidate; no G7.
2. **G5-1 PASS; G5-2/G5-3/G5-4 remain FAIL.** Round46 verified persisted LOD
   and clip:neck/forearm sweeps (5 poses front), but no high-res no-hole proof,
   no cards/physics; G5-3 seam .36 area fail; round47 profile/studio views
   added for clip:neck but no shoulder-girdle/cloth/intersection/Player LOD/
   temporal proof. No G5 candidate.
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

## Stale claims still in other docs (not rewritten here)

- Pre-round48 G6 text says G6-2 lacks any reference-byte audit; round47
  adds an exact-byte ledger gate(post-audit,not re-audited;not a G6 pass/legal
  clearance). Round48 G6 re-audit log exists/no receipt.
- Pre-round48 G5 text says no profile/three-quarter LOD; round47 adds
  clip:neck profile/studio (IoU0.997106/0.996408);G5 still1/3,G5-4 FAIL.
- Pre-round47 G6 text says G6 1/3 or implementation-only; round47 re-audit is
  **FAIL 2 PASS /2 FAIL: G6-3 PASS,G6-4 PASS,G6-1,G6-2 FAIL**. The receipt’s G6-4
  paragraph has a stale “G6-3 remain FAIL” sentence; use Result/G6-3 PASS.
- Pre-round47 G5 text says persisted LOD unverified/clip evaluator uncompiled;
  round46 now VERIFIED both (segments/bytes halved;5 poses front); no G5 pass.
- Pre-round46 G6 text says FAIL0/4; round46 is FAIL1/3 (G6-4 PASS),round47
  is FAIL2 PASS /2 FAIL (G6-3/G6-4 PASS).
- Pre-round45 G5 text says round44 hole metric unresolved; round45 geometry
  coverage consistent with subpixel; high-res missing;G5 still1/3.
- Pre-round44 G5 text says no two-shape settlement or hair-only neutral LOD;
  round44 accepts shape2 static PASS but seam/gravity fail,pose9 0.980384,
  render_config;G5 still1/3.
- Pre-round43 G5 text says all-three full-follower renders pending/G5 0/4;
  round43 accepts count auth+all-three→G5-1 PASS,G5 still1/3.
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric fields but Iris006 pattern/palette+face/teeth/eye SRMF/Scatter
  remain missing source data. G4 stays3/4.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it;old G4 “in progress”/round36 FAIL0/4 historical.
- Studio doc old “no cross-process file freshness/lock check” stale;old
  body-controls docs limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
