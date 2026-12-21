# Super Persona status

**Snapshot:** 2026-12-21 **17:06 CST**, round-39 status refresh (after the
round-38 G4 re-audit and round-38 G4-4 follow-up). [super-persona.md](super-persona.md) is the target specification; [super-persona-gap-audit.md](super-persona-gap-audit.md)
is the gap register. Counts are reported evidence; this docs-only refresh did
not re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1, G2 and G3 are candidate PASS, unsigned. G4 round-38 re-audit is
still FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL. No
G4 candidate.** No G5–G8 receipt; no signed gate, parity or release-clearance
claim.

**Round-38 G4-4 follow-up work (post-audit, not yet re-audited):**
- **v38-cal eye candidate:** authored pupil0.955 + authored sclera chroma at
  bounded global luma gain0.57242 → calibrated tint
  (0.502657,0.479270,0.467576), luma0.48340. Eye-band-v2 now
  **lit140(shadow29,lid18.3/1.00,catchlight606,HF4.50/8.26,sclera-like169,
  band38.9)** — all prior gates pass (lit≤300,shadow≤40,lid≤20,frac≥.95).
  A candidate only; **G4-4 not passed/signed.**
- **Jaw-open authored teeth:** `.jawOpen0.77`; the bound `T_Gray_Teeth_D`
  atlas changes **8,872 px >6 (6,176 px >16, max70, mean6.78 on changed)** in
  mouth bbox(552,826)-(708,902). First attempt identical because a label
  allowlist missed the tile; fixed and tested.
- **Round38 channel shading:** WGSL preview skin shader consumes authored
  metallic/fuzz/MFP via bindings8/9/10 (`PersonaAuthoredSkinChannels`);
  metallic1 changes3,477px (mean luma83.32→34.67), fuzz1 changes2,939px
  (83.32→86.66), MFP0 changes3,171px. Defaults are bit-identical; coverage
  stays partial (micro masks compiled only, MFP luminance not chroma, no
  microdetail stage, head weights0).
- **Round38 runtime-look preview consumer:** `RuntimeLookPreviewParams`
  applies **12 of158 active fields** (skin roughness,freckle density,all8
  accent rednesses,foundation colour+intensity); **146 unsupported** by
  family; `runtime_look` **3 tests pass**. Editor preview test was added but
  its run was blocked by the shared cargo lock (not yet recorded passing).

**Round-39 re-audit:** a `G4-look-r39-tests` log exists (started
2026-12-21T22:56:12Z) but at this snapshot contains only a header; **no
round-39 receipt has appeared**, so the latest recorded G4 result stays
round38 FAIL3/4. Do not infer a new gate outcome from the pending log.

## G4 round-38 re-audit receipt (current gate record)

[G4-look-receipt.md](gates/G4-look-receipt.md) / [JSON](gates/G4-look-receipt.json):
**G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS, G4-3 PASS,
**G4-4 FAIL**. No candidate. Attempted 2026-12-21T21:38:16Z; recorded
21:43:00Z. Snapshot commit `c9ac820…`; content digest `e134a162…` at
21:41:34Z (4,684 files / 832,342,619 B, git archive of commit tree); clean
tree at start; concurrent uncommitted round38 edits 21:40–21:41Z excluded.
Prior round36 receipt archived at
[G4-look-receipt-round36.md](gates/G4-look-receipt-round36.md).

- **G4-1 PASS (data-only):** runtime_look.rs to_runtime_look()→
  RuntimeLookDocument;359 authored leaves→158 active+201 inactive/context;
  26 layers/11 families/13 texture roles; typed values+masks; tears/wetness
  explicitly unavailable; legacy shortcut compatibility-only. **2 tests** at
  audit; round38 preview consumer raises runtime_look to **3 passed**.
- **G4-2 PASS (channel data contract):** exact per-texel SRMF metallic(B)/
  fuzz(A) arrays, stats, Scatter RGB→mfp_rgb linear no-sRGB, micro-mask order,
  head slice0..9, name tables. **mhpkg_material10 tests** at audit. Round38
  shader consumes the channels (see above); remaining partial coverage is
  G4-4.
- **G4-3 PASS (resolver/emission):** exact 9-face/11-body canonical logical
  keys; enabled overrides2face+3body=5 final; 7+8 HighResolution; missing
  high-res→UnresolvedHighResolution+warning (no placeholder); one unsupported
  VT Cavity_Chest_VT→Cavity_Chest. **look_texture_keys3 tests**.
- **G4-4 FAIL (at round38 audit):** raw authored eye values regressed
  eye-band-v2 lit-right372>300,shadow-left166>40 (old v18 passing),3,117
  changed pixels; no authored iris pattern/albedo map, no eye normal/SRMF, no
  per-texel face SRMF/normal/Scatter shading, teeth/freckle not visible
  closed-mouth2px, gum not separated, many fields unmapped. Round38 follow-up
  v38-cal/teeth/shading/channel results above are post-audit attempts, not a
  re-audit pass.

### Round-38 audit test runs

[runtime_look+mhpkg_material](gates/logs/G4-look-r38-persona-tests-20261221T2140Z.log)
**2+10 passed**; [look_texture_keys](gates/logs/G4-look-r38-texture-key-tests-20261221T2140Z.log)
**3 passed**. No slow all-targets/re-render was run. G4-4 numeric receipt was
carried from the round37 research doc (not rerun in that audit). Digest:
[G4-look-r38-tree-digest.txt](gates/logs/G4-look-r38-tree-digest.txt).

## Round-38 G4-4 follow-up detail (post-audit, not re-audited)

- **v38 calibration** — [research/face-skin-round38-authored-eye-calibration.md](research/face-skin-round38-authored-eye-calibration.md):
  isolation: pupil-only188/36/18.6 passes, sclera-only372/166/19.5 fails;
  bounded luma calibration keeps authored chroma but scales global luma to
  v18 0.48340. v38-cal140/29/18.3, catchlight606,HF4.50/8.26,sclera-like169,
  band38.9 — prior gates pass; **candidate only** (not G4-4 pass/signed).
  v18→cal2,293 px>6,max135,mean9.60,bbox(476,527)-(793,558). Limits: bounded
  global luma not an exposure solve (v18 mean closer to UE sclera mean); no
  authored iris/Iris006 map, no eye/teeth SRMF/normal maps, no per-texel face
  SRMF/Scatter, many authored eye/cornea/skin fields unmapped. Do not promote
  raw v37 tile; do not call full authored parity.
- **Jaw-open teeth** — jawOpen0.77; head24,408 verts/48,004 tris,teeth4,595
  verts/8,350 tris; `eye-refined-v38-jaw-authored-teeth` vs jaw-clay
  **8,872 px>6**,6,176>16,max70,mean6.78,bbox mouth/teeth only. First missed
  tile fixed via `uses_authored_teeth_atlas(label)`; tests
  round38_jaw_authored_teeth_tile_uses_the_atlas_allowlist and
  round38_sclera_luma_calibration_preserves_chroma_and_gain added.
  **persona_face_refinement12 passed**. Teeth still neutral dielectric SRMF
  fallback/no authored normal/SRMF; only combined atlas, gum not separate;
  evidence is atlas delta/board, not photoreal teeth claim.
- **Channel shading** — [mhpkg-material-contract.md §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38):
  `PersonaMeshInput.authored_skin: Option<PersonaAuthoredSkinChannels>`, planes
  metallic_rgba(R=SRMF.B),fuzz_rgba(R=SRMF.A),mean_free_path_rgba(RGB=Scatter
  RGB), bindings8/9/10 and `authored_skin:vec4` flags. Shader coverage:
  metallic affects dielectric f0/diffuse; fuzz grazing sheen; MFP luminance
  scales scatter weight. Defaults/unflagged bit-identical. Numeric GPU test
  changes3,477/2,939/3,171px as above. Still not shaded: micro masks,
  microdetail normal/cavity, head weights (0) and MFP chroma; MFP carried
  partial.
- **Runtime-look preview consumer** — [research/g4-1-runtime-look.md Round38](research/g4-1-runtime-look.md#round-38--runtimelookdocument--preview-consumer):
  `super_persona_preview.rs` applies `RuntimeLookPreviewParams` to Persona
  skin preview/material: skin roughness→base_roughness, accent redness→
  base_flush, foundation colour×intensity→albedo swatch, freckle density→
  SkinComplexionParams. 158 active →**12 applied**,146 unsupported; etc.
  `runtime_look`3 tests pass. Added editor preview test
  `preview_look_params_apply_the_runtime_look_to_skin_textures_complexion_and_render`
  was not yet recorded passing (shared cargo build lock); no full
  all-targets.

## Evidence and test counts (reported round 39)

| Check | Result | Scope |
| --- | ---: | --- |
| G4 round38 audit | **FAIL 3 PASS / 1 FAIL** | G4-1,G4-2,G4-3 PASS; G4-4 FAIL; no candidate |
| G4 round39 re-audit | **pending; no receipt** | test log only header at22:56Z; latest gate record round38 |
| G4 round38 audit snapshot | commit`c9ac820…`; digest`e134a162…` at21:41:34Z | 4,684 files/832,342,619 B |
| G4 round38 tests | runtime_look2 + mhpkg_material10; look_texture_keys3 | no all-targets/re-render |
| Round38 follow-up: v38-cal | eye-band-v2 all prior gates pass | lit140,shadow29,lid18.3/1.00; candidate only |
| Round38 follow-up: teeth | **8,872 px >6** | jawOpen0.77; 6,176>16,max70; bbox mouth/teeth |
| Round38 follow-up: face_refinement | **12 passed** | example suite; includes round37 test |
| Round38 G4-1 preview consumer | runtime_look **3 passed**;12/158 applied,146 unsupported | editor preview test blocked by cargo lock/no result |
| G3 round35 | **candidate PASS4/4, signed:false** | snapshot0b386904…; Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round38, commit`c9ac820…`, digest
  `e134a162…`): G4-1,G4-2,G4-3 PASS; G4-4 FAIL. No candidate.
- **G5–G8:** no receipt.

## Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause, and a round-39 re-audit is pending.**
   Inspect/confirm v38-cal eye gates, jaw-open teeth8,872px, channel shading
   and runtime-look preview consumer; re-audit G4 and record actual receipt.
   Still blocking: authored iris/Iris006 map, eye/teeth SRMF/normal maps,
   per-texel face SRMF/Scatter shading, many authored fields unmapped, micro
   masks/microdetail/head weights unchanged. Do not promote raw authored eye
   values; v38-cal is candidate only. Owner signatures G0–G3 remain required.
2. **G0/G1/G2/G3 candidate PASS await owner signatures.** G2/G3 4/4 candidate,
   signed:false; all25 commands exposed CLI28/harness30/Studio25.
3. **Deeper capabilities beyond G2 minimal standard:** source/import plans;
   anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
   groom editing; garment layer/seams/grading/fit/cloth simulation; animation
   retarget/face curves/playback; notice/export policy/generic publish.
4. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
5. **MHR/ANSUR body, hair, face:** macro preview rest-only/no correctives;
   ANSUR A3 fails; H06 opt-in; LOD1 Studio-only; iris opt-in/procedural; no
   authored maps/parity.
6. **Release:** no G5–G8 receipt; no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round39 G4-4 text says raw authored eye values fail3/4 or teeth/freckle
  invisible closed-mouth; the round38 v38-cal candidate/teeth8,872px results
  supersede those specific findings but **the round38 gate receipt still says
  G4 FAIL3/4 (G4-4 FAIL)** and no round39 receipt exists yet.
- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4”; the round38
  receipt records **FAIL3/4**.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Older snapshots are historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
