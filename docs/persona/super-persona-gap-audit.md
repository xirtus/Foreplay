# Super Persona gap audit

**Snapshot:** 2026-12-21 **17:06 CST**, round-39 status refresh (after the
round-38 G4 re-audit and round-38 G4-4 follow-up). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-38 re-audit is still FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS,
G4-3 PASS, G4-4 FAIL. No G4 candidate.** No G5–G8 receipt; no signed gate,
parity or release-clearance claim.

**Round-38 G4-4 follow-up (post-audit, not re-audited):** v38-cal eye candidate
passes all prior eye-band-v2 gates; jaw-open authored teeth changes8,872px;
channel shading consumes authored metallic/fuzz/MFP; runtime-look preview
consumer applies12/158 active fields. **G4-4 still not passed.** A round-39
`G4-look-r39-tests` log started22:56:12Z but contained only a header at
snapshot; no round39 receipt has appeared and the latest gate record remains
round38 FAIL3/4.

## Evidence run (reported round 39)

```text
G4 round38 re-audit (current gate receipt): attempted21:38:16Z; recorded21:43:00Z
snapshot commit c9ac820…; content digest e134a162… at21:41:34Z
4,684 files/832,342,619 B (git archive of commit tree); clean start
RESULT: G4 FAIL — 3 PASS /1 FAIL (G4-1,G4-2,G4-3 PASS; G4-4 FAIL); no candidate
round38 tests: runtime_look2 + mhpkg_material10; look_texture_keys3
no slow all-targets/re-render; G4-4 numeric receipt carried from round37 doc
ROUND38 G4-4 FOLLOW-UP (post-audit, not re-audited):
  v38-cal: lit140,shadow29,lid18.3/1.00,catchlight606,HF4.50/8.26,
           sclera-like169,band38.9 — all prior eye-band-v2 gates pass
  eye: v18→cal2,293px>6,max135,mean9.60,bbox(476,527)-(793,558)
  teeth: jawOpen0.77; jaw-authored vs clay 8,872px>6,6,176>16,max70,mean6.78
  face_refinement12 passed; runtime_look3 passed (preview consumer)
  channel shading: metallic1 3,477px; fuzz1 2,939px; MFP0 3,171px changes
  preview consumer: 12/158 active applied,146 unsupported; editor preview
    test blocked by shared cargo build lock (not recorded passing)
ROUND39: G4-look-r39-tests log started22:56:12Z — header only; no receipt
G3 round35 candidate PASS4/4 signed:false snapshot0b386904…; Player9,assets5,Studio5
G2 round32 candidate PASS4/4 signed:false snapshot232bcd89…; focused56,Studio41,harness20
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
| **G4 — FAIL3/4 (round38), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md)/JSON: attempted21:38:16Z, recorded21:43:00Z; snapshot commit `c9ac820…`, content digest `e134a162…` at21:41:34Z (4,684 files/832,342,619 B); clean tree at start; concurrent round38 edits excluded. G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL. Prior round36 FAIL0/4 archived. | **G4-4 only remaining clause.** Round39 re-audit test log started22:56:12Z but only header at snapshot; no round39 receipt yet. Latest gate record remains FAIL3/4. |
| **G4-1 PASS (data-only)** | Round37 runtime_look.rs to_runtime_look()→RuntimeLookDocument:359 authored leaves→158 active+201 inactive/context exact disjoint;26 layers/11 families;13 texture roles;typed values+masks;tears/wetness unavailable explicit; legacy shortcut compatibility-only. Audit: runtime_look2 tests pass. Round38 preview consumer adds preview_params/preview_summary: **12/158 active fields applied,146 unsupported** (skin roughness,freckle density,all8 accent rednesses,foundation colour+intensity); `runtime_look`**3 tests pass**. | Data-only clause passes; shading is G4-4. Round38 editor preview test `preview_look_params_apply_the_runtime_look_to_skin_textures_complexion_and_render` added but blocked by shared cargo build lock (not recorded passing). |
| **G4-2 PASS (channel data contract)** | Round37 mhpkg_material.rs exact per-texel arrays: SRMF metallic(B)/fuzz(A),stats,Scatter RGB→mfp_rgb linear no-sRGB, micro mask order, head slice0..9, name tables; mhpkg_material10 tests pass. **Round38 shader consumption:** `PersonaAuthoredSkinChannels` bindings8/9/10; metallic affects f0/diffuse, fuzz grazing sheen, MFP luminance scales scatter; defaults bit-identical. GPU test: metallic1 3,477px, fuzz1 2,939px, MFP0 3,171px changed; combined differs. | Coverage partial: micro masks compiled only; microdetail normal/cavity recorded only; MFP chroma not used; head weights all0 no sampling. These remaining visual gaps are G4-4, not G4-2. |
| **G4-3 PASS (resolver/emission)** | Round37 look_import.rs resolve_look_texture_keys:9face/11body canonical keys; overrides2face+3body=5 final,7+8 HighResolution; missing high-res→UnresolvedHighResolution+warn (no placeholder); one unsupported VT Cavity_Chest_VT→Cavity_Chest; look_texture_keys3 tests pass. | Resolver/emission complete; actual renderer consumption remains G4-4. |
| **G4-4 — FAIL (round38), follow-up candidate only** | Audit failure: raw authored-eye values eye-band-v2 lit372>300,shadow166>40,3,117 changed px; no authored iris pattern/albedo map,eye normal/SRMF,per-texel face SRMF/normal/Scatter;teeth/freckle closed-mouth2px;many fields unmapped. **Round38 post-audit:** v38-cal lit140 shadow29 lid18.3/1.00 catchlight606 HF4.50/8.26 sclera-like169 band38.9 (all prior gates pass); isolation pupil-only188/36 passes,sclera-only372/166 fails. v18→cal2,293px>6,max135,mean9.60. Jaw-open0.77 authored teeth **8,872px>6 (6,176>16,max70,mean6.78)** mouth bbox. face_refinement12 passed. | **Candidate only, no G4-4 pass.** Still blocking: authored iris/Iris006 map,eye/teeth SRMF/normal,per-texel face SRMF/Scatter (MFP luminance only),many eye/cornea/skin fields unmapped; teeth neutral dielectric fallback/no authored normal/SRMF, combined atlas only,gum not separate. v38-cal is bounded global luma gain0.57242 (authored chroma kept; v18 sclera mean closer to UE); do not promote raw authored eye values or call full authored parity. Re-audit pending. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired; Hair LOD1 Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G5–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause; round-39 re-audit test run pending.**
   Confirm v38-cal eye gates, jaw-open teeth8,872px, channel shading and
   runtime-look preview consumer; record an actual round39 receipt. Still
   blocking: authored iris/Iris006 map, eye/teeth SRMF/normal maps,
   per-texel face SRMF/Scatter shading, many authored fields unmapped, micro
   masks/microdetail/head weights unchanged. Do not promote raw authored eye
   values; v38-cal candidate only. Owner signatures G0–G3 remain required.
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

## 3. Stale lines in other docs (not rewritten here)

- Pre-round39 G4-4 text says raw authored eye values fail3/4 or teeth/freckle
  invisible closed-mouth; round38 v38-cal candidate/teeth8,872px results
  supersede those specific findings, but **the round38 gate receipt still says
  G4 FAIL3/4 (G4-4 FAIL)** and no round39 receipt exists yet.
- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4”; the round38
  receipt records **FAIL3/4**.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Older snapshots are historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits.
- Round-8 hair placement,675-overlap strap,round-13 105/121/sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round38](gates/G4-look-receipt.md) · [G4 round36 prior](gates/G4-look-receipt-round36.md)
- [G4-1 runtime look](research/g4-1-runtime-look.md) · [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md) · [G4-4 round38 calibration](research/face-skin-round38-authored-eye-calibration.md)
- [G4-r38 persona tests](gates/logs/G4-look-r38-persona-tests-20261221T2140Z.log) · [G4-r38 texture-key tests](gates/logs/G4-look-r38-texture-key-tests-20261221T2140Z.log) · [G4-r38 tree digest](gates/logs/G4-look-r38-tree-digest.txt) · [G4-r39 test log](gates/logs/G4-look-r39-tests-20261221T2253Z.log)
- [Player DNA v2.8 runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
