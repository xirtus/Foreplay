# Super Persona gap audit

**Snapshot:** 2026-12-21 **15:43 CST**, round-38 status refresh (after the
round-38 G4 re-audit). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-38 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS,
G4-3 PASS, G4-4 FAIL. No G4 candidate.** No G5–G8 receipt; no signed gate,
parity or release-clearance claim.

**G4-4 is the only failing clause:** raw authored eye values regress eye-band-v2
(lit-right372 >300 gate, shadow-left166 >40 gate; old v18 passed), 3,117 changed
pixels authored-eye vs v18, no authored iris pattern/albedo map, no eye
normal/SRMF, no per-texel face SRMF/normal/Scatter shading (MFP carried only),
teeth/freckle not visible on closed-mouth board (2px), gum colour not separated,
many eye/cornea/freckle/accent fields unmapped and warning. **Smallest next
step:** add jaw-open authored-teeth board/receipt (or teeth-only surface check)
proving bound `T_Gray_Teeth_D` albedo+tint appear; then authored iris/eye-map
and per-texel skin SRMF/Scatter shading; do not promote raw authored eye values
until eye-band-v2 gates are re-based against matched UE evidence.

**G4-1/G4-2/G4-3 PASS** as data/document/channel-data/resolver clauses:
G4-1 typed RuntimeLookDocument is enough for the data-only clause (shading is
G4-4); G4-2 exact channel arrays pass as data contract (coverage table marks
metallic/fuzz/MFP/micro masks carried-not-shaded; visual gaps belong to G4-4);
G4-3 resolver/emission complete (renderer consumption remains G4-4).

## Evidence run (reported round 38)

```text
G4 round38 re-audit: attempted 2026-12-21T21:38:16Z; recorded 21:43:00Z
snapshot commit c9ac820… (Round37 G4 layer/consumption/resolver/optics)
content digest e134a162… at21:41:34Z (4,684 files/832,342,619 B;
git archive of commit tree); clean tree at start
concurrent uncommitted round38 edits 21:40–21:41Z excluded
RESULT: G4 FAIL — 3 PASS /1 FAIL (G4-1,G4-2,G4-3 PASS; G4-4 FAIL); no candidate
round38 tests: runtime_look2 + mhpkg_material10; look_texture_keys3
  no slow all-targets/re-render; G4-4 numeric receipt from round37 doc not rerun
G4-4 receipt: eye-band-v2 lit-right372>300 gate, shadow-left166>40 gate;
  3,117 changed pixels authored-eye vs v18; teeth/freckle 2px closed-mouth
prior round36 FAIL0/4 archived at G4-look-receipt-round36.md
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
| **G4 — FAIL3/4 (round38), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md)/JSON: attempted21:38:16Z, recorded21:43:00Z; snapshot commit `c9ac820…`, content digest `e134a162…` at21:41:34Z (4,684 files/832,342,619 B); clean tree at start; concurrent round38 edits excluded. G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL. Prior [round36](gates/G4-look-receipt-round36.md) FAIL0/4 archived. | G4-4 only remaining clause. No candidate; G5–G8 no receipt. |
| **G4-1 PASS (data-only)** | `runtime_look.rs` `MhpkgLookSpec::to_runtime_look()→RuntimeLookDocument`: 359 authored leaves→158 active+201 inactive/context exact disjoint partition;26 layers over11 families;13 texture roles (8 requested-resolution+5 explicit overrides); typed Scalar/Integer/Bool/Text/Color; masks for freckle/accent region/makeup type/eye side-iris pattern/eyelash type; tears/wetness explicitly unavailable (no default). Legacy to_skin_complexion_params compatibility-only, not called. runtime_look2 tests pass. | Data-only passes this clause; shading of these fields is G4-4, not a G4-1 gap. |
| **G4-2 PASS (channel data contract)** | mhpkg_material.rs exact per-texel arrays: SRMF rgba.r specular/rgba.g roughness; metallic[]=B,fuzz[]=A,channel stats; T_Body_SRMF.B=0 all-zero metallic plane via metallic_is_zero (not bool); Scatter RGB→mfp_rgb linear no sRGB,stats,aniso0; micro masks order MaskA..D,body[1,1,0,0],head[0,0,0,1]; head-mask slice0..9; separate UI setter+baked names. mhpkg_material10 tests pass. | Coverage table explicit: metallic/fuzz/MFP/micro masks carried-not-shaded; those visual gaps are G4-4, not this data-contract clause. |
| **G4-3 PASS (resolver/emission)** | look_import.rs + look_texture_keys.rs (3 tests pass): resolve_look_texture_keys always emits9face/11body logical keys canonical; enabled overrides2face+3body=5 final,7+8 HighResolution; missing high-res→UnresolvedHighResolution+warn (never placeholder); override off→all HighResolution; missing plan keeps override+warn; one unsupported VT Cavity_Chest VT→supported Cavity_Chest. | Resolver/emission complete; actual renderer consumption is G4-4. |
| **G4-4 FAIL (authored optics partial)** | Round37 persona_face_refinement.rs authored eye transport (pupil dilation.955, limbal .775, sclera .878/.837/.817, iris fibre .9998), freckle density .12000015, bound T_Gray_Teeth_D atlas+teeth_color tint,8 authored-optics WARN. Numeric receipt: eye-band-v2 lit-right372>300 gate,shadow-left166>40 gate (raw authored look,old v18 stayed passing);3,117 changed pixels authored-eye vs v18; no authored iris pattern/albedo map (Iris006 picker; generic T_Gray_Eyes_D not bound),no eye normal/SRMF; no per-texel face SRMF/normal/Scatter shading;MFP carried only; teeth/freckle not visible closed-mouth (2px),gum not separated; many eye/cornea/freckle/accent fields unmapped+warn. | Round37 tests: face_refinement10 passed + existing eye override1+1 passed (round38 audit did not rerun the example). Smallest next: jaw-open authored-teeth board/receipt (or teeth-only check) proving T_Gray_Teeth_D albedo+tint appear; then authored iris/eye-map shading and per-texel skin SRMF/Scatter shading; do not promote raw authored eye values until eye-band-v2 gates re-based against matched UE evidence. G4-4 fail = G4 remains fail. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired; HireLOD1 Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G5–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause.** Add jaw-open authored-teeth
   board/receipt (or teeth-only surface check) proving T_Gray_Teeth_D albedo
   and tint appear; then authored iris/eye-map shading and per-texel skin
   SRMF/normal/Scatter shading; do not promote raw authored eye values until
   eye-band-v2 gates are re-based against matched UE evidence. Then re-audit
   G4; owner signatures for G0–G3 remain required.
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

- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4 with no
  re-audit”; the round38 receipt now records **FAIL3/4** (G4-1,G4-2,G4-3 PASS;
  G4-4 FAIL). Older round36 snapshot `5fb12a6d…` and round37 module-only
  statements are historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Round32–34 snapshots are historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md): program integration “not wired”, no
  Studio body tab, not persisted.
- [character-document-body-controls.md](character-document-body-controls.md)
  intro: no Player geometry/Studio body tab.
- [player-body-controls.md](player-body-controls.md) old limits: not
  synchronized, no Studio tab, private editor loader.
- [research-plan.md](research-plan.md): “8/9 commands, ReplaceLook UI pending”;
  round11 exposes all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round38](gates/G4-look-receipt.md) · [G4 round36 prior](gates/G4-look-receipt-round36.md)
- [G4-1 runtime look](research/g4-1-runtime-look.md) · [G4-2 material §10](mhpkg-material-contract.md#10-runtime-consumption-in-code-round-37-g4-2) · [G4-3 resolver](super-persona-g4-3-round37.md) · [G4-4 authored optics](research/face-skin-round37-authored-optics.md)
- [G4-r38 persona tests](gates/logs/G4-look-r38-persona-tests-20261221T2140Z.log) · [G4-r38 texture-key tests](gates/logs/G4-look-r38-texture-key-tests-20261221T2140Z.log) · [G4-r38 tree digest](gates/logs/G4-look-r38-tree-digest.txt)
- [Player DNA v2.8 runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
