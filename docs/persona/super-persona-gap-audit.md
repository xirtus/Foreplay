# Super Persona gap audit

**Snapshot:** 2026-12-21 **17:18 CST**, round-40 status refresh (after the
round-39 G4 re-audit; G5 audit starting). This is the gap register for
[super-persona.md](super-persona.md); [super-persona-status.md](super-persona-status.md)
is the one-page state. Counts are reported evidence; this docs-only refresh
did not re-run suites. Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-39 re-audit is still FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS,
G4-3 PASS, G4-4 FAIL. No G4 candidate; no G5.** No G5–G8 receipt; no signed
gate, parity or release-clearance claim.

**Round-40 state:** G4 remains **FAIL 3/4** from the latest (round39) receipt;
no G4 pass. **G5 audit is starting** (lead-reported). At this snapshot there is
no G5 receipt, gate log artifact, or G5 result in `docs/persona/gates`, and no
round40 G4/G5 docs change had landed. No G5 claim; no G5 candidate. G5 is the
groom/garment/cloth/material gate (three MC Tina grooms full counts, cloth
sims, attachments/LOD); actual audit evidence must be recorded when it appears.

**G4-4 is materially moved but not closed.** Round-38 follow-up evidence
accepted in the round-39 receipt: v38-cal eye calibration passes all prior
eye-band-v2 gates (lit140,shadow29,lid18.3/1.00,fraction1.00,catchlight606;
raw v37 failed372/166); jaw-open T_Gray_Teeth_D atlas changes8,872px>6
(6,176>16); channel shader consumes authored metallic/fuzz/MFP luminance;
preview look consumer applies12/158 active fields,146 unsupported. Still
blocking: no authored iris pattern/material map, no authored eye/teeth
SRMF/normal maps, no per-texel face SRMF/normal/Scatter path, no shaded micro
masks/microdetail,146/158 active look fields unconsumed, no final all-surface
board and no fail-closed hero-output gate on missing-channel warnings.

## Evidence run (reported round 39)

```text
G4 round39 re-audit: attempted 2026-12-21T22:51:16Z; recorded 23:13:00Z
snapshot HEAD169b2b3… (includes round38 commits5dee9fc and e8e98ab)
clean commit-tree digest 32eb10d7… at23:10:20Z, 4,790 files /858,698,452 B
unrelated concurrent worktree edits excluded
RESULT: G4 FAIL — 3 PASS /1 FAIL (G4-1,G4-2,G4-3 PASS; G4-4 FAIL); no candidate; no G5
round39 test attempt blocked by another agent's cargo lock -> no result
evidence: checked-in round38 tests/numeric receipts + lead-reported preview test1/240
ROUND38 G4-4 FOLLOW-UP (accepted as evidence, not a G4-4 pass):
  v38-cal: lit140≤300,shadow29≤40,lid18.3≤20,frac1.00,catchlight606
  raw v37 failed372/166; bounded luma gain.57242, authored chroma retained
  jaw-open teeth 8,872px>6 (6,176>16), bbox mouth/teeth only
  metallic1 3,477px (luma83.32→34.67); fuzz1 2,939px→86.66; MFP0 3,171px
  preview consumer12/158 active fields applied,146 unsupported; runtime_look2
prior round38 receipt archived at G4-look-receipt-round38.md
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
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md)/JSON: attempted22:51:16Z, recorded23:13:00Z; snapshot HEAD`169b2b3…` (includes round38 commits`5dee9fc`,`e8e98ab`); clean commit-tree digest`32eb10d7…` at23:10:20Z,4,790 files/858,698,452 B; unrelated concurrent edits excluded. G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL. Prior [round38](gates/G4-look-receipt-round38.md) archived. | **G4-4 only remaining clause.** No candidate; no G5. |
| **G4-1 PASS (data-only, retained)** | RuntimeLookDocument:359 authored leaves→158 active+201 inactive,26 layers/11 families,13 texture roles,typed values/masks; tears/wetness unavailable explicit; legacy freckle shortcut not called. Preview consumer:12/158 fields via RuntimeLookPreviewParams (skin roughness,freckle density,8 accent rednesses,foundation colour+intensity);146 unsupported explicit. Prior runtime_look2 tests pass (lead reports preview-look test1/240,not audit-rerun). | Data-only clause passes; shading is G4-4. |
| **G4-2 PASS (channel data contract, retained)** | Per-texel metallic[]/fuzz[], Scatter mfp_rgb[], micro-mask order, head-mask slices0..9, separate UI setter/baked names; T_Body_SRMF.B=0 zero metallic. Round38 actually shades metallic/fuzz/MFP luminance in WGSL: metallic1 changes3,477px (luma83.32→34.67),fuzz1 2,939px (→86.66),MFP0 3,171px; metallic/fuzz0 andMFP1 exactly legacy. Numeric authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader passes; mhpkg_material10 tests pass. | Coverage partial: micro masks/microdetail not shaded; MFP chroma not used; head weights all0 no sampling. These are G4-4, not G4-2. |
| **G4-3 PASS (resolver/emission, retained)** | resolve_look_texture_keys emits exactly9face+11body keys;5 explicit overrides final;missing high-res→UnresolvedHighResolution+warning (never placeholder);Cavity_Chest_VT unsupported. look_texture_keys3 tests pass. | Resolver complete; actual renderer consumption remains G4-4. |
| **G4-4 — FAIL (round39), materially moved** | Accepted evidence: v38-cal authored pupil.955 + authored sclera chroma at bounded luma gain.57242 passes eye-band-v2 — lit140≤300,shadow29≤40,lid18.3≤20,frac1.00,catchlight606; raw v37 failed372/166. Jaw-open T_Gray_Teeth_D atlas **8,872px>6 (6,176>16),bbox mouth/teeth only**; teeth4,595verts/8,350tris,head24,408verts/48,004tris. Channel shader metallic1 3,477px/fuzz1 2,939px/MFP0 3,171px; defaults legacy-equal. Preview look consumer12/158 applied,146 unsupported. face_refinement12 passed. | **Still blocking exact residual:** no authored iris pattern/material map (Iris006 picker,procedural fallback); no authored eye/teeth SRMF/normal maps (teeth neutral dielectric SRMF); no per-texel face SRMF/normal/Scatter path (MFP only luminance-scales scalar scatter,chroma partial); micro masks/microdetail not shaded;146/158 active look fields unconsumed (eyes,teeth,nails,regional makeup); no final board showing real supplied channels for every final surface; no fail-closed hero-output gate on missing-channel warnings. **One smallest next:** actual authored Iris006 color/material texture path + final eye-surface receipt; then eye/teeth SRMF/normal and per-texel skin SRMF/Scatter. Do not promote G4-4 until every final surface has a supplied-channel receipt and missing channels fail hero output. |
| **G5 — audit starting (lead-reported)** | No G5 receipt/log/gate artifact at snapshot. Gate covers three MC Tina grooms full counts (281,867 strands incl3,380 guides;11,475,378 vertices), cloth sims/arrays, attachments and LOD. | No G5 claim/candidate. Record audit log/receipt when it appears; G4 remains FAIL3/4 and no G4 pass claim. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired; Hair LOD1 Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G5–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause.** One smallest next step: replace
   the procedural iris fallback with an actual authored Iris006 color/material
   texture path and record that final eye-surface receipt. Then close
   eye/teeth SRMF/normal and per-texel skin SRMF/Scatter; address micro masks/
   microdetail,146/158 unconsumed fields,no final all-surface board and no
   fail-closed missing-channel hero output. Do not promote G4-4 until every
   final surface has a supplied-channel receipt. Owner signatures G0–G3
   remain required.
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
6. **G5 audit starting:** lead-reported; no G5 receipt/log artifact yet. Do
   not confuse this with a G5 pass; G4 remains FAIL3/4 and all G4-4 residuals
   stay. Record G5 evidence only when its own gate log/receipt appears.
7. **Release:** no G5–G8 receipt; no legal clearance.

## 3. Stale lines in other docs (not rewritten here)

- Pre-round39 G4-4 text says raw authored eyes fail372/166 or teeth/freckle
  invisible closed-mouth; round38 v38-cal/teeth8,872 results supersede those
  findings, but the round39 receipt still says **G4 FAIL3/4 (G4-4 FAIL)**.
- Pre-round39 text saying round39 is pending is superseded by the round39
  receipt (`169b2b3…`).
- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4”; the
  round38/39 receipts record **FAIL3/4**.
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
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G4 round38 prior](gates/G4-look-receipt-round38.md)
- [G4-1 runtime look](research/g4-1-runtime-look.md) · [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md) · [G4-4 round38 calibration](research/face-skin-round38-authored-eye-calibration.md)
- [G4-r39 tree digest](gates/logs/G4-look-r39-tree-digest.txt) · [G4-r39 test attempt](gates/logs/G4-look-r39-tests-20261221T2253Z.log)
- [G4-r38 persona tests](gates/logs/G4-look-r38-persona-tests-20261221T2140Z.log) · [G4-r38 texture-key tests](gates/logs/G4-look-r38-texture-key-tests-20261221T2140Z.log) · [G4-r38 tree digest](gates/logs/G4-look-r38-tree-digest.txt)
- [Player DNA v2.8 runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [MHR macro preview](research/mhr-static-macro-preview.md) · [Hair round24](tina-hair-round24.md) · [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass)
- [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
