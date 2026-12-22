# Super Persona gap audit

**Snapshot:** 2026-12-21 **17:49 CST**, round-41 status refresh (after the
round-40 G5 audit and round-40 G4-4 missing-data work). This is the gap
register for [super-persona.md](super-persona.md);
[super-persona-status.md](super-persona-status.md) is the one-page state.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified.

**Status words:** **Verified** = checked-in code/tests or a recorded
measurement; **Partial** = runnable but incomplete/standalone/source-specific;
**Missing** = no implementation or gate evidence. “Verified” is component
evidence, not a signed G0–G8 gate receipt.

## Verdict

**G0, G1, G2 and G3 are candidate PASS, unsigned (G2 round32, G3 round35).
G4 round-39 re-audit remains FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS,
G4-3 PASS, G4-4 FAIL; no G4 candidate. G5 round-40 audit: FAIL — 0 PASS /
4 FAIL (partial evidence only); no candidate.** No G6–G8 receipt; no signed
gate, parity or release-clearance claim. **Keep current gate states; no G4 or
G5 pass.**

**G4-4 blocker is now characterized as primarily missing source data.** The
real MC Tina package has no authored face SRMF/Scatter or teeth/eye
SRMF/normal (7 explicit warnings; no fabrication). Code cannot create them;
the gate should record them explicitly unavailable and accept the documented
fallback or narrow the clause. A smaller code slice remains: sample existing
gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D maps and produce the final signed
per-surface channel receipt. **G4 remains 3/4.** Round40 also wires 17/19
numeric iris fields (v40-authored-iris) while the actual Iris006 pattern/
palette is absent (procedural interpretation only; no authored-pattern
parity). Round40 Studio opt-in runtime-look control passes 1 test, but no
G4-4 pass.

## Evidence run (reported round 41)

```text
G5 round40 audit: attempted 2026-12-21T23:16:13Z; recorded 23:22:00Z
snapshot HEAD0afa961…, clean-tree digest33b10a12… at23:21:17Z
4,809 files /859,582,001 B; eight unrelated dirty files excluded
RESULT: G5 FAIL — 0 PASS /4 FAIL (partial evidence only); no candidate; no G6
  G5-1 FAIL: counts281,867 strands incl3,380 guides;11,475,378 verts exist; no all-three assembled render
  G5-2 FAIL: no cards/LOD/physics/authored-colour reopen; no all-three no-hole fixed view
  G5-3 FAIL: cloth60,196verts/106,891tris; one-shape121/121 pass; synthetic33/121 fail;
             CA_Casual_M_Outfit all4 LODs simPatterns=0; no two-shape settlement
  G5-4 FAIL: only isolated root anchor7.092mm movement + Studio LOD1; no combined pose/intersection/LOD proof
  no heavy cloth/groom fixtures/renders rerun; evidence from checked-in probes/docs/code reads
G4 round39 receipt remains current: FAIL3/4; G4-1,G4-2,G4-3 PASS; G4-4 FAIL; no candidate
  HEAD169b2b3…/digest32eb10d7… at23:10:20Z;4,790 files/858,698,452 B
  round39 test attempt blocked by cargo lock; no round39 test result from it
  accepted: v38-cal140/29/18.3/1.00/606; teeth8,872px>6; channel shading; preview12/158
ROUND40 G4-4:
  channel coverage:97 assets/87 unique ids,28 materials/168 bindings
  missing authored7: face SRMF,face Scatter,teeth SRMF,teeth Scatter,
                    eyes normal,eyes SRMF,eyes Scatter
  mhpkg_material11 passed; face basecolor/normal overrides + all body channels exist
  gray teeth/eye default maps exist but not sampled by textured diagnostic; not authored beauty data
  v40-authored-iris:17/19 numerics;Iris006 atlas/palette missing;eye-band140/29/18.3/1.00/606;
    band39.0; v38-cal→v40 795px>6; face_refinement13 passed; WGSL default1+alignment1
  Studio opt-in runtime-look: defaultfalse;12/158 active;1 passed(241 filtered,26.81s)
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
| **G4 — FAIL3/4 (round39), no candidate** | [G4-look-receipt.md](gates/G4-look-receipt.md): attempted22:51:16Z, recorded23:13:00Z; HEAD`169b2b3…`/digest`32eb10d7…` at23:10:20Z (4,790 files/858,698,452 B). G4-1 PASS,G4-2 PASS,G4-3 PASS,G4-4 FAIL. No round40 G4 re-audit receipt. | G4-4 only remaining clause. Round39 test attempt blocked by cargo lock. Round40 missing-data findings below do not change gate state. |
| **G4-1 PASS (data-only, retained)** | RuntimeLookDocument:359 leaves→158 active+201 inactive,26 layers/11 families,13 texture roles; masks; tears/wetness explicitly unavailable; legacy shortcut not called. Preview consumer12/158 fields,146 unsupported. Round40 Studio checkbox `super_persona_preview_use_runtime_look` defaultfalse; headless test1 passed(241 filtered,26.81s),enable>500px,disable byte-identical; prior runtime_look2. | Data-only clause passes; shading remains G4-4. Studio opt-in is not a full pass. |
| **G4-2 PASS (channel data contract, retained)** | Per-texel metallic/fuzz,Scatter mfp_rgb,micro-mask order,head slices0..9,separate UI/baked names. Round38 WGSL consumes metallic/fuzz/MFP luminance; metallic1 3,477px/fuzz1 2,939px/MFP0 3,171px; defaults legacy-equal; mhpkg_material10 at audit; Round40 coverage test→mhpkg_material11. | Coverage partial: micro masks/microdetail not shaded, MFP chroma not used, head weights0. These are G4-4, not G4-2. |
| **G4-3 PASS (resolver/emission, retained)** | resolve_look_texture_keys:exact9face/11body canonical;5 overrides final;missing high-res→UnresolvedHighResolution+warning;Cavity_Chest_VT unsupported;look_texture_keys3 pass. | Resolver complete; actual renderer consumption remains G4-4. |
| **G4-4 — FAIL (round39); missing source data + partial code** | Round39 accepted v38-cal140/29/18.3/1.00/606,teeth8,872px>6,channel shading,preview12/158. Round40: no authored face SRMF/face Scatter/teeth SRMF/teeth Scatter/eyes normal/eyes SRMF/eyes Scatter (7 explicit warnings; MC_TINA_SURFACE_CHANNEL_COVERAGE16 rows,mhpkg_material11 pass). Face basecolor/normal override + all body channels exist. Gray T_Gray_Teeth_D/T_Gray_N/T_Gray_Eyes_D exist as defaults, not authored beauty data and not yet sampled by textured diagnostic. v40-authored-iris wires17/19 numeric components (19 numeric+pattern_id6/Radial; WGSL384→464B) but Iris006 pattern/palette missing and 2 color_u not decoded; v40 eye-band140/29/18.3/1.00/606,band39.0,v38-cal→v40 795px>6;face_refinement13 passed. | **Missing source data cannot be fixed by code:** record face SRMF/Scatter and teeth/eye SRMF/normal explicitly unavailable and accept fallback or narrow clause; do not fabricate channels. Code slice: sample existing gray teeth/eye default maps + final signed per-surface channel receipt; authored Iris006 pattern/palette absent→procedural interpretation,not parity. Micro masks/microdetail still unshaded,146/158 active fields unconsumed,no fail-closed missing-channel hero gate. **No G4-4 pass.** |
| **G5 — FAIL0/4 (round40), no candidate** | [G5-groom-cloth-receipt.md](gates/G5-groom-cloth-receipt.md)/JSON: attempted23:16:13Z, recorded23:22:00Z; HEAD`0afa961…`/digest`33b10a12…` at23:21:17Z (4,809 files/859,582,001 B);8 unrelated dirty excluded. G5-1 FAIL (counts281,867 strands incl3,380 guides;11,475,378 verts exist; no all-three assembled render);G5-2 FAIL (no cards/LOD/physics/authored-colour reopen;no all-three no-hole view);G5-3 FAIL (60,196verts/106,891tris;one-shape121/121; synthetic33/121 fail;CA_Casual_M_Outfit all4 LODs simPatterns0;no two-shape settlement);G5-4 FAIL (no combined pose intersection/LOD continuity proof). | All four G5 bullets FAIL; partial evidence only. No heavy fixtures/renders rerun. Next: render all3 full-count grooms assembled; reopen groom packet with cards/LOD/physics/colour + fixed views; second-body cloth settlement; pose/LOD sweep intersections/silhouette. No G6 claim. |
| **Deeper scope beyond G2 minimal standard** | G2 candidate PASS4/4;25 exposed. | Partial: source/import plans;anatomy measurements/locks/regional sculpt/asymmetry/blend;look layers;groom editing;garment layer/seams/grading/fit/cloth params/simulation/render binding;animation retarget/face curves/keyframe playback;notice/export policy/generic publish. |
| **Cloth / ANSUR / hair / face / release** | Cloth round22 best35/121 fail/35flips;strain-only33;area-only none;ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;v16 gates188/36/18.6;v18 iris opt-in;mhr_static69/69 rest parity9.537e-7m,.732ms,unwired; Hair LOD1 Studio-only;H06 opt-in. | No true gait clip/self-collision/layers/CCD/runtime sim; A3 8-name unmeasurable; no pose correctives/main runtime; no authored maps/parity; G6–G8 no receipt; no legal clearance. |

## 2. Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause and is now mainly missing source
   data.** No authored face SRMF/Scatter and teeth/eye SRMF/normal exist;
   record explicitly unavailable + documented fallback or narrow clause; do
   not fabricate channels. Code slice: sample existing gray T_Gray_Teeth_D/
   T_Gray_N/T_Gray_Eyes_D maps and produce final signed per-surface receipt.
   Iris006 pattern/palette absent; v40 numeric iris is procedural
   interpretation only. Do not promote G4-4. Owner signatures G0–G3 remain.
2. **G5 after FAIL0/4:** render all three full-count grooms assembled;
   persist/reopen cards/LOD/physics/authored colour and fixed views; settle one
   garment on second body shape with predeclared thresholds; fixed pose/LOD
   sweep for cloth+hair intersections and silhouette continuity. No candidate.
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

## 3. Stale lines in other docs (not rewritten here)

- Pre-round41 G5 text says “audit starting, no receipt”; the round40 G5 receipt
  now records **FAIL0/4** (no candidate; no G6).
- Pre-round41 G4-4 text says no authored iris at all; round40 wires17/19
  numeric iris fields but Iris006 pattern/palette and authored face/teeth/eye
  SRMF/Scatter remain missing source data. G4 stays FAIL3/4.
- Pre-round39 G4-4 text says raw authored eyes fail372/166; round38 v38-cal
  passes prior eye gates but gates unchanged. Older snapshots historical.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it; pre-round38 G4 “in progress”/round36 FAIL0/4 is historical.
- Studio doc old “no cross-process file freshness/lock check” stale; round22
  lock/CAS (revalidated round32). [body-controls.md](body-controls.md) etc
  old limits.
- Round-8 hair placement,675-overlap strap,round-13 105/121/sclera claims
  superseded.

## 4. Evidence links

- [Status](super-persona-status.md) · [Spec §2](super-persona.md#2-current-capability-baseline-what-exists-on-2026-12-20)
- [G0](gates/G0-baseline-receipt.md) · [G1](gates/G1-import-receipt.md) · [G2 round32](gates/G2-edit-receipt.md) · [G3 round35](gates/G3-rig-receipt.md) · [G4 round39](gates/G4-look-receipt.md) · [G5 round40](gates/G5-groom-cloth-receipt.md)
- [G4 round40 channel coverage](gates/G4-look-r40-channel-coverage.md) · [G4-4 round40 authored iris](research/face-skin-round40-authored-iris.md) · [G4-1 round40 runtime look consumer](research/g4-1-runtime-look.md)
- [G5 round40 inventory](gates/logs/G5-groom-cloth-r40-inventory.txt) · [G5 round40 digest](gates/logs/G5-groom-cloth-r40-tree-digest.txt)
- [G4 round39 digest](gates/logs/G4-look-r39-tree-digest.txt) · [G4 round39 test attempt](gates/logs/G4-look-r39-tests-20261221T2253Z.log) · [G4 round39 prior38](gates/G4-look-receipt-round38.md)
- [G4-2 material §11](mhpkg-material-contract.md#11-authored-channels-in-the-persona-preview-shader-round-38) · [G4-3 resolver](super-persona-g4-3-round37.md) · [G4-4 round38 calibration](research/face-skin-round38-authored-eye-calibration.md)
- [Player DNA v2.8 runtime](player-dna-v28-runtime.md) · [MHR native starter](mhr-native-starter.md) · [Harness](harness-super-persona.md) · [Studio](studio-super-persona-adoption.md)
- [Cloth §22](research/cloth-research.md#22-round-22-strain-limiter-orderingiterations--light-area-cap--still-no-pass) · [Hair round24](tina-hair-round24.md) · [ANSUR refit](research/ansur-ii-learned-prior-refit.md) · [Face](face-refinement.md)

[Back to the Super Persona spec](super-persona.md)
