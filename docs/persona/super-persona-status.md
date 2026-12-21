# Super Persona status

**Snapshot:** 2026-12-21 **17:18 CST**, round-40 status refresh (after the
round-39 G4 re-audit; G5 audit starting). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1, G2 and G3 are candidate PASS, unsigned. G4 round-39 re-audit is
still FAIL — 3 PASS / 1 FAIL: G4-1 PASS, G4-2 PASS, G4-3 PASS, G4-4 FAIL. No
G4 candidate; no G5.** No G5–G8 receipt; no signed gate, parity or
release-clearance claim.

**Round-40 status:** G4 remains **FAIL 3/4** from the latest (round39) receipt;
do not claim a G4 pass. **G5 audit is starting** (lead-reported); at this
snapshot there is no G5 receipt, G5 gate log artifact, or G5 result in
`docs/persona/gates`, and no round40 G4/G5 docs change had landed. No G5
claim; no G5 candidate. G5 is the groom/garment/cloth/material gate
(three MC Tina grooms full counts, cloth sims, attachments/LOD); actual audit
evidence must be recorded when it appears.

**G4-4 is materially moved but not closed.** Round-38 follow-up work, accepted
as evidence by the round-39 receipt:
- **v38-cal authored-eye calibration:** authored pupil .955 + authored sclera
  chroma at bounded global luma gain .57242; all eye-band-v2 gates now pass —
  lit-right **140≤300**, shadow **29≤40**, lid mean **18.3≤20**, frac **1.00**,
  catchlight **606**. Raw v37 was 372/166. Bounded luma calibration, not full
  authored-eye parity.
- **Jaw-open authored teeth:** `T_Gray_Teeth_D` 1024² atlas now sampled;
  jaw clay→authored teeth **8,872 px>6 (6,176>16)**, bbox mouth/teeth only.
- **Channel shading:** WGSL preview consumes authored metallic/fuzz/MFP
  luminance; metallic=1 changes3,477px (mean luma83.32→34.67), fuzz=1 2,939px
  (83.32→86.66), MFP=0 3,171px; metallic/fuzz=0,MFP=1 equal legacy.
- **Preview look consumer:** **12/158** active fields applied (skin roughness,
  freckle density, 8 accent rednesses, foundation colour+intensity); **146
  unsupported** explicitly reported. Lead reports preview-look test passes
  **1/240** (not rerun by this audit).

**Still blocking G4-4 (exact residual):** no authored iris pattern/material
map (Iris006 picker; procedural iris fallback); no authored eye/teeth
SRMF/normal maps (teeth neutral dielectric SRMF); no per-texel face
SRMF/normal/Scatter path (MFP only luminance-scales scalar scatter; chroma
partial); micro masks/microdetail not shaded; **146/158** active look fields
unconsumed (eyes,teeth,nails,regional makeup); no final board showing real
supplied channels for every final surface; no fail-closed hero-output gate on
missing-channel warnings. **One smallest next step:** replace the procedural
iris fallback with an actual authored Iris006 color/material texture path and
record that final eye-surface receipt. Then close eye/teeth SRMF/normal and
per-texel skin SRMF/Scatter. Do not promote G4-4 until every final surface has
a supplied-channel receipt and missing channels can fail hero output.

## G4 round-39 re-audit receipt (current gate record)

[G4-look-receipt.md](gates/G4-look-receipt.md) / [JSON](gates/G4-look-receipt.json):
**G4 still FAIL — 3 PASS / 1 FAIL.** G4-1 PASS, G4-2 PASS, G4-3 PASS,
**G4-4 FAIL**. No candidate; no G5. Attempted 2026-12-21T22:51:16Z; recorded
23:13:00Z. Snapshot HEAD `169b2b3…` (includes round38 commits `5dee9fc` and
`e8e98ab`); clean commit-tree digest `32eb10d7…` at 23:10:20Z, **4,790 files
/ 858,698,452 B**. Unrelated concurrent worktree edits excluded. Prior:
[round38](gates/G4-look-receipt-round38.md) archived.

- **G4-1 PASS (data-only, retained):** RuntimeLookDocument:359 authored
  leaves→158 active+201 inactive,26 layers/11 families,13 texture roles,
  typed values/masks; tears/wetness explicit unavailable; legacy freckle-only
  shortcut not called. Now consumed by preview:12/158 fields via
  RuntimeLookPreviewParams (skin roughness,freckle density,8 accent rednesses,
  foundation colour+intensity);146 unsupported explicit. Prior runtime_look
  **2 tests pass** (round38 preview consumer adds mappings; lead-reported
  preview-look test1/240,not audit-rerun).
- **G4-2 PASS (channel data contract, retained):** per-texel metallic[]/
  fuzz[], Scatter mfp_rgb[], micro-mask order, head-mask slices0..9, separate
  UI setter/baked names; T_Body_SRMF.B=0 zero metallic. Round38 actually
  shades metallic/fuzz/MFP luminance in WGSL: numeric
  authored_metallic_fuzz_and_mfp_channels_are_consumed_by_the_skin_shader
  passes; metallic=1 3,477px, fuzz=1 2,939px, MFP=0 3,171px; metallic/fuzz=0
  and MFP=1 exactly equal legacy. mhpkg_material **10 tests pass**.
- **G4-3 PASS (resolver/emission, retained):** resolve_look_texture_keys
  emits exactly9face+11body keys;5 explicit overrides final;missing
  high-res→UnresolvedHighResolution+warning (never placeholder);
  Cavity_Chest_VT unsupported. look_texture_keys **3 tests pass**.
- **G4-4 FAIL (materially moved, not closed):** evidence above; raw authored
  eye v37 failed372/166; v38-cal passes prior gates; teeth8,872px; channel
  shading and preview consumer. Still blocking residuals listed above.

### Verification this round

The round-39 test attempt was blocked by another agent's cargo lock
([log](gates/logs/G4-look-r39-tests-20261221T2253Z.log)); **no round-39 test
result from that attempt.** Evidence above is checked-in tests/numeric
receipts in round38 commits plus lead-reported preview test1/240. No G4
candidate. Snapshot digest:
[G4-look-r39-tree-digest.txt](gates/logs/G4-look-r39-tree-digest.txt).

## Evidence and test counts (reported round 39)

| Check | Result | Scope |
| --- | ---: | --- |
| G4 round39 re-audit | **FAIL 3 PASS / 1 FAIL** | G4-1,G4-2,G4-3 PASS; G4-4 FAIL; no candidate; no G5 |
| G4 round39 snapshot | HEAD`169b2b3…`; digest`32eb10d7…` at23:10:20Z | 4,790 files/858,698,452 B; round38 commits included |
| Round39 test attempt | **blocked by cargo lock** | no round39 result from that attempt |
| v38-cal eye gates | **140/29/18.3/1.00/606** | prior gates300/40/20; candidate only; raw v37 failed372/166 |
| Jaw-open teeth | **8,872 px>6** | 6,176>16; bbox mouth/teeth only |
| Channel shading | **3,477 / 2,939 / 3,171 px** | metallic1/fuzz1/MFP0; defaults legacy-equal |
| Preview look consumer | **12/158 applied,146 unsupported** | lead-reported preview test1/240; prior runtime_look2 |
| face_refinement (round38) | **12 passed** | example suite; includes round37 authored test |
| G3 round35 | **candidate PASS4/4, signed:false** | snapshot0b386904…; Player9,assets5,Studio5 |
| G2 round32 | **candidate PASS4/4, signed:false** | snapshot232bcd89…; focused56,Studio41,harness20 |
| exposure | CLI28 / harness30 tools / Studio25/25 | all25 commands |

The one ignored super-persona test is fixture-gated Humanoit handoff. No full
all-targets run. G0 snapshot counts remain persona all-targets274/0/7
(library252/7),super62/1,assets86,licence-boundary1,Python rights18.

## Gate state

- **G0/G1/G2/G3:** candidate PASS, unsigned. G3 round35 candidate PASS4/4
  (`0b386904…`); G2 round32 candidate PASS4/4 (`232bcd89…`).
- **G4:** **FAIL — 3 PASS / 1 FAIL** (round39, HEAD`169b2b3…`, digest
  `32eb10d7…`): G4-1,G4-2,G4-3 PASS; G4-4 FAIL. No candidate.
- **G5:** audit starting (lead-reported; no G5 receipt/log artifact at snapshot).
- **G6–G8:** no receipt.

## Top remaining gates / latest priorities

1. **G4-4 is the only remaining G4 clause.** One smallest next step: replace
   the procedural iris fallback with an actual authored Iris006 color/material
   texture path and record that final eye-surface receipt. Then close
   eye/teeth SRMF/normal and per-texel skin SRMF/Scatter; address micro masks/
   microdetail, 146/158 unconsumed fields, no final all-surface board and no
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

## Stale claims still in other docs (not rewritten here)

- Pre-round39 G4-4 text says raw authored eyes fail372/166 or teeth/freckle
  invisible closed-mouth; round38 v38-cal/teeth8,872 results supersede those
  findings, but round39 receipt still says **G4 FAIL3/4 (G4-4 FAIL)**.
- Pre-round39 text saying round39 is pending is superseded by the round39
  receipt (`169b2b3…`).
- Pre-round38 G4 text says “G4 in progress” or “round36 FAIL0/4”; round38/39
  receipts record **FAIL3/4**.
- Pre-round35 G3 text says round34 FAIL3/4; round35 candidate PASS4/4
  supersedes it. Older snapshots are historical only.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md) etc stale program-integration wording;
  [player-body-controls.md](player-body-controls.md) old limits.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
