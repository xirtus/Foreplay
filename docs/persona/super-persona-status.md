# Super Persona status

**Snapshot:** 2026-12-21 **10:54 CST**, round-33 status refresh (after the
round-32 G2 candidate PASS; a G3 attempt is now in progress). [super-persona.md](super-persona.md) is the target
specification; [super-persona-gap-audit.md](super-persona-gap-audit.md) is the
gap register. Counts are reported evidence; this docs-only refresh did not
re-run suites. Gate receipts were not modified. “Verified” is component
evidence, not a signed gate.

## Bottom line

**G0, G1 and now G2 are candidate PASS and unsigned.**
- **G2 round-32 re-audit: PASS, 4/4 bullets, signed:false.**
  Receipt snapshot `232bcd89…`; owner signature is still required. This is
  a candidate PASS, not a signed gate.
- **G0 and G1 remain candidate PASS, unsigned.**

**G3 attempt in progress (actual execution log present):**
`gates/logs/G3-r33-foreplay-persona-dna-v28-lib-20261221T1651Z.log` records
RUN G3-r33, START 2026-12-21T16:52:02Z, CMD `cargo test --locked -q -p
foreplay-persona --lib dna_v28`. The log has no result yet and no G3 receipt
exists at this snapshot. No G3 pass is claimed. No G3–G8 receipt; no signed
gate, parity, or release-clearance claim.

**All 25 `SuperPersonaCommand` variants are covered on all surfaces: CLI 28
`program-*`, harness 30 tools, Studio 25/25.** Round 31 added animation
(`SetCharacterAnimationClip`/`ClearCharacterAnimationClip`) and the G2-3
owners (`SetIdentitySculpt`, `BeginProviderJobSubmission`); 
`SuperPersonaProgram::export_character_document(policy)` is the actual export
operation. Round 32 closed the surface exposure. The audited "minimal
example" standard passes; deeper features remain partial (scope note below).

## Round-32 G2 receipt

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
**candidate PASS, signed:false, all four bullets pass.** Owner signature is
required. Attempted 2026-12-21T16:22:48Z; recorded 16:43:00Z. Snapshot
`232bcd89…` at 16:41:55Z (4,187 files / 0 missing / 765,037,310 B); HEAD
`50b75ce` plus uncommitted round-32 exposure; exposure edits stopped at
16:36:13Z, no G2 source change after; worktree not frozen. Audit refresh wrote
3 files; `--check` exit 0. Previous receipt preserved as round30.

### What moved

- **Round 31:** animation family completed the final §4.3 family; added
  `SetIdentitySculpt` (TopologyMismatch owner), `BeginProviderJobSubmission`
  (JobNotApproved owner) and `export_character_document(policy)` (actual
  rights export operation).
- **Round 32:** exposure closed — CLI 28 `program-*`, harness 30
  `super_persona_*` tools, Studio 25/25 distinct `SuperPersonaCommand` refs
  cover all 25 command variants.

### G2 bullets

- **G2-1 PASS:** round-32 cross-surface probe: Studio rev0 → CLI rev1 →
  harness sees rev1 → stale open Studio apply/save get typed StaleRevision
  with no state/file mutation → fresh Studio sees rev1. G2 probe 12 tests
  include independent opens, two-thread concurrent save exactly one winner,
  stale apply/save and undo/redo replay.
- **G2-2 PASS at the gate's minimal-example standard:** all eight §4.3
  families now have at least one minimal example — source/import
  AttachCharacterDocument; anatomy/identity SetBodyControls, SetIdentitySculpt,
  SetHumanoitMacro; rig/pose face-pose presets; look ReplaceLook; groom
  Set/ClearCharacterAuthoredGroom; garments Set/ClearCharacterGarment;
  animation Set/ClearCharacterAnimationClip; provenance/export rights ledger
  set/clear plus export operation. 25 variants; all CLI28/harness30/Studio25.
  Save/reopen (animation2,facepose2,rights2,groom2,garment2,program_cli9,
  editable-digest/redo3,G2 probe12) focused **56 passed** across13 binaries;
  Studio **41**, harness **20**. Undo restores editable_digest; full
  canonical_digest still advances; redo replay persists; preview no-leak.
- **G2-3 PASS:** all six typed variants have command-level or actual
  export-operation owners — UnresolvedRefs via ReplaceLook; UnsupportedCapability
  via AttachCharacterDocument source scope + look helper; DeterminismMismatch
  via forged groom source pin; TopologyMismatch via SetIdentitySculpt;
  JobNotApproved via BeginProviderJobSubmission; RightsViolation via
  export_character_document(policy): missing doc/ledger/unknown licence/
  non-redistributable typed with snapshot unchanged/no payload, cleared →
  export receipt. Out-of-range body controls remain atomic Validation
  (`BodyControlError`/Validation, no distinct OutOfRange variant);
  RightsViolation is a pure export operation, not a `SuperPersonaCommand`;
  the export method has no CLI/harness/Studio transport reference.
- **G2-4 PASS:** Studio 41 passed including both scene-placement tests;
  `EditorCommand::InsertNode` carries persona_document + revision, dispatches
  via `app.execute_command`, undo restores scene only, outside-folder/
  unpublished rejected. Session-memory attach and InsertNode-only caveats
  remain.

**Scope note (not a failure):** deeper features remain partial — source/import
plans; anatomy measurements/locks/regional sculpt/asymmetry/blend; look layers;
groom editing; garment layer/seams/grading/fit/cloth simulation; animation
retarget/face curves/playback; provenance notice/export policy/generic publish.

## Evidence and test counts (reported round 33)

| Check | Result | Scope |
| --- | ---: | --- |
| round-32 focused `super-persona` | **56 passed, 0 failed** | 13 binaries |
| round-32 Studio `--lib super_persona` | **41 passed** | G2 audit |
| round-32 harness `--lib super_persona` | **20 passed** | G2 audit |
| cross-surface probe | **1 passed** | G2 probe12 tests |
| audit refresh | 3 files written; `--check` exit 0 | round32 |
| `super-persona --test program_cli` | **9 passed** | round32 |
| round-32 harness | **105 full / 20 super_persona / 30 tools, 1 ignored** | round32 |
| exposure | **CLI28 / harness30 tools / Studio25/25** | round32 |
| command count | **25** | 21 audited +2 animation +2 G2-3 owners |
| last full `super-persona --all-targets` | **83 passed, 0 failed, 1 ignored** | round25; **no full run round32** |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |
| last Studio runs | session18; persona_studio39/3 ignored; persona74/7 ignored | round30 recorded |

The one ignored super-persona test is the fixture-gated Humanoit handoff. G0
snapshot counts remain persona all-targets274/0/7 (library252/7), super62/1,
assets86, licence-boundary1, Python rights18. No full super-persona
all-targets run round32.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — candidate PASS 4/4, signed:false

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 32, snapshot `232bcd89…`, attempted 16:22:48Z/recorded16:43:00Z,
4,187 files/0 missing/765,037,310 B at16:41:55Z; worktree not frozen.
**G2-1 PASS, G2-2 PASS (minimal-example standard), G2-3 PASS, G2-4 PASS.**
Owner signature required; candidate pass only. Prior round30 receipt preserved.
G3 attempt in progress: actual log only, no result/receipt yet.

## Verified now (component evidence)

- **Animation clip family (2 commands, 2 tests):**
  [super-persona-g2-2-round31.md](super-persona-g2-2-round31.md). Optional
  `CharacterDocument.animations: BTreeMap<String, CharacterAnimationClip>`
  keyed by exact glTF animation name; receipt pins clip_name, source_sha256/
  source_bytes, clip_sha256 (compact JSON of animation object), channels and
  samplers. validated_animation_clip re-reads the source GLB, verifies exact
  bytes/hash, requires exactly one named animation, checks channel/sampler/
  accessor structure and interpolation; verify re-derives;
  with_revised_animation_clip/remove and Set/ClearCharacterAnimationClip require
  attached document; invalid/source-forged atomic reject; unknown clear
  error; identity no-change; 64-clip cap; digest/undo/redo/stale/replay/save-
  reopen covered. Limit: validated reference only — no retarget map, face
  curves, keyframe evaluation/playback or clip editing; source change
  invalidates receipts.
- **G2-3 owners + export:** SetIdentitySculpt owns TopologyMismatch via
  validate_identity_sculpt_topology (atomic mismatched-triangle reject; same
  request id then succeeds; undo). BeginProviderJobSubmission owns
  JobNotApproved via require_provider_job_approved + begin_submission (Draft
  atomic reject; approved→Submitting; undo). Identity_sculpt/provider_job_ledger
  are in project/session editable state. export_character_document(policy) →
  SuperPersonaExportReceipt {revision, canonical_digest, asset_ids}: success
  returns cleared asset list without state mutation; unknown licence typed
  RightsViolation with snapshot unchanged.
- **Garment family (round28/29):** CharacterDocument.garments map of
  CharacterGarmentAttachment (id, portable relative .glb, sha256, bytes);
  validated_garment_attachment ≤64MiB, GLB2.0 single embedded buffer/BIN, no
  external image URIs, non-empty skins, skinned triangle POSITION/JOINTS_0/
  WEIGHTS_0+indices; validate id,64-cap,identity no-change,unknown id error,
  key/id mismatch on read; verify bytes/digest; Set/ClearCharacterGarment
  atomic; digest/undo/redo/save/reopen/stale/replay; 2 tests. Limit:
  attachment only — no layer order/seams/grading/fit/cloth params/simulation/
  render/Player binding.
- **Retained round24–27 work:** editable_digest excludes revision,
  parent_revision,edit_log; persistent program undo/redo CAS/freshness;
  CharacterFacePose four presets→263 weights; rights ledger validation/publish/
  set-clear + typed export gate; groom validated receipt set/clear; Studio
  macro preview; Hair LOD1; H06 opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;
  v16 gates188/36/18.6; v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,
  .732ms,unwired. Release records only.

## Top remaining gates / latest priorities

1. **G0/G1/G2 candidate PASS all await owner signatures.** G2 is 4/4 candidate
   PASS, not signed. **G3 attempt in progress:** actual
   `gates/logs/G3-r33-foreplay-persona-dna-v28-lib-20261221T1651Z.log` exists
   (START16:52:02Z, `cargo test ... --lib dna_v28`), no result or receipt yet.
   No G3–G8 receipt, parity or legal clearance claim.
2. **Deeper capability work beyond the minimal-example G2 pass:** complete
   source/import plans; anatomy measurements/locks/regional sculpt/asymmetry/
   blend; look layers; groom editing; garment layer/seams/grading/fit/cloth
   simulation; animation retarget/face curves/playback; provenance notice/
   export policy/generic publish.
3. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
4. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
5. **Hair/face/coverage:** H06 opt-in; LOD1 compact Studio-only; no cards/
   physics/groom editor/broad styles/parity. Iris opt-in/procedural, no
   authored maps; tone/HF/eyelid geometry; universal runtime, full commands,
   rights ledger, broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Pre-round32 audit receipts are historical; the round32 G2 candidate PASS
  supersedes them. Round32 exposure also supersedes the 21-command exposure of
  round30.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round32).
- [body-controls.md](body-controls.md): program integration “not wired”, no
  Studio body tab, not persisted.
- [character-document-body-controls.md](character-document-body-controls.md)
  intro: no Player geometry/Studio body tab.
- [player-body-controls.md](player-body-controls.md) old limits: not
  synchronized, no Studio tab, private editor loader.
- [super-persona-adoption.md](super-persona-adoption.md): Editor/Player need
  portable groom playback; Player draws pinned authored groom.
- [research-plan.md](research-plan.md): “8/9 commands, ReplaceLook UI pending”;
  round11 exposed all9, round15 exposes13.
- Round-8 hair placement,675-overlap strap,round-13 105/121/old sclera claims
  superseded.

See [super-persona-gap-audit.md](super-persona-gap-audit.md) for the evidence register.
