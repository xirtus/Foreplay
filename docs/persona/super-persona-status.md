# Super Persona status

**Snapshot:** 2026-12-21 **10:30 CST**, round-32 status refresh (after the
round-31 animation/G2-3 follow-up and the round-32 exposure of all 25 commands).
[super-persona.md](super-persona.md) is the target specification;
[super-persona-gap-audit.md](super-persona-gap-audit.md) is the gap register.
Counts are reported evidence; this docs-only refresh did not re-run suites.
Gate receipts were not modified. “Verified” is component evidence, not a
signed gate.

## Bottom line

**G0 and G1 remain candidate PASS, unsigned. The latest G2 receipt is still
round 30’s FAIL at 2/4: G2-1 PASS, G2-4 PASS, G2-2 FAIL but moved further,
G2-3 FAIL partial unchanged; no G3 attempt. Round 31 added code but no new G2
receipt.**

**Round 31 takes core to 25 `SuperPersonaCommand` variants.** In addition to
the audited 21, source now adds **animation** (`SetCharacterAnimationClip` /
`ClearCharacterAnimationClip`) and the two G2-3 owners
(`SetIdentitySculpt`, `BeginProviderJobSubmission`). A new
`program.export_character_document(policy)` method supplies the actual export
operation for RightsViolation. These address the named round-30 gaps in code;
they have **not been re-audited**.

**Round-32 exposure landed after the round-31 follow-up (source 10:28–10:29):**
**CLI 28 `program-*` subcommands, harness 30 tools, Studio 25/25** all cover
the 25 commands. The export operation is method-only — no CLI/harness/Studio
reference at this snapshot. No post-exposure test count has been recorded yet.

**Round 30’s receipt specifics:** snapshot `607b762b…` (4,057 files / 0
missing / 722,257,928 B at 15:55:59Z), attempted 15:42:54Z, recorded 15:57:00Z;
HEAD `d73c360` plus uncommitted round-30 exposure, worktree not frozen; no
signed:false candidate pass; audit refresh wrote 3 files, `--check` exit0; no
source changes by audit. **No full super-persona all-targets run round 30.**
No G3–G8 receipt; no signed gate, parity, or release-clearance claim.

## Evidence and test counts (reported round 32)

| Check | Result | Scope |
| --- | ---: | --- |
| round-31 focused `super-persona` | **55 passed, 0 failed** | 13 binaries |
| round-31 Studio `--lib super_persona` | **39 passed** | round-31 follow-up |
| round-31 harness `--lib super_persona` | **17 passed** | round-31 follow-up |
| round-32 harness `--lib super_persona` | **20 passed** | round-32 verification |
| round-32 CLI `program_cli` | **9 passed** | round-32 verification |
| `cargo check` editor + harness | **exit 0** | round-31 follow-up |
| round-31 `g2_edit_probe` / rights / animation | **12 / 3 / 2 passed** | inside focused 55 |
| round-31 core command count | **25** | 21 + animation2 + identity/provider2 |
| round-30 focused audit | **50 passed, 0 failed** | 12 binaries |
| round-30 Studio / harness | **39 / 17 passed** | same numbers as round31 (unchanged) |
| round-30 Studio suites | session **18**, persona_studio **39/3 ignored**, persona **74/7 ignored** | last Studio run |
| exposure at this snapshot | **CLI28 / harness30 tools / Studio25/25** | round-32 exposure; all 25 commands; export method not exposed |
| garment recovery | **2 tests**, `--lib`1 | round-28 recovery |
| last full `super-persona --all-targets` | **83 passed, 0 failed, 1 ignored** | round-25; no full run since |
| `foreplay-harness` | **105 full / 20 `super_persona` / 30 tools** (1 ignored) | round-32 run |
| `foreplay-persona --lib` | **257 passed, 7 ignored** | last recorded |
| `foreplay-render --lib persona` | **35 passed** | last recorded |
| `foreplay-player` | **20 passed** | last recorded |

The round-31 focused count includes the new animation tests (2), enhanced
g2_edit_probe (12) and character_document_rights (3) across 13 binaries. The
one ignored super-persona test is the fixture-gated Humanoit handoff. No full
all-targets run round 31/32. G0 snapshot counts remain persona all-targets
274/0/7 (library252/7), super62/1, assets86, licence-boundary1, Python
rights18.

## Gate state

### G0/G1 — candidate PASS, both unsigned

- **G0:** [G0-baseline-receipt.md](gates/G0-baseline-receipt.md) / [JSON](gates/G0-baseline-receipt.json):
  candidate PASS on `17eeb21f…`; `signed:false`, owner signature required,
  tree not frozen.
- **G1:** [G1-import-receipt.md](gates/G1-import-receipt.md) / [JSON](gates/G1-import-receipt.json):
  candidate PASS on `803d2ed1…`; all four bullets; `signed:false`, tree not
  frozen. Limits: thin second fixtures/no general-format, only freckle density
  active, `source_assets`/`canonical_units` absent.

### G2 — FAIL 2/4 (latest: round-30 re-audit; round 31 code not audited)

[G2-edit-receipt.md](gates/G2-edit-receipt.md) / [JSON](gates/G2-edit-receipt.json):
round 30, snapshot `607b762b…`; G2-1 PASS (cross-surface CAS/lock; probe10),
G2-4 PASS (EditorCommand placement; Studio39). **G2-2 FAIL but moved further:**
21 variants; PASS exposure all21 (26/24/21), save/reopen focused50, editable
digest undo, redo chain, preview no-leak; FAIL animation (now superseded in
code), partial source/anatomy/look/groom/garment/provenance. **G2-3 FAIL partial
unchanged:** UnresolvedRefs and UnsupportedCapability command-level;
DeterminismMismatch command-level via forged groom source pin; RightsViolation
state-backed export gate; TopologyMismatch and JobNotApproved helper-only.
No signed:false candidate pass; no G3 attempt.

## Verified now (round-31 delta; component, not re-audited)

- **Animation clip family (2 commands, 2 tests):**
  [super-persona-g2-2-round31.md](super-persona-g2-2-round31.md). Optional
  `CharacterDocument.animations: BTreeMap<String, CharacterAnimationClip>`
  keyed by exact glTF animation name; receipt pins clip_name, source_sha256/
  source_bytes, clip_sha256 (compact JSON of animation object), channels and
  samplers. `validated_animation_clip` re-reads the source GLB, verifies exact
  bytes/hash, requires exactly one named animation, checks channel/sampler/
  accessor structure and interpolation; `verify_animation_clip` re-derives;
  `with_revised_animation_clip`/remove and Set/ClearCharacterAnimationClip
  require attached document; invalid/source-forged atomic reject; unknown clear
  error; identity no-change; 64-clip cap; digest/undo/redo/stale/replay/save-
  reopen covered. **Limit:** validated reference only — no retarget map,
  face curves, keyframe evaluation/playback or clip editing; source change
  invalidates receipts.
- **G2-3 owners (2 commands + export method, round31 component):**
  `SetIdentitySculpt { sculpt }` owns TopologyMismatch through
  validate_identity_sculpt_topology; test rejects mismatched sculpt triangles
  atomically then succeeds with the same request id and undo. New
  `identity_sculpt` state is in project/session editable state.
  `BeginProviderJobSubmission { ledger, job_id, exact_request }` owns
  JobNotApproved through require_provider_job_approved + begin_submission;
  Draft rejection is atomic, approved → Submitting state, undo; new
  `provider_job_ledger` state is in session undo. **RightsViolation now has
  an actual export operation:** `SuperPersonaProgram::export_character_document
  (policy) -> SuperPersonaExportReceipt { revision, canonical_digest, asset_ids }`;
  success returns cleared asset list without state mutation, unknown licence
  returns typed RightsViolation with snapshot unchanged.
  G2 receipt not updated yet; prior round30 receipt remains.
- **Round-32 exposure (source 10:28–10:29):** CLI **28 `program-*`**, harness
  **30 tools**, Studio **25/25** now cover all25 commands. Newly exposed:
  animation clip set/clear, identity sculpt, provider-job submission (4).
  `export_character_document` remains a method — no transport reference found.
  Post-exposure verification: harness super_persona20, full harness105 passed/
  1 ignored, CLI program_cli9 passed. Round30 exposure had remained 24/26/21
  for the audited21.
- **Round28/29 garment family (audited round30):** attachment receipts only;
  GLB2.0 single buffer/skins/skinned triangle, <=64MiB, 64-cap, validated
  bytes/sha; Set/ClearCharacterGarment; 2 tests. No layer/seams/grading/fit/
  cloth params/simulation/render/Player binding.
- **Round24/25/26/27 retained:** editable_digest excludes revision,
  parent_revision,edit_log; persistent program undo/redo CAS/freshness;
  CharacterFacePose four presets→263 weights; rights ledger validation/
  publish/set-clear; groom validated receipt set/clear; Studio macro preview
  and Hair LOD1; H06 opt-in.
- **Carried:** cloth round22 best35/121 fail/35flips; strain-only33; area-only
  no candidate; ANSUR refit median2.482,P904.270,statureP90.001 but A3 fails;
  v16 gates188/36/18.6; v18 iris opt-in; mhr_static69/69 rest parity9.537e-7m,
  .732ms, unwired. Release records only.

## Top remaining gates / latest priorities

1. **G0/G1 owner signatures.** **G2 latest receipt round30 FAIL2/4; round31
   code is not audited.** Re-audit after round31: animation family now exists;
   G2-3 now has TopologyMismatch and JobNotApproved owners plus the export
   operation. Still need full validation of the round31 behavior under an
   independent audit, deeper partial families (source/anatomy/look/groom/
   garment/provenance), export policy/notice/consent/generic publish. Then
   G3–G8.
2. **Round-32 exposure landed:** CLI28, harness30, Studio25/25 cover all25.
   Validate with recorded tests/re-audit (no post-exposure test count yet);
   export_character_document remains method-only — expose it if the API
   contract requires a transport.
3. **Cloth generality:** round22 best35/121 fail/35flips; no adopted solver;
   no true gait clip; structural solver/contact work; no self-collision/layers/
   CCD/runtime sim; top material bake/UV.
4. **MHR/ANSUR body:** macro CLI + Studio macro preview wired; rest-only/no
   pose correctives/no body-controls agreement; ANSUR A3 fails; need
   correctives, landmark operators/wider data.
5. **Hair look-dev / face / coverage:** H06 opt-in; LOD1 compact Studio-only;
   no cards/physics/groom editor/broad styles/parity. Iris opt-in/procedural,
   no authored maps; tone/HF/eyelid geometry; universal runtime, full commands,
   rights ledger, broad coverage.
6. **Release:** no G3–G8 receipt, no legal clearance.

## Stale claims still in other docs (not rewritten here)

- Round-30 audit text still says animation absent and G2-3 owners absent;
  round-31 code adds them pending re-audit.
- Round-30 status counts say 21 core; current source is 25. Round-32 exposure
  now covers all25 (CLI28/harness30/Studio25), superseding the earlier21-only
  surface counts.
- Studio doc old line “no cross-process file freshness/lock check” is stale;
  round22 G2-1 added lock/CAS (revalidated round30).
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
