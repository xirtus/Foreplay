# G2-2 round 24: editable digest, program redo, face-pose preset family

Status: **round-24 implementation + tests (not a gate re-audit)**. This
advances three G2-2 gaps that the round-23 receipt listed as missing:

1. a content/equivalence digest that ignores revision bookkeeping;
2. a real program-level undo/redo stack that survives save/reopen;
3. a minimal, typed, persisted rig/pose command family that maps to real
   existing expression weights.

The round-23 audited receipt still records **G2-2 FAIL**; it was not rerun
here. G2-2 also still needs typed families for groom, garments, animation and
provenance/export, plus a re-audit. See the limits at the end.

## 1. Editable digest

APIs (same value):

- `SuperPersonaProgram::editable_digest(&self) -> Result<String, SuperPersonaError>`
- `SuperPersonaProject::editable_digest(&self) -> Result<String, SuperPersonaError>`

Contract, exactly:

- Take the project's compact JSON serialization (same field order as
  `to_json_pretty` uses via serde), remove exactly the three top-level members
  `revision`, `parent_revision` and `edit_log` (including
  `edit_log.base_revision` and `edit_log.commands`), and SHA-256 the remaining
  compact JSON. The result is 64 lowercase hex characters.
- **Excluded:** top-level `revision`, `parent_revision`, `edit_log`.
- **Covered (every other serialized field):** `schema`, `project_id`, `title`,
  `source`, `inspection`, `plan`, `look`, `look_import_report`,
  `character_document`, `body_controls`, `humanoit_macro`, `identity`,
  `face_dna`, `body_dna`, `warnings`.
- The embedded `character_document` is covered as the whole snapshot, including
  its own `revision`. Undo/redo restore that snapshot (revision included), so a
  restored editable state reproduces its earlier digest. A different document
  revision with otherwise equal fields is different editable content.
- `SuperPersonaProject::canonical_digest()` is unchanged: it still hashes all
  serialized fields, so it continues to change when the ledger advances. The
  two digests answer different questions: canonical whole-file identity versus
  editable-content equivalence.

Tests in `crates/super-persona/tests/program_editable_digest_redo.rs`:

- `editable_digest_covers_content_and_excludes_revision_bookkeeping`
  independently serializes the project, removes exactly those three keys, hashes
  the result and compares; mutates the three excluded fields on a snapshot
  clone and confirms only the canonical digest changes; mutates covered fields
  (`title`, `project_id`, `source.package_name`, `warnings`, `body_controls`)
  and confirms the editable digest changes; returns editable content to its
  original value after four revisions and confirms the base digest returns while
  canonical differs; checks save/reopen stability.
- `undo_then_redo_walks_the_stack_restores_content_and_survives_reopen` checks
  digests across the whole undo/redo walk (below).

## 2. Program undo/redo stacks

New/changed API on `SuperPersonaProgram`:

| API | Contract |
| --- | --- |
| `undo(&mut self, expected_revision: u64) -> Result<CommitReceipt, SuperPersonaError>` | Pops the previous editable-state snapshot, writes it as the next monotonic revision with `SuperPersonaChange::Undo { undone_revision: previous_revision }`, and pushes the state it left onto the redo stack. Empty stack → `NothingToUndo { revision }` with no mutation. Existing CAS (`StaleRevision`) and on-disk file-freshness checks still run first. |
| `redo(&mut self, expected_revision: u64) -> Result<CommitReceipt, SuperPersonaError>` | Pops the most recently undone snapshot, writes it as the next monotonic revision with `SuperPersonaChange::Redo { redone_revision: previous_revision }`, and pushes the state it left onto the undo stack. Empty stack → `NothingToRedo { revision }` with no mutation. Same CAS/freshness checks. |
| `can_undo(&self) -> bool`, `can_redo(&self) -> bool` | Whether the corresponding stack has a snapshot. |

Semantics:

- Every accepted `apply` pushes the pre-command state onto the undo stack and
  clears the redo branch. Undo pushes the state it leaves onto the redo stack,
  so repeated `undo` walks backwards one edit at a time instead of toggling.
  Redo walks forwards through those undone states. A new command after an undo
  discards the redo branch.
- Each undo and redo is a new revision, never a rewrite: revisions stay
  monotonic, `parent_revision` points to the previous revision, the old ledger
  entries remain, and `CommitReceipt` is a fresh receipt with the next revision
  and actor `"undo"` or `"redo"`. It does not replay the old receipt. Content
  and the editable digest equal the state being restored; `changed_components`
  matches the transition, e.g. `["title"]` or `["body_controls"]`.
- Undo/redo carry the whole `SuperPersonaEditableState` slice (title, look,
  CharacterDocument, body controls, Humanoit macro), same as before.
- The stacks are rebuilt from the append-only edit log by
  `SuperPersonaProgram::from_project`/`open`; no side-car file or schema field
  was added. The reconstruction replays records in order: a command pushes
  `record.before` and clears redo; an `Undo` record pops undo and pushes
  `record.before` onto redo; a `Redo` record pops redo and pushes
  `record.before` onto undo. Saved undo/redo chains therefore keep working after
  reopen (tested at the bottom, the top, and after a branch).
- `SuperPersonaError::NothingToRedo { revision: u64 }` is added.
  `SuperPersonaChange::Redo { redone_revision: u64 }` is added. Existing
  `Undo { undone_revision }` records, request-id idempotency for commands, and
  CAS/freshness behavior are unchanged.

Tests in `crates/super-persona/tests/program_editable_digest_redo.rs`:

- `undo_then_redo_walks_the_stack_restores_content_and_survives_reopen`: three
  compound edits, three undos to the initial state (digests at each step match
  earlier digests), save/reopen at the bottom, three redos back to the latest
  digest, wrong-expected-revision rejection leaves state untouched, a branch
  command clears redo, and another save/reopen keeps undo/redo working.
- `redo_keeps_revision_cas_and_file_freshness`: two opens of one file; one
  redoes and saves, the other's redo is rejected with `StaleRevision { expected,
  actual }` and no mutation; a fresh open at the new revision rejects wrong
  expected revisions for both undo and redo.

Deliberate behavior change: a second `undo` at the new head used to restore the
state before that undo (an alternating toggle). It now continues to the next
older state, or returns `NothingToUndo` when empty. The round-21/22/23 probe in
`crates/super-persona/tests/g2_edit_probe.rs` was updated to assert the new
digest + redo behavior. Editor `SuperPersonaSession` has its own separate
undo/redo stacks and was not changed.

## 3. Minimal rig/pose family: typed face-pose presets

New public type (exported from `super_persona`):

```rust
pub enum CharacterFacePose { Neutral, Blink, Smile, JawOpen }
```

- Serde uses snake_case (`"neutral"`, `"blink"`, `"smile"`, `"jaw_open"`); an
  unknown token fails document deserialization. `ALL`, `to_persona()`,
  `label()` and `weights()` are provided.
- `weights(self) -> [f32; RAW_EXPRESSION_COUNT]` delegates to the existing
  `foreplay_persona::face_library::PersonaFacePose::weights()` (263 raw
  expression entries, the input layout of the existing legacy rig evaluator).
  This is the real effect: the stored token maps to the same weights the
  existing rig consumes. The tests compare all four presets against
  `PersonaFacePose::weights()` and check Smile is non-neutral.

`CharacterDocument` carries an optional `face_pose: CharacterFacePose` field
(`#[serde(default, skip_serializing_if = "Option::is_none")]`; legacy documents
open as `None`). New APIs:

- `face_pose(&self) -> Option<CharacterFacePose>`
- `face_pose_weights(&self) -> Option<[f32; RAW_EXPRESSION_COUNT]>`
- `with_revised_face_pose(Option<CharacterFacePose>) -> Result<Self, CharacterDocumentError>`
  (identity for the same preset, revision +1 for a change; `None` clears)
- `publish_face_pose(path, expected_revision, Option<CharacterFacePose>) -> Result<Self, CharacterDocumentError>`
  (same lock/stale/source-verify/atomic prior-revision behavior as the other
  `publish_*` methods). `None` clears and is idempotent; copies and scene pins
  carry each revision's own preset.

New program commands (require an attached CharacterDocument; otherwise
`Validation` without mutation):

- `SuperPersonaCommand::SetCharacterFacePose { pose: CharacterFacePose }`
- `SuperPersonaCommand::ClearCharacterFacePose`

They update only the embedded document's `face_pose` (and its own revision when
the preset changes); controls, body controls and the Humanoit macro are left
untouched. A real change reports `changed_components: ["character"]`; an
idempotent set/clear is an accepted program revision with no changed components
and no document revision bump. The program's existing undo/redo, editable
digest, idempotency, stale-revision rejection and save/open all cover the field
because it lives inside `character_document`.

Tests in `crates/super-persona/tests/character_document_face_pose.rs`:

- `face_pose_presets_have_real_weights_and_file_roundtrip`: all four presets map
  to the existing weights; optional field omission; publish/idempotent
  publish; JSON token; in-memory revision helper; pinned scene revisions and
  history copy after relocation; clear to `None`; unknown token rejected.
- `program_face_pose_commands_roundtrip_undo_redo_and_stay_revisioned`:
  requirement of an attached document; set/clear commands; digest changes;
  request-id replay; stale rejection; undo/redo of the document snapshot
  (including the document's own revision); save/reopen and persisted JSON;
  body controls untouched by the pose command.

Limits of this family: it is a **named face-pose preset**, not a full skeletal
pose, and it does not perform skinned-geometry evaluation or claim Player
parity. No CLI subcommand or harness MCP tool was added for the two new
commands (the existing 13 commands remain the CLI/harness surface). No full
pose/transform matrix (bone-local transforms) was added.

## Verification and remaining gaps

Command: `CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -p super-persona`
→ **81 passed, 0 failed, 1 ignored** (the pre-existing fixture-gated Humanoit
handoff test). New tests: 3 in `program_editable_digest_redo` and 2 in
`character_document_face_pose`; the whole crate suite was rerun after these
changes.

What advances: editable digest exists and is tested against an independent
recomputation of the contract; undo/redo is a real persistent stack with CAS;
one minimal missing family (typed face-pose preset) is a real persisted
command path with real weight output.

What remains for G2-2 (and G2): missing groom/garment/animation/provenance/
export command families, command coverage in CLI/harness for the new commands,
and a fresh independent G2 audit receipt. No gate status is claimed by this
round-24 document.
