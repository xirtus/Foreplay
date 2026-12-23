# CharacterDocument body-control state (round 6)

Status: **implemented data contract + program publish path**, 2026-12-20.
`CharacterDocument` can carry one optional, validated `BodyControlState` (schema
`foreplay.persona.body-controls/1`, 128 controls). This moves the evaluated
Super Persona body state onto the real CharacterDocument path. It does **not**
implement Player skinned geometry, a Studio body tab, or a new evaluation path:
the document stores the same sparse state that `foreplay-persona::body_controls`
already validates and evaluates.

## Wire shape

`foreplay.persona.character/1` gains one optional top-level field:

```json
{
  "schema": "foreplay.persona.character/1",
  "revision": 1,
  "source": { "...": "unchanged source receipt" },
  "controls": { "face/blink_both": 0.25 },
  "body_controls": {
    "schema": "foreplay.persona.body-controls/1",
    "symmetry": "linked",
    "values": { "proportions.height": 7.5 }
  }
}
```

- `body_controls` is absent when no body state is attached. Missing-field serde
  default is `None`, so documents written before this field existed reopen
  unchanged as `None`; the field is skipped when `None`.
- `Some(BodyControlState::new())` is an explicitly attached, all-neutral state
  and is distinct from `None` (absence).
- `controls` (the string-keyed rig/face control map) and `body_controls` are
  independent slots. Publishing one never overwrites the other.
- The state is the complete serialized `BodyControlState`; overwrites are
  whole-snapshot replacements, matching `SetBodyControls` in the program. A
  sparse `values` map means every unlisted control uses its registry default.

## Public API

All on `super_persona::CharacterDocument`:

| API | Contract |
| --- | --- |
| `body_controls(&self) -> Option<&BodyControlState>` | Getter for the attached snapshot. |
| `publish_body_controls(path: &Path, expected_revision: u64, body_controls: BodyControlState) -> Result<Self, CharacterDocumentError>` | Filesystem publication. Takes the folder publication lock, reads the current document (which validates it), returns `Conflict { expected, current }` on a stale expected revision, validates the state with `BodyControlState::validate()`, re-verifies the source GLB receipt, then advances the document revision by one and atomically writes it. The prior revision document (including its own body state) is written to the existing `.{name}.revision-{n}.persona.json` file when absent. Identical state is idempotent (same revision, no write). Invalid state and a changed source GLB fail before any write. |
| `with_revised_body_controls(&self, body_controls: BodyControlState) -> Result<Self, CharacterDocumentError>` | In-memory mirror of `with_revised_controls`: validates the document and state, returns an unchanged snapshot for identical state, otherwise bumps `revision` by one and replaces the state. It writes no files and does not re-read the GLB. |
| `validate_in_memory(&self)` | Now also calls `BodyControlState::validate()` when the field is present. `CharacterDocument::read`/`open` call this (and the state's own custom deserializer validates range, finiteness, schema, unknown fields/names and linked symmetry). |
| `CharacterDocumentError::BodyControls(BodyControlError)` | New error variant (`#[from]`); invalid body state from the state API surfaces here (disk JSON deserialization failures surface as the existing `Json` error). |

`publish_controls`, `with_revised_controls`, `create*`, `open` and
`copy_history_to` signatures are unchanged. Existing draft/copy/scene behavior
is preserved because `body_controls` is a plain serde field on the same
snapshot:

- **Revision history.** Publishing controls or body controls writes the prior
  revision file with whatever body state that revision had. Pinning an older
  scene revision returns that revision's own body state.
- **Copy/relocation.** `copy_history_to` copies every revision unchanged
  (including `body_controls`); relocate the exported folder and `open` /
  `resolve_scene_reference` still verify the source receipt and return the
  expected body state. `read_scene_source` / `read_scene_source_with_groom`
  return the document with its body state intact.
- **Validation on read.** Out-of-range, non-finite, wrong-schema,
  unknown-field/name and asymmetric-`Linked` body states fail JSON
  deserialization, for both the current document and pinned revision files,
  without rewriting files.

## Program publish path (round 7)

`SuperPersonaProgram` keeps a project-level `body_controls` snapshot and an
attached `CharacterDocument` snapshot. The explicit revisioned bridge is:

- `SuperPersonaCommand::PublishBodyControlsToCharacterDocument` — a unit variant.
- `SuperPersonaProgram::publish_body_controls_to_character_document(&mut self, expected_revision: u64, actor: &str, request_id: Option<&str>) -> Result<CommitReceipt, SuperPersonaError>`
  — equivalent to `apply(expected_revision, SuperPersonaCommand::PublishBodyControlsToCharacterDocument, actor, request_id)`.

Semantics:

- Requires an attached `CharacterDocument`; otherwise
  `SuperPersonaError::Validation("cannot publish body controls: no character document is attached")`,
  with no state or ledger change.
- Requires a program-level `body_controls: Some(state)`; otherwise
  `SuperPersonaError::Validation("cannot publish body controls: no body controls are attached")`.
  `None` never clears the document's body state; there is no program command
  that clears `CharacterDocument.body_controls`.
- On success the command computes
  `document.with_revised_body_controls(program.body_controls.clone())` and stores
  the result in the embedded document. The program-level `body_controls` field
  is unchanged. Validation is the `BodyControlState::validate` path inside
  `with_revised_body_controls`.
- The program revision increments by one for every accepted command. The
  embedded document's own revision increments by one only when its body-control
  content actually changed. An identical republish through a *new* request id
  is accepted: the program revision advances, the document revision does not,
  and `changed_components`/`invalidated_derived` are empty. A changed publish
  reports `["character"]` in both.
- Expected-revision conflicts return `SuperPersonaError::StaleRevision`.
  Reusing a request id with the same command returns the original receipt
  without adding revisions; reusing it for a different command is an
  idempotency conflict. Both rejected validation paths leave the request id
  unconsumed.
- Undo creates a new program revision whose state is the previous record's
  `before`, restoring the previous embedded document including its own revision
  and previous body controls (or `None`). The program-level `body_controls`
  stays attached because the publish command did not change it.
- The edit log and project JSON store the whole attached document, so
  `save`/`open` round-trips the published body state, and idempotent replay and
  undo still work after reload.
- The command updates the project's embedded document snapshot only (no
  filesystem access, no GLB re-read). Writing that snapshot to a
  `.persona.json` file remains `CharacterDocument::publish_body_controls` or a
  history/scene export path.

## Tests

`crates/super-persona/tests/character_document.rs` adds three integration tests
(9 total in that test binary):

1. `body_controls_publish_revisions_history_copy_scene_pins_and_relocation` —
   absent field omission and legacy reopen, first publish, idempotent republish,
   independent/asymmetric state, stale-revision `Conflict` with unchanged bytes,
   scene pins 0/1/2 with their own body state, `read_scene_source`, history
   export, folder relocation, and removal of the field to simulate a legacy
   document.
2. `body_control_publication_preserves_controls_and_in_memory_revisions_match` —
   `with_revised_body_controls` revisions/identity, no file writes for the
   in-memory path, and `publish_controls` keeping the body state (and vice
   versa).
3. `invalid_body_control_state_is_rejected_on_read_without_rewriting_files` —
   out-of-range value, asymmetric linked state, unknown field, unknown control
   name, plus a corrupted pinned revision being rejected by scene resolution
   while the latest revision still opens.

`crates/super-persona/tests/program_document_body_controls.rs` adds three
integration tests for the round-7 publish path:

1. `publishing_requires_an_attached_document_and_body_controls` — both
   validation errors are atomic, keep revision/history unchanged, and leave the
   request id available for a later valid retry.
2. `publish_copies_program_body_controls_into_the_attached_document` — copies
   the snapshot into the embedded document, keeps the program-level state and
   the document's string-keyed controls, bumps only the document revision when
   content changes, replays by request id, rejects stale revisions, and shows
   a content-identical republish advancing only the program revision.
3. `published_body_controls_round_trip_save_reload_and_undo` — saved JSON
   includes both snapshots, reopen equals the saved snapshot, replay and undo
   work after reload, undo restores the previous document revision/body state
   while keeping the program-level body state, and a subsequent publish works
   again (including an independent/asymmetric state).

Command used for the final evidence run:

```sh
cargo test --locked -q -p super-persona
```

## Limits

- The document carries `BodyControlState` only. No Player skinned geometry,
  morph evaluation, Studio controls, or new measured-response claim is added
  here. The evaluated preview remains
  `foreplay-persona::body_controls::evaluate_body_controls` (Editor preview
  path), not a document API.
- `SuperPersonaProgram` still stores its separate project-level
  `body_controls` field. Synchronization into an attached
  `CharacterDocument` is explicit (`PublishBodyControlsToCharacterDocument`);
  `SetBodyControls` does not automatically publish into the document and there
  is no automatic reverse sync from document edits into the program-level
  field. `AttachCharacterDocument` preserves whatever body state the document
  already carries.
- Older readers that use `deny_unknown_fields` will not understand documents
  that contain the new field; there is no schema bump or migration tool
  because `foreplay.persona.character/1` is additive and the field is optional.
- `publish_body_controls` accepts no `Option`: it attaches a state and cannot
  clear the field. The program publish command also cannot clear a document's
  body state (and rejects a missing program-level snapshot); clearing would
  need a follow-up API if required.
- The `body_controls` value is not automatically converted to absolute
  measurements; use `BodyControlState::{to_measurements, from_measurements}`
  (see [body-controls.md](body-controls.md)).
