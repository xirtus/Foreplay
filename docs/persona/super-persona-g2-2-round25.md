# G2-2 round 25: provenance/rights ledger command family

Status: **round-25 implementation + tests (not a gate re-audit)**. This adds a
real, persisted, revisioned provenance/rights family tied to the existing
`rights.rs` ledger and export gate. The round-23 audited receipt still records
G2-2 FAIL; see the remaining gaps at the end.

## Why this family

The round-24 gap list named "provenance/export" as one of the missing
`SuperPersonaCommand` families. The engine already has a real rights ledger and
redistributable-export gate (`super_persona::rights`: `RightsLedger`,
`RightsPolicy`, `RightsRecord`, `RightsPolicyError`,
`gate_redistributable_export`), but only a program helper taking a caller
supplied ledger. Round 25 binds that ledger to the `CharacterDocument` and the
revision ledger so the export precondition reads the current authored state.

## Ledger validation (`RightsLedger::validate`)

New error type `RightsLedgerError` (also exported from `super_persona`):

- `InvalidAssetId(String)` — an asset id is empty/whitespace, longer than 512
  bytes, or contains a control character.
- `KeyMismatch { key, asset_id }` — the ledger's map key differs from the
  record's `asset_id` (only reachable from hand-edited/deserialised JSON).

`RightsLedger::validate(&self) -> Result<(), RightsLedgerError>` checks those
two rules. Licence contents are deliberately **not** rejected at store time: a
missing, empty or unknown licence id is a valid stored record that the existing
gate refuses with `RightsPolicyError::UnknownLicense`; a
`UserProjectOnly`/`Unknown` redistribution class is likewise stored and refused
with `RightsPolicyError::NotRedistributable`.

## CharacterDocument field and API

`CharacterDocument` gains:

```rust
#[serde(default, skip_serializing_if = "Option::is_none")]
rights_ledger: Option<RightsLedger>,
```

Existing documents without the field reopen as `None`; `Some(empty ledger)` is
an explicitly attached (empty) ledger and is distinct from absence. New items:

- `CharacterDocument::rights_ledger(&self) -> Option<&RightsLedger>`.
- `CharacterDocument::with_revised_rights_ledger(Option<RightsLedger>) -> Result<Self, CharacterDocumentError>`
  — in-memory helper; validates with `RightsLedger::validate`, identity for an
  identical ledger (including `None`), otherwise document revision +1 and
  preserves all other fields.
- `CharacterDocument::publish_rights_ledger(path: &Path, expected_revision: u64, Option<RightsLedger>) -> Result<Self, CharacterDocumentError>`
  — file publication with the same lock / conflict / source-receipt / prior
  revision file behavior as the other `publish_*` methods. `None` clears;
  identical is idempotent; a malformed ledger fails with
  `CharacterDocumentError::Rights` before writing.
- `CharacterDocumentError::Rights(#[from] RightsLedgerError)`.
- `validate_in_memory` validates the ledger, so `read`/`open` and pinned
  revision reads reject a key/record mismatch or malformed asset id.
- `copy_history_to`, relocation, scene reference resolution and
  `read_scene_source` carry each revision's own ledger (tested).

## Program commands and export precondition

New `SuperPersonaCommand` variants (both require an attached
`CharacterDocument`; missing document is a `Validation` error with no state or
ledger change):

- `SetCharacterRightsLedger { ledger: RightsLedger }` — replaces the embedded
  document's ledger through `with_revised_rights_ledger`. A malformed ledger is
  rejected atomically as `Validation`; other document fields are untouched.
- `ClearCharacterRightsLedger` — clears the embedded document's ledger.

A real change reports `changed_components: ["character"]` and advances the
document's own revision; an identical set/clear is an accepted program revision
with no changed components and no document revision bump. Request-id replay,
stale expected-revision rejection, file freshness, editable digest and
program undo/redo (document snapshots) all cover the field. Failed validation
leaves snapshot, revision, history and file bytes unchanged and does not
consume the request id.

New export precondition:

```rust
SuperPersonaProgram::gate_character_redistributable_export(&self, policy: &RightsPolicy)
    -> Result<RedistributableExport, SuperPersonaError>
```

It reads `character_document.rights_ledger()` and calls the existing
`RightsPolicy::gate_redistributable_export`. An unknown/missing licence becomes
`SuperPersonaError::RightsViolation` (via the existing `From<RightsPolicyError>`);
a missing document or missing ledger is also a typed `RightsViolation` refusal
(never "cleared"). It is pure: it mutates nothing. The existing
`SuperPersonaProgram::gate_redistributable_export(policy, ledger)` helper is
unchanged.

## Tests

New file `crates/super-persona/tests/character_document_rights.rs` (2 tests):

1. `rights_ledger_round_trips_file_history_gate_and_validation` — optional
   field omission, publish/idempotent publish, JSON shape, gate pass for a known
   redistributable record, malformed ledger rejected before writes (both file
   and in-memory), unknown licence stored but gate-refused with
   `UnknownLicense`, `UserProjectOnly` stored but gate-refused with
   `NotRedistributable`, scene pins per revision, history copy, `None` clear and
   field omission, and key/record mismatch rejected on read.
2. `program_rights_commands_undo_redo_roundtrip_and_export_gate` — gate refusal
   without document and without ledger; required attached document;
   set/clear commands; request-id replay; stale rejection; unknown licence
   stored then gate refused; malformed ledger atomic rejection (revision,
   history, snapshot and pending request id intact); digest changes; undo/redo
   walking good → unknown → cleared with the gate following state; save/reopen
   with persisted JSON (`license_id`, `redistribution`, document revision) and a
   redo across the reload boundary.

Full verification: `CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -p super-persona`
→ **83 passed, 0 failed, 1 ignored** (the pre-existing fixture-gated Humanoit
handoff test). New tests are 2/2; the whole suite was rerun.

## What remains for G2-2

- Still missing typed command families for groom, garments, animation and a
  broader provenance/export policy (rights notices/consent export bundle,
  publish revision, source-rights extraction on import). The ledger is
  document-scoped, validates only structural integrity, and stores consent /
  notice identifiers without validating their meaning or issuer.
- The export gate is an explicit program precondition; it is not automatically
  invoked by `save`, a CLI export command, or every exporter yet.
- The two new commands are not exposed by the CLI/harness command tables (the
  existing 13 remain that surface). No UI surface changed.
- No fresh G2 audit receipt: the round-23 receipt still records G2-2 FAIL and
  should be re-run after the remaining families land.
