# G2-2 round 26: validated authored-groom command family

Status: **round-26 implementation + tests (not a gate re-audit)**. Round 25's
audit still records G2-2 FAIL with "groom, garments, animation still absent".
This adds the minimal honest groom family: attach or clear a fully validated
authored-groom receipt on the attached `CharacterDocument`, through the
revision ledger.

## What was already there and what was missing

- `CharacterDocument::create_with_authored_groom` could pin `.pgbind`/`.pgdraw`
  sidecars only while creating a new revision-0 document. `copy_history_to`,
  scene resolution, `read_scene_source_with_groom` and
  `verified_authored_groom` verified the recorded receipt when using it.
- There was no way to attach a groom to an existing document, no clear
  operation, and no program command for either. `GroomReceipt` was private, so
  a command could not carry a validated payload.

## Public validated receipt: `CharacterGroomReceipt`

`super_persona::CharacterGroomReceipt` (re-export of the internal
`character::groom::GroomReceipt`) is a `Serialize`/`Deserialize`, `Clone`,
`PartialEq` receipt with read-only getters:

- `binding_relative_path()`, `curves_relative_path()`
- `binding_sha256()`, `curves_sha256()`, `binding_bytes()`, `curves_bytes()`
- `source_sha256()`, `source_bytes()`

Its wire shape is the existing `authored_groom` object plus two additive
optional fields:

```json
"authored_groom": {
  "binding": { "relative_path": "Hair.pgbind", "sha256": "…", "bytes": 88 },
  "curves":  { "relative_path": "Hair.pgdraw", "sha256": "…", "bytes": 128 },
  "source_sha256": "…",
  "source_bytes": 204
}
```

`source_sha256`/`source_bytes` pin the source GLB the sidecars were validated
against. They are omitted when `None`; **legacy documents without them still
open** and skip the new source-binding check (as they skip source verification
until sidecars are read). New receipts created by `create_with_authored_groom`
or `validated_authored_groom` always carry them. Document schema stays
`foreplay.persona.character/1` (additive optional fields). `validate_in_memory`
now checks the source binding when present, so a receipt with a mismatched
source pin is rejected on read (`CharacterDocumentError::SourceChanged`).

## CharacterDocument API

- `authored_groom(&self) -> Option<&CharacterGroomReceipt>` — attached receipt
  getter (previously there was no public getter).
- `validated_authored_groom(&self, document_file: &Path, binding: &Path, curves: &Path) -> Result<CharacterGroomReceipt, CharacterDocumentError>`
  — verifies the actual bytes before anything is stored:
  - sidecars must resolve inside the document's folder and have `.pgbind` /
    `.pgdraw` extensions with portable relative paths (existing rules);
  - reads them bounded by `MAX_GROOM_BINDING_BYTES` / `MAX_GROOM_CURVE_BYTES`,
    records their SHA-256 and byte counts;
  - reads the source GLB, verifies its byte count and SHA-256 against this
    document's source receipt (`SourceChanged` on mismatch);
  - decodes the full pair with `AuthoredGroom::from_bytes`, which checks the
    PGDRAW01 header against the PGBIND01 digest, triangle/curve consistency and
    finite values (`CharacterDocumentError::Groom` on malformed sidecars).
  - pure: no files written, document revision unchanged. Limiting note: the
    `document_file` argument supplies the folder context; the method does not
    require that file's current content equal this snapshot.
- `with_revised_authored_groom(Option<CharacterGroomReceipt>) -> Result<Self, CharacterDocumentError>`
  — in-memory snapshot replacement (`None` clears). Re-validates the receipt
  structure and its source binding against this document, returns identity for
  the same receipt, otherwise document revision +1 and preserves every other
  field. It does not read files; a receipt is expected to have come from
  `validated_authored_groom` / `create_with_authored_groom`.
- Existing `verified_authored_groom` still verifies the exact receipt bytes
  against source when rendering.

The set method refuses an identical receipt as a no-change (same snapshot), so
it never creates a phantom revision. The real effect is verifiable: tests
decode the attached receipt with `verified_authored_groom` into an
`AuthoredGroom` with `curve_count() == 1`.

## Program commands

New `SuperPersonaCommand` variants:

- `SetCharacterAuthoredGroom { groom: CharacterGroomReceipt }`
- `ClearCharacterAuthoredGroom`

Both require an attached `CharacterDocument`; absent document returns
`SuperPersonaError::Validation("cannot set/clear character authored groom: no
character document is attached")` with no state or ledger change. The set
command calls `with_revised_authored_groom(Some(groom))`; clear passes `None`.
Consequences, tested:

- malformed receipt → `Validation`; source-pin mismatch → typed
  `DeterminismMismatch` (via the existing `SourceChanged` mapping), both
  atomic: snapshot, revision, history, digest and file bytes unchanged and the
  request id is not consumed;
- real change: `changed_components: ["character"]`, document revision +1;
  editable digest changes and returns to the earlier digest after undo;
- identical set/clear through a new request id is an accepted program revision
  with empty changed components and no document revision bump (same convention
  as other commands);
- request-id replay, expected-revision `StaleRevision`, program undo/redo of
  the document snapshot (receipt plus document revision), save/open and
  `editable_digest` all cover the field automatically because it lives inside
  `character_document`.

## Tests

`crates/super-persona/tests/character_document_groom.rs` (2 tests):

1. `validated_groom_receipt_pins_bytes_source_and_survives_serde` — getters pin
   binding/curve SHA-256 + sizes + source digest/size; validation does not
   mutate; in-memory set/idempotent/clear; decoded `AuthoredGroom` curve count;
   receipt and document JSON round-trip and validation; forged source pin
   rejected; malformed receipt rejected; one-byte curve tamper rejected when
   decoding the recorded receipt; sidecars outside the document folder
   rejected; changed source GLB rejected (`SourceChanged`).
2. `program_groom_commands_are_revisioned_validated_and_survive_undo_redo_reopen`
   — missing document error; attach; set groom (`changed_components
   ["character"]`, doc revision 1, digest changes, real decode); request replay;
   stale rejection; identical set no-change program revision; source-pin
   forged receipt atomic `DeterminismMismatch` with request id reusable; clear;
   undo/redo through the identical step, set and clear with exact digests;
   save/reopen, undo after reload and persisted JSON (`binding.relative_path`,
   `curves.relative_path`, `source_sha256`, document revision).

Full run: `CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -p super-persona`
→ see the round-26 result below.

## Limits / what remains

- The command updates the **embedded** `CharacterDocument` snapshot in the
  program project only. It does not publish a standalone `.persona.json`, does
  not copy sidecar files, and `copy_history_to` was not extended to per-revision
  groom set/clear (file creation still uses `create_with_authored_groom`). The
  sidecars must remain at the recorded relative paths under the document folder
  for decode/preview.
- No groom editing (guide/strand edits, widths, colour, group/LOD, collision,
  cards): this is attach/clear of an already authored whole-groom packet only.
- Neither new command is exposed in the CLI/harness command tables (the
  existing 13 remain that surface); no Studio UI changed.
- Garment and animation families, broader provenance/export policy, and a fresh
  G2 audit remain. Round-25 audit's "groom … absent" line is now superseded by
  this minimal family once re-audited.
