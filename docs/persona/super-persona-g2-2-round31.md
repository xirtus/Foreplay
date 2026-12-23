# G2-2 round 31: validated animation-clip command family

Status: **round-31 core implementation + tests (not a gate re-audit)**. This
adds the last missing G2-2 command family listed by the round-30 audit:
animation. Scope is deliberately a validated attachment of a named animation
clip from the document's existing source GLB — not a clip editor or playback
engine.

## Data shape

`CharacterDocument` gains an optional map keyed by the exact glTF animation
name (omitted when empty; older documents open with an empty map):

```json
"animations": {
  "Walk": {
    "clip_name": "Walk",
    "source_sha256": "<source GLB sha256>",
    "source_bytes": 1234,
    "clip_sha256": "<sha256 of compact glTF animation JSON>",
    "channels": 1,
    "samplers": 1
  }
}
```

A `CharacterAnimationClip` (exported from `super_persona`) is an additive,
typed, serializable receipt:

- `clip_name` — the exact `animation.name` in the source GLB;
- `source_sha256`, `source_bytes` — the complete source GLB receipt. This pins
  the source bytes including the keyframe accessor data in the GLB;
- `clip_sha256` — SHA-256 of the compact JSON of the selected glTF `animation`
  object (name, channels, samplers). It pins the clip definition metadata
  (channel targets, sampler/accessor references, interpolation);
- `channels`, `samplers` — counts of the clip's glTF arrays.

`validate_in_memory` checks the receipt structure (non-empty/control-free clip
name, lowercase SHA-256 fields, non-zero source bytes/channels/samplers), that
map keys equal `clip_name`, and that its source binding matches the document's
source receipt. A document has at most **64** animation clip attachments
(`MAX_CHARACTER_ANIMATION_CLIPS`).

## Validation against the actual source GLB

`CharacterDocument::validated_animation_clip(document_file, clip_name) -> Result<CharacterAnimationClip, CharacterDocumentError>`:

1. validates the in-memory document;
2. resolves the source GLB under the document folder and reads it bounded by
   the document's recorded source byte count, checking the exact byte count
   and SHA-256 against the document's source receipt (`SourceChanged` on
   mismatch);
3. parses the GLB header and JSON chunk with the existing `glb_preamble` path;
4. requires `animations` and exactly one animation whose `name` equals
   `clip_name` (absent → `Animation` error; duplicate name → ambiguous error);
5. validates all channels: `sampler` index in range, a `target.node`, and
   `target.path` in `translation`/`rotation`/`scale`/`weights`;
6. validates all samplers: `input` and `output` accessor indices exist with
   `count > 0`, and any interpolation is `LINEAR`, `STEP` or `CUBICSPLINE`;
7. hashes the compact JSON of the animation object into `clip_sha256` and
   records channel/sampler counts.

It is pure: nothing is written and the document revision is unchanged.
`verify_animation_clip(document_file, &clip)` re-derives the receipt with the
same function and compares it exactly, so a changed source GLB or a forged
clip digest/channel count is rejected. The validation tests cover a missing
animation, duplicate name, out-of-range sampler and empty channels/samplers.

## CharacterDocument API

- `animation_clips(&self) -> &BTreeMap<String, CharacterAnimationClip>`
- `animation_clip(&self, clip_name: &str) -> Option<&CharacterAnimationClip>`
- `validated_animation_clip(document_file, clip_name) -> Result<CharacterAnimationClip, CharacterDocumentError>`
- `verify_animation_clip(document_file, &clip) -> Result<(), CharacterDocumentError>`
- `with_revised_animation_clip(CharacterAnimationClip) -> Result<Self, CharacterDocumentError>`
  — validates structure and source binding; an identical receipt is an
  unchanged snapshot, a change advances the document revision by one. No
  filesystem read here: build receipts with `validated_animation_clip`.
- `with_removed_animation_clip(clip_name) -> Result<Self, CharacterDocumentError>`
  — removes by name; a missing name is an error, not a silent no-op; success
  advances the document revision by one.

`CharacterDocumentError::Animation(String)` is added. Existing
`copy_history_to`/scene pin behavior carries the map like other document
fields; the source GLB is not modified.

## Program commands

- `SuperPersonaCommand::SetCharacterAnimationClip { clip: CharacterAnimationClip }`
- `SuperPersonaCommand::ClearCharacterAnimationClip { clip_name: String }`

Both require an attached `CharacterDocument`; an absent document is a
`Validation` error with no state/ledger change. Set calls
`with_revised_animation_clip`; clear calls `with_removed_animation_clip`.
A real change reports `changed_components: ["character"]` and advances the
document revision by one; an identical set/clear is an accepted program
revision with no changed components and no document bump. Malformed receipts
are atomic `Validation`; a foreign source pin is atomic typed
`DeterminismMismatch` (via the existing `SourceChanged` mapping); request ids
are not consumed by rejection and can be reused. Request-id replay,
expected-revision `StaleRevision`, program undo/redo (restoring document
revision + clip map), `editable_digest`, and save/open are covered because the
state lives in `character_document`. Saving the program persists the clip map
and source pin; reopening verifies via `verify_animation_clip`.

## Tests

`crates/super-persona/tests/character_document_animation.rs` (2 tests):

1. `validated_animation_clip_pins_source_and_clip_definition_and_roundtrips`
   — optional empty map and omission from JSON; Walk/Wave receipts differ by
   clip digest and carry source hash/size + counts; validation is pure;
   in-memory set/identity/add/remove; remove-unknown error; JSON roundtrip and
   validation; map-key mismatch rejected; unknown/duplicate/broken/empty
   animations rejected; structural and foreign-source receipt rejection; a
   changed source GLB fails `verify_animation_clip`/re-validation
   (`SourceChanged`).
2. `program_animation_commands_are_revisioned_atomic_and_survive_reopen` —
   missing-document error; attach; set Walk (changed_components `["character"]`,
   document revision +1, digest changes); request replay; stale rejection;
   foreign source pin → atomic `DeterminismMismatch`; malformed receipt →
   atomic `Validation` (request id reused for the next valid set); add Wave;
   clear unknown clip is a `Validation` error (not a no-op); clear Walk;
   undo/redo restores exact earlier document snapshots and digests; save at the
   cleared state, reopen, undo back to both clips, persisted JSON checks
   (`clip_name`, `clip_sha256`, `source_sha256`, sampler count, document
   revision), re-verify both clips after reopen.

Command used for the round-31 core run:
`CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -p super-persona`
(see the reported result below). The full all-target run is still the gate's
job.

## Limits / what remains

- This stores and validates a **reference** to existing source-GLB clip
  definition metadata: no clip retarget map, no face curves, no keyframe
  sampling/evaluation/playback, no authored animation edit, no new clip data
  is written into the GLB. `channels`/`samplers` counts and `clip_sha256` cover
  the glTF animation JSON; the keyframe values are covered transitively by
  `source_sha256` over the complete source GLB.
- A clip receipt is tied to the immutable source GLB: changing or re-exporting
  the source invalidates old receipts; a new document source needs revalidation.
- No CLI/harness/Studio exposure was added in this round (core-only commands).
- Still remaining beyond G2-2: CLI/harness/Studio coverage of the new
  animation commands; deeper partial families (source/anatomy/look/provenance,
  garment layer/fit/simulation, groom editing); broader export-policy and
  notice/consent flow; fresh independent G2 audit. No gate status is claimed
  by this document.
