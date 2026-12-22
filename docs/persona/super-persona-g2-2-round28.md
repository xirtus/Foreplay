# G2-2 round 28: validated garment attachment command family

Status: **implemented and tested in core; no fresh G2 audit yet.**

This adds the first real garment family to the Super Persona program. It is a validated attachment receipt for a self-contained skinned garment GLB sidecar — not a garment simulator or renderer integration.

## Data and validation

- `CharacterDocument.garments: BTreeMap<String, CharacterGarmentAttachment>` (optional; empty for older documents).
- Each attachment pins `garment_id`, a portable relative `.glb` path under the document folder, plus SHA-256 and byte count.
- `CharacterDocument::validated_garment_attachment(document_file, garment_id, garment_glb)` reads bounded bytes (64 MiB limit) and validates the GLB container: glTF 2.0, embedded single buffer/BIN, no external image URIs, non-empty skins, at least one skinned triangle primitive with POSITION/JOINTS_0/WEIGHTS_0 + indices.
- `with_revised_garment_attachment` / `with_removed_garment_attachment` validate structure, id and 64-attachment cap; an identical receipt is a no-change, a real change bumps document revision; removing an unknown id is an error rather than a silent no-op. A map key/garment_id mismatch is rejected on read.
- `verify_garment_attachment` re-checks the stored sidecar bytes and digest against the receipt.

## Program commands

- `SuperPersonaCommand::SetCharacterGarment { garment }`
- `SuperPersonaCommand::ClearCharacterGarment { garment_id }`

Both require an attached CharacterDocument; invalid receipts reject atomically (snapshot/revision/history/file unchanged) and request ids are not consumed. Undo/redo, editable digest, save/reopen, stale-retry and revision replay are tested. These bring core to **21 command variants** (previous 19 + 2).

## Verification (round 28 recovery)

- `cargo test --offline --locked -p super-persona --test character_document_garment` → **2 passed**.
- `cargo test --offline --locked -p super-persona --lib` → 1 passed.
- `cargo test --offline --locked -p super-persona --test program_cli` → 7 passed.
- No full all-targets suite run this round.

## Remaining limits

- **Animation command family is still absent**, so G2-2 is not claimed closed.
- The two garment commands are core-only; CLI/harness/Studio exposure has not yet been added.
- The receipt attaches/verifies a GLB sidecar; it does not yet skin, simulate, render or bind the garment into the Player preview.
- No new G2 re-audit has been recorded for this slice.

The work was left uncommitted when the delegated agent hit account quota; the parent session ran the tests, documented it and committed it.
