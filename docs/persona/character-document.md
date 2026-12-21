# Portable Persona character document

The editable character document records one immutable, self-contained GLB, the source's origin and label, and a revisioned snapshot of committed controls. The asset path is relative to the document, with a byte count and SHA-256 receipt. Move the containing folder to relocate the document and its asset together. The original GLB supplies its mesh, pose, morph targets, materials, and outfit.

## Open and publish

Put the source GLB in the document folder or one of its subfolders. Use the character's actual export so its proportions and appearance carry into the author's preview.

```sh
cargo run -p super-persona -- create-character "./Cast/Hero.persona.json" "./Cast/Assets/Hero.glb" humanoit "Hero rigged export"
cargo run -p super-persona -- show-character "./Cast/Hero.persona.json"
cargo run -p super-persona -- publish-controls "./Cast/Hero.persona.json" 0 '{"face/blink_both":0.25,"body/waist":-0.4}'
```

Publishing takes the complete override map and expected revision. Use names and bounds from the source preview's control list. The file API validates names and finite numbers. The rig adapter supplies asset-specific bounds and determines which controls have a visible effect. An identical publish keeps the same revision. A conflicting publish returns the current revision so the client can inspect and reapply its change. Open verifies the GLB receipt before returning. An edited or re-exported GLB needs a new source document. To revise the document, tools write and sync a sibling temporary file, then publish it under the document name while holding the folder's write lock.

The shared data shape is `foreplay.persona.character/1`. Both Foreplay Editor and Player resolve a published character by revision and layer saved scene overrides over its controls. **Scene files → Export scene with characters** copies published documents with their provenance, source GLB and revision history. If two people share a character document, the export preserves that shared document and each person's pin. Raw imports enter the portable scene as new documents.

Persona and Polymour can use the same source receipt before validating a sculpt. The optional `authored_groom` field pins a relative scalp-binding file and curve file with their own digests and byte counts. Portable export copies both files. Persona Studio draws this groom when opening the published document. Player still uses the mesh attachments embedded in the GLB. [Authored Tina groom](metahuman-deepseek-adoption.md)

The optional `body_controls` field carries the validated sparse full-body state (`foreplay.persona.body-controls/1`, 128 controls) in the same revisioned snapshot. `CharacterDocument::publish_body_controls` validates through `BodyControlState::validate`, checks the expected revision and source receipt, then atomically advances the revision and writes the prior revision file. Existing documents without the field reopen as `None`; history copy, relocation, and pinned scene revisions carry each revision's own body state. `SuperPersonaProgram::publish_body_controls_to_character_document` (command `PublishBodyControlsToCharacterDocument`) explicitly publishes the program-level `body_controls` snapshot into the attached document through the revision ledger. See [character-document-body-controls.md](character-document-body-controls.md).

The optional `face_pose` field carries a named `CharacterFacePose` preset (`neutral`, `blink`, `smile` or `jaw_open`) through `with_revised_face_pose` / `publish_face_pose` and the program commands `SetCharacterFacePose` / `ClearCharacterFacePose`. `CharacterDocument::face_pose_weights` maps the preset to the existing legacy-rig 263-entry raw-expression weights. See [super-persona-g2-2-round24.md](super-persona-g2-2-round24.md).

The optional `rights_ledger` field stores a validated per-asset `RightsLedger` (asset id, licence id, redistribution class, optional notice/consent ids) through `with_revised_rights_ledger` / `publish_rights_ledger` and the program commands `SetCharacterRightsLedger` / `ClearCharacterRightsLedger`. `SuperPersonaProgram::gate_character_redistributable_export` runs the existing rights gate over the attached document's ledger, refusing unknown licences and missing ledgers with `RightsViolation`. See [super-persona-g2-2-round25.md](super-persona-g2-2-round25.md).

The optional `authored_groom` receipt (`.pgbind`/`.pgdraw` relative paths, byte counts and SHA-256 digests, plus round-26 `source_sha256`/`source_bytes` pins) can be attached or cleared on an existing document snapshot: `validated_authored_groom(document_file, binding, curves)` verifies the exact sidecar bytes, folder scope, source GLB hash and decoded `AuthoredGroom`, then `with_revised_authored_groom(Option<...>)` bumps the document revision. The program commands `SetCharacterAuthoredGroom { groom }` / `ClearCharacterAuthoredGroom` carry the validated receipt through the revision ledger, undo/redo, digest, stale checks and save/reopen. Legacy documents without the source pins still open. See [super-persona-g2-2-round26.md](super-persona-g2-2-round26.md).

Editor and Player check both groom receipts when resolving a scene pin. Player passes the verified GLB bytes directly to its decoder. In a moved export of Tina with her authored MessyWavy groom, the scene resolvers rejected a missing binding and a same-size change to the curve file. Restoring both exact files reopened revision 0.

Restore a missing file at its original relative path and use **Scene files → Check character files**. Persona reloads the references and checks their receipts while retaining applied scene controls. An altered file fails the same check. The MCP tool `persona_check_character_files` uses this recovery path. `persona_export_scene` publishes to a new local folder, `persona_open_scene` checks that folder after relocation, and `persona_undo_commit` reverts a control edit only when it is the selected character's next undo entry.
