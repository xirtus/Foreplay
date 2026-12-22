# G7-1 — full scene/reload integrity (round 51)

**Status:** G7-1 lifecycle evidence implemented and checked in. This is a
component result, **not** a gate re-audit or G7 candidate receipt. The last
recorded G7 audit (round 50) remains **FAIL 0/4**; G7-2/G7-3/G7-4 are not
claimed by this slice.

## Smallest gap being closed

The round-50 G7-1 audit found only the `scene_placement_command` builder: no
evidence the command was applied, no save/reopen, no delete+undo, and no Player
reload preserving the exact character digest, selected LOD and state.

## Changes

- `SuperPersonaSession` now has a placement-time selected LOD:
  `selected_lod()` / `set_selected_lod(PersonaLodTier)`. Default `HeroLod0`.
  This is an editor placement preference, **not** a SuperPersonaProgram
  revision or character-document state.
- `scene_placement_command` now writes a third scene-reference property,
  `persona_lod_tier`, with the exact `PersonaLodTier` variant name:
  `HeroLod0` / `NearLod1` / `CrowdLod2` / `ImpostorLod3`. The existing
  `persona_document` (scene-relative path) and `persona_document_revision`
  (CharacterDocument revision) properties are unchanged; `position`, `scale`,
  class, name and `persona` group are unchanged.
- Player (`foreplay-player/src/portable_persona.rs`) parses the optional
  `persona_lod_tier` scene-reference property in `stage_instance`:
  absent = `HeroLod0` (old scenes still load); one of the four exact names
  seeds `PersonaInstance.lod_tier` at `PortablePersonaScene::load`. A non-string
  or unknown tier is a load error naming `persona_lod_tier`. The camera-driven
  `PortablePersonaScene::update_lod_tiers` (round-51 G7-2 slice) still updates
  `lod_tier` from the current view afterwards.
- No CharacterDocument schema change, no new command or program revision.

## Checked-in end-to-end test

`crates/foreplay-editor/tests/g7_scene_reload_integrity.rs` —
`g7_1_scene_placement_reload_delete_undo_and_player_reload_preserve_character`:

1. Creates a tiny triangle GLB and a `CharacterDocument`; publishes a control
   override (`face/gaze_right = 0.4`), so the attached revision is 1. Computes
   the **character digest** = SHA-256 of the compact canonical JSON
   serialization of that CharacterDocument.
2. Opens the SuperPersona project, attaches the document, sets the selected
   LOD to `NearLod1`, and builds the placement command. Asserts the
   `EditorCommand::InsertNode` carries `persona_document = "Hero.persona.json"`,
   `persona_document_revision = 1`, `persona_lod_tier = "NearLod1"`, and that
   building it still does not touch the scene (`command_history_count == 0`).
3. Sets the Studio pending flag and calls the real
   `consume_super_persona_scene_placement(app)` path, which executes the
   command through `ForeplayEditorApp::execute_command`; the node is placed and
   `command_history_count == 1`.
4. Writes the scene with `to_fscn_string()` to `G7-1.fscn` and reopens it from
   disk with `IrScene::from_fscn_str`; the reopened scene and placed node equal
   the saved ones.
5. A fresh `ForeplayEditorApp` on the reopened scene deletes the node with
   `EditorCommand::RemoveNode` (history 1) and calls `undo()`; the node equals
   the placed node and the scene's `to_fscn_string()` equals the saved text
   byte-for-byte.
6. After the undo: `CharacterDocument::resolve_scene_reference(scene_file,
   relative, 1)` resolves the exact attached document, its digest equals the
   pre-placement character digest, revision is 1 and controls remain
   `face/gaze_right = 0.4`; the scene's selected LOD reference is still
   `NearLod1`.
7. `PortablePersonaScene::load(scene_file, &reopened_scene)` stages the node:
   `instance.revision == 1`, `instance.controls` equals the document controls,
   `instance.body_controls == document.body_controls()`, and
   `instance.lod_tier == PersonaLodTier::NearLod1`; no clip/take is selected.
8. A modified scene with `persona_lod_tier = "UltraLod9"` fails Player load
   with an error naming `persona_lod_tier`.

## Verification (round 51)

```text
cargo test -p foreplay-editor --test g7_scene_reload_integrity
    1 passed; 0 failed
cargo test -p foreplay-editor --lib super_persona_session
    19 passed; 0 failed   (236 filtered out)
cargo test -p foreplay-editor --lib persona_studio
    42 passed; 0 failed; 3 ignored   (210 filtered out)
cargo test -p foreplay-player --lib portable_persona
    27 passed; 0 failed; 1 ignored   (448 filtered out)
```

## Limits (not a G7 pass)

- G7 gate state is unchanged: round-50 receipt is FAIL 0/4; this round is a
  G7-1 component slice, not a new audit receipt.
- `persona_lod_tier` seeds the loaded Player selection; the camera-driven
  `update_lod_tiers` remains view selection. There are still no authored
  alternate LOD meshes/groom budgets/impostor proxies (G7-2 residual).
- G7-3 (MCP/OSC selection, job-status/publish-release tools) and G7-4 (provider
  capability revoke / fresh-process restart proof) are untouched.
- The test fixture is a synthesized skinned/animation-free triangle GLB; the
  body-control and authored-groom state preservation across LOD is the separate
  G7-2 test's evidence, not this one's.
