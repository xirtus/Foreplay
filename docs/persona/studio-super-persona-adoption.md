# Studio ↔ Super Persona adoption (round 32; G7-1 note round 51)

**Snapshot:** 2026-12-21 (round 32). Scope: the Persona Studio Body tab's
`SuperPersonaProgram` authoring path exposes **all 25 program commands**: the
original 13 (`SetTitle`, `ReplaceLook`, `AttachCharacterDocument`,
`SetCharacterControls`, `ClearCharacterDocument`, `SetBodyControls`,
`ResetBodyControls`, `ClearBodyControls`,
`PublishBodyControlsToCharacterDocument`, plus the 4 persisted **Humanoit
29-control body macro** commands `SetHumanoitMacro`, `ResetHumanoitMacro`,
`ClearHumanoitMacro`, `PublishHumanoitMacroToCharacterDocument`), the 4 round-26
commands (**CharacterFacePose** set from four named presets / clear and
**CharacterDocument rights-ledger** set / clear), the 2 round-27 **authored
groom** commands (`.pgbind`/`.pgdraw` relative paths, set/clear), the 2
round-30 **garment** commands (`SetCharacterGarment` / `ClearCharacterGarment`
with a garment id and `.glb` relative path), and the 4 round-32 commands:
**animation clip** set/clear (`SetCharacterAnimationClip` /
`ClearCharacterAnimationClip` from the source GLB's named animations),
**identity sculpt** (`SetIdentitySculpt`, JSON of the four topology arrays) and
**provider job submission** (`BeginProviderJobSubmission`, ledger JSON + job id
+ exact request text). The 128-control `BodyControlRegistry` surface is
unchanged: grouped, side-aware, searchable sliders with ledger-based undo/redo.
Round 22 adds the G2-4 **scene placement** path: Studio places a character by
emitting an `EditorCommand::InsertNode` that pins the attached
`CharacterDocument` revision (`persona_document` +
`persona_document_revision`), undoable through the normal EditorCommand journal.
Round 23 replaces Studio's body-only history with **whole editable-state
undo/redo** (title, look, CharacterDocument, character controls, body controls,
Humanoit macro, identity sculpt, provider job ledger) committed through the
program ledger. This is component evidence, not a G0–G8 gate receipt. No
harness or renderer consumption is added by this slice.

## What is actually hooked

The hook is **Persona Studio → Body tab → "Super Persona project (revisioned
authoring)"**, rendered at the bottom of `draw_body_tab` by
`PersonaStudioPanel::draw_super_persona_body_section`
(`crates/foreplay-editor/src/persona_studio.rs`).

The legacy live body sliders above it (`Height (cm)`, `Waist (cm)` →
`PersonaToolCommand::SetBodyMeasurement`, backed by `PersonaMcpSession`) are
unchanged and remain a **separate path**. The Super Persona section's own
Undo/Redo buttons and labels say "Super Persona"; the panel-header Undo/Redo
buttons still drive the live `PersonaMcpSession` only.

Editor-owned module:
[`crates/foreplay-editor/src/super_persona_session.rs`](../../crates/foreplay-editor/src/super_persona_session.rs)
(exported as `pub mod super_persona_session` in `lib.rs`). `SuperPersonaSession`
owns one `SuperPersonaProgram` plus the path it was opened from. The program is
only exposed immutably; every state change goes through
`SuperPersonaProgram::apply` and the returned `CommitReceipt` is retained for
display.

### UI structure (exact, top to bottom)

1. **Path field** (`PersonaStudioPanel::super_persona_path_input`) + **Open
   project** button → `PersonaStudioPanel::open_super_persona_project` →
   `SuperPersonaSession::open` → `SuperPersonaProgram::open`. Accepts a project
   directory (default `super-persona.project.json`) or an explicit JSON file.
   Opening also fills the Title field.
2. **Header** `"{title} — revision {N}"`.
3. **Undo (Super Persona)** / **Redo (Super Persona)** buttons
   (`SuperPersonaSession::can_undo` / `can_redo`) →
   `PersonaStudioPanel::undo_super_persona` / `redo_super_persona` →
   `SuperPersonaSession::undo` / `redo` (see below).
4. **Project commands (SuperPersonaProgram)** block
   (`PersonaStudioPanel::draw_super_persona_project_commands`):
   - `Title` TextEdit (`super_persona_title_input`) + **Set title** →
     `set_super_persona_title` → `SuperPersonaCommand::SetTitle`. The field is
     refreshed from the committed title on success; empty/whitespace-only (or
     >200 scalar) titles are rejected by the program with no revision.
   - `Look JSON` path TextEdit (`super_persona_look_input`) + **Replace look** →
     `replace_super_persona_look` → `SuperPersonaSession::replace_look_from_path`:
     reads the file, parses the typed `foreplay_persona::mhpkg_look::MhpkgLookSpec`
     through `MhpkgLookSpec::from_json_str` (missing/wrong fields and any schema
     other than `foreplay.mhpkg-look/1` are rejected; raw JSON is never accepted
     silently), then dispatches `SuperPersonaCommand::ReplaceLook` through
     `SuperPersonaProgram::apply`. A concise summary line shows
     `Look attached — {asset.name} ({asset.class}) · preview {preview_material_type} · schema {schema}`
     (or `No look attached.`).
   - `CharacterDocument` path TextEdit (`super_persona_character_document_input`)
     + **Attach CharacterDocument** → `attach_super_persona_character_document` →
     `CharacterDocument::open(path)` (source GLB receipt is verified) →
     `SuperPersonaCommand::AttachCharacterDocument`.
   - Attached summary line: `Attached CharacterDocument — revision {doc rev} ·
     {n} control(s) · body controls: attached|none · source {relative_path}`,
     or `No CharacterDocument attached.`
   - **Publish body controls to CharacterDocument** (enabled with an attached
     document) → `publish_super_persona_body_controls_to_document` →
     `SuperPersonaCommand::PublishBodyControlsToCharacterDocument` (the program
     validates both an attached CharacterDocument and program body controls and
     copies body controls through `CharacterDocument::with_revised_body_controls`).
   - **Clear CharacterDocument** (enabled with an attached document) →
     `SuperPersonaCommand::ClearCharacterDocument`.
   - **Place pinned CharacterDocument in scene** (enabled when a
     CharacterDocument is attached and its file path was recorded on attach) →
     sets `PersonaStudioPanel::super_persona_place_pending`; the PersonaStudio
     tab viewer then calls
     `persona_studio::consume_super_persona_scene_placement(app)` after the
     panel draw. That builds
     `SuperPersonaSession::scene_placement_command(scene, scene_file)` and
     dispatches the returned `EditorCommand::InsertNode` through
     `ForeplayEditorApp::execute_command`. The node carries the existing
     scene-reference properties `persona_document` (scene-relative document
     path) and `persona_document_revision` (attached CharacterDocument
     revision), class `MeshInstance3D`, group `persona`; the exact revision is
     validated with `CharacterDocument::resolve_scene_reference` before the
     command is emitted.
   - **Clear body controls** → `SuperPersonaCommand::ClearBodyControls`
     (removes the body-control snapshot; **Reset Super Persona body controls**
     is the separate all-neutral linked snapshot).
   - `Character controls JSON` TextEdit (`super_persona_character_controls_json`,
     e.g. `{"body/preset/build": 0.5}`) + **Set character controls** →
     parses a JSON object of `control/name -> number` into
     `BTreeMap<String, f32>` → `SuperPersonaCommand::SetCharacterControls`
     (requires an attached CharacterDocument; program/document validation
     errors are shown and produce no revision).
   - **Character face pose and rights ledger** subsection:
     - `Face pose` **ComboBox** listing the four typed `CharacterFacePose`
       presets (`CharacterFacePose::ALL`: Neutral, Blink, Smile, Jaw open) with
       the current preset selected → `set_super_persona_character_face_pose` →
       `SuperPersonaCommand::SetCharacterFacePose { pose }`; **Clear face pose**
       (enabled when a pose is attached) → `ClearCharacterFacePose`. Summary
       line `Face pose — {label}` or `No face pose attached.`
     - `Rights ledger JSON` TextEdit (`super_persona_rights_ledger_input`) +
       **Set rights ledger** → `set_super_persona_character_rights_ledger`:
       an input starting with `{` is parsed inline, otherwise it is read as a
       file path; both go through typed `RightsLedger` (serde) →
       `SuperPersonaCommand::SetCharacterRightsLedger { ledger }`. **Clear
       rights ledger** → `ClearCharacterRightsLedger`. Summary line from
       `character_rights_ledger_summary` (record count + first 3 asset ids with
       licence and class), or `No character rights ledger attached.`
     - Requires an attached CharacterDocument (program Validation otherwise, no
       revision). Program `RightsLedger::validate` rejects malformed ledgers
       (map key vs record asset id mismatch, invalid asset ids) atomically;
       unknown/missing licences are stored as authored and left to the export
       gate. Setting an identical pose/ledger is an accepted revision with no
       changed components and no document-revision bump.
   - **Character authored groom (.pgbind / .pgdraw)** subsection:
     - `Binding .pgbind` TextEdit (`super_persona_groom_binding_input`) and
       `Curves .pgdraw` TextEdit (`super_persona_groom_curves_input`): the
       two sidecar paths **relative to the attached CharacterDocument file's
       folder**. **Set validated groom** → `set_super_persona_character_authored_groom`
       → `SuperPersonaSession::set_character_authored_groom` resolves both
       against the recorded document file and calls
       `CharacterDocument::validated_authored_groom(document_file, binding, curves)`
       (reads the actual bytes, requires both canonical paths inside the
       document folder, checks the document's source GLB digest/bytes, decodes
       the full authored groom) → `SuperPersonaCommand::SetCharacterAuthoredGroom
       { groom: CharacterGroomReceipt }`. **Clear groom** (enabled when a
       receipt is attached) → `ClearCharacterAuthoredGroom` (sidecar files are
       not deleted). Summary line from `character_authored_groom_summary`:
       `Authored groom — curves {path} ({n} B, sha256 {hex}); binding {path}
       ({n} B, sha256 {hex})`, or `No authored groom attached.`
     - Requires an attached CharacterDocument and a document file recorded by
       `attach_character_document` (else error, no revision). Absolute paths
       are rejected up front; relative escapes and paths outside the document
       folder fail inside `validated_authored_groom`. A path error, missing
       file, tampered packet or source digest mismatch leaves the program
       revision, document and ledger unchanged. An identical receipt is an
       accepted revision with no changed components/document bump; a new
       receipt advances the document's own revision.
   - **Character garments (.glb)** subsection:
     - `Garment id` TextEdit (`super_persona_garment_id_input`) and `Garment
       .glb` TextEdit (`super_persona_garment_glb_input`): garment slot id
       (1..=128 ASCII letters, digits, `.`, `_`, `-`) and the `.glb` sidecar
       path **relative to the attached CharacterDocument file's folder**.
       **Set validated garment** → `set_super_persona_character_garment` →
       `SuperPersonaSession::set_character_garment` → resolves the path against
       the recorded document file and calls
       `CharacterDocument::validated_garment_attachment(document_file,
       garment_id, garment_glb)` (reads the actual bytes, requires the sidecar
       under the document folder as a portable `.glb`, validates the
       self-contained skinned-triangle GLB and the id) →
       `SuperPersonaCommand::SetCharacterGarment { garment:
       CharacterGarmentAttachment }`. **Clear garment** (enabled when any
       garment is attached) → `ClearCharacterGarment { garment_id }` using the
       id field; an unknown id is a typed Validation error, not a silent
       no-op, and the sidecar file is not deleted. Summary line from
       `character_garment_summary`: `Garment attachments — {n}: {id} → {path}
       ({bytes} B, sha256 {hex}); …` (first 3 then `+N more`), `No garment
       attachments.` or `No CharacterDocument attached.`
     - Requires an attached CharacterDocument and its recorded file path (else
       error, no revision). Empty id/path and absolute paths are rejected up
       front; relative escapes, missing files, malformed/non-skinned GLBs and
       out-of-bounds files fail inside `validated_garment_attachment` with an
       error setting `last_error` and no revision/document/ledger change. An
       identical receipt is an accepted revision with no changed
       components/document bump; adding/replacing a garment advances the
       document's own revision.
   - **Character animation clips (from the source GLB)** subsection:
     - `Clip name` TextEdit (`super_persona_animation_clip_input`) + **Set
       validated animation clip** → `set_super_persona_character_animation_clip`
       → `SuperPersonaSession::set_character_animation_clip` →
       `CharacterDocument::validated_animation_clip(document_file, clip_name)`
       (reads the source GLB, verifies the source digest/bytes, requires
       exactly one animation named `clip_name` and validates channels/samplers)
       → `SuperPersonaCommand::SetCharacterAnimationClip { clip:
       CharacterAnimationClip }`. **Clear clip** → `ClearCharacterAnimationClip
       { clip_name }`; an unknown name is a typed Validation error. Summary line
       from `animation_clip_summary`: `Animation clips — {n}: {name} ({ch} ch,
       {samplers} sampler(s), clip sha256 {hex}, source {bytes} B sha256
       {hex}); …` (first 3 then `+N more`), or `No animation clips attached.`
     - Requires an attached CharacterDocument and its recorded file path (else
       error, no revision). Empty names and missing/ambiguous/broken clips fail
       with an error and no revision change. An identical receipt is an
       accepted revision with no changed components/document bump.
   - **Identity sculpt (SetIdentitySculpt)** subsection:
     - `Identity sculpt JSON` TextEdit (`super_persona_identity_sculpt_input`):
       inline JSON object (starting with `{`) or a JSON file path holding the
       four `SuperPersonaIdentitySculpt` arrays (`rest`, `triangles`,
       `sculpt_positions`, `sculpt_triangles`) → `set_super_persona_identity_sculpt`
       → typed serde parse → `SuperPersonaCommand::SetIdentitySculpt { sculpt }`.
       Program `validate_identity_sculpt_topology` rejects a wrong/short
       triangle list with typed `TopologyMismatch` (no state change). Summary
       from `identity_sculpt_summary`: `Identity sculpt — {n} rest vertex(s),
       {n} triangle(s); {n} sculpt vertex(s), {n} sculpt triangle(s)` or `No
       identity sculpt.` There is no ClearIdentitySculpt command.
   - **Provider job submission (BeginProviderJobSubmission)** subsection:
     - `Provider job ledger JSON` TextEdit (`super_persona_provider_ledger_input`):
       inline JSON object (starting with `{`) or a JSON file path.
       `Job id` TextEdit (`super_persona_provider_job_id_input`) and `Exact
       request text` TextEdit (`super_persona_provider_request_input`) →
       **Begin provider job submission** →
       `begin_super_persona_provider_job_submission` → typed `ProviderJobLedger`
       (serde) + `exact_request.as_bytes()` (NOT trimmed) →
       `SuperPersonaCommand::BeginProviderJobSubmission { ledger, job_id,
       exact_request }`. The program requires the ledger's job to be Approved
       (Draft → typed `JobNotApproved`), the exact request bytes' SHA-256 to
       match the request `payload_digest`, and no unresolved duplicate → the
       stored ledger advances to `Submitting`. Summary from
       `provider_job_ledger_summary`: `Provider job ledger — {n} job(s): {id}:
       {Debug state}; …` (first 3 then `+N more`), `Provider job ledger — 0
       job(s)` or `No provider job ledger.`
     - Inline JSON parse failures, missing paths or missing job ids return an
       error in `last_error` and no revision change. Studio does NOT send the
       request over the network and holds no credentials; it only advances the
       document-local ledger state.
   - **Humanoit macro** subsection (`Humanoit macro
     (foreplay.persona.humanoit-body-macro/1)`):
     - `Humanoit macro JSON` path TextEdit (`super_persona_humanoit_macro_input`)
       + **Set Humanoit macro** → `set_super_persona_humanoit_macro` →
       `SuperPersonaSession::set_humanoit_macro_from_path`: read the file,
       parse into the typed `foreplay_persona::humanoit_macro::HumanoitMacroState`
       with `serde_json` (schema `foreplay.persona.humanoit-body-macro/1`,
       sparse `values` overrides; wrong/unknown schema, unknown control and
       out-of-range values are rejected by its deserializer) →
       `SuperPersonaCommand::SetHumanoitMacro`.
     - Summary line from `humanoit_macro_summary`: `Humanoit macro — {n}
       override(s): frame=50, height=180, …` (first 6 overrides then `+N more`)
       or `Humanoit macro — 0 override(s); upstream defaults (height=173, others
       0)`; `No Humanoit macro attached.` when absent.
     - **Reset Humanoit macro** → `ResetHumanoitMacro` (attaches the upstream
       defaults, height=173 others 0); **Clear Humanoit macro** →
       `ClearHumanoitMacro`; **Publish Humanoit macro to CharacterDocument**
       (enabled when both a CharacterDocument and a macro snapshot are attached)
       → `PublishHumanoitMacroToCharacterDocument`.
     - This 29-control macro state is a separate type/field from the 128-control
       `body_controls` state and never merges with it.
5. **MHR body preview (derived, never saved)** — a separate slice:
   `super_persona_base_input` + **Load MHR base + preview** / **Find local MHR
   starter** / **Render MHR preview** / **Clear preview** evaluate the current
   body controls read-only on a local MHR starter GLB. The derived preview is
   editor state only: it is not written to the project JSON or revision ledger.
6. **Reset Super Persona body controls** (`ResetBodyControls`) and **Save Super
   Persona project** (`SuperPersonaProgram::save`).
7. Checkbox **"Linked left/right (mirror bilateral controls)"** from
   `BodyControlState::symmetry()` → `set_super_persona_body_symmetry` →
   `SetBodyControls` with `set_symmetry`. `Independent` allows per-side values;
   `Linked` mirrors bilateral edits and is rejected (error in `last_status`, no
   revision) while a left/right pair is asymmetric.
8. **Filter body controls** TextEdit (`super_persona_control_filter`):
   case-insensitive substring match over canonical dotted name, registry
   label, group label and side label; empty shows everything.
9. **`Showing X of {BodyControlRegistry::len()} body controls`** plus one
   `egui::CollapsingHeader` per `BodyControlGroup::ALL` in registry order
   (`Proportions`, `Age`, `Build`, `Breast`, `Glute`, `Hip`, `Calf`, `Hand`,
   `Foot`, `Measurements`), titled `"{group} ({n})"`. `Proportions` is
   default-open with an empty filter; with an active filter every group that
   has matches is force-opened. Groups with no matches are hidden while
   filtering.
10. **One row per registry control** (`BodyControlSpec.label` / `.side` /
    `.min` / `.max` / `.unit` / `.summary` / `.name`): slider over
    `spec.min..=spec.max`, text `"{label} · {side}"` for bilateral controls
    (side = `Left` / `Right`), hover text (canonical name, summary, range,
    unit), then a monospace line
    `` `{canonical name}` = {value} · range [{min}, {max}] {unit} ``. On change →
    `PersonaStudioPanel::apply_super_persona_body_control(spec.id, value)` →
    `SuperPersonaSession::apply_body_control(spec.id, value, None)` → clone
    `BodyControlState` → `set(spec.id, value)` → `SetBodyControls` via
    `SuperPersonaProgram::apply(current_revision, …, "foreplay-editor.persona-studio", None)` → save.
11. **Receipt line** `receipt revision N ← M · changed: … · actor: foreplay-editor.persona-studio`
    and the panel `last_status` line (including `sp_…@N`), plus a
    `Super Persona error: …` line on failure. Every new command is routed
    through `finish_super_persona_command`, which saves the project after a
    successful apply and reports the receipt / changed components; program
    validation errors (empty title, missing document, missing body controls,
    invalid JSON, stale revision) create no revision.

### Program command coverage

| `SuperPersonaCommand` | Studio hook |
| --- | --- |
| `SetTitle` | `Title` field + **Set title** |
| `ReplaceLook` | `Look JSON` path field + **Replace look** (typed `MhpkgLookSpec` via `from_json_str`, schema checked) |
| `AttachCharacterDocument` | CharacterDocument path + **Attach CharacterDocument** (`CharacterDocument::open`) |
| `SetCharacterControls` | `Character controls JSON` + **Set character controls** |
| `ClearCharacterDocument` | **Clear CharacterDocument** |
| `SetBodyControls` | every registry slider; symmetry checkbox; undo/redo snapshot restore |
| `ResetBodyControls` | **Reset Super Persona body controls** |
| `ClearBodyControls` | **Clear body controls** (and undo to the absent state) |
| `PublishBodyControlsToCharacterDocument` | **Publish body controls to CharacterDocument** |
| `SetHumanoitMacro` | `Humanoit macro JSON` path + **Set Humanoit macro** |
| `ResetHumanoitMacro` | **Reset Humanoit macro** |
| `ClearHumanoitMacro` | **Clear Humanoit macro** |
| `PublishHumanoitMacroToCharacterDocument` | **Publish Humanoit macro to CharacterDocument** |
| `SetCharacterFacePose` | `Face pose` ComboBox (4 typed presets) |
| `ClearCharacterFacePose` | **Clear face pose** |
| `SetCharacterRightsLedger` | `Rights ledger JSON` field (path or inline) + **Set rights ledger** |
| `ClearCharacterRightsLedger` | **Clear rights ledger** |
| `SetCharacterAuthoredGroom` | `Binding .pgbind` + `Curves .pgdraw` relative fields + **Set validated groom** |
| `ClearCharacterAuthoredGroom` | **Clear groom** |
| `SetCharacterGarment` | `Garment id` + `Garment .glb` relative fields + **Set validated garment** |
| `ClearCharacterGarment` | **Clear garment** (using the `Garment id` field) |
| `SetCharacterAnimationClip` | `Clip name` field + **Set validated animation clip** |
| `ClearCharacterAnimationClip` | **Clear clip** (same `Clip name` field) |
| `SetIdentitySculpt` | `Identity sculpt JSON` field (inline or path) + **Set identity sculpt** |
| `BeginProviderJobSubmission` | `Provider job ledger JSON` (inline or path) + `Job id` + `Exact request text` + **Begin provider job submission** |

All 25 `SuperPersonaCommand` variants now have a Studio UI path.

### Undo/redo (revision-ledger based, whole editable state — round 23)

`SuperPersonaSession` keeps a linear history of **whole editable-state
snapshots** (`SuperPersonaEditableState`: title, look, CharacterDocument, body
controls, Humanoit macro, identity sculpt, provider job ledger) plus matching
redo snapshots:

- `open()` seeds the undo stack from the append-only ledger's `before` states
  (equal consecutive snapshots skipped), so undo works after reopening a saved
  project.
- Any newly committed revision (any of the 25 commands) pushes the prior full
  state when it changed and clears the redo branch.
- `undo()` / `redo()` restore a snapshot by committing it as the next ledger
  revision: `SuperPersonaChange::Undo { undone_revision: previous_revision }`,
  actor `undo`, a `CommitReceipt` with the program's `changed_components`
  vocabulary, and the same `evidence_id` form (`{project_id}@{revision}`).
  Before committing, the session flushes the current revision through
  `SuperPersonaProgram::save` (its freshness check rejects an external writer),
  validates the restored project with `SuperPersonaProgram::from_project`,
  writes it under the same `.super-persona-publication.lock` after re-checking
  the on-disk revision, and reopens the file so the session stays file-bound.
  A stale file or failed write leaves session state, history and file bytes
  unchanged (the history entry is kept for retry).
- Whole-state restore removes a look or CharacterDocument that was absent before
  the sequence (there is no `ClearLook` command; the snapshot path avoids
  needing one). `editable_state()` exposes the current snapshot for tests.
- The ledger records ledger-state `Undo` revisions (actor `undo`, like the
  program's own undo), not body-only `Command` entries.
  `SuperPersonaProgram::undo` itself is not called: it only reverts the most
  recent revision (calling it again restores the undone state), so it cannot
  walk a multi-step history.
- Legacy live `PersonaMcpSession` undo/redo is untouched.

A full `canonical_digest()` still differs after undo because it includes
revision/parent/edit_log metadata (the G2-2 content-digest design issue
remains). Studio tests compare the complete editable state exactly.

### Commands used by this slice

`SuperPersonaCommand::{SetTitle, ReplaceLook, AttachCharacterDocument,
SetCharacterControls, ClearCharacterDocument, PublishBodyControlsToCharacterDocument,
SetBodyControls, ResetBodyControls, ClearBodyControls, SetHumanoitMacro,
ResetHumanoitMacro, ClearHumanoitMacro, PublishHumanoitMacroToCharacterDocument,
SetCharacterFacePose, ClearCharacterFacePose, SetCharacterRightsLedger,
ClearCharacterRightsLedger, SetCharacterAuthoredGroom,
ClearCharacterAuthoredGroom, SetCharacterGarment, ClearCharacterGarment,
SetCharacterAnimationClip, ClearCharacterAnimationClip, SetIdentitySculpt,
BeginProviderJobSubmission}` plus `SuperPersonaProgram::{open, save, apply}`.
All 25 commands are reachable from Studio; `SuperPersonaProgram::undo` is not
called by Studio.

### G2-4 scene placement — EditorCommand source of truth (round 22)

- `SuperPersonaSession::character_document_path()` records the on-disk
  CharacterDocument file `attach_character_document(path)` opened (cleared by
  `clear_character_document`; session memory only, not persisted in the project).
  `can_place_character_in_scene()` reports whether an attached document plus that
  path is available.
- `SuperPersonaSession::scene_placement_command(&IrScene, scene_file)` is a pure
  builder: it never mutates the scene, the program or the document. It returns
  `EditorCommand::InsertNode` with the existing stable scene-reference
  properties `persona_document` (portable path relative to the scene folder) and
  `persona_document_revision` (the attached CharacterDocument's revision).
  Before emitting, `CharacterDocument::resolve_scene_reference(scene_file,
  relative, revision)` must resolve that exact revision and equal the attached
  snapshot; the document must live inside the scene folder. The node uses the
  existing sandbox conventions (name = provenance label, class `MeshInstance3D`,
  group `persona`, same position/scale formula).
- `persona_studio::consume_super_persona_scene_placement(app)` (called by the
  PersonaStudio tab viewer right after `panel.draw`) consumes the pending button
  request, executes the command via `app.execute_command` (so it enters the
  normal EditorCommand undo journal), selects the node and sets `last_status`.
  `app.undo()` removes the node; `app.redo()` restores it with both properties.
- Invariant tests:
  `persona_studio::tests::studio_super_persona_scene_placement_is_editor_command_and_keeps_character_state`
  and
  `super_persona_session::tests::scene_placement_command_pins_the_attached_character_document_revision`.
  They assert: building the command leaves the scene empty; only the pending →
  viewer dispatch inserts it; the program snapshot, history, attached document
  snapshot and document file bytes are identical before/after placement and
  after undo/redo; the pinned `persona_document` + `persona_document_revision`
  resolves back to the exact attached `CharacterDocument`; `.fscn`
  save/reopen keeps the refs; and a later in-memory document revision that was
  never written to disk is refused ("is not published").
- **G2-4 status:** the round-21 G2-4 evidence gap (no Super Persona scene
  placement through EditorCommand / no invariant test) is closed by this slice
  for the Super Persona path. The full G2 gate is **still FAIL** because G2-1,
  G2-2 and G2-3 remain otherwise open (see the round-21
  [G2 receipt](gates/G2-edit-receipt.md)); round 23 only replaces Studio's
  body-only undo/redo with whole-state undo/redo. Caveat: the legacy live Studio
  `PersonaMcpSession` / `PersonaToolCommand` authoring path is a separate
  non-SuperPersona state (preserved by design); if "no character mutation
  bypasses the facade" is read to include that legacy path, it remains a
  residual. Within the Super Persona path, only `SuperPersonaProgram::apply`
  changes program/character snapshots and only `EditorCommand` changes the scene.

## What remains disconnected / CLI or harness only

- **Look editing depth:** Studio replaces the whole look from a typed
  `MhpkgLookSpec` JSON file path and shows a concise summary; it has no
  per-field look editor and no rich look inspection. `ReplaceLook` is the only
  program command without a `program_cli` op (the CLI still has only `show`,
  `set-title`, `set-body-controls`, `set-body-control`, `set-character-controls`,
  `attach-character` and `undo`); the harness `super_persona_replace_look` tool
  also exposes it.
- **Harness RPC:** `foreplay-harness` has its own `super_persona_mcp` surface
  (another slice, now including the 4 Humanoit macro operations, read/undo/save).
  Studio does not call that RPC; the Studio hook remains direct editor API.
  Nothing in this slice changed harness or super-persona core.
- **Humanoit macro depth:** Studio sets the whole 29-macro state from a typed
  JSON file path (sparse overrides) and shows a text summary; there is no
  per-macro slider/label editor, no MHR macro evaluation (`evaluate_humanoit_macro`),
  and the derived MHR preview still evaluates the 128 body controls only. The
  macro state is persisted/revisioned only. No `program_cli` subcommand exposes
  the macro commands yet (harness does).
- **Live Studio persona is still separate:** `PersonaStudioPanel::session`
  (`PersonaMcpSession`) is untouched. Changing Super Persona title/body/document
  does **not** change the live archetype or preview meshes. Super Persona has
  exactly one scene action — the `EditorCommand::InsertNode` placement that
  pins a Document reference above; no other scene command is dispatched from
  Super Persona.
- **CharacterDocument is embedded, not a render/scene mutator:** `CharacterDocument::open`
  verifies the source GLB receipt and the document is attached as a project
  snapshot; Studio renders the derived MHR preview, not this document, and does
  not write the document file. Publishing body controls only updates the
  embedded document snapshot (the project's own body-control state is unchanged).
  Clearing the document removes the embedded snapshot only. The scene can hold a
  pinned reference to a published document revision via round 22's EditorCommand
  placement.
- **Scene placement limits (round 22):** placement needs a saved scene file path
  and a recorded attach path; the document must be inside the scene folder and
  the attached revision must already exist on disk. After reopening a project
  the attach path is not persisted — re-attach the document from its file. The
  Studio does not write CharacterDocument revisions to disk: after in-memory
  document commands (`SetCharacterControls`, `PublishBodyControlsToCharacterDocument`,
  `PublishHumanoitMacroToCharacterDocument`) the embedded revision may not be
  on disk and placement refuses ("is not published") until that revision is
  published externally or the document is re-attached at the on-disk revision.
  Placement is InsertNode only; node removal/movement is the editor's normal
  undo/journal or other EditorCommands, not a Super Persona command.
- **Undo scope (round 23, applies to round 32):** Studio undo/redo restores the
  **whole editable state** (title, look, CharacterDocument + character controls
  + face pose + rights ledger + authored groom + garment attachments +
  animation clips, body controls, Humanoit macro, identity sculpt, provider job
  ledger) as new ledger revisions. Residual: full `canonical_digest()` still
  advances with revision/parent/edit_log metadata; no content digest exists.
  The editor `EditorCommand` scene journal is a separate undo stack (scene
  placement undo is not part of Super Persona undo).
- **Rights/face-pose depth (round 26):** Studio only sets/clears the
  CharacterDocument's rights ledger and face-pose preset. There is no export /
  `gate_character_redistributable_export` button in Studio and no
  redistributable-export action; the gate remains a program API. Face pose is
  the four-preset slice only (not a full skeletal pose or skinned evaluation),
  and Studio's derived MHR preview does not render the face pose.
- **Authored-groom depth (round 27):** Studio validates and pins the receipt
  only; it does not render the groom, generate/edit `.pgbind`/`.pgdraw`, or
  delete sidecars on clear. Validation needs the document file path recorded by
  `attach_character_document` (not persisted in the project). Editing a
  sidecar after a successful set leaves the pinned receipt until re-set (and
  scene verification will fail); Studio does not watch files.
- **Garment depth (round 30):** Studio validates and pins garment GLB receipts
  only; it does not render garments, generate/edit `.glb` files, or delete
  sidecars on clear. The summary lists at most 3 attachments then `+N more`;
  there is no per-garment list widget or verified-render path from Studio.
  Validation needs the document file path recorded by `attach_character_document`
  (not persisted); changing a sidecar on disk after a successful set leaves the
  pinned receipt until re-set.
- **Round-32 depth:** animation clips are validated receipts of named clips in
  the source GLB only — Studio does not play, blend, edit or evaluate them.
  Identity sculpt stores the topology-validated four-array snapshot only (no
  geometry evaluation or skinning), and there is no clear-sculpt command.
  Provider job submission only advances a ledger from Approved to Submitting
  after the exact request digest check; it performs no network request, holds
  no provider credentials and does not poll or record tasks. The `Job id` and
  ledger must already exist/be approved outside Studio. Identity sculpt and
  provider ledger state are project-level (not part of the CharacterDocument).
- **No request-id idempotency from UI:** the UI passes `None` for request ids, so
  a retried click becomes a new revision; only the CLI/harness paths use
  request ids.
- **Revision checking:** Studio always submits the in-memory program's current
  revision. `SuperPersonaSession::apply_at(expected_revision, …)` still lets
  callers submit an explicit expected revision and surfaces
  `SuperPersonaError::StaleRevision` without mutation (covered by a test).
  `SuperPersonaProgram::apply`/`save` now perform a file freshness check and
  `save` is compare-and-swap under the publication lock; Studio's whole-state
  restore also re-checks the on-disk revision under that lock.
- **Save failure:** after a successful apply, if `save()` fails the in-memory
  revision stays advanced and `is_dirty()` is true; the status line appends the
  save error. There is no autosave UI beyond the after-command save and the
  Save button.
- **UI automation:** headless draw tests render the full section (including
  the project-command block and filtered registry list) but do not simulate
  pointer/keyboard events; command semantics are exercised through the panel
  methods that the buttons call.

## Evidence

Commands run (repository root, 2026-12-21 ~10:22–10:55 CST):

```text
cargo test -p foreplay-editor --lib super_persona_session
    test result: ok. 19 passed; 0 failed; 0 ignored   (208 filtered out)
cargo test -p foreplay-editor --lib persona_studio
    test result: ok. 40 passed; 0 failed; 3 ignored   (185 filtered out)
cargo test -p foreplay-editor --lib persona
    test result: ok. 76 passed; 0 failed; 7 ignored   (145 filtered out)
```

No super-persona crate change was made in round 32; the super-persona suite was
not rerun this round (editor-side consumption tests only).

`BodyControlRegistry::len()` was 128 at that run (the 115 base controls plus the
concurrently added `Measurements` group); the coverage test compares against the
registry length, not a hard-coded count. The 1 ignored `super-persona` test is
the fixture-gated `humanoit_handoff` case. These are component results, not a
G0–G8 gate receipt.

Round-32 tests:

- `super_persona_session::tests::newest_animation_identity_sculpt_and_provider_job_commands_round_trip`
  — animation `Walk` validated from the source GLB (channels/samplers/source
  bytes/hash, changed `character`, doc rev 1); trimmed identical set has no
  changed components; missing clip name, missing animation, empty name and
  clear-unknown errors; clear → doc rev 2; re-set for reload. Identity sculpt
  good JSON → rev 6, changed `identity_sculpt`, counts stored; reversed
  `sculpt_triangles` → typed topology mismatch, state/revision unchanged; parse
  error; valid changed-position sculpt via JSON file path → rev 7. Provider
  ledger draft → `job not approved` at rev 7; approved ledger + exact request
  text → rev 8, `provider_job_ledger`, state `Submitting`; wrong request bytes
  and unknown job id errors; empty job id error; ledger via JSON path → rev 9;
  save/reopen rev 9 retains the clip, sculpt and Submitting ledger.
- `persona_studio::tests::studio_super_persona_round32_ui_roundtrips_headlessly`
  — panel: Walk clip rev 2 with summary (name, channels, clip sha256), missing
  clip error status + no revision, clear clip rev 3, re-set rev 4; identity
  sculpt via field rev 5 with summary and typed topology rejection; draft
  provider ledger error, approved ledger/job id/request text rev 6 summary shows
  `job-1`/`Submitting`, wrong request error; headless Body-tab draw with all
  round-32 fields/summaries; auto-saved reload rev 6 with clip, sculpt and
  ledger; clear clip rev 7 auto-saved; legacy PersonaMcpSession untouched.
- All prior 13-command, face-pose/rights, authored-groom, garment, placement and
  whole-state undo tests remain unchanged and pass.

Round-30 tests (preserved):

- `super_persona_session::tests::character_garment_commands_round_trip_with_validation`
  — no document rejected; empty id/path, missing sidecar and invalid id
  (`bad id`) rejected at rev 1; valid `coat` + `Garments/Coat.glb` → rev 2,
  changed `character`, receipt relative path/sha256/byte count, document rev
  1; trimmed identical set → rev 3 no changed components; second garment
  `boots` → rev 4; non-GLB file rejected atomically; absolute path and
  `../` outside-folder path rejected at rev 4; clear unknown id → "is not
  attached"; clear `coat` → rev 5, sidecar file still exists, doc rev 3;
  save/reopen rev 5 with `boots` only; undo → rev 6 restores `coat`, redo →
  rev 7 removes it.
- `persona_studio::tests::studio_super_persona_garment_ui_roundtrips_headlessly`
  — missing sidecar → error status + no revision; fields set to `coat` +
  `Garments/Coat.glb` → rev 2, summary contains id, path, `{bytes} B` and the
  SHA-256; file auto-saved (reload shows rev 2 + attachment); headless Body-tab
  draw with fields and summary populated; outside/absolute paths rejected at
  rev 2 with the receipt retained; clearing unknown id errors; clear `coat` →
  rev 3 auto-saved, summary `No garment attachments.`, sidecar file still on
  disk; legacy PersonaMcpSession untouched.
- All prior 13-command, face-pose/rights (round 26), authored-groom (round 27),
  placement (round 22) and whole-state undo (round 23) tests remain unchanged
  and pass.

Round-27 tests (preserved):

- `super_persona_session::tests::character_authored_groom_commands_round_trip_with_validation`
  — no document rejected; attach → missing sidecars/empty field rejected at rev
  1; valid `.pgbind`/`.pgdraw` set → rev 2, changed `character`, receipt relative
  paths, 84 B binding / 148 B curve packet and exact SHA-256 hashes, document
  revision 0→1; identical set with trimmed paths → rev 3, no changed
  components/document bump; sibling `../` path rejected ("under the document
  folder"), absolute path rejected ("must be relative"), rev stays 3; tampered
  curve packet rejected atomically with the old receipt retained; clear → rev
  4 / no-op clear → rev 5; rewrite sidecars, set → rev 6, save/reopen (reload
  rev 6 has receipt paths/bytes/hash); whole-state undo → rev 7 groom absent,
  redo → rev 8 present.
- `persona_studio::tests::studio_super_persona_authored_groom_ui_roundtrips_headlessly`
  — missing sidecars → error status text and no revision; populate both fields
  → Set validated groom rev 2 with summary containing `Hair.pgdraw`, `148 B`
  and both SHA-256 values; auto-saved file reopened shows rev 2 + receipt;
  headless Body-tab draw with fields/summary populated; `../` outside path
  rejected atomically at rev 2; Clear groom rev 3 auto-saved; legacy
  PersonaMcpSession untouched.
- All prior 13-command, face-pose/rights (round 26), placement (round 22) and
  whole-state undo (round 23) tests remain unchanged and pass.

Round-26 tests (preserved):

- `super_persona_session::tests::character_face_pose_and_rights_ledger_commands_round_trip_with_validation`
  — both commands error without an attached document; attach → SetCharacterFacePose
  Smile (changed `character`, document revision 0→1, real 263 weights) → Blink →
  identical set is a revision with no changed components/document bump →
  clear → no-op clear; malformed rights JSON and a key/asset_id mismatch are
  rejected atomically (revision unchanged); valid ledger JSON → record stored;
  clear; missing path read error; from-path set; save/reopen keeps the ledger
  and no face pose.
- `persona_studio::tests::studio_super_persona_face_pose_and_rights_ledger_ui_roundtrips_headlessly`
  — panel path: Smile pose rev 2, rights ledger inline JSON rev 3 with summary
  text (`1 record(s)`, `assets/hero.glb`), headless Body-tab draw with the
  ComboBox/ledger field/summaries, invalid JSON rejected at rev 3, clear → rev
  4, rights ledger from file path → rev 5, clear pose → rev 6, clear ledger →
  rev 7, legacy PersonaMcpSession untouched, reload has both cleared.
- All previous 13-command tests, the 128-control body registry test and the
  round-22 placement / round-23 whole-state undo tests remain unchanged and pass.

Round-23 tests (preserved):

- `super_persona_session::tests::general_undo_redo_restores_every_program_field_and_survives_reopen`
  — commands across all editable fields: SetTitle → ReplaceLook (look None →
  Some) → AttachCharacterDocument → SetCharacterControls → SetBodyControls →
  PublishBodyControlsToCharacterDocument → SetHumanoitMacro →
  ResetHumanoitMacro → PublishHumanoitMacroToCharacterDocument →
  ClearCharacterDocument. Undo 10 times (revisions 11–20) checking
  `editable_state()` equals each prior snapshot exactly (title initial,
  look None, no document, no body/macro); redo 10 times (revisions 21–30) back
  to the final state; save/reopen reads revision 30 with the expected
  title/look/body/macro and no document; a reopened session undoes to revision
  31 and matches the state before the last command.
- `super_persona_session::tests::general_undo_refuses_a_stale_file_and_leaves_state_and_bytes_unchanged`
  — after another writer advances the file (rev 1→2), `undo()` returns a
  stale-revision error, leaves session state/revision and the file bytes
  unchanged, and keeps the history entry.
- The older body-control undo/redo test was updated for the new ledger record:
  undo now records `SuperPersonaChange::Undo { undone_revision: 3 }` with actor
  `undo` (previously a SetBodyControls Command with the studio actor); its
  revision sequence, restored values, reload and redo checks are unchanged.

Round-22 tests (preserved):

- `super_persona_session::tests::scene_placement_command_pins_the_attached_character_document_revision`
  — no document → error; after attach the command is `EditorCommand::InsertNode`
  with `persona_document = "Hero.persona.json"` and
  `persona_document_revision = 0`; building leaves the `IrScene` unchanged and
  the program snapshot/revision identical; a document outside the scene folder
  is rejected; clearing the document clears the recorded path.
- `persona_studio::tests::studio_super_persona_scene_placement_is_editor_command_and_keeps_character_state`
  — full Studio path: pending flag set by the button, consumed by
  `consume_super_persona_scene_placement`, inserted via `execute_command`
  (`command_history_count` 0→1), node props/position/scale/groups and
  `is_person`; reference resolves to the exact attached CharacterDocument;
  `.fscn` save/reopen keeps the refs; program snapshot/history, attached
  document snapshot and document bytes are identical before/after placement and
  after undo/redo; undo removes the node and redo restores it; an unpublished
  in-memory document revision is refused with "is not published".

Round-15 tests (preserved):

- `super_persona_session::tests::humanoit_macro_commands_cover_set_reset_clear_publish_and_validation`
  — set from a valid `foreplay.persona.humanoit-body-macro/1` file (revision 1,
  changed `humanoit_macro`, overrides `frame=50`, `height=180`; the 128
  `body_controls` state stays absent); wrong schema, malformed JSON,
  out-of-range `frame=150` and missing path are rejected with no revision;
  reset → revision 2 (0 overrides, height 173); publish before a document is
  attached errors; set again → rev 3, attach CharacterDocument → rev 4, body
  control → rev 5, publish → rev 6 (document revision 1 with the macro,
  `body_controls` document field untouched, program body control stays 4.0);
  clear → rev 7 (program macro absent, document copy persists); publish again
  errors; save/reload keeps the document macro and the body controls.
- `persona_studio::tests::studio_super_persona_humanoit_macro_ui_roundtrips_and_draws_headlessly`
  — panel path: field set, set → revision 1 and summary text (`2 override(s)`,
  `frame=50`, `height=180`), attach → rev 2, publish → rev 3 (document macro
  attached, document revision 1), headless Body-tab draw with the macro block
  and filtered registry, reset → rev 4 (0 overrides summary), bad schema /
  missing path errors leave rev 4 unchanged, clear → rev 5 (document copy
  persists), legacy `PersonaMcpSession` untouched, reload revision 5.
- Existing command coverage test, ReplaceLook tests, 128-control registry
  coverage and all earlier round tests are preserved and pass.

Round-11 tests (preserved):

- `super_persona_session::tests::replace_look_from_path_rejects_missing_invalid_and_bad_schema_files`
  — missing path → `could not read look JSON` error, malformed JSON →
  `could not parse look JSON`, wrong schema tag → schema error, valid schema
  with missing required fields → parse error; all leave revision 0 and no look.
  A valid fixture path then commits revision 1 with `changed: ["look"]`.
- `super_persona_session::tests::program_commands_cover_title_character_document_controls_and_publish`
  (the existing 9-command coverage test) now ends with `ReplaceLook` via
  `replace_look_from_path` at revision 9 and reloads the saved look.
- `persona_studio::tests::studio_super_persona_replace_look_path_accepts_valid_and_rejects_bad_schema`
  — panel UI path: valid typed look JSON → revision 1, summary fields
  (`FixtureCharacter`, schema), status text `changed: look`, headless draw with
  the Look JSON row; bad schema, incomplete JSON and missing path all fail with
  revision still 1 and the original look intact; legacy session untouched;
  reload sees the look. The valid fixture is
  `crates/foreplay-editor/tests/fixtures/mhpkg_look_valid.json` (the same
  complete `MhpkgLookSpec` fixture used by the `foreplay-persona` look tests).

Round-5 tests (preserved):

- `super_persona_session::tests::program_commands_cover_title_character_document_controls_and_publish`
  — creates a real verified CharacterDocument fixture (minimal GLB), then:
  `SetTitle` receipt rev 1 and whitespace-title rejection; missing-path
  `CharacterDocument::open` error with no revision; attach rev 2; character
  controls JSON rev 3 (character revision advances 0→1); malformed JSON and an
  invalid key leave revision unchanged; body control rev 4;
  `PublishBodyControlsToCharacterDocument` rev 5 (embedded document revision
  1→2 and its `body_controls` holds `proportions.height = 5.0`);
  `ClearCharacterDocument` rev 6; publish without a document errors; save +
  reload checks title/body controls/no document; `ClearBodyControls` rev 7 and
  the body-control undo stack restores rev 8.
- `persona_studio::tests::studio_super_persona_project_command_ui_roundtrips_and_draws_headlessly`
  — panel-level run of the same path: title field filled on open, SetTitle,
  attach document path, SetCharacterControls from the JSON field, body control,
  publish, headless draw of the whole section (project-command block + filtered
  registry), clear document, clear body controls, legacy `PersonaMcpSession`
  untouched, reload revision 7 with chosen title.
- Round-4 tests preserved: registry coverage/filter
  (`super_persona_body_surface_covers_every_registry_control_by_group`), panel
  undo/redo isolation
  (`studio_super_persona_panel_undo_redo_use_revision_ledger_not_live_session`),
  multi-control session undo/redo/reload, symmetry policy, single-control
  receipt/idempotency, stale rejection, reset-is-a-new-revision, and the
  MHR-preview tests added by the preview slice.

## Files changed (round 32)

- `crates/foreplay-editor/src/super_persona_session.rs`: `animation_clips()`,
  `animation_clip(name)`, `set_character_animation_clip(name)`,
  `clear_character_animation_clip(name)`, `identity_sculpt()`,
  `set_identity_sculpt_json(src)`, `set_identity_sculpt_from_path(path)`,
  `provider_job_ledger()`, `begin_provider_job_submission_json(ledger, id,
  request)`, `begin_provider_job_submission_from_path(path, id, request)`,
  plus the animated-document fixture, provider-ledger fixture and session test.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_animation_clip_input`, `super_persona_identity_sculpt_input`,
  `super_persona_provider_ledger_input`,
  `super_persona_provider_job_id_input`,
  `super_persona_provider_request_input` fields; panel methods for animation
  set/clear, identity sculpt and provider job submission; summaries
  `animation_clip_summary`, `identity_sculpt_summary`,
  `provider_job_ledger_summary`; three new UI blocks; headless panel test +
  animated-document fixture.
- `docs/persona/studio-super-persona-adoption.md` (this file).
- No harness/super-persona core edits.

## Files changed (round 30)

- `crates/foreplay-editor/src/super_persona_session.rs`:
  `character_garments()`, `character_garment(id)`, `set_character_garment(id,
  glb_relative_path)` (relative path resolved against the recorded document
  file; `CharacterDocument::validated_garment_attachment`; program
  `SetCharacterGarment`), `clear_character_garment(id)`; garment GLB fixture
  + session test.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_garment_id_input` / `super_persona_garment_glb_input` fields,
  `set_super_persona_character_garment` /
  `clear_super_persona_character_garment` panel methods,
  `character_garment_summary`, the "Character garments (.glb)" UI block
  (id + path fields, Set validated garment / Clear garment, receipt summary),
  and the headless panel test.
- `docs/persona/studio-super-persona-adoption.md` (this file).
- No harness/super-persona core edits.

## Files changed (round 27)

- `crates/foreplay-editor/src/super_persona_session.rs`:
  `character_authored_groom()`, `set_character_authored_groom(binding, curves)`
  (relative paths resolved against the recorded document file, validated via
  `CharacterDocument::validated_authored_groom`, program
  `SetCharacterAuthoredGroom`), `clear_character_authored_groom`, plus the
  session test and groom packet fixture.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_groom_binding_input` / `super_persona_groom_curves_input`
  fields, `set_super_persona_character_authored_groom` /
  `clear_super_persona_character_authored_groom` panel methods,
  `character_authored_groom_summary`, the "Character authored groom
  (.pgbind / .pgdraw)" UI block (two fields, Set validated groom / Clear groom,
  hash/byte summary), and the headless panel test.
- `docs/persona/studio-super-persona-adoption.md` (this file).
- No harness/super-persona core edits.

## Files changed (round 26)

- `crates/foreplay-editor/src/super_persona_session.rs`:
  `character_face_pose()`, `character_rights_ledger()`,
  `set_character_face_pose`, `clear_character_face_pose`,
  `set_character_rights_ledger_json`, `set_character_rights_ledger_from_path`,
  `clear_character_rights_ledger`, plus the session test.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_rights_ledger_input` field, panel methods for the four new
  commands, `character_rights_ledger_summary`, the "Character face pose and
  rights ledger" UI block (ComboBox of `CharacterFacePose::ALL`, rights ledger
  path-or-inline JSON field, summaries), and the headless panel test.
- `docs/persona/studio-super-persona-adoption.md` (this file).
- No harness/super-persona core edits.

## Files changed (round 23)

- `crates/foreplay-editor/src/super_persona_session.rs`: undo/redo stacks are
  now `Vec<SuperPersonaEditableState>` (whole editable state); seeded from
  ledger `before` states; `apply_at` records any changed full state;
  `editable_state()`; `restore_editable_state()` commits a snapshot as a new
  `Undo` ledger revision through the program's own validation, publication lock
  and freshness re-check, then reopens the file; `undo`/`redo` use it; new
  tests; old test record assertions updated.
- `docs/persona/studio-super-persona-adoption.md` (this file).
- No harness/super-persona core edits this round.

## Files changed (round 22)

- `crates/foreplay-editor/src/super_persona_session.rs`: recorded attached
  CharacterDocument path (`character_document_path()`,
  `can_place_character_in_scene()`), pure `scene_placement_command()` builder
  returning `EditorCommand::InsertNode` with the existing
  `persona_document` / `persona_document_revision` refs, `EditorCommand` import,
  session placement test.
- `crates/foreplay-editor/src/persona_studio.rs`: `super_persona_place_pending`
  flag, "Place pinned CharacterDocument in scene" button,
  `consume_super_persona_scene_placement(app)` dispatcher and placement
  invariant test.
- `crates/foreplay-editor/src/worldcraft/persona_sandbox.rs`: existing
  `DOCUMENT` / `DOCUMENT_REVISION` property-name constants made `pub(crate)` for
  reuse (no behaviour change).
- `crates/foreplay-editor/src/tabs/mod.rs`: PersonaStudio tab viewer calls the
  placement dispatcher right after the panel draw.
- `docs/persona/studio-super-persona-adoption.md` (this file).

## Files changed (round 15)

- `crates/foreplay-editor/src/super_persona_session.rs`: `humanoit_macro()`
  getter, `set_humanoit_macro_json`, `set_humanoit_macro_from_path`,
  `reset_humanoit_macro`, `clear_humanoit_macro`,
  `publish_humanoit_macro_to_character_document`; Humanoit macro session test.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_humanoit_macro_input` field, `humanoit_macro_summary` helper,
  panel methods `set_super_persona_humanoit_macro`,
  `reset_super_persona_humanoit_macro`, `clear_super_persona_humanoit_macro`,
  `publish_super_persona_humanoit_macro_to_document`, the **Humanoit macro**
  subsection in the Project commands block, and the headless panel test.
- `docs/persona/studio-super-persona-adoption.md` (this file).

## Files changed (round 11)

- `crates/foreplay-editor/src/super_persona_session.rs`: `replace_look_from_path`
  (read → `MhpkgLookSpec::from_json_str` → `ReplaceLook`), `look()` accessor,
  ReplaceLook session tests, coverage-test extension.
- `crates/foreplay-editor/src/persona_studio.rs`: `super_persona_look_input`
  field, `replace_super_persona_look` panel method, `Look JSON` row + look
  summary line in the Project commands block, ReplaceLook panel/headless test.
- `crates/foreplay-editor/tests/fixtures/mhpkg_look_valid.json`: valid
  `MhpkgLookSpec` test fixture extracted from the persona look tests.
- `docs/persona/studio-super-persona-adoption.md` (this file).

## Files changed (round 5)

- `crates/foreplay-editor/src/super_persona_session.rs`: `set_title`,
  `attach_character_document`, `clear_character_document`,
  `set_character_controls_json`,
  `publish_body_controls_to_character_document` (now dispatches
  `PublishBodyControlsToCharacterDocument`), `clear_body_controls`; new
  CharacterDocument fixture + session test.
- `crates/foreplay-editor/src/persona_studio.rs`:
  `super_persona_title_input` / `super_persona_character_document_input` /
  `super_persona_character_controls_json` fields and init, title sync on open,
  panel methods for the new commands,
  `draw_super_persona_project_commands` called inside the Body-tab Super
  Persona section, and the new headless panel test.
- `docs/persona/studio-super-persona-adoption.md` (this file).

(From earlier rounds: the `super_persona_session` module export in `lib.rs`, the
registry-driven 128-control body section, and the symmetry checkbox. Round 23
generalised the former body-only undo/redo to whole editable state.)


## Round 51 — G7-1 scene/reload LOD reference

`scene_placement_command` also writes the placed node's selected-LOD scene
reference, `persona_lod_tier` (`HeroLod0` / `NearLod1` / `CrowdLod2` /
`ImpostorLod3`), from `SuperPersonaSession::selected_lod()` /
`set_selected_lod(PersonaLodTier)`. Player's `PortablePersonaScene::load` seeds
`PersonaInstance.lod_tier` from that property (absent = `HeroLod0`; unknown is
a load error). The checked-in end-to-end test
`crates/foreplay-editor/tests/g7_scene_reload_integrity.rs` covers place →
save → reopen → delete → undo → character-digest/LOD/state verification →
Player reload. See [g7-1-scene-reload-round51.md](g7-1-scene-reload-round51.md).
G7 gate state is unchanged (round-50 receipt FAIL 0/4); this is G7-1 component
evidence only.


## Round 53 — G7-3 Studio-visible undo after an agent/MCP edit

After an MCP edit made on the persisted selection (`super_persona_set_title`
with `path` omitted), an already-open Studio session sees `stale revision` and
keeps its old state. The new **Reload from disk** button
(`PersonaStudioPanel::reload_super_persona_project()`) reopens the project from
disk, rebuilds the whole-state undo stack from the revision ledger and shows
the agent revision; `Undo (Super Persona)` then commits the revert as a new
revision and auto-saves. Checked-in test:
`crates/foreplay-editor/tests/g7_3_studio_undo_agent_edit.rs`. See
[g7-3-studio-undo-round53.md](g7-3-studio-undo-round53.md). G7-3 still needs
the SuperPersona OSC bridge for a gate pass.
