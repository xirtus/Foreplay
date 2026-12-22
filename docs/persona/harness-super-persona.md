# Harness / MCP Super Persona program surface

Status: additive round-52 surface. `foreplay-harness` advertises **36
`super_persona_*` tools**: the 30 command/show/save/undo tools cover all
twenty-five current `SuperPersonaProgram` commands, and six additional
read/session/export tools cover provider-job status, export-gate
(publish-readiness) status, a real staged `export_revision_package` publish
flow, and selected-character/revision selection state. `path` is optional on
every path-taking tool: omitting it uses the selected snapshot's project path.
The `super-persona program-*` CLI remains 28 subcommands covering all
twenty-five commands (plus show/undo and the single-body-control convenience).
`foreplay-harness` now depends on
`super-persona` (MPL-2.0) and exposes the revisioned
`SuperPersonaProgram` through JSON-RPC and MCP tools. The legacy
`persona_inspect` / `persona_command` surface
(`PersonaMcpSession` / `PersonaToolCommand`) is unchanged and still owns its
separate in-memory session state. The two surfaces do not share state.

Implementation: [`crates/foreplay-harness/src/super_persona_mcp.rs`](../../crates/foreplay-harness/src/super_persona_mcp.rs),
registered in [`crates/foreplay-harness/src/rpc.rs`](../../crates/foreplay-harness/src/rpc.rs).
Shared program semantics live in [`crates/super-persona/src/program.rs`](../../crates/super-persona/src/program.rs).

## Transport and methods

Every method below is available both as:

- a direct JSON-RPC method (`method: "super_persona_show"`), with the optional
  `foreplay/` prefix accepted (`method: "foreplay/super_persona_show"`), and
- an MCP tool advertised by `tools/list` under the bare name and callable via
  `tools/call` (`{"name": "super_persona_show", "arguments": {...}}`).

`tools/list` advertises these 36 tools:

| Method | Required params | Optional params |
| --- | --- | --- |
| `super_persona_show` | — | — |
| `super_persona_set_title` | `expected_revision`, `title` | `actor`, `request_id` |
| `super_persona_replace_look` | `expected_revision`, `look` | `actor`, `request_id` |
| `super_persona_set_body_control` | `expected_revision`, `control`, `value` | `actor`, `request_id` |
| `super_persona_set_body_controls` | `expected_revision`, `controls` | `actor`, `request_id` |
| `super_persona_reset_body_controls` | `expected_revision` | `actor`, `request_id` |
| `super_persona_clear_body_controls` | `expected_revision` | `actor`, `request_id` |
| `super_persona_attach_character_document` | `expected_revision`, `character_document_path` | `actor`, `request_id` |
| `super_persona_set_character_control` | `expected_revision`, `control`, `value` | `actor`, `request_id` |
| `super_persona_set_character_controls` | `expected_revision`, `controls` | `actor`, `request_id` |
| `super_persona_clear_character_document` | `expected_revision` | `actor`, `request_id` |
| `super_persona_publish_body_controls_to_character_document` | `expected_revision` | `actor`, `request_id` |
| `super_persona_set_humanoit_macro` | `expected_revision`, `state` | `actor`, `request_id` |
| `super_persona_reset_humanoit_macro` | `expected_revision` | `actor`, `request_id` |
| `super_persona_clear_humanoit_macro` | `expected_revision` | `actor`, `request_id` |
| `super_persona_publish_humanoit_macro_to_character_document` | `expected_revision` | `actor`, `request_id` |
| `super_persona_set_character_face_pose` | `expected_revision`, `pose` | `actor`, `request_id` |
| `super_persona_clear_character_face_pose` | `expected_revision` | `actor`, `request_id` |
| `super_persona_set_character_rights_ledger` | `expected_revision`, `ledger` | `actor`, `request_id` |
| `super_persona_clear_character_rights_ledger` | `expected_revision` | `actor`, `request_id` |
| `super_persona_set_character_authored_groom` | `expected_revision`, `groom` | `actor`, `request_id` |
| `super_persona_clear_character_authored_groom` | `expected_revision` | `actor`, `request_id` |
| `super_persona_set_character_garment` | `expected_revision`, `garment` | `actor`, `request_id` |
| `super_persona_clear_character_garment` | `expected_revision`, `garment_id` | `actor`, `request_id` |
| `super_persona_set_character_animation_clip` | `expected_revision`, `clip` | `actor`, `request_id` |
| `super_persona_clear_character_animation_clip` | `expected_revision`, `clip_name` | `actor`, `request_id` |
| `super_persona_set_identity_sculpt` | `expected_revision`, `sculpt` | `actor`, `request_id` |
| `super_persona_begin_provider_job_submission` | `expected_revision`, `ledger`, `job_id`, `exact_request` | `actor`, `request_id` |
| `super_persona_provider_job_status` | `expected_revision` | `job_id` |
| `super_persona_export_gate_status` | `expected_revision`, `known_license_ids` | — |
| `super_persona_export_revision_package` | `expected_revision`, `known_license_ids`, `destination` | `character_document_path` |
| `super_persona_select_character` | `expected_revision` | `character_document_path` |
| `super_persona_get_selection` | — | — |
| `super_persona_clear_selection` | — | — |
| `super_persona_undo` | `expected_revision` | — |
| `super_persona_save` | — | `expected_revision` |

The 30 command/show/save/undo tools cover all twenty-five current
`SuperPersonaCommand` variants plus show/save. The other six are
non-command read/session/export tools: provider-job status, export-gate
status, `export_revision_package` package publish, and select/get/clear
selection. `SetBodyControls` and `SetCharacterControls` each
have a single-control convenience method and a complete-map method; `undo` is
the program's linear undo. The Humanoit 29-control macro state is separate
from the 128-control `body_controls` registry; neither overwrites the other.
Face pose (`CharacterFacePose`), the per-document rights ledger, the authored
groom receipt, validated garment attachments and validated animation clip
receipts are embedded inside the attached `CharacterDocument`; the identity
sculpt and provider-job ledger live on the project state.

Unknown parameters are rejected. Every command, show and status call opens the
saved project with `SuperPersonaProgram::open`; command methods run at most one
typed command through `SuperPersonaProgram::apply` (or `undo`) and save the
whole project, including its revision and append-only `edit_log`, through
`SuperPersonaProgram::save`. Status calls never write the project. Selection
tools write only the harness selection metadata (optionally a JSON selection
state file) and never the SuperPersonaProgram or project bytes. No command
edits project JSON directly, and no open program is cached between requests —
the saved project file is the source of truth.

Successful responses are deterministic JSON with `success: true`. Mutating
methods return the program's original `CommitReceipt` plus a compact
`ProgramSummary` (`schema`, `project_id`, `revision`, `parent_revision`,
`title`, `look`, `body_controls`, `body_control_override_count`,
`humanoit_macro`, `humanoit_macro_override_count`, `character_document`,
`history_len`).

### Common parameter rules

- `path`: optional absolute path to a saved project directory (which must
  contain `super-persona.project.json`) or a `.json` project file. When
  omitted, the persistent selection snapshot's canonical `project_path` is the
  default target; missing both `path` and selection is an invalid-params
  error. Explicit paths still override selection. See path limits below.
- `expected_revision`: required non-negative integer for every mutation,
  undo, select and read-only project-status call. It must equal the project
  revision read from disk. A mismatch returns a JSON-RPC `-32602` error whose
  message contains `stale revision: expected <n>, actual <m>`; nothing is
  mutated or written. The error is prefixed with the method name.
- `actor`: optional non-empty string recorded in the receipt/ledger. Defaults
  to `foreplay-harness.mcp`.
- `request_id`: optional non-empty idempotency key for every command method
  above (all except show, undo, save and the six status/selection/export
  tools). Replaying the same command with the same id returns the original
  receipt without creating another revision; reusing an id for a different
  command is rejected. undo, save and the status/selection tools do not accept
  `request_id` or `actor`.
- Errors (validation, stale revision, unknown body control, path denial,
  idempotency conflict, nothing to undo, missing file) are JSON-RPC
  `-32602 Invalid params` responses with a deterministic
  `"<method>: <message>"` string. MCP `tools/call` surfaces them as JSON-RPC
  errors in the same way as the existing persona tools.

Every params snippet below shows `path` explicitly, but it is optional via the
default-target rule above. `super_persona_attach_character_document` remembers
the canonical `character_document_path` for its project; `select_character`
stores it in the selection snapshot (and accepts an explicit
`character_document_path`), so export can use it when omitted. Stale
`expected_revision` checking is unchanged for default-target calls.

### `super_persona_show`

Params: `{ "path": "<abs project dir or .json file>" }`.

Response:

```json
{
  "success": true,
  "path": "<canonical project JSON path>",
  "program": {
    "schema": "foreplay.super-persona/1",
    "project_id": "…",
    "revision": 4,
    "parent_revision": 3,
    "title": "Harness authoring",
    "look": null,
    "body_controls": null,
    "body_control_override_count": 0,
    "character_document": null,
    "history_len": 4
  }
}
```

Read-only (`annotations.readOnlyHint: true` in `tools/list`). It returns the
current editable state summary, not the full edit log or inspection data.

### `super_persona_set_title`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 1,
  "title": "Harness retitled",
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

Applies `SuperPersonaCommand::SetTitle`; the program rejects an empty or
whitespace-only title and titles longer than 200 Unicode scalar values.
Response:

```json
{
  "success": true,
  "path": "<canonical project JSON path>",
  "command": "super_persona_set_title",
  "receipt": {
    "previous_revision": 1,
    "new_revision": 2,
    "actor": "foreplay-harness.mcp",
    "request_id": null,
    "changed_components": ["title"],
    "invalidated_derived": [],
    "evaluation_digest": null,
    "warnings": [],
    "unresolved": [],
    "evidence_id": "<project_id>@2"
  },
  "program": { "…ProgramSummary…": "new revision 2 state" }
}
```

### `super_persona_set_body_control`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 0,
  "control": "build.muscle_mass",
  "value": 0.72,
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`control` is a canonical dotted `BodyControlRegistry` name (the same names as
the CLI's `program-set-body-control`). `value` is a finite number validated
against that control's registry range. The current sparse body-control state
(or an empty `BodyControlState::new()` when none is attached) is copied, the
one control is set through `BodyControlState::set`, and the complete state is
committed as one `SuperPersonaCommand::SetBodyControls`. For an idempotent
retry the state is rebuilt from the ledger entry's `before.body_controls`, so
a replay after later revisions still matches the original command.
Response is the common mutation response with
`command: "super_persona_set_body_control"` and `changed_components` including
`body_controls` when the state changed.

### `super_persona_set_body_controls`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 0,
  "controls": {"build.muscle_mass": 0.5, "build.body_fat": 0.3},
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`controls` accepts either a bare object mapping canonical body-control names
to numbers (starting from `BodyControlState::new()`) or a serialized
`BodyControlState` object (`schema`, `symmetry`, `values`), parsed with
`super_persona::program_cli::parse_body_controls_json`. The parsed state is
validated and committed as one `SetBodyControls` command. Response is the
common mutation response with `command: "super_persona_set_body_controls"`.

### `super_persona_replace_look`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 0,
  "look": { "schema": "foreplay.mhpkg-look/1", "...": "complete MhpkgLookSpec" },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`look` is deserialized into the typed
`foreplay_persona::mhpkg_look::MhpkgLookSpec` before the program validates its
schema (`foreplay.mhpkg-look/1`); malformed or incomplete objects fail with
`invalid look specification: ...`. The typed look is committed as
`SuperPersonaCommand::ReplaceLook`, stored verbatim, and persisted. Response is
the common mutation response with `command: "super_persona_replace_look"`
(`changed_components` includes `look`).

### `super_persona_reset_body_controls`

Params: `{ "path": "<abs path>", "expected_revision": 5 }` plus optional
`actor` and `request_id`.

Applies `SuperPersonaCommand::ResetBodyControls`: keeps a body-control
snapshot attached but resets it to the canonical all-neutral, linked
`BodyControlState::new()`, so `body_control_override_count` becomes 0. It does
not touch the character document. Response is the common mutation response.

### `super_persona_clear_body_controls`

Params: `{ "path": "<abs path>", "expected_revision": 6 }` plus optional
`actor` and `request_id`.

Applies `SuperPersonaCommand::ClearBodyControls`: removes the program-level
body-control snapshot (`body_controls: null` in the summary). It does not
touch the character document. Response is the common mutation response.

### `super_persona_attach_character_document`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 0,
  "character_document_path": "<abs path>/Hero.persona.json",
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`character_document_path` must be an absolute `.persona.json` file inside an
allowed root. The harness canonicalizes and confines that path, then loads and
validates the document with `CharacterDocument::open`, never by trusting raw
JSON: `open` checks the document schema, provenance, control map, and source
GLB receipt, and requires the source GLB to resolve under the document's
directory. The validated snapshot is committed as
`SuperPersonaCommand::AttachCharacterDocument` and saved with the program.
Response is the common mutation response with
`command: "super_persona_attach_character_document"` and
`changed_components` including `character`.

### `super_persona_set_character_control`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 1,
  "control": "body/preset/build",
  "value": -0.4,
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

Copies the attached `CharacterDocument`'s complete current control map (or,
for an idempotent replay, the ledger entry's pre-command document controls),
inserts/sets one control, then commits the complete map as
`SuperPersonaCommand::SetCharacterControls`. A document must be attached or
the program rejects the command. Character control names and finite values are
validated by `CharacterDocument` (for example `body/preset/build` and
`face/blink_both`). Response is the common mutation response with
`command: "super_persona_set_character_control"`.

### `super_persona_set_character_controls`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 2,
  "controls": {"body/preset/build": 0.5, "face/blink_both": 0.25},
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`controls` is a complete replacement map of `String -> finite f32` character
controls (not merged with the current map). Missing, non-object, non-finite or
invalid control names fail validation before mutation. The map is committed
as one `SuperPersonaCommand::SetCharacterControls` and persisted. Response is
the common mutation response with
`command: "super_persona_set_character_controls"`.

### `super_persona_clear_character_document`

Params: `{ "path": "<abs path>", "expected_revision": 7 }` plus optional
`actor` and `request_id`.

Applies `SuperPersonaCommand::ClearCharacterDocument`: removes the attached
character document snapshot (its source receipt and controls) while leaving
program-level body controls untouched. Response is the common mutation
response.

### `super_persona_publish_body_controls_to_character_document`

Params: `{ "path": "<abs path>", "expected_revision": 4 }` plus optional
`actor` and `request_id`.

Calls `SuperPersonaProgram::publish_body_controls_to_character_document`
(equivalent to applying
`SuperPersonaCommand::PublishBodyControlsToCharacterDocument`): requires both
an attached character document and a program-level body-control snapshot,
copies the body controls into the embedded document's own `body_controls`
(advancing its embedded revision when the content changes), leaves
`project.body_controls` unchanged, and persists the project. Response is the
common mutation response with
`command: "super_persona_publish_body_controls_to_character_document"`.

### `super_persona_set_humanoit_macro`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 1,
  "state": {
    "schema": "foreplay.persona.humanoit-body-macro/1",
    "values": {"frame": 40.0}
  },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`state` is either a serialized
`foreplay_persona::humanoit_macro::HumanoitMacroState` object (`schema`
defaults to `foreplay.persona.humanoit-body-macro/1` with a sparse `values`
map) or a bare map of plain upstream Humanoit ids (`height`, `frame`,
`muscle`, `shoulders`, ...) to finite numbers. It is parsed with the shared
`program_cli::parse_humanoit_macro_json` used by the CLI. Unknown ids, unknown
fields, non-finite values and out-of-range values (`height` 145..210, the rest
-100..100) are rejected before mutation with
`invalid humanoit macro state: ...`. The typed state is committed as one
`SuperPersonaCommand::SetHumanoitMacro` and persisted. `changed_components`
includes `humanoit_macro`. This state is deliberately separate from the
128-control `body_controls` snapshot (setting it leaves `body_controls`
untouched).

### `super_persona_reset_humanoit_macro`

Params: `{ "path": "<abs path>", "expected_revision": 2 }` plus optional
`actor` and `request_id`.

Applies `SuperPersonaCommand::ResetHumanoitMacro`: keeps a Humanoit macro
snapshot attached but resets it to upstream defaults (`height = 173`, all
other values 0), so `humanoit_macro_override_count` becomes 0. It does not
touch `body_controls` or the character document. Response is the common
mutation response.

### `super_persona_clear_humanoit_macro`

Params: `{ "path": "<abs path>", "expected_revision": 3 }` plus optional
`actor` and `request_id`.

Applies `SuperPersonaCommand::ClearHumanoitMacro`: removes the program-level
Humanoit macro snapshot (`humanoit_macro: null` in the summary). It does not
touch `body_controls` or the character document. Response is the common
mutation response.

### `super_persona_publish_humanoit_macro_to_character_document`

Params: `{ "path": "<abs path>", "expected_revision": 4 }` plus optional
`actor` and `request_id`.

Calls `SuperPersonaProgram::publish_humanoit_macro_to_character_document`
(equivalent to applying
`SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument`): requires both
an attached character document and a program-level Humanoit macro snapshot,
copies the macro snapshot into the embedded document's own `humanoit_macro`
(advancing its embedded revision when the content changes), leaves the
program-level `humanoit_macro`, `body_controls` and legacy control map
untouched, and persists the project. Response is the common mutation response
with
`command: "super_persona_publish_humanoit_macro_to_character_document"`.

### `super_persona_set_character_face_pose`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 1,
  "pose": "smile",
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`pose` is a typed `CharacterFacePose` string, one of `neutral`, `blink`,
`smile`, or `jaw_open`. It is parsed with the enum's snake_case serde
implementation and unknown values fail with
`invalid character face pose: ...` before any mutation. The command requires an
attached character document and applies `SetCharacterFacePose` through
`CharacterDocument::with_revised_face_pose`; it leaves controls, body
controls, macros, look, and the rights ledger untouched. The embedded
document's revision advances only when the preset changes. Response is the
common mutation response with `changed_components` including `character`.

### `super_persona_clear_character_face_pose`

Params: `{ "path": "<abs path>", "expected_revision": 2 }` plus optional
`actor` and `request_id`.

Applies `ClearCharacterFacePose` to the attached `CharacterDocument` (requires
the document). Clearing when no preset is attached is an accepted program
revision with no changed components. Response is the common mutation response.

### `super_persona_set_character_rights_ledger`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 3,
  "ledger": {
    "entries": {
      "assets/hero.glb": {
        "asset_id": "assets/hero.glb",
        "license_id": "LicenseRef-Foreplay-Original",
        "redistribution": "redistributable",
        "notice_id": null,
        "consent_id": null
      }
    }
  },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`ledger` is parsed by a strict canonical-serialized `RightsLedger` parser
(`parse_rights_ledger_json`): the object must contain only `entries`; each map
entry must be an object whose key equals its `asset_id`; only `asset_id`
(required string), `license_id`, `redistribution` (`redistributable`,
`user-project-only`, or `unknown`), `notice_id`, and `consent_id` fields are
allowed. Unknown top-level or record fields, key/record mismatches, malformed
asset ids (empty/whitespace, over 512 bytes, control characters), unknown
redistribution classes, and invalid licence-id JSON types are rejected before
apply with a `rights ledger` / `invalid rights ledger JSON` error. A missing
or unknown licence is valid ledger data here (it is stored); the export
precondition refuses it later. Requires an attached character document and
applies `SetCharacterRightsLedger`; the embedded document revision advances
only when the ledger changes. Response is the common mutation response with
`changed_components` including `character`.

### `super_persona_clear_character_rights_ledger`

Params: `{ "path": "<abs path>", "expected_revision": 4 }` plus optional
`actor` and `request_id`.

Applies `ClearCharacterRightsLedger` to the attached `CharacterDocument`
(requires the document). A no-op clear is an accepted program revision with
no changed components. Response is the common mutation response.

### `super_persona_set_character_authored_groom`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 5,
  "groom": {
    "binding": {"relative_path": "Hair.pgbind", "sha256": "…", "bytes": 81},
    "curves": {"relative_path": "Hair.pgdraw", "sha256": "…", "bytes": 216},
    "source_sha256": "…",
    "source_bytes": 104
  },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`groom` is parsed into the typed `CharacterGroomReceipt` (`GroomReceipt`,
re-exported by `super-persona`), whose receipt and nested `binding`/`curves`
payloads deny unknown fields via serde. The program re-validates portable
relative paths, byte bounds, digests and the recorded `source_sha256` /
`source_bytes` binding against the attached document's source before commit
(a source mismatch is rejected atomically as a determinism error). Requires an
attached character document; appends `SetCharacterAuthoredGroom`; an identical
receipt is an accepted revision with no changed components. Response is the
common mutation response with `changed_components` including `character`.

### `super_persona_clear_character_authored_groom`

Params: `{ "path": "<abs path>", "expected_revision": 6 }` plus optional
`actor` and `request_id`.

Applies `ClearCharacterAuthoredGroom` to the attached `CharacterDocument`
(requires the document). Sidecar files on disk are not deleted; a no-op clear
is an accepted program revision with no changed components. Response is the
common mutation response with `command:
"super_persona_clear_character_authored_groom"`.

### `super_persona_set_character_garment`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 7,
  "garment": {
    "garment_id": "outfit_top",
    "relative_path": "Outfits/Top.glb",
    "sha256": "…",
    "bytes": 2048
  },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`garment` is parsed as a typed `CharacterGarmentAttachment` (serde
`deny_unknown_fields`) and validated before apply: garment ids are 1..=128
ASCII letters/digits/`.`/`_`/`-`; `relative_path` is a portable `.glb` path
under the document folder; `sha256` is 64 lowercase hex characters; `bytes`
is 20..=64 MiB. The program re-validates the attachment against the attached
CharacterDocument (including the `validated_garment_attachment` GLB sidecar
rules) and applies `SetCharacterGarment`, which inserts or replaces the named
garment map entry. Requires an attached character document. Response is the
common mutation response with `changed_components` including `character`.

### `super_persona_clear_character_garment`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 8,
  "garment_id": "outfit_top",
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

Applies `ClearCharacterGarment` to the attached `CharacterDocument` and
removes the named garment entry; it does not delete the GLB sidecar from disk.
An unknown `garment_id` is a validation error (`garment '…' is not attached`),
not a no-op. Response is the common mutation response with
`command: "super_persona_clear_character_garment"`.

### `super_persona_set_character_animation_clip`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 9,
  "clip": {
    "clip_name": "Walk",
    "source_sha256": "…",
    "source_bytes": 1024,
    "clip_sha256": "…",
    "channels": 1,
    "samplers": 1
  },
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`clip` is parsed as a typed `CharacterAnimationClip` (serde
`deny_unknown_fields`) and structurally validated before apply. The program
re-validates the source digest/byte binding and clip definition, then applies
`SetCharacterAnimationClip` (requires an attached CharacterDocument). Response
is the common mutation response with `changed_components` including
`character`.

### `super_persona_clear_character_animation_clip`

Params: `{ "path": "<abs path>", "expected_revision": 10, "clip_name": "Walk" }`
plus optional `actor` and `request_id`.

Applies `ClearCharacterAnimationClip` to the attached CharacterDocument. An
unknown `clip_name` is a validation error (`animation clip '…' is not
attached`), not a no-op. Response is the common mutation response with
`command: "super_persona_clear_character_animation_clip"`.

### `super_persona_set_identity_sculpt`

Params: `{ "path": "<abs path>", "expected_revision": 11, "sculpt": { ... } }`
plus optional `actor` and `request_id`.

`sculpt` is a typed `SuperPersonaIdentitySculpt` JSON object with exactly
`rest`, `triangles`, `sculpt_positions` and `sculpt_triangles` (arrays of
three-number vertex arrays / three-index triangle arrays). Unknown fields are
rejected; the four arrays are checked through
`SuperPersonaProgram::validate_identity_sculpt_topology` before apply. A
wrong-topology sculpt fails atomically and leaves the saved bytes unchanged.
Success applies `SetIdentitySculpt` and reports `identity_sculpt` in
`changed_components`; undo restores the previous snapshot.

### `super_persona_begin_provider_job_submission`

Params:

```json
{
  "path": "<abs path>",
  "expected_revision": 12,
  "ledger": {"jobs": {"job-1": {"request": {"provider": "meshy", "operation": "generate", "project": "…", "payload_digest": "…", "estimate": {"units": 1, "unit_name": "credits"}}, "state": {"state": "approved"}}}},
  "job_id": "job-1",
  "exact_request": [112, 114, 111, 118, 105, 100, 101, 114],
  "actor": "optional actor",
  "request_id": "optional idempotency key"
}
```

`ledger` is a strict serialized `ProviderJobLedger`: the parser rejects
unknown fields at the ledger, job, request, estimate, state and artifact
levels, unknown job states, and malformed request identifiers/digests.
`exact_request` is a JSON byte array (integers 0..=255), not a string. The
program requires the named job to be in `Approved` state; draft or later states
return a typed `JobNotApproved` error. The exact request bytes must hash to the
job's `payload_digest`; on success `BeginProviderJobSubmission` advances the
stored ledger's job to `Submitting` and reports `provider_job_ledger` in
`changed_components`. The ledger participates in project revisions and
undo/reopen. There is no separate approve-submission RPC tool; the caller
supplies the approved ledger.

### `super_persona_provider_job_status`

Params: `{ "path": "<abs path>", "expected_revision": 13 }` and optional
`job_id` (non-empty string). Read-only: opens the project, enforces the current
revision, and reports the persisted `provider_job_ledger` without writing.

Response fields: `success`, `path`, `project_id`, `revision`,
`ledger_present`, `job_count`, `requested_job_id`, and `jobs`. Each job is
`{job_id, state_name, state, review_digest, request}` where `state` is the
typed `ProviderJobState` JSON and `state_name` is one of draft, approved,
submitting, in_progress, output_available, ready, response_ready, failed,
cancelled. With no ledger attached, `ledger_present` is false and `jobs` is
empty; an explicit unknown `job_id` is an error. This is observation only: it
does not call a provider or advance a job.

### `super_persona_export_gate_status`

Params: `{ "path": "<abs path>", "expected_revision": 14, "known_license_ids":
["LicenseRef-..."] }`. `known_license_ids` is an array of non-empty strings
(the caller's recognised licence set). Read-only.

The tool evaluates the real
`SuperPersonaProgram::export_character_document(&RightsPolicy::new(...))`
gate on the saved document snapshot without exporting bytes or writing.
Response fields: `success`, `path`, `project_id`, `revision`,
`document_present`, `ledger_present`, `rights_record_count`,
`known_license_ids`, `allowed`, `publish_ready` (alias of `allowed`),
`export_receipt` (null when denied, otherwise `{revision, canonical_digest,
asset_ids}`), `gate_error`, and `blockers`. Blockers are structured:
`no_character_document`, `no_rights_ledger`, `unknown_license`,
`not_redistributable` (with `asset_id` and licence/redistribution detail), or
a fallback `gate_refused`. This is readiness/publish-gate status only; it
writes nothing. The actual package write is
`super_persona_export_revision_package` below.

### `super_persona_export_revision_package`

Params:

```json
{
  "expected_revision": 16,
  "known_license_ids": ["LicenseRef-..."],
  "destination": "/allowed-root/new-package-folder",
  "character_document_path": "optional /allowed-root/Hero.persona.json"
}
```

`path` is optional (selected default target). `destination` names a
not-yet-existing package folder; its canonical parent must be an allowed root
(a symlink/`..` escape is rejected before staging). `known_license_ids`
follows the same strict non-empty string-array rule as
`super_persona_export_gate_status`. `character_document_path` is optional: when
omitted the selected snapshot's remembered document path is used (from
attach/select, persisted in the selection state), otherwise the call errors
explicitly.

The tool checks `expected_revision` (stale conflict before staging) and then
calls `SuperPersonaProgram::export_revision_package(&policy, &document_path,
&destination)` — the real core staged exporter. It writes the self-contained
package (saved project, embedded CharacterDocument, source GLB and verified
groom/garment sidecars; the manifest is
`super-persona.export.json`) and returns:

- `success`
- `path` / `package_path`: canonical package directory
- `manifest_path`: `<package>/super-persona.export.json`
- `project_path`, `character_document_path`, `revision`, `cleared_asset_ids`,
  `file_count`
- `manifest`: the full `SuperPersonaExportManifest`
- `digests`: `canonical_digest`, `editable_digest`, `provenance_digest`,
  `project_sha256`, `character_document_sha256`,
  `reference_byte_ledger_sha256`

Project bytes/revision are unchanged by export; a failed gate/stale request
leaves the destination absent. Existing destination, rights-gate refusal,
outside-root destination and missing document context are rejected. The core
`load_revision_package` validation is used in tests to prove self-containment.

### `super_persona_select_character`

Params: `{ "path": "<abs path>", "expected_revision": 15 }` with optional
`character_document_path`; `path` may be omitted after a prior selection.
Opens the saved project, enforces the current revision, requires an attached
CharacterDocument and snapshots the selected character/revision locator into
session state. It does not change project bytes or program revision. The
selected object records `project_path` (canonical project file), `project_id`,
`project_revision`, `title`, `character_document_revision`,
`character_source_relative_path`, `character_source_sha256`,
`character_source_bytes` and optional `character_document_path` (remembered
by attach or supplied/retained by select). A stale revision or missing
document rejects before changing the prior selection.

Selection is held in `SuperPersonaMcp` via interior mutability and survives
subsequent tool calls in the same harness session. When a selection state file
is configured (default `HarnessSession`: `FOREPLAY_HARNESS_SUPER_PERSONA_SELECTION_FILE`
if set, otherwise `std::env::temp_dir()/foreplay_harness_super_persona/selection-state.json`;
a `with_allowed_roots` state starts memory-only unless
`set_selection_state_file` is called), the strict `SuperPersonaSelection` JSON
object/null is atomically replaced and lazily reloaded by a new state. The
selection is a snapshot, not an open-program cache: later edits do not
auto-update its recorded revision; reselect with the current revision (or
omit `path` and supply the current `expected_revision`). Omitting `path` on any
SuperPersona tool uses this snapshot's project target; stale revisions still
fail before mutation/write.

### `super_persona_get_selection`

Params: `{}` only. Returns `{success, selected, selection}` with the saved
selection snapshot object or `null`. Reads the configured state file when
present; no project or program mutation.

### `super_persona_clear_selection`

Params: `{}` only. Clears in-memory and configured file selection state;
returns `{success, cleared, selection: null}`. `cleared` is false when there
was no selection; repeated clears are accepted. It never mutates the project.

### `super_persona_undo`

Params: `{ "path": "<abs path>", "expected_revision": 1 }`.

Calls `SuperPersonaProgram::undo(expected_revision)`, which creates the next
revision whose content equals the state before the most recent committed
revision and appends an `Undo` record (never rewriting history). The receipt
records `actor: "undo"` and `request_id: null`, as defined by the program API.
Undoing revision 0 returns a `nothing to undo` validation error. Undo is
single-step and linear: calling undo again right after an undo restores the
state before that undo (there is no separate redo stack). Response is the
common mutation response with `command: "super_persona_undo"`.

### `super_persona_save`

Params: `{ "path": "<abs path>", "expected_revision": 4 }`
(`expected_revision` optional).

Opens and validates the project through the program API. If
`expected_revision` is supplied and differs from the on-disk revision the
call is rejected before writing. Otherwise it calls
`SuperPersonaProgram::save` on the already resolved project file and returns:

```json
{
  "success": true,
  "path": "<canonical project JSON path>",
  "command": "super_persona_save",
  "saved": true,
  "program": { "…ProgramSummary…": "revision 4 state" }
}
```

All mutating methods above already save before returning; `save` is an
explicit revision-checked re-save/checkpoint and never creates a new revision.

## Security / path limits

Allowed roots:

- Default: the harness temp directory `<system temp>/foreplay_harness_super_persona`
  only. Nothing outside it is readable or writable by default.
- Additional roots: `SuperPersonaMcp::add_allowed_root(<existing dir>)`
  (canonicalizes and requires a directory) and, when a `HarnessSession` is
  created, the `FOREPLAY_HARNESS_SUPER_PERSONA_ROOTS` environment variable
  (a platform path list, e.g. `:`-separated on Unix, `;` on Windows; existing
  directories only). Both are additive to the default temp root.
- These are the harness's Super Persona path policy; they do not widen any
  other RPC method's access.

Resolution rules for the project path (in
`SuperPersonaMcp::resolve_project_file`):

1. `path` must be an absolute path; relative paths are rejected.
2. The path is canonicalized, and the canonical path must be inside at least
   one allowed root. `..` and symlink components that resolve outside a root
   are therefore rejected.
3. A directory must contain `super-persona.project.json`; the canonical
   project file is re-checked against the roots. A file path must be a regular
   `.json` file (extension compared case-insensitively) and is re-checked.
4. All reads (`open`) and writes (`save`) use that resolved project file only.
   There is no command to write an arbitrary path, create/rename/delete files,
   or submit raw project JSON.
5. The only write path is `SuperPersonaProgram::save` writing the same
   project file that was opened. Unrecognized methods/params are rejected.

Character attachments have an additional confinement check in
`SuperPersonaMcp::resolve_character_document_path`: the attachment path must
be absolute, canonicalize to a regular file inside an allowed root, and end in
`.persona.json`. That file is then read only through
`CharacterDocument::open`, which verifies the source GLB and requires its
canonical path to stay under the document directory (so the source also stays
inside the allowed root). A source GLB hash mismatch is rejected before the
program is applied; tampered documents never reach `apply`.

Not provided by this surface: a generic `super_persona_command` escape hatch,
a higher-level release approval/notice-consent workflow beyond the real staged
package export (`super_persona_export_revision_package`), provider transport,
draft/approval transitions or workflow commands beyond the lone
`BeginProviderJobSubmission` command (status is readable), or a persistent
open-program session id. All twenty-five current program command variants are
covered by the methods above. `super_persona_show` still reports whatever look
or character_document is already embedded in the project.

## What remains / limitations

- No cross-process file lock: concurrent requests that open the same revision
  can both read it; the program's optimistic-revision check lets only the
  sequential winner commit, and the other is rejected as stale. A true
  two-writer lock/merge is still open, and `SuperPersonaProgram::save` itself
  is a plain file write (not an atomic temp-file rename).
- No undo idempotency: `SuperPersonaProgram::undo` has no request id, so a
  retried undo after a lost response creates another undo revision. The RPC
  surface does not add hidden retry state; callers should re-read `show` and
  pass the current revision. Undo is also single-step/linear rather than a
  walking undo stack: a second undo restores the state before the first undo.
  Multi-step history (and any redo affordance) remains a session/Studio
  concern.
- `super_persona_export_gate_status` is read-only; the separate
  `super_persona_export_revision_package` tool performs the actual staged
  package write through the existing core exporter. There is still no
  higher-level release approval/notice-consent pack, provider transport or
  draft/approval transition beyond `BeginProviderJobSubmission`. Provider job
  status reads the persisted ledger but never calls a provider. All
  twenty-five current typed `SuperPersonaCommand` variants are exposed; the
  method-only `export_character_document` is not a command variant, and an
  arbitrary-command passthrough remains unavailable.
- The legacy sandbox OSC transport in `foreplay-editor`
  (`persona_live_protocol.rs` / `worldcraft/persona_live.rs`) remains a
  separate legacy surface (UDP 17470). The new harness `super_persona_osc`
  endpoint below is distinct: it uses the SuperPersona selection token and
  only exposes `set_title` and `undo` (no general super_persona command OSC
  bridge, no legacy selected-person token sharing).

- Round 53 Studio-visible undo proof: an MCP edit made on the persisted
  selection (path omitted) is observed by an already-open Studio session as a
  stale revision; `PersonaStudioPanel::reload_super_persona_project()` (the
  **Reload from disk** button) reopens the file and rebuilds the undo stack
  from the ledger, and `undo_super_persona()` commits the revert as a new
  revision and auto-saves. See
  [g7-3-studio-undo-round53.md](g7-3-studio-undo-round53.md). This does not add
  the SuperPersona OSC bridge.
- The legacy `persona_inspect` / `persona_command` semantics and session state
  are intentionally unchanged; they do not observe or mutate
  `SuperPersonaProgram` projects.
- Path checks are canonicalize-then-use (no directory-handle ownership), so a
  hostile local writer racing between resolution and save is outside the
  guarantee; roots should be directories controlled by the user/harness.

## SuperPersona OSC endpoint (round 54)

[`super_persona_osc.rs`](../../crates/foreplay-harness/src/super_persona_osc.rs)
adds a minimal UDP loopback OSC transport for the same shared facade and
selection state. `SuperPersonaOscEndpoint::bind_loopback(port)` binds
`127.0.0.1:<port>` (0 = ephemeral; `local_addr()` reports it); the endpoint
owns only a `UdpSocket`. `recv_and_apply(&SuperPersonaMcp)` waits for one
datagram and calls `dispatch` against the same selection snapshot and
`SuperPersonaProgram` CAS/open/apply/save path as JSON-RPC/MCP. No endpoint,
thread or token keeps a second program or selection.

Wire protocol (one typed OSC 1.0 message per UDP datagram; bundles rejected):

- `/super_persona/<target_token>/set_title` — arguments `,is`: int32
  `expected_revision`, string `title`.
- `/super_persona/<target_token>/undo` — arguments `,i`: int32
  `expected_revision`.

`target_token` is returned as `selection_token` by
`super_persona_select_character` and `super_persona_get_selection` (and is
`null` when cleared): `sp1-` plus the first 128 bits of the SHA-256 of the
compact canonical `SuperPersonaSelection` JSON. It covers project path/id/
revision/title, document revision, source receipt and optional document path;
reselecting after a revision/project change yields a new token. The endpoint
also requires a typed `expected_revision` argument: stale revisions reject
through the same `super_persona_set_title` / `super_persona_undo` dispatcher
(`stale revision: expected <n>, actual <m>`), a wrong/old token rejects before
dispatch, and no selection is a clear error. A stale/denied request leaves
project bytes unchanged.

Success returns the canonical dispatcher outcome (including the real
`CommitReceipt` and `ProgramSummary`) plus `transport: "osc"`,
`target_token`, and `osc_command`. Helpers:
`encode_super_persona_set_title`, `encode_super_persona_undo`,
`decode_super_persona_osc_packet`, `dispatch_super_persona_osc_packet`;
one datagram is bounded at 65,535 bytes, OSC argument tags `i/f/d/s/b` are
decoded with strict bounds/padding, and commands accept exact argument shapes.

The UDP loopback test binds an ephemeral loopback port, sends real encoded
datagrams through a `UdpSocket`, applies `set_title` at the selected revision
(rev1→2), shows rev2 via the selected default target, rejects a stale
`expected_revision` 1 with unchanged bytes, reselects at rev2 to obtain a new
token and rejects the old token, then performs OSC `undo` at rev2→3 and
reopens the project at the restored title. Run:
`cargo test --offline --locked -p foreplay-harness --lib super_persona_osc`.

## Tests

- `crates/foreplay-harness/src/super_persona_mcp.rs` unit tests: outside-root
  and relative-path rejection, symlink escape rejection, unknown parameter /
  missing revision rejection, schema coverage for all 36 methods, character
  document attachment/control/publish/reset/clear lifecycle, character
  document path confinement and tampered-source rejection, typed
  `ReplaceLook` round-trip when the optional reference fixture is present,
  Humanoit macro set/reset/clear/publish/undo/reload plus typed validation,
  face-pose/rights-ledger set/clear/undo/reload with strict ledger JSON
  rejection cases, and authored-groom set/replay/invalid-field/source-mismatch/
  clear/undo/reload coverage, garment attachment set/replay/invalid-field/
  missing-id/clear/undo/reload coverage, animation clip set/replay/invalid-
  receipt/clear/undo/reload coverage, and identity-sculpt topology/unknown-
  field/set/replay/undo plus provider-job typing/approval/exact-request/replay/
  undo/saved-state coverage, plus read-only provider-job/export-gate status
  (blockers, allowed receipt, stale-revision and invalid-input rejection,
  unchanged project bytes) and strict revision-checked persistent selection
  state (snapshot fields, reselect after stray change, file reload and clear).
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_program_roundtrip_conflict_undo_and_reload`: starts a
  `HarnessSession`, checks `tools/list`, applies a body control, replays the
  request id, rejects a stale title, undoes title and body revisions, rejects a
  stale save, saves, reloads the same revision/edit log in a fresh harness
  session, applies the plural body-control command, and rejects an
  outside-root path.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_character_document_and_body_lifecycle_tools`: checks all
  36 advertised tools, attaches a real `.persona.json` via
  `CharacterDocument::open`, edits single and complete character control maps,
  publishes body controls, resets and clears body controls, clears the
  character document, reloads the project, and verifies revision 8.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_humanoit_macro_lifecycle_tools`: attaches a character
  document, sets a `HumanoitMacroState` through MCP `tools/call`, resets,
  undoes, clears, verifies publish requires both attachments, publishes the
  macro into the character document, reloads at revision 7, and rejects
  publishing after the document is cleared.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_face_pose_and_rights_ledger_tools`: checks the four new
  tools, sets a face pose through MCP `tools/call`, rejects an invalid pose,
  clears/restores through undo, sets a strict rights ledger, rejects an
  unknown ledger field, clears and restores it, and reloads at revision 6.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_authored_groom_tools`: attaches a document, sets a
  validated `CharacterGroomReceipt` through MCP `tools/call`, rejects an
  unknown receipt field, clears/restores through undo, and reloads at
  revision 4.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_garment_tools`: attaches a document, sets a validated
  `CharacterGarmentAttachment` through MCP `tools/call`, rejects an unknown
  attachment field, clears and restores through undo, and reloads at
  revision 4.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_animation_sculpt_and_provider_job_tools`: checks all 30
  command tools, sets/validates/clears an animation clip, rejects invalid
  topology, sets an identity sculpt, submits a provider job via MCP
  `tools/call`, and verifies saved/undo state at revisions 5 and 6.
- `crates/foreplay-harness/src/super_persona_osc.rs`
  `super_persona_osc_set_title_undo_loopback_roundtrip`: real UDP loopback
  OSC set_title with selected token → rev2 receipt → MCP show, stale rev1
  rejection with unchanged bytes, reselect new token, old-token rejection,
  OSC undo rev2→3, and reopened restored title. `--lib super_persona` →
  **25 passed**; full harness → **110 passed/1 ignored**.
- `crates/foreplay-editor/tests/g2_cross_surface_probe.rs`
  `mcp_selected_default_edit_is_visible_and_undoable_in_studio_session`:
  applies an MCP title edit through the selected default target (rev2), opens
  a fresh `SuperPersonaSession` on the same saved project, proves Studio undo
  rev3 restores the pre-edit title, redo rev4 restores the MCP edit, and MCP
  `show` sees rev4 while stale expected_revision 1 is rejected. Test run:
  **2 passed**.
- `crates/foreplay-harness/src/super_persona_mcp.rs`
  `selection_default_target_and_export_revision_package_roundtrip`: selects a
  character, then exercises show/title/rights/status calls with omitted `path`;
  proves stale `expected_revision` via selection; exports a self-contained
  package via the persisted default target, checks path/manifest/digests and
  `load_revision_package`, and rejects stale, duplicate-destination,
  outside-root, wrong-licence and missing-document-context exports.
- `crates/foreplay-harness/src/rpc.rs`
  `rpc_super_persona_status_and_selection_tools`: checks the five new tool
  schemas, reads job/export-gate status, selects a character at a revision,
  loads it from a persisted selection file in a fresh harness session, rejects
  stale reselect after an edit, sees the old selection snapshot unchanged, and
  clears selection across sessions.

Run with:

```sh
cargo test -p foreplay-harness --lib super_persona
```
