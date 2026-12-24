# T07 · Typed recipe interface (`FhdaInterface`)

**Code:** `crates/foreplay-polyamour/src/fhda_interface.rs` · **Register row:** T07 · **REA depth:** L1 metadata (public manual pages only)

## What the Houdini tool does (our summary)

A Houdini digital asset wraps a node network as a single reusable node with its own
parameter interface. Authors promote parameters from inner nodes and give them types,
slider ranges (optionally locked so values cannot pass them), menus, tooltips and help,
folders, disable/hide rules, and ramps. Inputs and outputs can have labels. Versioning
uses a version field plus upgrade handlers for older node instances.
Sources: [Digital assets](https://www.sidefx.com/docs/houdini/assets/intro.html),
[Type properties window](https://www.sidefx.com/docs/houdini/ref/windows/optype.html)
(read 2026-12-22). No HDA, `.hip` or Apprentice output was used or copied.

## What we do differently

- **One schema, three products.** The same `FhdaInterface` value produces validation
  diagnostics (each with a dotted path such as `presets.ledge.values.radius` and a
  `DiagCode`), a plain-data `UiForm` that an editor renders without asset-specific code,
  and a Markdown reference page (`to_markdown`).
- **Structured conditions.** `visible_when` and `enabled_when` are typed `Condition`
  trees, not a string mini-language, so references to unknown or self parameters are
  rejected when the asset loads, not at draw time.
- **Typed ports with geometry expectations.** Ports declare a geometry kind, minimum
  point and primitive counts, and required attributes by domain and type. Inputs are
  checked before a cook and outputs after it.
- **Hard and soft ranges.** A hard range rejects the value (no clamping). A soft range
  only sets the slider. Enum tokens are stable strings, not indices.
- **Data migrations.** `MigrationStep`s (rename, retype, remove, change default) form a
  checked chain. `ChangeDefault` writes the old default into recipes that relied on it,
  so an old recipe keeps cooking the same after the default changes.
- **Digest parity.** `ResolvedParams::digest` is FNV-1a over canonical JSON. The UI form
  carries the digest it was built from, so the editor and the harness can show they
  resolved the same values.
- **Additive.** Bindings go through the existing `FhdaAsset` parameter keys (`binds`).
  `sop_dag.rs` is unchanged, and `check_bindings` reports unknown or mistyped bindings
  and any asset parameter the interface does not expose.

## Acceptance tests (in-tree)

| gate (register) | test |
|---|---|
| interface round-trips | `fhda_interface_validates_and_round_trips_json` (JSON equal and byte-stable) |
| named diagnostics with paths | `fhda_interface_schema_errors_have_paths` |
| out-of-range / enum / unknown inputs rejected before cooking | `fhda_interface_resolve_rejects_bad_values_before_cook`, `fhda_interface_binds_and_cooks_asset` |
| UI and harness share a digest; presets | `fhda_interface_presets_and_digest_agree_between_ui_and_harness` |
| old parameter version migrates | `fhda_interface_migrates_v1_recipe_with_same_behaviour` |
| generated docs | `fhda_interface_generates_markdown_docs` |

## Open

- Wire `UiForm` into the `foreplay-editor` inspector and expose `resolve`/`digest` through
  the harness/MCP `.fhda` RPCs.
- Express three shipped assets (rock, scatter, lift) as interfaces (register gate).
- Ramp values are not yet sent to SOP fields; `FhdaParamValue` has no ramp type.
