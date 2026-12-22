# Humanoit macro state in persisted SuperPersona documents

**Executed:** 2026-12-21 CST · **Owner:** `anatomy-research`
**Follows:** [humanoit-macro-mapping.md](humanoit-macro-mapping.md) (A2) ·
[mhr-static-evaluator.md](mhr-static-evaluator.md) (native evaluator)

Round 14: the optional Humanoit 29-control macro state is now persisted on
`CharacterDocument` and in the SuperPersona project, with revisioned
set/publish/getter operations. The existing 128-control `body_controls` state
is unchanged and remains a **separate** state with its own type, schema and
fields. No Player/Studio wiring.

---

## 1. What was added

### CharacterDocument (`crates/super-persona/src/character.rs`)

- Optional field `humanoit_macro: Option<HumanoitMacroState>`:
  - serialized only when present (`skip_serializing_if = "Option::is_none"`);
  - older documents omit it and reopen with `None` (legacy JSON round-trip
    tested);
  - serialized schema is `foreplay.persona.humanoit-body-macro/1`;
  - included in `validate_in_memory()` (so `open` / `read` reject bad states)
    and in `CharacterDocumentError::HumanoitMacro(#[from] HumanoitMacroError)`.
- `CharacterDocument::publish_humanoit_macro(path, expected_revision, state)`:
  - mirrors `publish_body_controls`: stale revision → `Conflict` with no
    write; state validated; source GLB re-verified; writes previous revision
    to the same sibling revision file; bumps revision by one only for an
    actual change; identical snapshot is idempotent; attaching a default state
    where none existed counts as a change; `controls` and `body_controls` are
    left untouched.
- `CharacterDocument::humanoit_macro() -> Option<&HumanoitMacroState>` — getter.
- `CharacterDocument::with_revised_humanoit_macro(state)` — in-memory mirror
  (validates, bumps embedded revision only when changed), matching
  `with_revised_body_controls`.
- `CharacterDocument::humanoit_macro_mapping() -> Option<HumanoitMhrMapping>` —
  pure mapping getter, no assets needed.
- `CharacterDocument::evaluate_humanoit_macro(&MhrStaticModel)` — runs the
  native MHR static evaluator on the attached macro state. Returns `Ok(None)`
  when no macro state is attached; does not evaluate `body_controls`.
  `MhrStaticModel` is caller-loaded from local official MHR NPZ files.
  Evaluation is read-only and never mutates the document.

### SuperPersonaProgram / project (`crates/super-persona/src/program.rs`, `project.rs`)

- `SuperPersonaProject` has a new optional persisted field
  `humanoit_macro: Option<HumanoitMacroState>` (serde default + omitted when
  none). `HumanoitMacroState` is validated in `from_project`.
- `SuperPersonaEditableState` (and therefore every ledger `before` snapshot
  and undo) carries the field. `changed_components` reports
  `"humanoit_macro"`; it is added to `invalidated_derived`.
- New `SuperPersonaCommand` variants:
  - `SetHumanoitMacro { state: HumanoitMacroState }` — validates and replaces;
  - `ResetHumanoitMacro` — attaches `HumanoitMacroState::new()` (Humanoit
    defaults: `height=173`, others 0; **not** the MHR zero-identity state);
  - `ClearHumanoitMacro` — removes the program-level snapshot;
  - `PublishHumanoitMacroToCharacterDocument` — copies the program-level
    `humanoit_macro` into the attached `CharacterDocument` through
    `with_revised_humanoit_macro`. Requires both a document and a macro
    snapshot; leaves `body_controls` and the legacy control map untouched.
- Convenience method
  `SuperPersonaProgram::publish_humanoit_macro_to_character_document(...)`
  and getter `SuperPersonaProgram::humanoit_macro()`.
- `ProgramSummary` (CLI JSON/text `program-show`) now includes optional
  `humanoit_macro` and `humanoit_macro_override_count`. No new CLI
  subcommands were added (the existing body-controls CLI also exposes no
  clear/reset/publish commands).
- No changes to `body_controls` (128 registry), its schema, or its commands.

### Scope boundary

- **Not wired into Player, Studio, or the MCP harness.**
- Program-level `humanoit_macro` and the document-level `humanoit_macro` are
  independent snapshots. `PublishHumanoitMacroToCharacterDocument` is the
  explicit copy, exactly like `PublishBodyControlsToCharacterDocument` for
  `body_controls`. Both may be attached to the same document without
  overwriting each other (tested).
- The document does not persist a skeleton-limit policy (see §4).

---

## 2. Validation and revision behavior covered by tests

New tests:

- `crates/super-persona/tests/character_document_humanoit_macro.rs` (3 tests,
  the last env-gated on official MHR assets):
  1. publish → revision 1, getter, idempotent repeat, raw JSON schema/values,
     second publish revision 2, stale revision leaves bytes unchanged,
     coexistence with `body_controls` (both attached independently), legacy
     JSON without the field reopens as `None`, out-of-range `frame=150`
     rejected on `open` because the macro state's deserializer validates.
  2. in-memory `with_revised_humanoit_macro` matches `publish` revision by
     revision, identical state is a no-op, `body_controls` is preserved,
     default state is attachable and has 0 overrides.
  3. env-gated `evaluate_humanoit_macro(&MhrStaticModel)` returns 18,439
     vertices and equals the direct mapping evaluation; evaluation leaves
     persisted bytes unchanged.
- `crates/super-persona/tests/program_humanoit_macro.rs` (3 tests):
  - set → changed component `humanoit_macro`, request-id replay idempotency,
    stale revision error, set/clear/undo/reset, coexistence with
    `body_controls`, save→reopen program equality, persisted project JSON;
  - publish requires document + state, copies only the macro state,
    document revision 0→1, repeat publish is a no-op for the document
    (no changed component), undo restores the previous document snapshot
    while the program-level macro state stays attached;
  - both validation failures (no document, no macro state) leave state alone.
- Existing `character_document.rs`, `program_body_controls.rs`,
  `program_document_body_controls.rs`, `program_revisions.rs` and the entire
  `super-persona` suite still pass (run with local MHR assets for the bridge
  test above).

Commands:

```sh
cargo test --locked -q -p super-persona --test character_document_humanoit_macro
cargo test --locked -q -p super-persona --test program_humanoit_macro
FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
  cargo test --locked -q -p super-persona --test character_document_humanoit_macro
cargo test --locked -q -p super-persona
```

Without `FOREPLAY_MHR_RIG_NPZ`/`FOREPLAY_MHR_LOD1_NPZ` the bridge test prints a
skip message and returns; all other tests run without assets.

Example persisted JSON (document or project):

```json
"humanoit_macro": {
  "schema": "foreplay.persona.humanoit-body-macro/1",
  "values": { "frame": 50.0 }
}
```

`values` is sparse overrides; absent controls take Humanoit defaults
(`height=173`, others `0`). The legacy 128-control map
(`controls`) and `body_controls` remain separate fields, unchanged.

---

## 3. Getting the official MHR NPZ assets (not shipped)

The native evaluator needs the official **Apache-2.0 MHR v1.2.2** release
data. None of it is in this repo and none is downloaded by tests or runtime.
A caller/authoring step must place it locally:

1. Get the release assets from
   <https://github.com/facebookresearch/MHR/releases/tag/v1.2.2>:
   `mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip`
   (`assets.zip` is the 199 MB source archive; the two above are enough).
2. Verify what was used for the probes (SHA-256; also recorded in
   `mhr-identity-parity-probe.json`):
   - `mhr-assets-v1-common.zip` — 241,332 bytes,
     `e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724`
   - `mhr-assets-v1-lod1.zip` — 24,270,756 bytes,
     `2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e`
3. Unpack `rig.npz` and `lod1.npz` from those zips to any local path (the
   probes used `/tmp/mhr-common/rig.npz` and `/tmp/mhr-lod1/lod1.npz`).
   `MhrStaticModel::load(rig_npz, lod1_npz)` reads only the numeric arrays it
   needs; it does not read the 664 MB pose-corrective array.
4. Point the env-gated tests at them:

   ```sh
   FOREPLAY_MHR_RIG_NPZ=/tmp/mhr-common/rig.npz \
   FOREPLAY_MHR_LOD1_NPZ=/tmp/mhr-lod1/lod1.npz \
     cargo test --locked -q -p super-persona --test character_document_humanoit_macro
   ```

5. In application code, the caller loads the model once and evaluates a
   persisted document:

   ```rust
   let model = foreplay_persona::mhr_static::MhrStaticModel::load(&rig_npz, &lod1_npz)?;
   let evaluation = document.evaluate_humanoit_macro(&model)?; // Option<MhrStaticEvaluation>
   ```

The official arrays are **not** committed or shipped by this change. Derived
fixtures/receipts live in `docs/persona/research/` and contain no asset bytes.

---

## 4. Caller-supplied limit policy

The persisted macro state stores only Humanoit control values. It does **not**
store or apply an MHR skeleton-limit policy. The evaluator is numerically
faithful to the official model and does not clamp. A caller must apply:

`foreplay_persona::mhr_skeleton_limits::MhrSkeletonLimitPolicy`

- `ReleaseV122` (**default**): `scale_shoulder_width` ±0.2, exactly the official
  limit.
- `ReleaseV122WithShoulderReachExtension`: the same except
  `scale_shoulder_width` lower bound −0.39, an explicitly opt-in extension
  justified by the Female/UnderWeight reach failure
  (`mhr-identity-parity-probe.json`: residual +3.6746 cm at −0.2; relaxed fit
  at −0.3838 gives 0.0001 cm max residual).

The raw A2 mapping can itself exceed release limits: in the 69-case fixture
sweep six of the 68 skeleton limits are exceeded by edge cases (`all_max`
`scale_shoulder_width = 0.458` vs ±0.2; `scale_uplegs 0.837` vs ±0.5;
`scale_ankle_height −0.186` vs 0; `scale_foot_length ±0.147` vs ±0.1; hand
scales 0.202 vs ±0.2). **The document does not silently clamp or choose the
extension.** Callers should gate with the policy, for example
`policy.allows_shoulder_width(mapping.shoulder_width_parameter())`, and
record which policy they used; the shoulder extension is evidenced only for
the one measured reach gap, not a general relaxation. The document's
`evaluate_humanoit_macro` performs no policy check.

---

## 5. Files touched this round

| file | change |
| --- | --- |
| `crates/super-persona/src/character.rs` | optional `humanoit_macro` field, error variant, `publish_humanoit_macro`, getter, `with_revised_humanoit_macro`, mapping + evaluation bridge, validation |
| `crates/super-persona/src/program.rs` | program command variants (set/reset/clear/publish), editable state + changed component, getter, convenience publish, validation/helper |
| `crates/super-persona/src/project.rs` | optional persisted `humanoit_macro` field + validation initializer |
| `crates/super-persona/src/program_cli.rs` | `ProgramSummary` optional macro fields |
| `crates/super-persona/tests/character_document_humanoit_macro.rs` | new 3 tests |
| `crates/super-persona/tests/program_humanoit_macro.rs` | new 3 tests |
| `docs/persona/research/humanoit-macro-persistence.md` | this report |

No `body_controls` range, id, schema or command was changed. No Player/Studio
wiring. No asset bytes added.
