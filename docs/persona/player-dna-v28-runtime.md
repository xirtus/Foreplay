# Player Persona runtime: canonical DNA 2.8 evaluation (round 34)

Status: **opt-in wiring implemented** in `foreplay-player` (2026-12-21).
This addresses the G3-3 main-runtime gap in
[`G3-rig-receipt.md`](gates/G3-rig-receipt.md): the Player's Persona runtime
now has a production path through `foreplay_persona::DnaV28Character` /
`DnaV28Rig` for slots that are given DNA 2.8 bytes. The legacy 263→808
`pack.rig_solver.evaluate_into` path remains the default when no DNA is
attached and is explicitly labelled.

## Runtime route

`PersonaResidentSlot` has a new public field:

```rust
pub dna_v28: Option<DnaV28Rig>,
```

- `PersonaResidentSlot::from_pack(...)` and
  `PersonaPlayerManager::from_fernbank_or_synthetic()` create slots with
  `dna_v28: None` — the existing legacy path, byte-for-byte.
- Opt-in constructors/attachments:
  - `PersonaResidentSlot::from_pack_with_dna_v28(body_id, pack, dna_bytes)`,
  - `PersonaResidentSlot::attach_dna_v28(&mut self, dna_bytes)`,
  - `PersonaPlayerManager::attach_dna_v28(&mut self, id, dna_bytes)`.

`attach_dna_v28` parses `DnaV28Character::from_bytes`, wraps it in
`DnaV28Rig::new`, evaluates the slot's current expression state/LOD with
`DnaV28Rig::evaluate_for_tier`, replaces `rig_output`, clears
`expression_dirty`, and then stores the rig. Invalid DNA or a failing initial
evaluation returns an explicit `Err(String)` and leaves the slot untouched
(legacy).

`PersonaPlayerManager::update_resident` (the production consumer) now does:

1. when `expression_dirty && lod != ImpostorLod3`:
   - `Some(rig)` → `rig.evaluate_for_tier(&expr_state, lod)`;
     - `Ok(output)` → replace `rig_output`, clear `expression_dirty`;
     - `Err(_)` → keep the previous `rig_output` and leave
       `expression_dirty` set (same failure convention as the canonical
       `evaluate_dirty_dna_v28_personas_system` ECS path; it does **not**
       silently fall back to legacy once DNA is attached);
   - `None` → the legacy
     `pack.rig_solver.evaluate_into(&expr_state.raw_expressions, &mut rig_output)`
     path, cleared as before;
2. cloth, LOD and GPU dispatch handling are unchanged.

`DnaV28Rig::lod_for_tier` maps `HeroLod0..ImpostorLod3` to DNA LOD 0..3 and
errors when the document's `lod_count` is smaller. The legacy
`PersonaExpressionState.raw_expressions` array has 263 slots; the canonical
rig consumes the leading `definition.raw_control_names.len()` slots (MC Tina
face: 263, body: 176). There is no legacy→v2.8 control-name remapping in this
slice.

## Tests / evidence

All in `crates/foreplay-player/src/persona_runtime.rs` `#[cfg(test)]`; the
real v2.8 tests skip with a printed message when
`port_mounts/persona-mc-tina-dna` is absent.

```sh
cargo test -p foreplay-player --lib persona_runtime     # 8 passed
```

- `dna_v28_opt_in_route_matches_canonical_rig_and_keeps_legacy_default`
  (face `SKM_Face_DNA.dna`):
  - a slot without DNA (`from_pack`, `dna_v28 == None`) equals a direct
    `pack.rig_solver.evaluate_into` call exactly (existing Player fixture —
    the old path is unchanged);
  - with DNA attached, `slot.rig_output` equals both
    `DnaV28Rig::evaluate_for_tier(&expr_state, lod)` and
    `DnaV28Character::evaluate_persona_output(raw, mapped_lod)` exactly
    (`assert_eq!` of `PersonaRigOutput`);
  - after mutating the raw expressions and through
    `PersonaPlayerManager::update_resident`, the result equals the canonical
    direct calls at HeroLod0 and NearLod1 (LOD 1 is reached by speech driving
    dirtiness at 10 m);
  - an invalid DNA byte stream returns `Err` and leaves the legacy slot
    untouched.
- `dna_v28_body_reference_uses_leading_controls_and_lod_tier` (body
  `SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna`):
  - asserts the 176-control document uses the leading slice of the 263-slot
    `raw_expressions` array, the slot equals the standalone canonical rig and
    direct evaluator at `NearLod1` (DNA LOD 1), and joint count matches the
    document.
- `dna_v28_evaluation_failure_keeps_previous_output_and_dirty_flag`: a
  document restricted to `lod_count == 1` at `NearLod1` keeps the previous
  `rig_output` and leaves `expression_dirty` true; moving back to HeroLod0
  retries and succeeds.

The pre-existing Player runtime tests (register/LOD/speech/impostor/dispatch)
still pass unchanged (8 tests total in the module).

## Limits / residuals

- This is a **tested opt-in mode**, not a change to the FPPERS01 pack file
  format: `PersonaCookedPack` still stores only `source_dna_sha256`, not the
  v2.8 DNA payload. A caller with the canonical DNA (for example the local
  MC Tina face/body references) attaches it through the new API. The default
  `from_fernbank_or_synthetic()` path therefore still uses the legacy solver
  until a pack/DNA carrier is added.
- No automatic DNA lookup from `source_dna_sha256` or a path scan is added.
- The v2.8 evaluator output is `PersonaRigOutput`: translations are converted
  to metres by `evaluation_to_persona_output`; rotation deltas use the v2.8
  document rotation sequence, not the legacy `PersonaRigSolver` ZYX helper
  convention (per `DnaV28Character` docs). For exact v2.8 skinning use
  `DnaV28Character::skin`.
- `ImpostorLod3` still skips evaluation; `expression_dirty` remains true, as
  before. Attached v2.8 evaluation failures (for example a tier outside the
  document's `lod_count`) leave the old output and dirty state for retry.
- The legacy 263→808 `rig_solver` and its docs/tests remain represented and
  labelled separately.
