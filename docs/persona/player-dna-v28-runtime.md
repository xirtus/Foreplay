# Player Persona runtime: canonical DNA 2.8 evaluation (rounds 34–35)

Status: **implemented** (2026-12-21). This addresses the G3-3 main-runtime gap:
`foreplay-player`'s Persona runtime evaluates cooked packs that carry
canonical indexed DNA 2.8 bytes through
`foreplay_persona::DnaV28Character` / `DnaV28Rig` by default. The legacy
263→808 `pack.rig_solver.evaluate_into` path is explicitly the fallback for
packs with no embedded DNA 2.8 payload.

## Pack carriage (round 35)

`PersonaCookedPack` gained:

```rust
#[serde(default)]
pub dna_v28: Option<Vec<u8>>,
```

- `cook_persona_pack_from_dna_v28(name, dna_bytes)` validates the stream with
  `DnaV28Document::parse`, fills provenance from the v2.8 definition/geometry,
  embeds the exact bytes, and leaves `rig_solver` as an empty placeholder
  (the DNA 2.8 evaluator is authoritative).
- `cook_persona_pack_from_dna(name, dna_bytes)` auto-detects v2.8 streams and
  delegates to the above; legacy DNA v5 cooking is unchanged and sets
  `dna_v28: None`.
- `PersonaCookedPack::with_dna_v28(self, dna_bytes)` validates and embeds a
  payload into an already-cooked pack.
- `FPPERS01` binary format is now **version 3** (optional DNA bytes after the
  provenance block + `u32` length). The reader still accepts **version 2**
  streams (they decode with `dna_v28: None`), so existing packs keep working.
  Serde default keeps older JSON without the field at `None`.

## Runtime route (round 34 + auto-attach round 35)

`PersonaResidentSlot` has `pub dna_v28: Option<DnaV28Rig>`.

- `from_pack` / `try_from_pack` auto-attach: if `pack.dna_v28` is `Some`, the
  slot parses it into a `DnaV28Rig`, runs an initial `evaluate_for_tier` for
  the default expression state/LOD, and stores it (`slot.dna_v28.is_some()`).
  No explicit `attach_dna_v28` call is needed for a cooked v2.8 pack.
  `from_pack` panics on a corrupt embedded payload; `try_from_pack` returns
  `Err` (never silently downgrades a pack that declares DNA). `from_fernbank_or_synthetic`
  calls `from_pack`, so any disk pack carrying DNA is auto-attached.
- Packs with no DNA (`from_pack` legacy default) use the unchanged legacy
  `pack.rig_solver.evaluate_into` path; this is the only legacy case.
- Still available: `from_pack_with_dna_v28`, `PersonaResidentSlot::attach_dna_v28`,
  `PersonaPlayerManager::attach_dna_v28`.

`PersonaPlayerManager::update_resident` dirty-eval branch:

1. when `expression_dirty && lod != ImpostorLod3`:
   - `Some(rig)` → `rig.evaluate_for_tier(&expr_state, lod)`;
     - `Ok(output)` → replace `rig_output`, clear `expression_dirty`;
     - `Err(_)` → keep the previous `rig_output` and leave
       `expression_dirty` set (canonical ECS failure convention; no silent
       fallback to legacy once DNA is attached);
   - `None` → legacy `pack.rig_solver.evaluate_into(...)`, cleared as before;
2. cloth, LOD and GPU dispatch handling are unchanged.

`DnaV28Rig::lod_for_tier` maps `HeroLod0..ImpostorLod3` to DNA LOD 0..3 and
errors when the document's `lod_count` is smaller. The legacy
`PersonaExpressionState.raw_expressions` array has 263 slots; the canonical
rig consumes the leading `definition.raw_control_names.len()` slots (MC Tina
face: 263, body: 176). No legacy→v2.8 control-name remapping is attempted.

## Tests / evidence

Real-DNA tests skip with a printed message when
`port_mounts/persona-mc-tina-dna` is absent.

```sh
cargo test -p foreplay-player --lib persona_runtime   # 9 passed
cargo test -p foreplay-assets --lib persona_pack      # 5 passed
```

Player (`crates/foreplay-player/src/persona_runtime.rs`):

- `cooked_v28_pack_auto_attaches_dna_default_and_survives_restart` — a pack
  from `cook_persona_pack_from_dna_v28` (face DNA) produces a **default**
  `PersonaResidentSlot::from_pack` with `dna_v28.is_some()`; its initial
  `rig_output` equals `DnaV28Character::evaluate_persona_output`; after
  mutating raw expressions and `update_resident`, the output equals both
  `DnaV28Rig::evaluate_for_tier` and the direct evaluator; FPPERS01
  `to_bytes`/`from_bytes` roundtrip keeps the DNA and a restarted slot
  auto-attaches again; a pack with corrupt DNA returns `Err` from
  `try_from_pack` (no legacy fallback).
- `dna_v28_opt_in_route_matches_canonical_rig_and_keeps_legacy_default` —
  explicit opt-in parity on face DNA, plus no-DNA legacy slot exact equals
  direct `rig_solver.evaluate_into`.
- `dna_v28_body_reference_uses_leading_controls_and_lod_tier` — real body DNA
  (176 raw controls) at NearLod1.
- `dna_v28_evaluation_failure_keeps_previous_output_and_dirty_flag` — failure
  path keeps output+dirty and a later valid tier retries.
- The five pre-existing runtime tests (register/LOD/speech/impostor/dispatch)
  pass unchanged.

Pack (`crates/foreplay-assets/src/persona_pack.rs`):

- `v28_cook_embeds_canonical_dna_and_roundtrips_through_version_3` — v2.8 cook
  embeds exact DNA + provenance, v3 FPPERS01 roundtrip equality, legacy entry
  point auto-detects v2.8, invalid bytes rejected, `with_dna_v28` validation.
- `version_2_fppers_streams_still_decode_without_dna` — a reconstructed v2
  stream decodes with `dna_v28: None` and equals the original pack; version 4
  rejected.
- Existing pack roundtrip/provenance/corruption tests still pass.

## Limits / residuals

- `from_fernbank_or_synthetic()`'s built-in synthetic resident packs are still
  cooked from the legacy synthetic v5 DNA and therefore have no v2.8 payload;
  they remain on the legacy path (unchanged existing runtime tests). A disk
  `.fppers` pack carrying `dna_v28` (new v3 cook) is auto-attached by
  `from_pack`; no automatic lookup from `source_dna_sha256` to a local DNA file
  is added.
- `cook_persona_pack_from_dna_v28` fills `body_params`, skin complexion, hair
  and cloth caches with defaults; it does not combine a v2.8 DNA stream with a
  separately authored MHR body disposition. The v2.8 evaluator is
  authoritative for expression output; legacy `rig_solver` is an empty
  placeholder.
- v2.8 `PersonaRigOutput` translations are converted to metres by
  `evaluation_to_persona_output`; rotation deltas use the document rotation
  sequence, not the legacy `PersonaRigSolver` ZYX helper convention. For exact
  v2.8 skinning use `DnaV28Character::skin`.
- `ImpostorLod3` still skips evaluation and leaves `expression_dirty` true.
  Attached v2.8 evaluation failures keep the old output and dirty flag for
  retry.
- The legacy 263→808 `rig_solver` docs/tests remain and are labelled
  separately; ML limitation is unchanged.
