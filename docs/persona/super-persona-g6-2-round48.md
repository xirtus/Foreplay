# G6-2 round 48 — material digest + native FPPERS01 cooked provenance

Status: **round-48 implementation + tests (no G6 re-audit, no signature)**. Builds on
[round46](super-persona-g6-2-3-round46.md) and the [round47 byte-provenance gate](super-persona-g6-2-byte-provenance-round47.md).
It closes two concrete G6-2 gaps in the export package: a real evaluated logical material digest,
and optional native `PersonaCookedPack`/FPPERS01 artifacts with honest provenance scope.

## Manifest schema

`SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA` is now
`foreplay.super-persona.export-package/2` (round-47 packages were `/1`). The manifest adds:

- `material: Option<SuperPersonaMaterialDigest>`
- `cooked: SuperPersonaCookedProvenance`
- file role `cooked_persona_pack` for native FPPERS01 files

All existing round-46 checks remain: project/document/source/sidecar hashes, provenance digest,
rights re-gate, evaluation summary equality, package-local CharacterDocument verification, and
the round-47 whole-file reference-byte ledger audit.

## Real evaluated material digest

`material_digest(&SuperPersonaProject) -> Result<Option<SuperPersonaMaterialDigest>, SuperPersonaError>`
is public and called by the exporter; the loader recomputes it and requires exact equality with
`manifest.material`.

When the saved project has a `look` (and its `plan` for final texture keys) the digest covers real
evaluated/compiled logical look material inputs, not a constant or placeholder:

- `look_spec_digest` — SHA-256 of compact JSON of the exact parsed `MhpkgLookSpec`;
- `runtime_look_digest` — SHA-256 of the typed `MhpkgLookSpec::to_runtime_look()` →
  `RuntimeLookDocument` (26 layers / 13 texture roles for MC Tina): authored layer values, masks,
  source fields, active/inactive partition and unavailable groups;
- `preview_params_digest` — SHA-256 of `RuntimeLookDocument::preview_params()`;
- `preview_summary_digest` — SHA-256 of `RuntimeLookDocument::preview_summary()`;
- `texture_key_resolution_digest` — SHA-256 of the G4-3 resolver
  `resolve_look_texture_keys(look, plan)` (final 9-face/11-body logical keys, explicit overrides
  final, high-res/unresolved states, `Cavity_Chest VT` unsupported);
- `counts: SuperPersonaMaterialCounts` — look layers, texture roles, active/inactive fields,
  unavailable groups, face/body logical key counts, explicit overrides, high-resolution slots,
  unresolved high-resolution slots, unsupported parameters, preview applied/unsupported fields;
- `material_digest` — SHA-256 of compact JSON of the five sub-digests + `counts`;
- `schema = "foreplay.super-persona.material-digest/1"` and explicit `limitations`.

Real MC Tina fixture counts asserted by the test: look_layers 26, texture_roles 13, active_fields
158, inactive_fields 201, face logical keys 9, body logical keys 11, explicit overrides 5,
high-resolution slots 15, unresolved high-resolution 0, unsupported parameters 1, preview applied
fields 4, preview unsupported fields 146.

If the project has no `look`, `material_digest` returns `None` (manifest field omitted) — no digest
is fabricated. A look without a plan is a `Validation` error rather than an invented digest.

**Exact scope:** this is a digest of evaluated logical look/material inputs. It is **not** a
rendered-pixel or GPU material-buffer digest. A saved project has no texture bytes, so
SRMF/Scatter/micro-mask pixel channels are not hashed; no G4-4 material receipt is claimed.

## Native FPPERS01 cooked provenance

New exporter API (existing `export_revision_package` remains the no-DNA wrapper):

```rust
pub struct SuperPersonaCookInputs<'a> {
    pub face_dna_v28: Option<&'a [u8]>,
    pub body_dna_v28: Option<&'a [u8]>,
}

SuperPersonaProgram::export_revision_package_with_cook(
    &policy, &document_file, &destination, cook_inputs,
) -> Result<SuperPersonaExportManifest, SuperPersonaError>
// free functions: export_revision_package_with_cook(...)
```

- Each supplied DNA 2.8 stream is SHA-256-checked against the saved project's
  `source.face_dna_sha256` / `source.body_dna_sha256`. Missing source hash is `Validation`;
  mismatch is `DeterminismMismatch` and no destination is created.
- It then calls the existing **`foreplay_assets::cook_persona_pack_from_dna_v28`** path with the
  project id as archetype name and the supplied bytes. The resulting pack is serialized with
  `PersonaCookedPack::to_bytes()` as `cooked/face.fppers` and/or `cooked/body.fppers` with file
  role `cooked_persona_pack`.
- `manifest.cooked` (`SuperPersonaCookedProvenance`) records for each pack:
  role, archetype name, pack file/sha256/bytes, FPPERS01 format version, pack identity hash,
  source DNA sha256/bytes, joint/mesh counts, per-mesh vertex counts, blendshape delta count,
  the pack's own metadata flags `pack_metadata_clean_room_verified` /
  `pack_metadata_zero_ue_eula`, and `metadata_provenance_check_passed` from
  `PersonaCookedPack::verify_zero_ue_eula_provenance`.
- With no DNA bytes: `cooked.packs == []`, no FPPERS01 file, and
  `cooked.unavailable_reason` states that a saved project stores only bounded DNA evaluation
  summaries and no raw DNA, so no pack was written. This is an explicit unavailable section, not
  a fake artifact.
- `cooked.limitations` fixes the evidence scope, and
  `cooked.byte_level_zero_ue_eula_verified` is always `false`. The loader **rejects** a manifest
  that sets this to true.

On load, `verify_cooked_provenance`:
1. requires the cooked_persona_pack file count to equal `cooked.packs.len()` and the exact
   `cooked/<role>.fppers` path/role/sha256/bytes;
2. reconstructs each pack from bytes with `PersonaCookedPack::from_bytes` (CRC + metadata
   verification) and calls `verify_zero_ue_eula_provenance`;
3. requires embedded `dna_v28` exists, hashes to the manifest source DNA and project source DNA
   hash, and all archetype/identity/counts/metadata flags match the manifest;
4. **re-runs `cook_persona_pack_from_dna_v28` from the embedded DNA and requires byte-identical
   FPPERS01 output**;
5. rejects `byte_level_zero_ue_eula_verified == true` and requires an explicit
   `unavailable_reason` when no pack is present.

## What the round-48 test verifies

`crates/super-persona/tests/export_package.rs` adds
`round48_export_material_digest_and_cooked_fppers01_fresh_load`:

- Builds a real project from the MC Tina inspection + look fixture with the actual 11 MB face DNA
  (SHA-256 matches `source.face_dna_sha256`) and 4.4 MB body DNA; checks exact material counts and
  sub-digest lengths; checks no-look → no material digest.
- Saves a program with attached CharacterDocument + valid rights ledger; exports with both DNA
  inputs via `export_revision_package_with_cook`; checks material digest equality, two native
  FPPERS01 entries (`face`, `body`), file role/sha/bytes, format version, identity hash, DNA hash,
  joint/mesh/vertex counts and metadata flags; parses each pack back via
  `PersonaCookedPack::from_bytes`; verifies its embedded DNA hash.
- Exports the same revision without DNA: material digest is identical, `cooked.packs` empty,
  `unavailable_reason` present, no cooked file exists.
- Supplied DNA mismatch is atomic `DeterminismMismatch` with no destination.
- Deletes the complete temporary source tree and spawns a fresh child process with only the
  package path; the child loads (and re-cooks both packs) and its receipt matches revision,
  canonical digest, evaluation summary, full material digest, full cooked provenance and file
  roles. Parent also reloads.
- Tampered `material_digest` and a tampered FPPERS01 byte are rejected by the loader.

Run: `CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -q -p super-persona
--test export_package round48 -- --nocapture` → **1 passed** (the real DNA fixture parse/cook/load
run is slow, about 2–3 minutes). Round-46/47 tests were re-run unchanged: the two existing
`export_package` tests pass.

## What this now makes possible (and what it does not)

Now possible: a self-contained export with a **real evaluated logical look material digest**
verified on fresh load, plus genuine **native FPPERS01 v3 packs** cooked by the existing v2.8 cook
path when caller-supplied DNA 2.8 bytes match the saved project source. Whole-package reference-byte
ledger and per-file provenance digest cover the added pack files.

Not claimed:
- No **independent byte-level zero-UE-EULA proof**. `clean_room_verified` / `zero_ue_eula` are
  metadata flags written by the existing cook path and checked by its metadata-token check;
  `byte_level_zero_ue_eula_verified` is false. The round-47 ledger is a whole-file exact-digest
  deny list and cannot detect derived/re-encoded content. No legal clearance.
- No pixel/GPU material digest or G4-4 render receipt; no full G6-1 board.
- No G6 pass/signature; no G7.
