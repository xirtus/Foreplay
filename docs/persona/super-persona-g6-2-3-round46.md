# G6-2/G6-3 round 46: minimal self-contained export package + fresh-process load

Status: **round-46 implementation + tests (no G6 re-audit)**. Adds `super_persona::export_package`, a
directory export package for one saved Super Persona revision and a package-only loader. This is
the minimal self-contained package requested for G6-2/G6-3; it is not a claim that the G6 gate passes
(render board G6-1 and not-matched audit G6-4 are untouched).

## Export API

```rust
use super_persona::{export_revision_package, load_revision_package};

let manifest = program.export_revision_package(
    &rights_policy,
    &document_file,   // folder context for the original source GLB/sidecars
    &destination,     // must not exist
)?;

let loaded = load_revision_package(&package_directory)?;
// loaded.manifest, loaded.program, loaded.project_path,
// loaded.character_document_path, loaded.source_glb_path
```

`export_revision_package(program, policy, document_file, destination)` is the free function and
`SuperPersonaProgram::export_revision_package(...)` is its method wrapper.

Export preconditions and ordering:

1. `program.check_file_freshness()` (a stale in-memory program cannot export a newer revision).
2. `program.export_character_document(policy)` — the existing rights gate: attached
   `CharacterDocument`, valid `rights_ledger`, known licences, redistributable assets. A missing
   ledger/document or unknown/non-redistributable licence returns the existing typed
   `SuperPersonaError::RightsViolation` before any destination is created. Only the cleared
   `asset_ids`, revision and canonical digest become the manifest's rights receipt.
3. Verify the CharacterDocument's source GLB bytes/hash using the document-folder context, verify
   authored-groom, garment and animation receipts, and embed every required external reference.
4. Write all files to a sibling staging directory; rename it into `destination` only after every
   check succeeds. An existing destination is a `Validation` error, not an overwrite.

`document_file` is only the original document-folder context used to locate the referenced bytes.
The exported CharacterDocument content is the program's saved snapshot, not whatever stale file may
sit on disk. The loader never receives or reads `document_file`, the original project path, the
original `.mhpkg` path, or the original source tree.

## Package layout

```
<destination>/
  super-persona.export.json                 # provenance manifest
  project/
    super-persona.project.json               # saved SuperPersonaProject snapshot (revision N)
    Character.persona.json                   # saved CharacterDocument snapshot
    Assets/Hero GLB.glb                      # document source GLB, at its recorded relative path
    Hair.pgbind                              # authored-groom sidecar, when present
    Hair.pgdraw                              # authored-groom sidecar, when present
    <garment relative .glb>                  # garment sidecars, when present
```

No path in the manifest is absolute or contains `..`; every listed path is resolved inside the
package root and checked with canonicalization.

## Manifest (`super-persona.export.json`)

`SuperPersonaExportManifest` (`schema = "foreplay.super-persona.export-package/1"`):

- `project_id`, `revision`, `canonical_digest`, `editable_digest`.
- `project_file`, `project_sha256`, `project_bytes`;
  `character_document_file`, `character_document_sha256`, `character_document_bytes`.
- `rights_policy: RightsPolicy` and `cleared_asset_ids: Vec<String>` — the export gate's policy and
  cleared receipt. The loader re-runs `gate_character_redistributable_export(&rights_policy)` over
  the exported ledger and requires the same asset ids.
- `evaluation: SuperPersonaEvaluationSummary` — see below.
- `files: Vec<SuperPersonaExportFile>` — every package file except the manifest itself, sorted by
  relative path. Each entry has `relative_path`, `sha256`, `bytes`, and `role`:
  `project`, `character_document`, `source_glb`, `authored_groom_binding`,
  `authored_groom_curves`, `garment_glb`.
- `provenance_digest` — SHA-256 of compact JSON of `files`.

The source GLB, groom sidecars and garment sidecars are embedded; animation clips need no sidecar
because they reference the source GLB. The exported CharacterDocument is reopened from its package
path and every groom/garment/animation receipt is verified there before a `SuperPersonaLoadedPackage`
is returned.

## Evaluation hash / counts / capability equality

`evaluation_summary(project)` builds `SuperPersonaEvaluationSummary` from the project's stored
`face_dna` and `body_dna` summaries:

- `face` / `body`: `SuperPersonaEvaluationRole { joint_count, mesh_count, raw_control_count,
  gui_control_count, blend_shape_channel_count, animated_map_count, rbf_solver_count,
  rbf_pose_count, twist_count, swing_count, vertex_position_count, face_count,
  geometry_digest, capabilities }`.
- `geometry_digest` is SHA-256 of compact JSON of the stored `DnaV28GeometryFingerprint` (counts
  plus per-channel FNV-1a64 hashes).
- `capabilities: Option<SuperPersonaCapabilities>` is the stored evaluator capability report
  (`psd`, `rbf`, `joints`, `blend_shapes`, `animated_maps`, `limitations`).
- `evaluated_digest` is SHA-256 of compact JSON of `{face, body}` (everything except that digest
  itself).

The manifest records it at export. The loader recomputes `evaluation_summary(&project)` from the
project JSON and compares the exact struct (digest, counts, capabilities). This is a digest over
the stored decoded-evaluation summaries (geometry fingerprints, counts, capability report), not a
new DNA-evaluator run: the project snapshot never stored raw DNA bytes and the package intentionally
does not include the 1.5 GB `.mhpkg`.

## Loader (`load_revision_package`)

Reads only `package_dir`:

1. Parse manifest, check schema, recompute `provenance_digest` from `files`.
2. Reject duplicate or non-portable paths, resolve every file inside the package root (canonical
   containment), verify file byte length and SHA-256.
3. Verify project file digest fields, parse the project snapshot, require project id/revision/
   `canonical_digest`/`editable_digest` to equal the manifest, recompute and require exact
   equality of the evaluation summary (hash/counts/capabilities).
4. Wrap the snapshot in `SuperPersonaProgram::from_project` (normal in-memory validation) and
   re-run the rights gate from the embedded ledger and manifest policy; require the same cleared
   asset ids.
5. Open the exported CharacterDocument from `project/Character.persona.json` with
   `CharacterDocument::open`, requiring equality with the project's embedded document snapshot
   (this verifies the source GLB hash/size in the package). Re-verify authored groom, garment and
   animation receipts using package-local paths only; require the manifest roles for every
   embedded source/sidecar.

Errors are typed: I/O errors, JSON errors, `RightsViolation`, `DeterminismMismatch` for source
bytes, and `Validation` for manifest/digest/evaluation/reference mismatches.

## Tests

New `crates/super-persona/tests/export_package.rs`:

1. `export_package_is_source_tree_free_and_roundtrips_evaluation_summary` (parent + child modes)
   builds a saved program with a groomed CharacterDocument, a redistributable rights ledger and
   synthetic face/body decoded-DNA evaluation summaries (400 face joints / 250 body joints, 3,000
   / 2,000 positions, capability flags); exports; checks manifest rights asset ids/revision/digests,
   provenance digest, all five file roles and every file hash; then **deletes the complete original
   fixture source tree** and spawns the current test binary as a fresh child process with only the
   package path. The child loads with `load_revision_package`, and its receipt (revision,
   canonical/editable/evaluated digests, exact evaluation summary, cleared asset ids, file roles)
   equals the parent's expected values. The parent reloads the package too (source tree still
   gone), compares the whole project snapshot and evaluation summary, re-runs the rights gate, and
   checks that deleting an embedded groom sidecar invalidates the package.
2. `export_precondition_and_load_tamper_checks_fail_closed` verifies export refusal without a
   rights ledger and with an unknown licence (typed `RightsViolation`, destination absent),
   existing-destination refusal, tampered source byte rejection, tampered
   `evaluation.evaluated_digest` rejection, changed manifest rights policy rejection
   (`RightsViolation` via re-gate), and a manifest `../escape` path entry rejected even with a
   recomputed provenance digest.

Run: `CARGO_TARGET_DIR=/tmp/character-body-state-target cargo test --locked -q -p super-persona --test export_package`
→ **2 passed**. This is a focused package roundtrip; no G6 audit run.

## Why not `PersonaCookedPack` / `copy_history_to`

- `PersonaCookedPack` (`FPPERS01`) is a cooked runtime asset pack: its cook path consumes raw
  DNA/RigLogic payloads (or the RFC/legacy ingest) into rigs, hair atlases, garment caches and a DNA
  v2.8 blob. A saved Super Persona project holds only the bounded DNA evaluation summaries, not the
  raw DNA; cooking a real `PersonaCookedPack` would need the original `.mhpkg` DNA bytes and would
  not carry the project revision, CharacterDocument snapshot, rights ledger/policy or the requested
  provenance manifest. This round therefore implements the minimal JSON+GLB export package and
  reports the exact scope; `PersonaCookedPack` provenance/zero-UE-EULA byte auditing remains a
  separate gap.
- `CharacterDocument::copy_history_to` relocates a CharacterDocument folder and every prior
  revision file; it does not include the project snapshot, rights gate, evaluation summary or a
  manifest, and it is not source-tree-free for a project that only has an embedded snapshot. The
  loader instead composes the existing `CharacterDocument::open`, groom/garment/animation
  verification and program `gate_character_redistributable_export` APIs around the package-local
  paths.

## Limits

- Not a `PersonaCookedPack`; no FPPERS01 bytes, no cook from DNA, no vertex/blendshape re-evaluation.
- The exported evaluation equality is the stored evaluation-summary digest (geometry fingerprint
  hashes, counts, capability report); it does not re-run `DnaV28Evaluator`.
- Requires an attached CharacterDocument with a cleared rights ledger (same gate as the existing
  export operation); a project without one cannot be exported through this path.
- Package export covers only the CharacterDocument's source GLB, authored-groom and garment
  sidecars. Look/materials/textures outside the CharacterDocument, provider assets and the
  original `.mhpkg` are not embedded.
- No zero-UE-EULA/reference-byte proof, no signed G6 receipt, no G6-1 render board or G6-4
  not-matched re-audit.
