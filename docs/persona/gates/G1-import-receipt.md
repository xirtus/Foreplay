# G1 — Import (source → plan → editable document) — round 20 receipt

- **Spec:** [super-persona.md §5 G1](../super-persona.md#g1--import-source--plan--editable-document) (lines 645–659).
- **Attempted:** 2026-12-21T09:10:50Z; recorded 09:30:00Z.
- **Result:** **PASS** — all four G1 bullets pass; **candidate receipt, unsigned** (owner signature still required).
- **Machine-readable:** [G1-import-receipt.json](G1-import-receipt.json). Logs: [logs/](logs/); fixtures: [fixtures/](fixtures/).
- **Named tree snapshot:** `803d2ed1608d567544d1ff54b332c108074218d653fae3336601b459e55613a6` at
  09:28:24Z (3,966 files / 20 missing / 670,822,680 bytes), HEAD `91bbef3e`, branch
  `gemini-wip-2026-12-17`, Cargo.lock `fa120d91…dc88`. Worktree was not frozen (other
  agents added two persona test targets and edited files during the round).

## Repairs since round 19

- `MhpkgError::DuplicateEntry` + normalized-path `BTreeSet` check in `MhpkgArchiveIndex::open`; regression test.
- `LookImportReport` + `MhpkgLookSpec::import_report()`; stored as `SuperPersonaProject.look_import_report`.
- Missing look texture overrides now emit explicit `unresolved look texture override …` warnings (real MC Tina's
  `/Engine/EngineResources/Black.Black` override is reported, and a deliberately missing path is too).
- Stored SHA-256 source hashes on `SuperPersonaSource`: `package_sha256`, `look_sha256`,
  `face_dna_sha256`, `body_dna_sha256` (old JSON/goldens unaffected: fields skip if `None`).
- `SuperPersonaProject::canonical_digest()` (sha256 of compact JSON) and `super-persona open-project <json> [--json]`
  exposing the full source/plan/identity/warnings/DNA/report.

## G1-1 — PASS

`super-persona inspect …/mc_tina.mhpkg --look port_mounts/persona-mc-tina-look.json --json` → exit 0.
Log: [G1-r20-cli-inspect-mc-tina-…0921Z.json](logs/G1-r20-cli-inspect-mc-tina-20261221T0921Z.json).

| Required count | Computed |
| --- | ---: |
| ZIP members | **282** |
| UAssets | **280** |
| classes | **22** (280 class records) |
| groom bundles | **3** |
| outfit bundles | **3** |
| DNA streams | **2** |
| texture roles | **97** (skin 33, groom 22, outfit 32, placeholder 10, unknown 0) |

- Two unresolved missing optional groom selections: `Eyebrows → WI_Eyebrows_M_Shaded`,
  `Eyelashes → WI_Eyelashes_L_Curl` (both `resolved=false`); 9 unresolved collection items
  of 16, 4 live selections, 7 resolved collection items; 11 slot names / 8 unselected;
  **4 warnings** (includes the new unresolved override warning below).
- New warning: `unresolved look texture override body.Body_Underwear_Mask:
  '/Engine/EngineResources/Black.Black' does not match any plan asset`.
- Supporting: `foreplay-persona` all-targets includes `mhpkg_mc_tina_reference` 1 passed
  (1.13 s); `mc_tina_project` 2 passed (60.99 s).

## G1-2 — PASS

| Case | Result |
| --- | --- |
| Malformed archive | **PASS** — exit 1, `mhpkg error: invalid ZIP archive: no end-of-central-directory record with a matching comment length` |
| Duplicate path | **PASS** — exit 1, `mhpkg error: duplicate archive member path 'Dup.txt'` (typed `MhpkgError::DuplicateEntry`); fixture `g1-duplicate.mhpkg` |
| Unsupported DNA version | **PASS** — face DNA 2.9 header → `DnaV28Error::UnsupportedFileVersion(2,9)`; facade → `SuperPersonaError::Dna { role: "face", source: … }`; probe test passes |
| Missing referenced texture | **PASS** — baseline has 4 warnings incl. `body.Body_Underwear_Mask` unresolved; replacing body `Body_Basecolor` with a missing path gives 5 warnings incl. `unresolved look texture override body.Body_Basecolor: '…Definitely_Missing_From_Archive.uasset' does not match any plan asset` |

Negative results: [G1-r20-negative-results.json](logs/G1-r20-negative-results.json).
The missing-texture case is an explicit unresolved warning (exit 0, not silent); the duplicate
case is a hard typed error (exit 1). No panic/silent default.

## G1-3 — PASS

- **Look fields preserved.** Raw look vs `project.look`: 18 top-level keys both, 0 missing,
  0 extra; 87 numeric leaves f32-rounded, no field lost.
- **LookImportReport.** `active_fields = ["skin_settings.freckles.density"]`;
  `unsupported_fields` = 20 groups (e.g. `skin_settings.skin`, `skin_settings.accents`,
  `eyes_settings`, `makeup_settings`, `viewport_settings`, `assembly_settings`,
  `texture_material_overrides`). Stored on the project in JSON. Only freckle density is
  actively mapped (`to_skin_complexion_params`); everything else is retained but unsupported.
- **Second non-MC-Tina fixtures.** `Halloween` (3 members, 1 UAsset, 1 class, 0 DNA/groom/outfit)
  and `MHC_NR` (5 members, 3 UAssets, 2 classes, 0 DNA/groom/outfit, 2 unknown-role textures)
  imported exit 0 via the facade. They are thin fixtures; **no general-format claim**.
  Logs: [Halloween](logs/G1-r20-cli-inspect-halloween-20261221T0922Z.json),
  [MHC_NR](logs/G1-r20-cli-inspect-mhc-nr-20261221T0922Z.json).

## G1-4 — PASS

- **Stored SHA-256 source hashes** (all four match `sha256` of the actual source files in the probe test):
  `package_sha256 952e30fe…116279`, `look_sha256 5967cf04…85aa5`,
  `face_dna_sha256 a57db121…2fed`, `body_dna_sha256 b168d79b…17eb`.
  FNV-1a64 geometry fingerprints remain as extra geometry evidence.
- **Canonical digest:** `SuperPersonaProject::canonical_digest()` =
  sha256(`serde_json::to_string(self)`); saved project digest
  `f808f1b2b7d8061ddaa91401d7996728624b3e07f417d6289092b6a9c04b3dbe`; equal after
  fresh-process reopen.
- **Fresh-process save → reopen:** the probe spawns a new OS process that calls
  `SuperPersonaProject::from_json_path` and reserializes; bytes equal the saved pretty JSON
  (394,208 bytes, sha256 `ba29a4f9…6872f`). Reopened project equals the original; 4 warnings,
  2 unresolved log-derived entries, 9 unresolved collection items; face/body capabilities all
  true with `limitations: []`; source hashes equal.
- **CLI:** `super-persona open-project <saved> --json` emits the complete project (source,
  plan, identity, warnings, face_dna, body_dna, look_import_report); it parses to the same
  JSON value as the saved file. Without `--json` it prints `canonical_digest: …` + summary.

## Verification / regressions

| Run | Command | Result |
| --- | --- | --- |
| `G1-r20-probe-…0921Z` | `cargo test --locked -q -p super-persona --test g1_import_probe` | **3 passed**, 0 failed (144.5 s; hashing the 1.5 GB package in debug) |
| `G1-r20-super-persona-targeted-…0926Z` | schema_golden + character_document + rights_policy + mc_tina_project | **19 passed**, 0 failed |
| `G1-r20-foreplay-persona-all-targets-…0927Z` | `cargo test --locked -q -p foreplay-persona --all-targets` | **284 passed, 0 failed, 7 ignored**; lib 256 passed/7 ignored of 263 |
| `G1-r20-audit-refresh-…0928Z` | audit `--write` then `--check` | exit 0; up to date (3 files) |

No test was weakened/deleted/ignored. New tests: `archive_index_rejects_duplicate_member_paths`,
`import_report_separates_active_and_unsupported_settings`, plus the expanded 3-test g1 probe.
The audit refresh was needed because other agents added two persona test targets (metadata hash).

## Remaining limitations

- Second fixtures are thin — no general-format claim.
- Look report marks only `skin_settings.freckles.density` active; other look settings are
  retained but unsupported.
- Spec's full `source_assets` array / `canonical_units` model is still not implemented
  (not required by the literal G1 bullets); SHA-256 fields live on `SuperPersonaSource`.
- Worktree was not frozen; evidence binds to digest `803d2ed1…5613a6`.
- Receipt unsigned: candidate only; owner signature required.
