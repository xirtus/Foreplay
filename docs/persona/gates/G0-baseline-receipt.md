# G0 — Baseline, determinism and provenance (round 18 receipt)

- **Spec:** [super-persona.md §5 G0](../super-persona.md#g0--baseline-determinism-and-provenance-always) (lines 631–641); §7.1 line 859 makes the workspace MPL/GPL licence-boundary test part of G0.
- **Attempted:** 2026-12-21T08:27:14Z; recorded 2026-12-21T08:35:41Z.
- **Result:** **PASS — candidate signed receipt; unsigned, awaiting owner signature.**
- **Machine-readable:** [G0-baseline-receipt.json](G0-baseline-receipt.json). Logs: [logs/](logs/).

## Named tree (snapshot)

| Field | Value |
| --- | --- |
| Repo | `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` |
| HEAD | `91bbef3eb2801a25c83372c7dd6dba5454c0a246` (tree `25924440ba4cc77552f8f4a483201af1369972a7`), branch `gemini-wip-2026-12-17` |
| Snapshot under test (08:27:14Z) | `17eeb21fcad2fed7020917d0d13d581cc81742349db00bfd79a3c461d5ac75c6` — 3,983 files / 19 missing / 671,309,595 bytes |
| After all runs (08:34:52Z, rechecked 08:35:41Z) | `746cdaa28bba1b7ca8baaf259007bbedfae48470b20fd78f748eede3eec38ed0` — 3,952 files / 20 missing / 670,652,914 bytes |
| Cargo.lock sha256 | `fa120d91dd57137e8a89b2f76ff8239b2c9f77dca5e5154833469ebaebfddc88` |
| OS / hardware | macOS 27.0.1 (26A434), Darwin 27.0.0 arm64; MacBook Pro Mac17,2, Apple M5 10 cores, 16 GiB |
| Rust | rustc 1.96.0 (`ac68faa20` 2026-05-25), cargo 1.96.0, host aarch64-apple-darwin, LLVM 22.1.2 |

**Digest method.** sha256 over sorted entries `F\0<path>\0<sha256(file)>\n` (and
`missing\0<path>\n`), over all `git ls-files --cached --others --exclude-standard`
paths excluding `docs/persona/gates/**`. Logs:
[pre](logs/G0-r18-source-tree-digest-pre.txt),
[post](logs/G0-r18-source-tree-digest-post.txt).

**Provenance qualification.** The worktree was **not frozen**. Other agents changed
render/docs/scripts and removed 30 untracked non-gate paths during the attempt. No file in
`foreplay-persona`, `super-persona`, `foreplay-assets`, `Cargo.lock` or the
`foreplay-persona` dependency closure was among the moved non-gate paths. The executed
evidence is bound to the 08:27:14Z snapshot digest; **owner acceptance of that timestamped
snapshot is still required**. (The licence-audit JSON changed by design after new test
targets; see G0-3.)

## Changes that closed the round-17 bullet-3 gaps

| Gap | Change | Evidence |
| --- | --- | --- |
| Schema roundtrip/migration goldens | New [schema_golden.rs](../../crates/super-persona/tests/schema_golden.rs) (4 tests) and 1 new test in [character_document.rs](../../crates/super-persona/tests/character_document.rs): schema tags pinned; project pretty-JSON sha256 `6885a383…3679` and CharacterDocument JSON sha256 `87a29d3e…21c8` pinned; `/0,/2,/999` and foreign tags refused (`UnsupportedSchema` / `CharacterDocumentError::Schema`); additive v1 optional fields reopen with defaults. v1 is the first version, so migration coverage is explicit refusal of unknown versions plus additive defaulting (no earlier transform exists). | `cargo test --locked -q -p super-persona --test schema_golden --test rights_policy --test character_document` → 17 passed; full suite 62 passed / 1 ignored |
| Rights policy + unknown-licence export gate | New [rights.rs](../../crates/super-persona/src/rights.rs): `RightsLedger`, `RightsRecord`, `RightsPolicy::gate_redistributable_export` → `RedistributableExport` only if **every** asset has a known licence id and `Redistributable` class. None/blank/unknown id → `UnknownLicense`; `UserProjectOnly`/`Unknown` → `NotRedistributable`. 3 tests in [rights_policy.rs](../../crates/super-persona/tests/rights_policy.rs). Standalone minimal policy; not a full export pipeline or legal clearance. | `rights_policy.rs`: 3 passed; included in the 62-test super-persona run |
| Cache producer/input digests | `GarmentBakeCache` now has `pub provenance: CacheProvenance { producer, producer_digest, input_digests }` ([garment_cloth.rs](../../crates/foreplay-persona/src/garment_cloth.rs)). `new()` records `foreplay-persona@<version>`, sha256(producer), and sha256 of rest-position bytes + frame-rate bytes; old JSON defaults. The FPPERS01 codec now writes/reads it and `PERSONA_PACK_VERSION` is **2**. | New test `garment_cloth::tests::bake_cache_reports_producer_and_input_digests`; main run pass; `foreplay-assets --lib` 86 passed |
| Stale audit/SBOM | Lead's refresh verified clean at start; adding 2 test targets changed `metadata_bytes_sha256`, so I re-ran `--write` (SBOM/markdown unchanged) then `--check` → *dependency audit/SBOM up to date (3 files)*. | [audit refresh run](logs/G0-r18-audit-refresh-20261221T0829Z.log); Python tests 18/18 OK |

## Bullet results

### G0-1 — PASS

`cargo test --locked -q -p foreplay-persona --all-targets` → exit **0**, wall **57.38 s**
(08:27:19Z–08:28:16Z), run `G0-r18-main-20261221T0827Z`.

| Target | Tests | Passed | Ignored | Seconds |
| --- | ---: | ---: | ---: | ---: |
| library | 259 | **252** | 7 | 1.71 |
| `ansur_ii_landmark_probe` | 3 | 3 | 0 | 0.01 |
| `ansur_ii_validation_probe` | 4 | 4 | 0 | 0.00 |
| `humanoit_project` | 7 | 7 | 0 | 0.00 |
| **`mhpkg_mc_tina_reference`** | **1** | **1** | 0 | **1.16** |
| `mhr_identity_parity_probe` | 3 | 3 | 0 | 0.00 |
| `mhr_static_parity` | 2 | 2 | 0 | 0.00 |
| `provider_jobs` | 2 | 2 | 0 | 0.00 |
| 13 examples | 0 | 0 | 0 | 0.00 |
| **Total** | **281** | **274** | **7** | |

Library **252 passed ≥ 119**; no tests deleted or newly ignored (7 pre-existing `#[ignore]`
unchanged); 1 new lib test added. Log: [G0-r18-main-20261221T0827Z.log](logs/G0-r18-main-20261221T0827Z.log).

### G0-2 — PASS

Same 9 ignored fixture paths as round 17 were temporarily renamed to `*.g0-absent` and
restored by an EXIT trap (verified; lsof checked). Run `G0-r18-absent-full-20261221T0834Z`
at 08:34:46Z with `cargo test --locked -q -p foreplay-persona --all-targets -- --nocapture`
→ exit **0**, 1.04 s, **274 passed / 0 failed / 7 ignored**, **31 explicit `skipping …`
lines**, including `skipping MC Tina reference gate: local mc_tina.mhpkg is not present`.
Log: [G0-r18-absent-full-20261221T0834Z.log](logs/G0-r18-absent-full-20261221T0834Z.log);
script [G0-r18-absent-hide.sh](logs/G0-r18-absent-hide.sh).

### G0-3 — PASS

- **Schema roundtrip/migration goldens:** pass (details above; schema_golden 4, character_document 10).
- **Rights-policy test + unknown licence ⇒ no redistributable export:** pass (rights_policy 3).
- **Cache producer/input digests:** pass (`bake_cache_reports_producer_and_input_digests`, part of main run; pack codec v2 roundtrip covered by assets tests).
- **`verify_workspace_mpl_gpl_license_boundary`** (G0 per §7.1): pass — `cargo test --locked -q -p foreplay-verifier --lib verify_workspace_mpl_gpl_license_boundary -- --nocapture` → **1 passed, 0 failed, 143 filtered**, 81.70 s (08:33:19Z–08:34:41Z, run `G0-r18-license-boundary-20261221T0833Z`).
- **Dependency audit freshness:** pass after deterministic regeneration — `--check` exit 0, 18/18 Python tests OK.

Supporting: `cargo test --locked -q -p super-persona --all-targets` → exit 0, 287.19 s,
**62 passed / 0 failed / 1 ignored** (was 54 passed / 1 ignored);
`cargo test --locked -q -p foreplay-assets --lib` → **86 passed**.

## Run ledger

| Run ID | Command | Result | Wall |
| --- | --- | --- | ---: |
| `G0-r18-main-…0827Z` | `cargo test --locked -q -p foreplay-persona --all-targets` | exit 0; 274/0/7 | 57.38 s |
| `G0-r18-super-persona-…0829Z` | `cargo test --locked -q -p super-persona --all-targets` | exit 0; 62/0/1 | 287.19 s |
| `G0-r18-audit-refresh-…0829Z` | audit `--write` then `--check` | exit 0; up to date (3 files) | — |
| `G0-r18-rights-python-after-refresh-…0829Z` | Python unittest (2 files) | exit 0; 18 tests OK | 1.10 s |
| `G0-r18-license-boundary-…0833Z` | `cargo test … -p foreplay-verifier --lib verify_workspace_mpl_gpl_license_boundary` | exit 0; 1 passed | 81.70 s |
| `G0-r18-absent-full-…0834Z` | persona all-targets with 9 fixtures hidden | exit 0; 274/0/7; 31 skips | 1.04 s |
| `G0-r18-assets-lib-…0835Z` | `cargo test --locked -q -p foreplay-assets --lib` | exit 0; 86 passed | 0.29 s |

## Scope notes for the owner

1. v1 is the first project/CharacterDocument schema; there is no earlier transform. Migration evidence = unknown-version refusal + additive optional-field defaulting.
2. The rights ledger is a minimal standalone policy gate; it is not wired into a full Super Persona export pipeline and is not a legal-clearance claim.
3. Cache provenance covers `GarmentBakeCache` (the only derived cache type in `foreplay-persona`); provider-HTTP response cache was not changed.
4. FPPERS01 `PERSONA_PACK_VERSION` 1 → 2 because the pack now carries cache provenance; v1 pack bytes are explicitly rejected.
5. The worktree moved concurrently (see Provenance qualification); the PASS binds to snapshot digest `17eeb21f…5c6`.

## Owner signature

**Not signed.** This is a candidate receipt only. The owner must accept the named snapshot
digest, record their signature, and accept the non-frozen-tree qualification before this
is a signed G0 gate receipt. Legal clearance is not claimed.
