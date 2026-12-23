# G6-2 round 47 — export-package reference-byte gate

Status: **implementation + bounded evidence, not a G6 pass and not a legal
clearance.** This adds a deterministic exact-byte reference deny ledger and an
export-package gate. It answers the round-46 G6-2 audit's "byte-level
zero-UE-EULA/reference-byte proof" gap only to the extent that known,
byte-identical reference files can be rejected. It does not prove that a
package contains no UE/reference-derived content.

## What the round-46 gap was

The round-46 export package (`super-persona::export_package`) is self-contained
and hash-pinned, but its manifest hashes only show internal consistency. They do
not say whether the bytes are known reference material. The rights ledger checks
declared licences/asset ids, not file bytes. The old `PersonaCookedPack`
`verify_zero_ue_eula_provenance` check reads metadata tokens and flags, not
whole-file content. Round 46 recorded G6-2 FAIL.

## Added gate

- `crates/super-persona/src/reference_bytes.rs` — public
  `ReferenceByteLedger`, `ReferenceByteAudit`, `ReferenceByteMatch`, built-in
  ledger accessor, `audit_export_package_reference_bytes()` and
  `enforce_export_package_reference_bytes()`.
- `crates/super-persona/data/reference-byte-ledger.json` — 2,009 unique SHA-256
  digests (370,787 bytes; SHA-256
  `0dda6770ee4e23ab835aa46c4387c7bb1ec6111150b184975a091450e4d03d15`) built
  from 2,522 regular reference files (12,909,853,122 bytes) across 24 coarse
  source classes. No absolute host paths or reference bytes are in the ledger.
- `scripts/build_persona_reference_byte_ledger.py` — deterministic builder
  (`--write`; `--check` compares the current local reference snapshot).
- `crates/super-persona/src/export_package.rs` now:
  - audits the complete staging directory with the built-in ledger after writing
    every package file and before renaming it to the destination; a match
    removes staging and returns `RightsViolation`;
  - audits the complete package directory in `load_revision_package` before
    accepting it;
  - records the ledger SHA-256 in the manifest as optional
    `reference_byte_ledger_sha256` and rejects a present value that does not
    match the built-in ledger. Packages from before this field (absent) still
    get audited by the current built-in ledger on load.
- `crates/super-persona/tests/export_package.rs` asserts the generated package
  passes the helper and the manifest records the ledger digest. The module has
  unit tests for exact matches, changed bytes not matching a whole-file digest,
  malformed ledgers, directory traversal and an opt-in local reference probe.

## Ledger scope

The builder hashes the local "no ship" groups named in the release clearance
report: `port_mounts/persona-mc-tina*`, `persona-halloween*`,
`persona-humanoit*`, `persona-reference-thumbnails`,
`port_mounts/fernbank/persona`, the three Eliza study files, all six raw Fab
reference files and the 17 reference-derived/review study folders under
`Projects/persona` (metahuman, humanoit, Persona-Tripo-Cast, tribo, the Andreas
studies, Blink, Recipe, Rigged Cast Scene, mhr-muscular-study, Fuller/Petite
comparisons, anatomy and Cast Skin Audit).

It deliberately excludes the allowed MHR starters (`e20b0c23…`, `3eb3091e…`,
`b2bc63db…`), owned pore maps (`port_mounts/persona-original-pore-maps`), built
preview apps and unrelated trees. An allowlist-hash collision check returned 0
collisions. Current source-group counts are printed by the builder; the largest
groups are `mc_tina` (1,114 files / 1.53 GB), `metahuman` (338 / 4.58 GB),
`tribo` (91 / 2.42 GB), `fab_raw` (6 / 3.17 GB) and `halloween` (103 / 291 MB).

The local reference tree is mutable (new reference outputs appeared during this
round). The ledger is a fixed snapshot; `--check` compares against live trees
and will report STALE if those trees change. Regenerate with `--write` and review
the diff before accepting a new snapshot.

## What the check proves and what it does not

The check is deterministic for a fixed ledger and package:

1. Recursively hash every regular file in the package (symlinks and non-regular
   entries are refused; paths are reported package-relative).
2. Binary-search the ledger by lowercase SHA-256 and require both the digest and
   byte count to match a ledger entry.
3. Return a receipt with `files_checked`, `bytes_checked`, `ledger_entries`,
   `ledger_sha256`, and sorted `matches`.

This detects **whole-file exact copies** of the 2,009 known reference digests,
including an unmodified reference GLB or a byte-identical array dropped into the
package. It does not detect re-encoded, resampled, cropped, subsetted, merged or
otherwise derived reference bytes, reference content embedded in a larger
container, or a new reference not in the ledger. It also does not inspect
individual GLB chunks, external URI reachability, textures' pixel content,
filenames/brand tokens, or licence compatibility. A passing audit means only "no
whole file matched this snapshot's ledger". The existing `PersonaCookedPack`
metadata check and rights ledger remain separate and neither is a legal opinion.
Do not treat this gate as a substitute for source provenance, complete notice
review or owner/legal approval; G6-2 still has other requirements (full
fresh-process evaluation/material parity, etc.).

## Evidence runs (2026-12-21 local)

- `python3 -B scripts/build_persona_reference_byte_ledger.py --write` — wrote
  2,009 digests / 370,787 bytes from 2,522 source paths; allowlist collisions 0.
- `python3 -B scripts/build_persona_reference_byte_ledger.py --check` —
  `reference-byte ledger up to date (2009 digests)`.
- `cargo test --locked -q -p super-persona --lib reference_bytes` — **6 passed**
  (including the opt-in local probe).
- With `SP_REFERENCE_PROBE=/Users/xmacbookm5/Projects/persona/mhr-muscular-study/persona-muscular-male.glb`,
  the same suite — **6 passed**; the probe file matched the ledger and the
  audit correctly returned a non-empty match list.
- `cargo test --locked -q -p super-persona --test export_package` — **2 passed**
  (round-trip export/load still passes through the new staging and loader
  gates; manifest digest is recorded).
- Rust files were formatted; no dependency or `Cargo.toml` licence field was
  changed.

## Remaining owner/legal decisions and follow-up

- No legal conclusion: whether a package's remaining bytes are "UE-EULA-free" or
  reference-free requires source-level provenance and legal judgement, not this
  exact-hash deny list.
- Expand coverage only with reviewed ledgers: for example an explicit
  chunk/embedded-content ledger or allowed-asset allowlist would need a separate
  design and limitations note. New reference outputs require regenerating the
  ledger and reviewing its digest diff.
- G6-2 is not declared PASS by this round. The remaining G6-2/G6-3 work is the
  full fresh-process evaluated parity/material parity round and a completed
  review record; the round-46 receipt remains the gate authority until a new
  re-audit records a disposition.
