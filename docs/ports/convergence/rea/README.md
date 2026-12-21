# Continuum / Tessera / MatSynth — REA evidence ledger seed (G5 / G6)

**Snapshot date:** 2026-12-21
**Pinned source commit:** `5dee9fca99c3edb34e6b692c438db353167a61a0` (`5dee9fc`)
**Mode:** ENGINE R&D / Track X convergence
**Authorities:** [completion report](../../../design/continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../../../design/continuum-tessera-next-wave-brief.md) ·
[closure board](../../../design/continuum-tessera-closure-board.md)

This is the first real ledger seed for closure-board gaps **G5** (no REA evidence ledger or
recorded source manifest) and **G6** (no enforced CI/GPU/perf gate). It is deliberately small:
**37 claim records** in the ~20–50 record target (plus 69 line-level citations, 11 unknowns,
6 owners and 4 gates). It is **not** the full UE source-boundary disposition, not an exported
REA Evidence bundle, and not proof that Tessera or Continuum is live, complete or superseding.
No claim in this seed is `verified` or `closed`.

The ledger seed previously recorded "no REA ledger" as an open G5 gap; this directory now exists.
What remains open is stated in the unknowns and gates rather than implied by the directory name.

## Files

| File | Purpose |
|---|---|
| [manifest.json](manifest.json) | Versioned manifest: pin, file SHA-256s/counts, coverage floor, required gates, CI wiring. |
| [schema.json](schema.json) | Ledger-local JSON Schema for every record and the manifest (draft 2020-12 subset). |
| [sources.json](sources.json) | 69 `REA-S-…` citations: repo path + line range + whole-file and excerpt SHA-256, or an unfetched URL reference. |
| [claims.json](claims.json) | 37 `REA-E-…` evidence/claim records, status/uncertainty, links, closure gate and target file hash. |
| [unknowns.json](unknowns.json) | 11 `REA-U-…` explicit open unknowns, severity and next probe. |
| [owners.json](owners.json) | 6 `REA-O-…` owners / lanes. |
| [gates.json](gates.json) | 4 `REA-G-…` gate records: one passing static ledger check, two GPU gates `skipped-unavailable`, one CI record `not-run`. |
| [gate_wrapper.py](gate_wrapper.py) | Small stdlib wrapper: runs the validator and emits a deterministic JSON receipt. |
| [test_ledger_validator.py](test_ledger_validator.py) | 16 standalone negative tests for the validator (stdlib `unittest`). |
| [verify_rea_evidence_ledger.py](../../../../scripts/verify_rea_evidence_ledger.py) | Fail-closed stdlib validator. |
| [convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml) | Required-check candidate workflow: validator, self-tests, wrapper, receipt artifact. No GPU or Cargo job. |

## ID namespace and provenance (important)

These identifiers are **ledger-local**, defined and validated here. They are **not** REA exported
`ev_…` / `unk_…` evidence ids and must never be presented as such:

| Prefix | Record |
|---|---|
| `REA-E-0001` | one claim/evidence record in [claims.json](claims.json) |
| `REA-S-0001` | one citation in [sources.json](sources.json) |
| `REA-U-0001` | one explicit unknown in [unknowns.json](unknowns.json) |
| `REA-O-…` | one owner in [owners.json](owners.json) |
| `REA-G-0001` | one gate in [gates.json](gates.json) |

The completion report §3.1 records that the prior in-scope Nanite/Niagara material contained no
`ev_…` ids, no exported bundle, and no machine-readable claim ledger (claim `REA-E-0002`). These
ids therefore carry only the meaning this schema gives them. Ids are stable and never renumbered:
when a claim changes meaning, add a new `REA-E` record and mark the old one `superseded` with a
`superseded_by` link.

## Schema summary

The authoritative field/type/enum definitions are in [schema.json](schema.json); the validator
loads that file, and any undeclared field is an error.

### Claim (`REA-E-…`)

Required fields:
`evidence_id`, `family`, `row_refs`, `claim`, `disposition`, `status`, `authority`, `uncertainty`,
`owner_id`, `source_ids`, `contradicting_source_ids`, `unknown_ids`, `gate_ids`, `closure_gate`,
`target`.

Optional: `superseded_by` (must be an existing `REA-E` id and is allowed only when `status` is
`superseded`), and `note`.

- `family`: `ledger | tessera | continuum | verification | matsynth | foil`.
- `row_refs`: report rows this claim touches, e.g. `T-01`, `C-02`, `P-05`, `M-05`, or a closure-board
  gap `G5`/`G6`/`G7`.
- `disposition`: `confirmed_gap | partial_progress | recorded_fix | recorded_result | constraint |
  unverified` — what the record does with the cited material.
- `status` (closure state): `open | partial | closed | verified | unknown | superseded`.
- `authority`: `observed` (literal source/asset observation or a recorded run), `derived`
  (conclusion from cited observations), `inferred` (analyst inference/external reading).
- `uncertainty`: `low | medium | high`.
- `target`: `{repo_path, file_sha256, crate|null, symbol, test_names[], line_start, line_end}`.
  `test_names` may be empty but every listed name must occur in the target file; `symbol` is required.
- `closure_gate`: the concrete evidence needed to close the row.

`source_ids` and `contradicting_source_ids` must resolve, must not overlap, and each `gate_ids`,
`unknown_ids` and owner link is checked in both directions. A `closed` claim needs a passing
test/runtime/perf/visual gate; `verified` additionally needs `authority=observed`,
`uncertainty=low`, a passing runtime/perf/visual gate (hardware identity required) and no open
high/critical unknown. A skipped or not-run gate can never close a claim. This seed has none.

### Source (`REA-S-…`)

`repo_file` sources record `source_id, kind, disposition ("read"), title, path, line_start,
line_end, sha256, excerpt_sha256, pin ("commit" | "worktree"), note`. `sha256` is the whole file.
`excerpt_sha256` is `sha256(UTF-8("\n".join(file_lines[line_start-1:line_end])))` with no trailing
newline. `url` sources record `url, checked_at, retrieval ("not_fetched"),
disposition ("external_reference"), note`; the validator never fetches a URL.

Tracked sources are pinned to the commit in `manifest.pin.repository_base_commit` and read with
`git show <commit>:<path>` (hence the workflow checkout uses `fetch-depth: 0`). Only artifacts added
by this change that are not in that commit (the new workflow) use `pin: "worktree"`. The manifest
is a snapshot: concurrent uncommitted edits after the pin are not silently accepted as evidence.
After committing code changes, update the pin, line ranges, hashes and target hashes and re-run.
`manifest.pin.worktree_clean_at_snapshot: true` and the empty `dirty_source_paths` describe this
pinned commit tree, not whatever happens to be uncommitted in a live worktree.

### Other records

- Unknown: `unknown_id, question, status (open|investigating|blocked|resolved|withdrawn), severity
  (low|medium|high|critical), required_authority, next_probe, owner_id, claim_ids[], resolution`.
  An open unknown must have `resolution: null`; a resolved/withdrawn one needs a non-empty resolution.
- Owner: `owner_id, name, lane, scope, paths[]`.
- Gate: `gate_id, name, kind (ledger_validation|test|runtime|perf|visual|ci|external_reference),
  status (pass|fail|skipped-unavailable|not-run), command, claim_ids[], required,
  hardware_required, hardware{adapter,backend,device_type}|null, skip_reason, receipt`. A non-pass
  gate must state a skip reason. A hardware-required pass gate must name a non-CPU/non-fallback
  adapter, and a runtime/perf/visual pass gate must require hardware identity.

## What the validator enforces (fail closed)

`python3 scripts/verify_rea_evidence_ledger.py` exits 1 on any of:

- record/manifest schema violations, including **unknown fields**, missing required fields and bad enums;
- manifest file hash mismatch or `record_count` mismatch (source drift);
- missing source path in the pinned commit (or worktree for `pin: worktree`), file hash mismatch,
  bad/out-of-range line numbers, an empty cited range, or an excerpt hash mismatch;
- duplicate ids, a source not referenced by any claim, missing source / unknown / gate / owner, or
  broken back-references between claims, unknowns and gates;
- skipped/not-run gates without a reason, a non-pass gate trying to close a claim, a hardware-required
  pass gate with CPU/fallback/none hardware, or a required gate not passing;
- missing target path, target hash mismatch, invalid target lines, or a missing `test_names` string;
- declared family count below the manifest floor, a required row with no claim, or declaring the
  full row ledger complete;
- a claim marked `verified` without observed authority, low uncertainty, a passing runtime/perf/visual
  gate and no open high-severity unknown;
- missing CI workflow/validator/wrapper or a workflow that does not mention the validator, wrapper,
  self-tests, required job name, workflow name, and `pull_request` / `workflow_dispatch` triggers.

It validates citation integrity and the closure-state contract. It does **not** adjudicate prose
truth, run Cargo/GPU tests, fetch URLs, or prove that a cited line supports the semantic claim.

## Run it

From the repository root:

```sh
python3 scripts/verify_rea_evidence_ledger.py
python3 docs/ports/convergence/rea/test_ledger_validator.py
python3 docs/ports/convergence/rea/gate_wrapper.py --output /tmp/rea-gate-receipt.json
```

Recorded local result for this snapshot:

```text
REA evidence ledger: OK (37 claims, 69 sources, 11 unknowns, 6 owners, 4 gates; verified=0; open unknowns=11; skipped gates=2; pin=5dee9fc)
Ran 16 tests ... OK
gate_wrapper: exit 0, gpu_checks_executed=false, gate_status_counts={"not-run":1,"pass":1,"skipped-unavailable":2}
```

The wrapper receipt is deterministic (sorted JSON, no timestamps/absolute paths) and includes the
manifest hash, ledger JSON file hashes, record counts and gate status counts. It is static ledger
evidence only.

## CI: what this does and does not enforce

[.github/workflows/convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml)
defines job **`rea-evidence-ledger`** (display name *REA evidence ledger (required)*) on
`ubuntu-latest`, triggered by `pull_request`, pushes to `main`, and `workflow_dispatch`. It runs the
validator, the validator self-tests, the deterministic wrapper and uploads the receipt artifact.
`permissions: contents: read`; no secrets or write permission.

This workflow is a **required-check candidate**. The repository cannot by itself prove branch
protection: an administrator must mark the job as required for the default branch. It has **not**
run on GitHub Actions as part of authoring this seed, and no branch-protection state is recorded.
See `REA-U-0011`.

There is **no GPU job, no Cargo test, no runtime capture and no performance/visual measurement** in
this workflow. The two GPU gates (`REA-G-0002` Tessera, `REA-G-0003` Continuum) are explicitly
`skipped-unavailable` because no self-hosted GPU runner is provisioned. This is not "CI enforces
GPU gates". The old report P-05 gap (tests can return early without a device; `invariants_held` can
stay true with no adapter) is not closed by this static check.

## Seed coverage and what is deliberately not claimed

Claims by family: ledger 5, tessera 8, continuum 7, verification 5, matsynth 8, foil 4.
Status: open 21, partial 12, unknown 2, superseded 2, verified 0, closed 0.
Authority: observed 19, derived 17, inferred 1. Uncertainty: low 30, medium 4, high 3.

The seed covers these report rows: `T-01`, `T-02`, `T-03`, `C-01`, `C-02`, `C-11`, `C-12`, `C-18`,
`P-01`, `P-05`, `M-01` … `M-06`, and closure-board gaps `G5`, `G6`, `G7`.

It does **not** disposition every declared row (`T-01…T-18`, `C-01…C-19`, `P-01…P-08`,
`M-01…M-13`): unmentioned rows remain unknown, not covered (see `REA-U-0009`). It does not enumerate
the UE 5.9.0 CL 61469031 boundary at all (see `REA-U-0001`); the counts and paths in the completion
report are cited as the report's facts, not re-measured. URLs are unfetched external references
(`REA-U-0010`). The two GPU gates are unavailable (`REA-U-0002`, `REA-U-0003`). Verification
receipt/CI gaps are open (`REA-U-0004`, `REA-U-0011`). MatSynth parity, density, gutter and dense
truth remain open (`REA-U-0006`…`REA-U-0008`).

Review rules for adding new records are the completion report §3.3 closure rules: a `verified` row
needs direct observed evidence, a passing runtime gate on the named hardware/path, and no open
high-severity unknown; inference never closes a row; and "superseded" needs a named replacement
evidence id. Keeping those rules in the schema is the point of this gate.
