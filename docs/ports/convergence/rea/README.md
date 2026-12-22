# Continuum / Tessera / MatSynth — REA evidence ledger (Wave C refresh)

**Snapshot date:** 2026-12-21
**Pinned source commit:** `b59fcc900039b12caa7a2dae947595eb6e1ad4ca` (`b59fcc9`)
**Mode:** ENGINE R&D / Track X convergence
**Authorities:** [completion report](../../../design/continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../../../design/continuum-tessera-next-wave-brief.md) ·
[closure board](../../../design/continuum-tessera-closure-board.md)

This is the Wave C refresh of the ledger seed for closure-board gaps **G5** (no REA evidence
ledger or recorded source manifest) and **G6** (no enforced CI/GPU/perf gate). It keeps the
seed's fail-closed validator and adds repo-pinned evidence for the Wave C receipts. It is
still **not** the full UE source-boundary disposition, not an exported REA Evidence bundle,
and not proof that Tessera or Continuum is live, complete or superseding.

Snapshot counts: **49 claim records, 118 source citations, 15 unknowns (10 open, 2 blocked,
3 resolved), 6 owners and 9 gates**. Claims by status: **open 19, partial 19, unknown 2,
superseded 6, verified 3, closed 0**. Authority: observed 31, derived 17, inferred 1.

## What "verified" means in this snapshot (read this first)

Three claims are `verified` and **all three are proof-scoped**:

| verified claim | what it measured | gate |
|---|---|---|
| `REA-E-0040` | the headless Tessera GPU-resident VisBuf proof on Apple M5 Metal (`t01_closed=false`, `ta_closed=false`, `visible_frame_receipt=false`) | `REA-G-0005` runtime pass |
| `REA-E-0043` | the 160-particle Continuum persistent-runner + unified-renderer proof on Apple M5 Metal (`status: pass`, 16/16 checks) | `REA-G-0006` runtime pass |
| `REA-E-0045` | the all-12-region mip-tail unified-renderer proof on Apple M5 Metal (still a diagnostic capture) | `REA-G-0007` runtime pass |

Each meets the schema's `verified` rule: observed authority, low uncertainty, a passing
runtime gate with a named hardware adapter and no open high/critical unknown attached to that
claim. They do **not** close a closure-board row: T-01 has open/partial records
`REA-E-0039`/`REA-E-0041`, C-02 has `REA-E-0042`/`REA-E-0044` and G2's production route has
`REA-E-0046`. The main-view/production gates `REA-G-0002` and `REA-G-0003` are still
`skipped-unavailable`. **No claim is `closed`.** No: the verified claims are proof-scoped and
no main-view or production claim is made.

The five new gate records (`REA-G-0005`…`0009`) are local proof gates backed by committed
receipts at the pin. They are not CI jobs: the convergence workflow still runs only Python
ledger checks and never ran on GitHub Actions.

## Files

| File | Purpose |
|---|---|
| [manifest.json](manifest.json) | Versioned manifest: pin, file SHA-256s/counts, coverage floor, required gates, CI wiring. |
| [schema.json](schema.json) | Ledger-local JSON Schema for every record and the manifest (draft 2020-12 subset). |
| [sources.json](sources.json) | 118 `REA-S-…` citations: repo path + line range + whole-file and excerpt SHA-256, or an unfetched URL reference. |
| [claims.json](claims.json) | 49 `REA-E-…` evidence/claim records, status/uncertainty, links, closure gate and target file hash. |
| [unknowns.json](unknowns.json) | 15 `REA-U-…` unknowns, severity, next probe and resolution. |
| [owners.json](owners.json) | 6 `REA-O-…` owners / lanes. |
| [gates.json](gates.json) | 9 `REA-G-…` gates: ledger validation pass, three hardware proof runtime passes, two test gates, two GPU gates `skipped-unavailable`, one CI record `not-run`. |
| [gate_wrapper.py](gate_wrapper.py) | Small stdlib wrapper: runs the validator and emits a deterministic JSON receipt. |
| [test_ledger_validator.py](test_ledger_validator.py) | 16 standalone tests for the validator (stdlib `unittest`). |
| [verify_rea_evidence_ledger.py](../../../../scripts/verify_rea_evidence_ledger.py) | Fail-closed stdlib validator. |
| [convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml) | Required-check candidate workflow: validator, self-tests, wrapper, receipt artifact. No GPU or Cargo job. |

## Wave C refresh: what changed from the seed

- **Pin migrated** `5dee9fc` → `b59fcc9`. All 66 commit-pinned source blobs were re-read and
  re-hashed at the new pin. 35 whole-file source hashes changed; the cited excerpt text stayed
  identical for 33 of those. Two ranges moved and were re-pointed:
  `REA-S-0034` → `gpu_particles_advanced.rs:1791-1806` (`dispatch_inner`'s stateless upload
  branch; title/note revised) and `REA-S-0036` → `unified_pipeline.rs:851-879`.
  16 target file hashes were refreshed; two shifted target ranges were re-pointed
  (`REA-E-0015` → `1736-1744`, `REA-E-0016` → `851-879`). `REA-S-0007` (the workflow) moved
  from `pin: worktree` to `pin: commit` because it now exists at the pin.
- **48 new source citations** (`REA-S-0070`…`0117`) cover the Wave C READMEs, receipts,
  manifests, tests, the changed WGSL and the new renderer/runner code. One further worktree
  citation (`REA-S-0118`) covers this README's recorded run block.
- **12 new claim records** `REA-E-0038`…`0049`: the ledger refresh, the three proof-scoped
  verified measurements, the remaining Tessera/Continuum/mip-tail limits, the relief
  local-slope fix and its residual, and dense-truth v2.
- **5 new gates** `REA-G-0005`…`0009`: three runtime passes on Apple M5 Metal (Tessera
  headless VisBuf, Continuum persistent runtime, all-region mip-tail), the causal_matsynth
  test gate and the dense-truth v2 T1 readout gate. The two old GPU closure gates stay
  `skipped-unavailable`; the CI gate stays `not-run`.
- **4 claim rows were superseded** by refreshed records: `REA-E-0001` → `REA-E-0038`,
  `REA-E-0015` → `REA-E-0042`, `REA-E-0031` → `REA-E-0045`, `REA-E-0032` → `REA-E-0049`
  (the previous seed supersessions `REA-E-0021`→`0022` and `REA-E-0025`→`0026` remain).
  `REA-E-0011` advanced open → partial (legacy `execute()` still reads back; the new
  GPU-resident path is `REA-E-0039`/`0040`).
- **Unknowns reclassified with reasons**: `REA-U-0003`, `REA-U-0006` and `REA-U-0008` were
  resolved (their narrow premises were answered by Wave C) and replaced by narrower records
  `REA-U-0012` (C-02 production/perf blockers), `REA-U-0013` (relief residual, medium),
  `REA-U-0014` (T3 dense truth, high) and `REA-U-0015` (mip-tail production/gutter, medium).
  `REA-U-0002` (Tessera T-01/T-A) was rewritten in place: the headless receipt is observed,
  but main-view/present, HW-routed triangles, cap, DAG/streaming and material binding remain
  open. `REA-U-0001` is **blocked** on an authorized UE tree; `REA-U-0011` is **blocked** on
  a GitHub Actions run and branch protection. Active unknowns: **12** (10 open + 2 blocked);
  total 15.
- **Worktree caveat:** at the snapshot the live worktree also held concurrent, uncommitted
  Wave D edits and new files outside this pin. They are not cited or validated here. All
  commit-pinned sources and targets are read with `git show b59fcc9:<path>`; only this README
  section (`REA-S-0118`) is read from the worktree because it is the refresh itself.
- **Closure-board counts:** the closure board's Wave C outcome row still records the pre-refresh
  seed numbers (37 claims, 69 sources, 11 unknowns, `verified=0`). This README and manifest are
  the post-refresh snapshot (49/118/15, `verified=3`, proof-scoped).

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
  gap `G1`…`G7`.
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
high/critical unknown **on that claim**. A skipped or not-run gate can never close a claim.
The three proof-scoped verified claims are the only ones at this snapshot; the proof-scope
caveat is repeated in their text, `closure_gate` and `note`.

### Source (`REA-S-…`)

`repo_file` sources record `source_id, kind, disposition ("read"), title, path, line_start,
line_end, sha256, excerpt_sha256, pin ("commit" | "worktree"), note`. `sha256` is the whole file.
`excerpt_sha256` is `sha256(UTF-8("\n".join(file_lines[line_start-1:line_end])))` with no trailing
newline. `url` sources record `url, checked_at, retrieval ("not_fetched"),
disposition ("external_reference"), note`; the validator never fetches a URL.

Tracked sources are pinned to the commit in `manifest.pin.repository_base_commit` and read with
`git show <commit>:<path>` (hence the workflow checkout uses `fetch-depth: 0`). Sources that were
not in the pinned commit at snapshot time can use `pin: "worktree"`; at this snapshot that is
only the refreshed README citation `REA-S-0118`. The manifest is a snapshot: concurrent
uncommitted edits after the pin are not silently accepted as evidence.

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
REA evidence ledger: OK (49 claims, 118 sources, 15 unknowns, 6 owners, 9 gates; verified=3; open unknowns=12; skipped gates=2; pin=b59fcc9)
Ran 16 tests ... OK
gate_wrapper: exit 0, gpu_checks_executed=false, gpu_gate_pass_records=3, verified_claims=3, gate_status_counts={"not-run":1,"pass":6,"skipped-unavailable":2}
```

The wrapper receipt is deterministic (sorted JSON, no timestamps/absolute paths) and includes the
manifest hash, ledger JSON file hashes, record counts, gate status counts, `verified_claims`
and `gpu_gate_pass_records`. **`gpu_checks_executed` is always false for the wrapper**: it only
runs the Python validator. The three pass runtime/perf/visual gates are recorded local proof
evidence, not checks the wrapper or CI executes.

## CI: what this does and does not enforce

[.github/workflows/convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml)
defines job **`rea-evidence-ledger`** (display name *REA evidence ledger (required)*) on
`ubuntu-latest`, triggered by `pull_request`, pushes to `main`, and `workflow_dispatch`. It runs the
validator, the validator self-tests, the deterministic wrapper and uploads the receipt artifact.
`permissions: contents: read`; no secrets or write permission.

This workflow is a **required-check candidate**. The repository cannot by itself prove branch
protection: an administrator must mark the job as required for the default branch. It has **not**
run on GitHub Actions as of this snapshot, and no branch-protection state is recorded.
See `REA-U-0011` (blocked).

There is **no GPU job, no Cargo test, no runtime capture and no performance/visual measurement** in
this workflow. The two GPU closure gates (`REA-G-0002` Tessera main view, `REA-G-0003` Continuum
production) are explicitly `skipped-unavailable` because no self-hosted GPU runner is provisioned.
This is not "CI enforces GPU gates". The old report P-05 gap (tests can return early without a
device; `invariants_held` can stay true with no adapter) is not closed by this static check; the
Wave C proof binaries and module tests that ran locally are recorded only as the proof-scope
gates above.

## Coverage and what is deliberately not claimed

Claims by family: ledger 6, tessera 11, continuum 10, verification 5, matsynth 13, foil 4.

The ledger covers these report rows: `T-01`, `T-02`, `T-03`, `C-01`, `C-02`, `C-11`, `C-12`, `C-18`,
`P-01`, `P-05`, `M-01` … `M-06`, and closure-board gaps `G1`, `G2`, `G3`, `G4`, `G5`, `G6`, `G7`.

It does **not** disposition every declared row (`T-01…T-18`, `C-01…C-19`, `P-01…P-08`,
`M-01…M-13`): unmentioned rows remain unknown, not covered (see `REA-U-0009`). It does not enumerate
the UE 5.9.0 CL 61469031 boundary at all (see `REA-U-0001`, blocked); the counts and paths in the
completion report are cited as the report's facts, not re-measured. URLs are unfetched external
references (`REA-U-0010`). MatSynth parity, T3 dense truth, gutter and production routes remain
open (`REA-U-0013`, `REA-U-0014`, `REA-U-0015`). The main-view and production gates are unavailable
(`REA-U-0002`); verification receipt/CI gaps are open (`REA-U-0004`, `REA-U-0011`).

**Explicitly not claimed at this pin:** T-01 or T-A closed; C-02 closed; production Tessera or
Continuum integration; a production Continuum particle producer; DAG, streaming, 1M-triangle
gate, general material binding; alive compaction/indirect particle draw or 100k/60Hz timing;
a production mip-tail sampler, gutter repack or mesh bake; relief parity; T3 dense truth, AO or
silhouette; a UE source boundary; or a GitHub Actions run / branch protection.

Review rules for adding new records are the completion report §3.3 closure rules: a `verified` row
needs direct observed evidence, a passing runtime gate on the named hardware/path, and no open
high-severity unknown; inference never closes a row; and "superseded" needs a named replacement
evidence id. Keeping those rules in the schema is the point of this gate.
