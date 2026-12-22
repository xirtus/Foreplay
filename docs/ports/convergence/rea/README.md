# Continuum / Tessera / MatSynth — REA evidence ledger (Wave G refresh)

**Snapshot date:** 2026-12-22
**Pinned source commit:** `8b65c857c294e9ea2be1001855bb0bfecca27b2c` (`8b65c85`)
**Mode:** ENGINE R&D / Track X convergence
**Authorities:** [completion report](../../../design/continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../../../design/continuum-tessera-next-wave-brief.md) ·
[closure board](../../../design/continuum-tessera-closure-board.md)

This is the Wave G refresh of the ledger seed for closure-board gaps **G5** (no REA evidence
ledger or recorded source manifest) and **G6** (no enforced CI/GPU/perf gate). The Wave C snapshot
was pinned to `b59fcc9`; this refresh re-pins to `8b65c85`, re-reads every commit-pinned source
and target, and adds the Wave D-G receipts (Tessera T-A gate, DAG hierarchy, work-item cap,
eframe host, holes fix, 1M LOD0 draw, Continuum indirect/spawn/sub-emitter/timing, T3 truth/AO,
trim route/runtime and gutter repack, IR recipes, Cargo CI).

It is still **not** the full UE source-boundary disposition, not an exported REA Evidence bundle,
and not proof that Tessera or Continuum is live, complete or superseding.

Snapshot counts: **76 claim records, 158 source citations, 15 unknowns (10 open, 2 blocked,
3 resolved), 6 owners and 31 gates**. Claims by status: **open 15, partial 26, unknown 2,
superseded 20, verified 13, closed 0**. Authority: observed 58, derived 17, inferred 1.

**Snapshot caveat.** `8b65c85` was `HEAD` at the start of this refresh. The working tree was
**not clean** (concurrent uncommitted feature-code and docs edits existed; `manifest.pin` records
this and `dirty_source_paths`). Every commit-pinned source and target is read with
`git show 8b65c85:<path>`; concurrent uncommitted edits (for example the uncommitted Wave H
closure-board section) are **not** cited. The refreshed ledger files themselves are uncommitted
worktree files and are cited only through the worktree-pinned ledger README source `REA-S-0118`.

## What "verified" means in this snapshot (read this first)

Thirteen claims are `verified` and **all thirteen are proof-scoped**:

| verified claim | what it measured | gate |
|---|---|---|
| `REA-E-0040` | Wave C headless Tessera GPU-resident VisBuf proof on Apple M5 Metal (`t01_closed=false`, `ta_closed=false`) | `REA-G-0005` |
| `REA-E-0043` | Wave C 160-particle Continuum persistent-runner + unified-renderer proof (16/16) | `REA-G-0006` |
| `REA-E-0045` | Wave C all-12-region mip-tail unified-renderer proof (diagnostic capture) | `REA-G-0007` |
| `REA-E-0056` | Wave E Tessera T-A gate capture: mask IoU 0.999004, depth p95 1.270e-5, zero-copy gate host 5 frames, `ta_closed=true` for the capture; `t01_closed=false` | `REA-G-0010` |
| `REA-E-0058` | Wave E Continuum 100k indirect/compaction proof (22/22); 119 steady steps zero uploads/allocs; p95 not robust, encoder timing NOT_MEASURED | `REA-G-0012` |
| `REA-E-0062` | Wave F complete cluster DAG (20,971 nodes) + CPU top-down cut equals flat GPU oracle 50/50 views | `REA-G-0016` |
| `REA-E-0063` | Wave F removal of the fixed 2,048 work-item cap; 3,072-item cut renders; extra 4 B/px | `REA-G-0017` |
| `REA-E-0064` | Wave F same-device stock eframe handoff + headless zero-copy frames 5/6; actual window unverified | `REA-G-0018` |
| `REA-E-0065` | Wave F Continuum spawn/burst channel (25/25), no per-step full-state upload | `REA-G-0019` |
| `REA-E-0067` | Wave F PlayerRuntime trim-material attach/select route (12/12), cached Arc, 72.79% px changed | `REA-G-0021` |
| `REA-E-0068` | Wave G 373-hole fix: no-backface control is not the cause; global-grid-snap gives 0 holes | `REA-G-0022` |
| `REA-E-0069` | Wave G complete LOD0 leaf cut drawn: 7,923 clusters / 1,006,560 triangles, 399,234 covered px, 0 holes | `REA-G-0023` |
| `REA-E-0070` | Wave G resident sub-emitters (17/17), 100k capacity, deterministic, no cascade | `REA-G-0024` |

Each meets the schema's `verified` rule: observed authority, low uncertainty, a passing
runtime/perf/visual gate with a named hardware adapter and no open high/critical unknown attached
to that claim. They do **not** close a closure-board row. **No claim is `closed`.** The main-view
and production gates `REA-G-0002` (Tessera live main view) and `REA-G-0003` (Continuum production)
are still `skipped-unavailable`; the open gap records `REA-E-0073` (T-01/T-A), `REA-E-0074`
(C-02), `REA-E-0075` (trim/mip-tail) and `REA-E-0076` (dense truth) carry the remaining gaps and
the high-severity unknowns `REA-U-0002` (T-01) and `REA-U-0012` (C-02).

The new gates `REA-G-0010`…`0031` are local proof gates backed by committed receipts at the
pin. They are not CI jobs: the convergence workflow runs Python ledger checks and one
path-filtered CPU Cargo job, and has never run on GitHub Actions.

## Files

| File | Purpose |
|---|---|
| [manifest.json](manifest.json) | Versioned manifest: pin, file SHA-256s/counts, coverage floor, required gates, CI wiring. |
| [schema.json](schema.json) | Ledger-local JSON Schema for every record and the manifest (draft 2020-12 subset). |
| [sources.json](sources.json) | 158 `REA-S-…` citations: repo path + line range + whole-file and excerpt SHA-256, or an unfetched URL reference. |
| [claims.json](claims.json) | 76 `REA-E-…` evidence/claim records, status/uncertainty, links, closure gate and target file hash. |
| [unknowns.json](unknowns.json) | 15 `REA-U-…` unknowns, severity, next probe and resolution. |
| [owners.json](owners.json) | 6 `REA-O-…` owners / lanes. |
| [gates.json](gates.json) | 31 `REA-G-…` gates: ledger validation, test, runtime, two GPU gates `skipped-unavailable`, one CI record `not-run`. |
| [gate_wrapper.py](gate_wrapper.py) | Small stdlib wrapper: runs the validator and emits a deterministic JSON receipt. |
| [test_ledger_validator.py](test_ledger_validator.py) | 16 standalone tests for the validator (stdlib `unittest`). |
| [verify_rea_evidence_ledger.py](../../../../scripts/verify_rea_evidence_ledger.py) | Fail-closed stdlib validator. |
| [convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml) | Required-check candidate workflow: validator, self-tests, wrapper, receipt artifact, path-filtered `cargo-foreplay-ir-tests`, `gpu-gate-guard` skipped-unavailable. No GPU job. |

## Wave G refresh: what changed from the Wave C snapshot

- **Pin migrated** `b59fcc9` → `8b65c857`. All 115 commit-pinned repository file citations were
  re-read at HEAD: 59 whole-file source hashes changed, 25 excerpts had moved (14 relocations by
  exact text match plus 11 manual re-points); 30 of the 49 old claim targets had a changed file
  hash and were re-hashed, with the moved target ranges re-pointed. The Wave C snapshot text is
  preserved on superseded records (their IDs are never renumbered).
- **40 new source citations** (`REA-S-0119`…`0158`) cover the Wave D-G READMEs, receipts,
  closure-board outcome rows, the cap constants/renderer, DAG validation/traversal, eframe host,
  spawn/sub-emitter, trim attachment, timing code and the T3 AO/gutter scripts.
- **27 new claim records** `REA-E-0050`…`0076` cover: the refreshed ledger itself; Wave D
  Tessera editor view, Continuum producer, relief residual probe, IR recipes, trim route; Wave E
  T-A gate, first DAG slice, Continuum indirect/scale, IR recipe consumer, T3 dense truth, Cargo
  CI gates; Wave F DAG hierarchy, work-item cap, eframe host, spawn/burst, T3 AO, trim runtime;
  Wave G holes fix, 1M LOD0 draw, resident sub-emitters, gutter repack, timing partial; and four
  refreshed remaining-gap records.
- **22 new gate records** `REA-G-0010`…`0031`: the passing Wave D-G proof/test gates (Apple M5 /
  Metal / IntegratedGpu where a GPU was used; CPU-only deterministic scripts for T3 truth/AO,
  gutter validation, IR recipe tests, Cargo CI local wrapper and relief residual tests).
- **10 Wave C claims were superseded** by refreshed records: `REA-E-0004`/`0023` → `0061`,
  `0012` → `0063`, `0018` → `0054`, `0019` → `0058`, `0038` → `0050`, `0041` → `0073`, `0044` →
  `0074`, `0046` → `0075`, `0049` → `0076`. Four new intermediate records were themselves
  superseded by later slices: `0051` → `0056`, `0052` → `0074`, `0055` → `0067`, `0057` → `0062`.
- **Unknowns reworded to the current state** (no ID/status changes): `REA-U-0002` (T-01/T-A:
  headless only, CPU hierarchy, no HW raster/streaming/frame time), `REA-U-0012` (C-02: no
  production scene/cook, 100k encoder timing NOT_MEASURED, no cascade), `REA-U-0013` (relief
  residual after probes ruled out env_amp/shadow-step), `REA-U-0014` (T3 own-asset measured, T2/T4
  absent), `REA-U-0015` (trim route and gutter repack exist; no production sampler/cook, no GPU
  sampler capture, no UV assignment). Active unknowns: **12** (10 open + 2 blocked); total 15.
- **Manifest** pin/date/scope/authority/floors/file hashes are recomputed to this snapshot. The
  worktree was dirty (concurrent edits) so `worktree_clean_at_snapshot=false` and
  `dirty_source_paths` lists the observed paths; no concurrent uncommitted material is cited.
- **No row closed.** T-01, C-02, T-A (beyond the gate capture scope) and the remaining G1-G7
  rows stay open or partial exactly as the remaining-gap claims state.

## What the Wave D-G evidence adds (summary)

- **Wave D**: editor `ViewMode3D::TesseraVisBuf` headless capture (IoU 0.9314, fixed in Wave E);
  `PlayerRuntime` `ContinuumParticleProducer` (`particles: Some`); relief residual probes found no
  adopted change; data-only `ContinuumRecipe`/`TesseraGeometryRecipe`; mip-tail route loader.
- **Wave E**: T-A gate capture (IoU 0.999004, depth p95 1.270e-5, gate-host zero-copy 5 frames);
  first DAG/cull slice; 100k alive compaction + `draw_indirect` (22/22); IR recipe consumer;
  T3 own-asset silhouette/depth truth; path-filtered Cargo CI job + local wrapper receipt.
- **Wave F**: complete cluster DAG + CPU top-down traversal (50/50 flat-oracle match); fixed
  2,048 work-item cap removed (3,072-item cut); same-device eframe host headless zero-copy;
  spawn/burst channel (25/25); T3 AO (MAE 0.0218/0.0216, p95 0.0902/0.0936); PlayerRuntime trim
  attach/select route (12/12).
- **Wave G**: 373 interior holes → 0 with `HighPrecision16B` + `GlobalGridSnap 2^-12 m`;
  complete LOD0 leaf cut 1,006,560 tris / 7,923 clusters drawn with 0 holes; resident sub-emitter
  proof (17/17, no cascade); gutter-safe 12-region atlas repack (19/19, 90.74% padded coverage);
  full-frame GPU timing PARTIAL (empty-pass bug fixed, valid 64×64 control, 100k NOT_MEASURED).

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
- `disposition`: `confirmed_gap | partial_progress | recorded_fix | recorded_result | constraint
  | unverified` — what the record does with the cited material.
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
The thirteen proof-scoped verified claims are the only ones at this snapshot; the proof-scope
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
REA evidence ledger: OK (76 claims, 158 sources, 15 unknowns, 6 owners, 31 gates; verified=13; open unknowns=12; skipped gates=2; pin=8b65c85)
Ran 16 tests ... OK
gate_wrapper: exit 0, gpu_checks_executed=false, gpu_gate_pass_records=19, verified_claims=13, gate_status_counts={"not-run":1,"pass":28,"skipped-unavailable":2}
```

The wrapper receipt is deterministic (sorted JSON, no timestamps/absolute paths) and includes the
manifest hash, ledger JSON file hashes, record counts, gate status counts, `verified_claims`
and `gpu_gate_pass_records`. **`gpu_checks_executed` is always false for the wrapper**: it only
runs the Python validator. The recorded pass runtime/perf/visual gates are ledger evidence, not
checks the wrapper or CI executes.

## CI: what this does and does not enforce

[.github/workflows/convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml)
now has three jobs (Wave E G6b added the last two):

- `rea-evidence-ledger` — display name *REA evidence ledger (required)*, `ubuntu-latest`,
  triggered by `pull_request`, pushes to `main`, and `workflow_dispatch`; runs the validator,
  the validator self-tests, the deterministic wrapper and uploads the receipt artifact.
- `changes` — classifies changed paths (path-filtered Cargo relevance).
- `cargo-foreplay-ir-tests` — path-filtered `cargo test -p foreplay-ir --locked` on `ubuntu-latest`.
- `gpu-gate-guard` — explicitly `skipped-unavailable`; records that no GPU runner exists.

`permissions: contents: read`; no secrets or write permission.

This workflow is a **required-check candidate**. The repository cannot by itself prove branch
protection: an administrator must mark the job as required for the default branch. It has **not**
run on GitHub Actions as of this snapshot, and no branch-protection state is recorded.
See `REA-U-0011` (blocked). There is **no GPU job, no runtime capture and no performance/visual
measurement** in this workflow. The two GPU closure gates (`REA-G-0002` Tessera main view,
`REA-G-0003` Continuum production) are explicitly `skipped-unavailable` because no self-hosted GPU
runner is provisioned. This is not "CI enforces GPU gates". The old report P-05 gap (tests can
return early without a device; `invariants_held` can stay true with no adapter) is not closed by
this static check; the recorded proof gates are local receipts only.

## Coverage and what is deliberately not claimed

Claims by family: ledger 7, tessera 20, continuum 18, verification 6, matsynth 21, foil 4.

The ledger covers these report rows: `T-01`, `T-02`, `T-03`, `C-01`, `C-02`, `C-11`, `C-12`, `C-18`,
`P-01`, `P-05`, `M-01` … `M-06`, and closure-board gaps `G1`, `G2`, `G3`, `G4`, `G5`, `G6`, `G7`.

It does **not** disposition every declared row (`T-01…T-18`, `C-01…C-19`, `P-01…P-08`,
`M-01…M-13`): unmentioned rows remain unknown, not covered (see `REA-U-0009`). It does not enumerate
the UE 5.9.0 CL 61469031 boundary at all (see `REA-U-0001`, blocked); the counts and paths in the
completion report are cited as the report's facts, not re-measured. URLs are unfetched external
references (`REA-U-0010`). MatSynth parity, dense truth and production routes remain open
(`REA-U-0013`, `REA-U-0014`, `REA-U-0015`). The main-view and production gates are unavailable
(`REA-U-0002`); verification receipt/CI gaps are open (`REA-U-0004`, `REA-U-0011`).

**Explicitly not claimed at this pin:** T-01 closed; a windowed main-view or actual eframe-window
zero-copy present; C-02 closed; production Tessera or Continuum integration; a production
Continuum particle producer; GPU hierarchy dispatch, streaming, mixed-LOD reduction or
mode-2 hardware rasterization; general material binding; alive compaction/indirect particle draw
timing beyond the recorded 100k receipt; a trustworthy 100k encoder-level GPU timing or 60 Hz
frame budget; sub-emitter cascade; a production mip-tail sampler, gutter GPU/GI capture or mesh
bake; UV assignment or per-triangle density; relief parity; T2/T4/AAA dense truth, an
engine-renderer AO comparison or full plan-gate closure; a UE source boundary; or a GitHub
Actions run / branch protection.

Review rules for adding new records are the completion report §3.3 closure rules: a `verified` row
needs direct observed evidence, a passing runtime gate on the named hardware/path, and no open
high-severity unknown; inference never closes a row; and "superseded" needs a named replacement
evidence id. Keeping those rules in the schema is the point of this gate. **No closure-board row
is closed by this refresh.**
