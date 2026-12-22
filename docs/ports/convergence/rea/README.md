# Continuum / Tessera / MatSynth — REA evidence ledger (Wave H/I refresh)

**Snapshot date:** 2026-12-22
**Pinned source commit:** `4f881f9af72cad7faecac961431f7b0048631e4e` (`4f881f9a`, Wave I closure)
**Mode:** ENGINE R&D / Track X convergence
**Authorities:** [completion report](../../../design/continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../../../design/continuum-tessera-next-wave-brief.md) ·
[closure board](../../../design/continuum-tessera-closure-board.md)

This is the Wave H/I refresh of the ledger seed for closure-board gaps **G5** (no REA evidence
ledger or recorded source manifest) and **G6** (no enforced CI/GPU/perf gate). The Wave G snapshot
was pinned to `8b65c85`; this refresh re-pins to `4f881f9a` (the Wave I closure commit), re-reads
every commit-pinned source and target, and adds the Wave H/I receipts: GPU hierarchy traversal,
hwqueue compute fallback, page streaming, timing v2 **STILL NOT_MEASURED**, sub-emitter cascade,
perf comparison, GPU-driven visbuf, 100k runtime, five effects, scorecard, cook artifact seed and
the locked-console window blocker.

It is still **not** the full UE source-boundary disposition, not an exported REA Evidence bundle,
and not proof that Tessera or Continuum is live, complete or superseding.

Snapshot counts: **93 claim records, 252 source citations, 16 unknowns (10 open, 3 blocked,
3 resolved), 6 owners and 44 gates**. Claims by status: **open 14, partial 30, unknown 2,
superseded 28, verified 19, closed 0**. Authority: observed 75, derived 17, inferred 1.

**Snapshot caveat.** `4f881f9a` is the Wave I closure commit pinned for this snapshot. While the
refresh ran, `HEAD` advanced to newer Round 55 commits with concurrent code and docs changes; those
later commits are not cited. Every commit-pinned source and target is read with
`git show 4f881f9a:<path>`. The working tree was **not clean** at snapshot time (concurrent
uncommitted feature-code and docs edits existed; `manifest.pin` records this and
`dirty_source_paths`). The refreshed ledger files themselves are uncommitted worktree files and are
cited only through the worktree-pinned ledger README source `REA-S-0118`.

## What "verified" means in this snapshot (read this first)

Nineteen claims are `verified` and **all nineteen are proof-scoped**:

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
| `REA-E-0077` | Wave H GPU hierarchy traversal: 50/50 sweep set == CPU oracle == flat GPU cull, 4 dispatches / 329 workgroups per cull, 20,971-node | `REA-G-0032` |
| `REA-E-0078` | Wave H hwqueue compute fallback: 26,190 hw px, coverage 870→27,060 (31.1×), IoU 0.999778 vs software-split control | `REA-G-0033` |
| `REA-E-0079` | Wave H page streaming: 12 pages / 95,664 B, evict page 8 removes 17,473 px, reload bit-identical, 2-slot LRU | `REA-G-0034` |
| `REA-E-0081` | Wave H 2-generation cascade: 100k children, 17/17, overflow 0, 0 post-seed uploads/allocs | `REA-G-0036` |
| `REA-E-0083` | Wave I GPU-driven visbuf: 4,096 selected/produced, 0 depth/rgba8/identity mismatches, 50/50 sweep, 16 steady frames 0 allocs | `REA-G-0038` |
| `REA-E-0084` | Wave I 100k runtime: 19/19, 100,000→47,420 alive, 23 post-seed frames zero uploads/allocs, GPU timing NOT_MEASURED | `REA-G-0039` |
| `REA-E-0085` | Wave I five canonical effects: 70/70, five distinct on hashes, data-only matrix and edits | `REA-G-0040` |

Each meets the schema's `verified` rule: observed authority, low uncertainty, a passing
runtime/perf/visual gate with a named hardware adapter and no open high/critical unknown attached
to that claim. They do **not** close a closure-board row. **No claim is `closed`.** The main-view
and production gates `REA-G-0002` (Tessera live main view) and `REA-G-0003` (Continuum production)
are still `skipped-unavailable`; the open gap records `REA-E-0090` (T-01/T-A), `REA-E-0091`
(C-02), `REA-E-0092` (trim/mip-tail) and `REA-E-0093` (dense truth) carry the remaining gaps and
the high-severity unknowns `REA-U-0002` (T-01), `REA-U-0012` (C-02) and `REA-U-0016` (blocked real
window capture).

The Wave H/I proof gates `REA-G-0032`…`0044` are local gates backed by receipts at the pin (one
failed timing gate `REA-G-0035`, one skipped-unavailable window gate `REA-G-0043`, CPU scorecard /
cook tests and the 16-test self-test gate). They are not CI jobs: the convergence workflow runs
Python ledger checks and one path-filtered CPU Cargo job, and has never run on GitHub Actions.

## Files

| File | Purpose |
|---|---|
| [manifest.json](manifest.json) | Versioned manifest: pin, file SHA-256s/counts, coverage floor, required gates, CI wiring. |
| [schema.json](schema.json) | Ledger-local JSON Schema for every record and the manifest (draft 2020-12 subset). |
| [sources.json](sources.json) | 252 `REA-S-…` citations: repo path + line range + whole-file and excerpt SHA-256, or an unfetched URL reference. |
| [claims.json](claims.json) | 93 `REA-E-…` evidence/claim records, status/uncertainty, links, closure gate and target file hash. |
| [unknowns.json](unknowns.json) | 16 `REA-U-…` unknowns, severity, next probe and resolution. |
| [owners.json](owners.json) | 6 `REA-O-…` owners / lanes. |
| [gates.json](gates.json) | 44 `REA-G-…` gates: 39 pass, 1 failed timing gate, 3 GPU gates `skipped-unavailable`, 1 CI record `not-run`. |
| [gate_wrapper.py](gate_wrapper.py) | Small stdlib wrapper: runs the validator and emits a deterministic JSON receipt. |
| [test_ledger_validator.py](test_ledger_validator.py) | 16 standalone tests for the validator (stdlib `unittest`). |
| [verify_rea_evidence_ledger.py](../../../../scripts/verify_rea_evidence_ledger.py) | Fail-closed stdlib validator. |
| [convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml) | Required-check candidate workflow: validator, self-tests, wrapper, receipt artifact, path-filtered `cargo-foreplay-ir-tests`, `gpu-gate-guard` skipped-unavailable. No GPU job. |

## Wave H/I refresh: what changed from the Wave G snapshot

- **Pin migrated** `8b65c85` → `4f881f9a` (Wave I closure commit). All commit-pinned sources were
  re-read at the new pin: **59 whole-file source hashes changed**, **18 citation line ranges were
  re-pointed** (9 manual), and **24 of the 76 Wave G claim targets changed hash** (6 line ranges
  moved; 4 manual re-points). Every one of the 93 targets was re-hashed from the pinned commit.
- **94 new source citations** (`REA-S-0159`…`0252`) cover the Wave H/I READMEs, receipts, closure-
  board outcome rows, example proofs, shader/code anchors and the window lock evidence.
- **17 new claim records** `REA-E-0077`…`0093`: Wave H GPU hierarchy traversal, hwqueue compute
  fallback, page streaming, timing v2 NOT_MEASURED, sub-emitter cascade, perf comparison; Wave I
  GPU-driven visbuf, 100k runtime, five effects, scorecard, cook seed, window blocker; the ledger
  refresh itself; and four refreshed remaining-gap records.
- **13 new gate records** `REA-G-0032`…`0044`: runtime proof gates for hierarchy / hwqueue / page
  streaming / cascade / perf / GPU-driven visbuf / 100k / five effects (Apple M5 / Metal /
  IntegratedGpu), one failed timing gate (`REA-G-0035`), one skipped-unavailable real-window gate
  (`REA-G-0043`), CPU scorecard / cook tests and the 16-test validator self-test gate.
- **Eight claims were superseded**: `REA-E-0016` → `0084` (production runtime), `0050` → `0089`
  (ledger refresh), `0070` → `0081` (cascade), `0072` → `0080` (timing v2), `0073` → `0090`
  (T-01 gap), `0074` → `0091` (C-02 gap), `0075` → `0092` (mip-tail gap), `0076` → `0093`
  (dense-truth gap). Old claim IDs are not renumbered.
- **Unknowns updated**: `REA-U-0002` and `REA-U-0012` reworded to Wave H/I state with new claim
  links; new blocked `REA-U-0016` records the locked-console real-window blocker. Active unknowns:
  **13** (10 open + 3 blocked); total 16.
- **Manifest** pin/scope/authority/floors/file hashes are recomputed to this snapshot. The worktree
  was dirty (concurrent edits) so `worktree_clean_at_snapshot=false`, and `dirty_source_paths`
  lists the observed paths; no concurrent uncommitted material is cited.
- **No row closed.** T-01, C-02, T-A (beyond the gate capture scope), trim/mip-tail and dense truth
  remain open or partial exactly as the refreshed remaining-gap claims state.

## What the Wave H/I evidence adds (summary)

- **Wave H**: first GPU compute top-down cluster-DAG traversal (`cs_hierarchy_cull_clusters`, 50/50
  sweep equal to the CPU oracle and flat GPU cull); first mode-2 `hw_cluster_queue` consumer
  (indirect compute fallback, 26,190 px, 31.1× coverage); real page payload / residency / evict /
  reload (95,664 B, bit-identical reload); timing retry v2 still **NOT_MEASURED** (15/18, inverted
  timestamps, r=-0.000039); 2-generation sub-emitter cascade (17/17); load-contended VisBuf-vs-
  legacy perf table (73.7× CPU submit median, no significance claim).
- **Wave I**: GPU hierarchy selection → GPU work-item produce → indirect VisBuf raster (4,096
  selected/produced, 0 mismatches, 50/50 sweep, 16 steady frames 0 allocs); real `PlayerRuntime`
  100k path (19/19, 100,000→47,420 alive, 23 post-seed frames zero uploads/allocs, GPU timing
  NOT_MEASURED); five canonical effects (70/70, five distinct on hashes, data-only edits); 14-row
  fail-closed scorecard (8 PASS / 1 FAIL / 5 NOT_MEASURED, `all_pass=false`); content-addressed
  cook seed (19 tests); real eframe window opened with same-device host but the presented frame is
  blocked by the locked console (surface Occluded 479/479).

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
The nineteen proof-scoped verified claims are the only ones at this snapshot; the proof-scope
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
REA evidence ledger: OK (93 claims, 252 sources, 16 unknowns, 6 owners, 44 gates; verified=19; open unknowns=13; skipped gates=3; pin=4f881f9a)
Ran 16 tests ... OK
gate_wrapper: exit 0, gpu_checks_executed=false, gpu_gate_pass_records=27, verified_claims=19, gate_status_counts={"fail":1,"not-run":1,"pass":39,"skipped-unavailable":3}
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

Claims by family: ledger 8, tessera 27, continuum 23, verification 8, matsynth 23, foil 4.

The ledger covers these report rows: `T-01`, `T-02`, `T-03`, `C-01`, `C-02`, `C-11`, `C-12`, `C-18`,
`P-01`, `P-03`, `P-05`, `P-08`, `M-01` … `M-06`, and closure-board gaps `G1`, `G2`, `G3`, `G4`, `G5`, `G6`, `G7`.

It does **not** disposition every declared row (`T-01…T-18`, `C-01…C-19`, `P-01…P-08`,
`M-01…M-13`): unmentioned rows remain unknown, not covered (see `REA-U-0009`). It does not enumerate
the UE 5.9.0 CL 61469031 boundary at all (see `REA-U-0001`, blocked); the counts and paths in the
completion report are cited as the report's facts, not re-measured. URLs are unfetched external
references (`REA-U-0010`). MatSynth parity, dense truth and production routes remain open
(`REA-U-0013`, `REA-U-0014`, `REA-U-0015`). The main-view and production gates are unavailable
(`REA-U-0002`); verification receipt/CI gaps are open (`REA-U-0004`, `REA-U-0011`).

**Explicitly not claimed at this pin:** T-01 closed; an actual eframe-window zero-copy
presented frame (blocked by the locked console); C-02 closed; production Tessera or Continuum
integration; a production scene/cook/catalog consumer; a hardware RenderPass / vertex-pulling
consumer for mode-2 (the delivered consumer is a compute fallback); GPU page-fault feedback,
async streaming or a steady-state page stream; indirect hierarchy dispatch or Hi-Z occlusion;
main-view integration of the GPU-driven visbuf path; a valid 100k encoder-level GPU timing, a
trusted GPU frame-time claim or a 60 Hz frame budget (timing v2 is STILL NOT_MEASURED); a
production mip-tail sampler, gutter GPU/GI capture or mesh bake; UV assignment or per-triangle
density; relief parity; T2/T4/AAA dense truth, an engine-renderer AO comparison or full plan-gate
closure; a UE source boundary; or a GitHub Actions run / branch protection.

Review rules for adding new records are the completion report §3.3 closure rules: a `verified` row
needs direct observed evidence, a passing runtime gate on the named hardware/path, and no open
high-severity unknown; inference never closes a row; and "superseded" needs a named replacement
evidence id. Keeping those rules in the schema is the point of this gate. **No closure-board row
is closed by this refresh.**
