# Continuum / Tessera / MatSynth — REA evidence ledger (Wave J-M refresh)

**Snapshot date:** 2026-12-22
**Pinned source commit:** `4e4511ca39d354d751d2acaa76c949367cc29003` (`4e4511ca`, current clean HEAD at snapshot; includes the Wave M closure commit `633317bd`)
**Mode:** ENGINE R&D / Track X convergence
**Authorities:** [completion report](../../../design/continuum-tessera-rea-completion-report.md) ·
[next-wave brief](../../../design/continuum-tessera-next-wave-brief.md) ·
[closure board](../../../design/continuum-tessera-closure-board.md)

This is the Wave J-M refresh of the ledger for closure-board gaps **G5** (no REA evidence
ledger or recorded source manifest) and **G6** (no enforced CI/GPU/perf gate). It re-pins the
Wave H/I snapshot from `4f881f9a` to the current HEAD `4e4511ca`, re-reads every commit-pinned
source and target, and adds the Wave J-M evidence: hardware `RenderPass`, GPU-originated page
faults, indirect hierarchy dispatch, the GPU-driven editor main view, native Metal timing,
Hi-Z occlusion (culler and view), the 1M view and its persistent scene node, the C-02 closure
dossier, cascade unified pixels, exact-production C-02 timing, the readback-free frame path,
the particle-step optimization (**G3 now PASS, G2 still FAIL**), the persistent Continuum scene
node, shared-content zero-copy parity and the T-01 closure audit.

It is still **not** the full UE source-boundary disposition, not an exported REA Evidence bundle,
and not proof that Tessera or Continuum is live, complete or superseding.

Snapshot counts: **114 claim records, 314 source citations, 16 unknowns (10 open, 3 blocked,
3 resolved), 6 owners and 63 gates**. Claims by status: **open 14, partial 33, unknown 2,
superseded 31, verified 34, closed 0**. Authority: observed 96, derived 17, inferred 1.

**Snapshot caveat.** `4e4511ca` is current HEAD at snapshot time (Round 70) and contains the
Wave M closure commit `633317bd`; every commit-pinned source and target is read with
`git show 4e4511ca:<path>`. The working tree was **not clean** at snapshot time (concurrent
Round 68-70 and Wave N work-in-progress edits existed; `manifest.pin` records this and
`dirty_source_paths`). The refreshed ledger files themselves are uncommitted worktree files and
are cited only through the worktree-pinned ledger README source `REA-S-0118`. The Wave N plan
rows now present at the end of the closure board are plan text, not cited as evidence.

## What "verified" means in this snapshot (read this first)

Thirty-four claims are `verified` and **all thirty-four are proof-scoped**. The 19 prior
Wave C-I proof claims are joined by 15 true Wave J-M receipt-backed, hardware-gated proofs.

| verified claim | what it measured | gate |
|---|---|---|
| `REA-E-0040` | Wave C headless Tessera GPU-resident VisBuf proof on Apple M5 Metal (`t01_closed=false`, `ta_closed=false`) | `REA-G-0005` |
| `REA-E-0043` | Wave C 160-particle Continuum persistent-runner + unified-renderer proof (16/16) | `REA-G-0006` |
| `REA-E-0045` | Wave C all-12-region mip-tail unified-renderer proof (diagnostic capture) | `REA-G-0007` |
| `REA-E-0056` | Wave E Tessera T-A gate capture: mask IoU 0.999004, depth p95 1.270e-5; `ta_closed=true` for the capture, `t01_closed=false` | `REA-G-0010` |
| `REA-E-0058` | Wave E Continuum 100k indirect/compaction proof (22/22); 119 steady steps zero uploads/allocs | `REA-G-0012` |
| `REA-E-0062` | Wave F complete cluster DAG (20,971 nodes) + CPU top-down cut equals flat GPU oracle 50/50 views | `REA-G-0016` |
| `REA-E-0063` | Wave F removal of the fixed 2,048 work-item cap; 3,072-item cut renders; extra 4 B/px | `REA-G-0017` |
| `REA-E-0064` | Wave F same-device stock eframe handoff + headless zero-copy frames 5/6; actual window unverified | `REA-G-0018` |
| `REA-E-0065` | Wave F Continuum spawn/burst channel (25/25), no per-step full-state upload | `REA-G-0019` |
| `REA-E-0067` | Wave F PlayerRuntime trim-material attach/select route (12/12), cached Arc, 72.79% px changed | `REA-G-0021` |
| `REA-E-0068` | Wave G 373-hole fix: no-backface control is not the cause; global-grid-snap gives 0 holes | `REA-G-0022` |
| `REA-E-0069` | Wave G complete LOD0 leaf cut drawn: 7,923 clusters / 1,006,560 triangles, 399,234 covered px, 0 holes | `REA-G-0023` |
| `REA-E-0077` | Wave H GPU hierarchy traversal: 50/50 sweep set == CPU oracle == flat GPU cull, 4 dispatches / 329 workgroups per cull, 20,971 nodes | `REA-G-0032` |
| `REA-E-0078` | Wave H hwqueue compute fallback: 26,190 hw px, coverage 870→27,060 (31.1×), IoU 0.999778 vs software-split control | `REA-G-0033` |
| `REA-E-0079` | Wave H page streaming: 12 pages / 95,664 B, evict page 8 removes 17,473 px, reload bit-identical, 2-slot LRU | `REA-G-0034` |
| `REA-E-0081` | Wave H 2-generation cascade: 100k children, 17/17, overflow 0, 0 post-seed uploads/allocs | `REA-G-0036` |
| `REA-E-0083` | Wave I GPU-driven visbuf: 4,096 selected/produced, 0 depth/rgba8/identity mismatches, 50/50 sweep, 16 steady frames 0 allocs | `REA-G-0038` |
| `REA-E-0084` | Wave I 100k runtime: 19/19, 100,000→47,420 alive, 23 post-seed frames zero uploads/allocs, GPU timing NOT_MEASURED | `REA-G-0039` |
| `REA-E-0085` | Wave I five canonical effects: 70/70, five distinct on hashes, data-only matrix and edits | `REA-G-0040` |
| `REA-E-0094` | Wave J G3p hardware RenderPass: opt-in draw_indirect + vertex pulling, IoU 1.0 vs compute fallback (27,060 px), 8 tests | `REA-G-0045` |
| `REA-E-0095` | Wave J G3q GPU page-fault loop: GPU-originated page requests, evict → request → reload → identical frame, 10 tests | `REA-G-0046` |
| `REA-E-0096` | Wave J G3r indirect hierarchy dispatch: 7 dispatches/cull, 68.89% fewer workgroups, 50/50 selection equality | `REA-G-0047` |
| `REA-E-0097` | Wave J G3s GPU-driven editor main view: new `ViewMode3D`, 0 oracle mismatches, legacy IoU 0.999841 | `REA-G-0048` |
| `REA-E-0098` | Wave J G4i native Metal command-buffer timing: 16/16 checks, 3×119 on-frames; non-production 90k config | `REA-G-0049` |
| `REA-E-0099` | Wave K G3t Hi-Z hierarchy cull: 13/13 cases, selected 36,226→16,818, 0 false culls in 19,386 omitted clusters | `REA-G-0050` |
| `REA-E-0100` | Wave K G3u 1M GPU-driven editor view: 1,006,560 tris, 3,787 clusters / 480,086 tris, 31,027 px, 0/0/0 mismatches | `REA-G-0051` |
| `REA-E-0101` | Wave K G3v main-view RenderPass: RP vs fallback IoU .999989, 67,227/67,228 px, 17 editor tests | `REA-G-0052` |
| `REA-E-0103` | Wave K G4l cascade unified pixels: gen2-only frame 1,426/65,536 px changed, 19/19 checks | `REA-G-0054` |
| `REA-E-0104` | Wave L G3x Hi-Z bound to the real GPU-driven view: selected 5,012→2,282 (−54.47%), 0 false culls, 44 validation scopes | `REA-G-0055` |
| `REA-E-0105` | Wave L G3w persistent 1M scene node: normal sync/tick, 31,027 px, 0/0/0 mismatches, 25 validation scopes | `REA-G-0056` |
| `REA-E-0107` | Wave L G4n readback-free 100k frame path: 29 timed zero-copy frames, 0 map batches, 6 post-window verification maps | `REA-G-0058` |
| `REA-E-0108` | Wave M G4o exact-production particle-step optimization: p95 1.596292 ms → C-02 G3 PASS (G2 still FAIL) | `REA-G-0059` |
| `REA-E-0109` | Wave M G4p persistent `ContinuumEffect3D` scene node: 11/11, identical HDR/RGBA8 every step, no attach call | `REA-G-0060` |
| `REA-E-0110` | Wave M G4q shared-content zero-copy parity: 0 changed pixels / HDR16 identical on 29 frames under the shared policy | `REA-G-0061` |

Each meets the schema's `verified` rule: observed authority, low uncertainty, a passing
runtime/perf/visual gate with a named hardware adapter and no open high/critical unknown attached
to that claim. They do **not** close a closure-board row. **No claim is `closed`.** In particular
`REA-E-0102` (C-02 dossier, 3 PASS / 4 PARTIAL), `REA-E-0106` (exact timing, G3 FAIL / G2 FAIL),
`REA-E-0111` (T-01 audit, 7 PASS / 3 PARTIAL / 3 NOT_MEASURED), `REA-E-0112` (this refresh) and
the two open remaining-gap records `REA-E-0113` (T-01) and `REA-E-0114` (C-02) are not verified
closure claims. The T-01/T-A and C-02 open gap records still carry the high-severity unknowns
`REA-U-0002` (T-01), `REA-U-0012` (C-02) and the blocked `REA-U-0016` (real window capture).

The Wave J-M proof gates `REA-G-0045`…`0063` are local gates backed by receipts at the pin.
They are not CI jobs: the convergence workflow runs Python ledger checks and one path-filtered
CPU Cargo job, and has never run on GitHub Actions.

## Files

| File | Purpose |
|---|---|
| [manifest.json](manifest.json) | Versioned manifest: pin, file SHA-256s/counts, coverage floor, required gates, CI wiring. |
| [schema.json](schema.json) | Ledger-local JSON Schema for every record and the manifest (draft 2020-12 subset). |
| [sources.json](sources.json) | 314 `REA-S-…` citations: repo path + line range + whole-file and excerpt SHA-256, or an unfetched URL reference. |
| [claims.json](claims.json) | 114 `REA-E-…` evidence/claim records, status/uncertainty, links, closure gate and target file hash. |
| [unknowns.json](unknowns.json) | 16 `REA-U-…` unknowns, severity, next probe and resolution. |
| [owners.json](owners.json) | 6 `REA-O-…` owners / lanes. |
| [gates.json](gates.json) | 63 `REA-G-…` gates: 58 pass, 1 failed timing gate, 3 GPU gates `skipped-unavailable`, 1 CI record `not-run`. |
| [gate_wrapper.py](gate_wrapper.py) | Small stdlib wrapper: runs the validator and emits a deterministic JSON receipt. |
| [test_ledger_validator.py](test_ledger_validator.py) | 16 standalone tests for the validator (stdlib `unittest`). |
| [verify_rea_evidence_ledger.py](../../../../scripts/verify_rea_evidence_ledger.py) | Fail-closed stdlib validator. |
| [convergence-gates.yml](../../../../.github/workflows/convergence-gates.yml) | Required-check candidate workflow: validator, self-tests, wrapper, receipt artifact, path-filtered `cargo-foreplay-ir-tests`, `gpu-gate-guard` skipped-unavailable. No GPU job. |

## Wave J-M refresh: what changed from the Wave H/I snapshot

- **Pin migrated** `4f881f9a` → `4e4511ca` (current HEAD at snapshot; includes Wave M closure
  `633317bd`). All commit-pinned sources were re-read at the new pin: **79 source entries
  changed whole-file SHA-256**, **38 source excerpt ranges were re-pointed** (12 manual
  non-exact moves), and **22 of the 93 old claim targets changed hash** (5 line ranges moved).
  Every one of the old targets was re-hashed from the pinned commit.
- **62 new source citations** (`REA-S-0253`…`0314`): closure-board Wave J/K/L/M outcome rows, all
  18 Wave J-M proof READMEs, focused receipt/gate-table anchors, and code anchors for the new
  RenderPass, page-fault kernel, indirect/Hi-Z culling, editor view, native timing, readback-free
  runtime, scene node, particle-step and parity paths.
- **21 new claim records** `REA-E-0094`…`0114`: 18 Wave J-M proof claims (15 verified,
  proof-scoped), this ledger refresh, and two open remaining-gap records for T-01 and C-02.
- **19 new gate records** `REA-G-0045`…`0063`: one pass runtime/perf gate per proof whose
  receipt passed, plus the C-02 dossier verifier, the T-01 audit verifier and the 16-test
  validator self-test gate. Gates 58 pass / 1 fail / 3 skipped-unavailable / 1 not-run overall.
- **Three claims were superseded**: `REA-E-0089` → `0112` (this refresh),
  `REA-E-0090` → `0113` (T-01 gap), `REA-E-0091` → `0114` (C-02 gap). Old claim IDs are not
  renumbered.
- **Unknowns updated**: `REA-U-0002` (T-01) and `REA-U-0012` (C-02) reworded to the Wave M state
  with new claim links; `REA-U-0016` (blocked real-window capture) notes the T-01 audit
  reconfirmed it; `REA-U-0009`/`REA-U-0011` carry the refresh record. Active unknowns: **13**
  (10 open + 3 blocked); total 16.
- **Manifest** pin/scope/authority/floors/file hashes are recomputed. The worktree was dirty
  (concurrent edits) so `worktree_clean_at_snapshot=false`, and `dirty_source_paths` lists the
  observed paths; no concurrent uncommitted material is cited.
- **No row closed.** T-01 is NOT CLOSED (7 PASS / 3 PARTIAL / 3 NOT_MEASURED), C-02 is NOT
  CLOSED (G3 now PASS, G2 still FAIL; the Wave K dossier was not re-scored after Wave M),
  MatSynth gaps are unchanged, and T-A still refers only to the Wave E capture scope.

## What the Wave J-M evidence adds (summary)

- **Wave J**: opt-in real graphics `RenderPass` + `draw_indirect` + vertex pulling for mode-2
  hw clusters (IoU 1.0 vs compute fallback); first GPU-originated page-miss request loop
  (GPU request list 9 → [] by frame 5, evict→reload→identical); indirect per-LOD hierarchy
  dispatch (4 cull + 3 prepare, 329 → 68-242 workgroups/cull, 50/50 equality); new
  `ViewMode3D::TesseraVisBufGpuDriven` editor view (0 oracle mismatches); native Metal
  command-buffer timing (16/16, total busy p95 4.247 ms) — valid timing but on a 90k-alive
  trail2/section1 series, not the C-02 production recipe.
- **Wave K**: conservative Hi-Z in the hierarchy culler (selected −53.57%, 0 false culls);
  1M-triangle scene through the real editor GPU-driven view (3,787 clusters / 480,086 tris,
  31,027 px, 0/0/0 mismatches; 13 compute dispatches/frame after the audit correction); opt-in
  RenderPass in the real flat view (IoU .999989); C-02 closure dossier = NOT CLOSED (3 PASS /
  4 PARTIAL); cascade gen2 visibly changes pixels (19/19, up to 1,426/65,536 px).
- **Wave L**: opt-in Hi-Z bound into the real GPU-driven view (selected −54.47%, 0 false
  culls, 44 validation scopes clean); persistent 1M `IrScene` node through normal sync/tick
  (no injection); exact-production C-02 timing (particle_step p95 3.591958 ms → G3 FAIL,
  G2 FAIL; BlockingCapture wall p95 586.11 ms); readback-free 100k zero-copy path (29 timed
  frames, 0 map batches, 6 post-window verification maps) but with content-parity gaps.
- **Wave M**: exact-production particle-step optimization p95 3.591958 → **1.596292 ms**,
  20/20, byte-identical final HDR → **C-02 G3 PASS**; **G2 still FAIL** (blocking wall p95
  122.84 ms, no 60 Hz presented frame); persistent `ContinuumEffect3D` scene node (11/11, no
  attach call); shared-content zero-copy parity (0 changed pixels / HDR16 identical on 29
  frames under opt-in policy; default SSGI/SSR gap 9,275/36,864 px); T-01 audit = **NOT
  CLOSED** (7 PASS / 3 PARTIAL / 0 FAIL / 3 NOT_MEASURED).

## Remaining gaps after this refresh

- **T-01 (open, `REA-E-0113`, `REA-U-0002`)**: NOT CLOSED. The audit says PASS = real persistent
  1M node in the editor view, GPU indirect dispatch, oracle agreement, steady no-readback/HAL
  delta 0, visible pixels, validation clean, actual 1M source. PARTIAL = dispatch-count total
  (actual **13 compute dispatches/frame**, receipts said 10; 4 cull + 3 prepare + produce +
  clear + raster + finalize + HW fallback + shade), before/after (legacy-control pair, not
  same-view off→on with equal config), perf (standalone benchmark only; no presented total-frame
  p95). NOT_MEASURED = hero asset class, windowed/presented (console locked, **Occluded
  479/479**; no zero-copy present route for the GPU-driven view), non-Apple backend. Every
  receipt still records `t01_closed=false`.
- **C-02 (open, `REA-E-0114`, `REA-U-0012`)**: NOT CLOSED. Exact-production **G3 now PASSES**
  (particle_step p95 1.596292 ms, 20/20, final HDR identical), but **G2 still FAILS** (192×192
  BlockingCapture wall p50 80.73 / p95 122.84 ms; no presented 60 Hz frame). Default SSGI/SSR
  parity is not implemented (shared policy is opt-in), windowed/presented zero-copy at 100k,
  cook/catalog consumer and cross-backend validation remain unproven. The Wave K gate table was
  not re-scored after Wave L/M; do not quote its stale G3 PARTIAL as current.
- **Real eframe window (`REA-U-0016`)**: blocked by the locked macOS console; no presented
  frame or screenshot, OS screencapture black.
- **MatSynth gaps unchanged**: mip-tail production consumption, dense truth, relief parity
  remain open (`REA-U-0013`…`0015`); no MatSynth evidence was added by Waves J-M.
- **No closure-board row is closed by this refresh**, and no scorecard row is flipped.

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
The thirty-four proof-scoped verified claims are the only ones at this snapshot; the proof-scope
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
REA evidence ledger: OK (114 claims, 314 sources, 16 unknowns, 6 owners, 63 gates; verified=34; open unknowns=13; skipped gates=3; pin=4e4511c)
Ran 16 tests ... OK
gate_wrapper: exit 0, gpu_checks_executed=false, gpu_gate_pass_records=43, verified_claims=34, gate_status_counts={"fail":1,"not-run":1,"pass":58,"skipped-unavailable":3}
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

Claims by family: ledger 9, tessera 38, continuum 32, verification 8, matsynth 23, foil 4.

The ledger covers these report rows: `T-01`, `T-02`, `T-03`, `C-01`, `C-02`, `C-11`, `C-12`, `C-18`,
`P-01`, `P-03`, `P-05`, `P-08`, `M-01` … `M-06`, and closure-board gaps `G1`, `G2`, `G3`, `G4`, `G5`, `G6`, `G7`.

It does **not** disposition every declared row (`T-01…T-18`, `C-01…C-19`, `P-01…P-08`,
`M-01…M-13`): unmentioned rows remain unknown, not covered (see `REA-U-0009`). It does not enumerate
the UE 5.9.0 CL 61469031 boundary at all (see `REA-U-0001`, blocked); the counts and paths in the
completion report are cited as the report's facts, not re-measured. URLs are unfetched external
references (`REA-U-0010`). MatSynth parity, dense truth and production routes remain open
(`REA-U-0013`, `REA-U-0014`, `REA-U-0015`). The main-view/GPU closure gates remain historical
`skipped-unavailable` records (`REA-U-0002`); verification receipt/CI gaps are open
(`REA-U-0004`, `REA-U-0011`).

**Explicitly not claimed at this pin:** T-01 closed; C-02 closed; an actual eframe-window
zero-copy presented frame (blocked by the locked console); a 60 Hz frame budget; windowed or
zero-copy presentation at 100k; hero asset class, multi-mesh or authored material/skinning in
the GPU-driven view; a zero-copy present route for that view; non-Apple backend validation;
default SSGI/SSR parity in zero-copy; a production cook/catalog/scene consumer beyond the
`ContinuumEffect3D` scene node; a production mip-tail sampler, gutter GPU/GI capture or mesh
bake; UV assignment or per-triangle density; relief parity; T2/T4/AAA dense truth, an
engine-renderer AO comparison or full plan-gate closure; a UE source boundary; or a GitHub
Actions run / branch protection.

Review rules for adding new records are the completion report §3.3 closure rules: a `verified` row
needs direct observed evidence, a passing runtime gate on the named hardware/path, and no open
high-severity unknown; inference never closes a row; and "superseded" needs a named replacement
evidence id. Keeping those rules in the schema is the point of this gate. **No closure-board row
is closed by this refresh.**
