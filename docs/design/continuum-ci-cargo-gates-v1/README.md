# Convergence gates: Cargo CI extension (Wave E G6b)

**Snapshot date:** 2026-12-21
**Mode:** ENGINE R&D / Track X convergence
**Board row:** [continuum-tessera-closure-board.md](../continuum-tessera-closure-board.md) Wave E `G6b Cargo CI gate`
**Authorities:** [REA ledger README](../../ports/convergence/rea/README.md) · [IR recipe tests](../continuum-tessera-ir-recipes-v1/README.md) · [trim remediation plan](../matsynth-trim-review-remediation-plan.md) · [next-wave brief](../continuum-tessera-next-wave-brief.md)

This slice extends the existing [convergence-gates.yml](../../../.github/workflows/convergence-gates.yml)
workflow from the Wave C pure-Python REA ledger job to **one path-filtered, deterministic,
CPU-only Cargo job**, adds an explicit **GPU-unavailable guard**, and adds the local mirror
[run_convergence_ci.sh](../../../scripts/run_convergence_ci.sh) plus its committed receipt
[receipt.json](receipt.json).

**Status is partial.** The workflow has still **never run on GitHub Actions**, and branch
protection is an external repository setting that no file in this repository can prove. The
REA ledger's CI gate `REA-G-0004` remains `not-run`; this slice does not change ledger claims,
sources, gates or unknowns. GPU, performance and visual gates remain `skipped-unavailable`.

## Job matrix after the change

| Job id | Display name | When it runs | Runner / timeout | What it does |
|---|---|---|---|---|
| `rea-evidence-ledger` | REA evidence ledger (required) | always | `ubuntu-latest` / 10 min | Existing Wave C job, unchanged: `python3 scripts/verify_rea_evidence_ledger.py`, `python3 docs/ports/convergence/rea/test_ledger_validator.py`, `gate_wrapper.py --output "${{ runner.temp }}/rea-gate-receipt.json"`, upload receipt. |
| `changes` | Classify changed paths | always | `ubuntu-latest` / 5 min | `actions/checkout@v4` with `fetch-depth: 0`; computes changed paths for pull requests/pushes and exports `foreplay_ir=true|false` from step `filter`. `workflow_dispatch` always exports `true`. |
| `cargo-foreplay-ir-tests` | Cargo foreplay-ir tests (path-filtered) | `needs.changes.outputs.foreplay_ir == 'true'` | `ubuntu-latest` / 20 min | Set up Rust `1.96.0`, `Swatinem/rust-cache@v2`, then `cargo test -p foreplay-ir --locked` (stdout/stderr teed to a log). Uploads `foreplay-ir-cargo-test-log` with `if: always()`. |
| `gpu-gate-guard` | GPU gate guard (unavailable) | always | `ubuntu-latest` / 5 min | Writes a JSON guard receipt with `gpu_checks_executed: false`, `status: "skipped-unavailable"`, a detected-device string, and uploads it as `convergence-gpu-guard-receipt`. It never claims a GPU pass. |

The workflow name, `pull_request` / `push: main` / `workflow_dispatch` triggers, read-only
`contents: read` permission, concurrency block and the existing ledger job are preserved. The
ledger validator's workflow-token checks still pass.

## Path filter (job-level, not trigger-level)

`changes` sets `foreplay_ir=true` when a changed path matches one of:

- `crates/foreplay-ir/` (all source, tests and future files)
- `templates/` — the `foreplay-ir` integration test `tests/flagship_fscn_slices.rs` uses
  `include_str!` on flagship templates, so these are an input to the test binary
- `Cargo.toml`, `Cargo.lock`, `rust-toolchain*`, `.cargo/`
- `scripts/run_convergence_ci.sh`, `.github/workflows/convergence-gates.yml`

For a pull request the diff is `git diff --name-only <base.sha>...<head.sha>`; for a push it
is `git diff --name-only <before> <after>`. If the event has no usable base (new branch /
zero `before`), or a diff command fails, the job sets `foreplay_ir=true` and runs the tests
rather than skipping them. `workflow_dispatch` always runs them. A path mismatch sets
`foreplay_ir=false`, so `cargo-foreplay-ir-tests` is skipped **by design** and is not a test
pass.

The filter is job-level because `rea-evidence-ledger` is the existing required-check candidate:
a workflow-level `paths:` filter would skip that job for docs-only changes too. No
`paths:` filter is added to `on:`.

`cargo-foreplay-ir-tests` is a candidate to add to branch protection only after a real green
run; an administrator must configure it. This repository does not record or verify that state.

## What the Cargo job actually runs

```sh
cargo test -p foreplay-ir --locked
```

Local result (same checkout, Rust/Cargo 1.96.0): **61 unit passed, 0 failed; 4 integration
passed, 0 failed; 0 doc tests**. That matches the [IR recipes test result](../continuum-tessera-ir-recipes-v1/README.md#L287-L292)
(61 + 4, 0 doctests). The unit total includes the trim/recipe contracts:

| module | tests |
|---|---:|
| `trim_sheet::tests` | 12 |
| `trim_mip_tail::tests` | 11 |
| `continuum_recipe::tests` | 7 |
| `tessera_recipe::tests` | 5 |
| other `foreplay-ir` unit tests | 26 |
| **total unit** | **61** |

The integration target is `tests/flagship_fscn_slices.rs` (4 tests). Running the whole
package instead of only two name filters also covers the recipe schema tests and the
existing integration contract, at no extra build cost. `--locked` fixes dependency
resolution to `Cargo.lock`; the job performs no GPU, timing or visual assertion.

A cold isolated target directory on this workstation built and ran the same command in
130.49 s wall (informal local observation, not a GitHub runner timing). The 20-minute job
timeout leaves margin for a colder GitHub-hosted runner; a hang fails the job.

## Deliberately excluded (and why)

- **`foreplay-verifier` megawave suite.** Its last recorded full nine-suite run is **845.54 s**
  ([remediation plan](../matsynth-trim-review-remediation-plan.md#L68-L72)); even the
  isolated probe (`crates/foreplay-verifier/tests/megawave_causal_tps_probe.rs`) is in a
  crate that depends on almost the whole workspace (including `foreplay-render`/wgpu), so a
  cold `ubuntu-latest` job would compile a very large graph and is a poor fit for PR CI.
  It is **not** in this workflow and was **not** run for this receipt. The documented
  commands remain available for a deliberate local run:

  ```sh
  CARGO_TARGET_DIR=/tmp/foreplay-megawave-tps-target \
    cargo test -p foreplay-verifier --test megawave_causal_tps_probe -- --nocapture --test-threads=1

  CARGO_TARGET_DIR=/tmp/foreplay-fntc-ratio-target \
    cargo test -p foreplay-verifier --lib --locked -- \
    megawave_all_nine_suites_pass_100_percent --nocapture
  ```

- **Full-workspace tests / `foreplay-render` tessera+continuum tests.** The next-wave brief
  proposes these for a later CPU job ([brief](../continuum-tessera-next-wave-brief.md#L319-L327)),
  but they pull in wgpu and much more of the workspace than this fast unit slice. They are
  not added or measured here.
- **GPU, performance and visual gates.** No self-hosted GPU runner is provisioned. The
  `gpu-gate-guard` job writes `skipped-unavailable` with `gpu_checks_executed: false`; it is
  an availability record, not a pass and not a GPU measurement. The existing
  `REA-G-0002`/`REA-G-0003` gates remain `skipped-unavailable`.
- **Proof binaries and captures** (mip-tail route, Tessera/Continuum proofs) remain local
  hardware evidence from earlier slices, not CI gates.

## Local wrapper

```sh
scripts/run_convergence_ci.sh [--output PATH] [--skip-cargo]
```

It changes to the repository root and runs, in order, the same commands as the workflow:

```sh
python3 scripts/verify_rea_evidence_ledger.py
python3 docs/ports/convergence/rea/test_ledger_validator.py
python3 docs/ports/convergence/rea/gate_wrapper.py --output target/convergence-ci/rea-gate-receipt.json
cargo test -p foreplay-ir --locked
```

The first three mirror `rea-evidence-ledger` (the CI job writes its wrapper receipt under
`${{ runner.temp }}` instead of `target/convergence-ci/`). The fourth mirrors
`cargo-foreplay-ir-tests`; the wrapper does not apply the path filter because a local run is
explicit. `CARGO_TARGET_DIR` is passed through to Cargo if set.

- The deterministic JSON receipt is printed to stdout; `--output PATH` also writes it.
  Keys are sorted, there are no timestamps or absolute paths, and it records the SHA-256 of
  the workflow, the wrapper, the `gate_wrapper.py` receipt, every command, every exit code,
  parsed pass/fail/ignored counts, `cargo_checks_executed`, `gpu_checks_executed: false`,
  `gpu_gate_status: "skipped-unavailable"`, and the list of what was not run.
- Exit codes: `0` every executed step passed; `1` a step failed (the receipt still records
  all steps and failing tails); `2` bad usage.
- `--skip-cargo` skips only the Cargo step. The receipt then reports
  `status: "partial"`, `cargo_checks_executed: false`, and still exits 0 if the Python steps
  passed. It is a smoke option, not a Cargo gate result.
- Any edit to the workflow or wrapper changes its recorded SHA-256. Rerun the wrapper after
  editing either so the committed receipt continues to describe the current files.

### Local run recorded for this slice

Run from the repository root on 2026-12-21 (macOS workstation, `rustc 1.96.0`,
`cargo 1.96.0`), with an isolated warm target directory:

```sh
/usr/bin/time -p env CARGO_TARGET_DIR=/tmp/foreplay-convergence-ci-target \
  scripts/run_convergence_ci.sh \
  --output docs/design/continuum-ci-cargo-gates-v1/receipt.json
```

Result: **exit 0**, `status: "pass"`, `cargo_checks_executed: true`,
`gpu_checks_executed: false`, wall time 30.20 s (warm target). Per-step result:

| step id | exit code | recorded summary |
|---|---:|---|
| `rea-evidence-ledger` | 0 | `REA evidence ledger: OK (49 claims, 118 sources, 15 unknowns, 6 owners, 9 gates; verified=3; open unknowns=12; skipped gates=2; pin=b59fcc9)` |
| `rea-ledger-validator-self-tests` | 0 | `Ran 16 tests: OK` |
| `rea-ledger-gate-wrapper` | 0 | deterministic gate receipt written; its SHA-256 is `a5a2667a9f6df767cef535ee61df93defbb617410cfaeac421b5486d300e8b2a` |
| `cargo-foreplay-ir-tests` | 0 | unit 61 passed/0 failed; integration 4 passed/0 failed; doc 0 passed/0 failed |

Receipt file SHA-256: `52e75bb93e2e8589813111a814d9b5ed0075106994860052d7ffc9fbdb678044`.
Recorded inputs: workflow `ebfb00ecd6cd137bf9f88b9d1580e33c0e39efed4d30b7ac97ede2decf5ab7cd`,
wrapper `1ae9ed635261c87b4884d45fac968f319f14d23af47cb6351195c8ec956ceea1`.
A separate `--skip-cargo` smoke run also exited 0 and produced `status: "partial"`,
`cargo_checks_executed: false`; that partial receipt is not committed.

### Static validation performed locally

- Ruby `YAML.load_file` parses the workflow (4 jobs found).
- `actionlint 1.7.12` on the workflow: exit 0. (Local tool, not committed; its release
  tarball checksum matched the published SHA-256.)
- `bash -n` on `scripts/run_convergence_ci.sh` and on every `run:` block extracted from the
  workflow: exit 0.
- The path regex was checked on examples: `crates/foreplay-ir/...`, `templates/...`,
  `Cargo.lock`, the workflow and the wrapper match; a `docs/*.md` or unrelated crate path
  does not.

## What remains unrun / not claimed

- **No GitHub Actions run.** None of the four jobs has executed on GitHub, so no green
  check, artifact or runner timing from Actions exists. `REA-G-0004` (CI enforcement/GPU
  runner) is still `not-run` and `REA-U-0011` remains unresolved (`blocked`).
- **Branch protection is external.** An administrator must mark `rea-evidence-ledger` (and,
  after an observed green run, optionally `cargo-foreplay-ir-tests`) as required in the
  repository settings. This file and the workflow cannot do that and no state is recorded.
- **No GPU/perf/visual gate was executed.** Any GPU receipt remains skipped-unavailable;
  nothing here closes T-01, C-02 or the GPU gates.
- **No megawave/foreplay-verifier, full-workspace or render test was run** in this slice.
- **The REA ledger is a Wave C snapshot at pin `b59fcc9`.** Its prose and records still say
  the workflow has no Cargo job, because this slice is scoped to the workflow, the wrapper
  and new docs and must not edit ledger claims/sources. The validator passes because pinned
  citations are read from `b59fcc9`; do not read the new workflow as a refreshed ledger
  claim or a verified Actions run.
