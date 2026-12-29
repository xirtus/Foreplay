# Moonshot Blueprint — `#1059` Closed-Loop Machine-Proved Hyper Port

## Incumbent Obligation Audit (UE 5.8 Blueprint VM vs. Pure-Rust Machine Port)
- **Escapeless UE 5.8 obligations we refuse to emulate:** Blueprint bytecode dispatch overhead, UObject GC sweeps, tick-order nondeterminism across Actor graphs, string `GameplayTag` lookups, and manual visual QA comparison across 93 subsystems.
- **Asymmetric Moat:** Deterministic 120 Hz pure-Rust headless simulation (`MPL-2.0`, zero `unsafe`, zero `HashMap`) coupled to an automated `OracleTrace` diagnosis, repair synthesis, and Levenberg-Marquardt parameter calibration machine (`GPL-3.0-only` `foreplay-porthost`).

## Wild Bets & Falsification Criteria

| Bet | Mechanism | Kill Criterion | Status |
|---|---|---|---|
| **M1 — 12-Variant Deterministic Divergence Classifier** | Extract full per-channel time series `(tick, expected, actual)` from `OracleTrace` pairs; deterministically classify `ScaleMismatch`, `OffsetBias`, `AffineMismatch`, `ClampSaturation`, `TickShift`, `EventReorder`, `MissingKey`, `ExtraKey`, `CounterDelta`, `TagMismatch`, `DigestOnly`, `Unclassified` with exact residual proofs | Misclassifies any synthetic fault class or leaks `NaN`/overflow on extreme floats (`1e200`, `i64::MIN`) | **CRYSTALLIZED** (awaiting CI + release bench verification) |
| **M2 — Closed-Loop Self-Repair & LM Parameter Auto-Tuner** | Synthesize minimal ordered `RepairPatch`, apply purely via `apply_trace_repair`, re-verify 0-divergence via `foreplay_ir::oracle_trace::diff_traces`, plus central-difference Levenberg-Marquardt (`auto_repair_harness_params`) recovering coupled nonlinear physics/combat constants from live `OracleTrace` residuals | Fails to reach `< 1e-6` exact zero-divergence on 4 coupled nonlinear parameters or panics on truncated/empty trial traces | **CRYSTALLIZED** (awaiting CI + release bench verification) |
| **M3 — Complete Read-Only 93-Row Canonical Registry** | Encode all 93 `parity.json` rows (`id 1..=93`, exact names incl. `#54 PowerManagment`, 13 Track H schema-only flags, 1:1 + composite Wave 1–4 aliases) into `HYPER_93_PARITY_REGISTRY` + `--parity-matrix` CLI with strict read-only refusal on writing `parity.json` | Any of the 93 `parity.json` rows fails exact ID/name/domain check or any Wave 1–4 emitted `sheet_id` fails resolution | **CRYSTALLIZED** (`AUD-1`/`AUD-4` fixed, awaiting CI verification) |
| **M4 — Unconditionally Stable Implicit-Euler FPS Springs** | Replace explicit-Euler sway/recoil (`weapon.rs`) and landing-bob (`fp_parkour.rs`) integrators that blew up to `±Inf`/`NaN` at `dt = 0.1, k = 400, c = 2` with unconditionally stable implicit-Euler stepping | Any spring blows up or regresses existing normal-dt unit tests | **CRYSTALLIZED** (awaiting CI verification) |
