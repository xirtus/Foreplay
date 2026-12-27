# GAP_LEDGER — Instinct Moonshots (`M1–M5`)

- **Audit Run:** Fresh zero-trust `GAP_AUDITOR` (`7eb4383f`) → `HOLD_P0` (`1 P0 / 4 P1 / 8 P2`).
- **Closure:** All `1 P0` and `4 P1` closed and re-verified (`56/56` `--release` tests + `M1`/`M2` re-run green, `0` warnings in all 11 new files).

| ID | Sev | Location | Issue | Status |
| --- | --- | --- | --- | --- |
| P0-1 | `P0` | `slab_256.rs:1574` | `for _i in 0..64` broke test reading `i` at `:1581` | **CLOSED** (`for i in 0..64` restored; `56/56` pass) |
| P1-1 | `P1` | `probe_m2_rig_chain.rs:109` | Strawman baseline ran `compile()` per tick | **CLOSED** (replaced with zero-alloc `sk.find()` over identical spans; honest `1.27×–4.17×`) |
| P1-2 | `P1` | `phase_flow.rs:582` | Huge finite `dt` (`1e38`) could cause `0.0 * inf = NaN` in `decay_spring` | **CLOSED** (`dt.min(0.25)` clamp) |
| P1-3 | `P1` | `spec_match.rs:264` | `filter_changed` skipped when `speculative_cache == false` or `SyncBurst` | **CLOSED** (checked unconditionally in both modes) |
| P1-4 | `P1` | `probe_m1_distill_int8.rs` | Inner loop only `black_box`ed lane `0` | **CLOSED** (all 8 lanes `0..8` `black_box`'d; honest re-bench recorded) |
| P2-1..8 | `P2` | Various | Cycle rejection in `rig_chain`, `Vec::contains` overflow scan in `slab_256`, `probe_*` exit codes & batched timers, `eval_batch8_with_scratch` doc/stale note | Noted in `PARKING_LOT.md` / `NEXT_150_IDEAS.md` |
