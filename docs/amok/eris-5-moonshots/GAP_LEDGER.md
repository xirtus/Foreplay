# GAP_LEDGER — `foreplay-eris::society` 5-Moonshot Suite (`M1`–`M5`)

Audit rounds run by fresh zero-trust `GAP_AUDITOR` (`c1c6d517`) over `crates/foreplay-eris/src/society/{mod,time_crystal,causal_ledger,culture_field,acoustic_gossip,cartridge}.rs` and `crates/foreplay-eris/tests/five_moonshots_bench.rs`.

**Verdict:** `SHIP` (**0 P0 / 0 P1** open)

## Round-1 → Round-2 Closure Ledger

| ID | Class | Location | Issue Found (Round 1) | Gold Fix Applied | Status |
|---|---|---|---|---|---|
| G1 | REALITY | `cartridge.rs` | Unbounded `edges` allocation & unwinding across `extern "C"` | `MAX_CARTRIDGE_EDGES = 1_000_000` guard + `catch_unwind(AssertUnwindSafe(...))` on every fallible C-ABI entry point | CLOSED |
| G2 | REALITY | `time_crystal.rs` | `u32` saturation erased food deficits on long horizons; unsorted events broke bulk-vs-step parity | Exact `u128` food math + stably sorted in-window event splitting | CLOSED |
| G3 | REALITY | `time_crystal.rs` | Flow math ran even when `day == u32::MAX` | Early return when `target_day == self.day` | CLOSED |
| G4 | REALITY | `time_crystal.rs` | `pop_per_quarter * 2` overflow risk in `metropolis()` | `saturating_add` / `saturating_mul` throughout | CLOSED |
| G5 | REALITY | `time_crystal.rs` | Partial cash transfer could exceed `i64::MAX` on receiver | Capped by both `max_send` and `max_recv` (exact zero-sum, overflow-free) | CLOSED |
| G6 | REALITY | `causal_ledger.rs` | `tick` saturation and `slot as u32` truncation mutated state before failing | `u32::try_from(slot)` and `tick.checked_add(1)` checked prior to mutation | CLOSED |
| G7 | REALITY | `causal_ledger.rs` | Public mutable internals, `expect` in rewind, missing layout assertion | Private fields with getters, `pop_if`, `const _: () = assert!(size_of == 32)` | CLOSED |
| G8 | REALITY | `culture_field.rs` | `NaN`/`inf` propagated into `eval()` | `finite_or_zero` on all lanes + clamped `[-1.0, 1.0]` | CLOSED |
| G9 | PARITY | `culture_field.rs` | Negative weights caused sign-flip for max-skeptics vs `TownMedia::react` | Clamped non-negative `[0.0, 1.0]` weights; removed mismatched `freshness` term | CLOSED |
| G10 | REALITY | `acoustic_gossip.rs` | Mutated `headline_len` panicked `headline()`; debunked alerts set `barge_in`; range mismatch | Clamped & UTF-8 boundary backoff in `headline()`; `barge_in` suppressed on negative/non-finite sentiment; `VoiceEffort` ranges (`8/45/90 m`) | CLOSED |
| G11 | PARITY | `five_moonshots_bench.rs` | Missing edge-case tests & unfair `BTreeMap` baseline in M3 | Full edge-case matrix + fair direct-slice 32-meme baseline with `pearson_r > 0.95` | CLOSED |

## Round-2 P2 Polish (Closed Post-Audit)

| ID | Class | Location | Issue | Fix |
|---|---|---|---|---|
| P2-1 | PARITY | `time_crystal.rs:106-122` | Sustained starvation counted `shortages += 1` instead of exact deficit days | Exact `u128` closed-form `deficit_days = days - food_stock / (daily_eaten - daily_produced)` (`bulk_starve(30) == 30 x step(1)`, `shortages == 20`) |
| P2-2 | REALITY | `culture_field.rs:86-103` | Extreme finite `[1e38; 8]` overflowed `f32` accumulators to `inf / inf == NaN` | Accumulate `sum` and `w_norm` in `f64` (`8 * f32::MAX^2 << f64::MAX`) |

## Round-3 Real `--release` Falsification Catch & Final Verification

| ID | Class | Location | Finding | Gold Fix & Verified Result |
|---|---|---|---|---|
| F1 | PARITY | `culture_field.rs:86-99` | Real `--release` bench failed honestly: `pearson_r = -0.5674` (dividing by resident-dependent `w_norm` inverted positive linear response as receptivity grew) | Replaced `w_norm` with constant `CULTURE_AXES as f64` (`8.0`) — branchless, `NaN`/`1e38`-safe, **`2.89 ns/npc vs 40.54 ns/npc (14.0x) | pearson_r=1.0000`** |

**Measured Apple M5 `--release` Suite (`CARGO_BUILD_JOBS=2`, 0 warnings):**
- `five_moonshots_bench`: **5/5 PASS** (`0.01 s`) — M1 `p50=0.019 ms/day · p99=0.092 ms/day · delta=0c`; M2 `rewind(7500)=3.3 us`; M3 `2.89 ns/npc vs 40.54 ns/npc (14.0x), r=1.0000`; M4 `p50=0.042 us · p99=0.042 us | 120 B`; M5 `inc=1 checksum=0xe6e0ec0ba9075df1`
- `living_society_oracle`: **3/3 PASS** (`0.01 s`) — `10k×1k step_hour (24h): p50=23.7 us · p99=24.6 us | 60d_checksum=0x0af219a43435ff2c`
- `foreplay-eris --lib`: **34/34 PASS** (`2.71 s`)

## Remaining Intentional Non-Blocking Follow-Ups (Tracked in `PARKING_LOT.md`)

- **P2-3 (`tests/five_moonshots_bench.rs`):** M3 baseline compares `CultureField::eval` against unfactored `basis_for_kind` dot product rather than full `TownMedia::react` (strong speedup falsifier; follow-up can add direct `TownMedia::react` parity check).
- **P2-4 (`crates/foreplay-eris/Cargo.toml` & `cartridge.rs`):** No `cdylib`/`staticlib` target added (kept `Cargo.toml` strictly disjoint from PR #1147 / sibling PRs). Readback getters, non-Crash incident exports, and distinct error status codes (vs `0` sentinel) deferred until host integration.
- **P2-5 (Single-society unification):** Wire `RoadGraph` / `BodyBridge` as thin adapters over `living::World` + `play/traffic.rs` once `#1057` Day-6 lands — do not maintain two parallel societies.
