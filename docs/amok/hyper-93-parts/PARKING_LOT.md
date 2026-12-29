# Parking Lot & Graveyard — `#1059` Wave 4 AMOK

## True Long Pole (External Gate — Honestly Parked)
- **Windows UE 5.8 BuildId `55116800` Live Oracle Recording Packs:** Required by `docs/ports/hyper-gamedev-suite/ORACLE_RECORDING_LIST.md` to promote rows from `partial` ("matches the spec") to `equivalent` in `docs/ports/hyper-gamedev-suite/parity.json`. `parity.json` remains strictly untouched (`93 partial / 0 equivalent`); `hyper_oracle_diff` + `hyper_oracle_repair` are ready to ingest the first pack immediately with zero code changes.

## Deferred Scope (Wave 5+)
- **36 `foreplay-player` `hyper*` Track H modules** (`UI`, `MainMenu`, `MapSystem`, `Save`, `OnlineMultiplayerFramework`, `ReplicationSubSystem`, `HyperPSOPrecaching`, `HyperInstanceOptimizer`, etc.) and **`#45 Fishing`** headless extraction (currently Wayfarer `foreplay-player` walk only): deferred to Wave 5 to keep Wave 4 strictly disjoint from `foreplay-player`/`foreplay-showcase` active PRs.
- **Unifying `finite_math.rs` into `foreplay-ir`:** Deferred to Wave 5 to avoid touching `foreplay-ir` (which triggers full 20-shard workspace rebuilds across all downstream crates).

## Graveyard (Rejected / Replaced Patterns)
- **Explicit-Euler weapon/landing-bob springs (`weapon.rs`, `fp_parkour.rs`):** Diverged to `±Inf`/`NaN` at `dt = 0.1 s` inside valid `FeelSpecKnob` bounds (`stiffness = 400, damping = 2`). Replaced with unconditionally stable implicit-Euler integration.
- **Pairwise epsilon comparator inside `Vec::sort_by` (`utility.rs`):** Violated strict weak ordering (`A < B < C < A` cycles) and panicked Rust 1.81+ `driftsort`. Replaced with quantized total ordering.
- **`while` loop `wrap_angle_rad` (`world_interaction.rs`, `wingsuit_aerial.rs`):** Hung forever when `|angle| >= 1e9` (`ULP > TAU`) or `±Inf`. Replaced with O(1) `rem_euclid` (`f64` post-frequency phase wrapping in `WindShearConfig::sample`).
- **Silent `.min()` frame truncation in `extract_residuals` (`hyper_oracle_repair.rs`, caught by `AUD-2`):** Allowed truncated candidate traces to score lower loss and panic OOB on the next LM iteration. Replaced with strict frame-length equality rejection.
