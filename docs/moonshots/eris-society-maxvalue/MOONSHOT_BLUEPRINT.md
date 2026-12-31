# MOONSHOT_BLUEPRINT — `eris-society-maxvalue`

## Wild Bet 1 (`W1-A`): `ρ`-Orbit Cycle-Collapse + Frozen-Edge Cache in `MacroTraffic::step_edges`
- **Mechanism:** Because `EdgeFlow::current_speed_mps`, `congestion`, and `bad_hours` are frozen across the driver advance loop in `step_edges`, precompute `(edge_len, base_speed, detour_next)` once in `O(E)`, accumulate `remaining_s` in `f64`, detect repeating edges inside a stack-only 32-slot orbit table (`0` heap allocs), skip `full_cycles` in `O(1)` (`1` division) respecting `MAX_HOPS_PER_STEP = 1024`, and apply vehicle count delta once per driver (`start -> end`).
- **Falsification Test (`tests/traffic_orbit_oracle.rs`):** Compare fast `step_edges` against an inline unaccelerated reference hop-by-hop oracle across rings, 4-cycles, 8-cycles, grids, congested detours, disconnected components, isolated edges, zero-vehicle uncounted drivers, and `1s == 60s == 3600s` timestep invariance.
- **Kill Criterion:** Must achieve **`>= 50×` speedup** on `10k × 1k step_hour` (`p99 < 1,500 µs` vs `95,838 µs` baseline) with **0 edge mismatches** and **`< 1e-3 m` progress delta** vs brute-force oracle.

## Wild Bet 2 (`W1-B`): Exact 5-Channel `DualCultureField` (`32 B` Half-Cache-Line)
- **Mechanism:** `TownMedia::react` is an **exact** 5-dimensional linear functional over `[pos_interrupt, pos_ad, pos_rumor, pos_cultural, neg_backlash]`! Projecting any number of active memes into 5 sufficient statistics (plus 3 summary lanes `[active_norm, mean_freshness, interrupt_ratio]` = exact `32 B` `#[repr(C)]`) yields an exact 5-FMA dot product (`f64`-accumulated, branchless, `NaN`/`1e38`-safe).
- **Falsification Test (`tests/dual_culture_moonshot.rs`):** Verify vs exact mean `TownMedia::react` across 4,096 residents + all 16 trait corners on positive, mixed, negative (`NEG_6`), and decayed (`NEG_3@18h`) climates.
- **Kill Criterion:** Must hit **`max_abs_err < 1e-5`**, **`pearson_r > 0.9999`**, **`spearman_rho > 0.9999`**, **`100.0%` sign agreement** across ALL 4 climates (including `NEG_3@18h`, lifting `0.0809 → 1.0000`!), and **`>= 25×` speedup** over `TownMedia::react` loop (`< 5 ns/NPC`).

## Wild Bet 3 (`W1-C`): `TimeCrystalTimeline` (10M-Person Counterfactual What-If Oracle)
- **Mechanism:** Fuse `TimeCrystalCity` (`80 B`/quarter), `EventSchedule` (`O(log N)` zero-alloc cursor), and `CausalLedger` (`32 B` `Ctrl+Z` audit trail) into a branchable counterfactual timeline: snapshot checkpoints, fork a 10M-person city, apply tax/wage/rationing/disaster shocks, fast-forward 365 days in milliseconds, diff `(delta_population, delta_households_cents, delta_merchants_cents, delta_shortages, delta_incidents, conserved_delta_cents == 0)`, and rewind cleanly to any checkpoint!
- **Falsification Test (`tests/time_crystal_timeline.rs`):** Fork a 10M-person (4,000-quarter) metropolis, simulate 365 days with 10,000 scheduled rare events + tax/shortage shocks, assert zero-sum `total_delta_cents() == 0`, exact rewind parity to pre-fork checkpoint, and `--release` latency.
- **Kill Criterion:** 10M-person fork + 365-day counterfactual diff must complete in **`< 50 ms`** on 1 core with exact zero-sum cash conservation (`delta == 0`) and exact rewind bit-parity.

## Wild Bet 4 (`W1-D`): Zero-Alloc `AcousticRing` Event Bus (`SocietyState::collect_acoustics`)
- **Mechanism:** Fixed-capacity stack/reusable ring buffer (`AcousticRing`, 32 slots, zero heap allocations per frame) that drains active memes from `TownMedia`, sorts live non-debunked `barge_in` alerts first, deduplicates already-voiced meme IDs via a compact generation/ID ring, and filters by listener hearing budget (`max_packets`).
- **Falsification Test (`tests/acoustic_society_bus.rs`):** Verify crash/roadblock/fire/shortage/debunked-alert streaming through `SocietyState::collect_acoustics`, `barge_in` priority preemption, dedup stability across frames, UTF-8 safety, and `--release` throughput (`< 2 µs` for 32 memes).
- **Kill Criterion:** Zero heap allocations in steady-state `collect_acoustics`, `< 2 µs` p99 per town refresh, 100% debunked `barge_in` suppression.

## Wild Bet 5 (`W1-E`): Residual Kintsugi P2 Hardening
- **Mechanism:** Cap `RoadSpatialGrid` per-road insertion footprint (long diagonal edges spanning `> 32` cells go to a tiny `overflow: Vec<u32>` checked once per query, preserving exact nearest-road output while eliminating `dim^2` blowup), add `eris_culture_eval_8` unaligned/overlap/`NaN`/null + null `out_incident_id` tests in `cartridge_v2_abi.rs`, replace 3 test `.unwrap()`s in `culture_media_parity.rs` with `.expect()` + mixed sign assertion.
- **Kill Criterion:** Exact grid-vs-brute-force parity on diagonal-road synthetic `Land` + 100% passing tests.
