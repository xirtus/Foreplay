# BASELINE — `eris-society-maxvalue` (Measured Before Wave 1)

Platform: Apple M5 (`aarch64-apple-darwin`, `--release`, `CARGO_BUILD_JOBS=2`), measured on `ba21284d3` (`#1203` atop `#1147` `ec94e8b28`):

| Subsystem | Metric | Measured Baseline | Bottleneck / Gap |
|---|---|---|---|
| `MacroTraffic::step_edges` | `10k drivers × 1k edges` (`3,600 s` hour) | `p50 = 72,497.9 µs`, `p99 = 95,838.1 µs` | 4.17M inner-loop hops/hour, repeated vtable & detour scans, per-hop `vehicles` writes |
| `CultureField` vs `TownMedia::react` | Positive (12 memes, n=4,096) | `r = 0.8834`, `rho = 0.8890`, `5.78 ns` vs `109.40 ns` (`18.9×`) | Heuristic 8-axis weights diverge from exact `react` formula |
| `CultureField` vs `TownMedia::react` | Mixed (7 memes, n=4,096) | `r = 0.8152`, `rho = 0.8119` | Same |
| `CultureField` vs `TownMedia::react` | Negative backlash (`NEG_6` / `NEG_3@18h`) | `r = 0.3368` / `r = 0.0809` (`16/16 ≤ 0`) | `media.rs` flips skepticism slope (`+0.5*skep`) when `sentiment < 0` |
| `TimeCrystalCity` + `CausalLedger` | 10M-person counterfactual branching | Not wired (two separate modules) | No atomic fork / shock / 365-day fast-forward / diff / `Ctrl+Z` rewind API |
| `AcousticBroadcast` | Live `SocietyState` voice stream handoff | Single-meme constructor only | No zero-alloc ring, dedup cursor, or `barge_in` priority sorting |
| `RoadSpatialGrid` | Diagonal road spanning whole map | Inserts up to `dim^2` (`16,384`) cells | Missing coarse/span guard for long diagonal edges |
