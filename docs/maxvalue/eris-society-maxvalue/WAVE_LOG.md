# WAVE_LOG — `eris-society-maxvalue`

## Wave 1 (`W1-A`–`W1-E`) — Complete
- **Branch:** `gemini/eris-society-maxvalue-amok` (based directly on `origin/master` `44d477767`, includes merged `#1147` + all `#1203` commits, zero conflicts).
- **Isolation:** 0 edits to `src/living/*`, `Cargo.toml`, `foreplay-audio/*`, or `plugins/*`.
- **Fresh `GAP_AUDITOR` (`b5d17708`):** `VERDICT: SHIP` (`0 P0 / 0 P1 / 4 minor P2`) across Round 1 + 3-file delta audit (including full IEEE-754 equivalence proof over all `(2^32)^10` inputs for `DualCultureField::eval`).

### Verified Apple M5 `--release` Suite (`119 / 119 PASS`, 0 warnings)
| Suite | Pass | Key Measured Numbers |
|---|---|---|
| `foreplay-eris --lib` | `74 / 74` | `3.86 s` (includes `RoadSpatialGrid` 100-road brute-force parity + 4,500-road `dim=64` cap) |
| `living_society_oracle` | `4 / 4` | **`p50=444.1 µs · p99=594.8 µs`** (`163×` / `161×` vs `72.5 / 95.8 ms`; wall `0.07 s` vs `15.46 s` = **`221×`**) |
| `traffic_orbit_oracle` | `3 / 3` | **`p50=446.7 µs · p99=1,003.3 µs`**, 0 edge mismatches across 10 topologies × 6 timesteps |
| `dual_culture_moonshot` | `3 / 3` | **`eval=3.25 ns/npc` (`127.8×` vs `415.87 ns`)**, **`r=1.000000`, `rho=1.000000`, `err <= 5.96e-8`** on all 4 climates |
| `time_crystal_timeline` | `3 / 3` | **10M people × 365d × 10k events × 2 branches = `5.314 ms`**, `drift=0¢`, `d_shortages=638,000` |
| `acoustic_society_bus` | `4 / 4` | **`p50=0.584 µs · p99=0.708 µs`** (32 memes), `4,120 B`, zero allocs, zero `unsafe` |
| `cartridge_v2_abi` | `10 / 10` | All 14 v2 exports + 9 `ERIS_*` codes + `Aligned64` unaligned/overlap/null/`NaN` FFI + `0xA5` guard bytes |
| `c_abi_header_smoke` | `2 / 2` | Strict `cc -std=c11` & `c++ -std=c++17` (`-Wall -Wextra -Werror -pedantic`) + bidirectional 20-symbol check |
| `culture_media_parity` | `3 / 3` | Legacy 8-axis baseline parity preserved, zero `.unwrap()`, `>=95%` mixed sign assert |
| `living_society_adapter` | `4 / 4` | `World::small` & `county`, empty/NaN safe, `0` `unsafe`, `0` edits to `living/*` |
| `five_moonshots_bench` | `5 / 5` | M1 `0.036/0.229 ms`, M2 `4.4 µs`, M3 `3.82 ns 22.5× r=1.0000`, M4 `41/42 ns`, M5 `0x71338193553e7331` |
| `time_crystal_event_batch` | `4 / 4` | `city_sched` `19.03×` @ 1k, `15.11×` @ 10k, `14.23×` @ 50k |
