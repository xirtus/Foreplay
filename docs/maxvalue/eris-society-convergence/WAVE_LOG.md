# WAVE_LOG — `eris-society-convergence` (Wave 2)

- **Branch:** `gemini/eris-society-convergence-amok` (based directly on `origin/master` `5c2a39314`).
- **Fresh Zero-History `GAP_AUDITOR` (`71600290`):** **`VERDICT: SHIP` (`0 P0 / 0 P1 / 4 minor P2`)**.
- **Mid-Run Test Fix:** `tests/living_adapter_linear_sync.rs` switched from `World::county(7, 2, 16)` (16-home walking distance, 0 cars) to `World::small(7)` with `Bar` anchor (`700 m`, watched before `advance(7 * HOUR)`), matching `living::street::tests::drive_step_uses_isolated_rng` verbatim.

## Verified Apple M5 `--release` Suite (`155 / 155 PASS`, 0 warnings)

| Suite | Result | Key Measured Evidence |
|---|---|---|
| `foreplay-eris --lib` | `89 / 89` | `3.67 s` |
| `living_adapter_linear_sync` (`W2-B`) | `3 / 3` | **`4.67 µs` vs `1,759.12 µs` at `C=1,500` cars (`376.9×` speedup!)** |
| `society_closed_loop_acoustics` (`W2-A`) | `5 / 5` | `0.01 s` · `32 B` `CrowdAcousticProfile`, calm `38 dB` vs panicking plaza masking whispers & passing shouts, `WALL_OCCLUSION_DB` |
| `city_society_convergence` (`W2-C`) | `3 / 3` | `0.00 s` · zero-unfold `&City`, `i128` cash conserved, 365d forecast diverges cleanly |
| `cartridge_v3_abi` (`W2-D`) | `6 / 6` | `0.00 s` · all 5 v3 exports, `Aligned64` + `0xA5` guard bytes, crash raises & debunk clears `barge_in_count` |
| `c_abi_header_smoke` (`W2-D`) | `2 / 2` | `0.12 s` · **26/26** bidirectional symbol check, strict `cc -std=c11` + `c++ -std=c++17` (`-Wall -Wextra -Werror -pedantic`) |
| `society_convergence_scorecard` (`W2-E`) | `4 / 4` | `0.00 s` · `const fn pass()`, strict RFC-8259 JSON, live `SocietyState` snapshot |
| `acoustic_society_bus` | `4 / 4` | `0.00 s` · 0 `.unwrap()` |
| `cartridge_v2_abi` | `10 / 10` | `0.00 s` |
| `culture_media_parity` | `3 / 3` | `0.02 s` |
| `dual_culture_moonshot` | `3 / 3` | `0.07 s` · **`153.5×`** (`3.41 ns/npc` vs `523.18 ns/npc`), `r=1.000000`, `err <= 5.96e-8`, 0 `.unwrap()` |
| `five_moonshots_bench` | `5 / 5` | `0.01 s` |
| `living_society_adapter` | `4 / 4` | `0.03 s` |
| `living_society_oracle` | `4 / 4` | `0.10 s` · **`p50=297.1 µs · p99=452.9 µs`** (`60d=0x145dca6bf95a0d38`) |
| `traffic_orbit_oracle` | `3 / 3` | `0.02 s` · **`p50=272.7 µs · p99=683.2 µs`** |
| `time_crystal_timeline` | `3 / 3` | `0.02 s` · `14.563 ms` (`drift=0¢`) |
| `time_crystal_event_batch` | `4 / 4` | `0.08 s` · **`34.19×`** @ 1k, **`18.06×`** @ 50k |
