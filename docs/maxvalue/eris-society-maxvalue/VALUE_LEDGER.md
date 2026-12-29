# VALUE_LEDGER — `eris-society-maxvalue`

- **Base:** `origin/master` (`44d477767`, includes merged `#1147` `6dae6976a`, `#1146`, `#1198`) + cherry-picked `#1203` commits (`b1392e90b`, `d6575b5c3`, `ba21284d3`).
- **EV Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost`
- **Stop-Loss Bar:** `EV >= 10`
- **Status:** **COMPLETE — HARD STOP #1 (`EV Exhausted`)** after Wave 1 shipped 5/5 bets (`119/119` `--release` tests PASS, `GAP_AUDITOR` `SHIP` `0 P0 / 0 P1`).

## Wave 1 Completed Receipts (5/5 Shipped)

| Rank | ID | Candidate | Skill | EV | Before | After (Apple M5 `--release`) | Audit |
|---|---|---|---|---|---|---|---|
| 1 | `W1-A` | `MacroTraffic::step_edges` `ρ`-orbit cycle collapse + edge cache | `kintsugi` + `moonshot` | **125** | `p50=72,497.9 µs` / `p99=95,838.1 µs` (`15.46 s` oracle) | **`p50=444.1 µs` (`163×`) / `p99=594.8 µs` (`161×`)** (`0.07 s` = **`221×` wall**); `traffic_orbit_oracle` `3/3` (`446.7/1,003.3 µs`) | `SHIP` |
| 2 | `W1-B` | `DualCultureField` (`32 B` exact 5-ch `TownMedia::react` algebra) | `moonshot` | **100** | `r=0.8834` (pos), `0.8152` (mix), `0.3368` (`NEG_6`), `0.0809` (`NEG_3@18h`); `react=415.87 ns` | **`r=1.000000`, `rho=1.000000`, `100%` sign, `err <= 5.96e-8` on ALL 4 climates**; **`3.25 ns/npc` (`127.8×`)** | `SHIP` |
| 3 | `W1-C` | `TimeCrystalTimeline` (10M × 365d counterfactual + `Ctrl+Z` rewind) | `moonshot` + `amok` | **67** | Unwired separate modules | **10M people × 365d × 10k events × 2 branches in `5.314 ms`** (`drift=0¢`, bit-exact rewind, `3/3`) | `SHIP` |
| 4 | `W1-D` | Zero-alloc `AcousticRing` bus + `SocietyState::collect_acoustics` | `amok` + `kintsugi` | **67** | Single-meme struct only | **`p50=0.584 µs · p99=0.708 µs`** (32 memes), `4,120 B`, 0 heap allocs, 0 `unsafe`, checksum-invariant (`4/4`) | `SHIP` |
| 5 | `W1-E` | Residual P2 closure (`RoadSpatialGrid` overflow + FFI/parity tests) | `kintsugi` | **53** | `dim^2` diagonal flood, latent `r=0` prune bug, 3 `.unwrap()`s | `dim<=64` + `overflow`, `r>=2` exact bound, `Aligned64` unaligned FFI tests (`10/10`), `culture_media_parity` (`3/3`) | `SHIP` |

## Post-Wave-1 Re-Score (Why We Stop Cleanly)

| Remaining Candidate | Reason Parked | I | U | P | C | EV | Decision |
|---|---|---|---|---|---|---|---|
| `Street::iter_car_positions` in `src/living/street.rs` | Blocked by active `#1184`, `#1153`, `#1200` on `living/*` | 3 | 3 | 1 | 4 | **2.25** | PARKED (`< 10`) |
| Standalone `foreplay-eris-c` `cdylib` workspace crate | No external host consumer yet (`docs/C_ABI.md` recipe ready) | 2 | 3 | 3 | 3 | **6.0** | PARKED (`< 10`) |
| `plugins/eris.fplugin` catalog refresh (`fpkit scan --write`) | Run once after PR merges to `master` to avoid catalog conflicts | 2 | 2 | 4 | 2 | **8.0** | PARKED (`< 10`) |
| Test `.unwrap()` -> `.expect()` in `dual_culture_moonshot` / `acoustic_society_bus` | Cosmetic test diagnostics only | 1 | 1 | 5 | 1 | **5.0** | PARKED (`< 10`) |

All unblocked candidates now score `< 10`. Stopping cleanly per `maxvalue` Stop-Loss #1.
