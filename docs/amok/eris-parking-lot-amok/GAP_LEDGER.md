# GAP_LEDGER — `eris-parking-lot-amok` (All 5 Deferred Follow-Ups)

Fresh zero-shared-history `GAP_AUDITOR` (`385a24f7`) audited all 11 touched files + referenced `living/*` / `society/*` / workspace lints across Round 1 and delta re-verification.

**Verdict:** `SHIP` (**0 P0 / 0 P1**)

## Round 1 → Closure Ledger

| ID | Class | Location | Finding | Kintsugi Fix | Status |
|---|---|---|---|---|---|
| P1-1 | PERF_FLOOR | `living_adapter.rs:91-118,172-182,344-366` | `O(R_empty × P)` town fallback scan + `O(C × R)` `nearest_road_edge` in `sync_world` | `neighbors` built first; deterministic `O(R + E)` multi-source BFS for `towns` (nearest-place fallback only for unseeded disconnected components); exact expanding-ring `RoadSpatialGrid` (amortized `O(1)` nearest lookup); zero-edit `Street::place_of` `O(C)` limit documented | CLOSED |
| P2-1 | PARITY | `include/foreplay_eris_society.h:168-174` | `report_supply_shortage` doc omitted `ERIS_ERR_INVALID_TOWN` | Added `ERIS_ERR_INVALID_TOWN` to return-code doc | CLOSED |
| P2-2 | PARITY | `living_adapter.rs` (`ledger_from_world`) | Only summed `world.town_cash` (omitted `firms.cash` & `folk.money`) | Seeds `treasury` (`town_cash`), `merchants` (`firms.cash`), and `households` (`folk.money`) with exact `i128` sums clamped to `i64`; `outside` documented as excluded off-map balance | CLOSED |
| P2-3 | REALITY | `living_adapter.rs` (`sync_world`) | `reported_incidents += 1` fired even when `ev.what == What::Nothing` | Gated by `has_live_event` (`ev.what != What::Nothing`) | CLOSED |
| P2-4 | REALITY | `tests/c_abi_header_smoke.rs:139-160` | `parse_header_declared_symbols` only checked `EXPECTED_SYMBOLS` (one-directional) | Scans every `eris_*(` declaration outside comment lines for bidirectional drift detection | CLOSED |
| P2-5 | REALITY | `tests/living_society_adapter.rs:199-201` | Asserted `synced_cars <= len()` without asserting `> 0` when cars exist | Asserts `report.synced_cars > 0` whenever `!world.street.cars.is_empty()` | CLOSED |

## Verified Apple M5 `--release` Suite (`CARGO_BUILD_JOBS=2`, 70/70 PASS, 0 warnings)

- `foreplay-eris --lib`: **40/40 PASS** (`3.32 s`)
- `c_abi_header_smoke`: **2/2 PASS** (`0.21 s`, strict C11 + C++17 + bidirectional 20-symbol check)
- `cartridge_v2_abi`: **8/8 PASS** (`0.00 s`)
- `culture_media_parity`: **3/3 PASS** (`0.00 s`, positive `r=0.8834 rho=0.8890 sign=100% 18.9×`; mixed `r=0.8152 rho=0.8119 sign=100%`; negative `16/16` corners non-positive `sign=100%`)
- `five_moonshots_bench`: **5/5 PASS** (`0.01 s`, M1 `0.035/0.198 ms`, M2 `3.6 µs`, M3 `4.23 vs 99.11 ns 23.4× r=1.0000`, M4 `41/42 ns`, M5 `0x71338193553e7331`)
- `living_society_adapter`: **4/4 PASS** (`0.02 s`, 0 `unsafe`, 0 edits to `living/*`)
- `living_society_oracle`: **4/4 PASS** (`15.46 s`, `60d=0x21b335f23181434d`; pre-existing base `#1147` `ec94e8b28` full-`3600 s` `step_edges` cost `p50=72.5 ms · p99=95.8 ms` flagged in `NEXT_150_IDEAS.md`)
- `time_crystal_event_batch`: **4/4 PASS** (`0.08 s`, `city_sched` **`28.99×`** @ `n=1k`, **`18.47×`** @ `n=10k`, **`10.34×`** @ `n=50k`)

## Remaining Non-Blocking P2s (Tracked in `PARKING_LOT.md`)
- `RoadSpatialGrid::build`: cap `dim` or handle single full-diagonal segments without inserting into `dim^2` cells.
- `culture_media_parity.rs`: 3 test-only `.unwrap()` calls; optional `sign_agree_pct` assert on mixed climate.
- `cartridge_v2_abi.rs`: explicit unaligned/overlapping/NaN/null test for `eris_culture_eval_8` and null `out_incident_id` on road-block/shortage.
