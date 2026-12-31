# Eris Society Megawave — Value Ledger (Wave 3)

Formula: `EV = (Impact * Urgency * Probability) / Cost` (scale: I, U in 1..10, P in 0.1..1.0, C in 0.5..5.0; stop-loss `EV < 10`).

| ID | Slice | Route | Impact | Urgency | Prob | Cost | EV | Owned Files | Status |
|---|---|---|---|---|---|---|---|---|---|
| **M1** | Live Fernbank `IslandSocietyBridge` + `apply_society_acoustics` + 150% crash-lane & O(towns) cache | `megawave` / `moonshot` | 10 | 10 | 0.94 | 0.75 | **125** | `crates/foreplay-showcase/src/play/{audio,society_live}.rs`, `crates/foreplay-showcase/tests/island_society_live.rs` | Shipped (PR CI) |
| **M2** | `eris --society` headless Factory CLI (`--json`, `--forecast`, macro deltas, OOM caps, zero-horizon guard) | `megawave` | 10 | 9 | 0.97 | 0.70 | **125** | `crates/foreplay-eris/src/bin/eris.rs`, `crates/foreplay-eris/tests/eris_cli_society.rs` | Shipped (144/144 local + PR CI) |
| **M3** | Zero-alloc `traffic.rs` lane-speed scales, `crashing_driver_lanes`, & zero-alloc 120 Hz `Traffic::step` scratch buffers | `kintsugi` | 8 | 9 | 0.97 | 0.70 | **100** | `crates/foreplay-showcase/src/play/traffic.rs` | Shipped (PR CI) |
| **M5** | C-ABI v3.1 (`eris_cartridge_step_seconds`, `eris_time_crystal_forecast` -> 28 symbols, coherent mixed step) | `moonshot` | 9 | 8 | 0.95 | 0.75 | **91** | `crates/foreplay-eris/src/society/cartridge.rs`, `crates/foreplay-eris/include/foreplay_eris_society.h`, `crates/foreplay-eris/docs/C_ABI.md`, `crates/foreplay-eris/tests/{c_abi_header_smoke,cartridge_v3_abi}.rs` | Shipped (144/144 local + C11/C++17 + PR CI) |
| **M4** | Kintsugi P2 closure (`-0.00 -> 0.00`, `-0.0 -> +0.0`, `TownMedia::barge_in_count`) | `kintsugi` | 6 | 7 | 0.95 | 0.50 | **80** | `crates/foreplay-eris/src/society/{scorecard,city_bridge,media}.rs`, `crates/foreplay-eris/tests/society_kintsugi_invariants.rs` | Shipped (144/144 local + PR CI) |
| **X1** | `game.rs` live tick hookup | `deferred` | — | — | — | — | — | Blocked by open PR `#1184` | Deferred |
| **X2** | `TownMedia::react` / `culture_field.rs` refactor | `deferred` | — | — | — | — | — | Blocked by open PR `#1232` | Deferred |
| **X3** | `crowd.rs` / `voices.rs` live speech hookup | `deferred` | — | — | — | — | — | Blocked by open PR `#1235` | Deferred |
