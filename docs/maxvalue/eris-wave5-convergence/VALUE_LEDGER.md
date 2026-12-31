# MaxValue Portfolio Ledger — Eris Wave 5 Living-World Convergence

EV formula: `EV = (User_Impact * Ecosystem_Unlock * Ship_Probability) / Critical_Path_Cost` (threshold: `EV >= 10`).

| Rank | Slice | Route | Impact | Unlock | Prob | Cost | EV | Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | `S0`: Serial Spine (`lib.rs` / `tabs/mod.rs` seams + PR collision radar + plan/ledger) | `spine` | 4 | 5 | 5 | 0.5 | **200** | `SHIPPED` |
| 1 | `S1` `fernbank`: Live `IslandSocietyBridge` wired into `Alive` + `IslandGame` (`weather_fx.rs`, `society_live.rs`, `game.rs`) with per-lane crash attribution & blended acoustics | `amok` | 5 | 5 | 5 | 1.0 | **125** | `SHIPPED` |
| 2 | `S2` `dirty-csr`: `DirtyVenueCsr` wired into live `World` / `mind.rs` + single-source `TownMedia::barge_in_count` in `society/{mod,cartridge}.rs` | `kintsugi` | 5 | 4.8 | 5 | 1.0 | **120** | `SHIPPED` |
| 3 | `S3` `world-pulse`: `foreplay-eris::world_pulse` regional trade/migration/media/lead convergence + exact `postcard` / RFC-8259 JSON round-trip | `moonshot` + `kintsugi` | 4.8 | 5 | 5 | 1.0 | **120** | `SHIPPED` |
| 4 | `S4` `estate-circles`: Linearized `O(N^2)` elimination in `living/{circles,estate}.rs` (`new_leader`, `founders`, `free_room`, `worth_a_week`, `new_rent`, `sell_a_house`, `move_away`) | `kintsugi` | 4.8 | 4.6 | 5 | 1.0 | **110** | `SHIPPED` |
| 5 | `S5` `editor-studio`: `foreplay-editor::tabs::society_studio` live dock + real `TimeCrystalTimeline` scrubbing & timing inside `living_world_dock.rs` | `amok` | 4.6 | 4.6 | 5 | 1.0 | **106** | `SHIPPED` |
| 6 | `S6` `carbon-fuzzer`: `foreplay-verifier::eris_society_verifier` 5-pillar adversarial oracle + C-ABI v3.1 28-symbol hostile harness + 6 `proptest!` suites | `gaps-auditor` | 4.8 | 4.8 | 5 | 1.1 | **105** | `SHIPPED` |

## Audit & Ship Gates
- **Core Eris Audit (`S2`, `S3`, `S4`):** `1 P0` (`WorldPulse::from_wire` relative ID preservation after coalescing) + `2 P1` (`DirtyVenueCsr::ensure_venues` growth tail & `World::mark_venue_dirty` initialization parity) + `2 P2` caught and repaired prior to ship -> **0 P0 / 0 P1 / 0 boundary violations**.
- **Ecosystem Audit (`S1`, `S5`, `S6`):** **0 P0 / 0 P1 / 0 boundary violations** (`1` non-blocking P2 note on uncapped interactive undo history in `LivingWorldDock`).
- **Constraints Verified:** `0` `Cargo.toml` edits, `0` forbidden-file touches (`foreplay-editor/src/lib.rs`, `scene.wgsl`, `environment.wgsl`, `wave2b_fuzzers.rs`, `foreplay-audio`), `21/21` `.rs` files syntax-clean under `rustfmt --edition 2024`, `frame_call_xray.py` strict categories clean, and `62` new tests (`43` `--lib` + `19` integration) queued for cloud `pr-ci`.
