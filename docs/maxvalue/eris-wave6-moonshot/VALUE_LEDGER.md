# MaxValue Portfolio Ledger — Eris Wave 6 Kintsugi & Moonshot Convergence

EV formula: `EV = (User_Impact * Ecosystem_Unlock * Ship_Probability) / Critical_Path_Cost` (`1..5` scale, threshold `EV >= 10`).
Base commit: `4e8269ae6092af9591551820b9a8e75706684f90`.

| Rank | Slice | Route | Owned Files Shipped | Impact | Unlock | Prob | Cost | EV | Status |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `w6-factory` | `megawave` (`FLYWHEEL_MANDATE`, ZERO-CARGO) | `scripts/{verify_eris_society_factory,test_verify_eris_society_factory,check_eris_c_abi_drift,test_check_eris_c_abi_drift}.py`, `tools/agent-chat/{mission,test_mission}.py` | 5 | 5 | 5 | 1.0 | **125.0** | `SHIPPED` |
| 2 | `w6-city-gold` | `kintsugi` + `moonshot` | `crates/foreplay-eris/src/living/city.rs` | 5 | 5 | 5 | 2.0 | **62.5** | `SHIPPED` |
| 3 | `w6-ai-smartobj` | `moonshot` (`10x–50x`) | `crates/foreplay-ai/src/statetree_smartobjects.rs` | 5 | 4.8 | 4.5 | 2.0 | **54.0** | `SHIPPED` |
| 4 | `w6-love-hunt` | `moonshot` (`20x–5,000x`) | `crates/foreplay-eris/src/living/love.rs`, `crates/foreplay-eris/src/hunt.rs` | 4.5 | 4.5 | 5 | 2.0 | **50.6** | `SHIPPED` |
| 5 | `w6-cast-story` | `kintsugi` | `crates/foreplay-eris/src/cast.rs`, `crates/foreplay-eris/src/living/story.rs` | 4 | 4 | 5 | 2.0 | **40.0** | `SHIPPED` |
| 6 | `w6-cli-bridge` | `kintsugi` | `crates/foreplay-eris/src/bin/eris.rs`, `crates/foreplay-eris/src/society/city_bridge.rs` | 4 | 4 | 5 | 2.0 | **40.0** | `SHIPPED` |
| 7 | `w6-player-wire` | `megawave` | `crates/foreplay-player/src/{runtime,living_runtime}.rs`, `crates/foreplay-player/tests/{player_runtime_society,living_society_face_bridge}.rs` | 5 | 4 | 4 | 2.0 | **40.0** | `SHIPPED` |
| 8 | `w6-street-law` | `moonshot` + `kintsugi` | `crates/foreplay-eris/src/living/{street,law}.rs` | 4 | 4 | 4 | 2.0 | **32.0** | `SHIPPED` |

## Audit & Verification Gates
- **Core Audit (`w6-city-gold`, `w6-love-hunt`, `w6-street-law`, `w6-cast-story`):** Caught and fixed `1 P0` (`E0502` borrow in `city.rs` test) + `2 P2`s (test headroom & duplicate `What::MovedAway` on revisit) prior to ship -> **0 P0 / 0 P1 / 0 violations**.
- **Ecosystem / Factory / AI Audit (`w6-factory`, `w6-ai-smartobj`, `w6-cli-bridge`, `w6-player-wire`):** **0 P0 / 0 P1 / 0 violations**.
- **Direct Python Verification:** `18/18` new factory/drift/mission unit tests OK, `29/29` `tools/agent-chat` tests OK, live `check_eris_c_abi_drift.py` OK (`symbols 28/28/28`, `constants 14/14/14`, `ErisForecastResult 72B / 10 fields`).
- **Rust Static & Boundary Gates:** `14/14` `.rs` files clean under `rustfmt --edition 2024`, `frame_call_xray.py` strict categories clean, `0` `Cargo.toml` edits, `0` overlaps with PR `#1353` or any open PR; `33` new Rust tests (`29` `--lib`/`--bin` + `4` integration) verified in cloud `pr-ci`.
