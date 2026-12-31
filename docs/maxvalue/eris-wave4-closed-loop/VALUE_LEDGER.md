# Eris Living-World Closed-Loop — Value Ledger (Wave 4)

Formula: `EV = (Impact * Unlock * Prob) / Cost` (scale `1..5`; stop-loss `EV < 10`).

| ID | Slice | Route | I / U / P / C | EV | Owned Files | Status |
|---|---|---|---|---|---|---|
| **W4-G1** | Bidirectional `World<->Society` coupler, live `Market::open_road`, single-pass `O(N+J)` `wage_day()` | `megawave` + `kintsugi` | 5 / 5 / 5 / 2.0 | **62.5** | `society/living_adapter.rs`, `living/market.rs`, `tests/living_society_closed_loop.rs` | Shipped (PR CI) |
| **W4-E1** | `foreplay-player::society_runtime` (`foreplay-eris` <-> `foreplay-sim` <-> `foreplay-audio::CrowdMurmurBed` <-> `MetropolisWorld` + `pub use foreplay_eris`) | `megawave` | 5 / 5 / 4.7 / 2.0 | **58.8** | `foreplay-player/src/{lib,society_runtime}.rs`, `foreplay-player/tests/society_runtime_bridge.rs` | Shipped (PR CI) |
| **W4-E2** | `foreplay-persona::society_face_bridge` (zero-`Cargo.toml` POD mirror -> `LivingPersonaFace`, `PhysiologicalSkinState`, `0..=14` visemes, `CrowdMoodSample`, gait) | `megawave` + `moonshot` | 5 / 5 / 4.6 / 2.0 | **57.5** | `foreplay-persona/src/{lib,society_face_bridge}.rs`, `foreplay-persona/tests/society_face_bridge.rs` | Shipped (PR CI) |
| **W4-G3** | Kill P0 `visit_quarter` stale-clock corruption, `compact_delta_log`, `O(1)` `ResidentCity` cold cache, coupled Tier-1 day | `kintsugi` + `moonshot` | 5 / 4 / 5 / 2.0 | **50.0** | `living/lod.rs`, `living/resident.rs`, `tests/lod_revisit_and_resident_cache.rs` | Shipped (PR CI) |
| **W4-G2** | Multi-hop Dijkstra `TrafficRouter`, congestion-routed EMS/Tow/Freight dispatches, zero-alloc hop-bucket `promote_nearest` | `moonshot` + `kintsugi` | 5 / 4 / 5 / 2.0 | **50.0** | `society/traffic.rs`, `tests/traffic_multihop_dispatch.rs` | Shipped (PR CI) |
| **W4-G4** | Kill P0 `NaN`-max-salience & `on_patron_enter` Day-1 lock + zero-alloc Acoustic<->Rumor physical contagion + 64-bit Bloom dedup | `kintsugi` + `moonshot` | 4 / 5 / 5 / 2.0 | **50.0** | `society/acoustic_gossip.rs`, `living/rumor.rs`, `tests/acoustic_rumor_contagion.rs` | Shipped (PR CI) |
| **W4-G5** | Eliminate 7x `O(C^2)` loops & 8 per-tick `Vec` allocs in watched `World::drive_step` + `bumps()` (exact 16 m grid parity) | `kintsugi` | 5 / 4 / 5 / 2.0 | **50.0** | `living/street.rs`, `tests/street_linear_physics.rs` | Shipped (PR CI) |
| **W4-G6** | `Arc` CoW checkpoints, shared-baseline multi-policy Pareto batch, zero-sum elastic economy, forensic `CausalLedger` queries | `moonshot` | 5 / 4 / 5 / 2.4 | **41.7** | `society/{time_crystal,timeline,causal_ledger}.rs`, `tests/time_crystal_policy_oracle.rs` | Shipped (PR CI) |
