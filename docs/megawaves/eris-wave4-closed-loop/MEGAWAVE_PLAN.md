# Eris Living-World Closed-Loop Megawave — Wave 4 (`eris-wave4-closed-loop`)

> **Date:** 2026-12-29  
> **Base:** `origin/master` (`60dc47c10`)  
> **Scope:** Close every unconflicted causal loop, kill 3 verified P0/P1 reality bugs (`TwoTierCity::visit_quarter` stale-clock corruption, `RumorSlot` NaN-max-salience & `on_patron_enter` Day-1 lock, dead `Market::open_road` boolean), crush 4 verified `O(N^2)`/`O(E)`/`ELZ1`-unfold physics-floor cliffs, and wire `foreplay-eris::society` across `foreplay-player` (`foreplay-sim` + `foreplay-audio`) and `foreplay-persona` (GENNY face/skin/visemes/gait) — with **zero** `Cargo.toml` edits and **zero** overlap against Wave 3 PR `#1247` or open PRs `#1232`, `#1235`, `#1184`.

## 1. Horizon Compression (12-Month Projection -> Today)

| Horizon | Target | Status |
|---|---|---|
| **NOW (Wave 4, 8-wide)** | Bidirectional `World<->Society` closed loop + live `Market::open_road` (`G1`); multi-hop Dijkstra `TrafficRouter` + congestion-routed dispatches + zero-alloc `promote_nearest` (`G2`); unified `visit_quarter` hydration + `compact_delta_log` + `O(1)` `ResidentCity` cold cache + coupled Tier-1 day (`G3`); `NaN`/stale-lock rumor fixes + zero-alloc Acoustic<->Rumor physical contagion (`G4`); linear zero-alloc `World::drive_step` + `bumps()` (`G5`); CoW `Arc` `TimeCrystalTimeline` + multi-policy Pareto batch + elastic economy + forensic `CausalLedger` (`G6`); `foreplay-player::society_runtime` hub (`E1`); `foreplay-persona::society_face_bridge` (`E2`). | **Shipping in Wave 4** |
| **NEXT_WAVE** | Wire `DirtyVenueCsr` in `world.rs`/`mind.rs` post-`#1184`; wire `foreplay-editor` live Society Studio + `foreplay-verifier` proptest fuzzer via `foreplay_player::foreplay_eris`; `world_pulse` cross-region trade wire. | Queued |
| **TRUE_LONG_POLE** | Real-time Ursula neural TTS audio streaming over `AcousticRing`; persistent distributed shard replication. | Out of scope |

## 2. Strictly Disjoint 8-Wide Parallel Ownership

1. **W4-G1:** `crates/foreplay-eris/src/society/living_adapter.rs`, `crates/foreplay-eris/src/living/market.rs`, `crates/foreplay-eris/tests/living_society_closed_loop.rs`
2. **W4-G2:** `crates/foreplay-eris/src/society/traffic.rs`, `crates/foreplay-eris/tests/traffic_multihop_dispatch.rs`
3. **W4-G3:** `crates/foreplay-eris/src/living/lod.rs`, `crates/foreplay-eris/src/living/resident.rs`, `crates/foreplay-eris/tests/lod_revisit_and_resident_cache.rs`
4. **W4-G4:** `crates/foreplay-eris/src/society/acoustic_gossip.rs`, `crates/foreplay-eris/src/living/rumor.rs`, `crates/foreplay-eris/tests/acoustic_rumor_contagion.rs`
5. **W4-G5:** `crates/foreplay-eris/src/living/street.rs`, `crates/foreplay-eris/tests/street_linear_physics.rs`
6. **W4-G6:** `crates/foreplay-eris/src/society/{time_crystal,timeline,causal_ledger}.rs`, `crates/foreplay-eris/tests/time_crystal_policy_oracle.rs`
7. **W4-E1:** `crates/foreplay-player/src/society_runtime.rs`, `crates/foreplay-player/tests/society_runtime_bridge.rs` (S0 wired `foreplay-player/src/lib.rs`)
8. **W4-E2:** `crates/foreplay-persona/src/society_face_bridge.rs`, `crates/foreplay-persona/tests/society_face_bridge.rs` (S0 wired `foreplay-persona/src/lib.rs`)

## 3. Premortem & Hard Tripwires

- **Struct size & checksum stability:** Preserve exact `size_of` assertions (`CohortQuarterSummary == 112 B`, `CausalDelta == 16 B`, `RumorSlot == 16 B`, `VenueRumorRing == 144 B`, `AcousticBroadcast == 120 B`, `CrowdAcousticProfile == 32 B`, `TimeCrystalQuarter == 80 B`, `LedgerEntry == 32 B`), `SocietyState::state_checksum`, and `#![forbid(unsafe_code)]` where enforced.
- **Zero overlap with Wave 3 (`#1247`) or open PRs (`#1232`, `#1235`, `#1184`):** No edits to `society/{mod,culture_field,cartridge,city_bridge,media,scorecard}.rs`, `src/bin/eris.rs`, `living/{city,danger,encounter,fold,law,lines,mind,mod,player,story,tell,world}.rs`, `foreplay-showcase`, or any `Cargo.toml`.
- **Zero local Mac lockf starvation:** Artisans run zero Cargo commands; verification runs via GitHub Actions 20-shard `pr-ci` cloud runners (plus fresh zero-history `GAP_AUDITOR` before push).
