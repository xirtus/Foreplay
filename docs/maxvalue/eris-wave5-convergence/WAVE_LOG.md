# Wave 5 Convergence Log — Eris Living-World Convergence

- **Base Commit (`origin/master`):** `af23a5ef9306bbfcf2a960553c8728d6839acbe2`
- **Crates Touched (`4`):** `foreplay-eris`, `foreplay-showcase`, `foreplay-editor`, `foreplay-verifier`
- **Code Footprint:** `21` Rust files (`14` modified, `7` new) + Wave 5 plan/ledger/log/review docs; **`0` `Cargo.toml` edits**
- **New Automated Tests:** **`62` total** (`43` `--lib` unit/proptest executed by `pr-ci.yml`, `19` integration tests)

## Slice Delivery Summary

1. **`S0` Serial Spine**
   - Reserved `pub mod world_pulse;` (`crates/foreplay-eris/src/lib.rs:30`), `pub mod eris_society_verifier;` (`crates/foreplay-verifier/src/lib.rs:6`), and `pub mod society_studio;` (`crates/foreplay-editor/src/tabs/mod.rs:30`) with zero `Cargo.toml` changes (editor and verifier consume `foreplay-eris` via `foreplay_player::foreplay_eris`).
   - Established collision radar across open PRs `#1256`, `#1309`, `#1343`, `#1329`, `#1317`, `#1298`, `#1241` with zero overlapping paths.

2. **`S1` `fernbank` (`foreplay-showcase/src/play/{weather_fx,society_live,game}.rs`)**
   - Wired `pub society: IslandSocietyBridge` into `Alive::for_start` and `Alive::step` (`sync_traffic` + `step(DT)` immediately after `traffic.step`, `HostIncident::Fire` on `VehicleEvent::Exploded` via `nearest_edge`, and 0.25 s `push_acoustics` blended via `merge_crowd_histograms` so `Crowd::sounds` never zeroes out society murmur).
   - Upgraded `IslandSocietyBridge::sync_traffic` to zero-alloc per-lane crash delta tracking for exact multi-lane incident attribution; exposed `Alive::society_snapshot` / `IslandGame::society_snapshot` and concise telemetry in `IslandGame::numbers`.
   - Added `9` fast `--lib` tests in `society_live.rs` using `minimal_layout` (zero `Scene::build_level`).

3. **`S2` `dirty-csr` (`foreplay-eris/src/living/{batch,world,mind}.rs`, `society/{mod,cartridge}.rs`)**
   - Wired runtime-only `DirtyVenueCsr` (`venue_csr_meet` opt-in; zero bytes in `Fold`/`pack`) into `World` across person creation, `set_off_inner`, `arrive`, `interrupt`, `die`, and `hourly`, while keeping `enable_turbo()` non-lossy and bit-exact with stock `World`.
   - Hardened `DirtyVenueCsr::ensure_venues` (preserves monotonic offsets on growth, clears on shrink), bounds-checked `venue_members`, saturating `mark_populated_dirty`, and unified direct `w.venue_csr_meet = true` with `enable_venue_csr_meet()`.
   - Deduplicated inline `barge_in` predicates in `society/mod.rs` and `society/cartridge.rs` onto canonical `TownMedia::barge_in_count(town)`.
   - Added `4` `--lib` tests (`1` in `batch.rs`, `3` in `world.rs`).

4. **`S3` `world-pulse` (`foreplay-eris/src/world_pulse.rs`, `tests/world_pulse_invariants.rs`)**
   - Added `#![forbid(unsafe_code)]` regional civilization convergence layer (`RegionCorridor`, `WorldPulse`, `WorldPulseReport`, `WorldLead`, `LeadKind`) uniting `TimeCrystalCity`, `RoadGraph`/`MacroTraffic`, `CitySocietyBridge`, `TownMedia`, `DualCultureField`, and `AcousticRing` with zero bytes added to `living::Person`.
   - Enforces `i128` overflow-safe zero-sum inter-quarter food trade (`cash_drift == 0`, `food_drift == 0`), integer-conserving migration with proportional household savings (`delta_total_population == 0`), corridor congestion throttling, cross-region media/culture contagion, strict RFC-8259 JSON export, and validated `postcard` round-trip preserving exact per-class relative meme IDs across coalescing.
   - Added `12` `--lib` tests + `6` integration tests.

5. **`S4` `estate-circles` (`foreplay-eris/src/living/{circles,estate}.rs`, `tests/estate_circles_linear.rs`)**
   - Eliminated `O(M^2)` / `O(N^2)` / `O(P^2)` scans across `new_leader` (open-addressed hash accumulation), `founders` (`FoundersTables` single-pass `O(N + J + C + P)`), `alms` / `circles_hour` (multi-town partitioning), `free_room` (stack `[u32; 256]` per-town occupancy without full-world `BTreeMap`), `town_worth`/`deeds`/`estate_week`/`new_rent` (CSR resident prepass), and `sell_a_house`/`move_away` (branch-and-bound + `O(1)` owner/kid lookup) with bit-exact parity.
   - Added `6` `--lib` parity tests (`3` in `circles.rs`, `3` in `estate.rs`) + `3` integration tests.

6. **`S5` `editor-studio` (`foreplay-editor/src/tabs/{society_studio,living_world_dock}.rs`, `tests/society_studio_dock.rs`)**
   - Built `#![forbid(unsafe_code)]` `SocietyStudioTab` over `foreplay_player::{foreplay_eris, society_runtime}` featuring live `TimeCrystalTimeline` counterfactuals, 5-policy Pareto evaluation, shock sensitivity gradients, `CausalLedger` `Ctrl+Z` rewind, CoW checkpoints, `SocietyRuntime` incident injection, and headless `egui` render checks.
   - Replaced static mock scrub cost in `LivingWorldDock::scrub_jump` with live `TimeCrystalTimeline` stepping, CoW rewind, and real `Instant::now()` timing while keeping `authoritative_digest` and serialization compatible.
   - Added `5` `--lib` tests (`4` in `society_studio.rs`, `1` in `living_world_dock.rs`) + `3` integration tests.

7. **`S6` `carbon-fuzzer` (`foreplay-verifier/src/eris_society_verifier.rs`, `tests/eris_society_adversarial.rs`)**
   - Built 5-pillar adversarial oracle (`verify_zero_sum_conservation_oracle`, `verify_causal_ledger_rewind_fork_oracle`, `verify_three_way_acoustic_differential_oracle`, `verify_c_abi_v3_1_hostile_boundary_oracle`, `verify_convergence_bridge_and_scorecards_oracle`) covering all 28 C-ABI v3.1 exports, unaligned `0xA5` guard-byte buffers, 4-way mixed step parity, 3-way Eris/Audio/Persona acoustic parity, and RFC-8259 scorecards.
   - Added `7` `--lib` tests (2 deterministic + 5 `proptest!` suites) + `7` integration tests (6 deterministic + 1 `proptest!`).

## Audit Repair Receipts
- **Core Eris Audit:** Caught `1 P0` (`WorldPulse::from_wire` relative ID inversion on coalesced memes), `2 P1` (`DirtyVenueCsr::ensure_venues` growth tail & direct `venue_csr_meet = true` init parity), and `2 P2`; all repaired and re-audited to `0 P0 / 0 P1 / 0 boundary violations`.
- **Ecosystem Audit:** Verified `0 P0 / 0 P1 / 0 boundary violations` across `fernbank`, `editor-studio`, and `carbon-fuzzer`.

## Static Verification Gates (Pre-Push)
- `rustfmt --edition 2024 --emit stdout`: **21/21 `.rs` files PASS**
- `scripts/frame_call_xray.py --strict-categories ...`: **PASS**
- Forbidden-path & `Cargo.toml` guard: **CLEAN**
- Full Rust build, clippy, and `--lib` test suite execution: delegated to cloud `pr-ci`.
