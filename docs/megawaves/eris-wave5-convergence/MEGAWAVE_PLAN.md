# Megawave Plan — Eris Wave 5 Living-World Convergence

## Reality Anchor (`af23a5ef9`)
Merged foundations on `origin/master` (`af23a5ef9306bbfcf2a960553c8728d6839acbe2`):
- `foreplay-eris::living::batch` provides branchless `CitizenFeelSoa` and `DirtyVenueCsr`, while `World::meet_people` still scans place occupancy lists directly without dirty-venue CSR dispatch.
- `foreplay-eris::society` provides `SocietyState`, `TownMedia::barge_in_count`, `DualCultureField`, `AcousticRing`, `TimeCrystalTimeline`, and the v3.1 C-ABI cartridge (`cartridge.rs`), with duplicate inline `barge_in` predicates in `society/mod.rs` and `society/cartridge.rs` and no unified single-call `world_pulse` telemetry surface.
- `foreplay-eris::living::{circles, estate}` still contain quadratic scans (`founders` `mine.contains`, `new_leader` repeated member-pair sums, `worth_a_week` per-place town scans, `new_rent` per-place home occupancy & being scans, and `free_room` per-call `roofs()` rebuilds).
- `foreplay-showcase::play::society_live` implements `NetworkRoadGraph` and `IslandSocietyBridge` (traffic congestion feedback + `GameAudio::apply_society_acoustics`), but is not yet wired into `IslandGame` / `Alive` (`game.rs` / `weather_fx.rs`).
- `foreplay-editor::tabs::living_world_dock` provides epoch scrubbing and explainability over mock dock state, without a live `SocietyStudio` panel backed by `foreplay_player::society_runtime` / `foreplay_player::foreplay_eris`.
- `foreplay-verifier` lacks a dedicated `eris_society_verifier` property-testing and invariant gate over `foreplay_player::foreplay_eris`, `foreplay_player::society_runtime`, `foreplay-audio`, `foreplay-sim`, and `foreplay-persona`.

## Open-PR Collision Guard
| Open PR | Files Touched in Overlap Crates | Wave 5 Guard |
| :--- | :--- | :--- |
| `#1256` | `foreplay-editor/src/lib.rs`, `foreplay-editor/src/modals/export_modal.rs`, `foreplay-player/src/bin/rainline/environment.wgsl`, `foreplay-showcase/src/shaders/scene.wgsl`, `foreplay-verifier/src/wave2b_fuzzers.rs` | Do not edit `foreplay-editor/src/lib.rs`, `scene.wgsl`, `environment.wgsl`, or `wave2b_fuzzers.rs`. All `foreplay-showcase/src/play/*`, `foreplay-editor/src/tabs/*`, `foreplay-eris/*`, and `foreplay-verifier/src/{lib.rs,eris_society_verifier.rs}` paths are conflict-free. |
| `#1309` | `foreplay-audio/src/{effects,fernbank_soundscape,klank_canopy,lib,modal_graph,physical_metasound}.rs` | Do not edit `foreplay-audio`. |
| `#1343`, `#1329`, `#1317`, `#1298`, `#1241` | `foreplay-render`, `foreplay-abilities`, `foreplay-anatomy`, `foreplay-gnm`, `foreplay-bouquet`, `foreplay-causeway`, `foreplay-flora` | Zero overlap with Wave 5 crates. |

## Compressed Execution Slices (`NOW`)
| Slice | Owned Files | Deliverable & Verification Bar |
| :--- | :--- | :--- |
| `S0` Serial Spine | `foreplay-eris/src/lib.rs`, `foreplay-verifier/src/lib.rs`, `foreplay-editor/src/tabs/mod.rs`, Wave 5 plan & ledger docs | Reserve `world_pulse`, `eris_society_verifier`, and `society_studio` module seams with zero `Cargo.toml` edits and zero open-PR conflicts. |
| `S1` `fernbank` | `foreplay-showcase/src/play/{game.rs,weather_fx.rs,society_live.rs}` (and `voices.rs` if extended) | Wire live `IslandSocietyBridge` into `IslandGame` / `Alive::step` (`sync_traffic`, `step(DT)`, `push_acoustics(&mut audio)`), exposing deterministic snapshot telemetry & HUD/voice integration with zero per-tick audio heap churn. |
| `S2` `dirty-csr` | `foreplay-eris/src/living/{world.rs,mind.rs,batch.rs}` | Wire `DirtyVenueCsr` into `World` arrival/meeting paths with bit-exact cooldown semantics (`6 * HOUR`) and bounded per-venue pair dispatch. |
| `S3` `world-pulse` | `foreplay-eris/src/world_pulse.rs`, `foreplay-eris/src/society/{mod.rs,cartridge.rs}` | Add unified `world_pulse` cross-layer snapshot/summary primitive and deduplicate inline `barge_in` predicates onto `TownMedia::barge_in_count`. |
| `S4` `estate-circles` | `foreplay-eris/src/living/{circles.rs,estate.rs}` | Replace `O(N^2)` scans (`founders`, `new_leader`, `worth_a_week`, `new_rent`, `free_room`, `sell_a_house`) with cached linear / pre-indexed passes preserving deterministic outcomes. |
| `S5` `editor-studio` | `foreplay-editor/src/tabs/society_studio.rs` | Build live `SocietyStudio` egui dock powered by `foreplay_player::{foreplay_eris,society_runtime}` with deterministic scrubbing, incident injection, acoustic/culture telemetry, and headless egui render tests (no `foreplay-editor/src/lib.rs` edits). |
| `S6` `carbon-fuzzer` | `foreplay-verifier/src/eris_society_verifier.rs` | Add adversarial proptest & differential invariant verifier covering zero-sum ledgers, finite non-negative-zero acoustics, C-ABI bounds, CSR/estate determinism, and `WorldPulse` stability via `foreplay_player::foreplay_eris`. |

## Verification Gate
All compilation, unit tests, proptests, and lint checks run in cloud `pr-ci` on the Wave 5 convergence branch with zero `Cargo.toml` modifications.
