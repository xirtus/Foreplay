# Exhaustive REA Audit Across All 16 Mounted Unreal Archives (`port_mounts/port-archives/`)

**Date:** 2026-12-16  
**Scope:** Exhaustive audit of all 16 mounted Unreal Engine archives in `port_mounts/port-archives/`, their REA metadata (`behavior.json.gz`, `depth.json.gz`, `properties/`, `reference/index.sqlite`, `surface.jsonl.gz`), exact Rust crate/module mappings in `crates/`, and closure of remaining living-ecosystem micro-features in `crates/foreplay-core/src/rea_living_ecosystems.rs`.

---

## 1. Archive Metadata & Coverage Table (All 16 Mounted Archives)

| # | Mounted Archive | `behavior.json.gz` Entries | `depth.json.gz` Graphs / Packages | `reference/index.sqlite` (`files` / `objects` / `edges` / `types`) | `surface.jsonl.gz` Lines | Primary Rust Crate & Module Mapping | Audit Status |
|---|---|---|---|---|---|---|---|
| 1 | `athena` | 38 (`Source/AthenaAI/*`) | 2 / 2 | 42 / 2 / 0 / 98 | 0 | `foreplay-ai::athena_ecs`, `foreplay-ai::utility` | **Ported** (InfluenceMap2D, AthenaBatchPlanner, weather context) |
| 2 | `city-sample-5.9` | 640 (`Config/*`, `Build/*`) | 710 / 148,370 | 149,283 / 148,370 / 1,495,699 / 1,629,770 | 126,755 | `foreplay-core::gpu_traffic_tiers`, `foreplay-core::mass_city`, `foreplay-core::city_blocks`, `foreplay-core::city_lanes`, `foreplay-core::city_stream`, `foreplay-physics::vehicle_demolition` | **Ported** (3-tier traffic, Mass crowd, city blocks/facades, vehicle dynamics) |
| 3 | `crowdsim` | 43 (`Source/Pedestrian_System/*`: `CrowdSpawner`, `PedestrianDestroyer`, `NPCActionInterface`, `BTTask_*`) | 19 / 63 | 108 / 63 / 87 / 1,735 | 0 | `foreplay-ai::crowd` (ORCA/RVO2), **`foreplay-core::rea_living_ecosystems::CrowdDensityLodRing`** | **Closed** (RVO2 avoidance + concentric pedestrian LOD ring & phase density scaling) |
| 4 | `director` | 13 (`Source/WorldDirectorPRO/*`: `WorldDirectorNpcPRO`, `InterestingPlacePro`, `NpcDataProComponent`, `NpcPathPro`) | 16 / 52 | 67 / 52 / 120 / 1,669 | 0 | `foreplay-core::world_director`, `foreplay-ai::encounter_director`, **`foreplay-core::rea_living_ecosystems::DynamicEncounterDirector`** | **Closed** (4-tier WorldDirector + Calm/Build/Peak/Relax intensity curve) |
| 5 | `electric-dreams-env` | 49 (`Plugins/SP_Camera/*`, `Config/*`) | 166 / 23,388 | 23,461 / 23,388 / 63,051 / 230,342 | 6,010 | `foreplay-core::biome_patch`, `foreplay-core::pcg_biome_assemblies` | **Ported** (terrain-aware PCG plant communities, Nanite assembly kitbashing) |
| 6 | `flock` | 5 (`Source/AdvancedFlockSystem/*`: `FlockSystemActor`, `FlockMemberData`, `FlockMemberParameters`) | 4 / 39 | 46 / 39 / 42 / 948 | 0 | `foreplay-ai::flock`, **`foreplay-core::rea_living_ecosystems::SkyFlockSystem`** | **Closed** (3D Reynolds boids + coastal seagull/pelican thermal soaring & gunshot scatter) |
| 7 | `fluid-flux` | 0 | 117 / 863 | 863 / 863 / 3,558 / 30,569 | 654 | `foreplay-render::fluid_flux_gpu`, `foreplay-core::surface_water`, `foreplay-core::pcg_biome_assemblies` | **Ported** (2D Saint-Venant virtual-pipe GPU compute + analytic drainage) |
| 8 | `hyper-gamedev-suite` | 720 (+ 40+ domain JSON specs) | 1,396 / 13,656 | 14,583 / 13,656 / 46,621 / 242,240 | 3,133 | `foreplay-sim::*`, `foreplay-core::tag_mapper`, `foreplay-player::hyper*` | **Ported** (Track H parity + `foreplay-sim` headless substrate) |
| 9 | `lyra-starter-game` | 801 (`Build/*`, `Config/*`) | 364 / 8,690 | 9,831 / 8,690 / 36,027 / 126,798 | 2,316 | `foreplay-core::experience`, `foreplay-core::experience_switch`, `foreplay-abilities::*` | **Ported** (Experience bindings, GAS abilities, chooser) |
| 10 | `maut` | 7 (`Source/MAUT/*`: `MAUT_AttributeSet`, `MAUT_Character`) | 0 / 0 | 9 / 0 / 0 / 0 | 0 | `foreplay-abilities::*`, `foreplay-sim::modifiers`, `foreplay-sim::vitals` | **Ported** (Modular attribute sets & modifier stacking covered by `foreplay-abilities` + `foreplay-sim`) |
| 11 | `moores-rpg` | 5 (`Config/*`) | 481 / 7,574 | 7,581 / 7,574 / 19,280 / 137,592 | 4,627 | `foreplay-core::moore_magic`, `foreplay-rpg::moore_story` | **Ported** (Two-hand magic, learn-by-use progression, RPG quest/story) |
| 12 | `npc-eyes` | 7 (`Source/NPCEyesSightPRO/*`: `NPCEyesSightProComponent`, `FNPCEyesLightParameters`, `NPCEyesPointsPro`) | 8 / 37 | 46 / 37 / 69 / 939 | 0 | `foreplay-ai::eyes`, **`foreplay-core::rea_living_ecosystems::NpcEyeMicroGaze`** | **Closed** (Foveal/peripheral sight + corneal micro-saccade, blink envelope, lux pupil dilation, eye-lead) |
| 13 | `ocean-animals` | 0 (15+ marine species: Dolphin, MantaRay, Stingray, Beluga/Blue/Humpback/Sperm Whale, Sharks, Cuttlefish, GiantSquid, Manatee, Orca, Sunfish) | 33 / 457 | 457 / 457 / 1,034 / 7,661 | 0 | **`foreplay-core::rea_living_ecosystems::OceanAnimalSchool`** | **Closed** (Schooling fish boids, leaping coastal dolphins, gliding manta rays, `depth >= 0.6 m`) |
| 14 | `ocean-monster` | 0 (5 abyssal species: `AnglerFish`, `CarideanShrimp`, `MarlinSailfish`, `MorayEel`, `Stingray`) | 0 / 229 | 229 / 229 / 268 / 2,675 | 0 | **`foreplay-core::rea_living_ecosystems::OceanAnimalSchool`** | **Closed** (Deep-water Leviathan patrol curve, obstacle avoidance, GPU transform + `swim_tail_phase`) |
| 15 | `stamina` | 5 (`Source/AdvancedStaminaSystem/*`: `StaminaComponent` — `GetCurrentStamina`, `GetMaxStamina`, `IsSprinting`, `IsExhausted`) | 1 / 1 | 8 / 1 / 0 / 41 | 0 | `foreplay-sim::vitals`, `foreplay-physics::mover2`, **`foreplay-core::rea_living_ecosystems::StaminaModulator`** | **Closed** (120 Hz vitals + exhaustion hysteresis, heartbeat BPM/pulse, phase-coupled recovery) |
| 16 | `voyager-fps` | 20 (`Config/*`) | 822 / 7,941 | 8,020 / 7,941 / 27,540 / 192,938 | 3,186 | `foreplay-fps::voyager_port`, `foreplay-fps::unified_controller`, `foreplay-player::fernbank_zones` | **Ported** (120 Hz ballistics, optics, recoil, traversal, cover) |

---

## 2. Remaining Micro-Features Closed in `foreplay-core::rea_living_ecosystems`

Inspecting the 8 targeted living-world/behavior archives (`ocean-animals`, `ocean-monster`, `flock`, `npc-eyes`, `crowdsim`, `director`, `stamina`, `maut`) identified four concrete runtime micro-feature gaps that were not yet unified as a lightweight, GPU-transform-ready living-ecosystem substrate in `foreplay-core`:

1. **`OceanAnimalSchool` (`ocean-animals` + `ocean-monster`):**
   - Reynolds/Boid schooling fish (`OceanSpecies::SchoolingFish`), parabolic leaping coastal dolphins (`OceanSpecies::CoastalDolphin`), gliding manta rays (`OceanSpecies::MantaRay`), and deep-water Leviathan Lissajous patrol curves (`OceanSpecies::DeepLeviathan`).
   - Spherical reef/shoreline obstacle avoidance and strict submerged depth clamping (`depth >= 0.6 m` via `MIN_OCEAN_DEPTH_M`), emitting `OceanGpuTransform` (`position`, `rotation: Quat`, `scale`, `swim_tail_phase`, `submerged_depth_m`, `is_leaping`).
2. **`SkyFlockSystem` (`flock`):**
   - Coastal seagull (`BirdSpecies::CoastalSeagull`) and brown pelican (`BirdSpecies::BrownPelican`) boid flock orbiting bay/waterfall cliffs with thermal updraft soaring (reduced wing-flap cadence while soaring), cliff avoidance, and `apply_gunshot_impulse` radial/upward scatter.
3. **`NpcEyeMicroGaze` & `EyeLeadController` (`npc-eyes`):**
   - Physiological corneal/sclera micro-saccades (`saccade_offset_rad`), asymmetric blink envelope (`blink_closed_01` in `0.0..=1.0`), logarithmic ambient-lux pupil dilation (`pupil_dilation_01`), and `EyeLeadController` where eyes slew ahead of head rotation.
4. **`DynamicEncounterDirector` (`director` + `stamina` + `crowdsim`):**
   - Intensity-curve pacing (`DirectorPacingPhase`: `Calm -> Build -> Peak -> Relax`), `StaminaModulator` (exhaustion hysteresis, `heartbeat_bpm`, `heartbeat_pulse_01`, phase-scaled recovery), and `CrowdDensityLodRing` (`FullSkeletal`, `ThrottledAnim`, `ImpostorProxy`, `Culled` + phase density scaling).

---

## 3. Verification

Verified with:
```bash
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-core -- rea_living_ecosystems
```
Unit tests in `crates/foreplay-core/src/rea_living_ecosystems.rs`:
- `ocean_schooling_enforces_depth_clamp_and_obstacle_avoidance`
- `coastal_dolphin_leaps_and_reenters_submerged_depth`
- `gunshot_scatters_sky_flock_radially_and_accelerates_flapping`
- `npc_eye_micro_gaze_bounds_saccade_blink_pupil_and_eye_lead`
- `director_pacing_transitions_calm_build_peak_relax_calm`
- `stamina_exhaustion_heartbeat_and_crowd_lod_ring`
- `all_living_ecosystems_resist_nan_and_extreme_inputs`
