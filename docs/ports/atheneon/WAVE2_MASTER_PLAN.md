# GTA Atheneon (Classical-1950s Greek Island Open World) — Wave 2 Master Architecture & One-Shot Execution Plan

**Date:** 2026-12-16  
**Target Binary:** `crates/foreplay-player/src/bin/athenaion_open_world.rs` (`fp-engine` / Fernbank base)  
**License:** `MPL-2.0` (`#![forbid(unsafe_code)]`, zero GPL dependencies in runtime crates)

---

## 1. Executive Summary & One-Shot Strategy

Wave 1 (`athenaion_open_world`) established a compiling, verified `6 km × 6 km` (36 km²) Aegean island open world (`lots=476`, `streets=193`, `fountains=10`, `trees=9,950`, `cars=25`, `chunks=75`, `tris=3,620,236`, `.fpck-v2` seed `2.10 KiB`) with `raingame` `.glb` cars/avatar loading, 2-cascade CSM shadows, Rayleigh/Mie sky, Gerstner ocean, and AgX filmic grading.

To fulfill **every feature of `raingame`, `fernbank`, `athenaion-main`, and UE5 `CitySample`** in **one shot without stop-and-go reiteration**, Wave 2 uses four strict engineering invariants:

1. **Contract-First Disjoint Modules:** Every Wave 2 subsystem is built in its own strictly file-disjoint Rust module under `crates/foreplay-player/src/bin/athenaion_open_world/` with pure-`std` POD/data contracts (`types.rs` compatible), so 6 Neon Agents execute in parallel with zero merge conflicts.
2. **Real Asset Reuse + Procedural Fallback:** Every `.glb` from `raingame/public/` (`sedan.glb`, `coupe.glb`, `ost-assets/car.glb`, `bus.glb`, `guagua.glb`, `costa.glb`, `boats.glb`, `farol.glb`, `aplique.glb`, `opal.glb`, `hero/andreas.glb`, `residents/0..6`) and every `.fpa` from `port_mounts/fernbank/props/` (`andreas_graphene.fpa`, `andreas_xirtus.fpa`, `athletic_man_rigged.fpa`, `casual_woman_rigged.fpa`, `traditional_robed_rigged.fpa`, `city_dodge_challenger.fpa`, `city_bmw1m.fpa`, `coastal_yacht.fpa`) + `suprasurfer` foliage is normalized into `DynamicMeshData` (`<= 30,000` tris/mesh) with automatic procedural fallback.
3. **Reference-Art Look-Dev (`athenaion-main/refs/ref1..9.png`):** Analytical world-space PBR (`world.wgsl`) + AgX post (`grade.wgsl`) are upgraded with wet-surface specular/puddle planar-SSR reflections, volumetric-style god-rays & storm clouds, weathered 1950s Greek stucco/shutters/signage, SDF fallen marble statues, ruined Doric porticos, aqueducts, and 57 cliff/aqueduct waterfalls.
4. **Automated Verification Gate:** Every module ships deterministic unit tests, wired into `athenaion_open_world --verify` and `--capture` (1080p & 4K headless Metal GPU frames).

---

## 2. Source-to-Target Feature Matrix (Zero Feature Left Behind)

| Source Project | Source Features / Modules | Wave 2 Rust Target Module | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **`fernbank` + `raingame`** (`fernbank_vehicles.rs`, `destruction_cloth_crush.rs`, `crush.js`, `bumpers.js`, `fracture.js`, `mobility.js`) | 8-zone elasto-plastic hull crush, 10-part detachment (`Hood`, `Trunk`, `Bumpers`, `Doors`, `Wheels`), hanging/scraping bumpers, 4-wheel terrain/bump suspension, radiator smoke/fire, `F` cooperative car handoff, `B` repair | `demolition.rs` | `VehicleCrushRig`, `WheelTerrainSuspension`, `VehicleHandoff`, momentum-conserving car-car & car-building impacts |
| **`raingame` + `athenaion-main` + `fernbank`** (`pavement.js`, `wet.js`, `waterfield.js`, `fernbank_waterfall.rs`, `weather_surface.rs`) | Dynamic weather cycle (`N`), street-crown & gutter runoff + cloggable storm grates, 4-wheel NASA Horne hydroplaning, wet-asphalt/puddle reflections, rain streaks/splashes, 57 waterfalls + mist | `weather_water.rs` | `WeatherController`, `StormDrainageField`, `WaterfallCascadeSystem`, precipitation particles |
| **`foreplay-physics` + `raingame` + `city-sample`** (`destruction_cloth_crush.rs`, `game-props.js`) | Interactive destructible street props (amphorae, taverna tables/chairs, olive crates, awnings, streetlamps `farol.glb`, bollards), Chaos strain-bond debris scatter, pedestrian flinch/knockback | `reactive_props.rs` | `ReactivePropWorld`, `ChaosPropSolver`, `PedestrianReaction` |
| **`raingame`** (`rivals.js`, `volley.js`, `casebook.js`, `lens.js`, `rooftops.js`, `shops.js`, `halls.js`, `story.js`) | Sidearm (`V`), aim/fire/reload (`R`), melee (`Q`/`O`/`X`), patrolling/rooftop rivals, 5 enterable 1950s Greek venues, exterior stairs & 5 rooftop radio relays (`E`), field camera (`I`/`U`) & casebook (`K`), wanted/alert arc | `gameplay_gta.rs` | `CombatAndRivals`, `EnterableVenuesAndRelays`, `FieldCameraAndCasebook` |
| **`athenaion-main`** (`refs/ref1..9.png`, `sculpt/`, `ruins/`, `aqueducts/`, `flora/`, `world.wgsl`, `grade.wgsl`) | Fallen colossal marble head, ruined portico, stone aqueducts & bridges, dense olive/cypress/pine + grass/ivy, wet-surface PBR reflections, storm sky & lightning, 1950s Greek shutters/balconies/signage | `lookdev_nature.rs` + `world.wgsl` + `grade.wgsl` | Procedural landmarks, nature scatter, wet SSR/planar reflection approximation, storm lighting |
| **`CitySample` + `fernbank`** (`MassTraffic`, `ZoneGraph`, `MassCrowd`, `fernbank_hud.rs`, `raingame/residents/`, `fernbank/props/*.fpa`) | Signalized intersections, crosswalk yielding, multi-lane braking, diverse `.glb`/`.fpa` character & vehicle roster, speedometer/damage silhouette/minimap/atlas (`M`/`Tab`)/viewfinder HUD | `traffic_hud.rs` | `ZoneGraphTraffic`, `DiverseAssetRoster`, `DiegeticHudState` |

---

## 3. Asset Integration Map

- **Vehicles (`raingame/public/` + `fernbank/props/`):**
  - `sedan.glb`, `coupe.glb`, `ost-assets/car.glb`, `bus.glb` (1950s split-window microbus), `guagua.glb` (island bus), `costa.glb` (coastal utility), `boats.glb`, `coastal_yacht.fpa`
  - Optional modern/classic bonus variants from `fernbank/props/`: `city_dodge_challenger.fpa`, `city_bmw1m.fpa`, `city_future_motorbike.fpa`
- **Characters (`raingame/public/` + `fernbank/props/` + `suprasurfer`):**
  - Hero: `raingame/public/hero/andreas.glb` & `fernbank/props/andreas_graphene.fpa` / `andreas_xirtus.fpa`
  - Residents & Rivals: `raingame/public/residents/0..6` (7 distinct archetypes), `fernbank/props/{athletic_man_rigged,casual_woman_rigged,traditional_robed_rigged,hawaiian_shirt_man_rig,retro_runner_rigged}.fpa`, `suprasurfer/assets/fleet/crew-jett.glb`
- **Props & Nature (`raingame/public/` + `suprasurfer`):**
  - Streetlamps/fixtures: `farol.glb`, `aplique.glb`, `opal.glb`
  - Foliage: `island_tree_01.glb`, `island_tree_02.glb`, `shrub_sorrel_01.glb` + procedural cypress/olive/pine/ivy/wildflowers

---

## 4. Wave 2 Neon Agent Fan-Out & Integration Sequence

1. **Parallel Fan-Out (6 Neon Agents, Strictly Disjoint Files):**
   - **Agent 1 (`demolition.rs`):** Vehicle 8-zone crush, 10-part detachment, 4-wheel terrain/bump suspension, hydroplaning traction, `F`/`E` handoff, `B` repair.
   - **Agent 2 (`weather_water.rs`):** Weather state machine, `StormDrainageField`, rain/splash particles, 57 waterfalls & mist.
   - **Agent 3 (`reactive_props.rs`):** 500+ destructible/knockable street props, Chaos debris scatter, pedestrian/rival flinch & knockback.
   - **Agent 4 (`gameplay_gta.rs`):** Combat (`V`/`R`/`Q`/`O`/`X`), rivals, 5 enterable venues, exterior stairs & 5 rooftop relays (`E`), field camera (`I`/`U`) & casebook (`K`).
   - **Agent 5 (`lookdev_nature.rs`, `world.wgsl`, `grade.wgsl`):** Reference-art look-dev, wet PBR reflections, storm sky/fog, fallen marble head, ruined portico, aqueducts, dense flora, 1950s Greek shutters/signage.
   - **Agent 6 (`traffic_hud.rs`):** CitySample ZoneGraph traffic signals/crosswalks, full `.glb`/`.fpa` roster loader, diegetic HUD/minimap/atlas/viewfinder state.
2. **Coordinator Integration Pass:**
   - Wire all 6 modules into `athenaion_open_world.rs` and `renderer.rs` (particle/HUD/dynamic-debris draws, weather uniforms, audio triggers).
   - Run `cargo test -p foreplay-player --bin athenaion_open_world`, `cargo run -p foreplay-player --bin athenaion_open_world -- --verify`, and `cargo run -p foreplay-player --bin athenaion_open_world -- --capture /tmp/atheneon_wave2` (plus clippy `-D warnings`).
