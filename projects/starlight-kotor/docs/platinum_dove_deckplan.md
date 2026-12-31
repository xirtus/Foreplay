# The Platinum Dove — Ebon-Hawk-Faithful Deckplan & Procedural Architecture

**Authoritative Builder:** `projects/starlight-kotor/src/platinum_dove_interior.rs`  
**Scene Export:** `projects/starlight-kotor/scenes/platinum_dove.fscn` (via `scenes::build_platinum_dove()`)  
**Procedural Geometry Engine:** `foreplay-polyamour` (`PolyMesh`, `HalfEdgeMesh`, `PolyModifier::{Array, Mirror}`, `inset_faces`, `extrude_faces`, `bevel_edges`, `SopDag` + `SopCache` + `GeoDetail`)  
**Coordinate System:** Right-handed Y-up (`1 unit = 1 meter`) — `-Z` = North (Bow), `+Z` = South (Stern), `-X` = West (Port), `+X` = East (Starboard), `+Y` = Up.

---

## 1. Top-Down Floorplan & Vertical Deck Profile

```text
                                 NORTH / BOW (-Z)
                            [=== cockpit_bridge ===]
                             z = -25.5 .. -15.5 (y=0.0)
                             Panoramic Curved Canopy
                                       │
                           [ bow_security_corridor ]
                             z = -15.5 .. -7.5 (y=0.0)
                             Echo-OS Console & Locker
         ┌─────────────────────────────┼─────────────────────────────┐
         │                             │                             │
 [  medical_bay  ]             ┌───────┴───────┐        [ starboard_lounge_workbench ]
   x=-15.5..-5.5              /    main_hold    \         x=5.5..19.5, z=-15.0..-6.0
   z=-15.0..-6.0             │  Octagonal Deck   │        5-Slot Workbench, Sparring Mat,
   Pitch-Tonic Tank          │  Sunken Pit -0.35 │        Echo-OS Holo, Holding Alcove
         │                   │  3D Vibe-Map Core │                       │
   [ port_corridor ] ────────┤  Curved Benches   ├──────── [ starboard_corridor ]
   x=-11.5..-7.5             │  (0, 0, 0)        │          x=7.5..11.5
   z=-6.0..+10.2              \                 /           z=-6.0..+10.2
     │          \              └───────┬───────┘              /         │
[ port_dormitory ] \                   │                   /     [  cargo_hold  ]
  x=-20.5..-11.5    \       [ boarding_airlock ]          /        x=11.5..20.5
  z=-6.0..+9.0       └─────► x=-4.5..4.5, z=7.5..15.5 ◄──┘        z=-6.0..+11.0
  4 Curved Bunks +           ┌───────────────────┐                 Bramble Hammock & Drums,
  Wardrobe Mirror            │ Center Shaft:     │                 Chime-01 Fabricator Gallery,
           ◄── Port Ramp ────┤ roof_turret_pods  │                 Secret smuggler_compartment
         x=-9.5..-4.5        │ (y = +4.2 m UP!)  │
         y=-1.10..0.0        └─────────┬─────────┘
         (Planet Exit)                 │
                         [  engine_hyperdrive_room  ]
                           x=-6.5..6.5, z=15.5..24.5
                           Twin Platinum Vibe-Core Turbines
                           & Aegis-11 Ventral Drop-Bay Hatch
                                 SOUTH / STERN (+Z)
```

### Vertical Deck Elevations
| Deck Feature | Elevation `y` | Room | Walkmesh Surface |
|---|---|---|---|
| **Dorsal/Ventral Gunnery Pod** | `+4.20 m` | `roof_turret_pods` | `Metal` |
| **Main Deck (Corridors, Wings, Cockpit, Engine)** | `0.00 m` | All 11 main-deck rooms | `Metal` / `Carpet` / `NeonGlass` / `Wood` |
| **Sunken Central Vibe-Map Pit** | `-0.35 m` (stepped slopes from `0.00 m` across `r = 4.6..3.4 m`) | `main_hold` | `Carpet` (cardinal ramps & pit) / `Wood` (bench rim) |
| **Port Boarding Ramp** | `0.00 m` → `-1.10 m` (sloping westward `x = -4.5 .. -9.5 m`) | `boarding_airlock` | `Metal` |

---

## 2. Exact 12-Room Coordinates, Footprints & Sightlines

| # | `room_id` | Center `(x, y, z)` | `bounds_half_extents` | Walkmesh XZ Footprint | `.vis` Neighbors |
|---|---|---|---|---|---|
| 1 | `main_hold` | `(0.0, 0.0, 0.0)` | `[7.5, 4.2, 7.5]` | Regular octagon, apothem `7.5 m` (rim `4.6 m`, pit `3.4 m`) | `bow_security_corridor`, `boarding_airlock`, `port_corridor`, `starboard_corridor` |
| 2 | `bow_security_corridor` | `(0.0, 0.0, -11.5)` | `[3.1, 3.4, 4.0]` | `x ∈ [-3.1, 3.1], z ∈ [-15.5, -7.5]` | `main_hold`, `cockpit_bridge` |
| 3 | `cockpit_bridge` | `(0.0, 0.0, -20.5)` | `[5.4, 3.4, 5.0]` | Aft `[-5.4, 5.4] × [-20.5, -15.5]` + tapered bow to `[-3.2, 3.2]` at `z = -25.5` | `bow_security_corridor` |
| 4 | `boarding_airlock` | `(-1.5, 0.0, 11.5)` | `[8.0, 4.0, 4.0]` | Ring `[-4.5, 4.5] × [7.5, 15.5]` minus shaft `[-1.5, 1.5] × [10.0, 13.0]` + Port Ramp `[-9.5, -4.5] × [10.5, 14.5]` | `main_hold`, `port_corridor`, `starboard_corridor`, `engine_hyperdrive_room`, `roof_turret_pods` |
| 5 | `roof_turret_pods` | `(0.0, 4.2, 11.5)` | `[2.4, 2.5, 2.4]` | Upper gunnery well `x ∈ [-1.5, 1.5], z ∈ [10.0, 13.0]` at `y = +4.2 m` | `boarding_airlock` |
| 6 | `engine_hyperdrive_room` | `(0.0, 0.0, 20.0)` | `[6.5, 4.4, 4.5]` | `x ∈ [-6.5, 6.5], z ∈ [15.5, 24.5]` | `boarding_airlock` |
| 7 | `port_corridor` | `(-9.5, 0.0, 2.0)` | `[5.0, 3.4, 8.2]` | Spine `[-11.5, -7.5] × [-6.0, 7.5]` + aft dogleg `[-11.5, -4.5] × [7.5, 10.2]` | `main_hold`, `boarding_airlock`, `medical_bay`, `port_dormitory` |
| 8 | `medical_bay` | `(-10.5, 0.0, -10.5)` | `[5.0, 3.4, 4.5]` | `x ∈ [-15.5, -5.5], z ∈ [-15.0, -6.0]` | `port_corridor` |
| 9 | `port_dormitory` | `(-16.0, 0.0, 1.5)` | `[4.5, 3.4, 7.5]` | `x ∈ [-20.5, -11.5], z ∈ [-6.0, 9.0]` | `port_corridor` |
| 10 | `starboard_corridor` | `(9.5, 0.0, 2.0)` | `[5.0, 3.4, 8.2]` | Spine `[7.5, 11.5] × [-6.0, 7.5]` + aft dogleg `[4.5, 11.5] × [7.5, 10.2]` | `main_hold`, `boarding_airlock`, `starboard_lounge_workbench`, `cargo_hold` |
| 11 | `starboard_lounge_workbench` | `(12.5, 0.0, -10.5)` | `[7.0, 3.6, 4.5]` | `x ∈ [5.5, 19.5], z ∈ [-15.0, -6.0]` (`Carpet` sparring mat on `[7.5, 12.5] × [-13.0, -8.0]`) | `starboard_corridor` |
| 12 | `cargo_hold` | `(16.0, 0.0, 2.5)` | `[4.5, 3.8, 8.5]` | `x ∈ [11.5, 20.5], z ∈ [-6.0, 11.0]` (`Wood` hammock alcove on `[14.5, 20.5] × [4.0, 11.0]`) | `starboard_corridor` |

### Key Sightlines & Portal Culling (`.vis` BFS)
- **Central Axis Sightline (Stern → Bow):** Stepping off the Port Boarding Ramp into `boarding_airlock` frames the central Turret Ladder Shaft ahead, the stern twin Hyperdrive glow behind (`+Z`), and the octagonal `main_hold` opening north (`-Z`) straight down `bow_security_corridor` to the sunlit/starlit panoramic `cockpit_bridge` canopy.
- **Ring Corridor Circulation:** Both `port_corridor` and `starboard_corridor` form true Ebon-Hawk semi-circular loops linking `main_hold` ↔ wings (`medical_bay` / `port_dormitory` on Port; `starboard_lounge_workbench` / `cargo_hold` on Starboard) ↔ `boarding_airlock`, so the player never hits a dead-end bottleneck when circling the ship between companions.
- **BFS Visibility Hops:**
  - From `main_hold`: 1 hop = **5/12** rooms (`main_hold` + 4 cardinal portals); 2 hops = **12/12** rooms.
  - From `cockpit_bridge`: 1 hop = **2/12** rooms (`cockpit_bridge`, `bow_security_corridor`); 4 hops = **12/12** rooms.
- **Portal Seam Continuity:** All 12 connected main-deck doorways share flush walkmesh seams (`|Δy| < 0.05 m`, zero XZ overlap across all 12 rooms, verified by automated unit test).

---

## 3. Ebon Hawk (KOTOR I & II) → The Platinum Dove Parity Table

| Ebon Hawk Compartment (KOTOR I & II) | Platinum Dove Room (`room_id`) | The Vibe / Star Light Adaptation & Interactive Stations |
|---|---|---|
| Central Main Hold & Galaxy Map Pit | `main_hold` | Octagonal sunken center (`y = -0.35 m`), glowing **3D Vibe-Map pedestal** (`placeable_vibe_galaxy_map`), 4 curved rehearsal benches, Echo Deck table (`placeable_echo_deck_table`), Star Light captain anchor |
| Forward Security / Communications Hall | `bow_security_corridor` | **Echo-OS / Synergy holo-console** (`term_echo_os_console`, `npc_echo_os_holo`) & locked **Security Locker** (`loot_bow_security_locker`, DC 12) |
| Forward Cockpit | `cockpit_bridge` | Panoramic curved wraparound canopy, Pilot & Co-Pilot command seats, nav console (`placeable_cockpit_nav_console`), Rio / Quest Cosmonaut pilot |
| Entry Airlock, Port Boarding Ramp & T3 Alcove | `boarding_airlock` | Sloped **Port Boarding Ramp** (`trans_dove_boarding_ramp` planet exit + `wp_dove_boarding_ramp` spawn), **Chime-01 / Mutan charging bay** (`bot_chime01_charging_bay`), central **Turret Ladder Shaft** (`trig_turret_ladder_shaft`) |
| Dorsal / Ventral Gunner Turret | `roof_turret_pods` | Elevated upper gunnery pod (`y = +4.2 m`) reached via ladder shaft during orbital ambushes (`trig_roof_turret_pod`) |
| Aft Engineering & Hyperdrive Core | `engine_hyperdrive_room` | Twin glowing **Platinum Vibe-Core Hyperdrive Turbines**, diagnostic console (`term_engine_diagnostics`), **Aegis-11 / Pegas ventral drop-bay hatch** (`npc_aegis11_mech`, `placeable_ventral_drop_hatch`) |
| Port Semi-Circular Corridor | `port_corridor` | Chamfered octagonal bulkhead ribs connecting `main_hold`, `medical_bay`, `port_dormitory`, and `boarding_airlock` |
| Port Medical Bay | `medical_bay` | **Pitch-Tonic / Kolto recovery tank** (`placeable_pitch_tonic_tank`), med-bed (`placeable_med_bed`), quiet companion conversation corner (`wp_medbay_quiet_corner`) |
| Port Crew Dormitory | `port_dormitory` | 4 curved-hull bunk alcoves (Star Light, Cassidy, Nadia, Tessa), **Wardrobe Mirror** (`placeable_wardrobe_mirror`), tour-case footlocker |
| Starboard Semi-Circular Corridor | `starboard_corridor` | Exact mirrored chamfered bulkhead ribs linking `main_hold`, `starboard_lounge_workbench`, `cargo_hold`, and `boarding_airlock` |
| Starboard Lounge, Workbench & Holding Cell | `starboard_lounge_workbench` | **5-Slot Amp & Star-Blade Workbench** (`wb_amp_star_blade`), Vibe-training sparring mat (`placeable_vibe_sparring_mat`), Echo-OS holo-projector, locked holding alcove (`door_holding_alcove`, DC 14) with STATIC-9 |
| Starboard Cargo Hold & Secret Smuggler Compartment | `cargo_hold` | **Bramble's Sasquatch hammock & signal drums** (`npc_bramble_hammock`, `placeable_bramble_signal_drums`), **Chime-01's Fabricator diorama gallery** (`placeable_chime_fabricator_gallery`), **secret smuggler floor hatch** (`smuggler_compartment`, locked DC 16), SopDag cargo crates |

---

## 4. `foreplay-polyamour` Procedural Mesh Telemetry (Measured)

All 10 architectural & hero-prop sub-assemblies are procedurally constructed via `foreplay-polyamour` (`PolyMesh`, `HalfEdgeMesh`, swept closed profiles, annular octagonal extrusions, `inset_faces`, `extrude_faces`, `bevel_edges`, `PolyModifier::Array`, `PolyModifier::Mirror`, and a live 6-node `SopDag` + `SopCache` cargo crate graph) and verified to be **100% 2-manifold and watertight (`0` boundary edges)**:

| Procedural Sub-Assembly | Primary Room | Vertices | Faces | Triangles | Manifold | Boundary Edges |
|---|---|---:|---:|---:|:---:|---:|
| `main_hold_octagonal_pit` | `main_hold` | 408 | 378 | 780 | Yes | 0 |
| `vibe_map_pedestal` | `main_hold` | 674 | 706 | 1,340 | Yes | 0 |
| `corridor_bulkhead_ribs` | `bow_security_corridor` | 496 | 456 | 912 | Yes | 0 |
| `cockpit_canopy_frame` | `cockpit_bridge` | 641 | 584 | 1,218 | Yes | 0 |
| `boarding_ramp_and_turret_shaft` | `boarding_airlock` | 576 | 474 | 1,084 | Yes | 0 |
| `roof_turret_pod_assembly` | `roof_turret_pods` | 470 | 430 | 900 | Yes | 0 |
| `hyperdrive_turbines_and_drop_bay` | `engine_hyperdrive_room` | 1,168 | 1,132 | 2,320 | Yes | 0 |
| `starboard_workbench_and_holding_alcove` | `starboard_lounge_workbench` | 196 | 144 | 356 | Yes | 0 |
| `medbay_kolto_tank_and_dorm_bunks` | `medical_bay` | 376 | 314 | 700 | Yes | 0 |
| `cargo_hold_diorama_and_smuggler_hatch` *(incl. 6-node `SopDag`)* | `cargo_hold` | 396 | 338 | 752 | Yes | 0 |
| **Combined Ship Interior Shell** | **All 12 rooms** | **5,401** | **4,956** | **10,362** | **Yes** | **0** |

- **Combined World AABB:** `[-19.8, -1.3, -25.2]` to `[+19.4, +6.8, +24.0]` meters (~`39.2 m` beam × `49.2 m` length × `8.1 m` height).
- **`.fscn` Package Output (`scenes/platinum_dove.fscn`):** `12` rooms, `42` interactive placements, `88` `WalkmeshTriangle`s, `84` `IrNode`s (including `PlatinumDovePolyamourShell` + 10 `MeshInstance3D` architectural part nodes), `28,378` bytes, 100% lossless `IrScene::from_fscn_str` round-trip.

---

## 5. Headless Verification Receipts

- **`RUSTFLAGS="-D warnings" cargo test --lib platinum_dove`** (inside `projects/starlight-kotor`): `8 passed; 0 failed` (12-room `.vis` BFS, walkmesh probes across all 12 rooms + sunken pit `-0.35 m` + sloped ramp + turret deck `+4.2 m`, 12 portal-seam continuity checks, all interactive stations & `smuggler_compartment`, `HalfEdgeMesh` manifoldness & `0` boundary edges across all 10 Polyamour parts + combined shell, `.fscn` lossless round-trip).
- **`cargo run --example build_scenes`** (inside `projects/starlight-kotor`): all 4 vertical-slice `.fscn` scenes validated and exported cleanly (`platinum_dove.fscn` = `28,378` bytes).
- **`cargo run --locked -p foreplay-player -- --run-fscn-headless projects/starlight-kotor/scenes/platinum_dove.fscn 240`** (from repo root):
  ```text
  Foreplay 120Hz Hydrated Session [platinum_dove]: ticks=240, subsystems=["KiteDroneController", "CelestialClock", "SkyAtmosphereConfig", "WorldDirector", "AbilitySystemComponent", "DuelState", "CameraRig"], camera_pos=[0.0, 2.3926814, 7.490366], water_height=None, sky_daylight=Some(0.0), state_hash=0x0d5100ba76217529
  ```

