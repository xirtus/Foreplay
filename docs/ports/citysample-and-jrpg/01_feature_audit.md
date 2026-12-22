# CitySampleVehicles & JRPGTemplate — Stage A Feature & Architecture Audit

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Assets (Read-Only):**
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/CitySampleVehicles`
> - `/Users/xmacbookm5/Documents/Unreal Projects/JRPGTemplate`
> **Audit Policy:** Zero `.uasset` / `.umap` binary files copied into Foreplay. All runtime implementations strictly obey Foreplay's **`MPL-2.0`** runtime vs. **`GPL-3.0-only`** editor/tooling boundary (`AGENTS.md`).

---

## 1. Executive Summary & Disk Footprint Matrix

| Source Project / Pack | UE Version / Format | Total Files | Total Size (MB) | Tier-0 Logic, Config & Data (MB) | Tier-1 Heavy Media (MB) | Primary Genre / Subsystem Focus |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`CitySampleVehicles`** (`MyProject/Content/CitySampleVehicles`) | UE 5 (`uasset`/`umap`) | 1,405 | 7,575.75 | 2.86 (117 files, 0.04%) | 7,572.89 (1,288 files, 99.96%) | Mass-traffic & player-drivable vehicles: 14 archetypes (cars, vans, trucks, bus, trailer), Chaos torque/slip curves, Enhanced Input, instanced traffic custom data |
| **`JRPGTemplate`** | UE `4.27` (`JRPGTemplate.uproject`, Blueprint-only) | 390 | 108.69 | 34.64 (189 files, 31.87%) | 74.05 (201 files, 68.13%) | Turn-based / CTB JRPG framework: battle manager, party formation, targeting, actions, dynamic battle cameras, equipment, inventory, vendor, save slots |
| **Combined Total** | — | **1,795** | **7,684.44** | **37.50 (306 files, 0.49%)** | **7,646.94 (1,489 files, 99.51%)** | — |

---

## 2. Subsystem Audit: `CitySampleVehicles`

### 2.1 Asset Breakdown (1,405 files, 7,575.75 MB)
- **Tier-1 Media (excluded from Git):** `269` Textures (`5,620.64 MB`), `130` Static/Skeletal Meshes (`1,702.53 MB`), `869` Materials & Material Instances (`21.45 MB`), plus `20` LOD/other media assets (`228.19 MB`).
- **Tier-0 Logic, Physics & Input Reference:**
  - **Shared Vehicle Framework (`Blueprint/`, `Rig/`, `Physics/`, `Input/`, `Map/`):**
    - `Blueprint/BP_Vehicle.uasset`, `Blueprint/E_VehicleColor.uasset`
    - `Rig/SK_Vehicle.uasset`, `Rig/ABP_Vehicle.uasset`, `Rig/CR_Vehicle.uasset`
    - `Physics/PM_vehicle_body.uasset`, `Material/MF_UnpackTrafficVehicleInstanceCustomData.uasset` (GPU instanced traffic color/lights/state custom data)
    - `Input/Vehicle/`: `IM_VH_InputMapping`, `IA_VH_Throttle`, `IA_VH_Brake`, `IA_VH_Steering`, `IA_VH_Handbrake`, `SteeringInputCurve`
    - `Input/Generic/`: `IM_LC_InputMapping`, `IA_LC_Look`, `IA_LC_LookDelta`
    - `Map/CitySampleVehicles.umap`
  - **14 Vehicle Archetypes (`vehicle01_Van` .. `vehicle13_Car` + `vehicle08_Trailer`):**
    - Passenger cars: `vehicle02_Car`, `vehicle03_Car`, `vehicle05_Car`, `vehicle06_Car`, `vehicle07_Car`, `vehicle12_Car`, `vehicle13_Car`
    - Vans & Bus: `vehicle01_Van`, `vehicle09_Van`, `vehicle10_Bus`
    - Heavy Trucks & Articulated Trailer: `vehicle04_Truck`, `vehicle08_Truck`, `vehicle08_Trailer`, `vehicle11_Truck`
    - Per-archetype Chaos physics assets (`81` physics/curve files total):
      - `FC_torque_curve_*` (engine RPM -> normalized torque curve)
      - `CVW_Front_Wheel_*` / `CVW_Rear_Wheel_*` (Chaos Vehicle Wheel radius, suspension, steering, braking, and handbrake configs)
      - `SlipGraph_*` (lateral/longitudinal tire slip curve)
      - `PA_*` / `PS_*` (chassis PhysicsAsset & collision hulls)

### 2.2 Port Architecture Gaps Closed in Foreplay
1. **Multi-Gear Powertrain & Speed-Squared Downforce (`TransmissionGearbox`):**
   - Existing `foreplay-physics::vehicle::RaycastVehicle` used a flat `engine_force` scalar without gear ratios, RPM hysteresis, normalized torque curves, or aerodynamic downforce.
   - Upgrading `foreplay-physics::vehicle` with `TransmissionGearbox` adds multi-gear ratios, final drive, differential efficiency, automatic upshift/downshift RPM hysteresis (with shift cooldown to eliminate gear hunting), piecewise-linear normalized torque curve evaluation, aerodynamic drag, and $v^2$ downforce.
2. **Traffic Lane Following & Rear-End Avoidance (`TrafficVehicleFollower`):**
   - CitySample relies on MassEntity lane graphs with safe headway braking so dense traffic platoons stop cleanly behind queued vehicles.
   - Adding `TrafficVehicleFollower` with the **Intelligent Driver Model (IDM)** provides deterministic headway spacing, smooth braking, emergency standstill deceleration, and `VehicleInput` generation (throttle/brake/lane-steering) in pure `MPL-2.0` Rust.

---

## 3. Subsystem Audit: `JRPGTemplate`

### 3.1 Asset Breakdown (390 files, 108.69 MB)
- **Project Configuration (`JRPGTemplate.uproject`, `Config/`):**
  - UE `4.27`, Desktop hardware target, `RecastNavMesh` dynamic navmesh, `DefaultGravityZ = -980`, `MaxSubstepDeltaTime = 0.016667`, `MaxSubsteps = 6`.
  - `DefaultInput.ini` defines gamepad-first + keyboard bindings (`AcceptButton` Z/BottomFace, `CancelButton` X/RightFace, `SelectButton` C/LeftFace, `DiscardButton` V/TopFace, `ShoulderLeft`/`Right`, `TriggerLeft`/`Right`, `ToggleWorldInterface` P/Escape).
- **Gameplay Blueprints & ActorComponents (`Content/jRPGTemplate/Blueprints/`):**
  - **GameModes & Controllers (`Basics/`):** `BP_jRPG_GI_Custom`, `BP_jRPG_GM_MainMenu`, `BP_jRPG_GM_World`, `BP_jRPG_GM_Battle`, `BP_jRPG_Controller_World`, `BP_jRPG_Controller_Battle`, `BP_jRPG_Controller_MainMenu`, `FL_jRPG_CustomFunctionLibrary`, `ML_jRPG_CombatMovement`.
  - **Core ActorComponents (`Components/`):**
    - `AC_jRPG_BattleManager` (turn sequencing, victory/defeat state machine)
    - `AC_jRPG_ActionsManager` (skill/item/attack action execution)
    - `AC_jRPG_CharacterBattleStats` (HP/MP/stats/status runtime)
    - `AC_jRPG_CharactersManager` (active party & reserve roster)
    - `AC_jRPG_CombatMovement` (approach/retreat battle spots)
    - `AC_jRPG_TargetingManager` (single, row, all-ally, all-enemy targeting)
    - `AC_jRPG_DynamicCameraManager` (battle camera paths `E_jRPG_CameraPathType`)
    - `AC_jRPG_InventoryManager`, `AC_jRPG_SaveManager`, `AC_jRPG_GamepadControls`
  - **Interfaces (`Interfaces/`):** `BPI_ActionCommunication`, `BPI_AnimCommunication`, `BPI_BattleCommunication`, `BPI_Interaction`.
  - **DataTables, Structs & Enumerations (`Datatables/`, `Structures/`, `Enumerations/`):**
    - DataTables: `DT_jRPG_Actions`, `DT_jRPG_Characters`, `DT_jRPG_Encounters`, `DT_jRPG_Enemies`, `DT_jRPG_Items`, `DT_jRPG_Levels`.
    - Enums: `E_jRPG_ActionType`, `E_jRPG_CombatStyle`, `E_jRPG_FormationType`, `E_jRPG_StatType`, `E_jRPG_TargetingType`, `E_jRPG_ItemType`, `E_jRPG_ItemSubtype`, `E_jRPG_ItemRarity`, `E_jRPG_CameraPathType`.
    - Demo Maps (`Demo/Maps/`): `Map_MainMenu`, `Map_World1`–`Map_World3`, `Map_Battle1`–`Map_Battle2`.
    - Demo Roster & Enemies: 6 heroes (`GenericHero`, `Argon`, `CursedAna`, `Kira`, `Mark`, `ZX354`), 3 enemies (`Demon`, `HornedMutant`, `Mutant`), vendor NPC, chests, doors, save points.

### 3.2 Port Architecture Gaps Closed in Foreplay
`foreplay-rpg` already provides deterministic `Inventory`, `EquipmentSlots` (GAS-bound), `CraftingRegistry`, `QuestLog`, `DialogueGraph`, `SaveLedger`, and `LootTable`. To match and exceed `JRPGTemplate` (supporting FFX-style CTB + SMT/Persona Press-Turn weaknesses + Front/Back row positioning), `foreplay-rpg::turn_combat` adds:
1. **`Element` & `ElementalAffinityMatrix`:** `Weak` (`1.5x` + bonus press-turn), `Neutral` (`1.0x`), `Resist` (`0.5x`), `Null` (`0.0x`), `Absorb` (converts damage into healing).
2. **`PartyRow` (`Front` / `Back`):** `Front` takes and deals full `1.0x` melee damage; `Back` deals `0.5x` melee damage and takes `0.5x` melee damage while keeping `1.0x` magic/ranged effectiveness.
3. **`CtbTurnTimeline` & Overdrive/Limit Gauge:** Speed/agility-weighted deterministic Conditional Turn-Based initiative queue supporting `N`-turn lookahead (`predict_turns`), action-weight previewing (`preview_with_action`), delay/advance turn shifts, haste/slow speed modifiers, weakness bonus turns, and `OverdriveGauge` charging/consumption.

---

## 4. Clean-Room Foreplay Crate Mapping (`MPL-2.0` Runtime)

| Source Subsystem | Foreplay Crate & Module (`MPL-2.0`) | Tier 0 Template |
| :--- | :--- | :--- |
| CitySample `FC_torque_curve_*`, `CVW_*`, multi-gear powertrain & aero downforce | `foreplay-physics::vehicle` (`TransmissionGearbox`, `RaycastVehicle`) | `templates/city-sample-vehicles/` |
| CitySample Mass traffic lane following & safe headway braking | `foreplay-physics::vehicle` (`TrafficVehicleFollower`, `TrafficIdmConfig`) | `templates/city-sample-vehicles/` |
| `AC_jRPG_BattleManager`, `AC_jRPG_ActionsManager`, `E_jRPG_FormationType` | `foreplay-rpg::turn_combat` (`ElementalAffinityMatrix`, `PartyRow`, `CtbTurnTimeline`) | `templates/jrpg-party/` |
| `AC_jRPG_InventoryManager`, `DT_jRPG_Items`, `AC_jRPG_SaveManager` | `foreplay-rpg::{inventory, crafting, loot, save}` + `foreplay-abilities` GAS | `templates/jrpg-party/` |
| `MF_UnpackTrafficVehicleInstanceCustomData` GPU traffic instancing | `foreplay-render` (GPU instanced rendering + LODs) | — |
