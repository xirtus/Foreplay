# Foreplay Ocean & Marine Ecosystem (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** marine ecosystem tuning scaffold distilled from the four `MyProject` Ocean packs (`OceanAnimalsMegaPack`, `OceanMonsterFish`, `OceanMonsterFish_02`, `OceanMonsterFish_03` — 28 marine species + `MountRider` turtle/rider pair), mapped onto Foreplay's clean-room subsystems.

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning parameters only — zero `.uasset`, `.umap`, or heavy media binaries are copied into Git (`3,556.8 MB` remains outside the repository).

---

## 1. Architecture & Crate Mapping

| Ecosystem Layer | Foreplay Crate (`MPL-2.0`) | Status | Mapped Capabilities |
| :--- | :--- | :--- | :--- |
| **3D Schooling & Flee** | `foreplay-ai::flock` (`FlockSimulation`, `FlockConfig`, `AquariumBounds`, `FlockThreat`) | **Ready** | Uniform 3D spatial-hashed Reynolds boids, `SplitMix64` wander, leader/calf following, additive predator flee (`escape_speed_multiplier`), spherical obstacle avoidance, water-surface `max_height` containment |
| **Underwater Optics** | `foreplay-render::water` (`JerlovWaterType`, `JerlovWaterOptics`, `OceanWaveField`, `BuoyancySolver`) & `foreplay-threejs` (`TslMaterialKind::JerlovWater`) | **Ready** | Jerlov `OceanicI` / `Coastal1C` / `Coastal3C` Beer-Lambert RGB absorption, Petzold `g = 0.924` scattering, Schlick Fresnel (`f0 = 0.02037`), multi-probe buoyancy |
| **6-DOF Swim & Mount** | `foreplay-physics::character_controller` + Wave 5 `foreplay-physics::parkour_climb::SwimController` | **Wave 5 Target** | 6-DOF swim locomotion (`BP_SwimmingSpectator` parity), amphibious crab `Walk`↔`Swim` transitions, `AnglerFish` `Emersion`/`Immersion`, `MountRider` climb-up |
| **Instanced Swim Shader** | `foreplay-render::pbr_gi` + Wave 5 WGSL Swim-Wobble | **Wave 5 Target** | Analytic WPO / VAT swim wobble, `MSM_Subsurface` thickness scattering, dry/wet roughness switching, cuttlefish seabed camouflage |

See [01_ocean_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/myproject-ocean-and-plugins/01_ocean_audit.md) for the complete Stage A + Stage C species matrix and shader breakdown.

---

## 2. Quickstart Verification

```bash
python3 -m json.tool templates/ocean-marine-ecosystem/marine_flock_tuning.json > /dev/null
cargo test -p foreplay-ai flock && cargo test -p foreplay-render water
```
