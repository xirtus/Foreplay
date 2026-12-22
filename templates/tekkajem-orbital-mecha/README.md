# Foreplay TekkaJem 6-DOF Orbital Mecha — Flagship Multi-Genre Slice (`Tier 0` Scaffold)

A clean-room **`MPL-2.0`** multi-genre orbital mecha, tactical hologram, planar-reflection stealth, and progression template synthesizing the **`tekkajem game`** flagship architecture into Foreplay's native crates (`foreplay-physics`, `foreplay-abilities`, `foreplay-ai`, `foreplay-rpg`, `foreplay-render`, `foreplay-threejs`).

> **Zero Binary Asset Duplication:** All character rigs, mecha hulls, and orbital environments reference capability paths (`res://...`) streamed asynchronously from external `.fpck` archives (`foreplay-export::archive::FpckArchive`) while keeping the compiled WASM/WebGPU gameplay core **<= 128 KB**.

---

## 1. Core Subsystems

### 1.1 6-DOF Orbital Thruster Flight (`foreplay-physics::aerial_armor` + `parkour_climb`)
- **Full 6-Axis Micro-Gravity Control:** Translation (`surge`, `strafe`, `heave`) paired with decoupled `pitch`, `roll`, and `yaw` thruster authority (`135°/s` pitch, `210°/s` roll, `115°/s` yaw), afterburner boost reserve (`3.4×` thrust multiplier), and tunable zero-G inertial damping (`1.4 s⁻¹`).
- **Tek Wire Grapple & Reel:** Uses `GrappleFeelSpec` (`65 m` cable reach, `18 m/s` winch pull, `16 m/s²` tangential swing pump) to sling around Armada cruisers, capture moving flight rings, and tow escape pods.
- **Orbital Backdrop:** Procedural curvature Earth with atmospheric rim shell, `12,500`-point starfield (`GPUParticles3D`), volumetric-style nebula sky, and HDR bloom camera framing (`SpringArm3D` Z-Targeting).

### 1.2 Magnetic-Boot Surface Gravity Lock
- **Fleet Hull Attachment:** When the mecha enters `magboot.attach_distance_m` (`2.4 m`) of a hull tagged `magboot_surface`, feet slerp onto the local surface normal (`14.0 rad/s`), activate local `9.81 m/s²` surface-normal gravity, and inherit `100%` of the moving cruiser hull's frame velocity (`hull_velocity_inherit = 1.0`).
- **Clean Breakaway:** A jump thrust or thruster surge exceeding `9.5 m/s` (`breakaway_impulse_mps`) cleanly detaches back into free 6-DOF orbital flight.

### 1.3 Synergy Hologram Decoy & Tactical Abilities (`foreplay-abilities` + `foreplay-ai`)
- **Holographic Companion (`Synergy`):** Follows in `foreplay-ai::companion` formation (`3.5 m` standoff), scans cruiser weakpoints (`48 m` sweep radius), and deploys non-solid violet **Decoy Echoes** (`8.5 s` duration, `36 m` aggro radius, `4.5×` threat multiplier) that draw Armada turret batteries off the player.
- **Showtime 6-Knight Projection & Tactical Pause:** Spawns 6 synchronized holographic knights alongside a `0.15×` Tactical Focus slow-motion command window (`src/tac/` HUD contract).
- **Combat-Earned Voltekka & Lance Arsenal:** Lance 3-hit melee chains and magnetic Lance throw/recall build `voltekka_charge` per hit (`+18.0` up to `100.0`) to unleash the chest-mounted **Voltekka Beam** (`180 m` range, `2.6 s` channel).

### 1.4 Planar-Reflection Stealth Hall (`Andro` Gold Sabotage Vault)
- **Filtered Planar Reflections:** Phase-breach interiors (`AndroStealthGoldVault`) configure a half-resolution (`0.5×`) planar reflection render target with `4` filtered roughness blur mips for mirror-polished gold vault floors and walls.
- **Dithered Cloak & Sabotage Extraction:** `ga_andro_phase_cloak` drives camera/character dithered opacity fades (`0.35 s` transition) past `6` patrolling Red Soldiers and the `119,998`-triangle **Dobrai** guardian under a `38.0 s` post-sabotage extraction timer.

### 1.5 Mutan 44-Ability Progression & Idempotent Save Ledger (`foreplay-rpg`)
- **Idempotent Ledger (`foreplay-rpg::save::SaveLedger`):** Mirrors TekkaJem's `grant_once(key)` ledger so ability unlocks, chapter dioramas, and chest rewards never duplicate across reload or rollback.
- **Mutan Platformer Progression:** Tracks **44 unlockable abilities** across 6 capability branches (`Flight & Mobility`, `Lance & Melee`, `Voltekka & Beam`, `Synergy & Stealth`, `MagBoot & Grapple`, `Link-Gate Fusion`), **18 enemy archetypes**, **45 levels**, **54 world mechanics**, and link-gated fusion flags (`is_reserved`, `link_gate`).

---

## 2. Files in This Template

- [`README.md`](./README.md) — Architecture overview for orbital 6-DOF combat, magnetic boots, Synergy tactical decoys, planar-reflection stealth, and Mutan 44-ability progression.
- [`tekkajem_6dof_tuning.json`](./tekkajem_6dof_tuning.json) — Complete `FeelSpec` overrides, GAS ability definitions, planar reflection / stealth specs, and 44-ability Mutan progression manifest.
- [`orbital_combat.fscn`](./orbital_combat.fscn) — Canonical Foreplay IR scene (`TekkaJemOrbitalArena`) uniting the 6-DOF Mecha hero, Pegas, Synergy, Golden Armada cruiser hull, Andro gold vault, Dobrai guardian, procedural Earth, and `12,500`-star sky.

---

## 3. Quickstart Verification

```bash
python3 -m json.tool templates/tekkajem-orbital-mecha/tekkajem_6dof_tuning.json > /dev/null
cargo test -p foreplay-ir --test flagship_fscn_slices
cargo clippy -p foreplay-ir --all-targets -- -D warnings
```
