//! Clean-room `MPL-2.0` TotK-style Multiplicative Chemistry, Ultrahand Multi-Body Glue,
//! and Per-Object `1,800`-Tick Time-Rewind (`RecallHistoryRing`).
//!
//! Decoupled from rendering/ECS so deterministic fixed-tick rules run identically in live
//! gameplay (`PhysicsWorldState`) and headless verification (`foreplay-verifier`):
//! - [`ChemistryGrid`] & [`ElementalInteractionSolver`]: Sparse 3D spatial chemistry cells
//!   with multiplicative rules across `Fire`, `Water`, `Electricity`, `Ice`, and `Wind`
//!   (`ThermalUpdraft` lift plumes, `ElectricShockDome` conductive AoE, `FrozenIcePlatform`
//!   colliders, fire propagation, dousing, and ice melting).
//! - [`WeldAssemblyGraph`]: Ultrahand multi-body glue graph attaching rigid bodies via local
//!   offset joints, computing composite mass, center-of-mass, and parallel-axis inertia tensor,
//!   and snapping individual joints when external impact impulse exceeds `break_impulse_threshold`.
//! - [`RecallHistoryRing`] & [`RecallWorldCoordinator`]: `1,800`-tick (30 s at 60 Hz) per-object
//!   circular pose+velocity rewind buffer allowing an individual prop to rewind backward
//!   tick-by-tick while the rest of the physics world advances normally.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_ir::{FeelSpecKnob, NodeId};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{PhysicsBody3D, PhysicsWorldState, StaticAabb};

// ============================================================================
// 1. TotK Multiplicative ChemistryGrid & ElementalInteractionSolver
// ============================================================================

/// Fundamental interactive elements in the multiplicative chemistry matrix.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Element {
    Fire,
    Water,
    Electricity,
    Ice,
    Wind,
}

/// Physical material classification for a [`ChemistryCell`] or welded prop.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum ChemistryMaterial {
    #[default]
    Air,
    DryGrass,
    Wood,
    Metal,
    Stone,
    Water,
    Ice,
    Explosive,
}

impl ChemistryMaterial {
    /// Returns `true` if the material is combustible when dry and heated.
    #[must_use]
    pub const fn is_flammable(self) -> bool {
        matches!(self, Self::DryGrass | Self::Wood | Self::Explosive)
    }

    /// Returns `true` if the material conducts electricity natively.
    #[must_use]
    pub const fn is_conductive(self) -> bool {
        matches!(self, Self::Water | Self::Metal)
    }
}

/// Discrete 3D integer cell coordinate inside [`ChemistryGrid`].
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub struct CellCoord {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl CellCoord {
    /// Construct a cell coordinate `(x, y, z)`.
    #[must_use]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    /// 6-connected Manhattan neighbor coordinates.
    #[must_use]
    pub const fn cardinal_neighbors(self) -> [Self; 6] {
        [
            Self::new(self.x + 1, self.y, self.z),
            Self::new(self.x - 1, self.y, self.z),
            Self::new(self.x, self.y + 1, self.z),
            Self::new(self.x, self.y - 1, self.z),
            Self::new(self.x, self.y, self.z + 1),
            Self::new(self.x, self.y, self.z - 1),
        ]
    }
}

/// Sparse spatial cell state storing material, thermal, moisture, charge, and wind state.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ChemistryCell {
    pub material: ChemistryMaterial,
    pub temperature_c: f32,
    pub wetness: f32,
    pub burning: bool,
    pub fuel_remaining: f32,
    pub charge: f32,
    pub frozen_hp: f32,
    pub wind_velocity: Vec3,
}

impl ChemistryCell {
    /// Construct a default cell for the given [`ChemistryMaterial`].
    #[must_use]
    pub fn with_material(material: ChemistryMaterial) -> Self {
        let (temperature_c, wetness, fuel_remaining, frozen_hp) = match material {
            ChemistryMaterial::DryGrass => (22.0, 0.0, 8.0, 0.0),
            ChemistryMaterial::Wood => (20.0, 0.0, 18.0, 0.0),
            ChemistryMaterial::Explosive => (20.0, 0.0, 1.5, 0.0),
            ChemistryMaterial::Water => (14.0, 1.0, 0.0, 0.0),
            ChemistryMaterial::Ice => (-10.0, 0.0, 0.0, 100.0),
            ChemistryMaterial::Metal | ChemistryMaterial::Stone | ChemistryMaterial::Air => {
                (20.0, 0.0, 0.0, 0.0)
            }
        };
        Self {
            material,
            temperature_c,
            wetness,
            burning: false,
            fuel_remaining,
            charge: 0.0,
            frozen_hp,
            wind_velocity: Vec3::ZERO,
        }
    }
}

/// Rising vertical wind column spawned by burning grass/wood clusters.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ThermalUpdraft {
    pub origin: Vec3,
    pub radius: f32,
    pub height: f32,
    pub lift_velocity: Vec3,
    pub source_fire_cells: u32,
}

impl ThermalUpdraft {
    /// Returns `true` if `pos` lies inside this updraft column.
    #[must_use]
    pub fn contains(&self, pos: Vec3) -> bool {
        let dy = pos.y - self.origin.y;
        if dy < -0.25 || dy > self.height {
            return false;
        }
        let dx = pos.x - self.origin.x;
        let dz = pos.z - self.origin.z;
        dx * dx + dz * dz <= self.radius * self.radius
    }
}

/// Expanding conductive shock AoE spawned when `Electricity` hits `Water` or wet `Metal`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ElectricShockDome {
    pub source_cell: CellCoord,
    pub center: Vec3,
    pub radius: f32,
    pub charge: f32,
    pub remaining_secs: f32,
}

impl ElectricShockDome {
    /// Returns `true` if `pos` lies inside the active shock sphere.
    #[must_use]
    pub fn contains(&self, pos: Vec3) -> bool {
        self.remaining_secs > 0.0
            && (pos - self.center).length_squared() <= self.radius * self.radius
    }
}

/// Solid frozen ice slab spawned when `Ice` freezes a `Water` cell.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FrozenIcePlatform {
    pub cell: CellCoord,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub integrity: f32,
}

impl FrozenIcePlatform {
    /// Convert this ice platform into a world-space [`StaticAabb`] collider.
    #[must_use]
    pub fn to_static_aabb(&self) -> StaticAabb {
        StaticAabb::new(
            self.center - self.half_extents,
            self.center + self.half_extents,
        )
    }
}

/// Emergent simulation events emitted by [`ElementalInteractionSolver`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum ChemistryEvent {
    Ignited {
        cell: CellCoord,
        material: ChemistryMaterial,
    },
    FireSpread {
        from: CellCoord,
        to: CellCoord,
    },
    Doused {
        cell: CellCoord,
    },
    ThermalUpdraftSpawned {
        origin: Vec3,
        lift_velocity: Vec3,
    },
    ElectricShockDomeSpawned {
        center: Vec3,
        radius: f32,
        charge: f32,
    },
    FrozenIcePlatformSpawned {
        cell: CellCoord,
        center: Vec3,
    },
    IceMelted {
        cell: CellCoord,
    },
    WindApplied {
        cell: CellCoord,
        velocity: Vec3,
    },
}

/// Sparse 3D spatial chemistry grid tracking cells and active emergent phenomena.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ChemistryGrid {
    pub cell_size: f32,
    pub cells: BTreeMap<CellCoord, ChemistryCell>,
    pub thermal_updrafts: Vec<ThermalUpdraft>,
    pub shock_domes: Vec<ElectricShockDome>,
    pub ice_platforms: BTreeMap<CellCoord, FrozenIcePlatform>,
}

impl Default for ChemistryGrid {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl ChemistryGrid {
    /// Construct an empty sparse chemistry grid with the specified cell size (`m`).
    #[must_use]
    pub fn new(cell_size: f32) -> Self {
        Self {
            cell_size: cell_size.max(0.25),
            cells: BTreeMap::new(),
            thermal_updrafts: Vec::new(),
            shock_domes: Vec::new(),
            ice_platforms: BTreeMap::new(),
        }
    }

    /// Convert a world-space position into a discrete [`CellCoord`].
    #[must_use]
    pub fn world_to_cell(&self, pos: Vec3) -> CellCoord {
        let inv = 1.0 / self.cell_size;
        CellCoord::new(
            (pos.x * inv).floor() as i32,
            (pos.y * inv).floor() as i32,
            (pos.z * inv).floor() as i32,
        )
    }

    /// Return the world-space center of a discrete [`CellCoord`].
    #[must_use]
    pub fn cell_center(&self, coord: CellCoord) -> Vec3 {
        let half = 0.5 * self.cell_size;
        Vec3::new(
            (coord.x as f32) * self.cell_size + half,
            (coord.y as f32) * self.cell_size + half,
            (coord.z as f32) * self.cell_size + half,
        )
    }

    /// Insert or replace a cell with the given [`ChemistryMaterial`].
    pub fn set_cell(&mut self, coord: CellCoord, material: ChemistryMaterial) {
        self.cells
            .insert(coord, ChemistryCell::with_material(material));
        if material != ChemistryMaterial::Ice {
            self.ice_platforms.remove(&coord);
        }
    }

    /// Insert a cell at the given world-space position.
    pub fn set_cell_at(&mut self, world_pos: Vec3, material: ChemistryMaterial) -> CellCoord {
        let coord = self.world_to_cell(world_pos);
        self.set_cell(coord, material);
        coord
    }

    /// Look up an immutable reference to a cell.
    #[must_use]
    pub fn get_cell(&self, coord: CellCoord) -> Option<&ChemistryCell> {
        self.cells.get(&coord)
    }

    /// Look up a mutable reference to a cell.
    pub fn get_cell_mut(&mut self, coord: CellCoord) -> Option<&mut ChemistryCell> {
        self.cells.get_mut(&coord)
    }

    /// Sample total thermal updraft lift velocity at a world-space point (for gliders/flight).
    #[must_use]
    pub fn sample_updraft_at(&self, pos: Vec3) -> Vec3 {
        let mut total = Vec3::ZERO;
        for updraft in &self.thermal_updrafts {
            if updraft.contains(pos) {
                total.y = total.y.max(updraft.lift_velocity.y);
                total.x += updraft.lift_velocity.x;
                total.z += updraft.lift_velocity.z;
            }
        }
        total
    }

    /// Apply thermal updraft acceleration to a glider or dynamic body's velocity.
    pub fn apply_updraft_to_body(&self, body: &mut PhysicsBody3D, dt: f32) {
        let updraft = self.sample_updraft_at(body.position);
        if updraft.length_squared() > 1e-6 && dt > 0.0 {
            let accel = (updraft - body.velocity) * (3.5 * dt).clamp(0.0, 1.0);
            body.velocity.y += accel.y.max(updraft.y * 0.25 * dt);
            body.velocity.x += accel.x;
            body.velocity.z += accel.z;
        }
    }

    /// Sample maximum shock intensity at `pos` across active [`ElectricShockDome`]s (`0.0` if outside).
    #[must_use]
    pub fn sample_shock_at(&self, pos: Vec3) -> f32 {
        let mut peak = 0.0f32;
        for dome in &self.shock_domes {
            if dome.contains(pos) {
                let dist = (pos - dome.center).length();
                let falloff = (1.0 - (dist / dome.radius.max(0.1))).clamp(0.15, 1.0);
                peak = peak.max(dome.charge * falloff);
            }
        }
        peak
    }

    /// Export all currently active [`FrozenIcePlatform`]s as world [`StaticAabb`] colliders.
    #[must_use]
    pub fn solid_ice_aabbs(&self) -> Vec<StaticAabb> {
        self.ice_platforms
            .values()
            .map(FrozenIcePlatform::to_static_aabb)
            .collect()
    }
}

/// Deterministic solver evaluating multiplicative elemental reactions on a [`ChemistryGrid`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct ElementalInteractionSolver {
    pub ignition_temp_c: f32,
    pub burn_temp_c: f32,
    pub ambient_temp_c: f32,
    pub fire_spread_rate: f32,
    pub updraft_lift_base: f32,
    pub updraft_height: f32,
    pub updraft_radius_base: f32,
    pub shock_base_radius: f32,
    pub shock_max_radius: f32,
    pub shock_duration_secs: f32,
    pub ice_melt_rate: f32,
}

impl Default for ElementalInteractionSolver {
    fn default() -> Self {
        Self {
            ignition_temp_c: 240.0,
            burn_temp_c: 480.0,
            ambient_temp_c: 20.0,
            fire_spread_rate: 320.0,
            updraft_lift_base: 8.5,
            updraft_height: 14.0,
            updraft_radius_base: 2.2,
            shock_base_radius: 3.0,
            shock_max_radius: 12.0,
            shock_duration_secs: 1.5,
            ice_melt_rate: 85.0,
        }
    }
}

impl ElementalInteractionSolver {
    /// Export chemistry tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "chemistry.fire_spread_rate".into(),
                intent: "Heating rate for fire spreading across adjacent dry grass and wood".into(),
                unit: "C/s".into(),
                min: 40.0,
                max: 800.0,
                default_value: f64::from(self.fire_spread_rate),
            },
            FeelSpecKnob {
                key: "chemistry.updraft_lift_base".into(),
                intent: "Vertical thermal updraft velocity spawned by combustion".into(),
                unit: "m/s".into(),
                min: 2.0,
                max: 24.0,
                default_value: f64::from(self.updraft_lift_base),
            },
            FeelSpecKnob {
                key: "chemistry.shock_max_radius".into(),
                intent: "Maximum ElectricShockDome radius in water or wet metal".into(),
                unit: "m".into(),
                min: 3.0,
                max: 24.0,
                default_value: f64::from(self.shock_max_radius),
            },
        ]
    }

    /// Apply a live [`FeelSpecKnob`] override by key. Returns `true` if recognized.
    pub fn apply_feel_spec_knob(&mut self, key: &str, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let v = value as f32;
        match key {
            "chemistry.fire_spread_rate" => self.fire_spread_rate = v.clamp(40.0, 800.0),
            "chemistry.updraft_lift_base" => self.updraft_lift_base = v.clamp(2.0, 24.0),
            "chemistry.shock_max_radius" => self.shock_max_radius = v.clamp(3.0, 24.0),
            _ => return false,
        }
        true
    }

    /// Apply an elemental stimulus directly at a world-space position.
    pub fn apply_element_at(
        &self,
        grid: &mut ChemistryGrid,
        world_pos: Vec3,
        element: Element,
        intensity: f32,
    ) -> Vec<ChemistryEvent> {
        let coord = grid.world_to_cell(world_pos);
        self.apply_element(grid, coord, element, intensity)
    }

    /// Apply an elemental stimulus to a specific [`CellCoord`], returning emergent events.
    pub fn apply_element(
        &self,
        grid: &mut ChemistryGrid,
        coord: CellCoord,
        element: Element,
        intensity: f32,
    ) -> Vec<ChemistryEvent> {
        let mut events = Vec::new();
        let strength = intensity.max(0.1);
        let center = grid.cell_center(coord);

        grid.cells
            .entry(coord)
            .or_insert_with(|| ChemistryCell::with_material(ChemistryMaterial::Air));

        match element {
            Element::Fire => {
                let mut rebuild_updrafts = false;
                let mut spawn_melted_water = false;
                if let Some(cell) = grid.cells.get_mut(&coord) {
                    if cell.material == ChemistryMaterial::Ice {
                        cell.temperature_c += 180.0 * strength;
                        cell.frozen_hp -= 100.0 * strength;
                        if cell.frozen_hp <= 0.0 {
                            cell.material = ChemistryMaterial::Water;
                            cell.wetness = 1.0;
                            cell.frozen_hp = 0.0;
                            cell.burning = false;
                            cell.temperature_c = self.ambient_temp_c;
                            spawn_melted_water = true;
                        }
                    } else if cell.material == ChemistryMaterial::Water {
                        // Fire evaporates water/steam slightly without igniting water
                        cell.wetness = (cell.wetness - 0.15 * strength).max(0.2);
                    } else if cell.material.is_flammable() {
                        if cell.wetness > 0.25 {
                            cell.wetness = (cell.wetness - 0.5 * strength).max(0.0);
                            cell.temperature_c += 120.0 * strength;
                        }
                        if cell.wetness <= 0.25 {
                            cell.temperature_c = cell.temperature_c.max(self.burn_temp_c);
                            if !cell.burning {
                                cell.burning = true;
                                events.push(ChemistryEvent::Ignited {
                                    cell: coord,
                                    material: cell.material,
                                });
                            }
                            rebuild_updrafts = true;
                        }
                    } else {
                        cell.temperature_c += 150.0 * strength;
                    }
                }
                if spawn_melted_water {
                    grid.ice_platforms.remove(&coord);
                    events.push(ChemistryEvent::IceMelted { cell: coord });
                }
                if rebuild_updrafts {
                    self.rebuild_thermal_updrafts(grid, &mut events);
                }
            }
            Element::Water => {
                let mut was_burning = false;
                if let Some(cell) = grid.cells.get_mut(&coord) {
                    was_burning = cell.burning;
                    cell.burning = false;
                    cell.wetness = 1.0;
                    cell.temperature_c = self.ambient_temp_c;
                }
                if was_burning {
                    events.push(ChemistryEvent::Doused { cell: coord });
                    self.rebuild_thermal_updrafts(grid, &mut events);
                }
            }
            Element::Electricity => {
                let mut should_spawn_dome = false;
                let mut effective_charge = 0.0f32;
                if let Some(cell) = grid.cells.get_mut(&coord) {
                    let conductive = cell.material == ChemistryMaterial::Water
                        || (cell.material == ChemistryMaterial::Metal && cell.wetness > 0.05)
                        || cell.wetness > 0.25;
                    let charge_gain = if conductive {
                        strength * 2.5
                    } else if cell.material == ChemistryMaterial::Metal {
                        strength * 1.2
                    } else {
                        strength * 0.4
                    };
                    cell.charge = (cell.charge + charge_gain).min(25.0);
                    effective_charge = cell.charge;
                    should_spawn_dome = conductive;
                }

                if should_spawn_dome {
                    let radius = (self.shock_base_radius * effective_charge.sqrt())
                        .clamp(1.5, self.shock_max_radius);
                    self.spawn_or_expand_shock_dome(
                        grid,
                        coord,
                        center,
                        radius,
                        effective_charge,
                        &mut events,
                    );
                    self.conduct_shock_to_neighbors(
                        grid,
                        coord,
                        effective_charge * 0.65,
                        &mut events,
                    );
                }
            }
            Element::Ice => {
                let mut spawned_platform = false;
                if let Some(cell) = grid.cells.get_mut(&coord) {
                    cell.burning = false;
                    cell.temperature_c = -15.0;
                    if cell.material == ChemistryMaterial::Water {
                        cell.material = ChemistryMaterial::Ice;
                        cell.wetness = 0.0;
                        cell.frozen_hp = 100.0 * strength.max(0.5);
                        spawned_platform = true;
                    } else if cell.material == ChemistryMaterial::Ice {
                        cell.frozen_hp = (cell.frozen_hp + 50.0 * strength).min(200.0);
                    }
                }
                if spawned_platform {
                    let half = Vec3::new(grid.cell_size * 0.5, 0.15, grid.cell_size * 0.5);
                    let platform = FrozenIcePlatform {
                        cell: coord,
                        center,
                        half_extents: half,
                        integrity: 100.0 * strength.max(0.5),
                    };
                    grid.ice_platforms.insert(coord, platform);
                    events.push(ChemistryEvent::FrozenIcePlatformSpawned {
                        cell: coord,
                        center,
                    });
                }
                self.rebuild_thermal_updrafts(grid, &mut events);
            }
            Element::Wind => {
                let wind_vec = Vec3::new(1.0, 0.25, 0.0).normalize() * (8.0 * strength);
                if let Some(cell) = grid.cells.get_mut(&coord) {
                    cell.wind_velocity = wind_vec;
                }
                events.push(ChemistryEvent::WindApplied {
                    cell: coord,
                    velocity: wind_vec,
                });
                self.rebuild_thermal_updrafts(grid, &mut events);
            }
        }

        events
    }

    /// Inject directional wind across cells within `radius` around `origin`, fanning fires downwind.
    pub fn apply_wind(
        &self,
        grid: &mut ChemistryGrid,
        origin: Vec3,
        direction: Vec3,
        strength: f32,
        radius: f32,
    ) -> Vec<ChemistryEvent> {
        let mut events = Vec::new();
        let dir = direction.normalize_or_zero();
        if dir.length_squared() <= 1e-6 {
            return events;
        }
        let vel = dir * strength.max(0.5);
        let r_sq = radius.max(grid.cell_size).powi(2);

        let coords: Vec<CellCoord> = grid.cells.keys().copied().collect();
        let mut touched_fire = false;
        for coord in coords {
            let center = grid.cell_center(coord);
            if (center - origin).length_squared() <= r_sq
                && let Some(cell) = grid.cells.get_mut(&coord)
            {
                cell.wind_velocity = vel;
                if cell.burning {
                    touched_fire = true;
                }
                events.push(ChemistryEvent::WindApplied {
                    cell: coord,
                    velocity: vel,
                });
            }
        }
        if touched_fire {
            self.rebuild_thermal_updrafts(grid, &mut events);
        }
        events
    }

    /// Propagate electrical charge from a body welded in [`WeldAssemblyGraph`] across connected conductive cells.
    pub fn propagate_weld_conductivity(
        &self,
        grid: &mut ChemistryGrid,
        graph: &WeldAssemblyGraph,
        start_body: NodeId,
        charge: f32,
    ) -> Vec<ChemistryEvent> {
        let mut events = Vec::new();
        let component = graph.connected_component(start_body);
        for id in component {
            let Some(body) = graph.body(id) else {
                continue;
            };
            if body.material.is_conductive() {
                let coord = grid.world_to_cell(body.position);
                let cell = grid
                    .cells
                    .entry(coord)
                    .or_insert_with(|| ChemistryCell::with_material(body.material));
                if body.material == ChemistryMaterial::Metal {
                    cell.wetness = cell.wetness.max(0.2);
                }
                events.extend(self.apply_element(grid, coord, Element::Electricity, charge));
            }
        }
        events
    }

    /// Advance multiplicative chemistry propagation by `dt` seconds.
    pub fn step(&self, grid: &mut ChemistryGrid, dt: f32) -> Vec<ChemistryEvent> {
        let mut events = Vec::new();
        if dt <= 0.0 || !dt.is_finite() {
            return events;
        }

        // 1. Decay active ElectricShockDomes
        for dome in &mut grid.shock_domes {
            dome.remaining_secs = (dome.remaining_secs - dt).max(0.0);
        }
        grid.shock_domes.retain(|d| d.remaining_secs > 0.0);

        // 2. Snapshot burning & charged sources for deterministic propagation
        let burning_sources: Vec<(CellCoord, Vec3)> = grid
            .cells
            .iter()
            .filter(|(_, c)| c.burning)
            .map(|(&coord, c)| (coord, c.wind_velocity))
            .collect();

        let mut fire_state_changed = false;

        // Heat & spread from burning cells to cardinal neighbors
        for &(src, wind) in &burning_sources {
            if let Some(c) = grid.cells.get_mut(&src) {
                c.fuel_remaining = (c.fuel_remaining - dt).max(0.0);
                if c.fuel_remaining <= 0.0 {
                    c.burning = false;
                    c.material = ChemistryMaterial::Air;
                    c.temperature_c = self.ambient_temp_c;
                    fire_state_changed = true;
                    continue;
                }
            }

            let wind_dir = wind.normalize_or_zero();
            for nb in src.cardinal_neighbors() {
                let step_dir = Vec3::new(
                    (nb.x - src.x) as f32,
                    (nb.y - src.y) as f32,
                    (nb.z - src.z) as f32,
                );
                let downwind_bonus = if wind.length_squared() > 0.25 {
                    1.0 + wind_dir.dot(step_dir).max(0.0) * 1.25
                } else {
                    1.0
                };

                let mut newly_ignited_mat: Option<ChemistryMaterial> = None;
                let mut melted_ice = false;

                if let Some(nb_cell) = grid.cells.get_mut(&nb) {
                    if nb_cell.material == ChemistryMaterial::Ice {
                        nb_cell.temperature_c += self.fire_spread_rate * 0.5 * dt;
                        nb_cell.frozen_hp -= self.ice_melt_rate * dt;
                        if nb_cell.frozen_hp <= 0.0 {
                            nb_cell.material = ChemistryMaterial::Water;
                            nb_cell.wetness = 1.0;
                            nb_cell.frozen_hp = 0.0;
                            nb_cell.temperature_c = self.ambient_temp_c;
                            melted_ice = true;
                        }
                    } else if nb_cell.material.is_flammable() && !nb_cell.burning {
                        if nb_cell.wetness > 0.15 {
                            nb_cell.wetness = (nb_cell.wetness - 0.65 * dt).max(0.0);
                        } else {
                            nb_cell.temperature_c += self.fire_spread_rate * downwind_bonus * dt;
                            if nb_cell.temperature_c >= self.ignition_temp_c {
                                nb_cell.burning = true;
                                nb_cell.temperature_c = self.burn_temp_c;
                                newly_ignited_mat = Some(nb_cell.material);
                                fire_state_changed = true;
                            }
                        }
                    }
                }

                if melted_ice {
                    grid.ice_platforms.remove(&nb);
                    events.push(ChemistryEvent::IceMelted { cell: nb });
                }
                if let Some(mat) = newly_ignited_mat {
                    events.push(ChemistryEvent::FireSpread { from: src, to: nb });
                    events.push(ChemistryEvent::Ignited {
                        cell: nb,
                        material: mat,
                    });
                }
            }
        }

        // 3. Cool & damp ambient state gently
        for cell in grid.cells.values_mut() {
            if !cell.burning && cell.temperature_c > self.ambient_temp_c {
                cell.temperature_c = (cell.temperature_c - 18.0 * dt).max(self.ambient_temp_c);
            }
            cell.charge = (cell.charge - 2.0 * dt).max(0.0);
            cell.wind_velocity *= (1.0 - 1.2 * dt).clamp(0.0, 1.0);
        }

        if fire_state_changed {
            self.rebuild_thermal_updrafts(grid, &mut events);
        }

        events
    }

    fn spawn_or_expand_shock_dome(
        &self,
        grid: &mut ChemistryGrid,
        coord: CellCoord,
        center: Vec3,
        radius: f32,
        charge: f32,
        events: &mut Vec<ChemistryEvent>,
    ) {
        if let Some(existing) = grid
            .shock_domes
            .iter_mut()
            .find(|d| (d.center - center).length() < grid.cell_size * 1.5)
        {
            existing.radius = existing.radius.max(radius).min(self.shock_max_radius);
            existing.charge = existing.charge.max(charge);
            existing.remaining_secs = self.shock_duration_secs;
        } else {
            grid.shock_domes.push(ElectricShockDome {
                source_cell: coord,
                center,
                radius,
                charge,
                remaining_secs: self.shock_duration_secs,
            });
            events.push(ChemistryEvent::ElectricShockDomeSpawned {
                center,
                radius,
                charge,
            });
        }
    }

    fn conduct_shock_to_neighbors(
        &self,
        grid: &mut ChemistryGrid,
        origin: CellCoord,
        initial_charge: f32,
        events: &mut Vec<ChemistryEvent>,
    ) {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(origin);
        queue.push_back((origin, initial_charge));

        while let Some((curr, charge)) = queue.pop_front() {
            if charge < 0.35 {
                continue;
            }
            for nb in curr.cardinal_neighbors() {
                if !visited.insert(nb) {
                    continue;
                }
                let Some(cell) = grid.cells.get_mut(&nb) else {
                    continue;
                };
                if cell.material.is_conductive() || cell.wetness > 0.25 {
                    cell.charge = cell.charge.max(charge);
                    let center = grid.cell_center(nb);
                    let r =
                        (self.shock_base_radius * charge.sqrt()).clamp(1.5, self.shock_max_radius);
                    self.spawn_or_expand_shock_dome(grid, nb, center, r, charge, events);
                    queue.push_back((nb, charge * 0.72));
                }
            }
        }
    }

    fn rebuild_thermal_updrafts(&self, grid: &mut ChemistryGrid, events: &mut Vec<ChemistryEvent>) {
        let burning_coords: Vec<CellCoord> = grid
            .cells
            .iter()
            .filter(|(_, c)| c.burning)
            .map(|(&coord, _)| coord)
            .collect();

        if burning_coords.is_empty() {
            grid.thermal_updrafts.clear();
            return;
        }

        let prev_count = grid.thermal_updrafts.len();
        grid.thermal_updrafts.clear();

        let burning_set: BTreeSet<CellCoord> = burning_coords.iter().copied().collect();
        let mut visited = BTreeSet::new();

        for start in burning_coords {
            if !visited.insert(start) {
                continue;
            }
            let mut cluster = Vec::new();
            let mut queue = VecDeque::new();
            queue.push_back(start);

            while let Some(c) = queue.pop_front() {
                cluster.push(c);
                for nb in c.cardinal_neighbors() {
                    if burning_set.contains(&nb) && visited.insert(nb) {
                        queue.push_back(nb);
                    }
                }
            }

            let count = cluster.len() as u32;
            let mut sum_pos = Vec3::ZERO;
            let mut sum_wind = Vec3::ZERO;
            for &c in &cluster {
                sum_pos += grid.cell_center(c);
                if let Some(cell) = grid.cells.get(&c) {
                    sum_wind += cell.wind_velocity;
                }
            }
            let inv = 1.0 / (count as f32);
            let origin = sum_pos * inv;
            let avg_wind = sum_wind * inv;
            let lift_y = (self.updraft_lift_base + 2.5 * (count as f32).sqrt()).min(20.0);
            let lift_velocity = Vec3::new(avg_wind.x * 0.35, lift_y, avg_wind.z * 0.35);
            let radius = (self.updraft_radius_base + 0.5 * (count as f32).sqrt()).min(8.0);

            let updraft = ThermalUpdraft {
                origin,
                radius,
                height: self.updraft_height,
                lift_velocity,
                source_fire_cells: count,
            };
            if grid.thermal_updrafts.len() >= prev_count {
                events.push(ChemistryEvent::ThermalUpdraftSpawned {
                    origin,
                    lift_velocity,
                });
            }
            grid.thermal_updrafts.push(updraft);
        }
    }
}

// ============================================================================
// 2. WeldAssemblyGraph (Ultrahand Multi-Body Glue)
// ============================================================================

/// Rigid body metadata registered inside a [`WeldAssemblyGraph`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WeldBodySpec {
    pub id: NodeId,
    pub mass: f32,
    pub local_inertia_diag: Vec3,
    pub position: Vec3,
    pub rotation: Quat,
    pub material: ChemistryMaterial,
    pub device_powered: bool,
}

impl WeldBodySpec {
    /// Construct a body spec with default unit-cube inertia and `Stone` material.
    #[must_use]
    pub fn new(id: NodeId, mass: f32, position: Vec3) -> Self {
        let m = mass.max(0.05);
        Self {
            id,
            mass: m,
            local_inertia_diag: Vec3::splat(m / 6.0),
            position,
            rotation: Quat::IDENTITY,
            material: ChemistryMaterial::Wood,
            device_powered: false,
        }
    }
}

/// Glue weld constraint connecting two rigid bodies with a local pose offset and break threshold.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct WeldJoint {
    pub joint_id: u64,
    pub body_a: NodeId,
    pub body_b: NodeId,
    /// Offset of `body_b` expressed in `body_a`'s local frame.
    pub local_offset_a: Vec3,
    /// Relative rotation of `body_b` in `body_a`'s local frame.
    pub local_rotation_ab: Quat,
    /// External impact impulse magnitude (`N·s`) above which this joint detaches.
    pub break_impulse_threshold: f32,
}

/// Composite mass, center of mass, and parallel-axis inertia tensor of a welded assembly.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CompositeAssemblyProperties {
    pub total_mass: f32,
    pub center_of_mass: Vec3,
    pub inertia_tensor: Mat3,
    pub member_count: usize,
}

/// Errors emitted while constructing or modifying a [`WeldAssemblyGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Error)]
pub enum WeldError {
    #[error("cannot attach a rigid body to itself")]
    SelfAttachment,
    #[error("unregistered rigid body in weld assembly")]
    UnknownBody,
    #[error("non-finite or non-positive break impulse threshold")]
    InvalidBreakThreshold,
}

/// Ultrahand multi-body weld graph managing local offset joints and breakable impact impulses.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct WeldAssemblyGraph {
    bodies: BTreeMap<NodeId, WeldBodySpec>,
    joints: Vec<WeldJoint>,
    next_joint_id: u64,
}

impl WeldAssemblyGraph {
    /// Construct an empty `WeldAssemblyGraph`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or update a rigid body inside the assembly graph.
    pub fn register_body(&mut self, spec: WeldBodySpec) {
        self.bodies.insert(spec.id, spec);
    }

    /// Look up a registered body spec.
    #[must_use]
    pub fn body(&self, id: NodeId) -> Option<&WeldBodySpec> {
        self.bodies.get(&id)
    }

    /// Read all currently active weld joints.
    #[must_use]
    pub fn joints(&self) -> &[WeldJoint] {
        &self.joints
    }

    /// Attach `body_b` onto `body_a` via explicit local offset/rotation and impulse threshold.
    pub fn attach(
        &mut self,
        body_a: NodeId,
        body_b: NodeId,
        local_offset_a: Vec3,
        local_rotation_ab: Quat,
        break_impulse_threshold: f32,
    ) -> Result<u64, WeldError> {
        if body_a == body_b {
            return Err(WeldError::SelfAttachment);
        }
        if !self.bodies.contains_key(&body_a) || !self.bodies.contains_key(&body_b) {
            return Err(WeldError::UnknownBody);
        }
        if !break_impulse_threshold.is_finite() || break_impulse_threshold <= 0.0 {
            return Err(WeldError::InvalidBreakThreshold);
        }
        self.next_joint_id += 1;
        let id = self.next_joint_id;
        self.joints.push(WeldJoint {
            joint_id: id,
            body_a,
            body_b,
            local_offset_a,
            local_rotation_ab: local_rotation_ab.normalize(),
            break_impulse_threshold,
        });
        Ok(id)
    }

    /// Attach two bodies using their current world-space poses to derive the local offset joint.
    pub fn attach_at_current_poses(
        &mut self,
        body_a: NodeId,
        body_b: NodeId,
        break_impulse_threshold: f32,
    ) -> Result<u64, WeldError> {
        let a = self.bodies.get(&body_a).ok_or(WeldError::UnknownBody)?;
        let b = self.bodies.get(&body_b).ok_or(WeldError::UnknownBody)?;
        let inv_rot_a = a.rotation.normalize().inverse();
        let local_offset_a = inv_rot_a * (b.position - a.position);
        let local_rotation_ab = inv_rot_a * b.rotation.normalize();
        self.attach(
            body_a,
            body_b,
            local_offset_a,
            local_rotation_ab,
            break_impulse_threshold,
        )
    }

    /// Manually detach a specific glue joint by ID.
    pub fn detach(&mut self, joint_id: u64) -> Option<WeldJoint> {
        let idx = self.joints.iter().position(|j| j.joint_id == joint_id)?;
        Some(self.joints.remove(idx))
    }

    /// Return all `NodeId`s in the connected weld assembly containing `root` in deterministic order.
    #[must_use]
    pub fn connected_component(&self, root: NodeId) -> Vec<NodeId> {
        if !self.bodies.contains_key(&root) {
            return Vec::new();
        }
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(root);
        queue.push_back(root);

        while let Some(curr) = queue.pop_front() {
            for joint in &self.joints {
                let other = if joint.body_a == curr {
                    Some(joint.body_b)
                } else if joint.body_b == curr {
                    Some(joint.body_a)
                } else {
                    None
                };
                if let Some(next) = other
                    && visited.insert(next)
                {
                    queue.push_back(next);
                }
            }
        }
        visited.into_iter().collect()
    }

    /// Compute composite world-space poses across the connected component anchored at `root`.
    #[must_use]
    pub fn resolved_component_poses(&self, root: NodeId) -> BTreeMap<NodeId, (Vec3, Quat)> {
        let mut poses = BTreeMap::new();
        let Some(root_spec) = self.bodies.get(&root) else {
            return poses;
        };
        let mut queue = VecDeque::new();
        poses.insert(root, (root_spec.position, root_spec.rotation.normalize()));
        queue.push_back(root);

        while let Some(curr) = queue.pop_front() {
            let Some(&(curr_pos, curr_rot)) = poses.get(&curr) else {
                continue;
            };
            for joint in &self.joints {
                if joint.body_a == curr && !poses.contains_key(&joint.body_b) {
                    let b_pos = curr_pos + curr_rot * joint.local_offset_a;
                    let b_rot = (curr_rot * joint.local_rotation_ab).normalize();
                    poses.insert(joint.body_b, (b_pos, b_rot));
                    queue.push_back(joint.body_b);
                } else if joint.body_b == curr && !poses.contains_key(&joint.body_a) {
                    let a_rot = (curr_rot * joint.local_rotation_ab.inverse()).normalize();
                    let a_pos = curr_pos - a_rot * joint.local_offset_a;
                    poses.insert(joint.body_a, (a_pos, a_rot));
                    queue.push_back(joint.body_a);
                }
            }
        }

        poses
    }

    /// Compute composite total mass, center of mass, and parallel-axis inertia tensor
    /// for the connected weld assembly containing `root`.
    #[must_use]
    pub fn compute_composite_properties(
        &self,
        root: NodeId,
    ) -> Option<CompositeAssemblyProperties> {
        let poses = self.resolved_component_poses(root);
        if poses.is_empty() {
            return None;
        }

        let mut total_mass = 0.0f32;
        let mut weighted_pos = Vec3::ZERO;
        for (&id, &(pos, _)) in &poses {
            let spec = self.bodies.get(&id)?;
            let m = spec.mass.max(1e-4);
            total_mass += m;
            weighted_pos += pos * m;
        }
        let center_of_mass = weighted_pos / total_mass;

        let mut inertia = Mat3::ZERO;
        for (&id, &(pos, rot)) in &poses {
            let spec = self.bodies.get(&id)?;
            let m = spec.mass.max(1e-4);
            let r_mat = Mat3::from_quat(rot);
            let local_diag = Mat3::from_diagonal(spec.local_inertia_diag);
            let i_world = r_mat * local_diag * r_mat.transpose();

            // Parallel Axis Theorem: I_com += m * (|r|^2 * I - r * r^T)
            let r = pos - center_of_mass;
            let r_sq = r.length_squared();
            let outer = Mat3::from_cols(r * r.x, r * r.y, r * r.z);
            let parallel = (Mat3::IDENTITY * r_sq - outer) * m;
            inertia = inertia + i_world + parallel;
        }

        Some(CompositeAssemblyProperties {
            total_mass,
            center_of_mass,
            inertia_tensor: inertia,
            member_count: poses.len(),
        })
    }

    /// Apply an external impact impulse to `hit_body`, detaching any connected glue joint whose
    /// `break_impulse_threshold` is exceeded. Returns the detached [`WeldJoint`]s.
    pub fn apply_impact_impulse(&mut self, hit_body: NodeId, impulse: Vec3) -> Vec<WeldJoint> {
        let mag = impulse.length();
        if !mag.is_finite() {
            return Vec::new();
        }
        let mut broken = Vec::new();
        let mut remaining = Vec::with_capacity(self.joints.len());

        for joint in self.joints.drain(..) {
            let connected = joint.body_a == hit_body || joint.body_b == hit_body;
            if connected && mag > joint.break_impulse_threshold {
                broken.push(joint);
            } else {
                remaining.push(joint);
            }
        }
        self.joints = remaining;
        broken
    }

    /// Toggle Zonai-style device activation across the connected assembly containing `hit_body`.
    pub fn toggle_assembly_power(&mut self, hit_body: NodeId) -> bool {
        let members = self.connected_component(hit_body);
        if members.is_empty() {
            return false;
        }
        let any_on = members
            .iter()
            .filter_map(|id| self.bodies.get(id))
            .any(|b| b.device_powered);
        let next_state = !any_on;
        for id in members {
            if let Some(b) = self.bodies.get_mut(&id) {
                b.device_powered = next_state;
            }
        }
        next_state
    }
}

// ============================================================================
// 3. RecallHistoryRing (1,800-Tick / 30s Per-Object Time-Rewind)
// ============================================================================

/// Maximum per-object rewind history (`1,800` ticks = 30 s at 60 Hz).
pub const RECALL_MAX_TICKS: usize = 1800;

/// Single-tick pose and velocity snapshot stored inside [`RecallHistoryRing`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct RecallSample {
    pub tick: u64,
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
}

/// Active state of a prop's [`RecallHistoryRing`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum RecallMode {
    #[default]
    Recording,
    Rewinding,
}

/// Velocity policy applied when cancelling active Recall rewind on a prop.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum RecallCancelBehavior {
    /// Freeze linear and angular velocity to zero at the rewound pose.
    #[default]
    ZeroVelocity,
    /// Restore the recorded forward velocity & angular velocity from the rewound tick.
    RestoreRecordedVelocity,
    /// Launch along the reverse (rewind) velocity vector (`-recorded_velocity`).
    LaunchRewindMomentum,
    /// Apply an explicit custom forward launch velocity upon cancelling Recall.
    LaunchImpulse(Vec3),
}

/// Final pose and output velocity returned when Recall is cancelled.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct RecallCancelOutcome {
    pub final_pose: RecallSample,
    pub output_velocity: Vec3,
    pub output_angular_velocity: Vec3,
}

/// Per-object `1,800`-tick circular pose+velocity ring buffer enabling reverse-time playback.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct RecallHistoryRing {
    capacity: usize,
    samples: VecDeque<RecallSample>,
    mode: RecallMode,
    active_sample: Option<RecallSample>,
}

impl Default for RecallHistoryRing {
    fn default() -> Self {
        Self::new()
    }
}

impl RecallHistoryRing {
    /// Construct a new ring buffer with canonical `1,800`-tick (30 s at 60 Hz) capacity.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(RECALL_MAX_TICKS)
    }

    /// Construct a ring buffer with an explicit capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            samples: VecDeque::with_capacity(cap),
            mode: RecallMode::Recording,
            active_sample: None,
        }
    }

    /// Ring buffer maximum tick capacity (`1,800` by default).
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of recorded historical samples currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if no historical ticks have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Current operating mode (`Recording` vs `Rewinding`).
    #[must_use]
    pub const fn mode(&self) -> RecallMode {
        self.mode
    }

    /// Oldest retained historical sample, if any.
    #[must_use]
    pub fn oldest(&self) -> Option<&RecallSample> {
        self.samples.front()
    }

    /// Most recently recorded (or rewound) historical sample, if any.
    #[must_use]
    pub fn latest(&self) -> Option<&RecallSample> {
        self.active_sample.as_ref().or_else(|| self.samples.back())
    }

    /// Record a tick pose & velocity while in `RecallMode::Recording`, evicting the oldest tick if full.
    pub fn record(
        &mut self,
        tick: u64,
        position: Vec3,
        rotation: Quat,
        velocity: Vec3,
        angular_velocity: Vec3,
    ) {
        self.push_sample(RecallSample {
            tick,
            position,
            rotation: rotation.normalize(),
            velocity,
            angular_velocity,
        });
    }

    /// Push a [`RecallSample`] into the ring buffer while recording.
    pub fn push_sample(&mut self, sample: RecallSample) {
        if self.mode != RecallMode::Recording {
            return;
        }
        if self.samples.len() == self.capacity {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(sample);
        self.active_sample = Some(sample);
    }

    /// Lock the prop into `RecallMode::Rewinding`. Returns `false` if history is empty.
    pub fn begin_recall(&mut self) -> bool {
        if self.samples.is_empty() {
            return false;
        }
        self.mode = RecallMode::Rewinding;
        if self.samples.len() >= 2 {
            // Consume current end-of-history pose so the first step_rewind moves 1 tick back.
            self.active_sample = self.samples.pop_back();
        } else {
            self.active_sample = self.samples.back().copied();
        }
        true
    }

    /// Rewind backward by exactly 1 tick along the recorded trajectory.
    /// Returns `None` once the beginning of the recorded ring buffer is reached.
    pub fn step_rewind(&mut self) -> Option<RecallSample> {
        if self.mode != RecallMode::Rewinding {
            return None;
        }
        let sample = self.samples.pop_back()?;
        self.active_sample = Some(sample);
        Some(sample)
    }

    /// Cancel active Recall and return to `RecallMode::Recording` with the chosen velocity policy.
    pub fn cancel_recall(&mut self, behavior: RecallCancelBehavior) -> Option<RecallCancelOutcome> {
        let pose = self
            .active_sample
            .or_else(|| self.samples.back().copied())?;
        self.mode = RecallMode::Recording;

        let (output_velocity, output_angular_velocity) = match behavior {
            RecallCancelBehavior::ZeroVelocity => (Vec3::ZERO, Vec3::ZERO),
            RecallCancelBehavior::RestoreRecordedVelocity => (pose.velocity, pose.angular_velocity),
            RecallCancelBehavior::LaunchRewindMomentum => (-pose.velocity, -pose.angular_velocity),
            RecallCancelBehavior::LaunchImpulse(v) => (v, Vec3::ZERO),
        };

        Some(RecallCancelOutcome {
            final_pose: pose,
            output_velocity,
            output_angular_velocity,
        })
    }
}

/// Coordinates per-object [`RecallHistoryRing`] rewind alongside forward [`PhysicsWorldState`] stepping.
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct RecallWorldCoordinator {
    pub rings: BTreeMap<NodeId, RecallHistoryRing>,
    pub world_tick: u64,
}

impl RecallWorldCoordinator {
    /// Construct an empty coordinator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure a [`RecallHistoryRing`] exists for `body_id`.
    pub fn track_body(&mut self, body_id: NodeId) -> &mut RecallHistoryRing {
        self.rings.entry(body_id).or_default()
    }

    /// Activate Recall rewind on a single prop while all other world bodies keep advancing forward.
    pub fn begin_recall(&mut self, body_id: NodeId) -> bool {
        self.rings
            .get_mut(&body_id)
            .is_some_and(RecallHistoryRing::begin_recall)
    }

    /// Cancel Recall on `body_id`, applying the chosen velocity behavior directly to `world`.
    pub fn cancel_recall(
        &mut self,
        body_id: NodeId,
        world: &mut PhysicsWorldState,
        behavior: RecallCancelBehavior,
    ) -> Option<RecallCancelOutcome> {
        let outcome = self.rings.get_mut(&body_id)?.cancel_recall(behavior)?;
        if let Some(body) = world.get_body_mut(body_id) {
            body.position = outcome.final_pose.position;
            body.velocity = outcome.output_velocity;
            body.angular_velocity = outcome.output_angular_velocity;
            body.grounded = false;
        }
        Some(outcome)
    }

    /// Advance `world` by `dt` seconds:
    /// - Props in `RecallMode::Rewinding` step backward 1 tick along their exact recorded trajectory.
    /// - All other props integrate forward under gravity/ground collisions and record into their rings.
    pub fn step(&mut self, world: &mut PhysicsWorldState, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        self.world_tick += 1;
        world.time_elapsed += dt;
        let gravity = world.gravity;
        let tick = self.world_tick;

        for body in &mut world.bodies {
            let ring = self.rings.entry(body.id).or_default();
            if ring.mode() == RecallMode::Rewinding {
                if let Some(sample) = ring.step_rewind() {
                    body.position = sample.position;
                    body.velocity = -sample.velocity;
                    body.angular_velocity = -sample.angular_velocity;
                } else {
                    body.velocity = Vec3::ZERO;
                    body.angular_velocity = Vec3::ZERO;
                }
                continue;
            }

            if !body.grounded {
                body.velocity += gravity * dt;
            }
            body.position += body.velocity * dt;

            let bottom = body.position.y - body.collider.bottom_offset();
            if bottom <= 0.0 {
                body.position.y = body.collider.bottom_offset();
                if body.velocity.y < 0.0 {
                    let bounce = -body.velocity.y * body.restitution;
                    if bounce < 0.2 {
                        body.velocity.y = 0.0;
                        body.grounded = true;
                    } else {
                        body.velocity.y = bounce;
                        body.grounded = false;
                    }
                }
            } else if bottom > 0.05 {
                body.grounded = false;
            }

            ring.record(
                tick,
                body.position,
                Quat::IDENTITY,
                body.velocity,
                body.angular_velocity,
            );
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Collider3D;

    fn nid(idx: u32) -> NodeId {
        NodeId::new(idx, 1).unwrap()
    }

    #[test]
    fn fire_on_dry_grass_and_wood_spreads_and_spawns_thermal_updraft_for_gliders() {
        let mut grid = ChemistryGrid::new(1.0);
        let solver = ElementalInteractionSolver::default();

        let grass = CellCoord::new(0, 0, 0);
        let wood = CellCoord::new(1, 0, 0);
        grid.set_cell(grass, ChemistryMaterial::DryGrass);
        grid.set_cell(wood, ChemistryMaterial::Wood);

        let ev = solver.apply_element(&mut grid, grass, Element::Fire, 1.0);
        assert!(
            ev.iter()
                .any(|e| matches!(e, ChemistryEvent::Ignited { cell, .. } if *cell == grass))
        );
        assert!(
            !grid.thermal_updrafts.is_empty(),
            "burning dry grass must spawn ThermalUpdraft"
        );

        // Advance simulation -> fire spreads from DryGrass to adjacent Wood
        let mut spread_to_wood = false;
        for _ in 0..40 {
            let step_ev = solver.step(&mut grid, 0.05);
            if step_ev
                .iter()
                .any(|e| matches!(e, ChemistryEvent::FireSpread { to, .. } if *to == wood))
            {
                spread_to_wood = true;
                break;
            }
        }
        assert!(
            spread_to_wood,
            "fire should spread from dry grass to adjacent wood"
        );
        assert!(grid.get_cell(wood).unwrap().burning);

        // Verify ThermalUpdraft boosts glider upward velocity
        let mut glider = PhysicsBody3D::new(
            nid(1),
            Vec3::new(0.8, 3.0, 0.5),
            Collider3D::Sphere { radius: 0.4 },
        );
        glider.velocity = Vec3::new(4.0, -1.0, 0.0);
        for _ in 0..10 {
            grid.apply_updraft_to_body(&mut glider, 0.05);
        }
        assert!(
            glider.velocity.y > 0.5,
            "ThermalUpdraft must boost glider upward velocity, got {}",
            glider.velocity.y
        );

        // Water douses fire and clears updraft
        let douse_ev = solver.apply_element(&mut grid, grass, Element::Water, 1.0);
        assert!(
            douse_ev
                .iter()
                .any(|e| matches!(e, ChemistryEvent::Doused { cell } if *cell == grass))
        );
        assert!(!grid.get_cell(grass).unwrap().burning);
        assert!((grid.get_cell(grass).unwrap().wetness - 1.0).abs() < 1e-5);
    }

    #[test]
    fn electricity_in_water_and_wet_metal_spawns_shock_dome_and_ice_freezes_and_melts() {
        let mut grid = ChemistryGrid::new(1.0);
        let solver = ElementalInteractionSolver::default();

        // Water pool + wet metal plate
        let water_a = CellCoord::new(0, 0, 0);
        let water_b = CellCoord::new(1, 0, 0);
        let metal = CellCoord::new(2, 0, 0);
        grid.set_cell(water_a, ChemistryMaterial::Water);
        grid.set_cell(water_b, ChemistryMaterial::Water);
        grid.set_cell(metal, ChemistryMaterial::Metal);
        let _ = solver.apply_element(&mut grid, metal, Element::Water, 1.0);
        assert!(grid.get_cell(metal).unwrap().wetness > 0.5);

        // Electricity in water / wet metal -> ElectricShockDome AoE
        let shock_ev = solver.apply_element(&mut grid, water_a, Element::Electricity, 2.0);
        assert!(
            shock_ev
                .iter()
                .any(|e| matches!(e, ChemistryEvent::ElectricShockDomeSpawned { .. }))
        );
        assert!(!grid.shock_domes.is_empty());
        assert!(
            grid.sample_shock_at(grid.cell_center(metal) + Vec3::new(0.5, 0.0, 0.0)) > 0.0,
            "ElectricShockDome must conduct and expand across water and wet metal"
        );

        // Ice on Water -> spawns solid FrozenIcePlatform
        let freeze_ev = solver.apply_element(&mut grid, water_b, Element::Ice, 1.0);
        assert!(freeze_ev
            .iter()
            .any(|e| matches!(e, ChemistryEvent::FrozenIcePlatformSpawned { cell, .. } if *cell == water_b)));
        assert_eq!(
            grid.get_cell(water_b).unwrap().material,
            ChemistryMaterial::Ice
        );
        assert!(grid.ice_platforms.contains_key(&water_b));
        assert_eq!(grid.solid_ice_aabbs().len(), 1);

        // Fire melts Ice back to Water and removes FrozenIcePlatform
        let melt_ev = solver.apply_element(&mut grid, water_b, Element::Fire, 1.2);
        assert!(
            melt_ev
                .iter()
                .any(|e| matches!(e, ChemistryEvent::IceMelted { cell } if *cell == water_b))
        );
        assert_eq!(
            grid.get_cell(water_b).unwrap().material,
            ChemistryMaterial::Water
        );
        assert!(!grid.ice_platforms.contains_key(&water_b));
    }

    #[test]
    fn weld_assembly_graph_computes_composite_com_and_breaks_overloaded_joints() {
        let mut graph = WeldAssemblyGraph::new();
        let a = nid(10);
        let b = nid(11);
        let c = nid(12);

        graph.register_body(WeldBodySpec::new(a, 10.0, Vec3::ZERO));
        graph.register_body(WeldBodySpec::new(b, 10.0, Vec3::new(4.0, 0.0, 0.0)));
        graph.register_body(WeldBodySpec::new(c, 20.0, Vec3::new(4.0, 4.0, 0.0)));

        let j_ab = graph
            .attach(a, b, Vec3::new(4.0, 0.0, 0.0), Quat::IDENTITY, 50.0)
            .unwrap();
        let j_bc = graph
            .attach(b, c, Vec3::new(0.0, 4.0, 0.0), Quat::IDENTITY, 120.0)
            .unwrap();

        let props = graph.compute_composite_properties(a).unwrap();
        assert_eq!(props.member_count, 3);
        assert!((props.total_mass - 40.0).abs() < 1e-5);
        // CoM = (10*(0,0,0) + 10*(4,0,0) + 20*(4,4,0)) / 40 = (3.0, 2.0, 0.0)
        assert!((props.center_of_mass - Vec3::new(3.0, 2.0, 0.0)).length() < 1e-4);
        assert!(props.inertia_tensor.x_axis.x > 0.0);

        // Apply impact of 80 N*s on B: breaks j_ab (threshold 50) while preserving j_bc (threshold 120)!
        let broken = graph.apply_impact_impulse(b, Vec3::new(80.0, 0.0, 0.0));
        assert_eq!(broken.len(), 1);
        assert_eq!(broken[0].joint_id, j_ab);
        assert_eq!(graph.joints().len(), 1);
        assert_eq!(graph.joints()[0].joint_id, j_bc);

        let comp_a = graph.connected_component(a);
        let comp_b = graph.connected_component(b);
        assert_eq!(comp_a, vec![a]);
        assert_eq!(comp_b, vec![b, c]);

        let props_bc = graph.compute_composite_properties(b).unwrap();
        assert!((props_bc.total_mass - 30.0).abs() < 1e-5);
    }

    #[test]
    fn recall_history_ring_1800_ticks_and_per_object_rewind_while_world_advances() {
        // 1. Verify exact 1,800-tick circular ring wraparound
        let mut ring = RecallHistoryRing::new();
        assert_eq!(ring.capacity(), 1800);
        for t in 0..2000_u64 {
            ring.record(
                t,
                Vec3::new(t as f32, 0.0, 0.0),
                Quat::IDENTITY,
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::ZERO,
            );
        }
        assert_eq!(ring.len(), 1800);
        assert_eq!(ring.oldest().unwrap().tick, 200);
        assert_eq!(ring.latest().unwrap().tick, 1999);

        // 2. Per-object rewind in PhysicsWorldState while another body advances normally
        let mut world = PhysicsWorldState::new();
        let prop_a = nid(100);
        let prop_b = nid(101);

        let mut body_a = PhysicsBody3D::new(
            prop_a,
            Vec3::new(0.0, 2.0, 0.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        body_a.velocity = Vec3::new(6.0, 0.0, 0.0);
        let mut body_b = PhysicsBody3D::new(
            prop_b,
            Vec3::new(0.0, 1.0, 5.0),
            Collider3D::Sphere { radius: 0.5 },
        );
        body_b.velocity = Vec3::new(4.0, 0.0, 0.0);
        body_b.grounded = true;
        world.add_body(body_a);
        world.add_body(body_b);

        let mut coord = RecallWorldCoordinator::new();
        let dt = 1.0 / 60.0;
        let mut recorded_a_positions = Vec::new();
        for _ in 0..30 {
            coord.step(&mut world, dt);
            recorded_a_positions.push(world.get_body(prop_a).unwrap().position);
        }

        let b_pos_before_recall = world.get_body(prop_b).unwrap().position;
        assert!(coord.begin_recall(prop_a));

        // Step 10 ticks: prop_a rewinds exact recorded poses backward, prop_b moves forward normally!
        for step_idx in 1..=10 {
            coord.step(&mut world, dt);
            let expected_a = recorded_a_positions[recorded_a_positions.len() - 1 - step_idx];
            let actual_a = world.get_body(prop_a).unwrap().position;
            assert!(
                (actual_a - expected_a).length() < 1e-5,
                "tick {step_idx} rewind mismatch: {actual_a:?} vs {expected_a:?}"
            );
        }
        let b_pos_after_recall = world.get_body(prop_b).unwrap().position;
        assert!(
            b_pos_after_recall.x > b_pos_before_recall.x + 0.5,
            "non-recalled prop_b must continue advancing forward"
        );

        // Cancel Recall restoring recorded forward velocity
        let outcome = coord
            .cancel_recall(
                prop_a,
                &mut world,
                RecallCancelBehavior::RestoreRecordedVelocity,
            )
            .unwrap();
        assert!(outcome.output_velocity.x > 5.0);
        assert!(
            (world.get_body(prop_a).unwrap().velocity.x - outcome.output_velocity.x).abs() < 1e-5
        );

        // Also test ZeroVelocity cancel policy
        assert!(coord.begin_recall(prop_a));
        coord.step(&mut world, dt);
        let zero_outcome = coord
            .cancel_recall(prop_a, &mut world, RecallCancelBehavior::ZeroVelocity)
            .unwrap();
        assert_eq!(zero_outcome.output_velocity, Vec3::ZERO);
        assert_eq!(world.get_body(prop_a).unwrap().velocity, Vec3::ZERO);
    }

    #[test]
    fn wind_fans_fire_and_weld_metal_conducts_electricity_into_shock_dome() {
        let mut grid = ChemistryGrid::new(1.0);
        let solver = ElementalInteractionSolver::default();

        // Burning wood + Wind accelerates spread downwind
        let fire_cell = CellCoord::new(0, 0, 0);
        let downwind_grass = CellCoord::new(1, 0, 0);
        let upwind_grass = CellCoord::new(-1, 0, 0);
        grid.set_cell(fire_cell, ChemistryMaterial::Wood);
        grid.set_cell(downwind_grass, ChemistryMaterial::DryGrass);
        grid.set_cell(upwind_grass, ChemistryMaterial::DryGrass);

        let _ = solver.apply_element(&mut grid, fire_cell, Element::Fire, 1.0);
        let _ = solver.apply_wind(&mut grid, Vec3::ZERO, Vec3::X, 10.0, 4.0);
        let _ = solver.step(&mut grid, 0.45);
        assert!(
            grid.get_cell(downwind_grass).unwrap().temperature_c
                > grid.get_cell(upwind_grass).unwrap().temperature_c,
            "downwind flammable cell must heat faster than upwind cell"
        );

        // Ultrahand metal assembly conducts electricity across welded bodies
        let mut graph = WeldAssemblyGraph::new();
        let m1 = nid(201);
        let m2 = nid(202);
        let mut s1 = WeldBodySpec::new(m1, 5.0, Vec3::new(10.5, 0.5, 0.5));
        s1.material = ChemistryMaterial::Metal;
        let mut s2 = WeldBodySpec::new(m2, 5.0, Vec3::new(12.5, 0.5, 0.5));
        s2.material = ChemistryMaterial::Metal;
        graph.register_body(s1);
        graph.register_body(s2);
        let _ = graph.attach_at_current_poses(m1, m2, 200.0).unwrap();

        let events = solver.propagate_weld_conductivity(&mut grid, &graph, m1, 2.0);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ChemistryEvent::ElectricShockDomeSpawned { .. }))
        );
        assert!(grid.sample_shock_at(Vec3::new(12.5, 0.5, 0.5)) > 0.0);
    }

    #[test]
    fn chemistry_feel_spec_knobs_roundtrip() {
        let mut solver = ElementalInteractionSolver::default();
        let knobs = solver.to_feel_spec_knobs();
        assert_eq!(knobs.len(), 3);
        assert!(solver.apply_feel_spec_knob("chemistry.shock_max_radius", 16.0));
        assert!((solver.shock_max_radius - 16.0).abs() < 1e-5);
        assert!(!solver.apply_feel_spec_knob("chemistry.nonexistent", 1.0));
    }
}
