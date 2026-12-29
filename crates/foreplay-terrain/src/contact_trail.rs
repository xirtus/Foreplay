// SPDX-License-Identifier: MPL-2.0

//! Sparse, world-space deformation and material transfer from ground contact.
//! The support ID identifies a committed surface independently of any camera
//! window. The owner of each support is responsible for simulation tick order,
//! event deduplication, and any handoff to downstream hydrology.

pub mod emitters;
pub mod granular_snow;
pub mod transfer;
pub mod window;

use std::collections::BTreeMap;

use bevy_math::Vec2;
use granular_snow::{GranularProfile, GranularSnowContact};
use serde::{Deserialize, Serialize};
use thiserror::Error;

const CHECKPOINT_VERSION: u32 = 1;
const TILE_SIDE: i32 = 32;
const MAX_CELL_COORD: i32 = 2_097_152;
const MAX_CELLS: usize = 1_048_576;
const MAX_STAMP_CELLS: usize = 16_384;
const HEIGHT_UNITS_M: f64 = 10_000.0;
const WATER_UNITS_M: f64 = 1_000_000_000_000.0;
const DEPTH_LIMIT: u16 = 2_000;
const SNOW_DEPTH_LIMIT: u16 = 6_400;
const RIM_LIMIT: u16 = 650;
const PROFILE_RADIUS: f32 = 1.55;
const BOOT_TREAD_MAX_PITCH_M: f32 = 0.018;
const ADJACENT: [[i32; 2]; 4] = [[-1, 0], [0, -1], [0, 1], [1, 0]];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactTrailConfig {
    pub cell_size_m: f32,
    pub max_cells: usize,
}

impl Default for ContactTrailConfig {
    fn default() -> Self {
        Self {
            cell_size_m: 0.04,
            max_cells: 262_144,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrailMaterial {
    Snow,
    Sand,
    Mud,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactKind {
    Boot,
    Tire,
    Slide,
}

/// Measured ground contact for one fixed-step update. The segment may have zero
/// length for a boot plant. Direction controls the axes of the swept footprint.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactStamp {
    pub support_id: u64,
    pub start_xz_m: [f32; 2],
    pub end_xz_m: [f32; 2],
    pub direction_xz: [f32; 2],
    pub half_length_m: f32,
    pub half_width_m: f32,
    pub load_n: f32,
    pub slip_work_j: f32,
    pub kind: ContactKind,
    pub material: TrailMaterial,
    pub wetness: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrailSample {
    pub depth_m: f32,
    pub rim_m: f32,
    pub compaction: f32,
    pub shear: f32,
    pub pigment: f32,
    pub water_depth_m: f32,
}

impl TrailSample {
    fn from_channels(
        [depth_m, rim_m, compaction, shear, pigment, water_depth_m]: [f32; 6],
    ) -> Self {
        Self {
            depth_m,
            rim_m,
            compaction,
            shear,
            pigment,
            water_depth_m,
        }
    }

    pub fn height_delta_m(self) -> f32 {
        self.rim_m - self.depth_m
    }

    /// Response relative to an unmarked sample on the same support. The caller
    /// retains ownership of baseline material friction and existing wetness.
    pub fn grip_multiplier(self, material: TrailMaterial, base_wetness: f32) -> f32 {
        let wetness = if base_wetness.is_finite() {
            base_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let water = (self.water_depth_m / 0.022).clamp(0.0, 1.0);
        let change = match material {
            TrailMaterial::Snow => {
                0.08 * self.compaction - (0.14 + wetness * 0.17) * self.shear - 0.22 * water
            }
            TrailMaterial::Sand => 0.22 * self.compaction - 0.12 * self.shear - 0.18 * water,
            TrailMaterial::Mud => {
                0.12 * self.compaction * (1.0 - wetness)
                    - (0.24 + wetness * 0.18) * self.shear
                    - 0.32 * water
            }
        };
        (1.0 + change).clamp(0.30, 1.25)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct StampReceipt {
    pub changed_cells: usize,
    /// Volume removed by cutting the rut and flattening any prior rim.
    pub excavated_m3: f64,
    pub rim_added_m3: f64,
    /// Volume compacted in place or shifted out of the represented surface.
    pub compacted_or_exported_m3: f64,
    /// Water displaced when an added rim reduces local depression capacity.
    pub displaced_water_m3: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrailRain {
    /// Depth added per marked cell in this update. The caller applies time.
    pub rainfall_m: f64,
    pub infiltration_m: f64,
    pub evaporation_m: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct TrailWaterReceipt {
    pub active_cells: usize,
    pub previous_storage_m3: f64,
    pub rainfall_m3: f64,
    pub infiltrated_m3: f64,
    pub evaporated_m3: f64,
    pub neighbor_transfer_m3: f64,
    pub runoff_m3: f64,
    pub stored_m3: f64,
}

/// A water volume leaving the sparse trail field. The scene owns the downstream route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailRunoff {
    pub position_xz_m: [f32; 2],
    pub head_y_m: f32,
    pub volume_m3: f64,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TrailError {
    #[error("invalid contact trail cell size or budget")]
    InvalidConfig,
    #[error("invalid contact stamp position, orientation, dimensions, load, work, or wetness")]
    InvalidStamp,
    #[error("contact trail stamp or field exceeds its cell budget")]
    Budget,
    #[error("invalid rain, infiltration, or evaporation depth")]
    InvalidRain,
    #[error("unsupported or invalid contact trail checkpoint")]
    InvalidCheckpoint,
}

/// A tile is an addressing boundary, independent of render clipmap placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CellKey {
    support_id: u64,
    tile_xz: [i32; 2],
    local_xz: [u8; 2],
}

impl CellKey {
    fn support_range(support_id: u64) -> std::ops::RangeInclusive<Self> {
        Self {
            support_id,
            tile_xz: [i32::MIN; 2],
            local_xz: [0; 2],
        }..=Self {
            support_id,
            tile_xz: [i32::MAX; 2],
            local_xz: [u8::MAX; 2],
        }
    }

    fn new(support_id: u64, grid: [i32; 2]) -> Self {
        Self {
            support_id,
            tile_xz: grid.map(|axis| axis.div_euclid(TILE_SIDE)),
            local_xz: grid.map(|axis| axis.rem_euclid(TILE_SIDE) as u8),
        }
    }

    fn valid(self) -> bool {
        self.tile_xz.iter().zip(self.local_xz).all(|(&tile, cell)| {
            i32::from(cell) < TILE_SIDE
                && (i64::from(tile) * i64::from(TILE_SIDE) + i64::from(cell)).abs()
                    <= i64::from(MAX_CELL_COORD)
        })
    }

    fn grid(self) -> [i32; 2] {
        std::array::from_fn(|axis| self.tile_xz[axis] * TILE_SIDE + i32::from(self.local_xz[axis]))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrailCell {
    depth: u16,
    rim: u16,
    compaction: u16,
    shear: u16,
    pigment: u16,
    water: u64,
    #[serde(default, skip_serializing_if = "clear_residue")]
    residue_nl: [u32; 3],
}

fn clear_residue(v: &[u32; 3]) -> bool {
    *v == [0; 3]
}

impl TrailCell {
    fn capacity(self) -> u64 {
        u64::from(self.depth.saturating_sub(self.rim)) * 100_000_000
    }

    fn has_contact(self) -> bool {
        self.depth != 0 || self.compaction != 0 || self.shear != 0 || self.pigment != 0
    }

    fn valid(self) -> bool {
        self != Self::default()
            && self.depth <= SNOW_DEPTH_LIMIT
            && self.rim <= RIM_LIMIT
            && self.water <= self.capacity()
    }

    fn channels(self) -> [f32; 6] {
        [
            f32::from(self.depth) / HEIGHT_UNITS_M as f32,
            f32::from(self.rim) / HEIGHT_UNITS_M as f32,
            f32::from(self.compaction) / f32::from(u16::MAX),
            f32::from(self.shear) / f32::from(u16::MAX),
            f32::from(self.pigment) / f32::from(u16::MAX),
            (self.water as f64 / WATER_UNITS_M) as f32,
        ]
    }
}

/// Serialize this canonical checkpoint with the scene or persistent support.
/// The camera window and its cache are disposable and excluded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactTrailCheckpoint {
    version: u32,
    config: ContactTrailConfig,
    cells: Vec<(CellKey, TrailCell)>,
}

/// Compact lossless encoding for size-bounded save slots. Grid coordinates
/// are absolute cell addresses and preserve the canonical checkpoint order.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackedContactTrailCheckpoint {
    version: u32,
    config: ContactTrailConfig,
    cells: Vec<PackedCell>,
}

#[derive(Debug, Serialize, Deserialize)]
struct PackedCell(
    u64,
    [i32; 2],
    [u16; 5],
    u64,
    #[serde(default, skip_serializing_if = "clear_residue")] [u32; 3],
);

impl ContactTrailCheckpoint {
    pub fn packed(&self) -> PackedContactTrailCheckpoint {
        PackedContactTrailCheckpoint {
            version: self.version,
            config: self.config,
            cells: self
                .cells
                .iter()
                .map(|(key, cell)| {
                    PackedCell(
                        key.support_id,
                        key.grid(),
                        [
                            cell.depth,
                            cell.rim,
                            cell.compaction,
                            cell.shear,
                            cell.pigment,
                        ],
                        cell.water,
                        cell.residue_nl,
                    )
                })
                .collect(),
        }
    }
}

impl PackedContactTrailCheckpoint {
    pub fn expand(self) -> ContactTrailCheckpoint {
        ContactTrailCheckpoint {
            version: self.version,
            config: self.config,
            cells: self
                .cells
                .into_iter()
                .map(
                    |PackedCell(
                        support_id,
                        grid,
                        [depth, rim, compaction, shear, pigment],
                        water,
                        residue_nl,
                    )| {
                        (
                            CellKey::new(support_id, grid),
                            TrailCell {
                                depth,
                                rim,
                                compaction,
                                shear,
                                pigment,
                                water,
                                residue_nl,
                            },
                        )
                    },
                )
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContactTrail {
    config: ContactTrailConfig,
    cells: BTreeMap<CellKey, TrailCell>,
}

struct StampCell {
    key: CellKey,
    before: TrailCell,
    after: TrailCell,
    rim_weight: f32,
    contact_weight: f32,
}

impl ContactTrail {
    pub fn new(config: ContactTrailConfig) -> Result<Self, TrailError> {
        if !(0.01..=1.0).contains(&config.cell_size_m)
            || !(1..=MAX_CELLS).contains(&config.max_cells)
        {
            return Err(TrailError::InvalidConfig);
        }
        Ok(Self {
            config,
            cells: BTreeMap::new(),
        })
    }

    pub fn config(&self) -> ContactTrailConfig {
        self.config
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Drop the marks on a support whose physical material has gone away.
    pub fn clear_support(&mut self, support_id: u64) {
        let keys: Vec<_> = self
            .cells
            .range(CellKey::support_range(support_id))
            .map(|(&key, _)| key)
            .collect();
        for key in keys {
            self.cells.remove(&key);
        }
    }

    /// Change the sparse-field budget while retaining every committed cell.
    pub fn set_cell_budget(&mut self, max_cells: usize) -> Result<(), TrailError> {
        if !(self.cells.len().max(1)..=MAX_CELLS).contains(&max_cells) {
            return Err(TrailError::InvalidConfig);
        }
        self.config.max_cells = max_cells;
        Ok(())
    }

    /// Exact stored cells at their world-space centers, including berms.
    pub fn cells(&self, support_id: u64) -> impl Iterator<Item = ([f32; 2], TrailSample)> + '_ {
        self.cells
            .range(CellKey::support_range(support_id))
            .map(|(key, cell)| {
                (
                    key.grid()
                        .map(|axis| (axis as f32 + 0.5) * self.config.cell_size_m),
                    TrailSample::from_channels(cell.channels()),
                )
            })
    }

    pub fn checkpoint(&self) -> ContactTrailCheckpoint {
        ContactTrailCheckpoint {
            version: CHECKPOINT_VERSION,
            config: self.config,
            cells: self
                .cells
                .iter()
                .map(|(&key, &value)| (key, value))
                .collect(),
        }
    }

    pub fn restore(checkpoint: ContactTrailCheckpoint) -> Result<Self, TrailError> {
        let mut trail = Self::new(checkpoint.config).map_err(|_| TrailError::InvalidCheckpoint)?;
        if checkpoint.version != CHECKPOINT_VERSION
            || checkpoint.cells.len() > trail.config.max_cells
            || !checkpoint
                .cells
                .windows(2)
                .all(|pair| pair[0].0 < pair[1].0)
        {
            return Err(TrailError::InvalidCheckpoint);
        }

        for (key, cell) in checkpoint.cells {
            if !key.valid() || !cell.valid() {
                return Err(TrailError::InvalidCheckpoint);
            }
            trail.cells.insert(key, cell);
        }
        Ok(trail)
    }

    /// Bilinear reconstruction at the same world-space cell centers on every
    /// tile. An absent support or unmarked cell contributes zero.
    pub fn sample(&self, support_id: u64, xz: [f32; 2]) -> TrailSample {
        TrailSample::from_channels(self.interpolate(support_id, xz, TrailCell::channels))
    }

    fn interpolate<const N: usize>(
        &self,
        support_id: u64,
        xz: [f32; 2],
        channels: impl Fn(TrailCell) -> [f32; N],
    ) -> [f32; N] {
        let point = Vec2::from_array(xz) / self.config.cell_size_m - Vec2::splat(0.5);
        if !point.is_finite() || point.abs().max_element() > MAX_CELL_COORD as f32 + 1.0 {
            return [0.0; N];
        }

        let base = point.floor();
        let frac = point - base;
        let mut result = [0.0; N];
        for z in 0..=1 {
            let weight_z = if z == 0 { 1.0 - frac.y } else { frac.y };
            for x in 0..=1 {
                let weight_x = if x == 0 { 1.0 - frac.x } else { frac.x };
                let key = CellKey::new(support_id, [base.x as i32 + x, base.y as i32 + z]);
                if let Some(cell) = self.cells.get(&key) {
                    for (out, value) in result.iter_mut().zip(channels(*cell)) {
                        *out += value * weight_z * weight_x;
                    }
                }
            }
        }
        result
    }

    pub fn apply_stamp(&mut self, stamp: ContactStamp) -> Result<StampReceipt, TrailError> {
        self.apply_stamp_profile(stamp, None, None, None)
    }

    /// The support solver can supply an unloaded residual cut in meters.
    /// The ordinary outsole, berm and displaced-water accounting still apply.
    pub fn apply_stamp_with_cut(
        &mut self,
        stamp: ContactStamp,
        cut_m: f32,
    ) -> Result<StampReceipt, TrailError> {
        if !cut_m.is_finite() || cut_m < 0.0 {
            return Err(TrailError::InvalidStamp);
        }
        self.apply_stamp_profile(stamp, Some(cut_m), None, None)
    }

    /// Cut and redistribute snow in the stamped neighborhood. The receipt
    /// accounts for excavated volume and berm deposition in the contact field.
    pub fn apply_granular_snow_stamp(
        &mut self,
        stamp: ContactStamp,
        profile: GranularSnowContact,
    ) -> Result<StampReceipt, TrailError> {
        profile.validate()?;
        if stamp.material != TrailMaterial::Snow {
            return Err(TrailError::InvalidStamp);
        }
        self.apply_stamp_profile(stamp, Some(profile.cut_depth_m), Some(profile), None)
    }

    fn apply_stamp_profile(
        &mut self,
        stamp: ContactStamp,
        cut_m: Option<f32>,
        snow: Option<GranularSnowContact>,
        exchange: Option<&mut transfer::Exchange>,
    ) -> Result<StampReceipt, TrailError> {
        let footprint = Footprint::new(&stamp, self.config.cell_size_m)?;
        if stamp.load_n == 0.0 && stamp.slip_work_j == 0.0 {
            return Ok(StampReceipt::default());
        }
        let depth_limit = if snow.is_some() {
            SNOW_DEPTH_LIMIT
        } else {
            DEPTH_LIMIT
        };
        let mut response = MaterialResponse::new(&stamp);
        if let Some(cut_m) = cut_m {
            response.depth_units = (cut_m * HEIGHT_UNITS_M as f32).min(f32::from(depth_limit));
        }
        let snow = snow.map(|contact| GranularProfile::new(contact, &stamp, &footprint));
        if let Some(snow) = &snow {
            response.rim_share = snow.rim_share;
        }
        let resolved_boot = stamp.kind == ContactKind::Boot
            && self.config.cell_size_m <= BOOT_TREAD_MAX_PITCH_M
            && footprint.segment.length_squared() <= 1.0e-10;
        let resolved_snow_tire = snow.is_some()
            && stamp.kind == ContactKind::Tire
            && self.config.cell_size_m <= BOOT_TREAD_MAX_PITCH_M;
        let mut cells = Vec::new();
        let mut excavated = 0;
        let mut rim_weights = 0.0_f64;

        for z in footprint.min[1]..=footprint.max[1] {
            for x in footprint.min[0]..=footprint.max[0] {
                let key = CellKey::new(stamp.support_id, [x, z]);
                let center =
                    (Vec2::new(x as f32, z as f32) + Vec2::splat(0.5)) * self.config.cell_size_m;
                let local = footprint.local(center);
                let distance = if resolved_boot {
                    boot_outsole_distance(local)
                } else {
                    footprint.normalized_distance(local)
                };
                let distance = snow
                    .as_ref()
                    .map_or(distance, |snow| snow.perturb_distance(center, distance));
                if distance >= PROFILE_RADIUS {
                    continue;
                }

                let before = self.cells.get(&key).copied().unwrap_or_default();
                let mut after = before;
                let mut rim_weight = 0.0;
                let mut contact_weight = 0.0;
                if distance < 1.0 {
                    let weight = if resolved_boot {
                        boot_tread_pressure(local, distance)
                    } else {
                        (libm::expf(-2.0 * distance * distance) - 0.135_335_28) / 0.864_664_73
                    };
                    let weight = if resolved_snow_tire {
                        // Shoulder blocks alternate across a narrow center rib. World
                        // distance preserves the phase across adjoining sweeps.
                        let row = center.dot(footprint.direction) / 0.065 - local.y.abs() * 0.24
                            + if local.y > 0.0 { 0.25 } else { 0.0 };
                        let block = ((0.40 - (row - row.round()).abs()) * 6.0).clamp(0.0, 1.0);
                        let rib = ((0.20 - local.y.abs()) * 9.0).clamp(0.0, 1.0);
                        weight * (0.56 + 0.44 * block.max(rib))
                    } else {
                        weight
                    };
                    let weight = snow
                        .as_ref()
                        .map_or(weight, |snow| snow.cut_weight(center, weight));
                    contact_weight = weight;
                    let cut = (response.depth_units * weight).round() as u16;
                    let from_rim = cut.min(after.rim);
                    after.rim -= from_rim;
                    let from_ground = (cut - from_rim).min(depth_limit.saturating_sub(after.depth));
                    after.depth += from_ground;
                    excavated += u64::from(from_rim) + u64::from(from_ground);

                    after.compaction = blend_units(after.compaction, response.compaction * weight);
                    after.shear = blend_units(after.shear, response.shear * weight);
                    after.pigment = blend_units(after.pigment, response.pigment * weight);
                } else {
                    let r = (distance - 1.0) / (PROFILE_RADIUS - 1.0);
                    rim_weight = snow.as_ref().map_or(4.0 * r * (1.0 - r), |snow| {
                        snow.rim_weight(&footprint, local, center, r)
                    });
                    rim_weights += f64::from(rim_weight);
                }
                cells.push(StampCell {
                    key,
                    before,
                    after,
                    rim_weight,
                    contact_weight,
                });
            }
        }

        let rim_budget = (excavated as f64 * response.rim_share).floor() as u64;
        let mut cumulative_weight = 0.0;
        let mut assigned = 0;
        let mut rim_added = 0;
        for cell in &mut cells {
            if cell.rim_weight > 0.0 && rim_weights > 0.0 {
                cumulative_weight += f64::from(cell.rim_weight);
                let cumulative = ((cumulative_weight / rim_weights) * rim_budget as f64)
                    .round()
                    .clamp(0.0, rim_budget as f64) as u64;
                let add = cumulative
                    .saturating_sub(assigned)
                    .min(u64::from(RIM_LIMIT - cell.after.rim));
                cell.after.rim += add as u16;
                rim_added += add;
                assigned = cumulative;
            }
        }
        if let Some(snow) = &snow
            && rim_added > 0
        {
            snow.settle(&mut cells, &footprint, self.config.cell_size_m);
        }
        if let Some(exchange) = exchange {
            let exported_m3 = (excavated - rim_added) as f64 / HEIGHT_UNITS_M * self.cell_area();
            exchange.apply(&mut cells, exported_m3, stamp);
        }
        let mut water_displaced = 0;
        let mut new_cells = 0;
        let mut removed_cells = 0;
        let mut changed_cells = 0;
        for cell in &mut cells {
            let capacity = cell.after.capacity();
            water_displaced += cell.after.water.saturating_sub(capacity);
            cell.after.water = cell.after.water.min(capacity);
            if cell.before != cell.after {
                changed_cells += 1;
                new_cells += usize::from(cell.before == TrailCell::default());
                removed_cells += usize::from(cell.after == TrailCell::default());
            }
        }

        if self.cells.len() + new_cells - removed_cells > self.config.max_cells {
            return Err(TrailError::Budget);
        }
        for cell in cells {
            if cell.after != cell.before {
                if cell.after == TrailCell::default() {
                    self.cells.remove(&cell.key);
                } else {
                    self.cells.insert(cell.key, cell.after);
                }
            }
        }

        let area = self.cell_area();
        Ok(StampReceipt {
            changed_cells,
            excavated_m3: excavated as f64 / HEIGHT_UNITS_M * area,
            rim_added_m3: rim_added as f64 / HEIGHT_UNITS_M * area,
            compacted_or_exported_m3: (excavated - rim_added) as f64 / HEIGHT_UNITS_M * area,
            displaced_water_m3: water_displaced as f64 / WATER_UNITS_M * area,
        })
    }

    /// Local micro-runoff on the trail's active contact area. Storage is relative
    /// to an undisturbed, locally level bed. Overflow is offered to adjacent
    /// lower cells on the same support once, then handed off as accounted runoff.
    /// The surrounding terrain and regional flow remain externally owned.
    pub fn step_water(
        &mut self,
        support_id: u64,
        rain: TrailRain,
    ) -> Result<TrailWaterReceipt, TrailError> {
        self.step_water_internal(support_id, rain, None, |_| {})
    }

    /// Apply rain against a scene's undisturbed support elevation. Overflow
    /// prefers adjacent lower free surfaces, and the receiver can route the
    /// residual by its position and hydraulic head. Uneven weather can use
    /// independently owned supports.
    pub fn step_water_on_bed(
        &mut self,
        support_id: u64,
        rain: TrailRain,
        base_height: impl Fn([f32; 2]) -> f32,
        discharge: impl FnMut(TrailRunoff),
    ) -> Result<TrailWaterReceipt, TrailError> {
        self.step_water_internal(support_id, rain, Some(&base_height), discharge)
    }

    /// Fill an existing depression from a co-located liquid owner. The
    /// returned volume is the exact sparse-field credit to debit upstream.
    pub fn receive_water_at(
        &mut self,
        support_id: u64,
        xz_m: [f32; 2],
        base_height_m: f32,
        source_head_m: f32,
        available_m3: f64,
    ) -> f64 {
        if !xz_m.iter().all(|value| value.is_finite())
            || !base_height_m.is_finite()
            || !source_head_m.is_finite()
            || !available_m3.is_finite()
            || available_m3 <= 0.0
        {
            return 0.0;
        }
        let key = CellKey::new(
            support_id,
            xz_m.map(|value| (value / self.config.cell_size_m).floor() as i32),
        );
        let scale = self.cell_area() / WATER_UNITS_M;
        let Some(cell) = self.cells.get_mut(&key) else {
            return 0.0;
        };
        let [depth, rim, _, _, _, _] = cell.channels();
        let bottom = f64::from(base_height_m) + f64::from(rim) - f64::from(depth);
        let headroom = ((f64::from(source_head_m) - bottom) * WATER_UNITS_M) as u64;
        let retained = cell.water;
        let head_limit = headroom.min(cell.capacity());
        let available = (available_m3 / scale).floor() as u64;
        let added = head_limit.saturating_sub(retained).min(available);
        cell.water += added;
        added as f64 * scale
    }

    fn step_water_internal(
        &mut self,
        support_id: u64,
        rain: TrailRain,
        base_height: Option<&dyn Fn([f32; 2]) -> f32>,
        mut discharge: impl FnMut(TrailRunoff),
    ) -> Result<TrailWaterReceipt, TrailError> {
        let [rainfall, infiltration, evaporation] =
            [rain.rainfall_m, rain.infiltration_m, rain.evaporation_m];
        if ![rainfall, infiltration, evaporation]
            .iter()
            .all(|value| (0.0..=1.0).contains(value))
        {
            return Err(TrailError::InvalidRain);
        }
        let [rainfall, infiltration, evaporation] = [rainfall, infiltration, evaporation]
            .map(|value| (value * WATER_UNITS_M).round() as u64);

        let mut active_cells = 0;
        let mut prior = 0;
        let mut infiltrated = 0;
        let mut evaporated = 0;
        let mut stored = 0;
        let mut overflow = Vec::new();
        for (&key, cell) in self.cells.range_mut(CellKey::support_range(support_id)) {
            if !cell.has_contact() {
                continue;
            }
            active_cells += 1;
            prior += cell.water;
            let mut input = cell.water + rainfall;
            let seeped = input.min(infiltration);
            input -= seeped;
            let vapor = input.min(evaporation);
            input -= vapor;
            infiltrated += seeped;
            evaporated += vapor;

            cell.water = input.min(cell.capacity());
            stored += cell.water;
            let spill = input - cell.water;
            if spill > 0 {
                overflow.push((key, spill));
            }
        }

        let mut transferred = 0;
        let mut runoff = 0;
        let scale = self.cell_area() / WATER_UNITS_M;
        let center = |key: CellKey| {
            key.grid()
                .map(|i| (i as f32 + 0.5) * self.config.cell_size_m)
        };
        let free_surface = |cell: TrailCell, base: f32| {
            let [depth, rim, _, _, _, water] = cell.channels();
            base + rim - depth + water
        };
        for (key, mut spill) in overflow {
            let [x, z] = key.grid();
            let head =
                base_height.map(|height| free_surface(self.cells[&key], height(center(key))));
            let mut neighbors = ADJACENT.map(|[dx, dz]| {
                let key = CellKey::new(support_id, [x + dx, z + dz]);
                let rank = match (base_height, self.cells.get(&key)) {
                    (Some(height), Some(&cell)) => free_surface(cell, height(center(key))),
                    (Some(_), None) => f32::INFINITY,
                    (None, _) => f32::NEG_INFINITY,
                };
                (key, rank)
            });
            if base_height.is_some() {
                neighbors.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
            for (neighbor, level) in neighbors {
                if spill == 0 {
                    break;
                }
                let Some(receiver) = self.cells.get_mut(&neighbor) else {
                    continue;
                };
                let headroom = match head {
                    Some(head) if head.is_finite() && level.is_finite() && head > level => {
                        (f64::from(head - level) * WATER_UNITS_M).floor() as u64
                    }
                    Some(_) => 0,
                    None => u64::MAX,
                };
                let intake = (receiver.capacity() - receiver.water)
                    .min(spill)
                    .min(headroom);
                receiver.water += intake;
                spill -= intake;
                transferred += intake;
            }
            runoff += spill;
            if let Some(head_y_m) = head.filter(|_| spill > 0) {
                discharge(TrailRunoff {
                    position_xz_m: center(key),
                    head_y_m,
                    volume_m3: spill as f64 * scale,
                });
            }
        }
        stored += transferred;

        Ok(TrailWaterReceipt {
            active_cells,
            previous_storage_m3: prior as f64 * scale,
            rainfall_m3: active_cells as f64 * rainfall as f64 * scale,
            infiltrated_m3: infiltrated as f64 * scale,
            evaporated_m3: evaporated as f64 * scale,
            neighbor_transfer_m3: transferred as f64 * scale,
            runoff_m3: runoff as f64 * scale,
            stored_m3: stored as f64 * scale,
        })
    }

    fn cell_area(&self) -> f64 {
        f64::from(self.config.cell_size_m).powi(2)
    }
}

fn blend_units(previous: u16, impulse: f32) -> u16 {
    previous
        .saturating_add((f32::from(u16::MAX - previous) * impulse.clamp(0.0, 1.0)).round() as u16)
}

struct Footprint {
    start: Vec2,
    direction: Vec2,
    across: Vec2,
    length_m: f32,
    width_m: f32,
    segment: Vec2,
    min: [i32; 2],
    max: [i32; 2],
}

impl Footprint {
    fn new(stamp: &ContactStamp, pitch: f32) -> Result<Self, TrailError> {
        let start = Vec2::from_array(stamp.start_xz_m);
        let end = Vec2::from_array(stamp.end_xz_m);
        let direction = Vec2::from_array(stamp.direction_xz);
        let Some(unit) = direction.try_normalize() else {
            return Err(TrailError::InvalidStamp);
        };
        if !start.is_finite()
            || !end.is_finite()
            || !(0.01..=2.0).contains(&stamp.half_width_m)
            || !(0.01..=2.0).contains(&stamp.half_length_m)
            || !(0.0..=1_000_000.0).contains(&stamp.load_n)
            || !(0.0..=1_000_000.0).contains(&stamp.slip_work_j)
            || !(0.0..=1.0).contains(&stamp.wetness)
        {
            return Err(TrailError::InvalidStamp);
        }
        let across = unit.perp();
        let extent = unit.abs() * stamp.half_length_m + across.abs() * stamp.half_width_m;
        let min = ((start.min(end) - extent * PROFILE_RADIUS) / pitch).floor();
        let max = ((start.max(end) + extent * PROFILE_RADIUS) / pitch).floor();
        if min.abs().max_element().max(max.abs().max_element()) > MAX_CELL_COORD as f32 {
            return Err(TrailError::InvalidStamp);
        }
        let min = min.as_ivec2();
        let max = max.as_ivec2();
        let cells = max - min;
        if (i64::from(cells.x) + 1) * (i64::from(cells.y) + 1) > MAX_STAMP_CELLS as i64 {
            return Err(TrailError::Budget);
        }
        let displacement = end - start;
        let segment = Vec2::new(
            displacement.dot(unit) / stamp.half_length_m,
            displacement.dot(across) / stamp.half_width_m,
        );
        Ok(Self {
            start,
            direction: unit,
            across,
            length_m: stamp.half_length_m,
            width_m: stamp.half_width_m,
            segment,
            min: min.to_array(),
            max: max.to_array(),
        })
    }

    fn local(&self, point: Vec2) -> Vec2 {
        let offset = point - self.start;
        Vec2::new(
            offset.dot(self.direction) / self.length_m,
            offset.dot(self.across) / self.width_m,
        )
    }

    fn normalized_distance(&self, normalized: Vec2) -> f32 {
        self.offset_from_segment(normalized).length()
    }

    fn offset_from_segment(&self, normalized: Vec2) -> Vec2 {
        let segment_t = (normalized.dot(self.segment) / self.segment.length_squared().max(1.0e-10))
            .clamp(0.0, 1.0);
        normalized - self.segment * segment_t
    }
}

fn boot_outsole_distance(local: Vec2) -> f32 {
    let forefoot = ((local.x + 0.48) * 1.75).clamp(0.0, 1.0);
    let arch = (1.0 - (local.x + 0.29).abs() / 0.26).clamp(0.0, 1.0);
    let width = 0.88 + 0.10 * forefoot - 0.17 * arch;
    // A fourth-power contour rounds the heel and toe while leaving room for
    // the outside lugs. The narrow arch also shapes the displaced rim.
    let x2 = local.x * local.x;
    let y = local.y / width;
    let y2 = y * y;
    (x2 * x2 + y2 * y2).sqrt().sqrt()
}

/// Raised rubber lugs cut deeper grooves than the web between them. Offset the
/// rows toward the outer sole to give the deposited grooves a chevron instead
/// of placing repeated parallel stripes across every print.
fn boot_tread_pressure(local: Vec2, distance: f32) -> f32 {
    let across = local.y.abs();
    let lug_column =
        ((across - 0.07) * 7.5).clamp(0.0, 1.0) * ((0.91 - across) * 8.0).clamp(0.0, 1.0);
    let row_center = (local.x - 0.05 - 0.17 * (across - 0.47)) / 0.28;
    let line_distance = (row_center - row_center.round()).abs();
    let lug_row = ((0.39 - line_distance) / 0.17).clamp(0.0, 1.0);
    let edge = ((1.0 - distance) / 0.19).clamp(0.0, 1.0);
    let outsole = edge * edge * (3.0 - 2.0 * edge);
    (0.33 + 0.65 * lug_row * lug_column) * outsole
}

struct MaterialResponse {
    depth_units: f32,
    compaction: f32,
    shear: f32,
    pigment: f32,
    rim_share: f64,
}

impl MaterialResponse {
    fn new(stamp: &ContactStamp) -> Self {
        let (strength, max_depth_m, rim_share, body_pigment) = match stamp.material {
            TrailMaterial::Snow => (24_000.0, 0.084, 0.36, 0.13),
            TrailMaterial::Sand => (52_000.0, 0.040, 0.71, 0.22),
            TrailMaterial::Mud => (60_000.0, 0.037, 0.61, 0.63),
        };
        let area = std::f32::consts::PI * stamp.half_length_m * stamp.half_width_m;
        let pressure = stamp.load_n / area;
        let compression = pressure / (pressure + strength);
        let energy_scale = match stamp.kind {
            ContactKind::Boot => 45.0,
            ContactKind::Tire => 130.0,
            ContactKind::Slide => 250.0,
        };
        let shear = stamp.slip_work_j / (stamp.slip_work_j + energy_scale);
        let water_softening = match stamp.material {
            TrailMaterial::Snow => 0.80 + 0.20 * stamp.wetness,
            TrailMaterial::Sand => 1.00 - 0.33 * stamp.wetness,
            TrailMaterial::Mud => 0.48 + 0.72 * stamp.wetness,
        };
        let depth_m = max_depth_m * water_softening * (compression * 0.69 + shear * 0.31);
        Self {
            depth_units: depth_m * HEIGHT_UNITS_M as f32,
            compaction: compression * 0.43,
            shear: shear * (0.65 + 0.25 * stamp.wetness),
            pigment: body_pigment * (compression * 0.12 + shear * 0.62),
            rim_share,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_boot_lugs_cut_distinct_ribs_and_survive_the_checkpoint() {
        let pitch = 0.0125;
        let center = Vec2::splat(pitch * 0.5);
        let mut trail = ContactTrail::new(ContactTrailConfig {
            cell_size_m: pitch,
            ..Default::default()
        })
        .unwrap();
        let [lug, gap] = [0.05, 0.19]
            .map(|offset| (center + Vec2::new(0.151 * offset, 0.062 * 0.47)).to_array());
        for (support_id, material) in [TrailMaterial::Snow, TrailMaterial::Sand, TrailMaterial::Mud]
            .into_iter()
            .enumerate()
        {
            let support_id = support_id as u64;
            let result = trail
                .apply_stamp(ContactStamp {
                    support_id,
                    start_xz_m: center.to_array(),
                    end_xz_m: center.to_array(),
                    direction_xz: [1.0, 0.0],
                    half_length_m: 0.151,
                    half_width_m: 0.062,
                    load_n: 780.0,
                    slip_work_j: 0.0,
                    kind: ContactKind::Boot,
                    material,
                    wetness: 0.54,
                })
                .unwrap();
            assert!(
                trail.sample(support_id, lug).depth_m
                    > trail.sample(support_id, gap).depth_m + 0.001
            );
            assert!(result.rim_added_m3 > 0.0);
        }
        let checkpoint = trail.checkpoint();
        let restored = ContactTrail::restore(checkpoint.clone()).unwrap();
        assert_eq!(restored.checkpoint(), checkpoint);
    }

    fn tire_mark(support_id: u64, material: TrailMaterial) -> ContactStamp {
        ContactStamp {
            support_id,
            start_xz_m: [-1.65, 0.0],
            end_xz_m: [1.65, 0.0],
            direction_xz: [1.0, 0.0],
            half_length_m: 0.24,
            half_width_m: 0.16,
            load_n: 3400.0,
            slip_work_j: 420.0,
            kind: ContactKind::Tire,
            material,
            wetness: 0.72,
        }
    }

    #[test]
    fn swept_mark_crosses_tile_edges_and_replays_after_checkpoint() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let mark = tire_mark(17, TrailMaterial::Mud);
        let receipt = trail.apply_stamp(mark).unwrap();
        assert!(receipt.changed_cells > 50);
        assert!(receipt.rim_added_m3 > 0.0);
        assert!(
            (receipt.excavated_m3 - receipt.rim_added_m3 - receipt.compacted_or_exported_m3).abs()
                < 1.0e-12
        );

        for x in [-1.4, -1.28, -0.02, 0.02, 1.28, 1.4] {
            assert!(trail.sample(17, [x, 0.0]).depth_m > 0.012, "{x}");
        }
        assert_eq!(trail.sample(16, [0.0, 0.0]), TrailSample::default());
        assert_eq!(trail.sample(17, [0.0, 0.6]), TrailSample::default());

        let checkpoint = trail.checkpoint();
        let bytes = serde_json::to_vec(&checkpoint).unwrap();
        let mut restored = ContactTrail::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(restored.checkpoint(), checkpoint);
        assert_eq!(restored.cells(17).count(), restored.cell_count());
        assert_eq!(trail.apply_stamp(mark), restored.apply_stamp(mark));
        assert_eq!(trail.checkpoint(), restored.checkpoint());
    }

    #[test]
    fn rain_fills_deep_cells_from_shallow_edges_and_changes_contact() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let mark = tire_mark(19, TrailMaterial::Mud);
        trail.apply_stamp(mark).unwrap();
        trail
            .apply_stamp(tire_mark(20, TrailMaterial::Mud))
            .unwrap();
        let before = trail.sample(19, [0.0, 0.0]);
        let receipt = trail
            .step_water(
                19,
                TrailRain {
                    rainfall_m: 0.014,
                    infiltration_m: 0.002,
                    evaporation_m: 0.001,
                },
            )
            .unwrap();
        let balance = receipt.previous_storage_m3 + receipt.rainfall_m3
            - receipt.infiltrated_m3
            - receipt.evaporated_m3
            - receipt.stored_m3
            - receipt.runoff_m3;
        assert!(balance.abs() < 1.0e-10, "{receipt:?}");
        assert!(receipt.neighbor_transfer_m3 > 0.0);
        assert!(receipt.runoff_m3 > 0.0);

        let after = trail.sample(19, [0.0, 0.0]);
        assert!(after.water_depth_m > 0.01);
        assert!(after.water_depth_m <= -after.height_delta_m() + 1.0e-6);
        assert!(
            after.grip_multiplier(TrailMaterial::Mud, 0.72)
                < before.grip_multiplier(TrailMaterial::Mud, 0.72)
        );
        assert_eq!(trail.sample(20, [0.0, 0.0]), before);

        // A save after rain preserves the exact retained volume and grip.
        let checkpoint = trail.checkpoint();
        let bytes = serde_json::to_vec(&checkpoint).unwrap();
        let restored = ContactTrail::restore(serde_json::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(restored.sample(19, [0.0, 0.0]), after);
        assert_eq!(restored.checkpoint(), checkpoint);
    }

    #[test]
    fn neighboring_water_owner_can_fill_only_the_addressed_depression() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        trail
            .apply_stamp(tire_mark(21, TrailMaterial::Mud))
            .unwrap();
        trail
            .apply_stamp(tire_mark(22, TrailMaterial::Mud))
            .unwrap();
        let at = [0.02, 0.02];
        let available = 0.000002;
        assert_eq!(trail.receive_water_at(21, at, 4.0, 3.0, available), 0.0);
        assert_eq!(
            trail.receive_water_at(21, [5.0, 5.0], 4.0, 4.0, available),
            0.0
        );
        let filled = trail.receive_water_at(21, at, 4.0, 4.0, available);
        assert!(filled > 0.0 && filled <= available);
        let sample = trail.sample(21, at);
        assert!((sample.water_depth_m as f64 * trail.cell_area() - filled).abs() < 1e-12);
        assert_eq!(trail.sample(22, at).water_depth_m, 0.0);
        assert_eq!(
            ContactTrail::restore(trail.checkpoint())
                .unwrap()
                .sample(21, at),
            sample
        );
    }

    #[test]
    fn measured_bed_moves_water_downhill_and_reports_world_address_of_spill() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let support = 601;
        for (x, depth) in [(-1, 180), (0, 20), (1, 180), (8, 20)] {
            trail.cells.insert(
                CellKey::new(support, [x, 0]),
                TrailCell {
                    depth,
                    ..TrailCell::default()
                },
            );
        }
        let pitch = trail.config.cell_size_m;
        let mut discharge = Vec::new();
        let receipt = trail
            .step_water_on_bed(
                support,
                TrailRain {
                    rainfall_m: 0.006,
                    ..TrailRain::default()
                },
                |[x, _]| {
                    if x < 0.0 {
                        0.04
                    } else if x < pitch {
                        0.0
                    } else {
                        -0.01
                    }
                },
                |spill| discharge.push(spill),
            )
            .unwrap();
        let depth = |x| trail.cells[&CellKey::new(support, [x, 0])].channels()[5];
        assert!((depth(-1) - 0.006).abs() < 1e-7);
        assert!((depth(1) - 0.010).abs() < 1e-7);
        let [spill] = discharge.as_slice() else {
            panic!("isolated rut should be the only outlet: {discharge:?}");
        };
        assert_eq!(spill.position_xz_m, [8.5 * pitch, 0.5 * pitch]);
        assert!((spill.head_y_m + 0.01).abs() < 1e-7);
        assert!((spill.volume_m3 - receipt.runoff_m3).abs() < 1e-12);
        assert!((receipt.rainfall_m3 - receipt.stored_m3 - receipt.runoff_m3).abs() < 1e-12);
    }

    #[test]
    fn fresh_berm_reports_displaced_puddle_water() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let first = tire_mark(24, TrailMaterial::Mud);
        trail.apply_stamp(first).unwrap();
        let water = trail
            .step_water(
                24,
                TrailRain {
                    rainfall_m: 0.09,
                    ..TrailRain::default()
                },
            )
            .unwrap();

        let mut second = first;
        second.start_xz_m[1] = 0.21;
        second.end_xz_m[1] = 0.21;
        let stamp = trail.apply_stamp(second).unwrap();
        assert!(stamp.displaced_water_m3 > 0.0, "{stamp:?}");

        let remaining = trail.step_water(24, TrailRain::default()).unwrap();
        assert!((water.stored_m3 - stamp.displaced_water_m3 - remaining.stored_m3).abs() < 1.0e-10);
        assert!(trail.cells(24).all(|(_, sample)| {
            sample.water_depth_m <= (-sample.height_delta_m()).max(0.0) + 1.0e-6
        }));
    }

    #[test]
    fn invalid_stamps_and_budget_overflows_leave_a_canonical_checkpoint_unchanged() {
        let mut trail = ContactTrail::new(ContactTrailConfig {
            cell_size_m: 0.04,
            max_cells: 2,
        })
        .unwrap();
        let unchanged = trail.checkpoint();
        let mut mark = tire_mark(1, TrailMaterial::Sand);
        assert_eq!(trail.apply_stamp(mark), Err(TrailError::Budget));
        mark.load_n = f32::NAN;
        assert_eq!(trail.apply_stamp(mark), Err(TrailError::InvalidStamp));
        assert_eq!(trail.checkpoint(), unchanged);

        let mut damaged = unchanged;
        damaged.version += 1;
        assert_eq!(
            ContactTrail::restore(damaged).unwrap_err(),
            TrailError::InvalidCheckpoint
        );
    }

    #[test]
    fn snow_boot_and_sliding_sand_have_different_deformation_and_grip() {
        let mut trail = ContactTrail::new(ContactTrailConfig::default()).unwrap();
        let boot = ContactStamp {
            support_id: 2,
            start_xz_m: [0.0, 0.0],
            end_xz_m: [0.0, 0.0],
            direction_xz: [0.0, 1.0],
            half_length_m: 0.15,
            half_width_m: 0.07,
            load_n: 780.0,
            slip_work_j: 0.0,
            kind: ContactKind::Boot,
            material: TrailMaterial::Snow,
            wetness: 0.0,
        };
        trail.apply_stamp(boot).unwrap();
        let slide = ContactStamp {
            support_id: 3,
            end_xz_m: [2.0, 0.0],
            direction_xz: [1.0, 0.0],
            material: TrailMaterial::Sand,
            kind: ContactKind::Slide,
            slip_work_j: 350.0,
            ..boot
        };
        trail.apply_stamp(slide).unwrap();

        let snow = trail.sample(2, [0.0, 0.0]);
        let sand = trail.sample(3, [1.0, 0.0]);
        assert!(snow.depth_m > 0.014);
        assert!(sand.depth_m > 0.008);
        assert!(snow.shear < 1.0e-6);
        assert!(sand.shear > 0.25);
        assert_eq!(trail.sample(2, [1.0, 0.0]), TrailSample::default());
    }
}
