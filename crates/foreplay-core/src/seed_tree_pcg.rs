//! Convergence Phase 5 — Deterministic Seed Tree & Procedural World/Interiors Pillar
//! (`foreplay-core::seed_tree_pcg`, `MPL-2.0`).
//!
//! Provides a pure-Rust, zero-`unsafe`, cross-platform deterministic procedural generation
//! foundation designed for ultra-compact content storage and O(1) local regeneration:
//! - **Hierarchical Seed Tree (`SeedPath`, `RuleSetVersion`, `SeedTreeRng`):**
//!   Addressable hierarchy `World -> District -> Block -> Lot -> Building -> Floor -> Room -> Prop`
//!   using SplitMix64 + FNV-1a derivation so any node regenerates bit-identically in O(1)
//!   regardless of generation order.
//! - **Continuous Global Influence Fields (`WorldInfluenceFields`):**
//!   Analytic / quintic-fBm spatial queries `(x, z) -> InfluenceSample` with zero giant terrain
//!   grid allocations.
//! - **Socket-Based Modular Interior/Exterior Generator (`ModularKitCatalog`, `FloorPlan`, `RoomCell`, `SocketKind`):**
//!   Generates non-overlapping, multi-room floor plans on a shared integer grid with automatic
//!   gameplay metadata (walkable nav cells, door portals, audio material tags, cover/parkour
//!   points) and BFS zero-softlock validation (`validate_floor_plan`).
//! - **Sparse Diff-Log Persistence (`ProceduralDiffLog`, `DiffOp`, `ContentBytesAccounting`):**
//!   Persists only player mutations keyed by `SeedPath`, replays cleanly onto regenerated floor
//!   plans, and reports procedural vs. static-baked byte compression ratios.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

// ============================================================================
// 1. Deterministic Hierarchical Seed Tree
// ============================================================================

/// Semantic version of the procedural generation ruleset.
///
/// Included in every seed derivation so rule upgrades are explicitly versioned
/// and legacy worlds remain reproducible under their original `RuleSetVersion`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RuleSetVersion {
    pub major: u16,
    pub minor: u16,
    pub patch: u16,
}

impl RuleSetVersion {
    /// Creates a new ruleset version tuple.
    pub const fn new(major: u16, minor: u16, patch: u16) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Packs `(major, minor, patch)` into a canonical 64-bit integer.
    pub const fn pack_u64(self) -> u64 {
        ((self.major as u64) << 32) | ((self.minor as u64) << 16) | (self.patch as u64)
    }

    /// Encoded binary size in bytes.
    pub const fn encoded_bytes() -> usize {
        6
    }
}

impl Default for RuleSetVersion {
    fn default() -> Self {
        Self::new(1, 0, 0)
    }
}

impl fmt::Display for RuleSetVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Hierarchy level inside the deterministic seed tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SeedLevel {
    World = 0,
    District = 1,
    Block = 2,
    Lot = 3,
    Building = 4,
    Floor = 5,
    Room = 6,
    Prop = 7,
}

/// Canonical, zero-allocation addressable path in the procedural seed tree:
/// `World -> District -> Block -> Lot -> Building -> Floor -> Room -> Prop`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SeedPath {
    pub district: Option<i32>,
    pub block: Option<i32>,
    pub lot: Option<i32>,
    pub building: Option<u32>,
    pub floor: Option<i16>,
    pub room: Option<u32>,
    pub prop: Option<u32>,
}

impl SeedPath {
    /// Root path representing the entire world.
    pub const fn world() -> Self {
        Self {
            district: None,
            block: None,
            lot: None,
            building: None,
            floor: None,
            room: None,
            prop: None,
        }
    }

    /// Descends to a district under the world.
    pub const fn district(mut self, id: i32) -> Self {
        self.district = Some(id);
        self
    }

    /// Descends to a block under the district.
    pub const fn block(mut self, id: i32) -> Self {
        self.block = Some(id);
        self
    }

    /// Descends to a lot under the block.
    pub const fn lot(mut self, id: i32) -> Self {
        self.lot = Some(id);
        self
    }

    /// Descends to a building on the lot.
    pub const fn building(mut self, id: u32) -> Self {
        self.building = Some(id);
        self
    }

    /// Descends to a floor inside the building (negative values represent basements).
    pub const fn floor(mut self, id: i16) -> Self {
        self.floor = Some(id);
        self
    }

    /// Descends to a room on the floor.
    pub const fn room(mut self, id: u32) -> Self {
        self.room = Some(id);
        self
    }

    /// Descends to a prop, door, or wall-breach slot inside the room.
    pub const fn prop(mut self, id: u32) -> Self {
        self.prop = Some(id);
        self
    }

    /// Returns the deepest populated hierarchy level of this path.
    pub const fn level(self) -> SeedLevel {
        if self.prop.is_some() {
            SeedLevel::Prop
        } else if self.room.is_some() {
            SeedLevel::Room
        } else if self.floor.is_some() {
            SeedLevel::Floor
        } else if self.building.is_some() {
            SeedLevel::Building
        } else if self.lot.is_some() {
            SeedLevel::Lot
        } else if self.block.is_some() {
            SeedLevel::Block
        } else if self.district.is_some() {
            SeedLevel::District
        } else {
            SeedLevel::World
        }
    }

    /// Returns the immediate parent path, or `None` if this is the `World` root.
    pub const fn parent(mut self) -> Option<Self> {
        if self.prop.is_some() {
            self.prop = None;
            Some(self)
        } else if self.room.is_some() {
            self.room = None;
            Some(self)
        } else if self.floor.is_some() {
            self.floor = None;
            Some(self)
        } else if self.building.is_some() {
            self.building = None;
            Some(self)
        } else if self.lot.is_some() {
            self.lot = None;
            Some(self)
        } else if self.block.is_some() {
            self.block = None;
            Some(self)
        } else if self.district.is_some() {
            self.district = None;
            Some(self)
        } else {
            None
        }
    }

    /// Returns `true` if `self` is equal to or a descendant of `ancestor`.
    pub const fn is_descendant_of(self, ancestor: Self) -> bool {
        if let Some(d) = ancestor.district {
            match self.district {
                Some(sd) if sd == d => {}
                _ => return false,
            }
        }
        if let Some(b) = ancestor.block {
            match self.block {
                Some(sb) if sb == b => {}
                _ => return false,
            }
        }
        if let Some(l) = ancestor.lot {
            match self.lot {
                Some(sl) if sl == l => {}
                _ => return false,
            }
        }
        if let Some(g) = ancestor.building {
            match self.building {
                Some(sg) if sg == g => {}
                _ => return false,
            }
        }
        if let Some(f) = ancestor.floor {
            match self.floor {
                Some(sf) if sf == f => {}
                _ => return false,
            }
        }
        if let Some(r) = ancestor.room {
            match self.room {
                Some(sr) if sr == r => {}
                _ => return false,
            }
        }
        if let Some(p) = ancestor.prop {
            match self.prop {
                Some(sp) if sp == p => {}
                _ => return false,
            }
        }
        true
    }

    /// Compact binary encoding size in bytes (1-byte presence mask + present fields).
    pub const fn encoded_bytes(self) -> usize {
        let mut size = 1;
        if self.district.is_some() {
            size += 4;
        }
        if self.block.is_some() {
            size += 4;
        }
        if self.lot.is_some() {
            size += 4;
        }
        if self.building.is_some() {
            size += 4;
        }
        if self.floor.is_some() {
            size += 2;
        }
        if self.room.is_some() {
            size += 4;
        }
        if self.prop.is_some() {
            size += 4;
        }
        size
    }
}

impl fmt::Display for SeedPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "w")?;
        if let Some(d) = self.district {
            write!(f, "/d:{d}")?;
        }
        if let Some(b) = self.block {
            write!(f, "/b:{b}")?;
        }
        if let Some(l) = self.lot {
            write!(f, "/l:{l}")?;
        }
        if let Some(g) = self.building {
            write!(f, "/g:{g}")?;
        }
        if let Some(fl) = self.floor {
            write!(f, "/f:{fl}")?;
        }
        if let Some(r) = self.room {
            write!(f, "/r:{r}")?;
        }
        if let Some(p) = self.prop {
            write!(f, "/p:{p}")?;
        }
        Ok(())
    }
}

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv1a_64_mix_byte(hash: u64, byte: u8) -> u64 {
    (hash ^ (byte as u64)).wrapping_mul(FNV1A_64_PRIME)
}

#[inline]
fn fnv1a_64_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = fnv1a_64_mix_byte(hash, b);
    }
    hash
}

/// Cross-platform SplitMix64 mixing step (bit-identical across architectures).
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derives an O(1), order-independent, cross-platform 64-bit seed from
/// `(world_seed, rule_set, path)` using FNV-1a 64-bit hashing + SplitMix64 finalization.
pub fn derive_seed(world_seed: u64, rule_set: RuleSetVersion, path: SeedPath) -> u64 {
    let mut h = FNV1A_64_OFFSET_BASIS;
    h = fnv1a_64_mix_bytes(h, b"FP_SEED_TREE_V1");
    h = fnv1a_64_mix_bytes(h, &world_seed.to_le_bytes());
    h = fnv1a_64_mix_bytes(h, &rule_set.pack_u64().to_le_bytes());

    if let Some(d) = path.district {
        h = fnv1a_64_mix_byte(h, SeedLevel::District as u8);
        h = fnv1a_64_mix_bytes(h, &d.to_le_bytes());
    }
    if let Some(b) = path.block {
        h = fnv1a_64_mix_byte(h, SeedLevel::Block as u8);
        h = fnv1a_64_mix_bytes(h, &b.to_le_bytes());
    }
    if let Some(l) = path.lot {
        h = fnv1a_64_mix_byte(h, SeedLevel::Lot as u8);
        h = fnv1a_64_mix_bytes(h, &l.to_le_bytes());
    }
    if let Some(g) = path.building {
        h = fnv1a_64_mix_byte(h, SeedLevel::Building as u8);
        h = fnv1a_64_mix_bytes(h, &g.to_le_bytes());
    }
    if let Some(fl) = path.floor {
        h = fnv1a_64_mix_byte(h, SeedLevel::Floor as u8);
        h = fnv1a_64_mix_bytes(h, &fl.to_le_bytes());
    }
    if let Some(r) = path.room {
        h = fnv1a_64_mix_byte(h, SeedLevel::Room as u8);
        h = fnv1a_64_mix_bytes(h, &r.to_le_bytes());
    }
    if let Some(p) = path.prop {
        h = fnv1a_64_mix_byte(h, SeedLevel::Prop as u8);
        h = fnv1a_64_mix_bytes(h, &p.to_le_bytes());
    }

    splitmix64(h)
}

/// Deterministic SplitMix64 PRNG bound to a specific node in the seed tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedTreeRng {
    state: u64,
}

impl SeedTreeRng {
    /// Creates an RNG directly from a 64-bit seed.
    pub const fn from_seed(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Creates an RNG derived from `(world_seed, rule_set, path)` in O(1).
    pub fn from_path(world_seed: u64, rule_set: RuleSetVersion, path: SeedPath) -> Self {
        Self {
            state: derive_seed(world_seed, rule_set, path),
        }
    }

    /// Returns the current internal 64-bit state.
    pub const fn state(self) -> u64 {
        self.state
    }

    /// Produces the next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Produces the next deterministic `u32`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Produces a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa precision
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    /// Produces a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 53 bits of mantissa precision
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Produces a uniform `u32` in `[min, max_exclusive)`. Returns `min` if `max_exclusive <= min`.
    pub fn range_u32(&mut self, min: u32, max_exclusive: u32) -> u32 {
        if max_exclusive <= min {
            return min;
        }
        let span = max_exclusive - min;
        min + (self.next_u32() % span)
    }

    /// Produces a uniform `i32` in `[min, max_exclusive)`. Returns `min` if `max_exclusive <= min`.
    pub fn range_i32(&mut self, min: i32, max_exclusive: i32) -> i32 {
        if max_exclusive <= min {
            return min;
        }
        let span = (max_exclusive as i64 - min as i64) as u64;
        let offset = (self.next_u64() % span) as i64;
        (min as i64 + offset) as i32
    }

    /// Produces a uniform `f32` in `[min, max)`.
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }

    /// Returns `true` with probability `p` clamped to `[0.0, 1.0]`.
    pub fn chance(&mut self, p: f32) -> bool {
        let clamped = p.clamp(0.0, 1.0);
        if clamped <= 0.0 {
            false
        } else if clamped >= 1.0 {
            true
        } else {
            self.next_f32() < clamped
        }
    }

    /// Forks a deterministic sub-stream salted with `salt` without mutating `self`.
    pub const fn fork(self, salt: u64) -> Self {
        Self {
            state: splitmix64(self.state ^ splitmix64(salt)),
        }
    }
}

// ============================================================================
// 2. Continuous Global Influence Fields
// ============================================================================

/// Continuous environmental & urban sample at a world `(x, z)` position.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InfluenceSample {
    /// Terrain elevation in meters relative to sea level (`0.0`).
    pub elevation_m: f32,
    /// Local terrain slope angle in degrees `[0.0, 90.0]`.
    pub slope_deg: f32,
    /// Proximity to coast or river water in `[0.0, 1.0]` (`1.0` = at/in water).
    pub water_proximity: f32,
    /// Urbanization / land-use density in `[0.0, 1.0]` (`1.0` = dense urban core).
    pub land_use_density: f32,
    /// Access to arterial roads in `[0.0, 1.0]` (`1.0` = directly adjacent to arterial).
    pub road_access: f32,
    /// Local climate moisture in `[0.0, 1.0]` (`0.0` = arid, `1.0` = humid/wet).
    pub climate_moisture: f32,
}

/// Zero-allocation continuous global influence field evaluator.
///
/// Queries `(x, z)` analytically via deterministic quintic-interpolated value noise
/// and warped arterial distance fields without allocating large terrain heightmaps.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldInfluenceFields {
    pub world_seed: u64,
    pub rule_set: RuleSetVersion,
    pub sea_level_m: f32,
    pub elevation_amplitude_m: f32,
    pub terrain_frequency: f32,
    pub road_grid_spacing_m: f32,
    pub water_decay_m: f32,
}

impl WorldInfluenceFields {
    /// Constructs a new continuous influence field evaluator with sensible world defaults.
    pub const fn new(world_seed: u64, rule_set: RuleSetVersion) -> Self {
        Self {
            world_seed,
            rule_set,
            sea_level_m: 0.0,
            elevation_amplitude_m: 120.0,
            terrain_frequency: 0.0025,
            road_grid_spacing_m: 96.0,
            water_decay_m: 60.0,
        }
    }

    /// Evaluates all continuous influence channels at world coordinate `(x, z)` in O(1).
    pub fn sample(&self, x: f32, z: f32) -> InfluenceSample {
        let base_seed = derive_seed(self.world_seed, self.rule_set, SeedPath::world());
        let elev_seed = splitmix64(base_seed ^ 0x1111_2222_3333_4444);
        let urban_seed = splitmix64(base_seed ^ 0x5555_6666_7777_8888);
        let river_seed = splitmix64(base_seed ^ 0x9999_aaaa_bbbb_cccc);
        let road_seed = splitmix64(base_seed ^ 0xdddd_eeee_ffff_0123);
        let moisture_seed = splitmix64(base_seed ^ 0x2468_ace0_1357_9bdf);

        let elevation_m = self.eval_elevation(elev_seed, x, z);

        // Central-difference gradient for smooth slope estimation
        let eps = 0.5_f32;
        let dx = (self.eval_elevation(elev_seed, x + eps, z)
            - self.eval_elevation(elev_seed, x - eps, z))
            / (2.0 * eps);
        let dz = (self.eval_elevation(elev_seed, x, z + eps)
            - self.eval_elevation(elev_seed, x, z - eps))
            / (2.0 * eps);
        let grad_mag = libm::sqrtf(dx * dx + dz * dz);
        let slope_deg = (libm::atanf(grad_mag) * (180.0 / core::f32::consts::PI)).clamp(0.0, 90.0);

        // Water proximity: coast height + continuous meandering river channel
        let height_above_sea = (elevation_m - self.sea_level_m).max(0.0);
        let coast_prox = libm::expf(-height_above_sea / 14.0);
        let river_center_z =
            (fbm_2d(river_seed, x * 0.0012, 0.0, 3) - 0.5) * 420.0;
        let river_dist = libm::fabsf(z - river_center_z);
        let river_prox = libm::expf(-river_dist / self.water_decay_m.max(1.0));
        let water_proximity = coast_prox.max(river_prox).clamp(0.0, 1.0);

        // Land-use density: smooth multi-octave urban core attenuated by steep slopes & water
        let raw_urban = fbm_2d(urban_seed, x * 0.0015, z * 0.0015, 4);
        let slope_factor = (1.0 - (slope_deg / 45.0)).clamp(0.0, 1.0);
        let dry_factor = if elevation_m < self.sea_level_m {
            0.0
        } else {
            ((elevation_m - self.sea_level_m) / 4.0).clamp(0.25, 1.0)
        };
        let land_use_density = (raw_urban * slope_factor * dry_factor).clamp(0.0, 1.0);

        // Road access: warped continuous arterial grid
        let spacing = self.road_grid_spacing_m.max(8.0);
        let warp_x = (fbm_2d(road_seed, x * 0.003, z * 0.003, 2) - 0.5) * (spacing * 0.35);
        let warp_z =
            (fbm_2d(splitmix64(road_seed), x * 0.003, z * 0.003, 2) - 0.5) * (spacing * 0.35);
        let dist_x = periodic_line_distance(x + warp_x, spacing);
        let dist_z = periodic_line_distance(z + warp_z, spacing);
        let nearest_road = dist_x.min(dist_z);
        let road_decay = (spacing * 0.22).max(4.0);
        let road_access = (libm::expf(-nearest_road / road_decay) * slope_factor * dry_factor)
            .clamp(0.0, 1.0);

        // Climate moisture: low-frequency fBm boosted by water proximity, reduced at high altitude
        let base_moisture = fbm_2d(moisture_seed, x * 0.0008, z * 0.0008, 3);
        let altitude_drying = ((elevation_m - self.sea_level_m).max(0.0) / 300.0).clamp(0.0, 0.35);
        let climate_moisture =
            (base_moisture * 0.65 + water_proximity * 0.45 - altitude_drying).clamp(0.0, 1.0);

        InfluenceSample {
            elevation_m,
            slope_deg,
            water_proximity,
            land_use_density,
            road_access,
            climate_moisture,
        }
    }

    fn eval_elevation(&self, elev_seed: u64, x: f32, z: f32) -> f32 {
        let n = fbm_2d(
            elev_seed,
            x * self.terrain_frequency,
            z * self.terrain_frequency,
            4,
        );
        // Center around mild positive terrain with occasional coastal basins
        self.sea_level_m + (n - 0.28) * self.elevation_amplitude_m
    }
}

#[inline]
fn periodic_line_distance(coord: f32, period: f32) -> f32 {
    let q = coord / period;
    let frac = q - libm::floorf(q);
    let dist_norm = frac.min(1.0 - frac);
    dist_norm * period
}

#[inline]
fn lattice_hash_01(seed: u64, ix: i32, iz: i32) -> f32 {
    let packed = ((ix as u32 as u64) << 32) | (iz as u32 as u64);
    let h = splitmix64(seed ^ packed);
    ((h >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn quintic_fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn value_noise_2d(seed: u64, x: f32, z: f32) -> f32 {
    let fx = libm::floorf(x);
    let fz = libm::floorf(z);
    let ix = fx as i32;
    let iz = fz as i32;
    let tx = x - fx;
    let tz = z - fz;

    let ux = quintic_fade(tx);
    let uz = quintic_fade(tz);

    let v00 = lattice_hash_01(seed, ix, iz);
    let v10 = lattice_hash_01(seed, ix + 1, iz);
    let v01 = lattice_hash_01(seed, ix, iz + 1);
    let v11 = lattice_hash_01(seed, ix + 1, iz + 1);

    let a = v00 + (v10 - v00) * ux;
    let b = v01 + (v11 - v01) * ux;
    a + (b - a) * uz
}

fn fbm_2d(seed: u64, x: f32, z: f32, octaves: u32) -> f32 {
    let mut amp = 0.5_f32;
    let mut freq = 1.0_f32;
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;
    let mut oct_seed = seed;

    for _ in 0..octaves {
        sum += value_noise_2d(oct_seed, x * freq, z * freq) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
        oct_seed = splitmix64(oct_seed);
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

// ============================================================================
// 3. Socket-Based Modular Interior/Exterior Generator & Validator
// ============================================================================

/// Integer grid coordinate on a shared building floor grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GridCoord {
    pub x: i32,
    pub y: i32,
}

impl GridCoord {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    pub const fn step(self, dir: CardinalDir) -> Self {
        let (dx, dy) = dir.offset();
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

/// Four-way cardinal direction on the shared floor grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CardinalDir {
    North = 0,
    East = 1,
    South = 2,
    West = 3,
}

impl CardinalDir {
    pub const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];

    pub const fn offset(self) -> (i32, i32) {
        match self {
            Self::North => (0, 1),
            Self::East => (1, 0),
            Self::South => (0, -1),
            Self::West => (-1, 0),
        }
    }

    pub const fn opposite(self) -> Self {
        match self {
            Self::North => Self::South,
            Self::East => Self::West,
            Self::South => Self::North,
            Self::West => Self::East,
        }
    }

    pub const fn bit(self) -> u8 {
        1_u8 << (self as u8)
    }
}

/// Modular architectural socket types shared across interior and exterior pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SocketKind {
    Door,
    Window,
    Stair,
    Pipe,
    Roof,
    Vault,
}

/// Functional room archetype selected from the modular kit catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoomArchetype {
    Lobby,
    Corridor,
    Living,
    Office,
    Utility,
    Storage,
    Stairwell,
    VaultRoom,
}

/// Surface acoustic material tag derived automatically for audio occlusion & footsteps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AudioMaterialTag {
    Concrete,
    Wood,
    Tile,
    Carpet,
    Metal,
    Stone,
}

/// Gameplay point automatically derived from modular sockets & room topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GameplayPointKind {
    Cover,
    ParkourVault,
    Vantage,
}

/// A socket mounted on a specific cell face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SocketMount {
    pub cell: GridCoord,
    pub dir: CardinalDir,
    pub kind: SocketKind,
    pub target_room: Option<u32>,
}

/// Walkable doorway portal connecting two rooms (or a room and the exterior when `to_room` is `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DoorPortal {
    pub id: u32,
    pub path: SeedPath,
    pub from_room: u32,
    pub to_room: Option<u32>,
    pub cell: GridCoord,
    pub dir: CardinalDir,
    pub is_open: bool,
}

/// Derived gameplay marker (cover, parkour vault, or vantage point).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameplayPoint {
    pub kind: GameplayPointKind,
    pub room_id: u32,
    pub cell: GridCoord,
    pub local_pos: [f32; 3],
}

/// Deterministic modular prop instance inside a room.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PropInstance {
    pub path: SeedPath,
    pub room_id: u32,
    pub kit_piece_id: u32,
    pub cell: GridCoord,
    pub local_offset: [f32; 3],
    pub yaw_deg: f32,
    pub removed: bool,
}

/// Single grid cell belonging to a generated room on the shared integer grid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomCell {
    pub coord: GridCoord,
    pub room_id: u32,
    pub walkable: bool,
    pub audio_material: AudioMaterialTag,
    pub sockets: Vec<SocketMount>,
    /// Bitmask of `CardinalDir::bit()` walls breached by gameplay destruction.
    pub breached_walls: u8,
}

/// Room footprint and metadata within a `FloorPlan`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomDef {
    pub room_id: u32,
    pub path: SeedPath,
    pub piece_id: u32,
    pub archetype: RoomArchetype,
    pub origin: GridCoord,
    pub width: i32,
    pub height: i32,
    pub audio_material: AudioMaterialTag,
    pub is_entry: bool,
}

/// Definition of a modular room/prop kit piece inside `ModularKitCatalog`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModularPieceDef {
    pub id: u32,
    pub name: String,
    pub archetype: RoomArchetype,
    pub min_size: (i32, i32),
    pub max_size: (i32, i32),
    pub audio_material: AudioMaterialTag,
    pub allowed_sockets: Vec<SocketKind>,
    pub min_density: f32,
    pub weight: u32,
}

/// Reusable catalog of modular interior/exterior room pieces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModularKitCatalog {
    pub cell_size_m: f32,
    pub pieces: Vec<ModularPieceDef>,
}

impl Default for ModularKitCatalog {
    fn default() -> Self {
        Self::default_urban_kit()
    }
}

impl ModularKitCatalog {
    /// Returns the default Convergence urban/architectural modular kit catalog.
    pub fn default_urban_kit() -> Self {
        Self {
            cell_size_m: 4.0,
            pieces: vec![
                ModularPieceDef {
                    id: 100,
                    name: "EntryLobby".to_string(),
                    archetype: RoomArchetype::Lobby,
                    min_size: (2, 2),
                    max_size: (3, 3),
                    audio_material: AudioMaterialTag::Tile,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Window, SocketKind::Vault],
                    min_density: 0.0,
                    weight: 10,
                },
                ModularPieceDef {
                    id: 101,
                    name: "CorridorHall".to_string(),
                    archetype: RoomArchetype::Corridor,
                    min_size: (1, 3),
                    max_size: (2, 4),
                    audio_material: AudioMaterialTag::Concrete,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Pipe, SocketKind::Window],
                    min_density: 0.0,
                    weight: 12,
                },
                ModularPieceDef {
                    id: 102,
                    name: "LivingUnit".to_string(),
                    archetype: RoomArchetype::Living,
                    min_size: (2, 2),
                    max_size: (4, 3),
                    audio_material: AudioMaterialTag::Wood,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Window, SocketKind::Vault],
                    min_density: 0.0,
                    weight: 18,
                },
                ModularPieceDef {
                    id: 103,
                    name: "OfficeSuite".to_string(),
                    archetype: RoomArchetype::Office,
                    min_size: (2, 2),
                    max_size: (4, 4),
                    audio_material: AudioMaterialTag::Carpet,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Window, SocketKind::Roof],
                    min_density: 0.25,
                    weight: 14,
                },
                ModularPieceDef {
                    id: 104,
                    name: "UtilityPlant".to_string(),
                    archetype: RoomArchetype::Utility,
                    min_size: (2, 2),
                    max_size: (3, 2),
                    audio_material: AudioMaterialTag::Metal,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Pipe, SocketKind::Roof],
                    min_density: 0.0,
                    weight: 10,
                },
                ModularPieceDef {
                    id: 105,
                    name: "StorageBay".to_string(),
                    archetype: RoomArchetype::Storage,
                    min_size: (2, 2),
                    max_size: (3, 3),
                    audio_material: AudioMaterialTag::Concrete,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Pipe],
                    min_density: 0.0,
                    weight: 12,
                },
                ModularPieceDef {
                    id: 106,
                    name: "StairCore".to_string(),
                    archetype: RoomArchetype::Stairwell,
                    min_size: (2, 2),
                    max_size: (2, 3),
                    audio_material: AudioMaterialTag::Stone,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Stair, SocketKind::Roof],
                    min_density: 0.0,
                    weight: 8,
                },
                ModularPieceDef {
                    id: 107,
                    name: "SecureVault".to_string(),
                    archetype: RoomArchetype::VaultRoom,
                    min_size: (2, 2),
                    max_size: (3, 2),
                    audio_material: AudioMaterialTag::Metal,
                    allowed_sockets: vec![SocketKind::Door, SocketKind::Vault],
                    min_density: 0.45,
                    weight: 6,
                },
            ],
        }
    }

    fn lobby_piece(&self) -> &ModularPieceDef {
        self.pieces
            .iter()
            .find(|p| p.archetype == RoomArchetype::Lobby)
            .unwrap_or(&self.pieces[0])
    }

    fn pick_interior_piece<'a>(
        &'a self,
        rng: &mut SeedTreeRng,
        density: f32,
        need_stair: bool,
    ) -> &'a ModularPieceDef {
        if need_stair
            && let Some(stair) = self
                .pieces
                .iter()
                .find(|p| p.archetype == RoomArchetype::Stairwell)
        {
            return stair;
        }
        let candidates: Vec<&ModularPieceDef> = self
            .pieces
            .iter()
            .filter(|p| p.archetype != RoomArchetype::Lobby && density >= p.min_density)
            .collect();
        if candidates.is_empty() {
            return &self.pieces[0];
        }
        let total_weight: u32 = candidates.iter().map(|p| p.weight.max(1)).sum();
        let mut roll = rng.range_u32(0, total_weight);
        for piece in &candidates {
            let w = piece.weight.max(1);
            if roll < w {
                return piece;
            }
            roll -= w;
        }
        candidates[0]
    }

    /// Generates a deterministic multi-room `FloorPlan` on a shared integer grid from a `Lot`
    /// seed path + `InfluenceSample`, automatically deriving gameplay metadata.
    pub fn generate_floor_plan(
        &self,
        world_seed: u64,
        rule_set: RuleSetVersion,
        lot_path: SeedPath,
        building_id: u32,
        floor_index: i16,
        influence: InfluenceSample,
    ) -> FloorPlan {
        let building_path = lot_path.building(building_id);
        let floor_path = building_path.floor(floor_index);
        let mut rng = SeedTreeRng::from_path(world_seed, rule_set, floor_path);

        // Scale footprint & room count smoothly with urban density and road access
        let size_boost = ((influence.land_use_density + influence.road_access) * 3.0) as i32;
        let grid_width = (10 + size_boost + rng.range_i32(0, 3)).clamp(8, 18);
        let grid_height = (10 + size_boost + rng.range_i32(0, 3)).clamp(8, 18);
        let target_rooms = (4 + (influence.land_use_density * 5.0) as usize
            + rng.range_u32(0, 3) as usize)
            .clamp(4, 10);

        let mut occupancy: BTreeMap<GridCoord, u32> = BTreeMap::new();
        let mut rooms: Vec<RoomDef> = Vec::new();
        let mut cell_sockets: BTreeMap<GridCoord, Vec<SocketMount>> = BTreeMap::new();
        let mut door_portals: Vec<DoorPortal> = Vec::new();
        let mut next_door_id: u32 = 0;

        // 1. Place Room 0 (Entry Lobby) along the south road-facing boundary (y = 0)
        let lobby = self.lobby_piece();
        let lobby_w = rng
            .range_i32(lobby.min_size.0, lobby.max_size.0 + 1)
            .min(grid_width);
        let lobby_h = rng
            .range_i32(lobby.min_size.1, lobby.max_size.1 + 1)
            .min(grid_height);
        let lobby_x = ((grid_width - lobby_w) / 2).max(0);
        let lobby_origin = GridCoord::new(lobby_x, 0);
        let entry_door_cell = GridCoord::new(lobby_x + lobby_w / 2, 0);

        let room0_path = floor_path.room(0);
        rooms.push(RoomDef {
            room_id: 0,
            path: room0_path,
            piece_id: lobby.id,
            archetype: lobby.archetype,
            origin: lobby_origin,
            width: lobby_w,
            height: lobby_h,
            audio_material: lobby.audio_material,
            is_entry: true,
        });
        for dy in 0..lobby_h {
            for dx in 0..lobby_w {
                occupancy.insert(GridCoord::new(lobby_origin.x + dx, lobby_origin.y + dy), 0);
            }
        }

        // Exterior entry door socket + portal (doors live in the 10_000+ prop-id namespace)
        let entry_portal_path = room0_path.prop(10_000 + next_door_id);
        cell_sockets
            .entry(entry_door_cell)
            .or_default()
            .push(SocketMount {
                cell: entry_door_cell,
                dir: CardinalDir::South,
                kind: SocketKind::Door,
                target_room: None,
            });
        door_portals.push(DoorPortal {
            id: next_door_id,
            path: entry_portal_path,
            from_room: 0,
            to_room: None,
            cell: entry_door_cell,
            dir: CardinalDir::South,
            is_open: false,
        });
        next_door_id += 1;

        // 2. Grow connected non-overlapping rooms via socket-snapping along existing perimeters
        let mut has_stair = false;
        let max_attempts = target_rooms * 24;
        let mut attempts = 0;

        while rooms.len() < target_rooms && attempts < max_attempts {
            attempts += 1;
            let parent_idx = rng.range_u32(0, rooms.len() as u32) as usize;
            let parent = rooms[parent_idx].clone();
            let dir = CardinalDir::ALL[rng.range_u32(0, 4) as usize];

            // Pick a boundary cell on `parent` facing `dir`
            let anchor_cell = match dir {
                CardinalDir::North => GridCoord::new(
                    rng.range_i32(parent.origin.x, parent.origin.x + parent.width),
                    parent.origin.y + parent.height - 1,
                ),
                CardinalDir::South => GridCoord::new(
                    rng.range_i32(parent.origin.x, parent.origin.x + parent.width),
                    parent.origin.y,
                ),
                CardinalDir::East => GridCoord::new(
                    parent.origin.x + parent.width - 1,
                    rng.range_i32(parent.origin.y, parent.origin.y + parent.height),
                ),
                CardinalDir::West => GridCoord::new(
                    parent.origin.x,
                    rng.range_i32(parent.origin.y, parent.origin.y + parent.height),
                ),
            };
            let entry_neighbor = anchor_cell.step(dir);
            if entry_neighbor.x < 0
                || entry_neighbor.y < 0
                || entry_neighbor.x >= grid_width
                || entry_neighbor.y >= grid_height
                || occupancy.contains_key(&entry_neighbor)
            {
                continue;
            }

            let need_stair = !has_stair && rooms.len() == 2;
            let piece = self.pick_interior_piece(&mut rng, influence.land_use_density, need_stair);
            let rw = rng.range_i32(piece.min_size.0, piece.max_size.0 + 1);
            let rh = rng.range_i32(piece.min_size.1, piece.max_size.1 + 1);

            // Compute candidate origin aligned to `entry_neighbor`
            let origin = match dir {
                CardinalDir::North => {
                    let shift = rng.range_i32(0, rw);
                    GridCoord::new(entry_neighbor.x - shift, entry_neighbor.y)
                }
                CardinalDir::South => {
                    let shift = rng.range_i32(0, rw);
                    GridCoord::new(entry_neighbor.x - shift, entry_neighbor.y - rh + 1)
                }
                CardinalDir::East => {
                    let shift = rng.range_i32(0, rh);
                    GridCoord::new(entry_neighbor.x, entry_neighbor.y - shift)
                }
                CardinalDir::West => {
                    let shift = rng.range_i32(0, rh);
                    GridCoord::new(entry_neighbor.x - rw + 1, entry_neighbor.y - shift)
                }
            };

            // Bounds & zero-overlap check
            if origin.x < 0
                || origin.y < 0
                || origin.x + rw > grid_width
                || origin.y + rh > grid_height
            {
                continue;
            }
            let mut overlaps = false;
            'overlap_check: for dy in 0..rh {
                for dx in 0..rw {
                    if occupancy.contains_key(&GridCoord::new(origin.x + dx, origin.y + dy)) {
                        overlaps = true;
                        break 'overlap_check;
                    }
                }
            }
            if overlaps {
                continue;
            }

            let new_room_id = rooms.len() as u32;
            let new_room_path = floor_path.room(new_room_id);
            if piece.archetype == RoomArchetype::Stairwell {
                has_stair = true;
            }

            rooms.push(RoomDef {
                room_id: new_room_id,
                path: new_room_path,
                piece_id: piece.id,
                archetype: piece.archetype,
                origin,
                width: rw,
                height: rh,
                audio_material: piece.audio_material,
                is_entry: false,
            });
            for dy in 0..rh {
                for dx in 0..rw {
                    occupancy.insert(GridCoord::new(origin.x + dx, origin.y + dy), new_room_id);
                }
            }

            // Connect parent <-> new room with a bidirectional Door socket & DoorPortal
            cell_sockets
                .entry(anchor_cell)
                .or_default()
                .push(SocketMount {
                    cell: anchor_cell,
                    dir,
                    kind: SocketKind::Door,
                    target_room: Some(new_room_id),
                });
            cell_sockets
                .entry(entry_neighbor)
                .or_default()
                .push(SocketMount {
                    cell: entry_neighbor,
                    dir: dir.opposite(),
                    kind: SocketKind::Door,
                    target_room: Some(parent.room_id),
                });

            let door_path = floor_path.room(parent.room_id).prop(10_000 + next_door_id);
            door_portals.push(DoorPortal {
                id: next_door_id,
                path: door_path,
                from_room: parent.room_id,
                to_room: Some(new_room_id),
                cell: anchor_cell,
                dir,
                is_open: false,
            });
            next_door_id += 1;
        }

        // 3. Add optional secondary loop doors between adjacent rooms & exterior/structural sockets
        let mut connected_pairs: BTreeSet<(u32, u32)> = BTreeSet::new();
        for portal in &door_portals {
            if let Some(to) = portal.to_room {
                let pair = (portal.from_room.min(to), portal.from_room.max(to));
                connected_pairs.insert(pair);
            }
        }

        let mut exterior_sockets: Vec<SocketMount> = Vec::new();
        let mut gameplay_points: Vec<GameplayPoint> = Vec::new();
        let all_coords: Vec<(GridCoord, u32)> = occupancy.iter().map(|(&c, &r)| (c, r)).collect();

        for &(coord, room_id) in &all_coords {
            let room_def = &rooms[room_id as usize];
            for dir in CardinalDir::ALL {
                let nb = coord.step(dir);
                if let Some(&nb_room) = occupancy.get(&nb) {
                    // Potential secondary loop door between distinct adjacent rooms
                    if nb_room != room_id {
                        let pair = (room_id.min(nb_room), room_id.max(nb_room));
                        if !connected_pairs.contains(&pair) && rng.chance(0.28) {
                            connected_pairs.insert(pair);
                            cell_sockets.entry(coord).or_default().push(SocketMount {
                                cell: coord,
                                dir,
                                kind: SocketKind::Door,
                                target_room: Some(nb_room),
                            });
                            cell_sockets.entry(nb).or_default().push(SocketMount {
                                cell: nb,
                                dir: dir.opposite(),
                                kind: SocketKind::Door,
                                target_room: Some(room_id),
                            });
                            let door_path = floor_path.room(room_id).prop(10_000 + next_door_id);
                            door_portals.push(DoorPortal {
                                id: next_door_id,
                                path: door_path,
                                from_room: room_id,
                                to_room: Some(nb_room),
                                cell: coord,
                                dir,
                                is_open: false,
                            });
                            next_door_id += 1;
                        }
                    }
                } else {
                    // Exterior boundary face: attach Window, Vault, or Pipe sockets
                    let already_door = cell_sockets
                        .get(&coord)
                        .is_some_and(|list| list.iter().any(|s| s.dir == dir));
                    if !already_door {
                        let socket_kind = if room_def.archetype == RoomArchetype::Utility
                            && rng.chance(0.45)
                        {
                            Some(SocketKind::Pipe)
                        } else if rng.chance(0.35) {
                            if floor_index == 0 && rng.chance(0.30) {
                                Some(SocketKind::Vault)
                            } else {
                                Some(SocketKind::Window)
                            }
                        } else {
                            None
                        };

                        if let Some(kind) = socket_kind {
                            let mount = SocketMount {
                                cell: coord,
                                dir,
                                kind,
                                target_room: None,
                            };
                            cell_sockets.entry(coord).or_default().push(mount);
                            exterior_sockets.push(mount);

                            let (dx, dy) = dir.offset();
                            let local_pos = [
                                (coord.x as f32 + 0.5 + dx as f32 * 0.45) * self.cell_size_m,
                                floor_index as f32 * 3.5 + 1.0,
                                (coord.y as f32 + 0.5 + dy as f32 * 0.45) * self.cell_size_m,
                            ];
                            match kind {
                                SocketKind::Vault => {
                                    gameplay_points.push(GameplayPoint {
                                        kind: GameplayPointKind::ParkourVault,
                                        room_id,
                                        cell: coord,
                                        local_pos,
                                    });
                                }
                                SocketKind::Window => {
                                    gameplay_points.push(GameplayPoint {
                                        kind: GameplayPointKind::Vantage,
                                        room_id,
                                        cell: coord,
                                        local_pos,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            // Structural interior sockets (Stair / Roof)
            if room_def.archetype == RoomArchetype::Stairwell && coord == room_def.origin {
                cell_sockets.entry(coord).or_default().push(SocketMount {
                    cell: coord,
                    dir: CardinalDir::North,
                    kind: SocketKind::Stair,
                    target_room: Some(room_id),
                });
            }
            if coord == room_def.origin && rng.chance(0.5) {
                let roof_mount = SocketMount {
                    cell: coord,
                    dir: CardinalDir::North,
                    kind: SocketKind::Roof,
                    target_room: None,
                };
                cell_sockets.entry(coord).or_default().push(roof_mount);
                exterior_sockets.push(roof_mount);
            }
        }

        // 4. Derive RoomCells, walkable nav cells, cover points, and room props
        let mut cells: Vec<RoomCell> = Vec::with_capacity(all_coords.len());
        let mut nav_cells: Vec<GridCoord> = Vec::with_capacity(all_coords.len());

        for &(coord, room_id) in &all_coords {
            let audio_material = rooms[room_id as usize].audio_material;
            let sockets = cell_sockets.remove(&coord).unwrap_or_default();
            cells.push(RoomCell {
                coord,
                room_id,
                walkable: true,
                audio_material,
                sockets,
                breached_walls: 0,
            });
            nav_cells.push(coord);
        }

        // Derive cover points near doorways and deterministic room props via per-room sub-seeds
        for portal in &door_portals {
            gameplay_points.push(GameplayPoint {
                kind: GameplayPointKind::Cover,
                room_id: portal.from_room,
                cell: portal.cell,
                local_pos: [
                    (portal.cell.x as f32 + 0.5) * self.cell_size_m,
                    floor_index as f32 * 3.5,
                    (portal.cell.y as f32 + 0.5) * self.cell_size_m,
                ],
            });
        }

        let mut props: Vec<PropInstance> = Vec::new();
        for room in &rooms {
            let mut room_rng = SeedTreeRng::from_path(world_seed, rule_set, room.path);
            let prop_count = room_rng.range_u32(1, 4);
            for p_idx in 0..prop_count {
                let prop_path = room.path.prop(p_idx);
                let mut prop_rng = SeedTreeRng::from_path(world_seed, rule_set, prop_path);
                let px = room.origin.x + prop_rng.range_i32(0, room.width);
                let py = room.origin.y + prop_rng.range_i32(0, room.height);
                let local_offset = [
                    prop_rng.range_f32(-0.35, 0.35) * self.cell_size_m,
                    0.0,
                    prop_rng.range_f32(-0.35, 0.35) * self.cell_size_m,
                ];
                let yaw_deg = (prop_rng.range_u32(0, 4) as f32) * 90.0;
                let kit_piece_id = 500 + (room.piece_id % 10) * 10 + prop_rng.range_u32(0, 6);
                props.push(PropInstance {
                    path: prop_path,
                    room_id: room.room_id,
                    kit_piece_id,
                    cell: GridCoord::new(px, py),
                    local_offset,
                    yaw_deg,
                    removed: false,
                });
            }
        }

        FloorPlan {
            world_seed,
            rule_set,
            lot_path,
            building_path,
            floor_path,
            floor_index,
            cell_size_m: self.cell_size_m,
            grid_width,
            grid_height,
            influence,
            entry_room_id: 0,
            entry_door_cell,
            rooms,
            cells,
            nav_cells,
            door_portals,
            gameplay_points,
            props,
            exterior_sockets,
        }
    }
}

/// Generated modular floor plan with derived navigation, audio, doorway, and prop metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorPlan {
    pub world_seed: u64,
    pub rule_set: RuleSetVersion,
    pub lot_path: SeedPath,
    pub building_path: SeedPath,
    pub floor_path: SeedPath,
    pub floor_index: i16,
    pub cell_size_m: f32,
    pub grid_width: i32,
    pub grid_height: i32,
    pub influence: InfluenceSample,
    pub entry_room_id: u32,
    pub entry_door_cell: GridCoord,
    pub rooms: Vec<RoomDef>,
    pub cells: Vec<RoomCell>,
    pub nav_cells: Vec<GridCoord>,
    pub door_portals: Vec<DoorPortal>,
    pub gameplay_points: Vec<GameplayPoint>,
    pub props: Vec<PropInstance>,
    pub exterior_sockets: Vec<SocketMount>,
}

impl FloorPlan {
    /// Looks up a cell by grid coordinate.
    pub fn cell_at(&self, coord: GridCoord) -> Option<&RoomCell> {
        self.cells.iter().find(|c| c.coord == coord)
    }

    /// Looks up a mutable cell by grid coordinate.
    pub fn cell_at_mut(&mut self, coord: GridCoord) -> Option<&mut RoomCell> {
        self.cells.iter_mut().find(|c| c.coord == coord)
    }
}

/// Validation report returned by `validate_floor_plan`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FloorPlanValidationReport {
    pub is_valid: bool,
    pub total_rooms: usize,
    pub reachable_rooms: usize,
    pub unreachable_room_ids: Vec<u32>,
    pub overlapping_cells: Vec<GridCoord>,
    pub has_entry_door: bool,
    pub reachable_nav_cells: usize,
    pub total_nav_cells: usize,
}

/// Deterministically validates a `FloorPlan`:
/// 1. Verifies zero overlapping room footprints across all `RoomDef` rectangles and `RoomCell`s.
/// 2. Verifies an exterior entry door exists on `entry_room_id`.
/// 3. Runs BFS reachability from `entry_door_cell` across walkable cells, interior door portals,
///    and breached walls to prove 100% of rooms and walkable nav cells are reachable (zero softlocks).
pub fn validate_floor_plan(plan: &FloorPlan) -> FloorPlanValidationReport {
    // 1. Check for overlapping room footprints
    let mut seen_footprint: BTreeMap<GridCoord, u32> = BTreeMap::new();
    let mut overlapping: BTreeSet<GridCoord> = BTreeSet::new();

    for room in &plan.rooms {
        for dy in 0..room.height {
            for dx in 0..room.width {
                let c = GridCoord::new(room.origin.x + dx, room.origin.y + dy);
                if seen_footprint.insert(c, room.room_id).is_some() {
                    overlapping.insert(c);
                }
            }
        }
    }

    // Also detect duplicate coordinates inside `plan.cells`
    let mut cell_map: BTreeMap<GridCoord, &RoomCell> = BTreeMap::new();
    for cell in &plan.cells {
        if cell_map.insert(cell.coord, cell).is_some() {
            overlapping.insert(cell.coord);
        }
    }

    // 2. Check exterior entry door
    let has_entry_door = plan
        .door_portals
        .iter()
        .any(|p| p.from_room == plan.entry_room_id && p.to_room.is_none());

    // 3. Cell-level BFS from `entry_door_cell`
    let mut visited_cells: BTreeSet<GridCoord> = BTreeSet::new();
    let mut visited_rooms: BTreeSet<u32> = BTreeSet::new();
    let mut queue: VecDeque<GridCoord> = VecDeque::new();

    if has_entry_door
        && let Some(start_cell) = cell_map.get(&plan.entry_door_cell)
        && start_cell.walkable
    {
        visited_cells.insert(start_cell.coord);
        visited_rooms.insert(start_cell.room_id);
        queue.push_back(start_cell.coord);
    }

    while let Some(curr) = queue.pop_front() {
        let Some(&curr_cell) = cell_map.get(&curr) else {
            continue;
        };
        for dir in CardinalDir::ALL {
            let next = curr.step(dir);
            if visited_cells.contains(&next) {
                continue;
            }
            let Some(&next_cell) = cell_map.get(&next) else {
                continue;
            };
            if !next_cell.walkable {
                continue;
            }

            let can_traverse = if next_cell.room_id == curr_cell.room_id {
                true
            } else {
                let has_door = curr_cell
                    .sockets
                    .iter()
                    .any(|s| s.dir == dir && s.kind == SocketKind::Door);
                let has_breach = (curr_cell.breached_walls & dir.bit()) != 0
                    || (next_cell.breached_walls & dir.opposite().bit()) != 0;
                has_door || has_breach
            };

            if can_traverse {
                visited_cells.insert(next);
                visited_rooms.insert(next_cell.room_id);
                queue.push_back(next);
            }
        }
    }

    let unreachable_room_ids: Vec<u32> = plan
        .rooms
        .iter()
        .map(|r| r.room_id)
        .filter(|id| !visited_rooms.contains(id))
        .collect();

    let total_nav_cells = plan.cells.iter().filter(|c| c.walkable).count();
    let reachable_nav_cells = visited_cells.len();
    let overlapping_cells: Vec<GridCoord> = overlapping.into_iter().collect();

    let is_valid = has_entry_door
        && overlapping_cells.is_empty()
        && unreachable_room_ids.is_empty()
        && reachable_nav_cells == total_nav_cells
        && !plan.rooms.is_empty();

    FloorPlanValidationReport {
        is_valid,
        total_rooms: plan.rooms.len(),
        reachable_rooms: visited_rooms.len(),
        unreachable_room_ids,
        overlapping_cells,
        has_entry_door,
        reachable_nav_cells,
        total_nav_cells,
    }
}

// ============================================================================
// 4. Sparse Diff-Log Persistence & Content-Bytes Accounting
// ============================================================================

/// Atomic player-driven mutation stored in `ProceduralDiffLog`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DiffOp {
    /// Toggles a doorway open/closed state.
    SetDoorOpen { open: bool },
    /// Removes a procedurally spawned prop.
    RemoveProp,
    /// Places a player-authored or relocated prop.
    PlaceProp {
        kit_piece_id: u32,
        cell: GridCoord,
        local_offset: [f32; 3],
        yaw_deg: f32,
    },
    /// Breaches a wall face on a grid cell, opening a passable traversal gap.
    BreachWall { cell: GridCoord, dir: CardinalDir },
}

impl DiffOp {
    /// Compact binary payload size in bytes (1-byte tag + fixed payload).
    pub const fn encoded_bytes(&self) -> usize {
        match self {
            Self::SetDoorOpen { .. } => 2,
            Self::RemoveProp => 1,
            Self::PlaceProp { .. } => 1 + 4 + 8 + 12 + 4,
            Self::BreachWall { .. } => 1 + 8 + 1,
        }
    }
}

/// Timestamped diff entry keyed by its canonical `SeedPath`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffEntry {
    pub path: SeedPath,
    pub tick: u64,
    pub op: DiffOp,
}

impl DiffEntry {
    /// Compact binary encoded size in bytes.
    pub const fn encoded_bytes(&self) -> usize {
        self.path.encoded_bytes() + 8 + self.op.encoded_bytes()
    }
}

/// Summary of applying a `ProceduralDiffLog` onto a regenerated `FloorPlan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffApplySummary {
    pub doors_updated: usize,
    pub props_removed: usize,
    pub props_placed: usize,
    pub walls_breached: usize,
    pub unmatched_entries: usize,
}

/// Byte-size comparison between procedural seed + sparse diff-log vs. an equivalent static baked scene.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContentBytesAccounting {
    pub procedural_seed_bytes: usize,
    pub diff_log_bytes: usize,
    pub total_procedural_bytes: usize,
    pub equivalent_static_baked_bytes: usize,
    pub compression_ratio: f64,
    pub room_count: usize,
    pub cell_count: usize,
    pub prop_count: usize,
    pub diff_entry_count: usize,
}

/// Sparse persistence log storing ONLY player mutations keyed by `SeedPath`.
///
/// Re-applies cleanly and idempotently on top of freshly regenerated procedural geometry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralDiffLog {
    pub world_seed: u64,
    pub rule_set: RuleSetVersion,
    pub entries: BTreeMap<SeedPath, DiffEntry>,
}

impl ProceduralDiffLog {
    /// Creates an empty diff-log bound to `(world_seed, rule_set)`.
    pub fn new(world_seed: u64, rule_set: RuleSetVersion) -> Self {
        Self {
            world_seed,
            rule_set,
            entries: BTreeMap::new(),
        }
    }

    /// Records or overwrites a player mutation at `path`.
    pub fn record(&mut self, path: SeedPath, tick: u64, op: DiffOp) {
        self.entries.insert(path, DiffEntry { path, tick, op });
    }

    /// Removes a recorded mutation at `path`, reverting to the pure procedural state.
    pub fn revert(&mut self, path: SeedPath) -> Option<DiffEntry> {
        self.entries.remove(&path)
    }

    /// Number of stored sparse mutation entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no player mutations have been recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Re-applies all relevant entries in deterministic `SeedPath` order onto `plan`.
    pub fn apply_to_floor_plan(&self, plan: &mut FloorPlan) -> DiffApplySummary {
        let mut summary = DiffApplySummary::default();

        for entry in self.entries.values() {
            if !entry.path.is_descendant_of(plan.floor_path) {
                continue;
            }
            match &entry.op {
                DiffOp::SetDoorOpen { open } => {
                    if let Some(portal) = plan
                        .door_portals
                        .iter_mut()
                        .find(|p| p.path == entry.path)
                    {
                        portal.is_open = *open;
                        summary.doors_updated += 1;
                    } else {
                        summary.unmatched_entries += 1;
                    }
                }
                DiffOp::RemoveProp => {
                    if let Some(prop) = plan.props.iter_mut().find(|p| p.path == entry.path) {
                        prop.removed = true;
                        summary.props_removed += 1;
                    } else {
                        summary.unmatched_entries += 1;
                    }
                }
                DiffOp::PlaceProp {
                    kit_piece_id,
                    cell,
                    local_offset,
                    yaw_deg,
                } => {
                    let room_id = plan
                        .cell_at(*cell)
                        .map(|c| c.room_id)
                        .or(entry.path.room)
                        .unwrap_or(0);
                    if let Some(existing) = plan.props.iter_mut().find(|p| p.path == entry.path) {
                        existing.room_id = room_id;
                        existing.kit_piece_id = *kit_piece_id;
                        existing.cell = *cell;
                        existing.local_offset = *local_offset;
                        existing.yaw_deg = *yaw_deg;
                        existing.removed = false;
                    } else {
                        plan.props.push(PropInstance {
                            path: entry.path,
                            room_id,
                            kit_piece_id: *kit_piece_id,
                            cell: *cell,
                            local_offset: *local_offset,
                            yaw_deg: *yaw_deg,
                            removed: false,
                        });
                    }
                    summary.props_placed += 1;
                }
                DiffOp::BreachWall { cell, dir } => {
                    let mut breached = false;
                    if let Some(c) = plan.cell_at_mut(*cell) {
                        c.breached_walls |= dir.bit();
                        breached = true;
                    }
                    let neighbor = cell.step(*dir);
                    if let Some(nb) = plan.cell_at_mut(neighbor) {
                        nb.breached_walls |= dir.opposite().bit();
                    }
                    if breached {
                        summary.walls_breached += 1;
                    } else {
                        summary.unmatched_entries += 1;
                    }
                }
            }
        }

        summary
    }

    /// Compact binary header bytes (`world_seed` + `rule_set` + `entry_count`).
    pub const fn seed_header_bytes() -> usize {
        8 + RuleSetVersion::encoded_bytes() + 4
    }

    /// Compact binary size of the stored diff entries in bytes.
    pub fn diff_entries_bytes(&self) -> usize {
        self.entries.values().map(DiffEntry::encoded_bytes).sum()
    }

    /// Computes `ContentBytesAccounting` comparing procedural seed + diff-log bytes against
    /// an equivalent static baked scene (unique world-space geometry, collision, navmesh,
    /// lightmap/probe data, and baked prop instances).
    pub fn content_bytes_accounting(&self, plans: &[&FloorPlan]) -> ContentBytesAccounting {
        // Conservative static-baked AAA baseline estimates:
        // - 8 KiB per 4m x 4m baked architectural cell (mesh verts/indices, collision hull, navmesh)
        // - 16 KiB per room (lightmap/reflection probe, portal bounds, acoustic zone)
        // - 4 KiB per baked prop instance (transform, mesh/LOD ref, collision, lightmap UV)
        const STATIC_BYTES_PER_CELL: usize = 8 * 1024;
        const STATIC_BYTES_PER_ROOM: usize = 16 * 1024;
        const STATIC_BYTES_PER_PROP: usize = 4 * 1024;

        let room_count: usize = plans.iter().map(|p| p.rooms.len()).sum();
        let cell_count: usize = plans.iter().map(|p| p.cells.len()).sum();
        let prop_count: usize = plans
            .iter()
            .map(|p| p.props.iter().filter(|pr| !pr.removed).count())
            .sum();

        let procedural_seed_bytes = Self::seed_header_bytes()
            + plans
                .iter()
                .map(|p| p.floor_path.encoded_bytes())
                .sum::<usize>();
        let diff_log_bytes = self.diff_entries_bytes();
        let total_procedural_bytes = procedural_seed_bytes + diff_log_bytes;

        let equivalent_static_baked_bytes = cell_count * STATIC_BYTES_PER_CELL
            + room_count * STATIC_BYTES_PER_ROOM
            + prop_count * STATIC_BYTES_PER_PROP;

        let compression_ratio = if total_procedural_bytes > 0 {
            equivalent_static_baked_bytes as f64 / total_procedural_bytes as f64
        } else {
            0.0
        };

        ContentBytesAccounting {
            procedural_seed_bytes,
            diff_log_bytes,
            total_procedural_bytes,
            equivalent_static_baked_bytes,
            compression_ratio,
            room_count,
            cell_count,
            prop_count,
            diff_entry_count: self.entries.len(),
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hierarchical_seed_is_order_independent_and_deterministic() {
        let world_seed = 0x5EED_CAFE_BABE_1337;
        let rules = RuleSetVersion::new(1, 2, 0);

        let room_a = SeedPath::world()
            .district(3)
            .block(-2)
            .lot(7)
            .building(0)
            .floor(1)
            .room(4);
        let prop_a = room_a.prop(12);
        let room_b = SeedPath::world()
            .district(-9)
            .block(14)
            .lot(2)
            .building(1)
            .floor(0)
            .room(0);

        // Generate in forward order
        let seed_room_a_1 = derive_seed(world_seed, rules, room_a);
        let seed_prop_a_1 = derive_seed(world_seed, rules, prop_a);
        let seed_room_b_1 = derive_seed(world_seed, rules, room_b);

        // Generate in reverse order — must be bit-identical
        let seed_room_b_2 = derive_seed(world_seed, rules, room_b);
        let seed_prop_a_2 = derive_seed(world_seed, rules, prop_a);
        let seed_room_a_2 = derive_seed(world_seed, rules, room_a);

        assert_eq!(seed_room_a_1, seed_room_a_2);
        assert_eq!(seed_prop_a_1, seed_prop_a_2);
        assert_eq!(seed_room_b_1, seed_room_b_2);

        // Distinct paths and distinct rule versions produce distinct seeds
        assert_ne!(seed_room_a_1, seed_prop_a_1);
        assert_ne!(seed_room_a_1, seed_room_b_1);
        assert_ne!(
            seed_room_a_1,
            derive_seed(world_seed, RuleSetVersion::new(1, 2, 1), room_a)
        );
        assert_eq!(prop_a.parent(), Some(room_a));
        assert!(prop_a.is_descendant_of(room_a));
        assert_eq!(prop_a.level(), SeedLevel::Prop);
    }

    #[test]
    fn seed_tree_rng_reproduces_identical_streams_per_path() {
        let path = SeedPath::world()
            .district(1)
            .block(2)
            .lot(3)
            .building(0)
            .floor(0)
            .room(2);
        let mut r1 = SeedTreeRng::from_path(42, RuleSetVersion::default(), path);
        let mut r2 = SeedTreeRng::from_path(42, RuleSetVersion::default(), path);

        for _ in 0..32 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
        assert_eq!(r1.fork(99).next_u64(), r2.fork(99).next_u64());
    }

    #[test]
    fn influence_fields_are_deterministic_bounded_and_continuous() {
        let fields = WorldInfluenceFields::new(987_654_321, RuleSetVersion::new(1, 0, 0));

        let a = fields.sample(128.0, -64.0);
        let a_repeat = fields.sample(128.0, -64.0);
        assert_eq!(a, a_repeat);

        // Bounded invariants
        assert!((0.0..=90.0).contains(&a.slope_deg));
        assert!((0.0..=1.0).contains(&a.water_proximity));
        assert!((0.0..=1.0).contains(&a.land_use_density));
        assert!((0.0..=1.0).contains(&a.road_access));
        assert!((0.0..=1.0).contains(&a.climate_moisture));

        // Spatial continuity: tiny step produces small delta across all channels
        let b = fields.sample(128.1, -63.9);
        assert!(
            (a.elevation_m - b.elevation_m).abs() < 1.0,
            "elevation jump too large: {} vs {}",
            a.elevation_m,
            b.elevation_m
        );
        assert!((a.slope_deg - b.slope_deg).abs() < 2.0);
        assert!((a.water_proximity - b.water_proximity).abs() < 0.05);
        assert!((a.land_use_density - b.land_use_density).abs() < 0.05);
        assert!((a.road_access - b.road_access).abs() < 0.05);
        assert!((a.climate_moisture - b.climate_moisture).abs() < 0.05);
    }

    #[test]
    fn multi_room_floor_plan_passes_bfs_zero_softlock_validation() {
        let catalog = ModularKitCatalog::default_urban_kit();
        let world_seed = 0x1234_5678_9ABC_DEF0;
        let rules = RuleSetVersion::new(1, 0, 0);
        let fields = WorldInfluenceFields::new(world_seed, rules);

        // Test across 12 distinct lots to verify zero overlaps and zero softlocks
        for lot_idx in 0..12 {
            let lot_path = SeedPath::world().district(0).block(lot_idx / 4).lot(lot_idx);
            let sample = fields.sample(lot_idx as f32 * 48.0, (lot_idx % 4) as f32 * 48.0);
            let plan = catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 0, sample);

            assert!(
                plan.rooms.len() >= 3,
                "expected multi-room plan for lot {lot_idx}, got {}",
                plan.rooms.len()
            );
            assert!(!plan.nav_cells.is_empty());
            assert!(!plan.door_portals.is_empty());
            assert!(!plan.gameplay_points.is_empty());

            let report = validate_floor_plan(&plan);
            assert!(
                report.is_valid,
                "lot {lot_idx} failed validation: {report:?}"
            );
            assert_eq!(report.reachable_rooms, report.total_rooms);
            assert!(report.overlapping_cells.is_empty());
            assert!(report.has_entry_door);
        }
    }

    #[test]
    fn validator_detects_disconnected_room_softlock_and_overlap() {
        let catalog = ModularKitCatalog::default_urban_kit();
        let rules = RuleSetVersion::default();
        let fields = WorldInfluenceFields::new(77, rules);
        let lot_path = SeedPath::world().district(1).block(1).lot(1);
        let mut plan = catalog.generate_floor_plan(
            77,
            rules,
            lot_path,
            0,
            0,
            fields.sample(32.0, 32.0),
        );

        assert!(validate_floor_plan(&plan).is_valid);

        // Inject an isolated room with no doorway -> must fail BFS reachability
        let isolated_id = plan.rooms.len() as u32;
        let isolated_coord = GridCoord::new(50, 50);
        plan.rooms.push(RoomDef {
            room_id: isolated_id,
            path: plan.floor_path.room(isolated_id),
            piece_id: 105,
            archetype: RoomArchetype::Storage,
            origin: isolated_coord,
            width: 1,
            height: 1,
            audio_material: AudioMaterialTag::Concrete,
            is_entry: false,
        });
        plan.cells.push(RoomCell {
            coord: isolated_coord,
            room_id: isolated_id,
            walkable: true,
            audio_material: AudioMaterialTag::Concrete,
            sockets: Vec::new(),
            breached_walls: 0,
        });

        let report = validate_floor_plan(&plan);
        assert!(!report.is_valid);
        assert_eq!(report.unreachable_room_ids, vec![isolated_id]);

        // Inject an overlapping room on top of room 0's origin -> must report overlap
        let overlap_id = plan.rooms.len() as u32;
        let overlap_origin = plan.rooms[0].origin;
        plan.rooms.push(RoomDef {
            room_id: overlap_id,
            path: plan.floor_path.room(overlap_id),
            piece_id: 105,
            archetype: RoomArchetype::Storage,
            origin: overlap_origin,
            width: 1,
            height: 1,
            audio_material: AudioMaterialTag::Concrete,
            is_entry: false,
        });

        let report2 = validate_floor_plan(&plan);
        assert!(!report2.is_valid);
        assert!(report2.overlapping_cells.contains(&overlap_origin));
    }

    #[test]
    fn sparse_diff_log_replays_cleanly_on_regenerated_geometry() {
        let catalog = ModularKitCatalog::default_urban_kit();
        let world_seed = 0xCAFE_F00D;
        let rules = RuleSetVersion::new(1, 0, 0);
        let fields = WorldInfluenceFields::new(world_seed, rules);
        let lot_path = SeedPath::world().district(2).block(3).lot(4);
        let sample = fields.sample(200.0, 120.0);

        let initial_plan =
            catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 0, sample);
        let door_path = initial_plan.door_portals[0].path;
        let removed_prop_path = initial_plan.props[0].path;
        let placed_prop_path = initial_plan.floor_path.room(0).prop(99_999);
        let breach_path = initial_plan.floor_path.room(0).prop(88_888);
        let breach_cell = initial_plan.entry_door_cell;

        let mut diff_log = ProceduralDiffLog::new(world_seed, rules);
        diff_log.record(door_path, 100, DiffOp::SetDoorOpen { open: true });
        diff_log.record(removed_prop_path, 105, DiffOp::RemoveProp);
        diff_log.record(
            placed_prop_path,
            110,
            DiffOp::PlaceProp {
                kit_piece_id: 777,
                cell: breach_cell,
                local_offset: [0.5, 0.0, -0.5],
                yaw_deg: 90.0,
            },
        );
        diff_log.record(
            breach_path,
            120,
            DiffOp::BreachWall {
                cell: breach_cell,
                dir: CardinalDir::North,
            },
        );

        // Regenerate fresh geometry from scratch and replay sparse diff-log
        let mut regenerated =
            catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 0, sample);
        let summary = diff_log.apply_to_floor_plan(&mut regenerated);
        assert_eq!(summary.doors_updated, 1);
        assert_eq!(summary.props_removed, 1);
        assert_eq!(summary.props_placed, 1);
        assert_eq!(summary.walls_breached, 1);
        assert_eq!(summary.unmatched_entries, 0);

        assert!(
            regenerated
                .door_portals
                .iter()
                .find(|p| p.path == door_path)
                .unwrap()
                .is_open
        );
        assert!(
            regenerated
                .props
                .iter()
                .find(|p| p.path == removed_prop_path)
                .unwrap()
                .removed
        );
        assert!(
            regenerated
                .props
                .iter()
                .any(|p| p.path == placed_prop_path && p.kit_piece_id == 777 && !p.removed)
        );
        assert_ne!(
            regenerated.cell_at(breach_cell).unwrap().breached_walls & CardinalDir::North.bit(),
            0
        );

        // Idempotent second replay produces identical state (no duplicate placed props)
        let prop_count_after_first = regenerated.props.len();
        let _ = diff_log.apply_to_floor_plan(&mut regenerated);
        assert_eq!(regenerated.props.len(), prop_count_after_first);
    }

    #[test]
    fn content_bytes_accounting_exceeds_100x_compression_over_static_baked() {
        let catalog = ModularKitCatalog::default_urban_kit();
        let world_seed = 0xBEEF_4242;
        let rules = RuleSetVersion::new(1, 0, 0);
        let fields = WorldInfluenceFields::new(world_seed, rules);
        let lot_path = SeedPath::world().district(0).block(1).lot(2);
        let sample = fields.sample(64.0, 96.0);

        // Generate a 3-floor building and record a few sparse player mutations
        let mut floor0 = catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 0, sample);
        let mut floor1 = catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 1, sample);
        let mut floor2 = catalog.generate_floor_plan(world_seed, rules, lot_path, 0, 2, sample);

        let mut diff_log = ProceduralDiffLog::new(world_seed, rules);
        diff_log.record(
            floor0.door_portals[0].path,
            10,
            DiffOp::SetDoorOpen { open: true },
        );
        diff_log.record(floor1.props[0].path, 25, DiffOp::RemoveProp);
        diff_log.record(
            floor2.floor_path.room(0).prop(50_000),
            40,
            DiffOp::BreachWall {
                cell: floor2.entry_door_cell,
                dir: CardinalDir::East,
            },
        );

        diff_log.apply_to_floor_plan(&mut floor0);
        diff_log.apply_to_floor_plan(&mut floor1);
        diff_log.apply_to_floor_plan(&mut floor2);

        let accounting = diff_log.content_bytes_accounting(&[&floor0, &floor1, &floor2]);
        assert!(accounting.room_count >= 12);
        assert!(accounting.cell_count >= 48);
        assert_eq!(accounting.diff_entry_count, 3);
        assert!(
            accounting.compression_ratio > 100.0,
            "expected >100x compression ratio, got {:.1}x ({} B vs {} B)",
            accounting.compression_ratio,
            accounting.total_procedural_bytes,
            accounting.equivalent_static_baked_bytes
        );
    }
}
