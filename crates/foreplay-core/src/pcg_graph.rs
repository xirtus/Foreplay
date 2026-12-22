//! Electric-Dreams-Class Hierarchical PCG Point-Cloud & Spline Assembly Graph
//! (`foreplay-core::pcg_graph`).
//!
//! Surpasses UE5's `PCGGraph` / `PCG_GDS_IslandGroundcover` with deterministic,
//! chunk-seam-invariant spatial hashing, continuous spline corridor carving with
//! embankment falloffs, multi-octave 2D gradient fBm density modulation, and
//! O(N) multi-scale Poisson/radius overlap pruning across hierarchical biome layers.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::{BTreeMap, HashMap};

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::pcg::{CatmullRomSpline3D, PcgScatterInstance};

mod affordances;
pub use affordances::{
    PcgLandingAssessment, PcgLandingDecision, PcgLandingRequirements, PcgLandingResponse,
    PcgLandingSample, PcgLandingTarget, propose_landing_affordance,
};

/// Dynamic GA-compatible per-point geological & CausalField attribute channels
/// (`@moisture`, `@twi`, `@scree`, `@horizon_ao`, `@strata_hardness`, `@moss_weight`,
/// `@response_card_id`, plus arbitrary dynamic `@attr` scalar slots).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcgPointChannels {
    /// `@moisture` in `[0.0, 1.0]`.
    pub moisture: f32,
    /// `@twi` Topographic Wetness Index.
    pub twi: f32,
    /// `@scree` talus/scree accumulation mask `[0.0, 1.0]`.
    pub scree: f32,
    /// `@horizon_ao` horizon ambient occlusion / sky visibility `[0.0, 1.0]`.
    pub horizon_ao: f32,
    /// `@strata_hardness` geological rock hardness `[0.0, 1.0]`.
    pub strata_hardness: f32,
    /// `@moss_weight` biological moss/lichen coverage `[0.0, 1.0]`.
    pub moss_weight: f32,
    /// `@response_card_id` CausalField `ResponseCardGpu128` palette index.
    pub response_card_id: u16,
    /// Dynamic GA-compatible `@attr` scalar map for custom channels (`@mineral`, `@crevice_ao`, etc.).
    #[serde(default)]
    pub dynamic_f32: BTreeMap<String, f32>,
}

impl Default for PcgPointChannels {
    fn default() -> Self {
        Self {
            moisture: 0.0,
            twi: 0.0,
            scree: 0.0,
            horizon_ao: 1.0,
            strata_hardness: 0.5,
            moss_weight: 0.0,
            response_card_id: 0,
            dynamic_f32: BTreeMap::new(),
        }
    }
}

impl PcgPointChannels {
    #[inline]
    fn strip_at(attr: &str) -> &str {
        attr.strip_prefix('@').unwrap_or(attr)
    }

    /// Reads a canonical or dynamic GA scalar attribute (accepts `@name` or `name`).
    #[must_use]
    pub fn get(&self, attr: &str) -> Option<f32> {
        let key = Self::strip_at(attr);
        match key {
            "moisture" => Some(self.moisture),
            "twi" => Some(self.twi),
            "scree" => Some(self.scree),
            "horizon_ao" => Some(self.horizon_ao),
            "strata_hardness" => Some(self.strata_hardness),
            "moss_weight" => Some(self.moss_weight),
            "response_card_id" => Some(f32::from(self.response_card_id)),
            _ => self.dynamic_f32.get(key).copied(),
        }
    }

    /// Writes a canonical or dynamic GA scalar attribute (accepts `@name` or `name`).
    pub fn set(&mut self, attr: &str, value: f32) {
        let key = Self::strip_at(attr);
        match key {
            "moisture" => self.moisture = value,
            "twi" => self.twi = value,
            "scree" => self.scree = value,
            "horizon_ao" => self.horizon_ao = value,
            "strata_hardness" => self.strata_hardness = value,
            "moss_weight" => self.moss_weight = value,
            "response_card_id" => {
                self.response_card_id = value.round().clamp(0.0, f32::from(u16::MAX)) as u16;
            }
            _ => {
                self.dynamic_f32.insert(key.to_owned(), value);
            }
        }
    }
}

/// Single procedural point in a hierarchical PCG point cloud.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcgPoint {
    pub position: Vec3,
    pub rotation_yaw: f32,
    pub scale: Vec3,
    pub bounds_radius: f32,
    pub density: f32,
    /// Terrain slope angle in radians (`0.0` = flat horizontal, `FRAC_PI_2` = vertical cliff).
    pub steepness: f32,
    pub biome_tag: String,
    pub seed: u64,
    /// GA-compatible attribute channels (`@moisture`, `@twi`, `@scree`, `@horizon_ao`,
    /// `@strata_hardness`, `@moss_weight`, `@response_card_id`, and custom `@attr`s).
    #[serde(default)]
    pub channels: PcgPointChannels,
}

impl Default for PcgPoint {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_yaw: 0.0,
            scale: Vec3::ONE,
            bounds_radius: 0.5,
            density: 1.0,
            steepness: 0.0,
            biome_tag: String::new(),
            seed: 0,
            channels: PcgPointChannels::default(),
        }
    }
}

impl PcgPoint {
    /// Creates a new [`PcgPoint`] at `position` with `seed` and default channels.
    #[must_use]
    pub fn new(position: Vec3, seed: u64) -> Self {
        Self {
            position,
            seed,
            ..Self::default()
        }
    }

    /// Builder helper setting a GA channel (`@moisture`, `@twi`, etc.) on this point.
    #[must_use]
    pub fn with_channel(mut self, attr: &str, value: f32) -> Self {
        self.channels.set(attr, value);
        self
    }

    /// Builder helper setting `@response_card_id`.
    #[must_use]
    pub fn with_response_card_id(mut self, card_id: u16) -> Self {
        self.channels.response_card_id = card_id;
        self
    }

    /// Reads a GA channel value (returning `0.0` if unset).
    #[must_use]
    pub fn channel(&self, attr: &str) -> f32 {
        self.channels.get(attr).unwrap_or(0.0)
    }

    /// Sets a GA channel value (`@moisture`, `@twi`, `@scree`, etc.).
    pub fn set_channel(&mut self, attr: &str, value: f32) {
        self.channels.set(attr, value);
    }

    /// Converts this point into a [`PcgScatterInstance`] suitable for GPU instancing.
    #[must_use]
    pub fn to_scatter_instance(&self) -> PcgScatterInstance {
        PcgScatterInstance {
            position: self.position,
            rotation: Quat::from_rotation_y(self.rotation_yaw),
            scale: self.scale,
        }
    }

    /// Converts this point into a [`PcgScatterInstance`] aligned to a surface normal.
    #[must_use]
    pub fn to_scatter_instance_aligned(&self, normal: Vec3) -> PcgScatterInstance {
        let up = normal.normalize_or(Vec3::Y);
        let align = Quat::from_rotation_arc(Vec3::Y, up);
        let yaw = Quat::from_rotation_y(self.rotation_yaw);
        PcgScatterInstance {
            position: self.position,
            rotation: align * yaw,
            scale: self.scale,
        }
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn unit_f32(hash: u64) -> f32 {
    ((hash >> 40) as f32) / 16_777_216.0
}

#[inline]
fn cell_seed(graph_seed: u64, cx: i64, cz: i64) -> u64 {
    let hx = splitmix64((cx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ graph_seed);
    let hz = splitmix64((cz as u64).wrapping_mul(0xA5A3_564E_27F8_862D) ^ hx);
    splitmix64(hx ^ hz.rotate_left(17))
}

#[inline]
fn hash_lattice_2d(ix: i32, iz: i32, seed: u64) -> u64 {
    let x = (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let z = (iz as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    splitmix64(seed ^ x ^ z.rotate_left(29))
}

#[inline]
fn smoothstep_quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smoothstep_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn grad_dot_2d(ix: i32, iz: i32, dx: f32, dz: f32, seed: u64) -> f32 {
    const SQRT2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let h = (hash_lattice_2d(ix, iz, seed) & 7) as usize;
    const GRADS: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [SQRT2_INV, SQRT2_INV],
        [-SQRT2_INV, SQRT2_INV],
        [SQRT2_INV, -SQRT2_INV],
        [-SQRT2_INV, -SQRT2_INV],
    ];
    let g = GRADS[h];
    g[0] * dx + g[1] * dz
}

/// Deterministic 2D Perlin-style gradient noise in `[-1.0, 1.0]`.
#[must_use]
pub fn gradient_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let x0 = x.floor() as i32;
    let z0 = z.floor() as i32;
    let fx = x - x0 as f32;
    let fz = z - z0 as f32;

    let u = smoothstep_quintic(fx);
    let v = smoothstep_quintic(fz);

    let n00 = grad_dot_2d(x0, z0, fx, fz, seed);
    let n10 = grad_dot_2d(x0 + 1, z0, fx - 1.0, fz, seed);
    let n01 = grad_dot_2d(x0, z0 + 1, fx, fz - 1.0, seed);
    let n11 = grad_dot_2d(x0 + 1, z0 + 1, fx - 1.0, fz - 1.0, seed);

    let nx0 = n00 + (n10 - n00) * u;
    let nx1 = n01 + (n11 - n01) * u;
    let val = nx0 + (nx1 - nx0) * v;
    (val * std::f32::consts::SQRT_2).clamp(-1.0, 1.0)
}

/// Configuration for [`sample_surface_grid`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceGridConfig {
    pub bounds_min_xz: [f32; 2],
    pub bounds_max_xz: [f32; 2],
    pub cell_size: f32,
    /// Cell jitter strength in `0.0..=1.0` (`0.0` = strict grid centers, `1.0` = full cell).
    pub looseness: f32,
    pub default_bounds_radius: f32,
    pub base_density: f32,
    pub scale_range: [f32; 2],
    pub biome_tag: String,
    pub seed: u64,
    pub jitter_y_rotation: bool,
}

impl Default for SurfaceGridConfig {
    fn default() -> Self {
        Self {
            bounds_min_xz: [-50.0, -50.0],
            bounds_max_xz: [50.0, 50.0],
            cell_size: 2.0,
            looseness: 0.85,
            default_bounds_radius: 0.75,
            base_density: 1.0,
            scale_range: [0.85, 1.15],
            biome_tag: "Biome.Default".into(),
            seed: 1337,
            jitter_y_rotation: true,
        }
    }
}

/// Stage 1: Deterministically samples world-aligned surface cells with coordinate-hashed seeding.
///
/// Using world-space integer cell coordinates `(cx, cz)` guarantees chunk-seam-invariant
/// placement across adjacent terrain tiles.
pub fn sample_surface_grid<F>(config: &SurfaceGridConfig, surface_fn: F) -> Vec<PcgPoint>
where
    F: Fn(f32, f32) -> (f32, Vec3),
{
    let cell = config.cell_size.max(0.05);
    let min_x = config.bounds_min_xz[0].min(config.bounds_max_xz[0]);
    let max_x = config.bounds_min_xz[0].max(config.bounds_max_xz[0]);
    let min_z = config.bounds_min_xz[1].min(config.bounds_max_xz[1]);
    let max_z = config.bounds_min_xz[1].max(config.bounds_max_xz[1]);

    if (max_x - min_x) <= 1e-5 || (max_z - min_z) <= 1e-5 {
        return Vec::new();
    }

    let cx_start = (min_x / cell).floor() as i64;
    let cx_end = (max_x / cell).ceil() as i64;
    let cz_start = (min_z / cell).floor() as i64;
    let cz_end = (max_z / cell).ceil() as i64;

    let looseness = config.looseness.clamp(0.0, 1.0);
    let s_lo = config.scale_range[0].min(config.scale_range[1]).max(0.01);
    let s_hi = config.scale_range[0].max(config.scale_range[1]).max(s_lo);
    let base_density = config.base_density.clamp(0.0, 1.0);

    let est_count = ((cx_end - cx_start + 1).max(0) * (cz_end - cz_start + 1).max(0)) as usize;
    let mut points = Vec::with_capacity(est_count.min(65_536));

    for cx in cx_start..=cx_end {
        for cz in cz_start..=cz_end {
            let p_seed = cell_seed(config.seed, cx, cz);
            let r0 = splitmix64(p_seed);
            let r1 = splitmix64(r0);
            let r2 = splitmix64(r1);
            let r3 = splitmix64(r2);

            let jx = (unit_f32(r0) - 0.5) * looseness;
            let jz = (unit_f32(r1) - 0.5) * looseness;
            let x = (cx as f32 + 0.5 + jx) * cell;
            let z = (cz as f32 + 0.5 + jz) * cell;

            if x < min_x || x > max_x || z < min_z || z > max_z {
                continue;
            }

            let (y, normal) = surface_fn(x, z);
            let n = normal.normalize_or(Vec3::Y);
            let steepness = n.dot(Vec3::Y).clamp(-1.0, 1.0).acos();

            let rotation_yaw = if config.jitter_y_rotation {
                unit_f32(r2) * std::f32::consts::TAU
            } else {
                0.0
            };
            let uniform_scale = s_lo + unit_f32(r3) * (s_hi - s_lo);

            points.push(PcgPoint {
                position: Vec3::new(x, y, z),
                rotation_yaw,
                scale: Vec3::splat(uniform_scale),
                bounds_radius: (config.default_bounds_radius.max(0.0)) * uniform_scale,
                density: base_density,
                steepness,
                biome_tag: config.biome_tag.clone(),
                seed: p_seed,
                channels: PcgPointChannels::default(),
            });
        }
    }

    points
}

/// Parameters for [`filter_by_slope_and_altitude`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeAltitudeFilter {
    pub min_altitude: f32,
    pub max_altitude: f32,
    pub min_steepness_rad: f32,
    pub max_steepness_rad: f32,
    /// Soft density feathering distance near `min_altitude` / `max_altitude`.
    pub altitude_falloff: f32,
    /// Soft density feathering angle near `min_steepness_rad` / `max_steepness_rad`.
    pub steepness_falloff_rad: f32,
    pub min_density_threshold: f32,
}

impl Default for SlopeAltitudeFilter {
    fn default() -> Self {
        Self {
            min_altitude: -1000.0,
            max_altitude: 1000.0,
            min_steepness_rad: 0.0,
            max_steepness_rad: std::f32::consts::FRAC_PI_4,
            altitude_falloff: 0.0,
            steepness_falloff_rad: 0.0,
            min_density_threshold: 0.0,
        }
    }
}

/// Stage 2: Filters points by elevation (`position.y`) and terrain slope (`steepness`),
/// applying optional smoothstep feathering to `density`.
#[must_use]
pub fn filter_by_slope_and_altitude(
    points: Vec<PcgPoint>,
    filter: &SlopeAltitudeFilter,
) -> Vec<PcgPoint> {
    let mut out = Vec::with_capacity(points.len());
    let alt_fall = filter.altitude_falloff.max(0.0);
    let slope_fall = filter.steepness_falloff_rad.max(0.0);

    for mut pt in points {
        let y = pt.position.y;
        let s = pt.steepness;

        if y < filter.min_altitude
            || y > filter.max_altitude
            || s < filter.min_steepness_rad
            || s > filter.max_steepness_rad
        {
            continue;
        }

        let mut factor = 1.0_f32;
        if alt_fall > 1e-6 {
            let low_t = ((y - filter.min_altitude) / alt_fall).clamp(0.0, 1.0);
            let high_t = ((filter.max_altitude - y) / alt_fall).clamp(0.0, 1.0);
            factor *= smoothstep_cubic(low_t) * smoothstep_cubic(high_t);
        }
        if slope_fall > 1e-6 {
            let low_s = if filter.min_steepness_rad > 0.0 {
                smoothstep_cubic(((s - filter.min_steepness_rad) / slope_fall).clamp(0.0, 1.0))
            } else {
                1.0
            };
            let high_s =
                smoothstep_cubic(((filter.max_steepness_rad - s) / slope_fall).clamp(0.0, 1.0));
            factor *= low_s * high_s;
        }

        pt.density = (pt.density * factor).clamp(0.0, 1.0);
        if pt.density > filter.min_density_threshold {
            out.push(pt);
        }
    }

    out
}

/// Configuration for deterministic 2D multi-octave fBm density & scale modulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FbmConfig {
    pub seed: u64,
    pub frequency: f32,
    pub octaves: u32,
    pub lacunarity: f32,
    pub gain: f32,
    pub contrast: f32,
    pub bias: f32,
    /// Optional scale modulation inside lush fBm groves (`0.0` = disabled).
    pub scale_influence: f32,
    pub min_density_threshold: f32,
}

impl Default for FbmConfig {
    fn default() -> Self {
        Self {
            seed: 4242,
            frequency: 0.04,
            octaves: 4,
            lacunarity: 2.0,
            gain: 0.5,
            contrast: 1.2,
            bias: 0.0,
            scale_influence: 0.25,
            min_density_threshold: 0.15,
        }
    }
}

/// Evaluates normalized deterministic multi-octave 2D fractal Brownian motion in `[0.0, 1.0]`.
#[must_use]
pub fn fbm_2d(x: f32, z: f32, config: &FbmConfig) -> f32 {
    let octaves = config.octaves.max(1);
    let mut freq = config.frequency.max(1e-5);
    let mut amp = 1.0_f32;
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;

    for octave in 0..octaves {
        let oct_seed = splitmix64(config.seed ^ (u64::from(octave).wrapping_add(1) * 0x9E37_79B9));
        let n = gradient_noise_2d(x * freq, z * freq, oct_seed);
        sum += n * amp;
        norm += amp;
        freq *= config.lacunarity.max(1.0);
        amp *= config.gain.clamp(0.0, 1.0);
    }

    let signed = if norm > 1e-6 { sum / norm } else { 0.0 };
    (signed * 0.5 + 0.5).clamp(0.0, 1.0)
}

/// Stage 3: Modulates point density and optional lushness scale using deterministic 2D fBm noise.
#[must_use]
pub fn modulate_density_fbm(points: Vec<PcgPoint>, config: &FbmConfig) -> Vec<PcgPoint> {
    let mut out = Vec::with_capacity(points.len());

    for mut pt in points {
        let n = fbm_2d(pt.position.x, pt.position.z, config);
        let modulated = ((n - 0.5) * config.contrast + 0.5 + config.bias).clamp(0.0, 1.0);
        pt.density = (pt.density * modulated).clamp(0.0, 1.0);

        if pt.density > config.min_density_threshold {
            if config.scale_influence > 0.0 {
                let s_factor = (1.0 + config.scale_influence * (modulated - 0.5)).max(0.25);
                pt.scale *= s_factor;
                pt.bounds_radius *= s_factor;
            }
            out.push(pt);
        }
    }

    out
}

/// Spline corridor carving policy for roads, rivers, ditches, and embankments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorridorMode {
    /// Excludes all points inside `core_half_width` and smoothly ramps density from `0.0 -> 1.0`
    /// across `embankment_width`.
    ExcludeWithEmbankmentFalloff,
    /// Retains ONLY points within the shoulder/bank band `[core_half_width, core_half_width + embankment_width]`
    /// modulated by a smooth bell curve (ideal for reeds, cattails, and roadside rocks).
    EmbankmentOnly,
}

/// Parameters for [`carve_spline_corridor`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplineCorridorConfig {
    pub core_half_width: f32,
    pub embankment_width: f32,
    pub mode: CorridorMode,
    pub sample_step: f32,
    pub use_2d_xz_distance: bool,
    pub min_density_threshold: f32,
    pub embankment_scale_min: f32,
    #[serde(default)]
    pub embankment_biome_tag: Option<String>,
}

impl Default for SplineCorridorConfig {
    fn default() -> Self {
        Self {
            core_half_width: 2.5,
            embankment_width: 3.5,
            mode: CorridorMode::ExcludeWithEmbankmentFalloff,
            sample_step: 0.5,
            use_2d_xz_distance: true,
            min_density_threshold: 0.01,
            embankment_scale_min: 0.65,
            embankment_biome_tag: None,
        }
    }
}

#[inline]
pub(crate) fn point_segment_dist_t(p: Vec3, a: Vec3, b: Vec3, use_2d_xz: bool) -> (f32, f32) {
    if use_2d_xz {
        let ax = a.x;
        let az = a.z;
        let abx = b.x - ax;
        let abz = b.z - az;
        let len_sq = abx * abx + abz * abz;
        let t = if len_sq > 1e-8 {
            (((p.x - ax) * abx + (p.z - az) * abz) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = p.x - (ax + abx * t);
        let dz = p.z - (az + abz * t);
        (t, dx * dx + dz * dz)
    } else {
        let ab = b - a;
        let len_sq = ab.length_squared();
        let t = if len_sq > 1e-8 {
            ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (t, p.distance_squared(a + ab * t))
    }
}

#[cfg(test)]
#[inline]
fn point_segment_distance(p: Vec3, a: Vec3, b: Vec3, use_2d_xz: bool) -> f32 {
    point_segment_dist_t(p, a, b, use_2d_xz).1.sqrt()
}

#[derive(Clone, Copy, Debug)]
struct SegmentChunkAabb {
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
    start_seg: usize,
    end_seg: usize,
}

impl SegmentChunkAabb {
    #[inline]
    fn dist_xz_sq(&self, p: Vec3) -> f32 {
        let dx = if p.x < self.min_x {
            self.min_x - p.x
        } else if p.x > self.max_x {
            p.x - self.max_x
        } else {
            0.0
        };
        let dz = if p.z < self.min_z {
            self.min_z - p.z
        } else if p.z > self.max_z {
            p.z - self.max_z
        } else {
            0.0
        };
        dx * dx + dz * dz
    }
}

/// 2D XZ uniform-grid spatial accelerator over polyline segments for $O(1)$ local queries
/// and exact global nearest-segment queries.
#[derive(Clone, Debug)]
pub(crate) struct PolylineXzSpatialGrid {
    segments: Vec<(Vec3, Vec3)>,
    cell_size: f32,
    inv_cell_size: f32,
    cells: HashMap<(i32, i32), Vec<u32>>,
    chunks: Vec<SegmentChunkAabb>,
}

impl PolylineXzSpatialGrid {
    pub(crate) fn from_segments(segments: Vec<(Vec3, Vec3)>, min_cell_size: f32) -> Self {
        if segments.is_empty() {
            let cs = min_cell_size.max(1.0);
            return Self {
                segments,
                cell_size: cs,
                inv_cell_size: 1.0 / cs,
                cells: HashMap::new(),
                chunks: Vec::new(),
            };
        }

        let mut total_xz_len = 0.0_f32;
        for &(a, b) in &segments {
            total_xz_len += ((b.x - a.x).powi(2) + (b.z - a.z).powi(2)).sqrt();
        }
        let avg_len = total_xz_len / segments.len() as f32;
        let cell_size = min_cell_size.max(avg_len * 1.5).max(1.0);
        let inv_cell_size = 1.0 / cell_size;

        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::with_capacity(segments.len());
        for (idx, &(a, b)) in segments.iter().enumerate() {
            let cx0 = (a.x.min(b.x) * inv_cell_size).floor() as i32;
            let cx1 = (a.x.max(b.x) * inv_cell_size).floor() as i32;
            let cz0 = (a.z.min(b.z) * inv_cell_size).floor() as i32;
            let cz1 = (a.z.max(b.z) * inv_cell_size).floor() as i32;
            // Guard against degenerate giant segments overflowing cell counts.
            if (cx1 - cx0) <= 64 && (cz1 - cz0) <= 64 {
                for cx in cx0..=cx1 {
                    for cz in cz0..=cz1 {
                        cells.entry((cx, cz)).or_default().push(idx as u32);
                    }
                }
            }
        }

        const CHUNK_SIZE: usize = 16;
        let mut chunks = Vec::with_capacity(segments.len().div_ceil(CHUNK_SIZE));
        let mut start = 0;
        while start < segments.len() {
            let end = (start + CHUNK_SIZE).min(segments.len());
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut min_z = f32::INFINITY;
            let mut max_z = f32::NEG_INFINITY;
            for &(a, b) in &segments[start..end] {
                min_x = min_x.min(a.x).min(b.x);
                max_x = max_x.max(a.x).max(b.x);
                min_z = min_z.min(a.z).min(b.z);
                max_z = max_z.max(a.z).max(b.z);
            }
            chunks.push(SegmentChunkAabb {
                min_x,
                max_x,
                min_z,
                max_z,
                start_seg: start,
                end_seg: end,
            });
            start = end;
        }

        Self {
            segments,
            cell_size,
            inv_cell_size,
            cells,
            chunks,
        }
    }

    /// Exact minimum distance from `p` to the polyline if within `max_radius`, or `f32::INFINITY`
    /// if outside `max_radius`.
    pub(crate) fn min_distance_within(&self, p: Vec3, max_radius: f32, use_2d_xz: bool) -> f32 {
        if self.segments.is_empty() {
            return f32::INFINITY;
        }
        let r = max_radius.max(0.0);
        let cx_lo = ((p.x - r) * self.inv_cell_size).floor() as i32;
        let cx_hi = ((p.x + r) * self.inv_cell_size).floor() as i32;
        let cz_lo = ((p.z - r) * self.inv_cell_size).floor() as i32;
        let cz_hi = ((p.z + r) * self.inv_cell_size).floor() as i32;

        let mut best_sq = f32::INFINITY;
        if (cx_hi - cx_lo) <= 16 && (cz_hi - cz_lo) <= 16 {
            for cx in cx_lo..=cx_hi {
                for cz in cz_lo..=cz_hi {
                    if let Some(bucket) = self.cells.get(&(cx, cz)) {
                        for &seg_idx in bucket {
                            let (a, b) = self.segments[seg_idx as usize];
                            let d_sq = point_segment_dist_t(p, a, b, use_2d_xz).1;
                            if d_sq < best_sq {
                                best_sq = d_sq;
                            }
                        }
                    }
                }
            }
        } else {
            let r_sq = r * r;
            for chunk in &self.chunks {
                if chunk.dist_xz_sq(p) > r_sq {
                    continue;
                }
                for &(a, b) in &self.segments[chunk.start_seg..chunk.end_seg] {
                    let d_sq = point_segment_dist_t(p, a, b, use_2d_xz).1;
                    if d_sq < best_sq {
                        best_sq = d_sq;
                    }
                }
            }
        }

        if best_sq <= r * r {
            best_sq.sqrt()
        } else {
            f32::INFINITY
        }
    }

    /// Exact global nearest segment `(seg_idx, t, dist_sq)` using $O(1)$ local grid ring
    /// expansion with chunk-AABB branch-and-bound fallback for far-field points.
    pub(crate) fn nearest_segment(&self, p: Vec3, use_2d_xz: bool) -> (usize, f32, f32) {
        if self.segments.is_empty() {
            return (0, 0.0, f32::INFINITY);
        }
        if self.segments.len() <= 24 {
            let mut best_sq = f32::INFINITY;
            let mut best_idx = 0_usize;
            let mut best_t = 0.0_f32;
            for (i, &(a, b)) in self.segments.iter().enumerate() {
                let (t, d_sq) = point_segment_dist_t(p, a, b, use_2d_xz);
                if d_sq < best_sq {
                    best_sq = d_sq;
                    best_idx = i;
                    best_t = t;
                }
            }
            return (best_idx, best_t, best_sq);
        }

        let qx = (p.x * self.inv_cell_size).floor() as i32;
        let qz = (p.z * self.inv_cell_size).floor() as i32;
        let mut best_sq = f32::INFINITY;
        let mut best_idx = 0_usize;
        let mut best_t = 0.0_f32;

        // Expanding Chebyshev rings around (qx, qz) up to r=4 for O(1) near-channel hits.
        for r in 0..=4_i32 {
            for dx in -r..=r {
                for dz in -r..=r {
                    if r > 0 && dx.abs() < r && dz.abs() < r {
                        continue;
                    }
                    if let Some(bucket) = self.cells.get(&(qx + dx, qz + dz)) {
                        for &seg_idx in bucket {
                            let (a, b) = self.segments[seg_idx as usize];
                            let (t, d_sq) = point_segment_dist_t(p, a, b, use_2d_xz);
                            if d_sq < best_sq {
                                best_sq = d_sq;
                                best_idx = seg_idx as usize;
                                best_t = t;
                            }
                        }
                    }
                }
            }

            let left = (qx - r) as f32 * self.cell_size;
            let right = (qx + r + 1) as f32 * self.cell_size;
            let bottom = (qz - r) as f32 * self.cell_size;
            let top = (qz + r + 1) as f32 * self.cell_size;
            let min_outside = (p.x - left)
                .min(right - p.x)
                .min(p.z - bottom)
                .min(top - p.z)
                .max(0.0);
            if best_sq <= min_outside * min_outside {
                return (best_idx, best_t, best_sq);
            }
        }

        // Far-field exact branch-and-bound over 16-segment chunks (seeded by closest chunk).
        let mut chunk_order: Vec<(f32, usize)> = self
            .chunks
            .iter()
            .enumerate()
            .map(|(i, c)| (c.dist_xz_sq(p), i))
            .collect();
        chunk_order.sort_by(|a, b| a.0.total_cmp(&b.0));

        for (c_dist_sq, c_idx) in chunk_order {
            if c_dist_sq > best_sq {
                break;
            }
            let chunk = self.chunks[c_idx];
            for (offset, &(a, b)) in self.segments[chunk.start_seg..chunk.end_seg]
                .iter()
                .enumerate()
            {
                let (t, d_sq) = point_segment_dist_t(p, a, b, use_2d_xz);
                if d_sq < best_sq {
                    best_sq = d_sq;
                    best_idx = chunk.start_seg + offset;
                    best_t = t;
                }
            }
        }

        (best_idx, best_t, best_sq)
    }
}

fn sample_spline_polyline(spline: &CatmullRomSpline3D, sample_step: f32) -> Vec<Vec3> {
    let total_len = spline.total_length();
    if spline.point_count() < 2 || total_len <= 1e-5 {
        return Vec::new();
    }
    let step = sample_step.max(0.05);
    let num_steps = ((total_len / step).ceil() as usize).max(16);
    let mut pts = Vec::with_capacity(num_steps + 1);
    for i in 0..=num_steps {
        let d = (i as f32 / num_steps as f32) * total_len;
        pts.push(spline.sample_position(d));
    }
    pts
}

/// Stage 4: Carves a road/river/ditch corridor along a [`CatmullRomSpline3D`] with continuous
/// segment-projection distance and smooth embankment falloff.
#[must_use]
pub fn carve_spline_corridor(
    points: Vec<PcgPoint>,
    spline: &CatmullRomSpline3D,
    config: &SplineCorridorConfig,
) -> Vec<PcgPoint> {
    let polyline = sample_spline_polyline(spline, config.sample_step);
    if polyline.len() < 2 {
        return match config.mode {
            CorridorMode::ExcludeWithEmbankmentFalloff => points,
            CorridorMode::EmbankmentOnly => Vec::new(),
        };
    }

    let core = config.core_half_width.max(0.0);
    let bank = config.embankment_width.max(0.0);
    let outer = core + bank;

    // Precompute polyline bounding box for O(1) far-field rejection.
    let mut min_bb = Vec3::splat(f32::INFINITY);
    let mut max_bb = Vec3::splat(f32::NEG_INFINITY);
    for &v in &polyline {
        min_bb = min_bb.min(v);
        max_bb = max_bb.max(v);
    }
    let pad = Vec3::splat(outer + 0.1);
    min_bb -= pad;
    max_bb += pad;

    let segments: Vec<(Vec3, Vec3)> = polyline.windows(2).map(|w| (w[0], w[1])).collect();
    let grid = PolylineXzSpatialGrid::from_segments(segments, outer.max(1.0));

    let mut out = Vec::with_capacity(points.len());
    let scale_min = config.embankment_scale_min.clamp(0.1, 1.0);

    for mut pt in points {
        let in_aabb = if config.use_2d_xz_distance {
            pt.position.x >= min_bb.x
                && pt.position.x <= max_bb.x
                && pt.position.z >= min_bb.z
                && pt.position.z <= max_bb.z
        } else {
            pt.position.cmpge(min_bb).all() && pt.position.cmple(max_bb).all()
        };

        let dist = if in_aabb {
            grid.min_distance_within(pt.position, outer, config.use_2d_xz_distance)
        } else {
            f32::INFINITY
        };

        match config.mode {
            CorridorMode::ExcludeWithEmbankmentFalloff => {
                if dist <= core {
                    continue;
                }
                if dist < outer && bank > 1e-6 {
                    let t = ((dist - core) / bank).clamp(0.0, 1.0);
                    let falloff = smoothstep_cubic(t);
                    pt.density = (pt.density * falloff).clamp(0.0, 1.0);
                    let s_mult = scale_min + (1.0 - scale_min) * falloff;
                    pt.scale *= s_mult;
                    pt.bounds_radius *= s_mult;
                    if let Some(tag) = &config.embankment_biome_tag {
                        pt.biome_tag = tag.clone();
                    }
                }
                if pt.density > config.min_density_threshold {
                    out.push(pt);
                }
            }
            CorridorMode::EmbankmentOnly => {
                if dist <= core || dist >= outer || bank <= 1e-6 {
                    continue;
                }
                let t = ((dist - core) / bank).clamp(0.0, 1.0);
                // Smooth bell curve peaking at 1.0 in the middle of the riverbank/shoulder.
                let bell = (4.0 * t * (1.0 - t)).clamp(0.0, 1.0);
                pt.density = (pt.density * bell).clamp(0.0, 1.0);
                let s_mult = scale_min + (1.0 - scale_min) * bell;
                pt.scale *= s_mult;
                pt.bounds_radius *= s_mult;
                if let Some(tag) = &config.embankment_biome_tag {
                    pt.biome_tag = tag.clone();
                }
                if pt.density > config.min_density_threshold {
                    out.push(pt);
                }
            }
        }
    }

    out
}

/// Coordinate metric used during spatial-hashed overlap pruning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PruneSpace {
    /// Checks overlap in the horizontal XZ plane (standard for trees, boulders, shrubs).
    XzPlanar,
    /// Checks overlap in full 3D space (caves, overhangs, stacked rocks).
    Full3D,
}

/// Priority order determining which point survives when two bounds overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrunePriority {
    LargestBoundsFirst,
    HighestDensityFirst,
    DeterministicSeedOrder,
}

/// Configuration for [`self_prune_bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfPruneConfig {
    pub space: PruneSpace,
    pub priority: PrunePriority,
    /// Multiplier applied to `(r_a + r_b)` (`1.0` = exact touching radii, `< 1.0` = allow overlap).
    pub clearance_scale: f32,
    pub min_cell_size: f32,
}

impl Default for SelfPruneConfig {
    fn default() -> Self {
        Self {
            space: PruneSpace::XzPlanar,
            priority: PrunePriority::LargestBoundsFirst,
            clearance_scale: 1.0,
            min_cell_size: 0.5,
        }
    }
}

#[derive(Clone, Debug)]
struct GridBucket {
    cell_size: f32,
    max_radius: f32,
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
}

/// Multi-scale O(N) spatial hash enabling exact bounds queries across mixed object scales.
#[derive(Clone, Debug)]
struct MultiScaleSpatialHash {
    space: PruneSpace,
    min_cell_size: f32,
    buckets: BTreeMap<i32, GridBucket>,
    stored: Vec<PcgPoint>,
}

impl MultiScaleSpatialHash {
    fn new(space: PruneSpace, min_cell_size: f32, capacity: usize) -> Self {
        Self {
            space,
            min_cell_size: min_cell_size.max(0.1),
            buckets: BTreeMap::new(),
            stored: Vec::with_capacity(capacity),
        }
    }

    fn level_for_radius(&self, radius: f32) -> (i32, f32) {
        let diam = (radius.max(0.0) * 2.0).max(self.min_cell_size);
        let ratio = (diam / self.min_cell_size).max(1.0);
        let level = ratio.log2().ceil() as i32;
        let cell_size = self.min_cell_size * 2.0_f32.powi(level);
        (level, cell_size)
    }

    #[inline]
    fn cell_coord(&self, pos: Vec3, cell_size: f32) -> (i32, i32, i32) {
        let cx = (pos.x / cell_size).floor() as i32;
        let cz = (pos.z / cell_size).floor() as i32;
        let cy = match self.space {
            PruneSpace::XzPlanar => 0,
            PruneSpace::Full3D => (pos.y / cell_size).floor() as i32,
        };
        (cx, cy, cz)
    }

    #[inline]
    fn dist_sq(&self, a: Vec3, b: Vec3) -> f32 {
        match self.space {
            PruneSpace::XzPlanar => {
                let dx = a.x - b.x;
                let dz = a.z - b.z;
                dx * dx + dz * dz
            }
            PruneSpace::Full3D => a.distance_squared(b),
        }
    }

    fn overlaps_any(&self, candidate: &PcgPoint, clearance_scale: f32) -> bool {
        let r_cand = candidate.bounds_radius.max(0.0);
        let c_scale = clearance_scale.max(0.0);
        if c_scale <= 1e-6 {
            return false;
        }

        for bucket in self.buckets.values() {
            let max_dist = (r_cand + bucket.max_radius) * c_scale;
            if max_dist <= 1e-6 {
                continue;
            }
            let span = (max_dist / bucket.cell_size).ceil() as i32;
            let (cx, cy, cz) = self.cell_coord(candidate.position, bucket.cell_size);
            let y_range = match self.space {
                PruneSpace::XzPlanar => 0..=0,
                PruneSpace::Full3D => -span..=span,
            };

            for dx in -span..=span {
                for dz in -span..=span {
                    for dy in y_range.clone() {
                        if let Some(indices) = bucket.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &idx in indices {
                                let existing = &self.stored[idx];
                                let req = (r_cand + existing.bounds_radius.max(0.0)) * c_scale;
                                if req > 1e-6
                                    && self.dist_sq(candidate.position, existing.position)
                                        < req * req
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    fn insert(&mut self, point: PcgPoint) {
        let r = point.bounds_radius.max(0.0);
        let (level, cell_size) = self.level_for_radius(r);
        let coord = self.cell_coord(point.position, cell_size);
        let idx = self.stored.len();
        self.stored.push(point);

        let bucket = self.buckets.entry(level).or_insert_with(|| GridBucket {
            cell_size,
            max_radius: r,
            cells: HashMap::new(),
        });
        bucket.max_radius = bucket.max_radius.max(r);
        bucket.cells.entry(coord).or_default().push(idx);
    }
}

/// Stage 5: Spatial-hashed O(N) Poisson/bounds overlap pruning ensuring instances never intersect.
#[must_use]
pub fn self_prune_bounds(mut points: Vec<PcgPoint>, config: &SelfPruneConfig) -> Vec<PcgPoint> {
    if points.len() <= 1 {
        return points;
    }

    match config.priority {
        PrunePriority::LargestBoundsFirst => {
            points.sort_by(|a, b| {
                b.bounds_radius
                    .total_cmp(&a.bounds_radius)
                    .then_with(|| b.density.total_cmp(&a.density))
                    .then_with(|| a.seed.cmp(&b.seed))
            });
        }
        PrunePriority::HighestDensityFirst => {
            points.sort_by(|a, b| {
                b.density
                    .total_cmp(&a.density)
                    .then_with(|| b.bounds_radius.total_cmp(&a.bounds_radius))
                    .then_with(|| a.seed.cmp(&b.seed))
            });
        }
        PrunePriority::DeterministicSeedOrder => {
            points.sort_by_key(|a| a.seed);
        }
    }

    let mut hash = MultiScaleSpatialHash::new(config.space, config.min_cell_size, points.len());
    for pt in points {
        if !hash.overlaps_any(&pt, config.clearance_scale) {
            hash.insert(pt);
        }
    }
    hash.stored
}

/// Hierarchical parent-exclusion pruning: removes any candidate point overlapping `blockers`.
#[must_use]
pub fn prune_points_against_blockers(
    candidates: Vec<PcgPoint>,
    blockers: &[PcgPoint],
    space: PruneSpace,
    clearance_scale: f32,
) -> Vec<PcgPoint> {
    if candidates.is_empty() || blockers.is_empty() || clearance_scale <= 1e-6 {
        return candidates;
    }

    let mut hash = MultiScaleSpatialHash::new(space, 0.5, blockers.len());
    for b in blockers {
        hash.insert(b.clone());
    }

    let mut out = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if !hash.overlaps_any(&cand, clearance_scale) {
            out.push(cand);
        }
    }
    out
}

/// Single composable processing stage in a declarative [`PcgGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PcgStage {
    FilterSlopeAndAltitude(SlopeAltitudeFilter),
    ModulateDensityFbm(FbmConfig),
    CarveSplineCorridor {
        control_points: Vec<Vec3>,
        is_closed: bool,
        config: SplineCorridorConfig,
    },
    SelfPruneBounds(SelfPruneConfig),
}

/// Composable single-stream PCG pipeline graph.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PcgGraph {
    pub sampler: SurfaceGridConfig,
    pub stages: Vec<PcgStage>,
}

impl PcgGraph {
    /// Executes the surface sampler followed by each [`PcgStage`] sequentially.
    pub fn execute<F>(&self, surface_fn: F) -> Vec<PcgPoint>
    where
        F: Fn(f32, f32) -> (f32, Vec3),
    {
        let mut pts = sample_surface_grid(&self.sampler, surface_fn);
        for stage in &self.stages {
            pts = match stage {
                PcgStage::FilterSlopeAndAltitude(cfg) => filter_by_slope_and_altitude(pts, cfg),
                PcgStage::ModulateDensityFbm(cfg) => modulate_density_fbm(pts, cfg),
                PcgStage::CarveSplineCorridor {
                    control_points,
                    is_closed,
                    config,
                } => {
                    let spline = CatmullRomSpline3D::new(control_points.clone(), *is_closed);
                    carve_spline_corridor(pts, &spline, config)
                }
                PcgStage::SelfPruneBounds(cfg) => self_prune_bounds(pts, cfg),
            };
        }
        pts
    }
}

/// Declarative hierarchical layer specification within a [`BiomePcgGraphConfig`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeLayerSpec {
    pub layer_id: String,
    pub biome_tag: String,
    pub cell_size: f32,
    pub looseness: f32,
    pub bounds_radius: f32,
    pub base_density: f32,
    pub scale_range: [f32; 2],
    pub slope_altitude: SlopeAltitudeFilter,
    #[serde(default)]
    pub fbm: Option<FbmConfig>,
    pub apply_spline_corridors: bool,
    #[serde(default)]
    pub spline_mode_override: Option<CorridorMode>,
    pub prune_against_parent_layers: bool,
    pub parent_clearance_scale: f32,
    #[serde(default)]
    pub self_prune: Option<SelfPruneConfig>,
    pub seed_offset: u64,
}

impl Default for BiomeLayerSpec {
    fn default() -> Self {
        Self {
            layer_id: "default_layer".into(),
            biome_tag: "Biome.Default".into(),
            cell_size: 2.0,
            looseness: 0.85,
            bounds_radius: 0.75,
            base_density: 1.0,
            scale_range: [0.85, 1.15],
            slope_altitude: SlopeAltitudeFilter::default(),
            fbm: Some(FbmConfig::default()),
            apply_spline_corridors: true,
            spline_mode_override: None,
            prune_against_parent_layers: true,
            parent_clearance_scale: 1.0,
            self_prune: Some(SelfPruneConfig::default()),
            seed_offset: 0,
        }
    }
}

/// Full Electric-Dreams-class hierarchical biome PCG configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomePcgGraphConfig {
    pub seed: u64,
    pub bounds_min_xz: [f32; 2],
    pub bounds_max_xz: [f32; 2],
    #[serde(default)]
    pub splines: Vec<(Vec<Vec3>, bool, SplineCorridorConfig)>,
    pub layers: Vec<BiomeLayerSpec>,
}

impl BiomePcgGraphConfig {
    /// Builds an island groundcover preset inspired by `PCG_GDS_IslandGroundcover`
    /// (`CanopyTrees` -> `CliffBoulders` -> `UnderstoryShrubs` -> `GroundcoverFerns` -> `BankReeds`).
    #[must_use]
    pub fn island_groundcover_preset(
        seed: u64,
        bounds_min_xz: [f32; 2],
        bounds_max_xz: [f32; 2],
        corridors: Vec<(Vec<Vec3>, bool, SplineCorridorConfig)>,
    ) -> Self {
        let layers = vec![
            BiomeLayerSpec {
                layer_id: "canopy_trees".into(),
                biome_tag: "Biome.Forest.Canopy".into(),
                cell_size: 7.0,
                looseness: 0.9,
                bounds_radius: 2.6,
                base_density: 1.0,
                scale_range: [0.85, 1.35],
                slope_altitude: SlopeAltitudeFilter {
                    min_altitude: 1.0,
                    max_altitude: 80.0,
                    min_steepness_rad: 0.0,
                    max_steepness_rad: 0.45,
                    altitude_falloff: 1.5,
                    steepness_falloff_rad: 0.08,
                    min_density_threshold: 0.05,
                },
                fbm: Some(FbmConfig {
                    seed: seed ^ 0x101,
                    frequency: 0.035,
                    octaves: 4,
                    lacunarity: 2.0,
                    gain: 0.5,
                    contrast: 1.4,
                    bias: 0.05,
                    scale_influence: 0.2,
                    min_density_threshold: 0.25,
                }),
                apply_spline_corridors: true,
                spline_mode_override: None,
                prune_against_parent_layers: false,
                parent_clearance_scale: 1.0,
                self_prune: Some(SelfPruneConfig::default()),
                seed_offset: 11,
            },
            BiomeLayerSpec {
                layer_id: "cliff_boulders".into(),
                biome_tag: "Biome.Rock.Boulder".into(),
                cell_size: 4.5,
                looseness: 0.9,
                bounds_radius: 1.3,
                base_density: 1.0,
                scale_range: [0.7, 1.4],
                slope_altitude: SlopeAltitudeFilter {
                    min_altitude: -5.0,
                    max_altitude: 150.0,
                    min_steepness_rad: 0.15,
                    max_steepness_rad: 1.15,
                    altitude_falloff: 0.5,
                    steepness_falloff_rad: 0.1,
                    min_density_threshold: 0.05,
                },
                fbm: Some(FbmConfig {
                    seed: seed ^ 0x202,
                    frequency: 0.06,
                    octaves: 3,
                    lacunarity: 2.1,
                    gain: 0.5,
                    contrast: 1.3,
                    bias: -0.05,
                    scale_influence: 0.3,
                    min_density_threshold: 0.3,
                }),
                apply_spline_corridors: true,
                spline_mode_override: None,
                prune_against_parent_layers: true,
                parent_clearance_scale: 1.0,
                self_prune: Some(SelfPruneConfig::default()),
                seed_offset: 23,
            },
            BiomeLayerSpec {
                layer_id: "groundcover_ferns".into(),
                biome_tag: "Biome.Groundcover.Fern".into(),
                cell_size: 1.8,
                looseness: 0.95,
                bounds_radius: 0.45,
                base_density: 1.0,
                scale_range: [0.75, 1.2],
                slope_altitude: SlopeAltitudeFilter {
                    min_altitude: 0.5,
                    max_altitude: 65.0,
                    min_steepness_rad: 0.0,
                    max_steepness_rad: 0.65,
                    altitude_falloff: 1.0,
                    steepness_falloff_rad: 0.1,
                    min_density_threshold: 0.05,
                },
                fbm: Some(FbmConfig {
                    seed: seed ^ 0x303,
                    frequency: 0.08,
                    octaves: 4,
                    lacunarity: 2.0,
                    gain: 0.5,
                    contrast: 1.25,
                    bias: 0.1,
                    scale_influence: 0.25,
                    min_density_threshold: 0.2,
                }),
                apply_spline_corridors: true,
                spline_mode_override: None,
                prune_against_parent_layers: true,
                parent_clearance_scale: 0.85,
                self_prune: Some(SelfPruneConfig::default()),
                seed_offset: 37,
            },
            BiomeLayerSpec {
                layer_id: "embankment_reeds".into(),
                biome_tag: "Biome.Corridor.Reeds".into(),
                cell_size: 1.4,
                looseness: 0.9,
                bounds_radius: 0.35,
                base_density: 1.0,
                scale_range: [0.8, 1.25],
                slope_altitude: SlopeAltitudeFilter {
                    min_altitude: -2.0,
                    max_altitude: 40.0,
                    min_steepness_rad: 0.0,
                    max_steepness_rad: 0.7,
                    altitude_falloff: 0.0,
                    steepness_falloff_rad: 0.0,
                    min_density_threshold: 0.01,
                },
                fbm: None,
                apply_spline_corridors: true,
                spline_mode_override: Some(CorridorMode::EmbankmentOnly),
                prune_against_parent_layers: true,
                parent_clearance_scale: 0.9,
                self_prune: Some(SelfPruneConfig::default()),
                seed_offset: 53,
            },
        ];

        Self {
            seed,
            bounds_min_xz,
            bounds_max_xz,
            splines: corridors,
            layers,
        }
    }
}

/// Per-layer stage telemetry emitted alongside [`BiomeScatterOutput`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiomeLayerStats {
    pub sampled_count: usize,
    pub after_slope_altitude: usize,
    pub after_fbm: usize,
    pub after_splines: usize,
    pub after_parent_prune: usize,
    pub final_count: usize,
}

/// Final hierarchical output produced by [`execute_biome_pcg_pipeline`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomeScatterOutput {
    pub seed: u64,
    pub layers: BTreeMap<String, Vec<PcgPoint>>,
    pub layer_order: Vec<String>,
    pub stats: BTreeMap<String, BiomeLayerStats>,
    pub total_points: usize,
}

impl BiomeScatterOutput {
    /// Returns the points generated for `layer_id`.
    #[must_use]
    pub fn layer_points(&self, layer_id: &str) -> &[PcgPoint] {
        self.layers.get(layer_id).map_or(&[], Vec::as_slice)
    }

    /// Collects all points across every layer in deterministic hierarchical order.
    #[must_use]
    pub fn all_points(&self) -> Vec<PcgPoint> {
        let mut out = Vec::with_capacity(self.total_points);
        for layer_id in &self.layer_order {
            if let Some(pts) = self.layers.get(layer_id) {
                out.extend(pts.iter().cloned());
            }
        }
        out
    }

    /// Converts every point across all layers into [`PcgScatterInstance`] transforms.
    #[must_use]
    pub fn to_scatter_instances(&self) -> Vec<PcgScatterInstance> {
        let mut out = Vec::with_capacity(self.total_points);
        for layer_id in &self.layer_order {
            if let Some(pts) = self.layers.get(layer_id) {
                out.extend(pts.iter().map(PcgPoint::to_scatter_instance));
            }
        }
        out
    }
}

/// Executes the full hierarchical Electric-Dreams-class biome PCG pipeline:
/// `sample_surface_grid` -> `filter_by_slope_and_altitude` -> `modulate_density_fbm` ->
/// `carve_spline_corridor` -> hierarchical parent exclusion -> `self_prune_bounds`.
pub fn execute_biome_pcg_pipeline<F>(
    config: &BiomePcgGraphConfig,
    surface_fn: F,
) -> BiomeScatterOutput
where
    F: Fn(f32, f32) -> (f32, Vec3),
{
    let compiled_splines: Vec<(CatmullRomSpline3D, SplineCorridorConfig)> = config
        .splines
        .iter()
        .map(|(pts, closed, cfg)| (CatmullRomSpline3D::new(pts.clone(), *closed), cfg.clone()))
        .collect();

    let mut output = BiomeScatterOutput {
        seed: config.seed,
        layers: BTreeMap::new(),
        layer_order: Vec::with_capacity(config.layers.len()),
        stats: BTreeMap::new(),
        total_points: 0,
    };

    let mut parent_points: Vec<PcgPoint> = Vec::new();

    for layer in &config.layers {
        let sampler_cfg = SurfaceGridConfig {
            bounds_min_xz: config.bounds_min_xz,
            bounds_max_xz: config.bounds_max_xz,
            cell_size: layer.cell_size,
            looseness: layer.looseness,
            default_bounds_radius: layer.bounds_radius,
            base_density: layer.base_density,
            scale_range: layer.scale_range,
            biome_tag: layer.biome_tag.clone(),
            seed: splitmix64(config.seed ^ layer.seed_offset),
            jitter_y_rotation: true,
        };

        let mut layer_stats = BiomeLayerStats::default();
        let mut pts = sample_surface_grid(&sampler_cfg, &surface_fn);
        layer_stats.sampled_count = pts.len();

        pts = filter_by_slope_and_altitude(pts, &layer.slope_altitude);
        layer_stats.after_slope_altitude = pts.len();

        if let Some(fbm_cfg) = &layer.fbm {
            pts = modulate_density_fbm(pts, fbm_cfg);
        }
        layer_stats.after_fbm = pts.len();

        if layer.apply_spline_corridors {
            for (spline, base_cfg) in &compiled_splines {
                let mut cfg = base_cfg.clone();
                if let Some(override_mode) = layer.spline_mode_override {
                    cfg.mode = override_mode;
                }
                pts = carve_spline_corridor(pts, spline, &cfg);
            }
        }
        layer_stats.after_splines = pts.len();

        if layer.prune_against_parent_layers && !parent_points.is_empty() {
            let space = layer.self_prune.map_or(PruneSpace::XzPlanar, |sp| sp.space);
            pts = prune_points_against_blockers(
                pts,
                &parent_points,
                space,
                layer.parent_clearance_scale,
            );
        }
        layer_stats.after_parent_prune = pts.len();

        if let Some(prune_cfg) = &layer.self_prune {
            pts = self_prune_bounds(pts, prune_cfg);
        }
        layer_stats.final_count = pts.len();

        output.total_points += pts.len();
        parent_points.extend(pts.iter().cloned());
        output.layer_order.push(layer.layer_id.clone());
        output.layers.insert(layer.layer_id.clone(), pts);
        output.stats.insert(layer.layer_id.clone(), layer_stats);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rolling_island_surface(x: f32, z: f32) -> (f32, Vec3) {
        // Smooth rolling terrain with steep ridge around x = 25..35.
        let h = (x * 0.08).sin() * 4.0 + (z * 0.07).cos() * 3.0 + 10.0;
        let dh_dx = 0.08 * 4.0 * (x * 0.08).cos();
        let dh_dz = -0.07 * 3.0 * (z * 0.07).sin();
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize();
        (h, normal)
    }

    #[test]
    fn sample_surface_grid_is_deterministic_and_chunk_seam_invariant() {
        let full_cfg = SurfaceGridConfig {
            bounds_min_xz: [0.0, 0.0],
            bounds_max_xz: [20.0, 10.0],
            cell_size: 2.0,
            looseness: 0.85,
            seed: 777,
            ..Default::default()
        };
        let left_cfg = SurfaceGridConfig {
            bounds_min_xz: [0.0, 0.0],
            bounds_max_xz: [10.0, 10.0],
            ..full_cfg.clone()
        };
        let right_cfg = SurfaceGridConfig {
            bounds_min_xz: [10.0001, 0.0],
            bounds_max_xz: [20.0, 10.0],
            ..full_cfg.clone()
        };

        let full_a = sample_surface_grid(&full_cfg, rolling_island_surface);
        let full_b = sample_surface_grid(&full_cfg, rolling_island_surface);
        assert_eq!(full_a, full_b);
        assert!(!full_a.is_empty());

        let mut stitched = sample_surface_grid(&left_cfg, rolling_island_surface);
        stitched.extend(sample_surface_grid(&right_cfg, rolling_island_surface));

        let mut full_seeds: Vec<u64> = full_a.iter().map(|p| p.seed).collect();
        let mut stitched_seeds: Vec<u64> = stitched.iter().map(|p| p.seed).collect();
        full_seeds.sort_unstable();
        stitched_seeds.sort_unstable();
        assert_eq!(full_seeds, stitched_seeds);
    }

    #[test]
    fn slope_altitude_and_fbm_stages_filter_and_modulate_cleanly() {
        let sampler = SurfaceGridConfig {
            bounds_min_xz: [-30.0, -30.0],
            bounds_max_xz: [30.0, 30.0],
            cell_size: 2.0,
            seed: 55,
            ..Default::default()
        };
        let pts = sample_surface_grid(&sampler, |x, z| {
            // Flat plateau at y=5 for x < 0, steep ramp rising into y=30 for x >= 0.
            if x < 0.0 {
                (5.0, Vec3::Y)
            } else {
                let y = 5.0 + x * 1.5;
                let normal = Vec3::new(-1.5, 1.0, 0.0).normalize();
                (y + z * 0.0, normal)
            }
        });

        let filtered = filter_by_slope_and_altitude(
            pts,
            &SlopeAltitudeFilter {
                min_altitude: 4.0,
                max_altitude: 20.0,
                min_steepness_rad: 0.0,
                max_steepness_rad: 0.25,
                altitude_falloff: 1.0,
                steepness_falloff_rad: 0.0,
                min_density_threshold: 0.0,
            },
        );
        assert!(!filtered.is_empty());
        assert!(filtered.iter().all(|p| p.position.x < 0.0));
        assert!(filtered.iter().all(|p| p.steepness <= 0.25));

        let fbm_cfg = FbmConfig {
            seed: 9001,
            frequency: 0.07,
            octaves: 4,
            min_density_threshold: 0.25,
            ..Default::default()
        };
        let clumped_a = modulate_density_fbm(filtered.clone(), &fbm_cfg);
        let clumped_b = modulate_density_fbm(filtered.clone(), &fbm_cfg);
        assert_eq!(clumped_a, clumped_b);
        assert!(clumped_a.len() < filtered.len());
        assert!(clumped_a.iter().all(|p| p.density > 0.25));
    }

    #[test]
    fn carve_spline_corridor_excludes_road_core_and_feathers_embankments() {
        let sampler = SurfaceGridConfig {
            bounds_min_xz: [-20.0, -20.0],
            bounds_max_xz: [20.0, 20.0],
            cell_size: 1.0,
            looseness: 0.0,
            seed: 12,
            ..Default::default()
        };
        let base_pts = sample_surface_grid(&sampler, |_, _| (0.0, Vec3::Y));

        // Straight road spline along X axis (z = 0).
        let road = CatmullRomSpline3D::new(
            vec![
                Vec3::new(-25.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(25.0, 0.0, 0.0),
            ],
            false,
        );

        let exclude_cfg = SplineCorridorConfig {
            core_half_width: 3.0,
            embankment_width: 4.0,
            mode: CorridorMode::ExcludeWithEmbankmentFalloff,
            sample_step: 0.25,
            use_2d_xz_distance: true,
            min_density_threshold: 0.01,
            embankment_scale_min: 0.5,
            embankment_biome_tag: Some("Biome.Road.Shoulder".into()),
        };

        let carved = carve_spline_corridor(base_pts.clone(), &road, &exclude_cfg);
        // Zero points may remain inside core |z| <= 3.0.
        assert!(carved.iter().all(|p| p.position.z.abs() > 3.0));
        // Embankment points (3.0 < |z| < 7.0) have reduced density < 1.0 and shoulder tag.
        let bank_pts: Vec<&PcgPoint> = carved.iter().filter(|p| p.position.z.abs() < 7.0).collect();
        assert!(!bank_pts.is_empty());
        assert!(
            bank_pts
                .iter()
                .all(|p| p.density < 1.0 && p.biome_tag == "Biome.Road.Shoulder")
        );
        // Far points (|z| >= 7.0) retain full density 1.0.
        assert!(
            carved
                .iter()
                .filter(|p| p.position.z.abs() >= 7.0)
                .all(|p| (p.density - 1.0).abs() < 1e-6)
        );

        // EmbankmentOnly mode isolates ONLY the shoulder band.
        let reeds_cfg = SplineCorridorConfig {
            mode: CorridorMode::EmbankmentOnly,
            ..exclude_cfg
        };
        let bank_only = carve_spline_corridor(base_pts, &road, &reeds_cfg);
        assert!(!bank_only.is_empty());
        assert!(
            bank_only
                .iter()
                .all(|p| p.position.z.abs() > 3.0 && p.position.z.abs() < 7.0)
        );
    }

    #[test]
    fn self_prune_bounds_guarantees_zero_radius_overlap_across_mixed_scales() {
        // Dense grid of mixed large trees (r=3.0) and small boulders (r=0.8).
        let mut pts = Vec::new();
        for i in 0..30 {
            for j in 0..30 {
                let x = i as f32 * 0.9;
                let z = j as f32 * 0.9;
                let is_big = (i + j) % 7 == 0;
                pts.push(PcgPoint {
                    position: Vec3::new(x, 0.0, z),
                    rotation_yaw: 0.0,
                    scale: Vec3::ONE,
                    bounds_radius: if is_big { 3.0 } else { 0.8 },
                    density: if is_big { 0.9 } else { 0.7 },
                    steepness: 0.0,
                    biome_tag: "Test".into(),
                    seed: (i * 100 + j) as u64,
                    ..PcgPoint::default()
                });
            }
        }

        let pruned = self_prune_bounds(pts, &SelfPruneConfig::default());
        assert!(!pruned.is_empty());

        // Verify pairwise invariant: no two kept points intersect in XZ!
        for (idx_a, a) in pruned.iter().enumerate() {
            for b in pruned.iter().skip(idx_a + 1) {
                let dx = a.position.x - b.position.x;
                let dz = a.position.z - b.position.z;
                let dist = (dx * dx + dz * dz).sqrt();
                let min_sep = a.bounds_radius + b.bounds_radius;
                assert!(
                    dist + 1e-4 >= min_sep,
                    "overlap detected: dist={dist} < min_sep={min_sep}"
                );
            }
        }
    }

    #[test]
    fn hierarchical_biome_pcg_pipeline_and_composable_graph_execute_cleanly() {
        let road_pts = vec![
            Vec3::new(-40.0, 10.0, -5.0),
            Vec3::new(0.0, 10.0, 2.0),
            Vec3::new(40.0, 10.0, -4.0),
        ];
        let road_cfg = SplineCorridorConfig {
            core_half_width: 3.0,
            embankment_width: 3.5,
            mode: CorridorMode::ExcludeWithEmbankmentFalloff,
            sample_step: 0.5,
            use_2d_xz_distance: true,
            min_density_threshold: 0.02,
            embankment_scale_min: 0.65,
            embankment_biome_tag: None,
        };

        let cfg = BiomePcgGraphConfig::island_groundcover_preset(
            2026,
            [-30.0, -30.0],
            [30.0, 30.0],
            vec![(road_pts.clone(), false, road_cfg.clone())],
        );

        let out_a = execute_biome_pcg_pipeline(&cfg, rolling_island_surface);
        let out_b = execute_biome_pcg_pipeline(&cfg, rolling_island_surface);
        assert_eq!(out_a, out_b);
        assert!(out_a.total_points > 0);
        assert!(!out_a.layer_points("canopy_trees").is_empty());
        assert!(!out_a.layer_points("groundcover_ferns").is_empty());
        assert!(!out_a.layer_points("embankment_reeds").is_empty());

        // Hierarchical parent exclusion: no groundcover fern overlaps a canopy tree trunk radius.
        let trees = out_a.layer_points("canopy_trees");
        let ferns = out_a.layer_points("groundcover_ferns");
        for tree in trees {
            for fern in ferns {
                let dx = tree.position.x - fern.position.x;
                let dz = tree.position.z - fern.position.z;
                let dist = (dx * dx + dz * dz).sqrt();
                let min_sep = (tree.bounds_radius + fern.bounds_radius) * 0.85;
                assert!(dist + 1e-4 >= min_sep);
            }
        }

        // Embankment reeds must NOT spawn inside the road core (dist <= 3.0).
        let spline = CatmullRomSpline3D::new(road_pts.clone(), false);
        let polyline = sample_spline_polyline(&spline, 0.25);
        for reed in out_a.layer_points("embankment_reeds") {
            let min_d = polyline
                .windows(2)
                .map(|w| point_segment_distance(reed.position, w[0], w[1], true))
                .fold(f32::INFINITY, f32::min);
            assert!(min_d > 2.8 && min_d < 6.7, "reed outside bank: d={min_d}");
        }

        // Convert to PcgScatterInstance cleanly.
        let instances = out_a.to_scatter_instances();
        assert_eq!(instances.len(), out_a.total_points);

        // Verify composable PcgGraph stage chain produces identical deterministic output.
        let graph = PcgGraph {
            sampler: SurfaceGridConfig {
                bounds_min_xz: [-20.0, -20.0],
                bounds_max_xz: [20.0, 20.0],
                cell_size: 2.5,
                seed: 88,
                ..Default::default()
            },
            stages: vec![
                PcgStage::FilterSlopeAndAltitude(SlopeAltitudeFilter::default()),
                PcgStage::ModulateDensityFbm(FbmConfig::default()),
                PcgStage::CarveSplineCorridor {
                    control_points: road_pts,
                    is_closed: false,
                    config: road_cfg,
                },
                PcgStage::SelfPruneBounds(SelfPruneConfig::default()),
            ],
        };
        let g1 = graph.execute(rolling_island_surface);
        let g2 = graph.execute(rolling_island_surface);
        assert_eq!(g1, g2);
        assert!(!g1.is_empty());
    }

    #[test]
    fn polyline_spatial_grid_matches_brute_force_nearest_segment() {
        let mut pts = Vec::new();
        for i in 0..120 {
            let t = i as f32 * 0.8;
            pts.push(Vec3::new(t, (t * 0.1).sin() * 2.0, (t * 0.15).sin() * 14.0));
        }
        let segs: Vec<(Vec3, Vec3)> = pts.windows(2).map(|w| (w[0], w[1])).collect();
        let grid = PolylineXzSpatialGrid::from_segments(segs.clone(), 4.0);

        for ix in -2..14 {
            for iz in -4..5 {
                let q = Vec3::new(ix as f32 * 9.3, 1.5, iz as f32 * 7.1);
                let (g_idx, g_t, g_d2) = grid.nearest_segment(q, true);
                let mut bf_d2 = f32::INFINITY;
                let mut bf_idx = 0_usize;
                let mut bf_t = 0.0_f32;
                for (i, &(a, b)) in segs.iter().enumerate() {
                    let (t, d2) = point_segment_dist_t(q, a, b, true);
                    if d2 < bf_d2 {
                        bf_d2 = d2;
                        bf_idx = i;
                        bf_t = t;
                    }
                }
                assert!(
                    (g_d2 - bf_d2).abs() < 1e-4,
                    "dist mismatch at {q:?}: {g_d2} vs {bf_d2}"
                );
                if (g_idx, g_t) != (bf_idx, bf_t) {
                    assert!((g_d2 - bf_d2).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn self_prune_3d_and_highest_density_priority_scales_cleanly() {
        // 2,500 mixed-scale points in 3D space with HighestDensityFirst priority.
        let mut pts = Vec::with_capacity(2_500);
        for i in 0..25 {
            for j in 0..10 {
                for k in 0..10 {
                    let seed = (i * 100 + j * 10 + k + 1) as u64;
                    let is_giant = (i + j + k) % 11 == 0;
                    let density = if is_giant { 0.4 } else { 0.95 };
                    pts.push(PcgPoint {
                        position: Vec3::new(i as f32 * 0.7, k as f32 * 0.7, j as f32 * 0.7),
                        rotation_yaw: 0.0,
                        scale: Vec3::ONE,
                        bounds_radius: if is_giant { 2.4 } else { 0.6 },
                        density,
                        steepness: 0.0,
                        biome_tag: "Cave".into(),
                        seed,
                        ..PcgPoint::default()
                    });
                }
            }
        }

        let cfg = SelfPruneConfig {
            space: PruneSpace::Full3D,
            priority: PrunePriority::HighestDensityFirst,
            clearance_scale: 1.0,
            min_cell_size: 0.5,
        };
        let pruned = self_prune_bounds(pts, &cfg);
        assert!(!pruned.is_empty());
        // Small high-density points (0.95) must win over intersecting giant low-density points (0.4).
        assert!(pruned.iter().any(|p| (p.density - 0.95).abs() < 1e-6));

        for (idx_a, a) in pruned.iter().enumerate() {
            for b in pruned.iter().skip(idx_a + 1) {
                let d = a.position.distance(b.position);
                assert!(d + 1e-4 >= a.bounds_radius + b.bounds_radius);
            }
        }
    }

    #[test]
    fn pcg_point_ga_channels_support_canonical_and_dynamic_attrs() {
        let mut pt = PcgPoint::new(Vec3::new(4.0, 2.0, -3.0), 99)
            .with_channel("@moisture", 0.72)
            .with_channel("@twi", 6.4)
            .with_channel("@scree", 0.35)
            .with_channel("@horizon_ao", 0.48)
            .with_channel("@strata_hardness", 0.88)
            .with_channel("@moss_weight", 0.61)
            .with_response_card_id(5)
            .with_channel("@mineral", 0.91);

        assert!((pt.channel("@moisture") - 0.72).abs() < 1e-6);
        assert!((pt.channel("moisture") - 0.72).abs() < 1e-6);
        assert!((pt.channel("@twi") - 6.4).abs() < 1e-6);
        assert!((pt.channel("@scree") - 0.35).abs() < 1e-6);
        assert!((pt.channel("@horizon_ao") - 0.48).abs() < 1e-6);
        assert!((pt.channel("@strata_hardness") - 0.88).abs() < 1e-6);
        assert!((pt.channel("@moss_weight") - 0.61).abs() < 1e-6);
        assert_eq!(pt.channels.response_card_id, 5);
        assert!((pt.channel("@response_card_id") - 5.0).abs() < 1e-6);
        assert!((pt.channel("@mineral") - 0.91).abs() < 1e-6);

        pt.set_channel("@moss_weight", 0.95);
        assert!((pt.channels.moss_weight - 0.95).abs() < 1e-6);
    }
}
