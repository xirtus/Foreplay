// SPDX-License-Identifier: MPL-2.0
//! RockForge Geological Pipeline (`foreplay-core::rock_forge`, `MPL-2.0`, zero `unsafe`).
//!
//! Consolidates [`WeatheredRock`] with full geological synthesis:
//! - **N-plane tectonic cleavage + anisotropic 3D Voronoi fracture**
//!   (`ColumnarBasalt`, `SlateSlabs`, `BlockyGranite`, `LayeredSandstone`, `RiverCobble`).
//! - **Differential strata & curvature-preserving SDF weathering**
//!   (`hardness`, `dip_tilt_xz`, `ledge_protrusion`, ridge preservation).
//! - **Per-vertex geological channels:** `@mineral`, `@deposition`,
//!   `@crevice_ao`, `@fracture_age`, `@moisture` + [`ResponseCardId`].
//! - **Hierarchical Boulder -> Talus -> Scree -> River-Rounded Pebble cascade**
//!   driven by slope/curvature/`flow_accum`, emitting terrain soil debris skirts
//!   (`HeightDelta`) so boulders embed naturally without floating.

use std::f32::consts::TAU;

use bevy_math::{Quat, Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};

use crate::causal_field::ResponseCardId;
use crate::seed_tree_pcg::{SeedTreeRng, splitmix64};

mod recipe;
mod silhouette;
use recipe::{RecipeField, RockEnvelope};
pub use recipe::{RockBedding, RockLodLevel, cook_rock_lods, cook_rock_recipe};

// Tangents have the same handedness for all six faces. The face order is shared by
// projection and radial LOD evaluation.
const CUBE_PROJECTION_AXES: [(Vec3, Vec3, Vec3); 6] = [
    (Vec3::X, Vec3::Z, Vec3::Y),
    (Vec3::NEG_X, Vec3::NEG_Z, Vec3::Y),
    (Vec3::Y, Vec3::X, Vec3::Z),
    (Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z),
    (Vec3::Z, Vec3::NEG_X, Vec3::Y),
    (Vec3::NEG_Z, Vec3::X, Vec3::Y),
];

// ============================================================================
// 1. Legacy-Compatible WeatheredRock Core (Preserved 1:1)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeatheredRock {
    pub seed: u64,
    /// Horizontal clearance radius in metres.
    pub radius: f32,
    /// Maximum height above the base datum in metres.
    pub height: f32,
    /// Even count in 2..=64. Mesh has 10 * subdivisions² triangles.
    pub subdivisions: u8,
    /// Retain an inward contact along +X at the given radius.
    pub pin_front: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum RockError {
    #[error("rock dimensions are out of bounds")]
    InvalidDimensions,
    #[error("rock subdivisions must be even and within the supported range")]
    InvalidSubdivisions,
    #[error("rock Voronoi cell configuration is out of bounds")]
    InvalidVoronoiConfig,
    #[error("invalid RockForge recipe: {0}")]
    InvalidRecipe(String),
    #[error("use the terrain volume cook for cave and tunnel output")]
    RequiresTerrainVolume,
    #[error("the rock surface cannot be projected from its interior origin")]
    NonRadialSurface,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockVertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// Local mineral variation in [0,1].
    pub mineral: f32,
    /// Accumulation on upward-facing sheltered ledges in [0,1].
    pub deposition: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockMesh {
    pub vertices: Vec<RockVertex>,
    pub indices: Vec<u32>,
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn ramp(a: f32, b: f32, t: f32) -> f32 {
    ease((t - a) / (b - a))
}

fn noise2(p: Vec2) -> f32 {
    let ij = p.floor().as_ivec2();
    let u = p - p.floor();
    let point = |x: i32, z: i32| {
        let h = ((ij.x + x) as u64) << 32 | (ij.y + z) as u32 as u64;
        (splitmix64(h) >> 40) as f32 * (1. / 8_388_608.) - 1.
    };
    mix(
        mix(point(0, 0), point(1, 0), ease(u.x)),
        mix(point(0, 1), point(1, 1), ease(u.x)),
        ease(u.y),
    )
}

fn noise3(p: Vec3) -> f32 {
    let ijk = p.floor().as_ivec3();
    let u = p - p.floor();
    let fx = ease(u.x);
    let fy = ease(u.y);
    let fz = ease(u.z);
    let corner = |dx: i32, dy: i32, dz: i32| {
        let hx = (ijk.x + dx) as i64 as u64;
        let hy = (ijk.y + dy) as i64 as u64;
        let hz = (ijk.z + dz) as i64 as u64;
        let h = splitmix64(
            hx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ hy.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ hz.wrapping_mul(0x94D0_49BB_1331_11EB),
        );
        (h >> 40) as f32 * (1.0 / 8_388_608.0) - 1.0
    };
    let c000 = corner(0, 0, 0);
    let c100 = corner(1, 0, 0);
    let c010 = corner(0, 1, 0);
    let c110 = corner(1, 1, 0);
    let c001 = corner(0, 0, 1);
    let c101 = corner(1, 0, 1);
    let c011 = corner(0, 1, 1);
    let c111 = corner(1, 1, 1);
    let x00 = mix(c000, c100, fx);
    let x10 = mix(c010, c110, fx);
    let x01 = mix(c001, c101, fx);
    let x11 = mix(c011, c111, fx);
    let y0 = mix(x00, x10, fy);
    let y1 = mix(x01, x11, fy);
    mix(y0, y1, fz)
}

impl WeatheredRock {
    /// Clip a column by six sloping joints, weather its bedding and
    /// triangulate its exposed sides without a singularity on the roof.
    pub fn build(self) -> Result<RockMesh, RockError> {
        if ![self.radius, self.height]
            .into_iter()
            .all(|v| (0.001..=10000.).contains(&v))
        {
            return Err(RockError::InvalidDimensions);
        }
        let n = self.subdivisions as usize;
        if !(2..=64).contains(&n) || !n.is_multiple_of(2) {
            return Err(RockError::InvalidSubdivisions);
        }
        let mut rng = SeedTreeRng::from_seed(self.seed);
        let mineral = rng.range_f32(0.0, 1.0);
        let phase = rng.next_f32() * TAU;
        let seed = Vec2::splat(rng.next_f32() * 89.);
        let roof = Vec2::from_angle(phase);
        let tilt = rng.range_f32(0.15, 0.31);

        let cuts: [(Vec2, f32, f32); 6] = std::array::from_fn(|i| {
            let a = phase + TAU * i as f32 / 6. + rng.range_f32(-0.19, 0.19);
            (
                Vec2::from_angle(a),
                rng.range_f32(0.68, 0.89),
                rng.range_f32(-0.18, 0.13),
            )
        });
        let mut points = Vec::with_capacity(5 * n * n + 2 * n + 1);
        let roof_count = (n + 1) * (n + 1);
        let mut index = vec![u32::MAX; roof_count + 4 * n * n];
        let mut sample = |x: usize, y: usize, z: usize| {
            let key = if y == n {
                x * (n + 1) + z
            } else {
                let perimeter = if z == 0 {
                    x
                } else if x == n {
                    n + z
                } else if z == n {
                    3 * n - x
                } else {
                    4 * n - z
                };
                roof_count + y * 4 * n + perimeter
            };
            let slot = &mut index[key];
            if *slot != u32::MAX {
                return *slot;
            }
            let uv = Vec2::new(x as f32, z as f32) * 2. / n as f32 - Vec2::ONE;
            let t = y as f32 / n as f32;
            let edge = uv.abs().max_element();
            let dir = uv.normalize_or_zero();
            let mut r = 1.0f32;
            for &(axis, width, lean) in &cuts {
                let dot = dir.dot(axis);
                if dot > 0.1 {
                    r = r.min((width + (t - 0.7) * lean) / dot);
                }
            }
            let joints = uv.dot(roof);
            let across = uv.perp_dot(roof);
            let field = seed + uv + Vec2::new(t * 0.6, t * 2.9);
            let wear = noise2(field * 3.7);
            let strata = (t * 5.3 + joints * 0.27 + 0.12 * wear).fract();
            r -= 0.048 * ramp(0.18, 0., (strata - 0.51).abs()) + 0.045 * wear;
            let shoulder = ramp(0.76, 1., t);
            r -= shoulder * (0.08 + 0.12 * (1. + across));
            if self.pin_front {
                let contact = ramp(0.80, 0.998, dir.x) * ramp(1., 0.88, t);
                r = mix(r, 1., contact);
            }
            let delta = dir * edge * r.clamp(0.36, 1.);
            let p2 = seed + delta;
            let facet = (0.87 + tilt * joints)
                .min(0.98 - across * 0.22)
                .min(1.13 + joints * 0.46 + across * 0.12);
            let bedding = noise2(p2 * 2.6) * 0.076 + noise2(p2 * 7.4) * 0.027;
            let mut top = (facet + bedding).min(1.);
            if self.pin_front {
                top = mix(top, 0.91, ramp(0.64, 1., dir.x) * edge);
            }
            let level = if t < 0.3 {
                mix(-0.74, 0., t / 0.3)
            } else {
                top * (t - 0.3) / 0.7
            };
            let p = Vec3::new(
                delta.x * self.radius,
                level * self.height,
                delta.y * self.radius,
            );
            *slot = points.len() as u32;
            points.push(p);
            *slot
        };
        let mut indices = Vec::with_capacity(n * n * 30);
        let mut quad = |a, b, c, d| indices.extend_from_slice(&[a, b, c, a, c, d]);
        for i in 0..n {
            for j in 0..n {
                for face in 0..5 {
                    let mut at = |u, v| match face {
                        0 => sample(v, n, u),
                        1 => sample(n, u, v),
                        2 => sample(0, v, u),
                        3 => sample(u, v, n),
                        _ => sample(v, u, 0),
                    };
                    let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    if (i + j) % 2 == 0 {
                        quad(a, b, c, d);
                    } else {
                        quad(b, c, d, a);
                    }
                }
            }
        }
        let mut normals = vec![Vec3::ZERO; points.len()];
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| points[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            for &i in tri {
                normals[i as usize] += n;
            }
        }
        let vertices = points
            .into_iter()
            .zip(normals)
            .map(|(position, n)| {
                let normal = n.normalize_or(Vec3::Y);
                let q = seed + position.xz() + Vec2::new(0.55 * position.y, position.y);
                let patch = noise2(q * 3.45) + 0.53 * noise2(q * 11.);
                let deposition = ramp(0.39, 0.96, normal.y * 0.72 + patch * 0.8);
                let mineral = (0.22 + mineral * 0.47 + 0.31 * patch).clamp(0., 1.);
                RockVertex {
                    position,
                    normal,
                    mineral,
                    deposition,
                }
            })
            .collect();
        Ok(RockMesh { vertices, indices })
    }
}

// ============================================================================
// 2. RockForge Geological Cleavage, Anisotropic 3D Voronoi & Strata SDF
// ============================================================================

/// Geological rock morphology archetype.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RockArchetype {
    ColumnarBasalt,
    SlateSlabs,
    BlockyGranite,
    LayeredSandstone,
    RiverCobble,
}

impl RockArchetype {
    /// Default [`ResponseCardId`] associated with this geological rock type.
    #[must_use]
    pub const fn default_response_card_id(self) -> ResponseCardId {
        match self {
            Self::ColumnarBasalt | Self::RiverCobble => ResponseCardId::WetBasalt,
            Self::SlateSlabs | Self::BlockyGranite | Self::LayeredSandstone => {
                ResponseCardId::Granite
            }
        }
    }
}

/// Arbitrary tectonic cleavage half-space plane (`n · p <= distance`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CleavagePlane {
    pub normal: Vec3,
    pub distance: f32,
    pub roughness: f32,
}

/// Anisotropic 3D Voronoi fracture configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoronoiFractureConfig {
    pub cell_count: usize,
    /// Metric scaling along `(x, y, z)`: e.g. `[0.35, 2.4, 0.35]` stretches cells
    /// vertically into basalt columns, `[2.2, 0.25, 2.2]` flattens into slate slabs.
    pub anisotropy: Vec3,
    /// Fracture seam gap / groove depth in meters.
    pub gap_m: f32,
    /// Cell seed jitter `[0.0, 1.0]`.
    pub jitter: f32,
    pub seed: u64,
}

impl VoronoiFractureConfig {
    /// Tall polygonal columns (Giant's Causeway / volcanic basalt).
    #[must_use]
    pub const fn columnar_basalt(seed: u64) -> Self {
        Self {
            cell_count: 14,
            anisotropy: Vec3::new(1.0, 0.22, 1.0), // small Y weight => tall Y columns
            gap_m: 0.045,
            jitter: 0.45,
            seed,
        }
    }

    /// Thin flat cleavage slabs (metamorphic slate / shale).
    #[must_use]
    pub const fn slate_slabs(seed: u64) -> Self {
        Self {
            cell_count: 16,
            anisotropy: Vec3::new(0.28, 1.85, 0.28), // large Y weight => thin horizontal slabs
            gap_m: 0.032,
            jitter: 0.55,
            seed,
        }
    }

    /// Isotropic angular granite blocks.
    #[must_use]
    pub const fn blocky_granite(seed: u64) -> Self {
        Self {
            cell_count: 10,
            anisotropy: Vec3::ONE,
            gap_m: 0.038,
            jitter: 0.85,
            seed,
        }
    }
}

/// Differential geological strata & curvature-preserving SDF weathering parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockStrataSpec {
    /// Baseline rock hardness `[0.05, 1.0]`.
    pub hardness: f32,
    /// Vertical spatial frequency of sedimentary/metamorphic strata bands (`cycles/m`).
    pub strata_freq: f32,
    /// Tectonic bedding dip tilt `[dx, dz]` (`tan(angle)`).
    pub dip_tilt_xz: Vec2,
    /// Protrusion amplitude of resistant hard layers (meters).
    pub ledge_protrusion: f32,
    /// Differential erosion amplitude of soft bands (meters).
    pub erosion_strength: f32,
    /// Preserves sharp fracture ridges (`0.0` = rounded cobble, `1.0` = razor fracture).
    pub ridge_preservation: f32,
}

impl Default for RockStrataSpec {
    fn default() -> Self {
        Self {
            hardness: 0.75,
            strata_freq: 2.6,
            dip_tilt_xz: Vec2::new(0.18, -0.09),
            ledge_protrusion: 0.08,
            erosion_strength: 0.06,
            ridge_preservation: 0.82,
        }
    }
}

/// Full configuration for [`RockForgeGenerator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockForgeConfig {
    pub archetype: RockArchetype,
    pub radius_m: f32,
    pub height_m: f32,
    /// Cube-sphere face subdivisions (`4..=32`).
    pub subdivisions: u8,
    pub cleavage_planes: Vec<CleavagePlane>,
    pub voronoi: VoronoiFractureConfig,
    pub strata: RockStrataSpec,
    pub fracture_age: f32,
    pub moisture_bias: f32,
    pub roundness: f32,
    pub response_card_id: u16,
    pub seed: u64,
}

impl RockForgeConfig {
    /// Builds a preset configuration for `archetype`.
    #[must_use]
    pub fn preset(archetype: RockArchetype, radius_m: f32, height_m: f32, seed: u64) -> Self {
        let mut rng = SeedTreeRng::from_seed(seed ^ 0x524F_434B);
        let plane_count = match archetype {
            RockArchetype::ColumnarBasalt => 8,
            RockArchetype::SlateSlabs => 9,
            RockArchetype::BlockyGranite => 10,
            RockArchetype::LayeredSandstone => 8,
            RockArchetype::RiverCobble => 6,
        };
        let mut cleavage_planes = Vec::with_capacity(plane_count);
        for i in 0..plane_count {
            let az = (i as f32 / plane_count as f32) * TAU + rng.range_f32(-0.22, 0.22);
            let el = match archetype {
                RockArchetype::ColumnarBasalt => rng.range_f32(-0.15, 0.25),
                RockArchetype::SlateSlabs => rng.range_f32(-0.55, 0.55),
                _ => rng.range_f32(-0.45, 0.65),
            };
            let n = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos()).normalize();
            let dist = rng.range_f32(0.76, 1.04) * radius_m.min(height_m);
            cleavage_planes.push(CleavagePlane {
                normal: n,
                distance: dist,
                roughness: rng.range_f32(0.015, 0.055),
            });
        }

        let (voronoi, strata, roundness, moisture_bias) = match archetype {
            RockArchetype::ColumnarBasalt => (
                VoronoiFractureConfig::columnar_basalt(seed),
                RockStrataSpec {
                    hardness: 0.88,
                    strata_freq: 1.2,
                    dip_tilt_xz: Vec2::new(0.06, 0.04),
                    ledge_protrusion: 0.03,
                    erosion_strength: 0.025,
                    ridge_preservation: 0.92,
                },
                0.08,
                0.35,
            ),
            RockArchetype::SlateSlabs => (
                VoronoiFractureConfig::slate_slabs(seed),
                RockStrataSpec {
                    hardness: 0.64,
                    strata_freq: 5.5,
                    dip_tilt_xz: Vec2::new(0.32, 0.14),
                    ledge_protrusion: 0.09,
                    erosion_strength: 0.07,
                    ridge_preservation: 0.88,
                },
                0.06,
                0.28,
            ),
            RockArchetype::BlockyGranite => (
                VoronoiFractureConfig::blocky_granite(seed),
                RockStrataSpec {
                    hardness: 0.90,
                    strata_freq: 1.1,
                    dip_tilt_xz: Vec2::new(0.12, -0.11),
                    ledge_protrusion: 0.04,
                    erosion_strength: 0.035,
                    ridge_preservation: 0.85,
                },
                0.15,
                0.15,
            ),
            RockArchetype::LayeredSandstone => (
                VoronoiFractureConfig::blocky_granite(seed),
                RockStrataSpec {
                    hardness: 0.55,
                    strata_freq: 4.2,
                    dip_tilt_xz: Vec2::new(0.24, -0.18),
                    ledge_protrusion: 0.12,
                    erosion_strength: 0.10,
                    ridge_preservation: 0.65,
                },
                0.22,
                0.12,
            ),
            RockArchetype::RiverCobble => (
                VoronoiFractureConfig {
                    cell_count: 6,
                    anisotropy: Vec3::ONE,
                    gap_m: 0.008,
                    jitter: 0.7,
                    seed,
                },
                RockStrataSpec {
                    hardness: 0.85,
                    strata_freq: 1.5,
                    dip_tilt_xz: Vec2::ZERO,
                    ledge_protrusion: 0.01,
                    erosion_strength: 0.015,
                    ridge_preservation: 0.15,
                },
                0.85,
                0.82,
            ),
        };

        Self {
            archetype,
            radius_m,
            height_m,
            subdivisions: 12,
            cleavage_planes,
            voronoi,
            strata,
            fracture_age: if archetype == RockArchetype::RiverCobble {
                0.92
            } else {
                0.25
            },
            moisture_bias,
            roundness,
            response_card_id: archetype.default_response_card_id().as_u16(),
            seed,
        }
    }
}

/// Rich geological rock vertex emitting all `MandalaEffect` / `GeoDetail` surface channels.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockForgeVertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// `@mineral` variation in `[0, 1]`.
    pub mineral: f32,
    /// `@deposition` dust/soil accumulation on sheltered upward ledges in `[0, 1]`.
    pub deposition: f32,
    /// `@crevice_ao` occlusion inside fracture seams & concave strata bands in `[0, 1]` (`1` = open, `0` = deep crevice).
    pub crevice_ao: f32,
    /// `@fracture_age` weathering maturity (`0` = fresh sharp cleavage, `1` = ancient rounded wear).
    pub fracture_age: f32,
    /// `@moisture` trapped crevice & capillary moisture `[0, 1]`.
    pub moisture: f32,
    /// Resistant band coverage within the bedding profile.
    #[serde(default)]
    pub strata: f32,
    /// Normalized removal due to the authored weathering passes.
    #[serde(default)]
    pub erosion: f32,
    /// Iron oxide, lichen, and salt surface coverage.
    #[serde(default)]
    pub coatings: [f32; 3],
}

/// Manifold geological rock mesh produced by [`RockForgeGenerator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockForgeMesh {
    pub vertices: Vec<RockForgeVertex>,
    pub indices: Vec<u32>,
    pub response_card_id: u16,
    pub centroid: Vec3,
    pub bounds_radius_m: f32,
}

impl RockForgeMesh {
    /// Converts into legacy [`RockMesh`] preserving `@mineral` and `@deposition`.
    #[must_use]
    pub fn to_rock_mesh(&self) -> RockMesh {
        RockMesh {
            vertices: self
                .vertices
                .iter()
                .map(|v| RockVertex {
                    position: v.position,
                    normal: v.normal,
                    mineral: v.mineral,
                    deposition: v.deposition,
                })
                .collect(),
            indices: self.indices.clone(),
        }
    }
}

/// Individual fractured shard/column/slab produced by [`RockForgeGenerator::fracture_voronoi_pieces`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FracturedRockPiece {
    pub cell_index: usize,
    pub world_offset: Vec3,
    pub mesh: RockForgeMesh,
}

/// Evaluated SDF sample at a 3D point inside [`RockForgeSdf`].
#[derive(Clone, Copy, Debug)]
struct SdfSample {
    dist: f32,
    crevice: f32,
    ridge: f32,
    strata_hard: f32,
    strata: f32,
    erosion: f32,
    patina: f32,
    weather_moisture: f32,
    weather_deposition: f32,
    coatings: [f32; 3],
}

/// Internal geological SDF combining N-plane cleavage, anisotropic 3D Voronoi cells,
/// and differential strata weathering.
struct RockForgeSdf<'a> {
    config: &'a RockForgeConfig,
    recipe: Option<&'a RecipeField>,
    voronoi_seeds: Vec<Vec3>,
    cell_planes: Vec<Vec<(Vec3, f32)>>,
}

impl<'a> RockForgeSdf<'a> {
    fn new(config: &'a RockForgeConfig, recipe: Option<&'a RecipeField>, fracture: bool) -> Self {
        let mut rng = SeedTreeRng::from_seed(config.voronoi.seed ^ 0xA3C5_9011);
        let count = config.voronoi.cell_count.clamp(1, 64);
        let mut seeds = Vec::with_capacity(count);
        for i in 0..count {
            let fi = i as f32 + 0.5;
            let phi = (1.0 - 2.0 * fi / count as f32).clamp(-0.98, 0.98).acos();
            let theta = fi * 2.399_963_2; // golden angle
            let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            let r = mix(0.25, 0.85, rng.next_f32()) * config.voronoi.jitter.clamp(0.0, 1.0);
            seeds.push(Vec3::new(
                dir.x * config.radius_m * r,
                dir.y * config.height_m * 0.5 * r,
                dir.z * config.radius_m * r,
            ));
        }
        let mut cell_planes = Vec::new();
        if fracture {
            let aniso = config.voronoi.anisotropy.max(Vec3::splat(0.05));
            let aniso_sq = aniso * aniso;
            for (i, &seed) in seeds.iter().enumerate() {
                cell_planes.push(
                    seeds
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &other)| {
                            if i == j {
                                return None;
                            }
                            let n = ((other - seed) * aniso_sq).normalize_or(Vec3::Y);
                            let plane_bias =
                                ((seed + other) * 0.5).dot(n) - config.voronoi.gap_m * 0.35;
                            Some((n, plane_bias))
                        })
                        .collect(),
                );
            }
        }
        Self {
            config,
            recipe,
            voronoi_seeds: seeds,
            cell_planes,
        }
    }

    /// Difference between the two nearest cell distances.
    fn voronoi_f2_minus_f1(&self, p: Vec3) -> f32 {
        let aniso = self.config.voronoi.anisotropy.max(Vec3::splat(0.05));
        let mut d1 = f32::INFINITY;
        let mut d2 = f32::INFINITY;
        for &seed in &self.voronoi_seeds {
            let diff = (p - seed) * aniso;
            let d = diff.length_squared();
            if d < d1 {
                d2 = d1;
                d1 = d;
            } else if d < d2 {
                d2 = d;
            }
        }
        (d2.sqrt() - d1.sqrt()).max(0.0)
    }

    fn eval(&self, world_position: Vec3, isolate_cell: Option<usize>) -> SdfSample {
        let p = self.recipe.map_or(world_position, |recipe| {
            recipe.body_frame.conjugate() * world_position
        });
        // 1. Base ellipsoid envelope
        let lower_bound = if self.recipe.is_some() { 0.005 } else { 0.05 };
        let rx = self.config.radius_m.max(lower_bound);
        let ry = (self.config.height_m * 0.5).max(lower_bound);
        let radii = self
            .recipe
            .and_then(|recipe| recipe.part)
            .map_or(Vec3::new(rx, ry, rx), |part| part.half_extent);
        let q_ell = p / radii;
        let k0 = q_ell.length();
        let k1 = (q_ell / radii).length().max(1e-5);
        let ellipsoid = if k0 <= 1e-6 {
            -rx.min(ry)
        } else {
            k0 * (k0 - 1.0) / k1
        };
        let envelope = self
            .recipe
            .map_or(RockEnvelope::Rounded, |recipe| recipe.envelope);
        let mut d = match envelope {
            RockEnvelope::Rounded => ellipsoid,
            RockEnvelope::Columnar => (p.xz().length() - rx).max(p.y.abs() - ry),
            RockEnvelope::Bedded => {
                let taper = rx * 0.075 * q_ell.y.clamp(-1.0, 1.0);
                let slab = (p.xz().length() - rx + taper).max(p.y.abs() - ry);
                mix(slab, ellipsoid, self.config.roundness)
            }
            RockEnvelope::Jointed => {
                let block = (p.abs() - radii).max_element();
                mix(block, ellipsoid, self.config.roundness)
            }
        };
        if let Some(part) = self.recipe.and_then(|recipe| recipe.part) {
            d = part.base_distance(p, ellipsoid, self.config.roundness);
        }

        // 2. N-plane tectonic cleavage intersection with curvature-preserving rounding
        let mut max_plane = f32::NEG_INFINITY;
        let mut second_plane = f32::NEG_INFINITY;
        let round_k = (self.config.roundness * 0.25 * rx.min(ry)).max(1e-4);
        for plane in &self.config.cleavage_planes {
            let n = plane.normal.normalize_or(Vec3::Y);
            let jitter = noise3(p * 3.1) * plane.roughness;
            let pd = p.dot(n) - plane.distance + jitter;
            if pd > max_plane {
                second_plane = max_plane;
                max_plane = pd;
            } else if pd > second_plane {
                second_plane = pd;
            }
        }

        if max_plane.is_finite() {
            let ridge_gap = (max_plane - second_plane).abs();
            // Small ridge_gap => near a dihedral cleavage ridge!
            let ridge_factor = 1.0 - ramp(0.0, 0.22 * rx, ridge_gap);
            let eff_round =
                round_k * (1.0 - 0.8 * self.config.strata.ridge_preservation * ridge_factor);
            // Smooth max(d, max_plane)
            let h = (eff_round - (d - max_plane).abs()).max(0.0) / eff_round.max(1e-5);
            d = d.max(max_plane) + h * h * eff_round * 0.25;

            // 3. Anisotropic Voronoi fracture seam or cell isolation
            let mut crevice = 0.0_f32;
            let mut cell_limit = f32::NEG_INFINITY;
            if let Some(target) = isolate_cell {
                cell_limit = self.cell_planes[target]
                    .iter()
                    .map(|&(normal, bias)| p.dot(normal) - bias)
                    .fold(f32::NEG_INFINITY, f32::max);
                if self.recipe.is_none() {
                    d = d.max(cell_limit);
                }
            } else if self.voronoi_seeds.len() > 1 && self.config.voronoi.gap_m > 0.0 {
                let seam_width = self.config.voronoi.gap_m * 2.4;
                let seam = 1.0 - ramp(0.0, seam_width, self.voronoi_f2_minus_f1(p));
                d += seam * self.config.voronoi.gap_m;
                crevice = seam;
            }
            if let Some(part) = self.recipe.and_then(|recipe| recipe.part) {
                let (groove, seam) = part.joint_groove(p);
                d += groove;
                crevice = crevice.max(seam);
            }
            // 4. Differential geological strata & curvature-preserving erosion
            let dip = self.config.strata.dip_tilt_xz;
            let hard_band = self.recipe.map_or_else(
                || {
                    let strata_coord = (p.y + p.x * dip.x + p.z * dip.y)
                        * self.config.strata.strata_freq
                        + 0.35 * noise3(p * 2.4);
                    (strata_coord * TAU).sin() * 0.5 + 0.5
                },
                |recipe| recipe.bedding(world_position),
            );
            let local_hardness =
                (self.config.strata.hardness * 0.6 + hard_band * 0.4).clamp(0.05, 1.0);

            // Preserve sharp cleavage ridges from strata erosion!
            let weather_mask = 1.0 - self.config.strata.ridge_preservation * ridge_factor * 0.85;
            let ledge_profile = if envelope == RockEnvelope::Bedded {
                // A resistant bed has a flatter exposed edge and a narrow transition into the
                // weaker bed. Reduce displacement on the top and bottom of the outcrop.
                let side = 1.0 - ramp(0.72, 1.0, q_ell.y.abs());
                (ramp(0.43, 0.68, hard_band) - 0.5) * side
            } else {
                hard_band - 0.5
            };
            let ledge = ledge_profile * self.config.strata.ledge_protrusion;
            let soft_wear = (1.0 - local_hardness)
                * self.config.strata.erosion_strength
                * (0.5 + 0.5 * noise3(p * 6.5));
            d -= (ledge - soft_wear) * weather_mask;

            // High-frequency crystalline micro-grain
            if self.recipe.is_none() {
                d += noise3(p * 14.0) * 0.008 * rx * (1.0 - 0.7 * self.config.roundness);
            }

            crevice = crevice.max((1.0 - hard_band) * 0.45).clamp(0.0, 1.0);
            let weather = self.recipe.map_or_else(Default::default, |field| {
                field.weather(world_position, radii, ridge_factor, local_hardness, crevice)
            });
            d += weather.removal_m;
            if self.recipe.is_some() {
                d = d.max(cell_limit);
            }
            SdfSample {
                dist: d,
                crevice,
                ridge: ridge_factor,
                strata_hard: local_hardness,
                strata: hard_band,
                erosion: weather.erosion,
                patina: weather.patina,
                weather_moisture: weather.moisture,
                weather_deposition: weather.deposition,
                coatings: weather.coatings,
            }
        } else {
            SdfSample {
                dist: d,
                crevice: 0.0,
                ridge: 0.0,
                strata_hard: self.config.strata.hardness,
                strata: 0.0,
                erosion: 0.0,
                patina: 0.0,
                weather_moisture: 0.0,
                weather_deposition: 0.0,
                coatings: [0.0; 3],
            }
        }
    }

    fn eval_normal(&self, p: Vec3, isolate_cell: Option<usize>) -> Vec3 {
        let eps = if self.recipe.is_some() {
            (self.config.radius_m.min(self.config.height_m * 0.5) * 0.006).clamp(0.00002, 0.02)
        } else {
            (self.config.radius_m * 0.015).clamp(0.002, 0.03)
        };
        let dx = self.eval(p + Vec3::X * eps, isolate_cell).dist
            - self.eval(p - Vec3::X * eps, isolate_cell).dist;
        let dy = self.eval(p + Vec3::Y * eps, isolate_cell).dist
            - self.eval(p - Vec3::Y * eps, isolate_cell).dist;
        let dz = self.eval(p + Vec3::Z * eps, isolate_cell).dist
            - self.eval(p - Vec3::Z * eps, isolate_cell).dist;
        Vec3::new(dx, dy, dz).normalize_or(Vec3::Y)
    }
}

/// Primary RockForge generator building curvature-preserving SDF outcrops and Voronoi shards.
#[derive(Clone, Copy, Debug, Default)]
pub struct RockForgeGenerator;

impl RockForgeGenerator {
    /// Builds a single manifold geological [`RockForgeMesh`] from `config`.
    pub fn build(config: &RockForgeConfig) -> Result<RockForgeMesh, RockError> {
        Self::validate_mesh_config(config)?;
        let sdf = RockForgeSdf::new(config, None, false);
        let (dirs, indices) = Self::projection_grid(config.subdivisions);
        Self::project(&sdf, &dirs, &indices, None, Vec3::ZERO)
    }

    /// Fractures `config` along its anisotropic 3D Voronoi cells into distinct watertight
    /// [`FracturedRockPiece`] meshes (e.g. basalt columns, slate slabs, granite shards).
    pub fn fracture_voronoi_pieces(
        config: &RockForgeConfig,
    ) -> Result<Vec<FracturedRockPiece>, RockError> {
        Self::fracture(config, None)
    }

    fn fracture(
        config: &RockForgeConfig,
        recipe: Option<&RecipeField>,
    ) -> Result<Vec<FracturedRockPiece>, RockError> {
        Self::validate_mesh_config(config)?;
        if config.voronoi.cell_count == 0 || config.voronoi.cell_count > 64 {
            return Err(RockError::InvalidVoronoiConfig);
        }
        let sdf = RockForgeSdf::new(config, recipe, true);
        let (dirs, indices) = Self::projection_grid(config.subdivisions);
        let mut pieces = Vec::with_capacity(sdf.voronoi_seeds.len());
        for (idx, &seed_pos) in sdf.voronoi_seeds.iter().enumerate() {
            let seed_pos = recipe.map_or(seed_pos, |field| field.body_frame * seed_pos);
            // A deeply worn cell can vanish. Its ID stays reserved so the following cells retain
            // their previous IDs. Never substitute made-up radial coordinates for a missing cell.
            if recipe.is_some() && sdf.eval(seed_pos, Some(idx)).dist >= 0.0 {
                continue;
            }
            let mesh = Self::project(&sdf, &dirs, &indices, Some(idx), seed_pos)?;
            pieces.push(FracturedRockPiece {
                cell_index: idx,
                world_offset: seed_pos,
                mesh,
            });
        }
        if pieces.is_empty() {
            return Err(RockError::NonRadialSurface);
        }
        Ok(pieces)
    }

    fn validate_mesh_config(config: &RockForgeConfig) -> Result<(), RockError> {
        if !(0.01..=500.0).contains(&config.radius_m) || !(0.01..=500.0).contains(&config.height_m)
        {
            return Err(RockError::InvalidDimensions);
        }
        if !(2..=48).contains(&config.subdivisions) || !config.subdivisions.is_multiple_of(2) {
            return Err(RockError::InvalidSubdivisions);
        }
        Ok(())
    }

    fn projection_grid(subdivisions: u8) -> (Vec<Vec3>, Vec<u32>) {
        let n = usize::from(subdivisions);
        // Build welded cube-sphere directions (6 faces * (n+1)^2, welded by quantized dir key)
        let mut raw_dirs = Vec::with_capacity(6 * (n + 1) * (n + 1));
        let mut dir_indices = Vec::with_capacity(6 * n * n * 6);
        let mut corner_map = std::collections::BTreeMap::<[i32; 3], u32>::new();

        for (normal, u_ax, v_ax) in CUBE_PROJECTION_AXES {
            let mut grid = vec![0_u32; (n + 1) * (n + 1)];
            for iy in 0..=n {
                for ix in 0..=n {
                    let u = (ix as f32 / n as f32) * 2.0 - 1.0;
                    let v = (iy as f32 / n as f32) * 2.0 - 1.0;
                    let d = (normal + u_ax * u + v_ax * v).normalize();
                    let key = [
                        (d.x * 100_000.0).round() as i32,
                        (d.y * 100_000.0).round() as i32,
                        (d.z * 100_000.0).round() as i32,
                    ];
                    let vid = *corner_map.entry(key).or_insert_with(|| {
                        let id = raw_dirs.len() as u32;
                        raw_dirs.push(d);
                        id
                    });
                    grid[iy * (n + 1) + ix] = vid;
                }
            }
            for iy in 0..n {
                for ix in 0..n {
                    let a = grid[iy * (n + 1) + ix];
                    let b = grid[iy * (n + 1) + ix + 1];
                    let c = grid[(iy + 1) * (n + 1) + ix + 1];
                    let d = grid[(iy + 1) * (n + 1) + ix];
                    dir_indices.extend_from_slice(&[a, c, b, a, d, c]);
                }
            }
        }
        (raw_dirs, dir_indices)
    }

    fn project(
        sdf: &RockForgeSdf<'_>,
        raw_dirs: &[Vec3],
        dir_indices: &[u32],
        isolate_cell: Option<usize>,
        origin: Vec3,
    ) -> Result<RockForgeMesh, RockError> {
        let config = sdf.config;
        let max_r = config.radius_m.max(config.height_m * 0.5) * 1.65;
        let min_r = max_r * 0.08;
        let typed = sdf.recipe.is_some();
        if typed && sdf.eval(origin, isolate_cell).dist >= 0.0 {
            return Err(RockError::NonRadialSurface);
        }
        // Project each direction onto the SDF zero-isosurface via ray march + bisection
        let mut vertices = Vec::with_capacity(raw_dirs.len());
        let mut max_bound = 0.0_f32;
        let mut centroid_acc = Vec3::ZERO;

        for &dir in raw_dirs {
            let (mut lo, mut hi) = if let Some(recipe) = sdf.recipe {
                // Bound each ray by the ellipsoid's expanded AABB. A very thin stone
                // then keeps the same precision on its top as around its perimeter.
                let extents = recipe.part.map_or_else(
                    || Vec3::new(config.radius_m, config.height_m * 0.5, config.radius_m) * 1.5,
                    |part| part.half_extent * 1.65,
                );
                let inverse = recipe.body_frame.conjugate();
                let local_origin = inverse * origin;
                let local_dir = inverse * dir;
                let bounds = (extents - local_origin * local_dir.signum())
                    / local_dir.abs().max(Vec3::splat(1e-10));
                let outside = bounds.min_element();
                if sdf.eval(origin + dir * outside, isolate_cell).dist <= 0.0 {
                    return Err(RockError::NonRadialSurface);
                }
                (0.0, outside)
            } else {
                // Preserve legacy topology and default bounds for old SOP assets.
                let mut outside = max_r;
                let mut bracket = (min_r * 1.5, min_r * 1.5);
                for step in 1..=28 {
                    let r = mix(max_r, min_r, step as f32 / 28.0);
                    if sdf.eval(origin + dir * r, isolate_cell).dist <= 0.0 {
                        bracket = (r, outside);
                        break;
                    }
                    outside = r;
                }
                bracket
            };
            for _ in 0..if typed { 16 } else { 10 } {
                if lo == hi {
                    break;
                }
                let mid = 0.5 * (lo + hi);
                if sdf.eval(origin + dir * mid, isolate_cell).dist <= 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let final_r = 0.5 * (lo + hi);

            let world_p = origin + dir * final_r;
            let local_p = world_p - origin;
            let sample = sdf.eval(world_p, isolate_cell);
            let normal = sdf.eval_normal(world_p, isolate_cell);

            let patch = noise3(world_p * 2.8) * 0.5 + 0.5;
            let mineral =
                (0.25 + sample.strata_hard * 0.45 + patch * 0.30 + sample.patina).clamp(0.0, 1.0);
            let deposition = (ramp(0.30, 0.92, normal.y * 0.78 + (1.0 - sample.ridge) * 0.22)
                + sample.weather_deposition)
                .clamp(0.0, 1.0);
            let crevice_ao = (1.0 - sample.crevice * 0.85).clamp(0.10, 1.0);
            let fracture_age = (config.fracture_age * (1.0 - 0.55 * sample.ridge)
                + (1.0 - sample.strata_hard) * 0.2)
                .clamp(0.0, 1.0);
            let moisture = (config.moisture_bias * (0.45 + 0.55 * sample.crevice)
                + (1.0 - normal.y.abs()) * 0.15
                + sample.weather_moisture)
                .clamp(0.0, 1.0);

            max_bound = max_bound.max(local_p.length());
            centroid_acc += local_p;

            vertices.push(RockForgeVertex {
                position: local_p,
                normal,
                mineral,
                deposition,
                crevice_ao,
                fracture_age,
                moisture,
                strata: sample.strata,
                erosion: sample.erosion,
                coatings: sample.coatings,
            });
        }

        let centroid = if vertices.is_empty() {
            Vec3::ZERO
        } else {
            centroid_acc / vertices.len() as f32
        };

        Ok(RockForgeMesh {
            vertices,
            indices: dir_indices.to_vec(),
            response_card_id: config.response_card_id,
            centroid,
            bounds_radius_m: max_bound,
        })
    }
}

// ============================================================================
// 3. Hierarchical Boulder -> Talus -> Scree -> River-Rounded Pebble Cascade
// ============================================================================

/// Size/geomorphology tier in the hierarchical rock cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RockCascadeTier {
    Boulder,
    Talus,
    Scree,
    RiverPebble,
}

/// Terrain geomorphology sample passed into [`generate_rock_cascade`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerrainSampleInput {
    pub height_m: f32,
    pub normal: Vec3,
    pub slope_rad: f32,
    pub curvature: f32,
    pub flow_accum: f32,
    pub moisture: f32,
}

/// Soil/debris skirt modification stamped into the terrain `HeightField` so boulders embed naturally.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightDelta {
    pub x: f32,
    pub z: f32,
    pub radius_m: f32,
    pub delta_y_m: f32,
    pub skirt_roughness: f32,
    pub response_card_id: u16,
}

/// Single rock placement emitted by [`generate_rock_cascade`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedCascadeRock {
    pub tier: RockCascadeTier,
    pub archetype: RockArchetype,
    pub position: Vec3,
    pub rotation: Quat,
    pub radius_m: f32,
    pub roundness: f32,
    pub moisture: f32,
    pub fracture_age: f32,
    pub response_card_id: u16,
    pub seed: u64,
}

/// Configuration for [`generate_rock_cascade`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RockCascadeConfig {
    pub bounds_min_xz: [f32; 2],
    pub bounds_max_xz: [f32; 2],
    pub sample_step_m: f32,
    pub cliff_slope_min_rad: f32,
    pub river_flow_threshold: f32,
    pub boulder_radius_range: [f32; 2],
    pub talus_radius_range: [f32; 2],
    pub scree_radius_range: [f32; 2],
    pub pebble_radius_range: [f32; 2],
    pub max_cascade_steps: usize,
    pub seed: u64,
}

impl Default for RockCascadeConfig {
    fn default() -> Self {
        Self {
            bounds_min_xz: [-40.0, -40.0],
            bounds_max_xz: [40.0, 40.0],
            sample_step_m: 4.0,
            cliff_slope_min_rad: 0.42,
            river_flow_threshold: 8.0,
            boulder_radius_range: [1.1, 2.4],
            talus_radius_range: [0.35, 0.95],
            scree_radius_range: [0.08, 0.28],
            pebble_radius_range: [0.06, 0.22],
            max_cascade_steps: 5,
            seed: 9001,
        }
    }
}

/// Full output of [`generate_rock_cascade`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RockCascadeOutput {
    pub rocks: Vec<PlacedCascadeRock>,
    pub height_deltas: Vec<HeightDelta>,
}

/// Generates a deterministic hierarchical **Boulder -> Talus -> Scree -> River-Rounded Pebble**
/// cascade driven by terrain slope, curvature, and `flow_accum`, stamping soil debris skirts
/// (`HeightDelta`) beneath boulders and large talus blocks.
pub fn generate_rock_cascade<F>(config: &RockCascadeConfig, sample_fn: F) -> RockCascadeOutput
where
    F: Fn(f32, f32) -> TerrainSampleInput,
{
    let mut out = RockCascadeOutput::default();
    let step = config.sample_step_m.max(0.5);
    let min_x = config.bounds_min_xz[0].min(config.bounds_max_xz[0]);
    let max_x = config.bounds_min_xz[0].max(config.bounds_max_xz[0]);
    let min_z = config.bounds_min_xz[1].min(config.bounds_max_xz[1]);
    let max_z = config.bounds_min_xz[1].max(config.bounds_max_xz[1]);

    let nx = ((max_x - min_x) / step).floor().max(1.0) as i32;
    let nz = ((max_z - min_z) / step).floor().max(1.0) as i32;

    for iz in 0..=nz {
        for ix in 0..=nx {
            let cell_h = splitmix64(
                config.seed
                    ^ (ix as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
                    ^ (iz as i64 as u64).wrapping_mul(0xA5A3_564E_27F8_862D),
            );
            let mut rng = SeedTreeRng::from_seed(cell_h);
            let x = min_x + (ix as f32 + 0.15 + 0.7 * rng.next_f32()) * step;
            let z = min_z + (iz as f32 + 0.15 + 0.7 * rng.next_f32()) * step;
            if x > max_x || z > max_z {
                continue;
            }
            let s = sample_fn(x, z);

            // 1. River-rounded pebbles & wet shore boulders in high flow_accum channels
            if s.flow_accum >= config.river_flow_threshold {
                let count = 1 + (rng.next_u64() as usize % 3);
                for _ in 0..count {
                    let px = x + rng.range_f32(-step * 0.4, step * 0.4);
                    let pz = z + rng.range_f32(-step * 0.4, step * 0.4);
                    let ps = sample_fn(px, pz);
                    let r =
                        rng.range_f32(config.pebble_radius_range[0], config.pebble_radius_range[1]);
                    let yaw = rng.range_f32(0.0, TAU);
                    out.rocks.push(PlacedCascadeRock {
                        tier: RockCascadeTier::RiverPebble,
                        archetype: RockArchetype::RiverCobble,
                        position: Vec3::new(px, ps.height_m - r * 0.25, pz),
                        rotation: Quat::from_rotation_y(yaw),
                        radius_m: r,
                        roundness: 0.88,
                        moisture: ps.moisture.max(0.75),
                        fracture_age: 0.94,
                        response_card_id: ResponseCardId::WetBasalt.as_u16(),
                        seed: rng.next_u64(),
                    });
                }
                continue;
            }

            // 2. Cliff shed: trace steepest descent downslope spawning Boulder -> Talus -> Scree
            if s.slope_rad >= config.cliff_slope_min_rad {
                let mut cur_x = x;
                let mut cur_z = z;
                let mut boulder_placed = false;

                for hop in 0..config.max_cascade_steps {
                    let hs = sample_fn(cur_x, cur_z);
                    let downhill = Vec2::new(hs.normal.x, hs.normal.z);
                    if downhill.length_squared() < 1e-5 {
                        break;
                    }
                    let dir = downhill.normalize();

                    if !boulder_placed
                        && (hs.slope_rad < config.cliff_slope_min_rad * 0.9 || hop >= 1)
                    {
                        // Hero boulder comes to rest at slope toe / bench and stamps a soil skirt
                        let br = rng.range_f32(
                            config.boulder_radius_range[0],
                            config.boulder_radius_range[1],
                        );
                        let embed = br * 0.28;
                        let yaw = rng.range_f32(0.0, TAU);
                        out.rocks.push(PlacedCascadeRock {
                            tier: RockCascadeTier::Boulder,
                            archetype: RockArchetype::BlockyGranite,
                            position: Vec3::new(cur_x, hs.height_m - embed, cur_z),
                            rotation: Quat::from_rotation_y(yaw)
                                * Quat::from_rotation_x(rng.range_f32(-0.2, 0.2)),
                            radius_m: br,
                            roundness: 0.18,
                            moisture: hs.moisture,
                            fracture_age: 0.30,
                            response_card_id: ResponseCardId::Granite.as_u16(),
                            seed: rng.next_u64(),
                        });
                        // Stamp upslope debris wedge & perimeter soil collar
                        out.height_deltas.push(HeightDelta {
                            x: cur_x - dir.x * br * 0.55,
                            z: cur_z - dir.y * br * 0.55,
                            radius_m: br * 1.45,
                            delta_y_m: br * 0.24,
                            skirt_roughness: 0.65,
                            response_card_id: ResponseCardId::MuddyLoam.as_u16(),
                        });
                        boulder_placed = true;
                    } else if hop == 0 || rng.next_f32() < 0.65 {
                        // Talus block
                        let tr = rng
                            .range_f32(config.talus_radius_range[0], config.talus_radius_range[1]);
                        let yaw = rng.range_f32(0.0, TAU);
                        out.rocks.push(PlacedCascadeRock {
                            tier: RockCascadeTier::Talus,
                            archetype: RockArchetype::SlateSlabs,
                            position: Vec3::new(cur_x, hs.height_m - tr * 0.22, cur_z),
                            rotation: Quat::from_rotation_y(yaw)
                                * Quat::from_rotation_z(rng.range_f32(-0.35, 0.35)),
                            radius_m: tr,
                            roundness: 0.12,
                            moisture: hs.moisture,
                            fracture_age: 0.22,
                            response_card_id: ResponseCardId::Granite.as_u16(),
                            seed: rng.next_u64(),
                        });
                        if tr > 0.6 {
                            out.height_deltas.push(HeightDelta {
                                x: cur_x,
                                z: cur_z,
                                radius_m: tr * 1.35,
                                delta_y_m: tr * 0.15,
                                skirt_roughness: 0.5,
                                response_card_id: ResponseCardId::MuddyLoam.as_u16(),
                            });
                        }
                    } else {
                        // Scree fan fragments
                        for _ in 0..2 {
                            let sx = cur_x + rng.range_f32(-1.2, 1.2);
                            let sz = cur_z + rng.range_f32(-1.2, 1.2);
                            let ss = sample_fn(sx, sz);
                            let sr = rng.range_f32(
                                config.scree_radius_range[0],
                                config.scree_radius_range[1],
                            );
                            out.rocks.push(PlacedCascadeRock {
                                tier: RockCascadeTier::Scree,
                                archetype: RockArchetype::SlateSlabs,
                                position: Vec3::new(sx, ss.height_m - sr * 0.18, sz),
                                rotation: Quat::from_rotation_y(rng.range_f32(0.0, TAU)),
                                radius_m: sr,
                                roundness: 0.08,
                                moisture: ss.moisture,
                                fracture_age: 0.15,
                                response_card_id: ResponseCardId::Granite.as_u16(),
                                seed: rng.next_u64(),
                            });
                        }
                    }

                    let hop_dist = step * rng.range_f32(0.65, 1.15);
                    cur_x += dir.x * hop_dist + rng.range_f32(-0.5, 0.5);
                    cur_z += dir.y * hop_dist + rng.range_f32(-0.5, 0.5);
                }
            }
        }
    }

    out
}

/// Applies [`HeightDelta`] soil debris skirts onto a row-major terrain height grid.
pub fn apply_height_deltas_to_grid(
    heights: &mut [f32],
    width: usize,
    height: usize,
    origin_xz: [f32; 2],
    cell_size_m: f32,
    deltas: &[HeightDelta],
) {
    if width == 0 || height == 0 || cell_size_m <= 1e-5 {
        return;
    }
    for d in deltas {
        let r = d.radius_m.max(0.05);
        let min_gx = (((d.x - r - origin_xz[0]) / cell_size_m).floor() as isize).max(0) as usize;
        let max_gx = (((d.x + r - origin_xz[0]) / cell_size_m).ceil() as isize)
            .min(width as isize - 1) as usize;
        let min_gz = (((d.z - r - origin_xz[1]) / cell_size_m).floor() as isize).max(0) as usize;
        let max_gz = (((d.z + r - origin_xz[1]) / cell_size_m).ceil() as isize)
            .min(height as isize - 1) as usize;

        for gz in min_gz..=max_gz {
            let wz = origin_xz[1] + gz as f32 * cell_size_m;
            for gx in min_gx..=max_gx {
                let wx = origin_xz[0] + gx as f32 * cell_size_m;
                let dist = ((wx - d.x).powi(2) + (wz - d.z).powi(2)).sqrt();
                if dist < r {
                    let t = 1.0 - dist / r;
                    let w = t * t * (3.0 - 2.0 * t);
                    heights[gz * width + gx] += d.delta_y_m * w;
                }
            }
        }
    }
}

// ============================================================================
// 4. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_weathered_rock_compatibility_preserved() {
        let rock = WeatheredRock {
            seed: 42,
            radius: 1.5,
            height: 1.2,
            subdivisions: 12,
            pin_front: true,
        }
        .build()
        .unwrap();
        assert!(!rock.vertices.is_empty());
        assert_eq!(rock.indices.len(), 10 * 12 * 12 * 3);
        assert!(
            rock.vertices
                .iter()
                .all(|v| v.mineral >= 0.0 && v.mineral <= 1.0 && v.deposition >= 0.0)
        );
    }

    #[test]
    fn rock_forge_voronoi_and_strata_emit_geological_channels() {
        for archetype in [
            RockArchetype::ColumnarBasalt,
            RockArchetype::SlateSlabs,
            RockArchetype::BlockyGranite,
            RockArchetype::LayeredSandstone,
            RockArchetype::RiverCobble,
        ] {
            let cfg = RockForgeConfig::preset(archetype, 1.4, 2.0, 1337);
            let mesh = RockForgeGenerator::build(&cfg).unwrap();
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.indices.is_empty());
            assert_eq!(
                mesh.response_card_id,
                archetype.default_response_card_id().as_u16()
            );
            for v in &mesh.vertices {
                assert!(v.position.is_finite());
                assert!((v.normal.length() - 1.0).abs() < 1e-3);
                assert!((0.0..=1.0).contains(&v.mineral));
                assert!((0.0..=1.0).contains(&v.deposition));
                assert!((0.0..=1.0).contains(&v.crevice_ao));
                assert!((0.0..=1.0).contains(&v.fracture_age));
                assert!((0.0..=1.0).contains(&v.moisture));
            }
        }

        // Anisotropic Voronoi fracture pieces
        let mut basalt_cfg = RockForgeConfig::preset(RockArchetype::ColumnarBasalt, 2.0, 3.0, 77);
        basalt_cfg.voronoi.cell_count = 6;
        basalt_cfg.subdivisions = 6;
        let pieces = RockForgeGenerator::fracture_voronoi_pieces(&basalt_cfg).unwrap();
        assert_eq!(pieces.len(), 6);
        assert!(pieces.iter().all(|p| !p.mesh.vertices.is_empty()));
    }

    #[test]
    fn rock_cascade_generates_boulder_talus_scree_pebble_and_soil_skirts() {
        let cfg = RockCascadeConfig {
            bounds_min_xz: [-20.0, -20.0],
            bounds_max_xz: [20.0, 20.0],
            sample_step_m: 4.0,
            ..Default::default()
        };

        // Synthetic terrain: steep cliff on x < 0 shedding east into flat valley, river at z > 10
        let sample_fn = |x: f32, z: f32| -> TerrainSampleInput {
            let cliff_h = if x < 0.0 { (-x) * 0.9 } else { 0.0 };
            let normal = if x < 0.0 {
                Vec3::new(0.9, 1.0, 0.0).normalize()
            } else {
                Vec3::Y
            };
            let slope_rad = normal.dot(Vec3::Y).clamp(-1.0, 1.0).acos();
            let flow_accum = if z > 10.0 && x > 2.0 { 16.0 } else { 0.5 };
            TerrainSampleInput {
                height_m: cliff_h,
                normal,
                slope_rad,
                curvature: if x.abs() < 2.0 { -0.4 } else { 0.1 },
                flow_accum,
                moisture: if flow_accum > 8.0 { 0.9 } else { 0.2 },
            }
        };

        let out = generate_rock_cascade(&cfg, sample_fn);
        assert!(!out.rocks.is_empty());
        assert!(!out.height_deltas.is_empty());

        let has_boulder = out.rocks.iter().any(|r| r.tier == RockCascadeTier::Boulder);
        let has_talus = out.rocks.iter().any(|r| r.tier == RockCascadeTier::Talus);
        let has_pebble = out
            .rocks
            .iter()
            .any(|r| r.tier == RockCascadeTier::RiverPebble);
        assert!(has_boulder && has_talus && has_pebble);

        // Soil debris skirts raise terrain around boulders
        let mut grid = vec![0.0_f32; 40 * 40];
        apply_height_deltas_to_grid(&mut grid, 40, 40, [-20.0, -20.0], 1.0, &out.height_deltas);
        assert!(grid.iter().any(|&h| h > 0.01));
    }
}
