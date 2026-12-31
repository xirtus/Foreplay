// SPDX-License-Identifier: MPL-2.0
//! Botanical Authoring Tools, Site Growth, Planar Sawing, Pathology, BVH Roots,
//! Hanging Vines, and Parametric Rock/Mineral Generators (`foreplay-core::arbor_tools`).
//!
//! Pure-Rust, `MPL-2.0`, `#![forbid(unsafe_code)]` implementations of Bet M4 & ProcThreeTree
//! subsystems:
//! - Non-destructive path-addressed [`BranchSketchStroke`] (`BranchHierarchyPath`)
//! - 1..500 year site-driven [`GrowthSiteSim`] (`SoilKind`, `TerrainExposure`)
//! - Slanted planar [`saw_botanical_surface`] (`SawCutConfig`) + 19-species [`synthesize_timber_end_grain`]
//! - Bark peeling (`peel_bark`), [`DeadStubConfig`], [`ThornConfig`], [`TreeConditionFlags`], [`EpiphytePlacement`]
//! - Triangle BVH [`RootSiteBvh`] + 12 [`RootArchetype`]s + [`RootNetwork`] + [`RootLod`]
//! - 10-archetype [`HangingVineSolver`] (`Hang`, `Climb`, `Trim`) with `_hang` wind attributes
//! - Parametric 25-formation rock & 100-variant mineral [`RockMineralGenerator`]

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::pcg_botanical_tree::{BotanicalMeshSurface, BranchSkeleton, TreeWindVertexAttrib};

// ============================================================================
// 0. Deterministic Mulberry32 PRNG & Periodic 2D Noise
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Mulberry32(u32);

impl Mulberry32 {
    #[inline]
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f32) * (1.0 / 4_294_967_296.0)
    }
}

#[inline]
fn sat(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = sat((x - edge0) / (edge1 - edge0).max(1e-6));
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let mn = ax.min(ay);
    let mx = ax.max(ay).max(1e-12);
    let a = mn / mx;
    let s = a * a;
    let mut r = ((-0.046_496_475 * s + 0.159_314_22) * s - 0.327_622_76) * s * a + a;
    if ay > ax {
        r = std::f32::consts::FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 { -r } else { r }
}

struct PeriodicNoise256 {
    data: Vec<f32>,
}

impl PeriodicNoise256 {
    fn new(seed: u32) -> Self {
        let mut r = Mulberry32(seed);
        let mut data = Vec::with_capacity(65_536);
        for _ in 0..65_536 {
            data.push(r.next_f32());
        }
        Self { data }
    }

    #[inline]
    fn sample(&self, u: f32, v: f32, w: usize, h: usize) -> f32 {
        let x = u.clamp(0.0, 0.999_999) * (w as f32);
        let y = v.clamp(0.0, 0.999_999) * (h as f32);
        let xi = x as usize;
        let yi = y as usize;
        let tx = x - xi as f32;
        let ty = y - yi as f32;
        let sx = tx * tx * (3.0 - 2.0 * tx);
        let sy = ty * ty * (3.0 - 2.0 * ty);
        let x0 = xi & 255;
        let x1 = (if xi + 1 >= w { 0 } else { xi + 1 }) & 255;
        let y0 = yi & 255;
        let y1 = (if yi + 1 >= h { 0 } else { yi + 1 }) & 255;
        let a = self.data[y0 * 256 + x0];
        let b = self.data[y0 * 256 + x1];
        let c = self.data[y1 * 256 + x0];
        let d = self.data[y1 * 256 + x1];
        let ab = a + (b - a) * sx;
        let cd = c + (d - c) * sx;
        ab + (cd - ab) * sy
    }
}

// ============================================================================
// 1. Non-Destructive Path-Addressed BranchSketch
// ============================================================================

/// Topological attachment address surviving upstream fork/root/age mutations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BranchHierarchyPath {
    /// Owning stem ID (`0` = primary trunk, `>= 1` = user sketch stems / suckers).
    pub parent_stem: u32,
    /// Ordered child fork indices from stem root down to target host branch.
    pub parent_fork_path: Vec<u16>,
    /// Normalized parameter `[0.0, 1.0]` along the resolved host branch.
    pub t: f32,
}

/// Rig attachment record linking each tube grid to its parent grid & collar rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BranchSketchRigLink {
    pub host: i32,
    pub host_t: f32,
    pub collar_extra: u16,
}

#[derive(Clone, Debug)]
struct HierarchyNode {
    grid: usize,
    children: Vec<usize>,
}

/// Path resolver mapping [`BranchHierarchyPath`] to live grid indices without raw index drift.
#[derive(Clone, Debug, Default)]
pub struct BranchHierarchyIndex {
    nodes: Vec<HierarchyNode>,
    stems: HashMap<u32, usize>,
}

impl BranchHierarchyIndex {
    /// Builds an index from parallel `links` and `stems_at_grid` arrays.
    #[must_use]
    pub fn build(links: &[BranchSketchRigLink], stems_at_grid: &[Option<u32>]) -> Self {
        let mut nodes = Vec::with_capacity(links.len());
        let mut stems = HashMap::new();
        for (grid, link) in links.iter().enumerate() {
            let owner = stems_at_grid.get(grid).copied().flatten();
            let idx = nodes.len();
            nodes.push(HierarchyNode {
                grid,
                children: Vec::new(),
            });
            if let Some(ow) = owner {
                stems.insert(ow, idx);
            } else if link.host >= 0 && (link.host as usize) < idx {
                nodes[link.host as usize].children.push(idx);
            }
        }
        Self { nodes, stems }
    }

    /// Resolves `path` to a surviving grid index, gracefully falling back to the deepest
    /// surviving ancestor if upper forks were pruned.
    #[must_use]
    pub fn resolve(&self, path: &BranchHierarchyPath) -> Option<usize> {
        let mut cur = *self.stems.get(&path.parent_stem)?;
        for &fork_idx in &path.parent_fork_path {
            let fi = usize::from(fork_idx);
            if fi < self.nodes[cur].children.len() {
                cur = self.nodes[cur].children[fi];
            } else {
                break;
            }
        }
        Some(self.nodes[cur].grid)
    }
}

/// Non-destructive user-drawn 3D branch stroke anchored via [`BranchHierarchyPath`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BranchSketchStroke {
    pub id: u32,
    pub anchor: BranchHierarchyPath,
    /// Relative offset points from attachment point (in meters).
    pub control_points: Vec<Vec3>,
    pub radius_scale: f32,
    pub simplify_tolerance: f32,
    pub bend_rad: f32,
    pub whorl_count: u8,
}

impl BranchSketchStroke {
    /// Arc-length uniform Catmull-Rom resample returning `steps + 1` points anchored at `base`.
    #[must_use]
    pub fn resample_catmull_rom(&self, base: Vec3, scale: f32, steps: usize) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(steps + 1);
        let mut ctrl = Vec::with_capacity(self.control_points.len() + 1);
        ctrl.push(base);
        for &p in &self.control_points {
            ctrl.push(base + p * scale);
        }
        if ctrl.len() < 2 || steps == 0 {
            out.push(base);
            return out;
        }

        let eval_catmull = |p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32| -> Vec3 {
            let u2 = u * u;
            let u3 = u2 * u;
            (p1 * 2.0
                + (p2 - p0) * u
                + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * u2
                + (-p0 + p1 * 3.0 - p2 * 3.0 + p3) * u3)
                * 0.5
        };

        let n_seg = ctrl.len() - 1;
        let sub = 8usize;
        let mut dense = Vec::with_capacity(n_seg * sub + 1);
        let mut cum_len = Vec::with_capacity(n_seg * sub + 1);
        let mut acc = 0.0f32;
        for seg in 0..n_seg {
            let p0 = if seg == 0 { ctrl[0] } else { ctrl[seg - 1] };
            let p1 = ctrl[seg];
            let p2 = ctrl[seg + 1];
            let p3 = if seg + 2 < ctrl.len() {
                ctrl[seg + 2]
            } else {
                *ctrl.last().unwrap_or(&p2)
            };
            for s in 0..sub {
                let u = s as f32 / sub as f32;
                let pt = eval_catmull(p0, p1, p2, p3, u);
                if let Some(&prev) = dense.last() {
                    acc += pt.distance(prev);
                }
                dense.push(pt);
                cum_len.push(acc);
            }
        }
        let last_pt = *ctrl.last().unwrap_or(&base);
        if let Some(&prev) = dense.last() {
            acc += last_pt.distance(prev);
        }
        dense.push(last_pt);
        cum_len.push(acc);

        out.push(base);
        let mut cursor = 0usize;
        for k in 1..=steps {
            let target = acc * (k as f32 / steps as f32);
            while cursor + 1 < cum_len.len() && cum_len[cursor + 1] < target {
                cursor += 1;
            }
            if cursor + 1 >= cum_len.len() {
                out.push(last_pt);
            } else {
                let denom = (cum_len[cursor + 1] - cum_len[cursor]).max(1e-8);
                let f = (target - cum_len[cursor]) / denom;
                let mut pt = dense[cursor].lerp(dense[cursor + 1], f);
                if self.bend_rad.abs() > 1e-5 {
                    let frac = k as f32 / steps as f32;
                    let ang = self.bend_rad * frac * frac;
                    let (sa, ca) = ang.sin_cos();
                    let rel = pt - base;
                    pt = base + Vec3::new(rel.x, rel.y * ca - rel.z * sa, rel.y * sa + rel.z * ca);
                }
                out.push(pt);
            }
        }
        out
    }

    /// Simplifies the stroke's control polyline via Ramer-Douglas-Peucker (`tolerance` meters).
    #[must_use]
    pub fn simplify(&self, tolerance: f32) -> Self {
        let mut clone = self.clone();
        clone.control_points = simplify_polyline_rdp(&self.control_points, tolerance.max(1e-4));
        clone
    }

    /// Applies progressive gravity/wind bend (`bend_rad`) to the stroke.
    #[must_use]
    pub fn bend(&self, delta_bend_rad: f32) -> Self {
        let mut clone = self.clone();
        clone.bend_rad += delta_bend_rad;
        clone
    }

    /// Generates `whorl_count` azimuthally rotated whorl clones around the parent Y axis.
    #[must_use]
    pub fn whorl(&self, count: u8) -> Vec<Self> {
        let n = usize::from(count.max(1));
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let ang = TAU * (k as f32 / n as f32);
            let (sa, ca) = ang.sin_cos();
            let mut copy = self.clone();
            copy.id = self.id.wrapping_mul(100).wrapping_add(k as u32);
            copy.whorl_count = count;
            for p in &mut copy.control_points {
                let nx = p.x * ca - p.z * sa;
                let nz = p.x * sa + p.z * ca;
                p.x = nx;
                p.z = nz;
            }
            out.push(copy);
        }
        out
    }
}

/// Ramer-Douglas-Peucker polyline simplification.
#[must_use]
pub fn simplify_polyline_rdp(pts: &[Vec3], tolerance: f32) -> Vec<Vec3> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let ab = b - a;
    let ab_len_sq = ab.length_squared();

    let mut max_d_sq = 0.0f32;
    let mut split_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d_sq = if ab_len_sq > 1e-10 {
            let t = ((p - a).dot(ab) / ab_len_sq).clamp(0.0, 1.0);
            p.distance_squared(a + ab * t)
        } else {
            p.distance_squared(a)
        };
        if d_sq > max_d_sq {
            max_d_sq = d_sq;
            split_idx = i;
        }
    }

    if max_d_sq > tolerance * tolerance {
        let mut left = simplify_polyline_rdp(&pts[..=split_idx], tolerance);
        let right = simplify_polyline_rdp(&pts[split_idx..], tolerance);
        left.pop();
        left.extend_from_slice(&right);
        left
    } else {
        vec![a, b]
    }
}

// ============================================================================
// 2. Site-Driven Multi-Year GrowthSiteSim (1..=500 Years)
// ============================================================================

/// Soil texture controlling water-holding capacity, drainage, and nutrient availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SoilKind {
    Loam,
    Sand,
    Clay,
    Peat,
    Rocky,
}

impl SoilKind {
    #[must_use]
    pub const fn traits(self) -> (f32, f32, f32) {
        // (capacity, drainage, nutrients)
        match self {
            Self::Loam => (0.85, 0.70, 0.92),
            Self::Sand => (0.42, 0.96, 0.45),
            Self::Clay => (0.94, 0.30, 0.80),
            Self::Peat => (0.92, 0.42, 0.62),
            Self::Rocky => (0.34, 0.92, 0.38),
        }
    }
}

/// Microtopographic terrain exposure affecting rainfall capture and wind stress.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerrainExposure {
    Level,
    Slope,
    Ridge,
    Valley,
}

impl TerrainExposure {
    #[must_use]
    pub const fn traits(self) -> (f32, f32, f32) {
        // (rainfall_capture, wind_exposure, shelter)
        match self {
            Self::Level => (1.00, 0.65, 0.60),
            Self::Slope => (0.82, 0.85, 0.45),
            Self::Ridge => (0.64, 1.25, 0.18),
            Self::Valley => (1.28, 0.35, 0.88),
        }
    }
}

/// Site environment configuration for [`GrowthSiteSim`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrowthSiteConfig {
    pub soil: SoilKind,
    pub exposure: TerrainExposure,
    /// Annual moisture / precipitation index (`0.0..=80.0`).
    pub water_0_80: f32,
    /// Site solar irradiance (`0.0..=100.0`).
    pub sunlight_0_100: f32,
    /// Solar azimuth in degrees (`0.0..=360.0`).
    pub sun_angle_deg: f32,
    /// Soil mineral fertility (`0.0..=100.0`).
    pub fertility_0_100: f32,
    /// Wind severity (`0.0..=100.0`).
    pub wind_0_100: f32,
}

impl Default for GrowthSiteConfig {
    fn default() -> Self {
        Self {
            soil: SoilKind::Loam,
            exposure: TerrainExposure::Level,
            water_0_80: 45.0,
            sunlight_0_100: 78.0,
            sun_angle_deg: 180.0,
            fertility_0_100: 72.0,
            wind_0_100: 22.0,
        }
    }
}

/// Physiological developmental stage from [`GrowthSiteSim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GrowthState {
    Sapling,
    Young,
    Mature,
    Veteran,
    Dormant,
}

/// Single annual curve sample for UI SVG plots (`height`, `vigour`, `diameter`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrowthCurvePoint {
    pub year: u16,
    pub height_m: f32,
    pub vigour: f32,
    pub diameter_m: f32,
    pub stage: GrowthState,
}

/// Full multi-year site simulation output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrowthSimResult {
    pub final_stage: GrowthState,
    pub final_height_m: f32,
    pub final_radius_m: f32,
    pub final_vigour: f32,
    pub development_01: f32,
    pub dieback_01: f32,
    pub bark_development_01: f32,
    pub curve: Vec<GrowthCurvePoint>,
}

/// Site-driven annual tree physiological simulator (`1..=500` years).
#[derive(Clone, Copy, Debug, Default)]
pub struct GrowthSiteSim;

impl GrowthSiteSim {
    /// Simulates `age_years` (`1..=500`) across 4 annual seasons per year.
    #[must_use]
    pub fn simulate(
        base_height_m: f32,
        base_radius_m: f32,
        age_years: u16,
        growth_rate_mult: f32,
        config: &GrowthSiteConfig,
        seed: u64,
    ) -> GrowthSimResult {
        let years = age_years.clamp(1, 500);
        let h_ref = base_height_m.max(0.5);
        let r_ref = base_radius_m.max(0.03);
        let maturity_years = ((17.0 + 1.35 * h_ref) / growth_rate_mult.clamp(0.4, 2.5)).max(8.0);
        let (soil_cap, soil_drain, soil_nutrients) = config.soil.traits();
        let (land_capture, land_exposure, _land_shelter) = config.exposure.traits();

        let sun = (config.sunlight_0_100 / 100.0).clamp(0.05, 1.0);
        let fert = (config.fertility_0_100 / 100.0).clamp(0.05, 1.0);
        let wind_norm = (config.wind_0_100 / 100.0 * land_exposure).clamp(0.0, 1.2);
        let water_norm = (config.water_0_80 / 80.0).clamp(0.0, 1.0);

        let mut rng = Mulberry32((seed as u32) ^ 0x0039_4FD1);
        let mut moisture = (water_norm * soil_cap).clamp(0.1, 1.0);
        let mut roots = 0.25f32;
        let mut reserves = 0.50f32;
        let mut damage = 0.0f32;
        let mut leader = 0.02f32;
        let mut mass = 0.01f32;
        let mut curve = Vec::with_capacity(usize::from(years));

        let shade_exp = 0.65f32;
        let mut final_stage = GrowthState::Sapling;
        let mut final_vigour = 0.5f32;
        let mut final_h = 0.1f32;
        let mut final_r = 0.01f32;

        for yr in 1..=years {
            let mut annual_prod = 0.0f32;
            for season in 0..4u8 {
                let activity = match season {
                    0 => 0.85,
                    1 => 1.00,
                    2 => 0.55,
                    _ => 0.08,
                };
                let climate = rng.next_f32();
                let rain = water_norm * land_capture * (0.76 + 0.48 * climate);
                let cap = soil_cap * (0.34 + 0.66 * roots);
                let demand = 0.32 * activity + 0.14;
                moisture = (moisture + rain * 0.45 - demand * (0.4 + 0.6 * soil_drain)).clamp(0.0, 1.35);
                let shortage = ((0.22 - moisture) / 0.22).clamp(0.0, 1.0);
                let flood = ((moisture - cap * 1.1) / 0.45).clamp(0.0, 1.0) * (1.0 - soil_drain * 0.5);
                let prod = activity
                    * sun.powf(shade_exp)
                    * (0.25 + 0.75 * (fert * soil_nutrients).sqrt())
                    * (1.0 - shortage)
                    * (1.0 - 0.85 * flood)
                    * (1.0 - 0.18 * wind_norm).max(0.2);
                annual_prod += prod * 0.35;
                if flood > 0.35 || shortage > 0.75 {
                    damage = (damage + 0.04 * (flood + shortage)).clamp(0.0, 0.9);
                } else {
                    damage = (damage - 0.03).clamp(0.0, 0.9);
                }
                moisture = moisture.min(cap * 1.05);
            }

            reserves = (0.62 * reserves + 0.38 * annual_prod.clamp(0.0, 1.2)).clamp(0.02, 1.1);
            let vigour = ((0.33 * annual_prod + 0.67 * reserves) * (1.0 - 0.45 * damage)).clamp(0.0, 1.2);
            let step_rate = 1.0 / maturity_years;
            leader = (leader + step_rate * vigour * (1.0 - 0.45 * leader)).clamp(0.01, 1.6);
            mass = (mass + step_rate * 0.95 * vigour).clamp(0.01, 4.0);
            roots = (roots + step_rate * 1.1 * (0.5 + 0.5 * vigour) * (1.0 - roots)).clamp(0.1, 1.0);

            let height_m = h_ref * (0.035 + 1.065 * (1.0 - (-2.7 * leader).exp()));
            let mature = 1.0 - (-2.3 * mass).exp();
            let old = ((f32::from(yr) / maturity_years - 1.6) / 3.5).clamp(0.0, 1.0);
            let radius_m = r_ref * (0.024 + 1.12 * mature.powf(1.18) + 0.17 * (1.0 + mass).ln());

            let stage = if vigour < 0.01 {
                GrowthState::Dormant
            } else if mature < 0.28 {
                GrowthState::Sapling
            } else if mature < 0.76 {
                GrowthState::Young
            } else if old < 0.35 {
                GrowthState::Mature
            } else {
                GrowthState::Veteran
            };

            curve.push(GrowthCurvePoint {
                year: yr,
                height_m,
                vigour,
                diameter_m: radius_m * 2.0,
                stage,
            });
            final_stage = stage;
            final_vigour = vigour;
            final_h = height_m;
            final_r = radius_m;
        }

        let development_01 = (final_h / h_ref).clamp(0.05, 1.15);
        let dieback_01 = (damage * 0.7 + if final_stage == GrowthState::Veteran { 0.18 } else { 0.0 }).clamp(0.0, 0.85);
        let bark_development_01 = (f32::from(years) / (maturity_years * 1.4)).clamp(0.05, 1.0);

        GrowthSimResult {
            final_stage,
            final_height_m: final_h,
            final_radius_m: final_r,
            final_vigour,
            development_01,
            dieback_01,
            bark_development_01,
            curve,
        }
    }
}

// ============================================================================
// 3. Slanted Planar `saw_tree` & 19-Species End-Grain Synthesis
// ============================================================================

/// Configuration for non-destructive slanted planar tree sawing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SawCutConfig {
    pub cut_height_m: f32,
    /// Slant angle away from vertical (`0.0` = flat horizontal cut, `0.45` = slanted kerf).
    pub cut_angle_rad: f32,
    /// Azimuth direction of the cut slope in radians.
    pub cut_yaw_rad: f32,
    /// Whether lower boughs emerging below the cut plane survive.
    pub keep_lower_branches: bool,
    /// Years of epicormic coppice/pollard regrowth (`0.0` = fresh cut).
    pub regrowth_years: f32,
}

impl Default for SawCutConfig {
    fn default() -> Self {
        Self {
            cut_height_m: 1.4,
            cut_angle_rad: 0.25,
            cut_yaw_rad: 0.0,
            keep_lower_branches: true,
            regrowth_years: 0.0,
        }
    }
}

/// Grid span descriptor `(rows, cols, level)` for topological ring slicing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotanicalGridSpan {
    pub rows: u16,
    pub cols: u16,
    pub level: u16,
}

/// Metadata for a generated planar saw end-cap.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutEndCapInfo {
    pub limb_id: usize,
    pub centre: Vec3,
    pub normal: Vec3,
    pub radius: f32,
}

/// Epicormic coppice/pollard shoot emerging below a cut rim.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegrowthShoot {
    pub origin: Vec3,
    pub direction: Vec3,
    pub length_m: f32,
    pub radius_m: f32,
}

/// Output of [`saw_botanical_surface`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SawTreeResult {
    pub surface: BotanicalMeshSurface,
    pub end_caps: Vec<CutEndCapInfo>,
    pub regrowth_shoots: Vec<RegrowthShoot>,
    pub surviving_vertices: usize,
    pub surviving_triangles: usize,
}

/// Slices a [`BotanicalMeshSurface`] (from `BotanicalSkeleton` or `ArborMeshOutput::bark_mesh`)
/// cleanly along a slanted plane, compacts surviving geometry, seals cut faces with end caps,
/// and optionally spawns epicormic regrowth shoots.
#[must_use]
pub fn saw_botanical_surface(
    surface: &BotanicalMeshSurface,
    grids: &[BotanicalGridSpan],
    links: &[BranchSketchRigLink],
    config: &SawCutConfig,
    seed: u64,
) -> SawTreeResult {
    let (sy, cy) = config.cut_yaw_rad.sin_cos();
    let tilt = config.cut_angle_rad.tan().clamp(-1.5, 1.5);
    let plane_normal = Vec3::new(cy * tilt, 1.0, sy * tilt).normalize();
    let plane_origin = Vec3::new(0.0, config.cut_height_m, 0.0);
    let signed_dist = |p: [f32; 3]| -> f32 {
        (Vec3::from_array(p) - plane_origin).dot(plane_normal)
    };

    // Fast fallback if caller didn't supply structured grid spans: planar clip + cap
    if grids.is_empty() || links.len() != grids.len() {
        return clip_unstructured_surface(surface, plane_origin, plane_normal, config, seed);
    }

    let count = grids.len();
    let mut first = Vec::with_capacity(count + 1);
    first.push(0usize);
    for g in grids {
        let v = (usize::from(g.rows) + 1) * (usize::from(g.cols) + 1);
        first.push(first.last().copied().unwrap_or(0) + v);
    }
    if first[count] > surface.positions.len() {
        return clip_unstructured_surface(surface, plane_origin, plane_normal, config, seed);
    }

    let mut out_pos = surface.positions.clone();
    let mut out_nor = surface.normals.clone();
    let out_uv = &surface.uvs;
    let out_col = &surface.colors;
    let out_wind = &surface.wind_attribs;

    let ring_centre = |pos: &[[f32; 3]], id: usize, row: usize| -> Vec3 {
        let cols = usize::from(grids[id].cols);
        let start = first[id] + row * (cols + 1);
        let mut acc = Vec3::ZERO;
        for s in 0..cols {
            acc += Vec3::from_array(pos[start + s]);
        }
        acc / (cols.max(1) as f32)
    };
    let ring_girth = |pos: &[[f32; 3]], id: usize, row: usize, c: Vec3| -> f32 {
        let cols = usize::from(grids[id].cols);
        let start = first[id] + row * (cols + 1);
        let mut sum = 0.0f32;
        for s in 0..cols {
            sum += Vec3::from_array(pos[start + s]).distance(c);
        }
        sum / (cols.max(1) as f32)
    };

    let mut last_row = vec![-1i32; count];
    let mut cuts: Vec<Option<(Vec3, f32, f32)>> = vec![None; count];

    for id in 0..count {
        let host = links[id].host;
        if id > 0 {
            if host < 0 || (host as usize) >= id {
                if !config.keep_lower_branches {
                    continue;
                }
            } else {
                let h = host as usize;
                if last_row[h] < 0 {
                    continue;
                }
                if !config.keep_lower_branches {
                    continue;
                }
                if let Some((_, _, high_row)) = cuts[h] {
                    let parent_rows = f32::from(grids[h].rows);
                    let extra = f32::from(links[id].collar_extra);
                    let host_row = extra + links[id].host_t * (parent_rows - extra);
                    if host_row > high_row {
                        continue;
                    }
                }
            }
        }

        let rows = usize::from(grids[id].rows);
        let stride = usize::from(grids[id].cols) + 1;
        let start = first[id];
        last_row[id] = rows as i32;

        // Find first ring whose center crosses the slanted plane
        let mut cross_row = None;
        for r in 1..=rows {
            let c = ring_centre(&out_pos, id, r);
            if signed_dist(c.to_array()) > 0.0 {
                cross_row = Some(r);
                break;
            }
        }

        if let Some(row) = cross_row {
            let mut ends = vec![0.0f32; stride];
            for (s, end_slot) in ends.iter_mut().enumerate() {
                let s_r = signed_dist(out_pos[start + row * stride + s]);
                let step: isize = if s_r > 0.0 { -1 } else { 1 };
                let mut r = row as isize;
                let mut f = s_r;
                let mut g = f;
                while r + step >= 0 && r + step <= rows as isize {
                    g = signed_dist(out_pos[start + (r + step) as usize * stride + s]);
                    if (g > 0.0) != (step < 0) {
                        break;
                    }
                    f = g;
                    r += step;
                }
                let met = (g > 0.0) == (step > 0);
                *end_slot = if met {
                    (r as f32) + (step as f32 * f) / (f - g)
                } else {
                    r as f32
                };
            }
            let low = ends.iter().copied().fold(f32::INFINITY, f32::min);
            let high = ends.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let base = (low.floor() as isize - ((high - low) * 0.5).ceil() as isize)
                .clamp(0, rows as isize - 1) as usize;
            let top = (base + 1).max(high.ceil() as usize).min(rows);
            let span_rows = top - base;

            let old_pos = out_pos[start + base * stride..start + (top + 1) * stride].to_vec();
            let old_nor = out_nor[start + base * stride..start + (top + 1) * stride].to_vec();
            for r in 1..=span_rows {
                for (s, &end_val) in ends.iter().enumerate() {
                    let f = (r as f32 * (end_val - base as f32)) / span_rows as f32;
                    let k = (f.floor() as usize).min(span_rows - 1);
                    let frac_k = f - k as f32;
                    let a = k * stride + s;
                    let b = a + stride;
                    let dst = start + (base + r) * stride + s;
                    for c in 0..3 {
                        out_pos[dst][c] = old_pos[a][c] + (old_pos[b][c] - old_pos[a][c]) * frac_k;
                        out_nor[dst][c] = old_nor[a][c] + (old_nor[b][c] - old_nor[a][c]) * frac_k;
                    }
                }
            }
            // Project top ring onto slanted plane
            for s in 0..stride {
                let dst = start + top * stride + s;
                let ab = signed_dist(out_pos[dst]);
                out_pos[dst][0] -= plane_normal.x * ab;
                out_pos[dst][1] -= plane_normal.y * ab;
                out_pos[dst][2] -= plane_normal.z * ab;
            }
            let c_top = ring_centre(&out_pos, id, top);
            let rad_top = ring_girth(&out_pos, id, top, c_top);
            last_row[id] = top as i32;
            cuts[id] = Some((c_top, rad_top, high));
        }
    }

    // Compact surviving vertices & triangles
    let size = first[count];
    let mut place = vec![-1i32; size];
    let mut new_pos = Vec::new();
    let mut new_nor = Vec::new();
    let mut new_uv = Vec::new();
    let mut new_col = Vec::new();
    let mut new_wind = Vec::new();

    for id in 0..count {
        if last_row[id] < 0 {
            continue;
        }
        let end = first[id] + (last_row[id] as usize + 1) * (usize::from(grids[id].cols) + 1);
        for i in first[id]..end {
            place[i] = new_pos.len() as i32;
            new_pos.push(out_pos[i]);
            new_nor.push(out_nor[i]);
            new_uv.push(out_uv[i]);
            new_col.push(out_col[i]);
            if i < out_wind.len() {
                new_wind.push(out_wind[i]);
            }
        }
    }

    let mut new_idx = Vec::new();
    for tri in surface.indices.chunks_exact(3) {
        let a = place.get(tri[0] as usize).copied().unwrap_or(-1);
        let b = place.get(tri[1] as usize).copied().unwrap_or(-1);
        let c = place.get(tri[2] as usize).copied().unwrap_or(-1);
        if a >= 0 && b >= 0 && c >= 0 {
            new_idx.push(a as u32);
            new_idx.push(b as u32);
            new_idx.push(c as u32);
        }
    }

    // Generate planar cut end-caps + epicormic regrowth shoots
    let mut end_caps = Vec::new();
    let mut regrowth_shoots = Vec::new();
    let mut rng = Mulberry32((seed as u32) ^ 0x5A17_C070);

    for id in 0..count {
        if last_row[id] < 0 {
            continue;
        }
        let Some((centre, radius, _)) = cuts[id] else {
            continue;
        };
        let top_row = last_row[id] as usize;
        let cols = usize::from(grids[id].cols);
        let stride = cols + 1;
        let ring_start = first[id] + top_row * stride;

        let cap_center_idx = new_pos.len() as u32;
        new_pos.push(centre.to_array());
        new_nor.push(plane_normal.to_array());
        new_uv.push([0.5, 0.5]);
        new_col.push([0.82, 0.70, 0.50, 1.0]);
        if !new_wind.is_empty() {
            new_wind.push(TreeWindVertexAttrib::default());
        }

        let rim_base = new_pos.len() as u32;
        let ref_ax = if plane_normal.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let u_ax = plane_normal.cross(ref_ax).normalize();
        let v_ax = plane_normal.cross(u_ax).normalize();
        for s in 0..=cols {
            let src_idx = ring_start + s;
            let p = Vec3::from_array(out_pos[src_idx]);
            let rel = p - centre;
            let u = 0.5 + (rel.dot(u_ax) / (radius * 2.1).max(1e-4));
            let v = 0.5 + (rel.dot(v_ax) / (radius * 2.1).max(1e-4));
            new_pos.push(p.to_array());
            new_nor.push(plane_normal.to_array());
            new_uv.push([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]);
            new_col.push([0.85, 0.73, 0.52, 1.0]);
            if !new_wind.is_empty() {
                new_wind.push(out_wind.get(src_idx).copied().unwrap_or_default());
            }
        }
        for s in 0..cols as u32 {
            new_idx.extend_from_slice(&[cap_center_idx, rim_base + s, rim_base + s + 1]);
        }
        end_caps.push(CutEndCapInfo {
            limb_id: id,
            centre,
            normal: plane_normal,
            radius,
        });

        if config.regrowth_years > 0.05 && radius > 0.04 {
            let n_shoots = (3 + (config.regrowth_years as usize).min(6)).min(8);
            let shoot_len = (0.35 + 0.25 * config.regrowth_years).min(2.8);
            for k in 0..n_shoots {
                let ang = TAU * (k as f32 / n_shoots as f32) + rng.next_f32() * 0.4;
                let radial = u_ax * ang.cos() + v_ax * ang.sin();
                let origin = centre + radial * (radius * 0.92) - plane_normal * 0.08;
                let dir = (radial * 0.45 + Vec3::Y * 0.85).normalize();
                regrowth_shoots.push(RegrowthShoot {
                    origin,
                    direction: dir,
                    length_m: shoot_len * (0.7 + 0.5 * rng.next_f32()),
                    radius_m: (radius * 0.14).clamp(0.01, 0.045),
                });
            }
        }
    }

    let surviving_vertices = new_pos.len();
    let surviving_triangles = new_idx.len() / 3;
    SawTreeResult {
        surface: BotanicalMeshSurface {
            positions: new_pos,
            normals: new_nor,
            uvs: new_uv,
            colors: new_col,
            wind_attribs: new_wind,
            indices: new_idx,
            is_open_surface: surface.is_open_surface,
        },
        end_caps,
        regrowth_shoots,
        surviving_vertices,
        surviving_triangles,
    }
}

fn clip_unstructured_surface(
    surface: &BotanicalMeshSurface,
    plane_origin: Vec3,
    plane_normal: Vec3,
    config: &SawCutConfig,
    seed: u64,
) -> SawTreeResult {
    let mut new_pos = Vec::new();
    let mut new_nor = Vec::new();
    let mut new_uv = Vec::new();
    let mut new_col = Vec::new();
    let mut new_wind = Vec::new();
    let mut new_idx = Vec::new();
    let mut remap = vec![u32::MAX; surface.positions.len()];
    let mut rim_pts = Vec::new();

    let copy_vert = |src: usize,
                     pos_over: Option<[f32; 3]>,
                     new_pos: &mut Vec<[f32; 3]>,
                     new_nor: &mut Vec<[f32; 3]>,
                     new_uv: &mut Vec<[f32; 2]>,
                     new_col: &mut Vec<[f32; 4]>,
                     new_wind: &mut Vec<TreeWindVertexAttrib>|
     -> u32 {
        let idx = new_pos.len() as u32;
        new_pos.push(pos_over.unwrap_or(surface.positions[src]));
        new_nor.push(surface.normals.get(src).copied().unwrap_or([0.0, 1.0, 0.0]));
        new_uv.push(surface.uvs.get(src).copied().unwrap_or([0.0, 0.0]));
        new_col.push(surface.colors.get(src).copied().unwrap_or([0.5, 0.4, 0.3, 1.0]));
        if !surface.wind_attribs.is_empty() {
            new_wind.push(surface.wind_attribs.get(src).copied().unwrap_or_default());
        }
        idx
    };

    for tri in surface.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let d0 = (Vec3::from_array(surface.positions[i0]) - plane_origin).dot(plane_normal);
        let d1 = (Vec3::from_array(surface.positions[i1]) - plane_origin).dot(plane_normal);
        let d2 = (Vec3::from_array(surface.positions[i2]) - plane_origin).dot(plane_normal);
        if d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0 {
            let mut out_tri = [0u32; 3];
            for (slot, &vi) in out_tri.iter_mut().zip(&[i0, i1, i2]) {
                if remap[vi] == u32::MAX {
                    remap[vi] = copy_vert(
                        vi,
                        None,
                        &mut new_pos,
                        &mut new_nor,
                        &mut new_uv,
                        &mut new_col,
                        &mut new_wind,
                    );
                }
                *slot = remap[vi];
            }
            new_idx.extend_from_slice(&out_tri);
        } else if d0 <= 0.0 || d1 <= 0.0 || d2 <= 0.0 {
            // Collect intersection rim points for cap synthesis
            let pairs = [(i0, d0, i1, d1), (i1, d1, i2, d2), (i2, d2, i0, d0)];
            for (ia, da, ib, db) in pairs {
                if (da <= 0.0) != (db <= 0.0) {
                    let t = da / (da - db);
                    let pa = Vec3::from_array(surface.positions[ia]);
                    let pb = Vec3::from_array(surface.positions[ib]);
                    rim_pts.push(pa.lerp(pb, t.clamp(0.0, 1.0)));
                }
            }
        }
    }

    let mut end_caps = Vec::new();
    let mut regrowth_shoots = Vec::new();
    if !rim_pts.is_empty() {
        let mut centre = Vec3::ZERO;
        for &p in &rim_pts {
            centre += p;
        }
        centre /= rim_pts.len() as f32;
        let radius = rim_pts
            .iter()
            .map(|&p| p.distance(centre))
            .fold(0.0f32, f32::max)
            .max(0.02);

        let ref_ax = if plane_normal.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let u_ax = plane_normal.cross(ref_ax).normalize();
        let v_ax = plane_normal.cross(u_ax).normalize();
        let cap_center = new_pos.len() as u32;
        new_pos.push(centre.to_array());
        new_nor.push(plane_normal.to_array());
        new_uv.push([0.5, 0.5]);
        new_col.push([0.82, 0.70, 0.50, 1.0]);
        if !surface.wind_attribs.is_empty() {
            new_wind.push(TreeWindVertexAttrib::default());
        }
        let segs = 16u32;
        let rim_base = new_pos.len() as u32;
        for s in 0..=segs {
            let ang = TAU * (s as f32 / segs as f32);
            let radial = u_ax * ang.cos() + v_ax * ang.sin();
            new_pos.push((centre + radial * radius).to_array());
            new_nor.push(plane_normal.to_array());
            new_uv.push([0.5 + 0.48 * ang.cos(), 0.5 + 0.48 * ang.sin()]);
            new_col.push([0.85, 0.73, 0.52, 1.0]);
            if !surface.wind_attribs.is_empty() {
                new_wind.push(TreeWindVertexAttrib::default());
            }
        }
        for s in 0..segs {
            new_idx.extend_from_slice(&[cap_center, rim_base + s, rim_base + s + 1]);
        }
        end_caps.push(CutEndCapInfo {
            limb_id: 0,
            centre,
            normal: plane_normal,
            radius,
        });
        if config.regrowth_years > 0.05 {
            let mut rng = Mulberry32((seed as u32) ^ 0x5A17_C071);
            for k in 0..4 {
                let ang = TAU * (k as f32 / 4.0) + rng.next_f32() * 0.3;
                let radial = u_ax * ang.cos() + v_ax * ang.sin();
                regrowth_shoots.push(RegrowthShoot {
                    origin: centre + radial * (radius * 0.9) - plane_normal * 0.06,
                    direction: (radial * 0.45 + Vec3::Y * 0.85).normalize(),
                    length_m: (0.4 + 0.25 * config.regrowth_years).min(2.5),
                    radius_m: (radius * 0.14).clamp(0.01, 0.045),
                });
            }
        }
    }

    let surviving_vertices = new_pos.len();
    let surviving_triangles = new_idx.len() / 3;
    SawTreeResult {
        surface: BotanicalMeshSurface {
            positions: new_pos,
            normals: new_nor,
            uvs: new_uv,
            colors: new_col,
            wind_attribs: new_wind,
            indices: new_idx,
            is_open_surface: surface.is_open_surface,
        },
        end_caps,
        regrowth_shoots,
        surviving_vertices,
        surviving_triangles,
    }
}

/// All 19 botanical timber end-grain profiles from `cut-wood.js`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TimberSpecies {
    Oak = 0,
    Ash = 1,
    Pale = 2,
    Pine = 3,
    Spruce = 4,
    Larch = 5,
    Cedar = 6,
    Yew = 7,
    Walnut = 8,
    Fruit = 9,
    Locust = 10,
    Gum = 11,
    Tropical = 12,
    Ebony = 13,
    Thorn = 14,
    Olive = 15,
    Soft = 16,
    Plain = 17,
    Palm = 18,
}

impl TimberSpecies {
    pub const ALL: [Self; 19] = [
        Self::Oak,
        Self::Ash,
        Self::Pale,
        Self::Pine,
        Self::Spruce,
        Self::Larch,
        Self::Cedar,
        Self::Yew,
        Self::Walnut,
        Self::Fruit,
        Self::Locust,
        Self::Gum,
        Self::Tropical,
        Self::Ebony,
        Self::Thorn,
        Self::Olive,
        Self::Soft,
        Self::Plain,
        Self::Palm,
    ];

    #[must_use]
    pub const fn profile(self) -> &'static TimberProfile {
        &TIMBER_PROFILES[self as usize]
    }
}

/// Timber end-grain parameters (heartwood/sapwood colors, latewood, vessels, rays, palm strands).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimberProfile {
    pub name: &'static str,
    pub heart_rgb: [f32; 3],
    pub sap_rgb: [f32; 3],
    pub heart_share: f32,
    pub latewood: f32,
    pub pores: f32,
    pub rays: f32,
    pub strands: bool,
}

pub const TIMBER_PROFILES: [TimberProfile; 19] = [
    TimberProfile { name: "oak",      heart_rgb: [180.0, 139.0, 94.0],  sap_rgb: [223.0, 203.0, 166.0], heart_share: 0.76, latewood: 0.50, pores: 0.85, rays: 0.80, strands: false },
    TimberProfile { name: "ash",      heart_rgb: [207.0, 174.0, 127.0], sap_rgb: [232.0, 215.0, 178.0], heart_share: 0.40, latewood: 0.55, pores: 0.80, rays: 0.20, strands: false },
    TimberProfile { name: "pale",     heart_rgb: [216.0, 187.0, 143.0], sap_rgb: [235.0, 220.0, 188.0], heart_share: 0.42, latewood: 0.42, pores: 0.00, rays: 0.34, strands: false },
    TimberProfile { name: "pine",     heart_rgb: [210.0, 160.0, 106.0], sap_rgb: [236.0, 215.0, 168.0], heart_share: 0.52, latewood: 1.00, pores: 0.00, rays: 0.12, strands: false },
    TimberProfile { name: "spruce",   heart_rgb: [226.0, 197.0, 148.0], sap_rgb: [238.0, 220.0, 180.0], heart_share: 0.45, latewood: 0.86, pores: 0.00, rays: 0.12, strands: false },
    TimberProfile { name: "larch",    heart_rgb: [192.0, 130.0, 83.0],  sap_rgb: [233.0, 211.0, 165.0], heart_share: 0.76, latewood: 1.00, pores: 0.00, rays: 0.12, strands: false },
    TimberProfile { name: "cedar",    heart_rgb: [171.0, 102.0, 67.0],  sap_rgb: [236.0, 217.0, 177.0], heart_share: 0.82, latewood: 0.72, pores: 0.00, rays: 0.12, strands: false },
    TimberProfile { name: "yew",      heart_rgb: [189.0, 116.0, 64.0],  sap_rgb: [239.0, 225.0, 187.0], heart_share: 0.84, latewood: 0.70, pores: 0.00, rays: 0.10, strands: false },
    TimberProfile { name: "walnut",   heart_rgb: [111.0, 79.0, 58.0],   sap_rgb: [216.0, 196.0, 160.0], heart_share: 0.78, latewood: 0.45, pores: 0.40, rays: 0.12, strands: false },
    TimberProfile { name: "fruit",    heart_rgb: [178.0, 118.0, 80.0],  sap_rgb: [231.0, 207.0, 170.0], heart_share: 0.72, latewood: 0.42, pores: 0.00, rays: 0.32, strands: false },
    TimberProfile { name: "locust",   heart_rgb: [171.0, 141.0, 69.0],  sap_rgb: [230.0, 219.0, 171.0], heart_share: 0.86, latewood: 0.55, pores: 0.80, rays: 0.20, strands: false },
    TimberProfile { name: "gum",      heart_rgb: [164.0, 90.0, 63.0],   sap_rgb: [223.0, 199.0, 165.0], heart_share: 0.84, latewood: 0.34, pores: 0.25, rays: 0.16, strands: false },
    TimberProfile { name: "tropical", heart_rgb: [165.0, 114.0, 75.0],  sap_rgb: [223.0, 203.0, 164.0], heart_share: 0.80, latewood: 0.30, pores: 0.35, rays: 0.16, strands: false },
    TimberProfile { name: "ebony",    heart_rgb: [70.0, 52.0, 44.0],    sap_rgb: [220.0, 200.0, 156.0], heart_share: 0.62, latewood: 0.30, pores: 0.10, rays: 0.10, strands: false },
    TimberProfile { name: "thorn",    heart_rgb: [142.0, 90.0, 57.0],   sap_rgb: [228.0, 208.0, 154.0], heart_share: 0.74, latewood: 0.32, pores: 0.40, rays: 0.20, strands: false },
    TimberProfile { name: "olive",    heart_rgb: [169.0, 132.0, 79.0],  sap_rgb: [230.0, 214.0, 169.0], heart_share: 0.70, latewood: 0.60, pores: 0.00, rays: 0.10, strands: false },
    TimberProfile { name: "soft",     heart_rgb: [205.0, 184.0, 145.0], sap_rgb: [224.0, 210.0, 180.0], heart_share: 0.40, latewood: 0.30, pores: 0.45, rays: 0.45, strands: false },
    TimberProfile { name: "plain",    heart_rgb: [191.0, 152.0, 105.0], sap_rgb: [227.0, 207.0, 169.0], heart_share: 0.62, latewood: 0.45, pores: 0.20, rays: 0.25, strands: false },
    TimberProfile { name: "palm",     heart_rgb: [204.0, 174.0, 128.0], sap_rgb: [167.0, 124.0, 77.0],  heart_share: 0.70, latewood: 0.00, pores: 0.00, rays: 0.00, strands: true  },
];

/// Synthesized PBR end-grain tile (`RGBA8` albedo, tangent-space normal, `ORM` + height).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndGrainTile {
    pub size: u32,
    pub rgba: Vec<u8>,
    pub normal_rgba: Vec<u8>,
    pub orm_rgba: Vec<u8>,
}

/// Synthesizes procedural annual rings, heartwood/sapwood, drying splits, pores/rays,
/// and normal/ORM maps for `species` (`<= 0.5 ms` at `128x128` in release).
#[must_use]
pub fn synthesize_timber_end_grain(
    species: TimberSpecies,
    size: u32,
    trunk: bool,
    seed: u32,
) -> EndGrainTile {
    let s = size.max(16) as usize;
    let timber = species.profile();
    let noise = PeriodicNoise256::new(seed.wrapping_add(419));
    let mut rand = Mulberry32(seed);
    let centre = s as f32 * 0.5;
    let radius = s as f32 * 0.47;
    let pa = rand.next_f32() * TAU;
    let pd = (if trunk { 0.1 } else { 0.15 }) * (0.3 + 0.7 * rand.next_f32());
    let pith = [pd * pa.cos(), pd * pa.sin()];
    let inside = 1.0 - pith[0] * pith[0] - pith[1] * pith[1];

    let years = if trunk { 48 } else { 14 };
    let mut widths = Vec::with_capacity(years);
    let mut slow = rand.next_f32();
    let mut total = 0.0f32;
    for i in 0..years {
        slow += (rand.next_f32() - slow) * 0.38;
        let mut w = (1.3 - 0.68 * i as f32 / years as f32)
            * (0.42 + 1.05 * slow)
            * (0.72 + 0.56 * rand.next_f32());
        if rand.next_f32() < 0.08 {
            w *= 0.42;
        }
        widths.push(w);
        total += w;
    }

    const RING_N: usize = 2048;
    let mut late = [0.0f32; RING_N];
    let mut pore = [0.0f32; RING_N];
    let mut year_lut = [0u8; RING_N];
    let mut start = 0.0f32;
    for (i, &width_raw) in widths.iter().enumerate() {
        let w = width_raw / total.max(1e-5);
        let strength = 0.62 + 0.5 * rand.next_f32();
        let share = 0.4 + 0.25 * rand.next_f32();
        let from = (start * RING_N as f32).round() as usize;
        let to = if i == years - 1 {
            RING_N
        } else {
            ((start + w) * RING_N as f32).round() as usize
        }
        .min(RING_N);
        let denom = to.saturating_sub(from).max(1) as f32;
        for k in from..to {
            let f = (k - from) as f32 / denom;
            late[k] = strength * sat((f - share) / (1.0 - share)).powf(1.7);
            pore[k] = if f < 0.26 {
                strength * (PI * f / 0.26).sin()
            } else {
                0.0
            };
            year_lut[k] = i as u8;
        }
        start += w;
    }

    let mut gap = vec![0.0f32; s * s];
    if !timber.strands {
        let main_splits = 2usize;
        let small_splits = if trunk { 16usize } else { 6usize };
        let turn = rand.next_f32() * TAU;
        for i in 0..(main_splits + small_splits) {
            let inner = i < main_splits;
            let angle = turn
                + if inner {
                    (i as f32) * TAU / main_splits as f32
                } else {
                    rand.next_f32() * TAU
                };
            let from = if inner { 0.0 } else { 0.8 };
            let to = if inner { 0.55 } else { 0.985 };
            let width = radius * if inner { 0.005 } else { 0.003 };
            let steps = (((to - from) * radius * 1.4).round() as usize).max(4);
            let (sa, ca) = angle.sin_cos();
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let r = from + (to - from) * t;
                let x = centre + radius * (pith[0] * (1.0 - r) + r * ca);
                let y = centre + radius * (pith[1] * (1.0 - r) + r * sa);
                let reach = (width + 1.0).ceil() as isize;
                let y0 = (y.floor() as isize - reach).max(0) as usize;
                let y1 = (y.ceil() as isize + reach).min(s as isize - 1) as usize;
                let x0 = (x.floor() as isize - reach).max(0) as usize;
                let x1 = (x.ceil() as isize + reach).min(s as isize - 1) as usize;
                for v in y0..=y1 {
                    for u in x0..=x1 {
                        let dx = u as f32 + 0.5 - x;
                        let dy = v as f32 + 0.5 - y;
                        let depth = sat(width - (dx * sa - dy * ca).abs() + 0.5) * 0.7;
                        let id = v * s + u;
                        if depth > gap[id] {
                            gap[id] = depth;
                        }
                    }
                }
            }
        }
    }

    let mut rgba = vec![0u8; s * s * 4];
    let mut normal_rgba = vec![0u8; s * s * 4];
    let mut orm_rgba = vec![0u8; s * s * 4];
    let mut height_buf = vec![0.5f32; s * s];

    let inv_size = 1.0 / s as f32;
    let inv_rad = 1.0 / radius;
    let inv_tau = 1.0 / TAU;
    let rim = 0.945f32;
    let inv_rim = 1.0 / rim;
    let share = timber.heart_share * if trunk { 1.0 } else { 0.86 };

    for v in 0..s {
        let y = (v as f32 + 0.5 - centre) * inv_rad;
        for u in 0..s {
            let x = (u as f32 + 0.5 - centre) * inv_rad;
            let r2 = x * x + y * y;
            let id = v * s + u;
            let i = id * 4;
            if r2 > 1.05 {
                rgba[i..i + 4].copy_from_slice(&[75, 60, 48, 255]);
                orm_rgba[i..i + 4].copy_from_slice(&[200, 240, 0, 90]);
                height_buf[id] = 0.35;
                continue;
            }
            let r = r2.sqrt();
            let fine = noise.sample(u as f32 * inv_size, v as f32 * inv_size, 233, 233) - 0.5;
            let coarse = noise.sample(u as f32 * inv_size, v as f32 * inv_size, 71, 71) - 0.5;
            let dx = x * inv_rim - pith[0];
            let dy = y * inv_rim - pith[1];
            let lean = dx * pith[0] + dy * pith[1];
            let away = (lean + (lean * lean + inside * (dx * dx + dy * dy)).sqrt()) / inside;
            let turn = fast_atan2(dy, dx) * inv_tau + 0.5;
            let wave = 0.022 * (noise.sample(turn, away * 0.5, 7, 5) - 0.5);
            let q = sat(away + wave * (away * 4.0).min(1.0));
            let k = ((q * RING_N as f32) as usize).min(RING_N - 1);
            let old = 1.0 - smoothstep(share - 0.035, share + 0.025, q);
            let tone = 1.0 + 0.07 * coarse + 0.075 * fine;
            let mut red = (timber.sap_rgb[0] + (timber.heart_rgb[0] - timber.sap_rgb[0]) * old) * tone;
            let mut green =
                (timber.sap_rgb[1] + (timber.heart_rgb[1] - timber.sap_rgb[1]) * old) * tone;
            let mut blue =
                (timber.sap_rgb[2] + (timber.heart_rgb[2] - timber.sap_rgb[2]) * old) * tone;

            let dark = if timber.strands {
                // Monocot palm vascular bundles: crisp scattered dark fibrovascular strands denser toward periphery
                let gx = (x * 16.0).floor();
                let gy = (y * 16.0).floor();
                let cell_seed = (gx as i32)
                    .wrapping_mul(73_856_093)
                    ^ (gy as i32).wrapping_mul(19_349_663)
                    ^ (seed as i32);
                let jx = ((cell_seed as u32 & 0xFF) as f32) / 255.0 - 0.5;
                let jy = (((cell_seed as u32 >> 8) & 0xFF) as f32) / 255.0 - 0.5;
                let fx = (x * 16.0 - (gx + 0.5 + jx * 0.48)).abs();
                let fy = (y * 16.0 - (gy + 0.5 + jy * 0.48)).abs();
                let d_bundle = (fx * fx + fy * fy).sqrt();
                let peripheral_density = 0.24 + 0.16 * smoothstep(0.35, 0.95, r);
                let dot = 1.0 - smoothstep(peripheral_density * 0.55, peripheral_density, d_bundle);
                0.78 * dot + 0.22 * smoothstep(0.55, 1.0, q)
            } else {
                let yr = f32::from(year_lut[k]);
                let streak = noise.sample(turn, (yr + 0.5) / 64.0, 19, 64);
                let l = late[k] * timber.latewood * (0.55 + 0.9 * streak);
                let p = pore[k] * timber.pores * (0.35 + 1.3 * sat(fine + 0.5));
                let ray = timber.rays
                    * (noise.sample(turn, 0.2 + 0.5 * q, 251, 4) - 0.46)
                    * (q * 3.0).min(1.0);
                0.5 * l + 0.36 * p - 0.17 * ray
            };
            red *= 1.0 - 0.62 * dark;
            green *= 1.0 - 0.80 * dark;
            blue *= 1.0 - 0.95 * dark;

            let split = gap[id];
            if split > 0.0 {
                let deep = 1.0 - 0.8 * split;
                red *= deep;
                green *= deep;
                blue *= deep;
            }
            if r > rim {
                let bark_mix = sat((r - rim) / 0.055);
                red += (85.0 - red) * bark_mix;
                green += (68.0 - green) * bark_mix;
                blue += (52.0 - blue) * bark_mix;
            }
            rgba[i] = red.clamp(0.0, 255.0) as u8;
            rgba[i + 1] = green.clamp(0.0, 255.0) as u8;
            rgba[i + 2] = blue.clamp(0.0, 255.0) as u8;
            rgba[i + 3] = 255;

            let h_val = (0.55 - 0.35 * split - 0.12 * dark + 0.06 * fine).clamp(0.0, 1.0);
            height_buf[id] = h_val;
            orm_rgba[i] = ((1.0 - 0.6 * split) * 255.0) as u8;
            orm_rgba[i + 1] = ((0.86 - 0.1 * dark) * 255.0) as u8;
            orm_rgba[i + 2] = 0;
            orm_rgba[i + 3] = (h_val * 255.0) as u8;
        }
    }

    // Finite-difference tangent normal map from synthesized end-grain relief
    for v in 0..s {
        let vm = v.saturating_sub(1);
        let vp = (v + 1).min(s - 1);
        for u in 0..s {
            let um = u.saturating_sub(1);
            let up = (u + 1).min(s - 1);
            let dx = (height_buf[v * s + up] - height_buf[v * s + um]) * 2.8;
            let dy = (height_buf[vp * s + u] - height_buf[vm * s + u]) * 2.8;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            let i = (v * s + u) * 4;
            normal_rgba[i] = ((n.x * 0.5 + 0.5) * 255.0).round() as u8;
            normal_rgba[i + 1] = ((n.y * 0.5 + 0.5) * 255.0).round() as u8;
            normal_rgba[i + 2] = ((n.z * 0.5 + 0.5) * 255.0).round() as u8;
            normal_rgba[i + 3] = 255;
        }
    }

    EndGrainTile {
        size: s as u32,
        rgba,
        normal_rgba,
        orm_rgba,
    }
}

// ============================================================================
// 4. Wood Pathology: Peeling Bark, Thorns, Dead Stubs, Condition Flags & Epiphytes
// ============================================================================

/// Bark peeling morphology styles (`peeling.js`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PeelStyle {
    Paper,
    Scroll,
    Shaggy,
    Ribbon,
    Stringybark,
    Fibrous,
}

/// Configuration for [`peel_bark`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeelBarkConfig {
    pub style: PeelStyle,
    pub amount: f32,
    pub lift: f32,
    pub curl_rad: f32,
}

impl Default for PeelBarkConfig {
    fn default() -> Self {
        Self {
            style: PeelStyle::Paper,
            amount: 0.45,
            lift: 0.04,
            curl_rad: 1.4,
        }
    }
}

/// Generates outward-curling bark peel strips anchored directly to sampled vertices of `bark_mesh`.
#[must_use]
pub fn peel_bark(
    bark_mesh: &BotanicalMeshSurface,
    config: &PeelBarkConfig,
    seed: u64,
) -> BotanicalMeshSurface {
    let mut out = BotanicalMeshSurface {
        is_open_surface: true,
        ..Default::default()
    };
    if bark_mesh.positions.is_empty() || config.amount <= 0.01 {
        return out;
    }

    let mut rng = Mulberry32((seed as u32) ^ 0x0001_3B5B);
    let strip_count = ((24.0 * config.amount.clamp(0.05, 1.5)).round() as usize).clamp(4, 64);
    let (strip_w, strip_h, rows, tint) = match config.style {
        PeelStyle::Paper => (0.09, 0.14, 5, [0.84, 0.78, 0.68, 1.0]),
        PeelStyle::Scroll => (0.06, 0.22, 6, [0.68, 0.46, 0.30, 1.0]),
        PeelStyle::Shaggy => (0.08, 0.42, 5, [0.44, 0.38, 0.32, 1.0]),
        PeelStyle::Ribbon => (0.05, 0.65, 7, [0.58, 0.48, 0.38, 1.0]),
        PeelStyle::Stringybark => (0.035, 0.50, 6, [0.42, 0.34, 0.26, 1.0]),
        PeelStyle::Fibrous => (0.045, 0.35, 5, [0.48, 0.40, 0.31, 1.0]),
    };

    let v_count = bark_mesh.positions.len();
    for _s in 0..strip_count {
        let vi = ((rng.next_f32() * v_count as f32) as usize).min(v_count - 1);
        let p0 = Vec3::from_array(bark_mesh.positions[vi]);
        let n0 = Vec3::from_array(bark_mesh.normals.get(vi).copied().unwrap_or([1.0, 0.0, 0.0]))
            .normalize_or(Vec3::X);
        let tangent = n0.cross(Vec3::Y).normalize_or(Vec3::Z);
        let along = if matches!(config.style, PeelStyle::Paper | PeelStyle::Scroll) {
            tangent
        } else {
            Vec3::NEG_Y
        };
        let side = along.cross(n0).normalize_or(Vec3::X);
        let base_idx = out.positions.len() as u32;
        let wind = bark_mesh.wind_attribs.get(vi).copied().unwrap_or_default();

        for r in 0..=rows {
            let t = r as f32 / rows as f32;
            let curl = config.curl_rad * t * t;
            let lift_d = config.lift * (0.4 + 0.6 * t) * t;
            let center = p0 + along * (strip_h * t) + n0 * lift_d + along * (-0.08 * curl.sin() * strip_h);
            let cur_n = (n0 * curl.cos() + along * curl.sin()).normalize_or(n0);
            let hw = strip_w * (1.0 - 0.35 * t) * 0.5;
            for side_sign in [-1.0f32, 1.0] {
                let pos = center + side * (hw * side_sign);
                out.positions.push(pos.to_array());
                out.normals.push(cur_n.to_array());
                out.uvs.push([(side_sign + 1.0) * 0.5, t]);
                out.colors.push(tint);
                out.wind_attribs.push(wind);
            }
        }
        for r in 0..rows as u32 {
            let a = base_idx + r * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            out.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }

    out
}

/// Configuration for conical trunk prickles / thorns (`growThorns`, `spikeTrunk`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThornConfig {
    pub count: usize,
    pub length_m: f32,
    pub base_radius_m: f32,
    pub upward_tilt: f32,
}

impl Default for ThornConfig {
    fn default() -> Self {
        Self {
            count: 96,
            length_m: 0.045,
            base_radius_m: 0.012,
            upward_tilt: 0.25,
        }
    }
}

/// Generates conical thorns anchored to surface vertices of `bark_mesh`.
#[must_use]
pub fn generate_trunk_thorns(
    bark_mesh: &BotanicalMeshSurface,
    config: &ThornConfig,
    seed: u64,
) -> BotanicalMeshSurface {
    let mut out = BotanicalMeshSurface {
        is_open_surface: false,
        ..Default::default()
    };
    if bark_mesh.positions.is_empty() || config.count == 0 {
        return out;
    }
    let mut rng = Mulberry32((seed as u32) ^ 0x0000_C487);
    let n_verts = bark_mesh.positions.len();
    let sides = 5usize;

    for _ in 0..config.count.min(2000) {
        let vi = ((rng.next_f32() * n_verts as f32) as usize).min(n_verts - 1);
        let p = Vec3::from_array(bark_mesh.positions[vi]);
        let n = Vec3::from_array(bark_mesh.normals.get(vi).copied().unwrap_or([1.0, 0.0, 0.0]))
            .normalize_or(Vec3::X);
        let dir = (n + Vec3::Y * config.upward_tilt).normalize_or(n);
        let u = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
        let v = dir.cross(u).normalize();
        let len = config.length_m * (0.7 + 0.6 * rng.next_f32());
        let r = config.base_radius_m * (0.75 + 0.5 * rng.next_f32());
        let wind = bark_mesh.wind_attribs.get(vi).copied().unwrap_or_default();

        let base_idx = out.positions.len() as u32;
        for s in 0..sides {
            let ang = TAU * (s as f32 / sides as f32);
            let radial = u * ang.cos() + v * ang.sin();
            out.positions.push((p + radial * r).to_array());
            out.normals.push((radial + dir * 0.4).normalize().to_array());
            out.uvs.push([s as f32 / sides as f32, 0.0]);
            out.colors.push([0.38, 0.30, 0.24, 1.0]);
            out.wind_attribs.push(wind);
        }
        let tip_idx = out.positions.len() as u32;
        out.positions.push((p + dir * len).to_array());
        out.normals.push(dir.to_array());
        out.uvs.push([0.5, 1.0]);
        out.colors.push([0.28, 0.22, 0.18, 1.0]);
        out.wind_attribs.push(wind);

        for s in 0..sides as u32 {
            let next = (s + 1) % sides as u32;
            out.indices.extend_from_slice(&[base_idx + s, base_idx + next, tip_idx]);
        }
    }
    out
}

/// Configuration for blunt dead lower trunk stubs (`dead-stub-settings.js`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeadStubConfig {
    pub amount: f32,
    pub low_frac: f32,
    pub high_frac: f32,
    pub length_m: f32,
    pub thickness: f32,
    pub taper: f32,
    pub variation: f32,
}

impl Default for DeadStubConfig {
    fn default() -> Self {
        Self {
            amount: 0.35,
            low_frac: 0.12,
            high_frac: 0.58,
            length_m: 0.42,
            thickness: 0.32,
            taper: 0.55,
            variation: 0.4,
        }
    }
}

/// Generates dead branch stubs along the trunk of `skeleton`.
#[must_use]
pub fn generate_dead_stubs(
    skeleton: &BranchSkeleton,
    config: &DeadStubConfig,
    seed: u64,
) -> BotanicalMeshSurface {
    let mut out = BotanicalMeshSurface {
        is_open_surface: false,
        ..Default::default()
    };
    let Some(trunk) = skeleton.branches.first() else {
        return out;
    };
    if trunk.nodes.len() < 2 || config.amount <= 0.01 {
        return out;
    }

    let mut rng = Mulberry32((seed as u32) ^ 0x0000_1EF7);
    let stub_count = ((2.0 + 30.0 * config.amount).round() as usize).clamp(1, 36);
    let sides = 6usize;

    for i in 0..stub_count {
        let f = i as f32 / stub_count.max(1) as f32;
        let t = config.low_frac + (config.high_frac - config.low_frac) * f;
        let n_idx = ((t * (trunk.nodes.len() - 1) as f32) as usize).min(trunk.nodes.len() - 1);
        let node = &trunk.nodes[n_idx];
        let origin = Vec3::from_array(node.pos);
        let az = f * 2.399_963_1 * 5.0 + rng.next_f32() * config.variation;
        let radial = Vec3::new(az.cos(), 0.0, az.sin());
        let dir = (radial + Vec3::new(0.0, -0.18 + 0.35 * rng.next_f32(), 0.0)).normalize();
        let len = config.length_m * (0.65 + 0.7 * rng.next_f32() * config.variation.max(0.2));
        let r0 = (node.radius * config.thickness).clamp(0.012, node.radius * 0.6);
        let r1 = (r0 * config.taper).max(0.006);

        let u_ax = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
        let v_ax = dir.cross(u_ax).normalize();
        let p0 = origin + radial * (node.radius * 0.85);
        let p1 = p0 + dir * len;

        let base_idx = out.positions.len() as u32;
        for (ring_i, (center, rad)) in [(p0, r0), (p1, r1)].into_iter().enumerate() {
            for s in 0..=sides {
                let ang = TAU * (s as f32 / sides as f32);
                let n = (u_ax * ang.cos() + v_ax * ang.sin()).normalize();
                out.positions.push((center + n * rad).to_array());
                out.normals.push(n.to_array());
                out.uvs.push([s as f32 / sides as f32, ring_i as f32]);
                out.colors.push([0.36, 0.33, 0.29, 1.0]);
                out.wind_attribs.push(TreeWindVertexAttrib::for_bark(
                    trunk.pivot_pos,
                    1,
                    0.9,
                    trunk.phase_offset,
                ));
            }
        }
        let stride = (sides + 1) as u32;
        for s in 0..sides as u32 {
            let a = base_idx + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            out.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    out
}

/// Bitflag status modifiers for tree health, weather, and silviculture (`Dead..Uprooted`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TreeConditionFlags(pub u8);

impl TreeConditionFlags {
    pub const DEAD: Self = Self(1 << 0);
    pub const CHARRED: Self = Self(1 << 1);
    pub const LIGHTNING: Self = Self(1 << 2);
    pub const STORM: Self = Self(1 << 3);
    pub const SNOW: Self = Self(1 << 4);
    pub const MOSS: Self = Self(1 << 5);
    pub const POLLARDED: Self = Self(1 << 6);
    pub const UPROOTED: Self = Self(1 << 7);

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Mounted epiphyte instance packed into the top `1/8` (`v in [0.875, 1.0]`) atlas strip.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpiphytePlacement {
    pub branch_index: usize,
    pub t: f32,
    pub position: Vec3,
    pub normal: Vec3,
    pub kind: u8,
    pub atlas_uv_min: [f32; 2],
    pub atlas_uv_max: [f32; 2],
}

/// Places up to `12` epiphytes (orchids, bromeliads, ferns, mistletoe, moss) on eligible
/// level-1 limbs (`0.17 <= t <= 0.79`) and assigns zero-draw-call top-strip atlas UVs.
#[must_use]
pub fn place_epiphytes(
    skeleton: &BranchSkeleton,
    max_count: usize,
    min_height_frac: f32,
    seed: u64,
) -> Vec<EpiphytePlacement> {
    let cap = max_count.min(12);
    if cap == 0 || skeleton.branches.is_empty() {
        return Vec::new();
    }
    let max_y = skeleton
        .branches
        .iter()
        .flat_map(|b| b.nodes.iter())
        .map(|n| n.pos[1])
        .fold(0.0f32, f32::max)
        .max(1.0);
    let min_y = max_y * min_height_frac.clamp(0.0, 0.8);
    let min_spacing = (0.055 * max_y).min(0.39).max(0.15);

    let mut rng = Mulberry32((seed as u32) ^ 0x0000_C2D1);
    let mut out = Vec::with_capacity(cap);
    for (bi, br) in skeleton.branches.iter().enumerate() {
        if out.len() >= cap {
            break;
        }
        if br.order.as_u8() != 1 || br.nodes.len() < 3 {
            continue;
        }
        let t = 0.17 + 0.62 * rng.next_f32();
        let ni = ((t * (br.nodes.len() - 1) as f32) as usize).min(br.nodes.len() - 1);
        let pos = Vec3::from_array(br.nodes[ni].pos);
        if pos.y < min_y {
            continue;
        }
        if out
            .iter()
            .any(|e: &EpiphytePlacement| e.position.distance(pos) < min_spacing)
        {
            continue;
        }
        let idx = out.len();
        let u0 = (idx as f32) / 12.0;
        let u1 = ((idx + 1) as f32) / 12.0;
        out.push(EpiphytePlacement {
            branch_index: bi,
            t,
            position: pos + Vec3::Y * br.nodes[ni].radius,
            normal: Vec3::Y,
            kind: (idx % 5) as u8,
            atlas_uv_min: [u0, 0.875],
            atlas_uv_max: [u1, 1.0],
        });
    }
    out
}

// ============================================================================
// 5. BVH RootSite + 12 Root Archetypes + RootNetwork + RootLod
// ============================================================================

/// All 12 botanical root system archetypes (`root-growth.js`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RootArchetype {
    Lateral,
    Heart,
    Plate,
    Spreading,
    Sinker,
    Buttress,
    Fibrous,
    Stilt,
    Breathing,
    Knees,
    Aerial,
    Shrub,
}

impl RootArchetype {
    pub const ALL: [Self; 12] = [
        Self::Lateral,
        Self::Heart,
        Self::Plate,
        Self::Spreading,
        Self::Sinker,
        Self::Buttress,
        Self::Fibrous,
        Self::Stilt,
        Self::Breathing,
        Self::Knees,
        Self::Aerial,
        Self::Shrub,
    ];

    /// `(first_order_axes, reach_m, basal_half_width, crest_height, fork_rate)`.
    #[must_use]
    pub const fn traits(self) -> (usize, f32, f32, f32, f32) {
        match self {
            Self::Lateral => (7, 4.2, 0.20, 0.16, 0.55),
            Self::Heart => (6, 3.2, 0.22, 0.14, 0.45),
            Self::Plate => (9, 5.2, 0.24, 0.18, 0.72),
            Self::Spreading => (8, 5.8, 0.20, 0.14, 0.65),
            Self::Sinker => (5, 2.8, 0.18, 0.12, 0.38),
            Self::Buttress => (7, 4.6, 0.34, 0.78, 0.50),
            Self::Fibrous => (12, 2.4, 0.08, 0.06, 0.85),
            Self::Stilt => (10, 3.0, 0.14, 1.35, 0.40),
            Self::Breathing => (14, 4.0, 0.09, 0.35, 0.30),
            Self::Knees => (8, 4.4, 0.16, 0.52, 0.42),
            Self::Aerial => (10, 3.6, 0.07, 1.80, 0.35),
            Self::Shrub => (6, 1.5, 0.07, 0.05, 0.60),
        }
    }
}

/// Precomputed triangle face for 2D/3D `RootSiteBvh` terrain + boulder probes.
#[derive(Clone, Copy, Debug)]
pub struct RootTriangle {
    pub x0: f32,
    pub x1: f32,
    pub z0: f32,
    pub z1: f32,
    pub y0: f32,
    pub y1: f32,
    pub vertical: bool,
    pub a: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub ux: f32,
    pub uz: f32,
    pub vx: f32,
    pub vz: f32,
}

impl RootTriangle {
    #[must_use]
    pub fn from_verts(a: Vec3, b: Vec3, c: Vec3) -> Self {
        let e1 = b - a;
        let e2 = c - a;
        let area = e1.x * e2.z - e2.x * e1.z;
        let vertical = area.abs() < 1e-12;
        let det = if vertical { 1.0 } else { area };
        Self {
            x0: a.x.min(b.x).min(c.x),
            x1: a.x.max(b.x).max(c.x),
            z0: a.z.min(b.z).min(c.z),
            z1: a.z.max(b.z).max(c.z),
            y0: a.y.min(b.y).min(c.y),
            y1: a.y.max(b.y).max(c.y),
            vertical,
            a,
            e1,
            e2,
            ux: e2.z / det,
            uz: -e2.x / det,
            vx: -e1.z / det,
            vz: e1.x / det,
        }
    }
}

#[derive(Debug)]
enum RootBvhNode {
    Leaf {
        x0: f32,
        x1: f32,
        z0: f32,
        z1: f32,
        y0: f32,
        y1: f32,
        faces: Vec<RootTriangle>,
    },
    Branch {
        x0: f32,
        x1: f32,
        z0: f32,
        z1: f32,
        y0: f32,
        y1: f32,
        a: Box<RootBvhNode>,
        b: Box<RootBvhNode>,
    },
}

impl RootBvhNode {
    fn bounds(&self) -> (f32, f32, f32, f32, f32, f32) {
        match self {
            Self::Leaf { x0, x1, z0, z1, y0, y1, .. }
            | Self::Branch { x0, x1, z0, z1, y0, y1, .. } => (*x0, *x1, *z0, *z1, *y0, *y1),
        }
    }

    fn split(mut faces: Vec<RootTriangle>) -> Box<Self> {
        let mut x0 = f32::INFINITY;
        let mut z0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut z1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for f in &faces {
            x0 = x0.min(f.x0);
            x1 = x1.max(f.x1);
            z0 = z0.min(f.z0);
            z1 = z1.max(f.z1);
            y0 = y0.min(f.y0);
            y1 = y1.max(f.y1);
        }
        if faces.len() <= 10 {
            return Box::new(Self::Leaf {
                x0,
                x1,
                z0,
                z1,
                y0,
                y1,
                faces,
            });
        }
        if x1 - x0 > z1 - z0 {
            faces.sort_by(|a, b| (a.x0 + a.x1).total_cmp(&(b.x0 + b.x1)));
        } else {
            faces.sort_by(|a, b| (a.z0 + a.z1).total_cmp(&(b.z0 + b.z1)));
        }
        let mid = faces.len() / 2;
        let right = faces.split_off(mid);
        let mut a = Self::split(faces);
        let mut b = Self::split(right);
        if a.bounds().5 < b.bounds().5 {
            std::mem::swap(&mut a, &mut b);
        }
        Box::new(Self::Branch {
            x0,
            x1,
            z0,
            z1,
            y0,
            y1,
            a,
            b,
        })
    }

    fn ceiling(&self, x: f32, z: f32, mut best: f32) -> f32 {
        match self {
            Self::Branch { x0, x1, z0, z1, y1, a, b, .. } => {
                if x < *x0 || x > *x1 || z < *z0 || z > *z1 || best >= *y1 {
                    return best;
                }
                best = a.ceiling(x, z, best);
                b.ceiling(x, z, best)
            }
            Self::Leaf { x0, x1, z0, z1, y1, faces, .. } => {
                if x < *x0 || x > *x1 || z < *z0 || z > *z1 || best >= *y1 {
                    return best;
                }
                for f in faces {
                    if f.vertical || best >= f.y1 || x < f.x0 || x > f.x1 || z < f.z0 || z > f.z1 {
                        continue;
                    }
                    let u = (x - f.a.x) * f.ux + (z - f.a.z) * f.uz;
                    let v = (x - f.a.x) * f.vx + (z - f.a.z) * f.vz;
                    if u >= -1e-6 && v >= -1e-6 && u + v <= 1.000_001 {
                        best = best.max(f.a.y + u * f.e1.y + v * f.e2.y);
                    }
                }
                best
            }
        }
    }

    fn closest(&self, p: Vec3, best_sq: &mut f32, out: &mut Option<Vec3>) {
        let (x0, x1, z0, z1, y0, y1) = self.bounds();
        let dx = (x0 - p.x).max(0.0).max(p.x - x1);
        let dy = (y0 - p.y).max(0.0).max(p.y - y1);
        let dz = (z0 - p.z).max(0.0).max(p.z - z1);
        if dx * dx + dy * dy + dz * dz >= *best_sq {
            return;
        }
        match self {
            Self::Branch { a, b, .. } => {
                a.closest(p, best_sq, out);
                b.closest(p, best_sq, out);
            }
            Self::Leaf { faces, .. } => {
                for f in faces {
                    let cand = closest_point_on_triangle(p, f.a, f.a + f.e1, f.a + f.e2);
                    let d = p.distance_squared(cand);
                    if d < *best_sq {
                        *best_sq = d;
                        *out = Some(cand);
                    }
                }
            }
        }
    }

    fn wall_probe(
        &self,
        orig: Vec3,
        dir: Vec3,
        lo_x: f32,
        hi_x: f32,
        lo_z: f32,
        hi_z: f32,
        best: &mut f32,
    ) {
        let (x0, x1, z0, z1, y0, y1) = self.bounds();
        if y0 > orig.y || y1 < orig.y || hi_x < x0 || lo_x > x1 || hi_z < z0 || lo_z > z1 {
            return;
        }
        match self {
            Self::Branch { a, b, .. } => {
                a.wall_probe(orig, dir, lo_x, hi_x, lo_z, hi_z, best);
                b.wall_probe(orig, dir, lo_x, hi_x, lo_z, hi_z, best);
            }
            Self::Leaf { faces, .. } => {
                for f in faces {
                    let h = dir.cross(f.e2);
                    let det = f.e1.dot(h);
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let inv = 1.0 / det;
                    let s = orig - f.a;
                    let u = inv * s.dot(h);
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let q = s.cross(f.e1);
                    let v = inv * dir.dot(q);
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let t = inv * f.e2.dot(q);
                    if t >= 0.0 && t < *best {
                        *best = t;
                    }
                }
            }
        }
    }
}

/// 2D/3D triangle BVH over an `11x11` heightfield patch + arbitrary boulder/prop triangles.
#[derive(Debug)]
pub struct RootSiteBvh {
    pub reach_m: f32,
    pub heights_11x11: [f32; 121],
    pub slope_gx: f32,
    pub slope_gz: f32,
    pub seat_y: f32,
    bvh: Option<Box<RootBvhNode>>,
}

impl RootSiteBvh {
    /// Builds a `RootSiteBvh` from terrain slope, `11x11` patch heights, and prop triangles.
    #[must_use]
    pub fn build(
        reach_m: f32,
        heights_11x11: [f32; 121],
        slope_gx: f32,
        slope_gz: f32,
        prop_triangles: Vec<RootTriangle>,
    ) -> Self {
        let bvh = if prop_triangles.is_empty() {
            None
        } else {
            Some(RootBvhNode::split(prop_triangles))
        };
        let seat_y = bvh
            .as_ref()
            .map_or(heights_11x11[60], |n| n.ceiling(0.0, 0.0, heights_11x11[60]));
        Self {
            reach_m: reach_m.max(0.5),
            heights_11x11,
            slope_gx,
            slope_gz,
            seat_y,
            bvh,
        }
    }

    #[must_use]
    pub fn ground(&self, x: f32, z: f32) -> f32 {
        let coord = |v: f32| (5.0 + v * 5.0 / self.reach_m).clamp(0.0, 10.0);
        let u = coord(x);
        let v = coord(z);
        let i = (u.floor() as usize).min(9);
        let j = (v.floor() as usize).min(9);
        let k = j * 11 + i;
        let du = u - i as f32;
        let dv = v - j as f32;
        let h = &self.heights_11x11;
        ((1.0 - du) * h[k] + du * h[k + 1]) * (1.0 - dv)
            + ((1.0 - du) * h[k + 11] + du * h[k + 12]) * dv
    }

    /// Topmost surface elevation `(ceiling)` over `(x, z)` relative to `seat_y`.
    #[must_use]
    pub fn ceiling(&self, x: f32, z: f32) -> f32 {
        let g = self.ground(x, z);
        let top = self.bvh.as_ref().map_or(g, |n| n.ceiling(x, z, g));
        top - self.seat_y
    }

    /// Horizontal section ray probe for vertical cliff/boulder faces.
    #[must_use]
    pub fn wall(&self, point: Vec3, out_dir: Vec3, front: f32, back: f32) -> Option<Vec3> {
        let bvh = self.bvh.as_ref()?;
        let mut orig = point + out_dir * front;
        orig.y += self.seat_y;
        let dir = -out_dir;
        let x = point.x - out_dir.x * back;
        let z = point.z - out_dir.z * back;
        let mut best = f32::INFINITY;
        bvh.wall_probe(
            orig,
            dir,
            x.min(orig.x),
            x.max(orig.x),
            z.min(orig.z),
            z.max(orig.z),
            &mut best,
        );
        if best <= front + back {
            Some(point + out_dir * (front - best))
        } else {
            None
        }
    }

    /// 3D closest surface point within `radius`.
    #[must_use]
    pub fn closest(&self, point: Vec3, radius: f32) -> Option<Vec3> {
        let bvh = self.bvh.as_ref()?;
        let mut q = point;
        q.y += self.seat_y;
        let mut best_sq = radius * radius;
        let mut out = None;
        bvh.closest(q, &mut best_sq, &mut out);
        out.map(|mut v| {
            v.y -= self.seat_y;
            v
        })
    }
}

/// Routed root centerline with PTF cross-slope tilt, `root_pin`, and `root_buds` stations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootPath {
    pub archetype: RootArchetype,
    pub stations: Vec<Vec3>,
    pub radii_m: Vec<f32>,
    /// Grounding anchor `[0.0, 1.0]` preventing roots lifting during wind sway.
    pub root_pin: Vec<f32>,
    /// Station indices where child root forks emerge (preserved by [`RootLod`]).
    pub root_buds: Vec<usize>,
}

/// Routes roots for `archetype` over `site` with greedy obstacle avoidance, wall subdivision,
/// Laplacian smoothing, and cross-slope PTF `root_pin` weights.
#[must_use]
pub fn route_roots_on_site(
    site: &RootSiteBvh,
    archetype: RootArchetype,
    trunk_radius_m: f32,
    steps: usize,
    seed: u64,
) -> Vec<RootPath> {
    let (axes, reach, basal_hw, _crest, fork_rate) = archetype.traits();
    let mut rng = Mulberry32((seed as u32) ^ 0x53BF_5131);
    let n_steps = steps.clamp(6, 48);
    let length = reach.min(site.reach_m * 0.95);
    let stride = length / n_steps as f32;
    let width = (trunk_radius_m * basal_hw * 3.0).max(0.08);
    let mut paths = Vec::with_capacity(axes);

    for r in 0..axes {
        let base_ang = (r as f32 / axes as f32) * TAU + (rng.next_f32() - 0.5) * 0.3;
        let phase = rng.next_f32() * TAU;
        let start_x = base_ang.cos() * trunk_radius_m * 0.85;
        let start_z = base_ang.sin() * trunk_radius_m * 0.85;
        let mut pts = Vec::with_capacity(n_steps + 8);
        pts.push(Vec3::new(start_x, site.ceiling(start_x, start_z), start_z));
        let mut dir_ang = base_ang;

        for i in 1..=n_steps {
            let t = i as f32 / n_steps as f32;
            let Some(&prev) = pts.last() else { break };
            let downslope = site.slope_gx * base_ang.sin() - site.slope_gz * base_ang.cos();
            let trend = base_ang
                + 0.37 * (6.0 * t + phase).sin()
                + 0.21 * (13.0 * t - phase).sin()
                + 0.31 * t * downslope.clamp(-1.0, 1.0);
            let inertia = dir_ang * 0.57 + trend * 0.43;
            let candidates = [
                inertia,
                trend,
                inertia - 0.31,
                inertia + 0.31,
                inertia - 0.65,
                inertia + 0.65,
            ];
            let mut best_cost = f32::INFINITY;
            let mut best_pt = Vec3::new(prev.x + inertia.cos() * stride, prev.y, prev.z + inertia.sin() * stride);
            let mut best_ang = inertia;
            for &a in &candidates {
                if (a - base_ang).abs() > 1.25 {
                    continue;
                }
                let dx = a.cos() * stride;
                let dz = a.sin() * stride;
                let x = prev.x + dx;
                let z = prev.z + dz;
                let h = site.ceiling(x, z);
                let extra = h - prev.y - site.slope_gx * dx - site.slope_gz * dz;
                let resist = (extra.abs() / (stride + 0.35 * width)).min(2.4)
                    * if extra > 0.0 { 1.35 } else { 0.23 };
                let cost = resist
                    + 0.48 * (a - trend).powi(2)
                    + 0.83 * (a - dir_ang).powi(2);
                if cost < best_cost {
                    best_cost = cost;
                    best_pt = Vec3::new(x, h, z);
                    best_ang = a;
                }
            }
            dir_ang = best_ang;
            // Wall check for steep rock/cliff drops
            if (best_pt.y - prev.y).abs() > 1.8 * stride {
                let out_dir = Vec3::new(dir_ang.cos(), 0.0, dir_ang.sin());
                if let Some(wall_hit) = site.wall(best_pt, out_dir, stride, stride * 2.0) {
                    pts.push(wall_hit);
                }
            }
            pts.push(best_pt);
        }

        // 4-pass Laplacian smoothing + BVH closest clamp
        for _ in 0..4 {
            let prev = pts.clone();
            for idx in 1..prev.len() - 1 {
                let mut q = prev[idx] * 0.5 + prev[idx - 1] * 0.25 + prev[idx + 1] * 0.25;
                let ceil = site.ceiling(q.x, q.z);
                q.y = ceil.max(q.y.min(prev[idx].y + width * 0.48));
                pts[idx] = q;
            }
        }
        for idx in 1..pts.len() - 1 {
            if let Some(c) = site.closest(pts[idx], stride + width)
                && c.y > site.ground(c.x, c.z) - site.seat_y
            {
                pts[idx] = c;
            }
        }

        let radii_m: Vec<f32> = (0..pts.len())
            .map(|i| {
                let t = i as f32 / (pts.len() - 1).max(1) as f32;
                (width * 0.5 * (1.0 - 0.82 * t)).max(0.01)
            })
            .collect();
        let root_pin: Vec<f32> = (0..pts.len())
            .map(|i| {
                let t = i as f32 / (pts.len() - 1).max(1) as f32;
                smoothstep(0.05, 0.35, t)
            })
            .collect();
        let mut root_buds = Vec::new();
        if fork_rate > 0.35 && pts.len() >= 6 {
            root_buds.push(pts.len() / 3);
            if fork_rate > 0.55 {
                root_buds.push((pts.len() * 2) / 3);
            }
        }

        paths.push(RootPath {
            archetype,
            stations: pts,
            radii_m,
            root_pin,
            root_buds,
        });
    }
    paths
}

/// Mycorrhizal root network linking neighboring tree root tips (`(node_a, node_b, strength)`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RootNetwork {
    pub nodes: Vec<Vec3>,
    pub links: Vec<(usize, usize, f32)>,
}

impl RootNetwork {
    /// Connects root endpoints within `max_link_dist_m` into a mycorrhizal fungal network.
    #[must_use]
    pub fn build_from_roots(trees_roots: &[Vec<RootPath>], max_link_dist_m: f32) -> Self {
        let mut nodes = Vec::new();
        let mut owners = Vec::new();
        for (tree_idx, paths) in trees_roots.iter().enumerate() {
            for path in paths {
                if let Some(&tip) = path.stations.last() {
                    nodes.push(tip);
                    owners.push(tree_idx);
                }
            }
        }
        let mut links = Vec::new();
        let max_d = max_link_dist_m.max(0.2);
        for i in 0..nodes.len() {
            for j in (i + 1)..nodes.len() {
                if owners[i] == owners[j] {
                    continue;
                }
                let d = nodes[i].distance(nodes[j]);
                if d <= max_d {
                    links.push((i, j, 1.0 - (d / max_d)));
                }
            }
        }
        Self { nodes, links }
    }
}

/// Station-pinned LOD simplifier (`root_rows`) preserving all `root_buds` fork stations.
#[derive(Clone, Copy, Debug, Default)]
pub struct RootLod;

impl RootLod {
    /// Reduces `path.stations` to at most `target_rows` while always pinning endpoints
    /// and every station index in `path.root_buds`.
    #[must_use]
    pub fn simplify_stations(path: &RootPath, target_rows: usize) -> Vec<usize> {
        let n = path.stations.len();
        if n <= target_rows.max(2) {
            return (0..n).collect();
        }
        let mut keep = vec![false; n];
        keep[0] = true;
        keep[n - 1] = true;
        for &b in &path.root_buds {
            if b < n {
                keep[b] = true;
            }
        }
        let mut count = keep.iter().filter(|&&k| k).count();
        while count < target_rows {
            // Greedy max perpendicular deviation insertion
            let mut best_idx = None;
            let mut best_err = -1.0f32;
            let mut prev_kept = 0usize;
            for i in 1..n {
                if keep[i] {
                    let a = path.stations[prev_kept];
                    let b = path.stations[i];
                    let ab = b - a;
                    let ab_sq = ab.length_squared().max(1e-8);
                    for j in (prev_kept + 1)..i {
                        let p = path.stations[j];
                        let t = ((p - a).dot(ab) / ab_sq).clamp(0.0, 1.0);
                        let err = p.distance(a + ab * t);
                        if err > best_err {
                            best_err = err;
                            best_idx = Some(j);
                        }
                    }
                    prev_kept = i;
                }
            }
            if let Some(idx) = best_idx {
                keep[idx] = true;
                count += 1;
            } else {
                break;
            }
        }
        (0..n).filter(|&i| keep[i]).collect()
    }
}

// ============================================================================
// 6. Hanging & Climbing Vine Solver (10 Archetypes)
// ============================================================================

/// 10 hanging/climbing vine archetypes (`hanging/grow.js`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VineArchetype {
    Ivy,
    VirginiaCreeper,
    Pothos,
    Jasmine,
    Bougainvillea,
    Wisteria,
    Honeysuckle,
    Clematis,
    Philodendron,
    SpanishMoss,
}

impl VineArchetype {
    pub const ALL: [Self; 10] = [
        Self::Ivy,
        Self::VirginiaCreeper,
        Self::Pothos,
        Self::Jasmine,
        Self::Bougainvillea,
        Self::Wisteria,
        Self::Honeysuckle,
        Self::Clematis,
        Self::Philodendron,
        Self::SpanishMoss,
    ];

    #[must_use]
    pub const fn leaf_rgb(self) -> [f32; 3] {
        match self {
            Self::Ivy => [0.12, 0.30, 0.11],
            Self::VirginiaCreeper => [0.46, 0.16, 0.12],
            Self::Pothos => [0.22, 0.48, 0.18],
            Self::Jasmine => [0.18, 0.38, 0.16],
            Self::Bougainvillea => [0.76, 0.18, 0.42],
            Self::Wisteria => [0.48, 0.36, 0.78],
            Self::Honeysuckle => [0.24, 0.42, 0.16],
            Self::Clematis => [0.42, 0.28, 0.64],
            Self::Philodendron => [0.16, 0.40, 0.18],
            Self::SpanishMoss => [0.48, 0.54, 0.42],
        }
    }
}

/// Vine attachment behavior mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VineMode {
    Hang,
    Climb,
    Trim,
}

/// Solved vine strand carrying `_hang` `(free_drop_norm, phase)` wind sway attributes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VineStrand {
    pub archetype: VineArchetype,
    pub mode: VineMode,
    pub points: Vec<Vec3>,
    /// Per-point `[free_drop_m / 4.0, phase]` (`_hang` attribute).
    pub hang_attrib: Vec<[f32; 2]>,
}

/// Poisson-disc vine solver over collider triangle meshes (`hang`, `climb`, `trim`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HangingVineSolver;

impl HangingVineSolver {
    /// Solves Poisson-disc vine strands over `collider_tris` inside `disc_radius_m` of `disc_center`.
    #[must_use]
    pub fn solve(
        archetype: VineArchetype,
        mode: VineMode,
        disc_center: Vec3,
        disc_radius_m: f32,
        collider_tris: &[RootTriangle],
        max_strands: usize,
        seed: u64,
    ) -> Vec<VineStrand> {
        let mut rng = Mulberry32((seed as u32) ^ 0x0071_4E55);
        let cap = max_strands.clamp(1, 64);
        let min_spacing = (disc_radius_m / (cap as f32).sqrt()).max(0.12);
        let mut anchors: Vec<(Vec3, Vec3)> = Vec::new();

        // Poisson-disc sampling against collider triangles
        for _ in 0..(cap * 12) {
            if anchors.len() >= cap {
                break;
            }
            let r = disc_radius_m * rng.next_f32().sqrt();
            let a = rng.next_f32() * TAU;
            let probe = Vec3::new(
                disc_center.x + r * a.cos(),
                disc_center.y,
                disc_center.z + r * a.sin(),
            );
            let mut best_pt = probe;
            let mut best_n = Vec3::Y;
            if !collider_tris.is_empty() {
                let mut best_d = f32::INFINITY;
                for tri in collider_tris {
                    let cp = closest_point_on_triangle(probe, tri.a, tri.a + tri.e1, tri.a + tri.e2);
                    let d = probe.distance_squared(cp);
                    if d < best_d {
                        best_d = d;
                        best_pt = cp;
                        best_n = tri.e1.cross(tri.e2).normalize_or(Vec3::Y);
                    }
                }
            }
            if anchors.iter().any(|(p, _)| p.distance(best_pt) < min_spacing) {
                continue;
            }
            anchors.push((best_pt, best_n));
        }

        let mut strands = Vec::with_capacity(anchors.len());
        for (idx, (anchor, surf_n)) in anchors.into_iter().enumerate() {
            let phase = rng.next_f32() * TAU;
            let segs = match mode {
                VineMode::Trim => 4usize,
                VineMode::Climb => 10usize,
                VineMode::Hang => 12usize,
            };
            let len = match mode {
                VineMode::Trim => 0.45 + 0.35 * rng.next_f32(),
                VineMode::Climb => 1.6 + 1.4 * rng.next_f32(),
                VineMode::Hang => 1.4 + 2.6 * rng.next_f32(),
            };
            let step = len / segs as f32;
            let mut points = Vec::with_capacity(segs + 1);
            let mut hang_attrib = Vec::with_capacity(segs + 1);
            let mut cur = anchor;
            let mut free_drop = 0.0f32;
            points.push(cur);
            hang_attrib.push([0.0, phase]);

            for s in 1..=segs {
                let dir = match mode {
                    VineMode::Climb => {
                        let climb_up = Vec3::new(0.15 * (s as f32 + idx as f32).sin(), 0.95, 0.15 * (s as f32).cos());
                        (climb_up - surf_n * climb_up.dot(surf_n) + Vec3::Y * 0.4).normalize_or(Vec3::Y)
                    }
                    VineMode::Hang | VineMode::Trim => {
                        Vec3::new(
                            0.08 * (s as f32 * 0.9 + phase).sin(),
                            -1.0,
                            0.08 * (s as f32 * 1.1 + phase).cos(),
                        )
                        .normalize()
                    }
                };
                cur += dir * step;
                if matches!(mode, VineMode::Climb) && !collider_tris.is_empty() {
                    let mut best_cp = cur;
                    let mut best_d = f32::INFINITY;
                    for tri in collider_tris {
                        let cp = closest_point_on_triangle(cur, tri.a, tri.a + tri.e1, tri.a + tri.e2);
                        let d = cur.distance_squared(cp);
                        if d < best_d {
                            best_d = d;
                            best_cp = cp;
                        }
                    }
                    if best_d < 0.25 {
                        cur = best_cp + surf_n * 0.02;
                        free_drop = 0.0;
                    } else {
                        free_drop += step;
                    }
                } else {
                    free_drop += step;
                }
                points.push(cur);
                hang_attrib.push([(free_drop / 4.0).clamp(0.0, 1.0), phase]);
            }

            strands.push(VineStrand {
                archetype,
                mode,
                points,
                hang_attrib,
            });
        }
        strands
    }

    /// Converts solved [`VineStrand`]s into a renderable [`BotanicalMeshSurface`].
    #[must_use]
    pub fn to_surface(strands: &[VineStrand]) -> BotanicalMeshSurface {
        let mut mesh = BotanicalMeshSurface {
            is_open_surface: true,
            ..Default::default()
        };
        for strand in strands {
            let rgb = strand.archetype.leaf_rgb();
            for i in 0..strand.points.len().saturating_sub(1) {
                let p0 = strand.points[i];
                let p1 = strand.points[i + 1];
                let dir = (p1 - p0).normalize_or(Vec3::NEG_Y);
                let side = dir.cross(Vec3::Z).normalize_or(Vec3::X) * 0.045;
                let base = mesh.positions.len() as u32;
                let h0 = strand.hang_attrib[i];
                let h1 = strand.hang_attrib[i + 1];
                for (p, h, v) in [(p0 - side, h0, 0.0), (p0 + side, h0, 0.0), (p1 - side, h1, 1.0), (p1 + side, h1, 1.0)] {
                    mesh.positions.push(p.to_array());
                    mesh.normals.push([0.0, 0.0, 1.0]);
                    mesh.uvs.push([if v == 0.0 { 0.0 } else { 1.0 }, h[0]]);
                    mesh.colors.push([rgb[0], rgb[1], rgb[2], 1.0]);
                    mesh.wind_attribs.push(TreeWindVertexAttrib {
                        branch_pivot_pos: strand.points[0].to_array(),
                        hierarchy_order: 3,
                        stiffness: 1.0 - h[0],
                        leaf_flutter: h[0],
                        phase_offset: h[1],
                    });
                }
                mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base + 1, base + 3, base + 2]);
            }
        }
        mesh
    }
}

// ============================================================================
// 7. Parametric Rock (25) & Mineral/Crystal/Geode/Ore (100) Generators
// ============================================================================

/// 25 parametric rock formation archetypes (`rockCatalog`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RockFormationKind {
    GraniteBoulder = 0,
    BasaltColumn = 1,
    StratifiedCliff = 2,
    KarstSpire = 3,
    FoldedOutcrop = 4,
    LavaFlow = 5,
    BrecciaClast = 6,
    SlateSlab = 7,
    MarbleBlock = 8,
    Ironstone = 9,
    Pumice = 10,
    ObsidianGlass = 11,
    Schist = 12,
    RiverCobble = 13,
    Quartzite = 14,
    ChertNodule = 15,
    Flint = 16,
    Diorite = 17,
    Serpentine = 18,
    TalusCluster = 19,
    SandstoneArch = 20,
    LimestoneLedge = 21,
    GneissDome = 22,
    ShaleBank = 23,
    Conglomerate = 24,
}

impl RockFormationKind {
    pub const ALL: [Self; 25] = [
        Self::GraniteBoulder,
        Self::BasaltColumn,
        Self::StratifiedCliff,
        Self::KarstSpire,
        Self::FoldedOutcrop,
        Self::LavaFlow,
        Self::BrecciaClast,
        Self::SlateSlab,
        Self::MarbleBlock,
        Self::Ironstone,
        Self::Pumice,
        Self::ObsidianGlass,
        Self::Schist,
        Self::RiverCobble,
        Self::Quartzite,
        Self::ChertNodule,
        Self::Flint,
        Self::Diorite,
        Self::Serpentine,
        Self::TalusCluster,
        Self::SandstoneArch,
        Self::LimestoneLedge,
        Self::GneissDome,
        Self::ShaleBank,
        Self::Conglomerate,
    ];
}

/// Crystal habit for the 100 mineral/geode/ore variants (`mineralCatalog`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MineralHabit {
    Cluster,
    Druse,
    Geode,
    Scepter,
    Botryoidal,
    Hopper,
    Rosette,
    Dendrite,
    Nugget,
    Tabular,
}

/// Parametric geological mesh generator covering all `25` rocks + `100` minerals.
#[derive(Clone, Copy, Debug, Default)]
pub struct RockMineralGenerator;

impl RockMineralGenerator {
    /// Generates one of the `25` parametric rock formations as a watertight [`BotanicalMeshSurface`].
    #[must_use]
    pub fn generate_rock(
        kind: RockFormationKind,
        scale_m: f32,
        seed: u64,
    ) -> BotanicalMeshSurface {
        let mut rng = Mulberry32((seed as u32) ^ (kind as u32).wrapping_mul(0x9E37_79B9));
        let sc = scale_m.max(0.15);
        let (rx, ry, rz, angularity, strata, rgb) = match kind {
            RockFormationKind::BasaltColumn => (0.42, 1.35, 0.42, 0.05, 0.0, [0.22, 0.24, 0.27]),
            RockFormationKind::StratifiedCliff | RockFormationKind::LimestoneLedge => {
                (1.15, 0.65, 0.85, 0.14, 7.0, [0.58, 0.54, 0.46])
            }
            RockFormationKind::SlateSlab | RockFormationKind::ShaleBank => {
                (1.05, 0.30, 0.90, 0.10, 12.0, [0.30, 0.33, 0.37])
            }
            RockFormationKind::RiverCobble => (0.65, 0.42, 0.55, 0.04, 0.0, [0.48, 0.48, 0.46]),
            RockFormationKind::ObsidianGlass => (0.55, 0.72, 0.50, 0.26, 0.0, [0.09, 0.10, 0.13]),
            RockFormationKind::Ironstone => (0.72, 0.62, 0.68, 0.20, 3.0, [0.46, 0.25, 0.16]),
            RockFormationKind::KarstSpire => (0.48, 1.45, 0.48, 0.24, 4.0, [0.64, 0.63, 0.58]),
            _ => (0.85, 0.68, 0.78, 0.18, 2.0, [0.45, 0.44, 0.42]),
        };

        let rings = 10usize;
        let segs = if matches!(kind, RockFormationKind::BasaltColumn) {
            6usize
        } else {
            14usize
        };
        let mut mesh = BotanicalMeshSurface {
            is_open_surface: false,
            ..Default::default()
        };
        let phase = rng.next_f32() * TAU;

        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let phi = v * PI;
            let sp = phi.sin();
            let cp = phi.cos();
            let shelf = if strata > 0.5 {
                0.08 * (v * strata * PI).sin()
            } else {
                0.0
            };
            for s in 0..=segs {
                let u = s as f32 / segs as f32;
                let theta = u * TAU;
                let n = 1.0
                    + angularity
                        * ((theta * 3.0 + phase).sin() * (phi * 2.0).cos()
                            + 0.5 * (theta * 5.0 - phase).cos())
                    + shelf;
                let pos = Vec3::new(
                    rx * sc * n * sp * theta.cos(),
                    ry * sc * (0.5 + 0.5 * (-cp)) * n,
                    rz * sc * n * sp * theta.sin(),
                );
                let nor = Vec3::new(sp * theta.cos(), -cp, sp * theta.sin()).normalize_or(Vec3::Y);
                mesh.positions.push(pos.to_array());
                mesh.normals.push(nor.to_array());
                mesh.uvs.push([u, v]);
                mesh.colors.push([rgb[0], rgb[1], rgb[2], 1.0]);
            }
        }
        let stride = (segs + 1) as u32;
        for r in 0..rings as u32 {
            for s in 0..segs as u32 {
                let a = r * stride + s;
                let b = a + 1;
                let c = a + stride;
                let d = c + 1;
                mesh.indices.extend_from_slice(&[a, d, b, a, c, d]);
            }
        }
        mesh
    }

    /// Generates any of the `100` faceted crystal/geode/ore mineral variants (`variant_0_to_99`).
    #[must_use]
    pub fn generate_mineral(
        variant_0_to_99: u8,
        scale_m: f32,
        seed: u64,
    ) -> BotanicalMeshSurface {
        let vid = variant_0_to_99 % 100;
        let mut rng = Mulberry32((seed as u32) ^ u32::from(vid).wrapping_mul(0x45D9_F3B));
        let sc = scale_m.max(0.08);
        let habit = match vid % 10 {
            0 => MineralHabit::Cluster,
            1 => MineralHabit::Druse,
            2 => MineralHabit::Geode,
            3 => MineralHabit::Scepter,
            4 => MineralHabit::Botryoidal,
            5 => MineralHabit::Hopper,
            6 => MineralHabit::Rosette,
            7 => MineralHabit::Dendrite,
            8 => MineralHabit::Nugget,
            _ => MineralHabit::Tabular,
        };
        let hue = (f32::from(vid) * 0.618_034).fract();
        let rgb = [
            0.45 + 0.45 * (hue * TAU).cos(),
            0.45 + 0.45 * (hue * TAU + 2.094).cos(),
            0.45 + 0.45 * (hue * TAU + 4.188).cos(),
        ];

        let crystal_count = match habit {
            MineralHabit::Druse | MineralHabit::Geode => 14,
            MineralHabit::Cluster | MineralHabit::Rosette => 9,
            MineralHabit::Nugget | MineralHabit::Botryoidal => 5,
            _ => 6,
        };
        let sides = match habit {
            MineralHabit::Hopper => 4usize,
            MineralHabit::Tabular => 4usize,
            _ => 6usize,
        };

        let mut mesh = BotanicalMeshSurface {
            is_open_surface: false,
            ..Default::default()
        };

        for c in 0..crystal_count {
            let tilt_a = TAU * (c as f32 / crystal_count as f32) + rng.next_f32() * 0.3;
            let lean = if c == 0 { 0.08 } else { 0.25 + 0.55 * rng.next_f32() };
            let dir = Vec3::new(tilt_a.cos() * lean, 1.0, tilt_a.sin() * lean).normalize();
            let u_ax = dir.cross(Vec3::Z).normalize_or(Vec3::X);
            let v_ax = dir.cross(u_ax).normalize();
            let len = sc * (0.45 + 0.75 * rng.next_f32());
            let rad = sc * (0.11 + 0.12 * rng.next_f32());
            let base_off = Vec3::new(tilt_a.cos() * sc * 0.18, 0.0, tilt_a.sin() * sc * 0.18);

            let v0 = mesh.positions.len() as u32;
            // Base ring + shoulder ring + termination apex
            for (h_frac, r_scale) in [(0.0f32, 1.0f32), (0.76, 0.86)] {
                for s in 0..sides {
                    let ang = TAU * (s as f32 / sides as f32);
                    let radial = u_ax * ang.cos() + v_ax * ang.sin();
                    let pos = base_off + dir * (len * h_frac) + radial * (rad * r_scale);
                    mesh.positions.push(pos.to_array());
                    mesh.normals.push(radial.to_array());
                    mesh.uvs.push([s as f32 / sides as f32, h_frac]);
                    mesh.colors.push([rgb[0], rgb[1], rgb[2], 1.0]);
                }
            }
            let apex_idx = mesh.positions.len() as u32;
            mesh.positions.push((base_off + dir * len).to_array());
            mesh.normals.push(dir.to_array());
            mesh.uvs.push([0.5, 1.0]);
            mesh.colors.push([
                (rgb[0] * 1.15).min(1.0),
                (rgb[1] * 1.15).min(1.0),
                (rgb[2] * 1.15).min(1.0),
                1.0,
            ]);

            let s_u32 = sides as u32;
            for s in 0..s_u32 {
                let next = (s + 1) % s_u32;
                let b0 = v0 + s;
                let b1 = v0 + next;
                let t0 = v0 + s_u32 + s;
                let t1 = v0 + s_u32 + next;
                mesh.indices.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
                mesh.indices.extend_from_slice(&[t0, t1, apex_idx]);
            }
        }
        mesh
    }
}

#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

// ============================================================================
// 8. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arbor::{ArborGenerator, FloraGenome, PlanetEnvelope};
    use crate::pcg_botanical_tree::TreeSpeciesPreset;

    #[test]
    fn path_addressed_branch_sketch_survives_upstream_mutations() {
        let stroke = BranchSketchStroke {
            id: 1,
            anchor: BranchHierarchyPath {
                parent_stem: 0,
                parent_fork_path: vec![1, 0],
                t: 0.45,
            },
            control_points: vec![
                Vec3::new(0.4, 0.3, 0.0),
                Vec3::new(0.9, 0.7, 0.2),
                Vec3::new(1.5, 1.0, 0.3),
            ],
            radius_scale: 0.8,
            simplify_tolerance: 0.05,
            bend_rad: 0.12,
            whorl_count: 3,
        };

        let links_a = [
            BranchSketchRigLink { host: -1, host_t: 0.0, collar_extra: 0 },
            BranchSketchRigLink { host: 0, host_t: 0.3, collar_extra: 5 },
            BranchSketchRigLink { host: 0, host_t: 0.6, collar_extra: 5 },
            BranchSketchRigLink { host: 2, host_t: 0.5, collar_extra: 3 },
        ];
        let stems_a = [Some(0), None, None, None];
        let idx_a = BranchHierarchyIndex::build(&links_a, &stems_a);
        assert_eq!(idx_a.resolve(&stroke.anchor), Some(3));

        // Insert 2 surface roots before forks — raw index shifts from 3 to 5, path still resolves!
        let links_b = [
            BranchSketchRigLink { host: -1, host_t: 0.0, collar_extra: 0 },
            BranchSketchRigLink { host: -1, host_t: 0.0, collar_extra: 0 },
            BranchSketchRigLink { host: -1, host_t: 0.0, collar_extra: 0 },
            BranchSketchRigLink { host: 0, host_t: 0.3, collar_extra: 5 },
            BranchSketchRigLink { host: 0, host_t: 0.6, collar_extra: 5 },
            BranchSketchRigLink { host: 4, host_t: 0.5, collar_extra: 3 },
        ];
        let stems_b = [Some(0), None, None, None, None, None];
        let idx_b = BranchHierarchyIndex::build(&links_b, &stems_b);
        assert_eq!(idx_b.resolve(&stroke.anchor), Some(5));

        let resampled = stroke.resample_catmull_rom(Vec3::new(0.0, 3.0, 0.0), 1.0, 12);
        assert_eq!(resampled.len(), 13);
        let simplified = stroke.simplify(0.05);
        assert!(!simplified.control_points.is_empty());
        let whorls = stroke.whorl(4);
        assert_eq!(whorls.len(), 4);
    }

    #[test]
    fn growth_site_sim_advances_stages_and_responds_to_site_quality() {
        let rich = GrowthSiteConfig {
            soil: SoilKind::Loam,
            exposure: TerrainExposure::Valley,
            water_0_80: 55.0,
            sunlight_0_100: 90.0,
            fertility_0_100: 85.0,
            wind_0_100: 15.0,
            ..Default::default()
        };
        let harsh = GrowthSiteConfig {
            soil: SoilKind::Rocky,
            exposure: TerrainExposure::Ridge,
            water_0_80: 12.0,
            sunlight_0_100: 60.0,
            fertility_0_100: 20.0,
            wind_0_100: 85.0,
            ..Default::default()
        };

        let sap = GrowthSiteSim::simulate(18.0, 0.5, 3, 1.0, &rich, 42);
        let mat = GrowthSiteSim::simulate(18.0, 0.5, 90, 1.0, &rich, 42);
        let vet = GrowthSiteSim::simulate(18.0, 0.5, 320, 1.0, &rich, 42);
        let stunted = GrowthSiteSim::simulate(18.0, 0.5, 90, 1.0, &harsh, 42);

        assert_eq!(sap.curve.len(), 3);
        assert_eq!(vet.curve.len(), 320);
        assert_eq!(sap.final_stage, GrowthState::Sapling);
        assert!(matches!(mat.final_stage, GrowthState::Mature | GrowthState::Veteran));
        assert_eq!(vet.final_stage, GrowthState::Veteran);
        assert!(mat.final_height_m > stunted.final_height_m);
        assert!(mat.final_vigour > stunted.final_vigour);
    }

    #[test]
    fn saw_botanical_surface_and_19_timber_end_grains_succeed() {
        let tree = ArborGenerator::generate(
            &FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak),
            &PlanetEnvelope::earth_temperate(),
            1.0,
            None,
            7,
        );
        let saw_res = saw_botanical_surface(
            &tree.bark_mesh,
            &[],
            &[],
            &SawCutConfig {
                cut_height_m: 1.5,
                cut_angle_rad: 0.3,
                cut_yaw_rad: 0.4,
                keep_lower_branches: false,
                regrowth_years: 3.0,
            },
            7,
        );
        assert!(saw_res.surviving_vertices > 0);
        assert!(saw_res.surviving_triangles > 0);
        assert!(!saw_res.end_caps.is_empty());
        assert!(!saw_res.regrowth_shoots.is_empty());
        for p in &saw_res.surface.positions {
            assert!(p[1] <= 2.2, "surviving vertex above cut plane: {}", p[1]);
        }

        for sp in TimberSpecies::ALL {
            let tile = synthesize_timber_end_grain(sp, 64, true, 99);
            assert_eq!(tile.rgba.len(), 64 * 64 * 4);
            assert_eq!(tile.normal_rgba.len(), 64 * 64 * 4);
            assert_eq!(tile.orm_rgba.len(), 64 * 64 * 4);
        }
    }

    #[test]
    fn pathology_epiphytes_bvh_roots_vines_and_rocks_minerals_generate_cleanly() {
        let tree = ArborGenerator::generate(
            &FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak),
            &PlanetEnvelope::earth_temperate(),
            1.0,
            None,
            19,
        );
        let peeled = peel_bark(&tree.bark_mesh, &PeelBarkConfig::default(), 19);
        assert!(peeled.triangle_count() > 0);
        let thorns = generate_trunk_thorns(&tree.bark_mesh, &ThornConfig::default(), 19);
        assert!(thorns.triangle_count() > 0);
        let stubs = generate_dead_stubs(&tree.skeleton, &DeadStubConfig::default(), 19);
        assert!(stubs.triangle_count() > 0);
        let flags = TreeConditionFlags::MOSS.union(TreeConditionFlags::STORM);
        assert!(flags.contains(TreeConditionFlags::MOSS));

        let epiphytes = place_epiphytes(&tree.skeleton, 12, 0.1, 19);
        assert!(epiphytes.len() <= 12);
        for ep in &epiphytes {
            assert!(ep.atlas_uv_min[1] >= 0.875);
        }

        // RootSiteBvh + 12 RootArchetypes + RootNetwork + RootLod
        let boulder_tris = vec![
            RootTriangle::from_verts(
                Vec3::new(0.8, 0.0, -0.5),
                Vec3::new(1.8, 0.0, 0.5),
                Vec3::new(1.2, 0.9, 0.0),
            ),
            RootTriangle::from_verts(
                Vec3::new(1.8, 0.0, 0.5),
                Vec3::new(0.8, 0.0, 0.8),
                Vec3::new(1.2, 0.9, 0.0),
            ),
        ];
        let site = RootSiteBvh::build(5.0, [0.0; 121], 0.15, 0.0, boulder_tris.clone());
        assert!(site.ceiling(1.2, 0.0) > 0.2);

        let mut all_trees_roots = Vec::new();
        for (ti, arch) in RootArchetype::ALL.iter().enumerate() {
            let paths = route_roots_on_site(&site, *arch, 0.35, 12, ti as u64 + 1);
            assert!(!paths.is_empty());
            let lod_idx = RootLod::simplify_stations(&paths[0], 6);
            assert!(lod_idx.len() <= paths[0].stations.len());
            for &bud in &paths[0].root_buds {
                assert!(lod_idx.contains(&bud), "RootLod dropped bud station {bud}");
            }
            all_trees_roots.push(paths);
        }
        let net = RootNetwork::build_from_roots(&all_trees_roots, 8.0);
        assert!(!net.nodes.is_empty());
        assert!(!net.links.is_empty());

        // 10 VineArchetypes
        for arch in VineArchetype::ALL {
            let strands = HangingVineSolver::solve(
                arch,
                VineMode::Hang,
                Vec3::new(1.0, 2.0, 0.0),
                1.5,
                &boulder_tris,
                6,
                42,
            );
            assert!(!strands.is_empty());
            let mesh = HangingVineSolver::to_surface(&strands);
            assert!(mesh.triangle_count() > 0);
        }

        // 25 Rocks + 100 Minerals
        for rk in RockFormationKind::ALL {
            let m = RockMineralGenerator::generate_rock(rk, 1.2, 100);
            assert!(m.triangle_count() > 40);
        }
        for vid in 0..100u8 {
            let m = RockMineralGenerator::generate_mineral(vid, 0.5, 200);
            assert!(m.triangle_count() > 20);
        }
    }
}
