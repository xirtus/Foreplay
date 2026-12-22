//! Clean-room UE 5.9 `Landmass`, `DaySequence`, `GameplayCameras`, `MassEntity` &
//! `SignificanceManager` runtime systems (`foreplay-core::ue59_world_cameras_mass`).
//!
//! Licensed under **MPL-2.0** (`AGENTS.md` runtime boundary; zero proprietary Unreal code).
//!
//! Four production world, lighting, camera, and crowd-scaling subsystems audited from UE 5.9:
//! 1. **`Landmass` Non-Destructive Spline Terrain Brush Stack (`#054` / `#065–#066`):**
//!    Open/closed polyline spline brushes (`LandmassSplineBrush`) with flat roadbed cores,
//!    smooth cosine/smoothstep falloff skirts, stepped terracing, deterministic 2D curl edge
//!    perturbation, and non-destructive layer blending (`AlphaLerp`, `MaxRaise`, `MinCarveRoad`,
//!    `Additive`) composited via [`LandmassHeightfieldCompositor`].
//! 2. **`DaySequence` Priority-Layered Time-of-Day & Local Volume Sequencer (`#090` / `#067–#068`):**
//!    Periodic 24-hour keyframe curves (`DaySequenceCurveTrack`) guaranteeing exact midnight wrap
//!    continuity (`eval(0.0) == eval(24.0)`), paired with priority-sorted SDF modifier volumes
//!    (`DaySequenceModifierVolume`, Box/Sphere Euclidean SDF + `smoothstep` edge fade) evaluated by
//!    [`DaySequenceDirector`].
//! 3. **`GameplayCameras` Composable Camera Blend-Stack (`#078`):**
//!    Weighted transition blend stack (`GameplayCameraStack`) supporting `SmoothStep`,
//!    `CubicInOut`, and `SpringDamped` transitions over [`GameplayCameraPose`], screen-space
//!    deadzone/softzone/hardzone target framing ([`CameraDeadzoneFramer`]), deterministic
//!    multi-octave 1D cubic Perlin trauma shake ([`TraumaPerlinShake`]), and FOV-preserving
//!    sphere-cast occlusion pull-in with asymmetric fast-in / slow-out recovery.
//! 4. **`MassEntity` Cache-Aligned SoA Chunks & `SignificanceManager` Budgeted Scheduler (`#085–#088`):**
//!    Cache-friendly `< 64 KiB` fixed-capacity SoA chunks ([`MassSoaChunk`]) processed in
//!    contiguous SIMD-friendly slices, coupled with [`SignificanceBudgetScheduler`] scoring actors
//!    by `weight / (1 + dist^2) * frustum_boost` and enforcing strict **hard per-bucket slot caps**
//!    (`Bucket0_120Hz`, `Bucket1_30Hz`, `Bucket2_10Hz`, `Bucket3_Frozen`).

use bevy_ecs::prelude::Resource;
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f32::consts::PI;

// ============================================================================
// Shared Deterministic Math, Hashing & Spring Helpers
// ============================================================================

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn cubic_in_out01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    if u < 0.5 {
        4.0 * u * u * u
    } else {
        1.0 - (-2.0 * u + 2.0).powi(3) * 0.5
    }
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn hash_u64_signed_unit(x: u64) -> f32 {
    let bits = (splitmix64(x) >> 40) as u32;
    let unit = (bits as f32) / ((1_u32 << 24) as f32);
    unit * 2.0 - 1.0
}

#[inline]
fn hash_1d_signed(idx: i64, seed: u64) -> f32 {
    hash_u64_signed_unit(seed ^ (idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

#[inline]
fn hash_2d_signed(ix: i32, iz: i32, seed: u64) -> f32 {
    let key = ((ix as u64) & 0xFFFF_FFFF) | (((iz as u64) & 0xFFFF_FFFF) << 32);
    hash_u64_signed_unit(seed ^ key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smoothstep01(x - (ix as f32));
    let fz = smoothstep01(z - (iz as f32));

    let v00 = hash_2d_signed(ix, iz, seed);
    let v10 = hash_2d_signed(ix + 1, iz, seed);
    let v01 = hash_2d_signed(ix, iz + 1, seed);
    let v11 = hash_2d_signed(ix + 1, iz + 1, seed);

    let nx0 = lerp_f32(v00, v10, fx);
    let nx1 = lerp_f32(v01, v11, fx);
    lerp_f32(nx0, nx1, fz)
}

fn fbm_2d_curl(x: f32, z: f32, frequency: f32, octaves: u8, seed: u64) -> [f32; 2] {
    let oct_count = octaves.clamp(1, 6);
    let eps = 0.025;
    let mut curl_x = 0.0_f32;
    let mut curl_z = 0.0_f32;
    let mut amp = 1.0_f32;
    let mut freq = frequency.max(1e-4);
    let mut norm = 0.0_f32;

    for oct in 0..oct_count {
        let oct_seed = seed.wrapping_add((oct as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
        let sx = x * freq;
        let sz = z * freq;
        let dn_dz = (value_noise_2d(sx, sz + eps, oct_seed)
            - value_noise_2d(sx, sz - eps, oct_seed))
            / (2.0 * eps);
        let dn_dx = (value_noise_2d(sx + eps, sz, oct_seed)
            - value_noise_2d(sx - eps, sz, oct_seed))
            / (2.0 * eps);
        curl_x += dn_dz * amp;
        curl_z -= dn_dx * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }

    if norm > 0.0 {
        [curl_x / norm, curl_z / norm]
    } else {
        [0.0, 0.0]
    }
}

/// Evaluates a C1 cubic Hermite spline across `[p1, p2]` using neighboring samples `p0`, `p3`.
///
/// Mirrors `UE::Cameras::FPerlinNoise::GenerateValue` (`PerlinNoise.cpp:159-168`).
fn cubic_hermite_1d(p0: f32, p1: f32, p2: f32, p3: f32, u: f32, tension: f32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    let scale = 0.5 * (1.0 - tension.clamp(0.0, 1.0));
    let m1 = scale * (p2 - p0);
    let m2 = scale * (p3 - p1);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    (h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2).clamp(-1.25, 1.25)
}

/// Closed-form critically damped harmonic oscillator step converging toward `0.0`.
///
/// Mirrors `UE::Cameras::FCriticalDamper` (`CriticalDamper.cpp:216-249`).
#[inline]
fn step_critical_damper(x0: f32, v0: f32, w0: f32, dt: f32) -> (f32, f32) {
    if w0 <= 0.0 {
        return (0.0, 0.0);
    }
    if dt <= 0.0 {
        return (x0, v0);
    }
    let e = (-w0 * dt).exp();
    let b = v0 + w0 * x0;
    let new_x = (x0 + b * dt) * e;
    let new_v = (v0 - w0 * b * dt) * e;
    if new_x.abs() <= 1e-5 && new_v.abs() <= 1e-5 {
        (0.0, 0.0)
    } else {
        (new_x, new_v)
    }
}

// ============================================================================
// Pillar 1: UE 5.9 Landmass Non-Destructive Spline Terrain Brush Stack
// ============================================================================

/// Non-destructive heightfield blend mode for spline terrain brushes.
///
/// Mirrors `EBrushBlendType` (`TerrainCarvingSettings.h:13-23`) and `EBrushBlendMode`
/// (`LandmassActor.h:19-25`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum LandmassBrushBlendMode {
    /// Standard weighted blend (`lerp(cur, target, w)`), raising or lowering terrain.
    #[default]
    AlphaLerp,
    /// Raises terrain only (`max(cur, lerp(cur, target, w))`), preserving higher peaks.
    MaxRaise,
    /// Carves downward only (`min(cur, lerp(cur, target, w))`), ideal for switchback roads and riverbeds.
    MinCarveRoad,
    /// Adds weighted signed displacement (`cur + target * w`), ideal for plateaus and ridges.
    Additive,
}

/// Side-skirt falloff profile from the spline plateau edge to outer boundary.
///
/// Mirrors `FLandmassFalloffSettings` (`FalloffSettings.h:16-35`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum LandmassFalloffCurve {
    /// C1 cubic Hermite `smoothstep` profile (`1 - (3u^2 - 2u^3)`).
    #[default]
    SmoothStep,
    /// Raised-cosine skirt (`0.5 * (1 + cos(pi * u))`).
    Cosine,
    /// Constant-slope linear ramp (`1 - u`).
    Linear,
}

impl LandmassFalloffCurve {
    /// Evaluates falloff weight in `[0.0, 1.0]` for normalized skirt coordinate `u` (`0 = inner edge`, `1 = outer edge`).
    #[must_use]
    pub fn eval(self, u: f32) -> f32 {
        let clamped = u.clamp(0.0, 1.0);
        match self {
            Self::SmoothStep => 1.0 - smoothstep01(clamped),
            Self::Cosine => 0.5 * (1.0 + (clamped * PI).cos()),
            Self::Linear => 1.0 - clamped,
        }
    }
}

/// Optional stepped terracing applied across a brush's height profile.
///
/// Mirrors `FBrushEffectTerracing` (`BrushEffectsList.h:131-157`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LandmassTerraceSettings {
    /// Terrace blend opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Vertical elevation spacing per step in meters.
    pub step_height: f32,
    /// Normalized transition smoothness (`0.0` = sharp cliffs, `0.49` = soft stepped ramps).
    pub smoothness: f32,
}

impl Default for LandmassTerraceSettings {
    fn default() -> Self {
        Self {
            alpha: 0.75,
            step_height: 4.0,
            smoothness: 0.12,
        }
    }
}

/// Deterministic 2D curl-noise edge perturbation applied along a brush's outer skirt.
///
/// Mirrors `FBrushEffectCurlNoise` (`BrushEffectsList.h:30-52`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LandmassCurlSettings {
    /// Maximum lateral domain-warp amplitude in meters.
    pub amplitude: f32,
    /// Base spatial frequency in cycles per meter.
    pub frequency: f32,
    /// Number of fractal curl octaves (`1..=6`).
    pub octaves: u8,
    /// Deterministic hash seed.
    pub seed: u64,
}

impl Default for LandmassCurlSettings {
    fn default() -> Self {
        Self {
            amplitude: 3.0,
            frequency: 0.08,
            octaves: 3,
            seed: 0x4C41_4E44_4D41_5353,
        }
    }
}

/// Non-destructive open or closed spline brush stamped over a 2D heightfield.
///
/// Coordinates use Foreplay Y-up world space `[x, elevation_y, z]`, where `(x, z)` is the
/// horizontal terrain plane and `y` is target terrain height.
///
/// Mirrors `ALandmassActor` (`LandmassActor.h`) + `FLandmassTerrainCarvingSettings`
/// (`TerrainCarvingSettings.h:26-46`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LandmassSplineBrush {
    /// Stable identifier for layer inspection, reordering, and removal.
    pub id: String,
    /// Whether this layer participates during [`LandmassHeightfieldCompositor::recompose`].
    pub enabled: bool,
    /// Layer sorting priority (lower values evaluate first; higher values composite on top).
    pub priority: i32,
    /// Polyline control points `[x, elevation_y, z]` in meters.
    pub points: Vec<[f32; 3]>,
    /// Whether the spline closes into a loop (e.g. volcanic plateau/crater) vs open path (road/river).
    pub closed: bool,
    /// Non-destructive blend operator.
    pub blend_mode: LandmassBrushBlendMode,
    /// Overall layer opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Half-width of the flat roadbed / plateau core where falloff weight equals `1.0`.
    pub half_width: f32,
    /// Width of the side falloff skirt extending outward beyond `half_width`.
    pub falloff_width: f32,
    /// Falloff skirt curve shape.
    pub falloff_curve: LandmassFalloffCurve,
    /// Constant vertical elevation offset added to spline elevation (meters).
    pub elevation_offset: f32,
    /// Optional stepped terracing across the sculpted slope.
    pub terrace: Option<LandmassTerraceSettings>,
    /// Optional curl-noise edge perturbation.
    pub curl: Option<LandmassCurlSettings>,
}

impl Default for LandmassSplineBrush {
    fn default() -> Self {
        Self {
            id: "spline_brush".to_string(),
            enabled: true,
            priority: 0,
            points: Vec::new(),
            closed: false,
            blend_mode: LandmassBrushBlendMode::AlphaLerp,
            alpha: 1.0,
            half_width: 3.0,
            falloff_width: 6.0,
            falloff_curve: LandmassFalloffCurve::SmoothStep,
            elevation_offset: 0.0,
            terrace: None,
            curl: None,
        }
    }
}

impl LandmassSplineBrush {
    /// Computes the shortest horizontal distance from `(x, z)` to this spline and the
    /// linearly interpolated spline `y` elevation at the closest point.
    #[must_use]
    pub fn closest_point_xz(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let count = self.points.len();
        if count == 0 {
            return None;
        }
        if count == 1 {
            let p = self.points[0];
            let dx = x - p[0];
            let dz = z - p[2];
            return Some(((dx * dx + dz * dz).sqrt(), p[1]));
        }

        let seg_count = if self.closed { count } else { count - 1 };
        let mut best_dist_sq = f32::INFINITY;
        let mut best_y = self.points[0][1];

        for i in 0..seg_count {
            let a = self.points[i];
            let b = self.points[(i + 1) % count];
            let ab_x = b[0] - a[0];
            let ab_z = b[2] - a[2];
            let len_sq = ab_x * ab_x + ab_z * ab_z;
            let t = if len_sq <= 1e-10 {
                0.0
            } else {
                (((x - a[0]) * ab_x + (z - a[2]) * ab_z) / len_sq).clamp(0.0, 1.0)
            };
            let cx = a[0] + ab_x * t;
            let cz = a[2] + ab_z * t;
            let dx = x - cx;
            let dz = z - cz;
            let d_sq = dx * dx + dz * dz;
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                best_y = lerp_f32(a[1], b[1], t);
            }
        }

        Some((best_dist_sq.sqrt(), best_y))
    }

    /// Computes a conservative horizontal `[min_x, max_x, min_z, max_z]` bounding box covering
    /// the spline, core width, falloff skirt, and curl perturbation padding.
    #[must_use]
    pub fn aabb_xz(&self) -> Option<[f32; 4]> {
        if self.points.is_empty() {
            return None;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for p in &self.points {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_z = min_z.min(p[2]);
            max_z = max_z.max(p[2]);
        }
        let curl_pad = self.curl.map(|c| c.amplitude.abs() * 1.5).unwrap_or(0.0);
        let pad = self.half_width.max(0.0) + self.falloff_width.max(0.0) + curl_pad;
        Some([min_x - pad, max_x + pad, min_z - pad, max_z + pad])
    }

    /// Evaluates this brush onto an existing terrain height `current_height` at world `(x, z)`.
    #[must_use]
    pub fn apply_to_height(&self, x: f32, z: f32, current_height: f32) -> f32 {
        if !self.enabled || self.alpha <= 0.0 {
            return current_height;
        }
        let Some((raw_dist, raw_y)) = self.closest_point_xz(x, z) else {
            return current_height;
        };

        let core = self.half_width.max(0.0);
        let skirt = self.falloff_width.max(0.0);

        // Domain-warp outer skirt with deterministic curl noise while preserving crisp core center.
        let (dist, spline_y) = if let Some(curl) = self.curl {
            if curl.amplitude.abs() > 1e-6 {
                let warp_mask = if core > 1e-5 {
                    smoothstep01((raw_dist - core * 0.5) / (core * 0.5 + skirt.max(1.0)))
                } else {
                    1.0
                };
                if warp_mask > 0.0 {
                    let c = fbm_2d_curl(x, z, curl.frequency, curl.octaves, curl.seed);
                    let wx = x + c[0] * curl.amplitude * warp_mask;
                    let wz = z + c[1] * curl.amplitude * warp_mask;
                    self.closest_point_xz(wx, wz).unwrap_or((raw_dist, raw_y))
                } else {
                    (raw_dist, raw_y)
                }
            } else {
                (raw_dist, raw_y)
            }
        } else {
            (raw_dist, raw_y)
        };

        let falloff_w = if dist <= core {
            1.0
        } else if skirt <= 1e-6 || dist >= core + skirt {
            0.0
        } else {
            self.falloff_curve.eval((dist - core) / skirt)
        };

        let w = (falloff_w * self.alpha).clamp(0.0, 1.0);
        if w <= 0.0 {
            return current_height;
        }

        let target_h = spline_y + self.elevation_offset;
        let lerped = lerp_f32(current_height, target_h, w);

        let raw_out = match self.blend_mode {
            LandmassBrushBlendMode::AlphaLerp => lerped,
            LandmassBrushBlendMode::MaxRaise => current_height.max(lerped),
            LandmassBrushBlendMode::MinCarveRoad => current_height.min(lerped),
            LandmassBrushBlendMode::Additive => current_height + target_h * w,
        };

        if let Some(tc) = self.terrace
            && tc.alpha > 0.0
            && tc.step_height > 1e-5
            && (raw_out - current_height).abs() > 1e-6
        {
            let step = tc.step_height;
            let scaled = raw_out / step;
            let k = scaled.floor();
            let frac = scaled - k;
            let s = tc.smoothness.clamp(0.0, 0.49);
            let riser = if s <= 1e-5 {
                if frac >= 0.5 { 1.0 } else { 0.0 }
            } else {
                smoothstep01((frac - (0.5 - s)) / (2.0 * s))
            };
            let terraced = (k + riser) * step;
            let t_alpha = tc.alpha.clamp(0.0, 1.0) * smoothstep01(w * 4.0);
            let out = lerp_f32(raw_out, terraced, t_alpha);
            match self.blend_mode {
                LandmassBrushBlendMode::MaxRaise => out.max(current_height),
                LandmassBrushBlendMode::MinCarveRoad => out.min(current_height),
                LandmassBrushBlendMode::AlphaLerp | LandmassBrushBlendMode::Additive => out,
            }
        } else {
            raw_out
        }
    }
}

/// Non-destructive 2D heightfield compositor executing a priority-ordered stack of
/// [`LandmassSplineBrush`] layers over an immutable base heightmap.
///
/// Mirrors `ALandmassManagerBase` (`LandmassManagerBase.h/.cpp`) without editor-only or
/// GPU render-target dependencies.
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct LandmassHeightfieldCompositor {
    width: usize,
    height: usize,
    origin_xz: [f32; 2],
    cell_size: f32,
    base_heights: Vec<f32>,
    composed_heights: Vec<f32>,
    brushes: Vec<LandmassSplineBrush>,
}

impl LandmassHeightfieldCompositor {
    /// Creates a new heightfield compositor with flat `initial_height`.
    #[must_use]
    pub fn new(
        width: usize,
        height: usize,
        origin_xz: [f32; 2],
        cell_size: f32,
        initial_height: f32,
    ) -> Self {
        let len = width.saturating_mul(height);
        let base_heights = vec![initial_height; len];
        let composed_heights = base_heights.clone();
        Self {
            width,
            height,
            origin_xz,
            cell_size: cell_size.max(1e-3),
            base_heights,
            composed_heights,
            brushes: Vec::new(),
        }
    }

    /// Creates a compositor from an explicit row-major base heightmap.
    #[must_use]
    pub fn from_base_heights(
        width: usize,
        height: usize,
        origin_xz: [f32; 2],
        cell_size: f32,
        mut base_heights: Vec<f32>,
    ) -> Self {
        let len = width.saturating_mul(height);
        base_heights.resize(len, 0.0);
        let composed_heights = base_heights.clone();
        Self {
            width,
            height,
            origin_xz,
            cell_size: cell_size.max(1e-3),
            base_heights,
            composed_heights,
            brushes: Vec::new(),
        }
    }

    /// Grid dimensions `(width, height)`.
    #[must_use]
    pub const fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Immutable base heights slice.
    #[must_use]
    pub fn base_heights(&self) -> &[f32] {
        &self.base_heights
    }

    /// Composed output heights slice produced by the last [`Self::recompose`] call.
    #[must_use]
    pub fn composed_heights(&self) -> &[f32] {
        &self.composed_heights
    }

    /// Registered spline brushes in insertion order.
    #[must_use]
    pub fn brushes(&self) -> &[LandmassSplineBrush] {
        &self.brushes
    }

    /// Mutable access to a registered brush by `id`.
    pub fn brush_mut(&mut self, id: &str) -> Option<&mut LandmassSplineBrush> {
        self.brushes.iter_mut().find(|b| b.id == id)
    }

    /// Appends or replaces a brush by `id` and marks nothing destructive on `base_heights`.
    pub fn add_or_replace_brush(&mut self, brush: LandmassSplineBrush) {
        if let Some(existing) = self.brushes.iter_mut().find(|b| b.id == brush.id) {
            *existing = brush;
        } else {
            self.brushes.push(brush);
        }
    }

    /// Removes a brush by `id`. Returns `true` if removed.
    pub fn remove_brush(&mut self, id: &str) -> bool {
        let prev = self.brushes.len();
        self.brushes.retain(|b| b.id != id);
        self.brushes.len() != prev
    }

    /// Toggles a brush's `enabled` state without mutating `base_heights`.
    pub fn set_brush_enabled(&mut self, id: &str, enabled: bool) -> bool {
        if let Some(b) = self.brush_mut(id) {
            b.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Updates a brush's layer priority.
    pub fn set_brush_priority(&mut self, id: &str, priority: i32) -> bool {
        if let Some(b) = self.brush_mut(id) {
            b.priority = priority;
            true
        } else {
            false
        }
    }

    /// World `(x, z)` coordinate of grid cell `(gx, gz)`.
    #[must_use]
    pub fn cell_world_xz(&self, gx: usize, gz: usize) -> [f32; 2] {
        [
            self.origin_xz[0] + (gx as f32) * self.cell_size,
            self.origin_xz[1] + (gz as f32) * self.cell_size,
        ]
    }

    /// Non-destructively resets `composed_heights` back to `base_heights` and reapplies
    /// all enabled spline brushes sorted deterministically by `(priority, insertion_order)`.
    pub fn recompose(&mut self) -> &[f32] {
        self.composed_heights.copy_from_slice(&self.base_heights);
        if self.width == 0 || self.height == 0 {
            return &self.composed_heights;
        }

        let mut order: Vec<(i32, usize)> = self
            .brushes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.enabled && b.alpha > 0.0 && !b.points.is_empty())
            .map(|(idx, b)| (b.priority, idx))
            .collect();
        order.sort_unstable();

        for (_, idx) in order {
            let brush = &self.brushes[idx];
            let Some([min_x, max_x, min_z, max_z]) = brush.aabb_xz() else {
                continue;
            };
            let gx_min = (((min_x - self.origin_xz[0]) / self.cell_size).floor() as isize)
                .clamp(0, (self.width as isize) - 1) as usize;
            let gx_max = (((max_x - self.origin_xz[0]) / self.cell_size).ceil() as isize)
                .clamp(0, (self.width as isize) - 1) as usize;
            let gz_min = (((min_z - self.origin_xz[1]) / self.cell_size).floor() as isize)
                .clamp(0, (self.height as isize) - 1) as usize;
            let gz_max = (((max_z - self.origin_xz[1]) / self.cell_size).ceil() as isize)
                .clamp(0, (self.height as isize) - 1) as usize;

            for gz in gz_min..=gz_max {
                let wz = self.origin_xz[1] + (gz as f32) * self.cell_size;
                let row = gz * self.width;
                for gx in gx_min..=gx_max {
                    let wx = self.origin_xz[0] + (gx as f32) * self.cell_size;
                    let cur = self.composed_heights[row + gx];
                    self.composed_heights[row + gx] = brush.apply_to_height(wx, wz, cur);
                }
            }
        }

        &self.composed_heights
    }

    /// Reads composed height at discrete cell `(gx, gz)`.
    #[must_use]
    pub fn cell_height(&self, gx: usize, gz: usize) -> Option<f32> {
        if gx < self.width && gz < self.height {
            Some(self.composed_heights[gz * self.width + gx])
        } else {
            None
        }
    }

    /// Bilinearly samples the composed heightfield at arbitrary world `(x, z)`.
    #[must_use]
    pub fn sample_height_bilinear(&self, x: f32, z: f32) -> f32 {
        if self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let fx = ((x - self.origin_xz[0]) / self.cell_size).clamp(0.0, (self.width - 1) as f32);
        let fz = ((z - self.origin_xz[1]) / self.cell_size).clamp(0.0, (self.height - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.width - 1);
        let z0 = (fz.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = fx - (x0 as f32);
        let tz = fz - (z0 as f32);

        let h00 = self.composed_heights[z0 * self.width + x0];
        let h10 = self.composed_heights[z0 * self.width + x1];
        let h01 = self.composed_heights[z1 * self.width + x0];
        let h11 = self.composed_heights[z1 * self.width + x1];

        lerp_f32(lerp_f32(h00, h10, tx), lerp_f32(h01, h11, tx), tz)
    }
}

// ============================================================================
// Pillar 2: UE 5.9 DaySequence Priority-Layered Time-of-Day & Volume Sequencer
// ============================================================================

/// Interpolation kernel for [`DaySequenceCurveTrack`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum DaySequenceInterpMode {
    /// Piecewise linear interpolation between cyclic keyframes.
    Linear,
    /// C1 smoothstep interpolation between cyclic keyframes.
    #[default]
    CubicSmooth,
}

/// A single time-of-day keyframe on a cyclic 24-hour curve.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DaySequenceKeyframe {
    /// Time in hours (`[0.0, 24.0)`).
    pub time_hours: f32,
    /// Scalar channel value at `time_hours`.
    pub value: f32,
}

/// Cyclic 24-hour scalar curve track guaranteeing exact `eval(0.0) == eval(24.0)` wraparound.
///
/// Mirrors `UDaySequence` / `FProceduralDaySequence` (`DaySequence.h`, `SunPositionSequence.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DaySequenceCurveTrack {
    cycle_hours: f32,
    interp: DaySequenceInterpMode,
    keyframes: Vec<DaySequenceKeyframe>,
}

impl Default for DaySequenceCurveTrack {
    fn default() -> Self {
        Self::constant(0.0)
    }
}

impl DaySequenceCurveTrack {
    /// Creates a constant cyclic track over 24 hours.
    #[must_use]
    pub fn constant(value: f32) -> Self {
        Self {
            cycle_hours: 24.0,
            interp: DaySequenceInterpMode::Linear,
            keyframes: vec![DaySequenceKeyframe {
                time_hours: 0.0,
                value,
            }],
        }
    }

    /// Creates a cyclic curve over `24.0` hours, wrapping and sorting keyframes into `[0.0, 24.0)`.
    #[must_use]
    pub fn from_keyframes(
        keyframes: Vec<DaySequenceKeyframe>,
        interp: DaySequenceInterpMode,
    ) -> Self {
        Self::with_cycle_hours(24.0, keyframes, interp)
    }

    /// Creates a cyclic curve with a custom cycle period in hours.
    #[must_use]
    pub fn with_cycle_hours(
        cycle_hours: f32,
        keyframes: Vec<DaySequenceKeyframe>,
        interp: DaySequenceInterpMode,
    ) -> Self {
        let cycle = cycle_hours.max(1e-3);
        let mut normalized: Vec<DaySequenceKeyframe> = keyframes
            .into_iter()
            .map(|k| DaySequenceKeyframe {
                time_hours: k.time_hours.rem_euclid(cycle),
                value: k.value,
            })
            .collect();
        normalized.sort_by(|a, b| a.time_hours.total_cmp(&b.time_hours));
        // Collapse near-duplicate timestamps (e.g. explicit 0.0 and 24.0 -> 0.0) deterministically.
        let mut deduped: Vec<DaySequenceKeyframe> = Vec::with_capacity(normalized.len());
        for kf in normalized {
            if let Some(last) = deduped.last_mut()
                && (kf.time_hours - last.time_hours).abs() <= 1e-5
            {
                *last = kf;
            } else {
                deduped.push(kf);
            }
        }
        Self {
            cycle_hours: cycle,
            interp,
            keyframes: deduped,
        }
    }

    /// Returns normalized sorted keyframes.
    #[must_use]
    pub fn keyframes(&self) -> &[DaySequenceKeyframe] {
        &self.keyframes
    }

    /// Evaluates the cyclic curve at `time_hours`, wrapping modulo `cycle_hours` (`eval(0.0) == eval(24.0)`).
    #[must_use]
    pub fn eval(&self, time_hours: f32) -> f32 {
        let n = self.keyframes.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.keyframes[0].value;
        }

        let cycle = self.cycle_hours;
        let t = time_hours.rem_euclid(cycle);

        let (k0, t0, k1, t1) = if t < self.keyframes[0].time_hours {
            let last = self.keyframes[n - 1];
            let first = self.keyframes[0];
            (last, last.time_hours - cycle, first, first.time_hours)
        } else if t >= self.keyframes[n - 1].time_hours {
            let last = self.keyframes[n - 1];
            let first = self.keyframes[0];
            (last, last.time_hours, first, first.time_hours + cycle)
        } else {
            let mut found = (
                self.keyframes[0],
                self.keyframes[0].time_hours,
                self.keyframes[1],
                self.keyframes[1].time_hours,
            );
            for i in 0..(n - 1) {
                let a = self.keyframes[i];
                let b = self.keyframes[i + 1];
                if t >= a.time_hours && t < b.time_hours {
                    found = (a, a.time_hours, b, b.time_hours);
                    break;
                }
            }
            found
        };

        let span = (t1 - t0).max(1e-6);
        let raw_u = ((t - t0) / span).clamp(0.0, 1.0);
        let u = match self.interp {
            DaySequenceInterpMode::Linear => raw_u,
            DaySequenceInterpMode::CubicSmooth => smoothstep01(raw_u),
        };
        lerp_f32(k0.value, k1.value, u)
    }
}

/// 3D geometric bounds for [`DaySequenceModifierVolume`].
///
/// Mirrors `ComputeBoxSignedDistance` / `ComputeSphereSignedDistance`
/// (`DaySequenceModifierComponent.cpp:39-56`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub enum DaySequenceVolumeShape {
    /// Axis-aligned box defined by center and half-extents.
    Box { center: Vec3, half_extents: Vec3 },
    /// Sphere defined by center and radius.
    Sphere { center: Vec3, radius: f32 },
}

impl DaySequenceVolumeShape {
    /// Exact Euclidean signed distance (negative inside volume, `0` on boundary, positive outside).
    #[must_use]
    pub fn signed_distance(&self, pos: Vec3) -> f32 {
        match *self {
            Self::Box {
                center,
                half_extents,
            } => {
                let q = (pos - center).abs() - half_extents.max(Vec3::ZERO);
                q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
            }
            Self::Sphere { center, radius } => (pos - center).length() - radius.max(0.0),
        }
    }
}

/// Local spatial lighting/weather override volume (e.g., cavern darkness or boss storm arena).
///
/// Mirrors `ADaySequenceModifierVolume` + `UDaySequenceModifierComponent`
/// (`DaySequenceModifierVolume.h`, `DaySequenceModifierComponent.h/.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DaySequenceModifierVolume {
    /// Unique identifier for volume lookup/removal.
    pub id: String,
    /// Whether this modifier volume is active.
    pub enabled: bool,
    /// Priority (`Bias`); higher priority volumes layer on top of lower priority volumes.
    pub priority: i32,
    /// Spatial bounds shape.
    pub shape: DaySequenceVolumeShape,
    /// Inward transition margin in meters over which weight ramps from `0.0` at surface to `1.0` inside.
    pub blend_distance: f32,
    /// Maximum blend weight multiplier in `[0.0, 1.0]`.
    pub user_weight: f32,
    /// Optional local time-of-day override (`LocalFixedTime` in hours).
    pub time_override_hours: Option<f32>,
    /// Optional sun pitch angle override in degrees.
    pub sun_pitch_deg: Option<f32>,
    /// Optional sun azimuth angle override in degrees.
    pub sun_azimuth_deg: Option<f32>,
    /// Optional directional light intensity override in lux.
    pub directional_lux: Option<f32>,
    /// Optional linear RGB sky tint override.
    pub sky_tint: Option<[f32; 3]>,
    /// Optional exponential fog density override.
    pub fog_density: Option<f32>,
    /// Optional normalized star visibility override in `[0.0, 1.0]`.
    pub star_visibility: Option<f32>,
}

impl DaySequenceModifierVolume {
    /// Creates a modifier volume with `None` channel overrides (override only desired channels).
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        priority: i32,
        shape: DaySequenceVolumeShape,
        blend_distance: f32,
    ) -> Self {
        Self {
            id: id.into(),
            enabled: true,
            priority,
            shape,
            blend_distance: blend_distance.max(0.0),
            user_weight: 1.0,
            time_override_hours: None,
            sun_pitch_deg: None,
            sun_azimuth_deg: None,
            directional_lux: None,
            sky_tint: None,
            fog_density: None,
            star_visibility: None,
        }
    }

    /// Computes C1-smooth spatial blend weight in `[0.0, 1.0]` at world position `observer_pos`.
    #[must_use]
    pub fn blend_weight(&self, observer_pos: Vec3) -> f32 {
        if !self.enabled || self.user_weight <= 0.0 {
            return 0.0;
        }
        let sdf = self.shape.signed_distance(observer_pos);
        if sdf >= 0.0 {
            return 0.0;
        }
        let spatial = if self.blend_distance <= 1e-6 {
            1.0
        } else {
            smoothstep01(-sdf / self.blend_distance)
        };
        spatial * self.user_weight.clamp(0.0, 1.0)
    }
}

/// Evaluated atmospheric, celestial, and lighting state produced by [`DaySequenceDirector`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DaySequenceSample {
    /// Effective apparent time of day in hours `[0.0, 24.0)`.
    pub effective_time_hours: f32,
    /// Sun elevation pitch in degrees (`-90.0..=90.0`).
    pub sun_pitch_deg: f32,
    /// Sun compass azimuth in degrees (`0.0..360.0`).
    pub sun_azimuth_deg: f32,
    /// Directional sun/moon illuminance in lux.
    pub directional_lux: f32,
    /// Linear RGB sky scatter tint.
    pub sky_tint: [f32; 3],
    /// Volumetric / height fog extinction density.
    pub fog_density: f32,
    /// Starfield / night-sky visibility factor `[0.0, 1.0]`.
    pub star_visibility: f32,
    /// Identifiers of active modifier volumes contributing non-zero weight this sample.
    pub active_volume_ids: Vec<String>,
}

/// Shortest-arc circular interpolation between two 24-hour timestamps.
///
/// Mirrors `FStaticTimeManager::GetStaticTime` circular `[-0.5D, +0.5D]` delta math
/// (`DaySequenceStaticTime.cpp:170-240`).
#[must_use]
fn lerp_circular_hours(base_hours: f32, target_hours: f32, weight: f32, cycle_hours: f32) -> f32 {
    let cycle = cycle_hours.max(1e-3);
    let b = base_hours.rem_euclid(cycle);
    let t = target_hours.rem_euclid(cycle);
    let mut delta = t - b;
    let half = 0.5 * cycle;
    if delta > half {
        delta -= cycle;
    } else if delta < -half {
        delta += cycle;
    }
    (b + delta * weight.clamp(0.0, 1.0)).rem_euclid(cycle)
}

/// Priority-layered cyclic time-of-day and local volume sequencer.
///
/// Mirrors `ADaySequenceActor` + `UDaySequenceDirector` + `UE::DaySequence::FStaticTimeManager`.
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DaySequenceDirector {
    /// Global world time of day in hours `[0.0, day_length_hours)`.
    pub time_hours: f32,
    /// Cycle length in game hours (default `24.0`).
    pub day_length_hours: f32,
    /// Playback speed in game hours per real second (`0.0` pauses time progression).
    pub time_scale_hours_per_sec: f32,
    /// Cyclic curve driving sun pitch in degrees.
    pub sun_pitch_deg: DaySequenceCurveTrack,
    /// Cyclic curve driving sun azimuth in degrees.
    pub sun_azimuth_deg: DaySequenceCurveTrack,
    /// Cyclic curve driving directional light intensity in lux.
    pub directional_lux: DaySequenceCurveTrack,
    /// Cyclic curve driving sky tint red channel.
    pub sky_tint_r: DaySequenceCurveTrack,
    /// Cyclic curve driving sky tint green channel.
    pub sky_tint_g: DaySequenceCurveTrack,
    /// Cyclic curve driving sky tint blue channel.
    pub sky_tint_b: DaySequenceCurveTrack,
    /// Cyclic curve driving atmospheric fog density.
    pub fog_density: DaySequenceCurveTrack,
    /// Cyclic curve driving starfield visibility.
    pub star_visibility: DaySequenceCurveTrack,
    /// Priority-sorted local modifier volumes.
    pub volumes: Vec<DaySequenceModifierVolume>,
}

impl Default for DaySequenceDirector {
    fn default() -> Self {
        Self::standard_24h_cycle(12.0)
    }
}

impl DaySequenceDirector {
    /// Builds a physically plausible 24-hour diurnal cycle initialized at `initial_time_hours`.
    #[must_use]
    pub fn standard_24h_cycle(initial_time_hours: f32) -> Self {
        use DaySequenceInterpMode::{CubicSmooth, Linear};
        let kf = |time_hours, value| DaySequenceKeyframe { time_hours, value };
        Self {
            time_hours: initial_time_hours.rem_euclid(24.0),
            day_length_hours: 24.0,
            time_scale_hours_per_sec: 1.0 / 60.0,
            sun_pitch_deg: DaySequenceCurveTrack::from_keyframes(
                vec![kf(0.0, -70.0), kf(6.0, 0.0), kf(12.0, 72.0), kf(18.0, 0.0)],
                CubicSmooth,
            ),
            sun_azimuth_deg: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.0),
                    kf(6.0, 90.0),
                    kf(12.0, 180.0),
                    kf(18.0, 270.0),
                ],
                Linear,
            ),
            directional_lux: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.25),
                    kf(5.5, 50.0),
                    kf(7.0, 22_000.0),
                    kf(12.0, 95_000.0),
                    kf(17.5, 18_000.0),
                    kf(19.0, 15.0),
                ],
                CubicSmooth,
            ),
            sky_tint_r: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.04),
                    kf(6.0, 0.95),
                    kf(12.0, 0.55),
                    kf(18.0, 1.0),
                    kf(20.0, 0.06),
                ],
                CubicSmooth,
            ),
            sky_tint_g: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.06),
                    kf(6.0, 0.55),
                    kf(12.0, 0.78),
                    kf(18.0, 0.45),
                    kf(20.0, 0.08),
                ],
                CubicSmooth,
            ),
            sky_tint_b: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.14),
                    kf(6.0, 0.40),
                    kf(12.0, 1.00),
                    kf(18.0, 0.35),
                    kf(20.0, 0.18),
                ],
                CubicSmooth,
            ),
            fog_density: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 0.015),
                    kf(6.0, 0.025),
                    kf(12.0, 0.008),
                    kf(18.0, 0.018),
                ],
                CubicSmooth,
            ),
            star_visibility: DaySequenceCurveTrack::from_keyframes(
                vec![
                    kf(0.0, 1.0),
                    kf(5.0, 0.8),
                    kf(6.5, 0.0),
                    kf(18.0, 0.0),
                    kf(19.5, 0.85),
                ],
                CubicSmooth,
            ),
            volumes: Vec::new(),
        }
    }

    /// Advances world time by `dt_seconds`, wrapping seamlessly modulo `day_length_hours`.
    pub fn step(&mut self, dt_seconds: f32) {
        let cycle = self.day_length_hours.max(1e-3);
        self.time_hours = (self.time_hours + dt_seconds.max(0.0) * self.time_scale_hours_per_sec)
            .rem_euclid(cycle);
    }

    /// Sets global world time of day modulo `day_length_hours`.
    pub fn set_time_hours(&mut self, time_hours: f32) {
        let cycle = self.day_length_hours.max(1e-3);
        self.time_hours = time_hours.rem_euclid(cycle);
    }

    /// Adds or replaces a modifier volume by `id`.
    pub fn add_or_replace_volume(&mut self, volume: DaySequenceModifierVolume) {
        if let Some(existing) = self.volumes.iter_mut().find(|v| v.id == volume.id) {
            *existing = volume;
        } else {
            self.volumes.push(volume);
        }
    }

    /// Evaluates the full sky/lighting state at `observer_pos`, compositing all active modifier
    /// volumes in ascending priority order (`higher priority overrides lower priority`).
    #[must_use]
    pub fn evaluate(&self, observer_pos: Vec3) -> DaySequenceSample {
        self.evaluate_at_time(self.time_hours, observer_pos)
    }

    /// Evaluates the sky/lighting state for an explicit `time_hours` and `observer_pos`.
    #[must_use]
    pub fn evaluate_at_time(&self, time_hours: f32, observer_pos: Vec3) -> DaySequenceSample {
        let cycle = self.day_length_hours.max(1e-3);
        let mut active: Vec<(i32, usize, f32)> = self
            .volumes
            .iter()
            .enumerate()
            .filter_map(|(idx, v)| {
                let w = v.blend_weight(observer_pos);
                if w > 0.0 {
                    Some((v.priority, idx, w))
                } else {
                    None
                }
            })
            .collect();
        active.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| self.volumes[a.1].id.cmp(&self.volumes[b.1].id))
        });

        let mut effective_time = time_hours.rem_euclid(cycle);
        for &(_, idx, w) in &active {
            if let Some(override_t) = self.volumes[idx].time_override_hours {
                effective_time = lerp_circular_hours(effective_time, override_t, w, cycle);
            }
        }

        let mut sun_pitch_deg = self.sun_pitch_deg.eval(effective_time);
        let mut sun_azimuth_deg = self.sun_azimuth_deg.eval(effective_time);
        let mut directional_lux = self.directional_lux.eval(effective_time);
        let mut sky_tint = [
            self.sky_tint_r.eval(effective_time),
            self.sky_tint_g.eval(effective_time),
            self.sky_tint_b.eval(effective_time),
        ];
        let mut fog_density = self.fog_density.eval(effective_time);
        let mut star_visibility = self.star_visibility.eval(effective_time);

        let mut active_volume_ids = Vec::with_capacity(active.len());
        for &(_, idx, w) in &active {
            let vol = &self.volumes[idx];
            active_volume_ids.push(vol.id.clone());
            if let Some(v) = vol.sun_pitch_deg {
                sun_pitch_deg = lerp_f32(sun_pitch_deg, v, w);
            }
            if let Some(v) = vol.sun_azimuth_deg {
                sun_azimuth_deg = lerp_f32(sun_azimuth_deg, v, w);
            }
            if let Some(v) = vol.directional_lux {
                directional_lux = lerp_f32(directional_lux, v, w);
            }
            if let Some(v) = vol.sky_tint {
                sky_tint = lerp_rgb(sky_tint, v, w);
            }
            if let Some(v) = vol.fog_density {
                fog_density = lerp_f32(fog_density, v, w);
            }
            if let Some(v) = vol.star_visibility {
                star_visibility = lerp_f32(star_visibility, v, w);
            }
        }

        DaySequenceSample {
            effective_time_hours: effective_time,
            sun_pitch_deg,
            sun_azimuth_deg,
            directional_lux,
            sky_tint,
            fog_density,
            star_visibility,
            active_volume_ids,
        }
    }
}

// ============================================================================
// Pillar 3: UE 5.9 GameplayCameras Composable Camera Blend-Stack
// ============================================================================

/// Evaluated physical camera state produced by camera rigs and blended across [`GameplayCameraStack`].
///
/// Mirrors `FCameraPose` (`CameraPose.h:103-386`) in Foreplay Y-up right-handed space (`-Z` forward).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameplayCameraPose {
    /// World-space eye position of the camera.
    pub location: Vec3,
    /// Camera orientation quaternion (`-Z` forward, `+Y` up).
    pub rotation: Quat,
    /// Vertical field of view in degrees (preserved unchanged during occlusion pull-in).
    pub fov_deg: f32,
    /// Distance from camera eye to target/pivot in meters.
    pub target_distance: f32,
    /// Lens focus distance in meters.
    pub focus_distance: f32,
    /// Lens aperture in f-stops.
    pub aperture: f32,
    /// Safe world-space anchor/pivot used as the origin for sphere-cast occlusion probes.
    pub pivot: Vec3,
}

impl Default for GameplayCameraPose {
    fn default() -> Self {
        Self {
            location: Vec3::new(0.0, 2.0, 5.0),
            rotation: Quat::IDENTITY,
            fov_deg: 60.0,
            target_distance: 5.0,
            focus_distance: 5.0,
            aperture: 2.8,
            pivot: Vec3::new(0.0, 1.5, 0.0),
        }
    }
}

impl GameplayCameraPose {
    /// Interpolates two poses using hemisphere-aligned shortest-arc `Quat::slerp`.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let alpha = t.clamp(0.0, 1.0);
        let target_rot = if self.rotation.dot(other.rotation) < 0.0 {
            -other.rotation
        } else {
            other.rotation
        };
        Self {
            location: self.location.lerp(other.location, alpha),
            rotation: self.rotation.slerp(target_rot, alpha).normalize(),
            fov_deg: lerp_f32(self.fov_deg, other.fov_deg, alpha),
            target_distance: lerp_f32(self.target_distance, other.target_distance, alpha),
            focus_distance: lerp_f32(self.focus_distance, other.focus_distance, alpha),
            aperture: lerp_f32(self.aperture, other.aperture, alpha),
            pivot: self.pivot.lerp(other.pivot, alpha),
        }
    }

    /// World forward direction (`-Z` in local space).
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }
}

/// Transition interpolation law between camera rigs on [`GameplayCameraStack`].
///
/// Mirrors `USmoothBlendCameraNode` (`SmoothBlendCameraNode.h`) and
/// `UCriticalDamperValueInterpolator` (`CriticalDamperValueInterpolator.h`).
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub enum CameraBlendMode {
    /// C1 cubic Hermite `smoothstep` blend over `blend_duration`.
    #[default]
    SmoothStep,
    /// Symmetrical cubic ease-in/ease-out blend over `blend_duration`.
    CubicInOut,
    /// Critically damped spring convergence (`angular_freq` rad/s, zero overshoot).
    SpringDamped { angular_freq: f32 },
}

/// Zone classification for screen-space target framing.
///
/// Mirrors `FBaseFramingCameraNodeEvaluator::ETargetFramingState` (`BaseFramingCameraNode.h:217-234`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum CameraDeadzoneZoneState {
    /// Target lies inside the inner deadzone; zero reframing correction is applied.
    #[default]
    InDeadZone,
    /// Target lies in the soft zone; critical damper gently pulls target back toward ideal framing.
    InSoftZone,
    /// Target breached the soft-zone boundary; immediately clamped back inside safe framing bounds.
    InHardZone,
}

/// Screen-space deadzone/softzone/hardzone target framer eliminating micro-jitter inside the deadzone.
///
/// Mirrors `UBaseFramingCameraNode` + `FCameraFramingZone` (`BaseFramingCameraNode.h/.cpp`,
/// `CameraFramingZone.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraDeadzoneFramer {
    /// Ideal screen-space target coordinate (`[0, 1]^2`, default `(0.5, 0.5)`).
    pub ideal_screen_pos: Vec2,
    /// Half-width / half-height of deadzone around `ideal_screen_pos` in `[0, 0.5]`.
    pub deadzone_half_extents: Vec2,
    /// Half-width / half-height of soft/safe zone around `ideal_screen_pos` in `[0, 0.5]`.
    pub softzone_half_extents: Vec2,
    /// Critical damper natural frequency (rad/s) inside the soft zone.
    pub reframe_damping: f32,
    /// Viewport aspect ratio (`width / height`).
    pub aspect_ratio: f32,
    /// Last classified framing state.
    pub last_zone_state: CameraDeadzoneZoneState,
    damper_offset: Vec2,
    damper_vel: Vec2,
}

impl Default for CameraDeadzoneFramer {
    fn default() -> Self {
        Self {
            ideal_screen_pos: Vec2::new(0.5, 0.5),
            deadzone_half_extents: Vec2::new(0.08, 0.08),
            softzone_half_extents: Vec2::new(0.28, 0.24),
            reframe_damping: 8.0,
            aspect_ratio: 16.0 / 9.0,
            last_zone_state: CameraDeadzoneZoneState::InDeadZone,
            damper_offset: Vec2::ZERO,
            damper_vel: Vec2::ZERO,
        }
    }
}

impl CameraDeadzoneFramer {
    /// Projects a `world_target` into normalized screen coordinates (`(0,0)` top-left, `(1,1)` bottom-right).
    /// Returns `None` if the target is behind the camera near plane.
    #[must_use]
    pub fn project_world_to_screen(
        &self,
        pose: &GameplayCameraPose,
        world_target: Vec3,
    ) -> Option<Vec2> {
        let local = pose.rotation.conjugate() * (world_target - pose.location);
        let depth = -local.z;
        if depth <= 1e-4 {
            return None;
        }
        let half_tan_y = (pose.fov_deg.clamp(1.0, 175.0).to_radians() * 0.5).tan();
        let half_tan_x = half_tan_y * self.aspect_ratio.max(0.1);
        let ndc_x = local.x / (depth * half_tan_x);
        let ndc_y = local.y / (depth * half_tan_y);
        Some(Vec2::new(0.5 + 0.5 * ndc_x, 0.5 - 0.5 * ndc_y))
    }

    /// Computes normalized screen-space framing correction (`0` inside deadzone, damped in softzone,
    /// immediate clamp in hardzone) for a target projected at `screen_pos`.
    pub fn evaluate_screen_correction(&mut self, screen_pos: Vec2, dt: f32) -> Vec2 {
        let dead_min = self.ideal_screen_pos - self.deadzone_half_extents.max(Vec2::ZERO);
        let dead_max = self.ideal_screen_pos + self.deadzone_half_extents.max(Vec2::ZERO);
        let soft_min =
            (self.ideal_screen_pos - self.softzone_half_extents.max(Vec2::ZERO)).min(dead_min);
        let soft_max =
            (self.ideal_screen_pos + self.softzone_half_extents.max(Vec2::ZERO)).max(dead_max);

        let in_dead = screen_pos.x >= dead_min.x
            && screen_pos.x <= dead_max.x
            && screen_pos.y >= dead_min.y
            && screen_pos.y <= dead_max.y;

        if in_dead {
            self.last_zone_state = CameraDeadzoneZoneState::InDeadZone;
            self.damper_offset = Vec2::ZERO;
            self.damper_vel = Vec2::ZERO;
            return Vec2::ZERO;
        }

        let in_soft = screen_pos.x >= soft_min.x
            && screen_pos.x <= soft_max.x
            && screen_pos.y >= soft_min.y
            && screen_pos.y <= soft_max.y;

        if !in_soft {
            self.last_zone_state = CameraDeadzoneZoneState::InHardZone;
            let clamped = screen_pos.clamp(soft_min, soft_max);
            self.damper_offset = Vec2::ZERO;
            self.damper_vel = Vec2::ZERO;
            return clamped - screen_pos;
        }

        self.last_zone_state = CameraDeadzoneZoneState::InSoftZone;
        let dead_clamped = screen_pos.clamp(dead_min, dead_max);
        let excess = dead_clamped - screen_pos;
        let prev = self.damper_offset;
        let (nx, vx) = step_critical_damper(excess.x, self.damper_vel.x, self.reframe_damping, dt);
        let (ny, vy) = step_critical_damper(excess.y, self.damper_vel.y, self.reframe_damping, dt);
        let next = Vec2::new(nx, ny);
        self.damper_offset = next;
        self.damper_vel = Vec2::new(vx, vy);
        let step_delta = excess - next;
        let _ = prev;
        step_delta
    }

    /// Applies deadzone framing rotation correction to `pose` toward `world_target`.
    pub fn apply_to_pose(&mut self, pose: &mut GameplayCameraPose, world_target: Vec3, dt: f32) {
        let Some(screen_pos) = self.project_world_to_screen(pose, world_target) else {
            return;
        };
        let correction = self.evaluate_screen_correction(screen_pos, dt);
        if correction.length_squared() <= 1e-12 {
            return;
        }
        let fov_y_rad = pose.fov_deg.clamp(1.0, 175.0).to_radians();
        let fov_x_rad = 2.0 * ((fov_y_rad * 0.5).tan() * self.aspect_ratio.max(0.1)).atan();
        // Screen +x is right (requires negative yaw around +Y to bring target back left).
        let delta_yaw = correction.x * fov_x_rad;
        // Screen +y is down (requires negative pitch around +X to bring target back up).
        let delta_pitch = -correction.y * fov_y_rad;
        let yaw_q = Quat::from_rotation_y(delta_yaw);
        let pitch_q = Quat::from_rotation_x(delta_pitch);
        pose.rotation = (yaw_q * pose.rotation * pitch_q).normalize();
    }
}

/// Evaluated multi-octave Perlin shake offsets for a single frame.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct TraumaPerlinSample {
    /// Local-space translational shake offset in meters.
    pub offset: Vec3,
    /// Pitch angular shake in radians.
    pub pitch_rad: f32,
    /// Yaw angular shake in radians.
    pub yaw_rad: f32,
    /// Roll angular shake in radians.
    pub roll_rad: f32,
}

impl TraumaPerlinSample {
    /// Converts Euler shake angles (`YXZ`) into a relative rotation quaternion.
    #[must_use]
    pub fn rotation_quat(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw_rad, self.pitch_rad, self.roll_rad)
    }
}

/// Deterministic multi-octave 1D cubic Hermite Perlin camera shake with `trauma^2` scaling.
///
/// Mirrors `UE::Cameras::FPerlinNoise` (`PerlinNoise.h/.cpp`),
/// `UPerlinNoiseRotationShakeCameraNode`, and `UPerlinNoiseLocationShakeCameraNode`, upgrading
/// UE 5.9's non-deterministic `FRandRange` lattice with stateless SplitMix64 lattice hashing
/// invariant to arbitrary `dt` step sizes.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TraumaPerlinShake {
    /// Normalized trauma in `[0.0, 1.0]`. Output scales by `trauma^2`.
    pub trauma: f32,
    /// Linear trauma decay rate per second.
    pub decay_rate: f32,
    /// Base Perlin oscillation frequency in Hz.
    pub frequency: f32,
    /// Number of fractal Perlin octaves (`1..=4`).
    pub octaves: u8,
    /// Frequency multiplier per octave (default `2.0`).
    pub lacunarity: f32,
    /// Amplitude multiplier per octave (default `0.5`).
    pub octave_gain: f32,
    /// Maximum rotational shake `[pitch, yaw, roll]` in radians at `trauma = 1.0`.
    pub max_rotation_rad: Vec3,
    /// Maximum local translational shake `[x, y, z]` in meters at `trauma = 1.0`.
    pub max_offset: Vec3,
    /// Tension parameter for cubic Hermite tangents (`0.1` default).
    pub spline_tension: f32,
    /// Deterministic noise seed.
    pub seed: u64,
    /// Accumulated phase in cycles.
    pub phase: f32,
}

impl Default for TraumaPerlinShake {
    fn default() -> Self {
        Self {
            trauma: 0.0,
            decay_rate: 1.5,
            frequency: 12.0,
            octaves: 3,
            lacunarity: 2.0,
            octave_gain: 0.5,
            max_rotation_rad: Vec3::new(0.06, 0.06, 0.09),
            max_offset: Vec3::new(0.18, 0.18, 0.10),
            spline_tension: 0.1,
            seed: 0x5045_524C_494E_5348,
            phase: 0.0,
        }
    }
}

impl TraumaPerlinShake {
    /// Adds trauma clamped to `[0.0, 1.0]`.
    pub fn add_trauma(&mut self, amount: f32) {
        self.trauma = (self.trauma + amount.max(0.0)).clamp(0.0, 1.0);
    }

    /// Evaluates one multi-octave 1D cubic Perlin channel at `self.phase` using `channel_seed`.
    #[must_use]
    pub fn eval_channel(&self, channel_seed: u64) -> f32 {
        let oct_count = self.octaves.clamp(1, 4);
        let mut total = 0.0_f32;
        let mut amp = 1.0_f32;
        let mut freq_scale = 1.0_f32;
        let mut amp_norm = 0.0_f32;

        for oct in 0..oct_count {
            let oct_seed =
                channel_seed.wrapping_add((oct as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let p = self.phase * freq_scale;
            let idx = p.floor() as i64;
            let frac = p - (idx as f32);
            let v0 = hash_1d_signed(idx - 1, oct_seed);
            let v1 = hash_1d_signed(idx, oct_seed);
            let v2 = hash_1d_signed(idx + 1, oct_seed);
            let v3 = hash_1d_signed(idx + 2, oct_seed);
            total += cubic_hermite_1d(v0, v1, v2, v3, frac, self.spline_tension) * amp;
            amp_norm += amp;
            amp *= self.octave_gain;
            freq_scale *= self.lacunarity;
        }

        if amp_norm > 0.0 {
            total / amp_norm
        } else {
            0.0
        }
    }

    /// Advances shake phase by `dt`, samples 6 independent Perlin channels scaled by `trauma^2`,
    /// and decays `trauma` linearly toward `0.0`.
    pub fn step(&mut self, dt: f32) -> TraumaPerlinSample {
        let dt_clamped = dt.max(0.0);
        self.phase += dt_clamped * self.frequency.max(0.0);
        let intensity = self.trauma * self.trauma;

        let sample = if intensity <= 1e-6 {
            TraumaPerlinSample::default()
        } else {
            let n_pitch = self.eval_channel(self.seed.wrapping_add(11));
            let n_yaw = self.eval_channel(self.seed.wrapping_add(29));
            let n_roll = self.eval_channel(self.seed.wrapping_add(47));
            let n_x = self.eval_channel(self.seed.wrapping_add(67));
            let n_y = self.eval_channel(self.seed.wrapping_add(89));
            let n_z = self.eval_channel(self.seed.wrapping_add(113));

            TraumaPerlinSample {
                offset: Vec3::new(
                    self.max_offset.x * intensity * n_x,
                    self.max_offset.y * intensity * n_y,
                    self.max_offset.z * intensity * n_z,
                ),
                pitch_rad: self.max_rotation_rad.x * intensity * n_pitch,
                yaw_rad: self.max_rotation_rad.y * intensity * n_yaw,
                roll_rad: self.max_rotation_rad.z * intensity * n_roll,
            }
        };

        self.trauma = (self.trauma - self.decay_rate.max(0.0) * dt_clamped).max(0.0);
        sample
    }
}

/// Active camera rig entry inside [`GameplayCameraStack`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameplayCameraStackEntry {
    /// Camera rig identifier.
    pub rig_id: String,
    /// Current target pose evaluated for this rig.
    pub pose: GameplayCameraPose,
    /// Blend transition curve used when entering on top of older rigs.
    pub blend_mode: CameraBlendMode,
    /// Transition duration in seconds (`<= 0.0` cuts immediately).
    pub blend_duration: f32,
    /// Elapsed transition time in seconds.
    pub elapsed: f32,
    /// Current normalized blend weight in `[0.0, 1.0]`.
    pub weight: f32,
    /// Optional screen-space deadzone framer attached to this rig.
    pub deadzone_framer: Option<CameraDeadzoneFramer>,
    spring_x: f32,
    spring_v: f32,
}

impl GameplayCameraStackEntry {
    /// Creates a new active entry ready to be pushed onto [`GameplayCameraStack`].
    #[must_use]
    pub fn new(
        rig_id: impl Into<String>,
        pose: GameplayCameraPose,
        blend_mode: CameraBlendMode,
        blend_duration: f32,
    ) -> Self {
        let immediate =
            blend_duration <= 1e-6 && !matches!(blend_mode, CameraBlendMode::SpringDamped { .. });
        Self {
            rig_id: rig_id.into(),
            pose,
            blend_mode,
            blend_duration: blend_duration.max(0.0),
            elapsed: 0.0,
            weight: if immediate { 1.0 } else { 0.0 },
            deadzone_framer: None,
            spring_x: if immediate { 0.0 } else { -1.0 },
            spring_v: 0.0,
        }
    }
}

/// FOV-preserving sphere-cast occlusion pull-in parameters with asymmetric fast-in / slow-out recovery.
///
/// Mirrors `UCollisionPushCameraNode` (`CollisionPushCameraNode.h/.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameplayCameraOcclusionConfig {
    /// Sphere probe standoff radius in meters.
    pub probe_radius: f32,
    /// Minimum distance from pivot to camera eye in meters when fully compressed.
    pub min_distance: f32,
    /// Exponential pull-in rate (`1/s`) when an obstruction appears (fast-in).
    pub push_in_speed: f32,
    /// Exponential recovery rate (`1/s`) when the obstruction clears (slow-out).
    pub pull_out_speed: f32,
}

impl Default for GameplayCameraOcclusionConfig {
    fn default() -> Self {
        Self {
            probe_radius: 0.25,
            min_distance: 0.6,
            push_in_speed: 32.0,
            pull_out_speed: 4.0,
        }
    }
}

/// Composable camera blend-stack combining weighted rig transitions, deadzone target framing,
/// trauma Perlin shake, and FOV-preserving sphere-cast collision pull-in.
///
/// Mirrors `UBlendStackCameraNode` (`BlendStackCameraNode.h`) + `UCollisionPushCameraNode`.
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameplayCameraStack {
    /// Ordered stack of rigs from bottom (oldest) to top (newest).
    pub entries: Vec<GameplayCameraStackEntry>,
    /// Global trauma Perlin shake oscillator overlaid after rig blending.
    pub shake: TraumaPerlinShake,
    /// Occlusion pull-in configuration.
    pub occlusion: GameplayCameraOcclusionConfig,
    /// Current damped push factor in `[0.0, 1.0]` (`0.0` = full arm, `1.0` = pushed to pivot).
    pub current_push_factor: f32,
}

impl Default for GameplayCameraStack {
    fn default() -> Self {
        Self {
            entries: vec![GameplayCameraStackEntry::new(
                "default",
                GameplayCameraPose::default(),
                CameraBlendMode::SmoothStep,
                0.0,
            )],
            shake: TraumaPerlinShake::default(),
            occlusion: GameplayCameraOcclusionConfig::default(),
            current_push_factor: 0.0,
        }
    }
}

impl GameplayCameraStack {
    /// Creates an empty stack or seeds an initial base rig at full weight.
    #[must_use]
    pub fn with_base_rig(rig_id: impl Into<String>, pose: GameplayCameraPose) -> Self {
        let mut entry =
            GameplayCameraStackEntry::new(rig_id, pose, CameraBlendMode::SmoothStep, 0.0);
        entry.weight = 1.0;
        entry.spring_x = 0.0;
        Self {
            entries: vec![entry],
            shake: TraumaPerlinShake::default(),
            occlusion: GameplayCameraOcclusionConfig::default(),
            current_push_factor: 0.0,
        }
    }

    /// Pushes a new camera rig onto the top of the blend stack.
    pub fn push_rig(&mut self, mut entry: GameplayCameraStackEntry) {
        if self.entries.is_empty() {
            entry.weight = 1.0;
            entry.spring_x = 0.0;
            entry.spring_v = 0.0;
        }
        self.entries.push(entry);
    }

    /// Updates the pose of the topmost matching rig `rig_id` without pushing a duplicate transition.
    pub fn update_rig_pose(&mut self, rig_id: &str, pose: GameplayCameraPose) -> bool {
        if let Some(entry) = self.entries.iter_mut().rev().find(|e| e.rig_id == rig_id) {
            entry.pose = pose;
            true
        } else {
            false
        }
    }

    /// Evaluates the full camera blend stack for `dt` seconds:
    /// 1. Advances transition weights (`SmoothStep`, `CubicInOut`, `SpringDamped`) and prunes
    ///    completely occluded lower rigs (`IsolatedTransient` semantics).
    /// 2. Applies any active [`CameraDeadzoneFramer`] toward `world_target`.
    /// 3. Applies [`TraumaPerlinShake`] rotation + local offset.
    /// 4. Runs FOV-preserving sphere-cast occlusion pull-in via `sphere_cast(pivot, dir, distance, probe_radius) -> Option<hit_dist>`.
    pub fn evaluate(
        &mut self,
        dt: f32,
        world_target: Option<Vec3>,
        mut sphere_cast: impl FnMut(Vec3, Vec3, f32, f32) -> Option<f32>,
    ) -> GameplayCameraPose {
        let dt_clamped = dt.max(0.0);
        if self.entries.is_empty() {
            return GameplayCameraPose::default();
        }

        // Advance blend weights for all non-base entries.
        for (idx, entry) in self.entries.iter_mut().enumerate() {
            if idx == 0 {
                entry.weight = 1.0;
                continue;
            }
            entry.elapsed += dt_clamped;
            entry.weight = match entry.blend_mode {
                CameraBlendMode::SmoothStep => {
                    if entry.blend_duration <= 1e-6 {
                        1.0
                    } else {
                        smoothstep01(entry.elapsed / entry.blend_duration)
                    }
                }
                CameraBlendMode::CubicInOut => {
                    if entry.blend_duration <= 1e-6 {
                        1.0
                    } else {
                        cubic_in_out01(entry.elapsed / entry.blend_duration)
                    }
                }
                CameraBlendMode::SpringDamped { angular_freq } => {
                    let (nx, nv) = step_critical_damper(
                        entry.spring_x,
                        entry.spring_v,
                        angular_freq,
                        dt_clamped,
                    );
                    entry.spring_x = nx;
                    entry.spring_v = nv;
                    if nx.abs() < 1e-4 && nv.abs() < 1e-3 {
                        entry.spring_x = 0.0;
                        entry.spring_v = 0.0;
                        1.0
                    } else {
                        (1.0 + nx).clamp(0.0, 1.0)
                    }
                }
            };
        }

        // Prune rigs fully covered by a 100%-blended rig above them.
        if let Some(full_idx) = self.entries.iter().rposition(|e| e.weight >= 1.0 - 1e-5)
            && full_idx > 0
        {
            self.entries.drain(0..full_idx);
            self.entries[0].weight = 1.0;
        }

        // Apply optional deadzone framing per rig before blending.
        if let Some(target) = world_target {
            for entry in &mut self.entries {
                if let Some(framer) = entry.deadzone_framer.as_mut() {
                    framer.apply_to_pose(&mut entry.pose, target, dt_clamped);
                }
            }
        }

        // Blend stack bottom-to-top.
        let mut out = self.entries[0].pose;
        for entry in self.entries.iter().skip(1) {
            out = out.lerp(&entry.pose, entry.weight);
        }

        // Apply TraumaPerlinShake.
        let shake = self.shake.step(dt_clamped);
        let shake_rot = shake.rotation_quat();
        out.location += out.rotation * shake.offset;
        out.rotation = (out.rotation * shake_rot).normalize();

        // FOV-preserving sphere-cast occlusion pull-in with asymmetric fast-in / slow-out recovery.
        let arm_vec = out.location - out.pivot;
        let arm_len = arm_vec.length();
        if arm_len > self.occlusion.min_distance.max(1e-4) {
            let dir = arm_vec / arm_len;
            let safe_span = (arm_len - self.occlusion.min_distance).max(1e-4);
            let target_push =
                match sphere_cast(out.pivot, dir, arm_len, self.occlusion.probe_radius) {
                    Some(hit_dist) => {
                        let allowed_len = (hit_dist - self.occlusion.probe_radius)
                            .clamp(self.occlusion.min_distance, arm_len);
                        ((arm_len - allowed_len) / safe_span).clamp(0.0, 1.0)
                    }
                    None => 0.0,
                };

            let rate = if target_push > self.current_push_factor {
                self.occlusion.push_in_speed.max(0.0)
            } else {
                self.occlusion.pull_out_speed.max(0.0)
            };
            let alpha = 1.0 - (-rate * dt_clamped).exp();
            self.current_push_factor =
                lerp_f32(self.current_push_factor, target_push, alpha).clamp(0.0, 1.0);
            if (target_push - self.current_push_factor).abs() < 1e-4 {
                self.current_push_factor = target_push;
            }

            let resolved_len = arm_len - self.current_push_factor * safe_span;
            out.location = out.pivot + dir * resolved_len;
        }

        out
    }
}

// ============================================================================
// Pillar 4: UE 5.9 MassEntity Cache-Aligned SoA Chunks & SignificanceManager
// ============================================================================

/// Default entity capacity per [`MassSoaChunk`] (`1024` entities * 33 bytes = ~33 KiB < 64 KiB).
pub const MASS_CHUNK_DEFAULT_CAPACITY: usize = 1024;

/// Maximum target memory budget per cache-aligned SoA chunk (`64 KiB`).
pub const MASS_CHUNK_MAX_BYTES: usize = 65_536;

/// Cache-friendly fixed-capacity SoA entity chunk processed in contiguous SIMD-friendly slices.
///
/// Mirrors `FMassArchetypeChunk` (`MassArchetypeData.h:169-418`, `MassArchetypeData.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MassSoaChunk {
    /// Maximum entities stored in this chunk.
    pub capacity: usize,
    /// Parallel entity identifiers (`len <= capacity`).
    pub entity_ids: Vec<u64>,
    /// Contiguous `[x, y, z]` world positions.
    pub positions: Vec<[f32; 3]>,
    /// Contiguous `[vx, vy, vz]` linear velocities.
    pub velocities: Vec<[f32; 3]>,
    /// Contiguous LOD / significance bucket byte (`0..=3`).
    pub lods: Vec<u8>,
}

impl Default for MassSoaChunk {
    fn default() -> Self {
        Self::new(MASS_CHUNK_DEFAULT_CAPACITY)
    }
}

impl MassSoaChunk {
    /// Allocates a fixed-capacity SoA chunk pre-reserved up to `capacity`.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            entity_ids: Vec::with_capacity(cap),
            positions: Vec::with_capacity(cap),
            velocities: Vec::with_capacity(cap),
            lods: Vec::with_capacity(cap),
        }
    }

    /// Number of active entities currently stored in this chunk.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns `true` if the chunk contains no entities.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Returns `true` when the chunk has reached its fixed `capacity`.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.positions.len() >= self.capacity
    }

    /// Reserved payload footprint in bytes across all SoA arrays (`entity_ids`, `positions`, `velocities`, `lods`).
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        self.capacity
            * (std::mem::size_of::<u64>()
                + std::mem::size_of::<[f32; 3]>() * 2
                + std::mem::size_of::<u8>())
    }

    /// Appends an entity to this chunk, returning its slot index or `None` if full.
    pub fn push(
        &mut self,
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
        lod: u8,
    ) -> Option<usize> {
        if self.is_full() {
            return None;
        }
        let slot = self.positions.len();
        self.entity_ids.push(entity_id);
        self.positions.push(position);
        self.velocities.push(velocity);
        self.lods.push(lod);
        Some(slot)
    }

    /// `O(1)` swap-remove at `slot_idx`. Returns the `entity_id` that moved into `slot_idx` (if any).
    pub fn swap_remove(&mut self, slot_idx: usize) -> Option<u64> {
        if slot_idx >= self.positions.len() {
            return None;
        }
        let last = self.positions.len() - 1;
        self.entity_ids.swap_remove(slot_idx);
        self.positions.swap_remove(slot_idx);
        self.velocities.swap_remove(slot_idx);
        self.lods.swap_remove(slot_idx);
        if slot_idx < last {
            Some(self.entity_ids[slot_idx])
        } else {
            None
        }
    }

    /// Contiguous SIMD-friendly position integration kernel over all active entities with `lod <= max_lod`.
    /// Returns the number of entities integrated.
    pub fn integrate_slice_dt(&mut self, dt: f32, max_lod: u8) -> usize {
        let len = self
            .positions
            .len()
            .min(self.velocities.len())
            .min(self.lods.len());
        let mut updated = 0_usize;
        for ((pos, vel), &lod) in self.positions[..len]
            .iter_mut()
            .zip(self.velocities[..len].iter())
            .zip(self.lods[..len].iter())
        {
            if lod <= max_lod {
                pos[0] += vel[0] * dt;
                pos[1] += vel[1] * dt;
                pos[2] += vel[2] * dt;
                updated += 1;
            }
        }
        updated
    }
}

/// Chunk + intra-chunk slot coordinate for `O(1)` entity lookup in [`MassChunkArchetype`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct MassChunkLocation {
    /// Index of the owning [`MassSoaChunk`].
    pub chunk_idx: usize,
    /// Slot index inside the chunk.
    pub slot_idx: usize,
}

/// Multi-chunk SoA archetype container managing fixed-capacity [`MassSoaChunk`] pages.
///
/// Mirrors `FMassArchetypeData` (`MassArchetypeData.h:434-620`).
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct MassChunkArchetype {
    /// Capacity per chunk.
    pub chunk_capacity: usize,
    /// Backing SoA chunks.
    pub chunks: Vec<MassSoaChunk>,
    /// Deterministic `entity_id -> chunk/slot` lookup map.
    pub locations: BTreeMap<u64, MassChunkLocation>,
}

impl MassChunkArchetype {
    /// Creates an archetype manager allocating chunks of `chunk_capacity` entities.
    #[must_use]
    pub fn new(chunk_capacity: usize) -> Self {
        Self {
            chunk_capacity: chunk_capacity.max(1),
            chunks: Vec::new(),
            locations: BTreeMap::new(),
        }
    }

    /// Total live entities across all chunks.
    #[must_use]
    pub fn total_entities(&self) -> usize {
        self.locations.len()
    }

    /// Inserts or updates an entity in the first non-full chunk (allocating a new chunk if needed).
    pub fn spawn_or_update(
        &mut self,
        entity_id: u64,
        position: [f32; 3],
        velocity: [f32; 3],
        lod: u8,
    ) -> MassChunkLocation {
        if let Some(&loc) = self.locations.get(&entity_id) {
            let chunk = &mut self.chunks[loc.chunk_idx];
            chunk.positions[loc.slot_idx] = position;
            chunk.velocities[loc.slot_idx] = velocity;
            chunk.lods[loc.slot_idx] = lod;
            return loc;
        }

        let target_chunk = self
            .chunks
            .iter()
            .position(|c| !c.is_full())
            .unwrap_or_else(|| {
                self.chunks.push(MassSoaChunk::new(self.chunk_capacity));
                self.chunks.len() - 1
            });

        let slot_idx = self.chunks[target_chunk]
            .push(entity_id, position, velocity, lod)
            .expect("newly selected/allocated chunk cannot be full");
        let loc = MassChunkLocation {
            chunk_idx: target_chunk,
            slot_idx,
        };
        self.locations.insert(entity_id, loc);
        loc
    }

    /// Despawns `entity_id` in `O(1)` chunk swap-remove time while updating moved slot indices.
    pub fn despawn(&mut self, entity_id: u64) -> bool {
        let Some(loc) = self.locations.remove(&entity_id) else {
            return false;
        };
        if let Some(moved_id) = self.chunks[loc.chunk_idx].swap_remove(loc.slot_idx) {
            self.locations.insert(moved_id, loc);
        }
        true
    }

    /// Reads an entity's current SoA position, velocity, and LOD byte.
    #[must_use]
    pub fn get(&self, entity_id: u64) -> Option<([f32; 3], [f32; 3], u8)> {
        let loc = self.locations.get(&entity_id)?;
        let c = &self.chunks[loc.chunk_idx];
        Some((
            c.positions[loc.slot_idx],
            c.velocities[loc.slot_idx],
            c.lods[loc.slot_idx],
        ))
    }

    /// Synchronizes LOD bytes directly from evaluated [`SignificanceEntry`] results.
    pub fn sync_lods_from_significance(&mut self, entries: &[SignificanceEntry]) {
        for entry in entries {
            if let Some(&loc) = self.locations.get(&entry.entity_id) {
                self.chunks[loc.chunk_idx].lods[loc.slot_idx] = entry.bucket.as_u8();
            }
        }
    }

    /// Integrates all chunks using bucketed tick-rate cadences (`120Hz / 30Hz / 10Hz / Frozen`)
    /// on frame `frame_index` (`120 Hz` base clock), returning total entity integrations performed.
    pub fn integrate_budgeted(&mut self, base_dt: f32, frame_index: u64) -> usize {
        let tick_b1 = SignificanceBucket::Bucket1_30Hz.should_tick_on_frame(frame_index);
        let tick_b2 = SignificanceBucket::Bucket2_10Hz.should_tick_on_frame(frame_index);
        let mut total = 0_usize;

        for chunk in &mut self.chunks {
            let len = chunk
                .positions
                .len()
                .min(chunk.velocities.len())
                .min(chunk.lods.len());
            for ((pos, vel), &lod) in chunk.positions[..len]
                .iter_mut()
                .zip(chunk.velocities[..len].iter())
                .zip(chunk.lods[..len].iter())
            {
                let dt_scale = match lod {
                    0 => 1.0,
                    1 if tick_b1 => 4.0,
                    2 if tick_b2 => 12.0,
                    _ => continue,
                };
                let dt = base_dt * dt_scale;
                pos[0] += vel[0] * dt;
                pos[1] += vel[1] * dt;
                pos[2] += vel[2] * dt;
                total += 1;
            }
        }
        total
    }
}

/// Hard-capped tick-frequency simulation bucket assigned by [`SignificanceBudgetScheduler`].
///
/// Mirrors `EMassLOD` + `TMassLODTickRateController` (`MassLODTypes.h`, `MassLODTickRateController.h`)
/// + `FOrderedBudget` (`OrderedBudget.h`).
#[allow(non_camel_case_types)]
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum SignificanceBucket {
    /// Highest-priority nearby/boss actors ticking every frame (`120 Hz` cadence).
    Bucket0_120Hz = 0,
    /// Midground active actors ticking every 4th frame (`30 Hz` cadence).
    Bucket1_30Hz = 1,
    /// Background crowd actors ticking every 12th frame (`10 Hz` cadence).
    Bucket2_10Hz = 2,
    /// Off-budget / distant actors frozen (`0 Hz` until significance rises).
    #[default]
    Bucket3_Frozen = 3,
}

impl SignificanceBucket {
    /// Numeric bucket index (`0..=3`) stored inside [`MassSoaChunk::lods`].
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Tick cadence divider relative to a 120 Hz base loop (`None` when frozen).
    #[must_use]
    pub const fn frame_interval(self) -> Option<u64> {
        match self {
            Self::Bucket0_120Hz => Some(1),
            Self::Bucket1_30Hz => Some(4),
            Self::Bucket2_10Hz => Some(12),
            Self::Bucket3_Frozen => None,
        }
    }

    /// Returns `true` if entities in this bucket should tick on `frame_index`.
    #[must_use]
    pub const fn should_tick_on_frame(self, frame_index: u64) -> bool {
        match self.frame_interval() {
            Some(interval) => frame_index.is_multiple_of(interval),
            None => false,
        }
    }
}

/// Hard slot caps per tick-rate bucket preventing CPU spikes regardless of crowd density.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct SignificanceBudgetCaps {
    /// Hard maximum entities allowed in [`SignificanceBucket::Bucket0_120Hz`].
    pub bucket0_max: usize,
    /// Hard maximum entities allowed in [`SignificanceBucket::Bucket1_30Hz`].
    pub bucket1_max: usize,
    /// Hard maximum entities allowed in [`SignificanceBucket::Bucket2_10Hz`].
    pub bucket2_max: usize,
}

impl Default for SignificanceBudgetCaps {
    fn default() -> Self {
        Self {
            bucket0_max: 16,
            bucket1_max: 64,
            bucket2_max: 256,
        }
    }
}

/// Per-entity significance descriptor evaluated by [`SignificanceBudgetScheduler`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SignificanceEntry {
    /// Unique entity identifier.
    pub entity_id: u64,
    /// World-space entity position `[x, y, z]`.
    pub position: [f32; 3],
    /// Intrinsic importance weight (e.g., `10.0` boss/player ally, `1.0` ambient NPC).
    pub weight: f32,
    /// Whether the entity is inside the active camera frustum.
    pub in_frustum: bool,
    /// Last computed significance score (`weight / (1 + dist^2) * frustum_boost`).
    pub score: f32,
    /// Last assigned simulation bucket.
    pub bucket: SignificanceBucket,
}

impl SignificanceEntry {
    /// Constructs a new [`SignificanceEntry`] ready for scheduling.
    #[must_use]
    pub const fn new(entity_id: u64, position: [f32; 3], weight: f32, in_frustum: bool) -> Self {
        Self {
            entity_id,
            position,
            weight,
            in_frustum,
            score: 0.0,
            bucket: SignificanceBucket::Bucket3_Frozen,
        }
    }
}

/// Global CPU frame-budget regulator ranking actors by `weight / (1 + dist^2) * frustum_boost`
/// and enforcing strict hard per-bucket slot caps.
///
/// Mirrors `USignificanceManager` (`SignificanceManager.h/.cpp`), `FOrderedBudget` (`OrderedBudget.h`),
/// and `TMassLODCalculator::AdjustDistancesFromCount` (`MassLODCalculator.h`).
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct SignificanceBudgetScheduler {
    /// Strict per-bucket entity caps.
    pub caps: SignificanceBudgetCaps,
    /// Multiplier applied when `entry.in_frustum == true` (default `2.5`).
    pub frustum_boost: f32,
}

impl Default for SignificanceBudgetScheduler {
    fn default() -> Self {
        Self {
            caps: SignificanceBudgetCaps::default(),
            frustum_boost: 2.5,
        }
    }
}

impl SignificanceBudgetScheduler {
    /// Creates a scheduler with explicit hard bucket caps and frustum boost.
    #[must_use]
    pub fn new(caps: SignificanceBudgetCaps, frustum_boost: f32) -> Self {
        Self {
            caps,
            frustum_boost: frustum_boost.max(1.0),
        }
    }

    /// Computes exact significance score for a single entry relative to `observer_pos`.
    #[must_use]
    pub fn compute_score(&self, observer_pos: [f32; 3], entry: &SignificanceEntry) -> f32 {
        let dx = entry.position[0] - observer_pos[0];
        let dy = entry.position[1] - observer_pos[1];
        let dz = entry.position[2] - observer_pos[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let boost = if entry.in_frustum {
            self.frustum_boost
        } else {
            1.0
        };
        (entry.weight.max(0.0) / (1.0 + dist_sq)) * boost
    }

    /// Scores every entry in `entries`, ranks deterministically by `(score desc, entity_id asc)`,
    /// and assigns buckets strictly bounded by `self.caps`. Returns `[count0, count1, count2, count3]`.
    pub fn evaluate_and_assign(
        &self,
        observer_pos: [f32; 3],
        entries: &mut [SignificanceEntry],
    ) -> [usize; 4] {
        for entry in entries.iter_mut() {
            entry.score = self.compute_score(observer_pos, entry);
        }

        let mut ranked: Vec<usize> = (0..entries.len()).collect();
        ranked.sort_by(|&a, &b| {
            entries[b]
                .score
                .total_cmp(&entries[a].score)
                .then_with(|| entries[a].entity_id.cmp(&entries[b].entity_id))
        });

        let c0 = self.caps.bucket0_max;
        let c1 = c0.saturating_add(self.caps.bucket1_max);
        let c2 = c1.saturating_add(self.caps.bucket2_max);

        let mut counts = [0_usize; 4];
        for (rank, &idx) in ranked.iter().enumerate() {
            let bucket = if entries[idx].score <= 0.0 {
                SignificanceBucket::Bucket3_Frozen
            } else if rank < c0 {
                SignificanceBucket::Bucket0_120Hz
            } else if rank < c1 {
                SignificanceBucket::Bucket1_30Hz
            } else if rank < c2 {
                SignificanceBucket::Bucket2_10Hz
            } else {
                SignificanceBucket::Bucket3_Frozen
            };
            entries[idx].bucket = bucket;
            counts[bucket.as_u8() as usize] += 1;
        }
        counts
    }
}

// ============================================================================
// Unit Tests (>= 14)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landmass_min_carve_road_lowers_mountain_without_raising_valley() {
        // Sloped mountain from z=0 (y=0) to z=20 (y=40), with road spline at constant y=12 along x-axis at z=10
        let mut base = Vec::with_capacity(21 * 21);
        for gz in 0..21 {
            let h = (gz as f32) * 2.0; // z=5 => h=10 (valley), z=10 => h=20 (ridge), z=15 => h=30
            for _gx in 0..21 {
                base.push(h);
            }
        }
        let mut comp =
            LandmassHeightfieldCompositor::from_base_heights(21, 21, [0.0, 0.0], 1.0, base);

        let road = LandmassSplineBrush {
            id: "switchback_road".into(),
            enabled: true,
            priority: 10,
            points: vec![[0.0, 12.0, 10.0], [20.0, 12.0, 10.0]],
            closed: false,
            blend_mode: LandmassBrushBlendMode::MinCarveRoad,
            alpha: 1.0,
            half_width: 1.0,
            falloff_width: 6.0,
            falloff_curve: LandmassFalloffCurve::Cosine,
            elevation_offset: 0.0,
            terrace: None,
            curl: None,
        };
        comp.add_or_replace_brush(road);
        comp.recompose();

        // At z=10 (road centerline), mountain ridge was 20 -> carved cleanly down to 12.
        assert!((comp.cell_height(10, 10).unwrap() - 12.0).abs() < 1e-4);
        // At z=5 (within falloff skirt where base height is 10 < 12), MinCarveRoad MUST NOT raise valley!
        assert!((comp.cell_height(10, 5).unwrap() - 10.0).abs() < 1e-4);
        // At z=13 (inside skirt where base height is 26 > 12), partially carved between 12 and 26.
        let h_skirt = comp.cell_height(10, 13).unwrap();
        assert!(h_skirt > 12.0 && h_skirt < 26.0);
    }

    #[test]
    fn landmass_non_destructive_layer_ordering_and_toggle() {
        let mut comp = LandmassHeightfieldCompositor::new(25, 25, [-12.0, -12.0], 1.0, 2.0);

        // Layer priority 10: MaxRaise volcanic ridge up to y=18 along x-axis.
        let ridge = LandmassSplineBrush {
            id: "ridge".into(),
            priority: 10,
            points: vec![[-10.0, 18.0, 0.0], [10.0, 18.0, 0.0]],
            blend_mode: LandmassBrushBlendMode::MaxRaise,
            half_width: 2.0,
            falloff_width: 4.0,
            ..Default::default()
        };
        // Layer priority 20: MinCarveRoad cuts a pass at y=8 across the ridge along z-axis.
        let pass = LandmassSplineBrush {
            id: "pass".into(),
            priority: 20,
            points: vec![[0.0, 8.0, -10.0], [0.0, 8.0, 10.0]],
            blend_mode: LandmassBrushBlendMode::MinCarveRoad,
            half_width: 1.5,
            falloff_width: 3.0,
            ..Default::default()
        };

        comp.add_or_replace_brush(pass); // intentionally inserted out of priority order
        comp.add_or_replace_brush(ridge);
        comp.recompose();

        // At intersection (0, 0): ridge raises to 18 first, then pass (prio 20) carves down to 8.
        let h_intersect = comp.sample_height_bilinear(0.0, 0.0);
        assert!((h_intersect - 8.0).abs() < 1e-3, "got {h_intersect}");

        // Flip priorities so ridge (prio 30) runs AFTER pass (prio 20) -> ridge raises back to 18!
        assert!(comp.set_brush_priority("ridge", 30));
        comp.recompose();
        let h_reordered = comp.sample_height_bilinear(0.0, 0.0);
        assert!((h_reordered - 18.0).abs() < 1e-3, "got {h_reordered}");

        // Disable both brushes -> base terrain (2.0) is restored bit-for-bit!
        comp.set_brush_enabled("ridge", false);
        comp.set_brush_enabled("pass", false);
        comp.recompose();
        assert_eq!(comp.composed_heights(), comp.base_heights());
    }

    #[test]
    fn landmass_closed_plateau_terracing_and_curl_noise_determinism() {
        let mut comp_a = LandmassHeightfieldCompositor::new(32, 32, [-16.0, -16.0], 1.0, 0.0);
        let plateau = LandmassSplineBrush {
            id: "volcano".into(),
            enabled: true,
            priority: 1,
            points: vec![
                [-4.0, 20.0, -4.0],
                [4.0, 20.0, -4.0],
                [4.0, 20.0, 4.0],
                [-4.0, 20.0, 4.0],
            ],
            closed: true,
            blend_mode: LandmassBrushBlendMode::AlphaLerp,
            alpha: 1.0,
            half_width: 1.5,
            falloff_width: 10.0,
            falloff_curve: LandmassFalloffCurve::SmoothStep,
            elevation_offset: 0.0,
            terrace: Some(LandmassTerraceSettings {
                alpha: 1.0,
                step_height: 5.0,
                smoothness: 0.0,
            }),
            curl: Some(LandmassCurlSettings {
                amplitude: 2.5,
                frequency: 0.12,
                octaves: 3,
                seed: 777,
            }),
        };
        let mut comp_b = comp_a.clone();
        comp_a.add_or_replace_brush(plateau.clone());
        comp_b.add_or_replace_brush(plateau);
        comp_a.recompose();
        comp_b.recompose();

        // Bit-exact deterministic curl + terracing
        assert_eq!(comp_a.composed_heights(), comp_b.composed_heights());
        // Plateau crest reaches 20.0 (a multiple of step_height = 5.0)
        assert!((comp_a.sample_height_bilinear(4.0, 0.0) - 20.0).abs() < 1e-3);
        // Mid-skirt points snap cleanly onto terrace steps (multiples of 5.0)
        let h_skirt = comp_a.sample_height_bilinear(10.0, 0.0);
        assert!(h_skirt > 0.0 && h_skirt < 20.0);
        assert!((h_skirt % 5.0).abs() < 1e-3 || (5.0 - (h_skirt % 5.0)).abs() < 1e-3);
    }

    #[test]
    fn day_sequence_24h_wrap_continuity() {
        let track = DaySequenceCurveTrack::from_keyframes(
            vec![
                DaySequenceKeyframe {
                    time_hours: 0.0,
                    value: 10.0,
                },
                DaySequenceKeyframe {
                    time_hours: 6.0,
                    value: 100.0,
                },
                DaySequenceKeyframe {
                    time_hours: 12.0,
                    value: 1000.0,
                },
                DaySequenceKeyframe {
                    time_hours: 18.0,
                    value: 200.0,
                },
            ],
            DaySequenceInterpMode::CubicSmooth,
        );

        let v0 = track.eval(0.0);
        let v24 = track.eval(24.0);
        let v48 = track.eval(48.0);
        let v_neg24 = track.eval(-24.0);
        assert_eq!(v0.to_bits(), v24.to_bits());
        assert_eq!(v0.to_bits(), v48.to_bits());
        assert_eq!(v0.to_bits(), v_neg24.to_bits());

        // Continuous approach from 23.999 toward 0.0/24.0
        let v_near = track.eval(23.999);
        assert!((v_near - v0).abs() < 0.05, "v_near={v_near}, v0={v0}");

        // Director step across midnight maintains wrap continuity
        let mut dir = DaySequenceDirector::standard_24h_cycle(0.0);
        let s_zero = dir.evaluate(Vec3::ZERO);
        let s_24 = dir.evaluate_at_time(24.0, Vec3::ZERO);
        assert_eq!(
            s_zero.directional_lux.to_bits(),
            s_24.directional_lux.to_bits()
        );
        assert_eq!(s_zero.sun_pitch_deg.to_bits(), s_24.sun_pitch_deg.to_bits());

        dir.set_time_hours(23.9);
        dir.time_scale_hours_per_sec = 1.0;
        dir.step(0.2); // wraps to 0.1
        assert!((dir.time_hours - 0.1).abs() < 1e-5);
    }

    #[test]
    fn day_sequence_cave_volume_sdf_fade_and_outdoor_restore() {
        let mut dir = DaySequenceDirector::standard_24h_cycle(12.0); // bright noon outdoors
        let mut cave = DaySequenceModifierVolume::new(
            "dark_cavern",
            100,
            DaySequenceVolumeShape::Box {
                center: Vec3::new(0.0, 0.0, 0.0),
                half_extents: Vec3::new(10.0, 10.0, 10.0),
            },
            4.0,
        );
        cave.directional_lux = Some(0.1);
        cave.fog_density = Some(0.25);
        cave.sky_tint = Some([0.02, 0.03, 0.05]);
        cave.star_visibility = Some(0.0);
        dir.add_or_replace_volume(cave);

        // Outside volume (x=12): exact outdoor noon lighting, active_volume_ids empty.
        let outdoor = dir.evaluate(Vec3::new(12.0, 0.0, 0.0));
        assert!(outdoor.directional_lux > 90_000.0);
        assert!(outdoor.active_volume_ids.is_empty());

        // Inside blend margin (x=8 -> sdf=-2, half of blend_distance=4 -> weight=0.5).
        let mid_fade = dir.evaluate(Vec3::new(8.0, 0.0, 0.0));
        assert!(mid_fade.directional_lux > 1_000.0 && mid_fade.directional_lux < 60_000.0);
        assert!(mid_fade.fog_density > outdoor.fog_density && mid_fade.fog_density < 0.25);
        assert_eq!(mid_fade.active_volume_ids, vec!["dark_cavern"]);

        // Deep inside cavern (x=0 -> sdf=-10 <= -4 -> weight=1.0).
        let deep_cave = dir.evaluate(Vec3::ZERO);
        assert!((deep_cave.directional_lux - 0.1).abs() < 1e-4);
        assert!((deep_cave.fog_density - 0.25).abs() < 1e-5);

        // Exiting back outside restores exact outdoor values!
        let exited = dir.evaluate(Vec3::new(15.0, 0.0, 0.0));
        assert_eq!(
            exited.directional_lux.to_bits(),
            outdoor.directional_lux.to_bits()
        );
        assert_eq!(exited.fog_density.to_bits(), outdoor.fog_density.to_bits());
    }

    #[test]
    fn day_sequence_volume_priority_and_local_fixed_time() {
        let mut dir = DaySequenceDirector::standard_24h_cycle(12.0);

        let mut storm = DaySequenceModifierVolume::new(
            "boss_storm",
            10,
            DaySequenceVolumeShape::Sphere {
                center: Vec3::ZERO,
                radius: 50.0,
            },
            0.0,
        );
        storm.fog_density = Some(0.12);
        storm.directional_lux = Some(2_500.0);

        let mut eclipse_sanctum = DaySequenceModifierVolume::new(
            "eclipse_altar",
            50,
            DaySequenceVolumeShape::Sphere {
                center: Vec3::ZERO,
                radius: 15.0,
            },
            0.0,
        );
        eclipse_sanctum.time_override_hours = Some(0.0); // force midnight curve evaluation
        eclipse_sanctum.fog_density = Some(0.40);
        eclipse_sanctum.star_visibility = Some(1.0);

        dir.add_or_replace_volume(eclipse_sanctum);
        dir.add_or_replace_volume(storm);

        // At r=30 (only storm active)
        let in_storm = dir.evaluate(Vec3::new(30.0, 0.0, 0.0));
        assert!((in_storm.fog_density - 0.12).abs() < 1e-5);
        assert!((in_storm.effective_time_hours - 12.0).abs() < 1e-5);

        // At r=5 (both active; eclipse_altar prio 50 wins on fog & time, while storm lux is inherited if unset -> wait: eclipse didn't override directional_lux, so storm's 2500 lux persists!)
        let in_altar = dir.evaluate(Vec3::new(5.0, 0.0, 0.0));
        assert!((in_altar.fog_density - 0.40).abs() < 1e-5);
        assert!((in_altar.effective_time_hours - 0.0).abs() < 1e-5);
        assert!((in_altar.star_visibility - 1.0).abs() < 1e-5);
        assert!((in_altar.directional_lux - 2_500.0).abs() < 1e-4);
    }

    #[test]
    fn gameplay_camera_deadzone_zero_jitter_and_soft_reframe() {
        let mut framer = CameraDeadzoneFramer {
            ideal_screen_pos: Vec2::new(0.5, 0.5),
            deadzone_half_extents: Vec2::new(0.10, 0.10),
            softzone_half_extents: Vec2::new(0.30, 0.25),
            reframe_damping: 10.0,
            aspect_ratio: 1.0,
            ..Default::default()
        };
        let mut pose = GameplayCameraPose {
            location: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            fov_deg: 90.0,
            ..Default::default()
        };
        let initial_rot = pose.rotation;

        // Micro-jitter inside deadzone: target shifts +-0.5m at z=-10 (ndc +-0.05 -> screen 0.475..0.525)
        for step in 0..20 {
            let jitter_x = if step % 2 == 0 { 0.5 } else { -0.5 };
            let jitter_y = if step % 3 == 0 { 0.4 } else { -0.4 };
            framer.apply_to_pose(&mut pose, Vec3::new(jitter_x, jitter_y, -10.0), 1.0 / 60.0);
            assert_eq!(framer.last_zone_state, CameraDeadzoneZoneState::InDeadZone);
            assert_eq!(pose.rotation, initial_rot);
        }

        // Move target outside deadzone into softzone (x=+3.5 at z=-10 -> ndc_x=+0.35 -> sx=0.675 in (0.60, 0.80])
        framer.apply_to_pose(&mut pose, Vec3::new(3.5, 0.0, -10.0), 1.0 / 60.0);
        assert_eq!(framer.last_zone_state, CameraDeadzoneZoneState::InSoftZone);
        assert!(
            pose.forward().x > 0.0,
            "camera should smoothly pan right (+X)"
        );

        // Hard jump far outside softzone (sx > 0.80) -> immediate hardzone clamp!
        let mut pose_hard = GameplayCameraPose {
            location: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            fov_deg: 90.0,
            ..Default::default()
        };
        framer.apply_to_pose(&mut pose_hard, Vec3::new(9.0, 0.0, -10.0), 1.0 / 60.0);
        assert_eq!(framer.last_zone_state, CameraDeadzoneZoneState::InHardZone);
        assert!(pose_hard.forward().x > 0.1);
    }

    #[test]
    fn gameplay_camera_blend_modes_and_pruning() {
        let pose_a = GameplayCameraPose {
            location: Vec3::new(0.0, 2.0, 10.0),
            fov_deg: 60.0,
            ..Default::default()
        };
        let pose_b = GameplayCameraPose {
            location: Vec3::new(10.0, 4.0, 10.0),
            fov_deg: 75.0,
            ..Default::default()
        };

        // SmoothStep half-way transition
        let mut stack_smooth = GameplayCameraStack::with_base_rig("explore", pose_a);
        stack_smooth.push_rig(GameplayCameraStackEntry::new(
            "aim",
            pose_b,
            CameraBlendMode::SmoothStep,
            1.0,
        ));
        let mid = stack_smooth.evaluate(0.5, None, |_, _, _, _| None);
        assert!((mid.location.x - 5.0).abs() < 1e-4);
        assert!((mid.fov_deg - 67.5).abs() < 1e-4);

        // Complete transition prunes old rig
        let end = stack_smooth.evaluate(0.5, None, |_, _, _, _| None);
        assert!((end.location.x - 10.0).abs() < 1e-4);
        assert_eq!(stack_smooth.entries.len(), 1);
        assert_eq!(stack_smooth.entries[0].rig_id, "aim");

        // SpringDamped converges smoothly without overshoot
        let mut stack_spring = GameplayCameraStack::with_base_rig("explore", pose_a);
        stack_spring.push_rig(GameplayCameraStackEntry::new(
            "dash",
            pose_b,
            CameraBlendMode::SpringDamped { angular_freq: 14.0 },
            0.0,
        ));
        let mut prev_x = 0.0;
        for _ in 0..120 {
            let p = stack_spring.evaluate(1.0 / 60.0, None, |_, _, _, _| None);
            assert!(p.location.x >= prev_x - 1e-4);
            assert!(p.location.x <= 10.0 + 1e-4);
            prev_x = p.location.x;
        }
        assert!((prev_x - 10.0).abs() < 1e-3);
    }

    #[test]
    fn gameplay_camera_occlusion_fast_in_slow_out_preserves_fov() {
        let base_pose = GameplayCameraPose {
            location: Vec3::new(0.0, 2.0, 10.0),
            pivot: Vec3::new(0.0, 2.0, 0.0),
            fov_deg: 72.5,
            ..Default::default()
        };
        let mut stack = GameplayCameraStack::with_base_rig("orbit", base_pose);
        stack.occlusion = GameplayCameraOcclusionConfig {
            probe_radius: 0.25,
            min_distance: 0.5,
            push_in_speed: 40.0,
            pull_out_speed: 2.0,
        };

        // 1. Obstruction hits at distance 3.0m (allowed = 2.75m, down from 10.0m) -> fast-in pull-in
        let p_in = stack.evaluate(0.05, None, |_, _, _, _| Some(3.0));
        assert!(
            (p_in.fov_deg - 72.5).abs() < 1e-6,
            "FOV must remain invariant!"
        );
        let dist_after_push = p_in.location.distance(p_in.pivot);
        assert!(
            dist_after_push < 4.5,
            "fast-in should pull close rapidly, got {dist_after_push}"
        );

        // 2. Obstruction clears -> slow-out recovery over same dt=0.05s moves much less per step
        let p_out_1 = stack.evaluate(0.05, None, |_, _, _, _| None);
        let dist_recover_1 = p_out_1.location.distance(p_out_1.pivot);
        assert!((p_out_1.fov_deg - 72.5).abs() < 1e-6);
        let push_delta = 10.0 - dist_after_push;
        let pull_delta = dist_recover_1 - dist_after_push;
        assert!(
            pull_delta > 0.0 && pull_delta < push_delta * 0.25,
            "slow-out ({pull_delta}) must recover much slower than fast-in ({push_delta})"
        );

        // 3. Eventually recovers to full 10.0m unobstructed length
        let mut final_p = p_out_1;
        for _ in 0..300 {
            final_p = stack.evaluate(1.0 / 60.0, None, |_, _, _, _| None);
        }
        assert!((final_p.location.distance(final_p.pivot) - 10.0).abs() < 1e-2);
        assert!((final_p.fov_deg - 72.5).abs() < 1e-6);
    }

    #[test]
    fn trauma_perlin_shake_quadratic_scaling_determinism_and_decay() {
        let mut shake_a = TraumaPerlinShake::default();
        let mut shake_b = TraumaPerlinShake::default();

        shake_a.add_trauma(0.4);
        shake_b.add_trauma(0.8);
        let sample_half = shake_a.step(0.016);
        let sample_full = shake_b.step(0.016);

        // Quadratic trauma^2 ratio: (0.8 / 0.4)^2 == 4.0
        assert!(sample_full.offset.length() > 1e-4);
        let ratio = sample_full.roll_rad.abs() / sample_half.roll_rad.abs().max(1e-9);
        assert!(
            (ratio - 4.0).abs() < 1e-4,
            "expected trauma^2 ratio 4.0, got {ratio}"
        );

        // Replay determinism
        let mut replay = TraumaPerlinShake::default();
        replay.add_trauma(0.8);
        let sample_replay = replay.step(0.016);
        assert_eq!(sample_full, sample_replay);

        // Linear decay reaches exact 0.0
        for _ in 0..120 {
            replay.step(1.0 / 60.0);
        }
        assert_eq!(replay.trauma, 0.0);
        let calm = replay.step(1.0 / 60.0);
        assert_eq!(calm, TraumaPerlinSample::default());
    }

    #[test]
    fn mass_soa_chunk_cache_footprint_and_contiguous_integration() {
        let chunk = MassSoaChunk::default();
        assert!(
            chunk.byte_footprint() <= MASS_CHUNK_MAX_BYTES,
            "default chunk must stay <= 64 KiB cache budget, got {}",
            chunk.byte_footprint()
        );

        let mut archetype = MassChunkArchetype::new(4);
        for i in 0..10_u64 {
            archetype.spawn_or_update(i, [i as f32, 0.0, 0.0], [2.0, 0.0, 0.0], (i % 4) as u8);
        }
        // 10 entities across capacity-4 chunks -> 3 chunks (4, 4, 2)
        assert_eq!(archetype.chunks.len(), 3);
        assert_eq!(archetype.total_entities(), 10);

        // Swap-remove entity 1 from chunk 0 updates moved entity's location cleanly
        assert!(archetype.despawn(1));
        assert!(!archetype.despawn(1));
        assert_eq!(archetype.total_entities(), 9);
        assert!(archetype.get(3).is_some());

        // Frame 1: only Bucket0 (lod == 0) ticks (1 % 4 != 0, 1 % 12 != 0)
        let updated_f1 = archetype.integrate_budgeted(0.5, 1);
        assert_eq!(updated_f1, 3); // entities 0, 4, 8 have lod == 0
        assert!((archetype.get(0).unwrap().0[0] - 1.0).abs() < 1e-5);
        assert!((archetype.get(2).unwrap().0[0] - 2.0).abs() < 1e-5); // lod 2 untouched on frame 1

        // Frame 12: Bucket0, Bucket1, Bucket2 all tick; Bucket3 (lod == 3) remains frozen!
        let updated_f12 = archetype.integrate_budgeted(0.5, 12);
        assert_eq!(updated_f12, 7); // lod 0 (3) + lod 1 (2 after despawn) + lod 2 (2) = 7
        assert!((archetype.get(3).unwrap().0[0] - 3.0).abs() < 1e-5); // lod 3 still frozen
    }

    #[test]
    fn significance_budget_scheduler_strict_caps_under_1000_entity_overload() {
        let scheduler = SignificanceBudgetScheduler::default(); // caps: 16 / 64 / 256 / remainder
        let mut entries = Vec::with_capacity(1000);
        for i in 0..1000_u64 {
            // All 1,000 rush right near camera [0, 0, 0]
            let dist = 1.0 + (i as f32) * 0.05;
            entries.push(SignificanceEntry::new(i, [dist, 0.0, 0.0], 1.0, true));
        }

        let counts = scheduler.evaluate_and_assign([0.0, 0.0, 0.0], &mut entries);
        assert_eq!(counts[0], 16, "Bucket0_120Hz must be capped at 16");
        assert_eq!(counts[1], 64, "Bucket1_30Hz must be capped at 64");
        assert_eq!(counts[2], 256, "Bucket2_10Hz must be capped at 256");
        assert_eq!(counts[3], 664, "Bucket3_Frozen must absorb remaining 664");
        assert_eq!(counts.iter().sum::<usize>(), 1000);

        // Closest 16 must win Bucket0_120Hz
        for e in &entries[0..16] {
            assert_eq!(e.bucket, SignificanceBucket::Bucket0_120Hz);
        }
        // Furthest must land in Bucket3_Frozen
        assert_eq!(entries[999].bucket, SignificanceBucket::Bucket3_Frozen);
    }

    #[test]
    fn significance_frustum_boost_and_boss_weight_promote_into_bucket0() {
        let scheduler = SignificanceBudgetScheduler::new(
            SignificanceBudgetCaps {
                bucket0_max: 2,
                bucket1_max: 2,
                bucket2_max: 2,
            },
            3.0,
        );

        let mut entries = vec![
            // Behind camera (out of frustum) at 2m, weight 1.0 -> score = 1 / 5 = 0.2
            SignificanceEntry::new(1, [0.0, 0.0, 2.0], 1.0, false),
            // In frustum at 2m, weight 1.0 -> score = (1 / 5) * 3.0 = 0.6
            SignificanceEntry::new(2, [0.0, 0.0, -2.0], 1.0, true),
            // Elite boss in frustum at 5m, weight 50.0 -> score = (50 / 26) * 3.0 = 5.769
            SignificanceEntry::new(3, [0.0, 0.0, -5.0], 50.0, true),
            // Distant grunt
            SignificanceEntry::new(4, [0.0, 0.0, -40.0], 1.0, true),
        ];

        let counts = scheduler.evaluate_and_assign([0.0, 0.0, 0.0], &mut entries);
        assert_eq!(counts, [2, 2, 0, 0]);
        assert_eq!(entries[2].bucket, SignificanceBucket::Bucket0_120Hz); // boss
        assert_eq!(entries[1].bucket, SignificanceBucket::Bucket0_120Hz); // in-frustum close NPC
        assert_eq!(entries[0].bucket, SignificanceBucket::Bucket1_30Hz); // out-of-frustum close NPC
        assert_eq!(entries[3].bucket, SignificanceBucket::Bucket1_30Hz);
    }

    #[test]
    fn significance_syncs_mass_soa_chunk_lods() {
        let scheduler = SignificanceBudgetScheduler::new(
            SignificanceBudgetCaps {
                bucket0_max: 1,
                bucket1_max: 1,
                bucket2_max: 1,
            },
            2.0,
        );
        let mut archetype = MassChunkArchetype::new(8);
        let mut entries = vec![
            SignificanceEntry::new(10, [1.0, 0.0, 0.0], 1.0, true),
            SignificanceEntry::new(20, [5.0, 0.0, 0.0], 1.0, true),
            SignificanceEntry::new(30, [15.0, 0.0, 0.0], 1.0, true),
            SignificanceEntry::new(40, [40.0, 0.0, 0.0], 1.0, true),
        ];
        for e in &entries {
            archetype.spawn_or_update(e.entity_id, e.position, [1.0, 0.0, 0.0], 3);
        }

        scheduler.evaluate_and_assign([0.0, 0.0, 0.0], &mut entries);
        archetype.sync_lods_from_significance(&entries);

        assert_eq!(archetype.get(10).unwrap().2, 0);
        assert_eq!(archetype.get(20).unwrap().2, 1);
        assert_eq!(archetype.get(30).unwrap().2, 2);
        assert_eq!(archetype.get(40).unwrap().2, 3);
    }

    #[test]
    fn landmass_additive_and_alpha_lerp_profiles() {
        let mut comp = LandmassHeightfieldCompositor::new(11, 11, [0.0, 0.0], 1.0, 5.0);
        let add_mound = LandmassSplineBrush {
            id: "mound".into(),
            priority: 1,
            points: vec![[5.0, 10.0, 5.0]],
            blend_mode: LandmassBrushBlendMode::Additive,
            half_width: 0.5,
            falloff_width: 3.0,
            falloff_curve: LandmassFalloffCurve::Linear,
            ..Default::default()
        };
        comp.add_or_replace_brush(add_mound);
        comp.recompose();

        // At center (5, 5): 5 + 10 * 1 = 15
        assert!((comp.cell_height(5, 5).unwrap() - 15.0).abs() < 1e-4);
        // Outside radius (> 3.5m): untouched at 5.0
        assert!((comp.cell_height(0, 0).unwrap() - 5.0).abs() < 1e-4);
    }

    #[test]
    fn cubic_in_out_camera_blend_and_shake_overlay() {
        let pose_a = GameplayCameraPose {
            location: Vec3::new(0.0, 1.0, 5.0),
            pivot: Vec3::new(0.0, 1.0, 0.0),
            fov_deg: 60.0,
            ..Default::default()
        };
        let pose_b = GameplayCameraPose {
            location: Vec3::new(0.0, 5.0, 5.0),
            pivot: Vec3::new(0.0, 5.0, 0.0),
            fov_deg: 90.0,
            ..Default::default()
        };
        let mut stack = GameplayCameraStack::with_base_rig("a", pose_a);
        stack.push_rig(GameplayCameraStackEntry::new(
            "b",
            pose_b,
            CameraBlendMode::CubicInOut,
            1.0,
        ));
        stack.shake.add_trauma(0.5);

        let p = stack.evaluate(0.25, None, |_, _, _, _| None);
        // CubicInOut(0.25) = 4 * (0.25)^3 = 0.0625 -> y near 1.25 + shake offset, fov near 61.875
        assert!((p.fov_deg - 61.875).abs() < 1e-3);
        assert!(
            p.rotation != Quat::IDENTITY,
            "active trauma must perturb camera rotation"
        );
    }
}
