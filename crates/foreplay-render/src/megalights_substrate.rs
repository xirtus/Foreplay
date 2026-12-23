// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 `MegaLights` Stochastic Direct Lighting & `Substrate` Composable BSDF Engine.
//!
//! Clean-room Rust + WGSL implementation of Unreal Engine 5.9's two flagship rendering systems:
//!
//! 1. **`MegaLights` Stochastic Direct Lighting (`#001–#004`):**
//!    - [`MegaLightKind`] (`Point`, `Spot`, `RectArea`, `EmissiveTriangle`) & [`MegaLightSource`]
//!      with UE smooth range windowing `(1 - (d / r)^4)^2` and bounded solid-angle form factors.
//!    - [`MegaLightReservoir`]: streaming Weighted Reservoir Sampling (WRS) and ReSTIR-DI RIS
//!      resampling yielding unbiased `O(1)` per-pixel light selection.
//!    - [`LightPowerDeltaTracker`]: per-light luminance and world-position delta tracking that
//!      selectively rescales or invalidates **only** reservoirs bound to changing/moving lights.
//!    - [`resolve_hybrid_visibility`] & [`denoise_megalights_bilateral_3x3`]: screen-space HZB
//!      early-out + hardware ray-trace fallback paired with a depth/normal/albedo edge-stopping
//!      variance-guided 3×3 bilateral denoiser, plus [`MegaLightsTileComplexity`] heatmap telemetry.
//!
//! 2. **`Substrate` Composable BSDF Slab Graph (`#005–#008`):**
//!    - [`SubstrateSlabKind`] covering 7 physical closures (`StandardDfgPbr`, `ClearCoatSlab`,
//!      `SheenFuzzSlab`, `DualLobeSkinSss`, `ThinFilmIridescence`, `RoughRefractionGlass`,
//!      `StochasticMicrofacetGlint`).
//!    - [`SubstrateOperator`] (`Slab`, `HorizontalMix`, `VerticalLayer`) enforcing strict vertical
//!      Fresnel + Beer-Lambert transmittance attenuation `(1 - F_top) * T_top` so total reflected +
//!      transmitted energy never exceeds `1.0`.
//!    - [`SubstrateMaterialGraph::compile_and_simplify`]: dead-branch pruning, compatible
//!      `HorizontalMix` PBR slab merging, mobile/WebGPU closure budget enforcement, packed GPU
//!      headers, and exact `bytes_per_pixel` G-buffer cost calculation.
//!    - [`MEGALIGHTS_SUBSTRATE_WGSL`]: complete `wgpu`/Naga-validated WGSL compute kernels.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_1_SQRT_2, PI};

use bevy_math::{Vec2, Vec3};

mod serde_vec2 {
    use bevy_math::Vec2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec2, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec2, D::Error> {
        let [x, y] = <[f32; 2]>::deserialize(d)?;
        Ok(Vec2::new(x, y))
    }
}

mod serde_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(d)?;
        Ok(Vec3::new(x, y, z))
    }
}

const LUMA_WEIGHTS: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);
const MIN_GGX_ROUGHNESS: f32 = 0.02;
const MIN_FUZZ_ROUGHNESS: f32 = 0.02;

#[inline]
fn luminance(rgb: Vec3) -> f32 {
    rgb.max(Vec3::ZERO).dot(LUMA_WEIGHTS)
}

#[inline]
fn safe_normalize(v: Vec3, fallback: Vec3) -> Vec3 {
    let len_sq = v.length_squared();
    if len_sq.is_finite() && len_sq > 1e-10 {
        v / len_sq.sqrt()
    } else {
        fallback
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn schlick_fresnel_vec3(f0: Vec3, v_dot_h: f32) -> Vec3 {
    let m = (1.0 - v_dot_h.clamp(0.0, 1.0)).powi(5);
    f0 + (Vec3::ONE - f0) * m
}

#[inline]
fn schlick_fresnel_scalar(f0: f32, v_dot_h: f32) -> f32 {
    let m = (1.0 - v_dot_h.clamp(0.0, 1.0)).powi(5);
    f0 + (1.0 - f0) * m
}

#[inline]
fn ior_to_f0(ior: f32) -> f32 {
    let n = ior.max(1.0);
    let r = (n - 1.0) / (n + 1.0);
    (r * r).clamp(0.0, 1.0)
}

#[inline]
fn ggx_ndf(alpha: f32, n_dot_h: f32) -> f32 {
    let a2 = (alpha * alpha).max(1e-8);
    let nh = n_dot_h.clamp(0.0, 1.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d).max(1e-8)
}

#[inline]
fn smith_joint_ggx_vis(alpha: f32, n_dot_v: f32, n_dot_l: f32) -> f32 {
    let a2 = (alpha * alpha).max(1e-8);
    let nv = n_dot_v.clamp(1e-4, 1.0);
    let nl = n_dot_l.clamp(1e-4, 1.0);
    let lambda_v = nl * (nv * nv * (1.0 - a2) + a2).sqrt();
    let lambda_l = nv * (nl * nl * (1.0 - a2) + a2).sqrt();
    0.5 / (lambda_v + lambda_l).max(1e-5)
}

/// Analytic GGX directional specular albedo fit `(scale, bias)` such that
/// `E(NoV, roughness, F0) = F0 * scale + bias` satisfies `0 <= E <= 1` for all `F0 in [0, 1]`.
#[inline]
fn ggx_directional_albedo_scale_bias(n_dot_v: f32, roughness: f32) -> (f32, f32) {
    let r = roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
    let nov = n_dot_v.clamp(0.0, 1.0);
    // Analytic Karis/Lazarov BRDF LUT polynomial approximation.
    let c0 = [-1.0_f32, -0.0275, -0.572, 0.022];
    let c1 = [1.0_f32, 0.0425, 1.04, -0.04];
    let rx = r * c0[0] + c1[0];
    let ry = r * c0[1] + c1[1];
    let rz = r * c0[2] + c1[2];
    let rw = r * c0[3] + c1[3];
    let a004 = (rx * rx).min((-9.28 * nov).exp2()) * rx + ry;
    let scale = (-1.04 * a004 + rz).clamp(0.0, 1.0);
    let bias = (1.04 * a004 + rw).clamp(0.0, 1.0);
    // Ensure strict convex bound `scale + bias <= 1.0` so `F0 = 1.0` never exceeds 1.0.
    let sum = scale + bias;
    if sum > 1.0 {
        (scale / sum, bias / sum)
    } else {
        (scale, bias)
    }
}

#[inline]
fn ggx_directional_albedo_rgb(n_dot_v: f32, roughness: f32, f0: Vec3) -> Vec3 {
    let (scale, bias) = ggx_directional_albedo_scale_bias(n_dot_v, roughness);
    (f0.clamp(Vec3::ZERO, Vec3::ONE) * scale + Vec3::splat(bias)).clamp(Vec3::ZERO, Vec3::ONE)
}

#[inline]
fn ggx_directional_albedo_scalar(n_dot_v: f32, roughness: f32, f0: f32) -> f32 {
    let (scale, bias) = ggx_directional_albedo_scale_bias(n_dot_v, roughness);
    (f0.clamp(0.0, 1.0) * scale + bias).clamp(0.0, 1.0)
}

#[inline]
fn build_tangent_basis(normal: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = safe_normalize(normal, Vec3::Y);
    let up = if n.y.abs() < 0.999 { Vec3::Y } else { Vec3::X };
    let tangent = safe_normalize(up.cross(n), Vec3::X);
    let bitangent = safe_normalize(n.cross(tangent), Vec3::Z);
    (tangent, bitangent, n)
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x = (x ^ 61) ^ (x >> 16);
    x = x.wrapping_add(x << 3);
    x ^= x >> 4;
    x = x.wrapping_mul(0x27d4_eb2d);
    x ^ (x >> 15)
}

#[inline]
fn hash_cell_u01(cx: i32, cy: i32, level: u32, salt: u32) -> f32 {
    let h = hash_u32(
        (cx as u32).wrapping_mul(7385_6093)
            ^ (cy as u32).wrapping_mul(1934_9663)
            ^ level.wrapping_mul(8349_2791)
            ^ salt.wrapping_mul(2654_435761),
    );
    ((h >> 8) as f32) * (1.0 / 16_777_216.0)
}

// ============================================================================
// Part 1: UE 5.9 MegaLights Stochastic Direct Lighting (#001–#004)
// ============================================================================

/// Light emitter geometry classification for `MegaLights` stochastic direct lighting (`#001`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MegaLightKind {
    /// Omnidirectional punctual point light.
    Point,
    /// Cone-attenuated spotlight oriented along `dir`.
    Spot {
        #[serde(with = "serde_vec3")]
        dir: Vec3,
        cos_inner: f32,
        cos_outer: f32,
    },
    /// Rectangular area emitter centered at `position`.
    RectArea {
        #[serde(with = "serde_vec3")]
        normal: Vec3,
        #[serde(with = "serde_vec3")]
        tangent: Vec3,
        #[serde(with = "serde_vec2")]
        half_extents: Vec2,
    },
    /// Emissive mesh triangle in world space.
    EmissiveTriangle {
        #[serde(with = "serde_vec3")]
        v0: Vec3,
        #[serde(with = "serde_vec3")]
        v1: Vec3,
        #[serde(with = "serde_vec3")]
        v2: Vec3,
    },
}

/// Dynamic light source consumed by `MegaLights` reservoir sampling and power-delta tracking.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MegaLightSource {
    pub id: u32,
    #[serde(with = "serde_vec3")]
    pub position: Vec3,
    #[serde(with = "serde_vec3")]
    pub radiance_rgb: Vec3,
    pub radius: f32,
    pub kind: MegaLightKind,
}

impl MegaLightSource {
    /// Effective world-space sampling centroid for this light.
    #[must_use]
    pub fn effective_position(&self) -> Vec3 {
        match self.kind {
            MegaLightKind::EmissiveTriangle { v0, v1, v2 } => (v0 + v1 + v2) * (1.0 / 3.0),
            _ => self.position,
        }
    }
}

/// Evaluate the unshadowed diffuse/Lambertian RGB contribution `(L_i * G / pi)` of `light`
/// at `shading_pos` with `shading_normal`.
///
/// Mirrors UE 5.9 `GetLocalLightTargetPDF` (`MegaLightsLightTargetPDF.ush`) with UE range
/// windowing `(1 - (d / r)^4)^2`, horizon clamping `max(N·L, 0)`, smooth spot cone falloff,
/// and bounded solid-angle form factors for `RectArea` and `EmissiveTriangle`.
#[must_use]
pub fn evaluate_unshadowed_contribution_rgb(
    light: &MegaLightSource,
    shading_pos: Vec3,
    shading_normal: Vec3,
) -> Vec3 {
    let n = safe_normalize(shading_normal, Vec3::Y);
    let light_pos = light.effective_position();
    let to_light = light_pos - shading_pos;
    let d2 = to_light.length_squared();
    if !d2.is_finite() || d2 <= 1e-8 {
        return Vec3::ZERO;
    }
    let d = d2.sqrt();
    let radius = light.radius.max(1e-4);
    if d >= radius {
        return Vec3::ZERO;
    }

    let l_dir = to_light / d;
    let n_dot_l = n.dot(l_dir).max(0.0);
    if n_dot_l <= 0.0 {
        return Vec3::ZERO;
    }

    // UE4/UE5 smooth distance windowing `(1 - (d / radius)^4)^2`.
    let ratio = (d / radius).clamp(0.0, 1.0);
    let r4 = ratio * ratio * ratio * ratio;
    let window = (1.0 - r4).max(0.0);
    let window_sq = window * window;
    let inv_sq = 1.0 / d2.max(1e-4);

    let geom = match light.kind {
        MegaLightKind::Point => n_dot_l * inv_sq * window_sq,
        MegaLightKind::Spot {
            dir,
            cos_inner,
            cos_outer,
        } => {
            let spot_dir = safe_normalize(dir, -l_dir);
            let cos_angle = spot_dir.dot(-l_dir);
            let inner = cos_inner.clamp(-1.0, 1.0);
            let outer = cos_outer.min(inner - 1e-4).clamp(-1.0, 1.0);
            let t = ((cos_angle - outer) / (inner - outer).max(1e-4)).clamp(0.0, 1.0);
            let cone = t * t;
            n_dot_l * inv_sq * window_sq * cone
        }
        MegaLightKind::RectArea {
            normal,
            tangent: _,
            half_extents,
        } => {
            let rect_n = safe_normalize(normal, -l_dir);
            let emit_cos = rect_n.dot(-l_dir).max(0.0);
            let area = (4.0 * half_extents.x.max(0.0) * half_extents.y.max(0.0)).max(1e-5);
            let solid_angle = (area * emit_cos) / (d2 + area / PI);
            n_dot_l * solid_angle * window_sq
        }
        MegaLightKind::EmissiveTriangle { v0, v1, v2 } => {
            let cross = (v1 - v0).cross(v2 - v0);
            let area = 0.5 * cross.length();
            if area <= 1e-7 {
                0.0
            } else {
                let tri_n = cross / (2.0 * area);
                let emit_cos = tri_n.dot(-l_dir).max(0.0);
                let solid_angle = (area * emit_cos) / (d2 + area / PI);
                n_dot_l * solid_angle * window_sq
            }
        }
    };

    light.radiance_rgb.max(Vec3::ZERO) * (geom / PI)
}

/// Evaluate scalar target PDF weight (Rec.709 unshadowed contribution luminance) for
/// `MegaLights` Weighted Reservoir Sampling (`#001`).
#[must_use]
pub fn evaluate_unshadowed_contribution_weight(
    light: &MegaLightSource,
    shading_pos: Vec3,
    shading_normal: Vec3,
) -> f32 {
    let rgb = evaluate_unshadowed_contribution_rgb(light, shading_pos, shading_normal);
    luminance(rgb).max(0.0)
}

/// Streaming Weighted Reservoir Sampler (`MegaLights` `FLightSampler` / ReSTIR-DI, `#001`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MegaLightReservoir {
    /// Running sum of streamed importance weights `w_sum`.
    pub w_sum: f32,
    /// Currently selected light ID, or `None` if no valid positive-weight light was sampled.
    pub selected_light: Option<u32>,
    /// Target PDF `p_hat(y)` of the selected light sample.
    pub selected_target_pdf: f32,
    /// Number of candidate samples `M` processed by this reservoir.
    pub m_count: u32,
}

impl Default for MegaLightReservoir {
    fn default() -> Self {
        Self::new()
    }
}

impl MegaLightReservoir {
    /// Construct an empty reservoir.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            w_sum: 0.0,
            selected_light: None,
            selected_target_pdf: 0.0,
            m_count: 0,
        }
    }

    /// Clear reservoir back to empty state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Streaming Weighted Reservoir Sampling (WRS) update mirroring `AddLightSample`
    /// (`MegaLightsSampling.ush`).
    ///
    /// Appropriate when streaming every candidate light once (`q = 1`, `weight = target_pdf`),
    /// where [`Self::finalize_unbiased_weight`] returns `w_sum / selected_target_pdf`.
    pub fn update(&mut self, light_id: u32, weight: f32, random_u01: f32) -> bool {
        self.update_with_pdf(light_id, weight, weight, random_u01)
    }

    /// General Resampled Importance Sampling (RIS) reservoir update when candidates are drawn
    /// from an arbitrary proposal `q` with importance weight `ris_weight = target_pdf / q`.
    ///
    /// Pair with [`Self::finalize_ris_unbiased_weight`] (`(w_sum / selected_target_pdf) / m_count`).
    pub fn update_with_pdf(
        &mut self,
        light_id: u32,
        ris_weight: f32,
        target_pdf: f32,
        random_u01: f32,
    ) -> bool {
        self.m_count = self.m_count.saturating_add(1);
        if !ris_weight.is_finite()
            || ris_weight <= 0.0
            || !target_pdf.is_finite()
            || target_pdf <= 0.0
        {
            return false;
        }
        self.w_sum += ris_weight;
        let u = random_u01.clamp(0.0, 1.0 - 1e-7);
        if u * self.w_sum < ris_weight {
            self.selected_light = Some(light_id);
            self.selected_target_pdf = target_pdf;
            return true;
        }
        false
    }

    /// Finalize unbiased WRS shading weight `W = w_sum / selected_target_pdf` for full-list
    /// streaming (`AddLightSample` convention).
    #[must_use]
    pub fn finalize_unbiased_weight(&self) -> f32 {
        if self.selected_light.is_some()
            && self.w_sum.is_finite()
            && self.selected_target_pdf.is_finite()
            && self.selected_target_pdf > 1e-12
        {
            self.w_sum / self.selected_target_pdf
        } else {
            0.0
        }
    }

    /// Finalize unbiased ReSTIR-DI RIS contribution weight `W = (w_sum / selected_target_pdf) / m_count`
    /// when `m_count` i.i.d. candidates were drawn with `ris_weight = target_pdf / proposal_pdf`.
    #[must_use]
    pub fn finalize_ris_unbiased_weight(&self) -> f32 {
        if self.selected_light.is_some()
            && self.m_count > 0
            && self.w_sum.is_finite()
            && self.selected_target_pdf.is_finite()
            && self.selected_target_pdf > 1e-12
        {
            (self.w_sum / self.selected_target_pdf) / (self.m_count as f32)
        } else {
            0.0
        }
    }

    /// Merge a temporal or spatial neighbor reservoir into `self`, clamping history length to `max_m`
    /// and weighting by `history_confidence` in `[0.0, 1.0]`.
    pub fn merge_with(
        &mut self,
        other: &Self,
        target_pdf_here: f32,
        history_confidence: f32,
        random_u01: f32,
        max_m: u32,
    ) -> bool {
        let Some(other_id) = other.selected_light else {
            return false;
        };
        let conf = history_confidence.clamp(0.0, 1.0);
        if other.m_count == 0
            || conf <= 0.0
            || !target_pdf_here.is_finite()
            || target_pdf_here <= 0.0
        {
            return false;
        }
        let clamped_m = other.m_count.min(max_m.max(1));
        let effective_m = ((clamped_m as f32) * conf).max(1.0);
        let neighbor_w = other.finalize_ris_unbiased_weight();
        if neighbor_w <= 0.0 {
            return false;
        }
        let ris_weight = target_pdf_here * neighbor_w * effective_m;
        let old_m = self.m_count;
        let selected = self.update_with_pdf(other_id, ris_weight, target_pdf_here, random_u01);
        self.m_count = old_m.saturating_add(effective_m.round() as u32);
        selected
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LightHistorySnapshot {
    position: Vec3,
    luminance: f32,
    radius: f32,
}

/// Per-light temporal change metrics computed by [`LightPowerDeltaTracker`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LightDeltaState {
    pub light_id: u32,
    /// `prev_luminance / max(curr_luminance, 0.01)` matching UE 5.9 `RWLightPowerHistoryRatio`.
    pub power_history_ratio: f32,
    /// Reciprocal `curr_luminance / max(prev_luminance, 1e-4)` used to rescale steady history weights.
    pub rescale_ratio: f32,
    /// World-space displacement between previous and current frame in meters.
    pub position_delta_m: f32,
    /// Selective history confidence in `[0.0, 1.0]` (`1.0` = untouched steady light, `0.0` = reset).
    pub temporal_confidence: f32,
}

/// Temporal Light-Power Delta Tracker (`#002`).
///
/// Mirrors UE 5.9 `FComputeLightPowerDeltaCS` (`MegaLightsLightPowerDelta.cpp/.usf`) and extends
/// it with world-space displacement tracking so moving or flickering lights selectively rescale
/// or invalidate **only** affected pixel reservoirs instead of wiping global shadow history.
#[derive(Clone, Debug)]
pub struct LightPowerDeltaTracker {
    prev_lights: BTreeMap<u32, LightHistorySnapshot>,
    current_deltas: BTreeMap<u32, LightDeltaState>,
    /// World-space translation (meters) above which a reservoir's shadow history is fully invalidated.
    pub position_invalidate_distance_m: f32,
    /// Relative luminance jump threshold above which flicker sharply decays confidence.
    pub flicker_decay_rate: f32,
}

impl Default for LightPowerDeltaTracker {
    fn default() -> Self {
        Self::new(1.0, 3.0)
    }
}

impl LightPowerDeltaTracker {
    /// Construct a new light-power delta tracker.
    #[must_use]
    pub fn new(position_invalidate_distance_m: f32, flicker_decay_rate: f32) -> Self {
        Self {
            prev_lights: BTreeMap::new(),
            current_deltas: BTreeMap::new(),
            position_invalidate_distance_m: position_invalidate_distance_m.max(1e-3),
            flicker_decay_rate: flicker_decay_rate.max(0.1),
        }
    }

    /// Update tracked light history for the current frame and compute selective per-light
    /// [`LightDeltaState`] confidence entries.
    pub fn update_frame(&mut self, lights: &[MegaLightSource]) {
        self.current_deltas.clear();
        let mut next_snapshots = BTreeMap::new();

        for light in lights {
            let curr_pos = light.effective_position();
            let curr_luma = luminance(light.radiance_rgb).max(0.0);
            let curr_radius = light.radius.max(1e-3);

            let delta = if let Some(prev) = self.prev_lights.get(&light.id) {
                let power_history_ratio = prev.luminance / curr_luma.max(0.01);
                let rescale_ratio = if prev.luminance > 1e-5 {
                    (curr_luma / prev.luminance).clamp(0.0, 16.0)
                } else {
                    0.0
                };
                let pos_delta = (curr_pos - prev.position).length();

                // Lights turning on from near-zero radiance must invalidate old hidden-light priors.
                let just_turned_on = prev.luminance <= 1e-4 && curr_luma > 1e-4;
                let max_luma = curr_luma.max(prev.luminance).max(1e-4);
                let rel_luma_diff = (curr_luma - prev.luminance).abs() / max_luma;

                let luma_conf = if just_turned_on {
                    0.0
                } else if rel_luma_diff < 0.02 {
                    1.0
                } else {
                    (-rel_luma_diff * self.flicker_decay_rate).exp()
                };

                let rel_move = pos_delta / self.position_invalidate_distance_m.min(curr_radius);
                let pos_conf = if pos_delta >= self.position_invalidate_distance_m {
                    0.0
                } else if pos_delta <= 1e-4 {
                    1.0
                } else {
                    (-rel_move * 2.5).exp()
                };

                LightDeltaState {
                    light_id: light.id,
                    power_history_ratio,
                    rescale_ratio,
                    position_delta_m: pos_delta,
                    temporal_confidence: (luma_conf * pos_conf).clamp(0.0, 1.0),
                }
            } else {
                // Newly spawned light: invalidate history for this light only.
                LightDeltaState {
                    light_id: light.id,
                    power_history_ratio: 0.0,
                    rescale_ratio: 0.0,
                    position_delta_m: 0.0,
                    temporal_confidence: 0.0,
                }
            };

            self.current_deltas.insert(light.id, delta);
            next_snapshots.insert(
                light.id,
                LightHistorySnapshot {
                    position: curr_pos,
                    luminance: curr_luma,
                    radius: curr_radius,
                },
            );
        }

        self.prev_lights = next_snapshots;
    }

    /// Look up the delta state for a specific light ID in the most recent frame.
    #[must_use]
    pub fn delta_for_light(&self, light_id: u32) -> Option<LightDeltaState> {
        self.current_deltas.get(&light_id).copied()
    }

    /// Query selective temporal confidence `[0.0, 1.0]` for a previous-frame [`MegaLightReservoir`].
    #[must_use]
    pub fn reservoir_temporal_confidence(&self, reservoir: &MegaLightReservoir) -> f32 {
        match reservoir.selected_light {
            Some(id) => self
                .current_deltas
                .get(&id)
                .map_or(0.0, |d| d.temporal_confidence),
            None => 0.0,
        }
    }

    /// Selectively rescale or invalidate `reservoir` based on the tracked delta of its
    /// `selected_light`. Unaffected lights return `1.0` and preserve 100% of their history.
    pub fn apply_selective_history_to_reservoir(&self, reservoir: &mut MegaLightReservoir) -> f32 {
        let Some(id) = reservoir.selected_light else {
            return 0.0;
        };
        let Some(delta) = self.current_deltas.get(&id) else {
            reservoir.reset();
            return 0.0;
        };

        let conf = delta.temporal_confidence;
        if conf <= 0.01 {
            reservoir.reset();
            return conf;
        }

        if delta.rescale_ratio > 0.0 && delta.rescale_ratio.is_finite() {
            reservoir.w_sum *= delta.rescale_ratio;
            reservoir.selected_target_pdf *= delta.rescale_ratio;
        }
        reservoir.m_count = ((reservoir.m_count as f32) * conf).round().max(1.0) as u32;
        conf
    }
}

/// Which visibility acceleration tier resolved a `MegaLights` shadow sample (`#003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum VisibilityTraceTier {
    /// Early-out occlusion detected in HZB screen-space trace (`ScreenSpaceRayTraceLightSamplesCS`).
    ScreenSpaceHzb,
    /// Screen-space trace missed/exited view; resolved via world-space ray trace.
    HardwareRayTrace,
    /// Trivial self-lit / zero-distance visibility without ray dispatch.
    SkippedZeroDistance,
}

/// Result of hybrid screen-trace + hardware ray-trace shadow evaluation (`#003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridVisibilityResult {
    /// Shadow visibility factor in `[0.0, 1.0]` (`0.0` = occluded, `1.0` = unoccluded).
    pub visibility: f32,
    pub tier: VisibilityTraceTier,
    pub hit_distance_m: f32,
}

/// Resolve hybrid screen-space HZB + hardware ray-trace visibility mirroring UE 5.9
/// `MegaLightsRayTracing.cpp` / `MegaLightsRayTracing.usf`.
///
/// Screen traces within `screen_trace_max_t` terminate early on hit (`0.0` visibility) to avoid
/// world-space BVH traversal; misses compact into hardware ray-trace fallback.
#[must_use]
pub fn resolve_hybrid_visibility(
    screen_trace_hit_t: Option<f32>,
    screen_trace_max_t: f32,
    ray_trace_occluded: Option<bool>,
    light_distance_m: f32,
) -> HybridVisibilityResult {
    if !light_distance_m.is_finite() || light_distance_m <= 1e-4 {
        return HybridVisibilityResult {
            visibility: 1.0,
            tier: VisibilityTraceTier::SkippedZeroDistance,
            hit_distance_m: 0.0,
        };
    }

    let bias = (light_distance_m * 0.005).clamp(1e-3, 0.05);
    if let Some(hit_t) = screen_trace_hit_t
        && hit_t.is_finite()
        && hit_t > bias
        && hit_t <= screen_trace_max_t.min(light_distance_m - bias)
    {
        return HybridVisibilityResult {
            visibility: 0.0,
            tier: VisibilityTraceTier::ScreenSpaceHzb,
            hit_distance_m: hit_t,
        };
    }

    let occluded = ray_trace_occluded.unwrap_or(false);
    HybridVisibilityResult {
        visibility: if occluded { 0.0 } else { 1.0 },
        tier: VisibilityTraceTier::HardwareRayTrace,
        hit_distance_m: if occluded {
            light_distance_m * 0.5
        } else {
            light_distance_m
        },
    }
}

/// Per-pixel input record for [`denoise_megalights_bilateral_3x3`] (`#003`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DenoiserSample3x3 {
    pub lighting: Vec3,
    pub depth_m: f32,
    pub normal: Vec3,
    pub albedo: Vec3,
    pub temporal_variance: f32,
}

/// Tuning parameters for the variance-guided 3×3 bilateral denoiser (`#003`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilateralDenoiserParams {
    pub depth_weight_scale: f32,
    pub normal_power: f32,
    pub albedo_weight_scale: f32,
    pub variance_boost: f32,
    pub min_luma_std_dev: f32,
}

impl Default for BilateralDenoiserParams {
    fn default() -> Self {
        Self {
            depth_weight_scale: 400.0,
            normal_power: 64.0,
            albedo_weight_scale: 40.0,
            variance_boost: 2.0,
            min_luma_std_dev: 0.02,
        }
    }
}

/// Variance-guided 3×3 depth/normal/albedo edge-stopping bilateral denoiser mirroring UE 5.9
/// `DenoiserSpatialCS` (`MegaLightsDenoiserSpatial.usf`, `#003`).
#[must_use]
pub fn denoise_megalights_bilateral_3x3(
    pixels: &[DenoiserSample3x3],
    width: usize,
    height: usize,
    params: BilateralDenoiserParams,
) -> Vec<Vec3> {
    if width == 0 || height == 0 || pixels.len() < width * height {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let c = pixels[y * width + x];
            if !c.depth_m.is_finite() || c.depth_m <= 0.0 {
                out.push(c.lighting);
                continue;
            }

            let c_normal = safe_normalize(c.normal, Vec3::Y);
            let c_luma = luminance(c.lighting);
            let sigma_luma = (c.temporal_variance.max(0.0).sqrt() * params.variance_boost)
                .max(params.min_luma_std_dev);

            // When temporal variance is tiny, tighten spatial filter to preserve sharp shadows.
            let variance_scale = (c.temporal_variance.max(0.0)
                / (c.temporal_variance.max(0.0) + 0.01))
                .clamp(0.0, 1.0);

            let mut accum = c.lighting;
            let mut weight_sum = 1.0_f32;

            for dy in -1_isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let n = pixels[(ny as usize) * width + (nx as usize)];
                    if !n.depth_m.is_finite() || n.depth_m <= 0.0 {
                        continue;
                    }

                    let dist2 = (dx * dx + dy * dy) as f32;
                    let w_spatial = (-0.5 * dist2).exp();

                    let rel_depth = (n.depth_m - c.depth_m).abs() / c.depth_m.max(0.05);
                    let w_depth = (-params.depth_weight_scale * rel_depth * rel_depth).exp();

                    let n_normal = safe_normalize(n.normal, Vec3::Y);
                    let n_dot = c_normal.dot(n_normal).clamp(0.0, 1.0);
                    let w_normal = n_dot.powf(params.normal_power);

                    let albedo_diff2 = (c.albedo - n.albedo).length_squared();
                    let w_albedo = (-params.albedo_weight_scale * albedo_diff2).exp();

                    let luma_delta = (c_luma - luminance(n.lighting)).abs();
                    let w_luma = (-luma_delta / sigma_luma).exp();

                    let w = variance_scale * w_spatial * w_depth * w_normal * w_albedo * w_luma;
                    accum += n.lighting * w;
                    weight_sum += w;
                }
            }

            out.push(accum / weight_sum.max(1e-6));
        }
    }
    out
}

/// Per-tile light sampling cost & debug complexity heatmap metric (`#004`),
/// mirroring UE 5.9 `MegaLightsVisualizeLightComplexity.cpp` & `MegaLightsLightComplexity.usf`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MegaLightsTileComplexity {
    pub tile_coord: [u32; 2],
    pub culled_light_count: u32,
    pub area_light_count: u32,
    pub samples_per_pixel: u32,
    pub ray_traces_dispatched: u32,
    pub screen_traces_accepted: u32,
    pub material_complexity_tier: u8,
    pub raw_sampling_cost: f32,
    pub normalized_cost: f32,
    pub heatmap_rgba: [f32; 4],
}

/// Inputs used to evaluate [`MegaLightsTileComplexity`] (`#004`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TileComplexityInput {
    pub tile_coord: [u32; 2],
    pub culled_light_count: u32,
    pub area_light_count: u32,
    pub samples_per_pixel: u32,
    pub ray_traces_dispatched: u32,
    pub screen_traces_accepted: u32,
    pub material_complexity_tier: u8,
    pub max_sampling_cost: f32,
}

impl MegaLightsTileComplexity {
    /// Evaluate per-tile complexity normalized by `max_sampling_cost` (UE 5.9 default `32.0`).
    #[must_use]
    pub fn evaluate(input: TileComplexityInput) -> Self {
        let local_cost = input.culled_light_count as f32 + (input.area_light_count as f32) * 0.75;
        let tier_mult = 1.0 + (input.material_complexity_tier.min(3) as f32) * 0.25;
        let trace_cost = (input.ray_traces_dispatched as f32) * 0.5
            + (input.screen_traces_accepted as f32) * 0.15;
        let spp_scale = (input.samples_per_pixel.max(1) as f32) * 0.25;
        let raw_sampling_cost = (local_cost * tier_mult + trace_cost) * spp_scale;
        let denom = input.max_sampling_cost.max(1e-3);
        let normalized_cost = (raw_sampling_cost / denom).clamp(0.0, 1.0);
        let heatmap_rgba = turbo_heatmap_rgba(normalized_cost);
        Self {
            tile_coord: input.tile_coord,
            culled_light_count: input.culled_light_count,
            area_light_count: input.area_light_count,
            samples_per_pixel: input.samples_per_pixel,
            ray_traces_dispatched: input.ray_traces_dispatched,
            screen_traces_accepted: input.screen_traces_accepted,
            material_complexity_tier: input.material_complexity_tier,
            raw_sampling_cost,
            normalized_cost,
            heatmap_rgba,
        }
    }
}

#[inline]
fn turbo_heatmap_rgba(t: f32) -> [f32; 4] {
    let x = t.clamp(0.0, 1.0);
    // Smooth blue -> cyan -> green -> yellow -> red debug ramp.
    let r = (1.5 * x - 0.5).clamp(0.0, 1.0);
    let g = if x < 0.5 {
        (2.0 * x).clamp(0.0, 1.0)
    } else {
        (2.0 * (1.0 - x)).clamp(0.0, 1.0)
    };
    let b = (1.0 - 2.0 * x).clamp(0.0, 1.0);
    [r, g, b, 1.0]
}

// ============================================================================
// Part 2: UE 5.9 Substrate Composable BSDF & Simplifier (#005–#008)
// ============================================================================

/// Physical BSDF slab closure primitives in `Substrate` (`#005–#007`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SubstrateSlabKind {
    /// Standard dielectric/metallic GGX microfacet + Lambertian diffuse slab.
    StandardDfgPbr {
        #[serde(with = "serde_vec3")]
        base_color: Vec3,
        metallic: f32,
        roughness: f32,
        specular_f0: f32,
    },
    /// Dielectric clear-coat lacquer layer with Beer-Lambert medium thickness attenuation.
    ClearCoatSlab {
        thickness: f32,
        roughness: f32,
        ior: f32,
    },
    /// Charlie/Estevez-Kulla microcylinder cloth sheen/velvet fuzz slab.
    SheenFuzzSlab {
        #[serde(with = "serde_vec3")]
        fuzz_color: Vec3,
        roughness: f32,
    },
    /// Dual-lobe specular + chromatic dermis MFP skin subsurface slab.
    DualLobeSkinSss {
        #[serde(with = "serde_vec3")]
        epidermis_albedo: Vec3,
        #[serde(with = "serde_vec3")]
        dermis_mfp_mm: Vec3,
        lobe0_roughness: f32,
        lobe1_roughness: f32,
        lobe_mix: f32,
    },
    /// Thin-film optical-path-difference Airy RGB interference slab (`ThinFilmBSDF.ush`).
    ThinFilmIridescence {
        film_thickness_nm: f32,
        film_ior: f32,
        base_roughness: f32,
    },
    /// Refractive dielectric slab with Beer-Lambert absorption and GGX rough blur (`#006`).
    RoughRefractionGlass {
        #[serde(with = "serde_vec3")]
        transmittance_color: Vec3,
        roughness: f32,
        ior: f32,
        thickness_cm: f32,
    },
    /// Multiscale stochastic micro-flake glint slab without sub-pixel moiré (`#007`).
    StochasticMicrofacetGlint {
        flake_density_log10: f32,
        flake_roughness: f32,
        micro_roughness: f32,
    },
}

/// Composable Substrate material topology operators (`SubstrateTree.ush`, `#005`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SubstrateOperator {
    /// Leaf closure referencing `slabs[index]`.
    Slab(usize),
    /// Linear area-coverage mix `(1 - weight) * a + weight * b`.
    HorizontalMix {
        a: Box<SubstrateOperator>,
        b: Box<SubstrateOperator>,
        weight: f32,
    },
    /// Energy-conserving vertical stack (`top` attenuates `bottom` by `(1 - F_top) * T_top`).
    VerticalLayer {
        top: Box<SubstrateOperator>,
        bottom: Box<SubstrateOperator>,
    },
}

/// Full BSDF evaluation result returned by [`SubstrateMaterialGraph::evaluate_bsdf`] (`#005`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubstrateBsdfEval {
    /// Reflected radiance ratio `L_o / L_i = f_r(n, v, l) * max(n·l, 0)`.
    pub reflected_radiance_over_li: Vec3,
    /// Energy-conserving outgoing transmittance through the layered stack in `[0.0, 1.0]^3`.
    pub transmittance: Vec3,
    /// Strict directional energy sum `max_channel(R_dir + T_dir)` guaranteed `<= 1.0`.
    pub energy_sum: f32,
}

#[derive(Clone, Copy, Debug)]
struct SlabEvalInternal {
    brdf_cos: Vec3,
    directional_reflectance: Vec3,
    transmittance: Vec3,
}

/// Result of rough-refraction optical blur estimation (`#006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoughRefractionBlurResult {
    pub variance_cm2: f32,
    pub std_dev_pixels: f32,
    pub blur_mip_level: f32,
    pub beer_lambert_transmittance: Vec3,
}

/// View/camera context for rough-refraction pixel-space footprint blur (`#006`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoughRefractionViewContext {
    pub n_dot_v: f32,
    pub view_distance_cm: f32,
    pub viewport_height_px: f32,
    pub fov_y_radians: f32,
}

/// Compute Snell-refracted Beer-Lambert absorption and pixel-space rough-refraction blur mip
/// mirroring UE 5.9 `SubstrateExport.ush` + `SubstrateRoughRefraction.usf` (`#006`).
#[must_use]
pub fn compute_rough_refraction_blur_mip(
    transmittance_color: Vec3,
    roughness: f32,
    ior: f32,
    thickness_cm: f32,
    view: RoughRefractionViewContext,
) -> RoughRefractionBlurResult {
    let safe_r = roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
    let safe_ior = ior.max(1.0);
    let nov = view.n_dot_v.clamp(0.05, 1.0);
    let sin2_t = ((1.0 - nov * nov) / (safe_ior * safe_ior)).clamp(0.0, 0.99);
    let cos_t = (1.0 - sin2_t).sqrt().max(0.1);
    let path_cm = thickness_cm.max(0.0) / cos_t;

    let color_clamped = transmittance_color.clamp(Vec3::splat(1e-4), Vec3::ONE);
    let sigma_per_cm = Vec3::new(
        -color_clamped.x.ln(),
        -color_clamped.y.ln(),
        -color_clamped.z.ln(),
    );
    let beer_lambert_transmittance = if thickness_cm <= 0.0 {
        Vec3::ONE
    } else {
        Vec3::new(
            (-sigma_per_cm.x * path_cm).exp(),
            (-sigma_per_cm.y * path_cm).exp(),
            (-sigma_per_cm.z * path_cm).exp(),
        )
        .clamp(Vec3::ZERO, Vec3::ONE)
    };

    // Empirical GGX refraction lobe variance proportional to roughness^2 * thickness^2.
    let lobe_sigma_rad = safe_r * safe_r * (1.0 - 1.0 / safe_ior).max(0.08);
    let std_dev_cm = lobe_sigma_rad * thickness_cm.max(0.0);
    let variance_cm2 = std_dev_cm * std_dev_cm;

    let tan_half_fov = (view.fov_y_radians.clamp(0.1, 2.8) * 0.5).tan().max(1e-3);
    let pixel_radius_cm =
        (view.view_distance_cm.max(1.0) * tan_half_fov) / view.viewport_height_px.max(1.0);
    let std_dev_pixels = (std_dev_cm / pixel_radius_cm.max(1e-4)).max(0.0);
    let blur_mip_level = (1.0 + std_dev_pixels).log2().clamp(0.0, 8.0);

    RoughRefractionBlurResult {
        variance_cm2,
        std_dev_pixels,
        blur_mip_level,
        beer_lambert_transmittance,
    }
}

/// Evaluate analytical Airy multiple-beam thin-film RGB interference reflectance in `[0.0, 1.0]^3`
/// mirroring `F_ThinFilm` (`ThinFilmBSDF.ush`, `#005`).
#[must_use]
pub fn evaluate_thin_film_iridescence_rgb(
    film_thickness_nm: f32,
    film_ior: f32,
    cos_theta_i: f32,
    base_f0: Vec3,
) -> Vec3 {
    let thickness = film_thickness_nm.max(0.0);
    let eta2 = 1.0 + (film_ior.max(1.0) - 1.0) * smoothstep(0.0, 30.0, thickness);
    let cti = cos_theta_i.clamp(0.0, 1.0);
    let sin2_t = ((1.0 - cti * cti) / (eta2 * eta2)).clamp(0.0, 0.999);
    let cos_theta_2 = (1.0 - sin2_t).sqrt();

    let r12 = schlick_fresnel_scalar(ior_to_f0(eta2), cti).clamp(0.0, 0.999);
    let r23 = base_f0.clamp(Vec3::ZERO, Vec3::splat(0.999));

    // Representative sRGB primary wavelengths (nm): Red 650, Green 510, Blue 475.
    const LAMBDA_NM: [f32; 3] = [650.0, 510.0, 475.0];
    let opd = 2.0 * eta2 * thickness * cos_theta_2;

    let eval_channel = |lambda: f32, r_sub: f32| -> f32 {
        let phase = (2.0 * PI * opd / lambda) + PI;
        let sqrt_prod = 2.0 * (r12 * r_sub).sqrt();
        let cos_p = phase.cos();
        let num = r12 + r_sub + sqrt_prod * cos_p;
        let den = (1.0 + r12 * r_sub + sqrt_prod * cos_p).max(1e-5);
        (num / den).clamp(0.0, 1.0)
    };

    Vec3::new(
        eval_channel(LAMBDA_NM[0], r23.x),
        eval_channel(LAMBDA_NM[1], r23.y),
        eval_channel(LAMBDA_NM[2], r23.z),
    )
}

/// Evaluate multiscale stochastic micro-flake glint NDF `D_glint(h)` without sub-pixel moiré
/// (`GlintThirdParty.ush` `P22__glint_discrete_LOD` / `Substrate_D_Glint`, `#007`).
#[must_use]
pub fn evaluate_stochastic_glint_ndf(
    local_half: Vec3,
    uv: Vec2,
    uv_footprint: f32,
    flake_density_log10: f32,
    flake_roughness: f32,
    micro_roughness: f32,
) -> f32 {
    let wh = safe_normalize(local_half, Vec3::Z);
    if wh.z <= 1e-4 {
        return 0.0;
    }

    let slope_h = Vec2::new(-wh.x / wh.z, -wh.y / wh.z);
    let macro_r = micro_roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
    let sigma_macro = (macro_r * macro_r * FRAC_1_SQRT_2).max(0.015);
    let macro_p22 = (-slope_h.length_squared() / (2.0 * sigma_macro * sigma_macro)).exp()
        / (2.0 * PI * sigma_macro * sigma_macro);
    let inv_cos4 = 1.0 / (wh.z * wh.z * wh.z * wh.z).max(1e-4);
    let macro_d = macro_p22 * inv_cos4;

    let n_flakes_total = 10.0_f32.powf(flake_density_log10.clamp(1.0, 12.0));
    let footprint = uv_footprint.clamp(1e-5, 1.0);
    let flakes_per_pixel = n_flakes_total * footprint * footprint;
    if !flakes_per_pixel.is_finite() || flakes_per_pixel > 8192.0 {
        return macro_d.max(0.0);
    }

    let flake_r = flake_roughness.clamp(MIN_GGX_ROUGHNESS, 0.75);
    let sigma_flake = (flake_r * flake_r * FRAC_1_SQRT_2).max(0.01);

    let grid_n = (1.0 / footprint).clamp(1.0, 65_536.0);
    let lod_f = grid_n.log2().clamp(0.0, 15.0);
    let lod0 = lod_f.floor() as u32;
    let lod1 = (lod0 + 1).min(15);
    let lod_t = lod_f - (lod0 as f32);

    let eval_level = |level: u32| -> f32 {
        let cells = (1_u32 << level.min(15)) as f32;
        let flakes_in_cell = (n_flakes_total / (cells * cells)).max(1.0);
        // Smooth CLT blend from discrete cell flakes to continuous macro Beckmann NDF.
        let discrete_weight = 1.0 / (1.0 + flakes_in_cell * 0.125);
        if discrete_weight < 1e-3 {
            return macro_p22;
        }

        let pos = uv * cells - Vec2::splat(0.5);
        let ix = pos.x.floor() as i32;
        let iy = pos.y.floor() as i32;
        let fx = pos.x - (ix as f32);
        let fy = pos.y - (iy as f32);

        let mut p22_sum = 0.0_f32;
        let mut wt_sum = 0.0_f32;
        for dy in 0..=1_i32 {
            let wy = if dy == 0 { 1.0 - fy } else { fy };
            for dx in 0..=1_i32 {
                let wx = if dx == 0 { 1.0 - fx } else { fx };
                let ewa_w = (wx * wy).max(0.0);
                if ewa_w <= 0.0 {
                    continue;
                }
                let cx = ix + dx;
                let cy = iy + dy;
                // Sample a deterministic Box-Muller micro-flake slope inside the cell.
                let u1 = hash_cell_u01(cx, cy, level, 1).clamp(1e-5, 1.0 - 1e-5);
                let u2 = hash_cell_u01(cx, cy, level, 2);
                let mag = (-2.0 * u1.ln()).sqrt() * sigma_macro;
                let angle = 2.0 * PI * u2;
                let flake_slope = Vec2::new(mag * angle.cos(), mag * angle.sin());
                let delta = slope_h - flake_slope;
                let flake_p22 = (-delta.length_squared() / (2.0 * sigma_flake * sigma_flake)).exp()
                    / (2.0 * PI * sigma_flake * sigma_flake);
                p22_sum += ewa_w * flake_p22;
                wt_sum += ewa_w;
            }
        }
        let discrete_p22 = p22_sum / wt_sum.max(1e-5);
        macro_p22 * (1.0 - discrete_weight) + discrete_p22 * discrete_weight
    };

    let p22_l0 = eval_level(lod0);
    let p22_l1 = eval_level(lod1);
    let p22 = p22_l0 * (1.0 - lod_t) + p22_l1 * lod_t;
    let d_out = p22 * inv_cos4;
    if d_out.is_finite() {
        d_out.max(0.0)
    } else {
        macro_d
    }
}

fn eval_slab_internal(
    slab: &SubstrateSlabKind,
    n: Vec3,
    v: Vec3,
    l: Vec3,
    uv: Vec2,
    uv_footprint: f32,
) -> SlabEvalInternal {
    let nov = n.dot(v).clamp(0.0, 1.0);
    let nol = n.dot(l).clamp(0.0, 1.0);
    let h = safe_normalize(v + l, n);
    let noh = n.dot(h).clamp(0.0, 1.0);
    let voh = v.dot(h).clamp(0.0, 1.0);

    if nov <= 0.0 || nol <= 0.0 {
        // At zero grazing light/view, directional reflectance still determines energy partition.
        let r_zero = match *slab {
            SubstrateSlabKind::StandardDfgPbr {
                base_color,
                metallic,
                roughness,
                specular_f0,
            } => {
                let c = base_color.clamp(Vec3::ZERO, Vec3::ONE);
                let m = metallic.clamp(0.0, 1.0);
                let f0 = Vec3::splat(specular_f0.clamp(0.0, 1.0)).lerp(c, m);
                let e_spec = ggx_directional_albedo_rgb(0.0, roughness, f0);
                e_spec + (Vec3::ONE - e_spec) * c * (1.0 - m)
            }
            SubstrateSlabKind::ClearCoatSlab { roughness, ior, .. } => Vec3::splat(
                ggx_directional_albedo_scalar(0.0, roughness, ior_to_f0(ior)),
            ),
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color,
                roughness,
            } => {
                let r = roughness.clamp(MIN_FUZZ_ROUGHNESS, 1.0);
                let e_fuzz = (0.35 + 0.65 * (1.0 - r * 0.5)).clamp(0.0, 1.0);
                fuzz_color.clamp(Vec3::ZERO, Vec3::ONE) * e_fuzz
            }
            SubstrateSlabKind::DualLobeSkinSss {
                epidermis_albedo,
                lobe0_roughness,
                lobe1_roughness,
                lobe_mix,
                ..
            } => {
                let e0 = ggx_directional_albedo_scalar(0.0, lobe0_roughness, 0.028);
                let e1 = ggx_directional_albedo_scalar(0.0, lobe1_roughness, 0.028);
                let e_spec = e0 + (e1 - e0) * lobe_mix.clamp(0.0, 1.0);
                let c = epidermis_albedo.clamp(Vec3::ZERO, Vec3::ONE);
                Vec3::splat(e_spec) + Vec3::splat(1.0 - e_spec) * c
            }
            SubstrateSlabKind::ThinFilmIridescence {
                film_thickness_nm,
                film_ior,
                ..
            } => evaluate_thin_film_iridescence_rgb(
                film_thickness_nm,
                film_ior,
                0.0,
                Vec3::splat(0.04),
            ),
            SubstrateSlabKind::RoughRefractionGlass { roughness, ior, .. } => Vec3::splat(
                ggx_directional_albedo_scalar(0.0, roughness, ior_to_f0(ior)),
            ),
            SubstrateSlabKind::StochasticMicrofacetGlint {
                micro_roughness, ..
            } => Vec3::splat(ggx_directional_albedo_scalar(0.0, micro_roughness, 0.04)),
        }
        .clamp(Vec3::ZERO, Vec3::ONE);
        return SlabEvalInternal {
            brdf_cos: Vec3::ZERO,
            directional_reflectance: r_zero,
            transmittance: match slab {
                SubstrateSlabKind::ClearCoatSlab { .. }
                | SubstrateSlabKind::SheenFuzzSlab { .. }
                | SubstrateSlabKind::ThinFilmIridescence { .. }
                | SubstrateSlabKind::RoughRefractionGlass { .. } => Vec3::ONE - r_zero,
                _ => Vec3::ZERO,
            },
        };
    }

    match *slab {
        SubstrateSlabKind::StandardDfgPbr {
            base_color,
            metallic,
            roughness,
            specular_f0,
        } => {
            let albedo = base_color.clamp(Vec3::ZERO, Vec3::ONE);
            let m = metallic.clamp(0.0, 1.0);
            let r = roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let alpha = r * r;
            let f0 = Vec3::splat(specular_f0.clamp(0.0, 1.0)).lerp(albedo, m);

            let d = ggx_ndf(alpha, noh);
            let vis = smith_joint_ggx_vis(alpha, nov, nol);
            let f = schlick_fresnel_vec3(f0, voh);
            let spec_brdf = f * (d * vis);

            let e_spec = ggx_directional_albedo_rgb(nov, r, f0);
            let diff_color = albedo * (1.0 - m);
            let diff_brdf = (Vec3::ONE - e_spec) * diff_color / PI;

            let dir_refl =
                (e_spec + (Vec3::ONE - e_spec) * diff_color).clamp(Vec3::ZERO, Vec3::ONE);
            SlabEvalInternal {
                brdf_cos: (spec_brdf + diff_brdf) * nol,
                directional_reflectance: dir_refl,
                transmittance: Vec3::ZERO,
            }
        }
        SubstrateSlabKind::ClearCoatSlab {
            thickness,
            roughness,
            ior,
        } => {
            let r = roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let alpha = r * r;
            let safe_ior = ior.max(1.0);
            let f0 = ior_to_f0(safe_ior);

            let d = ggx_ndf(alpha, noh);
            let vis = smith_joint_ggx_vis(alpha, nov, nol);
            let f_voh = schlick_fresnel_scalar(f0, voh);
            let spec_brdf = Vec3::splat(d * vis * f_voh);

            let e_coat = ggx_directional_albedo_scalar(nov, r, f0);
            // Snell refracted optical path inside dielectric coat with mild amber/resin absorption.
            let sin2_t = ((1.0 - nov * nov) / (safe_ior * safe_ior)).clamp(0.0, 0.99);
            let cos_t = (1.0 - sin2_t).sqrt().max(0.1);
            let path = thickness.max(0.0) / cos_t;
            let t_medium = (-0.08 * path).exp().clamp(0.0, 1.0);
            let transmittance = Vec3::splat(((1.0 - e_coat) * t_medium).clamp(0.0, 1.0));

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol,
                directional_reflectance: Vec3::splat(e_coat),
                transmittance,
            }
        }
        SubstrateSlabKind::SheenFuzzSlab {
            fuzz_color,
            roughness,
        } => {
            let color = fuzz_color.clamp(Vec3::ZERO, Vec3::ONE);
            let r = roughness.clamp(MIN_FUZZ_ROUGHNESS, 1.0);
            let inv_r = 1.0 / r;
            let sin_theta = (1.0 - noh * noh).max(0.0).sqrt();
            let d_charlie = (2.0 + inv_r) * sin_theta.powf(inv_r) / (2.0 * PI);
            let vis_ashikhmin = 1.0 / (4.0 * (nol + nov - nol * nov)).max(1e-4);
            let spec_brdf = color * (d_charlie * vis_ashikhmin);

            // Grazing-peaked sheen directional albedo matching UE5.9 `ClothEnergyTerms.E`.
            let e_sheen = ((0.18 + 0.62 * (1.0 - nov).powi(2)) * (1.0 - 0.35 * r)).clamp(0.0, 1.0);
            let dir_refl = (color * e_sheen).clamp(Vec3::ZERO, Vec3::ONE);
            let transmittance = (Vec3::ONE - Vec3::splat(e_sheen)).clamp(Vec3::ZERO, Vec3::ONE);

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol,
                directional_reflectance: dir_refl,
                transmittance,
            }
        }
        SubstrateSlabKind::DualLobeSkinSss {
            epidermis_albedo,
            dermis_mfp_mm,
            lobe0_roughness,
            lobe1_roughness,
            lobe_mix,
        } => {
            let albedo = epidermis_albedo.clamp(Vec3::ZERO, Vec3::ONE);
            let mfp = dermis_mfp_mm.max(Vec3::splat(0.05));
            let mix = lobe_mix.clamp(0.0, 1.0);
            let r0 = lobe0_roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let r1 = lobe1_roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let f0_skin = 0.028_f32; // Skin IOR ~1.4.

            let a0 = r0 * r0;
            let a1 = r1 * r1;
            let f = schlick_fresnel_scalar(f0_skin, voh);
            let spec0 = ggx_ndf(a0, noh) * smith_joint_ggx_vis(a0, nov, nol) * f;
            let spec1 = ggx_ndf(a1, noh) * smith_joint_ggx_vis(a1, nov, nol) * f;
            let spec_brdf = Vec3::splat(spec0 * (1.0 - mix) + spec1 * mix);

            let e0 = ggx_directional_albedo_scalar(nov, r0, f0_skin);
            let e1 = ggx_directional_albedo_scalar(nov, r1, f0_skin);
            let e_spec = (e0 * (1.0 - mix) + e1 * mix).clamp(0.0, 1.0);

            // Chromatic subsurface forward scatter / Burley diffusion bleed weighted by dermis MFP.
            let mfp_norm = (mfp / 4.0).clamp(Vec3::ZERO, Vec3::ONE);
            let sss_wrap = ((nol + 0.35 * mfp_norm) / (Vec3::ONE + 0.35 * mfp_norm))
                .clamp(Vec3::ZERO, Vec3::ONE);
            let diff_contrib = (1.0 - e_spec) * albedo * (sss_wrap / PI);

            let dir_refl = (Vec3::splat(e_spec) + Vec3::splat(1.0 - e_spec) * albedo)
                .clamp(Vec3::ZERO, Vec3::ONE);

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol + diff_contrib,
                directional_reflectance: dir_refl,
                transmittance: Vec3::ZERO,
            }
        }
        SubstrateSlabKind::ThinFilmIridescence {
            film_thickness_nm,
            film_ior,
            base_roughness,
        } => {
            let r = base_roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let alpha = r * r;
            let f_irid = evaluate_thin_film_iridescence_rgb(
                film_thickness_nm,
                film_ior,
                voh,
                Vec3::splat(0.04),
            );
            let d = ggx_ndf(alpha, noh);
            let vis = smith_joint_ggx_vis(alpha, nov, nol);
            let spec_brdf = f_irid * (d * vis);

            let f_irid_nov = evaluate_thin_film_iridescence_rgb(
                film_thickness_nm,
                film_ior,
                nov,
                Vec3::splat(0.04),
            );
            let e_film = ggx_directional_albedo_rgb(nov, r, f_irid_nov);
            let transmittance = (Vec3::ONE - e_film).clamp(Vec3::ZERO, Vec3::ONE);

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol,
                directional_reflectance: e_film,
                transmittance,
            }
        }
        SubstrateSlabKind::RoughRefractionGlass {
            transmittance_color,
            roughness,
            ior,
            thickness_cm,
        } => {
            let r = roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let alpha = r * r;
            let f0 = ior_to_f0(ior);

            let d = ggx_ndf(alpha, noh);
            let vis = smith_joint_ggx_vis(alpha, nov, nol);
            let f_voh = schlick_fresnel_scalar(f0, voh);
            let spec_brdf = Vec3::splat(d * vis * f_voh);

            let e_glass = ggx_directional_albedo_scalar(nov, r, f0);
            let blur = compute_rough_refraction_blur_mip(
                transmittance_color,
                r,
                ior,
                thickness_cm,
                RoughRefractionViewContext {
                    n_dot_v: nov,
                    view_distance_cm: 100.0,
                    viewport_height_px: 720.0,
                    fov_y_radians: 1.0,
                },
            );
            let transmittance = (Vec3::splat(1.0 - e_glass) * blur.beer_lambert_transmittance)
                .clamp(Vec3::ZERO, Vec3::ONE);

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol,
                directional_reflectance: Vec3::splat(e_glass),
                transmittance,
            }
        }
        SubstrateSlabKind::StochasticMicrofacetGlint {
            flake_density_log10,
            flake_roughness,
            micro_roughness,
        } => {
            let (t, b, n_unit) = build_tangent_basis(n);
            let local_h = Vec3::new(h.dot(t), h.dot(b), h.dot(n_unit));
            let d_glint = evaluate_stochastic_glint_ndf(
                local_h,
                uv,
                uv_footprint,
                flake_density_log10,
                flake_roughness,
                micro_roughness,
            );
            let macro_r = micro_roughness.clamp(MIN_GGX_ROUGHNESS, 1.0);
            let vis = smith_joint_ggx_vis(macro_r * macro_r, nov, nol);
            let f = schlick_fresnel_scalar(0.04, voh);
            let spec_brdf = Vec3::splat(d_glint * vis * f);
            let e_spec = ggx_directional_albedo_scalar(nov, macro_r, 0.04);
            let dir_refl = Vec3::splat(e_spec);

            SlabEvalInternal {
                brdf_cos: spec_brdf * nol,
                directional_reflectance: dir_refl,
                transmittance: Vec3::ZERO,
            }
        }
    }
}

fn eval_operator_internal(
    slabs: &[SubstrateSlabKind],
    op: &SubstrateOperator,
    n: Vec3,
    v: Vec3,
    l: Vec3,
    uv: Vec2,
    uv_footprint: f32,
) -> SlabEvalInternal {
    match op {
        SubstrateOperator::Slab(idx) => {
            if let Some(slab) = slabs.get(*idx) {
                eval_slab_internal(slab, n, v, l, uv, uv_footprint)
            } else {
                SlabEvalInternal {
                    brdf_cos: Vec3::ZERO,
                    directional_reflectance: Vec3::ZERO,
                    transmittance: Vec3::ONE,
                }
            }
        }
        SubstrateOperator::HorizontalMix { a, b, weight } => {
            let w = weight.clamp(0.0, 1.0);
            let ea = eval_operator_internal(slabs, a, n, v, l, uv, uv_footprint);
            let eb = eval_operator_internal(slabs, b, n, v, l, uv, uv_footprint);
            SlabEvalInternal {
                brdf_cos: ea.brdf_cos.lerp(eb.brdf_cos, w),
                directional_reflectance: ea
                    .directional_reflectance
                    .lerp(eb.directional_reflectance, w),
                transmittance: ea.transmittance.lerp(eb.transmittance, w),
            }
        }
        SubstrateOperator::VerticalLayer { top, bottom } => {
            let t_eval = eval_operator_internal(slabs, top, n, v, l, uv, uv_footprint);
            let b_eval = eval_operator_internal(slabs, bottom, n, v, l, uv, uv_footprint);
            // Energy conservation: bottom slab strictly receives `(1 - F_top) * T_top` throughput.
            let throughput = t_eval.transmittance.clamp(Vec3::ZERO, Vec3::ONE);
            SlabEvalInternal {
                brdf_cos: t_eval.brdf_cos + throughput * b_eval.brdf_cos,
                directional_reflectance: (t_eval.directional_reflectance
                    + throughput * b_eval.directional_reflectance)
                    .clamp(Vec3::ZERO, Vec3::ONE),
                transmittance: (throughput * b_eval.transmittance).clamp(Vec3::ZERO, Vec3::ONE),
            }
        }
    }
}

/// Composable Substrate material graph (`#005`, `#008`).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubstrateMaterialGraph {
    pub slabs: Vec<SubstrateSlabKind>,
    pub root: SubstrateOperator,
}

impl SubstrateMaterialGraph {
    /// Create a new Substrate material graph.
    #[must_use]
    pub fn new(slabs: Vec<SubstrateSlabKind>, root: SubstrateOperator) -> Self {
        Self { slabs, root }
    }

    /// Evaluate the full BSDF tree for surface normal `n`, view direction `v` (toward eye),
    /// and light direction `l` (toward light).
    #[must_use]
    pub fn evaluate_bsdf(&self, n: Vec3, v: Vec3, l: Vec3) -> SubstrateBsdfEval {
        self.evaluate_bsdf_with_uv(n, v, l, Vec2::new(0.25, 0.25), 0.01)
    }

    /// Evaluate the full BSDF tree with explicit surface UV and pixel UV footprint (for glint LOD).
    #[must_use]
    pub fn evaluate_bsdf_with_uv(
        &self,
        n: Vec3,
        v: Vec3,
        l: Vec3,
        uv: Vec2,
        uv_footprint: f32,
    ) -> SubstrateBsdfEval {
        let unit_n = safe_normalize(n, Vec3::Y);
        let unit_v = safe_normalize(v, unit_n);
        let unit_l = safe_normalize(l, unit_n);
        let res = eval_operator_internal(
            &self.slabs,
            &self.root,
            unit_n,
            unit_v,
            unit_l,
            uv,
            uv_footprint,
        );
        let total_energy = res.directional_reflectance + res.transmittance;
        SubstrateBsdfEval {
            reflected_radiance_over_li: res.brdf_cos.max(Vec3::ZERO),
            transmittance: res.transmittance.clamp(Vec3::ZERO, Vec3::ONE),
            energy_sum: total_energy.max_element().max(0.0),
        }
    }

    /// Run UE 5.9 Substrate topological simplification (`#008`):
    /// 1. Prunes zero-weight `HorizontalMix` branches (`weight <= 1e-4` or `>= 1 - 1e-4`).
    /// 2. Merges compatible adjacent `HorizontalMix` PBR slabs via parameter blending.
    /// 3. Enforces mobile/WebGPU `target_max_slabs` budget by collapsing lowest-energy pairs.
    /// 4. Compacts indices and computes exact `bytes_per_pixel` G-buffer cost & packed GPU header.
    #[must_use]
    pub fn compile_and_simplify(&self, target_max_slabs: usize) -> CompiledSubstrateClosures {
        if target_max_slabs == 0 || self.slabs.is_empty() {
            return CompiledSubstrateClosures {
                slabs: Vec::new(),
                root: SubstrateOperator::Slab(0),
                tier: SubstrateMaterialTier::Simple,
                closure_count: 0,
                bytes_per_pixel: 4,
                gpu_header: pack_substrate_gpu_header(SubstrateMaterialTier::Simple, 0, 0, 4),
                packed_slabs: Vec::new(),
                simplified_branch_count: 0,
                merged_slab_count: 0,
            };
        }

        let mut slabs = self.slabs.clone();
        let mut pruned_count = 0_usize;
        let mut merged_count = 0_usize;

        let mut root =
            simplify_pass_once(&self.root, &mut slabs, &mut pruned_count, &mut merged_count);

        // Repeat until fixed point for cascaded zero-weight / adjacent HorizontalMix trees.
        loop {
            let prev_pruned = pruned_count;
            let prev_merged = merged_count;
            root = simplify_pass_once(&root, &mut slabs, &mut pruned_count, &mut merged_count);
            if pruned_count == prev_pruned && merged_count == prev_merged {
                break;
            }
        }

        // Enforce `target_max_slabs` budget by collapsing lowest-impact mixes/layers.
        let mut active = collect_active_slab_indices(&root);
        while active.len() > target_max_slabs {
            if !collapse_one_budget_node(
                &mut root,
                &mut slabs,
                &mut merged_count,
                &mut pruned_count,
            ) {
                break;
            }
            root = simplify_pass_once(&root, &mut slabs, &mut pruned_count, &mut merged_count);
            active = collect_active_slab_indices(&root);
        }

        // Compact active slabs into dense `0..compiled_slabs.len()` array.
        let active_final = collect_active_slab_indices(&root);
        let mut remap = BTreeMap::new();
        let mut compact_slabs = Vec::with_capacity(active_final.len());
        for old_idx in active_final {
            if let Some(slab) = slabs.get(old_idx).copied() {
                let new_idx = compact_slabs.len();
                compact_slabs.push(slab);
                remap.insert(old_idx, new_idx);
            }
        }
        remap_operator_indices(&mut root, &remap);

        let closure_count = compact_slabs.len().min(8) as u8;
        let (tier, feature_mask, bytes_per_pixel) = classify_substrate_budget(&compact_slabs);
        let gpu_header =
            pack_substrate_gpu_header(tier, closure_count, feature_mask, bytes_per_pixel);
        let packed_slabs = compact_slabs
            .iter()
            .map(GpuPackedSubstrateSlab::pack)
            .collect();

        CompiledSubstrateClosures {
            slabs: compact_slabs,
            root,
            tier,
            closure_count,
            bytes_per_pixel,
            gpu_header,
            packed_slabs,
            simplified_branch_count: pruned_count,
            merged_slab_count: merged_count,
        }
    }
}

fn simplify_pass_once(
    op: &SubstrateOperator,
    slabs: &mut Vec<SubstrateSlabKind>,
    pruned: &mut usize,
    merged: &mut usize,
) -> SubstrateOperator {
    match op {
        SubstrateOperator::Slab(i) => SubstrateOperator::Slab(*i),
        SubstrateOperator::HorizontalMix { a, b, weight } => {
            let sa = simplify_pass_once(a, slabs, pruned, merged);
            let sb = simplify_pass_once(b, slabs, pruned, merged);
            let w = weight.clamp(0.0, 1.0);
            if w <= 1e-4 {
                *pruned += 1;
                return sa;
            }
            if w >= 1.0 - 1e-4 {
                *pruned += 1;
                return sb;
            }
            if let (SubstrateOperator::Slab(ia), SubstrateOperator::Slab(ib)) = (&sa, &sb) {
                if ia == ib {
                    *merged += 1;
                    return SubstrateOperator::Slab(*ia);
                }
                if let (Some(slab_a), Some(slab_b)) =
                    (slabs.get(*ia).copied(), slabs.get(*ib).copied())
                    && let Some(blended) = try_blend_compatible_slabs(&slab_a, &slab_b, w)
                {
                    let new_idx = slabs.len();
                    slabs.push(blended);
                    *merged += 1;
                    return SubstrateOperator::Slab(new_idx);
                }
            }
            SubstrateOperator::HorizontalMix {
                a: Box::new(sa),
                b: Box::new(sb),
                weight: w,
            }
        }
        SubstrateOperator::VerticalLayer { top, bottom } => {
            let st = simplify_pass_once(top, slabs, pruned, merged);
            let sb = simplify_pass_once(bottom, slabs, pruned, merged);
            SubstrateOperator::VerticalLayer {
                top: Box::new(st),
                bottom: Box::new(sb),
            }
        }
    }
}

fn try_blend_compatible_slabs(
    a: &SubstrateSlabKind,
    b: &SubstrateSlabKind,
    w: f32,
) -> Option<SubstrateSlabKind> {
    match (a, b) {
        (
            SubstrateSlabKind::StandardDfgPbr {
                base_color: bc_a,
                metallic: m_a,
                roughness: r_a,
                specular_f0: f0_a,
            },
            SubstrateSlabKind::StandardDfgPbr {
                base_color: bc_b,
                metallic: m_b,
                roughness: r_b,
                specular_f0: f0_b,
            },
        ) => Some(SubstrateSlabKind::StandardDfgPbr {
            base_color: bc_a.lerp(*bc_b, w),
            metallic: m_a + (m_b - m_a) * w,
            roughness: r_a + (r_b - r_a) * w,
            specular_f0: f0_a + (f0_b - f0_a) * w,
        }),
        (
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color: fc_a,
                roughness: r_a,
            },
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color: fc_b,
                roughness: r_b,
            },
        ) => Some(SubstrateSlabKind::SheenFuzzSlab {
            fuzz_color: fc_a.lerp(*fc_b, w),
            roughness: r_a + (r_b - r_a) * w,
        }),
        _ => None,
    }
}

fn approximate_slab_as_pbr(slab: &SubstrateSlabKind) -> SubstrateSlabKind {
    match *slab {
        SubstrateSlabKind::StandardDfgPbr { .. } => *slab,
        SubstrateSlabKind::ClearCoatSlab { roughness, ior, .. } => {
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::splat(0.04),
                metallic: 0.0,
                roughness,
                specular_f0: ior_to_f0(ior),
            }
        }
        SubstrateSlabKind::SheenFuzzSlab {
            fuzz_color,
            roughness,
        } => SubstrateSlabKind::StandardDfgPbr {
            base_color: fuzz_color,
            metallic: 0.0,
            roughness: roughness.max(0.4),
            specular_f0: 0.04,
        },
        SubstrateSlabKind::DualLobeSkinSss {
            epidermis_albedo,
            lobe0_roughness,
            lobe1_roughness,
            lobe_mix,
            ..
        } => SubstrateSlabKind::StandardDfgPbr {
            base_color: epidermis_albedo,
            metallic: 0.0,
            roughness: lobe0_roughness + (lobe1_roughness - lobe0_roughness) * lobe_mix,
            specular_f0: 0.028,
        },
        SubstrateSlabKind::ThinFilmIridescence {
            film_thickness_nm,
            film_ior,
            base_roughness,
        } => SubstrateSlabKind::StandardDfgPbr {
            base_color: evaluate_thin_film_iridescence_rgb(
                film_thickness_nm,
                film_ior,
                0.75,
                Vec3::splat(0.04),
            ),
            metallic: 0.25,
            roughness: base_roughness,
            specular_f0: ior_to_f0(film_ior),
        },
        SubstrateSlabKind::RoughRefractionGlass {
            transmittance_color,
            roughness,
            ior,
            ..
        } => SubstrateSlabKind::StandardDfgPbr {
            base_color: transmittance_color * 0.2,
            metallic: 0.0,
            roughness,
            specular_f0: ior_to_f0(ior),
        },
        SubstrateSlabKind::StochasticMicrofacetGlint {
            micro_roughness, ..
        } => SubstrateSlabKind::StandardDfgPbr {
            base_color: Vec3::splat(0.65),
            metallic: 0.4,
            roughness: micro_roughness,
            specular_f0: 0.06,
        },
    }
}

fn collapse_one_budget_node(
    op: &mut SubstrateOperator,
    slabs: &mut Vec<SubstrateSlabKind>,
    merged: &mut usize,
    pruned: &mut usize,
) -> bool {
    match op {
        SubstrateOperator::Slab(_) => false,
        SubstrateOperator::HorizontalMix { a, b, weight } => {
            if collapse_one_budget_node(a, slabs, merged, pruned) {
                return true;
            }
            if collapse_one_budget_node(b, slabs, merged, pruned) {
                return true;
            }
            let w = weight.clamp(0.0, 1.0);
            if let (SubstrateOperator::Slab(ia), SubstrateOperator::Slab(ib)) =
                (a.as_ref(), b.as_ref())
            {
                let sa = slabs
                    .get(*ia)
                    .copied()
                    .unwrap_or(SubstrateSlabKind::StandardDfgPbr {
                        base_color: Vec3::splat(0.5),
                        metallic: 0.0,
                        roughness: 0.5,
                        specular_f0: 0.04,
                    });
                let sb = slabs.get(*ib).copied().unwrap_or(sa);
                let pbr_a = approximate_slab_as_pbr(&sa);
                let pbr_b = approximate_slab_as_pbr(&sb);
                if let Some(blended) = try_blend_compatible_slabs(&pbr_a, &pbr_b, w) {
                    let idx = slabs.len();
                    slabs.push(blended);
                    *op = SubstrateOperator::Slab(idx);
                    *merged += 1;
                    return true;
                }
            }
            *op = if w < 0.5 { *a.clone() } else { *b.clone() };
            *pruned += 1;
            true
        }
        SubstrateOperator::VerticalLayer { top, bottom } => {
            if collapse_one_budget_node(bottom, slabs, merged, pruned) {
                return true;
            }
            if collapse_one_budget_node(top, slabs, merged, pruned) {
                return true;
            }
            if let (SubstrateOperator::Slab(it), SubstrateOperator::Slab(ib)) =
                (top.as_ref(), bottom.as_ref())
            {
                let top_slab =
                    slabs
                        .get(*it)
                        .copied()
                        .unwrap_or(SubstrateSlabKind::StandardDfgPbr {
                            base_color: Vec3::splat(0.5),
                            metallic: 0.0,
                            roughness: 0.5,
                            specular_f0: 0.04,
                        });
                let bot_slab = slabs.get(*ib).copied().unwrap_or(top_slab);
                // Bake top layer Fresnel/medium attenuation into a single approximated PBR closure.
                let t_eval =
                    eval_slab_internal(&top_slab, Vec3::Y, Vec3::Y, Vec3::Y, Vec2::ZERO, 0.01);
                let atten = t_eval.transmittance;
                let bot_pbr = approximate_slab_as_pbr(&bot_slab);
                let baked = match bot_pbr {
                    SubstrateSlabKind::StandardDfgPbr {
                        base_color,
                        metallic,
                        roughness,
                        specular_f0,
                    } => {
                        let top_r = match top_slab {
                            SubstrateSlabKind::ClearCoatSlab { roughness: r, .. } => r,
                            SubstrateSlabKind::RoughRefractionGlass { roughness: r, .. } => r,
                            SubstrateSlabKind::SheenFuzzSlab { roughness: r, .. } => r,
                            _ => roughness,
                        };
                        SubstrateSlabKind::StandardDfgPbr {
                            base_color: (base_color * atten
                                + t_eval.directional_reflectance * 0.25)
                                .clamp(Vec3::ZERO, Vec3::ONE),
                            metallic,
                            roughness: (roughness * 0.7 + top_r * 0.3)
                                .clamp(MIN_GGX_ROUGHNESS, 1.0),
                            specular_f0: specular_f0.max(t_eval.directional_reflectance.x.min(0.2)),
                        }
                    }
                    _ => bot_pbr,
                };
                let idx = slabs.len();
                slabs.push(baked);
                *op = SubstrateOperator::Slab(idx);
                *merged += 1;
                return true;
            }
            *op = *bottom.clone();
            *pruned += 1;
            true
        }
    }
}

fn collect_active_slab_indices(op: &SubstrateOperator) -> Vec<usize> {
    let mut indices = Vec::new();
    collect_rec(op, &mut indices);
    indices
}

fn collect_rec(op: &SubstrateOperator, out: &mut Vec<usize>) {
    match op {
        SubstrateOperator::Slab(idx) => {
            if !out.contains(idx) {
                out.push(*idx);
            }
        }
        SubstrateOperator::HorizontalMix { a, b, .. } => {
            collect_rec(a, out);
            collect_rec(b, out);
        }
        SubstrateOperator::VerticalLayer { top, bottom } => {
            collect_rec(top, out);
            collect_rec(bottom, out);
        }
    }
}

fn remap_operator_indices(op: &mut SubstrateOperator, remap: &BTreeMap<usize, usize>) {
    match op {
        SubstrateOperator::Slab(idx) => {
            if let Some(&mapped) = remap.get(idx) {
                *idx = mapped;
            }
        }
        SubstrateOperator::HorizontalMix { a, b, .. } => {
            remap_operator_indices(a, remap);
            remap_operator_indices(b, remap);
        }
        SubstrateOperator::VerticalLayer { top, bottom } => {
            remap_operator_indices(top, remap);
            remap_operator_indices(bottom, remap);
        }
    }
}

/// UE 5.9 Substrate material complexity tile classification (`SUBSTRATE_MATERIAL_TYPE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SubstrateMaterialTier {
    /// Single standard PBR slab (`8 B/px`: 4B header + 4B compact closure).
    Simple = 0,
    /// Single advanced slab (`16 B/px`: clear coat, fuzz, skin SSS, iridescence, or glass).
    Single = 1,
    /// Multi-closure vertical/horizontal composite (`4B header + 4B basis + 16B/closure`).
    Complex = 2,
    /// Contains stochastic glint or special anisotropic closures (`+4B/glint closure`).
    ComplexSpecial = 3,
}

fn classify_substrate_budget(slabs: &[SubstrateSlabKind]) -> (SubstrateMaterialTier, u8, u32) {
    let mut feature_mask = 0u8;
    let mut has_glint = false;
    let mut has_advanced = false;

    for slab in slabs {
        match slab {
            SubstrateSlabKind::StandardDfgPbr { .. } => {}
            SubstrateSlabKind::ClearCoatSlab { .. } => {
                feature_mask |= 1 << 0;
                has_advanced = true;
            }
            SubstrateSlabKind::SheenFuzzSlab { .. } => {
                feature_mask |= 1 << 1;
                has_advanced = true;
            }
            SubstrateSlabKind::DualLobeSkinSss { .. } => {
                feature_mask |= 1 << 2;
                has_advanced = true;
            }
            SubstrateSlabKind::ThinFilmIridescence { .. } => {
                feature_mask |= 1 << 3;
                has_advanced = true;
            }
            SubstrateSlabKind::RoughRefractionGlass { .. } => {
                feature_mask |= 1 << 4;
                has_advanced = true;
            }
            SubstrateSlabKind::StochasticMicrofacetGlint { .. } => {
                feature_mask |= 1 << 5;
                has_glint = true;
                has_advanced = true;
            }
        }
    }

    let count = slabs.len() as u32;
    if has_glint {
        let bytes = 8 + count * 16 + 4;
        (SubstrateMaterialTier::ComplexSpecial, feature_mask, bytes)
    } else if count > 1 {
        let bytes = 8 + count * 16;
        (SubstrateMaterialTier::Complex, feature_mask, bytes)
    } else if has_advanced {
        (SubstrateMaterialTier::Single, feature_mask, 16)
    } else if count == 1 {
        (SubstrateMaterialTier::Simple, feature_mask, 8)
    } else {
        (SubstrateMaterialTier::Simple, 0, 4)
    }
}

#[inline]
fn pack_substrate_gpu_header(
    tier: SubstrateMaterialTier,
    closure_count: u8,
    feature_mask: u8,
    bytes_per_pixel: u32,
) -> u32 {
    let tier_bits = (tier as u32) & 0x3;
    let count_bits = ((closure_count as u32) & 0xF) << 2;
    let feat_bits = ((feature_mask as u32) & 0x3F) << 6;
    let bytes_bits = (bytes_per_pixel & 0xFF) << 12;
    tier_bits | count_bits | feat_bits | bytes_bits
}

/// 16-byte GPU-aligned packed Substrate slab closure (`#008`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPackedSubstrateSlab {
    /// Packed RGBA8 base/fuzz/transmittance color in `[0..255]` (`kind_tag` in low 8 bits of `flags`).
    pub color_packed: u32,
    /// `f16`-style packed roughness + metallic/ior/mix quantized parameters.
    pub param0: u32,
    /// Secondary parameter word (thickness / film thickness / glint density).
    pub param1: u32,
    /// Flags and slab kind ID (`0..=6`).
    pub flags: u32,
}

impl GpuPackedSubstrateSlab {
    /// Pack a [`SubstrateSlabKind`] into 16 bytes for GPU Substrate material buffer upload.
    #[must_use]
    pub fn pack(slab: &SubstrateSlabKind) -> Self {
        let quant8 = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0).round() as u32 };
        let pack_rgba8 = |c: Vec3, a: f32| -> u32 {
            quant8(c.x) | (quant8(c.y) << 8) | (quant8(c.z) << 16) | (quant8(a) << 24)
        };
        let pack_2x16 = |a: f32, b: f32| -> u32 {
            let qa = (a.clamp(0.0, 65.0) * 1000.0).round() as u32;
            let qb = (b.clamp(0.0, 65.0) * 1000.0).round() as u32;
            (qa & 0xFFFF) | ((qb & 0xFFFF) << 16)
        };

        match *slab {
            SubstrateSlabKind::StandardDfgPbr {
                base_color,
                metallic,
                roughness,
                specular_f0,
            } => Self {
                color_packed: pack_rgba8(base_color, metallic),
                param0: pack_2x16(roughness, specular_f0),
                param1: 0,
                flags: 0,
            },
            SubstrateSlabKind::ClearCoatSlab {
                thickness,
                roughness,
                ior,
            } => Self {
                color_packed: pack_rgba8(Vec3::ONE, 1.0),
                param0: pack_2x16(roughness, ior),
                param1: pack_2x16(thickness, 0.0),
                flags: 1,
            },
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color,
                roughness,
            } => Self {
                color_packed: pack_rgba8(fuzz_color, 1.0),
                param0: pack_2x16(roughness, 0.0),
                param1: 0,
                flags: 2,
            },
            SubstrateSlabKind::DualLobeSkinSss {
                epidermis_albedo,
                dermis_mfp_mm,
                lobe0_roughness,
                lobe1_roughness,
                lobe_mix,
            } => Self {
                color_packed: pack_rgba8(epidermis_albedo, lobe_mix),
                param0: pack_2x16(lobe0_roughness, lobe1_roughness),
                param1: pack_rgba8(dermis_mfp_mm * 0.1, 1.0),
                flags: 3,
            },
            SubstrateSlabKind::ThinFilmIridescence {
                film_thickness_nm,
                film_ior,
                base_roughness,
            } => Self {
                color_packed: pack_rgba8(Vec3::ONE, 1.0),
                param0: pack_2x16(base_roughness, film_ior),
                param1: (film_thickness_nm.max(0.0) * 10.0).round() as u32,
                flags: 4,
            },
            SubstrateSlabKind::RoughRefractionGlass {
                transmittance_color,
                roughness,
                ior,
                thickness_cm,
            } => Self {
                color_packed: pack_rgba8(transmittance_color, 1.0),
                param0: pack_2x16(roughness, ior),
                param1: pack_2x16(thickness_cm, 0.0),
                flags: 5,
            },
            SubstrateSlabKind::StochasticMicrofacetGlint {
                flake_density_log10,
                flake_roughness,
                micro_roughness,
            } => Self {
                color_packed: pack_rgba8(Vec3::ONE, 1.0),
                param0: pack_2x16(micro_roughness, flake_roughness),
                param1: pack_2x16(flake_density_log10, 0.0),
                flags: 6,
            },
        }
    }
}

/// Output of [`SubstrateMaterialGraph::compile_and_simplify`] (`#008`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledSubstrateClosures {
    pub slabs: Vec<SubstrateSlabKind>,
    pub root: SubstrateOperator,
    pub tier: SubstrateMaterialTier,
    pub closure_count: u8,
    pub bytes_per_pixel: u32,
    pub gpu_header: u32,
    pub packed_slabs: Vec<GpuPackedSubstrateSlab>,
    pub simplified_branch_count: usize,
    pub merged_slab_count: usize,
}

impl CompiledSubstrateClosures {
    /// Evaluate the simplified BSDF stack identically to [`SubstrateMaterialGraph::evaluate_bsdf`].
    #[must_use]
    pub fn evaluate_bsdf(&self, n: Vec3, v: Vec3, l: Vec3) -> SubstrateBsdfEval {
        if self.slabs.is_empty() {
            return SubstrateBsdfEval {
                reflected_radiance_over_li: Vec3::ZERO,
                transmittance: Vec3::ONE,
                energy_sum: 1.0,
            };
        }
        let unit_n = safe_normalize(n, Vec3::Y);
        let unit_v = safe_normalize(v, unit_n);
        let unit_l = safe_normalize(l, unit_n);
        let res = eval_operator_internal(
            &self.slabs,
            &self.root,
            unit_n,
            unit_v,
            unit_l,
            Vec2::new(0.25, 0.25),
            0.01,
        );
        let total_energy = res.directional_reflectance + res.transmittance;
        SubstrateBsdfEval {
            reflected_radiance_over_li: res.brdf_cos.max(Vec3::ZERO),
            transmittance: res.transmittance.clamp(Vec3::ZERO, Vec3::ONE),
            energy_sum: total_energy.max_element().max(0.0),
        }
    }
}

// ============================================================================
// Part 3: Production WGSL Compute Kernels (Naga / wgpu 30 Validated)
// ============================================================================

/// Complete WGSL compute kernel source implementing:
/// - `MegaLightReservoir` streaming WRS sampling (`cs_megalights_wrs_sample`)
/// - Vertical slab energy-conserving Fresnel transmittance layering (`eval_vertical_layer_energy_conserving`)
/// - Thin-film iridescence RGB interference (`eval_thin_film_iridescence`)
/// - Stochastic microfacet glint NDF without moiré (`eval_stochastic_glint_ndf`)
/// - Combined Substrate closure evaluator (`cs_substrate_evaluate_closures`)
pub const MEGALIGHTS_SUBSTRATE_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const FRAC_1_SQRT_2: f32 = 0.70710678118;
const INVALID_LIGHT_ID: u32 = 0xffffffffu;

struct MegaLightsUniforms {
    dims: vec4<u32>,         // x = width, y = height, z = light_count, w = frame_index
    shading_params: vec4<f32>, // x = uv_footprint, y = film_thickness_nm, z = film_ior, w = flake_density_log10
};

struct GpuMegaLight {
    pos_radius: vec4<f32>,   // xyz = world position, w = radius
    radiance_kind: vec4<f32>, // rgb = radiance, w = kind (0=Point,1=Spot,2=Rect,3=Tri)
    dir_cone: vec4<f32>,     // xyz = spot/rect normal, w = cos_inner
    extra: vec4<f32>,        // x = cos_outer, y = rect_area, z = luma, w = power_ratio
};

struct MegaLightReservoir {
    w_sum: f32,
    selected_light: u32,
    selected_target_pdf: f32,
    m_count: u32,
};

struct GpuSurfaceHit {
    pos_depth: vec4<f32>,    // xyz = world pos, w = depth_m
    normal_rough: vec4<f32>, // xyz = normal, w = base_roughness
    albedo_metal: vec4<f32>, // rgb = base_color, w = metallic
    coat_uv: vec4<f32>,      // x = coat_thickness, y = coat_roughness, z = uv.x, w = uv.y
};

@group(0) @binding(0) var<uniform> u: MegaLightsUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuMegaLight>;
@group(0) @binding(2) var<storage, read> surfaces: array<GpuSurfaceHit>;
@group(0) @binding(3) var<storage, read_write> reservoirs: array<MegaLightReservoir>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;

fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand_u01(rng: ptr<function, u32>) -> f32 {
    *rng = pcg_hash(*rng);
    return f32(*rng & 0x00ffffffu) / 16777216.0;
}

fn luma_rec709(rgb: vec3<f32>) -> f32 {
    return dot(max(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn schlick_fresnel(f0: vec3<f32>, voh: f32) -> vec3<f32> {
    let m = pow(clamp(1.0 - voh, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * m;
}

fn ggx_ndf(alpha: f32, noh: f32) -> f32 {
    let a2 = max(alpha * alpha, 1e-8);
    let nh = clamp(noh, 0.0, 1.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-8);
}

fn eval_light_target_pdf(light: GpuMegaLight, pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let to_light = light.pos_radius.xyz - pos;
    let d2 = dot(to_light, to_light);
    if (d2 <= 1e-8) {
        return 0.0;
    }
    let d = sqrt(d2);
    let radius = max(light.pos_radius.w, 1e-4);
    if (d >= radius) {
        return 0.0;
    }
    let l_dir = to_light / d;
    let nol = max(dot(n, l_dir), 0.0);
    if (nol <= 0.0) {
        return 0.0;
    }
    let ratio = clamp(d / radius, 0.0, 1.0);
    let r2 = ratio * ratio;
    let window = max(1.0 - r2 * r2, 0.0);
    let atten = (window * window) / max(d2, 1e-4);
    var shape = 1.0;
    let kind = u32(light.radiance_kind.w + 0.5);
    if (kind == 1u) {
        let cos_angle = dot(normalize(light.dir_cone.xyz), -l_dir);
        let inner = light.dir_cone.w;
        let outer = min(light.extra.x, inner - 1e-4);
        let t = clamp((cos_angle - outer) / max(inner - outer, 1e-4), 0.0, 1.0);
        shape = t * t;
    } else if (kind >= 2u) {
        let emit_cos = max(dot(normalize(light.dir_cone.xyz), -l_dir), 0.0);
        let area = max(light.extra.y, 1e-5);
        return luma_rec709(light.radiance_kind.rgb) * nol * ((area * emit_cos) / (d2 + area / PI)) * (window * window) / PI;
    }
    return luma_rec709(light.radiance_kind.rgb) * nol * atten * shape / PI;
}

fn reservoir_update(res: ptr<function, MegaLightReservoir>, light_id: u32, weight: f32, u01: f32) {
    (*res).m_count = (*res).m_count + 1u;
    if (weight <= 0.0) {
        return;
    }
    (*res).w_sum = (*res).w_sum + weight;
    if (clamp(u01, 0.0, 0.9999999) * (*res).w_sum < weight) {
        (*res).selected_light = light_id;
        (*res).selected_target_pdf = weight;
    }
}

fn eval_thin_film_iridescence(film_thickness_nm: f32, film_ior: f32, cos_theta_i: f32, base_f0: vec3<f32>) -> vec3<f32> {
    let t = max(film_thickness_nm, 0.0);
    let eta2 = 1.0 + max(film_ior - 1.0, 0.0) * smoothstep(0.0, 30.0, t);
    let cti = clamp(cos_theta_i, 0.0, 1.0);
    let sin2_t = clamp((1.0 - cti * cti) / (eta2 * eta2), 0.0, 0.999);
    let cos_t2 = sqrt(1.0 - sin2_t);
    let r0_air = (eta2 - 1.0) / (eta2 + 1.0);
    let r12 = clamp(r0_air * r0_air + (1.0 - r0_air * r0_air) * pow(1.0 - cti, 5.0), 0.0, 0.999);
    let r23 = clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.999));
    let opd = 2.0 * eta2 * t * cos_t2;
    let lambdas = vec3<f32>(650.0, 510.0, 475.0);
    let phase = (2.0 * PI * opd) / lambdas + vec3<f32>(PI);
    let sprod = 2.0 * sqrt(vec3<f32>(r12) * r23);
    let cp = cos(phase);
    let num = vec3<f32>(r12) + r23 + sprod * cp;
    let den = max(vec3<f32>(1.0) + vec3<f32>(r12) * r23 + sprod * cp, vec3<f32>(1e-5));
    return clamp(num / den, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_stochastic_glint_ndf(local_h: vec3<f32>, uv: vec2<f32>, footprint: f32, density_log10: f32, flake_r: f32, macro_r: f32) -> f32 {
    let wh = normalize(local_h);
    if (wh.z <= 1e-4) {
        return 0.0;
    }
    let slope_h = vec2<f32>(-wh.x / wh.z, -wh.y / wh.z);
    let mr = clamp(macro_r, 0.02, 1.0);
    let sigma_m = max(mr * mr * FRAC_1_SQRT_2, 0.015);
    let macro_p22 = exp(-dot(slope_h, slope_h) / (2.0 * sigma_m * sigma_m)) / (2.0 * PI * sigma_m * sigma_m);
    let inv_cos4 = 1.0 / max(wh.z * wh.z * wh.z * wh.z, 1e-4);

    let n_flakes = pow(10.0, clamp(density_log10, 1.0, 12.0));
    let fp = clamp(footprint, 1e-5, 1.0);
    if (n_flakes * fp * fp > 8192.0) {
        return max(macro_p22 * inv_cos4, 0.0);
    }

    let cells = clamp(1.0 / fp, 1.0, 32768.0);
    let lod = clamp(floor(log2(cells)), 0.0, 14.0);
    let cell_scale = exp2(lod);
    let flakes_in_cell = max(n_flakes / (cell_scale * cell_scale), 1.0);
    let discrete_w = 1.0 / (1.0 + flakes_in_cell * 0.125);

    let grid_uv = uv * cell_scale - vec2<f32>(0.5);
    let cell_i = vec2<i32>(i32(floor(grid_uv.x)), i32(floor(grid_uv.y)));
    let h0 = pcg_hash(u32(cell_i.x) * 73856093u ^ u32(cell_i.y) * 19349663u ^ u32(lod) * 83492791u);
    let h1 = pcg_hash(h0 ^ 2654435761u);
    let u1 = clamp(f32(h0 & 0x00ffffffu) / 16777216.0, 1e-5, 0.99999);
    let u2 = f32(h1 & 0x00ffffffu) / 16777216.0;
    let mag = sqrt(-2.0 * log(u1)) * sigma_m;
    let ang = 2.0 * PI * u2;
    let delta = slope_h - vec2<f32>(mag * cos(ang), mag * sin(ang));
    let sf = max(clamp(flake_r, 0.02, 0.75) * clamp(flake_r, 0.02, 0.75) * FRAC_1_SQRT_2, 0.01);
    let flake_p22 = exp(-dot(delta, delta) / (2.0 * sf * sf)) / (2.0 * PI * sf * sf);
    let p22 = mix(macro_p22, flake_p22, discrete_w);
    return max(p22 * inv_cos4, 0.0);
}

fn eval_vertical_layer_energy_conserving(
    top_refl: vec3<f32>,
    top_fresnel: vec3<f32>,
    top_medium_trans: vec3<f32>,
    bottom_refl: vec3<f32>,
    bottom_trans: vec3<f32>,
) -> vec4<f32> {
    let t_top = clamp((vec3<f32>(1.0) - clamp(top_fresnel, vec3<f32>(0.0), vec3<f32>(1.0))) * clamp(top_medium_trans, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    let total_refl = clamp(top_refl + t_top * bottom_refl, vec3<f32>(0.0), vec3<f32>(1.0));
    let total_trans = clamp(t_top * bottom_trans, vec3<f32>(0.0), vec3<f32>(1.0));
    let energy_sum = max(max(total_refl.x + total_trans.x, total_refl.y + total_trans.y), total_refl.z + total_trans.z);
    return vec4<f32>(total_refl, energy_sum);
}

@compute @workgroup_size(8, 8, 1)
fn cs_megalights_wrs_sample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let surf = surfaces[px];
    var res = MegaLightReservoir(0.0, INVALID_LIGHT_ID, 0.0, 0u);
    if (surf.pos_depth.w <= 0.0) {
        reservoirs[px] = res;
        return;
    }

    var rng = pcg_hash(px ^ (u.dims.w * 1664525u + 1013904223u));
    let light_count = u.dims.z;
    for (var li: u32 = 0u; li < light_count; li = li + 1u) {
        let w_i = eval_light_target_pdf(lights[li], surf.pos_depth.xyz, normalize(surf.normal_rough.xyz));
        let u01 = rand_u01(&rng);
        reservoir_update(&res, li, w_i, u01);
    }
    reservoirs[px] = res;
}

@compute @workgroup_size(8, 8, 1)
fn cs_substrate_evaluate_closures(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let surf = surfaces[px];
    let res = reservoirs[px];
    if (surf.pos_depth.w <= 0.0 || res.selected_light == INVALID_LIGHT_ID || res.selected_target_pdf <= 1e-12) {
        out_radiance[px] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let light = lights[res.selected_light];
    let n = normalize(surf.normal_rough.xyz);
    let v = normalize(-surf.pos_depth.xyz);
    let l = normalize(light.pos_radius.xyz - surf.pos_depth.xyz);
    let half_vec = normalize(v + l);
    let nov = max(dot(n, v), 0.0);
    let voh = max(dot(v, half_vec), 0.0);
    let noh = max(dot(n, half_vec), 0.0);

    let irid_f = eval_thin_film_iridescence(u.shading_params.y, u.shading_params.z, voh, vec3<f32>(0.04));
    let glint_d = eval_stochastic_glint_ndf(vec3<f32>(0.0, 0.0, max(noh, 1e-4)), surf.coat_uv.zw, u.shading_params.x, u.shading_params.w, 0.12, surf.normal_rough.w);
    let coat_t = exp(-0.08 * max(surf.coat_uv.x, 0.0));
    let base_f0 = mix(vec3<f32>(0.04), surf.albedo_metal.rgb, surf.albedo_metal.w);
    let base_refl = mix(surf.albedo_metal.rgb, schlick_fresnel(base_f0, nov), 0.5) * clamp(glint_d * 0.01 + 0.5, 0.0, 1.0);

    let layered = eval_vertical_layer_energy_conserving(irid_f * 0.25, irid_f, vec3<f32>(coat_t), base_refl, vec3<f32>(0.0));
    let unbiased_w = res.w_sum / res.selected_target_pdf;
    let lit = layered.rgb * light.radiance_kind.rgb * unbiased_w * max(dot(n, l), 0.0);
    out_radiance[px] = vec4<f32>(lit, layered.w);
}
"#;

// ============================================================================
// Part 4: Verification & Adversarial Unit Tests (>= 16 Tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lights() -> Vec<MegaLightSource> {
        vec![
            MegaLightSource {
                id: 0,
                position: Vec3::new(1.5, 2.5, 0.5),
                radiance_rgb: Vec3::new(12.0, 9.0, 6.0),
                radius: 10.0,
                kind: MegaLightKind::Point,
            },
            MegaLightSource {
                id: 1,
                position: Vec3::new(-1.0, 3.0, 0.0),
                radiance_rgb: Vec3::new(4.0, 10.0, 16.0),
                radius: 12.0,
                kind: MegaLightKind::Spot {
                    dir: Vec3::new(0.25, -1.0, 0.0).normalize(),
                    cos_inner: 0.92,
                    cos_outer: 0.70,
                },
            },
            MegaLightSource {
                id: 2,
                position: Vec3::new(0.0, 2.2, 1.8),
                radiance_rgb: Vec3::new(14.0, 6.0, 10.0),
                radius: 10.0,
                kind: MegaLightKind::RectArea {
                    normal: Vec3::new(0.0, -0.8, -0.6).normalize(),
                    tangent: Vec3::X,
                    half_extents: Vec2::new(0.6, 0.4),
                },
            },
            MegaLightSource {
                id: 3,
                position: Vec3::ZERO,
                radiance_rgb: Vec3::new(8.0, 11.0, 5.0),
                radius: 12.0,
                kind: MegaLightKind::EmissiveTriangle {
                    v0: Vec3::new(-0.8, 2.0, -1.2),
                    v1: Vec3::new(0.8, 2.0, -1.2),
                    v2: Vec3::new(0.0, 2.4, -0.4),
                },
            },
        ]
    }

    struct LcgRng(u64);
    impl LcgRng {
        fn next_u01(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (((self.0 >> 32) & 0x00ff_ffff) as f32) / 16_777_216.0
        }
        fn next_usize(&mut self, len: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            ((self.0 >> 32) as usize) % len
        }
    }

    #[test]
    fn megalights_wrs_unbiased_monte_carlo_expectation() {
        let lights = test_lights();
        let pos = Vec3::ZERO;
        let normal = Vec3::Y;

        let exact_sum: Vec3 = lights
            .iter()
            .map(|l| evaluate_unshadowed_contribution_rgb(l, pos, normal))
            .sum();
        assert!(exact_sum.length() > 0.1);

        let trials = 12_000_usize;
        let mut rng = LcgRng(0xDEAD_BEEF_CAFE_BABEu64);
        let mut accum = Vec3::ZERO;

        for _ in 0..trials {
            let mut res = MegaLightReservoir::new();
            for light in &lights {
                let w = evaluate_unshadowed_contribution_weight(light, pos, normal);
                res.update(light.id, w, rng.next_u01());
            }
            let selected_id = res.selected_light.expect("must select a positive light");
            let selected_light = lights.iter().find(|l| l.id == selected_id).unwrap();
            let contrib = evaluate_unshadowed_contribution_rgb(selected_light, pos, normal);
            accum += contrib * res.finalize_unbiased_weight();
        }

        let estimate = accum / (trials as f32);
        let rel_err = (estimate - exact_sum).length() / exact_sum.length();
        assert!(
            rel_err < 0.025,
            "WRS Monte Carlo estimate {estimate:?} diverged from exact {exact_sum:?} (rel_err={rel_err})"
        );
    }

    #[test]
    fn megalights_ris_reservoir_with_proposal_pdf_unbiased_expectation() {
        let mut lights = test_lights();
        for i in 4..16_u32 {
            let a = (i as f32) * 0.4;
            lights.push(MegaLightSource {
                id: i,
                position: Vec3::new(a.cos() * 2.5, 2.0, a.sin() * 2.5),
                radiance_rgb: Vec3::new(5.0 + (i % 3) as f32, 4.0, 7.0),
                radius: 10.0,
                kind: MegaLightKind::Point,
            });
        }
        let pos = Vec3::ZERO;
        let normal = Vec3::Y;
        let exact_sum: Vec3 = lights
            .iter()
            .map(|l| evaluate_unshadowed_contribution_rgb(l, pos, normal))
            .sum();

        let trials = 20_000_usize;
        let candidates_m = 4_usize;
        let n_f = lights.len() as f32;
        let mut rng = LcgRng(0x1234_5678_9ABC_DEF0u64);
        let mut accum = Vec3::ZERO;

        for _ in 0..trials {
            let mut res = MegaLightReservoir::new();
            for _ in 0..candidates_m {
                let idx = rng.next_usize(lights.len());
                let light = &lights[idx];
                let p_hat = evaluate_unshadowed_contribution_weight(light, pos, normal);
                // Uniform proposal q = 1/N -> ris_weight = p_hat * N.
                res.update_with_pdf(light.id, p_hat * n_f, p_hat, rng.next_u01());
            }
            if let Some(id) = res.selected_light {
                let light = lights.iter().find(|l| l.id == id).unwrap();
                accum += evaluate_unshadowed_contribution_rgb(light, pos, normal)
                    * res.finalize_ris_unbiased_weight();
            }
        }

        let estimate = accum / (trials as f32);
        let rel_err = (estimate - exact_sum).length() / exact_sum.length();
        assert!(
            rel_err < 0.03,
            "RIS Monte Carlo estimate {estimate:?} diverged from exact {exact_sum:?} (rel_err={rel_err})"
        );
    }

    #[test]
    fn megalights_range_windowing_spot_cone_and_horizon_clamping() {
        let point = MegaLightSource {
            id: 1,
            position: Vec3::new(0.0, 5.0, 0.0),
            radiance_rgb: Vec3::splat(10.0),
            radius: 5.0,
            kind: MegaLightKind::Point,
        };
        assert_eq!(
            evaluate_unshadowed_contribution_weight(&point, Vec3::ZERO, Vec3::Y),
            0.0,
            "exactly at radius boundary must window to 0.0"
        );
        assert_eq!(
            evaluate_unshadowed_contribution_weight(&point, Vec3::new(0.0, 2.0, 0.0), Vec3::NEG_Y),
            0.0,
            "light behind surface normal must clamp to 0.0"
        );

        let spot = MegaLightSource {
            id: 2,
            position: Vec3::new(0.0, 3.0, 0.0),
            radiance_rgb: Vec3::splat(10.0),
            radius: 10.0,
            kind: MegaLightKind::Spot {
                dir: Vec3::NEG_Y,
                cos_inner: 0.95,
                cos_outer: 0.80,
            },
        };
        let center_w = evaluate_unshadowed_contribution_weight(&spot, Vec3::ZERO, Vec3::Y);
        let outside_w =
            evaluate_unshadowed_contribution_weight(&spot, Vec3::new(5.0, 0.0, 0.0), Vec3::Y);
        assert!(center_w > 0.0);
        assert_eq!(outside_w, 0.0);
    }

    #[test]
    fn light_power_delta_selective_invalidation_preserves_unaffected_reservoirs() {
        let mut lights = test_lights();
        let mut tracker = LightPowerDeltaTracker::default();

        // Frame 0 baseline.
        tracker.update_frame(&lights);

        // Build two reservoirs: pixel A selected light 0 (steady), pixel B selected light 1 (will move & flicker).
        let mut res_steady = MegaLightReservoir::new();
        res_steady.update_with_pdf(0, 8.0, 2.0, 0.1);
        res_steady.m_count = 12;

        let mut res_changing = MegaLightReservoir::new();
        res_changing.update_with_pdf(1, 8.0, 2.0, 0.1);
        res_changing.m_count = 12;

        // Frame 1: ONLY light 1 moves 2.5m and flickers 8x brighter; lights 0, 2, 3 are unchanged!
        lights[1].position += Vec3::new(2.5, 0.0, 0.0);
        lights[1].radiance_rgb *= 8.0;
        tracker.update_frame(&lights);

        let conf_steady = tracker.apply_selective_history_to_reservoir(&mut res_steady);
        let conf_changing = tracker.apply_selective_history_to_reservoir(&mut res_changing);

        assert!((conf_steady - 1.0).abs() < 1e-6);
        assert_eq!(res_steady.selected_light, Some(0));
        assert_eq!(
            res_steady.m_count, 12,
            "steady light must keep 100% history"
        );

        assert!(conf_changing < 0.05);
        assert!(
            res_changing.selected_light.is_none(),
            "teleported/flickered light reservoir must be selectively invalidated"
        );
    }

    #[test]
    fn light_power_delta_smooth_dimming_rescales_reservoir_weight() {
        let mut lights = test_lights();
        let mut tracker = LightPowerDeltaTracker::default();
        tracker.update_frame(&lights);

        let mut res = MegaLightReservoir::new();
        res.update_with_pdf(0, 10.0, 2.5, 0.1);
        res.m_count = 10;

        // Dim light 0 to half brightness without moving it.
        lights[0].radiance_rgb *= 0.5;
        tracker.update_frame(&lights);

        let delta = tracker.delta_for_light(0).unwrap();
        assert!((delta.power_history_ratio - 2.0).abs() < 1e-4);
        assert!((delta.rescale_ratio - 0.5).abs() < 1e-4);

        let conf = tracker.apply_selective_history_to_reservoir(&mut res);
        assert!(conf > 0.1 && conf < 1.0);
        assert!((res.w_sum - 5.0).abs() < 1e-4);
        assert_eq!(res.selected_light, Some(0));
    }

    #[test]
    fn hybrid_screen_trace_early_out_and_ray_trace_fallback() {
        // Screen trace hits occluder at 2.0m before light at 8.0m -> early out without HW RT!
        let early = resolve_hybrid_visibility(Some(2.0), 6.0, Some(false), 8.0);
        assert_eq!(early.tier, VisibilityTraceTier::ScreenSpaceHzb);
        assert_eq!(early.visibility, 0.0);

        // Screen trace misses -> falls back to HW ray trace unoccluded / occluded.
        let miss_lit = resolve_hybrid_visibility(None, 6.0, Some(false), 8.0);
        assert_eq!(miss_lit.tier, VisibilityTraceTier::HardwareRayTrace);
        assert_eq!(miss_lit.visibility, 1.0);

        let miss_occluded = resolve_hybrid_visibility(Some(7.5), 6.0, Some(true), 8.0);
        assert_eq!(miss_occluded.tier, VisibilityTraceTier::HardwareRayTrace);
        assert_eq!(miss_occluded.visibility, 0.0);
    }

    #[test]
    fn bilateral_3x3_denoiser_preserves_edges_and_smooths_flat_noise() {
        // 4x3 grid: left 2 columns = foreground depth 2.0m, dark; right 2 columns = background depth 12.0m, bright.
        let mut pixels = Vec::with_capacity(12);
        for y in 0..3 {
            for x in 0..4 {
                let is_right = x >= 2;
                let noise = if (x + y) % 2 == 0 { 0.2 } else { -0.2 };
                pixels.push(DenoiserSample3x3 {
                    lighting: if is_right {
                        Vec3::splat(10.0 + noise)
                    } else {
                        Vec3::splat(0.5 + noise * 0.25)
                    },
                    depth_m: if is_right { 12.0 } else { 2.0 },
                    normal: if is_right { Vec3::X } else { Vec3::Y },
                    albedo: if is_right {
                        Vec3::new(0.9, 0.2, 0.2)
                    } else {
                        Vec3::new(0.2, 0.9, 0.2)
                    },
                    temporal_variance: 0.5,
                });
            }
        }

        let denoised =
            denoise_megalights_bilateral_3x3(&pixels, 4, 3, BilateralDenoiserParams::default());
        assert_eq!(denoised.len(), 12);
        // Dark foreground pixel right next to bright background must NOT leak bright radiance.
        let fg_edge = denoised[4 + 1].x;
        let bg_edge = denoised[4 + 2].x;
        assert!(
            fg_edge < 0.7,
            "foreground edge leaked bright background: {fg_edge}"
        );
        assert!(
            bg_edge > 9.5,
            "background edge dimmed by foreground: {bg_edge}"
        );

        // Flat 3x3 noisy patch must smooth closer to mean 1.0.
        let mut flat = Vec::with_capacity(9);
        for i in 0..9 {
            let v = if i % 2 == 0 { 1.6 } else { 0.4 };
            flat.push(DenoiserSample3x3 {
                lighting: Vec3::splat(v),
                depth_m: 5.0,
                normal: Vec3::Y,
                albedo: Vec3::splat(0.5),
                temporal_variance: 1.0,
            });
        }
        let flat_out =
            denoise_megalights_bilateral_3x3(&flat, 3, 3, BilateralDenoiserParams::default());
        assert!((flat_out[4].x - 1.0).abs() < (flat[4].lighting.x - 1.0).abs());
    }

    #[test]
    fn megalights_tile_complexity_heatmap_scales_with_lights_and_tier() {
        let cheap = MegaLightsTileComplexity::evaluate(TileComplexityInput {
            tile_coord: [0, 0],
            culled_light_count: 2,
            area_light_count: 0,
            samples_per_pixel: 1,
            ray_traces_dispatched: 1,
            screen_traces_accepted: 1,
            material_complexity_tier: 0,
            max_sampling_cost: 32.0,
        });
        let heavy = MegaLightsTileComplexity::evaluate(TileComplexityInput {
            tile_coord: [1, 2],
            culled_light_count: 24,
            area_light_count: 8,
            samples_per_pixel: 4,
            ray_traces_dispatched: 24,
            screen_traces_accepted: 8,
            material_complexity_tier: 3,
            max_sampling_cost: 32.0,
        });

        assert!(heavy.raw_sampling_cost > cheap.raw_sampling_cost * 5.0);
        assert!(heavy.normalized_cost > cheap.normalized_cost);
        assert!(
            cheap.heatmap_rgba[2] > cheap.heatmap_rgba[0],
            "low cost must be cool blue"
        );
        assert!(
            heavy.heatmap_rgba[0] > heavy.heatmap_rgba[2],
            "high cost must be hot red"
        );
    }

    #[test]
    fn substrate_vertical_layer_strict_energy_conservation_furnace_sweep() {
        let slabs = vec![
            SubstrateSlabKind::ClearCoatSlab {
                thickness: 0.25,
                roughness: 0.04,
                ior: 1.5,
            },
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color: Vec3::new(0.95, 0.85, 0.9),
                roughness: 0.35,
            },
            SubstrateSlabKind::ThinFilmIridescence {
                film_thickness_nm: 380.0,
                film_ior: 1.45,
                base_roughness: 0.12,
            },
            SubstrateSlabKind::RoughRefractionGlass {
                transmittance_color: Vec3::new(0.95, 0.98, 0.99),
                roughness: 0.15,
                ior: 1.52,
                thickness_cm: 0.5,
            },
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::ONE,
                metallic: 0.0,
                roughness: 0.4,
                specular_f0: 0.04,
            },
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::ONE,
                metallic: 1.0,
                roughness: 0.03,
                specular_f0: 0.04,
            },
        ];

        let stacked_dielectric = SubstrateMaterialGraph::new(
            slabs.clone(),
            SubstrateOperator::VerticalLayer {
                top: Box::new(SubstrateOperator::Slab(0)),
                bottom: Box::new(SubstrateOperator::VerticalLayer {
                    top: Box::new(SubstrateOperator::Slab(1)),
                    bottom: Box::new(SubstrateOperator::VerticalLayer {
                        top: Box::new(SubstrateOperator::Slab(2)),
                        bottom: Box::new(SubstrateOperator::VerticalLayer {
                            top: Box::new(SubstrateOperator::Slab(3)),
                            bottom: Box::new(SubstrateOperator::Slab(4)),
                        }),
                    }),
                }),
            },
        );

        let coated_mirror_metal = SubstrateMaterialGraph::new(
            slabs,
            SubstrateOperator::VerticalLayer {
                top: Box::new(SubstrateOperator::Slab(0)),
                bottom: Box::new(SubstrateOperator::Slab(5)),
            },
        );

        let n = Vec3::Y;
        for iv in 0..10 {
            let theta_v = (iv as f32) * 0.088; // 0 to ~80 deg
            let v = Vec3::new(theta_v.sin(), theta_v.cos(), 0.0).normalize();
            for il in 0..10 {
                let theta_l = (il as f32) * 0.088;
                let l = Vec3::new(-theta_l.sin(), theta_l.cos(), 0.15).normalize();

                for graph in [&stacked_dielectric, &coated_mirror_metal] {
                    let eval = graph.evaluate_bsdf(n, v, l);
                    assert!(eval.energy_sum.is_finite());
                    assert!(
                        eval.energy_sum <= 1.0 + 1e-4,
                        "energy conservation violated: energy_sum={} at iv={iv}, il={il}",
                        eval.energy_sum
                    );
                    assert!(eval.transmittance.min_element() >= 0.0);
                    assert!(eval.transmittance.max_element() <= 1.0 + 1e-4);
                    assert!(eval.reflected_radiance_over_li.min_element() >= 0.0);
                }
            }
        }
    }

    #[test]
    fn substrate_horizontal_mix_endpoints_and_convex_combination() {
        let slabs = vec![
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::new(0.9, 0.1, 0.1),
                metallic: 0.0,
                roughness: 0.7,
                specular_f0: 0.04,
            },
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::new(0.1, 0.8, 0.9),
                metallic: 1.0,
                roughness: 0.15,
                specular_f0: 0.04,
            },
        ];

        let g0 = SubstrateMaterialGraph::new(
            slabs.clone(),
            SubstrateOperator::HorizontalMix {
                a: Box::new(SubstrateOperator::Slab(0)),
                b: Box::new(SubstrateOperator::Slab(1)),
                weight: 0.0,
            },
        );
        let g1 = SubstrateMaterialGraph::new(
            slabs.clone(),
            SubstrateOperator::HorizontalMix {
                a: Box::new(SubstrateOperator::Slab(0)),
                b: Box::new(SubstrateOperator::Slab(1)),
                weight: 1.0,
            },
        );
        let g_mid = SubstrateMaterialGraph::new(
            slabs.clone(),
            SubstrateOperator::HorizontalMix {
                a: Box::new(SubstrateOperator::Slab(0)),
                b: Box::new(SubstrateOperator::Slab(1)),
                weight: 0.5,
            },
        );
        let ga = SubstrateMaterialGraph::new(slabs.clone(), SubstrateOperator::Slab(0));
        let gb = SubstrateMaterialGraph::new(slabs, SubstrateOperator::Slab(1));

        let n = Vec3::Y;
        let v = Vec3::new(0.2, 0.9, 0.3).normalize();
        let l = Vec3::new(-0.2, 0.9, 0.3).normalize();

        let ea = ga.evaluate_bsdf(n, v, l);
        let eb = gb.evaluate_bsdf(n, v, l);
        let e0 = g0.evaluate_bsdf(n, v, l);
        let e1 = g1.evaluate_bsdf(n, v, l);
        let em = g_mid.evaluate_bsdf(n, v, l);

        assert!((e0.reflected_radiance_over_li - ea.reflected_radiance_over_li).length() < 1e-6);
        assert!((e1.reflected_radiance_over_li - eb.reflected_radiance_over_li).length() < 1e-6);
        let expected_mid = (ea.reflected_radiance_over_li + eb.reflected_radiance_over_li) * 0.5;
        assert!((em.reflected_radiance_over_li - expected_mid).length() < 1e-5);
        assert!(em.energy_sum <= 1.0 + 1e-4);
    }

    #[test]
    fn substrate_thin_film_iridescence_wavelength_and_angle_shift() {
        let c150 = evaluate_thin_film_iridescence_rgb(150.0, 1.45, 0.95, Vec3::splat(0.04));
        let c320 = evaluate_thin_film_iridescence_rgb(320.0, 1.45, 0.95, Vec3::splat(0.04));
        let c520 = evaluate_thin_film_iridescence_rgb(520.0, 1.45, 0.95, Vec3::splat(0.04));
        let c_grazing = evaluate_thin_film_iridescence_rgb(320.0, 1.45, 0.25, Vec3::splat(0.04));

        assert!((c150 - c320).length() > 0.02);
        assert!((c320 - c520).length() > 0.02);
        assert!((c320 - c_grazing).length() > 0.05);
        for c in [c150, c320, c520, c_grazing] {
            assert!(c.min_element() >= 0.0 && c.max_element() <= 1.0 + 1e-6);
        }
    }

    #[test]
    fn substrate_rough_refraction_beer_lambert_and_mip_blur() {
        let view = RoughRefractionViewContext {
            n_dot_v: 0.9,
            view_distance_cm: 120.0,
            viewport_height_px: 1080.0,
            fov_y_radians: 1.0,
        };
        let thin =
            compute_rough_refraction_blur_mip(Vec3::new(0.85, 0.45, 0.20), 0.35, 1.5, 0.5, view);
        let thick =
            compute_rough_refraction_blur_mip(Vec3::new(0.85, 0.45, 0.20), 0.35, 1.5, 3.0, view);
        let rougher =
            compute_rough_refraction_blur_mip(Vec3::new(0.85, 0.45, 0.20), 0.80, 1.5, 3.0, view);

        assert!(thick.beer_lambert_transmittance.x < thin.beer_lambert_transmittance.x);
        assert!(thick.beer_lambert_transmittance.z < thick.beer_lambert_transmittance.x);
        assert!(thick.blur_mip_level > thin.blur_mip_level);
        assert!(rougher.blur_mip_level > thick.blur_mip_level);
    }

    #[test]
    fn substrate_dual_lobe_skin_sss_chromatic_mfp_and_energy() {
        let skin = SubstrateMaterialGraph::new(
            vec![SubstrateSlabKind::DualLobeSkinSss {
                epidermis_albedo: Vec3::new(0.82, 0.62, 0.52),
                dermis_mfp_mm: Vec3::new(3.6, 1.1, 0.6),
                lobe0_roughness: 0.22,
                lobe1_roughness: 0.65,
                lobe_mix: 0.35,
            }],
            SubstrateOperator::Slab(0),
        );

        // Grazing terminator light where red dermis scatter dominates blue.
        let eval = skin.evaluate_bsdf(
            Vec3::Y,
            Vec3::new(0.0, 0.9, 0.43).normalize(),
            Vec3::new(0.99, 0.08, 0.0).normalize(),
        );
        assert!(eval.reflected_radiance_over_li.x > eval.reflected_radiance_over_li.z);
        assert!(eval.energy_sum <= 1.0 + 1e-4);
    }

    #[test]
    fn substrate_stochastic_glint_ndf_positive_finite_and_converges_without_moire() {
        let local_h = Vec3::new(0.08, 0.04, 0.995).normalize();
        let mut close_vals = Vec::new();
        for i in 0..16 {
            let uv = Vec2::new(0.1 + (i as f32) * 0.017, 0.2 + (i as f32) * 0.013);
            let d = evaluate_stochastic_glint_ndf(local_h, uv, 0.004, 6.0, 0.06, 0.35);
            assert!(d.is_finite() && d >= 0.0);
            close_vals.push(d);
        }
        let min_c = close_vals.iter().copied().fold(f32::INFINITY, f32::min);
        let max_c = close_vals.iter().copied().fold(0.0_f32, f32::max);
        assert!(
            max_c > min_c,
            "close-range glints should vary stochastically across cells"
        );

        // Coarse far-field footprint converges smoothly to deterministic macro NDF without moiré.
        let far_a =
            evaluate_stochastic_glint_ndf(local_h, Vec2::new(0.11, 0.23), 0.6, 8.0, 0.06, 0.35);
        let far_b =
            evaluate_stochastic_glint_ndf(local_h, Vec2::new(0.77, 0.61), 0.6, 8.0, 0.06, 0.35);
        assert!(far_a.is_finite() && far_a > 0.0);
        assert!(
            (far_a - far_b).abs() / far_a.max(1e-4) < 0.02,
            "far-field glint NDF should converge to moiré-free macro Beckmann: {far_a} vs {far_b}"
        );
    }

    #[test]
    fn substrate_topological_simplifier_prunes_merges_and_enforces_budget() {
        let slabs = vec![
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::new(0.8, 0.2, 0.2),
                metallic: 0.0,
                roughness: 0.4,
                specular_f0: 0.04,
            },
            SubstrateSlabKind::StandardDfgPbr {
                base_color: Vec3::new(0.2, 0.2, 0.8),
                metallic: 1.0,
                roughness: 0.2,
                specular_f0: 0.04,
            },
            SubstrateSlabKind::ClearCoatSlab {
                thickness: 0.15,
                roughness: 0.05,
                ior: 1.5,
            },
            SubstrateSlabKind::SheenFuzzSlab {
                fuzz_color: Vec3::new(0.9, 0.9, 0.95),
                roughness: 0.5,
            },
            SubstrateSlabKind::StochasticMicrofacetGlint {
                flake_density_log10: 6.5,
                flake_roughness: 0.08,
                micro_roughness: 0.3,
            },
            // Dead zero-weight slab 5
            SubstrateSlabKind::ThinFilmIridescence {
                film_thickness_nm: 350.0,
                film_ior: 1.4,
                base_roughness: 0.2,
            },
        ];

        // Graph: Vertical(ClearCoat(2), HorizontalMix(Mix(Slab0, Slab1, 0.5), Vertical(Fuzz(3), Mix(Glint(4), ThinFilm(5), weight=0.0)), 0.4))
        let graph = SubstrateMaterialGraph::new(
            slabs,
            SubstrateOperator::VerticalLayer {
                top: Box::new(SubstrateOperator::Slab(2)),
                bottom: Box::new(SubstrateOperator::HorizontalMix {
                    a: Box::new(SubstrateOperator::HorizontalMix {
                        a: Box::new(SubstrateOperator::Slab(0)),
                        b: Box::new(SubstrateOperator::Slab(1)),
                        weight: 0.5,
                    }),
                    b: Box::new(SubstrateOperator::VerticalLayer {
                        top: Box::new(SubstrateOperator::Slab(3)),
                        bottom: Box::new(SubstrateOperator::HorizontalMix {
                            a: Box::new(SubstrateOperator::Slab(4)),
                            b: Box::new(SubstrateOperator::Slab(5)),
                            weight: 0.0,
                        }),
                    }),
                    weight: 0.4,
                }),
            },
        );

        let full_compiled = graph.compile_and_simplify(6);
        assert!(
            full_compiled.simplified_branch_count >= 1,
            "zero-weight ThinFilm branch must prune"
        );
        assert!(
            full_compiled.merged_slab_count >= 1,
            "adjacent PBR HorizontalMix must merge"
        );
        assert!(full_compiled.slabs.len() <= 4);
        assert_eq!(full_compiled.tier, SubstrateMaterialTier::ComplexSpecial);
        assert_eq!(full_compiled.packed_slabs.len(), full_compiled.slabs.len());

        let mobile_2 = graph.compile_and_simplify(2);
        assert!(mobile_2.slabs.len() <= 2);
        assert!(mobile_2.bytes_per_pixel <= full_compiled.bytes_per_pixel);
        let eval_2 = mobile_2.evaluate_bsdf(Vec3::Y, Vec3::Y, Vec3::Y);
        assert!(eval_2.energy_sum <= 1.0 + 1e-4);

        let mobile_1 = graph.compile_and_simplify(1);
        assert!(mobile_1.slabs.len() <= 1);
        assert!(mobile_1.bytes_per_pixel <= 16);
        let eval_1 = mobile_1.evaluate_bsdf(Vec3::Y, Vec3::Y, Vec3::Y);
        assert!(eval_1.energy_sum <= 1.0 + 1e-4);
    }

    #[test]
    fn megalights_substrate_wgsl_parses_and_validates_on_wgpu() {
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("struct MegaLightReservoir"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn reservoir_update"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn eval_vertical_layer_energy_conserving"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn eval_thin_film_iridescence"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn eval_stochastic_glint_ndf"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn cs_megalights_wrs_sample"));
        assert!(MEGALIGHTS_SUBSTRATE_WGSL.contains("fn cs_substrate_evaluate_closures"));

        let instance = wgpu::Instance::default();
        let mut validated_on_device = false;
        if let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            && let Ok((device, _queue)) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("megalights_substrate_wgsl_validation"),
                source: wgpu::ShaderSource::Wgsl(MEGALIGHTS_SUBSTRATE_WGSL.into()),
            });
            let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("megalights_wrs_pipeline_validation"),
                layout: None,
                module: &module,
                entry_point: Some("cs_megalights_wrs_sample"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            let _substrate_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("substrate_eval_pipeline_validation"),
                    layout: None,
                    module: &module,
                    entry_point: Some("cs_substrate_evaluate_closures"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "MEGALIGHTS_SUBSTRATE_WGSL failed wgpu/naga validation: {err:?}"
            );
            validated_on_device = true;
        }
        if cfg!(target_os = "macos") {
            assert!(
                validated_on_device,
                "macOS Metal GPU device should validate both WGSL compute pipelines"
            );
        }
    }
}
