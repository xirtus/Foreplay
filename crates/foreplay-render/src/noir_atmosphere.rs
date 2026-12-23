//! Clean-Room Cyberpunk Noir Atmosphere, Volumetric Rain & Quality-Tier Culler (`MPL-2.0`).
//!
//! Clean-room Rust + WGSL implementation derived from the *DYSTOPIA // CODE NULL*
//! (`dystopia-noir`) and `cybercity-main` WebGPU/TSL architecture audit:
//! - [`NoirQualityTier`] (`Ultra`, `High`, `Medium`, `Low`, `BatterySaver`) &
//!   [`NoirDetailRangeCuller`] with hysteresis and Bayer dithered LOD fading.
//! - [`NoirAtmosphereConfig`] & analytical CPU/WGSL-parity evaluators:
//!   - [`eval_noir_height_fog`]: exponential height-layered cyber-haze + street-level low mist.
//!   - [`eval_wet_puddle_ripple`]: multi-octave jittered puddle ripple normal perturbation +
//!     wetness porosity darkening, roughness collapse, and Schlick Fresnel (`F0 = 0.02`).
//!   - [`eval_searchlight_rain_beam`]: volumetric spotlight cone attenuation with Henyey-Greenstein
//!     scatter, falling rain-streak modulation, and Beer-Lambert fog extinction.
//! - [`NoirFeelSpec::to_feel_spec_knobs`] exporting live `noir.*` parameters into `foreplay-ir`.
//! - [`NOIR_CYBER_ATMOSPHERE_WGSL`]: `wgpu`/naga-verified compute + vertex/fragment WGSL shader.

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

/// Wet water-film normal-incidence Fresnel reflectance (`IOR = 1.333`, `((1-1.333)/(1+1.333))^2`).
pub const NOIR_WET_F0: f32 = 0.02;

/// Default city block pitch in meters (`CityLayout.js`).
pub const NOIR_CITY_PITCH_M: f32 = 86.0;

/// Default buildable lot size in meters (`CityLayout.js`).
pub const NOIR_CITY_BLOCK_SIZE_M: f32 = 70.0;

/// Default street width between curbs in meters (`CityLayout.js`).
pub const NOIR_CITY_ROAD_WIDTH_M: f32 = 16.0;

/// Default $L_4$ superellipse island coast radius in meters (`island.js`).
pub const NOIR_ISLAND_COAST_RADIUS_M: f32 = 3520.0;

/// Hardware/power-aware rendering quality tiers for dense wet cyber-cities.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum NoirQualityTier {
    /// Aggressive battery and iGPU survival preset (disables SSR, minimizes beams/rain).
    BatterySaver,
    /// Minimum desktop/low-spec WebGPU preset (`0.5x` render scale, `6,000` rain streaks).
    Low,
    /// Balanced integrated-GPU / laptop preset (`0.6x` render scale, SSR + `10,000` rain streaks).
    Medium,
    /// Default desktop WebGPU patrol preset (`0.82x` render scale, `16,000` rain streaks).
    #[default]
    High,
    /// Maximum fidelity desktop GPU preset (`1.0x` scale, `4096` shadows, `24,000` rain streaks).
    Ultra,
}

/// Concrete per-tier draw-distance, particle, shadow, and SSR budgets.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoirTierBudget {
    /// Selected quality tier.
    pub tier: NoirQualityTier,
    /// Base draw-distance cutoff for building facade kits, props, and street furniture (meters).
    pub building_detail_m: f32,
    /// Base draw-distance cutoff for neon signs, lightboxes, and holographic billboards (meters).
    pub neon_sign_m: f32,
    /// Active GPU rain streak instance count across near/mid/fine layers.
    pub rain_particle_count: u32,
    /// Volumetric searchlight/god-ray cone ray-march or sample step count.
    pub volumetric_beam_samples: u32,
    /// Enables half-resolution screen-space wet-asphalt reflections.
    pub wet_ssr_enabled: bool,
    /// Internal scene render scale multiplier relative to display target.
    pub render_scale: f32,
    /// Primary directional/spotlight shadow map dimension in texels.
    pub shadow_map_size: u32,
    /// Maximum active volumetric haze point-light contributors per frame.
    pub haze_max_lights: u32,
    /// Maximum SSR ray-march distance in meters when `wet_ssr_enabled` is true.
    pub ssr_distance_m: f32,
    /// Default detail-range distance multiplier (`[0.75..=2.0]`).
    pub detail_range_scale: f32,
}

impl NoirQualityTier {
    /// Return the exact rendering budget for this quality tier.
    #[must_use]
    pub const fn budget(self) -> NoirTierBudget {
        match self {
            Self::Ultra => NoirTierBudget {
                tier: Self::Ultra,
                building_detail_m: 680.0,
                neon_sign_m: 960.0,
                rain_particle_count: 24_000,
                volumetric_beam_samples: 10,
                wet_ssr_enabled: true,
                render_scale: 1.0,
                shadow_map_size: 4096,
                haze_max_lights: 40,
                ssr_distance_m: 85.0,
                detail_range_scale: 2.0,
            },
            Self::High => NoirTierBudget {
                tier: Self::High,
                building_detail_m: 520.0,
                neon_sign_m: 760.0,
                rain_particle_count: 16_000,
                volumetric_beam_samples: 6,
                wet_ssr_enabled: true,
                render_scale: 0.82,
                shadow_map_size: 2048,
                haze_max_lights: 24,
                ssr_distance_m: 58.0,
                detail_range_scale: 2.0,
            },
            Self::Medium => NoirTierBudget {
                tier: Self::Medium,
                building_detail_m: 380.0,
                neon_sign_m: 560.0,
                rain_particle_count: 10_000,
                volumetric_beam_samples: 4,
                wet_ssr_enabled: true,
                render_scale: 0.60,
                shadow_map_size: 2048,
                haze_max_lights: 12,
                ssr_distance_m: 38.4,
                detail_range_scale: 1.5,
            },
            Self::Low => NoirTierBudget {
                tier: Self::Low,
                building_detail_m: 240.0,
                neon_sign_m: 380.0,
                rain_particle_count: 6_000,
                volumetric_beam_samples: 3,
                wet_ssr_enabled: false,
                render_scale: 0.50,
                shadow_map_size: 1024,
                haze_max_lights: 0,
                ssr_distance_m: 0.0,
                detail_range_scale: 1.0,
            },
            Self::BatterySaver => NoirTierBudget {
                tier: Self::BatterySaver,
                building_detail_m: 160.0,
                neon_sign_m: 260.0,
                rain_particle_count: 2_500,
                volumetric_beam_samples: 2,
                wet_ssr_enabled: false,
                render_scale: 0.40,
                shadow_map_size: 512,
                haze_max_lights: 0,
                ssr_distance_m: 0.0,
                detail_range_scale: 0.75,
            },
        }
    }

    /// Step down one quality rung for crash-recovery boot ladder fallback.
    #[must_use]
    pub const fn step_down(self) -> Self {
        match self {
            Self::Ultra => Self::High,
            Self::High => Self::Medium,
            Self::Medium => Self::Low,
            Self::Low | Self::BatterySaver => Self::BatterySaver,
        }
    }

    /// Select an initial tier from hardware capability probes and battery status.
    #[must_use]
    pub fn auto_select(
        is_integrated_gpu: bool,
        is_software_adapter: bool,
        system_ram_gb: f32,
        hardware_threads: u32,
        on_battery: bool,
    ) -> Self {
        if on_battery {
            return Self::BatterySaver;
        }
        if is_software_adapter {
            return Self::Low;
        }
        let low_ram = system_ram_gb > 0.0 && system_ram_gb < 8.0;
        let few_cores = hardware_threads > 0 && hardware_threads <= 4;
        if is_integrated_gpu {
            if low_ram || few_cores {
                Self::Low
            } else {
                Self::Medium
            }
        } else if low_ram && few_cores {
            Self::Medium
        } else {
            Self::High
        }
    }
}

/// Asset category evaluated by [`NoirDetailRangeCuller`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoirDetailKind {
    /// Building props, facades, street lamps, and clutter (`building_detail_m`).
    BuildingDetail,
    /// Emissive neon signs, lightboxes, and skyline billboards (`neon_sign_m`).
    NeonSign,
}

/// Result of evaluating detail visibility and smooth stochastic fade for a draw item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoirCullDecision {
    /// Whether the object remains active after hysteresis gating.
    pub visible: bool,
    /// Smooth fade factor in `[0.0, 1.0]` over `fade_band_m` (`1.0` = fully opaque).
    pub fade_alpha: f32,
    /// Effective outer cutoff distance in meters for this category.
    pub effective_cutoff_m: f32,
}

/// Distance-based detail range culler with hysteresis and smooth dithered fade.
///
/// Mirrors `detailRange.js` + `materials.js` (`band = 20 m`) while adding symmetric
/// enter/exit hysteresis so hovering near a cutoff radius never causes pop-flicker.
#[derive(Clone, Debug, PartialEq)]
pub struct NoirDetailRangeCuller {
    tier: NoirQualityTier,
    /// User detail multiplier clamped to `[0.5, 3.0]`.
    pub detail_range_multiplier: f32,
    /// Smooth transition band width inside the cutoff radius (meters).
    pub fade_band_m: f32,
    /// Full hysteresis gap between exit (`cutoff + h/2`) and enter (`cutoff - h/2`) in meters.
    pub hysteresis_m: f32,
    tracked: BTreeMap<u64, bool>,
}

impl Default for NoirDetailRangeCuller {
    fn default() -> Self {
        Self::new(NoirQualityTier::High)
    }
}

impl NoirDetailRangeCuller {
    /// Construct a [`NoirDetailRangeCuller`] initialized with the given tier's default scale.
    #[must_use]
    pub fn new(tier: NoirQualityTier) -> Self {
        let budget = tier.budget();
        Self {
            tier,
            detail_range_multiplier: budget.detail_range_scale,
            fade_band_m: 20.0,
            hysteresis_m: 12.0,
            tracked: BTreeMap::new(),
        }
    }

    /// Active quality tier driving base draw-distance limits.
    #[must_use]
    pub const fn tier(&self) -> NoirQualityTier {
        self.tier
    }

    /// Update the active tier and optionally reset the detail multiplier to the tier default.
    pub fn set_tier(&mut self, tier: NoirQualityTier, reset_multiplier: bool) {
        self.tier = tier;
        if reset_multiplier {
            self.detail_range_multiplier = tier.budget().detail_range_scale;
        }
    }

    /// Effective `(building_detail_cutoff_m, neon_sign_cutoff_m)` after multiplier scaling.
    #[must_use]
    pub fn effective_cutoffs_m(&self) -> (f32, f32) {
        let budget = self.tier.budget();
        let scale = self.detail_range_multiplier.clamp(0.5, 3.0);
        // Mirror `detailRange` scaling while bounding upper reach cleanly.
        let building = (budget.building_detail_m * (0.5 + 0.25 * scale)).max(60.0);
        let neon = (budget.neon_sign_m * (0.5 + 0.25 * scale)).max(80.0);
        (building, neon)
    }

    /// Evaluate visibility and fade alpha for an entity given its previous `currently_visible` state.
    #[must_use]
    pub fn eval_visibility(
        &self,
        kind: NoirDetailKind,
        distance_m: f32,
        currently_visible: bool,
    ) -> NoirCullDecision {
        let (building_cutoff, neon_cutoff) = self.effective_cutoffs_m();
        let cutoff = match kind {
            NoirDetailKind::BuildingDetail => building_cutoff,
            NoirDetailKind::NeonSign => neon_cutoff,
        };
        let half_hyst = self.hysteresis_m.max(0.0) * 0.5;
        let exit_m = cutoff + half_hyst;
        let enter_m = (cutoff - half_hyst).max(1.0);

        let d = if distance_m.is_finite() {
            distance_m.max(0.0)
        } else {
            f32::INFINITY
        };

        let visible = if currently_visible {
            d <= exit_m
        } else {
            d <= enter_m
        };

        let band = self.fade_band_m.max(1.0);
        let fade_alpha = if !visible {
            0.0
        } else {
            1.0 - smoothstep(cutoff - band, exit_m, d)
        };

        NoirCullDecision {
            visible,
            fade_alpha,
            effective_cutoff_m: cutoff,
        }
    }

    /// Evaluate and persist hysteresis state for a stable entity `id`.
    pub fn update_tracked(
        &mut self,
        id: u64,
        kind: NoirDetailKind,
        distance_m: f32,
    ) -> NoirCullDecision {
        let prev = self.tracked.get(&id).copied().unwrap_or(false);
        let decision = self.eval_visibility(kind, distance_m, prev);
        self.tracked.insert(id, decision.visible);
        decision
    }

    /// Number of entities currently tracked in the hysteresis cache.
    #[must_use]
    pub fn tracked_count(&self) -> usize {
        self.tracked.len()
    }

    /// Clear all tracked hysteresis states (e.g. on teleport or sector reload).
    pub fn clear_tracked(&mut self) {
        self.tracked.clear();
    }
}

/// 4x4 ordered Bayer matrix threshold in `(0.0, 1.0)` for pop-free dithered detail fading.
#[must_use]
pub fn bayer_dither_threshold(px: u32, py: u32) -> f32 {
    const BAYER_4X4: [u8; 16] = [
        0, 8, 2, 10, //
        12, 4, 14, 6, //
        3, 11, 1, 9, //
        15, 7, 13, 5, //
    ];
    let idx = ((py & 3) * 4 + (px & 3)) as usize;
    (f32::from(BAYER_4X4[idx]) + 0.5) / 16.0
}

/// Screen-space stochastic dither test matching [`NoirCullDecision::fade_alpha`].
#[must_use]
pub fn should_draw_dithered(fade_alpha: f32, px: u32, py: u32) -> bool {
    if fade_alpha <= 0.0 {
        return false;
    }
    if fade_alpha >= 1.0 {
        return true;
    }
    fade_alpha > bayer_dither_threshold(px, py)
}

// ============================================================================
// Noir Cyber-Atmosphere Config, Searchlight, Rain & Wet-Asphalt Evaluators
// ============================================================================

/// Exponential height-layered cyber-haze, rain, and wet-asphalt atmosphere parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoirAtmosphereConfig {
    /// Linear RGB base fog albedo (`$.noir.fogColor`: `(0.022, 0.022, 0.026)`).
    pub fog_color: Vec3,
    /// Linear RGB horizon sky glow (`$.noir.horizon`: `(0.050, 0.050, 0.056)`).
    pub horizon_color: Vec3,
    /// Linear RGB zenith sky color (`$.noir.zenith`: `(0.002, 0.002, 0.0025)`).
    pub zenith_color: Vec3,
    /// Base sea-level fog density `1/m` (`0.0024`).
    pub fog_density: f32,
    /// Exponential vertical falloff rate `1/m` (`0.020`).
    pub fog_height_falloff: f32,
    /// Clear-air start offset in front of camera in meters (`14.0`).
    pub fog_start_m: f32,
    /// Maximum fog opacity cap in `[0.0, 1.0]` (`0.985`).
    pub fog_max_opacity: f32,
    /// Low-lying street/canal mist density (`0.045`).
    pub low_mist_density: f32,
    /// Base elevation of the low-mist layer in meters (`-1.8`).
    pub low_mist_base_y: f32,
    /// Vertical scale height of the low-mist layer in meters (`1.1`).
    pub low_mist_height: f32,
    /// Street-level neon inscatter multiplier (`0.18`).
    pub ground_glow_inscatter: f32,
    /// Global rainfall intensity in `[0.0, 1.5]` (`0.85`).
    pub rain_intensity: f32,
    /// Global asphalt/surface wetness in `[0.0, 1.0]` (`0.90`).
    pub wetness: f32,
    /// Standing water puddle coverage factor in `[0.0, 1.0]` (`0.55`).
    pub puddle_coverage: f32,
    /// Puddle ripple normal perturbation strength (`1.0`).
    pub puddle_ripple_intensity: f32,
    /// Horizontal wind velocity vector `(wx, wz)` in m/s (`(1.6, 0.7)`).
    pub wind_xz: Vec2,
    /// Mie forward-scattering anisotropy `g` for rain & fog (`0.45`).
    pub anisotropy_g: f32,
}

impl Default for NoirAtmosphereConfig {
    fn default() -> Self {
        Self {
            fog_color: Vec3::new(0.022, 0.022, 0.026),
            horizon_color: Vec3::new(0.050, 0.050, 0.056),
            zenith_color: Vec3::new(0.002, 0.002, 0.0025),
            fog_density: 0.0024,
            fog_height_falloff: 0.020,
            fog_start_m: 14.0,
            fog_max_opacity: 0.985,
            low_mist_density: 0.045,
            low_mist_base_y: -1.8,
            low_mist_height: 1.1,
            ground_glow_inscatter: 0.18,
            rain_intensity: 0.85,
            wetness: 0.90,
            puddle_coverage: 0.55,
            puddle_ripple_intensity: 1.0,
            wind_xz: Vec2::new(1.6, 0.7),
            anisotropy_g: 0.45,
        }
    }
}

/// Spotlight / patrol searchlight cone descriptor for volumetric `RainBeam` evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoirSearchlight {
    /// World-space emitter apex position (meters).
    pub origin: Vec3,
    /// Unit world-space beam axis direction.
    pub direction: Vec3,
    /// Linear RGB beam emission color (`(0.84, 0.91, 1.0)`).
    pub color: Vec3,
    /// Maximum effective beam range in meters (`220.0`).
    pub range_m: f32,
    /// Tangent of the half-cone opening angle (`tan(0.085 rad) ≈ 0.0852`).
    pub cone_tan: f32,
    /// Beam intensity multiplier (`0.0` = off, `1.25` = standard SABLE spotlight).
    pub intensity: f32,
    /// Falling rain-streak scroll speed inside the cone in m/s (`2.6`).
    pub streak_speed: f32,
}

impl Default for NoirSearchlight {
    fn default() -> Self {
        Self {
            origin: Vec3::new(0.0, 18.0, 0.0),
            direction: Vec3::new(0.0, -0.85, -0.5268).normalize(),
            color: Vec3::new(0.84, 0.91, 1.0),
            range_m: 220.0,
            cone_tan: 0.085_f32.tan(),
            intensity: 1.25,
            streak_speed: 2.6,
        }
    }
}

/// Result of evaluating exponential height-layered cyber-haze along a camera ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoirFogSample {
    /// Integrated optical thickness along the camera-to-world segment.
    pub optical_depth: f32,
    /// Clamped fog blend factor `1 - exp(-optical_depth)` in `[0.0, fog_max_opacity]`.
    pub opacity: f32,
    /// Height- and neon-glow-modulated fog scattering color in linear RGB.
    pub fog_color: Vec3,
}

/// Result of evaluating procedural rain-impact ripples and wet-film BRDF properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetPuddleSample {
    /// Horizontal world-space normal slope perturbation `(nx, nz)`.
    pub normal_offset_xz: Vec2,
    /// Normalized perturbed upward world normal `(nx, ny, nz)`.
    pub world_normal: Vec3,
    /// Effective surface roughness collapsed by wetness/puddles.
    pub effective_roughness: f32,
    /// Porous albedo darkening multiplier in `(0.0, 1.0]`.
    pub albedo_darken: f32,
    /// Grazing-angle Schlick Fresnel reflectance (`F0 = 0.02`).
    pub fresnel: f32,
}

/// Schlick Fresnel approximation for wet dielectric asphalt/water films.
#[must_use]
pub fn fresnel_schlick_noir(cos_theta: f32, f0: f32) -> f32 {
    let one_minus = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    f0 + (1.0 - f0) * one_minus
}

/// Henyey-Greenstein forward-scattering phase function for rain & cyber-haze.
#[must_use]
pub fn henyey_greenstein_noir(cos_theta: f32, g: f32) -> f32 {
    let g_c = g.clamp(-0.95, 0.95);
    let g2 = g_c * g_c;
    let denom = (1.0 + g2 - 2.0 * g_c * cos_theta.clamp(-1.0, 1.0)).max(1e-4);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

/// Analytic exponential height-layered cyber-haze + street-level low mist.
///
/// Matches [`NOIR_CYBER_ATMOSPHERE_WGSL`]'s `eval_noir_height_fog` verbatim.
#[must_use]
pub fn eval_noir_height_fog(
    camera_pos: Vec3,
    world_pos: Vec3,
    cfg: &NoirAtmosphereConfig,
) -> NoirFogSample {
    let delta = world_pos - camera_pos;
    let dist = delta.length().max(1e-3);
    let dir = delta / dist;
    let fd = (dist - cfg.fog_start_m).max(0.0);

    let b = cfg.fog_height_falloff.max(1e-5);
    let x = (b * delta.y).clamp(-80.0, 80.0);
    let fx = if x.abs() > 1e-4 {
        (1.0 - (-x).exp()) / x
    } else {
        1.0 - 0.5 * x
    };

    let rain_boost = 0.75 + 0.35 * cfg.rain_intensity.max(0.0);
    let start_density =
        cfg.fog_density.max(0.0) * (-b * camera_pos.y).clamp(-80.0, 8.0).exp() * rain_boost;
    let mut optical_depth = start_density * fd * fx;

    if cfg.low_mist_density > 0.0 && cfg.low_mist_height > 1e-3 {
        let inv_h = 1.0 / cfg.low_mist_height;
        let h0 = (camera_pos.y - cfg.low_mist_base_y).max(0.0);
        let h1 = (world_pos.y - cfg.low_mist_base_y).max(0.0);
        let ml = (h1 - h0).abs() * inv_h;
        let m_fx = if ml > 1e-4 {
            (1.0 - (-ml).exp()) / ml
        } else {
            1.0 - 0.5 * ml
        };
        let mist_optical = cfg.low_mist_density * (-(h0.min(h1) * inv_h)).exp() * fd * m_fx;
        optical_depth += mist_optical.min(0.43);
    }

    let opacity = (1.0 - (-optical_depth).exp()).clamp(0.0, cfg.fog_max_opacity.clamp(0.0, 1.0));
    let elev = dir.y.clamp(0.0, 1.0);
    let base_sky = cfg
        .fog_color
        .lerp(cfg.horizon_color, smoothstep(0.0, 0.25, elev));
    let sky_glow = base_sky.lerp(cfg.zenith_color, smoothstep(0.15, 0.85, elev));
    let ground_glow = 1.0 + (-world_pos.y.max(0.0) / 35.0).exp() * cfg.ground_glow_inscatter;
    let fog_color = sky_glow * ground_glow;

    NoirFogSample {
        optical_depth,
        opacity,
        fog_color,
    }
}

/// Procedural multi-layer wet-asphalt rain-impact ripple rings + wetness BRDF.
///
/// Matches [`NOIR_CYBER_ATMOSPHERE_WGSL`]'s `eval_wet_puddle_ripple` verbatim.
#[must_use]
pub fn eval_wet_puddle_ripple(
    world_xz: Vec2,
    time_s: f32,
    rain_amount: f32,
    wetness: f32,
) -> WetPuddleSample {
    const SCALES: [f32; 3] = [3.3, 4.7, 6.3];
    const RATES: [f32; 3] = [0.90, 1.13, 1.36];

    let rain = rain_amount.clamp(0.0, 1.5);
    let wet = wetness.clamp(0.0, 1.0);
    let mut grad = Vec2::ZERO;

    for layer in 0..3 {
        let lf = layer as f32;
        let q = world_xz * SCALES[layer] + Vec2::new(lf * 0.37, lf * 0.71);
        let cell = q.floor();
        let f = fract_vec2(q) - Vec2::splat(0.5);
        let h_xy = hash22(cell + Vec2::splat(lf * 13.1));
        let u = f - (h_xy - Vec2::splat(0.5)) * 0.5;
        let d = u.length();

        let h_time = hash21(cell + Vec2::splat(lf * 7.7));
        let phase_arg = time_s * RATES[layer] + h_time * 9.0;
        let phase = fract_f32(phase_arg);
        let cycle = phase_arg.floor();

        let spawn_hash = hash21(cell + Vec2::splat(cycle * 0.618 + lf * 3.3));
        let active = if rain >= spawn_hash { 1.0 } else { 0.0 };

        let radius = phase * 0.42;
        let delta = d - radius;
        let ring = (delta * 70.0).cos()
            * (1.0 - smoothstep(0.0, 0.07, delta.abs()))
            * (1.0 - phase).powi(2)
            * active;
        grad += (u / (d + 1e-4)) * ring;
    }

    let normal_offset_xz = grad * (0.18 * wet);
    let ny = (1.0 - normal_offset_xz.length_squared()).max(0.04).sqrt();
    let world_normal = Vec3::new(normal_offset_xz.x, ny, normal_offset_xz.y).normalize();

    // Porous asphalt darkening & water-film roughness collapse (`wetLayer` parity).
    let albedo_darken = mix_f32(1.0, 0.45, wet);
    let effective_roughness = mix_f32(0.82, 0.025, smoothstep(0.15, 0.85, wet));
    let fresnel = fresnel_schlick_noir(world_normal.y, NOIR_WET_F0);

    WetPuddleSample {
        normal_offset_xz,
        world_normal,
        effective_roughness,
        albedo_darken,
        fresnel,
    }
}

/// Animated falling rain-streak intensity inside a volumetric spotlight cone (`nQe` parity).
#[must_use]
pub fn rain_streak_modulation(
    world_pos: Vec3,
    time_s: f32,
    streak_speed: f32,
    rain_intensity: f32,
) -> f32 {
    let cell_xz = (Vec2::new(world_pos.x, world_pos.z) * 3.1).floor();
    let seed = hash21(cell_xz);
    let streak_coord = fract_f32(world_pos.y * 0.22 + time_s * streak_speed + seed * 7.0);
    let streak_pulse = smoothstep(0.86, 1.0, streak_coord);
    0.22 + 0.78 * streak_pulse * rain_intensity.clamp(0.0, 1.5)
}

/// Volumetric searchlight `RainBeam` attenuation and atmospheric scatter at `world_pos`.
///
/// Matches [`NOIR_CYBER_ATMOSPHERE_WGSL`]'s `eval_searchlight_rain_beam` verbatim.
#[must_use]
pub fn eval_searchlight_rain_beam(
    world_pos: Vec3,
    camera_pos: Vec3,
    light: &NoirSearchlight,
    cfg: &NoirAtmosphereConfig,
    time_s: f32,
) -> Vec3 {
    if light.intensity <= 5e-4 || light.range_m <= 1e-3 {
        return Vec3::ZERO;
    }

    let light_dir = light.direction.normalize_or_zero();
    if light_dir.length_squared() < 1e-6 {
        return Vec3::ZERO;
    }

    let to_pt = world_pos - light.origin;
    let light_dist = to_pt.length().max(1e-3);
    if light_dist >= light.range_m {
        return Vec3::ZERO;
    }

    let dir_to_pt = to_pt / light_dist;
    let mu = dir_to_pt.dot(light_dir);
    if mu <= 0.001 {
        return Vec3::ZERO;
    }

    let cone_tan = light.cone_tan.max(1e-3);
    let r = (1.0 - mu * mu).max(0.0).sqrt() / (mu * cone_tan);
    if r > 1.75 {
        return Vec3::ZERO;
    }

    // Dual-lobe radial profile + caustic rim (`Cme` parity).
    let core_profile = mix_f32(0.80, 1.0, (-6.0 * r * r).exp());
    let cone_edge = 1.0 - smoothstep(0.72, 1.12, r);
    let caustic = 1.0 + 0.025 * (17.0 * r).cos() * (1.0 - smoothstep(0.30, 1.0, r));
    let halo = 0.04 * (1.0 - smoothstep(0.95, 1.70, r));
    let radial_att = core_profile * cone_edge * caustic + halo;

    let norm_range = (light_dist / light.range_m).clamp(0.0, 1.0);
    let range_fade = (1.0 - norm_range.powi(4)).powi(2);
    let d_eff = light_dist + 0.07 * cone_tan;
    let inv_sq = 1.0 / (1.0 + 0.02 * d_eff * d_eff);

    let view_vec = world_pos - camera_pos;
    let view_dist = view_vec.length().max(1e-3);
    let view_dir = view_vec / view_dist;
    let phase = henyey_greenstein_noir((-view_dir).dot(dir_to_pt), cfg.anisotropy_g).min(3.5);
    let streak = rain_streak_modulation(world_pos, time_s, light.streak_speed, cfg.rain_intensity);
    let extinction = (-cfg.fog_density * (view_dist + light_dist)).exp();

    let scalar =
        (light.intensity * radial_att * range_fade * inv_sq * phase * streak * extinction * 4.0)
            .clamp(0.0, 6.0);
    light.color * scalar
}

// ============================================================================
// FeelSpec Integration
// ============================================================================

/// Tunable live gameplay & atmosphere parameters exposed via `foreplay-ir::FeelSpecKnob`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoirFeelSpec {
    /// Base sea-level exponential cyber-haze density (`1/m`).
    pub fog_density: f32,
    /// Exponential vertical haze falloff (`1/m`).
    pub fog_height_falloff: f32,
    /// Street-level neon haze inscatter multiplier.
    pub ground_glow_inscatter: f32,
    /// Rainfall intensity multiplier (`0.0..=1.5`).
    pub rain_intensity: f32,
    /// Global wet-asphalt film saturation (`0.0..=1.0`).
    pub wetness: f32,
    /// Puddle ripple normal perturbation strength (`0.0..=2.0`).
    pub puddle_ripple_intensity: f32,
    /// Patrol spinner searchlight volumetric intensity (`0.0..=5.0`).
    pub searchlight_intensity: f32,
    /// Detail draw-distance multiplier (`0.5..=3.0`).
    pub detail_range_scale: f32,
}

impl Default for NoirFeelSpec {
    fn default() -> Self {
        Self {
            fog_density: 0.0024,
            fog_height_falloff: 0.020,
            ground_glow_inscatter: 0.18,
            rain_intensity: 0.85,
            wetness: 0.90,
            puddle_ripple_intensity: 1.0,
            searchlight_intensity: 1.25,
            detail_range_scale: 2.0,
        }
    }
}

impl NoirFeelSpec {
    /// Export all 8 live cyberpunk noir knobs as `foreplay-ir` [`FeelSpecKnob`] entries.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "noir.fog_density".to_owned(),
                intent: "Base exponential cyber-haze optical density at street level".to_owned(),
                unit: "1/m".to_owned(),
                min: 0.0005,
                max: 0.015,
                default_value: f64::from(self.fog_density),
            },
            FeelSpecKnob {
                key: "noir.fog_height_falloff".to_owned(),
                intent: "Exponential vertical decay rate of urban haze with altitude".to_owned(),
                unit: "1/m".to_owned(),
                min: 0.002,
                max: 0.10,
                default_value: f64::from(self.fog_height_falloff),
            },
            FeelSpecKnob {
                key: "noir.ground_glow_inscatter".to_owned(),
                intent: "Neon street-level volumetric haze inscatter gain".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.ground_glow_inscatter),
            },
            FeelSpecKnob {
                key: "noir.rain_intensity".to_owned(),
                intent:
                    "Rainfall rate controlling streak density, beam scatter, and ripple spawn rate"
                        .to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 1.5,
                default_value: f64::from(self.rain_intensity),
            },
            FeelSpecKnob {
                key: "noir.wetness".to_owned(),
                intent: "Wet-asphalt water film darkening and specular roughness collapse"
                    .to_owned(),
                unit: "ratio".to_owned(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.wetness),
            },
            FeelSpecKnob {
                key: "noir.puddle_ripple_intensity".to_owned(),
                intent: "Amplitude of expanding rain-impact puddle ripple rings".to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.puddle_ripple_intensity),
            },
            FeelSpecKnob {
                key: "noir.searchlight_intensity".to_owned(),
                intent: "SABLE spinner volumetric searchlight RainBeam scatter brightness"
                    .to_owned(),
                unit: "x".to_owned(),
                min: 0.0,
                max: 5.0,
                default_value: f64::from(self.searchlight_intensity),
            },
            FeelSpecKnob {
                key: "noir.detail_range_scale".to_owned(),
                intent: "Draw-distance multiplier for building facades, props, and neon signs"
                    .to_owned(),
                unit: "x".to_owned(),
                min: 0.5,
                max: 3.0,
                default_value: f64::from(self.detail_range_scale),
            },
        ]
    }

    /// Build a [`NoirAtmosphereConfig`] from these live feel-spec knobs.
    #[must_use]
    pub fn to_atmosphere_config(&self) -> NoirAtmosphereConfig {
        NoirAtmosphereConfig {
            fog_density: self.fog_density.clamp(0.0005, 0.015),
            fog_height_falloff: self.fog_height_falloff.clamp(0.002, 0.10),
            ground_glow_inscatter: self.ground_glow_inscatter.clamp(0.0, 1.0),
            rain_intensity: self.rain_intensity.clamp(0.0, 1.5),
            wetness: self.wetness.clamp(0.0, 1.0),
            puddle_ripple_intensity: self.puddle_ripple_intensity.clamp(0.0, 2.0),
            ..NoirAtmosphereConfig::default()
        }
    }

    /// Build a [`NoirDetailRangeCuller`] tuned by `tier` and `detail_range_scale`.
    #[must_use]
    pub fn to_culler(&self, tier: NoirQualityTier) -> NoirDetailRangeCuller {
        let mut culler = NoirDetailRangeCuller::new(tier);
        culler.detail_range_multiplier = self.detail_range_scale.clamp(0.5, 3.0);
        culler
    }
}

// ============================================================================
// GPU Uniform & Compute Particle Layouts (16-Byte Aligned)
// ============================================================================

/// 160-byte 16-byte-aligned uniform block matching `NoirAtmosphereUniforms` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuNoirAtmosphereUniforms {
    /// `(cam_x, cam_y, cam_z, time_s)`.
    pub camera_pos_time: [f32; 4],
    /// `(wind_x, wind_z, rain_intensity, wetness)`.
    pub wind_rain_wet: [f32; 4],
    /// `(fog_r, fog_g, fog_b, fog_density)`.
    pub fog_color_density: [f32; 4],
    /// `(horizon_r, horizon_g, horizon_b, fog_height_falloff)`.
    pub horizon_color_falloff: [f32; 4],
    /// `(zenith_r, zenith_g, zenith_b, fog_start_m)`.
    pub zenith_color_fog_start: [f32; 4],
    /// `(low_mist_density, low_mist_base_y, low_mist_height, ground_glow_inscatter)`.
    pub mist_params: [f32; 4],
    /// `(beam_origin_x, beam_origin_y, beam_origin_z, beam_range_m)`.
    pub beam_origin_range: [f32; 4],
    /// `(beam_dir_x, beam_dir_y, beam_dir_z, beam_cone_tan)`.
    pub beam_dir_cone: [f32; 4],
    /// `(beam_color_r, beam_color_g, beam_color_b, beam_intensity)`.
    pub beam_color_intensity: [f32; 4],
    /// `(puddle_coverage, puddle_ripple_intensity, anisotropy_g, fog_max_opacity)`.
    pub puddle_anisotropy_params: [f32; 4],
}

impl GpuNoirAtmosphereUniforms {
    /// Pack [`NoirAtmosphereConfig`] + [`NoirSearchlight`] into a GPU upload buffer.
    #[must_use]
    pub fn pack(
        camera_pos: Vec3,
        time_s: f32,
        cfg: &NoirAtmosphereConfig,
        light: &NoirSearchlight,
    ) -> Self {
        let dir = light.direction.normalize_or_zero();
        Self {
            camera_pos_time: [camera_pos.x, camera_pos.y, camera_pos.z, time_s],
            wind_rain_wet: [
                cfg.wind_xz.x,
                cfg.wind_xz.y,
                cfg.rain_intensity,
                cfg.wetness,
            ],
            fog_color_density: [
                cfg.fog_color.x,
                cfg.fog_color.y,
                cfg.fog_color.z,
                cfg.fog_density,
            ],
            horizon_color_falloff: [
                cfg.horizon_color.x,
                cfg.horizon_color.y,
                cfg.horizon_color.z,
                cfg.fog_height_falloff,
            ],
            zenith_color_fog_start: [
                cfg.zenith_color.x,
                cfg.zenith_color.y,
                cfg.zenith_color.z,
                cfg.fog_start_m,
            ],
            mist_params: [
                cfg.low_mist_density,
                cfg.low_mist_base_y,
                cfg.low_mist_height,
                cfg.ground_glow_inscatter,
            ],
            beam_origin_range: [
                light.origin.x,
                light.origin.y,
                light.origin.z,
                light.range_m,
            ],
            beam_dir_cone: [dir.x, dir.y, dir.z, light.cone_tan],
            beam_color_intensity: [light.color.x, light.color.y, light.color.z, light.intensity],
            puddle_anisotropy_params: [
                cfg.puddle_coverage,
                cfg.puddle_ripple_intensity,
                cfg.anisotropy_g,
                cfg.fog_max_opacity,
            ],
        }
    }
}

/// 32-byte GPU compute rain particle matching `NoirRainDrop` in WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuNoirRainDrop {
    /// `(x, y, z, radius_m)`.
    pub pos_radius: [f32; 4],
    /// `(vx, vy, vz, seed)`.
    pub vel_seed: [f32; 4],
}

// ============================================================================
// WGSL Shader Source (Compute Rain + Volumetric RainBeam + Wet Asphalt + Haze)
// ============================================================================

/// Clean-room `wgpu`/naga-validated WGSL shader implementing:
/// - Compute rain advection + toroidal camera wrap (`cs_noir_rain_step`).
/// - Exponential height-layered cyber-haze (`eval_noir_height_fog`).
/// - Multi-layer wet-asphalt puddle ripples & Fresnel reflection (`eval_wet_puddle_ripple`).
/// - Volumetric cone searchlight `RainBeam` with rain-streak modulation (`eval_searchlight_rain_beam`).
/// - Fullscreen atmosphere & wet-street composite pass (`vs_noir_fullscreen`, `fs_noir_atmosphere`).
pub const NOIR_CYBER_ATMOSPHERE_WGSL: &str = r#"
struct NoirAtmosphereUniforms {
    camera_pos_time: vec4<f32>,
    wind_rain_wet: vec4<f32>,
    fog_color_density: vec4<f32>,
    horizon_color_falloff: vec4<f32>,
    zenith_color_fog_start: vec4<f32>,
    mist_params: vec4<f32>,
    beam_origin_range: vec4<f32>,
    beam_dir_cone: vec4<f32>,
    beam_color_intensity: vec4<f32>,
    puddle_anisotropy_params: vec4<f32>,
};

struct NoirRainDrop {
    pos_radius: vec4<f32>,
    vel_seed: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> u_noir: NoirAtmosphereUniforms;

@group(0) @binding(1)
var<storage, read_write> b_rain_drops: array<NoirRainDrop>;

fn fract_f32(x: f32) -> f32 {
    return x - floor(x);
}

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract_f32(sin(h) * 43758.547);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let h0 = dot(p, vec2<f32>(127.1, 311.7));
    let h1 = dot(p, vec2<f32>(269.5, 183.3));
    return vec2<f32>(
        fract_f32(sin(h0) * 43758.547),
        fract_f32(sin(h1) * 43758.547),
    );
}

fn fresnel_schlick_noir(cos_theta: f32, f0: f32) -> f32 {
    let om = 1.0 - clamp(cos_theta, 0.0, 1.0);
    let om2 = om * om;
    return f0 + (1.0 - f0) * (om2 * om2 * om);
}

fn henyey_greenstein_noir(cos_theta: f32, g_in: f32) -> f32 {
    let g = clamp(g_in, -0.95, 0.95);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

fn rain_streak_modulation(
    world_pos: vec3<f32>,
    time_s: f32,
    streak_speed: f32,
    rain_intensity: f32,
) -> f32 {
    let cell_xz = floor(world_pos.xz * 3.1);
    let seed = hash21(cell_xz);
    let coord = fract_f32(world_pos.y * 0.22 + time_s * streak_speed + seed * 7.0);
    let pulse = smoothstep(0.86, 1.0, coord);
    return 0.22 + 0.78 * pulse * clamp(rain_intensity, 0.0, 1.5);
}

fn eval_noir_height_fog(camera_pos: vec3<f32>, world_pos: vec3<f32>) -> vec4<f32> {
    let delta = world_pos - camera_pos;
    let dist = max(length(delta), 1e-3);
    let dir = delta / dist;
    let fd = max(dist - u_noir.zenith_color_fog_start.w, 0.0);

    let b = max(u_noir.horizon_color_falloff.w, 1e-5);
    let x = clamp(b * delta.y, -80.0, 80.0);
    var fx: f32 = 1.0 - 0.5 * x;
    if (abs(x) > 1e-4) {
        fx = (1.0 - exp(-x)) / x;
    }

    let rain_boost = 0.75 + 0.35 * max(u_noir.wind_rain_wet.z, 0.0);
    let start_density = max(u_noir.fog_color_density.w, 0.0) * exp(clamp(-b * camera_pos.y, -80.0, 8.0)) * rain_boost;
    var optical_depth = start_density * fd * fx;

    let mist_density = u_noir.mist_params.x;
    let mist_base_y = u_noir.mist_params.y;
    let mist_height = u_noir.mist_params.z;
    if (mist_density > 0.0 && mist_height > 1e-3) {
        let inv_h = 1.0 / mist_height;
        let h0 = max(camera_pos.y - mist_base_y, 0.0);
        let h1 = max(world_pos.y - mist_base_y, 0.0);
        let ml = abs(h1 - h0) * inv_h;
        var m_fx: f32 = 1.0 - 0.5 * ml;
        if (ml > 1e-4) {
            m_fx = (1.0 - exp(-ml)) / ml;
        }
        let mist_optical = mist_density * exp(-min(h0, h1) * inv_h) * fd * m_fx;
        optical_depth = optical_depth + min(mist_optical, 0.43);
    }

    let fog_max = clamp(u_noir.puddle_anisotropy_params.w, 0.0, 1.0);
    let opacity = clamp(1.0 - exp(-optical_depth), 0.0, fog_max);
    let elev = clamp(dir.y, 0.0, 1.0);
    let base_sky = mix(
        u_noir.fog_color_density.xyz,
        u_noir.horizon_color_falloff.xyz,
        smoothstep(0.0, 0.25, elev),
    );
    let sky_glow = mix(
        base_sky,
        u_noir.zenith_color_fog_start.xyz,
        smoothstep(0.15, 0.85, elev),
    );
    let ground_glow = 1.0 + exp(-max(world_pos.y, 0.0) / 35.0) * u_noir.mist_params.w;
    let fog_color = sky_glow * ground_glow;
    return vec4<f32>(fog_color, opacity);
}

fn eval_wet_puddle_ripple(
    world_xz: vec2<f32>,
    time_s: f32,
    rain_amount: f32,
    wetness: f32,
) -> vec4<f32> {
    let rain = clamp(rain_amount, 0.0, 1.5);
    let wet = clamp(wetness, 0.0, 1.0);
    var grad = vec2<f32>(0.0, 0.0);

    var scales = array<f32, 3>(3.3, 4.7, 6.3);
    var rates = array<f32, 3>(0.90, 1.13, 1.36);

    for (var layer: i32 = 0; layer < 3; layer = layer + 1) {
        let lf = f32(layer);
        let q = world_xz * scales[layer] + vec2<f32>(lf * 0.37, lf * 0.71);
        let cell = floor(q);
        let f = (q - floor(q)) - vec2<f32>(0.5, 0.5);
        let h_xy = hash22(cell + vec2<f32>(lf * 13.1, lf * 13.1));
        let u = f - (h_xy - vec2<f32>(0.5, 0.5)) * 0.5;
        let d = length(u);

        let h_time = hash21(cell + vec2<f32>(lf * 7.7, lf * 7.7));
        let phase_arg = time_s * rates[layer] + h_time * 9.0;
        let phase = fract_f32(phase_arg);
        let cycle = floor(phase_arg);

        let spawn_hash = hash21(cell + vec2<f32>(cycle * 0.618 + lf * 3.3, cycle * 0.618 + lf * 3.3));
        let drop_active = select(0.0, 1.0, rain >= spawn_hash);

        let radius = phase * 0.42;
        let delta = d - radius;
        let fade_env = 1.0 - smoothstep(0.0, 0.07, abs(delta));
        let life_env = (1.0 - phase) * (1.0 - phase);
        let ring = cos(delta * 70.0) * fade_env * life_env * drop_active;
        grad = grad + (u / (d + 1e-4)) * ring;
    }

    let n_xz = grad * (0.18 * wet);
    let effective_roughness = mix(0.82, 0.025, smoothstep(0.15, 0.85, wet));
    let albedo_darken = mix(1.0, 0.45, wet);
    return vec4<f32>(n_xz, effective_roughness, albedo_darken);
}

fn eval_searchlight_rain_beam(world_pos: vec3<f32>, camera_pos: vec3<f32>) -> vec3<f32> {
    let intensity = u_noir.beam_color_intensity.w;
    let range_m = u_noir.beam_origin_range.w;
    if (intensity <= 5e-4 || range_m <= 1e-3) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let dir_len = length(u_noir.beam_dir_cone.xyz);
    if (dir_len < 1e-6) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let light_dir = u_noir.beam_dir_cone.xyz / dir_len;

    let to_pt = world_pos - u_noir.beam_origin_range.xyz;
    let light_dist = max(length(to_pt), 1e-3);
    if (light_dist >= range_m) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let dir_to_pt = to_pt / light_dist;
    let mu = dot(dir_to_pt, light_dir);
    if (mu <= 0.001) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let cone_tan = max(u_noir.beam_dir_cone.w, 1e-3);
    let r = sqrt(max(1.0 - mu * mu, 0.0)) / (mu * cone_tan);
    if (r > 1.75) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }

    let core_profile = mix(0.80, 1.0, exp(-6.0 * r * r));
    let cone_edge = 1.0 - smoothstep(0.72, 1.12, r);
    let caustic = 1.0 + 0.025 * cos(17.0 * r) * (1.0 - smoothstep(0.30, 1.0, r));
    let halo = 0.04 * (1.0 - smoothstep(0.95, 1.70, r));
    let radial_att = core_profile * cone_edge * caustic + halo;

    let norm_range = clamp(light_dist / range_m, 0.0, 1.0);
    let nr2 = norm_range * norm_range;
    let range_rf = 1.0 - nr2 * nr2;
    let range_fade = range_rf * range_rf;

    let d_eff = light_dist + 0.07 * cone_tan;
    let inv_sq = 1.0 / (1.0 + 0.02 * d_eff * d_eff);

    let view_vec = world_pos - camera_pos;
    let view_dist = max(length(view_vec), 1e-3);
    let view_dir = view_vec / view_dist;
    let phase = min(henyey_greenstein_noir(dot(-view_dir, dir_to_pt), u_noir.puddle_anisotropy_params.z), 3.5);
    let streak = rain_streak_modulation(world_pos, u_noir.camera_pos_time.w, 2.6, u_noir.wind_rain_wet.z);
    let extinction = exp(-u_noir.fog_color_density.w * (view_dist + light_dist));

    let scalar = clamp(intensity * radial_att * range_fade * inv_sq * phase * streak * extinction * 4.0, 0.0, 6.0);
    return u_noir.beam_color_intensity.xyz * scalar;
}

@compute @workgroup_size(64)
fn cs_noir_rain_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = arrayLength(&b_rain_drops);
    if (idx >= count) {
        return;
    }

    var drop = b_rain_drops[idx];
    let cam = u_noir.camera_pos_time.xyz;
    let t = u_noir.camera_pos_time.w;
    let wind = u_noir.wind_rain_wet.xy;
    let seed = drop.vel_seed.w;

    let dt: f32 = 1.0 / 60.0;
    let gust = 1.0 + 0.25 * sin(t * 0.9 + drop.pos_radius.x * 0.045 + drop.pos_radius.z * 0.031);
    let fall_speed = clamp(drop.pos_radius.w * 2600.0 + 6.5, 6.5, 16.0);
    let vel = vec3<f32>(wind.x * gust, -fall_speed, wind.y * gust);

    var p = drop.pos_radius.xyz + vel * dt;
    let wrap_r: f32 = 34.0;
    let rel_xz = (p.xz - cam.xz) + vec2<f32>(wrap_r, wrap_r);
    let span = wrap_r * 2.0;
    let wrapped_xz = (rel_xz - floor(rel_xz / span) * span) - vec2<f32>(wrap_r, wrap_r);
    p.x = cam.x + wrapped_xz.x;
    p.z = cam.z + wrapped_xz.y;

    let top_y = cam.y + 24.0;
    let bot_y = cam.y - 12.0;
    if (p.y < bot_y || p.y < 0.0) {
        p.y = top_y - fract_f32(seed * 7.13 + t * 0.5) * 4.0;
    }

    b_rain_drops[idx].pos_radius = vec4<f32>(p, drop.pos_radius.w);
    b_rain_drops[idx].vel_seed = vec4<f32>(vel, seed);
}

struct NoirFullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) screen_uv: vec2<f32>,
};

@vertex
fn vs_noir_fullscreen(@builtin(vertex_index) vid: u32) -> NoirFullscreenOut {
    var out: NoirFullscreenOut;
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vid & 2u) * 2.0 - 1.0;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.screen_uv = vec2<f32>(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

@fragment
fn fs_noir_atmosphere(in: NoirFullscreenOut) -> @location(0) vec4<f32> {
    let cam = u_noir.camera_pos_time.xyz;
    let t = u_noir.camera_pos_time.w;
    let world_pos = vec3<f32>(
        cam.x + (in.screen_uv.x - 0.5) * 140.0,
        0.0,
        cam.z - in.screen_uv.y * 160.0,
    );

    let ripple = eval_wet_puddle_ripple(
        world_pos.xz,
        t,
        u_noir.wind_rain_wet.z,
        u_noir.wind_rain_wet.w,
    );
    let ny = sqrt(max(1.0 - dot(ripple.xy, ripple.xy), 0.04));
    let n_world = normalize(vec3<f32>(ripple.x, ny, ripple.y));
    let v_dir = normalize(cam - world_pos);
    let fresnel = fresnel_schlick_noir(dot(n_world, v_dir), 0.02);

    // Asphalt base + neon reflection highlight modulated by wet puddle normal ripples.
    let asphalt = vec3<f32>(0.024, 0.026, 0.032) * ripple.w;
    let neon_refl = mix(vec3<f32>(0.05, 0.35, 0.55), vec3<f32>(0.85, 0.14, 0.42), in.screen_uv.x)
        * (fresnel * (1.2 - ripple.z));
    let beam = eval_searchlight_rain_beam(world_pos, cam);
    let surface = asphalt + neon_refl + beam;

    let fog = eval_noir_height_fog(cam, world_pos);
    let rgb = mix(surface, fog.rgb, fog.a);
    return vec4<f32>(rgb, 1.0);
}
"#;

// ============================================================================
// Internal Scalar Math Helpers (Matching WGSL 1:1)
// ============================================================================

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn fract_f32(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn fract_vec2(v: Vec2) -> Vec2 {
    Vec2::new(fract_f32(v.x), fract_f32(v.y))
}

#[inline]
fn hash21(p: Vec2) -> f32 {
    let h = p.dot(Vec2::new(127.1, 311.7));
    fract_f32(h.sin() * 43_758.547)
}

#[inline]
fn hash22(p: Vec2) -> Vec2 {
    let h0 = p.dot(Vec2::new(127.1, 311.7));
    let h1 = p.dot(Vec2::new(269.5, 183.3));
    Vec2::new(
        fract_f32(h0.sin() * 43_758.547),
        fract_f32(h1.sin() * 43_758.547),
    )
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_tiers_and_boot_ladder_monotonicity() {
        let ultra = NoirQualityTier::Ultra.budget();
        let high = NoirQualityTier::High.budget();
        let med = NoirQualityTier::Medium.budget();
        let low = NoirQualityTier::Low.budget();
        let batt = NoirQualityTier::BatterySaver.budget();

        assert!(ultra.building_detail_m > high.building_detail_m);
        assert!(high.building_detail_m > med.building_detail_m);
        assert!(med.building_detail_m > low.building_detail_m);
        assert!(low.building_detail_m > batt.building_detail_m);

        assert!(ultra.neon_sign_m > high.neon_sign_m);
        assert!(high.neon_sign_m > med.neon_sign_m);
        assert!(med.neon_sign_m > low.neon_sign_m);
        assert!(low.neon_sign_m > batt.neon_sign_m);

        assert!(ultra.rain_particle_count > high.rain_particle_count);
        assert!(high.rain_particle_count > med.rain_particle_count);
        assert!(med.rain_particle_count > low.rain_particle_count);
        assert!(low.rain_particle_count > batt.rain_particle_count);

        assert!(ultra.volumetric_beam_samples > high.volumetric_beam_samples);
        assert!(high.volumetric_beam_samples > med.volumetric_beam_samples);
        assert!(med.volumetric_beam_samples > low.volumetric_beam_samples);
        assert!(low.volumetric_beam_samples > batt.volumetric_beam_samples);

        assert!(ultra.wet_ssr_enabled && high.wet_ssr_enabled && med.wet_ssr_enabled);
        assert!(!low.wet_ssr_enabled && !batt.wet_ssr_enabled);

        assert_eq!(NoirQualityTier::Ultra.step_down(), NoirQualityTier::High);
        assert_eq!(NoirQualityTier::High.step_down(), NoirQualityTier::Medium);
        assert_eq!(NoirQualityTier::Medium.step_down(), NoirQualityTier::Low);
        assert_eq!(
            NoirQualityTier::Low.step_down(),
            NoirQualityTier::BatterySaver
        );
        assert_eq!(
            NoirQualityTier::BatterySaver.step_down(),
            NoirQualityTier::BatterySaver
        );

        assert_eq!(
            NoirQualityTier::auto_select(false, false, 32.0, 16, true),
            NoirQualityTier::BatterySaver
        );
        assert_eq!(
            NoirQualityTier::auto_select(false, true, 32.0, 16, false),
            NoirQualityTier::Low
        );
        assert_eq!(
            NoirQualityTier::auto_select(true, false, 16.0, 8, false),
            NoirQualityTier::Medium
        );
        assert_eq!(
            NoirQualityTier::auto_select(false, false, 32.0, 16, false),
            NoirQualityTier::High
        );
    }

    #[test]
    fn detail_range_culler_hysteresis_prevents_boundary_flicker() {
        let mut culler = NoirDetailRangeCuller::new(NoirQualityTier::High);
        culler.detail_range_multiplier = 2.0; // scale = 0.5 + 0.25*2 = 1.0 -> cutoff = 520m
        culler.hysteresis_m = 12.0; // enter <= 514m, exit > 526m

        let cutoff = culler.effective_cutoffs_m().0;
        assert!((cutoff - 520.0).abs() < 1e-4);

        // Starts hidden at 518m (inside hysteresis band, but outside enter_m = 514m)
        let d_start = culler.update_tracked(42, NoirDetailKind::BuildingDetail, 518.0);
        assert!(!d_start.visible);
        assert_eq!(d_start.fade_alpha, 0.0);

        // Approaches inside enter_m (510m) -> becomes visible
        let d_enter = culler.update_tracked(42, NoirDetailKind::BuildingDetail, 510.0);
        assert!(d_enter.visible);
        assert!(d_enter.fade_alpha > 0.0);

        // Drifts back to 522m (still inside exit_m = 526m) -> stays visible (hysteresis!)
        let d_hold = culler.update_tracked(42, NoirDetailKind::BuildingDetail, 522.0);
        assert!(d_hold.visible);
        assert!(d_hold.fade_alpha > 0.0 && d_hold.fade_alpha < 1.0);

        // Crosses exit_m (527m) -> cleanly hides
        let d_exit = culler.update_tracked(42, NoirDetailKind::BuildingDetail, 527.0);
        assert!(!d_exit.visible);
        assert_eq!(d_exit.fade_alpha, 0.0);

        // Moving back to 518m stays hidden until crossing enter_m (514m)
        let d_reenter_wait = culler.update_tracked(42, NoirDetailKind::BuildingDetail, 518.0);
        assert!(!d_reenter_wait.visible);

        // Dither threshold stays strictly inside (0, 1)
        for py in 0..4 {
            for px in 0..4 {
                let thr = bayer_dither_threshold(px, py);
                assert!(thr > 0.0 && thr < 1.0);
            }
        }
        assert!(!should_draw_dithered(0.0, 0, 0));
        assert!(should_draw_dithered(1.0, 0, 0));
    }

    #[test]
    fn noir_height_fog_puddle_ripples_and_searchlight_beam_physics() {
        let cfg = NoirAtmosphereConfig::default();
        let cam = Vec3::new(0.0, 12.0, 40.0);

        // Fog density increases monotonically with distance and decreases at higher elevation
        let near_fog = eval_noir_height_fog(cam, Vec3::new(0.0, 2.0, 20.0), &cfg);
        let far_fog = eval_noir_height_fog(cam, Vec3::new(0.0, 2.0, -300.0), &cfg);
        let high_fog = eval_noir_height_fog(
            Vec3::new(0.0, 220.0, 40.0),
            Vec3::new(0.0, 220.0, -300.0),
            &cfg,
        );
        assert!(far_fog.opacity > near_fog.opacity);
        assert!(far_fog.opacity <= cfg.fog_max_opacity);
        assert!(high_fog.optical_depth < far_fog.optical_depth);

        // Wet puddle ripples perturb normal over time, dry surfaces keep zero perturbation
        let dry = eval_wet_puddle_ripple(Vec2::new(12.34, -8.9), 1.5, 0.0, 0.0);
        assert_eq!(dry.normal_offset_xz, Vec2::ZERO);
        assert!((dry.world_normal - Vec3::Y).length() < 1e-5);
        assert!((dry.effective_roughness - 0.82).abs() < 1e-4);

        let wet_samples: Vec<WetPuddleSample> = (0..24)
            .map(|step| {
                eval_wet_puddle_ripple(Vec2::new(12.34, -8.9), step as f32 * 0.05, 1.0, 1.0)
            })
            .collect();
        let active_ripples = wet_samples
            .iter()
            .filter(|s| s.normal_offset_xz.length() > 1e-4)
            .count();
        assert!(
            active_ripples > 0,
            "rain ripples must perturb wet-asphalt normal across expanding ring cycle"
        );
        let wet_t0 = wet_samples[0];
        assert!((wet_t0.world_normal.length() - 1.0).abs() < 1e-5);
        assert!(wet_t0.world_normal.y > 0.5);
        assert!(wet_t0.effective_roughness < 0.05);
        assert!(wet_t0.albedo_darken < 0.5);
        assert!(
            wet_samples
                .windows(2)
                .any(|w| (w[0].normal_offset_xz - w[1].normal_offset_xz).length() > 1e-4)
        );

        // Searchlight rain beam is bright along cone axis and zero behind/outside cone
        let light = NoirSearchlight::default();
        let on_axis = light.origin + light.direction * 35.0;
        let off_cone = light.origin + Vec3::new(40.0, -10.0, 0.0);
        let behind = light.origin - light.direction * 15.0;

        let lit_axis = eval_searchlight_rain_beam(on_axis, cam, &light, &cfg, 1.0);
        let lit_off = eval_searchlight_rain_beam(off_cone, cam, &light, &cfg, 1.0);
        let lit_behind = eval_searchlight_rain_beam(behind, cam, &light, &cfg, 1.0);
        assert!(lit_axis.length() > 1e-3);
        assert_eq!(lit_off, Vec3::ZERO);
        assert_eq!(lit_behind, Vec3::ZERO);
    }

    #[test]
    fn noir_feel_spec_knobs_and_uniform_alignment() {
        let spec = NoirFeelSpec::default();
        let knobs = spec.to_feel_spec_knobs();
        assert_eq!(knobs.len(), 8);
        for k in &knobs {
            assert!(k.key.starts_with("noir."));
            assert!(k.min < k.max);
            assert!(k.default_value >= k.min && k.default_value <= k.max);
        }

        assert_eq!(std::mem::size_of::<GpuNoirAtmosphereUniforms>(), 160);
        assert_eq!(std::mem::size_of::<GpuNoirRainDrop>(), 32);

        let cfg = spec.to_atmosphere_config();
        let light = NoirSearchlight::default();
        let packed = GpuNoirAtmosphereUniforms::pack(Vec3::new(0.0, 10.0, 20.0), 3.5, &cfg, &light);
        assert!((packed.fog_color_density[3] - spec.fog_density).abs() < 1e-6);
        assert!((packed.beam_color_intensity[3] - spec.searchlight_intensity).abs() < 1e-6);
    }

    #[test]
    fn noir_wgsl_shader_parses_and_validates_on_wgpu() {
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn eval_noir_height_fog"));
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn eval_wet_puddle_ripple"));
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn eval_searchlight_rain_beam"));
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn cs_noir_rain_step"));
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn vs_noir_fullscreen"));
        assert!(NOIR_CYBER_ATMOSPHERE_WGSL.contains("fn fs_noir_atmosphere"));

        let render_device = crate::WgpuRenderDevice::new_or_fallback();
        if let Some(device) = render_device.device() {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("noir_cyber_atmosphere_wgsl_validation"),
                source: wgpu::ShaderSource::Wgsl(NOIR_CYBER_ATMOSPHERE_WGSL.into()),
            });
            let err = pollster::block_on(scope.pop());
            assert!(
                err.is_none(),
                "NOIR_CYBER_ATMOSPHERE_WGSL failed wgpu/naga validation: {err:?}"
            );
        }
    }

    #[test]
    fn template_code_null_city_fscn_parses_and_roundtrips() {
        let raw = include_str!("../../../templates/dystopia-noir/code_null_city.fscn");
        let scene = foreplay_ir::IrScene::from_fscn_str(raw)
            .expect("code_null_city.fscn must parse cleanly");
        assert_eq!(scene.name, "CodeNullIsland");
        let canonical = scene.to_fscn_string();
        assert_eq!(
            canonical, raw,
            "code_null_city.fscn must match canonical IrScene::to_fscn_string() byte-for-byte"
        );
    }
}
