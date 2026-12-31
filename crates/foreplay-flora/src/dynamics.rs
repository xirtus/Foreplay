// SPDX-License-Identifier: MPL-2.0
//! `GPU_INSTANCE_LEANS` Foliage Jitter Guard, `KoopmanWind64`, `FloraDynamicState`,
//! and `FloraCausalResponse` for `Rays House` TAA/ForeplaySR & `CausalField` locking.

use crate::env::Env;
use crate::rng::Rng;
use crate::species::{Form, LeafShape, Species};
use crate::splat::{
    RelightableFloraSplat48, pack_f16x2, pack_pbr_u8x4, pack_r11g11b10f, unpack_pbr_u8x4,
};
use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use std::f32::consts::TAU;

/// Instance flag matching `Rays House` `INSTANCE_FLAG_LEANS`: wind-swaying plants
/// preserve temporal shadow/TAA history instead of triggering moving-caster invalidation.
pub const GPU_INSTANCE_LEANS: u32 = 1 << 0;
/// Instance flag for moving casters that invalidate shadow history.
pub const GPU_INSTANCE_MOVING_CASTER: u32 = 1 << 1;
/// Instance flag enabling `SoftwareOmm64` micro-triangle alpha pre-rejection.
pub const GPU_INSTANCE_CUTOUT_OMM: u32 = 1 << 2;

/// `64`-byte POD Koopman spectral eigenmode wind descriptor (`#[repr(C, align(16))]`).
///
/// Layout matches `foreplay_core::arbor::KoopmanFloraModes64` bit-for-bit:
/// 4 dominant complex-conjugate oscillation modes `(omega, phase, gain)`, horizontal
/// wind axis `wind_dir_xz`, `seasonal_hue_shift_deg`, and `snow_droop`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct KoopmanWind64 {
    /// Four dominant Koopman modal angular frequencies (`rad/s`).
    pub mode_omega: [f32; 4],
    /// Four modal phase offsets (`radians`).
    pub mode_phase: [f32; 4],
    /// Four modal displacement amplitude gains.
    pub mode_gain: [f32; 4],
    /// Normalized prevailing horizontal sway axis `[dir_x, dir_z]`.
    pub wind_dir_xz: [f32; 2],
    /// Seasonal hue shift (degrees).
    pub seasonal_hue_shift_deg: f32,
    /// Snow/rain canopy droop factor `[0.0, 1.0]`.
    pub snow_droop: f32,
}

const _: () = assert!(std::mem::size_of::<KoopmanWind64>() == 64);

impl KoopmanWind64 {
    /// Synthesize a 64-byte [`KoopmanWind64`] bundle from a Flora [`Species`], [`Env`], and seed.
    #[must_use]
    pub fn from_species(sp: &Species, env: &Env, seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x4B00_9AAA);
        let compliance = match sp.form {
            Form::Conifer => 0.35 + sp.droop * 0.6,
            Form::Broadleaf => 0.50 + sp.droop * 0.8,
            Form::Shrub => 0.65,
            Form::Fern => 0.85,
        }
        .clamp(0.05, 1.0);
        let base_omega = (1.1 + 1.8 * (1.0 - compliance)).clamp(0.6, 4.0);
        let w_xz = Vec2::new(env.wind_dir.cos(), env.wind_dir.sin()).normalize_or(Vec2::X);
        let ph = env.season.rem_euclid(1.0);
        let autumn = if ph > 0.35 && ph < 0.72 { 26.0 } else { 0.0 };
        let spring = if ph < 0.16 { -8.0 } else { 0.0 };
        let snow_base = env.light().season[3];
        let snow_droop = (snow_base
            * match sp.form {
                Form::Conifer => 0.42,
                Form::Fern => 0.55,
                _ => 0.22,
            })
        .clamp(0.0, 1.0);

        Self {
            mode_omega: [
                base_omega,
                base_omega * 2.17,
                base_omega * 4.35,
                base_omega * 7.80,
            ],
            mode_phase: [
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
            ],
            mode_gain: [
                0.55 * compliance,
                0.28 * compliance,
                0.12 * compliance,
                0.05 * compliance,
            ],
            wind_dir_xz: w_xz.to_array(),
            seasonal_hue_shift_deg: autumn + spring,
            snow_droop,
        }
    }

    /// Evaluate continuous 3D Koopman modal wind + snow-droop displacement at `height_norm in [0, 1]`.
    #[must_use]
    pub fn evaluate_displacement(
        &self,
        height_norm: f32,
        lever_m: f32,
        time_sec: f32,
        wind_speed_mps: f32,
        extra_snow_droop: f32,
    ) -> Vec3 {
        let h = height_norm.clamp(0.0, 1.0);
        let cant = h * h * lever_m.max(0.0);
        let dir = Vec2::from_array(self.wind_dir_xz).normalize_or(Vec2::X);
        let perp = Vec2::new(-dir.y, dir.x);
        let amp_scale = (wind_speed_mps.max(0.0) * 0.08).min(2.5);

        let mut along = 0.0_f32;
        let mut cross = 0.0_f32;
        for m in 0..4 {
            let phase = self.mode_omega[m] * time_sec + self.mode_phase[m];
            along += self.mode_gain[m] * phase.sin();
            cross += self.mode_gain[m] * 0.42 * (phase * 1.13 + 0.7).cos();
        }
        let horiz = (dir * along + perp * cross) * (cant * amp_scale);
        let total_droop = (self.snow_droop + extra_snow_droop).clamp(0.0, 1.0);
        let droop_y = -total_droop * cant * 0.24 - 0.12 * horiz.length_squared().min(2.0) * h;
        Vec3::new(horiz.x, droop_y, horiz.y)
    }
}

/// Output of [`FloraDynamicState::evaluate_guarded_motion`] for `Rays House` TAA/ForeplaySR.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoliageMotionOutput {
    /// Current-frame clamped world displacement (m).
    pub curr_offset: Vec3,
    /// Previous-frame clamped world displacement (m).
    pub prev_offset: Vec3,
    /// Motion vector delta `curr_offset - prev_offset` (m).
    pub motion_delta: Vec3,
    /// `true` if angular velocity or per-frame displacement clamping activated.
    pub clamped: bool,
    /// Instance flags (`GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM`).
    pub instance_flags: u32,
}

/// `96`-byte GPU-ready dynamic foliage state (`#[repr(C, align(16))]` `Pod + Zeroable`).
///
/// Packs `KoopmanWind64` (`64 B`), thin leaf/twig lean stiffness, TAA/ForeplaySR angular-velocity
/// & per-frame displacement clamps, snow droop load, and `GPU_INSTANCE_LEANS` flags.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FloraDynamicState {
    pub koopman: KoopmanWind64,
    /// Thin leaf/twig lean stiffness (`[0.05, 1.0]`: higher = stiffer twigs/needles, less flutter).
    pub lean_stiffness: f32,
    /// Maximum angular velocity clamp (`rad/s`) preventing sub-pixel needle TAA smear.
    pub max_angular_vel_rad_s: f32,
    /// Maximum per-frame displacement delta (`m`) allowed between consecutive frames.
    pub max_frame_disp_m: f32,
    /// Snow load weight `[0.0, 1.0]` increasing downward branch bend & damping flutter.
    pub snow_load: f32,
    /// Current wind speed (`m/s`).
    pub wind_speed_mps: f32,
    /// Previous frame simulation time (`s`).
    pub prev_time_sec: f32,
    /// Current frame simulation time (`s`).
    pub curr_time_sec: f32,
    /// Instance flags (`GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM`).
    pub instance_flags: u32,
}

const _: () = assert!(std::mem::size_of::<FloraDynamicState>() == 96);

impl Default for FloraDynamicState {
    fn default() -> Self {
        Self {
            koopman: KoopmanWind64::default(),
            lean_stiffness: 0.65,
            max_angular_vel_rad_s: 3.5,
            max_frame_disp_m: 0.045,
            snow_load: 0.0,
            wind_speed_mps: 1.0,
            prev_time_sec: 0.0,
            curr_time_sec: 0.016_667,
            instance_flags: GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM,
        }
    }
}

impl FloraDynamicState {
    /// Construct a jitter-guarded [`FloraDynamicState`] tuned to `sp` and `env`.
    #[must_use]
    pub fn from_species_and_env(sp: &Species, env: &Env, seed: u64) -> Self {
        let koopman = KoopmanWind64::from_species(sp, env, seed);
        // Needles (SpruceShoot / PineTuft) get tighter stiffness and angular clamps so
        // ForeplaySR/TAA never smears thin sub-pixel silhouette edges.
        let (lean_stiffness, max_angular_vel_rad_s, max_frame_disp_m) = match sp.leaf {
            LeafShape::SpruceShoot | LeafShape::PineTuft => (0.82, 2.4, 0.028),
            LeafShape::FernFrond => (0.45, 4.2, 0.055),
            LeafShape::Birch => (0.55, 4.0, 0.048),
            _ => (0.68, 3.2, 0.040),
        };
        let light = env.light();
        Self {
            koopman,
            lean_stiffness,
            max_angular_vel_rad_s,
            max_frame_disp_m,
            snow_load: light.season[3],
            wind_speed_mps: light.wind[2].max(0.0) * crate::env::MPS,
            prev_time_sec: (env.time - 1.0 / 60.0).max(0.0),
            curr_time_sec: env.time,
            instance_flags: GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM,
        }
    }

    /// Advance frame timestamps cleanly.
    pub fn advance(&mut self, dt_sec: f32, wind_speed_mps: f32, snow_load: f32) {
        self.prev_time_sec = self.curr_time_sec;
        self.curr_time_sec += dt_sec.max(1e-4);
        self.wind_speed_mps = wind_speed_mps.max(0.0);
        self.snow_load = snow_load.clamp(0.0, 1.0);
    }

    /// Evaluate TAA/ForeplaySR jitter-guarded wind motion for a twig/leaf vertex at `height_norm`,
    /// `lever_m`, local `flex`, `leaf_phase`, and projected pixel size `projected_px`.
    #[must_use]
    pub fn evaluate_guarded_motion(
        &self,
        height_norm: f32,
        lever_m: f32,
        flex: f32,
        leaf_phase: f32,
        projected_px: f32,
    ) -> FoliageMotionOutput {
        let dt = (self.curr_time_sec - self.prev_time_sec).max(1e-4);
        let stiffness_scale = (1.15 - self.lean_stiffness * 0.75).clamp(0.20, 1.0);
        let snow_damp = 1.0 - self.snow_load.clamp(0.0, 1.0) * 0.45;
        // Sub-pixel needle jitter attenuation: fade high-frequency oscillation below 4 px.
        let t_px = ((projected_px - 0.5) / 3.5).clamp(0.0, 1.0);
        let subpx_atten = t_px * t_px * (3.0 - 2.0 * t_px);
        let eff_flex =
            flex.clamp(0.0, 1.0) * stiffness_scale * snow_damp * (0.25 + 0.75 * subpx_atten);

        let eval_at = |t: f32| -> Vec3 {
            let base = self.koopman.evaluate_displacement(
                height_norm,
                lever_m,
                t,
                self.wind_speed_mps,
                self.snow_load,
            );
            // High-frequency twig/blade flutter attenuated by lean_stiffness & projected pixel size
            let flut_amp = self.wind_speed_mps.min(30.0) * 0.012 * eff_flex * subpx_atten;
            let flut = Vec3::new(
                (t * 6.2 + leaf_phase * TAU).sin() * flut_amp,
                (t * 5.1 + leaf_phase * 9.0).cos() * flut_amp * 0.35,
                (t * 6.8 + leaf_phase * 11.0).cos() * flut_amp,
            );
            base * (0.4 + 0.6 * stiffness_scale) + flut
        };

        let prev_offset = eval_at(self.prev_time_sec);
        let raw_curr = eval_at(self.curr_time_sec);
        let raw_delta = raw_curr - prev_offset;
        let max_ang_step = self.max_angular_vel_rad_s.max(0.1) * lever_m.max(0.1) * dt;
        let max_step = self.max_frame_disp_m.max(1e-4).min(max_ang_step);

        let delta_len = raw_delta.length();
        let (curr_offset, motion_delta, clamped) = if delta_len > max_step {
            let d = raw_delta * (max_step / delta_len);
            (prev_offset + d, d, true)
        } else {
            (raw_curr, raw_delta, false)
        };

        FoliageMotionOutput {
            curr_offset,
            prev_offset,
            motion_delta,
            clamped,
            instance_flags: self.instance_flags | GPU_INSTANCE_LEANS,
        }
    }
}

// ============================================================================
// CausalField Environmental Response (Moisture, Temp, Burn, Char, Snow)
// ============================================================================

/// Environmental sample mirroring `CausalField`'s `WorldFieldCell32` state (`32 B` POD).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CausalEnvSample {
    /// Soil/canopy moisture `[0.0, 1.0]`.
    pub moisture: f32,
    /// Air/surface temperature (`°C`, ambient `~18.0`, fire `> 250.0`).
    pub temperature_c: f32,
    /// Active burn/flame intensity `[0.0, 1.0]`.
    pub burn_severity: f32,
    /// Accumulated charcoal / ash carbonization `[0.0, 1.0]`.
    pub char_severity: f32,
    /// Canopy snow load `[0.0, 1.0]`.
    pub snow_load: f32,
    /// Surface water film wetness `[0.0, 1.0]`.
    pub wetness: f32,
    /// Local wind speed (`m/s`).
    pub wind_speed_mps: f32,
    /// Simulation time step (`s`).
    pub dt_sec: f32,
}

const _: () = assert!(std::mem::size_of::<CausalEnvSample>() == 32);

impl Default for CausalEnvSample {
    fn default() -> Self {
        Self {
            moisture: 0.55,
            temperature_c: 18.0,
            burn_severity: 0.0,
            char_severity: 0.0,
            snow_load: 0.0,
            wetness: 0.0,
            wind_speed_mps: 1.0,
            dt_sec: 1.0 / 60.0,
        }
    }
}

/// Botanical response evaluated from [`CausalEnvSample`] (`48 B`, `#[repr(C, align(16))]` `Pod`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FloraCausalResponse {
    /// Drought/heat chlorophyll browning `[0.0, 1.0]`.
    pub chlorophyll_browning: f32,
    /// Wet leaf cuticle sheen boost `[0.0, 1.0]`.
    pub wet_sheen: f32,
    /// Porosity darkening multiplier `[0.0, 1.0]` (`1.0` = dry, `< 1.0` = wet darkened).
    pub porosity_darken: f32,
    /// Carbonized charcoal albedo blend `[0.0, 1.0]`.
    pub char_blackening: f32,
    /// Linear HDR ember emission scalar (`>= 0.0`).
    pub ember_glow: f32,
    /// Leaf retention fraction `[0.0, 1.0]` after fire/ember defoliation.
    pub leaf_retention: f32,
    /// Snow bend / droop weight `[0.0, 1.0]`.
    pub snow_bend: f32,
    /// High-frequency wind jitter damping `[0.0, 1.0]`.
    pub jitter_damping: f32,
    /// Blackbody ember glow linear HDR RGB.
    pub emissive_rgb: [f32; 3],
    /// Instance flags (`GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM`).
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<FloraCausalResponse>() == 48);

impl Default for FloraCausalResponse {
    fn default() -> Self {
        Self::from_causal_sample(&CausalEnvSample::default(), false)
    }
}

impl FloraCausalResponse {
    /// Compute unified botanical causal response from environment moisture, temperature,
    /// burn severity, char severity, snow load, and surface wetness.
    #[must_use]
    pub fn from_causal_sample(s: &CausalEnvSample, evergreen: bool) -> Self {
        let moisture = s.moisture.clamp(0.0, 1.0);
        let wetness = s.wetness.clamp(0.0, 1.0);
        let burn = s.burn_severity.clamp(0.0, 1.0);
        let char_s = s.char_severity.clamp(0.0, 1.0);
        let snow = s.snow_load.clamp(0.0, 1.0);

        // 1. Chlorophyll browning from drought (moisture < 0.35) + heat (> 32 C)
        let drought = ((0.35 - moisture) / 0.35).clamp(0.0, 1.0);
        let heat_stress = ((s.temperature_c - 32.0) / 55.0).clamp(0.0, 1.0);
        let evergreen_res = if evergreen { 0.55 } else { 1.0 };
        let chlorophyll_browning =
            ((drought * 0.75 + heat_stress * 0.85) * evergreen_res).clamp(0.0, 1.0);

        // 2. Wet leaf sheen + porosity darkening (suppressed where charred/burning)
        let wet_eff = (wetness.max(moisture * 0.35)).clamp(0.0, 1.0) * (1.0 - char_s * 0.8);
        let wet_sheen = wet_eff;
        let porosity_darken = 1.0 - wet_eff * 0.42;

        // 3. Fire char, blackbody ember glow, and leaf defoliation loss
        let temp_burn = ((s.temperature_c - 220.0) / 500.0).clamp(0.0, 1.0);
        let active_burn = burn.max(temp_burn * (1.0 - wetness * 0.6));
        let char_blackening = char_s.max(active_burn * 0.75).clamp(0.0, 1.0);
        let ember_glow = if active_burn > 0.02 {
            active_burn.powf(1.4) * (4.0 + 8.0 * temp_burn)
        } else {
            0.0
        };
        let emissive_rgb = [ember_glow * 1.0, ember_glow * 0.28, ember_glow * 0.03];
        let leaf_loss = (char_s * 0.92 + active_burn * 0.65).clamp(0.0, 1.0);
        let leaf_retention = (1.0 - leaf_loss).clamp(0.0, 1.0);

        // 4. Snow bend & wet/snow wind jitter damping
        let snow_bend = snow;
        let jitter_damping = (1.0 - snow * 0.45 - wet_eff * 0.15).clamp(0.35, 1.0);

        Self {
            chlorophyll_browning,
            wet_sheen,
            porosity_darken,
            char_blackening,
            ember_glow,
            leaf_retention,
            snow_bend,
            jitter_damping,
            emissive_rgb,
            flags: GPU_INSTANCE_LEANS | GPU_INSTANCE_CUTOUT_OMM,
        }
    }

    /// Apply this causal response directly to a [`RelightableFloraSplat48`] (browning, wet sheen,
    /// porosity darkening, fire char blackening, HDR ember glow, and ember defoliation opacity).
    #[must_use]
    pub fn apply_to_splat(&self, splat: &RelightableFloraSplat48) -> RelightableFloraSplat48 {
        let mut out = *splat;
        let mut alb = Vec3::from_array(splat.albedo());
        // Chlorophyll drought/heat browning -> dry ochre/brown
        let brown_col = Vec3::new(0.24, 0.14, 0.04);
        alb = alb.lerp(brown_col, self.chlorophyll_browning * 0.85);
        // Porosity wet darkening
        alb *= self.porosity_darken;
        // Charcoal floor
        let char_col = Vec3::new(0.02, 0.02, 0.02);
        alb = alb.lerp(char_col, self.char_blackening);
        out.albedo_r11g11b10f = pack_r11g11b10f(alb.to_array());

        // PBR update: wet sheen lowers roughness, char reduces translucency
        let [rough, trans, por, ao] = unpack_pbr_u8x4(splat.pbr_u8x4);
        let new_rough =
            (rough * (1.0 - 0.65 * self.wet_sheen) + 0.35 * self.char_blackening).clamp(0.05, 1.0);
        let new_trans =
            (trans * (1.0 - self.chlorophyll_browning * 0.6) * (1.0 - self.char_blackening))
                .clamp(0.0, 1.0);
        let new_por = (por.max(self.wet_sheen * 0.5)).clamp(0.0, 1.0);
        out.pbr_u8x4 = pack_pbr_u8x4(new_rough, new_trans, new_por, ao);

        // Ember glow + defoliation opacity reduction
        let old_em = Vec3::from_array(splat.emissive());
        let new_em = (old_em + Vec3::from_array(self.emissive_rgb)).to_array();
        out.emissive_r11g11b10f = pack_r11g11b10f(new_em);

        let (sc, op) = splat.scale_and_opacity();
        let new_op = (op * self.leaf_retention).clamp(0.0, 1.0);
        out.scale_opacity_fp16[1] = pack_f16x2(sc.z, new_op);
        out
    }

    /// Apply snow bend and jitter damping to a [`FloraDynamicState`].
    #[must_use]
    pub fn apply_to_dynamic_state(&self, state: &FloraDynamicState) -> FloraDynamicState {
        let mut out = *state;
        out.snow_load = out.snow_load.max(self.snow_bend).clamp(0.0, 1.0);
        out.koopman.snow_droop = out.koopman.snow_droop.max(self.snow_bend).clamp(0.0, 1.0);
        out.max_angular_vel_rad_s *= self.jitter_damping;
        out.max_frame_disp_m *= self.jitter_damping;
        out.instance_flags |= self.flags;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::species;

    #[test]
    fn dynamics_struct_sizes_and_flags_match_abi() {
        assert_eq!(std::mem::size_of::<KoopmanWind64>(), 64);
        assert_eq!(std::mem::size_of::<FloraDynamicState>(), 96);
        assert_eq!(std::mem::size_of::<CausalEnvSample>(), 32);
        assert_eq!(std::mem::size_of::<FloraCausalResponse>(), 48);
        assert_eq!(GPU_INSTANCE_LEANS, 1);
    }

    #[test]
    fn jitter_guard_clamps_extreme_storm_needle_motion_for_taa() {
        let env = Env {
            wind: 25.0,
            ..Default::default()
        }; // extreme gale
        let dyn_state = FloraDynamicState::from_species_and_env(&species::SPRUCE, &env, 99);
        assert_ne!(dyn_state.instance_flags & GPU_INSTANCE_LEANS, 0);

        // Sub-pixel distant needle (1.0 px) in gale winds must be tightly bounded
        let m = dyn_state.evaluate_guarded_motion(1.0, 8.0, 1.0, 0.35, 1.0);
        assert!(m.motion_delta.length() <= dyn_state.max_frame_disp_m + 1e-5);
        assert_ne!(m.instance_flags & GPU_INSTANCE_LEANS, 0);
    }

    #[test]
    fn causal_response_reacts_to_moisture_temp_burn_char_and_snow() {
        let wet_sample = CausalEnvSample {
            moisture: 0.95,
            wetness: 0.9,
            snow_load: 0.0,
            ..Default::default()
        };
        let wet_resp = FloraCausalResponse::from_causal_sample(&wet_sample, false);
        assert!(wet_resp.wet_sheen > 0.8);
        assert!(wet_resp.porosity_darken < 0.7);
        assert!(wet_resp.chlorophyll_browning < 0.05);

        let drought_sample = CausalEnvSample {
            moisture: 0.05,
            temperature_c: 48.0,
            ..Default::default()
        };
        let drought_resp = FloraCausalResponse::from_causal_sample(&drought_sample, false);
        assert!(drought_resp.chlorophyll_browning > 0.8);

        let fire_sample = CausalEnvSample {
            moisture: 0.05,
            temperature_c: 550.0,
            burn_severity: 0.9,
            char_severity: 0.8,
            ..Default::default()
        };
        let fire_resp = FloraCausalResponse::from_causal_sample(&fire_sample, false);
        assert!(fire_resp.char_blackening > 0.75);
        assert!(fire_resp.ember_glow > 2.0);
        assert!(fire_resp.leaf_retention < 0.15);

        let snow_sample = CausalEnvSample {
            snow_load: 0.85,
            ..Default::default()
        };
        let snow_resp = FloraCausalResponse::from_causal_sample(&snow_sample, true);
        assert!(snow_resp.snow_bend > 0.8);
        assert!(snow_resp.jitter_damping < 0.7);

        // Apply to a splat and verify albedo darkens, ember emits, opacity drops
        let splat = RelightableFloraSplat48::new(
            Vec3::ZERO,
            bevy_math::Quat::IDENTITY,
            Vec3::splat(1.0),
            0.9,
            [0.08, 0.20, 0.04],
            Vec3::Y,
            [0.5, 0.5, 0.4, 0.9],
            0,
            [0.0, 0.0, 0.0],
            0,
            2,
            GPU_INSTANCE_LEANS as u8,
            0.5,
        );
        let charred = fire_resp.apply_to_splat(&splat);
        assert!(charred.emissive()[0] > 1.0);
        assert!(charred.albedo()[1] < splat.albedo()[1]);
        assert!(charred.scale_and_opacity().1 < 0.15);
    }
}
