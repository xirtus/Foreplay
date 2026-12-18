// SPDX-License-Identifier: MPL-2.0
//! Zero-boilerplate Foreplay Engine plug-in for **Neptune (`v0.4.0`)**.
//!
//! Drop AAA real-time water, waterfalls, Eikonal 3D curling shorebreak barrels, mirror-wet swash,
//! surfboard/barrel-tube hydrodynamics, infinite hexagonal CDLOD ocean, 42°/52° mist rainbows,
//! 3D APIC/FLIP splashes, indirect SSFR, and 64-byte non-blocking coastal/waterfall acoustic telemetry
//! into **any** Foreplay project in 1–3 lines:
//!
//! ```ignore
//! use foreplay_render::{NeptunePlugin, NeptunePresetKind, NeptuneRenderTargets};
//!
//! // 1. Attach once during project/scene init (or load from `neptune_preset.json`):
//! let mut neptune = NeptunePlugin::attach_to_render_device(
//!     &render_device,
//!     NeptunePresetKind::FullConvergence,
//!     1280,
//!     720,
//! )?;
//!
//! // 2. Each frame: single call steps physics + renders + feeds spatial audio:
//! neptune.tick_and_render(device, queue, &mut encoder, dt, &camera, sun_dir, sun_color, &targets);
//! let mix = neptune.audio_mix(device);
//! ```

use bevy_math::{Mat4, Vec3};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use neptune::{
    CoastalWaterSample, NeptuneAcousticTelemetry, NeptuneCameraView, NeptunePreset,
    NeptuneRenderTargets, NeptuneWorld, NeptuneWorldConfig, ShorebreakSwellCoupling,
    TubeQueryResult,
};

use crate::{PerspectiveCamera3D, RenderHardwareError, WgpuRenderDevice};

/// Serializable high-level Neptune fluid topology preset for Foreplay scenes and templates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NeptunePresetKind {
    /// Cliff waterfall + 2-hop rock ledges + GPU two-way plunge pool + poured-glass ribbons/streaks
    /// + 32³ curl-LUT volumetric vapor with 42°/52° mist rainbow + 64-byte acoustics.
    WaterfallAndPlungePool,
    /// 3-cascade GPU IFFT ocean + infinite 16 m→50 km hexagonal CDLOD ocean renderer
    /// + coastal SWE surf & 21-frame curling waves + 64-byte acoustics.
    OpenOceanAndCoast,
    /// Full AAA convergence wiring every Neptune physics, rendering, and acoustic subsystem.
    FullConvergence,
}

impl From<NeptunePresetKind> for NeptunePreset {
    #[inline]
    fn from(kind: NeptunePresetKind) -> Self {
        match kind {
            NeptunePresetKind::WaterfallAndPlungePool => Self::WaterfallAndPlungePool,
            NeptunePresetKind::OpenOceanAndCoast => Self::OpenOceanAndCoast,
            NeptunePresetKind::FullConvergence => Self::FullConvergence,
        }
    }
}

fn default_shorebreak_sss() -> f32 {
    1.15
}

fn default_sand_churn_strength() -> f32 {
    0.85
}

fn default_wave_line_period_s() -> f32 {
    10.5
}

/// JSON-serializable plug-in configuration for instant Foreplay project bootstrap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeptunePluginConfig {
    /// Selected AAA starter topology.
    pub preset: NeptunePresetKind,
    /// Target viewport width in pixels.
    pub viewport_width: u32,
    /// Target viewport height in pixels.
    pub viewport_height: u32,
    /// World-space sea / plunge-pool elevation in meters.
    pub water_level_y: f32,
    /// SWE substeps executed per frame (`1..=8`, default `2`).
    pub swe_substeps: u32,
    /// Two-way GPU waterfall-to-plunge-pool coupling strength (`0.0..=3.0`, default `1.0`).
    pub plunge_couple_strength: f32,
    /// HPG 2024 hexagonal aperiodic ocean tiling blend (`0.0..=1.0`, default `1.0`).
    pub hex_tiling_strength: f32,
    /// Physical 42°/52° mist rainbow intensity (`0.0..=2.0`, default `1.0`).
    pub rainbow_intensity: f32,
    /// Mie backscatter glory & forward silver-lining strength (`0.0..=2.0`, default `1.0`).
    pub glory_intensity: f32,
    /// 4-tap crepuscular mist sun-shaft intensity (`0.0..=2.0`, default `1.0`).
    pub sun_shaft_intensity: f32,
    /// Backlit Jerlov 1C emerald-jade shorebreak barrel SSS intensity (`0.0..=2.5`, default `1.15`).
    #[serde(default = "default_shorebreak_sss")]
    pub shorebreak_sss: f32,
    /// Shallow impact roller suspended sand-churn strength (`0.0..=1.5`, default `0.85`).
    #[serde(default = "default_sand_churn_strength")]
    pub sand_churn_strength: f32,
    /// Dominant coastal shorebreak wave-line period in seconds (`4.0..=20.0`, default `10.5`).
    #[serde(default = "default_wave_line_period_s")]
    pub wave_line_period_s: f32,
}

impl NeptunePluginConfig {
    /// Construct a default configuration for a preset and viewport resolution.
    #[must_use]
    pub fn for_preset(preset: NeptunePresetKind, width: u32, height: u32) -> Self {
        Self {
            preset,
            viewport_width: width.max(1),
            viewport_height: height.max(1),
            water_level_y: 0.0,
            swe_substeps: 2,
            plunge_couple_strength: 1.0,
            hex_tiling_strength: 1.0,
            rainbow_intensity: 1.0,
            glory_intensity: 1.0,
            sun_shaft_intensity: 1.0,
            shorebreak_sss: default_shorebreak_sss(),
            sand_churn_strength: default_sand_churn_strength(),
            wave_line_period_s: default_wave_line_period_s(),
        }
    }

    /// Deserialize a [`NeptunePluginConfig`] from a JSON string (e.g., `neptune_preset.json`).
    pub fn from_json(json: &str) -> Result<Self, RenderHardwareError> {
        serde_json::from_str(json)
            .map_err(|e| RenderHardwareError::Execution(format!("invalid Neptune preset JSON: {e}")))
    }

    /// Serialize this configuration as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, RenderHardwareError> {
        serde_json::to_string_pretty(self)
            .map_err(|e| RenderHardwareError::Execution(format!("failed to serialize Neptune preset: {e}")))
    }

    /// Convert to an engine-level [`NeptuneWorldConfig`].
    #[must_use]
    pub fn to_world_config(&self) -> NeptuneWorldConfig {
        let mut cfg = NeptuneWorldConfig::for_preset(
            self.preset.into(),
            self.viewport_width.max(1),
            self.viewport_height.max(1),
        );
        cfg.water_level_y = self.water_level_y;
        cfg.swe_substeps = self.swe_substeps.clamp(1, 8);
        cfg.plunge_couple_strength = self.plunge_couple_strength.clamp(0.0, 3.0);
        cfg.ocean_render_config.hex_tiling_strength = self.hex_tiling_strength.clamp(0.0, 1.0);
        cfg.vapor_params.rainbow_intensity = self.rainbow_intensity.clamp(0.0, 2.0);
        cfg.vapor_params.glory_intensity = self.glory_intensity.clamp(0.0, 2.0);
        cfg.vapor_params.sun_shaft_intensity = self.sun_shaft_intensity.clamp(0.0, 2.0);
        cfg.shorebreak_config.sss_strength = self.shorebreak_sss.clamp(0.0, 2.5);
        cfg.shorebreak_config.sand_churn_strength = self.sand_churn_strength.clamp(0.0, 1.5);
        cfg.shorebreak_config.wave_line_period_s = self.wave_line_period_s.clamp(4.0, 20.0);
        cfg
    }
}

impl Default for NeptunePluginConfig {
    fn default() -> Self {
        Self::for_preset(NeptunePresetKind::FullConvergence, 1280, 720)
    }
}

/// Normalized, spatial-audio-ready mixer gains derived from Neptune's 64-byte non-blocking
/// GPU acoustic telemetry ring (`foreplay-audio` drop-in feed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NeptuneAudioMix {
    /// Continuous waterfall roar gain in `[0.0, 1.0]` driven by plunge impact power (kW).
    pub waterfall_roar_gain: f32,
    /// High-frequency plunge-pool boil & spray hiss gain in `[0.0, 1.0]`.
    pub plunge_boil_gain: f32,
    /// Coastal surf / river rapids crash gain in `[0.0, 1.0]` driven by SWE breaking energy.
    pub surf_crash_gain: f32,
    /// Open-ocean wind & whitecap hiss gain in `[0.0, 1.0]`.
    pub ocean_wind_hiss: f32,
    /// Dominant Minnaert bubble / surf resonant frequency in Hz.
    pub dominant_frequency_hz: f32,
    /// Energy-weighted 3D spatialized acoustic source position `[x, y, z]` in meters.
    pub spatial_source_xyz: [f32; 3],
    /// Raw waterfall discharge in m³/s.
    pub discharge_m3s: f32,
    /// Raw plunge impact kinetic power in kW.
    pub impact_power_kw: f32,
    /// Active cliff-lip segment count.
    pub active_lip_count: u32,
    /// Deep coastal swell sub-bass rumble gain in `[0.0, 1.0]` (`v0.3+` coastal acoustics).
    pub swell_rumble_gain: f32,
    /// Plunging shorebreak barrel lip-thunder impact gain in `[0.0, 1.0]`.
    pub lip_thunder_gain: f32,
    /// Aerated surf / whitewater foam hiss gain in `[0.0, 1.0]`.
    pub whitewater_hiss_gain: f32,
    /// Shallow beach swash run-up & pebble-recede percolation gain in `[0.0, 1.0]`.
    pub swash_recede_gain: f32,
    /// Normalized hollow barrel-tube acoustic enclosure in `[0.0, 1.0]` for underwater/tube LPF.
    pub tube_enclosure_ratio: f32,
}

impl NeptuneAudioMix {
    /// Convert raw GPU [`NeptuneAcousticTelemetry`] into perceptual `[0, 1]` audio mixer gains.
    #[must_use]
    pub fn from_telemetry(t: NeptuneAcousticTelemetry) -> Self {
        let power_kw = (t.impact_power_watts * 1e-3).max(0.0);
        let waterfall_roar_gain = (1.0 - (-power_kw / 1_200.0).exp()).clamp(0.0, 1.0);
        let plunge_boil_gain = (1.0 - (-t.total_discharge_q.max(0.0) / 10.0).exp())
            * (t.mean_impact_velocity / 12.0).clamp(0.25, 1.0);
        let surf_crash_gain =
            (1.0 - (-(t.swe_breaking_energy.max(0.0) / 1_500_000.0)).exp()).clamp(0.0, 1.0);
        let ocean_wind_hiss = (t.ocean_whitecap_coverage * 8.0).clamp(0.0, 1.0);
        Self {
            waterfall_roar_gain,
            plunge_boil_gain: plunge_boil_gain.clamp(0.0, 1.0),
            surf_crash_gain,
            ocean_wind_hiss,
            dominant_frequency_hz: t.dominant_frequency_hz,
            spatial_source_xyz: [
                t.submerged_centroid_x,
                t.submerged_centroid_y,
                t.submerged_centroid_z,
            ],
            discharge_m3s: t.total_discharge_q,
            impact_power_kw: power_kw,
            active_lip_count: t.active_lip_count,
            swell_rumble_gain: t.swell_rumble().clamp(0.0, 1.0),
            lip_thunder_gain: t.lip_thunder_impact().clamp(0.0, 1.0),
            whitewater_hiss_gain: t.whitewater_hiss().clamp(0.0, 1.0),
            swash_recede_gain: t.swash_pebble_recede().clamp(0.0, 1.0),
            tube_enclosure_ratio: t.tube_enclosure().clamp(0.0, 1.0),
        }
    }
}

/// One-line Foreplay Engine plug-in wrapping [`NeptuneWorld`] with automatic `PerspectiveCamera3D`
/// history tracking, `FeelSpecKnob` inspector export, and spatial audio mix output.
pub struct NeptunePlugin {
    config: NeptunePluginConfig,
    world: NeptuneWorld,
    prev_view_proj: Option<Mat4>,
}

impl std::fmt::Debug for NeptunePlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeptunePlugin")
            .field("preset", &self.config.preset)
            .field("viewport", &(self.config.viewport_width, self.config.viewport_height))
            .field("total_vram_bytes", &self.world.total_vram_bytes())
            .field("frame_index", &self.world.frame_index())
            .finish()
    }
}

impl NeptunePlugin {
    /// Attach Neptune to any `wgpu` device/queue in a single line using a starter preset.
    pub fn attach(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: NeptunePresetKind,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderHardwareError> {
        Self::attach_from_config(
            device,
            queue,
            NeptunePluginConfig::for_preset(preset, width, height),
        )
    }

    /// Attach Neptune directly to a Foreplay [`WgpuRenderDevice`] in a single line.
    pub fn attach_to_render_device(
        render_device: &WgpuRenderDevice,
        preset: NeptunePresetKind,
        width: u32,
        height: u32,
    ) -> Result<Self, RenderHardwareError> {
        let device = render_device
            .device()
            .ok_or_else(|| RenderHardwareError::DeviceLost("WgpuRenderDevice has no hardware device".into()))?;
        let queue = render_device
            .queue()
            .ok_or_else(|| RenderHardwareError::DeviceLost("WgpuRenderDevice has no hardware queue".into()))?;
        Self::attach(device, queue, preset, width, height)
    }

    /// Attach Neptune from an explicit [`NeptunePluginConfig`].
    pub fn attach_from_config(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: NeptunePluginConfig,
    ) -> Result<Self, RenderHardwareError> {
        let world_cfg = config.to_world_config();
        let world = NeptuneWorld::new(device, queue, world_cfg)?;
        Ok(Self {
            config,
            world,
            prev_view_proj: None,
        })
    }

    /// Attach Neptune directly from a JSON preset file string (e.g., `neptune_preset.json`).
    pub fn attach_from_json(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        json: &str,
    ) -> Result<Self, RenderHardwareError> {
        let cfg = NeptunePluginConfig::from_json(json)?;
        Self::attach_from_config(device, queue, cfg)
    }

    /// Convert a native Foreplay [`PerspectiveCamera3D`] + sun light into a [`NeptuneCameraView`],
    /// automatically maintaining previous-frame `view_proj` for `Rg16Float` TAA motion vectors.
    #[must_use]
    pub fn build_camera_view(
        &mut self,
        camera: &PerspectiveCamera3D,
        viewport_width: u32,
        viewport_height: u32,
        sun_direction: Vec3,
        sun_color: Vec3,
    ) -> NeptuneCameraView {
        let view_proj = camera.view_projection_matrix();
        let prev_view_proj = self.prev_view_proj.unwrap_or(view_proj);
        self.prev_view_proj = Some(view_proj);
        NeptuneCameraView {
            position: camera.position,
            view_proj,
            prev_view_proj,
            inv_view_proj: view_proj.inverse(),
            sun_direction: sun_direction.normalize_or(Vec3::new(0.42, 0.55, -0.72).normalize()),
            sun_color,
            viewport_width: viewport_width.max(1),
            viewport_height: viewport_height.max(1),
            near: camera.near.max(1e-3),
            far: camera.far.max(camera.near + 1.0),
        }
    }

    /// Single per-frame call: advances all enabled Neptune GPU physics + renders all fluid passes
    /// (CDLOD infinite ocean, indirect SSFR, frustum-culled poured-glass waterfall + 262k streaks,
    /// `32³` curl-LUT volumetric mist with 42°/52° rainbow & sun shafts) using a Foreplay camera.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_and_render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        camera: &PerspectiveCamera3D,
        viewport_width: u32,
        viewport_height: u32,
        sun_direction: Vec3,
        sun_color: Vec3,
        targets: &NeptuneRenderTargets<'_>,
    ) {
        let cam_view = self.build_camera_view(
            camera,
            viewport_width,
            viewport_height,
            sun_direction,
            sun_color,
        );
        self.world.step(device, queue, encoder, dt, &cam_view);
        self.world.render(device, queue, encoder, &cam_view, targets);
    }

    /// Notify Neptune immediately after `queue.submit(...)` to arm non-blocking 64-byte acoustic
    /// readback with ~1-frame latency.
    #[inline]
    pub fn notify_submitted(&self) {
        self.world.notify_submitted();
    }

    /// Non-blocking poll returning raw 64-byte GPU hydrodynamic telemetry (never stalls the GPU).
    #[must_use]
    pub fn latest_telemetry(&self, device: &wgpu::Device) -> NeptuneAcousticTelemetry {
        self.world.latest_acoustics(device)
    }

    /// Non-blocking poll returning normalized spatial-audio mixer gains for `foreplay-audio`.
    #[must_use]
    pub fn audio_mix(&self, device: &wgpu::Device) -> NeptuneAudioMix {
        NeptuneAudioMix::from_telemetry(self.world.latest_acoustics(device))
    }

    /// Foreplay / Oxide `WorldQuery::water` adapter: evaluate coastal water column state over
    /// terrain/seabed elevation `bed_height_y` at `(world_x, world_z)`. Returns `None` when dry.
    #[must_use]
    pub fn sample_water_over_bed(
        &self,
        world_x: f32,
        world_z: f32,
        bed_height_y: f32,
    ) -> Option<CoastalWaterSample> {
        self.world
            .sample_water_over_bed(world_x, world_z, bed_height_y)
    }

    /// Query analytical 3D shorebreak barrel tube geometry (floor/ceiling Y, lip thickness,
    /// air-pocket cover, and oriented 3D normal) for surfing, swimming, or camera immersion.
    #[must_use]
    pub fn query_shorebreak_tube(&self, world_xz: [f32; 2], y: f32) -> Option<TubeQueryResult> {
        self.world.query_shorebreak_tube(world_xz, y)
    }

    /// Inject a two-way surfboard/boat/swimmer rail carve wake and spray roostertail directly into
    /// Neptune's GPU shorebreak & ocean impact ring.
    pub fn inject_rider_carve(
        &mut self,
        world_xz: [f32; 2],
        velocity_xz: [f32; 2],
        rail_angle_rad: f32,
        spray_intensity: f32,
    ) -> Option<usize> {
        self.world
            .inject_rider_carve(world_xz, velocity_xz, rail_angle_rad, spray_intensity)
    }

    /// Re-couple the live 3-cascade IFFT ocean spectrum (`OceanConfig`) into coastal shorebreak
    /// swell height, period, and offshore spindrift wind.
    pub fn sync_shorebreak_to_ocean(&mut self) -> Option<ShorebreakSwellCoupling> {
        self.world.sync_shorebreak_to_ocean()
    }

    /// Exact live total GPU VRAM allocated by all active Neptune subsystems, in bytes.
    #[inline]
    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        self.world.total_vram_bytes()
    }

    /// Active plug-in configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &NeptunePluginConfig {
        &self.config
    }

    /// Borrow the underlying [`NeptuneWorld`] for fine-grained subsystem access.
    #[inline]
    #[must_use]
    pub const fn world(&self) -> &NeptuneWorld {
        &self.world
    }

    /// Mutably borrow the underlying [`NeptuneWorld`] for fine-grained subsystem control.
    #[inline]
    pub fn world_mut(&mut self) -> &mut NeptuneWorld {
        &mut self.world
    }

    /// Export live Foreplay Editor / Inspector / MCP [`FeelSpecKnob`] controls for Neptune.
    #[must_use]
    pub fn feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "neptune.rainbow_intensity".into(),
                intent: "Physical 42°/52° spectral mist rainbow luminance".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.config.rainbow_intensity),
            },
            FeelSpecKnob {
                key: "neptune.glory_intensity".into(),
                intent: "Anti-solar Mie backscatter mist glory & silver lining".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.config.glory_intensity),
            },
            FeelSpecKnob {
                key: "neptune.sun_shaft_intensity".into(),
                intent: "4-tap crepuscular volumetric sun shafts through mist".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.config.sun_shaft_intensity),
            },
            FeelSpecKnob {
                key: "neptune.hex_tiling_strength".into(),
                intent: "HPG 2024 hexagonal aperiodic ocean tiling strength".into(),
                unit: "ratio".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.config.hex_tiling_strength),
            },
            FeelSpecKnob {
                key: "neptune.plunge_couple_strength".into(),
                intent: "Two-way GPU waterfall-to-plunge-pool mass/momentum/foam coupling".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 3.0,
                default_value: f64::from(self.config.plunge_couple_strength),
            },
            FeelSpecKnob {
                key: "neptune.shorebreak_sss".into(),
                intent: "Backlit Jerlov 1C emerald-jade shorebreak barrel subsurface scattering".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 2.5,
                default_value: f64::from(self.config.shorebreak_sss),
            },
            FeelSpecKnob {
                key: "neptune.sand_churn_strength".into(),
                intent: "Shallow shorebreak impact roller suspended sediment & sand churn".into(),
                unit: "gain".into(),
                min: 0.0,
                max: 1.5,
                default_value: f64::from(self.config.sand_churn_strength),
            },
            FeelSpecKnob {
                key: "neptune.wave_line_period_s".into(),
                intent: "Dominant coastal shorebreak swell wave-line period".into(),
                unit: "s".into(),
                min: 4.0,
                max: 20.0,
                default_value: f64::from(self.config.wave_line_period_s),
            },
        ]
    }

    /// Live-apply a `neptune.*` [`FeelSpecKnob`] value from Foreplay's Editor / Inspector / MCP.
    /// Returns `true` if the key was recognized and applied.
    pub fn apply_feel_knob(&mut self, key: &str, value: f32) -> bool {
        match key {
            "neptune.rainbow_intensity" => {
                let v = value.clamp(0.0, 2.0);
                self.config.rainbow_intensity = v;
                if let Some(vapor) = self.world.vapor_mut() {
                    vapor.params.rainbow_intensity = v;
                }
                true
            }
            "neptune.glory_intensity" => {
                let v = value.clamp(0.0, 2.0);
                self.config.glory_intensity = v;
                if let Some(vapor) = self.world.vapor_mut() {
                    vapor.params.glory_intensity = v;
                }
                true
            }
            "neptune.sun_shaft_intensity" => {
                let v = value.clamp(0.0, 2.0);
                self.config.sun_shaft_intensity = v;
                if let Some(vapor) = self.world.vapor_mut() {
                    vapor.params.sun_shaft_intensity = v;
                }
                true
            }
            "neptune.hex_tiling_strength" => {
                let v = value.clamp(0.0, 1.0);
                self.config.hex_tiling_strength = v;
                if let Some(ocean_ren) = self.world.ocean_renderer_mut() {
                    ocean_ren.set_hex_tiling_strength(v);
                }
                true
            }
            "neptune.plunge_couple_strength" => {
                self.config.plunge_couple_strength = value.clamp(0.0, 3.0);
                true
            }
            "neptune.shorebreak_sss" => {
                let v = value.clamp(0.0, 2.5);
                self.config.shorebreak_sss = v;
                self.world.shorebreak_config_mut().sss_strength = v;
                true
            }
            "neptune.sand_churn_strength" => {
                let v = value.clamp(0.0, 1.5);
                self.config.sand_churn_strength = v;
                self.world.shorebreak_config_mut().sand_churn_strength = v;
                true
            }
            "neptune.wave_line_period_s" => {
                let v = value.clamp(4.0, 20.0);
                self.config.wave_line_period_s = v;
                self.world.shorebreak_config_mut().wave_line_period_s = v;
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neptune_plugin_config_json_and_audio_mix_roundtrip() {
        let cfg = NeptunePluginConfig::for_preset(NeptunePresetKind::FullConvergence, 1920, 1080);
        let json = cfg.to_json_pretty().expect("serialize preset JSON");
        let parsed = NeptunePluginConfig::from_json(&json).expect("deserialize preset JSON");
        assert_eq!(parsed, cfg);

        let telem = NeptuneAcousticTelemetry {
            total_discharge_q: 15.0,
            impact_power_watts: 2_200_000.0,
            swe_breaking_energy: 900_000.0,
            ocean_whitecap_coverage: 0.04,
            submerged_centroid_x: 1.5,
            submerged_centroid_y: 0.2,
            submerged_centroid_z: -4.0,
            mean_impact_velocity: 14.0,
            active_lip_count: 48,
            dominant_frequency_hz: 550.0,
            ..Default::default()
        };
        let mix = NeptuneAudioMix::from_telemetry(telem);
        assert!(mix.waterfall_roar_gain > 0.7);
        assert!(mix.plunge_boil_gain > 0.7);
        assert!(mix.surf_crash_gain > 0.4);
        assert!(mix.ocean_wind_hiss > 0.2);
        assert_eq!(mix.spatial_source_xyz, [1.5, 0.2, -4.0]);
    }

    #[test]
    fn live_metal_neptune_plugin_one_line_attach_and_tick_render() {
        let rd = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        let (w, h) = (640u32, 360u32);
        let mut plugin = NeptunePlugin::attach_to_render_device(
            &rd,
            NeptunePresetKind::FullConvergence,
            w,
            h,
        )
        .expect("1-line NeptunePlugin::attach_to_render_device failed");

        // Verify live FeelSpecKnob export & mutation (including v0.4.0 shorebreak knobs)
        let knobs = plugin.feel_spec_knobs();
        assert_eq!(knobs.len(), 8);
        assert!(plugin.apply_feel_knob("neptune.rainbow_intensity", 1.35));
        assert!(plugin.apply_feel_knob("neptune.hex_tiling_strength", 0.9));
        assert!(plugin.apply_feel_knob("neptune.shorebreak_sss", 1.45));
        assert!(plugin.apply_feel_knob("neptune.sand_churn_strength", 0.95));
        assert!(plugin.apply_feel_knob("neptune.wave_line_period_s", 12.0));
        assert!(!plugin.apply_feel_knob("neptune.unknown_knob", 1.0));

        // Verify v0.4.0 coastal swell coupling, WorldQuery::water bridge, barrel tube query & carve wake
        let coupling = plugin
            .sync_shorebreak_to_ocean()
            .expect("FullConvergence should couple IFFT ocean swell to ShorebreakField");
        assert!(coupling.peak_period_s > 0.0 && coupling.deep_wavelength_m > 0.0);
        let water_col = plugin
            .sample_water_over_bed(-18.0, 0.0, -3.5)
            .expect("submerged ocean/shorebreak point should return CoastalWaterSample");
        assert!(water_col.depth > 1.0 && water_col.surface_height.is_finite());
        assert!(plugin.sample_water_over_bed(40.0, 0.0, 10.0).is_none());
        let tube = plugin
            .query_shorebreak_tube([-6.0, 0.0], 0.8)
            .expect("FullConvergence should expose ShorebreakField tube query");
        assert!(tube.floor_y.is_finite());
        assert!(plugin.inject_rider_carve([-4.0, 2.0], [2.5, -4.0], 0.55, 0.9).is_some());

        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("neptune_plugin_test_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mv_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("neptune_plugin_test_mv"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&Default::default());
        let mv_view = mv_tex.create_view(&Default::default());
        let targets = NeptuneRenderTargets {
            color: &color_view,
            scene_depth: None,
            scene_color: None,
            motion_vectors: Some(&mv_view),
        };

        let mut cam = PerspectiveCamera3D::new(Vec3::new(0.0, 12.0, 34.0), 55.0, w as f32 / h as f32);
        cam.look_at(Vec3::new(0.0, 4.0, 0.0), Vec3::Y);
        cam.far = 50_000.0;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        for _ in 0..4 {
            let mut enc = device.create_command_encoder(&Default::default());
            plugin.tick_and_render(
                device,
                queue,
                &mut enc,
                1.0 / 60.0,
                &cam,
                w,
                h,
                Vec3::new(0.4, 0.55, -0.72),
                Vec3::new(3.2, 2.9, 2.4),
                &targets,
            );
            queue.submit(Some(enc.finish()));
            plugin.notify_submitted();
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "Metal validation error in NeptunePlugin: {err:?}");

        let mix = plugin.audio_mix(device);
        assert!(mix.active_lip_count > 0);
        assert!(mix.waterfall_roar_gain > 0.0);
        assert!(mix.discharge_m3s > 0.0);
        assert!(plugin.total_vram_bytes() > 0);
    }
}
