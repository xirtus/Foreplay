// SPDX-License-Identifier: MPL-2.0
//! Spatial 3D FluidFlux Audio Mixer (`BP_FluxDataAudioComponent` parity, `MPL-2.0`).
//!
//! Loads the 12 extracted FluidFlux `.wav` assets from disk (or falls back to
//! deterministic procedural water/splash buffers when `port_mounts/` is absent)
//! and drives spatialized 3D river/ocean/waterfall/underwater/splash playback
//! from a `10×10` (`60 m`) fluid speed & foam grid matching
//! `BP_FluxDataAudioComponent` (`SourceLocationChange = 0.3`,
//! `SourceVolumeChange = 0.4`, `AmbientVelocity`, `SurfaceDistance`).

use std::path::{Path, PathBuf};

use bevy_math::Vec3;

use crate::codecs::{DecodedAudioAsset, decode_audio_bytes};
use crate::spatial3d::{AttenuationModel, AudioListener3D, AudioStreamPlayer3D};
use crate::timeline::SAMPLE_RATE;

/// Number of cells per axis in the `BP_FluxDataAudioComponent` search grid (`10×10`).
pub const FLUID_AUDIO_GRID_DIVISIONS: usize = 10;

/// Default width of the `10×10` spatial audio search grid in meters (`6000 cm`).
pub const FLUID_AUDIO_GRID_WIDTH_M: f32 = 60.0;

/// Default snap threshold for source relocation in meters (`3000 cm`).
pub const FLUID_AUDIO_SNAP_DISTANCE_M: f32 = 30.0;

/// The 12 FluidFlux audio cues extracted from `Content/FluidFlux/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FluidFluxWavKind {
    MannequinSwimSlow = 0,
    SplashTouch01 = 1,
    SplashTouch02 = 2,
    SplashTouch03 = 3,
    OceanAmbientOver = 4,
    OceanSourceOver = 5,
    RiverAmbient = 6,
    RiverSource = 7,
    WaterAmbientUnder = 8,
    WaterSourceUnder = 9,
    WaterfallAmbient = 10,
    WaterfallNoise = 11,
}

impl FluidFluxWavKind {
    /// All 12 extracted cue kinds in canonical order.
    pub const ALL: [Self; 12] = [
        Self::MannequinSwimSlow,
        Self::SplashTouch01,
        Self::SplashTouch02,
        Self::SplashTouch03,
        Self::OceanAmbientOver,
        Self::OceanSourceOver,
        Self::RiverAmbient,
        Self::RiverSource,
        Self::WaterAmbientUnder,
        Self::WaterSourceUnder,
        Self::WaterfallAmbient,
        Self::WaterfallNoise,
    ];

    /// Expected extracted WAV filename inside `exports/audio/`.
    #[must_use]
    pub const fn filename(self) -> &'static str {
        match self {
            Self::MannequinSwimSlow => "Demo__Mannequin__Audio__SW_Slow.wav",
            Self::SplashTouch01 => "Interaction__Splash__Audio__SW_WaterSplashTouch01.wav",
            Self::SplashTouch02 => "Interaction__Splash__Audio__SW_WaterSplashTouch02.wav",
            Self::SplashTouch03 => "Interaction__Splash__Audio__SW_WaterSplashTouch03.wav",
            Self::OceanAmbientOver => "Surface__Templates__Ocean__Audio__SW_OceanAmbientOver.wav",
            Self::OceanSourceOver => "Surface__Templates__Ocean__Audio__SW_OceanSourceOver.wav",
            Self::RiverAmbient => "Surface__Templates__River__Audio__SW_RiverAmbient.wav",
            Self::RiverSource => "Surface__Templates__River__Audio__SW_RiverSource.wav",
            Self::WaterAmbientUnder => "Surface__Templates__Water__Audio__SW_WaterAmbientUnder.wav",
            Self::WaterSourceUnder => "Surface__Templates__Water__Audio__SW_WaterSourceUnder.wav",
            Self::WaterfallAmbient => "Surface__Templates__Waterfall__Audio__SW_WaterfallAmbient.wav",
            Self::WaterfallNoise => "Surface__Templates__Waterfall__Audio__VS_WaterfallNoise.wav",
        }
    }
}

/// Decoded stereo audio bank holding all 12 FluidFlux stems at a unified sample rate.
#[derive(Clone, Debug)]
pub struct FluidFluxAudioBank {
    pub sample_rate: u32,
    pub loaded_from_disk: [bool; 12],
    clips: Vec<DecodedAudioAsset>,
}

impl FluidFluxAudioBank {
    /// Discover `port_mounts/oracle-runs/ue59-fluidflux/exports/audio/` if present on disk,
    /// falling back to deterministic procedural placeholders for any missing files.
    #[must_use]
    pub fn discover_default(sample_rate: u32) -> Self {
        let candidates = [
            PathBuf::from("port_mounts/oracle-runs/ue59-fluidflux/exports/audio"),
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/oracle-runs/ue59-fluidflux/exports/audio"),
        ];
        for dir in &candidates {
            if dir.is_dir() {
                return Self::load_from_dir(dir, sample_rate);
            }
        }
        Self::procedural_fallback(sample_rate)
    }

    /// Load all available WAV files from `dir`, resampling to `sample_rate` and
    /// generating deterministic fallbacks for any absent entries.
    #[must_use]
    pub fn load_from_dir(dir: &Path, sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        let mut loaded_from_disk = [false; 12];
        let mut clips = Vec::with_capacity(12);

        for (idx, kind) in FluidFluxWavKind::ALL.iter().enumerate() {
            let path = dir.join(kind.filename());
            if let Ok(bytes) = std::fs::read(&path) {
                if let Ok(decoded) = decode_audio_bytes(&bytes, Some("wav")) {
                    loaded_from_disk[idx] = true;
                    clips.push(decoded.resample(sr));
                    continue;
                }
            }
            clips.push(synthesize_fallback_clip(*kind, sr));
        }

        Self {
            sample_rate: sr,
            loaded_from_disk,
            clips,
        }
    }

    /// Deterministic fallback bank with zero external file I/O (safe for sandboxed CI).
    #[must_use]
    pub fn procedural_fallback(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        let clips = FluidFluxWavKind::ALL
            .iter()
            .map(|k| synthesize_fallback_clip(*k, sr))
            .collect();
        Self {
            sample_rate: sr,
            loaded_from_disk: [false; 12],
            clips,
        }
    }

    /// Number of the 12 FluidFlux WAVs loaded directly from disk.
    #[must_use]
    pub fn disk_loaded_count(&self) -> usize {
        self.loaded_from_disk.iter().filter(|&&b| b).count()
    }

    #[must_use]
    pub fn clip(&self, kind: FluidFluxWavKind) -> &DecodedAudioAsset {
        &self.clips[kind as usize]
    }
}

fn synthesize_fallback_clip(kind: FluidFluxWavKind, sample_rate: u32) -> DecodedAudioAsset {
    let duration_secs = match kind {
        FluidFluxWavKind::SplashTouch01
        | FluidFluxWavKind::SplashTouch02
        | FluidFluxWavKind::SplashTouch03
        | FluidFluxWavKind::MannequinSwimSlow => 0.45,
        _ => 1.0,
    };
    let n = ((sample_rate as f32) * duration_secs) as usize;
    let mut frames = Vec::with_capacity(n);
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((kind as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    let alpha = match kind {
        FluidFluxWavKind::WaterAmbientUnder | FluidFluxWavKind::WaterSourceUnder => 0.03,
        FluidFluxWavKind::OceanAmbientOver => 0.08,
        FluidFluxWavKind::WaterfallNoise | FluidFluxWavKind::WaterfallAmbient => 0.35,
        _ => 0.18,
    };

    for i in 0..n {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let w1 = (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        let w2 = ((((seed >> 16) & 0xFF_FFFF) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        lp_l += alpha * (w1 - lp_l);
        lp_r += alpha * (w2 - lp_r);
        let env = if duration_secs < 0.9 {
            let t = (i as f32) / (n.max(1) as f32);
            (1.0 - t).powf(2.0)
        } else {
            1.0
        };
        frames.push([lp_l * 0.35 * env, lp_r * 0.35 * env]);
    }

    DecodedAudioAsset {
        sample_rate,
        channels: 2,
        duration_seconds: duration_secs,
        frames,
    }
}

/// One cell sample from the `10×10` fluid readback grid (or `FluxAsyncQueryRing`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FluidAudioCellSample {
    pub world_pos: Vec3,
    /// Horizontal + vertical flow speed magnitude (`m/s`).
    pub flow_speed_mps: f32,
    /// Surface foam / turbulence density in `[0, 1]`.
    pub foam_density: f32,
    /// Water depth in meters (`<= 0` means dry).
    pub depth_m: f32,
    /// Vertical drop / waterfall intensity in `[0, 1]`.
    pub waterfall_factor: f32,
}

/// One-shot splash voice inside [`FluidFluxSpatialAudio`].
#[derive(Clone, Debug)]
struct SplashVoice {
    active: bool,
    kind: FluidFluxWavKind,
    cursor: usize,
    gain: f32,
    player: AudioStreamPlayer3D,
}

/// Configuration matching `BP_FluxDataAudioComponent` defaults (converted to meters).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidAudioConfig {
    pub search_grid_divisions: usize,
    pub search_grid_width_m: f32,
    pub source_location_change: f32,
    pub source_volume_change: f32,
    /// Converts `m/s` flow speed into normalized `[0, 1]` source intensity (default `0.18`).
    pub velocity_scale: f32,
    /// Distance threshold above which source teleports instead of slewing (`30.0 m`).
    pub teleport_snap_distance_m: f32,
    pub master_gain: f32,
}

impl Default for FluidAudioConfig {
    fn default() -> Self {
        Self {
            search_grid_divisions: FLUID_AUDIO_GRID_DIVISIONS,
            search_grid_width_m: FLUID_AUDIO_GRID_WIDTH_M,
            source_location_change: 0.3,
            source_volume_change: 0.4,
            velocity_scale: 0.18,
            teleport_snap_distance_m: FLUID_AUDIO_SNAP_DISTANCE_M,
            master_gain: 0.85,
        }
    }
}

/// Spatialized FluidFlux audio mixer driven by `10×10` grid readback + camera submersion.
#[derive(Clone, Debug)]
pub struct FluidFluxSpatialAudio {
    pub config: FluidAudioConfig,
    pub bank: FluidFluxAudioBank,
    pub listener: AudioListener3D,
    pub source_player: AudioStreamPlayer3D,
    pub source_volume: f32,
    pub ambient_volume: f32,
    pub ambient_velocity: f32,
    pub waterfall_mix: f32,
    pub river_mix: f32,
    pub ocean_mix: f32,
    /// Signed camera height above water surface (`< 0.0` = underwater).
    pub surface_distance_m: f32,
    loop_cursors: [usize; 12],
    splash_voices: [SplashVoice; 6],
    next_splash_idx: usize,
    next_splash_variant: usize,
}

impl FluidFluxSpatialAudio {
    /// Create a spatial audio mixer backed by `bank`.
    #[must_use]
    pub fn new(bank: FluidFluxAudioBank, config: FluidAudioConfig) -> Self {
        let mut source_player = AudioStreamPlayer3D::new();
        source_player.unit_size = 6.0;
        source_player.max_distance = 80.0;
        source_player.rolloff = 1.0;
        source_player.attenuation_model = AttenuationModel::InverseDistance;

        let make_voice = || {
            let mut p = AudioStreamPlayer3D::new();
            p.unit_size = 3.0;
            p.max_distance = 50.0;
            p.attenuation_model = AttenuationModel::InverseDistance;
            SplashVoice {
                active: false,
                kind: FluidFluxWavKind::SplashTouch01,
                cursor: 0,
                gain: 0.0,
                player: p,
            }
        };

        Self {
            config,
            bank,
            listener: AudioListener3D::default(),
            source_player,
            source_volume: 0.0,
            ambient_volume: 0.0,
            ambient_velocity: 0.0,
            waterfall_mix: 0.0,
            river_mix: 0.0,
            ocean_mix: 1.0,
            surface_distance_m: 1.5,
            loop_cursors: [0; 12],
            splash_voices: [
                make_voice(),
                make_voice(),
                make_voice(),
                make_voice(),
                make_voice(),
                make_voice(),
            ],
            next_splash_idx: 0,
            next_splash_variant: 0,
        }
    }

    /// Auto-discover extracted FluidFlux WAVs on disk (with safe procedural fallback).
    #[must_use]
    pub fn with_default_bank() -> Self {
        Self::new(
            FluidFluxAudioBank::discover_default(SAMPLE_RATE as u32),
            FluidAudioConfig::default(),
        )
    }

    /// Update listener pose and camera-to-water vertical distance (`< 0` = submerged).
    pub fn set_listener(&mut self, listener: AudioListener3D, surface_distance_m: f32) {
        self.listener = listener;
        self.surface_distance_m = if surface_distance_m.is_finite() {
            surface_distance_m
        } else {
            1.0
        };
    }

    /// Consume a `10×10` fluid grid readback slice (e.g. from `FluxAsyncQueryRing`),
    /// locating the peak energetic source cell and computing ambient energy exactly
    /// per `BP_FluxDataAudioComponent::UpdateSource`.
    pub fn update_from_grid(&mut self, cells: &[FluidAudioCellSample]) {
        if cells.is_empty() {
            self.source_volume *= 1.0 - self.config.source_volume_change;
            self.ambient_volume *= 0.75;
            return;
        }

        let cell_count = (self.config.search_grid_divisions * self.config.search_grid_divisions).max(1) as f32;
        let close_radius = (self.config.search_grid_width_m * 0.25).max(1.0);

        let mut best_score = -1.0_f32;
        let mut best_pos = self.listener.position;
        let mut best_speed = 0.0_f32;
        let mut best_waterfall = 0.0_f32;
        let mut close_energy = 0.0_f32;
        let mut distant_energy = 0.0_f32;
        let mut wet_count = 0.0_f32;
        let mut sum_vel = 0.0_f32;
        let mut sum_wf = 0.0_f32;

        for c in cells {
            if c.depth_m <= 0.005 || !c.flow_speed_mps.is_finite() {
                continue;
            }
            wet_count += 1.0;
            let dist = (c.world_pos - self.listener.position).length();
            let norm_vel = (c.flow_speed_mps * self.config.velocity_scale).clamp(0.0, 1.0);
            let energy = (norm_vel + c.foam_density.clamp(0.0, 1.0) * 0.65).clamp(0.0, 1.5);
            sum_vel += norm_vel;
            sum_wf += c.waterfall_factor.clamp(0.0, 1.0);

            if dist <= close_radius {
                close_energy += energy;
            } else {
                distant_energy += energy;
            }

            let score = energy / (1.0 + dist * 0.08);
            if score > best_score {
                best_score = score;
                best_pos = c.world_pos;
                best_speed = norm_vel;
                best_waterfall = c.waterfall_factor.clamp(0.0, 1.0);
            }
        }

        if wet_count <= 0.0 {
            self.source_volume *= 1.0 - self.config.source_volume_change;
            self.ambient_volume *= 0.75;
            return;
        }

        // Index == 0 peak source slewing (BP_FluxDataAudioComponent::UpdateSource)
        let diff = (self.source_player.position - best_pos).length();
        if diff > self.config.teleport_snap_distance_m {
            self.source_player.position = best_pos;
        } else {
            let a = self.config.source_location_change.clamp(0.0, 1.0);
            self.source_player.position = self.source_player.position.lerp(best_pos, a);
        }

        let target_vol = (best_speed * best_speed).clamp(0.0, 1.0);
        let va = self.config.source_volume_change.clamp(0.0, 1.0);
        self.source_volume += (target_vol - self.source_volume) * va;

        // Ambient distant & close density accumulation
        let close_samples = close_energy / cell_count;
        let distant_samples = distant_energy / cell_count;
        self.ambient_volume = (20.0 * close_samples + 5.0 * distant_samples).clamp(0.0, 1.0);
        let mean_vel = (sum_vel / wet_count).clamp(0.0, 1.0);
        self.ambient_velocity += (mean_vel - self.ambient_velocity) * 0.25;

        let mean_wf = ((sum_wf / wet_count) * 0.6 + best_waterfall * 0.4).clamp(0.0, 1.0);
        self.waterfall_mix = mean_wf;
        self.river_mix = ((1.0 - mean_wf) * mean_vel).clamp(0.0, 1.0);
        self.ocean_mix = (1.0 - (self.waterfall_mix + self.river_mix).min(1.0)).max(0.0);
    }

    /// Trigger a spatialized 3D splash one-shot (`SW_WaterSplashTouch01..03`).
    pub fn trigger_splash(&mut self, world_pos: Vec3, intensity: f32) {
        let idx = self.next_splash_idx % self.splash_voices.len();
        self.next_splash_idx = self.next_splash_idx.wrapping_add(1);

        let kind = match self.next_splash_variant % 3 {
            0 => FluidFluxWavKind::SplashTouch01,
            1 => FluidFluxWavKind::SplashTouch02,
            _ => FluidFluxWavKind::SplashTouch03,
        };
        self.next_splash_variant = self.next_splash_variant.wrapping_add(1);

        let v = &mut self.splash_voices[idx];
        v.active = true;
        v.kind = kind;
        v.cursor = 0;
        v.gain = intensity.clamp(0.05, 1.5);
        v.player.position = world_pos;
    }

    /// Trigger the character swimming stroke cue (`Demo__Mannequin__Audio__SW_Slow.wav`).
    pub fn trigger_swim_stroke(&mut self, world_pos: Vec3, intensity: f32) {
        let idx = self.next_splash_idx % self.splash_voices.len();
        self.next_splash_idx = self.next_splash_idx.wrapping_add(1);
        let v = &mut self.splash_voices[idx];
        v.active = true;
        v.kind = FluidFluxWavKind::MannequinSwimSlow;
        v.cursor = 0;
        v.gain = intensity.clamp(0.05, 1.2);
        v.player.position = world_pos;
    }

    fn read_loop_sample(&mut self, kind: FluidFluxWavKind) -> [f32; 2] {
        let frames = &self.bank.clip(kind).frames;
        if frames.is_empty() {
            return [0.0, 0.0];
        }
        let idx = kind as usize;
        let cur = self.loop_cursors[idx] % frames.len();
        self.loop_cursors[idx] = (cur + 1) % frames.len();
        frames[cur]
    }

    /// Render interleaved stereo `f32` PCM frames into `out`.
    pub fn render_stereo(&mut self, out: &mut [[f32; 2]]) {
        if out.is_empty() {
            return;
        }
        let underwater = (-self.surface_distance_m / 0.35).clamp(0.0, 1.0);
        let overwater = 1.0 - underwater;

        let amb_gain = self.ambient_volume * (0.25 + 0.75 * self.ambient_velocity);
        let src_vol = self.source_volume;
        let master = self.config.master_gain.clamp(0.0, 2.0);

        for sample_out in out.iter_mut() {
            let mut l = 0.0_f32;
            let mut r = 0.0_f32;
            let mut src_stem_l = 0.0_f32;
            let mut src_stem_r = 0.0_f32;

            if overwater > 1e-4 {
                if self.ocean_mix > 1e-3 {
                    let oa = self.read_loop_sample(FluidFluxWavKind::OceanAmbientOver);
                    let os = self.read_loop_sample(FluidFluxWavKind::OceanSourceOver);
                    let ow = overwater * self.ocean_mix;
                    l += oa[0] * amb_gain * ow;
                    r += oa[1] * amb_gain * ow;
                    src_stem_l += os[0] * ow;
                    src_stem_r += os[1] * ow;
                }
                if self.river_mix > 1e-3 {
                    let ra = self.read_loop_sample(FluidFluxWavKind::RiverAmbient);
                    let rs = self.read_loop_sample(FluidFluxWavKind::RiverSource);
                    let rw = overwater * self.river_mix;
                    l += ra[0] * amb_gain * rw;
                    r += ra[1] * amb_gain * rw;
                    src_stem_l += rs[0] * rw;
                    src_stem_r += rs[1] * rw;
                }
                if self.waterfall_mix > 1e-3 {
                    let wa = self.read_loop_sample(FluidFluxWavKind::WaterfallAmbient);
                    let wn = self.read_loop_sample(FluidFluxWavKind::WaterfallNoise);
                    let ww = overwater * self.waterfall_mix;
                    l += wa[0] * amb_gain * ww;
                    r += wa[1] * amb_gain * ww;
                    src_stem_l += wn[0] * ww;
                    src_stem_r += wn[1] * ww;
                }
            }

            if underwater > 1e-4 {
                let ua = self.read_loop_sample(FluidFluxWavKind::WaterAmbientUnder);
                let us = self.read_loop_sample(FluidFluxWavKind::WaterSourceUnder);
                l += ua[0] * (0.4 + 0.6 * amb_gain) * underwater;
                r += ua[1] * (0.4 + 0.6 * amb_gain) * underwater;
                src_stem_l += us[0] * underwater;
                src_stem_r += us[1] * underwater;
            }

            let src_frame = self
                .source_player
                .process_spatial_frame(&self.listener, [src_stem_l, src_stem_r]);
            l += src_frame.left * src_vol;
            r += src_frame.right * src_vol;

            for v in &mut self.splash_voices {
                if !v.active {
                    continue;
                }
                let frames = &self.bank.clip(v.kind).frames;
                if v.cursor >= frames.len() {
                    v.active = false;
                    continue;
                }
                let f = frames[v.cursor];
                v.cursor += 1;
                let sf = v.player.process_spatial_frame(&self.listener, f);
                l += sf.left * v.gain;
                r += sf.right * v.gain;
            }

            sample_out[0] = (l * master).tanh();
            sample_out[1] = (r * master).tanh();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_12_extracted_wavs_if_present_and_renders_finite_stereo_pcm() {
        let mut mixer = FluidFluxSpatialAudio::with_default_bank();
        let disk_count = mixer.bank.disk_loaded_count();
        let audio_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/oracle-runs/ue59-fluidflux/exports/audio");
        if audio_dir.is_dir() {
            assert_eq!(disk_count, 12, "all 12 FluidFlux WAVs should load when exported");
        }

        // Feed a 10x10 fluid grid with a fast waterfall on the right (+X)
        let mut grid = Vec::with_capacity(100);
        for iy in 0..10 {
            for ix in 0..10 {
                let wx = (ix as f32 - 4.5) * 6.0;
                let wz = (iy as f32 - 4.5) * 6.0;
                let is_waterfall = ix >= 7 && iy == 5;
                grid.push(FluidAudioCellSample {
                    world_pos: Vec3::new(wx, 0.0, wz),
                    flow_speed_mps: if is_waterfall { 8.5 } else { 1.4 },
                    foam_density: if is_waterfall { 0.9 } else { 0.2 },
                    depth_m: 1.5,
                    waterfall_factor: if is_waterfall { 0.95 } else { 0.05 },
                });
            }
        }

        mixer.set_listener(AudioListener3D::default(), 1.2);
        for _ in 0..10 {
            mixer.update_from_grid(&grid);
        }
        assert!(mixer.source_player.position.x > 5.0);
        assert!(mixer.source_volume > 0.2);
        assert!(mixer.ambient_volume > 0.1);

        mixer.trigger_splash(Vec3::new(-3.0, 0.0, -2.0), 0.9);
        mixer.trigger_swim_stroke(Vec3::new(0.0, 0.0, -1.0), 0.6);

        let mut pcm = vec![[0.0_f32; 2]; 2048];
        mixer.render_stereo(&mut pcm);
        let max_abs = pcm.iter().flat_map(|f| f.iter()).fold(0.0_f32, |m, &x| {
            assert!(x.is_finite() && x.abs() <= 1.0);
            m.max(x.abs())
        });
        assert!(max_abs > 1e-4, "mixer must produce audible output");

        // Submerge underwater and ensure smooth transition with finite PCM
        mixer.set_listener(AudioListener3D::default(), -0.8);
        mixer.render_stereo(&mut pcm);
        assert!(pcm.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
    }
}
