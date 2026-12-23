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
use foreplay_core::causal_field::{
    FIELD_CHUNK_X, FIELD_CHUNK_Y, FIELD_CHUNK_Z, FieldCellCoord, FieldChunk3D, ResponseCard,
    ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
};

use crate::codecs::{DecodedAudioAsset, decode_audio_bytes};
use crate::modal_graph::AudioMaterialSurface;
use crate::physical_metasound::{ModalResonatorBank, SurfaceMaterialModalPreset};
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
            Self::WaterfallAmbient => {
                "Surface__Templates__Waterfall__Audio__SW_WaterfallAmbient.wav"
            }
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
            if let Ok(bytes) = std::fs::read(&path)
                && let Ok(decoded) = decode_audio_bytes(&bytes, Some("wav"))
            {
                loaded_from_disk[idx] = true;
                clips.push(decoded.resample(sr));
                continue;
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
    let mut seed: u64 =
        0x9E37_79B9_7F4A_7C15 ^ (kind as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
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

impl FluidAudioCellSample {
    /// Construct a [`FluidAudioCellSample`] directly from a [`WorldFieldCell32`] at `world_pos`.
    #[must_use]
    pub fn from_causal_cell(world_pos: Vec3, cell: &WorldFieldCell32) -> Self {
        let depth_m = cell.water_depth_m().max(0.0);
        let [fx, fz] = cell.flow_xz();
        let flow_speed_mps = if fx.is_finite() && fz.is_finite() {
            (fx * fx + fz * fz).sqrt()
        } else {
            0.0
        };
        let liq = cell.liquid_fraction().clamp(0.0, 1.0);
        let strain = cell.strain_or_damage().clamp(0.0, 100.0);
        let foam_density = (liq * 0.45 + flow_speed_mps * 0.11 + strain * 0.04).clamp(0.0, 1.0);
        let waterfall_factor =
            ((flow_speed_mps - 4.0).max(0.0) * 0.16 + strain * 0.04).clamp(0.0, 1.0);
        Self {
            world_pos,
            flow_speed_mps,
            foam_density,
            depth_m,
            waterfall_factor,
        }
    }
}

struct GridAccumulator {
    listener_pos: Vec3,
    velocity_scale: f32,
    close_radius: f32,
    best_score: f32,
    best_pos: Vec3,
    best_speed: f32,
    best_waterfall: f32,
    close_energy: f32,
    distant_energy: f32,
    wet_count: f32,
    sum_vel: f32,
    sum_wf: f32,
}

impl GridAccumulator {
    fn new(listener_pos: Vec3, velocity_scale: f32, close_radius: f32) -> Self {
        Self {
            listener_pos,
            velocity_scale,
            close_radius,
            best_score: -1.0,
            best_pos: listener_pos,
            best_speed: 0.0,
            best_waterfall: 0.0,
            close_energy: 0.0,
            distant_energy: 0.0,
            wet_count: 0.0,
            sum_vel: 0.0,
            sum_wf: 0.0,
        }
    }

    #[inline]
    fn push(&mut self, c: &FluidAudioCellSample) {
        if c.depth_m <= 0.005 || !c.flow_speed_mps.is_finite() {
            return;
        }
        self.wet_count += 1.0;
        let dist = (c.world_pos - self.listener_pos).length();
        let norm_vel = (c.flow_speed_mps * self.velocity_scale).clamp(0.0, 1.0);
        let energy = (norm_vel + c.foam_density.clamp(0.0, 1.0) * 0.65).clamp(0.0, 1.5);
        self.sum_vel += norm_vel;
        self.sum_wf += c.waterfall_factor.clamp(0.0, 1.0);

        if dist <= self.close_radius {
            self.close_energy += energy;
        } else {
            self.distant_energy += energy;
        }

        let score = energy / (1.0 + dist * 0.08);
        if score > self.best_score {
            self.best_score = score;
            self.best_pos = c.world_pos;
            self.best_speed = norm_vel;
            self.best_waterfall = c.waterfall_factor.clamp(0.0, 1.0);
        }
    }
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

/// Spatialized FluidFlux audio mixer driven by `10×10` grid readback, live [`WorldField`]
/// cells, [`ResponseCard`] splash excitation, and camera submersion.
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
    causal_splash_bank: ModalResonatorBank,
    causal_splash_player: AudioStreamPlayer3D,
    causal_splash_gain: f32,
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

        let mut causal_splash_player = AudioStreamPlayer3D::new();
        causal_splash_player.unit_size = 3.5;
        causal_splash_player.max_distance = 55.0;
        causal_splash_player.attenuation_model = AttenuationModel::InverseDistance;
        let sample_rate = bank.sample_rate as f32;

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
            causal_splash_bank: ModalResonatorBank::new(
                sample_rate,
                SurfaceMaterialModalPreset::CeramicTile,
            ),
            causal_splash_player,
            causal_splash_gain: 0.0,
        }
    }

    /// Auto-discover extracted FluidFlux WAVs on disk (with safe procedural fallback).
    #[must_use]
    pub fn with_default_bank() -> Self {
        Self::new(
            FluidFluxAudioBank::discover_default(SAMPLE_RATE),
            FluidAudioConfig::default(),
        )
    }

    /// Create a zero-WAV procedural [`FluidFluxSpatialAudio`] mixer (0 bytes of external `.wav`s).
    #[must_use]
    pub fn zero_wav(config: FluidAudioConfig) -> Self {
        Self::new(FluidFluxAudioBank::procedural_fallback(SAMPLE_RATE), config)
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

        let close_radius = (self.config.search_grid_width_m * 0.25).max(1.0);
        let mut acc = GridAccumulator::new(
            self.listener.position,
            self.config.velocity_scale,
            close_radius,
        );
        for c in cells {
            acc.push(c);
        }
        self.apply_grid_accumulator(&acc);
    }

    /// Sample live [`WorldField`] cells (`water_depth_m`, `flow_xz`, `liquid_fraction`,
    /// `strain_or_damage`) within `search_radius_m` of the listener with **zero heap allocations**.
    pub fn update_from_world_field(&mut self, field: &WorldField, search_radius_m: f32) {
        let radius = search_radius_m.max(2.0);
        let r_sq = radius * radius;
        let close_radius = (self.config.search_grid_width_m * 0.25).max(1.0);
        let mut acc = GridAccumulator::new(
            self.listener.position,
            self.config.velocity_scale,
            close_radius,
        );

        for (&chunk_coord, chunk) in &field.chunks {
            for (idx, cell) in chunk.cells.iter().enumerate() {
                if !chunk.is_populated(idx) || cell.water_depth_m() <= 0.005 {
                    continue;
                }
                let [lx, ly, lz] = FieldChunk3D::index_to_local(idx);
                let coord = FieldCellCoord {
                    x: chunk_coord.x * FIELD_CHUNK_X as i32 + lx as i32,
                    y: chunk_coord.y * FIELD_CHUNK_Y as i32 + ly as i32,
                    z: chunk_coord.z * FIELD_CHUNK_Z as i32 + lz as i32,
                };
                let world_pos = field.cell_center(coord);
                if world_pos.distance_squared(self.listener.position) <= r_sq {
                    let sample = FluidAudioCellSample::from_causal_cell(world_pos, cell);
                    acc.push(&sample);
                }
            }
        }

        if let Some(lcell) = field.get_cell(field.world_to_cell(self.listener.position))
            && lcell.water_depth_m() > 0.005
        {
            let cell_top_y = field
                .cell_center(field.world_to_cell(self.listener.position))
                .y
                + lcell.water_depth_m();
            self.surface_distance_m = self.listener.position.y - cell_top_y;
        }

        self.apply_grid_accumulator(&acc);
    }

    fn apply_grid_accumulator(&mut self, acc: &GridAccumulator) {
        if acc.wet_count <= 0.0 {
            self.source_volume *= 1.0 - self.config.source_volume_change;
            self.ambient_volume *= 0.75;
            return;
        }

        let cell_count =
            (self.config.search_grid_divisions * self.config.search_grid_divisions).max(1) as f32;

        // Index == 0 peak source slewing (BP_FluxDataAudioComponent::UpdateSource)
        let diff = (self.source_player.position - acc.best_pos).length();
        if diff > self.config.teleport_snap_distance_m {
            self.source_player.position = acc.best_pos;
        } else {
            let a = self.config.source_location_change.clamp(0.0, 1.0);
            self.source_player.position = self.source_player.position.lerp(acc.best_pos, a);
        }

        let target_vol = (acc.best_speed * acc.best_speed).clamp(0.0, 1.0);
        let va = self.config.source_volume_change.clamp(0.0, 1.0);
        self.source_volume += (target_vol - self.source_volume) * va;

        // Ambient distant & close density accumulation
        let close_samples = acc.close_energy / cell_count;
        let distant_samples = acc.distant_energy / cell_count;
        self.ambient_volume = (20.0 * close_samples + 5.0 * distant_samples).clamp(0.0, 1.0);
        let mean_vel = (acc.sum_vel / acc.wet_count).clamp(0.0, 1.0);
        self.ambient_velocity += (mean_vel - self.ambient_velocity) * 0.25;

        let mean_wf =
            ((acc.sum_wf / acc.wet_count) * 0.6 + acc.best_waterfall * 0.4).clamp(0.0, 1.0);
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

    /// Trigger a physically coupled splash excitation driven by a live [`WorldFieldCell32`]
    /// (`water_depth_m`, `flow_xz`, `liquid_fraction`, `temperature_c`) and [`ResponseCard`],
    /// combining spatialized splash audio with zero-WAV causal modal bubble/splash synthesis.
    pub fn trigger_causal_splash(
        &mut self,
        world_pos: Vec3,
        cell: &WorldFieldCell32,
        card: &ResponseCard,
        env: &ResponseEnv,
        impact_speed_mps: f32,
    ) {
        let eval = card.evaluate(cell, env);
        let depth_m = cell.water_depth_m().max(0.0);
        let [fx, fz] = cell.flow_xz();
        let flow_speed = if fx.is_finite() && fz.is_finite() {
            (fx * fx + fz * fz).sqrt()
        } else {
            0.0
        };
        let liq = cell.liquid_fraction().clamp(0.0, 1.0);
        if depth_m <= 0.002 && liq <= 0.08 {
            return;
        }

        let depth_factor = (depth_m / 0.35 + liq * 0.35).clamp(0.15, 1.4);
        let fluid_weight =
            (eval.constitutive_weights[3] + 0.65 * eval.constitutive_weights[2]).clamp(0.15, 1.2);
        let speed = impact_speed_mps.max(0.0);
        let intensity =
            ((speed * 0.22 + flow_speed * 0.08) * depth_factor * fluid_weight).clamp(0.08, 1.5);

        self.trigger_splash(world_pos, intensity);

        let base_hz = (AudioMaterialSurface::WaterSplash.base_frequency_hz()
            * (0.75 + 0.35 * eval.f0_scale)
            / (1.0 + 0.35 * depth_m.min(2.0)))
        .clamp(120.0, 1400.0);
        let specs = AudioMaterialSurface::WaterSplash.modal_modes();
        let strike_vel = (intensity / 1.5).clamp(0.1, 1.0);
        self.causal_splash_bank.trigger_causal_impact(
            base_hz,
            &specs,
            cell.compaction(),
            cell.temperature_c(),
            liq.max((depth_m * 1.5).clamp(0.0, 1.0)),
            eval.wetness,
            eval.q_damp,
            0.30,
            strike_vel,
        );
        self.causal_splash_player.position = world_pos;
        self.causal_splash_gain = intensity * 0.85;
    }

    /// Convenience wrapper over [`Self::trigger_causal_splash`] resolving the cell's
    /// [`ResponseCard`] from [`ResponsePalette`].
    pub fn trigger_causal_splash_from_palette(
        &mut self,
        world_pos: Vec3,
        cell: &WorldFieldCell32,
        palette: &ResponsePalette,
        env: &ResponseEnv,
        impact_speed_mps: f32,
    ) {
        let card = palette.get(cell.response_palette_id());
        self.trigger_causal_splash(world_pos, cell, card, env, impact_speed_mps);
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

            if !self.causal_splash_bank.is_silent(1e-6) {
                let m = self.causal_splash_bank.process_sample();
                let sf = self
                    .causal_splash_player
                    .process_spatial_frame(&self.listener, [m, m]);
                l += sf.left * self.causal_splash_gain;
                r += sf.right * self.causal_splash_gain;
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
            assert_eq!(
                disk_count, 12,
                "all 12 FluidFlux WAVs should load when exported"
            );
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

    #[test]
    fn causal_world_field_water_and_response_card_splash_zero_wav() {
        use foreplay_core::causal_field::ResponseCardId;

        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let mut field = WorldField::new(2.0);

        // Populate a flowing river channel to the right (+X) inside WorldField
        for ix in 2..=6 {
            for iz in -2..=2 {
                let mut cell = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 14.0);
                cell.set_water_depth_m(1.2);
                cell.set_flow_xz(6.5, 1.2);
                cell.set_strain_or_damage(4.0);
                field.set_cell(FieldCellCoord { x: ix, y: 0, z: iz }, cell);
            }
        }

        let mut mixer = FluidFluxSpatialAudio::zero_wav(FluidAudioConfig::default());
        mixer.set_listener(
            AudioListener3D {
                position: Vec3::new(0.0, 2.0, 0.0),
                ..AudioListener3D::default()
            },
            1.2,
        );

        for _ in 0..8 {
            mixer.update_from_world_field(&field, 40.0);
        }
        assert!(
            mixer.source_player.position.x > 4.0,
            "WorldField flow source should track +X river: {:?}",
            mixer.source_player.position
        );
        assert!(mixer.source_volume > 0.25);
        assert!(mixer.ambient_volume > 0.1);
        assert!(mixer.river_mix > 0.1);

        // Trigger ResponseCard-coupled splash on water and slush cells
        let water_cell = *field.get_cell(FieldCellCoord { x: 3, y: 0, z: 0 }).unwrap();
        mixer.trigger_causal_splash_from_palette(
            Vec3::new(4.0, 1.0, 0.0),
            &water_cell,
            &palette,
            &env,
            7.5,
        );

        let mut slush_cell = WorldFieldCell32::with_card(ResponseCardId::WetSlush, 1.5);
        slush_cell.set_water_depth_m(0.08);
        slush_cell.set_flow_xz(0.8, 0.2);
        mixer.trigger_causal_splash_from_palette(
            Vec3::new(-2.0, 0.5, -1.0),
            &slush_cell,
            &palette,
            &env,
            4.0,
        );

        let mut pcm = vec![[0.0_f32; 2]; 2048];
        mixer.render_stereo(&mut pcm);
        let max_abs = pcm.iter().flat_map(|f| f.iter()).fold(0.0_f32, |m, &x| {
            assert!(x.is_finite() && (-1.0..=1.0).contains(&x));
            m.max(x.abs())
        });
        assert!(
            max_abs > 1e-3,
            "zero-WAV causal FluidFlux mixer must render audible splash + river PCM: {max_abs}"
        );
    }
}
