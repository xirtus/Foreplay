// SPDX-License-Identifier: MPL-2.0
//! Private WAV mount built by scripts/ue_surface_audio.py. Mirrors PC_MainMenu_GDS-C
//! background music and the hover, click, grab and pickup SoundCue bindings.
//! Simulation clocks trigger effects, but the audio device clocks every sample.
use crate::hyper_widgets::settings::Options;
use bevy_math::Vec3;
use foreplay_audio::{
    CpalAudioDriver, DecodedAudioAsset, decode_audio_bytes,
    fernbank_soundscape::{
        DEFAULT_SAMPLE_RATE_HZ, FernbankSoundscapeEngine, SoundscapeEnvState, SoundscapeEvent,
    },
    modal_graph::AudioMaterialSurface,
};
use foreplay_physics::expedition::Mode;
use foreplay_player::hyper::session::{
    ALTERNATE, BACK, CONFIRM, CRAFT, Campaign, INTERACT, INVENTORY, QUESTS, VAULT,
};
use std::path::Path;

const NAMES: [&str; 18] = [
    "music", "hover", "click", "pickup", "grab", "chest", "step0", "step1", "step2", "step3",
    "step4", "step5", "land0", "land1", "land2", "jump0", "jump1", "jump2",
];
#[derive(Clone, Copy, Default)]
struct Voice {
    clip: usize,
    offset: f64,
    gain: f32,
    pitch: f64,
    born: u64,
}
#[derive(Clone, Copy)]
struct Motion {
    tick: u32,
    position: Vec3,
    mode: Mode,
    items: u64,
    buttons: u32,
}
#[path = "hyper_replica_audio.rs"]
mod replica;
#[path = "hyper_steps.rs"]
mod steps;
#[path = "hyper_voices.rs"]
mod voices;

fn read_clip(path: &Path, name: &str, max: u64) -> Result<DecodedAudioAsset, String> {
    let meta = path
        .symlink_metadata()
        .map_err(|e| format!("{name} mount: {e}"))?;
    if !meta.is_file() || meta.len() > max {
        return Err(format!("Invalid {name} mount"));
    }
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if bytes.len() as u64 != meta.len() {
        return Err(format!("Changed {name} WAV"));
    }

    // Accept the importer's canonical stereo or mono signed PCM16 only.
    let header = bytes
        .get(..44)
        .ok_or_else(|| format!("Missing {name} header"))?;
    if &header[..4] != b"RIFF"
        || &header[8..16] != b"WAVEfmt "
        || &header[16..22] != b"\x10\0\0\0\x01\0"
        || !matches!(&header[22..24], b"\x01\0" | b"\x02\0")
        || &header[34..40] != b"\x10\0data"
        || u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize != bytes.len() - 44
    {
        return Err(format!("Unsupported {name} WAV"));
    }
    let clip = decode_audio_bytes(&bytes, Some("wav")).map_err(|e| format!("{name} WAV: {e}"))?;
    if !(8000..=96000).contains(&clip.sample_rate)
        || clip.frames.is_empty()
        || clip.frames.len() * usize::from(header[22]) * 2 != bytes.len() - 44
    {
        return Err(format!("Invalid {name} duration"));
    }

    Ok(clip)
}
/// Two 200-frame chunks fit one 120 Hz simulation tick at the native
/// 48 kHz rate. No pre-rendered tail delays an event at a tick boundary.
const FERNBANK_AUDIO_CHUNK: usize = 200;

/// Live 48 kHz procedural soundscape bridge for Fernbank (`--fernbank`).
///
/// Wraps [`FernbankSoundscapeEngine`] so gameplay telemetry (shore distance, rain wetness,
/// player speed, underwater depth) and combat/movement triggers (`VoyagerShot`, `ParryClang`,
/// `Footstep`) synthesize zero-asset, zero-allocation stereo PCM blocks into [`Sound::mix`].
#[allow(dead_code)]
pub(crate) struct FernbankAudioBridge {
    engine: FernbankSoundscapeEngine,
    scratch_l: [f32; FERNBANK_AUDIO_CHUNK],
    scratch_r: [f32; FERNBANK_AUDIO_CHUNK],
    cursor: usize,
    valid: usize,
    prev_frame: [f32; 2],
    curr_frame: [f32; 2],
    resample_frac: f64,
    resample_primed: bool,
    gain: f32,
}

#[allow(dead_code)]
impl FernbankAudioBridge {
    /// Construct a 48 kHz Fernbank soundscape bridge with inline zero-alloc scratch buffers.
    pub(crate) fn new() -> Self {
        Self::with_sample_rate(DEFAULT_SAMPLE_RATE_HZ)
    }

    /// Construct a Fernbank soundscape bridge at a custom sample rate.
    pub(crate) fn with_sample_rate(sample_rate_hz: f32) -> Self {
        Self {
            engine: FernbankSoundscapeEngine::with_sample_rate(sample_rate_hz),
            scratch_l: [0.0; FERNBANK_AUDIO_CHUNK],
            scratch_r: [0.0; FERNBANK_AUDIO_CHUNK],
            cursor: 0,
            valid: 0,
            prev_frame: [0.0; 2],
            curr_frame: [0.0; 2],
            resample_frac: 0.0,
            resample_primed: false,
            gain: 0.72,
        }
    }

    /// Output sample rate in Hz.
    pub(crate) fn sample_rate(&self) -> f32 {
        self.engine.sample_rate()
    }

    /// Read the active environmental state.
    pub(crate) fn env(&self) -> SoundscapeEnvState {
        self.engine.env()
    }

    /// Set the continuous environmental state directly.
    pub(crate) fn set_env(&mut self, env: SoundscapeEnvState) {
        self.engine.set_env(env);
    }

    /// Snap internal parameter smoothers immediately (useful on teleports or deterministic tests).
    pub(crate) fn snap_env_smoothers(&mut self) {
        self.engine.snap_env_smoothers();
    }

    /// Map core Fernbank environmental telemetry into [`SoundscapeEnvState`].
    pub(crate) fn update_telemetry(
        &mut self,
        distance_to_shore_m: f32,
        rain_wetness: f32,
        player_speed_mps: f32,
        underwater_depth_m: f32,
        wingsuit_active: bool,
    ) {
        let rain = if rain_wetness.is_finite() {
            rain_wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let speed = if player_speed_mps.is_finite() {
            player_speed_mps.max(0.0)
        } else {
            0.0
        };
        let env = SoundscapeEnvState {
            distance_to_shore_m,
            wave_energy: 0.45 + 0.75 * rain,
            rain_intensity: rain,
            wind_speed_mps: 3.0 + 16.0 * rain,
            player_airspeed_mps: speed,
            wingsuit_active,
            underwater_depth_m,
        };
        self.engine.set_env(env);
    }

    /// Update soundscape environmental beds from live [`Campaign`] player & water state.
    pub(crate) fn update_from_campaign(&mut self, game: &Campaign, wetness: f32) {
        let pos = game.player.position;
        let speed = game.player.velocity.length();
        let (shore_dist, underwater_depth) = if let Some(surface_y) = game.water_surface_at(pos) {
            let depth = (surface_y - (pos.y + 1.45)).max(0.0);
            let elev_above = (pos.y - surface_y).max(0.0);
            (elev_above * 2.5, depth)
        } else {
            (28.0, 0.0)
        };
        self.update_telemetry(
            shore_dist,
            wetness,
            speed,
            underwater_depth,
            game.player.jetpack_active(),
        );
    }

    /// Map high-level live Fernbank soundscape controls into [`SoundscapeEnvState`].
    pub(crate) fn update_soundscape_controls(
        &mut self,
        surf_proximity: f32,
        rain_intensity: f32,
        wind_speed_mps: f32,
        underwater: bool,
        wingsuit_active: bool,
    ) {
        let prox = if surf_proximity.is_finite() {
            surf_proximity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rain = if rain_intensity.is_finite() {
            rain_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wind = if wind_speed_mps.is_finite() {
            wind_speed_mps.clamp(0.0, 60.0)
        } else {
            0.0
        };
        let distance_to_shore_m = if prox <= 1e-4 {
            500.0
        } else {
            (1.0 - prox) * 90.0
        };
        let wave_energy = if prox <= 1e-4 {
            0.0
        } else {
            (0.45 + 0.75 * rain) * (0.25 + 0.75 * prox)
        };
        let env = SoundscapeEnvState {
            distance_to_shore_m,
            wave_energy,
            rain_intensity: rain,
            wind_speed_mps: wind,
            player_airspeed_mps: if wingsuit_active { wind.max(42.0) } else { 0.0 },
            wingsuit_active,
            underwater_depth_m: if underwater { 3.5 } else { 0.0 },
        };
        self.engine.set_env(env);
    }

    /// Trigger any discrete [`SoundscapeEvent`].
    pub(crate) fn trigger(&mut self, event: SoundscapeEvent) {
        self.engine.trigger(event);
    }

    /// Trigger a Voyager Carbine discharge (supersonic crack + muzzle thump + bolt click).
    pub(crate) fn trigger_voyager_shot(&mut self, suppressed: bool) {
        self.engine
            .trigger(SoundscapeEvent::VoyagerShot { suppressed });
    }

    /// Trigger an archetype-tuned weapon shot (`0` = carbine, `1` = suppressed, `2` = heavy, `3+` = pulse).
    pub(crate) fn trigger_weapon_shot(&mut self, archetype: u8) {
        self.engine
            .trigger(SoundscapeEvent::WeaponShot { archetype });
    }

    /// Trigger a resonant steel parry clang (with harmonic stereo shimmer when `perfect`).
    pub(crate) fn trigger_parry_clang(&mut self, perfect: bool) {
        self.engine.trigger(SoundscapeEvent::ParryClang { perfect });
    }

    /// Trigger a melee blade slash whoosh + steel edge harmonic for the given combo step.
    pub(crate) fn trigger_blade_slash(&mut self, combo_step: u8) {
        self.engine
            .trigger(SoundscapeEvent::BladeSlash { combo_step });
    }

    /// Trigger a physically grounded modal footstep.
    pub(crate) fn trigger_footstep(&mut self, surface: AudioMaterialSurface, speed_mps: f32) {
        self.engine
            .trigger(SoundscapeEvent::Footstep { surface, speed_mps });
    }

    /// Trigger a crystalline coastal loot pickup chime.
    pub(crate) fn trigger_loot_chime(&mut self) {
        self.engine.trigger(SoundscapeEvent::LootChime);
    }

    /// Synthesize a real-time 48 kHz stereo PCM block in-place (zero steady-state allocations).
    pub(crate) fn render_stereo_block(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.engine.render_stereo(out_left, out_right);
    }

    /// Pull the next stereo frame `[left, right]` from the inline chunk buffer (zero allocations).
    pub(crate) fn next_frame(&mut self) -> [f32; 2] {
        if self.cursor >= self.valid {
            self.engine
                .render_stereo(&mut self.scratch_l, &mut self.scratch_r);
            self.cursor = 0;
            self.valid = self.scratch_l.len();
        }
        let idx = self.cursor;
        self.cursor += 1;
        [
            self.scratch_l[idx] * self.gain,
            self.scratch_r[idx] * self.gain,
        ]
    }

    /// Pull the next stereo frame resampled to `output_rate` Hz with zero allocations.
    pub(crate) fn next_frame_at_rate(&mut self, output_rate: u32) -> [f32; 2] {
        let engine_rate = self.engine.sample_rate().round() as u32;
        if output_rate == 0 || output_rate == engine_rate {
            return self.next_frame();
        }
        if !self.resample_primed {
            self.prev_frame = self.next_frame();
            self.curr_frame = self.next_frame();
            self.resample_frac = 0.0;
            self.resample_primed = true;
        }
        let t = self.resample_frac as f32;
        let out = [
            self.prev_frame[0] + (self.curr_frame[0] - self.prev_frame[0]) * t,
            self.prev_frame[1] + (self.curr_frame[1] - self.prev_frame[1]) * t,
        ];
        self.resample_frac += f64::from(self.engine.sample_rate()) / f64::from(output_rate);
        while self.resample_frac >= 1.0 {
            self.resample_frac -= 1.0;
            self.prev_frame = self.curr_frame;
            self.curr_frame = self.next_frame();
        }
        out
    }

    /// Reset buffered scratch and DSP state in-place with zero allocations.
    pub(crate) fn reset(&mut self) {
        self.engine.reset();
        self.scratch_l.fill(0.0);
        self.scratch_r.fill(0.0);
        self.cursor = 0;
        self.valid = 0;
        self.prev_frame = [0.0; 2];
        self.curr_frame = [0.0; 2];
        self.resample_frac = 0.0;
        self.resample_primed = false;
    }
}

pub(crate) struct Sound {
    extras: Option<voices::SceneSound>,
    fernbank: Option<FernbankAudioBridge>,
    steps: steps::Steps,
    replica: [replica::Bell; 2],
    clips: Vec<DecodedAudioAsset>,
    voices: [Voice; 12],
    sequence: u64,
    last: Option<Motion>,
    walk: f32,
    variations: [usize; 3],
    music: f64,
    levels: [f32; 3],
}

impl Sound {
    pub(crate) fn load(archive: &Path) -> Result<Self, String> {
        let mut clips = Vec::with_capacity(NAMES.len());
        for (i, name) in NAMES.iter().enumerate() {
            let path = archive.join("scene/audio").join(format!("{name}.wav"));
            let clip = read_clip(&path, name, if i == 0 { 20 << 20 } else { 2 << 20 })?;
            clips.push(clip);
        }
        let mut sound = Self::new(clips);
        sound.extras = Some(voices::SceneSound::load(archive)?);
        sound.steps = steps::Steps::load(archive)?;
        Ok(sound)
    }

    fn new(clips: Vec<DecodedAudioAsset>) -> Self {
        Self {
            clips,
            extras: None,
            fernbank: None,
            steps: steps::Steps::default(),
            replica: Default::default(),
            voices: [Voice::default(); 12],
            sequence: 0,
            last: None,
            walk: 0.,
            variations: [0; 3],
            music: 0.,
            levels: [0.; 3],
        }
    }
    fn play(&mut self, clip: usize, gain: f32, pitch: f64) {
        self.sequence += 1;
        let v = self.voices.iter_mut().min_by_key(|v| v.born).unwrap();
        *v = Voice {
            clip,
            offset: 0.,
            gain,
            pitch,
            born: self.sequence,
        };
    }
    fn vary(&mut self, group: usize) {
        let (base, count, gain) = [(6, 6, 0.5), (12, 3, 0.55), (15, 3, 0.42)][group];
        if self.surface_step(group, gain) {
            return;
        }
        let i = self.variations[group];
        self.variations[group] = (i + 1) % count;
        self.play(base + i, gain, 1.);
    }
    /// Synthesized for Wayfarer alone. A single stereo chord, transposed by
    /// the existing rate converter, keeps the source sound bank unchanged.
    pub(crate) fn add_chime(&mut self) {
        if self.clips.len() != NAMES.len() {
            return;
        }
        let sample_rate = 24000;
        let frames = (0..sample_rate)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                let ring = |base: f32, start: f32| {
                    let x = (t - start).max(0.);
                    let phi = std::f32::consts::TAU * base * x;
                    (1. - (-145. * x).exp())
                        * (-5.2 * x).exp()
                        * (phi.sin() + 0.23 * (phi * 2.016).sin() + 0.07 * (phi * 4.17).sin())
                };
                let a = ring(587.33, 0.);
                let b = ring(880., 0.073);
                let c = ring(1174.66, 0.164);
                let fade = (1. - t).min(0.04) * 6.;
                [
                    (a + 0.64 * b + 0.34 * c) * fade,
                    (0.79 * a + 0.75 * b + 0.47 * c) * fade,
                ]
            })
            .collect();
        self.clips.push(DecodedAudioAsset {
            sample_rate,
            channels: 2,
            duration_seconds: 1.,
            frames,
        });
    }
    pub(crate) fn hover(&mut self) {
        self.play(1, 0.26, 1.)
    }
    pub(crate) fn click(&mut self) {
        self.play(2, 1.25, 1.)
    }
    /// Enable the zero-asset 48 kHz Fernbank procedural soundscape mixer (`--fernbank` only).
    /// Idempotent; strictly opt-in so `--hyper` stays 100% unchanged and silent.
    #[allow(dead_code)]
    pub(crate) fn enable_fernbank_soundscape(&mut self) {
        if self.fernbank.is_none() {
            self.fernbank = Some(FernbankAudioBridge::new());
        }
    }
    /// Update continuous Fernbank procedural soundscape beds (no-op unless enabled).
    #[allow(dead_code)]
    pub(crate) fn update_fernbank_soundscape(
        &mut self,
        surf_proximity: f32,
        rain_intensity: f32,
        wind_speed_mps: f32,
        underwater: bool,
        wingsuit_active: bool,
    ) {
        if let Some(fb) = self.fernbank.as_mut() {
            fb.update_soundscape_controls(
                surf_proximity,
                rain_intensity,
                wind_speed_mps,
                underwater,
                wingsuit_active,
            );
        }
    }
    /// Trigger an archetype-tuned Fernbank weapon shot (no-op unless enabled).
    #[allow(dead_code)]
    pub(crate) fn trigger_fernbank_shot(&mut self, archetype: u8) {
        if let Some(fb) = self.fernbank.as_mut() {
            fb.trigger_weapon_shot(archetype);
        }
    }
    /// Trigger a Fernbank steel parry clang (no-op unless enabled).
    #[allow(dead_code)]
    pub(crate) fn trigger_fernbank_parry(&mut self, perfect: bool) {
        if let Some(fb) = self.fernbank.as_mut() {
            fb.trigger_parry_clang(perfect);
        }
    }
    /// Trigger a Fernbank melee blade slash for `combo_step` (no-op unless enabled).
    #[allow(dead_code)]
    pub(crate) fn trigger_fernbank_slash(&mut self, combo_step: u8) {
        if let Some(fb) = self.fernbank.as_mut() {
            fb.trigger_blade_slash(combo_step);
        }
    }
    /// A single contact owns the material, speed and optional water transient.
    pub(crate) fn trigger_fernbank_footstep(
        &mut self,
        site: crate::fernbank_micro_realism::SoleSite,
        speed_mps: f32,
        rain: f32,
        splash: Option<f32>,
    ) {
        use crate::fernbank_micro_realism::SurfaceMaterial;
        if let Some(fb) = self.fernbank.as_mut() {
            let surface = match site.surface {
                SurfaceMaterial::Grass => AudioMaterialSurface::Foliage,
                SurfaceMaterial::WoodDock => AudioMaterialSurface::Wood,
                _ if site.wet_sound(rain) => AudioMaterialSurface::WetAsphalt,
                _ => AudioMaterialSurface::Stone,
            };
            fb.trigger_footstep(surface, speed_mps);
            if let Some(intensity) = splash {
                fb.trigger(SoundscapeEvent::WaterSplash { intensity });
            }
        }
    }
    /// Trigger a Fernbank coastal loot pickup chime (no-op unless enabled).
    #[allow(dead_code)]
    pub(crate) fn trigger_fernbank_loot(&mut self) {
        if let Some(fb) = self.fernbank.as_mut() {
            fb.trigger_loot_chime();
        }
    }
    /// Borrow the active Fernbank soundscape bridge for telemetry or combat triggers.
    #[allow(dead_code)]
    pub(crate) fn fernbank_soundscape_mut(&mut self) -> Option<&mut FernbankAudioBridge> {
        self.fernbank.as_mut()
    }
    pub(crate) fn reset(&mut self) {
        self.voices.fill(Voice::default());
        self.steps.reset();
        self.replica = Default::default();
        self.last = None;
        self.walk = 0.;
        if let Some(scene) = self.extras.as_mut() {
            scene.reset();
        }
        if let Some(fb) = self.fernbank.as_mut() {
            fb.reset();
        }
    }
    pub(crate) fn step(
        &mut self,
        game: &Campaign,
        sky: &crate::hyper_draw::climate::Atmosphere,
    ) -> Result<(), String> {
        self.replicas(game);
        if self.clips.len() > NAMES.len()
            && game.last_command.slot == 18
            && self.last.is_none_or(|last| last.tick != game.tick)
            && let Some(v) = game.focus_view()
            && v.practice
            && v.locked
            && v.flash == 48
        {
            self.play(
                NAMES.len(),
                0.57,
                [1., 1.26, 1.5, 2.][(v.chain.saturating_sub(1) % 4) as usize],
            );
        }
        let state = Motion {
            tick: game.tick,
            position: game.player.position,
            mode: game.player.mode,
            items: game
                .play
                .hero()
                .bag
                .slots
                .iter()
                .map(|s| u64::from(s.quantity))
                .sum(),
            buttons: game.last_command.buttons,
        };
        let chest = game.play.in_storage();
        if let Some(scene) = self.extras.as_mut() {
            scene.step(game, self.last, sky)?;
        }
        if let Some(fb) = self.fernbank.as_mut() {
            let wetness = sky.sample(game.tick as f64 / 120.).wet;
            fb.update_from_campaign(game, wetness);
            let prev_buttons = self.last.map_or(0, |m| m.buttons);
            let pressed = state.buttons & !prev_buttons;
            if pressed & ALTERNATE != 0 {
                fb.trigger_voyager_shot(false);
            }
            if pressed & VAULT != 0 {
                fb.trigger_parry_clang(true);
            }
        }
        if self.clips.len() > NAMES.len()
            && let Some(info) = game.play.wayfarer()
            && let Some(i) = info.last
            && info.spells[i].cooldown == info.spells[i].recharge
            && game.last_command.slot as usize == 13 + i
        {
            self.play(NAMES.len(), 0.73, [1., 0.749_154, 1.122_462, 1.498_307][i]);
        }
        let feet = if state.mode == Mode::Airborne {
            self.last.map_or(state.position, |m| m.position)
        } else {
            state.position
        };
        self.steps.footing = game.play.footing(feet);
        self.update(state, chest);
        Ok(())
    }
    fn update(&mut self, state: Motion, chest: bool) {
        let Some(old) = self.last.replace(state) else {
            return;
        };
        if old.tick == state.tick {
            return;
        }
        let delta = state.position - old.position;
        if old.tick.checked_add(1) != Some(state.tick) || delta.length_squared() > 1. {
            self.walk = 0.;
            return;
        }
        if state.items > old.items {
            self.play(3, 1.25, 0.9)
        } else if state.buttons & !old.buttons & INTERACT != 0 {
            if chest {
                self.play(5, 0.75, 1.)
            } else {
                self.play(4, 1.5, 1.)
            }
        } else if state.buttons & !old.buttons & (CONFIRM | INVENTORY | QUESTS | CRAFT | BACK) != 0
        {
            self.click()
        }
        match (old.mode, state.mode) {
            // Fernbank already emits one sound from the fixed-tick sole strike.
            (Mode::Grounded, Mode::Grounded) if self.fernbank.is_none() => {
                self.walk += delta.x.hypot(delta.z);
                if self.walk >= 0.88 {
                    self.walk -= 0.88;
                    self.vary(0);
                }
            }
            (Mode::Grounded, Mode::Airborne) if delta.y > 0. => self.vary(2),
            (Mode::Airborne, Mode::Grounded | Mode::Recovering) => {
                self.walk = 0.;
                self.vary(1);
            }
            _ => self.walk = 0.,
        }
    }
    pub(crate) fn push(&mut self, driver: &CpalAudioDriver, menu_music: bool, options: &Options) {
        let rate = driver.sample_rate();
        if rate == 0 {
            return;
        }
        let ring = driver.ring_buffer();
        let limit = ring.capacity().min(rate.div_ceil(16) as usize);
        if driver.is_virtual() {
            for _ in 0..ring.available_read().min(rate.div_ceil(60) as usize) {
                let _ = ring.pop();
            }
        }
        let target = [
            if menu_music {
                options.music * options.master
            } else {
                0.
            },
            options.effects * options.master,
            options.speech * options.master,
        ];
        for _ in ring.available_read()..limit {
            let sample = self.mix(rate, target);
            if !ring.push(sample) {
                break;
            }
        }
    }
    pub(crate) fn mix(&mut self, rate: u32, target: [f32; 3]) -> [f32; 2] {
        if rate == 0 {
            return [0.; 2];
        }
        for (level, dest) in self.levels.iter_mut().zip(target) {
            let step = 180. / rate as f32;
            *level += (dest - *level).clamp(-step, step);
        }
        let mut output = [0.; 2];
        if self.levels[0] > 0.
            && let Some(song) = self.clips.first()
            && !song.frames.is_empty()
        {
            let mut pos = self.music;
            output = sample(song, &mut pos, rate, 1., self.levels[0]);
            self.music = if pos >= song.frames.len() as f64 {
                pos % song.frames.len() as f64
            } else {
                pos
            };
        }
        for v in &mut self.voices {
            if v.born == 0 {
                continue;
            }
            let clip = if v.clip >= steps::BASE {
                self.steps.clips.get(v.clip - steps::BASE)
            } else {
                self.clips.get(v.clip)
            };
            let Some(clip) = clip.filter(|c| !c.frames.is_empty()) else {
                v.born = 0;
                continue;
            };
            let effect = sample(clip, &mut v.offset, rate, v.pitch, v.gain * self.levels[1]);
            for i in 0..2 {
                output[i] += effect[i];
            }
            if v.offset >= clip.frames.len() as f64 {
                v.born = 0;
            }
        }
        if let Some(scene) = self.extras.as_mut() {
            let extra = scene.mix(rate, self.levels[1], self.levels[2]);
            for i in 0..2 {
                output[i] += extra[i];
            }
        }
        for bell in &mut self.replica {
            let [l, r] = bell.mix(rate);
            output[0] += l * self.levels[1];
            output[1] += r * self.levels[1];
        }
        if let Some(fb) = self.fernbank.as_mut() {
            let [fl, fr] = fb.next_frame_at_rate(rate);
            output[0] += fl * self.levels[1];
            output[1] += fr * self.levels[1];
        }
        output.map(|x| if x.is_finite() { x.clamp(-1., 1.) } else { 0. })
    }
}
fn sample(clip: &DecodedAudioAsset, pos: &mut f64, rate: u32, pitch: f64, gain: f32) -> [f32; 2] {
    let i = *pos as usize;
    let a = clip.frames[i];
    let b = clip.frames.get(i + 1).copied().unwrap_or_default();
    let t = (*pos - i as f64) as f32;
    *pos += f64::from(clip.sample_rate) * pitch / f64::from(rate);
    std::array::from_fn(|ch| gain * (a[ch] + (b[ch] - a[ch]) * t))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn test_site(wet: bool) -> crate::fernbank_micro_realism::SoleSite {
        use crate::fernbank_micro_realism::{SoleSite, SurfaceMaterial};
        SoleSite {
            position: [0.; 3],
            surface: if wet {
                SurfaceMaterial::WetSand
            } else {
                SurfaceMaterial::DrySand
            },
            depth: 0.,
        }
    }

    #[test]
    fn native_fernbank_ticks_leave_no_pre_rendered_footstep_tail() {
        let mut bridge = FernbankAudioBridge::new();
        bridge.set_env(SoundscapeEnvState::silent());
        bridge.snap_env_smoothers();
        let mut peak = 0.0_f32;
        for tick in 0..12 {
            if tick == 1 {
                bridge.trigger_footstep(AudioMaterialSurface::Foliage, 2.1);
            }
            for _ in 0..400 {
                for sample in bridge.next_frame_at_rate(48_000) {
                    assert!(sample.is_finite());
                    peak = peak.max(sample.abs());
                }
            }
            assert_eq!(bridge.cursor, bridge.valid);
            if tick == 0 {
                assert!(peak < 0.0001);
            } else {
                assert!(peak > 0.0001);
            }
        }
    }

    #[test]
    fn fernbank_has_no_independent_distance_steps() {
        let mut sound = Sound::new(vec![]);
        sound.enable_fernbank_soundscape();
        for tick in 0..120 {
            sound.update(
                Motion {
                    tick,
                    position: Vec3::X * tick as f32 * 0.05,
                    mode: Mode::Grounded,
                    items: 0,
                    buttons: 0,
                },
                false,
            );
            assert_eq!(sound.walk, 0.);
        }
    }

    #[test]
    fn contact_state_and_device_clock() {
        let mut mix = Sound::new(
            (0..18)
                .map(|_| DecodedAudioAsset {
                    sample_rate: 24000,
                    channels: 2,
                    duration_seconds: 0.01,
                    frames: vec![[0.4, -0.4]; 240],
                })
                .collect(),
        );
        let mut s = Motion {
            tick: 0,
            position: Vec3::ZERO,
            mode: Mode::Grounded,
            items: 0,
            buttons: 0,
        };
        mix.update(s, false);
        for tick in 1..=20 {
            s.tick = tick;
            s.position.x += 0.05;
            mix.update(s, false);
            mix.update(s, false);
        }
        assert_eq!(mix.sequence, 1);
        s.mode = Mode::Airborne;
        s.tick += 1;
        s.position.y += 0.1;
        mix.update(s, false);
        s.mode = Mode::Grounded;
        s.tick += 1;
        s.position.y = 0.;
        mix.update(s, false);
        s.tick += 1;
        s.items = 2;
        mix.update(s, false);
        s.tick += 1;
        s.buttons = INTERACT;
        mix.update(s, true);
        assert_eq!(
            mix.voices[..5].iter().map(|v| v.clip).collect::<Vec<_>>(),
            [6, 15, 12, 3, 5]
        );
        s.tick += 1;
        s.position.x += 8.;
        mix.update(s, false);
        assert_eq!(mix.sequence, 5);
        for _ in 0..50 {
            mix.click()
        }
        for _ in 0..480 {
            let p = mix.mix(48000, [1.; 3]);
            assert!(p[0].abs() <= 1. && p[0] == -p[1]);
        }
        assert_eq!(mix.music, 0.);
        assert!(mix.voices.iter().all(|v| v.born == 0));
        for _ in 0..400 {
            mix.mix(48000, [0.; 3]);
        }
        assert_eq!(mix.mix(48000, [0.; 3]), [0.; 2]);
    }

    #[test]
    #[ignore = "requires Hyper mount and Wayfarer"]
    fn mounted_wayfarer_focus_chime() -> Result<(), String> {
        use foreplay_player::{hyper::Project, hyper_play::navigation::chime_tour};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let project = Project::mount(&dir)?;
        let open = || -> Result<Campaign, String> {
            let mut game = Campaign::open(&dir, &project, project.showcase, Some("5650"))?;
            game.enable_wayfarer(&project)?;
            Ok(game)
        };
        let mut game = open()?;
        let tape = chime_tour(&mut open()?, |_, _| {})?;
        let sky = crate::hyper_draw::climate::Atmosphere::open(&dir)?;
        let mut sound = Sound::load(&dir)?;
        sound.add_chime();
        let mut heard = Vec::new();
        let mut peak = 0f32;
        for cmd in tape {
            game.step(cmd)?;
            let before = sound.sequence;
            sound.step(&game, &sky)?;
            if cmd.slot == 18 {
                let first = sound.sequence;
                sound.step(&game, &sky)?;
                assert_eq!(sound.sequence, first);
                for voice in &sound.voices {
                    if voice.clip == NAMES.len() && voice.born > before {
                        heard.push(game.tick);
                    }
                }
            }
            for _ in 0..400 {
                let [l, r] = sound.mix(48_000, [0., 1., 0.]);
                assert!(l.is_finite() && r.is_finite());
                peak = peak.max(l.abs()).max(r.abs());
            }
        }
        assert_eq!(heard, [240, 480]);
        assert!((0.001..=1.).contains(&peak));
        eprintln!(
            "{} simulated frames, chimes at {heard:?}, peak {peak}",
            game.tick * 400
        );
        Ok(())
    }

    #[test]
    fn wayfarer_chord_is_optional_bounded_and_stereo() {
        let sample = DecodedAudioAsset {
            sample_rate: 48000,
            channels: 2,
            duration_seconds: 0.,
            frames: vec![],
        };
        let mut sound = Sound::new(vec![sample; NAMES.len()]);
        sound.add_chime();
        sound.add_chime();
        assert_eq!(sound.clips.len(), NAMES.len() + 1);
        let notes = &sound.clips[NAMES.len()].frames;
        assert_eq!(notes.len(), 24000);
        assert_eq!(notes[0], [0.; 2]);
        assert!(notes.iter().flatten().all(|x| x.abs() < 0.5));
        assert!(notes.iter().any(|[l, r]| (l - r).abs() > 0.01));
        assert!(notes[23999].iter().all(|x| x.abs() < 1e-4));
    }

    #[test]
    #[ignore = "needs local Hyper WAV mount"]
    fn mounted_sound() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-gamedev-suite");
        let mut sound = Sound::load(&root).unwrap();
        assert_eq!(
            sound.clips.iter().map(|c| c.frames.len()).sum::<usize>(),
            4_063_995
        );
        let driver = CpalAudioDriver::new_virtual(48000);
        let mut peak = 0f32;
        for _ in 0..80 {
            sound.push(&driver, true, &Options::default());
            for p in driver.pump_virtual(3000) {
                peak = peak.max(p[0].abs());
            }
        }
        assert!(peak > 0.001);
        sound.vary(0);
        sound.push(&driver, false, &Options::default());
        let step = driver
            .pump_virtual(3000)
            .into_iter()
            .skip(300)
            .map(|x| x[0].abs())
            .fold(0f32, f32::max);
        eprintln!("menu peak {peak}, step peak {step}");
        assert!(step > 0.001);
    }

    #[test]
    fn fernbank_audio_bridge_synthesizes_bounded_coastal_surf_and_combat_triggers() {
        let mut bridge = FernbankAudioBridge::new();
        assert_eq!(bridge.sample_rate(), 48_000.0);

        // 1. Coastal surf synthesis near shore with light rain and breeze.
        bridge.update_telemetry(4.0, 0.35, 6.0, 0.0, false);
        bridge.snap_env_smoothers();
        let mut surf_l = vec![0.0_f32; 2048];
        let mut surf_r = vec![0.0_f32; 2048];
        bridge.render_stereo_block(&mut surf_l, &mut surf_r);

        let mut surf_peak = 0.0_f32;
        for (&l, &r) in surf_l.iter().zip(surf_r.iter()) {
            assert!(l.is_finite() && r.is_finite(), "PCM must be zero-NaN");
            assert!(
                (-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r),
                "PCM must remain bounded within [-1, 1]"
            );
            surf_peak = surf_peak.max(l.abs()).max(r.abs());
        }
        assert!(
            surf_peak > 0.01,
            "coastal surf + rain bed should synthesize non-zero stereo PCM, got peak={surf_peak}"
        );

        // 2. Isolate combat/movement one-shots (VoyagerShot, ParryClang, Footstep) on a dry bed.
        bridge.set_env(SoundscapeEnvState::silent());
        bridge.snap_env_smoothers();
        bridge.trigger_voyager_shot(false);
        let mut shot_l = vec![0.0_f32; 2048];
        let mut shot_r = vec![0.0_f32; 2048];
        bridge.render_stereo_block(&mut shot_l, &mut shot_r);
        let shot_peak = shot_l
            .iter()
            .chain(shot_r.iter())
            .inspect(|&&s| assert!(s.is_finite() && (-1.0..=1.0).contains(&s)))
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        assert!(
            shot_peak > 0.15,
            "VoyagerShot should synthesize a punchy transient peak, got {shot_peak}"
        );

        bridge.trigger_parry_clang(true);
        bridge.trigger_footstep(AudioMaterialSurface::Stone, 5.5);
        let mut mix_l = vec![0.0_f32; 1024];
        let mut mix_r = vec![0.0_f32; 1024];
        bridge.render_stereo_block(&mut mix_l, &mut mix_r);
        let clang_peak = mix_l
            .iter()
            .chain(mix_r.iter())
            .inspect(|&&s| assert!(s.is_finite() && (-1.0..=1.0).contains(&s)))
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        assert!(
            clang_peak > 0.05,
            "ParryClang + Footstep should synthesize bounded non-zero PCM, got {clang_peak}"
        );

        // 3. Verify live Sound::mix integration when Fernbank soundscape is enabled.
        let silent_clip = DecodedAudioAsset {
            sample_rate: 48_000,
            channels: 2,
            duration_seconds: 0.01,
            frames: vec![[0.0, 0.0]; 480],
        };
        let mut sound = Sound::new(vec![silent_clip; NAMES.len()]);
        sound.enable_fernbank_soundscape();
        if let Some(fb) = sound.fernbank_soundscape_mut() {
            fb.update_telemetry(3.0, 0.5, 10.0, 0.0, false);
            fb.snap_env_smoothers();
            fb.trigger_voyager_shot(false);
        }
        let mut live_peak = 0.0_f32;
        for _ in 0..1024 {
            let [l, r] = sound.mix(48_000, [0.0, 1.0, 0.0]);
            assert!(l.is_finite() && r.is_finite());
            assert!((-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r));
            live_peak = live_peak.max(l.abs()).max(r.abs());
        }
        assert!(
            live_peak > 0.05,
            "Sound::mix with Fernbank soundscape should output non-zero PCM, got {live_peak}"
        );
    }

    #[test]
    fn hyper_default_keeps_fernbank_soundscape_disabled_and_silent() {
        fn assert_send<T: Send>() {}
        assert_send::<Sound>();
        assert_send::<FernbankAudioBridge>();

        let mut sound = Sound::new(vec![]);
        assert!(
            sound.fernbank_soundscape_mut().is_none(),
            "--hyper default must leave Fernbank soundscape disabled"
        );

        // All Fernbank setters and triggers must be silent no-ops when disabled.
        sound.update_fernbank_soundscape(1.0, 1.0, 30.0, false, true);
        sound.trigger_fernbank_shot(0);
        sound.trigger_fernbank_parry(true);
        sound.trigger_fernbank_slash(2);
        sound.trigger_fernbank_footstep(test_site(true), 4.8, 0., Some(0.18));
        sound.trigger_fernbank_loot();

        for _ in 0..1024 {
            assert_eq!(sound.mix(48_000, [0.0, 1.0, 0.0]), [0.0, 0.0]);
        }
        // Rate 0 edge case must never panic or produce NaN.
        assert_eq!(sound.mix(0, [1.0, 1.0, 1.0]), [0.0, 0.0]);
    }

    #[test]
    fn fernbank_soundscape_triggers_and_controls_produce_bounded_nonzero_stereo() {
        let measure_trigger = |fire: &dyn Fn(&mut Sound), frames: usize| -> f32 {
            let mut sound = Sound::new(vec![]);
            sound.enable_fernbank_soundscape();
            // Idempotent re-enable must not panic or break state.
            sound.enable_fernbank_soundscape();
            sound.update_fernbank_soundscape(0.0, 0.0, 0.0, false, false);
            if let Some(fb) = sound.fernbank_soundscape_mut() {
                fb.snap_env_smoothers();
            }
            // Ramp effects bus level up to 1.0 on silence before triggering.
            for _ in 0..320 {
                let _ = sound.mix(48_000, [0.0, 1.0, 0.0]);
            }
            fire(&mut sound);

            let mut peak = 0.0_f32;
            for _ in 0..frames {
                let [l, r] = sound.mix(48_000, [0.0, 1.0, 0.0]);
                assert!(l.is_finite() && r.is_finite(), "PCM must be finite");
                assert!(
                    (-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r),
                    "PCM must be bounded in [-1, 1], got [{l}, {r}]"
                );
                peak = peak.max(l.abs()).max(r.abs());
            }
            peak
        };

        for archetype in 0..=3 {
            let peak = measure_trigger(&|s| s.trigger_fernbank_shot(archetype), 2048);
            assert!(
                peak > 0.05,
                "trigger_fernbank_shot({archetype}) must produce non-zero PCM, got {peak}"
            );
        }
        for perfect in [false, true] {
            let peak = measure_trigger(&|s| s.trigger_fernbank_parry(perfect), 2048);
            assert!(
                peak > 0.04,
                "trigger_fernbank_parry({perfect}) must produce non-zero PCM, got {peak}"
            );
        }
        for combo_step in 0..=2 {
            let peak = measure_trigger(&|s| s.trigger_fernbank_slash(combo_step), 2048);
            assert!(
                peak > 0.03,
                "trigger_fernbank_slash({combo_step}) must produce non-zero PCM, got {peak}"
            );
        }
        for wet_sand in [false, true] {
            let peak = measure_trigger(
                &|s| s.trigger_fernbank_footstep(test_site(wet_sand), 4.8, 0., None),
                2048,
            );
            assert!(
                peak > 0.01,
                "trigger_fernbank_footstep({wet_sand}) must produce non-zero PCM, got {peak}"
            );
        }
        let loot_peak = measure_trigger(&|s| s.trigger_fernbank_loot(), 4096);
        assert!(
            loot_peak > 0.05,
            "trigger_fernbank_loot() must produce non-zero PCM, got {loot_peak}"
        );

        // Verify continuous controls + headless virtual drivers (48 kHz and 44.1 kHz resampling)
        // and adversarial NaN/Inf sanitization.
        let mut sound = Sound::new(vec![]);
        sound.enable_fernbank_soundscape();
        sound.update_fernbank_soundscape(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, true, true);
        sound.update_fernbank_soundscape(0.95, 0.7, 14.0, false, true);
        if let Some(fb) = sound.fernbank_soundscape_mut() {
            fb.snap_env_smoothers();
        }

        for rate in [48_000_u32, 44_100_u32] {
            let driver = CpalAudioDriver::new_virtual(rate);
            sound.push(&driver, false, &Options::default());
            let frames = driver.pump_virtual(1024);
            assert!(!frames.is_empty());
            let mut peak = 0.0_f32;
            for [l, r] in frames {
                assert!(l.is_finite() && r.is_finite());
                assert!((-1.0..=1.0).contains(&l) && (-1.0..=1.0).contains(&r));
                peak = peak.max(l.abs()).max(r.abs());
            }
            assert!(
                peak > 0.02,
                "headless virtual push at {rate} Hz must synthesize non-zero soundscape, got {peak}"
            );
        }

        // Zero-alloc reset keeps bridge active and clean.
        sound.reset();
        assert!(sound.fernbank_soundscape_mut().is_some());
    }
}
