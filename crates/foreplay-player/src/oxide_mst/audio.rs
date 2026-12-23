// SPDX-License-Identifier: MPL-2.0
//! MST Pro V5 audio engine, `audio-index.json` WAV bank loader/cache, and procedural
//! PCM fallback synthesizer for **Oxide** (`#![forbid(unsafe_code)]`, `MPL-2.0`).
//!
//! - Parses `port_mounts/port-archives/hyper-mst/audio/audio-index.json` (612 `SoundWave`
//!   assets & 85 `SoundCue` definitions) and decodes/caches extracted `.wav` clips from
//!   `audio/waves/` via [`foreplay_audio::WavHeader`] / [`foreplay_audio::decode_audio_bytes`].
//! - Synthesizes clean 48 kHz stereo procedural PCM fallback assets when the archive
//!   directory or individual `.wav` files are unavailable (CI, headless tests, partial mounts).
//! - Streams mixed stereo frames to [`foreplay_audio::CpalAudioDriver`] on a low-latency
//!   background mixer thread when live hardware output is active, or falls back safely
//!   to `AudioOutputBackend::HeadlessVirtual` without error.
//! - Respects `muted: bool` cleanly, enforces deterministic per-category event cooldowns,
//!   and applies subtle pitch variation to footsteps and combat foley.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use foreplay_audio::modal_graph::{CausalScrapeContact, CausalScrapeVoice};
use foreplay_audio::{
    AudioOutputBackend, CpalAudioDriver, DecodedAudioAsset, WavHeader, decode_audio_bytes,
    decode_raw_pcm_i16,
};
use serde::Deserialize;

pub use super::weapons::OxideWeaponKind as WeaponKind;

/// Default engine output sample rate in Hz (`48,000 Hz`).
pub const OXIDE_AUDIO_SAMPLE_RATE: u32 = 48_000;
/// Maximum simultaneous one-shot polyphonic voices in [`OxideAudioEngine`].
pub const OXIDE_AUDIO_MAX_VOICES: usize = 24;

const MIXER_TARGET_LEAD_FRAMES: usize = 1_536;
const MIXER_CHUNK_FRAMES: usize = 256;
const MIXER_POLL_INTERVAL_MS: u64 = 4;
const MAX_WAV_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_CAMPFIRE_GAIN: f32 = 0.24;
const DEFAULT_AMBIENT_GAIN: f32 = 0.20;

// ============================================================================
// Public Gameplay Event & Surface Schemas
// ============================================================================

/// Physical footstep surface categories matching MST `foley_footsteps` cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SurfaceKind {
    #[default]
    Default,
    Concrete,
    Grass,
    Rock,
    Sand,
    Snow,
    Water,
    Wood,
}

impl SurfaceKind {
    /// Canonical list of all [`SurfaceKind`] variants.
    pub const ALL: [Self; 8] = [
        Self::Default,
        Self::Concrete,
        Self::Grass,
        Self::Rock,
        Self::Sand,
        Self::Snow,
        Self::Water,
        Self::Wood,
    ];

    /// Dense array index `0..8`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Default => 0,
            Self::Concrete => 1,
            Self::Grass => 2,
            Self::Rock => 3,
            Self::Sand => 4,
            Self::Snow => 5,
            Self::Water => 6,
            Self::Wood => 7,
        }
    }

    /// Human-readable surface label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Concrete => "Concrete",
            Self::Grass => "Grass",
            Self::Rock => "Rock",
            Self::Sand => "Sand",
            Self::Snow => "Snow",
            Self::Water => "Water",
            Self::Wood => "Wood",
        }
    }

    /// Resolve a terrain/material name substring into a [`SurfaceKind`].
    #[must_use]
    pub fn from_material_name(name: &str) -> Self {
        let low = name.to_ascii_lowercase();
        if low.contains("water") || low.contains("pond") || low.contains("ocean") {
            Self::Water
        } else if low.contains("snow") || low.contains("ice") {
            Self::Snow
        } else if low.contains("sand") || low.contains("beach") {
            Self::Sand
        } else if low.contains("wood") || low.contains("plank") || low.contains("timber") {
            Self::Wood
        } else if low.contains("grass") || low.contains("forest") || low.contains("moss") {
            Self::Grass
        } else if low.contains("rock") || low.contains("stone") || low.contains("cliff") {
            Self::Rock
        } else if low.contains("concrete") || low.contains("brick") {
            Self::Concrete
        } else {
            Self::Default
        }
    }
}

/// Creature & traveler archetypes matching Oxide MST island/cavern actors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CreatureArchetype {
    Echo,
    Quinn,
    RedDeer,
    Teuthisan,
    Khaimera,
}

impl CreatureArchetype {
    /// Canonical list of all [`CreatureArchetype`] variants.
    pub const ALL: [Self; 5] = [
        Self::Echo,
        Self::Quinn,
        Self::RedDeer,
        Self::Teuthisan,
        Self::Khaimera,
    ];

    /// Clean debranded display name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Echo => "Echo",
            Self::Quinn => "Quinn",
            Self::RedDeer => "Red Stag",
            Self::Teuthisan => "Tide Stalker",
            Self::Khaimera => "Hollow Ravager",
        }
    }
}

/// Ambient environment bed presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AmbientBedKind {
    #[default]
    Island,
    Cave,
    Underwater,
}

/// Gameplay and UI audio events supported by [`OxideAudioEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OxideAudioEvent {
    Footstep(SurfaceKind),
    MeleeSwing,
    WeaponFire(WeaponKind),
    BowRelease,
    HitImpact,
    HitSpark,
    Dodge,
    Parry,
    Gather,
    Craft,
    CampfireLoop,
    Ambient,
    CreatureCall(CreatureArchetype),
    UiClick,
    UiCraftComplete,
}

/// Ergonomic alias for [`OxideAudioEvent`].
pub type AudioEvent = OxideAudioEvent;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum CooldownBucket {
    Footstep,
    MeleeSwing,
    WeaponFire(WeaponKind),
    BowRelease,
    HitImpact,
    HitSpark,
    Dodge,
    Parry,
    Gather,
    Craft,
    CampfireLoop,
    Ambient,
    CreatureCall(CreatureArchetype),
    UiClick,
    UiCraftComplete,
}

impl OxideAudioEvent {
    const fn cooldown_bucket(self) -> CooldownBucket {
        match self {
            Self::Footstep(_) => CooldownBucket::Footstep,
            Self::MeleeSwing => CooldownBucket::MeleeSwing,
            Self::WeaponFire(kind) => CooldownBucket::WeaponFire(kind),
            Self::BowRelease => CooldownBucket::BowRelease,
            Self::HitImpact => CooldownBucket::HitImpact,
            Self::HitSpark => CooldownBucket::HitSpark,
            Self::Dodge => CooldownBucket::Dodge,
            Self::Parry => CooldownBucket::Parry,
            Self::Gather => CooldownBucket::Gather,
            Self::Craft => CooldownBucket::Craft,
            Self::CampfireLoop => CooldownBucket::CampfireLoop,
            Self::Ambient => CooldownBucket::Ambient,
            Self::CreatureCall(arch) => CooldownBucket::CreatureCall(arch),
            Self::UiClick => CooldownBucket::UiClick,
            Self::UiCraftComplete => CooldownBucket::UiCraftComplete,
        }
    }

    const fn cooldown_seconds(self) -> f64 {
        match self {
            Self::Footstep(_) => 0.22,
            Self::MeleeSwing => 0.18,
            Self::WeaponFire(WeaponKind::Rifle) => 0.06,
            Self::WeaponFire(WeaponKind::Pistol) => 0.10,
            Self::WeaponFire(WeaponKind::Shotgun) => 0.25,
            Self::WeaponFire(WeaponKind::Bow) | Self::BowRelease => 0.18,
            Self::HitImpact | Self::HitSpark => 0.07,
            Self::Dodge => 0.28,
            Self::Parry => 0.20,
            Self::Gather => 0.18,
            Self::Craft => 0.12,
            Self::CampfireLoop | Self::Ambient => 0.50,
            Self::CreatureCall(_) => 1.20,
            Self::UiClick => 0.05,
            Self::UiCraftComplete => 0.15,
        }
    }
}

// ============================================================================
// `audio-index.json` Schema & Archive Discovery
// ============================================================================

/// Single `SoundWave` descriptor from `audio-index.json`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MstSoundWaveMeta {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub package: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub channels: u16,
    #[serde(default)]
    pub sample_rate: u32,
    #[serde(default)]
    pub bits_per_sample: u16,
    #[serde(default)]
    pub frames: usize,
    #[serde(default)]
    pub duration_s: f32,
    #[serde(default)]
    pub looping: bool,
    #[serde(default = "default_one_f32")]
    pub volume: f32,
    #[serde(default = "default_one_f32")]
    pub pitch: f32,
    #[serde(default)]
    pub peak_amplitude: i32,
}

/// Wave reference inside a `SoundCue` descriptor.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MstCueWaveRef {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub package: String,
    #[serde(default)]
    pub looping: bool,
}

/// Single `SoundCue` descriptor from `audio-index.json`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MstSoundCueMeta {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub package: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub duration_s: f32,
    #[serde(default = "default_one_f32")]
    pub volume_multiplier: f32,
    #[serde(default = "default_one_f32")]
    pub pitch_multiplier: f32,
    #[serde(default)]
    pub wave_refs: Vec<MstCueWaveRef>,
}

/// Deserialized representation of `port_mounts/port-archives/hyper-mst/audio/audio-index.json`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MstAudioIndex {
    #[serde(default)]
    pub schema: String,
    #[serde(default)]
    pub categories: HashMap<String, usize>,
    #[serde(default)]
    pub sound_waves: HashMap<String, MstSoundWaveMeta>,
    #[serde(default)]
    pub sound_cues: HashMap<String, MstSoundCueMeta>,
    #[serde(default)]
    pub waves_by_name: HashMap<String, String>,
    #[serde(default)]
    pub cues_by_name: HashMap<String, String>,
}

const fn default_one_f32() -> f32 {
    1.0
}

impl MstAudioIndex {
    /// Parse an `audio-index.json` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("parse {}: {e}", path.display()))
    }

    /// Look up a `SoundCue` entry by cue name (case-insensitive fallback).
    #[must_use]
    pub fn resolve_cue(&self, cue_name: &str) -> Option<&MstSoundCueMeta> {
        if let Some(pkg) = self.cues_by_name.get(cue_name)
            && let Some(cue) = self.sound_cues.get(pkg)
        {
            return Some(cue);
        }
        self.sound_cues
            .values()
            .find(|cue| cue.name.eq_ignore_ascii_case(cue_name))
    }

    /// Look up a `SoundWave` entry by wave name (case-insensitive fallback).
    #[must_use]
    pub fn resolve_wave(&self, wave_name: &str) -> Option<&MstSoundWaveMeta> {
        if let Some(pkg) = self.waves_by_name.get(wave_name)
            && let Some(wave) = self.sound_waves.get(pkg)
        {
            return Some(wave);
        }
        self.sound_waves
            .values()
            .find(|wave| wave.name.eq_ignore_ascii_case(wave_name))
    }

    /// Return all indexed `SoundWave` entries belonging to `category`.
    #[must_use]
    pub fn waves_in_category(&self, category: &str) -> Vec<&MstSoundWaveMeta> {
        self.sound_waves
            .values()
            .filter(|w| w.category.eq_ignore_ascii_case(category))
            .collect()
    }
}

/// Locate `port_mounts/port-archives/hyper-mst/audio` on disk if present.
#[must_use]
pub fn find_audio_archive_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(env_p) = std::env::var_os("OXIDE_MST_ARCHIVE") {
        candidates.push(PathBuf::from(env_p).join("audio"));
    }
    candidates.extend([
        PathBuf::from("port_mounts/port-archives/hyper-mst/audio"),
        PathBuf::from("../port_mounts/port-archives/hyper-mst/audio"),
        PathBuf::from("../../port_mounts/port-archives/hyper-mst/audio"),
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/port-archives/hyper-mst/audio"),
    ]);
    candidates
        .into_iter()
        .find(|p| p.is_dir() && (p.join("audio-index.json").is_file() || p.join("waves").is_dir()))
}

fn resolve_audio_dir(candidate: &Path) -> Option<PathBuf> {
    if !candidate.is_dir() {
        return None;
    }
    if candidate.join("audio-index.json").is_file() || candidate.join("waves").is_dir() {
        return Some(candidate.to_path_buf());
    }
    let sub = candidate.join("audio");
    if sub.is_dir() && (sub.join("audio-index.json").is_file() || sub.join("waves").is_dir()) {
        return Some(sub);
    }
    None
}

// ============================================================================
// Decoded Clip Cache & Bank Mapping
// ============================================================================

#[derive(Debug, Clone)]
struct CachedClip {
    asset: Arc<DecodedAudioAsset>,
    base_gain: f32,
    looping: bool,
    is_procedural: bool,
    key: String,
}

#[derive(Debug, Default)]
struct EventClipTable {
    footsteps: [Vec<usize>; 8],
    melee_swing: Vec<usize>,
    weapon_pistol: Vec<usize>,
    weapon_rifle: Vec<usize>,
    weapon_shotgun: Vec<usize>,
    weapon_bow: Vec<usize>,
    bow_release: Vec<usize>,
    hit_impact: Vec<usize>,
    hit_spark: Vec<usize>,
    dodge: Vec<usize>,
    parry: Vec<usize>,
    gather: Vec<usize>,
    craft: Vec<usize>,
    campfire_loop: Vec<usize>,
    ambient_island: Vec<usize>,
    ambient_cave: Vec<usize>,
    ambient_underwater: Vec<usize>,
    creature_echo: Vec<usize>,
    creature_quinn: Vec<usize>,
    creature_red_deer: Vec<usize>,
    creature_teuthisan: Vec<usize>,
    creature_khaimera: Vec<usize>,
    ui_click: Vec<usize>,
    ui_craft_complete: Vec<usize>,
}

#[derive(Debug)]
struct AudioClipBank {
    audio_dir: Option<PathBuf>,
    index: Option<MstAudioIndex>,
    clips: Vec<CachedClip>,
    cache_by_key: HashMap<String, usize>,
    table: EventClipTable,
}

impl AudioClipBank {
    fn load(archive_dir: Option<&Path>) -> Self {
        let audio_dir = archive_dir.and_then(resolve_audio_dir);
        let index = audio_dir.as_ref().and_then(|dir| {
            let idx_path = dir.join("audio-index.json");
            idx_path
                .is_file()
                .then(|| MstAudioIndex::from_file(&idx_path).ok())
                .flatten()
        });

        let mut bank = Self {
            audio_dir,
            index,
            clips: Vec::new(),
            cache_by_key: HashMap::new(),
            table: EventClipTable::default(),
        };

        bank.populate_event_tables();
        bank
    }

    fn populate_event_tables(&mut self) {
        self.table.footsteps[SurfaceKind::Default.index()] = self.load_slot(
            &["SC_Footstep_Default"],
            &[
                "Default_Walk_01",
                "SFX_Footstep_BaseLayer_01",
                "SFX_Footstep_BaseLayer_02",
            ],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Default/Default_Walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Default),
        );
        self.table.footsteps[SurfaceKind::Concrete.index()] = self.load_slot(
            &[],
            &[
                "Foley_fs_1p_sneaker_concrete_walk_01",
                "Foley_fs_1p_sneaker_concrete_walk_02",
                "Foley_fs_1p_sneaker_concrete_walk_03",
                "Foley_fs_1p_sneaker_concrete_walk_04",
            ],
            &["waves/Hyper/Locomotion/GASP/Audio/Foley/SoundWaves/Sneaker/Concrete/Foley_fs_1p_sneaker_concrete_walk_01.wav"],
            Some(false),
            0.62,
            || synth_footstep(SurfaceKind::Concrete),
        );
        self.table.footsteps[SurfaceKind::Grass.index()] = self.load_slot(
            &["SC_Footsteps_Grass"],
            &["Grass_Walk_01"],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Grass/Grass_Walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Grass),
        );
        self.table.footsteps[SurfaceKind::Rock.index()] = self.load_slot(
            &["SC_Footsteps_rock_01"],
            &["stone_walk_01"],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Rock/stone_walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Rock),
        );
        self.table.footsteps[SurfaceKind::Sand.index()] = self.load_slot(
            &["SC_Footsteps_Sand"],
            &[
                "Sand_Run_02",
                "Sand_Run_04",
                "Sand_Run_06",
                "Sand_Walk_07",
                "Sand_Walk_10",
            ],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Sand/Run/Sand_Run_02.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Sand),
        );
        self.table.footsteps[SurfaceKind::Snow.index()] = self.load_slot(
            &["SC_Footsteps_Snow_01"],
            &["Snow_Walk_01"],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Snow/Snow_Walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Snow),
        );
        self.table.footsteps[SurfaceKind::Water.index()] = self.load_slot(
            &["SC_Footsteps_Water_01"],
            &["water_walk_01"],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Water/water_walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Water),
        );
        self.table.footsteps[SurfaceKind::Wood.index()] = self.load_slot(
            &["SC_Footstep_Wood"],
            &["Wood_Walk_01"],
            &["waves/Hyper/ResourcePack/Sounds/Footsteps/Wood/Wood_Walk_01.wav"],
            Some(false),
            0.68,
            || synth_footstep(SurfaceKind::Wood),
        );

        self.table.melee_swing = self.load_slot(
            &[],
            &[
                "Lyra_MeleeWhoosh_01",
                "Lyra_MeleeWhoosh_02",
                "Lyra_MeleeWhoosh_03",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/SFX/Lyra_MeleeWhoosh_01.wav"],
            Some(false),
            0.68,
            synth_melee_swing,
        );
        self.table.weapon_pistol = self.load_slot(
            &[],
            &[
                "Weapons_Pistol_Punch-Close_01",
                "Weapons_Pistol_Punch-Close_02",
                "Weapons_Pistol_Punch-Close_03",
                "Weapons_Pistol_Punch-Close_04",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/Weapons/Pistol/Weapons_Pistol_Punch-Close_01.wav"],
            Some(false),
            0.78,
            || synth_weapon_fire(WeaponKind::Pistol),
        );
        self.table.weapon_rifle = self.load_slot(
            &[],
            &[
                "Weapons_Rifle_Noise-Exterior-Close_03",
                "sfx_Weapon_AutoRifle_ShotSweetener_01",
                "sfx_Weapon_AutoRifle_ShotSweetener_02",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/Weapons/Rifle/Weapons_Rifle_Noise-Exterior-Close_03.wav"],
            Some(false),
            0.76,
            || synth_weapon_fire(WeaponKind::Rifle),
        );
        self.table.weapon_shotgun = self.load_slot(
            &[],
            &[
                "Weapons_Shotgun_Noise-Exterior-Close_01",
                "Weapons_Shotgun_Noise-Exterior-Close_02",
                "Weapons_Shotgun_Noise-Exterior-Close_03",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/Weapons/Shotgun/Weapons_Shotgun_Noise-Exterior-Close_01.wav"],
            Some(false),
            0.84,
            || synth_weapon_fire(WeaponKind::Shotgun),
        );
        self.table.bow_release = self.load_slot(
            &["SC_bow_fire"],
            &["bow_fire"],
            &["waves/Hyper/ResourcePack/Sounds/Combat/BowAndArrow/bow_fire.wav"],
            Some(false),
            0.74,
            synth_bow_release,
        );
        self.table.weapon_bow = self.table.bow_release.clone();

        self.table.hit_impact = self.load_slot(
            &["S_Weapon_FleshSlash_Cue", "S_Weapon_Bonk_Cue"],
            &[
                "SFX_BulletImpact_01",
                "SFX_BulletImpact_02",
                "SFX_BulletImpact_03",
                "SFX_BulletImpact_04",
            ],
            &["waves/Hyper/ResourcePack/Audio/SoundWaves/Weapons/SFX_BulletImpact_01.wav"],
            Some(false),
            0.76,
            synth_hit_impact,
        );
        self.table.hit_spark = self.load_slot(
            &[],
            &[
                "Hitmarker_Sound",
                "Explosions_Grenade_Ricochet_01",
                "Explosions_Grenade_Ricochet_02",
                "Explosions_Grenade_Ricochet_03",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/Weapons/Hitmarker_Sound.wav"],
            Some(false),
            0.72,
            synth_hit_spark,
        );
        self.table.dodge = self.load_slot(
            &[],
            &[
                "Foley_bs_1p_body_concrete_tumble_01",
                "Foley_bs_1p_body_concrete_tumble_02",
                "Foley_bs_1p_body_concrete_tumble_03",
                "Foley_fs_1p_sneaker_concrete_slideShort_01",
            ],
            &["waves/Hyper/Locomotion/GASP/Audio/Foley/SoundWaves/Body/Foley_bs_1p_body_concrete_tumble_01.wav"],
            Some(false),
            0.66,
            synth_dodge,
        );
        self.table.parry = self.load_slot(
            &[],
            &[
                "Explosions_Grenade_Ricochet_05",
                "Explosions_Grenade_Ricochet_06",
                "Explosions_Grenade_Ricochet_07",
                "Explosions_Grenade_Ricochet_08",
            ],
            &["waves/Hyper/ResourcePack/Audio/Sounds/Explosions/Explosions_Grenade_Ricochet_05.wav"],
            Some(false),
            0.80,
            synth_parry,
        );
        self.table.gather = self.load_slot(
            &["SC_Hit_Wood_Cue", "SC_pickaxe_hit_sound", "SC_hit_wood"],
            &[
                "SW_Hit_wood",
                "S_Pickaxing",
                "S_WoodChopping",
                "Lyra_BasePickup_01",
            ],
            &["waves/Hyper/ResourcePack/Sounds/Tree/SW_Hit_wood.wav"],
            Some(false),
            0.72,
            synth_gather,
        );
        self.table.craft = self.load_slot(
            &["SC_Grab", "SC_UI_small_sound"],
            &["Grab", "UI_small_sound", "Lyra_WeaponSwap_01"],
            &["waves/Hyper/ResourcePack/Sounds/UI_Sounds/Grab.wav"],
            Some(false),
            0.65,
            synth_craft,
        );
        self.table.campfire_loop = self.load_slot(
            &["SC_Fire01"],
            &["Fire01"],
            &["waves/Hyper/ResourcePack/Sounds/State_Effect_Sounds/Fire01.wav"],
            Some(true),
            0.55,
            synth_campfire_loop,
        );
        self.table.ambient_island = self.load_slot(
            &["SC_Starter_Birds"],
            &["Starter_Birds", "Landscape_Birds"],
            &["waves/Hyper/ResourcePack/Sounds/Environment/Starter_Birds.wav"],
            Some(true),
            0.50,
            || synth_ambient_bed(AmbientBedKind::Island),
        );
        self.table.ambient_cave = self.load_slot(
            &["SC_AmbientCave_01"],
            &["AmbientCave"],
            &["waves/Hyper/ResourcePack/Sounds/Ambient/Cave/AmbientCave.wav"],
            Some(true),
            0.46,
            || synth_ambient_bed(AmbientBedKind::Cave),
        );
        self.table.ambient_underwater = self.load_slot(
            &["SC_Ambient_Underwater"],
            &["Ambient_Underwater"],
            &["waves/Hyper/ResourcePack/Sounds/Ambient/Ambient_Underwater.wav"],
            Some(true),
            0.48,
            || synth_ambient_bed(AmbientBedKind::Underwater),
        );
        self.table.creature_red_deer = self.load_slot(
            &["SC_Deer_Call1"],
            &[
                "deer_call_01",
                "deer_call_02",
                "deer_call_03",
                "deer_call_04",
            ],
            &["waves/Hyper/ResourcePack/Sounds/Deer/Call/deer_call_01.wav"],
            Some(false),
            0.78,
            || synth_creature_call(CreatureArchetype::RedDeer),
        );
        let monster_growl = self.load_slot(
            &["SC_Sound_MonsterGrowl_Long"],
            &["Sound_MonsterGrowl_Long"],
            &["waves/Hyper/ResourcePack/Sounds/Combat/Monster/Sound_MonsterGrowl_Long.wav"],
            Some(false),
            0.82,
            || synth_creature_call(CreatureArchetype::Khaimera),
        );
        self.table.creature_teuthisan = monster_growl.clone();
        self.table.creature_khaimera = monster_growl;
        self.table.creature_echo = self.load_slot(
            &[],
            &[
                "Sparrow_Effort_Ability_Primary_Fire_010",
                "Sparrow_Effort_Ability_Primary_Fire_011",
            ],
            &["waves/Hyper/Dialogue/Voices/Sparrow/Audio/Wavs/Sparrow_Effort_Ability_Primary_Fire_010.wav"],
            Some(false),
            0.66,
            || synth_creature_call(CreatureArchetype::Echo),
        );
        self.table.creature_quinn = self.load_slot(
            &["SW_Voice_RebelLeader_Masculine_Movement_EffortLight_Hup_04_Cue"],
            &[
                "SW_Voice_RebelLeader_Masculine_Movement_EffortLight_Hup_01",
                "SW_Voice_RebelLeader_Masculine_Movement_EffortLight_Hup_02",
            ],
            &["waves/Hyper/Dialogue/Voices/RebelLeader_Masculine/SW_Voice_RebelLeader_Masculine_Movement_EffortLight_Hup_01.wav"],
            Some(false),
            0.66,
            || synth_creature_call(CreatureArchetype::Quinn),
        );
        self.table.ui_click = self.load_slot(
            &[
                "SC_mouse_click_pressed",
                "SC_Tap",
                "SC_Cue_Click_LyraSubmenuHighlight",
            ],
            &[
                "mouse_click_pressed",
                "Tap",
                "Lyra_UI_SubMenu_Highlight_01",
                "Lyra_UI_SubMenu_Highlight_02",
            ],
            &["waves/Hyper/ResourcePack/Sounds/UI_Sounds/mouse_click_pressed.wav"],
            Some(false),
            0.55,
            synth_ui_click,
        );
        self.table.ui_craft_complete = self.load_slot(
            &["SC_UI_Big_Sound_2", "SC_pickup_clinging"],
            &["UI_Big_Sound_2", "pickup_clinging", "Level_Up_Choir"],
            &["waves/Hyper/ResourcePack/Sounds/UI_Sounds/UI_Big_Sound_2.wav"],
            Some(false),
            0.68,
            synth_ui_craft_complete,
        );
    }

    fn load_slot<F>(
        &mut self,
        cue_names: &[&str],
        wave_names: &[&str],
        fallback_rel_paths: &[&str],
        force_loop: Option<bool>,
        target_peak: f32,
        procedural_fn: F,
    ) -> Vec<usize>
    where
        F: FnOnce() -> DecodedAudioAsset,
    {
        let mut indices = Vec::new();

        if let Some(index) = self.index.clone() {
            for &cue_name in cue_names {
                if let Some(cue) = index.resolve_cue(cue_name) {
                    for wr in &cue.wave_refs {
                        let meta = index.sound_waves.get(&wr.package);
                        let looping =
                            force_loop.unwrap_or_else(|| meta.map_or(wr.looping, |m| m.looping));
                        let peak_hint = meta.map_or(0, |m| m.peak_amplitude);
                        let cue_vol = cue.volume_multiplier.clamp(0.25, 2.0);
                        if let Some(idx) = self.load_and_cache_wave_rel(
                            &wr.file,
                            looping,
                            target_peak * cue_vol,
                            peak_hint,
                        ) && !indices.contains(&idx)
                        {
                            indices.push(idx);
                        }
                    }
                }
            }

            for &wave_name in wave_names {
                if let Some(meta) = index.resolve_wave(wave_name) {
                    let looping = force_loop.unwrap_or(meta.looping);
                    if let Some(idx) = self.load_and_cache_wave_rel(
                        &meta.file,
                        looping,
                        target_peak,
                        meta.peak_amplitude,
                    ) && !indices.contains(&idx)
                    {
                        indices.push(idx);
                    }
                }
            }
        }

        if indices.is_empty() && self.audio_dir.is_some() {
            for &rel in fallback_rel_paths {
                let looping = force_loop.unwrap_or(false);
                if let Some(idx) = self.load_and_cache_wave_rel(rel, looping, target_peak, 0)
                    && !indices.contains(&idx)
                {
                    indices.push(idx);
                }
            }
        }

        if indices.is_empty() {
            let asset = procedural_fn();
            let looping = force_loop.unwrap_or(false);
            let idx = self.cache_procedural(asset, looping, target_peak);
            indices.push(idx);
        }

        indices
    }

    fn load_and_cache_wave_rel(
        &mut self,
        rel_path: &str,
        looping: bool,
        target_peak: f32,
        peak_hint: i32,
    ) -> Option<usize> {
        if let Some(&existing) = self.cache_by_key.get(rel_path) {
            return Some(existing);
        }
        let dir = self.audio_dir.as_ref()?;
        let full_path = dir.join(rel_path);
        let asset = load_wav_file(&full_path)?;
        let gain_norm = compute_normalized_gain(&asset, peak_hint, target_peak);
        let idx = self.clips.len();
        self.clips.push(CachedClip {
            asset: Arc::new(asset),
            base_gain: gain_norm,
            looping,
            is_procedural: false,
            key: rel_path.to_owned(),
        });
        self.cache_by_key.insert(rel_path.to_owned(), idx);
        Some(idx)
    }

    fn cache_procedural(
        &mut self,
        asset: DecodedAudioAsset,
        looping: bool,
        base_gain: f32,
    ) -> usize {
        let idx = self.clips.len();
        let key = format!("procedural://{idx}");
        self.clips.push(CachedClip {
            asset: Arc::new(asset),
            base_gain,
            looping,
            is_procedural: true,
            key: key.clone(),
        });
        self.cache_by_key.insert(key, idx);
        idx
    }

    fn load_wave_by_name(&mut self, wave_name: &str) -> Option<usize> {
        let index = self.index.clone()?;
        let meta = index.resolve_wave(wave_name)?;
        self.load_and_cache_wave_rel(&meta.file, meta.looping, 0.72, meta.peak_amplitude)
    }

    fn clips_for_event(&self, event: OxideAudioEvent) -> &[usize] {
        match event {
            OxideAudioEvent::Footstep(surface) => &self.table.footsteps[surface.index()],
            OxideAudioEvent::MeleeSwing => &self.table.melee_swing,
            OxideAudioEvent::WeaponFire(WeaponKind::Pistol) => &self.table.weapon_pistol,
            OxideAudioEvent::WeaponFire(WeaponKind::Rifle) => &self.table.weapon_rifle,
            OxideAudioEvent::WeaponFire(WeaponKind::Shotgun) => &self.table.weapon_shotgun,
            OxideAudioEvent::WeaponFire(WeaponKind::Bow) => &self.table.weapon_bow,
            OxideAudioEvent::BowRelease => &self.table.bow_release,
            OxideAudioEvent::HitImpact => &self.table.hit_impact,
            OxideAudioEvent::HitSpark => &self.table.hit_spark,
            OxideAudioEvent::Dodge => &self.table.dodge,
            OxideAudioEvent::Parry => &self.table.parry,
            OxideAudioEvent::Gather => &self.table.gather,
            OxideAudioEvent::Craft => &self.table.craft,
            OxideAudioEvent::CampfireLoop => &self.table.campfire_loop,
            OxideAudioEvent::Ambient => &self.table.ambient_island,
            OxideAudioEvent::CreatureCall(CreatureArchetype::Echo) => &self.table.creature_echo,
            OxideAudioEvent::CreatureCall(CreatureArchetype::Quinn) => &self.table.creature_quinn,
            OxideAudioEvent::CreatureCall(CreatureArchetype::RedDeer) => {
                &self.table.creature_red_deer
            }
            OxideAudioEvent::CreatureCall(CreatureArchetype::Teuthisan) => {
                &self.table.creature_teuthisan
            }
            OxideAudioEvent::CreatureCall(CreatureArchetype::Khaimera) => {
                &self.table.creature_khaimera
            }
            OxideAudioEvent::UiClick => &self.table.ui_click,
            OxideAudioEvent::UiCraftComplete => &self.table.ui_craft_complete,
        }
    }

    fn ambient_clips(&self, kind: AmbientBedKind) -> &[usize] {
        match kind {
            AmbientBedKind::Island => &self.table.ambient_island,
            AmbientBedKind::Cave => &self.table.ambient_cave,
            AmbientBedKind::Underwater => &self.table.ambient_underwater,
        }
    }

    fn real_clip_count(&self) -> usize {
        self.clips.iter().filter(|c| !c.is_procedural).count()
    }

    fn procedural_clip_count(&self) -> usize {
        self.clips.iter().filter(|c| c.is_procedural).count()
    }
}

fn load_wav_file(path: &Path) -> Option<DecodedAudioAsset> {
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_WAV_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    match WavHeader::parse(&bytes) {
        Ok(hdr)
            if hdr.audio_format == 1
                && hdr.bits_per_sample == 16
                && hdr.data_offset.saturating_add(hdr.data_size) <= bytes.len() =>
        {
            decode_raw_pcm_i16(
                &bytes[hdr.data_offset..hdr.data_offset + hdr.data_size],
                hdr.sample_rate,
                hdr.channels,
            )
            .ok()
            .or_else(|| decode_audio_bytes(&bytes, Some("wav")).ok())
        }
        _ => decode_audio_bytes(&bytes, Some("wav")).ok(),
    }
}

fn compute_normalized_gain(asset: &DecodedAudioAsset, peak_hint: i32, target_peak: f32) -> f32 {
    let raw_peak = if peak_hint > 0 {
        (peak_hint as f32 / 32768.0).clamp(0.001, 1.0)
    } else {
        let mut max_abs = 0.0_f32;
        let step = (asset.frames.len() / 2048).max(1);
        for frame in asset.frames.iter().step_by(step) {
            max_abs = max_abs.max(frame[0].abs()).max(frame[1].abs());
        }
        max_abs.clamp(0.001, 1.0)
    };
    (target_peak / raw_peak).clamp(0.35, 4.5)
}

// ============================================================================
// Polyphonic Stereo Mixer & Cooldowns
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct Voice {
    active: bool,
    clip_index: usize,
    frame_pos: f64,
    gain_l: f32,
    gain_r: f32,
    pitch: f64,
    looping: bool,
    born_seq: u64,
}

#[derive(Debug)]
struct MixerState {
    bank: AudioClipBank,
    output_sample_rate: u32,
    voices: [Voice; OXIDE_AUDIO_MAX_VOICES],
    campfire_voice: Voice,
    ambient_voice: Voice,
    tire_scrapes: [CausalScrapeVoice; 4],
    ambient_kind: AmbientBedKind,
    muted: bool,
    master_gain: f32,
    sequence: u64,
    rng_state: u64,
    audio_time_s: f64,
    sim_time_s: f64,
    last_trigger_s: HashMap<CooldownBucket, f64>,
    triggered_count: u64,
    suppressed_cooldown_count: u64,
    suppressed_mute_count: u64,
    last_pitch: f64,
}

impl MixerState {
    fn new(bank: AudioClipBank, output_sample_rate: u32, muted: bool) -> Self {
        Self {
            bank,
            output_sample_rate: output_sample_rate.max(8_000),
            voices: [Voice::default(); OXIDE_AUDIO_MAX_VOICES],
            campfire_voice: Voice::default(),
            ambient_voice: Voice::default(),
            tire_scrapes: std::array::from_fn(|index| {
                CausalScrapeVoice::new(output_sample_rate, 0x5449_5245 + index as u64)
            }),
            ambient_kind: AmbientBedKind::Island,
            muted,
            master_gain: 1.0,
            sequence: 0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
            audio_time_s: 0.0,
            sim_time_s: 0.0,
            last_trigger_s: HashMap::new(),
            triggered_count: 0,
            suppressed_cooldown_count: 0,
            suppressed_mute_count: 0,
            last_pitch: 1.0,
        }
    }

    #[inline]
    fn effective_time_s(&self) -> f64 {
        self.audio_time_s.max(self.sim_time_s)
    }

    fn next_rand_unit(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_rand_bipolar(&mut self) -> f32 {
        self.next_rand_unit() * 2.0 - 1.0
    }

    fn advance_sim_time(&mut self, dt_s: f32) {
        if dt_s.is_finite() && dt_s > 0.0 {
            self.sim_time_s += f64::from(dt_s);
        }
    }

    fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted {
            self.voices.fill(Voice::default());
            self.campfire_voice.active = false;
            self.ambient_voice.active = false;
            for voice in &mut self.tire_scrapes {
                voice.set_contact(None);
            }
        }
    }

    fn trigger_event(&mut self, event: OxideAudioEvent, gain: f32, pan: f32) -> bool {
        if self.muted {
            self.suppressed_mute_count = self.suppressed_mute_count.saturating_add(1);
            return false;
        }
        let sanitized_gain = if gain.is_finite() {
            gain.clamp(0.0, 2.5)
        } else {
            return false;
        };
        if sanitized_gain <= 1e-4 {
            return false;
        }

        let now = self.effective_time_s();
        let bucket = event.cooldown_bucket();
        let cooldown = event.cooldown_seconds();
        if let Some(&last_t) = self.last_trigger_s.get(&bucket)
            && now - last_t < cooldown
        {
            self.suppressed_cooldown_count = self.suppressed_cooldown_count.saturating_add(1);
            return false;
        }
        self.last_trigger_s.insert(bucket, now);

        match event {
            OxideAudioEvent::CampfireLoop => {
                self.activate_campfire_loop(sanitized_gain * DEFAULT_CAMPFIRE_GAIN);
                self.triggered_count = self.triggered_count.saturating_add(1);
                return true;
            }
            OxideAudioEvent::Ambient => {
                self.activate_ambient_bed(self.ambient_kind, sanitized_gain * DEFAULT_AMBIENT_GAIN);
                self.triggered_count = self.triggered_count.saturating_add(1);
                return true;
            }
            _ => {}
        }

        let choices_len = self.bank.clips_for_event(event).len();
        if choices_len == 0 {
            return false;
        }
        let pick_idx = if choices_len == 1 {
            0
        } else {
            (self.sequence as usize) % choices_len
        };
        let clip_index = self.bank.clips_for_event(event)[pick_idx];
        let pitch = self.event_pitch(event);
        let gain_jitter = if matches!(event, OxideAudioEvent::Footstep(_)) {
            0.92 + self.next_rand_unit() * 0.14
        } else {
            1.0
        };
        self.spawn_one_shot(clip_index, sanitized_gain * gain_jitter, pan, pitch)
    }

    fn event_pitch(&mut self, event: OxideAudioEvent) -> f64 {
        let r = f64::from(self.next_rand_bipolar());
        match event {
            OxideAudioEvent::Footstep(_) => 1.0 + r * 0.06,
            OxideAudioEvent::MeleeSwing | OxideAudioEvent::HitImpact | OxideAudioEvent::Gather => {
                1.0 + r * 0.04
            }
            OxideAudioEvent::CreatureCall(CreatureArchetype::Teuthisan) => 1.18 + r * 0.04,
            OxideAudioEvent::CreatureCall(CreatureArchetype::Khaimera) => 0.82 + r * 0.04,
            OxideAudioEvent::CreatureCall(_) => 1.0 + r * 0.03,
            _ => 1.0,
        }
    }

    fn spawn_one_shot(&mut self, clip_index: usize, gain: f32, pan: f32, pitch: f64) -> bool {
        let Some(clip) = self.bank.clips.get(clip_index) else {
            return false;
        };
        if clip.asset.frames.is_empty() {
            return false;
        }

        let clamped_pan = if pan.is_finite() {
            pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let l_mul = (1.0 - clamped_pan * 0.5).clamp(0.0, 1.414);
        let r_mul = (1.0 + clamped_pan * 0.5).clamp(0.0, 1.414);
        let effective_gain = gain * clip.base_gain;

        self.sequence = self.sequence.saturating_add(1);
        self.last_pitch = pitch;
        self.triggered_count = self.triggered_count.saturating_add(1);

        let slot = if let Some(free) = self.voices.iter_mut().find(|v| !v.active) {
            free
        } else {
            self.voices
                .iter_mut()
                .min_by_key(|v| v.born_seq)
                .expect("voice array is non-empty")
        };

        *slot = Voice {
            active: true,
            clip_index,
            frame_pos: 0.0,
            gain_l: effective_gain * l_mul,
            gain_r: effective_gain * r_mul,
            pitch: pitch.clamp(0.25, 4.0),
            looping: false,
            born_seq: self.sequence,
        };
        true
    }

    fn activate_campfire_loop(&mut self, gain: f32) {
        if self.muted || gain <= 1e-4 {
            self.campfire_voice.active = false;
            return;
        }
        let Some(&clip_index) = self.bank.table.campfire_loop.first() else {
            return;
        };
        let base_gain = self.bank.clips.get(clip_index).map_or(1.0, |c| c.base_gain);
        let eff = gain * base_gain;
        if self.campfire_voice.active && self.campfire_voice.clip_index == clip_index {
            self.campfire_voice.gain_l = eff;
            self.campfire_voice.gain_r = eff;
            return;
        }
        self.sequence = self.sequence.saturating_add(1);
        self.campfire_voice = Voice {
            active: true,
            clip_index,
            frame_pos: 0.0,
            gain_l: eff,
            gain_r: eff,
            pitch: 1.0,
            looping: true,
            born_seq: self.sequence,
        };
    }

    fn activate_ambient_bed(&mut self, kind: AmbientBedKind, gain: f32) {
        self.ambient_kind = kind;
        if self.muted || gain <= 1e-4 {
            self.ambient_voice.active = false;
            return;
        }
        let Some(&clip_index) = self.bank.ambient_clips(kind).first() else {
            return;
        };
        let base_gain = self.bank.clips.get(clip_index).map_or(1.0, |c| c.base_gain);
        let eff = gain * base_gain;
        if self.ambient_voice.active && self.ambient_voice.clip_index == clip_index {
            self.ambient_voice.gain_l = eff;
            self.ambient_voice.gain_r = eff;
            return;
        }
        self.sequence = self.sequence.saturating_add(1);
        self.ambient_voice = Voice {
            active: true,
            clip_index,
            frame_pos: 0.0,
            gain_l: eff,
            gain_r: eff,
            pitch: 1.0,
            looping: true,
            born_seq: self.sequence,
        };
    }

    fn mix_frame(&mut self) -> [f32; 2] {
        let out_rate = f64::from(self.output_sample_rate.max(8_000));
        self.audio_time_s += 1.0 / out_rate;

        if self.muted {
            return [0.0, 0.0];
        }

        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;

        for voice in &mut self.voices {
            if !voice.active {
                continue;
            }
            let Some(clip) = self.bank.clips.get(voice.clip_index) else {
                voice.active = false;
                continue;
            };
            let [l, r] = sample_voice_linear(&clip.asset, voice, out_rate);
            acc_l += l;
            acc_r += r;
        }

        for bed in [&mut self.campfire_voice, &mut self.ambient_voice] {
            if !bed.active {
                continue;
            }
            let Some(clip) = self.bank.clips.get(bed.clip_index) else {
                bed.active = false;
                continue;
            };
            let [l, r] = sample_voice_linear(&clip.asset, bed, out_rate);
            acc_l += l;
            acc_r += r;
        }

        for (index, voice) in self.tire_scrapes.iter_mut().enumerate() {
            let sample = voice.next_sample();
            let gains = if index % 2 == 0 {
                [0.9, 0.55]
            } else {
                [0.55, 0.9]
            };
            acc_l += sample * gains[0];
            acc_r += sample * gains[1];
        }

        let master = if self.master_gain.is_finite() {
            self.master_gain.clamp(0.0, 2.0)
        } else {
            0.0
        };
        [soft_limit(acc_l * master), soft_limit(acc_r * master)]
    }

    fn mix_frames(&mut self, out: &mut [[f32; 2]]) {
        if self.muted {
            let out_rate = f64::from(self.output_sample_rate.max(8_000));
            self.audio_time_s += (out.len() as f64) / out_rate;
            out.fill([0.0, 0.0]);
            return;
        }
        for frame in out.iter_mut() {
            *frame = self.mix_frame();
        }
    }

    fn active_voices(&self) -> usize {
        let one_shots = self.voices.iter().filter(|v| v.active).count();
        let beds = usize::from(self.campfire_voice.active) + usize::from(self.ambient_voice.active);
        one_shots + beds
    }
}

#[inline]
fn sample_voice_linear(asset: &DecodedAudioAsset, voice: &mut Voice, out_rate: f64) -> [f32; 2] {
    let total = asset.frames.len();
    if total == 0 {
        voice.active = false;
        return [0.0, 0.0];
    }

    if voice.looping {
        while voice.frame_pos >= total as f64 {
            voice.frame_pos -= total as f64;
        }
    } else if voice.frame_pos >= total as f64 {
        voice.active = false;
        return [0.0, 0.0];
    }

    let i0 = (voice.frame_pos as usize).min(total - 1);
    let i1 = if voice.looping {
        (i0 + 1) % total
    } else {
        (i0 + 1).min(total - 1)
    };
    let frac = (voice.frame_pos - (i0 as f64)) as f32;
    let a = asset.frames[i0];
    let b = if !voice.looping && i0 + 1 >= total {
        [0.0, 0.0]
    } else {
        asset.frames[i1]
    };

    let l = (a[0] + (b[0] - a[0]) * frac) * voice.gain_l;
    let r = (a[1] + (b[1] - a[1]) * frac) * voice.gain_r;

    let step = f64::from(asset.sample_rate.max(8_000)) * voice.pitch / out_rate;
    voice.frame_pos += step;
    if voice.looping {
        while voice.frame_pos >= total as f64 {
            voice.frame_pos -= total as f64;
        }
    } else if voice.frame_pos >= total as f64 {
        voice.active = false;
    }

    [l, r]
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        let excess = ax - 0.85;
        let compressed = 0.85 + excess / (1.0 + excess * 4.5);
        x.signum() * compressed.min(0.995)
    }
}

// ============================================================================
// Public Engine Wrapper (`CpalAudioDriver` + Lock-Free Background Mixer)
// ============================================================================

/// Telemetry snapshot of [`OxideAudioEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OxideAudioStats {
    pub backend: AudioOutputBackend,
    pub sample_rate: u32,
    pub muted: bool,
    pub index_wave_count: usize,
    pub index_cue_count: usize,
    pub cached_real_clip_count: usize,
    pub procedural_clip_count: usize,
    pub active_voices: usize,
    pub triggered_count: u64,
    pub suppressed_cooldown_count: u64,
    pub suppressed_mute_count: u64,
}

/// Polyphonic stereo audio engine for Oxide MST gameplay and UI events.
///
/// Backed by [`foreplay_audio::CpalAudioDriver`] for platform-safe hardware
/// audio output with automatic fallback to `AudioOutputBackend::HeadlessVirtual`
/// in headless/CI environments, and procedural PCM synthesis when MST `.wav`
/// archives are absent.
pub struct OxideAudioEngine {
    mixer: Arc<Mutex<MixerState>>,
    driver: CpalAudioDriver,
    muted: Arc<AtomicBool>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for OxideAudioEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.stats();
        f.debug_struct("OxideAudioEngine")
            .field("backend", &st.backend)
            .field("sample_rate", &st.sample_rate)
            .field("muted", &st.muted)
            .field("index_wave_count", &st.index_wave_count)
            .field("index_cue_count", &st.index_cue_count)
            .field("cached_real_clip_count", &st.cached_real_clip_count)
            .field("procedural_clip_count", &st.procedural_clip_count)
            .field("active_voices", &st.active_voices)
            .finish()
    }
}

impl OxideAudioEngine {
    /// Initialize the Oxide audio engine from an optional MST `audio/` directory
    /// (or root `hyper-mst/` directory).
    ///
    /// When `headless == true`, [`CpalAudioDriver::new_virtual`] is used so no OS
    /// hardware audio device is opened. When `headless == false`,
    /// [`CpalAudioDriver::try_start_default_output`] opens the default platform
    /// output stream or transparently falls back to `HeadlessVirtual`.
    #[must_use]
    pub fn new(archive_dir: Option<&Path>, muted: bool, headless: bool) -> Self {
        let bank = AudioClipBank::load(archive_dir);
        let driver = if headless {
            CpalAudioDriver::new_virtual(OXIDE_AUDIO_SAMPLE_RATE)
        } else {
            CpalAudioDriver::try_start_default_output(OXIDE_AUDIO_SAMPLE_RATE)
        };
        let sample_rate = driver.sample_rate().max(8_000);
        let mixer = Arc::new(Mutex::new(MixerState::new(bank, sample_rate, muted)));
        let muted_flag = Arc::new(AtomicBool::new(muted));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let worker = if driver.is_hardware() {
            let ring = Arc::clone(driver.ring_buffer());
            let mixer_ref = Arc::clone(&mixer);
            let muted_ref = Arc::clone(&muted_flag);
            let stop_ref = Arc::clone(&stop_flag);
            std::thread::Builder::new()
                .name("oxide-mst-audio".to_owned())
                .spawn(move || {
                    let mut chunk = [[0.0_f32; 2]; MIXER_CHUNK_FRAMES];
                    while !stop_ref.load(Ordering::Acquire) {
                        if muted_ref.load(Ordering::Acquire) {
                            ring.clear();
                            std::thread::sleep(Duration::from_millis(MIXER_POLL_INTERVAL_MS * 2));
                            continue;
                        }
                        let avail_read = ring.available_read();
                        let avail_write = ring.available_write();
                        let mut remaining = MIXER_TARGET_LEAD_FRAMES
                            .saturating_sub(avail_read)
                            .min(avail_write);

                        while remaining > 0
                            && !stop_ref.load(Ordering::Acquire)
                            && !muted_ref.load(Ordering::Acquire)
                        {
                            let n = remaining.min(MIXER_CHUNK_FRAMES);
                            {
                                let mut guard = mixer_ref
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                guard.mix_frames(&mut chunk[..n]);
                            }
                            let pushed = ring.push_slice(&chunk[..n]);
                            if pushed == 0 {
                                break;
                            }
                            remaining -= pushed;
                        }

                        std::thread::sleep(Duration::from_millis(MIXER_POLL_INTERVAL_MS));
                    }
                })
                .ok()
        } else {
            None
        };

        Self {
            mixer,
            driver,
            muted: muted_flag,
            stop_flag,
            worker,
        }
    }

    /// Auto-discover `port_mounts/port-archives/hyper-mst/audio` and start audio output.
    #[must_use]
    pub fn open_default(muted: bool) -> Self {
        let dir = find_audio_archive_dir();
        Self::new(dir.as_deref(), muted, false)
    }

    /// Construct a deterministic headless virtual audio engine for tests and CI.
    #[must_use]
    pub fn headless(archive_dir: Option<&Path>, muted: bool) -> Self {
        Self::new(archive_dir, muted, true)
    }

    /// Trigger an [`OxideAudioEvent`] at unity gain and center pan.
    ///
    /// Returns `false` if suppressed by `muted` or per-category event cooldown.
    pub fn play(&self, event: OxideAudioEvent) -> bool {
        self.play_with_gain(event, 1.0)
    }

    /// Trigger an [`OxideAudioEvent`] with explicit gain scalar `[0.0, 2.5]`.
    pub fn play_with_gain(&self, event: OxideAudioEvent, gain: f32) -> bool {
        if self.muted.load(Ordering::Acquire) {
            let mut guard = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.suppressed_mute_count = guard.suppressed_mute_count.saturating_add(1);
            return false;
        }
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.trigger_event(event, gain, 0.0)
    }

    /// Trigger a 3D-attenuated and stereo-panned [`OxideAudioEvent`].
    pub fn play_spatial(
        &self,
        event: OxideAudioEvent,
        listener_pos: [f32; 3],
        source_pos: [f32; 3],
        listener_right: [f32; 3],
        max_dist_m: f32,
    ) -> bool {
        if self.muted.load(Ordering::Acquire) {
            let mut guard = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.suppressed_mute_count = guard.suppressed_mute_count.saturating_add(1);
            return false;
        }
        let dx = source_pos[0] - listener_pos[0];
        let dy = source_pos[1] - listener_pos[1];
        let dz = source_pos[2] - listener_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let max_d = max_dist_m.max(1.0);
        if !dist.is_finite() || dist >= max_d {
            return false;
        }
        let attenuation = (1.0 - (dist / max_d)).powf(1.35);
        let pan = if dist > 1e-3 {
            let inv = 1.0 / dist;
            ((dx * listener_right[0] + dy * listener_right[1] + dz * listener_right[2]) * inv)
                .clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.trigger_event(event, attenuation, pan)
    }

    /// Decode, cache, and play any `SoundWave` entry indexed in `audio-index.json`.
    pub fn play_wave_by_name(&self, wave_name: &str, gain: f32) -> bool {
        if self.muted.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(clip_idx) = guard.bank.load_wave_by_name(wave_name) else {
            return false;
        };
        guard.spawn_one_shot(clip_idx, gain.clamp(0.0, 2.5), 0.0, 1.0)
    }

    /// Enable, update gain, or stop the looping campfire bed (`Fire01`).
    pub fn set_campfire_loop(&self, active: bool, gain: f32) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if active {
            let g = if gain.is_finite() {
                gain.clamp(0.0, 2.0)
            } else {
                0.0
            };
            guard.activate_campfire_loop(g * DEFAULT_CAMPFIRE_GAIN);
        } else {
            guard.campfire_voice.active = false;
        }
    }

    /// Update continuous tire sound from the four solved contact lanes in FL, FR,
    /// RL, RR order. Updates retune the voices without starting one-shot events.
    pub fn set_tire_scrapes(&self, contacts: [Option<CausalScrapeContact>; 4]) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.muted {
            return;
        }
        for (voice, contact) in guard.tire_scrapes.iter_mut().zip(contacts) {
            voice.set_contact(contact);
        }
    }

    /// Enable, switch preset, update gain, or stop the looping ambient bed.
    pub fn set_ambient_bed(&self, kind: AmbientBedKind, active: bool, gain: f32) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if active {
            let g = if gain.is_finite() {
                gain.clamp(0.0, 2.0)
            } else {
                0.0
            };
            guard.activate_ambient_bed(kind, g * DEFAULT_AMBIENT_GAIN);
        } else {
            guard.ambient_voice.active = false;
        }
    }

    /// Advance the deterministic simulation clock used for event cooldowns.
    pub fn step(&self, dt_s: f32) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.advance_sim_time(dt_s);
    }

    /// Toggle audio mute state cleanly, immediately silencing active voices and clearing
    /// any queued hardware ringbuffer frames when muted.
    pub fn set_muted(&self, muted: bool) {
        let prev = self.muted.swap(muted, Ordering::AcqRel);
        if prev == muted {
            return;
        }
        {
            let mut guard = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.set_muted(muted);
        }
        if muted {
            self.driver.ring_buffer().clear();
        }
    }

    /// Returns `true` when audio output is muted.
    #[must_use]
    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Acquire)
    }

    /// Set master output gain scalar `[0.0, 2.0]`.
    pub fn set_master_gain(&self, gain: f32) {
        let sanitized = if gain.is_finite() {
            gain.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.master_gain = sanitized;
    }

    /// Current master output gain scalar.
    #[must_use]
    pub fn master_gain(&self) -> f32 {
        let guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.master_gain
    }

    /// Render `out.len()` interleaved stereo frames directly from the mixer.
    ///
    /// Produces exact `[0.0, 0.0]` frames whenever [`Self::is_muted`] is `true`.
    pub fn mix_frames(&self, out: &mut [[f32; 2]]) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.mix_frames(out);
    }

    /// Mix `num_frames` stereo frames and push them into [`CpalAudioDriver`].
    ///
    /// Useful for headless virtual verification via `driver().pump_virtual(...)`.
    pub fn pump_to_driver(&self, num_frames: usize) -> usize {
        let mut buf = vec![[0.0_f32; 2]; num_frames];
        self.mix_frames(&mut buf);
        if self.is_muted() {
            self.driver.ring_buffer().clear();
            return 0;
        }
        self.driver.push_frames(&buf)
    }

    /// Borrow the underlying [`foreplay_audio::CpalAudioDriver`].
    #[must_use]
    pub const fn driver(&self) -> &CpalAudioDriver {
        &self.driver
    }

    /// Read parsed `audio-index.json` metadata if the MST archive index was loaded.
    #[must_use]
    pub fn index(&self) -> Option<MstAudioIndex> {
        let guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.bank.index.clone()
    }

    /// Return current audio engine telemetry and cache statistics.
    #[must_use]
    pub fn stats(&self) -> OxideAudioStats {
        let guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        OxideAudioStats {
            backend: self.driver.backend(),
            sample_rate: guard.output_sample_rate,
            muted: guard.muted,
            index_wave_count: guard.bank.index.as_ref().map_or(0, |i| i.sound_waves.len()),
            index_cue_count: guard.bank.index.as_ref().map_or(0, |i| i.sound_cues.len()),
            cached_real_clip_count: guard.bank.real_clip_count(),
            procedural_clip_count: guard.bank.procedural_clip_count(),
            active_voices: guard.active_voices(),
            triggered_count: guard.triggered_count,
            suppressed_cooldown_count: guard.suppressed_cooldown_count,
            suppressed_mute_count: guard.suppressed_mute_count,
        }
    }
}

impl Drop for OxideAudioEngine {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Procedural 48 kHz Stereo PCM Fallback Synthesizers
// ============================================================================

#[inline]
fn next_noise(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (((x >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

fn build_pcm_asset(frames: Vec<[f32; 2]>) -> DecodedAudioAsset {
    let duration_seconds = (frames.len() as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
    DecodedAudioAsset {
        sample_rate: OXIDE_AUDIO_SAMPLE_RATE,
        channels: 2,
        duration_seconds,
        frames,
    }
}

fn synth_footstep(surface: SurfaceKind) -> DecodedAudioAsset {
    let len = (OXIDE_AUDIO_SAMPLE_RATE / 10) as usize; // 100ms
    let (base_hz, noise_mix, decay) = match surface {
        SurfaceKind::Default | SurfaceKind::Concrete => (115.0, 0.35, 38.0),
        SurfaceKind::Grass => (85.0, 0.72, 26.0),
        SurfaceKind::Rock => (190.0, 0.45, 44.0),
        SurfaceKind::Sand => (75.0, 0.85, 22.0),
        SurfaceKind::Snow => (135.0, 0.80, 28.0),
        SurfaceKind::Water => (145.0, 0.88, 18.0),
        SurfaceKind::Wood => (210.0, 0.25, 32.0),
    };
    let mut rng = 0x1234_5678_9ABC_DEF1_u64 ^ ((surface.index() as u64) + 1);
    let mut lp = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (1.0 - (-220.0 * t).exp()) * (-decay * t).exp();
        let body = (TAU * (base_hz * (1.0 - 0.35 * t * 10.0)) * t).sin();
        let n = next_noise(&mut rng);
        lp = lp * 0.65 + n * 0.35;
        let s = env * ((1.0 - noise_mix) * body + noise_mix * lp) * 0.75;
        frames.push([s, s * 0.96]);
    }
    build_pcm_asset(frames)
}

fn synth_melee_swing() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 18) / 100) as usize; // 180ms
    let mut rng = 0xA1B2_C3D4_E5F6_0719_u64;
    let mut bp = 0.0_f32;
    let mut phase = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let u = t / 0.18;
        let env = (u * std::f32::consts::PI).sin().powf(1.4);
        let freq = 680.0 - 460.0 * u;
        phase += TAU * freq / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let n = next_noise(&mut rng);
        bp = bp * 0.82 + n * 0.18;
        let s = env * (phase.sin() * 0.25 + bp * 0.85) * 0.7;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_weapon_fire(kind: WeaponKind) -> DecodedAudioAsset {
    let (dur_ms, base_hz, decay, boom) = match kind {
        WeaponKind::Pistol => (160, 175.0, 26.0, 0.55),
        WeaponKind::Rifle => (220, 210.0, 20.0, 0.65),
        WeaponKind::Shotgun => (300, 95.0, 14.0, 0.92),
        WeaponKind::Bow => return synth_bow_release(),
    };
    let len = (OXIDE_AUDIO_SAMPLE_RATE as usize * dur_ms) / 1000;
    let mut rng = 0xDEAD_BEEF_CAFE_0011_u64 ^ ((kind.index() as u64) + 1);
    let mut lp = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let transient = (-90.0 * t).exp();
        let body_env = (-decay * t).exp();
        let thump = (TAU * (base_hz * (-12.0 * t).exp().max(0.35)) * t).sin();
        let n = next_noise(&mut rng);
        lp = lp * 0.58 + n * 0.42;
        let s = ((n * transient * 0.75) + (thump * boom + lp * 0.55) * body_env) * 0.75;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_bow_release() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 20) / 100) as usize; // 200ms
    let mut rng = 0xB0B0_1234_5678_99AA_u64;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (1.0 - (-240.0 * t).exp()) * (-16.0 * t).exp();
        let twang = (TAU * 225.0 * t).sin() * 0.65 + (TAU * 452.0 * t).sin() * 0.30;
        let air = next_noise(&mut rng) * (-24.0 * t).exp() * 0.25;
        let s = (env * twang + air) * 0.72;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_hit_impact() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 14) / 100) as usize;
    let mut rng = 0x4455_6677_8899_AABB_u64;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (-34.0 * t).exp();
        let thud = (TAU * (130.0 - 60.0 * (t / 0.14)) * t).sin();
        let crack = next_noise(&mut rng) * (-70.0 * t).exp();
        let s = (thud * env * 0.75 + crack * 0.45) * 0.78;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_hit_spark() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 15) / 100) as usize;
    let mut rng = 0x7711_8822_9933_AA44_u64;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (-28.0 * t).exp();
        let ping = (TAU * 2380.0 * t).sin() * 0.55 + (TAU * 3840.0 * t).sin() * 0.35;
        let sizzle = next_noise(&mut rng) * (-48.0 * t).exp() * 0.40;
        let s = (ping * env + sizzle) * 0.72;
        frames.push([s, s * 0.95]);
    }
    build_pcm_asset(frames)
}

fn synth_dodge() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 22) / 100) as usize;
    let mut rng = 0x2468_1357_9BDF_0246_u64;
    let mut lp = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let u = t / 0.22;
        let whoosh_env = (u * std::f32::consts::PI).sin();
        let n = next_noise(&mut rng);
        lp = lp * 0.76 + n * 0.24;
        let thump = (TAU * 90.0 * t).sin() * (-24.0 * t).exp() * 0.45;
        let s = (lp * whoosh_env * 0.75 + thump) * 0.70;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_parry() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 28) / 100) as usize;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (1.0 - (-300.0 * t).exp()) * (-11.0 * t).exp();
        let l = env
            * ((TAU * 920.0 * t).sin() * 0.45
                + (TAU * 1480.0 * t).sin() * 0.32
                + (TAU * 2310.0 * t).sin() * 0.18);
        let r = env
            * ((TAU * 932.0 * t).sin() * 0.45
                + (TAU * 1495.0 * t).sin() * 0.32
                + (TAU * 3420.0 * t).sin() * 0.18);
        frames.push([l * 0.75, r * 0.75]);
    }
    build_pcm_asset(frames)
}

fn synth_gather() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 16) / 100) as usize;
    let mut rng = 0x55AA_33CC_11EE_7799_u64;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (-30.0 * t).exp();
        let wood = (TAU * 260.0 * t).sin() * 0.6 + (TAU * 525.0 * t).sin() * 0.28;
        let crack = next_noise(&mut rng) * (-64.0 * t).exp() * 0.35;
        let s = (wood * env + crack) * 0.72;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_craft() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 18) / 100) as usize;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let tap1 = (-45.0 * t).exp() * (TAU * 640.0 * t).sin();
        let tap2 = if t >= 0.06 {
            let dt = t - 0.06;
            (-40.0 * dt).exp() * (TAU * 880.0 * dt).sin()
        } else {
            0.0
        };
        let s = (tap1 + tap2) * 0.60;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_campfire_loop() -> DecodedAudioAsset {
    let len = OXIDE_AUDIO_SAMPLE_RATE as usize; // 1.0s seamless loop
    let mut rng = 0xF1AE_0001_CAFE_9876_u64;
    let mut lp = 0.0_f32;
    let mut pop_env = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let rumble = (TAU * 55.0 * t).sin() * 0.14 + (TAU * 83.0 * t).sin() * 0.08;
        let n = next_noise(&mut rng);
        lp = lp * 0.88 + n * 0.12;
        if n > 0.988 {
            pop_env = 0.55;
        }
        pop_env *= 0.985;
        let crackle = n * pop_env;
        let l = (rumble + lp * 0.45 + crackle * 0.8) * 0.65;
        let r = (rumble + lp * 0.42 - crackle * 0.7) * 0.65;
        frames.push([l, r]);
    }
    build_pcm_asset(frames)
}

fn synth_ambient_bed(kind: AmbientBedKind) -> DecodedAudioAsset {
    let len = OXIDE_AUDIO_SAMPLE_RATE as usize; // 1.0s seamless loop
    let mut rng = 0x3333_7777_AAAA_1111_u64 ^ (kind as u64 + 1);
    let mut lp = 0.0_f32;
    let (base_hz, shimmer_hz, air_mix) = match kind {
        AmbientBedKind::Island => (146.83, 220.0, 0.38),
        AmbientBedKind::Cave => (68.0, 102.0, 0.28),
        AmbientBedKind::Underwater => (92.0, 138.0, 0.50),
    };
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let mod_lfo = 0.7 + 0.3 * (TAU * 1.0 * t).sin();
        let pad = (TAU * base_hz * t).sin() * 0.26 + (TAU * shimmer_hz * t).sin() * 0.14;
        let n = next_noise(&mut rng);
        lp = lp * 0.94 + n * 0.06;
        let s = (pad * mod_lfo + lp * air_mix) * 0.60;
        frames.push([s, s * 0.97]);
    }
    build_pcm_asset(frames)
}

fn synth_creature_call(arch: CreatureArchetype) -> DecodedAudioAsset {
    let (dur_ms, f0, f1, grit) = match arch {
        CreatureArchetype::RedDeer => (450, 320.0, 520.0, 0.18),
        CreatureArchetype::Teuthisan => (500, 480.0, 290.0, 0.35),
        CreatureArchetype::Khaimera => (580, 92.0, 62.0, 0.52),
        CreatureArchetype::Echo => (240, 360.0, 420.0, 0.10),
        CreatureArchetype::Quinn => (240, 210.0, 255.0, 0.12),
    };
    let len = (OXIDE_AUDIO_SAMPLE_RATE as usize * dur_ms) / 1000;
    let dur_s = (dur_ms as f32) / 1000.0;
    let mut rng = 0x89AB_CDEF_0123_4567_u64 ^ (arch as u64 + 1);
    let mut phase = 0.0_f32;
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let u = t / dur_s;
        let env = (1.0 - (-28.0 * t).exp()) * (1.0 - u).powf(0.8);
        let freq = f0 + (f1 - f0) * (u * std::f32::consts::PI).sin();
        phase += TAU * freq / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let harmonic = phase.sin() * 0.65 + (phase * 2.0).sin() * 0.25;
        let breath = next_noise(&mut rng) * grit;
        let s = env * (harmonic + breath) * 0.68;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_ui_click() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 5) / 100) as usize; // 50ms
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let env = (-85.0 * t).exp();
        let freq = 1040.0 - 420.0 * (t / 0.05);
        let s = env * (TAU * freq * t).sin() * 0.62;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

fn synth_ui_craft_complete() -> DecodedAudioAsset {
    let len = ((OXIDE_AUDIO_SAMPLE_RATE * 38) / 100) as usize; // 380ms
    let mut frames = Vec::with_capacity(len);
    for i in 0..len {
        let t = (i as f32) / (OXIDE_AUDIO_SAMPLE_RATE as f32);
        let n1 = (1.0 - (-120.0 * t).exp()) * (-9.0 * t).exp() * (TAU * 523.25 * t).sin();
        let n2 = if t >= 0.09 {
            let dt = t - 0.09;
            (1.0 - (-120.0 * dt).exp()) * (-7.5 * dt).exp() * (TAU * 783.99 * dt).sin()
        } else {
            0.0
        };
        let s = (n1 * 0.55 + n2 * 0.65) * 0.72;
        frames.push([s, s]);
    }
    build_pcm_asset(frames)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_abs(frames: &[[f32; 2]]) -> f32 {
        frames
            .iter()
            .fold(0.0_f32, |acc, f| acc.max(f[0].abs()).max(f[1].abs()))
    }

    #[test]
    fn loads_audio_index_and_caches_real_wavs_when_present() {
        let Some(archive_dir) = find_audio_archive_dir() else {
            // Archive may be omitted in minimal CI environments; verify helper returns None cleanly.
            return;
        };

        let engine = OxideAudioEngine::headless(Some(&archive_dir), false);
        let stats = engine.stats();
        assert_eq!(stats.backend, AudioOutputBackend::HeadlessVirtual);
        assert_eq!(stats.index_wave_count, 612);
        assert_eq!(stats.index_cue_count, 85);
        assert!(
            stats.cached_real_clip_count >= 25,
            "expected >= 25 decoded MST WAV clips cached, got {}",
            stats.cached_real_clip_count
        );
        assert_eq!(
            stats.procedural_clip_count, 0,
            "all core MST clips should load from real WAVs when archive is present"
        );

        let index = engine.index().expect("MstAudioIndex must be populated");
        assert_eq!(index.schema, "foreplay.mst_audio/1");
        assert!(index.resolve_cue("SC_Deer_Call1").is_some());
        assert!(index.resolve_wave("Sound_MonsterGrowl_Long").is_some());
        assert!(index.resolve_wave("Fire01").is_some());

        // Trigger dynamic wave load & verify cache deduplication (count grows by 1, not 2).
        let before = engine.stats().cached_real_clip_count;
        assert!(engine.play_wave_by_name("Hitmarker_Sound", 0.5));
        let after_first = engine.stats().cached_real_clip_count;
        assert!(engine.play_wave_by_name("Hitmarker_Sound", 0.5));
        let after_second = engine.stats().cached_real_clip_count;
        assert_eq!(after_first, after_second);
        assert!(after_first <= before + 1);

        // Verify real WAV playback produces finite, non-zero stereo frames and routes through CpalAudioDriver.
        assert!(engine.play(OxideAudioEvent::WeaponFire(WeaponKind::Pistol)));
        assert!(engine.play(OxideAudioEvent::CreatureCall(CreatureArchetype::RedDeer)));
        let pushed = engine.pump_to_driver(512);
        assert_eq!(pushed, 512);
        let pumped = engine.driver().pump_virtual(512);
        assert_eq!(pumped.len(), 512);
        assert!(pumped.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
        assert!(
            peak_abs(&pumped) > 0.001,
            "expected audible PCM from real WAVs"
        );
    }

    #[test]
    fn fallback_synthesis_works_when_archive_absent() {
        let missing = Path::new("/nonexistent/oxide_mst_audio_archive_absent");
        let engine = OxideAudioEngine::headless(Some(missing), false);
        let stats = engine.stats();
        assert_eq!(stats.backend, AudioOutputBackend::HeadlessVirtual);
        assert_eq!(stats.index_wave_count, 0);
        assert_eq!(stats.cached_real_clip_count, 0);
        assert!(
            stats.procedural_clip_count >= 20,
            "expected procedural fallback clips when archive absent, got {}",
            stats.procedural_clip_count
        );

        let all_events: Vec<OxideAudioEvent> = SurfaceKind::ALL
            .into_iter()
            .map(OxideAudioEvent::Footstep)
            .chain([
                OxideAudioEvent::MeleeSwing,
                OxideAudioEvent::WeaponFire(WeaponKind::Pistol),
                OxideAudioEvent::WeaponFire(WeaponKind::Rifle),
                OxideAudioEvent::WeaponFire(WeaponKind::Shotgun),
                OxideAudioEvent::WeaponFire(WeaponKind::Bow),
                OxideAudioEvent::BowRelease,
                OxideAudioEvent::HitImpact,
                OxideAudioEvent::HitSpark,
                OxideAudioEvent::Dodge,
                OxideAudioEvent::Parry,
                OxideAudioEvent::Gather,
                OxideAudioEvent::Craft,
                OxideAudioEvent::CampfireLoop,
                OxideAudioEvent::Ambient,
                OxideAudioEvent::UiClick,
                OxideAudioEvent::UiCraftComplete,
            ])
            .chain(
                CreatureArchetype::ALL
                    .into_iter()
                    .map(OxideAudioEvent::CreatureCall),
            )
            .collect();

        for event in all_events {
            let eng = OxideAudioEngine::headless(None, false);
            assert!(
                eng.play(event),
                "event {event:?} should trigger in fallback mode"
            );
            let mut frames = vec![[0.0_f32; 2]; 1024];
            eng.mix_frames(&mut frames);
            let peak = peak_abs(&frames);
            assert!(
                peak > 0.002 && peak <= 1.0,
                "fallback PCM for {event:?} produced invalid peak {peak}"
            );
            assert!(frames.iter().all(|f| f[0].is_finite() && f[1].is_finite()));
        }
    }

    #[test]
    fn muted_suppression_and_event_cooldowns_are_enforced() {
        // 1. Muted engine suppresses triggers and outputs exact zero silence.
        let engine = OxideAudioEngine::headless(None, true);
        assert!(engine.is_muted());
        assert!(!engine.play(OxideAudioEvent::WeaponFire(WeaponKind::Rifle)));
        assert!(!engine.play(OxideAudioEvent::UiClick));
        assert_eq!(engine.stats().active_voices, 0);
        assert_eq!(engine.stats().suppressed_mute_count, 2);

        let mut silence = vec![[1.0_f32; 2]; 512];
        engine.mix_frames(&mut silence);
        assert!(
            silence.iter().all(|f| f[0] == 0.0 && f[1] == 0.0),
            "muted mix_frames must zero output buffer"
        );

        // 2. Unmuting enables playback; muting mid-playback immediately silences & clears ringbuffer.
        engine.set_muted(false);
        assert!(engine.play(OxideAudioEvent::Parry));
        assert!(engine.stats().active_voices > 0);
        let mut live_buf = vec![[0.0_f32; 2]; 256];
        engine.mix_frames(&mut live_buf);
        assert!(peak_abs(&live_buf) > 0.01);

        let pushed = engine.pump_to_driver(256);
        assert_eq!(pushed, 256);
        engine.set_muted(true);
        assert_eq!(engine.driver().ring_buffer().available_read(), 0);
        engine.mix_frames(&mut live_buf);
        assert_eq!(peak_abs(&live_buf), 0.0);

        // 3. Cooldown enforcement: back-to-back same-category events are suppressed until clock advances.
        engine.set_muted(false);
        assert!(engine.play(OxideAudioEvent::HitImpact));
        assert!(
            !engine.play(OxideAudioEvent::HitImpact),
            "immediate repeat HitImpact must be blocked by cooldown"
        );
        assert_eq!(engine.stats().suppressed_cooldown_count, 1);

        // Distinct category / distinct archetype triggers freely.
        assert!(engine.play(OxideAudioEvent::CreatureCall(CreatureArchetype::RedDeer)));
        assert!(!engine.play(OxideAudioEvent::CreatureCall(CreatureArchetype::RedDeer)));
        assert!(engine.play(OxideAudioEvent::CreatureCall(CreatureArchetype::Khaimera)));

        // Advance past HitImpact cooldown (0.07s) via deterministic step(dt).
        engine.step(0.10);
        assert!(engine.play(OxideAudioEvent::HitImpact));

        // 4. Footstep cooldown + subtle pitch jitter check.
        assert!(engine.play(OxideAudioEvent::Footstep(SurfaceKind::Grass)));
        assert!(!engine.play(OxideAudioEvent::Footstep(SurfaceKind::Rock)));
        let p1 = {
            let guard = engine.mixer.lock().unwrap();
            guard.last_pitch
        };
        assert!((0.94..=1.06).contains(&p1));
        engine.step(0.25);
        assert!(engine.play(OxideAudioEvent::Footstep(SurfaceKind::Rock)));
        let p2 = {
            let guard = engine.mixer.lock().unwrap();
            guard.last_pitch
        };
        assert!((0.94..=1.06).contains(&p2));
        assert_ne!(
            p1, p2,
            "successive footsteps should vary subtle pitch jitter"
        );
    }

    #[test]
    fn spatial_pan_and_looping_beds_behave_cleanly() {
        let engine = OxideAudioEngine::headless(None, false);

        // Source strictly to the listener's right (+X) should be louder in right channel.
        assert!(engine.play_spatial(
            OxideAudioEvent::HitSpark,
            [0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            20.0,
        ));
        let mut buf = vec![[0.0_f32; 2]; 512];
        engine.mix_frames(&mut buf);
        let energy_l: f32 = buf.iter().map(|f| f[0] * f[0]).sum();
        let energy_r: f32 = buf.iter().map(|f| f[1] * f[1]).sum();
        assert!(
            energy_r > energy_l,
            "right-panned source must have higher right energy"
        );

        // Out-of-range spatial trigger returns false.
        engine.step(0.5);
        assert!(!engine.play_spatial(
            OxideAudioEvent::HitSpark,
            [0.0, 0.0, 0.0],
            [50.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            20.0,
        ));
        // The simulation step advances cooldowns. Mixed samples finish the one-shot.
        let mut tail = vec![[0.0_f32; 2]; (OXIDE_AUDIO_SAMPLE_RATE / 2) as usize];
        engine.mix_frames(&mut tail);
        assert_eq!(engine.stats().active_voices, 0);

        // Looping campfire + ambient beds remain active across long spans without voice stacking.
        engine.set_campfire_loop(true, 1.0);
        engine.set_ambient_bed(AmbientBedKind::Cave, true, 1.0);
        assert_eq!(engine.stats().active_voices, 2);
        engine.step(1.0);
        assert!(engine.play(OxideAudioEvent::CampfireLoop));
        assert_eq!(engine.stats().active_voices, 2);

        let mut loop_buf = vec![[0.0_f32; 2]; 1024];
        engine.mix_frames(&mut loop_buf);
        assert!(peak_abs(&loop_buf) > 0.005);

        engine.set_campfire_loop(false, 0.0);
        engine.set_ambient_bed(AmbientBedKind::Cave, false, 0.0);
        assert_eq!(engine.stats().active_voices, 0);
    }
}
