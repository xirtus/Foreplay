// SPDX-License-Identifier: GPL-3.0-only
//! Polyphonic stereo WAV audio engine for the Voyager FPS port (`voyager_fps`).
//!
//! Loads extracted Voyager `.wav` cues from `audio/waves/` via
//! [`foreplay_audio::decode_audio_bytes`] and mixes up to 16 simultaneous stereo
//! voices resampled to the active output rate via linear interpolation, feeding
//! [`foreplay_audio::CpalAudioDriver`] on a low-latency background thread when a
//! live hardware audio device is enabled.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use foreplay_audio::{CpalAudioDriver, DecodedAudioAsset, decode_audio_bytes};
use foreplay_fps::voyager_port::VoyagerWeaponArchetype;

/// Maximum simultaneous polyphonic voices in [`VoyagerAudioEngine`].
#[allow(dead_code)]
pub const VOYAGER_AUDIO_MAX_VOICES: usize = 16;

const DEFAULT_DEVICE_SAMPLE_RATE: u32 = 48_000;
const MIXER_TARGET_LEAD_FRAMES: usize = 1_536;
const MIXER_CHUNK_FRAMES: usize = 256;
const MIXER_POLL_INTERVAL_MS: u64 = 4;
const MAX_WAV_BYTES: u64 = 32 * 1024 * 1024;
const CUE_COUNTER_SLOTS: usize = 32;

/// Discrete gameplay and UI audio cues emitted by Voyager FPS.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VoyagerAudioCue {
    Fire(VoyagerWeaponArchetype),
    DryFire(VoyagerWeaponArchetype),
    ReloadStart(VoyagerWeaponArchetype),
    ReloadFinish(VoyagerWeaponArchetype),
    Equip,
    Footstep { sprinting: bool },
    ImpactMetal,
    ImpactFlesh,
    Explosion,
    Pickup,
    UiClick,
}

#[derive(Clone, Copy, Debug, Default)]
struct Voice {
    active: bool,
    clip_index: usize,
    frame_pos: f64,
    gain: f32,
    pitch: f64,
    born_seq: u64,
}

#[derive(Debug, Default)]
struct CueClipTable {
    fire_carbine: Vec<usize>,
    fire_smg: Vec<usize>,
    fire_pistol: Vec<usize>,
    fire_shotgun: Vec<usize>,
    fire_sniper: Vec<usize>,
    fire_flame: Vec<usize>,
    fire_electric: Vec<usize>,
    fire_plasma: Vec<usize>,
    fire_launcher: Vec<usize>,
    fire_minigun: Vec<usize>,
    dryfire_shotgun: Vec<usize>,
    dryfire_default: Vec<usize>,
    reload_start_pistol: Vec<usize>,
    reload_start_shotgun: Vec<usize>,
    reload_start_rifle: Vec<usize>,
    reload_start_heavy: Vec<usize>,
    reload_finish_pistol: Vec<usize>,
    reload_finish_shotgun: Vec<usize>,
    reload_finish_rifle: Vec<usize>,
    reload_finish_ready: Vec<usize>,
    equip: Vec<usize>,
    footstep_walk: Vec<usize>,
    footstep_sprint: Vec<usize>,
    impact_metal: Vec<usize>,
    impact_flesh: Vec<usize>,
    explosion: Vec<usize>,
    pickup: Vec<usize>,
    ui_click: Vec<usize>,
}

#[derive(Debug)]
struct CueBank {
    clips: Vec<DecodedAudioAsset>,
    table: CueClipTable,
}

impl CueBank {
    fn load(archive_dir: Option<&Path>) -> Self {
        let Some(dir) = archive_dir.and_then(resolve_waves_dir) else {
            return Self {
                clips: Vec::new(),
                table: CueClipTable::default(),
            };
        };

        let mut clips = Vec::new();
        let mut loaded_by_name: HashMap<&'static str, usize> = HashMap::new();
        let mut load_list = |names: &[&'static str]| -> Vec<usize> {
            let mut indices = Vec::with_capacity(names.len());
            for &name in names {
                if let Some(&idx) = loaded_by_name.get(name) {
                    indices.push(idx);
                    continue;
                }
                if let Some(asset) = load_wav_file(&dir.join(name)) {
                    let idx = clips.len();
                    clips.push(asset);
                    loaded_by_name.insert(name, idx);
                    indices.push(idx);
                }
            }
            indices
        };

        let mut table = CueClipTable {
            fire_carbine: load_list(&[
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_Weapons_Rifle_Noise-Exterior-Close_01.wav",
                "Demo__Audio__Lyra__Rifle__wav__sw_Weapons_Rifle_Noise-Exterior-Close_02.wav",
                "Demo__Audio__Lyra__Rifle__wav__sw_Weapons_Rifle_Noise-Exterior-Close_03.wav",
            ]),
            fire_smg: load_list(&[
                "Demo__Audio__Lyra__Rifle2__wav__sw_Weapons_Rifle2_Noise-Interior-Close_01.wav",
                "Demo__Audio__Lyra__Rifle2__wav__sw_Weapons_Rifle2_Noise-Interior-Close_02.wav",
                "Demo__Audio__Lyra__Rifle2__wav__sw_Weapons_Rifle2_Noise-Interior-Close_03.wav",
            ]),
            fire_pistol: load_list(&[
                "Demo__Audio__Lyra__Pistol__wav__sw_Weapons_Pistol_Noise-Interior-Close_01.wav",
            ]),
            fire_shotgun: load_list(&[
                "Demo__Audio__Lyra__Shotgun__wav__sw_Weapons_Shotgun_Noise-Interior-Close_01.wav",
                "Demo__Audio__Lyra__Shotgun__wav__sw_Weapons_Shotgun_Noise-Interior-Close_02.wav",
                "Demo__Audio__Weapons__Shotgun__sw_ShotgunFire.wav",
            ]),
            fire_sniper: load_list(&[
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_SniperRifleShoot.wav",
            ]),
            fire_flame: load_list(&[
                "Demo__Audio__Weapons__FlameThrower__wav__sw_FlameThrower.wav",
            ]),
            fire_electric: load_list(&[
                "Demo__Audio__Weapons__ElectricGun__wav__sw_ElectricGun.wav",
            ]),
            fire_plasma: load_list(&[
                "Demo__Audio__Weapons__PlasmaRifle__wav__sw_Wep_Launcher_Shoot_3D_01.wav",
                "Demo__Audio__Weapons__PlasmaRifle__wav__sw_Wep_Launcher_Shoot_3D_02.wav",
            ]),
            fire_launcher: load_list(&[
                "Demo__Audio__Weapons__PlasmaRifle__wav__sw_Wep_Launcher_Shoot_3D_03.wav",
                "Demo__Audio__Weapons__PlasmaRifle__wav__sw_Wep_Launcher_Shoot_3D_04.wav",
            ]),
            fire_minigun: load_list(&[
                "Demo__Audio__Other__wav__sw_MinigunLoop.wav",
                "Demo__Audio__Other__wav__sw_MinigunStart.wav",
            ]),
            dryfire_shotgun: load_list(&[
                "Demo__Audio__Lyra__Shotgun__wav__sw_Weapons_Shotgun_DryFire_01.wav",
            ]),
            dryfire_default: load_list(&[
                "Demo__Audio__Other__wav__sw_Wep_Launcher_Dryfire_01.wav",
                "Demo__Audio__Other__wav__sw_Wep_Launcher_Dryfire_02.wav",
                "Demo__Audio__Other__wav__sw_Wep_Launcher_Dryfire_03.wav",
            ]),
            reload_start_pistol: load_list(&[
                "Demo__Audio__Lyra__Pistol__wav__sw_Weapons_Pistol_ClipOut_01.wav",
            ]),
            reload_start_shotgun: load_list(&[
                "Demo__Audio__Lyra__Shotgun__wav__sw_Weapons_Shotgun_ClipOut_01.wav",
            ]),
            reload_start_rifle: load_list(&[
                "Demo__Audio__Lyra__Rifle__wav__sw_Weapons_Rifle_ClipOut_01.wav",
            ]),
            reload_start_heavy: load_list(&[
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_Wep_Reload_AR.wav",
            ]),
            reload_finish_pistol: load_list(&[
                "Demo__Audio__Lyra__Pistol__wav__sw_Weapons_Pistol_ClipIn_01.wav",
            ]),
            reload_finish_shotgun: load_list(&[
                "Demo__Audio__Lyra__Shotgun__wav__sw_Weapons_Shotgun_ClipIn_01.wav",
            ]),
            reload_finish_rifle: load_list(&[
                "Demo__Audio__Lyra__Rifle__wav__sw_Weapons_Rifle_ClipIn_01.wav",
            ]),
            reload_finish_ready: load_list(&[
                "Demo__Audio__Weapons__WeaponReady__sw_WeaponReady.wav",
                "Demo__Audio__Weapons__WeaponReady__sw_WeaponReady2.wav",
            ]),
            equip: load_list(&[
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_Wep_AR_Equip_01.wav",
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_Wep_AR_Equip_02.wav",
                "Demo__Audio__Weapons__AssaultRifle__wav__sw_Wep_AR_Equip_03.wav",
                "Demo__Audio__Weapons__WeaponReady__sw_WeaponReady.wav",
            ]),
            footstep_walk: load_list(&[
                "Demo__Audio__Footsteps__wav__sw_FS_Grass_01.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Grass_02.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Grass_03.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Grass_04.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Grass_05.wav",
            ]),
            footstep_sprint: load_list(&[
                "Demo__Audio__Footsteps__wav__sw_FS_Tile_01.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Tile_02.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Tile_03.wav",
                "Demo__Audio__Footsteps__wav__sw_FS_Tile_04.wav",
            ]),
            impact_metal: load_list(&[
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Mtl_01.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Mtl_02.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Mtl_03.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Mtl_04.wav",
            ]),
            impact_flesh: load_list(&[
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Flesh_01.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Flesh_02.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Flesh_03.wav",
                "Demo__Audio__Impacts__wav__sw_Impt_AK_Flesh_04.wav",
            ]),
            explosion: load_list(&[
                "Demo__Audio__Other__wav__sw_Explosion01.wav",
                "Demo__Audio__Other__wav__sw_Explosion02.wav",
            ]),
            pickup: load_list(&[
                "Demo__Audio__Pickups__wav__sw_Pickup_Ammo.wav",
                "Demo__Audio__Pickups__wav__sw_Pickup_Health.wav",
                "Demo__Audio__Pickups__wav__sw_Lyra_PickUpWeapon_01.wav",
                "Demo__Audio__Lyra__SFX__wav__sw_Lyra_BasePickup_01.wav",
            ]),
            ui_click: load_list(&[
                "Demo__Audio__UI__wav__New__sw_Click_on_Button.wav",
                "Demo__Audio__UI__wav__sw_UI_Select.wav",
            ]),
        };

        // Ensure fallback bindings when an optional subset of archive WAVs is missing.
        fill_if_empty(&mut table.fire_smg, &table.fire_carbine);
        fill_if_empty(&mut table.fire_pistol, &table.fire_carbine);
        fill_if_empty(&mut table.fire_shotgun, &table.fire_carbine);
        fill_if_empty(&mut table.fire_sniper, &table.fire_carbine);
        fill_if_empty(&mut table.fire_flame, &table.fire_carbine);
        fill_if_empty(&mut table.fire_electric, &table.fire_plasma);
        fill_if_empty(&mut table.fire_launcher, &table.fire_plasma);
        fill_if_empty(&mut table.fire_minigun, &table.fire_carbine);
        fill_if_empty(&mut table.dryfire_shotgun, &table.dryfire_default);
        fill_if_empty(&mut table.dryfire_default, &table.dryfire_shotgun);
        fill_if_empty(&mut table.reload_start_pistol, &table.reload_start_rifle);
        fill_if_empty(&mut table.reload_start_shotgun, &table.reload_start_rifle);
        fill_if_empty(&mut table.reload_start_heavy, &table.reload_start_rifle);
        fill_if_empty(&mut table.reload_finish_pistol, &table.reload_finish_rifle);
        fill_if_empty(&mut table.reload_finish_shotgun, &table.reload_finish_rifle);
        fill_if_empty(&mut table.reload_finish_ready, &table.reload_finish_rifle);
        fill_if_empty(&mut table.footstep_sprint, &table.footstep_walk);
        fill_if_empty(&mut table.footstep_walk, &table.footstep_sprint);

        Self { clips, table }
    }

    fn resolve_cue(&self, cue: VoyagerAudioCue) -> (&[usize], usize, f64, f64, f32) {
        match cue {
            VoyagerAudioCue::Fire(arch) => {
                let (slot_idx, nominal_pitch, list) = match arch {
                    VoyagerWeaponArchetype::Carbine => (0, 1.00, &self.table.fire_carbine),
                    VoyagerWeaponArchetype::Smg => (1, 1.05, &self.table.fire_smg),
                    VoyagerWeaponArchetype::Sidearm => (2, 1.00, &self.table.fire_pistol),
                    VoyagerWeaponArchetype::BlastPistol => (3, 1.08, &self.table.fire_pistol),
                    VoyagerWeaponArchetype::Shotgun => (4, 1.00, &self.table.fire_shotgun),
                    VoyagerWeaponArchetype::SniperRifle => (5, 1.00, &self.table.fire_sniper),
                    VoyagerWeaponArchetype::MarksmanRifle => (6, 1.10, &self.table.fire_sniper),
                    VoyagerWeaponArchetype::FlameThrower => (7, 1.00, &self.table.fire_flame),
                    VoyagerWeaponArchetype::ElectricGun => (8, 1.00, &self.table.fire_electric),
                    VoyagerWeaponArchetype::PlasmaRifle => (9, 1.00, &self.table.fire_plasma),
                    VoyagerWeaponArchetype::PlasmaVehicleWeapon => {
                        (10, 0.88, &self.table.fire_plasma)
                    }
                    VoyagerWeaponArchetype::Launcher => (11, 0.90, &self.table.fire_launcher),
                    VoyagerWeaponArchetype::HeavyMachineGun => (12, 1.00, &self.table.fire_minigun),
                    VoyagerWeaponArchetype::MountedGun => (13, 0.86, &self.table.fire_minigun),
                };
                (list.as_slice(), slot_idx, nominal_pitch, 0.04, 1.0)
            }
            VoyagerAudioCue::DryFire(arch) => {
                let list = match arch {
                    VoyagerWeaponArchetype::Shotgun => &self.table.dryfire_shotgun,
                    _ => &self.table.dryfire_default,
                };
                (list.as_slice(), 14, 1.00, 0.02, 1.0)
            }
            VoyagerAudioCue::ReloadStart(arch) => {
                let list = match arch {
                    VoyagerWeaponArchetype::Sidearm | VoyagerWeaponArchetype::BlastPistol => {
                        &self.table.reload_start_pistol
                    }
                    VoyagerWeaponArchetype::Shotgun => &self.table.reload_start_shotgun,
                    VoyagerWeaponArchetype::Carbine
                    | VoyagerWeaponArchetype::Smg
                    | VoyagerWeaponArchetype::MarksmanRifle
                    | VoyagerWeaponArchetype::SniperRifle => &self.table.reload_start_rifle,
                    VoyagerWeaponArchetype::ElectricGun
                    | VoyagerWeaponArchetype::FlameThrower
                    | VoyagerWeaponArchetype::HeavyMachineGun
                    | VoyagerWeaponArchetype::Launcher
                    | VoyagerWeaponArchetype::PlasmaRifle
                    | VoyagerWeaponArchetype::PlasmaVehicleWeapon
                    | VoyagerWeaponArchetype::MountedGun => &self.table.reload_start_heavy,
                };
                (list.as_slice(), 15, 1.00, 0.02, 1.0)
            }
            VoyagerAudioCue::ReloadFinish(arch) => {
                let list = match arch {
                    VoyagerWeaponArchetype::Sidearm | VoyagerWeaponArchetype::BlastPistol => {
                        &self.table.reload_finish_pistol
                    }
                    VoyagerWeaponArchetype::Shotgun => &self.table.reload_finish_shotgun,
                    VoyagerWeaponArchetype::Carbine
                    | VoyagerWeaponArchetype::Smg
                    | VoyagerWeaponArchetype::MarksmanRifle
                    | VoyagerWeaponArchetype::SniperRifle => &self.table.reload_finish_rifle,
                    VoyagerWeaponArchetype::ElectricGun
                    | VoyagerWeaponArchetype::FlameThrower
                    | VoyagerWeaponArchetype::HeavyMachineGun
                    | VoyagerWeaponArchetype::Launcher
                    | VoyagerWeaponArchetype::PlasmaRifle
                    | VoyagerWeaponArchetype::PlasmaVehicleWeapon
                    | VoyagerWeaponArchetype::MountedGun => &self.table.reload_finish_ready,
                };
                (list.as_slice(), 16, 1.00, 0.02, 1.0)
            }
            VoyagerAudioCue::Equip => (self.table.equip.as_slice(), 17, 1.00, 0.02, 1.0),
            VoyagerAudioCue::Footstep { sprinting } => {
                if sprinting {
                    (self.table.footstep_sprint.as_slice(), 18, 1.08, 0.06, 1.15)
                } else {
                    (self.table.footstep_walk.as_slice(), 19, 0.99, 0.06, 1.0)
                }
            }
            VoyagerAudioCue::ImpactMetal => {
                (self.table.impact_metal.as_slice(), 20, 1.00, 0.06, 1.0)
            }
            VoyagerAudioCue::ImpactFlesh => {
                (self.table.impact_flesh.as_slice(), 21, 1.00, 0.06, 1.0)
            }
            VoyagerAudioCue::Explosion => (self.table.explosion.as_slice(), 22, 1.00, 0.05, 1.0),
            VoyagerAudioCue::Pickup => (self.table.pickup.as_slice(), 23, 1.00, 0.02, 1.0),
            VoyagerAudioCue::UiClick => (self.table.ui_click.as_slice(), 24, 1.00, 0.00, 1.0),
        }
    }
}

#[derive(Debug)]
struct MixerState {
    bank: CueBank,
    device_sample_rate: u32,
    master_gain: f32,
    voices: [Voice; VOYAGER_AUDIO_MAX_VOICES],
    sequence: u64,
    rng_state: u32,
    cue_counters: [usize; CUE_COUNTER_SLOTS],
}

impl MixerState {
    fn new(bank: CueBank, device_sample_rate: u32) -> Self {
        Self {
            bank,
            device_sample_rate: device_sample_rate.max(8_000),
            master_gain: 1.0,
            voices: [Voice::default(); VOYAGER_AUDIO_MAX_VOICES],
            sequence: 0,
            rng_state: 0x9E37_79B9,
            cue_counters: [0; CUE_COUNTER_SLOTS],
        }
    }

    fn next_unit_rand(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = if x == 0 { 0x6D2B_79F5 } else { x };
        f64::from(self.rng_state >> 8) * (1.0 / 16_777_216.0)
    }

    fn enqueue(&mut self, cue: VoyagerAudioCue, gain: f32) {
        if !gain.is_finite() || gain <= 0.0 {
            return;
        }
        let sanitized_gain = gain.clamp(0.0, 2.0);
        let (candidates, counter_slot, nominal_pitch, pitch_jitter, cue_gain_scale) =
            self.bank.resolve_cue(cue);
        if candidates.is_empty() {
            return;
        }

        let slot_idx = counter_slot % CUE_COUNTER_SLOTS;
        let pick_idx = self.cue_counters[slot_idx] % candidates.len();
        self.cue_counters[slot_idx] = self.cue_counters[slot_idx].wrapping_add(1);
        let clip_index = candidates[pick_idx];
        if clip_index >= self.bank.clips.len() {
            return;
        }

        let jitter = if pitch_jitter > 0.0 {
            let signed = self.next_unit_rand() * 2.0 - 1.0;
            1.0 + signed * pitch_jitter
        } else {
            1.0
        };
        let pitch = (nominal_pitch * jitter).clamp(0.25, 4.0);
        let voice_gain = (sanitized_gain * cue_gain_scale).clamp(0.0, 2.0);

        self.sequence = self.sequence.wrapping_add(1).max(1);
        let born_seq = self.sequence;

        let slot = if let Some(free) = self.voices.iter_mut().find(|v| !v.active) {
            free
        } else {
            self.voices
                .iter_mut()
                .min_by_key(|v| v.born_seq)
                .expect("voice pool is non-empty")
        };

        *slot = Voice {
            active: true,
            clip_index,
            frame_pos: 0.0,
            gain: voice_gain,
            pitch,
            born_seq,
        };
    }

    fn mix_frame(&mut self) -> [f32; 2] {
        let rate = self.device_sample_rate;
        if rate == 0 || self.bank.clips.is_empty() {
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
            let [l, r] = sample_voice_linear(clip, voice, rate);
            acc_l += l;
            acc_r += r;
        }

        let master = if self.master_gain.is_finite() {
            self.master_gain.clamp(0.0, 2.0)
        } else {
            0.0
        };
        [soft_limit(acc_l * master), soft_limit(acc_r * master)]
    }

    fn mix_frames(&mut self, out: &mut [[f32; 2]]) {
        for frame in out.iter_mut() {
            *frame = self.mix_frame();
        }
    }

    fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| v.active).count()
    }
}

/// Polyphonic 16-voice stereo audio engine for Voyager FPS gameplay cues.
pub struct VoyagerAudioEngine {
    mixer: Arc<Mutex<MixerState>>,
    loaded_clips: usize,
    sample_rate: u32,
    driver: Option<CpalAudioDriver>,
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl VoyagerAudioEngine {
    /// Initialize the Voyager audio engine, loading extracted WAV cues from `archive_dir`
    /// if present and optionally starting [`CpalAudioDriver`] hardware playback.
    ///
    /// When `headless == true` or no OS audio output device is available, hardware audio
    /// initialization is skipped gracefully while loaded clips and headless mixing remain active.
    #[must_use]
    pub fn new(archive_dir: Option<&Path>, headless: bool) -> Self {
        let bank = CueBank::load(archive_dir);
        let loaded_clips = bank.clips.len();

        let driver = if headless {
            None
        } else {
            let candidate = CpalAudioDriver::try_start_default_output(DEFAULT_DEVICE_SAMPLE_RATE);
            if candidate.is_hardware() {
                Some(candidate)
            } else {
                None
            }
        };

        let sample_rate = driver
            .as_ref()
            .map_or(DEFAULT_DEVICE_SAMPLE_RATE, |d| d.sample_rate().max(8_000));

        let mixer = Arc::new(Mutex::new(MixerState::new(bank, sample_rate)));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let worker = driver.as_ref().and_then(|drv| {
            let ring = Arc::clone(drv.ring_buffer());
            let mixer_ref = Arc::clone(&mixer);
            let stop_ref = Arc::clone(&stop_flag);
            std::thread::Builder::new()
                .name("voyager-audio-mixer".to_string())
                .spawn(move || {
                    let mut chunk = [[0.0_f32; 2]; MIXER_CHUNK_FRAMES];
                    while !stop_ref.load(Ordering::Acquire) {
                        let avail_read = ring.available_read();
                        let avail_write = ring.available_write();
                        let mut remaining = MIXER_TARGET_LEAD_FRAMES
                            .saturating_sub(avail_read)
                            .min(avail_write);

                        while remaining > 0 && !stop_ref.load(Ordering::Acquire) {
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
        });

        Self {
            mixer,
            loaded_clips,
            sample_rate,
            driver,
            stop_flag,
            worker,
        }
    }

    /// Trigger a Voyager gameplay or UI cue into the 16-voice polyphonic mixer.
    pub fn play(&self, cue: VoyagerAudioCue, gain: f32) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.enqueue(cue, gain);
    }

    /// Number of real WAV assets decoded and ready in the clip bank.
    #[must_use]
    pub fn loaded_clip_count(&self) -> usize {
        self.loaded_clips
    }

    /// Number of currently playing voices in the 16-voice polyphonic pool.
    #[must_use]
    pub fn active_voices(&self) -> usize {
        let guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.active_voices()
    }

    /// Output sample rate in Hz used for resampling and mixing.
    #[allow(dead_code)]
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns `true` when running without a live hardware audio device.
    #[allow(dead_code)]
    #[must_use]
    pub const fn is_headless(&self) -> bool {
        self.driver.is_none()
    }

    /// Set the master output gain scalar (clamped to `[0.0, 2.0]`).
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    /// Useful for headless rendering and deterministic audio verification.
    #[allow(dead_code)]
    pub fn mix_frames(&self, out: &mut [[f32; 2]]) {
        let mut guard = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.mix_frames(out);
    }
}

impl Drop for VoyagerAudioEngine {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl std::fmt::Debug for VoyagerAudioEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoyagerAudioEngine")
            .field("loaded_clips", &self.loaded_clips)
            .field("active_voices", &self.active_voices())
            .field("sample_rate", &self.sample_rate)
            .field("headless", &self.driver.is_none())
            .finish()
    }
}

fn resolve_waves_dir(archive_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        archive_dir.join("audio/waves"),
        archive_dir.join("waves"),
        archive_dir.to_path_buf(),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

fn load_wav_file(path: &Path) -> Option<DecodedAudioAsset> {
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_WAV_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let decoded = decode_audio_bytes(&bytes, Some("wav")).ok()?;
    if decoded.frames.is_empty() || decoded.sample_rate == 0 {
        return None;
    }
    Some(decoded)
}

fn fill_if_empty(target: &mut Vec<usize>, fallback: &[usize]) {
    if target.is_empty() && !fallback.is_empty() {
        target.extend_from_slice(fallback);
    }
}

#[inline]
fn sample_voice_linear(clip: &DecodedAudioAsset, voice: &mut Voice, device_rate: u32) -> [f32; 2] {
    if !voice.active || clip.frames.is_empty() || device_rate == 0 {
        voice.active = false;
        return [0.0, 0.0];
    }

    let idx = voice.frame_pos as usize;
    if idx >= clip.frames.len() {
        voice.active = false;
        return [0.0, 0.0];
    }

    let a = clip.frames[idx];
    let b = clip.frames.get(idx + 1).copied().unwrap_or([0.0, 0.0]);
    let frac = (voice.frame_pos - idx as f64) as f32;

    let src_rate = f64::from(clip.sample_rate.max(8_000));
    let pitch = if voice.pitch.is_finite() && voice.pitch > 0.0 {
        voice.pitch
    } else {
        1.0
    };
    let step = (src_rate * pitch) / f64::from(device_rate);
    voice.frame_pos += if step.is_finite() && step > 0.0 {
        step
    } else {
        1.0
    };
    if voice.frame_pos >= clip.frames.len() as f64 {
        voice.active = false;
    }

    [
        voice.gain * (a[0] + (b[0] - a[0]) * frac),
        voice.gain * (a[1] + (b[1] - a[1]) * frac),
    ]
}

#[inline]
fn soft_limit(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    let abs = sample.abs();
    let limited = if abs > 0.90 {
        sample.signum() * (0.90 + 0.10 * ((abs - 0.90) * 10.0).tanh())
    } else {
        sample
    };
    limited.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_voyager_archive_dir() -> Option<PathBuf> {
        let candidates = [
            PathBuf::from("port_mounts/port-archives/voyager-fps"),
            PathBuf::from("../port_mounts/port-archives/voyager-fps"),
            PathBuf::from("../../port_mounts/port-archives/voyager-fps"),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/voyager-fps"),
        ];
        candidates
            .into_iter()
            .find(|p| p.join("audio/waves").is_dir())
    }

    #[test]
    fn headless_without_archive_gracefully_noops() {
        let engine = VoyagerAudioEngine::new(None, true);
        assert!(engine.is_headless());
        assert_eq!(engine.loaded_clip_count(), 0);
        assert_eq!(engine.active_voices(), 0);

        engine.play(VoyagerAudioCue::Fire(VoyagerWeaponArchetype::Carbine), 0.9);
        engine.play(VoyagerAudioCue::Footstep { sprinting: true }, 0.7);
        engine.play(VoyagerAudioCue::UiClick, 0.5);
        assert_eq!(engine.active_voices(), 0);

        let mut buf = vec![[1.0_f32; 2]; 128];
        engine.mix_frames(&mut buf);
        assert!(buf.iter().all(|f| *f == [0.0, 0.0]));
    }

    #[test]
    fn missing_archive_dir_loads_zero_clips_without_panic() {
        let engine = VoyagerAudioEngine::new(Some(Path::new("/nonexistent/voyager-fps")), true);
        assert!(engine.is_headless());
        assert_eq!(engine.loaded_clip_count(), 0);
        engine.play(VoyagerAudioCue::Explosion, 1.0);
        assert_eq!(engine.active_voices(), 0);
    }

    #[test]
    fn loads_real_voyager_wavs_and_mixes_all_cues_without_panic() {
        let Some(archive_dir) = find_voyager_archive_dir() else {
            return;
        };

        let engine = VoyagerAudioEngine::new(Some(&archive_dir), true);
        assert!(engine.is_headless());
        assert_eq!(
            engine.loaded_clip_count(),
            60,
            "expected all 60 curated Voyager WAVs to decode cleanly from {}",
            archive_dir.display()
        );
        assert_eq!(engine.active_voices(), 0);

        // Trigger every weapon archetype fire cue, reload, dryfire, and gameplay cue.
        for arch in VoyagerWeaponArchetype::ALL {
            engine.play(VoyagerAudioCue::Fire(arch), 0.65);
            engine.play(VoyagerAudioCue::DryFire(arch), 0.45);
            engine.play(VoyagerAudioCue::ReloadStart(arch), 0.55);
            engine.play(VoyagerAudioCue::ReloadFinish(arch), 0.55);
        }
        engine.play(VoyagerAudioCue::Equip, 0.7);
        engine.play(VoyagerAudioCue::Footstep { sprinting: false }, 0.6);
        engine.play(VoyagerAudioCue::Footstep { sprinting: true }, 0.75);
        engine.play(VoyagerAudioCue::ImpactMetal, 0.8);
        engine.play(VoyagerAudioCue::ImpactFlesh, 0.8);
        engine.play(VoyagerAudioCue::Explosion, 0.9);
        engine.play(VoyagerAudioCue::Pickup, 0.7);
        engine.play(VoyagerAudioCue::UiClick, 0.6);

        assert_eq!(engine.active_voices(), VOYAGER_AUDIO_MAX_VOICES);

        let mut frames = vec![[0.0_f32; 2]; 48_000];
        engine.mix_frames(&mut frames);

        let mut peak = 0.0_f32;
        for &[l, r] in &frames {
            assert!(l.is_finite() && r.is_finite());
            assert!(l.abs() <= 1.0 && r.abs() <= 1.0);
            peak = peak.max(l.abs()).max(r.abs());
        }
        assert!(peak > 0.01, "expected audible mixed signal, peak={peak}");

        // Drain long enough for every active voice (up to 7.25s FlameThrower) to finish.
        let mut drain = vec![[0.0_f32; 2]; 48_000];
        for _ in 0..8 {
            engine.mix_frames(&mut drain);
        }
        assert_eq!(engine.active_voices(), 0);
    }

    #[test]
    fn polyphonic_stealing_and_pitch_variation_are_bounded() {
        let Some(archive_dir) = find_voyager_archive_dir() else {
            return;
        };

        let engine = VoyagerAudioEngine::new(Some(&archive_dir), true);
        assert!(engine.loaded_clip_count() > 0);

        // Invalid/zero gains must be ignored cleanly.
        engine.play(VoyagerAudioCue::UiClick, 0.0);
        engine.play(VoyagerAudioCue::UiClick, -0.5);
        engine.play(VoyagerAudioCue::UiClick, f32::NAN);
        assert_eq!(engine.active_voices(), 0);

        // Trigger 20 overlapping footsteps/shots -> capped at 16 active voices.
        for i in 0..20 {
            if i % 2 == 0 {
                engine.play(VoyagerAudioCue::Fire(VoyagerWeaponArchetype::Carbine), 0.7);
            } else {
                engine.play(
                    VoyagerAudioCue::Footstep {
                        sprinting: i % 4 == 1,
                    },
                    0.7,
                );
            }
        }
        assert_eq!(engine.active_voices(), VOYAGER_AUDIO_MAX_VOICES);

        let pitches: Vec<f64> = {
            let guard = engine.mixer.lock().unwrap();
            guard.voices.iter().map(|v| v.pitch).collect()
        };
        assert!(pitches.iter().all(|&p| (0.90..=1.20).contains(&p)));
        let unique_pitches: std::collections::HashSet<u64> =
            pitches.iter().map(|p| p.to_bits()).collect();
        assert!(
            unique_pitches.len() > 1,
            "expected slight pitch variation across repeated shots/footsteps"
        );

        let mut buf = vec![[0.0_f32; 2]; 2048];
        engine.mix_frames(&mut buf);
        assert!(buf.iter().any(|&[l, r]| l.abs() > 1e-4 || r.abs() > 1e-4));
        assert!(
            buf.iter()
                .all(|&[l, r]| l.is_finite() && r.is_finite() && l.abs() <= 1.0 && r.abs() <= 1.0)
        );
    }

    #[test]
    fn resamples_cleanly_at_non_48k_device_rates() {
        let clip = DecodedAudioAsset {
            sample_rate: 44_100,
            channels: 2,
            duration_seconds: 0.05,
            frames: (0..2_205)
                .map(|i| {
                    let s = (i as f32 * 0.08).sin() * 0.5;
                    [s, -s]
                })
                .collect(),
        };
        let mut table = CueClipTable::default();
        table.ui_click.push(0);
        table.footstep_walk.push(0);
        let bank = CueBank {
            clips: vec![clip],
            table,
        };

        for device_rate in [44_100_u32, 96_000_u32] {
            let mut mixer = MixerState::new(
                CueBank {
                    clips: bank.clips.clone(),
                    table: CueClipTable {
                        ui_click: bank.table.ui_click.clone(),
                        footstep_walk: bank.table.footstep_walk.clone(),
                        ..CueClipTable::default()
                    },
                },
                device_rate,
            );
            mixer.enqueue(VoyagerAudioCue::Footstep { sprinting: false }, 0.8);
            assert_eq!(mixer.active_voices(), 1);

            let expected_frames = ((0.05 * f64::from(device_rate)) * 1.15).ceil() as usize + 64;
            let mut out = vec![[0.0_f32; 2]; expected_frames];
            mixer.mix_frames(&mut out);

            assert_eq!(mixer.active_voices(), 0);
            assert!(out.iter().any(|&[l, r]| l.abs() > 0.05 && r.abs() > 0.05));
            assert!(
                out.iter().all(|&[l, r]| l.is_finite()
                    && r.is_finite()
                    && l.abs() <= 1.0
                    && r.abs() <= 1.0)
            );
        }
    }
}
