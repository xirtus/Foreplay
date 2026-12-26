// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-dependency bridge from Eris speech/mood/turn packets onto Foreplay's
//! procedural talking face ([`crate::speech`]), eyes/brows/head
//! ([`crate::performer`]), feeling colouring ([`crate::feeling`]), idle turn
//! stance ([`crate::lounge`]), and body bearing ([`crate::mood`]).
//!
//! Keeps `foreplay-motion` strictly pure `bevy_math` with zero dependency on
//! `foreplay-eris` or `ursula`, while aligning its 15-viseme IDs (`0..=14`)
//! with `foreplay-persona`'s `PersonaSpeechAudioBridge::phoneme_from_id` and
//! Ursula's `voice_dna::arpabet_to_foreplay_viseme_id`.

use crate::Vec3;
use crate::face_instinct::FaceMuscleState;
use crate::feeling::{Feeling, Feels, Felt, Mood};
use crate::lounge::{Lounge, Stance, Waits};
use crate::mood::Bearing;
use crate::performer;
use crate::speech::{self, Phone, Sound, Talk};

/// Clean mirror of Eris's `SpeakLine` payload without a cross-crate dependency.
#[derive(Clone, Debug, PartialEq)]
pub struct ErisSpeechPacket {
    /// Spoken English text.
    pub text: String,
    /// Deterministic per-speaker seed controlling gaze, blinks, and mood style.
    pub speaker_seed: u64,
    /// `[happy, sad, angry, afraid, disgusted, surprised, pain]`, each in `0..=1`.
    pub feels: [f32; 7],
    /// Relative speech rate (`0.7` tired .. `1.35` panicked).
    pub pace: f32,
    /// Pitch shift multiplier (`0.8` .. `1.25`); preserved for audio downstream.
    pub pitch: f32,
    /// Drunken or exhausted articulation slur (`0.0` .. `1.0`).
    pub slurry: f32,
    /// Breathiness / stress noise (`0.0` .. `1.0`).
    pub breath: f32,
    /// Volume multiplier (`0.4` hushed .. `1.4` shouting).
    pub volume: f32,
    /// Spoken duration in seconds. Non-positive or non-finite values fall back
    /// to a word-count and `pace` estimate.
    pub duration_s: f32,
}

impl Default for ErisSpeechPacket {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker_seed: 0,
            feels: [0.0; 7],
            pace: 1.0,
            pitch: 1.0,
            slurry: 0.0,
            breath: 0.0,
            volume: 1.0,
            duration_s: 0.0,
        }
    }
}

impl ErisSpeechPacket {
    /// Returns a sanitized finite duration in seconds, estimating from word
    /// count and `pace` when `duration_s` is unset, non-positive, or non-finite.
    #[must_use]
    pub fn resolved_duration_s(&self) -> f32 {
        if self.duration_s.is_finite() && self.duration_s > 0.0 {
            return self.duration_s.clamp(0.05, 60.0);
        }
        let words = self.text.split_whitespace().count().max(1) as f32;
        let pace = if self.pace.is_finite() {
            self.pace.clamp(0.5, 2.0)
        } else {
            1.0
        };
        ((words / (2.6 * pace)) + 0.25).clamp(0.45, 18.0)
    }
}

/// 15-viseme Foreplay timeline ID aligned with `PersonaSpeechAudioBridge`
/// (`0 = Sil`, `1 = PP`, ..., `14 = OU`) and Ursula's
/// `voice_dna::arpabet_to_foreplay_viseme_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VisemeId {
    Sil = 0,
    PP = 1,
    FF = 2,
    TH = 3,
    DD = 4,
    KK = 5,
    CH = 6,
    SS = 7,
    NN = 8,
    RR = 9,
    AA = 10,
    EE = 11,
    IH = 12,
    OH = 13,
    OU = 14,
}

impl VisemeId {
    /// Total number of standard Foreplay visemes (`0..=14`).
    pub const COUNT: usize = 15;

    /// Maps a [`speech::Phone`] onto its canonical 15-viseme ID.
    #[must_use]
    pub const fn from_phone(phone: Phone) -> Self {
        match phone {
            Phone::Rest => Self::Sil,
            Phone::P | Phone::B | Phone::M => Self::PP,
            Phone::F | Phone::V => Self::FF,
            Phone::Th => Self::TH,
            Phone::D | Phone::T => Self::DD,
            Phone::K | Phone::G | Phone::H => Self::KK,
            Phone::Ch | Phone::Chy | Phone::Dzh | Phone::Dzhy | Phone::Sh | Phone::Zh => Self::CH,
            Phone::S | Phone::Z | Phone::Ts => Self::SS,
            Phone::N | Phone::Ny | Phone::L | Phone::Ly => Self::NN,
            Phone::R => Self::RR,
            Phone::A => Self::AA,
            Phone::E => Self::EE,
            Phone::I | Phone::Y => Self::IH,
            Phone::O => Self::OH,
            Phone::U => Self::OU,
        }
    }
}

/// Converts a [`speech::Phone`] into its canonical numeric viseme ID (`0..=14`).
#[must_use]
pub const fn sound_to_viseme(phone: Phone) -> u8 {
    VisemeId::from_phone(phone) as u8
}

/// One timed viseme key for `foreplay-persona`'s `PersonaSpeechAudioBridge`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisemeKey {
    /// Key onset time from the start of the utterance, seconds.
    pub time_s: f32,
    /// Viseme ID in `0..=14` matching [`VisemeId`].
    pub viseme: u8,
    /// Normalized articulation weight in `0.0..=1.0`.
    pub weight: f32,
}

/// Precomputed talking-face animation, eye/head performance, and 15-viseme
/// timeline built directly on top of [`speech::spell`], [`Talk::say`], and
/// [`performer::perform`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedUtterance {
    /// Timed speech sounds emitted by [`speech::spell`].
    pub sounds: Vec<Sound>,
    /// Performed 65-channel facial states and head turns (`degrees`).
    pub frames: Vec<Felt>,
    /// Aligned 15-viseme timeline for `PersonaSpeechAudioBridge`.
    pub visemes: Vec<VisemeKey>,
    /// Sample rate of `frames`, frames per second.
    pub fps: f32,
    /// Total utterance duration, seconds.
    pub duration_s: f32,
}

/// Mouth/jaw/lip channels shaped by temporal articulation slurry.
const SLUR_CHANNELS: [usize; 16] = [
    12, 13, // levator_labii_alaeque_nasi
    14, 15, // levator_labii
    22, 23, // depressor_labii
    24, 25, // risorius
    40, 41, // lip_press
    42, 43, // lip_tighten
    44, 45, // lips_together
    62, 64, // tongue_out, tongue_up
];

/// Prkachin-Solomon pain channels matching `feeling.rs` (`SILENT` pain row).
const PAIN_CHANNELS: [(usize, bool, f32); 9] = [
    (4, true, 0.8),
    (28, true, 0.7),
    (8, true, 0.6),
    (10, true, 0.45),
    (12, true, 0.5),
    (14, true, 0.45),
    (24, true, 0.5),
    (16, true, 0.15),
    (57, false, 0.22),
];

/// Active feelings mapped from `Feels[0..6]` onto [`Feeling`].
const EMOTIONS: [Feeling; 6] = [
    Feeling::Happy,
    Feeling::Sad,
    Feeling::Angry,
    Feeling::Afraid,
    Feeling::Disgusted,
    Feeling::Surprised,
];

#[inline]
fn clean_unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn clean_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn clean_feels(feels: [f32; 7]) -> Feels {
    feels.map(clean_unit)
}

#[inline]
fn clean_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        clean_finite(v.x, 0.0),
        clean_finite(v.y, 0.0),
        clean_finite(v.z, 0.0),
    )
}

#[inline]
fn is_vowel(phone: Phone) -> bool {
    matches!(phone, Phone::A | Phone::E | Phone::I | Phone::O | Phone::U)
}

impl PreparedUtterance {
    /// Prepares a full talking-face performance and 15-viseme timeline from
    /// `pkt` at `fps` frames per second.
    ///
    /// Reuses [`speech::spell`], [`Talk::say`], and [`performer::perform`]
    /// directly without duplicating lip-sync or eye-tracking models.
    #[must_use]
    pub fn prepare(pkt: &ErisSpeechPacket, fps: f32) -> Self {
        if !(fps.is_finite() && fps > 0.0) {
            return Self {
                sounds: Vec::new(),
                frames: Vec::new(),
                visemes: Vec::new(),
                fps: 0.0,
                duration_s: 0.0,
            };
        }
        let duration_s = pkt.resolved_duration_s();
        let slurry = clean_unit(pkt.slurry);
        let breath = clean_unit(pkt.breath);
        let volume = clean_finite(pkt.volume, 1.0).clamp(0.0, 2.0);
        let feels = clean_feels(pkt.feels);

        let sounds = speech::spell(&pkt.text, duration_s);
        let base_faces = Talk::builtin().say(&sounds, duration_s, fps);
        let mut shaped = base_faces.clone();

        // Scale jaw and lip excursion cleanly by volume and add mild breath slack.
        let jaw_scale = 0.2 + 0.8 * volume.clamp(0.0, 1.5);
        let has_speech = !sounds.is_empty();
        for face in &mut shaped {
            for idx in [57, 14, 15, 22, 23, 34, 35] {
                face.values[idx] *= jaw_scale;
            }
            if breath > 0.0 {
                face.values[48] += 0.15 * breath;
                face.values[49] += 0.15 * breath;
                if has_speech {
                    face.values[57] += 0.04 * breath;
                }
            }
            face.sanitized();
        }

        // Apply drunken/exhausted articulation slur: soften consonant peaks
        // and apply frame-rate-independent low-pass smearing across lip/jaw channels.
        if slurry > 0.0 {
            let consonant_gain = 1.0 - 0.45 * slurry;
            let jaw_gain = 1.0 - 0.12 * slurry;
            let tau = 0.12 * slurry;
            let alpha = (1.0 - (-1.0 / (fps * tau)).exp()).clamp(0.05, 1.0);
            let mut prev = [0.0_f32; 65];
            let mut seeded = false;
            for face in &mut shaped {
                for &idx in &SLUR_CHANNELS {
                    face.values[idx] *= consonant_gain;
                }
                face.values[57] = face.values[57] * jaw_gain + if has_speech { 0.03 * slurry } else { 0.0 };
                if !seeded {
                    prev = face.values;
                    seeded = true;
                } else {
                    for idx in (12..=45).chain(56..=64) {
                        prev[idx] += (face.values[idx] - prev[idx]) * alpha;
                        face.values[idx] = prev[idx];
                    }
                }
                face.sanitized();
            }
        }

        let mut frames = performer::perform(&shaped, &sounds, fps, pkt.speaker_seed);

        // Safely blend emotional facial colouring deltas without overwriting
        // performer gaze channels (52..=55) or blinks (10, 11).
        apply_feels_overlay(&base_faces, &mut frames, &feels, fps, pkt.speaker_seed);

        let visemes = build_visemes(&sounds, volume, slurry);

        Self {
            sounds,
            frames,
            visemes,
            fps,
            duration_s,
        }
    }

    /// Returns `(frame_index, &Felt)` for `time_s`, clamped to the utterance bounds.
    #[must_use]
    pub fn frame_at(&self, time_s: f32) -> Option<(usize, &Felt)> {
        if self.frames.is_empty() || !(self.fps.is_finite() && self.fps > 0.0) {
            return None;
        }
        let t = clean_finite(time_s, 0.0).max(0.0);
        let idx = ((t * self.fps).floor() as usize).min(self.frames.len() - 1);
        self.frames.get(idx).map(|f| (idx, f))
    }

    /// Returns the active [`VisemeKey`] at `time_s` using binary search.
    #[must_use]
    pub fn viseme_at(&self, time_s: f32) -> Option<VisemeKey> {
        if self.visemes.is_empty() {
            return None;
        }
        let t = clean_finite(time_s, 0.0).max(0.0);
        let pos = self.visemes.partition_point(|k| k.time_s <= t);
        let idx = pos.saturating_sub(1).min(self.visemes.len() - 1);
        self.visemes.get(idx).copied()
    }
}

fn build_visemes(sounds: &[Sound], volume: f32, slurry: f32) -> Vec<VisemeKey> {
    let base_amp = (0.35 + 0.65 * volume.clamp(0.0, 1.5)).clamp(0.0, 1.0);
    let consonant_gain = 1.0 - 0.45 * slurry;
    sounds
        .iter()
        .filter(|s| s.start.is_finite() && s.end.is_finite())
        .map(|s| {
            let weight = if s.phone == Phone::Rest {
                0.0
            } else if is_vowel(s.phone) {
                base_amp
            } else {
                (base_amp * consonant_gain).clamp(0.0, 1.0)
            };
            VisemeKey {
                time_s: s.start.max(0.0),
                viseme: sound_to_viseme(s.phone),
                weight,
            }
        })
        .collect()
}

fn apply_feels_overlay(
    plain: &[FaceMuscleState],
    frames: &mut [Felt],
    feels: &Feels,
    fps: f32,
    person: u64,
) {
    let emotion_sum: f32 = feels[..6].iter().copied().sum();
    let pain = feels[6];
    if emotion_sum <= 0.02 && pain <= 0.02 {
        return;
    }

    let share = 1.0 / (emotion_sum + pain).max(1.0);
    if emotion_sum > 0.02 && !plain.is_empty() {
        for (i, &w) in feels[..6].iter().enumerate() {
            if w <= 0.02 {
                continue;
            }
            let coloured = Mood {
                feeling: EMOTIONS[i],
                strength: w,
                person,
            }
            .colour(plain, fps);
            for ((dst, base), mood) in frames.iter_mut().zip(plain).zip(&coloured) {
                for k in 0..65 {
                    if matches!(k, 10 | 11 | 52..=55) {
                        continue;
                    }
                    let delta = mood.face.values[k] - base.values[k];
                    dst.face.values[k] += share * delta;
                }
                for a in 0..3 {
                    dst.head[a] += share * mood.head[a];
                }
            }
        }
    }

    if pain > 0.02 {
        let p = pain * share;
        for dst in frames.iter_mut() {
            for &(idx, both, weight) in &PAIN_CHANNELS {
                dst.face.values[idx] += p * weight;
                if both {
                    dst.face.values[idx + 1] += p * weight;
                }
            }
        }
    }

    for dst in frames.iter_mut() {
        dst.face.sanitized();
        for a in &mut dst.head {
            *a = clean_finite(*a, 0.0).clamp(-30.0, 30.0);
        }
    }
}

/// Per-frame output emitted by [`TurnStage::step`] for one conversation participant.
#[derive(Clone, Copy, Debug)]
pub struct StageFrame {
    /// Turn-taking gaze target and speaking flag.
    pub waits: Waits,
    /// Idle hands, weight shift, eye-contact flag, and listening nod from [`Lounge`].
    pub stance: Stance,
    /// Emotional posture bearing from [`Bearing::of`].
    pub bearing: Bearing,
    /// Index into the active [`PreparedUtterance::frames`] (`0` when listening or idle).
    pub face_frame_idx: usize,
    /// Current jaw-open activation in `0.0..=1.0` (`0.0` when listening or idle).
    pub jaw_open: f32,
    /// Smoothed eye-contact engagement weight in `0.0..=1.0`.
    pub look_weight: f32,
}

/// Drives turn-taking gaze, listening nods, posture bearing, and utterance
/// playback cursor for one speaker/listener on top of [`Lounge`].
#[derive(Clone, Debug)]
pub struct TurnStage {
    lounge: Lounge,
    active: Option<PreparedUtterance>,
    turn_time_s: f32,
    was_talking: bool,
    look_weight: f32,
}

impl TurnStage {
    /// Creates a new turn stage seeded identically to [`Lounge::new`].
    #[must_use]
    pub fn new(seed: u32) -> Self {
        Self {
            lounge: Lounge::new(seed),
            active: None,
            turn_time_s: 0.0,
            was_talking: false,
            look_weight: 0.5,
        }
    }

    /// Loads or clears the utterance played back when `talks == true` and
    /// resets the turn playback clock to `0.0`.
    pub fn set_utterance(&mut self, utterance: Option<PreparedUtterance>) {
        self.active = utterance;
        self.turn_time_s = 0.0;
    }

    /// Returns the currently loaded utterance, if any.
    #[must_use]
    pub fn active_utterance(&self) -> Option<&PreparedUtterance> {
        self.active.as_ref()
    }

    /// Advances the turn stage by `dt` seconds.
    ///
    /// When `talks` is `true`, [`Lounge`] drives speaker gaze (~41% eye contact)
    /// and gesturing while `face_frame_idx`/`jaw_open` advance through the active
    /// utterance. When `talks` is `false`, [`Lounge`] drives listener gaze
    /// (~75% eye contact) and listening nods while `jaw_open` returns `0.0`.
    pub fn step(&mut self, dt: f32, talks: bool, listener_eye: Vec3, feels: [f32; 7]) -> StageFrame {
        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if talks != self.was_talking {
            self.turn_time_s = 0.0;
            self.was_talking = talks;
        }

        let clean_feels = clean_feels(feels);
        let bearing = Bearing::of(&clean_feels);
        let stance = self.lounge.step(safe_dt, talks);

        let target_look = if stance.meets { 1.0 } else { 0.0 };
        let ease = 1.0 - (-safe_dt / 0.15).exp();
        self.look_weight = (self.look_weight + (target_look - self.look_weight) * ease).clamp(0.0, 1.0);

        let (face_frame_idx, jaw_open) = if talks {
            self.active
                .as_ref()
                .and_then(|utt| utt.frame_at(self.turn_time_s))
                .map_or((0, 0.0), |(idx, felt)| (idx, clean_unit(felt.face.values[57])))
        } else {
            (0, 0.0)
        };

        self.turn_time_s += safe_dt;

        StageFrame {
            waits: Waits {
                looks: clean_vec3(listener_eye),
                talks,
            },
            stance,
            bearing,
            face_frame_idx,
            jaw_open,
            look_weight: self.look_weight,
        }
    }
}
