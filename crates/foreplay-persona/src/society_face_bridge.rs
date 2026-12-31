// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Society Mood/Gossip → Living GENNY Face, Skin Flush/Stress, `0..=14` Viseme
//! Speech & Crowd Gait Bridge.
//!
//! The three hot-path mood, cue, and face entrypoints
//! ([`acoustic_profile_to_crowd_mood`], [`evaluate_society_persona_cue`], and
//! [`apply_society_cue_to_face`]) are strictly zero-allocation, while
//! [`project_acoustic_packets_to_visemes`] writes into the caller's
//! `Vec<VisemeSpan>` via [`text_to_viseme_timeline`].
//!
//! Deliberately uses pure-data, field-for-field, same-size POD mirror structs
//! (`#[repr(C)]` locally; matching `foreplay-eris::society::{CrowdAcousticProfile,
//! DualCultureField}` which are `#[repr(C)]` and `{PersonaTraits,
//! AcousticBroadcast}` which are `#[repr(Rust)]`) so `foreplay-persona` retains
//! zero runtime crate coupling to `foreplay-eris` (matching [`CrowdMoodSample`]
//! and [`crate::neptune_cloth_bridge`]).

#![forbid(unsafe_code)]

use foreplay_motion::MicroExpressionKind;
use foreplay_people::FaceMuscles;
use foreplay_skin::{Physique, SkinRegion, Vitals, vitals::DRIP_G_M2};

use crate::crowd_lod::{GAIT_BRISK_WALK, GAIT_CONVERSING_SWAY, GAIT_IDLE_SHIFT, GAIT_STROLL};
use crate::face_instinct_bridge::{LivingFaceTickOutput, LivingPersonaFace, LivingVitalsInput};
use crate::npc_voice::{
    CrowdMoodSample, Delivery, VisemeSpan, VisemeWeights, VoiceCue, text_to_viseme_timeline,
};
use crate::skin_optics::PhysiologicalSkinState;
use crate::spectral_optics::{SpectralSkinInput, evaluate_spectral_skin};

/// Number of `f32` channels in [`SocietyDualCulture`] (matching `foreplay_eris::society::DUAL_CULTURE_LANES`).
pub const DUAL_CULTURE_LANES: usize = 8;

/// Soft whisper measured at 1 metre (dB SPL, matching `foreplay_eris::acoustic::WHISPER_DB_SPL`).
pub const WHISPER_DB_SPL: f32 = 40.0;
/// Normal conversational speech measured at 1 metre (dB SPL).
pub const CONVERSATION_DB_SPL: f32 = 62.0;
/// Sung vocal line measured at 1 metre (dB SPL).
pub const SUNG_DB_SPL: f32 = 78.0;
/// Full shout measured at 1 metre (dB SPL).
pub const SHOUT_DB_SPL: f32 = 88.0;
/// Quiet outdoor/town ambient noise floor (dB SPL).
pub const DEFAULT_AMBIENT_DB: f32 = 38.0;
/// Typical closed wall or door transmission loss (dB).
pub const WALL_OCCLUSION_DB: f32 = 18.0;
/// SNR (dB above ambient) at which a sound reaches full perceptual audibility.
pub const FULL_AUDIBILITY_SNR_DB: f32 = 24.0;
/// Minimum audibility required to alert a listener and trigger lip-sync projection.
pub const ALERT_AUDIBILITY_THRESHOLD: f32 = 0.35;
/// Upper clamp for [`acoustic_hearing_range_m`] in metres.
pub const MAX_HEARING_RANGE_M: f32 = 250.0;
/// Upper clamp for crowd centroid distance in metres.
pub const MAX_CROWD_DISTANCE_M: f32 = 2_000.0;
/// Upper clamp for closed-loop crowd ambient noise floor in dB SPL.
pub const MAX_CROWD_AMBIENT_DB: f32 = 82.0;
/// Highest canonical Foreplay viseme ID (`0=Sil ..= 14=OU`).
pub const MAX_VISEME_ID: u8 = 14;

/// Brief silence gap (s) inserted between consecutive audible packets in a viseme timeline.
const INTER_PACKET_GAP_S: f64 = 0.08;
/// Fallback span duration (s) when projecting raw `viseme_hints` from a headline-less packet.
const HINT_SPAN_DURATION_S: f64 = 0.075;

#[inline]
fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        normalize_zero(v)
    } else {
        0.0
    }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
fn clean_bipolar(v: f32) -> f32 {
    if !v.is_finite() {
        0.0
    } else {
        normalize_zero(v.clamp(-1.0, 1.0))
    }
}

#[inline]
fn clean_range(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        normalize_zero(v.clamp(lo, hi))
    } else {
        normalize_zero(fallback.clamp(lo, hi))
    }
}

/// Effective signal-to-noise ratio (dB above `crowd_ambient_db`) at `distance_m`.
///
/// Exact inverse-square attenuation matching `foreplay_eris::acoustic::db_at_distance`.
#[inline]
#[must_use]
pub fn acoustic_db_at_distance(
    source_db_1m: f32,
    distance_m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> f32 {
    if !source_db_1m.is_finite() || !distance_m.is_finite() || !crowd_ambient_db.is_finite() {
        return f32::NEG_INFINITY;
    }
    let loss = if occluded { WALL_OCCLUSION_DB } else { 0.0 };
    let d = distance_m.max(1.0);
    source_db_1m - 20.0 * d.log10() - loss - crowd_ambient_db
}

/// Smooth perceptual audibility in `[0.0, 1.0]`, matching `foreplay_eris::acoustic::audibility`.
#[inline]
#[must_use]
pub fn acoustic_audibility(
    source_db_1m: f32,
    distance_m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> f32 {
    let snr = acoustic_db_at_distance(source_db_1m, distance_m, occluded, crowd_ambient_db);
    if !snr.is_finite() || snr <= 0.0 {
        return 0.0;
    }
    if snr >= FULL_AUDIBILITY_SNR_DB {
        return 1.0;
    }
    let t = snr / FULL_AUDIBILITY_SNR_DB;
    normalize_zero(t * t * (3.0 - 2.0 * t))
}

/// Inverse-square hearing range (metres) where SNR hits `0 dB`, matching
/// `foreplay_eris::acoustic::hearing_range_m`.
#[inline]
#[must_use]
pub fn acoustic_hearing_range_m(
    source_db_1m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> f32 {
    if !source_db_1m.is_finite() || !crowd_ambient_db.is_finite() {
        return 0.0;
    }
    let loss = if occluded { WALL_OCCLUSION_DB } else { 0.0 };
    let margin = source_db_1m - loss - crowd_ambient_db;
    if margin <= 0.0 {
        return 0.0;
    }
    normalize_zero(10.0_f32.powf(margin / 20.0).clamp(0.0, MAX_HEARING_RANGE_M))
}

/// Pure-data 32-byte crowd mood & ambient acoustic profile, field-for-field ABI
/// compatible with `foreplay_eris::society::CrowdAcousticProfile`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SocietyCrowdProfile {
    /// Total people contributing incoherent acoustic energy.
    pub total_people: u32,
    /// Happy / cheerful / laughing energy weight (`0.0..=1.0`).
    pub happy: f32,
    /// Angry / agitated / shouting energy weight (`0.0..=1.0`).
    pub angry: f32,
    /// Panic / fleeing / screaming energy weight (`0.0..=1.0`).
    pub panic: f32,
    /// Mourning / subdued / hushed energy weight (`0.0..=1.0`).
    pub mourn: f32,
    /// Spatial crowd packing density (`0.0..=1.0`).
    pub density: f32,
    /// Effective distance from the listener to the crowd centroid (`0.0..=2000.0` m).
    pub distance_m: f32,
    /// Closed-loop inverse-square ambient noise floor (`DEFAULT_AMBIENT_DB..=82.0` dB SPL).
    pub ambient_db_spl: f32,
}

const _: () = assert!(std::mem::size_of::<SocietyCrowdProfile>() == 32);

impl SocietyCrowdProfile {
    /// Returns a sanitized copy with finite clamped channels and normalized zeros.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            total_people: self.total_people,
            happy: clean_unit(self.happy),
            angry: clean_unit(self.angry),
            panic: clean_unit(self.panic),
            mourn: clean_unit(self.mourn),
            density: clean_unit(self.density),
            distance_m: clean_range(
                self.distance_m,
                MAX_CROWD_DISTANCE_M,
                0.0,
                MAX_CROWD_DISTANCE_M,
            ),
            ambient_db_spl: clean_range(
                self.ambient_db_spl,
                DEFAULT_AMBIENT_DB,
                DEFAULT_AMBIENT_DB,
                MAX_CROWD_AMBIENT_DB,
            ),
        }
    }
}

/// Compact 8-byte resident reaction traits — field-for-field, same-size POD mirror
/// of `foreplay_eris::society::PersonaTraits`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SocietyTraitProfile {
    pub skepticism: u8,
    pub social: u8,
    pub status: u8,
    pub impulsive: u8,
    pub town: u16,
    pub salt: u16,
}

const _: () = assert!(std::mem::size_of::<SocietyTraitProfile>() == 8);

impl SocietyTraitProfile {
    /// Deterministically derives an 8-byte trait profile from `(resident_id, town)`,
    /// bit-identical to `foreplay_eris::society::PersonaTraits::from_resident`.
    #[must_use]
    pub fn from_resident(id: u32, town: u16) -> Self {
        let mut h = u64::from(id).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(town).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        Self {
            skepticism: (h & 0xFF) as u8,
            social: ((h >> 8) & 0xFF) as u8,
            status: ((h >> 16) & 0xFF) as u8,
            impulsive: ((h >> 24) & 0xFF) as u8,
            town,
            salt: ((h >> 32) & 0xFFFF) as u16,
        }
    }
}

/// Pure-data 32-byte town culture field, field-for-field ABI compatible with
/// `foreplay_eris::society::DualCultureField`.
///
/// Channel layout (`[f32; 8]`):
/// - `[0]`: `pos_interrupt`
/// - `[1]`: `pos_ad`
/// - `[2]`: `pos_rumor`
/// - `[3]`: `pos_cultural`
/// - `[4]`: `neg_backlash` (`<= 0.0`)
/// - `[5]`: `active_load` (`[0.0, 1.0]`)
/// - `[6]`: `mean_freshness` (`[0.0, 1.0]`)
/// - `[7]`: `interrupt_ratio` (`[0.0, 1.0]`)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SocietyDualCulture {
    pub channels: [f32; DUAL_CULTURE_LANES],
}

const _: () = assert!(std::mem::size_of::<SocietyDualCulture>() == 32);

impl SocietyDualCulture {
    /// Exact 5-lane trait receptivity basis matching
    /// `foreplay_eris::society::DualCultureField::npc_profile`.
    #[inline]
    #[must_use]
    pub fn npc_profile(t: SocietyTraitProfile) -> [f32; 5] {
        let skep = f32::from(t.skepticism) / 255.0;
        let soc = f32::from(t.social) / 255.0;
        let stat = f32::from(t.status) / 255.0;
        let imp = f32::from(t.impulsive) / 255.0;
        [
            0.70 + 0.30 * imp,
            (0.50 * stat + 0.40 * imp - 0.85 * skep).max(0.0),
            (0.55 * soc + 0.30 * imp - 0.70 * skep).max(0.0),
            (0.60 * soc + 0.30 * stat - 0.55 * skep).max(0.0),
            0.45 + 0.55 * (soc * 0.5 + stat * 0.5 + skep * 0.5).min(1.0),
        ]
    }

    /// Branchless `f64`-accumulated 5-lane dot product of `self.channels[0..5]`
    /// and `profile[0..5]`, matching `DualCultureField::eval` and normalizing
    /// non-finite values and `-0.0` cleanly.
    #[inline]
    #[must_use]
    pub fn eval(&self, profile: &[f32; 5]) -> f32 {
        let p0 = f64::from(self.channels[0]) * f64::from(profile[0].max(0.0));
        let p1 = f64::from(self.channels[1]) * f64::from(profile[1].max(0.0));
        let p2 = f64::from(self.channels[2]) * f64::from(profile[2].max(0.0));
        let p3 = f64::from(self.channels[3]) * f64::from(profile[3].max(0.0));
        let p4 = f64::from(self.channels[4]) * f64::from(profile[4].max(0.0));
        let sum = ((p0 + p1) + (p2 + p3)) + p4;
        if sum.is_finite() {
            return normalize_zero(sum.clamp(-1.0, 1.0) as f32);
        }
        Self::eval_sanitized(&self.channels, profile)
    }

    #[cold]
    #[inline(never)]
    fn eval_sanitized(channels: &[f32; DUAL_CULTURE_LANES], profile: &[f32; 5]) -> f32 {
        let p0 = f64::from(finite_or_zero(channels[0]))
            * f64::from(finite_or_zero(profile[0]).max(0.0));
        let p1 = f64::from(finite_or_zero(channels[1]))
            * f64::from(finite_or_zero(profile[1]).max(0.0));
        let p2 = f64::from(finite_or_zero(channels[2]))
            * f64::from(finite_or_zero(profile[2]).max(0.0));
        let p3 = f64::from(finite_or_zero(channels[3]))
            * f64::from(finite_or_zero(profile[3]).max(0.0));
        let p4 = f64::from(finite_or_zero(channels[4]))
            * f64::from(finite_or_zero(profile[4]).max(0.0));
        normalize_zero((((p0 + p1) + (p2 + p3)) + p4).clamp(-1.0, 1.0) as f32)
    }

    /// Evaluates a resident's [`SocietyTraitProfile`] inline in `[-1.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn eval_traits(&self, t: SocietyTraitProfile) -> f32 {
        self.eval(&Self::npc_profile(t))
    }

    /// Town media saturation fraction in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn active_load(&self) -> f32 {
        clean_unit(self.channels[5])
    }

    /// Mean clamped freshness of active memes in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn mean_freshness(&self) -> f32 {
        clean_unit(self.channels[6])
    }

    /// Fraction of active memes that are breaking interrupts in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn interrupt_ratio(&self) -> f32 {
        clean_unit(self.channels[7])
    }
}

/// Zero-alloc 120-byte acoustic voice packet — field-for-field, same-size POD
/// mirror of `foreplay_eris::society::AcousticBroadcast`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SocietyAcousticPacket {
    pub meme_id: u32,
    pub town: u16,
    /// `0=Whisper (8 m), 1=Conversational (45 m), 2=Shouting (90 m), 3=Sung (80 m)`.
    pub effort_code: u8,
    /// `true` when non-debunked breaking news/alerts should trigger an urgent barge-in.
    pub barge_in: bool,
    /// Nominal audible reach in metres.
    pub range_m: f32,
    pub headline_bytes: [u8; 96],
    pub headline_len: u8,
    /// Deterministic `0..=14` mouth-animation starter hints for instant lip-lock.
    pub viseme_hints: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<SocietyAcousticPacket>() == 120);

impl SocietyAcousticPacket {
    /// Empty zeroed voice packet.
    pub const EMPTY: Self = Self {
        meme_id: 0,
        town: 0,
        effort_code: 0,
        barge_in: false,
        range_m: 0.0,
        headline_bytes: [0u8; 96],
        headline_len: 0,
        viseme_hints: [0u8; 8],
    };

    /// Builds a zero-alloc voice packet from a UTF-8 headline string, matching
    /// `foreplay_eris::society::AcousticBroadcast`'s UTF-8 truncation and ASCII
    /// `0..=14` viseme hint extraction.
    #[must_use]
    pub fn from_headline(
        meme_id: u32,
        town: u16,
        effort_code: u8,
        barge_in: bool,
        range_m: f32,
        headline: &str,
    ) -> Self {
        let mut headline_bytes = [0u8; 96];
        let mut end = headline.len().min(96);
        while end > 0 && !headline.is_char_boundary(end) {
            end -= 1;
        }
        headline_bytes[..end].copy_from_slice(&headline.as_bytes()[..end]);
        let viseme_hints = ascii_viseme_hints(&headline_bytes[..end]);
        Self {
            meme_id,
            town,
            effort_code,
            barge_in,
            range_m: if range_m.is_finite() {
                normalize_zero(range_m.max(0.0))
            } else {
                0.0
            },
            headline_bytes,
            headline_len: end as u8,
            viseme_hints,
        }
    }

    /// Valid UTF-8 headline view (safely clamped against out-of-range `headline_len`
    /// or non-UTF-8 byte tails).
    #[must_use]
    pub fn headline(&self) -> &str {
        let mut len = usize::from(self.headline_len).min(self.headline_bytes.len());
        while len > 0 && std::str::from_utf8(&self.headline_bytes[..len]).is_err() {
            len -= 1;
        }
        std::str::from_utf8(&self.headline_bytes[..len]).unwrap_or("")
    }

    /// Acoustic source level at 1 metre (dB SPL) mapped from `effort_code`.
    #[inline]
    #[must_use]
    pub const fn db_spl_1m(&self) -> f32 {
        match self.effort_code {
            0 => WHISPER_DB_SPL,
            1 => CONVERSATION_DB_SPL,
            2 => SHOUT_DB_SPL,
            3 => SUNG_DB_SPL,
            _ => CONVERSATION_DB_SPL,
        }
    }

    /// Inverse-square hearing range (metres) where SNR reaches `0 dB` against
    /// `crowd_ambient_db`, subtracting [`WALL_OCCLUSION_DB`] when `occluded`.
    #[inline]
    #[must_use]
    pub fn effective_range_m(&self, occluded: bool, crowd_ambient_db: f32) -> f32 {
        acoustic_hearing_range_m(self.db_spl_1m(), occluded, crowd_ambient_db)
    }

    /// Smooth perceptual audibility in `[0.0, 1.0]` at `distance_m` against
    /// `crowd_ambient_db`, subtracting [`WALL_OCCLUSION_DB`] when `occluded`.
    #[inline]
    #[must_use]
    pub fn audibility_at(&self, distance_m: f32, occluded: bool, crowd_ambient_db: f32) -> f32 {
        acoustic_audibility(self.db_spl_1m(), distance_m, occluded, crowd_ambient_db)
    }

    /// Returns `true` when this broadcast reaches [`ALERT_AUDIBILITY_THRESHOLD`]
    /// (`0.35`) at `distance_m` against `crowd_ambient_db`.
    #[inline]
    #[must_use]
    pub fn alerts_listener_at(
        &self,
        distance_m: f32,
        occluded: bool,
        crowd_ambient_db: f32,
    ) -> bool {
        self.audibility_at(distance_m, occluded, crowd_ambient_db) >= ALERT_AUDIBILITY_THRESHOLD
    }

    /// Primary canonical `0..=14` viseme ID from `viseme_hints` (`0` when silent).
    #[inline]
    #[must_use]
    pub fn primary_viseme_id(&self) -> u8 {
        for &id in &self.viseme_hints {
            if id != 0 {
                return id.min(MAX_VISEME_ID);
            }
        }
        0
    }
}

impl Default for SocietyAcousticPacket {
    fn default() -> Self {
        Self::EMPTY
    }
}

fn ascii_viseme_hints(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    let mut n = 0usize;
    for &raw in bytes {
        if n >= 8 {
            break;
        }
        let b = raw.to_ascii_lowercase();
        let id = match b {
            b'p' | b'b' | b'm' => 1,
            b'f' | b'v' => 2,
            b't' | b'd' | b'l' => 4,
            b'k' | b'g' | b'h' => 5,
            b'c' | b'j' => 6,
            b's' | b'z' => 7,
            b'n' => 8,
            b'r' | b'w' => 9,
            b'a' => 10,
            b'e' | b'y' => 11,
            b'i' => 12,
            b'o' => 13,
            b'u' => 14,
            _ => continue,
        };
        out[n] = id;
        n += 1;
    }
    out
}

/// Lossless finite clamped conversion from [`SocietyCrowdProfile`] into
/// [`CrowdMoodSample`], normalizing `-0.0 -> 0.0` and non-finite inputs to `0.0`.
#[inline]
#[must_use]
pub fn acoustic_profile_to_crowd_mood(profile: &SocietyCrowdProfile) -> CrowdMoodSample {
    CrowdMoodSample {
        total_people: profile.total_people,
        happy: clean_unit(profile.happy),
        angry: clean_unit(profile.angry),
        panic: clean_unit(profile.panic),
        mourn: clean_unit(profile.mourn),
    }
}

/// Compact zero-allocation per-NPC facial, physiological skin, speech viseme,
/// and crowd gait cue derived from live society climate and heard acoustics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocietyPersonaCue {
    /// Resident affinity with the local [`SocietyDualCulture`] in `[-1.0, 1.0]`.
    pub culture_affinity: f32,
    /// Pure-data physiological driver feeding [`LivingPersonaFace::step_with_vitals`].
    pub vitals: LivingVitalsInput,
    /// Shader-ready skin state (adrenaline, anger flush, exertion sweat, jaw, pupil).
    pub skin: PhysiologicalSkinState,
    /// Canonical `0..=14` active starter viseme ID (`0` when silent).
    pub viseme_id: u8,
    /// Vocal delivery style (`Said` vs `Sung`).
    pub delivery: Delivery,
    /// Grounded living-town speech cue derived from society affect and delivery.
    pub voice_cue: VoiceCue,
    /// Selected crowd gait cycle (`GAIT_IDLE_SHIFT`, `GAIT_STROLL`, `GAIT_BRISK_WALK`,
    /// or `GAIT_CONVERSING_SWAY` from [`crate::crowd_lod`]).
    pub gait_cycle: u8,
    /// Continuous movement urgency in `[0.0, 1.0]` elevated by panic, barge-in, and noise.
    pub gait_urgency: f32,
    /// `true` when an urgent `barge_in` broadcast was heard.
    pub barge_in_alert: bool,
}

/// Evaluates a zero-allocation [`SocietyPersonaCue`] for one resident from the
/// town's [`SocietyDualCulture`], [`SocietyCrowdProfile`], [`SocietyTraitProfile`],
/// and optional heard [`SocietyAcousticPacket`].
///
/// All floating-point outputs are guaranteed finite, bounded, and free of `-0.0`.
#[must_use]
pub fn evaluate_society_persona_cue(
    dual: &SocietyDualCulture,
    profile: &SocietyCrowdProfile,
    traits: SocietyTraitProfile,
    heard: Option<&SocietyAcousticPacket>,
) -> SocietyPersonaCue {
    let culture_affinity = clean_bipolar(dual.eval_traits(traits));
    let prof = profile.sanitized();
    let happy = prof.happy;
    let angry = prof.angry;
    let panic = prof.panic;
    let mourn = prof.mourn;
    let density = prof.density;
    let ambient_norm = clean_unit(
        (prof.ambient_db_spl - DEFAULT_AMBIENT_DB) / (MAX_CROWD_AMBIENT_DB - DEFAULT_AMBIENT_DB),
    );
    let interrupt_ratio = dual.interrupt_ratio();
    let active_load = dual.active_load();

    let skepticism = f32::from(traits.skepticism) / 255.0;
    let social = f32::from(traits.social) / 255.0;
    let impulsive = f32::from(traits.impulsive) / 255.0;

    let barge_in_alert = heard.is_some_and(|pkt| pkt.barge_in);
    let shout_intensity = heard.map_or(0.0, |pkt| {
        clean_unit((pkt.db_spl_1m() - WHISPER_DB_SPL) / (SHOUT_DB_SPL - WHISPER_DB_SPL))
    });
    let viseme_id = heard.map_or(0, SocietyAcousticPacket::primary_viseme_id);
    let delivery = match heard {
        Some(pkt) if pkt.effort_code == 3 => Delivery::Sung,
        _ => Delivery::Said,
    };

    let trait_reactivity = 0.75 + 0.35 * impulsive - 0.15 * skepticism;
    let barge_in_boost = if barge_in_alert {
        0.32 + 0.15 * shout_intensity
    } else {
        0.0
    };
    let fear = clean_unit(
        (panic * 0.75 + barge_in_boost + 0.15 * interrupt_ratio + 0.12 * ambient_norm)
            * trait_reactivity
            - 0.15 * happy,
    );
    let anger_drive = clean_unit(
        (angry * 0.80
            + 0.25 * (-culture_affinity).max(0.0)
            + if barge_in_alert { 0.15 } else { 0.0 })
            * (0.80 + 0.25 * impulsive),
    );
    let crowd_agitation = (panic + angry).min(1.0);
    let stress =
        clean_unit(fear.max(anger_drive * 0.85) + 0.15 * ambient_norm + 0.10 * density * crowd_agitation);
    let calm_happy = clean_unit(
        happy * (1.0 - stress * 0.85) * (1.0 - mourn * 0.65)
            + 0.15 * culture_affinity.max(0.0) * (1.0 - stress),
    );

    let heart_bpm = clean_range(
        64.0 + 4.0 * density - 4.0 * calm_happy
            + 78.0 * stress
            + 24.0 * fear
            + 16.0 * anger_drive
            + if barge_in_alert { 14.0 } else { 0.0 },
        68.0,
        45.0,
        210.0,
    );
    let breath_rate = clean_range(
        12.0 + 28.0 * stress + 10.0 * fear + 4.0 * ambient_norm - 1.5 * calm_happy,
        12.0,
        8.0,
        58.0,
    );
    let breath_depth =
        clean_unit(0.22 + 0.55 * stress + 0.15 * fear + 0.08 * shout_intensity - 0.04 * calm_happy);
    let fatigue_mean = clean_unit(
        0.04 + 0.35 * mourn
            + 0.25 * stress * density
            + 0.15 * active_load * (1.0 - calm_happy),
    );
    let arousal = clean_unit(
        0.12 + 0.65 * stress + 0.20 * shout_intensity + 0.12 * calm_happy + 0.10 * ambient_norm,
    );
    let core_temp_c = clean_range(
        36.75 + 0.95 * stress + 0.35 * density * crowd_agitation,
        36.8,
        35.5,
        40.0,
    );

    // Autonomic dermal vasomotor balance:
    // - Anger + urgent shouting + exertion cause vasodilation (positive flush).
    // - Pure terror without anger/shouting causes sympathetic vasoconstriction (negative pallor).
    let active_flush = clean_unit(
        0.70 * anger_drive
            + if barge_in_alert {
                0.40 * shout_intensity
            } else {
                0.0
            }
            + 0.20 * stress * anger_drive
            + 0.04 * calm_happy,
    );
    let fear_pallor = clean_unit(0.70 * (fear - anger_drive - 0.50 * shout_intensity).max(0.0));
    let flush = clean_bipolar(active_flush - fear_pallor);
    let sweat = clean_unit(
        0.55 * stress + 0.25 * fear + 0.20 * density * crowd_agitation - 0.10 * calm_happy,
    );
    let sp_o2 = clean_range(0.985 - 0.045 * fear - 0.025 * stress, 0.98, 0.85, 0.99);

    let vitals = LivingVitalsInput {
        heart_bpm,
        breath_depth,
        breath_rate,
        fatigue_mean,
        fear,
        arousal,
        core_temp_c,
        flush,
        sweat,
        sp_o2,
    };

    let adrenaline = clean_unit(
        fear.max(0.70 * anger_drive) + if barge_in_alert { 0.15 } else { 0.0 },
    );
    let oral_jaw_open = clean_unit(
        VisemeWeights::for_viseme_id(viseme_id).jaw * (0.45 + 0.55 * shout_intensity),
    );
    let pupil_dilation = clean_unit(0.32 + 0.52 * arousal + 0.16 * fear);
    let skin = PhysiologicalSkinState {
        heart_rate_bpm: heart_bpm,
        adrenaline,
        exertion_sweat: sweat,
        blush_intensity: clean_unit(flush.max(0.0)),
        oral_jaw_open,
        eye_blink_left: 0.0,
        eye_blink_right: 0.0,
        pupil_dilation,
    };

    let gait_urgency = clean_unit(
        0.55 * panic
            + 0.25 * angry
            + 0.20 * ambient_norm
            + if barge_in_alert { 0.30 } else { 0.0 }
            + 0.10 * interrupt_ratio
            - 0.20 * calm_happy,
    );
    let gait_cycle = if gait_urgency >= 0.55 || barge_in_alert {
        GAIT_BRISK_WALK
    } else if viseme_id > 0 || (social > 0.55 && calm_happy > 0.35 && density > 0.20) {
        GAIT_CONVERSING_SWAY
    } else if gait_urgency >= 0.20 || density >= 0.35 {
        GAIT_STROLL
    } else {
        GAIT_IDLE_SHIFT
    };

    let voice_cue = if matches!(delivery, Delivery::Sung) {
        VoiceCue::Sing
    } else {
        VoiceCue::from_mood(
            calm_happy,
            mourn,
            anger_drive,
            fear,
            if barge_in_alert { 0.75 } else { 0.0 },
            0.0,
        )
    };

    SocietyPersonaCue {
        culture_affinity,
        vitals,
        skin,
        viseme_id,
        delivery,
        voice_cue,
        gait_cycle,
        gait_urgency,
        barge_in_alert,
    }
}

/// Projects audible [`SocietyAcousticPacket`] entries into a monotonic timeline
/// of canonical `0..=14` [`VisemeSpan`]s inside `out`, returning the number of
/// emitted spans.
///
/// Unlike the three zero-allocation hot-path entrypoints
/// ([`acoustic_profile_to_crowd_mood`], [`evaluate_society_persona_cue`], and
/// [`apply_society_cue_to_face`]), this helper writes into the caller's
/// `Vec<VisemeSpan>` (clearing and reusing its buffer capacity) via
/// [`text_to_viseme_timeline`]. Packets whose inverse-square audibility at
/// `(listener_distance_m, occluded, ambient_db)` falls below
/// [`ALERT_AUDIBILITY_THRESHOLD`] (`0.35`) — such as occluded or ambient-masked
/// whispers — emit `0` spans. Non-finite distance or noise floor values also
/// emit `0` spans.
pub fn project_acoustic_packets_to_visemes(
    packets: &[SocietyAcousticPacket],
    listener_distance_m: f32,
    occluded: bool,
    ambient_db: f32,
    out: &mut Vec<VisemeSpan>,
) -> usize {
    out.clear();
    if packets.is_empty() || !listener_distance_m.is_finite() || !ambient_db.is_finite() {
        return 0;
    }
    let dist = normalize_zero(listener_distance_m.max(0.0));
    let noise_floor = normalize_zero(ambient_db.max(0.0));

    let mut cursor_s = 0.0_f64;
    for pkt in packets {
        if !pkt.alerts_listener_at(dist, occluded, noise_floor) {
            continue;
        }
        let wps = match pkt.effort_code {
            0 => 2.4_f32,
            1 => 3.1_f32,
            2 => {
                if pkt.barge_in {
                    3.8_f32
                } else {
                    3.5_f32
                }
            }
            3 => 2.0_f32,
            _ => 3.0_f32,
        };

        let headline = pkt.headline().trim();
        let timeline = if headline.is_empty() {
            Vec::new()
        } else {
            text_to_viseme_timeline(headline, wps)
        };

        if !timeline.is_empty() {
            if !out.is_empty() {
                let gap_start = normalize_zero(cursor_s as f32);
                let next_cursor = cursor_s + INTER_PACKET_GAP_S;
                let gap_end = normalize_zero(next_cursor as f32);
                if gap_start.is_finite() && gap_end.is_finite() && gap_end > gap_start {
                    out.push(VisemeSpan {
                        start_s: gap_start,
                        end_s: gap_end,
                        phoneme_id: 0,
                    });
                    cursor_s = next_cursor;
                }
            }
            let base = cursor_s;
            for span in timeline {
                if !span.start_s.is_finite()
                    || !span.end_s.is_finite()
                    || span.end_s <= span.start_s
                {
                    continue;
                }
                let start_f64 = (base + f64::from(span.start_s.max(0.0))).max(cursor_s);
                let end_f64 = base + f64::from(span.end_s.max(0.0));
                let start_s = normalize_zero(start_f64 as f32);
                let end_s = normalize_zero(end_f64 as f32);
                if start_s.is_finite() && end_s.is_finite() && end_s > start_s {
                    out.push(VisemeSpan {
                        start_s,
                        end_s,
                        phoneme_id: span.phoneme_id.min(MAX_VISEME_ID),
                    });
                    cursor_s = end_f64;
                }
            }
        } else {
            // Fallback for headline-less packets carrying raw `0..=14` viseme hints.
            let mut started_packet = false;
            for &raw_hint in &pkt.viseme_hints {
                if raw_hint == 0 {
                    continue;
                }
                if !started_packet && !out.is_empty() {
                    let gap_start = normalize_zero(cursor_s as f32);
                    let next_cursor = cursor_s + INTER_PACKET_GAP_S;
                    let gap_end = normalize_zero(next_cursor as f32);
                    if gap_start.is_finite() && gap_end.is_finite() && gap_end > gap_start {
                        out.push(VisemeSpan {
                            start_s: gap_start,
                            end_s: gap_end,
                            phoneme_id: 0,
                        });
                        cursor_s = next_cursor;
                    }
                }
                started_packet = true;
                let start_s = normalize_zero(cursor_s as f32);
                let next_cursor = cursor_s + HINT_SPAN_DURATION_S;
                let end_s = normalize_zero(next_cursor as f32);
                if start_s.is_finite() && end_s.is_finite() && end_s > start_s {
                    out.push(VisemeSpan {
                        start_s,
                        end_s,
                        phoneme_id: raw_hint.min(MAX_VISEME_ID),
                    });
                    cursor_s = next_cursor;
                }
            }
        }
    }

    out.len()
}

/// Applies a [`SocietyPersonaCue`] directly to a live [`LivingPersonaFace`],
/// driving its neural facial instinct, unified `RestingFace` micro-pulse layer,
/// 6-band speech viseme mouth shape, dermal flush/sweat/pallor, and 8-band
/// spectral skin evaluation.
///
/// Zero-allocation. Any custom `cue.skin` overrides (`adrenaline`,
/// `blush_intensity`, `exertion_sweat`, `heart_rate_bpm`) are blended into
/// `skin_vitals` before calling [`LivingPersonaFace::step_with_vitals`] so
/// `out.skin`, `out.dermal_*`, and `out.spectral_skin` stay coherent.
#[must_use]
pub fn apply_society_cue_to_face(
    cue: &SocietyPersonaCue,
    face: &mut LivingPersonaFace,
    dt_s: f32,
) -> LivingFaceTickOutput {
    let dt = if dt_s.is_finite() && dt_s > 0.0 {
        dt_s.clamp(0.0, 0.25)
    } else {
        0.0
    };
    let mut vitals_in = cue.vitals.sanitized();
    let cue_skin = cue.skin.clamped();
    let urgency = clean_unit(cue.gait_urgency);

    let effective_hr = vitals_in.heart_bpm.max(cue_skin.heart_rate_bpm);
    let effective_sweat = vitals_in.sweat.max(cue_skin.exertion_sweat);
    let effective_flush = if cue_skin.blush_intensity > 0.0 {
        vitals_in.flush.max(cue_skin.blush_intensity)
    } else {
        vitals_in.flush
    };
    let effective_adrenaline = vitals_in.fear.max(cue_skin.adrenaline);
    if cue_skin.blush_intensity > 0.0 {
        vitals_in.flush = effective_flush;
    }

    let mut skin_vitals = Vitals::new(Physique::default());
    skin_vitals.heart_bpm = effective_hr;
    skin_vitals.core_c = vitals_in.core_temp_c;
    skin_vitals.ventilation = (6.5
        + 1.3
            * (vitals_in.breath_rate - 12.0).max(0.0)
            * (0.4 + 0.6 * vitals_in.breath_depth))
        .clamp(5.0, 95.0);
    skin_vitals.skin.flush[SkinRegion::Face] = effective_flush;
    skin_vitals.skin.water[SkinRegion::Forehead] = effective_sweat * DRIP_G_M2;
    skin_vitals.skin.veins[SkinRegion::Neck] =
        clean_unit(effective_adrenaline * 0.55 + urgency * 0.30);
    skin_vitals.skin.veins[SkinRegion::Face] =
        clean_unit(effective_adrenaline * 0.35 + urgency * 0.20);

    let vis_id = cue.viseme_id.min(MAX_VISEME_ID);
    let speech_visemes = if vis_id == 0 {
        None
    } else {
        let w = VisemeWeights::for_viseme_id(vis_id);
        let energy = clean_unit(
            0.45 + 0.35 * vitals_in.arousal + if cue.barge_in_alert { 0.20 } else { 0.0 },
        );
        let gain = match cue.delivery {
            Delivery::Sung => clean_unit(energy * 1.15),
            Delivery::Said => energy,
        };
        let bilabial = if vis_id == 1 {
            clean_unit(w.press * gain)
        } else {
            0.0
        };
        let labiodental = if vis_id == 2 {
            clean_unit(w.press * gain)
        } else {
            0.0
        };
        Some([
            clean_unit(w.jaw * gain),
            clean_unit(w.funnel.max(w.pucker * 0.85) * gain),
            clean_unit(w.smile * gain),
            bilabial,
            labiodental,
            energy,
        ])
    };

    if cue.barge_in_alert && face.active_pulse.is_none() {
        face.trigger_micro(
            MicroExpressionKind::FlashSurprise,
            clean_unit(0.45 + 0.45 * urgency),
            0.26,
        );
    }

    let mut muscles = FaceMuscles::default();
    let mut resting = face.resting;
    let mut out = face.step_with_vitals(
        dt,
        &skin_vitals,
        &vitals_in,
        speech_visemes.as_ref(),
        &mut muscles,
        &mut resting,
    );
    face.resting = resting;

    let step_adrenaline = out.skin.adrenaline;
    out.skin.heart_rate_bpm = out.skin.heart_rate_bpm.max(cue_skin.heart_rate_bpm);
    out.skin.adrenaline = out.skin.adrenaline.max(cue_skin.adrenaline);
    out.skin.exertion_sweat = out.skin.exertion_sweat.max(cue_skin.exertion_sweat);
    out.skin.blush_intensity = out.skin.blush_intensity.max(cue_skin.blush_intensity);
    out.skin.pupil_dilation = cue_skin.pupil_dilation;
    out.skin = out.skin.clamped();
    if out.skin.adrenaline > step_adrenaline {
        let mut spectral_in = SpectralSkinInput::from_physiological_skin(
            &out.skin,
            face.cast.skin_tone,
            vitals_in.sp_o2,
        );
        if out.dermal_flush < 0.0 {
            let pallor_scale = (1.0 + 0.65 * out.dermal_flush).clamp(0.25, 1.0);
            spectral_in.blood_volume = (spectral_in.blood_volume * pallor_scale).clamp(0.0, 1.0);
            spectral_in.flush = 0.0;
        } else {
            spectral_in.flush = spectral_in.flush.max(out.dermal_flush);
        }
        spectral_in.sweat = spectral_in.sweat.max(out.dermal_sweat);
        spectral_in.vein_prominence = spectral_in.vein_prominence.max(out.dermal_veins);
        out.spectral_skin = evaluate_spectral_skin(&spectral_in);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use foreplay_eris::acoustic as eris_acoustic;
    use foreplay_eris::society::{
        AcousticBroadcast, AcousticRing, CrowdAcousticProfile,
        DUAL_CULTURE_LANES as ERIS_DUAL_CULTURE_LANES, DualCultureField, HostIncident, MemeKind,
        OutletKind, PersonaTraits, SimpleRoadGraph, SocietyState, SupplyLedger,
    };
    use foreplay_motion::FaceInstinct;

    use crate::face_cast::default_cast_member;

    fn crowd_profile_from_eris(p: &CrowdAcousticProfile) -> SocietyCrowdProfile {
        SocietyCrowdProfile {
            total_people: p.total_people,
            happy: p.happy,
            angry: p.angry,
            panic: p.panic,
            mourn: p.mourn,
            density: p.density,
            distance_m: p.distance_m,
            ambient_db_spl: p.ambient_db_spl,
        }
    }

    fn dual_culture_from_eris(d: &DualCultureField) -> SocietyDualCulture {
        SocietyDualCulture {
            channels: d.channels,
        }
    }

    fn traits_from_eris(t: PersonaTraits) -> SocietyTraitProfile {
        SocietyTraitProfile {
            skepticism: t.skepticism,
            social: t.social,
            status: t.status,
            impulsive: t.impulsive,
            town: t.town,
            salt: t.salt,
        }
    }

    fn packet_from_eris(b: &AcousticBroadcast) -> SocietyAcousticPacket {
        SocietyAcousticPacket {
            meme_id: b.meme_id,
            town: b.town,
            effort_code: b.effort_code,
            barge_in: b.barge_in,
            range_m: b.range_m,
            headline_bytes: b.headline_bytes,
            headline_len: b.headline_len,
            viseme_hints: b.viseme_hints,
        }
    }

    fn assert_clean_f32(v: f32, label: &str) {
        assert!(v.is_finite(), "{label} must be finite, got {v}");
        if v == 0.0 {
            assert!(!v.is_sign_negative(), "{label} must not be -0.0");
        }
    }

    fn facial_tension_score(m: &FaceMuscles) -> f32 {
        0.5 * (m.corrugator[0] + m.corrugator[1])
            + 0.5 * (m.frontalis_inner[0] + m.frontalis_inner[1])
            + 0.5 * (m.levator_palpebrae[0] + m.levator_palpebrae[1])
            + 0.5 * (m.risorius[0] + m.risorius[1])
            + 0.5 * (m.lip_tighten[0] + m.lip_tighten[1])
    }

    #[test]
    fn pod_mirror_sizes_and_math_parity_with_foreplay_eris() {
        assert_eq!(
            std::mem::size_of::<SocietyCrowdProfile>(),
            std::mem::size_of::<CrowdAcousticProfile>()
        );
        assert_eq!(
            std::mem::size_of::<SocietyTraitProfile>(),
            std::mem::size_of::<PersonaTraits>()
        );
        assert_eq!(
            std::mem::size_of::<SocietyDualCulture>(),
            std::mem::size_of::<DualCultureField>()
        );
        assert_eq!(
            std::mem::size_of::<SocietyAcousticPacket>(),
            std::mem::size_of::<AcousticBroadcast>()
        );
        assert_eq!(DUAL_CULTURE_LANES, ERIS_DUAL_CULTURE_LANES);

        assert_eq!(WHISPER_DB_SPL, eris_acoustic::WHISPER_DB_SPL);
        assert_eq!(CONVERSATION_DB_SPL, eris_acoustic::CONVERSATION_DB_SPL);
        assert_eq!(SUNG_DB_SPL, eris_acoustic::SUNG_DB_SPL);
        assert_eq!(SHOUT_DB_SPL, eris_acoustic::SHOUT_DB_SPL);
        assert_eq!(DEFAULT_AMBIENT_DB, eris_acoustic::DEFAULT_AMBIENT_DB);
        assert_eq!(WALL_OCCLUSION_DB, eris_acoustic::WALL_OCCLUSION_DB);
        assert_eq!(FULL_AUDIBILITY_SNR_DB, eris_acoustic::FULL_AUDIBILITY_SNR_DB);
        assert_eq!(
            ALERT_AUDIBILITY_THRESHOLD,
            eris_acoustic::ALERT_AUDIBILITY_THRESHOLD
        );
        assert_eq!(MAX_HEARING_RANGE_M, eris_acoustic::MAX_HEARING_RANGE_M);

        for (src, dist, occ, amb) in [
            (SHOUT_DB_SPL, 12.0, false, 42.0),
            (CONVERSATION_DB_SPL, 8.0, true, 48.0),
            (WHISPER_DB_SPL, 2.0, false, 38.0),
            (SUNG_DB_SPL, 25.0, false, 55.0),
            (f32::NAN, 5.0, false, 38.0),
        ] {
            let e_snr = eris_acoustic::db_at_distance(src, dist, occ, amb);
            let p_snr = acoustic_db_at_distance(src, dist, occ, amb);
            if e_snr.is_finite() {
                assert!((e_snr - p_snr).abs() < 1e-6);
            } else {
                assert_eq!(e_snr.is_sign_negative(), p_snr.is_sign_negative());
                assert!(p_snr.is_infinite());
            }
            assert!(
                (eris_acoustic::audibility(src, dist, occ, amb)
                    - acoustic_audibility(src, dist, occ, amb))
                .abs()
                    < 1e-6
            );
            assert!(
                (eris_acoustic::hearing_range_m(src, occ, amb)
                    - acoustic_hearing_range_m(src, occ, amb))
                .abs()
                    < 1e-5
            );
        }

        let graph = SimpleRoadGraph::ring(8, 2);
        let mut society =
            SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));
        let _ = society.report_incident(
            &graph,
            HostIncident::Fire {
                edge: 0,
                severity_u8: 220,
            },
            None,
        );
        let _ = society.media.broadcast(
            0,
            MemeKind::Cultural,
            OutletKind::Radio,
            u32::MAX,
            "Lantern parade along the pier",
        );

        let eris_dual = society.town_dual_culture(0);
        let pod_dual = dual_culture_from_eris(&eris_dual);
        assert!((eris_dual.active_load() - pod_dual.active_load()).abs() < 1e-6);
        assert!((eris_dual.mean_freshness() - pod_dual.mean_freshness()).abs() < 1e-6);
        assert!((eris_dual.interrupt_ratio() - pod_dual.interrupt_ratio()).abs() < 1e-6);

        for id in 0..32u32 {
            let town = (id % 2) as u16;
            let et = PersonaTraits::from_resident(id, town);
            let pt = SocietyTraitProfile::from_resident(id, town);
            assert_eq!(pt, traits_from_eris(et));
            assert_eq!(
                DualCultureField::npc_profile(et),
                SocietyDualCulture::npc_profile(pt)
            );
            assert!(
                (eris_dual.eval_traits(et) - pod_dual.eval_traits(pt)).abs() < 1e-6,
                "affinity mismatch for resident {id}"
            );
        }

        let mut ring = AcousticRing::new();
        let count = society.collect_acoustics(0, &mut ring);
        assert!(count >= 2);
        for eris_pkt in ring.as_slice() {
            let pod_pkt = packet_from_eris(eris_pkt);
            let rebuilt = SocietyAcousticPacket::from_headline(
                eris_pkt.meme_id,
                eris_pkt.town,
                eris_pkt.effort_code,
                eris_pkt.barge_in,
                eris_pkt.range_m,
                eris_pkt.headline(),
            );
            assert_eq!(rebuilt.headline(), eris_pkt.headline());
            assert_eq!(rebuilt.viseme_hints, eris_pkt.viseme_hints);
            assert_eq!(pod_pkt.db_spl_1m(), eris_pkt.db_spl_1m());
            for (dist, occ, amb) in [(4.0, false, 38.0), (15.0, true, 52.0), (40.0, false, 45.0)] {
                assert!(
                    (eris_pkt.audibility_at(dist, occ, amb) - pod_pkt.audibility_at(dist, occ, amb))
                        .abs()
                        < 1e-6
                );
                assert_eq!(
                    eris_pkt.alerts_listener_at(dist, occ, amb),
                    pod_pkt.alerts_listener_at(dist, occ, amb)
                );
                assert!(
                    (eris_pkt.effective_range_m(occ, amb) - pod_pkt.effective_range_m(occ, amb))
                        .abs()
                        < 1e-5
                );
            }
        }
    }

    #[test]
    fn acoustic_profile_to_crowd_mood_lossless_and_sanitized() {
        let graph = SimpleRoadGraph::ring(6, 1);
        let mut society = SocietyState::new(&graph, SupplyLedger::new(80_000, 40_000, 40_000, 120));
        let _ = society.media.broadcast(
            0,
            MemeKind::Cultural,
            OutletKind::Radio,
            u32::MAX,
            "Square music festival underway",
        );
        let eris_profile = society.town_acoustic_profile(&graph, 0, 320, 12.0);
        let pod_profile = crowd_profile_from_eris(&eris_profile);
        let mood = acoustic_profile_to_crowd_mood(&pod_profile);

        assert_eq!(mood.total_people, eris_profile.total_people);
        assert_eq!(mood.happy, eris_profile.happy);
        assert_eq!(mood.angry, eris_profile.angry);
        assert_eq!(mood.panic, eris_profile.panic);
        assert_eq!(mood.mourn, eris_profile.mourn);
        assert!(mood.happy > 0.5);

        let dirty = SocietyCrowdProfile {
            total_people: 77,
            happy: f32::NAN,
            angry: f32::INFINITY,
            panic: -0.0,
            mourn: 2.75,
            density: f32::NEG_INFINITY,
            distance_m: f32::NAN,
            ambient_db_spl: f32::NEG_INFINITY,
        };
        let clean = acoustic_profile_to_crowd_mood(&dirty);
        assert_eq!(clean.total_people, 77);
        assert_eq!(clean.happy.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.angry.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.panic.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.mourn, 1.0);

        let sanitized = dirty.sanitized();
        assert_eq!(sanitized.density.to_bits(), 0.0_f32.to_bits());
        assert_eq!(sanitized.distance_m, MAX_CROWD_DISTANCE_M);
        assert_eq!(sanitized.ambient_db_spl, DEFAULT_AMBIENT_DB);
    }

    #[test]
    fn calm_vs_panicked_barge_in_and_pure_terror_pallor_on_living_face() {
        let graph = SimpleRoadGraph::ring(8, 2);
        let mut society =
            SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 50_000, 200));

        let _ = society.media.broadcast(
            0,
            MemeKind::Cultural,
            OutletKind::Radio,
            u32::MAX,
            "Harbor festival music at the plaza",
        );
        let _ = society.media.broadcast(
            0,
            MemeKind::ProductAd,
            OutletKind::Ad,
            u32::MAX,
            "Fresh warm bread at the market",
        );

        let _ = society.report_incident(
            &graph,
            HostIncident::Crash {
                edge: 1,
                driver: 10,
                severity_u8: 250,
            },
            None,
        );
        let _ = society.report_incident(
            &graph,
            HostIncident::Fire {
                edge: 3,
                severity_u8: 255,
            },
            None,
        );
        let _ = society.report_incident(
            &graph,
            HostIncident::RoadBlock {
                edge: 5,
                severity_u8: 240,
            },
            None,
        );
        for (edge, headline) in [(7, "Bridge is totally safe"), (1, "No delays at all")] {
            let id = society
                .media
                .broadcast(1, MemeKind::Rumor, OutletKind::Eristagram, edge, headline)
                .expect("rumor broadcast should fit");
            assert!(society.media.repeat_broadcast(id, 10));
            assert!(society.media.apply_reality_check(id, 1.0));
        }

        let calm_dual = dual_culture_from_eris(&society.town_dual_culture(0));
        let calm_profile =
            crowd_profile_from_eris(&society.town_acoustic_profile(&graph, 0, 200, 15.0));

        let panic_dual = dual_culture_from_eris(&society.town_dual_culture(1));
        let panic_profile =
            crowd_profile_from_eris(&society.town_acoustic_profile(&graph, 1, 800, 6.0));
        let mut panic_ring = AcousticRing::new();
        assert!(society.collect_acoustics(1, &mut panic_ring) >= 3);
        assert!(panic_ring.has_barge_in());
        let top_shout = packet_from_eris(&panic_ring.as_slice()[0]);
        assert!(top_shout.barge_in);
        assert_eq!(top_shout.effort_code, 2);

        let traits = SocietyTraitProfile {
            skepticism: 60,
            social: 190,
            status: 150,
            impulsive: 160,
            town: 0,
            salt: 1,
        };
        let calm_cue = evaluate_society_persona_cue(&calm_dual, &calm_profile, traits, None);
        let panic_cue =
            evaluate_society_persona_cue(&panic_dual, &panic_profile, traits, Some(&top_shout));

        assert!(!calm_cue.barge_in_alert);
        assert!(panic_cue.barge_in_alert);
        assert_eq!(calm_cue.viseme_id, 0);
        assert!((1..=MAX_VISEME_ID).contains(&panic_cue.viseme_id));
        assert_eq!(panic_cue.delivery, Delivery::Said);
        assert_eq!(panic_cue.gait_cycle, GAIT_BRISK_WALK);
        assert_ne!(calm_cue.gait_cycle, GAIT_BRISK_WALK);
        assert!(panic_cue.gait_urgency > calm_cue.gait_urgency + 0.45);
        assert!(panic_cue.skin.adrenaline > calm_cue.skin.adrenaline + 0.4);
        assert!(panic_cue.skin.exertion_sweat > calm_cue.skin.exertion_sweat + 0.3);
        assert!(panic_cue.skin.blush_intensity > calm_cue.skin.blush_intensity + 0.2);
        assert!(panic_cue.skin.heart_rate_bpm > calm_cue.skin.heart_rate_bpm + 50.0);
        assert!(panic_cue.skin.pupil_dilation > calm_cue.skin.pupil_dilation + 0.2);

        let starter = FaceInstinct::train_default_starter();
        let mut calm_face = LivingPersonaFace::new(default_cast_member(), starter.clone(), 42);
        let mut panic_face = LivingPersonaFace::new(default_cast_member(), starter, 42);

        let mut calm_out = None;
        let mut panic_out = None;
        for _ in 0..24 {
            calm_out = Some(apply_society_cue_to_face(
                &calm_cue,
                &mut calm_face,
                1.0 / 30.0,
            ));
            panic_out = Some(apply_society_cue_to_face(
                &panic_cue,
                &mut panic_face,
                1.0 / 30.0,
            ));
        }
        let calm_out = calm_out.expect("calm tick output");
        let panic_out = panic_out.expect("panic tick output");

        assert!(panic_out.context.fear > calm_out.context.fear + 0.5);
        assert!(panic_out.context.arousal > calm_out.context.arousal + 0.4);
        assert!(panic_out.context.heart_norm > calm_out.context.heart_norm + 0.4);
        assert!(panic_out.context.valence < calm_out.context.valence - 0.3);
        assert!(panic_out.skin.adrenaline > calm_out.skin.adrenaline + 0.5);
        assert!(panic_out.skin.exertion_sweat > calm_out.skin.exertion_sweat + 0.4);
        assert!(panic_out.skin.blush_intensity > calm_out.skin.blush_intensity + 0.2);
        assert!(panic_out.skin.heart_rate_bpm > calm_out.skin.heart_rate_bpm + 50.0);
        assert!(panic_out.skin.pupil_dilation > calm_out.skin.pupil_dilation + 0.2);
        assert!(
            panic_out.spectral_skin.erythema_index > calm_out.spectral_skin.erythema_index + 0.05
        );
        assert!(
            panic_out.spectral_skin.specular_roughness
                < calm_out.spectral_skin.specular_roughness - 0.1
        );
        assert!(
            facial_tension_score(&panic_out.muscles) > facial_tension_score(&calm_out.muscles) + 0.4
        );

        // Pure non-angry silent terror produces vasoconstrictive fear pallor (`flush < 0`, `pallor > 0`).
        let terror_profile = SocietyCrowdProfile {
            total_people: 120,
            happy: 0.0,
            angry: 0.0,
            panic: 0.95,
            mourn: 0.0,
            density: 0.5,
            distance_m: 8.0,
            ambient_db_spl: 62.0,
        };
        let terror_cue = evaluate_society_persona_cue(
            &SocietyDualCulture::default(),
            &terror_profile,
            traits,
            None,
        );
        assert!(terror_cue.vitals.flush < -0.2);
        assert_eq!(terror_cue.skin.blush_intensity, 0.0);
        let mut terror_face = LivingPersonaFace::new(
            default_cast_member(),
            FaceInstinct::neutral("terror-pallor-probe"),
            7,
        );
        let terror_out = apply_society_cue_to_face(&terror_cue, &mut terror_face, 1.0 / 30.0);
        assert!(terror_out.dermal_flush < -0.2);
        assert!(terror_out.pallor > 0.2);

        // Sung broadcast selects `Delivery::Sung` and `VoiceCue::Sing`.
        let sung_pkt = SocietyAcousticPacket::from_headline(
            99,
            0,
            3,
            false,
            80.0,
            "Sail away over the harbor tide",
        );
        let sung_cue =
            evaluate_society_persona_cue(&calm_dual, &calm_profile, traits, Some(&sung_pkt));
        assert_eq!(sung_cue.delivery, Delivery::Sung);
        assert_eq!(sung_cue.voice_cue, VoiceCue::Sing);
    }

    #[test]
    fn custom_cue_skin_overrides_reach_spectral_skin_coherently() {
        let calm_profile = SocietyCrowdProfile {
            total_people: 20,
            happy: 0.4,
            angry: 0.0,
            panic: 0.0,
            mourn: 0.0,
            density: 0.1,
            distance_m: 15.0,
            ambient_db_spl: DEFAULT_AMBIENT_DB,
        };
        let traits = SocietyTraitProfile {
            skepticism: 80,
            social: 140,
            status: 120,
            impulsive: 100,
            town: 0,
            salt: 1,
        };
        let base_cue = evaluate_society_persona_cue(
            &SocietyDualCulture::default(),
            &calm_profile,
            traits,
            None,
        );

        let eval_once = |cue: &SocietyPersonaCue| {
            let mut face = LivingPersonaFace::new(
                default_cast_member(),
                FaceInstinct::neutral("skin-override-probe"),
                11,
            );
            apply_society_cue_to_face(cue, &mut face, 1.0 / 30.0)
        };
        let base_out = eval_once(&base_cue);

        let mut blush_cue = base_cue;
        blush_cue.skin.blush_intensity = 0.85;
        let blush_out = eval_once(&blush_cue);
        assert!(blush_out.skin.blush_intensity >= 0.85);
        assert!(blush_out.dermal_flush >= 0.85);
        assert!(
            blush_out.spectral_skin.erythema_index > base_out.spectral_skin.erythema_index + 0.15,
            "blush override must raise spectral erythema: override={} vs base={}",
            blush_out.spectral_skin.erythema_index,
            base_out.spectral_skin.erythema_index
        );

        let mut sweat_cue = base_cue;
        sweat_cue.skin.exertion_sweat = 0.90;
        let sweat_out = eval_once(&sweat_cue);
        assert!(sweat_out.skin.exertion_sweat >= 0.90);
        assert!(sweat_out.dermal_sweat >= 0.90);
        assert!(
            sweat_out.spectral_skin.specular_roughness
                < base_out.spectral_skin.specular_roughness - 0.20,
            "sweat override must lower spectral roughness: override={} vs base={}",
            sweat_out.spectral_skin.specular_roughness,
            base_out.spectral_skin.specular_roughness
        );

        let mut hr_cue = base_cue;
        hr_cue.skin.heart_rate_bpm = 195.0;
        let hr_out = eval_once(&hr_cue);
        assert!(hr_out.skin.heart_rate_bpm >= 195.0);
        assert!(hr_out.context.heart_norm > base_out.context.heart_norm + 0.5);
        assert!(
            hr_out.spectral_skin.erythema_index > base_out.spectral_skin.erythema_index + 0.05,
            "heart-rate override must raise spectral erythema: override={} vs base={}",
            hr_out.spectral_skin.erythema_index,
            base_out.spectral_skin.erythema_index
        );

        let mut adren_cue = base_cue;
        adren_cue.skin.adrenaline = 0.95;
        let adren_out = eval_once(&adren_cue);
        assert!(adren_out.skin.adrenaline >= 0.95);
        assert!(adren_out.dermal_veins > base_out.dermal_veins + 0.30);
        assert!(
            adren_out.spectral_skin.erythema_index > base_out.spectral_skin.erythema_index + 0.05,
            "adrenaline override must reach spectral skin: override={} vs base={}",
            adren_out.spectral_skin.erythema_index,
            base_out.spectral_skin.erythema_index
        );

        // Explicit positive blush override on a pale terror cue must override pallor coherently.
        let terror_profile = SocietyCrowdProfile {
            total_people: 120,
            happy: 0.0,
            angry: 0.0,
            panic: 0.95,
            mourn: 0.0,
            density: 0.5,
            distance_m: 8.0,
            ambient_db_spl: 62.0,
        };
        let terror_cue = evaluate_society_persona_cue(
            &SocietyDualCulture::default(),
            &terror_profile,
            traits,
            None,
        );
        let terror_base_out = eval_once(&terror_cue);
        assert!(terror_base_out.pallor > 0.2);

        let mut terror_blush_cue = terror_cue;
        terror_blush_cue.skin.blush_intensity = 0.75;
        let terror_blush_out = eval_once(&terror_blush_cue);
        assert!(terror_blush_out.dermal_flush >= 0.75);
        assert_eq!(terror_blush_out.pallor, 0.0);
        assert!(
            terror_blush_out.spectral_skin.erythema_index
                > terror_base_out.spectral_skin.erythema_index + 0.15
        );
    }

    #[test]
    fn project_acoustic_packets_to_visemes_shout_vs_occluded_masked_whisper_and_degenerate() {
        let graph = SimpleRoadGraph::ring(4, 1);
        let mut society = SocietyState::new(&graph, SupplyLedger::new(50_000, 25_000, 25_000, 80));

        let _ = society.report_incident(
            &graph,
            HostIncident::Fire {
                edge: 0,
                severity_u8: 250,
            },
            None,
        );
        let _ = society.media.broadcast(
            0,
            MemeKind::Rumor,
            OutletKind::Eristagram,
            1,
            "Someone saw smoke by the pier",
        );

        let mut ring = AcousticRing::new();
        assert_eq!(society.collect_acoustics(0, &mut ring), 2);
        let packets: Vec<SocietyAcousticPacket> =
            ring.as_slice().iter().map(packet_from_eris).collect();
        let shout_only = [packets[0]];
        let whisper_only = [packets[1]];
        assert_eq!(shout_only[0].effort_code, 2);
        assert_eq!(whisper_only[0].effort_code, 0);

        let mut spans: Vec<VisemeSpan> = Vec::new();
        let shout_count =
            project_acoustic_packets_to_visemes(&shout_only, 10.0, false, 42.0, &mut spans);
        assert!(shout_count > 0);
        assert_eq!(shout_count, spans.len());
        let mut prev_end = 0.0_f32;
        let mut saw_non_silent = false;
        for span in &spans {
            assert!(span.phoneme_id <= MAX_VISEME_ID);
            assert_clean_f32(span.start_s, "span.start_s");
            assert_clean_f32(span.end_s, "span.end_s");
            assert!(span.start_s >= prev_end - 1e-6);
            assert!(span.end_s > span.start_s);
            if span.phoneme_id > 0 {
                saw_non_silent = true;
            }
            prev_end = span.end_s;
        }
        assert!(saw_non_silent);

        let cap_before = spans.capacity();
        // Occluded whisper is attenuated below threshold and clears `spans` cleanly.
        assert_eq!(
            project_acoustic_packets_to_visemes(&whisper_only, 6.0, true, 38.0, &mut spans),
            0
        );
        assert!(spans.is_empty());
        assert_eq!(spans.capacity(), cap_before);

        // Ambient-masked whisper also emits 0 spans.
        assert_eq!(
            project_acoustic_packets_to_visemes(&whisper_only, 2.0, false, 65.0, &mut spans),
            0
        );
        assert!(spans.is_empty());

        // Degenerate NaN/Inf/invalid-UTF-8/out-of-range viseme hints remain safe and bounded.
        let bad_dual = SocietyDualCulture {
            channels: [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.0,
                f32::NAN,
                f32::INFINITY,
                -5.0,
                f32::NAN,
            ],
        };
        let bad_profile = SocietyCrowdProfile {
            total_people: u32::MAX,
            happy: -0.0,
            angry: f32::NAN,
            panic: f32::INFINITY,
            mourn: f32::NEG_INFINITY,
            density: f32::NAN,
            distance_m: f32::NEG_INFINITY,
            ambient_db_spl: f32::NAN,
        };
        let bad_pkt = SocietyAcousticPacket {
            meme_id: u32::MAX,
            town: u16::MAX,
            effort_code: u8::MAX,
            barge_in: true,
            range_m: f32::NAN,
            headline_bytes: [0xFF; 96],
            headline_len: u8::MAX,
            viseme_hints: [u8::MAX, 200, 15, 0, 10, 0, 0, 0],
        };

        assert_eq!(
            project_acoustic_packets_to_visemes(&[bad_pkt], f32::NAN, false, 38.0, &mut spans),
            0
        );
        assert_eq!(
            project_acoustic_packets_to_visemes(&[bad_pkt], 2.0, false, f32::INFINITY, &mut spans),
            0
        );
        assert_eq!(
            project_acoustic_packets_to_visemes(&[], 2.0, false, 38.0, &mut spans),
            0
        );

        let fallback_count =
            project_acoustic_packets_to_visemes(&[bad_pkt], 2.0, false, 38.0, &mut spans);
        assert_eq!(fallback_count, 4);
        assert!(spans.iter().all(|s| s.phoneme_id <= MAX_VISEME_ID));
        assert_eq!(spans[0].phoneme_id, MAX_VISEME_ID);
        assert_eq!(spans[3].phoneme_id, 10);

        let traits = SocietyTraitProfile::from_resident(1337, 2);
        let bad_cue =
            evaluate_society_persona_cue(&bad_dual, &bad_profile, traits, Some(&bad_pkt));
        assert_clean_f32(bad_cue.culture_affinity, "culture_affinity");
        assert_clean_f32(bad_cue.gait_urgency, "gait_urgency");
        assert_clean_f32(bad_cue.vitals.heart_bpm, "vitals.heart_bpm");
        assert_clean_f32(bad_cue.vitals.flush, "vitals.flush");
        assert_clean_f32(bad_cue.vitals.sweat, "vitals.sweat");
        assert_clean_f32(bad_cue.skin.heart_rate_bpm, "skin.heart_rate_bpm");
        assert_clean_f32(bad_cue.skin.adrenaline, "skin.adrenaline");
        assert_clean_f32(bad_cue.skin.exertion_sweat, "skin.exertion_sweat");
        assert_clean_f32(bad_cue.skin.blush_intensity, "skin.blush_intensity");
        assert_eq!(bad_cue.viseme_id, MAX_VISEME_ID);

        let mut bad_face = LivingPersonaFace::new(
            default_cast_member(),
            FaceInstinct::neutral("bad-probe"),
            1,
        );
        let bad_out = apply_society_cue_to_face(&bad_cue, &mut bad_face, f32::NAN);
        assert!(bad_out.skin.heart_rate_bpm.is_finite());
        assert!(bad_out.skin.adrenaline.is_finite());
        assert!(bad_out.skin.exertion_sweat.is_finite());
        assert!(bad_out.skin.blush_intensity.is_finite());
        assert!(bad_out.dermal_flush.is_finite());
        assert!(bad_out.dermal_sweat.is_finite());
        assert!(bad_out.pallor.is_finite());
        assert!(bad_out.context.to_array().iter().all(|v| v.is_finite()));
        assert!(bad_out.spectral_skin.albedo_rgb.iter().all(|v| v.is_finite()));
    }
}
