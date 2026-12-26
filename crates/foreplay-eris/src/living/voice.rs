//! Shared low-weight contracts for plain bad-hour memory, emergent speech acts,
//! memes/media, and backend-agnostic voice synthesis (Ursula speech or Tier-0
//! prosodic audio). Zero GPU, zero LLM, zero external dependencies.

use crate::living::land::PlaceId;
use crate::living::life::Id;
use crate::living::story::EventId;
use serde::{Deserialize, Serialize};

/// Eight 3-hour bins across the 24-hour day (00-03 .. 21-24).
pub const BAD_HOUR_BINS: usize = 8;

/// Plain 8-byte memory of bad hours at one place (for animals and people).
///
/// Replaces heavyweight learned models (dropped after the watering-hole test:
/// plain 8-slot memory beat Soma on dusk, adaptive, and memory cost).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(C)]
pub struct BadHourMemory {
    /// Quantized danger score per 3-hour bin (`0` = safe, `255` = avoid).
    pub bins: [u8; BAD_HOUR_BINS],
}

impl BadHourMemory {
    #[inline]
    pub fn bin_of(hour: f32) -> usize {
        if !hour.is_finite() {
            return 0;
        }
        let h = hour.rem_euclid(24.0);
        ((h / 3.0).floor() as usize).min(BAD_HOUR_BINS - 1)
    }

    #[inline]
    pub fn bin_center_hour(bin: usize) -> f32 {
        (bin.min(BAD_HOUR_BINS - 1) as f32) * 3.0 + 1.5
    }

    /// Record a bad experience at `hour` (`amount` in `0.0..=1.0`).
    pub fn record_bad(&mut self, hour: f32, amount: f32) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let idx = Self::bin_of(hour);
        let delta = (amount.clamp(0.0, 1.0) * 255.0).round() as u16;
        self.bins[idx] = (self.bins[idx] as u16 + delta).min(255) as u8;
    }

    /// Record a bad experience with gentle neighbor spill (`neighbor_share` in `0.0..=0.5`).
    pub fn record_bad_smooth(&mut self, hour: f32, amount: f32, neighbor_share: f32) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let idx = Self::bin_of(hour);
        self.record_bad(hour, amount);
        let spill = amount * neighbor_share.clamp(0.0, 0.5);
        if spill > 0.0 {
            let prev = (idx + BAD_HOUR_BINS - 1) % BAD_HOUR_BINS;
            let next = (idx + 1) % BAD_HOUR_BINS;
            let add = (spill.clamp(0.0, 1.0) * 255.0).round() as u16;
            self.bins[prev] = (self.bins[prev] as u16 + add).min(255) as u8;
            self.bins[next] = (self.bins[next] as u16 + add).min(255) as u8;
        }
    }

    /// Exponential decay toward zero (`keep` in `0.0..=1.0`, e.g. `0.90` per day).
    pub fn decay(&mut self, keep: f32) {
        let k = if keep.is_finite() {
            keep.clamp(0.0, 1.0)
        } else {
            1.0
        };
        for b in &mut self.bins {
            *b = ((*b as f32) * k).round().clamp(0.0, 255.0) as u8;
        }
    }

    /// Merge another individual's memory (e.g., herd/friend warning) at weight `share` (`0.0..=1.0`).
    pub fn share_from(&mut self, other: &Self, share: f32) {
        let s = if share.is_finite() {
            share.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for (dst, &src) in self.bins.iter_mut().zip(&other.bins) {
            let blended = (*dst as f32).max(src as f32 * s);
            *dst = blended.round().clamp(0.0, 255.0) as u8;
        }
    }

    /// Danger score in `0.0..=1.0` at `hour`.
    #[inline]
    pub fn risk_at(&self, hour: f32) -> f32 {
        self.bins[Self::bin_of(hour)] as f32 / 255.0
    }

    /// Peak danger bin and score, if any bin is nonzero.
    pub fn worst_bin(&self) -> Option<(usize, f32)> {
        let mut best_i = 0usize;
        let mut best_v = 0u8;
        for (i, &v) in self.bins.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        (best_v > 0).then_some((best_i, best_v as f32 / 255.0))
    }

    /// Deterministic per-individual hour offset in `[-jitter_hours, +jitter_hours]`.
    /// Breaks the herd-synchrony trap where all individuals dodge into the same bin.
    #[inline]
    pub fn jitter_offset_hours(seed: u64, jitter_hours: f32) -> f32 {
        if !jitter_hours.is_finite() || jitter_hours <= 0.0 {
            return 0.0;
        }
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * jitter_hours
    }

    /// Pick the lowest-cost hour to visit, balancing preference distance against remembered risk
    /// and deterministic individual jitter.
    pub fn best_hour(
        &self,
        preferred: f32,
        seed: u64,
        jitter_hours: f32,
        risk_weight: f32,
        pref_weight: f32,
    ) -> f32 {
        let jitter = Self::jitter_offset_hours(seed, jitter_hours);
        let pref = preferred.rem_euclid(24.0);
        let rw = if risk_weight.is_finite() {
            risk_weight.max(0.0)
        } else {
            1.0
        };
        let pw = if pref_weight.is_finite() {
            pref_weight.max(0.0)
        } else {
            0.05
        };

        let mut best_h = (pref + jitter).rem_euclid(24.0);
        let mut best_cost = f32::INFINITY;
        for bin in 0..BAD_HOUR_BINS {
            let center = Self::bin_center_hour(bin);
            let mut dist = (center - pref).abs();
            if dist > 12.0 {
                dist = 24.0 - dist;
            }
            let risk = self.bins[bin] as f32 / 255.0;
            // Small per-bin deterministic tie-break breaks synchrony when several bins are safe.
            let tie = Self::jitter_offset_hours(seed ^ (bin as u64).wrapping_mul(0x517C_C1B7), 0.04);
            let cost = risk * rw + (dist / 12.0) * pw + tie;
            if cost < best_cost {
                best_cost = cost;
                best_h = (center + jitter).rem_euclid(24.0);
            }
        }
        best_h
    }
}

/// Stable identifier for a meme, news bulletin, commercial, or Eristagram trend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MemeId(pub u32);

/// Stable identifier for a town radio/TV/feed outlet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct OutletId(pub u16);

/// Deterministic voice identity handle mapped onto Ursula's voice/shell roster or Tier-0 synth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VoiceId(pub u32);

impl VoiceId {
    /// Derive a stable, varied speaker identity from a world seed and entity id.
    #[inline]
    pub fn for_being(seed: u64, id: Id) -> Self {
        let mut z = seed ^ (u64::from(id)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        Self((z >> 32) as u32)
    }
}

/// Social register selecting wording, politeness, and disclosure level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Register {
    CloseFriend,
    Neutral,
    Stranger,
    Distrustful,
    Rival,
    Authority,
}

impl Register {
    pub const ALL: [Self; 6] = [
        Self::CloseFriend,
        Self::Neutral,
        Self::Stranger,
        Self::Distrustful,
        Self::Rival,
        Self::Authority,
    ];
}

/// Compact typed speech intent generated from Eris state (no LLM, no static tree).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeechAct {
    Gossip { event: EventId, twisted: bool },
    WarnPlaceHour { place: PlaceId, hour_bin: u8 },
    AskLoan,
    PayBack,
    Accuse { about: Id, event: EventId },
    Deflect,
    ComplainPrice { town: u16 },
    PraisePlace { place: PlaceId },
    Flirt,
    BreakUp,
    Apologize,
    CallOutDanger { place: PlaceId },
    MemeQuote { meme: MemeId, ironic: bool },
    SharePost { meme: MemeId },
    NewsHeadline { meme: MemeId, outlet: OutletId },
    SmallTalk,
    AskAboutEvent { event: EventId },
    ReactMood,
}

/// Exact provenance backing a spoken line so `talk_audit` verifies zero hallucinations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClaimSource {
    Event(EventId),
    Hearsay {
        event: EventId,
        passed: u8,
        twisted: bool,
    },
    BadHour {
        place: PlaceId,
        hour_bin: u8,
    },
    MarketPrice {
        town: u16,
        price_cents: i64,
    },
    Meme(MemeId),
    PlaceState(PlaceId),
    AmbientState,
}

/// Backend-agnostic speech utterance emitted by Eris for Ursula speech (`VOXVOC02-VOCAL-V3`)
/// or Tier-0 prosodic formant synthesis + `foreplay-motion::speech` lip-sync.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpeakLine {
    pub speaker: Id,
    pub listener: Option<Id>,
    pub voice: VoiceId,
    pub text: String,
    pub act: SpeechAct,
    pub register: Register,
    pub source: ClaimSource,
    /// `[happy, sad, angry, afraid, disgusted, surprised, pain]` matching `inner::Feels::all()`.
    pub feels: [f32; 7],
    /// Relative speech rate (`0.7` tired .. `1.35` panicked).
    pub pace: f32,
    /// Pitch shift multiplier (`0.8` .. `1.25`).
    pub pitch: f32,
    /// Drunken/exhausted articulation slur (`0.0` .. `1.0`).
    pub slurry: f32,
    /// Breathiness / stress noise (`0.0` .. `1.0`).
    pub breath: f32,
    /// Volume multiplier (`0.4` hushed .. `1.4` shouting).
    pub volume: f32,
    /// Estimated spoken duration in seconds (for turn-taking & `TalkSession` pacing).
    pub duration_s: f32,
}

impl SpeakLine {
    /// Whether this line is safe to cache as a reusable clip (broadcasts/ads/memes)
    /// vs. unique emergent dialogue that should stream live when near the player.
    #[inline]
    pub fn is_cacheable(&self) -> bool {
        matches!(
            self.act,
            SpeechAct::NewsHeadline { .. }
                | SpeechAct::MemeQuote { .. }
                | SpeechAct::SmallTalk
                | SpeechAct::ReactMood
        )
    }

    /// Rough spoken duration estimate from text length and `pace` (seconds).
    pub fn estimate_duration_s(text: &str, pace: f32) -> f32 {
        let words = text.split_whitespace().count().max(1) as f32;
        let p = if pace.is_finite() {
            pace.clamp(0.5, 2.0)
        } else {
            1.0
        };
        // ~2.6 words/s natural conversational cadence + tiny clause settle.
        ((words / (2.6 * p)) + 0.25).clamp(0.45, 18.0)
    }
}
