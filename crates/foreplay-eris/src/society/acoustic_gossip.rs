// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 4 — **Acoustic Gossip Bridge** (`TownMedia` → zero-alloc voice packet)
//! & **Closed-Loop Inverse-Square Crowd Acoustics** (`CrowdAcousticProfile`).
//!
//! Matches `foreplay-audio::VoiceEffort::range_m()` (`Whisper=8 m`,
//! `Conversational=45 m`, `Shouting=90 m`, `Sung=80 m`) and
//! `foreplay-audio::CrowdMoodHistogram` with zero cross-crate dependency,
//! zero heap allocs, UTF-8 safe headline bytes, canonical `0..=14` viseme
//! hints, `barge_in` suppressed for debunked negative alerts, and inverse-square
//! SPL masking against live town crowd & traffic noise.

use std::cmp::Ordering;

use super::culture_field::DualCultureField;
use super::media::{ActiveMeme, MAX_ACTIVE_MEMES, MemeKind, TownMedia};
use crate::acoustic::{
    ALERT_AUDIBILITY_THRESHOLD, CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, SHOUT_DB_SPL,
    SUNG_DB_SPL, WHISPER_DB_SPL, audibility, hearing_range_m,
};
use crate::living::rumor::{
    PatronRumorState, RING_SLOTS, RumorSlot, TOPIC_FLAG_DANGER, TOPIC_FLAG_FLIRT,
    TOPIC_FLAG_MAJOR, VenueRumorRing,
};

/// Fixed per-town voice staging capacity matching [`MAX_ACTIVE_MEMES`].
pub const ACOUSTIC_RING_CAP: usize = 32;

const SEEN_RING_CAP: usize = 64;
const MAX_CROWD_DISTANCE_M: f32 = 2_000.0;
const MAX_CROWD_AMBIENT_DB: f32 = 82.0;
const MAX_VENUE_NOISE_BOOST_DB: f32 = 18.0;

const _: () = assert!(ACOUSTIC_RING_CAP == MAX_ACTIVE_MEMES);
const _: () = assert!(ACOUSTIC_RING_CAP <= 32);
const _: () = assert!(RING_SLOTS <= ACOUSTIC_RING_CAP);

#[inline]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Closed-loop crowd mood and ambient sound-pressure summary for a town.
///
/// Field-for-field compatible with `foreplay-audio::CrowdMoodHistogram`
/// (first 7 fields) plus the closed-loop inverse-square `ambient_db_spl`
/// noise floor in `DEFAULT_AMBIENT_DB..=82.0`, with zero cross-crate coupling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct CrowdAcousticProfile {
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

const _: () = assert!(std::mem::size_of::<CrowdAcousticProfile>() == 32);

/// Derives a closed-loop [`CrowdAcousticProfile`] (mood histogram + inverse-square
/// `ambient_db_spl` floor) from a town's [`DualCultureField`], mean road congestion,
/// live `barge_in` count, population, and listener distance.
///
/// Sanitizes all non-finite inputs (`NaN`/`±inf`): invalid mood or congestion
/// values become `0.0`, while non-finite `distance_m` clamps to `2_000.0` m
/// (matching `foreplay-audio::CrowdMoodHistogram::sanitize`).
#[must_use]
pub fn town_crowd_acoustic_profile(
    dual: &DualCultureField,
    mean_congestion: f32,
    barge_in_count: u32,
    total_people: u32,
    distance_m: f32,
) -> CrowdAcousticProfile {
    let raw_cong = finite_or_zero(mean_congestion);
    let cong = if raw_cong > 0.0 { raw_cong.min(1.0) } else { 0.0 };
    let dist = if distance_m.is_finite() {
        let clamped = distance_m.clamp(0.0, MAX_CROWD_DISTANCE_M);
        if clamped == 0.0 { 0.0 } else { clamped }
    } else {
        MAX_CROWD_DISTANCE_M
    };

    let raw_c0 = finite_or_zero(dual.channels[0]);
    let c0 = if raw_c0 > 0.0 { raw_c0.min(1.0) } else { 0.0 };
    let c1 = finite_or_zero(dual.channels[1]);
    let c2 = finite_or_zero(dual.channels[2]);
    let c3 = finite_or_zero(dual.channels[3]);
    let c4 = finite_or_zero(dual.channels[4]);

    let pos_sum = f64::from(c1) + f64::from(c2) + f64::from(c3);
    let pos_social = if pos_sum > 0.0 {
        pos_sum.min(1.0) as f32
    } else {
        0.0
    };
    let backlash = if c4 < 0.0 { (-c4).min(1.0) } else { 0.0 };
    let alert_pressure =
        ((barge_in_count as f32 / 4.0) + dual.interrupt_ratio() * 0.5).clamp(0.0, 1.0);

    let happy =
        (pos_social * (1.0 - 0.5 * backlash) * (1.0 - 0.5 * alert_pressure)).clamp(0.0, 1.0);
    let angry = (backlash * 0.75 + cong * 0.35).clamp(0.0, 1.0);
    let panic = (alert_pressure * 0.65 + c0 * 0.45 + cong * 0.25).clamp(0.0, 1.0);
    let mourn = (backlash * 0.40 * (1.0 - alert_pressure * 0.5)).clamp(0.0, 1.0);
    let density = ((total_people as f32 / 1_000.0).sqrt().clamp(0.0, 1.0)
        * (0.65 + 0.35 * cong))
        .clamp(0.0, 1.0);

    let ambient_db_spl = if total_people == 0 && cong == 0.0 && barge_in_count == 0 {
        DEFAULT_AMBIENT_DB
    } else {
        let crowd_base = if total_people > 0 {
            42.0 + 10.0 * (total_people as f32).log10()
                + 14.0 * panic
                + 10.0 * angry
                + 5.0 * happy
        } else {
            DEFAULT_AMBIENT_DB
        };
        let traffic_db = DEFAULT_AMBIENT_DB + 26.0 * cong;
        let source_at_d =
            crowd_base.max(traffic_db) - 20.0 * dist.max(1.0).log10() + 12.0 * density;
        source_at_d.clamp(DEFAULT_AMBIENT_DB, MAX_CROWD_AMBIENT_DB)
    };

    CrowdAcousticProfile {
        total_people,
        happy,
        angry,
        panic,
        mourn,
        density,
        distance_m: dist,
        ambient_db_spl,
    }
}

const EMPTY_BROADCAST: AcousticBroadcast = AcousticBroadcast {
    meme_id: 0,
    town: 0,
    effort_code: 0,
    barge_in: false,
    range_m: 0.0,
    headline_bytes: [0u8; 96],
    headline_len: 0,
    viseme_hints: [0u8; 8],
};

/// Zero-alloc voice packet sized for direct handoff to `VoiceStreamPool` / `NpcVoice`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticBroadcast {
    pub meme_id: u32,
    pub town: u16,
    /// `0=Whisper (8 m), 1=Conversational (45 m), 2=Shouting (90 m), 3=Sung (80 m)`.
    pub effort_code: u8,
    /// `true` when non-debunked breaking news/alerts should call `VoiceStreamPool::barge_in`.
    pub barge_in: bool,
    /// Audible reach in metres matching `foreplay-audio::VoiceEffort`.
    pub range_m: f32,
    pub headline_bytes: [u8; 96],
    pub headline_len: u8,
    /// Deterministic `0..=14` mouth-animation starter hints for instant lip-lock.
    pub viseme_hints: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<AcousticBroadcast>() == 120);

impl AcousticBroadcast {
    /// Builds a zero-alloc voice packet from an [`ActiveMeme`].
    #[must_use]
    pub fn from_meme(m: &ActiveMeme) -> Self {
        let live_urgent = m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0;
        let (effort_code, barge_in, range_m) = match m.kind {
            MemeKind::News | MemeKind::TrafficAlert | MemeKind::SupplyAlert => {
                (2, live_urgent, 90.0)
            }
            MemeKind::Rumor => (0, false, 8.0),
            MemeKind::ProductAd | MemeKind::Cultural => (1, false, 45.0),
        };
        let mut headline_bytes = [0u8; 96];
        let mut end = m.headline.len().min(96);
        while end > 0 && !m.headline.is_char_boundary(end) {
            end -= 1;
        }
        headline_bytes[..end].copy_from_slice(&m.headline.as_bytes()[..end]);
        let viseme_hints = ascii_viseme_hints(&headline_bytes[..end]);
        Self {
            meme_id: m.id,
            town: m.town,
            effort_code,
            barge_in,
            range_m,
            headline_bytes,
            headline_len: end as u8,
            viseme_hints,
        }
    }

    /// Builds a zero-alloc voice packet from a [`RumorSlot`].
    ///
    /// - [`TOPIC_FLAG_DANGER`] | [`TOPIC_FLAG_MAJOR`] maps to `Shouting` (`88 dB`, `90 m`, `barge_in = true`).
    /// - [`TOPIC_FLAG_FLIRT`] maps to `Whisper` (`40 dB`, `8 m`, `barge_in = false`).
    /// - Normal gossip maps to `Conversational` (`62 dB`, `45 m`, `barge_in = false`).
    ///
    /// Deterministically hashes `slot` fields into a non-zero `meme_id` and guarantees
    /// finite floats and valid UTF-8 `headline_bytes`.
    #[must_use]
    pub fn from_rumor_slot(slot: RumorSlot, town: u16, headline: &str) -> Self {
        let flags = slot.topic_hash_u16;
        let (effort_code, barge_in, range_m) =
            if (flags & (TOPIC_FLAG_DANGER | TOPIC_FLAG_MAJOR)) != 0 {
                (2u8, true, 90.0_f32)
            } else if (flags & TOPIC_FLAG_FLIRT) != 0 {
                (0u8, false, 8.0_f32)
            } else {
                (1u8, false, 45.0_f32)
            };
        let mut headline_bytes = [0u8; 96];
        let mut end = headline.len().min(96);
        while end > 0 && !headline.is_char_boundary(end) {
            end -= 1;
        }
        headline_bytes[..end].copy_from_slice(&headline.as_bytes()[..end]);
        let viseme_hints = ascii_viseme_hints(&headline_bytes[..end]);
        Self {
            meme_id: rumor_slot_meme_id(slot),
            town,
            effort_code,
            barge_in,
            range_m: finite_or_zero(range_m),
            headline_bytes,
            headline_len: end as u8,
            viseme_hints,
        }
    }

    /// Valid UTF-8 headline view (clamped against mutated `headline_len > 96`).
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
    /// `crowd_ambient_db`, subtracting `WALL_OCCLUSION_DB` (`18 dB`) when occluded.
    #[inline]
    #[must_use]
    pub fn effective_range_m(&self, occluded: bool, crowd_ambient_db: f32) -> f32 {
        hearing_range_m(self.db_spl_1m(), occluded, crowd_ambient_db)
    }

    /// Smooth perceptual audibility in `[0.0, 1.0]` at `distance_m` against
    /// `crowd_ambient_db`, subtracting `WALL_OCCLUSION_DB` (`18 dB`) when occluded.
    #[inline]
    #[must_use]
    pub fn audibility_at(&self, distance_m: f32, occluded: bool, crowd_ambient_db: f32) -> f32 {
        audibility(self.db_spl_1m(), distance_m, occluded, crowd_ambient_db)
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
}

/// Maps up to 8 headline letters to valid canonical `0..=14` Foreplay viseme IDs.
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

impl Default for AcousticBroadcast {
    fn default() -> Self {
        EMPTY_BROADCAST
    }
}

#[inline]
fn normalized_range(range_m: f32) -> f32 {
    if !range_m.is_finite() {
        f32::NEG_INFINITY
    } else if range_m == 0.0 {
        0.0
    } else {
        range_m
    }
}

#[inline]
fn priority_cmp(a: &AcousticBroadcast, b: &AcousticBroadcast) -> Ordering {
    a.barge_in
        .cmp(&b.barge_in)
        .then_with(|| normalized_range(a.range_m).total_cmp(&normalized_range(b.range_m)))
        .then_with(|| a.meme_id.cmp(&b.meme_id))
}

/// Deterministic non-zero `meme_id` hash over all fields of a [`RumorSlot`].
#[inline]
fn rumor_slot_meme_id(slot: RumorSlot) -> u32 {
    let ts_bits = if slot.timestamp_s.is_finite() {
        if slot.timestamp_s == 0.0 {
            0.0_f32.to_bits()
        } else {
            slot.timestamp_s.to_bits()
        }
    } else {
        0
    };
    let mut h = 0x811c_9dc5_u32;
    let mix = |h: &mut u32, v: u32| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0193);
    };
    mix(&mut h, slot.event_id);
    mix(
        &mut h,
        (u32::from(slot.salience_u16) << 16) | u32::from(slot.topic_hash_u16),
    );
    mix(&mut h, slot.origin_who);
    mix(&mut h, ts_bits);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    if h == 0 { 1 } else { h }
}

/// 2-bit 64-bit Bloom signature for a non-zero `meme_id`.
#[inline]
const fn seen_bloom_bits(meme_id: u32) -> u64 {
    if meme_id == 0 {
        return 0;
    }
    let h1 = meme_id.wrapping_mul(0x9e37_79b1) >> 26;
    let h2 = meme_id.wrapping_mul(0x85eb_ca6b) >> 26;
    (1u64 << h1) | (1u64 << h2)
}

#[inline]
const fn headline_for_rumor_flags(flags: u16) -> &'static str {
    if (flags & TOPIC_FLAG_DANGER) != 0 {
        "danger alert in venue"
    } else if (flags & TOPIC_FLAG_MAJOR) != 0 {
        "major news in venue"
    } else if (flags & TOPIC_FLAG_FLIRT) != 0 {
        "quiet romantic whisper"
    } else {
        "local venue gossip"
    }
}

#[inline]
fn rumor_slot_from_acoustic(pkt: &AcousticBroadcast, now_s: f32) -> RumorSlot {
    let (flags, salience) = if pkt.barge_in || pkt.effort_code == 2 {
        if pkt.barge_in {
            (TOPIC_FLAG_DANGER | TOPIC_FLAG_MAJOR, 0.90_f32)
        } else {
            (TOPIC_FLAG_DANGER, 0.75_f32)
        }
    } else if pkt.effort_code == 0 {
        (TOPIC_FLAG_FLIRT, 0.40_f32)
    } else if pkt.effort_code == 3 {
        (TOPIC_FLAG_MAJOR, 0.60_f32)
    } else {
        (0u16, 0.50_f32)
    };
    let low_hash = ((pkt.meme_id.wrapping_mul(0x9e37_79b1) >> 16) as u16 ^ pkt.town) & 0x1FFF;
    let ts = if now_s == 0.0 { 0.0 } else { now_s };
    RumorSlot::new(pkt.meme_id, salience, low_hash | flags, ts, u32::from(pkt.town))
}

#[inline]
fn packet_audible_to_patron(
    pkt: &AcousticBroadcast,
    distance_m: f32,
    occluded: bool,
    crowd_ambient_db: f32,
) -> bool {
    if pkt.effort_code == 0 {
        pkt.audibility_at(distance_m, occluded, crowd_ambient_db) > 0.0
    } else {
        pkt.alerts_listener_at(distance_m, occluded, crowd_ambient_db)
    }
}

/// Zero-alloc, fixed-capacity voice stream staging ring with inline 64-ID dedup history
/// and a 64-bit Bloom pre-filter for 1-cycle negative lookups.
///
/// Holds up to [`ACOUSTIC_RING_CAP`] prioritized [`AcousticBroadcast`] packets
/// inline with zero heap allocations per tick and remembers the last 64 aired
/// non-zero meme IDs so live alerts and ambient chatter do not re-trigger every
/// frame.
#[derive(Clone, Debug)]
pub struct AcousticRing {
    slots: [AcousticBroadcast; ACOUSTIC_RING_CAP],
    len: usize,
    seen_ids: [u32; SEEN_RING_CAP],
    seen_head: usize,
    seen_count: usize,
    seen_bloom: u64,
}

impl Default for AcousticRing {
    fn default() -> Self {
        Self::new()
    }
}

impl AcousticRing {
    /// Creates an empty voice staging ring with an empty dedup history.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [EMPTY_BROADCAST; ACOUSTIC_RING_CAP],
            len: 0,
            seen_ids: [0; SEEN_RING_CAP],
            seen_head: 0,
            seen_count: 0,
            seen_bloom: 0,
        }
    }

    /// Clears queued packets while preserving the `seen_ids` dedup history.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Clears both queued packets and the `seen_ids` dedup history.
    pub fn reset_dedup(&mut self) {
        self.len = 0;
        self.seen_ids = [0; SEEN_RING_CAP];
        self.seen_head = 0;
        self.seen_count = 0;
        self.seen_bloom = 0;
    }

    /// Current 64-bit Bloom pre-filter mask covering the active `seen_ids` window.
    #[must_use]
    #[inline]
    pub const fn seen_bloom(&self) -> u64 {
        self.seen_bloom
    }

    /// Number of queued voice packets currently staged in the ring.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no voice packets are currently queued.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Prioritized slice of queued packets (highest priority first).
    #[must_use]
    pub fn as_slice(&self) -> &[AcousticBroadcast] {
        &self.slots[..self.len]
    }

    /// Returns `true` if any queued packet requests an urgent `barge_in`.
    #[must_use]
    pub fn has_barge_in(&self) -> bool {
        self.len > 0 && self.slots[0].barge_in
    }

    #[inline]
    fn was_seen_in(
        seen_ids: &[u32; SEEN_RING_CAP],
        seen_count: usize,
        seen_bloom: u64,
        meme_id: u32,
    ) -> bool {
        if seen_count == 0 || meme_id == 0 {
            return false;
        }
        let bits = seen_bloom_bits(meme_id);
        if (seen_bloom & bits) != bits {
            return false;
        }
        let n = seen_count.min(SEEN_RING_CAP);
        seen_ids[..n].contains(&meme_id)
    }

    #[inline]
    fn mark_seen_in(
        seen_ids: &mut [u32; SEEN_RING_CAP],
        seen_head: &mut usize,
        seen_count: &mut usize,
        seen_bloom: &mut u64,
        meme_id: u32,
    ) {
        if meme_id == 0 || Self::was_seen_in(seen_ids, *seen_count, *seen_bloom, meme_id) {
            return;
        }
        let overwrote = *seen_count >= SEEN_RING_CAP;
        seen_ids[*seen_head] = meme_id;
        *seen_head = (*seen_head + 1) % SEEN_RING_CAP;
        if overwrote {
            let mut bloom = 0u64;
            for &id in &*seen_ids {
                bloom |= seen_bloom_bits(id);
            }
            *seen_bloom = bloom;
        } else {
            *seen_count += 1;
            *seen_bloom |= seen_bloom_bits(meme_id);
        }
    }

    /// Returns `true` if `meme_id` (`!= 0`) is present in the 64-slot dedup ring.
    #[must_use]
    #[inline]
    pub fn was_seen(&self, meme_id: u32) -> bool {
        Self::was_seen_in(&self.seen_ids, self.seen_count, self.seen_bloom, meme_id)
    }

    /// Records `meme_id` (`!= 0`) in the 64-slot dedup ring without duplicating existing IDs.
    #[inline]
    pub fn mark_seen(&mut self, meme_id: u32) {
        Self::mark_seen_in(
            &mut self.seen_ids,
            &mut self.seen_head,
            &mut self.seen_count,
            &mut self.seen_bloom,
            meme_id,
        );
    }

    /// Inserts `pkt` keeping live `barge_in` packets first, then higher finite
    /// `range_m`, then newer `meme_id`.
    ///
    /// Evicts the lowest-priority tail when full; returns `false` only when full
    /// with strictly higher-priority packets.
    #[inline]
    pub fn push_prioritized(&mut self, pkt: AcousticBroadcast) -> bool {
        if self.len == 0 {
            self.slots[0] = pkt;
            self.len = 1;
            return true;
        }
        let tail_idx = self.len - 1;
        let tail_cmp = priority_cmp(&self.slots[tail_idx], &pkt);
        if self.len < ACOUSTIC_RING_CAP {
            if tail_cmp != Ordering::Less {
                self.slots[self.len] = pkt;
                self.len += 1;
                return true;
            }
            let pos = self.slots[..self.len]
                .partition_point(|existing| priority_cmp(existing, &pkt) != Ordering::Less);
            self.slots.copy_within(pos..self.len, pos + 1);
            self.slots[pos] = pkt;
            self.len += 1;
            true
        } else {
            match tail_cmp {
                Ordering::Greater => false,
                Ordering::Equal => {
                    self.slots[ACOUSTIC_RING_CAP - 1] = pkt;
                    true
                }
                Ordering::Less => {
                    let pos = self.slots[..ACOUSTIC_RING_CAP]
                        .partition_point(|existing| priority_cmp(existing, &pkt) != Ordering::Less);
                    if pos < ACOUSTIC_RING_CAP - 1 {
                        self.slots.copy_within(pos..(ACOUSTIC_RING_CAP - 1), pos + 1);
                    }
                    self.slots[pos] = pkt;
                    true
                }
            }
        }
    }

    /// Invokes `f` on up to `max_packets` highest-priority queued packets, marks
    /// each aired meme ID as seen, and compacts remaining packets in-place.
    pub fn drain_up_to(
        &mut self,
        max_packets: usize,
        mut f: impl FnMut(&AcousticBroadcast),
    ) -> usize {
        let count = max_packets.min(self.len);
        if count == 0 {
            return 0;
        }
        for pkt in &self.slots[..count] {
            f(pkt);
            Self::mark_seen_in(
                &mut self.seen_ids,
                &mut self.seen_head,
                &mut self.seen_count,
                &mut self.seen_bloom,
                pkt.meme_id,
            );
        }
        let remaining = self.len - count;
        if remaining > 0 {
            self.slots.copy_within(count..self.len, 0);
        }
        self.len = remaining;
        count
    }

    /// Copies every queued packet with
    /// [`AcousticBroadcast::alerts_listener_at`]`(distance_m, occluded, crowd_ambient_db)`
    /// into `out` in priority order, clearing `out`'s previously queued packets
    /// while preserving `out`'s `seen_ids` dedup history. Zero heap allocations.
    pub fn filter_audible(
        &self,
        distance_m: f32,
        occluded: bool,
        crowd_ambient_db: f32,
        out: &mut AcousticRing,
    ) -> usize {
        out.clear();
        if self.len == 0 || !distance_m.is_finite() || !crowd_ambient_db.is_finite() {
            return 0;
        }
        if self.len <= 4 {
            let mut n = 0usize;
            for &pkt in self.as_slice() {
                if pkt.alerts_listener_at(distance_m, occluded, crowd_ambient_db) {
                    out.slots[n] = pkt;
                    n += 1;
                }
            }
            out.len = n;
            return n;
        }
        let pass = [
            audibility(WHISPER_DB_SPL, distance_m, occluded, crowd_ambient_db)
                >= ALERT_AUDIBILITY_THRESHOLD,
            audibility(CONVERSATION_DB_SPL, distance_m, occluded, crowd_ambient_db)
                >= ALERT_AUDIBILITY_THRESHOLD,
            audibility(SHOUT_DB_SPL, distance_m, occluded, crowd_ambient_db)
                >= ALERT_AUDIBILITY_THRESHOLD,
            audibility(SUNG_DB_SPL, distance_m, occluded, crowd_ambient_db)
                >= ALERT_AUDIBILITY_THRESHOLD,
        ];
        let mut n = 0usize;
        for &pkt in self.as_slice() {
            let idx = match pkt.effort_code {
                0 => 0,
                2 => 2,
                3 => 3,
                _ => 1,
            };
            if pass[idx] {
                out.slots[n] = pkt;
                n += 1;
            }
        }
        out.len = n;
        n
    }
}

/// Projects unseen active memes for `town` into `out` in voice priority order.
///
/// Clears previously queued packets in `out` while preserving its `seen_ids`
/// dedup ring: once any meme (including a live `barge_in` alert) has been aired
/// and marked seen, subsequent calls skip it so alerts do not spam every frame.
/// Only newly broadcast or mutated memes with unseen IDs enter until
/// [`AcousticRing::reset_dedup`] is called or their ID ages out of the 64-entry
/// history.
pub fn emit_town_acoustics(media: &TownMedia, town: u16, out: &mut AcousticRing) -> usize {
    out.clear();
    for m in media.active_in(town) {
        if out.was_seen(m.id) {
            continue;
        }
        let pkt = AcousticBroadcast::from_meme(m);
        let _ = out.push_prioritized(pkt);
    }
    out.len()
}

/// Snapshot projection of all currently active memes for `town` into `out`.
///
/// Clears previously queued packets in `out` and ignores `seen_ids` (without
/// erasing `out`'s dedup history), useful for UI/telemetry snapshot reads.
pub fn emit_town_acoustics_fresh(media: &TownMedia, town: u16, out: &mut AcousticRing) -> usize {
    out.clear();
    for m in media.active_in(town) {
        let pkt = AcousticBroadcast::from_meme(m);
        let _ = out.push_prioritized(pkt);
    }
    out.len()
}

/// Converts a [`RumorSlot`] into a zero-alloc [`AcousticBroadcast`] voice packet.
///
/// Alias for [`AcousticBroadcast::from_rumor_slot`].
#[must_use]
#[inline]
pub fn acoustic_from_rumor_slot(
    slot: RumorSlot,
    town: u16,
    headline: &str,
) -> AcousticBroadcast {
    AcousticBroadcast::from_rumor_slot(slot, town, headline)
}

/// Zero-alloc projection of live active [`VenueRumorRing`] slots into `out`,
/// prioritized by `barge_in` first and then decayed effective salience at `now_s`.
///
/// Clears queued packets in `out` while preserving `out`'s `seen_ids` dedup history
/// and skipping decayed-out (`score == 0`) or already-seen packets.
pub fn emit_venue_acoustics(
    ring: &VenueRumorRing,
    town: u16,
    now_s: f32,
    half_life_s: f32,
    out: &mut AcousticRing,
) -> usize {
    out.clear();
    if ring.is_empty() || !now_s.is_finite() || !half_life_s.is_finite() || half_life_s <= 0.0 {
        return 0;
    }
    let u_q8_scale = 256.0 / half_life_s.max(1.0);
    let n = ring.len().min(RING_SLOTS);
    let mut staged: [(u32, AcousticBroadcast); RING_SLOTS] = [(0, EMPTY_BROADCAST); RING_SLOTS];
    let mut count = 0usize;
    for &slot in &ring.slots[..n] {
        if slot.is_empty() {
            continue;
        }
        let score = slot.effective_salience_key_scaled(now_s, u_q8_scale);
        if score == 0 {
            continue;
        }
        let headline = headline_for_rumor_flags(slot.topic_hash_u16);
        let pkt = AcousticBroadcast::from_rumor_slot(slot, town, headline);
        if out.was_seen(pkt.meme_id) {
            continue;
        }
        staged[count] = (score, pkt);
        count += 1;
    }
    staged[..count].sort_unstable_by(|(sa, a), (sb, b)| {
        b.barge_in
            .cmp(&a.barge_in)
            .then_with(|| sb.cmp(sa))
            .then_with(|| normalized_range(b.range_m).total_cmp(&normalized_range(a.range_m)))
            .then_with(|| b.meme_id.cmp(&a.meme_id))
    });
    for (i, &(_, pkt)) in staged[..count].iter().enumerate() {
        out.slots[i] = pkt;
    }
    out.len = count;
    count
}

/// Zero-alloc physical acoustic-to-rumor spatial contagion from `ring` into
/// paired `(distance_m, occluded)` listeners and [`PatronRumorState`] entries.
///
/// Uses exact inverse-square attenuation against `crowd_ambient_db`:
/// - Non-whisper packets (`Conversational` 62 dB, `Sung` 78 dB, `Shouting` 88 dB)
///   require [`AcousticBroadcast::alerts_listener_at`] (`audibility >= 0.35`).
/// - Intimate `Whisper` packets (`40 dB`, [`TOPIC_FLAG_FLIRT`]) propagate whenever
///   [`AcousticBroadcast::audibility_at`] `> 0.0` (exact inverse-square `SNR > 0 dB`,
///   succeeding at close range in calm `38 dB` towns while drowned out by walls or
///   louder crowds).
///
/// Fast-skips already-heard rumors via each patron's 64-bit Bloom filter, records
/// novel heard rumors via [`PatronRumorState::record_learned_at`] (updating
/// `recent_flirt` for [`TOPIC_FLAG_FLIRT`]), and optionally posts heard rumors into
/// `target_venue` via [`VenueRumorRing::post_decayed`].
///
/// Returns the total number of new `(patron, packet)` rumor infections.
pub fn propagate_acoustic_to_patrons(
    ring: &AcousticRing,
    listeners: &[(f32, bool)],
    crowd_ambient_db: f32,
    now_s: f32,
    half_life_s: f32,
    patrons: &mut [PatronRumorState],
    target_venue: Option<&mut VenueRumorRing>,
) -> usize {
    let pair_count = listeners.len().min(patrons.len());
    if ring.is_empty()
        || pair_count == 0
        || !crowd_ambient_db.is_finite()
        || !now_s.is_finite()
        || !half_life_s.is_finite()
        || half_life_s <= 0.0
    {
        return 0;
    }

    let mut converted = [(EMPTY_BROADCAST, RumorSlot::EMPTY, 0u64); ACOUSTIC_RING_CAP];
    let mut pkt_count = 0usize;
    let mut packets_bloom = 0u64;
    for &pkt in ring.as_slice() {
        if pkt.meme_id == 0 {
            continue;
        }
        let slot = rumor_slot_from_acoustic(&pkt, now_s);
        let bits = slot.bloom_bits();
        packets_bloom |= bits;
        converted[pkt_count] = (pkt, slot, bits);
        pkt_count += 1;
    }
    if pkt_count == 0 {
        return 0;
    }

    let mut infections = 0usize;
    let mut heard_mask = 0u32;
    for (&(distance_m, occluded), patron) in
        listeners[..pair_count].iter().zip(&mut patrons[..pair_count])
    {
        if (packets_bloom & !patron.bloom) == 0 {
            continue;
        }
        for (pkt_idx, &(pkt, slot, bits)) in converted[..pkt_count].iter().enumerate() {
            if (patron.bloom & bits) == bits {
                continue;
            }
            if !packet_audible_to_patron(&pkt, distance_m, occluded, crowd_ambient_db) {
                continue;
            }
            patron.record_learned_at(slot, now_s, half_life_s);
            infections += 1;
            heard_mask |= 1u32 << pkt_idx;
        }
    }

    if let Some(venue) = target_venue
        && heard_mask != 0
    {
        for (pkt_idx, &(_, slot, _)) in converted[..pkt_count].iter().enumerate() {
            if (heard_mask & (1u32 << pkt_idx)) != 0 {
                let _ = venue.post_decayed(slot, now_s, half_life_s);
            }
        }
    }
    infections
}

/// Computes a bounded finite acoustic agitation boost in `0.0..=18.0` dB (never `-0.0`
/// or `NaN`) from active decayed [`TOPIC_FLAG_DANGER`] | [`TOPIC_FLAG_MAJOR`] rumors
/// resident in `ring`.
#[must_use]
pub fn venue_noise_boost_db(ring: &VenueRumorRing, now_s: f32, half_life_s: f32) -> f32 {
    if ring.is_empty() || !now_s.is_finite() || !half_life_s.is_finite() || half_life_s <= 0.0 {
        return 0.0;
    }
    let u_q8_scale = 256.0 / half_life_s.max(1.0);
    let n = ring.len().min(RING_SLOTS);
    let mut energy = 0.0_f64;
    for &slot in &ring.slots[..n] {
        if slot.is_empty() {
            continue;
        }
        let danger = (slot.topic_hash_u16 & TOPIC_FLAG_DANGER) != 0;
        let major = (slot.topic_hash_u16 & TOPIC_FLAG_MAJOR) != 0;
        if !danger && !major {
            continue;
        }
        let key = slot.effective_salience_key_scaled(now_s, u_q8_scale);
        if key == 0 {
            continue;
        }
        let eff = f64::from(key) * (1.0 / (65_535.0 * 65_536.0));
        let weight = match (danger, major) {
            (true, true) => 1.0,
            (true, false) => 0.85,
            (false, true) => 0.70,
            (false, false) => 0.0,
        };
        energy += weight * eff;
    }
    if !(energy.is_finite() && energy > 0.0) {
        return 0.0;
    }
    let db = (10.0 * (1.0 + 7.5 * energy).log10()) as f32;
    if !db.is_finite() || db <= 0.0 {
        0.0
    } else {
        db.min(MAX_VENUE_NOISE_BOOST_DB)
    }
}

#[cfg(test)]
mod wave4_tests {
    use super::*;
    use crate::living::rumor::DEFAULT_HALF_LIFE_S;
    use crate::living::story::What;

    #[test]
    fn acoustic_rumor_masking_noise_boost_and_bloom_wraparound() {
        let now_s = 500.0_f32;
        let danger = RumorSlot::from_event(101, What::Mugged, now_s, 1);
        let flirt = RumorSlot::from_event(102, What::Flirted, now_s, 2);
        let gossip = RumorSlot::from_event(103, What::Drunk, now_s, 3);

        // 1. acoustic_from_rumor_slot effort, SPL, barge_in, and viseme mapping.
        let p_danger = acoustic_from_rumor_slot(danger, 0, "Danger in the square!");
        assert_ne!(p_danger.meme_id, 0);
        assert_eq!(p_danger.effort_code, 2);
        assert_eq!(p_danger.db_spl_1m(), SHOUT_DB_SPL);
        assert!(p_danger.barge_in);
        assert_eq!(p_danger.range_m, 90.0);
        assert!(p_danger.viseme_hints.iter().all(|&v| v <= 14));

        let p_flirt = acoustic_from_rumor_slot(flirt, 0, "Meet me at dusk");
        assert_ne!(p_flirt.meme_id, 0);
        assert_eq!(p_flirt.effort_code, 0);
        assert_eq!(p_flirt.db_spl_1m(), WHISPER_DB_SPL);
        assert!(!p_flirt.barge_in);
        assert_eq!(p_flirt.range_m, 8.0);

        let p_gossip = acoustic_from_rumor_slot(gossip, 0, "Quiet rumor");
        assert_eq!(p_gossip.effort_code, 1);
        assert_eq!(p_gossip.db_spl_1m(), CONVERSATION_DB_SPL);
        assert!(!p_gossip.barge_in);
        assert_eq!(p_gossip.range_m, 45.0);

        // 2. emit_venue_acoustics orders urgent shouts ahead of whispers.
        let mut source = VenueRumorRing::new();
        assert!(source.post(flirt));
        assert!(source.post(danger));
        let mut ring = AcousticRing::new();
        let emitted = emit_venue_acoustics(&source, 0, now_s, DEFAULT_HALF_LIFE_S, &mut ring);
        assert_eq!(emitted, 2);
        assert!(ring.has_barge_in());
        let shout_pkt = ring.as_slice()[0];
        let whisper_pkt = ring.as_slice()[1];
        assert_eq!(shout_pkt.effort_code, 2);
        assert!(shout_pkt.barge_in);
        assert_eq!(whisper_pkt.effort_code, 0);
        assert!(!whisper_pkt.barge_in);

        // 3. propagate_acoustic_to_patrons: quiet 38 dB vs 72 dB plaza masking.
        let mut quiet_patrons = [PatronRumorState::default(); 2];
        let mut quiet_venue = VenueRumorRing::new();
        let quiet_hits = propagate_acoustic_to_patrons(
            &ring,
            &[(1.0, false), (1.1, false)],
            DEFAULT_AMBIENT_DB,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut quiet_patrons,
            Some(&mut quiet_venue),
        );
        assert_eq!(quiet_hits, 4);
        for patron in &quiet_patrons {
            assert_eq!(patron.recent_flirt.event_id, whisper_pkt.meme_id);
            assert_ne!(patron.bloom & RumorSlot::bloom_bits_for(shout_pkt.meme_id), 0);
        }
        assert!(quiet_venue.contains_event(shout_pkt.meme_id));
        assert!(quiet_venue.contains_event(whisper_pkt.meme_id));
        assert_eq!(
            propagate_acoustic_to_patrons(
                &ring,
                &[(1.0, false), (1.1, false)],
                DEFAULT_AMBIENT_DB,
                now_s,
                DEFAULT_HALF_LIFE_S,
                &mut quiet_patrons,
                Some(&mut quiet_venue),
            ),
            0
        );

        assert_eq!(whisper_pkt.audibility_at(2.0, false, 72.0), 0.0);
        assert!(shout_pkt.audibility_at(2.0, false, 72.0) >= ALERT_AUDIBILITY_THRESHOLD);
        let mut plaza_patrons = [PatronRumorState::default(); 2];
        let mut plaza_venue = VenueRumorRing::new();
        let plaza_hits = propagate_acoustic_to_patrons(
            &ring,
            &[(2.0, false), (2.0, false)],
            72.0,
            now_s,
            DEFAULT_HALF_LIFE_S,
            &mut plaza_patrons,
            Some(&mut plaza_venue),
        );
        assert_eq!(plaza_hits, 2);
        for patron in &plaza_patrons {
            assert!(patron.recent_flirt.is_empty());
            assert_eq!(patron.top.event_id, shout_pkt.meme_id);
            assert_ne!(patron.top.topic_hash_u16 & TOPIC_FLAG_DANGER, 0);
        }
        assert!(plaza_venue.contains_event(shout_pkt.meme_id));
        assert!(!plaza_venue.contains_event(whisper_pkt.meme_id));

        // 4. venue_noise_boost_db bounds and NaN guard.
        let empty = VenueRumorRing::new();
        assert_eq!(
            venue_noise_boost_db(&empty, now_s, DEFAULT_HALF_LIFE_S).to_bits(),
            0.0_f32.to_bits()
        );
        let mut calm = VenueRumorRing::new();
        assert!(calm.post(flirt));
        assert!(calm.post(gossip));
        assert_eq!(
            venue_noise_boost_db(&calm, now_s, DEFAULT_HALF_LIFE_S).to_bits(),
            0.0_f32.to_bits()
        );
        let boost = venue_noise_boost_db(&source, now_s, DEFAULT_HALF_LIFE_S);
        assert!(boost.is_finite() && boost > 0.0 && boost <= MAX_VENUE_NOISE_BOOST_DB);
        assert_eq!(
            venue_noise_boost_db(&source, f32::NAN, DEFAULT_HALF_LIFE_S).to_bits(),
            0.0_f32.to_bits()
        );

        // 5. AcousticRing 80-ID wraparound evicts 1..=16, retains 17..=80, and rebuilds Bloom.
        let mut dedup = AcousticRing::new();
        assert_eq!(dedup.seen_bloom(), 0);
        for id in 1..=80u32 {
            assert!(!dedup.was_seen(id));
            dedup.mark_seen(id);
            assert!(dedup.was_seen(id));
        }
        for evicted in 1..=16u32 {
            assert!(!dedup.was_seen(evicted));
        }
        for kept in 17..=80u32 {
            assert!(dedup.was_seen(kept));
        }
        let expected_bloom = (17..=80u32).fold(0u64, |acc, id| acc | seen_bloom_bits(id));
        assert_eq!(dedup.seen_bloom(), expected_bloom);
        assert!(!dedup.was_seen(0));
        dedup.reset_dedup();
        assert_eq!(dedup.seen_bloom(), 0);
        assert!(!dedup.was_seen(80));
    }
}
