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

/// Fixed per-town voice staging capacity matching [`MAX_ACTIVE_MEMES`].
pub const ACOUSTIC_RING_CAP: usize = 32;

const SEEN_RING_CAP: usize = 64;
const MAX_CROWD_DISTANCE_M: f32 = 2_000.0;
const MAX_CROWD_AMBIENT_DB: f32 = 82.0;

const _: () = assert!(ACOUSTIC_RING_CAP == MAX_ACTIVE_MEMES);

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

/// Zero-alloc, fixed-capacity voice stream staging ring with inline 64-ID dedup history.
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
    fn was_seen_in(seen_ids: &[u32; SEEN_RING_CAP], seen_count: usize, meme_id: u32) -> bool {
        if seen_count == 0 || meme_id == 0 {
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
        meme_id: u32,
    ) {
        if meme_id == 0 || Self::was_seen_in(seen_ids, *seen_count, meme_id) {
            return;
        }
        seen_ids[*seen_head] = meme_id;
        *seen_head = (*seen_head + 1) % SEEN_RING_CAP;
        if *seen_count < SEEN_RING_CAP {
            *seen_count += 1;
        }
    }

    /// Returns `true` if `meme_id` (`!= 0`) is present in the 64-slot dedup ring.
    #[must_use]
    #[inline]
    pub fn was_seen(&self, meme_id: u32) -> bool {
        Self::was_seen_in(&self.seen_ids, self.seen_count, meme_id)
    }

    /// Records `meme_id` (`!= 0`) in the 64-slot dedup ring without duplicating existing IDs.
    #[inline]
    pub fn mark_seen(&mut self, meme_id: u32) {
        Self::mark_seen_in(
            &mut self.seen_ids,
            &mut self.seen_head,
            &mut self.seen_count,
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
