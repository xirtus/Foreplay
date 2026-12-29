// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 4 — **Acoustic Gossip Bridge** (`TownMedia` → zero-alloc voice packet).
//!
//! Matches `foreplay-audio::VoiceEffort::range_m()` (`Whisper=8 m`,
//! `Conversational=45 m`, `Shouting=90 m`, `Sung=80 m`) with zero cross-crate
//! dependency, zero heap allocs, UTF-8 safe headline bytes, canonical `0..=14`
//! viseme hints, and `barge_in` suppressed for debunked negative alerts.

use std::cmp::Ordering;

use super::media::{ActiveMeme, MAX_ACTIVE_MEMES, MemeKind, TownMedia};

/// Fixed per-town voice staging capacity matching [`MAX_ACTIVE_MEMES`].
pub const ACOUSTIC_RING_CAP: usize = 32;

const SEEN_RING_CAP: usize = 64;

const _: () = assert!(ACOUSTIC_RING_CAP == MAX_ACTIVE_MEMES);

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
