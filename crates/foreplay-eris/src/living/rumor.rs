//! Venue-level rumor ring buffers (`RumorRing`) for O(1) city-scale gossip diffusion.
//!
//! Pairwise `gossip(a, b)` + `gossip(b, a)` scales with every pair meeting, scanning
//! per-person `hearsay.list` vectors, chasing `book.events[e]` randomly, and evaluating
//! `exp()` decay on every candidate. [`CityRumorBoard`] replaces that with fixed-size
//! 8-slot venue rings indexed directly by `place_idx`:
//!
//! - [`RumorSlot`] is exactly **16 bytes** (`#[repr(C)]`), caching precomputed salience
//!   and origin/topic metadata so reads never chase `book.events[e]`.
//! - [`VenueRumorRing`] holds **8 slots = 128 bytes** (exactly 2 CPU cache lines) behind
//!   a 16-byte header containing a 64-bit Bloom signature for branchless 1-cycle skips.
//! - [`CityRumorBoard`] stores a flat `Vec<VenueRumorRing>` (zero `HashMap`). Patrons drop
//!   their top rumor on venue entry and sample up to `max_take` novel hot rumors on exit.

use crate::inner::{Hearsay, Source, Word};
use crate::living::life::DAY;
use crate::living::story::{Event, EventId, What};
use std::time::Instant;

/// Fixed number of cached rumors per venue ring (`8 * 16 = 128` bytes = 2 cache lines).
pub const RING_SLOTS: usize = 8;

/// Default salience half-life in seconds (3 days).
pub const DEFAULT_HALF_LIFE_S: f32 = 3.0 * DAY as f32;

/// Maximum `What::weight()` in `living::story` (`What::Died => 7.0`).
const MAX_EVENT_WEIGHT: f32 = 7.0;

/// Popcount threshold at which a patron's 64-bit Bloom filter rolls to avoid saturation.
const BLOOM_ROLL_BITS: u32 = 32;

/// Topic bitflag in [`RumorSlot::topic_hash_u16`] marking `What::Flirted`.
pub const TOPIC_FLAG_FLIRT: u16 = 0x8000;
/// Topic bitflag in [`RumorSlot::topic_hash_u16`] marking danger/crime events.
pub const TOPIC_FLAG_DANGER: u16 = 0x4000;
/// Topic bitflag in [`RumorSlot::topic_hash_u16`] marking high-salience (`weight >= 4.0`) events.
pub const TOPIC_FLAG_MAJOR: u16 = 0x2000;

/// Compact 16-byte cached rumor record. Reads never dereference `book.events[e]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RumorSlot {
    /// Chronicle event identifier (`0` means empty).
    pub event_id: EventId,
    /// Precomputed salience quantized to `0..=65535` (avoids repeated `exp()` on read).
    pub salience_u16: u16,
    /// Compact topic signature (e.g., `What` discriminant / domain tag hash).
    pub topic_hash_u16: u16,
    /// Event or last-heard timestamp in simulation seconds.
    pub timestamp_s: f32,
    /// Person who originated or is the subject of the rumor.
    pub origin_who: u32,
}

const _: () = assert!(std::mem::size_of::<RumorSlot>() == 16);

impl RumorSlot {
    /// Empty sentinel slot (`event_id == 0`).
    pub const EMPTY: Self = Self {
        event_id: 0,
        salience_u16: 0,
        topic_hash_u16: 0,
        timestamp_s: 0.0,
        origin_who: 0,
    };

    /// Construct a slot from a normalized salience in `0.0..=1.0`.
    #[inline]
    pub fn new(
        event_id: EventId,
        salience: f32,
        topic_hash_u16: u16,
        timestamp_s: f32,
        origin_who: u32,
    ) -> Self {
        let q = (salience.clamp(0.0, 1.0) * 65_535.0 + 0.5) as u16;
        Self {
            event_id,
            salience_u16: q,
            topic_hash_u16,
            timestamp_s,
            origin_who,
        }
    }

    /// Construct a slot directly from chronicle metadata (computed once on write).
    #[inline]
    pub fn from_event(event_id: EventId, what: What, timestamp_s: f32, origin_who: u32) -> Self {
        let weight = what.weight();
        let salience = (weight / MAX_EVENT_WEIGHT).clamp(0.0, 1.0);
        let mut flags = 0u16;
        if what == What::Flirted {
            flags |= TOPIC_FLAG_FLIRT;
        }
        if matches!(
            what,
            What::Mugged
                | What::FoughtOffMugger
                | What::Threatened
                | What::Fought
                | What::Mauled
                | What::Scared
                | What::ShotByMistake
        ) {
            flags |= TOPIC_FLAG_DANGER;
        }
        if weight >= 4.0 {
            flags |= TOPIC_FLAG_MAJOR;
        }
        let topic = (hash_topic_u16(what as u16, origin_who) & 0x1FFF) | flags;
        Self::new(event_id, salience, topic, timestamp_s, origin_who)
    }

    /// Whether this slot holds no rumor.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.event_id == 0
    }

    /// Normalized base salience in `0.0..=1.0`.
    #[inline]
    pub fn base_salience(self) -> f32 {
        f32::from(self.salience_u16) * (1.0 / 65_535.0)
    }

    /// 2-bit 64-bit Bloom signature for `event_id`.
    ///
    /// Two independent multiplicative hashes give ~6% false-skip at 9 known items and
    /// ~15.7% at 16 known items — substantially lower than a 1-bit signature across
    /// hearsay lengths 8–24, with zero false negatives on membership checks.
    #[inline]
    pub const fn bloom_bits_for(event_id: EventId) -> u64 {
        let h1 = event_id.wrapping_mul(0x9e37_79b1) >> 26;
        let h2 = event_id.wrapping_mul(0x85eb_ca6b) >> 26;
        (1u64 << h1) | (1u64 << h2)
    }

    /// 64-bit Bloom signature for this slot's `event_id`.
    #[inline]
    pub const fn bloom_bits(self) -> u64 {
        if self.event_id == 0 {
            0
        } else {
            Self::bloom_bits_for(self.event_id)
        }
    }

    /// Effective salience at `now_s` using a division-free Q16 shift/mul approximation
    /// of `2^(-age / half_life_s)` (strictly monotonic, C0-continuous across half-lives,
    /// `< 0.33%` max relative error, zero `exp()` or floating-point division).
    #[inline]
    pub fn effective_salience(self, now_s: f32, inv_half_life_s: f32) -> f32 {
        self.effective_salience_key_scaled(now_s, 256.0 * inv_half_life_s) as f32
            * (1.0 / (65_535.0 * 65_536.0))
    }

    /// Integer Q16 effective-salience ranking key (`0..=65_535 * 65_536`, zero overflow)
    /// using shift + quadratic approximation of `2^(-age / half_life_s)`.
    ///
    /// `u_q8_scale` must be pre-scaled as `256.0 / half_life_s`.
    /// Returns `0` for any non-finite timestamp, clock, age, or scale (or negative scale)
    /// so poisoned `NaN`/`±inf` inputs never saturate into maximum salience.
    #[inline]
    pub(crate) fn effective_salience_key_scaled(self, now_s: f32, u_q8_scale: f32) -> u32 {
        if !now_s.is_finite()
            || !self.timestamp_s.is_finite()
            || !u_q8_scale.is_finite()
            || u_q8_scale < 0.0
        {
            return 0;
        }
        let age = now_s - self.timestamp_s;
        if !age.is_finite() {
            return 0;
        }
        if age <= 0.0 {
            return u32::from(self.salience_u16) << 16;
        }
        let scaled = age * u_q8_scale;
        if !scaled.is_finite() {
            return 0;
        }
        let u_q8 = scaled as u32;
        let shift = u_q8 >> 8;
        if shift >= 16 {
            return 0;
        }
        let frac = u_q8 & 255;
        let factor = 65_536u32 - (frac << 7) - ((frac * (256 - frac) * 11) >> 6);
        u32::from(self.salience_u16) * (factor >> shift)
    }
}

#[inline]
const fn hash_topic_u16(what_tag: u16, origin_who: u32) -> u16 {
    let x = ((what_tag as u32) << 16) ^ origin_who.wrapping_mul(0x9e37_79b1);
    ((x >> 16) ^ x) as u16
}

/// Fixed 8-slot venue rumor ring buffer.
///
/// The 8 [`RumorSlot`] entries occupy exactly **128 bytes** (2 CPU cache lines),
/// preceded by a 16-byte header holding the 64-bit Bloom filter so a failed Bloom
/// probe returns immediately after touching only the first cache line.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VenueRumorRing {
    /// Union of Bloom bits for every occupied slot in `slots[..count]`.
    pub bloom: u64,
    /// Last timestamp passed to [`Self::decay_and_prune`].
    pub last_prune_s: f32,
    /// Highest `salience_u16` currently resident in the ring.
    pub max_salience_u16: u16,
    /// Number of occupied slots (`0..=RING_SLOTS`), kept packed at `0..count`.
    pub count: u8,
    /// Packed header byte: low nibble (`0..8`) = tie-breaking cursor,
    /// high nibble (`0..8`) = cached `min_sal_idx` of the lowest-salience slot.
    pub cursor: u8,
    /// Exactly 128 bytes (2 cache lines) of packed rumor slots.
    pub slots: [RumorSlot; RING_SLOTS],
}

const _: () = assert!(std::mem::size_of::<[RumorSlot; RING_SLOTS]>() == 128);
const _: () = assert!(std::mem::size_of::<VenueRumorRing>() == 144);

impl Default for VenueRumorRing {
    fn default() -> Self {
        Self::new()
    }
}

impl VenueRumorRing {
    /// Create an empty venue ring.
    pub const fn new() -> Self {
        Self {
            bloom: 0,
            last_prune_s: 0.0,
            max_salience_u16: 0,
            count: 0,
            cursor: 0,
            slots: [RumorSlot::EMPTY; RING_SLOTS],
        }
    }

    /// Number of occupied rumor slots (`0..=8`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    /// Whether the ring currently holds no rumors.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Exact membership check (checks Bloom signature first).
    #[inline]
    pub fn contains_event(&self, event_id: EventId) -> bool {
        if event_id == 0 || self.count == 0 {
            return false;
        }
        let bits = RumorSlot::bloom_bits_for(event_id);
        if (self.bloom & bits) != bits {
            return false;
        }
        self.slots[..self.count as usize]
            .iter()
            .any(|s| s.event_id == event_id)
    }

    /// Post a rumor into the ring in O(1).
    ///
    /// - When full, rejects rumors strictly below the cached `min_sal_idx` slot before
    ///   even hashing (protecting high-salience major events from low-salience gossip floods).
    /// - Deduplicates by `event_id` behind the Bloom fast path.
    /// - Inserts directly while free capacity remains.
    /// - When full and incoming beats `min_sal_idx`, evicts that strictly lower-salience slot.
    /// - When full and incoming ties `min_sal_idx`, probes one Knuth-hashed lane so distinct
    ///   equal-tier major events partition across venues instead of collapsing to 8 global stories.
    ///
    /// Returns `true` if a new slot was inserted or replaced.
    #[inline]
    pub fn post(&mut self, rumor: RumorSlot) -> bool {
        if rumor.is_empty() {
            return false;
        }
        let n = self.count as usize;
        let min_idx = self.min_sal_idx();

        // O(1) strict-salience gate before Bloom hashing or duplicate scanning.
        if n == RING_SLOTS && rumor.salience_u16 < self.slots[min_idx].salience_u16 {
            return false;
        }

        let bits = RumorSlot::bloom_bits_for(rumor.event_id);

        // O(1) Bloom-gated duplicate check.
        if n > 0 && (self.bloom & bits) == bits {
            for i in 0..n {
                let s = self.slots[i];
                if s.event_id == rumor.event_id {
                    let old_sal = s.salience_u16;
                    if rumor.salience_u16 > old_sal
                        || (rumor.salience_u16 == old_sal && rumor.timestamp_s > s.timestamp_s)
                    {
                        self.slots[i] = rumor;
                        if rumor.salience_u16 > self.max_salience_u16 {
                            self.max_salience_u16 = rumor.salience_u16;
                        }
                        if i == min_idx && rumor.salience_u16 > old_sal {
                            self.recompute_min_sal_idx();
                        }
                    }
                    return false;
                }
            }
        }

        // Fast append while capacity remains (packed layout).
        if n < RING_SLOTS {
            self.slots[n] = rumor;
            self.count = (n + 1) as u8;
            self.bloom |= bits;
            if rumor.salience_u16 > self.max_salience_u16 {
                self.max_salience_u16 = rumor.salience_u16;
            }
            if n == 0
                || rumor.salience_u16 < self.slots[min_idx].salience_u16
                || (rumor.salience_u16 == self.slots[min_idx].salience_u16
                    && rumor.timestamp_s < self.slots[min_idx].timestamp_s)
            {
                self.set_cursor_and_min(self.cursor_idx(), n);
            }
            return true;
        }

        // Full ring: guaranteed rumor.salience_u16 >= min_sal.
        let min_sal = self.slots[min_idx].salience_u16;
        let victim_idx = if rumor.salience_u16 > min_sal {
            min_idx
        } else {
            // Equal to minimum salience: probe one Knuth-hashed lane and replace
            // only a same-tier older slot (never touches higher-salience slots).
            let lane = (rumor.event_id.wrapping_mul(0x9e37_79b1) >> 29) as usize;
            let slot = self.slots[lane];
            if slot.salience_u16 > min_sal || rumor.timestamp_s <= slot.timestamp_s {
                return false;
            }
            lane
        };

        self.slots[victim_idx] = rumor;
        self.set_cursor_and_min((victim_idx + 1) & (RING_SLOTS - 1), victim_idx);
        self.rebuild_meta();
        true
    }

    /// Post a rumor comparing decayed effective salience at `now_s` when full so
    /// fresh rumors (including `What::Flirted` and fresh crimes) can replace stale
    /// older slots instead of being permanently blocked by Day-1 entries.
    #[inline]
    pub fn post_decayed(&mut self, rumor: RumorSlot, now_s: f32, half_life_s: f32) -> bool {
        if rumor.is_empty() {
            return false;
        }
        let n = self.count as usize;
        if n < RING_SLOTS {
            return self.post(rumor);
        }
        let bits = RumorSlot::bloom_bits_for(rumor.event_id);
        if (self.bloom & bits) == bits {
            for i in 0..n {
                let s = self.slots[i];
                if s.event_id == rumor.event_id {
                    if rumor.salience_u16 > s.salience_u16
                        || (rumor.salience_u16 == s.salience_u16 && rumor.timestamp_s > s.timestamp_s)
                    {
                        self.slots[i] = rumor;
                        self.rebuild_meta();
                    }
                    return false;
                }
            }
        }
        if !now_s.is_finite() || half_life_s.is_nan() || half_life_s <= 0.0 {
            return false;
        }
        let u_q8_scale = 256.0 / half_life_s.max(1.0);
        let in_score = rumor.effective_salience_key_scaled(now_s, u_q8_scale);
        let mut victim = 0usize;
        let mut min_score = self.slots[0].effective_salience_key_scaled(now_s, u_q8_scale);
        for i in 1..RING_SLOTS {
            let sc = self.slots[i].effective_salience_key_scaled(now_s, u_q8_scale);
            let older_or_poisoned = (!self.slots[i].timestamp_s.is_finite()
                && self.slots[victim].timestamp_s.is_finite())
                || self.slots[i].timestamp_s < self.slots[victim].timestamp_s;
            if sc < min_score || (sc == min_score && older_or_poisoned) {
                min_score = sc;
                victim = i;
            }
        }
        if in_score <= min_score {
            return false;
        }
        self.slots[victim] = rumor;
        self.set_cursor_and_min((victim + 1) & (RING_SLOTS - 1), victim);
        self.rebuild_meta();
        true
    }

    /// Sample up to `max_take` hottest novel rumors for a patron with zero allocations.
    ///
    /// Performs a branchless Bloom check first: `(self.bloom & !patron_bloom) == 0`
    /// returns `0` immediately after checking the header cache line. Uses integer Q16
    /// decay keys (zero floating-point division) with dedicated zero-sort fast paths
    /// for `max_take == 1` and `max_take == 2`.
    #[inline]
    pub fn sample_for_patron(
        &self,
        patron_bloom: u64,
        now_s: f32,
        half_life_s: f32,
        max_take: usize,
        out: &mut [RumorSlot],
    ) -> usize {
        let n = self.count as usize;
        let limit = max_take.min(out.len()).min(RING_SLOTS);
        if n == 0 || limit == 0 {
            return 0;
        }
        // Branchless Bloom fast-skip: zero novel bits -> instant skip.
        let novel = self.bloom & !patron_bloom;
        if novel == 0 {
            return 0;
        }

        let u_q8_scale = 256.0 / half_life_s.max(1.0);

        if limit == 1 {
            let mut has_best = false;
            let mut best = RumorSlot::EMPTY;
            let mut best_score = 0u32;
            for &slot in &self.slots[..n] {
                if (RumorSlot::bloom_bits_for(slot.event_id) & novel) == 0 {
                    continue;
                }
                let score = slot.effective_salience_key_scaled(now_s, u_q8_scale);
                if !has_best || score > best_score {
                    has_best = true;
                    best = slot;
                    best_score = score;
                }
            }
            if has_best {
                out[0] = best;
                return 1;
            }
            return 0;
        }

        if limit == 2 {
            let mut has0 = false;
            let mut has1 = false;
            let mut best0 = RumorSlot::EMPTY;
            let mut best1 = RumorSlot::EMPTY;
            let mut score0 = 0u32;
            let mut score1 = 0u32;
            for &slot in &self.slots[..n] {
                if (RumorSlot::bloom_bits_for(slot.event_id) & novel) == 0 {
                    continue;
                }
                let score = slot.effective_salience_key_scaled(now_s, u_q8_scale);
                if !has0 || score > score0 {
                    has1 = has0;
                    best1 = best0;
                    score1 = score0;
                    has0 = true;
                    best0 = slot;
                    score0 = score;
                } else if !has1 || score > score1 {
                    has1 = true;
                    best1 = slot;
                    score1 = score;
                }
            }
            if !has0 {
                return 0;
            }
            out[0] = best0;
            if has1 {
                out[1] = best1;
                return 2;
            }
            return 1;
        }

        let mut scores = [0u32; RING_SLOTS];
        let mut taken = 0usize;

        for &slot in &self.slots[..n] {
            if (RumorSlot::bloom_bits_for(slot.event_id) & novel) == 0 {
                continue;
            }
            let score = slot.effective_salience_key_scaled(now_s, u_q8_scale);
            if taken < limit {
                let mut pos = taken;
                while pos > 0 && score > scores[pos - 1] {
                    out[pos] = out[pos - 1];
                    scores[pos] = scores[pos - 1];
                    pos -= 1;
                }
                out[pos] = slot;
                scores[pos] = score;
                taken += 1;
            } else if score > scores[limit - 1] {
                let mut pos = limit - 1;
                while pos > 0 && score > scores[pos - 1] {
                    out[pos] = out[pos - 1];
                    scores[pos] = scores[pos - 1];
                    pos -= 1;
                }
                out[pos] = slot;
                scores[pos] = score;
            }
        }
        taken
    }

    /// Prune rumors older than `cutoff_s` relative to `now_s`, compacting survivors
    /// and rebuilding the Bloom signature so evicted bits never linger.
    ///
    /// Returns the number of pruned slots.
    pub fn decay_and_prune(&mut self, now_s: f32, cutoff_s: f32) -> usize {
        if !now_s.is_finite() || !cutoff_s.is_finite() {
            return 0;
        }
        let old_n = self.count as usize;
        if old_n == 0 {
            self.last_prune_s = now_s;
            return 0;
        }
        let mut write = 0usize;
        let mut bloom = 0u64;
        let mut max_sal = 0u16;
        let mut min_idx = 0usize;
        let mut min_sal = u16::MAX;
        let mut min_ts = f32::INFINITY;
        for read in 0..old_n {
            let s = self.slots[read];
            if !s.is_empty() && s.timestamp_s.is_finite() && now_s - s.timestamp_s <= cutoff_s {
                self.slots[write] = s;
                bloom |= RumorSlot::bloom_bits_for(s.event_id);
                if s.salience_u16 > max_sal {
                    max_sal = s.salience_u16;
                }
                if s.salience_u16 < min_sal
                    || (s.salience_u16 == min_sal && s.timestamp_s < min_ts)
                {
                    min_idx = write;
                    min_sal = s.salience_u16;
                    min_ts = s.timestamp_s;
                }
                write += 1;
            }
        }
        for s in &mut self.slots[write..old_n] {
            *s = RumorSlot::EMPTY;
        }
        self.count = write as u8;
        self.bloom = bloom;
        self.max_salience_u16 = max_sal;
        self.set_cursor_and_min(0, if write == 0 { 0 } else { min_idx });
        self.last_prune_s = now_s;
        old_n - write
    }

    /// Reset the ring to empty.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    #[inline]
    const fn cursor_idx(self) -> usize {
        (self.cursor & 0x07) as usize
    }

    #[inline]
    const fn min_sal_idx(self) -> usize {
        ((self.cursor >> 4) & 0x07) as usize
    }

    #[inline]
    fn set_cursor_and_min(&mut self, cursor_idx: usize, min_idx: usize) {
        self.cursor = ((min_idx as u8 & 0x07) << 4) | (cursor_idx as u8 & 0x07);
    }

    #[inline]
    fn recompute_min_sal_idx(&mut self) {
        let n = self.count as usize;
        if n == 0 {
            self.set_cursor_and_min(0, 0);
            return;
        }
        let start = if n == RING_SLOTS { self.cursor_idx() } else { 0 };
        let mut min_idx = start;
        let mut min_sal = self.slots[start].salience_u16;
        let mut min_ts = self.slots[start].timestamp_s;
        for step in 1..n {
            let i = (start + step) & (RING_SLOTS - 1);
            let s = self.slots[i];
            if s.salience_u16 < min_sal || (s.salience_u16 == min_sal && s.timestamp_s < min_ts) {
                min_idx = i;
                min_sal = s.salience_u16;
                min_ts = s.timestamp_s;
            }
        }
        self.set_cursor_and_min(start, min_idx);
    }

    #[inline]
    fn rebuild_meta(&mut self) {
        let n = self.count as usize;
        if n == 0 {
            self.bloom = 0;
            self.max_salience_u16 = 0;
            self.set_cursor_and_min(0, 0);
            return;
        }
        let start = if n == RING_SLOTS { self.cursor_idx() } else { 0 };
        let mut bloom = 0u64;
        let mut max_sal = 0u16;
        let mut min_idx = start;
        let mut min_sal = self.slots[start].salience_u16;
        let mut min_ts = self.slots[start].timestamp_s;
        for step in 0..n {
            let i = (start + step) & (RING_SLOTS - 1);
            let s = self.slots[i];
            bloom |= RumorSlot::bloom_bits_for(s.event_id);
            if s.salience_u16 > max_sal {
                max_sal = s.salience_u16;
            }
            if step > 0
                && (s.salience_u16 < min_sal
                    || (s.salience_u16 == min_sal && s.timestamp_s < min_ts))
            {
                min_idx = i;
                min_sal = s.salience_u16;
                min_ts = s.timestamp_s;
            }
        }
        self.bloom = bloom;
        self.max_salience_u16 = max_sal;
        self.set_cursor_and_min(start, min_idx);
    }
}

/// Compact per-citizen rumor state paired with [`CityRumorBoard`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PatronRumorState {
    /// 64-bit Bloom signature of recently heard rumors.
    pub bloom: u64,
    /// Hottest / most recently learned rumor this patron carries into venues.
    pub top: RumorSlot,
    /// Dedicated most-recent `What::Flirted` rumor so stale high-salience stories
    /// can never silently evict romantic gossip.
    pub recent_flirt: RumorSlot,
}

impl PatronRumorState {
    /// Record a newly learned rumor, rolling the Bloom filter if saturation approaches.
    #[inline]
    pub fn record_learned(&mut self, slot: RumorSlot) {
        if slot.is_empty() {
            return;
        }
        let slot_bits = RumorSlot::bloom_bits_for(slot.event_id);
        let mut bloom = self.bloom;
        // Keep the citizen's Bloom crisp across multi-day runs (prevents all-ones saturation).
        if bloom.count_ones() >= BLOOM_ROLL_BITS {
            bloom = self.top.bloom_bits() | self.recent_flirt.bloom_bits();
        }
        self.bloom = bloom | slot_bits;
        if (slot.topic_hash_u16 & TOPIC_FLAG_FLIRT) != 0
            && (self.recent_flirt.is_empty() || slot.timestamp_s >= self.recent_flirt.timestamp_s)
        {
            self.recent_flirt = slot;
        }
        if self.top.is_empty() || slot.salience_u16 >= self.top.salience_u16 {
            self.top = slot;
        }
    }

    /// Record a newly heard rumor while rotating the carrier slot when the novel rumor
    /// is at least a major-tier story so one single top event cannot monopolize diffusion.
    #[inline]
    pub fn record_learned_courier(&mut self, slot: RumorSlot) {
        if slot.is_empty() {
            return;
        }
        let slot_bits = RumorSlot::bloom_bits_for(slot.event_id);
        let mut bloom = self.bloom;
        if bloom.count_ones() >= BLOOM_ROLL_BITS {
            bloom = self.top.bloom_bits() | self.recent_flirt.bloom_bits();
        }
        self.bloom = bloom | slot_bits;
        if (slot.topic_hash_u16 & TOPIC_FLAG_FLIRT) != 0
            && (self.recent_flirt.is_empty() || slot.timestamp_s >= self.recent_flirt.timestamp_s)
        {
            self.recent_flirt = slot;
        }
        if self.top.is_empty()
            || slot.salience_u16 >= self.top.salience_u16
            || (slot.salience_u16 >= 45_000 && slot.timestamp_s >= self.top.timestamp_s)
        {
            self.top = slot;
        }
    }

    /// Record a newly heard rumor comparing decayed effective salience at `now_s`
    /// so stale Day-1 events never permanently shadow fresher stories or flirts.
    #[inline]
    pub fn record_learned_at(&mut self, slot: RumorSlot, now_s: f32, half_life_s: f32) {
        if slot.is_empty() {
            return;
        }
        let slot_bits = RumorSlot::bloom_bits_for(slot.event_id);
        let mut bloom = self.bloom;
        if bloom.count_ones() >= BLOOM_ROLL_BITS {
            bloom = self.top.bloom_bits() | self.recent_flirt.bloom_bits();
        }
        self.bloom = bloom | slot_bits;
        if (slot.topic_hash_u16 & TOPIC_FLAG_FLIRT) != 0
            && (self.recent_flirt.is_empty() || slot.timestamp_s >= self.recent_flirt.timestamp_s)
        {
            self.recent_flirt = slot;
        }
        if self.top.is_empty() {
            self.top = slot;
            return;
        }
        let u_q8_scale = 256.0 / half_life_s.max(1.0);
        let new_eff = slot.effective_salience_key_scaled(now_s, u_q8_scale);
        let cur_eff = self.top.effective_salience_key_scaled(now_s, u_q8_scale);
        if new_eff >= cur_eff
            || ((slot.topic_hash_u16 & (TOPIC_FLAG_FLIRT | TOPIC_FLAG_DANGER)) != 0
                && slot.timestamp_s >= self.top.timestamp_s)
        {
            self.top = slot;
        }
    }
}

/// Diffusion reach and salience-retention metrics comparing rumor propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReachMetrics {
    pub tracked_events: usize,
    pub total_citizens: usize,
    pub total_event_deliveries: u64,
    /// Percentage (`0.0..=100.0`) of `(tracked_event, citizen)` pairs reached.
    pub reach_pct: f64,
    /// Fraction (`0.0..=1.0`) of global top-K high-salience events retained in venue rings.
    pub top_k_salience_preservation: f64,
}

/// Flat city-wide rumor board indexed directly by `place_idx: usize` (zero `HashMap`).
#[derive(Clone, Debug, Default)]
pub struct CityRumorBoard {
    rings: Vec<VenueRumorRing>,
}

impl CityRumorBoard {
    /// Allocate a board with `venue_count` empty venue rings.
    pub fn new(venue_count: usize) -> Self {
        Self {
            rings: vec![VenueRumorRing::new(); venue_count],
        }
    }

    /// Total number of indexed venues.
    #[inline]
    pub fn venue_count(&self) -> usize {
        self.rings.len()
    }

    /// Read-only access to the ring at `place_idx`.
    #[inline]
    pub fn ring(&self, place_idx: usize) -> Option<&VenueRumorRing> {
        self.rings.get(place_idx)
    }

    /// Mutable access to the ring at `place_idx`.
    #[inline]
    pub fn ring_mut(&mut self, place_idx: usize) -> Option<&mut VenueRumorRing> {
        self.rings.get_mut(place_idx)
    }

    /// Post a chronicle event directly into a venue ring (precomputes salience once).
    #[inline]
    pub fn post_event(
        &mut self,
        venue: usize,
        event_id: EventId,
        what: What,
        origin_who: u32,
        timestamp_s: f32,
    ) -> bool {
        let Some(ring) = self.rings.get_mut(venue) else {
            return false;
        };
        ring.post_decayed(
            RumorSlot::from_event(event_id, what, timestamp_s, origin_who),
            timestamp_s,
            DEFAULT_HALF_LIFE_S,
        )
    }

    /// Patron enters `venue` and drops their top rumor into the venue ring in O(1),
    /// comparing decayed effective salience at `now_s` so fresh crimes and flirts
    /// can evict stale decayed slots.
    ///
    /// Returns `true` if the ring accepted a new rumor slot.
    #[inline]
    pub fn on_patron_enter(
        &mut self,
        venue: usize,
        patron_top: Option<RumorSlot>,
        _patron_bloom: u64,
        now_s: f32,
    ) -> bool {
        let (Some(ring), Some(mut rumor)) = (self.rings.get_mut(venue), patron_top) else {
            return false;
        };
        if rumor.is_empty() {
            return false;
        }
        if rumor.timestamp_s <= 0.0 && now_s.is_finite() && now_s > 0.0 {
            rumor.timestamp_s = now_s;
        }
        ring.post_decayed(rumor, now_s, DEFAULT_HALF_LIFE_S)
    }

    /// Patron exits `venue` and samples up to `max_take` novel hot rumors in O(1)
    /// (zero pairwise `gossip(a, b)` scans, zero `book.events[e]` chases).
    #[inline]
    pub fn on_patron_exit(
        &self,
        venue: usize,
        patron_bloom: u64,
        now_s: f32,
        half_life_s: f32,
        max_take: usize,
        out: &mut [RumorSlot],
    ) -> usize {
        let Some(ring) = self.rings.get(venue) else {
            return 0;
        };
        ring.sample_for_patron(patron_bloom, now_s, half_life_s, max_take, out)
    }

    /// Fused O(1) venue enter+exit exchange in one ring lookup: posts `patron_top`
    /// (if non-empty) and samples up to `max_take` novel rumors for `patron_bloom`.
    #[inline]
    pub fn exchange(
        &mut self,
        venue: usize,
        patron_top: Option<RumorSlot>,
        patron_bloom: u64,
        now_s: f32,
        half_life_s: f32,
        max_take: usize,
        out: &mut [RumorSlot],
    ) -> (bool, usize) {
        let Some(ring) = self.rings.get_mut(venue) else {
            return (false, 0);
        };
        let mut posted = false;
        if let Some(mut rumor) = patron_top
            && !rumor.is_empty()
        {
            if rumor.timestamp_s <= 0.0 && now_s > 0.0 {
                rumor.timestamp_s = now_s;
            }
            posted = ring.post_decayed(rumor, now_s, half_life_s);
        }
        let got = ring.sample_for_patron(patron_bloom, now_s, half_life_s, max_take, out);
        (posted, got)
    }

    /// Decay and prune every venue ring. Returns total slots removed.
    pub fn decay_all(&mut self, now_s: f32, cutoff_s: f32) -> usize {
        let mut pruned = 0usize;
        for ring in &mut self.rings {
            pruned += ring.decay_and_prune(now_s, cutoff_s);
        }
        pruned
    }

    /// Clear every venue ring.
    pub fn clear(&mut self) {
        for ring in &mut self.rings {
            ring.clear();
        }
    }

    /// Compute diffusion reach percentage and top-K salience preservation across the city.
    ///
    /// `reached_masks` holds one bitmask per citizen covering up to 64 tracked events.
    pub fn compute_reach_metrics(
        &self,
        tracked_events: usize,
        global_top_k: &[EventId],
        reached_masks: &[u64],
    ) -> ReachMetrics {
        let total_citizens = reached_masks.len();
        let total_event_deliveries: u64 = reached_masks
            .iter()
            .map(|&m| u64::from(m.count_ones()))
            .sum();
        let denom = (tracked_events.saturating_mul(total_citizens)) as f64;
        let reach_pct = if denom > 0.0 {
            (total_event_deliveries as f64 / denom) * 100.0
        } else {
            0.0
        };
        let top_k_salience_preservation = self.top_k_preservation(global_top_k);
        ReachMetrics {
            tracked_events,
            total_citizens,
            total_event_deliveries,
            reach_pct,
            top_k_salience_preservation,
        }
    }

    fn top_k_preservation(&self, global_top_k: &[EventId]) -> f64 {
        if global_top_k.is_empty() {
            return 1.0;
        }
        let mut found = 0usize;
        for &eid in global_top_k {
            if eid == 0 {
                continue;
            }
            let bits = RumorSlot::bloom_bits_for(eid);
            let present = self.rings.iter().any(|ring| {
                ring.count > 0
                    && (ring.bloom & bits) == bits
                    && ring.slots[..ring.count as usize]
                        .iter()
                        .any(|s| s.event_id == eid)
            });
            if present {
                found += 1;
            }
        }
        found as f64 / global_top_k.len() as f64
    }
}

/// Comparison report produced by [`bench_m3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct M3Report {
    pub venues: usize,
    pub citizens: usize,
    pub meets_per_day: usize,
    pub days: usize,
    pub total_meets: u64,
    pub pairwise_ms: f64,
    pub ring_ms: f64,
    pub speedup: f64,
    pub pairwise_event_lookups: u64,
    pub ring_event_lookups: u64,
    pub pairwise_reach_pct: f64,
    pub ring_reach_pct: f64,
    pub reach_ratio: f64,
    pub top_k_salience_preservation: f64,
    pub pairwise_told: u64,
    pub pairwise_learned: u64,
    pub ring_posts: u64,
    pub ring_learned: u64,
    pub ring_bloom_skips: u64,
    pub verdict: &'static str,
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    #[inline]
    fn unit_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u32 << 24) as f32)
    }
}

#[derive(Clone, Copy)]
struct MeetRecord {
    t_s: f32,
    venue: u32,
    a: u32,
    b: u32,
    luck_ab: f32,
    luck_ba: f32,
}

const TRACKED_EVENTS: usize = 64;
const TRACKED_STRIDE: EventId = 512;
const TRACKED_MAX_ID: EventId = (TRACKED_EVENTS as EventId) * TRACKED_STRIDE;

#[inline]
const fn tracked_bit(event_id: EventId) -> u64 {
    if event_id > 0 && event_id <= TRACKED_MAX_ID && (event_id & (TRACKED_STRIDE - 1)) == 0 {
        1u64 << ((event_id >> 9) - 1)
    } else {
        0
    }
}

/// Benchmark pairwise `gossip(a, b)` + `gossip(b, a)` against [`CityRumorBoard`]
/// on the exact same deterministic meeting stream.
///
/// Recommended production-scale parameters: `(2_000, 120_000, 960_778, 1)`.
///
/// Verdict is `"PASS"` iff `speedup >= 10.0` AND `ring_reach_pct >= 0.85 * pairwise_reach_pct`.
pub fn bench_m3(venues: usize, citizens: usize, meets_per_day: usize, days: usize) -> M3Report {
    let venues = venues.max(1);
    let citizens = citizens.max(2);
    let total_meets_usize = meets_per_day.saturating_mul(days);
    let total_meets = total_meets_usize as u64;
    let event_count = if citizens >= 1_000 {
        50_000usize
    } else {
        (TRACKED_MAX_ID as usize) + 256
    };

    let mut rng = SplitMix64::new(0xD3_5EED_0001_u64.wrapping_add(0xC0FF_EE));

    // Build chronicle event table matching realistic weight distribution.
    const BG_WHATS: [What; 12] = [
        What::Drunk,
        What::Friends,
        What::Flirted,
        What::Hired,
        What::Fired,
        What::Fought,
        What::Arrested,
        What::Evicted,
        What::Spilled,
        What::WentHungry,
        What::Slipped,
        What::Argued,
    ];
    const MAJOR_WHATS: [What; 5] = [
        What::Died,
        What::Mugged,
        What::Burgled,
        What::Married,
        What::ChildBorn,
    ];

    let mut events = Vec::with_capacity(event_count);
    for eid in 0..event_count {
        let is_major = tracked_bit(eid as EventId) != 0;
        let what = if eid == 0 {
            What::Nothing
        } else if is_major {
            MAJOR_WHATS[((eid as EventId) >> 9) as usize % MAJOR_WHATS.len()]
        } else {
            BG_WHATS[rng.below(BG_WHATS.len())]
        };
        let who = rng.below(citizens) as u32;
        let other = if rng.below(2) == 0 {
            Some(rng.below(citizens) as u32)
        } else {
            None
        };
        events.push(Event {
            when: (rng.below(DAY as usize) as u32).min(DAY),
            what,
            who,
            other,
            place: Some(rng.below(venues) as u32),
            cause: 0,
            n: 0,
        });
    }

    let mut global_top_k = [0 as EventId; TRACKED_EVENTS];
    for (k, slot) in global_top_k.iter_mut().enumerate() {
        *slot = ((k + 1) as EventId) * TRACKED_STRIDE;
    }

    // Initialize realistic hearsay lists of length 8..=24 per citizen (baseline)
    // and matching compact PatronRumorState (RumorRing).
    let mut pw_hearsay: Vec<Hearsay> = Vec::with_capacity(citizens);
    let mut pw_social: Vec<f32> = Vec::with_capacity(citizens);
    let mut pw_partner: Vec<Option<u32>> = Vec::with_capacity(citizens);
    let mut pw_reached: Vec<u64> = vec![0u64; citizens];

    let mut rg_patrons: Vec<PatronRumorState> = Vec::with_capacity(citizens);
    let mut rg_reached: Vec<u64> = vec![0u64; citizens];
    let mut board = CityRumorBoard::new(venues);

    for c in 0..citizens {
        let social = rng.unit_f32();
        pw_social.push(social);
        let partner = if rng.below(100) < 45 {
            Some((c ^ 1).min(citizens - 1) as u32)
        } else {
            None
        };
        pw_partner.push(partner);

        let list_len = 8 + rng.below(17); // 8..=24 words
        let mut list = Vec::with_capacity(list_len);
        let mut state = PatronRumorState::default();
        for _ in 0..list_len {
            let mut eid = 1 + rng.below(event_count - 1) as EventId;
            if tracked_bit(eid) != 0 {
                eid += 1;
            }
            if eid as usize >= event_count {
                eid = 1;
            }
            let e = events[eid as usize];
            let worth = (0.12 + 0.43 * (e.what.weight() / MAX_EVENT_WEIGHT)).clamp(0.12, 0.55);
            let when = f64::from(e.when) * 0.25;
            list.push(Word {
                event: eid,
                about: e.who,
                worth,
                source: Source::Saw,
                passed: 0,
                when,
            });
            state.bloom |= RumorSlot::bloom_bits_for(eid);
            let slot = RumorSlot::new(eid, worth, hash_topic_u16(e.what as u16, e.who), when as f32, e.who);
            if state.top.is_empty() || slot.salience_u16 > state.top.salience_u16 {
                state.top = slot;
            }
        }
        pw_hearsay.push(Hearsay { list });
        rg_patrons.push(state);
    }

    // Seed all 64 major events symmetrically into initial witnesses for both sims.
    let witnesses_per_event = (citizens / 4_096).clamp(1, 32);
    for (k, &eid) in global_top_k.iter().enumerate() {
        let e = events[eid as usize];
        let worth = (e.what.weight() / MAX_EVENT_WEIGHT).clamp(0.71, 1.0);
        let slot = RumorSlot::new(eid, worth, hash_topic_u16(e.what as u16, e.who), 0.0, e.who);
        let bit = 1u64 << k;
        for w in 0..witnesses_per_event {
            let c = (k * 1_999 + w * (citizens / witnesses_per_event).max(1)) % citizens;
            pw_hearsay[c].list[0] = Word {
                event: eid,
                about: e.who,
                worth,
                source: Source::Saw,
                passed: 0,
                when: 0.0,
            };
            pw_reached[c] |= bit;

            rg_patrons[c].bloom |= slot.bloom_bits();
            rg_patrons[c].top = slot;
            rg_reached[c] |= bit;
        }
    }

    // Pre-generate the exact shared deterministic meeting stream.
    let mut meets = Vec::with_capacity(total_meets_usize);
    let total_time_s = (days.max(1) as f32) * (DAY as f32);
    for i in 0..total_meets_usize {
        let t_s = if total_meets_usize > 1 {
            (i as f32 / total_meets_usize as f32) * total_time_s
        } else {
            0.0
        };
        let venue = rng.below(venues) as u32;
        let a = rng.below(citizens) as u32;
        let mut b = rng.below(citizens) as u32;
        if b == a {
            b = ((a as usize + 1) % citizens) as u32;
        }
        meets.push(MeetRecord {
            t_s,
            venue,
            a,
            b,
            luck_ab: rng.unit_f32(),
            luck_ba: rng.unit_f32(),
        });
    }

    // ---- (a) Baseline: Pairwise gossip(a, b) + gossip(b, a) ----
    let mut pw_told = 0u64;
    let mut pw_learned = 0u64;
    let mut pw_event_lookups = 0u64;
    let t_pw = Instant::now();

    for m in &meets {
        let now = f64::from(m.t_s);
        for (teller, to, luck) in [(m.a, m.b, m.luck_ab), (m.b, m.a, m.luck_ba)] {
            let ti = teller as usize;
            let oi = to as usize;
            if pw_hearsay[ti].list.is_empty() {
                continue;
            }
            // Mirrors mind.rs::gossip partner-flirtation check chasing `book.events[w.event]`.
            let mut theirs: Option<Word> = None;
            if let Some(partner) = pw_partner[oi]
                && partner != teller
            {
                for w in &pw_hearsay[ti].list {
                    if w.about == partner {
                        pw_event_lookups += 1;
                        let ev = events[w.event as usize];
                        if ev.what == What::Flirted
                            && ev.who != teller
                            && pw_hearsay[oi].knows(w.event).is_none()
                        {
                            theirs = Some(*w);
                            break;
                        }
                    }
                }
            }
            let word = theirs.or_else(|| {
                pw_hearsay[ti].worth_telling(teller, to, now, &pw_hearsay[oi])
            });
            let Some(word) = word else {
                continue;
            };
            if luck >= 0.25 + 0.6 * pw_social[ti] {
                continue;
            }
            pw_told += 1;
            pw_event_lookups += 1;
            let ev = events[word.event as usize];
            let other = if word.about == ev.who {
                ev.other
            } else {
                Some(ev.who)
            }
            .filter(|&o| o != to && o != teller);
            let (told, _) = word.retold(teller, 0.9, 0.5, 0.3, other);
            if pw_hearsay[oi].learn(told) {
                pw_learned += 1;
                pw_reached[oi] |= tracked_bit(told.event);
            }
        }
    }
    let pairwise_ms = t_pw.elapsed().as_secs_f64() * 1_000.0;
    std::hint::black_box((pw_told, pw_learned, pw_event_lookups));

    // ---- (b) Moonshot #3: CityRumorBoard (O(1) venue enter/exit, zero event chase) ----
    let mut ring_posts = 0u64;
    let mut ring_learned = 0u64;
    let mut ring_bloom_skips = 0u64;
    let mut sample_buf = [RumorSlot::EMPTY; 2];
    let t_rg = Instant::now();

    for m in &meets {
        let venue = m.venue as usize;
        let ai = m.a as usize;
        let bi = m.b as usize;
        let now_s = m.t_s;

        let a_state = rg_patrons[ai];
        let b_state = rg_patrons[bi];

        let Some(ring) = board.ring_mut(venue) else {
            continue;
        };

        let mut a_top = a_state.top;
        if !a_top.is_empty() {
            if a_top.timestamp_s <= 0.0 && now_s > 0.0 {
                a_top.timestamp_s = now_s;
            }
            if ring.post(a_top) {
                ring_posts += 1;
            }
        }
        let mut b_top = b_state.top;
        if !b_top.is_empty() {
            if b_top.timestamp_s <= 0.0 && now_s > 0.0 {
                b_top.timestamp_s = now_s;
            }
            if ring.post(b_top) {
                ring_posts += 1;
            }
        }

        let got_a =
            ring.sample_for_patron(a_state.bloom, now_s, DEFAULT_HALF_LIFE_S, 2, &mut sample_buf);
        if got_a == 0 {
            ring_bloom_skips += 1;
        } else {
            let p = &mut rg_patrons[ai];
            let prev_mask = rg_reached[ai];
            let mut r_mask = prev_mask;
            for &slot in &sample_buf[..got_a] {
                p.record_learned_courier(slot);
                r_mask |= tracked_bit(slot.event_id);
                ring_learned += 1;
            }
            if r_mask != prev_mask {
                rg_reached[ai] = r_mask;
            }
        }

        let got_b =
            ring.sample_for_patron(b_state.bloom, now_s, DEFAULT_HALF_LIFE_S, 2, &mut sample_buf);
        if got_b == 0 {
            ring_bloom_skips += 1;
        } else {
            let p = &mut rg_patrons[bi];
            let prev_mask = rg_reached[bi];
            let mut r_mask = prev_mask;
            for &slot in &sample_buf[..got_b] {
                p.record_learned_courier(slot);
                r_mask |= tracked_bit(slot.event_id);
                ring_learned += 1;
            }
            if r_mask != prev_mask {
                rg_reached[bi] = r_mask;
            }
        }
    }
    let ring_ms = t_rg.elapsed().as_secs_f64() * 1_000.0;
    std::hint::black_box((ring_posts, ring_learned, ring_bloom_skips));

    let pw_metrics = board.compute_reach_metrics(TRACKED_EVENTS, &global_top_k, &pw_reached);
    let rg_metrics = board.compute_reach_metrics(TRACKED_EVENTS, &global_top_k, &rg_reached);
    let speedup = pairwise_ms / ring_ms.max(1e-6);
    let reach_ratio = if pw_metrics.reach_pct > 0.0 {
        rg_metrics.reach_pct / pw_metrics.reach_pct
    } else {
        1.0
    };
    let verdict = if speedup >= 10.0 && rg_metrics.reach_pct >= 0.85 * pw_metrics.reach_pct {
        "PASS"
    } else {
        "KILL"
    };

    M3Report {
        venues,
        citizens,
        meets_per_day,
        days,
        total_meets,
        pairwise_ms,
        ring_ms,
        speedup,
        pairwise_event_lookups: pw_event_lookups,
        ring_event_lookups: 0,
        pairwise_reach_pct: pw_metrics.reach_pct,
        ring_reach_pct: rg_metrics.reach_pct,
        reach_ratio,
        top_k_salience_preservation: rg_metrics.top_k_salience_preservation,
        pairwise_told: pw_told,
        pairwise_learned: pw_learned,
        ring_posts,
        ring_learned,
        ring_bloom_skips,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_sizes_and_layout() {
        assert_eq!(std::mem::size_of::<RumorSlot>(), 16);
        assert_eq!(std::mem::size_of::<[RumorSlot; RING_SLOTS]>(), 128);
        assert_eq!(std::mem::size_of::<VenueRumorRing>(), 144);
        assert!(RumorSlot::EMPTY.is_empty());
        assert_eq!(RumorSlot::EMPTY.bloom_bits(), 0);
    }

    #[test]
    fn bloom_fast_skip_zero_false_negatives() {
        let mut ring = VenueRumorRing::new();
        let seeded = [
            RumorSlot::new(101, 0.9, 1, 10.0, 7),
            RumorSlot::new(202, 0.8, 2, 11.0, 8),
            RumorSlot::new(303, 0.7, 3, 12.0, 9),
            RumorSlot::new(404, 0.6, 4, 13.0, 10),
        ];
        for r in seeded {
            assert!(ring.post(r));
            // Every inserted event's Bloom bits must be present in ring.bloom.
            assert_eq!(ring.bloom & r.bloom_bits(), r.bloom_bits());
        }

        // Patron who knows nothing must see every single seeded event (0 false negatives).
        let mut out = [RumorSlot::EMPTY; RING_SLOTS];
        let got = ring.sample_for_patron(0, 20.0, DEFAULT_HALF_LIFE_S, RING_SLOTS, &mut out);
        assert_eq!(got, seeded.len());
        for r in seeded {
            assert!(out[..got].iter().any(|s| s.event_id == r.event_id));
        }

        // Patron who knows every seeded event hits the O(1) Bloom fast-skip.
        let known_all = seeded.iter().fold(0u64, |m, r| m | r.bloom_bits());
        assert_eq!(ring.bloom & !known_all, 0);
        assert_eq!(
            ring.sample_for_patron(known_all, 20.0, DEFAULT_HALF_LIFE_S, RING_SLOTS, &mut out),
            0
        );

        // Adding a genuinely unseen event whose Bloom bits add at least one new bit
        // must never be skipped and must be returned by sample_for_patron.
        let unseen = (500u32..1_000)
            .find(|&id| (RumorSlot::bloom_bits_for(id) & !known_all) != 0)
            .expect("must find non-colliding event id");
        let fresh = RumorSlot::new(unseen, 0.95, 5, 20.0, 11);
        assert!(ring.post(fresh));
        let got_novel =
            ring.sample_for_patron(known_all, 20.0, DEFAULT_HALF_LIFE_S, 4, &mut out);
        assert_eq!(got_novel, 1);
        assert_eq!(out[0].event_id, unseen);
    }

    #[test]
    fn high_salience_crime_survives_low_salience_gossip_flood() {
        let mut ring = VenueRumorRing::new();
        let major_crime = RumorSlot::from_event(777, What::Died, 100.0, 42);
        let major_robbery = RumorSlot::from_event(888, What::Burgled, 101.0, 43);
        assert!(ring.post(major_crime));
        assert!(ring.post(major_robbery));

        // Flood with 200 fresh low-salience rumors.
        for i in 1u32..=200 {
            let gossip = RumorSlot::from_event(10_000 + i, What::Spilled, 102.0 + i as f32, i);
            let _ = ring.post(gossip);
        }

        assert!(ring.contains_event(major_crime.event_id));
        assert!(ring.contains_event(major_robbery.event_id));
        assert_eq!(ring.len(), RING_SLOTS);

        // Duplicate post is a no-op and does not consume an extra slot.
        assert!(!ring.post(major_crime));

        // Decay/prune removes stale entries and rebuilds Bloom cleanly.
        let pruned = ring.decay_and_prune(10_000.0, 100.0);
        assert_eq!(pruned, RING_SLOTS);
        assert!(ring.is_empty());
        assert_eq!(ring.bloom, 0);
    }

    #[test]
    fn multi_venue_hop_diffusion_a_to_b_to_c() {
        let mut board = CityRumorBoard::new(3);
        let event_id = 512;
        let crime = RumorSlot::from_event(event_id, What::Mugged, 10.0, 99);

        let mut a = PatronRumorState {
            bloom: crime.bloom_bits(),
            top: crime,
            recent_flirt: RumorSlot::EMPTY,
        };
        let mut b = PatronRumorState::default();
        let mut c = PatronRumorState::default();
        let mut buf = [RumorSlot::EMPTY; 2];

        // Hop 1: A visits venue 0 and drops crime; B exits venue 0 and hears it.
        assert!(board.on_patron_enter(0, Some(a.top), a.bloom, 10.0));
        a.record_learned(crime);
        let got_b = board.on_patron_exit(0, b.bloom, 20.0, DEFAULT_HALF_LIFE_S, 2, &mut buf);
        assert_eq!(got_b, 1);
        assert_eq!(buf[0].event_id, event_id);
        b.record_learned(buf[0]);

        // Hop 2: B carries crime to venue 1 and drops it; C exits venue 1 and hears it.
        assert!(board.on_patron_enter(1, Some(b.top), b.bloom, 30.0));
        let got_c = board.on_patron_exit(1, c.bloom, 40.0, DEFAULT_HALF_LIFE_S, 2, &mut buf);
        assert_eq!(got_c, 1);
        assert_eq!(buf[0].event_id, event_id);
        c.record_learned(buf[0]);

        // Venue 2 never received the rumor.
        assert_eq!(
            board.on_patron_exit(2, 0, 40.0, DEFAULT_HALF_LIFE_S, 2, &mut buf),
            0
        );

        let reached = [1u64, 1u64, 1u64];
        let metrics = board.compute_reach_metrics(1, &[event_id], &reached);
        assert!((metrics.reach_pct - 100.0).abs() < 1e-6);
        assert!((metrics.top_k_salience_preservation - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bench_m3_small_smoke() {
        let rep = bench_m3(16, 128, 2_000, 1);
        assert_eq!(rep.ring_event_lookups, 0);
        assert!(rep.pairwise_event_lookups > 0);
        assert!(rep.ring_reach_pct >= 0.0);
        assert!(rep.verdict == "PASS" || rep.verdict == "KILL");
    }
}
