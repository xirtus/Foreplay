//! Branchless SoA `feel()` sweep and zero-allocation dirty-venue CSR meeting batcher.
//!
//! Packs hot citizen need scalars into contiguous `f32` arrays so the inner
//! update loop auto-vectorizes cleanly to NEON/AVX2 with zero `unsafe`, and
//! batches venue meetings through a Compressed Sparse Row (CSR) layout gated
//! by a venue dirty bitset and the `6 * HOUR` repeat-meeting cooldown.

use crate::living::danger;
use crate::living::life::HOUR;
use std::hint::black_box;
use std::time::Instant;

/// Repeat-meeting cooldown mirroring `living::mind::World::meet` (`6 * HOUR`).
pub const MEET_COOLDOWN_S: f32 = (6 * HOUR) as f32;

/// Default maximum emitted pairs per venue per dispatch pass to prevent `O(N^2)` blow-ups.
pub const DEFAULT_MAX_PAIRS_PER_VENUE: usize = 32;

/// Per-second need growth/decay rates matching `living::world::World::feel` and `living::danger`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeedRates {
    /// Awake hunger rate: `1 / (17 * HOUR)` per second (`world.rs::feel`).
    pub hunger_per_s: f32,
    /// Sleeping hunger rate: `1 / (40 * HOUR)` per second (`world.rs::feel`).
    pub hunger_sleep_per_s: f32,
    /// Awake tiredness rate: `1 / (18 * HOUR)` per second (`world.rs::feel`).
    pub tired_per_s: f32,
    /// Sleeping tiredness recovery rate: `-1 / (8.5 * HOUR)` per second (`world.rs::feel`).
    pub tired_sleep_per_s: f32,
    /// Loneliness rate for mean `social = 0.5`: `(0.4 + 0.5) / (55 * HOUR)` per second.
    pub lonely_per_s: f32,
    /// Default (non-work) boredom rate: `1 / (80 * HOUR)` per second (`world.rs::feel`).
    pub bored_per_s: f32,
    /// Work boredom rate: `1 / (60 * HOUR)` per second (`world.rs::feel`).
    pub bored_work_per_s: f32,
    /// Fear decay rate: `1 / (24 * FORGETS * HOUR)` per second (`danger::FORGETS`).
    pub fear_decay_per_s: f32,
    /// Memory/joy fade rate: `1 / (21 * 24 * HOUR)` per second (`inner::FADES`).
    pub joy_decay_per_s: f32,
    /// Any need reaching or exceeding this threshold triggers a macro wake.
    pub wake_threshold: f32,
    /// Mood dropping to or below this threshold triggers a macro wake.
    pub crit_mood: f32,
}

impl Default for NeedRates {
    fn default() -> Self {
        let hour = HOUR as f32;
        Self {
            hunger_per_s: 1.0 / (17.0 * hour),
            hunger_sleep_per_s: 1.0 / (40.0 * hour),
            tired_per_s: 1.0 / (18.0 * hour),
            tired_sleep_per_s: -1.0 / (8.5 * hour),
            lonely_per_s: 0.9 / (55.0 * hour),
            bored_per_s: 1.0 / (80.0 * hour),
            bored_work_per_s: 1.0 / (60.0 * hour),
            fear_decay_per_s: 1.0 / (24.0 * danger::FORGETS * hour),
            joy_decay_per_s: 1.0 / (21.0 * 24.0 * hour),
            wake_threshold: 0.85,
            crit_mood: -0.60,
        }
    }
}

#[inline(always)]
fn mood_from_needs(hunger: f32, tired: f32, lonely: f32, bored: f32, fear: f32, joy: f32) -> f32 {
    let stress = 0.28 * hunger + 0.24 * tired + 0.16 * lonely + 0.12 * bored + 0.20 * fear;
    (joy - stress).max(-1.0).min(1.0)
}

#[inline(always)]
fn is_critical(
    hunger: f32,
    tired: f32,
    lonely: f32,
    bored: f32,
    fear: f32,
    mood: f32,
    rates: &NeedRates,
) -> bool {
    let urgency = hunger.max(tired).max(lonely).max(bored).max(fear);
    (urgency >= rates.wake_threshold) | (mood <= rates.crit_mood)
}

/// Faithful AoS baseline struct padded to 384 bytes to mirror `Being` + `Person` cache stride.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct PersonFeelAos {
    pub hunger: f32,
    pub tired: f32,
    pub last_t: f32,
    pub asleep: bool,
    _pad0: [u8; 3],
    _being_cold: [u8; 176],
    pub lonely: f32,
    pub bored: f32,
    pub fear: f32,
    pub joy: f32,
    pub mood: f32,
    _person_cold: [u8; 172],
}

impl PersonFeelAos {
    /// Constructs a new 384-byte AoS citizen record with mood computed from its initial needs.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hunger: f32,
        tired: f32,
        lonely: f32,
        bored: f32,
        fear: f32,
        joy: f32,
        last_t: f32,
        asleep: bool,
    ) -> Self {
        let hunger = hunger.max(0.0).min(1.5);
        let tired = tired.max(0.0).min(1.3);
        let lonely = lonely.max(0.0).min(1.0);
        let bored = bored.max(0.0).min(1.0);
        let fear = fear.max(0.0).min(1.0);
        let joy = joy.max(0.0).min(1.0);
        Self {
            hunger,
            tired,
            last_t,
            asleep,
            _pad0: [0; 3],
            _being_cold: [0; 176],
            lonely,
            bored,
            fear,
            joy,
            mood: mood_from_needs(hunger, tired, lonely, bored, fear, joy),
            _person_cold: [0; 172],
        }
    }

    /// Scalar branchy baseline step returning `true` if this citizen crossed the wake threshold.
    pub fn step_scalar(&mut self, now_s: f32, rates: &NeedRates) -> bool {
        let dt = now_s - self.last_t;
        if dt <= 0.0 {
            return false;
        }
        self.last_t = now_s;
        let was_crit = is_critical(
            self.hunger,
            self.tired,
            self.lonely,
            self.bored,
            self.fear,
            self.mood,
            rates,
        );
        let h_rate = if self.asleep {
            rates.hunger_sleep_per_s
        } else {
            rates.hunger_per_s
        };
        let t_rate = if self.asleep {
            rates.tired_sleep_per_s
        } else {
            rates.tired_per_s
        };
        self.hunger = (self.hunger + dt * h_rate).max(0.0).min(1.5);
        self.tired = (self.tired + dt * t_rate).max(0.0).min(1.3);
        self.lonely = (self.lonely + dt * rates.lonely_per_s).max(0.0).min(1.0);
        self.bored = (self.bored + dt * rates.bored_per_s).max(0.0).min(1.0);
        if self.fear > 0.0 {
            self.fear = (self.fear - dt * rates.fear_decay_per_s).max(0.0).min(1.0);
        }
        self.joy = (self.joy - dt * rates.joy_decay_per_s).max(0.0).min(1.0);
        self.mood = mood_from_needs(
            self.hunger,
            self.tired,
            self.lonely,
            self.bored,
            self.fear,
            self.joy,
        );
        let now_crit = is_critical(
            self.hunger,
            self.tired,
            self.lonely,
            self.bored,
            self.fear,
            self.mood,
            rates,
        );
        !was_crit && now_crit
    }
}

/// Runs the scalar AoS baseline sweep across all citizens, returning wake-crossing count.
pub fn sweep_feel_aos(citizens: &mut [PersonFeelAos], now_s: f32, rates: &NeedRates) -> usize {
    let mut wakes = 0usize;
    for c in citizens {
        if c.step_scalar(now_s, rates) {
            wakes += 1;
        }
    }
    wakes
}

/// Contiguous SoA storage for hot citizen need scalars (8-wide / 32-byte lane chunks, zero `unsafe`).
#[derive(Clone, Debug)]
pub struct CitizenFeelSoa {
    pub hunger: Vec<f32>,
    pub tired: Vec<f32>,
    pub lonely: Vec<f32>,
    pub bored: Vec<f32>,
    pub fear: Vec<f32>,
    pub joy: Vec<f32>,
    pub mood: Vec<f32>,
    /// Per-citizen sleep flag (`0` = awake, `1` = asleep) matching `PersonFeelAos::asleep`.
    pub asleep: Vec<u8>,
    pub rates: NeedRates,
    pub last_t: Vec<f32>,
    /// Bitset marking citizens that crossed the critical wake threshold on the latest sweep.
    pub dirty_mask: Vec<u64>,
}

impl CitizenFeelSoa {
    /// Creates an empty SoA buffer pre-allocated for `capacity` citizens.
    pub fn with_capacity(capacity: usize, rates: NeedRates) -> Self {
        Self {
            hunger: Vec::with_capacity(capacity),
            tired: Vec::with_capacity(capacity),
            lonely: Vec::with_capacity(capacity),
            bored: Vec::with_capacity(capacity),
            fear: Vec::with_capacity(capacity),
            joy: Vec::with_capacity(capacity),
            mood: Vec::with_capacity(capacity),
            asleep: Vec::with_capacity(capacity),
            rates,
            last_t: Vec::with_capacity(capacity),
            dirty_mask: Vec::with_capacity(capacity.div_ceil(64)),
        }
    }

    /// Packs a slice of AoS baseline records into contiguous SoA arrays.
    pub fn from_aos(aos: &[PersonFeelAos], rates: NeedRates) -> Self {
        let n = aos.len();
        let mut soa = Self::with_capacity(n, rates);
        for c in aos {
            soa.push_with_sleep(
                c.hunger,
                c.tired,
                c.lonely,
                c.bored,
                c.fear,
                c.joy,
                c.last_t,
                c.asleep,
            );
        }
        soa
    }

    /// Appends one awake citizen and keeps `dirty_mask` sized to `ceil(len / 64)` words.
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        hunger: f32,
        tired: f32,
        lonely: f32,
        bored: f32,
        fear: f32,
        joy: f32,
        last_t: f32,
    ) {
        self.push_with_sleep(hunger, tired, lonely, bored, fear, joy, last_t, false);
    }

    /// Appends one citizen with explicit sleep state and keeps `dirty_mask` sized to `ceil(len / 64)` words.
    #[allow(clippy::too_many_arguments)]
    pub fn push_with_sleep(
        &mut self,
        hunger: f32,
        tired: f32,
        lonely: f32,
        bored: f32,
        fear: f32,
        joy: f32,
        last_t: f32,
        asleep: bool,
    ) {
        let hu = hunger.max(0.0).min(1.5);
        let ti = tired.max(0.0).min(1.3);
        let lo = lonely.max(0.0).min(1.0);
        let bo = bored.max(0.0).min(1.0);
        let fe = fear.max(0.0).min(1.0);
        let jo = joy.max(0.0).min(1.0);
        self.hunger.push(hu);
        self.tired.push(ti);
        self.lonely.push(lo);
        self.bored.push(bo);
        self.fear.push(fe);
        self.joy.push(jo);
        self.mood.push(mood_from_needs(hu, ti, lo, bo, fe, jo));
        self.asleep.push(u8::from(asleep));
        self.last_t.push(last_t);
        let words = self.hunger.len().div_ceil(64);
        if self.dirty_mask.len() < words {
            self.dirty_mask.resize(words, 0);
        }
    }

    /// Number of citizens stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.hunger.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.hunger.is_empty()
    }

    /// Returns `true` if citizen `idx` is marked in `dirty_mask`.
    #[inline]
    pub fn is_dirty(&self, idx: usize) -> bool {
        let w = idx >> 6;
        self.dirty_mask
            .get(w)
            .is_some_and(|&word| (word & (1u64 << (idx & 63))) != 0)
    }

    /// Total number of set bits in `dirty_mask`.
    #[inline]
    pub fn dirty_count(&self) -> usize {
        self.dirty_mask.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Branchless single-pass 64-citizen tile sweep over all citizens with zero heap allocations.
    ///
    /// Processes each 64-citizen (`u64` dirty-word) tile once in L1/L2 cache with hoisted
    /// scalar rate constants, pure FP auto-vectorization (NEON/AVX2), and SWAR bit-packing
    /// into `dirty_mask`, returning the total number of wake crossings.
    pub fn sweep_feel_branchless(&mut self, now_s: f32) -> usize {
        let n = self
            .hunger
            .len()
            .min(self.tired.len())
            .min(self.lonely.len())
            .min(self.bored.len())
            .min(self.fear.len())
            .min(self.joy.len())
            .min(self.mood.len())
            .min(self.asleep.len())
            .min(self.last_t.len());
        let needed_words = n.div_ceil(64);
        if self.dirty_mask.len() != needed_words {
            self.dirty_mask.resize(needed_words, 0);
        }

        // Hoist scalar constants into locals so the inner tile loop keeps pure
        // vector arithmetic in registers (e.g. NEON fmla/fmls/fmaxnm/fminnm).
        let hu_rate = self.rates.hunger_per_s;
        let hu_sleep_rate = self.rates.hunger_sleep_per_s;
        let ti_rate = self.rates.tired_per_s;
        let ti_sleep_rate = self.rates.tired_sleep_per_s;
        let lo_rate = self.rates.lonely_per_s;
        let bo_rate = self.rates.bored_per_s;
        let fe_rate = self.rates.fear_decay_per_s;
        let jo_rate = self.rates.joy_decay_per_s;
        let wake_thr = self.rates.wake_threshold;
        let crit_mood = self.rates.crit_mood;

        let (hu_tiles, hu_rem) = self.hunger[..n].as_chunks_mut::<64>();
        let (ti_tiles, ti_rem) = self.tired[..n].as_chunks_mut::<64>();
        let (lo_tiles, lo_rem) = self.lonely[..n].as_chunks_mut::<64>();
        let (bo_tiles, bo_rem) = self.bored[..n].as_chunks_mut::<64>();
        let (fe_tiles, fe_rem) = self.fear[..n].as_chunks_mut::<64>();
        let (jo_tiles, jo_rem) = self.joy[..n].as_chunks_mut::<64>();
        let (mo_tiles, mo_rem) = self.mood[..n].as_chunks_mut::<64>();
        let (sl_tiles, sl_rem) = self.asleep[..n].as_chunks::<64>();
        let (lt_tiles, lt_rem) = self.last_t[..n].as_chunks_mut::<64>();
        let n_words = hu_tiles.len();
        let dirty_tiles = &mut self.dirty_mask[..n_words];

        let mut wake_total = 0usize;

        for (((((((((hu, ti), lo), bo), fe), jo), mo), sl), lt), dirty_word) in hu_tiles
            .iter_mut()
            .zip(ti_tiles.iter_mut())
            .zip(lo_tiles.iter_mut())
            .zip(bo_tiles.iter_mut())
            .zip(fe_tiles.iter_mut())
            .zip(jo_tiles.iter_mut())
            .zip(mo_tiles.iter_mut())
            .zip(sl_tiles.iter())
            .zip(lt_tiles.iter_mut())
            .zip(dirty_tiles.iter_mut())
        {
            let word = step_tile64(
                hu,
                ti,
                lo,
                bo,
                fe,
                jo,
                mo,
                sl,
                lt,
                now_s,
                hu_rate,
                hu_sleep_rate,
                ti_rate,
                ti_sleep_rate,
                lo_rate,
                bo_rate,
                fe_rate,
                jo_rate,
                wake_thr,
                crit_mood,
            );
            *dirty_word = word;
            wake_total += word.count_ones() as usize;
        }

        let tail_len = hu_rem.len();
        if tail_len > 0 {
            let mut tail_word = 0u64;
            for j in 0..tail_len {
                let hu0 = hu_rem[j];
                let ti0 = ti_rem[j];
                let lo0 = lo_rem[j];
                let bo0 = bo_rem[j];
                let fe0 = fe_rem[j];
                let jo0 = jo_rem[j];
                let mo0 = mo_rem[j];
                let is_asleep = sl_rem[j] != 0;
                let lt0 = lt_rem[j];

                let u0 = (hu0.max(ti0)).max(lo0.max(bo0)).max(fe0);
                let was_crit = (u0 >= wake_thr) | (mo0 <= crit_mood);

                let dt = (now_s - lt0).max(0.0);
                let hr = if is_asleep { hu_sleep_rate } else { hu_rate };
                let tr = if is_asleep { ti_sleep_rate } else { ti_rate };
                let nh = (hu0 + dt * hr).max(0.0).min(1.5);
                let nt = (ti0 + dt * tr).max(0.0).min(1.3);
                let nl = (lo0 + dt * lo_rate).max(0.0).min(1.0);
                let nb = (bo0 + dt * bo_rate).max(0.0).min(1.0);
                let nf = (fe0 - dt * fe_rate).max(0.0).min(1.0);
                let nj = (jo0 - dt * jo_rate).max(0.0).min(1.0);
                let nm = mood_from_needs(nh, nt, nl, nb, nf, nj);

                hu_rem[j] = nh;
                ti_rem[j] = nt;
                lo_rem[j] = nl;
                bo_rem[j] = nb;
                fe_rem[j] = nf;
                jo_rem[j] = nj;
                mo_rem[j] = nm;
                lt_rem[j] = lt0.max(now_s);

                let u1 = (nh.max(nt)).max(nl.max(nb)).max(nf);
                let now_crit = (u1 >= wake_thr) | (nm <= crit_mood);
                tail_word |= u64::from((!was_crit) & now_crit) << j;
            }
            wake_total += tail_word.count_ones() as usize;
            self.dirty_mask[n_words] = tail_word;
        }

        wake_total
    }
}

/// Packs 64 `0`/`1` wake flags into a single `u64` bitmask with branchless SWAR multiplies.
#[inline(always)]
fn pack_wakes_64(wakes: &[u8; 64]) -> u64 {
    const PACK8: u64 = 0x0102_0408_1020_4080;
    let mut word = 0u64;
    let (chunks, _) = wakes.as_chunks::<8>();
    for (i, c) in chunks.iter().enumerate() {
        let b = u64::from_le_bytes(*c);
        word |= (b.wrapping_mul(PACK8) >> 56) << (i * 8);
    }
    word
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn step_tile64(
    hu: &mut [f32; 64],
    ti: &mut [f32; 64],
    lo: &mut [f32; 64],
    bo: &mut [f32; 64],
    fe: &mut [f32; 64],
    jo: &mut [f32; 64],
    mo: &mut [f32; 64],
    sl: &[u8; 64],
    lt: &mut [f32; 64],
    now_s: f32,
    hu_rate: f32,
    hu_sleep_rate: f32,
    ti_rate: f32,
    ti_sleep_rate: f32,
    lo_rate: f32,
    bo_rate: f32,
    fe_rate: f32,
    jo_rate: f32,
    wake_thr: f32,
    crit_mood: f32,
) -> u64 {
    let mut wakes = [0u8; 64];
    for j in 0..64 {
        let hu0 = hu[j];
        let ti0 = ti[j];
        let lo0 = lo[j];
        let bo0 = bo[j];
        let fe0 = fe[j];
        let jo0 = jo[j];
        let mo0 = mo[j];
        let is_asleep = sl[j] != 0;
        let lt0 = lt[j];

        let u0 = (hu0.max(ti0)).max(lo0.max(bo0)).max(fe0);
        let was_crit = (u0 >= wake_thr) | (mo0 <= crit_mood);

        let dt = (now_s - lt0).max(0.0);
        let hr = if is_asleep { hu_sleep_rate } else { hu_rate };
        let tr = if is_asleep { ti_sleep_rate } else { ti_rate };
        let nh = (hu0 + dt * hr).max(0.0).min(1.5);
        let nt = (ti0 + dt * tr).max(0.0).min(1.3);
        let nl = (lo0 + dt * lo_rate).max(0.0).min(1.0);
        let nb = (bo0 + dt * bo_rate).max(0.0).min(1.0);
        let nf = (fe0 - dt * fe_rate).max(0.0).min(1.0);
        let nj = (jo0 - dt * jo_rate).max(0.0).min(1.0);
        let nm = mood_from_needs(nh, nt, nl, nb, nf, nj);

        hu[j] = nh;
        ti[j] = nt;
        lo[j] = nl;
        bo[j] = nb;
        fe[j] = nf;
        jo[j] = nj;
        mo[j] = nm;
        lt[j] = lt0.max(now_s);

        let u1 = (nh.max(nt)).max(nl.max(nb)).max(nf);
        let now_crit = (u1 >= wake_thr) | (nm <= crit_mood);
        wakes[j] = u8::from((!was_crit) & now_crit);
    }
    pack_wakes_64(&wakes)
}

/// Statistics produced by [`DirtyVenueCsr::dispatch_dirty_meets`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeetBatchStats {
    pub dirty_venues_visited: usize,
    pub skipped_small: usize,
    pub skipped_cooldown: usize,
    pub pairs_emitted: usize,
}

/// Zero-allocation Compressed Sparse Row (CSR) batcher for venue meetings.
#[derive(Clone, Debug)]
pub struct DirtyVenueCsr {
    pub offsets: Vec<u32>,
    pub members: Vec<u32>,
    pub dirty_venues: Vec<u64>,
    pub last_met_s: Vec<f32>,
    cursor: Vec<u32>,
    venues: usize,
    max_pairs_per_venue: usize,
}

impl Default for DirtyVenueCsr {
    fn default() -> Self {
        Self::with_capacity(0, 0)
    }
}

impl DirtyVenueCsr {
    /// Pre-allocates CSR storage for `venues` venues and `citizens` citizens.
    pub fn with_capacity(venues: usize, citizens: usize) -> Self {
        Self {
            offsets: vec![0u32; venues + 1],
            members: Vec::with_capacity(citizens),
            dirty_venues: vec![0u64; venues.div_ceil(64)],
            last_met_s: vec![f32::NEG_INFINITY; citizens],
            cursor: vec![0u32; venues],
            venues,
            max_pairs_per_venue: DEFAULT_MAX_PAIRS_PER_VENUE,
        }
    }

    /// Configures the deterministic cap on emitted pairs per venue per dispatch.
    pub fn set_max_pairs_per_venue(&mut self, cap: usize) {
        self.max_pairs_per_venue = cap;
    }

    /// Number of venues tracked by this CSR table.
    #[inline]
    pub fn venues(&self) -> usize {
        self.venues
    }

    /// Resizes venue-indexed tables to cover `venues` venues while preserving
    /// existing dirty bits for still-valid venues and masking out any stale bits
    /// at or above `venues`.
    pub fn ensure_venues(&mut self, venues: usize) {
        let words = venues.div_ceil(64);
        if self.venues == venues
            && self.offsets.len() == venues + 1
            && self.cursor.len() == venues
            && self.dirty_venues.len() == words
        {
            return;
        }
        let old_venues = self.venues;
        let shrunk = venues < old_venues;
        let tail = self
            .offsets
            .get(old_venues)
            .copied()
            .unwrap_or(0)
            .min(self.members.len() as u32);
        self.venues = venues;
        if shrunk {
            self.offsets.resize(venues + 1, 0);
            self.offsets.fill(0);
            self.members.clear();
        } else {
            self.offsets.resize(venues + 1, tail);
        }
        self.cursor.resize(venues, 0);
        self.dirty_venues.resize(words, 0);
        if let Some(last) = self.dirty_venues.last_mut() {
            let rem = venues & 63;
            if rem != 0 {
                *last &= (1u64 << rem) - 1;
            }
        }
    }

    /// Returns the contiguous slice of citizens currently at `venue`.
    #[inline]
    pub fn venue_members(&self, venue: usize) -> &[u32] {
        if venue >= self.venues || venue + 1 >= self.offsets.len() {
            return &[];
        }
        let start = self.offsets[venue] as usize;
        let end = self.offsets[venue + 1] as usize;
        if start > end || end > self.members.len() {
            return &[];
        }
        &self.members[start..end]
    }

    /// Marks `venue` dirty for the next [`Self::dispatch_dirty_meets`] pass.
    #[inline]
    pub fn mark_dirty(&mut self, venue: usize) {
        if venue < self.venues {
            self.dirty_venues[venue >> 6] |= 1u64 << (venue & 63);
        }
    }

    /// Returns `true` if `venue` is marked dirty.
    #[inline]
    pub fn is_dirty(&self, venue: usize) -> bool {
        venue < self.venues
            && self
                .dirty_venues
                .get(venue >> 6)
                .is_some_and(|&word| (word & (1u64 << (venue & 63))) != 0)
    }

    /// Returns `true` if at least one venue is currently marked dirty.
    #[inline]
    pub fn has_dirty(&self) -> bool {
        self.dirty_venues.iter().any(|&w| w != 0)
    }

    /// Number of venues currently marked dirty.
    #[inline]
    pub fn dirty_venue_count(&self) -> usize {
        self.dirty_venues
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    /// Records `now_s` as the latest meeting timestamp for `citizen`, growing
    /// `last_met_s` lazily when new citizen IDs appear.
    #[inline]
    pub fn record_met(&mut self, citizen: u32, now_s: f32) {
        let idx = citizen as usize;
        if idx >= self.last_met_s.len() {
            self.last_met_s.resize(idx + 1, f32::NEG_INFINITY);
        }
        self.last_met_s[idx] = now_s;
    }

    /// Clears all dirty venue bits.
    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty_venues.fill(0);
    }

    /// Marks every venue with at least two members as dirty.
    pub fn mark_populated_dirty(&mut self) {
        self.dirty_venues.fill(0);
        let limit = self.venues.min(self.offsets.len().saturating_sub(1));
        for v in 0..limit {
            if self.offsets[v + 1].saturating_sub(self.offsets[v]) >= 2 {
                self.dirty_venues[v >> 6] |= 1u64 << (v & 63);
            }
        }
    }

    /// Rebuilds the CSR table via 2-pass counting sort using the reusable `cursor` buffer.
    ///
    /// Performs zero heap allocations once capacities cover `venues` and `venue_of_citizen.len()`.
    pub fn rebuild_csr(&mut self, venue_of_citizen: &[u32]) {
        self.rebuild_csr_inner(venue_of_citizen, true);
    }

    /// Rebuilds the CSR table via 2-pass counting sort while preserving the
    /// caller-maintained `dirty_venues` bitset (for example, bits marked on
    /// live arrivals, departures, and interrupts).
    ///
    /// Performs zero heap allocations once capacities cover `venues` and
    /// `venue_of_citizen.len()`.
    pub fn rebuild_csr_preserving_dirty(&mut self, venue_of_citizen: &[u32]) {
        self.rebuild_csr_inner(venue_of_citizen, false);
    }

    fn rebuild_csr_inner(&mut self, venue_of_citizen: &[u32], mark_populated: bool) {
        let venues = self.venues;
        let n_cit = venue_of_citizen.len();

        if self.offsets.len() != venues + 1 {
            self.offsets.resize(venues + 1, 0);
        }
        self.offsets.fill(0);

        if self.cursor.len() != venues {
            self.cursor.resize(venues, 0);
        }

        let words = venues.div_ceil(64);
        if self.dirty_venues.len() != words {
            self.dirty_venues.resize(words, 0);
        }
        if mark_populated {
            self.dirty_venues.fill(0);
        } else if let Some(last) = self.dirty_venues.last_mut() {
            let rem = venues & 63;
            if rem != 0 {
                *last &= (1u64 << rem) - 1;
            }
        }

        if self.last_met_s.len() != n_cit {
            self.last_met_s.resize(n_cit, f32::NEG_INFINITY);
        }

        // Pass 1: count citizens per venue.
        for &v in venue_of_citizen {
            let vi = v as usize;
            if vi < venues {
                self.offsets[vi + 1] += 1;
            }
        }

        // Prefix sum into offsets & cursor; optionally mark populated venues dirty.
        let mut acc = 0u32;
        for vi in 0..venues {
            let cnt = self.offsets[vi + 1];
            self.offsets[vi] = acc;
            self.cursor[vi] = acc;
            acc += cnt;
            if mark_populated && cnt >= 2 {
                self.dirty_venues[vi >> 6] |= 1u64 << (vi & 63);
            }
        }
        self.offsets[venues] = acc;

        let total = acc as usize;
        if self.members.len() != total {
            self.members.resize(total, 0);
        }

        // Pass 2: scatter citizens deterministically into contiguous venue slices.
        for (cit, &v) in venue_of_citizen.iter().enumerate() {
            let vi = v as usize;
            if vi < venues {
                let dst = self.cursor[vi] as usize;
                self.members[dst] = cit as u32;
                self.cursor[vi] = dst as u32 + 1;
            }
        }
    }

    /// Visits only venues with set bits in `dirty_venues`, skipping venues with fewer than
    /// two members or all citizens inside `cooldown_s`, and emits deterministic bounded pairs.
    pub fn dispatch_dirty_meets(
        &mut self,
        now_s: f32,
        cooldown_s: f32,
        mut on_pair: impl FnMut(u32, u32),
    ) -> MeetBatchStats {
        self.dispatch_dirty_meets_by_venue(now_s, cooldown_s, |_venue, a, b| on_pair(a, b))
    }

    /// Like [`Self::dispatch_dirty_meets`], passing `(venue, a, b)` for each
    /// emitted meeting pair.
    pub fn dispatch_dirty_meets_by_venue(
        &mut self,
        now_s: f32,
        cooldown_s: f32,
        mut on_pair: impl FnMut(usize, u32, u32),
    ) -> MeetBatchStats {
        let mut stats = MeetBatchStats::default();
        let cap = self.max_pairs_per_venue;
        let venues = self.venues;
        let cutoff = now_s - cooldown_s;
        let offsets = self.offsets.as_slice();
        let members = self.members.as_slice();
        let last_met = self.last_met_s.as_mut_slice();

        for wi in 0..self.dirty_venues.len() {
            let mut word = self.dirty_venues[wi];
            if word == 0 {
                continue;
            }
            self.dirty_venues[wi] = 0;
            let base_v = wi << 6;

            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let v = base_v + bit;
                if v >= venues {
                    break;
                }
                stats.dirty_venues_visited += 1;

                let start = offsets[v] as usize;
                let end = offsets[v + 1] as usize;
                if end > members.len() || end.saturating_sub(start) < 2 || cap == 0 {
                    stats.skipped_small += 1;
                    continue;
                }

                let slice = &members[start..end];
                let mut pending: Option<u32> = None;
                let mut pairs_here = 0usize;

                let (chunks, rem) = slice.as_chunks::<8>();
                for chunk in chunks {
                    let u0 = chunk[0];
                    let u1 = chunk[1];
                    let u2 = chunk[2];
                    let u3 = chunk[3];
                    let u4 = chunk[4];
                    let u5 = chunk[5];
                    let u6 = chunk[6];
                    let u7 = chunk[7];
                    let c0 = u0 as usize;
                    let c1 = u1 as usize;
                    let c2 = u2 as usize;
                    let c3 = u3 as usize;
                    let c4 = u4 as usize;
                    let c5 = u5 as usize;
                    let c6 = u6 as usize;
                    let c7 = u7 as usize;

                    // Issue all 8 cooldown reads up front to maximize memory-level
                    // parallelism across the random `last_met_s` array.
                    let ok0 = !(last_met[c0] > cutoff);
                    let ok1 = !(last_met[c1] > cutoff);
                    let ok2 = !(last_met[c2] > cutoff);
                    let ok3 = !(last_met[c3] > cutoff);
                    let ok4 = !(last_met[c4] > cutoff);
                    let ok5 = !(last_met[c5] > cutoff);
                    let ok6 = !(last_met[c6] > cutoff);
                    let ok7 = !(last_met[c7] > cutoff);

                    if pending.is_none()
                        && (ok0 & ok1 & ok2 & ok3 & ok4 & ok5 & ok6 & ok7)
                        && cap - pairs_here >= 4
                    {
                        last_met[c0] = now_s;
                        last_met[c1] = now_s;
                        last_met[c2] = now_s;
                        last_met[c3] = now_s;
                        last_met[c4] = now_s;
                        last_met[c5] = now_s;
                        last_met[c6] = now_s;
                        last_met[c7] = now_s;
                        on_pair(v, u0, u1);
                        on_pair(v, u2, u3);
                        on_pair(v, u4, u5);
                        on_pair(v, u6, u7);
                        pairs_here += 4;
                        if pairs_here >= cap {
                            break;
                        }
                        continue;
                    }

                    if !(ok0 | ok1 | ok2 | ok3 | ok4 | ok5 | ok6 | ok7) {
                        continue;
                    }

                    let batch = [
                        (u0, c0, ok0),
                        (u1, c1, ok1),
                        (u2, c2, ok2),
                        (u3, c3, ok3),
                        (u4, c4, ok4),
                        (u5, c5, ok5),
                        (u6, c6, ok6),
                        (u7, c7, ok7),
                    ];
                    for &(u, ci, ok) in &batch {
                        if !ok {
                            continue;
                        }
                        if let Some(first) = pending.take() {
                            last_met[first as usize] = now_s;
                            last_met[ci] = now_s;
                            on_pair(v, first, u);
                            pairs_here += 1;
                            if pairs_here >= cap {
                                break;
                            }
                        } else {
                            pending = Some(u);
                        }
                    }
                    if pairs_here >= cap {
                        break;
                    }
                }

                if pairs_here < cap {
                    for &cit in rem {
                        let ci = cit as usize;
                        if last_met[ci] > cutoff {
                            continue;
                        }
                        if let Some(first) = pending.take() {
                            last_met[first as usize] = now_s;
                            last_met[ci] = now_s;
                            on_pair(v, first, cit);
                            pairs_here += 1;
                            if pairs_here >= cap {
                                break;
                            }
                        } else {
                            pending = Some(cit);
                        }
                    }
                }

                if pairs_here == 0 {
                    stats.skipped_cooldown += 1;
                } else {
                    stats.pairs_emitted += pairs_here;
                }
            }
        }

        stats
    }
}

/// Latency quantiles in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LatencyStats {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
}

impl LatencyStats {
    fn from_samples(samples: &mut [f64]) -> Self {
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let p99_idx = ((n - 1) * 99 + 99) / 100;
        Self {
            min_ms: samples[0],
            p50_ms: samples[n / 2],
            p99_ms: samples[p99_idx.min(n - 1)],
        }
    }
}

/// Benchmark report comparing AoS vs SoA `feel()` and naive full-scan vs `DirtyVenueCsr`.
#[derive(Clone, Debug, PartialEq)]
pub struct M5Report {
    pub citizens: usize,
    pub venues: usize,
    pub iterations: usize,
    pub feel_aos_ms: LatencyStats,
    pub feel_soa_ms: LatencyStats,
    pub feel_120k_p50_ms: f64,
    pub feel_speedup: f64,
    pub meet_naive_ms: LatencyStats,
    pub meet_csr_ms: LatencyStats,
    pub meet_speedup: f64,
    pub max_mood_diff: f32,
    pub wake_count: usize,
    pub pairs_emitted: usize,
    pub naive_pairs_emitted: usize,
    pub verdict: &'static str,
}

fn naive_collect_and_meet(
    venue_lists: &[Vec<u32>],
    last_met_s: &mut [f32],
    collect_buf: &mut Vec<u32>,
    now_s: f32,
    cooldown_s: f32,
    max_pairs_per_venue: usize,
    mut on_pair: impl FnMut(u32, u32),
) -> usize {
    let mut pairs = 0usize;
    for members in venue_lists {
        if members.len() < 2 || max_pairs_per_venue == 0 {
            continue;
        }
        collect_buf.clear();
        for &cit in members {
            if now_s - last_met_s[cit as usize] >= cooldown_s {
                collect_buf.push(cit);
            }
        }
        let mut pairs_here = 0usize;
        let mut i = 0usize;
        while i + 1 < collect_buf.len() && pairs_here < max_pairs_per_venue {
            let a = collect_buf[i];
            let b = collect_buf[i + 1];
            last_met_s[a as usize] = now_s;
            last_met_s[b as usize] = now_s;
            on_pair(a, b);
            pairs += 1;
            pairs_here += 1;
            i += 2;
        }
    }
    pairs
}

/// Deterministic LCG producing floats in `[0.0, 1.0)`.
#[inline]
fn lcg_unit(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as u32) as f32 * (1.0 / ((1u32 << 24) as f32))
}

/// Benchmarks AoS vs SoA `feel()` and naive full-scan vs `DirtyVenueCsr` for the given scale.
pub fn bench_m5(citizens: usize, venues: usize, iterations: usize) -> M5Report {
    let iters = iterations.max(1);
    let venues = venues.max(1);
    let rates = NeedRates::default();
    let mut rng = 0x5EED_CAFE_B005_u64 ^ (citizens as u64).wrapping_mul(31);

    let mut aos = Vec::with_capacity(citizens);
    let mut venue_of_citizen = Vec::with_capacity(citizens);
    let mut venue_lists = vec![Vec::<u32>::new(); venues];

    for i in 0..citizens {
        let hu = lcg_unit(&mut rng) * 0.78;
        let ti = lcg_unit(&mut rng) * 0.78;
        let lo = lcg_unit(&mut rng) * 0.70;
        let bo = lcg_unit(&mut rng) * 0.70;
        let fe = lcg_unit(&mut rng) * 0.45;
        let jo = lcg_unit(&mut rng) * 0.50;
        aos.push(PersonFeelAos::new(hu, ti, lo, bo, fe, jo, 0.0, false));

        let v = (i * 2_654_435_761usize) % venues.max(1);
        venue_of_citizen.push(v as u32);
        venue_lists[v].push(i as u32);
    }

    let mut soa = CitizenFeelSoa::from_aos(&aos, rates);

    // Warmup feel step (excluded from samples).
    let step_s = 120.0f32;
    let mut aos_t = step_s;
    let mut soa_t = step_s;
    black_box(sweep_feel_aos(&mut aos, aos_t, &rates));
    black_box(soa.sweep_feel_branchless(soa_t));

    let mut aos_samples = Vec::with_capacity(iters);
    let mut soa_samples = Vec::with_capacity(iters);
    let mut last_wakes = 0usize;

    for _ in 0..iters {
        aos_t += step_s;
        let t0 = Instant::now();
        let w_aos = sweep_feel_aos(black_box(&mut aos), aos_t, &rates);
        aos_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        black_box(w_aos);

        soa_t += step_s;
        let t1 = Instant::now();
        let w_soa = soa.sweep_feel_branchless(soa_t);
        soa_samples.push(t1.elapsed().as_secs_f64() * 1_000.0);
        last_wakes = black_box(w_soa);
    }

    let mut max_mood_diff = 0.0f32;
    for (a, &s_mood) in aos.iter().zip(soa.mood.iter()) {
        let diff = (a.mood - s_mood).abs();
        if diff > max_mood_diff {
            max_mood_diff = diff;
        }
    }

    // Prepare steady-state meeting benchmark: ~15% dirty venues eligible, ~85% on cooldown.
    let base_t = 100_000.0f32;
    let cooldown_s = MEET_COOLDOWN_S;
    let recent_met = base_t - 300.0;
    let stale_met = base_t - cooldown_s - 3_600.0;

    let dirty_venue_ids: Vec<usize> = (0..venues)
        .filter(|&v| v % 7 == 0 && venue_lists[v].len() >= 2)
        .collect();

    let mut csr = DirtyVenueCsr::with_capacity(venues, citizens);
    csr.rebuild_csr(&venue_of_citizen);
    csr.clear_dirty();
    csr.last_met_s.fill(recent_met);

    let mut naive_last_met = vec![recent_met; citizens];
    let mut collect_buf = Vec::with_capacity(128);

    // Warmup meeting pass.
    for &v in &dirty_venue_ids {
        for &cit in &venue_lists[v] {
            naive_last_met[cit as usize] = stale_met;
            csr.last_met_s[cit as usize] = stale_met;
        }
        csr.mark_dirty(v);
    }
    let mut sink = 0u64;
    black_box(naive_collect_and_meet(
        &venue_lists,
        &mut naive_last_met,
        &mut collect_buf,
        base_t,
        cooldown_s,
        DEFAULT_MAX_PAIRS_PER_VENUE,
        |a, b| sink = sink.wrapping_add(u64::from(a ^ b)),
    ));
    black_box(csr.dispatch_dirty_meets(base_t, cooldown_s, |a, b| {
        sink = sink.wrapping_add(u64::from(a ^ b));
    }));
    black_box(sink);

    let mut naive_samples = Vec::with_capacity(iters);
    let mut csr_samples = Vec::with_capacity(iters);
    let mut pairs_emitted = 0usize;
    let mut naive_pairs_emitted = 0usize;

    for _ in 0..iters {
        for &v in &dirty_venue_ids {
            for &cit in &venue_lists[v] {
                naive_last_met[cit as usize] = stale_met;
            }
        }
        let mut n_chk = 0u64;
        let t0 = Instant::now();
        naive_pairs_emitted = naive_collect_and_meet(
            black_box(&venue_lists),
            black_box(&mut naive_last_met),
            &mut collect_buf,
            base_t,
            cooldown_s,
            DEFAULT_MAX_PAIRS_PER_VENUE,
            |a, b| n_chk = n_chk.wrapping_add(u64::from(a ^ b)),
        );
        naive_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        black_box((naive_pairs_emitted, n_chk));

        for &v in &dirty_venue_ids {
            let (start, end) = (csr.offsets[v] as usize, csr.offsets[v + 1] as usize);
            for pos in start..end {
                let cit = csr.members[pos];
                csr.last_met_s[cit as usize] = stale_met;
            }
            csr.mark_dirty(v);
        }
        let mut c_chk = 0u64;
        let t1 = Instant::now();
        let stats = csr.dispatch_dirty_meets(base_t, cooldown_s, |a, b| {
            c_chk = c_chk.wrapping_add(u64::from(a ^ b));
        });
        csr_samples.push(t1.elapsed().as_secs_f64() * 1_000.0);
        pairs_emitted = stats.pairs_emitted;
        black_box((stats, c_chk));
    }

    let feel_aos_ms = LatencyStats::from_samples(&mut aos_samples);
    let feel_soa_ms = LatencyStats::from_samples(&mut soa_samples);
    let meet_naive_ms = LatencyStats::from_samples(&mut naive_samples);
    let meet_csr_ms = LatencyStats::from_samples(&mut csr_samples);

    let feel_speedup = feel_aos_ms.p50_ms / feel_soa_ms.p50_ms.max(f64::EPSILON);
    let meet_speedup = meet_naive_ms.p50_ms / meet_csr_ms.p50_ms.max(f64::EPSILON);
    let feel_120k_p50_ms = if citizens == 120_000 {
        feel_soa_ms.p50_ms
    } else {
        feel_soa_ms.p50_ms * (120_000.0 / citizens.max(1) as f64)
    };

    let pass = feel_120k_p50_ms <= 5.0
        && feel_speedup >= 5.0
        && meet_speedup >= 3.0
        && max_mood_diff <= 1e-6
        && pairs_emitted == naive_pairs_emitted;

    M5Report {
        citizens,
        venues,
        iterations: iters,
        feel_aos_ms,
        feel_soa_ms,
        feel_120k_p50_ms,
        feel_speedup,
        meet_naive_ms,
        meet_csr_ms,
        meet_speedup,
        max_mood_diff,
        wake_count: last_wakes,
        pairs_emitted,
        naive_pairs_emitted,
        verdict: if pass { "PASS" } else { "KILL" },
    }
}

/// Runs the standard M5 dual-scale benchmark suite: 120k (2k venues) and 1.2M (20k venues).
pub fn bench_m5_suite(iterations: usize) -> (M5Report, M5Report) {
    (
        bench_m5(120_000, 2_000, iterations),
        bench_m5(1_200_000, 20_000, iterations),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aos_struct_matches_person_stride() {
        assert_eq!(std::mem::size_of::<PersonFeelAos>(), 384);
    }

    #[test]
    fn soa_matches_aos_within_1e6_including_tail_and_wakes() {
        let rates = NeedRates::default();
        let mut rng = 0x1234_5678_9ABC_DEF0_u64;
        // Exercise full 64-citizen blocks, partial 8-lanes, and scalar tail (64 + 16 + 5 = 85).
        for n in [0usize, 1, 7, 8, 15, 63, 64, 65, 85, 257] {
            let mut aos = Vec::with_capacity(n);
            for _ in 0..n {
                aos.push(PersonFeelAos::new(
                    lcg_unit(&mut rng) * 0.92,
                    lcg_unit(&mut rng) * 0.92,
                    lcg_unit(&mut rng) * 0.85,
                    lcg_unit(&mut rng) * 0.85,
                    lcg_unit(&mut rng) * 0.60,
                    lcg_unit(&mut rng) * 0.60,
                    lcg_unit(&mut rng) * 100.0,
                    false,
                ));
            }
            let mut soa = CitizenFeelSoa::from_aos(&aos, rates);

            for step in 1..=6 {
                let now_s = step as f32 * 1_800.0;
                let w_aos = sweep_feel_aos(&mut aos, now_s, &rates);
                let w_soa = soa.sweep_feel_branchless(now_s);
                assert_eq!(w_soa, w_aos, "n={n} step={step}: wake count mismatch");
                assert_eq!(soa.dirty_count(), w_soa, "n={n} step={step}: dirty_mask count mismatch");

                let mut max_diff = 0.0f32;
                for (i, a) in aos.iter().enumerate() {
                    max_diff = max_diff
                        .max((a.hunger - soa.hunger[i]).abs())
                        .max((a.tired - soa.tired[i]).abs())
                        .max((a.lonely - soa.lonely[i]).abs())
                        .max((a.bored - soa.bored[i]).abs())
                        .max((a.fear - soa.fear[i]).abs())
                        .max((a.joy - soa.joy[i]).abs())
                        .max((a.mood - soa.mood[i]).abs())
                        .max((a.last_t - soa.last_t[i]).abs());
                }
                assert!(max_diff <= 1e-6, "n={n} step={step}: max_diff={max_diff}");
            }

            // Re-sweeping with an earlier timestamp must be an exact no-op.
            let prev_mood = soa.mood.clone();
            let w_noop = soa.sweep_feel_branchless(50.0);
            assert_eq!(w_noop, 0);
            assert_eq!(soa.mood, prev_mood);
        }
    }

    #[test]
    fn csr_rebuild_preserves_every_citizen_once_and_handles_empty_and_singleton() {
        // Venues: 0 empty, 1 singleton, 2 has 4 members, 3 empty, 4 has 3 members, 5 singleton.
        let venue_of = vec![2u32, 4, 2, 1, 4, 2, 5, 4, 2];
        let mut csr = DirtyVenueCsr::with_capacity(6, venue_of.len());
        csr.rebuild_csr(&venue_of);

        assert!(csr.venue_members(0).is_empty());
        assert_eq!(csr.venue_members(1), &[3]);
        assert_eq!(csr.venue_members(2), &[0, 2, 5, 8]);
        assert!(csr.venue_members(3).is_empty());
        assert_eq!(csr.venue_members(4), &[1, 4, 7]);
        assert_eq!(csr.venue_members(5), &[6]);

        let mut seen = vec![0usize; venue_of.len()];
        for v in 0..csr.venues() {
            for &cit in csr.venue_members(v) {
                assert_eq!(venue_of[cit as usize] as usize, v);
                seen[cit as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "each citizen must appear exactly once");

        // Only venues 2 and 4 have >= 2 members and should be dirty after rebuild.
        let mut pairs = Vec::new();
        let stats = csr.dispatch_dirty_meets(1_000.0, MEET_COOLDOWN_S, |a, b| pairs.push((a, b)));
        assert_eq!(stats.dirty_venues_visited, 2);
        assert_eq!(stats.skipped_small, 0);
        assert_eq!(stats.skipped_cooldown, 0);
        assert_eq!(stats.pairs_emitted, 3);
        assert_eq!(pairs, vec![(0, 2), (5, 8), (1, 4)]);
    }

    #[test]
    fn csr_cooldown_blocks_inside_6h_and_reenables_afterward() {
        let venue_of = vec![0u32, 0, 1, 1, 1];
        let mut csr = DirtyVenueCsr::with_capacity(2, venue_of.len());
        csr.rebuild_csr(&venue_of);

        let t0 = 10_000.0f32;
        let mut first_pairs = Vec::new();
        let s0 = csr.dispatch_dirty_meets(t0, MEET_COOLDOWN_S, |a, b| first_pairs.push((a, b)));
        assert_eq!(s0.pairs_emitted, 2);
        assert_eq!(first_pairs, vec![(0, 1), (2, 3)]);

        // Re-mark dirty 1 second before cooldown expires: citizens 0,1,2,3 are blocked.
        csr.mark_populated_dirty();
        let mut blocked_pairs = Vec::new();
        let s1 = csr.dispatch_dirty_meets(t0 + MEET_COOLDOWN_S - 1.0, MEET_COOLDOWN_S, |a, b| {
            blocked_pairs.push((a, b));
        });
        assert_eq!(s1.pairs_emitted, 0);
        assert_eq!(s1.skipped_cooldown, 2);
        assert!(blocked_pairs.is_empty());

        // Exactly at `t0 + 6 * HOUR`, everyone is eligible again.
        csr.mark_populated_dirty();
        let mut again_pairs = Vec::new();
        let s2 = csr.dispatch_dirty_meets(t0 + MEET_COOLDOWN_S, MEET_COOLDOWN_S, |a, b| {
            again_pairs.push((a, b));
        });
        assert_eq!(s2.pairs_emitted, 2);
        assert_eq!(s2.skipped_cooldown, 0);
        assert_eq!(again_pairs, first_pairs);
    }

    #[test]
    fn csr_repeated_rebuild_and_dispatch_are_zero_alloc() {
        let citizens = 512usize;
        let venues = 32usize;
        let mut venue_of: Vec<u32> = (0..citizens).map(|i| (i % venues) as u32).collect();
        let mut csr = DirtyVenueCsr::with_capacity(venues, citizens);
        csr.rebuild_csr(&venue_of);

        let cap_offsets = csr.offsets.capacity();
        let cap_members = csr.members.capacity();
        let cap_dirty = csr.dirty_venues.capacity();
        let cap_last_met = csr.last_met_s.capacity();
        let cap_cursor = csr.cursor.capacity();

        for iter in 0..20usize {
            for (i, v) in venue_of.iter_mut().enumerate() {
                *v = ((i + iter * 5) % venues) as u32;
            }
            csr.rebuild_csr(&venue_of);
            let now_s = (iter as f32 + 1.0) * (MEET_COOLDOWN_S + 10.0);
            let _ = csr.dispatch_dirty_meets(now_s, MEET_COOLDOWN_S, |_, _| {});

            assert_eq!(csr.offsets.capacity(), cap_offsets);
            assert_eq!(csr.members.capacity(), cap_members);
            assert_eq!(csr.dirty_venues.capacity(), cap_dirty);
            assert_eq!(csr.last_met_s.capacity(), cap_last_met);
            assert_eq!(csr.cursor.capacity(), cap_cursor);
        }
    }

    #[test]
    fn soa_preserves_asleep_state_and_matches_aos_across_tile_and_tail() {
        let rates = NeedRates::default();
        // Direct regression probe: sleeping citizen recovers tiredness over 1 hour
        // instead of climbing past wake_threshold as an awake citizen would.
        let mut aos_one = vec![PersonFeelAos::new(0.2, 0.8, 0.1, 0.1, 0.0, 0.5, 0.0, true)];
        let mut soa_one = CitizenFeelSoa::from_aos(&aos_one, rates);
        let w_aos = sweep_feel_aos(&mut aos_one, HOUR as f32, &rates);
        let w_soa = soa_one.sweep_feel_branchless(HOUR as f32);
        assert_eq!(w_aos, 0);
        assert_eq!(w_soa, 0);
        assert!((soa_one.tired[0] - aos_one[0].tired).abs() <= 1e-6);
        assert!(soa_one.tired[0] < 0.70, "expected sleep recovery, got {}", soa_one.tired[0]);
        assert!((soa_one.hunger[0] - aos_one[0].hunger).abs() <= 1e-6);

        // Mixed awake/asleep citizens across both full 64-citizen tiles and scalar tails.
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        for n in [1usize, 7, 64, 65, 85] {
            let mut aos = Vec::with_capacity(n);
            for i in 0..n {
                aos.push(PersonFeelAos::new(
                    lcg_unit(&mut rng) * 0.90,
                    0.50 + lcg_unit(&mut rng) * 0.34,
                    lcg_unit(&mut rng) * 0.85,
                    lcg_unit(&mut rng) * 0.85,
                    lcg_unit(&mut rng) * 0.50,
                    lcg_unit(&mut rng) * 0.60,
                    lcg_unit(&mut rng) * 100.0,
                    i % 2 == 0,
                ));
            }
            let mut soa = CitizenFeelSoa::from_aos(&aos, rates);
            for step in 1..=4 {
                let now_s = step as f32 * HOUR as f32;
                let w_a = sweep_feel_aos(&mut aos, now_s, &rates);
                let w_s = soa.sweep_feel_branchless(now_s);
                assert_eq!(w_s, w_a, "n={n} step={step}: wake count mismatch");
                assert_eq!(soa.dirty_count(), w_s, "n={n} step={step}: dirty_mask mismatch");
                for (i, a) in aos.iter().enumerate() {
                    assert!((a.hunger - soa.hunger[i]).abs() <= 1e-6);
                    assert!((a.tired - soa.tired[i]).abs() <= 1e-6);
                    assert!((a.mood - soa.mood[i]).abs() <= 1e-6);
                }
            }
        }
    }

    #[test]
    fn hunger_and_tired_preserve_starvation_headroom_matching_world_feel() {
        let rates = NeedRates::default();
        let mut aos = vec![PersonFeelAos::new(1.25, 1.15, 0.2, 0.2, 0.0, 0.5, 0.0, false)];
        let mut soa = CitizenFeelSoa::from_aos(&aos, rates);
        assert!((aos[0].hunger - 1.25).abs() <= 1e-6);
        assert!((aos[0].tired - 1.15).abs() <= 1e-6);
        assert!((soa.hunger[0] - 1.25).abs() <= 1e-6);
        assert!((soa.tired[0] - 1.15).abs() <= 1e-6);

        let _ = sweep_feel_aos(&mut aos, 10.0 * HOUR as f32, &rates);
        let _ = soa.sweep_feel_branchless(10.0 * HOUR as f32);
        assert!((aos[0].hunger - 1.5).abs() <= 1e-6);
        assert!((aos[0].tired - 1.3).abs() <= 1e-6);
        assert!((soa.hunger[0] - 1.5).abs() <= 1e-6);
        assert!((soa.tired[0] - 1.3).abs() <= 1e-6);
    }

    #[test]
    fn bench_smoke_matches_naive_pairs_and_mood_parity() {
        let r = bench_m5(2_048, 64, 3);
        assert_eq!(r.citizens, 2_048);
        assert_eq!(r.venues, 64);
        assert_eq!(r.pairs_emitted, r.naive_pairs_emitted);
        assert!(r.max_mood_diff <= 1e-6, "max_mood_diff={}", r.max_mood_diff);
    }

    #[test]
    fn csr_ensure_venues_and_preserving_dirty_handle_growth_shrink_and_by_venue_dispatch() {
        let mut csr = DirtyVenueCsr::default();
        assert_eq!(csr.venues(), 0);
        assert!(!csr.has_dirty());
        assert!(csr.venue_members(0).is_empty());

        // Grow across the 64-venue word boundary, mark venues 2 and 68 dirty.
        csr.ensure_venues(70);
        csr.mark_dirty(2);
        csr.mark_dirty(68);
        assert_eq!(csr.dirty_venue_count(), 2);
        assert!(csr.is_dirty(2));
        assert!(csr.is_dirty(68));

        // Shrink below 64: stale bit 68 is masked out while venue 2 stays dirty.
        csr.ensure_venues(10);
        assert_eq!(csr.venues(), 10);
        assert_eq!(csr.dirty_venue_count(), 1);
        assert!(csr.is_dirty(2));
        assert!(!csr.is_dirty(68));

        // Rebuild preserving dirty bits: venue 5 has 4 citizens but is NOT dirty.
        let venue_of = vec![2u32, 5, 2, 5, 5, 5, u32::MAX];
        csr.rebuild_csr_preserving_dirty(&venue_of);
        assert!(csr.is_dirty(2));
        assert!(!csr.is_dirty(5));
        assert_eq!(csr.venue_members(2), &[0, 2]);
        assert_eq!(csr.venue_members(5), &[1, 3, 4, 5]);

        let mut pairs = Vec::new();
        let stats = csr.dispatch_dirty_meets_by_venue(10_000.0, MEET_COOLDOWN_S, |v, a, b| {
            pairs.push((v, a, b));
        });
        assert_eq!(stats.dirty_venues_visited, 1);
        assert_eq!(stats.pairs_emitted, 1);
        assert_eq!(pairs, vec![(2, 0, 2)]);
        assert!(!csr.has_dirty());

        // Growing venues AFTER a rebuild preserves valid offsets for both existing
        // and newly appended empty venues without panicking or underflowing.
        csr.ensure_venues(16);
        assert_eq!(csr.venues(), 16);
        assert_eq!(csr.venue_members(2), &[0, 2]);
        assert_eq!(csr.venue_members(5), &[1, 3, 4, 5]);
        assert!(csr.venue_members(10).is_empty());
        assert!(csr.venue_members(15).is_empty());
        csr.mark_populated_dirty();
        assert_eq!(csr.dirty_venue_count(), 2);
        assert!(csr.is_dirty(2));
        assert!(csr.is_dirty(5));
        assert!(!csr.is_dirty(10));
        csr.clear_dirty();

        // record_met enforces cooldown for newly grown citizen IDs as well.
        csr.record_met(9, 10_000.0);
        assert_eq!(csr.last_met_s.len(), 10);
        assert_eq!(csr.last_met_s[9], 10_000.0);

        // Shrinking all the way to 0 venues clears slices cleanly with zero panics.
        csr.ensure_venues(0);
        assert_eq!(csr.venues(), 0);
        assert!(!csr.has_dirty());
        assert!(csr.venue_members(0).is_empty());
    }
}
