//! Plain 8-slot bad-hour memory for animals and human streets.
//!
//! Built directly on [`BadHourMemory`] (8 bytes per `(entity, place)` or road,
//! one `u8` danger score per 3-hour bin across the 24-hour day). Both
//! [`HourMemoryBank`] and [`StreetHourBook`] are sparse `BTreeMap`s that omit
//! calm entries and prune entries once they decay to zero, so undisturbed towns
//! and herds pay zero bytes of memory.
//!
//! Also provides [`HerdStrategy`], [`choose_visit_hour`], and the 3-phase
//! watering-hole experiment ([`run_watering_hole_experiment`]) used to measure
//! the herd-synchrony trap against dusk, dawn, and adaptive hunters.

use crate::living::land::PlaceId;
use crate::living::life::Id;
use crate::living::rng::Rng;
use crate::living::voice::{BAD_HOUR_BINS, BadHourMemory};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default risk weight passed to [`BadHourMemory::best_hour`].
const DEFAULT_RISK_WEIGHT: f32 = 1.0;
/// Default preference-distance weight passed to [`BadHourMemory::best_hour`].
/// Exceeds the `0.04` per-bin tie-break in `BadHourMemory::best_hour` for one
/// adjacent bin (`3/12 * 0.25 = 0.0625`), so calm individuals stay in their
/// preferred bin while any meaningful remembered danger pushes them out.
const DEFAULT_PREF_WEIGHT: f32 = 0.25;

/// Sparse per-`(entity, place)` bad-hour memory.
///
/// Calm `(entity, place)` pairs are never inserted, and entries that decay back
/// to all zeros are removed automatically.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HourMemoryBank {
    entries: BTreeMap<(Id, PlaceId), BadHourMemory>,
}

impl HourMemoryBank {
    /// Creates an empty sparse bank.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nonzero `(entity, place)` memories currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no nonzero memories are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the stored memory for `(id, place)`, if nonzero.
    #[inline]
    pub fn get(&self, id: Id, place: PlaceId) -> Option<&BadHourMemory> {
        self.entries.get(&(id, place))
    }

    /// Records a bad experience at `hour` (`amount` in `0.0..=1.0`).
    /// Non-finite or zero-quantized amounts leave the bank sparse.
    pub fn record_bad(&mut self, id: Id, place: PlaceId, hour: f32, amount: f32) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let entry = self.entries.entry((id, place)).or_default();
        entry.record_bad(hour, amount);
        if is_calm(entry) {
            self.entries.remove(&(id, place));
        }
    }

    /// Records a bad experience with spill into neighboring 3-hour bins.
    pub fn record_bad_smooth(
        &mut self,
        id: Id,
        place: PlaceId,
        hour: f32,
        amount: f32,
        neighbor_share: f32,
    ) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        let entry = self.entries.entry((id, place)).or_default();
        entry.record_bad_smooth(hour, amount, neighbor_share);
        if is_calm(entry) {
            self.entries.remove(&(id, place));
        }
    }

    /// Decays every stored memory by `keep` (`0.0..=1.0`) and prunes calm entries.
    pub fn decay_all(&mut self, keep: f32) {
        self.entries.retain(|_, mem| {
            mem.decay(keep);
            !is_calm(mem)
        });
    }

    /// Shares the element-wise peak warning at `place` across all members of `group`
    /// at weight `share` (`0.0..=1.0`). Order-independent and sparsity-preserving.
    pub fn share_within_group(&mut self, group: &[Id], place: PlaceId, share: f32) {
        if group.len() < 2 || !share.is_finite() || share <= 0.0 {
            return;
        }
        let mut merged = BadHourMemory::default();
        let mut any = false;
        for &id in group {
            if let Some(mem) = self.entries.get(&(id, place)) {
                any = true;
                for (dst, &src) in merged.bins.iter_mut().zip(&mem.bins) {
                    if src > *dst {
                        *dst = src;
                    }
                }
            }
        }
        if !any {
            return;
        }
        let mut scaled = BadHourMemory::default();
        scaled.share_from(&merged, share);
        if is_calm(&scaled) {
            return;
        }
        for &id in group {
            let entry = self.entries.entry((id, place)).or_default();
            entry.share_from(&merged, share);
            if is_calm(entry) {
                self.entries.remove(&(id, place));
            }
        }
    }

    /// Remembered danger score in `0.0..=1.0` for `id` at `place` and `hour`.
    #[inline]
    pub fn risk_at(&self, id: Id, place: PlaceId, hour: f32) -> f32 {
        self.entries
            .get(&(id, place))
            .map_or(0.0, |mem| mem.risk_at(hour))
    }

    /// Picks the lowest-cost hour for `id` to visit `place`, delegating directly
    /// to [`BadHourMemory::best_hour`] without inserting calm entries.
    #[inline]
    pub fn best_hour(
        &self,
        id: Id,
        place: PlaceId,
        preferred: f32,
        seed: u64,
        jitter_hours: f32,
        risk_weight: f32,
        pref_weight: f32,
    ) -> f32 {
        let calm = BadHourMemory::default();
        let mem = self.entries.get(&(id, place)).unwrap_or(&calm);
        mem.best_hour(preferred, seed, jitter_hours, risk_weight, pref_weight)
    }

    /// Peak dangerous 3-hour bin (`0..8`) and score (`0.0..=1.0`) for spoken
    /// warnings (e.g. `SpeechAct::WarnPlaceHour`), or `None` when calm.
    #[inline]
    pub fn worst_warning(&self, id: Id, place: PlaceId) -> Option<(u8, f32)> {
        self.entries
            .get(&(id, place))?
            .worst_bin()
            .map(|(bin, score)| (bin as u8, score))
    }
}

/// Sparse per-road bad-hour danger book for human street incidents.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreetHourBook {
    roads: BTreeMap<u32, BadHourMemory>,
}

impl StreetHourBook {
    /// Creates an empty street danger book.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of roads with nonzero danger history.
    #[inline]
    pub fn len(&self) -> usize {
        self.roads.len()
    }

    /// Whether every road is currently calm.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.roads.is_empty()
    }

    /// Records a street incident on `road` at `hour` (`severity` in `0.0..=1.0`).
    pub fn record_incident(&mut self, road: u32, hour: f32, severity: f32) {
        if !severity.is_finite() || severity <= 0.0 {
            return;
        }
        let entry = self.roads.entry(road).or_default();
        entry.record_bad(hour, severity);
        if is_calm(entry) {
            self.roads.remove(&road);
        }
    }

    /// Decays all road danger bins by `keep` (`0.0..=1.0`) and prunes calm roads.
    pub fn decay_all(&mut self, keep: f32) {
        self.roads.retain(|_, mem| {
            mem.decay(keep);
            !is_calm(mem)
        });
    }

    /// Danger score in `0.0..=1.0` on `road` at `hour`.
    #[inline]
    pub fn risk_at(&self, road: u32, hour: f32) -> f32 {
        self.roads.get(&road).map_or(0.0, |mem| mem.risk_at(hour))
    }

    /// Peak dangerous 3-hour bin (`0..8`) and score for `road`, if any.
    #[inline]
    pub fn worst_hour_for_road(&self, road: u32) -> Option<(u8, f32)> {
        self.roads
            .get(&road)?
            .worst_bin()
            .map(|(bin, score)| (bin as u8, score))
    }

    /// Iterate over every tracked `(road, memory)` pair in deterministic road order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u32, &BadHourMemory)> {
        self.roads.iter().map(|(&road, mem)| (road, mem))
    }

    /// Whether `road` at `hour` has nonzero danger at or above `thresh` (`0.0..=1.0`).
    #[inline]
    pub fn is_bad_hour(&self, road: u32, hour: f32, thresh: f32) -> bool {
        if !thresh.is_finite() {
            return false;
        }
        let risk = self.risk_at(road, hour);
        risk > 0.0 && risk >= thresh.clamp(0.0, 1.0)
    }
}

/// Strategy governing how a herd remembers and schedules watering-hole visits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum HerdStrategy {
    /// No memory: every individual keeps visiting at its preferred hour.
    None,
    /// Private memory only; individuals never warn the rest of the herd.
    Individual,
    /// Full herd warning sharing with zero per-individual jitter (synchrony trap).
    SharedSync,
    /// Full herd warning sharing with deterministic per-individual hour jitter.
    SharedJitter { jitter_hours: f32 },
    /// Splits the herd into `groups` sub-windows offset by 3 hours, sharing memory
    /// within each sub-group and applying per-individual jitter.
    SharedSubwindows { groups: u8, jitter_hours: f32 },
}

/// Picks a deterministic visit hour in `0.0..24.0` for `id` at `place` under `strategy`.
pub fn choose_visit_hour(
    bank: &HourMemoryBank,
    id: Id,
    place: PlaceId,
    preferred_hour: f32,
    seed: u64,
    strategy: HerdStrategy,
) -> f32 {
    let pref = if preferred_hour.is_finite() {
        preferred_hour.rem_euclid(24.0)
    } else {
        19.5
    };
    let individual_seed = mix_seed(seed, id);
    match strategy {
        HerdStrategy::None => pref,
        HerdStrategy::Individual => bank.best_hour(
            id,
            place,
            pref,
            individual_seed,
            0.0,
            DEFAULT_RISK_WEIGHT,
            DEFAULT_PREF_WEIGHT,
        ),
        // Shared seed and zero jitter reproduces strict herd synchrony: peers with
        // the same anchor and shared memory dodge into the exact same hour bin.
        HerdStrategy::SharedSync => bank.best_hour(
            id,
            place,
            pref,
            seed,
            0.0,
            DEFAULT_RISK_WEIGHT,
            DEFAULT_PREF_WEIGHT,
        ),
        HerdStrategy::SharedJitter { jitter_hours } => bank.best_hour(
            id,
            place,
            pref,
            individual_seed,
            jitter_hours,
            DEFAULT_RISK_WEIGHT,
            DEFAULT_PREF_WEIGHT,
        ),
        HerdStrategy::SharedSubwindows {
            groups,
            jitter_hours,
        } => {
            let g = usize::from(groups.max(1));
            let sub = (id as usize) % g;
            let mid = (g - 1) / 2;
            let shift = (sub as f32 - mid as f32) * 3.0;
            bank.best_hour(
                id,
                place,
                (pref + shift).rem_euclid(24.0),
                individual_seed,
                jitter_hours,
                DEFAULT_RISK_WEIGHT,
                DEFAULT_PREF_WEIGHT,
            )
        }
    }
}

/// Measured hit-rate and cost report from [`run_watering_hole_experiment`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WateringHoleReport {
    pub strategy: HerdStrategy,
    pub seeds: usize,
    /// Mean hunter hit percentage over days `0..20` (hunters at dusk 18:00-21:00).
    pub dusk_pct: f32,
    /// Mean hunter hit percentage over days `20..40` (hunters at dawn 06:00-09:00).
    pub dawn_pct: f32,
    /// Mean hunter hit percentage over days `40..60` (adaptive: yesterday's peak bin).
    pub adaptive_pct: f32,
    /// Byte size of one [`BadHourMemory`] slot (expected `8`).
    pub memory_bytes: usize,
    /// Mean wall-clock nanoseconds per animal-day decision and memory update (`0.0` on wasm32).
    pub ns_per_update: f64,
}

/// Runs the 3-phase watering-hole experiment across all `seeds`:
/// - Days `0..20`: hunters ambush dusk (`18:00-21:00`, bin `6`).
/// - Days `20..40`: hunters ambush dawn (`06:00-09:00`, bin `2`).
/// - Days `40..60`: adaptive hunters ambush the 3-hour bin with the most visits the day before.
///
/// The herd is crepuscular (half dusk-anchored at `19:30`, half dawn-anchored at `07:30`)
/// so the baseline `None` strategy suffers real exposure in all three phases.
pub fn run_watering_hole_experiment(seeds: &[u64], strategy: HerdStrategy) -> WateringHoleReport {
    const WATERHOLE: PlaceId = 0;
    const HERD_SIZE: usize = 24;
    const PHASE_DAYS: usize = 20;
    const TOTAL_DAYS: usize = PHASE_DAYS * 3;
    const DUSK_BIN: usize = 6; // 18:00-21:00
    const DAWN_BIN: usize = 2; // 06:00-09:00
    const DUSK_HOUR: f32 = 19.5;
    const DAWN_HOUR: f32 = 7.5;
    const HIT_AMOUNT: f32 = 0.55;
    const SHARE_WEIGHT: f32 = 0.85;
    const DAY_DECAY: f32 = 0.90;

    if seeds.is_empty() {
        return WateringHoleReport {
            strategy,
            seeds: 0,
            dusk_pct: 0.0,
            dawn_pct: 0.0,
            adaptive_pct: 0.0,
            memory_bytes: core::mem::size_of::<BadHourMemory>(),
            ns_per_update: 0.0,
        };
    }

    let all_ids: Vec<Id> = (0..HERD_SIZE as Id).collect();
    let sub_groups: Vec<Vec<Id>> = match strategy {
        HerdStrategy::SharedSubwindows { groups, .. } => {
            let g = usize::from(groups.max(1));
            let mut buckets = vec![Vec::new(); g];
            for &id in &all_ids {
                buckets[(id as usize) % g].push(id);
            }
            buckets
        }
        _ => Vec::new(),
    };

    let mut dusk_sum = 0.0f64;
    let mut dawn_sum = 0.0f64;
    let mut adaptive_sum = 0.0f64;
    let mut elapsed_ns_total = 0.0f64;
    let mut updates_total = 0u64;

    for &seed in seeds {
        let mut rng = Rng::new(seed ^ 0xA24B_AED4_963E_E407);
        let mut bank = HourMemoryBank::new();

        // Assign each animal to dusk or dawn anchor (exact 50/50 split, shuffled per seed).
        let mut preferred = [DUSK_HOUR; HERD_SIZE];
        for (i, slot) in preferred.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { DUSK_HOUR } else { DAWN_HOUR };
        }
        for i in (1..HERD_SIZE).rev() {
            let j = rng.below(i + 1);
            preferred.swap(i, j);
        }

        let mut prev_bin_counts = [0u32; BAD_HOUR_BINS];
        let mut phase_hits = [0u32; 3];
        let mut phase_visits = [0u32; 3];

        let t0 = start_timer();
        for day in 0..TOTAL_DAYS {
            let phase = day / PHASE_DAYS;
            let hunter_bin = match phase {
                0 => DUSK_BIN,
                1 => DAWN_BIN,
                _ => busiest_bin(&prev_bin_counts, DUSK_BIN),
            };

            let mut today_counts = [0u32; BAD_HOUR_BINS];
            let mut hit_today = false;

            for &id in &all_ids {
                let pref = preferred[id as usize];
                let visit_h = choose_visit_hour(&bank, id, WATERHOLE, pref, seed, strategy);
                let bin = BadHourMemory::bin_of(visit_h);
                today_counts[bin] += 1;
                phase_visits[phase] += 1;

                if bin == hunter_bin {
                    phase_hits[phase] += 1;
                    hit_today = true;
                    if strategy != HerdStrategy::None {
                        bank.record_bad(id, WATERHOLE, visit_h, HIT_AMOUNT);
                    }
                }
            }

            if hit_today {
                match strategy {
                    HerdStrategy::None | HerdStrategy::Individual => {}
                    HerdStrategy::SharedSync | HerdStrategy::SharedJitter { .. } => {
                        bank.share_within_group(&all_ids, WATERHOLE, SHARE_WEIGHT);
                    }
                    HerdStrategy::SharedSubwindows { .. } => {
                        for group in &sub_groups {
                            bank.share_within_group(group, WATERHOLE, SHARE_WEIGHT);
                        }
                    }
                }
            }

            if strategy != HerdStrategy::None {
                bank.decay_all(DAY_DECAY);
            }

            prev_bin_counts = today_counts;
            updates_total += HERD_SIZE as u64;
        }
        elapsed_ns_total += elapsed_ns(t0);

        dusk_sum += pct(phase_hits[0], phase_visits[0]);
        dawn_sum += pct(phase_hits[1], phase_visits[1]);
        adaptive_sum += pct(phase_hits[2], phase_visits[2]);
    }

    let n = seeds.len() as f64;
    let ns_per_update = if updates_total > 0 {
        elapsed_ns_total / updates_total as f64
    } else {
        0.0
    };

    WateringHoleReport {
        strategy,
        seeds: seeds.len(),
        dusk_pct: (dusk_sum / n) as f32,
        dawn_pct: (dawn_sum / n) as f32,
        adaptive_pct: (adaptive_sum / n) as f32,
        memory_bytes: core::mem::size_of::<BadHourMemory>(),
        ns_per_update,
    }
}

#[inline]
fn is_calm(mem: &BadHourMemory) -> bool {
    mem.bins.iter().all(|&v| v == 0)
}

#[inline]
fn mix_seed(seed: u64, id: Id) -> u64 {
    seed ^ u64::from(id).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn busiest_bin(counts: &[u32; BAD_HOUR_BINS], fallback: usize) -> usize {
    let mut best_bin = fallback.min(BAD_HOUR_BINS - 1);
    let mut best_count = 0u32;
    for (bin, &count) in counts.iter().enumerate() {
        if count > best_count {
            best_count = count;
            best_bin = bin;
        }
    }
    best_bin
}

#[inline]
fn pct(hits: u32, visits: u32) -> f64 {
    if visits == 0 {
        0.0
    } else {
        (f64::from(hits) / f64::from(visits)) * 100.0
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn start_timer() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn elapsed_ns(start: std::time::Instant) -> f64 {
    start.elapsed().as_nanos() as f64
}

#[cfg(target_arch = "wasm32")]
#[inline]
fn start_timer() {}

#[cfg(target_arch = "wasm32")]
#[inline]
fn elapsed_ns(_start: ()) -> f64 {
    0.0
}
