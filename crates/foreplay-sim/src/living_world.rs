//! Living World M0 (Headless Foundation), Identity Budget & Heredity, and M1 Skip-vs-Continuous
//! Equivalence Gate (`PLAN.md` §14).
//!
//! Pure-Rust, zero-`unsafe`, deterministic headless substrate implementing:
//! - **Four-Tier Temporal Clock & DES Queue** (`TemporalClock`, `DesEvent`, `DesEventQueue`):
//!   120 Hz micro ticks -> 1 Hz meso seconds -> 1-hour macro discrete-event simulation (`BinaryHeap`
//!   keyed by `(sim_hour, seq)` for deterministic tie-breaking).
//! - **Three-Tier Identity Budget & Explicit Heredity** (`IdentityFidelity`, `Tier0Cohort`,
//!   `Tier1SeedIdentity` (8 B), `Tier2PromotedGenome` (64 B bit-packed), `ParentLineage`,
//!   `IdentityRegistry`): hard-capped runtime budgets with deterministic, skip-independent eviction
//!   and explicit Mendelian diploid inheritance.
//! - **Biome Trophic Ecology & Time-Skip Equivalence** (`BiomeEcology`, `LivingWorldSim`):
//!   fixed-point integer-conserving biomass + herbivore + predator dynamics with seasonal carrying
//!   capacity, protected seed-bank minima, hydration promotion/demotion boundary, and 4-month
//!   (2,880-hour) skip-vs-continuous equivalence.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::digest::SimHasher;

/// Micro-tier simulation frequency (120 Hz).
pub const MICRO_TICKS_PER_SEC: u64 = 120;
/// Meso-tier seconds per macro-tier hour.
pub const MESO_SECS_PER_HOUR: u64 = 3_600;
/// Micro ticks per macro-tier hour (`120 * 3600 = 432_000`).
pub const MICRO_TICKS_PER_HOUR: u64 = MICRO_TICKS_PER_SEC * MESO_SECS_PER_HOUR;
/// Hours per simulated day.
pub const HOURS_PER_DAY: u64 = 24;
/// Days per simulated month (30-day calendar).
pub const DAYS_PER_MONTH: u64 = 30;
/// Hours per simulated month (`24 * 30 = 720`).
pub const HOURS_PER_MONTH: u64 = HOURS_PER_DAY * DAYS_PER_MONTH;
/// Hours per simulated 4-month season/equivalence horizon (`4 * 720 = 2_880`).
pub const HOURS_PER_FOUR_MONTHS: u64 = 4 * HOURS_PER_MONTH;
/// Hours per simulated 12-month year (`12 * 720 = 8_640`).
pub const HOURS_PER_YEAR: u64 = 12 * HOURS_PER_MONTH;

/// Fixed-point scaling factor (`1_000_000` micro-units = `1.0`).
pub const FP_SCALE: i64 = 1_000_000;
/// Maximum macro-step chunk size (in hours) used during analytical/RK2 time skips.
pub const MACRO_SKIP_STEP_HOURS: u64 = 24;
/// Current version of deterministic identity-from-seed derivation.
pub const IDENTITY_DERIVATION_VERSION: u16 = 1;
/// Current version of the 64-byte bit-packed [`Tier2PromotedGenome`] layout.
pub const GENOME_SCHEMA_VERSION: u16 = 1;

/// Errors returned by Living World simulation operations.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LivingWorldError {
    #[error("unknown cohort {0}")]
    UnknownCohort(u32),
    #[error("cohort {0} has no available population to promote")]
    CohortEmpty(u32),
    #[error("unknown identity {0}")]
    UnknownIdentity(u64),
    #[error("identity {0} is already hydrated in ECS")]
    AlreadyHydrated(u64),
    #[error("identity {0} is not currently hydrated in ECS")]
    NotHydrated(u64),
    #[error("demotion payload id {payload_id} does not match target id {expected_id}")]
    HydrationIdMismatch { expected_id: u64, payload_id: u64 },
    #[error("tier-1 identity cap reached (max: {max}) with no eligible dead records to evict")]
    Tier1CapReached { max: usize },
    #[error("tier-2 genome cap reached (max: {max}) under fidelity {fidelity:?}")]
    Tier2CapReached {
        max: usize,
        fidelity: IdentityFidelity,
    },
    #[error("tier-2 genome allocation is disabled under IdentityFidelity::SeedOnly")]
    GenomesDisabled,
    #[error("unknown biome {0}")]
    UnknownBiome(u32),
}

// ============================================================================
// Deterministic Seed-Tree Mixing
// ============================================================================

/// SplitMix64 finalizer for deterministic stream-seed mixing.
#[must_use]
pub const fn mix_u64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derives a deterministic RNG stream seed keyed by
/// `(world_seed, subsystem, entity_id, tick, event_id)` as specified in `PLAN.md` §14.
#[must_use]
pub const fn derive_stream_seed(
    world_seed: u64,
    subsystem: u32,
    entity_id: u64,
    tick: u64,
    event_id: u64,
) -> u64 {
    let h0 = mix_u64(world_seed ^ (subsystem as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
    let h1 = mix_u64(h0 ^ entity_id);
    let h2 = mix_u64(h1 ^ tick);
    mix_u64(h2 ^ event_id)
}

// ============================================================================
// 1. Four-Tier Temporal Clock & DES Queue
// ============================================================================

/// Four simulation tiers in the Living World architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SimTier {
    /// Tier 0: Macro analytical & discrete-event simulation (hours / days / seasons / centuries).
    Macro = 0,
    /// Tier 1: Meso regional graph (1 Hz seconds / minutes).
    Meso = 1,
    /// Tier 2: Micro cognitive agents around the player (120 Hz fixed step).
    Micro = 2,
    /// Tier 3: Kinesthetic close-range physics & locomotion (120 Hz fixed step).
    Kinesthetic = 3,
}

/// Summary of cadence transitions triggered by a clock advance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadenceTickSummary {
    /// Number of 120 Hz micro ticks advanced.
    pub micro_ticks: u64,
    /// Number of 1 Hz meso second boundaries crossed.
    pub meso_steps: u64,
    /// Number of 1-hour macro DES boundaries crossed.
    pub macro_hours: u64,
}

/// Deterministic mixed-cadence temporal clock:
/// 120 Hz micro ticks -> 1 Hz meso seconds -> 1-hour macro DES ticks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalClock {
    /// Total elapsed 120 Hz micro ticks.
    pub micro_tick: u64,
    /// Total elapsed 1 Hz meso seconds (`micro_tick / 120`).
    pub meso_second: u64,
    /// Total elapsed 1-hour macro ticks (`meso_second / 3600`).
    pub macro_hour: u64,
}

impl TemporalClock {
    /// Creates a new clock at epoch zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            micro_tick: 0,
            meso_second: 0,
            macro_hour: 0,
        }
    }

    /// Advances the clock by `ticks` 120 Hz micro ticks, rolling over meso seconds and macro hours.
    pub fn advance_micro_ticks(&mut self, ticks: u64) -> CadenceTickSummary {
        let prev_sec = self.meso_second;
        let prev_hour = self.macro_hour;
        self.micro_tick = self.micro_tick.saturating_add(ticks);
        self.meso_second = self.micro_tick / MICRO_TICKS_PER_SEC;
        self.macro_hour = self.meso_second / MESO_SECS_PER_HOUR;
        CadenceTickSummary {
            micro_ticks: ticks,
            meso_steps: self.meso_second.saturating_sub(prev_sec),
            macro_hours: self.macro_hour.saturating_sub(prev_hour),
        }
    }

    /// Advances the clock by `seconds` 1 Hz meso steps.
    pub fn advance_meso_seconds(&mut self, seconds: u64) -> CadenceTickSummary {
        self.advance_micro_ticks(seconds.saturating_mul(MICRO_TICKS_PER_SEC))
    }

    /// Advances the clock by `hours` 1-hour macro steps.
    pub fn advance_macro_hours(&mut self, hours: u64) -> CadenceTickSummary {
        self.advance_micro_ticks(hours.saturating_mul(MICRO_TICKS_PER_HOUR))
    }

    /// Current simulated day (`macro_hour / 24`).
    #[must_use]
    pub const fn sim_day(&self) -> u64 {
        self.macro_hour / HOURS_PER_DAY
    }

    /// Current simulated year (`macro_hour / 8640`).
    #[must_use]
    pub const fn sim_year(&self) -> u64 {
        self.macro_hour / HOURS_PER_YEAR
    }

    /// Current hour within the 8,640-hour seasonal cycle.
    #[must_use]
    pub const fn hour_of_year(&self) -> u64 {
        self.macro_hour % HOURS_PER_YEAR
    }

    /// Current quarter-year season index (`0..4`).
    #[must_use]
    pub const fn season_index(&self) -> u8 {
        ((self.hour_of_year() * 4) / HOURS_PER_YEAR) as u8
    }

    /// Hashes clock state into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.micro_tick);
        h.write_u64(self.meso_second);
        h.write_u64(self.macro_hour);
    }
}

/// Payload variants for macro discrete-event simulation (DES) events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DesEventKind {
    /// Seasonal boundary marker (`0..4`).
    SeasonalShift { season: u8 },
    /// Ecological disturbance applied to a biome (e.g., drought, wildfire, rain bloom).
    BiomeDisturbance {
        biome_id: u32,
        biomass_delta_fp: i64,
        herbivore_delta_fp: i64,
        predator_delta_fp: i64,
    },
    /// Cohort population birth wave.
    CohortBirthWave { cohort_id: u32, count: u32 },
    /// Migration of adult population between two cohorts.
    MigrationPulse {
        from_cohort: u32,
        to_cohort: u32,
        count: u32,
    },
    /// Generic domain event for higher-level systems.
    Custom { tag: u32, payload: u64 },
}

/// A scheduled macro DES event keyed by `(sim_hour, seq)` for strict deterministic ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesEvent {
    /// Target simulation hour when this event executes.
    pub sim_hour: u64,
    /// Monotonically assigned sequence number for deterministic tie-breaking.
    pub seq: u64,
    /// Event payload.
    pub kind: DesEventKind,
}

impl Ord for DesEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sim_hour
            .cmp(&other.sim_hour)
            .then_with(|| self.seq.cmp(&other.seq))
    }
}

impl PartialOrd for DesEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic min-heap discrete-event queue ordered by `(sim_hour, seq)`.
#[derive(Clone, Debug, Default)]
pub struct DesEventQueue {
    heap: BinaryHeap<Reverse<DesEvent>>,
    next_seq: u64,
}

impl DesEventQueue {
    /// Creates an empty DES queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Schedules an event at `sim_hour` and returns its assigned deterministic sequence number.
    pub fn schedule(&mut self, sim_hour: u64, kind: DesEventKind) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.heap.push(Reverse(DesEvent {
            sim_hour,
            seq,
            kind,
        }));
        seq
    }

    /// Returns the earliest scheduled hour, if any.
    #[must_use]
    pub fn peek_next_hour(&self) -> Option<u64> {
        self.heap.peek().map(|r| r.0.sim_hour)
    }

    /// Pops the earliest event with `sim_hour <= up_to_hour`.
    pub fn pop_due(&mut self, up_to_hour: u64) -> Option<DesEvent> {
        if self.peek_next_hour().is_some_and(|h| h <= up_to_hour) {
            self.heap.pop().map(|r| r.0)
        } else {
            None
        }
    }

    /// Drains all events with `sim_hour <= up_to_hour` in exact `(sim_hour, seq)` order.
    pub fn drain_due(&mut self, up_to_hour: u64) -> Vec<DesEvent> {
        let mut out = Vec::new();
        while let Some(ev) = self.pop_due(up_to_hour) {
            out.push(ev);
        }
        out
    }

    /// Number of pending events in the queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Returns `true` if there are no pending events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Returns a canonically sorted snapshot of all pending events (for deterministic hashing).
    #[must_use]
    pub fn sorted_events(&self) -> Vec<DesEvent> {
        let mut events: Vec<DesEvent> = self.heap.iter().map(|r| r.0).collect();
        events.sort();
        events
    }

    /// Hashes queue state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.next_seq);
        let events = self.sorted_events();
        h.write_u64(events.len() as u64);
        for ev in events {
            h.write_u64(ev.sim_hour);
            h.write_u64(ev.seq);
            match ev.kind {
                DesEventKind::SeasonalShift { season } => {
                    h.write_u8(1);
                    h.write_u8(season);
                }
                DesEventKind::BiomeDisturbance {
                    biome_id,
                    biomass_delta_fp,
                    herbivore_delta_fp,
                    predator_delta_fp,
                } => {
                    h.write_u8(2);
                    h.write_u32(biome_id);
                    h.write_u64(biomass_delta_fp as u64);
                    h.write_u64(herbivore_delta_fp as u64);
                    h.write_u64(predator_delta_fp as u64);
                }
                DesEventKind::CohortBirthWave { cohort_id, count } => {
                    h.write_u8(3);
                    h.write_u32(cohort_id);
                    h.write_u32(count);
                }
                DesEventKind::MigrationPulse {
                    from_cohort,
                    to_cohort,
                    count,
                } => {
                    h.write_u8(4);
                    h.write_u32(from_cohort);
                    h.write_u32(to_cohort);
                    h.write_u32(count);
                }
                DesEventKind::Custom { tag, payload } => {
                    h.write_u8(5);
                    h.write_u32(tag);
                    h.write_u64(payload);
                }
            }
        }
    }
}

// ============================================================================
// 2. Three-Tier Identity Budget & Explicit Heredity
// ============================================================================

/// Immutable save/ruleset setting governing Tier-2 DNA/genome storage budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IdentityFidelity {
    /// Default for standard open-world games: zero per-person genetic structs.
    SeedOnly,
    /// Default for living-world games: Tier-2 genomes only for promoted/notable lineages up to cap.
    PromotedLineages { max_dna_records: usize },
    /// Explicit opt-in for breeding/dynasty worlds (still bounded by `max_tracked_identities`).
    FullPopulation,
}

/// Tier-0 background cohort: zero per-person DNA, aggregate integer population & age buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tier0Cohort {
    /// Stable cohort identifier.
    pub cohort_id: u32,
    /// Biome this cohort inhabits.
    pub biome_id: u32,
    /// Culture/faction identifier.
    pub culture_id: u32,
    /// Aggregate juvenile count.
    pub juveniles: u32,
    /// Aggregate adult count.
    pub adults: u32,
    /// Aggregate elder count.
    pub elders: u32,
    /// Cohort-level phenotype trait frequencies (`0..=10_000` basis points per channel).
    pub trait_frequencies_bp: [u16; 8],
}

impl Tier0Cohort {
    /// Creates a new Tier-0 cohort with aggregate age buckets.
    #[must_use]
    pub const fn new(
        cohort_id: u32,
        biome_id: u32,
        culture_id: u32,
        juveniles: u32,
        adults: u32,
        elders: u32,
    ) -> Self {
        Self {
            cohort_id,
            biome_id,
            culture_id,
            juveniles,
            adults,
            elders,
            trait_frequencies_bp: [5_000; 8],
        }
    }

    /// Total aggregate population in this cohort.
    #[must_use]
    pub const fn total_population(&self) -> u64 {
        (self.juveniles as u64) + (self.adults as u64) + (self.elders as u64)
    }

    /// Hashes cohort state into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.cohort_id);
        h.write_u32(self.biome_id);
        h.write_u32(self.culture_id);
        h.write_u32(self.juveniles);
        h.write_u32(self.adults);
        h.write_u32(self.elders);
        for freq in self.trait_frequencies_bp {
            h.write_u32(u32::from(freq));
        }
    }
}

/// Tier-1 tracked/materialized identity: exact **8 bytes** (`#[repr(C)]`), hard-capped by
/// `max_tracked_identities`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Tier1SeedIdentity {
    /// Deterministic 64-bit identity seed.
    pub seed: u64,
}

impl Tier1SeedIdentity {
    /// Creates a deterministic Tier-1 identity seed from world, cohort, and stable ID.
    #[must_use]
    pub const fn derive(world_seed: u64, cohort_id: u32, entity_id: u64) -> Self {
        let seed = derive_stream_seed(
            world_seed,
            (IDENTITY_DERIVATION_VERSION as u32) << 16 | (cohort_id & 0xffff),
            entity_id,
            0,
            0x71e1_5eed,
        );
        Self { seed }
    }

    /// Derives a deterministic baseline quantized trait (`0..=15`) for channel `channel`.
    #[must_use]
    pub const fn baseline_trait(&self, world_seed: u64, channel: u8) -> u8 {
        let mixed = mix_u64(self.seed ^ world_seed ^ ((channel as u64).wrapping_mul(0x9e37)));
        (mixed & 0x0f) as u8
    }
}

/// Explicit parent lineage references so heredity is never reduced to a random child seed hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParentLineage {
    /// Stable ID of parent A (if known/tracked).
    pub parent_a: Option<u64>,
    /// Stable ID of parent B (if known/tracked).
    pub parent_b: Option<u64>,
}

/// Number of diploid trait loci packed into [`Tier2PromotedGenome`] (24 primary + 24 secondary).
pub const GENOME_LOCI_COUNT: usize = 48;

/// Tier-2 promoted bit-packed genome: exact **64 bytes** (`#[repr(C)]`).
///
/// Each byte in `loci_primary` (24 B) and `loci_secondary` (24 B) stores a diploid pair of
/// 4-bit quantized alleles:
/// - High nibble (`byte >> 4`): allele inherited from Parent A (`0..=15`).
/// - Low nibble (`byte & 0x0F`): allele inherited from Parent B (`0..=15`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tier2PromotedGenome {
    /// Bit-layout schema version (`GENOME_SCHEMA_VERSION`).
    pub schema_version: u16,
    /// Reserved bitflags (e.g., founder / notable lineage bits).
    pub flags: u16,
    /// Compact 32-bit digest of explicit parent lineage IDs.
    pub lineage_hash: u32,
    /// 24 primary diploid loci (high nibble = allele A, low nibble = allele B).
    pub loci_primary: [u8; 24],
    /// 24 secondary diploid loci (high nibble = allele A, low nibble = allele B).
    pub loci_secondary: [u8; 24],
    /// Bitmask indicating which of the 48 loci mutated at conception.
    pub mutation_mask: u64,
}

impl Tier2PromotedGenome {
    /// Generates a deterministic founder genome from a [`Tier1SeedIdentity`] and cohort.
    #[must_use]
    pub fn founder(world_seed: u64, cohort_id: u32, identity: Tier1SeedIdentity) -> Self {
        let mut loci_primary = [0u8; 24];
        let mut loci_secondary = [0u8; 24];
        for (i, slot) in loci_primary.iter_mut().enumerate() {
            let h = mix_u64(
                identity.seed
                    ^ world_seed
                    ^ ((cohort_id as u64) << 32)
                    ^ (i as u64).wrapping_mul(0x9e37_79b9),
            );
            *slot = (h & 0xff) as u8;
        }
        for (i, slot) in loci_secondary.iter_mut().enumerate() {
            let h = mix_u64(
                identity.seed
                    ^ world_seed
                    ^ ((cohort_id as u64) << 32)
                    ^ ((i + 24) as u64).wrapping_mul(0xbf58_476d),
            );
            *slot = (h & 0xff) as u8;
        }
        Self {
            schema_version: GENOME_SCHEMA_VERSION,
            flags: 0x0001, // founder bit
            lineage_hash: (mix_u64(identity.seed) & 0xffff_ffff) as u32,
            loci_primary,
            loci_secondary,
            mutation_mask: 0,
        }
    }

    /// Constructs a homozygous genome where every diploid locus has `(allele, allele)`.
    #[must_use]
    pub const fn homozygous(allele: u8) -> Self {
        let a = allele & 0x0f;
        let packed = (a << 4) | a;
        Self {
            schema_version: GENOME_SCHEMA_VERSION,
            flags: 0x0001,
            lineage_hash: 0,
            loci_primary: [packed; 24],
            loci_secondary: [packed; 24],
            mutation_mask: 0,
        }
    }

    /// Explicit Mendelian diploid inheritance from two parent genomes.
    ///
    /// For every locus `i` in `0..48`:
    /// - Selects one 4-bit allele (high or low nibble) deterministically from `parent_a`.
    /// - Selects one 4-bit allele (high or low nibble) deterministically from `parent_b`.
    /// - Optionally applies a bounded `±1` mutation with probability `mutation_rate_ppm / 1_000_000`.
    #[must_use]
    pub fn inherit_from_parents(
        parent_a: &Self,
        parent_b: &Self,
        lineage: ParentLineage,
        world_seed: u64,
        child_id: u64,
        mutation_rate_ppm: u32,
    ) -> Self {
        let mut loci_primary = [0u8; 24];
        let mut loci_secondary = [0u8; 24];
        let mut mutation_mask: u64 = 0;

        let lineage_seed = mix_u64(
            lineage.parent_a.unwrap_or(0).wrapping_mul(0x9e37_79b9)
                ^ lineage.parent_b.unwrap_or(0).wrapping_mul(0xbf58_476d),
        );

        for i in 0..GENOME_LOCI_COUNT {
            let pa_byte = parent_a.locus_byte(i);
            let pb_byte = parent_b.locus_byte(i);

            let rng = derive_stream_seed(world_seed, 0x6e0a, child_id, i as u64, lineage_seed);
            let mut allele_a = if (rng & 1) == 0 {
                pa_byte >> 4
            } else {
                pa_byte & 0x0f
            };
            let mut allele_b = if ((rng >> 1) & 1) == 0 {
                pb_byte >> 4
            } else {
                pb_byte & 0x0f
            };

            if mutation_rate_ppm > 0 {
                let roll = ((rng >> 8) % 1_000_000) as u32;
                if roll < mutation_rate_ppm {
                    let step_up = ((rng >> 32) & 1) == 1;
                    let mutate_a = ((rng >> 33) & 1) == 0;
                    if mutate_a {
                        allele_a = if step_up {
                            allele_a.saturating_add(1).min(15)
                        } else {
                            allele_a.saturating_sub(1)
                        };
                    } else {
                        allele_b = if step_up {
                            allele_b.saturating_add(1).min(15)
                        } else {
                            allele_b.saturating_sub(1)
                        };
                    }
                    mutation_mask |= 1u64 << i;
                }
            }

            let packed = ((allele_a & 0x0f) << 4) | (allele_b & 0x0f);
            if i < 24 {
                loci_primary[i] = packed;
            } else {
                loci_secondary[i - 24] = packed;
            }
        }

        Self {
            schema_version: GENOME_SCHEMA_VERSION,
            flags: 0x0002, // inherited bit
            lineage_hash: (lineage_seed & 0xffff_ffff) as u32,
            loci_primary,
            loci_secondary,
            mutation_mask,
        }
    }

    /// Returns the packed diploid byte at locus `index` (`0..48`).
    #[must_use]
    pub const fn locus_byte(&self, index: usize) -> u8 {
        if index < 24 {
            self.loci_primary[index]
        } else if index < GENOME_LOCI_COUNT {
            self.loci_secondary[index - 24]
        } else {
            0
        }
    }

    /// Returns the expressed additive phenotype `(allele_a + allele_b)` in `0..=30` for locus `index`.
    #[must_use]
    pub const fn locus_phenotype(&self, index: usize) -> u8 {
        let b = self.locus_byte(index);
        (b >> 4) + (b & 0x0f)
    }

    /// Mean expressed phenotype across all 48 loci in fixed-point (`0..=30_000`).
    #[must_use]
    pub fn mean_phenotype_milli(&self) -> u32 {
        let mut sum: u32 = 0;
        for i in 0..GENOME_LOCI_COUNT {
            sum += u32::from(self.locus_phenotype(i));
        }
        (sum * 1_000) / (GENOME_LOCI_COUNT as u32)
    }

    /// Hashes genome canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(u32::from(self.schema_version));
        h.write_u32(u32::from(self.flags));
        h.write_u32(self.lineage_hash);
        h.write_bytes(&self.loci_primary);
        h.write_bytes(&self.loci_secondary);
        h.write_u64(self.mutation_mask);
    }
}

/// Metadata for a tracked Tier-1 identity inside [`IdentityRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackedIdentityRecord {
    /// Stable entity ID.
    pub id: u64,
    /// Originating Tier-0 cohort.
    pub cohort_id: u32,
    /// Exact 8-byte Tier-1 identity seed.
    pub identity: Tier1SeedIdentity,
    /// Explicit parent lineage references.
    pub lineage: ParentLineage,
    /// Simulation hour of birth/allocation.
    pub birth_hour: u64,
    /// Whether this tracked individual is alive.
    pub alive: bool,
    /// Number of currently living direct descendants (prevents premature eviction).
    pub living_descendants: u32,
    /// Whether pinned by active player memory/crime/evidence reference.
    pub pinned_by_evidence: bool,
}

/// Compact tombstone archived when an eligible dead identity is evicted to stay within budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchivedIdentitySummary {
    /// Former stable entity ID (prevents ID resurrection).
    pub id: u64,
    /// Originating cohort ID.
    pub cohort_id: u32,
    /// Explicit parent lineage preserved for historical queries.
    pub lineage: ParentLineage,
    /// Birth hour.
    pub birth_hour: u64,
    /// Hour when archived/evicted.
    pub archived_hour: u64,
    /// Compact trait summary digest.
    pub summary_digest: u64,
}

/// Bounded three-tier identity registry enforcing `IdentityFidelity`, hard runtime caps,
/// explicit parent-lineage heredity, and deterministic skip-independent eviction.
#[derive(Clone, Debug)]
pub struct IdentityRegistry {
    world_seed: u64,
    fidelity: IdentityFidelity,
    max_tracked_identities: usize,
    next_id: u64,
    cohorts: BTreeMap<u32, Tier0Cohort>,
    tier1: BTreeMap<u64, TrackedIdentityRecord>,
    tier2: BTreeMap<u64, Tier2PromotedGenome>,
    tombstones: BTreeMap<u64, ArchivedIdentitySummary>,
}

impl IdentityRegistry {
    /// Creates a new registry with an immutable [`IdentityFidelity`] and Tier-1 hard cap.
    #[must_use]
    pub fn new(world_seed: u64, fidelity: IdentityFidelity, max_tracked_identities: usize) -> Self {
        Self {
            world_seed,
            fidelity,
            max_tracked_identities,
            next_id: 1,
            cohorts: BTreeMap::new(),
            tier1: BTreeMap::new(),
            tier2: BTreeMap::new(),
            tombstones: BTreeMap::new(),
        }
    }

    /// Returns the immutable [`IdentityFidelity`] ruleset setting.
    #[must_use]
    pub const fn fidelity(&self) -> IdentityFidelity {
        self.fidelity
    }

    /// Maximum allowed Tier-1 tracked identities.
    #[must_use]
    pub const fn max_tracked_identities(&self) -> usize {
        self.max_tracked_identities
    }

    /// Maximum allowed Tier-2 promoted genomes under the current [`IdentityFidelity`].
    #[must_use]
    pub const fn max_tier2_genomes(&self) -> usize {
        match self.fidelity {
            IdentityFidelity::SeedOnly => 0,
            IdentityFidelity::PromotedLineages { max_dna_records } => max_dna_records,
            IdentityFidelity::FullPopulation => self.max_tracked_identities,
        }
    }

    /// Registers or replaces a Tier-0 cohort.
    pub fn register_cohort(&mut self, cohort: Tier0Cohort) {
        self.cohorts.insert(cohort.cohort_id, cohort);
    }

    /// Returns a read-only reference to a Tier-0 cohort.
    #[must_use]
    pub fn cohort(&self, cohort_id: u32) -> Option<&Tier0Cohort> {
        self.cohorts.get(&cohort_id)
    }

    /// Returns a mutable reference to a Tier-0 cohort.
    pub fn cohort_mut(&mut self, cohort_id: u32) -> Option<&mut Tier0Cohort> {
        self.cohorts.get_mut(&cohort_id)
    }

    /// Number of active Tier-1 tracked identities.
    #[must_use]
    pub fn tier1_count(&self) -> usize {
        self.tier1.len()
    }

    /// Number of active Tier-2 promoted genomes.
    #[must_use]
    pub fn tier2_count(&self) -> usize {
        self.tier2.len()
    }

    /// Number of archived tombstones.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    /// Looks up a tracked Tier-1 record.
    #[must_use]
    pub fn get_tier1(&self, id: u64) -> Option<&TrackedIdentityRecord> {
        self.tier1.get(&id)
    }

    /// Looks up a promoted Tier-2 genome.
    #[must_use]
    pub fn get_tier2(&self, id: u64) -> Option<&Tier2PromotedGenome> {
        self.tier2.get(&id)
    }

    /// Looks up an archived tombstone by ID.
    #[must_use]
    pub fn get_tombstone(&self, id: u64) -> Option<&ArchivedIdentitySummary> {
        self.tombstones.get(&id)
    }

    /// Marks a tracked identity as dead (making it eligible for deterministic eviction once it has
    /// no living descendants and no evidence pins).
    pub fn mark_dead(&mut self, id: u64) -> Result<(), LivingWorldError> {
        let lineage = {
            let rec = self
                .tier1
                .get_mut(&id)
                .ok_or(LivingWorldError::UnknownIdentity(id))?;
            if !rec.alive {
                return Ok(());
            }
            rec.alive = false;
            rec.lineage
        };
        if let Some(pa) = lineage.parent_a
            && let Some(parent_rec) = self.tier1.get_mut(&pa)
        {
            parent_rec.living_descendants = parent_rec.living_descendants.saturating_sub(1);
        }
        if let Some(pb) = lineage.parent_b
            && lineage.parent_b != lineage.parent_a
            && let Some(parent_rec) = self.tier1.get_mut(&pb)
        {
            parent_rec.living_descendants = parent_rec.living_descendants.saturating_sub(1);
        }
        Ok(())
    }

    /// Pins or unpins a tracked identity due to player memory/crime/evidence references.
    pub fn set_evidence_pin(&mut self, id: u64, pinned: bool) -> Result<(), LivingWorldError> {
        let rec = self
            .tier1
            .get_mut(&id)
            .ok_or(LivingWorldError::UnknownIdentity(id))?;
        rec.pinned_by_evidence = pinned;
        Ok(())
    }

    /// Deterministically evicts the single lowest-priority eligible dead record:
    /// `!alive && living_descendants == 0 && !pinned_by_evidence`, ordered by smallest
    /// `(birth_hour, id)` (skip-independent, never wall-clock).
    pub fn evict_one_eligible(&mut self, current_hour: u64) -> Option<ArchivedIdentitySummary> {
        let victim_id = self
            .tier1
            .values()
            .filter(|r| !r.alive && r.living_descendants == 0 && !r.pinned_by_evidence)
            .min_by_key(|r| (r.birth_hour, r.id))
            .map(|r| r.id)?;

        let rec = self.tier1.remove(&victim_id)?;
        let genome = self.tier2.remove(&victim_id);

        let mut h = SimHasher::new();
        h.write_u64(rec.identity.seed);
        if let Some(g) = genome {
            g.hash_into(&mut h);
        }
        let summary = ArchivedIdentitySummary {
            id: rec.id,
            cohort_id: rec.cohort_id,
            lineage: rec.lineage,
            birth_hour: rec.birth_hour,
            archived_hour: current_hour,
            summary_digest: h.finish(),
        };
        self.tombstones.insert(rec.id, summary);
        Some(summary)
    }

    /// Allocates a new Tier-1 tracked identity, enforcing `max_tracked_identities` via
    /// deterministic eviction of eligible dead leaves if needed.
    pub fn allocate_tier1(
        &mut self,
        cohort_id: u32,
        lineage: ParentLineage,
        birth_hour: u64,
    ) -> Result<TrackedIdentityRecord, LivingWorldError> {
        if !self.cohorts.contains_key(&cohort_id) {
            return Err(LivingWorldError::UnknownCohort(cohort_id));
        }
        if self.tier1.len() >= self.max_tracked_identities
            && self.evict_one_eligible(birth_hour).is_none()
        {
            return Err(LivingWorldError::Tier1CapReached {
                max: self.max_tracked_identities,
            });
        }

        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let identity = Tier1SeedIdentity::derive(self.world_seed, cohort_id, id);
        let rec = TrackedIdentityRecord {
            id,
            cohort_id,
            identity,
            lineage,
            birth_hour,
            alive: true,
            living_descendants: 0,
            pinned_by_evidence: false,
        };
        self.tier1.insert(id, rec);

        if let Some(pa) = lineage.parent_a
            && let Some(parent_rec) = self.tier1.get_mut(&pa)
        {
            parent_rec.living_descendants = parent_rec.living_descendants.saturating_add(1);
        }
        if let Some(pb) = lineage.parent_b
            && lineage.parent_b != lineage.parent_a
            && let Some(parent_rec) = self.tier1.get_mut(&pb)
        {
            parent_rec.living_descendants = parent_rec.living_descendants.saturating_add(1);
        }

        Ok(rec)
    }

    /// Promotes an existing Tier-1 identity to a 64-byte [`Tier2PromotedGenome`], enforcing the
    /// immutable [`IdentityFidelity`] cap.
    pub fn promote_to_tier2(
        &mut self,
        id: u64,
        genome: Tier2PromotedGenome,
        current_hour: u64,
    ) -> Result<Tier2PromotedGenome, LivingWorldError> {
        if !self.tier1.contains_key(&id) {
            return Err(LivingWorldError::UnknownIdentity(id));
        }
        let cap = self.max_tier2_genomes();
        if cap == 0 {
            return Err(LivingWorldError::GenomesDisabled);
        }
        if !self.tier2.contains_key(&id) && self.tier2.len() >= cap {
            // Try deterministic eviction of an eligible dead Tier-2 holder first.
            let victim = self
                .tier2
                .keys()
                .filter_map(|k| self.tier1.get(k))
                .filter(|r| !r.alive && r.living_descendants == 0 && !r.pinned_by_evidence)
                .min_by_key(|r| (r.birth_hour, r.id))
                .map(|r| r.id);
            if let Some(vid) = victim {
                let rec = self.tier1.remove(&vid);
                let old_genome = self.tier2.remove(&vid);
                if let Some(rec) = rec {
                    let mut h = SimHasher::new();
                    h.write_u64(rec.identity.seed);
                    if let Some(g) = old_genome {
                        g.hash_into(&mut h);
                    }
                    self.tombstones.insert(
                        rec.id,
                        ArchivedIdentitySummary {
                            id: rec.id,
                            cohort_id: rec.cohort_id,
                            lineage: rec.lineage,
                            birth_hour: rec.birth_hour,
                            archived_hour: current_hour,
                            summary_digest: h.finish(),
                        },
                    );
                }
            } else {
                return Err(LivingWorldError::Tier2CapReached {
                    max: cap,
                    fidelity: self.fidelity,
                });
            }
        }
        self.tier2.insert(id, genome);
        Ok(genome)
    }

    /// Spawns a child with explicit [`ParentLineage`] and Mendelian diploid inheritance from both
    /// parents' Tier-2 genomes (when promoted).
    pub fn spawn_offspring(
        &mut self,
        cohort_id: u32,
        parent_a: u64,
        parent_b: u64,
        birth_hour: u64,
        mutation_rate_ppm: u32,
    ) -> Result<(TrackedIdentityRecord, Option<Tier2PromotedGenome>), LivingWorldError> {
        let ga = self.tier2.get(&parent_a).copied();
        let gb = self.tier2.get(&parent_b).copied();
        let lineage = ParentLineage {
            parent_a: Some(parent_a),
            parent_b: Some(parent_b),
        };
        let rec = self.allocate_tier1(cohort_id, lineage, birth_hour)?;
        let child_genome = match (ga, gb) {
            (Some(a), Some(b)) if self.max_tier2_genomes() > 0 => {
                let g = Tier2PromotedGenome::inherit_from_parents(
                    &a,
                    &b,
                    lineage,
                    self.world_seed,
                    rec.id,
                    mutation_rate_ppm,
                );
                Some(self.promote_to_tier2(rec.id, g, birth_hour)?)
            }
            _ => None,
        };
        Ok((rec, child_genome))
    }

    /// Hashes registry state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.world_seed);
        match self.fidelity {
            IdentityFidelity::SeedOnly => h.write_u8(0),
            IdentityFidelity::PromotedLineages { max_dna_records } => {
                h.write_u8(1);
                h.write_u64(max_dna_records as u64);
            }
            IdentityFidelity::FullPopulation => h.write_u8(2),
        }
        h.write_u64(self.max_tracked_identities as u64);
        h.write_u64(self.next_id);

        h.write_u64(self.cohorts.len() as u64);
        for c in self.cohorts.values() {
            c.hash_into(h);
        }
        h.write_u64(self.tier1.len() as u64);
        for r in self.tier1.values() {
            h.write_u64(r.id);
            h.write_u32(r.cohort_id);
            h.write_u64(r.identity.seed);
            h.write_u64(r.lineage.parent_a.unwrap_or(0));
            h.write_u64(r.lineage.parent_b.unwrap_or(0));
            h.write_u64(r.birth_hour);
            h.write_bool(r.alive);
            h.write_u32(r.living_descendants);
            h.write_bool(r.pinned_by_evidence);
        }
        h.write_u64(self.tier2.len() as u64);
        for (&id, g) in &self.tier2 {
            h.write_u64(id);
            g.hash_into(h);
        }
        h.write_u64(self.tombstones.len() as u64);
        for t in self.tombstones.values() {
            h.write_u64(t.id);
            h.write_u32(t.cohort_id);
            h.write_u64(t.birth_hour);
            h.write_u64(t.archived_hour);
            h.write_u64(t.summary_digest);
        }
    }
}

// ============================================================================
// 3. Biome Trophic Ecology (Fixed-Point Integer-Conserving + Seasonal Capacity)
// ============================================================================

/// Pure-integer seasonal wave in `[-FP_SCALE, +FP_SCALE]` with period `HOURS_PER_YEAR` (8,640 h).
///
/// Uses a smooth piecewise-parabolic sine wave (zero floating-point transcendentals, bit-exact
/// across all CPU architectures).
#[must_use]
pub const fn seasonal_wave_fp(sim_hour: u64) -> i64 {
    let phase = (sim_hour % HOURS_PER_YEAR) as i128;
    let half = (HOURS_PER_YEAR / 2) as i128; // 4_320
    let (u, sign) = if phase < half {
        (phase, 1_i128)
    } else {
        (phase - half, -1_i128)
    };
    // Smooth parabola 4 * u * (half - u) / half^2 in [0, 1], scaled by FP_SCALE.
    let num = 4 * u * (half - u) * (FP_SCALE as i128);
    let den = half * half;
    (sign * (num / den)) as i64
}

/// Calibrated fixed-point biome trophic ecology (plant biomass, herbivores, predators) with
/// seasonal carrying capacity and protected seed-bank/refuge minima to prevent discretization
/// collapse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiomeEcology {
    /// Stable biome identifier.
    pub biome_id: u32,
    /// Plant biomass in fixed-point (`FP_SCALE` = 1.0 unit).
    pub biomass_fp: i64,
    /// Herbivore cohort count in fixed-point (`FP_SCALE` = 1.0 individual).
    pub herbivores_fp: i64,
    /// Predator cohort count in fixed-point (`FP_SCALE` = 1.0 individual).
    pub predators_fp: i64,
    /// Base annual carrying capacity for plant biomass in fixed-point.
    pub base_carrying_capacity_fp: i64,
    /// Seasonal carrying-capacity amplitude in fixed-point fraction (e.g., `200_000` = ±20%).
    pub seasonal_amplitude_fp: i64,
    /// Protected plant seed-bank floor (prevents extinction).
    pub biomass_min_fp: i64,
    /// Protected herbivore refuge floor.
    pub herbivore_min_fp: i64,
    /// Protected predator refuge floor.
    pub predator_min_fp: i64,
    /// Hourly logistic plant regrowth rate (`FP_SCALE` = 1.0/hr; e.g. `2_000` = 0.002/hr).
    pub plant_growth_rate_fp: i64,
    /// Half-saturation biomass constant for herbivore grazing.
    pub grazing_half_sat_fp: i64,
    /// Maximum hourly grazing rate per herbivore.
    pub max_grazing_rate_fp: i64,
    /// Herbivore biomass-to-population conversion efficiency (`FP_SCALE` = 1.0).
    pub herbivore_efficiency_fp: i64,
    /// Herbivore baseline hourly mortality rate.
    pub herbivore_mortality_fp: i64,
    /// Half-saturation herbivore constant for predation.
    pub predation_half_sat_fp: i64,
    /// Maximum hourly predation rate per predator.
    pub max_predation_rate_fp: i64,
    /// Predator prey-to-predator conversion efficiency.
    pub predator_efficiency_fp: i64,
    /// Predator baseline hourly mortality rate.
    pub predator_mortality_fp: i64,
}

impl BiomeEcology {
    /// Creates a calibrated temperate forest/meadow biome in healthy seasonal dynamic equilibrium.
    #[must_use]
    pub const fn temperate_default(biome_id: u32) -> Self {
        Self {
            biome_id,
            biomass_fp: 800 * FP_SCALE,
            herbivores_fp: 120 * FP_SCALE,
            predators_fp: 18 * FP_SCALE,
            base_carrying_capacity_fp: 1_000 * FP_SCALE,
            seasonal_amplitude_fp: 200_000, // ±20%
            biomass_min_fp: 50 * FP_SCALE,
            herbivore_min_fp: 5 * FP_SCALE,
            predator_min_fp: 2 * FP_SCALE,
            plant_growth_rate_fp: 2_000,    // 0.0020 / hr
            grazing_half_sat_fp: 250 * FP_SCALE,
            max_grazing_rate_fp: 4_000,     // 0.0040 / hr
            herbivore_efficiency_fp: 350_000, // 0.35
            herbivore_mortality_fp: 800,    // 0.0008 / hr
            predation_half_sat_fp: 80 * FP_SCALE,
            max_predation_rate_fp: 3_000,   // 0.0030 / hr
            predator_efficiency_fp: 250_000, // 0.25
            predator_mortality_fp: 450,     // 0.00045 / hr
        }
    }

    /// Seasonal carrying capacity at `sim_hour` in fixed-point.
    #[must_use]
    pub const fn carrying_capacity_fp(&self, sim_hour: u64) -> i64 {
        let wave = seasonal_wave_fp(sim_hour) as i128;
        let scale = (FP_SCALE as i128) + (self.seasonal_amplitude_fp as i128 * wave) / (FP_SCALE as i128);
        let k = ((self.base_carrying_capacity_fp as i128) * scale) / (FP_SCALE as i128);
        let min_k = self.biomass_min_fp as i128 * 2;
        if k < min_k {
            min_k as i64
        } else {
            k as i64
        }
    }

    /// Evaluates instantaneous hourly derivatives `(dB/dt, dH/dt, dP/dt)` in fixed-point per hour
    /// at state `(b, h, p)` and `sim_hour`.
    #[must_use]
    const fn derivatives_fp(&self, b: i64, h: i64, p: i64, sim_hour: u64) -> (i64, i64, i64) {
        let s = FP_SCALE as i128;
        let bi = b as i128;
        let hi = h as i128;
        let pi = p as i128;
        let k = self.carrying_capacity_fp(sim_hour) as i128;

        // Logistic plant regrowth: r * B * (K - B) / K
        let plant_grow = (((self.plant_growth_rate_fp as i128) * bi) / s) * (k - bi) / k;

        // Holling Type II herbivore grazing: g_max * H * B / (B + B_half)
        let grazing_den = bi + (self.grazing_half_sat_fp as i128);
        let grazing = if grazing_den > 0 {
            (((self.max_grazing_rate_fp as i128) * hi) / s) * bi / grazing_den
        } else {
            0
        };

        // Holling Type II predation: p_max * P * H / (H + H_half)
        let pred_den = hi + (self.predation_half_sat_fp as i128);
        let predation = if pred_den > 0 {
            (((self.max_predation_rate_fp as i128) * pi) / s) * hi / pred_den
        } else {
            0
        };

        let db = plant_grow - grazing;
        let dh = ((self.herbivore_efficiency_fp as i128) * grazing) / s
            - ((self.herbivore_mortality_fp as i128) * hi) / s
            - predation;
        let dp = ((self.predator_efficiency_fp as i128) * predation) / s
            - ((self.predator_mortality_fp as i128) * pi) / s;

        (db as i64, dh as i64, dp as i64)
    }

    /// Clamps `(b, h, p)` to calibrated conservation bounds (protected seed-bank/refuge minima
    /// and upper capacity envelope).
    #[must_use]
    const fn clamp_state(&self, b: i64, h: i64, p: i64, sim_hour: u64) -> (i64, i64, i64) {
        let max_b = self.carrying_capacity_fp(sim_hour) + (self.base_carrying_capacity_fp / 2);
        let max_h = self.base_carrying_capacity_fp;
        let max_p = self.base_carrying_capacity_fp / 2;

        let bc = if b < self.biomass_min_fp {
            self.biomass_min_fp
        } else if b > max_b {
            max_b
        } else {
            b
        };
        let hc = if h < self.herbivore_min_fp {
            self.herbivore_min_fp
        } else if h > max_h {
            max_h
        } else {
            h
        };
        let pc = if p < self.predator_min_fp {
            self.predator_min_fp
        } else if p > max_p {
            max_p
        } else {
            p
        };
        (bc, hc, pc)
    }

    /// Advances the biome by a single continuous hour (1-hour Euler step).
    pub fn step_one_hour(&mut self, sim_hour: u64) {
        let (db, dh, dp) =
            self.derivatives_fp(self.biomass_fp, self.herbivores_fp, self.predators_fp, sim_hour);
        let (b, h, p) = self.clamp_state(
            self.biomass_fp.saturating_add(db),
            self.herbivores_fp.saturating_add(dh),
            self.predators_fp.saturating_add(dp),
            sim_hour + 1,
        );
        self.biomass_fp = b;
        self.herbivores_fp = h;
        self.predators_fp = p;
    }

    /// Advances the biome by `dt_hours` using a second-order fixed-point midpoint (RK2) macro-step,
    /// preserving tight skip-vs-continuous equivalence over multi-month horizons.
    pub fn step_macro_hours(&mut self, start_hour: u64, dt_hours: u64) {
        if dt_hours == 0 {
            return;
        }
        if dt_hours == 1 {
            self.step_one_hour(start_hour);
            return;
        }
        let dt = dt_hours as i128;
        let (db1, dh1, dp1) =
            self.derivatives_fp(self.biomass_fp, self.herbivores_fp, self.predators_fp, start_hour);

        let mid_b = (self.biomass_fp as i128 + (db1 as i128 * dt) / 2) as i64;
        let mid_h = (self.herbivores_fp as i128 + (dh1 as i128 * dt) / 2) as i64;
        let mid_p = (self.predators_fp as i128 + (dp1 as i128 * dt) / 2) as i64;
        let mid_hour = start_hour + dt_hours / 2;
        let (mid_b, mid_h, mid_p) = self.clamp_state(mid_b, mid_h, mid_p, mid_hour);

        let (db2, dh2, dp2) = self.derivatives_fp(mid_b, mid_h, mid_p, mid_hour);
        let next_b = (self.biomass_fp as i128 + db2 as i128 * dt) as i64;
        let next_h = (self.herbivores_fp as i128 + dh2 as i128 * dt) as i64;
        let next_p = (self.predators_fp as i128 + dp2 as i128 * dt) as i64;

        let (b, h, p) = self.clamp_state(next_b, next_h, next_p, start_hour + dt_hours);
        self.biomass_fp = b;
        self.herbivores_fp = h;
        self.predators_fp = p;
    }

    /// Applies an instantaneous disturbance delta while honoring conservation bounds.
    pub fn apply_disturbance(
        &mut self,
        biomass_delta_fp: i64,
        herbivore_delta_fp: i64,
        predator_delta_fp: i64,
        sim_hour: u64,
    ) {
        let (b, h, p) = self.clamp_state(
            self.biomass_fp.saturating_add(biomass_delta_fp),
            self.herbivores_fp.saturating_add(herbivore_delta_fp),
            self.predators_fp.saturating_add(predator_delta_fp),
            sim_hour,
        );
        self.biomass_fp = b;
        self.herbivores_fp = h;
        self.predators_fp = p;
    }

    /// Hashes biome ecology canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.biome_id);
        h.write_u64(self.biomass_fp as u64);
        h.write_u64(self.herbivores_fp as u64);
        h.write_u64(self.predators_fp as u64);
        h.write_u64(self.base_carrying_capacity_fp as u64);
        h.write_u64(self.seasonal_amplitude_fp as u64);
    }
}

// ============================================================================
// 4. Hydration Boundary (Tier-0/1/2 <-> Live ECS Agent)
// ============================================================================

/// Live ECS-side mutable state of a hydrated agent promoted from [`LivingWorldSim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HydratedAgentState {
    /// Stable identity ID.
    pub id: u64,
    /// Cohort this agent belongs to.
    pub cohort_id: u32,
    /// Exact 8-byte Tier-1 seed identity.
    pub tier1: Tier1SeedIdentity,
    /// Optional 64-byte Tier-2 genome (present when promoted under fidelity rules).
    pub genome: Option<Tier2PromotedGenome>,
    /// Explicit parent lineage.
    pub lineage: ParentLineage,
    /// Current health in basis points (`0..=10_000`).
    pub health_bp: u16,
    /// Current stamina in basis points (`0..=10_000`).
    pub stamina_bp: u16,
    /// Accumulated age in simulation hours.
    pub age_hours: u64,
    /// Accumulated physical scars/injuries.
    pub scar_count: u16,
    /// Compact episodic memory digest mutated while live in ECS.
    pub memory_digest: u64,
    /// Whether the agent is alive.
    pub alive: bool,
}

/// Sparse post-birth diff stored when a hydrated agent is demoted back to macro storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSparseDiff {
    /// Last recorded health in basis points.
    pub health_bp: u16,
    /// Last recorded stamina in basis points.
    pub stamina_bp: u16,
    /// Last recorded age in simulation hours.
    pub age_hours: u64,
    /// Accumulated scars.
    pub scar_count: u16,
    /// Last recorded episodic memory digest.
    pub memory_digest: u64,
    /// Simulation hour of demotion.
    pub demoted_at_hour: u64,
    /// Whether the agent was alive on demotion.
    pub alive: bool,
}

// ============================================================================
// 5. LivingWorldSim Headless Orchestrator
// ============================================================================

/// Self-contained headless Living World M0/M1 simulation orchestrator.
#[derive(Clone, Debug)]
pub struct LivingWorldSim {
    world_seed: u64,
    clock: TemporalClock,
    des_queue: DesEventQueue,
    identity: IdentityRegistry,
    biomes: BTreeMap<u32, BiomeEcology>,
    hydrated_agents: BTreeMap<u64, HydratedAgentState>,
    sparse_diff_log: BTreeMap<u64, AgentSparseDiff>,
    processed_des_events: u64,
}

impl LivingWorldSim {
    /// Creates a new headless [`LivingWorldSim`] with an immutable [`IdentityFidelity`] and
    /// Tier-1 identity cap.
    #[must_use]
    pub fn new(world_seed: u64, fidelity: IdentityFidelity, max_tracked_identities: usize) -> Self {
        Self {
            world_seed,
            clock: TemporalClock::new(),
            des_queue: DesEventQueue::new(),
            identity: IdentityRegistry::new(world_seed, fidelity, max_tracked_identities),
            biomes: BTreeMap::new(),
            hydrated_agents: BTreeMap::new(),
            sparse_diff_log: BTreeMap::new(),
            processed_des_events: 0,
        }
    }

    /// World root seed.
    #[must_use]
    pub const fn world_seed(&self) -> u64 {
        self.world_seed
    }

    /// Current mixed-cadence [`TemporalClock`].
    #[must_use]
    pub const fn clock(&self) -> TemporalClock {
        self.clock
    }

    /// Read-only access to the [`DesEventQueue`].
    #[must_use]
    pub const fn des_queue(&self) -> &DesEventQueue {
        &self.des_queue
    }

    /// Read-only access to the [`IdentityRegistry`].
    #[must_use]
    pub const fn identity(&self) -> &IdentityRegistry {
        &self.identity
    }

    /// Mutable access to the [`IdentityRegistry`].
    pub fn identity_mut(&mut self) -> &mut IdentityRegistry {
        &mut self.identity
    }

    /// Total number of macro DES events executed so far.
    #[must_use]
    pub const fn processed_des_events(&self) -> u64 {
        self.processed_des_events
    }

    /// Registers a biome ecology cell.
    pub fn register_biome(&mut self, biome: BiomeEcology) {
        self.biomes.insert(biome.biome_id, biome);
    }

    /// Returns a biome ecology cell by ID.
    #[must_use]
    pub fn biome(&self, biome_id: u32) -> Option<&BiomeEcology> {
        self.biomes.get(&biome_id)
    }

    /// Schedules a macro DES event at `sim_hour` and returns its deterministic sequence number.
    pub fn schedule_des_event(&mut self, sim_hour: u64, kind: DesEventKind) -> u64 {
        self.des_queue.schedule(sim_hour, kind)
    }

    /// Advances the simulation by `ticks` 120 Hz micro ticks, executing macro ecology & DES
    /// whenever an hour boundary is crossed.
    pub fn step_micro_ticks(&mut self, ticks: u64) -> CadenceTickSummary {
        let start_hour = self.clock.macro_hour;
        let summary = self.clock.advance_micro_ticks(ticks);
        for offset in 0..summary.macro_hours {
            let h = start_hour + offset;
            self.step_ecology_one_hour(h);
            self.process_due_des_events(h + 1);
        }
        summary
    }

    /// Advances the simulation continuously hour-by-hour for `hours` macro hours.
    pub fn step_continuous_hours(&mut self, hours: u64) {
        for _ in 0..hours {
            let current_hour = self.clock.macro_hour;
            self.step_ecology_one_hour(current_hour);
            self.clock.advance_macro_hours(1);
            self.process_due_des_events(self.clock.macro_hour);
        }
    }

    /// Advances the simulation by `hours` using analytical/RK2 macro-stepping while splitting
    /// cleanly at every scheduled DES event boundary so events fire at exact hours.
    pub fn skip_hours(&mut self, hours: u64) {
        let target_hour = self.clock.macro_hour.saturating_add(hours);
        while self.clock.macro_hour < target_hour {
            let now = self.clock.macro_hour;
            let remaining = target_hour - now;
            let next_event_delta = self
                .des_queue
                .peek_next_hour()
                .filter(|&ev_h| ev_h > now && ev_h <= target_hour)
                .map(|ev_h| ev_h - now);

            let chunk = remaining
                .min(MACRO_SKIP_STEP_HOURS)
                .min(next_event_delta.unwrap_or(u64::MAX));

            for biome in self.biomes.values_mut() {
                biome.step_macro_hours(now, chunk);
            }
            self.clock.advance_macro_hours(chunk);
            self.process_due_des_events(self.clock.macro_hour);
        }
    }

    /// Promotes an adult/juvenile from `cohort_id` into a live [`HydratedAgentState`], decrementing
    /// the Tier-0 cohort population by 1 to maintain a single source of truth.
    pub fn promote_to_ecs(
        &mut self,
        cohort_id: u32,
    ) -> Result<HydratedAgentState, LivingWorldError> {
        let birth_hour = self.clock.macro_hour;
        {
            let cohort = self
                .identity
                .cohort_mut(cohort_id)
                .ok_or(LivingWorldError::UnknownCohort(cohort_id))?;
            if cohort.adults > 0 {
                cohort.adults -= 1;
            } else if cohort.juveniles > 0 {
                cohort.juveniles -= 1;
            } else if cohort.elders > 0 {
                cohort.elders -= 1;
            } else {
                return Err(LivingWorldError::CohortEmpty(cohort_id));
            }
        }

        let rec = match self
            .identity
            .allocate_tier1(cohort_id, ParentLineage::default(), birth_hour)
        {
            Ok(r) => r,
            Err(e) => {
                // Roll back cohort decrement on cap failure.
                if let Some(cohort) = self.identity.cohort_mut(cohort_id) {
                    cohort.adults = cohort.adults.saturating_add(1);
                }
                return Err(e);
            }
        };

        let genome = if self.identity.max_tier2_genomes() > 0
            && self.identity.tier2_count() < self.identity.max_tier2_genomes()
        {
            let g = Tier2PromotedGenome::founder(self.world_seed, cohort_id, rec.identity);
            self.identity.promote_to_tier2(rec.id, g, birth_hour).ok()
        } else {
            None
        };

        let state = HydratedAgentState {
            id: rec.id,
            cohort_id,
            tier1: rec.identity,
            genome,
            lineage: rec.lineage,
            health_bp: 10_000,
            stamina_bp: 10_000,
            age_hours: 20 * HOURS_PER_YEAR,
            scar_count: 0,
            memory_digest: mix_u64(rec.identity.seed ^ 0x4e4d_0001),
            alive: true,
        };
        self.hydrated_agents.insert(rec.id, state);
        Ok(state)
    }

    /// Re-hydrates an already tracked identity into ECS, restoring any persisted
    /// [`AgentSparseDiff`] mutations without silent resets.
    pub fn rehydrate_from_id(&mut self, id: u64) -> Result<HydratedAgentState, LivingWorldError> {
        if self.hydrated_agents.contains_key(&id) {
            return Err(LivingWorldError::AlreadyHydrated(id));
        }
        let rec = *self
            .identity
            .get_tier1(id)
            .ok_or(LivingWorldError::UnknownIdentity(id))?;
        let genome = self.identity.get_tier2(id).copied();
        let diff = self.sparse_diff_log.get(&id).copied();

        if rec.alive
            && let Some(cohort) = self.identity.cohort_mut(rec.cohort_id)
            && cohort.adults > 0
        {
            cohort.adults -= 1;
        }

        let elapsed_since_demote = diff
            .map(|d| self.clock.macro_hour.saturating_sub(d.demoted_at_hour))
            .unwrap_or(0);

        let state = match diff {
            Some(d) => HydratedAgentState {
                id: rec.id,
                cohort_id: rec.cohort_id,
                tier1: rec.identity,
                genome,
                lineage: rec.lineage,
                health_bp: d.health_bp,
                stamina_bp: d.stamina_bp,
                age_hours: if d.alive {
                    d.age_hours.saturating_add(elapsed_since_demote)
                } else {
                    d.age_hours
                },
                scar_count: d.scar_count,
                memory_digest: d.memory_digest,
                alive: d.alive,
            },
            None => HydratedAgentState {
                id: rec.id,
                cohort_id: rec.cohort_id,
                tier1: rec.identity,
                genome,
                lineage: rec.lineage,
                health_bp: 10_000,
                stamina_bp: 10_000,
                age_hours: self.clock.macro_hour.saturating_sub(rec.birth_hour),
                scar_count: 0,
                memory_digest: mix_u64(rec.identity.seed ^ 0x4e4d_0001),
                alive: rec.alive,
            },
        };
        self.hydrated_agents.insert(id, state);
        Ok(state)
    }

    /// Demotes a live ECS agent back to macro storage, preserving all mutated state in
    /// `sparse_diff_log` and folding living population back into its Tier-0 cohort.
    pub fn demote_from_ecs(
        &mut self,
        id: u64,
        mutated_state: HydratedAgentState,
    ) -> Result<(), LivingWorldError> {
        if mutated_state.id != id {
            return Err(LivingWorldError::HydrationIdMismatch {
                expected_id: id,
                payload_id: mutated_state.id,
            });
        }
        if self.hydrated_agents.remove(&id).is_none() {
            return Err(LivingWorldError::NotHydrated(id));
        }

        self.sparse_diff_log.insert(
            id,
            AgentSparseDiff {
                health_bp: mutated_state.health_bp,
                stamina_bp: mutated_state.stamina_bp,
                age_hours: mutated_state.age_hours,
                scar_count: mutated_state.scar_count,
                memory_digest: mutated_state.memory_digest,
                demoted_at_hour: self.clock.macro_hour,
                alive: mutated_state.alive,
            },
        );

        if mutated_state.alive {
            if let Some(cohort) = self.identity.cohort_mut(mutated_state.cohort_id) {
                cohort.adults = cohort.adults.saturating_add(1);
            }
        } else {
            let _ = self.identity.mark_dead(id);
        }
        Ok(())
    }

    /// Returns the persisted sparse diff for a demoted agent, if any.
    #[must_use]
    pub fn sparse_diff(&self, id: u64) -> Option<&AgentSparseDiff> {
        self.sparse_diff_log.get(&id)
    }

    /// Computes a bit-exact FNV-1a 64-bit digest of the entire Living World simulation state.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.world_seed);
        self.clock.hash_into(&mut h);
        self.des_queue.hash_into(&mut h);
        self.identity.hash_into(&mut h);

        h.write_u64(self.biomes.len() as u64);
        for biome in self.biomes.values() {
            biome.hash_into(&mut h);
        }

        h.write_u64(self.hydrated_agents.len() as u64);
        for a in self.hydrated_agents.values() {
            h.write_u64(a.id);
            h.write_u32(a.cohort_id);
            h.write_u64(a.tier1.seed);
            h.write_u32(u32::from(a.health_bp));
            h.write_u32(u32::from(a.stamina_bp));
            h.write_u64(a.age_hours);
            h.write_u32(u32::from(a.scar_count));
            h.write_u64(a.memory_digest);
            h.write_bool(a.alive);
        }

        h.write_u64(self.sparse_diff_log.len() as u64);
        for (&id, d) in &self.sparse_diff_log {
            h.write_u64(id);
            h.write_u32(u32::from(d.health_bp));
            h.write_u32(u32::from(d.stamina_bp));
            h.write_u64(d.age_hours);
            h.write_u32(u32::from(d.scar_count));
            h.write_u64(d.memory_digest);
            h.write_u64(d.demoted_at_hour);
            h.write_bool(d.alive);
        }

        h.write_u64(self.processed_des_events);
        h.finish()
    }

    fn step_ecology_one_hour(&mut self, sim_hour: u64) {
        for biome in self.biomes.values_mut() {
            biome.step_one_hour(sim_hour);
        }
    }

    fn process_due_des_events(&mut self, up_to_hour: u64) {
        let events = self.des_queue.drain_due(up_to_hour);
        for ev in events {
            self.processed_des_events = self.processed_des_events.saturating_add(1);
            match ev.kind {
                DesEventKind::SeasonalShift { .. } | DesEventKind::Custom { .. } => {}
                DesEventKind::BiomeDisturbance {
                    biome_id,
                    biomass_delta_fp,
                    herbivore_delta_fp,
                    predator_delta_fp,
                } => {
                    if let Some(biome) = self.biomes.get_mut(&biome_id) {
                        biome.apply_disturbance(
                            biomass_delta_fp,
                            herbivore_delta_fp,
                            predator_delta_fp,
                            ev.sim_hour,
                        );
                    }
                }
                DesEventKind::CohortBirthWave { cohort_id, count } => {
                    if let Some(cohort) = self.identity.cohort_mut(cohort_id) {
                        cohort.juveniles = cohort.juveniles.saturating_add(count);
                    }
                }
                DesEventKind::MigrationPulse {
                    from_cohort,
                    to_cohort,
                    count,
                } => {
                    let moved = self
                        .identity
                        .cohort_mut(from_cohort)
                        .map(|c| {
                            let m = c.adults.min(count);
                            c.adults -= m;
                            m
                        })
                        .unwrap_or(0);
                    if moved > 0
                        && let Some(dest) = self.identity.cohort_mut(to_cohort)
                    {
                        dest.adults = dest.adults.saturating_add(moved);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests & Verification Gates (M0 + Identity Budget + M1 Skip Equivalence)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn identity_struct_sizes_and_hard_cap_eviction() {
        assert_eq!(std::mem::size_of::<Tier1SeedIdentity>(), 8);
        assert_eq!(std::mem::size_of::<Tier2PromotedGenome>(), 64);

        let mut reg = IdentityRegistry::new(
            0xfeed_face_1234_5678,
            IdentityFidelity::PromotedLineages { max_dna_records: 2 },
            3,
        );
        reg.register_cohort(Tier0Cohort::new(1, 1, 1, 100, 500, 50));

        let a = reg
            .allocate_tier1(1, ParentLineage::default(), 10)
            .expect("slot 1");
        let b = reg
            .allocate_tier1(1, ParentLineage::default(), 20)
            .expect("slot 2");
        let c = reg
            .allocate_tier1(1, ParentLineage::default(), 30)
            .expect("slot 3");
        assert_eq!(reg.tier1_count(), 3);

        // Hard cap reached with all alive -> must fail rather than silently grow.
        assert_eq!(
            reg.allocate_tier1(1, ParentLineage::default(), 40),
            Err(LivingWorldError::Tier1CapReached { max: 3 })
        );

        // Pin oldest dead record `a`, kill both `a` and `b`: deterministic eviction must skip `a`
        // (pinned) and evict `b` (oldest unpinned dead leaf).
        reg.set_evidence_pin(a.id, true).unwrap();
        reg.mark_dead(a.id).unwrap();
        reg.mark_dead(b.id).unwrap();

        let d = reg
            .allocate_tier1(1, ParentLineage::default(), 50)
            .expect("evicts b deterministically");
        assert_eq!(reg.tier1_count(), 3);
        assert!(reg.get_tier1(a.id).is_some(), "pinned record stays");
        assert!(reg.get_tier1(b.id).is_none(), "unpinned dead leaf evicted");
        assert!(
            reg.get_tombstone(b.id).is_some(),
            "evicted record archived as tombstone"
        );
        assert!(reg.get_tier1(c.id).is_some());
        assert!(reg.get_tier1(d.id).is_some());

        // Tier-2 cap enforcement (`max_dna_records = 2`).
        reg.promote_to_tier2(a.id, Tier2PromotedGenome::homozygous(10), 50)
            .unwrap();
        reg.promote_to_tier2(c.id, Tier2PromotedGenome::homozygous(4), 50)
            .unwrap();
        assert_eq!(
            reg.promote_to_tier2(d.id, Tier2PromotedGenome::homozygous(7), 50),
            Err(LivingWorldError::Tier2CapReached {
                max: 2,
                fidelity: IdentityFidelity::PromotedLineages { max_dna_records: 2 },
            })
        );
    }

    #[test]
    fn explicit_parent_lineage_heredity() {
        let mut reg = IdentityRegistry::new(
            0xabcd_ef01_2345_6789,
            IdentityFidelity::PromotedLineages { max_dna_records: 16 },
            16,
        );
        reg.register_cohort(Tier0Cohort::new(1, 1, 1, 50, 200, 30));

        let pa = reg
            .allocate_tier1(1, ParentLineage::default(), 0)
            .expect("parent A");
        let pb = reg
            .allocate_tier1(1, ParentLineage::default(), 0)
            .expect("parent B");

        // Parent A is homozygous high (14/14 = 0xEE), Parent B is homozygous low (2/2 = 0x22).
        reg.promote_to_tier2(pa.id, Tier2PromotedGenome::homozygous(14), 0)
            .unwrap();
        reg.promote_to_tier2(pb.id, Tier2PromotedGenome::homozygous(2), 0)
            .unwrap();

        let (child, child_genome) = reg
            .spawn_offspring(1, pa.id, pb.id, 240, 0)
            .expect("spawn offspring");
        assert_eq!(
            child.lineage,
            ParentLineage {
                parent_a: Some(pa.id),
                parent_b: Some(pb.id),
            }
        );

        let g = child_genome.expect("child receives inherited Tier-2 genome");
        // With zero mutation, every locus must inherit 14 from Parent A (high nibble) and 2 from
        // Parent B (low nibble) -> exact 0xE2, phenotype 16 (midway between 28 and 4).
        for i in 0..GENOME_LOCI_COUNT {
            assert_eq!(g.locus_byte(i), 0xE2);
            assert_eq!(g.locus_phenotype(i), 16);
        }
        assert_eq!(g.mean_phenotype_milli(), 16_000);
        assert_eq!(g.mutation_mask, 0);

        // Parent living_descendants counter incremented, blocking premature eviction.
        assert_eq!(reg.get_tier1(pa.id).unwrap().living_descendants, 1);
        assert_eq!(reg.get_tier1(pb.id).unwrap().living_descendants, 1);
    }

    #[test]
    fn hydration_promote_mutate_demote_roundtrip() {
        let mut sim = LivingWorldSim::new(
            0x1122_3344_5566_7788,
            IdentityFidelity::PromotedLineages { max_dna_records: 8 },
            32,
        );
        sim.identity_mut()
            .register_cohort(Tier0Cohort::new(7, 1, 1, 10, 100, 5));

        let mut agent = sim.promote_to_ecs(7).expect("promote from cohort 7");
        assert_eq!(
            sim.identity().cohort(7).unwrap().adults,
            99,
            "single source of truth: cohort decremented on promotion"
        );

        // Mutate live ECS state (injuries, scars, episodic memory, aging).
        agent.health_bp = 6_250;
        agent.stamina_bp = 4_100;
        agent.scar_count = 3;
        agent.memory_digest = 0xdead_beef_cafe_0042;
        agent.age_hours += 120;

        sim.step_continuous_hours(12);
        sim.demote_from_ecs(agent.id, agent)
            .expect("demote back to macro");
        assert_eq!(
            sim.identity().cohort(7).unwrap().adults,
            100,
            "living agent folded back into cohort count"
        );

        // Advance time while demoted, then re-hydrate and confirm zero silent reset.
        sim.skip_hours(48);
        let restored = sim
            .rehydrate_from_id(agent.id)
            .expect("rehydrate preserves mutations");
        assert_eq!(restored.health_bp, 6_250);
        assert_eq!(restored.stamina_bp, 4_100);
        assert_eq!(restored.scar_count, 3);
        assert_eq!(restored.memory_digest, 0xdead_beef_cafe_0042);
        assert_eq!(restored.age_hours, agent.age_hours + 48);
        assert!(restored.alive);
    }

    #[test]
    fn four_month_skip_vs_continuous_equivalence_gate() {
        fn make_sim() -> LivingWorldSim {
            let mut sim = LivingWorldSim::new(
                0x2026_0014_0001_0001,
                IdentityFidelity::PromotedLineages { max_dna_records: 32 },
                128,
            );
            sim.register_biome(BiomeEcology::temperate_default(1));
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(1, 1, 1, 200, 1_000, 150));

            // Schedule seasonal & ecological DES events across the 4-month (2,880-hour) horizon.
            sim.schedule_des_event(720, DesEventKind::SeasonalShift { season: 1 });
            sim.schedule_des_event(
                1_200,
                DesEventKind::BiomeDisturbance {
                    biome_id: 1,
                    biomass_delta_fp: -60 * FP_SCALE,
                    herbivore_delta_fp: -4 * FP_SCALE,
                    predator_delta_fp: 0,
                },
            );
            sim.schedule_des_event(1_440, DesEventKind::CohortBirthWave { cohort_id: 1, count: 45 });
            sim.schedule_des_event(2_160, DesEventKind::SeasonalShift { season: 2 });
            sim
        }

        let mut continuous = make_sim();
        let mut skipped = make_sim();

        continuous.step_continuous_hours(HOURS_PER_FOUR_MONTHS);
        skipped.skip_hours(HOURS_PER_FOUR_MONTHS);

        assert_eq!(continuous.clock().macro_hour, HOURS_PER_FOUR_MONTHS);
        assert_eq!(skipped.clock().macro_hour, HOURS_PER_FOUR_MONTHS);
        assert_eq!(continuous.processed_des_events(), 4);
        assert_eq!(skipped.processed_des_events(), 4);

        let bc = continuous.biome(1).unwrap();
        let bs = skipped.biome(1).unwrap();

        // Zero discretization collapse: all trophic levels remain well above protected floors.
        assert!(bc.biomass_fp > bc.biomass_min_fp * 4);
        assert!(bc.herbivores_fp > bc.herbivore_min_fp * 4);
        assert!(bc.predators_fp > bc.predator_min_fp * 2);
        assert!(bs.biomass_fp > bs.biomass_min_fp * 4);
        assert!(bs.herbivores_fp > bs.herbivore_min_fp * 4);
        assert!(bs.predators_fp > bs.predator_min_fp * 2);

        let rel_err = |a: i64, b: i64| -> f64 {
            let diff = (a - b).abs() as f64;
            diff / (a.abs().max(1) as f64)
        };
        let biomass_err = rel_err(bc.biomass_fp, bs.biomass_fp);
        let herbivore_err = rel_err(bc.herbivores_fp, bs.herbivores_fp);
        let predator_err = rel_err(bc.predators_fp, bs.predators_fp);

        println!(
            "[M1 4-month (2880h) Skip Equivalence] biomass_err={:.6}% ({} vs {}), herbivore_err={:.6}% ({} vs {}), predator_err={:.6}% ({} vs {})",
            biomass_err * 100.0,
            bc.biomass_fp,
            bs.biomass_fp,
            herbivore_err * 100.0,
            bc.herbivores_fp,
            bs.herbivores_fp,
            predator_err * 100.0,
            bc.predators_fp,
            bs.predators_fp,
        );

        // Tight conservation tolerance (< 0.5% relative error across all three trophic levels).
        assert!(
            biomass_err < 0.005,
            "biomass relative error {biomass_err} exceeded 0.5%"
        );
        assert!(
            herbivore_err < 0.005,
            "herbivore relative error {herbivore_err} exceeded 0.5%"
        );
        assert!(
            predator_err < 0.005,
            "predator relative error {predator_err} exceeded 0.5%"
        );
    }

    #[test]
    fn bit_exact_fnv1a_determinism_across_fresh_runs() {
        fn run_once() -> u64 {
            let mut sim = LivingWorldSim::new(
                0x501a_1234_9876_fedc,
                IdentityFidelity::PromotedLineages { max_dna_records: 16 },
                64,
            );
            sim.register_biome(BiomeEcology::temperate_default(1));
            sim.register_biome(BiomeEcology::temperate_default(2));
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(1, 1, 1, 50, 300, 40));
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(2, 2, 2, 30, 180, 20));

            sim.schedule_des_event(
                12,
                DesEventKind::MigrationPulse {
                    from_cohort: 1,
                    to_cohort: 2,
                    count: 25,
                },
            );
            sim.schedule_des_event(
                12,
                DesEventKind::CohortBirthWave {
                    cohort_id: 2,
                    count: 10,
                },
            );

            let mut a = sim.promote_to_ecs(1).unwrap();
            a.scar_count = 1;
            sim.step_micro_ticks(MICRO_TICKS_PER_HOUR * 2);
            sim.demote_from_ecs(a.id, a).unwrap();
            sim.skip_hours(240);
            sim.digest()
        }

        let d1 = run_once();
        let d2 = run_once();
        assert_eq!(d1, d2);
        assert_ne!(d1, 0);
    }

    #[test]
    fn des_queue_deterministic_tie_breaking_and_mixed_cadence_clock() {
        let mut clock = TemporalClock::new();
        let s1 = clock.advance_micro_ticks(120);
        assert_eq!(s1.micro_ticks, 120);
        assert_eq!(s1.meso_steps, 1);
        assert_eq!(s1.macro_hours, 0);

        let s2 = clock.advance_meso_seconds(3_599);
        assert_eq!(s2.meso_steps, 3_599);
        assert_eq!(s2.macro_hours, 1);
        assert_eq!(clock.macro_hour, 1);

        let mut q = DesEventQueue::new();
        let seq_a = q.schedule(10, DesEventKind::Custom { tag: 1, payload: 100 });
        let seq_b = q.schedule(10, DesEventKind::Custom { tag: 2, payload: 200 });
        let seq_c = q.schedule(5, DesEventKind::Custom { tag: 3, payload: 300 });
        assert_eq!((seq_a, seq_b, seq_c), (0, 1, 2));

        let drained = q.drain_due(10);
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].sim_hour, 5);
        assert_eq!(drained[1].seq, 0);
        assert_eq!(drained[2].seq, 1);
    }

    #[test]
    fn headless_throughput_benchmark_exceeds_10k_ticks_per_sec() {
        let mut sim = LivingWorldSim::new(
            0xbeac_0000_0001_0001,
            IdentityFidelity::PromotedLineages { max_dna_records: 64 },
            512,
        );
        for b in 0..8u32 {
            sim.register_biome(BiomeEcology::temperate_default(b));
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(b, b, b % 4, 100, 1_000, 120));
        }
        for h in (1..=24u64).step_by(2) {
            sim.schedule_des_event(h, DesEventKind::CohortBirthWave { cohort_id: 0, count: 2 });
        }

        const TICKS: u64 = 50_000;
        let start = Instant::now();
        for _ in 0..TICKS {
            let _ = sim.step_micro_ticks(1);
        }
        let elapsed = start.elapsed();
        let ticks_per_sec = (TICKS as f64) / elapsed.as_secs_f64().max(1e-9);
        println!(
            "[M0 Headless Throughput] {} micro ticks in {:.3} ms => {:.0} ticks/s (digest={:#018x})",
            TICKS,
            elapsed.as_secs_f64() * 1_000.0,
            ticks_per_sec,
            sim.digest(),
        );
        assert!(
            ticks_per_sec >= 10_000.0,
            "headless throughput {ticks_per_sec:.0} ticks/s below 10,000 ticks/s gate"
        );
    }
}
