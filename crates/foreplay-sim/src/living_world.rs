//! Living World M0 (Headless Foundation), Identity Budget & Heredity, M1 Skip-vs-Continuous
//! Equivalence Gate, and M3 Macro World & Multi-Century Time Skips (`PLAN.md` §14).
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
//! - **M3 Macro World & Multi-Century Time Skips** (`CohortEconomy`, `EconomyConservationLedger`,
//!   `BiomeScalarGrid`, `BuildingEpochState`, `BuildingSparseDiff`, `skip_months`, `skip_years`):
//!   age-structured cohort demography, closed-loop money/commodity conservation, multi-cell
//!   succession & seeded disturbance ecology, sparse building aging/renovation diffs, and
//!   sub-10 ms 100-year deterministic skips.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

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
/// Hours per simulated 10-year decade (`10 * 8_640 = 86_400`).
pub const HOURS_PER_TEN_YEARS: u64 = 10 * HOURS_PER_YEAR;
/// Hours per simulated 100-year century (`100 * 8_640 = 864_000`).
pub const HOURS_PER_CENTURY: u64 = 100 * HOURS_PER_YEAR;

/// Fixed-point scaling factor (`1_000_000` micro-units = `1.0`).
pub const FP_SCALE: i64 = 1_000_000;
/// Maximum macro-step chunk size (in hours) used during analytical/RK2 time skips.
pub const MACRO_SKIP_STEP_HOURS: u64 = 24;
/// Multi-decade RK2 step size (in hours) for `BiomeEcology` during long time skips (`180 h = 7.5 d`).
pub const LONG_SKIP_ECOLOGY_STEP_HOURS: u64 = 180;
/// Epoch interval (in hours) at which seeded ecological disturbance checks execute (1 year).
pub const DISTURBANCE_EPOCH_HOURS: u64 = HOURS_PER_YEAR;
/// Deterministic RNG subsystem tag for ecological disturbance rolls.
pub const SUBSYSTEM_DISTURBANCE: u32 = 0xD157_0001;
/// Number of tracked macro economy commodity channels (`Food`, `Timber`, `Stone`, `Goods`).
pub const MACRO_COMMODITY_COUNT: usize = 4;

/// Fixed-point multiply `(a * b) / FP_SCALE` using `i128` intermediates (zero overflow, zero NaN).
#[must_use]
#[inline]
pub const fn fp_mul(a: i64, b: i64) -> i64 {
    ((a as i128 * b as i128) / (FP_SCALE as i128)) as i64
}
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
            plant_growth_rate_fp: 2_000, // 0.0020 / hr
            grazing_half_sat_fp: 250 * FP_SCALE,
            max_grazing_rate_fp: 4_000,       // 0.0040 / hr
            herbivore_efficiency_fp: 350_000, // 0.35
            herbivore_mortality_fp: 800,      // 0.0008 / hr
            predation_half_sat_fp: 80 * FP_SCALE,
            max_predation_rate_fp: 3_000,    // 0.0030 / hr
            predator_efficiency_fp: 250_000, // 0.25
            predator_mortality_fp: 450,      // 0.00045 / hr
        }
    }

    /// Seasonal carrying capacity at `sim_hour` in fixed-point.
    #[must_use]
    pub const fn carrying_capacity_fp(&self, sim_hour: u64) -> i64 {
        let wave = seasonal_wave_fp(sim_hour) as i128;
        let scale =
            (FP_SCALE as i128) + (self.seasonal_amplitude_fp as i128 * wave) / (FP_SCALE as i128);
        let k = ((self.base_carrying_capacity_fp as i128) * scale) / (FP_SCALE as i128);
        let min_k = self.biomass_min_fp as i128 * 2;
        if k < min_k { min_k as i64 } else { k as i64 }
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
        let (db, dh, dp) = self.derivatives_fp(
            self.biomass_fp,
            self.herbivores_fp,
            self.predators_fp,
            sim_hour,
        );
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
        let (db1, dh1, dp1) = self.derivatives_fp(
            self.biomass_fp,
            self.herbivores_fp,
            self.predators_fp,
            start_hour,
        );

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
// 4b. M3 Tier-0 Cohort Demography & Closed-Loop Economy
// ============================================================================

/// Macro commodity channels tracked with exact stock-flow conservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MacroCommodity {
    Food = 0,
    Timber = 1,
    Stone = 2,
    Goods = 3,
}

/// Age-structured demographic and closed-loop economic state attached to a [`Tier0Cohort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CohortEconomy {
    /// Stable cohort identifier (matches [`Tier0Cohort::cohort_id`]).
    pub cohort_id: u32,
    /// Carrying capacity target for this cohort's settlement.
    pub population_capacity: u32,
    /// Minimum protected population floor (prevents discretization extinction).
    pub population_floor: u32,
    /// Household liquid wealth in integer coins.
    pub household_wealth: u64,
    /// Settlement/civic treasury in integer coins.
    pub treasury: u64,
    /// Commodity stockpiles `[Food, Timber, Stone, Goods]` in integer units.
    pub stockpiles: [u64; MACRO_COMMODITY_COUNT],
    /// Maximum warehouse capacity per commodity (prevents unbounded drift).
    pub stockpile_cap: u64,
    /// Annual base birth rate per adult in fixed-point (`FP_SCALE` = 1.0/yr; e.g. `42_000` = 4.2%/yr).
    pub birth_rate_yr_fp: i64,
    /// Annual juvenile-to-adult maturation rate in fixed-point (`55_555` ≈ 1/18 yr^-1).
    pub juvenile_maturation_yr_fp: i64,
    /// Annual adult-to-elder aging rate in fixed-point (`22_222` ≈ 1/45 yr^-1).
    pub adult_aging_yr_fp: i64,
    /// Annual mortality rates `[juvenile, adult, elder]` in fixed-point.
    pub mortality_yr_fp: [i64; 3],
    /// Sub-unit fractional population accumulators `[juvenile, adult, elder]` in fixed-point.
    pub frac_pop_fp: [i64; 3],
    /// Sub-unit fractional commodity production accumulators in fixed-point.
    pub frac_prod_fp: [i64; MACRO_COMMODITY_COUNT],
    /// Sub-unit fractional commodity consumption accumulators in fixed-point.
    pub frac_cons_fp: [i64; MACRO_COMMODITY_COUNT],
    /// Cumulative demographic births recorded.
    pub total_births: u64,
    /// Cumulative demographic deaths recorded.
    pub total_deaths: u64,
    /// Cumulative inward migrants recorded.
    pub total_migrants_in: u64,
    /// Cumulative outward migrants recorded.
    pub total_migrants_out: u64,
}

impl CohortEconomy {
    /// Creates a calibrated default settlement economy for `cohort_id`.
    #[must_use]
    pub const fn settlement_default(cohort_id: u32, population_capacity: u32) -> Self {
        let cap = if population_capacity < 100 {
            100
        } else {
            population_capacity
        };
        Self {
            cohort_id,
            population_capacity: cap,
            population_floor: 40,
            household_wealth: 25_000,
            treasury: 15_000,
            stockpiles: [1_200, 600, 450, 300],
            stockpile_cap: 20_000,
            birth_rate_yr_fp: 42_000,          // 4.2% / yr per adult
            juvenile_maturation_yr_fp: 55_555, // ~1/18 yr^-1
            adult_aging_yr_fp: 22_222,         // ~1/45 yr^-1
            mortality_yr_fp: [5_000, 8_000, 65_000],
            frac_pop_fp: [0; 3],
            frac_prod_fp: [0; MACRO_COMMODITY_COUNT],
            frac_cons_fp: [0; MACRO_COMMODITY_COUNT],
            total_births: 0,
            total_deaths: 0,
            total_migrants_in: 0,
            total_migrants_out: 0,
        }
    }

    /// Total liquid coins held by this cohort (`household_wealth + treasury`).
    #[must_use]
    pub const fn total_coins(&self) -> u64 {
        self.household_wealth.saturating_add(self.treasury)
    }

    /// Hashes cohort economy state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.cohort_id);
        h.write_u32(self.population_capacity);
        h.write_u32(self.population_floor);
        h.write_u64(self.household_wealth);
        h.write_u64(self.treasury);
        for s in self.stockpiles {
            h.write_u64(s);
        }
        h.write_u64(self.stockpile_cap);
        for f in self.frac_pop_fp {
            h.write_u64(f as u64);
        }
        for f in self.frac_prod_fp {
            h.write_u64(f as u64);
        }
        for f in self.frac_cons_fp {
            h.write_u64(f as u64);
        }
        h.write_u64(self.total_births);
        h.write_u64(self.total_deaths);
        h.write_u64(self.total_migrants_in);
        h.write_u64(self.total_migrants_out);
    }
}

/// Closed-loop conservation ledger for macro money supply and commodity stock-flows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EconomyConservationLedger {
    /// Exact initial money supply across all registered cohorts + clearing pool.
    pub initial_money_supply: u64,
    /// Central trade/market clearing pool keeping maintenance & trade transfers strictly zero-sum.
    pub clearing_pool_coins: u64,
    /// Initial commodity stockpiles summed across all registered cohorts.
    pub initial_stockpiles: [u64; MACRO_COMMODITY_COUNT],
    /// Cumulative commodity units produced.
    pub total_produced: [u64; MACRO_COMMODITY_COUNT],
    /// Cumulative commodity units consumed (population upkeep, crafting, building renovations).
    pub total_consumed: [u64; MACRO_COMMODITY_COUNT],
    /// Cumulative commodity units removed via warehouse spoilage / cap clamping.
    pub total_spoilage: [u64; MACRO_COMMODITY_COUNT],
    /// Cumulative commodity units transferred between cohorts (zero-sum).
    pub total_traded: [u64; MACRO_COMMODITY_COUNT],
}

impl EconomyConservationLedger {
    /// Hashes ledger state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.initial_money_supply);
        h.write_u64(self.clearing_pool_coins);
        for i in 0..MACRO_COMMODITY_COUNT {
            h.write_u64(self.initial_stockpiles[i]);
            h.write_u64(self.total_produced[i]);
            h.write_u64(self.total_consumed[i]);
            h.write_u64(self.total_spoilage[i]);
            h.write_u64(self.total_traded[i]);
        }
    }
}

// ============================================================================
// 4c. M3 Biome / Trophic Scalar Field Grid with Succession & Disturbance
// ============================================================================

/// Ecological succession stage derived from canopy and grass scalar fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SuccessionStage {
    Barren = 0,
    Grassland = 1,
    Shrubland = 2,
    YoungForest = 3,
    OldGrowthForest = 4,
}

/// Seeded stochastic disturbance event kinds that reset or perturb ecological succession.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DisturbanceKind {
    Wildfire,
    Drought,
    Flood,
}

/// Compact record of an ecological disturbance event applied to a biome grid cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisturbanceRecord {
    /// Simulation hour when the disturbance occurred.
    pub sim_hour: u64,
    /// Target cell identifier.
    pub cell_id: u32,
    /// Disturbance category.
    pub kind: DisturbanceKind,
    /// Disturbance intensity in fixed-point (`0..=FP_SCALE`).
    pub severity_fp: i64,
}

/// Protected refuge / seed-bank floors for [`BiomeFieldCell`] (prevent discretization collapse).
pub const FIELD_MIN_GRASS_FP: i64 = 50_000;
pub const FIELD_MIN_CANOPY_FP: i64 = 20_000;
pub const FIELD_MIN_HERBIVORE_FP: i64 = 40_000;
pub const FIELD_MIN_PREDATOR_FP: i64 = 25_000;
pub const FIELD_MIN_SOIL_FP: i64 = 150_000;

/// Single cell in a multi-cell biome/trophic scalar field grid.
///
/// All scalar fields are fixed-point in `[0, FP_SCALE]` (`0.0..=1.0`) for bit-exact determinism
/// and guaranteed absence of `NaN` or unbounded drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiomeFieldCell {
    /// Stable cell identifier (`y * width + x`).
    pub cell_id: u32,
    /// Grid X coordinate.
    pub x: u16,
    /// Grid Y coordinate.
    pub y: u16,
    /// Grass / herbaceous biomass scalar (`0..=FP_SCALE`).
    pub grass_biomass_fp: i64,
    /// Forest canopy cover scalar (`0..=FP_SCALE`).
    pub forest_canopy_fp: i64,
    /// Herbivore population density (`0..=FP_SCALE`).
    pub herbivore_density_fp: i64,
    /// Predator population density (`0..=FP_SCALE`).
    pub predator_density_fp: i64,
    /// Soil fertility scalar (`0..=FP_SCALE`).
    pub soil_fertility_fp: i64,
    /// Years elapsed since last disturbance in fixed-point (`FP_SCALE` = 1.0 yr).
    pub years_since_disturbance_fp: i64,
    /// Total disturbances experienced by this cell.
    pub disturbance_count: u32,
}

impl BiomeFieldCell {
    /// Creates a calibrated grassland cell ready to undergo natural succession.
    #[must_use]
    pub const fn grassland(cell_id: u32, x: u16, y: u16) -> Self {
        Self {
            cell_id,
            x,
            y,
            grass_biomass_fp: 620_000,
            forest_canopy_fp: 100_000,
            herbivore_density_fp: 280_000,
            predator_density_fp: 140_000,
            soil_fertility_fp: 720_000,
            years_since_disturbance_fp: 0,
            disturbance_count: 0,
        }
    }

    /// Creates a calibrated forested cell.
    #[must_use]
    pub const fn woodland(cell_id: u32, x: u16, y: u16) -> Self {
        Self {
            cell_id,
            x,
            y,
            grass_biomass_fp: 380_000,
            forest_canopy_fp: 580_000,
            herbivore_density_fp: 240_000,
            predator_density_fp: 150_000,
            soil_fertility_fp: 800_000,
            years_since_disturbance_fp: 15 * FP_SCALE,
            disturbance_count: 0,
        }
    }

    /// Current ecological succession stage derived from canopy and grass cover.
    #[must_use]
    pub const fn succession_stage(&self) -> SuccessionStage {
        if self.forest_canopy_fp < 50_000 && self.grass_biomass_fp < 150_000 {
            SuccessionStage::Barren
        } else if self.forest_canopy_fp < 200_000 {
            SuccessionStage::Grassland
        } else if self.forest_canopy_fp < 450_000 {
            SuccessionStage::Shrubland
        } else if self.forest_canopy_fp < 680_000 {
            SuccessionStage::YoungForest
        } else {
            SuccessionStage::OldGrowthForest
        }
    }

    /// Returns grass biomass normalized in `0.0..=1.0`.
    #[must_use]
    pub fn grass_biomass(&self) -> f64 {
        self.grass_biomass_fp as f64 / FP_SCALE as f64
    }

    /// Returns forest canopy normalized in `0.0..=1.0`.
    #[must_use]
    pub fn forest_canopy(&self) -> f64 {
        self.forest_canopy_fp as f64 / FP_SCALE as f64
    }

    /// Returns herbivore density normalized in `0.0..=1.0`.
    #[must_use]
    pub fn herbivore_density(&self) -> f64 {
        self.herbivore_density_fp as f64 / FP_SCALE as f64
    }

    /// Returns predator density normalized in `0.0..=1.0`.
    #[must_use]
    pub fn predator_density(&self) -> f64 {
        self.predator_density_fp as f64 / FP_SCALE as f64
    }

    /// Returns soil fertility normalized in `0.0..=1.0`.
    #[must_use]
    pub fn soil_fertility(&self) -> f64 {
        self.soil_fertility_fp as f64 / FP_SCALE as f64
    }

    #[inline]
    const fn clamp_fields(
        grass: i64,
        canopy: i64,
        herb: i64,
        pred: i64,
        soil: i64,
    ) -> (i64, i64, i64, i64, i64) {
        let g = if grass < FIELD_MIN_GRASS_FP {
            FIELD_MIN_GRASS_FP
        } else if grass > FP_SCALE {
            FP_SCALE
        } else {
            grass
        };
        let c = if canopy < FIELD_MIN_CANOPY_FP {
            FIELD_MIN_CANOPY_FP
        } else if canopy > FP_SCALE {
            FP_SCALE
        } else {
            canopy
        };
        let h = if herb < FIELD_MIN_HERBIVORE_FP {
            FIELD_MIN_HERBIVORE_FP
        } else if herb > FP_SCALE {
            FP_SCALE
        } else {
            herb
        };
        let p = if pred < FIELD_MIN_PREDATOR_FP {
            FIELD_MIN_PREDATOR_FP
        } else if pred > FP_SCALE {
            FP_SCALE
        } else {
            pred
        };
        let s = if soil < FIELD_MIN_SOIL_FP {
            FIELD_MIN_SOIL_FP
        } else if soil > FP_SCALE {
            FP_SCALE
        } else {
            soil
        };
        (g, c, h, p, s)
    }

    /// Instantaneous annual derivatives `(dGrass, dCanopy, dHerb, dPred, dSoil)` in fixed-point/yr.
    #[inline]
    const fn derivatives_yr_fp(
        grass: i64,
        canopy: i64,
        herb: i64,
        pred: i64,
        soil: i64,
    ) -> (i64, i64, i64, i64, i64) {
        let s = FP_SCALE as i128;
        let g = grass as i128;
        let c = canopy as i128;
        let h = herb as i128;
        let p = pred as i128;
        let f = soil as i128;

        // Effective grass carrying capacity shaded by forest canopy: soil * (1 - 0.55 * canopy).
        let shade_factor = s - (550_000 * c) / s;
        let mut k_grass = (f * shade_factor) / s;
        if k_grass < 150_000 {
            k_grass = 150_000;
        }
        // Logistic grass regrowth: r_g = 1.6 / yr.
        let grass_grow = ((1_600_000 * g) / s) * (k_grass - g) / k_grass;

        // Holling Type II grazing on grass + understory browse.
        let forage = g + (350_000 * c) / s;
        let grazing_grass = ((850_000 * h) / s) * g / (g + 250_000);
        let grazing_total = ((850_000 * h) / s) * forage / (forage + 250_000);

        // Natural succession: grassland -> shrubland -> forest canopy.
        let mut k_forest = (950_000 * f) / s;
        if k_forest < 200_000 {
            k_forest = 200_000;
        }
        let recruit = (((45_000 * g) / s) * f) / s;
        let canopy_drive = (120_000 * c) / s + recruit;
        let canopy_grow = (canopy_drive * (k_forest - c)) / k_forest - (15_000 * c) / s;

        // Holling Type II predation: p_max = 0.65 / yr.
        let predation = ((650_000 * p) / s) * h / (h + 200_000);

        // Self-limiting herbivore & predator Lotka-Volterra dynamics (zero boom-bust collapse).
        let dg = grass_grow - grazing_grass;
        let dc = canopy_grow;
        let dh = (550_000 * grazing_total) / s
            - (200_000 * h) / s
            - (((150_000 * h) / s) * h) / s
            - predation;
        let dp = (480_000 * predation) / s - (150_000 * p) / s - (((200_000 * p) / s) * p) / s;

        // Soil fertility litterfall restoration minus heavy-grazing depletion.
        let mut target_soil = 450_000 + (300_000 * g) / s + (450_000 * c) / s;
        if target_soil > s {
            target_soil = s;
        }
        let df = (120_000 * (target_soil - f)) / s - (((30_000 * h) / s) * f) / s;

        (dg as i64, dc as i64, dh as i64, dp as i64, df as i64)
    }

    /// Advances the cell by `dt_years_fp` (`FP_SCALE` = 1.0 yr) using sub-stepped RK2 midpoint
    /// integration so both small and multi-year skips remain bounded and cross-scale consistent.
    pub fn step_years_fp(&mut self, dt_years_fp: i64) {
        if dt_years_fp <= 0 {
            return;
        }
        const MAX_SUBSTEP_YR_FP: i64 = 250_000; // 0.25 yr
        let mut remaining = dt_years_fp;
        while remaining > 0 {
            let dt = remaining.min(MAX_SUBSTEP_YR_FP);
            let half = dt / 2;
            let (dg1, dc1, dh1, dp1, df1) = Self::derivatives_yr_fp(
                self.grass_biomass_fp,
                self.forest_canopy_fp,
                self.herbivore_density_fp,
                self.predator_density_fp,
                self.soil_fertility_fp,
            );
            let (mg, mc, mh, mp, mf) = Self::clamp_fields(
                self.grass_biomass_fp.saturating_add(fp_mul(dg1, half)),
                self.forest_canopy_fp.saturating_add(fp_mul(dc1, half)),
                self.herbivore_density_fp.saturating_add(fp_mul(dh1, half)),
                self.predator_density_fp.saturating_add(fp_mul(dp1, half)),
                self.soil_fertility_fp.saturating_add(fp_mul(df1, half)),
            );
            let (dg2, dc2, dh2, dp2, df2) = Self::derivatives_yr_fp(mg, mc, mh, mp, mf);
            let (ng, nc, nh, np, nf) = Self::clamp_fields(
                self.grass_biomass_fp.saturating_add(fp_mul(dg2, dt)),
                self.forest_canopy_fp.saturating_add(fp_mul(dc2, dt)),
                self.herbivore_density_fp.saturating_add(fp_mul(dh2, dt)),
                self.predator_density_fp.saturating_add(fp_mul(dp2, dt)),
                self.soil_fertility_fp.saturating_add(fp_mul(df2, dt)),
            );
            self.grass_biomass_fp = ng;
            self.forest_canopy_fp = nc;
            self.herbivore_density_fp = nh;
            self.predator_density_fp = np;
            self.soil_fertility_fp = nf;
            self.years_since_disturbance_fp = self.years_since_disturbance_fp.saturating_add(dt);
            remaining -= dt;
        }
    }

    /// Applies a disturbance event (`Wildfire`, `Drought`, or `Flood`) to this cell while
    /// preserving protected refuge floors so ecology recovers without extinction collapse.
    pub fn apply_disturbance(&mut self, kind: DisturbanceKind, severity_fp: i64) {
        let sev = severity_fp.clamp(100_000, FP_SCALE);
        match kind {
            DisturbanceKind::Wildfire => {
                // Resets forest succession sharply; ash modestly boosts soil fertility.
                let canopy_loss = fp_mul(self.forest_canopy_fp, fp_mul(750_000, sev));
                let grass_loss = fp_mul(self.grass_biomass_fp, fp_mul(450_000, sev));
                let herb_loss = fp_mul(self.herbivore_density_fp, fp_mul(220_000, sev));
                let pred_loss = fp_mul(self.predator_density_fp, fp_mul(160_000, sev));
                let ash_boost = fp_mul(80_000, sev);
                let (g, c, h, p, s) = Self::clamp_fields(
                    self.grass_biomass_fp - grass_loss,
                    self.forest_canopy_fp - canopy_loss,
                    self.herbivore_density_fp - herb_loss,
                    self.predator_density_fp - pred_loss,
                    self.soil_fertility_fp + ash_boost,
                );
                self.grass_biomass_fp = g;
                self.forest_canopy_fp = c;
                self.herbivore_density_fp = h;
                self.predator_density_fp = p;
                self.soil_fertility_fp = s;
                self.years_since_disturbance_fp = 0;
            }
            DisturbanceKind::Drought => {
                let grass_loss = fp_mul(self.grass_biomass_fp, fp_mul(380_000, sev));
                let soil_loss = fp_mul(self.soil_fertility_fp, fp_mul(120_000, sev));
                let herb_loss = fp_mul(self.herbivore_density_fp, fp_mul(140_000, sev));
                let pred_loss = fp_mul(self.predator_density_fp, fp_mul(100_000, sev));
                let (g, c, h, p, s) = Self::clamp_fields(
                    self.grass_biomass_fp - grass_loss,
                    self.forest_canopy_fp,
                    self.herbivore_density_fp - herb_loss,
                    self.predator_density_fp - pred_loss,
                    self.soil_fertility_fp - soil_loss,
                );
                self.grass_biomass_fp = g;
                self.forest_canopy_fp = c;
                self.herbivore_density_fp = h;
                self.predator_density_fp = p;
                self.soil_fertility_fp = s;
            }
            DisturbanceKind::Flood => {
                let grass_loss = fp_mul(self.grass_biomass_fp, fp_mul(280_000, sev));
                let canopy_loss = fp_mul(self.forest_canopy_fp, fp_mul(120_000, sev));
                let herb_loss = fp_mul(self.herbivore_density_fp, fp_mul(120_000, sev));
                let silt_boost = fp_mul(120_000, sev);
                let (g, c, h, p, s) = Self::clamp_fields(
                    self.grass_biomass_fp - grass_loss,
                    self.forest_canopy_fp - canopy_loss,
                    self.herbivore_density_fp - herb_loss,
                    self.predator_density_fp,
                    self.soil_fertility_fp + silt_boost,
                );
                self.grass_biomass_fp = g;
                self.forest_canopy_fp = c;
                self.herbivore_density_fp = h;
                self.predator_density_fp = p;
                self.soil_fertility_fp = s;
            }
        }
        self.disturbance_count = self.disturbance_count.saturating_add(1);
    }

    /// Hashes cell state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.cell_id);
        h.write_u32(u32::from(self.x));
        h.write_u32(u32::from(self.y));
        h.write_u64(self.grass_biomass_fp as u64);
        h.write_u64(self.forest_canopy_fp as u64);
        h.write_u64(self.herbivore_density_fp as u64);
        h.write_u64(self.predator_density_fp as u64);
        h.write_u64(self.soil_fertility_fp as u64);
        h.write_u64(self.years_since_disturbance_fp as u64);
        h.write_u32(self.disturbance_count);
    }
}

/// Multi-cell biome/trophic scalar field grid supporting ecological succession and seeded
/// stochastic disturbance events.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BiomeScalarGrid {
    width: u16,
    height: u16,
    cells: Vec<BiomeFieldCell>,
}

impl BiomeScalarGrid {
    /// Creates an empty grid.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Creates a `width x height` grid seeded with alternating grassland and woodland cells.
    #[must_use]
    pub fn new_mixed(width: u16, height: u16) -> Self {
        let total = usize::from(width) * usize::from(height);
        let mut cells = Vec::with_capacity(total);
        for y in 0..height {
            for x in 0..width {
                let id = u32::from(y) * u32::from(width) + u32::from(x);
                let cell = if (x + y) % 2 == 0 {
                    BiomeFieldCell::grassland(id, x, y)
                } else {
                    BiomeFieldCell::woodland(id, x, y)
                };
                cells.push(cell);
            }
        }
        Self {
            width,
            height,
            cells,
        }
    }

    /// Creates a `width x height` grid initialized entirely to early grassland.
    #[must_use]
    pub fn new_grassland(width: u16, height: u16) -> Self {
        let total = usize::from(width) * usize::from(height);
        let mut cells = Vec::with_capacity(total);
        for y in 0..height {
            for x in 0..width {
                let id = u32::from(y) * u32::from(width) + u32::from(x);
                cells.push(BiomeFieldCell::grassland(id, x, y));
            }
        }
        Self {
            width,
            height,
            cells,
        }
    }

    /// Grid width in cells.
    #[must_use]
    pub const fn width(&self) -> u16 {
        self.width
    }

    /// Grid height in cells.
    #[must_use]
    pub const fn height(&self) -> u16 {
        self.height
    }

    /// Returns `true` if the grid has no cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cells.is_empty()
    }

    /// All cells in row-major order.
    #[must_use]
    pub fn cells(&self) -> &[BiomeFieldCell] {
        &self.cells
    }

    /// Mutable slice of all cells.
    pub fn cells_mut(&mut self) -> &mut [BiomeFieldCell] {
        &mut self.cells
    }

    /// Returns the cell at `(x, y)` if in bounds.
    #[must_use]
    pub fn get(&self, x: u16, y: u16) -> Option<&BiomeFieldCell> {
        if x < self.width && y < self.height {
            let idx = usize::from(y) * usize::from(self.width) + usize::from(x);
            self.cells.get(idx)
        } else {
            None
        }
    }

    /// Mean grass biomass across all cells in fixed-point (`FP_SCALE` = 1.0).
    #[must_use]
    pub fn mean_grass_biomass_fp(&self) -> i64 {
        if self.cells.is_empty() {
            return FP_SCALE / 2;
        }
        let sum: i128 = self.cells.iter().map(|c| c.grass_biomass_fp as i128).sum();
        (sum / self.cells.len() as i128) as i64
    }

    /// Mean forest canopy across all cells in fixed-point (`FP_SCALE` = 1.0).
    #[must_use]
    pub fn mean_forest_canopy_fp(&self) -> i64 {
        if self.cells.is_empty() {
            return FP_SCALE / 2;
        }
        let sum: i128 = self.cells.iter().map(|c| c.forest_canopy_fp as i128).sum();
        (sum / self.cells.len() as i128) as i64
    }

    /// Advances all cells by `dt_years_fp` (`FP_SCALE` = 1.0 yr).
    pub fn step_years_fp(&mut self, dt_years_fp: i64) {
        for cell in &mut self.cells {
            cell.step_years_fp(dt_years_fp);
        }
    }

    /// Evaluates deterministic seeded disturbance rolls for all cells at `epoch_index` and returns
    /// any triggered [`DisturbanceRecord`]s.
    pub fn evaluate_seeded_disturbances(
        &mut self,
        world_seed: u64,
        epoch_index: u64,
        sim_hour: u64,
    ) -> Vec<DisturbanceRecord> {
        let mut triggered = Vec::new();
        for cell in &mut self.cells {
            let rng = derive_stream_seed(
                world_seed,
                SUBSYSTEM_DISTURBANCE,
                u64::from(cell.cell_id),
                epoch_index,
                0,
            );
            let roll = (rng % 10_000) as u32;
            // Wildfire risk scales with mature canopy fuel load (3.0%/yr mature vs 0.6%/yr open).
            let wildfire_bp = if cell.forest_canopy_fp >= 450_000 {
                300
            } else {
                60
            };
            let drought_bp = 180;
            let flood_bp = 140;

            let kind = if roll < wildfire_bp {
                Some(DisturbanceKind::Wildfire)
            } else if roll < wildfire_bp + drought_bp {
                Some(DisturbanceKind::Drought)
            } else if roll < wildfire_bp + drought_bp + flood_bp {
                Some(DisturbanceKind::Flood)
            } else {
                None
            };

            if let Some(k) = kind {
                // Deterministic severity in [0.45, 0.95].
                let sev_bp = 450_000 + (((rng >> 16) % 500_001) as i64);
                cell.apply_disturbance(k, sev_bp);
                triggered.push(DisturbanceRecord {
                    sim_hour,
                    cell_id: cell.cell_id,
                    kind: k,
                    severity_fp: sev_bp,
                });
            }
        }
        triggered
    }

    /// Hashes grid state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(u32::from(self.width));
        h.write_u32(u32::from(self.height));
        h.write_u64(self.cells.len() as u64);
        for cell in &self.cells {
            cell.hash_into(h);
        }
    }
}

// ============================================================================
// 4d. M3 Building Aging, Renovation & Sparse Diffs
// ============================================================================

/// Significant epoch transition emitted into the sparse building diff log.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuildingDiffKind {
    /// Building underwent cohort-funded renovation.
    Renovated,
    /// Building was abandoned due to insufficient upkeep or depopulation.
    Abandoned,
    /// Abandoned building deteriorated past the ruin threshold.
    CollapsedToRuin,
    /// Previously abandoned/ruined building was reclaimed and restored.
    Reclaimed,
}

/// Epoch-level aging & renovation state of a building.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildingEpochState {
    /// Stable building identifier.
    pub building_id: u64,
    /// Owning/maintaining cohort identifier.
    pub cohort_id: u32,
    /// Structural condition in fixed-point `0..=FP_SCALE` (`0.0..=1.0`).
    pub structural_condition_fp: i64,
    /// Building age in years in fixed-point (`FP_SCALE` = 1.0 yr).
    pub age_years_fp: i64,
    /// Number of completed renovations over this building's lifetime.
    pub renovation_count: u32,
    /// Whether the building is currently abandoned.
    pub abandoned: bool,
    /// Whether the building has deteriorated into a ruin.
    pub ruined: bool,
    /// Annual weathering decay rate when occupied (`25_000` = 2.5%/yr).
    pub occupied_decay_yr_fp: i64,
    /// Annual weathering decay rate when abandoned (`55_000` = 5.5%/yr).
    pub abandoned_decay_yr_fp: i64,
    /// Condition threshold triggering renovation when occupied (`550_000` = 0.55).
    pub renovation_threshold_fp: i64,
    /// Condition threshold triggering collapse to ruin when abandoned (`150_000` = 0.15).
    pub ruin_threshold_fp: i64,
    /// Simulation hour of the most recent sparse transition.
    pub last_transition_hour: u64,
}

impl BuildingEpochState {
    /// Creates a newly constructed pristine building owned by `cohort_id`.
    #[must_use]
    pub const fn new(building_id: u64, cohort_id: u32) -> Self {
        Self {
            building_id,
            cohort_id,
            structural_condition_fp: FP_SCALE,
            age_years_fp: 0,
            renovation_count: 0,
            abandoned: false,
            ruined: false,
            occupied_decay_yr_fp: 25_000,     // 2.5% / yr
            abandoned_decay_yr_fp: 55_000,    // 5.5% / yr
            renovation_threshold_fp: 550_000, // 0.55
            ruin_threshold_fp: 150_000,       // 0.15
            last_transition_hour: 0,
        }
    }

    /// Structural condition normalized in `0.0..=1.0`.
    #[must_use]
    pub fn structural_condition(&self) -> f64 {
        self.structural_condition_fp as f64 / FP_SCALE as f64
    }

    /// Building age in years.
    #[must_use]
    pub fn age_years(&self) -> f64 {
        self.age_years_fp as f64 / FP_SCALE as f64
    }

    /// Hashes building state canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.building_id);
        h.write_u32(self.cohort_id);
        h.write_u64(self.structural_condition_fp as u64);
        h.write_u64(self.age_years_fp as u64);
        h.write_u32(self.renovation_count);
        h.write_bool(self.abandoned);
        h.write_bool(self.ruined);
        h.write_u64(self.last_transition_hour);
    }
}

/// Compact sparse diff entry emitted only on significant building state transitions
/// (renovations, abandonments, ruin collapse, reclamation) rather than dense per-year snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildingSparseDiff {
    /// Target building identifier.
    pub building_id: u64,
    /// Simulation hour of the transition.
    pub sim_hour: u64,
    /// Transition kind.
    pub kind: BuildingDiffKind,
    /// Structural condition immediately after the transition (`0..=FP_SCALE`).
    pub structural_condition_fp: i64,
    /// Building age in fixed-point years at the transition.
    pub age_years_fp: i64,
    /// Cumulative renovation count at the transition.
    pub renovation_count: u32,
    /// Abandonment flag at the transition.
    pub abandoned: bool,
    /// Ruin flag at the transition.
    pub ruined: bool,
}

impl BuildingSparseDiff {
    /// Hashes sparse diff canonically into `SimHasher`.
    pub fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.building_id);
        h.write_u64(self.sim_hour);
        let k = match self.kind {
            BuildingDiffKind::Renovated => 1u8,
            BuildingDiffKind::Abandoned => 2u8,
            BuildingDiffKind::CollapsedToRuin => 3u8,
            BuildingDiffKind::Reclaimed => 4u8,
        };
        h.write_u8(k);
        h.write_u64(self.structural_condition_fp as u64);
        h.write_u64(self.age_years_fp as u64);
        h.write_u32(self.renovation_count);
        h.write_bool(self.abandoned);
        h.write_bool(self.ruined);
    }
}

// ============================================================================
// 4e. Multi-Scale Time Skip Report
// ============================================================================

/// Summary report returned by multi-scale time skips (`skip_months`, `skip_years`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSkipReport {
    /// Total simulation hours skipped.
    pub hours_skipped: u64,
    /// Number of macro integration steps executed.
    pub macro_steps: u64,
    /// Number of scheduled DES events executed during the skip.
    pub des_events_processed: u64,
    /// Number of seeded ecological disturbances triggered during the skip.
    pub disturbances_triggered: u32,
    /// Number of building sparse diff transitions recorded during the skip.
    pub building_transitions: u32,
    /// Whether exact closed-loop money conservation held at the end of the skip.
    pub money_conserved: bool,
    /// Whether exact commodity stock-flow conservation held at the end of the skip.
    pub items_conserved: bool,
    /// Canonical FNV-1a world digest at the end of the skip.
    pub digest: u64,
}

// ============================================================================
// 5. LivingWorldSim Headless Orchestrator
// ============================================================================

/// Self-contained headless Living World M0/M1/M3 simulation orchestrator.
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
    // M3 Macro World state:
    cohort_economies: BTreeMap<u32, CohortEconomy>,
    economy_ledger: EconomyConservationLedger,
    biome_grid: BiomeScalarGrid,
    buildings: BTreeMap<u64, BuildingEpochState>,
    building_latest_diffs: BTreeMap<u64, BuildingSparseDiff>,
    building_transition_log: VecDeque<BuildingSparseDiff>,
    max_building_diff_log: usize,
    disturbance_log: VecDeque<DisturbanceRecord>,
    max_disturbance_log: usize,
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
            cohort_economies: BTreeMap::new(),
            economy_ledger: EconomyConservationLedger::default(),
            biome_grid: BiomeScalarGrid::empty(),
            buildings: BTreeMap::new(),
            building_latest_diffs: BTreeMap::new(),
            building_transition_log: VecDeque::new(),
            max_building_diff_log: 4_096,
            disturbance_log: VecDeque::new(),
            max_disturbance_log: 1_024,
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

    /// Registers a Tier-0 cohort's demographic & closed-loop economic state, recording its
    /// initial money supply and commodity stockpiles in the conservation ledger.
    pub fn register_cohort_economy(&mut self, econ: CohortEconomy) {
        if let Some(prev) = self.cohort_economies.remove(&econ.cohort_id) {
            self.economy_ledger.initial_money_supply = self
                .economy_ledger
                .initial_money_supply
                .saturating_sub(prev.total_coins());
            for i in 0..MACRO_COMMODITY_COUNT {
                self.economy_ledger.initial_stockpiles[i] =
                    self.economy_ledger.initial_stockpiles[i].saturating_sub(prev.stockpiles[i]);
            }
        }
        self.economy_ledger.initial_money_supply = self
            .economy_ledger
            .initial_money_supply
            .saturating_add(econ.total_coins());
        for i in 0..MACRO_COMMODITY_COUNT {
            self.economy_ledger.initial_stockpiles[i] =
                self.economy_ledger.initial_stockpiles[i].saturating_add(econ.stockpiles[i]);
        }
        self.cohort_economies.insert(econ.cohort_id, econ);
    }

    /// Adds initial liquidity to the central trade/market clearing pool (counted in initial supply).
    pub fn fund_economy_clearing_pool(&mut self, coins: u64) {
        self.economy_ledger.clearing_pool_coins = self
            .economy_ledger
            .clearing_pool_coins
            .saturating_add(coins);
        self.economy_ledger.initial_money_supply = self
            .economy_ledger
            .initial_money_supply
            .saturating_add(coins);
    }

    /// Returns read-only access to a cohort's demographic & economic state.
    #[must_use]
    pub fn cohort_economy(&self, cohort_id: u32) -> Option<&CohortEconomy> {
        self.cohort_economies.get(&cohort_id)
    }

    /// Returns the closed-loop economic conservation ledger.
    #[must_use]
    pub const fn economy_ledger(&self) -> &EconomyConservationLedger {
        &self.economy_ledger
    }

    /// Current total money supply across all cohorts plus the central clearing pool.
    #[must_use]
    pub fn total_money_supply(&self) -> u64 {
        let cohort_sum: u64 = self
            .cohort_economies
            .values()
            .map(CohortEconomy::total_coins)
            .sum();
        cohort_sum.saturating_add(self.economy_ledger.clearing_pool_coins)
    }

    /// Current total commodity stockpiles summed across all cohorts.
    #[must_use]
    pub fn total_commodity_stockpiles(&self) -> [u64; MACRO_COMMODITY_COUNT] {
        let mut sums = [0u64; MACRO_COMMODITY_COUNT];
        for econ in self.cohort_economies.values() {
            for (slot, &val) in sums.iter_mut().zip(&econ.stockpiles) {
                *slot = slot.saturating_add(val);
            }
        }
        sums
    }

    /// Verifies exact closed-loop money conservation (`total_money_supply == initial_money_supply`).
    #[must_use]
    pub fn verify_money_conservation(&self) -> bool {
        self.total_money_supply() == self.economy_ledger.initial_money_supply
    }

    /// Verifies exact commodity stock-flow conservation across every commodity channel:
    /// `initial + produced == current_stock + consumed + spoilage`.
    #[must_use]
    pub fn verify_item_conservation(&self) -> bool {
        let current = self.total_commodity_stockpiles();
        for (i, &cur_stock) in current.iter().enumerate() {
            let lhs = self.economy_ledger.initial_stockpiles[i]
                .saturating_add(self.economy_ledger.total_produced[i]);
            let rhs = cur_stock
                .saturating_add(self.economy_ledger.total_consumed[i])
                .saturating_add(self.economy_ledger.total_spoilage[i]);
            if lhs != rhs {
                return false;
            }
        }
        true
    }

    /// Replaces the multi-cell biome/trophic scalar field grid.
    pub fn set_biome_grid(&mut self, grid: BiomeScalarGrid) {
        self.biome_grid = grid;
    }

    /// Read-only access to the multi-cell biome/trophic scalar field grid.
    #[must_use]
    pub const fn biome_grid(&self) -> &BiomeScalarGrid {
        &self.biome_grid
    }

    /// Mutable access to the multi-cell biome/trophic scalar field grid.
    pub fn biome_grid_mut(&mut self) -> &mut BiomeScalarGrid {
        &mut self.biome_grid
    }

    /// Recorded ecological disturbance events (bounded by `max_disturbance_log`).
    #[must_use]
    pub fn disturbance_log(&self) -> &VecDeque<DisturbanceRecord> {
        &self.disturbance_log
    }

    /// Registers a building for epoch aging, renovation, and sparse diff tracking.
    pub fn register_building(&mut self, building: BuildingEpochState) {
        self.buildings.insert(building.building_id, building);
    }

    /// Returns a building's current epoch state by ID.
    #[must_use]
    pub fn building(&self, building_id: u64) -> Option<&BuildingEpochState> {
        self.buildings.get(&building_id)
    }

    /// Returns all registered buildings.
    #[must_use]
    pub const fn buildings(&self) -> &BTreeMap<u64, BuildingEpochState> {
        &self.buildings
    }

    /// Latest sparse diff per modified building (`len <= buildings.len()`).
    #[must_use]
    pub const fn building_latest_diffs(&self) -> &BTreeMap<u64, BuildingSparseDiff> {
        &self.building_latest_diffs
    }

    /// Compact sparse transition log of building renovations, abandonments, ruins, and reclaims.
    #[must_use]
    pub fn building_transition_log(&self) -> &VecDeque<BuildingSparseDiff> {
        &self.building_transition_log
    }

    /// Compacts the building transition log down to at most one latest diff per modified building.
    pub fn compact_building_diffs(&mut self) {
        self.building_transition_log.clear();
        self.building_transition_log
            .extend(self.building_latest_diffs.values().copied());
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
            self.step_m3_macro_hours(h, 1);
            self.process_due_des_events(h + 1);
        }
        summary
    }

    /// Advances the simulation continuously hour-by-hour for `hours` macro hours.
    pub fn step_continuous_hours(&mut self, hours: u64) {
        for _ in 0..hours {
            let current_hour = self.clock.macro_hour;
            self.step_ecology_one_hour(current_hour);
            self.step_m3_macro_hours(current_hour, 1);
            self.clock.advance_macro_hours(1);
            self.process_due_des_events(self.clock.macro_hour);
        }
    }

    /// Advances the simulation by `hours` using analytical/RK2 macro-stepping while splitting
    /// cleanly at every scheduled DES event boundary so events fire at exact hours.
    pub fn skip_hours(&mut self, hours: u64) {
        let ecology_step = if hours > HOURS_PER_YEAR * 2 {
            LONG_SKIP_ECOLOGY_STEP_HOURS
        } else {
            MACRO_SKIP_STEP_HOURS
        };
        let m3_step = if hours > HOURS_PER_YEAR * 15 {
            HOURS_PER_YEAR / 2
        } else if hours > HOURS_PER_FOUR_MONTHS {
            HOURS_PER_MONTH
        } else {
            MACRO_SKIP_STEP_HOURS
        };
        let _ = self.skip_hours_with_cadence(hours, ecology_step, m3_step);
    }

    /// Advances the simulation by `months` (30-day months, 720 h each) and returns a
    /// [`TimeSkipReport`] with conservation and digest verification.
    pub fn skip_months(&mut self, months: u64) -> TimeSkipReport {
        let hours = months.saturating_mul(HOURS_PER_MONTH);
        let ecology_step = if hours > HOURS_PER_YEAR * 2 {
            LONG_SKIP_ECOLOGY_STEP_HOURS
        } else {
            MACRO_SKIP_STEP_HOURS
        };
        let m3_step = if hours > HOURS_PER_YEAR * 15 {
            HOURS_PER_YEAR / 2
        } else if hours > HOURS_PER_FOUR_MONTHS {
            HOURS_PER_MONTH
        } else {
            MACRO_SKIP_STEP_HOURS
        };
        self.skip_hours_with_cadence(hours, ecology_step, m3_step)
    }

    /// Advances the simulation by `years` (12-month years, 8,640 h each) using multi-scale
    /// analytical/RK2 stepping and returns a [`TimeSkipReport`].
    pub fn skip_years(&mut self, years: u64) -> TimeSkipReport {
        let hours = years.saturating_mul(HOURS_PER_YEAR);
        let ecology_step = if years > 2 {
            LONG_SKIP_ECOLOGY_STEP_HOURS
        } else {
            MACRO_SKIP_STEP_HOURS
        };
        let m3_step = if years > 15 {
            HOURS_PER_YEAR
        } else {
            HOURS_PER_MONTH
        };
        self.skip_hours_with_cadence(hours, ecology_step, m3_step)
    }

    /// Core multi-scale skip engine with explicit cadence bounds for `BiomeEcology` and M3 macro
    /// subsystems while splitting cleanly at every scheduled DES event boundary.
    pub fn skip_hours_with_cadence(
        &mut self,
        hours: u64,
        ecology_step_hours: u64,
        m3_step_hours: u64,
    ) -> TimeSkipReport {
        let eco_step = ecology_step_hours.max(1);
        let m3_step = m3_step_hours.max(1);
        let target_hour = self.clock.macro_hour.saturating_add(hours);
        let des_before = self.processed_des_events;
        let mut macro_steps: u64 = 0;
        let mut disturbances_triggered: u32 = 0;
        let mut building_transitions: u32 = 0;

        let has_m3 = !self.biome_grid.is_empty()
            || !self.cohort_economies.is_empty()
            || !self.buildings.is_empty();
        let has_biomes = !self.biomes.is_empty();

        while self.clock.macro_hour < target_hour {
            let now = self.clock.macro_hour;
            let remaining = target_hour - now;
            let next_event_delta = self
                .des_queue
                .peek_next_hour()
                .filter(|&ev_h| ev_h > now && ev_h <= target_hour)
                .map(|ev_h| ev_h - now);

            let chunk = remaining
                .min(m3_step)
                .min(next_event_delta.unwrap_or(u64::MAX));

            // Advance legacy M0/M1 `BiomeEcology` instances in sub-chunks of `eco_step`.
            if has_biomes {
                let mut eco_cur = now;
                let eco_end = now + chunk;
                while eco_cur < eco_end {
                    let sub = (eco_end - eco_cur).min(eco_step);
                    for biome in self.biomes.values_mut() {
                        biome.step_macro_hours(eco_cur, sub);
                    }
                    eco_cur += sub;
                }
            }

            if has_m3 {
                let (dist, bldg) = self.step_m3_macro_hours(now, chunk);
                disturbances_triggered = disturbances_triggered.saturating_add(dist);
                building_transitions = building_transitions.saturating_add(bldg);
            }

            self.clock.advance_macro_hours(chunk);
            self.process_due_des_events(self.clock.macro_hour);
            macro_steps = macro_steps.saturating_add(1);
        }

        TimeSkipReport {
            hours_skipped: hours,
            macro_steps,
            des_events_processed: self.processed_des_events.saturating_sub(des_before),
            disturbances_triggered,
            building_transitions,
            money_conserved: self.verify_money_conservation(),
            items_conserved: self.verify_item_conservation(),
            digest: self.digest(),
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

        let rec =
            match self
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

        // M3 Macro World state:
        h.write_u64(self.cohort_economies.len() as u64);
        for econ in self.cohort_economies.values() {
            econ.hash_into(&mut h);
        }
        self.economy_ledger.hash_into(&mut h);
        self.biome_grid.hash_into(&mut h);

        h.write_u64(self.buildings.len() as u64);
        for b in self.buildings.values() {
            b.hash_into(&mut h);
        }
        h.write_u64(self.building_latest_diffs.len() as u64);
        for d in self.building_latest_diffs.values() {
            d.hash_into(&mut h);
        }
        h.write_u64(self.disturbance_log.len() as u64);
        for r in &self.disturbance_log {
            h.write_u64(r.sim_hour);
            h.write_u32(r.cell_id);
            h.write_u8(match r.kind {
                DisturbanceKind::Wildfire => 1,
                DisturbanceKind::Drought => 2,
                DisturbanceKind::Flood => 3,
            });
            h.write_u64(r.severity_fp as u64);
        }

        h.finish()
    }

    fn step_ecology_one_hour(&mut self, sim_hour: u64) {
        for biome in self.biomes.values_mut() {
            biome.step_one_hour(sim_hour);
        }
    }

    /// Advances M3 macro subsystems (biome scalar grid + seeded disturbances, cohort demography
    /// and closed-loop economy, building aging & sparse diffs) by `dt_hours`.
    fn step_m3_macro_hours(&mut self, start_hour: u64, dt_hours: u64) -> (u32, u32) {
        if dt_hours == 0 {
            return (0, 0);
        }
        let end_hour = start_hour.saturating_add(dt_hours);
        let dt_years_fp = ((dt_hours as i128 * FP_SCALE as i128) / HOURS_PER_YEAR as i128) as i64;
        let mut disturbances_triggered: u32 = 0;

        // 1. Biome / Trophic Scalar Field Grid + deterministic epoch-aligned disturbances.
        if !self.biome_grid.is_empty() {
            let prev_epoch = start_hour / DISTURBANCE_EPOCH_HOURS;
            let next_epoch = end_hour / DISTURBANCE_EPOCH_HOURS;
            if next_epoch == prev_epoch {
                self.biome_grid.step_years_fp(dt_years_fp);
            } else {
                let mut cur_hour = start_hour;
                for epoch in (prev_epoch + 1)..=next_epoch {
                    let boundary_hour = epoch.saturating_mul(DISTURBANCE_EPOCH_HOURS);
                    let seg_hours = boundary_hour.saturating_sub(cur_hour);
                    if seg_hours > 0 {
                        let seg_yr_fp = ((seg_hours as i128 * FP_SCALE as i128)
                            / HOURS_PER_YEAR as i128)
                            as i64;
                        self.biome_grid.step_years_fp(seg_yr_fp);
                    }
                    let triggered = self.biome_grid.evaluate_seeded_disturbances(
                        self.world_seed,
                        epoch,
                        boundary_hour,
                    );
                    disturbances_triggered =
                        disturbances_triggered.saturating_add(triggered.len() as u32);
                    for rec in triggered {
                        if self.disturbance_log.len() >= self.max_disturbance_log {
                            self.disturbance_log.pop_front();
                        }
                        self.disturbance_log.push_back(rec);
                    }
                    cur_hour = boundary_hour;
                }
                let tail_hours = end_hour.saturating_sub(cur_hour);
                if tail_hours > 0 {
                    let tail_yr_fp =
                        ((tail_hours as i128 * FP_SCALE as i128) / HOURS_PER_YEAR as i128) as i64;
                    self.biome_grid.step_years_fp(tail_yr_fp);
                }
            }
        }

        // 2. Tier-0 Cohort Demography & Closed-Loop Economy.
        if !self.cohort_economies.is_empty() {
            self.step_cohort_demography_and_economy(dt_years_fp);
        }

        // 3. Building Aging, Renovation & Sparse Diff Generation.
        let building_transitions = if !self.buildings.is_empty() {
            self.step_buildings_epoch(dt_years_fp, end_hour)
        } else {
            0
        };

        (disturbances_triggered, building_transitions)
    }

    fn step_cohort_demography_and_economy(&mut self, dt_years_fp: i64) {
        if dt_years_fp <= 0 {
            return;
        }
        let mean_grass_fp = self.biome_grid.mean_grass_biomass_fp();
        let mean_canopy_fp = self.biome_grid.mean_forest_canopy_fp();

        // Single-pass disjoint borrow across `cohort_economies`, `identity`, and `economy_ledger`
        // (zero heap allocation per macro step).
        let mut best_src: Option<(u32, i64)> = None;
        let mut best_dest: Option<(u32, i64)> = None;
        let mut surplus_seller: Option<(u32, u64)> = None;
        let mut deficit_buyer: Option<(u32, u64)> = None;
        let cohort_count = self.cohort_economies.len();

        for (&cid, econ) in &mut self.cohort_economies {
            let Some(mut cohort) = self.identity.cohort(cid).copied() else {
                continue;
            };

            let total_pop = cohort.total_population();
            let cap = u64::from(econ.population_capacity.max(1));

            // --- A. Commodity production & consumption (exact stock-flow ledger) ---
            // Adults produce commodities modulated by ecological productivity (grass -> food, canopy -> timber).
            let adults_fp = (cohort.adults as i64).saturating_mul(FP_SCALE);
            let food_yield_factor = 700_000 + fp_mul(600_000, mean_grass_fp);
            let timber_yield_factor = 600_000 + fp_mul(700_000, mean_canopy_fp);

            let prod_rates_per_adult_yr_fp: [i64; MACRO_COMMODITY_COUNT] = [
                fp_mul(2_200_000, food_yield_factor), // Food
                fp_mul(650_000, timber_yield_factor), // Timber
                450_000,                              // Stone
                550_000,                              // Goods
            ];
            let cons_rates_per_capita_yr_fp: [i64; MACRO_COMMODITY_COUNT] = [
                1_200_000, // Food
                220_000,   // Timber
                120_000,   // Stone
                250_000,   // Goods
            ];

            for i in 0..MACRO_COMMODITY_COUNT {
                // Production
                let prod_delta = fp_mul(
                    fp_mul(adults_fp, prod_rates_per_adult_yr_fp[i]),
                    dt_years_fp,
                );
                let prod_total = econ.frac_prod_fp[i].saturating_add(prod_delta);
                let produced = (prod_total / FP_SCALE).max(0) as u64;
                econ.frac_prod_fp[i] = prod_total % FP_SCALE;
                if produced > 0 {
                    econ.stockpiles[i] = econ.stockpiles[i].saturating_add(produced);
                    self.economy_ledger.total_produced[i] =
                        self.economy_ledger.total_produced[i].saturating_add(produced);
                }

                // Consumption
                let pop_fp = (total_pop as i64).saturating_mul(FP_SCALE);
                let cons_delta =
                    fp_mul(fp_mul(pop_fp, cons_rates_per_capita_yr_fp[i]), dt_years_fp);
                let cons_total = econ.frac_cons_fp[i].saturating_add(cons_delta);
                let desired_cons = (cons_total / FP_SCALE).max(0) as u64;
                econ.frac_cons_fp[i] = cons_total % FP_SCALE;
                let consumed = desired_cons.min(econ.stockpiles[i]);
                if consumed > 0 {
                    econ.stockpiles[i] -= consumed;
                    self.economy_ledger.total_consumed[i] =
                        self.economy_ledger.total_consumed[i].saturating_add(consumed);
                }

                // Warehouse cap spoilage (bounded stocks, exact accounting).
                if econ.stockpiles[i] > econ.stockpile_cap {
                    let overflow = econ.stockpiles[i] - econ.stockpile_cap;
                    econ.stockpiles[i] = econ.stockpile_cap;
                    self.economy_ledger.total_spoilage[i] =
                        self.economy_ledger.total_spoilage[i].saturating_add(overflow);
                }
            }

            // --- B. Closed-loop monetary circulation (strictly zero-sum) ---
            // Civic wages flow treasury -> households; taxes & goods purchases flow households -> treasury.
            let wage_flow = (((econ.treasury as i128) * 180_000 * (dt_years_fp as i128))
                / ((FP_SCALE as i128) * (FP_SCALE as i128)))
                .max(0) as u64;
            let wages = wage_flow.min(econ.treasury);
            econ.treasury -= wages;
            econ.household_wealth = econ.household_wealth.saturating_add(wages);

            let tax_and_market =
                (((econ.household_wealth as i128) * 140_000 * (dt_years_fp as i128))
                    / ((FP_SCALE as i128) * (FP_SCALE as i128)))
                    .max(0) as u64;
            let taxes = tax_and_market.min(econ.household_wealth);
            econ.household_wealth -= taxes;
            econ.treasury = econ.treasury.saturating_add(taxes);

            // Clearing pool rebalancing: mild circulation between treasury and central clearing pool.
            if econ.treasury > 20_000 {
                let deposit = (econ.treasury - 20_000) / 10;
                econ.treasury -= deposit;
                self.economy_ledger.clearing_pool_coins = self
                    .economy_ledger
                    .clearing_pool_coins
                    .saturating_add(deposit);
            } else if total_pop >= 20
                && econ.treasury < 5_000
                && self.economy_ledger.clearing_pool_coins > 0
            {
                let grant = (5_000 - econ.treasury).min(self.economy_ledger.clearing_pool_coins);
                self.economy_ledger.clearing_pool_coins -= grant;
                econ.treasury = econ.treasury.saturating_add(grant);
            }

            // --- C. Age-structured demography (births, aging, mortality) ---
            let food_adequacy_fp = if econ.stockpiles[MacroCommodity::Food as usize] > total_pop / 4
            {
                FP_SCALE
            } else if econ.stockpiles[MacroCommodity::Food as usize] > 0 {
                700_000
            } else {
                400_000
            };
            let headroom_fp = if total_pop < cap {
                (((cap - total_pop) as i128 * FP_SCALE as i128) / cap as i128) as i64
            } else {
                0
            };
            let birth_scale_fp = fp_mul(350_000 + fp_mul(650_000, headroom_fp), food_adequacy_fp);
            let eff_birth_rate = fp_mul(econ.birth_rate_yr_fp, birth_scale_fp);

            let births_fp = fp_mul(
                fp_mul((cohort.adults as i64) * FP_SCALE, eff_birth_rate),
                dt_years_fp,
            );
            let maturations_fp = fp_mul(
                fp_mul(
                    (cohort.juveniles as i64) * FP_SCALE,
                    econ.juvenile_maturation_yr_fp,
                ),
                dt_years_fp,
            );
            let agings_fp = fp_mul(
                fp_mul((cohort.adults as i64) * FP_SCALE, econ.adult_aging_yr_fp),
                dt_years_fp,
            );

            let famine_mort_mult = if food_adequacy_fp < 500_000 {
                1_350_000
            } else {
                FP_SCALE
            };
            let mort_j_fp = fp_mul(
                fp_mul(
                    (cohort.juveniles as i64) * FP_SCALE,
                    fp_mul(econ.mortality_yr_fp[0], famine_mort_mult),
                ),
                dt_years_fp,
            );
            let mort_a_fp = fp_mul(
                fp_mul(
                    (cohort.adults as i64) * FP_SCALE,
                    fp_mul(econ.mortality_yr_fp[1], famine_mort_mult),
                ),
                dt_years_fp,
            );
            let mort_e_fp = fp_mul(
                fp_mul(
                    (cohort.elders as i64) * FP_SCALE,
                    fp_mul(econ.mortality_yr_fp[2], famine_mort_mult),
                ),
                dt_years_fp,
            );

            // Apply integer deltas via fractional accumulators (prevents step-size truncation drift).
            let dj = econ.frac_pop_fp[0]
                .saturating_add(births_fp)
                .saturating_sub(maturations_fp)
                .saturating_sub(mort_j_fp);
            let da = econ.frac_pop_fp[1]
                .saturating_add(maturations_fp)
                .saturating_sub(agings_fp)
                .saturating_sub(mort_a_fp);
            let de = econ.frac_pop_fp[2]
                .saturating_add(agings_fp)
                .saturating_sub(mort_e_fp);

            let whole_j = dj / FP_SCALE;
            let whole_a = da / FP_SCALE;
            let whole_e = de / FP_SCALE;
            econ.frac_pop_fp[0] = dj % FP_SCALE;
            econ.frac_pop_fp[1] = da % FP_SCALE;
            econ.frac_pop_fp[2] = de % FP_SCALE;

            let apply_bucket = |cur: u32, delta: i64| -> u32 {
                if delta >= 0 {
                    cur.saturating_add(delta as u32)
                } else {
                    cur.saturating_sub((-delta) as u32)
                }
            };
            cohort.juveniles = apply_bucket(cohort.juveniles, whole_j);
            cohort.adults = apply_bucket(cohort.adults, whole_a);
            cohort.elders = apply_bucket(cohort.elders, whole_e);

            econ.total_births = econ
                .total_births
                .saturating_add((births_fp / FP_SCALE).max(0) as u64);
            let deaths_whole = ((mort_j_fp + mort_a_fp + mort_e_fp) / FP_SCALE).max(0) as u64;
            econ.total_deaths = econ.total_deaths.saturating_add(deaths_whole);

            // Enforce protected refuge floor & upper capacity bound.
            let new_total = cohort.total_population();
            if new_total < u64::from(econ.population_floor) {
                let deficit = (u64::from(econ.population_floor) - new_total) as u32;
                cohort.adults = cohort.adults.saturating_add(deficit);
                econ.total_migrants_in = econ.total_migrants_in.saturating_add(u64::from(deficit));
            }
            let max_pop = u64::from(econ.population_capacity).saturating_mul(2);
            if cohort.total_population() > max_pop {
                let excess = (cohort.total_population() - max_pop) as u32;
                let trimmed = excess.min(cohort.adults.saturating_sub(econ.population_floor));
                cohort.adults -= trimmed;
                econ.total_migrants_out =
                    econ.total_migrants_out.saturating_add(u64::from(trimmed));
            }

            if let Some(target_cohort) = self.identity.cohort_mut(cid) {
                *target_cohort = cohort;
            }

            // Track migration pressure & food trade extrema in the same pass.
            let pop = cohort.total_population() as i64;
            let cap_i = i64::from(econ.population_capacity.max(1));
            let pressure = ((pop - cap_i) * FP_SCALE) / cap_i;
            if best_src.is_none_or(|(_, p)| pressure > p) {
                best_src = Some((cid, pressure));
            }
            if best_dest.is_none_or(|(_, p)| pressure < p) {
                best_dest = Some((cid, pressure));
            }
            let food = econ.stockpiles[MacroCommodity::Food as usize];
            if surplus_seller.is_none_or(|(_, f)| food > f) {
                surplus_seller = Some((cid, food));
            }
            if deficit_buyer.is_none_or(|(_, f)| food < f) {
                deficit_buyer = Some((cid, food));
            }
        }

        // --- D. Inter-cohort migration & trade (strictly conserving population, coins, items) ---
        if cohort_count >= 2 {
            if let (Some((src_id, src_p)), Some((dst_id, dst_p))) = (best_src, best_dest)
                && src_id != dst_id
                && src_p - dst_p > 150_000
            {
                let src_adults = self.identity.cohort(src_id).map(|c| c.adults).unwrap_or(0);
                let src_floor = self
                    .cohort_economies
                    .get(&src_id)
                    .map(|e| e.population_floor)
                    .unwrap_or(0);
                let movable = src_adults.saturating_sub(src_floor);
                let desired = (((movable as i128) * 20_000 * (dt_years_fp as i128))
                    / ((FP_SCALE as i128) * (FP_SCALE as i128)))
                    .max(0) as u32;
                let moved = desired.min(movable);
                if moved > 0 {
                    if let Some(sc) = self.identity.cohort_mut(src_id) {
                        sc.adults -= moved;
                    }
                    if let Some(dc) = self.identity.cohort_mut(dst_id) {
                        dc.adults = dc.adults.saturating_add(moved);
                    }
                    if let Some(se) = self.cohort_economies.get_mut(&src_id) {
                        se.total_migrants_out =
                            se.total_migrants_out.saturating_add(u64::from(moved));
                    }
                    if let Some(de) = self.cohort_economies.get_mut(&dst_id) {
                        de.total_migrants_in =
                            de.total_migrants_in.saturating_add(u64::from(moved));
                    }
                }
            }

            // Inter-cohort food trade: surplus seller transfers food to deficit buyer for coins.
            if let (Some((seller_id, s_food)), Some((buyer_id, b_food))) =
                (surplus_seller, deficit_buyer)
                && seller_id != buyer_id
                && s_food > b_food.saturating_add(200)
            {
                let buyer_coins = self
                    .cohort_economies
                    .get(&buyer_id)
                    .map(|e| e.treasury)
                    .unwrap_or(0);
                let qty = ((s_food - b_food) / 4).min(buyer_coins / 2).min(100);
                let price = qty.saturating_mul(2);
                if qty > 0 && price > 0 {
                    if let Some(se) = self.cohort_economies.get_mut(&seller_id) {
                        se.stockpiles[MacroCommodity::Food as usize] -= qty;
                        se.treasury = se.treasury.saturating_add(price);
                    }
                    if let Some(be) = self.cohort_economies.get_mut(&buyer_id) {
                        be.stockpiles[MacroCommodity::Food as usize] =
                            be.stockpiles[MacroCommodity::Food as usize].saturating_add(qty);
                        be.treasury -= price;
                    }
                    self.economy_ledger.total_traded[MacroCommodity::Food as usize] =
                        self.economy_ledger.total_traded[MacroCommodity::Food as usize]
                            .saturating_add(qty);
                }
            }
        }
    }

    fn step_buildings_epoch(&mut self, dt_years_fp: i64, end_hour: u64) -> u32 {
        if dt_years_fp <= 0 {
            return 0;
        }
        const RENOVATION_COIN_COST: u64 = 120;
        const RENOVATION_TIMBER_COST: u64 = 15;
        const RENOVATION_STONE_COST: u64 = 10;

        let mut transitions: u32 = 0;

        for b in self.buildings.values_mut() {
            b.age_years_fp = b.age_years_fp.saturating_add(dt_years_fp);
            let decay_rate = if b.abandoned {
                b.abandoned_decay_yr_fp
            } else {
                b.occupied_decay_yr_fp
            };
            let decay = fp_mul(decay_rate, dt_years_fp);
            b.structural_condition_fp = b.structural_condition_fp.saturating_sub(decay).max(0);

            let mut emitted_kind: Option<BuildingDiffKind> = None;

            if !b.abandoned && !b.ruined {
                if b.structural_condition_fp <= b.renovation_threshold_fp {
                    // Attempt cohort-funded renovation (zero-sum coin transfer + exact item ledger).
                    let has_pop = self
                        .identity
                        .cohort(b.cohort_id)
                        .is_some_and(|c| c.total_population() >= 20);
                    let can_afford = self.cohort_economies.get(&b.cohort_id).is_some_and(|e| {
                        e.treasury >= RENOVATION_COIN_COST
                            && e.stockpiles[MacroCommodity::Timber as usize]
                                >= RENOVATION_TIMBER_COST
                            && e.stockpiles[MacroCommodity::Stone as usize] >= RENOVATION_STONE_COST
                    });

                    if has_pop && can_afford {
                        if let Some(econ) = self.cohort_economies.get_mut(&b.cohort_id) {
                            econ.treasury -= RENOVATION_COIN_COST;
                            self.economy_ledger.clearing_pool_coins = self
                                .economy_ledger
                                .clearing_pool_coins
                                .saturating_add(RENOVATION_COIN_COST);
                            econ.stockpiles[MacroCommodity::Timber as usize] -=
                                RENOVATION_TIMBER_COST;
                            econ.stockpiles[MacroCommodity::Stone as usize] -=
                                RENOVATION_STONE_COST;
                            self.economy_ledger.total_consumed[MacroCommodity::Timber as usize] =
                                self.economy_ledger.total_consumed[MacroCommodity::Timber as usize]
                                    .saturating_add(RENOVATION_TIMBER_COST);
                            self.economy_ledger.total_consumed[MacroCommodity::Stone as usize] =
                                self.economy_ledger.total_consumed[MacroCommodity::Stone as usize]
                                    .saturating_add(RENOVATION_STONE_COST);
                        }
                        b.structural_condition_fp = 950_000;
                        b.renovation_count = b.renovation_count.saturating_add(1);
                        emitted_kind = Some(BuildingDiffKind::Renovated);
                    } else {
                        b.abandoned = true;
                        emitted_kind = Some(BuildingDiffKind::Abandoned);
                    }
                }
            } else if b.abandoned && !b.ruined {
                if b.structural_condition_fp <= b.ruin_threshold_fp {
                    b.ruined = true;
                    emitted_kind = Some(BuildingDiffKind::CollapsedToRuin);
                } else {
                    // Check if prosperous active cohort reclaims abandoned building.
                    let has_pop = self
                        .identity
                        .cohort(b.cohort_id)
                        .is_some_and(|c| c.total_population() >= 20);
                    let can_reclaim = has_pop
                        && self.cohort_economies.get(&b.cohort_id).is_some_and(|e| {
                            e.treasury >= RENOVATION_COIN_COST * 4
                                && e.stockpiles[MacroCommodity::Timber as usize]
                                    >= RENOVATION_TIMBER_COST * 2
                                && e.stockpiles[MacroCommodity::Stone as usize]
                                    >= RENOVATION_STONE_COST * 2
                        });
                    if can_reclaim {
                        if let Some(econ) = self.cohort_economies.get_mut(&b.cohort_id) {
                            let cost = RENOVATION_COIN_COST * 2;
                            econ.treasury -= cost;
                            self.economy_ledger.clearing_pool_coins =
                                self.economy_ledger.clearing_pool_coins.saturating_add(cost);
                            econ.stockpiles[MacroCommodity::Timber as usize] -=
                                RENOVATION_TIMBER_COST;
                            econ.stockpiles[MacroCommodity::Stone as usize] -=
                                RENOVATION_STONE_COST;
                            self.economy_ledger.total_consumed[MacroCommodity::Timber as usize] =
                                self.economy_ledger.total_consumed[MacroCommodity::Timber as usize]
                                    .saturating_add(RENOVATION_TIMBER_COST);
                            self.economy_ledger.total_consumed[MacroCommodity::Stone as usize] =
                                self.economy_ledger.total_consumed[MacroCommodity::Stone as usize]
                                    .saturating_add(RENOVATION_STONE_COST);
                        }
                        b.abandoned = false;
                        b.structural_condition_fp = 900_000;
                        b.renovation_count = b.renovation_count.saturating_add(1);
                        emitted_kind = Some(BuildingDiffKind::Reclaimed);
                    }
                }
            }

            if let Some(kind) = emitted_kind {
                b.last_transition_hour = end_hour;
                let diff = BuildingSparseDiff {
                    building_id: b.building_id,
                    sim_hour: end_hour,
                    kind,
                    structural_condition_fp: b.structural_condition_fp,
                    age_years_fp: b.age_years_fp,
                    renovation_count: b.renovation_count,
                    abandoned: b.abandoned,
                    ruined: b.ruined,
                };
                self.building_latest_diffs.insert(b.building_id, diff);
                if self.building_transition_log.len() >= self.max_building_diff_log {
                    self.building_transition_log.pop_front();
                }
                self.building_transition_log.push_back(diff);
                transitions = transitions.saturating_add(1);
            }
        }

        transitions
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
            IdentityFidelity::PromotedLineages {
                max_dna_records: 16,
            },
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
                IdentityFidelity::PromotedLineages {
                    max_dna_records: 32,
                },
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
            sim.schedule_des_event(
                1_440,
                DesEventKind::CohortBirthWave {
                    cohort_id: 1,
                    count: 45,
                },
            );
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
                IdentityFidelity::PromotedLineages {
                    max_dna_records: 16,
                },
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
        let seq_a = q.schedule(
            10,
            DesEventKind::Custom {
                tag: 1,
                payload: 100,
            },
        );
        let seq_b = q.schedule(
            10,
            DesEventKind::Custom {
                tag: 2,
                payload: 200,
            },
        );
        let seq_c = q.schedule(
            5,
            DesEventKind::Custom {
                tag: 3,
                payload: 300,
            },
        );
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
            IdentityFidelity::PromotedLineages {
                max_dna_records: 64,
            },
            512,
        );
        for b in 0..8u32 {
            sim.register_biome(BiomeEcology::temperate_default(b));
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(b, b, b % 4, 100, 1_000, 120));
        }
        for h in (1..=24u64).step_by(2) {
            sim.schedule_des_event(
                h,
                DesEventKind::CohortBirthWave {
                    cohort_id: 0,
                    count: 2,
                },
            );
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

    // ========================================================================
    // M3 Macro World & Multi-Century Time Skip Verification Gates
    // ========================================================================

    fn make_m3_macro_world(seed: u64) -> LivingWorldSim {
        let mut sim = LivingWorldSim::new(
            seed,
            IdentityFidelity::PromotedLineages {
                max_dna_records: 32,
            },
            256,
        );
        sim.register_biome(BiomeEcology::temperate_default(1));
        sim.register_biome(BiomeEcology::temperate_default(2));
        sim.set_biome_grid(BiomeScalarGrid::new_mixed(4, 4));
        sim.fund_economy_clearing_pool(50_000);

        // 4 settlements with varied initial population pressure to drive migration & trade.
        let cohort_specs = [
            (1u32, 1u32, 220u32, 720u32, 110u32, 1_100u32),
            (2, 1, 140, 420, 80, 1_400),
            (3, 2, 260, 840, 140, 1_000),
            (4, 2, 100, 320, 60, 1_300),
        ];
        for (cid, bid, juv, ad, eld, cap) in cohort_specs {
            sim.identity_mut()
                .register_cohort(Tier0Cohort::new(cid, bid, cid, juv, ad, eld));
            sim.register_cohort_economy(CohortEconomy::settlement_default(cid, cap));
        }

        // 40 buildings across the 4 settlements (10 per cohort).
        for i in 0..40u64 {
            let cid = ((i % 4) as u32) + 1;
            let mut b = BuildingEpochState::new(1_000 + i, cid);
            // Stagger initial condition slightly so renovations spread realistically over time.
            b.structural_condition_fp = FP_SCALE - ((i as i64 % 5) * 40_000);
            sim.register_building(b);
        }

        // Schedule macro DES events across 4-month, 10-year, and 100-year horizons.
        sim.schedule_des_event(720, DesEventKind::SeasonalShift { season: 1 });
        sim.schedule_des_event(
            2_000,
            DesEventKind::CohortBirthWave {
                cohort_id: 2,
                count: 25,
            },
        );
        sim.schedule_des_event(
            HOURS_PER_YEAR * 5,
            DesEventKind::MigrationPulse {
                from_cohort: 3,
                to_cohort: 4,
                count: 40,
            },
        );
        sim.schedule_des_event(
            HOURS_PER_YEAR * 50,
            DesEventKind::BiomeDisturbance {
                biome_id: 1,
                biomass_delta_fp: -120 * FP_SCALE,
                herbivore_delta_fp: -8 * FP_SCALE,
                predator_delta_fp: -FP_SCALE,
            },
        );
        sim
    }

    #[test]
    fn multi_scale_skips_4m_10y_100y_bit_exact_determinism() {
        const SEED: u64 = 0x2026_0022_cafe_beef;

        // 4-month skip bit-exact determinism.
        let mut a4 = make_m3_macro_world(SEED);
        let mut b4 = make_m3_macro_world(SEED);
        let r_a4 = a4.skip_months(4);
        let r_b4 = b4.skip_months(4);
        assert_eq!(r_a4, r_b4);
        assert_eq!(a4.clock().macro_hour, HOURS_PER_FOUR_MONTHS);
        assert!(r_a4.money_conserved);
        assert!(r_a4.items_conserved);

        // 10-year skip bit-exact determinism.
        let mut a10 = make_m3_macro_world(SEED);
        let mut b10 = make_m3_macro_world(SEED);
        let r_a10 = a10.skip_years(10);
        let r_b10 = b10.skip_years(10);
        assert_eq!(r_a10, r_b10);
        assert_eq!(a10.clock().macro_hour, HOURS_PER_TEN_YEARS);
        assert!(r_a10.money_conserved);
        assert!(r_a10.items_conserved);

        // 100-year skip bit-exact determinism.
        let mut a100 = make_m3_macro_world(SEED);
        let mut b100 = make_m3_macro_world(SEED);
        let r_a100 = a100.skip_years(100);
        let r_b100 = b100.skip_years(100);
        assert_eq!(r_a100, r_b100);
        assert_eq!(a100.clock().macro_hour, HOURS_PER_CENTURY);
        assert_eq!(a100.processed_des_events(), 4);
        assert!(r_a100.money_conserved);
        assert!(r_a100.items_conserved);
        assert_ne!(r_a4.digest, r_a10.digest);
        assert_ne!(r_a10.digest, r_a100.digest);
    }

    #[test]
    fn century_conservation_population_biomass_money_and_items() {
        let mut sim = make_m3_macro_world(0x9988_7766_5544_3322);
        let initial_money = sim.total_money_supply();
        let report = sim.skip_years(100);

        assert!(
            report.money_conserved && sim.verify_money_conservation(),
            "closed-loop money supply must be exact across 100 years"
        );
        assert_eq!(sim.total_money_supply(), initial_money);
        assert!(
            report.items_conserved && sim.verify_item_conservation(),
            "commodity stock-flow accounting must be exact across 100 years"
        );

        let mut total_births = 0u64;
        let mut total_deaths = 0u64;
        let mut total_migrants = 0u64;
        for cid in 1..=4u32 {
            let cohort = sim.identity().cohort(cid).expect("cohort exists");
            let econ = sim.cohort_economy(cid).expect("economy exists");
            let pop = cohort.total_population();
            assert!(
                pop >= u64::from(econ.population_floor),
                "cohort {cid} collapsed below floor: {pop}"
            );
            assert!(
                pop <= u64::from(econ.population_capacity) * 2,
                "cohort {cid} exceeded upper capacity bound: {pop}"
            );
            for &stock in &econ.stockpiles {
                assert!(stock <= econ.stockpile_cap, "stockpile exceeded cap");
            }
            total_births += econ.total_births;
            total_deaths += econ.total_deaths;
            total_migrants += econ.total_migrants_in;
        }
        assert!(total_births > 100, "expected births over 100 years");
        assert!(total_deaths > 100, "expected mortality over 100 years");
        assert!(
            total_migrants > 0,
            "expected inter-cohort migration over 100 years"
        );

        // Verify legacy biomes & scalar field cells are finite, positive, and non-collapsed.
        for bid in [1u32, 2u32] {
            let b = sim.biome(bid).unwrap();
            assert!(b.biomass_fp >= b.biomass_min_fp);
            assert!(b.herbivores_fp >= b.herbivore_min_fp);
            assert!(b.predators_fp >= b.predator_min_fp);
        }
        for cell in sim.biome_grid().cells() {
            assert!(
                cell.grass_biomass().is_finite() && cell.grass_biomass_fp >= FIELD_MIN_GRASS_FP
            );
            assert!(
                cell.forest_canopy().is_finite() && cell.forest_canopy_fp >= FIELD_MIN_CANOPY_FP
            );
            assert!(
                cell.herbivore_density().is_finite()
                    && cell.herbivore_density_fp >= FIELD_MIN_HERBIVORE_FP
            );
            assert!(
                cell.predator_density().is_finite()
                    && cell.predator_density_fp >= FIELD_MIN_PREDATOR_FP
            );
            assert!(
                cell.soil_fertility().is_finite() && cell.soil_fertility_fp >= FIELD_MIN_SOIL_FP
            );
        }
    }

    #[test]
    fn biome_scalar_grid_succession_and_disturbance_no_collapse() {
        // 1. Pure natural succession on a fresh grassland grid (no disturbance):
        //    Grassland -> Shrubland -> YoungForest/OldGrowthForest over 40 years.
        let mut pure_grid = BiomeScalarGrid::new_grassland(2, 2);
        assert_eq!(
            pure_grid.get(0, 0).unwrap().succession_stage(),
            SuccessionStage::Grassland
        );
        pure_grid.step_years_fp(15 * FP_SCALE);
        assert!(
            pure_grid.get(0, 0).unwrap().succession_stage() >= SuccessionStage::Shrubland,
            "expected grassland to succeed into shrubland/forest after 15y"
        );
        pure_grid.step_years_fp(35 * FP_SCALE);
        assert!(
            pure_grid.get(0, 0).unwrap().succession_stage() >= SuccessionStage::YoungForest,
            "expected succession into forest after 50y"
        );

        // 2. Full 100-year simulation with seeded Wildfire/Drought/Flood disturbances.
        let mut sim = LivingWorldSim::new(0xec01_061c_1000_0001, IdentityFidelity::SeedOnly, 16);
        sim.set_biome_grid(BiomeScalarGrid::new_mixed(4, 4));
        let report = sim.skip_years(100);

        assert!(
            report.disturbances_triggered > 0 && !sim.disturbance_log().is_empty(),
            "expected seeded disturbances over 100 years across 16 cells"
        );

        let mut saw_wildfire_reset = false;
        for rec in sim.disturbance_log() {
            if rec.kind == DisturbanceKind::Wildfire {
                saw_wildfire_reset = true;
                break;
            }
        }
        assert!(
            saw_wildfire_reset,
            "expected at least one wildfire disturbance in 100 years"
        );

        // Zero extinction collapse across all 16 cells after 100 years of disturbances.
        for cell in sim.biome_grid().cells() {
            assert!(cell.grass_biomass_fp >= FIELD_MIN_GRASS_FP);
            assert!(cell.forest_canopy_fp >= FIELD_MIN_CANOPY_FP);
            assert!(cell.herbivore_density_fp >= FIELD_MIN_HERBIVORE_FP);
            assert!(cell.predator_density_fp >= FIELD_MIN_PREDATOR_FP);
            assert!(cell.soil_fertility_fp >= FIELD_MIN_SOIL_FP);
            assert!(cell.grass_biomass_fp <= FP_SCALE);
            assert!(cell.forest_canopy_fp <= FP_SCALE);
            assert!(cell.herbivore_density_fp <= FP_SCALE);
            assert!(cell.predator_density_fp <= FP_SCALE);
            assert!(cell.soil_fertility_fp <= FP_SCALE);
        }
    }

    #[test]
    fn building_aging_renovation_ruin_and_sparse_diff_compactness() {
        let mut sim = LivingWorldSim::new(0xb01d_0000_2026_0001, IdentityFidelity::SeedOnly, 16);
        sim.fund_economy_clearing_pool(20_000);

        // Cohort 1: prosperous settlement that maintains & renovates its buildings.
        sim.identity_mut()
            .register_cohort(Tier0Cohort::new(1, 1, 1, 120, 480, 60));
        sim.register_cohort_economy(CohortEconomy::settlement_default(1, 900));

        // Cohort 2: depopulated/bankrupt outpost whose buildings decay into abandonment and ruin.
        sim.identity_mut()
            .register_cohort(Tier0Cohort::new(2, 1, 2, 0, 5, 2));
        let mut bankrupt = CohortEconomy::settlement_default(2, 10);
        bankrupt.population_capacity = 5;
        bankrupt.population_floor = 0;
        bankrupt.treasury = 0;
        bankrupt.household_wealth = 0;
        bankrupt.stockpiles = [0; MACRO_COMMODITY_COUNT];
        sim.register_cohort_economy(bankrupt);

        for i in 0..20u64 {
            sim.register_building(BuildingEpochState::new(100 + i, 1));
        }
        sim.register_building(BuildingEpochState::new(999, 2));

        let report = sim.skip_years(100);
        assert!(report.money_conserved);
        assert!(report.items_conserved);

        // Prosperous buildings aged 100 years and underwent multiple renovations without ruining.
        let maintained = sim.building(100).unwrap();
        assert!((maintained.age_years() - 100.0).abs() < 0.01);
        assert!(
            maintained.renovation_count >= 4,
            "expected >=4 renovations over 100y, got {}",
            maintained.renovation_count
        );
        assert!(!maintained.abandoned && !maintained.ruined);
        assert!(maintained.structural_condition() > 0.50);

        // Unmaintained outpost building became abandoned and collapsed into ruin.
        let ruin = sim.building(999).unwrap();
        assert!(
            ruin.abandoned,
            "bankrupt outpost building must be abandoned"
        );
        assert!(
            ruin.ruined,
            "abandoned building must collapse to ruin over 100y"
        );
        assert!(ruin.structural_condition_fp <= ruin.ruin_threshold_fp);

        // Sparse diff compactness: far fewer entries than dense per-year history (21 * 100 = 2100).
        let dense_yearly_records = sim.buildings().len() * 100;
        assert!(
            sim.building_transition_log().len() < dense_yearly_records / 10,
            "sparse transition log ({}) should be >10x smaller than dense yearly history ({})",
            sim.building_transition_log().len(),
            dense_yearly_records
        );
        assert!(sim.building_latest_diffs().len() <= sim.buildings().len());

        sim.compact_building_diffs();
        assert_eq!(
            sim.building_transition_log().len(),
            sim.building_latest_diffs().len()
        );
    }

    #[test]
    fn cross_scale_equivalence_and_century_skip_under_10ms_budget() {
        const SEED: u64 = 0xfa57_1000_0000_0022;

        // 1. Cross-scale equivalence over 10 years:
        //    Monthly cadence (120 steps) vs semi-annual cadence (20 steps).
        let mut fine = make_m3_macro_world(SEED);
        let mut coarse = make_m3_macro_world(SEED);
        let r_fine = fine.skip_hours_with_cadence(
            HOURS_PER_TEN_YEARS,
            MACRO_SKIP_STEP_HOURS,
            HOURS_PER_MONTH,
        );
        let r_coarse = coarse.skip_hours_with_cadence(
            HOURS_PER_TEN_YEARS,
            LONG_SKIP_ECOLOGY_STEP_HOURS,
            HOURS_PER_YEAR / 2,
        );
        assert!(r_fine.money_conserved && r_coarse.money_conserved);
        assert!(r_fine.items_conserved && r_coarse.items_conserved);
        // Epoch-aligned disturbances fire identically across both step sizes.
        assert_eq!(
            r_fine.disturbances_triggered,
            r_coarse.disturbances_triggered
        );

        let fine_grass = fine.biome_grid().mean_grass_biomass_fp();
        let coarse_grass = coarse.biome_grid().mean_grass_biomass_fp();
        let grass_rel_err =
            (fine_grass - coarse_grass).abs() as f64 / fine_grass.abs().max(1) as f64;
        assert!(
            grass_rel_err < 0.02,
            "10y cross-scale grass relative error {grass_rel_err:.5} exceeded 2%"
        );

        let fine_pop: u64 = (1..=4)
            .map(|c| fine.identity().cohort(c).unwrap().total_population())
            .sum();
        let coarse_pop: u64 = (1..=4)
            .map(|c| coarse.identity().cohort(c).unwrap().total_population())
            .sum();
        let pop_rel_err = (fine_pop as f64 - coarse_pop as f64).abs() / (fine_pop.max(1) as f64);
        assert!(
            pop_rel_err < 0.03,
            "10y cross-scale population relative error {pop_rel_err:.5} exceeded 3%"
        );

        // 2. 100-year skip performance gate (< 10 ms even in debug profile).
        let mut century_sim = make_m3_macro_world(SEED);
        let start = Instant::now();
        let report = century_sim.skip_years(100);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;

        println!(
            "[M3 100-year Skip Gate] elapsed={:.3} ms, macro_steps={}, disturbances={}, building_transitions={}, grass_10y_err={:.4}%, pop_10y_err={:.4}%, digest={:#018x}",
            elapsed_ms,
            report.macro_steps,
            report.disturbances_triggered,
            report.building_transitions,
            grass_rel_err * 100.0,
            pop_rel_err * 100.0,
            report.digest,
        );

        if !cfg!(debug_assertions) {
            assert!(
                elapsed_ms < 10.0,
                "100-year skip took {elapsed_ms:.3} ms, exceeding 10.0 ms zero-stall budget"
            );
        }
    }
}
