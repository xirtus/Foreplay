// SPDX-License-Identifier: GPL-3.0-only
//! Independent Adversarial Verifier for the `foreplay-eris::society` stack,
//! `foreplay-player::society_runtime`, `foreplay-audio::CrowdMoodHistogram`,
//! and `foreplay-persona::society_face_bridge`.
//!
//! Exercises five deterministic verification pillars and paired randomized
//! `proptest!` state-machine suites:
//! 1. **Zero-sum `i128` conservation oracle:** extreme `i64::MAX`/`i64::MIN`
//!    shocks across `TimeCrystalQuarter`, `TimeCrystalCity`,
//!    `TimeCrystalTimeline`, and `SupplyLedger`; additive semigroup parity
//!    `fast_forward(a + b) == fast_forward(a); fast_forward(b)` plus
//!    `fast_forward_scheduled` and `fast_forward_elastic` zero-sum invariants.
//! 2. **`CausalLedger` `Ctrl+Z` bit-exact rewind & `fork_at` oracle:**
//!    arbitrary apply/rewind/fork sequences across both low (`< 64`) and high
//!    (`>= 64`) slots, out-of-bounds rejection, forensic `entries_for_cause` /
//!    `entries_for_slot`, and `diff_ticks` telescoping against `fork_at` sums.
//! 3. **3-way cross-crate acoustic differential oracle:** bit-exact and bounds
//!    parity across `foreplay_eris::society::CrowdAcousticProfile`,
//!    `foreplay_audio::CrowdMoodHistogram` (`profile_to_crowd_histogram`), and
//!    `foreplay_persona::society_face_bridge::SocietyCrowdProfile`
//!    (`acoustic_profile_to_crowd_mood`, `evaluate_society_persona_cue`) across
//!    calm, crisis, and hostile `NaN`/`±inf`/`-0.0` inputs.
//! 4. **28-symbol C-ABI v3.1 hostile boundary oracle:** null pointers, OOB
//!    edges/towns, `towns == 0` normalization, non-finite/negative/`> 31d`
//!    `dt_seconds`, `quarters == 0` / `MAX_FORECAST_QUARTERS + 1`, unaligned
//!    `0xA5` guard-byte integrity, and mixed `step_seconds(1800.0)` +
//!    `step_hour_v2()` checksum parity.
//! 5. **Convergence & RFC-8259 scorecard oracle:** zero-unfold
//!    `CitySocietyBridge::from_city`, `SocietyScorecard::to_json`, and
//!    `ConvergenceScorecard::to_json` strict JSON validation under hostile
//!    `NaN`/`±inf`/`-0.0` timings.
//!
//! `unsafe` is strictly isolated to the dedicated C-ABI v3.1 boundary check
//! functions below; every `unsafe` block carries an explicit `// SAFETY:`
//! contract.

use std::collections::BTreeSet;
use std::mem::{align_of, size_of};
use std::ptr;

use foreplay_audio::{CrowdMoodHistogram, CrowdMurmurBed};
use foreplay_persona::npc_voice::CrowdMoodSample;
use foreplay_persona::society_face_bridge::{
    SocietyCrowdProfile, SocietyDualCulture, SocietyTraitProfile, acoustic_audibility,
    acoustic_db_at_distance, acoustic_hearing_range_m, acoustic_profile_to_crowd_mood,
    evaluate_society_persona_cue,
};
use foreplay_player::foreplay_eris::acoustic::{
    CONVERSATION_DB_SPL, DEFAULT_AMBIENT_DB, SHOUT_DB_SPL, SUNG_DB_SPL, WHISPER_DB_SPL, audibility,
    db_at_distance, hearing_range_m,
};
use foreplay_player::foreplay_eris::living::city::City;
use foreplay_player::foreplay_eris::society::cartridge::{
    DUAL_PROFILE_LANES, ERIS_ERR_BUFFER_TOO_SMALL, ERIS_ERR_INVALID_EDGES, ERIS_ERR_INVALID_TOWN,
    ERIS_ERR_INVALID_VALUE, ERIS_ERR_NOT_FOUND, ERIS_ERR_NULL, ERIS_ERR_OOB_EDGE, ERIS_ERR_PANIC,
    ERIS_OK, ErisCityCartridge, ErisForecastResult, MAX_CARTRIDGE_EDGES, MAX_FORECAST_QUARTERS,
    eris_cartridge_active_meme_count, eris_cartridge_active_meme_headline,
    eris_cartridge_active_meme_id, eris_cartridge_apply_reality_check,
    eris_cartridge_barge_in_count, eris_cartridge_checksum, eris_cartridge_checksum_v2,
    eris_cartridge_create_v2, eris_cartridge_culture_field_for_town, eris_cartridge_delayed_units,
    eris_cartridge_dual_culture_for_town, eris_cartridge_edge_congestion,
    eris_cartridge_edge_count, eris_cartridge_free, eris_cartridge_ledger_delta_cents,
    eris_cartridge_new, eris_cartridge_report_crash, eris_cartridge_report_crash_v2,
    eris_cartridge_report_road_block, eris_cartridge_report_supply_shortage,
    eris_cartridge_step_hour, eris_cartridge_step_hour_v2, eris_cartridge_step_seconds,
    eris_cartridge_town_ambient_db, eris_culture_eval_8, eris_dual_culture_eval_5,
    eris_dual_culture_eval_traits, eris_time_crystal_forecast,
};
use foreplay_player::foreplay_eris::society::causal_ledger::LedgerTickDiff;
use foreplay_player::foreplay_eris::society::timeline::PolicyCandidate;
use foreplay_player::foreplay_eris::society::{
    AcousticBroadcast, CULTURE_AXES, CausalLedger, CitySocietyBridge, ConvergenceScorecard,
    CounterfactualShock, CrowdAcousticProfile, CultureField, DUAL_CULTURE_LANES, DualCultureField,
    EventSchedule, HostIncident, LedgerEntry, MAX_ACTIVE_MEMES, MemeKind, OutletKind,
    PersonaTraits, RareEvent, RareEventKind, SimpleRoadGraph, SocietyScorecard, SocietyState,
    SupplyLedger, TimeCrystalCity, TimeCrystalQuarter, TimeCrystalTimeline,
    town_crowd_acoustic_profile,
};
use foreplay_player::society_runtime::{SocietyRuntime, profile_to_crowd_histogram};

use crate::VerificationReceipt;

/// Total exported `extern "C"` symbols covered by the C-ABI v3.1 oracle.
pub const ERIS_C_ABI_V3_1_SYMBOL_COUNT: usize = 28;

/// Maximum accepted single-call duration (`31` simulated days) for `eris_cartridge_step_seconds`.
const C_ABI_MAX_STEP_SECONDS: f32 = 86_400.0 * 31.0;

/// Guard byte written into padded unaligned FFI scratch buffers.
const GUARD_BYTE: u8 = 0xA5;

/// Detailed result for one Eris society adversarial oracle pillar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErisOracleCheckResult {
    pub name: String,
    pub cases_executed: usize,
    pub passed: bool,
    pub detail: String,
}

impl ErisOracleCheckResult {
    fn from_outcome(name: &str, cases_executed: usize, outcome: Result<(), String>) -> Self {
        match outcome {
            Ok(()) => Self {
                name: name.to_owned(),
                cases_executed,
                passed: true,
                detail: "ok".to_owned(),
            },
            Err(err) => Self {
                name: name.to_owned(),
                cases_executed,
                passed: false,
                detail: err,
            },
        }
    }
}

/// Full structured report produced by [`run_eris_society_verification_report`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErisSocietyVerificationReport {
    pub conservation: ErisOracleCheckResult,
    pub causal_ledger: ErisOracleCheckResult,
    pub acoustic_differential: ErisOracleCheckResult,
    pub c_abi_v3_1_hostile: ErisOracleCheckResult,
    pub convergence_and_scorecard: ErisOracleCheckResult,
    pub c_abi_symbols_exercised: usize,
    pub total_cases: usize,
    pub all_invariants_held: bool,
}

impl ErisSocietyVerificationReport {
    /// Converts this report into the standard verifier [`VerificationReceipt`].
    #[must_use]
    pub fn into_receipt(&self) -> VerificationReceipt {
        VerificationReceipt {
            suite_name: "eris_society_adversarial_verifier".to_owned(),
            cases_executed: self.total_cases,
            invariants_held: self.all_invariants_held,
        }
    }
}

/// Input bundle for [`check_quarter_semigroup_and_conservation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarterOracleInput {
    pub town: u16,
    pub population: u32,
    pub food_stock: u32,
    pub daily_food_produced: u32,
    pub daily_wages_cents: i64,
    pub daily_rent_cents: i64,
    pub households_cents: i64,
    pub merchants_cents: i64,
    pub days_a: u32,
    pub days_b: u32,
    pub relief_bps: u16,
    pub bonus_bps: u16,
}

/// Stateful operation applied to [`CausalLedger`] in [`check_causal_ledger_sequence`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CausalLedgerOp {
    Apply {
        cause_id: u32,
        slot: usize,
        kind: u32,
        after: i64,
    },
    Rewind {
        target_tick: u32,
    },
    ForkAndMutate {
        target_tick: u32,
        cause_id: u32,
        slot: usize,
        kind: u32,
        after: i64,
    },
    DiffCheck {
        from_tick: u32,
        mid_tick: u32,
        to_tick: u32,
    },
}

/// Parameter bundle for [`check_c_abi_v3_1_fuzz_case`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CAbiFuzzCase {
    pub edges: u32,
    pub towns: u16,
    pub crash_edge: u32,
    pub severity: u8,
    pub forecast_quarters: u32,
    pub pop_per_quarter: u32,
    pub forecast_days: u32,
    pub stimulus_per_quarter_cents: i64,
    pub ration_loss_units: u32,
    pub hostile_dt_seconds: f32,
}

/// RAII wrapper ensuring C-ABI handles allocated during hostile tests never leak
/// even on early error returns.
#[derive(Debug)]
struct OwnedCartridge {
    ptr: *mut ErisCityCartridge,
}

impl OwnedCartridge {
    fn from_raw(ptr: *mut ErisCityCartridge) -> Result<Self, String> {
        if ptr.is_null() {
            return Err("cartridge allocation unexpectedly returned null".to_owned());
        }
        Ok(Self { ptr })
    }

    fn as_mut_ptr(&mut self) -> *mut ErisCityCartridge {
        self.ptr
    }

    fn as_const_ptr(&self) -> *const ErisCityCartridge {
        self.ptr as *const ErisCityCartridge
    }
}

impl Drop for OwnedCartridge {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` is uniquely owned by this RAII guard and was allocated
            // by `eris_cartridge_new` or `eris_cartridge_create_v2`.
            unsafe { eris_cartridge_free(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

#[repr(align(8))]
struct GuardBuf64([u8; 64]);

#[repr(align(8))]
struct GuardBuf128([u8; 128]);

#[inline]
fn is_negative_zero(v: f32) -> bool {
    v == 0.0 && v.is_sign_negative()
}

#[inline]
fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn eris_profile_to_persona(p: CrowdAcousticProfile) -> SocietyCrowdProfile {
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

fn check_guard_bytes(
    buf: &[u8],
    written_start: usize,
    written_len: usize,
    label: &str,
) -> Result<(), String> {
    if !buf[..written_start].iter().all(|&b| b == GUARD_BYTE) {
        return Err(format!("{label}: leading 0xA5 guard byte overwritten"));
    }
    if !buf[written_start + written_len..]
        .iter()
        .all(|&b| b == GUARD_BYTE)
    {
        return Err(format!("{label}: trailing 0xA5 guard byte overwritten"));
    }
    Ok(())
}

// ============================================================================
// Pillar 1: Zero-Sum i128 Conservation & Semigroup Oracle
// ============================================================================

/// Verifies `TimeCrystalQuarter` exact additive semigroup
/// (`fast_forward(a + b) == fast_forward(a); fast_forward(b)`),
/// `fast_forward_scheduled` bit-exact parity, and strict `i128` cash
/// conservation (`delta_cents() == 0`) including `fast_forward_elastic`.
pub fn check_quarter_semigroup_and_conservation(
    input: &QuarterOracleInput,
    events: &[RareEvent],
) -> Result<(), String> {
    if size_of::<TimeCrystalQuarter>() != 80 {
        return Err(format!(
            "TimeCrystalQuarter size drifted from 80 B: got {}",
            size_of::<TimeCrystalQuarter>()
        ));
    }
    let Some(total_days) = input.days_a.checked_add(input.days_b) else {
        return Err("days_a + days_b overflowed u32".to_owned());
    };
    let households = input.households_cents.max(0);
    let merchants = input.merchants_cents.max(0);

    let base = TimeCrystalQuarter::new(
        input.town,
        input.population,
        input.food_stock,
        input.daily_food_produced,
        input.daily_wages_cents,
        input.daily_rent_cents,
        households,
        merchants,
    );
    if base.delta_cents() != 0 {
        return Err(format!(
            "initial quarter delta_cents != 0: {}",
            base.delta_cents()
        ));
    }

    let mut combined = base;
    let mut split = base;
    let mut scheduled = base;
    let schedule = EventSchedule::from_events(events);

    combined.fast_forward(total_days, events);
    split.fast_forward(input.days_a, events);
    split.fast_forward(input.days_b, events);
    scheduled.fast_forward_scheduled(total_days, &schedule);

    if combined != split {
        return Err(format!(
            "semigroup mismatch fast_forward({} + {}) != split: combined={combined:?}, split={split:?}",
            input.days_a, input.days_b
        ));
    }
    if combined != scheduled {
        return Err(format!(
            "scheduled mismatch fast_forward({total_days}) != fast_forward_scheduled: combined={combined:?}, scheduled={scheduled:?}"
        ));
    }
    if combined.delta_cents() != 0 || split.delta_cents() != 0 || scheduled.delta_cents() != 0 {
        return Err(format!(
            "quarter cash conservation drift: combined={}, split={}, scheduled={}",
            combined.delta_cents(),
            split.delta_cents(),
            scheduled.delta_cents()
        ));
    }

    // Zero-elasticity fast_forward_elastic(days, 0, 0) must equal plain fast_forward(days, &[]).
    let mut plain_no_events = base;
    plain_no_events.fast_forward(total_days, &[]);
    let mut elastic_zero = base;
    elastic_zero.fast_forward_elastic(total_days, 0, 0);
    if elastic_zero != plain_no_events {
        return Err(format!(
            "fast_forward_elastic(days, 0, 0) diverged from fast_forward: elastic={elastic_zero:?}, plain={plain_no_events:?}"
        ));
    }

    // Arbitrary elasticity parameters must strictly conserve i128 total cash.
    let mut elastic = base;
    elastic.fast_forward_elastic(total_days, input.relief_bps, input.bonus_bps);
    if elastic.delta_cents() != 0 {
        return Err(format!(
            "fast_forward_elastic cash drift: {} (relief_bps={}, bonus_bps={})",
            elastic.delta_cents(),
            input.relief_bps,
            input.bonus_bps
        ));
    }
    Ok(())
}

/// Verifies strict `i128` zero-sum cash conservation across `TimeCrystalCity`,
/// `TimeCrystalTimeline::simulate_counterfactual`, `evaluate_policy_batch`,
/// `shock_sensitivity_gradient`, and `TimeCrystalCity::fast_forward_elastic`
/// under extreme `i64::MAX`/`i64::MIN` shocks.
pub fn check_extreme_shock_conservation(
    quarters: usize,
    pop_per_quarter: u32,
    days: u32,
    shocks: &[CounterfactualShock],
    relief_bps: u16,
    bonus_bps: u16,
) -> Result<(), String> {
    let city = TimeCrystalCity::metropolis(quarters, pop_per_quarter);
    if city.total_delta_cents() != 0 {
        return Err(format!(
            "initial city total_delta_cents != 0: {}",
            city.total_delta_cents()
        ));
    }

    let schedule = EventSchedule::from_events(&[
        RareEvent {
            day: 1,
            kind: RareEventKind::Birth,
        },
        RareEvent {
            day: 5,
            kind: RareEventKind::Shortage { units: 250 },
        },
        RareEvent {
            day: 12,
            kind: RareEventKind::MigrationIn { people: 25 },
        },
        RareEvent {
            day: 12,
            kind: RareEventKind::MajorCrash,
        },
    ]);

    let timeline = TimeCrystalTimeline::new(city.clone());
    let (baseline_end, fork_end, diff) = timeline.simulate_counterfactual(days, &schedule, shocks);
    if !diff.is_cash_conserved()
        || baseline_end.total_delta_cents() != 0
        || fork_end.total_delta_cents() != 0
    {
        return Err(format!(
            "counterfactual cash conservation drift: diff={diff:?}, base={}, fork={}",
            baseline_end.total_delta_cents(),
            fork_end.total_delta_cents()
        ));
    }
    let sum_deltas = diff
        .delta_households_cents
        .saturating_add(diff.delta_merchants_cents);
    if sum_deltas != 0 {
        return Err(format!(
            "counterfactual household+merchant delta != 0: {sum_deltas}"
        ));
    }

    // Batch policy evaluation and shock sensitivity gradient under extreme perturbations.
    let candidates = [
        PolicyCandidate {
            name: "baseline_empty",
            shocks: &[],
        },
        PolicyCandidate {
            name: "candidate_shocks",
            shocks,
        },
    ];
    let outcomes = timeline.evaluate_policy_batch(days, &schedule, &candidates);
    if outcomes.len() != candidates.len() {
        return Err(format!(
            "policy batch length mismatch: expected {}, got {}",
            candidates.len(),
            outcomes.len()
        ));
    }
    if !outcomes.iter().any(|o| o.pareto_optimal) {
        return Err("policy batch returned zero Pareto-optimal policies".to_owned());
    }
    for outcome in &outcomes {
        if !outcome.diff.is_cash_conserved() {
            return Err(format!(
                "policy '{}' violated cash conservation: {:?}",
                outcome.name, outcome.diff
            ));
        }
    }

    let sens_max = timeline.shock_sensitivity_gradient(days, &schedule, i64::MAX, i64::MAX);
    let sens_min = timeline.shock_sensitivity_gradient(days, &schedule, i64::MIN, i64::MIN);
    if !sens_max.is_cash_conserved() || !sens_min.is_cash_conserved() {
        return Err(format!(
            "shock_sensitivity_gradient violated cash conservation: max={sens_max:?}, min={sens_min:?}"
        ));
    }

    // Elastic metropolis stepping preserves zero-sum cash conservation.
    let mut elastic_city = city;
    elastic_city.fast_forward_elastic(days, relief_bps, bonus_bps);
    if elastic_city.total_delta_cents() != 0 {
        return Err(format!(
            "TimeCrystalCity::fast_forward_elastic drift: {}",
            elastic_city.total_delta_cents()
        ));
    }

    Ok(())
}

/// Runs the deterministic zero-sum `i128` conservation oracle across extreme
/// `i64::MAX`/`i64::MIN` corners, semigroup splits, `fast_forward_elastic`,
/// and `SupplyLedger` depot stock conservation.
#[must_use]
pub fn verify_zero_sum_conservation_oracle() -> ErisOracleCheckResult {
    let mut cases = 0usize;
    let outcome = (|| -> Result<(), String> {
        // 1. Extreme i64::MAX / i64::MIN quarter corners (including negative balances).
        let extreme_quarters = [
            TimeCrystalQuarter::new(0, 10_000, 500, 100, i64::MAX, i64::MIN, i64::MAX, i64::MIN),
            TimeCrystalQuarter::new(1, 10_000, 0, 0, i64::MIN, i64::MAX, i64::MIN, i64::MAX),
            TimeCrystalQuarter::new(
                2,
                25_000,
                1_000_000,
                50_000,
                i64::MAX,
                0,
                i64::MAX,
                i64::MAX,
            ),
            TimeCrystalQuarter::new(3, 5_000, 1_000, 100, 0, i64::MAX, i64::MIN, i64::MIN),
            TimeCrystalQuarter::new(4, 0, u32::MAX, u32::MAX, i64::MAX, i64::MAX, i64::MAX, 0),
            TimeCrystalQuarter::new(5, 1_000, 15, 0, 500, 1_200, 0, i64::MAX),
        ];
        for &base in &extreme_quarters {
            cases += 1;
            let mut q_ff = base;
            q_ff.fast_forward(365, &[]);
            if q_ff.delta_cents() != 0 {
                return Err(format!(
                    "extreme quarter fast_forward drift: {}",
                    q_ff.delta_cents()
                ));
            }
            let mut q_el = base;
            q_el.fast_forward_elastic(365, u16::MAX, u16::MAX);
            if q_el.delta_cents() != 0 {
                return Err(format!(
                    "extreme quarter fast_forward_elastic drift: {}",
                    q_el.delta_cents()
                ));
            }
        }

        // 2. Semigroup + scheduled parity across deficit, surplus, and mixed-event regimes.
        let events = [
            RareEvent {
                day: 10,
                kind: RareEventKind::Shortage { units: 400 },
            },
            RareEvent {
                day: 3,
                kind: RareEventKind::MigrationIn { people: 500 },
            },
            RareEvent {
                day: 10,
                kind: RareEventKind::Birth,
            },
            RareEvent {
                day: 25,
                kind: RareEventKind::MigrationOut { people: 300 },
            },
            RareEvent {
                day: 40,
                kind: RareEventKind::MajorCrash,
            },
            RareEvent {
                day: 0,
                kind: RareEventKind::Death,
            },
        ];
        let semigroup_cases = [
            QuarterOracleInput {
                town: 0,
                population: 1_250,
                food_stock: 15,
                daily_food_produced: 200,
                daily_wages_cents: 150_000,
                daily_rent_cents: 120_000,
                households_cents: 5_000_000,
                merchants_cents: 20_000_000,
                days_a: 11,
                days_b: 37,
                relief_bps: 3_500,
                bonus_bps: 2_000,
            },
            QuarterOracleInput {
                town: 1,
                population: 50_000,
                food_stock: 12_000,
                daily_food_produced: 12_000,
                daily_wages_cents: i64::MAX / 4,
                daily_rent_cents: i64::MIN / 4,
                households_cents: i64::MAX - 500,
                merchants_cents: i64::MAX - 10,
                days_a: 1,
                days_b: 90,
                relief_bps: 10_000,
                bonus_bps: 10_000,
            },
            QuarterOracleInput {
                town: 2,
                population: 8_000,
                food_stock: 0,
                daily_food_produced: 500,
                daily_wages_cents: 20_000,
                daily_rent_cents: 90_000,
                households_cents: 100_000,
                merchants_cents: 50_000,
                days_a: 14,
                days_b: 28,
                relief_bps: 5_000,
                bonus_bps: 1_500,
            },
        ];
        for input in &semigroup_cases {
            cases += 1;
            check_quarter_semigroup_and_conservation(input, &events)?;
        }

        // 3. Extreme CounterfactualShock bundles.
        let shock_bundles: [&[CounterfactualShock]; 3] = [
            &[
                CounterfactualShock::TreasuryStimulus {
                    per_quarter_cents: i64::MAX,
                },
                CounterfactualShock::WageDelta {
                    quarter_mod: 0,
                    delta_cents: i64::MAX,
                },
                CounterfactualShock::CitywideRationShock {
                    units_lost: u32::MAX,
                },
            ],
            &[
                CounterfactualShock::TreasuryStimulus {
                    per_quarter_cents: i64::MIN,
                },
                CounterfactualShock::RentDelta {
                    quarter_mod: 2,
                    delta_cents: i64::MAX,
                },
                CounterfactualShock::FoodProductionDelta {
                    quarter_mod: 0,
                    delta_units: i32::MIN,
                },
            ],
            &[
                CounterfactualShock::WageDelta {
                    quarter_mod: 3,
                    delta_cents: i64::MIN,
                },
                CounterfactualShock::RentDelta {
                    quarter_mod: 0,
                    delta_cents: i64::MIN,
                },
                CounterfactualShock::FoodProductionDelta {
                    quarter_mod: 2,
                    delta_units: i32::MAX,
                },
            ],
        ];
        for shocks in shock_bundles {
            cases += 1;
            check_extreme_shock_conservation(8, 500, 60, shocks, 4_000, 2_500)?;
        }

        // 4. SupplyLedger overflow/underflow + SocietyState depot conservation.
        cases += 1;
        let mut ledger = SupplyLedger::new(i64::MAX, i64::MAX, i64::MIN, 500);
        if ledger.delta_cents() != 0 {
            return Err(format!(
                "SupplyLedger initial drift: {}",
                ledger.delta_cents()
            ));
        }
        if ledger.pay_household_to_merchant(-1)
            || ledger.pay_household_to_merchant(i64::MIN)
            || ledger.pay_household_to_merchant(i64::MAX)
            || ledger.pay_treasury_to_merchant(-1)
            || ledger.pay_treasury_to_merchant(i64::MAX)
        {
            return Err("SupplyLedger accepted hostile negative/overflowing payment".to_owned());
        }
        if ledger.delta_cents() != 0 {
            return Err(format!(
                "SupplyLedger drifted after rejected payments: {}",
                ledger.delta_cents()
            ));
        }

        cases += 1;
        let graph = SimpleRoadGraph::ring(8, 2);
        let mut soc = SocietyState::new(&graph, SupplyLedger::new(100_000, 50_000, 80_000, 250));
        let initial_stock = soc.ledger.depot_stock_units;
        let _ = soc.report_incident(
            &graph,
            HostIncident::SupplyShortage {
                town: 0,
                depot_edge: 0,
                deficit_units: u32::MAX,
            },
            None,
        );
        if soc
            .ledger
            .depot_stock_units
            .saturating_add(soc.ledger.delayed_units)
            != initial_stock
        {
            return Err(
                "SocietyState SupplyShortage violated depot+delayed conservation".to_owned(),
            );
        }
        soc.step_hour(&graph);
        if soc.ledger.delta_cents() != 0
            || soc.ledger.depot_stock_units != initial_stock
            || soc.ledger.delayed_units != 0
        {
            return Err(format!(
                "SocietyState post-clearance conservation failed: ledger={:?}",
                soc.ledger
            ));
        }
        Ok(())
    })();
    ErisOracleCheckResult::from_outcome("zero_sum_i128_conservation", cases, outcome)
}

// ============================================================================
// Pillar 2: CausalLedger Ctrl+Z Bit-Exact Rewind & fork_at Oracle
// ============================================================================

/// Executes an arbitrary sequence of `apply`, `rewind_to`, `fork_at`, and
/// `diff_ticks` operations against an independent state-snapshot oracle,
/// asserting bit-exact restoration, OOB immunity, and telescoping diffs.
pub fn check_causal_ledger_sequence(
    initial: Vec<i64>,
    ops: &[CausalLedgerOp],
) -> Result<(), String> {
    if size_of::<LedgerEntry>() != 32 {
        return Err(format!(
            "LedgerEntry size drifted from 32 B: got {}",
            size_of::<LedgerEntry>()
        ));
    }

    let mut ledger = CausalLedger::new(initial.clone());
    // snapshots[t] holds `(tick, state_vec, checksum)` at tick `t`.
    let mut snapshots: Vec<(u32, Vec<i64>, u64)> = vec![(0, initial.clone(), ledger.checksum())];

    for (step_idx, &op) in ops.iter().enumerate() {
        match op {
            CausalLedgerOp::Apply {
                cause_id,
                slot,
                kind,
                after,
            } => {
                let prev_tick = ledger.tick();
                let prev_state = ledger.state().to_vec();
                let prev_log_len = ledger.log().len();
                let prev_checksum = ledger.checksum();

                let applied = ledger.apply(cause_id, slot, kind, after);
                if slot >= initial.len() {
                    if applied
                        || ledger.tick() != prev_tick
                        || ledger.state() != prev_state.as_slice()
                        || ledger.log().len() != prev_log_len
                        || ledger.checksum() != prev_checksum
                    {
                        return Err(format!(
                            "step {step_idx}: OOB apply(slot={slot}) mutated ledger"
                        ));
                    }
                } else {
                    if !applied {
                        return Err(format!(
                            "step {step_idx}: valid apply(slot={slot}) unexpectedly returned false"
                        ));
                    }
                    let expected_tick = prev_tick + 1;
                    if ledger.tick() != expected_tick
                        || ledger.state()[slot] != after
                        || ledger.log().len() != prev_log_len + 1
                    {
                        return Err(format!("step {step_idx}: apply postcondition mismatch"));
                    }
                    let Some(last) = ledger.log().last() else {
                        return Err(format!("step {step_idx}: log unexpectedly empty"));
                    };
                    if last.tick != expected_tick
                        || last.cause_id != cause_id
                        || last.slot != slot as u32
                        || last.kind != kind
                        || last.before != prev_state[slot]
                        || last.after != after
                    {
                        return Err(format!("step {step_idx}: logged entry mismatch: {last:?}"));
                    }
                    snapshots.push((ledger.tick(), ledger.state().to_vec(), ledger.checksum()));
                }
            }
            CausalLedgerOp::Rewind { target_tick } => {
                let clamped = target_tick.min(ledger.tick());
                let prev_log_len = ledger.log().len();
                let undone = ledger.rewind_to(target_tick);
                let expected_undone = prev_log_len - (clamped as usize);
                if undone != expected_undone {
                    return Err(format!(
                        "step {step_idx}: rewind_to({target_tick}) undone={undone}, expected {expected_undone}"
                    ));
                }
                snapshots.truncate((clamped as usize) + 1);
                let (exp_tick, exp_state, exp_sum) = &snapshots[clamped as usize];
                if ledger.tick() != *exp_tick
                    || ledger.state() != exp_state.as_slice()
                    || ledger.checksum() != *exp_sum
                    || ledger.log().len() != clamped as usize
                {
                    return Err(format!(
                        "step {step_idx}: rewind_to({target_tick}) failed bit-exact restoration"
                    ));
                }
            }
            CausalLedgerOp::ForkAndMutate {
                target_tick,
                cause_id,
                slot,
                kind,
                after,
            } => {
                let orig_tick = ledger.tick();
                let orig_state = ledger.state().to_vec();
                let orig_log = ledger.log().to_vec();
                let orig_checksum = ledger.checksum();

                let mut forked = ledger.fork_at(target_tick);
                let mut cloned = ledger.clone();
                let _ = cloned.rewind_to(target_tick);

                if forked.tick() != cloned.tick()
                    || forked.state() != cloned.state()
                    || forked.log() != cloned.log()
                    || forked.checksum() != cloned.checksum()
                {
                    return Err(format!(
                        "step {step_idx}: fork_at({target_tick}) diverged from clone+rewind_to"
                    ));
                }

                let clamped = target_tick.min(orig_tick) as usize;
                let (exp_tick, exp_state, exp_sum) = &snapshots[clamped];
                if forked.tick() != *exp_tick
                    || forked.state() != exp_state.as_slice()
                    || forked.checksum() != *exp_sum
                {
                    return Err(format!(
                        "step {step_idx}: fork_at({target_tick}) diverged from recorded snapshot"
                    ));
                }

                // Mutating the fork must never perturb the original ledger.
                let _ = forked.apply(cause_id, slot, kind, after);
                if ledger.tick() != orig_tick
                    || ledger.state() != orig_state.as_slice()
                    || ledger.log() != orig_log.as_slice()
                    || ledger.checksum() != orig_checksum
                {
                    return Err(format!(
                        "step {step_idx}: mutating forked ledger perturbed parent ledger"
                    ));
                }
            }
            CausalLedgerOp::DiffCheck {
                from_tick,
                mid_tick,
                to_tick,
            } => {
                let mut ticks = [from_tick, mid_tick, to_tick];
                ticks.sort_unstable();
                let [a, b, c] = ticks;

                let d_ab = ledger.diff_ticks(a, b);
                let d_bc = ledger.diff_ticks(b, c);
                let d_ac = ledger.diff_ticks(a, c);

                if d_ac.entry_count != d_ab.entry_count + d_bc.entry_count {
                    return Err(format!(
                        "step {step_idx}: diff_ticks entry_count telescoping failed for ({a},{b},{c})"
                    ));
                }
                if d_ac.net_delta != d_ab.net_delta.saturating_add(d_bc.net_delta) {
                    return Err(format!(
                        "step {step_idx}: diff_ticks net_delta telescoping failed for ({a},{b},{c}): {} != {} + {}",
                        d_ac.net_delta, d_ab.net_delta, d_bc.net_delta
                    ));
                }

                // Exact state-sum telescoping against `fork_at(a)` and `fork_at(c)`.
                let sum_a: i128 = ledger
                    .fork_at(a)
                    .state()
                    .iter()
                    .map(|&v| i128::from(v))
                    .sum();
                let sum_c: i128 = ledger
                    .fork_at(c)
                    .state()
                    .iter()
                    .map(|&v| i128::from(v))
                    .sum();
                if d_ac.net_delta != sum_c - sum_a {
                    return Err(format!(
                        "step {step_idx}: diff_ticks({a},{c}) net_delta {} != state sum diff {}",
                        d_ac.net_delta,
                        sum_c - sum_a
                    ));
                }

                // Exact distinct-slot verification across both < 64 and >= 64 slots.
                let expected_slots: BTreeSet<u32> = ledger
                    .log()
                    .iter()
                    .filter(|e| e.tick > a && e.tick <= c)
                    .map(|e| e.slot)
                    .collect();
                if d_ac.distinct_slots != expected_slots.len() {
                    return Err(format!(
                        "step {step_idx}: diff_ticks({a},{c}) distinct_slots {} != expected {}",
                        d_ac.distinct_slots,
                        expected_slots.len()
                    ));
                }

                // Reversed tick bounds must return zeroed LedgerTickDiff.
                if c > a {
                    let rev = ledger.diff_ticks(c, a);
                    let expected_rev = LedgerTickDiff {
                        from_tick: c,
                        to_tick: a,
                        entry_count: 0,
                        distinct_slots: 0,
                        net_delta: 0,
                    };
                    if rev != expected_rev {
                        return Err(format!(
                            "step {step_idx}: reversed diff_ticks({c},{a}) returned {rev:?}"
                        ));
                    }
                }
            }
        }
    }

    // Forensic iterator parity checks.
    if let Some(first_entry) = ledger.log().first().copied() {
        let by_cause: Vec<u32> = ledger
            .entries_for_cause(first_entry.cause_id)
            .map(|e| e.tick)
            .collect();
        let expected_cause: Vec<u32> = ledger
            .log()
            .iter()
            .filter(|e| e.cause_id == first_entry.cause_id)
            .map(|e| e.tick)
            .collect();
        if by_cause != expected_cause {
            return Err("entries_for_cause diverged from log scan".to_owned());
        }

        let by_slot: Vec<u32> = ledger
            .entries_for_slot(first_entry.slot)
            .map(|e| e.tick)
            .collect();
        let expected_slot: Vec<u32> = ledger
            .log()
            .iter()
            .filter(|e| e.slot == first_entry.slot)
            .map(|e| e.tick)
            .collect();
        if by_slot != expected_slot {
            return Err("entries_for_slot diverged from log scan".to_owned());
        }
    }

    // Full Ctrl+Z unwind to tick 0 must restore exact initial state and checksum.
    let _ = ledger.rewind_to(0);
    if ledger.tick() != 0
        || ledger.state() != initial.as_slice()
        || !ledger.log().is_empty()
        || ledger.checksum() != snapshots[0].2
    {
        return Err("final rewind_to(0) failed to restore initial state bit-for-bit".to_owned());
    }

    Ok(())
}

/// Runs deterministic `CausalLedger` rewind/fork/telescoping and
/// `TimeCrystalTimeline` checkpoint rewind/fork checks.
#[must_use]
pub fn verify_causal_ledger_rewind_fork_oracle() -> ErisOracleCheckResult {
    let mut cases = 0usize;
    let outcome = (|| -> Result<(), String> {
        // 1. 72-slot ledger exercising both low (< 64) bitmask and high (>= 64) Vec paths.
        cases += 1;
        let mut initial = vec![0_i64; 72];
        initial[0] = 1_000;
        initial[1] = -500;
        initial[63] = i64::MAX / 4;
        initial[64] = i64::MIN / 4;
        initial[70] = 42;
        let ops = [
            CausalLedgerOp::Apply {
                cause_id: 10,
                slot: 0,
                kind: 1,
                after: 1_250,
            },
            CausalLedgerOp::Apply {
                cause_id: 20,
                slot: 64,
                kind: 2,
                after: 0,
            },
            CausalLedgerOp::Apply {
                cause_id: 10,
                slot: 70,
                kind: 3,
                after: i64::MAX / 8,
            },
            CausalLedgerOp::Apply {
                cause_id: 99,
                slot: 999,
                kind: 4,
                after: 123,
            },
            CausalLedgerOp::DiffCheck {
                from_tick: 0,
                mid_tick: 2,
                to_tick: 3,
            },
            CausalLedgerOp::ForkAndMutate {
                target_tick: 2,
                cause_id: 77,
                slot: 70,
                kind: 5,
                after: -999,
            },
            CausalLedgerOp::Apply {
                cause_id: 30,
                slot: 63,
                kind: 1,
                after: -100,
            },
            CausalLedgerOp::DiffCheck {
                from_tick: 1,
                mid_tick: 3,
                to_tick: 4,
            },
            CausalLedgerOp::Rewind { target_tick: 2 },
            CausalLedgerOp::Apply {
                cause_id: 40,
                slot: 65,
                kind: 2,
                after: 777,
            },
            CausalLedgerOp::DiffCheck {
                from_tick: 0,
                mid_tick: 1,
                to_tick: 3,
            },
            CausalLedgerOp::Rewind { target_tick: 99 },
        ];
        check_causal_ledger_sequence(initial, &ops)?;

        // 2. TimeCrystalTimeline checkpoint rewind & fork bit-exactness.
        cases += 1;
        let city = TimeCrystalCity::metropolis(6, 300);
        let schedule = EventSchedule::from_events(&[RareEvent {
            day: 5,
            kind: RareEventKind::Shortage { units: 80 },
        }]);
        let mut tl = TimeCrystalTimeline::new(city);
        let sum_0 = tl.checksum();
        tl.step_days(10, &schedule);
        let cp1 = tl.checkpoint();
        let sum_1 = tl.checksum();
        tl.apply_shock(CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 50_000,
        });
        tl.step_days(15, &schedule);
        let sum_2 = tl.checksum();
        if sum_2 == sum_1 {
            return Err("TimeCrystalTimeline checksum did not change after shock+step".to_owned());
        }
        let Some(mut fork) = tl.fork_at_checkpoint(cp1) else {
            return Err("fork_at_checkpoint(cp1) returned None".to_owned());
        };
        if fork.checksum() != sum_1 || tl.fork_at_checkpoint(999).is_some() {
            return Err("TimeCrystalTimeline fork_at_checkpoint mismatch".to_owned());
        }
        fork.apply_shock(CounterfactualShock::CitywideRationShock { units_lost: 500 });
        if tl.checksum() != sum_2 {
            return Err("mutating timeline fork perturbed parent timeline".to_owned());
        }
        if !tl.rewind_to_checkpoint(cp1) || tl.checksum() != sum_1 {
            return Err("rewind_to_checkpoint(cp1) failed bit-exact restoration".to_owned());
        }
        if !tl.rewind_to_checkpoint(0) || tl.checksum() != sum_0 || tl.rewind_to_checkpoint(5) {
            return Err("rewind_to_checkpoint(0) failed bit-exact restoration".to_owned());
        }

        Ok(())
    })();
    ErisOracleCheckResult::from_outcome("causal_ledger_rewind_fork", cases, outcome)
}

// ============================================================================
// Pillar 3: 3-Way Cross-Crate Acoustic Differential Oracle
// ============================================================================

/// Verifies exact 3-way acoustic projection parity across:
/// - `foreplay_eris::society::CrowdAcousticProfile`
/// - `foreplay_audio::CrowdMoodHistogram` (`society_runtime::profile_to_crowd_histogram`)
/// - `foreplay_persona::society_face_bridge::SocietyCrowdProfile`
///   (`acoustic_profile_to_crowd_mood`, `SocietyCrowdProfile::sanitized`,
///   and `evaluate_society_persona_cue`)
///
/// Guarantees strictly finite, bounded, non-negative-zero outputs across calm,
/// crisis, and hostile `NaN`/`±inf`/`-0.0` profiles, plus finite `CrowdMurmurBed`
/// stereo rendering.
pub fn check_three_way_acoustic_parity(raw_profile: CrowdAcousticProfile) -> Result<(), String> {
    if size_of::<CrowdAcousticProfile>() != 32
        || size_of::<SocietyCrowdProfile>() != 32
        || size_of::<DualCultureField>() != 32
        || size_of::<SocietyDualCulture>() != 32
        || size_of::<PersonaTraits>() != 8
        || size_of::<SocietyTraitProfile>() != 8
        || size_of::<AcousticBroadcast>() != 120
    {
        return Err("cross-crate acoustic/culture POD size invariant drifted".to_owned());
    }

    let audio_hist: CrowdMoodHistogram = profile_to_crowd_histogram(raw_profile);
    let persona_raw: SocietyCrowdProfile = eris_profile_to_persona(raw_profile);
    let persona_san: SocietyCrowdProfile = persona_raw.sanitized();
    let persona_mood: CrowdMoodSample = acoustic_profile_to_crowd_mood(&persona_raw);
    let audio_direct_san: CrowdMoodHistogram = CrowdMoodHistogram {
        total_people: raw_profile.total_people,
        happy: raw_profile.happy,
        angry: raw_profile.angry,
        panic: raw_profile.panic,
        mourn: raw_profile.mourn,
        density: raw_profile.density,
        distance_m: raw_profile.distance_m,
    }
    .sanitize();

    if audio_hist.total_people != raw_profile.total_people
        || persona_san.total_people != raw_profile.total_people
        || persona_mood.total_people != raw_profile.total_people
    {
        return Err("total_people diverged across Eris/Audio/Persona acoustic structs".to_owned());
    }

    // 1. Strict finiteness, bounds, and zero `-0.0` check on both bridge outputs.
    for (name, v) in [
        ("audio_hist.happy", audio_hist.happy),
        ("audio_hist.angry", audio_hist.angry),
        ("audio_hist.panic", audio_hist.panic),
        ("audio_hist.mourn", audio_hist.mourn),
        ("audio_hist.density", audio_hist.density),
        ("persona_mood.happy", persona_mood.happy),
        ("persona_mood.angry", persona_mood.angry),
        ("persona_mood.panic", persona_mood.panic),
        ("persona_mood.mourn", persona_mood.mourn),
        ("persona_san.density", persona_san.density),
    ] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) || is_negative_zero(v) {
            return Err(format!(
                "{name} failed unit-interval/non-neg-zero check: {v:?}"
            ));
        }
    }
    for (name, d) in [
        ("audio_hist.distance_m", audio_hist.distance_m),
        ("persona_san.distance_m", persona_san.distance_m),
    ] {
        if !d.is_finite() || !(0.0..=2_000.0).contains(&d) || is_negative_zero(d) {
            return Err(format!("{name} failed distance bounds check: {d:?}"));
        }
    }
    if !persona_san.ambient_db_spl.is_finite()
        || !(DEFAULT_AMBIENT_DB..=82.0).contains(&persona_san.ambient_db_spl)
    {
        return Err(format!(
            "persona_san.ambient_db_spl out of bounds: {}",
            persona_san.ambient_db_spl
        ));
    }

    // 2. Exact bit-for-bit parity between `profile_to_crowd_histogram` (Audio)
    //    and `SocietyCrowdProfile::sanitized` / `acoustic_profile_to_crowd_mood` (Persona).
    if audio_hist.happy.to_bits() != persona_mood.happy.to_bits()
        || audio_hist.angry.to_bits() != persona_mood.angry.to_bits()
        || audio_hist.panic.to_bits() != persona_mood.panic.to_bits()
        || audio_hist.mourn.to_bits() != persona_mood.mourn.to_bits()
        || audio_hist.happy.to_bits() != persona_san.happy.to_bits()
        || audio_hist.angry.to_bits() != persona_san.angry.to_bits()
        || audio_hist.panic.to_bits() != persona_san.panic.to_bits()
        || audio_hist.mourn.to_bits() != persona_san.mourn.to_bits()
        || audio_hist.density.to_bits() != persona_san.density.to_bits()
        || audio_hist.distance_m.to_bits() != persona_san.distance_m.to_bits()
    {
        return Err(format!(
            "3-way bit mismatch: audio={audio_hist:?}, persona_mood={persona_mood:?}, persona_san={persona_san:?}"
        ));
    }

    // 3. Numeric parity with `CrowdMoodHistogram::sanitize`.
    if normalize_zero(audio_direct_san.happy).to_bits() != audio_hist.happy.to_bits()
        || normalize_zero(audio_direct_san.angry).to_bits() != audio_hist.angry.to_bits()
        || normalize_zero(audio_direct_san.panic).to_bits() != audio_hist.panic.to_bits()
        || normalize_zero(audio_direct_san.mourn).to_bits() != audio_hist.mourn.to_bits()
        || normalize_zero(audio_direct_san.density).to_bits() != audio_hist.density.to_bits()
        || normalize_zero(audio_direct_san.distance_m).to_bits() != audio_hist.distance_m.to_bits()
    {
        return Err(format!(
            "CrowdMoodHistogram::sanitize diverged from profile_to_crowd_histogram: direct={audio_direct_san:?}, via_runtime={audio_hist:?}"
        ));
    }

    // 4. Live audio DSP synthesis stays finite and bounded.
    let mut bed = CrowdMurmurBed::new(48_000.0);
    bed.set_histogram(audio_hist);
    let mut frames = [[0.0_f32; 2]; 64];
    bed.render_stereo(&mut frames);
    for (idx, frame) in frames.iter().enumerate() {
        if !frame[0].is_finite()
            || !frame[1].is_finite()
            || frame[0].abs() > 1.5
            || frame[1].abs() > 1.5
        {
            return Err(format!(
                "CrowdMurmurBed emitted hostile sample at frame {idx}: {frame:?}"
            ));
        }
    }

    // 5. Live Persona facial/physiological cue evaluation stays strictly finite and non-`-0.0`.
    let traits = SocietyTraitProfile::from_resident(17, 0);
    let cue =
        evaluate_society_persona_cue(&SocietyDualCulture::default(), &persona_raw, traits, None);
    for (name, val) in [
        ("culture_affinity", cue.culture_affinity),
        ("vitals.heart_bpm", cue.vitals.heart_bpm),
        ("vitals.breath_depth", cue.vitals.breath_depth),
        ("vitals.breath_rate", cue.vitals.breath_rate),
        ("vitals.fatigue_mean", cue.vitals.fatigue_mean),
        ("vitals.fear", cue.vitals.fear),
        ("vitals.arousal", cue.vitals.arousal),
        ("vitals.core_temp_c", cue.vitals.core_temp_c),
        ("vitals.flush", cue.vitals.flush),
        ("vitals.sweat", cue.vitals.sweat),
        ("vitals.sp_o2", cue.vitals.sp_o2),
        ("skin.adrenaline", cue.skin.adrenaline),
        ("skin.exertion_sweat", cue.skin.exertion_sweat),
        ("skin.blush_intensity", cue.skin.blush_intensity),
        ("skin.pupil_dilation", cue.skin.pupil_dilation),
        ("gait_urgency", cue.gait_urgency),
    ] {
        if !val.is_finite() || is_negative_zero(val) {
            return Err(format!(
                "SocietyPersonaCue.{name} failed finiteness/non-neg-zero invariant: {val:?}"
            ));
        }
    }

    Ok(())
}

/// Runs the deterministic 3-way cross-crate acoustic differential oracle across
/// calm, crisis, hostile `NaN`/`±inf`/`-0.0`, inverse-square physics, and
/// `DualCultureField` ↔ `SocietyDualCulture` parity.
#[must_use]
pub fn verify_three_way_acoustic_differential_oracle() -> ErisOracleCheckResult {
    let mut cases = 0usize;
    let outcome = (|| -> Result<(), String> {
        // 1. Live calm vs crisis scenario through `SocietyRuntime`.
        cases += 1;
        let mut rt =
            SocietyRuntime::new(12, 3, SupplyLedger::new(100_000, 50_000, 80_000, 400), 42);
        let _ = rt.seed_commuters(18);
        let calm_prof = rt.acoustic_profile(0, 600, 12.0);
        check_three_way_acoustic_parity(calm_prof)?;
        let mut calm_frames = [[0.0_f32; 2]; 128];
        let calm_rms = rt.render_crowd_murmur(0, 600, 12.0, &mut calm_frames);

        let _ = rt.report_incident(HostIncident::Crash {
            edge: 0,
            driver: 1,
            severity_u8: 5,
        });
        let _ = rt.report_incident(HostIncident::Fire {
            edge: 3,
            severity_u8: 5,
        });
        let _ = rt.report_incident(HostIncident::SupplyShortage {
            town: 0,
            depot_edge: 0,
            deficit_units: 200,
        });
        let crisis_prof = rt.acoustic_profile(0, 600, 12.0);
        check_three_way_acoustic_parity(crisis_prof)?;
        let mut crisis_frames = [[0.0_f32; 2]; 128];
        let crisis_rms = rt.render_crowd_murmur(0, 600, 12.0, &mut crisis_frames);

        if !crisis_prof.ambient_db_spl.is_finite()
            || !calm_prof.ambient_db_spl.is_finite()
            || crisis_prof.ambient_db_spl <= calm_prof.ambient_db_spl
            || !crisis_prof.panic.is_finite()
            || !calm_prof.panic.is_finite()
            || crisis_prof.panic <= calm_prof.panic
            || !crisis_prof.angry.is_finite()
            || !calm_prof.angry.is_finite()
            || crisis_prof.angry < calm_prof.angry
            || !calm_rms.is_finite()
            || !crisis_rms.is_finite()
        {
            return Err(format!(
                "crisis did not raise acoustic stress cleanly: calm={calm_prof:?} (rms={calm_rms}), crisis={crisis_prof:?} (rms={crisis_rms})"
            ));
        }

        let calm_cue = evaluate_society_persona_cue(
            &SocietyDualCulture::default(),
            &eris_profile_to_persona(calm_prof),
            SocietyTraitProfile::from_resident(1, 0),
            None,
        );
        let crisis_dual = SocietyDualCulture {
            channels: rt.state().town_dual_culture(0).channels,
        };
        let crisis_cue = evaluate_society_persona_cue(
            &crisis_dual,
            &eris_profile_to_persona(crisis_prof),
            SocietyTraitProfile::from_resident(1, 0),
            None,
        );
        if !crisis_cue.vitals.heart_bpm.is_finite()
            || !calm_cue.vitals.heart_bpm.is_finite()
            || crisis_cue.vitals.heart_bpm <= calm_cue.vitals.heart_bpm
            || !crisis_cue.gait_urgency.is_finite()
            || !calm_cue.gait_urgency.is_finite()
            || crisis_cue.gait_urgency <= calm_cue.gait_urgency
        {
            return Err(format!(
                "Persona cue did not escalate from calm to crisis: calm={calm_cue:?}, crisis={crisis_cue:?}"
            ));
        }

        // 2. Hostile `NaN` / `±inf` / `-0.0` / out-of-range profiles (direct and via town_crowd_acoustic_profile).
        let hostile_profiles = [
            CrowdAcousticProfile {
                total_people: 0,
                happy: f32::NAN,
                angry: f32::INFINITY,
                panic: f32::NEG_INFINITY,
                mourn: -0.0,
                density: -5.0,
                distance_m: f32::NAN,
                ambient_db_spl: f32::NAN,
            },
            CrowdAcousticProfile {
                total_people: 5_000,
                happy: -0.0,
                angry: -0.0,
                panic: -0.0,
                mourn: -0.0,
                density: -0.0,
                distance_m: -0.0,
                ambient_db_spl: -0.0,
            },
            CrowdAcousticProfile {
                total_people: u32::MAX,
                happy: 42.0,
                angry: f32::MAX,
                panic: f32::MIN,
                mourn: 1.5,
                density: f32::INFINITY,
                distance_m: f32::NEG_INFINITY,
                ambient_db_spl: 999.0,
            },
            town_crowd_acoustic_profile(
                &DualCultureField {
                    channels: [
                        f32::NAN,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        -0.0,
                        f32::NEG_INFINITY,
                        f32::NAN,
                        f32::INFINITY,
                        f32::NAN,
                    ],
                },
                f32::NAN,
                u32::MAX,
                10_000,
                f32::NAN,
            ),
        ];
        for prof in hostile_profiles {
            cases += 1;
            check_three_way_acoustic_parity(prof)?;
        }

        // 3. Inverse-square acoustic physics parity (Eris vs Persona) across calm, occluded, and hostile floats.
        let physics_cases = [
            (WHISPER_DB_SPL, 1.0, false, DEFAULT_AMBIENT_DB),
            (CONVERSATION_DB_SPL, 12.5, false, 46.0),
            (SHOUT_DB_SPL, 35.0, true, 65.0),
            (SUNG_DB_SPL, 0.0, false, 50.0),
            (SHOUT_DB_SPL, -0.0, true, DEFAULT_AMBIENT_DB),
            (f32::NAN, 10.0, false, DEFAULT_AMBIENT_DB),
            (SHOUT_DB_SPL, f32::INFINITY, false, DEFAULT_AMBIENT_DB),
            (SHOUT_DB_SPL, 10.0, false, f32::NEG_INFINITY),
        ];
        for (src_db, dist, occ, amb) in physics_cases {
            cases += 1;
            let snr_e = db_at_distance(src_db, dist, occ, amb);
            let snr_p = acoustic_db_at_distance(src_db, dist, occ, amb);
            let aud_e = audibility(src_db, dist, occ, amb);
            let aud_p = acoustic_audibility(src_db, dist, occ, amb);
            let rng_e = hearing_range_m(src_db, occ, amb);
            let rng_p = acoustic_hearing_range_m(src_db, occ, amb);
            if normalize_zero(snr_e).to_bits() != normalize_zero(snr_p).to_bits()
                || normalize_zero(aud_e).to_bits() != normalize_zero(aud_p).to_bits()
                || normalize_zero(rng_e).to_bits() != normalize_zero(rng_p).to_bits()
            {
                return Err(format!(
                    "acoustic physics Eris/Persona mismatch for ({src_db},{dist},{occ},{amb}): snr=({snr_e},{snr_p}), aud=({aud_e},{aud_p}), rng=({rng_e},{rng_p})"
                ));
            }
        }

        // 4. DualCultureField (Eris) vs SocietyDualCulture (Persona) trait-eval parity.
        let dual_cases = [
            [0.6, 0.25, 0.15, 0.3, -0.35, 0.4, 0.9, 0.3],
            [
                f32::NAN,
                0.5,
                f32::INFINITY,
                -0.0,
                f32::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
            ],
        ];
        for channels in dual_cases {
            cases += 1;
            let eris_dual = DualCultureField { channels };
            let persona_dual = SocietyDualCulture { channels };
            for id in 0..16_u32 {
                let te = PersonaTraits::from_resident(id, 2);
                let tp = SocietyTraitProfile::from_resident(id, 2);
                if te.skepticism != tp.skepticism
                    || te.social != tp.social
                    || te.status != tp.status
                    || te.impulsive != tp.impulsive
                    || te.salt != tp.salt
                {
                    return Err(format!(
                        "PersonaTraits/SocietyTraitProfile hash drift for id={id}"
                    ));
                }
                let ve = eris_dual.eval_traits(te);
                let vp = persona_dual.eval_traits(tp);
                if !ve.is_finite()
                    || !vp.is_finite()
                    || is_negative_zero(vp)
                    || normalize_zero(ve).to_bits() != vp.to_bits()
                {
                    return Err(format!(
                        "DualCultureField/SocietyDualCulture eval_traits mismatch for id={id}: eris={ve}, persona={vp}"
                    ));
                }
            }
        }

        Ok(())
    })();
    ErisOracleCheckResult::from_outcome("three_way_acoustic_differential", cases, outcome)
}

// ============================================================================
// Pillar 4: 28-Symbol C-ABI v3.1 Hostile Boundary Oracle
// ============================================================================

/// Exercises a randomized C-ABI v3.1 boundary case: hostile `dt_seconds`
/// rejection, OOB/in-bounds incident reporting, mixed `step_seconds(1800.0)` +
/// `step_hour_v2()` parity, and unaligned `0xA5` guard-byte forecast verification.
pub fn check_c_abi_v3_1_fuzz_case(case: &CAbiFuzzCase) -> Result<(), String> {
    let edges = case.edges.clamp(1, 32);
    let towns = case.towns.min(16);
    let effective_towns = towns.max(1);

    let mut raw_a: *mut ErisCityCartridge = ptr::null_mut();
    let mut raw_b: *mut ErisCityCartridge = ptr::null_mut();
    // SAFETY: `raw_a` and `raw_b` are valid writable stack pointers; handles are
    // wrapped in `OwnedCartridge` immediately for guaranteed cleanup.
    let (rc_a, rc_b) = unsafe {
        (
            eris_cartridge_create_v2(edges, towns, 100_000, 50_000, 80_000, 500, &mut raw_a),
            eris_cartridge_create_v2(edges, towns, 100_000, 50_000, 80_000, 500, &mut raw_b),
        )
    };
    if rc_a != ERIS_OK || rc_b != ERIS_OK {
        return Err(format!(
            "create_v2 failed for edges={edges}, towns={towns}: ({rc_a}, {rc_b})"
        ));
    }
    let mut cart_a = OwnedCartridge::from_raw(raw_a)?;
    let mut cart_b = OwnedCartridge::from_raw(raw_b)?;

    // Hostile `dt_seconds` rejection & `±0.0` no-op check (without advancing time).
    if !case.hostile_dt_seconds.is_finite()
        || case.hostile_dt_seconds < 0.0
        || case.hostile_dt_seconds > C_ABI_MAX_STEP_SECONDS
    {
        // SAFETY: `cart_a` holds a live exclusively owned cartridge handle.
        let rc =
            unsafe { eris_cartridge_step_seconds(cart_a.as_mut_ptr(), case.hostile_dt_seconds) };
        if rc != ERIS_ERR_INVALID_VALUE {
            return Err(format!(
                "step_seconds({}) returned {rc}, expected ERIS_ERR_INVALID_VALUE",
                case.hostile_dt_seconds
            ));
        }
    } else if case.hostile_dt_seconds == 0.0 {
        let mut before = 0_u64;
        let mut after = 0_u64;
        // SAFETY: `cart_a` holds a live exclusively owned cartridge handle; out pointers are stack locals.
        let ok = unsafe {
            eris_cartridge_checksum_v2(cart_a.as_const_ptr(), &mut before) == ERIS_OK
                && eris_cartridge_step_seconds(cart_a.as_mut_ptr(), case.hostile_dt_seconds)
                    == ERIS_OK
                && eris_cartridge_checksum_v2(cart_a.as_const_ptr(), &mut after) == ERIS_OK
        };
        if !ok || before != after {
            return Err("step_seconds(±0.0) failed or mutated checksum".to_owned());
        }
    }

    // Report crash on `case.crash_edge` (tests both OOB rejection and valid mutation).
    let mut inc_a = 99_u32;
    let mut inc_b = 99_u32;
    // SAFETY: `cart_a` and `cart_b` are live uniquely owned handles; `inc_a`/`inc_b` are stack locals.
    let (crash_rc_a, crash_rc_b) = unsafe {
        (
            eris_cartridge_report_crash_v2(
                cart_a.as_mut_ptr(),
                case.crash_edge,
                7,
                case.severity,
                &mut inc_a,
            ),
            eris_cartridge_report_crash_v2(
                cart_b.as_mut_ptr(),
                case.crash_edge,
                7,
                case.severity,
                &mut inc_b,
            ),
        )
    };
    if case.crash_edge >= edges {
        if crash_rc_a != ERIS_ERR_OOB_EDGE
            || crash_rc_b != ERIS_ERR_OOB_EDGE
            || inc_a != 0
            || inc_b != 0
        {
            return Err(format!(
                "OOB crash edge {} (edges={edges}) returned ({crash_rc_a},{crash_rc_b}), ids=({inc_a},{inc_b})",
                case.crash_edge
            ));
        }
    } else if crash_rc_a != ERIS_OK || crash_rc_b != ERIS_OK || inc_a == 0 || inc_a != inc_b {
        return Err(format!(
            "valid crash edge {} failed: ({crash_rc_a},{crash_rc_b}), ids=({inc_a},{inc_b})",
            case.crash_edge
        ));
    }

    // Mixed `step_seconds(1800.0) + step_hour_v2() + step_seconds(1800.0)` == `2 * step_hour_v2()`.
    let mut sum_a = 0_u64;
    let mut sum_b = 0_u64;
    let mut delta_a = 99_i64;
    let mut oob_barge = 99_u32;
    // SAFETY: `cart_a` and `cart_b` are live uniquely owned handles; all out pointers are valid stack locals.
    unsafe {
        if eris_cartridge_step_seconds(cart_a.as_mut_ptr(), 1_800.0) != ERIS_OK
            || eris_cartridge_step_hour_v2(cart_a.as_mut_ptr()) != ERIS_OK
            || eris_cartridge_step_seconds(cart_a.as_mut_ptr(), 1_800.0) != ERIS_OK
            || eris_cartridge_step_hour_v2(cart_b.as_mut_ptr()) != ERIS_OK
            || eris_cartridge_step_hour_v2(cart_b.as_mut_ptr()) != ERIS_OK
            || eris_cartridge_checksum_v2(cart_a.as_const_ptr(), &mut sum_a) != ERIS_OK
            || eris_cartridge_checksum_v2(cart_b.as_const_ptr(), &mut sum_b) != ERIS_OK
            || eris_cartridge_ledger_delta_cents(cart_a.as_const_ptr(), &mut delta_a) != ERIS_OK
        {
            return Err("mixed step_seconds/step_hour_v2 call failed".to_owned());
        }
        if eris_cartridge_barge_in_count(cart_a.as_const_ptr(), effective_towns, &mut oob_barge)
            != ERIS_ERR_INVALID_TOWN
        {
            return Err(format!(
                "barge_in_count did not reject OOB town {effective_towns}"
            ));
        }
    }
    if sum_a != sum_b || delta_a != 0 {
        return Err(format!(
            "mixed step_seconds(1800)+step_hour_v2+step_seconds(1800) checksum mismatch: a={sum_a:#x}, b={sum_b:#x}, delta={delta_a}"
        ));
    }

    // Bounded Time-Crystal forecast via unaligned `0xA5`-guarded buffer.
    let quarters = case.forecast_quarters.clamp(1, 8);
    let pop = case.pop_per_quarter.min(500);
    let days = case.forecast_days.min(60);
    let mut guard = GuardBuf128([GUARD_BYTE; 128]);
    let res_size = size_of::<ErisForecastResult>();
    // SAFETY: `guard.0` has 128 bytes with 8-byte alignment; offset 3 leaves 125 bytes
    // (>= 72 bytes for `ErisForecastResult`) strictly in bounds for `write_unaligned`/`read_unaligned`.
    let (rc_f, forecast) = unsafe {
        let dst = guard.0.as_mut_ptr().add(3);
        let rc = eris_time_crystal_forecast(
            quarters,
            pop,
            days,
            case.stimulus_per_quarter_cents,
            case.ration_loss_units,
            dst.cast::<ErisForecastResult>(),
        );
        let val: ErisForecastResult = ptr::read_unaligned(dst.cast());
        (rc, val)
    };
    if rc_f != ERIS_OK {
        return Err(format!("eris_time_crystal_forecast failed with {rc_f}"));
    }
    check_guard_bytes(&guard.0, 3, res_size, "fuzz_forecast_unaligned")?;

    if forecast.baseline_cash_drift_cents != 0
        || forecast.fork_cash_drift_cents != 0
        || i128::from(forecast.delta_households_cents) + i128::from(forecast.delta_merchants_cents)
            != 0
        || forecast.quarters != quarters
        || forecast.final_day != days
    {
        return Err(format!("forecast invariant violation: {forecast:?}"));
    }
    Ok(())
}

/// Runs the comprehensive 28-symbol C-ABI v3.1 hostile boundary oracle covering
/// null pointers, invalid edge/town/quarter counts, non-finite/negative/`> 31d`
/// floats, unaligned `0xA5` guard-byte buffers, and mixed `step_seconds(1800.0)`
/// + `step_hour_v2()` bit-exact parity.
#[must_use]
pub fn verify_c_abi_v3_1_hostile_boundary_oracle() -> ErisOracleCheckResult {
    let mut cases = 0usize;
    let outcome = (|| -> Result<(), String> {
        // 1. Frozen status codes and 72-byte `ErisForecastResult` layout.
        cases += 1;
        if ERIS_OK != 0
            || ERIS_ERR_NULL != -1
            || ERIS_ERR_INVALID_EDGES != -2
            || ERIS_ERR_OOB_EDGE != -3
            || ERIS_ERR_INVALID_TOWN != -4
            || ERIS_ERR_BUFFER_TOO_SMALL != -5
            || ERIS_ERR_NOT_FOUND != -6
            || ERIS_ERR_INVALID_VALUE != -7
            || ERIS_ERR_PANIC != -8
            || size_of::<ErisForecastResult>() != 72
        {
            return Err("frozen C-ABI status codes or ErisForecastResult size drifted".to_owned());
        }

        // 2. Invalid allocation bounds on v1 `eris_cartridge_new` (safe fn) and v2 `create_v2`.
        cases += 1;
        if !eris_cartridge_new(0, 1, 0, 0, 0, 0).is_null()
            || !eris_cartridge_new(MAX_CARTRIDGE_EDGES + 1, 1, 0, 0, 0, 0).is_null()
            || !eris_cartridge_new(u32::MAX, 1, 0, 0, 0, 0).is_null()
        {
            return Err("eris_cartridge_new accepted invalid edge counts".to_owned());
        }
        for bad_edges in [0_u32, MAX_CARTRIDGE_EDGES + 1, u32::MAX] {
            let mut sentinel: *mut ErisCityCartridge = ptr::dangling_mut();
            // SAFETY: `sentinel` is a valid writable stack slot; `create_v2` rejects bad_edges and writes null.
            let rc = unsafe { eris_cartridge_create_v2(bad_edges, 2, 0, 0, 0, 0, &mut sentinel) };
            if rc != ERIS_ERR_INVALID_EDGES || !sentinel.is_null() {
                return Err(format!(
                    "create_v2(edges={bad_edges}) returned {rc} or failed to null out_ptr"
                ));
            }
        }

        // 3. Null-pointer firewall across all 28 C-ABI symbols.
        cases += 1;
        let mut out_u32 = 77_u32;
        let mut out_u64 = 77_u64;
        let mut out_i64 = 77_i64;
        let mut out_f32 = 77.0_f32;
        let mut out_len = 77_usize;
        let mut out_buf = [0_u8; 32];
        let mut out_axes = [0_f32; CULTURE_AXES];
        let mut out_dual = [0_f32; DUAL_CULTURE_LANES];
        let sample_8 = [0.2_f32; CULTURE_AXES];
        let sample_5 = [0.2_f32; DUAL_PROFILE_LANES];
        // SAFETY: Every null pointer argument is explicitly guarded by the C-ABI contract;
        // all non-null arguments point to valid initialized stack locals.
        unsafe {
            eris_cartridge_free(ptr::null_mut());
            if eris_cartridge_step_hour(ptr::null_mut()) != 0
                || eris_cartridge_report_crash(ptr::null_mut(), 0, 0, 1) != 0
                || eris_cartridge_checksum(ptr::null()) != 0
                || eris_culture_eval_8(ptr::null(), sample_8.as_ptr()).to_bits()
                    != 0.0_f32.to_bits()
                || eris_culture_eval_8(sample_8.as_ptr(), ptr::null()).to_bits()
                    != 0.0_f32.to_bits()
                || eris_cartridge_create_v2(8, 2, 0, 0, 0, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_step_hour_v2(ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_report_crash_v2(ptr::null_mut(), 0, 0, 1, &mut out_u32)
                    != ERIS_ERR_NULL
                || out_u32 != 0
            {
                return Err(
                    "null-pointer firewall failed in v1/v2 create/step/crash group".to_owned(),
                );
            }
            out_u32 = 77;
            if eris_cartridge_report_road_block(ptr::null_mut(), 0, 1, &mut out_u32)
                != ERIS_ERR_NULL
                || out_u32 != 0
            {
                return Err("null-pointer firewall failed for report_road_block".to_owned());
            }
            out_u32 = 77;
            if eris_cartridge_report_supply_shortage(ptr::null_mut(), 0, 0, 10, &mut out_u32)
                != ERIS_ERR_NULL
                || out_u32 != 0
                || eris_cartridge_apply_reality_check(ptr::null_mut(), 1, 0.5) != ERIS_ERR_NULL
                || eris_cartridge_checksum_v2(ptr::null(), &mut out_u64) != ERIS_ERR_NULL
                || eris_cartridge_edge_count(ptr::null(), &mut out_u32) != ERIS_ERR_NULL
                || eris_cartridge_edge_congestion(ptr::null(), 0, &mut out_f32) != ERIS_ERR_NULL
                || eris_cartridge_delayed_units(ptr::null(), &mut out_u32) != ERIS_ERR_NULL
                || eris_cartridge_ledger_delta_cents(ptr::null(), &mut out_i64) != ERIS_ERR_NULL
                || eris_cartridge_active_meme_count(ptr::null(), 0, &mut out_u32) != ERIS_ERR_NULL
                || eris_cartridge_active_meme_id(ptr::null(), 0, 0, &mut out_u32) != ERIS_ERR_NULL
                || eris_cartridge_active_meme_headline(
                    ptr::null(),
                    0,
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut out_len,
                ) != ERIS_ERR_NULL
                || out_len != 0
                || eris_cartridge_culture_field_for_town(ptr::null(), 0, out_axes.as_mut_ptr())
                    != ERIS_ERR_NULL
                || eris_cartridge_dual_culture_for_town(ptr::null(), 0, out_dual.as_mut_ptr())
                    != ERIS_ERR_NULL
                || eris_dual_culture_eval_5(ptr::null(), sample_5.as_ptr()).to_bits()
                    != 0.0_f32.to_bits()
                || eris_dual_culture_eval_5(sample_5.as_ptr(), ptr::null()).to_bits()
                    != 0.0_f32.to_bits()
                || eris_dual_culture_eval_traits(ptr::null(), 64, 128, 192, 255).to_bits()
                    != 0.0_f32.to_bits()
                || eris_cartridge_town_ambient_db(ptr::null(), 0, 100, 10.0, &mut out_f32)
                    != ERIS_ERR_NULL
                || eris_cartridge_barge_in_count(ptr::null(), 0, &mut out_u32) != ERIS_ERR_NULL
                || eris_cartridge_step_seconds(ptr::null_mut(), 60.0) != ERIS_ERR_NULL
                || eris_time_crystal_forecast(4, 100, 10, 0, 0, ptr::null_mut()) != ERIS_ERR_NULL
            {
                return Err("null-pointer firewall failed in v2/v3/v3.1 readback group".to_owned());
            }
        }

        // 4. Valid handle with null output pointers, OOB edges/towns, hostile floats,
        //    headline probe/buffer-too-small, and reality-check debunking.
        cases += 1;
        let mut raw_ptr: *mut ErisCityCartridge = ptr::null_mut();
        // SAFETY: `raw_ptr` is a valid writable stack local; wrapped in `OwnedCartridge` on next line.
        let rc_create =
            unsafe { eris_cartridge_create_v2(4, 6, 100_000, 50_000, 80_000, 200, &mut raw_ptr) };
        if rc_create != ERIS_OK {
            return Err("create_v2(4, 6) failed".to_owned());
        }
        let mut cart = OwnedCartridge::from_raw(raw_ptr)?;

        // SAFETY: `cart` owns a valid exclusively borrowed handle; all out pointers are either
        // intentionally null (to assert ERIS_ERR_NULL) or valid stack locals.
        unsafe {
            let p = cart.as_mut_ptr();
            let pc = cart.as_const_ptr();

            // Null out-pointers with valid handle.
            if eris_cartridge_checksum_v2(pc, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_edge_count(pc, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_edge_congestion(pc, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_delayed_units(pc, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_ledger_delta_cents(pc, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_active_meme_count(pc, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_active_meme_id(pc, 0, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_culture_field_for_town(pc, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_dual_culture_for_town(pc, 0, ptr::null_mut()) != ERIS_ERR_NULL
                || eris_cartridge_town_ambient_db(pc, 0, 100, 10.0, ptr::null_mut())
                    != ERIS_ERR_NULL
                || eris_cartridge_barge_in_count(pc, 0, ptr::null_mut()) != ERIS_ERR_NULL
            {
                return Err("valid handle failed to reject null output pointer".to_owned());
            }

            // OOB edges and OOB towns.
            if eris_cartridge_report_crash(p, 4, 1, 3) != 0
                || eris_cartridge_report_crash_v2(p, 4, 1, 3, &mut out_u32) != ERIS_ERR_OOB_EDGE
                || eris_cartridge_report_road_block(p, u32::MAX, 3, &mut out_u32)
                    != ERIS_ERR_OOB_EDGE
                || eris_cartridge_report_supply_shortage(p, 0, 4, 10, &mut out_u32)
                    != ERIS_ERR_OOB_EDGE
                || eris_cartridge_report_supply_shortage(p, 6, 0, 10, &mut out_u32)
                    != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_edge_congestion(pc, 4, &mut out_f32) != ERIS_ERR_OOB_EDGE
                || eris_cartridge_active_meme_count(pc, 6, &mut out_u32) != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_active_meme_id(pc, 6, 0, &mut out_u32) != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_active_meme_id(pc, 5, 0, &mut out_u32) != ERIS_ERR_NOT_FOUND
                || eris_cartridge_active_meme_headline(
                    pc,
                    6,
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut out_len,
                ) != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_active_meme_headline(
                    pc,
                    5,
                    0,
                    out_buf.as_mut_ptr(),
                    out_buf.len(),
                    &mut out_len,
                ) != ERIS_ERR_NOT_FOUND
                || eris_cartridge_culture_field_for_town(pc, 6, out_axes.as_mut_ptr())
                    != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_dual_culture_for_town(pc, 6, out_dual.as_mut_ptr())
                    != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_town_ambient_db(pc, 6, 100, 10.0, &mut out_f32)
                    != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_barge_in_count(pc, 6, &mut out_u32) != ERIS_ERR_INVALID_TOWN
                || eris_cartridge_apply_reality_check(p, 999_999, 0.5) != ERIS_ERR_NOT_FOUND
            {
                return Err("OOB edge/town/not-found boundary check failed".to_owned());
            }

            // Hostile non-finite / negative / > 31d floats.
            for bad in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.001_f32,
                -3_600.0_f32,
                C_ABI_MAX_STEP_SECONDS + 1.0,
                f32::MAX,
            ] {
                if eris_cartridge_step_seconds(p, bad) != ERIS_ERR_INVALID_VALUE {
                    return Err(format!("step_seconds failed to reject hostile dt={bad}"));
                }
            }
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                if eris_cartridge_apply_reality_check(p, 1, bad) != ERIS_ERR_INVALID_VALUE
                    || eris_cartridge_town_ambient_db(pc, 0, 100, bad, &mut out_f32)
                        != ERIS_ERR_INVALID_VALUE
                {
                    return Err(format!("failed to reject non-finite float {bad}"));
                }
            }

            // `0.0` and `-0.0` step_seconds are exact checksum-preserving no-ops.
            let mut sum_before = 0_u64;
            let mut sum_after = 0_u64;
            if eris_cartridge_checksum_v2(pc, &mut sum_before) != ERIS_OK
                || eris_cartridge_step_seconds(p, 0.0) != ERIS_OK
                || eris_cartridge_step_seconds(p, -0.0) != ERIS_OK
                || eris_cartridge_checksum_v2(pc, &mut sum_after) != ERIS_OK
                || sum_before != sum_after
            {
                return Err("step_seconds(±0.0) mutated cartridge state".to_owned());
            }

            // Seed real incidents on town 1 (edge 1) and verify headline probing & debunking.
            if eris_cartridge_report_crash_v2(p, 1, 9, 5, &mut out_u32) != ERIS_OK
                || out_u32 == 0
                || eris_cartridge_report_road_block(p, 2, 4, ptr::null_mut()) != ERIS_OK
                || eris_cartridge_report_supply_shortage(p, 1, 1, 45, ptr::null_mut()) != ERIS_OK
            {
                return Err("valid v2 incident reporting failed".to_owned());
            }

            // Probe headline length with `(null, 0)`, too-small buffer, and null buffer with large cap.
            let mut headline_len = 0_usize;
            if eris_cartridge_active_meme_headline(pc, 1, 0, ptr::null_mut(), 0, &mut headline_len)
                != ERIS_ERR_BUFFER_TOO_SMALL
                || headline_len == 0
                || eris_cartridge_active_meme_headline(pc, 1, 0, ptr::null_mut(), 128, &mut out_len)
                    != ERIS_ERR_NULL
                || eris_cartridge_active_meme_headline(
                    pc,
                    1,
                    0,
                    out_buf.as_mut_ptr(),
                    headline_len.saturating_sub(1).min(out_buf.len()),
                    &mut out_len,
                ) != ERIS_ERR_BUFFER_TOO_SMALL
            {
                return Err("active_meme_headline buffer boundary check failed".to_owned());
            }

            // Read full headline and debunk meme #0 -> barge_in count drops by 1.
            let mut full_headline = [0_u8; 96];
            let mut barge_before = 0_u32;
            let mut barge_after = 0_u32;
            let mut meme_id = 0_u32;
            if eris_cartridge_active_meme_headline(
                pc,
                1,
                0,
                full_headline.as_mut_ptr(),
                full_headline.len(),
                &mut out_len,
            ) != ERIS_OK
                || out_len != headline_len
                || std::str::from_utf8(&full_headline[..out_len]).is_err()
                || eris_cartridge_barge_in_count(pc, 1, &mut barge_before) != ERIS_OK
                || barge_before < 2
                || eris_cartridge_active_meme_id(pc, 1, 0, &mut meme_id) != ERIS_OK
                || eris_cartridge_apply_reality_check(p, meme_id, 1.0) != ERIS_OK
                || eris_cartridge_barge_in_count(pc, 1, &mut barge_after) != ERIS_OK
                || barge_after != barge_before - 1
            {
                return Err("headline readback or reality-check debunking check failed".to_owned());
            }
        }

        // 5. `towns == 0` normalization check.
        cases += 1;
        let mut raw_one_town: *mut ErisCityCartridge = ptr::null_mut();
        // SAFETY: `raw_one_town` is a valid stack pointer; immediately owned by `OwnedCartridge`.
        let rc_one = unsafe { eris_cartridge_create_v2(4, 0, 0, 0, 0, 0, &mut raw_one_town) };
        if rc_one != ERIS_OK {
            return Err("create_v2(4, 0) failed".to_owned());
        }
        let one_town = OwnedCartridge::from_raw(raw_one_town)?;
        // SAFETY: `one_town` holds a valid cartridge handle; `out_u32` is a valid stack local.
        unsafe {
            if eris_cartridge_active_meme_count(one_town.as_const_ptr(), 0, &mut out_u32) != ERIS_OK
                || eris_cartridge_active_meme_count(one_town.as_const_ptr(), 1, &mut out_u32)
                    != ERIS_ERR_INVALID_TOWN
            {
                return Err("towns == 0 normalization failed".to_owned());
            }
        }

        // 6. `eris_time_crystal_forecast` invalid quarters bounds (`0`, `MAX + 1`, `u32::MAX`).
        cases += 1;
        let mut forecast = ErisForecastResult::default();
        for bad_q in [0_u32, MAX_FORECAST_QUARTERS + 1, u32::MAX] {
            // SAFETY: `forecast` is a valid stack local; invalid `quarters` returns ERIS_ERR_INVALID_VALUE.
            let rc = unsafe { eris_time_crystal_forecast(bad_q, 100, 10, 0, 0, &mut forecast) };
            if rc != ERIS_ERR_INVALID_VALUE {
                return Err(format!(
                    "eris_time_crystal_forecast(quarters={bad_q}) returned {rc}, expected ERIS_ERR_INVALID_VALUE"
                ));
            }
        }

        // 7. Unaligned `0xA5` guard-byte integrity across pointer, scalar, vector, headline, and forecast writes
        //    plus unaligned overlapping reads for `culture_eval_8` / `dual_culture_eval_5` / `eval_traits`.
        cases += 1;
        let mut create_guard = GuardBuf64([GUARD_BYTE; 64]);
        let ptr_size = size_of::<*mut ErisCityCartridge>();
        // SAFETY: `create_guard.0` has 64 bytes; offset 1 leaves 63 bytes >= ptr_size.
        let mut unaligned_cart = unsafe {
            let dst = create_guard.0.as_mut_ptr().add(1);
            if eris_cartridge_create_v2(8, 4, 100_000, 50_000, 80_000, 300, dst.cast()) != ERIS_OK {
                return Err("unaligned create_v2 failed".to_owned());
            }
            let raw: *mut ErisCityCartridge = ptr::read_unaligned(dst.cast());
            OwnedCartridge::from_raw(raw)?
        };
        check_guard_bytes(&create_guard.0, 1, ptr_size, "unaligned_create_v2")?;

        struct UnalignedReadback {
            checksum: u64,
            edges: u32,
            congestion: f32,
            delayed: u32,
            delta: i64,
            meme_count: u32,
            meme_id: u32,
            headline_len: usize,
            culture_field: [f32; CULTURE_AXES],
            dual_culture: [f32; DUAL_CULTURE_LANES],
            ambient_db: f32,
            barge_in: u32,
            forecast: ErisForecastResult,
        }

        let mut aligned_checksum = 0_u64;
        let mut aligned_edges = 0_u32;
        let mut aligned_cong = 0_f32;
        let mut aligned_delayed = 0_u32;
        let mut aligned_delta = 0_i64;
        let mut aligned_mcount = 0_u32;
        let mut aligned_mid = 0_u32;
        let mut aligned_hlen = 0_usize;
        let mut aligned_hbuf = [0_u8; 96];
        let mut aligned_cf = [0_f32; CULTURE_AXES];
        let mut aligned_df = [0_f32; DUAL_CULTURE_LANES];
        let mut aligned_db = 0_f32;
        let mut aligned_barge = 0_u32;

        let mut g_sum = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_edges = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_cong = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_delayed = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_delta = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_mcount = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_mid = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_hlen = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_hbuf = GuardBuf128([GUARD_BYTE; 128]);
        let mut g_cf = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_df = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_db = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_barge = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_forecast = GuardBuf128([GUARD_BYTE; 128]);

        // SAFETY: `unaligned_cart` is live and uniquely owned; every `GuardBuf64` (64 B) and
        // `GuardBuf128` (128 B) is 8-byte aligned at offset 0 so offsets 1 and 3 leave ample
        // writable bytes strictly in bounds and disjoint from the cartridge.
        let readback = unsafe {
            let p = unaligned_cart.as_mut_ptr();
            let pc = unaligned_cart.as_const_ptr();
            if eris_cartridge_report_crash_v2(p, 1, 11, 5, ptr::null_mut()) != ERIS_OK
                || eris_cartridge_report_supply_shortage(p, 1, 1, 60, ptr::null_mut()) != ERIS_OK
            {
                return Err("unaligned guard test incident seeding failed".to_owned());
            }

            if eris_cartridge_checksum_v2(pc, &mut aligned_checksum) != ERIS_OK
                || eris_cartridge_edge_count(pc, &mut aligned_edges) != ERIS_OK
                || eris_cartridge_edge_congestion(pc, 1, &mut aligned_cong) != ERIS_OK
                || eris_cartridge_delayed_units(pc, &mut aligned_delayed) != ERIS_OK
                || eris_cartridge_ledger_delta_cents(pc, &mut aligned_delta) != ERIS_OK
                || eris_cartridge_active_meme_count(pc, 1, &mut aligned_mcount) != ERIS_OK
                || eris_cartridge_active_meme_id(pc, 1, 0, &mut aligned_mid) != ERIS_OK
                || eris_cartridge_active_meme_headline(
                    pc,
                    1,
                    0,
                    aligned_hbuf.as_mut_ptr(),
                    aligned_hbuf.len(),
                    &mut aligned_hlen,
                ) != ERIS_OK
                || eris_cartridge_culture_field_for_town(pc, 1, aligned_cf.as_mut_ptr()) != ERIS_OK
                || eris_cartridge_dual_culture_for_town(pc, 1, aligned_df.as_mut_ptr()) != ERIS_OK
                || eris_cartridge_town_ambient_db(pc, 1, 400, 10.0, &mut aligned_db) != ERIS_OK
                || eris_cartridge_barge_in_count(pc, 1, &mut aligned_barge) != ERIS_OK
            {
                return Err("aligned readback failed during guard-byte oracle".to_owned());
            }

            let sum_p = g_sum.0.as_mut_ptr().add(3);
            let edges_p = g_edges.0.as_mut_ptr().add(1);
            let cong_p = g_cong.0.as_mut_ptr().add(1);
            let delayed_p = g_delayed.0.as_mut_ptr().add(3);
            let delta_p = g_delta.0.as_mut_ptr().add(1);
            let mcount_p = g_mcount.0.as_mut_ptr().add(3);
            let mid_p = g_mid.0.as_mut_ptr().add(1);
            let hlen_p = g_hlen.0.as_mut_ptr().add(3);
            let hbuf_p = g_hbuf.0.as_mut_ptr().add(1);
            let cf_p = g_cf.0.as_mut_ptr().add(1);
            let df_p = g_df.0.as_mut_ptr().add(3);
            let db_p = g_db.0.as_mut_ptr().add(1);
            let barge_p = g_barge.0.as_mut_ptr().add(3);
            let forecast_p = g_forecast.0.as_mut_ptr().add(3);

            if (sum_p as usize) % align_of::<u64>() != 3
                || (df_p as usize) % align_of::<f32>() != 3
                || (forecast_p as usize) % align_of::<ErisForecastResult>() != 3
            {
                return Err("expected genuinely misaligned scratch pointers".to_owned());
            }

            if eris_cartridge_checksum_v2(pc, sum_p.cast()) != ERIS_OK
                || eris_cartridge_edge_count(pc, edges_p.cast()) != ERIS_OK
                || eris_cartridge_edge_congestion(pc, 1, cong_p.cast()) != ERIS_OK
                || eris_cartridge_delayed_units(pc, delayed_p.cast()) != ERIS_OK
                || eris_cartridge_ledger_delta_cents(pc, delta_p.cast()) != ERIS_OK
                || eris_cartridge_active_meme_count(pc, 1, mcount_p.cast()) != ERIS_OK
                || eris_cartridge_active_meme_id(pc, 1, 0, mid_p.cast()) != ERIS_OK
                || eris_cartridge_active_meme_headline(pc, 1, 0, hbuf_p, 96, hlen_p.cast())
                    != ERIS_OK
                || eris_cartridge_culture_field_for_town(pc, 1, cf_p.cast()) != ERIS_OK
                || eris_cartridge_dual_culture_for_town(pc, 1, df_p.cast()) != ERIS_OK
                || eris_cartridge_town_ambient_db(pc, 1, 400, 10.0, db_p.cast()) != ERIS_OK
                || eris_cartridge_barge_in_count(pc, 1, barge_p.cast()) != ERIS_OK
                || eris_time_crystal_forecast(6, 200, 20, 15_000, 300, forecast_p.cast()) != ERIS_OK
            {
                return Err("unaligned C-ABI write returned error".to_owned());
            }

            UnalignedReadback {
                checksum: ptr::read_unaligned(sum_p.cast::<u64>()),
                edges: ptr::read_unaligned(edges_p.cast::<u32>()),
                congestion: ptr::read_unaligned(cong_p.cast::<f32>()),
                delayed: ptr::read_unaligned(delayed_p.cast::<u32>()),
                delta: ptr::read_unaligned(delta_p.cast::<i64>()),
                meme_count: ptr::read_unaligned(mcount_p.cast::<u32>()),
                meme_id: ptr::read_unaligned(mid_p.cast::<u32>()),
                headline_len: ptr::read_unaligned(hlen_p.cast::<usize>()),
                culture_field: ptr::read_unaligned(cf_p.cast::<[f32; CULTURE_AXES]>()),
                dual_culture: ptr::read_unaligned(df_p.cast::<[f32; DUAL_CULTURE_LANES]>()),
                ambient_db: ptr::read_unaligned(db_p.cast::<f32>()),
                barge_in: ptr::read_unaligned(barge_p.cast::<u32>()),
                forecast: ptr::read_unaligned(forecast_p.cast::<ErisForecastResult>()),
            }
        };

        check_guard_bytes(&g_sum.0, 3, size_of::<u64>(), "checksum_v2")?;
        check_guard_bytes(&g_edges.0, 1, size_of::<u32>(), "edge_count")?;
        check_guard_bytes(&g_cong.0, 1, size_of::<f32>(), "edge_congestion")?;
        check_guard_bytes(&g_delayed.0, 3, size_of::<u32>(), "delayed_units")?;
        check_guard_bytes(&g_delta.0, 1, size_of::<i64>(), "ledger_delta_cents")?;
        check_guard_bytes(&g_mcount.0, 3, size_of::<u32>(), "active_meme_count")?;
        check_guard_bytes(&g_mid.0, 1, size_of::<u32>(), "active_meme_id")?;
        check_guard_bytes(&g_hlen.0, 3, size_of::<usize>(), "active_meme_headline_len")?;
        check_guard_bytes(
            &g_hbuf.0,
            1,
            readback.headline_len,
            "active_meme_headline_buf",
        )?;
        check_guard_bytes(
            &g_cf.0,
            1,
            size_of::<[f32; CULTURE_AXES]>(),
            "culture_field",
        )?;
        check_guard_bytes(
            &g_df.0,
            3,
            size_of::<[f32; DUAL_CULTURE_LANES]>(),
            "dual_culture_field",
        )?;
        check_guard_bytes(&g_db.0, 1, size_of::<f32>(), "town_ambient_db")?;
        check_guard_bytes(&g_barge.0, 3, size_of::<u32>(), "barge_in_count")?;
        check_guard_bytes(
            &g_forecast.0,
            3,
            size_of::<ErisForecastResult>(),
            "time_crystal_forecast",
        )?;

        if readback.checksum != aligned_checksum
            || readback.edges != aligned_edges
            || readback.congestion.to_bits() != aligned_cong.to_bits()
            || readback.delayed != aligned_delayed
            || readback.delta != aligned_delta
            || readback.meme_count != aligned_mcount
            || readback.meme_id != aligned_mid
            || readback.headline_len != aligned_hlen
            || g_hbuf.0[1..1 + readback.headline_len] != aligned_hbuf[..aligned_hlen]
            || readback
                .culture_field
                .iter()
                .zip(&aligned_cf)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            || readback
                .dual_culture
                .iter()
                .zip(&aligned_df)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            || readback.ambient_db.to_bits() != aligned_db.to_bits()
            || readback.barge_in != aligned_barge
            || readback.forecast.baseline_cash_drift_cents != 0
            || readback.forecast.fork_cash_drift_cents != 0
        {
            return Err("unaligned readback diverged from aligned readback".to_owned());
        }

        // Unaligned + overlapping + hostile-float reads on pure eval functions.
        cases += 1;
        let hostile_8: [f32; CULTURE_AXES] = [
            f32::NAN,
            0.5,
            f32::INFINITY,
            -0.3,
            f32::NEG_INFINITY,
            -0.0,
            0.9,
            0.2,
        ];
        let hostile_5: [f32; DUAL_PROFILE_LANES] = [f32::NAN, 0.4, f32::INFINITY, -0.2, -0.5];
        let profile_5: [f32; DUAL_PROFILE_LANES] = [1.0, f32::NEG_INFINITY, 0.6, -1.5, 0.8];
        let exp_c8 = CultureField { axes: hostile_8 }.eval(&hostile_8);
        let exp_d5 = DualCultureField {
            channels: [
                hostile_5[0],
                hostile_5[1],
                hostile_5[2],
                hostile_5[3],
                hostile_5[4],
                0.0,
                0.0,
                0.0,
            ],
        }
        .eval(&profile_5);
        let exp_dt = DualCultureField {
            channels: [
                hostile_5[0],
                hostile_5[1],
                hostile_5[2],
                hostile_5[3],
                hostile_5[4],
                0.0,
                0.0,
                0.0,
            ],
        }
        .eval_traits(PersonaTraits {
            skepticism: 30,
            social: 200,
            status: 120,
            impulsive: 240,
            town: 0,
            salt: 0,
        });

        let mut g_in8 = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_in5 = GuardBuf64([GUARD_BYTE; 64]);
        let mut g_pr5 = GuardBuf64([GUARD_BYTE; 64]);
        // SAFETY: `g_in8`, `g_in5`, and `g_pr5` are 64-byte arrays; offsets 1 and 3 leave
        // >= 61 bytes (>= 32 bytes for 8 f32 lanes) strictly in bounds.
        let (got_c8, got_d5, got_dt) = unsafe {
            let p8 = g_in8.0.as_mut_ptr().add(1);
            let p5 = g_in5.0.as_mut_ptr().add(3);
            let pp = g_pr5.0.as_mut_ptr().add(1);
            ptr::copy_nonoverlapping(
                hostile_8.as_ptr().cast::<u8>(),
                p8,
                size_of::<[f32; CULTURE_AXES]>(),
            );
            ptr::copy_nonoverlapping(
                hostile_5.as_ptr().cast::<u8>(),
                p5,
                size_of::<[f32; DUAL_PROFILE_LANES]>(),
            );
            ptr::copy_nonoverlapping(
                profile_5.as_ptr().cast::<u8>(),
                pp,
                size_of::<[f32; DUAL_PROFILE_LANES]>(),
            );
            (
                eris_culture_eval_8(p8.cast(), p8.cast()),
                eris_dual_culture_eval_5(p5.cast(), pp.cast()),
                eris_dual_culture_eval_traits(p5.cast(), 30, 200, 120, 240),
            )
        };
        check_guard_bytes(
            &g_in8.0,
            1,
            size_of::<[f32; CULTURE_AXES]>(),
            "culture_eval_8_in",
        )?;
        check_guard_bytes(
            &g_in5.0,
            3,
            size_of::<[f32; DUAL_PROFILE_LANES]>(),
            "dual_eval_5_in",
        )?;
        check_guard_bytes(
            &g_pr5.0,
            1,
            size_of::<[f32; DUAL_PROFILE_LANES]>(),
            "dual_eval_5_pr",
        )?;
        if !got_c8.is_finite()
            || !got_d5.is_finite()
            || !got_dt.is_finite()
            || got_c8.to_bits() != exp_c8.to_bits()
            || got_d5.to_bits() != exp_d5.to_bits()
            || got_dt.to_bits() != exp_dt.to_bits()
        {
            return Err(format!(
                "unaligned hostile eval mismatch: c8=({got_c8},{exp_c8}), d5=({got_d5},{exp_d5}), dt=({got_dt},{exp_dt})"
            ));
        }

        // 8. 4-way mixed stepping parity:
        //    v1 `2 * step_hour()` == v2 `2 * step_hour_v2()` ==
        //    mixed `step_seconds(1800.0) + step_hour_v2() + step_seconds(1800.0)` ==
        //    sub-hour+multi-hour `2 * step_seconds(900.0) + step_seconds(5400.0)`.
        cases += 1;
        let mut c1 =
            OwnedCartridge::from_raw(eris_cartridge_new(12, 3, 100_000, 50_000, 80_000, 400))?;
        let mut raw_c2 = ptr::null_mut();
        let mut raw_c3 = ptr::null_mut();
        let mut raw_c4 = ptr::null_mut();
        // SAFETY: All `raw_c*` pointers are valid stack locals; wrapped immediately in `OwnedCartridge`.
        unsafe {
            if eris_cartridge_create_v2(12, 3, 100_000, 50_000, 80_000, 400, &mut raw_c2) != ERIS_OK
                || eris_cartridge_create_v2(12, 3, 100_000, 50_000, 80_000, 400, &mut raw_c3)
                    != ERIS_OK
                || eris_cartridge_create_v2(12, 3, 100_000, 50_000, 80_000, 400, &mut raw_c4)
                    != ERIS_OK
            {
                return Err("failed to allocate 4-way parity cartridges".to_owned());
            }
        }
        let mut c2 = OwnedCartridge::from_raw(raw_c2)?;
        let mut c3 = OwnedCartridge::from_raw(raw_c3)?;
        let mut c4 = OwnedCartridge::from_raw(raw_c4)?;

        // SAFETY: All four cartridges are uniquely owned and live for the entire block.
        let (s1, s2, s3, s4) = unsafe {
            for p in [
                c1.as_mut_ptr(),
                c2.as_mut_ptr(),
                c3.as_mut_ptr(),
                c4.as_mut_ptr(),
            ] {
                if eris_cartridge_report_crash(p, 2, 10, 4) == 0
                    || eris_cartridge_report_road_block(p, 5, 3, ptr::null_mut()) != ERIS_OK
                    || eris_cartridge_report_supply_shortage(p, 1, 1, 80, ptr::null_mut())
                        != ERIS_OK
                {
                    return Err("4-way parity incident seeding failed".to_owned());
                }
            }

            if eris_cartridge_step_hour(c1.as_mut_ptr()) != 1
                || eris_cartridge_step_hour(c1.as_mut_ptr()) != 1
                || eris_cartridge_step_hour_v2(c2.as_mut_ptr()) != ERIS_OK
                || eris_cartridge_step_hour_v2(c2.as_mut_ptr()) != ERIS_OK
                || eris_cartridge_step_seconds(c3.as_mut_ptr(), 1_800.0) != ERIS_OK
                || eris_cartridge_step_hour_v2(c3.as_mut_ptr()) != ERIS_OK
                || eris_cartridge_step_seconds(c3.as_mut_ptr(), 1_800.0) != ERIS_OK
                || eris_cartridge_step_seconds(c4.as_mut_ptr(), 900.0) != ERIS_OK
                || eris_cartridge_step_seconds(c4.as_mut_ptr(), 900.0) != ERIS_OK
                || eris_cartridge_step_seconds(c4.as_mut_ptr(), 5_400.0) != ERIS_OK
            {
                return Err("4-way stepping calls failed".to_owned());
            }

            let s1_v1 = eris_cartridge_checksum(c1.as_const_ptr());
            let mut s2_v2 = 0_u64;
            let mut s3_v2 = 0_u64;
            let mut s4_v2 = 0_u64;
            if eris_cartridge_checksum_v2(c2.as_const_ptr(), &mut s2_v2) != ERIS_OK
                || eris_cartridge_checksum_v2(c3.as_const_ptr(), &mut s3_v2) != ERIS_OK
                || eris_cartridge_checksum_v2(c4.as_const_ptr(), &mut s4_v2) != ERIS_OK
            {
                return Err("4-way checksum readback failed".to_owned());
            }
            (s1_v1, s2_v2, s3_v2, s4_v2)
        };
        if s1 == 0 || s1 != s2 || s1 != s3 || s1 != s4 {
            return Err(format!(
                "4-way step parity checksum mismatch: v1={s1:#x}, v2={s2:#x}, mixed={s3:#x}, sub+multi={s4:#x}"
            ));
        }

        // 9. Deterministic C-ABI fuzz case exercising extreme stimulus & forecast parity.
        cases += 1;
        check_c_abi_v3_1_fuzz_case(&CAbiFuzzCase {
            edges: 10,
            towns: 3,
            crash_edge: 4,
            severity: 5,
            forecast_quarters: 6,
            pop_per_quarter: 250,
            forecast_days: 30,
            stimulus_per_quarter_cents: i64::MAX,
            ration_loss_units: 900,
            hostile_dt_seconds: f32::NAN,
        })?;

        Ok(())
    })();
    ErisOracleCheckResult::from_outcome("c_abi_v3_1_hostile_boundary", cases, outcome)
}

// ============================================================================
// Pillar 5: CitySocietyBridge & RFC-8259 Scorecard Oracle
// ============================================================================

/// Verifies zero-unfold [`CitySocietyBridge`] invariants and strict RFC-8259
/// JSON serialization for [`SocietyScorecard`] and [`ConvergenceScorecard`]
/// under both nominal and hostile `NaN`/`±inf`/`-0.0` timings.
#[must_use]
pub fn verify_convergence_bridge_and_scorecards_oracle() -> ErisOracleCheckResult {
    let mut cases = 0usize;
    let outcome = (|| -> Result<(), String> {
        // 1. Zero-unfold CitySocietyBridge over a compact 4-quarter City.
        cases += 1;
        let city = City::new(42, 4, 8);
        let bytes_before = city.bytes();
        let people_before = city.people();
        let bridge = CitySocietyBridge::from_city(&city);
        if city.bytes() != bytes_before
            || city.people() != people_before
            || bridge.quarter_count() != 4
            || bridge.timeline().city().total_delta_cents() != 0
        {
            return Err(
                "CitySocietyBridge violated zero-unfold or conservation invariant".to_owned(),
            );
        }
        let diff = bridge.forecast_policy(
            30,
            &EventSchedule::default(),
            &[
                CounterfactualShock::TreasuryStimulus {
                    per_quarter_cents: i64::MAX,
                },
                CounterfactualShock::CitywideRationShock { units_lost: 500 },
            ],
        );
        if !diff.is_cash_conserved() {
            return Err(format!("CitySocietyBridge forecast drifted: {diff:?}"));
        }
        let mood = bridge.mean_ambient_mood();
        if mood.channels.iter().any(|c| !c.is_finite()) || mood.channels[4] > 0.0 {
            return Err(format!(
                "CitySocietyBridge mean_ambient_mood invalid: {mood:?}"
            ));
        }

        // 2. SocietyScorecard & ConvergenceScorecard strict RFC-8259 JSON check.
        cases += 1;
        let good_soc = SocietyScorecard {
            causal_chain_complete: true,
            money_delta_cents: 0,
            active_memes: 4,
            bytes_per_person_added: 0,
            promoted_drivers: 12,
            dispatches: 3,
            resolved_dispatches: 3,
            late_shift_events: 2,
            supply_delay_events: 1,
            determinism_checksum: 0xDEAD_BEEF_CAFE_BABE,
            step_us_p50: -0.0,
            step_us_p99: 14.25,
        };
        if !good_soc.pass() {
            return Err("valid SocietyScorecard unexpectedly failed pass()".to_owned());
        }
        let good_soc_json = good_soc.to_json();
        if good_soc_json.contains("-0.00") {
            return Err(format!(
                "SocietyScorecard leaked -0.00 in JSON: {good_soc_json}"
            ));
        }
        let parsed_good: serde_json::Value = serde_json::from_str(&good_soc_json)
            .map_err(|e| format!("invalid SocietyScorecard JSON: {e}"))?;
        if parsed_good["pass"] != serde_json::Value::Bool(true) {
            return Err("parsed SocietyScorecard JSON pass != true".to_owned());
        }

        let hostile_soc = SocietyScorecard {
            causal_chain_complete: true,
            money_delta_cents: 0,
            active_memes: MAX_ACTIVE_MEMES + 1,
            bytes_per_person_added: 0,
            promoted_drivers: 0,
            dispatches: 0,
            resolved_dispatches: 0,
            late_shift_events: 0,
            supply_delay_events: 0,
            determinism_checksum: 0,
            step_us_p50: f64::NAN,
            step_us_p99: f64::INFINITY,
        };
        let hostile_soc_json = hostile_soc.to_json();
        let parsed_hostile: serde_json::Value = serde_json::from_str(&hostile_soc_json)
            .map_err(|e| format!("hostile SocietyScorecard JSON failed RFC-8259 parse: {e}"))?;
        if hostile_soc.pass()
            || !parsed_hostile["step_us_p50"].is_null()
            || !parsed_hostile["step_us_p99"].is_null()
        {
            return Err(format!(
                "hostile SocietyScorecard did not sanitize NaN/Inf to null: {hostile_soc_json}"
            ));
        }

        cases += 1;
        let hostile_conv = ConvergenceScorecard {
            quarters: 4,
            total_people: 2_000,
            synced_cars: 20,
            town_ambient_db: f32::NAN,
            barge_in_count: 1,
            dual_culture_active_load: -0.0,
            counterfactual_cash_drift: 0,
            step_us_p99: f64::NEG_INFINITY,
            dual_eval_ns: -5.0,
            counterfactual_ms: -0.0,
        };
        let conv_json = hostile_conv.to_json();
        if conv_json.contains("-0.00") {
            return Err(format!(
                "ConvergenceScorecard leaked -0.00 in JSON: {conv_json}"
            ));
        }
        let parsed_conv: serde_json::Value = serde_json::from_str(&conv_json)
            .map_err(|e| format!("hostile ConvergenceScorecard JSON failed RFC-8259 parse: {e}"))?;
        if hostile_conv.pass()
            || !parsed_conv["town_ambient_db"].is_null()
            || !parsed_conv["step_us_p99"].is_null()
            || !parsed_conv["dual_eval_ns"].is_null()
        {
            return Err(format!(
                "hostile ConvergenceScorecard did not sanitize invalid floats: {conv_json}"
            ));
        }

        // 3. Verify non-interrupt meme broadcast + `TownMedia` barge-in consistency.
        cases += 1;
        let mut graph_soc = SocietyState::new(
            &SimpleRoadGraph::ring(4, 2),
            SupplyLedger::new(10_000, 10_000, 10_000, 50),
        );
        let _ = graph_soc.media.broadcast(
            0,
            MemeKind::Rumor,
            OutletKind::Eristagram,
            u32::MAX,
            "Harbor rumor",
        );
        if graph_soc.media.barge_in_count(0) != 0 {
            return Err("non-interrupt Rumor incremented barge_in_count".to_owned());
        }

        Ok(())
    })();
    ErisOracleCheckResult::from_outcome("convergence_bridge_and_scorecards", cases, outcome)
}

// ============================================================================
// Top-Level Deterministic Suite Runners
// ============================================================================

/// Runs every Eris society adversarial oracle and returns a detailed
/// [`ErisSocietyVerificationReport`].
#[must_use]
pub fn run_eris_society_verification_report() -> ErisSocietyVerificationReport {
    let conservation = verify_zero_sum_conservation_oracle();
    let causal_ledger = verify_causal_ledger_rewind_fork_oracle();
    let acoustic_differential = verify_three_way_acoustic_differential_oracle();
    let c_abi_v3_1_hostile = verify_c_abi_v3_1_hostile_boundary_oracle();
    let convergence_and_scorecard = verify_convergence_bridge_and_scorecards_oracle();

    let total_cases = conservation.cases_executed
        + causal_ledger.cases_executed
        + acoustic_differential.cases_executed
        + c_abi_v3_1_hostile.cases_executed
        + convergence_and_scorecard.cases_executed;
    let all_invariants_held = conservation.passed
        && causal_ledger.passed
        && acoustic_differential.passed
        && c_abi_v3_1_hostile.passed
        && convergence_and_scorecard.passed;

    ErisSocietyVerificationReport {
        conservation,
        causal_ledger,
        acoustic_differential,
        c_abi_v3_1_hostile,
        convergence_and_scorecard,
        c_abi_symbols_exercised: ERIS_C_ABI_V3_1_SYMBOL_COUNT,
        total_cases,
        all_invariants_held,
    }
}

/// Runs the complete Eris society verification suite and returns a standard
/// [`VerificationReceipt`].
#[must_use]
pub fn run_eris_society_verification_suite() -> VerificationReceipt {
    run_eris_society_verification_report().into_receipt()
}

// ============================================================================
// Randomized proptest! State-Machine & Differential Oracle Suite (runs in --lib)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const HOSTILE_F32S: [f32; 8] = [
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
    ];

    const EXTREME_I64S: [i64; 6] = [0, 1, -1, i64::MAX, i64::MIN, i64::MIN + 1];

    fn arb_hostile_f32() -> impl Strategy<Value = f32> {
        prop_oneof![
            4 => -2.0_f32..=2.5_f32,
            2 => -50.0_f32..=2_500.0_f32,
            3 => (0..HOSTILE_F32S.len()).prop_map(|i| HOSTILE_F32S[i]),
        ]
    }

    fn arb_extreme_i64() -> impl Strategy<Value = i64> {
        prop_oneof![
            3 => -10_000_000_i64..=10_000_000_i64,
            2 => (0..EXTREME_I64S.len()).prop_map(|i| EXTREME_I64S[i]),
        ]
    }

    fn arb_rare_event() -> impl Strategy<Value = RareEvent> {
        let kind = prop_oneof![
            Just(RareEventKind::Birth),
            Just(RareEventKind::Death),
            Just(RareEventKind::MajorCrash),
            (0_u32..=5_000_u32).prop_map(|units| RareEventKind::Shortage { units }),
            (0_u32..=500_u32).prop_map(|people| RareEventKind::MigrationIn { people }),
            (0_u32..=500_u32).prop_map(|people| RareEventKind::MigrationOut { people }),
        ];
        (0_u32..=450_u32, kind).prop_map(|(day, kind)| RareEvent { day, kind })
    }

    fn arb_counterfactual_shock() -> impl Strategy<Value = CounterfactualShock> {
        prop_oneof![
            (0_u16..=4_u16, arb_extreme_i64()).prop_map(|(quarter_mod, delta_cents)| {
                CounterfactualShock::WageDelta {
                    quarter_mod,
                    delta_cents,
                }
            }),
            (0_u16..=4_u16, arb_extreme_i64()).prop_map(|(quarter_mod, delta_cents)| {
                CounterfactualShock::RentDelta {
                    quarter_mod,
                    delta_cents,
                }
            }),
            (0_u16..=4_u16, any::<i32>()).prop_map(|(quarter_mod, delta_units)| {
                CounterfactualShock::FoodProductionDelta {
                    quarter_mod,
                    delta_units,
                }
            }),
            arb_extreme_i64().prop_map(|per_quarter_cents| {
                CounterfactualShock::TreasuryStimulus { per_quarter_cents }
            }),
            (0_u32..=10_000_u32)
                .prop_map(|units_lost| CounterfactualShock::CitywideRationShock { units_lost }),
        ]
    }

    fn arb_causal_op(max_slot_probe: usize) -> impl Strategy<Value = CausalLedgerOp> {
        prop_oneof![
            5 => (0_u32..=8_u32, 0..max_slot_probe, 0_u32..=6_u32, arb_extreme_i64()).prop_map(
                |(cause_id, slot, kind, after)| CausalLedgerOp::Apply {
                    cause_id,
                    slot,
                    kind,
                    after,
                }
            ),
            2 => (0_u32..=32_u32).prop_map(|target_tick| CausalLedgerOp::Rewind { target_tick }),
            2 => (
                0_u32..=32_u32,
                0_u32..=8_u32,
                0..max_slot_probe,
                0_u32..=6_u32,
                arb_extreme_i64(),
            )
                .prop_map(|(target_tick, cause_id, slot, kind, after)| {
                    CausalLedgerOp::ForkAndMutate {
                        target_tick,
                        cause_id,
                        slot,
                        kind,
                        after,
                    }
                }),
            2 => (0_u32..=32_u32, 0_u32..=32_u32, 0_u32..=32_u32).prop_map(
                |(from_tick, mid_tick, to_tick)| CausalLedgerOp::DiffCheck {
                    from_tick,
                    mid_tick,
                    to_tick,
                }
            ),
        ]
    }

    #[test]
    fn eris_society_verification_suite_receipt_passes_100_percent() {
        let receipt = run_eris_society_verification_suite();
        assert!(
            receipt.cases_executed > 0,
            "suite '{}' executed 0 cases",
            receipt.suite_name
        );
        assert!(
            receipt.invariants_held,
            "suite '{}' failed adversarial invariants",
            receipt.suite_name
        );
    }

    #[test]
    fn eris_society_verification_report_exercises_all_28_c_abi_symbols() {
        let report = run_eris_society_verification_report();
        assert_eq!(report.c_abi_symbols_exercised, ERIS_C_ABI_V3_1_SYMBOL_COUNT);
        assert!(report.conservation.passed, "{}", report.conservation.detail);
        assert!(
            report.causal_ledger.passed,
            "{}",
            report.causal_ledger.detail
        );
        assert!(
            report.acoustic_differential.passed,
            "{}",
            report.acoustic_differential.detail
        );
        assert!(
            report.c_abi_v3_1_hostile.passed,
            "{}",
            report.c_abi_v3_1_hostile.detail
        );
        assert!(
            report.convergence_and_scorecard.passed,
            "{}",
            report.convergence_and_scorecard.detail
        );
        assert!(report.all_invariants_held);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            failure_persistence: None,
            ..ProptestConfig::with_cases(64)
        })]

        #[test]
        fn prop_time_crystal_semigroup_and_i128_conservation(
            town in 0_u16..=16_u16,
            population in 0_u32..=100_000_u32,
            food_stock in 0_u32..=500_000_u32,
            daily_food_produced in 0_u32..=50_000_u32,
            daily_wages_cents in arb_extreme_i64(),
            daily_rent_cents in arb_extreme_i64(),
            households_cents in 0_i64..=(i64::MAX / 2),
            merchants_cents in 0_i64..=(i64::MAX / 2),
            days_a in 0_u32..=200_u32,
            days_b in 0_u32..=200_u32,
            relief_bps in any::<u16>(),
            bonus_bps in any::<u16>(),
            events in prop::collection::vec(arb_rare_event(), 0..=12),
        ) {
            let input = QuarterOracleInput {
                town,
                population,
                food_stock,
                daily_food_produced,
                daily_wages_cents,
                daily_rent_cents,
                households_cents,
                merchants_cents,
                days_a,
                days_b,
                relief_bps,
                bonus_bps,
            };
            let res = check_quarter_semigroup_and_conservation(&input, &events);
            prop_assert!(res.is_ok(), "{res:?}");
        }

        #[test]
        fn prop_extreme_i64_shocks_conserve_i128_cash(
            quarters in 1_usize..=6_usize,
            pop_per_quarter in 0_u32..=600_u32,
            days in 0_u32..=90_u32,
            shocks in prop::collection::vec(arb_counterfactual_shock(), 0..=6),
            relief_bps in any::<u16>(),
            bonus_bps in any::<u16>(),
        ) {
            let res = check_extreme_shock_conservation(
                quarters,
                pop_per_quarter,
                days,
                &shocks,
                relief_bps,
                bonus_bps,
            );
            prop_assert!(res.is_ok(), "{res:?}");
        }

        #[test]
        fn prop_causal_ledger_state_machine_rewind_fork_and_telescoping(
            slot_count in prop_oneof![1_usize..=16_usize, 65_usize..=74_usize],
            seed_val in -1_000_000_i64..=1_000_000_i64,
            ops in prop::collection::vec(arb_causal_op(80), 1..=36),
        ) {
            let initial: Vec<i64> = (0..slot_count)
                .map(|i| seed_val.wrapping_add((i as i64).wrapping_mul(37)))
                .collect();
            let res = check_causal_ledger_sequence(initial, &ops);
            prop_assert!(res.is_ok(), "{res:?}");
        }

        #[test]
        fn prop_three_way_acoustic_differential_parity(
            total_people in prop_oneof![Just(0_u32), 1_u32..=10_000_u32, Just(u32::MAX)],
            happy in arb_hostile_f32(),
            angry in arb_hostile_f32(),
            panic in arb_hostile_f32(),
            mourn in arb_hostile_f32(),
            density in arb_hostile_f32(),
            distance_m in arb_hostile_f32(),
            ambient_db_spl in arb_hostile_f32(),
        ) {
            let raw = CrowdAcousticProfile {
                total_people,
                happy,
                angry,
                panic,
                mourn,
                density,
                distance_m,
                ambient_db_spl,
            };
            let res = check_three_way_acoustic_parity(raw);
            prop_assert!(res.is_ok(), "{res:?}");
        }

        #[test]
        fn prop_c_abi_v3_1_hostile_boundary_and_step_forecast_parity(
            edges in 1_u32..=20_u32,
            towns in 0_u16..=8_u16,
            crash_edge in 0_u32..=28_u32,
            severity in any::<u8>(),
            forecast_quarters in 1_u32..=6_u32,
            pop_per_quarter in 0_u32..=400_u32,
            forecast_days in 0_u32..=45_u32,
            stimulus_per_quarter_cents in arb_extreme_i64(),
            ration_loss_units in 0_u32..=5_000_u32,
            hostile_dt_seconds in prop_oneof![
                2 => -10_000.0_f32..=-0.001_f32,
                2 => (C_ABI_MAX_STEP_SECONDS + 1.0)..=(C_ABI_MAX_STEP_SECONDS * 4.0),
                2 => (0..HOSTILE_F32S.len()).prop_map(|i| HOSTILE_F32S[i]),
            ],
        ) {
            let case = CAbiFuzzCase {
                edges,
                towns,
                crash_edge,
                severity,
                forecast_quarters,
                pop_per_quarter,
                forecast_days,
                stimulus_per_quarter_cents,
                ration_loss_units,
                hostile_dt_seconds,
            };
            let res = check_c_abi_v3_1_fuzz_case(&case);
            prop_assert!(res.is_ok(), "{res:?}");
        }
    }
}
