// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Counterfactual What-If Oracle fusing [`TimeCrystalCity`] (`80 B`/quarter),
//! [`EventSchedule`] (`O(log N)` cursor), and [`CausalLedger`] (`32 B` `Ctrl+Z`
//! audit trail) for deterministic 10M-person branching, shocks, and bit-exact rewind.

use std::sync::Arc;

use super::causal_ledger::CausalLedger;
use super::time_crystal::{
    EventSchedule, RareEvent, RareEventKind, TimeCrystalCity, TimeCrystalQuarter,
};

const SLOT_POPULATION: usize = 0;
const SLOT_HOUSEHOLDS_CENTS: usize = 1;
const SLOT_MERCHANTS_CENTS: usize = 2;
const SLOT_SHORTAGES: usize = 3;
const SLOT_INCIDENTS: usize = 4;
const SLOT_DAY: usize = 5;

const KIND_STEP_DAYS: u32 = 1;
const KIND_SHOCK_WAGE: u32 = 2;
const KIND_SHOCK_RENT: u32 = 3;
const KIND_SHOCK_FOOD_PROD: u32 = 4;
const KIND_SHOCK_STIMULUS: u32 = 5;
const KIND_SHOCK_RATION: u32 = 6;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_WORK_THRESHOLD: usize = 64_000;
#[cfg(not(target_arch = "wasm32"))]
const MAX_PARALLEL_WORKERS: usize = 8;

/// Deterministic policy or environmental intervention applied to a [`TimeCrystalCity`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterfactualShock {
    /// Adjusts `daily_wages_cents` (saturating, clamped `>= 0`) for quarters where
    /// `quarter_mod == 0 || q.town % quarter_mod == 0`.
    WageDelta { quarter_mod: u16, delta_cents: i64 },
    /// Adjusts `daily_rent_cents` (saturating, clamped `>= 0`) for quarters where
    /// `quarter_mod == 0 || q.town % quarter_mod == 0`.
    RentDelta { quarter_mod: u16, delta_cents: i64 },
    /// Adjusts `daily_food_produced` (saturating, clamped `>= 0`) for quarters where
    /// `quarter_mod == 0 || q.town % quarter_mod == 0`.
    FoodProductionDelta { quarter_mod: u16, delta_units: i32 },
    /// Zero-sum cash transfer per quarter from merchants to households (or
    /// households to merchants when negative), capped in `i128` so
    /// `TimeCrystalCity::total_delta_cents() == 0` always holds.
    TreasuryStimulus { per_quarter_cents: i64 },
    /// Subtracts `units_lost` from every quarter's `food_stock`, incrementing
    /// `shortages` on any quarter that reaches `0`.
    CitywideRationShock { units_lost: u32 },
}

/// Exact macro comparison (`fork - baseline`) between two [`TimeCrystalCity`] states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CounterfactualDiff {
    pub baseline_day: u32,
    pub fork_day: u32,
    pub delta_population: i128,
    pub delta_households_cents: i128,
    pub delta_merchants_cents: i128,
    pub delta_food_stock: i128,
    pub delta_shortages: i64,
    pub delta_incidents: i64,
    pub baseline_cash_drift: i128,
    pub fork_cash_drift: i128,
}

impl CounterfactualDiff {
    /// Returns `true` when both baseline and fork conserved total cash exactly.
    #[must_use]
    pub const fn is_cash_conserved(&self) -> bool {
        self.baseline_cash_drift == 0 && self.fork_cash_drift == 0
    }
}

/// Named policy intervention bundle evaluated against a shared baseline in
/// [`TimeCrystalTimeline::evaluate_policy_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyCandidate<'a> {
    pub name: &'a str,
    pub shocks: &'a [CounterfactualShock],
}

/// Macro outcome and Pareto-optimality classification for one [`PolicyCandidate`]
/// evaluated in [`TimeCrystalTimeline::evaluate_policy_batch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyOutcome {
    pub name: String,
    pub diff: CounterfactualDiff,
    pub final_population: u64,
    pub final_shortages: u64,
    pub final_households_cents: i128,
    pub final_food_stock: i128,
    pub pareto_optimal: bool,
}

/// Finite-difference macro sensitivity of a [`TimeCrystalTimeline`] to citywide
/// treasury-stimulus and daily-wage perturbations over a shared compiled baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShockSensitivity {
    pub stimulus_step_cents: i64,
    pub wage_step_cents: i64,
    pub stimulus_delta_households_cents: i128,
    pub stimulus_delta_merchants_cents: i128,
    pub stimulus_delta_food_stock: i128,
    pub stimulus_delta_shortages: i64,
    pub wage_delta_households_cents: i128,
    pub wage_delta_merchants_cents: i128,
    pub wage_delta_food_stock: i128,
    pub wage_delta_shortages: i64,
    pub cash_drift: i128,
}

impl ShockSensitivity {
    /// Returns `true` when baseline, stimulus, and wage branches all conserved cash exactly.
    #[must_use]
    pub const fn is_cash_conserved(&self) -> bool {
        self.cash_drift == 0
    }
}

/// Reversible, branchable counterfactual timeline over a [`TimeCrystalCity`]
/// backed by `Arc` copy-on-write checkpoint snapshots and a 6-slot [`CausalLedger`]
/// macro KPI audit log.
#[derive(Clone, Debug)]
pub struct TimeCrystalTimeline {
    city: Arc<TimeCrystalCity>,
    checkpoints: Vec<(u64, Arc<TimeCrystalCity>)>,
    audit_ledger: CausalLedger,
}

impl TimeCrystalTimeline {
    /// Creates a new timeline, seeds the 6-slot macro KPI [`CausalLedger`],
    /// and records initial checkpoint `0` via `O(1)` `Arc` sharing.
    #[must_use]
    pub fn new(city: TimeCrystalCity) -> Self {
        let initial_kpis = CityMetrics::from_city(&city).kpi_slots();
        let audit_ledger = CausalLedger::new(initial_kpis.to_vec());
        let city = Arc::new(city);
        let checkpoints = vec![(u64::from(audit_ledger.tick()), Arc::clone(&city))];
        Self {
            city,
            checkpoints,
            audit_ledger,
        }
    }

    /// Returns a shared reference to the live city state.
    #[must_use]
    pub fn city(&self) -> &TimeCrystalCity {
        &self.city
    }

    /// Returns a shared reference to the 6-slot macro KPI [`CausalLedger`].
    #[must_use]
    pub fn audit_ledger(&self) -> &CausalLedger {
        &self.audit_ledger
    }

    /// Number of stored checkpoints (always `>= 1`).
    #[must_use]
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Records a checkpoint aligned with the current [`CausalLedger`] tick in `O(1)`
    /// via `Arc::clone` and returns its index.
    pub fn checkpoint(&mut self) -> usize {
        let idx = self.checkpoints.len();
        self.checkpoints
            .push((u64::from(self.audit_ledger.tick()), Arc::clone(&self.city)));
        idx
    }

    /// Advances the city by `days` using `schedule` (copying on write only if shared)
    /// and logs macro KPI deltas into `audit_ledger`.
    pub fn step_days(&mut self, days: u32, schedule: &EventSchedule) {
        if days == 0 {
            return;
        }
        Arc::make_mut(&mut self.city).step_days_scheduled(days, schedule);
        self.record_audit(KIND_STEP_DAYS, true);
    }

    /// Applies `shock` deterministically while preserving `total_delta_cents() == 0`
    /// (copying on write only if shared) and logs the intervention into `audit_ledger`.
    pub fn apply_shock(&mut self, shock: CounterfactualShock) {
        apply_shock_to_city(Arc::make_mut(&mut self.city), shock);
        let kind = match shock {
            CounterfactualShock::WageDelta { .. } => KIND_SHOCK_WAGE,
            CounterfactualShock::RentDelta { .. } => KIND_SHOCK_RENT,
            CounterfactualShock::FoodProductionDelta { .. } => KIND_SHOCK_FOOD_PROD,
            CounterfactualShock::TreasuryStimulus { .. } => KIND_SHOCK_STIMULUS,
            CounterfactualShock::CitywideRationShock { .. } => KIND_SHOCK_RATION,
        };
        self.record_audit(kind, true);
    }

    /// Rewinds city, checkpoints, and `audit_ledger` bit-for-bit back to checkpoint `idx`
    /// without deep-cloning the saved city snapshot. Returns `false` if `idx` is out of bounds.
    pub fn rewind_to_checkpoint(&mut self, idx: usize) -> bool {
        let Some((saved_tick, saved_city)) = self.checkpoints.get(idx) else {
            return false;
        };
        let saved_tick = *saved_tick;
        let saved_city = Arc::clone(saved_city);
        self.checkpoints.truncate(idx + 1);
        self.city = saved_city;
        let target_tick = u32::try_from(saved_tick).unwrap_or(u32::MAX);
        self.audit_ledger.rewind_to(target_tick);
        true
    }

    /// Forks a fresh, independent timeline branch at checkpoint `idx` in `O(1)` per
    /// shared checkpoint (`Arc::clone`), leaving `self` untouched. Returns `None` if
    /// `idx` is out of bounds.
    #[must_use]
    pub fn fork_at_checkpoint(&self, idx: usize) -> Option<Self> {
        let (saved_tick, saved_city) = self.checkpoints.get(idx)?;
        let target_tick = u32::try_from(*saved_tick).unwrap_or(u32::MAX);
        Some(Self {
            city: Arc::clone(saved_city),
            checkpoints: self.checkpoints[..=idx].to_vec(),
            audit_ledger: self.audit_ledger.fork_at(target_tick),
        })
    }

    /// Simulates a baseline clone against a shocked fork clone over `days` with `schedule`
    /// without mutating `self`, returning `(baseline_end, fork_end, diff)`.
    #[must_use]
    pub fn simulate_counterfactual(
        &self,
        days: u32,
        schedule: &EventSchedule,
        shocks: &[CounterfactualShock],
    ) -> (TimeCrystalCity, TimeCrystalCity, CounterfactualDiff) {
        let mut baseline = self.city.as_ref().clone();
        let mut fork = self.city.as_ref().clone();
        for &shock in shocks {
            apply_shock_to_city(&mut fork, shock);
        }
        advance_counterfactual_pair(&mut baseline, &mut fork, days, schedule);
        let diff = Self::diff_cities(&baseline, &fork);
        (baseline, fork, diff)
    }

    /// Evaluates `candidates` over `days` with `schedule` without mutating `self`,
    /// running the unshocked baseline ONCE and reusing compiled event batches across
    /// every candidate. Marks `pareto_optimal = true` for every non-dominated policy
    /// maximizing `(final_households_cents, final_food_stock, -(final_shortages as i128))`.
    #[must_use]
    pub fn evaluate_policy_batch(
        &self,
        days: u32,
        schedule: &EventSchedule,
        candidates: &[PolicyCandidate<'_>],
    ) -> Vec<PolicyOutcome> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let base_city = self.city.as_ref();
        let plan = CompiledPlan::compile(base_city, days, schedule);

        #[cfg(not(target_arch = "wasm32"))]
        let (base_metrics, cand_metrics) = {
            let total_work = plan
                .work_units(base_city.quarters.len())
                .saturating_mul(candidates.len().saturating_add(1));
            let workers = if total_work >= PARALLEL_WORK_THRESHOLD {
                std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(MAX_PARALLEL_WORKERS)
                    .min(candidates.len().saturating_add(1))
            } else {
                1
            };
            if workers >= 2 {
                evaluate_metrics_batch_parallel(base_city, &plan, candidates, workers)
            } else {
                evaluate_metrics_batch_serial(base_city, &plan, candidates)
            }
        };
        #[cfg(target_arch = "wasm32")]
        let (base_metrics, cand_metrics) =
            evaluate_metrics_batch_serial(base_city, &plan, candidates);

        let mut outcomes: Vec<PolicyOutcome> = candidates
            .iter()
            .zip(cand_metrics)
            .map(|(cand, alt_metrics)| PolicyOutcome {
                name: cand.name.to_owned(),
                diff: diff_from_metrics(base_metrics, alt_metrics),
                final_population: clamp_i128_to_u64(alt_metrics.total_pop),
                final_shortages: clamp_i128_to_u64(alt_metrics.total_shortages),
                final_households_cents: alt_metrics.total_households_cents,
                final_food_stock: alt_metrics.total_food_stock,
                pareto_optimal: false,
            })
            .collect();

        for i in 0..outcomes.len() {
            let dominated = (0..outcomes.len()).any(|j| i != j && dominates(&outcomes[j], &outcomes[i]));
            outcomes[i].pareto_optimal = !dominated;
        }
        outcomes
    }

    /// Computes finite-difference macro sensitivity to citywide treasury-stimulus
    /// (`stimulus_step_cents`) and daily-wage (`wage_step_cents`) shocks over `days`
    /// using a single shared baseline and compiled event batches, preserving strict
    /// zero-sum cash conservation (`cash_drift == 0`).
    #[must_use]
    pub fn shock_sensitivity_gradient(
        &self,
        days: u32,
        schedule: &EventSchedule,
        stimulus_step_cents: i64,
        wage_step_cents: i64,
    ) -> ShockSensitivity {
        let stim_shocks = [CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: stimulus_step_cents,
        }];
        let wage_shocks = [CounterfactualShock::WageDelta {
            quarter_mod: 0,
            delta_cents: wage_step_cents,
        }];
        let candidates = [
            PolicyCandidate {
                name: "stimulus",
                shocks: &stim_shocks,
            },
            PolicyCandidate {
                name: "wage",
                shocks: &wage_shocks,
            },
        ];
        let outcomes = self.evaluate_policy_batch(days, schedule, &candidates);
        let stim = outcomes[0].diff;
        let wage = outcomes[1].diff;
        let cash_drift = stim
            .baseline_cash_drift
            .saturating_abs()
            .saturating_add(stim.fork_cash_drift.saturating_abs())
            .saturating_add(wage.fork_cash_drift.saturating_abs());
        ShockSensitivity {
            stimulus_step_cents,
            wage_step_cents,
            stimulus_delta_households_cents: stim.delta_households_cents,
            stimulus_delta_merchants_cents: stim.delta_merchants_cents,
            stimulus_delta_food_stock: stim.delta_food_stock,
            stimulus_delta_shortages: stim.delta_shortages,
            wage_delta_households_cents: wage.delta_households_cents,
            wage_delta_merchants_cents: wage.delta_merchants_cents,
            wage_delta_food_stock: wage.delta_food_stock,
            wage_delta_shortages: wage.delta_shortages,
            cash_drift,
        }
    }

    /// Computes an exact macro [`CounterfactualDiff`] (`fork - baseline`) between two cities.
    #[must_use]
    pub fn diff_cities(baseline: &TimeCrystalCity, fork: &TimeCrystalCity) -> CounterfactualDiff {
        diff_from_metrics(CityMetrics::from_city(baseline), CityMetrics::from_city(fork))
    }

    /// Deterministic FNV-1a 64-bit checksum over every quarter in `city` and `audit_ledger`.
    #[must_use]
    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, &self.audit_ledger.checksum().to_le_bytes());
        mix(&mut h, &(self.city.quarters.len() as u64).to_le_bytes());
        for q in &self.city.quarters {
            mix(&mut h, &q.town.to_le_bytes());
            mix(&mut h, &q.population.to_le_bytes());
            mix(&mut h, &q.day.to_le_bytes());
            mix(&mut h, &q.food_stock.to_le_bytes());
            mix(&mut h, &q.daily_food_produced.to_le_bytes());
            mix(&mut h, &q.daily_wages_cents.to_le_bytes());
            mix(&mut h, &q.daily_rent_cents.to_le_bytes());
            mix(&mut h, &q.households_cents.to_le_bytes());
            mix(&mut h, &q.merchants_cents.to_le_bytes());
            mix(&mut h, &q.incidents.to_le_bytes());
            mix(&mut h, &q.shortages.to_le_bytes());
            mix(&mut h, &q.delta_cents().to_le_bytes());
        }
        h
    }

    fn record_audit(&mut self, kind: u32, force_marker: bool) {
        let kpis = CityMetrics::from_city(&self.city).kpi_slots();
        let cause_id = self.audit_ledger.tick().saturating_add(1);
        let mut any_written = false;
        for (slot, &val) in kpis.iter().enumerate() {
            if self.audit_ledger.state().get(slot).copied() != Some(val) {
                let _ = self.audit_ledger.apply(cause_id, slot, kind, val);
                any_written = true;
            }
        }
        if !any_written && force_marker {
            let _ = self
                .audit_ledger
                .apply(cause_id, SLOT_DAY, kind, kpis[SLOT_DAY]);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CityMetrics {
    day: u32,
    total_pop: i128,
    total_households_cents: i128,
    total_merchants_cents: i128,
    total_food_stock: i128,
    total_shortages: i128,
    total_incidents: i128,
    cash_drift: i128,
}

impl CityMetrics {
    fn from_city(city: &TimeCrystalCity) -> Self {
        let mut m = Self::default();
        for q in &city.quarters {
            if q.day > m.day {
                m.day = q.day;
            }
            m.total_pop = m.total_pop.saturating_add(i128::from(q.population));
            m.total_households_cents = m
                .total_households_cents
                .saturating_add(i128::from(q.households_cents));
            m.total_merchants_cents = m
                .total_merchants_cents
                .saturating_add(i128::from(q.merchants_cents));
            m.total_food_stock = m.total_food_stock.saturating_add(i128::from(q.food_stock));
            m.total_shortages = m.total_shortages.saturating_add(i128::from(q.shortages));
            m.total_incidents = m.total_incidents.saturating_add(i128::from(q.incidents));
            m.cash_drift = m.cash_drift.saturating_add(q.delta_cents());
        }
        m
    }

    fn kpi_slots(&self) -> [i64; 6] {
        let mut slots = [0_i64; 6];
        slots[SLOT_POPULATION] = clamp_i128_to_i64(self.total_pop);
        slots[SLOT_HOUSEHOLDS_CENTS] = clamp_i128_to_i64(self.total_households_cents);
        slots[SLOT_MERCHANTS_CENTS] = clamp_i128_to_i64(self.total_merchants_cents);
        slots[SLOT_SHORTAGES] = clamp_i128_to_i64(self.total_shortages);
        slots[SLOT_INCIDENTS] = clamp_i128_to_i64(self.total_incidents);
        slots[SLOT_DAY] = i64::from(self.day);
        slots
    }
}

#[inline]
const fn clamp_i128_to_i64(v: i128) -> i64 {
    if v > i64::MAX as i128 {
        i64::MAX
    } else if v < i64::MIN as i128 {
        i64::MIN
    } else {
        v as i64
    }
}

#[inline]
const fn clamp_i128_to_u64(v: i128) -> u64 {
    if v <= 0 {
        0
    } else if v > u64::MAX as i128 {
        u64::MAX
    } else {
        v as u64
    }
}

#[inline]
fn diff_from_metrics(base: CityMetrics, alt: CityMetrics) -> CounterfactualDiff {
    CounterfactualDiff {
        baseline_day: base.day,
        fork_day: alt.day,
        delta_population: alt.total_pop.saturating_sub(base.total_pop),
        delta_households_cents: alt
            .total_households_cents
            .saturating_sub(base.total_households_cents),
        delta_merchants_cents: alt
            .total_merchants_cents
            .saturating_sub(base.total_merchants_cents),
        delta_food_stock: alt.total_food_stock.saturating_sub(base.total_food_stock),
        delta_shortages: clamp_i128_to_i64(
            alt.total_shortages.saturating_sub(base.total_shortages),
        ),
        delta_incidents: clamp_i128_to_i64(
            alt.total_incidents.saturating_sub(base.total_incidents),
        ),
        baseline_cash_drift: base.cash_drift,
        fork_cash_drift: alt.cash_drift,
    }
}

#[inline]
fn policy_objectives(outcome: &PolicyOutcome) -> (i128, i128, i128) {
    (
        outcome.final_households_cents,
        outcome.final_food_stock,
        -i128::from(outcome.final_shortages),
    )
}

#[inline]
fn dominates(a: &PolicyOutcome, b: &PolicyOutcome) -> bool {
    let (ah, af, as_) = policy_objectives(a);
    let (bh, bf, bs) = policy_objectives(b);
    ah >= bh && af >= bf && as_ >= bs && (ah > bh || af > bf || as_ > bs)
}

fn apply_shock_to_city(city: &mut TimeCrystalCity, shock: CounterfactualShock) {
    match shock {
        CounterfactualShock::WageDelta {
            quarter_mod,
            delta_cents,
        } => {
            for q in &mut city.quarters {
                if quarter_mod == 0 || q.town % quarter_mod == 0 {
                    q.daily_wages_cents = q.daily_wages_cents.saturating_add(delta_cents).max(0);
                }
            }
        }
        CounterfactualShock::RentDelta {
            quarter_mod,
            delta_cents,
        } => {
            for q in &mut city.quarters {
                if quarter_mod == 0 || q.town % quarter_mod == 0 {
                    q.daily_rent_cents = q.daily_rent_cents.saturating_add(delta_cents).max(0);
                }
            }
        }
        CounterfactualShock::FoodProductionDelta {
            quarter_mod,
            delta_units,
        } => {
            for q in &mut city.quarters {
                if quarter_mod == 0 || q.town % quarter_mod == 0 {
                    let next = (i64::from(q.daily_food_produced) + i64::from(delta_units))
                        .clamp(0, i64::from(u32::MAX)) as u32;
                    q.daily_food_produced = next;
                }
            }
        }
        CounterfactualShock::TreasuryStimulus { per_quarter_cents } => {
            let amount = i128::from(per_quarter_cents);
            if amount >= 0 {
                for q in &mut city.quarters {
                    let max_send = i128::from(q.merchants_cents.max(0));
                    let max_recv =
                        (i128::from(i64::MAX) - i128::from(q.households_cents)).max(0);
                    let pay = amount.min(max_send).min(max_recv) as i64;
                    q.merchants_cents -= pay;
                    q.households_cents += pay;
                }
            } else {
                let owed = amount.saturating_neg();
                for q in &mut city.quarters {
                    let max_send = i128::from(q.households_cents.max(0));
                    let max_recv =
                        (i128::from(i64::MAX) - i128::from(q.merchants_cents)).max(0);
                    let pay = owed.min(max_send).min(max_recv) as i64;
                    q.households_cents -= pay;
                    q.merchants_cents += pay;
                }
            }
        }
        CounterfactualShock::CitywideRationShock { units_lost } => {
            if units_lost > 0 {
                for q in &mut city.quarters {
                    q.food_stock = q.food_stock.saturating_sub(units_lost);
                    if q.food_stock == 0 {
                        q.shortages = q.shortages.saturating_add(1);
                    }
                }
            }
        }
    }
}

/// Bit-exact per-day coalesced event summary compiled once from a sorted
/// [`EventSchedule`] window and reused across all quarters in both branches.
#[derive(Clone, Copy, Debug)]
struct CompiledDayBatch {
    day: u32,
    event_start: usize,
    event_end: usize,
    pop_delta: i128,
    pop_min_prefix: i128,
    pop_max_prefix: i128,
    has_pop_events: bool,
    incidents_add: u32,
    shortage_units: u32,
    shortage_count: u32,
}

fn compile_day_batches(in_window: &[RareEvent]) -> Vec<CompiledDayBatch> {
    let mut batches = Vec::new();
    let mut i = 0usize;
    while i < in_window.len() {
        let day = in_window[i].day;
        let start = i;
        let mut pop_delta = 0_i128;
        let mut pop_min_prefix = 0_i128;
        let mut pop_max_prefix = 0_i128;
        let mut has_pop_events = false;
        let mut incidents_add = 0_u32;
        let mut shortage_units = 0_u32;
        let mut shortage_count = 0_u32;

        while i < in_window.len() && in_window[i].day == day {
            match in_window[i].kind {
                RareEventKind::Birth => {
                    has_pop_events = true;
                    pop_delta += 1;
                    if pop_delta > pop_max_prefix {
                        pop_max_prefix = pop_delta;
                    }
                }
                RareEventKind::Death => {
                    has_pop_events = true;
                    pop_delta -= 1;
                    if pop_delta < pop_min_prefix {
                        pop_min_prefix = pop_delta;
                    }
                }
                RareEventKind::MajorCrash => {
                    incidents_add = incidents_add.saturating_add(1);
                }
                RareEventKind::Shortage { units } => {
                    shortage_units = shortage_units.saturating_add(units);
                    shortage_count = shortage_count.saturating_add(1);
                }
                RareEventKind::MigrationIn { people } => {
                    has_pop_events = true;
                    pop_delta += i128::from(people);
                    if pop_delta > pop_max_prefix {
                        pop_max_prefix = pop_delta;
                    }
                }
                RareEventKind::MigrationOut { people } => {
                    has_pop_events = true;
                    pop_delta -= i128::from(people);
                    if pop_delta < pop_min_prefix {
                        pop_min_prefix = pop_delta;
                    }
                }
            }
            i += 1;
        }

        batches.push(CompiledDayBatch {
            day,
            event_start: start,
            event_end: i,
            pop_delta,
            pop_min_prefix,
            pop_max_prefix,
            has_pop_events,
            incidents_add,
            shortage_units,
            shortage_count,
        });
    }
    batches
}

fn advance_quarters_compiled(
    quarters: &mut [TimeCrystalQuarter],
    target_day: u32,
    in_window: &[RareEvent],
    batches: &[CompiledDayBatch],
) {
    let empty = EventSchedule::default();
    for q in quarters {
        for batch in batches {
            let step = batch.day.saturating_sub(q.day);
            if step > 0 {
                q.fast_forward_scheduled(step, &empty);
            }
            if batch.has_pop_events {
                let p0 = i128::from(q.population);
                if p0 + batch.pop_min_prefix >= 0
                    && p0 + batch.pop_max_prefix <= i128::from(u32::MAX)
                {
                    q.population = (p0 + batch.pop_delta) as u32;
                } else {
                    for ev in &in_window[batch.event_start..batch.event_end] {
                        match ev.kind {
                            RareEventKind::Birth => {
                                q.population = q.population.saturating_add(1);
                            }
                            RareEventKind::Death => {
                                q.population = q.population.saturating_sub(1);
                            }
                            RareEventKind::MigrationIn { people } => {
                                q.population = q.population.saturating_add(people);
                            }
                            RareEventKind::MigrationOut { people } => {
                                q.population = q.population.saturating_sub(people);
                            }
                            RareEventKind::MajorCrash | RareEventKind::Shortage { .. } => {}
                        }
                    }
                }
            }
            if batch.incidents_add > 0 {
                q.incidents = q.incidents.saturating_add(batch.incidents_add);
            }
            if batch.shortage_count > 0 {
                q.food_stock = q.food_stock.saturating_sub(batch.shortage_units);
                q.shortages = q.shortages.saturating_add(batch.shortage_count);
            }
        }
        let tail = target_day.saturating_sub(q.day);
        if tail > 0 {
            q.fast_forward_scheduled(tail, &empty);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn advance_pair_parallel(
    baseline: &mut [TimeCrystalQuarter],
    fork: &mut [TimeCrystalQuarter],
    target_day: u32,
    in_window: &[RareEvent],
    batches: &[CompiledDayBatch],
    workers: usize,
) {
    let per_side = (workers / 2).max(1);
    let base_chunk_len = baseline.len().div_ceil(per_side).max(1);
    let fork_chunk_len = fork.len().div_ceil(per_side).max(1);
    std::thread::scope(|s| {
        let mut base_iter = baseline.chunks_mut(base_chunk_len);
        let local_chunk = base_iter.next();
        for chunk in base_iter {
            s.spawn(move || {
                advance_quarters_compiled(chunk, target_day, in_window, batches);
            });
        }
        for chunk in fork.chunks_mut(fork_chunk_len) {
            s.spawn(move || {
                advance_quarters_compiled(chunk, target_day, in_window, batches);
            });
        }
        if let Some(chunk) = local_chunk {
            advance_quarters_compiled(chunk, target_day, in_window, batches);
        }
    });
}

fn advance_counterfactual_pair(
    baseline: &mut TimeCrystalCity,
    fork: &mut TimeCrystalCity,
    days: u32,
    schedule: &EventSchedule,
) {
    if days == 0 {
        return;
    }
    let Some(first) = baseline.quarters.first() else {
        return;
    };
    let common_day = first.day;
    let uniform = baseline.quarters.iter().all(|q| q.day == common_day)
        && fork.quarters.iter().all(|q| q.day == common_day);
    if !uniform {
        baseline.step_days_scheduled(days, schedule);
        fork.step_days_scheduled(days, schedule);
        return;
    }
    let target_day = common_day.saturating_add(days);
    if target_day == common_day {
        return;
    }
    let in_window = schedule.in_window(common_day, target_day);
    if in_window.is_empty() {
        let empty = EventSchedule::default();
        let step = target_day - common_day;
        for q in &mut baseline.quarters {
            q.fast_forward_scheduled(step, &empty);
        }
        for q in &mut fork.quarters {
            q.fast_forward_scheduled(step, &empty);
        }
        return;
    }
    let batches = compile_day_batches(in_window);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let total_work = baseline.quarters.len().saturating_mul(batches.len());
        if total_work >= PARALLEL_WORK_THRESHOLD {
            let workers = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(MAX_PARALLEL_WORKERS);
            if workers >= 2 {
                advance_pair_parallel(
                    &mut baseline.quarters,
                    &mut fork.quarters,
                    target_day,
                    in_window,
                    &batches,
                    workers,
                );
                return;
            }
        }
    }
    advance_quarters_compiled(&mut baseline.quarters, target_day, in_window, &batches);
    advance_quarters_compiled(&mut fork.quarters, target_day, in_window, &batches);
}

enum CompiledPlan<'a> {
    NoOp,
    UniformNoEvents {
        step: u32,
    },
    UniformBatched {
        target_day: u32,
        in_window: &'a [RareEvent],
        batches: Vec<CompiledDayBatch>,
    },
    Heterogeneous {
        days: u32,
        schedule: &'a EventSchedule,
    },
}

impl<'a> CompiledPlan<'a> {
    fn compile(city: &TimeCrystalCity, days: u32, schedule: &'a EventSchedule) -> Self {
        if days == 0 {
            return Self::NoOp;
        }
        let Some(first) = city.quarters.first() else {
            return Self::NoOp;
        };
        let common_day = first.day;
        if !city.quarters.iter().all(|q| q.day == common_day) {
            return Self::Heterogeneous { days, schedule };
        }
        let target_day = common_day.saturating_add(days);
        if target_day == common_day {
            return Self::NoOp;
        }
        let in_window = schedule.in_window(common_day, target_day);
        if in_window.is_empty() {
            Self::UniformNoEvents {
                step: target_day - common_day,
            }
        } else {
            Self::UniformBatched {
                target_day,
                in_window,
                batches: compile_day_batches(in_window),
            }
        }
    }

    fn advance_city(&self, city: &mut TimeCrystalCity) {
        match self {
            Self::NoOp => {}
            Self::UniformNoEvents { step } => {
                let empty = EventSchedule::default();
                for q in &mut city.quarters {
                    q.fast_forward_scheduled(*step, &empty);
                }
            }
            Self::UniformBatched {
                target_day,
                in_window,
                batches,
            } => {
                advance_quarters_compiled(&mut city.quarters, *target_day, in_window, batches);
            }
            Self::Heterogeneous { days, schedule } => {
                city.step_days_scheduled(*days, schedule);
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn work_units(&self, quarter_count: usize) -> usize {
        match self {
            Self::NoOp => 0,
            Self::UniformNoEvents { .. } | Self::Heterogeneous { .. } => quarter_count,
            Self::UniformBatched { batches, .. } => quarter_count.saturating_mul(batches.len()),
        }
    }
}

fn run_baseline_metrics(base_city: &TimeCrystalCity, plan: &CompiledPlan<'_>) -> CityMetrics {
    let mut baseline = base_city.clone();
    plan.advance_city(&mut baseline);
    CityMetrics::from_city(&baseline)
}

fn run_candidate_metrics(
    base_city: &TimeCrystalCity,
    plan: &CompiledPlan<'_>,
    cand: &PolicyCandidate<'_>,
) -> CityMetrics {
    let mut fork = base_city.clone();
    for &shock in cand.shocks {
        apply_shock_to_city(&mut fork, shock);
    }
    plan.advance_city(&mut fork);
    CityMetrics::from_city(&fork)
}

fn evaluate_metrics_batch_serial(
    base_city: &TimeCrystalCity,
    plan: &CompiledPlan<'_>,
    candidates: &[PolicyCandidate<'_>],
) -> (CityMetrics, Vec<CityMetrics>) {
    let base_metrics = run_baseline_metrics(base_city, plan);
    let cand_metrics = candidates
        .iter()
        .map(|cand| run_candidate_metrics(base_city, plan, cand))
        .collect();
    (base_metrics, cand_metrics)
}

#[cfg(not(target_arch = "wasm32"))]
fn evaluate_metrics_batch_parallel(
    base_city: &TimeCrystalCity,
    plan: &CompiledPlan<'_>,
    candidates: &[PolicyCandidate<'_>],
    workers: usize,
) -> (CityMetrics, Vec<CityMetrics>) {
    let cand_workers = (workers - 1).max(1).min(candidates.len());
    let chunk_len = candidates.len().div_ceil(cand_workers).max(1);
    std::thread::scope(|s| {
        let base_handle = s.spawn(move || run_baseline_metrics(base_city, plan));
        let mut chunks = candidates.chunks(chunk_len);
        let first_chunk = chunks.next();
        let handles: Vec<_> = chunks
            .map(|chunk| {
                s.spawn(move || {
                    chunk
                        .iter()
                        .map(|cand| run_candidate_metrics(base_city, plan, cand))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut cand_metrics = Vec::with_capacity(candidates.len());
        if let Some(chunk) = first_chunk {
            for cand in chunk {
                cand_metrics.push(run_candidate_metrics(base_city, plan, cand));
            }
        }
        for handle in handles {
            match handle.join() {
                Ok(part) => cand_metrics.extend(part),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        let base_metrics = match base_handle.join() {
            Ok(metrics) => metrics,
            Err(payload) => std::panic::resume_unwind(payload),
        };
        (base_metrics, cand_metrics)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_cow_shares_checkpoints_and_detaches_on_write() {
        let city = TimeCrystalCity::metropolis(4, 1_000);
        let mut tl = TimeCrystalTimeline::new(city);
        assert!(Arc::ptr_eq(&tl.city, &tl.checkpoints[0].1));

        let sched = EventSchedule::default();
        tl.step_days(5, &sched);
        assert!(!Arc::ptr_eq(&tl.city, &tl.checkpoints[0].1));

        let cp1 = tl.checkpoint();
        assert!(Arc::ptr_eq(&tl.city, &tl.checkpoints[cp1].1));

        let mut fork = tl.fork_at_checkpoint(cp1).expect("cp1 exists");
        assert!(Arc::ptr_eq(&fork.city, &tl.city));
        assert!(Arc::ptr_eq(&fork.checkpoints[0].1, &tl.checkpoints[0].1));
        assert!(Arc::ptr_eq(&fork.checkpoints[cp1].1, &tl.checkpoints[cp1].1));

        fork.apply_shock(CounterfactualShock::TreasuryStimulus {
            per_quarter_cents: 10_000,
        });
        assert!(!Arc::ptr_eq(&fork.city, &tl.city));
        assert!(Arc::ptr_eq(&tl.city, &tl.checkpoints[cp1].1));
        assert!(Arc::ptr_eq(&fork.checkpoints[cp1].1, &tl.checkpoints[cp1].1));

        assert!(fork.rewind_to_checkpoint(0));
        assert!(Arc::ptr_eq(&fork.city, &tl.checkpoints[0].1));
    }
}
