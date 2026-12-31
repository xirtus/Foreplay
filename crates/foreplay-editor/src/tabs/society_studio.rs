// SPDX-License-Identifier: GPL-3.0-only
//! Society Studio Dock — Live Eris Counterfactual Oracle, Pareto Policy Evaluator,
//! `CausalLedger` `Ctrl+Z` Audit Trail & Real-Time `SocietyRuntime` Telemetry (`foreplay-editor`).
//!
//! Backed directly by live `foreplay_player::foreplay_eris::society` engines:
//! - [`TimeCrystalTimeline`] & [`TimeCrystalCity`] (`80 B`/quarter, `O(1)` copy-on-write checkpoints)
//! - [`CounterfactualShock`], [`PolicyCandidate`], [`PolicyOutcome`], and [`ShockSensitivity`]
//! - [`CausalLedger`] (`32 B` reversible `Ctrl+Z` deltas with bit-exact [`CausalLedger::rewind_to`])
//! - [`SocietyRuntime`] (road-graph traffic, `TownMedia` memetics, `DualCultureField`, and
//!   closed-loop inverse-square crowd acoustics)
//!
//! Every forecast, rewind, and runtime step measures real wall-clock execution via
//! [`std::time::Instant::now`] — zero hardcoded timings, zero mock structs, zero `unsafe`.

#![forbid(unsafe_code)]

use std::time::Instant;

use egui::{
    Button, CornerRadius, DragValue, Frame, Grid, Key, Margin, ProgressBar, RichText, ScrollArea,
    Slider, Stroke, Ui, Vec2,
};
use foreplay_player::foreplay_eris::society::timeline::{
    PolicyCandidate, PolicyOutcome, ShockSensitivity,
};
use foreplay_player::foreplay_eris::society::{
    CausalLedger, CounterfactualDiff, CounterfactualShock, DualCultureField, EventSchedule,
    HostIncident, RareEvent, RareEventKind, SupplyLedger, TimeCrystalCity, TimeCrystalTimeline,
};
use foreplay_player::society_runtime::{SocietyRuntime, SocietyRuntimeReceipt};

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_ERROR_RED,
    COLOR_SUCCESS_GREEN, COLOR_WARN_YELLOW, STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_BORDER,
    STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Default metropolis quarter count for a new [`SocietyStudioTab`].
pub const DEFAULT_STUDIO_QUARTERS: usize = 16;
/// Default population per quarter for a new [`SocietyStudioTab`].
pub const DEFAULT_STUDIO_POP_PER_QUARTER: u32 = 1_000;
/// Default counterfactual forecast horizon in simulated days.
pub const DEFAULT_STUDIO_FORECAST_DAYS: u32 = 90;

/// Maximum quarters permitted by interactive metropolis rebuilds.
pub const MAX_STUDIO_QUARTERS: usize = 4_096;
/// Maximum residents per quarter permitted by interactive metropolis rebuilds.
pub const MAX_STUDIO_POP_PER_QUARTER: u32 = 1_000_000;
/// Maximum forecast horizon in simulated days (100 years).
pub const MAX_STUDIO_FORECAST_DAYS: u32 = 36_500;

/// `CausalLedger` slot index for `wage_delta_cents`.
pub const LEDGER_SLOT_WAGE_DELTA: usize = 0;
/// `CausalLedger` slot index for `rent_delta_cents`.
pub const LEDGER_SLOT_RENT_DELTA: usize = 1;
/// `CausalLedger` slot index for `food_delta_units`.
pub const LEDGER_SLOT_FOOD_DELTA: usize = 2;
/// `CausalLedger` slot index for `stimulus_per_quarter_cents`.
pub const LEDGER_SLOT_STIMULUS: usize = 3;
/// `CausalLedger` slot index for `forecast_days`.
pub const LEDGER_SLOT_FORECAST_DAYS: usize = 4;
/// `CausalLedger` slot index for `ration_units_lost`.
pub const LEDGER_SLOT_RATION_LOSS: usize = 5;
/// Total number of reversible control slots tracked in the studio's [`CausalLedger`].
pub const LEDGER_SLOT_COUNT: usize = 6;

const DEFAULT_STUDIO_SEED: u64 = 0xE215_50C1_E770_0005;
const RUNTIME_EDGES: usize = 16;
const RUNTIME_TOWNS: u16 = 4;
const RUNTIME_LISTENER_DISTANCE_M: f32 = 45.0;

#[inline]
fn sanitize_nonneg_ms(ms: f32) -> f32 {
    if ms.is_finite() && ms > 0.0 { ms } else { 0.0 }
}

fn clamp_quarters(quarters: usize) -> usize {
    quarters.clamp(1, MAX_STUDIO_QUARTERS)
}

fn clamp_pop_per_quarter(pop: u32) -> u32 {
    pop.clamp(10, MAX_STUDIO_POP_PER_QUARTER)
}

fn build_studio_schedule(seed: u64) -> EventSchedule {
    let shift = (seed % 5) as u32;
    EventSchedule::from_vec(vec![
        RareEvent {
            day: 7 + shift,
            kind: RareEventKind::Birth,
        },
        RareEvent {
            day: 14 + shift,
            kind: RareEventKind::MajorCrash,
        },
        RareEvent {
            day: 30 + shift,
            kind: RareEventKind::MigrationIn { people: 12 },
        },
        RareEvent {
            day: 45 + shift,
            kind: RareEventKind::Shortage { units: 60 },
        },
        RareEvent {
            day: 60 + shift,
            kind: RareEventKind::Death,
        },
        RareEvent {
            day: 90 + shift,
            kind: RareEventKind::MigrationIn { people: 8 },
        },
        RareEvent {
            day: 180 + shift,
            kind: RareEventKind::MajorCrash,
        },
        RareEvent {
            day: 365 + shift,
            kind: RareEventKind::Shortage { units: 120 },
        },
    ])
}

fn build_default_runtime(seed: u64) -> SocietyRuntime {
    let ledger = SupplyLedger::new(500_000, 1_200_000, 800_000, 1_000);
    let mut runtime = SocietyRuntime::new(RUNTIME_EDGES, RUNTIME_TOWNS, ledger, seed);
    let _ = runtime.seed_commuters(48);
    runtime
}

/// Clean headless verification snapshot emitted by [`SocietyStudioTab::headless_snapshot`].
#[derive(Clone, Debug, PartialEq)]
pub struct SocietyStudioSnapshot {
    pub quarters: usize,
    pub pop_per_quarter: u32,
    pub total_population: u64,
    pub forecast_days: u32,
    pub timeline_day: u32,
    pub timeline_checkpoints: usize,
    pub timeline_checksum: u64,
    pub timeline_cash_drift_cents: i128,
    pub ledger_tick: u32,
    pub ledger_entries: usize,
    pub ledger_checksum: u64,
    pub last_forecast_ms: f32,
    pub last_rewind_ms: f32,
    pub forecast_runs: u64,
    pub last_diff: Option<CounterfactualDiff>,
    pub cash_conserved: bool,
    pub policy_count: usize,
    pub pareto_optimal_count: usize,
    pub policy_outcomes: Vec<PolicyOutcome>,
    pub last_sensitivity: Option<ShockSensitivity>,
    pub runtime_receipt: SocietyRuntimeReceipt,
    pub dual_culture_active_load: f32,
}

/// Live Eris Society Studio editor tab uniting counterfactual metropolis forecasting,
/// Pareto policy-batch comparison, `Ctrl+Z` reversible [`CausalLedger`] edits, and
/// real-time [`SocietyRuntime`] traffic/media/acoustics telemetry.
#[derive(Clone, Debug)]
pub struct SocietyStudioTab {
    /// Daily wage intervention applied per matching quarter (in cents).
    pub wage_delta_cents: i64,
    /// Daily rent intervention applied per matching quarter (in cents).
    pub rent_delta_cents: i64,
    /// Daily food production delta applied per matching quarter (in units).
    pub food_delta_units: i32,
    /// Zero-sum treasury stimulus transferred per quarter (in cents).
    pub stimulus_per_quarter_cents: i64,
    /// Optional citywide ration stock loss applied before forecast.
    pub ration_units_lost: u32,
    /// Quarter filter modulus (`0` = all quarters, `k > 0` = quarters where `town % k == 0`).
    pub quarter_mod: u16,
    /// Counterfactual forecast horizon in simulated days.
    pub forecast_days: u32,
    /// Target metropolis quarter count.
    pub quarters: usize,
    /// Target residents per quarter.
    pub pop_per_quarter: u32,
    /// Active town index inspected in the live [`SocietyRuntime`] telemetry panel.
    pub selected_town: u16,
    /// Latest interactive status banner message.
    pub status_message: Option<String>,

    built_quarters: usize,
    built_pop_per_quarter: u32,
    timeline: TimeCrystalTimeline,
    schedule: EventSchedule,
    edit_ledger: CausalLedger,
    runtime: SocietyRuntime,
    last_diff: Option<CounterfactualDiff>,
    policy_outcomes: Vec<PolicyOutcome>,
    last_sensitivity: Option<ShockSensitivity>,
    last_forecast_ms: f32,
    last_rewind_ms: f32,
    last_runtime_step_ms: f32,
    forecast_runs: u64,
    next_cause_id: u32,
    incident_edge: u32,
}

impl Default for SocietyStudioTab {
    fn default() -> Self {
        Self::new()
    }
}

impl SocietyStudioTab {
    /// Creates a live [`SocietyStudioTab`] with a 16-quarter, 16,000-resident
    /// [`TimeCrystalCity`] metropolis, reversible [`CausalLedger`], and live [`SocietyRuntime`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_metropolis(DEFAULT_STUDIO_QUARTERS, DEFAULT_STUDIO_POP_PER_QUARTER)
    }

    /// Creates a live [`SocietyStudioTab`] backed by a metropolis of `quarters × pop_per_quarter`
    /// residents (clamped to safe interactive bounds).
    #[must_use]
    pub fn with_metropolis(quarters: usize, pop_per_quarter: u32) -> Self {
        let q_clamped = clamp_quarters(quarters);
        let pop_clamped = clamp_pop_per_quarter(pop_per_quarter);
        let city = TimeCrystalCity::metropolis(q_clamped, pop_clamped);
        let timeline = TimeCrystalTimeline::new(city);
        let schedule = build_studio_schedule(DEFAULT_STUDIO_SEED);

        let wage_delta_cents = 500_i64;
        let rent_delta_cents = -250_i64;
        let food_delta_units = 25_i32;
        let stimulus_per_quarter_cents = 25_000_i64;
        let forecast_days = DEFAULT_STUDIO_FORECAST_DAYS;
        let ration_units_lost = 0_u32;

        let edit_ledger = CausalLedger::new(vec![
            wage_delta_cents,
            rent_delta_cents,
            i64::from(food_delta_units),
            stimulus_per_quarter_cents,
            i64::from(forecast_days),
            i64::from(ration_units_lost),
        ]);

        Self {
            wage_delta_cents,
            rent_delta_cents,
            food_delta_units,
            stimulus_per_quarter_cents,
            ration_units_lost,
            quarter_mod: 0,
            forecast_days,
            quarters: q_clamped,
            pop_per_quarter: pop_clamped,
            selected_town: 0,
            status_message: None,
            built_quarters: q_clamped,
            built_pop_per_quarter: pop_clamped,
            timeline,
            schedule,
            edit_ledger,
            runtime: build_default_runtime(DEFAULT_STUDIO_SEED),
            last_diff: None,
            policy_outcomes: Vec::new(),
            last_sensitivity: None,
            last_forecast_ms: 0.0,
            last_rewind_ms: 0.0,
            last_runtime_step_ms: 0.0,
            forecast_runs: 0,
            next_cause_id: 1,
            incident_edge: 0,
        }
    }

    /// Rebuilds the underlying [`TimeCrystalCity`] & [`TimeCrystalTimeline`] from the current
    /// `quarters` and `pop_per_quarter` settings.
    pub fn rebuild_metropolis(&mut self) {
        let q_clamped = clamp_quarters(self.quarters);
        let pop_clamped = clamp_pop_per_quarter(self.pop_per_quarter);
        self.quarters = q_clamped;
        self.pop_per_quarter = pop_clamped;
        self.built_quarters = q_clamped;
        self.built_pop_per_quarter = pop_clamped;

        let city = TimeCrystalCity::metropolis(q_clamped, pop_clamped);
        let total_pop = city.total_population();
        self.timeline = TimeCrystalTimeline::new(city);
        self.last_diff = None;
        self.policy_outcomes.clear();
        self.last_sensitivity = None;
        self.status_message = Some(format!(
            "Rebuilt metropolis: {} quarters × {} pop = {} residents (0¢ drift)",
            q_clamped, pop_clamped, total_pop
        ));
    }

    /// Builds the ordered [`CounterfactualShock`] list corresponding to current studio controls.
    #[must_use]
    pub fn active_shocks(&self) -> Vec<CounterfactualShock> {
        let mut shocks = Vec::with_capacity(5);
        if self.wage_delta_cents != 0 {
            shocks.push(CounterfactualShock::WageDelta {
                quarter_mod: self.quarter_mod,
                delta_cents: self.wage_delta_cents,
            });
        }
        if self.rent_delta_cents != 0 {
            shocks.push(CounterfactualShock::RentDelta {
                quarter_mod: self.quarter_mod,
                delta_cents: self.rent_delta_cents,
            });
        }
        if self.food_delta_units != 0 {
            shocks.push(CounterfactualShock::FoodProductionDelta {
                quarter_mod: self.quarter_mod,
                delta_units: self.food_delta_units,
            });
        }
        if self.stimulus_per_quarter_cents != 0 {
            shocks.push(CounterfactualShock::TreasuryStimulus {
                per_quarter_cents: self.stimulus_per_quarter_cents,
            });
        }
        if self.ration_units_lost > 0 {
            shocks.push(CounterfactualShock::CitywideRationShock {
                units_lost: self.ration_units_lost,
            });
        }
        shocks
    }

    /// Runs a real counterfactual simulation (`simulate_counterfactual`), a 5-policy Pareto batch
    /// (`evaluate_policy_batch`), and a finite-difference gradient (`shock_sensitivity_gradient`)
    /// on the live [`TimeCrystalTimeline`], recording real measured `Instant::now()` milliseconds.
    pub fn run_forecast(&mut self) -> CounterfactualDiff {
        self.ensure_metropolis_synced();
        let started = Instant::now();
        let days = self.forecast_days.min(MAX_STUDIO_FORECAST_DAYS);
        let active_shocks = self.active_shocks();

        let (_baseline_end, _fork_end, diff) =
            self.timeline
                .simulate_counterfactual(days, &self.schedule, &active_shocks);

        let wage_food_shocks = [
            CounterfactualShock::WageDelta {
                quarter_mod: 0,
                delta_cents: 500,
            },
            CounterfactualShock::FoodProductionDelta {
                quarter_mod: 0,
                delta_units: 40,
            },
        ];
        let rent_stim_shocks = [
            CounterfactualShock::RentDelta {
                quarter_mod: 0,
                delta_cents: -400,
            },
            CounterfactualShock::TreasuryStimulus {
                per_quarter_cents: 50_000,
            },
        ];
        let austerity_shocks = [
            CounterfactualShock::WageDelta {
                quarter_mod: 0,
                delta_cents: -300,
            },
            CounterfactualShock::TreasuryStimulus {
                per_quarter_cents: -25_000,
            },
            CounterfactualShock::CitywideRationShock { units_lost: 150 },
        ];
        let candidates = [
            PolicyCandidate {
                name: "Status Quo (Baseline)",
                shocks: &[],
            },
            PolicyCandidate {
                name: "Custom Shock Bundle",
                shocks: &active_shocks,
            },
            PolicyCandidate {
                name: "Wage & Food Boost",
                shocks: &wage_food_shocks,
            },
            PolicyCandidate {
                name: "Rent Relief + Stimulus",
                shocks: &rent_stim_shocks,
            },
            PolicyCandidate {
                name: "Austerity / Rationing",
                shocks: &austerity_shocks,
            },
        ];
        let outcomes = self
            .timeline
            .evaluate_policy_batch(days, &self.schedule, &candidates);

        let stim_step = if self.stimulus_per_quarter_cents != 0 {
            self.stimulus_per_quarter_cents
        } else {
            10_000
        };
        let wage_step = if self.wage_delta_cents != 0 {
            self.wage_delta_cents
        } else {
            500
        };
        let sensitivity =
            self.timeline
                .shock_sensitivity_gradient(days, &self.schedule, stim_step, wage_step);

        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.last_forecast_ms = sanitize_nonneg_ms(elapsed_ms);
        self.last_diff = Some(diff);
        self.policy_outcomes = outcomes;
        self.last_sensitivity = Some(sensitivity);
        self.forecast_runs = self.forecast_runs.saturating_add(1);

        let pareto_count = self
            .policy_outcomes
            .iter()
            .filter(|o| o.pareto_optimal)
            .count();
        self.status_message = Some(format!(
            "Forecast {days}d across {} pop in {:.3} ms ({pareto_count}/{} Pareto, cash_conserved={})",
            self.timeline.city().total_population(),
            self.last_forecast_ms,
            self.policy_outcomes.len(),
            diff.is_cash_conserved() && sensitivity.is_cash_conserved(),
        ));
        diff
    }

    /// Applies one reversible [`CausalLedger`] edit to `slot` (`0..LEDGER_SLOT_COUNT`) and
    /// synchronizes the corresponding studio shock control.
    ///
    /// Returns `false` if `CausalLedger::apply` rejects the slot or tick overflow.
    pub fn apply_ledger_edit(&mut self, cause_id: u32, slot: usize, kind: u32, after: i64) -> bool {
        if !self.edit_ledger.apply(cause_id, slot, kind, after) {
            return false;
        }
        self.sync_controls_from_ledger();
        self.status_message = Some(format!(
            "Ledger edit tick #{} (cause {}, slot {}, kind {} -> {})",
            self.edit_ledger.tick(),
            cause_id,
            slot,
            kind,
            after
        ));
        true
    }

    /// Commits any unsaved changes from the public control fields into the reversible
    /// [`CausalLedger`], returning the number of ledger entries recorded.
    pub fn commit_controls_to_ledger(&mut self, cause_id: u32) -> usize {
        let desired = [
            self.wage_delta_cents,
            self.rent_delta_cents,
            i64::from(self.food_delta_units),
            self.stimulus_per_quarter_cents,
            i64::from(self.forecast_days.min(MAX_STUDIO_FORECAST_DAYS)),
            i64::from(self.ration_units_lost),
        ];
        let mut written = 0usize;
        for (slot, &val) in desired.iter().enumerate() {
            if self.edit_ledger.state().get(slot).copied() != Some(val)
                && self
                    .edit_ledger
                    .apply(cause_id, slot, (slot + 1) as u32, val)
            {
                written += 1;
            }
        }
        if written > 0 {
            self.sync_controls_from_ledger();
            self.status_message = Some(format!(
                "Recorded {written} ledger edit(s) -> tick #{} (checksum {:08x})",
                self.edit_ledger.tick(),
                self.edit_ledger.checksum() as u32,
            ));
        }
        written
    }

    /// Rewinds the most recent [`CausalLedger`] edit (`Ctrl+Z`) via bit-exact
    /// [`CausalLedger::rewind_to`], restoring both ledger state and studio controls.
    ///
    /// Returns the number of undone entries (`0` if already at tick `0`).
    pub fn undo_last_edit(&mut self) -> usize {
        let cur_tick = self.edit_ledger.tick();
        if cur_tick == 0 {
            return 0;
        }
        self.rewind_ledger_to(cur_tick - 1)
    }

    /// Rewinds the studio [`CausalLedger`] back to `target_tick` via bit-exact
    /// [`CausalLedger::rewind_to`], measuring real elapsed milliseconds.
    pub fn rewind_ledger_to(&mut self, target_tick: u32) -> usize {
        let started = Instant::now();
        let undone = self.edit_ledger.rewind_to(target_tick);
        self.sync_controls_from_ledger();
        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.last_rewind_ms = sanitize_nonneg_ms(elapsed_ms);
        if undone > 0 {
            self.status_message = Some(format!(
                "Ctrl+Z rewound {undone} edit(s) -> tick #{} ({:.3} ms, checksum {:08x})",
                self.edit_ledger.tick(),
                self.last_rewind_ms,
                self.edit_ledger.checksum() as u32,
            ));
        }
        undone
    }

    /// Records an `O(1)` copy-on-write checkpoint on the live [`TimeCrystalTimeline`].
    pub fn checkpoint_timeline(&mut self) -> usize {
        self.ensure_metropolis_synced();
        let idx = self.timeline.checkpoint();
        self.status_message = Some(format!(
            "Saved TimeCrystal checkpoint #{idx} (day {}, checksum {:08x})",
            self.timeline_day(),
            self.timeline.checksum() as u32,
        ));
        idx
    }

    /// Advances the live [`TimeCrystalTimeline`] forward by `days` using the scheduled events.
    pub fn step_timeline_days(&mut self, days: u32) {
        self.ensure_metropolis_synced();
        if days == 0 {
            return;
        }
        let started = Instant::now();
        self.timeline
            .step_days(days.min(MAX_STUDIO_FORECAST_DAYS), &self.schedule);
        let _ = self.timeline.checkpoint();
        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.last_forecast_ms = sanitize_nonneg_ms(elapsed_ms);
        self.status_message = Some(format!(
            "Stepped TimeCrystal +{days}d -> day {} ({:.3} ms, drift {}¢)",
            self.timeline_day(),
            self.last_forecast_ms,
            self.timeline.city().total_delta_cents(),
        ));
    }

    /// Commits the currently configured shocks directly onto the live [`TimeCrystalTimeline`],
    /// taking a checkpoint first so rewind stays bit-exact.
    pub fn apply_current_shocks_to_timeline(&mut self) -> usize {
        self.ensure_metropolis_synced();
        let shocks = self.active_shocks();
        if shocks.is_empty() {
            return 0;
        }
        for &shock in &shocks {
            self.timeline.apply_shock(shock);
        }
        let _ = self.timeline.checkpoint();
        self.status_message = Some(format!(
            "Applied {} shock(s) to live TimeCrystal (drift {}¢, checksum {:08x})",
            shocks.len(),
            self.timeline.city().total_delta_cents(),
            self.timeline.checksum() as u32,
        ));
        shocks.len()
    }

    /// Rewinds the live [`TimeCrystalTimeline`] bit-for-bit back to checkpoint `idx`.
    pub fn rewind_timeline_to_checkpoint(&mut self, idx: usize) -> bool {
        let started = Instant::now();
        let ok = self.timeline.rewind_to_checkpoint(idx);
        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.last_rewind_ms = sanitize_nonneg_ms(elapsed_ms);
        if ok {
            self.status_message = Some(format!(
                "Rewound TimeCrystal -> cp #{idx} (day {}, {:.3} ms, checksum {:08x})",
                self.timeline_day(),
                self.last_rewind_ms,
                self.timeline.checksum() as u32,
            ));
        }
        ok
    }

    /// Injects a physical [`HostIncident`] into the live [`SocietyRuntime`].
    pub fn inject_incident(&mut self, incident: HostIncident) -> Option<(u32, Option<u32>)> {
        let res = self.runtime.report_incident(incident)?;
        self.status_message = Some(format!(
            "Injected incident #{} (meme {:?}, ledger drift {}¢)",
            res.0,
            res.1,
            self.runtime.state().ledger.delta_cents(),
        ));
        Some(res)
    }

    /// Advances the live [`SocietyRuntime`] by `hours` simulated hours, recording real elapsed ms.
    pub fn step_runtime_hours(&mut self, hours: u32) {
        if hours == 0 {
            return;
        }
        let started = Instant::now();
        let dt_s = (hours.min(24 * 31) as f32) * 3_600.0;
        self.runtime.step(dt_s);
        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.last_runtime_step_ms = sanitize_nonneg_ms(elapsed_ms);
        let receipt = self.runtime_receipt();
        self.status_message = Some(format!(
            "Runtime stepped +{hours}h -> Day {} {:02}:00 ({:.3} ms, {:.1} dB SPL)",
            receipt.day, receipt.hour, self.last_runtime_step_ms, receipt.ambient_db_spl,
        ));
    }

    /// Borrow the live [`TimeCrystalTimeline`].
    #[must_use]
    pub const fn timeline(&self) -> &TimeCrystalTimeline {
        &self.timeline
    }

    /// Borrow the deterministic [`EventSchedule`].
    #[must_use]
    pub const fn schedule(&self) -> &EventSchedule {
        &self.schedule
    }

    /// Borrow the reversible studio [`CausalLedger`].
    #[must_use]
    pub const fn edit_ledger(&self) -> &CausalLedger {
        &self.edit_ledger
    }

    /// Borrow the live [`SocietyRuntime`].
    #[must_use]
    pub const fn runtime(&self) -> &SocietyRuntime {
        &self.runtime
    }

    /// Most recent [`CounterfactualDiff`] produced by [`Self::run_forecast`].
    #[must_use]
    pub const fn last_diff(&self) -> Option<CounterfactualDiff> {
        self.last_diff
    }

    /// Most recent Pareto policy outcomes produced by [`Self::run_forecast`].
    #[must_use]
    pub fn policy_outcomes(&self) -> &[PolicyOutcome] {
        &self.policy_outcomes
    }

    /// Most recent [`ShockSensitivity`] produced by [`Self::run_forecast`].
    #[must_use]
    pub const fn last_sensitivity(&self) -> Option<ShockSensitivity> {
        self.last_sensitivity
    }

    /// Most recent measured forecast elapsed time in milliseconds.
    #[must_use]
    pub const fn last_forecast_ms(&self) -> f32 {
        self.last_forecast_ms
    }

    /// Most recent measured rewind elapsed time in milliseconds.
    #[must_use]
    pub const fn last_rewind_ms(&self) -> f32 {
        self.last_rewind_ms
    }

    /// Most recent measured runtime step elapsed time in milliseconds.
    #[must_use]
    pub const fn last_runtime_step_ms(&self) -> f32 {
        self.last_runtime_step_ms
    }

    /// Live [`SocietyRuntimeReceipt`] for `self.selected_town`.
    #[must_use]
    pub fn runtime_receipt(&self) -> SocietyRuntimeReceipt {
        let town_count = self.runtime.graph().town_count().max(1);
        let town = self.selected_town % town_count;
        let pop = self
            .timeline
            .city()
            .total_population()
            .min(u64::from(u32::MAX)) as u32;
        self.runtime.receipt(town, pop, RUNTIME_LISTENER_DISTANCE_M)
    }

    /// Live 32-byte [`DualCultureField`] for `self.selected_town`.
    #[must_use]
    pub fn town_dual_culture(&self) -> DualCultureField {
        let town_count = self.runtime.graph().town_count().max(1);
        let town = self.selected_town % town_count;
        self.runtime.state().town_dual_culture(town)
    }

    /// Captures a clean, deterministic [`SocietyStudioSnapshot`] receipt for tests and CI.
    #[must_use]
    pub fn headless_snapshot(&self) -> SocietyStudioSnapshot {
        let timeline_cash_drift_cents = self.timeline.city().total_delta_cents();
        let diff_conserved = self.last_diff.is_none_or(|diff| diff.is_cash_conserved());
        let sens_conserved = self
            .last_sensitivity
            .is_none_or(|sens| sens.is_cash_conserved());
        let batch_conserved = self
            .policy_outcomes
            .iter()
            .all(|o| o.diff.is_cash_conserved());
        let runtime_receipt = self.runtime_receipt();
        let cash_conserved = timeline_cash_drift_cents == 0
            && diff_conserved
            && sens_conserved
            && batch_conserved
            && runtime_receipt.ledger_delta_cents == 0;
        let pareto_optimal_count = self
            .policy_outcomes
            .iter()
            .filter(|o| o.pareto_optimal)
            .count();
        let dual_culture_active_load = self.town_dual_culture().active_load();

        SocietyStudioSnapshot {
            quarters: self.quarters,
            pop_per_quarter: self.pop_per_quarter,
            total_population: self.timeline.city().total_population(),
            forecast_days: self.forecast_days,
            timeline_day: self.timeline_day(),
            timeline_checkpoints: self.timeline.checkpoint_count(),
            timeline_checksum: self.timeline.checksum(),
            timeline_cash_drift_cents,
            ledger_tick: self.edit_ledger.tick(),
            ledger_entries: self.edit_ledger.log().len(),
            ledger_checksum: self.edit_ledger.checksum(),
            last_forecast_ms: self.last_forecast_ms,
            last_rewind_ms: self.last_rewind_ms,
            forecast_runs: self.forecast_runs,
            last_diff: self.last_diff,
            cash_conserved,
            policy_count: self.policy_outcomes.len(),
            pareto_optimal_count,
            policy_outcomes: self.policy_outcomes.clone(),
            last_sensitivity: self.last_sensitivity,
            runtime_receipt,
            dual_culture_active_load,
        }
    }

    /// Renders the complete Society Studio dock UI inside any `egui::Ui` container.
    pub fn draw_ui(&mut self, ui: &mut Ui) {
        draw_society_studio(ui, self);
    }

    fn timeline_day(&self) -> u32 {
        self.timeline.city().quarters.first().map_or(0, |q| q.day)
    }

    fn allocate_cause_id(&mut self) -> u32 {
        let id = self.next_cause_id;
        self.next_cause_id = self.next_cause_id.saturating_add(1).max(1);
        id
    }

    fn ensure_metropolis_synced(&mut self) {
        let q_clamped = clamp_quarters(self.quarters);
        let pop_clamped = clamp_pop_per_quarter(self.pop_per_quarter);
        if self.built_quarters != q_clamped || self.built_pop_per_quarter != pop_clamped {
            self.rebuild_metropolis();
        }
    }

    fn sync_controls_from_ledger(&mut self) {
        let state = self.edit_ledger.state();
        if let Some(&v) = state.get(LEDGER_SLOT_WAGE_DELTA) {
            self.wage_delta_cents = v;
        }
        if let Some(&v) = state.get(LEDGER_SLOT_RENT_DELTA) {
            self.rent_delta_cents = v;
        }
        if let Some(&v) = state.get(LEDGER_SLOT_FOOD_DELTA) {
            self.food_delta_units = v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        }
        if let Some(&v) = state.get(LEDGER_SLOT_STIMULUS) {
            self.stimulus_per_quarter_cents = v;
        }
        if let Some(&v) = state.get(LEDGER_SLOT_FORECAST_DAYS) {
            self.forecast_days = v.clamp(0, i64::from(MAX_STUDIO_FORECAST_DAYS)) as u32;
        }
        if let Some(&v) = state.get(LEDGER_SLOT_RATION_LOSS) {
            self.ration_units_lost = v.clamp(0, i64::from(u32::MAX)) as u32;
        }
    }
}

// ============================================================================
// Egui Rendering (Studio Obsidian Pro)
// ============================================================================

/// Renders the Society Studio dock inside any `egui::Ui` container.
pub fn draw_society_studio(ui: &mut Ui, tab: &mut SocietyStudioTab) {
    // Handle Ctrl+Z / Cmd+Z bit-exact CausalLedger undo when no text widget holds focus.
    let undo_shortcut = !ui.ctx().egui_wants_keyboard_input()
        && ui.input(|i| {
            (i.modifiers.command || i.modifiers.ctrl) && !i.modifiers.shift && i.key_pressed(Key::Z)
        });
    if undo_shortcut {
        let _ = tab.undo_last_edit();
    }

    draw_header_strip(ui, tab);
    ui.add_space(6.0);

    if let Some(msg) = tab.status_message.clone() {
        ui.horizontal(|ui| {
            ui.label(RichText::new(msg).small().color(COLOR_SUCCESS_GREEN));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Dismiss").clicked() {
                    tab.status_message = None;
                }
            });
        });
        ui.add_space(4.0);
    }

    ui.separator();
    ui.add_space(4.0);

    let total_width = ui.available_width().max(420.0);
    let left_width = (total_width * 0.42).clamp(260.0, 440.0);
    let right_width = (total_width - left_width - 12.0).max(220.0);
    let avail_height = ui.available_height().max(260.0);

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(left_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("society_studio_controls_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_metropolis_and_shock_controls(ui, tab);
                        ui.add_space(8.0);
                        draw_causal_ledger_panel(ui, tab);
                    });
            },
        );

        ui.separator();

        ui.allocate_ui_with_layout(
            Vec2::new(right_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ScrollArea::vertical()
                    .id_salt("society_studio_results_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        draw_forecast_and_pareto_panel(ui, tab);
                        ui.add_space(8.0);
                        draw_live_runtime_panel(ui, tab);
                    });
            },
        );
    });
}

fn draw_header_strip(ui: &mut Ui, tab: &SocietyStudioTab) {
    let total_pop = tab.timeline.city().total_population();
    let drift = tab.timeline.city().total_delta_cents();
    let conserved = drift == 0 && tab.runtime.state().ledger.delta_cents() == 0;

    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Society Studio — Eris Counterfactual Oracle")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_GOLD_POLYAMOUR,
            format!("Pop: {total_pop} ({} quarters)", tab.built_quarters),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_CYAN_2D,
            format!(
                "Day {} | CPs: {} | Ledger Tick #{}",
                tab.timeline_day(),
                tab.timeline.checkpoint_count(),
                tab.edit_ledger.tick(),
            ),
        );
        ui.separator();
        let (badge, color) = if conserved {
            ("Zero-Sum 0¢ OK", COLOR_SUCCESS_GREEN)
        } else {
            ("Cash Drift Detected", COLOR_ERROR_RED)
        };
        ui.label(RichText::new(badge).strong().color(color));
        ui.separator();
        ui.colored_label(
            STUDIO_OBSIDIAN_TEXT_MUTED,
            format!(
                "Forecast: {:.3} ms (#{} runs) | Rewind: {:.3} ms",
                tab.last_forecast_ms, tab.forecast_runs, tab.last_rewind_ms
            ),
        );
    });
}

fn draw_metropolis_and_shock_controls(ui: &mut Ui, tab: &mut SocietyStudioTab) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_PANEL)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Metropolis & Counterfactual Shock Controls")
                    .strong()
                    .color(CHROMA_MINT_UI),
            );
            ui.add_space(6.0);

            let mut controls_changed = false;
            Grid::new("society_studio_shock_grid")
                .striped(true)
                .min_col_width(120.0)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Quarters")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    ui.add(
                        DragValue::new(&mut tab.quarters)
                            .speed(1)
                            .range(1..=MAX_STUDIO_QUARTERS),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new("Pop / Quarter")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    ui.add(
                        DragValue::new(&mut tab.pop_per_quarter)
                            .speed(25)
                            .range(10..=MAX_STUDIO_POP_PER_QUARTER),
                    );
                    ui.end_row();

                    ui.label(
                        RichText::new("Forecast Horizon")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(Slider::new(&mut tab.forecast_days, 1..=3_650).suffix(" d"))
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();

                    ui.label(
                        RichText::new("Wage Delta")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(
                            DragValue::new(&mut tab.wage_delta_cents)
                                .speed(10)
                                .range(-50_000..=50_000)
                                .suffix(" ¢"),
                        )
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();

                    ui.label(
                        RichText::new("Rent Delta")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(
                            DragValue::new(&mut tab.rent_delta_cents)
                                .speed(10)
                                .range(-50_000..=50_000)
                                .suffix(" ¢"),
                        )
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();

                    ui.label(
                        RichText::new("Food Prod Delta")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(
                            DragValue::new(&mut tab.food_delta_units)
                                .speed(1)
                                .range(-500..=500)
                                .suffix(" u"),
                        )
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();

                    ui.label(
                        RichText::new("Treasury Stimulus")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(
                            DragValue::new(&mut tab.stimulus_per_quarter_cents)
                                .speed(100)
                                .range(-500_000..=500_000)
                                .suffix(" ¢"),
                        )
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();

                    ui.label(
                        RichText::new("Ration Shock Loss")
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    if ui
                        .add(
                            DragValue::new(&mut tab.ration_units_lost)
                                .speed(5)
                                .range(0..=5_000)
                                .suffix(" u"),
                        )
                        .changed()
                    {
                        controls_changed = true;
                    }
                    ui.end_row();
                });

            if controls_changed {
                let cause_id = tab.allocate_cause_id();
                let _ = tab.commit_controls_to_ledger(cause_id);
            }

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Run Counterfactual Forecast").clicked() {
                    let _ = tab.run_forecast();
                }
                if ui.button("Rebuild Metropolis").clicked() {
                    tab.rebuild_metropolis();
                }
                if ui.small_button("Step +30d").clicked() {
                    tab.step_timeline_days(30);
                }
                if ui.small_button("Commit Shocks").clicked() {
                    let _ = tab.apply_current_shocks_to_timeline();
                }
                let can_rewind_cp = tab.timeline.checkpoint_count() > 1;
                if ui
                    .add_enabled(can_rewind_cp, Button::new("Rewind CP"))
                    .clicked()
                {
                    let target = tab.timeline.checkpoint_count().saturating_sub(2);
                    let _ = tab.rewind_timeline_to_checkpoint(target);
                }
            });
        });
}

fn draw_causal_ledger_panel(ui: &mut Ui, tab: &mut SocietyStudioTab) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("CausalLedger Audit Trail (32 B / delta)")
                        .strong()
                        .color(CHROMA_VIOLET_ANIM),
                );
                ui.colored_label(
                    CHROMA_GOLD_POLYAMOUR,
                    format!(
                        "Tick #{} | {} entries | {:08x}",
                        tab.edit_ledger.tick(),
                        tab.edit_ledger.log().len(),
                        tab.edit_ledger.checksum() as u32,
                    ),
                );
            });
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                let can_undo = tab.edit_ledger.tick() > 0;
                if ui
                    .add_enabled(can_undo, Button::new("Undo Edit (Ctrl+Z)"))
                    .clicked()
                {
                    let _ = tab.undo_last_edit();
                }
                if ui
                    .add_enabled(can_undo, Button::new("Rewind to Tick 0"))
                    .clicked()
                {
                    let _ = tab.rewind_ledger_to(0);
                }
                if ui.small_button("Record Controls").clicked() {
                    let cause_id = tab.allocate_cause_id();
                    let _ = tab.commit_controls_to_ledger(cause_id);
                }
            });

            ui.add_space(4.0);
            let recent = tab.edit_ledger.log();
            if recent.is_empty() {
                ui.label(
                    RichText::new(
                        "No edits recorded yet. Adjust any shock control or apply a ledger edit.",
                    )
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            } else {
                let start = recent.len().saturating_sub(6);
                for entry in recent[start..].iter().rev() {
                    ui.label(
                        RichText::new(format!(
                            "t{:03} | cause {} | slot {} (kind {}) : {} -> {}",
                            entry.tick,
                            entry.cause_id,
                            entry.slot,
                            entry.kind,
                            entry.before,
                            entry.after,
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                }
            }
        });
}

fn draw_forecast_and_pareto_panel(ui: &mut Ui, tab: &SocietyStudioTab) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_CARD)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_ACCENT))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(
                RichText::new("Counterfactual Diff & Pareto Policy Frontier")
                    .strong()
                    .color(CHROMA_EMERALD_THREEJS),
            );
            ui.add_space(4.0);

            if let Some(diff) = tab.last_diff {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        CHROMA_CYAN_2D,
                        format!("Day {} vs {}", diff.baseline_day, diff.fork_day),
                    );
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "ΔHouseholds: {:+}¢ | ΔMerchants: {:+}¢ | ΔFood: {:+} | ΔShortages: {:+}",
                            diff.delta_households_cents,
                            diff.delta_merchants_cents,
                            diff.delta_food_stock,
                            diff.delta_shortages,
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                });
                let drift_color = if diff.is_cash_conserved() {
                    COLOR_SUCCESS_GREEN
                } else {
                    COLOR_ERROR_RED
                };
                ui.label(
                    RichText::new(format!(
                        "Cash Conservation: baseline_drift={}¢, fork_drift={}¢ (measured {:.3} ms)",
                        diff.baseline_cash_drift, diff.fork_cash_drift, tab.last_forecast_ms
                    ))
                    .small()
                    .color(drift_color),
                );
            } else {
                ui.label(
                    RichText::new("Run Counterfactual Forecast to evaluate active shocks and Pareto frontier.")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }

            if !tab.policy_outcomes.is_empty() {
                ui.add_space(6.0);
                Grid::new("society_studio_pareto_grid")
                    .striped(true)
                    .min_col_width(90.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Policy").small().strong());
                        ui.label(RichText::new("Pareto").small().strong());
                        ui.label(RichText::new("ΔHouseholds").small().strong());
                        ui.label(RichText::new("Final Food").small().strong());
                        ui.label(RichText::new("Shortages").small().strong());
                        ui.end_row();

                        for outcome in &tab.policy_outcomes {
                            ui.label(
                                RichText::new(&outcome.name)
                                    .small()
                                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                            );
                            let (tag, color) = if outcome.pareto_optimal {
                                ("OPTIMAL", COLOR_SUCCESS_GREEN)
                            } else {
                                ("dominated", STUDIO_OBSIDIAN_TEXT_MUTED)
                            };
                            ui.label(RichText::new(tag).small().strong().color(color));
                            ui.label(
                                RichText::new(format!("{:+}¢", outcome.diff.delta_households_cents))
                                    .small(),
                            );
                            ui.label(RichText::new(format!("{}", outcome.final_food_stock)).small());
                            ui.label(RichText::new(format!("{}", outcome.final_shortages)).small());
                            ui.end_row();
                        }
                    });
            }

            if let Some(sens) = tab.last_sensitivity {
                ui.add_space(6.0);
                ui.label(
                    RichText::new(format!(
                        "Sensitivity Gradient (stim {:+}¢ -> ΔH {:+}¢ | wage {:+}¢ -> ΔH {:+}¢ | drift {}¢)",
                        sens.stimulus_step_cents,
                        sens.stimulus_delta_households_cents,
                        sens.wage_step_cents,
                        sens.wage_delta_households_cents,
                        sens.cash_drift,
                    ))
                    .small()
                    .color(CHROMA_GOLD_POLYAMOUR),
                );
            }
        });
}

fn draw_live_runtime_panel(ui: &mut Ui, tab: &mut SocietyStudioTab) {
    let receipt = tab.runtime_receipt();
    let dual = tab.town_dual_culture();
    let edge_count = tab.runtime.graph().edges().len().max(1) as u32;
    let town_count = tab.runtime.graph().town_count().max(1);

    Frame::new()
        .fill(STUDIO_OBSIDIAN_PANEL)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Live SocietyRuntime (Traffic / Media / Acoustics)")
                        .strong()
                        .color(CHROMA_AMBER_AUDIO),
                );
                ui.colored_label(
                    CHROMA_MAGENTA_AI,
                    format!(
                        "Town {} | Day {} {:02}:00 | {:.1} dB SPL | Step {:.3} ms",
                        tab.selected_town % town_count,
                        receipt.day,
                        receipt.hour,
                        receipt.ambient_db_spl,
                        tab.last_runtime_step_ms,
                    ),
                );
            });
            ui.add_space(4.0);

            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Town:").small().color(STUDIO_OBSIDIAN_TEXT_MUTED));
                ui.add(
                    DragValue::new(&mut tab.selected_town)
                        .speed(1)
                        .range(0..=town_count.saturating_sub(1)),
                );
                ui.label(RichText::new("Edge:").small().color(STUDIO_OBSIDIAN_TEXT_MUTED));
                ui.add(
                    DragValue::new(&mut tab.incident_edge)
                        .speed(1)
                        .range(0..=edge_count.saturating_sub(1)),
                );
                if ui.small_button("Inject Crash").clicked() {
                    let edge = tab.incident_edge % edge_count;
                    let _ = tab.inject_incident(HostIncident::Crash {
                        edge,
                        driver: 1,
                        severity_u8: 180,
                    });
                }
                if ui.small_button("Inject Shortage").clicked() {
                    let edge = tab.incident_edge % edge_count;
                    let town = tab.selected_town % town_count;
                    let _ = tab.inject_incident(HostIncident::SupplyShortage {
                        town,
                        depot_edge: edge,
                        deficit_units: 120,
                    });
                }
                if ui.small_button("Step +1h").clicked() {
                    tab.step_runtime_hours(1);
                }
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Congestion")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                ui.add(
                    ProgressBar::new(receipt.mean_congestion.clamp(0.0, 1.0))
                        .desired_width(120.0)
                        .text(format!("{:.0}%", receipt.mean_congestion * 100.0)),
                );
                ui.label(
                    RichText::new("Culture Load")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                ui.add(
                    ProgressBar::new(dual.active_load().clamp(0.0, 1.0))
                        .desired_width(120.0)
                        .text(format!("{:.0}%", dual.active_load() * 100.0)),
                );
            });

            ui.add_space(2.0);
            let price_color = if receipt.sim_price_multiplier > 1.15 {
                COLOR_WARN_YELLOW
            } else {
                CHROMA_CORAL_3D
            };
            ui.label(
                RichText::new(format!(
                    "Memes: {} (barge-in: {}) | Dispatches: {} | Price ×{:.2} | Freshness: {:.2} | Ledger Drift: {}¢",
                    receipt.active_memes,
                    receipt.barge_in_count,
                    receipt.active_dispatches,
                    receipt.sim_price_multiplier,
                    dual.mean_freshness(),
                    receipt.ledger_delta_cents,
                ))
                .small()
                .color(price_color),
            );
        });
}

// ============================================================================
// Unit Tests (Executed by `cargo test --locked --lib`)
// ============================================================================

#[cfg(test)]
mod tests {
    use egui::{Pos2, Rect};

    use super::*;
    use crate::theme::{EditorThemePreset, apply_theme};

    fn run_society_studio_headless(tab: &mut SocietyStudioTab) -> egui::FullOutput {
        let ctx = egui::Context::default();
        apply_theme(&ctx, EditorThemePreset::StudioObsidianPro);
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            tab.draw_ui(ui);
        });
        out.textures_delta.clear();
        out
    }

    #[test]
    fn forecast_executes_real_zero_sum_counterfactual_and_pareto_batch() {
        let mut tab = SocietyStudioTab::new();
        let diff = tab.run_forecast();

        assert!(
            diff.is_cash_conserved(),
            "counterfactual baseline and fork must conserve cash exactly"
        );
        assert_eq!(diff.baseline_cash_drift, 0);
        assert_eq!(diff.fork_cash_drift, 0);
        assert_eq!(diff.baseline_day, DEFAULT_STUDIO_FORECAST_DAYS);
        assert_eq!(diff.fork_day, DEFAULT_STUDIO_FORECAST_DAYS);
        assert_ne!(
            diff.delta_households_cents, 0,
            "active wage/rent/stimulus shocks must measurably shift household balances"
        );
        assert_eq!(
            diff.delta_households_cents + diff.delta_merchants_cents,
            0,
            "household and merchant cash deltas must be exact zero-sum complements"
        );

        let snap = tab.headless_snapshot();
        assert!(snap.cash_conserved);
        assert_eq!(snap.timeline_cash_drift_cents, 0);
        assert_eq!(snap.forecast_runs, 1);
        assert!(snap.last_forecast_ms.is_finite() && snap.last_forecast_ms >= 0.0);
        assert_eq!(snap.policy_count, 5);
        assert!(
            snap.pareto_optimal_count >= 1 && snap.pareto_optimal_count < snap.policy_count,
            "Pareto frontier should separate optimal policies from dominated austerity"
        );
        let austerity = snap
            .policy_outcomes
            .iter()
            .find(|o| o.name == "Austerity / Rationing")
            .expect("austerity policy evaluated");
        assert!(!austerity.pareto_optimal);
        assert!(
            snap.last_sensitivity
                .expect("sensitivity gradient computed")
                .is_cash_conserved()
        );
    }

    #[test]
    fn causal_ledger_ctrl_z_rewinds_bit_exact() {
        let mut tab = SocietyStudioTab::new();
        let initial_checksum = tab.edit_ledger().checksum();
        let initial_wage = tab.wage_delta_cents;
        let initial_rent = tab.rent_delta_cents;
        let initial_stimulus = tab.stimulus_per_quarter_cents;

        assert!(tab.apply_ledger_edit(10, LEDGER_SLOT_WAGE_DELTA, 1, 1_800));
        let tick1_checksum = tab.edit_ledger().checksum();
        assert_eq!(tab.wage_delta_cents, 1_800);
        assert_eq!(tab.edit_ledger().tick(), 1);
        assert_ne!(tick1_checksum, initial_checksum);

        assert!(tab.apply_ledger_edit(11, LEDGER_SLOT_RENT_DELTA, 2, -900));
        assert!(tab.apply_ledger_edit(12, LEDGER_SLOT_STIMULUS, 4, 80_000));
        assert_eq!(tab.edit_ledger().tick(), 3);
        assert_eq!(tab.rent_delta_cents, -900);
        assert_eq!(tab.stimulus_per_quarter_cents, 80_000);

        // Reject out-of-bounds slot without mutating ledger.
        let before_invalid = tab.edit_ledger().checksum();
        assert!(!tab.apply_ledger_edit(99, 999, 1, 42));
        assert_eq!(tab.edit_ledger().checksum(), before_invalid);

        // Step-by-step Ctrl+Z undo restores every control & checksum bit-for-bit.
        assert_eq!(tab.undo_last_edit(), 1);
        assert_eq!(tab.stimulus_per_quarter_cents, initial_stimulus);
        assert_eq!(tab.edit_ledger().tick(), 2);

        assert_eq!(tab.undo_last_edit(), 1);
        assert_eq!(tab.rent_delta_cents, initial_rent);
        assert_eq!(tab.edit_ledger().tick(), 1);
        assert_eq!(tab.edit_ledger().checksum(), tick1_checksum);

        assert_eq!(tab.undo_last_edit(), 1);
        assert_eq!(tab.wage_delta_cents, initial_wage);
        assert_eq!(tab.edit_ledger().tick(), 0);
        assert_eq!(tab.edit_ledger().checksum(), initial_checksum);
        assert_eq!(tab.undo_last_edit(), 0);
        assert!(tab.last_rewind_ms().is_finite() && tab.last_rewind_ms() >= 0.0);
    }

    #[test]
    fn timeline_checkpoints_and_runtime_incidents_conserve_invariants() {
        let mut tab = SocietyStudioTab::with_metropolis(8, 500);
        let baseline_checksum = tab.timeline().checksum();
        assert_eq!(tab.timeline().checkpoint_count(), 1);

        tab.step_timeline_days(45);
        let day45_checksum = tab.timeline().checksum();
        assert_ne!(day45_checksum, baseline_checksum);
        assert_eq!(tab.timeline().checkpoint_count(), 2);
        assert_eq!(tab.timeline().city().total_delta_cents(), 0);

        tab.step_timeline_days(30);
        assert_eq!(tab.timeline().checkpoint_count(), 3);
        assert_ne!(tab.timeline().checksum(), day45_checksum);

        assert!(tab.rewind_timeline_to_checkpoint(1));
        assert_eq!(tab.timeline().checksum(), day45_checksum);
        assert_eq!(tab.timeline().checkpoint_count(), 2);

        assert!(tab.rewind_timeline_to_checkpoint(0));
        assert_eq!(tab.timeline().checksum(), baseline_checksum);
        assert_eq!(tab.timeline().checkpoint_count(), 1);

        let incident = tab.inject_incident(HostIncident::Crash {
            edge: 0,
            driver: 1,
            severity_u8: 200,
        });
        assert!(incident.is_some());
        tab.step_runtime_hours(2);

        let snap = tab.headless_snapshot();
        assert!(snap.cash_conserved);
        assert_eq!(snap.runtime_receipt.ledger_delta_cents, 0);
        assert!(snap.runtime_receipt.ambient_db_spl.is_finite());
        assert!(snap.dual_culture_active_load.is_finite());
    }

    #[test]
    fn society_studio_renders_headlessly_without_panic() {
        let mut tab = SocietyStudioTab::new();
        let out_initial = run_society_studio_headless(&mut tab);
        assert!(!out_initial.shapes.is_empty());

        let _ = tab.run_forecast();
        assert!(tab.apply_ledger_edit(7, LEDGER_SLOT_WAGE_DELTA, 1, 950));
        let _ = tab.inject_incident(HostIncident::SupplyShortage {
            town: 0,
            depot_edge: 0,
            deficit_units: 75,
        });
        tab.step_runtime_hours(1);

        let out_after = run_society_studio_headless(&mut tab);
        assert!(!out_after.shapes.is_empty());
    }
}
