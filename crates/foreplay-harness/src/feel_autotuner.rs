// SPDX-License-Identifier: GPL-3.0-only
//! Closed-Loop AI "Game-Feel Auto-Tuner" (`foreplay-harness::feel_autotuner`).
//!
//! Combines a deterministic evolutionary optimizer with adaptive coordinate descent
//! over [`FeelKnobSpec`] parameter vectors, evaluating each candidate across fast
//! zero-allocation headless combat matches with `AdversarialProver10kX`-style
//! physics, combat, and economy invariant verification.
//!
//! Zero `unsafe` code.

use std::cmp::Ordering;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Arena horizontal half-extent in meters for kinematic bounds checking.
const ARENA_HALF_EXTENT: f32 = 500.0;

/// Arena vertical ceiling in meters; exceeding this flags anti-gravity / launch exploits.
const ARENA_MAX_HEIGHT: f32 = 60.0;

/// Maximum physically valid actor speed in m/s.
const MAX_VALID_SPEED: f32 = 120.0;

/// Maximum allowed hitstop freeze frames before triggering a soft-lock violation.
const MAX_SAFE_HITSTOP_FRAMES: f32 = 24.0;

/// Conserved total economy supply (player + enemy + treasury) per match.
const INITIAL_TOTAL_GOLD_SUPPLY: i64 = 100_000;

/// Base loss penalty applied whenever a candidate exceeds `max_allowed_violations`.
const VIOLATION_PENALTY_BASE: f32 = 1_000.0;

/// Additional loss penalty per excess invariant violation.
const VIOLATION_PENALTY_PER_ITEM: f32 = 250.0;

/// Specification of a single tunable game-feel parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelKnobSpec {
    /// Semantic knob identifier (e.g., `"jump_gravity"`, `"weapon_recoil"`, `"hitstop_frames"`,
    /// `"enemy_aggression"`).
    pub name: String,
    /// Lower bound of the search envelope.
    pub min: f32,
    /// Upper bound of the search envelope.
    pub max: f32,
    /// Starting value before optimization.
    pub initial: f32,
    /// Nominal coordinate-descent / mutation step size.
    pub step: f32,
}

/// Target gameplay-feel telemetry profile and hard invariant budget.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelObjectiveTarget {
    /// Desired player win rate across simulated matches (`0.0..=1.0`).
    pub target_win_rate: f32,
    /// Desired peak combat stress index (`0.0..=1.0`).
    pub target_peak_stress: f32,
    /// Desired average time-to-kill in seconds.
    pub target_avg_ttk_secs: f32,
    /// Maximum tolerated physics/combat/economy invariant violations across a candidate's matches.
    pub max_allowed_violations: usize,
}

/// Evaluation metrics and scalar loss for a single candidate knob vector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelCandidateScore {
    /// Candidate parameter values aligned 1:1 with the input `FeelKnobSpec` slice.
    pub knob_values: Vec<f32>,
    /// Observed player win rate (`0.0..=1.0`).
    pub win_rate: f32,
    /// Mean peak combat stress across simulated matches (`0.0..=1.0`).
    pub peak_stress: f32,
    /// Mean time-to-kill in seconds across simulated matches.
    pub avg_ttk_secs: f32,
    /// Total physics/combat/economy invariant violations triggered by this candidate.
    pub violations: usize,
    /// Combined objective loss (includes heavy penalty if `violations > max_allowed_violations`).
    pub objective_loss: f32,
}

/// Complete telemetry receipt produced by [`FeelAutoTuner::optimize`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelAutoTuneReceipt {
    /// Number of optimization iterations executed.
    pub iterations: usize,
    /// Total distinct candidate configurations evaluated.
    pub candidates_evaluated: usize,
    /// Total headless combat matches simulated across all candidate evaluations.
    pub total_simulated_matches: usize,
    /// Objective loss of the initial knob configuration.
    pub initial_loss: f32,
    /// Objective loss of the best feasible (or least-violating) knob configuration found.
    pub best_loss: f32,
    /// Percentage reduction in objective loss from `initial_loss` to `best_loss` (`0.0..=100.0`).
    pub improvement_percent: f32,
    /// Winning candidate configuration and its telemetry.
    pub best_candidate: FeelCandidateScore,
    /// Wall-clock duration of the optimization run in microseconds.
    pub elapsed_us: u64,
}

/// Resolved physical, combat, and economy parameters for a single headless combat match.
#[derive(Clone, Copy, Debug)]
struct MatchKnobParams {
    /// Downward gravity magnitude in m/s^2 (values <= 0.5 trigger anti-gravity ceiling exploits).
    jump_gravity: f32,
    /// Weapon recoil impulse factor (negative or extreme values trigger kinematic violations).
    weapon_recoil: f32,
    /// Impact freeze frames on heavy hits (negative or excessive values trigger freeze violations).
    hitstop_frames: f32,
    /// Enemy attack cadence and pressure multiplier.
    enemy_aggression: f32,
    /// Global combat damage multiplier.
    damage_scale: f32,
    /// Treasury loot payout multiplier.
    loot_multiplier: f32,
    /// Horizontal locomotion speed in m/s.
    move_speed: f32,
    /// Accumulator for any custom/unrecognized knob normalized offsets.
    custom_balance_bias: f32,
    /// Flagged when a knob itself violates physical domain constraints (e.g., NaN/Inf).
    non_finite_knob: bool,
}

impl Default for MatchKnobParams {
    fn default() -> Self {
        Self {
            jump_gravity: 20.0,
            weapon_recoil: 2.0,
            hitstop_frames: 3.0,
            enemy_aggression: 1.0,
            damage_scale: 1.0,
            loot_multiplier: 1.0,
            move_speed: 8.5,
            custom_balance_bias: 0.0,
            non_finite_knob: false,
        }
    }
}

impl MatchKnobParams {
    fn from_knobs(knobs: &[FeelKnobSpec], values: &[f32]) -> Self {
        let mut params = Self::default();
        for (spec, &val) in knobs.iter().zip(values.iter()) {
            if !val.is_finite() {
                params.non_finite_knob = true;
                continue;
            }
            let name = spec.name.as_str();
            if name.contains("gravity") {
                // Support both positive magnitude (e.g. 9.8..40.0) and negative-downward
                // (e.g. -40.0..-9.8) conventions.
                if spec.min < 0.0 && spec.max <= 0.0 {
                    params.jump_gravity = -val;
                } else {
                    params.jump_gravity = val;
                }
            } else if name.contains("recoil") {
                params.weapon_recoil = val;
            } else if name.contains("hitstop") {
                params.hitstop_frames = val;
            } else if name.contains("aggression") {
                params.enemy_aggression = val;
            } else if name.contains("damage") {
                params.damage_scale = val;
            } else if name.contains("loot") || name.contains("gold") {
                params.loot_multiplier = val;
            } else if name.contains("speed") {
                params.move_speed = val;
            } else {
                let span = (spec.max - spec.min).abs().max(1e-4);
                let norm = ((val - spec.min) / span).clamp(0.0, 1.0) - 0.5;
                params.custom_balance_bias += norm * 0.25;
            }
        }
        params
    }
}

/// Zero-allocation deterministic state machine for a single headless 1v1 combat match.
#[derive(Clone, Copy, Debug)]
struct MatchSimState {
    player_x: f32,
    player_y: f32,
    player_vx: f32,
    player_vy: f32,
    enemy_x: f32,
    enemy_y: f32,
    enemy_vx: f32,
    enemy_vy: f32,
    player_hp: f32,
    enemy_hp: f32,
    player_max_hp: f32,
    enemy_max_hp: f32,
    player_gold: i64,
    enemy_gold: i64,
    treasury: i64,
    total_supply: i64,
    player_cd: f32,
    enemy_cd: f32,
    hitstop_remaining: u32,
    total_hitstop_ticks: u32,
    stress: f32,
    peak_stress: f32,
}

impl MatchSimState {
    #[inline]
    fn new() -> Self {
        let starting_gold = 1_000_i64;
        let treasury = INITIAL_TOTAL_GOLD_SUPPLY - starting_gold * 2;
        Self {
            player_x: -8.0,
            player_y: 0.0,
            player_vx: 0.0,
            player_vy: 0.0,
            enemy_x: 8.0,
            enemy_y: 0.0,
            enemy_vx: 0.0,
            enemy_vy: 0.0,
            player_hp: 100.0,
            enemy_hp: 100.0,
            player_max_hp: 100.0,
            enemy_max_hp: 100.0,
            player_gold: starting_gold,
            enemy_gold: starting_gold,
            treasury,
            total_supply: INITIAL_TOTAL_GOLD_SUPPLY,
            player_cd: 0.12,
            enemy_cd: 0.18,
            hitstop_remaining: 0,
            total_hitstop_ticks: 0,
            stress: 0.15,
            peak_stress: 0.15,
        }
    }

    /// Validates all kinematic, combat, and economy conservation invariants.
    #[inline]
    fn check_invariants(&self, params: &MatchKnobParams) -> bool {
        if params.non_finite_knob {
            return false;
        }
        // Check physical domain sanity for exploit-inducing knob configurations.
        if params.weapon_recoil < 0.0
            || params.hitstop_frames < 0.0
            || params.hitstop_frames > MAX_SAFE_HITSTOP_FRAMES
            || params.enemy_aggression <= 0.0
            || params.enemy_aggression > 6.0
            || params.damage_scale <= 0.0
            || params.damage_scale > 8.0
            || params.loot_multiplier < 0.0
            || params.loot_multiplier > 10.0
            || params.move_speed < 0.0
            || params.move_speed > MAX_VALID_SPEED
        {
            return false;
        }

        let kinematics = [
            self.player_x,
            self.player_y,
            self.player_vx,
            self.player_vy,
            self.enemy_x,
            self.enemy_y,
            self.enemy_vx,
            self.enemy_vy,
        ];
        if kinematics.iter().any(|v| !v.is_finite()) {
            return false;
        }
        if self.player_x.abs() > ARENA_HALF_EXTENT
            || self.enemy_x.abs() > ARENA_HALF_EXTENT
            || self.player_y < -1e-3
            || self.enemy_y < -1e-3
            || self.player_y > ARENA_MAX_HEIGHT
            || self.enemy_y > ARENA_MAX_HEIGHT
        {
            return false;
        }
        if self.player_vx.abs() > MAX_VALID_SPEED
            || self.player_vy.abs() > MAX_VALID_SPEED
            || self.enemy_vx.abs() > MAX_VALID_SPEED
            || self.enemy_vy.abs() > MAX_VALID_SPEED
        {
            return false;
        }
        if !self.player_hp.is_finite()
            || !self.enemy_hp.is_finite()
            || self.player_hp < 0.0
            || self.player_hp > self.player_max_hp + 1e-3
            || self.enemy_hp < 0.0
            || self.enemy_hp > self.enemy_max_hp + 1e-3
        {
            return false;
        }
        if self.player_gold < 0 || self.enemy_gold < 0 || self.treasury < 0 {
            return false;
        }
        let gold_sum = self
            .player_gold
            .saturating_add(self.enemy_gold)
            .saturating_add(self.treasury);
        if gold_sum != self.total_supply {
            return false;
        }
        true
    }
}

/// Outcome of a single simulated headless combat match.
#[derive(Clone, Copy, Debug)]
struct SingleMatchOutcome {
    player_won: bool,
    peak_stress: f32,
    ttk_secs: f32,
    violated: bool,
}

/// Deterministic evolutionary + adaptive coordinate-descent optimizer for game-feel tuning.
#[derive(Clone, Debug)]
pub struct FeelAutoTuner {
    /// Evolutionary population size (minimum 4).
    pub population_size: usize,
    /// Number of elite candidates preserved verbatim each generation.
    pub elite_count: usize,
    /// Fixed simulation tick rate in Hz (`60.0` by default).
    pub tick_hz: f32,
    /// Maximum simulation ticks per match (`1_200` = 20s at 60 Hz).
    pub max_match_ticks: u32,
}

impl Default for FeelAutoTuner {
    fn default() -> Self {
        Self::new()
    }
}

impl FeelAutoTuner {
    /// Creates a new [`FeelAutoTuner`] with balanced default hyperparameters.
    #[must_use]
    pub fn new() -> Self {
        Self {
            population_size: 8,
            elite_count: 2,
            tick_hz: 60.0,
            max_match_ticks: 1_200,
        }
    }

    /// Evaluates a single candidate knob vector deterministically across `matches` headless
    /// combat simulations and returns its [`FeelCandidateScore`].
    #[must_use]
    pub fn evaluate_candidate(
        &self,
        seed: u64,
        knobs: &[FeelKnobSpec],
        knob_values: &[f32],
        target: &FeelObjectiveTarget,
        matches: usize,
    ) -> FeelCandidateScore {
        let match_count = matches.max(1);
        let params = MatchKnobParams::from_knobs(knobs, knob_values);
        let dt = 1.0 / self.tick_hz.max(1.0);

        let mut wins = 0usize;
        let mut stress_sum = 0.0f32;
        let mut ttk_sum = 0.0f32;
        let mut violations = 0usize;

        for match_idx in 0..match_count {
            let match_seed = seed
                .wrapping_add((match_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ 0xA076_1D64_78BD_642F;
            let outcome = self.simulate_single_match(&params, match_seed, dt);
            if outcome.player_won {
                wins += 1;
            }
            stress_sum += outcome.peak_stress;
            ttk_sum += outcome.ttk_secs;
            if outcome.violated {
                violations += 1;
            }
        }

        let inv_n = 1.0 / (match_count as f32);
        let win_rate = (wins as f32) * inv_n;
        let peak_stress = stress_sum * inv_n;
        let avg_ttk_secs = ttk_sum * inv_n;
        let objective_loss =
            compute_objective_loss(win_rate, peak_stress, avg_ttk_secs, violations, target);

        FeelCandidateScore {
            knob_values: knob_values.to_vec(),
            win_rate,
            peak_stress,
            avg_ttk_secs,
            violations,
            objective_loss,
        }
    }

    /// Runs deterministic evolutionary search interleaved with adaptive coordinate descent
    /// over `knobs`, returning a [`FeelAutoTuneReceipt`] with full convergence telemetry.
    #[must_use]
    pub fn optimize(
        &self,
        seed: u64,
        knobs: &[FeelKnobSpec],
        target: &FeelObjectiveTarget,
        iterations: usize,
        matches_per_candidate: usize,
    ) -> FeelAutoTuneReceipt {
        let start = Instant::now();
        let matches = matches_per_candidate.max(1);

        if knobs.is_empty() {
            let empty_score = self.evaluate_candidate(seed, knobs, &[], target, matches);
            let elapsed_us = start.elapsed().as_micros().max(1) as u64;
            return FeelAutoTuneReceipt {
                iterations,
                candidates_evaluated: 1,
                total_simulated_matches: matches,
                initial_loss: empty_score.objective_loss,
                best_loss: empty_score.objective_loss,
                improvement_percent: 0.0,
                best_candidate: empty_score,
                elapsed_us,
            };
        }

        let initial_values: Vec<f32> = knobs
            .iter()
            .map(|k| clamp_knob(k.initial, k.min, k.max))
            .collect();

        let initial_score = self.evaluate_candidate(seed, knobs, &initial_values, target, matches);
        let initial_loss = initial_score.objective_loss;
        let mut best = initial_score.clone();
        let mut candidates_evaluated = 1usize;

        let pop_size = self.population_size.max(4);
        let elite_count = self.elite_count.clamp(1, pop_size / 2);
        let mut rng = seed ^ 0x517C_C1B7_2722_0A95;

        // Seed initial population with the starting point, envelope midpoint, and stratified
        // deterministic samples across each knob's range.
        let mut population: Vec<FeelCandidateScore> = Vec::with_capacity(pop_size);
        population.push(initial_score);

        let midpoint: Vec<f32> = knobs
            .iter()
            .map(|k| {
                let (lo, hi) = ordered_bounds(k.min, k.max);
                0.5 * (lo + hi)
            })
            .collect();
        let mid_score = self.evaluate_candidate(seed, knobs, &midpoint, target, matches);
        candidates_evaluated += 1;
        if is_strictly_better(&mid_score, &best, target.max_allowed_violations) {
            best = mid_score.clone();
        }
        population.push(mid_score);

        for sample_idx in 2..pop_size {
            let stratum = (sample_idx - 1) as f32 / (pop_size - 1) as f32;
            let sample_vals: Vec<f32> = knobs
                .iter()
                .map(|k| {
                    let (lo, hi) = ordered_bounds(k.min, k.max);
                    let jitter = (next_unit_f32(&mut rng) - 0.5) * 0.4;
                    let u = (stratum + jitter).clamp(0.0, 1.0);
                    lo + (hi - lo) * u
                })
                .collect();
            let score = self.evaluate_candidate(seed, knobs, &sample_vals, target, matches);
            candidates_evaluated += 1;
            if is_strictly_better(&score, &best, target.max_allowed_violations) {
                best = score.clone();
            }
            population.push(score);
        }

        // Per-knob adaptive step sizes for coordinate descent.
        let mut coord_steps: Vec<f32> = knobs
            .iter()
            .map(|k| {
                let (lo, hi) = ordered_bounds(k.min, k.max);
                let span = (hi - lo).max(1e-4);
                let base_step = if k.step.is_finite() && k.step.abs() > 1e-5 {
                    k.step.abs()
                } else {
                    span * 0.08
                };
                base_step.min(span * 0.25).max(span * 0.01)
            })
            .collect();

        let total_iters = iterations.max(1);
        for iter in 0..iterations {
            let progress = (iter as f32) / (total_iters as f32);
            let anneal = 0.32 * (1.0 - progress) + 0.03;

            // Phase A: Deterministic evolutionary crossover + annealed mutation.
            population.sort_by(|a, b| compare_candidates(a, b, target.max_allowed_violations));
            let parent_pool = (pop_size / 2).max(2).min(population.len());
            let mut next_gen: Vec<FeelCandidateScore> = Vec::with_capacity(pop_size);
            next_gen.extend_from_slice(&population[..elite_count]);

            while next_gen.len() < pop_size {
                let p1_idx = (xorshift64_star(&mut rng) as usize) % parent_pool;
                let p2_idx = (xorshift64_star(&mut rng) as usize) % parent_pool;
                let parent_a = &population[p1_idx].knob_values;
                let parent_b = &population[p2_idx].knob_values;

                let mut child_vals = Vec::with_capacity(knobs.len());
                for (i, k) in knobs.iter().enumerate() {
                    let (lo, hi) = ordered_bounds(k.min, k.max);
                    let span = hi - lo;
                    let blend = next_unit_f32(&mut rng);
                    let crossed = parent_a[i] * blend + parent_b[i] * (1.0 - blend);
                    // Triangular zero-mean noise in [-1, 1].
                    let noise = next_unit_f32(&mut rng) - next_unit_f32(&mut rng);
                    let mutated = (crossed + noise * anneal * span).clamp(lo, hi);
                    child_vals.push(mutated);
                }

                let score = self.evaluate_candidate(seed, knobs, &child_vals, target, matches);
                candidates_evaluated += 1;
                if is_strictly_better(&score, &best, target.max_allowed_violations) {
                    best = score.clone();
                }
                next_gen.push(score);
            }
            population = next_gen;

            // Phase B: Adaptive coordinate descent around the current best candidate.
            for (i, k) in knobs.iter().enumerate() {
                let (lo, hi) = ordered_bounds(k.min, k.max);
                let span = (hi - lo).max(1e-4);
                let min_step = (k.step.abs() * 0.1).max(span * 0.002).max(1e-4);
                let max_step = (span * 0.35).max(min_step);
                let current_val = best.knob_values[i];
                let step = coord_steps[i];

                let mut improved_dim = false;
                for dir in [1.0f32, -1.0f32] {
                    let probe_val = (current_val + dir * step).clamp(lo, hi);
                    if (probe_val - current_val).abs() < 1e-6 {
                        continue;
                    }
                    let mut trial_vals = best.knob_values.clone();
                    trial_vals[i] = probe_val;

                    let score = self.evaluate_candidate(seed, knobs, &trial_vals, target, matches);
                    candidates_evaluated += 1;
                    if is_strictly_better(&score, &best, target.max_allowed_violations) {
                        best = score;
                        coord_steps[i] = (step * 1.15).min(max_step);
                        improved_dim = true;
                        break;
                    }
                }

                if !improved_dim {
                    coord_steps[i] = (step * 0.6).max(min_step);
                }
            }

            // Inject refined best back into the population so crossover leverages local gains.
            if let Some(worst_slot) = population.last_mut() {
                *worst_slot = best.clone();
            }
        }

        let best_loss = best.objective_loss;
        let improvement_percent = if initial_loss > 1e-9 {
            (((initial_loss - best_loss) / initial_loss) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let elapsed_us = start.elapsed().as_micros().max(1) as u64;

        FeelAutoTuneReceipt {
            iterations,
            candidates_evaluated,
            total_simulated_matches: candidates_evaluated * matches,
            initial_loss,
            best_loss,
            improvement_percent,
            best_candidate: best,
            elapsed_us,
        }
    }

    /// Zero-allocation headless combat match loop with per-tick invariant checks.
    fn simulate_single_match(
        &self,
        params: &MatchKnobParams,
        match_seed: u64,
        dt: f32,
    ) -> SingleMatchOutcome {
        let mut state = MatchSimState::new();
        let mut rng = match_seed;

        if !state.check_invariants(params) {
            return SingleMatchOutcome {
                player_won: false,
                peak_stress: 1.0,
                ttk_secs: (self.max_match_ticks as f32) * dt,
                violated: true,
            };
        }

        // Per-match deterministic variance so win_rate varies smoothly across [0, 1].
        let player_skill = (next_unit_f32(&mut rng) - 0.5) * 0.42;
        let enemy_skill = (next_unit_f32(&mut rng) - 0.5) * 0.42;
        let tempo = 0.85 + next_unit_f32(&mut rng) * 0.30;

        // Snappy gravity around ~20 m/s^2 maximizes dodge efficiency; overly floaty or heavy
        // gravity reduces dodge responsiveness.
        let grav_offset = (params.jump_gravity - 20.0) / 18.0;
        let dodge_bonus = 1.0 / (1.0 + grav_offset * grav_offset);
        let gravity_accel = -params.jump_gravity;
        let jump_impulse = 9.5f32;

        let mut finish_tick = self.max_match_ticks;

        for tick in 0..self.max_match_ticks {
            // 1. Hitstop freeze frame handling.
            if state.hitstop_remaining > 0 {
                state.hitstop_remaining -= 1;
                state.total_hitstop_ticks += 1;
                if state.total_hitstop_ticks > self.max_match_ticks / 2 {
                    return SingleMatchOutcome {
                        player_won: false,
                        peak_stress: state.peak_stress,
                        ttk_secs: ((tick + 1) as f32) * dt,
                        violated: true,
                    };
                }
                continue;
            }

            // 2. Periodic dodging jumps and horizontal strafing.
            if tick % 45 == 0 && state.player_y <= 0.001 {
                state.player_vy = jump_impulse;
                let strafe_dir = if (xorshift64_star(&mut rng) & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
                state.player_vx = strafe_dir * params.move_speed;
            }
            if tick % 55 == 10 && state.enemy_y <= 0.001 {
                state.enemy_vy = jump_impulse * 0.9;
                let chase_dir = if state.player_x >= state.enemy_x {
                    1.0
                } else {
                    -1.0
                };
                state.enemy_vx =
                    chase_dir * params.move_speed * (0.75 + 0.25 * params.enemy_aggression);
            }

            // 3. Integrate kinematics for both combatants.
            state.player_vy += gravity_accel * dt;
            state.enemy_vy += gravity_accel * dt;
            state.player_x += state.player_vx * dt;
            state.enemy_x += state.enemy_vx * dt;
            state.player_y += state.player_vy * dt;
            state.enemy_y += state.enemy_vy * dt;

            if state.player_y <= 0.0 {
                state.player_y = 0.0;
                if state.player_vy < 0.0 {
                    state.player_vy = 0.0;
                }
            }
            if state.enemy_y <= 0.0 {
                state.enemy_y = 0.0;
                if state.enemy_vy < 0.0 {
                    state.enemy_vy = 0.0;
                }
            }
            state.player_vx *= 0.94;
            state.enemy_vx *= 0.94;

            // 4. Player attack exchange.
            state.player_cd -= dt;
            if state.player_cd <= 0.0 {
                state.player_cd = (0.45 + 0.025 * params.hitstop_frames) * tempo;
                // Recoil imparts physical kickback velocity; excessive recoil breaks speed bounds.
                state.player_vx -= params.weapon_recoil * 3.5;

                let recoil_accuracy = (1.0 / (1.0 + 0.18 * params.weapon_recoil)).clamp(0.12, 1.0);
                let hit_chance = (recoil_accuracy
                    * (1.0 + player_skill + params.custom_balance_bias))
                    .clamp(0.05, 0.98);
                let roll = next_unit_f32(&mut rng);
                if roll < hit_chance {
                    let dmg_roll = 0.85 + 0.30 * next_unit_f32(&mut rng);
                    let dmg =
                        (11.5 * params.damage_scale * dmg_roll).clamp(0.0, state.enemy_max_hp);
                    state.enemy_hp = (state.enemy_hp - dmg).max(0.0);

                    if params.hitstop_frames >= 1.0 && roll < hit_chance * 0.35 {
                        state.hitstop_remaining = params.hitstop_frames.round() as u32;
                    }

                    // Conserved treasury-to-player loot payout on hit.
                    let raw_payout = (10.0 * params.loot_multiplier).round() as i64;
                    let payout = raw_payout.min(state.treasury.max(0));
                    state.treasury -= payout;
                    state.player_gold += payout;
                }
            }

            // 5. Enemy attack exchange.
            state.enemy_cd -= dt;
            if state.enemy_cd <= 0.0 && state.enemy_hp > 0.0 {
                state.enemy_cd = (0.55 / params.enemy_aggression.max(0.05)) * tempo;
                let hit_chance =
                    (0.80 * (1.0 + enemy_skill) * (1.0 - 0.16 * dodge_bonus)).clamp(0.05, 0.98);
                let roll = next_unit_f32(&mut rng);
                if roll < hit_chance {
                    let dmg_roll = 0.85 + 0.30 * next_unit_f32(&mut rng);
                    let dmg = (12.5
                        * params.enemy_aggression.powf(0.30)
                        * params.damage_scale
                        * dmg_roll)
                        .clamp(0.0, state.player_max_hp);
                    state.player_hp = (state.player_hp - dmg).max(0.0);

                    let stress_spike = (dmg / state.player_max_hp) * 0.50
                        + 0.07 * params.enemy_aggression
                        + 0.025 * params.weapon_recoil
                        + 0.008 * params.hitstop_frames
                        + 0.08 * (1.0 - dodge_bonus);
                    state.stress = (state.stress + stress_spike).clamp(0.0, 1.0);
                    state.peak_stress = state.peak_stress.max(state.stress);
                }
            }

            // 6. Ambient low-HP tension and natural stress recovery.
            let hp_tension = (1.0 - state.player_hp / state.player_max_hp) * 0.65;
            if hp_tension > state.stress {
                state.stress = (state.stress + 0.40 * dt).min(hp_tension);
            } else {
                state.stress = (state.stress - 0.14 * dt).clamp(0.0, 1.0);
            }
            state.peak_stress = state.peak_stress.max(state.stress);

            // 7. Per-tick physics, combat, and economy invariant verification.
            if !state.check_invariants(params) {
                return SingleMatchOutcome {
                    player_won: false,
                    peak_stress: state.peak_stress,
                    ttk_secs: ((tick + 1) as f32) * dt,
                    violated: true,
                };
            }

            if state.enemy_hp <= 0.0 || state.player_hp <= 0.0 {
                finish_tick = tick + 1;
                break;
            }
        }

        let player_won = if state.enemy_hp <= 0.0 && state.player_hp > 0.0 {
            true
        } else if state.player_hp <= 0.0 {
            false
        } else {
            state.player_hp > state.enemy_hp
        };

        SingleMatchOutcome {
            player_won,
            peak_stress: state.peak_stress,
            ttk_secs: (finish_tick as f32) * dt,
            violated: false,
        }
    }
}

#[inline]
fn ordered_bounds(min: f32, max: f32) -> (f32, f32) {
    if min <= max { (min, max) } else { (max, min) }
}

#[inline]
fn clamp_knob(val: f32, min: f32, max: f32) -> f32 {
    let (lo, hi) = ordered_bounds(min, max);
    if val.is_finite() {
        val.clamp(lo, hi)
    } else {
        0.5 * (lo + hi)
    }
}

#[inline]
fn compute_objective_loss(
    win_rate: f32,
    peak_stress: f32,
    avg_ttk_secs: f32,
    violations: usize,
    target: &FeelObjectiveTarget,
) -> f32 {
    let win_err = win_rate - target.target_win_rate;
    let stress_err = peak_stress - target.target_peak_stress;
    let ttk_scale = target.target_avg_ttk_secs.abs().max(1.0);
    let ttk_err = (avg_ttk_secs - target.target_avg_ttk_secs) / ttk_scale;

    let base_loss = 2.0 * win_err * win_err
        + 1.5 * stress_err * stress_err
        + 2.0 * ttk_err * ttk_err
        + 0.5 * win_err.abs()
        + 0.35 * stress_err.abs()
        + 0.5 * ttk_err.abs();

    if violations > target.max_allowed_violations {
        let excess = (violations - target.max_allowed_violations) as f32;
        base_loss + VIOLATION_PENALTY_BASE + excess * VIOLATION_PENALTY_PER_ITEM
    } else {
        base_loss
    }
}

#[inline]
fn compare_candidates(
    a: &FeelCandidateScore,
    b: &FeelCandidateScore,
    max_allowed_violations: usize,
) -> Ordering {
    let a_bad = a.violations > max_allowed_violations;
    let b_bad = b.violations > max_allowed_violations;
    match (a_bad, b_bad) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => a
            .objective_loss
            .total_cmp(&b.objective_loss)
            .then_with(|| a.violations.cmp(&b.violations)),
    }
}

#[inline]
fn is_strictly_better(
    candidate: &FeelCandidateScore,
    current_best: &FeelCandidateScore,
    max_allowed_violations: usize,
) -> bool {
    compare_candidates(candidate, current_best, max_allowed_violations) == Ordering::Less
}

#[inline]
fn xorshift64_star(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn next_unit_f32(state: &mut u64) -> f32 {
    let bits = (xorshift64_star(state) >> 40) as u32;
    (bits as f32) / ((1u32 << 24) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_feel_knobs_unbalanced() -> Vec<FeelKnobSpec> {
        vec![
            FeelKnobSpec {
                name: "jump_gravity".to_string(),
                min: 6.0,
                max: 38.0,
                initial: 6.5,
                step: 2.0,
            },
            FeelKnobSpec {
                name: "weapon_recoil".to_string(),
                min: 0.2,
                max: 10.0,
                initial: 9.2,
                step: 0.75,
            },
            FeelKnobSpec {
                name: "hitstop_frames".to_string(),
                min: 0.0,
                max: 12.0,
                initial: 11.0,
                step: 1.0,
            },
            FeelKnobSpec {
                name: "enemy_aggression".to_string(),
                min: 0.3,
                max: 3.0,
                initial: 2.8,
                step: 0.2,
            },
        ]
    }

    #[test]
    fn feel_autotuner_converges_to_target_winrate_and_ttk_with_zero_violations() {
        let tuner = FeelAutoTuner::new();
        let knobs = standard_feel_knobs_unbalanced();
        let target = FeelObjectiveTarget {
            target_win_rate: 0.55,
            target_peak_stress: 0.70,
            target_avg_ttk_secs: 6.0,
            max_allowed_violations: 0,
        };

        let seed = 0xF0FE_A070_0001_2026;
        let receipt_a = tuner.optimize(seed, &knobs, &target, 16, 24);
        let receipt_b = tuner.optimize(seed, &knobs, &target, 16, 24);

        assert_eq!(receipt_a.iterations, 16);
        assert!(receipt_a.candidates_evaluated > 16);
        assert_eq!(
            receipt_a.total_simulated_matches,
            receipt_a.candidates_evaluated * 24
        );
        assert_eq!(
            receipt_a.best_candidate.violations, 0,
            "expected zero invariant violations, got {}",
            receipt_a.best_candidate.violations
        );
        assert!(
            receipt_a.best_loss < receipt_a.initial_loss * 0.25,
            "expected best_loss ({:.4}) < 25% of initial_loss ({:.4}); best={:?}",
            receipt_a.best_loss,
            receipt_a.initial_loss,
            receipt_a.best_candidate
        );
        assert!(
            receipt_a.improvement_percent > 75.0,
            "expected improvement_percent > 75%, got {:.2}%",
            receipt_a.improvement_percent
        );

        // Verify strict determinism across repeated runs with identical seed.
        assert_eq!(
            receipt_a.candidates_evaluated,
            receipt_b.candidates_evaluated
        );
        assert_eq!(
            receipt_a.total_simulated_matches,
            receipt_b.total_simulated_matches
        );
        assert_eq!(receipt_a.initial_loss, receipt_b.initial_loss);
        assert_eq!(receipt_a.best_loss, receipt_b.best_loss);
        assert_eq!(receipt_a.improvement_percent, receipt_b.improvement_percent);
        assert_eq!(receipt_a.best_candidate, receipt_b.best_candidate);
    }

    #[test]
    fn feel_autotuner_rejects_exploit_inducing_knob_configurations() {
        let tuner = FeelAutoTuner::new();
        // Deliberately include exploit-inducing regions in the search envelope AND start
        // from an exploit-inducing initial configuration:
        // - negative gravity (anti-gravity ceiling escape)
        // - negative weapon recoil (inverted kickback exploit)
        // - excessive hitstop frames (freeze soft-lock)
        // - negative loot multiplier (economy gold-drain exploit)
        let exploit_knobs = vec![
            FeelKnobSpec {
                name: "jump_gravity".to_string(),
                min: -5.0,
                max: 35.0,
                initial: -2.0,
                step: 3.0,
            },
            FeelKnobSpec {
                name: "weapon_recoil".to_string(),
                min: -3.0,
                max: 8.0,
                initial: -2.5,
                step: 0.8,
            },
            FeelKnobSpec {
                name: "hitstop_frames".to_string(),
                min: 0.0,
                max: 40.0,
                initial: 35.0,
                step: 2.0,
            },
            FeelKnobSpec {
                name: "loot_multiplier".to_string(),
                min: -2.0,
                max: 14.0,
                initial: -1.5,
                step: 1.0,
            },
            FeelKnobSpec {
                name: "enemy_aggression".to_string(),
                min: 0.3,
                max: 3.0,
                initial: 1.0,
                step: 0.2,
            },
        ];

        let target = FeelObjectiveTarget {
            target_win_rate: 0.55,
            target_peak_stress: 0.70,
            target_avg_ttk_secs: 6.0,
            max_allowed_violations: 0,
        };

        // 1. Direct evaluation of the exploit-inducing initial point must flag violations and
        //    apply the heavy rejection penalty.
        let exploit_vals: Vec<f32> = exploit_knobs.iter().map(|k| k.initial).collect();
        let exploit_score =
            tuner.evaluate_candidate(42, &exploit_knobs, &exploit_vals, &target, 16);
        assert!(
            exploit_score.violations > 0,
            "expected exploit configuration to trigger invariant violations"
        );
        assert!(
            exploit_score.objective_loss >= VIOLATION_PENALTY_BASE,
            "expected heavy violation penalty >= {VIOLATION_PENALTY_BASE}, got {}",
            exploit_score.objective_loss
        );

        // 2. Optimizer must reject all exploit-inducing configurations and converge to a
        //    clean, physically valid configuration with zero violations.
        let receipt = tuner.optimize(42, &exploit_knobs, &target, 16, 16);
        assert_eq!(
            receipt.best_candidate.violations, 0,
            "optimizer must reject exploit configs; got {} violations: {:?}",
            receipt.best_candidate.violations, receipt.best_candidate
        );
        assert!(
            receipt.best_loss < VIOLATION_PENALTY_BASE * 0.01,
            "expected clean feasible loss, got {}",
            receipt.best_loss
        );

        let best = &receipt.best_candidate.knob_values;
        assert!(
            best[0] > 1.0,
            "jump_gravity must be positive downward, got {}",
            best[0]
        );
        assert!(
            best[1] >= 0.0,
            "weapon_recoil must be non-negative, got {}",
            best[1]
        );
        assert!(
            best[2] <= MAX_SAFE_HITSTOP_FRAMES,
            "hitstop_frames must stay within safe freeze budget, got {}",
            best[2]
        );
        assert!(
            (0.0..=10.0).contains(&best[3]),
            "loot_multiplier must remain in conserved economy bounds, got {}",
            best[3]
        );
    }
}
