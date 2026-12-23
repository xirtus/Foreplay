// SPDX-License-Identifier: GPL-3.0-only
//! 10,000× Real-Time Headless Adversarial Prover (`foreplay-harness::prover_10kx`).
//!
//! Executes deterministic batch headless simulations across kinematic, combat, and
//! economy state machines while sweeping `foreplay-ir` [`FeelSpecKnob`] perturbations,
//! verifying hard runtime invariants at `> 10,000×` real-time speed.
//!
//! When an invariant violation is discovered, [`AdversarialProver10kX::minimize_reproducer`]
//! applies Zeller's delta-debugging (`ddmin`) algorithm to shrink arbitrarily long failing
//! traces into a `< 20`-event 1-minimal deterministic reproducer.
//!
//! Zero `unsafe` code.

use std::time::Instant;

use foreplay_ir::FeelSpecKnob;

/// Number of simulated actors per headless prover episode.
const ACTOR_COUNT: usize = 4;

/// Arena half-extent in meters for kinematic bounds checking.
const ARENA_HALF_EXTENT: f32 = 500.0;

/// Maximum physically valid actor speed in m/s.
const MAX_VALID_SPEED: f32 = 120.0;

/// Conserved total economy supply (actors + world treasury) per episode.
const INITIAL_TOTAL_GOLD_SUPPLY: i64 = 100_000;

/// Action codes dispatched by [`ProverEvent`].
pub const ACTION_MOVE_STEP: u8 = 0;
pub const ACTION_JUMP: u8 = 1;
pub const ACTION_LIGHT_ATTACK: u8 = 2;
pub const ACTION_HEAVY_ATTACK: u8 = 3;
pub const ACTION_GUARD_HEAL: u8 = 4;
pub const ACTION_TRADE_GOLD: u8 = 5;
pub const ACTION_LOOT_CLAIM: u8 = 6;
pub const ACTION_KNOB_PERTURB: u8 = 7;

/// Deterministic input / perturbation event recorded or replayed by [`AdversarialProver10kX`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProverEvent {
    /// Simulation tick index when this event occurred.
    pub tick: u32,
    /// Target actor slot (`0..4`).
    pub actor_id: u16,
    /// Action opcode (`0..=7`).
    pub action_code: u8,
    /// Signed perturbation delta applied to a `FeelSpecKnob` or movement axis.
    pub knob_delta: f32,
}

/// Captured invariant violation with a delta-minimized deterministic reproducer trace.
#[derive(Clone, Debug, PartialEq)]
pub struct ProverInvariantViolation {
    /// Zero-based episode index where the violation occurred.
    pub episode_id: u32,
    /// Tick at which the invariant failed.
    pub failing_tick: u32,
    /// Human-readable description of the violated invariant.
    pub reason: String,
    /// Minimal deterministic event sequence reproducing this violation.
    pub minimal_reproducer: Vec<ProverEvent>,
    /// Deterministic FNV-1a 64-bit hash of the failing simulation state.
    pub state_hash: u64,
}

/// Telemetry and violation report returned by [`AdversarialProver10kX::run_sweep`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProverSweepReport {
    /// Number of headless episodes completed.
    pub episodes_run: usize,
    /// Total deterministic simulation ticks executed across all episodes.
    pub total_ticks_simulated: u64,
    /// Wall-clock duration of the entire sweep in microseconds.
    pub wall_elapsed_us: u64,
    /// Equivalent real-time game seconds simulated (`total_ticks_simulated / tick_hz`).
    pub simulated_seconds: f64,
    /// Achieved speedup factor vs. real-time (`simulated_seconds / wall_elapsed_seconds`).
    pub speedup_vs_realtime: f64,
    /// All invariant violations discovered during the sweep (empty when 100% clean).
    pub violations: Vec<ProverInvariantViolation>,
}

/// Active tuning parameters derived from [`FeelSpecKnob`] definitions for an episode.
#[derive(Clone, Copy, Debug, PartialEq)]
struct EpisodeKnobParams {
    move_speed: f32,
    gravity: f32,
    jump_impulse: f32,
    damage_scale: f32,
    loot_multiplier: f32,
    max_hp: f32,
    max_stamina: f32,
}

impl EpisodeKnobParams {
    fn from_knobs_and_seed(knobs: &[FeelSpecKnob], episode_seed: u64) -> Self {
        let mut rng = episode_seed ^ 0x9E37_79B9_7F4A_7C15;
        let sample = |key: &str, fallback: f32, state: &mut u64| -> f32 {
            let u = next_unit_f32(state);
            if let Some(knob) = knobs.iter().find(|k| k.key == key) {
                let lo = knob.min as f32;
                let hi = knob.max as f32;
                (lo + (hi - lo) * u).clamp(lo, hi)
            } else {
                fallback
            }
        };

        Self {
            move_speed: sample("kinematics.move_speed", 8.0, &mut rng),
            gravity: sample("kinematics.gravity", -20.0, &mut rng),
            jump_impulse: sample("kinematics.jump_impulse", 9.5, &mut rng),
            damage_scale: sample("combat.damage_scale", 1.0, &mut rng),
            loot_multiplier: sample("economy.loot_multiplier", 1.0, &mut rng),
            max_hp: 100.0,
            max_stamina: 100.0,
        }
    }
}

/// Fixed-layout, zero-allocation deterministic state machine covering kinematics,
/// combat, and economy conservation for a single episode.
#[derive(Clone, Copy, Debug)]
struct DeterministicEpisodeState {
    pos_x: [f32; ACTOR_COUNT],
    pos_y: [f32; ACTOR_COUNT],
    vel_x: [f32; ACTOR_COUNT],
    vel_y: [f32; ACTOR_COUNT],
    hp: [f32; ACTOR_COUNT],
    stamina: [f32; ACTOR_COUNT],
    gold: [i64; ACTOR_COUNT],
    treasury: i64,
    total_supply: i64,
    params: EpisodeKnobParams,
}

impl DeterministicEpisodeState {
    #[inline]
    fn new(params: EpisodeKnobParams) -> Self {
        let per_actor_gold = 1_000_i64;
        let treasury = INITIAL_TOTAL_GOLD_SUPPLY - per_actor_gold * (ACTOR_COUNT as i64);
        Self {
            pos_x: [-12.0, -4.0, 4.0, 12.0],
            pos_y: [0.0; ACTOR_COUNT],
            vel_x: [0.0; ACTOR_COUNT],
            vel_y: [0.0; ACTOR_COUNT],
            hp: [params.max_hp; ACTOR_COUNT],
            stamina: [params.max_stamina; ACTOR_COUNT],
            gold: [per_actor_gold; ACTOR_COUNT],
            treasury,
            total_supply: INITIAL_TOTAL_GOLD_SUPPLY,
            params,
        }
    }

    /// Advances the deterministic kinematic/combat/economy state machine by one event + tick.
    #[inline]
    fn step_event(&mut self, event: ProverEvent, dt: f32) {
        let actor = (event.actor_id as usize) % ACTOR_COUNT;
        let target = (actor + 1) % ACTOR_COUNT;

        match event.action_code & 0x07 {
            ACTION_MOVE_STEP => {
                let dir = event.knob_delta.clamp(-1.0, 1.0);
                self.vel_x[actor] =
                    (dir * self.params.move_speed).clamp(-MAX_VALID_SPEED, MAX_VALID_SPEED);
            }
            ACTION_JUMP => {
                if self.pos_y[actor] <= 0.001 && self.stamina[actor] >= 10.0 {
                    self.vel_y[actor] = self.params.jump_impulse;
                    self.stamina[actor] = (self.stamina[actor] - 10.0).max(0.0);
                }
            }
            ACTION_LIGHT_ATTACK => {
                if self.stamina[actor] >= 8.0 {
                    self.stamina[actor] = (self.stamina[actor] - 8.0).max(0.0);
                    let dmg = (8.0 * self.params.damage_scale).clamp(0.0, self.params.max_hp);
                    self.hp[target] = (self.hp[target] - dmg).max(0.0);
                }
            }
            ACTION_HEAVY_ATTACK => {
                if self.stamina[actor] >= 20.0 {
                    self.stamina[actor] = (self.stamina[actor] - 20.0).max(0.0);
                    let dmg = (18.0 * self.params.damage_scale).clamp(0.0, self.params.max_hp);
                    self.hp[target] = (self.hp[target] - dmg).max(0.0);
                }
            }
            ACTION_GUARD_HEAL => {
                self.hp[actor] = (self.hp[actor] + 6.0).min(self.params.max_hp);
                self.stamina[actor] = (self.stamina[actor] + 12.0).min(self.params.max_stamina);
            }
            ACTION_TRADE_GOLD => {
                let amount = ((event.knob_delta.abs() * 50.0) as i64).clamp(1, 50);
                let transfer = amount.min(self.gold[actor]);
                self.gold[actor] -= transfer;
                self.gold[target] += transfer;
            }
            ACTION_LOOT_CLAIM => {
                let raw_reward = (25.0 * self.params.loot_multiplier).clamp(1.0, 200.0) as i64;
                let payout = raw_reward.min(self.treasury.max(0));
                self.treasury -= payout;
                self.gold[actor] += payout;
            }
            _ => {
                // Bounded live FeelSpecKnob perturbation clamped to safe operating envelope.
                let delta = event.knob_delta.clamp(-0.5, 0.5);
                self.params.move_speed = (self.params.move_speed + delta).clamp(2.0, 24.0);
                self.params.damage_scale =
                    (self.params.damage_scale + delta * 0.1).clamp(0.25, 3.0);
            }
        }

        // Integrate kinematics and regenerate stamina for all actors.
        for i in 0..ACTOR_COUNT {
            self.vel_y[i] += self.params.gravity * dt;
            self.pos_x[i] =
                (self.pos_x[i] + self.vel_x[i] * dt).clamp(-ARENA_HALF_EXTENT, ARENA_HALF_EXTENT);
            self.pos_y[i] += self.vel_y[i] * dt;
            if self.pos_y[i] <= 0.0 {
                self.pos_y[i] = 0.0;
                if self.vel_y[i] < 0.0 {
                    self.vel_y[i] = 0.0;
                }
            }
            // Mild horizontal damping keeps velocities bounded.
            self.vel_x[i] *= 0.96;
            self.stamina[i] = (self.stamina[i] + 15.0 * dt).min(self.params.max_stamina);
            if self.hp[i] <= 0.0 {
                // Deterministic respawn keeps combat active across long 3,600-tick episodes.
                self.hp[i] = self.params.max_hp;
            }
        }
    }

    /// Validates all kinematic, combat, and economy conservation invariants.
    #[inline]
    fn check_invariants(&self) -> Result<(), &'static str> {
        let mut gold_sum = self.treasury;
        if self.treasury < 0 {
            return Err("economy violation: negative world treasury");
        }

        for i in 0..ACTOR_COUNT {
            let px = self.pos_x[i];
            let py = self.pos_y[i];
            let vx = self.vel_x[i];
            let vy = self.vel_y[i];
            let hp = self.hp[i];
            let st = self.stamina[i];

            if !px.is_finite() || !py.is_finite() || !vx.is_finite() || !vy.is_finite() {
                return Err("kinematic violation: non-finite position or velocity");
            }
            if px.abs() > ARENA_HALF_EXTENT + 1e-3 || py < -1e-3 {
                return Err("kinematic violation: actor escaped arena bounds");
            }
            if vx.abs() > MAX_VALID_SPEED + 1e-3 {
                return Err("kinematic violation: actor exceeded max velocity");
            }
            if !hp.is_finite() || hp < 0.0 || hp > self.params.max_hp + 1e-3 {
                return Err("combat violation: HP out of [0, max_hp] bounds");
            }
            if !st.is_finite() || st < 0.0 || st > self.params.max_stamina + 1e-3 {
                return Err("combat violation: stamina out of [0, max_stamina] bounds");
            }
            if self.gold[i] < 0 {
                return Err("economy violation: negative actor gold");
            }
            gold_sum = gold_sum.saturating_add(self.gold[i]);
        }

        if gold_sum != self.total_supply {
            return Err("economy violation: total gold supply not conserved");
        }

        Ok(())
    }

    /// Deterministic FNV-1a 64-bit hash over the full episode state.
    #[must_use]
    fn state_hash(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };

        for i in 0..ACTOR_COUNT {
            mix(&mut hash, &self.pos_x[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.pos_y[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.vel_x[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.vel_y[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.hp[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.stamina[i].to_bits().to_le_bytes());
            mix(&mut hash, &self.gold[i].to_le_bytes());
        }
        mix(&mut hash, &self.treasury.to_le_bytes());
        hash
    }
}

/// Configurable 10,000× real-time headless adversarial prover with [`FeelSpecKnob`]
/// perturbation sweeping and Zeller delta-debugging trace minimization.
#[derive(Clone, Debug)]
pub struct AdversarialProver10kX {
    /// Number of independent headless episodes to execute per sweep.
    pub episodes: usize,
    /// Number of fixed-step simulation ticks per episode (e.g., `3_600` = 60s at 60 Hz).
    pub ticks_per_episode: u32,
    /// Simulated tick rate in Hz (`60.0` by default).
    pub tick_hz: f64,
    /// Deterministic base PRNG seed.
    pub base_seed: u64,
    /// `FeelSpecKnob` parameter envelopes swept across episodes.
    pub feel_knobs: Vec<FeelSpecKnob>,
}

impl Default for AdversarialProver10kX {
    fn default() -> Self {
        Self::new(1_000, 3_600)
    }
}

impl AdversarialProver10kX {
    /// Creates a new headless prover configured for `episodes × ticks_per_episode` at 60 Hz.
    #[must_use]
    pub fn new(episodes: usize, ticks_per_episode: u32) -> Self {
        Self {
            episodes: episodes.max(1),
            ticks_per_episode: ticks_per_episode.max(1),
            tick_hz: 60.0,
            base_seed: 0xF0FE_91A7_1000_0001,
            feel_knobs: Self::default_feel_knobs(),
        }
    }

    /// Returns the default kinematic, combat, and economy [`FeelSpecKnob`] sweep ranges.
    #[must_use]
    pub fn default_feel_knobs() -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "kinematics.move_speed".to_string(),
                intent: "Horizontal locomotion speed envelope".to_string(),
                unit: "m/s".to_string(),
                min: 4.0,
                max: 20.0,
                default_value: 8.0,
            },
            FeelSpecKnob {
                key: "kinematics.gravity".to_string(),
                intent: "Vertical gravity acceleration".to_string(),
                unit: "m/s^2".to_string(),
                min: -35.0,
                max: -9.8,
                default_value: -20.0,
            },
            FeelSpecKnob {
                key: "kinematics.jump_impulse".to_string(),
                intent: "Vertical jump launch impulse".to_string(),
                unit: "m/s".to_string(),
                min: 5.0,
                max: 16.0,
                default_value: 9.5,
            },
            FeelSpecKnob {
                key: "combat.damage_scale".to_string(),
                intent: "Global combat damage multiplier".to_string(),
                unit: "x".to_string(),
                min: 0.5,
                max: 2.5,
                default_value: 1.0,
            },
            FeelSpecKnob {
                key: "economy.loot_multiplier".to_string(),
                intent: "Treasury loot payout multiplier".to_string(),
                unit: "x".to_string(),
                min: 0.5,
                max: 4.0,
                default_value: 1.0,
            },
        ]
    }

    /// Runs the full batch headless sweep across all configured episodes and returns a
    /// [`ProverSweepReport`] with achieved speedup vs. real-time and any minimized violations.
    #[must_use]
    pub fn run_sweep(&self) -> ProverSweepReport {
        let start = Instant::now();
        let dt = (1.0 / self.tick_hz.max(1.0)) as f32;
        let mut total_ticks_simulated = 0u64;
        let mut violations = Vec::new();

        for ep in 0..self.episodes {
            let episode_seed = self
                .base_seed
                .wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let params = EpisodeKnobParams::from_knobs_and_seed(&self.feel_knobs, episode_seed);
            let mut state = DeterministicEpisodeState::new(params);
            let mut rng = episode_seed ^ 0xA076_1D64_78BD_642F;

            for tick in 0..self.ticks_per_episode {
                let event = generate_event(tick, &mut rng);
                state.step_event(event, dt);
                total_ticks_simulated += 1;

                if let Err(reason) = state.check_invariants() {
                    // Reconstruct the exact prefix trace only on the rare failure path so the
                    // hot sweep loop performs zero heap allocations.
                    let failing_trace = self.materialize_episode_prefix(episode_seed, tick + 1);
                    let minimal_reproducer = Self::minimize_reproducer(&failing_trace, |sub| {
                        let mut replay = DeterministicEpisodeState::new(params);
                        for &ev in sub {
                            replay.step_event(ev, dt);
                            if replay.check_invariants().is_err() {
                                return true;
                            }
                        }
                        false
                    });

                    violations.push(ProverInvariantViolation {
                        episode_id: ep as u32,
                        failing_tick: tick,
                        reason: reason.to_string(),
                        minimal_reproducer,
                        state_hash: state.state_hash(),
                    });
                    break;
                }
            }
        }

        let elapsed = start.elapsed();
        let wall_elapsed_us = elapsed.as_micros().max(1) as u64;
        let wall_elapsed_secs = (wall_elapsed_us as f64) / 1_000_000.0;
        let simulated_seconds = (total_ticks_simulated as f64) / self.tick_hz.max(1.0);
        let speedup_vs_realtime = simulated_seconds / wall_elapsed_secs;

        ProverSweepReport {
            episodes_run: self.episodes,
            total_ticks_simulated,
            wall_elapsed_us,
            simulated_seconds,
            speedup_vs_realtime,
            violations,
        }
    }

    /// Shrinks a failing event trace into a 1-minimal deterministic reproducer using
    /// Zeller's delta-debugging (`ddmin`) algorithm.
    ///
    /// Returns an empty `Vec` if `events` is empty or does not satisfy `predicate`.
    #[must_use]
    pub fn minimize_reproducer(
        events: &[ProverEvent],
        predicate: impl Fn(&[ProverEvent]) -> bool,
    ) -> Vec<ProverEvent> {
        if events.is_empty() || !predicate(events) {
            return Vec::new();
        }
        if events.len() == 1 {
            return events.to_vec();
        }

        let mut current = events.to_vec();
        let mut n = 2usize;

        while current.len() >= 2 {
            let len = current.len();
            let chunk_size = len.div_ceil(n);
            let mut reduced = false;

            // 1. Try reducing directly to a single chunk (subset).
            let mut start = 0usize;
            while start < len {
                let end = (start + chunk_size).min(len);
                if end - start < len && predicate(&current[start..end]) {
                    current = current[start..end].to_vec();
                    n = 2;
                    reduced = true;
                    break;
                }
                start = end;
            }
            if reduced {
                continue;
            }

            // 2. Try removing a single chunk (complement).
            let mut start = 0usize;
            while start < len {
                let end = (start + chunk_size).min(len);
                let mut complement = Vec::with_capacity(len - (end - start));
                complement.extend_from_slice(&current[..start]);
                complement.extend_from_slice(&current[end..]);
                if !complement.is_empty() && predicate(&complement) {
                    current = complement;
                    n = (n - 1).max(2);
                    reduced = true;
                    break;
                }
                start = end;
            }
            if reduced {
                continue;
            }

            // 3. Increase granularity until 1-minimal.
            if n < len {
                n = (n.saturating_mul(2)).min(len);
            } else {
                break;
            }
        }

        current
    }

    fn materialize_episode_prefix(&self, episode_seed: u64, count: u32) -> Vec<ProverEvent> {
        let mut rng = episode_seed ^ 0xA076_1D64_78BD_642F;
        let mut out = Vec::with_capacity(count as usize);
        for tick in 0..count {
            out.push(generate_event(tick, &mut rng));
        }
        out
    }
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

#[inline]
fn generate_event(tick: u32, rng: &mut u64) -> ProverEvent {
    let r = xorshift64_star(rng);
    let actor_id = (r & 0x03) as u16;
    let action_code = ((r >> 8) & 0x07) as u8;
    let signed_raw = (((r >> 16) & 0xFFFF) as f32 / 32767.5) - 1.0;
    ProverEvent {
        tick,
        actor_id,
        action_code,
        knob_delta: signed_raw,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prover_10kx_exceeds_10000x_realtime_with_zero_false_positives() {
        let prover = AdversarialProver10kX::new(1_000, 3_600);
        let report = prover.run_sweep();

        assert_eq!(report.episodes_run, 1_000);
        assert_eq!(report.total_ticks_simulated, 3_600_000);
        assert!(
            report.violations.is_empty(),
            "expected zero false positives, got {} violations: {:?}",
            report.violations.len(),
            report.violations
        );
        assert!(
            (report.simulated_seconds - 60_000.0).abs() < 1e-3,
            "expected 60,000 simulated seconds, got {}",
            report.simulated_seconds
        );
        assert!(
            report.speedup_vs_realtime > 10_000.0,
            "expected >10,000x real-time speedup, got {:.1}x ({} us for {} ticks)",
            report.speedup_vs_realtime,
            report.wall_elapsed_us,
            report.total_ticks_simulated
        );
    }

    #[test]
    fn prover_delta_minimizer_shrinks_200_event_exploit_to_minimal_reproducer() {
        // Build a 200-event trace containing 196 benign noise events and a 4-event
        // ordered exploit sequence hidden at scattered ticks.
        let mut events = Vec::with_capacity(200);
        for tick in 0..200u32 {
            events.push(ProverEvent {
                tick,
                actor_id: (tick % 4) as u16,
                action_code: ACTION_MOVE_STEP,
                knob_delta: 0.25,
            });
        }

        // Inject a 4-step exploit sequence:
        // Step 1 (tick 17): actor 2 triggers ACTION_KNOB_PERTURB with delta 0.99
        // Step 2 (tick 63): actor 2 triggers ACTION_TRADE_GOLD with delta 0.77
        // Step 3 (tick 129): actor 2 triggers ACTION_HEAVY_ATTACK with delta -0.88
        // Step 4 (tick 184): actor 2 triggers ACTION_LOOT_CLAIM with delta 0.66
        events[17] = ProverEvent {
            tick: 17,
            actor_id: 2,
            action_code: ACTION_KNOB_PERTURB,
            knob_delta: 0.99,
        };
        events[63] = ProverEvent {
            tick: 63,
            actor_id: 2,
            action_code: ACTION_TRADE_GOLD,
            knob_delta: 0.77,
        };
        events[129] = ProverEvent {
            tick: 129,
            actor_id: 2,
            action_code: ACTION_HEAVY_ATTACK,
            knob_delta: -0.88,
        };
        events[184] = ProverEvent {
            tick: 184,
            actor_id: 2,
            action_code: ACTION_LOOT_CLAIM,
            knob_delta: 0.66,
        };

        // Stateful exploit predicate: returns true iff all 4 exploit stages execute in order.
        let exploit_predicate = |trace: &[ProverEvent]| -> bool {
            let mut stage = 0u8;
            for ev in trace {
                if ev.actor_id != 2 {
                    continue;
                }
                match stage {
                    0 if ev.action_code == ACTION_KNOB_PERTURB && ev.knob_delta > 0.9 => stage = 1,
                    1 if ev.action_code == ACTION_TRADE_GOLD && ev.knob_delta > 0.7 => stage = 2,
                    2 if ev.action_code == ACTION_HEAVY_ATTACK && ev.knob_delta < -0.8 => stage = 3,
                    3 if ev.action_code == ACTION_LOOT_CLAIM && ev.knob_delta > 0.6 => return true,
                    _ => {}
                }
            }
            false
        };

        assert!(exploit_predicate(&events));

        let minimal = AdversarialProver10kX::minimize_reproducer(&events, exploit_predicate);

        assert!(
            minimal.len() < 20,
            "expected minimal reproducer < 20 events, got {}",
            minimal.len()
        );
        assert_eq!(
            minimal.len(),
            4,
            "expected exact 4-event minimal reproducer"
        );
        assert!(exploit_predicate(&minimal));

        // Prove 1-minimality: removing any single event breaks reproduction.
        for drop_idx in 0..minimal.len() {
            let mut shrunk = minimal.clone();
            shrunk.remove(drop_idx);
            assert!(
                !exploit_predicate(&shrunk),
                "reproducer is not 1-minimal: dropping index {drop_idx} still reproduces"
            );
        }
    }
}
