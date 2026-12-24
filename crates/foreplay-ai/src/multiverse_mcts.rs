//! Precognitive World-Forking MCTS Boss & Tactical Planner (`foreplay-ai::multiverse_mcts`).
//!
//! Clean-room `MPL-2.0` tactical planner (`Wave 23`: `#265`, `#272`) operating over any
//! deterministic [`ForkableSimWorld`] (and its blanket alias [`ForkableCombatWorld`]) without
//! introducing circular Cargo dependencies between `foreplay-ai` and `foreplay-core`:
//! - [`ForkableSimWorld`] / [`ForkableCombatWorld`]: Clean generic world-forking trait exposing
//!   `clone_fork`, `legal_boss_actions`, `legal_player_responses`, `step_simultaneous_turn`,
//!   `evaluate_boss_utility`, and `is_terminal`.
//! - [`ArcPagedSimAdapter`] & [`PagedWorldRules`]: Zero-duplication adapter pattern enabling
//!   `Arc`-paged Copy-on-Write world tables (such as `foreplay-core`'s `MultiverseCowWorld` pages
//!   in downstream crates) to drive MCTS rollouts with `O(1)` untouched-page sharing.
//! - [`PrecognitiveCombatArena`] (aliased as [`DeterministicDuelWorld`]): Sub-stepped deterministic
//!   frame-data combat simulator modeling boss attack windups, directional sweep/slam/thrust
//!   hitboxes, cooldown & stamina masks, and player directional dodges (`Left`, `Right`, `Back`,
//!   `Parry`, `GreedyAttack`) with velocity/momentum commitment.
//! - [`MultiverseMctsDirector`]: Deterministic UCB1 (`Q / N + c * sqrt(ln(N_parent) / N)`)
//!   Simultaneous/Maximin Monte Carlo Tree Search discovering frame-trap and dodge-catch attacks
//!   within a strict `iteration_budget`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

#[inline(always)]
const fn splitmix64_next(x: u64) -> u64 {
    let z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ============================================================================
// 1. Generic Forkable World Traits & Arc-Paged CoW Adapter Pattern
// ============================================================================

/// Generic deterministic simulation world capable of fast speculative timeline forking for
/// simultaneous/adversarial MCTS planning (`#265`, `#272`).
pub trait ForkableSimWorld: Clone + fmt::Debug {
    /// Boss / planner action space.
    type BossAction: Copy + Eq + Ord + fmt::Debug;
    /// Player / adversary counter-response space.
    type PlayerAction: Copy + Eq + Ord + fmt::Debug;

    /// Forks an independent future timeline branch from the current state.
    fn clone_fork(&self) -> Self {
        self.clone()
    }

    /// Returns all currently legal boss actions (respecting stamina and cooldown masks).
    fn legal_boss_actions(&self) -> Vec<Self::BossAction>;

    /// Returns all currently legal player counter-responses (respecting stamina and stance masks).
    fn legal_player_responses(&self) -> Vec<Self::PlayerAction>;

    /// Advances the forked timeline deterministically by one simultaneous tactical turn.
    fn step_simultaneous_turn(
        &mut self,
        boss_action: Self::BossAction,
        player_response: Self::PlayerAction,
    );

    /// Evaluates scalar boss utility (higher favors the boss; negative favors the player).
    fn evaluate_boss_utility(&self) -> f32;

    /// Returns `true` when combat has reached KO or max lookahead horizon.
    fn is_terminal(&self) -> bool;
}

/// Blanket trait alias satisfied automatically by any [`ForkableSimWorld`] implementation.
pub trait ForkableCombatWorld: ForkableSimWorld {}

impl<T: ForkableSimWorld> ForkableCombatWorld for T {}

/// Rules trait plugging any immutable `Arc<Page>` directory into [`ArcPagedSimAdapter`] so
/// downstream crates can run MCTS directly over `foreplay-core`'s `MultiversePage64` pages
/// without circular dependencies.
pub trait PagedWorldRules<Page: Clone + fmt::Debug>: Clone + fmt::Debug {
    type BossAction: Copy + Eq + Ord + fmt::Debug;
    type PlayerAction: Copy + Eq + Ord + fmt::Debug;

    fn legal_boss_actions(&self, pages: &[Arc<Page>], tick: u64) -> Vec<Self::BossAction>;
    fn legal_player_responses(&self, pages: &[Arc<Page>], tick: u64) -> Vec<Self::PlayerAction>;
    fn step_pages(
        &mut self,
        pages: &mut Vec<Arc<Page>>,
        tick: u64,
        boss_action: Self::BossAction,
        player_response: Self::PlayerAction,
    );
    fn evaluate_boss_utility(&self, pages: &[Arc<Page>], tick: u64) -> f32;
    fn is_terminal(&self, pages: &[Arc<Page>], tick: u64) -> bool;
}

/// Zero-copy `Arc`-paged CoW simulation adapter implementing [`ForkableSimWorld`].
#[derive(Clone, Debug)]
pub struct ArcPagedSimAdapter<Page: Clone + fmt::Debug, R: PagedWorldRules<Page>> {
    pub pages: Vec<Arc<Page>>,
    pub tick: u64,
    pub rules: R,
}

impl<Page: Clone + fmt::Debug, R: PagedWorldRules<Page>> ArcPagedSimAdapter<Page, R> {
    /// Wraps an initial `Arc<Page>` directory and deterministic rule set.
    #[must_use]
    pub fn new(pages: Vec<Arc<Page>>, rules: R) -> Self {
        Self {
            pages,
            tick: 0,
            rules,
        }
    }

    /// Counts how many `Arc` pages remain pointer-shared (`Arc::ptr_eq`) with `other`.
    #[must_use]
    pub fn shared_page_count(&self, other: &Self) -> usize {
        self.pages
            .iter()
            .zip(other.pages.iter())
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .count()
    }
}

impl<Page: Clone + fmt::Debug, R: PagedWorldRules<Page>> ForkableSimWorld
    for ArcPagedSimAdapter<Page, R>
{
    type BossAction = R::BossAction;
    type PlayerAction = R::PlayerAction;

    fn legal_boss_actions(&self) -> Vec<Self::BossAction> {
        self.rules.legal_boss_actions(&self.pages, self.tick)
    }

    fn legal_player_responses(&self) -> Vec<Self::PlayerAction> {
        self.rules.legal_player_responses(&self.pages, self.tick)
    }

    fn step_simultaneous_turn(
        &mut self,
        boss_action: Self::BossAction,
        player_response: Self::PlayerAction,
    ) {
        self.rules
            .step_pages(&mut self.pages, self.tick, boss_action, player_response);
        self.tick = self.tick.saturating_add(1);
    }

    fn evaluate_boss_utility(&self) -> f32 {
        self.rules.evaluate_boss_utility(&self.pages, self.tick)
    }

    fn is_terminal(&self) -> bool {
        self.rules.is_terminal(&self.pages, self.tick)
    }
}

// ============================================================================
// 2. Concrete PrecognitiveCombatArena / DeterministicDuelWorld
// ============================================================================

/// Boss tactical actions modeled with distinct windups, hitboxes, stamina costs, and cooldowns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BossTacticalAction {
    /// Slow, high-damage linear overhead slam (`x in [-0.75, 0.75]`, `z in [0.5, 4.2]`).
    VerticalSlam = 0,
    /// Fast sweeping arc catching rightward momentum (`x in [-0.25, 5.0]`, `z in [0.4, 4.6]`).
    RightwardSweep = 1,
    /// Fast sweeping arc catching leftward momentum (`x in [-5.0, 0.25]`, `z in [0.4, 4.6]`).
    LeftwardSweep = 2,
    /// Fast deep forward thrust catching backsteps (`x in [-1.1, 1.1]`, `z in [0.5, 6.2]`).
    LungingThrust = 3,
    /// Low-cost feint that baits `Parry`, drains opponent stamina, and tracks laterally.
    FrameTrapFeint = 4,
    /// Zero-cost defensive recovery stance replenishing boss stamina.
    GuardRecover = 5,
}

impl BossTacticalAction {
    const ALL: [Self; 6] = [
        Self::VerticalSlam,
        Self::RightwardSweep,
        Self::LeftwardSweep,
        Self::LungingThrust,
        Self::FrameTrapFeint,
        Self::GuardRecover,
    ];

    /// Stamina required to initiate this boss action.
    #[must_use]
    pub const fn stamina_cost(self) -> f32 {
        match self {
            Self::VerticalSlam => 24.0,
            Self::RightwardSweep | Self::LeftwardSweep => 18.0,
            Self::LungingThrust => 20.0,
            Self::FrameTrapFeint => 5.0,
            Self::GuardRecover => 0.0,
        }
    }

    /// Cooldown in turns imposed after executing this action.
    #[must_use]
    pub const fn cooldown_turns(self) -> u8 {
        match self {
            Self::VerticalSlam => 2,
            Self::RightwardSweep | Self::LeftwardSweep => 1,
            Self::LungingThrust => 2,
            Self::FrameTrapFeint | Self::GuardRecover => 0,
        }
    }

    #[must_use]
    const fn index(self) -> usize {
        self as usize
    }
}

/// Player directional dodge, parry, and punish responses with momentum & stamina commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PlayerTacticalResponse {
    Left = 0,
    Right = 1,
    Back = 2,
    Parry = 3,
    GreedyAttack = 4,
}

impl PlayerTacticalResponse {
    const ALL: [Self; 5] = [
        Self::Left,
        Self::Right,
        Self::Back,
        Self::Parry,
        Self::GreedyAttack,
    ];

    /// Stamina required to perform a clean directional dodge, parry, or counter-attack.
    #[must_use]
    pub const fn stamina_cost(self) -> f32 {
        match self {
            Self::Left | Self::Right => 18.0,
            Self::Back => 16.0,
            Self::Parry => 20.0,
            Self::GreedyAttack => 10.0,
        }
    }
}

/// Concrete deterministic frame-data & momentum-commitment duel arena (`#265`).
///
/// Models continuous XZ kinematics (`position`, `velocity`) sub-stepped across each boss windup
/// window (`t_hit`) so momentum inertia (`player_vel`) directly governs whether a dodge reverses
/// in time or carries the player straight into a dodge-catch sweep or frame-trap hitbox.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecognitiveCombatArena {
    pub boss_pos: [f32; 2],
    pub boss_hp: f32,
    pub boss_max_hp: f32,
    pub boss_stamina: f32,
    pub boss_max_stamina: f32,
    pub boss_cooldowns: [u8; 6],
    pub player_pos: [f32; 2],
    pub player_vel: [f32; 2],
    pub player_hp: f32,
    pub player_max_hp: f32,
    pub player_stamina: f32,
    pub player_max_stamina: f32,
    pub turn: u32,
    pub max_turns: u32,
    pub boss_damage_dealt: f32,
    pub player_damage_dealt: f32,
    pub frame_traps_landed: u32,
}

/// Ergonomic alias for [`PrecognitiveCombatArena`].
pub type DeterministicDuelWorld = PrecognitiveCombatArena;

impl Default for PrecognitiveCombatArena {
    fn default() -> Self {
        Self::new([0.0, 2.5], [0.0, 0.0], 100.0)
    }
}

impl PrecognitiveCombatArena {
    /// Creates a duel arena with boss at origin `(0, 0)` facing `+Z` toward `player_pos`.
    #[must_use]
    pub fn new(player_pos: [f32; 2], player_vel: [f32; 2], player_stamina: f32) -> Self {
        Self {
            boss_pos: [0.0, 0.0],
            boss_hp: 200.0,
            boss_max_hp: 200.0,
            boss_stamina: 100.0,
            boss_max_stamina: 100.0,
            boss_cooldowns: [0; 6],
            player_pos,
            player_vel,
            player_hp: 100.0,
            player_max_hp: 100.0,
            player_stamina: player_stamina.clamp(0.0, 100.0),
            player_max_stamina: 100.0,
            turn: 0,
            max_turns: 8,
            boss_damage_dealt: 0.0,
            player_damage_dealt: 0.0,
            frame_traps_landed: 0,
        }
    }

    #[inline]
    fn attack_spec(action: BossTacticalAction) -> (f32, f32, [f32; 2], [f32; 2]) {
        // Returns (windup_sec, damage, x_rel_bounds, z_rel_bounds)
        match action {
            BossTacticalAction::VerticalSlam => (0.56, 34.0, [-0.75, 0.75], [0.5, 4.2]),
            BossTacticalAction::RightwardSweep => (0.26, 26.0, [-0.25, 5.0], [0.4, 4.6]),
            BossTacticalAction::LeftwardSweep => (0.26, 26.0, [-5.0, 0.25], [0.4, 4.6]),
            BossTacticalAction::LungingThrust => (0.24, 23.0, [-1.1, 1.1], [0.5, 6.2]),
            BossTacticalAction::FrameTrapFeint => (0.20, 0.0, [0.0, 0.0], [0.0, 0.0]),
            BossTacticalAction::GuardRecover => (0.30, 0.0, [0.0, 0.0], [0.0, 0.0]),
        }
    }

    /// Sub-steps player velocity & position under finite steering acceleration (momentum inertia).
    fn simulate_player_kinematics(
        &mut self,
        response: PlayerTacticalResponse,
        duration_sec: f32,
        has_dodge_stamina: bool,
    ) {
        const SUBSTEPS: usize = 4;
        let dt = duration_sec / (SUBSTEPS as f32);
        let steer_accel = if has_dodge_stamina { 14.0_f32 } else { 3.5_f32 };
        let drag = 0.90_f32;

        let (target_vx, target_vz, steer_x, steer_z, accel_scale) = match response {
            PlayerTacticalResponse::Left => (-6.5_f32, 0.0_f32, true, true, 1.0_f32),
            PlayerTacticalResponse::Right => (6.5_f32, 0.0_f32, true, true, 1.0_f32),
            PlayerTacticalResponse::Back => (0.0_f32, 6.0_f32, false, true, 1.0_f32),
            // Planting feet to parry brakes velocity slower than an explosive lateral dodge.
            PlayerTacticalResponse::Parry => (0.0_f32, 0.0_f32, true, true, 0.42_f32),
            PlayerTacticalResponse::GreedyAttack => (0.0_f32, -1.6_f32, false, true, 1.0_f32),
        };
        let eff_accel = steer_accel * accel_scale;

        for _ in 0..SUBSTEPS {
            if steer_x {
                let dv = (target_vx - self.player_vel[0]).clamp(-eff_accel * dt, eff_accel * dt);
                self.player_vel[0] += dv;
            } else {
                self.player_vel[0] *= drag;
            }

            if steer_z {
                let dv = (target_vz - self.player_vel[1]).clamp(-eff_accel * dt, eff_accel * dt);
                self.player_vel[1] += dv;
            } else {
                self.player_vel[1] *= drag;
            }

            self.player_pos[0] += self.player_vel[0] * dt;
            self.player_pos[1] += self.player_vel[1] * dt;
        }
    }
}

impl ForkableSimWorld for PrecognitiveCombatArena {
    type BossAction = BossTacticalAction;
    type PlayerAction = PlayerTacticalResponse;

    fn legal_boss_actions(&self) -> Vec<Self::BossAction> {
        let mut out = Vec::with_capacity(BossTacticalAction::ALL.len());
        for action in BossTacticalAction::ALL {
            let idx = action.index();
            if self.boss_cooldowns[idx] == 0 && self.boss_stamina >= action.stamina_cost() {
                out.push(action);
            }
        }
        if out.is_empty() {
            out.push(BossTacticalAction::GuardRecover);
        }
        out
    }

    fn legal_player_responses(&self) -> Vec<Self::PlayerAction> {
        let mut out = Vec::with_capacity(PlayerTacticalResponse::ALL.len());
        for resp in PlayerTacticalResponse::ALL {
            if self.player_stamina >= resp.stamina_cost() {
                out.push(resp);
            }
        }
        if out.is_empty() {
            // Exhausted player can still attempt a desperate non-i-frame greedy swing.
            out.push(PlayerTacticalResponse::GreedyAttack);
        }
        out
    }

    fn step_simultaneous_turn(
        &mut self,
        boss_action: Self::BossAction,
        player_response: Self::PlayerAction,
    ) {
        if self.is_terminal() {
            return;
        }

        // 1. Tick down active cooldowns before applying new action cooldown.
        for cd in &mut self.boss_cooldowns {
            if *cd > 0 {
                *cd -= 1;
            }
        }

        // 2. Pay boss & player stamina costs.
        let boss_cost = boss_action.stamina_cost();
        self.boss_stamina = (self.boss_stamina - boss_cost).max(0.0);
        self.boss_cooldowns[boss_action.index()] = boss_action.cooldown_turns();

        let player_cost = player_response.stamina_cost();
        let has_full_stamina = self.player_stamina >= player_cost;
        self.player_stamina = (self.player_stamina - player_cost).max(0.0);

        let (windup_sec, base_damage, x_bounds, z_bounds) = Self::attack_spec(boss_action);

        // 3. Simulate player momentum commitment during the boss attack's windup window.
        self.simulate_player_kinematics(player_response, windup_sec, has_full_stamina);

        let rel_x = self.player_pos[0] - self.boss_pos[0];
        let rel_z = self.player_pos[1] - self.boss_pos[1];
        let in_hitbox = rel_x >= x_bounds[0]
            && rel_x <= x_bounds[1]
            && rel_z >= z_bounds[0]
            && rel_z <= z_bounds[1];

        let player_speed = (self.player_vel[0] * self.player_vel[0]
            + self.player_vel[1] * self.player_vel[1])
            .sqrt();
        let player_in_range = rel_x.abs() <= 2.6 && (0.2..=3.6).contains(&rel_z);

        // 4. Resolve hitboxes, parry timing, frame-traps, and punishes.
        match boss_action {
            BossTacticalAction::VerticalSlam
            | BossTacticalAction::RightwardSweep
            | BossTacticalAction::LeftwardSweep
            | BossTacticalAction::LungingThrust => {
                if in_hitbox {
                    match player_response {
                        PlayerTacticalResponse::Parry => {
                            // High momentum destabilizes stance and causes guard-break chip.
                            if has_full_stamina && player_speed <= 2.5 {
                                let parry_punish = 14.0;
                                self.boss_hp = (self.boss_hp - parry_punish).max(0.0);
                                self.player_damage_dealt += parry_punish;
                            } else {
                                let chip = base_damage * 0.75;
                                self.player_hp = (self.player_hp - chip).max(0.0);
                                self.boss_damage_dealt += chip;
                                self.player_stamina = (self.player_stamina - 12.0).max(0.0);
                            }
                        }
                        PlayerTacticalResponse::GreedyAttack => {
                            // Fast sweep/thrust frame-traps a greedy attack; slow slam trades/loses to fast interrupt.
                            if windup_sec <= 0.30 {
                                let trap_dmg = base_damage * 1.35;
                                self.player_hp = (self.player_hp - trap_dmg).max(0.0);
                                self.boss_damage_dealt += trap_dmg;
                                self.frame_traps_landed += 1;
                            } else {
                                let trade_boss_dmg = base_damage * 0.85;
                                let player_poke = if has_full_stamina { 16.0 } else { 8.0 };
                                self.player_hp = (self.player_hp - trade_boss_dmg).max(0.0);
                                self.boss_hp = (self.boss_hp - player_poke).max(0.0);
                                self.boss_damage_dealt += trade_boss_dmg;
                                self.player_damage_dealt += player_poke;
                            }
                        }
                        PlayerTacticalResponse::Left
                        | PlayerTacticalResponse::Right
                        | PlayerTacticalResponse::Back => {
                            // Dodge-catch hit! Momentum carried player into the active sweep/thrust arc.
                            self.player_hp = (self.player_hp - base_damage).max(0.0);
                            self.boss_damage_dealt += base_damage;
                            self.frame_traps_landed += 1;
                        }
                    }
                } else {
                    // Attack whiffed completely! Player can punish if using GreedyAttack or Parry-baiting fails.
                    if matches!(player_response, PlayerTacticalResponse::GreedyAttack)
                        && player_in_range
                    {
                        let punish = if has_full_stamina { 18.0 } else { 8.0 };
                        self.boss_hp = (self.boss_hp - punish).max(0.0);
                        self.player_damage_dealt += punish;
                    }
                }
            }
            BossTacticalAction::FrameTrapFeint => {
                self.boss_stamina = (self.boss_stamina + 14.0).min(self.boss_max_stamina);
                // Re-align laterally toward the player for next-turn frame-trap.
                self.boss_pos[0] += (self.player_pos[0] - self.boss_pos[0]).clamp(-0.9, 0.9);
                match player_response {
                    PlayerTacticalResponse::Parry => {
                        // Baited parry drains player stamina & grants boss frame advantage.
                        self.player_stamina = (self.player_stamina - 18.0).max(0.0);
                        self.frame_traps_landed += 1;
                    }
                    PlayerTacticalResponse::GreedyAttack if player_in_range => {
                        let poke = if has_full_stamina { 10.0 } else { 5.0 };
                        self.boss_hp = (self.boss_hp - poke).max(0.0);
                        self.player_damage_dealt += poke;
                    }
                    _ => {}
                }
            }
            BossTacticalAction::GuardRecover => {
                self.boss_stamina = (self.boss_stamina + 32.0).min(self.boss_max_stamina);
                if matches!(player_response, PlayerTacticalResponse::GreedyAttack)
                    && player_in_range
                {
                    let chipped = if has_full_stamina { 6.0 } else { 3.0 };
                    self.boss_hp = (self.boss_hp - chipped).max(0.0);
                    self.player_damage_dealt += chipped;
                }
            }
        }

        // 5. Passive stamina regen & subtle boss tracking step between turns.
        self.boss_stamina = (self.boss_stamina + 6.0).min(self.boss_max_stamina);
        self.player_stamina = (self.player_stamina + 8.0).min(self.player_max_stamina);
        self.boss_pos[0] += (self.player_pos[0] - self.boss_pos[0]).clamp(-0.35, 0.35);
        self.boss_pos[1] += ((self.player_pos[1] - 2.4) - self.boss_pos[1]).clamp(-0.35, 0.35);
        self.turn = self.turn.saturating_add(1);
    }

    fn evaluate_boss_utility(&self) -> f32 {
        let boss_frac = self.boss_hp / self.boss_max_hp.max(1.0);
        let player_frac = self.player_hp / self.player_max_hp.max(1.0);
        let hp_advantage = (boss_frac - player_frac) * 100.0;
        let dmg_delta = self.boss_damage_dealt - self.player_damage_dealt * 1.15;
        let trap_bonus = (self.frame_traps_landed as f32) * 8.0;
        let stam_advantage = (self.boss_stamina - self.player_stamina) * 0.12;
        let ko_bonus = if self.player_hp <= 0.0 {
            50.0
        } else if self.boss_hp <= 0.0 {
            -50.0
        } else {
            0.0
        };
        hp_advantage + dmg_delta + trap_bonus + stam_advantage + ko_bonus
    }

    fn is_terminal(&self) -> bool {
        self.boss_hp <= 0.0 || self.player_hp <= 0.0 || self.turn >= self.max_turns
    }
}

// ============================================================================
// 3. Deterministic UCB1 Simultaneous/Maximin MCTS Director
// ============================================================================

/// Configuration controlling deterministic [`MultiverseMctsDirector`] search budget and UCB1 exploration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiverseMctsConfig {
    /// Strict maximum MCTS simulation iterations per decision call.
    pub iteration_budget: usize,
    /// Maximum tree expansion depth (simultaneous turns) before rollout horizon.
    pub max_depth: usize,
    /// Deterministic pseudo-random rollout depth after expanding a new leaf node.
    pub rollout_depth: usize,
    /// UCB1 exploration constant `c` in `Q / N + c * sqrt(ln(N_parent) / N)`.
    pub exploration_c: f32,
    /// Deterministic PRNG seed controlling rollout action sampling.
    pub rng_seed: u64,
}

impl Default for MultiverseMctsConfig {
    fn default() -> Self {
        Self {
            iteration_budget: 256,
            max_depth: 3,
            rollout_depth: 2,
            exploration_c: std::f32::consts::SQRT_2,
            rng_seed: 0x2026_021B_CAFE_BEEF,
        }
    }
}

/// Per-action search statistics reported by [`MultiverseMctsDirector::search`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MctsActionStat<B> {
    pub action: B,
    pub visits: u32,
    pub mean_utility: f32,
    pub worst_counter_utility: f32,
    pub ucb1_score: f32,
}

/// Decision summary returned by [`MultiverseMctsDirector::search`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MctsPlanDecision<B, P> {
    pub best_boss_action: B,
    pub predicted_player_counter: Option<P>,
    pub expected_utility: f32,
    pub iterations_executed: usize,
    pub worlds_forked: usize,
    pub action_stats: Vec<MctsActionStat<B>>,
}

#[derive(Clone, Debug)]
struct PlayerEdge<P> {
    action: P,
    visits: u32,
    total_utility: f64,
    child_node: Option<usize>,
}

#[derive(Clone, Debug)]
struct BossEdge<B, P> {
    action: B,
    visits: u32,
    total_utility: f64,
    player_edges: Vec<PlayerEdge<P>>,
}

#[derive(Clone, Debug)]
struct MctsNode<W, B, P> {
    world: W,
    depth: usize,
    visits: u32,
    boss_edges: Vec<BossEdge<B, P>>,
}

impl<W: ForkableSimWorld> MctsNode<W, W::BossAction, W::PlayerAction> {
    fn new(world: W, depth: usize) -> Self {
        let boss_actions = world.legal_boss_actions();
        let player_actions = world.legal_player_responses();
        let boss_edges = boss_actions
            .into_iter()
            .map(|b_act| BossEdge {
                action: b_act,
                visits: 0,
                total_utility: 0.0,
                player_edges: player_actions
                    .iter()
                    .copied()
                    .map(|p_act| PlayerEdge {
                        action: p_act,
                        visits: 0,
                        total_utility: 0.0,
                        child_node: None,
                    })
                    .collect(),
            })
            .collect();
        Self {
            world,
            depth,
            visits: 0,
            boss_edges,
        }
    }
}

/// Deterministic Simultaneous/Maximin Monte Carlo Tree Search planner (`#265`, `#272`).
///
/// Uses UCB1 (`Q_norm + c * sqrt(ln(N_parent) / N)`) at both the boss decision layer and the
/// adversarial player counter-response layer across forked simulation timelines within a strict
/// [`MultiverseMctsConfig::iteration_budget`].
#[derive(Clone, Debug, Default)]
pub struct MultiverseMctsDirector {
    pub config: MultiverseMctsConfig,
}

impl MultiverseMctsDirector {
    /// Creates a new MCTS director with the given configuration.
    #[must_use]
    pub const fn new(config: MultiverseMctsConfig) -> Self {
        Self { config }
    }

    /// Runs deterministic UCB1 Simultaneous/Maximin MCTS from `root_world` and returns the
    /// optimal boss action alongside per-action statistics.
    ///
    /// # Panics
    /// Panics only if `root_world.legal_boss_actions()` returns an empty vector.
    pub fn search<W: ForkableSimWorld>(
        &self,
        root_world: &W,
    ) -> MctsPlanDecision<W::BossAction, W::PlayerAction> {
        let budget = self.config.iteration_budget.max(1);
        let c = if self.config.exploration_c.is_finite() && self.config.exploration_c >= 0.0 {
            f64::from(self.config.exploration_c)
        } else {
            std::f64::consts::SQRT_2
        };

        let mut nodes: Vec<MctsNode<W, W::BossAction, W::PlayerAction>> = Vec::with_capacity(64);
        nodes.push(MctsNode::new(root_world.clone_fork(), 0));
        let mut worlds_forked = 1_usize;

        assert!(
            !nodes[0].boss_edges.is_empty(),
            "ForkableSimWorld::legal_boss_actions must return at least one legal action"
        );

        if nodes[0].world.is_terminal() {
            let root_eval = nodes[0].world.evaluate_boss_utility();
            let action_stats = nodes[0]
                .boss_edges
                .iter()
                .map(|e| MctsActionStat {
                    action: e.action,
                    visits: 0,
                    mean_utility: root_eval,
                    worst_counter_utility: root_eval,
                    ucb1_score: 0.0,
                })
                .collect();
            return MctsPlanDecision {
                best_boss_action: nodes[0].boss_edges[0].action,
                predicted_player_counter: nodes[0].boss_edges[0]
                    .player_edges
                    .first()
                    .map(|p| p.action),
                expected_utility: root_eval,
                iterations_executed: 0,
                worlds_forked,
                action_stats,
            };
        }

        let mut rng_state = self.config.rng_seed;
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut iterations_executed = 0_usize;

        for _ in 0..budget {
            iterations_executed += 1;
            let mut path: Vec<(usize, usize, usize)> = Vec::with_capacity(self.config.max_depth);
            let mut cur_idx = 0_usize;

            let leaf_utility: f64 = loop {
                if nodes[cur_idx].world.is_terminal()
                    || nodes[cur_idx].depth >= self.config.max_depth
                    || nodes[cur_idx].boss_edges.is_empty()
                {
                    break f64::from(nodes[cur_idx].world.evaluate_boss_utility());
                }

                // 1. Boss layer UCB1 selection (or first unvisited boss edge).
                let parent_visits = nodes[cur_idx].visits.max(1) as f64;
                let boss_idx = select_boss_edge_ucb1(
                    &nodes[cur_idx].boss_edges,
                    parent_visits,
                    c,
                    min_u,
                    max_u,
                );

                let boss_action = nodes[cur_idx].boss_edges[boss_idx].action;
                if nodes[cur_idx].boss_edges[boss_idx].player_edges.is_empty() {
                    break f64::from(nodes[cur_idx].world.evaluate_boss_utility());
                }

                // 2. Adversarial Player layer UCB1 selection (minimizing boss utility).
                let boss_visits = nodes[cur_idx].boss_edges[boss_idx].visits.max(1) as f64;
                let player_idx = select_player_edge_ucb1(
                    &nodes[cur_idx].boss_edges[boss_idx].player_edges,
                    boss_visits,
                    c,
                    min_u,
                    max_u,
                );
                let player_action =
                    nodes[cur_idx].boss_edges[boss_idx].player_edges[player_idx].action;

                path.push((cur_idx, boss_idx, player_idx));

                if let Some(child_idx) =
                    nodes[cur_idx].boss_edges[boss_idx].player_edges[player_idx].child_node
                {
                    cur_idx = child_idx;
                    continue;
                }

                // 3. Expand new forked timeline node & evaluate deterministic rollout.
                let next_depth = nodes[cur_idx].depth + 1;
                let mut forked = nodes[cur_idx].world.clone_fork();
                worlds_forked += 1;
                forked.step_simultaneous_turn(boss_action, player_action);

                let rollout_val = if self.config.rollout_depth > 0 && !forked.is_terminal() {
                    let mut roll = forked.clone_fork();
                    worlds_forked += 1;
                    for _ in 0..self.config.rollout_depth {
                        if roll.is_terminal() {
                            break;
                        }
                        let b_opts = roll.legal_boss_actions();
                        let p_opts = roll.legal_player_responses();
                        if b_opts.is_empty() || p_opts.is_empty() {
                            break;
                        }
                        rng_state = splitmix64_next(rng_state);
                        let bi = (rng_state as usize) % b_opts.len();
                        rng_state = splitmix64_next(rng_state);
                        let pi = (rng_state as usize) % p_opts.len();
                        roll.step_simultaneous_turn(b_opts[bi], p_opts[pi]);
                    }
                    f64::from(roll.evaluate_boss_utility())
                } else {
                    f64::from(forked.evaluate_boss_utility())
                };

                let child_idx = nodes.len();
                nodes.push(MctsNode::new(forked, next_depth));
                nodes[cur_idx].boss_edges[boss_idx].player_edges[player_idx].child_node =
                    Some(child_idx);
                nodes[child_idx].visits += 1;
                break rollout_val;
            };

            min_u = min_u.min(leaf_utility);
            max_u = max_u.max(leaf_utility);

            // 4. Backpropagate utility up the traversed boss & adversarial player edges.
            for (n_idx, b_idx, p_idx) in path {
                nodes[n_idx].visits += 1;
                let b_edge = &mut nodes[n_idx].boss_edges[b_idx];
                b_edge.visits += 1;
                b_edge.total_utility += leaf_utility;
                let p_edge = &mut b_edge.player_edges[p_idx];
                p_edge.visits += 1;
                p_edge.total_utility += leaf_utility;
            }
        }

        // 5. Summarize root action statistics & select best minimax/UCB1 action.
        let root = &nodes[0];
        let root_visits = root.visits.max(1) as f64;
        let mut action_stats = Vec::with_capacity(root.boss_edges.len());
        let mut best_idx = 0_usize;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_visits = 0_u32;

        for (idx, b_edge) in root.boss_edges.iter().enumerate() {
            let mean = if b_edge.visits > 0 {
                b_edge.total_utility / f64::from(b_edge.visits)
            } else {
                f64::NEG_INFINITY
            };

            let worst_counter = b_edge
                .player_edges
                .iter()
                .filter(|p| p.visits > 0)
                .map(|p| p.total_utility / f64::from(p.visits))
                .min_by(f64::total_cmp)
                .unwrap_or(mean);

            let ucb1 = if b_edge.visits > 0 {
                normalize_utility(mean, min_u, max_u)
                    + c * (root_visits.ln() / f64::from(b_edge.visits)).sqrt()
            } else {
                f64::INFINITY
            };

            action_stats.push(MctsActionStat {
                action: b_edge.action,
                visits: b_edge.visits,
                mean_utility: mean as f32,
                worst_counter_utility: worst_counter as f32,
                ucb1_score: ucb1 as f32,
            });

            // UCB1 root selection uses the adversarial-rollout mean utility `Q / N`.
            let decision_score = mean;
            if b_edge.visits > 0
                && (decision_score > best_score
                    || ((decision_score - best_score).abs() < 1e-9 && b_edge.visits > best_visits))
            {
                best_score = decision_score;
                best_visits = b_edge.visits;
                best_idx = idx;
            }
        }

        let chosen_edge = &root.boss_edges[best_idx];
        let predicted_player_counter = chosen_edge
            .player_edges
            .iter()
            .filter(|p| p.visits > 0)
            .min_by(|a, b| {
                let ma = a.total_utility / f64::from(a.visits);
                let mb = b.total_utility / f64::from(b.visits);
                ma.total_cmp(&mb)
            })
            .map(|p| p.action);

        MctsPlanDecision {
            best_boss_action: chosen_edge.action,
            predicted_player_counter,
            expected_utility: action_stats[best_idx].mean_utility,
            iterations_executed,
            worlds_forked,
            action_stats,
        }
    }
}

#[inline]
fn normalize_utility(u: f64, min_u: f64, max_u: f64) -> f64 {
    if !min_u.is_finite() || !max_u.is_finite() || max_u <= min_u + 1e-9 {
        0.5
    } else {
        ((u - min_u) / (max_u - min_u)).clamp(0.0, 1.0)
    }
}

fn select_boss_edge_ucb1<B, P>(
    edges: &[BossEdge<B, P>],
    parent_visits: f64,
    c: f64,
    min_u: f64,
    max_u: f64,
) -> usize {
    for (idx, edge) in edges.iter().enumerate() {
        if edge.visits == 0 {
            return idx;
        }
    }
    let ln_n = parent_visits.ln().max(0.0);
    let mut best_idx = 0_usize;
    let mut best_ucb = f64::NEG_INFINITY;
    for (idx, edge) in edges.iter().enumerate() {
        let q = normalize_utility(edge.total_utility / f64::from(edge.visits), min_u, max_u);
        let ucb = q + c * (ln_n / f64::from(edge.visits)).sqrt();
        if ucb > best_ucb {
            best_ucb = ucb;
            best_idx = idx;
        }
    }
    best_idx
}

fn select_player_edge_ucb1<P>(
    edges: &[PlayerEdge<P>],
    boss_visits: f64,
    c: f64,
    min_u: f64,
    max_u: f64,
) -> usize {
    for (idx, edge) in edges.iter().enumerate() {
        if edge.visits == 0 {
            return idx;
        }
    }
    let ln_n = boss_visits.ln().max(0.0);
    let mut best_idx = 0_usize;
    let mut best_ucb = f64::NEG_INFINITY;
    for (idx, edge) in edges.iter().enumerate() {
        // Adversarial player maximizes (1 - q_norm) to minimize boss utility.
        let q_boss = normalize_utility(edge.total_utility / f64::from(edge.visits), min_u, max_u);
        let ucb = (1.0 - q_boss) + c * (ln_n / f64::from(edge.visits)).sqrt();
        if ucb > best_ucb {
            best_ucb = ucb;
            best_idx = idx;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_01_mcts_discovers_rightward_sweep_over_vertical_slam_for_high_rightward_momentum() {
        // Player starts slightly right of center with heavy rightward dodge momentum (+6.0 m/s).
        // VerticalSlam whiffs across lateral momentum, whereas RightwardSweep catches every dodge!
        let arena = PrecognitiveCombatArena::new([0.6, 2.4], [6.0, 0.0], 100.0);
        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 256,
            max_depth: 3,
            rollout_depth: 2,
            ..Default::default()
        });

        let decision = director.search(&arena);
        assert_eq!(decision.iterations_executed, 256);
        assert_eq!(
            decision.best_boss_action,
            BossTacticalAction::RightwardSweep,
            "expected RightwardSweep to catch +6.0 m/s rightward dodge momentum; stats={:?}",
            decision.action_stats
        );
    }

    #[test]
    fn test_02_mcts_discovers_leftward_sweep_for_high_leftward_momentum() {
        let arena = PrecognitiveCombatArena::new([-0.6, 2.4], [-6.0, 0.0], 100.0);
        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 256,
            max_depth: 3,
            rollout_depth: 2,
            ..Default::default()
        });

        let decision = director.search(&arena);
        assert_eq!(
            decision.best_boss_action,
            BossTacticalAction::LeftwardSweep,
            "expected LeftwardSweep to catch -6.0 m/s leftward momentum; stats={:?}",
            decision.action_stats
        );
    }

    #[test]
    fn test_03_mcts_discovers_lunging_thrust_against_backpedaling_player() {
        // Player already near edge of slam/sweep range moving rapidly backward (+Z).
        let arena = PrecognitiveCombatArena::new([0.0, 4.3], [0.0, 4.5], 100.0);
        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 256,
            max_depth: 2,
            rollout_depth: 1,
            ..Default::default()
        });

        let decision = director.search(&arena);
        assert_eq!(
            decision.best_boss_action,
            BossTacticalAction::LungingThrust,
            "expected LungingThrust to catch backward dodge momentum; stats={:?}",
            decision.action_stats
        );
    }

    #[test]
    fn test_04_mcts_punishes_low_stamina_player_with_heavy_vertical_slam() {
        // Player directly in front with only 8 stamina: cannot dodge or parry!
        let arena = PrecognitiveCombatArena::new([0.0, 2.2], [0.0, 0.0], 8.0);
        assert_eq!(
            arena.legal_player_responses(),
            vec![PlayerTacticalResponse::GreedyAttack]
        );

        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 200,
            max_depth: 2,
            rollout_depth: 1,
            ..Default::default()
        });
        let decision = director.search(&arena);
        // Either VerticalSlam (34 base * 0.85 trade) or RightwardSweep (26 * 1.35 = 35.1 frame trap)
        // cleanly outscores passive GuardRecover/FrameTrapFeint!
        assert!(
            matches!(
                decision.best_boss_action,
                BossTacticalAction::RightwardSweep
                    | BossTacticalAction::VerticalSlam
                    | BossTacticalAction::LeftwardSweep
            ),
            "expected heavy punish on exhausted player, got {:?}",
            decision.best_boss_action
        );
        assert!(decision.expected_utility > 20.0);
    }

    #[test]
    fn test_05_boss_respects_stamina_and_cooldown_masks() {
        let mut arena = PrecognitiveCombatArena::new([0.6, 2.4], [6.0, 0.0], 100.0);
        arena.boss_stamina = 10.0; // Can only afford FrameTrapFeint (5) and GuardRecover (0)
        let legal = arena.legal_boss_actions();
        assert_eq!(
            legal,
            vec![
                BossTacticalAction::FrameTrapFeint,
                BossTacticalAction::GuardRecover
            ]
        );

        let director = MultiverseMctsDirector::default();
        let decision = director.search(&arena);
        assert!(legal.contains(&decision.best_boss_action));

        // Now restore stamina but put RightwardSweep on cooldown (1 turn).
        arena.boss_stamina = 100.0;
        arena.boss_cooldowns[BossTacticalAction::RightwardSweep as usize] = 1;
        let legal_cd = arena.legal_boss_actions();
        assert!(!legal_cd.contains(&BossTacticalAction::RightwardSweep));
        let decision_cd = director.search(&arena);
        assert_ne!(
            decision_cd.best_boss_action,
            BossTacticalAction::RightwardSweep
        );
        assert!(legal_cd.contains(&decision_cd.best_boss_action));
    }

    #[test]
    fn test_06_mcts_strictly_obeys_iteration_budget_and_determinism() {
        let arena = PrecognitiveCombatArena::new([0.5, 2.5], [4.5, 0.0], 80.0);
        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 137,
            max_depth: 3,
            rollout_depth: 2,
            exploration_c: 1.414,
            rng_seed: 987_654_321,
        });

        let d1 = director.search(&arena);
        let d2 = director.search(&arena);

        assert_eq!(d1.iterations_executed, 137);
        assert_eq!(d1, d2);
        assert!(d1.worlds_forked > 1);
    }

    #[test]
    fn test_07_arena_cooldown_tickdown_and_stamina_clamping() {
        let mut arena = DeterministicDuelWorld::new([0.0, 2.5], [0.0, 0.0], 100.0);
        arena.step_simultaneous_turn(
            BossTacticalAction::VerticalSlam,
            PlayerTacticalResponse::Left,
        );
        // VerticalSlam imposes 2 turns cooldown; after turn 1 cooldown == 2.
        assert_eq!(
            arena.boss_cooldowns[BossTacticalAction::VerticalSlam as usize],
            2
        );
        assert!(
            !arena
                .legal_boss_actions()
                .contains(&BossTacticalAction::VerticalSlam)
        );

        arena.step_simultaneous_turn(
            BossTacticalAction::GuardRecover,
            PlayerTacticalResponse::Back,
        );
        assert_eq!(
            arena.boss_cooldowns[BossTacticalAction::VerticalSlam as usize],
            1
        );

        arena.step_simultaneous_turn(
            BossTacticalAction::GuardRecover,
            PlayerTacticalResponse::Back,
        );
        assert_eq!(
            arena.boss_cooldowns[BossTacticalAction::VerticalSlam as usize],
            0
        );
        assert!(
            arena
                .legal_boss_actions()
                .contains(&BossTacticalAction::VerticalSlam)
        );
    }

    #[test]
    fn test_08_parry_succeeds_when_balanced_but_breaks_under_high_momentum() {
        // Balanced player (vx=0) parries VerticalSlam cleanly and punishes boss.
        let mut balanced = PrecognitiveCombatArena::new([0.0, 2.4], [0.0, 0.0], 100.0);
        balanced.step_simultaneous_turn(
            BossTacticalAction::VerticalSlam,
            PlayerTacticalResponse::Parry,
        );
        assert_eq!(balanced.player_hp, 100.0);
        assert!(balanced.boss_hp < 200.0);

        // High-momentum player (vx=+6.0) cannot stabilize stance to cleanly parry fast RightwardSweep.
        let mut momentum = PrecognitiveCombatArena::new([0.6, 2.4], [6.0, 0.0], 100.0);
        momentum.step_simultaneous_turn(
            BossTacticalAction::RightwardSweep,
            PlayerTacticalResponse::Parry,
        );
        assert!(momentum.player_hp < 100.0);
        assert_eq!(momentum.boss_hp, 200.0);
    }

    #[test]
    fn test_09_forkable_combat_world_blanket_trait_accepts_custom_impl() {
        #[derive(Clone, Debug)]
        struct TinyCounterWorld {
            score: f32,
            stepped: bool,
        }

        impl ForkableSimWorld for TinyCounterWorld {
            type BossAction = u8;
            type PlayerAction = u8;

            fn legal_boss_actions(&self) -> Vec<u8> {
                vec![0, 1, 2]
            }
            fn legal_player_responses(&self) -> Vec<u8> {
                vec![0, 1]
            }
            fn step_simultaneous_turn(&mut self, boss_action: u8, player_response: u8) {
                self.score += match (boss_action, player_response) {
                    (2, 0) => 5.0,
                    (2, 1) => 4.0,
                    (1, _) => 1.0,
                    _ => -3.0,
                };
                self.stepped = true;
            }
            fn evaluate_boss_utility(&self) -> f32 {
                self.score
            }
            fn is_terminal(&self) -> bool {
                self.stepped
            }
        }

        fn run_with_combat_trait<W: ForkableCombatWorld>(world: &W) -> W::BossAction {
            let dir = MultiverseMctsDirector::new(MultiverseMctsConfig {
                iteration_budget: 64,
                ..Default::default()
            });
            dir.search(world).best_boss_action
        }

        let best = run_with_combat_trait(&TinyCounterWorld {
            score: 0.0,
            stepped: false,
        });
        assert_eq!(best, 2);
    }

    #[test]
    fn test_10_arc_paged_sim_adapter_preserves_cow_sharing_inside_mcts() {
        #[derive(Clone, Debug)]
        struct ToyRules;

        impl PagedWorldRules<[f32; 64]> for ToyRules {
            type BossAction = u8;
            type PlayerAction = u8;

            fn legal_boss_actions(&self, _pages: &[Arc<[f32; 64]>], _tick: u64) -> Vec<u8> {
                vec![0, 1]
            }
            fn legal_player_responses(&self, _pages: &[Arc<[f32; 64]>], _tick: u64) -> Vec<u8> {
                vec![0, 1]
            }
            fn step_pages(
                &mut self,
                pages: &mut Vec<Arc<[f32; 64]>>,
                _tick: u64,
                boss_action: u8,
                player_response: u8,
            ) {
                // CoW detaches ONLY page 0 while pages 1..16 remain zero-copy shared.
                let page0 = Arc::make_mut(&mut pages[0]);
                page0[0] += match (boss_action, player_response) {
                    (1, 0) => 10.0,
                    (1, 1) => 8.0,
                    _ => -2.0,
                };
            }
            fn evaluate_boss_utility(&self, pages: &[Arc<[f32; 64]>], _tick: u64) -> f32 {
                pages[0][0]
            }
            fn is_terminal(&self, _pages: &[Arc<[f32; 64]>], tick: u64) -> bool {
                tick >= 2
            }
        }

        let pages: Vec<Arc<[f32; 64]>> = (0..16).map(|_| Arc::new([0.0_f32; 64])).collect();
        let root = ArcPagedSimAdapter::new(pages, ToyRules);
        let mut fork = root.clone_fork();
        fork.step_simultaneous_turn(1, 0);
        // 15 of 16 background pages stayed pointer-identical via Arc::ptr_eq!
        assert_eq!(root.shared_page_count(&fork), 15);

        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 64,
            ..Default::default()
        });
        let decision = director.search(&root);
        assert_eq!(decision.best_boss_action, 1);
    }

    #[test]
    fn test_11_mcts_terminal_world_terminates_cleanly_within_budget() {
        let mut arena = PrecognitiveCombatArena::new([0.0, 2.0], [0.0, 0.0], 100.0);
        arena.player_hp = 0.0;
        assert!(arena.is_terminal());

        let director = MultiverseMctsDirector::new(MultiverseMctsConfig {
            iteration_budget: 32,
            ..Default::default()
        });
        let decision = director.search(&arena);
        assert!(decision.iterations_executed <= 32);
        assert!(decision.expected_utility > 0.0);
    }
}
