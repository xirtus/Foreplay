//! FF7R + Sekiro + Soulsborne + DMC5 + Monster Hunter Duel Combat (`DuelState`,
//! `CombatStance`, `AtbGauge`, `PostureState`, `BossPart`, `PoiseAndHyperarmor`,
//! `SwingTurnRateCurve`, `DodgeSprintInput`, `EnemyStep`, `AirHangState`, `SharpnessAndHitlag`)
//! and Server-Authoritative Anti-Cheat [`ResourcePool`].
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, TAU};

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{AbilitySystemComponent, EffectDuration, GameplayEffect, GameplayTagContainer};

/// Errors returned by duel combat operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DuelError {
    #[error("insufficient ATB bars: required {required_bars}, available {available_bars}")]
    InsufficientAtb {
        required_bars: u32,
        available_bars: u32,
    },
    #[error("boss part `{0}` was not found")]
    UnknownBossPart(String),
    #[error("target posture is not broken; riposte window is closed")]
    NotPostureBroken,
    #[error("invalid damage value: {0}")]
    InvalidDamage(f64),
}

/// Errors returned by server-authoritative [`ResourcePool`] mutations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum ResourcePoolError {
    #[error("invalid resource cost `{0}`: cost must be finite and non-negative")]
    InvalidCost(f64),
    #[error("insufficient resource: requested {requested}, available {available}")]
    InsufficientResource { requested: f64, available: f64 },
}

/// FF7R-inspired tactical combat stance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CombatStance {
    /// Balanced mobility, defense, and standard ATB generation.
    #[default]
    Operator,
    /// Heavy offensive stance with higher damage, faster melee ATB fill, and stronger deflect counters.
    Punisher,
}

impl CombatStance {
    /// Returns the melee damage multiplier for this stance.
    pub fn damage_multiplier(self) -> f64 {
        match self {
            Self::Operator => 1.0,
            Self::Punisher => 1.35,
        }
    }

    /// Returns the ATB fill multiplier for offensive hits in this stance.
    pub fn atb_attack_multiplier(self) -> f64 {
        match self {
            Self::Operator => 1.0,
            Self::Punisher => 1.35,
        }
    }

    /// Returns the counter-posture multiplier applied on a perfect deflect.
    pub fn deflect_counter_multiplier(self) -> f64 {
        match self {
            Self::Operator => 1.0,
            Self::Punisher => 1.25,
        }
    }
}

/// FF7R-style Active Time Battle (ATB) segmented tactical resource gauge.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AtbGauge {
    pub current: f64,
    pub max_bars: u32,
    pub points_per_bar: f64,
    pub passive_gain_per_tick: f64,
}

impl Default for AtbGauge {
    fn default() -> Self {
        Self {
            current: 0.0,
            max_bars: 2,
            points_per_bar: 100.0,
            passive_gain_per_tick: 0.5,
        }
    }
}

impl AtbGauge {
    /// Creates a new ATB gauge with the given segment count, per-bar capacity, and passive tick gain.
    pub fn new(max_bars: u32, points_per_bar: f64, passive_gain_per_tick: f64) -> Self {
        Self {
            current: 0.0,
            max_bars: max_bars.max(1),
            points_per_bar: if points_per_bar.is_finite() && points_per_bar > 0.0 {
                points_per_bar
            } else {
                100.0
            },
            passive_gain_per_tick: if passive_gain_per_tick.is_finite()
                && passive_gain_per_tick >= 0.0
            {
                passive_gain_per_tick
            } else {
                0.0
            },
        }
    }

    /// Maximum total ATB points across all bars.
    pub fn max_points(&self) -> f64 {
        f64::from(self.max_bars) * self.points_per_bar
    }

    /// Number of complete ATB bars currently available to spend.
    pub fn available_bars(&self) -> u32 {
        if self.points_per_bar <= 0.0 || !self.current.is_finite() {
            return 0;
        }
        ((self.current / self.points_per_bar).floor().max(0.0) as u32).min(self.max_bars)
    }

    /// Adds ATB points (ignoring non-finite or negative values) and clamps to [`Self::max_points`].
    pub fn fill(&mut self, amount: f64) -> f64 {
        if !amount.is_finite() || amount <= 0.0 {
            return 0.0;
        }
        let before = self.current;
        self.current = (self.current + amount).clamp(0.0, self.max_points());
        self.current - before
    }

    /// Fills ATB on landing an attack, scaled by the active [`CombatStance`].
    pub fn on_attack_hit(&mut self, base_gain: f64, stance: CombatStance) -> f64 {
        self.fill(base_gain * stance.atb_attack_multiplier())
    }

    /// Fills ATB on blocking or perfectly deflecting an incoming attack.
    pub fn on_block(&mut self, base_gain: f64, perfect_deflect: bool) -> f64 {
        let mult = if perfect_deflect { 2.0 } else { 1.0 };
        self.fill(base_gain * mult)
    }

    /// Advances passive ATB generation by one deterministic simulation tick.
    pub fn step_tick(&mut self) {
        self.fill(self.passive_gain_per_tick);
    }

    /// Returns `true` if at least `bars` full ATB bars are available.
    pub fn can_spend(&self, bars: u32) -> bool {
        self.available_bars() >= bars
    }

    /// Spends `bars` complete ATB bars on a tactical ability.
    pub fn spend_bars(&mut self, bars: u32) -> Result<(), DuelError> {
        let available = self.available_bars();
        if available < bars {
            return Err(DuelError::InsufficientAtb {
                required_bars: bars,
                available_bars: available,
            });
        }
        let cost = f64::from(bars) * self.points_per_bar;
        self.current = (self.current - cost).clamp(0.0, self.max_points());
        Ok(())
    }
}

/// Sekiro-style posture gauge, deflect window, and riposte vulnerability state.
///
/// Posture fills from `0.0` toward `max` as the combatant absorbs hits or blocks.
/// Reaching `max` breaks posture and opens a riposte window (`riposte_remaining_ticks`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PostureState {
    pub current: f64,
    pub max: f64,
    pub recovery_per_tick: f64,
    pub recovery_delay_ticks: u32,
    pub ticks_since_damage: u32,
    /// Number of ticks after guard activation that count as a perfect deflect.
    pub deflect_window_ticks: u32,
    /// Elapsed ticks since guard was raised (`None` when not guarding).
    pub guard_elapsed_ticks: Option<u32>,
    /// Duration of the riposte vulnerability window opened on posture break.
    pub riposte_window_ticks: u32,
    /// Remaining ticks in the active riposte window (`> 0` means posture-broken).
    pub riposte_remaining_ticks: u32,
}

impl Default for PostureState {
    fn default() -> Self {
        Self {
            current: 0.0,
            max: 100.0,
            recovery_per_tick: 0.5,
            recovery_delay_ticks: 30,
            ticks_since_damage: 30,
            deflect_window_ticks: 8,
            guard_elapsed_ticks: None,
            riposte_window_ticks: 60,
            riposte_remaining_ticks: 0,
        }
    }
}

impl PostureState {
    /// Creates a new posture state with custom capacity, deflect window, and riposte window.
    pub fn new(max: f64, deflect_window_ticks: u32, riposte_window_ticks: u32) -> Self {
        Self {
            max: if max.is_finite() && max > 0.0 {
                max
            } else {
                100.0
            },
            deflect_window_ticks,
            riposte_window_ticks,
            ..Self::default()
        }
    }

    /// Raises guard on the current tick, opening the perfect-deflect window.
    pub fn start_guard(&mut self) {
        self.guard_elapsed_ticks = Some(0);
    }

    /// Drops guard.
    pub fn release_guard(&mut self) {
        self.guard_elapsed_ticks = None;
    }

    /// Returns `true` if guard is currently raised.
    pub fn is_guarding(&self) -> bool {
        self.guard_elapsed_ticks.is_some()
    }

    /// Returns `true` if guard was raised within `deflect_window_ticks`.
    pub fn is_in_deflect_window(&self) -> bool {
        self.guard_elapsed_ticks
            .is_some_and(|elapsed| elapsed < self.deflect_window_ticks)
    }

    /// Returns `true` if posture is currently broken and open for a riposte.
    pub fn is_posture_broken(&self) -> bool {
        self.riposte_remaining_ticks > 0
    }

    /// Applies posture damage. Returns `true` if this damage broke posture and opened a riposte window.
    pub fn apply_posture_damage(&mut self, amount: f64) -> bool {
        if !amount.is_finite() || amount <= 0.0 {
            return false;
        }
        self.ticks_since_damage = 0;
        self.current = (self.current + amount).clamp(0.0, self.max);
        if self.current >= self.max {
            self.riposte_remaining_ticks = self.riposte_window_ticks;
            self.guard_elapsed_ticks = None;
            return true;
        }
        false
    }

    /// Consumes an active riposte window (e.g., when a deathblow/riposte lands), resetting posture.
    pub fn consume_riposte(&mut self) -> bool {
        if self.riposte_remaining_ticks == 0 {
            return false;
        }
        self.riposte_remaining_ticks = 0;
        self.current = 0.0;
        true
    }

    /// Advances guard timing, riposte window countdown, and posture recovery by one simulation tick.
    pub fn step_tick(&mut self) {
        if let Some(elapsed) = &mut self.guard_elapsed_ticks {
            *elapsed = elapsed.saturating_add(1);
        }

        if self.riposte_remaining_ticks > 0 {
            self.riposte_remaining_ticks -= 1;
            if self.riposte_remaining_ticks == 0 {
                // Recover from stagger once the riposte window expires without being punished.
                self.current = (self.max * 0.5).min(self.current);
            }
            return;
        }

        self.ticks_since_damage = self.ticks_since_damage.saturating_add(1);
        if self.ticks_since_damage >= self.recovery_delay_ticks && self.current > 0.0 {
            self.current = (self.current - self.recovery_per_tick).max(0.0);
        }
    }
}

/// Breakable anatomical/armor part on a multi-part giant boss.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BossPart {
    pub id: String,
    pub hp: f64,
    pub max_hp: f64,
    /// Additive stagger damage multiplier bonus unlocked permanently once this part breaks.
    pub stagger_bonus: f64,
    pub broken: bool,
}

impl BossPart {
    /// Creates an intact boss part with the given HP pool and stagger multiplier bonus.
    pub fn new(id: impl Into<String>, max_hp: f64, stagger_bonus: f64) -> Self {
        let clamped_max = if max_hp.is_finite() && max_hp > 0.0 {
            max_hp
        } else {
            1.0
        };
        let bonus = if stagger_bonus.is_finite() && stagger_bonus >= 0.0 {
            stagger_bonus
        } else {
            0.0
        };
        Self {
            id: id.into(),
            hp: clamped_max,
            max_hp: clamped_max,
            stagger_bonus: bonus,
            broken: false,
        }
    }

    /// Applies damage to this part. Returns `true` if this hit transitioned `broken` from `false` to `true`.
    pub fn apply_damage(&mut self, amount: f64) -> bool {
        if !amount.is_finite() || amount <= 0.0 {
            return false;
        }
        self.hp = (self.hp - amount).max(0.0);
        if !self.broken && self.hp <= 0.0 {
            self.broken = true;
            return true;
        }
        false
    }
}

/// Descriptor for an incoming attack resolved against a defender's [`DuelState`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct IncomingAttack {
    pub hp_damage: f64,
    pub posture_damage: f64,
    /// Posture damage reflected back to the attacker on a perfect deflect.
    pub deflect_counter_posture: f64,
    /// Fraction of `posture_damage` taken on a late (non-deflect) block, in `[0.0, 1.0]`.
    pub block_posture_ratio: f64,
    /// Fraction of `hp_damage` taken as chip damage on a late block, in `[0.0, 1.0]`.
    pub block_chip_ratio: f64,
    /// Base ATB gained by the defender on block (doubled on perfect deflect).
    pub block_atb_gain: f64,
}

impl Default for IncomingAttack {
    fn default() -> Self {
        Self {
            hp_damage: 25.0,
            posture_damage: 30.0,
            deflect_counter_posture: 35.0,
            block_posture_ratio: 0.5,
            block_chip_ratio: 0.0,
            block_atb_gain: 10.0,
        }
    }
}

/// Resolution outcome of defending against an [`IncomingAttack`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DefendOutcome {
    /// Guard was raised within `deflect_window_ticks`: zero HP damage, posture damage reflected to attacker.
    PerfectDeflect {
        attacker_posture_damage: f64,
        atb_gained: f64,
    },
    /// Guard was raised outside the deflect window: partial posture damage and optional chip damage.
    LateBlock {
        hp_damage_taken: f64,
        posture_damage_taken: f64,
        posture_broken: bool,
        atb_gained: f64,
    },
    /// Unblocked hit: full HP and posture damage.
    DirectHit {
        hp_damage_taken: f64,
        posture_damage_taken: f64,
        posture_broken: bool,
    },
}

/// Resolution outcome of striking a [`BossPart`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartHitOutcome {
    pub part_id: String,
    pub damage_applied: f64,
    pub part_just_broken: bool,
    pub stagger_multiplier: f64,
}

/// Per-entity FF7R + Sekiro + Soulsborne + DMC5 + Monster Hunter duel combat state component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuelState {
    pub tick: u64,
    pub hp: f64,
    pub max_hp: f64,
    pub stance: CombatStance,
    pub atb: AtbGauge,
    pub posture: PostureState,
    #[serde(default)]
    pub poise: PoiseAndHyperarmor,
    #[serde(default)]
    pub sharpness: SharpnessAndHitlag,
    #[serde(default)]
    pub enemy_step: EnemyStep,
    #[serde(default)]
    pub air_hang: AirHangState,
    pub base_stagger_multiplier: f64,
    pub boss_parts: Vec<BossPart>,
}

impl Default for DuelState {
    fn default() -> Self {
        Self::new(100.0, AtbGauge::default(), PostureState::default())
    }
}

impl DuelState {
    /// Creates a new duel combat state with the given HP pool, ATB gauge, and posture state.
    pub fn new(max_hp: f64, atb: AtbGauge, posture: PostureState) -> Self {
        let clamped_hp = if max_hp.is_finite() && max_hp > 0.0 {
            max_hp
        } else {
            100.0
        };
        Self {
            tick: 0,
            hp: clamped_hp,
            max_hp: clamped_hp,
            stance: CombatStance::Operator,
            atb,
            posture,
            poise: PoiseAndHyperarmor::default(),
            sharpness: SharpnessAndHitlag::default(),
            enemy_step: EnemyStep::default(),
            air_hang: AirHangState::default(),
            base_stagger_multiplier: 1.0,
            boss_parts: Vec::new(),
        }
    }

    /// Switches to the specified [`CombatStance`].
    pub fn switch_stance(&mut self, stance: CombatStance) {
        self.stance = stance;
    }

    /// Toggles between [`CombatStance::Operator`] and [`CombatStance::Punisher`].
    pub fn toggle_stance(&mut self) {
        self.stance = match self.stance {
            CombatStance::Operator => CombatStance::Punisher,
            CombatStance::Punisher => CombatStance::Operator,
        };
    }

    /// Registers a breakable [`BossPart`] on this combatant.
    pub fn add_boss_part(&mut self, part: BossPart) {
        self.boss_parts.push(part);
    }

    /// Computes the current stagger damage multiplier (`base_stagger_multiplier` plus all broken [`BossPart::stagger_bonus`]es).
    pub fn stagger_multiplier(&self) -> f64 {
        let broken_bonus: f64 = self
            .boss_parts
            .iter()
            .filter(|part| part.broken)
            .map(|part| part.stagger_bonus)
            .sum();
        self.base_stagger_multiplier + broken_bonus
    }

    /// Records an offensive hit landed by this combatant, filling ATB according to the active stance.
    pub fn register_attack_hit(&mut self, base_atb_gain: f64) -> f64 {
        self.atb.on_attack_hit(base_atb_gain, self.stance)
    }

    /// Spends ATB bars to activate a tactical ability.
    pub fn spend_atb_ability(&mut self, bars: u32) -> Result<(), DuelError> {
        self.atb.spend_bars(bars)
    }

    /// Resolves an incoming attack against this combatant's guard/deflect state.
    ///
    /// - Perfect deflect (`guard_elapsed_ticks < deflect_window_ticks`): zero HP damage, zero posture
    ///   damage to defender, deals counter posture damage to `attacker_posture`, and grants bonus ATB.
    /// - Late block (`is_guarding()` outside deflect window): partial posture damage and optional chip
    ///   HP damage, plus standard block ATB.
    /// - Unblocked: full HP damage (scaled by [`Self::stagger_multiplier`]) and full posture damage.
    pub fn resolve_incoming_attack(
        &mut self,
        attack: &IncomingAttack,
        attacker_posture: Option<&mut PostureState>,
    ) -> DefendOutcome {
        if self.posture.is_in_deflect_window() {
            let counter_posture =
                attack.deflect_counter_posture.max(0.0) * self.stance.deflect_counter_multiplier();
            if let Some(attacker) = attacker_posture {
                attacker.apply_posture_damage(counter_posture);
            }
            let atb_gained = self.atb.on_block(attack.block_atb_gain, true);
            return DefendOutcome::PerfectDeflect {
                attacker_posture_damage: counter_posture,
                atb_gained,
            };
        }

        if self.posture.is_guarding() {
            let posture_ratio = attack.block_posture_ratio.clamp(0.0, 1.0);
            let chip_ratio = attack.block_chip_ratio.clamp(0.0, 1.0);
            let posture_damage_taken = attack.posture_damage.max(0.0) * posture_ratio;
            let hp_damage_taken = attack.hp_damage.max(0.0) * chip_ratio;
            self.hp = (self.hp - hp_damage_taken).max(0.0);
            let posture_broken = self.posture.apply_posture_damage(posture_damage_taken);
            let atb_gained = self.atb.on_block(attack.block_atb_gain, false);
            return DefendOutcome::LateBlock {
                hp_damage_taken,
                posture_damage_taken,
                posture_broken,
                atb_gained,
            };
        }

        let hp_damage_taken = attack.hp_damage.max(0.0) * self.stagger_multiplier();
        let posture_damage_taken = attack.posture_damage.max(0.0);
        self.hp = (self.hp - hp_damage_taken).max(0.0);
        let posture_broken = self.posture.apply_posture_damage(posture_damage_taken);
        DefendOutcome::DirectHit {
            hp_damage_taken,
            posture_damage_taken,
            posture_broken,
        }
    }

    /// Executes a riposte / deathblow against this combatant if its posture is currently broken.
    pub fn receive_riposte(&mut self, base_riposte_damage: f64) -> Result<f64, DuelError> {
        if !base_riposte_damage.is_finite() || base_riposte_damage < 0.0 {
            return Err(DuelError::InvalidDamage(base_riposte_damage));
        }
        if !self.posture.consume_riposte() {
            return Err(DuelError::NotPostureBroken);
        }
        let damage = base_riposte_damage * self.stagger_multiplier();
        self.hp = (self.hp - damage).max(0.0);
        Ok(damage)
    }

    /// Applies damage to a named [`BossPart`], scaling by the current stagger multiplier and
    /// updating the boss's main HP pool. Breaking a part increases [`Self::stagger_multiplier`].
    pub fn damage_boss_part(
        &mut self,
        part_id: &str,
        raw_damage: f64,
    ) -> Result<PartHitOutcome, DuelError> {
        if !raw_damage.is_finite() || raw_damage < 0.0 {
            return Err(DuelError::InvalidDamage(raw_damage));
        }
        let mult = self.stagger_multiplier();
        let scaled_damage = raw_damage * mult;

        let part = self
            .boss_parts
            .iter_mut()
            .find(|p| p.id == part_id)
            .ok_or_else(|| DuelError::UnknownBossPart(part_id.to_string()))?;

        let part_just_broken = part.apply_damage(scaled_damage);
        self.hp = (self.hp - scaled_damage).max(0.0);
        let new_mult = self.stagger_multiplier();

        Ok(PartHitOutcome {
            part_id: part_id.to_string(),
            damage_applied: scaled_damage,
            part_just_broken,
            stagger_multiplier: new_mult,
        })
    }

    /// Advances the duel state by one deterministic simulation tick.
    pub fn step_tick(&mut self) {
        self.tick = self.tick.saturating_add(1);
        self.atb.step_tick();
        self.posture.step_tick();
        self.poise.step_tick();
        self.air_hang.step_tick();
    }
}

// ============================================================================
// All-Time Action Combat Perfection Primitives
// ============================================================================

/// FromSoftware stagger severity selected when passive poise or hyperarmor collapses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PoiseStagger {
    /// Attack absorbed by passive poise or active hyperarmor; swing continues uninterrupted.
    None,
    /// Brief hitstun flinch (poise depleted with excess below `poise_break_excess_threshold`).
    Flinch,
    /// Full poise break / heavy stagger (excess poise damage reached `poise_break_excess_threshold`).
    PoiseBreak,
}

/// Resolution result returned by [`PoiseAndHyperarmor::receive_poise_damage`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoiseHitOutcome {
    pub stagger: PoiseStagger,
    pub hyperarmor_active: bool,
    pub raw_poise_damage: f64,
    pub effective_poise_damage: f64,
    pub remaining_poise: f64,
    pub excess_poise_damage: f64,
    pub stagger_ticks: u32,
}

/// FromSoftware (`Elden Ring` / `Dark Souls 3`) passive poise pool + active swing hyperarmor.
///
/// Passive poise drains from `passive_max` toward `0.0` as hits are absorbed, regenerating only
/// after `regen_delay_ticks` without taking poise damage. Heavy swings with an active
/// `hyperarmor_window` scale effective poise by `hyperarmor_poise_multiplier` and mitigate
/// incoming poise damage by `hyperarmor_damage_reduction`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoiseAndHyperarmor {
    pub passive_max: f64,
    pub current: f64,
    /// Active swing `[start_tick, end_tick)` hyperarmor window (`None` outside heavy swings).
    pub hyperarmor_window: Option<(u32, u32)>,
    /// Multiplier applied to passive poise during `hyperarmor_window` (`>= 1.0`).
    pub hyperarmor_poise_multiplier: f64,
    /// Fractional poise damage reduction during `hyperarmor_window` in `[0.0, 1.0]`.
    pub hyperarmor_damage_reduction: f64,
    /// Additive weapon hyperarmor poise granted during `hyperarmor_window`.
    pub weapon_hyperarmor_bonus: f64,
    /// Delay in ticks after taking poise damage before passive poise begins regenerating.
    pub regen_delay_ticks: u32,
    /// Passive poise regenerated per tick once `ticks_since_damage >= regen_delay_ticks`.
    pub regen_per_tick: f64,
    /// Ticks elapsed since last poise damage.
    pub ticks_since_damage: u32,
    /// Excess poise damage required to escalate `Flinch` -> `PoiseBreak`.
    pub poise_break_excess_threshold: f64,
    /// Stagger lock duration in ticks for `PoiseStagger::Flinch`.
    pub flinch_ticks: u32,
    /// Stagger lock duration in ticks for `PoiseStagger::PoiseBreak`.
    pub poise_break_ticks: u32,
    /// Remaining stagger lock ticks (`> 0` means currently staggered).
    pub stagger_remaining_ticks: u32,
}

impl Default for PoiseAndHyperarmor {
    fn default() -> Self {
        Self {
            passive_max: 50.0,
            current: 50.0,
            hyperarmor_window: None,
            hyperarmor_poise_multiplier: 2.0,
            hyperarmor_damage_reduction: 0.4,
            weapon_hyperarmor_bonus: 0.0,
            regen_delay_ticks: 120,
            regen_per_tick: 1.5,
            ticks_since_damage: 120,
            poise_break_excess_threshold: 25.0,
            flinch_ticks: 14,
            poise_break_ticks: 36,
            stagger_remaining_ticks: 0,
        }
    }
}

impl PoiseAndHyperarmor {
    /// Creates a new passive poise pool with delayed regeneration.
    pub fn new(passive_max: f64, regen_delay_ticks: u32, regen_per_tick: f64) -> Self {
        let max_poise = if passive_max.is_finite() && passive_max >= 0.0 {
            passive_max
        } else {
            50.0
        };
        let regen = if regen_per_tick.is_finite() && regen_per_tick >= 0.0 {
            regen_per_tick
        } else {
            0.0
        };
        Self {
            passive_max: max_poise,
            current: max_poise,
            regen_delay_ticks,
            regen_per_tick: regen,
            ticks_since_damage: regen_delay_ticks,
            ..Self::default()
        }
    }

    /// Configures active-swing hyperarmor parameters in builder style.
    pub fn with_hyperarmor(
        mut self,
        window: Option<(u32, u32)>,
        poise_multiplier: f64,
        damage_reduction: f64,
        weapon_bonus: f64,
    ) -> Self {
        self.hyperarmor_window = window.filter(|(s, e)| s < e);
        self.hyperarmor_poise_multiplier = if poise_multiplier.is_finite() {
            poise_multiplier.max(1.0)
        } else {
            1.0
        };
        self.hyperarmor_damage_reduction = if damage_reduction.is_finite() {
            damage_reduction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.weapon_hyperarmor_bonus = if weapon_bonus.is_finite() {
            weapon_bonus.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// Opens an active swing hyperarmor window `[start_tick, end_tick)`.
    pub fn start_hyperarmor_swing(&mut self, start_tick: u32, end_tick: u32) {
        self.hyperarmor_window = if start_tick < end_tick {
            Some((start_tick, end_tick))
        } else {
            None
        };
    }

    /// Clears the active swing hyperarmor window.
    pub fn clear_hyperarmor_swing(&mut self) {
        self.hyperarmor_window = None;
    }

    /// Returns `true` if `swing_elapsed_tick` falls inside `hyperarmor_window`.
    pub fn is_in_hyperarmor(&self, swing_elapsed_tick: u32) -> bool {
        self.hyperarmor_window
            .is_some_and(|(start, end)| swing_elapsed_tick >= start && swing_elapsed_tick < end)
    }

    /// Returns `true` if currently locked in flinch or poise-break stagger.
    pub fn is_staggered(&self) -> bool {
        self.stagger_remaining_ticks > 0
    }

    /// Computes effective poise capacity at `swing_elapsed_tick`, factoring in active hyperarmor.
    pub fn effective_poise(&self, swing_elapsed_tick: u32) -> f64 {
        let base = if self.current.is_finite() {
            self.current.max(0.0)
        } else {
            0.0
        };
        if self.is_in_hyperarmor(swing_elapsed_tick) {
            let mult = if self.hyperarmor_poise_multiplier.is_finite() {
                self.hyperarmor_poise_multiplier.max(1.0)
            } else {
                1.0
            };
            let bonus = if self.weapon_hyperarmor_bonus.is_finite() {
                self.weapon_hyperarmor_bonus.max(0.0)
            } else {
                0.0
            };
            base * mult + bonus
        } else {
            base
        }
    }

    /// Evaluates incoming poise damage against passive poise and active swing hyperarmor.
    pub fn receive_poise_damage(
        &mut self,
        raw_poise_damage: f64,
        swing_elapsed_tick: u32,
    ) -> PoiseHitOutcome {
        let hyperarmor_active = self.is_in_hyperarmor(swing_elapsed_tick);
        if !raw_poise_damage.is_finite() || raw_poise_damage <= 0.0 {
            return PoiseHitOutcome {
                stagger: PoiseStagger::None,
                hyperarmor_active,
                raw_poise_damage: 0.0,
                effective_poise_damage: 0.0,
                remaining_poise: self.current,
                excess_poise_damage: 0.0,
                stagger_ticks: 0,
            };
        }

        let reduction = if hyperarmor_active && self.hyperarmor_damage_reduction.is_finite() {
            self.hyperarmor_damage_reduction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let effective_poise_damage = raw_poise_damage * (1.0 - reduction);
        let effective_pool = self.effective_poise(swing_elapsed_tick);
        self.ticks_since_damage = 0;

        if effective_poise_damage <= 0.0 || effective_pool > effective_poise_damage {
            if hyperarmor_active {
                let mult = if self.hyperarmor_poise_multiplier.is_finite() {
                    self.hyperarmor_poise_multiplier.max(1.0)
                } else {
                    1.0
                };
                let bonus = if self.weapon_hyperarmor_bonus.is_finite() {
                    self.weapon_hyperarmor_bonus.max(0.0)
                } else {
                    0.0
                };
                let past_bonus = (effective_poise_damage - bonus).max(0.0);
                self.current = (self.current - past_bonus / mult).clamp(0.0, self.passive_max);
            } else {
                self.current = (self.current - effective_poise_damage).clamp(0.0, self.passive_max);
            }
            return PoiseHitOutcome {
                stagger: PoiseStagger::None,
                hyperarmor_active,
                raw_poise_damage,
                effective_poise_damage,
                remaining_poise: self.current,
                excess_poise_damage: 0.0,
                stagger_ticks: 0,
            };
        }

        let excess = (effective_poise_damage - effective_pool).max(0.0);
        self.current = 0.0;
        let threshold = if self.poise_break_excess_threshold.is_finite()
            && self.poise_break_excess_threshold >= 0.0
        {
            self.poise_break_excess_threshold
        } else {
            25.0
        };
        let (stagger, stagger_ticks) = if excess >= threshold {
            (PoiseStagger::PoiseBreak, self.poise_break_ticks)
        } else {
            (PoiseStagger::Flinch, self.flinch_ticks)
        };
        self.stagger_remaining_ticks = self.stagger_remaining_ticks.max(stagger_ticks);

        PoiseHitOutcome {
            stagger,
            hyperarmor_active,
            raw_poise_damage,
            effective_poise_damage,
            remaining_poise: 0.0,
            excess_poise_damage: excess,
            stagger_ticks,
        }
    }

    /// Advances stagger lock countdown and delayed passive poise regeneration by one tick.
    pub fn step_tick(&mut self) {
        if self.stagger_remaining_ticks > 0 {
            self.stagger_remaining_ticks -= 1;
        }
        self.ticks_since_damage = self.ticks_since_damage.saturating_add(1);
        if self.ticks_since_damage >= self.regen_delay_ticks && self.current < self.passive_max {
            let rate = if self.regen_per_tick.is_finite() && self.regen_per_tick > 0.0 {
                self.regen_per_tick
            } else {
                0.0
            };
            self.current = (self.current + rate).min(self.passive_max);
        }
    }
}

/// Phase within a melee swing animation determining angular tracking freedom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwingPhase {
    /// Startup windup: fast tracking (`540 deg/s` default) to pivot onto a moving target.
    WindupPivot,
    /// Active hitbox frames: tight directional lock (`45 deg/s` default) requiring swing commitment.
    ActiveCommit,
    /// Follow-through recovery: moderate re-alignment (`180 deg/s` default).
    RecoveryBlend,
}

/// Phase-dependent yaw turn-rate curve (`deg/s`) enforcing deliberate swing commitment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwingTurnRateCurve {
    pub windup_pivot_deg_s: f64,
    pub active_commit_deg_s: f64,
    pub recovery_blend_deg_s: f64,
}

impl Default for SwingTurnRateCurve {
    fn default() -> Self {
        Self {
            windup_pivot_deg_s: 540.0,
            active_commit_deg_s: 45.0,
            recovery_blend_deg_s: 180.0,
        }
    }
}

impl SwingTurnRateCurve {
    /// Creates a custom phase-dependent turn-rate curve (`deg/s`).
    pub fn new(
        windup_pivot_deg_s: f64,
        active_commit_deg_s: f64,
        recovery_blend_deg_s: f64,
    ) -> Self {
        let sanitize = |v: f64, fallback: f64| {
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                fallback
            }
        };
        Self {
            windup_pivot_deg_s: sanitize(windup_pivot_deg_s, 540.0),
            active_commit_deg_s: sanitize(active_commit_deg_s, 45.0),
            recovery_blend_deg_s: sanitize(recovery_blend_deg_s, 180.0),
        }
    }

    /// Maps an ability's `elapsed_ticks` against startup and active durations into a [`SwingPhase`].
    pub fn phase_for_tick(elapsed_ticks: u32, startup_ticks: u32, active_ticks: u32) -> SwingPhase {
        if elapsed_ticks < startup_ticks {
            SwingPhase::WindupPivot
        } else if elapsed_ticks < startup_ticks.saturating_add(active_ticks) {
            SwingPhase::ActiveCommit
        } else {
            SwingPhase::RecoveryBlend
        }
    }

    /// Returns the maximum yaw turn rate in degrees per second for `phase`.
    pub fn max_turn_rate_deg_s(&self, phase: SwingPhase) -> f64 {
        let raw = match phase {
            SwingPhase::WindupPivot => self.windup_pivot_deg_s,
            SwingPhase::ActiveCommit => self.active_commit_deg_s,
            SwingPhase::RecoveryBlend => self.recovery_blend_deg_s,
        };
        if raw.is_finite() && raw >= 0.0 {
            raw
        } else {
            0.0
        }
    }

    /// Returns the maximum yaw turn rate in radians per second for `phase`.
    pub fn max_turn_rate_rad_s(&self, phase: SwingPhase) -> f64 {
        self.max_turn_rate_deg_s(phase).to_radians()
    }

    /// Evaluates the maximum yaw turn rate (`deg/s`) directly from swing frame timings.
    pub fn max_turn_rate_at_tick(
        &self,
        elapsed_ticks: u32,
        startup_ticks: u32,
        active_ticks: u32,
    ) -> f64 {
        self.max_turn_rate_deg_s(Self::phase_for_tick(
            elapsed_ticks,
            startup_ticks,
            active_ticks,
        ))
    }

    /// Rotates `current_yaw_deg` toward `target_yaw_deg` along the shortest arc, capped by
    /// the phase turn rate over `dt_secs`, wrapping cleanly into `[0.0, 360.0)`.
    pub fn step_yaw_deg(
        &self,
        current_yaw_deg: f64,
        target_yaw_deg: f64,
        phase: SwingPhase,
        dt_secs: f64,
    ) -> f64 {
        if !current_yaw_deg.is_finite() {
            return 0.0;
        }
        if !target_yaw_deg.is_finite() || !dt_secs.is_finite() || dt_secs <= 0.0 {
            return current_yaw_deg.rem_euclid(360.0);
        }
        let delta = (target_yaw_deg - current_yaw_deg + 180.0).rem_euclid(360.0) - 180.0;
        let max_step = self.max_turn_rate_deg_s(phase) * dt_secs;
        let applied = delta.clamp(-max_step, max_step);
        (current_yaw_deg + applied).rem_euclid(360.0)
    }
}

/// Dodge kinematics mode determined by Z-target / lock-on state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DodgeStyle {
    /// Unlocked 360-degree free-aim roll along the exact normalized stick vector.
    #[default]
    OmniRoll,
    /// Z-targeted 8-way cardinal/diagonal quickstep quantized to 45-degree increments.
    Locked8WayQuickstep,
}

/// Per-tick raw input sample fed into [`DodgeSprintInput::step_tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DodgeInputSample {
    /// Hold state of the shared dodge/sprint button (fires dodge on release within `tap_threshold_ticks`).
    pub shared_dodge_sprint_held: bool,
    /// Press state of an optional dedicated instant-dodge button (fires immediately on press).
    pub dedicated_dodge_held: bool,
    /// Whether Z-target lock-on is active.
    pub locked_on: bool,
    /// Camera-relative or character-local 2D movement vector `[right, forward]`.
    pub move_input: [f64; 2],
}

/// Resolved dodge trigger emitted by [`DodgeSprintInput`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DodgeCommand {
    pub style: DodgeStyle,
    /// Unit 2D direction vector `[right, forward]` (`[0.0, 1.0]` = forward).
    pub direction: [f64; 2],
    /// 8-way sector `0..8` clockwise from forward for [`DodgeStyle::Locked8WayQuickstep`], else `None`.
    pub quantized_octant: Option<u8>,
}

/// Per-tick disambiguation state returned by [`DodgeSprintInput::step_tick`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DodgeSprintOutcome {
    pub dodge_triggered: Option<DodgeCommand>,
    pub sprinting: bool,
    pub holding_tap_candidate: bool,
}

/// Clean Soulsborne dodge-on-release vs. hold-to-sprint input disambiguator with optional
/// dedicated instant-dodge support and `OmniRoll` / `Locked8WayQuickstep` vector resolution.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DodgeSprintInput {
    /// Maximum hold duration in ticks that still emits a tap-on-release dodge (`11` = ~183 ms at 60 Hz).
    pub tap_threshold_ticks: u32,
    /// Stick magnitude deadzone below which `neutral_direction` is used.
    pub stick_deadzone: f64,
    /// Fallback unit direction when dodging with neutral stick input (default `[0.0, -1.0]` backstep).
    pub neutral_direction: [f64; 2],
    pub shared_hold_ticks: u32,
    pub was_shared_held: bool,
    pub was_dedicated_held: bool,
    pub sprinting: bool,
    pub tap_suppressed: bool,
}

impl Default for DodgeSprintInput {
    fn default() -> Self {
        Self::new(11)
    }
}

impl DodgeSprintInput {
    /// Creates a dodge/sprint input disambiguator with the given `tap_threshold_ticks`.
    pub fn new(tap_threshold_ticks: u32) -> Self {
        Self {
            tap_threshold_ticks,
            stick_deadzone: 0.05,
            neutral_direction: [0.0, -1.0],
            shared_hold_ticks: 0,
            was_shared_held: false,
            was_dedicated_held: false,
            sprinting: false,
            tap_suppressed: false,
        }
    }

    /// Sets the fallback neutral-stick dodge vector (automatically normalized).
    pub fn with_neutral_direction(mut self, dir: [f64; 2]) -> Self {
        self.neutral_direction = Self::normalize_or_fallback(dir, [0.0, -1.0]);
        self
    }

    /// Quantizes a non-zero 2D vector `[right, forward]` into 8 canonical cardinal/diagonal octants
    /// (`0` = Forward `[0, 1]`, `1` = Forward-Right, `2` = Right `[1, 0]`, ..., `7` = Forward-Left).
    pub fn quantize_8way(vec: [f64; 2]) -> (u8, [f64; 2]) {
        const OCTANTS: [[f64; 2]; 8] = [
            [0.0, 1.0],
            [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
            [1.0, 0.0],
            [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
            [0.0, -1.0],
            [-FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
            [-1.0, 0.0],
            [-FRAC_1_SQRT_2, FRAC_1_SQRT_2],
        ];
        if !vec[0].is_finite() || !vec[1].is_finite() || (vec[0] == 0.0 && vec[1] == 0.0) {
            return (4, OCTANTS[4]);
        }
        let angle_clockwise = vec[0].atan2(vec[1]).rem_euclid(TAU);
        let sector = ((angle_clockwise / FRAC_PI_4).round() as usize) % 8;
        (sector as u8, OCTANTS[sector])
    }

    fn normalize_or_fallback(v: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
        if !v[0].is_finite() || !v[1].is_finite() {
            return fallback;
        }
        let mag = v[0].hypot(v[1]);
        if mag <= 1e-9 {
            fallback
        } else {
            [v[0] / mag, v[1] / mag]
        }
    }

    /// Resolves a dodge command for `locked_on` and `move_input` according to `OmniRoll` or `Locked8WayQuickstep`.
    pub fn resolve_dodge_command(&self, locked_on: bool, move_input: [f64; 2]) -> DodgeCommand {
        let deadzone = if self.stick_deadzone.is_finite() && self.stick_deadzone >= 0.0 {
            self.stick_deadzone
        } else {
            0.05
        };
        let fallback = Self::normalize_or_fallback(self.neutral_direction, [0.0, -1.0]);
        let unit_dir = if move_input[0].is_finite()
            && move_input[1].is_finite()
            && move_input[0].hypot(move_input[1]) >= deadzone
        {
            Self::normalize_or_fallback(move_input, fallback)
        } else {
            fallback
        };

        if locked_on {
            let (octant, quantized) = Self::quantize_8way(unit_dir);
            DodgeCommand {
                style: DodgeStyle::Locked8WayQuickstep,
                direction: quantized,
                quantized_octant: Some(octant),
            }
        } else {
            DodgeCommand {
                style: DodgeStyle::OmniRoll,
                direction: unit_dir,
                quantized_octant: None,
            }
        }
    }

    /// Processes one deterministic input tick, returning whether a dodge or sprint fired.
    pub fn step_tick(&mut self, sample: DodgeInputSample) -> DodgeSprintOutcome {
        let mut dodge_triggered = None;

        // Dedicated instant-dodge button fires immediately on press rising edge.
        if sample.dedicated_dodge_held && !self.was_dedicated_held {
            dodge_triggered = Some(self.resolve_dodge_command(sample.locked_on, sample.move_input));
            if sample.shared_dodge_sprint_held {
                self.tap_suppressed = true;
            }
        }

        if sample.shared_dodge_sprint_held {
            if !self.was_shared_held {
                self.shared_hold_ticks = 1;
                self.tap_suppressed = sample.dedicated_dodge_held && !self.was_dedicated_held;
            } else {
                self.shared_hold_ticks = self.shared_hold_ticks.saturating_add(1);
            }
            self.sprinting = self.shared_hold_ticks > self.tap_threshold_ticks;
        } else {
            if self.was_shared_held
                && !self.tap_suppressed
                && self.shared_hold_ticks <= self.tap_threshold_ticks
                && dodge_triggered.is_none()
            {
                dodge_triggered =
                    Some(self.resolve_dodge_command(sample.locked_on, sample.move_input));
            }
            self.shared_hold_ticks = 0;
            self.sprinting = false;
            self.tap_suppressed = false;
        }

        self.was_shared_held = sample.shared_dodge_sprint_held;
        self.was_dedicated_held = sample.dedicated_dodge_held;

        let holding_tap_candidate = sample.shared_dodge_sprint_held
            && !self.sprinting
            && !self.tap_suppressed
            && self.shared_hold_ticks <= self.tap_threshold_ticks;

        DodgeSprintOutcome {
            dodge_triggered,
            sprinting: self.sprinting,
            holding_tap_candidate,
        }
    }
}

/// Outcome returned when a DMC5 Enemy-Step jump-cancel succeeds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnemyStepOutcome {
    pub step_count: u32,
    pub remaining_chain: u32,
    pub bounce_velocity_y: f64,
    pub iframe_ticks: u32,
    pub double_jump_restored: bool,
    pub air_dash_restored: bool,
    pub canceled_ability_id: Option<String>,
}

/// Devil May Cry 5 Enemy-Step aerial jump-cancel state (`try_enemy_step`).
///
/// Overlapping an enemy hurtbox while airborne allows jumping off the enemy to immediately
/// cancel any aerial attack recovery, refresh air-dash & double-jump once per step (up to
/// `max_chain`), reset `air_combo_count`, grant micro i-frames, and apply upward bounce velocity.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnemyStep {
    pub step_count: u32,
    pub max_chain: u32,
    pub double_jump_available: bool,
    pub air_dash_available: bool,
    pub air_combo_count: u32,
    pub step_bounce_velocity: f64,
    pub iframe_ticks: u32,
    pub step_reach_radius: f64,
}

impl Default for EnemyStep {
    fn default() -> Self {
        Self::new(4, 9.5, 6)
    }
}

impl EnemyStep {
    /// Creates an Enemy-Step controller with the given chain limit, upward bounce, and micro i-frames.
    pub fn new(max_chain: u32, step_bounce_velocity: f64, iframe_ticks: u32) -> Self {
        Self {
            step_count: 0,
            max_chain,
            double_jump_available: true,
            air_dash_available: true,
            air_combo_count: 0,
            step_bounce_velocity: if step_bounce_velocity.is_finite() {
                step_bounce_velocity.max(0.0)
            } else {
                9.5
            },
            iframe_ticks,
            step_reach_radius: 1.25,
        }
    }

    /// Restores all aerial mobility and chain counters upon touching ground.
    pub fn on_grounded(&mut self) {
        self.step_count = 0;
        self.air_combo_count = 0;
        self.double_jump_available = true;
        self.air_dash_available = true;
    }

    /// Consumes the airborne double-jump charge if available.
    pub fn consume_double_jump(&mut self) -> bool {
        if self.double_jump_available {
            self.double_jump_available = false;
            true
        } else {
            false
        }
    }

    /// Consumes the airborne air-dash charge if available.
    pub fn consume_air_dash(&mut self) -> bool {
        if self.air_dash_available {
            self.air_dash_available = false;
            true
        } else {
            false
        }
    }

    /// Spatial 3D sphere overlap helper for checking enemy hurtbox proximity.
    pub fn overlaps_enemy_hurtbox(
        &self,
        player_pos: [f64; 3],
        enemy_pos: [f64; 3],
        enemy_hurtbox_radius: f64,
    ) -> bool {
        if !enemy_hurtbox_radius.is_finite()
            || enemy_hurtbox_radius < 0.0
            || player_pos
                .iter()
                .chain(enemy_pos.iter())
                .any(|v| !v.is_finite())
        {
            return false;
        }
        let dx = player_pos[0] - enemy_pos[0];
        let dy = player_pos[1] - enemy_pos[1];
        let dz = player_pos[2] - enemy_pos[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let reach = self.step_reach_radius.max(0.0) + enemy_hurtbox_radius;
        dist_sq <= reach * reach
    }

    /// Attempts an Enemy-Step jump-cancel against an overlapping enemy hurtbox.
    ///
    /// When `overlapping_hurtbox` is `true` and `step_count < max_chain`:
    /// - Cancels any currently running ability in `asc` regardless of `cancel_after_tick`.
    /// - Restores `double_jump_available = true` and `air_dash_available = true` once per step.
    /// - Resets `air_combo_count` to `0` and grants `iframe_ticks` of `State.Invulnerable` if `asc` is passed.
    pub fn try_enemy_step(
        &mut self,
        overlapping_hurtbox: bool,
        asc: Option<&mut AbilitySystemComponent>,
    ) -> Option<EnemyStepOutcome> {
        if !overlapping_hurtbox || self.step_count >= self.max_chain {
            return None;
        }

        self.step_count += 1;
        self.double_jump_available = true;
        self.air_dash_available = true;
        self.air_combo_count = 0;

        let canceled_ability_id = if let Some(asc) = asc {
            let canceled = asc.force_cancel_running_ability().map(|r| r.ability_id);
            if self.iframe_ticks > 0 {
                asc.apply_effect(GameplayEffect {
                    id: "enemy_step_iframes".to_string(),
                    duration: EffectDuration::Duration {
                        ticks: self.iframe_ticks,
                    },
                    period_ticks: None,
                    modifiers: Vec::new(),
                    granted_tags: GameplayTagContainer::from_strs(&["State.Invulnerable"]),
                    max_stacks: 1,
                });
            }
            canceled
        } else {
            None
        };

        Some(EnemyStepOutcome {
            step_count: self.step_count,
            remaining_chain: self.max_chain.saturating_sub(self.step_count),
            bounce_velocity_y: self.step_bounce_velocity,
            iframe_ticks: self.iframe_ticks,
            double_jump_restored: true,
            air_dash_restored: true,
            canceled_ability_id,
        })
    }
}

/// Devil May Cry 5 aerial melee hit-hang gravity dilation state.
///
/// Temporarily scales gravity to `hang_gravity_scale` (`0.15x` default) for `hang_ticks` whenever
/// an aerial melee hit connects so juggle combos stay airborne effortlessly.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AirHangState {
    pub hang_gravity_scale: f64,
    pub default_hang_ticks: u32,
    pub remaining_hang_ticks: u32,
    pub airborne: bool,
}

impl Default for AirHangState {
    fn default() -> Self {
        Self::new(0.15, 18)
    }
}

impl AirHangState {
    /// Creates an aerial hang controller with the given gravity scale (e.g. `0.15`) and duration.
    pub fn new(hang_gravity_scale: f64, default_hang_ticks: u32) -> Self {
        let scale = if hang_gravity_scale.is_finite() {
            hang_gravity_scale.clamp(0.0, 1.0)
        } else {
            0.15
        };
        Self {
            hang_gravity_scale: scale,
            default_hang_ticks,
            remaining_hang_ticks: 0,
            airborne: false,
        }
    }

    /// Updates airborne state; landing immediately clears any remaining air-hang ticks.
    pub fn set_airborne(&mut self, airborne: bool) {
        self.airborne = airborne;
        if !airborne {
            self.remaining_hang_ticks = 0;
        }
    }

    /// Triggers or refreshes aerial gravity hang for `default_hang_ticks` on melee hit connection.
    pub fn on_air_melee_hit(&mut self) {
        if self.airborne {
            self.remaining_hang_ticks = self.default_hang_ticks;
        }
    }

    /// Triggers or extends aerial gravity hang for a specific `hang_ticks` duration.
    pub fn trigger_hang(&mut self, hang_ticks: u32) {
        if self.airborne {
            self.remaining_hang_ticks = self.remaining_hang_ticks.max(hang_ticks);
        }
    }

    /// Returns the active gravity multiplier (`hang_gravity_scale` while hanging, else `1.0`).
    pub fn gravity_scale(&self) -> f64 {
        if self.airborne && self.remaining_hang_ticks > 0 {
            self.hang_gravity_scale
        } else {
            1.0
        }
    }

    /// Computes effective gravitational acceleration `base_gravity * gravity_scale()`.
    pub fn effective_gravity(&self, base_gravity: f64) -> f64 {
        if !base_gravity.is_finite() {
            return 0.0;
        }
        base_gravity * self.gravity_scale()
    }

    /// Advances air-hang timer by one simulation tick.
    pub fn step_tick(&mut self) {
        self.remaining_hang_ticks = self.remaining_hang_ticks.saturating_sub(1);
    }
}

/// Monster Hunter weapon sharpness tier ordered from dullest (`Red`) to sharpest (`Purple`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SharpnessTier {
    Red,
    Orange,
    Yellow,
    Green,
    Blue,
    White,
    Purple,
}

impl SharpnessTier {
    /// Physical raw damage and bounce-penetration multiplier for this sharpness tier.
    pub fn raw_multiplier(self) -> f64 {
        match self {
            Self::Red => 0.50,
            Self::Orange => 0.75,
            Self::Yellow => 1.00,
            Self::Green => 1.05,
            Self::Blue => 1.20,
            Self::White => 1.32,
            Self::Purple => 1.39,
        }
    }

    /// Elemental damage multiplier for this sharpness tier.
    pub fn element_multiplier(self) -> f64 {
        match self {
            Self::Red => 0.25,
            Self::Orange => 0.50,
            Self::Yellow => 0.75,
            Self::Green => 1.00,
            Self::Blue => 1.0625,
            Self::White => 1.15,
            Self::Purple => 1.25,
        }
    }

    /// Degrades sharpness down one tier, saturating at [`Self::Red`].
    pub fn degrade(self) -> Self {
        match self {
            Self::Red | Self::Orange => Self::Red,
            Self::Yellow => Self::Orange,
            Self::Green => Self::Yellow,
            Self::Blue => Self::Green,
            Self::White => Self::Blue,
            Self::Purple => Self::White,
        }
    }

    /// Upgrades sharpness up one tier, saturating at [`Self::Purple`].
    pub fn upgrade(self) -> Self {
        match self {
            Self::Red => Self::Orange,
            Self::Orange => Self::Yellow,
            Self::Yellow => Self::Green,
            Self::Green => Self::Blue,
            Self::Blue => Self::White,
            Self::White | Self::Purple => Self::Purple,
        }
    }
}

/// Outcome of a Monster Hunter sharpness + hitzone weapon strike evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HitOutcome {
    /// Clean hit without weapon deflection (`is_weakspot == true` when `hitzone >= weakspot_hitzone_threshold`).
    CleanHit { is_weakspot: bool },
    /// Weapon bounced off armored part (`sharpness * hitzone < bounce_threshold && !has_minds_eye`).
    Bounced { bounce_recovery_ticks: u32 },
}

/// Complete hit resolution payload emitted by [`SharpnessAndHitlag::evaluate_hit`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharpnessHitEvaluation {
    pub outcome: HitOutcome,
    /// `motion_value * sharpness.raw_multiplier() * hitzone_factor`.
    pub damage_multiplier: f64,
    /// `raw_attack * damage_multiplier`.
    pub final_damage: f64,
    /// `sharpness.raw_multiplier() * hitzone_factor`.
    pub penetration_product: f64,
    pub sharpness_before: SharpnessTier,
    pub sharpness_after: SharpnessTier,
    pub sharpness_units_lost: u32,
    pub attacker_hitlag_ticks: u32,
    pub defender_hitlag_ticks: u32,
    pub bounce_recovery_ticks: u32,
}

/// Monster Hunter weapon sharpness meter, deflection/Mind's-Eye gate, and asymmetric hitlag solver.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharpnessAndHitlag {
    pub tier: SharpnessTier,
    pub units_remaining: u32,
    pub units_per_tier: u32,
    /// Penetration threshold below which weapons bounce (`0.25` canonical MH threshold).
    pub bounce_threshold: f64,
    /// Hitzone threshold above which hits register as meaty weakspots (`0.45` canonical MH threshold).
    pub weakspot_hitzone_threshold: f64,
    pub base_hitlag_ticks: f64,
    pub base_sharpness_cost: u32,
    pub bounce_recovery_ticks: u32,
}

impl Default for SharpnessAndHitlag {
    fn default() -> Self {
        Self::new(SharpnessTier::Green, 40, 40)
    }
}

impl SharpnessAndHitlag {
    /// Creates a new sharpness and hitlag evaluator at the given tier and sharpness bar units.
    pub fn new(tier: SharpnessTier, units_remaining: u32, units_per_tier: u32) -> Self {
        Self {
            tier,
            units_remaining,
            units_per_tier: units_per_tier.max(1),
            bounce_threshold: 0.25,
            weakspot_hitzone_threshold: 0.45,
            base_hitlag_ticks: 4.0,
            base_sharpness_cost: 1,
            bounce_recovery_ticks: 28,
        }
    }

    /// Computes pure `motion_value * sharpness.raw_multiplier() * hitzone_factor` without mutating state.
    pub fn compute_damage_multiplier(&self, motion_value: f64, hitzone_factor: f64) -> f64 {
        let mv = if motion_value.is_finite() {
            motion_value.max(0.0)
        } else {
            0.0
        };
        let hz = if hitzone_factor.is_finite() {
            hitzone_factor.clamp(0.0, 2.0)
        } else {
            0.0
        };
        mv * self.tier.raw_multiplier() * hz
    }

    /// Consumes `units` of sharpness, degrading tiers whenever a gauge bar empties.
    pub fn consume_sharpness(&mut self, units: u32) {
        let mut rem = units;
        let refill = self.units_per_tier.max(1);
        while rem > 0 {
            if self.units_remaining > rem {
                self.units_remaining -= rem;
                rem = 0;
            } else {
                rem -= self.units_remaining;
                if self.tier == SharpnessTier::Red {
                    self.units_remaining = 0;
                    break;
                }
                self.tier = self.tier.degrade();
                self.units_remaining = refill;
            }
        }
    }

    /// Resolves damage multiplier, bounce deflection (`HitOutcome::Bounced`), double sharpness loss,
    /// and asymmetric attacker/defender hitlag freeze ticks for a melee strike.
    pub fn evaluate_hit(
        &mut self,
        raw_attack: f64,
        motion_value: f64,
        hitzone_factor: f64,
        has_minds_eye: bool,
    ) -> SharpnessHitEvaluation {
        let atk = if raw_attack.is_finite() {
            raw_attack.max(0.0)
        } else {
            0.0
        };
        let mv = if motion_value.is_finite() {
            motion_value.max(0.0)
        } else {
            0.0
        };
        let hz = if hitzone_factor.is_finite() {
            hitzone_factor.clamp(0.0, 2.0)
        } else {
            0.0
        };

        let sharpness_before = self.tier;
        let raw_mult = self.tier.raw_multiplier();
        let penetration_product = raw_mult * hz;
        let damage_multiplier = mv * raw_mult * hz;
        let final_damage = atk * damage_multiplier;

        let bounced = penetration_product < self.bounce_threshold && !has_minds_eye;
        let sharpness_units_lost = if bounced {
            self.base_sharpness_cost.saturating_mul(2)
        } else {
            self.base_sharpness_cost
        };
        self.consume_sharpness(sharpness_units_lost);

        if bounced {
            return SharpnessHitEvaluation {
                outcome: HitOutcome::Bounced {
                    bounce_recovery_ticks: self.bounce_recovery_ticks,
                },
                damage_multiplier,
                final_damage,
                penetration_product,
                sharpness_before,
                sharpness_after: self.tier,
                sharpness_units_lost,
                attacker_hitlag_ticks: 2,
                defender_hitlag_ticks: 0,
                bounce_recovery_ticks: self.bounce_recovery_ticks,
            };
        }

        let weakspot_thresh = if self.weakspot_hitzone_threshold.is_finite()
            && self.weakspot_hitzone_threshold > 0.01
        {
            self.weakspot_hitzone_threshold
        } else {
            0.45
        };
        let is_weakspot = hz >= weakspot_thresh;
        let base_lag = if self.base_hitlag_ticks.is_finite() {
            self.base_hitlag_ticks.max(0.0)
        } else {
            4.0
        };
        let mv_scale = 0.6 + 0.8 * mv;
        let hz_scale = hz / weakspot_thresh;
        let attacker_boost = if is_weakspot { 1.25 } else { 1.0 };
        let defender_scale = if is_weakspot { 0.75 } else { 0.50 };

        let attacker_hitlag_ticks = (base_lag * mv_scale * hz_scale * attacker_boost)
            .round()
            .clamp(1.0, 14.0) as u32;
        let defender_hitlag_ticks = (base_lag * mv_scale * hz_scale * defender_scale)
            .round()
            .clamp(1.0, 10.0) as u32;

        SharpnessHitEvaluation {
            outcome: HitOutcome::CleanHit { is_weakspot },
            damage_multiplier,
            final_damage,
            penetration_product,
            sharpness_before,
            sharpness_after: self.tier,
            sharpness_units_lost,
            attacker_hitlag_ticks,
            defender_hitlag_ticks,
            bounce_recovery_ticks: 0,
        }
    }
}

/// Result of server-authoritative velocity validation for a client movement update.
///
/// Honest laggy clients are gracefully clamped/reconciled rather than disconnected.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VelocityReconciliation {
    pub accepted_speed: f64,
    pub clamped: bool,
    /// Always `false`: velocity mismatches reconcile gracefully without kicking laggy clients.
    pub should_disconnect: bool,
    pub lag_allowance_applied: f64,
}

/// Server-authoritative anti-cheat resource pool (e.g., stamina) hardened against the three
/// classic Unreal Engine `AdvancedStamina` exploits:
///
/// 1. **Negative / NaN / infinite cost injection**: [`Self::consume`] explicitly rejects any
///    non-finite or negative value with [`ResourcePoolError::InvalidCost`].
/// 2. **Infinite-sprint via jump/dodge interruption**: sprint input intent (`sprint_requested`) is
///    tracked independently from active interruptions (`active_interrupts`), so sprint drain
///    automatically resumes when a jump or dodge finishes.
/// 3. **False-positive disconnects on laggy clients**: [`Self::reconcile_client_velocity`] clamps
///    and reconciles excess velocity with an RTT-scaled lag allowance instead of disconnecting.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourcePool {
    pub current: f64,
    pub max: f64,
    pub regen_per_sec: f64,
    pub sprint_drain_per_sec: f64,
    pub regen_delay_secs: f64,
    pub regen_delay_remaining: f64,
    /// Whether the player is currently holding sprint intent.
    pub sprint_requested: bool,
    /// Whether sprint is actively draining stamina on this tick.
    pub sprinting_active: bool,
    /// Nested count of active interrupting actions (jump, dodge, etc.).
    pub active_interrupts: u32,
}

impl Default for ResourcePool {
    fn default() -> Self {
        Self::new(100.0, 20.0, 15.0, 1.0)
    }
}

impl ResourcePool {
    /// Creates a full server-authoritative resource pool.
    pub fn new(
        max: f64,
        regen_per_sec: f64,
        sprint_drain_per_sec: f64,
        regen_delay_secs: f64,
    ) -> Self {
        let clamped_max = if max.is_finite() && max > 0.0 {
            max
        } else {
            100.0
        };
        Self {
            current: clamped_max,
            max: clamped_max,
            regen_per_sec: if regen_per_sec.is_finite() && regen_per_sec >= 0.0 {
                regen_per_sec
            } else {
                0.0
            },
            sprint_drain_per_sec: if sprint_drain_per_sec.is_finite() && sprint_drain_per_sec >= 0.0
            {
                sprint_drain_per_sec
            } else {
                0.0
            },
            regen_delay_secs: if regen_delay_secs.is_finite() && regen_delay_secs >= 0.0 {
                regen_delay_secs
            } else {
                0.0
            },
            regen_delay_remaining: 0.0,
            sprint_requested: false,
            sprinting_active: false,
            active_interrupts: 0,
        }
    }

    /// Server-authoritative consumption. Rejects negative, `NaN`, or infinite costs.
    pub fn consume(&mut self, cost: f64) -> Result<f64, ResourcePoolError> {
        if !cost.is_finite() || cost < 0.0 {
            return Err(ResourcePoolError::InvalidCost(cost));
        }
        if cost > self.current {
            return Err(ResourcePoolError::InsufficientResource {
                requested: cost,
                available: self.current,
            });
        }
        self.current = (self.current - cost).clamp(0.0, self.max);
        if cost > 0.0 {
            self.regen_delay_remaining = self.regen_delay_secs;
        }
        if self.current <= 0.0 {
            self.sprinting_active = false;
        }
        Ok(self.current)
    }

    /// Sets the player's sprint input intent.
    pub fn set_sprint_requested(&mut self, requested: bool) {
        self.sprint_requested = requested;
        if !requested {
            self.sprinting_active = false;
        } else if self.active_interrupts == 0 && self.current > 0.0 {
            self.sprinting_active = true;
        }
    }

    /// Begins an interrupting action (such as a jump or dodge) with an upfront resource cost.
    ///
    /// Preserves `sprint_requested` so sprint drain automatically resumes once [`Self::end_interrupt`]
    /// completes, eliminating the infinite-sprint-after-jump/dodge exploit.
    pub fn begin_interrupt(&mut self, cost: f64) -> Result<f64, ResourcePoolError> {
        let remaining = self.consume(cost)?;
        self.active_interrupts = self.active_interrupts.saturating_add(1);
        self.sprinting_active = false;
        Ok(remaining)
    }

    /// Ends an interrupting action. If no interrupts remain and sprint is still requested with
    /// stamina available, sprint drain resumes immediately.
    pub fn end_interrupt(&mut self) {
        self.active_interrupts = self.active_interrupts.saturating_sub(1);
        if self.active_interrupts == 0 && self.sprint_requested && self.current > 0.0 {
            self.sprinting_active = true;
        }
    }

    /// Returns `true` if sprint is actively draining stamina.
    pub fn is_sprinting(&self) -> bool {
        self.sprinting_active
    }

    /// Returns `true` if an interrupting action (jump/dodge) is currently active.
    pub fn is_interrupted(&self) -> bool {
        self.active_interrupts > 0
    }

    /// Advances sprint drain or regeneration by `dt_secs` (ignoring non-finite or non-positive steps).
    pub fn step(&mut self, dt_secs: f64) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }

        if self.active_interrupts == 0 && self.sprint_requested && self.current > 0.0 {
            self.sprinting_active = true;
        }

        if self.sprinting_active {
            let drain = self.sprint_drain_per_sec * dt_secs;
            self.current = (self.current - drain).max(0.0);
            self.regen_delay_remaining = self.regen_delay_secs;
            if self.current <= 0.0 {
                self.sprinting_active = false;
            }
            return;
        }

        if self.active_interrupts > 0 {
            return;
        }

        if self.regen_delay_remaining > 0.0 {
            let leftover = dt_secs - self.regen_delay_remaining;
            self.regen_delay_remaining = (self.regen_delay_remaining - dt_secs).max(0.0);
            if leftover > 0.0 {
                self.current = (self.current + self.regen_per_sec * leftover).min(self.max);
            }
        } else {
            self.current = (self.current + self.regen_per_sec * dt_secs).min(self.max);
        }
    }

    /// Server-authoritative velocity reconciliation for client movement updates.
    ///
    /// Computes the authoritative speed cap from the server's sprint state plus an RTT-proportional
    /// lag allowance. Excess or malformed speeds are clamped gracefully and `should_disconnect` is
    /// always `false` so honest laggy clients are never kicked.
    pub fn reconcile_client_velocity(
        &self,
        reported_speed: f64,
        max_walk_speed: f64,
        max_sprint_speed: f64,
        rtt_secs: f64,
    ) -> VelocityReconciliation {
        let walk_cap = if max_walk_speed.is_finite() && max_walk_speed >= 0.0 {
            max_walk_speed
        } else {
            0.0
        };
        let sprint_cap = if max_sprint_speed.is_finite() && max_sprint_speed >= walk_cap {
            max_sprint_speed
        } else {
            walk_cap
        };

        let authoritative_cap = if self.sprinting_active {
            sprint_cap
        } else {
            walk_cap
        };

        let sanitized_rtt = if rtt_secs.is_finite() {
            rtt_secs.clamp(0.0, 2.0)
        } else {
            0.0
        };
        let lag_allowance = authoritative_cap * (sanitized_rtt * 0.25).min(0.5);
        let soft_limit = authoritative_cap + lag_allowance;

        if !reported_speed.is_finite() || reported_speed < 0.0 {
            return VelocityReconciliation {
                accepted_speed: 0.0,
                clamped: true,
                should_disconnect: false,
                lag_allowance_applied: lag_allowance,
            };
        }

        if reported_speed <= soft_limit {
            VelocityReconciliation {
                accepted_speed: reported_speed.min(authoritative_cap),
                clamped: reported_speed > authoritative_cap,
                should_disconnect: false,
                lag_allowance_applied: lag_allowance,
            }
        } else {
            VelocityReconciliation {
                accepted_speed: authoritative_cap,
                clamped: true,
                should_disconnect: false,
                lag_allowance_applied: lag_allowance,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atb_fills_on_attacks_blocks_ticks_and_spends_bars() {
        let mut duel = DuelState::new(
            150.0,
            AtbGauge::new(2, 100.0, 2.0),
            PostureState::new(100.0, 6, 40),
        );

        // Passive tick fill.
        for _ in 0..10 {
            duel.step_tick();
        }
        assert!((duel.atb.current - 20.0).abs() < 1e-9);
        assert_eq!(duel.atb.available_bars(), 0);
        assert_eq!(
            duel.spend_atb_ability(1),
            Err(DuelError::InsufficientAtb {
                required_bars: 1,
                available_bars: 0,
            })
        );

        // Operator vs Punisher stance attack ATB generation.
        let op_gain = duel.register_attack_hit(20.0);
        assert!((op_gain - 20.0).abs() < 1e-9);

        duel.switch_stance(CombatStance::Punisher);
        let pun_gain = duel.register_attack_hit(20.0);
        assert!((pun_gain - 27.0).abs() < 1e-9);

        // Block and deflect fill ATB.
        duel.atb.on_block(15.0, false); // +15 -> 82
        duel.atb.on_block(15.0, true); // +30 -> 112
        assert_eq!(duel.atb.available_bars(), 1);

        // Spend 1 bar on a tactical ability.
        duel.spend_atb_ability(1).unwrap();
        assert!((duel.atb.current - 12.0).abs() < 1e-9);
        assert_eq!(duel.atb.available_bars(), 0);
    }

    #[test]
    fn sekiro_deflect_late_block_posture_break_and_riposte() {
        let mut defender = DuelState::new(
            100.0,
            AtbGauge::new(2, 100.0, 0.0),
            PostureState::new(60.0, 5, 30),
        );
        let mut attacker = DuelState::new(
            120.0,
            AtbGauge::new(2, 100.0, 0.0),
            PostureState::new(60.0, 5, 30),
        );

        let attack = IncomingAttack {
            hp_damage: 30.0,
            posture_damage: 40.0,
            deflect_counter_posture: 35.0,
            block_posture_ratio: 0.5,
            block_chip_ratio: 0.1,
            block_atb_gain: 10.0,
        };

        // 1. Perfect deflect within deflect_window_ticks (elapsed = 2 < 5).
        defender.posture.start_guard();
        defender.step_tick();
        defender.step_tick();
        let outcome = defender.resolve_incoming_attack(&attack, Some(&mut attacker.posture));
        assert_eq!(
            outcome,
            DefendOutcome::PerfectDeflect {
                attacker_posture_damage: 35.0,
                atb_gained: 20.0,
            }
        );
        assert_eq!(defender.hp, 100.0);
        assert_eq!(defender.posture.current, 0.0);
        assert_eq!(attacker.posture.current, 35.0);
        assert!(!attacker.posture.is_posture_broken());

        // Second perfect deflect breaks attacker's posture (35 + 35 >= 60) and opens riposte window!
        defender.posture.start_guard();
        let outcome2 = defender.resolve_incoming_attack(&attack, Some(&mut attacker.posture));
        assert!(matches!(outcome2, DefendOutcome::PerfectDeflect { .. }));
        assert!(attacker.posture.is_posture_broken());
        assert_eq!(attacker.posture.riposte_remaining_ticks, 30);

        // Execute riposte while window is open.
        let riposte_dmg = attacker.receive_riposte(50.0).unwrap();
        assert!((riposte_dmg - 50.0).abs() < 1e-9);
        assert!((attacker.hp - 70.0).abs() < 1e-9);
        assert!(!attacker.posture.is_posture_broken());
        assert_eq!(
            attacker.receive_riposte(50.0),
            Err(DuelError::NotPostureBroken)
        );

        // 2. Late block outside deflect window (elapsed = 6 >= 5).
        defender.posture.start_guard();
        for _ in 0..6 {
            defender.step_tick();
        }
        let late = defender.resolve_incoming_attack(&attack, None);
        assert_eq!(
            late,
            DefendOutcome::LateBlock {
                hp_damage_taken: 3.0,
                posture_damage_taken: 20.0,
                posture_broken: false,
                atb_gained: 10.0,
            }
        );
        assert!((defender.hp - 97.0).abs() < 1e-9);
        assert!((defender.posture.current - 20.0).abs() < 1e-9);
    }

    #[test]
    fn multi_part_giant_boss_break_increases_stagger_multiplier() {
        let mut boss = DuelState::new(1000.0, AtbGauge::default(), PostureState::new(200.0, 4, 45));
        boss.add_boss_part(BossPart::new("left_leg", 100.0, 0.5));
        boss.add_boss_part(BossPart::new("horn", 150.0, 0.75));
        assert!((boss.stagger_multiplier() - 1.0).abs() < 1e-9);

        // Partial damage to left_leg: not yet broken.
        let hit1 = boss.damage_boss_part("left_leg", 60.0).unwrap();
        assert!(!hit1.part_just_broken);
        assert!((hit1.damage_applied - 60.0).abs() < 1e-9);
        assert!((hit1.stagger_multiplier - 1.0).abs() < 1e-9);

        // Breaking left_leg unlocks +0.5 stagger multiplier (total 1.5x).
        let hit2 = boss.damage_boss_part("left_leg", 50.0).unwrap();
        assert!(hit2.part_just_broken);
        assert!((hit2.stagger_multiplier - 1.5).abs() < 1e-9);
        assert!((boss.stagger_multiplier() - 1.5).abs() < 1e-9);

        // Subsequent hit on horn uses the new 1.5x stagger multiplier (100 * 1.5 = 150 -> breaks horn!).
        let hit3 = boss.damage_boss_part("horn", 100.0).unwrap();
        assert!(hit3.part_just_broken);
        assert!((hit3.damage_applied - 150.0).abs() < 1e-9);
        assert!((boss.stagger_multiplier() - 2.25).abs() < 1e-9);

        assert_eq!(
            boss.damage_boss_part("missing_part", 10.0),
            Err(DuelError::UnknownBossPart("missing_part".into()))
        );
    }

    #[test]
    fn resource_pool_rejects_negative_nan_and_infinite_costs() {
        let mut pool = ResourcePool::new(100.0, 15.0, 20.0, 1.0);

        assert_eq!(
            pool.consume(-10.0),
            Err(ResourcePoolError::InvalidCost(-10.0))
        );
        assert!(matches!(
            pool.consume(f64::NAN),
            Err(ResourcePoolError::InvalidCost(v)) if v.is_nan()
        ));
        assert_eq!(
            pool.consume(f64::INFINITY),
            Err(ResourcePoolError::InvalidCost(f64::INFINITY))
        );
        assert_eq!(
            pool.consume(f64::NEG_INFINITY),
            Err(ResourcePoolError::InvalidCost(f64::NEG_INFINITY))
        );
        assert_eq!(pool.current, 100.0);

        assert_eq!(pool.consume(25.0), Ok(75.0));
        assert_eq!(
            pool.consume(80.0),
            Err(ResourcePoolError::InsufficientResource {
                requested: 80.0,
                available: 75.0,
            })
        );
    }

    #[test]
    fn resource_pool_preserves_sprint_drain_across_jump_and_dodge_interrupts() {
        let mut pool = ResourcePool::new(100.0, 20.0, 10.0, 1.0);
        pool.set_sprint_requested(true);
        assert!(pool.is_sprinting());

        // Sprint for 1 second -> drains 10 stamina (100 -> 90).
        pool.step(1.0);
        assert!((pool.current - 90.0).abs() < 1e-9);

        // Jump interrupts sprint with 15 stamina cost (90 -> 75); sprint pauses during air time.
        pool.begin_interrupt(15.0).unwrap();
        assert!(!pool.is_sprinting());
        assert!(pool.is_interrupted());
        assert!(pool.sprint_requested);
        pool.step(0.5);
        assert!((pool.current - 75.0).abs() < 1e-9);

        // Nested dodge interrupt (10 stamina: 75 -> 65).
        pool.begin_interrupt(10.0).unwrap();
        pool.end_interrupt();
        assert!(pool.is_interrupted());
        assert!(!pool.is_sprinting());

        // Landing ends final interrupt -> sprint drain resumes automatically (no infinite-sprint bug!).
        pool.end_interrupt();
        assert!(!pool.is_interrupted());
        assert!(pool.is_sprinting());
        pool.step(1.0);
        assert!((pool.current - 55.0).abs() < 1e-9);
    }

    #[test]
    fn resource_pool_velocity_reconciliation_never_disconnects_laggy_clients() {
        let mut pool = ResourcePool::new(100.0, 20.0, 10.0, 1.0);
        let walk = 5.0;
        let sprint = 9.0;

        // Laggy client (400ms RTT) reports slightly elevated walk speed due to packet burst.
        let rec = pool.reconcile_client_velocity(5.4, walk, sprint, 0.4);
        assert!(!rec.should_disconnect);
        assert!(rec.clamped);
        assert!((rec.accepted_speed - walk).abs() < 1e-9);
        assert!(rec.lag_allowance_applied > 0.0);

        // Extreme spike or malformed NaN speed still clamps cleanly without disconnecting.
        let spike = pool.reconcile_client_velocity(999.0, walk, sprint, 0.5);
        assert!(!spike.should_disconnect);
        assert!(spike.clamped);
        assert!((spike.accepted_speed - walk).abs() < 1e-9);

        let nan_speed = pool.reconcile_client_velocity(f64::NAN, walk, sprint, 0.1);
        assert!(!nan_speed.should_disconnect);
        assert!(nan_speed.clamped);
        assert_eq!(nan_speed.accepted_speed, 0.0);

        // When server confirms sprinting, sprint speed is accepted unclamped.
        pool.set_sprint_requested(true);
        let sprinting = pool.reconcile_client_velocity(8.8, walk, sprint, 0.08);
        assert!(!sprinting.should_disconnect);
        assert!(!sprinting.clamped);
        assert!((sprinting.accepted_speed - 8.8).abs() < 1e-9);
    }

    #[test]
    fn fromsoftware_poise_hyperarmor_flinch_vs_break_and_delayed_regen() {
        let mut poise =
            PoiseAndHyperarmor::new(60.0, 10, 5.0).with_hyperarmor(Some((4, 20)), 2.0, 0.5, 10.0);
        poise.poise_break_excess_threshold = 25.0;

        // 1. Light hit absorbed by passive poise without flinching.
        let hit1 = poise.receive_poise_damage(25.0, 0);
        assert_eq!(hit1.stagger, PoiseStagger::None);
        assert!(!hit1.hyperarmor_active);
        assert!((hit1.remaining_poise - 35.0).abs() < 1e-9);

        // 2. Heavy hit OUTSIDE hyperarmor window (tick 2 < 4) breaks passive poise lightly -> Flinch.
        let hit2 = poise.receive_poise_damage(45.0, 2);
        assert_eq!(hit2.stagger, PoiseStagger::Flinch);
        assert!(!hit2.hyperarmor_active);
        assert!((hit2.excess_poise_damage - 10.0).abs() < 1e-9);
        assert_eq!(hit2.stagger_ticks, poise.flinch_ticks);
        assert!(poise.is_staggered());

        // 3. Delayed regeneration: ticks 1..10 have zero regen; tick 10+ regenerates by 5.0/tick.
        for _ in 0..9 {
            poise.step_tick();
            assert_eq!(poise.current, 0.0);
        }
        poise.step_tick();
        assert!((poise.current - 5.0).abs() < 1e-9);
        for _ in 0..20 {
            poise.step_tick();
        }
        assert!((poise.current - 60.0).abs() < 1e-9);
        assert!(!poise.is_staggered());

        // 4. Inside heavy greatsword hyperarmor window (tick 10 in [4, 20)), massive 100 poise hit
        // is reduced to 50 vs effective pool (60 * 2.0 + 10 = 130) -> powers through!
        let ha_hit = poise.receive_poise_damage(100.0, 10);
        assert_eq!(ha_hit.stagger, PoiseStagger::None);
        assert!(ha_hit.hyperarmor_active);
        assert!((ha_hit.effective_poise_damage - 50.0).abs() < 1e-9);
        assert!((poise.current - 40.0).abs() < 1e-9);

        // 5. Overwhelming hit outside hyperarmor (95 vs 40 -> excess 55 >= 25) -> full PoiseBreak!
        let break_hit = poise.receive_poise_damage(95.0, 22);
        assert_eq!(break_hit.stagger, PoiseStagger::PoiseBreak);
        assert_eq!(break_hit.stagger_ticks, poise.poise_break_ticks);
        assert!((break_hit.excess_poise_damage - 55.0).abs() < 1e-9);

        // Non-finite / negative inputs are ignored cleanly.
        let ignored = poise.receive_poise_damage(f64::NAN, 10);
        assert_eq!(ignored.stagger, PoiseStagger::None);
        assert_eq!(ignored.raw_poise_damage, 0.0);
    }

    #[test]
    fn phase_dependent_swing_turn_rate_curve_enforces_attack_commitment() {
        let curve = SwingTurnRateCurve::default();
        assert!((curve.max_turn_rate_deg_s(SwingPhase::WindupPivot) - 540.0).abs() < 1e-9);
        assert!((curve.max_turn_rate_deg_s(SwingPhase::ActiveCommit) - 45.0).abs() < 1e-9);
        assert!((curve.max_turn_rate_deg_s(SwingPhase::RecoveryBlend) - 180.0).abs() < 1e-9);

        let frames = crate::AbilityFrameData {
            startup_ticks: 10,
            active_ticks: 6,
            recovery_ticks: 14,
            iframe_window: None,
            cancel_after_tick: Some(24),
            hitstop_ticks: 4,
        };
        assert_eq!(frames.swing_phase(0), SwingPhase::WindupPivot);
        assert_eq!(frames.swing_phase(9), SwingPhase::WindupPivot);
        assert_eq!(frames.swing_phase(10), SwingPhase::ActiveCommit);
        assert_eq!(frames.swing_phase(15), SwingPhase::ActiveCommit);
        assert_eq!(frames.swing_phase(16), SwingPhase::RecoveryBlend);
        assert!((frames.swing_turn_rate_deg_s(5, &curve) - 540.0).abs() < 1e-9);
        assert!((frames.swing_turn_rate_deg_s(12, &curve) - 45.0).abs() < 1e-9);
        assert!((frames.swing_turn_rate_deg_s(20, &curve) - 180.0).abs() < 1e-9);

        // WindupPivot tracks fast (54 deg over 0.1s), whereas ActiveCommit locks tightly (4.5 deg).
        let windup_yaw = curve.step_yaw_deg(0.0, 90.0, SwingPhase::WindupPivot, 0.1);
        assert!((windup_yaw - 54.0).abs() < 1e-9);

        let active_yaw = curve.step_yaw_deg(0.0, 90.0, SwingPhase::ActiveCommit, 0.1);
        assert!((active_yaw - 4.5).abs() < 1e-9);

        // Shortest-arc wrap across 350 -> 10 (+20 deg across 0/360 boundary in RecoveryBlend: 18 deg in 0.1s).
        let wrapped = curve.step_yaw_deg(350.0, 10.0, SwingPhase::RecoveryBlend, 0.1);
        assert!((wrapped - 8.0).abs() < 1e-9);
    }

    #[test]
    fn dodge_sprint_disambiguator_tap_release_vs_hold_sprint_and_omni_vs_locked_8way() {
        let mut input = DodgeSprintInput::new(11);
        let free_vec = [0.6, 0.8];

        // 1. Tap-on-release via shared dodge/sprint button (held 6 ticks <= 11):
        // no dodge during hold, fires OmniRoll with exact 360-degree vector on release!
        for _ in 0..6 {
            let out = input.step_tick(DodgeInputSample {
                shared_dodge_sprint_held: true,
                dedicated_dodge_held: false,
                locked_on: false,
                move_input: free_vec,
            });
            assert!(out.dodge_triggered.is_none());
            assert!(!out.sprinting);
            assert!(out.holding_tap_candidate);
        }
        let release_out = input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: false,
            dedicated_dodge_held: false,
            locked_on: false,
            move_input: free_vec,
        });
        let cmd = release_out
            .dodge_triggered
            .expect("tap-on-release should fire dodge");
        assert_eq!(cmd.style, DodgeStyle::OmniRoll);
        assert_eq!(cmd.quantized_octant, None);
        assert!((cmd.direction[0] - 0.6).abs() < 1e-9);
        assert!((cmd.direction[1] - 0.8).abs() < 1e-9);

        // 2. Hold past tap_threshold_ticks (12 ticks > 11) enters sprint and suppresses dodge on release.
        for t in 1..=12 {
            let out = input.step_tick(DodgeInputSample {
                shared_dodge_sprint_held: true,
                dedicated_dodge_held: false,
                locked_on: false,
                move_input: [0.0, 1.0],
            });
            assert!(out.dodge_triggered.is_none());
            assert_eq!(out.sprinting, t > 11);
        }
        let sprint_release = input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: false,
            dedicated_dodge_held: false,
            locked_on: false,
            move_input: [0.0, 1.0],
        });
        assert!(sprint_release.dodge_triggered.is_none());
        assert!(!sprint_release.sprinting);

        // 3. Dedicated instant-dodge button fires immediately on press and quantizes 8-way when Z-targeted!
        let locked_instant = input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: false,
            dedicated_dodge_held: true,
            locked_on: true,
            move_input: [0.6, 0.8], // 36.87 deg clockwise from forward -> octant 1 (Forward-Right 45 deg)
        });
        let q_cmd = locked_instant
            .dodge_triggered
            .expect("dedicated dodge should fire immediately on press");
        assert_eq!(q_cmd.style, DodgeStyle::Locked8WayQuickstep);
        assert_eq!(q_cmd.quantized_octant, Some(1));
        assert!((q_cmd.direction[0] - FRAC_1_SQRT_2).abs() < 1e-9);
        assert!((q_cmd.direction[1] - FRAC_1_SQRT_2).abs() < 1e-9);

        // Holding dedicated dodge across another tick must NOT re-trigger until released and pressed again.
        let held_repeat = input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: false,
            dedicated_dodge_held: true,
            locked_on: true,
            move_input: [-1.0, 0.0],
        });
        assert!(held_repeat.dodge_triggered.is_none());
        let _ = input.step_tick(DodgeInputSample::default());

        // Check left cardinal & back-left diagonal 8-way quantization + NaN sanitization.
        let left = input.resolve_dodge_command(true, [-0.95, 0.15]);
        assert_eq!(left.quantized_octant, Some(6));
        assert!((left.direction[0] - (-1.0)).abs() < 1e-9);
        assert!(left.direction[1].abs() < 1e-9);

        let nan_safe = input.resolve_dodge_command(false, [f64::NAN, 1.0]);
        assert!((nan_safe.direction[0] - 0.0).abs() < 1e-9);
        assert!((nan_safe.direction[1] - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn dmc5_enemy_step_jump_cancel_and_air_hang_gravity_cut() {
        let mut asc = AbilitySystemComponent::default();
        asc.grant_ability(crate::GameplayAbilitySpec {
            id: "helm_breaker".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Melee.Aerial"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 0,
            cooldown_tags: GameplayTagContainer::new(),
            costs: vec![],
            frame_data: crate::AbilityFrameData {
                startup_ticks: 3,
                active_ticks: 6,
                recovery_ticks: 20,
                iframe_window: None,
                cancel_after_tick: Some(25),
                hitstop_ticks: 3,
            },
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: std::collections::BTreeMap::new(),
        });

        let mut enemy_step = EnemyStep::new(2, 10.5, 6);
        let mut air_hang = AirHangState::new(0.15, 12);
        air_hang.set_airborne(true);
        assert!((air_hang.gravity_scale() - 1.0).abs() < 1e-9);

        // Start aerial combo, spend double-jump and air-dash, and advance into un-cancelable recovery (tick 10 < 25).
        assert!(enemy_step.consume_double_jump());
        assert!(enemy_step.consume_air_dash());
        assert!(!enemy_step.double_jump_available);
        assert!(!enemy_step.air_dash_available);
        enemy_step.air_combo_count = 3;

        asc.try_activate("helm_breaker").unwrap();
        for _ in 0..10 {
            asc.step_tick();
        }
        assert!(asc.running_ability.is_some());

        // Aerial melee hit triggers 0.15x gravity hang for 12 ticks!
        air_hang.on_air_melee_hit();
        assert!((air_hang.gravity_scale() - 0.15).abs() < 1e-9);
        assert!((air_hang.effective_gravity(20.0) - 3.0).abs() < 1e-9);
        for _ in 0..11 {
            air_hang.step_tick();
            assert!((air_hang.gravity_scale() - 0.15).abs() < 1e-9);
        }
        air_hang.step_tick();
        assert!((air_hang.gravity_scale() - 1.0).abs() < 1e-9);

        // Enemy-step without hurtbox overlap does nothing.
        assert!(!enemy_step.overlaps_enemy_hurtbox([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], 1.0));
        assert!(enemy_step.try_enemy_step(false, Some(&mut asc)).is_none());
        assert!(asc.running_ability.is_some());

        // Overlapping hurtbox jump-cancels recovery immediately, resets air-dash/double-jump, and grants 6 i-frames.
        assert!(enemy_step.overlaps_enemy_hurtbox([0.0, 1.0, 0.0], [0.5, 1.0, 0.0], 1.0));
        let step1 = enemy_step.try_enemy_step(true, Some(&mut asc)).unwrap();
        assert_eq!(step1.step_count, 1);
        assert_eq!(step1.remaining_chain, 1);
        assert_eq!(step1.canceled_ability_id.as_deref(), Some("helm_breaker"));
        assert!((step1.bounce_velocity_y - 10.5).abs() < 1e-9);
        assert!(asc.running_ability.is_none());
        assert!(enemy_step.double_jump_available);
        assert!(enemy_step.air_dash_available);
        assert_eq!(enemy_step.air_combo_count, 0);
        assert!(
            asc.effective_tags()
                .has_tag(&crate::GameplayTag::new("State.Invulnerable"))
        );

        for _ in 0..6 {
            asc.step_tick();
        }
        assert!(
            !asc.effective_tags()
                .has_tag(&crate::GameplayTag::new("State.Invulnerable"))
        );

        // Second step succeeds (max_chain = 2), third step in same airtime is blocked until grounded!
        assert!(enemy_step.try_enemy_step(true, Some(&mut asc)).is_some());
        assert!(enemy_step.try_enemy_step(true, Some(&mut asc)).is_none());

        enemy_step.on_grounded();
        assert_eq!(enemy_step.step_count, 0);
        assert!(enemy_step.try_enemy_step(true, Some(&mut asc)).is_some());
    }

    #[test]
    fn monster_hunter_sharpness_bounce_minds_eye_and_asymmetric_hitlag() {
        // Verify all 7 canonical SharpnessTier multipliers.
        let expected_tiers = [
            (SharpnessTier::Red, 0.50),
            (SharpnessTier::Orange, 0.75),
            (SharpnessTier::Yellow, 1.00),
            (SharpnessTier::Green, 1.05),
            (SharpnessTier::Blue, 1.20),
            (SharpnessTier::White, 1.32),
            (SharpnessTier::Purple, 1.39),
        ];
        for (tier, mult) in expected_tiers {
            assert!((tier.raw_multiplier() - mult).abs() < 1e-9);
        }

        // 1. Clean hit on a meaty weakspot (Purple 1.39 * hz 0.65 >= 0.25) vs non-weakspot (0.28).
        let mut weapon = SharpnessAndHitlag::new(SharpnessTier::Purple, 10, 20);
        let weakspot_hit = weapon.evaluate_hit(200.0, 1.20, 0.65, false);
        assert_eq!(
            weakspot_hit.outcome,
            HitOutcome::CleanHit { is_weakspot: true }
        );
        // MV * Sharpness * Hitzone = 1.20 * 1.39 * 0.65 = 1.0842 -> 216.84 damage.
        assert!((weakspot_hit.damage_multiplier - (1.20 * 1.39 * 0.65)).abs() < 1e-9);
        assert!((weakspot_hit.final_damage - (200.0 * 1.20 * 1.39 * 0.65)).abs() < 1e-9);
        assert_eq!(weakspot_hit.sharpness_units_lost, 1);
        assert_eq!(weapon.units_remaining, 9);

        let hard_hit = weapon.evaluate_hit(200.0, 1.20, 0.28, false);
        assert_eq!(
            hard_hit.outcome,
            HitOutcome::CleanHit { is_weakspot: false }
        );
        // Asymmetric hitlag: meaty weakspot produces noticeably larger freeze on both sides,
        // and attacker freeze differs from defender freeze.
        assert!(weakspot_hit.attacker_hitlag_ticks > hard_hit.attacker_hitlag_ticks);
        assert!(weakspot_hit.defender_hitlag_ticks > hard_hit.defender_hitlag_ticks);
        assert!(weakspot_hit.attacker_hitlag_ticks > weakspot_hit.defender_hitlag_ticks);

        // 2. Deflection bounce check: Yellow (1.00) * 0.20 = 0.20 < 0.25 -> HitOutcome::Bounced
        // with double sharpness loss (2 units), triggering tier drop from Yellow -> Orange!
        let mut dull = SharpnessAndHitlag::new(SharpnessTier::Yellow, 2, 15);
        let bounced = dull.evaluate_hit(100.0, 0.50, 0.20, false);
        assert_eq!(
            bounced.outcome,
            HitOutcome::Bounced {
                bounce_recovery_ticks: dull.bounce_recovery_ticks
            }
        );
        assert_eq!(bounced.sharpness_units_lost, 2);
        assert_eq!(bounced.sharpness_before, SharpnessTier::Yellow);
        assert_eq!(bounced.sharpness_after, SharpnessTier::Orange);
        assert_eq!(dull.units_remaining, 15);
        assert_eq!(bounced.attacker_hitlag_ticks, 2);
        assert_eq!(bounced.defender_hitlag_ticks, 0);

        // 3. Mind's Eye prevents bouncing on the exact same hard 0.20 hitzone with single sharpness loss!
        let minds_eye = dull.evaluate_hit(100.0, 0.50, 0.20, true);
        assert_eq!(
            minds_eye.outcome,
            HitOutcome::CleanHit { is_weakspot: false }
        );
        assert_eq!(minds_eye.sharpness_units_lost, 1);
        assert_eq!(minds_eye.bounce_recovery_ticks, 0);
        assert_eq!(dull.units_remaining, 14);
    }

    #[test]
    fn action_combat_edge_boundaries_and_duel_state_tick_integration() {
        // 1. Exact tap_threshold_ticks boundary (11 held ticks fires dodge on release),
        //    plus dedicated-dodge suppressing tap-on-release while shared button is held.
        let mut dodge_input = DodgeSprintInput::new(11);
        for _ in 0..11 {
            let out = dodge_input.step_tick(DodgeInputSample {
                shared_dodge_sprint_held: true,
                dedicated_dodge_held: false,
                locked_on: true,
                move_input: [0.0, -1.0],
            });
            assert!(!out.sprinting);
            assert!(out.dodge_triggered.is_none());
        }
        let boundary_release = dodge_input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: false,
            dedicated_dodge_held: false,
            locked_on: true,
            move_input: [0.0, -1.0],
        });
        let boundary_cmd = boundary_release
            .dodge_triggered
            .expect("release at exact tap_threshold_ticks must fire dodge");
        assert_eq!(boundary_cmd.style, DodgeStyle::Locked8WayQuickstep);
        assert_eq!(boundary_cmd.quantized_octant, Some(4));

        // Dedicated dodge while holding shared button fires once and suppresses release ghost-dodge.
        let both_pressed = dodge_input.step_tick(DodgeInputSample {
            shared_dodge_sprint_held: true,
            dedicated_dodge_held: true,
            locked_on: false,
            move_input: [1.0, 0.0],
        });
        assert!(both_pressed.dodge_triggered.is_some());
        let shared_released = dodge_input.step_tick(DodgeInputSample::default());
        assert!(shared_released.dodge_triggered.is_none());

        // 2. Sharpness degradation saturates cleanly at Red with 0 units.
        let mut saturating = SharpnessAndHitlag::new(SharpnessTier::Orange, 1, 2);
        let bounce_drop = saturating.evaluate_hit(100.0, 0.5, 0.2, false);
        assert_eq!(bounce_drop.sharpness_after, SharpnessTier::Red);
        assert_eq!(saturating.units_remaining, 1);
        let _ = saturating.evaluate_hit(100.0, 0.5, 0.2, false);
        assert_eq!(saturating.tier, SharpnessTier::Red);
        assert_eq!(saturating.units_remaining, 0);
        assert_eq!(SharpnessTier::Red.degrade(), SharpnessTier::Red);
        assert_eq!(SharpnessTier::Purple.upgrade(), SharpnessTier::Purple);

        // 3. DuelState::step_tick advances poise delayed regen and air-hang timers deterministically.
        let mut duel = DuelState {
            poise: PoiseAndHyperarmor::new(50.0, 2, 10.0),
            ..DuelState::default()
        };
        let _ = duel.poise.receive_poise_damage(20.0, 0);
        assert!((duel.poise.current - 30.0).abs() < 1e-9);
        duel.air_hang.set_airborne(true);
        duel.air_hang.trigger_hang(2);
        assert!((duel.air_hang.gravity_scale() - 0.15).abs() < 1e-9);

        duel.step_tick();
        assert!((duel.poise.current - 30.0).abs() < 1e-9);
        assert!((duel.air_hang.gravity_scale() - 0.15).abs() < 1e-9);

        duel.step_tick();
        assert!((duel.poise.current - 40.0).abs() < 1e-9);
        assert!((duel.air_hang.gravity_scale() - 1.0).abs() < 1e-9);
    }
}
