//! Deterministic JRPG Party & Conditional Turn-Based (CTB) Combat (`foreplay-rpg::turn_combat`).
//!
//! Synthesizes `JRPGTemplate` (`AC_jRPG_BattleManager`, `E_jRPG_FormationType`) with
//! deterministic FFX-style CTB timeline prediction, Press-Turn elemental affinities,
//! front/back row melee mitigation, and Overdrive/Limit gauges.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

/// Elemental damage and affinity channels for JRPG combat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Element {
    Physical,
    Fire,
    Ice,
    Lightning,
    Wind,
    Earth,
    Water,
    Light,
    Dark,
    Almighty,
}

/// Target resistance/weakness response to an [`Element`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ElementalAffinity {
    /// Deals `1.5x` damage and grants an extra press-turn / bonus action.
    Weak,
    /// Deals `1.0x` damage with no turn bonus.
    Neutral,
    /// Deals `0.5x` damage.
    Resist,
    /// Deals `0.0x` damage (negated).
    Null,
    /// Converts incoming damage into healing (`1.0x` heal, `0.0` damage).
    Absorb,
}

impl ElementalAffinity {
    /// Damage multiplier associated with this affinity (`0.0` for `Null` and `Absorb`).
    #[must_use]
    pub const fn damage_multiplier(self) -> f64 {
        match self {
            Self::Weak => 1.5,
            Self::Neutral => 1.0,
            Self::Resist => 0.5,
            Self::Null | Self::Absorb => 0.0,
        }
    }

    /// Whether hitting this affinity grants an extra bonus turn.
    #[must_use]
    pub const fn grants_bonus_turn(self) -> bool {
        matches!(self, Self::Weak)
    }

    /// Whether hitting this affinity converts damage into healing.
    #[must_use]
    pub const fn is_absorb(self) -> bool {
        matches!(self, Self::Absorb)
    }
}

/// Resolved damage/heal outcome after evaluating an [`ElementalAffinityMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffinityResolution {
    pub element: Element,
    pub affinity: ElementalAffinity,
    pub damage_multiplier: f64,
    pub damage_dealt: f64,
    pub heal_amount: f64,
    pub grants_bonus_turn: bool,
}

/// Deterministic per-actor elemental affinity lookup table.
///
/// Unspecified elements default to [`ElementalAffinity::Neutral`].
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElementalAffinityMatrix {
    pub affinities: BTreeMap<Element, ElementalAffinity>,
}

impl ElementalAffinityMatrix {
    /// Creates an affinity matrix where all elements default to [`ElementalAffinity::Neutral`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder helper to set an elemental affinity.
    #[must_use]
    pub fn with_affinity(mut self, element: Element, affinity: ElementalAffinity) -> Self {
        self.set(element, affinity);
        self
    }

    /// Sets the affinity for `element`.
    pub fn set(&mut self, element: Element, affinity: ElementalAffinity) {
        if affinity == ElementalAffinity::Neutral {
            self.affinities.remove(&element);
        } else {
            self.affinities.insert(element, affinity);
        }
    }

    /// Returns the affinity for `element` (`Neutral` if not overridden).
    #[must_use]
    pub fn get(&self, element: Element) -> ElementalAffinity {
        self.affinities
            .get(&element)
            .copied()
            .unwrap_or(ElementalAffinity::Neutral)
    }

    /// Evaluates `base_damage` against `element`, clamping negative inputs to `0.0`.
    #[must_use]
    pub fn resolve_damage(&self, element: Element, base_damage: f64) -> AffinityResolution {
        let base = if base_damage.is_finite() {
            base_damage.max(0.0)
        } else {
            0.0
        };
        let affinity = self.get(element);
        let mult = affinity.damage_multiplier();

        match affinity {
            ElementalAffinity::Absorb => AffinityResolution {
                element,
                affinity,
                damage_multiplier: 0.0,
                damage_dealt: 0.0,
                heal_amount: base,
                grants_bonus_turn: false,
            },
            _ => AffinityResolution {
                element,
                affinity,
                damage_multiplier: mult,
                damage_dealt: base * mult,
                heal_amount: 0.0,
                grants_bonus_turn: affinity.grants_bonus_turn(),
            },
        }
    }
}

/// Party formation row affecting melee vs. ranged/magic engagement.
#[derive(
    Component,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
)]
pub enum PartyRow {
    /// Frontline: deals `1.0x` melee and takes `1.0x` melee damage.
    #[default]
    Front,
    /// Backline: deals `0.5x` melee and takes `0.5x` melee damage; `1.0x` magic/ranged.
    Back,
}

/// Attack delivery classification used for [`PartyRow`] mitigation rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AttackKind {
    Melee,
    Ranged,
    Magic,
}

impl PartyRow {
    /// Outgoing damage multiplier when attacking from this row.
    #[must_use]
    pub const fn outgoing_multiplier(self, kind: AttackKind) -> f64 {
        match (self, kind) {
            (Self::Back, AttackKind::Melee) => 0.5,
            _ => 1.0,
        }
    }

    /// Incoming damage multiplier when defending in this row.
    #[must_use]
    pub const fn incoming_multiplier(self, kind: AttackKind) -> f64 {
        match (self, kind) {
            (Self::Back, AttackKind::Melee) => 0.5,
            _ => 1.0,
        }
    }

    /// Computes final damage accounting for both attacker and defender rows.
    #[must_use]
    pub fn apply_damage_modifiers(
        attacker_row: Self,
        defender_row: Self,
        kind: AttackKind,
        base_damage: f64,
    ) -> f64 {
        if !base_damage.is_finite() || base_damage <= 0.0 {
            return 0.0;
        }
        base_damage
            * attacker_row.outgoing_multiplier(kind)
            * defender_row.incoming_multiplier(kind)
    }
}

/// Combat side used for deterministic party/enemy grouping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CombatTeam {
    Party,
    Enemy,
}

/// Overdrive / Limit Break gauge (`0.0..=max`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverdriveGauge {
    pub current: f64,
    pub max: f64,
}

impl Default for OverdriveGauge {
    fn default() -> Self {
        Self::new(100.0)
    }
}

impl OverdriveGauge {
    /// Creates an empty Overdrive gauge with the given cap (clamped to `>= 1.0`).
    #[must_use]
    pub fn new(max: f64) -> Self {
        let cap = if max.is_finite() { max.max(1.0) } else { 100.0 };
        Self {
            current: 0.0,
            max: cap,
        }
    }

    /// Adds `amount` charge (clamped to `0.0..=max`) and returns the updated value.
    pub fn charge(&mut self, amount: f64) -> f64 {
        if amount.is_finite() && amount > 0.0 {
            self.current = (self.current + amount).clamp(0.0, self.max);
        }
        self.current
    }

    /// Normalized fill ratio in `0.0..=1.0`.
    #[must_use]
    pub fn ratio(&self) -> f64 {
        (self.current / self.max.max(1.0)).clamp(0.0, 1.0)
    }

    /// Returns `true` when the gauge is full and ready to unleash an Overdrive/Limit skill.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.current >= self.max - 1e-9
    }

    /// Consumes the full Overdrive gauge if ready, resetting it to `0.0`.
    pub fn try_consume(&mut self) -> bool {
        if self.is_ready() {
            self.current = 0.0;
            true
        } else {
            false
        }
    }
}

/// Per-combatant state tracked inside [`CtbTurnTimeline`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatantTurnState {
    pub id: String,
    pub team: CombatTeam,
    pub agility: f64,
    pub row: PartyRow,
    pub next_turn_tick: f64,
    pub speed_multiplier: f64,
    pub bonus_turns: u32,
    pub alive: bool,
    pub overdrive: OverdriveGauge,
    pub insertion_order: u64,
}

impl CombatantTurnState {
    /// Effective agility including Haste/Slow multiplier (`>= 0.1`).
    #[must_use]
    pub fn effective_agility(&self) -> f64 {
        (self.agility.max(1.0) * self.speed_multiplier.clamp(0.1, 10.0)).max(0.1)
    }

    /// Computes tick recovery delta for a given `action_cost` (`1.0` = standard turn).
    #[must_use]
    pub fn recovery_ticks(&self, base_tick_pool: f64, action_cost: f64) -> f64 {
        let cost = if action_cost.is_finite() {
            action_cost.max(0.05)
        } else {
            1.0
        };
        (base_tick_pool.max(1.0) * cost) / self.effective_agility()
    }
}

/// Entry produced by [`CtbTurnTimeline::predict_turns`] and [`CtbTurnTimeline::preview_with_action`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PredictedTurn {
    pub actor_id: String,
    pub team: CombatTeam,
    pub turn_tick: f64,
    pub is_bonus_turn: bool,
}

/// Speed/agility-weighted Conditional Turn-Based (CTB) initiative timeline.
///
/// Features:
/// - Deterministic turn ordering and `N`-turn lookahead prediction
/// - Action-cost previewing (`0.5` quick hit vs. `1.5` heavy skill)
/// - Delay, advance, and Haste/Slow turn shifts
/// - Press-turn bonus actions triggered on [`ElementalAffinity::Weak`]
/// - Overdrive / Limit gauge management
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CtbTurnTimeline {
    pub base_tick_pool: f64,
    pub current_tick: f64,
    pub combatants: Vec<CombatantTurnState>,
    next_insertion_order: u64,
}

impl Default for CtbTurnTimeline {
    fn default() -> Self {
        Self::new(100.0)
    }
}

impl CtbTurnTimeline {
    /// Creates an empty CTB timeline with `base_tick_pool` (standard `100.0`).
    #[must_use]
    pub fn new(base_tick_pool: f64) -> Self {
        let pool = if base_tick_pool.is_finite() {
            base_tick_pool.max(1.0)
        } else {
            100.0
        };
        Self {
            base_tick_pool: pool,
            current_tick: 0.0,
            combatants: Vec::new(),
            next_insertion_order: 0,
        }
    }

    /// Registers a combatant with an initial agility-weighted turn tick (`base_tick_pool / agility`).
    pub fn add_combatant(
        &mut self,
        id: impl Into<String>,
        team: CombatTeam,
        agility: f64,
        row: PartyRow,
    ) {
        let id = id.into();
        self.combatants.retain(|c| c.id != id);
        let agi = if agility.is_finite() {
            agility.max(1.0)
        } else {
            1.0
        };
        let initial_tick = self.current_tick + (self.base_tick_pool / agi);
        let order = self.next_insertion_order;
        self.next_insertion_order += 1;

        self.combatants.push(CombatantTurnState {
            id,
            team,
            agility: agi,
            row,
            next_turn_tick: initial_tick,
            speed_multiplier: 1.0,
            bonus_turns: 0,
            alive: true,
            overdrive: OverdriveGauge::default(),
            insertion_order: order,
        });
    }

    /// Looks up an immutable combatant state by `actor_id`.
    #[must_use]
    pub fn get(&self, actor_id: &str) -> Option<&CombatantTurnState> {
        self.combatants.iter().find(|c| c.id == actor_id)
    }

    /// Looks up a mutable combatant state by `actor_id`.
    pub fn get_mut(&mut self, actor_id: &str) -> Option<&mut CombatantTurnState> {
        self.combatants.iter_mut().find(|c| c.id == actor_id)
    }

    /// Updates a combatant's alive state (dead combatants are excluded from turn scheduling).
    pub fn set_alive(&mut self, actor_id: &str, alive: bool) -> bool {
        if let Some(c) = self.get_mut(actor_id) {
            c.alive = alive;
            if !alive {
                c.bonus_turns = 0;
            }
            true
        } else {
            false
        }
    }

    fn compare_turn_priority(a: &CombatantTurnState, b: &CombatantTurnState) -> Ordering {
        // Bonus turns execute immediately before regular tick-ordered turns.
        let a_bonus = a.bonus_turns > 0;
        let b_bonus = b.bonus_turns > 0;
        match (a_bonus, b_bonus) {
            (true, false) => return Ordering::Less,
            (false, true) => return Ordering::Greater,
            _ => {}
        }

        // Smaller next_turn_tick acts sooner; tie-break deterministically by insertion_order then id.
        let tick_diff = a.next_turn_tick - b.next_turn_tick;
        if tick_diff.abs() > 1e-9 {
            return if tick_diff < 0.0 {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }

        a.insertion_order
            .cmp(&b.insertion_order)
            .then_with(|| a.id.cmp(&b.id))
    }

    fn next_index(&self) -> Option<usize> {
        self.combatants
            .iter()
            .enumerate()
            .filter(|(_, c)| c.alive)
            .min_by(|(_, a), (_, b)| Self::compare_turn_priority(a, b))
            .map(|(idx, _)| idx)
    }

    /// Returns the combatant scheduled to act next without advancing the timeline.
    #[must_use]
    pub fn peek_next_actor(&self) -> Option<&CombatantTurnState> {
        self.next_index().map(|idx| &self.combatants[idx])
    }

    /// Commits the current active actor's turn using `action_cost` (`1.0` = standard turn).
    ///
    /// If the actor holds a bonus turn (from hitting an elemental weakness), one bonus turn
    /// is consumed without advancing their main CTB recovery clock.
    pub fn commit_current_turn(&mut self, action_cost: f64) -> Option<String> {
        let idx = self.next_index()?;
        let actor_id = self.combatants[idx].id.clone();

        if self.combatants[idx].bonus_turns > 0 {
            self.combatants[idx].bonus_turns -= 1;
        } else {
            let turn_tick = self.combatants[idx].next_turn_tick;
            if turn_tick > self.current_tick {
                self.current_tick = turn_tick;
            }
            let delta = self.combatants[idx].recovery_ticks(self.base_tick_pool, action_cost);
            self.combatants[idx].next_turn_tick = self.current_tick + delta;
        }

        Some(actor_id)
    }

    /// Non-mutating deterministic prediction of the upcoming `count` turns.
    #[must_use]
    pub fn predict_turns(&self, count: usize) -> Vec<PredictedTurn> {
        let mut sim = self.clone();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let Some(idx) = sim.next_index() else {
                break;
            };
            let is_bonus_turn = sim.combatants[idx].bonus_turns > 0;
            let turn_tick = if is_bonus_turn {
                sim.current_tick
            } else {
                sim.combatants[idx].next_turn_tick.max(sim.current_tick)
            };
            let actor_id = sim.combatants[idx].id.clone();
            let team = sim.combatants[idx].team;
            sim.commit_current_turn(1.0);
            out.push(PredictedTurn {
                actor_id,
                team,
                turn_tick,
                is_bonus_turn,
            });
        }
        out
    }

    /// Previews the upcoming `count` turns if `actor_id` immediately commits an action
    /// of weight `action_cost` on their next turn (classic CTB skill preview).
    #[must_use]
    pub fn preview_with_action(
        &self,
        actor_id: &str,
        action_cost: f64,
        count: usize,
    ) -> Vec<PredictedTurn> {
        let mut sim = self.clone();
        let mut out = Vec::with_capacity(count);
        let mut applied_custom = false;

        for _ in 0..count {
            let Some(idx) = sim.next_index() else {
                break;
            };
            let is_bonus_turn = sim.combatants[idx].bonus_turns > 0;
            let turn_tick = if is_bonus_turn {
                sim.current_tick
            } else {
                sim.combatants[idx].next_turn_tick.max(sim.current_tick)
            };
            let current_id = sim.combatants[idx].id.clone();
            let team = sim.combatants[idx].team;

            let cost = if !applied_custom && current_id == actor_id && !is_bonus_turn {
                applied_custom = true;
                action_cost
            } else {
                1.0
            };
            sim.commit_current_turn(cost);
            out.push(PredictedTurn {
                actor_id: current_id,
                team,
                turn_tick,
                is_bonus_turn,
            });
        }

        out
    }

    /// Pushes `actor_id`'s next turn later by `delay_ticks` (e.g. Delay Strike / Stagger).
    pub fn apply_delay(&mut self, actor_id: &str, delay_ticks: f64) -> bool {
        if !delay_ticks.is_finite() || delay_ticks < 0.0 {
            return false;
        }
        if let Some(c) = self.get_mut(actor_id) {
            c.next_turn_tick += delay_ticks;
            true
        } else {
            false
        }
    }

    /// Pulls `actor_id`'s next turn earlier by `advance_ticks` (clamped to `current_tick`).
    pub fn apply_advance(&mut self, actor_id: &str, advance_ticks: f64) -> bool {
        if !advance_ticks.is_finite() || advance_ticks < 0.0 {
            return false;
        }
        let floor_tick = self.current_tick;
        if let Some(c) = self.get_mut(actor_id) {
            c.next_turn_tick = (c.next_turn_tick - advance_ticks).max(floor_tick);
            true
        } else {
            false
        }
    }

    /// Applies a speed multiplier (`> 1.0` for Haste, `< 1.0` for Slow), scaling any
    /// remaining wait time proportionally.
    pub fn apply_haste(&mut self, actor_id: &str, speed_multiplier: f64) -> bool {
        if !speed_multiplier.is_finite() || speed_multiplier <= 0.0 {
            return false;
        }
        let clamped_new = speed_multiplier.clamp(0.1, 10.0);
        let now = self.current_tick;
        if let Some(c) = self.get_mut(actor_id) {
            let old_mult = c.speed_multiplier.clamp(0.1, 10.0);
            let remaining = (c.next_turn_tick - now).max(0.0);
            let scaled_remaining = remaining * (old_mult / clamped_new);
            c.speed_multiplier = clamped_new;
            c.next_turn_tick = now + scaled_remaining;
            true
        } else {
            false
        }
    }

    /// Grants `count` immediate bonus press-turns to `actor_id` (e.g. on `ElementalAffinity::Weak`).
    pub fn grant_bonus_turn(&mut self, actor_id: &str, count: u32) -> bool {
        if let Some(c) = self.get_mut(actor_id) {
            if !c.alive {
                return false;
            }
            c.bonus_turns = c.bonus_turns.saturating_add(count);
            true
        } else {
            false
        }
    }

    /// Charges `actor_id`'s Overdrive/Limit gauge by `amount`.
    pub fn charge_overdrive(&mut self, actor_id: &str, amount: f64) -> Option<f64> {
        self.get_mut(actor_id).map(|c| c.overdrive.charge(amount))
    }

    /// Attempts to consume `actor_id`'s full Overdrive/Limit gauge.
    pub fn try_consume_overdrive(&mut self, actor_id: &str) -> bool {
        self.get_mut(actor_id)
            .is_some_and(|c| c.overdrive.try_consume())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elemental_affinity_matrix_evaluates_all_tiers() {
        let matrix = ElementalAffinityMatrix::new()
            .with_affinity(Element::Fire, ElementalAffinity::Weak)
            .with_affinity(Element::Ice, ElementalAffinity::Resist)
            .with_affinity(Element::Dark, ElementalAffinity::Null)
            .with_affinity(Element::Lightning, ElementalAffinity::Absorb);

        let weak = matrix.resolve_damage(Element::Fire, 100.0);
        assert_eq!(weak.affinity, ElementalAffinity::Weak);
        assert!((weak.damage_dealt - 150.0).abs() < 1e-9);
        assert_eq!(weak.heal_amount, 0.0);
        assert!(weak.grants_bonus_turn);

        let neutral = matrix.resolve_damage(Element::Wind, 100.0);
        assert_eq!(neutral.affinity, ElementalAffinity::Neutral);
        assert!((neutral.damage_dealt - 100.0).abs() < 1e-9);
        assert!(!neutral.grants_bonus_turn);

        let resist = matrix.resolve_damage(Element::Ice, 100.0);
        assert_eq!(resist.affinity, ElementalAffinity::Resist);
        assert!((resist.damage_dealt - 50.0).abs() < 1e-9);
        assert!(!resist.grants_bonus_turn);

        let nulled = matrix.resolve_damage(Element::Dark, 100.0);
        assert_eq!(nulled.affinity, ElementalAffinity::Null);
        assert_eq!(nulled.damage_dealt, 0.0);
        assert_eq!(nulled.heal_amount, 0.0);

        let absorbed = matrix.resolve_damage(Element::Lightning, 80.0);
        assert_eq!(absorbed.affinity, ElementalAffinity::Absorb);
        assert_eq!(absorbed.damage_dealt, 0.0);
        assert!((absorbed.heal_amount - 80.0).abs() < 1e-9);
        assert!(!absorbed.grants_bonus_turn);
    }

    #[test]
    fn party_row_mitigates_melee_and_preserves_magic_and_ranged() {
        // Front vs Front melee -> 1.0x
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Front,
                PartyRow::Front,
                AttackKind::Melee,
                100.0
            ) - 100.0)
                .abs()
                < 1e-9
        );
        // Back attacker melee vs Front target -> 0.5x
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Back,
                PartyRow::Front,
                AttackKind::Melee,
                100.0
            ) - 50.0)
                .abs()
                < 1e-9
        );
        // Front attacker melee vs Back target -> 0.5x
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Front,
                PartyRow::Back,
                AttackKind::Melee,
                100.0
            ) - 50.0)
                .abs()
                < 1e-9
        );
        // Back vs Back melee -> 0.25x
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Back,
                PartyRow::Back,
                AttackKind::Melee,
                100.0
            ) - 25.0)
                .abs()
                < 1e-9
        );
        // Magic & Ranged remain 1.0x regardless of row
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Back,
                PartyRow::Back,
                AttackKind::Magic,
                100.0
            ) - 100.0)
                .abs()
                < 1e-9
        );
        assert!(
            (PartyRow::apply_damage_modifiers(
                PartyRow::Back,
                PartyRow::Back,
                AttackKind::Ranged,
                100.0
            ) - 100.0)
                .abs()
                < 1e-9
        );
    }

    #[test]
    fn ctb_timeline_predicts_deterministically_and_handles_haste_delay_and_bonus_turns() {
        let mut ctb = CtbTurnTimeline::new(100.0);
        ctb.add_combatant("kira", CombatTeam::Party, 50.0, PartyRow::Front); // tick 2.0
        ctb.add_combatant("argon", CombatTeam::Party, 25.0, PartyRow::Front); // tick 4.0
        ctb.add_combatant("demon", CombatTeam::Enemy, 20.0, PartyRow::Front); // tick 5.0

        // Fast actor (kira: 2.0, 4.0, 6.0, 8.0...) acts twice before argon (4.0) and demon (5.0).
        let predicted = ctb.predict_turns(6);
        let order: Vec<&str> = predicted.iter().map(|t| t.actor_id.as_str()).collect();
        assert_eq!(
            order,
            vec!["kira", "kira", "argon", "demon", "kira", "kira"]
        );

        // Re-running predict_turns must be deterministic & non-mutating.
        assert_eq!(predicted, ctb.predict_turns(6));

        // Previewing a heavy skill (action_cost = 2.5 -> +5.0 ticks, next tick = 7.0) pushes kira behind argon & demon.
        let heavy_preview = ctb.preview_with_action("kira", 2.5, 4);
        let heavy_order: Vec<&str> = heavy_preview.iter().map(|t| t.actor_id.as_str()).collect();
        assert_eq!(heavy_order, vec!["kira", "argon", "demon", "kira"]);

        // Execute kira's turn and hit an elemental weakness -> grants bonus press-turn immediately.
        let active = ctb.commit_current_turn(1.0).unwrap();
        assert_eq!(active, "kira");
        assert!(ctb.grant_bonus_turn("kira", 1));
        assert_eq!(ctb.peek_next_actor().unwrap().id, "kira");
        assert_eq!(ctb.commit_current_turn(1.0).as_deref(), Some("kira"));

        // Delay argon past demon, and apply Haste (2.0x) to demon.
        assert!(ctb.apply_delay("argon", 6.0)); // argon now at 10.0
        assert!(ctb.apply_haste("demon", 2.0)); // demon now at 2.0 + (5.0 - 2.0)/2 = 3.5
        let shifted = ctb.predict_turns(3);
        assert_eq!(shifted[0].actor_id, "demon");

        // Dead actors are skipped.
        assert!(ctb.set_alive("demon", false));
        assert_ne!(ctb.peek_next_actor().unwrap().id, "demon");
    }

    #[test]
    fn overdrive_gauge_charges_and_consumes_cleanly() {
        let mut ctb = CtbTurnTimeline::new(100.0);
        ctb.add_combatant("mark", CombatTeam::Party, 30.0, PartyRow::Back);

        assert!(!ctb.try_consume_overdrive("mark"));
        ctb.charge_overdrive("mark", 60.0);
        assert!(!ctb.try_consume_overdrive("mark"));
        ctb.charge_overdrive("mark", 55.0);
        assert!(ctb.get("mark").unwrap().overdrive.is_ready());
        assert!(ctb.try_consume_overdrive("mark"));
        assert_eq!(ctb.get("mark").unwrap().overdrive.current, 0.0);

        // Deterministic JSON serialization round-trip.
        let json = serde_json::to_string(&ctb).unwrap();
        let restored: CtbTurnTimeline = serde_json::from_str(&json).unwrap();
        assert_eq!(ctb, restored);
    }
}
