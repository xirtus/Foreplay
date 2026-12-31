//! Headless, deterministic Hyper Combat, Defense, and Weapon Attachment simulation.
//!
//! Schema-first Rust port of Domain 3 rows 13, 14, and 16 from `HYPER_SPEC.md`:
//! - **CombatSystem (Row 13):** `CombatAttributes`, `WeaponSpec`, `AttackWindow` (120 Hz
//!   windup/active/recovery ticks), `WeaponCombatState`, and deterministic hit resolution
//!   (Mirrors `F_Equipment`, `F_CombatAttributes_Ranged`, `F_Melee_Combo_Instance`,
//!   `E_FireMode`, `E_Melee_Attack_Types`).
//! - **DefenseSystem (Row 14):** `DefenseAttributes` (`F_CombatAttributes_Defend`),
//!   `DefenseState`, and `resolve_incoming_hit` covering full block, perfect parry
//!   (reflect + stagger + reduced stamina), guard break on stamina/poise exhaustion,
//!   and unblocked hits.
//! - **AttachmentSystem (Row 16):** `AttachmentSlot` (`E_Attachment_Type`),
//!   `WeaponAttachmentSpec` (`F_Weapon_Attachment`), `AttachmentLoadout` (attach, detach,
//!   swap, order-independent `BFL_WeaponAttachment` stat aggregation, compatibility bitmask
//!   and slot-conflict enforcement).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::digest::SimHasher;

/// Default round count consumed per trigger pull in [`FireMode::Burst`] when
/// `WeaponSpec::shots_per_fire <= 1`.
pub const DEFAULT_BURST_ROUNDS: u32 = 3;

/// Upper finite ceiling for combat damage, armor, stamina, and poise magnitudes.
/// Chosen so pairwise products (`<= 1e18`) can never overflow `f64::MAX`.
pub const MAX_COMBAT_FINITE: f64 = 1e9;

const MAX_CRIT_MULTIPLIER: f64 = 1e4;
const MIN_ATTACHMENT_MUL: f64 = 1e-4;
const MAX_ATTACHMENT_MUL: f64 = 1e4;

/// Clamps `value` to `[min, max]`, mapping `NaN` to `min`, `-INF` to `min`, `+INF` to `max`,
/// and normalizing `-0.0` to `+0.0`.
#[inline]
fn sanitize_bounded(value: f64, min: f64, max: f64) -> f64 {
    let clamped = if value.is_nan() {
        min
    } else {
        value.clamp(min, max)
    };
    if clamped == 0.0 { 0.0 } else { clamped }
}

/// Sanitizes an additive attachment stat delta: non-finite values map to `0.0`.
#[inline]
fn sanitize_additive_delta(value: f64) -> f64 {
    if !value.is_finite() {
        0.0
    } else {
        let clamped = value.clamp(-MAX_COMBAT_FINITE, MAX_COMBAT_FINITE);
        if clamped == 0.0 { 0.0 } else { clamped }
    }
}

/// Sanitizes a multiplicative attachment stat delta so it is always strictly finite and `> 0.0`.
/// Non-finite values (`NaN`, `±INF`) map to the neutral multiplier `1.0`; `<= 0.0` clamps to
/// `MIN_ATTACHMENT_MUL`.
#[inline]
fn sanitize_multiplier_delta(value: f64) -> f64 {
    if !value.is_finite() {
        1.0
    } else {
        value.clamp(MIN_ATTACHMENT_MUL, MAX_ATTACHMENT_MUL)
    }
}

// ============================================================================
// Row 13 — CombatSystem
// ============================================================================

/// Ranged fire mode (`E_FireMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FireMode {
    #[default]
    Single,
    Burst,
    Automatic,
}

impl FireMode {
    /// Bitmask flag for [`Self::Single`].
    pub const BIT_SINGLE: u8 = 1 << 0;
    /// Bitmask flag for [`Self::Burst`].
    pub const BIT_BURST: u8 = 1 << 1;
    /// Bitmask flag for [`Self::Automatic`].
    pub const BIT_AUTOMATIC: u8 = 1 << 2;

    /// Returns the bitmask flag for this fire mode.
    #[must_use]
    pub const fn bit(self) -> u8 {
        match self {
            Self::Single => Self::BIT_SINGLE,
            Self::Burst => Self::BIT_BURST,
            Self::Automatic => Self::BIT_AUTOMATIC,
        }
    }

    /// Returns the next fire mode in canonical cycle order (`Single -> Burst -> Automatic -> Single`).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Single => Self::Burst,
            Self::Burst => Self::Automatic,
            Self::Automatic => Self::Single,
        }
    }
}

/// Melee attack classification (`E_Melee_Attack_Types`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeleeAttackKind {
    #[default]
    Light,
    Medium,
    Heavy,
    Stun,
}

/// Weapon execution kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeaponKind {
    Melee(MeleeAttackKind),
    Ranged { fire_mode: FireMode },
}

impl Default for WeaponKind {
    fn default() -> Self {
        Self::Melee(MeleeAttackKind::Light)
    }
}

/// Persistent combat attributes (`Attribute.Persistent.Combat.*`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombatAttributes {
    /// Base damage before armor mitigation and critical multiplier.
    pub base_damage: f64,
    /// Flat armor rating (mitigation = `effective_armor / (effective_armor + 100.0)`).
    pub armor: f64,
    /// Flat armor penetration subtracted from target's armor (clamped at 0).
    pub armor_penetration: f64,
    /// Critical strike probability in `[0.0, 1.0]`.
    pub crit_chance: f64,
    /// Damage multiplier applied on critical strike (`>= 1.0`).
    pub crit_multiplier: f64,
    /// Stun / poise damage applied to the defender.
    pub stun_damage: f64,
    /// Cooldown between attacks in canonical 120 Hz ticks.
    pub time_between_attacks_ticks: u32,
    /// Stamina consumed when initiating an attack.
    pub stamina_cost: f64,
}

impl Default for CombatAttributes {
    fn default() -> Self {
        Self {
            base_damage: 25.0,
            armor: 0.0,
            armor_penetration: 0.0,
            crit_chance: 0.10,
            crit_multiplier: 1.5,
            stun_damage: 15.0,
            time_between_attacks_ticks: 36, // 0.30 s @ 120 Hz
            stamina_cost: 12.0,
        }
    }
}

/// Discrete phase inside an [`AttackWindow`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttackPhase {
    #[default]
    Idle,
    Windup,
    Active,
    Recovery,
}

/// Fixed-tick melee/ranged attack frame window at 120 Hz.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttackWindow {
    /// Pre-hit windup duration in 120 Hz ticks.
    pub windup_ticks: u32,
    /// Hitbox / active resolution duration in 120 Hz ticks.
    pub active_ticks: u32,
    /// Post-hit recovery duration in 120 Hz ticks.
    pub recovery_ticks: u32,
}

impl Default for AttackWindow {
    fn default() -> Self {
        Self {
            windup_ticks: 12,   // 0.10 s
            active_ticks: 18,   // 0.15 s
            recovery_ticks: 24, // 0.20 s
        }
    }
}

impl AttackWindow {
    /// Total duration of the attack window in 120 Hz ticks.
    #[must_use]
    pub const fn total_ticks(self) -> u32 {
        self.windup_ticks
            .saturating_add(self.active_ticks)
            .saturating_add(self.recovery_ticks)
    }

    /// Evaluates the [`AttackPhase`] for a given elapsed tick counter.
    #[must_use]
    pub const fn phase_at(self, elapsed_ticks: u32) -> AttackPhase {
        let active_end = self.windup_ticks.saturating_add(self.active_ticks);
        let total = active_end.saturating_add(self.recovery_ticks);
        if elapsed_ticks < self.windup_ticks {
            AttackPhase::Windup
        } else if elapsed_ticks < active_end {
            AttackPhase::Active
        } else if elapsed_ticks < total {
            AttackPhase::Recovery
        } else {
            AttackPhase::Idle
        }
    }
}

/// Immutable weapon specification (`F_Equipment` combat slice).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponSpec {
    pub id: u32,
    pub kind: WeaponKind,
    pub attributes: CombatAttributes,
    /// Maximum rounds in magazine (ignored for melee).
    pub max_mag_rounds: u32,
    /// Reload duration in 120 Hz ticks.
    pub reload_ticks: u32,
    /// Rounds consumed per fire action (e.g. `1` single, `3` burst).
    pub shots_per_fire: u32,
    /// Effective attack/trace range in meters.
    pub range_m: f64,
    /// Bitmask of accepted [`FireMode`] flags.
    pub accepted_fire_modes: u8,
    /// Bitmask of compatible attachment classes.
    pub compatibility_mask: u64,
    /// Frame window at 120 Hz.
    pub attack_window: AttackWindow,
}

impl WeaponSpec {
    /// Convenience constructor for a standard melee weapon spec.
    #[must_use]
    pub fn melee(id: u32, attack_kind: MeleeAttackKind, attributes: CombatAttributes) -> Self {
        Self {
            id,
            kind: WeaponKind::Melee(attack_kind),
            attributes,
            max_mag_rounds: 0,
            reload_ticks: 0,
            shots_per_fire: 0,
            range_m: 2.2,
            accepted_fire_modes: 0,
            compatibility_mask: 0,
            attack_window: AttackWindow::default(),
        }
    }

    /// Convenience constructor for a standard ranged weapon spec.
    #[must_use]
    pub fn ranged(
        id: u32,
        fire_mode: FireMode,
        attributes: CombatAttributes,
        max_mag_rounds: u32,
        reload_ticks: u32,
    ) -> Self {
        Self {
            id,
            kind: WeaponKind::Ranged { fire_mode },
            attributes,
            max_mag_rounds: max_mag_rounds.max(1),
            reload_ticks: reload_ticks.max(1),
            shots_per_fire: 1,
            range_m: 100.0,
            accepted_fire_modes: FireMode::BIT_SINGLE
                | FireMode::BIT_BURST
                | FireMode::BIT_AUTOMATIC,
            compatibility_mask: u64::MAX,
            attack_window: AttackWindow {
                windup_ticks: 0,
                active_ticks: 2,
                recovery_ticks: 8,
            },
        }
    }
}

/// Errors returned when a combat command is rejected.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum CombatError {
    #[error("weapon is currently reloading ({remaining_ticks} ticks remaining)")]
    Reloading { remaining_ticks: u32 },
    #[error("weapon is on attack cooldown ({remaining_ticks} ticks remaining)")]
    OnCooldown { remaining_ticks: u32 },
    #[error("an attack is already in progress")]
    AttackInProgress,
    #[error("insufficient stamina (need {needed:.2}, have {available:.2})")]
    InsufficientStamina { needed: f64, available: f64 },
    #[error("magazine is empty")]
    OutOfAmmo,
    #[error("cannot reload: magazine already full or no reserve ammo")]
    CannotReload,
    #[error("weapon does not support fire mode toggling")]
    UnsupportedFireMode,
}

/// Charge/release lifecycle for throwable equipment (`BP_Equipment_Throwable`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThrowableState {
    #[default]
    Idle,
    Charging {
        elapsed_ticks: u32,
        max_charge_ticks: u32,
    },
    Released,
}

/// Per-entity runtime weapon combat state.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponCombatState {
    pub ammo_in_mag: u32,
    pub reserve_ammo: u32,
    pub active_fire_mode: FireMode,
    pub reload_remaining_ticks: u32,
    pub cooldown_remaining_ticks: u32,
    pub attack_elapsed_ticks: Option<u32>,
    pub combo_index: u8,
    pub hit_applied_this_swing: bool,
    #[serde(default)]
    pub throwable_state: ThrowableState,
}

impl WeaponCombatState {
    /// Initializes combat state for `spec` with full magazine and given `reserve_ammo`.
    #[must_use]
    pub fn for_weapon(spec: &WeaponSpec, reserve_ammo: u32) -> Self {
        let active_fire_mode = match spec.kind {
            WeaponKind::Ranged { fire_mode } => fire_mode,
            WeaponKind::Melee(_) => FireMode::Single,
        };
        Self {
            ammo_in_mag: spec.max_mag_rounds,
            reserve_ammo,
            active_fire_mode,
            reload_remaining_ticks: 0,
            cooldown_remaining_ticks: 0,
            attack_elapsed_ticks: None,
            combo_index: 0,
            hit_applied_this_swing: false,
            throwable_state: ThrowableState::Idle,
        }
    }

    /// Returns the current [`AttackPhase`] against `spec.attack_window`.
    #[must_use]
    pub const fn current_phase(&self, spec: &WeaponSpec) -> AttackPhase {
        match self.attack_elapsed_ticks {
            Some(elapsed) => spec.attack_window.phase_at(elapsed),
            None => AttackPhase::Idle,
        }
    }

    /// Begins charging a throwable (`BP_Equipment_Throwable`).
    ///
    /// Rejects if reloading, on cooldown, mid-attack, or already charging.
    pub fn begin_throw_charge(&mut self, max_charge_ticks: u32) -> Result<(), CombatError> {
        if self.reload_remaining_ticks > 0 {
            return Err(CombatError::Reloading {
                remaining_ticks: self.reload_remaining_ticks,
            });
        }
        if self.cooldown_remaining_ticks > 0 {
            return Err(CombatError::OnCooldown {
                remaining_ticks: self.cooldown_remaining_ticks,
            });
        }
        if self.attack_elapsed_ticks.is_some()
            || matches!(self.throwable_state, ThrowableState::Charging { .. })
        {
            return Err(CombatError::AttackInProgress);
        }
        self.throwable_state = ThrowableState::Charging {
            elapsed_ticks: 0,
            max_charge_ticks: max_charge_ticks.max(1),
        };
        Ok(())
    }

    /// Cancels an active throwable charge, returning the weapon cleanly to [`ThrowableState::Idle`]
    /// so attacks can resume immediately (`HYPER_SPEC.md` §7 edge case).
    ///
    /// Returns `true` if a charge was actively cancelled.
    pub fn cancel_throw_charge(&mut self) -> bool {
        let was_charging = matches!(self.throwable_state, ThrowableState::Charging { .. });
        self.throwable_state = ThrowableState::Idle;
        was_charging
    }

    /// Releases a charging throwable, transitioning to [`ThrowableState::Released`] and returning
    /// the normalized charge fraction in `[0.0, 1.0]`. Returns `None` if not currently charging.
    pub fn release_throw(&mut self) -> Option<f64> {
        let ThrowableState::Charging {
            elapsed_ticks,
            max_charge_ticks,
        } = self.throwable_state
        else {
            return None;
        };
        let denom = max_charge_ticks.max(1);
        let charge_ratio = f64::from(elapsed_ticks.min(denom)) / f64::from(denom);
        self.throwable_state = ThrowableState::Released;
        Some(charge_ratio)
    }

    /// Attempts to begin an attack, validating cooldown, reload, stamina, and ammo.
    ///
    /// Returns the stamina cost spent on success.
    pub fn try_start_attack(
        &mut self,
        spec: &WeaponSpec,
        attacker_stamina: &mut f64,
    ) -> Result<f64, CombatError> {
        if self.reload_remaining_ticks > 0 {
            return Err(CombatError::Reloading {
                remaining_ticks: self.reload_remaining_ticks,
            });
        }
        if self.cooldown_remaining_ticks > 0 {
            return Err(CombatError::OnCooldown {
                remaining_ticks: self.cooldown_remaining_ticks,
            });
        }
        if self.attack_elapsed_ticks.is_some()
            || matches!(self.throwable_state, ThrowableState::Charging { .. })
        {
            return Err(CombatError::AttackInProgress);
        }
        let stamina_needed = sanitize_bounded(spec.attributes.stamina_cost, 0.0, MAX_COMBAT_FINITE);
        if !attacker_stamina.is_finite() || *attacker_stamina < stamina_needed {
            return Err(CombatError::InsufficientStamina {
                needed: stamina_needed,
                available: *attacker_stamina,
            });
        }

        if matches!(spec.kind, WeaponKind::Ranged { .. }) {
            if self.ammo_in_mag == 0 {
                return Err(CombatError::OutOfAmmo);
            }
            let desired_rounds = match self.active_fire_mode {
                FireMode::Burst => {
                    if spec.shots_per_fire > 1 {
                        spec.shots_per_fire
                    } else {
                        DEFAULT_BURST_ROUNDS
                    }
                }
                FireMode::Single | FireMode::Automatic => spec.shots_per_fire.max(1),
            };
            let consumed = desired_rounds.max(1).min(self.ammo_in_mag);
            self.ammo_in_mag -= consumed;
        }

        *attacker_stamina = (*attacker_stamina - stamina_needed).max(0.0);
        self.throwable_state = ThrowableState::Idle;
        self.attack_elapsed_ticks = if spec.attack_window.total_ticks() == 0 {
            None
        } else {
            Some(0)
        };
        self.hit_applied_this_swing = false;
        self.cooldown_remaining_ticks = spec.attributes.time_between_attacks_ticks;
        self.combo_index = self.combo_index.wrapping_add(1);
        Ok(stamina_needed)
    }

    /// Begins a reload if the weapon is ranged, magazine is not full, and reserve ammo exists.
    pub fn try_reload(&mut self, spec: &WeaponSpec) -> Result<(), CombatError> {
        if !matches!(spec.kind, WeaponKind::Ranged { .. }) {
            return Err(CombatError::CannotReload);
        }
        if self.reload_remaining_ticks > 0 {
            return Err(CombatError::Reloading {
                remaining_ticks: self.reload_remaining_ticks,
            });
        }
        if self.ammo_in_mag >= spec.max_mag_rounds || self.reserve_ammo == 0 {
            return Err(CombatError::CannotReload);
        }
        self.reload_remaining_ticks = spec.reload_ticks.max(1);
        self.attack_elapsed_ticks = None;
        self.throwable_state = ThrowableState::Idle;
        Ok(())
    }

    /// Cycles to the next fire mode permitted by `spec.accepted_fire_modes`.
    pub fn toggle_fire_mode(&mut self, spec: &WeaponSpec) -> Result<FireMode, CombatError> {
        if !matches!(spec.kind, WeaponKind::Ranged { .. }) || spec.accepted_fire_modes == 0 {
            return Err(CombatError::UnsupportedFireMode);
        }
        let mut candidate = self.active_fire_mode.next();
        for _ in 0..3 {
            if (spec.accepted_fire_modes & candidate.bit()) != 0 {
                self.active_fire_mode = candidate;
                return Ok(candidate);
            }
            candidate = candidate.next();
        }
        Err(CombatError::UnsupportedFireMode)
    }

    /// Advances cooldowns, reload timer, throwable charge, and active attack window by one 120 Hz tick.
    pub fn step_tick(&mut self, spec: &WeaponSpec) {
        if self.cooldown_remaining_ticks > 0 {
            self.cooldown_remaining_ticks -= 1;
        }

        if self.reload_remaining_ticks > 0 {
            self.reload_remaining_ticks -= 1;
            if self.reload_remaining_ticks == 0 {
                let needed = spec.max_mag_rounds.saturating_sub(self.ammo_in_mag);
                let transfer = needed.min(self.reserve_ammo);
                self.ammo_in_mag += transfer;
                self.reserve_ammo -= transfer;
            }
        }

        if let ThrowableState::Charging {
            ref mut elapsed_ticks,
            max_charge_ticks,
        } = self.throwable_state
        {
            *elapsed_ticks = elapsed_ticks.saturating_add(1).min(max_charge_ticks);
        }

        if let Some(elapsed) = self.attack_elapsed_ticks {
            let next = elapsed.saturating_add(1);
            if next >= spec.attack_window.total_ticks() {
                self.attack_elapsed_ticks = None;
                self.hit_applied_this_swing = false;
            } else {
                self.attack_elapsed_ticks = Some(next);
            }
        }
    }

    /// Computes a canonical FNV-1a 64-bit digest over all weapon combat state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u32(self.ammo_in_mag);
        h.write_u32(self.reserve_ammo);
        h.write_u8(self.active_fire_mode.bit());
        h.write_u32(self.reload_remaining_ticks);
        h.write_u32(self.cooldown_remaining_ticks);
        h.write_bool(self.attack_elapsed_ticks.is_some());
        if let Some(elapsed) = self.attack_elapsed_ticks {
            h.write_u32(elapsed);
        }
        h.write_u8(self.combo_index);
        h.write_bool(self.hit_applied_this_swing);
        match self.throwable_state {
            ThrowableState::Idle => h.write_u8(0),
            ThrowableState::Charging {
                elapsed_ticks,
                max_charge_ticks,
            } => {
                h.write_u8(1);
                h.write_u32(elapsed_ticks);
                h.write_u32(max_charge_ticks);
            }
            ThrowableState::Released => h.write_u8(2),
        }
        h.finish()
    }
}

/// Deterministic outcome of resolving an attack hit against a defender.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitOutcome {
    /// Damage after critical strike roll, before armor and defense.
    pub raw_damage: f64,
    /// Damage after armor mitigation, before active block/parry.
    pub mitigated_damage: f64,
    /// Final health damage dealt to the defender.
    pub final_damage: f64,
    /// True if `crit_roll < crit_chance`.
    pub is_crit: bool,
    /// Stun / poise damage applied.
    pub stun_damage: f64,
    /// Stamina cost associated with the attacker's strike.
    pub stamina_spent: f64,
    /// Resulting defense state transition on the defender.
    pub defense_outcome: DefenseOutcome,
}

/// Resolves a deterministic hit from `attacker` against a defender with `defender_armor`
/// and optional active [`DefenseState`] / [`DefenseAttributes`].
///
/// `crit_roll` is a deterministic uniform sample in `[0.0, 1.0)` (e.g. from `SimRng::next_f64`).
#[must_use]
pub fn resolve_attack_hit(
    attacker: &CombatAttributes,
    defender_armor: f64,
    defender_defense: &mut DefenseState,
    defender_defense_attrs: &DefenseAttributes,
    current_tick: u64,
    crit_roll: f64,
) -> HitOutcome {
    let base = sanitize_bounded(attacker.base_damage, 0.0, MAX_COMBAT_FINITE);
    let crit_chance = sanitize_bounded(attacker.crit_chance, 0.0, 1.0);
    let crit_mult = sanitize_bounded(attacker.crit_multiplier, 1.0, MAX_CRIT_MULTIPLIER);
    let is_crit =
        crit_chance > 0.0 && crit_roll.is_finite() && crit_roll >= 0.0 && crit_roll < crit_chance;
    let raw_damage = sanitize_bounded(
        if is_crit { base * crit_mult } else { base },
        0.0,
        MAX_COMBAT_FINITE,
    );

    let armor_pen = sanitize_bounded(attacker.armor_penetration, 0.0, MAX_COMBAT_FINITE);
    let armor_reduction = if defender_armor.is_infinite() && defender_armor.is_sign_positive() {
        1.0
    } else {
        let armor = sanitize_bounded(defender_armor, 0.0, MAX_COMBAT_FINITE);
        let effective_armor = (armor - armor_pen).max(0.0);
        let denom = effective_armor + 100.0;
        if denom.is_finite() && denom > 0.0 {
            (effective_armor / denom).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };
    let mitigated_damage = sanitize_bounded(
        raw_damage * (1.0 - armor_reduction),
        0.0,
        MAX_COMBAT_FINITE,
    );

    let stun = sanitize_bounded(attacker.stun_damage, 0.0, MAX_COMBAT_FINITE);
    let (final_damage, defense_outcome) = resolve_incoming_hit(
        mitigated_damage,
        stun,
        current_tick,
        defender_defense,
        defender_defense_attrs,
    );

    HitOutcome {
        raw_damage,
        mitigated_damage,
        final_damage,
        is_crit,
        stun_damage: stun,
        stamina_spent: sanitize_bounded(attacker.stamina_cost, 0.0, MAX_COMBAT_FINITE),
        defense_outcome,
    }
}

// ============================================================================
// Row 14 — DefenseSystem
// ============================================================================

/// Defense capability and guard tuning (`F_CombatAttributes_Defend`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenseAttributes {
    /// Mirrors `F_CombatAttributes_Defend::CanDefend`.
    pub can_defend: bool,
    /// Mirrors `F_CombatAttributes_Defend::CanEquipShieldwiththisWeapon`.
    pub can_equip_shield_with_weapon: bool,
    /// Fraction of incoming damage mitigated by a standard block in `[0.0, 1.0]`.
    pub block_mitigation: f64,
    /// Stamina drained per point of incoming damage when blocking.
    pub guard_stamina_drain_per_damage: f64,
    /// Perfect-parry tick window after raising guard (at 120 Hz; e.g. `18 ticks` = `0.15 s`).
    pub perfect_parry_window_ticks: u32,
    /// Stamina cost multiplier on a perfect parry (e.g. `0.25` = 75% stamina savings).
    pub parry_stamina_scale: f64,
    /// Fraction of incoming damage reflected back to the attacker on perfect parry.
    pub parry_reflect_fraction: f64,
    /// Stagger duration applied to the attacker on perfect parry (120 Hz ticks).
    pub parry_stagger_ticks: u32,
    /// Maximum guard poise before guard break.
    pub max_poise: f64,
    /// Recovery lockout in 120 Hz ticks after guard break (`e.g. 90 ticks` = `0.75 s`).
    pub guard_break_recovery_ticks: u32,
}

impl Default for DefenseAttributes {
    fn default() -> Self {
        Self {
            can_defend: true,
            can_equip_shield_with_weapon: true,
            block_mitigation: 0.80,
            guard_stamina_drain_per_damage: 0.60,
            perfect_parry_window_ticks: 18, // 0.15 s @ 120 Hz
            parry_stamina_scale: 0.25,
            parry_reflect_fraction: 0.50,
            parry_stagger_ticks: 60, // 0.50 s @ 120 Hz
            max_poise: 50.0,
            guard_break_recovery_ticks: 90, // 0.75 s @ 120 Hz
        }
    }
}

/// Per-entity runtime defense state (`AC_CH_Equipment_Manager` blocking state).
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenseState {
    pub blocking: bool,
    pub guard_raised_tick: Option<u64>,
    pub stamina: f64,
    pub max_stamina: f64,
    pub poise: f64,
    pub guard_broken_remaining_ticks: u32,
    pub stagger_remaining_ticks: u32,
}

impl DefenseState {
    /// Creates a fresh defense state with full stamina and poise.
    #[must_use]
    pub fn new(max_stamina: f64, max_poise: f64) -> Self {
        let s = sanitize_bounded(max_stamina, 0.0, MAX_COMBAT_FINITE);
        let p = sanitize_bounded(max_poise, 0.0, MAX_COMBAT_FINITE);
        Self {
            blocking: false,
            guard_raised_tick: None,
            stamina: s,
            max_stamina: s,
            poise: p,
            guard_broken_remaining_ticks: 0,
            stagger_remaining_ticks: 0,
        }
    }

    /// Attempts to raise guard at `current_tick`.
    ///
    /// Calling `raise_guard` while already blocking does NOT reset `guard_raised_tick`,
    /// preventing infinite perfect-parry window refreshes.
    pub fn raise_guard(&mut self, attrs: &DefenseAttributes, current_tick: u64) -> bool {
        if !attrs.can_defend
            || self.guard_broken_remaining_ticks > 0
            || self.stagger_remaining_ticks > 0
            || !self.stamina.is_finite()
            || self.stamina <= 0.0
        {
            return false;
        }
        if !self.blocking {
            self.blocking = true;
            self.guard_raised_tick = Some(current_tick);
        }
        true
    }

    /// Lowers guard immediately.
    pub fn lower_guard(&mut self) {
        self.blocking = false;
        self.guard_raised_tick = None;
    }

    /// Steps guard-break and stagger timers by one 120 Hz tick.
    pub fn step_tick(&mut self, attrs: &DefenseAttributes) {
        if self.stagger_remaining_ticks > 0 {
            self.stagger_remaining_ticks -= 1;
        }
        if self.guard_broken_remaining_ticks > 0 {
            self.guard_broken_remaining_ticks -= 1;
            if self.guard_broken_remaining_ticks == 0 {
                self.poise = sanitize_bounded(attrs.max_poise, 0.0, MAX_COMBAT_FINITE);
            }
        }
    }

    /// Computes a canonical FNV-1a 64-bit digest over all defense state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_bool(self.blocking);
        h.write_bool(self.guard_raised_tick.is_some());
        if let Some(tick) = self.guard_raised_tick {
            h.write_u64(tick);
        }
        h.write_f64(self.stamina);
        h.write_f64(self.max_stamina);
        h.write_f64(self.poise);
        h.write_u32(self.guard_broken_remaining_ticks);
        h.write_u32(self.stagger_remaining_ticks);
        h.finish()
    }
}

/// Outcome of resolving an incoming hit against [`DefenseState`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DefenseOutcome {
    /// Hit was not blocked (guard down, guard broken, or weapon cannot defend).
    Unblocked,
    /// Standard block absorbed `damage_mitigated` at the cost of `stamina_drained`.
    Blocked {
        stamina_drained: f64,
        damage_mitigated: f64,
    },
    /// Hit landed within the perfect-parry tick window.
    PerfectParry {
        stamina_drained: f64,
        reflected_damage: f64,
        attacker_stagger_ticks: u32,
    },
    /// Guard broke due to stamina exhaustion or poise depletion.
    GuardBroken {
        stamina_drained: f64,
        recovery_ticks: u32,
        overflow_damage: f64,
    },
}

/// Resolves an incoming hit against a defender's [`DefenseState`] and [`DefenseAttributes`].
///
/// Returns `(final_health_damage, DefenseOutcome)`.
pub fn resolve_incoming_hit(
    incoming_damage: f64,
    stun_damage: f64,
    current_tick: u64,
    state: &mut DefenseState,
    attrs: &DefenseAttributes,
) -> (f64, DefenseOutcome) {
    let damage = sanitize_bounded(incoming_damage, 0.0, MAX_COMBAT_FINITE);
    let stun = sanitize_bounded(stun_damage, 0.0, MAX_COMBAT_FINITE);
    state.stamina = sanitize_bounded(state.stamina, 0.0, MAX_COMBAT_FINITE);
    state.poise = sanitize_bounded(state.poise, 0.0, MAX_COMBAT_FINITE);

    if !attrs.can_defend
        || !state.blocking
        || state.guard_broken_remaining_ticks > 0
        || state.stagger_remaining_ticks > 0
    {
        return (damage, DefenseOutcome::Unblocked);
    }

    if damage == 0.0 {
        return (
            0.0,
            DefenseOutcome::Blocked {
                stamina_drained: 0.0,
                damage_mitigated: 0.0,
            },
        );
    }

    let block_mitigation = sanitize_bounded(attrs.block_mitigation, 0.0, 1.0);
    let drain_per_damage =
        sanitize_bounded(attrs.guard_stamina_drain_per_damage, 0.0, MAX_COMBAT_FINITE);
    let parry_stamina_scale = sanitize_bounded(attrs.parry_stamina_scale, 0.0, 1.0);
    let parry_reflect_fraction =
        sanitize_bounded(attrs.parry_reflect_fraction, 0.0, MAX_COMBAT_FINITE);
    let base_stamina_cost = damage * drain_per_damage;

    // 1. Check perfect-parry window (requires positive stamina).
    if state.stamina > 0.0
        && let Some(raised_tick) = state.guard_raised_tick
        && current_tick >= raised_tick
        && (current_tick - raised_tick) <= u64::from(attrs.perfect_parry_window_ticks)
    {
        let parry_stamina = (base_stamina_cost * parry_stamina_scale).min(state.stamina);
        state.stamina = (state.stamina - parry_stamina).max(0.0);
        if state.stamina == 0.0 {
            state.blocking = false;
            state.guard_raised_tick = None;
        }
        let reflected = sanitize_bounded(damage * parry_reflect_fraction, 0.0, MAX_COMBAT_FINITE);
        return (
            0.0,
            DefenseOutcome::PerfectParry {
                stamina_drained: parry_stamina,
                reflected_damage: reflected,
                attacker_stagger_ticks: attrs.parry_stagger_ticks,
            },
        );
    }

    // 2. Check stamina exhaustion or poise depletion -> guard break.
    let stamina_exhausted = base_stamina_cost > state.stamina || state.stamina == 0.0;
    let poise_broken = stun > 0.0 && stun >= state.poise;
    if stamina_exhausted || poise_broken {
        let drained = state.stamina.min(base_stamina_cost);
        let absorbed_ratio = if base_stamina_cost > 0.0 && base_stamina_cost.is_finite() {
            (drained / base_stamina_cost).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mitigated =
            sanitize_bounded(damage * block_mitigation * absorbed_ratio, 0.0, damage);
        let overflow_damage = (damage - mitigated).max(0.0);

        state.stamina = (state.stamina - drained).max(0.0);
        state.poise = 0.0;
        state.blocking = false;
        state.guard_raised_tick = None;
        state.guard_broken_remaining_ticks = attrs.guard_break_recovery_ticks;

        return (
            overflow_damage,
            DefenseOutcome::GuardBroken {
                stamina_drained: drained,
                recovery_ticks: attrs.guard_break_recovery_ticks,
                overflow_damage,
            },
        );
    }

    // 3. Standard block succeeds.
    state.stamina = (state.stamina - base_stamina_cost).max(0.0);
    state.poise = (state.poise - stun).max(0.0);
    let damage_mitigated = sanitize_bounded(damage * block_mitigation, 0.0, damage);
    let chip_damage = (damage - damage_mitigated).max(0.0);

    (
        chip_damage,
        DefenseOutcome::Blocked {
            stamina_drained: base_stamina_cost,
            damage_mitigated,
        },
    )
}

// ============================================================================
// Row 16 — AttachmentSystem
// ============================================================================

/// Weapon attachment slot (`E_Attachment_Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AttachmentSlot {
    Scope = 0,
    Stock = 1,
    Underbarrel = 2,
    Muzzle = 3,
    Magazine = 4,
    Flashlight = 5,
    Laser = 6,
}

impl AttachmentSlot {
    /// Returns the single-bit mask for this slot (used in `conflict_slots_mask`).
    #[must_use]
    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }
}

/// Visual or audio override tag applied by an attachment (`Equipment.Visual Overrides.*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttachmentVisualOverride {
    MuzzleVfx(u32),
    FireSound(u32),
    SilencerSound(u32),
}

/// Additive and multiplicative weapon stat deltas (`F_Weapon_Attachment::AssignedAttributes`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachmentStatDelta {
    pub damage_add: f64,
    pub damage_mul: f64,
    pub crit_chance_add: f64,
    pub crit_multiplier_add: f64,
    pub armor_penetration_add: f64,
    pub mag_size_add: i32,
    pub reload_ticks_delta: i32,
    pub range_mul: f64,
    pub recoil_mul: f64,
    pub spread_mul: f64,
}

impl Default for AttachmentStatDelta {
    fn default() -> Self {
        Self {
            damage_add: 0.0,
            damage_mul: 1.0,
            crit_chance_add: 0.0,
            crit_multiplier_add: 0.0,
            armor_penetration_add: 0.0,
            mag_size_add: 0,
            reload_ticks_delta: 0,
            range_mul: 1.0,
            recoil_mul: 1.0,
            spread_mul: 1.0,
        }
    }
}

/// Typed weapon attachment specification (`F_Weapon_Attachment`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponAttachmentSpec {
    /// Unique attachment definition id.
    pub id: u32,
    /// Interned `Items.Attachment.*` socket/tag id.
    pub socket_tag: u32,
    /// Target attachment slot (`E_Attachment_Type`).
    pub slot: AttachmentSlot,
    /// Bitmask of compatible weapon classes; must overlap weapon's `compatibility_mask`.
    pub compatibility_mask: u64,
    /// Bitmask of [`AttachmentSlot`]s that cannot be equipped simultaneously with this attachment.
    pub conflict_slots_mask: u8,
    /// Stat modifiers combined onto the host weapon (`BFL_WeaponAttachment`).
    pub stat_delta: AttachmentStatDelta,
    /// Visual/audio overrides (`Equipment.Visual Overrides.*`).
    pub visual_overrides: Vec<AttachmentVisualOverride>,
}

/// Errors returned by [`AttachmentLoadout`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttachmentError {
    #[error(
        "attachment {attachment_id} (mask 0x{attachment_mask:x}) is incompatible with weapon (mask 0x{weapon_mask:x})"
    )]
    IncompatibleWeapon {
        attachment_id: u32,
        weapon_mask: u64,
        attachment_mask: u64,
    },
    #[error("attachment slot {incoming_slot:?} conflicts with occupied slot {conflicting_slot:?}")]
    SlotConflict {
        incoming_slot: AttachmentSlot,
        conflicting_slot: AttachmentSlot,
    },
    #[error("attachment slot {0:?} is empty")]
    SlotEmpty(AttachmentSlot),
}

/// Per-weapon attachment loadout container (`AC_PC_AttachmentManager_Abstract`).
///
/// Attachments are stored in canonical [`AttachmentSlot`] order so stat aggregation
/// and visual overrides are strictly deterministic and insertion-order independent.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttachmentLoadout {
    pub weapon_compatibility_mask: u64,
    equipped: Vec<WeaponAttachmentSpec>,
}

/// Fully compiled weapon specification including effective attachment handling scales
/// (`recoil_scale` and `spread_scale`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectiveWeaponStats {
    pub weapon: WeaponSpec,
    pub recoil_scale: f64,
    pub spread_scale: f64,
}

impl AttachmentLoadout {
    /// Creates an empty loadout for a weapon with `weapon_compatibility_mask`.
    #[must_use]
    pub const fn new(weapon_compatibility_mask: u64) -> Self {
        Self {
            weapon_compatibility_mask,
            equipped: Vec::new(),
        }
    }

    /// Returns all currently equipped attachments in canonical slot order.
    #[must_use]
    pub fn equipped(&self) -> &[WeaponAttachmentSpec] {
        &self.equipped
    }

    /// Looks up the attachment currently occupying `slot`.
    #[must_use]
    pub fn get(&self, slot: AttachmentSlot) -> Option<&WeaponAttachmentSpec> {
        self.equipped.iter().find(|a| a.slot == slot)
    }

    /// Attaches `spec`, replacing any previous attachment in the same slot.
    ///
    /// Rejects without mutating state if `spec` is incompatible with the weapon or
    /// conflicts bidirectionally with any attachment in another occupied slot.
    pub fn attach(
        &mut self,
        spec: WeaponAttachmentSpec,
    ) -> Result<Option<WeaponAttachmentSpec>, AttachmentError> {
        if (self.weapon_compatibility_mask & spec.compatibility_mask) == 0 {
            return Err(AttachmentError::IncompatibleWeapon {
                attachment_id: spec.id,
                weapon_mask: self.weapon_compatibility_mask,
                attachment_mask: spec.compatibility_mask,
            });
        }

        let incoming_bit = spec.slot.bit();
        for existing in &self.equipped {
            if existing.slot == spec.slot {
                continue;
            }
            let existing_bit = existing.slot.bit();
            if (spec.conflict_slots_mask & existing_bit) != 0
                || (existing.conflict_slots_mask & incoming_bit) != 0
            {
                return Err(AttachmentError::SlotConflict {
                    incoming_slot: spec.slot,
                    conflicting_slot: existing.slot,
                });
            }
        }

        if let Some(pos) = self.equipped.iter().position(|a| a.slot == spec.slot) {
            let previous = std::mem::replace(&mut self.equipped[pos], spec);
            return Ok(Some(previous));
        }

        self.equipped.push(spec);
        self.equipped.sort_by_key(|a| a.slot);
        Ok(None)
    }

    /// Alias for [`Self::attach`] when replacing an existing slot attachment.
    pub fn swap(
        &mut self,
        spec: WeaponAttachmentSpec,
    ) -> Result<Option<WeaponAttachmentSpec>, AttachmentError> {
        self.attach(spec)
    }

    /// Removes and returns the attachment in `slot`.
    pub fn detach(
        &mut self,
        slot: AttachmentSlot,
    ) -> Result<WeaponAttachmentSpec, AttachmentError> {
        let Some(pos) = self.equipped.iter().position(|a| a.slot == slot) else {
            return Err(AttachmentError::SlotEmpty(slot));
        };
        Ok(self.equipped.remove(pos))
    }

    /// Aggregates all equipped attachment stat deltas in canonical slot order
    /// (mirrors `BFL_WeaponAttachment::Combines the assigned attributes`).
    ///
    /// Sanitizes non-finite additive deltas to `0.0` and keeps all multiplicative
    /// deltas (`damage_mul`, `range_mul`, `recoil_mul`, `spread_mul`) strictly
    /// finite and positive.
    #[must_use]
    pub fn aggregate_delta(&self) -> AttachmentStatDelta {
        let mut total = AttachmentStatDelta::default();
        for att in &self.equipped {
            let d = &att.stat_delta;
            total.damage_add =
                sanitize_additive_delta(total.damage_add + sanitize_additive_delta(d.damage_add));
            total.damage_mul = sanitize_multiplier_delta(
                total.damage_mul * sanitize_multiplier_delta(d.damage_mul),
            );
            total.crit_chance_add = sanitize_additive_delta(
                total.crit_chance_add + sanitize_additive_delta(d.crit_chance_add),
            );
            total.crit_multiplier_add = sanitize_additive_delta(
                total.crit_multiplier_add + sanitize_additive_delta(d.crit_multiplier_add),
            );
            total.armor_penetration_add = sanitize_additive_delta(
                total.armor_penetration_add + sanitize_additive_delta(d.armor_penetration_add),
            );
            total.mag_size_add = total.mag_size_add.saturating_add(d.mag_size_add);
            total.reload_ticks_delta = total
                .reload_ticks_delta
                .saturating_add(d.reload_ticks_delta);
            total.range_mul = sanitize_multiplier_delta(
                total.range_mul * sanitize_multiplier_delta(d.range_mul),
            );
            total.recoil_mul = sanitize_multiplier_delta(
                total.recoil_mul * sanitize_multiplier_delta(d.recoil_mul),
            );
            total.spread_mul = sanitize_multiplier_delta(
                total.spread_mul * sanitize_multiplier_delta(d.spread_mul),
            );
        }
        total
    }

    /// Compiles an [`EffectiveWeaponStats`] applying all equipped attachment modifiers,
    /// including `recoil_mul` (`recoil_scale`) and `spread_mul` (`spread_scale`).
    #[must_use]
    pub fn apply_to_weapon_full(&self, base: &WeaponSpec) -> EffectiveWeaponStats {
        let delta = self.aggregate_delta();
        let mut out = base.clone();
        let base_damage = sanitize_bounded(base.attributes.base_damage, 0.0, MAX_COMBAT_FINITE);
        let base_crit_chance = sanitize_bounded(base.attributes.crit_chance, 0.0, 1.0);
        let base_crit_mult =
            sanitize_bounded(base.attributes.crit_multiplier, 1.0, MAX_CRIT_MULTIPLIER);
        let base_armor_pen =
            sanitize_bounded(base.attributes.armor_penetration, 0.0, MAX_COMBAT_FINITE);
        let base_range = sanitize_bounded(base.range_m, 0.1, MAX_COMBAT_FINITE);

        out.attributes.base_damage = sanitize_bounded(
            (base_damage + delta.damage_add).max(0.0) * delta.damage_mul,
            0.0,
            MAX_COMBAT_FINITE,
        );
        out.attributes.crit_chance =
            sanitize_bounded(base_crit_chance + delta.crit_chance_add, 0.0, 1.0);
        out.attributes.crit_multiplier = sanitize_bounded(
            base_crit_mult + delta.crit_multiplier_add,
            1.0,
            MAX_CRIT_MULTIPLIER,
        );
        out.attributes.armor_penetration = sanitize_bounded(
            base_armor_pen + delta.armor_penetration_add,
            0.0,
            MAX_COMBAT_FINITE,
        );
        out.range_m = sanitize_bounded(base_range * delta.range_mul, 0.1, MAX_COMBAT_FINITE);

        if matches!(base.kind, WeaponKind::Ranged { .. }) {
            let mag = i64::from(base.max_mag_rounds) + i64::from(delta.mag_size_add);
            out.max_mag_rounds = mag.clamp(1, i64::from(u32::MAX)) as u32;
            let reload = i64::from(base.reload_ticks) + i64::from(delta.reload_ticks_delta);
            out.reload_ticks = reload.clamp(1, i64::from(u32::MAX)) as u32;
        }
        EffectiveWeaponStats {
            weapon: out,
            recoil_scale: delta.recoil_mul,
            spread_scale: delta.spread_mul,
        }
    }

    /// Compiles an effective [`WeaponSpec`] by applying all equipped attachment modifiers.
    #[must_use]
    pub fn apply_to_weapon(&self, base: &WeaponSpec) -> WeaponSpec {
        self.apply_to_weapon_full(base).weapon
    }

    /// Returns all active visual/audio overrides in canonical slot order.
    #[must_use]
    pub fn active_visual_overrides(&self) -> Vec<AttachmentVisualOverride> {
        let mut overrides = Vec::new();
        for att in &self.equipped {
            overrides.extend_from_slice(&att.visual_overrides);
        }
        overrides
    }

    /// Computes a canonical, insertion-order-independent FNV-1a 64-bit digest over this loadout.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u64(self.weapon_compatibility_mask);
        h.write_u32(self.equipped.len() as u32);
        for att in &self.equipped {
            h.write_u32(att.id);
            h.write_u32(att.socket_tag);
            h.write_u8(att.slot as u8);
            h.write_u64(att.compatibility_mask);
            h.write_u8(att.conflict_slots_mask);
            let d = &att.stat_delta;
            h.write_f64(d.damage_add);
            h.write_f64(d.damage_mul);
            h.write_f64(d.crit_chance_add);
            h.write_f64(d.crit_multiplier_add);
            h.write_f64(d.armor_penetration_add);
            h.write_i32(d.mag_size_add);
            h.write_i32(d.reload_ticks_delta);
            h.write_f64(d.range_mul);
            h.write_f64(d.recoil_mul);
            h.write_f64(d.spread_mul);
            h.write_u32(att.visual_overrides.len() as u32);
            for ov in &att.visual_overrides {
                match *ov {
                    AttachmentVisualOverride::MuzzleVfx(id) => {
                        h.write_u8(1);
                        h.write_u32(id);
                    }
                    AttachmentVisualOverride::FireSound(id) => {
                        h.write_u8(2);
                        h.write_u32(id);
                    }
                    AttachmentVisualOverride::SilencerSound(id) => {
                        h.write_u8(3);
                        h.write_u32(id);
                    }
                }
            }
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combat_melee_ranged_windows_and_hit_resolution() {
        // 1. Melee attack window lifecycle at 120 Hz: windup(12) -> active(18) -> recovery(24) -> idle.
        let sword = WeaponSpec::melee(
            10,
            MeleeAttackKind::Heavy,
            CombatAttributes {
                base_damage: 40.0,
                armor: 0.0,
                armor_penetration: 20.0,
                crit_chance: 0.50,
                crit_multiplier: 1.5,
                stun_damage: 20.0,
                time_between_attacks_ticks: 60,
                stamina_cost: 15.0,
            },
        );
        let mut state = WeaponCombatState::for_weapon(&sword, 0);
        let mut stamina = 100.0;

        assert_eq!(state.current_phase(&sword), AttackPhase::Idle);
        let spent = state
            .try_start_attack(&sword, &mut stamina)
            .expect("melee start");
        assert!((spent - 15.0).abs() < 1e-9);
        assert!((stamina - 85.0).abs() < 1e-9);
        assert_eq!(state.current_phase(&sword), AttackPhase::Windup);

        for _ in 0..12 {
            state.step_tick(&sword);
        }
        assert_eq!(state.current_phase(&sword), AttackPhase::Active);

        // Resolve deterministic critical hit against 70 armor (effective armor = 50 -> 1/3 reduction).
        let def_attrs = DefenseAttributes::default();
        let mut def_state = DefenseState::new(100.0, def_attrs.max_poise);
        let crit_hit = resolve_attack_hit(
            &sword.attributes,
            70.0,
            &mut def_state,
            &def_attrs,
            100,
            0.25, // < 0.50 crit_chance
        );
        assert!(crit_hit.is_crit);
        assert!((crit_hit.raw_damage - 60.0).abs() < 1e-9);
        assert!((crit_hit.mitigated_damage - 40.0).abs() < 1e-9); // 60 * (1 - 50/150) = 40
        assert!((crit_hit.final_damage - 40.0).abs() < 1e-9);
        assert_eq!(crit_hit.defense_outcome, DefenseOutcome::Unblocked);

        // Non-crit roll.
        let normal_hit = resolve_attack_hit(
            &sword.attributes,
            70.0,
            &mut def_state,
            &def_attrs,
            101,
            0.75,
        );
        assert!(!normal_hit.is_crit);
        assert!((normal_hit.raw_damage - 40.0).abs() < 1e-9);

        // Finish active (18) -> recovery (24) -> idle.
        for _ in 0..18 {
            state.step_tick(&sword);
        }
        assert_eq!(state.current_phase(&sword), AttackPhase::Recovery);
        for _ in 0..24 {
            state.step_tick(&sword);
        }
        assert_eq!(state.current_phase(&sword), AttackPhase::Idle);
    }

    #[test]
    fn combat_reload_fire_mode_and_stamina_gating() {
        let rifle = WeaponSpec::ranged(
            20,
            FireMode::Single,
            CombatAttributes {
                base_damage: 30.0,
                stamina_cost: 2.0,
                time_between_attacks_ticks: 12,
                ..CombatAttributes::default()
            },
            2,
            24,
        );
        let mut state = WeaponCombatState::for_weapon(&rifle, 5);
        let mut stamina = 10.0;

        // Fire 2 rounds to empty magazine.
        state
            .try_start_attack(&rifle, &mut stamina)
            .expect("shot 1");
        assert_eq!(state.ammo_in_mag, 1);
        assert_eq!(
            state.try_start_attack(&rifle, &mut stamina),
            Err(CombatError::OnCooldown {
                remaining_ticks: 12
            })
        );
        for _ in 0..12 {
            state.step_tick(&rifle);
        }
        state
            .try_start_attack(&rifle, &mut stamina)
            .expect("shot 2");
        assert_eq!(state.ammo_in_mag, 0);
        for _ in 0..12 {
            state.step_tick(&rifle);
        }
        assert_eq!(
            state.try_start_attack(&rifle, &mut stamina),
            Err(CombatError::OutOfAmmo)
        );

        // Reload 24 ticks -> transfers 2 from reserve (5 -> 3).
        state.try_reload(&rifle).expect("reload start");
        assert_eq!(
            state.try_start_attack(&rifle, &mut stamina),
            Err(CombatError::Reloading {
                remaining_ticks: 24
            })
        );
        for _ in 0..24 {
            state.step_tick(&rifle);
        }
        assert_eq!(state.ammo_in_mag, 2);
        assert_eq!(state.reserve_ammo, 3);

        // Fire mode toggle cycles Single -> Burst -> Automatic -> Single.
        assert_eq!(state.toggle_fire_mode(&rifle), Ok(FireMode::Burst));
        assert_eq!(state.toggle_fire_mode(&rifle), Ok(FireMode::Automatic));
        assert_eq!(state.toggle_fire_mode(&rifle), Ok(FireMode::Single));

        // Stamina gating.
        stamina = 1.0;
        assert_eq!(
            state.try_start_attack(&rifle, &mut stamina),
            Err(CombatError::InsufficientStamina {
                needed: 2.0,
                available: 1.0,
            })
        );
    }

    #[test]
    fn defense_block_parry_guard_break_and_unblocked() {
        let attrs = DefenseAttributes {
            can_defend: true,
            can_equip_shield_with_weapon: true,
            block_mitigation: 0.75,
            guard_stamina_drain_per_damage: 0.50,
            perfect_parry_window_ticks: 18,
            parry_stamina_scale: 0.25,
            parry_reflect_fraction: 0.50,
            parry_stagger_ticks: 60,
            max_poise: 50.0,
            guard_break_recovery_ticks: 90,
        };

        // 1. Unblocked hit when guard is down.
        let mut def = DefenseState::new(40.0, attrs.max_poise);
        let (dmg, outcome) = resolve_incoming_hit(20.0, 10.0, 10, &mut def, &attrs);
        assert!((dmg - 20.0).abs() < 1e-9);
        assert_eq!(outcome, DefenseOutcome::Unblocked);

        // 2. Perfect parry within 18 ticks of raising guard.
        assert!(def.raise_guard(&attrs, 100));
        let (dmg, outcome) = resolve_incoming_hit(20.0, 10.0, 110, &mut def, &attrs);
        assert!((dmg - 0.0).abs() < 1e-9);
        assert_eq!(
            outcome,
            DefenseOutcome::PerfectParry {
                stamina_drained: 2.5, // 20 * 0.50 * 0.25
                reflected_damage: 10.0,
                attacker_stagger_ticks: 60,
            }
        );
        assert!((def.stamina - 37.5).abs() < 1e-9);

        // 3. Standard block after parry window expires (tick 130 > 100 + 18).
        let (dmg, outcome) = resolve_incoming_hit(20.0, 10.0, 130, &mut def, &attrs);
        assert!((dmg - 5.0).abs() < 1e-9); // 20 * (1 - 0.75)
        assert_eq!(
            outcome,
            DefenseOutcome::Blocked {
                stamina_drained: 10.0,
                damage_mitigated: 15.0,
            }
        );
        assert!((def.stamina - 27.5).abs() < 1e-9);

        // 4. Guard break on stamina exhaustion (incoming 100 damage needs 50 stamina > 27.5).
        let (dmg, outcome) = resolve_incoming_hit(100.0, 10.0, 140, &mut def, &attrs);
        assert!(!def.blocking);
        assert_eq!(def.guard_broken_remaining_ticks, 90);
        assert!((def.stamina - 0.0).abs() < 1e-9);
        match outcome {
            DefenseOutcome::GuardBroken {
                stamina_drained,
                recovery_ticks,
                overflow_damage,
            } => {
                assert!((stamina_drained - 27.5).abs() < 1e-9);
                assert_eq!(recovery_ticks, 90);
                // absorbed_ratio = 27.5 / 50 = 0.55; mitigated = 100 * 0.75 * 0.55 = 41.25; overflow = 58.75
                assert!((overflow_damage - 58.75).abs() < 1e-9);
                assert!((dmg - overflow_damage).abs() < 1e-9);
            }
            other => panic!("expected GuardBroken, got {other:?}"),
        }

        // Cannot raise guard during recovery lockout.
        def.stamina = 40.0;
        assert!(!def.raise_guard(&attrs, 150));

        // After 90 recovery ticks, poise restores and guard can be raised again.
        for _ in 0..90 {
            def.step_tick(&attrs);
        }
        assert_eq!(def.guard_broken_remaining_ticks, 0);
        assert!((def.poise - attrs.max_poise).abs() < 1e-9);
        assert!(def.raise_guard(&attrs, 240));
    }

    #[test]
    fn defense_parry_window_cannot_be_refreshed_while_blocking() {
        let attrs = DefenseAttributes::default();
        let mut def = DefenseState::new(100.0, attrs.max_poise);
        assert!(def.raise_guard(&attrs, 50));
        // Calling raise_guard again at tick 65 must preserve guard_raised_tick = 50.
        assert!(def.raise_guard(&attrs, 65));
        assert_eq!(def.guard_raised_tick, Some(50));

        // At tick 75 (25 ticks after 50 > 18 window), must be Blocked, NOT PerfectParry.
        let (_, outcome) = resolve_incoming_hit(20.0, 5.0, 75, &mut def, &attrs);
        assert!(matches!(outcome, DefenseOutcome::Blocked { .. }));
    }

    #[test]
    fn attachment_loadout_attach_detach_swap_conflicts_and_stats() {
        const RIFLE_MASK: u64 = 0b0001;
        const PISTOL_MASK: u64 = 0b0010;

        let base_rifle = WeaponSpec::ranged(
            1,
            FireMode::Automatic,
            CombatAttributes {
                base_damage: 30.0,
                armor_penetration: 5.0,
                crit_chance: 0.10,
                crit_multiplier: 1.5,
                ..CombatAttributes::default()
            },
            30,
            180,
        );
        let mut loadout = AttachmentLoadout::new(RIFLE_MASK);

        let scope = WeaponAttachmentSpec {
            id: 101,
            socket_tag: 1001,
            slot: AttachmentSlot::Scope,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                crit_chance_add: 0.15,
                range_mul: 1.5,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };
        let suppressor = WeaponAttachmentSpec {
            id: 102,
            socket_tag: 1002,
            slot: AttachmentSlot::Muzzle,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_mul: 0.95,
                recoil_mul: 0.85,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![AttachmentVisualOverride::SilencerSound(77)],
        };
        let extended_mag = WeaponAttachmentSpec {
            id: 103,
            socket_tag: 1003,
            slot: AttachmentSlot::Magazine,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                mag_size_add: 15,
                reload_ticks_delta: 30,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };
        let underbarrel_gl = WeaponAttachmentSpec {
            id: 104,
            socket_tag: 1004,
            slot: AttachmentSlot::Underbarrel,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: AttachmentSlot::Laser.bit(),
            stat_delta: AttachmentStatDelta {
                damage_add: 5.0,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };
        let tactical_laser = WeaponAttachmentSpec {
            id: 105,
            socket_tag: 1005,
            slot: AttachmentSlot::Laser,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                spread_mul: 0.80,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };
        let pistol_only = WeaponAttachmentSpec {
            id: 106,
            socket_tag: 1006,
            slot: AttachmentSlot::Stock,
            compatibility_mask: PISTOL_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta::default(),
            visual_overrides: vec![],
        };

        // Attach compatible parts.
        assert_eq!(loadout.attach(scope), Ok(None));
        assert_eq!(loadout.attach(suppressor), Ok(None));
        assert_eq!(loadout.attach(extended_mag), Ok(None));
        assert_eq!(loadout.attach(underbarrel_gl), Ok(None));

        // Reject incompatible weapon mask without mutating loadout.
        let snapshot_before = loadout.clone();
        assert_eq!(
            loadout.attach(pistol_only),
            Err(AttachmentError::IncompatibleWeapon {
                attachment_id: 106,
                weapon_mask: RIFLE_MASK,
                attachment_mask: PISTOL_MASK,
            })
        );
        assert_eq!(loadout, snapshot_before);

        // Reject slot conflict (underbarrel_gl conflicts with Laser).
        assert_eq!(
            loadout.attach(tactical_laser.clone()),
            Err(AttachmentError::SlotConflict {
                incoming_slot: AttachmentSlot::Laser,
                conflicting_slot: AttachmentSlot::Underbarrel,
            })
        );
        assert_eq!(loadout, snapshot_before);

        // Aggregate and compile onto base weapon.
        let compiled = loadout.apply_to_weapon(&base_rifle);
        // base_damage = (30 + 5) * 0.95 = 33.25
        assert!((compiled.attributes.base_damage - 33.25).abs() < 1e-9);
        assert!((compiled.attributes.crit_chance - 0.25).abs() < 1e-9);
        assert_eq!(compiled.max_mag_rounds, 45);
        assert_eq!(compiled.reload_ticks, 210);
        assert!((compiled.range_m - 150.0).abs() < 1e-9);
        assert_eq!(
            loadout.active_visual_overrides(),
            vec![AttachmentVisualOverride::SilencerSound(77)]
        );

        // Swap muzzle for compensator.
        let compensator = WeaponAttachmentSpec {
            id: 107,
            socket_tag: 1007,
            slot: AttachmentSlot::Muzzle,
            compatibility_mask: RIFLE_MASK,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_mul: 1.10,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![AttachmentVisualOverride::MuzzleVfx(88)],
        };
        let replaced = loadout
            .swap(compensator)
            .expect("swap muzzle")
            .expect("had suppressor");
        assert_eq!(replaced.id, 102);
        assert_eq!(
            loadout.active_visual_overrides(),
            vec![AttachmentVisualOverride::MuzzleVfx(88)]
        );

        // Detach underbarrel -> laser can now be attached cleanly.
        let removed = loadout
            .detach(AttachmentSlot::Underbarrel)
            .expect("detach underbarrel");
        assert_eq!(removed.id, 104);
        assert_eq!(
            loadout.detach(AttachmentSlot::Underbarrel),
            Err(AttachmentError::SlotEmpty(AttachmentSlot::Underbarrel))
        );
        assert_eq!(loadout.attach(tactical_laser), Ok(None));
    }

    #[test]
    fn attachment_aggregation_is_order_independent_and_clamps_safely() {
        let a = WeaponAttachmentSpec {
            id: 1,
            socket_tag: 10,
            slot: AttachmentSlot::Scope,
            compatibility_mask: 1,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_add: 10.0,
                damage_mul: 1.2,
                mag_size_add: -999,
                reload_ticks_delta: -999,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };
        let b = WeaponAttachmentSpec {
            id: 2,
            socket_tag: 20,
            slot: AttachmentSlot::Muzzle,
            compatibility_mask: 1,
            conflict_slots_mask: 0,
            stat_delta: AttachmentStatDelta {
                damage_add: 5.0,
                damage_mul: 0.9,
                crit_chance_add: 2.0,
                ..AttachmentStatDelta::default()
            },
            visual_overrides: vec![],
        };

        let mut loadout_ab = AttachmentLoadout::new(1);
        loadout_ab.attach(a.clone()).unwrap();
        loadout_ab.attach(b.clone()).unwrap();

        let mut loadout_ba = AttachmentLoadout::new(1);
        loadout_ba.attach(b).unwrap();
        loadout_ba.attach(a).unwrap();

        assert_eq!(loadout_ab, loadout_ba);
        assert_eq!(loadout_ab.aggregate_delta(), loadout_ba.aggregate_delta());

        let base = WeaponSpec::ranged(1, FireMode::Single, CombatAttributes::default(), 10, 60);
        let compiled = loadout_ab.apply_to_weapon(&base);
        assert_eq!(compiled.max_mag_rounds, 1);
        assert_eq!(compiled.reload_ticks, 1);
        assert!((compiled.attributes.crit_chance - 1.0).abs() < 1e-9);
    }
}
