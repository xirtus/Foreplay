#![forbid(unsafe_code)]
//! `foreplay-abilities`: Lean, deterministic, rollback-ready Rust Gameplay Ability System (GAS).
//!
//! Designed as a faster, cache-friendly, Bevy `0.20` ECS adaptation of Unreal Engine's
//! Gameplay Ability System (`FGameplayTag`, `UAttributeSet`, `UGameplayEffect`, `UGameplayAbility`,
//! `UGameplayEffectExecutionCalculation`, `FRPGGameplayEffectContainer`) plus fighting/action-game
//! frame-window mechanics (startup, active, recovery, i-frames, cancel windows, hitstop,
//! timed combo event triggers, and input buffering).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

pub mod chooser;
pub mod cyberware;
pub mod duel;
pub mod fighter3d;
pub mod targeting_interaction_autortfm;

pub use targeting_interaction_autortfm::*;

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::Component;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by `AbilitySystemComponent` operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AbilityError {
    #[error("ability `{0}` is not granted to this entity")]
    NotGranted(String),
    #[error("ability `{0}` is blocked by active tag `{1}`")]
    BlockedByTag(String, String),
    #[error("ability `{0}` is missing required tag `{1}`")]
    MissingRequiredTag(String, String),
    #[error("ability `{0}` is on cooldown ({1} ticks remaining)")]
    OnCooldown(String, u32),
    #[error("ability `{0}` cannot afford attribute cost `{1}`")]
    InsufficientResource(String, String),
    #[error("ability `{0}` has invalid cost for attribute `{1}`")]
    InvalidCost(String, String),
    #[error("ability `{0}` cannot interrupt currently active ability `{1}`")]
    CannotInterrupt(String, String),
}

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const ATTR_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
fn mix_u64(h: u64, v: u64) -> u64 {
    (h.rotate_left(5) ^ v).wrapping_mul(ATTR_HASH_K)
}

#[inline]
fn mix_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    let len = bytes.len();
    h = mix_u64(h, len as u64);
    let mut i = 0;
    while i + 8 <= len {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        h = mix_u64(h, word);
        i += 8;
    }
    if i < len {
        let mut tail = 0u64;
        let mut shift = 0u32;
        while i < len {
            tail |= u64::from(bytes[i]) << shift;
            shift += 8;
            i += 1;
        }
        h = mix_u64(h, tail);
    }
    h
}

#[derive(Clone, Copy, Debug)]
struct ModifierAccum {
    add_sum: f64,
    mul_prod: f64,
    override_val: Option<f64>,
    touched: bool,
}

impl Default for ModifierAccum {
    fn default() -> Self {
        Self {
            add_sum: 0.0,
            mul_prod: 1.0,
            override_val: None,
            touched: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundKind {
    Unbound,
    BoundTo(usize),
    BoundMissing,
}

#[derive(Debug)]
struct AttributeCache {
    dirty: bool,
    cached_hash: u64,
    old_currents: Vec<f64>,
    new_currents: Vec<f64>,
    accum: Vec<ModifierAccum>,
    bound_kinds: Vec<BoundKind>,
    bound_state: Vec<u8>,
}

impl Default for AttributeCache {
    fn default() -> Self {
        Self {
            dirty: true,
            cached_hash: 0,
            old_currents: Vec::new(),
            new_currents: Vec::new(),
            accum: Vec::new(),
            bound_kinds: Vec::new(),
            bound_state: Vec::new(),
        }
    }
}

impl Clone for AttributeCache {
    fn clone(&self) -> Self {
        Self {
            dirty: self.dirty,
            cached_hash: self.cached_hash,
            old_currents: Vec::new(),
            new_currents: Vec::new(),
            accum: Vec::new(),
            bound_kinds: Vec::new(),
            bound_state: Vec::new(),
        }
    }
}

impl PartialEq for AttributeCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[inline]
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Sanitizes `[min, max]` attribute bounds into a guaranteed finite ordered pair `lo <= hi`.
///
/// Prevents panics in `f64::clamp` when `min > max` or when either bound is `NaN`/`±Inf`.
#[inline]
pub fn sanitize_bounds(min: f64, max: f64) -> (f64, f64) {
    let min_norm = if min.is_finite() {
        Some(min)
    } else if min.is_infinite() && min.is_sign_negative() {
        Some(-f64::MAX)
    } else {
        None
    };
    let max_norm = if max.is_finite() {
        Some(max)
    } else if max.is_infinite() && max.is_sign_positive() {
        Some(f64::MAX)
    } else {
        None
    };
    let (lo, hi) = match (min_norm, max_norm) {
        (Some(a), Some(b)) => {
            if a <= b {
                (a, b)
            } else {
                (b, a)
            }
        }
        (Some(a), None) => (a, a.max(0.0)),
        (None, Some(b)) => (b.min(0.0), b),
        (None, None) => (0.0, 0.0),
    };
    (canonical_zero(lo), canonical_zero(hi))
}

/// Clamps `val` into sanitized finite bounds `[min, max]`, mapping non-finite inputs cleanly:
/// `+Inf -> hi`, `-Inf -> lo`, `NaN -> 0.0.clamp(lo, hi)`.
#[inline]
pub fn clamp_finite(val: f64, min: f64, max: f64) -> f64 {
    let (lo, hi) = sanitize_bounds(min, max);
    let clamped = if val.is_finite() {
        val.clamp(lo, hi)
    } else if val.is_infinite() && val.is_sign_positive() {
        hi
    } else if val.is_infinite() && val.is_sign_negative() {
        lo
    } else {
        0.0_f64.clamp(lo, hi)
    };
    canonical_zero(clamped)
}

#[inline]
fn fnv1a_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_str(hash: u64, s: &str) -> u64 {
    let hash = fnv1a_bytes(hash, &(s.len() as u64).to_le_bytes());
    fnv1a_bytes(hash, s.as_bytes())
}

#[inline]
fn fnv1a_f64(hash: u64, value: f64) -> u64 {
    let bits = if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        value.to_bits()
    };
    fnv1a_bytes(hash, &bits.to_le_bytes())
}

#[inline]
fn fnv1a_opt_str(hash: u64, opt: Option<&str>) -> u64 {
    match opt {
        Some(s) => {
            let h = fnv1a_bytes(hash, &[1]);
            fnv1a_str(h, s)
        }
        None => fnv1a_bytes(hash, &[0]),
    }
}

#[inline]
fn fnv1a_opt_u32(hash: u64, opt: Option<u32>) -> u64 {
    match opt {
        Some(v) => {
            let h = fnv1a_bytes(hash, &[1]);
            fnv1a_bytes(h, &v.to_le_bytes())
        }
        None => fnv1a_bytes(hash, &[0]),
    }
}

/// Hierarchical dot-separated gameplay tag (e.g., `"State.Combat.Dodging"`, `"Ability.Melee.Light"`).
///
/// Supports prefix matching (`"State.Combat"` matches `"State.Combat.Dodging"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GameplayTag(String);

impl GameplayTag {
    /// Creates a normalized hierarchical tag.
    pub fn new(raw: impl Into<String>) -> Self {
        let s = raw.into();
        let trimmed = s.trim().trim_matches('.').to_string();
        Self(trimmed)
    }

    /// Returns the raw dot-separated tag string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` if `self` is equal to `ancestor` or a descendant of `ancestor`.
    ///
    /// Example: `"State.Combat.Dodging".matches(&"State.Combat")` is `true`.
    pub fn matches(&self, ancestor: &GameplayTag) -> bool {
        if self.0 == ancestor.0 {
            return true;
        }
        self.0
            .strip_prefix(ancestor.0.as_str())
            .is_some_and(|rest| rest.starts_with('.'))
    }
}

impl From<&str> for GameplayTag {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

/// Deterministic ordered set of `GameplayTag`s with hierarchical query support.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameplayTagContainer {
    tags: BTreeSet<GameplayTag>,
}

impl GameplayTagContainer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_strs(tags: &[&str]) -> Self {
        let mut out = Self::new();
        for t in tags {
            out.insert(GameplayTag::new(*t));
        }
        out
    }

    pub fn insert(&mut self, tag: GameplayTag) {
        self.tags.insert(tag);
    }

    pub fn remove(&mut self, tag: &GameplayTag) {
        self.tags.remove(tag);
    }

    /// Removes all tags in the container matching `query` hierarchically.
    pub fn remove_matching(&mut self, query: &GameplayTag) {
        self.tags.retain(|t| !t.matches(query));
    }

    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Returns `true` if any tag in the container matches `query` hierarchically.
    pub fn has_tag(&self, query: &GameplayTag) -> bool {
        self.tags.iter().any(|t| t.matches(query))
    }

    /// Returns `true` if the container satisfies all tags in `required`.
    pub fn has_all(&self, required: &GameplayTagContainer) -> bool {
        required.tags.iter().all(|req| self.has_tag(req))
    }

    /// Returns `true` if any tag in `other` matches a tag in `self`.
    pub fn has_any(&self, other: &GameplayTagContainer) -> bool {
        other.tags.iter().any(|q| self.has_tag(q))
    }

    /// Returns the first tag in `blocked` that matches an active tag, if any.
    pub fn first_matching(&self, blocked: &GameplayTagContainer) -> Option<GameplayTag> {
        blocked.tags.iter().find(|blk| self.has_tag(blk)).cloned()
    }

    pub fn iter(&self) -> impl Iterator<Item = &GameplayTag> {
        self.tags.iter()
    }
}

/// Single numeric gameplay attribute with base/current separation, min/max clamping,
/// and optional dynamic max-attribute binding (`Mirrors URPGAttributeSet::AdjustAttributeForMaxChange`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttributeValue {
    pub base: f64,
    pub current: f64,
    pub min: f64,
    pub max: f64,
    /// Optional attribute name whose `current` value acts as the dynamic upper bound (e.g., `"MaxHealth"`).
    #[serde(default)]
    pub max_attribute: Option<String>,
    /// When `true` and `max_attribute` changes, scales `base` proportionally to preserve `current / max`.
    #[serde(default)]
    pub proportional_max_scaling: bool,
}

impl AttributeValue {
    pub fn new(base: f64, min: f64, max: f64) -> Self {
        let (lo, hi) = sanitize_bounds(min, max);
        let clamped = clamp_finite(base, lo, hi);
        Self {
            base: clamped,
            current: clamped,
            min: lo,
            max: hi,
            max_attribute: None,
            proportional_max_scaling: false,
        }
    }
}

/// Collection of named attributes (`"Health"`, `"MaxHealth"`, `"Stamina"`, `"Mana"`, `"AttackPower"`, `"DefensePower"`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AttributeSet {
    pub attributes: BTreeMap<String, AttributeValue>,
}

impl AttributeSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn define(&mut self, name: impl Into<String>, base: f64, min: f64, max: f64) {
        self.attributes
            .insert(name.into(), AttributeValue::new(base, min, max));
    }

    /// Binds `attr_name`'s upper bound to `max_attr_name` with proportional scaling enabled.
    ///
    /// Mirrors `URPGAttributeSet::PreAttributeChange` + `AdjustAttributeForMaxChange`.
    pub fn bind_max_attribute(&mut self, attr_name: &str, max_attr_name: impl Into<String>) {
        self.bind_max_attribute_with_scaling(attr_name, max_attr_name, true);
    }

    /// Binds `attr_name`'s upper bound to `max_attr_name` with configurable proportional scaling.
    pub fn bind_max_attribute_with_scaling(
        &mut self,
        attr_name: &str,
        max_attr_name: impl Into<String>,
        proportional: bool,
    ) {
        let max_name = max_attr_name.into();
        let bound_max = self
            .attributes
            .get(&max_name)
            .map(|a| a.current)
            .filter(|v| v.is_finite());
        if let Some(attr) = self.attributes.get_mut(attr_name) {
            let (lo, hi) = sanitize_bounds(attr.min, attr.max);
            attr.min = lo;
            attr.max = hi;
            attr.max_attribute = Some(max_name);
            attr.proportional_max_scaling = proportional;
            if let Some(eff_max) = bound_max {
                let bound_hi = eff_max.max(lo);
                attr.base = clamp_finite(attr.base, lo, bound_hi);
                attr.current = clamp_finite(attr.current, lo, bound_hi);
            }
        }
    }

    /// Returns the effective upper bound for `name` (dynamic `max_attribute` current value if bound, else static `max`).
    pub fn effective_max(&self, name: &str) -> Option<f64> {
        let attr = self.attributes.get(name)?;
        let (lo, hi) = sanitize_bounds(attr.min, attr.max);
        if let Some(max_name) = &attr.max_attribute
            && let Some(max_attr) = self.attributes.get(max_name)
            && max_attr.current.is_finite()
        {
            return Some(canonical_zero(max_attr.current.max(lo)));
        }
        Some(hi)
    }

    pub fn current(&self, name: &str) -> Option<f64> {
        self.attributes.get(name).map(|a| a.current)
    }

    pub fn base(&self, name: &str) -> Option<f64> {
        self.attributes.get(name).map(|a| a.base)
    }

    /// Exports all base attributes as `foreplay-ir` `FeelSpecKnob`s for live editor/agent tuning.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        self.attributes
            .iter()
            .map(|(name, val)| FeelSpecKnob {
                key: format!("{prefix}.{name}"),
                intent: format!("Base attribute `{name}`"),
                unit: "points".to_string(),
                min: val.min,
                max: val.max,
                default_value: val.base,
            })
            .collect()
    }
}

/// Mathematical operation applied by a `GameplayEffect` modifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModifierOp {
    Add,
    Multiply,
    Override,
}

/// Single attribute modification within a `GameplayEffect`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttributeModifier {
    pub attribute: String,
    pub op: ModifierOp,
    pub magnitude: f64,
}

/// Lifetime policy of a `GameplayEffect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectDuration {
    /// Permanently mutates `base` immediately (e.g., damage, heal, stamina cost).
    Instant,
    /// Temporary modifier lasting `ticks` fixed simulation ticks.
    Duration { ticks: u32 },
    /// Permanent aura until explicitly removed.
    Infinite,
}

/// Data-driven gameplay effect (buff, debuff, damage, DoT, status tag grant).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameplayEffect {
    pub id: String,
    pub duration: EffectDuration,
    /// Optional periodic tick interval (e.g., burn/poison ticking every 30 ticks).
    pub period_ticks: Option<u32>,
    pub modifiers: Vec<AttributeModifier>,
    pub granted_tags: GameplayTagContainer,
    pub max_stacks: u32,
}

/// Active runtime instance of a non-instant `GameplayEffect`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveEffect {
    pub effect: GameplayEffect,
    pub remaining_ticks: Option<u32>,
    pub ticks_until_period: Option<u32>,
    pub stacks: u32,
    /// Optional logical source identifier (e.g., `"equipment:main_hand"`, `"passive:level_5"`).
    #[serde(default)]
    pub source_id: Option<String>,
}

/// Metadata carried through effect execution and emitted combat events (`Mirrors FGameplayEffectContextHandle`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EffectContext {
    pub instigator_id: Option<u64>,
    pub causer_id: Option<u64>,
    pub ability_level: u32,
    pub hit_point: Option<[f32; 3]>,
    pub hit_normal: Option<[f32; 3]>,
    pub source_tags: GameplayTagContainer,
    pub source_id: Option<String>,
}

/// Snapshotted outgoing effect specification (`Mirrors FGameplayEffectSpec`).
///
/// Captures source attributes and tags at cast/spawn time so projectiles and delayed hits
/// evaluate against cast-time attacker stats and live target stats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectSpec {
    pub effect: GameplayEffect,
    pub context: EffectContext,
    /// Source attributes frozen at cast time (e.g., `"AttackPower"`, `"Damage"`).
    #[serde(default)]
    pub captured_source_attributes: BTreeMap<String, f64>,
    /// Optional dynamic magnitudes set by the caller/ability (e.g., `"Damage"`).
    #[serde(default)]
    pub set_by_caller: BTreeMap<String, f64>,
}

/// Custom effect execution calculation (`Mirrors UGameplayEffectExecutionCalculation`).
pub trait ExecutionCalculation: Send + Sync {
    fn execute(&self, spec: &EffectSpec, target: &AbilitySystemComponent)
    -> Vec<AttributeModifier>;
}

fn extract_damage_inputs(spec: &EffectSpec) -> Option<(f64, f64)> {
    let attack_power = spec
        .captured_source_attributes
        .get("AttackPower")
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(1.0);
    let base_damage = spec
        .set_by_caller
        .get("Damage")
        .copied()
        .or_else(|| spec.captured_source_attributes.get("Damage").copied())
        .or_else(|| {
            spec.effect
                .modifiers
                .iter()
                .find(|m| m.attribute == "Damage")
                .map(|m| m.magnitude)
        })
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    if base_damage > 0.0 && attack_power > 0.0 {
        Some((base_damage, attack_power))
    } else {
        None
    }
}

/// Resolves target `DefensePower`:
/// - `None` if `DefensePower == +Inf` (total mitigation -> 0 damage, preventing `Inf/Inf = NaN`).
/// - `Some(def)` with finite `def > 0.0` otherwise (`<= 0.0`, `NaN`, or `-Inf` fall back to `1.0`).
fn resolve_defense_power(target: &AbilitySystemComponent) -> Option<f64> {
    let raw_defense = target.attributes.current("DefensePower").unwrap_or(1.0);
    if raw_defense.is_infinite() && raw_defense.is_sign_positive() {
        return None;
    }
    if raw_defense.is_finite() && raw_defense > 0.0 {
        Some(raw_defense)
    } else {
        Some(1.0)
    }
}

fn compute_rpg_scaled_damage(base_damage: f64, attack_power: f64, defense_power: f64) -> f64 {
    let prod = base_damage * attack_power;
    let raw = if prod.is_finite() {
        prod / defense_power
    } else {
        base_damage * (attack_power / defense_power)
    };
    if raw.is_finite() && raw > 0.0 {
        raw
    } else {
        0.0
    }
}

/// Canonical ActionRPG damage calculation (`Mirrors URPGDamageExecution::Execute_Implementation`).
///
/// Formula: `DamageDone = (Damage * AttackPower) / DefensePower` (with non-positive/non-finite
/// `DefensePower -> 1.0`, `+Inf` defense -> `0.0` damage), using snapshotted cast-time
/// `AttackPower` & `Damage` and live target `DefensePower`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RpgDamageExecution;

impl ExecutionCalculation for RpgDamageExecution {
    fn execute(
        &self,
        spec: &EffectSpec,
        target: &AbilitySystemComponent,
    ) -> Vec<AttributeModifier> {
        let Some((base_damage, attack_power)) = extract_damage_inputs(spec) else {
            return Vec::new();
        };
        let Some(defense_power) = resolve_defense_power(target) else {
            return Vec::new();
        };

        let damage_done = compute_rpg_scaled_damage(base_damage, attack_power, defense_power);
        if damage_done > 0.0 {
            vec![AttributeModifier {
                attribute: "Damage".to_string(),
                op: ModifierOp::Add,
                magnitude: damage_done,
            }]
        } else {
            Vec::new()
        }
    }
}

/// Canonical RPG damage channel used by [`TypedDamageExecution`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DamageType {
    Physical,
    Fire,
    Ice,
    Lightning,
    Poison,
    Arcane,
    /// True damage bypasses `DefensePower` and all per-type resistance attributes.
    True,
}

impl DamageType {
    /// Target attribute name storing fractional resistance (`0.25` = 25% reduction,
    /// `-0.50` = 50% vulnerability). Returns `None` for [`DamageType::True`].
    pub const fn resistance_attribute(self) -> Option<&'static str> {
        match self {
            Self::Physical => Some("PhysicalResistance"),
            Self::Fire => Some("FireResistance"),
            Self::Ice => Some("IceResistance"),
            Self::Lightning => Some("LightningResistance"),
            Self::Poison => Some("PoisonResistance"),
            Self::Arcane => Some("ArcaneResistance"),
            Self::True => None,
        }
    }

    /// Canonical hierarchical gameplay tag representing this damage channel.
    pub const fn gameplay_tag_str(self) -> &'static str {
        match self {
            Self::Physical => "Damage.Type.Physical",
            Self::Fire => "Damage.Type.Fire",
            Self::Ice => "Damage.Type.Ice",
            Self::Lightning => "Damage.Type.Lightning",
            Self::Poison => "Damage.Type.Poison",
            Self::Arcane => "Damage.Type.Arcane",
            Self::True => "Damage.Type.True",
        }
    }
}

/// Typed elemental/physical/true damage execution calculation with bounded finite resistance clamping.
///
/// - [`DamageType::True`] computes `base_damage * attack_power`, bypassing `DefensePower` and resistance.
/// - All other types compute `((base_damage * attack_power) / defense_power) * (1.0 - clamped_res)`
///   where `clamped_res` is clamped into `[min_resistance, max_resistance]` (default `[-1.0, 0.95]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TypedDamageExecution {
    pub damage_type: DamageType,
    pub min_resistance: f64,
    pub max_resistance: f64,
}

impl Default for TypedDamageExecution {
    fn default() -> Self {
        Self::new(DamageType::Physical)
    }
}

impl TypedDamageExecution {
    pub const DEFAULT_MIN_RESISTANCE: f64 = -1.0;
    pub const DEFAULT_MAX_RESISTANCE: f64 = 0.95;

    pub const fn new(damage_type: DamageType) -> Self {
        Self {
            damage_type,
            min_resistance: Self::DEFAULT_MIN_RESISTANCE,
            max_resistance: Self::DEFAULT_MAX_RESISTANCE,
        }
    }

    pub fn with_resistance_bounds(mut self, min_resistance: f64, max_resistance: f64) -> Self {
        let (lo, hi) = sanitize_bounds(min_resistance, max_resistance);
        self.min_resistance = lo.clamp(-10.0, 1.0);
        self.max_resistance = hi.clamp(self.min_resistance, 1.0);
        self
    }

    /// Returns the finite damage multiplier `(1.0 - clamped_resistance)` for `target`.
    pub fn resistance_multiplier(&self, target: &AbilitySystemComponent) -> f64 {
        let Some(res_attr) = self.damage_type.resistance_attribute() else {
            return 1.0;
        };
        let (lo, hi) = sanitize_bounds(self.min_resistance, self.max_resistance);
        let lo = lo.clamp(-10.0, 1.0);
        let hi = hi.clamp(lo, 1.0);
        let raw_res = target
            .attributes
            .current(res_attr)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let clamped_res = clamp_finite(raw_res, lo, hi);
        let mult = 1.0 - clamped_res;
        if mult.is_finite() && mult >= 0.0 {
            mult
        } else {
            0.0
        }
    }
}

impl ExecutionCalculation for TypedDamageExecution {
    fn execute(
        &self,
        spec: &EffectSpec,
        target: &AbilitySystemComponent,
    ) -> Vec<AttributeModifier> {
        let Some((base_damage, attack_power)) = extract_damage_inputs(spec) else {
            return Vec::new();
        };

        let damage_done = if self.damage_type == DamageType::True {
            let raw = base_damage * attack_power;
            if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                0.0
            }
        } else {
            let Some(defense_power) = resolve_defense_power(target) else {
                return Vec::new();
            };
            let mitigated = compute_rpg_scaled_damage(base_damage, attack_power, defense_power);
            let res_mult = self.resistance_multiplier(target);
            let raw = mitigated * res_mult;
            if raw.is_finite() && raw > 0.0 {
                raw
            } else {
                0.0
            }
        };

        if damage_done > 0.0 {
            vec![AttributeModifier {
                attribute: "Damage".to_string(),
                op: ModifierOp::Add,
                magnitude: damage_done,
            }]
        } else {
            Vec::new()
        }
    }
}

/// Targeting strategy for an `EffectContainer` (`Mirrors URPGTargetType`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TargetSelector {
    UseOwner,
    UseEventTarget,
    AreaOfEffect { radius: f32 },
}

/// Target entities and hit info attached to an `EffectContainerSpec`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetData {
    pub target_ids: Vec<u64>,
    pub hit_point: Option<[f32; 3]>,
    pub hit_normal: Option<[f32; 3]>,
}

/// Declarative bundle mapping an event tag to a `TargetSelector` and outgoing `GameplayEffect`s
/// (`Mirrors FRPGGameplayEffectContainer`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectContainer {
    pub target_selector: TargetSelector,
    pub effects: Vec<GameplayEffect>,
    /// Source attribute names to snapshot at cast time when constructing `EffectSpec`s.
    #[serde(default)]
    pub capture_source_attributes: Vec<String>,
}

/// Snapshotted runtime container spec ready to apply to one or more targets
/// (`Mirrors FRPGGameplayEffectContainerSpec`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EffectContainerSpec {
    pub target_selector: TargetSelector,
    pub target_data: TargetData,
    pub effect_specs: Vec<EffectSpec>,
}

impl EffectContainerSpec {
    /// Appends external target entity IDs (e.g., from a spawned projectile overlap).
    pub fn add_targets(&mut self, targets: &[u64]) {
        for &id in targets {
            if !self.target_data.target_ids.contains(&id) {
                self.target_data.target_ids.push(id);
            }
        }
    }
}

/// Payload delivered with `AbilitySystemComponent::send_gameplay_event`
/// (`Mirrors FGameplayEventData`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GameplayEventPayload {
    pub instigator_id: Option<u64>,
    pub target_id: Option<u64>,
    pub hit_point: Option<[f32; 3]>,
    pub hit_normal: Option<[f32; 3]>,
    pub magnitude: f64,
    pub source_tags: GameplayTagContainer,
}

/// Deterministic combat/attribute/lifecycle events emitted into `AbilitySystemComponent::drain_events()`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AbilityEvent {
    Damaged {
        amount: f64,
        instigator_id: Option<u64>,
        causer_id: Option<u64>,
        hit_point: Option<[f32; 3]>,
        source_tags: GameplayTagContainer,
    },
    AttributeChanged {
        attribute: String,
        old_value: f64,
        new_value: f64,
        delta: f64,
        source_tags: GameplayTagContainer,
    },
    EffectApplied {
        effect_id: String,
        stacks: u32,
        source_id: Option<String>,
    },
    EffectExpired {
        effect_id: String,
        source_id: Option<String>,
    },
    GameplayEventReceived {
        tag: GameplayTag,
        payload: GameplayEventPayload,
    },
}

/// Deterministic action/combat frame-data window (in fixed simulation ticks, e.g., 60Hz).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbilityFrameData {
    pub startup_ticks: u32,
    pub active_ticks: u32,
    pub recovery_ticks: u32,
    /// Optional inclusive `[start, end)` invulnerability frame window.
    pub iframe_window: Option<(u32, u32)>,
    /// Optional tick from which another ability may cancel recovery.
    pub cancel_after_tick: Option<u32>,
    /// Optional hitstop freeze ticks applied when a hit lands.
    pub hitstop_ticks: u32,
}

impl AbilityFrameData {
    pub fn total_ticks(&self) -> u32 {
        self.startup_ticks
            .saturating_add(self.active_ticks)
            .saturating_add(self.recovery_ticks)
    }

    pub fn is_active_window(&self, elapsed: u32) -> bool {
        elapsed >= self.startup_ticks
            && elapsed < self.startup_ticks.saturating_add(self.active_ticks)
    }

    pub fn is_invulnerable(&self, elapsed: u32) -> bool {
        self.iframe_window
            .is_some_and(|(start, end)| elapsed >= start && elapsed < end)
    }

    pub fn can_cancel(&self, elapsed: u32) -> bool {
        self.cancel_after_tick.is_some_and(|c| elapsed >= c)
    }

    /// Maps `elapsed` tick into Soulsborne [`duel::SwingPhase`] for turn-rate limiting.
    pub fn swing_phase(&self, elapsed: u32) -> duel::SwingPhase {
        duel::SwingTurnRateCurve::phase_for_tick(elapsed, self.startup_ticks, self.active_ticks)
    }

    /// Evaluates the maximum yaw turn rate (`deg/s`) at `elapsed` using `curve`.
    pub fn swing_turn_rate_deg_s(&self, elapsed: u32, curve: &duel::SwingTurnRateCurve) -> f64 {
        curve.max_turn_rate_deg_s(self.swing_phase(elapsed))
    }
}

/// Attribute resource cost required to activate an ability (e.g., `Stamina >= 25`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourceCost {
    pub attribute: String,
    pub amount: f64,
}

fn default_ability_level() -> u32 {
    1
}

/// Declarative `GameplayAbility` specification (clean-room Rust adaptation of `UGameplayAbility` / `URPGGameplayAbility`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GameplayAbilitySpec {
    pub id: String,
    #[serde(default = "default_ability_level")]
    pub ability_level: u32,
    pub ability_tags: GameplayTagContainer,
    pub activation_required_tags: GameplayTagContainer,
    pub activation_blocked_tags: GameplayTagContainer,
    pub cancel_abilities_with_tags: GameplayTagContainer,
    pub cooldown_ticks: u32,
    /// Optional shared cooldown tags (e.g., `"Cooldown.Skill"`) checked and applied on activation.
    #[serde(default)]
    pub cooldown_tags: GameplayTagContainer,
    pub costs: Vec<ResourceCost>,
    pub frame_data: AbilityFrameData,
    pub on_activate_effects: Vec<GameplayEffect>,
    /// Timed combo/montage gameplay event triggers `(elapsed_tick, event_tag)` fired during `step_tick()`.
    #[serde(default)]
    pub event_triggers: Vec<(u32, GameplayTag)>,
    /// Event-tag -> `EffectContainer` map for melee hits, AoE skills, and projectiles.
    #[serde(default)]
    pub effect_containers: BTreeMap<GameplayTag, EffectContainer>,
}

/// Currently executing ability state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunningAbility {
    pub ability_id: String,
    pub elapsed_ticks: u32,
}

/// Bit-exact serializable snapshot for UE6/Verse-style `SpeculativeFrameBuffer` rollback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbilitySystemSnapshot {
    pub tick: u64,
    pub attributes: AttributeSet,
    pub loose_tags: GameplayTagContainer,
    pub active_effects: Vec<ActiveEffect>,
    pub cooldowns: BTreeMap<String, u32>,
    pub tag_cooldowns: BTreeMap<GameplayTag, (u32, u32)>,
    pub slotted_abilities: BTreeMap<String, String>,
    pub running_ability: Option<RunningAbility>,
    pub hitstop_remaining: u32,
    pub buffered_ability: Option<(String, u32)>,
    pub events: Vec<AbilityEvent>,
}

/// Per-entity Bevy `0.20` ECS Gameplay Ability System component.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AbilitySystemComponent {
    pub tick: u64,
    pub attributes: AttributeSet,
    pub loose_tags: GameplayTagContainer,
    pub granted_abilities: BTreeMap<String, GameplayAbilitySpec>,
    pub active_effects: Vec<ActiveEffect>,
    pub cooldowns: BTreeMap<String, u32>,
    /// Active tag-based cooldowns mapping `Cooldown.*` tag -> `(remaining_ticks, total_ticks)`.
    #[serde(default)]
    pub tag_cooldowns: BTreeMap<GameplayTag, (u32, u32)>,
    /// Slotted item-to-ability bindings (`slot_name -> ability_id`).
    #[serde(default)]
    pub slotted_abilities: BTreeMap<String, String>,
    pub running_ability: Option<RunningAbility>,
    pub hitstop_remaining: u32,
    /// `(ability_id, expiry_ticks)` for Soulsborne/fighting-game input buffering.
    pub buffered_ability: Option<(String, u32)>,
    /// Deterministic per-tick combat/attribute/lifecycle event queue.
    #[serde(default)]
    pub events: Vec<AbilityEvent>,
    /// Internal dirty flag, input hash, and reusable scratch buffers for zero-alloc recalculation.
    #[serde(skip)]
    attr_cache: AttributeCache,
}

impl AbilitySystemComponent {
    pub fn new(attributes: AttributeSet) -> Self {
        Self {
            attributes,
            ..Self::default()
        }
    }

    pub fn grant_ability(&mut self, spec: GameplayAbilitySpec) {
        self.granted_abilities.insert(spec.id.clone(), spec);
    }

    /// Revokes a granted ability, stopping it if currently running and unbinding any slots pointing to it.
    pub fn revoke_ability(&mut self, ability_id: &str) -> Option<GameplayAbilitySpec> {
        if self
            .running_ability
            .as_ref()
            .is_some_and(|r| r.ability_id == ability_id)
        {
            self.running_ability = None;
        }
        self.slotted_abilities.retain(|_, v| v != ability_id);
        self.granted_abilities.remove(ability_id)
    }

    /// Binds an equipment/hotbar slot (e.g., `"Weapon.0"`, `"Potion.0"`) to a granted ability ID.
    pub fn bind_slot_ability(&mut self, slot: impl Into<String>, ability_id: impl Into<String>) {
        self.slotted_abilities
            .insert(slot.into(), ability_id.into());
    }

    /// Unbinds an equipment/hotbar slot, returning the previously bound ability ID if any.
    pub fn unbind_slot_ability(&mut self, slot: &str) -> Option<String> {
        self.slotted_abilities.remove(slot)
    }

    /// Activates the ability currently bound to `slot`, returning the activated ability ID.
    pub fn try_activate_slot(&mut self, slot: &str) -> Result<String, AbilityError> {
        let ability_id = self
            .slotted_abilities
            .get(slot)
            .cloned()
            .ok_or_else(|| AbilityError::NotGranted(format!("slot:{slot}")))?;
        self.try_activate(&ability_id)?;
        Ok(ability_id)
    }

    /// Activates the first granted ability matching `tag` hierarchically (`Mirrors ActivateAbilitiesWithTags`).
    pub fn try_activate_by_tag(&mut self, tag: &GameplayTag) -> Result<String, AbilityError> {
        let ability_id = self
            .granted_abilities
            .values()
            .find(|spec| spec.ability_tags.has_tag(tag))
            .map(|spec| spec.id.clone())
            .ok_or_else(|| AbilityError::NotGranted(tag.as_str().to_string()))?;
        self.try_activate(&ability_id)?;
        Ok(ability_id)
    }

    /// Returns `(remaining_ticks, total_ticks)` for the longest active cooldown matching `query`.
    pub fn cooldown_remaining_for_tag(&self, query: &GameplayTag) -> Option<(u32, u32)> {
        self.tag_cooldowns
            .iter()
            .filter(|(t, (rem, _))| *rem > 0 && (t.matches(query) || query.matches(t)))
            .map(|(_, &pair)| pair)
            .max_by_key(|&(rem, _)| rem)
    }

    /// Drains all emitted `AbilityEvent`s in deterministic FIFO order.
    pub fn drain_events(&mut self) -> Vec<AbilityEvent> {
        std::mem::take(&mut self.events)
    }

    /// Computes all currently active tags (loose + active effects + running ability + dynamic i-frames).
    pub fn effective_tags(&self) -> GameplayTagContainer {
        let mut tags = self.loose_tags.clone();
        for eff in &self.active_effects {
            for t in eff.effect.granted_tags.iter() {
                tags.insert(t.clone());
            }
        }
        if let Some(running) = &self.running_ability
            && let Some(spec) = self.granted_abilities.get(&running.ability_id)
        {
            for t in spec.ability_tags.iter() {
                tags.insert(t.clone());
            }
            if spec.frame_data.is_invulnerable(running.elapsed_ticks) {
                tags.insert(GameplayTag::new("State.Invulnerable"));
            }
            if spec.frame_data.is_active_window(running.elapsed_ticks) {
                tags.insert(GameplayTag::new("State.Ability.Active"));
            }
        }
        tags
    }

    #[inline]
    fn mark_attributes_dirty(&mut self) {
        self.attr_cache.dirty = true;
    }

    #[inline]
    fn compute_attr_inputs_hash(&self) -> u64 {
        let mut h = mix_u64(FNV1A_OFFSET_BASIS, self.attributes.attributes.len() as u64);
        for (name, attr) in &self.attributes.attributes {
            h = mix_bytes(h, name.as_bytes());
            h = mix_u64(h, attr.base.to_bits());
            h = mix_u64(h, attr.current.to_bits());
            h = mix_u64(h, attr.min.to_bits());
            h = mix_u64(h, attr.max.to_bits());
            let flags = u64::from(attr.proportional_max_scaling)
                | (u64::from(attr.max_attribute.is_some()) << 1);
            h = mix_u64(h, flags);
            if let Some(max_name) = &attr.max_attribute {
                h = mix_bytes(h, max_name.as_bytes());
            }
        }
        let mut non_periodic_count = 0u64;
        for active in &self.active_effects {
            if active.effect.period_ticks.is_some_and(|p| p > 0) {
                continue;
            }
            non_periodic_count += 1;
            h = mix_u64(h, u64::from(active.stacks));
            h = mix_u64(h, active.effect.modifiers.len() as u64);
            for m in &active.effect.modifiers {
                h = mix_bytes(h, m.attribute.as_bytes());
                let op = match m.op {
                    ModifierOp::Add => 0u64,
                    ModifierOp::Multiply => 1u64,
                    ModifierOp::Override => 2u64,
                };
                h = mix_u64(h, op);
                h = mix_u64(h, m.magnitude.to_bits());
            }
        }
        mix_u64(h, non_periodic_count)
    }

    /// Recomputes `current` values of all attributes from `base` + active non-instant modifiers,
    /// using commutative accumulation `(base + sum(Add)) * prod(Multiply)` with a single final clamp
    /// per attribute, plus dynamic `max_attribute` clamping and proportional scaling
    /// (`AdjustAttributeForMaxChange`).
    pub fn recalculate_attributes(&mut self) {
        #[inline]
        fn apply_accum(base: f64, acc: ModifierAccum) -> f64 {
            if !acc.touched {
                return base;
            }
            if let Some(ov) = acc.override_val {
                return ov;
            }
            if acc.mul_prod == 0.0 {
                return 0.0;
            }
            let added = base + acc.add_sum;
            let scaled = added * acc.mul_prod;
            if scaled.is_nan() { base } else { scaled }
        }

        // Fast clean-cache path: if no internal mutator marked attributes dirty AND the
        // zero-alloc fingerprint of public `attributes` + non-periodic `active_effects` matches
        // the post-recalculation snapshot, skip all recomputation and allocations.
        if !self.attr_cache.dirty
            && self.compute_attr_inputs_hash() == self.attr_cache.cached_hash
        {
            return;
        }

        let n = self.attributes.attributes.len();
        if n == 0 {
            self.attr_cache.dirty = false;
            self.attr_cache.cached_hash = self.compute_attr_inputs_hash();
            return;
        }

        // Read-only gather phase: map sorted BTreeMap keys to `0..n` using borrowed `&str`
        // (stack-allocated for <= 32 attributes with zero heap allocations even on cold cache,
        // falling back to reusable `AttributeCache` scratch buffers for larger attribute sets).
        const STACK_ATTRS: usize = 32;

        #[inline]
        fn gather_recalc_inputs<'a>(
            attrs: &'a BTreeMap<String, AttributeValue>,
            active_effects: &[ActiveEffect],
            names: &mut [&'a str],
            old_currents: &mut [f64],
            accum: &mut [ModifierAccum],
            bound_kinds: &mut [BoundKind],
        ) -> bool {
            let mut has_bound = false;
            for (i, (key, attr)) in attrs.iter().enumerate() {
                names[i] = key.as_str();
                old_currents[i] = clamp_finite(attr.current, attr.min, attr.max);
                if attr.max_attribute.is_some() {
                    has_bound = true;
                }
            }

            if has_bound {
                for (i, attr) in attrs.values().enumerate() {
                    bound_kinds[i] = match attr.max_attribute.as_deref() {
                        None => BoundKind::Unbound,
                        Some(max_name) => match names.binary_search(&max_name) {
                            Ok(max_idx) => BoundKind::BoundTo(max_idx),
                            Err(_) => BoundKind::BoundMissing,
                        },
                    };
                }
            } else {
                bound_kinds.fill(BoundKind::Unbound);
            }

            // Accumulate non-periodic modifiers per attribute in commutative Sheet 4 order:
            // (base + sum(Add)) * prod(Multiply), then Override if present, clamped ONCE at the end.
            for active in active_effects {
                if active.effect.period_ticks.is_some_and(|p| p > 0) {
                    continue;
                }
                let stack_count = active.stacks.max(1);
                let stacks = stack_count as f64;
                for m in &active.effect.modifiers {
                    if !m.magnitude.is_finite() {
                        continue;
                    }
                    let Ok(idx) = names.binary_search(&m.attribute.as_str()) else {
                        continue;
                    };
                    let entry = &mut accum[idx];
                    entry.touched = true;
                    match m.op {
                        ModifierOp::Add => {
                            let delta = if stack_count == 1 {
                                m.magnitude
                            } else {
                                m.magnitude * stacks
                            };
                            if delta.is_finite() {
                                let next = entry.add_sum + delta;
                                if next.is_finite() {
                                    entry.add_sum = next;
                                }
                            }
                        }
                        ModifierOp::Multiply => {
                            let factor = if stack_count == 1 {
                                m.magnitude
                            } else {
                                m.magnitude.powf(stacks)
                            };
                            if factor.is_finite() {
                                let next = entry.mul_prod * factor;
                                if next.is_finite() {
                                    entry.mul_prod = next;
                                }
                            }
                        }
                        ModifierOp::Override => {
                            entry.override_val = Some(m.magnitude);
                        }
                    }
                }
            }

            has_bound
        }

        #[inline]
        fn apply_recalc_buffers(
            attrs: &mut BTreeMap<String, AttributeValue>,
            has_bound: bool,
            old_currents: &[f64],
            new_currents: &mut [f64],
            accum: &[ModifierAccum],
            bound_kinds: &[BoundKind],
            bound_state: &mut [u8],
        ) -> bool {
            let mut has_unstable_cycle = false;
            // Pass 1: sanitize bounds and recompute unbound attributes (including MaxHealth/MaxMana).
            for (i, attr) in attrs.values_mut().enumerate() {
                let (lo, hi) = sanitize_bounds(attr.min, attr.max);
                attr.min = lo;
                attr.max = hi;
                if bound_kinds[i] == BoundKind::Unbound {
                    attr.base = clamp_finite(attr.base, lo, hi);
                    let raw = apply_accum(attr.base, accum[i]);
                    attr.current = clamp_finite(raw, lo, hi);
                }
                new_currents[i] = attr.current;
            }

            // Pass 2 + Pass 3 (fused): adjust bound attributes proportionally when their
            // max_attribute changed, then apply non-periodic active modifiers and clamp ONCE
            // to the dynamic max. For chained dynamic bounds (`A -> B -> C`), evaluate in
            // dependency-ready order so a single call stabilizes the full chain without
            // double-scaling; if a cycle prevents completion, leave the cache dirty.
            if has_bound {
                let apply_bound = |attr: &mut AttributeValue,
                                   kind: BoundKind,
                                   acc: ModifierAccum,
                                   old_currents: &[f64],
                                   new_currents: &[f64]| {
                    let (lo, hi) = (attr.min, attr.max);
                    let (old_max, new_max) = match kind {
                        BoundKind::BoundTo(max_idx) => {
                            let new_m = Some(new_currents[max_idx])
                                .filter(|v| v.is_finite())
                                .unwrap_or(hi)
                                .max(lo);
                            let old_m = Some(old_currents[max_idx])
                                .filter(|v| v.is_finite())
                                .unwrap_or(new_m);
                            (old_m, new_m)
                        }
                        BoundKind::BoundMissing => {
                            let new_m = hi.max(lo);
                            (new_m, new_m)
                        }
                        BoundKind::Unbound => unreachable!(),
                    };

                    let clean_base = clamp_finite(attr.base, lo, hi.max(new_max));
                    if attr.proportional_max_scaling
                        && old_max > 0.0
                        && (new_max - old_max).abs() > f64::EPSILON
                    {
                        let prod = clean_base * new_max;
                        let scaled = if prod.is_finite() {
                            prod / old_max
                        } else {
                            clean_base * (new_max / old_max)
                        };
                        attr.base = if scaled.is_finite() {
                            clamp_finite(scaled, lo, new_max)
                        } else {
                            clamp_finite(clean_base, lo, new_max)
                        };
                    } else {
                        attr.base = clamp_finite(clean_base, lo, new_max);
                    }
                    let raw = apply_accum(attr.base, acc);
                    attr.current = clamp_finite(raw, lo, new_max);
                };

                let has_chained_bound = bound_kinds.iter().any(|&kind| {
                    matches!(kind, BoundKind::BoundTo(max_idx) if bound_kinds[max_idx] != BoundKind::Unbound)
                });

                if !has_chained_bound {
                    for (i, attr) in attrs.values_mut().enumerate() {
                        let kind = bound_kinds[i];
                        if kind == BoundKind::Unbound {
                            continue;
                        }
                        apply_bound(attr, kind, accum[i], old_currents, new_currents);
                        new_currents[i] = attr.current;
                    }
                } else {
                    let mut remaining = 0usize;
                    for (i, &kind) in bound_kinds.iter().enumerate() {
                        if kind == BoundKind::Unbound {
                            bound_state[i] = 1;
                        } else {
                            bound_state[i] = 0;
                            remaining += 1;
                        }
                    }

                    while remaining > 0 {
                        let mut progressed = false;
                        for (i, attr) in attrs.values_mut().enumerate() {
                            if bound_state[i] != 0 {
                                continue;
                            }
                            let kind = bound_kinds[i];
                            if let BoundKind::BoundTo(max_idx) = kind
                                && bound_state[max_idx] == 0
                            {
                                continue;
                            }
                            apply_bound(attr, kind, accum[i], old_currents, new_currents);
                            new_currents[i] = attr.current;
                            bound_state[i] = 1;
                            remaining -= 1;
                            progressed = true;
                        }
                        if !progressed {
                            break;
                        }
                    }

                    if remaining > 0 {
                        has_unstable_cycle = true;
                        for (i, attr) in attrs.values_mut().enumerate() {
                            if bound_state[i] != 0 {
                                continue;
                            }
                            let kind = bound_kinds[i];
                            apply_bound(attr, kind, accum[i], old_currents, new_currents);
                            new_currents[i] = attr.current;
                        }
                    }
                }
            }

            has_unstable_cycle
        }

        let has_unstable_cycle = if n <= STACK_ATTRS {
            let mut names = [""; STACK_ATTRS];
            let mut old_currents = [0.0_f64; STACK_ATTRS];
            let mut new_currents = [0.0_f64; STACK_ATTRS];
            let mut accum = [ModifierAccum::default(); STACK_ATTRS];
            let mut bound_kinds = [BoundKind::Unbound; STACK_ATTRS];
            let mut bound_state = [0_u8; STACK_ATTRS];
            let has_bound = gather_recalc_inputs(
                &self.attributes.attributes,
                &self.active_effects,
                &mut names[..n],
                &mut old_currents[..n],
                &mut accum[..n],
                &mut bound_kinds[..n],
            );
            apply_recalc_buffers(
                &mut self.attributes.attributes,
                has_bound,
                &old_currents[..n],
                &mut new_currents[..n],
                &accum[..n],
                &bound_kinds[..n],
                &mut bound_state[..n],
            )
        } else {
            let mut names = vec![""; n];
            let cache = &mut self.attr_cache;
            cache.old_currents.resize(n, 0.0);
            cache.new_currents.resize(n, 0.0);
            cache.accum.clear();
            cache.accum.resize(n, ModifierAccum::default());
            cache.bound_kinds.resize(n, BoundKind::Unbound);
            cache.bound_state.resize(n, 0);
            let has_bound = gather_recalc_inputs(
                &self.attributes.attributes,
                &self.active_effects,
                &mut names,
                &mut cache.old_currents[..n],
                &mut cache.accum[..n],
                &mut cache.bound_kinds[..n],
            );
            apply_recalc_buffers(
                &mut self.attributes.attributes,
                has_bound,
                &cache.old_currents[..n],
                &mut cache.new_currents[..n],
                &cache.accum[..n],
                &cache.bound_kinds[..n],
                &mut cache.bound_state[..n],
            )
        };

        self.attr_cache.dirty = has_unstable_cycle;
        self.attr_cache.cached_hash = if has_unstable_cycle {
            0
        } else {
            self.compute_attr_inputs_hash()
        };
    }

    /// Snapshots source attributes and tags into an outgoing `EffectSpec`.
    pub fn make_effect_spec(
        &self,
        effect: GameplayEffect,
        mut context: EffectContext,
        capture_attributes: &[&str],
    ) -> EffectSpec {
        let mut captured_source_attributes = BTreeMap::new();
        for &attr_name in capture_attributes {
            if let Some(val) = self.attributes.current(attr_name) {
                captured_source_attributes.insert(attr_name.to_string(), val);
            }
        }
        for tag in self.effective_tags().iter() {
            context.source_tags.insert(tag.clone());
        }
        EffectSpec {
            effect,
            context,
            captured_source_attributes,
            set_by_caller: BTreeMap::new(),
        }
    }

    /// Builds a snapshotted `EffectContainerSpec` for a granted ability's `EffectContainer`.
    pub fn make_effect_container_spec(
        &self,
        ability_id: &str,
        container_tag: &GameplayTag,
        event_payload: Option<&GameplayEventPayload>,
        override_level: Option<u32>,
    ) -> Option<EffectContainerSpec> {
        let spec = self.granted_abilities.get(ability_id)?;
        let container = spec.effect_containers.get(container_tag)?;
        let ability_level = override_level.unwrap_or(spec.ability_level);

        let mut target_data = TargetData::default();
        if let Some(payload) = event_payload {
            target_data.hit_point = payload.hit_point;
            target_data.hit_normal = payload.hit_normal;
            match container.target_selector {
                TargetSelector::UseOwner => {
                    if let Some(id) = payload.instigator_id {
                        target_data.target_ids.push(id);
                    }
                }
                TargetSelector::UseEventTarget => {
                    if let Some(id) = payload.target_id {
                        target_data.target_ids.push(id);
                    }
                }
                TargetSelector::AreaOfEffect { .. } => {
                    if let Some(id) = payload.target_id {
                        target_data.target_ids.push(id);
                    }
                }
            }
        }

        let capture_refs: Vec<&str> = container
            .capture_source_attributes
            .iter()
            .map(String::as_str)
            .collect();

        let effect_specs = container
            .effects
            .iter()
            .map(|eff| {
                let mut ctx = EffectContext {
                    instigator_id: event_payload.and_then(|p| p.instigator_id),
                    causer_id: event_payload.and_then(|p| p.instigator_id),
                    ability_level,
                    hit_point: target_data.hit_point,
                    hit_normal: target_data.hit_normal,
                    source_tags: spec.ability_tags.clone(),
                    source_id: Some(spec.id.clone()),
                };
                if let Some(payload) = event_payload {
                    for t in payload.source_tags.iter() {
                        ctx.source_tags.insert(t.clone());
                    }
                }
                let mut eff_spec = self.make_effect_spec(eff.clone(), ctx, &capture_refs);
                if let Some(payload) = event_payload
                    && payload.magnitude != 0.0
                {
                    eff_spec
                        .set_by_caller
                        .insert("Damage".to_string(), payload.magnitude);
                }
                eff_spec
            })
            .collect();

        Some(EffectContainerSpec {
            target_selector: container.target_selector.clone(),
            target_data,
            effect_specs,
        })
    }

    /// Applies every snapshotted `EffectSpec` in a container spec onto `target`.
    pub fn apply_effect_container_spec_to_target(
        container_spec: &EffectContainerSpec,
        target: &mut AbilitySystemComponent,
        execution: Option<&dyn ExecutionCalculation>,
    ) {
        for eff_spec in &container_spec.effect_specs {
            target.apply_effect_spec(eff_spec, execution);
        }
    }

    /// Applies an instant, duration, or infinite `GameplayEffect` with default context.
    pub fn apply_effect(&mut self, effect: GameplayEffect) {
        self.apply_effect_with_context(effect, &EffectContext::default());
    }

    /// Applies a `GameplayEffect` with explicit `EffectContext` (including optional `source_id`).
    pub fn apply_effect_with_context(&mut self, mut effect: GameplayEffect, context: &EffectContext) {
        let effect_id = effect.id.clone();
        let source_id = context.source_id.clone();
        // Zero-period effects are normalized to non-periodic (`None`) so they never fire phantom 1-tick pulses.
        effect.period_ticks = effect.period_ticks.filter(|&p| p > 0);
        let applied_stacks = match effect.duration {
            EffectDuration::Instant => {
                self.apply_instant_modifiers(&effect.modifiers, context);
                1
            }
            EffectDuration::Duration { ticks: 0 } => {
                // Zero-tick duration effects must not insert a phantom 1-tick active effect.
                self.recalculate_attributes();
                return;
            }
            EffectDuration::Duration { ticks } => {
                if let Some(existing) = self
                    .active_effects
                    .iter_mut()
                    .find(|e| e.effect.id == effect.id && e.source_id == source_id)
                {
                    existing.stacks = existing
                        .stacks
                        .saturating_add(1)
                        .min(effect.max_stacks.max(1));
                    existing.remaining_ticks = Some(ticks);
                    existing.stacks
                } else {
                    self.active_effects.push(ActiveEffect {
                        ticks_until_period: effect.period_ticks,
                        remaining_ticks: Some(ticks),
                        effect,
                        stacks: 1,
                        source_id: source_id.clone(),
                    });
                    1
                }
            }
            EffectDuration::Infinite => {
                if let Some(existing) = self
                    .active_effects
                    .iter_mut()
                    .find(|e| e.effect.id == effect.id && e.source_id == source_id)
                {
                    existing.stacks = existing
                        .stacks
                        .saturating_add(1)
                        .min(effect.max_stacks.max(1));
                    existing.stacks
                } else {
                    self.active_effects.push(ActiveEffect {
                        ticks_until_period: effect.period_ticks,
                        remaining_ticks: None,
                        effect,
                        stacks: 1,
                        source_id: source_id.clone(),
                    });
                    1
                }
            }
        };
        self.events.push(AbilityEvent::EffectApplied {
            effect_id,
            stacks: applied_stacks,
            source_id,
        });
        self.mark_attributes_dirty();
        self.recalculate_attributes();
    }

    /// Applies a snapshotted `EffectSpec`, optionally running a custom `ExecutionCalculation`
    /// (such as `RpgDamageExecution`) against this target's live attributes.
    pub fn apply_effect_spec(
        &mut self,
        spec: &EffectSpec,
        execution: Option<&dyn ExecutionCalculation>,
    ) {
        if let Some(calc) = execution {
            let computed_mods = calc.execute(spec, self);
            if !computed_mods.is_empty() {
                self.apply_instant_modifiers(&computed_mods, &spec.context);
                self.events.push(AbilityEvent::EffectApplied {
                    effect_id: spec.effect.id.clone(),
                    stacks: 1,
                    source_id: spec.context.source_id.clone(),
                });
                self.mark_attributes_dirty();
                self.recalculate_attributes();
                return;
            }
        }
        self.apply_effect_with_context(spec.effect.clone(), &spec.context);
    }

    /// Removes all active effects granting any tag matching `tag` hierarchically.
    pub fn remove_effects_by_tag(&mut self, tag: &GameplayTag) -> usize {
        let mut removed = Vec::new();
        self.active_effects.retain(|active| {
            if active.effect.granted_tags.has_tag(tag) {
                removed.push((active.effect.id.clone(), active.source_id.clone()));
                false
            } else {
                true
            }
        });
        let count = removed.len();
        for (effect_id, source_id) in removed {
            self.events.push(AbilityEvent::EffectExpired {
                effect_id,
                source_id,
            });
        }
        if count > 0 {
            self.mark_attributes_dirty();
            self.recalculate_attributes();
        }
        count
    }

    /// Removes all active effects originating from `source_id` (e.g., on item unequip or level refresh).
    pub fn remove_effects_by_source(&mut self, source_id: &str) -> usize {
        let mut removed = Vec::new();
        self.active_effects.retain(|active| {
            if active.source_id.as_deref() == Some(source_id) {
                removed.push((active.effect.id.clone(), active.source_id.clone()));
                false
            } else {
                true
            }
        });
        let count = removed.len();
        for (effect_id, src) in removed {
            self.events.push(AbilityEvent::EffectExpired {
                effect_id,
                source_id: src,
            });
        }
        if count > 0 {
            self.mark_attributes_dirty();
            self.recalculate_attributes();
        }
        count
    }

    fn apply_instant_modifiers(
        &mut self,
        modifiers: &[AttributeModifier],
        context: &EffectContext,
    ) {
        self.mark_attributes_dirty();
        let mut pending_damage = 0.0_f64;

        for m in modifiers {
            if !m.magnitude.is_finite() {
                continue;
            }
            if m.attribute == "Damage" {
                let next = match m.op {
                    ModifierOp::Add => pending_damage + m.magnitude,
                    ModifierOp::Multiply => pending_damage * m.magnitude,
                    ModifierOp::Override => m.magnitude,
                };
                if next.is_finite() {
                    pending_damage = next;
                }
                if let Some(dmg_attr) = self.attributes.attributes.get_mut("Damage") {
                    dmg_attr.base = 0.0;
                    dmg_attr.current = 0.0;
                }
                continue;
            }

            let Some(eff_max) = self.attributes.effective_max(&m.attribute) else {
                continue;
            };

            if let Some(attr) = self.attributes.attributes.get_mut(&m.attribute) {
                let (lo, hi) = sanitize_bounds(attr.min, attr.max);
                attr.min = lo;
                attr.max = hi;
                let eff_hi = eff_max.max(lo);
                let old_val = clamp_finite(attr.base, lo, eff_hi);
                let candidate = match m.op {
                    ModifierOp::Add => old_val + m.magnitude,
                    ModifierOp::Multiply => old_val * m.magnitude,
                    ModifierOp::Override => m.magnitude,
                };
                attr.base = if candidate.is_nan() {
                    old_val
                } else {
                    clamp_finite(candidate, lo, eff_hi)
                };
                let new_val = attr.base;
                if (new_val - old_val).abs() > f64::EPSILON {
                    self.events.push(AbilityEvent::AttributeChanged {
                        attribute: m.attribute.clone(),
                        old_value: old_val,
                        new_value: new_val,
                        delta: new_val - old_val,
                        source_tags: context.source_tags.clone(),
                    });
                }
            }
        }

        // Meta-attribute `Damage` post-effect execution (`Mirrors URPGAttributeSet::PostGameplayEffectExecute`).
        if pending_damage.is_finite() && pending_damage > 0.0 {
            let immune_tag = GameplayTag::new("Status.DamageImmune");
            let is_immune = self.loose_tags.has_tag(&immune_tag)
                || self
                    .active_effects
                    .iter()
                    .any(|e| e.effect.granted_tags.has_tag(&immune_tag))
                || self.running_ability.as_ref().is_some_and(|r| {
                    self.granted_abilities
                        .get(&r.ability_id)
                        .is_some_and(|spec| spec.ability_tags.has_tag(&immune_tag))
                });
            let applied_damage = if is_immune { 0.0 } else { pending_damage };

            if applied_damage.is_finite()
                && applied_damage > 0.0
                && let Some(eff_max) = self.attributes.effective_max("Health")
                && let Some(health) = self.attributes.attributes.get_mut("Health")
            {
                let (lo, hi) = sanitize_bounds(health.min, health.max);
                health.min = lo;
                health.max = hi;
                let eff_hi = eff_max.max(lo);
                let old_val = clamp_finite(health.base, lo, eff_hi);
                health.base = clamp_finite(old_val - applied_damage, lo, eff_hi);
                let new_val = health.base;
                self.events.push(AbilityEvent::Damaged {
                    amount: applied_damage,
                    instigator_id: context.instigator_id,
                    causer_id: context.causer_id,
                    hit_point: context.hit_point,
                    source_tags: context.source_tags.clone(),
                });
                if (new_val - old_val).abs() > f64::EPSILON {
                    self.events.push(AbilityEvent::AttributeChanged {
                        attribute: "Health".to_string(),
                        old_value: old_val,
                        new_value: new_val,
                        delta: new_val - old_val,
                        source_tags: context.source_tags.clone(),
                    });
                }
            }
        }
    }

    /// Dispatches a gameplay event (`Mirrors UAbilitySystemComponent::HandleGameplayEvent`).
    ///
    /// Records `AbilityEvent::GameplayEventReceived` and, if the currently running ability
    /// defines a `TargetSelector::UseOwner` `EffectContainer` for `tag`, applies it immediately.
    pub fn send_gameplay_event(&mut self, tag: GameplayTag, payload: GameplayEventPayload) {
        self.events.push(AbilityEvent::GameplayEventReceived {
            tag: tag.clone(),
            payload: payload.clone(),
        });

        if let Some(running) = self.running_ability.clone()
            && let Some(container_spec) =
                self.make_effect_container_spec(&running.ability_id, &tag, Some(&payload), None)
            && container_spec.target_selector == TargetSelector::UseOwner
        {
            for eff_spec in &container_spec.effect_specs {
                self.apply_effect_spec(eff_spec, None);
            }
        }
    }

    /// Buffers an ability request for `buffer_ticks` so inputs pressed slightly before recovery ends still fire.
    pub fn buffer_ability(&mut self, ability_id: impl Into<String>, buffer_ticks: u32) {
        self.buffered_ability = Some((ability_id.into(), buffer_ticks));
    }

    /// Attempts to activate a granted ability, checking tags, cooldowns, costs, and cancel windows.
    pub fn try_activate(&mut self, ability_id: &str) -> Result<(), AbilityError> {
        let spec = self
            .granted_abilities
            .get(ability_id)
            .cloned()
            .ok_or_else(|| AbilityError::NotGranted(ability_id.to_string()))?;

        if let Some(&rem) = self.cooldowns.get(ability_id)
            && rem > 0
        {
            return Err(AbilityError::OnCooldown(ability_id.to_string(), rem));
        }

        for cd_tag in spec.cooldown_tags.iter() {
            if let Some((rem, _)) = self.cooldown_remaining_for_tag(cd_tag) {
                return Err(AbilityError::OnCooldown(ability_id.to_string(), rem));
            }
        }

        if let Some(running) = &self.running_ability {
            let can_cancel_current =
                self.granted_abilities
                    .get(&running.ability_id)
                    .is_some_and(|cur| {
                        cur.frame_data.can_cancel(running.elapsed_ticks)
                            || cur
                                .ability_tags
                                .first_matching(&spec.cancel_abilities_with_tags)
                                .is_some()
                    });
            if !can_cancel_current {
                return Err(AbilityError::CannotInterrupt(
                    ability_id.to_string(),
                    running.ability_id.clone(),
                ));
            }
        }

        let tags = self.effective_tags();
        if let Some(blocked) = tags.first_matching(&spec.activation_blocked_tags) {
            return Err(AbilityError::BlockedByTag(
                ability_id.to_string(),
                blocked.as_str().to_string(),
            ));
        }
        for req in spec.activation_required_tags.iter() {
            if !tags.has_tag(req) {
                return Err(AbilityError::MissingRequiredTag(
                    ability_id.to_string(),
                    req.as_str().to_string(),
                ));
            }
        }

        // Validate and aggregate duplicate attribute costs atomically before checking affordability.
        let mut aggregated_costs: BTreeMap<&str, f64> = BTreeMap::new();
        for cost in &spec.costs {
            if !cost.amount.is_finite() || cost.amount < 0.0 {
                return Err(AbilityError::InvalidCost(
                    ability_id.to_string(),
                    cost.attribute.clone(),
                ));
            }
            let total = aggregated_costs
                .entry(cost.attribute.as_str())
                .or_insert(0.0);
            let next = *total + cost.amount;
            if !next.is_finite() {
                return Err(AbilityError::InvalidCost(
                    ability_id.to_string(),
                    cost.attribute.clone(),
                ));
            }
            *total = next;
        }

        for (&attr_name, &total_cost) in &aggregated_costs {
            let avail = self.attributes.current(attr_name).unwrap_or(0.0);
            if !avail.is_finite() || avail < total_cost {
                return Err(AbilityError::InsufficientResource(
                    ability_id.to_string(),
                    attr_name.to_string(),
                ));
            }
        }

        let act_ctx = EffectContext {
            ability_level: spec.ability_level,
            source_tags: spec.ability_tags.clone(),
            source_id: Some(spec.id.clone()),
            ..EffectContext::default()
        };

        // Commit costs, cooldowns (per-ability + tag-based), running state, and activation effects.
        for (attr_name, total_cost) in aggregated_costs {
            if total_cost > 0.0 {
                self.apply_instant_modifiers(
                    &[AttributeModifier {
                        attribute: attr_name.to_string(),
                        op: ModifierOp::Add,
                        magnitude: -total_cost,
                    }],
                    &act_ctx,
                );
            }
        }
        if spec.cooldown_ticks > 0 {
            self.cooldowns.insert(spec.id.clone(), spec.cooldown_ticks);
            for cd_tag in spec.cooldown_tags.iter() {
                self.tag_cooldowns
                    .insert(cd_tag.clone(), (spec.cooldown_ticks, spec.cooldown_ticks));
            }
        }
        for eff in &spec.on_activate_effects {
            self.apply_effect_with_context(eff.clone(), &act_ctx);
        }
        if spec.frame_data.total_ticks() > 0 {
            self.running_ability = Some(RunningAbility {
                ability_id: spec.id.clone(),
                elapsed_ticks: 0,
            });
        } else {
            // 0-frame instant abilities complete immediately without wedging `running_ability`.
            let zero_triggers: Vec<GameplayTag> = spec
                .event_triggers
                .iter()
                .filter_map(|(t, tag)| (*t == 0).then(|| tag.clone()))
                .collect();
            if zero_triggers.is_empty() {
                self.running_ability = None;
            } else {
                self.running_ability = Some(RunningAbility {
                    ability_id: spec.id.clone(),
                    elapsed_ticks: 0,
                });
                for tag in zero_triggers {
                    self.send_gameplay_event(
                        tag,
                        GameplayEventPayload {
                            source_tags: spec.ability_tags.clone(),
                            ..GameplayEventPayload::default()
                        },
                    );
                }
                self.running_ability = None;
            }
        }
        self.recalculate_attributes();
        Ok(())
    }

    /// Unconditionally cancels the currently running ability regardless of `cancel_after_tick`
    /// (used by DMC5 Enemy-Step jump-cancels or hard combat interrupts).
    pub fn force_cancel_running_ability(&mut self) -> Option<RunningAbility> {
        self.running_ability.take()
    }

    /// Triggers hitstop freeze frames (e.g., on melee impact).
    pub fn trigger_hitstop(&mut self, ticks: u32) {
        self.hitstop_remaining = self.hitstop_remaining.max(ticks);
    }

    /// Zero-allocation helper to apply a periodic active effect's scaled modifiers directly
    /// from `self.active_effects[idx]`, cloning strings/tags only when an event is actually emitted.
    fn apply_periodic_effect_at(&mut self, idx: usize) {
        let stacks = self.active_effects[idx].stacks.max(1) as f64;
        let mod_len = self.active_effects[idx].effect.modifiers.len();
        let mut pending_damage = 0.0_f64;
        let mut any_attr_mutated = false;

        for mi in 0..mod_len {
            let m = &self.active_effects[idx].effect.modifiers[mi];
            if !m.magnitude.is_finite() {
                continue;
            }
            let scaled_mag = match m.op {
                ModifierOp::Add => m.magnitude * stacks,
                ModifierOp::Multiply => m.magnitude.powf(stacks),
                ModifierOp::Override => m.magnitude,
            };
            if !scaled_mag.is_finite() {
                continue;
            }
            let op = m.op;
            if m.attribute == "Damage" {
                let next = match op {
                    ModifierOp::Add => pending_damage + scaled_mag,
                    ModifierOp::Multiply => pending_damage * scaled_mag,
                    ModifierOp::Override => scaled_mag,
                };
                if next.is_finite() {
                    pending_damage = next;
                }
                if let Some(dmg_attr) = self.attributes.attributes.get_mut("Damage") {
                    if dmg_attr.base != 0.0 || dmg_attr.current != 0.0 {
                        any_attr_mutated = true;
                    }
                    dmg_attr.base = 0.0;
                    dmg_attr.current = 0.0;
                }
                continue;
            }

            let attr_name = self.active_effects[idx].effect.modifiers[mi].attribute.as_str();
            let Some(eff_max) = self.attributes.effective_max(attr_name) else {
                continue;
            };
            if let Some(attr) = self.attributes.attributes.get_mut(attr_name) {
                let prev_min = attr.min.to_bits();
                let prev_max = attr.max.to_bits();
                let prev_base = attr.base.to_bits();
                let (lo, hi) = sanitize_bounds(attr.min, attr.max);
                attr.min = lo;
                attr.max = hi;
                let eff_hi = eff_max.max(lo);
                let old_val = clamp_finite(attr.base, lo, eff_hi);
                let candidate = match op {
                    ModifierOp::Add => old_val + scaled_mag,
                    ModifierOp::Multiply => old_val * scaled_mag,
                    ModifierOp::Override => scaled_mag,
                };
                attr.base = if candidate.is_nan() {
                    old_val
                } else {
                    clamp_finite(candidate, lo, eff_hi)
                };
                let new_val = attr.base;
                if attr.min.to_bits() != prev_min
                    || attr.max.to_bits() != prev_max
                    || attr.base.to_bits() != prev_base
                {
                    any_attr_mutated = true;
                }
                if (new_val - old_val).abs() > f64::EPSILON {
                    let name_owned = self.active_effects[idx].effect.modifiers[mi].attribute.clone();
                    let source_tags = self.active_effects[idx].effect.granted_tags.clone();
                    self.events.push(AbilityEvent::AttributeChanged {
                        attribute: name_owned,
                        old_value: old_val,
                        new_value: new_val,
                        delta: new_val - old_val,
                        source_tags,
                    });
                }
            }
        }

        if pending_damage.is_finite() && pending_damage > 0.0 {
            let immune_tag = GameplayTag::new("Status.DamageImmune");
            // Effects at `j < idx` have already decremented `remaining_ticks` in `step_tick`
            // (`Some(0)` means expiring this tick; `Some(1)` is still alive), whereas effects
            // at `j >= idx` have not yet decremented (`Some(0 | 1)` means expiring this tick).
            let is_immune = self.loose_tags.has_tag(&immune_tag)
                || self.active_effects.iter().enumerate().any(|(j, e)| {
                    let alive = if j < idx {
                        e.remaining_ticks != Some(0)
                    } else {
                        !matches!(e.remaining_ticks, Some(0 | 1))
                    };
                    alive && e.effect.granted_tags.has_tag(&immune_tag)
                })
                || self.running_ability.as_ref().is_some_and(|r| {
                    self.granted_abilities
                        .get(&r.ability_id)
                        .is_some_and(|spec| spec.ability_tags.has_tag(&immune_tag))
                });
            let applied_damage = if is_immune { 0.0 } else { pending_damage };

            if applied_damage.is_finite()
                && applied_damage > 0.0
                && let Some(eff_max) = self.attributes.effective_max("Health")
                && let Some(health) = self.attributes.attributes.get_mut("Health")
            {
                let (lo, hi) = sanitize_bounds(health.min, health.max);
                health.min = lo;
                health.max = hi;
                let eff_hi = eff_max.max(lo);
                let old_val = clamp_finite(health.base, lo, eff_hi);
                health.base = clamp_finite(old_val - applied_damage, lo, eff_hi);
                let new_val = health.base;
                any_attr_mutated = true;
                let source_tags = self.active_effects[idx].effect.granted_tags.clone();
                self.events.push(AbilityEvent::Damaged {
                    amount: applied_damage,
                    instigator_id: None,
                    causer_id: None,
                    hit_point: None,
                    source_tags: source_tags.clone(),
                });
                if (new_val - old_val).abs() > f64::EPSILON {
                    self.events.push(AbilityEvent::AttributeChanged {
                        attribute: "Health".to_string(),
                        old_value: old_val,
                        new_value: new_val,
                        delta: new_val - old_val,
                        source_tags,
                    });
                }
            }
        }

        if any_attr_mutated {
            self.mark_attributes_dirty();
        }
    }

    /// Advances the ability system by one deterministic simulation tick.
    pub fn step_tick(&mut self) {
        self.tick = self.tick.saturating_add(1);

        if self.hitstop_remaining > 0 {
            self.hitstop_remaining -= 1;
            return;
        }

        // Tick per-ability and tag-based cooldowns.
        if !self.cooldowns.is_empty() {
            self.cooldowns.retain(|_, rem| {
                if *rem > 0 {
                    *rem -= 1;
                }
                *rem > 0
            });
        }
        if !self.tag_cooldowns.is_empty() {
            self.tag_cooldowns.retain(|_, (rem, _)| {
                if *rem > 0 {
                    *rem -= 1;
                }
                *rem > 0
            });
        }

        // Tick active effects & periodic triggers without per-tick cloning of modifiers/tags.
        let mut effects_changed = false;
        let mut any_expiring = false;
        for idx in 0..self.active_effects.len() {
            let period_opt = self.active_effects[idx].effect.period_ticks.filter(|&p| p > 0);
            if let Some(period) = period_opt {
                if let Some(p_rem) = self.active_effects[idx].ticks_until_period.as_mut() {
                    if *p_rem <= 1 {
                        *p_rem = period;
                        self.apply_periodic_effect_at(idx);
                    } else {
                        *p_rem -= 1;
                    }
                }
            } else if self.active_effects[idx].effect.period_ticks.is_some()
                || self.active_effects[idx].ticks_until_period.is_some()
            {
                if self.active_effects[idx].effect.period_ticks.is_some() {
                    effects_changed = true;
                }
                self.active_effects[idx].effect.period_ticks = None;
                self.active_effects[idx].ticks_until_period = None;
            }
            if let Some(rem) = self.active_effects[idx].remaining_ticks.as_mut() {
                if *rem <= 1 {
                    *rem = 0;
                    any_expiring = true;
                } else {
                    *rem -= 1;
                }
            }
        }
        if any_expiring {
            effects_changed = true;
            let events = &mut self.events;
            self.active_effects.retain(|active| {
                if active.remaining_ticks == Some(0) {
                    events.push(AbilityEvent::EffectExpired {
                        effect_id: active.effect.id.clone(),
                        source_id: active.source_id.clone(),
                    });
                    false
                } else {
                    true
                }
            });
        }
        if effects_changed {
            self.mark_attributes_dirty();
        }

        // Advance running ability frame counter and fire timed combo event triggers.
        let mut triggered_events: Vec<(GameplayTag, GameplayEventPayload)> = Vec::new();
        if let Some(running) = &mut self.running_ability {
            running.elapsed_ticks = running.elapsed_ticks.saturating_add(1);
            if let Some(spec) = self.granted_abilities.get(&running.ability_id) {
                for (trigger_tick, tag) in &spec.event_triggers {
                    if *trigger_tick == running.elapsed_ticks {
                        triggered_events.push((
                            tag.clone(),
                            GameplayEventPayload {
                                source_tags: spec.ability_tags.clone(),
                                ..GameplayEventPayload::default()
                            },
                        ));
                    }
                }
                if running.elapsed_ticks >= spec.frame_data.total_ticks() {
                    self.running_ability = None;
                }
            } else {
                self.running_ability = None;
            }
        }
        for (tag, payload) in triggered_events {
            self.send_gameplay_event(tag, payload);
        }

        // Attempt buffered ability activation if window opened.
        if let Some((buffered_id, rem)) = self.buffered_ability.clone() {
            if self.try_activate(&buffered_id).is_ok() || rem <= 1 {
                self.buffered_ability = None;
            } else {
                self.buffered_ability = Some((buffered_id, rem - 1));
            }
        }

        self.recalculate_attributes();
    }

    /// Computes a deterministic 64-bit FNV-1a digest over the canonical simulation state
    /// (tick counter, hitstop, sorted attributes with `-0.0 -> +0.0` normalization, loose tags,
    /// active effects, cooldowns, running ability, buffered ability, and slotted abilities).
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        h = fnv1a_bytes(h, &self.tick.to_le_bytes());
        h = fnv1a_bytes(h, &self.hitstop_remaining.to_le_bytes());

        // Attributes (BTreeMap -> deterministic key order).
        h = fnv1a_bytes(h, &(self.attributes.attributes.len() as u64).to_le_bytes());
        for (name, val) in &self.attributes.attributes {
            h = fnv1a_str(h, name);
            h = fnv1a_f64(h, val.base);
            h = fnv1a_f64(h, val.current);
            h = fnv1a_f64(h, val.min);
            h = fnv1a_f64(h, val.max);
            h = fnv1a_opt_str(h, val.max_attribute.as_deref());
            h = fnv1a_bytes(h, &[u8::from(val.proportional_max_scaling)]);
        }

        // Loose tags (BTreeSet -> deterministic order).
        h = fnv1a_bytes(h, &(self.loose_tags.len() as u64).to_le_bytes());
        for tag in self.loose_tags.iter() {
            h = fnv1a_str(h, tag.as_str());
        }

        // Active effects.
        h = fnv1a_bytes(h, &(self.active_effects.len() as u64).to_le_bytes());
        for active in &self.active_effects {
            h = fnv1a_str(h, &active.effect.id);
            h = fnv1a_opt_str(h, active.source_id.as_deref());
            h = fnv1a_bytes(h, &active.stacks.to_le_bytes());
            h = fnv1a_opt_u32(h, active.remaining_ticks);
            h = fnv1a_opt_u32(h, active.ticks_until_period);
            h = fnv1a_opt_u32(h, active.effect.period_ticks);
            h = fnv1a_bytes(h, &active.effect.max_stacks.to_le_bytes());
            match active.effect.duration {
                EffectDuration::Instant => h = fnv1a_bytes(h, &[0]),
                EffectDuration::Duration { ticks } => {
                    h = fnv1a_bytes(h, &[1]);
                    h = fnv1a_bytes(h, &ticks.to_le_bytes());
                }
                EffectDuration::Infinite => h = fnv1a_bytes(h, &[2]),
            }
            h = fnv1a_bytes(h, &(active.effect.granted_tags.len() as u64).to_le_bytes());
            for tag in active.effect.granted_tags.iter() {
                h = fnv1a_str(h, tag.as_str());
            }
            h = fnv1a_bytes(h, &(active.effect.modifiers.len() as u64).to_le_bytes());
            for m in &active.effect.modifiers {
                h = fnv1a_str(h, &m.attribute);
                let op_byte = match m.op {
                    ModifierOp::Add => 0_u8,
                    ModifierOp::Multiply => 1_u8,
                    ModifierOp::Override => 2_u8,
                };
                h = fnv1a_bytes(h, &[op_byte]);
                h = fnv1a_f64(h, m.magnitude);
            }
        }

        // Cooldowns (BTreeMap -> deterministic order).
        h = fnv1a_bytes(h, &(self.cooldowns.len() as u64).to_le_bytes());
        for (id, &rem) in &self.cooldowns {
            h = fnv1a_str(h, id);
            h = fnv1a_bytes(h, &rem.to_le_bytes());
        }
        h = fnv1a_bytes(h, &(self.tag_cooldowns.len() as u64).to_le_bytes());
        for (tag, &(rem, total)) in &self.tag_cooldowns {
            h = fnv1a_str(h, tag.as_str());
            h = fnv1a_bytes(h, &rem.to_le_bytes());
            h = fnv1a_bytes(h, &total.to_le_bytes());
        }

        // Running ability.
        match &self.running_ability {
            Some(running) => {
                h = fnv1a_bytes(h, &[1]);
                h = fnv1a_str(h, &running.ability_id);
                h = fnv1a_bytes(h, &running.elapsed_ticks.to_le_bytes());
            }
            None => {
                h = fnv1a_bytes(h, &[0]);
            }
        }

        // Buffered ability.
        match &self.buffered_ability {
            Some((id, rem)) => {
                h = fnv1a_bytes(h, &[1]);
                h = fnv1a_str(h, id);
                h = fnv1a_bytes(h, &rem.to_le_bytes());
            }
            None => {
                h = fnv1a_bytes(h, &[0]);
            }
        }

        // Slotted abilities (BTreeMap -> deterministic order).
        h = fnv1a_bytes(h, &(self.slotted_abilities.len() as u64).to_le_bytes());
        for (slot, ability_id) in &self.slotted_abilities {
            h = fnv1a_str(h, slot);
            h = fnv1a_str(h, ability_id);
        }

        h
    }

    /// Captures a bit-exact rollback snapshot.
    pub fn snapshot(&self) -> AbilitySystemSnapshot {
        AbilitySystemSnapshot {
            tick: self.tick,
            attributes: self.attributes.clone(),
            loose_tags: self.loose_tags.clone(),
            active_effects: self.active_effects.clone(),
            cooldowns: self.cooldowns.clone(),
            tag_cooldowns: self.tag_cooldowns.clone(),
            slotted_abilities: self.slotted_abilities.clone(),
            running_ability: self.running_ability.clone(),
            hitstop_remaining: self.hitstop_remaining,
            buffered_ability: self.buffered_ability.clone(),
            events: self.events.clone(),
        }
    }

    /// Restores a bit-exact rollback snapshot.
    pub fn restore(&mut self, snap: AbilitySystemSnapshot) {
        self.tick = snap.tick;
        self.attributes = snap.attributes;
        self.loose_tags = snap.loose_tags;
        self.active_effects = snap.active_effects;
        self.cooldowns = snap.cooldowns;
        self.tag_cooldowns = snap.tag_cooldowns;
        self.slotted_abilities = snap.slotted_abilities;
        self.running_ability = snap.running_ability;
        self.hitstop_remaining = snap.hitstop_remaining;
        self.buffered_ability = snap.buffered_ability;
        self.events = snap.events;
        self.mark_attributes_dirty();
        self.recalculate_attributes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resting_attributes_notice_direct_edits_and_dynamic_clamps() {
        let mut asc = sample_rpg_asc();
        asc.attributes.attributes.get_mut("Health").unwrap().base = 60.0;
        asc.step_tick();
        assert_eq!(asc.attributes.current("Health"), Some(60.0));
        asc.attributes.attributes.get_mut("MaxHealth").unwrap().base = 50.0;
        asc.step_tick();
        assert_eq!(asc.attributes.current("Health"), Some(30.0));
        // A restored snapshot can be internally equal but above a bound.
        let hp = asc.attributes.attributes.get_mut("Health").unwrap();
        hp.base = 90.0;
        hp.current = 90.0;
        asc.step_tick();
        assert_eq!(asc.attributes.current("Health"), Some(50.0));
        let before = asc.attributes.clone();
        asc.step_tick();
        assert_eq!(asc.attributes, before);
    }

    #[test]
    fn chained_dynamic_bounds_stabilize_and_match_restore() {
        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 1000.0);
        attrs.define("MaxHealth", 100.0, 0.0, 1000.0);
        attrs.define("Limit", 100.0, 0.0, 1000.0);
        attrs.bind_max_attribute_with_scaling("Health", "MaxHealth", false);
        attrs.bind_max_attribute_with_scaling("MaxHealth", "Limit", false);
        let mut asc = AbilitySystemComponent::new(attrs);
        asc.recalculate_attributes();

        asc.attributes.attributes.get_mut("Limit").unwrap().base = 50.0;
        asc.recalculate_attributes();
        assert_eq!(asc.attributes.current("MaxHealth"), Some(50.0));
        assert_eq!(asc.attributes.current("Health"), Some(50.0));

        let snap = asc.snapshot();
        asc.recalculate_attributes();
        assert_eq!(asc.attributes.current("Health"), Some(50.0));

        let mut restored = asc.clone();
        restored.restore(snap);
        assert_eq!(restored.attributes.current("MaxHealth"), Some(50.0));
        assert_eq!(restored.attributes.current("Health"), Some(50.0));

        // Proportional 3-level chain scales each level once without double scaling.
        let mut p_attrs = AttributeSet::new();
        p_attrs.define("Health", 80.0, 0.0, 1000.0);
        p_attrs.define("MaxHealth", 100.0, 0.0, 1000.0);
        p_attrs.define("Limit", 100.0, 0.0, 1000.0);
        p_attrs.bind_max_attribute("Health", "MaxHealth");
        p_attrs.bind_max_attribute("MaxHealth", "Limit");
        let mut p_asc = AbilitySystemComponent::new(p_attrs);
        p_asc.recalculate_attributes();
        p_asc.attributes.attributes.get_mut("Limit").unwrap().base = 50.0;
        p_asc.recalculate_attributes();
        assert_eq!(p_asc.attributes.current("MaxHealth"), Some(50.0));
        assert_eq!(p_asc.attributes.current("Health"), Some(40.0));

        // Cyclic dynamic bounds must stay dirty rather than caching an unstable state.
        let mut c_attrs = AttributeSet::new();
        c_attrs.define("A", 100.0, 0.0, 1000.0);
        c_attrs.define("B", 80.0, 0.0, 1000.0);
        c_attrs.bind_max_attribute_with_scaling("A", "B", false);
        c_attrs.bind_max_attribute_with_scaling("B", "A", false);
        let mut c_asc = AbilitySystemComponent::new(c_attrs);
        c_asc.recalculate_attributes();
        assert!(c_asc.attr_cache.dirty);
    }

    fn sample_rpg_asc() -> AbilitySystemComponent {
        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 1000.0);
        attrs.define("MaxHealth", 100.0, 1.0, 1000.0);
        attrs.bind_max_attribute("Health", "MaxHealth");
        attrs.define("Stamina", 100.0, 0.0, 100.0);
        attrs.define("MoveSpeed", 6.0, 0.0, 20.0);
        attrs.define("AttackPower", 10.0, 0.0, 500.0);
        attrs.define("DefensePower", 5.0, 0.0, 500.0);
        let mut asc = AbilitySystemComponent::new(attrs);

        asc.grant_ability(GameplayAbilitySpec {
            id: "dodge_roll".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Locomotion.Dodge"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::from_strs(&["State.Stunned"]),
            cancel_abilities_with_tags: GameplayTagContainer::from_strs(&["Ability.Melee"]),
            cooldown_ticks: 20,
            cooldown_tags: GameplayTagContainer::new(),
            costs: vec![ResourceCost {
                attribute: "Stamina".into(),
                amount: 25.0,
            }],
            frame_data: AbilityFrameData {
                startup_ticks: 2,
                active_ticks: 10,
                recovery_ticks: 6,
                iframe_window: Some((2, 12)),
                cancel_after_tick: Some(14),
                hitstop_ticks: 0,
            },
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });

        asc.grant_ability(GameplayAbilitySpec {
            id: "light_slash".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Melee.Light"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::from_strs(&["State.Stunned"]),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 0,
            cooldown_tags: GameplayTagContainer::new(),
            costs: vec![ResourceCost {
                attribute: "Stamina".into(),
                amount: 15.0,
            }],
            frame_data: AbilityFrameData {
                startup_ticks: 4,
                active_ticks: 4,
                recovery_ticks: 8,
                iframe_window: None,
                cancel_after_tick: Some(12),
                hitstop_ticks: 4,
            },
            on_activate_effects: vec![],
            event_triggers: vec![(5, GameplayTag::new("Event.Montage.Shared.WeaponHit"))],
            effect_containers: BTreeMap::new(),
        });

        asc
    }

    #[test]
    fn hierarchical_tag_matching_and_blocking() {
        let mut asc = sample_rpg_asc();
        asc.loose_tags
            .insert(GameplayTag::new("State.Stunned.GuardBreak"));
        let err = asc.try_activate("dodge_roll").unwrap_err();
        assert_eq!(
            err,
            AbilityError::BlockedByTag("dodge_roll".into(), "State.Stunned".into())
        );
    }

    #[test]
    fn dodge_iframes_cancel_and_input_buffer() {
        let mut asc = sample_rpg_asc();
        asc.try_activate("light_slash").unwrap();
        assert_eq!(asc.attributes.current("Stamina"), Some(85.0));

        // Dodge explicitly cancels Ability.Melee tags immediately.
        asc.try_activate("dodge_roll").unwrap();
        assert_eq!(asc.attributes.current("Stamina"), Some(60.0));

        // Advance 2 ticks into i-frame window [2, 12).
        asc.step_tick();
        asc.step_tick();
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("State.Invulnerable"))
        );

        // Buffer light_slash right before cancel window opens at tick 14.
        for _ in 0..10 {
            asc.step_tick();
        }
        asc.buffer_ability("light_slash", 5);
        asc.step_tick();
        asc.step_tick();
        assert_eq!(
            asc.running_ability.as_ref().map(|r| r.ability_id.as_str()),
            Some("light_slash")
        );
    }

    #[test]
    fn periodic_dot_and_bit_exact_rollback() {
        let mut asc = sample_rpg_asc();
        let snap = asc.snapshot();

        asc.apply_effect(GameplayEffect {
            id: "burn".into(),
            duration: EffectDuration::Duration { ticks: 6 },
            period_ticks: Some(2),
            modifiers: vec![AttributeModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: -10.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["State.Status.Burning"]),
            max_stacks: 1,
        });

        for _ in 0..6 {
            asc.step_tick();
        }
        assert_eq!(asc.attributes.current("Health"), Some(70.0));
        assert!(
            !asc.effective_tags()
                .has_tag(&GameplayTag::new("State.Status.Burning"))
        );
        let events = asc.drain_events();
        assert!(events.iter().any(
            |e| matches!(e, AbilityEvent::EffectExpired { effect_id, .. } if effect_id == "burn")
        ));

        // Rollback restores exact pre-burn state.
        asc.restore(snap);
        assert_eq!(asc.attributes.current("Health"), Some(100.0));
        assert_eq!(asc.tick, 0);
    }

    #[test]
    fn feel_spec_knobs_exported() {
        let asc = sample_rpg_asc();
        let knobs = asc.attributes.to_feel_spec_knobs("hero");
        assert_eq!(knobs.len(), 6);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "hero.Stamina" && k.default_value == 100.0)
        );
    }

    #[test]
    fn dynamic_max_attribute_proportional_scaling() {
        let mut asc = sample_rpg_asc();
        // Drop health to 50/100 (50% ratio).
        asc.apply_effect(GameplayEffect {
            id: "chip".into(),
            duration: EffectDuration::Instant,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: -50.0,
            }],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        });
        assert_eq!(asc.attributes.current("Health"), Some(50.0));

        // Buff MaxHealth +100 -> 200; Health should scale proportionally to 100/200.
        asc.apply_effect(GameplayEffect {
            id: "vitality_buff".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "MaxHealth".into(),
                op: ModifierOp::Add,
                magnitude: 100.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Buff.Vitality"]),
            max_stacks: 1,
        });
        assert_eq!(asc.attributes.current("MaxHealth"), Some(200.0));
        assert_eq!(asc.attributes.current("Health"), Some(100.0));

        // Removing the buff restores MaxHealth to 100 and scales Health back to 50.
        let removed = asc.remove_effects_by_tag(&GameplayTag::new("Buff.Vitality"));
        assert_eq!(removed, 1);
        assert_eq!(asc.attributes.current("MaxHealth"), Some(100.0));
        assert_eq!(asc.attributes.current("Health"), Some(50.0));
    }

    #[test]
    fn damage_meta_attribute_and_snapshotted_rpg_execution() {
        let mut attacker = sample_rpg_asc();
        let mut target = sample_rpg_asc();

        // Attacker casts fireball at AttackPower = 20.0 (base 10 + buff 10).
        attacker.apply_effect(GameplayEffect {
            id: "rage".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: 10.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Buff.Rage"]),
            max_stacks: 1,
        });
        assert_eq!(attacker.attributes.current("AttackPower"), Some(20.0));

        let fireball = GameplayEffect {
            id: "fireball_hit".into(),
            duration: EffectDuration::Instant,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "Damage".into(),
                op: ModifierOp::Add,
                magnitude: 15.0,
            }],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        };
        let spec = attacker.make_effect_spec(
            fireball,
            EffectContext {
                instigator_id: Some(42),
                causer_id: Some(99),
                ability_level: 2,
                hit_point: Some([1.0, 2.0, 3.0]),
                ..EffectContext::default()
            },
            &["AttackPower"],
        );

        // Even if attacker loses Rage before projectile hits, snapshot keeps AttackPower = 20.
        attacker.remove_effects_by_tag(&GameplayTag::new("Buff.Rage"));
        assert_eq!(attacker.attributes.current("AttackPower"), Some(10.0));

        // Target raises DefensePower live to 10 before impact -> 15 * 20 / 10 = 30 damage.
        target.apply_effect(GameplayEffect {
            id: "iron_skin".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "DefensePower".into(),
                op: ModifierOp::Add,
                magnitude: 5.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Buff.Defense"]),
            max_stacks: 1,
        });
        target.drain_events();

        target.apply_effect_spec(&spec, Some(&RpgDamageExecution));
        assert_eq!(target.attributes.current("Health"), Some(70.0));

        let events = target.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            AbilityEvent::Damaged {
                amount,
                instigator_id: Some(42),
                causer_id: Some(99),
                ..
            } if (*amount - 30.0).abs() < 1e-6
        )));
    }

    #[test]
    fn effect_container_and_timed_combo_events() {
        let mut attacker = sample_rpg_asc();
        let mut target = sample_rpg_asc();

        let hit_tag = GameplayTag::new("Event.Montage.Player.Combo.GroundPound");
        let mut containers = BTreeMap::new();
        containers.insert(
            hit_tag.clone(),
            EffectContainer {
                target_selector: TargetSelector::AreaOfEffect { radius: 4.0 },
                effects: vec![GameplayEffect {
                    id: "ground_pound_dmg".into(),
                    duration: EffectDuration::Instant,
                    period_ticks: None,
                    modifiers: vec![AttributeModifier {
                        attribute: "Damage".into(),
                        op: ModifierOp::Add,
                        magnitude: 20.0,
                    }],
                    granted_tags: GameplayTagContainer::new(),
                    max_stacks: 1,
                }],
                capture_source_attributes: vec!["AttackPower".into()],
            },
        );

        attacker.grant_ability(GameplayAbilitySpec {
            id: "ground_pound".into(),
            ability_level: 3,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Skill.GroundPound"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 30,
            cooldown_tags: GameplayTagContainer::from_strs(&["Cooldown.Skill"]),
            costs: vec![],
            frame_data: AbilityFrameData {
                startup_ticks: 3,
                active_ticks: 4,
                recovery_ticks: 5,
                iframe_window: None,
                cancel_after_tick: None,
                hitstop_ticks: 3,
            },
            on_activate_effects: vec![],
            event_triggers: vec![(4, hit_tag.clone())],
            effect_containers: containers,
        });

        let activated = attacker
            .try_activate_by_tag(&GameplayTag::new("Ability.Skill"))
            .unwrap();
        assert_eq!(activated, "ground_pound");

        // Shared tag cooldown is active for HUD query.
        assert_eq!(
            attacker.cooldown_remaining_for_tag(&GameplayTag::new("Cooldown.Skill")),
            Some((30, 30))
        );

        // Step 4 ticks to fire the timed combo event.
        for _ in 0..4 {
            attacker.step_tick();
        }
        let events = attacker.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            AbilityEvent::GameplayEventReceived { tag, .. } if *tag == hit_tag
        )));

        let mut container_spec = attacker
            .make_effect_container_spec(
                "ground_pound",
                &hit_tag,
                Some(&GameplayEventPayload {
                    instigator_id: Some(1),
                    target_id: Some(2),
                    ..GameplayEventPayload::default()
                }),
                None,
            )
            .unwrap();
        container_spec.add_targets(&[2, 3]);
        assert_eq!(container_spec.target_data.target_ids, vec![2, 3]);

        // AttackPower=10, DefensePower=5, BaseDamage=20 -> 20 * 10 / 5 = 40 damage.
        AbilitySystemComponent::apply_effect_container_spec_to_target(
            &container_spec,
            &mut target,
            Some(&RpgDamageExecution),
        );
        assert_eq!(target.attributes.current("Health"), Some(60.0));
    }

    #[test]
    fn tag_cooldowns_slotted_abilities_and_revoke() {
        let mut asc = sample_rpg_asc();
        asc.grant_ability(GameplayAbilitySpec {
            id: "skill_fire".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Skill.Fire"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 10,
            cooldown_tags: GameplayTagContainer::from_strs(&["Cooldown.Skill"]),
            costs: vec![],
            frame_data: AbilityFrameData::default(),
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });
        asc.grant_ability(GameplayAbilitySpec {
            id: "skill_ice".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Skill.Ice"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 10,
            cooldown_tags: GameplayTagContainer::from_strs(&["Cooldown.Skill"]),
            costs: vec![],
            frame_data: AbilityFrameData::default(),
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });

        asc.bind_slot_ability("Skill.0", "skill_fire");
        asc.bind_slot_ability("Skill.1", "skill_ice");

        assert_eq!(asc.try_activate_slot("Skill.0").unwrap(), "skill_fire");
        // Skill.1 shares `Cooldown.Skill` so it is blocked until cooldown expires.
        assert_eq!(
            asc.try_activate_slot("Skill.1").unwrap_err(),
            AbilityError::OnCooldown("skill_ice".into(), 10)
        );

        for _ in 0..10 {
            asc.step_tick();
        }
        assert_eq!(asc.try_activate_slot("Skill.1").unwrap(), "skill_ice");

        // Unbind and revoke cleanly.
        assert_eq!(
            asc.unbind_slot_ability("Skill.0"),
            Some("skill_fire".into())
        );
        assert!(asc.try_activate_slot("Skill.0").is_err());
        assert!(asc.revoke_ability("skill_ice").is_some());
        assert!(asc.try_activate_slot("Skill.1").is_err());
    }

    #[test]
    fn recalculate_attributes_zero_alloc_matches_bounds_stacks_and_chained_max() {
        let mut attrs = AttributeSet::default();
        attrs.attributes.insert(
            "Cap".into(),
            AttributeValue::new(100.0, 0.0, 1000.0),
        );
        attrs.attributes.insert(
            "Mid".into(),
            AttributeValue::new(80.0, 0.0, 1000.0),
        );
        attrs.bind_max_attribute_with_scaling("Mid", "Cap", true);
        attrs.attributes.insert(
            "Leaf".into(),
            AttributeValue::new(40.0, 0.0, 1000.0),
        );
        attrs.bind_max_attribute_with_scaling("Leaf", "Mid", true);
        attrs.attributes.insert(
            "MissingMax".into(),
            AttributeValue::new(25.0, 0.0, 50.0),
        );
        attrs.attributes.get_mut("MissingMax").unwrap().max_attribute =
            Some("DoesNotExist".into());

        let mut asc = AbilitySystemComponent::new(attrs);
        let buff = GameplayEffect {
            id: "stack_buff".into(),
            duration: EffectDuration::Duration { ticks: 60 },
            period_ticks: None,
            modifiers: vec![
                AttributeModifier {
                    attribute: "Cap".into(),
                    op: ModifierOp::Multiply,
                    magnitude: 1.5,
                },
                AttributeModifier {
                    attribute: "UnknownAttr".into(),
                    op: ModifierOp::Add,
                    magnitude: 99.0,
                },
            ],
            granted_tags: GameplayTagContainer::default(),
            max_stacks: 3,
        };
        asc.apply_effect(buff.clone());
        asc.apply_effect(buff);
        // Cap = 100 * 1.5^2 = 225.0; Mid scales 80 -> 180 (from old_max=100);
        // Leaf resolves in dependency order after Mid, scaling 40 -> 90 (from old_max=80).
        assert!((asc.attributes.current("Cap").unwrap() - 225.0).abs() < 1e-9);
        assert!((asc.attributes.current("Mid").unwrap() - 180.0).abs() < 1e-9);
        assert!((asc.attributes.current("Leaf").unwrap() - 90.0).abs() < 1e-9);
        assert!((asc.attributes.current("MissingMax").unwrap() - 25.0).abs() < 1e-9);

        // Also exercise the heap fallback (`n > 32` attributes, `> 8` bound attributes).
        let mut wide_attrs = AttributeSet::default();
        for i in 0..10 {
            wide_attrs.attributes.insert(
                format!("Max{i:02}"),
                AttributeValue::new(100.0, 0.0, 1000.0),
            );
            wide_attrs.attributes.insert(
                format!("Cur{i:02}"),
                AttributeValue::new(50.0, 0.0, 1000.0),
            );
            wide_attrs.bind_max_attribute_with_scaling(&format!("Cur{i:02}"), format!("Max{i:02}"), true);
        }
        for i in 0..16 {
            wide_attrs.attributes.insert(
                format!("Extra{i:02}"),
                AttributeValue::new(10.0, 0.0, 100.0),
            );
        }
        let mut wide_asc = AbilitySystemComponent::new(wide_attrs);
        wide_asc.apply_effect(GameplayEffect {
            id: "wide_buff".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: (0..10)
                .map(|i| AttributeModifier {
                    attribute: format!("Max{i:02}"),
                    op: ModifierOp::Multiply,
                    magnitude: 2.0,
                })
                .collect(),
            granted_tags: GameplayTagContainer::default(),
            max_stacks: 1,
        });
        for i in 0..10 {
            assert!((wide_asc.attributes.current(&format!("Max{i:02}")).unwrap() - 200.0).abs() < 1e-9);
            assert!((wide_asc.attributes.current(&format!("Cur{i:02}")).unwrap() - 100.0).abs() < 1e-9);
        }
    }
}
