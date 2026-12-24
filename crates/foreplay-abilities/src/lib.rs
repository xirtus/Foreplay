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
    #[error("ability `{0}` cannot interrupt currently active ability `{1}`")]
    CannotInterrupt(String, String),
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
        let clamped = base.clamp(min, max);
        Self {
            base: clamped,
            current: clamped,
            min,
            max,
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
        let bound_max = self.attributes.get(&max_name).map(|a| a.current);
        if let Some(attr) = self.attributes.get_mut(attr_name) {
            attr.max_attribute = Some(max_name);
            attr.proportional_max_scaling = proportional;
            if let Some(eff_max) = bound_max {
                let hi = eff_max.max(attr.min);
                attr.base = attr.base.clamp(attr.min, hi);
                attr.current = attr.current.clamp(attr.min, hi);
            }
        }
    }

    /// Returns the effective upper bound for `name` (dynamic `max_attribute` current value if bound, else static `max`).
    pub fn effective_max(&self, name: &str) -> Option<f64> {
        let attr = self.attributes.get(name)?;
        if let Some(max_name) = &attr.max_attribute
            && let Some(max_attr) = self.attributes.get(max_name)
        {
            return Some(max_attr.current.max(attr.min));
        }
        Some(attr.max)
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

/// Canonical ActionRPG damage calculation (`Mirrors URPGDamageExecution::Execute_Implementation`).
///
/// Formula: `DamageDone = (Damage * AttackPower) / DefensePower` (with `DefensePower == 0.0 -> 1.0`),
/// using snapshotted cast-time `AttackPower` & `Damage` and live target `DefensePower`.
#[derive(Clone, Copy, Debug, Default)]
pub struct RpgDamageExecution;

impl ExecutionCalculation for RpgDamageExecution {
    fn execute(
        &self,
        spec: &EffectSpec,
        target: &AbilitySystemComponent,
    ) -> Vec<AttributeModifier> {
        let attack_power = spec
            .captured_source_attributes
            .get("AttackPower")
            .copied()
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
            .unwrap_or(0.0);
        let raw_defense = target.attributes.current("DefensePower").unwrap_or(1.0);
        let defense_power = if raw_defense == 0.0 { 1.0 } else { raw_defense };

        let damage_done = (base_damage * attack_power) / defense_power;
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

    /// Recomputes `current` values of all attributes from `base` + active non-instant modifiers,
    /// handling dynamic `max_attribute` clamping and proportional scaling (`AdjustAttributeForMaxChange`).
    pub fn recalculate_attributes(&mut self) {
        // A resting actor commonly has no effects and all values already
        // equal their bases. Check the public fields directly so changes
        // made by scripts, snapshots and dynamic clamps are still observed.
        let attrs = &self.attributes.attributes;
        if self.active_effects.is_empty()
            && attrs.values().all(|attr| {
                attr.current.to_bits() == attr.base.to_bits()
                    && attr.max_attribute.as_ref().is_none_or(|key| {
                        let hi = attrs.get(key).map_or(attr.max, |m| m.current);
                        attr.base >= attr.min && attr.base <= hi
                    })
            })
        {
            return;
        }

        let old_currents: BTreeMap<String, f64> = self
            .attributes
            .attributes
            .iter()
            .map(|(k, v)| (k.clone(), v.current))
            .collect();

        // Pass 1: recompute unbound attributes (including max attributes like MaxHealth/MaxMana).
        for attr in self.attributes.attributes.values_mut() {
            if attr.max_attribute.is_none() {
                attr.current = attr.base;
            }
        }
        for op_pass in [ModifierOp::Add, ModifierOp::Multiply, ModifierOp::Override] {
            for active in &self.active_effects {
                if active.effect.period_ticks.is_some() {
                    continue;
                }
                for m in &active.effect.modifiers {
                    if m.op != op_pass {
                        continue;
                    }
                    if let Some(attr) = self.attributes.attributes.get_mut(&m.attribute)
                        && attr.max_attribute.is_none()
                    {
                        let stacks = active.stacks.max(1) as f64;
                        match m.op {
                            ModifierOp::Add => attr.current += m.magnitude * stacks,
                            ModifierOp::Multiply => attr.current *= m.magnitude.powf(stacks),
                            ModifierOp::Override => attr.current = m.magnitude,
                        }
                        attr.current = attr.current.clamp(attr.min, attr.max);
                    }
                }
            }
        }

        // Pass 2: adjust bound attributes proportionally when their max_attribute changed.
        let bound_updates: Vec<(String, f64, f64)> = self
            .attributes
            .attributes
            .iter()
            .filter_map(|(name, attr)| {
                let max_name = attr.max_attribute.as_ref()?;
                let new_max = self
                    .attributes
                    .attributes
                    .get(max_name)
                    .map_or(attr.max, |m| m.current)
                    .max(attr.min);
                let old_max = old_currents.get(max_name).copied().unwrap_or(new_max);
                Some((name.clone(), old_max, new_max))
            })
            .collect();

        for (name, old_max, new_max) in &bound_updates {
            if let Some(attr) = self.attributes.attributes.get_mut(name) {
                if attr.proportional_max_scaling
                    && *old_max > 0.0
                    && (*new_max - *old_max).abs() > f64::EPSILON
                {
                    let delta = (attr.base * *new_max / *old_max) - attr.base;
                    attr.base = (attr.base + delta).clamp(attr.min, *new_max);
                } else {
                    attr.base = attr.base.clamp(attr.min, *new_max);
                }
                attr.current = attr.base;
            }
        }

        // Pass 3: apply non-periodic active modifiers to bound attributes and clamp to dynamic max.
        let bound_max_map: BTreeMap<String, f64> = bound_updates
            .into_iter()
            .map(|(name, _, new_max)| (name, new_max))
            .collect();

        for op_pass in [ModifierOp::Add, ModifierOp::Multiply, ModifierOp::Override] {
            for active in &self.active_effects {
                if active.effect.period_ticks.is_some() {
                    continue;
                }
                for m in &active.effect.modifiers {
                    if m.op != op_pass {
                        continue;
                    }
                    if let Some(&eff_max) = bound_max_map.get(&m.attribute)
                        && let Some(attr) = self.attributes.attributes.get_mut(&m.attribute)
                    {
                        let stacks = active.stacks.max(1) as f64;
                        match m.op {
                            ModifierOp::Add => attr.current += m.magnitude * stacks,
                            ModifierOp::Multiply => attr.current *= m.magnitude.powf(stacks),
                            ModifierOp::Override => attr.current = m.magnitude,
                        }
                        attr.current = attr.current.clamp(attr.min, eff_max);
                    }
                }
            }
        }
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
    pub fn apply_effect_with_context(&mut self, effect: GameplayEffect, context: &EffectContext) {
        let effect_id = effect.id.clone();
        let source_id = context.source_id.clone();
        let applied_stacks = match effect.duration {
            EffectDuration::Instant => {
                self.apply_instant_modifiers(&effect.modifiers, context);
                1
            }
            EffectDuration::Duration { ticks } => {
                if let Some(existing) = self
                    .active_effects
                    .iter_mut()
                    .find(|e| e.effect.id == effect.id && e.source_id == source_id)
                {
                    existing.stacks = (existing.stacks + 1).min(effect.max_stacks.max(1));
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
                    existing.stacks = (existing.stacks + 1).min(effect.max_stacks.max(1));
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
            self.recalculate_attributes();
        }
        count
    }

    fn apply_instant_modifiers(
        &mut self,
        modifiers: &[AttributeModifier],
        context: &EffectContext,
    ) {
        let mut pending_damage = 0.0_f64;

        for m in modifiers {
            if m.attribute == "Damage" {
                match m.op {
                    ModifierOp::Add => pending_damage += m.magnitude,
                    ModifierOp::Multiply => pending_damage *= m.magnitude,
                    ModifierOp::Override => pending_damage = m.magnitude,
                }
                if let Some(dmg_attr) = self.attributes.attributes.get_mut("Damage") {
                    dmg_attr.base = 0.0;
                    dmg_attr.current = 0.0;
                }
                continue;
            }

            let eff_max = self
                .attributes
                .effective_max(&m.attribute)
                .unwrap_or(f64::INFINITY);

            if let Some(attr) = self.attributes.attributes.get_mut(&m.attribute) {
                let old_val = attr.base;
                match m.op {
                    ModifierOp::Add => attr.base += m.magnitude,
                    ModifierOp::Multiply => attr.base *= m.magnitude,
                    ModifierOp::Override => attr.base = m.magnitude,
                }
                attr.base = attr.base.clamp(attr.min, eff_max);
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
        if pending_damage > 0.0 {
            let is_immune = self
                .effective_tags()
                .has_tag(&GameplayTag::new("Status.DamageImmune"));
            let applied_damage = if is_immune { 0.0 } else { pending_damage };

            if applied_damage > 0.0 {
                let eff_max = self
                    .attributes
                    .effective_max("Health")
                    .unwrap_or(f64::INFINITY);
                if let Some(health) = self.attributes.attributes.get_mut("Health") {
                    let old_val = health.base;
                    health.base = (health.base - applied_damage).clamp(health.min, eff_max);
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

        for cost in &spec.costs {
            let avail = self.attributes.current(&cost.attribute).unwrap_or(0.0);
            if avail < cost.amount {
                return Err(AbilityError::InsufficientResource(
                    ability_id.to_string(),
                    cost.attribute.clone(),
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
        for cost in &spec.costs {
            self.apply_instant_modifiers(
                &[AttributeModifier {
                    attribute: cost.attribute.clone(),
                    op: ModifierOp::Add,
                    magnitude: -cost.amount,
                }],
                &act_ctx,
            );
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
        self.running_ability = Some(RunningAbility {
            ability_id: spec.id.clone(),
            elapsed_ticks: 0,
        });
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

    /// Advances the ability system by one deterministic simulation tick.
    pub fn step_tick(&mut self) {
        self.tick = self.tick.saturating_add(1);

        if self.hitstop_remaining > 0 {
            self.hitstop_remaining -= 1;
            return;
        }

        // Tick per-ability and tag-based cooldowns.
        self.cooldowns.retain(|_, rem| {
            if *rem > 0 {
                *rem -= 1;
            }
            *rem > 0
        });
        self.tag_cooldowns.retain(|_, (rem, _)| {
            if *rem > 0 {
                *rem -= 1;
            }
            *rem > 0
        });

        // Tick active effects & periodic triggers.
        let mut periodic_batches: Vec<(Vec<AttributeModifier>, EffectContext)> = Vec::new();
        let mut expired: Vec<(String, Option<String>)> = Vec::new();
        self.active_effects.retain_mut(|active| {
            if let Some(p_rem) = &mut active.ticks_until_period {
                if *p_rem <= 1 {
                    let stacks = active.stacks.max(1) as f64;
                    let mut mods = Vec::with_capacity(active.effect.modifiers.len());
                    for m in &active.effect.modifiers {
                        let mut scaled = m.clone();
                        match scaled.op {
                            ModifierOp::Add => scaled.magnitude *= stacks,
                            ModifierOp::Multiply => {
                                scaled.magnitude = scaled.magnitude.powf(stacks)
                            }
                            ModifierOp::Override => {}
                        }
                        mods.push(scaled);
                    }
                    let ctx = EffectContext {
                        source_tags: active.effect.granted_tags.clone(),
                        source_id: active.source_id.clone(),
                        ..EffectContext::default()
                    };
                    periodic_batches.push((mods, ctx));
                    *p_rem = active.effect.period_ticks.unwrap_or(1).max(1);
                } else {
                    *p_rem -= 1;
                }
            }
            if let Some(rem) = &mut active.remaining_ticks {
                if *rem <= 1 {
                    expired.push((active.effect.id.clone(), active.source_id.clone()));
                    return false;
                }
                *rem -= 1;
            }
            true
        });
        for (mods, ctx) in periodic_batches {
            self.apply_instant_modifiers(&mods, &ctx);
        }
        for (effect_id, source_id) in expired {
            self.events.push(AbilityEvent::EffectExpired {
                effect_id,
                source_id,
            });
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
}
