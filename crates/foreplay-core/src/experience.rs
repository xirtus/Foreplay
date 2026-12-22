//! Modular Experience, GameFeature Plugin, Tag-Routed Input, and Weighted Camera Stack
//! (`foreplay-core::experience`).
//!
//! Clean-room Rust + Bevy `0.20` ECS architecture synthesizing Unreal Engine 5 Lyra Starter Game's
//! transformative modular gameplay patterns while eliminating UE5's C++ leaks, PIE-only refcounting,
//! and unimplemented input-unbind gaps:
//! - **Modular `ExperienceDefinition` & `GameFeaturePlugin` Registry**:
//!   Mirrors `ULyraExperienceDefinition`, `ULyraExperienceActionSet`, `ULyraExperienceManager`,
//!   `ULyraExperienceManagerComponent`, and `UGameFeatureAction_*` (`Source/LyraGame/GameModes/`
//!   and `Source/LyraGame/GameFeatures/`), adding deterministic dependency topological sorting,
//!   cross-platform refcounting, transactional rollback on partial failure, and strict FILO teardown
//!   via [`ExperienceActivationReceipt`].
//! - **`PawnData` & `InputTagConfig` Tag-Routed Input**:
//!   Mirrors `ULyraPawnData` (`Source/LyraGame/Character/LyraPawnData.h`), `ULyraInputConfig`
//!   (`Source/LyraGame/Input/LyraInputConfig.h`), and `ULyraHeroComponent` /
//!   `ULyraAbilitySystemComponent` tag input routing, while fixing Lyra's unimplemented
//!   `RemoveAdditionalInputConfig` via handle-keyed dynamic input layers.
//! - **Weighted `CameraModeStack`**:
//!   Mirrors `ULyraCameraMode` and `ULyraCameraModeStack` (`Source/LyraGame/Camera/LyraCameraMode.cpp`)
//!   plus `ULyraCameraMode_TopDownArenaCamera` (`Plugins/GameFeatures/TopDownArena/`), smoothly
//!   blending FOV, pivot offset, and arm length across `ThirdPersonOffset`, `FirstPersonAds`,
//!   `TopDownArena`, and `DeathOrbit`, with interruption contribution preservation, top-down
//!   opaque-weight culling (`weight >= 1.0`), corrected top-layer `top_blend_info()` reporting,
//!   and live `FeelSpecKnob` export.

use crate::ForeplayNodeMeta;
use bevy_ecs::prelude::*;
use bevy_math::Vec3;
use foreplay_ir::{FeelSpecKnob, IrValue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use thiserror::Error;

/// Errors returned by [`GameFeatureRegistry`], [`ExperienceManager`], [`InputTagConfig`], and [`CameraModeStack`].
#[derive(Clone, PartialEq, Eq, Debug, Error)]
pub enum ExperienceError {
    #[error("experience `{0}` was not found in the registry")]
    ExperienceNotFound(String),
    #[error("game feature plugin `{0}` was not found in the registry")]
    MissingPlugin(String),
    #[error("cyclic game feature plugin dependency detected involving `{0}`")]
    CyclicPluginDependency(String),
    #[error("invalid experience configuration in `{context}`: {reason}")]
    InvalidConfiguration { context: String, reason: String },
    #[error("activation receipt #{0} has already been deactivated")]
    ReceiptAlreadyDeactivated(u64),
    #[error("activation receipt #{0} is unknown to this experience manager")]
    UnknownReceipt(u64),
    #[error("action `{action_index}` failed during activation: {reason}")]
    ActionExecutionFailed { action_index: usize, reason: String },
}

/// Hierarchical dot-separated gameplay/input/UI/camera tag (e.g., `"InputTag.Weapon.Fire"`, `"UI.Layer.Game"`).
///
/// Supports hierarchical ancestor prefix matching: `"InputTag.Weapon.Fire"` matches `"InputTag.Weapon"`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct GameplayTag(String);

impl GameplayTag {
    /// Creates a normalized hierarchical tag, trimming surrounding whitespace and dots.
    #[must_use]
    pub fn new(raw: impl Into<String>) -> Self {
        let s = raw.into();
        let trimmed = s.trim().trim_matches('.').to_string();
        Self(trimmed)
    }

    /// Returns the raw dot-separated tag string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` when the tag is non-empty.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        !self.0.is_empty()
    }

    /// Returns `true` if `self` equals `ancestor` or is a dot-separated descendant of `ancestor`.
    #[must_use]
    pub fn matches(&self, ancestor: &GameplayTag) -> bool {
        if self.0.is_empty() || ancestor.0.is_empty() {
            return false;
        }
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

impl From<String> for GameplayTag {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl fmt::Display for GameplayTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Deterministic ordered set of [`GameplayTag`]s with hierarchical query helpers.
#[derive(Clone, Default, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct GameplayTagContainer {
    tags: BTreeSet<GameplayTag>,
}

impl GameplayTagContainer {
    /// Creates an empty tag container.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a container from static string slices.
    #[must_use]
    pub fn from_strs(tags: &[&str]) -> Self {
        let mut out = Self::new();
        for t in tags {
            let tag = GameplayTag::new(*t);
            if tag.is_valid() {
                out.insert(tag);
            }
        }
        out
    }

    /// Inserts a tag into the container.
    pub fn insert(&mut self, tag: GameplayTag) {
        if tag.is_valid() {
            self.tags.insert(tag);
        }
    }

    /// Removes an exact tag.
    pub fn remove(&mut self, tag: &GameplayTag) -> bool {
        self.tags.remove(tag)
    }

    /// Returns `true` if the container holds the exact tag.
    #[must_use]
    pub fn has_tag_exact(&self, tag: &GameplayTag) -> bool {
        self.tags.contains(tag)
    }

    /// Returns `true` if any tag in the container matches `ancestor` hierarchically.
    #[must_use]
    pub fn has_tag(&self, ancestor: &GameplayTag) -> bool {
        self.tags.iter().any(|t| t.matches(ancestor))
    }

    /// Iterates over tags in deterministic lexical order.
    pub fn iter(&self) -> impl Iterator<Item = &GameplayTag> {
        self.tags.iter()
    }

    /// Number of stored tags.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tags.len()
    }

    /// Returns `true` if no tags are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }
}

// ============================================================================
// PawnData & InputTagConfig (Mirrors ULyraPawnData + ULyraInputConfig)
// ============================================================================

/// Categorizes whether a tagged input action dispatches to a native locomotion/camera handler
/// or triggers/holds a Gameplay Ability.
///
/// Mirrors `ULyraInputConfig::NativeInputActions` vs `ULyraInputConfig::AbilityInputActions`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum InputActionKind {
    /// Bound directly to native pawn/controller systems (Move, Look, Crouch, AutoRun).
    Native,
    /// Routed dynamically to abilities carrying a matching `InputTag`.
    Ability,
}

/// Phase of an input event processed by [`InputTagRouter`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum InputTriggerPhase {
    Pressed,
    Held,
    Released,
}

/// Maps a logical `InputAction` identifier (e.g., `"IA_Weapon_Fire"`) to a [`GameplayTag`].
///
/// Mirrors `FLyraInputAction` (`Source/LyraGame/Input/LyraInputConfig.h`).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct InputTagBinding {
    pub input_action: String,
    pub input_tag: GameplayTag,
}

impl InputTagBinding {
    /// Creates a new `InputTagBinding`.
    #[must_use]
    pub fn new(input_action: impl Into<String>, input_tag: impl Into<GameplayTag>) -> Self {
        Self {
            input_action: input_action.into(),
            input_tag: input_tag.into(),
        }
    }
}

/// Pure-data input configuration asset routing logical input actions to GameplayTags.
///
/// Mirrors `ULyraInputConfig` (`Source/LyraGame/Input/LyraInputConfig.h`).
#[derive(Clone, Default, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct InputTagConfig {
    pub id: String,
    pub native_input_actions: Vec<InputTagBinding>,
    pub ability_input_actions: Vec<InputTagBinding>,
}

impl InputTagConfig {
    /// Creates an empty named `InputTagConfig`.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            native_input_actions: Vec::new(),
            ability_input_actions: Vec::new(),
        }
    }

    /// Builder helper adding a native input action mapping.
    #[must_use]
    pub fn with_native(
        mut self,
        input_action: impl Into<String>,
        input_tag: impl Into<GameplayTag>,
    ) -> Self {
        self.native_input_actions
            .push(InputTagBinding::new(input_action, input_tag));
        self
    }

    /// Builder helper adding an ability input action mapping.
    #[must_use]
    pub fn with_ability(
        mut self,
        input_action: impl Into<String>,
        input_tag: impl Into<GameplayTag>,
    ) -> Self {
        self.ability_input_actions
            .push(InputTagBinding::new(input_action, input_tag));
        self
    }

    /// Finds the native input action name bound to `input_tag`.
    ///
    /// Mirrors `ULyraInputConfig::FindNativeInputActionForTag`.
    #[must_use]
    pub fn find_native_input_action_for_tag(&self, input_tag: &GameplayTag) -> Option<&str> {
        self.native_input_actions
            .iter()
            .find(|b| &b.input_tag == input_tag && !b.input_action.is_empty())
            .map(|b| b.input_action.as_str())
    }

    /// Finds the ability input action name bound to `input_tag`.
    ///
    /// Mirrors `ULyraInputConfig::FindAbilityInputActionForTag`.
    #[must_use]
    pub fn find_ability_input_action_for_tag(&self, input_tag: &GameplayTag) -> Option<&str> {
        self.ability_input_actions
            .iter()
            .find(|b| &b.input_tag == input_tag && !b.input_action.is_empty())
            .map(|b| b.input_action.as_str())
    }

    /// Resolves all `(GameplayTag, InputActionKind)` targets registered for an `input_action`.
    #[must_use]
    pub fn resolve_action(&self, input_action: &str) -> Vec<(&GameplayTag, InputActionKind)> {
        let mut out = Vec::new();
        for b in &self.native_input_actions {
            if b.input_action == input_action && b.input_tag.is_valid() {
                out.push((&b.input_tag, InputActionKind::Native));
            }
        }
        for b in &self.ability_input_actions {
            if b.input_action == input_action && b.input_tag.is_valid() {
                out.push((&b.input_tag, InputActionKind::Ability));
            }
        }
        out
    }

    /// Validates that every binding specifies a non-empty action name and valid tag.
    pub fn validate(&self) -> Result<(), ExperienceError> {
        if self.id.trim().is_empty() {
            return Err(ExperienceError::InvalidConfiguration {
                context: "InputTagConfig".into(),
                reason: "config id must not be empty".into(),
            });
        }
        for b in self
            .native_input_actions
            .iter()
            .chain(self.ability_input_actions.iter())
        {
            if b.input_action.trim().is_empty() || !b.input_tag.is_valid() {
                return Err(ExperienceError::InvalidConfiguration {
                    context: format!("InputTagConfig({})", self.id),
                    reason: "binding has empty input_action or invalid input_tag".into(),
                });
            }
        }
        Ok(())
    }
}

/// Output event emitted by [`InputTagRouter`] when an input action is routed to a tag.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct RoutedInputDispatch {
    pub source_action: String,
    pub target_tag: GameplayTag,
    pub kind: InputActionKind,
    pub phase: InputTriggerPhase,
}

/// Activation policy mirroring `ELyraAbilityActivationPolicy`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum AbilityActivationPolicy {
    /// Activate once when the bound input tag transitions to Pressed.
    OnInputTriggered,
    /// Continuously attempt activation while the bound input tag is Held.
    WhileInputActive,
    /// Activate automatically as soon as the ability is granted on spawn.
    OnSpawn,
}

/// Pure-data ability grant specification inside an [`AbilitySetSpec`].
///
/// Mirrors `FLyraAbilitySet_GameplayAbility` (`Source/LyraGame/AbilitySystem/LyraAbilitySet.h`).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AbilityGrantSpec {
    pub ability_id: String,
    pub level: u32,
    pub input_tag: Option<GameplayTag>,
    pub activation_policy: AbilityActivationPolicy,
}

/// Pure-data passive gameplay effect specification inside an [`AbilitySetSpec`].
///
/// Mirrors `FLyraAbilitySet_GameplayEffect`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct EffectGrantSpec {
    pub effect_id: String,
    pub level: f32,
}

/// Pure-data attribute set grant specification inside an [`AbilitySetSpec`].
///
/// Mirrors `FLyraAbilitySet_AttributeSet`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct AttributeSetGrantSpec {
    pub attribute_set_id: String,
    pub initial_values: BTreeMap<String, f64>,
}

/// Declarative bundle of abilities, passive effects, and attribute sets.
///
/// Mirrors `ULyraAbilitySet` (`Source/LyraGame/AbilitySystem/LyraAbilitySet.h`).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct AbilitySetSpec {
    pub id: String,
    pub abilities: Vec<AbilityGrantSpec>,
    pub effects: Vec<EffectGrantSpec>,
    pub attribute_sets: Vec<AttributeSetGrantSpec>,
}

/// Cross-ability tag relationship rules mirroring `FLyraAbilityTagRelationship`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct AbilityTagRelationship {
    pub ability_tag: GameplayTag,
    pub ability_tags_to_block: GameplayTagContainer,
    pub ability_tags_to_cancel: GameplayTagContainer,
    pub activation_required_tags: GameplayTagContainer,
    pub activation_blocked_tags: GameplayTagContainer,
}

/// Non-mutable data asset defining a Pawn archetype's abilities, tag relationships,
/// input tag routing config, and default camera mode.
///
/// Mirrors `ULyraPawnData` (`Source/LyraGame/Character/LyraPawnData.h`).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct PawnData {
    pub id: String,
    pub pawn_class: String,
    pub ability_sets: Vec<AbilitySetSpec>,
    pub tag_relationships: Vec<AbilityTagRelationship>,
    pub input_config: Option<InputTagConfig>,
    pub default_camera_mode: Option<CameraModeSpec>,
}

/// ECS component mounted on a Pawn/Controller entity managing layered [`InputTagConfig`]
/// bindings and per-frame ability input state (`Pressed` / `Held` / `Released`).
///
/// Fixes UE5 Lyra's unimplemented `ULyraHeroComponent::RemoveAdditionalInputConfig` by
/// keying every overlay config under an explicit numeric handle.
#[derive(Component, Clone, Default, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct InputTagRouter {
    /// Base input configuration (typically from `PawnData`).
    pub base_config: Option<InputTagConfig>,
    /// Modular overlay configs injected by GameFeatureActions, keyed by activation handle.
    pub overlay_configs: BTreeMap<u64, InputTagConfig>,
    /// Input tags triggered this frame (`Pressed`).
    pub pressed_tags: BTreeSet<GameplayTag>,
    /// Input tags currently held down across frames (`Held`).
    pub held_tags: BTreeSet<GameplayTag>,
    /// Input tags released this frame (`Released`).
    pub released_tags: BTreeSet<GameplayTag>,
    /// When `true`, ability input routing is suppressed (mirrors `TAG_Gameplay_AbilityInputBlocked`).
    pub ability_input_blocked: bool,
}

impl InputTagRouter {
    /// Creates a router seeded with an optional base [`InputTagConfig`].
    #[must_use]
    pub fn new(base_config: Option<InputTagConfig>) -> Self {
        Self {
            base_config,
            ..Self::default()
        }
    }

    /// Adds a modular [`InputTagConfig`] overlay keyed by `handle`.
    pub fn add_overlay(&mut self, handle: u64, config: InputTagConfig) {
        self.overlay_configs.insert(handle, config);
    }

    /// Cleanly removes an overlay config previously registered under `handle`.
    pub fn remove_overlay(&mut self, handle: u64) -> Option<InputTagConfig> {
        self.overlay_configs.remove(&handle)
    }

    /// Iterates over all active configs (base first, then overlays in deterministic handle order).
    pub fn iter_configs(&self) -> impl Iterator<Item = &InputTagConfig> {
        self.base_config.iter().chain(self.overlay_configs.values())
    }

    /// Resolves `input_action` across base + all active overlays and updates ability input buffers.
    pub fn dispatch_input_action(
        &mut self,
        input_action: &str,
        phase: InputTriggerPhase,
    ) -> Vec<RoutedInputDispatch> {
        let mut dispatches = Vec::new();
        let resolved: Vec<(GameplayTag, InputActionKind)> = self
            .iter_configs()
            .flat_map(|cfg| {
                cfg.resolve_action(input_action)
                    .into_iter()
                    .map(|(tag, kind)| (tag.clone(), kind))
            })
            .collect();

        for (tag, kind) in resolved {
            if kind == InputActionKind::Ability {
                match phase {
                    InputTriggerPhase::Pressed => {
                        self.pressed_tags.insert(tag.clone());
                        self.held_tags.insert(tag.clone());
                    }
                    InputTriggerPhase::Held => {
                        self.held_tags.insert(tag.clone());
                    }
                    InputTriggerPhase::Released => {
                        self.held_tags.remove(&tag);
                        self.released_tags.insert(tag.clone());
                    }
                }
            }
            dispatches.push(RoutedInputDispatch {
                source_action: input_action.to_string(),
                target_tag: tag,
                kind,
                phase,
            });
        }

        dispatches
    }

    /// Drains the current frame's ability input queues (`Pressed` + `Held` for `WhileInputActive`
    /// and `Released`), matching `ULyraAbilitySystemComponent::ProcessAbilityInput`.
    pub fn drain_ability_activations(
        &mut self,
        granted_abilities: &[AbilityGrantSpec],
    ) -> (Vec<String>, Vec<String>) {
        if self.ability_input_blocked {
            self.pressed_tags.clear();
            self.held_tags.clear();
            self.released_tags.clear();
            return (Vec::new(), Vec::new());
        }

        let mut to_activate = Vec::new();
        let mut to_release = Vec::new();

        for spec in granted_abilities {
            let Some(input_tag) = &spec.input_tag else {
                continue;
            };
            let held_match = self.held_tags.contains(input_tag)
                && spec.activation_policy == AbilityActivationPolicy::WhileInputActive;
            let pressed_match = self.pressed_tags.contains(input_tag);
            if (held_match || pressed_match) && !to_activate.contains(&spec.ability_id) {
                to_activate.push(spec.ability_id.clone());
            }
            if self.released_tags.contains(input_tag) && !to_release.contains(&spec.ability_id) {
                to_release.push(spec.ability_id.clone());
            }
        }

        self.pressed_tags.clear();
        self.released_tags.clear();
        (to_activate, to_release)
    }
}

// ============================================================================
// CameraModeStack (Mirrors ULyraCameraMode & ULyraCameraModeStack)
// ============================================================================

/// Canonical Lyra camera archetypes covering third-person shoulder rigs, ADS zoom,
/// top-down arena cameras, and death/spectator orbits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum CameraModeKind {
    ThirdPersonOffset,
    FirstPersonAds,
    TopDownArena,
    DeathOrbit,
}

impl CameraModeKind {
    /// Returns a stable string identifier used in `FeelSpecKnob` keys.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThirdPersonOffset => "third_person_offset",
            Self::FirstPersonAds => "first_person_ads",
            Self::TopDownArena => "top_down_arena",
            Self::DeathOrbit => "death_orbit",
        }
    }
}

/// Interpolation curve shape for [`CameraModeStack`] transitions.
///
/// Mirrors `ELyraCameraModeBlendFunction` (`Source/LyraGame/Camera/LyraCameraMode.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum CameraBlendFunction {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl CameraBlendFunction {
    /// Maps linear `alpha` in `[0.0, 1.0]` to a blend weight in `[0.0, 1.0]`.
    #[must_use]
    pub fn evaluate(self, alpha: f32, exponent: f32) -> f32 {
        let a = alpha.clamp(0.0, 1.0);
        let exp = if exponent > 0.0 { exponent } else { 1.0 };
        match self {
            Self::Linear => a,
            Self::EaseIn => a.powf(exp),
            Self::EaseOut => 1.0 - (1.0 - a).powf(exp),
            Self::EaseInOut => {
                if a < 0.5 {
                    0.5 * (2.0 * a).powf(exp)
                } else {
                    1.0 - 0.5 * (2.0 * (1.0 - a)).powf(exp)
                }
            }
        }
    }

    /// Exact analytical inverse mapping `weight` in `[0.0, 1.0]` back to linear `alpha`,
    /// preserving continuous curve velocity when an interrupted mode is re-pushed.
    ///
    /// Mirrors `ULyraCameraMode::SetBlendWeight` (`LyraCameraMode.cpp:147-176`).
    #[must_use]
    pub fn invert_weight(self, weight: f32, exponent: f32) -> f32 {
        let w = weight.clamp(0.0, 1.0);
        let inv_exp = if exponent > 0.0 { 1.0 / exponent } else { 1.0 };
        match self {
            Self::Linear => w,
            Self::EaseIn => w.powf(inv_exp),
            Self::EaseOut => 1.0 - (1.0 - w).powf(inv_exp),
            Self::EaseInOut => {
                if w < 0.5 {
                    0.5 * (2.0 * w).powf(inv_exp)
                } else {
                    1.0 - 0.5 * (2.0 * (1.0 - w)).powf(inv_exp)
                }
            }
        }
    }
}

/// Pure-data specification for a camera mode layer inside [`CameraModeStack`].
///
/// Mirrors `ULyraCameraMode` (`Source/LyraGame/Camera/LyraCameraMode.h`) and
/// `ULyraCameraMode_TopDownArenaCamera`.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraModeSpec {
    pub id: String,
    pub kind: CameraModeKind,
    pub camera_type_tag: GameplayTag,
    /// Horizontal field of view in degrees (clamped `[5.0, 170.0]`).
    pub fov_deg: f32,
    /// Local pivot offset relative to character origin in meters.
    pub pivot_offset: Vec3,
    /// Camera spring-arm / loft distance in meters (`>= 0.0`).
    pub arm_length: f32,
    /// Minimum view pitch in degrees.
    pub pitch_min_deg: f32,
    /// Maximum view pitch in degrees.
    pub pitch_max_deg: f32,
    /// Duration (in seconds) required for this mode to blend to full opacity (`weight = 1.0`).
    pub blend_time: f32,
    /// Curve shape controlling blend progression.
    pub blend_function: CameraBlendFunction,
    /// Curve exponent (`>= 0.01`, default `4.0` matching Lyra).
    pub blend_exponent: f32,
}

impl Default for CameraModeSpec {
    fn default() -> Self {
        Self::third_person_default()
    }
}

impl CameraModeSpec {
    /// Standard over-the-shoulder Lyra third-person camera preset.
    #[must_use]
    pub fn third_person_default() -> Self {
        Self {
            id: "CM_ThirdPerson".into(),
            kind: CameraModeKind::ThirdPersonOffset,
            camera_type_tag: GameplayTag::new("Camera.Mode.ThirdPerson"),
            fov_deg: 80.0,
            pivot_offset: Vec3::new(0.45, 1.55, 0.0),
            arm_length: 3.25,
            pitch_min_deg: -80.0,
            pitch_max_deg: 80.0,
            blend_time: 0.4,
            blend_function: CameraBlendFunction::EaseOut,
            blend_exponent: 4.0,
        }
    }

    /// Snappy ADS / First-person focus zoom preset (`Camera.Mode.ADS`).
    #[must_use]
    pub fn first_person_ads_default() -> Self {
        Self {
            id: "CM_FirstPersonADS".into(),
            kind: CameraModeKind::FirstPersonAds,
            camera_type_tag: GameplayTag::new("Camera.Mode.ADS"),
            fov_deg: 55.0,
            pivot_offset: Vec3::new(0.0, 1.65, 0.0),
            arm_length: 0.0,
            pitch_min_deg: -85.0,
            pitch_max_deg: 85.0,
            blend_time: 0.18,
            blend_function: CameraBlendFunction::EaseOut,
            blend_exponent: 3.0,
        }
    }

    /// High-loft Top-Down Arena camera preset mirroring `ULyraCameraMode_TopDownArenaCamera`.
    #[must_use]
    pub fn top_down_arena_default() -> Self {
        Self {
            id: "CM_TopDownArena".into(),
            kind: CameraModeKind::TopDownArena,
            camera_type_tag: GameplayTag::new("Camera.Mode.TopDownArena"),
            fov_deg: 50.0,
            pivot_offset: Vec3::new(0.0, 2.0, 0.0),
            arm_length: 22.0,
            pitch_min_deg: -75.0,
            pitch_max_deg: -45.0,
            blend_time: 0.6,
            blend_function: CameraBlendFunction::EaseInOut,
            blend_exponent: 2.5,
        }
    }

    /// Pulled-back spectator/death orbit preset.
    #[must_use]
    pub fn death_orbit_default() -> Self {
        Self {
            id: "CM_DeathOrbit".into(),
            kind: CameraModeKind::DeathOrbit,
            camera_type_tag: GameplayTag::new("Camera.Mode.DeathOrbit"),
            fov_deg: 90.0,
            pivot_offset: Vec3::new(0.0, 1.1, 0.0),
            arm_length: 5.5,
            pitch_min_deg: -60.0,
            pitch_max_deg: 25.0,
            blend_time: 0.5,
            blend_function: CameraBlendFunction::EaseOut,
            blend_exponent: 4.0,
        }
    }

    /// Produces a [`CameraModeView`] snapshot from this mode's parameters.
    #[must_use]
    pub fn to_view(&self) -> CameraModeView {
        CameraModeView {
            fov_deg: self.fov_deg.clamp(5.0, 170.0),
            pivot_offset: self.pivot_offset,
            arm_length: self.arm_length.max(0.0),
            pitch_min_deg: self.pitch_min_deg.clamp(-89.9, 89.9),
            pitch_max_deg: self.pitch_max_deg.clamp(-89.9, 89.9),
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] definitions for Foreplay's Inspector and AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        let prefix = format!("experience.camera.{}", self.kind.as_str());
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.fov_deg"),
                intent: format!("Horizontal field of view for camera mode `{}`", self.id),
                unit: "deg".into(),
                min: 20.0,
                max: 140.0,
                default_value: f64::from(self.fov_deg),
            },
            FeelSpecKnob {
                key: format!("{prefix}.arm_length"),
                intent: format!("Spring-arm / loft distance for camera mode `{}`", self.id),
                unit: "m".into(),
                min: 0.0,
                max: 45.0,
                default_value: f64::from(self.arm_length),
            },
            FeelSpecKnob {
                key: format!("{prefix}.pivot_offset_x"),
                intent: format!("Lateral shoulder offset for camera mode `{}`", self.id),
                unit: "m".into(),
                min: -3.0,
                max: 3.0,
                default_value: f64::from(self.pivot_offset.x),
            },
            FeelSpecKnob {
                key: format!("{prefix}.pivot_offset_y"),
                intent: format!(
                    "Vertical eye/pivot height offset for camera mode `{}`",
                    self.id
                ),
                unit: "m".into(),
                min: -2.0,
                max: 6.0,
                default_value: f64::from(self.pivot_offset.y),
            },
            FeelSpecKnob {
                key: format!("{prefix}.pivot_offset_z"),
                intent: format!(
                    "Forward/backward pivot offset for camera mode `{}`",
                    self.id
                ),
                unit: "m".into(),
                min: -3.0,
                max: 3.0,
                default_value: f64::from(self.pivot_offset.z),
            },
            FeelSpecKnob {
                key: format!("{prefix}.blend_time"),
                intent: format!(
                    "Transition duration to full weight for camera mode `{}`",
                    self.id
                ),
                unit: "s".into(),
                min: 0.0,
                max: 3.0,
                default_value: f64::from(self.blend_time),
            },
        ]
    }
}

/// Blended output view produced by [`CameraModeStack::evaluate`].
///
/// Mirrors `FLyraCameraModeView` (`Source/LyraGame/Camera/LyraCameraMode.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraModeView {
    pub fov_deg: f32,
    pub pivot_offset: Vec3,
    pub arm_length: f32,
    pub pitch_min_deg: f32,
    pub pitch_max_deg: f32,
}

impl Default for CameraModeView {
    fn default() -> Self {
        CameraModeSpec::third_person_default().to_view()
    }
}

impl CameraModeView {
    /// Linearly blends `self` toward `other` by `other_weight` clamped to `[0.0, 1.0]`.
    pub fn blend(&mut self, other: &Self, other_weight: f32) {
        if other_weight <= 0.0 {
            return;
        }
        if other_weight >= 1.0 {
            *self = *other;
            return;
        }
        let w = other_weight;
        self.fov_deg += (other.fov_deg - self.fov_deg) * w;
        self.pivot_offset = self.pivot_offset.lerp(other.pivot_offset, w);
        self.arm_length += (other.arm_length - self.arm_length) * w;
        self.pitch_min_deg += (other.pitch_min_deg - self.pitch_min_deg) * w;
        self.pitch_max_deg += (other.pitch_max_deg - self.pitch_max_deg) * w;
    }
}

/// Runtime entry inside [`CameraModeStack`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraModeLayer {
    pub spec: CameraModeSpec,
    pub blend_alpha: f32,
    pub blend_weight: f32,
}

impl CameraModeLayer {
    fn set_blend_weight(&mut self, weight: f32) {
        self.blend_weight = weight.clamp(0.0, 1.0);
        self.blend_alpha = self
            .spec
            .blend_function
            .invert_weight(self.blend_weight, self.spec.blend_exponent);
    }

    fn update_blending(&mut self, dt: f32) {
        if self.spec.blend_time > 0.0 {
            self.blend_alpha = (self.blend_alpha + dt.max(0.0) / self.spec.blend_time).min(1.0);
        } else {
            self.blend_alpha = 1.0;
        }
        self.blend_weight = self
            .spec
            .blend_function
            .evaluate(self.blend_alpha, self.spec.blend_exponent)
            .clamp(0.0, 1.0);
    }
}

/// Lyra-style weighted camera mode blend stack (`layers[0]` = top, `layers.last()` = base).
///
/// Mirrors `ULyraCameraModeStack` (`Source/LyraGame/Camera/LyraCameraMode.cpp`) with:
/// - Smooth interruption contribution preservation when an existing lower layer is re-pushed
/// - Top-down contribution culling when any layer reaches opaque `blend_weight >= 1.0`
/// - Corrected `top_blend_info()` inspection (fixing UE5 Lyra's `.Last()` bug)
/// - Live [`FeelSpecKnob`] export across all active layers
#[derive(Component, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraModeStack {
    active: bool,
    layers: Vec<CameraModeLayer>,
    last_view: CameraModeView,
    total_culled_layers: u64,
}

impl Default for CameraModeStack {
    fn default() -> Self {
        Self::new()
    }
}

impl CameraModeStack {
    /// Creates an active empty `CameraModeStack`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            active: true,
            layers: Vec::new(),
            last_view: CameraModeView::default(),
            total_culled_layers: 0,
        }
    }

    /// Activates stack evaluation.
    pub fn activate(&mut self) {
        self.active = true;
    }

    /// Deactivates stack evaluation (returns last cached view without advancing weights).
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Returns `true` when the stack is active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Number of currently stacked layers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if no camera modes are stacked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Immutable slice of layers ordered top (`0`) to bottom (`len - 1`).
    #[must_use]
    pub fn layers(&self) -> &[CameraModeLayer] {
        &self.layers
    }

    /// Total number of occluded lower layers culled when an upper layer reached `weight = 1.0`.
    #[must_use]
    pub const fn total_culled_layers(&self) -> u64 {
        self.total_culled_layers
    }

    /// Pushes `spec` to the top (`index 0`) of the stack.
    ///
    /// If `spec.id` is already at index `0`, updates its parameters without resetting blend progress.
    /// If `spec.id` is lower in the stack, computes its current visible contribution
    /// (`prod(1 - w_i) * w_existing`) and promotes it to index `0` starting from that exact weight,
    /// eliminating camera snaps during mid-blend reversals.
    pub fn push_mode(&mut self, spec: CameraModeSpec) {
        if let Some(top) = self.layers.first_mut()
            && top.spec.id == spec.id
        {
            top.spec = spec;
            return;
        }

        let mut existing_index = None;
        let mut existing_contribution = 1.0_f32;
        for (idx, layer) in self.layers.iter().enumerate() {
            if layer.spec.id == spec.id {
                existing_index = Some(idx);
                existing_contribution *= layer.blend_weight;
                break;
            }
            existing_contribution *= 1.0 - layer.blend_weight;
        }

        if let Some(idx) = existing_index {
            self.layers.remove(idx);
        } else {
            existing_contribution = 0.0;
        }

        let should_blend = spec.blend_time > 0.0 && !self.layers.is_empty();
        let initial_weight = if should_blend {
            existing_contribution.clamp(0.0, 1.0)
        } else {
            1.0
        };

        let mut layer = CameraModeLayer {
            spec,
            blend_alpha: 0.0,
            blend_weight: 0.0,
        };
        layer.set_blend_weight(initial_weight);
        self.layers.insert(0, layer);

        // Base layer at the bottom of the stack is always 100% opaque.
        if let Some(bottom) = self.layers.last_mut() {
            bottom.set_blend_weight(1.0);
        }
    }

    /// Removes the mode matching `mode_id` from the stack.
    ///
    /// Returns `true` if a matching layer was found and removed. Ensures any remaining bottom
    /// base layer stays weighted at `1.0`.
    pub fn pop_mode(&mut self, mode_id: &str) -> bool {
        let Some(pos) = self.layers.iter().position(|l| l.spec.id == mode_id) else {
            return false;
        };
        self.layers.remove(pos);
        if let Some(bottom) = self.layers.last_mut() {
            bottom.set_blend_weight(1.0);
        }
        true
    }

    /// Advances layer blend weights by `dt`, culls completely occluded lower layers (`weight >= 1.0`),
    /// and computes the bottom-up interpolated [`CameraModeView`].
    pub fn evaluate(&mut self, dt: f32) -> CameraModeView {
        if !self.active || self.layers.is_empty() {
            return self.last_view;
        }

        let mut truncate_len = self.layers.len();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            layer.update_blending(dt);
            if layer.blend_weight >= 1.0 - 1e-6 {
                layer.set_blend_weight(1.0);
                truncate_len = idx + 1;
                break;
            }
        }

        if truncate_len < self.layers.len() {
            let culled = self.layers.len() - truncate_len;
            self.total_culled_layers += culled as u64;
            self.layers.truncate(truncate_len);
        }

        // Blend bottom-up: start at the opaque base layer and apply layers[len-2 ..= 0].
        let mut out = self
            .layers
            .last()
            .map(|l| l.spec.to_view())
            .unwrap_or_default();
        for layer in self.layers.iter().rev().skip(1) {
            out.blend(&layer.spec.to_view(), layer.blend_weight);
        }

        self.last_view = out;
        out
    }

    /// Returns `(blend_weight, camera_type_tag, mode_id)` for the **top** layer (`layers[0]`).
    ///
    /// Explicitly fixes UE5 Lyra's `GetBlendInfo` bug where `CameraModeStack.Last()` read the
    /// bottom layer instead of the top layer.
    #[must_use]
    pub fn top_blend_info(&self) -> Option<(f32, &GameplayTag, &str)> {
        self.layers.first().map(|top| {
            (
                top.blend_weight,
                &top.spec.camera_type_tag,
                top.spec.id.as_str(),
            )
        })
    }

    /// Exports [`FeelSpecKnob`] definitions for every layer currently in the stack.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        let mut knobs = Vec::new();
        for layer in &self.layers {
            knobs.extend(layer.spec.to_feel_spec_knobs());
        }
        knobs
    }
}

// ============================================================================
// Modular ExperienceDefinition, GameFeaturePlugin, Actions & Rollback Receipts
// ============================================================================

/// Component specification payload injected onto matching entities by
/// [`GameFeatureAction::InjectComponents`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct InjectedComponentSpec {
    pub component_type: String,
    pub properties: BTreeMap<String, IrValue>,
}

/// Declarative modular feature action applied on Experience/Plugin activation and
/// deterministically reverted in reverse FILO order on deactivation.
///
/// Mirrors UE5 Lyra's `UGameFeatureAction_*` suite (`AddComponents`, `AddAbilities`,
/// `AddInputBinding`, `AddWidgets`, plus camera mode registration).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum GameFeatureAction {
    /// Injects declarative component payloads onto all entities whose `ForeplayNodeMeta::godot_class`
    /// equals `target_class` (or `"*"` for all registered entities).
    InjectComponents {
        target_class: String,
        components: Vec<InjectedComponentSpec>,
    },
    /// Grants an [`AbilitySetSpec`] onto matching entities (`GrantedAbilitySetRegistry`).
    GrantAbilitySet {
        target_class: String,
        ability_set: AbilitySetSpec,
    },
    /// Binds a modular [`InputTagConfig`] overlay onto matching entities (`InputTagRouter`).
    BindInputTagConfig {
        target_class: String,
        input_config: InputTagConfig,
    },
    /// Registers a HUD/UI layout widget into a named layer/slot in [`ExperienceUiRegistry`].
    RegisterWidgetLayout {
        layer_tag: GameplayTag,
        slot_tag: Option<GameplayTag>,
        widget_id: String,
        z_order: i32,
    },
    /// Registers a [`CameraModeSpec`] into [`GlobalCameraModeCatalog`] and, when `target_class`
    /// is specified, pushes/registers it on matching entities' [`CameraModeStack`].
    RegisterCameraMode {
        target_class: Option<String>,
        mode: CameraModeSpec,
        push_immediately: bool,
    },
}

impl GameFeatureAction {
    /// Validates action invariants before mutating the ECS `World`.
    pub fn validate(&self) -> Result<(), ExperienceError> {
        match self {
            Self::InjectComponents {
                target_class,
                components,
            } => {
                if target_class.trim().is_empty() || components.is_empty() {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::InjectComponents".into(),
                        reason: "target_class and components must be non-empty".into(),
                    });
                }
                if components
                    .iter()
                    .any(|c| c.component_type.trim().is_empty())
                {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::InjectComponents".into(),
                        reason: "component_type must not be empty".into(),
                    });
                }
            }
            Self::GrantAbilitySet {
                target_class,
                ability_set,
            } => {
                if target_class.trim().is_empty() || ability_set.id.trim().is_empty() {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::GrantAbilitySet".into(),
                        reason: "target_class and ability_set.id must not be empty".into(),
                    });
                }
            }
            Self::BindInputTagConfig {
                target_class,
                input_config,
            } => {
                if target_class.trim().is_empty() {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::BindInputTagConfig".into(),
                        reason: "target_class must not be empty".into(),
                    });
                }
                input_config.validate()?;
            }
            Self::RegisterWidgetLayout {
                layer_tag,
                widget_id,
                ..
            } => {
                if !layer_tag.is_valid() || widget_id.trim().is_empty() {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::RegisterWidgetLayout".into(),
                        reason: "layer_tag must be valid and widget_id must not be empty".into(),
                    });
                }
            }
            Self::RegisterCameraMode { mode, .. } => {
                if mode.id.trim().is_empty() || !mode.camera_type_tag.is_valid() {
                    return Err(ExperienceError::InvalidConfiguration {
                        context: "GameFeatureAction::RegisterCameraMode".into(),
                        reason: "camera mode id and camera_type_tag must be valid".into(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Reusable modular set of [`GameFeatureAction`]s and plugin dependencies composable
/// across multiple experiences.
///
/// Mirrors `ULyraExperienceActionSet` (`Source/LyraGame/GameModes/LyraExperienceActionSet.h`).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct ExperienceActionSet {
    pub id: String,
    pub game_features_to_enable: Vec<String>,
    pub actions: Vec<GameFeatureAction>,
}

/// Top-level declarative game mode / feature assembly configuration.
///
/// Mirrors `ULyraExperienceDefinition` (`Source/LyraGame/GameModes/LyraExperienceDefinition.h`).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct ExperienceDefinition {
    pub id: String,
    pub display_name: String,
    pub game_features_to_enable: Vec<String>,
    pub default_pawn_data: Option<PawnData>,
    pub actions: Vec<GameFeatureAction>,
    pub action_sets: Vec<ExperienceActionSet>,
}

impl ExperienceDefinition {
    /// Creates an empty named `ExperienceDefinition`.
    #[must_use]
    pub fn new(id: impl Into<String>, display_name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            display_name: display_name.into(),
            ..Self::default()
        }
    }

    /// Exports [`FeelSpecKnob`] definitions for the experience's `default_pawn_data` camera
    /// mode and any [`GameFeatureAction::RegisterCameraMode`] actions.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        let mut knobs = Vec::new();
        if let Some(pawn_data) = &self.default_pawn_data
            && let Some(cam) = &pawn_data.default_camera_mode
        {
            knobs.extend(cam.to_feel_spec_knobs());
        }
        for action in self
            .actions
            .iter()
            .chain(self.action_sets.iter().flat_map(|s| s.actions.iter()))
        {
            if let GameFeatureAction::RegisterCameraMode { mode, .. } = action {
                knobs.extend(mode.to_feel_spec_knobs());
            }
        }
        knobs
    }
}

/// Lifecycle state of a [`GameFeaturePlugin`] in [`GameFeatureRegistry`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum GameFeaturePluginState {
    Unloaded,
    Registered,
    Loaded,
    Active,
}

/// Self-contained modular feature plugin (mirrors `.uplugin` + `UGameFeatureData`,
/// e.g., `ShooterCore`, `TopDownArena`, `ShooterExplorer`).
#[derive(Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameFeaturePlugin {
    pub id: String,
    pub version: String,
    pub description: String,
    pub dependencies: Vec<String>,
    pub actions: Vec<GameFeatureAction>,
    pub tags: Vec<GameplayTag>,
    pub enabled_by_default: bool,
}

impl GameFeaturePlugin {
    /// Creates a new `GameFeaturePlugin`.
    #[must_use]
    pub fn new(id: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            version: version.into(),
            ..Self::default()
        }
    }
}

/// Per-entity ECS component storing dynamically injected component payloads keyed by action handle.
#[derive(Component, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct DynamicInjectedComponents {
    /// Maps `(handle_id, component_type)` -> injected properties.
    pub grants: BTreeMap<u64, Vec<InjectedComponentSpec>>,
}

impl DynamicInjectedComponents {
    /// Returns `true` if a component with `component_type` is currently active on the entity.
    #[must_use]
    pub fn has_component(&self, component_type: &str) -> bool {
        self.grants
            .values()
            .flatten()
            .any(|spec| spec.component_type == component_type)
    }

    /// Returns the most recently granted properties for `component_type`, if present.
    #[must_use]
    pub fn get_properties(&self, component_type: &str) -> Option<&BTreeMap<String, IrValue>> {
        self.grants
            .values()
            .rev()
            .flatten()
            .find(|spec| spec.component_type == component_type)
            .map(|spec| &spec.properties)
    }
}

/// Per-entity ECS component tracking modular [`AbilitySetSpec`] grants keyed by handle.
#[derive(Component, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct GrantedAbilitySetRegistry {
    pub sets: BTreeMap<u64, AbilitySetSpec>,
}

impl GrantedAbilitySetRegistry {
    /// Returns all currently granted abilities across active ability sets.
    #[must_use]
    pub fn all_abilities(&self) -> Vec<&AbilityGrantSpec> {
        self.sets
            .values()
            .flat_map(|s| s.abilities.iter())
            .collect()
    }

    /// Returns `true` if an ability with `ability_id` is currently granted.
    #[must_use]
    pub fn has_ability(&self, ability_id: &str) -> bool {
        self.sets
            .values()
            .flat_map(|s| s.abilities.iter())
            .any(|a| a.ability_id == ability_id)
    }

    /// Returns `true` if an attribute set with `attribute_set_id` is currently granted.
    #[must_use]
    pub fn has_attribute_set(&self, attribute_set_id: &str) -> bool {
        self.sets
            .values()
            .flat_map(|s| s.attribute_sets.iter())
            .any(|a| a.attribute_set_id == attribute_set_id)
    }
}

/// Registered widget layout entry stored in [`ExperienceUiRegistry`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct RegisteredWidgetEntry {
    pub handle: u64,
    pub layer_tag: GameplayTag,
    pub slot_tag: Option<GameplayTag>,
    pub widget_id: String,
    pub z_order: i32,
}

/// `World` resource tracking modular UI widget/HUD registrations from active experiences.
#[derive(Resource, Clone, Default, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ExperienceUiRegistry {
    entries: BTreeMap<u64, RegisteredWidgetEntry>,
}

impl ExperienceUiRegistry {
    /// Lists all active widget registrations ordered deterministically by `(layer_tag, z_order, widget_id)`.
    #[must_use]
    pub fn active_widgets(&self) -> Vec<&RegisteredWidgetEntry> {
        let mut list: Vec<_> = self.entries.values().collect();
        list.sort_by(|a, b| {
            a.layer_tag
                .cmp(&b.layer_tag)
                .then_with(|| a.z_order.cmp(&b.z_order))
                .then_with(|| a.widget_id.cmp(&b.widget_id))
        });
        list
    }

    /// Checks whether `widget_id` is currently registered.
    #[must_use]
    pub fn contains_widget(&self, widget_id: &str) -> bool {
        self.entries.values().any(|e| e.widget_id == widget_id)
    }
}

/// `World` resource tracking globally registered [`CameraModeSpec`]s by handle.
#[derive(Resource, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct GlobalCameraModeCatalog {
    modes: BTreeMap<u64, CameraModeSpec>,
}

impl GlobalCameraModeCatalog {
    /// Looks up an active registered [`CameraModeSpec`] by `mode_id`.
    #[must_use]
    pub fn get(&self, mode_id: &str) -> Option<&CameraModeSpec> {
        self.modes.values().rev().find(|m| m.id == mode_id)
    }

    /// Number of active global camera mode registrations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.modes.len()
    }

    /// Returns `true` when no global camera modes are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }
}

/// `World` resource tracking active experience metadata (default pawn data & active IDs).
#[derive(Resource, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct ActiveExperienceState {
    pub active_experience_ids: Vec<String>,
    pub default_pawn_data: Option<PawnData>,
}

/// Undo token recorded for a single applied [`GameFeatureAction`] inside an [`ExperienceActivationReceipt`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum AppliedActionRecord {
    InjectedComponents {
        handle: u64,
        entity_bits: Vec<u64>,
    },
    GrantedAbilitySet {
        handle: u64,
        entity_bits: Vec<u64>,
    },
    BoundInputTagConfig {
        handle: u64,
        entity_bits: Vec<u64>,
    },
    RegisteredWidgetLayout {
        handle: u64,
    },
    RegisteredCameraMode {
        handle: u64,
        mode_id: String,
        pushed_entity_bits: Vec<u64>,
    },
}

/// Deterministic, serializable receipt returned by [`ExperienceManager::activate_experience`].
///
/// Captures the exact plugin activation sequence and action undo records so
/// [`ExperienceManager::deactivate_experience`] tears down every mutation in strict FILO order.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct ExperienceActivationReceipt {
    pub receipt_id: u64,
    pub experience_id: String,
    pub activated_plugins_order: Vec<String>,
    pub applied_actions: Vec<AppliedActionRecord>,
}

/// Registry holding [`GameFeaturePlugin`]s, [`ExperienceDefinition`]s, and refcounted activation states.
///
/// Unlike UE5 Lyra's `#if WITH_EDITOR`-only `GameFeaturePluginRequestCountMap`, refcounting works
/// identically in editor, server, and standalone builds.
#[derive(Resource, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct GameFeatureRegistry {
    plugins: BTreeMap<String, GameFeaturePlugin>,
    plugin_states: BTreeMap<String, GameFeaturePluginState>,
    plugin_refcounts: BTreeMap<String, u32>,
    experiences: BTreeMap<String, ExperienceDefinition>,
}

impl GameFeatureRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a [`GameFeaturePlugin`].
    pub fn register_plugin(&mut self, plugin: GameFeaturePlugin) {
        let id = plugin.id.clone();
        self.plugins.insert(id.clone(), plugin);
        self.plugin_states
            .entry(id.clone())
            .or_insert(GameFeaturePluginState::Registered);
        self.plugin_refcounts.entry(id).or_insert(0);
    }

    /// Registers an [`ExperienceDefinition`].
    pub fn register_experience(&mut self, experience: ExperienceDefinition) {
        self.experiences.insert(experience.id.clone(), experience);
    }

    /// Looks up a registered [`GameFeaturePlugin`].
    #[must_use]
    pub fn plugin(&self, plugin_id: &str) -> Option<&GameFeaturePlugin> {
        self.plugins.get(plugin_id)
    }

    /// Returns the lifecycle state of `plugin_id`.
    #[must_use]
    pub fn plugin_state(&self, plugin_id: &str) -> GameFeaturePluginState {
        self.plugin_states
            .get(plugin_id)
            .copied()
            .unwrap_or(GameFeaturePluginState::Unloaded)
    }

    /// Returns the active refcount of `plugin_id`.
    #[must_use]
    pub fn plugin_refcount(&self, plugin_id: &str) -> u32 {
        self.plugin_refcounts.get(plugin_id).copied().unwrap_or(0)
    }

    /// Looks up a registered [`ExperienceDefinition`].
    #[must_use]
    pub fn experience(&self, experience_id: &str) -> Option<&ExperienceDefinition> {
        self.experiences.get(experience_id)
    }

    /// Resolves the deterministic topological plugin dependency closure for `root_plugins`,
    /// returning an error on missing plugins or dependency cycles.
    pub fn resolve_plugin_order(
        &self,
        root_plugins: &[String],
    ) -> Result<Vec<String>, ExperienceError> {
        let mut order = Vec::new();
        let mut visiting = BTreeSet::new();
        let mut visited = BTreeSet::new();

        for plugin_id in root_plugins {
            self.visit_plugin_dfs(plugin_id, &mut visiting, &mut visited, &mut order)?;
        }

        Ok(order)
    }

    fn visit_plugin_dfs(
        &self,
        plugin_id: &str,
        visiting: &mut BTreeSet<String>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) -> Result<(), ExperienceError> {
        if visited.contains(plugin_id) {
            return Ok(());
        }
        if !visiting.insert(plugin_id.to_string()) {
            return Err(ExperienceError::CyclicPluginDependency(
                plugin_id.to_string(),
            ));
        }

        let plugin = self
            .plugins
            .get(plugin_id)
            .ok_or_else(|| ExperienceError::MissingPlugin(plugin_id.to_string()))?;

        for dep in &plugin.dependencies {
            self.visit_plugin_dfs(dep, visiting, visited, order)?;
        }

        visiting.remove(plugin_id);
        visited.insert(plugin_id.to_string());
        order.push(plugin_id.to_string());
        Ok(())
    }
}

/// Coordinator managing modular Experience activation, dynamic late-spawned entity hydration,
/// transactional rollback on partial failure, and strict FILO deactivation.
#[derive(Resource, Clone, Default, PartialEq, Debug, Serialize, Deserialize)]
pub struct ExperienceManager {
    pub registry: GameFeatureRegistry,
    next_receipt_id: u64,
    next_action_handle: u64,
    active_receipts: BTreeMap<u64, ExperienceActivationReceipt>,
    deactivated_receipts: BTreeSet<u64>,
    /// Tracks active `(receipt_id, action)` pairs so late-spawned entities can be hydrated cleanly.
    active_actions_by_receipt: BTreeMap<u64, Vec<GameFeatureAction>>,
}

impl ExperienceManager {
    /// Creates an `ExperienceManager` wrapping a [`GameFeatureRegistry`].
    #[must_use]
    pub fn new(registry: GameFeatureRegistry) -> Self {
        Self {
            registry,
            next_receipt_id: 1,
            next_action_handle: 1,
            active_receipts: BTreeMap::new(),
            deactivated_receipts: BTreeSet::new(),
            active_actions_by_receipt: BTreeMap::new(),
        }
    }

    /// Validates that `experience_id` exists, all transitive plugins exist without cycles,
    /// and every action passes validation before touching `world`.
    pub fn validate_experience(
        &self,
        experience_id: &str,
    ) -> Result<(ExperienceDefinition, Vec<String>, Vec<GameFeatureAction>), ExperienceError> {
        let exp = self
            .registry
            .experience(experience_id)
            .ok_or_else(|| ExperienceError::ExperienceNotFound(experience_id.to_string()))?
            .clone();

        let mut root_plugins = exp.game_features_to_enable.clone();
        for set in &exp.action_sets {
            for p in &set.game_features_to_enable {
                if !root_plugins.contains(p) {
                    root_plugins.push(p.clone());
                }
            }
        }

        let ordered_plugins = self.registry.resolve_plugin_order(&root_plugins)?;

        let mut ordered_actions = Vec::new();
        for plugin_id in &ordered_plugins {
            let plugin = self
                .registry
                .plugin(plugin_id)
                .ok_or_else(|| ExperienceError::MissingPlugin(plugin_id.clone()))?;
            for action in &plugin.actions {
                action.validate()?;
                ordered_actions.push(action.clone());
            }
        }
        for action in &exp.actions {
            action.validate()?;
            ordered_actions.push(action.clone());
        }
        for set in &exp.action_sets {
            for action in &set.actions {
                action.validate()?;
                ordered_actions.push(action.clone());
            }
        }

        Ok((exp, ordered_plugins, ordered_actions))
    }

    /// Activates `experience_id` against `world`, returning a deterministic [`ExperienceActivationReceipt`].
    ///
    /// If any action fails mid-activation, all previously executed actions and plugin refcounts are
    /// rolled back in strict reverse order before returning `Err`.
    pub fn activate_experience(
        &mut self,
        experience_id: &str,
        world: &mut World,
    ) -> Result<ExperienceActivationReceipt, ExperienceError> {
        self.activate_experience_with_guard(experience_id, world, |_, _| Ok(()))
    }

    fn activate_experience_with_guard(
        &mut self,
        experience_id: &str,
        world: &mut World,
        mut pre_action_guard: impl FnMut(usize, &GameFeatureAction) -> Result<(), String>,
    ) -> Result<ExperienceActivationReceipt, ExperienceError> {
        let (exp, ordered_plugins, ordered_actions) = self.validate_experience(experience_id)?;
        let prev_state = world.get_resource::<ActiveExperienceState>().cloned();

        // Ensure supporting World resources exist.
        if world.get_resource::<ExperienceUiRegistry>().is_none() {
            world.insert_resource(ExperienceUiRegistry::default());
        }
        if world.get_resource::<GlobalCameraModeCatalog>().is_none() {
            world.insert_resource(GlobalCameraModeCatalog::default());
        }
        if world.get_resource::<ActiveExperienceState>().is_none() {
            world.insert_resource(ActiveExperienceState::default());
        }

        // Increment plugin refcounts in topological order.
        for plugin_id in &ordered_plugins {
            let count = self
                .registry
                .plugin_refcounts
                .entry(plugin_id.clone())
                .or_insert(0);
            *count += 1;
            self.registry
                .plugin_states
                .insert(plugin_id.clone(), GameFeaturePluginState::Active);
        }

        let mut applied_actions = Vec::with_capacity(ordered_actions.len());
        for (action_idx, action) in ordered_actions.iter().enumerate() {
            let handle = self.next_action_handle;
            self.next_action_handle += 1;
            let step_result = pre_action_guard(action_idx, action)
                .and_then(|()| apply_action_to_world(action, handle, None, world));
            match step_result {
                Ok(record) => applied_actions.push(record),
                Err(reason) => {
                    // Rollback-safe unwinding in reverse FILO order.
                    for rec in applied_actions.iter().rev() {
                        revert_action_record(rec, world);
                    }
                    self.decrement_plugins(&ordered_plugins);
                    if let Some(prev) = prev_state {
                        world.insert_resource(prev);
                    }
                    return Err(ExperienceError::ActionExecutionFailed {
                        action_index: action_idx,
                        reason,
                    });
                }
            }
        }

        // Update ActiveExperienceState resource.
        if let Some(mut active_state) = world.get_resource_mut::<ActiveExperienceState>() {
            active_state.active_experience_ids.push(exp.id.clone());
            if exp.default_pawn_data.is_some() {
                active_state.default_pawn_data = exp.default_pawn_data.clone();
            }
        }

        let receipt_id = self.next_receipt_id;
        self.next_receipt_id += 1;

        let receipt = ExperienceActivationReceipt {
            receipt_id,
            experience_id: exp.id,
            activated_plugins_order: ordered_plugins,
            applied_actions,
        };
        self.active_receipts.insert(receipt_id, receipt.clone());
        self.active_actions_by_receipt
            .insert(receipt_id, ordered_actions);

        Ok(receipt)
    }

    /// Hydrates a newly spawned entity with all active experiences' actions and records those
    /// mutations onto the corresponding receipts so later deactivation still cleans them up.
    pub fn apply_active_experiences_to_entity(
        &mut self,
        entity: Entity,
        world: &mut World,
    ) -> Result<usize, ExperienceError> {
        let receipt_ids: Vec<u64> = self.active_receipts.keys().copied().collect();
        let mut applied_count = 0;

        for receipt_id in receipt_ids {
            let Some(actions) = self.active_actions_by_receipt.get(&receipt_id).cloned() else {
                continue;
            };
            for action in &actions {
                let handle = self.next_action_handle;
                self.next_action_handle += 1;
                if let Ok(record) = apply_action_to_world(action, handle, Some(entity), world)
                    && let Some(receipt) = self.active_receipts.get_mut(&receipt_id)
                {
                    receipt.applied_actions.push(record);
                    applied_count += 1;
                }
            }
        }

        Ok(applied_count)
    }

    /// Deactivates a previously activated experience strictly in FILO order using its
    /// [`ExperienceActivationReceipt`], refcount-safe with shared plugins.
    pub fn deactivate_experience(
        &mut self,
        receipt: &ExperienceActivationReceipt,
        world: &mut World,
    ) -> Result<(), ExperienceError> {
        if self.deactivated_receipts.contains(&receipt.receipt_id) {
            return Err(ExperienceError::ReceiptAlreadyDeactivated(
                receipt.receipt_id,
            ));
        }

        let stored_receipt = self
            .active_receipts
            .remove(&receipt.receipt_id)
            .ok_or(ExperienceError::UnknownReceipt(receipt.receipt_id))?;

        // 1. Revert all applied actions in strict FILO order.
        for record in stored_receipt.applied_actions.iter().rev() {
            revert_action_record(record, world);
        }

        // 2. Decrement plugin refcounts in reverse activation order.
        self.decrement_plugins(&stored_receipt.activated_plugins_order);

        // 3. Remove one instance of this experience ID from ActiveExperienceState.
        if let Some(mut active_state) = world.get_resource_mut::<ActiveExperienceState>()
            && let Some(pos) = active_state
                .active_experience_ids
                .iter()
                .rposition(|id| id == &stored_receipt.experience_id)
        {
            active_state.active_experience_ids.remove(pos);
            if active_state.active_experience_ids.is_empty() {
                active_state.default_pawn_data = None;
            }
        }

        self.active_actions_by_receipt.remove(&receipt.receipt_id);
        self.deactivated_receipts.insert(receipt.receipt_id);
        Ok(())
    }

    /// Validates `next_experience_id` before cleanly deactivating `current_receipt` and activating
    /// the replacement experience.
    pub fn switch_experience(
        &mut self,
        current_receipt: &ExperienceActivationReceipt,
        next_experience_id: &str,
        world: &mut World,
    ) -> Result<ExperienceActivationReceipt, ExperienceError> {
        // Pre-validate next experience so an invalid ID never tears down the current world!
        let _ = self.validate_experience(next_experience_id)?;
        self.deactivate_experience(current_receipt, world)?;
        self.activate_experience(next_experience_id, world)
    }

    /// Returns an immutable reference to an active receipt by ID, if still active.
    #[must_use]
    pub fn active_receipt(&self, receipt_id: u64) -> Option<&ExperienceActivationReceipt> {
        self.active_receipts.get(&receipt_id)
    }

    fn decrement_plugins(&mut self, activated_plugins_order: &[String]) {
        for plugin_id in activated_plugins_order.iter().rev() {
            if let Some(count) = self.registry.plugin_refcounts.get_mut(plugin_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.registry
                        .plugin_states
                        .insert(plugin_id.clone(), GameFeaturePluginState::Registered);
                }
            }
        }
    }
}

fn find_matching_entities(
    world: &mut World,
    target_class: &str,
    entity_filter: Option<Entity>,
) -> Vec<Entity> {
    if let Some(specific) = entity_filter {
        let matches = world
            .get::<ForeplayNodeMeta>(specific)
            .is_some_and(|meta| target_class == "*" || meta.godot_class == target_class);
        return if matches { vec![specific] } else { Vec::new() };
    }

    let mut q = world.query::<(Entity, &ForeplayNodeMeta)>();
    let mut matched: Vec<Entity> = q
        .iter(world)
        .filter(|(_, meta)| target_class == "*" || meta.godot_class == target_class)
        .map(|(e, _)| e)
        .collect();
    matched.sort_by_key(|e| e.to_bits());
    matched
}

fn apply_action_to_world(
    action: &GameFeatureAction,
    handle: u64,
    entity_filter: Option<Entity>,
    world: &mut World,
) -> Result<AppliedActionRecord, String> {
    match action {
        GameFeatureAction::InjectComponents {
            target_class,
            components,
        } => {
            let entities = find_matching_entities(world, target_class, entity_filter);
            let mut entity_bits = Vec::with_capacity(entities.len());
            for entity in entities {
                let mut e_mut = world.entity_mut(entity);
                if let Some(mut dyn_comps) = e_mut.get_mut::<DynamicInjectedComponents>() {
                    dyn_comps.grants.insert(handle, components.clone());
                } else {
                    let mut dyn_comps = DynamicInjectedComponents::default();
                    dyn_comps.grants.insert(handle, components.clone());
                    e_mut.insert(dyn_comps);
                }
                entity_bits.push(entity.to_bits());
            }
            Ok(AppliedActionRecord::InjectedComponents {
                handle,
                entity_bits,
            })
        }
        GameFeatureAction::GrantAbilitySet {
            target_class,
            ability_set,
        } => {
            let entities = find_matching_entities(world, target_class, entity_filter);
            let mut entity_bits = Vec::with_capacity(entities.len());
            for entity in entities {
                let mut e_mut = world.entity_mut(entity);
                if let Some(mut reg) = e_mut.get_mut::<GrantedAbilitySetRegistry>() {
                    reg.sets.insert(handle, ability_set.clone());
                } else {
                    let mut reg = GrantedAbilitySetRegistry::default();
                    reg.sets.insert(handle, ability_set.clone());
                    e_mut.insert(reg);
                }
                entity_bits.push(entity.to_bits());
            }
            Ok(AppliedActionRecord::GrantedAbilitySet {
                handle,
                entity_bits,
            })
        }
        GameFeatureAction::BindInputTagConfig {
            target_class,
            input_config,
        } => {
            let entities = find_matching_entities(world, target_class, entity_filter);
            let mut entity_bits = Vec::with_capacity(entities.len());
            for entity in entities {
                let mut e_mut = world.entity_mut(entity);
                if let Some(mut router) = e_mut.get_mut::<InputTagRouter>() {
                    router.add_overlay(handle, input_config.clone());
                } else {
                    let mut router = InputTagRouter::default();
                    router.add_overlay(handle, input_config.clone());
                    e_mut.insert(router);
                }
                entity_bits.push(entity.to_bits());
            }
            Ok(AppliedActionRecord::BoundInputTagConfig {
                handle,
                entity_bits,
            })
        }
        GameFeatureAction::RegisterWidgetLayout {
            layer_tag,
            slot_tag,
            widget_id,
            z_order,
        } => {
            // UI layout registration is world-global; skip re-registering when hydrating a single pawn.
            if entity_filter.is_none()
                && let Some(mut ui_reg) = world.get_resource_mut::<ExperienceUiRegistry>()
            {
                ui_reg.entries.insert(
                    handle,
                    RegisteredWidgetEntry {
                        handle,
                        layer_tag: layer_tag.clone(),
                        slot_tag: slot_tag.clone(),
                        widget_id: widget_id.clone(),
                        z_order: *z_order,
                    },
                );
            }
            Ok(AppliedActionRecord::RegisteredWidgetLayout { handle })
        }
        GameFeatureAction::RegisterCameraMode {
            target_class,
            mode,
            push_immediately,
        } => {
            if entity_filter.is_none()
                && let Some(mut cam_cat) = world.get_resource_mut::<GlobalCameraModeCatalog>()
            {
                cam_cat.modes.insert(handle, mode.clone());
            }
            let mut pushed_entity_bits = Vec::new();
            if *push_immediately && let Some(class_name) = target_class {
                let entities = find_matching_entities(world, class_name, entity_filter);
                for entity in entities {
                    let mut e_mut = world.entity_mut(entity);
                    if let Some(mut stack) = e_mut.get_mut::<CameraModeStack>() {
                        stack.push_mode(mode.clone());
                    } else {
                        let mut stack = CameraModeStack::new();
                        stack.push_mode(mode.clone());
                        e_mut.insert(stack);
                    }
                    pushed_entity_bits.push(entity.to_bits());
                }
            }
            Ok(AppliedActionRecord::RegisteredCameraMode {
                handle,
                mode_id: mode.id.clone(),
                pushed_entity_bits,
            })
        }
    }
}

fn revert_action_record(record: &AppliedActionRecord, world: &mut World) {
    match record {
        AppliedActionRecord::InjectedComponents {
            handle,
            entity_bits,
        } => {
            for &bits in entity_bits {
                let entity = Entity::from_bits(bits);
                if let Ok(mut e_mut) = world.get_entity_mut(entity)
                    && let Some(mut dyn_comps) = e_mut.get_mut::<DynamicInjectedComponents>()
                {
                    dyn_comps.grants.remove(handle);
                }
            }
        }
        AppliedActionRecord::GrantedAbilitySet {
            handle,
            entity_bits,
        } => {
            for &bits in entity_bits {
                let entity = Entity::from_bits(bits);
                if let Ok(mut e_mut) = world.get_entity_mut(entity)
                    && let Some(mut reg) = e_mut.get_mut::<GrantedAbilitySetRegistry>()
                {
                    reg.sets.remove(handle);
                }
            }
        }
        AppliedActionRecord::BoundInputTagConfig {
            handle,
            entity_bits,
        } => {
            for &bits in entity_bits {
                let entity = Entity::from_bits(bits);
                if let Ok(mut e_mut) = world.get_entity_mut(entity)
                    && let Some(mut router) = e_mut.get_mut::<InputTagRouter>()
                {
                    router.remove_overlay(*handle);
                }
            }
        }
        AppliedActionRecord::RegisteredWidgetLayout { handle } => {
            if let Some(mut ui_reg) = world.get_resource_mut::<ExperienceUiRegistry>() {
                ui_reg.entries.remove(handle);
            }
        }
        AppliedActionRecord::RegisteredCameraMode {
            handle,
            mode_id,
            pushed_entity_bits,
        } => {
            if let Some(mut cam_cat) = world.get_resource_mut::<GlobalCameraModeCatalog>() {
                cam_cat.modes.remove(handle);
            }
            for &bits in pushed_entity_bits {
                let entity = Entity::from_bits(bits);
                if let Ok(mut e_mut) = world.get_entity_mut(entity)
                    && let Some(mut stack) = e_mut.get_mut::<CameraModeStack>()
                {
                    stack.pop_mode(mode_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_shooter_core_and_explorer_manager() -> ExperienceManager {
        let mut reg = GameFeatureRegistry::new();

        let mut shooter_core = GameFeaturePlugin::new("ShooterCore", "1.0.0");
        shooter_core
            .actions
            .push(GameFeatureAction::InjectComponents {
                target_class: "LyraCharacter".into(),
                components: vec![InjectedComponentSpec {
                    component_type: "ShooterWeaponState".into(),
                    properties: BTreeMap::from([("max_slots".into(), IrValue::I64(3))]),
                }],
            });
        shooter_core
            .actions
            .push(GameFeatureAction::GrantAbilitySet {
                target_class: "LyraCharacter".into(),
                ability_set: AbilitySetSpec {
                    id: "AS_ShooterCore".into(),
                    abilities: vec![
                        AbilityGrantSpec {
                            ability_id: "GA_WeaponFire".into(),
                            level: 1,
                            input_tag: Some(GameplayTag::new("InputTag.Weapon.Fire")),
                            activation_policy: AbilityActivationPolicy::WhileInputActive,
                        },
                        AbilityGrantSpec {
                            ability_id: "GA_ADS".into(),
                            level: 1,
                            input_tag: Some(GameplayTag::new("InputTag.Weapon.ADS")),
                            activation_policy: AbilityActivationPolicy::WhileInputActive,
                        },
                    ],
                    effects: vec![],
                    attribute_sets: vec![AttributeSetGrantSpec {
                        attribute_set_id: "LyraCombatSet".into(),
                        initial_values: BTreeMap::from([("BaseDamage".into(), 25.0)]),
                    }],
                },
            });
        shooter_core
            .actions
            .push(GameFeatureAction::BindInputTagConfig {
                target_class: "LyraCharacter".into(),
                input_config: InputTagConfig::new("InputData_ShooterCore")
                    .with_ability("IA_Weapon_Fire", "InputTag.Weapon.Fire")
                    .with_ability("IA_ADS", "InputTag.Weapon.ADS"),
            });
        shooter_core
            .actions
            .push(GameFeatureAction::RegisterWidgetLayout {
                layer_tag: GameplayTag::new("UI.Layer.Game"),
                slot_tag: Some(GameplayTag::new("HUD.Slot.Reticle")),
                widget_id: "W_ShooterReticle".into(),
                z_order: 10,
            });
        shooter_core
            .actions
            .push(GameFeatureAction::RegisterCameraMode {
                target_class: Some("LyraCharacter".into()),
                mode: CameraModeSpec::third_person_default(),
                push_immediately: true,
            });

        let mut shooter_explorer = GameFeaturePlugin::new("ShooterExplorer", "1.0.0");
        shooter_explorer.dependencies = vec!["ShooterCore".into()];
        shooter_explorer
            .actions
            .push(GameFeatureAction::RegisterWidgetLayout {
                layer_tag: GameplayTag::new("UI.Layer.GameMenu"),
                slot_tag: Some(GameplayTag::new("HUD.Slot.ExtraEquipment")),
                widget_id: "W_ExplorerMap".into(),
                z_order: 20,
            });

        reg.register_plugin(shooter_core);
        reg.register_plugin(shooter_explorer);

        let mut exp = ExperienceDefinition::new("B_ShooterExplorer", "Shooter Explorer");
        exp.game_features_to_enable = vec!["ShooterExplorer".into()];
        exp.default_pawn_data = Some(PawnData {
            id: "HeroData_Explorer".into(),
            pawn_class: "LyraCharacter".into(),
            input_config: Some(
                InputTagConfig::new("InputData_HeroBase")
                    .with_native("IA_Move", "InputTag.Move")
                    .with_ability("IA_Dash", "InputTag.Ability.Dash"),
            ),
            default_camera_mode: Some(CameraModeSpec::third_person_default()),
            ..PawnData::default()
        });
        reg.register_experience(exp);

        ExperienceManager::new(reg)
    }

    #[test]
    fn experience_activation_hydrates_world_and_deactivates_in_filo_order() {
        let mut world = World::new();
        let hero = world
            .spawn(ForeplayNodeMeta {
                ir_id: 1,
                name: "Hero_01".into(),
                godot_class: "LyraCharacter".into(),
            })
            .id();

        let mut manager = build_shooter_core_and_explorer_manager();

        // Activate ShooterExplorer -> topologically activates ShooterCore first, then ShooterExplorer.
        let receipt = manager
            .activate_experience("B_ShooterExplorer", &mut world)
            .expect("experience activation should succeed");

        assert_eq!(
            receipt.activated_plugins_order,
            vec!["ShooterCore".to_string(), "ShooterExplorer".to_string()]
        );
        assert_eq!(manager.registry.plugin_refcount("ShooterCore"), 1);
        assert_eq!(manager.registry.plugin_refcount("ShooterExplorer"), 1);
        assert_eq!(
            manager.registry.plugin_state("ShooterCore"),
            GameFeaturePluginState::Active
        );

        // Verify InjectComponents, GrantAbilitySet, BindInputTagConfig, RegisterWidgetLayout, RegisterCameraMode.
        let dyn_comps = world
            .get::<DynamicInjectedComponents>(hero)
            .expect("injected components");
        assert!(dyn_comps.has_component("ShooterWeaponState"));

        let granted = world
            .get::<GrantedAbilitySetRegistry>(hero)
            .expect("granted ability sets");
        assert!(granted.has_ability("GA_WeaponFire"));
        assert!(granted.has_attribute_set("LyraCombatSet"));

        let mut router = world.get_mut::<InputTagRouter>(hero).expect("input router");
        assert_eq!(
            router
                .dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Pressed)
                .len(),
            1
        );

        let ui_reg = world.resource::<ExperienceUiRegistry>();
        assert!(ui_reg.contains_widget("W_ShooterReticle"));
        assert!(ui_reg.contains_widget("W_ExplorerMap"));

        let cam_stack = world.get::<CameraModeStack>(hero).expect("camera stack");
        assert_eq!(cam_stack.len(), 1);
        assert_eq!(cam_stack.top_blend_info().unwrap().2, "CM_ThirdPerson");

        // Late-spawned pawn receives active experience actions too!
        let hero2 = world
            .spawn(ForeplayNodeMeta {
                ir_id: 2,
                name: "Hero_02".into(),
                godot_class: "LyraCharacter".into(),
            })
            .id();
        let hydrated = manager
            .apply_active_experiences_to_entity(hero2, &mut world)
            .expect("late hydration");
        assert!(hydrated >= 4);
        assert!(
            world
                .get::<GrantedAbilitySetRegistry>(hero2)
                .unwrap()
                .has_ability("GA_ADS")
        );

        // Strict FILO deactivation cleanly rolls back every mutation on BOTH heroes and world resources.
        manager
            .deactivate_experience(&receipt, &mut world)
            .expect("FILO deactivation should succeed");

        assert_eq!(manager.registry.plugin_refcount("ShooterCore"), 0);
        assert_eq!(manager.registry.plugin_refcount("ShooterExplorer"), 0);
        assert_eq!(
            manager.registry.plugin_state("ShooterCore"),
            GameFeaturePluginState::Registered
        );
        assert!(
            !world
                .get::<DynamicInjectedComponents>(hero)
                .unwrap()
                .has_component("ShooterWeaponState")
        );
        assert!(
            !world
                .get::<GrantedAbilitySetRegistry>(hero2)
                .unwrap()
                .has_ability("GA_ADS")
        );
        assert!(
            world
                .get_mut::<InputTagRouter>(hero)
                .unwrap()
                .dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Pressed)
                .is_empty()
        );
        assert!(
            !world
                .resource::<ExperienceUiRegistry>()
                .contains_widget("W_ShooterReticle")
        );
        assert!(world.resource::<GlobalCameraModeCatalog>().is_empty());
        assert!(world.get::<CameraModeStack>(hero).unwrap().is_empty());

        // Double deactivation is deterministically rejected.
        assert_eq!(
            manager.deactivate_experience(&receipt, &mut world),
            Err(ExperienceError::ReceiptAlreadyDeactivated(
                receipt.receipt_id
            ))
        );
    }

    #[test]
    fn shared_plugin_refcounting_and_validation_prevent_leaks_and_partial_corruption() {
        let mut reg = GameFeatureRegistry::new();
        let mut plugin_a = GameFeaturePlugin::new("PluginA", "1.0.0");
        plugin_a
            .actions
            .push(GameFeatureAction::RegisterWidgetLayout {
                layer_tag: GameplayTag::new("UI.Layer.Game"),
                slot_tag: None,
                widget_id: "W_SharedHUD".into(),
                z_order: 1,
            });
        let mut plugin_b = GameFeaturePlugin::new("PluginB", "1.0.0");
        plugin_b.dependencies = vec!["PluginA".into()];

        reg.register_plugin(plugin_a);
        reg.register_plugin(plugin_b);

        let mut exp1 = ExperienceDefinition::new("Exp1", "Experience 1");
        exp1.game_features_to_enable = vec!["PluginA".into()];
        let mut exp2 = ExperienceDefinition::new("Exp2", "Experience 2");
        exp2.game_features_to_enable = vec!["PluginB".into()];
        let mut bad_exp = ExperienceDefinition::new("BadExp", "Broken Experience");
        bad_exp.game_features_to_enable = vec!["PluginA".into()];
        bad_exp
            .actions
            .push(GameFeatureAction::RegisterWidgetLayout {
                layer_tag: GameplayTag::new(""),
                slot_tag: None,
                widget_id: "".into(),
                z_order: 0,
            });

        reg.register_experience(exp1);
        reg.register_experience(exp2);
        reg.register_experience(bad_exp);

        let mut manager = ExperienceManager::new(reg);
        let mut world = World::new();

        let r1 = manager.activate_experience("Exp1", &mut world).unwrap();
        let r2 = manager.activate_experience("Exp2", &mut world).unwrap();
        assert_eq!(manager.registry.plugin_refcount("PluginA"), 2);
        assert_eq!(manager.registry.plugin_refcount("PluginB"), 1);

        // Invalid experience fails pre-validation without altering active refcounts or world state.
        assert!(matches!(
            manager.activate_experience("BadExp", &mut world),
            Err(ExperienceError::InvalidConfiguration { .. })
        ));
        assert_eq!(manager.registry.plugin_refcount("PluginA"), 2);

        // Invalid switch target does NOT deactivate r1.
        assert!(matches!(
            manager.switch_experience(&r1, "NonExistent", &mut world),
            Err(ExperienceError::ExperienceNotFound(_))
        ));
        assert!(manager.active_receipt(r1.receipt_id).is_some());

        // Deactivating Exp1 leaves PluginA active because Exp2 still holds a refcount!
        manager.deactivate_experience(&r1, &mut world).unwrap();
        assert_eq!(manager.registry.plugin_refcount("PluginA"), 1);
        assert_eq!(
            manager.registry.plugin_state("PluginA"),
            GameFeaturePluginState::Active
        );
        assert!(
            world
                .resource::<ExperienceUiRegistry>()
                .contains_widget("W_SharedHUD")
        );

        // Deactivating Exp2 drops PluginA refcount to 0 and tears down W_SharedHUD cleanly.
        manager.deactivate_experience(&r2, &mut world).unwrap();
        assert_eq!(manager.registry.plugin_refcount("PluginA"), 0);
        assert_eq!(
            manager.registry.plugin_state("PluginA"),
            GameFeaturePluginState::Registered
        );
        assert!(
            !world
                .resource::<ExperienceUiRegistry>()
                .contains_widget("W_SharedHUD")
        );
    }

    #[test]
    fn cyclic_plugin_dependency_is_rejected_cleanly() {
        let mut reg = GameFeatureRegistry::new();
        let mut a = GameFeaturePlugin::new("A", "1.0.0");
        a.dependencies = vec!["B".into()];
        let mut b = GameFeaturePlugin::new("B", "1.0.0");
        b.dependencies = vec!["A".into()];
        reg.register_plugin(a);
        reg.register_plugin(b);

        assert!(matches!(
            reg.resolve_plugin_order(&["A".into()]),
            Err(ExperienceError::CyclicPluginDependency(_))
        ));
    }

    #[test]
    fn pawn_data_and_input_tag_config_route_native_and_ability_inputs() {
        let base = InputTagConfig::new("BaseInput")
            .with_native("IA_Move", "InputTag.Move")
            .with_native("IA_Look_Mouse", "InputTag.Look.Mouse")
            .with_ability("IA_Dash", "InputTag.Ability.Dash");

        assert_eq!(
            base.find_native_input_action_for_tag(&GameplayTag::new("InputTag.Move")),
            Some("IA_Move")
        );
        assert_eq!(
            base.find_ability_input_action_for_tag(&GameplayTag::new("InputTag.Ability.Dash")),
            Some("IA_Dash")
        );

        let overlay = InputTagConfig::new("ShooterOverlay")
            .with_ability("IA_Weapon_Fire", "InputTag.Weapon.Fire");

        let mut router = InputTagRouter::new(Some(base));
        router.add_overlay(101, overlay);

        let native_events = router.dispatch_input_action("IA_Move", InputTriggerPhase::Held);
        assert_eq!(native_events.len(), 1);
        assert_eq!(native_events[0].kind, InputActionKind::Native);
        assert_eq!(
            native_events[0].target_tag,
            GameplayTag::new("InputTag.Move")
        );

        let abilities = vec![
            AbilityGrantSpec {
                ability_id: "GA_Dash".into(),
                level: 1,
                input_tag: Some(GameplayTag::new("InputTag.Ability.Dash")),
                activation_policy: AbilityActivationPolicy::OnInputTriggered,
            },
            AbilityGrantSpec {
                ability_id: "GA_AutoFire".into(),
                level: 1,
                input_tag: Some(GameplayTag::new("InputTag.Weapon.Fire")),
                activation_policy: AbilityActivationPolicy::WhileInputActive,
            },
        ];

        router.dispatch_input_action("IA_Dash", InputTriggerPhase::Pressed);
        router.dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Pressed);

        // Frame 1: both Dash (OnInputTriggered) and AutoFire (WhileInputActive) activate.
        let (act1, rel1) = router.drain_ability_activations(&abilities);
        assert_eq!(act1, vec!["GA_Dash".to_string(), "GA_AutoFire".to_string()]);
        assert!(rel1.is_empty());

        // Frame 2: without another Pressed event, Held only continues WhileInputActive (GA_AutoFire).
        let (act2, rel2) = router.drain_ability_activations(&abilities);
        assert_eq!(act2, vec!["GA_AutoFire".to_string()]);
        assert!(rel2.is_empty());

        // Frame 3: Released removes held state and emits release notification.
        router.dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Released);
        let (act3, rel3) = router.drain_ability_activations(&abilities);
        assert!(act3.is_empty());
        assert_eq!(rel3, vec!["GA_AutoFire".to_string()]);

        // Unbinding overlay cleanly removes IA_Weapon_Fire routing.
        assert!(router.remove_overlay(101).is_some());
        assert!(
            router
                .dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Pressed)
                .is_empty()
        );
    }

    #[test]
    fn camera_mode_stack_blends_interpolates_culls_and_exports_knobs() {
        let mut stack = CameraModeStack::new();

        let third_person = CameraModeSpec {
            blend_time: 0.4,
            blend_function: CameraBlendFunction::Linear,
            ..CameraModeSpec::third_person_default()
        };
        let ads = CameraModeSpec {
            blend_time: 0.2,
            blend_function: CameraBlendFunction::Linear,
            ..CameraModeSpec::first_person_ads_default()
        };
        let top_down = CameraModeSpec {
            blend_time: 0.5,
            blend_function: CameraBlendFunction::EaseInOut,
            ..CameraModeSpec::top_down_arena_default()
        };
        let death = CameraModeSpec {
            blend_time: 0.5,
            blend_function: CameraBlendFunction::EaseOut,
            ..CameraModeSpec::death_orbit_default()
        };

        // Push base ThirdPerson mode -> bottom layer automatically locked at weight 1.0.
        stack.push_mode(third_person.clone());
        let v0 = stack.evaluate(0.0);
        assert!((v0.fov_deg - 80.0).abs() < 1e-4);
        assert!((v0.arm_length - 3.25).abs() < 1e-4);
        assert_eq!(stack.top_blend_info().unwrap().0, 1.0);

        // Push ADS mode (blend_time = 0.2s) and step half-way (0.1s -> weight 0.5).
        stack.push_mode(ads.clone());
        assert_eq!(stack.len(), 2);
        let v_mid = stack.evaluate(0.1);
        assert!((v_mid.fov_deg - 67.5).abs() < 1e-3);
        assert!((v_mid.arm_length - 1.625).abs() < 1e-3);
        assert!((v_mid.pivot_offset.x - 0.225).abs() < 1e-3);
        assert_eq!(stack.top_blend_info().unwrap().2, "CM_FirstPersonADS");
        assert!((stack.top_blend_info().unwrap().0 - 0.5).abs() < 1e-4);

        // Interrupt ADS halfway by pushing ThirdPerson back on top:
        // Existing contribution of ThirdPerson was (1.0 - 0.5) * 1.0 = 0.5, so NO visual snap!
        stack.push_mode(third_person.clone());
        let v_rev = stack.evaluate(0.0);
        assert!((v_rev.fov_deg - 67.5).abs() < 1e-3);

        // Advance until ThirdPerson reaches opaque weight 1.0 -> occluded ADS layer below is culled!
        let v_done = stack.evaluate(0.25);
        assert!((v_done.fov_deg - 80.0).abs() < 1e-4);
        assert_eq!(stack.len(), 1);
        assert_eq!(stack.total_culled_layers(), 1);

        // Push TopDownArena and DeathOrbit and verify FeelSpecKnob exports across modes.
        stack.push_mode(top_down);
        let v_td = stack.evaluate(0.25);
        assert!(v_td.arm_length > 3.25 && v_td.arm_length < 22.0);
        stack.push_mode(death);

        let knobs = stack.to_feel_spec_knobs();
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "experience.camera.death_orbit.fov_deg")
        );
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "experience.camera.top_down_arena.arm_length")
        );
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "experience.camera.third_person_offset.blend_time")
        );

        // Stepping full duration culls all occluded lower layers.
        let v_death = stack.evaluate(1.0);
        assert!((v_death.fov_deg - 90.0).abs() < 1e-4);
        assert_eq!(stack.len(), 1);
        assert!(stack.total_culled_layers() >= 3);

        // Verify pop_mode cleanly unstacks an active mode over a base mode.
        let base_td = CameraModeSpec::top_down_arena_default();
        stack.push_mode(base_td);
        assert_eq!(stack.len(), 2);
        assert!(stack.pop_mode("CM_TopDownArena"));
        assert_eq!(stack.len(), 1);
        assert_eq!(stack.top_blend_info().unwrap().0, 1.0);
    }

    #[test]
    fn mid_activation_failure_rolls_back_all_prior_actions_and_refcounts() {
        let mut world = World::new();
        let hero = world
            .spawn(ForeplayNodeMeta {
                ir_id: 10,
                name: "RollbackHero".into(),
                godot_class: "LyraCharacter".into(),
            })
            .id();

        let mut manager = build_shooter_core_and_explorer_manager();

        // Simulate a failure on action #3 (RegisterWidgetLayout) after InjectComponents,
        // GrantAbilitySet, and BindInputTagConfig have already mutated `world`.
        let err = manager
            .activate_experience_with_guard("B_ShooterExplorer", &mut world, |idx, _| {
                if idx == 3 {
                    Err("simulated widget conflict".into())
                } else {
                    Ok(())
                }
            })
            .expect_err("mid-activation failure must trigger rollback");

        assert!(matches!(
            err,
            ExperienceError::ActionExecutionFailed {
                action_index: 3,
                ..
            }
        ));
        assert_eq!(manager.registry.plugin_refcount("ShooterCore"), 0);
        assert_eq!(manager.registry.plugin_refcount("ShooterExplorer"), 0);
        assert_eq!(
            manager.registry.plugin_state("ShooterCore"),
            GameFeaturePluginState::Registered
        );
        assert!(
            !world
                .get::<DynamicInjectedComponents>(hero)
                .unwrap()
                .has_component("ShooterWeaponState")
        );
        assert!(
            !world
                .get::<GrantedAbilitySetRegistry>(hero)
                .unwrap()
                .has_ability("GA_WeaponFire")
        );
        assert!(
            world
                .get_mut::<InputTagRouter>(hero)
                .unwrap()
                .dispatch_input_action("IA_Weapon_Fire", InputTriggerPhase::Pressed)
                .is_empty()
        );
        assert!(
            world
                .resource::<ActiveExperienceState>()
                .active_experience_ids
                .is_empty()
        );
    }

    #[test]
    fn camera_blend_functions_roundtrip_inversion_and_experience_knobs() {
        let funcs = [
            CameraBlendFunction::Linear,
            CameraBlendFunction::EaseIn,
            CameraBlendFunction::EaseOut,
            CameraBlendFunction::EaseInOut,
        ];
        for func in funcs {
            for step in 0..=10 {
                let w = step as f32 * 0.1;
                let alpha = func.invert_weight(w, 3.5);
                let reconstructed = func.evaluate(alpha, 3.5);
                assert!(
                    (reconstructed - w).abs() < 1e-4,
                    "roundtrip mismatch for {func:?} at weight {w}: got {reconstructed}"
                );
            }
        }

        let manager = build_shooter_core_and_explorer_manager();
        let exp = manager.registry.experience("B_ShooterExplorer").unwrap();
        let knobs = exp.to_feel_spec_knobs();
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "experience.camera.third_person_offset.fov_deg")
        );
    }
}
