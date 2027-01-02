//! UE 5.9 `GameplayTargetingSystem` (`#079`), `InteractionInterface` (`#080`), and `AutoRTFM` (`#084`).
//!
//! Clean-room `MPL-2.0` Rust implementation providing:
//! - [`TargetingPresetPipeline`]: Composable `Selection -> Filtering -> Sorting` target acquisition
//!   over [`TargetingShape`], [`TargetingFilter`], and [`TargetingSortRule`].
//! - [`InteractionArbitrator`]: Contextual focus scoring across doors, loot chests, downed ally
//!   revives, zip-lines, and vehicle seats with `InstantTap`, `HoldDuration`, and `RepeatedMash`
//!   lock-on, `[0.0, 1.0]` progress emission, tether break detection, and tag interruption.
//! - [`RtfmTransactionLog`] & [`transact_ability_mutation`]: Software Transactional Memory undo-log
//!   sandbox over [`AbilitySystemComponent`] supporting speculative execution, nested transactions,
//!   deferred FIFO `on_commit` / LIFO `on_abort` callbacks, and bit-exact rollback on abort.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};

use crate::{
    AbilityError, AbilitySystemComponent, ActiveEffect, AttributeModifier, AttributeValue,
    EffectContext, GameplayEffect, GameplayTag, GameplayTagContainer, ModifierOp, RunningAbility,
};

// ============================================================================
// Internal 3D Vector Math Helpers (Zero External Math Crate Dependency)
// ============================================================================

#[inline]
fn vec_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec_scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn vec_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec_len_sq(v: [f32; 3]) -> f32 {
    vec_dot(v, v)
}

#[inline]
fn vec_len(v: [f32; 3]) -> f32 {
    vec_len_sq(v).sqrt()
}

#[inline]
fn normalize_or_forward(v: [f32; 3]) -> [f32; 3] {
    let len_sq = vec_len_sq(v);
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn distance_and_aim_dot(
    origin_pos: [f32; 3],
    origin_aim_unit: [f32; 3],
    target_pos: [f32; 3],
) -> (f32, f32) {
    let delta = vec_sub(target_pos, origin_pos);
    let dist = vec_len(delta);
    if dist <= 1e-6 {
        (0.0, 1.0)
    } else {
        let dir = vec_scale(delta, 1.0 / dist);
        (dist, vec_dot(dir, origin_aim_unit).clamp(-1.0, 1.0))
    }
}

// ============================================================================
// 1. GameplayTargetingSystem Composable Selection -> Filter -> Sort (#079)
// ============================================================================

/// Spatial selection shape (`Mirrors UTargetingSelectionTask_AOE` / `Trace`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TargetingShape {
    /// Spherical area-of-effect centered at `origin.position`.
    SphereAoe { radius: f32 },
    /// Forward cone sector centered at `origin.position` along `origin.aim_direction`.
    ConeSector { range: f32, half_angle_rad: f32 },
    /// Swept capsule beam extending `length` meters from `origin.position` along `origin.aim_direction`.
    CapsuleBeam { length: f32, radius: f32 },
    /// Annular ring around `origin.position` selecting targets between `inner_radius` and `outer_radius`.
    RingAnnulus {
        inner_radius: f32,
        outer_radius: f32,
    },
}

impl TargetingShape {
    /// Returns `true` when `candidate` overlaps this spatial selection shape.
    #[must_use]
    pub fn contains_candidate(
        &self,
        origin_pos: [f32; 3],
        origin_aim_unit: [f32; 3],
        candidate_pos: [f32; 3],
        candidate_radius: f32,
    ) -> bool {
        let r = candidate_radius.max(0.0);
        match *self {
            Self::SphereAoe { radius } => {
                let dist = vec_len(vec_sub(candidate_pos, origin_pos));
                dist <= radius.max(0.0) + r
            }
            Self::ConeSector {
                range,
                half_angle_rad,
            } => {
                let delta = vec_sub(candidate_pos, origin_pos);
                let dist = vec_len(delta);
                if dist > range.max(0.0) + r {
                    return false;
                }
                if dist <= r + 1e-5 {
                    return true;
                }
                let dir = vec_scale(delta, 1.0 / dist);
                let cos_theta = vec_dot(dir, origin_aim_unit).clamp(-1.0, 1.0);
                let angle = cos_theta.acos();
                let angular_slack = if r > 0.0 {
                    (r / dist).min(1.0).asin()
                } else {
                    0.0
                };
                angle <= half_angle_rad.max(0.0) + angular_slack
            }
            Self::CapsuleBeam { length, radius } => {
                let clamped_len = length.max(0.0);
                let delta = vec_sub(candidate_pos, origin_pos);
                let proj = vec_dot(delta, origin_aim_unit).clamp(0.0, clamped_len);
                let closest = vec_add(origin_pos, vec_scale(origin_aim_unit, proj));
                let dist_to_axis = vec_len(vec_sub(candidate_pos, closest));
                dist_to_axis <= radius.max(0.0) + r
            }
            Self::RingAnnulus {
                inner_radius,
                outer_radius,
            } => {
                let inner = inner_radius.max(0.0);
                let outer = outer_radius.max(inner);
                let dist = vec_len(vec_sub(candidate_pos, origin_pos));
                dist + r >= inner && dist - r <= outer
            }
        }
    }
}

/// Faction/team matching policy for [`TargetingFilter::TeamAffiliationFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TeamAffiliationRule {
    /// Requires both origin and target to have differing `Some(team_id)` values.
    HostileOnly,
    /// Requires both origin and target to share the exact same `Some(team_id)`.
    AlliedOnly,
    /// Keeps targets with a different team ID as well as neutral (`None`) targets.
    HostileOrNeutral,
    /// Allows all teams including self-team and neutral.
    Any,
}

impl TeamAffiliationRule {
    #[must_use]
    pub fn matches(&self, origin_team: Option<u32>, target_team: Option<u32>) -> bool {
        match self {
            Self::HostileOnly => matches!((origin_team, target_team), (Some(a), Some(b)) if a != b),
            Self::AlliedOnly => matches!((origin_team, target_team), (Some(a), Some(b)) if a == b),
            Self::HostileOrNeutral => match (origin_team, target_team) {
                (Some(a), Some(b)) => a != b,
                _ => true,
            },
            Self::Any => true,
        }
    }
}

/// Modular target filter (`Mirrors UTargetingFilterTask_BasicFilterTemplate` subclasses).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TargetingFilter {
    /// Filters candidates by team relationship relative to `origin.team_id`.
    TeamAffiliationFilter(TeamAffiliationRule),
    /// Candidate must satisfy all tags in the container (hierarchical prefix matching).
    RequiredTags(GameplayTagContainer),
    /// Rejects candidates carrying any tag matching the container.
    BlockedTags(GameplayTagContainer),
    /// Keeps candidates whose `health / max_health` ratio lies within `[min_ratio, max_ratio]`.
    HealthRatioBounds { min_ratio: f32, max_ratio: f32 },
    /// Invokes caller-supplied line-of-sight predicate (falls back to `!candidate.occluded`).
    LineOfSightCallback,
    /// Rejects candidates flagged with `occluded == true`.
    NotOccludedMask,
    /// Truncates surviving targets to at most `N` after sorting.
    MaxTargetCap(usize),
}

/// Ranking rule (`Mirrors UTargetingSortTask_Base` / `UTargetingFilterTask_SortByDistance`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetingSortRule {
    NearestDistance,
    FarthestDistance,
    CenterScreenAimAlignment,
    LowestHealthFirst,
    HighestThreatFirst,
}

/// Weighted sorting stage entry allowing multi-criteria score blending.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeightedTargetingSort {
    pub rule: TargetingSortRule,
    pub weight: f32,
}

impl From<TargetingSortRule> for WeightedTargetingSort {
    fn from(rule: TargetingSortRule) -> Self {
        Self { rule, weight: 1.0 }
    }
}

/// Source context for a targeting query (`Mirrors FTargetingSourceContext`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetingOrigin {
    pub source_id: Option<u64>,
    pub position: [f32; 3],
    pub aim_direction: [f32; 3],
    pub team_id: Option<u32>,
    #[serde(default)]
    pub origin_tags: GameplayTagContainer,
}

/// Candidate target descriptor evaluated by [`TargetingPresetPipeline`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetingCandidate {
    pub entity_id: u64,
    pub position: [f32; 3],
    pub bounding_radius: f32,
    pub team_id: Option<u32>,
    #[serde(default)]
    pub tags: GameplayTagContainer,
    pub health: f64,
    pub max_health: f64,
    pub threat: f32,
    pub occluded: bool,
}

impl TargetingCandidate {
    /// Returns normalized health ratio in `[0.0, 1.0]` (`0.0` when `max_health <= 0.0`).
    #[must_use]
    pub fn health_ratio(&self) -> f32 {
        if self.max_health > 0.0 {
            (self.health / self.max_health).clamp(0.0, 1.0) as f32
        } else {
            0.0
        }
    }
}

/// Ranked target returned by [`TargetingPresetPipeline`] (`Mirrors FTargetingDefaultResultData`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetingResultEntry {
    pub entity_id: u64,
    pub distance: f32,
    pub aim_dot: f32,
    pub score: f32,
    pub health_ratio: f32,
    pub threat: f32,
}

/// Output produced by executing a [`TargetingPresetPipeline`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetingPipelineResult {
    pub targets: Vec<TargetingResultEntry>,
    pub selected_before_filter: usize,
    pub filtered_out: usize,
    pub truncated_by_cap: usize,
}

/// Composable Selection -> Filtering -> Sorting preset (`Mirrors UTargetingPreset` + `UTargetingSubsystem`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetingPresetPipeline {
    pub preset_id: String,
    pub ignore_source: bool,
    pub selection_shapes: Vec<TargetingShape>,
    pub filters: Vec<TargetingFilter>,
    pub sort_rules: Vec<WeightedTargetingSort>,
}

impl TargetingPresetPipeline {
    /// Creates an empty pipeline that ignores the source entity by default.
    pub fn new(preset_id: impl Into<String>) -> Self {
        Self {
            preset_id: preset_id.into(),
            ignore_source: true,
            selection_shapes: Vec::new(),
            filters: Vec::new(),
            sort_rules: Vec::new(),
        }
    }

    /// Appends a spatial selection shape (`Selection` stage).
    pub fn with_shape(mut self, shape: TargetingShape) -> Self {
        self.selection_shapes.push(shape);
        self
    }

    /// Appends a target filter (`Filtering` stage).
    pub fn with_filter(mut self, filter: TargetingFilter) -> Self {
        self.filters.push(filter);
        self
    }

    /// Appends a unit-weight sorting rule (`Sorting` stage).
    pub fn with_sort(mut self, rule: TargetingSortRule) -> Self {
        self.sort_rules.push(WeightedTargetingSort::from(rule));
        self
    }

    /// Appends a custom-weight sorting rule (`Sorting` stage).
    pub fn with_weighted_sort(mut self, rule: TargetingSortRule, weight: f32) -> Self {
        self.sort_rules.push(WeightedTargetingSort { rule, weight });
        self
    }

    /// Executes the pipeline synchronously using `candidate.occluded` for LOS checks.
    #[must_use]
    pub fn execute(
        &self,
        origin: &TargetingOrigin,
        candidates: &[TargetingCandidate],
    ) -> TargetingPipelineResult {
        self.execute_with_los(origin, candidates, |_, cand| !cand.occluded)
    }

    /// Executes `Selection -> Filtering -> Sorting -> MaxTargetCap` with a custom LOS predicate.
    #[must_use]
    pub fn execute_with_los<F>(
        &self,
        origin: &TargetingOrigin,
        candidates: &[TargetingCandidate],
        los_callback: F,
    ) -> TargetingPipelineResult
    where
        F: Fn(&TargetingOrigin, &TargetingCandidate) -> bool,
    {
        if self.selection_shapes.is_empty() {
            return TargetingPipelineResult::default();
        }

        let aim_unit = normalize_or_forward(origin.aim_direction);

        // Stage 1: Selection (union of all selection shapes, deduplicated by entity_id).
        let mut seen_ids = BTreeSet::new();
        let mut selected: Vec<(&TargetingCandidate, f32, f32)> = Vec::new();
        for cand in candidates {
            if self.ignore_source && origin.source_id == Some(cand.entity_id) {
                continue;
            }
            if !seen_ids.insert(cand.entity_id) {
                continue;
            }
            let in_any_shape = self.selection_shapes.iter().any(|shape| {
                shape.contains_candidate(
                    origin.position,
                    aim_unit,
                    cand.position,
                    cand.bounding_radius,
                )
            });
            if in_any_shape {
                let (dist, aim_dot) =
                    distance_and_aim_dot(origin.position, aim_unit, cand.position);
                selected.push((cand, dist, aim_dot));
            }
        }
        let selected_before_filter = selected.len();

        // Stage 2: Filtering (collecting tightest MaxTargetCap to apply post-sort).
        let mut target_cap: Option<usize> = None;
        let mut surviving: Vec<(&TargetingCandidate, f32, f32)> =
            Vec::with_capacity(selected.len());

        for filter in &self.filters {
            if let TargetingFilter::MaxTargetCap(cap) = *filter {
                target_cap = Some(match target_cap {
                    Some(prev) => prev.min(cap),
                    None => cap,
                });
            }
        }

        for (cand, dist, aim_dot) in selected {
            let mut keep = true;
            for filter in &self.filters {
                let passes = match filter {
                    TargetingFilter::TeamAffiliationFilter(rule) => {
                        rule.matches(origin.team_id, cand.team_id)
                    }
                    TargetingFilter::RequiredTags(req) => cand.tags.has_all(req),
                    TargetingFilter::BlockedTags(blk) => !cand.tags.has_any(blk),
                    TargetingFilter::HealthRatioBounds {
                        min_ratio,
                        max_ratio,
                    } => {
                        let ratio = cand.health_ratio();
                        ratio >= *min_ratio && ratio <= *max_ratio
                    }
                    TargetingFilter::NotOccludedMask => !cand.occluded,
                    TargetingFilter::LineOfSightCallback => los_callback(origin, cand),
                    TargetingFilter::MaxTargetCap(_) => true,
                };
                if !passes {
                    keep = false;
                    break;
                }
            }
            if keep {
                surviving.push((cand, dist, aim_dot));
            }
        }

        let filtered_out = selected_before_filter.saturating_sub(surviving.len());

        // Stage 3: Sorting with UE 5.9 normalized per-rule scores.
        let mut entries: Vec<TargetingResultEntry> = surviving
            .iter()
            .map(|(cand, dist, aim_dot)| TargetingResultEntry {
                entity_id: cand.entity_id,
                distance: *dist,
                aim_dot: *aim_dot,
                score: 0.0,
                health_ratio: cand.health_ratio(),
                threat: cand.threat,
            })
            .collect();

        if !self.sort_rules.is_empty() && !entries.is_empty() {
            let mut min_dist = f32::INFINITY;
            let mut max_dist = f32::NEG_INFINITY;
            let mut min_hp = f64::INFINITY;
            let mut max_hp = f64::NEG_INFINITY;
            let mut min_threat = f32::INFINITY;
            let mut max_threat = f32::NEG_INFINITY;

            for (cand, dist, _) in &surviving {
                min_dist = min_dist.min(*dist);
                max_dist = max_dist.max(*dist);
                min_hp = min_hp.min(cand.health);
                max_hp = max_hp.max(cand.health);
                min_threat = min_threat.min(cand.threat);
                max_threat = max_threat.max(cand.threat);
            }

            let dist_span = max_dist - min_dist;
            let hp_span = max_hp - min_hp;
            let threat_span = max_threat - min_threat;

            for (idx, (cand, dist, aim_dot)) in surviving.iter().enumerate() {
                let mut total_score = 0.0_f32;
                for sort in &self.sort_rules {
                    let norm = match sort.rule {
                        TargetingSortRule::NearestDistance => {
                            if dist_span > 1e-6 {
                                (max_dist - *dist) / dist_span
                            } else {
                                1.0
                            }
                        }
                        TargetingSortRule::FarthestDistance => {
                            if dist_span > 1e-6 {
                                (*dist - min_dist) / dist_span
                            } else {
                                1.0
                            }
                        }
                        TargetingSortRule::CenterScreenAimAlignment => (*aim_dot + 1.0) * 0.5,
                        TargetingSortRule::LowestHealthFirst => {
                            if hp_span > 1e-9 {
                                ((max_hp - cand.health) / hp_span) as f32
                            } else {
                                1.0
                            }
                        }
                        TargetingSortRule::HighestThreatFirst => {
                            if threat_span > 1e-6 {
                                (cand.threat - min_threat) / threat_span
                            } else {
                                1.0
                            }
                        }
                    };
                    total_score += norm * sort.weight;
                }
                entries[idx].score = total_score;
            }

            entries.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.entity_id.cmp(&b.entity_id))
            });
        }

        // Stage 4: Apply post-sort MaxTargetCap.
        let mut truncated_by_cap = 0;
        if let Some(cap) = target_cap
            && entries.len() > cap
        {
            truncated_by_cap = entries.len() - cap;
            entries.truncate(cap);
        }

        TargetingPipelineResult {
            targets: entries,
            selected_before_filter,
            filtered_out,
            truncated_by_cap,
        }
    }
}

// ============================================================================
// 2. InteractionInterface Smart Priority & Tap/Hold/Mash Arbitrator (#080)
// ============================================================================

/// Semantic category for contextual interactables (`Mirrors FInteractionTargetConfiguration` extensions).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InteractableKind {
    Door,
    LootChest,
    ReviveAlly,
    ZipLine,
    VehicleSeat,
    Dialogue,
    #[default]
    Generic,
    Custom(String),
}

/// Input completion mode for an interactable prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum InteractionMode {
    /// Completes immediately on interact press.
    #[default]
    InstantTap,
    /// Requires continuous hold for `seconds` while maintaining tether & tag constraints.
    HoldDuration { seconds: f32 },
    /// Requires repeated button presses (`+1.0` each press) against continuous `decay_per_sec`.
    RepeatedMash {
        required_presses: u32,
        decay_per_sec: f32,
    },
}

/// World interactable candidate descriptor (`Mirrors IInteractionTarget` + `UInteractionTargetComponent`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractableCandidate {
    pub target_id: u64,
    pub kind: InteractableKind,
    pub label: String,
    pub position: [f32; 3],
    /// Maximum distance to focus and initiate interaction (meters).
    pub interaction_radius: f32,
    /// Maximum distance allowed once locked into a hold/mash (`<= 0.0` defaults to `interaction_radius`).
    pub tether_break_radius: f32,
    /// Minimum camera aim dot product `[-1.0, 1.0]` required for focus/initiation.
    pub min_aim_dot: f32,
    /// Higher tier takes precedence when choosing between nearby interactables (e.g., revive > chest).
    pub priority_tier: i32,
    pub mode: InteractionMode,
    #[serde(default)]
    pub required_tags: GameplayTagContainer,
    #[serde(default)]
    pub blocked_tags: GameplayTagContainer,
    pub requires_line_of_sight: bool,
    pub occluded: bool,
    pub enabled: bool,
}

impl Default for InteractableCandidate {
    fn default() -> Self {
        Self {
            target_id: 0,
            kind: InteractableKind::Generic,
            label: String::new(),
            position: [0.0, 0.0, 0.0],
            interaction_radius: 2.5,
            tether_break_radius: 3.0,
            min_aim_dot: 0.25,
            priority_tier: 0,
            mode: InteractionMode::InstantTap,
            required_tags: GameplayTagContainer::new(),
            blocked_tags: GameplayTagContainer::new(),
            requires_line_of_sight: true,
            occluded: false,
            enabled: true,
        }
    }
}

/// Instigator frame input & state (`Mirrors FInteractionContextData` + `UInteractionInstigatorComponent`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InteractionInstigatorState {
    pub position: [f32; 3],
    pub aim_direction: [f32; 3],
    #[serde(default)]
    pub active_tags: GameplayTagContainer,
    pub interact_held: bool,
    pub interact_just_pressed: bool,
}

/// Scoring weights governing focus arbitration across nearby candidates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractionScoringConfig {
    pub tier_weight: f32,
    pub aim_weight: f32,
    pub proximity_weight: f32,
}

impl Default for InteractionScoringConfig {
    fn default() -> Self {
        Self {
            tier_weight: 100.0,
            aim_weight: 12.0,
            proximity_weight: 6.0,
        }
    }
}

/// Active locked-on interaction progress state (`HoldDuration` or `RepeatedMash`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveInteractionLock {
    pub target_id: u64,
    pub mode: InteractionMode,
    pub progress: f32,
    pub elapsed_seconds: f32,
    pub accumulated_presses: f32,
}

/// Cause emitted when a locked interaction aborts before completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InteractionCancelReason {
    ReleasedInput,
    TetherRangeBroken,
    BlockerTagActivated(GameplayTag),
    MissingRequiredTag(GameplayTag),
    TargetUnavailableOrOccluded,
}

/// Deterministic event stream produced by [`InteractionArbitrator::tick`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InteractionEvent {
    FocusChanged {
        previous: Option<u64>,
        current: Option<u64>,
    },
    Started {
        target_id: u64,
    },
    ProgressUpdated {
        target_id: u64,
        progress: f32,
    },
    Completed {
        target_id: u64,
    },
    Cancelled {
        target_id: u64,
        reason: InteractionCancelReason,
    },
}

/// Frame snapshot returned by [`InteractionArbitrator::tick`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InteractionTickResult {
    pub focused_target: Option<u64>,
    pub focused_score: f32,
    pub active_target: Option<u64>,
    pub progress: f32,
    pub events: Vec<InteractionEvent>,
}

/// Smart priority scoring and tap/hold/mash lock-on arbitrator (`#080`).
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InteractionArbitrator {
    pub config: InteractionScoringConfig,
    pub focused_target: Option<u64>,
    pub focused_score: f32,
    pub active_lock: Option<ActiveInteractionLock>,
}

impl InteractionArbitrator {
    pub fn new(config: InteractionScoringConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    /// Computes `(target_id, score)` of the highest-scoring eligible interactable candidate.
    #[must_use]
    pub fn select_best_candidate(
        &self,
        instigator: &InteractionInstigatorState,
        candidates: &[InteractableCandidate],
    ) -> Option<(u64, f32)> {
        let aim_unit = normalize_or_forward(instigator.aim_direction);
        let mut best: Option<(u64, f32)> = None;

        for cand in candidates {
            if !cand.enabled || (cand.requires_line_of_sight && cand.occluded) {
                continue;
            }
            if instigator.active_tags.has_any(&cand.blocked_tags) {
                continue;
            }
            if !instigator.active_tags.has_all(&cand.required_tags) {
                continue;
            }
            let radius = cand.interaction_radius.max(0.0);
            let (dist, aim_dot) =
                distance_and_aim_dot(instigator.position, aim_unit, cand.position);
            if dist > radius || aim_dot < cand.min_aim_dot {
                continue;
            }

            let aim_norm = ((aim_dot + 1.0) * 0.5).clamp(0.0, 1.0);
            let prox_norm = if radius > 1e-6 {
                (1.0 - (dist / radius)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let score = (cand.priority_tier as f32) * self.config.tier_weight
                + aim_norm * self.config.aim_weight
                + prox_norm * self.config.proximity_weight;

            let is_better = match best {
                None => true,
                Some((best_id, best_score)) => {
                    matches!(score.total_cmp(&best_score), Ordering::Greater)
                        || (matches!(score.total_cmp(&best_score), Ordering::Equal)
                            && cand.target_id < best_id)
                }
            };
            if is_better {
                best = Some((cand.target_id, score));
            }
        }

        best
    }

    /// Advances focus scoring, active hold/mash locks, tether/tag checks, and completion events.
    pub fn tick(
        &mut self,
        dt: f32,
        instigator: &InteractionInstigatorState,
        candidates: &[InteractableCandidate],
    ) -> InteractionTickResult {
        let dt_pos = dt.max(0.0);
        let mut events = Vec::new();

        // 1. If currently locked onto an active Hold/Mash interaction, maintain or cancel lock.
        if let Some(mut lock) = self.active_lock {
            let locked_cand = candidates.iter().find(|c| c.target_id == lock.target_id);
            let cancel_reason = match locked_cand {
                None => Some(InteractionCancelReason::TargetUnavailableOrOccluded),
                Some(cand) if !cand.enabled || (cand.requires_line_of_sight && cand.occluded) => {
                    Some(InteractionCancelReason::TargetUnavailableOrOccluded)
                }
                Some(cand) => {
                    if let Some(blk) = instigator.active_tags.first_matching(&cand.blocked_tags) {
                        Some(InteractionCancelReason::BlockerTagActivated(blk))
                    } else if let Some(missing_req) = cand
                        .required_tags
                        .iter()
                        .find(|req| !instigator.active_tags.has_tag(req))
                    {
                        Some(InteractionCancelReason::MissingRequiredTag(
                            missing_req.clone(),
                        ))
                    } else {
                        let tether_limit = if cand.tether_break_radius > 0.0 {
                            cand.tether_break_radius
                        } else {
                            cand.interaction_radius
                        }
                        .max(0.0);
                        let dist = vec_len(vec_sub(cand.position, instigator.position));
                        if dist > tether_limit {
                            Some(InteractionCancelReason::TetherRangeBroken)
                        } else {
                            None
                        }
                    }
                }
            };

            if let Some(reason) = cancel_reason {
                events.push(InteractionEvent::Cancelled {
                    target_id: lock.target_id,
                    reason,
                });
                self.active_lock = None;
            } else {
                match lock.mode {
                    InteractionMode::InstantTap => {
                        events.push(InteractionEvent::ProgressUpdated {
                            target_id: lock.target_id,
                            progress: 1.0,
                        });
                        events.push(InteractionEvent::Completed {
                            target_id: lock.target_id,
                        });
                        self.active_lock = None;
                    }
                    InteractionMode::HoldDuration { seconds } => {
                        if !instigator.interact_held {
                            events.push(InteractionEvent::Cancelled {
                                target_id: lock.target_id,
                                reason: InteractionCancelReason::ReleasedInput,
                            });
                            self.active_lock = None;
                        } else {
                            lock.elapsed_seconds += dt_pos;
                            let progress = if seconds <= 0.0 {
                                1.0
                            } else {
                                (lock.elapsed_seconds / seconds).clamp(0.0, 1.0)
                            };
                            lock.progress = progress;
                            events.push(InteractionEvent::ProgressUpdated {
                                target_id: lock.target_id,
                                progress,
                            });
                            if progress >= 1.0 || lock.elapsed_seconds + 1e-5 >= seconds {
                                events.push(InteractionEvent::Completed {
                                    target_id: lock.target_id,
                                });
                                self.active_lock = None;
                            } else {
                                self.active_lock = Some(lock);
                            }
                        }
                    }
                    InteractionMode::RepeatedMash {
                        required_presses,
                        decay_per_sec,
                    } => {
                        let decayed =
                            (lock.accumulated_presses - decay_per_sec.max(0.0) * dt_pos).max(0.0);
                        let after_press = if instigator.interact_just_pressed {
                            decayed + 1.0
                        } else {
                            decayed
                        };
                        if after_press <= 0.0 && !instigator.interact_just_pressed {
                            events.push(InteractionEvent::Cancelled {
                                target_id: lock.target_id,
                                reason: InteractionCancelReason::ReleasedInput,
                            });
                            self.active_lock = None;
                        } else {
                            let req = required_presses.max(1) as f32;
                            let progress = (after_press / req).clamp(0.0, 1.0);
                            lock.elapsed_seconds += dt_pos;
                            lock.accumulated_presses = after_press;
                            lock.progress = progress;
                            events.push(InteractionEvent::ProgressUpdated {
                                target_id: lock.target_id,
                                progress,
                            });
                            if after_press >= req {
                                events.push(InteractionEvent::Completed {
                                    target_id: lock.target_id,
                                });
                                self.active_lock = None;
                            } else {
                                self.active_lock = Some(lock);
                            }
                        }
                    }
                }

                return InteractionTickResult {
                    focused_target: self.focused_target,
                    focused_score: self.focused_score,
                    active_target: self.active_lock.map(|l| l.target_id),
                    progress: self.active_lock.map_or(0.0, |l| l.progress),
                    events,
                };
            }
        }

        // 2. Not locked: score candidates and update focus.
        let best = self.select_best_candidate(instigator, candidates);
        let new_focus = best.map(|(id, _)| id);
        let new_score = best.map_or(0.0, |(_, s)| s);

        if new_focus != self.focused_target {
            events.push(InteractionEvent::FocusChanged {
                previous: self.focused_target,
                current: new_focus,
            });
        }
        self.focused_target = new_focus;
        self.focused_score = new_score;

        // 3. Begin interaction if pressed on a valid focused target.
        if instigator.interact_just_pressed
            && let Some(target_id) = self.focused_target
            && let Some(cand) = candidates.iter().find(|c| c.target_id == target_id)
        {
            events.push(InteractionEvent::Started { target_id });
            match cand.mode {
                InteractionMode::InstantTap => {
                    events.push(InteractionEvent::ProgressUpdated {
                        target_id,
                        progress: 1.0,
                    });
                    events.push(InteractionEvent::Completed { target_id });
                }
                InteractionMode::HoldDuration { seconds } => {
                    if seconds <= 0.0 {
                        events.push(InteractionEvent::ProgressUpdated {
                            target_id,
                            progress: 1.0,
                        });
                        events.push(InteractionEvent::Completed { target_id });
                    } else if !instigator.interact_held {
                        events.push(InteractionEvent::Cancelled {
                            target_id,
                            reason: InteractionCancelReason::ReleasedInput,
                        });
                    } else {
                        let initial_elapsed = dt_pos;
                        let progress = (initial_elapsed / seconds).clamp(0.0, 1.0);
                        events.push(InteractionEvent::ProgressUpdated {
                            target_id,
                            progress,
                        });
                        if progress >= 1.0 || initial_elapsed + 1e-5 >= seconds {
                            events.push(InteractionEvent::Completed { target_id });
                        } else {
                            self.active_lock = Some(ActiveInteractionLock {
                                target_id,
                                mode: cand.mode,
                                progress,
                                elapsed_seconds: initial_elapsed,
                                accumulated_presses: 0.0,
                            });
                        }
                    }
                }
                InteractionMode::RepeatedMash {
                    required_presses, ..
                } => {
                    let req = required_presses.max(1) as f32;
                    let progress = (1.0 / req).clamp(0.0, 1.0);
                    events.push(InteractionEvent::ProgressUpdated {
                        target_id,
                        progress,
                    });
                    if required_presses <= 1 {
                        events.push(InteractionEvent::Completed { target_id });
                    } else {
                        self.active_lock = Some(ActiveInteractionLock {
                            target_id,
                            mode: cand.mode,
                            progress,
                            elapsed_seconds: 0.0,
                            accumulated_presses: 1.0,
                        });
                    }
                }
            }
        }

        InteractionTickResult {
            focused_target: self.focused_target,
            focused_score: self.focused_score,
            active_target: self.active_lock.map(|l| l.target_id),
            progress: self.active_lock.map_or(0.0, |l| l.progress),
            events,
        }
    }
}

// ============================================================================
// 3. AutoRTFM Deterministic Transactional Ability State Sandbox (#084)
// ============================================================================

/// Outcome returned by a transactional ability closure (`Mirrors AutoRTFM::Transact` functor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransactionOutcome<T, E = AbilityError> {
    Commit(T),
    Abort(E),
}

/// Completion state of a transaction (`Mirrors AutoRTFM::ETransactionResult`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransactionStatus {
    Committed,
    AbortedByRequest,
    AbortedByNestedCascade,
}

/// Reversible undo-log entry capturing pre-write state (`Mirrors AutoRTFM::FWriteLogEntry`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RtfmWriteRecord {
    AttributeEntry {
        name: String,
        previous: Option<AttributeValue>,
    },
    LooseTag {
        tag: GameplayTag,
        was_present: bool,
    },
    CooldownEntry {
        ability_id: String,
        previous: Option<u32>,
    },
    TagCooldownEntry {
        tag: GameplayTag,
        previous: Option<(u32, u32)>,
    },
    ActiveEffects(Vec<ActiveEffect>),
    RunningAbility(Option<RunningAbility>),
    BufferedAbility(Option<(String, u32)>),
    HitstopRemaining(u32),
    EventsLen(usize),
    ResourcePool {
        pool_name: String,
        previous: Option<f64>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum HitKey {
    Attribute(String),
    LooseTag(GameplayTag),
    Cooldown(String),
    TagCooldown(GameplayTag),
    ActiveEffects,
    RunningAbility,
    BufferedAbility,
    HitstopRemaining,
    EventsLen,
    ResourcePool(String),
}

struct TxNestFrame {
    hit_set: BTreeSet<HitKey>,
    records: Vec<(HitKey, RtfmWriteRecord)>,
    on_commit: Vec<Box<dyn FnOnce()>>,
    on_abort: Vec<Box<dyn FnOnce()>>,
}

impl TxNestFrame {
    fn new() -> Self {
        Self {
            hit_set: BTreeSet::new(),
            records: Vec::new(),
            on_commit: Vec::new(),
            on_abort: Vec::new(),
        }
    }

    fn record_once(&mut self, key: HitKey, build_record: impl FnOnce() -> RtfmWriteRecord) {
        if self.hit_set.insert(key.clone()) {
            self.records.push((key, build_record()));
        }
    }
}

/// Software Transactional Memory undo-log journal (`Mirrors AutoRTFM::FTransaction` + `FWriteLog`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RtfmTransactionLog {
    /// Named external resource pools tracked alongside `AbilitySystemComponent`.
    pub resource_pools: BTreeMap<String, f64>,
    /// Undo records logged during the most recent transaction.
    pub last_records: Vec<RtfmWriteRecord>,
    /// Number of undo records reverted on abort (0 on commit).
    pub last_reverted_count: usize,
    /// Final status of the most recent transaction.
    pub last_status: Option<TransactionStatus>,
}

impl RtfmTransactionLog {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initializes or overwrites an external resource pool outside a transaction.
    pub fn set_pool(&mut self, pool_name: impl Into<String>, value: f64) {
        self.resource_pools.insert(pool_name.into(), value);
    }

    #[must_use]
    pub fn pool(&self, pool_name: &str) -> Option<f64> {
        self.resource_pools.get(pool_name).copied()
    }

    fn undo_record(
        asc: &mut AbilitySystemComponent,
        pools: &mut BTreeMap<String, f64>,
        record: RtfmWriteRecord,
    ) {
        match record {
            RtfmWriteRecord::AttributeEntry { name, previous } => match previous {
                Some(val) => {
                    asc.attributes.attributes.insert(name, val);
                }
                None => {
                    asc.attributes.attributes.remove(&name);
                }
            },
            RtfmWriteRecord::LooseTag { tag, was_present } => {
                if was_present {
                    asc.loose_tags.insert(tag);
                } else {
                    asc.loose_tags.remove(&tag);
                }
            }
            RtfmWriteRecord::CooldownEntry {
                ability_id,
                previous,
            } => match previous {
                Some(ticks) => {
                    asc.cooldowns.insert(ability_id, ticks);
                }
                None => {
                    asc.cooldowns.remove(&ability_id);
                }
            },
            RtfmWriteRecord::TagCooldownEntry { tag, previous } => match previous {
                Some(pair) => {
                    asc.tag_cooldowns.insert(tag, pair);
                }
                None => {
                    asc.tag_cooldowns.remove(&tag);
                }
            },
            RtfmWriteRecord::ActiveEffects(prev_effects) => {
                asc.active_effects = prev_effects;
            }
            RtfmWriteRecord::RunningAbility(prev_running) => {
                asc.running_ability = prev_running;
            }
            RtfmWriteRecord::BufferedAbility(prev_buffered) => {
                asc.buffered_ability = prev_buffered;
            }
            RtfmWriteRecord::HitstopRemaining(prev_hitstop) => {
                asc.hitstop_remaining = prev_hitstop;
            }
            RtfmWriteRecord::EventsLen(prev_len) => {
                asc.events.truncate(prev_len);
            }
            RtfmWriteRecord::ResourcePool {
                pool_name,
                previous,
            } => match previous {
                Some(val) => {
                    pools.insert(pool_name, val);
                }
                None => {
                    pools.remove(&pool_name);
                }
            },
        }
    }
}

/// Summary report returned by [`transact_ability_mutation`] and [`transact_ability_with_log`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransactionReport<T, E = AbilityError> {
    pub status: TransactionStatus,
    pub outcome: Result<T, E>,
    pub undo_records_logged: usize,
    pub undo_records_reverted: usize,
}

/// Active transactional execution guard recording every write before mutating state.
pub struct RtfmTxContext<'a> {
    asc: &'a mut AbilitySystemComponent,
    log: &'a mut RtfmTransactionLog,
    frames: Vec<TxNestFrame>,
}

impl fmt::Debug for RtfmTxContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RtfmTxContext")
            .field("nesting_depth", &self.frames.len())
            .field(
                "current_frame_records",
                &self.frames.last().map_or(0, |fr| fr.records.len()),
            )
            .finish()
    }
}

impl<'a> RtfmTxContext<'a> {
    fn current_frame_mut(&mut self) -> &mut TxNestFrame {
        self.frames
            .last_mut()
            .expect("RtfmTxContext always retains at least one active frame")
    }

    /// Read-only access to the underlying [`AbilitySystemComponent`].
    #[must_use]
    pub fn asc(&self) -> &AbilitySystemComponent {
        self.asc
    }

    /// Read-only access to external resource pools tracked by [`RtfmTransactionLog`].
    #[must_use]
    pub fn pool(&self, pool_name: &str) -> Option<f64> {
        self.log.pool(pool_name)
    }

    /// Current transaction nesting depth (`1` for outermost, `> 1` inside [`Self::nested`]).
    #[must_use]
    pub fn nesting_depth(&self) -> usize {
        self.frames.len()
    }

    fn log_attribute_write(&mut self, name: &str) {
        let prev = self.asc.attributes.attributes.get(name).cloned();
        self.current_frame_mut()
            .record_once(HitKey::Attribute(name.to_string()), || {
                RtfmWriteRecord::AttributeEntry {
                    name: name.to_string(),
                    previous: prev,
                }
            });
    }

    fn log_dependent_attributes(&mut self, attribute: &str) {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut frontier: VecDeque<&str> = VecDeque::new();
        visited.insert(attribute);
        frontier.push_back(attribute);

        let frame = self
            .frames
            .last_mut()
            .expect("RtfmTxContext always retains at least one active frame");

        while let Some(curr) = frontier.pop_front() {
            let prev = self.asc.attributes.attributes.get(curr).cloned();
            frame.record_once(HitKey::Attribute(curr.to_string()), || {
                RtfmWriteRecord::AttributeEntry {
                    name: curr.to_string(),
                    previous: prev,
                }
            });
            for (name, val) in &self.asc.attributes.attributes {
                if val.max_attribute.as_deref() == Some(curr) && visited.insert(name.as_str()) {
                    frontier.push_back(name.as_str());
                }
            }
        }
    }

    fn log_all_attributes(&mut self) {
        let names: Vec<String> = self.asc.attributes.attributes.keys().cloned().collect();
        for name in names {
            self.log_attribute_write(&name);
        }
    }

    fn log_events_len(&mut self) {
        let len = self.asc.events.len();
        self.current_frame_mut()
            .record_once(HitKey::EventsLen, || RtfmWriteRecord::EventsLen(len));
    }

    /// Spends `amount` from `attribute` (recording undo state first), failing if unaffordable.
    pub fn spend_resource(&mut self, attribute: &str, amount: f64) -> Result<(), AbilityError> {
        let current = self.asc.attributes.current(attribute).unwrap_or(0.0);
        if current < amount {
            return Err(AbilityError::InsufficientResource(
                "transaction".to_string(),
                attribute.to_string(),
            ));
        }
        self.modify_attribute(attribute, ModifierOp::Add, -amount)?;
        Ok(())
    }

    /// Modifies `attribute`'s base value and recalculates clamped attributes.
    pub fn modify_attribute(
        &mut self,
        attribute: &str,
        op: ModifierOp,
        magnitude: f64,
    ) -> Result<f64, AbilityError> {
        if !self.asc.attributes.attributes.contains_key(attribute) {
            return Err(AbilityError::InsufficientResource(
                "missing_attribute".to_string(),
                attribute.to_string(),
            ));
        }
        self.log_dependent_attributes(attribute);
        let eff_max = self
            .asc
            .attributes
            .effective_max(attribute)
            .unwrap_or(f64::INFINITY);
        let new_base = {
            let attr = self
                .asc
                .attributes
                .attributes
                .get_mut(attribute)
                .expect("checked contains_key");
            let lo = if attr.min.is_finite() {
                attr.min
            } else {
                f64::NEG_INFINITY
            };
            let hi = if eff_max.is_finite() {
                eff_max.max(lo)
            } else {
                f64::INFINITY
            };
            let next = match op {
                ModifierOp::Add => attr.base + magnitude,
                ModifierOp::Multiply => attr.base * magnitude,
                ModifierOp::Override => magnitude,
            };
            if next.is_finite() {
                attr.base = next.clamp(lo, hi);
            }
            attr.base
        };
        self.asc.recalculate_attributes();
        Ok(new_base)
    }

    /// Mutates an external named resource pool inside [`RtfmTransactionLog`].
    pub fn adjust_pool(&mut self, pool_name: &str, delta: f64) -> f64 {
        let prev = self.log.resource_pools.get(pool_name).copied();
        self.current_frame_mut()
            .record_once(HitKey::ResourcePool(pool_name.to_string()), || {
                RtfmWriteRecord::ResourcePool {
                    pool_name: pool_name.to_string(),
                    previous: prev,
                }
            });
        let next = prev.unwrap_or(0.0) + delta;
        self.log.resource_pools.insert(pool_name.to_string(), next);
        next
    }

    /// Inserts a loose gameplay tag transactionally.
    pub fn grant_tag(&mut self, tag: impl Into<GameplayTag>) {
        let tag = tag.into();
        let was_present = self.asc.loose_tags.has_tag(&tag);
        self.current_frame_mut()
            .record_once(HitKey::LooseTag(tag.clone()), || {
                RtfmWriteRecord::LooseTag {
                    tag: tag.clone(),
                    was_present,
                }
            });
        self.asc.loose_tags.insert(tag);
    }

    /// Removes a loose gameplay tag transactionally.
    pub fn remove_tag(&mut self, tag: &GameplayTag) {
        let was_present = self.asc.loose_tags.has_tag(tag);
        self.current_frame_mut()
            .record_once(HitKey::LooseTag(tag.clone()), || {
                RtfmWriteRecord::LooseTag {
                    tag: tag.clone(),
                    was_present,
                }
            });
        self.asc.loose_tags.remove(tag);
    }

    /// Sets a per-ability cooldown transactionally.
    pub fn set_cooldown(&mut self, ability_id: &str, ticks: u32) {
        let prev = self.asc.cooldowns.get(ability_id).copied();
        self.current_frame_mut()
            .record_once(HitKey::Cooldown(ability_id.to_string()), || {
                RtfmWriteRecord::CooldownEntry {
                    ability_id: ability_id.to_string(),
                    previous: prev,
                }
            });
        if ticks == 0 {
            self.asc.cooldowns.remove(ability_id);
        } else {
            self.asc.cooldowns.insert(ability_id.to_string(), ticks);
        }
    }

    /// Sets a tag cooldown transactionally.
    pub fn set_tag_cooldown(&mut self, tag: GameplayTag, ticks: u32) {
        let prev = self.asc.tag_cooldowns.get(&tag).copied();
        self.current_frame_mut()
            .record_once(HitKey::TagCooldown(tag.clone()), || {
                RtfmWriteRecord::TagCooldownEntry {
                    tag: tag.clone(),
                    previous: prev,
                }
            });
        if ticks == 0 {
            self.asc.tag_cooldowns.remove(&tag);
        } else {
            self.asc.tag_cooldowns.insert(tag, (ticks, ticks));
        }
    }

    /// Applies a `GameplayEffect` transactionally (recording attribute, effect, and event undo entries).
    pub fn apply_effect(&mut self, effect: GameplayEffect) {
        self.apply_effect_with_context(effect, &EffectContext::default());
    }

    /// Applies a `GameplayEffect` with explicit [`EffectContext`] transactionally.
    pub fn apply_effect_with_context(&mut self, effect: GameplayEffect, context: &EffectContext) {
        self.log_all_attributes();
        self.log_events_len();
        let prev_effects = self.asc.active_effects.clone();
        self.current_frame_mut()
            .record_once(HitKey::ActiveEffects, || {
                RtfmWriteRecord::ActiveEffects(prev_effects)
            });
        self.asc.apply_effect_with_context(effect, context);
    }

    /// Snapshots full mutable ability execution state and attempts `AbilitySystemComponent::try_activate`.
    pub fn try_activate(&mut self, ability_id: &str) -> Result<(), AbilityError> {
        let spec_cooldowns: Vec<String> = self
            .asc
            .granted_abilities
            .get(ability_id)
            .map(|s| {
                let mut v = vec![s.id.clone()];
                for cd in &self.asc.cooldowns {
                    if !v.contains(cd.0) {
                        v.push(cd.0.clone());
                    }
                }
                v
            })
            .unwrap_or_default();
        let cd_tags: Vec<GameplayTag> = self
            .asc
            .granted_abilities
            .get(ability_id)
            .map(|s| s.cooldown_tags.iter().cloned().collect())
            .unwrap_or_default();

        self.log_all_attributes();
        self.log_events_len();
        for cd_id in spec_cooldowns {
            let prev = self.asc.cooldowns.get(&cd_id).copied();
            self.current_frame_mut()
                .record_once(HitKey::Cooldown(cd_id.clone()), || {
                    RtfmWriteRecord::CooldownEntry {
                        ability_id: cd_id,
                        previous: prev,
                    }
                });
        }
        for cd_tag in cd_tags {
            let prev = self.asc.tag_cooldowns.get(&cd_tag).copied();
            self.current_frame_mut()
                .record_once(HitKey::TagCooldown(cd_tag.clone()), || {
                    RtfmWriteRecord::TagCooldownEntry {
                        tag: cd_tag,
                        previous: prev,
                    }
                });
        }
        let prev_effects = self.asc.active_effects.clone();
        self.current_frame_mut()
            .record_once(HitKey::ActiveEffects, || {
                RtfmWriteRecord::ActiveEffects(prev_effects)
            });
        let prev_running = self.asc.running_ability.clone();
        self.current_frame_mut()
            .record_once(HitKey::RunningAbility, || {
                RtfmWriteRecord::RunningAbility(prev_running)
            });
        let prev_buffered = self.asc.buffered_ability.clone();
        self.current_frame_mut()
            .record_once(HitKey::BufferedAbility, || {
                RtfmWriteRecord::BufferedAbility(prev_buffered)
            });
        let prev_hitstop = self.asc.hitstop_remaining;
        self.current_frame_mut()
            .record_once(HitKey::HitstopRemaining, || {
                RtfmWriteRecord::HitstopRemaining(prev_hitstop)
            });

        self.asc.try_activate(ability_id)
    }

    /// Registers a callback executed in FIFO order only if the outermost transaction commits (`Mirrors AutoRTFM::OnCommit`).
    pub fn on_commit(&mut self, work: impl FnOnce() + 'static) {
        self.current_frame_mut().on_commit.push(Box::new(work));
    }

    /// Registers a callback executed in LIFO order if this scope (or an enclosing scope) aborts (`Mirrors AutoRTFM::OnAbort`).
    pub fn on_abort(&mut self, work: impl FnOnce() + 'static) {
        self.current_frame_mut().on_abort.push(Box::new(work));
    }

    /// Executes a nested transaction (`Mirrors AutoRTFM::Transact` inside an open nest).
    ///
    /// If the inner closure aborts, only inner writes are rolled back and inner `on_abort`
    /// handlers run while outer writes remain intact. If it commits, inner undo records and
    /// deferred callbacks merge into the parent frame so a later outer abort undoes them too.
    pub fn nested<T, E, F>(&mut self, f: F) -> TransactionReport<T, E>
    where
        F: FnOnce(&mut RtfmTxContext<'_>) -> TransactionOutcome<T, E>,
    {
        self.frames.push(TxNestFrame::new());
        let outcome = f(self);
        let frame = self.frames.pop().expect("pushed nested frame");
        let logged = frame.records.len();

        match outcome {
            TransactionOutcome::Commit(val) => {
                let parent = self.current_frame_mut();
                for (key, rec) in frame.records {
                    if parent.hit_set.insert(key.clone()) {
                        parent.records.push((key, rec));
                    }
                }
                parent.on_commit.extend(frame.on_commit);
                parent.on_abort.extend(frame.on_abort);
                TransactionReport {
                    status: TransactionStatus::Committed,
                    outcome: Ok(val),
                    undo_records_logged: logged,
                    undo_records_reverted: 0,
                }
            }
            TransactionOutcome::Abort(err) => {
                drop(frame.on_commit);
                let reverted = frame.records.len();
                for (_, rec) in frame.records.into_iter().rev() {
                    RtfmTransactionLog::undo_record(self.asc, &mut self.log.resource_pools, rec);
                }
                self.asc.recalculate_attributes();
                for cb in frame.on_abort.into_iter().rev() {
                    cb();
                }
                TransactionReport {
                    status: TransactionStatus::AbortedByRequest,
                    outcome: Err(err),
                    undo_records_logged: logged,
                    undo_records_reverted: reverted,
                }
            }
        }
    }
}

/// Executes an ability/gameplay mutation inside an isolated `AutoRTFM` transaction.
///
/// Any writes to attributes, loose tags, cooldowns, active effects, running ability state,
/// or events are rolled back bit-exactly if the closure returns [`TransactionOutcome::Abort`].
pub fn transact_ability_mutation<T, E, F>(
    asc: &mut AbilitySystemComponent,
    f: F,
) -> TransactionReport<T, E>
where
    F: FnOnce(&mut RtfmTxContext<'_>) -> TransactionOutcome<T, E>,
{
    let mut log = RtfmTransactionLog::new();
    transact_ability_with_log(asc, &mut log, f)
}

/// Executes a transaction using a persistent [`RtfmTransactionLog`] (retaining external resource
/// pools and inspecting logged/reverted undo records).
pub fn transact_ability_with_log<T, E, F>(
    asc: &mut AbilitySystemComponent,
    log: &mut RtfmTransactionLog,
    f: F,
) -> TransactionReport<T, E>
where
    F: FnOnce(&mut RtfmTxContext<'_>) -> TransactionOutcome<T, E>,
{
    let outcome = {
        let mut ctx = RtfmTxContext {
            asc,
            log,
            frames: vec![TxNestFrame::new()],
        };
        let res = f(&mut ctx);
        let root = ctx.frames.pop().expect("root frame");
        (res, root)
    };

    let (res, root) = outcome;
    let logged = root.records.len();
    let stored_records: Vec<RtfmWriteRecord> =
        root.records.iter().map(|(_, r)| r.clone()).collect();

    match res {
        TransactionOutcome::Commit(val) => {
            drop(root.on_abort);
            for cb in root.on_commit {
                cb();
            }
            log.last_records = stored_records;
            log.last_reverted_count = 0;
            log.last_status = Some(TransactionStatus::Committed);
            TransactionReport {
                status: TransactionStatus::Committed,
                outcome: Ok(val),
                undo_records_logged: logged,
                undo_records_reverted: 0,
            }
        }
        TransactionOutcome::Abort(err) => {
            drop(root.on_commit);
            let reverted = root.records.len();
            for (_, rec) in root.records.into_iter().rev() {
                RtfmTransactionLog::undo_record(asc, &mut log.resource_pools, rec);
            }
            asc.recalculate_attributes();
            for cb in root.on_abort.into_iter().rev() {
                cb();
            }
            log.last_records = stored_records;
            log.last_reverted_count = reverted;
            log.last_status = Some(TransactionStatus::AbortedByRequest);
            TransactionReport {
                status: TransactionStatus::AbortedByRequest,
                outcome: Err(err),
                undo_records_logged: logged,
                undo_records_reverted: reverted,
            }
        }
    }
}

/// Convenience helper checking attribute preconditions and applying attribute modifiers atomically.
pub fn transact_attribute_modifiers(
    asc: &mut AbilitySystemComponent,
    required_tags: &GameplayTagContainer,
    blocked_tags: &GameplayTagContainer,
    modifiers: &[AttributeModifier],
) -> TransactionReport<(), AbilityError> {
    transact_ability_mutation(asc, |tx| {
        let tags = tx.asc().effective_tags();
        if let Some(blk) = tags.first_matching(blocked_tags) {
            return TransactionOutcome::Abort(AbilityError::BlockedByTag(
                "tx_modifiers".into(),
                blk.as_str().to_string(),
            ));
        }
        for req in required_tags.iter() {
            if !tags.has_tag(req) {
                return TransactionOutcome::Abort(AbilityError::MissingRequiredTag(
                    "tx_modifiers".into(),
                    req.as_str().to_string(),
                ));
            }
        }
        for m in modifiers {
            if let Err(e) = tx.modify_attribute(&m.attribute, m.op, m.magnitude) {
                return TransactionOutcome::Abort(e);
            }
            if m.op == ModifierOp::Add
                && m.magnitude < 0.0
                && tx.asc().attributes.current(&m.attribute).unwrap_or(0.0) <= 0.0
                && m.attribute != "Health"
            {
                // Still valid unless negative deficit required; explicit spend checks use spend_resource.
            }
        }
        TransactionOutcome::Commit(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AbilityFrameData, AttributeSet, EffectDuration, GameplayAbilitySpec, ResourceCost,
    };
    use std::cell::RefCell;
    use std::rc::Rc;

    fn test_origin(pos: [f32; 3], aim: [f32; 3]) -> TargetingOrigin {
        TargetingOrigin {
            source_id: Some(1),
            position: pos,
            aim_direction: aim,
            team_id: Some(1),
            origin_tags: GameplayTagContainer::new(),
        }
    }

    fn test_candidate(
        id: u64,
        pos: [f32; 3],
        team: Option<u32>,
        hp: f64,
        max_hp: f64,
        threat: f32,
    ) -> TargetingCandidate {
        TargetingCandidate {
            entity_id: id,
            position: pos,
            bounding_radius: 0.0,
            team_id: team,
            tags: GameplayTagContainer::from_strs(&["Unit.Enemy"]),
            health: hp,
            max_health: max_hp,
            threat,
            occluded: false,
        }
    }

    #[test]
    fn targeting_cone_sector_and_aim_dot_sorting() {
        let origin = test_origin([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let candidates = vec![
            // Source self (must be ignored).
            test_candidate(1, [0.0, 0.0, 1.0], Some(2), 100.0, 100.0, 10.0),
            // Off-axis inside cone (~26.5 deg < 35 deg).
            test_candidate(2, [3.0, 0.0, 6.0], Some(2), 100.0, 100.0, 10.0),
            // Dead center on aim ray.
            test_candidate(3, [0.0, 0.0, 8.0], Some(2), 100.0, 100.0, 10.0),
            // Outside cone angle (45 deg > 35 deg).
            test_candidate(4, [5.0, 0.0, 5.0], Some(2), 100.0, 100.0, 10.0),
            // Out of range (12m > 10m).
            test_candidate(5, [0.0, 0.0, 12.0], Some(2), 100.0, 100.0, 10.0),
        ];

        let pipeline = TargetingPresetPipeline::new("cone_aim")
            .with_shape(TargetingShape::ConeSector {
                range: 10.0,
                half_angle_rad: 35.0_f32.to_radians(),
            })
            .with_filter(TargetingFilter::TeamAffiliationFilter(
                TeamAffiliationRule::HostileOnly,
            ))
            .with_sort(TargetingSortRule::CenterScreenAimAlignment);

        let result = pipeline.execute(&origin, &candidates);
        let ids: Vec<u64> = result.targets.iter().map(|t| t.entity_id).collect();
        assert_eq!(ids, vec![3, 2]);
        assert!((result.targets[0].aim_dot - 1.0).abs() < 1e-5);
        assert!(result.targets[0].score > result.targets[1].score);
    }

    #[test]
    fn targeting_ring_annulus_filters_inner_deadzone_and_outer_bounds() {
        let origin = test_origin([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let candidates = vec![
            test_candidate(10, [0.0, 0.0, 1.5], Some(2), 100.0, 100.0, 1.0), // inside inner deadzone (< 3.0)
            test_candidate(11, [0.0, 0.0, 4.5], Some(2), 100.0, 100.0, 1.0), // inside ring [3.0, 7.0]
            test_candidate(12, [6.0, 0.0, 0.0], Some(2), 100.0, 100.0, 1.0), // inside ring [3.0, 7.0]
            test_candidate(13, [0.0, 0.0, 8.5], Some(2), 100.0, 100.0, 1.0), // outside outer (> 7.0)
        ];

        let pipeline = TargetingPresetPipeline::new("shockwave_ring")
            .with_shape(TargetingShape::RingAnnulus {
                inner_radius: 3.0,
                outer_radius: 7.0,
            })
            .with_sort(TargetingSortRule::NearestDistance);

        let result = pipeline.execute(&origin, &candidates);
        let ids: Vec<u64> = result.targets.iter().map(|t| t.entity_id).collect();
        assert_eq!(ids, vec![11, 12]);
    }

    #[test]
    fn targeting_capsule_beam_tag_health_los_and_post_sort_cap() {
        let origin = test_origin([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let mut blocked = test_candidate(20, [0.2, 0.0, 4.0], Some(2), 30.0, 100.0, 5.0);
        blocked.tags.insert(GameplayTag::new("State.Invulnerable"));

        let mut low_hp = test_candidate(21, [0.4, 0.0, 7.0], Some(2), 20.0, 100.0, 2.0);
        low_hp.tags.insert(GameplayTag::new("Status.Marked.Fire"));

        let mut mid_hp = test_candidate(22, [-0.5, 0.0, 5.0], Some(2), 60.0, 100.0, 9.0);
        mid_hp.tags.insert(GameplayTag::new("Status.Marked.Ice"));

        let mut occluded_los = test_candidate(23, [0.0, 0.0, 6.0], Some(2), 10.0, 100.0, 10.0);
        occluded_los.tags.insert(GameplayTag::new("Status.Marked"));

        let ally = test_candidate(24, [0.0, 0.0, 3.0], Some(1), 10.0, 100.0, 10.0);

        let pipeline = TargetingPresetPipeline::new("rail_beam")
            .with_shape(TargetingShape::CapsuleBeam {
                length: 12.0,
                radius: 1.0,
            })
            .with_filter(TargetingFilter::TeamAffiliationFilter(
                TeamAffiliationRule::HostileOnly,
            ))
            .with_filter(TargetingFilter::RequiredTags(
                GameplayTagContainer::from_strs(&["Status.Marked"]),
            ))
            .with_filter(TargetingFilter::BlockedTags(
                GameplayTagContainer::from_strs(&["State.Invulnerable"]),
            ))
            .with_filter(TargetingFilter::HealthRatioBounds {
                min_ratio: 0.1,
                max_ratio: 0.8,
            })
            .with_filter(TargetingFilter::LineOfSightCallback)
            .with_filter(TargetingFilter::MaxTargetCap(1))
            .with_sort(TargetingSortRule::LowestHealthFirst);

        let result = pipeline.execute_with_los(
            &origin,
            &[blocked, low_hp, mid_hp, occluded_los, ally],
            |_, c| c.entity_id != 23,
        );

        assert_eq!(result.targets.len(), 1);
        assert_eq!(result.targets[0].entity_id, 21);
        assert_eq!(result.truncated_by_cap, 1);
    }

    #[test]
    fn targeting_sort_highest_threat_and_farthest_distance() {
        let origin = test_origin([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let candidates = vec![
            test_candidate(30, [0.0, 0.0, 2.0], Some(2), 100.0, 100.0, 5.0),
            test_candidate(31, [0.0, 0.0, 9.0], Some(2), 100.0, 100.0, 20.0),
            test_candidate(32, [0.0, 0.0, 5.0], Some(2), 100.0, 100.0, 40.0),
        ];

        let by_threat = TargetingPresetPipeline::new("threat")
            .with_shape(TargetingShape::SphereAoe { radius: 15.0 })
            .with_sort(TargetingSortRule::HighestThreatFirst)
            .execute(&origin, &candidates);
        assert_eq!(
            by_threat
                .targets
                .iter()
                .map(|t| t.entity_id)
                .collect::<Vec<_>>(),
            vec![32, 31, 30]
        );

        let by_farthest = TargetingPresetPipeline::new("farthest")
            .with_shape(TargetingShape::SphereAoe { radius: 15.0 })
            .with_sort(TargetingSortRule::FarthestDistance)
            .execute(&origin, &candidates);
        assert_eq!(
            by_farthest
                .targets
                .iter()
                .map(|t| t.entity_id)
                .collect::<Vec<_>>(),
            vec![31, 32, 30]
        );
    }

    #[test]
    fn interaction_priority_scores_revive_and_aim_over_chest_and_door() {
        let arb = InteractionArbitrator::default();
        let instigator = InteractionInstigatorState {
            position: [0.0, 0.0, 0.0],
            aim_direction: [0.0, 0.0, 1.0],
            active_tags: GameplayTagContainer::new(),
            interact_held: false,
            interact_just_pressed: false,
        };
        let candidates = vec![
            InteractableCandidate {
                target_id: 100,
                kind: InteractableKind::Door,
                label: "Open Door".into(),
                position: [0.0, 0.0, 1.2],
                priority_tier: 1,
                ..InteractableCandidate::default()
            },
            InteractableCandidate {
                target_id: 101,
                kind: InteractableKind::LootChest,
                label: "Loot Chest".into(),
                position: [0.2, 0.0, 1.4],
                priority_tier: 2,
                ..InteractableCandidate::default()
            },
            InteractableCandidate {
                target_id: 102,
                kind: InteractableKind::ReviveAlly,
                label: "Revive Ally".into(),
                position: [-0.3, 0.0, 1.8],
                priority_tier: 10,
                mode: InteractionMode::HoldDuration { seconds: 2.0 },
                ..InteractableCandidate::default()
            },
        ];

        let (best_id, _) = arb.select_best_candidate(&instigator, &candidates).unwrap();
        assert_eq!(best_id, 102);

        // Same-tier tie: camera center-ray alignment beats slightly closer off-axis candidate.
        let same_tier = vec![
            InteractableCandidate {
                target_id: 201,
                kind: InteractableKind::VehicleSeat,
                label: "Driver Seat".into(),
                position: [0.0, 0.0, 1.6], // aim_dot = 1.0
                priority_tier: 5,
                ..InteractableCandidate::default()
            },
            InteractableCandidate {
                target_id: 202,
                kind: InteractableKind::ZipLine,
                label: "Zip-Line".into(),
                position: [1.0, 0.0, 1.0], // aim_dot = 0.707, dist = 1.414
                priority_tier: 5,
                ..InteractableCandidate::default()
            },
        ];
        let (aim_winner, _) = arb.select_best_candidate(&instigator, &same_tier).unwrap();
        assert_eq!(aim_winner, 201);
    }

    #[test]
    fn interaction_hold_duration_locks_emits_progress_and_completes() {
        let mut arb = InteractionArbitrator::default();
        let chest = InteractableCandidate {
            target_id: 300,
            kind: InteractableKind::LootChest,
            label: "Unlock Vault".into(),
            position: [0.0, 0.0, 1.5],
            interaction_radius: 2.5,
            tether_break_radius: 3.5,
            mode: InteractionMode::HoldDuration { seconds: 1.0 },
            ..InteractableCandidate::default()
        };
        let decoy = InteractableCandidate {
            target_id: 301,
            kind: InteractableKind::Door,
            label: "Door".into(),
            position: [0.0, 0.0, 1.0],
            priority_tier: 99,
            ..InteractableCandidate::default()
        };

        // Start holding chest on tick 0 (decoy absent so chest is focused and locked).
        let start = arb.tick(
            0.25,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: true,
                interact_just_pressed: true,
            },
            std::slice::from_ref(&chest),
        );
        assert_eq!(start.active_target, Some(300));
        assert!((start.progress - 0.25).abs() < 1e-5);
        assert!(
            start
                .events
                .contains(&InteractionEvent::Started { target_id: 300 })
        );

        // Even if a higher-tier decoy appears while holding, lock stays pinned to target 300!
        let mid = arb.tick(
            0.5,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: true,
                interact_just_pressed: false,
            },
            &[chest.clone(), decoy.clone()],
        );
        assert_eq!(mid.active_target, Some(300));
        assert!((mid.progress - 0.75).abs() < 1e-5);

        let done = arb.tick(
            0.25,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: true,
                interact_just_pressed: false,
            },
            &[chest, decoy],
        );
        assert_eq!(done.active_target, None);
        assert!(
            done.events
                .contains(&InteractionEvent::Completed { target_id: 300 })
        );
    }

    #[test]
    fn interaction_hold_cancels_on_tether_break_blocker_tag_and_release() {
        let mut arb = InteractionArbitrator::default();
        let revive = InteractableCandidate {
            target_id: 400,
            kind: InteractableKind::ReviveAlly,
            label: "Revive".into(),
            position: [0.0, 0.0, 1.5],
            interaction_radius: 2.0,
            tether_break_radius: 2.5,
            mode: InteractionMode::HoldDuration { seconds: 2.0 },
            blocked_tags: GameplayTagContainer::from_strs(&["State.Stunned"]),
            ..InteractableCandidate::default()
        };

        let start_in = InteractionInstigatorState {
            position: [0.0, 0.0, 0.0],
            aim_direction: [0.0, 0.0, 1.0],
            active_tags: GameplayTagContainer::new(),
            interact_held: true,
            interact_just_pressed: true,
        };

        // Case 1: Tether break.
        arb.tick(0.2, &start_in, std::slice::from_ref(&revive));
        let tether_out = arb.tick(
            0.1,
            &InteractionInstigatorState {
                position: [0.0, 0.0, -2.0], // dist = 3.5 > tether 2.5
                interact_held: true,
                interact_just_pressed: false,
                ..start_in.clone()
            },
            std::slice::from_ref(&revive),
        );
        assert_eq!(tether_out.active_target, None);
        assert!(tether_out.events.contains(&InteractionEvent::Cancelled {
            target_id: 400,
            reason: InteractionCancelReason::TetherRangeBroken,
        }));

        // Case 2: Blocker tag activation (hierarchical match `State.Stunned.Shock`).
        arb.tick(0.2, &start_in, std::slice::from_ref(&revive));
        let stun_out = arb.tick(
            0.1,
            &InteractionInstigatorState {
                active_tags: GameplayTagContainer::from_strs(&["State.Stunned.Shock"]),
                interact_held: true,
                interact_just_pressed: false,
                ..start_in.clone()
            },
            std::slice::from_ref(&revive),
        );
        assert!(stun_out.events.contains(&InteractionEvent::Cancelled {
            target_id: 400,
            reason: InteractionCancelReason::BlockerTagActivated(GameplayTag::new("State.Stunned")),
        }));

        // Case 3: Input release.
        arb.tick(0.2, &start_in, std::slice::from_ref(&revive));
        let rel_out = arb.tick(
            0.1,
            &InteractionInstigatorState {
                interact_held: false,
                interact_just_pressed: false,
                ..start_in
            },
            &[revive],
        );
        assert!(rel_out.events.contains(&InteractionEvent::Cancelled {
            target_id: 400,
            reason: InteractionCancelReason::ReleasedInput,
        }));
    }

    #[test]
    fn interaction_repeated_mash_progress_decay_and_completion() {
        let mut arb = InteractionArbitrator::default();
        let door = InteractableCandidate {
            target_id: 500,
            kind: InteractableKind::Door,
            label: "Pry Blast Door".into(),
            position: [0.0, 0.0, 1.0],
            mode: InteractionMode::RepeatedMash {
                required_presses: 4,
                decay_per_sec: 1.0,
            },
            ..InteractableCandidate::default()
        };

        // Press 1 -> 1.0 / 4 = 0.25.
        let r1 = arb.tick(
            0.0,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: false,
                interact_just_pressed: true,
            },
            std::slice::from_ref(&door),
        );
        assert!((r1.progress - 0.25).abs() < 1e-5);

        // Wait 0.5s with no press: decays by 0.5 -> 0.5 / 4 = 0.125.
        let r2 = arb.tick(
            0.5,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: false,
                interact_just_pressed: false,
            },
            std::slice::from_ref(&door),
        );
        assert!((r2.progress - 0.125).abs() < 1e-5);

        // Rapid mash 4 times with small dt to exceed 4.0 accumulated presses.
        let mut completed = false;
        for _ in 0..4 {
            let res = arb.tick(
                0.05,
                &InteractionInstigatorState {
                    position: [0.0, 0.0, 0.0],
                    aim_direction: [0.0, 0.0, 1.0],
                    active_tags: GameplayTagContainer::new(),
                    interact_held: false,
                    interact_just_pressed: true,
                },
                std::slice::from_ref(&door),
            );
            if res
                .events
                .contains(&InteractionEvent::Completed { target_id: 500 })
            {
                completed = true;
            }
        }
        assert!(completed);
        assert_eq!(arb.active_lock, None);
    }

    fn make_tx_asc() -> AbilitySystemComponent {
        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 200.0);
        attrs.define("Mana", 100.0, 0.0, 100.0);
        attrs.define("Stamina", 50.0, 0.0, 100.0);
        let mut asc = AbilitySystemComponent::new(attrs);
        asc.loose_tags.insert(GameplayTag::new("State.Alive"));
        asc.grant_ability(GameplayAbilitySpec {
            id: "blink".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Blink"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 30,
            cooldown_tags: GameplayTagContainer::from_strs(&["Cooldown.Mobility"]),
            costs: vec![ResourceCost {
                attribute: "Mana".into(),
                amount: 20.0,
            }],
            frame_data: AbilityFrameData {
                startup_ticks: 1,
                active_ticks: 2,
                recovery_ticks: 4,
                iframe_window: None,
                cancel_after_tick: None,
                hitstop_ticks: 0,
            },
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });
        asc
    }

    #[test]
    fn autortfm_abort_restores_bit_exact_asc_state_and_runs_lifo_abort_hooks() {
        let mut asc = make_tx_asc();
        let mut log = RtfmTransactionLog::new();
        log.set_pool("Ammo", 12.0);
        let pre_snapshot = asc.clone();
        let hooks = Rc::new(RefCell::new(Vec::<&'static str>::new()));

        let hooks_c = hooks.clone();
        let hooks_a1 = hooks.clone();
        let hooks_a2 = hooks.clone();

        let report: TransactionReport<(), &'static str> =
            transact_ability_with_log(&mut asc, &mut log, |tx| {
                tx.on_commit(move || hooks_c.borrow_mut().push("commit_should_not_run"));
                tx.on_abort(move || hooks_a1.borrow_mut().push("abort_1"));
                tx.on_abort(move || hooks_a2.borrow_mut().push("abort_2"));

                tx.spend_resource("Mana", 40.0).unwrap();
                tx.try_activate("blink").unwrap();
                tx.adjust_pool("Ammo", -3.0);
                tx.grant_tag("State.SpeculativeBuff");
                tx.remove_tag(&GameplayTag::new("State.Alive"));
                tx.set_cooldown("meteor", 45);
                tx.set_tag_cooldown(GameplayTag::new("Cooldown.Spell"), 45);
                tx.apply_effect(GameplayEffect {
                    id: "haste".into(),
                    duration: EffectDuration::Duration { ticks: 60 },
                    period_ticks: None,
                    modifiers: vec![],
                    granted_tags: GameplayTagContainer::from_strs(&["Status.Haste"]),
                    max_stacks: 1,
                });

                // Downstream precondition fails after all intermediate writes!
                TransactionOutcome::Abort("downstream_los_failed")
            });

        assert_eq!(report.status, TransactionStatus::AbortedByRequest);
        assert_eq!(report.outcome, Err("downstream_los_failed"));
        assert!(report.undo_records_logged > 0);
        assert_eq!(report.undo_records_reverted, report.undo_records_logged);
        assert_eq!(asc, pre_snapshot);
        assert_eq!(log.pool("Ammo"), Some(12.0));
        assert_eq!(*hooks.borrow(), vec!["abort_2", "abort_1"]);
    }

    #[test]
    fn autortfm_commit_persists_all_writes_and_runs_fifo_commit_hooks() {
        let mut asc = make_tx_asc();
        let hooks = Rc::new(RefCell::new(Vec::<&'static str>::new()));
        let h1 = hooks.clone();
        let h2 = hooks.clone();
        let ha = hooks.clone();

        let report: TransactionReport<u32, AbilityError> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.on_commit(move || h1.borrow_mut().push("commit_1"));
                tx.on_commit(move || h2.borrow_mut().push("commit_2"));
                tx.on_abort(move || ha.borrow_mut().push("abort_should_not_run"));

                if let Err(e) = tx.spend_resource("Mana", 25.0) {
                    return TransactionOutcome::Abort(e);
                }
                tx.grant_tag("State.Overcharged");
                tx.set_cooldown("arc_bolt", 20);
                TransactionOutcome::Commit(42)
            });

        assert_eq!(report.status, TransactionStatus::Committed);
        assert_eq!(report.outcome, Ok(42));
        assert_eq!(report.undo_records_reverted, 0);
        assert!((asc.attributes.current("Mana").unwrap() - 75.0).abs() < 1e-9);
        assert!(
            asc.loose_tags
                .has_tag(&GameplayTag::new("State.Overcharged"))
        );
        assert_eq!(asc.cooldowns.get("arc_bolt").copied(), Some(20));
        assert_eq!(*hooks.borrow(), vec!["commit_1", "commit_2"]);
    }

    #[test]
    fn autortfm_nested_transactions_isolate_inner_abort_and_cascade_outer_abort() {
        // Part A: Inner abort preserves outer writes and restores pre-inner values.
        let mut asc = make_tx_asc();
        let report_a: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.spend_resource("Mana", 20.0).unwrap(); // Mana: 100 -> 80
                tx.grant_tag("State.Outer");

                let inner = tx.nested(|sub| {
                    sub.spend_resource("Mana", 30.0).unwrap(); // Mana: 80 -> 50
                    sub.grant_tag("State.InnerShouldRevert");
                    TransactionOutcome::<(), &'static str>::Abort("inner_failed")
                });
                assert_eq!(inner.status, TransactionStatus::AbortedByRequest);
                assert!((tx.asc().attributes.current("Mana").unwrap() - 80.0).abs() < 1e-9);
                assert!(
                    !tx.asc()
                        .loose_tags
                        .has_tag(&GameplayTag::new("State.InnerShouldRevert"))
                );

                TransactionOutcome::Commit(())
            });
        assert_eq!(report_a.status, TransactionStatus::Committed);
        assert!((asc.attributes.current("Mana").unwrap() - 80.0).abs() < 1e-9);
        assert!(asc.loose_tags.has_tag(&GameplayTag::new("State.Outer")));

        // Part B: Committed inner writes merge into outer and roll back if outer aborts.
        let before_b = asc.clone();
        let report_b: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.spend_resource("Mana", 10.0).unwrap(); // 80 -> 70
                let inner = tx.nested(|sub| {
                    sub.spend_resource("Mana", 25.0).unwrap(); // 70 -> 45
                    sub.grant_tag("State.CommittedInner");
                    TransactionOutcome::<(), &'static str>::Commit(())
                });
                assert_eq!(inner.status, TransactionStatus::Committed);
                TransactionOutcome::Abort("outer_aborted_later")
            });
        assert_eq!(report_b.status, TransactionStatus::AbortedByRequest);
        assert_eq!(asc, before_b);
    }

    #[test]
    fn autortfm_transact_attribute_modifiers_and_hit_set_deduplication() {
        let mut asc = make_tx_asc();
        let mut log = RtfmTransactionLog::new();
        let before = asc.clone();

        // Repeated writes to the same attribute only record one AttributeEntry in HitSet.
        let rep: TransactionReport<(), &'static str> =
            transact_ability_with_log(&mut asc, &mut log, |tx| {
                tx.spend_resource("Mana", 10.0).unwrap();
                tx.spend_resource("Mana", 10.0).unwrap();
                tx.spend_resource("Mana", 10.0).unwrap();
                TransactionOutcome::Abort("revert_multi_spend")
            });
        assert_eq!(asc, before);
        assert_eq!(rep.undo_records_logged, 1);
        assert_eq!(log.last_reverted_count, 1);

        // Blocked tag prevents transactional attribute batch.
        asc.loose_tags.insert(GameplayTag::new("State.Silenced"));
        let res = transact_attribute_modifiers(
            &mut asc,
            &GameplayTagContainer::new(),
            &GameplayTagContainer::from_strs(&["State.Silenced"]),
            &[AttributeModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: -20.0,
            }],
        );
        assert_eq!(res.status, TransactionStatus::AbortedByRequest);
        assert!((asc.attributes.current("Mana").unwrap() - 100.0).abs() < 1e-9);
    }

    #[test]
    fn targeting_sphere_aoe_bounding_radius_and_not_occluded_mask() {
        let origin = test_origin([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let mut edge_overlap = test_candidate(60, [5.4, 0.0, 0.0], Some(2), 100.0, 100.0, 1.0);
        edge_overlap.bounding_radius = 0.5; // 5.4 - 0.5 <= 5.0 sphere radius

        let mut masked = test_candidate(61, [1.0, 0.0, 0.0], Some(2), 100.0, 100.0, 1.0);
        masked.occluded = true;

        let pipeline = TargetingPresetPipeline::new("sphere_unoccluded")
            .with_shape(TargetingShape::SphereAoe { radius: 5.0 })
            .with_filter(TargetingFilter::NotOccludedMask);

        let res = pipeline.execute(&origin, &[edge_overlap, masked]);
        assert_eq!(res.targets.len(), 1);
        assert_eq!(res.targets[0].entity_id, 60);
        assert_eq!(res.filtered_out, 1);
    }

    #[test]
    fn interaction_instant_tap_required_tag_and_occlusion_gating() {
        let mut arb = InteractionArbitrator::default();
        let zipline = InteractableCandidate {
            target_id: 700,
            kind: InteractableKind::ZipLine,
            label: "Ride Zip-Line".into(),
            position: [0.0, 0.0, 1.5],
            mode: InteractionMode::InstantTap,
            required_tags: GameplayTagContainer::from_strs(&["Skill.Grapple"]),
            requires_line_of_sight: true,
            ..InteractableCandidate::default()
        };

        // Missing required tag -> not eligible.
        let r0 = arb.tick(
            0.016,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::new(),
                interact_held: false,
                interact_just_pressed: true,
            },
            std::slice::from_ref(&zipline),
        );
        assert_eq!(r0.focused_target, None);

        // Occluded -> not eligible even with tag.
        let mut occluded_zip = zipline.clone();
        occluded_zip.occluded = true;
        let r1 = arb.tick(
            0.016,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::from_strs(&["Skill.Grapple"]),
                interact_held: false,
                interact_just_pressed: true,
            },
            &[occluded_zip],
        );
        assert_eq!(r1.focused_target, None);

        // Clear LoS + required tag -> InstantTap completes immediately in one tick.
        let r2 = arb.tick(
            0.016,
            &InteractionInstigatorState {
                position: [0.0, 0.0, 0.0],
                aim_direction: [0.0, 0.0, 1.0],
                active_tags: GameplayTagContainer::from_strs(&["Skill.Grapple"]),
                interact_held: false,
                interact_just_pressed: true,
            },
            &[zipline],
        );
        assert_eq!(r2.focused_target, Some(700));
        assert_eq!(r2.active_target, None);
        assert!(
            r2.events
                .contains(&InteractionEvent::Completed { target_id: 700 })
        );
    }

    #[test]
    fn autortfm_abort_restores_transitive_max_attribute_chain() {
        let mut attrs = AttributeSet::new();
        attrs.define("Limit", 200.0, 0.0, 500.0);
        attrs.define("MaxHealth", 100.0, 0.0, 500.0);
        attrs.define("Health", 80.0, 0.0, 500.0);
        attrs.bind_max_attribute_with_scaling("MaxHealth", "Limit", true);
        attrs.bind_max_attribute_with_scaling("Health", "MaxHealth", true);

        // Also test non-scaling clamp chain: Cap -> ShieldMax -> Shield.
        attrs.define("Cap", 100.0, 0.0, 500.0);
        attrs.define("ShieldMax", 90.0, 0.0, 500.0);
        attrs.define("Shield", 85.0, 0.0, 500.0);
        attrs.bind_max_attribute_with_scaling("ShieldMax", "Cap", false);
        attrs.bind_max_attribute_with_scaling("Shield", "ShieldMax", false);

        let mut asc = AbilitySystemComponent::new(attrs);
        asc.recalculate_attributes();
        let pre_snapshot = asc.clone();

        // Outer abort on 3-hop proportional-scaling chain Limit -> MaxHealth -> Health.
        let report: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.modify_attribute("Limit", ModifierOp::Override, 50.0)
                    .unwrap();
                // Verify mutation actually propagated 2 hops down into Health during the tx.
                assert!((tx.asc().attributes.current("MaxHealth").unwrap() - 25.0).abs() < 1e-9);
                assert!((tx.asc().attributes.current("Health").unwrap() - 20.0).abs() < 1e-9);
                assert!((tx.asc().attributes.base("Health").unwrap() - 20.0).abs() < 1e-9);
                TransactionOutcome::Abort("rollback_3_hop")
            });

        assert_eq!(report.status, TransactionStatus::AbortedByRequest);
        assert_eq!(report.undo_records_logged, 3);
        assert_eq!(report.undo_records_reverted, 3);
        assert_eq!(asc, pre_snapshot);
        assert!((asc.attributes.base("Health").unwrap() - 80.0).abs() < 1e-9);
        assert!((asc.attributes.current("Health").unwrap() - 80.0).abs() < 1e-9);

        // Outer abort on 3-hop clamping chain Cap -> ShieldMax -> Shield (dropped to 0 then reverted).
        let report_clamp: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.modify_attribute("Cap", ModifierOp::Override, 0.0)
                    .unwrap();
                assert!(tx.asc().attributes.current("Shield").unwrap().abs() < 1e-9);
                assert!(tx.asc().attributes.base("Shield").unwrap().abs() < 1e-9);
                TransactionOutcome::Abort("rollback_clamp_3_hop")
            });

        assert_eq!(report_clamp.undo_records_logged, 3);
        assert_eq!(asc, pre_snapshot);
        assert!((asc.attributes.base("Shield").unwrap() - 85.0).abs() < 1e-9);

        // Nested abort on 3-hop chain keeps outer changes and restores inner pre-state.
        let nested_report: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.modify_attribute("Limit", ModifierOp::Override, 100.0)
                    .unwrap();
                assert!((tx.asc().attributes.current("Health").unwrap() - 40.0).abs() < 1e-9);
                let inner = tx.nested(|sub| {
                    sub.modify_attribute("Limit", ModifierOp::Override, 0.0)
                        .unwrap();
                    assert!(sub.asc().attributes.current("Health").unwrap().abs() < 1e-9);
                    TransactionOutcome::<(), &'static str>::Abort("inner_abort")
                });
                assert_eq!(inner.status, TransactionStatus::AbortedByRequest);
                assert_eq!(inner.undo_records_logged, 3);
                assert!((tx.asc().attributes.current("Health").unwrap() - 40.0).abs() < 1e-9);
                TransactionOutcome::Commit(())
            });
        assert_eq!(nested_report.status, TransactionStatus::Committed);
        assert!((asc.attributes.current("Health").unwrap() - 40.0).abs() < 1e-9);
    }

    #[test]
    fn autortfm_abort_handles_cyclic_max_attribute_graph_without_looping() {
        let mut attrs = AttributeSet::new();
        attrs.define("A", 100.0, 0.0, 200.0);
        attrs.define("B", 80.0, 0.0, 200.0);
        attrs.bind_max_attribute_with_scaling("A", "B", false);
        attrs.bind_max_attribute_with_scaling("B", "A", false);

        // Also test a 3-node cycle X -> Y -> Z -> X.
        attrs.define("X", 90.0, 0.0, 200.0);
        attrs.define("Y", 70.0, 0.0, 200.0);
        attrs.define("Z", 60.0, 0.0, 200.0);
        attrs.bind_max_attribute_with_scaling("Y", "X", false);
        attrs.bind_max_attribute_with_scaling("Z", "Y", false);
        attrs.bind_max_attribute_with_scaling("X", "Z", false);

        let mut asc = AbilitySystemComponent::new(attrs);
        asc.recalculate_attributes();
        let pre_snapshot = asc.clone();

        let report_2: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.modify_attribute("A", ModifierOp::Override, 20.0)
                    .unwrap();
                assert!((tx.asc().attributes.current("B").unwrap() - 20.0).abs() < 1e-9);
                TransactionOutcome::Abort("abort_2_cycle")
            });
        assert_eq!(report_2.status, TransactionStatus::AbortedByRequest);
        assert_eq!(report_2.undo_records_logged, 2);
        assert_eq!(report_2.undo_records_reverted, 2);
        assert_eq!(asc, pre_snapshot);

        let report_3: TransactionReport<(), &'static str> =
            transact_ability_mutation(&mut asc, |tx| {
                tx.modify_attribute("X", ModifierOp::Override, 10.0)
                    .unwrap();
                assert!((tx.asc().attributes.current("Y").unwrap() - 10.0).abs() < 1e-9);
                assert!((tx.asc().attributes.current("Z").unwrap() - 10.0).abs() < 1e-9);
                TransactionOutcome::Abort("abort_3_cycle")
            });
        assert_eq!(report_3.status, TransactionStatus::AbortedByRequest);
        assert_eq!(report_3.undo_records_logged, 3);
        assert_eq!(report_3.undo_records_reverted, 3);
        assert_eq!(asc, pre_snapshot);
    }
}
