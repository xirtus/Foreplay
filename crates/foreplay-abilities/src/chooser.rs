//! Clean-room UE 5.9 `ChooserTable` Data-Driven Context Selector (`ChooserContext`,
//! `ChooserColumnFilter`, `ChooserRow`, `ChooserResult`, `ChooserTable`).
//!
//! Designed for deterministic, rollback-safe animation/ability/database selection driven
//! by [`AbilitySystemComponent::effective_tags`] alongside locomotion floats, bool flags,
//! and enum parameters. Hot-path [`ChooserTable::evaluate_best`] performs zero heap
//! allocations.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{AbilitySystemComponent, GameplayTag, GameplayTagContainer};

/// Runtime evaluation context passed into a [`ChooserTable`].
///
/// Mirrors UE 5.9 `FChooserEvaluationContext`, combining GAS effective tags with
/// canonical locomotion/combat parameters (`speed`, `angle_deg`, `slope_deg`, `water_depth`),
/// boolean flags, and enum strings (`stance`, `weapon_family`, `surface`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ChooserContext {
    /// Active gameplay tags (typically populated via [`AbilitySystemComponent::effective_tags`]).
    #[serde(default)]
    pub tags: GameplayTagContainer,
    /// Horizontal/total movement speed (e.g. meters/second).
    #[serde(default)]
    pub speed: f32,
    /// Relative movement/facing angle in degrees (typically `[-180.0, 180.0]` or `[0.0, 360.0]`).
    #[serde(default)]
    pub angle_deg: f32,
    /// Ground slope angle in degrees.
    #[serde(default)]
    pub slope_deg: f32,
    /// Current water immersion depth (meters).
    #[serde(default)]
    pub water_depth: f32,
    /// Current stance identifier (e.g., `"Standing"`, `"Crouching"`, `"Prone"`, `"Punisher"`).
    #[serde(default)]
    pub stance: Option<String>,
    /// Equipped weapon family identifier (e.g., `"Unarmed"`, `"Rifle"`, `"Greatsword"`).
    #[serde(default)]
    pub weapon_family: Option<String>,
    /// Ground/contact surface identifier (e.g., `"Concrete"`, `"Mud"`, `"Water"`).
    #[serde(default)]
    pub surface: Option<String>,
    /// Additional named float parameters beyond the canonical locomotion fields.
    #[serde(default)]
    pub custom_floats: BTreeMap<String, f32>,
    /// Named boolean context flags (unset keys default to `false`).
    #[serde(default)]
    pub bool_flags: BTreeMap<String, bool>,
    /// Additional named enum string parameters beyond `stance`, `weapon_family`, and `surface`.
    #[serde(default)]
    pub custom_enums: BTreeMap<String, String>,
}

impl ChooserContext {
    /// Creates an empty [`ChooserContext`] with default zeroed locomotion floats.
    pub fn new() -> Self {
        Self::default()
    }

    /// Seeds a [`ChooserContext`] directly from an [`AbilitySystemComponent`]'s
    /// [`AbilitySystemComponent::effective_tags`].
    pub fn from_asc(asc: &AbilitySystemComponent) -> Self {
        Self {
            tags: asc.effective_tags(),
            ..Self::default()
        }
    }

    /// Replaces the active tag container.
    pub fn with_tags(mut self, tags: GameplayTagContainer) -> Self {
        self.tags = tags;
        self
    }

    /// Inserts an active gameplay tag.
    pub fn with_tag(mut self, tag: impl Into<GameplayTag>) -> Self {
        self.tags.insert(tag.into());
        self
    }

    /// Sets a float parameter by key (`"speed"`, `"angle_deg"`, `"slope_deg"`, `"water_depth"`,
    /// or any custom float key) without allocating for canonical keys.
    pub fn set_float(&mut self, key: impl AsRef<str> + Into<String>, value: f32) {
        match key.as_ref() {
            "speed" => self.speed = value,
            "angle_deg" => self.angle_deg = value,
            "slope_deg" => self.slope_deg = value,
            "water_depth" => self.water_depth = value,
            _ => {
                self.custom_floats.insert(key.into(), value);
            }
        }
    }

    /// Builder-style helper for [`Self::set_float`].
    pub fn with_float(mut self, key: impl AsRef<str> + Into<String>, value: f32) -> Self {
        self.set_float(key, value);
        self
    }

    /// Reads a float parameter by key with zero heap allocations.
    pub fn float_param(&self, key: &str) -> Option<f32> {
        match key {
            "speed" => Some(self.speed),
            "angle_deg" => Some(self.angle_deg),
            "slope_deg" => Some(self.slope_deg),
            "water_depth" => Some(self.water_depth),
            _ => self.custom_floats.get(key).copied(),
        }
    }

    /// Sets a boolean flag by key.
    pub fn set_bool(&mut self, key: impl Into<String>, value: bool) {
        self.bool_flags.insert(key.into(), value);
    }

    /// Builder-style helper for [`Self::set_bool`].
    pub fn with_bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.set_bool(key, value);
        self
    }

    /// Reads a boolean flag by key (unset flags default to `false`) with zero heap allocations.
    pub fn bool_flag(&self, key: &str) -> bool {
        self.bool_flags.get(key).copied().unwrap_or(false)
    }

    /// Sets an enum string parameter by key (`"stance"`, `"weapon_family"`, `"surface"`,
    /// or any custom enum key).
    pub fn set_enum(&mut self, key: impl AsRef<str> + Into<String>, value: impl Into<String>) {
        let val = value.into();
        match key.as_ref() {
            "stance" => self.stance = Some(val),
            "weapon_family" => self.weapon_family = Some(val),
            "surface" => self.surface = Some(val),
            _ => {
                self.custom_enums.insert(key.into(), val);
            }
        }
    }

    /// Builder-style helper for [`Self::set_enum`].
    pub fn with_enum(
        mut self,
        key: impl AsRef<str> + Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.set_enum(key, value);
        self
    }

    /// Reads an enum string parameter by key with zero heap allocations.
    pub fn enum_param(&self, key: &str) -> Option<&str> {
        match key {
            "stance" => self.stance.as_deref(),
            "weapon_family" => self.weapon_family.as_deref(),
            "surface" => self.surface.as_deref(),
            _ => self.custom_enums.get(key).map(String::as_str),
        }
    }

    /// Convenience builder to set `stance`.
    pub fn with_stance(mut self, stance: impl Into<String>) -> Self {
        self.stance = Some(stance.into());
        self
    }

    /// Convenience builder to set `weapon_family`.
    pub fn with_weapon_family(mut self, weapon_family: impl Into<String>) -> Self {
        self.weapon_family = Some(weapon_family.into());
        self
    }

    /// Convenience builder to set `surface`.
    pub fn with_surface(mut self, surface: impl Into<String>) -> Self {
        self.surface = Some(surface.into());
        self
    }
}

/// Column predicate evaluated against a [`ChooserContext`].
///
/// Mirrors UE 5.9 `FChooserColumnBase` implementations (`FGameplayTagColumn`,
/// `FFloatRangeColumn`, `FBoolColumn`, `FEnumColumn` / `FMultiEnumColumn`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChooserColumnFilter {
    /// Context must contain all tags in this container (hierarchical match).
    RequiredTags(GameplayTagContainer),
    /// Context must NOT contain any tag matching this container (hierarchical veto).
    BlockedTags(GameplayTagContainer),
    /// Named float parameter must be finite and within `[min, max]`.
    ///
    /// If `min > max`, evaluates as a wrap-around sector `(val >= min || val <= max)`
    /// (matching UE 5.9 `FFloatRangeColumn::bWrapInput` for angles like `135.0..=-135.0`).
    FloatRange { key: String, min: f32, max: f32 },
    /// Named boolean flag must equal `expected`.
    BoolEquals { key: String, expected: bool },
    /// Named enum string must be present and equal to one of `allowed`.
    EnumOneOf { key: String, allowed: Vec<String> },
}

impl ChooserColumnFilter {
    /// Constructs a [`Self::RequiredTags`] filter from raw tag strings.
    pub fn required_tags(tags: &[&str]) -> Self {
        Self::RequiredTags(GameplayTagContainer::from_strs(tags))
    }

    /// Constructs a [`Self::BlockedTags`] filter from raw tag strings.
    pub fn blocked_tags(tags: &[&str]) -> Self {
        Self::BlockedTags(GameplayTagContainer::from_strs(tags))
    }

    /// Constructs a [`Self::FloatRange`] filter.
    pub fn float_range(key: impl Into<String>, min: f32, max: f32) -> Self {
        Self::FloatRange {
            key: key.into(),
            min,
            max,
        }
    }

    /// Constructs a [`Self::BoolEquals`] filter.
    pub fn bool_equals(key: impl Into<String>, expected: bool) -> Self {
        Self::BoolEquals {
            key: key.into(),
            expected,
        }
    }

    /// Constructs a [`Self::EnumOneOf`] filter.
    pub fn enum_one_of(key: impl Into<String>, allowed: &[&str]) -> Self {
        Self::EnumOneOf {
            key: key.into(),
            allowed: allowed.iter().map(|&s| s.to_string()).collect(),
        }
    }

    /// Evaluates this filter against `ctx` with zero heap allocations.
    pub fn matches(&self, ctx: &ChooserContext) -> bool {
        match self {
            Self::RequiredTags(required) => ctx.tags.has_all(required),
            Self::BlockedTags(blocked) => !ctx.tags.has_any(blocked),
            Self::FloatRange { key, min, max } => ctx.float_param(key).is_some_and(|v| {
                v.is_finite()
                    && if *min <= *max {
                        v >= *min && v <= *max
                    } else {
                        // Wrap-around angular sector (e.g., 135° .. -135°).
                        v >= *min || v <= *max
                    }
            }),
            Self::BoolEquals { key, expected } => ctx.bool_flag(key) == *expected,
            Self::EnumOneOf { key, allowed } => ctx
                .enum_param(key)
                .is_some_and(|val| allowed.iter().any(|candidate| candidate == val)),
        }
    }
}

/// Result payload stored in a [`ChooserRow`] or [`ChooserTable::fallback`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ChooserResult<T> {
    /// Direct leaf asset, ability ID, animation clip, or database reference.
    Value(T),
    /// Nested sub-chooser evaluated recursively with the same [`ChooserContext`].
    Nested(ChooserTable<T>),
}

impl<T> ChooserResult<T> {
    /// Evaluates this result against `ctx` with zero heap allocations.
    pub fn evaluate_best(&self, ctx: &ChooserContext) -> Option<&T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Nested(sub_table) => sub_table.evaluate_best(ctx),
        }
    }

    fn evaluate_all_matching_into<'a>(&'a self, ctx: &ChooserContext, out: &mut Vec<&'a T>) {
        match self {
            Self::Value(value) => out.push(value),
            Self::Nested(sub_table) => sub_table.evaluate_all_matching_into(ctx, out),
        }
    }
}

fn default_none<U>() -> Option<U> {
    None
}

fn default_enabled() -> bool {
    true
}

fn default_weight() -> f32 {
    1.0
}

/// Single decision row in a [`ChooserTable`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChooserRow<T> {
    pub id: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub filters: Vec<ChooserColumnFilter>,
    /// Primary ordering rank (higher priority wins).
    #[serde(default)]
    pub priority: i32,
    /// Secondary score weight used to break equal-`priority` ties (higher wins).
    #[serde(default = "default_weight")]
    pub weight: f32,
    pub result: ChooserResult<T>,
}

impl<T> ChooserRow<T> {
    /// Creates an enabled row with default priority (`0`) and weight (`1.0`).
    pub fn new(id: impl Into<String>, result: ChooserResult<T>) -> Self {
        Self {
            id: id.into(),
            enabled: true,
            filters: Vec::new(),
            priority: 0,
            weight: 1.0,
            result,
        }
    }

    /// Creates an enabled leaf row returning `value`.
    pub fn leaf(id: impl Into<String>, value: T) -> Self {
        Self::new(id, ChooserResult::Value(value))
    }

    /// Creates an enabled row delegating to a nested [`ChooserTable`].
    pub fn nested(id: impl Into<String>, table: ChooserTable<T>) -> Self {
        Self::new(id, ChooserResult::Nested(table))
    }

    /// Appends a single column filter.
    pub fn with_filter(mut self, filter: ChooserColumnFilter) -> Self {
        self.filters.push(filter);
        self
    }

    /// Appends multiple column filters.
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = ChooserColumnFilter>) -> Self {
        self.filters.extend(filters);
        self
    }

    /// Sets the row priority (higher wins).
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Sets the row score weight (higher breaks equal-priority ties).
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Enables or disables this row without removing it from the table.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Returns `true` if this row is enabled and passes all column filters with zero heap allocations.
    pub fn matches(&self, ctx: &ChooserContext) -> bool {
        self.enabled && self.filters.iter().all(|filter| filter.matches(ctx))
    }
}

/// Deterministic total order rank for row selection:
/// `(priority desc, weight desc, row_index asc)`.
#[derive(Clone, Copy, Debug)]
struct RowRank {
    priority: i32,
    weight: f32,
    index: usize,
}

impl RowRank {
    fn from_row<T>(index: usize, row: &ChooserRow<T>) -> Self {
        let weight = if row.weight.is_nan() {
            f32::NEG_INFINITY
        } else if row.weight == 0.0 {
            // Canonicalize -0.0 and +0.0 so sign of zero never affects total ordering.
            0.0
        } else {
            row.weight
        };
        Self {
            priority: row.priority,
            weight,
            index,
        }
    }

    fn cmp_rank(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.weight.total_cmp(&other.weight))
            .then_with(|| other.index.cmp(&self.index))
    }
}

/// Data-driven multi-column selector table (clean-room adaptation of UE 5.9 `UChooserTable`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChooserTable<T> {
    pub id: String,
    #[serde(default = "Vec::new")]
    pub rows: Vec<ChooserRow<T>>,
    #[serde(default = "default_none")]
    pub fallback: Option<Box<ChooserResult<T>>>,
}

impl<T> Default for ChooserTable<T> {
    fn default() -> Self {
        Self {
            id: String::new(),
            rows: Vec::new(),
            fallback: None,
        }
    }
}

impl<T> ChooserTable<T> {
    /// Creates an empty [`ChooserTable`] with the given identifier.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            rows: Vec::new(),
            fallback: None,
        }
    }

    /// Appends a row to the table.
    pub fn add_row(&mut self, row: ChooserRow<T>) {
        self.rows.push(row);
    }

    /// Builder-style helper to append a row.
    pub fn with_row(mut self, row: ChooserRow<T>) -> Self {
        self.rows.push(row);
        self
    }

    /// Builder-style helper to append multiple rows.
    pub fn with_rows(mut self, rows: impl IntoIterator<Item = ChooserRow<T>>) -> Self {
        self.rows.extend(rows);
        self
    }

    /// Sets the fallback result used when no row matches (or all matching nested sub-choosers fail).
    pub fn with_fallback(mut self, fallback: ChooserResult<T>) -> Self {
        self.fallback = Some(Box::new(fallback));
        self
    }

    /// Convenience builder setting a direct leaf [`ChooserResult::Value`] fallback.
    pub fn with_fallback_value(self, value: T) -> Self {
        self.with_fallback(ChooserResult::Value(value))
    }

    /// Evaluates the table and returns the highest-ranked matching result with **zero heap allocations**.
    ///
    /// Ordering is strictly deterministic: highest `priority`, then highest `weight`, then
    /// earliest declaration index. If a winning row points to a [`ChooserResult::Nested`] table
    /// that produces `None`, evaluation continues to the next-best matching row before falling
    /// back to [`Self::fallback`].
    pub fn evaluate_best(&self, ctx: &ChooserContext) -> Option<&T> {
        let mut upper_bound: Option<RowRank> = None;

        loop {
            let mut best_candidate: Option<(RowRank, &ChooserRow<T>)> = None;

            for (idx, row) in self.rows.iter().enumerate() {
                if !row.enabled {
                    continue;
                }
                let rank = RowRank::from_row(idx, row);
                if upper_bound.is_some_and(|ub| rank.cmp_rank(&ub) != Ordering::Less) {
                    continue;
                }
                if best_candidate
                    .as_ref()
                    .is_some_and(|(best_rank, _)| rank.cmp_rank(best_rank) != Ordering::Greater)
                {
                    continue;
                }
                if row.matches(ctx) {
                    best_candidate = Some((rank, row));
                }
            }

            let Some((rank, row)) = best_candidate else {
                break;
            };

            if let Some(value) = row.result.evaluate_best(ctx) {
                return Some(value);
            }

            // Nested chooser yielded nothing; continue scanning strictly lower-ranked rows.
            upper_bound = Some(rank);
        }

        self.fallback
            .as_deref()
            .and_then(|fb| fb.evaluate_best(ctx))
    }

    /// Evaluates the table and returns all matching results ordered from highest rank to lowest.
    ///
    /// Guarantees `evaluate_all_matching(ctx).first().copied() == evaluate_best(ctx)`.
    pub fn evaluate_all_matching(&self, ctx: &ChooserContext) -> Vec<&T> {
        let mut out = Vec::new();
        self.evaluate_all_matching_into(ctx, &mut out);
        out
    }

    fn evaluate_all_matching_into<'a>(&'a self, ctx: &ChooserContext, out: &mut Vec<&'a T>) {
        let start_len = out.len();
        let mut matching: Vec<(RowRank, &'a ChooserRow<T>)> = self
            .rows
            .iter()
            .enumerate()
            .filter(|(_, row)| row.matches(ctx))
            .map(|(idx, row)| (RowRank::from_row(idx, row), row))
            .collect();

        matching.sort_by(|(a, _), (b, _)| b.cmp_rank(a));

        for (_, row) in matching {
            row.result.evaluate_all_matching_into(ctx, out);
        }

        if out.len() == start_len
            && let Some(fb) = self.fallback.as_deref()
        {
            fb.evaluate_all_matching_into(ctx, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AbilityFrameData, AttributeSet, EffectDuration, GameplayAbilitySpec, GameplayEffect,
    };

    fn make_locomotion_table() -> ChooserTable<&'static str> {
        ChooserTable::new("LocomotionSelector")
            .with_row(
                ChooserRow::leaf("sprint_rifle", "Anim_Sprint_Rifle")
                    .with_priority(10)
                    .with_filter(ChooserColumnFilter::required_tags(&["State.Combat"]))
                    .with_filter(ChooserColumnFilter::blocked_tags(&[
                        "State.Debuff",
                        "State.Airborne",
                    ]))
                    .with_filter(ChooserColumnFilter::float_range("speed", 4.5, 10.0))
                    .with_filter(ChooserColumnFilter::enum_one_of(
                        "stance",
                        &["Standing", "CombatReady"],
                    ))
                    .with_filter(ChooserColumnFilter::enum_one_of(
                        "weapon_family",
                        &["Rifle", "Carbine"],
                    ))
                    .with_filter(ChooserColumnFilter::bool_equals("is_grounded", true)),
            )
            .with_row(
                ChooserRow::leaf("jog_standing", "Anim_Jog_Standing")
                    .with_priority(5)
                    .with_filter(ChooserColumnFilter::blocked_tags(&["State.Airborne"]))
                    .with_filter(ChooserColumnFilter::float_range("speed", 1.5, 5.5))
                    .with_filter(ChooserColumnFilter::enum_one_of("stance", &["Standing"]))
                    .with_filter(ChooserColumnFilter::bool_equals("is_grounded", true)),
            )
            .with_row(
                ChooserRow::leaf("crouch_walk", "Anim_Crouch_Walk")
                    .with_priority(5)
                    .with_filter(ChooserColumnFilter::float_range("speed", 0.5, 3.0))
                    .with_filter(ChooserColumnFilter::enum_one_of("stance", &["Crouching"])),
            )
            .with_fallback_value("Anim_Idle_Fallback")
    }

    #[test]
    fn multi_column_tag_speed_range_and_stance_selection() {
        let table = make_locomotion_table();

        // Populate context directly from AbilitySystemComponent::effective_tags().
        let mut asc = AbilitySystemComponent::new(AttributeSet::new());
        asc.apply_effect(GameplayEffect {
            id: "combat_aura".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![],
            granted_tags: GameplayTagContainer::from_strs(&["State.Combat.Engaged"]),
            max_stacks: 1,
        });

        let ctx = ChooserContext::from_asc(&asc)
            .with_float("speed", 5.2)
            .with_stance("Standing")
            .with_weapon_family("Rifle")
            .with_bool("is_grounded", true);

        // Both sprint_rifle (priority 10) and jog_standing (priority 5) match; sprint_rifle wins.
        assert_eq!(table.evaluate_best(&ctx), Some(&"Anim_Sprint_Rifle"));
        assert_eq!(
            table.evaluate_all_matching(&ctx),
            vec![&"Anim_Sprint_Rifle", &"Anim_Jog_Standing"]
        );

        // Switching stance to Crouching at speed 2.0 selects crouch_walk.
        let crouch_ctx = ChooserContext::from_asc(&asc)
            .with_float("speed", 2.0)
            .with_stance("Crouching")
            .with_bool("is_grounded", true);
        assert_eq!(table.evaluate_best(&crouch_ctx), Some(&"Anim_Crouch_Walk"));
    }

    #[test]
    fn blocked_tag_veto_and_hierarchical_blocking() {
        let table = make_locomotion_table();

        let mut asc = AbilitySystemComponent::new(AttributeSet::new());
        asc.loose_tags.insert(GameplayTag::new("State.Combat"));
        // Active ability running grants "State.Airborne.Jumping" via effective_tags().
        asc.grant_ability(GameplayAbilitySpec {
            id: "jump".into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["State.Airborne.Jumping"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 0,
            cooldown_tags: GameplayTagContainer::new(),
            costs: vec![],
            frame_data: AbilityFrameData {
                startup_ticks: 0,
                active_ticks: 10,
                recovery_ticks: 0,
                ..AbilityFrameData::default()
            },
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });
        asc.try_activate("jump").unwrap();

        let airborne_ctx = ChooserContext::from_asc(&asc)
            .with_float("speed", 5.0)
            .with_stance("Standing")
            .with_weapon_family("Rifle")
            .with_bool("is_grounded", true);

        // "State.Airborne" in BlockedTags vetoes both sprint_rifle and jog_standing -> fallback.
        assert_eq!(
            table.evaluate_best(&airborne_ctx),
            Some(&"Anim_Idle_Fallback")
        );

        // Specific debuff child tag "State.Debuff.Stunned" vetoes sprint_rifle via "State.Debuff",
        // letting jog_standing win instead.
        let debuffed_ctx = ChooserContext::new()
            .with_tag("State.Combat")
            .with_tag("State.Debuff.Stunned")
            .with_float("speed", 5.0)
            .with_stance("Standing")
            .with_weapon_family("Rifle")
            .with_bool("is_grounded", true);
        assert_eq!(
            table.evaluate_best(&debuffed_ctx),
            Some(&"Anim_Jog_Standing")
        );
    }

    #[test]
    fn priority_and_weight_tie_breaking() {
        let table = ChooserTable::new("TieBreaker")
            .with_row(
                ChooserRow::leaf("low_prio_high_weight", "A")
                    .with_priority(1)
                    .with_weight(100.0),
            )
            .with_row(
                ChooserRow::leaf("high_prio_low_weight", "B")
                    .with_priority(2)
                    .with_weight(0.5),
            )
            .with_row(
                ChooserRow::leaf("high_prio_high_weight", "C")
                    .with_priority(2)
                    .with_weight(3.0),
            )
            .with_row(
                ChooserRow::leaf("high_prio_same_weight_later", "D")
                    .with_priority(2)
                    .with_weight(3.0),
            );

        let ctx = ChooserContext::new();
        assert_eq!(table.evaluate_best(&ctx), Some(&"C"));
        assert_eq!(
            table.evaluate_all_matching(&ctx),
            vec![&"C", &"D", &"B", &"A"]
        );
    }

    #[test]
    fn nested_sub_chooser_fallthrough_and_fallback() {
        let water_sub_table = ChooserTable::new("WaterSubTable")
            .with_row(
                ChooserRow::leaf("swim_deep", "Anim_Swim_Deep")
                    .with_priority(10)
                    .with_filter(ChooserColumnFilter::float_range("water_depth", 1.2, 50.0)),
            )
            .with_row(
                ChooserRow::leaf("wade_shallow", "Anim_Wade_Shallow")
                    .with_priority(5)
                    .with_filter(ChooserColumnFilter::float_range("water_depth", 0.3, 1.2)),
            );

        let root = ChooserTable::new("RootLocomotion")
            .with_row(
                ChooserRow::nested("water_branch", water_sub_table)
                    .with_priority(20)
                    .with_filter(ChooserColumnFilter::enum_one_of("surface", &["Water"])),
            )
            .with_row(
                ChooserRow::leaf("steep_slope_slide", "Anim_Slope_Slide")
                    .with_priority(10)
                    .with_filter(ChooserColumnFilter::float_range("slope_deg", 35.0, 89.0)),
            )
            .with_fallback_value("Anim_Ground_Default");

        // Water depth 1.5 matches nested swim_deep.
        let deep_ctx = ChooserContext::new()
            .with_surface("Water")
            .with_float("water_depth", 1.5);
        assert_eq!(root.evaluate_best(&deep_ctx), Some(&"Anim_Swim_Deep"));

        // Surface is Water, but water_depth is 0.05 (too shallow for swim/wade, and sub-table has
        // no fallback). Root chooser continues past the empty nested branch to steep_slope_slide!
        let puddle_on_slope_ctx = ChooserContext::new()
            .with_surface("Water")
            .with_float("water_depth", 0.05)
            .with_float("slope_deg", 42.0);
        assert_eq!(
            root.evaluate_best(&puddle_on_slope_ctx),
            Some(&"Anim_Slope_Slide")
        );
        assert_eq!(
            root.evaluate_all_matching(&puddle_on_slope_ctx),
            vec![&"Anim_Slope_Slide"]
        );

        // Neither nested water branch nor slope matches -> root fallback.
        let flat_puddle_ctx = ChooserContext::new()
            .with_surface("Water")
            .with_float("water_depth", 0.05)
            .with_float("slope_deg", 5.0);
        assert_eq!(
            root.evaluate_best(&flat_puddle_ctx),
            Some(&"Anim_Ground_Default")
        );
        assert_eq!(
            root.evaluate_all_matching(&flat_puddle_ctx),
            vec![&"Anim_Ground_Default"]
        );
    }

    #[test]
    fn wrapped_angle_range_and_disabled_rows() {
        let table = ChooserTable::new("DirectionalTurn")
            .with_row(
                ChooserRow::leaf("turn_180_disabled", "Anim_Turn_180_Old")
                    .with_priority(20)
                    .with_enabled(false)
                    .with_filter(ChooserColumnFilter::float_range("angle_deg", 135.0, -135.0)),
            )
            .with_row(
                ChooserRow::leaf("turn_180_rear", "Anim_Turn_180")
                    .with_priority(10)
                    .with_filter(ChooserColumnFilter::float_range("angle_deg", 135.0, -135.0)),
            )
            .with_row(
                ChooserRow::leaf("forward_strafe", "Anim_Forward")
                    .with_priority(10)
                    .with_filter(ChooserColumnFilter::float_range("angle_deg", -45.0, 45.0)),
            );

        // +160 deg and -160 deg both fall inside the wrap-around rear sector [135, 180] U [-180, -135].
        let rear_pos = ChooserContext::new().with_float("angle_deg", 160.0);
        let rear_neg = ChooserContext::new().with_float("angle_deg", -160.0);
        assert_eq!(table.evaluate_best(&rear_pos), Some(&"Anim_Turn_180"));
        assert_eq!(table.evaluate_best(&rear_neg), Some(&"Anim_Turn_180"));

        // 0 deg selects forward_strafe.
        let forward = ChooserContext::new().with_float("angle_deg", 0.0);
        assert_eq!(table.evaluate_best(&forward), Some(&"Anim_Forward"));
    }
}
