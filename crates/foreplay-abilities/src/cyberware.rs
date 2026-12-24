//! Cyberpunk-inspired Cyberware Loadouts, Cyberdeck Quickhack/Contagion Queues,
//! and Per-Entity Independent Sandevistan Time Dilation (`CyberwareLoadout`,
//! `CyberwareImplant`, `CyberwareSlot`, `CyberdeckState`, `QuickhackSpec`,
//! `TargetHackQueue`, `SandevistanTimeGraph`).
//!
//! Clean-room `MPL-2.0` Rust implementation built directly atop
//! [`AbilitySystemComponent`] and `GameplayEffect` with deterministic `BTreeMap`
//! / `BTreeSet` / `VecDeque` containers for rollback safety.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_ecs::prelude::{Component, Resource};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    AbilitySystemComponent, AttributeModifier, EffectContext, EffectDuration, GameplayAbilitySpec,
    GameplayEffect, GameplayTag, GameplayTagContainer, ModifierOp,
};

/// Canonical capability tag granted by double-jump leg cyberware (`Mirrors HasDoubleJump`).
pub const TAG_MOVEMENT_DOUBLE_JUMP: &str = "Movement.DoubleJump";
/// Canonical capability tag granted by charge-jump leg cyberware (`Mirrors HasChargeJump`).
pub const TAG_MOVEMENT_CHARGE_JUMP: &str = "Movement.ChargeJump";
/// Canonical capability tag granted by hover-thruster leg cyberware (`Mirrors HasAirHover`).
pub const TAG_MOVEMENT_AIR_HOVER: &str = "Movement.AirHover";
/// Canonical capability tag granted by Mantis Blades leap cyberware (`Mirrors CanMeleeLeap`).
pub const TAG_MELEE_MANTIS_LEAP: &str = "Melee.MantisLeap";

/// Canonical tag granted by Sandevistan operating systems (`Mirrors HasSandevistan`).
pub const TAG_OS_SANDEVISTAN: &str = "Cyberware.OS.Sandevistan";
/// Canonical tag granted by Cyberdeck operating systems (`Mirrors HasCyberdeck`).
pub const TAG_OS_CYBERDECK: &str = "Cyberware.OS.Cyberdeck";
/// Canonical tag granted by Berserk operating systems (`Mirrors HasBerserk`).
pub const TAG_OS_BERSERK: &str = "Cyberware.OS.Berserk";

/// Errors returned by cyberware loadout, cyberdeck queue, and time-graph operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CyberwareError {
    #[error(
        "cyberware capacity exceeded: implant requires {required}, available {available} (ceiling {max_capacity})"
    )]
    CapacityExceeded {
        required: u32,
        available: u32,
        max_capacity: u32,
    },
    #[error(
        "operating system conflict: `{active:?}` is already installed; cannot equip `{attempted:?}` simultaneously"
    )]
    OperatingSystemConflict {
        active: OperatingSystemKind,
        attempted: OperatingSystemKind,
    },
    #[error("cyberware slot `{slot:?}` is full (limit {limit})")]
    SlotFull { slot: CyberwareSlot, limit: usize },
    #[error("cyberware slot `{slot:?}` is disabled (limit 0) for implant `{implant_id}`")]
    SlotDisabled {
        implant_id: String,
        slot: CyberwareSlot,
    },
    #[error("cyberware implant `{0}` is already installed")]
    DuplicateImplant(String),
    #[error("cyberware implant `{0}` is not installed")]
    ImplantNotInstalled(String),
    #[error("quickhack `{0}` is not registered in cyberdeck")]
    UnknownQuickhack(String),
    #[error("quickhack `{0}` is on cooldown ({1} ticks remaining)")]
    QuickhackOnCooldown(String, u32),
    #[error(
        "insufficient cyberdeck RAM for `{quickhack_id}`: required {required:.2}, available {available:.2}"
    )]
    InsufficientRam {
        quickhack_id: String,
        required: f32,
        available: f32,
    },
    #[error("quickhack upload queue for target {target_id} is full (limit {limit})")]
    TargetQueueFull { target_id: u64, limit: usize },
}

/// Anatomical cyberware installation slots (`Mirrors gamedataEquipmentArea` cyberware areas).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CyberwareSlot {
    FrontalCortex,
    OperatingSystem,
    Arms,
    Skeleton,
    NervousSystem,
    Integumentary,
    Legs,
}

impl CyberwareSlot {
    /// Canonical iteration order across all 7 cyberware slots.
    pub const ALL: [Self; 7] = [
        Self::FrontalCortex,
        Self::OperatingSystem,
        Self::Arms,
        Self::Skeleton,
        Self::NervousSystem,
        Self::Integumentary,
        Self::Legs,
    ];

    /// Default slot capacity matching standard ripperdoc loadout limits.
    pub const fn default_slot_limit(self) -> usize {
        match self {
            Self::OperatingSystem | Self::Arms | Self::Legs => 1,
            Self::FrontalCortex | Self::Skeleton | Self::NervousSystem | Self::Integumentary => 3,
        }
    }
}

/// Mutually exclusive operating system archetypes (`Mirrors SystemReplacementCW` variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OperatingSystemKind {
    Sandevistan,
    Cyberdeck,
    Berserk,
}

impl OperatingSystemKind {
    /// Returns the canonical `GameplayTag` associated with this operating system.
    pub fn canonical_tag(self) -> GameplayTag {
        match self {
            Self::Sandevistan => GameplayTag::new(TAG_OS_SANDEVISTAN),
            Self::Cyberdeck => GameplayTag::new(TAG_OS_CYBERDECK),
            Self::Berserk => GameplayTag::new(TAG_OS_BERSERK),
        }
    }
}

/// Data-driven cyberware implant specification (`Mirrors Item_Record` + `GameplayLogicPackage`s).
///
/// All stat changes, capability tags (`Movement.DoubleJump`, `Movement.ChargeJump`,
/// `Movement.AirHover`, `Melee.MantisLeap`), and granted abilities live declaratively
/// on this struct and are pushed/revoked uniformly onto [`AbilitySystemComponent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CyberwareImplant {
    pub id: String,
    pub name: String,
    pub slot: CyberwareSlot,
    pub capacity_cost: u32,
    /// Required when `slot == CyberwareSlot::OperatingSystem` (enforces OS mutual exclusivity).
    #[serde(default)]
    pub os_kind: Option<OperatingSystemKind>,
    /// Data-driven `GameplayEffect`s pushed onto `AbilitySystemComponent` while installed.
    #[serde(default)]
    pub effects: Vec<GameplayEffect>,
    /// Capability tags granted while installed (e.g., `Movement.DoubleJump`, `Melee.MantisLeap`).
    #[serde(default)]
    pub granted_tags: GameplayTagContainer,
    /// Optional active abilities granted by this implant and revoked on unequip.
    #[serde(default)]
    pub granted_abilities: Vec<GameplayAbilitySpec>,
}

impl CyberwareImplant {
    /// Creates a new data-driven cyberware implant specification.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        slot: CyberwareSlot,
        capacity_cost: u32,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            slot,
            capacity_cost,
            os_kind: None,
            effects: Vec::new(),
            granted_tags: GameplayTagContainer::new(),
            granted_abilities: Vec::new(),
        }
    }

    /// Marks this implant as an operating system archetype for mutual-exclusivity enforcement.
    pub fn with_os_kind(mut self, os_kind: OperatingSystemKind) -> Self {
        self.os_kind = Some(os_kind);
        self
    }

    /// Grants an additional capability or status tag while equipped.
    pub fn with_tag(mut self, tag: impl Into<GameplayTag>) -> Self {
        self.granted_tags.insert(tag.into());
        self
    }

    /// Grants multiple capability tags from string slices while equipped.
    pub fn with_tags(mut self, tags: &[&str]) -> Self {
        for &tag in tags {
            self.granted_tags.insert(GameplayTag::new(tag));
        }
        self
    }

    /// Appends a custom `GameplayEffect` applied while this implant is equipped.
    pub fn with_effect(mut self, effect: GameplayEffect) -> Self {
        self.effects.push(effect);
        self
    }

    /// Appends an infinite passive attribute modifier effect while this implant is equipped.
    pub fn with_modifier(
        mut self,
        attribute: impl Into<String>,
        op: ModifierOp,
        magnitude: f64,
    ) -> Self {
        let attribute = attribute.into();
        let idx = self.effects.len();
        self.effects.push(GameplayEffect {
            id: format!("cyberware:{}:mod:{idx}", self.id),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute,
                op,
                magnitude,
            }],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        });
        self
    }

    /// Grants a `GameplayAbilitySpec` while this implant is equipped.
    pub fn with_ability(mut self, ability: GameplayAbilitySpec) -> Self {
        self.granted_abilities.push(ability);
        self
    }

    /// Canonical `source_id` tag stored on [`AbilitySystemComponent`] active effects.
    pub fn source_id(&self) -> String {
        format!("cyberware:{}", self.id)
    }
}

fn apply_implant_to_asc(implant: &CyberwareImplant, asc: &mut AbilitySystemComponent) {
    let source_id = implant.source_id();
    let ctx = EffectContext {
        source_id: Some(source_id.clone()),
        source_tags: implant.granted_tags.clone(),
        ..EffectContext::default()
    };

    for effect in &implant.effects {
        asc.apply_effect_with_context(effect.clone(), &ctx);
    }

    let mut combined_tags = implant.granted_tags.clone();
    if let Some(os) = implant.os_kind {
        combined_tags.insert(os.canonical_tag());
    }
    if !combined_tags.is_empty() {
        asc.apply_effect_with_context(
            GameplayEffect {
                id: format!("{source_id}:tags"),
                duration: EffectDuration::Infinite,
                period_ticks: None,
                modifiers: Vec::new(),
                granted_tags: combined_tags,
                max_stacks: 1,
            },
            &ctx,
        );
    }

    for ability in &implant.granted_abilities {
        asc.grant_ability(ability.clone());
    }
}

fn revoke_implant_from_asc(implant: &CyberwareImplant, asc: &mut AbilitySystemComponent) {
    asc.remove_effects_by_source(&implant.source_id());
    for ability in &implant.granted_abilities {
        asc.revoke_ability(&ability.id);
    }
}

/// Per-character Cyberware slot & Edgerunner capacity manager
/// (`Mirrors EquipmentSystemPlayerData` + `HumanityAllocated`/`HumanityTotalMaxValue`).
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CyberwareLoadout {
    pub max_cyberware_capacity: u32,
    /// Optional Edgerunner overcharge allowance beyond `max_cyberware_capacity`.
    pub overcharge_capacity: u32,
    pub slot_limits: BTreeMap<CyberwareSlot, usize>,
    pub installed: BTreeMap<CyberwareSlot, Vec<CyberwareImplant>>,
}

impl Default for CyberwareLoadout {
    fn default() -> Self {
        Self::new(100)
    }
}

impl CyberwareLoadout {
    /// Creates a new loadout with `max_cyberware_capacity` and default slot counts.
    pub fn new(max_cyberware_capacity: u32) -> Self {
        let mut slot_limits = BTreeMap::new();
        for slot in CyberwareSlot::ALL {
            slot_limits.insert(slot, slot.default_slot_limit());
        }
        Self {
            max_cyberware_capacity,
            overcharge_capacity: 0,
            slot_limits,
            installed: BTreeMap::new(),
        }
    }

    /// Configures Edgerunner overcharge allowance beyond `max_cyberware_capacity`.
    pub fn with_overcharge_capacity(mut self, overcharge_capacity: u32) -> Self {
        self.overcharge_capacity = overcharge_capacity;
        self
    }

    /// Sets the maximum number of implants allowed in `slot`.
    ///
    /// `CyberwareSlot::OperatingSystem` is always capped at `1` to preserve mutual exclusivity.
    pub fn set_slot_limit(&mut self, slot: CyberwareSlot, limit: usize) {
        let clamped = if slot == CyberwareSlot::OperatingSystem {
            limit.min(1)
        } else {
            limit
        };
        self.slot_limits.insert(slot, clamped);
    }

    /// Returns the configured slot limit for `slot`.
    pub fn slot_limit(&self, slot: CyberwareSlot) -> usize {
        self.slot_limits
            .get(&slot)
            .copied()
            .unwrap_or_else(|| slot.default_slot_limit())
    }

    /// Total capacity ceiling including Edgerunner overcharge.
    pub fn total_capacity_ceiling(&self) -> u32 {
        self.max_cyberware_capacity
            .saturating_add(self.overcharge_capacity)
    }

    /// Total cyberware capacity currently allocated across all installed implants.
    pub fn allocated_capacity(&self) -> u32 {
        self.installed
            .values()
            .flatten()
            .fold(0u32, |acc, cw| acc.saturating_add(cw.capacity_cost))
    }

    /// Remaining cyberware capacity before hitting the ceiling.
    pub fn available_capacity(&self) -> u32 {
        self.total_capacity_ceiling()
            .saturating_sub(self.allocated_capacity())
    }

    /// Amount of allocated capacity currently inside Edgerunner overcharge (`0` if within base cap).
    pub fn overcharge_used(&self) -> u32 {
        self.allocated_capacity()
            .saturating_sub(self.max_cyberware_capacity)
    }

    /// Returns the currently installed operating system implant, if any.
    pub fn active_operating_system(&self) -> Option<&CyberwareImplant> {
        self.installed
            .get(&CyberwareSlot::OperatingSystem)
            .and_then(|list| list.first())
            .or_else(|| {
                self.installed
                    .values()
                    .flatten()
                    .find(|cw| cw.os_kind.is_some())
            })
    }

    /// Returns the currently installed operating system kind (`Sandevistan`, `Cyberdeck`, `Berserk`), if any.
    pub fn active_os_kind(&self) -> Option<OperatingSystemKind> {
        self.active_operating_system().and_then(|cw| cw.os_kind)
    }

    /// Returns all implants currently installed in `slot`.
    pub fn installed_in_slot(&self, slot: CyberwareSlot) -> &[CyberwareImplant] {
        self.installed.get(&slot).map_or(&[], Vec::as_slice)
    }

    /// Looks up an installed implant by ID across all slots.
    pub fn find_implant(&self, implant_id: &str) -> Option<&CyberwareImplant> {
        self.installed
            .values()
            .flatten()
            .find(|cw| cw.id == implant_id)
    }

    fn validate_candidate(
        &self,
        candidate: &CyberwareImplant,
        replacing: Option<&CyberwareImplant>,
    ) -> Result<(), CyberwareError> {
        let replacing_id = replacing.map(|r| r.id.as_str());
        if self
            .installed
            .values()
            .flatten()
            .any(|cw| cw.id == candidate.id && Some(cw.id.as_str()) != replacing_id)
        {
            return Err(CyberwareError::DuplicateImplant(candidate.id.clone()));
        }

        if candidate.slot == CyberwareSlot::OperatingSystem || candidate.os_kind.is_some() {
            let conflicting_os = self
                .installed
                .values()
                .flatten()
                .filter(|cw| Some(cw.id.as_str()) != replacing_id)
                .find(|cw| cw.slot == CyberwareSlot::OperatingSystem || cw.os_kind.is_some());
            if let Some(existing) = conflicting_os {
                if let (Some(active), Some(attempted)) = (existing.os_kind, candidate.os_kind) {
                    return Err(CyberwareError::OperatingSystemConflict { active, attempted });
                }
                return Err(CyberwareError::SlotFull {
                    slot: CyberwareSlot::OperatingSystem,
                    limit: 1,
                });
            }
        }

        let limit = self.slot_limit(candidate.slot);
        if limit == 0 {
            return Err(CyberwareError::SlotDisabled {
                implant_id: candidate.id.clone(),
                slot: candidate.slot,
            });
        }
        let occupied = self.installed_in_slot(candidate.slot).len();
        let effective_occupied = if replacing.is_some_and(|r| r.slot == candidate.slot) {
            occupied.saturating_sub(1)
        } else {
            occupied
        };
        if effective_occupied >= limit {
            return Err(CyberwareError::SlotFull {
                slot: candidate.slot,
                limit,
            });
        }

        let freed = replacing.map_or(0, |r| r.capacity_cost);
        let ceiling = self.total_capacity_ceiling();
        let next_allocated = self
            .allocated_capacity()
            .saturating_sub(freed)
            .saturating_add(candidate.capacity_cost);
        if next_allocated > ceiling {
            return Err(CyberwareError::CapacityExceeded {
                required: candidate.capacity_cost,
                available: ceiling.saturating_sub(self.allocated_capacity().saturating_sub(freed)),
                max_capacity: ceiling,
            });
        }

        Ok(())
    }

    /// Equips `implant`, validating OS exclusivity, slot limits, and capacity, then pushes its
    /// data-driven `GameplayEffect`s, tags, and abilities onto `asc`.
    pub fn equip(
        &mut self,
        implant: CyberwareImplant,
        asc: &mut AbilitySystemComponent,
    ) -> Result<(), CyberwareError> {
        self.validate_candidate(&implant, None)?;
        apply_implant_to_asc(&implant, asc);
        self.installed
            .entry(implant.slot)
            .or_default()
            .push(implant);
        Ok(())
    }

    /// Unequips the implant matching `implant_id` and revokes its `GameplayEffect`s, tags, and abilities.
    pub fn unequip(
        &mut self,
        implant_id: &str,
        asc: &mut AbilitySystemComponent,
    ) -> Result<CyberwareImplant, CyberwareError> {
        let mut removed = None;
        for list in self.installed.values_mut() {
            if let Some(pos) = list.iter().position(|cw| cw.id == implant_id) {
                removed = Some(list.remove(pos));
                break;
            }
        }
        let implant =
            removed.ok_or_else(|| CyberwareError::ImplantNotInstalled(implant_id.to_string()))?;
        revoke_implant_from_asc(&implant, asc);
        Ok(implant)
    }

    /// Atomically swaps the implant at `(slot, slot_index)` with `replacement`.
    ///
    /// If validation fails (capacity exceeded, duplicate ID, OS conflict), the existing implant
    /// remains untouched on both the loadout and `asc`.
    pub fn replace_slot(
        &mut self,
        slot: CyberwareSlot,
        slot_index: usize,
        mut replacement: CyberwareImplant,
        asc: &mut AbilitySystemComponent,
    ) -> Result<Option<CyberwareImplant>, CyberwareError> {
        replacement.slot = slot;
        let existing_len = self.installed_in_slot(slot).len();
        if existing_len == 0 && slot_index == 0 {
            self.equip(replacement, asc)?;
            return Ok(None);
        }
        if slot_index >= existing_len {
            self.equip(replacement, asc)?;
            return Ok(None);
        }

        let current_ref = &self.installed_in_slot(slot)[slot_index];
        self.validate_candidate(&replacement, Some(current_ref))?;

        let old = self
            .installed
            .get_mut(&slot)
            .map(|list| std::mem::replace(&mut list[slot_index], replacement.clone()));

        if let Some(ref prev) = old {
            revoke_implant_from_asc(prev, asc);
        }
        apply_implant_to_asc(&replacement, asc);
        Ok(old)
    }

    /// Re-synchronizes all installed implants onto `asc` (revoking stale `cyberware:*` effects first).
    pub fn sync_to_asc(&self, asc: &mut AbilitySystemComponent) {
        let stale_sources: Vec<String> = asc
            .active_effects
            .iter()
            .filter_map(|eff| eff.source_id.as_ref())
            .filter(|src| src.starts_with("cyberware:"))
            .cloned()
            .collect();
        for src in stale_sources {
            asc.remove_effects_by_source(&src);
        }
        for implant in self.installed.values().flatten() {
            for ab in &implant.granted_abilities {
                asc.revoke_ability(&ab.id);
            }
            apply_implant_to_asc(implant, asc);
        }
    }
}

/// Contagion quickhack hop-propagation configuration (`Mirrors SpreadInitEffector` + `SortOut_Contagion`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContagionSpec {
    /// Maximum Euclidean hop distance in meters.
    pub spread_radius_m: f32,
    /// Maximum hop generations after the initial upload completes.
    pub max_hops: u32,
    /// Number of neighbor targets infected per hop (`1` = classic chain jump).
    pub targets_per_hop: u32,
    /// Upload ticks required on each propagated hop (`0` = executes on the next tick).
    pub hop_upload_ticks: u32,
    /// Prefer targets not yet tagged with `contagion_tag` (`Mirrors SortOut_Contagion`).
    pub prefer_uninfected: bool,
    /// Tag marking already-infected targets (e.g., `"Status.Quickhack.ContagionPoison"`).
    pub contagion_tag: GameplayTag,
}

impl ContagionSpec {
    /// Creates a standard Contagion specification.
    pub fn new(spread_radius_m: f32, max_hops: u32) -> Self {
        Self {
            spread_radius_m: spread_radius_m.max(0.0),
            max_hops,
            targets_per_hop: 1,
            hop_upload_ticks: 0,
            prefer_uninfected: true,
            contagion_tag: GameplayTag::new("Status.Quickhack.ContagionPoison"),
        }
    }
}

/// Declarative quickhack specification (`Mirrors ObjectAction_Record` + `StatPoolCost_Record`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuickhackSpec {
    pub id: String,
    pub name: String,
    pub base_ram_cost: f32,
    pub min_ram_cost: f32,
    pub upload_ticks: u32,
    pub cooldown_ticks: u32,
    #[serde(default)]
    pub category_tags: GameplayTagContainer,
    #[serde(default)]
    pub on_complete_effects: Vec<GameplayEffect>,
    #[serde(default)]
    pub contagion: Option<ContagionSpec>,
}

impl QuickhackSpec {
    /// Creates a new quickhack specification.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        base_ram_cost: f32,
        upload_ticks: u32,
        cooldown_ticks: u32,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            base_ram_cost: base_ram_cost.max(0.0),
            min_ram_cost: 0.0,
            upload_ticks,
            cooldown_ticks,
            category_tags: GameplayTagContainer::new(),
            on_complete_effects: Vec::new(),
            contagion: None,
        }
    }

    /// Sets the minimum RAM cost floor after breach daemon discounts.
    pub fn with_min_ram_cost(mut self, min_cost: f32) -> Self {
        self.min_ram_cost = min_cost.max(0.0);
        self
    }

    /// Adds a category tag (e.g., `"Quickhack.Combat"`, `"Quickhack.Covert"`).
    pub fn with_category_tag(mut self, tag: impl Into<GameplayTag>) -> Self {
        self.category_tags.insert(tag.into());
        self
    }

    /// Appends a `GameplayEffect` applied to the target when upload completes.
    pub fn with_effect(mut self, effect: GameplayEffect) -> Self {
        self.on_complete_effects.push(effect);
        self
    }

    /// Configures Contagion hop propagation for this quickhack.
    pub fn with_contagion(mut self, contagion: ContagionSpec) -> Self {
        self.contagion = Some(contagion);
        self
    }
}

/// Breach Protocol daemon granting stacked RAM-cost vulnerabilities (`Mirrors MinigameProgramData`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BreachDaemon {
    pub id: String,
    pub name: String,
    /// Flat RAM discount per stack.
    pub ram_cost_reduction_per_stack: f32,
    /// Fractional RAM discount per stack (`0.10` = 10% reduction per stack).
    pub ram_cost_pct_reduction_per_stack: f32,
    /// Quickhack category filter (empty matches every quickhack).
    #[serde(default)]
    pub applies_to_tags: GameplayTagContainer,
    pub max_stacks: u32,
    /// Remaining lifetime in ticks (`None` = persistent across the encounter).
    pub duration_ticks: Option<u32>,
}

impl BreachDaemon {
    /// Creates a new Breach Protocol daemon specification.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        ram_cost_reduction_per_stack: f32,
        max_stacks: u32,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            ram_cost_reduction_per_stack: ram_cost_reduction_per_stack.max(0.0),
            ram_cost_pct_reduction_per_stack: 0.0,
            applies_to_tags: GameplayTagContainer::new(),
            max_stacks: max_stacks.max(1),
            duration_ticks: None,
        }
    }

    /// Adds a fractional RAM reduction per stack (`0.0..=1.0`).
    pub fn with_pct_reduction_per_stack(mut self, pct: f32) -> Self {
        self.ram_cost_pct_reduction_per_stack = pct.clamp(0.0, 1.0);
        self
    }

    /// Restricts this daemon's RAM discount to quickhacks matching `tag`.
    pub fn with_target_tag(mut self, tag: impl Into<GameplayTag>) -> Self {
        self.applies_to_tags.insert(tag.into());
        self
    }

    /// Sets an expiration duration in simulation ticks.
    pub fn with_duration_ticks(mut self, ticks: u32) -> Self {
        self.duration_ticks = Some(ticks);
        self
    }
}

/// Active stacked instance of a [`BreachDaemon`] on a target or subnet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveBreachDaemon {
    pub daemon: BreachDaemon,
    pub stacks: u32,
    pub remaining_ticks: Option<u32>,
}

/// In-flight or queued quickhack upload entry inside a [`TargetHackQueue`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueuedQuickhack {
    pub quickhack_id: String,
    pub total_upload_ticks: u32,
    pub remaining_upload_ticks: u32,
    pub ram_paid: f32,
    pub remaining_hops: u32,
    pub visited_targets: BTreeSet<u64>,
    pub is_propagated_hop: bool,
}

/// Per-target sequential quickhack upload queue (`Mirrors DeviceActionQueue`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetHackQueue {
    pub target_id: u64,
    pub max_queue_size: usize,
    pub queue: VecDeque<QueuedQuickhack>,
}

impl TargetHackQueue {
    /// Creates an empty sequential queue for `target_id`.
    pub fn new(target_id: u64, max_queue_size: usize) -> Self {
        Self {
            target_id,
            max_queue_size: max_queue_size.max(1),
            queue: VecDeque::new(),
        }
    }

    /// Returns the currently uploading quickhack at the head of the queue, if any.
    pub fn active(&self) -> Option<&QueuedQuickhack> {
        self.queue.front()
    }

    /// Number of uploading + queued quickhacks targeting this entity.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Returns `true` if no quickhacks are uploading or queued on this target.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Returns `true` when the sequential queue has reached `max_queue_size`.
    pub fn is_full(&self) -> bool {
        self.queue.len() >= self.max_queue_size
    }

    /// Enqueues `item` onto the tail of this target's sequential queue.
    pub fn push(&mut self, item: QueuedQuickhack) -> Result<(), CyberwareError> {
        if self.is_full() {
            return Err(CyberwareError::TargetQueueFull {
                target_id: self.target_id,
                limit: self.max_queue_size,
            });
        }
        self.queue.push_back(item);
        Ok(())
    }

    /// Advances ONLY the active head upload by 1 tick, popping and returning it on completion.
    pub fn step_tick(&mut self) -> Option<QueuedQuickhack> {
        let head = self.queue.front_mut()?;
        if head.remaining_upload_ticks > 0 {
            head.remaining_upload_ticks -= 1;
        }
        if head.remaining_upload_ticks == 0 {
            self.queue.pop_front()
        } else {
            None
        }
    }
}

/// Spatial subnet node registered with a [`CyberdeckState`] for Contagion spread queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubnetTarget {
    pub target_id: u64,
    pub position: [f32; 3],
    pub alive: bool,
    pub hackable: bool,
    #[serde(default)]
    pub active_tags: GameplayTagContainer,
}

impl SubnetTarget {
    /// Creates an active, hackable subnet target at `position`.
    pub fn new(target_id: u64, position: [f32; 3]) -> Self {
        Self {
            target_id,
            position,
            alive: true,
            hackable: true,
            active_tags: GameplayTagContainer::new(),
        }
    }
}

/// Deterministic events emitted by [`CyberdeckState::step_tick`] and queue operations.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum QuickhackEvent {
    Queued {
        target_id: u64,
        quickhack_id: String,
        ram_cost: f32,
        upload_ticks: u32,
        queue_depth: usize,
    },
    Completed {
        target_id: u64,
        quickhack_id: String,
        is_propagated_hop: bool,
    },
    ContagionHop {
        from_target: u64,
        to_target: u64,
        quickhack_id: String,
        remaining_hops: u32,
        distance_m: f32,
    },
    DaemonApplied {
        target_id: Option<u64>,
        daemon_id: String,
        stacks: u32,
    },
    DaemonExpired {
        target_id: Option<u64>,
        daemon_id: String,
    },
}

/// Cyberdeck RAM pool, Breach daemon vulnerabilities, cooldowns, and per-target sequential queues.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CyberdeckState {
    pub tick: u64,
    pub max_ram: f32,
    pub current_ram: f32,
    pub ram_regen_per_tick: f32,
    pub ram_regen_delay_ticks: u32,
    pub regen_pause_remaining: u32,
    pub max_queue_size_per_target: usize,
    /// Optional upload speed discount per item already in queue (`Mirrors DeviceActionQueue::DecreaseUploadTime`).
    pub queue_upload_discount_per_item: f32,
    pub catalog: BTreeMap<String, QuickhackSpec>,
    pub cooldowns: BTreeMap<String, u32>,
    pub target_queues: BTreeMap<u64, TargetHackQueue>,
    pub subnet_daemons: Vec<ActiveBreachDaemon>,
    pub target_daemons: BTreeMap<u64, Vec<ActiveBreachDaemon>>,
    pub subnet_targets: BTreeMap<u64, SubnetTarget>,
    pub events: Vec<QuickhackEvent>,
}

impl Default for CyberdeckState {
    fn default() -> Self {
        Self::new(16.0, 0.1, 4)
    }
}

impl CyberdeckState {
    /// Creates a new cyberdeck with full RAM capacity.
    pub fn new(max_ram: f32, ram_regen_per_tick: f32, max_queue_size_per_target: usize) -> Self {
        let max_ram = max_ram.max(0.0);
        Self {
            tick: 0,
            max_ram,
            current_ram: max_ram,
            ram_regen_per_tick: ram_regen_per_tick.max(0.0),
            ram_regen_delay_ticks: 0,
            regen_pause_remaining: 0,
            max_queue_size_per_target: max_queue_size_per_target.max(1),
            queue_upload_discount_per_item: 0.0,
            catalog: BTreeMap::new(),
            cooldowns: BTreeMap::new(),
            target_queues: BTreeMap::new(),
            subnet_daemons: Vec::new(),
            target_daemons: BTreeMap::new(),
            subnet_targets: BTreeMap::new(),
            events: Vec::new(),
        }
    }

    /// Registers or replaces a quickhack specification in the deck's memory catalog.
    pub fn register_quickhack(&mut self, spec: QuickhackSpec) {
        self.catalog.insert(spec.id.clone(), spec);
    }

    /// Registers or updates a spatial subnet target used by Contagion propagation.
    pub fn register_subnet_target(&mut self, target: SubnetTarget) {
        self.subnet_targets.insert(target.target_id, target);
    }

    /// Drains emitted quickhack events in deterministic FIFO order.
    pub fn drain_events(&mut self) -> Vec<QuickhackEvent> {
        std::mem::take(&mut self.events)
    }

    fn apply_daemon_to_list(
        list: &mut Vec<ActiveBreachDaemon>,
        daemon: BreachDaemon,
        target_id: Option<u64>,
        events: &mut Vec<QuickhackEvent>,
    ) -> u32 {
        let stacks = if let Some(existing) = list.iter_mut().find(|d| d.daemon.id == daemon.id) {
            existing.stacks = (existing.stacks + 1).min(daemon.max_stacks.max(1));
            existing.remaining_ticks = daemon.duration_ticks;
            existing.stacks
        } else {
            let duration = daemon.duration_ticks;
            let daemon_clone = daemon.clone();
            list.push(ActiveBreachDaemon {
                daemon: daemon_clone,
                stacks: 1,
                remaining_ticks: duration,
            });
            1
        };
        events.push(QuickhackEvent::DaemonApplied {
            target_id,
            daemon_id: daemon.id,
            stacks,
        });
        stacks
    }

    /// Uploads a `BreachDaemon` vulnerability stack onto a specific target.
    pub fn apply_breach_daemon_to_target(&mut self, target_id: u64, daemon: BreachDaemon) -> u32 {
        let list = self.target_daemons.entry(target_id).or_default();
        Self::apply_daemon_to_list(list, daemon, Some(target_id), &mut self.events)
    }

    /// Uploads a subnet-wide `BreachDaemon` vulnerability stack affecting all subnet targets.
    pub fn apply_breach_daemon_to_subnet(&mut self, daemon: BreachDaemon) -> u32 {
        Self::apply_daemon_to_list(&mut self.subnet_daemons, daemon, None, &mut self.events)
    }

    /// Returns total active stack count of `daemon_id` affecting `target_id` (target + subnet).
    pub fn daemon_stacks_on_target(&self, target_id: u64, daemon_id: &str) -> u32 {
        let subnet: u32 = self
            .subnet_daemons
            .iter()
            .filter(|d| d.daemon.id == daemon_id)
            .map(|d| d.stacks)
            .sum();
        let target: u32 = self.target_daemons.get(&target_id).map_or(0, |list| {
            list.iter()
                .filter(|d| d.daemon.id == daemon_id)
                .map(|d| d.stacks)
                .sum()
        });
        subnet.saturating_add(target)
    }

    /// Computes effective RAM cost for `quickhack_id` against `target_id` after `BreachDaemon` discounts.
    pub fn effective_ram_cost(
        &self,
        quickhack_id: &str,
        target_id: u64,
    ) -> Result<f32, CyberwareError> {
        let spec = self
            .catalog
            .get(quickhack_id)
            .ok_or_else(|| CyberwareError::UnknownQuickhack(quickhack_id.to_string()))?;

        let mut flat_discount = 0.0_f32;
        let mut pct_discount = 0.0_f32;

        let target_list = self
            .target_daemons
            .get(&target_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        for active in self.subnet_daemons.iter().chain(target_list.iter()) {
            let matches = active.daemon.applies_to_tags.is_empty()
                || spec.category_tags.has_any(&active.daemon.applies_to_tags);
            if matches {
                let stacks = active.stacks.max(1) as f32;
                flat_discount += active.daemon.ram_cost_reduction_per_stack * stacks;
                pct_discount += active.daemon.ram_cost_pct_reduction_per_stack * stacks;
            }
        }

        pct_discount = pct_discount.clamp(0.0, 1.0);
        let scaled = spec.base_ram_cost * (1.0 - pct_discount);
        let reduced = (scaled - flat_discount).max(spec.min_ram_cost);
        Ok(reduced)
    }

    /// Returns remaining cooldown ticks for `quickhack_id`, if on cooldown.
    pub fn cooldown_remaining(&self, quickhack_id: &str) -> u32 {
        self.cooldowns.get(quickhack_id).copied().unwrap_or(0)
    }

    /// Queues `quickhack_id` onto `target_id`'s sequential upload queue, deducting discounted RAM.
    pub fn queue_quickhack(
        &mut self,
        target_id: u64,
        quickhack_id: &str,
    ) -> Result<f32, CyberwareError> {
        let spec = self
            .catalog
            .get(quickhack_id)
            .cloned()
            .ok_or_else(|| CyberwareError::UnknownQuickhack(quickhack_id.to_string()))?;

        let rem_cd = self.cooldown_remaining(quickhack_id);
        if rem_cd > 0 {
            return Err(CyberwareError::QuickhackOnCooldown(
                quickhack_id.to_string(),
                rem_cd,
            ));
        }

        let ram_cost = self.effective_ram_cost(quickhack_id, target_id)?;
        if self.current_ram + 1e-5 < ram_cost {
            return Err(CyberwareError::InsufficientRam {
                quickhack_id: quickhack_id.to_string(),
                required: ram_cost,
                available: self.current_ram,
            });
        }

        let max_q = self.max_queue_size_per_target;
        let existing_depth = self.target_queues.get(&target_id).map_or(0, |q| q.len());
        if existing_depth >= max_q {
            return Err(CyberwareError::TargetQueueFull {
                target_id,
                limit: max_q,
            });
        }

        let discount =
            (self.queue_upload_discount_per_item * existing_depth as f32).clamp(0.0, 0.75);
        let upload_ticks = if spec.upload_ticks == 0 {
            0
        } else {
            ((spec.upload_ticks as f32) * (1.0 - discount))
                .round()
                .max(1.0) as u32
        };

        let mut visited_targets = BTreeSet::new();
        visited_targets.insert(target_id);
        let remaining_hops = spec.contagion.as_ref().map_or(0, |c| c.max_hops);

        let queue = self
            .target_queues
            .entry(target_id)
            .or_insert_with(|| TargetHackQueue::new(target_id, max_q));
        queue.push(QueuedQuickhack {
            quickhack_id: spec.id.clone(),
            total_upload_ticks: upload_ticks,
            remaining_upload_ticks: upload_ticks,
            ram_paid: ram_cost,
            remaining_hops,
            visited_targets,
            is_propagated_hop: false,
        })?;
        let queue_depth = queue.len();

        self.current_ram = (self.current_ram - ram_cost).max(0.0);
        self.regen_pause_remaining = self.ram_regen_delay_ticks;
        if spec.cooldown_ticks > 0 {
            self.cooldowns.insert(spec.id.clone(), spec.cooldown_ticks);
        }

        self.events.push(QuickhackEvent::Queued {
            target_id,
            quickhack_id: spec.id,
            ram_cost,
            upload_ticks,
            queue_depth,
        });

        Ok(ram_cost)
    }

    fn tick_daemon_list(
        list: &mut Vec<ActiveBreachDaemon>,
        target_id: Option<u64>,
        events: &mut Vec<QuickhackEvent>,
    ) {
        list.retain_mut(|active| {
            if let Some(rem) = &mut active.remaining_ticks {
                if *rem <= 1 {
                    events.push(QuickhackEvent::DaemonExpired {
                        target_id,
                        daemon_id: active.daemon.id.clone(),
                    });
                    return false;
                }
                *rem -= 1;
            }
            true
        });
    }

    fn propagate_contagion_hop(
        &mut self,
        from_target: u64,
        completed: &QueuedQuickhack,
        spec: &QuickhackSpec,
        contagion: &ContagionSpec,
    ) {
        let Some(origin) = self.subnet_targets.get(&from_target).cloned() else {
            return;
        };
        let radius_sq = contagion.spread_radius_m * contagion.spread_radius_m;

        // Deterministic candidate collection ordered by `(already_infected, distance, target_id)`.
        let mut candidates: Vec<(bool, f32, u64)> = self
            .subnet_targets
            .values()
            .filter(|cand| {
                cand.target_id != from_target
                    && cand.alive
                    && cand.hackable
                    && !completed.visited_targets.contains(&cand.target_id)
            })
            .filter_map(|cand| {
                let dx = cand.position[0] - origin.position[0];
                let dy = cand.position[1] - origin.position[1];
                let dz = cand.position[2] - origin.position[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq <= radius_sq {
                    let infected = cand.active_tags.has_tag(&contagion.contagion_tag);
                    if contagion.prefer_uninfected && infected {
                        None
                    } else {
                        Some((infected, dist_sq.sqrt(), cand.target_id))
                    }
                } else {
                    None
                }
            })
            .collect();

        candidates.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut infected_count = 0_u32;
        let max_targets = contagion.targets_per_hop.max(1);
        let max_q = self.max_queue_size_per_target;

        for (_, dist_m, neighbor_id) in candidates {
            if infected_count >= max_targets {
                break;
            }
            let queue = self
                .target_queues
                .entry(neighbor_id)
                .or_insert_with(|| TargetHackQueue::new(neighbor_id, max_q));
            if queue.is_full() {
                continue;
            }

            let mut next_visited = completed.visited_targets.clone();
            next_visited.insert(neighbor_id);
            let next_hops = completed.remaining_hops.saturating_sub(1);

            if queue
                .push(QueuedQuickhack {
                    quickhack_id: spec.id.clone(),
                    total_upload_ticks: contagion.hop_upload_ticks,
                    remaining_upload_ticks: contagion.hop_upload_ticks,
                    ram_paid: 0.0,
                    remaining_hops: next_hops,
                    visited_targets: next_visited,
                    is_propagated_hop: true,
                })
                .is_ok()
            {
                infected_count += 1;
                self.events.push(QuickhackEvent::ContagionHop {
                    from_target,
                    to_target: neighbor_id,
                    quickhack_id: spec.id.clone(),
                    remaining_hops: next_hops,
                    distance_m: dist_m,
                });
            }
        }
    }

    /// Advances cooldowns, Breach daemon durations, RAM regeneration, all per-target upload queues,
    /// and deterministic Contagion hop propagation by 1 simulation tick.
    ///
    /// Returns `(target_id, completed_spec)` pairs in deterministic `target_id` order.
    pub fn step_tick(&mut self) -> Vec<(u64, QuickhackSpec)> {
        self.tick = self.tick.saturating_add(1);

        self.cooldowns.retain(|_, rem| {
            if *rem > 0 {
                *rem -= 1;
            }
            *rem > 0
        });

        Self::tick_daemon_list(&mut self.subnet_daemons, None, &mut self.events);
        let target_ids: Vec<u64> = self.target_daemons.keys().copied().collect();
        for tid in target_ids {
            if let Some(list) = self.target_daemons.get_mut(&tid) {
                Self::tick_daemon_list(list, Some(tid), &mut self.events);
                if list.is_empty() {
                    self.target_daemons.remove(&tid);
                }
            }
        }

        if self.regen_pause_remaining > 0 {
            self.regen_pause_remaining -= 1;
        } else {
            self.current_ram = (self.current_ram + self.ram_regen_per_tick).min(self.max_ram);
        }

        let mut completed_items: Vec<(u64, QueuedQuickhack)> = Vec::new();
        for (&target_id, queue) in &mut self.target_queues {
            if let Some(done) = queue.step_tick() {
                completed_items.push((target_id, done));
            }
        }
        self.target_queues.retain(|_, q| !q.is_empty());

        let mut completions = Vec::with_capacity(completed_items.len());
        for (target_id, completed) in completed_items {
            let Some(spec) = self.catalog.get(&completed.quickhack_id).cloned() else {
                continue;
            };
            self.events.push(QuickhackEvent::Completed {
                target_id,
                quickhack_id: spec.id.clone(),
                is_propagated_hop: completed.is_propagated_hop,
            });

            if let Some(contagion) = &spec.contagion {
                if let Some(node) = self.subnet_targets.get_mut(&target_id) {
                    node.active_tags.insert(contagion.contagion_tag.clone());
                }
                if completed.remaining_hops > 0 {
                    self.propagate_contagion_hop(target_id, &completed, &spec, contagion);
                }
            }
            completions.push((target_id, spec));
        }

        completions
    }

    /// Advances the cyberdeck by 1 tick and applies all completed quickhack `GameplayEffect`s onto
    /// matching target [`AbilitySystemComponent`]s.
    pub fn step_and_apply(
        &mut self,
        targets: &mut BTreeMap<u64, AbilitySystemComponent>,
    ) -> Vec<(u64, QuickhackSpec)> {
        for (&target_id, asc) in targets.iter() {
            if let Some(node) = self.subnet_targets.get_mut(&target_id) {
                node.active_tags = asc.effective_tags();
            }
        }

        let completions = self.step_tick();
        for (target_id, spec) in &completions {
            if let Some(target_asc) = targets.get_mut(target_id) {
                let ctx = EffectContext {
                    source_id: Some(format!("quickhack:{}", spec.id)),
                    source_tags: spec.category_tags.clone(),
                    ..EffectContext::default()
                };
                for eff in &spec.on_complete_effects {
                    target_asc.apply_effect_with_context(eff.clone(), &ctx);
                }
                if let Some(node) = self.subnet_targets.get_mut(target_id) {
                    node.active_tags = target_asc.effective_tags();
                }
            }
        }
        completions
    }
}

/// Entity archetype category for default time-dilation policy (`Mirrors TimeDilationHelper` roles).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TimeScaleCategory {
    Player,
    Enemy,
    Projectile,
    BossCounterSandevistan,
    Custom,
}

/// Timed per-entity time-scale override (`Mirrors TimeDilatable::SetIndividualTimeDilation`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimedTimeDilation {
    pub reason: String,
    pub scale: f32,
    pub ignore_global: bool,
    pub remaining_s: f32,
    /// If `true`, decays by `raw_dt`; if `false`, decays by the entity's `effective_dt`.
    pub use_real_time: bool,
}

/// Per-entity node in [`SandevistanTimeGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntityTimeNode {
    pub entity_id: u64,
    pub category: TimeScaleCategory,
    /// Persistent personal time-scale multiplier (`1.0` = unscaled).
    pub personal_time_scale: f32,
    /// If `true`, ignores `global_dilation` and uses `personal_time_scale` directly.
    pub ignore_global_dilation: bool,
    /// Optional absolute scale used whenever `global_dilation < 1.0`
    /// (e.g., `Some(0.20)` for projectiles or `Some(0.75)` for counter-Sandevistan bosses).
    pub dilated_override_scale: Option<f32>,
    /// Optional temporary timed override (e.g., Sandevistan player personal scale or quickhack slow).
    pub timed_override: Option<TimedTimeDilation>,
}

impl EntityTimeNode {
    /// Creates an entity time node with canonical defaults for `category`.
    pub fn with_category(entity_id: u64, category: TimeScaleCategory) -> Self {
        let dilated_override_scale = match category {
            TimeScaleCategory::Player => Some(0.90),
            TimeScaleCategory::Enemy | TimeScaleCategory::Custom => None,
            TimeScaleCategory::Projectile => Some(0.20),
            TimeScaleCategory::BossCounterSandevistan => Some(0.75),
        };
        Self {
            entity_id,
            category,
            personal_time_scale: 1.0,
            ignore_global_dilation: false,
            dilated_override_scale,
            timed_override: None,
        }
    }
}

/// Per-entity independent Sandevistan / Kerenzikov time-dilation graph
/// (`Mirrors TimeSystem` + `TimeDilatable` + `sandevistanVersusSandevistan`).
///
/// Tracks `global_dilation` alongside independent per-entity `personal_time_scale` and
/// counter-Sandevistan overrides so [`Self::effective_dt`] evaluates every entity at its
/// exact independent rate with deterministic duration decay.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SandevistanTimeGraph {
    pub global_dilation: f32,
    pub global_reason: Option<String>,
    pub global_remaining_s: Option<f32>,
    pub entities: BTreeMap<u64, EntityTimeNode>,
}

impl Default for SandevistanTimeGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl SandevistanTimeGraph {
    /// Creates an undilated `SandevistanTimeGraph` (`global_dilation = 1.0`).
    pub fn new() -> Self {
        Self {
            global_dilation: 1.0,
            global_reason: None,
            global_remaining_s: None,
            entities: BTreeMap::new(),
        }
    }

    /// Registers `entity_id` with default scaling policy for `category`.
    pub fn register_entity(&mut self, entity_id: u64, category: TimeScaleCategory) {
        self.entities.insert(
            entity_id,
            EntityTimeNode::with_category(entity_id, category),
        );
    }

    /// Removes `entity_id` from the time graph.
    pub fn unregister_entity(&mut self, entity_id: u64) -> Option<EntityTimeNode> {
        self.entities.remove(&entity_id)
    }

    /// Sets persistent `personal_time_scale` and `ignore_global_dilation` for `entity_id`.
    pub fn set_personal_time_scale(
        &mut self,
        entity_id: u64,
        personal_time_scale: f32,
        ignore_global_dilation: bool,
    ) {
        let node = self
            .entities
            .entry(entity_id)
            .or_insert_with(|| EntityTimeNode::with_category(entity_id, TimeScaleCategory::Custom));
        node.personal_time_scale = personal_time_scale.max(0.0);
        node.ignore_global_dilation = ignore_global_dilation;
    }

    /// Configures an absolute scale used only when global dilation is active (`global_dilation < 1.0`).
    pub fn set_dilated_override(&mut self, entity_id: u64, dilated_override_scale: Option<f32>) {
        let node = self
            .entities
            .entry(entity_id)
            .or_insert_with(|| EntityTimeNode::with_category(entity_id, TimeScaleCategory::Custom));
        node.dilated_override_scale = dilated_override_scale.map(|s| s.max(0.0));
    }

    /// Applies a temporary timed dilation override onto `entity_id`.
    pub fn apply_timed_override(&mut self, entity_id: u64, mut override_spec: TimedTimeDilation) {
        override_spec.scale = override_spec.scale.max(0.0);
        override_spec.remaining_s = override_spec.remaining_s.max(0.0);
        let node = self
            .entities
            .entry(entity_id)
            .or_insert_with(|| EntityTimeNode::with_category(entity_id, TimeScaleCategory::Custom));
        node.timed_override = if override_spec.remaining_s > 0.0 {
            Some(override_spec)
        } else {
            None
        };
    }

    /// Activates Sandevistan: sets `global_dilation` for `duration_s` real-time seconds while
    /// giving `player_id` an independent `player_time_scale` (e.g., `0.85..=1.0`).
    pub fn activate_sandevistan(
        &mut self,
        player_id: u64,
        global_dilation: f32,
        player_time_scale: f32,
        duration_s: f32,
    ) {
        let dur = duration_s.max(0.0);
        self.global_dilation = global_dilation.max(0.0);
        self.global_reason = Some("sandevistan".to_string());
        self.global_remaining_s = (dur > 0.0).then_some(dur);

        let player_node = self
            .entities
            .entry(player_id)
            .or_insert_with(|| EntityTimeNode::with_category(player_id, TimeScaleCategory::Player));
        player_node.timed_override = (dur > 0.0).then_some(TimedTimeDilation {
            reason: "sandevistan_player".to_string(),
            scale: player_time_scale.max(0.0),
            ignore_global: true,
            remaining_s: dur,
            use_real_time: true,
        });
    }

    /// Immediately ends active global dilation and removes `"sandevistan_player"` overrides.
    pub fn deactivate_global(&mut self) {
        self.global_dilation = 1.0;
        self.global_reason = None;
        self.global_remaining_s = None;
        for node in self.entities.values_mut() {
            if node
                .timed_override
                .as_ref()
                .is_some_and(|ov| ov.reason == "sandevistan_player")
            {
                node.timed_override = None;
            }
        }
    }

    /// Returns `true` when global dilation is active (`global_dilation < 0.9999`).
    pub fn is_global_dilated(&self) -> bool {
        self.global_dilation < 0.9999
    }

    /// Returns the effective time scale multiplier for `entity_id`.
    pub fn effective_time_scale(&self, entity_id: u64) -> f32 {
        let global = if self.global_dilation.is_finite() {
            self.global_dilation.max(0.0)
        } else {
            1.0
        };

        let Some(node) = self.entities.get(&entity_id) else {
            return global;
        };

        let scale = if let Some(ov) = &node.timed_override
            && ov.remaining_s > 0.0
        {
            if ov.ignore_global {
                ov.scale
            } else {
                global * ov.scale
            }
        } else if global < 0.9999
            && let Some(ovr) = node.dilated_override_scale
        {
            ovr
        } else if node.ignore_global_dilation {
            node.personal_time_scale
        } else {
            global * node.personal_time_scale
        };

        if scale.is_finite() {
            scale.max(0.0)
        } else {
            1.0
        }
    }

    /// Computes the exact independent simulation step `dt` for `entity_id`.
    pub fn effective_dt(&self, entity_id: u64, raw_dt: f32) -> f32 {
        if !raw_dt.is_finite() || raw_dt <= 0.0 {
            return 0.0;
        }
        raw_dt * self.effective_time_scale(entity_id)
    }

    /// Deterministically decays global and per-entity timed dilations by `raw_dt`.
    pub fn advance(&mut self, raw_dt: f32) {
        if !raw_dt.is_finite() || raw_dt <= 0.0 {
            return;
        }
        const EPS: f32 = 1e-5;

        let entity_ids: Vec<u64> = self.entities.keys().copied().collect();
        for id in entity_ids {
            let pre_scale = self.effective_time_scale(id);
            if let Some(node) = self.entities.get_mut(&id)
                && let Some(ov) = &mut node.timed_override
            {
                let decay = if ov.use_real_time {
                    raw_dt
                } else {
                    raw_dt * pre_scale
                };
                if ov.remaining_s <= decay + EPS {
                    node.timed_override = None;
                } else {
                    ov.remaining_s -= decay;
                }
            }
        }

        if let Some(rem) = self.global_remaining_s {
            if rem <= raw_dt + EPS {
                self.global_dilation = 1.0;
                self.global_reason = None;
                self.global_remaining_s = None;
            } else {
                self.global_remaining_s = Some(rem - raw_dt);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AttributeSet;

    fn test_asc() -> AbilitySystemComponent {
        let mut attrs = AttributeSet::new();
        attrs.define("Health", 200.0, 0.0, 1000.0);
        attrs.define("MaxHealth", 200.0, 1.0, 1000.0);
        attrs.bind_max_attribute("Health", "MaxHealth");
        attrs.define("Armor", 100.0, 0.0, 2000.0);
        attrs.define("MoveSpeed", 6.0, 0.0, 25.0);
        attrs.define("CritChance", 0.05, 0.0, 1.0);
        AbilitySystemComponent::new(attrs)
    }

    #[test]
    fn cyberware_capacity_and_os_mutual_exclusivity() {
        let mut asc = test_asc();
        let mut loadout = CyberwareLoadout::new(30);

        let sandevistan = CyberwareImplant::new(
            "militech_apogee",
            "Militech \"Apogee\" Sandevistan",
            CyberwareSlot::OperatingSystem,
            20,
        )
        .with_os_kind(OperatingSystemKind::Sandevistan)
        .with_modifier("CritChance", ModifierOp::Add, 0.15);

        let cyberdeck = CyberwareImplant::new(
            "tetratronic_rippler",
            "Tetratronic Rippler Mk.5",
            CyberwareSlot::OperatingSystem,
            16,
        )
        .with_os_kind(OperatingSystemKind::Cyberdeck);

        let berserk = CyberwareImplant::new(
            "biodyne_berserk",
            "Biodyne Berserk",
            CyberwareSlot::OperatingSystem,
            14,
        )
        .with_os_kind(OperatingSystemKind::Berserk);

        loadout.equip(sandevistan, &mut asc).unwrap();
        assert_eq!(loadout.allocated_capacity(), 20);
        assert_eq!(loadout.available_capacity(), 10);
        assert_eq!(
            loadout.active_os_kind(),
            Some(OperatingSystemKind::Sandevistan)
        );
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new(TAG_OS_SANDEVISTAN))
        );
        assert!((asc.attributes.current("CritChance").unwrap() - 0.20).abs() < 1e-6);

        // OS mutual exclusivity rejects Cyberdeck & Berserk while Sandevistan is equipped.
        assert_eq!(
            loadout.equip(cyberdeck.clone(), &mut asc).unwrap_err(),
            CyberwareError::OperatingSystemConflict {
                active: OperatingSystemKind::Sandevistan,
                attempted: OperatingSystemKind::Cyberdeck,
            }
        );
        assert_eq!(
            loadout.equip(berserk, &mut asc).unwrap_err(),
            CyberwareError::OperatingSystemConflict {
                active: OperatingSystemKind::Sandevistan,
                attempted: OperatingSystemKind::Berserk,
            }
        );

        // Subdermal Armor costing 12 exceeds remaining 10 capacity.
        let subdermal = CyberwareImplant::new(
            "subdermal_armor",
            "Subdermal Armor",
            CyberwareSlot::Integumentary,
            12,
        )
        .with_modifier("Armor", ModifierOp::Add, 150.0);
        assert_eq!(
            loadout.equip(subdermal.clone(), &mut asc).unwrap_err(),
            CyberwareError::CapacityExceeded {
                required: 12,
                available: 10,
                max_capacity: 30,
            }
        );

        // Atomic swap to Cyberdeck frees 4 capacity (20 -> 16), allowing Subdermal Armor (16 + 12 = 28 <= 30).
        let removed_os = loadout
            .replace_slot(CyberwareSlot::OperatingSystem, 0, cyberdeck, &mut asc)
            .unwrap()
            .unwrap();
        assert_eq!(removed_os.id, "militech_apogee");
        assert!(
            !asc.effective_tags()
                .has_tag(&GameplayTag::new(TAG_OS_SANDEVISTAN))
        );
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new(TAG_OS_CYBERDECK))
        );
        assert!((asc.attributes.current("CritChance").unwrap() - 0.05).abs() < 1e-6);

        loadout.equip(subdermal, &mut asc).unwrap();
        assert_eq!(loadout.allocated_capacity(), 28);
        assert_eq!(asc.attributes.current("Armor"), Some(250.0));
    }

    #[test]
    fn cyberware_pushes_and_revokes_locomotion_and_mantis_tags() {
        let mut asc = test_asc();
        let mut loadout = CyberwareLoadout::new(100);

        let double_jump_legs = CyberwareImplant::new(
            "reinforced_tendons",
            "Reinforced Tendons",
            CyberwareSlot::Legs,
            8,
        )
        .with_tag(TAG_MOVEMENT_DOUBLE_JUMP)
        .with_modifier("MoveSpeed", ModifierOp::Add, 0.5);

        let charge_jump_legs = CyberwareImplant::new(
            "fortified_ankles",
            "Fortified Ankles",
            CyberwareSlot::Legs,
            10,
        )
        .with_tag(TAG_MOVEMENT_CHARGE_JUMP)
        .with_modifier("Armor", ModifierOp::Add, 45.0);

        let hover_legs = CyberwareImplant::new(
            "hover_thrusters",
            "Hover Thrusters",
            CyberwareSlot::Legs,
            12,
        )
        .with_tag(TAG_MOVEMENT_AIR_HOVER);

        let mantis_blades =
            CyberwareImplant::new("mantis_blades", "Mantis Blades", CyberwareSlot::Arms, 20)
                .with_tag(TAG_MELEE_MANTIS_LEAP);

        loadout.equip(double_jump_legs, &mut asc).unwrap();
        loadout.equip(mantis_blades, &mut asc).unwrap();

        let tags = asc.effective_tags();
        assert!(tags.has_tag(&GameplayTag::new(TAG_MOVEMENT_DOUBLE_JUMP)));
        assert!(tags.has_tag(&GameplayTag::new(TAG_MELEE_MANTIS_LEAP)));
        assert!((asc.attributes.current("MoveSpeed").unwrap() - 6.5).abs() < 1e-6);

        // Swap legs -> ChargeJump; DoubleJump & +0.5 MoveSpeed vanish cleanly.
        loadout
            .replace_slot(CyberwareSlot::Legs, 0, charge_jump_legs, &mut asc)
            .unwrap();
        let tags = asc.effective_tags();
        assert!(!tags.has_tag(&GameplayTag::new(TAG_MOVEMENT_DOUBLE_JUMP)));
        assert!(tags.has_tag(&GameplayTag::new(TAG_MOVEMENT_CHARGE_JUMP)));
        assert!((asc.attributes.current("MoveSpeed").unwrap() - 6.0).abs() < 1e-6);
        assert_eq!(asc.attributes.current("Armor"), Some(145.0));

        // Swap legs -> AirHover; ChargeJump & +45 Armor vanish cleanly.
        loadout
            .replace_slot(CyberwareSlot::Legs, 0, hover_legs, &mut asc)
            .unwrap();
        let tags = asc.effective_tags();
        assert!(!tags.has_tag(&GameplayTag::new(TAG_MOVEMENT_CHARGE_JUMP)));
        assert!(tags.has_tag(&GameplayTag::new(TAG_MOVEMENT_AIR_HOVER)));
        assert_eq!(asc.attributes.current("Armor"), Some(100.0));

        // Unequip Mantis Blades; Melee.MantisLeap vanishes.
        loadout.unequip("mantis_blades", &mut asc).unwrap();
        assert!(
            !asc.effective_tags()
                .has_tag(&GameplayTag::new(TAG_MELEE_MANTIS_LEAP))
        );
    }

    #[test]
    fn cyberdeck_sequential_queue_breach_discount_and_cooldowns() {
        let mut deck = CyberdeckState::new(10.0, 0.5, 3);

        deck.register_quickhack(
            QuickhackSpec::new("short_circuit", "Short Circuit", 5.0, 2, 4)
                .with_min_ram_cost(1.0)
                .with_category_tag("Quickhack.Combat"),
        );
        deck.register_quickhack(
            QuickhackSpec::new("cyberware_malfunction", "Cyberware Malfunction", 4.0, 3, 2)
                .with_min_ram_cost(1.0)
                .with_category_tag("Quickhack.Control"),
        );

        // Apply 2 stacks of Breach Daemon (-1 RAM each for Combat quickhacks).
        let icepick =
            BreachDaemon::new("icepick", "ICEpick", 1.0, 3).with_target_tag("Quickhack.Combat");
        assert_eq!(deck.apply_breach_daemon_to_target(42, icepick.clone()), 1);
        assert_eq!(deck.apply_breach_daemon_to_target(42, icepick), 2);
        assert_eq!(deck.daemon_stacks_on_target(42, "icepick"), 2);

        // Short Circuit discounted 5.0 -> 3.0; Cyberware Malfunction remains 4.0.
        assert!((deck.effective_ram_cost("short_circuit", 42).unwrap() - 3.0).abs() < 1e-6);
        assert!(
            (deck
                .effective_ram_cost("cyberware_malfunction", 42)
                .unwrap()
                - 4.0)
                .abs()
                < 1e-6
        );

        // Queue Short Circuit then Cyberware Malfunction sequentially onto target 42.
        let paid_1 = deck.queue_quickhack(42, "short_circuit").unwrap();
        assert!((paid_1 - 3.0).abs() < 1e-6);
        assert!((deck.current_ram - 7.0).abs() < 1e-6);

        // Short Circuit is now on 4-tick cooldown.
        assert_eq!(
            deck.queue_quickhack(42, "short_circuit").unwrap_err(),
            CyberwareError::QuickhackOnCooldown("short_circuit".into(), 4)
        );

        let paid_2 = deck.queue_quickhack(42, "cyberware_malfunction").unwrap();
        assert!((paid_2 - 4.0).abs() < 1e-6);
        assert!((deck.current_ram - 3.0).abs() < 1e-6);

        // Tick 1: head (short_circuit) remaining 2 -> 1, queued item stays at 3.
        assert!(deck.step_tick().is_empty());
        let q = deck.target_queues.get(&42).unwrap();
        assert_eq!(q.queue[0].quickhack_id, "short_circuit");
        assert_eq!(q.queue[0].remaining_upload_ticks, 1);
        assert_eq!(q.queue[1].remaining_upload_ticks, 3);

        // Tick 2: short_circuit completes; cyberware_malfunction becomes active head at 3 ticks.
        let done_2 = deck.step_tick();
        assert_eq!(done_2.len(), 1);
        assert_eq!(done_2[0].1.id, "short_circuit");

        // Ticks 3, 4: still uploading cyberware_malfunction.
        assert!(deck.step_tick().is_empty());
        assert!(deck.step_tick().is_empty());

        // Tick 5: cyberware_malfunction completes and queue empties.
        let done_5 = deck.step_tick();
        assert_eq!(done_5.len(), 1);
        assert_eq!(done_5[0].1.id, "cyberware_malfunction");
        assert!(!deck.target_queues.contains_key(&42));
    }

    #[test]
    fn cyberdeck_contagion_deterministic_multi_hop_propagation() {
        let mut deck = CyberdeckState::new(20.0, 0.0, 2);

        let poison_dot = GameplayEffect {
            id: "contagion_poison".into(),
            duration: EffectDuration::Instant,
            period_ticks: None,
            modifiers: vec![AttributeModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: -25.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Status.Quickhack.ContagionPoison"]),
            max_stacks: 1,
        };

        deck.register_quickhack(
            QuickhackSpec::new("contagion", "Contagion", 4.0, 1, 1)
                .with_effect(poison_dot)
                .with_contagion(ContagionSpec {
                    spread_radius_m: 8.0,
                    max_hops: 2,
                    targets_per_hop: 1,
                    hop_upload_ticks: 1,
                    prefer_uninfected: true,
                    contagion_tag: GameplayTag::new("Status.Quickhack.ContagionPoison"),
                }),
        );

        // Chain topology: 1 -> 2 (5m) -> 3 (6m from 2, 11m from 1), plus out-of-range 4 (50m).
        deck.register_subnet_target(SubnetTarget::new(1, [0.0, 0.0, 0.0]));
        deck.register_subnet_target(SubnetTarget::new(2, [5.0, 0.0, 0.0]));
        deck.register_subnet_target(SubnetTarget::new(3, [11.0, 0.0, 0.0]));
        deck.register_subnet_target(SubnetTarget::new(4, [50.0, 0.0, 0.0]));

        let mut targets = BTreeMap::new();
        for id in [1, 2, 3, 4] {
            targets.insert(id, test_asc());
        }

        deck.queue_quickhack(1, "contagion").unwrap();

        // Tick 1: target 1 completes and hops to target 2 (distance 5m <= 8m).
        let c1 = deck.step_and_apply(&mut targets);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].0, 1);
        assert_eq!(targets[&1].attributes.current("Health"), Some(175.0));

        // Tick 2: target 2 completes and hops to target 3 (distance 6m <= 8m).
        let c2 = deck.step_and_apply(&mut targets);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].0, 2);
        assert_eq!(targets[&2].attributes.current("Health"), Some(175.0));

        // Tick 3: target 3 completes (remaining_hops == 0), target 4 untouched.
        let c3 = deck.step_and_apply(&mut targets);
        assert_eq!(c3.len(), 1);
        assert_eq!(c3[0].0, 3);
        assert_eq!(targets[&3].attributes.current("Health"), Some(175.0));
        assert_eq!(targets[&4].attributes.current("Health"), Some(200.0));

        let events = deck.drain_events();
        let hops: Vec<(u64, u64)> = events
            .iter()
            .filter_map(|e| match e {
                QuickhackEvent::ContagionHop {
                    from_target,
                    to_target,
                    ..
                } => Some((*from_target, *to_target)),
                _ => None,
            })
            .collect();
        assert_eq!(hops, vec![(1, 2), (2, 3)]);
    }

    #[test]
    fn sandevistan_time_graph_per_entity_scales_and_decay() {
        const PLAYER: u64 = 1;
        const ENEMY: u64 = 2;
        const PROJECTILE: u64 = 3;
        const BOSS: u64 = 4;

        let mut graph = SandevistanTimeGraph::new();
        graph.register_entity(PLAYER, TimeScaleCategory::Player);
        graph.register_entity(ENEMY, TimeScaleCategory::Enemy);
        graph.register_entity(PROJECTILE, TimeScaleCategory::Projectile);
        graph.register_entity(BOSS, TimeScaleCategory::BossCounterSandevistan);

        // Baseline: all entities tick at 1.0x.
        assert!((graph.effective_dt(PLAYER, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(ENEMY, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(PROJECTILE, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(BOSS, 1.0) - 1.0).abs() < 1e-6);

        // Activate Apogee Sandevistan: global 0.15, player 0.88, duration 3.0s.
        graph.activate_sandevistan(PLAYER, 0.15, 0.88, 3.0);
        assert!(graph.is_global_dilated());

        // Exact independent time scales for each archetype!
        assert!((graph.effective_dt(PLAYER, 1.0) - 0.88).abs() < 1e-6);
        assert!((graph.effective_dt(ENEMY, 1.0) - 0.15).abs() < 1e-6);
        assert!((graph.effective_dt(PROJECTILE, 1.0) - 0.20).abs() < 1e-6);
        assert!((graph.effective_dt(BOSS, 1.0) - 0.75).abs() < 1e-6);

        // Advance 2.5s: still dilated.
        graph.advance(2.5);
        assert!(graph.is_global_dilated());
        assert!((graph.effective_dt(ENEMY, 1.0) - 0.15).abs() < 1e-6);

        // Advance remaining 0.5s: deterministic duration decay restores all entities to 1.0.
        graph.advance(0.5);
        assert!(!graph.is_global_dilated());
        assert!((graph.effective_dt(PLAYER, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(ENEMY, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(PROJECTILE, 1.0) - 1.0).abs() < 1e-6);
        assert!((graph.effective_dt(BOSS, 1.0) - 1.0).abs() < 1e-6);
    }
}
