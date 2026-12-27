//! Level-indexed gear upgrade curves, rune/perk engraving sockets, GAS modifier
//! synthesis, and visual holster/draw socket mapping (`foreplay-rpg::perks_upgrades`).
//!
//! Clean-room `MPL-2.0` synthesis of remaining `AdventurerSInventoryKit` systems
//! (`Struct_MasterWeaponInfo::BaseDamageByLevel`, `Struct_MasterArmorInfo::ArmorByLevel`,
//! `UpgradeItemsByLevel`, `EngraveItemsByPerk`, `Struct_PerkInfo`, `BP_AttachItem` /
//! `Struct_WeaponSocketInfo`), upgraded for deterministic, exploit-free progression:
//! - [`GearUpgradeTable`] & [`UpgradeableItem`]: `+0..=max_tier` non-linear damage/armor/poise
//!   scaling curves, atomic material/currency costs, and deterministic `SplitMix64` upgrade
//!   rolls with optional failure/pity protection (`guaranteed_at_pity`).
//! - [`PerkSocket`], [`PerkDefinition`], [`PerkSlotColor`], [`PerkRegistry`], and
//!   [`SynthesizedPerkLoadout`]: Color/universal socket matching, unique-equipped perk cap
//!   (`max_active_stacks`), and aggregated stat + `foreplay-abilities` GAS modifier synthesis.
//! - [`EquipmentVisualMount`]: Maps equipped vs. holstered/sheathed items onto skeleton socket
//!   names (`hand_r` <-> `thigh_l_holster` / `spine_back_scabbard`) across combat draw/sheathe
//!   state transitions.

use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use foreplay_abilities::{
    AbilitySystemComponent, AttributeModifier, EffectContext, EffectDuration, GameplayEffect,
    GameplayTagContainer, ModifierOp,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::digest::Fnv1a64;
use crate::loot::DeterministicRng;
use crate::{EquipSlot, EquipmentSlots, Inventory, RpgError, SaveLedger};

/// Upper bound on upgrade table tier count to prevent unbounded allocations.
const MAX_UPGRADE_TABLE_TIER: u32 = 1_000;

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn aggregate_material_costs(costs: &[UpgradeMaterialCost]) -> BTreeMap<&str, u64> {
    let mut totals: BTreeMap<&str, u64> = BTreeMap::new();
    for mat in costs {
        let entry = totals.entry(mat.item_id.as_str()).or_insert(0);
        *entry = entry.saturating_add(u64::from(mat.quantity));
    }
    totals
}

/// Errors returned by [`perks_upgrades`](crate::perks_upgrades) operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum PerkUpgradeError {
    #[error("invalid gear upgrade curve: {0}")]
    InvalidUpgradeCurve(String),
    #[error("upgrade table `{expected_item_id}` does not match item `{item_id}`")]
    ItemTableMismatch {
        item_id: String,
        expected_item_id: String,
    },
    #[error("item `{item_id}` is already at max tier +{max_tier}")]
    AlreadyMaxTier {
        item_id: String,
        tier: u32,
        max_tier: u32,
    },
    #[error("missing upgrade tier +{tier} for item `{item_id}`")]
    MissingUpgradeTier { item_id: String, tier: u32 },
    #[error("insufficient currency: need {needed}, have {available}")]
    InsufficientCurrency { needed: u64, available: u64 },
    #[error("insufficient upgrade/engrave material `{item_id}`: need {needed}, have {available}")]
    InsufficientMaterial {
        item_id: String,
        needed: u32,
        available: u32,
    },
    #[error("perk socket index {index} out of bounds (socket count: {count})")]
    SocketIndexOutOfBounds { index: usize, count: usize },
    #[error(
        "perk socket {index} is locked until item tier +{required_tier} (current: +{current_tier})"
    )]
    SocketLocked {
        index: usize,
        required_tier: u32,
        current_tier: u32,
    },
    #[error("perk color {perk_color:?} does not match socket color {socket_color:?}")]
    SocketColorMismatch {
        socket_color: PerkSlotColor,
        perk_color: PerkSlotColor,
    },
    #[error("unknown perk `{0}` in PerkRegistry")]
    UnknownPerk(String),
    #[error("perk `{perk_id}` requires item tier +{required_tier} (current: +{current_tier})")]
    PerkTierRequirementUnmet {
        perk_id: String,
        required_tier: u32,
        current_tier: u32,
    },
    #[error("perk `{perk_id}` reached max active stack cap ({active_stacks}/{max_active_stacks})")]
    UniquePerkStackCapReached {
        perk_id: String,
        max_active_stacks: u32,
        active_stacks: u32,
    },
    #[error(transparent)]
    Inventory(#[from] RpgError),
}

// ============================================================================
// 1. Level-Indexed Gear Upgrade Curves (GearUpgradeTable, UpgradeableItem)
// ============================================================================

/// Combat & defensive gear stats evaluated at a discrete upgrade tier (`+0..=max_tier`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UpgradeCurveStats {
    pub damage: f64,
    pub armor: f64,
    pub poise: f64,
}

impl UpgradeCurveStats {
    /// Returns `true` if all stat components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.damage.is_finite() && self.armor.is_finite() && self.poise.is_finite()
    }

    /// Combines two stat blocks additively, sanitizing non-finite inputs to `0.0`.
    #[must_use]
    pub fn saturating_add(self, other: Self) -> Self {
        Self {
            damage: finite_or_zero(finite_or_zero(self.damage) + finite_or_zero(other.damage)),
            armor: finite_or_zero(finite_or_zero(self.armor) + finite_or_zero(other.armor)),
            poise: finite_or_zero(finite_or_zero(self.poise) + finite_or_zero(other.poise)),
        }
    }
}

/// Material reagent cost required to attempt an upgrade or rune engraving.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpgradeMaterialCost {
    pub item_id: String,
    pub quantity: u32,
}

/// Single tier specification inside a [`GearUpgradeTable`].
///
/// For `tier == 0`, `stats` holds base `+0` stats (costs/chances unused).
/// For `tier == k >= 1`, `currency_cost`, `materials`, `success_chance_bps`,
/// `pity_bonus_bps_per_fail`, and `guaranteed_at_pity` govern upgrading from `k - 1` to `k`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpgradeTierSpec {
    pub tier: u32,
    pub stats: UpgradeCurveStats,
    pub currency_cost: u64,
    #[serde(default)]
    pub materials: Vec<UpgradeMaterialCost>,
    /// Base success probability in basis points (`1..=10_000`, where `10_000` = `100.00%`).
    pub success_chance_bps: u16,
    /// Additional basis points added per consecutive failure on this item.
    #[serde(default)]
    pub pity_bonus_bps_per_fail: u16,
    /// When `Some(limit)` and `consecutive_failures >= limit`, the next attempt is guaranteed.
    #[serde(default)]
    pub guaranteed_at_pity: Option<u32>,
}

/// Parametric configuration for generating non-linear `+0..=max_tier` upgrade curves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NonlinearCurveParams {
    pub max_tier: u32,
    pub base_stats: UpgradeCurveStats,
    /// Total bonus added over `+0` at `+max_tier`.
    pub max_bonus_stats: UpgradeCurveStats,
    /// Non-linear exponent (`> 1.0` accelerates late-game tiers; `< 1.0` gives front-loaded diminishing returns).
    pub stat_exponent: f64,
    pub base_currency_cost: u64,
    pub currency_exponent: f64,
    pub material_item_id: Option<String>,
    pub base_material_qty: u32,
    pub material_growth_exponent: f64,
    /// Tiers `1..=guaranteed_safe_tiers` always have `10_000` bps (`100%`) success rate.
    pub guaranteed_safe_tiers: u32,
    /// Success rate in basis points (`1..=10_000`) at `+max_tier`.
    pub min_success_chance_bps: u16,
    pub pity_bonus_bps_per_fail: u16,
    pub guaranteed_at_pity: Option<u32>,
}

impl Default for NonlinearCurveParams {
    fn default() -> Self {
        Self {
            max_tier: 10,
            base_stats: UpgradeCurveStats {
                damage: 25.0,
                armor: 0.0,
                poise: 10.0,
            },
            max_bonus_stats: UpgradeCurveStats {
                damage: 75.0,
                armor: 0.0,
                poise: 30.0,
            },
            stat_exponent: 1.55,
            base_currency_cost: 50,
            currency_exponent: 1.75,
            material_item_id: Some("upgrade_stone".into()),
            base_material_qty: 1,
            material_growth_exponent: 1.35,
            guaranteed_safe_tiers: 3,
            min_success_chance_bps: 3_500,
            pity_bonus_bps_per_fail: 1_000,
            guaranteed_at_pity: Some(3),
        }
    }
}

/// Level-indexed upgrade progression table (`+0..=max_tier`) for an item archetype.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GearUpgradeTable {
    pub item_id: String,
    pub max_tier: u32,
    pub tiers: Vec<UpgradeTierSpec>,
}

impl GearUpgradeTable {
    /// Constructs a validated upgrade table with contiguous tiers `0..=max_tier`.
    pub fn new(
        item_id: impl Into<String>,
        mut tiers: Vec<UpgradeTierSpec>,
    ) -> Result<Self, PerkUpgradeError> {
        if tiers.is_empty() {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(
                "upgrade table must contain at least tier +0".into(),
            ));
        }
        if tiers.len() - 1 > MAX_UPGRADE_TABLE_TIER as usize {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(format!(
                "upgrade table exceeds max_tier limit ({MAX_UPGRADE_TABLE_TIER})"
            )));
        }
        tiers.sort_by_key(|t| t.tier);
        for (expected, spec) in tiers.iter_mut().enumerate() {
            if spec.tier != expected as u32 {
                return Err(PerkUpgradeError::InvalidUpgradeCurve(format!(
                    "expected contiguous tier +{expected}, found +{}",
                    spec.tier
                )));
            }
            if !spec.stats.is_finite() {
                return Err(PerkUpgradeError::InvalidUpgradeCurve(format!(
                    "tier +{expected} contains non-finite stats"
                )));
            }
            spec.success_chance_bps = spec.success_chance_bps.min(10_000);
            spec.pity_bonus_bps_per_fail = spec.pity_bonus_bps_per_fail.min(10_000);
            if expected > 0 && spec.success_chance_bps == 0 && spec.guaranteed_at_pity.is_none() {
                return Err(PerkUpgradeError::InvalidUpgradeCurve(format!(
                    "tier +{expected} has 0% success chance and no guaranteed_at_pity"
                )));
            }
        }
        let max_tier = (tiers.len() - 1) as u32;
        Ok(Self {
            item_id: item_id.into(),
            max_tier,
            tiers,
        })
    }

    /// Generates a deterministic non-linear upgrade table for `+0..=params.max_tier`.
    pub fn from_nonlinear_curve(
        item_id: impl Into<String>,
        params: NonlinearCurveParams,
    ) -> Result<Self, PerkUpgradeError> {
        if params.max_tier == 0 || params.max_tier > MAX_UPGRADE_TABLE_TIER {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(format!(
                "max_tier must be in 1..={MAX_UPGRADE_TABLE_TIER} for nonlinear upgrade curve"
            )));
        }
        if !params.base_stats.is_finite() || !params.max_bonus_stats.is_finite() {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(
                "base_stats and max_bonus_stats must be finite".into(),
            ));
        }
        if !params.stat_exponent.is_finite() || params.stat_exponent <= 0.0 {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(
                "stat_exponent must be finite and > 0.0".into(),
            ));
        }
        if !params.currency_exponent.is_finite() || params.currency_exponent <= 0.0 {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(
                "currency_exponent must be finite and > 0.0".into(),
            ));
        }
        if !params.material_growth_exponent.is_finite() || params.material_growth_exponent < 0.0 {
            return Err(PerkUpgradeError::InvalidUpgradeCurve(
                "material_growth_exponent must be finite and >= 0.0".into(),
            ));
        }

        let max_t = f64::from(params.max_tier);
        let min_bps = params.min_success_chance_bps.clamp(100, 10_000);
        let pity_bps = params.pity_bonus_bps_per_fail.min(10_000);
        let mut tiers = Vec::with_capacity((params.max_tier + 1) as usize);

        for t in 0..=params.max_tier {
            let norm = f64::from(t) / max_t;
            let stat_scale = norm.powf(params.stat_exponent);
            let round_4dp = |v: f64| {
                let scaled = (v * 10_000.0).round() / 10_000.0;
                if scaled.is_finite() { scaled } else { 0.0 }
            };
            let stats = UpgradeCurveStats {
                damage: round_4dp(
                    params.base_stats.damage + params.max_bonus_stats.damage * stat_scale,
                ),
                armor: round_4dp(
                    params.base_stats.armor + params.max_bonus_stats.armor * stat_scale,
                ),
                poise: round_4dp(
                    params.base_stats.poise + params.max_bonus_stats.poise * stat_scale,
                ),
            };

            if t == 0 {
                tiers.push(UpgradeTierSpec {
                    tier: 0,
                    stats,
                    currency_cost: 0,
                    materials: Vec::new(),
                    success_chance_bps: 10_000,
                    pity_bonus_bps_per_fail: 0,
                    guaranteed_at_pity: None,
                });
                continue;
            }

            let cost_factor = f64::from(t).powf(params.currency_exponent);
            let raw_currency = (params.base_currency_cost as f64) * cost_factor;
            let currency_cost = if raw_currency.is_finite() && raw_currency >= 0.0 {
                raw_currency.round().min(u64::MAX as f64) as u64
            } else {
                u64::MAX
            };

            let materials = match &params.material_item_id {
                Some(mat_id) if params.base_material_qty > 0 => {
                    let raw_qty = f64::from(params.base_material_qty)
                        * f64::from(t).powf(params.material_growth_exponent);
                    let qty = if raw_qty.is_finite() && raw_qty > 0.0 {
                        raw_qty.ceil().clamp(1.0, f64::from(u32::MAX)) as u32
                    } else {
                        u32::MAX
                    };
                    vec![UpgradeMaterialCost {
                        item_id: mat_id.clone(),
                        quantity: qty,
                    }]
                }
                _ => Vec::new(),
            };

            let success_chance_bps = if t <= params.guaranteed_safe_tiers {
                10_000
            } else {
                let risky_span = params
                    .max_tier
                    .saturating_sub(params.guaranteed_safe_tiers)
                    .max(1) as f64;
                let risky_progress = f64::from(t - params.guaranteed_safe_tiers) / risky_span;
                let drop = (10_000 - i32::from(min_bps)) as f64 * risky_progress;
                (10_000.0 - drop).round().clamp(100.0, 10_000.0) as u16
            };

            tiers.push(UpgradeTierSpec {
                tier: t,
                stats,
                currency_cost,
                materials,
                success_chance_bps,
                pity_bonus_bps_per_fail: pity_bps,
                guaranteed_at_pity: params.guaranteed_at_pity,
            });
        }

        Self::new(item_id, tiers)
    }

    /// Computes a deterministic 64-bit FNV-1a digest over this upgrade curve table.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("GearUpgradeTable");
        h.write_str(&self.item_id);
        h.write_u32(self.max_tier);
        h.write_usize(self.tiers.len());
        for spec in &self.tiers {
            h.write_u32(spec.tier);
            h.write_f64(finite_or_zero(spec.stats.damage));
            h.write_f64(finite_or_zero(spec.stats.armor));
            h.write_f64(finite_or_zero(spec.stats.poise));
            h.write_u64(spec.currency_cost);
            h.write_u16(spec.success_chance_bps.min(10_000));
            h.write_u16(spec.pity_bonus_bps_per_fail.min(10_000));
        }
        h.finish()
    }

    /// Returns gear stats at `tier` if `tier <= max_tier`.
    #[must_use]
    pub fn stats_at_tier(&self, tier: u32) -> Option<UpgradeCurveStats> {
        self.tiers.get(tier as usize).map(|s| s.stats)
    }

    /// Returns the tier specification required to upgrade from `current_tier` to `current_tier + 1`.
    pub fn cost_for_next_tier(
        &self,
        current_tier: u32,
    ) -> Result<&UpgradeTierSpec, PerkUpgradeError> {
        if current_tier >= self.max_tier {
            return Err(PerkUpgradeError::AlreadyMaxTier {
                item_id: self.item_id.clone(),
                tier: current_tier,
                max_tier: self.max_tier,
            });
        }
        let target_tier = current_tier + 1;
        self.tiers
            .get(target_tier as usize)
            .ok_or_else(|| PerkUpgradeError::MissingUpgradeTier {
                item_id: self.item_id.clone(),
                tier: target_tier,
            })
    }

    /// Computes effective success chance in basis points and whether pity guarantees success.
    pub fn effective_success_bps(
        &self,
        target_tier: u32,
        consecutive_failures: u32,
    ) -> Result<(u16, bool), PerkUpgradeError> {
        let spec = self.tiers.get(target_tier as usize).ok_or_else(|| {
            PerkUpgradeError::MissingUpgradeTier {
                item_id: self.item_id.clone(),
                tier: target_tier,
            }
        })?;
        let guaranteed = spec
            .guaranteed_at_pity
            .is_some_and(|pity| consecutive_failures >= pity);
        if guaranteed {
            return Ok((10_000, true));
        }
        let pity_bonus = u32::from(spec.pity_bonus_bps_per_fail.min(10_000))
            .saturating_mul(consecutive_failures);
        let eff = u32::from(spec.success_chance_bps.min(10_000))
            .saturating_add(pity_bonus)
            .min(10_000) as u16;
        Ok((eff, eff >= 10_000))
    }
}

/// Result summary emitted by [`UpgradeableItem::try_upgrade`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UpgradeAttemptOutcome {
    pub succeeded: bool,
    pub guaranteed_by_pity: bool,
    pub previous_tier: u32,
    pub new_tier: u32,
    pub consecutive_failures: u32,
    pub effective_chance_bps: u16,
    pub currency_spent: u64,
    pub materials_spent: Vec<UpgradeMaterialCost>,
    pub new_stats: UpgradeCurveStats,
}

// ============================================================================
// 2. Rune / Perk Engraving Sockets & GAS Modifier Synthesis
// ============================================================================

/// Socket color classification supporting color-matched and wildcard universal runes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PerkSlotColor {
    Red,
    Blue,
    Green,
    Yellow,
    Universal,
}

impl PerkSlotColor {
    /// Returns `true` if a perk of color `perk_color` can be engraved into a socket of `self`.
    ///
    /// [`PerkSlotColor::Universal`] matches any color from either side.
    #[must_use]
    pub const fn matches(self, perk_color: Self) -> bool {
        matches!(self, Self::Universal)
            || matches!(perk_color, Self::Universal)
            || matches!(
                (self, perk_color),
                (Self::Red, Self::Red)
                    | (Self::Blue, Self::Blue)
                    | (Self::Green, Self::Green)
                    | (Self::Yellow, Self::Yellow)
            )
    }
}

/// Static rune / perk definition stored in [`PerkRegistry`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerkDefinition {
    pub id: String,
    pub name: String,
    pub color: PerkSlotColor,
    /// Minimum item upgrade tier required before engraving this perk.
    #[serde(default)]
    pub required_item_tier: u32,
    /// Maximum simultaneous active stacks across the character's loadout (`1` = unique-equipped).
    pub max_active_stacks: u32,
    /// Stat modifiers synthesized onto `AbilitySystemComponent`.
    #[serde(default)]
    pub modifiers: Vec<AttributeModifier>,
    /// Gameplay tags granted while this perk is active.
    #[serde(default)]
    pub granted_tags: GameplayTagContainer,
    /// Optional engraving reagent cost consumed from `Inventory`.
    #[serde(default)]
    pub engrave_cost: Vec<UpgradeMaterialCost>,
}

/// Deterministic registry of all rune / perk definitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerkRegistry {
    pub perks: BTreeMap<String, PerkDefinition>,
}

impl PerkRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, mut def: PerkDefinition) {
        def.max_active_stacks = def.max_active_stacks.max(1);
        self.perks.insert(def.id.clone(), def);
    }

    #[must_use]
    pub fn get(&self, perk_id: &str) -> Option<&PerkDefinition> {
        self.perks.get(perk_id)
    }
}

/// Single engraving socket attached to an [`UpgradeableItem`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerkSocket {
    pub color: PerkSlotColor,
    /// Upgrade tier required to unlock this socket (`0` = unlocked at base `+0`).
    pub required_tier: u32,
    pub engraved_perk_id: Option<String>,
}

impl PerkSocket {
    /// Creates an immediately unlocked socket of `color`.
    #[must_use]
    pub const fn new(color: PerkSlotColor) -> Self {
        Self {
            color,
            required_tier: 0,
            engraved_perk_id: None,
        }
    }

    /// Creates a socket of `color` that unlocks when the item reaches `required_tier`.
    #[must_use]
    pub const fn unlocking_at(color: PerkSlotColor, required_tier: u32) -> Self {
        Self {
            color,
            required_tier,
            engraved_perk_id: None,
        }
    }
}

/// Stateful upgradable & engravable item instance.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpgradeableItem {
    pub instance_id: u64,
    pub item_id: String,
    pub equip_slot: Option<EquipSlot>,
    pub tier: u32,
    pub consecutive_failures: u32,
    /// Monotonic attempt counter salted into `SplitMix64` so smithing cannot be save-replayed identically.
    pub total_upgrade_attempts: u64,
    pub sockets: Vec<PerkSocket>,
}

impl UpgradeableItem {
    /// Creates a new `+0` [`UpgradeableItem`] with the specified sockets.
    #[must_use]
    pub fn new(
        instance_id: u64,
        item_id: impl Into<String>,
        equip_slot: Option<EquipSlot>,
        sockets: Vec<PerkSocket>,
    ) -> Self {
        Self {
            instance_id,
            item_id: item_id.into(),
            equip_slot,
            tier: 0,
            consecutive_failures: 0,
            total_upgrade_attempts: 0,
            sockets,
        }
    }

    /// Looks up current gear curve stats for `self.tier` from `table`.
    pub fn current_stats(
        &self,
        table: &GearUpgradeTable,
    ) -> Result<UpgradeCurveStats, PerkUpgradeError> {
        if table.item_id != self.item_id {
            return Err(PerkUpgradeError::ItemTableMismatch {
                item_id: self.item_id.clone(),
                expected_item_id: table.item_id.clone(),
            });
        }
        table
            .stats_at_tier(self.tier)
            .ok_or_else(|| PerkUpgradeError::MissingUpgradeTier {
                item_id: self.item_id.clone(),
                tier: self.tier,
            })
    }

    /// Computes a deterministic 64-bit FNV-1a digest over this upgradable item instance.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("UpgradeableItem");
        h.write_u64(self.instance_id);
        h.write_str(&self.item_id);
        match self.equip_slot {
            Some(slot) => {
                h.write_bool(true);
                h.write_str(slot.as_str());
            }
            None => h.write_bool(false),
        }
        h.write_u32(self.tier);
        h.write_u32(self.consecutive_failures);
        h.write_u64(self.total_upgrade_attempts);
        h.write_usize(self.sockets.len());
        for socket in &self.sockets {
            h.write_u8(socket.color as u8);
            h.write_u32(socket.required_tier);
            match &socket.engraved_perk_id {
                Some(pid) => {
                    h.write_bool(true);
                    h.write_str(pid);
                }
                None => h.write_bool(false),
            }
        }
        h.finish()
    }

    /// Atomically verifies currency & aggregated materials, consumes costs, and executes one
    /// deterministic smithing attempt against `table` with optional pity guarantee.
    pub fn try_upgrade(
        &mut self,
        table: &GearUpgradeTable,
        inventory: &mut Inventory,
        currency: &mut u64,
        base_seed: u64,
    ) -> Result<UpgradeAttemptOutcome, PerkUpgradeError> {
        if table.item_id != self.item_id {
            return Err(PerkUpgradeError::ItemTableMismatch {
                item_id: self.item_id.clone(),
                expected_item_id: table.item_id.clone(),
            });
        }

        let next_spec = table.cost_for_next_tier(self.tier)?;
        if *currency < next_spec.currency_cost {
            return Err(PerkUpgradeError::InsufficientCurrency {
                needed: next_spec.currency_cost,
                available: *currency,
            });
        }

        // Aggregate duplicate material lines so partial failures can never burn currency or items.
        let required_mats = aggregate_material_costs(&next_spec.materials);
        for (&mat_id, &needed) in &required_mats {
            let have = inventory.count(mat_id);
            if u64::from(have) < needed {
                return Err(PerkUpgradeError::InsufficientMaterial {
                    item_id: mat_id.to_string(),
                    needed: needed.min(u64::from(u32::MAX)) as u32,
                    available: have,
                });
            }
        }

        // Compute effective probability & pity check before mutating inventory/currency.
        let (effective_bps, guaranteed) =
            table.effective_success_bps(next_spec.tier, self.consecutive_failures)?;

        // Stage material deduction on a clone before committing currency and inventory atomically.
        let mut next_inv = inventory.clone();
        for (&mat_id, &needed) in &required_mats {
            let qty = needed.min(u64::from(u32::MAX)) as u32;
            next_inv.remove_item(mat_id, qty)?;
        }
        *inventory = next_inv;
        *currency = currency.saturating_sub(next_spec.currency_cost);

        self.total_upgrade_attempts = self.total_upgrade_attempts.saturating_add(1);
        let attempt_seed = base_seed
            ^ self.instance_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self
                .total_upgrade_attempts
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let roll_bps = (DeterministicRng::new(attempt_seed).next_u64() % 10_000) as u16;
        let succeeded = guaranteed || roll_bps < effective_bps;

        let previous_tier = self.tier;
        if succeeded {
            self.tier = next_spec.tier;
            self.consecutive_failures = 0;
        } else {
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        }

        let new_stats = self.current_stats(table)?;
        Ok(UpgradeAttemptOutcome {
            succeeded,
            guaranteed_by_pity: guaranteed,
            previous_tier,
            new_tier: self.tier,
            consecutive_failures: self.consecutive_failures,
            effective_chance_bps: effective_bps,
            currency_spent: next_spec.currency_cost,
            materials_spent: next_spec.materials.clone(),
            new_stats,
        })
    }

    /// Convenience wrapper deducting currency directly from `SaveLedger::gold`.
    pub fn try_upgrade_with_ledger(
        &mut self,
        table: &GearUpgradeTable,
        inventory: &mut Inventory,
        ledger: &mut SaveLedger,
        base_seed: u64,
    ) -> Result<UpgradeAttemptOutcome, PerkUpgradeError> {
        self.try_upgrade(table, inventory, &mut ledger.gold, base_seed)
    }

    /// Engraves `perk_id` into `socket_idx`, validating socket unlock tier, color/universal match,
    /// `max_active_stacks` unique-equipped cap across `self` and `other_equipped_items`, and
    /// optional reagent consumption.
    pub fn engrave_perk(
        &mut self,
        socket_idx: usize,
        perk_id: &str,
        registry: &PerkRegistry,
        other_equipped_items: &[&UpgradeableItem],
        inventory: Option<&mut Inventory>,
    ) -> Result<Option<String>, PerkUpgradeError> {
        let socket_count = self.sockets.len();
        let socket =
            self.sockets
                .get(socket_idx)
                .ok_or(PerkUpgradeError::SocketIndexOutOfBounds {
                    index: socket_idx,
                    count: socket_count,
                })?;
        if self.tier < socket.required_tier {
            return Err(PerkUpgradeError::SocketLocked {
                index: socket_idx,
                required_tier: socket.required_tier,
                current_tier: self.tier,
            });
        }

        let perk = registry
            .get(perk_id)
            .ok_or_else(|| PerkUpgradeError::UnknownPerk(perk_id.to_string()))?;

        if self.tier < perk.required_item_tier {
            return Err(PerkUpgradeError::PerkTierRequirementUnmet {
                perk_id: perk_id.to_string(),
                required_tier: perk.required_item_tier,
                current_tier: self.tier,
            });
        }
        if !socket.color.matches(perk.color) {
            return Err(PerkUpgradeError::SocketColorMismatch {
                socket_color: socket.color,
                perk_color: perk.color,
            });
        }

        // Count active stacks across self (excluding socket_idx being overwritten) and other loadout gear.
        let mut active_stacks: u32 = 0;
        for (idx, sock) in self.sockets.iter().enumerate() {
            if idx != socket_idx && sock.engraved_perk_id.as_deref() == Some(perk_id) {
                active_stacks = active_stacks.saturating_add(1);
            }
        }
        for other in other_equipped_items {
            if other.instance_id == self.instance_id {
                continue;
            }
            for sock in &other.sockets {
                if sock.engraved_perk_id.as_deref() == Some(perk_id) {
                    active_stacks = active_stacks.saturating_add(1);
                }
            }
        }
        if active_stacks >= perk.max_active_stacks {
            return Err(PerkUpgradeError::UniquePerkStackCapReached {
                perk_id: perk_id.to_string(),
                max_active_stacks: perk.max_active_stacks,
                active_stacks,
            });
        }

        if let Some(inv) = inventory {
            let required_mats = aggregate_material_costs(&perk.engrave_cost);
            for (&mat_id, &needed) in &required_mats {
                let have = inv.count(mat_id);
                if u64::from(have) < needed {
                    return Err(PerkUpgradeError::InsufficientMaterial {
                        item_id: mat_id.to_string(),
                        needed: needed.min(u64::from(u32::MAX)) as u32,
                        available: have,
                    });
                }
            }
            let mut next_inv = inv.clone();
            for (&mat_id, &needed) in &required_mats {
                let qty = needed.min(u64::from(u32::MAX)) as u32;
                next_inv.remove_item(mat_id, qty)?;
            }
            *inv = next_inv;
        }

        let prev = self.sockets[socket_idx]
            .engraved_perk_id
            .replace(perk_id.to_string());
        Ok(prev)
    }

    /// Clears `socket_idx` and returns the previously engraved perk ID, if any.
    pub fn remove_perk(&mut self, socket_idx: usize) -> Result<Option<String>, PerkUpgradeError> {
        let socket_count = self.sockets.len();
        let socket =
            self.sockets
                .get_mut(socket_idx)
                .ok_or(PerkUpgradeError::SocketIndexOutOfBounds {
                    index: socket_idx,
                    count: socket_count,
                })?;
        Ok(socket.engraved_perk_id.take())
    }
}

/// Maps [`UpgradeCurveStats`] fields onto `foreplay-abilities` attribute names.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GearAttributeMapping {
    pub damage_attribute: String,
    pub armor_attribute: String,
    pub poise_attribute: String,
}

impl Default for GearAttributeMapping {
    fn default() -> Self {
        Self {
            damage_attribute: "AttackPower".into(),
            armor_attribute: "DefensePower".into(),
            poise_attribute: "Poise".into(),
        }
    }
}

/// Synthesized gear upgrade stats + capped engraved perk modifiers ready for GAS application.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedPerkLoadout {
    pub total_gear_stats: UpgradeCurveStats,
    pub active_perk_counts: BTreeMap<String, u32>,
    /// Perks whose total equipped occurrences exceeded `max_active_stacks` and were capped.
    pub capped_perk_overflows: BTreeMap<String, u32>,
    pub modifiers: Vec<AttributeModifier>,
    pub aggregated_add: BTreeMap<String, f64>,
    pub aggregated_multiply: BTreeMap<String, f64>,
    pub granted_tags: GameplayTagContainer,
}

impl SynthesizedPerkLoadout {
    /// Aggregates upgrade tier stats and engraved perks across equipped items, enforcing
    /// `PerkDefinition::max_active_stacks` deterministically in slice order.
    #[must_use]
    pub fn synthesize_loadout(
        items: &[(&UpgradeableItem, &GearUpgradeTable)],
        perks: &PerkRegistry,
        attr_map: &GearAttributeMapping,
    ) -> Self {
        let mut out = Self::default();
        let mut overrides: BTreeMap<String, f64> = BTreeMap::new();

        for (item, table) in items {
            if let Ok(stats) = item.current_stats(table) {
                out.total_gear_stats = out.total_gear_stats.saturating_add(stats);
            }
            for socket in &item.sockets {
                if item.tier < socket.required_tier {
                    continue;
                }
                let Some(perk_id) = socket.engraved_perk_id.as_deref() else {
                    continue;
                };
                let Some(def) = perks.get(perk_id) else {
                    continue;
                };
                if item.tier < def.required_item_tier {
                    continue;
                }
                let count = out.active_perk_counts.entry(def.id.clone()).or_insert(0);
                if *count >= def.max_active_stacks {
                    *out.capped_perk_overflows.entry(def.id.clone()).or_insert(0) += 1;
                    continue;
                }
                *count += 1;

                for tag in def.granted_tags.iter() {
                    out.granted_tags.insert(tag.clone());
                }
                for m in &def.modifiers {
                    if !m.magnitude.is_finite() {
                        continue;
                    }
                    match m.op {
                        ModifierOp::Add => {
                            let entry = out.aggregated_add.entry(m.attribute.clone()).or_insert(0.0);
                            let next = *entry + m.magnitude;
                            if next.is_finite() {
                                *entry = next;
                            }
                        }
                        ModifierOp::Multiply => {
                            let entry = out
                                .aggregated_multiply
                                .entry(m.attribute.clone())
                                .or_insert(1.0);
                            let next = *entry * m.magnitude;
                            if next.is_finite() {
                                *entry = next;
                            }
                        }
                        ModifierOp::Override => {
                            overrides.insert(m.attribute.clone(), m.magnitude);
                        }
                    }
                }
            }
        }

        if out.total_gear_stats.damage.is_finite() && out.total_gear_stats.damage.abs() > f64::EPSILON
        {
            let entry = out
                .aggregated_add
                .entry(attr_map.damage_attribute.clone())
                .or_insert(0.0);
            let next = *entry + out.total_gear_stats.damage;
            if next.is_finite() {
                *entry = next;
            }
        }
        if out.total_gear_stats.armor.is_finite() && out.total_gear_stats.armor.abs() > f64::EPSILON
        {
            let entry = out
                .aggregated_add
                .entry(attr_map.armor_attribute.clone())
                .or_insert(0.0);
            let next = *entry + out.total_gear_stats.armor;
            if next.is_finite() {
                *entry = next;
            }
        }
        if out.total_gear_stats.poise.is_finite() && out.total_gear_stats.poise.abs() > f64::EPSILON
        {
            let entry = out
                .aggregated_add
                .entry(attr_map.poise_attribute.clone())
                .or_insert(0.0);
            let next = *entry + out.total_gear_stats.poise;
            if next.is_finite() {
                *entry = next;
            }
        }

        for (attribute, magnitude) in &out.aggregated_add {
            if magnitude.is_finite() && magnitude.abs() > f64::EPSILON {
                out.modifiers.push(AttributeModifier {
                    attribute: attribute.clone(),
                    op: ModifierOp::Add,
                    magnitude: *magnitude,
                });
            }
        }
        for (attribute, magnitude) in &out.aggregated_multiply {
            if magnitude.is_finite() && (*magnitude - 1.0).abs() > f64::EPSILON {
                out.modifiers.push(AttributeModifier {
                    attribute: attribute.clone(),
                    op: ModifierOp::Multiply,
                    magnitude: *magnitude,
                });
            }
        }
        for (attribute, magnitude) in overrides {
            if magnitude.is_finite() {
                out.modifiers.push(AttributeModifier {
                    attribute,
                    op: ModifierOp::Override,
                    magnitude,
                });
            }
        }

        out
    }

    /// Computes a deterministic 64-bit FNV-1a digest over synthesized gear stats, perks, and modifiers.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_str("SynthesizedPerkLoadout");
        h.write_f64(finite_or_zero(self.total_gear_stats.damage));
        h.write_f64(finite_or_zero(self.total_gear_stats.armor));
        h.write_f64(finite_or_zero(self.total_gear_stats.poise));
        h.write_usize(self.active_perk_counts.len());
        for (k, &v) in &self.active_perk_counts {
            h.write_str(k);
            h.write_u32(v);
        }
        h.write_usize(self.capped_perk_overflows.len());
        for (k, &v) in &self.capped_perk_overflows {
            h.write_str(k);
            h.write_u32(v);
        }
        h.write_usize(self.modifiers.len());
        for m in &self.modifiers {
            h.write_str(&m.attribute);
            h.write_u8(match m.op {
                ModifierOp::Add => 0,
                ModifierOp::Multiply => 1,
                ModifierOp::Override => 2,
            });
            h.write_f64(finite_or_zero(m.magnitude));
        }
        let tags: Vec<&str> = self.granted_tags.iter().map(|t| t.as_str()).collect();
        h.write_usize(tags.len());
        for tag in tags {
            h.write_str(tag);
        }
        h.finish()
    }

    /// Computes `(base + add) * mul - base` for `attribute`, returning `0.0` if non-finite.
    #[must_use]
    pub fn net_attribute_bonus(&self, attribute: &str, base_value: f64) -> f64 {
        if !base_value.is_finite() {
            return 0.0;
        }
        let add = finite_or_zero(self.aggregated_add.get(attribute).copied().unwrap_or(0.0));
        let mul = self
            .aggregated_multiply
            .get(attribute)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        finite_or_zero((base_value + add) * mul - base_value)
    }

    /// Builds an infinite [`GameplayEffect`] containing all synthesized modifiers and tags.
    #[must_use]
    pub fn to_gameplay_effect(&self, effect_id: impl Into<String>) -> GameplayEffect {
        GameplayEffect {
            id: effect_id.into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: self.modifiers.clone(),
            granted_tags: self.granted_tags.clone(),
            max_stacks: 1,
        }
    }

    /// Replaces any prior effect from `source_id` on `asc` with this synthesized loadout effect.
    pub fn apply_to_asc(
        &self,
        asc: &mut AbilitySystemComponent,
        source_id: &str,
        effect_id: impl Into<String>,
    ) {
        asc.remove_effects_by_source(source_id);
        if self.modifiers.is_empty() && self.granted_tags.is_empty() {
            return;
        }
        let ctx = EffectContext {
            source_id: Some(source_id.to_string()),
            ..EffectContext::default()
        };
        asc.apply_effect_with_context(self.to_gameplay_effect(effect_id), &ctx);
    }

    /// Removes all synthesized gear/perk effects matching `source_id` from `asc`.
    pub fn remove_from_asc(asc: &mut AbilitySystemComponent, source_id: &str) {
        asc.remove_effects_by_source(source_id);
    }
}

// ============================================================================
// 3. Visual Equipment & Holster Socket Mapper (EquipmentVisualMount)
// ============================================================================

/// Combat weapon draw/sheathe transition state driving holster vs. hand socket switching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum WeaponDrawState {
    #[default]
    Sheathed,
    Drawing {
        progress: f32,
    },
    Drawn,
    Sheathing {
        progress: f32,
    },
}

/// Skeleton socket mapping pairing combat-drawn and sheathed/holstered attach points.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocketAttachmentSpec {
    pub drawn_socket: String,
    pub holstered_socket: String,
    /// When `false`, the item remains mounted on `drawn_socket` regardless of draw/sheathe state.
    pub draw_affected: bool,
}

impl SocketAttachmentSpec {
    /// Creates a draw-responsive weapon/shield socket mapping (`hand` <-> `holster`/`scabbard`).
    #[must_use]
    pub fn weapon(drawn_socket: impl Into<String>, holstered_socket: impl Into<String>) -> Self {
        Self {
            drawn_socket: drawn_socket.into(),
            holstered_socket: holstered_socket.into(),
            draw_affected: true,
        }
    }

    /// Creates a static armor/accessory socket mapping unaffected by weapon draw transitions.
    #[must_use]
    pub fn armor(socket: impl Into<String>) -> Self {
        let name = socket.into();
        Self {
            drawn_socket: name.clone(),
            holstered_socket: name,
            draw_affected: false,
        }
    }
}

/// Resolved skeleton socket assignment for an equipped item at the current combat stance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveVisualAttachment {
    pub slot: EquipSlot,
    pub item_id: String,
    pub socket_name: String,
    pub is_drawn: bool,
}

/// Event emitted when an equipped item switches between skeleton sockets (e.g. holster -> hand).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisualSocketTransition {
    pub slot: EquipSlot,
    pub item_id: String,
    pub from_socket: String,
    pub to_socket: String,
    pub is_drawn: bool,
}

/// Maps equipped vs. holstered/sheathed items onto skeleton socket names (`hand_r` <->
/// `thigh_l_holster` / `spine_back_scabbard`) across combat draw/sheathe transitions.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EquipmentVisualMount {
    pub state: WeaponDrawState,
    /// Normalized montage progress threshold (`0.0..=1.0`) where weapon snaps between hand & holster.
    pub switch_threshold: f32,
    /// Duration in seconds of a full draw or sheathe animation transition.
    pub transition_duration_sec: f32,
    pub slot_sockets: BTreeMap<EquipSlot, SocketAttachmentSpec>,
    /// Per-item socket overrides (e.g., dagger -> `thigh_l_holster`, greatsword -> `spine_back_scabbard`).
    pub item_overrides: BTreeMap<String, SocketAttachmentSpec>,
    /// Last resolved socket per slot used to emit transition diffs.
    pub last_resolved_sockets: BTreeMap<EquipSlot, String>,
}

impl Default for EquipmentVisualMount {
    fn default() -> Self {
        Self::adventurer_default()
    }
}

impl EquipmentVisualMount {
    /// Standard adventurer skeleton socket layout (`hand_r` <-> `spine_back_scabbard`,
    /// `hand_l` <-> `thigh_l_holster`, plus armor & quickbar sockets).
    #[must_use]
    pub fn adventurer_default() -> Self {
        let mut slot_sockets = BTreeMap::new();
        slot_sockets.insert(
            EquipSlot::MainHand,
            SocketAttachmentSpec::weapon("hand_r", "spine_back_scabbard"),
        );
        slot_sockets.insert(
            EquipSlot::OffHand,
            SocketAttachmentSpec::weapon("hand_l", "thigh_l_holster"),
        );
        slot_sockets.insert(EquipSlot::Head, SocketAttachmentSpec::armor("head_socket"));
        slot_sockets.insert(
            EquipSlot::Chest,
            SocketAttachmentSpec::armor("torso_socket"),
        );
        slot_sockets.insert(EquipSlot::Legs, SocketAttachmentSpec::armor("legs_socket"));
        slot_sockets.insert(EquipSlot::Feet, SocketAttachmentSpec::armor("feet_socket"));
        slot_sockets.insert(
            EquipSlot::Accessory1,
            SocketAttachmentSpec::armor("ring_l_socket"),
        );
        slot_sockets.insert(
            EquipSlot::Accessory2,
            SocketAttachmentSpec::armor("amulet_socket"),
        );
        slot_sockets.insert(
            EquipSlot::Consumable1,
            SocketAttachmentSpec::armor("belt_l_pouch"),
        );
        slot_sockets.insert(
            EquipSlot::Consumable2,
            SocketAttachmentSpec::armor("belt_r_pouch"),
        );
        slot_sockets.insert(
            EquipSlot::Hands,
            SocketAttachmentSpec::armor("hands_socket"),
        );
        slot_sockets.insert(
            EquipSlot::Necklace,
            SocketAttachmentSpec::armor("necklace_socket"),
        );
        slot_sockets.insert(
            EquipSlot::Throwable,
            SocketAttachmentSpec::weapon("hand_r", "belt_throwable_holster"),
        );
        slot_sockets.insert(
            EquipSlot::Backpack,
            SocketAttachmentSpec::armor("backpack_socket"),
        );
        slot_sockets.insert(
            EquipSlot::Ammo,
            SocketAttachmentSpec::armor("quiver_socket"),
        );

        Self {
            state: WeaponDrawState::Sheathed,
            switch_threshold: 0.45,
            transition_duration_sec: 0.40,
            slot_sockets,
            item_overrides: BTreeMap::new(),
            last_resolved_sockets: BTreeMap::new(),
        }
    }

    /// Configures the default socket pair for an [`EquipSlot`].
    pub fn register_slot_socket(&mut self, slot: EquipSlot, spec: SocketAttachmentSpec) {
        self.slot_sockets.insert(slot, spec);
    }

    /// Configures a per-item socket override (e.g., sidearm/dagger on `thigh_l_holster`).
    pub fn register_item_override(
        &mut self,
        item_id: impl Into<String>,
        spec: SocketAttachmentSpec,
    ) {
        self.item_overrides.insert(item_id.into(), spec);
    }

    /// Returns `true` when draw-affected weapons should be attached to their hand/combat sockets.
    #[must_use]
    pub fn are_weapons_drawn(&self) -> bool {
        let threshold = if self.switch_threshold.is_finite() {
            self.switch_threshold.clamp(0.0, 1.0)
        } else {
            0.45
        };
        match self.state {
            WeaponDrawState::Sheathed => false,
            WeaponDrawState::Drawn => true,
            WeaponDrawState::Drawing { progress } => progress.is_finite() && progress >= threshold,
            WeaponDrawState::Sheathing { progress } => progress.is_finite() && progress < threshold,
        }
    }

    /// Starts transitioning from holstered/sheathed into combat drawn stance.
    pub fn begin_draw(&mut self) {
        match self.state {
            WeaponDrawState::Drawn | WeaponDrawState::Drawing { .. } => {}
            WeaponDrawState::Sheathed => {
                self.state = WeaponDrawState::Drawing { progress: 0.0 };
            }
            WeaponDrawState::Sheathing { progress } => {
                self.state = WeaponDrawState::Drawing {
                    progress: (1.0 - progress).clamp(0.0, 1.0),
                };
            }
        }
    }

    /// Starts transitioning from drawn stance back to holstered/sheathed sockets.
    pub fn begin_sheathe(&mut self) {
        match self.state {
            WeaponDrawState::Sheathed | WeaponDrawState::Sheathing { .. } => {}
            WeaponDrawState::Drawn => {
                self.state = WeaponDrawState::Sheathing { progress: 0.0 };
            }
            WeaponDrawState::Drawing { progress } => {
                self.state = WeaponDrawState::Sheathing {
                    progress: (1.0 - progress).clamp(0.0, 1.0),
                };
            }
        }
    }

    /// Immediately sets combat draw state without an animation transition.
    pub fn set_drawn_immediate(&mut self, drawn: bool) {
        self.state = if drawn {
            WeaponDrawState::Drawn
        } else {
            WeaponDrawState::Sheathed
        };
    }

    /// Advances draw/sheathe transition progress by `dt` and returns any socket change events.
    pub fn tick_and_sync(
        &mut self,
        dt: f32,
        equipment: &EquipmentSlots,
    ) -> Vec<VisualSocketTransition> {
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let dur = if self.transition_duration_sec.is_finite() {
            self.transition_duration_sec.max(1e-4)
        } else {
            0.40
        };
        let delta = dt / dur;

        self.state = match self.state {
            WeaponDrawState::Drawing { progress } => {
                let next = progress + delta;
                if next >= 1.0 {
                    WeaponDrawState::Drawn
                } else {
                    WeaponDrawState::Drawing { progress: next }
                }
            }
            WeaponDrawState::Sheathing { progress } => {
                let next = progress + delta;
                if next >= 1.0 {
                    WeaponDrawState::Sheathed
                } else {
                    WeaponDrawState::Sheathing { progress: next }
                }
            }
            other => other,
        };

        self.sync_with_equipment(equipment)
    }

    /// Synchronizes `last_resolved_sockets` against `equipment`, emitting socket transition diffs.
    pub fn sync_with_equipment(
        &mut self,
        equipment: &EquipmentSlots,
    ) -> Vec<VisualSocketTransition> {
        let resolved = self.resolve_attachments(equipment);
        let mut transitions = Vec::new();
        let mut next_map = BTreeMap::new();

        for att in resolved {
            if let Some(prev_socket) = self.last_resolved_sockets.get(&att.slot)
                && prev_socket != &att.socket_name
            {
                transitions.push(VisualSocketTransition {
                    slot: att.slot,
                    item_id: att.item_id.clone(),
                    from_socket: prev_socket.clone(),
                    to_socket: att.socket_name.clone(),
                    is_drawn: att.is_drawn,
                });
            }
            next_map.insert(att.slot, att.socket_name);
        }

        self.last_resolved_sockets = next_map;
        transitions
    }

    /// Resolves the active skeleton socket for every equipped item in `equipment`.
    #[must_use]
    pub fn resolve_attachments(&self, equipment: &EquipmentSlots) -> Vec<ActiveVisualAttachment> {
        let drawn = self.are_weapons_drawn();
        let mut out = Vec::with_capacity(equipment.equipped.len());

        for (&slot, item_id) in &equipment.equipped {
            if let Some(spec) = self
                .item_overrides
                .get(item_id)
                .or_else(|| self.slot_sockets.get(&slot))
            {
                let item_drawn = spec.draw_affected && drawn;
                let socket_name = if item_drawn {
                    spec.drawn_socket.clone()
                } else {
                    spec.holstered_socket.clone()
                };
                out.push(ActiveVisualAttachment {
                    slot,
                    item_id: item_id.clone(),
                    socket_name,
                    is_drawn: item_drawn,
                });
            }
        }
        out
    }

    /// Returns the currently active skeleton socket name for `slot`, if equipped and mapped.
    #[must_use]
    pub fn active_socket_for(&self, slot: EquipSlot, equipment: &EquipmentSlots) -> Option<String> {
        let item_id = equipment.equipped.get(&slot)?;
        let spec = self
            .item_overrides
            .get(item_id)
            .or_else(|| self.slot_sockets.get(&slot))?;
        let item_drawn = spec.draw_affected && self.are_weapons_drawn();
        Some(if item_drawn {
            spec.drawn_socket.clone()
        } else {
            spec.holstered_socket.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ItemCatalog, ItemCategory, ItemDef, ItemRarity};
    use foreplay_abilities::{AttributeSet, GameplayTag};

    fn upgrade_test_catalog() -> ItemCatalog {
        let mut cat = ItemCatalog::new();
        cat.register(ItemDef {
            id: "upgrade_stone".into(),
            name: "Whetstone Shard".into(),
            category: ItemCategory::Material,
            rarity: ItemRarity::Common,
            max_stack: 99,
            weight: 0.1,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
        cat.register(ItemDef {
            id: "sun_gem".into(),
            name: "Solar Ember".into(),
            category: ItemCategory::Material,
            rarity: ItemRarity::Rare,
            max_stack: 20,
            weight: 0.2,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
        cat.register(ItemDef {
            id: "spartan_sword".into(),
            name: "Spartan Kopis".into(),
            category: ItemCategory::Weapon,
            rarity: ItemRarity::Epic,
            max_stack: 1,
            weight: 3.5,
            equip_slot: Some(EquipSlot::MainHand),
            equip_effects: vec![],
            granted_ability: None,
        });
        cat.register(ItemDef {
            id: "sidearm_dagger".into(),
            name: "Assassin Dirk".into(),
            category: ItemCategory::Weapon,
            rarity: ItemRarity::Rare,
            max_stack: 1,
            weight: 1.0,
            equip_slot: Some(EquipSlot::OffHand),
            equip_effects: vec![],
            granted_ability: None,
        });
        cat.register(ItemDef {
            id: "spartan_cuirass".into(),
            name: "Bronze Cuirass".into(),
            category: ItemCategory::Armor,
            rarity: ItemRarity::Rare,
            max_stack: 1,
            weight: 8.0,
            equip_slot: Some(EquipSlot::Chest),
            equip_effects: vec![],
            granted_ability: None,
        });
        cat
    }

    #[test]
    fn nonlinear_gear_upgrade_curve_and_pity_guarantee_are_deterministic() {
        let cat = upgrade_test_catalog();
        let table = GearUpgradeTable::from_nonlinear_curve(
            "spartan_sword",
            NonlinearCurveParams {
                max_tier: 5,
                base_stats: UpgradeCurveStats {
                    damage: 20.0,
                    armor: 0.0,
                    poise: 5.0,
                },
                max_bonus_stats: UpgradeCurveStats {
                    damage: 100.0,
                    armor: 0.0,
                    poise: 25.0,
                },
                stat_exponent: 2.0,
                base_currency_cost: 100,
                currency_exponent: 1.5,
                material_item_id: Some("upgrade_stone".into()),
                base_material_qty: 1,
                material_growth_exponent: 1.0,
                guaranteed_safe_tiers: 1,
                min_success_chance_bps: 4_000,
                pity_bonus_bps_per_fail: 0,
                guaranteed_at_pity: Some(2),
            },
        )
        .unwrap();

        // Check non-linear curve convexity: +0=20, +1=24, +5=120.
        assert!((table.stats_at_tier(0).unwrap().damage - 20.0).abs() < 1e-6);
        assert!((table.stats_at_tier(1).unwrap().damage - 24.0).abs() < 1e-6);
        assert!((table.stats_at_tier(5).unwrap().damage - 120.0).abs() < 1e-6);

        // Explicit table with 0% base success and guaranteed_at_pity = 2 to prove exact pity trigger.
        let harsh_table = GearUpgradeTable::new(
            "spartan_sword",
            vec![
                UpgradeTierSpec {
                    tier: 0,
                    stats: UpgradeCurveStats {
                        damage: 20.0,
                        armor: 0.0,
                        poise: 5.0,
                    },
                    currency_cost: 0,
                    materials: vec![],
                    success_chance_bps: 10_000,
                    pity_bonus_bps_per_fail: 0,
                    guaranteed_at_pity: None,
                },
                UpgradeTierSpec {
                    tier: 1,
                    stats: UpgradeCurveStats {
                        damage: 35.0,
                        armor: 0.0,
                        poise: 12.0,
                    },
                    currency_cost: 100,
                    materials: vec![UpgradeMaterialCost {
                        item_id: "upgrade_stone".into(),
                        quantity: 2,
                    }],
                    success_chance_bps: 0, // 0% base chance; only pity guarantees!
                    pity_bonus_bps_per_fail: 0,
                    guaranteed_at_pity: Some(2),
                },
            ],
        )
        .unwrap();

        let mut inv = Inventory::new(10, 100.0);
        inv.add_item("upgrade_stone", 7, &cat).unwrap();
        let mut ledger = SaveLedger::new();
        ledger.gold = 350;

        let mut sword =
            UpgradeableItem::new(42, "spartan_sword", Some(EquipSlot::MainHand), vec![]);

        // Insufficient currency is rejected atomically without consuming materials.
        let mut broke_gold = 50;
        assert!(matches!(
            sword.try_upgrade(&harsh_table, &mut inv, &mut broke_gold, 12345),
            Err(PerkUpgradeError::InsufficientCurrency { .. })
        ));
        assert_eq!(inv.count("upgrade_stone"), 7);
        assert_eq!(broke_gold, 50);

        // Attempt 1 & 2 fail and advance pity counter; attempt 3 is guaranteed by pity!
        let mut inv_clone = inv.clone();
        let mut ledger_clone = ledger.clone();
        let mut sword_clone = sword.clone();

        let out1 = sword
            .try_upgrade_with_ledger(&harsh_table, &mut inv, &mut ledger, 99_999)
            .unwrap();
        let out1_clone = sword_clone
            .try_upgrade_with_ledger(&harsh_table, &mut inv_clone, &mut ledger_clone, 99_999)
            .unwrap();
        assert_eq!(out1, out1_clone);
        assert!(!out1.succeeded);
        assert_eq!(out1.consecutive_failures, 1);

        let out2 = sword
            .try_upgrade_with_ledger(&harsh_table, &mut inv, &mut ledger, 99_999)
            .unwrap();
        assert!(!out2.succeeded);
        assert_eq!(out2.consecutive_failures, 2);

        let out3 = sword
            .try_upgrade_with_ledger(&harsh_table, &mut inv, &mut ledger, 99_999)
            .unwrap();
        assert!(out3.succeeded);
        assert!(out3.guaranteed_by_pity);
        assert_eq!(out3.new_tier, 1);
        assert_eq!(sword.consecutive_failures, 0);
        assert_eq!(ledger.gold, 50);
        assert_eq!(inv.count("upgrade_stone"), 1);
        assert!((sword.current_stats(&harsh_table).unwrap().damage - 35.0).abs() < 1e-6);

        // Next upgrade past max_tier is cleanly rejected.
        assert!(matches!(
            sword.try_upgrade_with_ledger(&harsh_table, &mut inv, &mut ledger, 99_999),
            Err(PerkUpgradeError::AlreadyMaxTier { max_tier: 1, .. })
        ));
    }

    #[test]
    fn tier_locked_socket_overflow_cap_and_json_roundtrip() {
        let mut perks = PerkRegistry::new();
        perks.register(PerkDefinition {
            id: "unique_fury".into(),
            name: "Unique Fury".into(),
            color: PerkSlotColor::Red,
            required_item_tier: 1,
            max_active_stacks: 1,
            modifiers: vec![AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: 50.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Perk.UniqueFury"]),
            engrave_cost: vec![],
        });

        let mut item_a = UpgradeableItem::new(
            101,
            "spartan_sword",
            Some(EquipSlot::MainHand),
            vec![PerkSocket::unlocking_at(PerkSlotColor::Universal, 1)],
        );
        // Socket locked at +0.
        assert!(matches!(
            item_a.engrave_perk(0, "unique_fury", &perks, &[], None),
            Err(PerkUpgradeError::SocketLocked {
                required_tier: 1,
                current_tier: 0,
                ..
            })
        ));

        item_a.tier = 1;
        item_a
            .engrave_perk(0, "unique_fury", &perks, &[], None)
            .unwrap();

        // Equipping a second pre-engraved copy of unique_fury caps at 1 active stack in synthesis.
        let mut item_b = UpgradeableItem::new(
            102,
            "sidearm_dagger",
            Some(EquipSlot::OffHand),
            vec![PerkSocket::unlocking_at(PerkSlotColor::Universal, 1)],
        );
        item_b.tier = 1;
        item_b
            .engrave_perk(0, "unique_fury", &perks, &[], None)
            .unwrap();

        let table_a = GearUpgradeTable::from_nonlinear_curve(
            "spartan_sword",
            NonlinearCurveParams::default(),
        )
        .unwrap();
        let table_b = GearUpgradeTable::from_nonlinear_curve(
            "sidearm_dagger",
            NonlinearCurveParams {
                base_stats: UpgradeCurveStats {
                    damage: 10.0,
                    armor: 0.0,
                    poise: 2.0,
                },
                max_bonus_stats: UpgradeCurveStats {
                    damage: 20.0,
                    armor: 0.0,
                    poise: 5.0,
                },
                ..NonlinearCurveParams::default()
            },
        )
        .unwrap();

        let synth = SynthesizedPerkLoadout::synthesize_loadout(
            &[(&item_a, &table_a), (&item_b, &table_b)],
            &perks,
            &GearAttributeMapping::default(),
        );
        assert_eq!(synth.active_perk_counts.get("unique_fury"), Some(&1));
        assert_eq!(synth.capped_perk_overflows.get("unique_fury"), Some(&1));

        let json = serde_json::to_string(&(&table_a, &item_a, &synth)).unwrap();
        let (t2, i2, s2): (GearUpgradeTable, UpgradeableItem, SynthesizedPerkLoadout) =
            serde_json::from_str(&json).unwrap();
        assert_eq!(table_a, t2);
        assert_eq!(item_a, i2);
        assert_eq!(synth, s2);
    }

    #[test]
    fn perk_sockets_color_matching_unique_cap_and_gas_synthesis() {
        let cat = upgrade_test_catalog();
        let mut inv = Inventory::new(10, 100.0);
        inv.add_item("sun_gem", 2, &cat).unwrap();

        let mut perks = PerkRegistry::new();
        perks.register(PerkDefinition {
            id: "perk_solar_cleave".into(),
            name: "Solar Cleave".into(),
            color: PerkSlotColor::Red,
            required_item_tier: 0,
            max_active_stacks: 1, // Unique-equipped!
            modifiers: vec![
                AttributeModifier {
                    attribute: "AttackPower".into(),
                    op: ModifierOp::Multiply,
                    magnitude: 1.25,
                },
                AttributeModifier {
                    attribute: "CritChance".into(),
                    op: ModifierOp::Add,
                    magnitude: 0.15,
                },
            ],
            granted_tags: GameplayTagContainer::from_strs(&["Perk.SolarCleave"]),
            engrave_cost: vec![UpgradeMaterialCost {
                item_id: "sun_gem".into(),
                quantity: 1,
            }],
        });
        perks.register(PerkDefinition {
            id: "perk_iron_ward".into(),
            name: "Iron Ward".into(),
            color: PerkSlotColor::Universal,
            required_item_tier: 0,
            max_active_stacks: 2,
            modifiers: vec![AttributeModifier {
                attribute: "DefensePower".into(),
                op: ModifierOp::Add,
                magnitude: 12.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Perk.IronWard"]),
            engrave_cost: vec![],
        });

        let sword_table = GearUpgradeTable::from_nonlinear_curve(
            "spartan_sword",
            NonlinearCurveParams {
                max_tier: 3,
                base_stats: UpgradeCurveStats {
                    damage: 20.0,
                    armor: 0.0,
                    poise: 5.0,
                },
                max_bonus_stats: UpgradeCurveStats {
                    damage: 30.0,
                    armor: 0.0,
                    poise: 5.0,
                },
                ..NonlinearCurveParams::default()
            },
        )
        .unwrap();
        let armor_table = GearUpgradeTable::from_nonlinear_curve(
            "spartan_cuirass",
            NonlinearCurveParams {
                max_tier: 3,
                base_stats: UpgradeCurveStats {
                    damage: 0.0,
                    armor: 15.0,
                    poise: 20.0,
                },
                max_bonus_stats: UpgradeCurveStats {
                    damage: 0.0,
                    armor: 30.0,
                    poise: 10.0,
                },
                ..NonlinearCurveParams::default()
            },
        )
        .unwrap();

        let mut sword = UpgradeableItem::new(
            1,
            "spartan_sword",
            Some(EquipSlot::MainHand),
            vec![
                PerkSocket::new(PerkSlotColor::Blue),
                PerkSocket::new(PerkSlotColor::Red),
            ],
        );
        let mut cuirass = UpgradeableItem::new(
            2,
            "spartan_cuirass",
            Some(EquipSlot::Chest),
            vec![PerkSocket::new(PerkSlotColor::Universal)],
        );

        // Red perk rejected in Blue socket without consuming sun_gem.
        assert!(matches!(
            sword.engrave_perk(0, "perk_solar_cleave", &perks, &[&cuirass], Some(&mut inv)),
            Err(PerkUpgradeError::SocketColorMismatch { .. })
        ));
        assert_eq!(inv.count("sun_gem"), 2);

        // Red perk succeeds in Red socket, consuming 1 sun_gem.
        sword
            .engrave_perk(1, "perk_solar_cleave", &perks, &[&cuirass], Some(&mut inv))
            .unwrap();
        assert_eq!(inv.count("sun_gem"), 1);

        // Universal socket on cuirass matches Red perk, BUT max_active_stacks == 1 blocks a 2nd copy!
        assert!(matches!(
            cuirass.engrave_perk(0, "perk_solar_cleave", &perks, &[&sword], Some(&mut inv)),
            Err(PerkUpgradeError::UniquePerkStackCapReached {
                max_active_stacks: 1,
                active_stacks: 1,
                ..
            })
        ));
        assert_eq!(inv.count("sun_gem"), 1);

        // Universal perk fits into Blue socket and Universal socket cleanly.
        sword
            .engrave_perk(0, "perk_iron_ward", &perks, &[&cuirass], Some(&mut inv))
            .unwrap();
        cuirass
            .engrave_perk(0, "perk_iron_ward", &perks, &[&sword], Some(&mut inv))
            .unwrap();

        // Synthesize loadout onto AbilitySystemComponent:
        // Base AttackPower=10 + Sword(20) = 30 * 1.25 = 37.5
        // Base DefensePower=5 + Cuirass(15) + 2*IronWard(24) = 44.0
        let loadout = SynthesizedPerkLoadout::synthesize_loadout(
            &[(&sword, &sword_table), (&cuirass, &armor_table)],
            &perks,
            &GearAttributeMapping::default(),
        );
        let mut attrs = AttributeSet::new();
        attrs.define("AttackPower", 10.0, 0.0, 1000.0);
        attrs.define("DefensePower", 5.0, 0.0, 1000.0);
        attrs.define("Poise", 0.0, 0.0, 1000.0);
        attrs.define("CritChance", 0.05, 0.0, 1.0);
        let mut asc = AbilitySystemComponent::new(attrs);

        loadout.apply_to_asc(&mut asc, "gear:loadout", "gear_and_perks");
        assert!((asc.attributes.current("AttackPower").unwrap() - 37.5).abs() < 1e-6);
        assert!((asc.attributes.current("DefensePower").unwrap() - 44.0).abs() < 1e-6);
        assert!((asc.attributes.current("Poise").unwrap() - 25.0).abs() < 1e-6);
        assert!((asc.attributes.current("CritChance").unwrap() - 0.20).abs() < 1e-6);
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("Perk.SolarCleave"))
        );
        assert!(
            asc.effective_tags()
                .has_tag(&GameplayTag::new("Perk.IronWard"))
        );

        SynthesizedPerkLoadout::remove_from_asc(&mut asc, "gear:loadout");
        assert!((asc.attributes.current("AttackPower").unwrap() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn equipment_visual_mount_maps_hand_and_holster_sockets_across_draw_transitions() {
        let cat = upgrade_test_catalog();
        let mut inv = Inventory::new(8, 50.0);
        inv.add_item("spartan_sword", 1, &cat).unwrap();
        inv.add_item("sidearm_dagger", 1, &cat).unwrap();
        inv.add_item("spartan_cuirass", 1, &cat).unwrap();

        let mut attrs = AttributeSet::new();
        attrs.define("Health", 100.0, 0.0, 500.0);
        let mut asc = AbilitySystemComponent::new(attrs);

        let mut equip = EquipmentSlots::new();
        equip
            .equip(
                EquipSlot::MainHand,
                "spartan_sword",
                &mut inv,
                &mut asc,
                &cat,
            )
            .unwrap();
        equip
            .equip(
                EquipSlot::OffHand,
                "sidearm_dagger",
                &mut inv,
                &mut asc,
                &cat,
            )
            .unwrap();
        equip
            .equip(
                EquipSlot::Chest,
                "spartan_cuirass",
                &mut inv,
                &mut asc,
                &cat,
            )
            .unwrap();

        let mut mount = EquipmentVisualMount::adventurer_default();
        mount.register_item_override(
            "spartan_sword",
            SocketAttachmentSpec::weapon("hand_r", "spine_back_scabbard"),
        );
        mount.register_item_override(
            "sidearm_dagger",
            SocketAttachmentSpec::weapon("hand_r", "thigh_l_holster"),
        );

        // Initial Sheathed state: weapons sit in holsters/scabbard, armor sits on torso_socket.
        mount.sync_with_equipment(&equip);
        assert_eq!(
            mount
                .active_socket_for(EquipSlot::MainHand, &equip)
                .as_deref(),
            Some("spine_back_scabbard")
        );
        assert_eq!(
            mount
                .active_socket_for(EquipSlot::OffHand, &equip)
                .as_deref(),
            Some("thigh_l_holster")
        );
        assert_eq!(
            mount.active_socket_for(EquipSlot::Chest, &equip).as_deref(),
            Some("torso_socket")
        );

        // Begin draw transition: before switch_threshold (0.45 * 0.40s = 0.18s), still holstered.
        mount.begin_draw();
        let early = mount.tick_and_sync(0.10, &equip);
        assert!(early.is_empty());
        assert!(!mount.are_weapons_drawn());

        // Cross switch_threshold: MainHand & OffHand snap into hand_r!
        let mid = mount.tick_and_sync(0.15, &equip);
        assert!(mount.are_weapons_drawn());
        assert_eq!(mid.len(), 2);
        assert!(mid.iter().any(|t| t.slot == EquipSlot::MainHand
            && t.from_socket == "spine_back_scabbard"
            && t.to_socket == "hand_r"
            && t.is_drawn));
        assert!(mid.iter().any(|t| t.slot == EquipSlot::OffHand
            && t.from_socket == "thigh_l_holster"
            && t.to_socket == "hand_r"
            && t.is_drawn));
        // Armor stays untouched on torso_socket.
        assert_eq!(
            mount.active_socket_for(EquipSlot::Chest, &equip).as_deref(),
            Some("torso_socket")
        );

        // Finish draw, then sheathe back to holsters.
        mount.tick_and_sync(0.25, &equip);
        assert_eq!(mount.state, WeaponDrawState::Drawn);
        mount.begin_sheathe();
        let sheathe_transitions = mount.tick_and_sync(0.30, &equip);
        assert!(!mount.are_weapons_drawn());
        assert_eq!(sheathe_transitions.len(), 2);
        assert_eq!(
            mount
                .active_socket_for(EquipSlot::MainHand, &equip)
                .as_deref(),
            Some("spine_back_scabbard")
        );
        assert_eq!(
            mount
                .active_socket_for(EquipSlot::OffHand, &equip)
                .as_deref(),
            Some("thigh_l_holster")
        );
    }
}
