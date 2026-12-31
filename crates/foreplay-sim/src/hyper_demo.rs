// SPDX-License-Identifier: MPL-2.0
//! Headless, deterministic Bevy `0.20.1` ECS simulation for the Hyper Demo adventure loop.
//!
//! Unites `foreplay-sim`'s pure-Rust ECS substrates (`inventory`, `crafting`, `combat_defense`,
//! `vitals`, `ids`, `clock`, `digest`, `events`) into a single 120 Hz fixed-step world with
//! zero rendering or windowing dependencies:
//! - **Menu & Hero Selection:** [`DemoPhase`] (`CaveMenu -> Playing -> Victory`), [`HeroKind`]
//!   (`Quinn` default female hero, `Manny`), and [`HyperDemoWorld::start_demo`].
//! - **Forest Pond & Deer Ecosystem:** configurable [`PondSite`] (`[18.0, 0.0, 14.0]`,
//!   `7.5 m` radius) and [`DeerActor`] herd cycling through `Grazing`, `WalkingToPond`,
//!   `DrinkingAtPond`, `Alert`, and `Fleeing` with smooth steering.
//! - **Big Monster Combat:** [`MonsterBoss`] patrolling the ruin clearing (`[42.0, 0.0, 28.0]`)
//!   with `Patrol`, `Chasing`, `Windup`, `MeleeSlam`, `Charge`, `Staggered`, and `Defeated`,
//!   facing player light/heavy melee, bow shots, guard/perfect parry stagger bonus, dodge roll
//!   i-frames, and weapon draw/sheath transitions.
//! - **Gathering & Crafting:** [`GatherSpot`] (`Wood`, `Stone`, `Herbs`, `IronOre`) and
//!   [`CraftingStation`] (`Workbench`, `Campfire`) plus personal crafting (`Campfire`,
//!   `Healing Tonic`, `Iron Blade`, `Arrows`) wired into `SimInventory` and `CraftingQueue`.

use std::fmt;

use bevy_ecs::prelude::{
    Commands, Component, DetectChanges, Entity, Has, IntoScheduleConfigs, Local, Query, Ref, Res,
    ResMut, Resource, Schedule, SystemSet, With, World,
};
use foreplay_rpg::inventory::EquipSlot;
use foreplay_rpg::perks_upgrades::WeaponDrawState;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::{DEFAULT_SIM_HZ, SimClock, SimRng, advance_clock};
use crate::combat_defense::{
    AttackWindow, CombatAttributes, CombatError, DefenseAttributes, DefenseOutcome, DefenseState,
    FireMode, MeleeAttackKind, WeaponCombatState, WeaponSpec, resolve_attack_hit,
};
use crate::crafting::{
    CraftingQueue, FuelBurner, RecipeCatalog, RecipeIngredient, RecipeKnowledge, SimRecipe,
    StationStorage, step_crafting,
};
use crate::digest::SimHasher;
use crate::direct_pipeline::CachedSystemRunner;
use crate::events::{CraftCmd, InventoryCmd, SimEventQueue, SimOutcome, VitalsCmd};
use crate::ids::{
    ItemId, MeterId, RecipeId, StableEntityIndex, StableIdAllocator, StableSimId, StationId,
    StringInterner,
};
use crate::inventory::{
    DirtyInventory, SimInventory, SimItemCatalog, SimItemDef, SimItemStack,
    process_inventory_commands,
};
use crate::vitals::{
    ActiveStateEffects, ActorHealth, EffectTickAges, MeterDef, RecoveryRngState, SurvivalMeters,
    SurvivalSchema, step_survival_vitals,
};

/// Default pond world anchor (`[18.0, 0.0, 14.0]`).
pub const DEFAULT_POND_ANCHOR: [f32; 3] = [18.0, 0.0, 14.0];
/// Default pond water radius in meters (`7.5 m`).
pub const DEFAULT_POND_RADIUS_M: f32 = 7.5;
/// Default monster boss clearing / ruin anchor (`[42.0, 0.0, 28.0]`).
pub const DEFAULT_BOSS_ANCHOR: [f32; 3] = [42.0, 0.0, 28.0];
/// Default player loot pickup radius in meters.
pub const DEFAULT_LOOT_PICKUP_RADIUS_M: f32 = 3.5;

// ============================================================================
// Schedule Phases & Errors
// ============================================================================

/// Fixed-step ECS execution phases for [`HyperDemoWorld`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HyperDemoPhase {
    /// Advance 120 Hz clock and clear per-tick event queues.
    Clock,
    /// Apply player locomotion, draw/sheath, dodge, guard, strikes, and bow shots.
    Input,
    /// Process queued inventory commands.
    Inventory,
    /// Process crafting commands and step portable + station crafting queues.
    Crafting,
    /// Step 120 Hz survival vitals and sync stamina/equipment state.
    Vitals,
    /// Step forest pond deer ecosystem steering and threat reactions.
    Ecosystem,
    /// Step arrow projectiles, monster boss AI/attacks, and victory transitions.
    CombatAndBoss,
    /// Step gather spot respawns and reactive equipment stat updates.
    Bookkeeping,
}

/// Deterministic errors returned by [`HyperDemoWorld`] actions.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum HyperDemoError {
    #[error("expected demo phase {expected:?}, currently in {actual:?}")]
    InvalidPhase {
        expected: DemoPhase,
        actual: DemoPhase,
    },
    #[error("player entity has not been spawned")]
    NoActivePlayer,
    #[error("player is defeated")]
    PlayerDefeated,
    #[error("player is currently staggered or guard-broken")]
    PlayerStaggered,
    #[error("weapon must be drawn before attacking")]
    WeaponSheathed,
    #[error("dodge roll is active or on cooldown")]
    DodgeUnavailable,
    #[error("insufficient stamina (need {needed:.2}, have {available:.2})")]
    InsufficientStamina { needed: f64, available: f64 },
    #[error("no arrows remaining in inventory")]
    OutOfArrows,
    #[error("no healing tonic available in inventory")]
    NoHealingTonic,
    #[error("no campfire kit available in inventory")]
    NoCampfireKit,
    #[error("unknown gather spot {0:?}")]
    UnknownGatherSpot(StableSimId),
    #[error("unknown crafting station {0:?}")]
    UnknownCraftingStation(StableSimId),
    #[error("out of interaction range ({distance_m:.2} m > {max_range_m:.2} m)")]
    OutOfRange { distance_m: f32, max_range_m: f32 },
    #[error("gather spot {0:?} is depleted ({1} ticks until respawn)")]
    SpotDepleted(StableSimId, u32),
    #[error("combat action rejected: {0}")]
    Combat(#[from] CombatError),
    #[error("simulation error: {0}")]
    Sim(#[from] SimError),
}

// ============================================================================
// 1. Menu, Hero Selection & Session State
// ============================================================================

/// Top-level demo lifecycle phase.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DemoPhase {
    /// Initial cave hero-selection menu before entering the forest world.
    #[default]
    CaveMenu = 0,
    /// Active forest, pond, crafting, and boss encounter gameplay.
    Playing = 1,
    /// Boss defeated and demo victory achieved.
    Victory = 2,
}

impl DemoPhase {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Selectable adventure heroes in the Cave Menu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum HeroKind {
    /// Default female adventure hero (agile movement, dodge, and bow bonus).
    #[default]
    Quinn = 0,
    /// Male adventure hero (higher max HP and melee strike bonus).
    Manny = 1,
}

impl HeroKind {
    /// Human-readable hero name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Quinn => "Quinn",
            Self::Manny => "Manny",
        }
    }

    /// Returns `true` for the female hero profile (`Quinn`).
    #[must_use]
    pub const fn is_female(self) -> bool {
        matches!(self, Self::Quinn)
    }

    /// Returns deterministic movement and combat attributes for this hero.
    #[must_use]
    pub const fn profile(self) -> HeroProfile {
        match self {
            Self::Quinn => HeroProfile {
                base_max_health: 120.0,
                base_max_stamina: 110.0,
                walk_speed_mps: 4.8,
                sprint_speed_mps: 7.4,
                dodge_speed_mps: 11.2,
                melee_damage_bonus: 0.0,
                bow_damage_bonus: 4.0,
            },
            Self::Manny => HeroProfile {
                base_max_health: 130.0,
                base_max_stamina: 100.0,
                walk_speed_mps: 4.5,
                sprint_speed_mps: 7.0,
                dodge_speed_mps: 10.4,
                melee_damage_bonus: 4.0,
                bow_damage_bonus: 0.0,
            },
        }
    }

    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Tuned hero attribute profile derived from [`HeroKind`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeroProfile {
    pub base_max_health: f64,
    pub base_max_stamina: f64,
    pub walk_speed_mps: f32,
    pub sprint_speed_mps: f32,
    pub dodge_speed_mps: f32,
    pub melee_damage_bonus: f64,
    pub bow_damage_bonus: f64,
}

/// Adventure quest progression across the Hyper Demo loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DemoQuestStage {
    #[default]
    NotStarted = 0,
    ExploreAndPrepare = 1,
    BossSlain = 2,
    Completed = 3,
}

impl DemoQuestStage {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Global demo session, menu, and quest progress resource.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DemoSession {
    pub phase: DemoPhase,
    pub preview_hero: HeroKind,
    pub selected_hero: HeroKind,
    pub quest_stage: DemoQuestStage,
    pub player_id: Option<StableSimId>,
    pub pond_id: Option<StableSimId>,
    pub boss_id: Option<StableSimId>,
    pub workbench_id: Option<StableSimId>,
    pub boss_defeated: bool,
    pub boss_trophy_collected: bool,
    pub deer_observed_drinking: bool,
    pub items_gathered: u32,
    pub items_crafted: u32,
    pub started_at_tick: Option<u64>,
    pub victory_at_tick: Option<u64>,
    pub next_loot_drop_id: u64,
}

impl Default for DemoSession {
    fn default() -> Self {
        Self {
            phase: DemoPhase::CaveMenu,
            preview_hero: HeroKind::Quinn,
            selected_hero: HeroKind::Quinn,
            quest_stage: DemoQuestStage::NotStarted,
            player_id: None,
            pond_id: None,
            boss_id: None,
            workbench_id: None,
            boss_defeated: false,
            boss_trophy_collected: false,
            deer_observed_drinking: false,
            items_gathered: 0,
            items_crafted: 0,
            started_at_tick: None,
            victory_at_tick: None,
            next_loot_drop_id: 1,
        }
    }
}

impl DemoSession {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u8(self.phase.tag());
        h.write_u8(self.preview_hero.tag());
        h.write_u8(self.selected_hero.tag());
        h.write_u8(self.quest_stage.tag());
        h.write_u64(self.player_id.map_or(0, |id| id.0));
        h.write_u64(self.pond_id.map_or(0, |id| id.0));
        h.write_u64(self.boss_id.map_or(0, |id| id.0));
        h.write_u64(self.workbench_id.map_or(0, |id| id.0));
        h.write_bool(self.boss_defeated);
        h.write_bool(self.boss_trophy_collected);
        h.write_bool(self.deer_observed_drinking);
        h.write_u32(self.items_gathered);
        h.write_u32(self.items_crafted);
        h.write_u64(self.started_at_tick.unwrap_or(0));
        h.write_u64(self.victory_at_tick.unwrap_or(0));
        h.write_u64(self.next_loot_drop_id);
    }
}

/// Configuration for initializing a headless [`HyperDemoWorld`].
#[derive(Resource, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperDemoConfig {
    /// Fixed simulation cadence in Hz (default `120`).
    pub hz: u32,
    /// Deterministic LCG seed.
    pub rng_seed: u64,
    /// World-space forest pond anchor (default `[18.0, 0.0, 14.0]`).
    pub pond_anchor: [f32; 3],
    /// Pond shoreline radius in meters (default `7.5`).
    pub pond_radius_m: f32,
    /// World-space monster boss clearing / ruin anchor (default `[42.0, 0.0, 28.0]`).
    pub boss_anchor: [f32; 3],
    /// If `true`, attacks/guards require explicit draw first; if `false`, combat actions auto-draw.
    pub require_drawn_for_combat: bool,
    /// Extra boss stagger ticks awarded on top of `parry_stagger_ticks` on a perfect parry.
    pub parry_stagger_bonus_ticks: u32,
}

impl Default for HyperDemoConfig {
    fn default() -> Self {
        Self {
            hz: DEFAULT_SIM_HZ,
            rng_seed: 0x4859_5045_5244_454d,
            pond_anchor: DEFAULT_POND_ANCHOR,
            pond_radius_m: DEFAULT_POND_RADIUS_M,
            boss_anchor: DEFAULT_BOSS_ANCHOR,
            require_drawn_for_combat: false,
            parry_stagger_bonus_ticks: 60,
        }
    }
}

/// Pre-interned item, recipe, station, and meter IDs for the Hyper Demo simulation.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperDemoCatalogIds {
    // Gathered materials & drops
    pub item_wood: ItemId,
    pub item_stone: ItemId,
    pub item_herbs: ItemId,
    pub item_iron_ore: ItemId,
    pub item_boss_trophy: ItemId,
    pub item_boss_hide: ItemId,
    // Equipment, ammo & craftables
    pub item_starter_blade: ItemId,
    pub item_iron_blade: ItemId,
    pub item_hunting_bow: ItemId,
    pub item_arrows: ItemId,
    pub item_healing_tonic: ItemId,
    pub item_campfire: ItemId,
    // Crafting stations & recipes
    pub station_workbench: StationId,
    pub station_campfire: StationId,
    pub recipe_campfire: RecipeId,
    pub recipe_healing_tonic: RecipeId,
    pub recipe_iron_blade: RecipeId,
    pub recipe_arrows: RecipeId,
    // Survival vital meters
    pub meter_health: MeterId,
    pub meter_stamina: MeterId,
    pub meter_hunger: MeterId,
    pub meter_thirst: MeterId,
}

// ============================================================================
// Spatial, Player Combat, Deer Pond, Monster Boss & Resource Components
// ============================================================================

/// Deterministic 3D spatial position, velocity, and facing direction.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialTransform {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub facing: [f32; 3],
}

impl Default for SpatialTransform {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            facing: [0.0, 0.0, 1.0],
        }
    }
}

impl SpatialTransform {
    fn hash_into(&self, h: &mut SimHasher) {
        write_vec3(h, self.position);
        write_vec3(h, self.velocity);
        write_vec3(h, self.facing);
    }
}

/// Marker component identifying the active player hero entity.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerHeroTag {
    pub hero: HeroKind,
}

/// Player melee strike classification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MeleeStrikeKind {
    #[default]
    Light = 0,
    Heavy = 1,
}

/// Player combat, defense, weapon draw/sheath, dodge i-frame, and bow state.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlayerCombatState {
    pub hero: HeroKind,
    pub weapon_draw: WeaponDrawState,
    pub draw_switch_threshold: f32,
    pub draw_transition_secs: f32,
    pub melee_spec: WeaponSpec,
    pub melee_state: WeaponCombatState,
    pub bow_spec: WeaponSpec,
    pub bow_state: WeaponCombatState,
    pub defense_attrs: DefenseAttributes,
    pub defense: DefenseState,
    pub armor: f64,
    pub combo_step: u8,
    pub combo_window_ticks: u32,
    pub dodge_ticks_remaining: u32,
    pub iframe_ticks_remaining: u32,
    pub dodge_cooldown_ticks: u32,
    pub dodge_dir: [f32; 3],
    pub is_sprinting: bool,
    pub attack_noise_ticks: u32,
}

impl PlayerCombatState {
    /// Creates initial combat state for `hero`.
    #[must_use]
    pub fn for_hero(hero: HeroKind) -> Self {
        let profile = hero.profile();
        let melee_spec = WeaponSpec {
            id: 1,
            kind: crate::combat_defense::WeaponKind::Melee(MeleeAttackKind::Light),
            attributes: CombatAttributes {
                base_damage: 20.0 + profile.melee_damage_bonus,
                armor: 0.0,
                armor_penetration: 2.0,
                crit_chance: 0.12,
                crit_multiplier: 1.5,
                stun_damage: 22.0,
                time_between_attacks_ticks: 24,
                stamina_cost: 12.0,
            },
            max_mag_rounds: 0,
            reload_ticks: 0,
            shots_per_fire: 0,
            range_m: 2.8,
            accepted_fire_modes: 0,
            compatibility_mask: 0,
            attack_window: AttackWindow {
                windup_ticks: 6,
                active_ticks: 10,
                recovery_ticks: 8,
            },
        };
        let bow_spec = WeaponSpec::ranged(
            2,
            FireMode::Single,
            CombatAttributes {
                base_damage: 28.0 + profile.bow_damage_bonus,
                armor: 0.0,
                armor_penetration: 4.0,
                crit_chance: 0.16,
                crit_multiplier: 1.65,
                stun_damage: 14.0,
                time_between_attacks_ticks: 36,
                stamina_cost: 10.0,
            },
            999,
            1,
        );
        let defense_attrs = DefenseAttributes {
            can_defend: true,
            can_equip_shield_with_weapon: true,
            block_mitigation: 0.80,
            guard_stamina_drain_per_damage: 0.55,
            perfect_parry_window_ticks: 18,
            parry_stamina_scale: 0.25,
            parry_reflect_fraction: 0.65,
            parry_stagger_ticks: 60,
            max_poise: 60.0,
            guard_break_recovery_ticks: 90,
        };
        let melee_state = WeaponCombatState::for_weapon(&melee_spec, 0);
        let bow_state = WeaponCombatState::for_weapon(&bow_spec, 0);
        let defense = DefenseState::new(profile.base_max_stamina, defense_attrs.max_poise);
        Self {
            hero,
            weapon_draw: WeaponDrawState::Sheathed,
            draw_switch_threshold: 0.45,
            draw_transition_secs: 0.25,
            melee_spec,
            melee_state,
            bow_spec,
            bow_state,
            defense_attrs,
            defense,
            armor: 8.0,
            combo_step: 0,
            combo_window_ticks: 0,
            dodge_ticks_remaining: 0,
            iframe_ticks_remaining: 0,
            dodge_cooldown_ticks: 0,
            dodge_dir: [0.0, 0.0, 1.0],
            is_sprinting: false,
            attack_noise_ticks: 0,
        }
    }

    /// Returns `true` when the weapon is considered drawn in hand.
    #[must_use]
    pub fn is_weapon_drawn(&self) -> bool {
        let threshold = self.draw_switch_threshold.clamp(0.0, 1.0);
        match self.weapon_draw {
            WeaponDrawState::Sheathed => false,
            WeaponDrawState::Drawn => true,
            WeaponDrawState::Drawing { progress } => progress >= threshold,
            WeaponDrawState::Sheathing { progress } => progress < threshold,
        }
    }

    /// Returns `true` while dodge roll invulnerability frames are active.
    #[must_use]
    pub const fn is_invulnerable(&self) -> bool {
        self.iframe_ticks_remaining > 0
    }

    /// Begins drawing weapons from holster/scabbard into hand.
    pub fn begin_draw(&mut self) {
        match self.weapon_draw {
            WeaponDrawState::Drawn | WeaponDrawState::Drawing { .. } => {}
            WeaponDrawState::Sheathed => {
                self.weapon_draw = WeaponDrawState::Drawing { progress: 0.0 };
            }
            WeaponDrawState::Sheathing { progress } => {
                self.weapon_draw = WeaponDrawState::Drawing {
                    progress: (1.0 - progress).clamp(0.0, 1.0),
                };
            }
        }
    }

    /// Begins sheathing weapons back into holster/scabbard.
    pub fn begin_sheath(&mut self) {
        self.defense.lower_guard();
        match self.weapon_draw {
            WeaponDrawState::Sheathed | WeaponDrawState::Sheathing { .. } => {}
            WeaponDrawState::Drawn => {
                self.weapon_draw = WeaponDrawState::Sheathing { progress: 0.0 };
            }
            WeaponDrawState::Drawing { progress } => {
                self.weapon_draw = WeaponDrawState::Sheathing {
                    progress: (1.0 - progress).clamp(0.0, 1.0),
                };
            }
        }
    }

    /// Recomputes melee weapon stats based on whether `iron_blade` is equipped.
    pub fn apply_equipped_blade(&mut self, iron_blade_equipped: bool) {
        let bonus = self.hero.profile().melee_damage_bonus;
        if iron_blade_equipped {
            self.melee_spec.attributes.base_damage = 42.0 + bonus;
            self.melee_spec.attributes.armor_penetration = 10.0;
            self.melee_spec.attributes.crit_chance = 0.22;
            self.melee_spec.attributes.stun_damage = 38.0;
            self.melee_spec.range_m = 3.1;
        } else {
            self.melee_spec.attributes.base_damage = 20.0 + bonus;
            self.melee_spec.attributes.armor_penetration = 2.0;
            self.melee_spec.attributes.crit_chance = 0.12;
            self.melee_spec.attributes.stun_damage = 22.0;
            self.melee_spec.range_m = 2.8;
        }
    }

    fn step_draw_transition(&mut self, dt: f32) -> Option<(bool, WeaponDrawState)> {
        let before_drawn = self.is_weapon_drawn();
        let dur = self.draw_transition_secs.max(1e-4);
        let delta = dt / dur;
        let next = match self.weapon_draw {
            WeaponDrawState::Drawing { progress } => {
                let p = progress + delta;
                if p >= 1.0 {
                    WeaponDrawState::Drawn
                } else {
                    WeaponDrawState::Drawing { progress: p }
                }
            }
            WeaponDrawState::Sheathing { progress } => {
                let p = progress + delta;
                if p >= 1.0 {
                    WeaponDrawState::Sheathed
                } else {
                    WeaponDrawState::Sheathing { progress: p }
                }
            }
            other => other,
        };
        if next != self.weapon_draw {
            self.weapon_draw = next;
            let after_drawn = self.is_weapon_drawn();
            if after_drawn != before_drawn
                || matches!(next, WeaponDrawState::Drawn | WeaponDrawState::Sheathed)
            {
                return Some((after_drawn, next));
            }
        }
        None
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u8(self.hero.tag());
        match self.weapon_draw {
            WeaponDrawState::Sheathed => h.write_u8(0),
            WeaponDrawState::Drawing { progress } => {
                h.write_u8(1);
                h.write_f32(progress);
            }
            WeaponDrawState::Drawn => h.write_u8(2),
            WeaponDrawState::Sheathing { progress } => {
                h.write_u8(3);
                h.write_f32(progress);
            }
        }
        h.write_f64(self.melee_spec.attributes.base_damage);
        h.write_u32(self.melee_state.cooldown_remaining_ticks);
        h.write_u32(self.melee_state.attack_elapsed_ticks.unwrap_or(u32::MAX));
        h.write_u32(self.bow_state.cooldown_remaining_ticks);
        h.write_bool(self.defense.blocking);
        h.write_u64(self.defense.guard_raised_tick.unwrap_or(u64::MAX));
        h.write_f64(self.defense.stamina);
        h.write_f64(self.defense.poise);
        h.write_u32(self.defense.guard_broken_remaining_ticks);
        h.write_u32(self.defense.stagger_remaining_ticks);
        h.write_u8(self.combo_step);
        h.write_u32(self.combo_window_ticks);
        h.write_u32(self.dodge_ticks_remaining);
        h.write_u32(self.iframe_ticks_remaining);
        h.write_u32(self.dodge_cooldown_ticks);
        h.write_bool(self.is_sprinting);
        h.write_u32(self.attack_noise_ticks);
    }
}

/// Configurable forest pond world anchor and shoreline geometry.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PondSite {
    pub id: StableSimId,
    pub center: [f32; 3],
    pub radius_m: f32,
    pub water_depth_m: f32,
}

impl PondSite {
    /// Returns the shoreline drinking position for `angle_rad` around the pond edge.
    #[must_use]
    pub fn shoreline_point(&self, angle_rad: f32) -> [f32; 3] {
        let r = self.radius_m + 0.65;
        [
            self.center[0] + angle_rad.cos() * r,
            self.center[1],
            self.center[2] + angle_rad.sin() * r,
        ]
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        write_vec3(h, self.center);
        h.write_f32(self.radius_m);
        h.write_f32(self.water_depth_m);
    }
}

/// Behavioral state machine for forest deer around the pond.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum DeerBehavior {
    #[default]
    Grazing = 0,
    WalkingToPond = 1,
    DrinkingAtPond = 2,
    Alert = 3,
    Fleeing = 4,
}

impl DeerBehavior {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Forest deer ECS component with smooth steering and perception-driven fleeing.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeerActor {
    pub id: StableSimId,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub facing: [f32; 3],
    pub home_anchor: [f32; 3],
    pub wander_target: [f32; 3],
    pub behavior: DeerBehavior,
    pub hydration: f64,
    pub thirst_threshold: f64,
    pub state_ticks_remaining: u32,
    pub perception_radius_m: f32,
    pub sprint_scare_radius_m: f32,
    pub attack_scare_radius_m: f32,
    pub walk_speed_mps: f32,
    pub flee_speed_mps: f32,
    pub drink_spot_angle_rad: f32,
}

impl DeerActor {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        write_vec3(h, self.position);
        write_vec3(h, self.velocity);
        write_vec3(h, self.facing);
        write_vec3(h, self.wander_target);
        h.write_u8(self.behavior.tag());
        h.write_f64(self.hydration);
        h.write_u32(self.state_ticks_remaining);
    }
}

/// Boss AI state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MonsterState {
    #[default]
    Patrol = 0,
    Chasing = 1,
    Windup = 2,
    MeleeSlam = 3,
    Charge = 4,
    Staggered = 5,
    Defeated = 6,
}

impl MonsterState {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Attack pattern selected at the end of [`MonsterState::Windup`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MonsterAttackKind {
    #[default]
    MeleeSlam = 0,
    Charge = 1,
}

impl MonsterAttackKind {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Big forest ruin monster boss ECS component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MonsterBoss {
    pub id: StableSimId,
    pub name: String,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub facing: [f32; 3],
    pub home_anchor: [f32; 3],
    pub patrol_waypoints: Vec<[f32; 3]>,
    pub patrol_index: usize,
    pub state: MonsterState,
    pub pending_attack: MonsterAttackKind,
    pub health: f64,
    pub max_health: f64,
    pub poise: f64,
    pub max_poise: f64,
    pub armor: f64,
    pub telegraph_total_ticks: u32,
    pub telegraph_ticks_remaining: u32,
    pub state_ticks_remaining: u32,
    pub cooldown_ticks: u32,
    pub stagger_ticks_remaining: u32,
    pub aggro_radius_m: f32,
    pub melee_range_m: f32,
    pub charge_min_range_m: f32,
    pub charge_max_range_m: f32,
    pub slam_damage: f64,
    pub charge_damage: f64,
    pub slam_stun_damage: f64,
    pub charge_dir: [f32; 3],
    pub hit_applied_this_attack: bool,
    pub aggroed: bool,
}

impl MonsterBoss {
    /// Returns `true` while the monster is alive.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.health > 0.0 && self.state != MonsterState::Defeated
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        write_vec3(h, self.position);
        write_vec3(h, self.velocity);
        write_vec3(h, self.facing);
        h.write_u32(self.patrol_index as u32);
        h.write_u8(self.state.tag());
        h.write_u8(self.pending_attack.tag());
        h.write_f64(self.health);
        h.write_f64(self.poise);
        h.write_u32(self.telegraph_ticks_remaining);
        h.write_u32(self.state_ticks_remaining);
        h.write_u32(self.cooldown_ticks);
        h.write_u32(self.stagger_ticks_remaining);
        h.write_bool(self.hit_applied_this_attack);
        h.write_bool(self.aggroed);
    }
}

/// Deterministic bow arrow projectile simulated at 120 Hz.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArrowProjectile {
    pub id: StableSimId,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub attributes: CombatAttributes,
    pub ttl_ticks: u32,
}

impl ArrowProjectile {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        write_vec3(h, self.position);
        write_vec3(h, self.velocity);
        h.write_u32(self.ttl_ticks);
    }
}

/// Resource categories for [`GatherSpot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GatherResourceKind {
    Wood = 0,
    Stone = 1,
    Herbs = 2,
    IronOre = 3,
}

impl GatherResourceKind {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// Interactive harvestable node component (`Wood`, `Stone`, `Herbs`, `IronOre`).
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GatherSpot {
    pub id: StableSimId,
    pub kind: GatherResourceKind,
    pub position: [f32; 3],
    pub interact_radius_m: f32,
    pub charges: u32,
    pub max_charges: u32,
    pub stamina_cost: f64,
    pub yield_item: ItemId,
    pub yield_qty: u32,
    pub respawn_duration_ticks: u32,
    pub respawn_ticks_remaining: u32,
}

impl GatherSpot {
    /// Returns `true` when at least one harvest charge remains.
    #[must_use]
    pub const fn is_ready(&self) -> bool {
        self.charges > 0
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u8(self.kind.tag());
        write_vec3(h, self.position);
        h.write_u32(self.charges);
        h.write_u32(self.yield_item.0);
        h.write_u32(self.yield_qty);
        h.write_u32(self.respawn_ticks_remaining);
    }
}

/// Station archetype for [`CraftingStation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CraftingStationKind {
    Workbench = 0,
    Campfire = 1,
}

impl CraftingStationKind {
    const fn tag(self) -> u8 {
        self as u8
    }
}

/// World-placed crafting station paired with a `foreplay_sim::crafting::CraftingQueue` component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CraftingStation {
    pub id: StableSimId,
    pub kind: CraftingStationKind,
    pub station_id: StationId,
    pub name: String,
    pub position: [f32; 3],
    pub interact_radius_m: f32,
}

impl CraftingStation {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u8(self.kind.tag());
        h.write_u32(self.station_id.0);
        write_vec3(h, self.position);
    }
}

/// World-dropped boss trophy and crafting material pile spawned upon boss defeat.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BossLootDrop {
    pub id: StableSimId,
    pub drop_id: u64,
    pub position: [f32; 3],
    pub items: Vec<SimItemStack>,
    pub collected: bool,
}

impl BossLootDrop {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.id.0);
        h.write_u64(self.drop_id);
        write_vec3(h, self.position);
        h.write_bool(self.collected);
        h.write_u32(self.items.len() as u32);
        for stack in &self.items {
            h.write_u32(stack.item.0);
            h.write_u32(stack.quantity);
        }
    }
}

// ============================================================================
// Input & Events
// ============================================================================

/// Per-tick deterministic player input sampled during [`HyperDemoPhase::Input`].
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DemoInput {
    /// Planar XZ movement direction `[x, z]`.
    pub move_xz: [f32; 2],
    /// True while sprinting (`Shift`).
    pub sprint: bool,
    /// Optional explicit world aim direction `[x, y, z]`.
    pub aim_dir: Option<[f32; 3]>,
    /// Trigger a light or heavy melee strike on this tick.
    pub melee_strike: Option<MeleeStrikeKind>,
    /// Fire a bow arrow on this tick.
    pub bow_shot: bool,
    /// Hold guard / timed parry on this tick.
    pub guard_held: bool,
    /// Trigger a dodge roll with i-frames on this tick.
    pub dodge_roll: bool,
    /// Toggle or explicitly set weapon drawn state (`Some(true)` draw, `Some(false)` sheath).
    pub set_weapon_drawn: Option<bool>,
    /// Attempt to gather from the nearest ready [`GatherSpot`] within reach.
    pub gather_nearest: bool,
    /// Collect nearby uncollected [`BossLootDrop`]s.
    pub collect_loot: bool,
    /// Drink one `healing_tonic` from inventory.
    pub use_healing_tonic: bool,
}

/// Typed events emitted by [`HyperDemoWorld`] during a 120 Hz tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DemoEvent {
    DemoStarted {
        hero: HeroKind,
        tick: u64,
    },
    WeaponDrawChanged {
        drawn: bool,
        state: WeaponDrawState,
        tick: u64,
    },
    DeerBehaviorChanged {
        deer_id: StableSimId,
        previous: DeerBehavior,
        current: DeerBehavior,
        tick: u64,
    },
    DeerStartedDrinking {
        deer_id: StableSimId,
        tick: u64,
    },
    PlayerMeleeAttack {
        strike: MeleeStrikeKind,
        combo_step: u8,
        hit_boss: bool,
        damage: f64,
        is_crit: bool,
        boss_remaining_hp: f64,
        tick: u64,
    },
    BowShotFired {
        projectile_id: StableSimId,
        arrows_remaining: u32,
        tick: u64,
    },
    ArrowHitBoss {
        projectile_id: StableSimId,
        boss_id: StableSimId,
        damage: f64,
        is_crit: bool,
        boss_remaining_hp: f64,
        tick: u64,
    },
    DodgeRollStarted {
        direction: [f32; 3],
        iframe_ticks: u32,
        tick: u64,
    },
    PlayerDodgedAttack {
        boss_id: StableSimId,
        attack_kind: MonsterAttackKind,
        tick: u64,
    },
    BossStateChanged {
        boss_id: StableSimId,
        previous: MonsterState,
        current: MonsterState,
        tick: u64,
    },
    BossTelegraphStarted {
        boss_id: StableSimId,
        attack_kind: MonsterAttackKind,
        telegraph_ticks: u32,
        tick: u64,
    },
    BossAttackResolved {
        boss_id: StableSimId,
        attack_kind: MonsterAttackKind,
        damage: f64,
        defense_outcome: DefenseOutcome,
        player_remaining_hp: f64,
        tick: u64,
    },
    PerfectParry {
        boss_id: StableSimId,
        reflected_damage: f64,
        stagger_ticks: u32,
        tick: u64,
    },
    BossDefeated {
        boss_id: StableSimId,
        loot_drop_id: u64,
        items: Vec<SimItemStack>,
        tick: u64,
    },
    LootCollected {
        loot_drop_id: u64,
        items: Vec<SimItemStack>,
        tick: u64,
    },
    DemoVictory {
        hero: HeroKind,
        elapsed_ticks: u64,
        tick: u64,
    },
    ResourceGathered {
        spot_id: StableSimId,
        kind: GatherResourceKind,
        item: ItemId,
        quantity: u32,
        remaining_charges: u32,
        tick: u64,
    },
    ResourceRespawned {
        spot_id: StableSimId,
        kind: GatherResourceKind,
        tick: u64,
    },
    StationSpawned {
        station_id: StableSimId,
        kind: CraftingStationKind,
        position: [f32; 3],
        tick: u64,
    },
    ConsumableUsed {
        item: ItemId,
        health_restored: f64,
        stamina_restored: f64,
        tick: u64,
    },
    CommandRejected {
        error: HyperDemoError,
        tick: u64,
    },
}

// ============================================================================
// HyperDemoWorld (Pure Bevy 0.20.1 ECS Host)
// ============================================================================

#[allow(clippy::type_complexity)]
type DemoCombatInputParams = (
    Commands<'static, 'static>,
    Res<'static, SimClock>,
    Res<'static, HyperDemoConfig>,
    Res<'static, HyperDemoCatalogIds>,
    ResMut<'static, SimRng>,
    ResMut<'static, StableIdAllocator>,
    ResMut<'static, StableEntityIndex>,
    ResMut<'static, DemoSession>,
    Res<'static, SurvivalSchema>,
    Res<'static, DemoInput>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static mut SpatialTransform,
            &'static mut PlayerCombatState,
            &'static mut SimInventory,
            &'static mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
    Query<'static, 'static, &'static mut MonsterBoss>,
);

#[allow(clippy::type_complexity)]
type DemoInteractInputParams = (
    Res<'static, SimClock>,
    Res<'static, HyperDemoCatalogIds>,
    ResMut<'static, DemoSession>,
    Res<'static, SurvivalSchema>,
    Res<'static, SimItemCatalog>,
    Res<'static, DemoInput>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static SpatialTransform,
            &'static mut PlayerCombatState,
            &'static mut SimInventory,
            &'static mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
    Query<'static, 'static, &'static mut GatherSpot>,
    Query<'static, 'static, &'static mut BossLootDrop>,
);

#[allow(clippy::type_complexity)]
type DemoInventoryCmdParams = (
    Commands<'static, 'static>,
    ResMut<'static, SimEventQueue<InventoryCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Res<'static, SimItemCatalog>,
    Res<'static, StableEntityIndex>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type DemoCraftingParams = (
    Commands<'static, 'static>,
    ResMut<'static, SimEventQueue<CraftCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Res<'static, RecipeCatalog>,
    Res<'static, SimItemCatalog>,
    Res<'static, StableEntityIndex>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut CraftingQueue,
            Option<&'static mut FuelBurner>,
            Option<&'static mut StationStorage>,
        ),
    >,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SimInventory,
            Has<DirtyInventory>,
            Option<&'static mut RecipeKnowledge>,
        ),
    >,
);

#[allow(clippy::type_complexity)]
type DemoSurvivalVitalsParams = (
    Res<'static, SimClock>,
    Res<'static, SurvivalSchema>,
    Res<'static, StableEntityIndex>,
    ResMut<'static, SimRng>,
    ResMut<'static, SimEventQueue<VitalsCmd>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Local<'static, crate::vitals::VitalsScratch>,
    Query<
        'static,
        'static,
        (
            Entity,
            &'static StableSimId,
            &'static mut SurvivalMeters,
            Option<&'static mut ActiveStateEffects>,
            Option<&'static mut EffectTickAges>,
            Option<&'static mut RecoveryRngState>,
        ),
    >,
    Query<'static, 'static, (Entity, &'static StableSimId, &'static mut ActorHealth)>,
);

#[allow(clippy::type_complexity)]
type DemoDeerParams = (
    Res<'static, SimClock>,
    ResMut<'static, SimRng>,
    ResMut<'static, DemoSession>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    Query<'static, 'static, &'static PondSite>,
    Query<
        'static,
        'static,
        (&'static SpatialTransform, &'static PlayerCombatState),
        With<PlayerHeroTag>,
    >,
    Query<'static, 'static, &'static mut DeerActor>,
);

#[allow(clippy::type_complexity)]
type DemoArrowsParams = (
    Commands<'static, 'static>,
    Res<'static, SimClock>,
    Res<'static, HyperDemoCatalogIds>,
    ResMut<'static, SimRng>,
    ResMut<'static, DemoSession>,
    ResMut<'static, StableIdAllocator>,
    ResMut<'static, StableEntityIndex>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    Query<'static, 'static, (Entity, &'static mut ArrowProjectile)>,
    Query<'static, 'static, &'static mut MonsterBoss>,
);

#[allow(clippy::type_complexity)]
type DemoBossParams = (
    Commands<'static, 'static>,
    Res<'static, SimClock>,
    Res<'static, HyperDemoConfig>,
    Res<'static, HyperDemoCatalogIds>,
    ResMut<'static, SimRng>,
    ResMut<'static, DemoSession>,
    Res<'static, SurvivalSchema>,
    ResMut<'static, StableIdAllocator>,
    ResMut<'static, StableEntityIndex>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    ResMut<'static, SimEventQueue<SimOutcome>>,
    Query<'static, 'static, &'static mut MonsterBoss>,
    Query<
        'static,
        'static,
        (
            &'static StableSimId,
            &'static SpatialTransform,
            &'static mut PlayerCombatState,
            &'static mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
);

#[allow(clippy::type_complexity)]
type DemoBookkeepingParams = (
    Res<'static, SimClock>,
    Res<'static, HyperDemoCatalogIds>,
    ResMut<'static, DemoSession>,
    Res<'static, SimEventQueue<SimOutcome>>,
    ResMut<'static, SimEventQueue<DemoEvent>>,
    Query<
        'static,
        'static,
        (
            &'static SurvivalMeters,
            Ref<'static, SimInventory>,
            &'static mut PlayerCombatState,
        ),
        With<PlayerHeroTag>,
    >,
    Query<'static, 'static, &'static mut GatherSpot>,
);

struct HyperDemoRunners {
    combat_input: CachedSystemRunner<DemoCombatInputParams>,
    interact_input: CachedSystemRunner<DemoInteractInputParams>,
    inventory_cmds: CachedSystemRunner<DemoInventoryCmdParams>,
    crafting: CachedSystemRunner<DemoCraftingParams>,
    survival_vitals: CachedSystemRunner<DemoSurvivalVitalsParams>,
    deer: CachedSystemRunner<DemoDeerParams>,
    arrows: CachedSystemRunner<DemoArrowsParams>,
    boss: CachedSystemRunner<DemoBossParams>,
    bookkeeping: CachedSystemRunner<DemoBookkeepingParams>,
}

impl HyperDemoRunners {
    fn new(world: &mut World) -> Self {
        Self {
            combat_input: CachedSystemRunner::new(world),
            interact_input: CachedSystemRunner::new(world),
            inventory_cmds: CachedSystemRunner::new(world),
            crafting: CachedSystemRunner::new(world),
            survival_vitals: CachedSystemRunner::new(world),
            deer: CachedSystemRunner::new(world),
            arrows: CachedSystemRunner::new(world),
            boss: CachedSystemRunner::new(world),
            bookkeeping: CachedSystemRunner::new(world),
        }
    }

    #[inline]
    fn step(&mut self, world: &mut World) {
        self.combat_input
            .run(
                world,
                |(
                    commands,
                    clock,
                    config,
                    ids,
                    rng,
                    id_alloc,
                    entity_index,
                    session,
                    schema,
                    input,
                    events,
                    outcomes,
                    player_q,
                    boss_q,
                )| {
                    step_player_combat_input_system(
                        commands,
                        clock,
                        config,
                        ids,
                        rng,
                        id_alloc,
                        entity_index,
                        session,
                        schema,
                        input,
                        events,
                        outcomes,
                        player_q,
                        boss_q,
                    );
                },
            )
            .expect("step_player_combat_input_system params valid");
        self.interact_input
            .run_deferred_manual(
                world,
                |(
                    clock,
                    ids,
                    session,
                    schema,
                    item_catalog,
                    input,
                    events,
                    outcomes,
                    player_q,
                    spots_q,
                    drops_q,
                )| {
                    step_player_interact_input_system(
                        clock,
                        ids,
                        session,
                        schema,
                        item_catalog,
                        input,
                        events,
                        outcomes,
                        player_q,
                        spots_q,
                        drops_q,
                    );
                },
            )
            .expect("step_player_interact_input_system params valid");
        self.inventory_cmds
            .run(
                world,
                |(commands, queue, outcomes, catalog, index, inventories)| {
                    process_inventory_commands(commands, queue, outcomes, catalog, index, inventories);
                },
            )
            .expect("process_inventory_commands params valid");
        self.crafting
            .run(
                world,
                |(commands, cmd_queue, outcomes, recipes, items, index, queues, inventories)| {
                    step_crafting(
                        commands,
                        cmd_queue,
                        outcomes,
                        recipes,
                        items,
                        index,
                        queues,
                        inventories,
                    );
                },
            )
            .expect("step_crafting params valid");
        self.survival_vitals
            .run_deferred_manual(
                world,
                |(clock, schema, index, rng, cmd_queue, outcomes, local, query, actor_healths)| {
                    step_survival_vitals(
                        clock,
                        schema,
                        index,
                        rng,
                        cmd_queue,
                        outcomes,
                        local,
                        query,
                        actor_healths,
                    );
                },
            )
            .expect("step_survival_vitals params valid");
        self.deer
            .run_deferred_manual(
                world,
                |(clock, rng, session, events, pond_q, player_q, deer_q)| {
                    step_deer_ecosystem_system(
                        clock, rng, session, events, pond_q, player_q, deer_q,
                    );
                },
            )
            .expect("step_deer_ecosystem_system params valid");
        self.arrows
            .run(
                world,
                |(
                    commands,
                    clock,
                    ids,
                    rng,
                    session,
                    id_alloc,
                    entity_index,
                    events,
                    arrows_q,
                    boss_q,
                )| {
                    step_arrow_projectiles_system(
                        commands,
                        clock,
                        ids,
                        rng,
                        session,
                        id_alloc,
                        entity_index,
                        events,
                        arrows_q,
                        boss_q,
                    );
                },
            )
            .expect("step_arrow_projectiles_system params valid");
        self.boss
            .run(
                world,
                |(
                    commands,
                    clock,
                    config,
                    ids,
                    rng,
                    session,
                    schema,
                    id_alloc,
                    entity_index,
                    events,
                    outcomes,
                    boss_q,
                    player_q,
                )| {
                    step_monster_boss_system(
                        commands,
                        clock,
                        config,
                        ids,
                        rng,
                        session,
                        schema,
                        id_alloc,
                        entity_index,
                        events,
                        outcomes,
                        boss_q,
                        player_q,
                    );
                },
            )
            .expect("step_monster_boss_system params valid");
        self.bookkeeping
            .run_deferred_manual(
                world,
                |(clock, ids, session, outcomes, events, player_q, spots_q)| {
                    step_bookkeeping_system(
                        clock, ids, session, outcomes, events, player_q, spots_q,
                    );
                },
            )
            .expect("step_bookkeeping_system params valid");
    }
}

/// Self-contained pure-Rust `bevy_ecs 0.20.1` headless simulation for the Hyper Demo loop.
pub struct HyperDemoWorld {
    world: World,
    runners: Box<HyperDemoRunners>,
}

impl fmt::Debug for HyperDemoWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HyperDemoWorld")
            .field("clock", &self.clock())
            .field("phase", &self.phase())
            .field("selected_hero", &self.selected_hero())
            .finish()
    }
}

impl Default for HyperDemoWorld {
    fn default() -> Self {
        Self::new(HyperDemoConfig::default())
    }
}

impl HyperDemoWorld {
    /// Creates a fresh [`HyperDemoWorld`] initialized in [`DemoPhase::CaveMenu`] with
    /// [`HeroKind::Quinn`] selected by default.
    #[must_use]
    pub fn new(config: HyperDemoConfig) -> Self {
        let mut world = World::new();
        world.insert_resource(SimClock::new(config.hz));
        world.insert_resource(SimRng::new(config.rng_seed));
        world.insert_resource(config);
        world.insert_resource(DemoSession::default());
        world.insert_resource(DemoInput::default());

        let mut interner = StringInterner::new();
        let ids = HyperDemoCatalogIds {
            item_wood: interner.intern_item("wood"),
            item_stone: interner.intern_item("stone"),
            item_herbs: interner.intern_item("herbs"),
            item_iron_ore: interner.intern_item("iron_ore"),
            item_boss_trophy: interner.intern_item("boss_trophy"),
            item_boss_hide: interner.intern_item("boss_hide"),
            item_starter_blade: interner.intern_item("starter_blade"),
            item_iron_blade: interner.intern_item("iron_blade"),
            item_hunting_bow: interner.intern_item("hunting_bow"),
            item_arrows: interner.intern_item("arrows"),
            item_healing_tonic: interner.intern_item("healing_tonic"),
            item_campfire: interner.intern_item("campfire"),
            station_workbench: interner.intern_station("workbench"),
            station_campfire: interner.intern_station("campfire"),
            recipe_campfire: interner.intern_recipe("craft_campfire"),
            recipe_healing_tonic: interner.intern_recipe("craft_healing_tonic"),
            recipe_iron_blade: interner.intern_recipe("craft_iron_blade"),
            recipe_arrows: interner.intern_recipe("craft_arrows"),
            meter_health: interner.intern_meter("health"),
            meter_stamina: interner.intern_meter("stamina"),
            meter_hunger: interner.intern_meter("hunger"),
            meter_thirst: interner.intern_meter("thirst"),
        };

        let mut item_catalog = SimItemCatalog::new();
        for def in [
            SimItemDef {
                id: ids.item_wood,
                max_stack: 50,
                weight: 1.0,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_stone,
                max_stack: 50,
                weight: 1.2,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_herbs,
                max_stack: 50,
                weight: 0.2,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_iron_ore,
                max_stack: 50,
                weight: 1.5,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_boss_trophy,
                max_stack: 1,
                weight: 2.0,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_boss_hide,
                max_stack: 10,
                weight: 1.5,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_starter_blade,
                max_stack: 1,
                weight: 2.0,
                equip_slot: Some(EquipSlot::MainHand),
            },
            SimItemDef {
                id: ids.item_iron_blade,
                max_stack: 1,
                weight: 3.2,
                equip_slot: Some(EquipSlot::MainHand),
            },
            SimItemDef {
                id: ids.item_hunting_bow,
                max_stack: 1,
                weight: 1.8,
                equip_slot: Some(EquipSlot::OffHand),
            },
            SimItemDef {
                id: ids.item_arrows,
                max_stack: 99,
                weight: 0.05,
                equip_slot: None,
            },
            SimItemDef {
                id: ids.item_healing_tonic,
                max_stack: 20,
                weight: 0.3,
                equip_slot: Some(EquipSlot::Consumable1),
            },
            SimItemDef {
                id: ids.item_campfire,
                max_stack: 5,
                weight: 2.5,
                equip_slot: None,
            },
        ] {
            item_catalog.register(def);
        }

        let mut recipe_catalog = RecipeCatalog::new();
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_campfire,
            station: None, // Personal crafting
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_wood,
                    quantity: 3,
                },
                RecipeIngredient {
                    item: ids.item_stone,
                    quantity: 2,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_campfire,
                quantity: 1,
            }],
            duration_ticks: 30,
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_healing_tonic,
            station: None, // Personal or station crafting
            inputs: vec![RecipeIngredient {
                item: ids.item_herbs,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: ids.item_healing_tonic,
                quantity: 1,
            }],
            duration_ticks: 30,
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_arrows,
            station: None, // Personal or station crafting
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_wood,
                    quantity: 1,
                },
                RecipeIngredient {
                    item: ids.item_stone,
                    quantity: 1,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_arrows,
                quantity: 6,
            }],
            duration_ticks: 24,
        });
        recipe_catalog.register(SimRecipe {
            id: ids.recipe_iron_blade,
            station: Some(ids.station_workbench), // Requires Workbench
            inputs: vec![
                RecipeIngredient {
                    item: ids.item_wood,
                    quantity: 2,
                },
                RecipeIngredient {
                    item: ids.item_iron_ore,
                    quantity: 3,
                },
            ],
            outputs: vec![RecipeIngredient {
                item: ids.item_iron_blade,
                quantity: 1,
            }],
            duration_ticks: 60,
        });

        let mut survival_schema = SurvivalSchema::new();
        survival_schema.register_meter(MeterDef {
            id: ids.meter_health,
            min: 0.0,
            max: 140.0,
            initial: 120.0,
            rate_per_sec: 0.0,
            low_threshold: Some(25.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_stamina,
            min: 0.0,
            max: 120.0,
            initial: 110.0,
            rate_per_sec: 18.0,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_hunger,
            min: 0.0,
            max: 100.0,
            initial: 90.0,
            rate_per_sec: -0.04,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        survival_schema.register_meter(MeterDef {
            id: ids.meter_thirst,
            min: 0.0,
            max: 100.0,
            initial: 90.0,
            rate_per_sec: -0.06,
            low_threshold: Some(20.0),
            high_threshold: None,
        });

        world.insert_resource(interner);
        world.insert_resource(ids);
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(item_catalog);
        world.insert_resource(recipe_catalog);
        world.insert_resource(survival_schema);

        world.insert_resource(SimEventQueue::<InventoryCmd>::new());
        world.insert_resource(SimEventQueue::<CraftCmd>::new());
        world.insert_resource(SimEventQueue::<VitalsCmd>::new());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());
        world.insert_resource(SimEventQueue::<DemoEvent>::new());

        let runners = Box::new(HyperDemoRunners::new(&mut world));

        Self { world, runners }
    }

    /// Registers all [`HyperDemoWorld`] systems on a reference `bevy_ecs::Schedule` for parity tests.
    #[doc(hidden)]
    pub fn register_schedule(schedule: &mut Schedule) {
        schedule.configure_sets(
            (
                HyperDemoPhase::Clock,
                HyperDemoPhase::Input,
                HyperDemoPhase::Inventory,
                HyperDemoPhase::Crafting,
                HyperDemoPhase::Vitals,
                HyperDemoPhase::Ecosystem,
                HyperDemoPhase::CombatAndBoss,
                HyperDemoPhase::Bookkeeping,
            )
                .chain(),
        );
        schedule.add_systems(advance_clock.in_set(HyperDemoPhase::Clock));
        schedule.add_systems(
            (
                step_player_combat_input_system,
                step_player_interact_input_system,
            )
                .chain()
                .in_set(HyperDemoPhase::Input),
        );
        schedule.add_systems(process_inventory_commands.in_set(HyperDemoPhase::Inventory));
        schedule.add_systems(step_crafting.in_set(HyperDemoPhase::Crafting));
        schedule.add_systems(step_survival_vitals.in_set(HyperDemoPhase::Vitals));
        schedule.add_systems(step_deer_ecosystem_system.in_set(HyperDemoPhase::Ecosystem));
        schedule.add_systems(
            (step_arrow_projectiles_system, step_monster_boss_system)
                .chain()
                .in_set(HyperDemoPhase::CombatAndBoss),
        );
        schedule.add_systems(step_bookkeeping_system.in_set(HyperDemoPhase::Bookkeeping));
    }

    /// Read-only access to the underlying `bevy_ecs::World`.
    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    /// Mutable access to the underlying `bevy_ecs::World`.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    /// Returns the current [`SimClock`].
    #[must_use]
    pub fn clock(&self) -> SimClock {
        *self.world.resource::<SimClock>()
    }

    /// Returns the active [`DemoPhase`].
    #[must_use]
    pub fn phase(&self) -> DemoPhase {
        self.world.resource::<DemoSession>().phase
    }

    /// Returns the active or default [`HeroKind`].
    #[must_use]
    pub fn selected_hero(&self) -> HeroKind {
        self.world.resource::<DemoSession>().selected_hero
    }

    /// Returns the [`DemoSession`] resource snapshot.
    #[must_use]
    pub fn session(&self) -> DemoSession {
        *self.world.resource::<DemoSession>()
    }

    /// Returns pre-interned catalog IDs.
    #[must_use]
    pub fn ids(&self) -> HyperDemoCatalogIds {
        *self.world.resource::<HyperDemoCatalogIds>()
    }

    /// Updates the Cave Menu hero selection preview while in [`DemoPhase::CaveMenu`].
    pub fn select_menu_hero(&mut self, hero: HeroKind) -> Result<(), HyperDemoError> {
        let mut session = self.world.resource_mut::<DemoSession>();
        if session.phase != DemoPhase::CaveMenu {
            return Err(HyperDemoError::InvalidPhase {
                expected: DemoPhase::CaveMenu,
                actual: session.phase,
            });
        }
        session.preview_hero = hero;
        session.selected_hero = hero;
        Ok(())
    }

    /// Transitions [`DemoPhase::CaveMenu`] -> [`DemoPhase::Playing`], spawning the chosen
    /// hero, forest pond, deer herd, big monster boss, gatherable spots, and workbench.
    pub fn start_demo(&mut self, hero: HeroKind) -> Result<(), HyperDemoError> {
        start_demo_in_world(&mut self.world, hero)
    }

    #[inline]
    fn step_one_tick(&mut self) {
        self.world.increment_change_tick();
        self.world
            .resource_mut::<SimEventQueue<SimOutcome>>()
            .clear();
        let next_tick = {
            let mut clock = self.world.resource_mut::<SimClock>();
            clock.advance();
            clock.tick
        };
        if (next_tick & 0xFFFF) == 0 {
            self.world.check_change_ticks();
        }
        self.runners.step(&mut self.world);
    }

    /// Advances one fixed 120 Hz tick with the supplied [`DemoInput`], returning a zero-alloc
    /// slice of events emitted during that tick.
    pub fn step_input(&mut self, input: DemoInput) -> &[DemoEvent] {
        *self.world.resource_mut::<DemoInput>() = input;
        self.step_one_tick();
        self.world.resource::<SimEventQueue<DemoEvent>>().as_slice()
    }

    /// Advances one fixed 120 Hz tick with the supplied [`DemoInput`].
    pub fn step_with_input(&mut self, input: DemoInput) -> Vec<DemoEvent> {
        self.step_input(input).to_vec()
    }

    /// Advances one fixed 120 Hz tick with default (idle) input.
    pub fn step_tick(&mut self) -> Vec<DemoEvent> {
        self.step_with_input(DemoInput::default())
    }

    /// Advances `ticks` fixed 120 Hz ticks with default (idle) input.
    pub fn step_n(&mut self, ticks: u64) {
        *self.world.resource_mut::<DemoInput>() = DemoInput::default();
        for _ in 0..ticks {
            self.step_one_tick();
        }
    }

    /// Returns events emitted during the most recent tick.
    #[must_use]
    pub fn events(&self) -> &[DemoEvent] {
        self.world.resource::<SimEventQueue<DemoEvent>>().as_slice()
    }

    /// Returns the player entity handle once spawned.
    #[must_use]
    pub fn player_entity(&self) -> Option<Entity> {
        let id = self.world.resource::<DemoSession>().player_id?;
        self.world.resource::<StableEntityIndex>().get(id)
    }

    /// Returns the player's current world position, if spawned.
    #[must_use]
    pub fn player_position(&self) -> Option<[f32; 3]> {
        let e = self.player_entity()?;
        self.world.get::<SpatialTransform>(e).map(|t| t.position)
    }

    /// Moves the player immediately to `position` (helpful for headless scenario setups).
    pub fn set_player_position(&mut self, position: [f32; 3]) -> Result<(), HyperDemoError> {
        let Some(e) = self.player_entity() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        if let Some(mut tf) = self.world.get_mut::<SpatialTransform>(e) {
            tf.position = position;
        }
        Ok(())
    }

    /// Returns the player's current health value.
    #[must_use]
    pub fn player_health(&self) -> f64 {
        let ids = self.ids();
        self.player_entity()
            .and_then(|e| self.world.get::<SurvivalMeters>(e))
            .and_then(|m| m.get(ids.meter_health))
            .unwrap_or(0.0)
    }

    /// Returns the player's current stamina value.
    #[must_use]
    pub fn player_stamina(&self) -> f64 {
        self.player_entity()
            .and_then(|e| self.world.get::<PlayerCombatState>(e))
            .map_or(0.0, |c| c.defense.stamina)
    }

    /// Returns a reference to the player's [`SimInventory`].
    #[must_use]
    pub fn player_inventory(&self) -> Option<&SimInventory> {
        let e = self.player_entity()?;
        self.world.get::<SimInventory>(e)
    }

    /// Returns a reference to the player's [`PlayerCombatState`].
    #[must_use]
    pub fn player_combat(&self) -> Option<&PlayerCombatState> {
        let e = self.player_entity()?;
        self.world.get::<PlayerCombatState>(e)
    }

    /// Returns a reference to the spawned [`PondSite`].
    #[must_use]
    pub fn pond(&self) -> Option<&PondSite> {
        let id = self.world.resource::<DemoSession>().pond_id?;
        let e = self.world.resource::<StableEntityIndex>().get(id)?;
        self.world.get::<PondSite>(e)
    }

    /// Returns a reference to the spawned [`MonsterBoss`].
    #[must_use]
    pub fn boss(&self) -> Option<&MonsterBoss> {
        let id = self.world.resource::<DemoSession>().boss_id?;
        let e = self.world.resource::<StableEntityIndex>().get(id)?;
        self.world.get::<MonsterBoss>(e)
    }

    /// Returns a snapshot of all [`DeerActor`] entities sorted by [`StableSimId`].
    #[must_use]
    pub fn deer_herd(&self) -> Vec<DeerActor> {
        let mut out = Vec::new();
        for arch in self.world.archetypes().iter() {
            for row in arch.entities() {
                if let Some(deer) = self.world.get::<DeerActor>(row.id()) {
                    out.push(deer.clone());
                }
            }
        }
        out.sort_by_key(|d| d.id);
        out
    }

    /// Returns all [`GatherSpot`] entities sorted by [`StableSimId`].
    #[must_use]
    pub fn gather_spots(&self) -> Vec<GatherSpot> {
        let mut out = Vec::new();
        for arch in self.world.archetypes().iter() {
            for row in arch.entities() {
                if let Some(spot) = self.world.get::<GatherSpot>(row.id()) {
                    out.push(spot.clone());
                }
            }
        }
        out.sort_by_key(|s| s.id);
        out
    }

    /// Returns all [`CraftingStation`] entities sorted by [`StableSimId`].
    #[must_use]
    pub fn crafting_stations(&self) -> Vec<CraftingStation> {
        let mut out = Vec::new();
        for arch in self.world.archetypes().iter() {
            for row in arch.entities() {
                if let Some(st) = self.world.get::<CraftingStation>(row.id()) {
                    out.push(st.clone());
                }
            }
        }
        out.sort_by_key(|s| s.id);
        out
    }

    /// Returns all [`BossLootDrop`] entities sorted by [`StableSimId`].
    #[must_use]
    pub fn loot_drops(&self) -> Vec<BossLootDrop> {
        let mut out = Vec::new();
        for arch in self.world.archetypes().iter() {
            for row in arch.entities() {
                if let Some(drop) = self.world.get::<BossLootDrop>(row.id()) {
                    out.push(drop.clone());
                }
            }
        }
        out.sort_by_key(|d| d.id);
        out
    }

    /// Explicitly draws (`drawn = true`) or sheaths (`drawn = false`) the player's weapon.
    pub fn set_weapon_drawn(&mut self, drawn: bool) -> Result<(), HyperDemoError> {
        let Some(e) = self.player_entity() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let Some(mut combat) = self.world.get_mut::<PlayerCombatState>(e) else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        if drawn {
            combat.begin_draw();
        } else {
            combat.begin_sheath();
        }
        Ok(())
    }

    /// Raises (`raise == true`) or lowers (`raise == false`) the player's guard / parry stance.
    pub fn guard_or_parry(&mut self, raise: bool) -> Result<bool, HyperDemoError> {
        let Some(e) = self.player_entity() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let tick = self.clock().tick;
        let require_drawn = self
            .world
            .resource::<HyperDemoConfig>()
            .require_drawn_for_combat;
        let Some(mut combat) = self.world.get_mut::<PlayerCombatState>(e) else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        if raise {
            if !combat.is_weapon_drawn() {
                if require_drawn {
                    combat.begin_draw();
                    return Err(HyperDemoError::WeaponSheathed);
                }
                combat.weapon_draw = WeaponDrawState::Drawn;
            }
            let attrs = combat.defense_attrs;
            Ok(combat.defense.raise_guard(&attrs, tick))
        } else {
            combat.defense.lower_guard();
            Ok(false)
        }
    }

    /// Initiates a dodge roll with invulnerability frames in `dir_xz` (defaults to facing).
    pub fn player_dodge_roll(
        &mut self,
        dir_xz: Option<[f32; 2]>,
    ) -> Result<DemoEvent, HyperDemoError> {
        execute_player_dodge(&mut self.world, dir_xz)
    }

    /// Executes a player light or heavy melee strike against the boss.
    pub fn player_melee_strike(
        &mut self,
        strike: MeleeStrikeKind,
    ) -> Result<DemoEvent, HyperDemoError> {
        execute_player_melee_strike(&mut self.world, strike)
    }

    /// Fires a bow arrow along `aim_dir` (defaults to facing direction), consuming 1 arrow.
    pub fn player_bow_shot(
        &mut self,
        aim_dir: Option<[f32; 3]>,
    ) -> Result<DemoEvent, HyperDemoError> {
        execute_player_bow_shot(&mut self.world, aim_dir)
    }

    /// Gathers from a specific [`GatherSpot`] within reach.
    pub fn gather_spot(&mut self, spot_id: StableSimId) -> Result<DemoEvent, HyperDemoError> {
        execute_gather_spot(&mut self.world, spot_id)
    }

    /// Gathers from the nearest ready [`GatherSpot`] within interaction range.
    pub fn gather_nearest(&mut self) -> Result<DemoEvent, HyperDemoError> {
        let Some(pos) = self.player_position() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let spot_id =
            find_nearest_ready_spot(&self.world, pos).ok_or(HyperDemoError::OutOfRange {
                distance_m: f32::MAX,
                max_range_m: 3.2,
            })?;
        execute_gather_spot(&mut self.world, spot_id)
    }

    /// Enqueues a personal hand-crafting job onto the player's portable [`CraftingQueue`].
    pub fn craft_personal(
        &mut self,
        recipe: RecipeId,
        batches: u32,
    ) -> Result<u64, HyperDemoError> {
        let session = *self.world.resource::<DemoSession>();
        let Some(player_id) = session.player_id else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        enqueue_craft_on_station_entity(&mut self.world, player_id, player_id, recipe, batches)
    }

    /// Enqueues a crafting job at `station_id` (`Workbench` or `Campfire`) after verifying range.
    pub fn craft_at_station(
        &mut self,
        station_id: StableSimId,
        recipe: RecipeId,
        batches: u32,
    ) -> Result<u64, HyperDemoError> {
        let session = *self.world.resource::<DemoSession>();
        let Some(player_id) = session.player_id else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let player_pos = self
            .player_position()
            .ok_or(HyperDemoError::NoActivePlayer)?;
        let Some(station_entity) = self.world.resource::<StableEntityIndex>().get(station_id)
        else {
            return Err(HyperDemoError::UnknownCraftingStation(station_id));
        };
        let Some(station) = self.world.get::<CraftingStation>(station_entity) else {
            return Err(HyperDemoError::UnknownCraftingStation(station_id));
        };
        let dist = len3(sub3(station.position, player_pos));
        if dist > station.interact_radius_m {
            return Err(HyperDemoError::OutOfRange {
                distance_m: dist,
                max_range_m: station.interact_radius_m,
            });
        }
        enqueue_craft_on_station_entity(&mut self.world, station_id, player_id, recipe, batches)
    }

    /// Places a crafted campfire kit from player inventory into the world as a [`CraftingStation`].
    pub fn place_campfire(&mut self) -> Result<StableSimId, HyperDemoError> {
        let ids = self.ids();
        let Some(player_entity) = self.player_entity() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let tf = *self
            .world
            .get::<SpatialTransform>(player_entity)
            .ok_or(HyperDemoError::NoActivePlayer)?;
        {
            let mut inv = self
                .world
                .get_mut::<SimInventory>(player_entity)
                .ok_or(HyperDemoError::NoActivePlayer)?;
            if inv.count(ids.item_campfire) == 0 {
                return Err(HyperDemoError::NoCampfireKit);
            }
            inv.remove(ids.item_campfire, 1)?;
        }
        mark_inventory_dirty(&mut self.world, player_entity);
        let dir = normalize3_or(tf.facing, [0.0, 0.0, 1.0]);
        let pos = [
            tf.position[0] + dir[0] * 1.8,
            0.0,
            tf.position[2] + dir[2] * 1.8,
        ];
        let station_id = spawn_station_in_world(
            &mut self.world,
            CraftingStationKind::Campfire,
            ids.station_campfire,
            "Campfire",
            pos,
        );
        let tick = self.clock().tick;
        self.world
            .resource_mut::<SimEventQueue<DemoEvent>>()
            .push(DemoEvent::StationSpawned {
                station_id,
                kind: CraftingStationKind::Campfire,
                position: pos,
                tick,
            });
        Ok(station_id)
    }

    /// Equips `item` from player inventory into `slot` and updates combat weapon bonuses.
    pub fn equip_item(&mut self, slot: EquipSlot, item: ItemId) -> Result<(), HyperDemoError> {
        let Some(player_entity) = self.player_entity() else {
            return Err(HyperDemoError::NoActivePlayer);
        };
        let ids = self.ids();
        let catalog = self.world.resource::<SimItemCatalog>().clone();
        let iron_blade_equipped = {
            let mut inv = self
                .world
                .get_mut::<SimInventory>(player_entity)
                .ok_or(HyperDemoError::NoActivePlayer)?;
            inv.equip(slot, item, &catalog)?;
            inv.equipped_in(EquipSlot::MainHand) == Some(ids.item_iron_blade)
        };
        mark_inventory_dirty(&mut self.world, player_entity);
        if let Some(mut combat) = self.world.get_mut::<PlayerCombatState>(player_entity) {
            combat.apply_equipped_blade(iron_blade_equipped);
        }
        Ok(())
    }

    /// Drinks one `healing_tonic` from player inventory, restoring health and stamina.
    pub fn use_healing_tonic(&mut self) -> Result<DemoEvent, HyperDemoError> {
        execute_use_healing_tonic(&mut self.world)
    }

    /// Collects nearby uncollected [`BossLootDrop`]s within [`DEFAULT_LOOT_PICKUP_RADIUS_M`].
    pub fn collect_nearby_loot(&mut self) -> Vec<DemoEvent> {
        execute_collect_nearby_loot(&mut self.world, DEFAULT_LOOT_PICKUP_RADIUS_M)
    }

    /// Drains [`DirtyInventory`] markers from every mutated inventory entity in deterministic ID order.
    pub fn flush_dirty_inventories(&mut self) -> Vec<StableSimId> {
        crate::inventory::flush_dirty_inventories(&mut self.world)
    }

    /// Computes a canonical FNV-1a 64-bit digest invariant to Bevy ECS entity slot ordering.
    #[must_use]
    pub fn digest(&mut self) -> u64 {
        let mut h = SimHasher::new();
        let clock = *self.world.resource::<SimClock>();
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
        h.write_u64(self.world.resource::<SimRng>().state());
        self.world.resource::<DemoSession>().hash_into(&mut h);

        if let Some(e) = self.player_entity() {
            if let Some(id) = self.world.get::<StableSimId>(e) {
                h.write_u64(id.0);
            }
            if let Some(tf) = self.world.get::<SpatialTransform>(e) {
                tf.hash_into(&mut h);
            }
            if let Some(c) = self.world.get::<PlayerCombatState>(e) {
                c.hash_into(&mut h);
            }
            if let Some(inv) = self.world.get::<SimInventory>(e) {
                h.write_u32(inv.slots.len() as u32);
                for s in &inv.slots {
                    h.write_u32(s.item.0);
                    h.write_u32(s.quantity);
                }
                h.write_u32(inv.equipped.len() as u32);
                for (slot, item) in &inv.equipped {
                    h.write_bytes(slot.as_str().as_bytes());
                    h.write_u32(item.0);
                }
            }
            if let Some(meters) = self.world.get::<SurvivalMeters>(e) {
                h.write_u64(meters.disabled_mask);
                h.write_u32(meters.meters.len() as u32);
                for m in &meters.meters {
                    h.write_u32(m.id.0);
                    h.write_f64(m.value);
                }
            }
            if let Some(q) = self.world.get::<CraftingQueue>(e) {
                hash_crafting_queue(&mut h, q);
            }
        }

        if let Some(pond) = self.pond() {
            pond.hash_into(&mut h);
        }
        if let Some(boss) = self.boss() {
            boss.hash_into(&mut h);
        }

        let deer = self.deer_herd();
        h.write_u32(deer.len() as u32);
        for d in &deer {
            d.hash_into(&mut h);
        }

        let spots = self.gather_spots();
        h.write_u32(spots.len() as u32);
        for s in &spots {
            s.hash_into(&mut h);
        }

        let mut station_rows = Vec::new();
        for st in self.crafting_stations() {
            let queue = self
                .world
                .resource::<StableEntityIndex>()
                .get(st.id)
                .and_then(|e| self.world.get::<CraftingQueue>(e))
                .cloned();
            station_rows.push((st, queue));
        }
        h.write_u32(station_rows.len() as u32);
        for (st, q) in &station_rows {
            st.hash_into(&mut h);
            if let Some(q) = q {
                hash_crafting_queue(&mut h, q);
            }
        }

        let mut arrows = Vec::new();
        for arch in self.world.archetypes().iter() {
            for row in arch.entities() {
                if let Some(a) = self.world.get::<ArrowProjectile>(row.id()) {
                    arrows.push(*a);
                }
            }
        }
        arrows.sort_by_key(|a| a.id);
        h.write_u32(arrows.len() as u32);
        for a in &arrows {
            a.hash_into(&mut h);
        }

        let drops = self.loot_drops();
        h.write_u32(drops.len() as u32);
        for drop in &drops {
            drop.hash_into(&mut h);
        }

        h.finish()
    }
}

// ============================================================================
// World Hydration & Entity Spawning
// ============================================================================

fn spawn_tracked_entity<B: bevy_ecs::bundle::Bundle>(
    world: &mut World,
    bundle: B,
) -> (StableSimId, Entity) {
    let stable_id = world.resource_mut::<StableIdAllocator>().alloc();
    let entity = world.spawn((stable_id, bundle)).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(stable_id, entity);
    (stable_id, entity)
}

fn spawn_station_in_world(
    world: &mut World,
    kind: CraftingStationKind,
    station_id: StationId,
    name: &str,
    position: [f32; 3],
) -> StableSimId {
    let id = world.resource_mut::<StableIdAllocator>().alloc();
    let station = CraftingStation {
        id,
        kind,
        station_id,
        name: name.to_owned(),
        position,
        interact_radius_m: 3.5,
    };
    let entity = world
        .spawn((id, station, CraftingQueue::bench(station_id)))
        .id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(id, entity);
    id
}

fn start_demo_in_world(world: &mut World, hero: HeroKind) -> Result<(), HyperDemoError> {
    let current_phase = world.resource::<DemoSession>().phase;
    if current_phase != DemoPhase::CaveMenu {
        return Err(HyperDemoError::InvalidPhase {
            expected: DemoPhase::CaveMenu,
            actual: current_phase,
        });
    }

    let config = *world.resource::<HyperDemoConfig>();
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let tick = world.resource::<SimClock>().tick;
    let profile = hero.profile();

    // Configure hero-specific max health and stamina in SurvivalSchema before creating player meters.
    {
        let mut schema = world.resource_mut::<SurvivalSchema>();
        if let Some(m) = schema.meter_mut(ids.meter_health) {
            m.max = profile.base_max_health;
            m.initial = profile.base_max_health;
        }
        if let Some(m) = schema.meter_mut(ids.meter_stamina) {
            m.max = profile.base_max_stamina;
            m.initial = profile.base_max_stamina;
        }
    }
    let schema_snapshot = world.resource::<SurvivalSchema>().clone();
    let item_catalog = world.resource::<SimItemCatalog>().clone();

    let mut inv = SimInventory::new(32, 250.0);
    let _ = inv.add(ids.item_starter_blade, 1, &item_catalog);
    let _ = inv.equip(EquipSlot::MainHand, ids.item_starter_blade, &item_catalog);
    let _ = inv.add(ids.item_hunting_bow, 1, &item_catalog);
    let _ = inv.equip(EquipSlot::OffHand, ids.item_hunting_bow, &item_catalog);
    let _ = inv.add(ids.item_arrows, 6, &item_catalog);

    let (player_id, _) = spawn_tracked_entity(
        world,
        (
            PlayerHeroTag { hero },
            SpatialTransform {
                position: [0.0, 0.0, 0.0],
                velocity: [0.0, 0.0, 0.0],
                facing: normalize3_or([0.7, 0.0, 0.7], [0.0, 0.0, 1.0]),
            },
            PlayerCombatState::for_hero(hero),
            inv,
            SurvivalMeters::from_schema(&schema_snapshot),
            ActiveStateEffects::default(),
            CraftingQueue::portable(),
        ),
    );

    // Forest Pond at configurable anchor (default [18.0, 0.0, 14.0], radius 7.5 m).
    let pond_id = world.resource_mut::<StableIdAllocator>().alloc();
    let pond = PondSite {
        id: pond_id,
        center: config.pond_anchor,
        radius_m: config.pond_radius_m,
        water_depth_m: 1.4,
    };
    let pond_entity = world.spawn((pond_id, pond.clone())).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(pond_id, pond_entity);

    // Deer herd around the forest pond (varied initial hydration so drinking occurs promptly).
    let deer_specs = [
        ([-11.2, 0.0, 0.0], 48.0, std::f32::consts::PI, 60),
        ([-1.5, 0.0, 10.8], 70.0, std::f32::consts::FRAC_PI_2, 300),
        ([11.4, 0.0, 0.5], 50.0, 0.0, 90),
        ([2.0, 0.0, -10.5], 82.0, -std::f32::consts::FRAC_PI_2, 420),
    ];
    for (idx, (offset, hydration, drink_angle, timer)) in deer_specs.into_iter().enumerate() {
        let pos = [pond.center[0] + offset[0], 0.0, pond.center[2] + offset[2]];
        let deer_id = world.resource_mut::<StableIdAllocator>().alloc();
        let facing = normalize3_or(sub3(pond.center, pos), [1.0, 0.0, 0.0]);
        let wander_offset = if idx % 2 == 0 {
            [2.0, 0.0, 1.5]
        } else {
            [-2.0, 0.0, 1.5]
        };
        let deer = DeerActor {
            id: deer_id,
            position: pos,
            velocity: [0.0, 0.0, 0.0],
            facing,
            home_anchor: pos,
            wander_target: [pos[0] + wander_offset[0], 0.0, pos[2] + wander_offset[2]],
            behavior: DeerBehavior::Grazing,
            hydration,
            thirst_threshold: 55.0,
            state_ticks_remaining: timer,
            perception_radius_m: 14.0,
            sprint_scare_radius_m: 16.0,
            attack_scare_radius_m: 20.0,
            walk_speed_mps: 2.1,
            flee_speed_mps: 7.8,
            drink_spot_angle_rad: drink_angle,
        };
        let e = world.spawn((deer_id, deer)).id();
        world
            .resource_mut::<StableEntityIndex>()
            .register(deer_id, e);
    }

    // Big monster boss patrolling the forest clearing / ruin ([42.0, 0.0, 28.0]).
    let boss_id = world.resource_mut::<StableIdAllocator>().alloc();
    let ba = config.boss_anchor;
    let boss = MonsterBoss {
        id: boss_id,
        name: "Ruin Behemoth".to_owned(),
        position: ba,
        velocity: [0.0, 0.0, 0.0],
        facing: [-1.0, 0.0, 0.0],
        home_anchor: ba,
        patrol_waypoints: vec![
            ba,
            [ba[0] + 5.0, 0.0, ba[2] - 3.0],
            [ba[0] + 3.0, 0.0, ba[2] + 5.0],
            [ba[0] - 5.0, 0.0, ba[2] + 3.0],
        ],
        patrol_index: 1,
        state: MonsterState::Patrol,
        pending_attack: MonsterAttackKind::MeleeSlam,
        health: 320.0,
        max_health: 320.0,
        poise: 100.0,
        max_poise: 100.0,
        armor: 12.0,
        telegraph_total_ticks: 48,
        telegraph_ticks_remaining: 0,
        state_ticks_remaining: 0,
        cooldown_ticks: 0,
        stagger_ticks_remaining: 0,
        aggro_radius_m: 22.0,
        melee_range_m: 4.0,
        charge_min_range_m: 7.5,
        charge_max_range_m: 18.0,
        slam_damage: 34.0,
        charge_damage: 42.0,
        slam_stun_damage: 26.0,
        charge_dir: [-1.0, 0.0, 0.0],
        hit_applied_this_attack: false,
        aggroed: false,
    };
    let boss_entity = world.spawn((boss_id, boss)).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(boss_id, boss_entity);

    // Gatherable Wood, Stone, Herbs, and IronOre spots near forest camp & pond.
    let gather_defs = [
        (
            GatherResourceKind::Wood,
            [3.0, 0.0, 1.5],
            ids.item_wood,
            2,
            10.0,
        ),
        (
            GatherResourceKind::Wood,
            [pond.center[0] - 7.5, 0.0, pond.center[2] - 6.0],
            ids.item_wood,
            2,
            10.0,
        ),
        (
            GatherResourceKind::Stone,
            [2.5, 0.0, -2.5],
            ids.item_stone,
            2,
            12.0,
        ),
        (
            GatherResourceKind::Stone,
            [pond.center[0] + 8.5, 0.0, pond.center[2] - 5.5],
            ids.item_stone,
            2,
            12.0,
        ),
        (
            GatherResourceKind::Herbs,
            [5.5, 0.0, 4.0],
            ids.item_herbs,
            2,
            6.0,
        ),
        (
            GatherResourceKind::Herbs,
            [pond.center[0] - 5.5, 0.0, pond.center[2] + 8.0],
            ids.item_herbs,
            2,
            6.0,
        ),
        (
            GatherResourceKind::IronOre,
            [6.0, 0.0, -2.0],
            ids.item_iron_ore,
            2,
            14.0,
        ),
        (
            GatherResourceKind::IronOre,
            [ba[0] - 10.0, 0.0, ba[2] - 6.0],
            ids.item_iron_ore,
            2,
            14.0,
        ),
    ];
    for (kind, pos, yield_item, yield_qty, stamina_cost) in gather_defs {
        let spot_id = world.resource_mut::<StableIdAllocator>().alloc();
        let spot = GatherSpot {
            id: spot_id,
            kind,
            position: pos,
            interact_radius_m: 3.2,
            charges: 3,
            max_charges: 3,
            stamina_cost,
            yield_item,
            yield_qty,
            respawn_duration_ticks: 600,
            respawn_ticks_remaining: 0,
        };
        let e = world.spawn((spot_id, spot)).id();
        world
            .resource_mut::<StableEntityIndex>()
            .register(spot_id, e);
    }

    // Forest camp crafting workbench.
    let workbench_id = spawn_station_in_world(
        world,
        CraftingStationKind::Workbench,
        ids.station_workbench,
        "Forest Outpost Workbench",
        [4.0, 0.0, 3.0],
    );

    {
        let mut session = world.resource_mut::<DemoSession>();
        session.phase = DemoPhase::Playing;
        session.preview_hero = hero;
        session.selected_hero = hero;
        session.quest_stage = DemoQuestStage::ExploreAndPrepare;
        session.player_id = Some(player_id);
        session.pond_id = Some(pond_id);
        session.boss_id = Some(boss_id);
        session.workbench_id = Some(workbench_id);
        session.started_at_tick = Some(tick);
    }

    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .push(DemoEvent::DemoStarted { hero, tick });
    Ok(())
}

// ============================================================================
// ECS Schedule Systems
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn step_player_combat_input_system(
    mut commands: Commands,
    clock: Res<SimClock>,
    config: Res<HyperDemoConfig>,
    ids: Res<HyperDemoCatalogIds>,
    mut rng: ResMut<SimRng>,
    mut id_alloc: ResMut<StableIdAllocator>,
    mut entity_index: ResMut<StableEntityIndex>,
    mut session: ResMut<DemoSession>,
    schema: Res<SurvivalSchema>,
    input: Res<DemoInput>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut player_q: Query<
        (
            &StableSimId,
            &mut SpatialTransform,
            &mut PlayerCombatState,
            &mut SimInventory,
            &mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
    mut boss_q: Query<&mut MonsterBoss>,
) {
    events.clear();
    if session.phase == DemoPhase::CaveMenu {
        return;
    }
    let Ok((&player_id, mut tf, mut combat, mut inv, mut meters)) = player_q.single_mut() else {
        return;
    };

    let tick = clock.tick;
    let dt = clock.dt_secs() as f32;
    let dt_f64 = clock.dt_secs();

    // Advance combat cooldowns, attack windows, defense timers, and draw/sheath progress.
    {
        let c = &mut *combat;
        c.melee_state.step_tick(&c.melee_spec);
        c.bow_state.step_tick(&c.bow_spec);
        c.defense.step_tick(&c.defense_attrs);
    }
    if combat.combo_window_ticks > 0 {
        combat.combo_window_ticks -= 1;
        if combat.combo_window_ticks == 0 {
            combat.combo_step = 0;
        }
    }
    if combat.dodge_ticks_remaining > 0 {
        combat.dodge_ticks_remaining -= 1;
    }
    if combat.iframe_ticks_remaining > 0 {
        combat.iframe_ticks_remaining -= 1;
    }
    if combat.dodge_cooldown_ticks > 0 {
        combat.dodge_cooldown_ticks -= 1;
    }
    if combat.attack_noise_ticks > 0 {
        combat.attack_noise_ticks -= 1;
    }

    if let Some(draw_req) = input.set_weapon_drawn {
        if draw_req {
            combat.begin_draw();
        } else {
            combat.begin_sheath();
        }
    }
    if let Some((drawn, state)) = combat.step_draw_transition(dt) {
        events.push(DemoEvent::WeaponDrawChanged { drawn, state, tick });
    }

    let health = meters.get(ids.meter_health).unwrap_or(0.0);
    if health <= 0.0 {
        combat.is_sprinting = false;
        tf.velocity = [0.0, 0.0, 0.0];
        return;
    }

    // Planar movement / dodge locomotion.
    let profile = combat.hero.profile();
    if combat.dodge_ticks_remaining > 0 {
        combat.is_sprinting = false;
        let speed = profile.dodge_speed_mps;
        tf.velocity = [
            combat.dodge_dir[0] * speed,
            0.0,
            combat.dodge_dir[2] * speed,
        ];
        tf.position[0] += tf.velocity[0] * dt;
        tf.position[2] += tf.velocity[2] * dt;
    } else {
        let move_vec = [input.move_xz[0], 0.0, input.move_xz[1]];
        let move_len = len3(move_vec);
        if move_len > 1e-4 {
            let dir = [move_vec[0] / move_len, 0.0, move_vec[2] / move_len];
            let can_sprint = input.sprint
                && !combat.defense.blocking
                && combat.defense.stamina > 1.0
                && combat.defense.stagger_remaining_ticks == 0;
            combat.is_sprinting = can_sprint;
            let speed = if can_sprint {
                let drain = (14.0 * dt_f64).min(combat.defense.stamina);
                combat.defense.stamina = (combat.defense.stamina - drain).max(0.0);
                let _ = meters.apply_delta(
                    player_id,
                    ids.meter_stamina,
                    -drain,
                    &schema,
                    &mut outcomes,
                );
                profile.sprint_speed_mps
            } else {
                profile.walk_speed_mps
            };
            let mag = move_len.min(1.0);
            tf.velocity = [dir[0] * speed * mag, 0.0, dir[2] * speed * mag];
            tf.position[0] += tf.velocity[0] * dt;
            tf.position[2] += tf.velocity[2] * dt;
            if input.aim_dir.is_none() {
                tf.facing = dir;
            }
        } else {
            combat.is_sprinting = false;
            tf.velocity = [0.0, 0.0, 0.0];
        }
    }

    if let Some(aim) = input.aim_dir {
        tf.facing = normalize3_or(aim, tf.facing);
    }

    // Dodge roll trigger.
    if input.dodge_roll {
        let dir = if len3([input.move_xz[0], 0.0, input.move_xz[1]]) > 1e-4 {
            [input.move_xz[0], 0.0, input.move_xz[1]]
        } else {
            tf.facing
        };
        match try_start_dodge(
            &mut combat,
            &mut meters,
            player_id,
            *ids,
            &schema,
            &mut outcomes,
            dir,
            tick,
        ) {
            Ok(ev) => events.push(ev),
            Err(error) => events.push(DemoEvent::CommandRejected { error, tick }),
        }
    }

    // Guard / parry hold.
    if combat.dodge_ticks_remaining == 0 && input.melee_strike.is_none() {
        if input.guard_held {
            if !combat.is_weapon_drawn() && !config.require_drawn_for_combat {
                combat.weapon_draw = WeaponDrawState::Drawn;
            }
            if combat.is_weapon_drawn() {
                let attrs = combat.defense_attrs;
                combat.defense.raise_guard(&attrs, tick);
            }
        } else {
            combat.defense.lower_guard();
        }
    }

    // Melee strike (light or heavy).
    if let Some(strike) = input.melee_strike {
        let mut boss_opt = boss_q.single_mut().ok();
        match apply_player_melee_strike(
            player_id,
            &tf,
            &mut combat,
            &mut meters,
            boss_opt.as_deref_mut(),
            &config,
            &ids,
            &schema,
            &mut rng,
            &mut outcomes,
            &mut session,
            &mut events,
            strike,
            tick,
        ) {
            Ok((ev, opt_drop)) => {
                if let Some(mut drop) = opt_drop {
                    let drop_id = id_alloc.alloc();
                    drop.id = drop_id;
                    let e = commands.spawn((drop_id, drop)).id();
                    entity_index.register(drop_id, e);
                }
                events.push(ev);
            }
            Err(error) => events.push(DemoEvent::CommandRejected { error, tick }),
        }
    }

    // Bow shot.
    if input.bow_shot {
        let proj_id = id_alloc.alloc();
        match apply_player_bow_shot(
            player_id,
            proj_id,
            &tf,
            &mut combat,
            &mut inv,
            &mut meters,
            &config,
            &ids,
            &schema,
            &mut outcomes,
            input.aim_dir,
            tick,
        ) {
            Ok((ev, proj)) => {
                let e = commands.spawn((proj_id, proj)).id();
                entity_index.register(proj_id, e);
                events.push(ev);
            }
            Err(error) => events.push(DemoEvent::CommandRejected { error, tick }),
        }
    }

    let can_regen_stamina = !combat.defense.blocking
        && combat.melee_state.attack_elapsed_ticks.is_none()
        && combat.bow_state.attack_elapsed_ticks.is_none()
        && combat.dodge_ticks_remaining == 0
        && !combat.is_sprinting;
    meters.set_enabled(ids.meter_stamina, can_regen_stamina);
}

#[allow(clippy::too_many_arguments)]
fn step_player_interact_input_system(
    clock: Res<SimClock>,
    ids: Res<HyperDemoCatalogIds>,
    mut session: ResMut<DemoSession>,
    schema: Res<SurvivalSchema>,
    item_catalog: Res<SimItemCatalog>,
    input: Res<DemoInput>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut player_q: Query<
        (
            &StableSimId,
            &SpatialTransform,
            &mut PlayerCombatState,
            &mut SimInventory,
            &mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
    mut spots_q: Query<&mut GatherSpot>,
    mut drops_q: Query<&mut BossLootDrop>,
) {
    if session.phase == DemoPhase::CaveMenu {
        return;
    }
    if !input.gather_nearest && !input.collect_loot && !input.use_healing_tonic {
        return;
    }
    let Ok((&player_id, tf, mut combat, mut inv, mut meters)) = player_q.single_mut() else {
        return;
    };
    let tick = clock.tick;
    if meters.get(ids.meter_health).unwrap_or(0.0) <= 0.0 {
        return;
    }

    // Gather nearest spot.
    if input.gather_nearest {
        let mut best: Option<(bevy_ecs::prelude::Mut<'_, GatherSpot>, f32)> = None;
        for spot in &mut spots_q {
            if !spot.is_ready() {
                continue;
            }
            let dist = len3(sub3(spot.position, tf.position));
            if dist <= spot.interact_radius_m {
                match &best {
                    None => best = Some((spot, dist)),
                    Some((_, best_dist)) if dist < *best_dist => best = Some((spot, dist)),
                    _ => {}
                }
            }
        }
        if let Some((mut spot, _)) = best {
            match harvest_spot_components(
                player_id,
                &mut spot,
                &mut inv,
                &mut combat,
                &mut meters,
                &item_catalog,
                &schema,
                &ids,
                &mut outcomes,
                &mut session,
                tick,
            ) {
                Ok(ev) => events.push(ev),
                Err(error) => events.push(DemoEvent::CommandRejected { error, tick }),
            }
        }
    }

    // Collect loot drops.
    if input.collect_loot {
        collect_drops_components(
            tf,
            &mut drops_q,
            &mut inv,
            &item_catalog,
            &ids,
            &mut session,
            &mut events,
            DEFAULT_LOOT_PICKUP_RADIUS_M,
            tick,
        );
    }

    // Healing tonic use.
    if input.use_healing_tonic {
        match consume_tonic_components(
            player_id,
            &mut inv,
            &mut combat,
            &mut meters,
            &schema,
            &ids,
            &mut outcomes,
            tick,
        ) {
            Ok(ev) => events.push(ev),
            Err(error) => events.push(DemoEvent::CommandRejected { error, tick }),
        }
    }
}

fn step_deer_ecosystem_system(
    clock: Res<SimClock>,
    mut rng: ResMut<SimRng>,
    mut session: ResMut<DemoSession>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    pond_q: Query<&PondSite>,
    player_q: Query<(&SpatialTransform, &PlayerCombatState), With<PlayerHeroTag>>,
    mut deer_q: Query<&mut DeerActor>,
) {
    if session.phase == DemoPhase::CaveMenu {
        return;
    }
    let Ok(pond) = pond_q.single() else {
        return;
    };
    let Ok((player_tf, player_combat)) = player_q.single() else {
        return;
    };

    let tick = clock.tick;
    let dt = clock.dt_secs() as f32;
    let dt_f64 = clock.dt_secs();
    let player_pos = player_tf.position;
    let player_attacking = player_combat.attack_noise_ticks > 0
        || player_combat.melee_state.attack_elapsed_ticks.is_some()
        || player_combat.bow_state.attack_elapsed_ticks.is_some();

    for mut deer in &mut deer_q {
        let prev = deer.behavior;
        let to_player = sub3(deer.position, player_pos);
        let dist_to_player = len3_xz(to_player);

        // 1. Threat evaluation: sprint, attack, or close crowding immediately scares deer.
        let scare_hit = (player_attacking && dist_to_player <= deer.attack_scare_radius_m)
            || (player_combat.is_sprinting && dist_to_player <= deer.sprint_scare_radius_m)
            || dist_to_player <= 5.5;

        if scare_hit {
            deer.behavior = DeerBehavior::Fleeing;
            deer.state_ticks_remaining = deer.state_ticks_remaining.max(360);
        } else if dist_to_player <= deer.perception_radius_m
            && deer.behavior != DeerBehavior::Fleeing
        {
            deer.behavior = DeerBehavior::Alert;
            deer.state_ticks_remaining = deer.state_ticks_remaining.max(90);
        }

        // 2. Behavioral state update & smooth steering.
        match deer.behavior {
            DeerBehavior::Grazing => {
                deer.hydration = (deer.hydration - 2.0 * dt_f64).max(0.0);
                deer.state_ticks_remaining = deer.state_ticks_remaining.saturating_sub(1);
                let wander_target = deer.wander_target;
                steer_toward_target(&mut deer, wander_target, 0.85, 3.0, 4.0, dt);
                if len3_xz(sub3(deer.wander_target, deer.position)) <= 0.45
                    && deer.state_ticks_remaining == 0
                {
                    let rx = (rng.next_f32() - 0.5) * 6.0;
                    let rz = (rng.next_f32() - 0.5) * 6.0;
                    deer.wander_target = [deer.home_anchor[0] + rx, 0.0, deer.home_anchor[2] + rz];
                    deer.state_ticks_remaining = 240;
                }
                if deer.hydration <= deer.thirst_threshold {
                    deer.behavior = DeerBehavior::WalkingToPond;
                }
            }
            DeerBehavior::WalkingToPond => {
                let target = pond.shoreline_point(deer.drink_spot_angle_rad);
                let dist_target = len3_xz(sub3(target, deer.position));
                let walk_speed = deer.walk_speed_mps;
                steer_toward_target(&mut deer, target, walk_speed, 5.5, 6.0, dt);
                keep_outside_pond_water(&mut deer, pond);
                if dist_target <= 0.55 {
                    deer.behavior = DeerBehavior::DrinkingAtPond;
                    deer.state_ticks_remaining = 240; // 2.0 s @ 120 Hz
                    deer.velocity = [0.0, 0.0, 0.0];
                    deer.facing = normalize3_or(sub3(pond.center, deer.position), deer.facing);
                    session.deer_observed_drinking = true;
                    events.push(DemoEvent::DeerStartedDrinking {
                        deer_id: deer.id,
                        tick,
                    });
                }
            }
            DeerBehavior::DrinkingAtPond => {
                deer.velocity = damp_vec3(deer.velocity, 12.0, dt);
                deer.facing = steer_dir(
                    deer.facing,
                    normalize3_or(sub3(pond.center, deer.position), deer.facing),
                    6.0 * dt,
                );
                deer.hydration = (deer.hydration + 25.0 * dt_f64).min(100.0);
                session.deer_observed_drinking = true;
                if deer.state_ticks_remaining > 0 {
                    deer.state_ticks_remaining -= 1;
                }
                if deer.state_ticks_remaining == 0 && deer.hydration >= 95.0 {
                    let rx = (rng.next_f32() - 0.5) * 4.0;
                    let rz = (rng.next_f32() - 0.5) * 4.0;
                    deer.wander_target = [deer.home_anchor[0] + rx, 0.0, deer.home_anchor[2] + rz];
                    deer.behavior = DeerBehavior::Grazing;
                    deer.state_ticks_remaining = 300;
                }
            }
            DeerBehavior::Alert => {
                deer.velocity = damp_vec3(deer.velocity, 10.0, dt);
                let look_dir = normalize3_or(sub3(player_pos, deer.position), deer.facing);
                deer.facing = steer_dir(deer.facing, look_dir, 8.0 * dt);
                if deer.state_ticks_remaining > 0 {
                    deer.state_ticks_remaining -= 1;
                }
                if deer.state_ticks_remaining == 0 && dist_to_player > deer.perception_radius_m {
                    deer.behavior = if deer.hydration <= deer.thirst_threshold {
                        DeerBehavior::WalkingToPond
                    } else {
                        DeerBehavior::Grazing
                    };
                    deer.state_ticks_remaining = 180;
                }
            }
            DeerBehavior::Fleeing => {
                let mut flee_dir = normalize3_or(to_player, [1.0, 0.0, 0.0]);
                // Skirt cleanly around pond water when fleeing across the shoreline.
                let next_probe = [
                    deer.position[0] + flee_dir[0] * 2.0,
                    0.0,
                    deer.position[2] + flee_dir[2] * 2.0,
                ];
                let from_pond = sub3(next_probe, pond.center);
                if len3_xz(from_pond) < pond.radius_m + 0.5 {
                    let radial = normalize3_or(sub3(deer.position, pond.center), [0.0, 0.0, 1.0]);
                    let tangent = [-radial[2], 0.0, radial[0]];
                    let sign = if dot3(tangent, flee_dir) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    flee_dir = normalize3_or(
                        [
                            radial[0] * 0.45 + tangent[0] * sign * 0.9,
                            0.0,
                            radial[2] * 0.45 + tangent[2] * sign * 0.9,
                        ],
                        flee_dir,
                    );
                }
                let flee_speed = deer.flee_speed_mps;
                steer_with_dir(&mut deer, flee_dir, flee_speed, 16.0, 10.0, dt);
                keep_outside_pond_water(&mut deer, pond);
                if deer.state_ticks_remaining > 0 {
                    deer.state_ticks_remaining -= 1;
                }
                if deer.state_ticks_remaining == 0
                    && dist_to_player > deer.sprint_scare_radius_m + 4.0
                {
                    deer.behavior = DeerBehavior::Grazing;
                    deer.state_ticks_remaining = 240;
                }
            }
        }

        if deer.behavior != prev {
            events.push(DemoEvent::DeerBehaviorChanged {
                deer_id: deer.id,
                previous: prev,
                current: deer.behavior,
                tick,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_arrow_projectiles_system(
    mut commands: Commands,
    clock: Res<SimClock>,
    ids: Res<HyperDemoCatalogIds>,
    mut rng: ResMut<SimRng>,
    mut session: ResMut<DemoSession>,
    mut id_alloc: ResMut<StableIdAllocator>,
    mut entity_index: ResMut<StableEntityIndex>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    mut arrows_q: Query<(Entity, &mut ArrowProjectile)>,
    mut boss_q: Query<&mut MonsterBoss>,
) {
    if session.phase == DemoPhase::CaveMenu {
        return;
    }
    let tick = clock.tick;
    let dt = clock.dt_secs() as f32;
    let mut boss_opt = boss_q.single_mut().ok();

    for (entity, mut arrow) in &mut arrows_q {
        if arrow.ttl_ticks == 0 {
            entity_index.unregister(arrow.id);
            commands.entity(entity).despawn();
            continue;
        }
        arrow.ttl_ticks -= 1;
        let prev_pos = arrow.position;
        let next_pos = [
            prev_pos[0] + arrow.velocity[0] * dt,
            prev_pos[1] + arrow.velocity[1] * dt,
            prev_pos[2] + arrow.velocity[2] * dt,
        ];
        arrow.position = next_pos;

        if let Some(boss) = boss_opt.as_deref_mut()
            && boss.is_alive()
            && segment_sphere_hit_xz(prev_pos, next_pos, boss.position, 1.9)
        {
            let mut attrs = arrow.attributes;
            let crit_roll = if boss.state == MonsterState::Staggered {
                attrs.crit_chance = 1.0;
                0.0
            } else {
                rng.next_f64()
            };
            let mut dummy_def = DefenseState::new(100.0, boss.max_poise);
            let dummy_attrs = DefenseAttributes {
                can_defend: false,
                ..DefenseAttributes::default()
            };
            let hit = resolve_attack_hit(
                &attrs,
                boss.armor,
                &mut dummy_def,
                &dummy_attrs,
                tick,
                crit_roll,
            );
            boss.health = (boss.health - hit.final_damage).max(0.0);
            boss.poise = (boss.poise - hit.stun_damage).max(0.0);
            boss.aggroed = true;
            if boss.state == MonsterState::Patrol && boss.health > 0.0 {
                let prev = boss.state;
                boss.state = MonsterState::Chasing;
                events.push(DemoEvent::BossStateChanged {
                    boss_id: boss.id,
                    previous: prev,
                    current: boss.state,
                    tick,
                });
            }
            if boss.poise <= 0.0 && boss.health > 0.0 && boss.state != MonsterState::Staggered {
                let prev = boss.state;
                boss.state = MonsterState::Staggered;
                boss.stagger_ticks_remaining = 96;
                boss.telegraph_ticks_remaining = 0;
                events.push(DemoEvent::BossStateChanged {
                    boss_id: boss.id,
                    previous: prev,
                    current: MonsterState::Staggered,
                    tick,
                });
            }
            events.push(DemoEvent::ArrowHitBoss {
                projectile_id: arrow.id,
                boss_id: boss.id,
                damage: hit.final_damage,
                is_crit: hit.is_crit,
                boss_remaining_hp: boss.health,
                tick,
            });
            if boss.health <= 0.0 {
                handle_boss_defeat(
                    boss,
                    &ids,
                    &mut session,
                    &mut commands,
                    &mut id_alloc,
                    &mut entity_index,
                    &mut events,
                    tick,
                );
            }

            entity_index.unregister(arrow.id);
            commands.entity(entity).despawn();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_monster_boss_system(
    mut commands: Commands,
    clock: Res<SimClock>,
    config: Res<HyperDemoConfig>,
    ids: Res<HyperDemoCatalogIds>,
    mut rng: ResMut<SimRng>,
    mut session: ResMut<DemoSession>,
    schema: Res<SurvivalSchema>,
    mut id_alloc: ResMut<StableIdAllocator>,
    mut entity_index: ResMut<StableEntityIndex>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut boss_q: Query<&mut MonsterBoss>,
    mut player_q: Query<
        (
            &StableSimId,
            &SpatialTransform,
            &mut PlayerCombatState,
            &mut SurvivalMeters,
        ),
        With<PlayerHeroTag>,
    >,
) {
    if session.phase == DemoPhase::CaveMenu {
        return;
    }
    let Ok(mut boss) = boss_q.single_mut() else {
        return;
    };
    if !boss.is_alive() {
        return;
    }
    let Ok((&player_id, player_tf, mut player_combat, mut player_meters)) = player_q.single_mut()
    else {
        return;
    };

    let tick = clock.tick;
    let dt = clock.dt_secs() as f32;
    let player_pos = player_tf.position;
    let player_alive = player_meters.get(ids.meter_health).unwrap_or(0.0) > 0.0;
    let prev_state = boss.state;

    if boss.cooldown_ticks > 0 {
        boss.cooldown_ticks -= 1;
    }

    let to_player = sub3(player_pos, boss.position);
    let dist = len3_xz(to_player);

    match boss.state {
        MonsterState::Patrol => {
            if player_alive && (boss.aggroed || dist <= boss.aggro_radius_m) {
                boss.aggroed = true;
                boss.state = MonsterState::Chasing;
            } else if !boss.patrol_waypoints.is_empty() {
                let wp = boss.patrol_waypoints[boss.patrol_index % boss.patrol_waypoints.len()];
                let to_wp = sub3(wp, boss.position);
                let d_wp = len3_xz(to_wp);
                if d_wp <= 0.35 {
                    boss.patrol_index = (boss.patrol_index + 1) % boss.patrol_waypoints.len();
                } else {
                    let dir = normalize3_or(to_wp, boss.facing);
                    boss.facing = dir;
                    let step = (2.2 * dt).min(d_wp);
                    boss.velocity = [dir[0] * 2.2, 0.0, dir[2] * 2.2];
                    boss.position[0] += dir[0] * step;
                    boss.position[2] += dir[2] * step;
                }
            }
        }
        MonsterState::Chasing => {
            if !player_alive {
                boss.state = MonsterState::Patrol;
                boss.aggroed = false;
                boss.velocity = [0.0, 0.0, 0.0];
            } else {
                let dir = normalize3_or(to_player, boss.facing);
                boss.facing = dir;
                if boss.cooldown_ticks == 0 && dist <= boss.melee_range_m {
                    boss.state = MonsterState::Windup;
                    boss.pending_attack = MonsterAttackKind::MeleeSlam;
                    boss.telegraph_total_ticks = 48;
                    boss.telegraph_ticks_remaining = 48;
                    boss.hit_applied_this_attack = false;
                    boss.velocity = [0.0, 0.0, 0.0];
                    events.push(DemoEvent::BossTelegraphStarted {
                        boss_id: boss.id,
                        attack_kind: MonsterAttackKind::MeleeSlam,
                        telegraph_ticks: 48,
                        tick,
                    });
                } else if boss.cooldown_ticks == 0
                    && dist >= boss.charge_min_range_m
                    && dist <= boss.charge_max_range_m
                {
                    boss.state = MonsterState::Windup;
                    boss.pending_attack = MonsterAttackKind::Charge;
                    boss.charge_dir = dir;
                    boss.telegraph_total_ticks = 54;
                    boss.telegraph_ticks_remaining = 54;
                    boss.hit_applied_this_attack = false;
                    boss.velocity = [0.0, 0.0, 0.0];
                    events.push(DemoEvent::BossTelegraphStarted {
                        boss_id: boss.id,
                        attack_kind: MonsterAttackKind::Charge,
                        telegraph_ticks: 54,
                        tick,
                    });
                } else {
                    let step = (4.6 * dt).min((dist - boss.melee_range_m * 0.75).max(0.0));
                    boss.velocity = [dir[0] * 4.6, 0.0, dir[2] * 4.6];
                    boss.position[0] += dir[0] * step;
                    boss.position[2] += dir[2] * step;
                }
            }
        }
        MonsterState::Windup => {
            boss.velocity = [0.0, 0.0, 0.0];
            if boss.pending_attack == MonsterAttackKind::MeleeSlam {
                boss.facing = normalize3_or(to_player, boss.facing);
            }
            if boss.telegraph_ticks_remaining > 1 {
                boss.telegraph_ticks_remaining -= 1;
            } else {
                boss.telegraph_ticks_remaining = 0;
                boss.hit_applied_this_attack = false;
                match boss.pending_attack {
                    MonsterAttackKind::MeleeSlam => {
                        boss.state = MonsterState::MeleeSlam;
                        boss.state_ticks_remaining = 20;
                    }
                    MonsterAttackKind::Charge => {
                        boss.state = MonsterState::Charge;
                        boss.state_ticks_remaining = 48;
                    }
                }
            }
        }
        MonsterState::MeleeSlam => {
            boss.velocity = [0.0, 0.0, 0.0];
            if !boss.hit_applied_this_attack && player_alive && dist <= boss.melee_range_m + 0.8 {
                boss.hit_applied_this_attack = true;
                let slam_dmg = boss.slam_damage;
                let slam_stun = boss.slam_stun_damage;
                resolve_boss_strike_against_player(
                    &mut boss,
                    MonsterAttackKind::MeleeSlam,
                    slam_dmg,
                    slam_stun,
                    player_id,
                    &mut player_combat,
                    &mut player_meters,
                    &config,
                    &ids,
                    &schema,
                    &mut rng,
                    &mut session,
                    &mut commands,
                    &mut id_alloc,
                    &mut entity_index,
                    &mut events,
                    &mut outcomes,
                    tick,
                );
            }
            if boss.is_alive() && boss.state == MonsterState::MeleeSlam {
                if boss.state_ticks_remaining > 1 {
                    boss.state_ticks_remaining -= 1;
                } else {
                    boss.state_ticks_remaining = 0;
                    boss.cooldown_ticks = 72;
                    boss.state = MonsterState::Chasing;
                }
            }
        }
        MonsterState::Charge => {
            let speed = 15.0_f32;
            boss.velocity = [boss.charge_dir[0] * speed, 0.0, boss.charge_dir[2] * speed];
            boss.position[0] += boss.velocity[0] * dt;
            boss.position[2] += boss.velocity[2] * dt;
            let current_dist = len3_xz(sub3(player_pos, boss.position));
            if !boss.hit_applied_this_attack && player_alive && current_dist <= 2.6 {
                boss.hit_applied_this_attack = true;
                let charge_dmg = boss.charge_damage;
                let charge_stun = boss.slam_stun_damage * 1.25;
                resolve_boss_strike_against_player(
                    &mut boss,
                    MonsterAttackKind::Charge,
                    charge_dmg,
                    charge_stun,
                    player_id,
                    &mut player_combat,
                    &mut player_meters,
                    &config,
                    &ids,
                    &schema,
                    &mut rng,
                    &mut session,
                    &mut commands,
                    &mut id_alloc,
                    &mut entity_index,
                    &mut events,
                    &mut outcomes,
                    tick,
                );
            }
            if boss.is_alive() && boss.state == MonsterState::Charge {
                if boss.state_ticks_remaining > 1 {
                    boss.state_ticks_remaining -= 1;
                } else {
                    boss.state_ticks_remaining = 0;
                    boss.velocity = [0.0, 0.0, 0.0];
                    boss.cooldown_ticks = 84;
                    boss.state = MonsterState::Chasing;
                }
            }
        }
        MonsterState::Staggered => {
            boss.velocity = [0.0, 0.0, 0.0];
            if boss.stagger_ticks_remaining > 1 {
                boss.stagger_ticks_remaining -= 1;
            } else {
                boss.stagger_ticks_remaining = 0;
                boss.poise = boss.max_poise;
                boss.cooldown_ticks = 48;
                boss.state = MonsterState::Chasing;
            }
        }
        MonsterState::Defeated => {}
    }

    if boss.state != prev_state {
        events.push(DemoEvent::BossStateChanged {
            boss_id: boss.id,
            previous: prev_state,
            current: boss.state,
            tick,
        });
    }
}

fn step_bookkeeping_system(
    clock: Res<SimClock>,
    ids: Res<HyperDemoCatalogIds>,
    mut session: ResMut<DemoSession>,
    outcomes: Res<SimEventQueue<SimOutcome>>,
    mut events: ResMut<SimEventQueue<DemoEvent>>,
    mut player_q: Query<
        (&SurvivalMeters, Ref<SimInventory>, &mut PlayerCombatState),
        With<PlayerHeroTag>,
    >,
    mut spots_q: Query<&mut GatherSpot>,
) {
    for ev in outcomes.as_slice() {
        if matches!(ev, SimOutcome::CraftBatchCompleted { .. }) {
            session.items_crafted = session.items_crafted.saturating_add(1);
        }
    }
    if session.phase == DemoPhase::CaveMenu {
        return;
    }

    for (meters, inv, mut combat) in &mut player_q {
        if let Some(stam) = meters.get(ids.meter_stamina) {
            combat.defense.stamina = stam.clamp(0.0, combat.defense.max_stamina);
        }
        if inv.is_changed() {
            let has_iron_blade = inv.equipped_in(EquipSlot::MainHand) == Some(ids.item_iron_blade);
            combat.apply_equipped_blade(has_iron_blade);
        }
    }

    let tick = clock.tick;
    for mut spot in &mut spots_q {
        if spot.respawn_ticks_remaining > 0 {
            spot.respawn_ticks_remaining -= 1;
            if spot.respawn_ticks_remaining == 0 {
                spot.charges = spot.max_charges;
                events.push(DemoEvent::ResourceRespawned {
                    spot_id: spot.id,
                    kind: spot.kind,
                    tick,
                });
            }
        }
    }
}

// ============================================================================
// Core Shared Simulation Actions (Imperative & ECS Parity)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn try_start_dodge(
    combat: &mut PlayerCombatState,
    meters: &mut SurvivalMeters,
    player_id: StableSimId,
    ids: HyperDemoCatalogIds,
    schema: &SurvivalSchema,
    outcomes: &mut SimEventQueue<SimOutcome>,
    dir: [f32; 3],
    tick: u64,
) -> Result<DemoEvent, HyperDemoError> {
    if combat.defense.stagger_remaining_ticks > 0 || combat.defense.guard_broken_remaining_ticks > 0
    {
        return Err(HyperDemoError::PlayerStaggered);
    }
    if combat.dodge_ticks_remaining > 0 || combat.dodge_cooldown_ticks > 0 {
        return Err(HyperDemoError::DodgeUnavailable);
    }
    let stamina_cost = 18.0;
    if combat.defense.stamina < stamina_cost {
        return Err(HyperDemoError::InsufficientStamina {
            needed: stamina_cost,
            available: combat.defense.stamina,
        });
    }
    combat.defense.lower_guard();
    combat.defense.stamina = (combat.defense.stamina - stamina_cost).max(0.0);
    let _ = meters.apply_delta(
        player_id,
        ids.meter_stamina,
        -stamina_cost,
        schema,
        outcomes,
    );

    let norm = normalize3_or([dir[0], 0.0, dir[2]], [0.0, 0.0, 1.0]);
    combat.dodge_dir = norm;
    combat.dodge_ticks_remaining = 36;
    combat.iframe_ticks_remaining = 22;
    combat.dodge_cooldown_ticks = 18;
    Ok(DemoEvent::DodgeRollStarted {
        direction: norm,
        iframe_ticks: 22,
        tick,
    })
}

fn execute_player_dodge(
    world: &mut World,
    dir_xz: Option<[f32; 2]>,
) -> Result<DemoEvent, HyperDemoError> {
    let session = *world.resource::<DemoSession>();
    let Some(player_id) = session.player_id else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let tick = world.resource::<SimClock>().tick;
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let schema = world.resource::<SurvivalSchema>().clone();
    let facing = world
        .get::<SpatialTransform>(player_entity)
        .ok_or(HyperDemoError::NoActivePlayer)?
        .facing;
    let dir = dir_xz.map_or(facing, |[x, z]| [x, 0.0, z]);

    let mut combat = world
        .get::<PlayerCombatState>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut meters = world
        .get::<SurvivalMeters>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut outcomes = SimEventQueue::<SimOutcome>::new();

    let ev = try_start_dodge(
        &mut combat,
        &mut meters,
        player_id,
        ids,
        &schema,
        &mut outcomes,
        dir,
        tick,
    )?;
    if let Some(mut c) = world.get_mut::<PlayerCombatState>(player_entity) {
        *c = combat;
    }
    if let Some(mut m) = world.get_mut::<SurvivalMeters>(player_entity) {
        *m = meters;
    }
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .push(ev.clone());
    Ok(ev)
}

#[allow(clippy::too_many_arguments)]
fn apply_player_melee_strike(
    player_id: StableSimId,
    tf: &SpatialTransform,
    combat: &mut PlayerCombatState,
    meters: &mut SurvivalMeters,
    boss_opt: Option<&mut MonsterBoss>,
    config: &HyperDemoConfig,
    ids: &HyperDemoCatalogIds,
    schema: &SurvivalSchema,
    rng: &mut SimRng,
    outcomes: &mut SimEventQueue<SimOutcome>,
    session: &mut DemoSession,
    events: &mut SimEventQueue<DemoEvent>,
    strike: MeleeStrikeKind,
    tick: u64,
) -> Result<(DemoEvent, Option<BossLootDrop>), HyperDemoError> {
    if combat.defense.stagger_remaining_ticks > 0 || combat.defense.guard_broken_remaining_ticks > 0
    {
        return Err(HyperDemoError::PlayerStaggered);
    }
    if !combat.is_weapon_drawn() {
        if config.require_drawn_for_combat {
            combat.begin_draw();
            return Err(HyperDemoError::WeaponSheathed);
        }
        combat.weapon_draw = WeaponDrawState::Drawn;
    }

    let next_step = if combat.combo_window_ticks > 0 && combat.combo_step < 3 {
        combat.combo_step + 1
    } else {
        1
    };
    let (dmg_mult, stam_mult, stun_mult) = match (strike, next_step) {
        (MeleeStrikeKind::Heavy, _) => (1.60, 1.35, 1.90),
        (MeleeStrikeKind::Light, 1) => (1.00, 1.00, 1.00),
        (MeleeStrikeKind::Light, 2) => (1.15, 1.00, 1.15),
        (MeleeStrikeKind::Light, _) => (1.45, 1.25, 1.50),
    };

    let mut swing_spec = combat.melee_spec.clone();
    swing_spec.attributes.base_damage *= dmg_mult;
    swing_spec.attributes.stamina_cost *= stam_mult;
    swing_spec.attributes.stun_damage *= stun_mult;

    combat.defense.lower_guard();
    let spent = combat
        .melee_state
        .try_start_attack(&swing_spec, &mut combat.defense.stamina)?;
    let _ = meters.apply_delta(player_id, ids.meter_stamina, -spent, schema, outcomes);
    combat.combo_step = next_step;
    combat.combo_window_ticks = if next_step >= 3 { 0 } else { 120 };
    combat.attack_noise_ticks = 20;

    let mut hit_boss = false;
    let mut damage = 0.0;
    let mut is_crit = false;
    let mut boss_remaining_hp = 0.0;
    let mut out_drop = None;

    if let Some(boss) = boss_opt
        && boss.is_alive()
    {
        let delta = sub3(boss.position, tf.position);
        let dist = len3_xz(delta);
        boss_remaining_hp = boss.health;
        let reach = (swing_spec.range_m as f32) + 1.2;
        if dist <= reach {
            let facing = normalize3_or(tf.facing, [0.0, 0.0, 1.0]);
            let in_arc = dist <= 2.0 || dot3(normalize3_or(delta, facing), facing) >= 0.0;
            if in_arc {
                let mut attrs = swing_spec.attributes;
                let crit_roll = if boss.state == MonsterState::Staggered {
                    attrs.crit_chance = 1.0;
                    0.0
                } else {
                    rng.next_f64()
                };
                let mut dummy_def = DefenseState::new(100.0, boss.max_poise);
                let dummy_attrs = DefenseAttributes {
                    can_defend: false,
                    ..DefenseAttributes::default()
                };
                let hit = resolve_attack_hit(
                    &attrs,
                    boss.armor,
                    &mut dummy_def,
                    &dummy_attrs,
                    tick,
                    crit_roll,
                );
                hit_boss = true;
                damage = hit.final_damage;
                is_crit = hit.is_crit;
                boss.health = (boss.health - hit.final_damage).max(0.0);
                boss.poise = (boss.poise - hit.stun_damage).max(0.0);
                boss.aggroed = true;
                boss_remaining_hp = boss.health;
                combat.melee_state.hit_applied_this_swing = true;

                if boss.state == MonsterState::Patrol && boss.health > 0.0 {
                    let prev = boss.state;
                    boss.state = MonsterState::Chasing;
                    events.push(DemoEvent::BossStateChanged {
                        boss_id: boss.id,
                        previous: prev,
                        current: boss.state,
                        tick,
                    });
                }
                if boss.poise <= 0.0 && boss.health > 0.0 && boss.state != MonsterState::Staggered {
                    let prev = boss.state;
                    boss.state = MonsterState::Staggered;
                    boss.stagger_ticks_remaining = 96;
                    boss.telegraph_ticks_remaining = 0;
                    events.push(DemoEvent::BossStateChanged {
                        boss_id: boss.id,
                        previous: prev,
                        current: MonsterState::Staggered,
                        tick,
                    });
                }
                if boss.health <= 0.0 {
                    out_drop = Some(build_boss_defeat_drop(boss, ids, session, events, tick));
                }
            }
        }
    }

    Ok((
        DemoEvent::PlayerMeleeAttack {
            strike,
            combo_step: next_step,
            hit_boss,
            damage,
            is_crit,
            boss_remaining_hp,
            tick,
        },
        out_drop,
    ))
}

fn execute_player_melee_strike(
    world: &mut World,
    strike: MeleeStrikeKind,
) -> Result<DemoEvent, HyperDemoError> {
    let session_copy = *world.resource::<DemoSession>();
    let Some(player_id) = session_copy.player_id else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let tick = world.resource::<SimClock>().tick;
    let config = *world.resource::<HyperDemoConfig>();
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let schema = world.resource::<SurvivalSchema>().clone();

    let tf = *world
        .get::<SpatialTransform>(player_entity)
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut combat = world
        .get::<PlayerCombatState>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut meters = world
        .get::<SurvivalMeters>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut boss_opt = session_copy
        .boss_id
        .and_then(|id| world.resource::<StableEntityIndex>().get(id))
        .and_then(|e| world.get::<MonsterBoss>(e).cloned());
    let mut rng = *world.resource::<SimRng>();
    let mut session = *world.resource::<DemoSession>();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let mut demo_events = SimEventQueue::<DemoEvent>::new();

    let (hit_ev, spawned_drop) = apply_player_melee_strike(
        player_id,
        &tf,
        &mut combat,
        &mut meters,
        boss_opt.as_mut(),
        &config,
        &ids,
        &schema,
        &mut rng,
        &mut outcomes,
        &mut session,
        &mut demo_events,
        strike,
        tick,
    )?;

    if let Some(mut c) = world.get_mut::<PlayerCombatState>(player_entity) {
        *c = combat;
    }
    if let Some(mut m) = world.get_mut::<SurvivalMeters>(player_entity) {
        *m = meters;
    }
    if let Some(boss) = boss_opt
        && let Some(boss_e) = session_copy
            .boss_id
            .and_then(|id| world.resource::<StableEntityIndex>().get(id))
        && let Some(mut b) = world.get_mut::<MonsterBoss>(boss_e)
    {
        *b = boss;
    }
    if let Some(mut drop) = spawned_drop {
        let drop_id = world.resource_mut::<StableIdAllocator>().alloc();
        drop.id = drop_id;
        let e = world.spawn((drop_id, drop)).id();
        world
            .resource_mut::<StableEntityIndex>()
            .register(drop_id, e);
    }

    *world.resource_mut::<SimRng>() = rng;
    *world.resource_mut::<DemoSession>() = session;
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    demo_events.push(hit_ev.clone());
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .extend(demo_events.drain());
    Ok(hit_ev)
}

#[allow(clippy::too_many_arguments)]
fn apply_player_bow_shot(
    player_id: StableSimId,
    proj_id: StableSimId,
    tf: &SpatialTransform,
    combat: &mut PlayerCombatState,
    inv: &mut SimInventory,
    meters: &mut SurvivalMeters,
    config: &HyperDemoConfig,
    ids: &HyperDemoCatalogIds,
    schema: &SurvivalSchema,
    outcomes: &mut SimEventQueue<SimOutcome>,
    aim_dir: Option<[f32; 3]>,
    tick: u64,
) -> Result<(DemoEvent, ArrowProjectile), HyperDemoError> {
    if combat.defense.stagger_remaining_ticks > 0 || combat.defense.guard_broken_remaining_ticks > 0
    {
        return Err(HyperDemoError::PlayerStaggered);
    }
    if !combat.is_weapon_drawn() {
        if config.require_drawn_for_combat {
            combat.begin_draw();
            return Err(HyperDemoError::WeaponSheathed);
        }
        combat.weapon_draw = WeaponDrawState::Drawn;
    }

    let arrow_count = inv.count(ids.item_arrows);
    if arrow_count == 0 {
        return Err(HyperDemoError::OutOfArrows);
    }
    combat.bow_state.ammo_in_mag = arrow_count;
    combat.defense.lower_guard();
    let spent = combat
        .bow_state
        .try_start_attack(&combat.bow_spec, &mut combat.defense.stamina)?;
    let _ = meters.apply_delta(player_id, ids.meter_stamina, -spent, schema, outcomes);
    inv.remove(ids.item_arrows, 1)?;
    combat.attack_noise_ticks = 24;

    let dir = normalize3_or(aim_dir.unwrap_or(tf.facing), tf.facing);
    let proj = ArrowProjectile {
        id: proj_id,
        position: [
            tf.position[0] + dir[0] * 0.6,
            1.3,
            tf.position[2] + dir[2] * 0.6,
        ],
        velocity: [dir[0] * 42.0, dir[1] * 42.0, dir[2] * 42.0],
        attributes: combat.bow_spec.attributes,
        ttl_ticks: 180,
    };

    Ok((
        DemoEvent::BowShotFired {
            projectile_id: proj_id,
            arrows_remaining: inv.count(ids.item_arrows),
            tick,
        },
        proj,
    ))
}

fn execute_player_bow_shot(
    world: &mut World,
    aim_dir: Option<[f32; 3]>,
) -> Result<DemoEvent, HyperDemoError> {
    let session = *world.resource::<DemoSession>();
    let Some(player_id) = session.player_id else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let tick = world.resource::<SimClock>().tick;
    let config = *world.resource::<HyperDemoConfig>();
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let schema = world.resource::<SurvivalSchema>().clone();

    let tf = *world
        .get::<SpatialTransform>(player_entity)
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut combat = world
        .get::<PlayerCombatState>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut inv = world
        .get::<SimInventory>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut meters = world
        .get::<SurvivalMeters>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;

    let proj_id = world.resource_mut::<StableIdAllocator>().alloc();
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let (ev, proj) = apply_player_bow_shot(
        player_id,
        proj_id,
        &tf,
        &mut combat,
        &mut inv,
        &mut meters,
        &config,
        &ids,
        &schema,
        &mut outcomes,
        aim_dir,
        tick,
    )?;

    let proj_entity = world.spawn((proj_id, proj)).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(proj_id, proj_entity);

    if let Some(mut c) = world.get_mut::<PlayerCombatState>(player_entity) {
        *c = combat;
    }
    if let Some(mut i) = world.get_mut::<SimInventory>(player_entity) {
        *i = inv;
    }
    mark_inventory_dirty(world, player_entity);
    if let Some(mut m) = world.get_mut::<SurvivalMeters>(player_entity) {
        *m = meters;
    }

    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .push(ev.clone());
    Ok(ev)
}

#[allow(clippy::too_many_arguments)]
fn resolve_boss_strike_against_player(
    boss: &mut MonsterBoss,
    attack_kind: MonsterAttackKind,
    damage: f64,
    stun_damage: f64,
    player_id: StableSimId,
    player_combat: &mut PlayerCombatState,
    player_meters: &mut SurvivalMeters,
    config: &HyperDemoConfig,
    ids: &HyperDemoCatalogIds,
    schema: &SurvivalSchema,
    rng: &mut SimRng,
    session: &mut DemoSession,
    commands: &mut Commands,
    id_alloc: &mut StableIdAllocator,
    entity_index: &mut StableEntityIndex,
    events: &mut SimEventQueue<DemoEvent>,
    outcomes: &mut SimEventQueue<SimOutcome>,
    tick: u64,
) {
    if player_combat.is_invulnerable() {
        events.push(DemoEvent::PlayerDodgedAttack {
            boss_id: boss.id,
            attack_kind,
            tick,
        });
        return;
    }

    let attrs = CombatAttributes {
        base_damage: damage,
        armor: 0.0,
        armor_penetration: 4.0,
        crit_chance: 0.05,
        crit_multiplier: 1.4,
        stun_damage,
        time_between_attacks_ticks: 60,
        stamina_cost: 0.0,
    };
    let before_stam = player_combat.defense.stamina;
    let hit = resolve_attack_hit(
        &attrs,
        player_combat.armor,
        &mut player_combat.defense,
        &player_combat.defense_attrs,
        tick,
        rng.next_f64(),
    );
    let stam_delta = player_combat.defense.stamina - before_stam;
    if stam_delta != 0.0 {
        let _ =
            player_meters.apply_delta(player_id, ids.meter_stamina, stam_delta, schema, outcomes);
    }
    if hit.final_damage > 0.0 {
        let _ = player_meters.apply_delta(
            player_id,
            ids.meter_health,
            -hit.final_damage,
            schema,
            outcomes,
        );
    }

    let player_remaining_hp = player_meters.get(ids.meter_health).unwrap_or(0.0);
    events.push(DemoEvent::BossAttackResolved {
        boss_id: boss.id,
        attack_kind,
        damage: hit.final_damage,
        defense_outcome: hit.defense_outcome,
        player_remaining_hp,
        tick,
    });

    if let DefenseOutcome::PerfectParry {
        reflected_damage,
        attacker_stagger_ticks,
        ..
    } = hit.defense_outcome
    {
        let total_stagger = attacker_stagger_ticks.saturating_add(config.parry_stagger_bonus_ticks);
        boss.health = (boss.health - reflected_damage).max(0.0);
        boss.poise = 0.0;
        boss.telegraph_ticks_remaining = 0;
        boss.state_ticks_remaining = 0;
        boss.stagger_ticks_remaining = total_stagger;
        boss.state = MonsterState::Staggered;
        events.push(DemoEvent::PerfectParry {
            boss_id: boss.id,
            reflected_damage,
            stagger_ticks: total_stagger,
            tick,
        });

        if boss.health <= 0.0 {
            handle_boss_defeat(
                boss,
                ids,
                session,
                commands,
                id_alloc,
                entity_index,
                events,
                tick,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_boss_defeat(
    boss: &mut MonsterBoss,
    ids: &HyperDemoCatalogIds,
    session: &mut DemoSession,
    commands: &mut Commands,
    id_alloc: &mut StableIdAllocator,
    entity_index: &mut StableEntityIndex,
    events: &mut SimEventQueue<DemoEvent>,
    tick: u64,
) {
    let mut drop = build_boss_defeat_drop(boss, ids, session, events, tick);
    let drop_id = id_alloc.alloc();
    drop.id = drop_id;
    let e = commands.spawn((drop_id, drop)).id();
    entity_index.register(drop_id, e);
}

fn build_boss_defeat_drop(
    boss: &mut MonsterBoss,
    ids: &HyperDemoCatalogIds,
    session: &mut DemoSession,
    events: &mut SimEventQueue<DemoEvent>,
    tick: u64,
) -> BossLootDrop {
    boss.state = MonsterState::Defeated;
    boss.velocity = [0.0, 0.0, 0.0];
    boss.telegraph_ticks_remaining = 0;
    boss.state_ticks_remaining = 0;

    let drop_num = session.next_loot_drop_id;
    session.next_loot_drop_id = session.next_loot_drop_id.wrapping_add(1);
    let items = vec![
        SimItemStack::new(ids.item_boss_trophy, 1),
        SimItemStack::new(ids.item_boss_hide, 2),
        SimItemStack::new(ids.item_iron_ore, 4),
    ];

    session.boss_defeated = true;
    session.quest_stage = DemoQuestStage::BossSlain;
    session.phase = DemoPhase::Victory;
    session.victory_at_tick = Some(tick);

    events.push(DemoEvent::BossDefeated {
        boss_id: boss.id,
        loot_drop_id: drop_num,
        items: items.clone(),
        tick,
    });
    let elapsed = tick.saturating_sub(session.started_at_tick.unwrap_or(0));
    events.push(DemoEvent::DemoVictory {
        hero: session.selected_hero,
        elapsed_ticks: elapsed,
        tick,
    });

    BossLootDrop {
        id: StableSimId(0),
        drop_id: drop_num,
        position: boss.position,
        items,
        collected: false,
    }
}

fn find_nearest_ready_spot(world: &World, player_pos: [f32; 3]) -> Option<StableSimId> {
    let mut best: Option<(StableSimId, f32)> = None;
    for arch in world.archetypes().iter() {
        for row in arch.entities() {
            if let Some(spot) = world.get::<GatherSpot>(row.id()) {
                if !spot.is_ready() {
                    continue;
                }
                let dist = len3(sub3(spot.position, player_pos));
                if dist <= spot.interact_radius_m {
                    match best {
                        None => best = Some((spot.id, dist)),
                        Some((_, best_dist)) if dist < best_dist => best = Some((spot.id, dist)),
                        _ => {}
                    }
                }
            }
        }
    }
    best.map(|(id, _)| id)
}

/// Inserts [`DirtyInventory`] on `entity` only when absent to avoid archetype/command churn.
fn mark_inventory_dirty(world: &mut World, entity: Entity) {
    if !world.entity(entity).contains::<DirtyInventory>() {
        world.entity_mut(entity).insert(DirtyInventory);
    }
}

#[allow(clippy::too_many_arguments)]
fn harvest_spot_components(
    player_id: StableSimId,
    spot: &mut GatherSpot,
    inv: &mut SimInventory,
    combat: &mut PlayerCombatState,
    meters: &mut SurvivalMeters,
    item_catalog: &SimItemCatalog,
    schema: &SurvivalSchema,
    ids: &HyperDemoCatalogIds,
    outcomes: &mut SimEventQueue<SimOutcome>,
    session: &mut DemoSession,
    tick: u64,
) -> Result<DemoEvent, HyperDemoError> {
    if spot.charges == 0 {
        return Err(HyperDemoError::SpotDepleted(
            spot.id,
            spot.respawn_ticks_remaining,
        ));
    }
    if combat.defense.stamina < spot.stamina_cost {
        return Err(HyperDemoError::InsufficientStamina {
            needed: spot.stamina_cost,
            available: combat.defense.stamina,
        });
    }
    inv.add(spot.yield_item, spot.yield_qty, item_catalog)?;
    combat.defense.stamina = (combat.defense.stamina - spot.stamina_cost).max(0.0);
    let _ = meters.apply_delta(
        player_id,
        ids.meter_stamina,
        -spot.stamina_cost,
        schema,
        outcomes,
    );

    spot.charges -= 1;
    if spot.charges == 0 {
        spot.respawn_ticks_remaining = spot.respawn_duration_ticks;
    }
    session.items_gathered = session.items_gathered.saturating_add(spot.yield_qty);

    Ok(DemoEvent::ResourceGathered {
        spot_id: spot.id,
        kind: spot.kind,
        item: spot.yield_item,
        quantity: spot.yield_qty,
        remaining_charges: spot.charges,
        tick,
    })
}

fn execute_gather_spot(
    world: &mut World,
    spot_id: StableSimId,
) -> Result<DemoEvent, HyperDemoError> {
    let session_copy = *world.resource::<DemoSession>();
    let Some(player_id) = session_copy.player_id else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(spot_entity) = world.resource::<StableEntityIndex>().get(spot_id) else {
        return Err(HyperDemoError::UnknownGatherSpot(spot_id));
    };

    let player_pos = world
        .get::<SpatialTransform>(player_entity)
        .ok_or(HyperDemoError::NoActivePlayer)?
        .position;
    let mut spot = world
        .get::<GatherSpot>(spot_entity)
        .cloned()
        .ok_or(HyperDemoError::UnknownGatherSpot(spot_id))?;

    let dist = len3(sub3(spot.position, player_pos));
    if dist > spot.interact_radius_m {
        return Err(HyperDemoError::OutOfRange {
            distance_m: dist,
            max_range_m: spot.interact_radius_m,
        });
    }

    let tick = world.resource::<SimClock>().tick;
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let item_catalog = world.resource::<SimItemCatalog>().clone();
    let schema = world.resource::<SurvivalSchema>().clone();
    let mut inv = world
        .get::<SimInventory>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut combat = world
        .get::<PlayerCombatState>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut meters = world
        .get::<SurvivalMeters>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut outcomes = SimEventQueue::<SimOutcome>::new();
    let mut session = session_copy;

    let ev = harvest_spot_components(
        player_id,
        &mut spot,
        &mut inv,
        &mut combat,
        &mut meters,
        &item_catalog,
        &schema,
        &ids,
        &mut outcomes,
        &mut session,
        tick,
    )?;

    if let Some(mut s) = world.get_mut::<GatherSpot>(spot_entity) {
        *s = spot;
    }
    if let Some(mut i) = world.get_mut::<SimInventory>(player_entity) {
        *i = inv;
    }
    if let Some(mut c) = world.get_mut::<PlayerCombatState>(player_entity) {
        *c = combat;
    }
    if let Some(mut m) = world.get_mut::<SurvivalMeters>(player_entity) {
        *m = meters;
    }
    mark_inventory_dirty(world, player_entity);
    *world.resource_mut::<DemoSession>() = session;
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .push(ev.clone());
    Ok(ev)
}

fn enqueue_craft_on_station_entity(
    world: &mut World,
    queue_id: StableSimId,
    actor_id: StableSimId,
    recipe: RecipeId,
    batches: u32,
) -> Result<u64, HyperDemoError> {
    let Some(queue_entity) = world.resource::<StableEntityIndex>().get(queue_id) else {
        return Err(HyperDemoError::UnknownCraftingStation(queue_id));
    };
    let Some(actor_entity) = world.resource::<StableEntityIndex>().get(actor_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };

    let recipes = world.resource::<RecipeCatalog>().clone();
    let mut queue = world
        .get::<CraftingQueue>(queue_entity)
        .cloned()
        .ok_or(HyperDemoError::UnknownCraftingStation(queue_id))?;
    let mut inv = world
        .get::<SimInventory>(actor_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;

    let job_id = queue.enqueue(actor_id, recipe, batches, &recipes, &mut inv)?;

    if let Some(mut q) = world.get_mut::<CraftingQueue>(queue_entity) {
        *q = queue;
    }
    if let Some(mut i) = world.get_mut::<SimInventory>(actor_entity) {
        *i = inv;
    }
    mark_inventory_dirty(world, actor_entity);
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .push(SimOutcome::CraftEnqueued {
            station: queue_id,
            job_id,
            recipe,
            batches,
        });
    Ok(job_id)
}

#[allow(clippy::too_many_arguments)]
fn consume_tonic_components(
    player_id: StableSimId,
    inv: &mut SimInventory,
    combat: &mut PlayerCombatState,
    meters: &mut SurvivalMeters,
    schema: &SurvivalSchema,
    ids: &HyperDemoCatalogIds,
    outcomes: &mut SimEventQueue<SimOutcome>,
    tick: u64,
) -> Result<DemoEvent, HyperDemoError> {
    if inv.count(ids.item_healing_tonic) == 0 {
        return Err(HyperDemoError::NoHealingTonic);
    }
    inv.remove(ids.item_healing_tonic, 1)?;
    let hp_before = meters.get(ids.meter_health).unwrap_or(0.0);
    let _ = meters.apply_delta(player_id, ids.meter_health, 45.0, schema, outcomes);
    let hp_after = meters.get(ids.meter_health).unwrap_or(hp_before);

    let stam_before = combat.defense.stamina;
    let _ = meters.apply_delta(player_id, ids.meter_stamina, 30.0, schema, outcomes);
    combat.defense.stamina = meters.get(ids.meter_stamina).unwrap_or(stam_before);

    Ok(DemoEvent::ConsumableUsed {
        item: ids.item_healing_tonic,
        health_restored: (hp_after - hp_before).max(0.0),
        stamina_restored: (combat.defense.stamina - stam_before).max(0.0),
        tick,
    })
}

fn execute_use_healing_tonic(world: &mut World) -> Result<DemoEvent, HyperDemoError> {
    let session = *world.resource::<DemoSession>();
    let Some(player_id) = session.player_id else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Err(HyperDemoError::NoActivePlayer);
    };
    let tick = world.resource::<SimClock>().tick;
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let schema = world.resource::<SurvivalSchema>().clone();

    let mut inv = world
        .get::<SimInventory>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut combat = world
        .get::<PlayerCombatState>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut meters = world
        .get::<SurvivalMeters>(player_entity)
        .cloned()
        .ok_or(HyperDemoError::NoActivePlayer)?;
    let mut outcomes = SimEventQueue::<SimOutcome>::new();

    let ev = consume_tonic_components(
        player_id,
        &mut inv,
        &mut combat,
        &mut meters,
        &schema,
        &ids,
        &mut outcomes,
        tick,
    )?;

    if let Some(mut i) = world.get_mut::<SimInventory>(player_entity) {
        *i = inv;
    }
    if let Some(mut c) = world.get_mut::<PlayerCombatState>(player_entity) {
        *c = combat;
    }
    if let Some(mut m) = world.get_mut::<SurvivalMeters>(player_entity) {
        *m = meters;
    }
    mark_inventory_dirty(world, player_entity);
    world
        .resource_mut::<SimEventQueue<SimOutcome>>()
        .extend(outcomes.drain());
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .push(ev.clone());
    Ok(ev)
}

#[allow(clippy::too_many_arguments)]
fn collect_drops_components(
    player_tf: &SpatialTransform,
    drops_q: &mut Query<&mut BossLootDrop>,
    inv: &mut SimInventory,
    item_catalog: &SimItemCatalog,
    ids: &HyperDemoCatalogIds,
    session: &mut DemoSession,
    events: &mut SimEventQueue<DemoEvent>,
    radius_m: f32,
    tick: u64,
) {
    let mut ordered_ids: Vec<StableSimId> = drops_q
        .iter()
        .filter(|d| !d.collected && len3(sub3(d.position, player_tf.position)) <= radius_m)
        .map(|d| d.id)
        .collect();
    ordered_ids.sort();

    for id in ordered_ids {
        for mut drop in drops_q.iter_mut() {
            if drop.id != id || drop.collected {
                continue;
            }
            let mut collected = Vec::new();
            for stack in &drop.items {
                if inv.add(stack.item, stack.quantity, item_catalog).is_ok() {
                    collected.push(*stack);
                    if stack.item == ids.item_boss_trophy {
                        session.boss_trophy_collected = true;
                        session.quest_stage = DemoQuestStage::Completed;
                    }
                }
            }
            drop.collected = true;
            events.push(DemoEvent::LootCollected {
                loot_drop_id: drop.drop_id,
                items: collected,
                tick,
            });
        }
    }
}

fn execute_collect_nearby_loot(world: &mut World, radius_m: f32) -> Vec<DemoEvent> {
    let session_copy = *world.resource::<DemoSession>();
    let Some(player_id) = session_copy.player_id else {
        return Vec::new();
    };
    let Some(player_entity) = world.resource::<StableEntityIndex>().get(player_id) else {
        return Vec::new();
    };
    let Some(tf) = world.get::<SpatialTransform>(player_entity).copied() else {
        return Vec::new();
    };
    let Some(mut inv) = world.get::<SimInventory>(player_entity).cloned() else {
        return Vec::new();
    };

    let tick = world.resource::<SimClock>().tick;
    let ids = *world.resource::<HyperDemoCatalogIds>();
    let item_catalog = world.resource::<SimItemCatalog>().clone();
    let mut session = session_copy;
    let mut emitted = Vec::new();

    let mut drop_entities: Vec<(StableSimId, Entity)> = Vec::new();
    for arch in world.archetypes().iter() {
        for row in arch.entities() {
            if let Some(drop) = world.get::<BossLootDrop>(row.id())
                && !drop.collected
                && len3(sub3(drop.position, tf.position)) <= radius_m
            {
                drop_entities.push((drop.id, row.id()));
            }
        }
    }
    drop_entities.sort_by_key(|(id, _)| *id);

    for (_, drop_entity) in drop_entities {
        let Some(mut drop) = world.get_mut::<BossLootDrop>(drop_entity) else {
            continue;
        };
        let mut collected = Vec::new();
        for stack in &drop.items {
            if inv.add(stack.item, stack.quantity, &item_catalog).is_ok() {
                collected.push(*stack);
                if stack.item == ids.item_boss_trophy {
                    session.boss_trophy_collected = true;
                    session.quest_stage = DemoQuestStage::Completed;
                }
            }
        }
        drop.collected = true;
        emitted.push(DemoEvent::LootCollected {
            loot_drop_id: drop.drop_id,
            items: collected,
            tick,
        });
    }

    if let Some(mut i) = world.get_mut::<SimInventory>(player_entity) {
        *i = inv;
    }
    mark_inventory_dirty(world, player_entity);
    *world.resource_mut::<DemoSession>() = session;
    world
        .resource_mut::<SimEventQueue<DemoEvent>>()
        .extend(emitted.clone());
    emitted
}

// ============================================================================
// Deterministic Steering & Math Helpers
// ============================================================================

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn len3_xz(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[2] * v[2]).sqrt()
}

fn normalize3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l <= 1e-6 {
        fallback
    } else {
        [v[0] / l, v[1] / l, v[2] / l]
    }
}

fn damp_vec3(v: [f32; 3], rate: f32, dt: f32) -> [f32; 3] {
    let k = (1.0 - rate * dt).clamp(0.0, 1.0);
    [v[0] * k, v[1] * k, v[2] * k]
}

fn steer_dir(current: [f32; 3], target: [f32; 3], alpha: f32) -> [f32; 3] {
    let t = alpha.clamp(0.0, 1.0);
    normalize3_or(
        [
            current[0] + (target[0] - current[0]) * t,
            0.0,
            current[2] + (target[2] - current[2]) * t,
        ],
        target,
    )
}

fn steer_toward_target(
    deer: &mut DeerActor,
    target: [f32; 3],
    speed_mps: f32,
    accel: f32,
    turn_rate: f32,
    dt: f32,
) {
    let delta = sub3(target, deer.position);
    let dist = len3_xz(delta);
    if dist <= 0.15 {
        deer.velocity = damp_vec3(deer.velocity, 10.0, dt);
        return;
    }
    let dir = [delta[0] / dist, 0.0, delta[2] / dist];
    let target_speed = speed_mps.min(dist / dt.max(1e-4));
    steer_with_dir(deer, dir, target_speed, accel, turn_rate, dt);
}

fn steer_with_dir(
    deer: &mut DeerActor,
    desired_dir: [f32; 3],
    target_speed: f32,
    accel: f32,
    turn_rate: f32,
    dt: f32,
) {
    let desired_vel = [
        desired_dir[0] * target_speed,
        0.0,
        desired_dir[2] * target_speed,
    ];
    let diff = sub3(desired_vel, deer.velocity);
    let diff_len = len3_xz(diff);
    let max_dv = accel * dt;
    if diff_len > max_dv && diff_len > 1e-6 {
        let scale = max_dv / diff_len;
        deer.velocity[0] += diff[0] * scale;
        deer.velocity[2] += diff[2] * scale;
    } else {
        deer.velocity[0] = desired_vel[0];
        deer.velocity[2] = desired_vel[2];
    }
    deer.position[0] += deer.velocity[0] * dt;
    deer.position[2] += deer.velocity[2] * dt;
    if len3_xz(deer.velocity) > 0.05 {
        deer.facing = steer_dir(
            deer.facing,
            normalize3_or(deer.velocity, desired_dir),
            turn_rate * dt,
        );
    }
}

fn keep_outside_pond_water(deer: &mut DeerActor, pond: &PondSite) {
    let from_center = sub3(deer.position, pond.center);
    let d = len3_xz(from_center);
    let min_r = pond.radius_m + 0.25;
    if d < min_r {
        let radial = normalize3_or(from_center, [1.0, 0.0, 0.0]);
        deer.position[0] = pond.center[0] + radial[0] * min_r;
        deer.position[2] = pond.center[2] + radial[2] * min_r;
    }
}

fn segment_sphere_hit_xz(a: [f32; 3], b: [f32; 3], center: [f32; 3], radius: f32) -> bool {
    let ab = [b[0] - a[0], 0.0, b[2] - a[2]];
    let ac = [center[0] - a[0], 0.0, center[2] - a[2]];
    let ab_len_sq = ab[0] * ab[0] + ab[2] * ab[2];
    let t = if ab_len_sq <= 1e-8 {
        0.0
    } else {
        ((ac[0] * ab[0] + ac[2] * ab[2]) / ab_len_sq).clamp(0.0, 1.0)
    };
    let closest = [a[0] + ab[0] * t, 0.0, a[2] + ab[2] * t];
    len3_xz(sub3(center, closest)) <= radius
}

fn write_vec3(h: &mut SimHasher, v: [f32; 3]) {
    for c in v {
        h.write_f32(c);
    }
}

fn hash_crafting_queue(h: &mut SimHasher, q: &CraftingQueue) {
    h.write_bool(q.is_bench);
    h.write_u64(q.next_job_id);
    h.write_bool(q.active.is_some());
    if let Some(job) = &q.active {
        h.write_u64(job.job_id);
        h.write_u32(job.recipe.0);
        h.write_u32(job.total_batches);
        h.write_u32(job.completed_batches);
        h.write_u32(job.ticks_remaining_in_batch);
    }
    h.write_u32(q.waiting.len() as u32);
    for job in &q.waiting {
        h.write_u64(job.job_id);
        h.write_u32(job.recipe.0);
        h.write_u32(job.total_batches);
        h.write_u32(job.completed_batches);
        h.write_u32(job.ticks_remaining_in_batch);
    }
}

// ============================================================================
// Unit Tests & 10,000-Tick Benchmark
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn cave_menu_defaults_to_quinn_and_start_demo_spawns_world() {
        let mut sim = HyperDemoWorld::default();
        assert_eq!(sim.phase(), DemoPhase::CaveMenu);
        assert_eq!(sim.selected_hero(), HeroKind::Quinn);
        assert!(sim.selected_hero().is_female());
        assert!(sim.player_entity().is_none());
        assert!(sim.pond().is_none());
        assert!(sim.boss().is_none());

        // Stepping in CaveMenu keeps phase in CaveMenu and spawns nothing prematurely.
        sim.step_n(10);
        assert_eq!(sim.phase(), DemoPhase::CaveMenu);
        assert_eq!(sim.clock().tick, 10);

        // Previewing Manny and returning to Quinn works in CaveMenu.
        sim.select_menu_hero(HeroKind::Manny).unwrap();
        assert_eq!(sim.selected_hero(), HeroKind::Manny);
        sim.select_menu_hero(HeroKind::Quinn).unwrap();
        assert_eq!(sim.selected_hero(), HeroKind::Quinn);

        // start_demo(HeroKind::Quinn) transitions CaveMenu -> Playing and spawns all demo actors.
        sim.start_demo(HeroKind::Quinn)
            .expect("start demo as Quinn");
        assert_eq!(sim.phase(), DemoPhase::Playing);
        assert_eq!(sim.selected_hero(), HeroKind::Quinn);
        assert!(sim.player_entity().is_some());

        let pond = sim.pond().expect("pond spawned");
        assert_eq!(pond.center, DEFAULT_POND_ANCHOR);
        assert!((pond.radius_m - DEFAULT_POND_RADIUS_M).abs() < 1e-5);

        let boss = sim.boss().expect("boss spawned");
        assert_eq!(boss.home_anchor, DEFAULT_BOSS_ANCHOR);
        assert_eq!(boss.state, MonsterState::Patrol);

        assert_eq!(sim.deer_herd().len(), 4);
        assert_eq!(sim.gather_spots().len(), 8);
        assert_eq!(sim.crafting_stations().len(), 1);
        assert_eq!(sim.session().quest_stage, DemoQuestStage::ExploreAndPrepare);

        // Starting again outside CaveMenu rejects cleanly.
        let err = sim.start_demo(HeroKind::Manny).unwrap_err();
        assert_eq!(
            err,
            HyperDemoError::InvalidPhase {
                expected: DemoPhase::CaveMenu,
                actual: DemoPhase::Playing
            }
        );
    }

    #[test]
    fn deer_pond_drinking_cycle_and_fleeing_on_approach() {
        let mut sim = HyperDemoWorld::new(HyperDemoConfig {
            pond_anchor: [18.0, 0.0, 14.0],
            pond_radius_m: 7.5,
            ..HyperDemoConfig::default()
        });
        sim.start_demo(HeroKind::Quinn).unwrap();

        let mut saw_walking_to_pond = false;
        let mut saw_drinking = false;
        let mut saw_returned_grazing = false;

        // Player remains peacefully at cave exit [0, 0, 0] while thirsty deer walk to the pond and drink.
        for _ in 0..900 {
            sim.step_tick();
            for deer in sim.deer_herd() {
                if deer.behavior == DeerBehavior::WalkingToPond {
                    saw_walking_to_pond = true;
                }
                if deer.behavior == DeerBehavior::DrinkingAtPond {
                    saw_drinking = true;
                }
                if saw_drinking && deer.behavior == DeerBehavior::Grazing && deer.hydration >= 95.0
                {
                    saw_returned_grazing = true;
                }
            }
        }
        assert!(saw_walking_to_pond, "thirsty deer should walk to pond");
        assert!(saw_drinking, "deer should drink at pond shoreline");
        assert!(
            saw_returned_grazing,
            "deer should resume grazing after drinking"
        );
        assert!(sim.session().deer_observed_drinking);

        // Move near the west pond edge slowly (walk, not sprint) -> deer enters Alert.
        let first_deer = sim.deer_herd()[0].clone();
        let approach_pos = [first_deer.position[0] - 9.0, 0.0, first_deer.position[2]];
        sim.set_player_position(approach_pos).unwrap();
        sim.step_with_input(DemoInput {
            move_xz: [1.0, 0.0],
            sprint: false,
            ..DemoInput::default()
        });
        assert!(
            sim.deer_herd()
                .iter()
                .any(|d| d.behavior == DeerBehavior::Alert),
            "slow approach inside perception radius should make deer Alert"
        );

        // Now sprint toward deer -> deer transitions into Fleeing and increases distance!
        let dist_before = len3_xz(sub3(sim.deer_herd()[0].position, approach_pos));
        for _ in 0..60 {
            sim.step_with_input(DemoInput {
                move_xz: [1.0, 0.0],
                sprint: true,
                ..DemoInput::default()
            });
        }
        let fleeing_deer = sim
            .deer_herd()
            .into_iter()
            .find(|d| d.behavior == DeerBehavior::Fleeing)
            .expect("sprinting within perception radius must cause deer to flee");
        let dist_after = len3_xz(sub3(fleeing_deer.position, sim.player_position().unwrap()));
        assert!(
            dist_after > dist_before || len3_xz(fleeing_deer.velocity) > 5.0,
            "fleeing deer should accelerate away from player"
        );
    }

    #[test]
    fn big_monster_combat_parry_dodge_bow_draw_sheath_and_defeat_loot() {
        let mut sim = HyperDemoWorld::default();
        sim.start_demo(HeroKind::Quinn).unwrap();

        // 1. Explicit weapon draw & sheath transition check.
        assert!(!sim.player_combat().unwrap().is_weapon_drawn());
        sim.set_weapon_drawn(true).unwrap();
        for _ in 0..32 {
            sim.step_tick();
        }
        assert!(sim.player_combat().unwrap().is_weapon_drawn());
        sim.set_weapon_drawn(false).unwrap();
        for _ in 0..32 {
            sim.step_tick();
        }
        assert!(!sim.player_combat().unwrap().is_weapon_drawn());

        // 2. Engage boss with a long-range bow shot from 14 m away and observe Patrol -> Chasing -> Windup -> Charge.
        let boss_pos = sim.boss().unwrap().position;
        sim.set_player_position([boss_pos[0] - 14.0, 0.0, boss_pos[2]])
            .unwrap();
        let bow_ev = sim.player_bow_shot(Some([1.0, 0.0, 0.0])).unwrap();
        assert!(matches!(
            bow_ev,
            DemoEvent::BowShotFired {
                arrows_remaining: 5,
                ..
            }
        ));
        let boss_hp_before_bow = sim.boss().unwrap().health;
        let mut saw_chasing = false;
        let mut saw_windup = false;
        let mut saw_charge = false;
        for _ in 0..70 {
            sim.step_tick();
            match sim.boss().unwrap().state {
                MonsterState::Chasing => saw_chasing = true,
                MonsterState::Windup => saw_windup = true,
                MonsterState::Charge => saw_charge = true,
                _ => {}
            }
        }
        assert!(
            sim.boss().unwrap().health < boss_hp_before_bow,
            "bow arrow projectile must hit and damage boss"
        );
        assert!(
            saw_chasing && saw_windup && saw_charge,
            "boss should transition Chasing -> Windup -> Charge"
        );

        // 3. Test dodge roll i-frames evading a boss windup attack.
        let mut dodged_attack = false;
        for _ in 0..240 {
            let boss = sim.boss().unwrap().clone();
            if boss.state == MonsterState::Chasing || boss.state == MonsterState::Patrol {
                sim.set_player_position([boss.position[0] - 2.5, 0.0, boss.position[2]])
                    .unwrap();
            }
            let trigger_dodge =
                boss.state == MonsterState::Windup && boss.telegraph_ticks_remaining <= 3;
            let events = sim.step_with_input(DemoInput {
                dodge_roll: trigger_dodge,
                move_xz: [0.0, 1.0],
                ..DemoInput::default()
            });
            if events
                .iter()
                .any(|e| matches!(e, DemoEvent::PlayerDodgedAttack { .. }))
            {
                dodged_attack = true;
                break;
            }
        }
        assert!(
            dodged_attack,
            "dodge roll i-frames must evade incoming boss attack"
        );

        // Finish the dodge roll cleanly before setting up the timed parry test.
        while sim.player_combat().unwrap().dodge_ticks_remaining > 0 {
            sim.step_tick();
        }

        // 4. Test timed perfect parry staggering the boss with parry stagger bonus.
        let mut saw_parry = false;
        for _ in 0..360 {
            let boss = sim.boss().unwrap().clone();
            if boss.state == MonsterState::Chasing || boss.state == MonsterState::Patrol {
                sim.set_player_position([boss.position[0] - 2.5, 0.0, boss.position[2]])
                    .unwrap();
            }
            let player_pos = sim.player_position().unwrap();
            let dist = len3_xz(sub3(boss.position, player_pos));
            let hold_guard = boss.state == MonsterState::MeleeSlam
                || (boss.state == MonsterState::Windup
                    && boss.pending_attack == MonsterAttackKind::MeleeSlam
                    && boss.telegraph_ticks_remaining <= 10)
                || (boss.state == MonsterState::Charge && dist <= 4.5);
            let events = sim.step_with_input(DemoInput {
                guard_held: hold_guard,
                ..DemoInput::default()
            });
            if events.iter().any(|e| {
                matches!(
                    e,
                    DemoEvent::PerfectParry { stagger_ticks, .. } if *stagger_ticks >= 120
                )
            }) {
                saw_parry = true;
                break;
            }
        }
        assert!(
            saw_parry,
            "timed guard must trigger PerfectParry with stagger bonus"
        );
        assert_eq!(sim.boss().unwrap().state, MonsterState::Staggered);

        // 4b. Test light 3-hit melee strike combo while boss is staggered.
        let mut light_hits = 0u32;
        for _ in 0..90 {
            let boss_p = sim.boss().unwrap().position;
            sim.set_player_position([boss_p[0] - 2.0, 0.0, boss_p[2]])
                .unwrap();
            let can_swing = sim
                .player_combat()
                .unwrap()
                .melee_state
                .cooldown_remaining_ticks
                == 0
                && sim
                    .player_combat()
                    .unwrap()
                    .melee_state
                    .attack_elapsed_ticks
                    .is_none();
            let evs = sim.step_with_input(DemoInput {
                aim_dir: Some([1.0, 0.0, 0.0]),
                melee_strike: can_swing.then_some(MeleeStrikeKind::Light),
                ..DemoInput::default()
            });
            for ev in evs {
                if matches!(
                    ev,
                    DemoEvent::PlayerMeleeAttack {
                        strike: MeleeStrikeKind::Light,
                        hit_boss: true,
                        ..
                    }
                ) {
                    light_hits += 1;
                }
            }
        }
        assert!(
            light_hits >= 2,
            "light combo strikes should connect on staggered boss"
        );

        // 5. Strike staggered boss until defeated, check Victory + boss trophy/material drop!
        let mut defeated = false;
        for _ in 0..600 {
            if !sim.boss().unwrap().is_alive() {
                defeated = true;
                break;
            }
            let boss_p = sim.boss().unwrap().position;
            sim.set_player_position([boss_p[0] - 2.0, 0.0, boss_p[2]])
                .unwrap();
            let can_swing = sim
                .player_combat()
                .unwrap()
                .melee_state
                .cooldown_remaining_ticks
                == 0
                && sim
                    .player_combat()
                    .unwrap()
                    .melee_state
                    .attack_elapsed_ticks
                    .is_none();
            sim.step_with_input(DemoInput {
                aim_dir: Some([1.0, 0.0, 0.0]),
                melee_strike: can_swing.then_some(MeleeStrikeKind::Heavy),
                ..DemoInput::default()
            });
        }
        assert!(defeated, "boss must transition to Defeated");
        assert_eq!(sim.boss().unwrap().state, MonsterState::Defeated);
        assert_eq!(sim.phase(), DemoPhase::Victory);
        assert!(sim.session().boss_defeated);

        // Collect boss trophy & materials drop into player inventory.
        let boss_p = sim.boss().unwrap().position;
        sim.set_player_position(boss_p).unwrap();
        let collected = sim.collect_nearby_loot();
        assert!(
            !collected.is_empty(),
            "boss defeat must drop collectible loot"
        );
        let ids = sim.ids();
        let inv = sim.player_inventory().unwrap();
        assert_eq!(inv.count(ids.item_boss_trophy), 1);
        assert!(inv.count(ids.item_boss_hide) >= 2);
        assert_eq!(sim.session().quest_stage, DemoQuestStage::Completed);
    }

    #[test]
    fn gathering_and_personal_plus_workbench_crafting_loop() {
        let mut sim = HyperDemoWorld::default();
        sim.start_demo(HeroKind::Manny).unwrap();
        let ids = sim.ids();

        // Gather all 4 resources: Wood, Stone, Herbs, IronOre.
        let spots = sim.gather_spots();
        let wood_spot = spots
            .iter()
            .find(|s| s.kind == GatherResourceKind::Wood)
            .unwrap();
        let stone_spot = spots
            .iter()
            .find(|s| s.kind == GatherResourceKind::Stone)
            .unwrap();
        let herb_spot = spots
            .iter()
            .find(|s| s.kind == GatherResourceKind::Herbs)
            .unwrap();
        let ore_spot = spots
            .iter()
            .find(|s| s.kind == GatherResourceKind::IronOre)
            .unwrap();

        // Gather Wood (4 units across 2 harvests)
        sim.set_player_position(wood_spot.position).unwrap();
        sim.gather_nearest().unwrap();
        sim.gather_nearest().unwrap();
        // Gather Stone (4 units across 2 harvests)
        sim.set_player_position(stone_spot.position).unwrap();
        sim.gather_spot(stone_spot.id).unwrap();
        sim.gather_spot(stone_spot.id).unwrap();
        // Gather Herbs (2 units)
        sim.set_player_position(herb_spot.position).unwrap();
        sim.gather_spot(herb_spot.id).unwrap();
        // Gather Iron Ore (4 units across 2 harvests)
        sim.set_player_position(ore_spot.position).unwrap();
        sim.gather_spot(ore_spot.id).unwrap();
        sim.gather_spot(ore_spot.id).unwrap();

        let inv = sim.player_inventory().unwrap();
        assert_eq!(inv.count(ids.item_wood), 4);
        assert_eq!(inv.count(ids.item_stone), 4);
        assert_eq!(inv.count(ids.item_herbs), 2);
        assert_eq!(inv.count(ids.item_iron_ore), 4);

        // Personal crafting cannot craft Iron Blade without workbench.
        assert!(matches!(
            sim.craft_personal(ids.recipe_iron_blade, 1),
            Err(HyperDemoError::Sim(SimError::StationMismatch { .. }))
        ));

        // Personal crafting succeeds for Healing Tonic (2 herbs -> 1) and Arrows (1 wood + 1 stone -> 6).
        sim.craft_personal(ids.recipe_healing_tonic, 1).unwrap();
        sim.craft_personal(ids.recipe_arrows, 1).unwrap();
        sim.step_n(60);
        assert_eq!(
            sim.player_inventory()
                .unwrap()
                .count(ids.item_healing_tonic),
            1
        );
        assert_eq!(sim.player_inventory().unwrap().count(ids.item_arrows), 12);

        // Also craft Campfire personally (requires 3 wood + 2 stone; we currently have 3 wood + 3 stone).
        sim.craft_personal(ids.recipe_campfire, 1).unwrap();
        sim.step_n(35);
        assert_eq!(sim.player_inventory().unwrap().count(ids.item_campfire), 1);
        let campfire_id = sim.place_campfire().expect("place crafted campfire");
        assert_eq!(sim.crafting_stations().len(), 2);
        assert!(sim.crafting_stations().iter().any(|s| s.id == campfire_id));

        // Gather 2 more wood so we have >= 2 wood + 3 iron_ore for Iron Blade at workbench.
        sim.set_player_position(wood_spot.position).unwrap();
        sim.gather_spot(wood_spot.id).unwrap();
        let bench = sim
            .crafting_stations()
            .into_iter()
            .find(|s| s.kind == CraftingStationKind::Workbench)
            .unwrap();
        sim.set_player_position(bench.position).unwrap();
        sim.craft_at_station(bench.id, ids.recipe_iron_blade, 1)
            .unwrap();
        sim.step_n(65);
        assert_eq!(
            sim.player_inventory().unwrap().count(ids.item_iron_blade),
            1
        );

        // Equip Iron Blade and verify melee damage boost via ECS equipment sync.
        let dmg_before = sim
            .player_combat()
            .unwrap()
            .melee_spec
            .attributes
            .base_damage;
        sim.equip_item(EquipSlot::MainHand, ids.item_iron_blade)
            .unwrap();
        let dmg_after = sim
            .player_combat()
            .unwrap()
            .melee_spec
            .attributes
            .base_damage;
        assert!(
            dmg_after >= dmg_before + 20.0,
            "iron blade must boost melee damage ({dmg_before} -> {dmg_after})"
        );

        // Injure player and drink Healing Tonic to restore HP.
        let player_id = sim.session().player_id.unwrap();
        let mut outcomes = SimEventQueue::new();
        let schema = sim.world().resource::<SurvivalSchema>().clone();
        let pe = sim.player_entity().unwrap();
        sim.world_mut()
            .get_mut::<SurvivalMeters>(pe)
            .unwrap()
            .apply_delta(player_id, ids.meter_health, -50.0, &schema, &mut outcomes)
            .unwrap();
        let hp_injured = sim.player_health();
        sim.use_healing_tonic().expect("drink healing tonic");
        assert!(sim.player_health() >= hp_injured + 40.0);
    }

    #[test]
    fn headless_10000_ticks_determinism_and_throughput_benchmark() {
        fn run_scenario() -> (u64, u64) {
            let mut sim = HyperDemoWorld::default();
            sim.start_demo(HeroKind::Quinn).unwrap();

            // Warmup 200 ticks exercising mixed actions so internal buffers stabilize.
            for t in 0..200_u64 {
                sim.step_input(DemoInput {
                    move_xz: if t % 2 == 0 { [0.5, 0.5] } else { [0.2, 0.8] },
                    sprint: t % 120 < 40,
                    guard_held: t % 90 > 75,
                    dodge_roll: t == 150,
                    melee_strike: (t == 100).then_some(MeleeStrikeKind::Light),
                    gather_nearest: t == 50,
                    collect_loot: t == 60,
                    ..DemoInput::default()
                });
            }

            let ticks = 10_000_u64;
            let start = Instant::now();
            for t in 0..ticks {
                let input = DemoInput {
                    move_xz: [
                        ((t % 360) as f32 * 0.01745).cos(),
                        ((t % 360) as f32 * 0.01745).sin(),
                    ],
                    sprint: t % 240 < 60,
                    guard_held: t % 100 > 82,
                    dodge_roll: t % 300 == 10,
                    melee_strike: (t % 80 == 0).then_some(MeleeStrikeKind::Light),
                    gather_nearest: t % 150 == 0,
                    collect_loot: t % 120 == 0,
                    ..DemoInput::default()
                };
                let _ = sim.step_input(input);
            }
            let elapsed = start.elapsed();
            let secs = elapsed.as_secs_f64().max(1e-9);
            let tps = (ticks as f64) / secs;
            let digest = sim.digest();
            (digest, tps.round() as u64)
        }

        let (digest_a, tps_a) = run_scenario();
        let (digest_b, tps_b) = run_scenario();
        assert_eq!(
            digest_a, digest_b,
            "10,000-tick simulation must be bit-exact deterministic"
        );
        assert_ne!(digest_a, 0);
        println!(
            "hyper_demo 10,000-tick benchmark: run_a={tps_a} ticks/s, run_b={tps_b} ticks/s, digest=0x{digest_a:016x}"
        );
        assert!(
            tps_a >= 10_000 && tps_b >= 10_000,
            "expected >= 10,000 ticks/sec headless throughput, got {tps_a} and {tps_b}"
        );
    }

    #[test]
    fn edge_cases_deer_flee_on_attack_gather_respawn_and_standard_block() {
        let mut sim = HyperDemoWorld::default();
        sim.start_demo(HeroKind::Quinn).unwrap();

        // 1. Attacking (without sprinting) within deer attack scare radius triggers DeerBehavior::Fleeing.
        let target_deer = sim.deer_herd()[1].clone();
        sim.set_player_position([target_deer.position[0] - 12.0, 0.0, target_deer.position[2]])
            .unwrap();
        sim.step_with_input(DemoInput {
            melee_strike: Some(MeleeStrikeKind::Light),
            ..DemoInput::default()
        });
        let updated = sim
            .deer_herd()
            .into_iter()
            .find(|d| d.id == target_deer.id)
            .unwrap();
        assert_eq!(
            updated.behavior,
            DeerBehavior::Fleeing,
            "player attack within scare radius must trigger Fleeing"
        );

        // 2. GatherSpot depletion -> SpotDepleted error -> 600-tick respawn.
        let herb_spot = sim
            .gather_spots()
            .into_iter()
            .find(|s| s.kind == GatherResourceKind::Herbs)
            .unwrap();
        sim.set_player_position(herb_spot.position).unwrap();
        for _ in 0..herb_spot.max_charges {
            sim.gather_spot(herb_spot.id).unwrap();
        }
        assert!(matches!(
            sim.gather_spot(herb_spot.id),
            Err(HyperDemoError::SpotDepleted(_, _))
        ));
        let mut respawned = false;
        for _ in 0..605 {
            let evs = sim.step_tick();
            if evs.iter().any(|e| {
                matches!(
                    e,
                    DemoEvent::ResourceRespawned { spot_id, .. } if *spot_id == herb_spot.id
                )
            }) {
                respawned = true;
                break;
            }
        }
        assert!(
            respawned,
            "depleted gather spot must respawn after cooldown"
        );
        let after_respawn = sim
            .gather_spots()
            .into_iter()
            .find(|s| s.id == herb_spot.id)
            .unwrap();
        assert_eq!(after_respawn.charges, after_respawn.max_charges);

        // 3. Standard block (> 18 ticks before boss impact) mitigates damage via DefenseOutcome::Blocked.
        let boss_p = sim.boss().unwrap().position;
        sim.set_player_position([boss_p[0] - 2.5, 0.0, boss_p[2]])
            .unwrap();
        let mut saw_blocked = false;
        for _ in 0..240 {
            let boss = sim.boss().unwrap().clone();
            if boss.state == MonsterState::Chasing {
                sim.set_player_position([boss.position[0] - 2.5, 0.0, boss.position[2]])
                    .unwrap();
            }
            // Hold guard for the entire Windup + active swing (> 18 ticks) to trigger standard Blocked!
            let evs = sim.step_with_input(DemoInput {
                guard_held: true,
                ..DemoInput::default()
            });
            if evs.iter().any(|e| {
                matches!(
                    e,
                    DemoEvent::BossAttackResolved {
                        defense_outcome: DefenseOutcome::Blocked { .. },
                        ..
                    }
                )
            }) {
                saw_blocked = true;
                break;
            }
        }
        assert!(
            saw_blocked,
            "holding guard > parry window must produce DefenseOutcome::Blocked"
        );

        // 4. Exhaust arrows and confirm OutOfArrows error.
        for _ in 0..6 {
            sim.player_bow_shot(Some([1.0, 0.0, 0.0])).unwrap();
            sim.step_n(40);
        }
        assert!(matches!(
            sim.player_bow_shot(Some([1.0, 0.0, 0.0])),
            Err(HyperDemoError::OutOfArrows)
        ));
    }

    #[test]
    fn hyper_demo_paths_skip_dirty_reinsert_and_preserve_digest() {
        use bevy_ecs::prelude::Changed;

        fn run_scenario(pre_dirty: bool) -> (u64, u32, usize) {
            let mut sim = HyperDemoWorld::default();
            sim.start_demo(HeroKind::Manny).unwrap();
            let ids = sim.ids();
            let player_ent = sim.player_entity().unwrap();
            let herb_spot = sim
                .gather_spots()
                .into_iter()
                .find(|s| s.kind == GatherResourceKind::Herbs)
                .unwrap();
            sim.set_player_position(herb_spot.position).unwrap();

            if pre_dirty {
                sim.world_mut()
                    .entity_mut(player_ent)
                    .insert(DirtyInventory);
            } else {
                sim.world_mut()
                    .entity_mut(player_ent)
                    .remove::<DirtyInventory>();
            }
            sim.world_mut().clear_trackers();

            // 1. Gather spot (L3986 path)
            sim.gather_spot(herb_spot.id).unwrap();
            // 2. Personal craft enqueue (L4029 path) + completion
            sim.craft_personal(ids.recipe_healing_tonic, 1).unwrap();
            sim.step_n(60);
            // 3. Consume crafted healing tonic (L4118 path)
            sim.use_healing_tonic().unwrap();
            // 4. Collect nearby loot drop (L4231 path)
            let drop_sim_id = sim.world_mut().resource_mut::<StableIdAllocator>().alloc();
            sim.world_mut().spawn(BossLootDrop {
                id: drop_sim_id,
                drop_id: 999,
                position: herb_spot.position,
                items: vec![SimItemStack::new(ids.item_wood, 2)],
                collected: false,
            });
            let collected = sim.collect_nearby_loot();
            assert_eq!(collected.len(), 1);
            assert!(sim.world().entity(player_ent).contains::<DirtyInventory>());

            let mut changed_q = sim
                .world_mut()
                .query_filtered::<Entity, Changed<DirtyInventory>>();
            let changed_count = changed_q.iter(sim.world()).count();
            let wood_count = sim
                .world()
                .get::<SimInventory>(player_ent)
                .unwrap()
                .count(ids.item_wood);
            (sim.digest(), wood_count, changed_count)
        }

        let (digest_clean, wood_clean, changed_clean) = run_scenario(false);
        let (digest_dirty, wood_dirty, changed_dirty) = run_scenario(true);

        assert_eq!(digest_clean, digest_dirty);
        assert_eq!(wood_clean, 2);
        assert_eq!(wood_dirty, 2);
        assert_eq!(changed_clean, 1);
        assert_eq!(changed_dirty, 0);
    }

    #[test]
    fn dirty_inventory_marks_campfire_equip_bow_and_flushes() {
        let mut sim = HyperDemoWorld::default();
        sim.start_demo(HeroKind::Manny).unwrap();
        let ids = sim.ids();
        let player_id = sim.world().resource::<DemoSession>().player_id.unwrap();
        let player_ent = sim.player_entity().unwrap();
        let catalog = sim.world().resource::<SimItemCatalog>().clone();
        {
            let mut inv = sim.world_mut().get_mut::<SimInventory>(player_ent).unwrap();
            inv.add(ids.item_campfire, 1, &catalog).unwrap();
            inv.add(ids.item_iron_blade, 1, &catalog).unwrap();
        }
        let _ = sim.flush_dirty_inventories();
        assert!(!sim.world().entity(player_ent).contains::<DirtyInventory>());

        sim.place_campfire().unwrap();
        assert!(sim.world().entity(player_ent).contains::<DirtyInventory>());
        assert_eq!(sim.flush_dirty_inventories(), vec![player_id]);
        assert!(!sim.world().entity(player_ent).contains::<DirtyInventory>());
        assert!(sim.flush_dirty_inventories().is_empty());

        sim.equip_item(EquipSlot::MainHand, ids.item_iron_blade)
            .unwrap();
        assert!(sim.world().entity(player_ent).contains::<DirtyInventory>());
        assert_eq!(sim.flush_dirty_inventories(), vec![player_id]);
        assert!(!sim.world().entity(player_ent).contains::<DirtyInventory>());

        sim.player_bow_shot(Some([1.0, 0.0, 0.0])).unwrap();
        assert!(sim.world().entity(player_ent).contains::<DirtyInventory>());
        assert_eq!(sim.flush_dirty_inventories(), vec![player_id]);
        assert!(!sim.world().entity(player_ent).contains::<DirtyInventory>());
    }
}
