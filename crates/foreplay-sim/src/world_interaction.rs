// SPDX-License-Identifier: MPL-2.0
//! Lootable corpses, choppable trees, mounts & vehicle seats, surface movers, and waypoint routes (`foreplay-sim`).
//!
//! Clean-room, deterministic 120 Hz Bevy `0.20` ECS systems (`MPL-2.0`, zero `unsafe`):
//! 1. **Lootable Corpse** (`CorpseState`, `spawn_lootable_corpse`, `loot_from_corpse`, `step_corpses_system`)
//! 2. **Choppable Trees** (`TreeLifecycle`, `HarvestableTree`, `ChopAttempt`, `TreeEvent`, `chop_tree`, `step_choppable_trees_system`)
//! 3. **Mount System & Vehicle Seats** (`MountKind`, `SeatRole`, `SeatDef`, `MountSeats`, `RiderState`, `mount_entity`, `switch_seat`, `dismount_entity`)
//! 4. **Surface Mover** (`SurfaceMoverMode`, `KinematicSurfaceMover`, `SurfaceRider`, `step_surface_movers_system`)
//! 5. **Waypoint Routes** (`RouteLoopMode`, `WaypointNode`, `RouteId`, `WaypointRoute`, `WaypointRouteCatalog`, `RouteFollower`, `step_waypoint_routes_system`)

use std::f32::consts::FRAC_PI_2;

use bevy_ecs::prelude::{Commands, Component, Entity, Local, Query, Res, ResMut, Resource, World};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::finite_math::{
    clamp_finite_f64, finite_nonneg_f32, is_finite_vec3_f32, normalize3_safe, sanitize_vec3_f32,
    wrap_angle_rad_o1,
};
use crate::ids::{ItemId, StableEntityIndex, StableIdAllocator, StableSimId, TagId};
use crate::inventory::{DirtyInventory, SimInventory, SimItemCatalog};

/// Default fixed simulation tick rate for world interaction systems (120 Hz).
pub const WORLD_INTERACTION_HZ: u32 = 120;

/// Fixed delta time per tick at 120 Hz in seconds (`f32`).
pub const WORLD_INTERACTION_DT_F32: f32 = 1.0 / 120.0;

/// Fixed delta time per tick at 120 Hz in seconds (`f64`).
pub const WORLD_INTERACTION_DT_F64: f64 = 1.0 / 120.0;

/// Finite inventory weight limit assigned to lootable corpse containers (JSON-safe).
const CORPSE_MAX_WEIGHT: f64 = 1_000_000_000.0;

/// Deterministic error type for world interaction operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Error)]
pub enum WorldInteractionError {
    #[error("unknown entity {0:?}")]
    UnknownEntity(StableSimId),
    #[error(
        "corpse {corpse:?} loot is locked for {looter:?} until tick {unlocks_at_tick} (current tick {current_tick})"
    )]
    LootLocked {
        corpse: StableSimId,
        looter: StableSimId,
        unlocks_at_tick: u64,
        current_tick: u64,
    },
    #[error("corpse {0:?} has already been looted empty")]
    CorpseAlreadyEmpty(StableSimId),
    #[error("tool tier {actual} is below required tier {required}")]
    InsufficientToolTier { required: u8, actual: u8 },
    #[error("tree {tree_id} is not standing (current state: {state:?})")]
    TreeNotStanding { tree_id: u64, state: TreeLifecycle },
    #[error("mount {0:?} is locked")]
    MountLocked(StableSimId),
    #[error("seat index {seat_index} out of bounds for mount {mount:?} (seats: {seat_count})")]
    SeatOutOfBounds {
        mount: StableSimId,
        seat_index: usize,
        seat_count: usize,
    },
    #[error("seat {seat_index} on mount {mount:?} is already occupied by {occupant:?}")]
    SeatOccupied {
        mount: StableSimId,
        seat_index: usize,
        occupant: StableSimId,
    },
    #[error("mount {0:?} has no free seats")]
    NoFreeSeats(StableSimId),
    #[error("entity {entity:?} is already mounted on {mount:?} seat {seat_index}")]
    EntityAlreadyMounted {
        entity: StableSimId,
        mount: StableSimId,
        seat_index: usize,
    },
    #[error("entity {0:?} is not currently mounted")]
    EntityNotMounted(StableSimId),
    #[error("no unobstructed dismount position found around mount {0:?}")]
    NoSafeDismountPoint(StableSimId),
    #[error("unknown waypoint route {0:?}")]
    UnknownRoute(RouteId),
    #[error("waypoint route {0:?} contains no nodes")]
    EmptyRoute(RouteId),
    #[error(transparent)]
    Inventory(#[from] SimError),
}

// ============================================================================
// Internal Vector & Math Helpers (Zero-Unsafe, Deterministic)
// ============================================================================

#[inline]
fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn vec3_dist_f64(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = f64::from(b[0]) - f64::from(a[0]);
    let dy = f64::from(b[1]) - f64::from(a[1]);
    let dz = f64::from(b[2]) - f64::from(a[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn vec3_lerp_f64(a: [f32; 3], b: [f32; 3], t: f64) -> [f32; 3] {
    [
        (f64::from(a[0]) + (f64::from(b[0]) - f64::from(a[0])) * t) as f32,
        (f64::from(a[1]) + (f64::from(b[1]) - f64::from(a[1])) * t) as f32,
        (f64::from(a[2]) + (f64::from(b[2]) - f64::from(a[2])) * t) as f32,
    ]
}

#[inline]
fn normalize_dir_or_default(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    normalize3_safe(v, fallback)
}

#[inline]
fn rotate_y(v: [f32; 3], yaw_rad: f32) -> [f32; 3] {
    let yaw = wrap_angle_rad(yaw_rad);
    if yaw == 0.0 {
        return v;
    }
    let (s, c) = yaw.sin_cos();
    [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c]
}

#[inline]
fn wrap_angle_rad(angle: f32) -> f32 {
    wrap_angle_rad_o1(angle)
}

#[inline]
fn resolve_tick_dt_f64(clock: Option<&SimClock>) -> f64 {
    match clock {
        Some(c) => 1.0 / f64::from(c.hz.max(1)),
        None => WORLD_INTERACTION_DT_F64,
    }
}

fn resolve_stable_entity(
    world: &mut World,
    stable_id: StableSimId,
) -> Result<Entity, WorldInteractionError> {
    if let Some(index) = world.get_resource::<StableEntityIndex>()
        && let Some(entity) = index.get(stable_id)
        && world.get_entity(entity).is_ok()
    {
        return Ok(entity);
    }
    let mut query = world.query::<(Entity, &StableSimId)>();
    query
        .iter(world)
        .find(|(_, id)| **id == stable_id)
        .map(|(e, _)| e)
        .ok_or(WorldInteractionError::UnknownEntity(stable_id))
}

// ============================================================================
// 1. Lootable Corpse
// ============================================================================

/// Authoritative ECS state for a lootable corpse spawned upon actor death.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpseState {
    pub victim_id: StableSimId,
    pub killer_id: Option<StableSimId>,
    pub owner_faction: Option<TagId>,
    pub created_tick: u64,
    pub despawn_at_tick: u64,
    pub ragdoll_settled: bool,
    pub looted_empty: bool,
    /// Duration in 120 Hz ticks during which only `killer_id` may loot this corpse.
    pub loot_lock_ticks: u32,
}

impl CorpseState {
    /// Tick at which killer-priority loot lock expires.
    #[must_use]
    pub const fn loot_unlock_tick(&self) -> u64 {
        self.created_tick
            .saturating_add(self.loot_lock_ticks as u64)
    }

    /// Returns `true` if `looter_id` is currently blocked by killer priority.
    #[must_use]
    pub fn is_loot_locked_for(&self, looter_id: StableSimId, current_tick: u64) -> bool {
        if self.loot_lock_ticks == 0 || current_tick >= self.loot_unlock_tick() {
            return false;
        }
        match self.killer_id {
            Some(killer) => killer != looter_id,
            None => false,
        }
    }

    /// Returns `true` when the corpse despawn deadline has been reached.
    #[must_use]
    pub const fn is_expired(&self, current_tick: u64) -> bool {
        current_tick >= self.despawn_at_tick
    }
}

/// Structured event emitted by the lootable corpse system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CorpseEvent {
    CorpseSpawned {
        corpse_id: StableSimId,
        victim_id: StableSimId,
        killer_id: Option<StableSimId>,
    },
    ItemLooted {
        corpse_id: StableSimId,
        looter_id: StableSimId,
        item: ItemId,
        quantity: u32,
    },
    CorpseEmptied {
        corpse_id: StableSimId,
    },
    CorpseDespawned {
        corpse_id: StableSimId,
        was_empty: bool,
    },
}

/// Counts how many copies of `item` exist in `inv` across both `slots` and `equipped`.
#[must_use]
pub fn inventory_total_item_count(inv: &SimInventory, item: ItemId) -> u32 {
    let in_slots = inv.count(item);
    let in_equipped = inv
        .equipped
        .iter()
        .filter(|(_, eq_item)| *eq_item == item)
        .count() as u32;
    in_slots.saturating_add(in_equipped)
}

/// Returns `true` when an inventory holds zero stacks and zero equipped items.
#[must_use]
pub fn inventory_is_empty(inv: &SimInventory) -> bool {
    inv.slots.is_empty() && inv.equipped.is_empty()
}

/// Moves all item stacks and equipped gear from `victim_inv` into a new corpse inventory
/// without duplication.
#[must_use]
pub fn transfer_inventory_to_corpse(victim_inv: &mut SimInventory) -> SimInventory {
    let slots = std::mem::take(&mut victim_inv.slots);
    let equipped = std::mem::take(&mut victim_inv.equipped);
    let max_slots = slots.len().saturating_add(equipped.len()).max(1);
    SimInventory {
        max_slots,
        max_weight: CORPSE_MAX_WEIGHT,
        slots,
        equipped,
        preserving: false,
        dynamic_sizing: false,
        is_vendor: false,
    }
}

/// Spawns a lootable corpse entity in `world`, transferring all items and equipped gear
/// from `victim_id`'s [`SimInventory`] cleanly without duplication.
pub fn spawn_lootable_corpse(
    world: &mut World,
    victim_id: StableSimId,
    killer_id: Option<StableSimId>,
    owner_faction: Option<TagId>,
    despawn_after_ticks: u64,
    loot_lock_ticks: u32,
) -> Result<StableSimId, WorldInteractionError> {
    let victim_entity = resolve_stable_entity(world, victim_id)?;
    let current_tick = world.get_resource::<SimClock>().map_or(0, |c| c.tick);

    let corpse_inv = if let Some(mut victim_inv) = world.get_mut::<SimInventory>(victim_entity) {
        let transferred = transfer_inventory_to_corpse(&mut victim_inv);
        if !world.entity(victim_entity).contains::<DirtyInventory>() {
            world.entity_mut(victim_entity).insert(DirtyInventory);
        }
        transferred
    } else {
        SimInventory::new(1, CORPSE_MAX_WEIGHT)
    };

    let looted_empty = inventory_is_empty(&corpse_inv);
    let corpse_id = if let Some(mut alloc) = world.get_resource_mut::<StableIdAllocator>() {
        alloc.alloc()
    } else {
        let mut alloc = StableIdAllocator::default();
        let id = alloc.alloc();
        world.insert_resource(alloc);
        id
    };

    let corpse_state = CorpseState {
        victim_id,
        killer_id,
        owner_faction,
        created_tick: current_tick,
        despawn_at_tick: current_tick.saturating_add(despawn_after_ticks),
        ragdoll_settled: false,
        looted_empty,
        loot_lock_ticks,
    };

    let corpse_entity = world.spawn((corpse_id, corpse_state, corpse_inv)).id();
    if let Some(mut index) = world.get_resource_mut::<StableEntityIndex>() {
        index.register(corpse_id, corpse_entity);
    } else {
        let mut index = StableEntityIndex::default();
        index.register(corpse_id, corpse_entity);
        world.insert_resource(index);
    }

    if let Some(mut events) = world.get_resource_mut::<SimEventQueue<CorpseEvent>>() {
        events.push(CorpseEvent::CorpseSpawned {
            corpse_id,
            victim_id,
            killer_id,
        });
    }

    Ok(corpse_id)
}

/// Atomically transfers `quantity` of `item` from a corpse into `looter_inv`, enforcing
/// killer loot-lock priority and looter slot/weight bounds before mutating the corpse.
#[allow(clippy::too_many_arguments)]
pub fn loot_from_corpse(
    corpse_id: StableSimId,
    corpse_state: &mut CorpseState,
    corpse_inv: &mut SimInventory,
    looter_id: StableSimId,
    looter_inv: &mut SimInventory,
    item: ItemId,
    quantity: u32,
    current_tick: u64,
    catalog: &SimItemCatalog,
) -> Result<u32, WorldInteractionError> {
    if corpse_state.is_loot_locked_for(looter_id, current_tick) {
        return Err(WorldInteractionError::LootLocked {
            corpse: corpse_id,
            looter: looter_id,
            unlocks_at_tick: corpse_state.loot_unlock_tick(),
            current_tick,
        });
    }
    if corpse_state.looted_empty {
        return Err(WorldInteractionError::CorpseAlreadyEmpty(corpse_id));
    }
    if quantity == 0 {
        return Ok(0);
    }

    let in_slots = corpse_inv.count(item);
    let total_available = inventory_total_item_count(corpse_inv, item);
    if total_available < quantity {
        return Err(WorldInteractionError::Inventory(
            SimError::InsufficientItems {
                item,
                needed: quantity,
                available: total_available,
            },
        ));
    }

    // Atomic check + commit into looter first; fails cleanly before mutating corpse_inv.
    looter_inv.add(item, quantity, catalog)?;

    let from_slots = quantity.min(in_slots);
    if from_slots > 0 {
        corpse_inv.remove(item, from_slots)?;
    }

    let mut from_equipped = quantity - from_slots;
    while from_equipped > 0 {
        if let Some(pos) = corpse_inv
            .equipped
            .iter()
            .position(|(_, eq_item)| *eq_item == item)
        {
            corpse_inv.equipped.remove(pos);
        }
        from_equipped -= 1;
    }

    corpse_state.looted_empty = inventory_is_empty(corpse_inv);
    Ok(quantity)
}

/// Convenience `World` wrapper for [`loot_from_corpse`], updating `DirtyInventory` and
/// emitting [`CorpseEvent`] notifications.
pub fn loot_from_corpse_in_world(
    world: &mut World,
    corpse_id: StableSimId,
    looter_id: StableSimId,
    item: ItemId,
    quantity: u32,
) -> Result<u32, WorldInteractionError> {
    if corpse_id == looter_id {
        return Ok(0);
    }
    let corpse_entity = resolve_stable_entity(world, corpse_id)?;
    let looter_entity = resolve_stable_entity(world, looter_id)?;
    let current_tick = world.get_resource::<SimClock>().map_or(0, |c| c.tick);
    let catalog = world
        .get_resource::<SimItemCatalog>()
        .cloned()
        .unwrap_or_default();

    let mut corpse_state = world
        .get::<CorpseState>(corpse_entity)
        .copied()
        .ok_or(WorldInteractionError::UnknownEntity(corpse_id))?;
    let mut corpse_inv = world
        .get::<SimInventory>(corpse_entity)
        .cloned()
        .ok_or(WorldInteractionError::UnknownEntity(corpse_id))?;
    let mut looter_inv = world
        .get::<SimInventory>(looter_entity)
        .cloned()
        .ok_or(WorldInteractionError::UnknownEntity(looter_id))?;

    let transferred = loot_from_corpse(
        corpse_id,
        &mut corpse_state,
        &mut corpse_inv,
        looter_id,
        &mut looter_inv,
        item,
        quantity,
        current_tick,
        &catalog,
    )?;

    if let Some(mut state) = world.get_mut::<CorpseState>(corpse_entity) {
        *state = corpse_state;
    }
    if let Some(mut inv) = world.get_mut::<SimInventory>(corpse_entity) {
        *inv = corpse_inv;
    }
    if let Some(mut inv) = world.get_mut::<SimInventory>(looter_entity) {
        *inv = looter_inv;
    }
    if !world.entity(corpse_entity).contains::<DirtyInventory>() {
        world.entity_mut(corpse_entity).insert(DirtyInventory);
    }
    if !world.entity(looter_entity).contains::<DirtyInventory>() {
        world.entity_mut(looter_entity).insert(DirtyInventory);
    }

    if let Some(mut events) = world.get_resource_mut::<SimEventQueue<CorpseEvent>>() {
        if transferred > 0 {
            events.push(CorpseEvent::ItemLooted {
                corpse_id,
                looter_id,
                item,
                quantity: transferred,
            });
        }
        if corpse_state.looted_empty {
            events.push(CorpseEvent::CorpseEmptied { corpse_id });
        }
    }

    Ok(transferred)
}

/// ECS system stepping corpse despawn timers and cleaning up corpses looted empty.
pub fn step_corpses_system(
    mut commands: Commands,
    clock: Option<Res<SimClock>>,
    mut index: Option<ResMut<StableEntityIndex>>,
    mut events: Option<ResMut<SimEventQueue<CorpseEvent>>>,
    query: Query<(Entity, &StableSimId, &CorpseState)>,
    mut fallback_tick: Local<u64>,
) {
    let current_tick = match clock.as_deref() {
        Some(c) => c.tick,
        None => {
            *fallback_tick = fallback_tick.saturating_add(1);
            *fallback_tick
        }
    };

    let mut expired_or_empty: Vec<(Entity, StableSimId, bool)> = Vec::new();
    for (entity, &corpse_id, state) in &query {
        if state.looted_empty || state.is_expired(current_tick) {
            expired_or_empty.push((entity, corpse_id, state.looted_empty));
        }
    }

    expired_or_empty.sort_by_key(|(_, id, _)| *id);
    for (entity, corpse_id, was_empty) in expired_or_empty {
        commands.entity(entity).despawn();
        if let Some(idx) = index.as_deref_mut() {
            idx.unregister(corpse_id);
        }
        if let Some(ev) = events.as_deref_mut() {
            ev.push(CorpseEvent::CorpseDespawned {
                corpse_id,
                was_empty,
            });
        }
    }
}

// ============================================================================
// 2. Choppable Trees
// ============================================================================

/// Lifecycle phase of a [`HarvestableTree`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum TreeLifecycle {
    #[default]
    Standing,
    Falling {
        progress_ticks: u32,
        duration_ticks: u32,
        fall_dir: [f32; 3],
    },
    Stump {
        regrow_at_tick: u64,
    },
}

impl TreeLifecycle {
    /// Deterministic fall tilt angle in radians `[0, PI / 2]` following an ease-in gravity curve.
    #[must_use]
    pub fn fall_angle_rad(&self) -> f32 {
        match *self {
            Self::Standing => 0.0,
            Self::Falling {
                progress_ticks,
                duration_ticks,
                ..
            } => {
                let denom = duration_ticks.max(1) as f32;
                let t = (progress_ticks as f32 / denom).clamp(0.0, 1.0);
                (t * t) * FRAC_PI_2
            }
            Self::Stump { .. } => FRAC_PI_2,
        }
    }
}

/// Harvestable tree ECS component supporting instanced-to-dynamic swap, felling, logs, and regrowth.
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HarvestableTree {
    pub tree_id: u64,
    pub hp: f32,
    pub max_hp: f32,
    pub required_tool_tier: u8,
    pub log_item: ItemId,
    pub log_yield: u32,
    pub stump_regrow_ticks: u64,
    pub fall_duration_ticks: u32,
    pub swapped_from_instanced: bool,
    pub lifecycle: TreeLifecycle,
}

impl HarvestableTree {
    /// Creates a standing harvestable tree with deterministic default fall duration (`180` ticks = 1.5 s at 120 Hz).
    #[must_use]
    pub const fn new(
        tree_id: u64,
        max_hp: f32,
        required_tool_tier: u8,
        log_item: ItemId,
        log_yield: u32,
        stump_regrow_ticks: u64,
    ) -> Self {
        Self {
            tree_id,
            hp: max_hp,
            max_hp,
            required_tool_tier,
            log_item,
            log_yield,
            stump_regrow_ticks,
            fall_duration_ticks: 180,
            swapped_from_instanced: false,
            lifecycle: TreeLifecycle::Standing,
        }
    }
}

/// Input chop command/request against a [`HarvestableTree`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChopAttempt {
    pub actor_id: StableSimId,
    pub tree_entity: StableSimId,
    pub tool_tier: u8,
    pub damage: f32,
    pub hit_dir: [f32; 3],
}

/// Events emitted by choppable tree transitions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TreeEvent {
    TreeDamaged {
        tree_id: u64,
        actor_id: StableSimId,
        damage: f32,
        remaining_hp: f32,
    },
    TreeFelled {
        tree_id: u64,
        actor_id: StableSimId,
        fall_dir: [f32; 3],
        swapped_from_instanced: bool,
    },
    LogsSpawned {
        tree_id: u64,
        log_item: ItemId,
        quantity: u32,
    },
    TreeRegrown {
        tree_id: u64,
    },
}

/// Applies a deterministic chop hit to `tree`, enforcing `required_tool_tier` and
/// transitioning `Standing -> Falling` when `hp` reaches `0`.
pub fn chop_tree(
    tree: &mut HarvestableTree,
    actor_id: StableSimId,
    tool_tier: u8,
    damage: f32,
    hit_dir: [f32; 3],
) -> Result<Vec<TreeEvent>, WorldInteractionError> {
    if tree.lifecycle != TreeLifecycle::Standing {
        return Err(WorldInteractionError::TreeNotStanding {
            tree_id: tree.tree_id,
            state: tree.lifecycle,
        });
    }
    if tool_tier < tree.required_tool_tier {
        return Err(WorldInteractionError::InsufficientToolTier {
            required: tree.required_tool_tier,
            actual: tool_tier,
        });
    }

    let applied = finite_nonneg_f32(damage);
    let base_hp = finite_nonneg_f32(tree.hp);
    tree.hp = finite_nonneg_f32(base_hp - applied);

    let mut events = vec![TreeEvent::TreeDamaged {
        tree_id: tree.tree_id,
        actor_id,
        damage: applied,
        remaining_hp: tree.hp,
    }];

    if tree.hp <= 0.0 {
        let fall_dir = normalize_dir_or_default(hit_dir, [1.0, 0.0, 0.0]);
        tree.swapped_from_instanced = true;
        tree.lifecycle = TreeLifecycle::Falling {
            progress_ticks: 0,
            duration_ticks: tree.fall_duration_ticks.max(1),
            fall_dir,
        };
        events.push(TreeEvent::TreeFelled {
            tree_id: tree.tree_id,
            actor_id,
            fall_dir,
            swapped_from_instanced: tree.swapped_from_instanced,
        });
    }

    Ok(events)
}

/// ECS system stepping all falling trees and regrowing stumps at 120 Hz.
pub fn step_choppable_trees_system(
    clock: Option<Res<SimClock>>,
    mut chop_queue: Option<ResMut<SimEventQueue<ChopAttempt>>>,
    mut events: Option<ResMut<SimEventQueue<TreeEvent>>>,
    mut trees: Query<(&StableSimId, &mut HarvestableTree)>,
    mut fallback_tick: Local<u64>,
) {
    let current_tick = match clock.as_deref() {
        Some(c) => c.tick,
        None => {
            *fallback_tick = fallback_tick.saturating_add(1);
            *fallback_tick
        }
    };

    if let Some(queue) = chop_queue.as_deref_mut() {
        for attempt in queue.drain() {
            if let Some((_, mut tree)) =
                trees.iter_mut().find(|(id, _)| **id == attempt.tree_entity)
                && let Ok(emitted) = chop_tree(
                    &mut tree,
                    attempt.actor_id,
                    attempt.tool_tier,
                    attempt.damage,
                    attempt.hit_dir,
                )
                && let Some(ev) = events.as_deref_mut()
            {
                ev.extend(emitted);
            }
        }
    }

    // Collect and sort by StableSimId so event emission order is invariant to entity slot layout.
    let mut ordered: Vec<(StableSimId, TreeLifecycle)> = Vec::new();
    for (&stable_id, mut tree) in &mut trees {
        match tree.lifecycle {
            TreeLifecycle::Standing => {}
            TreeLifecycle::Falling {
                progress_ticks,
                duration_ticks,
                fall_dir,
            } => {
                let next_progress = progress_ticks.saturating_add(1);
                if next_progress >= duration_ticks.max(1) {
                    tree.lifecycle = TreeLifecycle::Stump {
                        regrow_at_tick: current_tick.saturating_add(tree.stump_regrow_ticks),
                    };
                    ordered.push((stable_id, tree.lifecycle));
                } else {
                    tree.lifecycle = TreeLifecycle::Falling {
                        progress_ticks: next_progress,
                        duration_ticks,
                        fall_dir,
                    };
                }
            }
            TreeLifecycle::Stump { regrow_at_tick } => {
                if current_tick >= regrow_at_tick {
                    tree.lifecycle = TreeLifecycle::Standing;
                    tree.hp = tree.max_hp;
                    tree.swapped_from_instanced = false;
                    ordered.push((stable_id, tree.lifecycle));
                }
            }
        }
    }

    if let Some(ev) = events.as_deref_mut() {
        ordered.sort_by_key(|(id, _)| *id);
        for (stable_id, new_lifecycle) in ordered {
            if let Some((_, tree)) = trees.iter().find(|(id, _)| **id == stable_id) {
                match new_lifecycle {
                    TreeLifecycle::Stump { .. } => {
                        ev.push(TreeEvent::LogsSpawned {
                            tree_id: tree.tree_id,
                            log_item: tree.log_item,
                            quantity: tree.log_yield,
                        });
                    }
                    TreeLifecycle::Standing => {
                        ev.push(TreeEvent::TreeRegrown {
                            tree_id: tree.tree_id,
                        });
                    }
                    TreeLifecycle::Falling { .. } => {}
                }
            }
        }
    }
}

// ============================================================================
// 3. Mount System & Vehicle Seats
// ============================================================================

/// Classification of a mountable entity or vehicle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MountKind {
    Creature,
    #[default]
    GroundVehicle,
    Watercraft,
    Aircraft,
    Turret,
}

/// Functional seat role within a [`MountSeats`] component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SeatRole {
    #[default]
    Driver,
    Gunner,
    Passenger,
}

/// Static seat layout definition relative to the mount's local origin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SeatDef {
    pub local_offset: [f32; 3],
    pub role: SeatRole,
    pub exit_offset: [f32; 3],
}

/// Component tracking seat definitions, occupancy, capacity, and lock status on a mount/vehicle.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MountSeats {
    pub kind: MountKind,
    pub seats: Vec<SeatDef>,
    pub occupants: Vec<Option<StableSimId>>,
    pub max_seats: usize,
    pub locked: bool,
}

impl MountSeats {
    /// Creates a [`MountSeats`] component initialized with empty occupancy for `seats`.
    #[must_use]
    pub fn new(kind: MountKind, seats: Vec<SeatDef>) -> Self {
        let len = seats.len();
        Self {
            kind,
            seats,
            occupants: vec![None; len],
            max_seats: len,
            locked: false,
        }
    }

    /// Active seat capacity (`min(seats.len(), max_seats)`).
    #[must_use]
    pub fn seat_count(&self) -> usize {
        self.seats.len().min(self.max_seats)
    }

    fn ensure_occupants_len(&mut self) {
        let cap = self.seat_count();
        if self.occupants.len() < cap {
            self.occupants.resize(cap, None);
        }
    }

    /// Returns the occupant of `seat_index`, if any.
    #[must_use]
    pub fn occupant_at(&self, seat_index: usize) -> Option<StableSimId> {
        self.occupants.get(seat_index).copied().flatten()
    }
}

/// Component attached to a mounted rider referencing its mount and current seat index.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiderState {
    pub mount: StableSimId,
    pub seat_index: usize,
}

/// Events emitted by mount, seat-switch, and dismount transitions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MountEvent {
    Mounted {
        rider_id: StableSimId,
        mount_id: StableSimId,
        seat_index: usize,
    },
    SeatSwitched {
        rider_id: StableSimId,
        mount_id: StableSimId,
        from_seat: usize,
        to_seat: usize,
    },
    Dismounted {
        rider_id: StableSimId,
        mount_id: StableSimId,
        seat_index: usize,
        exit_pos: [f32; 3],
    },
}

/// Pure component-level mount assignment helper.
pub fn mount_entity_on(
    rider_id: StableSimId,
    rider_state: &mut Option<RiderState>,
    mount_id: StableSimId,
    mount_seats: &mut MountSeats,
    preferred_seat: Option<usize>,
) -> Result<usize, WorldInteractionError> {
    if let Some(existing) = *rider_state {
        return Err(WorldInteractionError::EntityAlreadyMounted {
            entity: rider_id,
            mount: existing.mount,
            seat_index: existing.seat_index,
        });
    }
    if mount_seats.locked {
        return Err(WorldInteractionError::MountLocked(mount_id));
    }
    mount_seats.ensure_occupants_len();
    let cap = mount_seats.seat_count();

    let seat_index = match preferred_seat {
        Some(idx) => {
            if idx >= cap {
                return Err(WorldInteractionError::SeatOutOfBounds {
                    mount: mount_id,
                    seat_index: idx,
                    seat_count: cap,
                });
            }
            if let Some(occupant) = mount_seats.occupants[idx] {
                return Err(WorldInteractionError::SeatOccupied {
                    mount: mount_id,
                    seat_index: idx,
                    occupant,
                });
            }
            idx
        }
        None => (0..cap)
            .find(|&idx| mount_seats.occupants[idx].is_none())
            .ok_or(WorldInteractionError::NoFreeSeats(mount_id))?,
    };

    mount_seats.occupants[seat_index] = Some(rider_id);
    *rider_state = Some(RiderState {
        mount: mount_id,
        seat_index,
    });
    Ok(seat_index)
}

/// Pure component-level seat switch helper.
pub fn switch_seat_on(
    rider_id: StableSimId,
    rider_state: &mut RiderState,
    mount_seats: &mut MountSeats,
    target_seat: usize,
) -> Result<usize, WorldInteractionError> {
    let mount_id = rider_state.mount;
    if mount_seats.locked {
        return Err(WorldInteractionError::MountLocked(mount_id));
    }
    mount_seats.ensure_occupants_len();
    let cap = mount_seats.seat_count();
    if target_seat >= cap {
        return Err(WorldInteractionError::SeatOutOfBounds {
            mount: mount_id,
            seat_index: target_seat,
            seat_count: cap,
        });
    }
    let old_seat = rider_state.seat_index;
    if target_seat == old_seat {
        return Ok(target_seat);
    }
    if let Some(occupant) = mount_seats.occupants[target_seat] {
        return Err(WorldInteractionError::SeatOccupied {
            mount: mount_id,
            seat_index: target_seat,
            occupant,
        });
    }

    if old_seat < mount_seats.occupants.len() && mount_seats.occupants[old_seat] == Some(rider_id) {
        mount_seats.occupants[old_seat] = None;
    }
    mount_seats.occupants[target_seat] = Some(rider_id);
    rider_state.seat_index = target_seat;
    Ok(target_seat)
}

/// Computes deterministic dismount candidate positions around `mount_pos` / `mount_yaw`
/// and returns the first candidate not rejected by `is_blocked`.
pub fn dismount_entity_from<F>(
    rider_id: StableSimId,
    rider_state: &mut Option<RiderState>,
    mount_seats: &mut MountSeats,
    mount_pos: [f32; 3],
    mount_yaw: f32,
    mut is_blocked: F,
) -> Result<[f32; 3], WorldInteractionError>
where
    F: FnMut([f32; 3]) -> bool,
{
    let state = (*rider_state).ok_or(WorldInteractionError::EntityNotMounted(rider_id))?;
    let cap = mount_seats.seat_count();
    if state.seat_index >= cap {
        return Err(WorldInteractionError::SeatOutOfBounds {
            mount: state.mount,
            seat_index: state.seat_index,
            seat_count: cap,
        });
    }

    let mount_pos = sanitize_vec3_f32(mount_pos, [0.0, 0.0, 0.0]);
    let mount_yaw = wrap_angle_rad(mount_yaw);
    let exit_local = sanitize_vec3_f32(
        mount_seats.seats[state.seat_index].exit_offset,
        [2.0, 0.0, 0.0],
    );
    let lateral = exit_local[0].abs().max(2.0);
    let candidates = [
        exit_local,
        [-exit_local[0], exit_local[1], exit_local[2]],
        [0.0, exit_local[1], -lateral],
        [0.0, exit_local[1], lateral],
        [0.0, exit_local[1] + 2.0, 0.0],
    ];

    let chosen = candidates
        .into_iter()
        .map(|local| vec3_add(mount_pos, rotate_y(local, mount_yaw)))
        .filter(|&world_pos| is_finite_vec3_f32(world_pos))
        .find(|&world_pos| !is_blocked(world_pos))
        .ok_or(WorldInteractionError::NoSafeDismountPoint(state.mount))?;

    if state.seat_index < mount_seats.occupants.len()
        && mount_seats.occupants[state.seat_index] == Some(rider_id)
    {
        mount_seats.occupants[state.seat_index] = None;
    }
    *rider_state = None;
    Ok(chosen)
}

/// Mounts `rider_id` onto `mount_id` in `world`, optionally targeting `preferred_seat`.
pub fn mount_entity(
    world: &mut World,
    rider_id: StableSimId,
    mount_id: StableSimId,
    preferred_seat: Option<usize>,
) -> Result<usize, WorldInteractionError> {
    let rider_entity = resolve_stable_entity(world, rider_id)?;
    let mount_entity = resolve_stable_entity(world, mount_id)?;
    let mut rider_state = world.get::<RiderState>(rider_entity).copied();
    let mut mount_seats = world
        .get::<MountSeats>(mount_entity)
        .cloned()
        .ok_or(WorldInteractionError::UnknownEntity(mount_id))?;

    let seat_index = mount_entity_on(
        rider_id,
        &mut rider_state,
        mount_id,
        &mut mount_seats,
        preferred_seat,
    )?;

    if let Some(mut seats) = world.get_mut::<MountSeats>(mount_entity) {
        *seats = mount_seats;
    }
    if let Some(state) = rider_state {
        world.entity_mut(rider_entity).insert(state);
    }
    if let Some(mut events) = world.get_resource_mut::<SimEventQueue<MountEvent>>() {
        events.push(MountEvent::Mounted {
            rider_id,
            mount_id,
            seat_index,
        });
    }
    Ok(seat_index)
}

/// Switches an already-mounted `rider_id` to `target_seat` on its current mount.
pub fn switch_seat(
    world: &mut World,
    rider_id: StableSimId,
    target_seat: usize,
) -> Result<usize, WorldInteractionError> {
    let rider_entity = resolve_stable_entity(world, rider_id)?;
    let mut rider_state = world
        .get::<RiderState>(rider_entity)
        .copied()
        .ok_or(WorldInteractionError::EntityNotMounted(rider_id))?;
    let from_seat = rider_state.seat_index;
    let mount_id = rider_state.mount;
    let mount_entity = resolve_stable_entity(world, mount_id)?;
    let mut mount_seats = world
        .get::<MountSeats>(mount_entity)
        .cloned()
        .ok_or(WorldInteractionError::UnknownEntity(mount_id))?;

    let new_seat = switch_seat_on(rider_id, &mut rider_state, &mut mount_seats, target_seat)?;

    if let Some(mut seats) = world.get_mut::<MountSeats>(mount_entity) {
        *seats = mount_seats;
    }
    if let Some(mut state) = world.get_mut::<RiderState>(rider_entity) {
        *state = rider_state;
    }
    if let Some(mut events) = world.get_resource_mut::<SimEventQueue<MountEvent>>() {
        events.push(MountEvent::SeatSwitched {
            rider_id,
            mount_id,
            from_seat,
            to_seat: new_seat,
        });
    }
    Ok(new_seat)
}

/// Dismounts `rider_id` using `is_blocked` to validate primary exit and fallback offsets.
pub fn dismount_entity<F>(
    world: &mut World,
    rider_id: StableSimId,
    mount_pos: [f32; 3],
    mount_yaw: f32,
    is_blocked: F,
) -> Result<[f32; 3], WorldInteractionError>
where
    F: FnMut([f32; 3]) -> bool,
{
    let rider_entity = resolve_stable_entity(world, rider_id)?;
    let existing = world
        .get::<RiderState>(rider_entity)
        .copied()
        .ok_or(WorldInteractionError::EntityNotMounted(rider_id))?;
    let mount_entity = resolve_stable_entity(world, existing.mount)?;
    let mut mount_seats = world
        .get::<MountSeats>(mount_entity)
        .cloned()
        .ok_or(WorldInteractionError::UnknownEntity(existing.mount))?;
    let mut rider_opt = Some(existing);

    let exit_pos = dismount_entity_from(
        rider_id,
        &mut rider_opt,
        &mut mount_seats,
        mount_pos,
        mount_yaw,
        is_blocked,
    )?;

    if let Some(mut seats) = world.get_mut::<MountSeats>(mount_entity) {
        *seats = mount_seats;
    }
    world.entity_mut(rider_entity).remove::<RiderState>();
    if let Some(mut events) = world.get_resource_mut::<SimEventQueue<MountEvent>>() {
        events.push(MountEvent::Dismounted {
            rider_id,
            mount_id: existing.mount,
            seat_index: existing.seat_index,
            exit_pos,
        });
    }
    Ok(exit_pos)
}

// ============================================================================
// 4. Surface Mover
// ============================================================================

/// Traversal policy for a [`KinematicSurfaceMover`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceMoverMode {
    #[default]
    PingPong,
    Loop,
    Once,
}

/// Deterministic kinematic moving platform/elevator/ferry component at 120 Hz.
///
/// Tracks `f64` segment-parametric distance from `segment_start_pos` so waypoint arrivals
/// and turnaround points remain drift-free and overshoot-free across arbitrary tick counts.
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KinematicSurfaceMover {
    pub mode: SurfaceMoverMode,
    pub waypoints: Vec<[f32; 3]>,
    pub waypoint_yaws: Vec<f32>,
    pub speed_mps: f32,
    pub pause_ticks: u32,
    pub current_pos: [f32; 3],
    pub prev_pos: [f32; 3],
    pub current_yaw: f32,
    pub prev_yaw: f32,
    pub delta_pos: [f32; 3],
    pub delta_yaw: f32,
    pub active: bool,
    pub target_index: usize,
    pub forward: bool,
    pub pause_remaining: u32,
    pub completed: bool,
    pub segment_start_pos: [f32; 3],
    pub segment_start_yaw: f32,
    pub segment_traveled_m: f64,
}

impl KinematicSurfaceMover {
    /// Constructs a mover positioned at `waypoints[0]` heading toward `waypoints[1]`.
    #[must_use]
    pub fn new(
        mode: SurfaceMoverMode,
        waypoints: Vec<[f32; 3]>,
        speed_mps: f32,
        pause_ticks: u32,
    ) -> Self {
        let start = waypoints.first().copied().unwrap_or([0.0, 0.0, 0.0]);
        let target_index = usize::from(waypoints.len() > 1);
        Self {
            mode,
            waypoints,
            waypoint_yaws: Vec::new(),
            speed_mps,
            pause_ticks,
            current_pos: start,
            prev_pos: start,
            current_yaw: 0.0,
            prev_yaw: 0.0,
            delta_pos: [0.0, 0.0, 0.0],
            delta_yaw: 0.0,
            active: true,
            target_index,
            forward: true,
            pause_remaining: 0,
            completed: false,
            segment_start_pos: start,
            segment_start_yaw: 0.0,
            segment_traveled_m: 0.0,
        }
    }

    /// Advances the mover by one fixed tick (`dt` seconds), computing exact `delta_pos` / `delta_yaw`
    /// with zero waypoint overshoot or cumulative drift.
    pub fn step_one_tick(&mut self, dt: f64) {
        self.prev_pos = self.current_pos;
        self.prev_yaw = self.current_yaw;

        if !self.active
            || self.completed
            || self.waypoints.len() < 2
            || !self.speed_mps.is_finite()
            || self.speed_mps <= 0.0
            || !dt.is_finite()
            || dt <= 0.0
        {
            self.delta_pos = [0.0, 0.0, 0.0];
            self.delta_yaw = 0.0;
            return;
        }

        if self.pause_remaining > 0 {
            self.pause_remaining -= 1;
            self.delta_pos = [0.0, 0.0, 0.0];
            self.delta_yaw = 0.0;
            return;
        }

        let n = self.waypoints.len();
        if self.target_index >= n {
            self.target_index = n - 1;
        }
        let target = self.waypoints[self.target_index];
        if !is_finite_vec3_f32(target) || !is_finite_vec3_f32(self.segment_start_pos) {
            self.delta_pos = [0.0, 0.0, 0.0];
            self.delta_yaw = 0.0;
            return;
        }
        let seg_len = vec3_dist_f64(self.segment_start_pos, target);
        let step_m = f64::from(self.speed_mps) * dt;
        if !seg_len.is_finite() || !step_m.is_finite() {
            self.delta_pos = [0.0, 0.0, 0.0];
            self.delta_yaw = 0.0;
            return;
        }
        if !self.segment_traveled_m.is_finite() || self.segment_traveled_m < 0.0 {
            self.segment_traveled_m = 0.0;
        }
        self.segment_traveled_m += step_m;
        if !self.segment_traveled_m.is_finite() {
            self.segment_traveled_m = seg_len;
        }

        if seg_len <= 1e-9 || self.segment_traveled_m + 1e-9 >= seg_len {
            // Snap cleanly onto waypoint to eliminate drift and overshoot.
            self.current_pos = target;
            if let Some(&target_yaw) = self.waypoint_yaws.get(self.target_index) {
                self.current_yaw = wrap_angle_rad(target_yaw);
            }
            self.segment_start_pos = target;
            self.segment_start_yaw = self.current_yaw;
            self.segment_traveled_m = 0.0;
            self.advance_target_index();
            self.pause_remaining = self.pause_ticks;
        } else {
            let t = clamp_finite_f64(self.segment_traveled_m / seg_len, 0.0, 1.0, 0.0);
            self.current_pos = vec3_lerp_f64(self.segment_start_pos, target, t);
            if let Some(&target_yaw) = self.waypoint_yaws.get(self.target_index) {
                let start_yaw = wrap_angle_rad(self.segment_start_yaw);
                let yaw_diff = wrap_angle_rad(wrap_angle_rad(target_yaw) - start_yaw);
                self.current_yaw = wrap_angle_rad(start_yaw + (f64::from(yaw_diff) * t) as f32);
            }
        }

        self.delta_pos = vec3_sub(self.current_pos, self.prev_pos);
        self.delta_yaw = wrap_angle_rad(self.current_yaw - self.prev_yaw);
    }

    fn advance_target_index(&mut self) {
        let n = self.waypoints.len();
        if n < 2 {
            self.completed = true;
            self.active = false;
            return;
        }
        match self.mode {
            SurfaceMoverMode::Once => {
                if self.target_index + 1 < n {
                    self.target_index += 1;
                } else {
                    self.completed = true;
                    self.active = false;
                }
            }
            SurfaceMoverMode::Loop => {
                self.target_index = (self.target_index + 1) % n;
            }
            SurfaceMoverMode::PingPong => {
                if self.forward {
                    if self.target_index + 1 < n {
                        self.target_index += 1;
                    } else {
                        self.forward = false;
                        self.target_index = self.target_index.saturating_sub(1);
                    }
                } else if self.target_index > 0 {
                    self.target_index -= 1;
                } else {
                    self.forward = true;
                    self.target_index = 1.min(n - 1);
                }
            }
        }
    }
}

/// Component attached to an entity standing on or carried by a [`KinematicSurfaceMover`].
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfaceRider {
    pub surface_entity: Option<StableSimId>,
    pub carried_pos: [f32; 3],
    pub carried_yaw: f32,
}

impl SurfaceRider {
    /// Applies exact rigid carry from `mover` (`delta_pos` + optional `delta_yaw` around `prev_pos`).
    pub fn apply_mover_delta(&mut self, mover: &KinematicSurfaceMover) {
        if mover.delta_yaw == 0.0 {
            self.carried_pos = vec3_add(self.carried_pos, mover.delta_pos);
        } else {
            let rel = vec3_sub(self.carried_pos, mover.prev_pos);
            let rotated = rotate_y(rel, mover.delta_yaw);
            self.carried_pos = vec3_add(mover.current_pos, rotated);
            self.carried_yaw = wrap_angle_rad(self.carried_yaw + mover.delta_yaw);
        }
    }
}

/// ECS system stepping all [`KinematicSurfaceMover`] entities and carrying attached [`SurfaceRider`]s
/// with exact per-tick delta transforms at 120 Hz.
pub fn step_surface_movers_system(
    clock: Option<Res<SimClock>>,
    mut movers: Query<(&StableSimId, &mut KinematicSurfaceMover)>,
    mut riders: Query<&mut SurfaceRider>,
) {
    let dt = resolve_tick_dt_f64(clock.as_deref());

    let mut snapshots: Vec<(StableSimId, KinematicSurfaceMover)> = Vec::new();
    for (&surface_id, mut mover) in &mut movers {
        mover.step_one_tick(dt);
        snapshots.push((surface_id, mover.clone()));
    }
    snapshots.sort_by_key(|(id, _)| *id);

    for mut rider in &mut riders {
        if let Some(target_surface) = rider.surface_entity
            && let Ok(idx) = snapshots.binary_search_by_key(&target_surface, |(id, _)| *id)
        {
            rider.apply_mover_delta(&snapshots[idx].1);
        }
    }
}

// ============================================================================
// 5. Waypoint Routes
// ============================================================================

/// Loop policy for a [`WaypointRoute`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RouteLoopMode {
    #[default]
    Once,
    Loop,
    PingPong,
}

/// Interned identifier referencing a [`WaypointRoute`] inside [`WaypointRouteCatalog`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RouteId(pub u32);

impl RouteId {
    /// Returns the underlying `usize` table index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Single node along a [`WaypointRoute`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WaypointNode {
    pub pos: [f32; 3],
    pub dwell_ticks: u32,
    pub speed_override: Option<f32>,
    pub action_tag: Option<TagId>,
}

/// Authoritative route definition shared by [`RouteFollower`] components.
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WaypointRoute {
    pub id: RouteId,
    pub mode: RouteLoopMode,
    pub default_speed_mps: f32,
    pub nodes: Vec<WaypointNode>,
}

/// O(1) array-backed catalog of [`WaypointRoute`] definitions indexed by [`RouteId`].
#[derive(Resource, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WaypointRouteCatalog {
    routes: Vec<Option<WaypointRoute>>,
}

impl WaypointRouteCatalog {
    /// Creates an empty route catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `route` at `route.id`.
    pub fn register(&mut self, route: WaypointRoute) {
        let idx = route.id.index();
        if idx >= self.routes.len() {
            self.routes.resize(idx + 1, None);
        }
        self.routes[idx] = Some(route);
    }

    /// Looks up a route in O(1).
    #[must_use]
    pub fn get(&self, id: RouteId) -> Option<&WaypointRoute> {
        self.routes.get(id.index()).and_then(Option::as_ref)
    }
}

/// Component driving an entity smoothly along a [`WaypointRoute`] at 120 Hz.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RouteFollower {
    pub route_id: RouteId,
    pub current_node: usize,
    pub forward_dir: bool,
    pub dwell_remaining: u32,
    pub paused: bool,
    pub completed: bool,
    pub pos: [f32; 3],
}

impl RouteFollower {
    /// Creates a follower starting at `start_pos` targeting node `0` in forward order.
    #[must_use]
    pub const fn new(route_id: RouteId, start_pos: [f32; 3]) -> Self {
        Self {
            route_id,
            current_node: 0,
            forward_dir: true,
            dwell_remaining: 0,
            paused: false,
            completed: false,
            pos: start_pos,
        }
    }
}

/// Structured event emitted when a [`RouteFollower`] reaches a node or finishes a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RouteEvent {
    NodeReached {
        entity: StableSimId,
        route_id: RouteId,
        node_index: usize,
        action_tag: Option<TagId>,
    },
    RouteCompleted {
        entity: StableSimId,
        route_id: RouteId,
    },
}

fn advance_route_node(
    follower: &mut RouteFollower,
    route: &WaypointRoute,
    entity_id: StableSimId,
    events: &mut Vec<RouteEvent>,
) {
    let n = route.nodes.len();
    if n == 0 {
        follower.completed = true;
        return;
    }
    match route.mode {
        RouteLoopMode::Once => {
            if follower.current_node + 1 < n {
                follower.current_node += 1;
            } else {
                follower.completed = true;
                events.push(RouteEvent::RouteCompleted {
                    entity: entity_id,
                    route_id: follower.route_id,
                });
            }
        }
        RouteLoopMode::Loop => {
            follower.current_node = (follower.current_node + 1) % n;
        }
        RouteLoopMode::PingPong => {
            if n == 1 {
                follower.current_node = 0;
            } else if follower.forward_dir {
                if follower.current_node + 1 < n {
                    follower.current_node += 1;
                } else {
                    follower.forward_dir = false;
                    follower.current_node = follower.current_node.saturating_sub(1);
                }
            } else if follower.current_node > 0 {
                follower.current_node -= 1;
            } else {
                follower.forward_dir = true;
                follower.current_node = 1.min(n - 1);
            }
        }
    }
}

/// Steps a single [`RouteFollower`] by one fixed tick (`dt` seconds), returning emitted [`RouteEvent`]s.
pub fn step_route_follower(
    entity_id: StableSimId,
    follower: &mut RouteFollower,
    route: &WaypointRoute,
    dt: f64,
) -> Vec<RouteEvent> {
    let mut events = Vec::new();
    if follower.paused
        || follower.completed
        || route.nodes.is_empty()
        || !dt.is_finite()
        || dt <= 0.0
    {
        return events;
    }
    if follower.current_node >= route.nodes.len() {
        follower.current_node = route.nodes.len() - 1;
    }

    if follower.dwell_remaining > 0 {
        follower.dwell_remaining -= 1;
        if follower.dwell_remaining == 0 {
            advance_route_node(follower, route, entity_id, &mut events);
        }
        return events;
    }

    let node = route.nodes[follower.current_node];
    let speed = node.speed_override.unwrap_or(route.default_speed_mps);
    if !speed.is_finite() || speed <= 0.0 {
        return events;
    }
    if !is_finite_vec3_f32(follower.pos) || !is_finite_vec3_f32(node.pos) {
        return events;
    }

    let dist = vec3_dist_f64(follower.pos, node.pos);
    let max_step = f64::from(speed) * dt;
    if !dist.is_finite() || !max_step.is_finite() {
        return events;
    }

    if dist <= max_step + 1e-6 {
        follower.pos = node.pos;
        events.push(RouteEvent::NodeReached {
            entity: entity_id,
            route_id: follower.route_id,
            node_index: follower.current_node,
            action_tag: node.action_tag,
        });
        if node.dwell_ticks > 0 {
            follower.dwell_remaining = node.dwell_ticks;
        } else {
            advance_route_node(follower, route, entity_id, &mut events);
        }
    } else if dist > 0.0 {
        let to_node = vec3_sub(node.pos, follower.pos);
        let ratio = clamp_finite_f64(max_step / dist, 0.0, 1.0, 0.0) as f32;
        follower.pos = vec3_add(follower.pos, vec3_scale(to_node, ratio));
    }

    events
}

/// ECS system advancing all active [`RouteFollower`] entities at 120 Hz.
pub fn step_waypoint_routes_system(
    clock: Option<Res<SimClock>>,
    catalog: Option<Res<WaypointRouteCatalog>>,
    mut events: Option<ResMut<SimEventQueue<RouteEvent>>>,
    mut followers: Query<(&StableSimId, &mut RouteFollower)>,
) {
    let Some(catalog) = catalog.as_deref() else {
        return;
    };
    let dt = resolve_tick_dt_f64(clock.as_deref());

    let mut emitted_by_entity: Vec<(StableSimId, Vec<RouteEvent>)> = Vec::new();
    for (&entity_id, mut follower) in &mut followers {
        if let Some(route) = catalog.get(follower.route_id) {
            let ev = step_route_follower(entity_id, &mut follower, route, dt);
            if !ev.is_empty() {
                emitted_by_entity.push((entity_id, ev));
            }
        }
    }

    if let Some(queue) = events.as_deref_mut() {
        emitted_by_entity.sort_by_key(|(id, _)| *id);
        for (_, ev) in emitted_by_entity {
            queue.extend(ev);
        }
    }
}

// ============================================================================
// SimHasher State Digest Helpers
// ============================================================================

/// Feeds a `[f32; 3]` vector into `h` using canonical NaN/`-0.0` normalization.
pub fn hash_vec3_f32(h: &mut SimHasher, v: [f32; 3]) {
    h.write_f32(v[0]);
    h.write_f32(v[1]);
    h.write_f32(v[2]);
}

/// Feeds a [`CorpseState`] into `h`.
pub fn hash_corpse_state(h: &mut SimHasher, corpse: &CorpseState) {
    h.write_u64(corpse.victim_id.0);
    h.write_u64(corpse.killer_id.map_or(u64::MAX, |k| k.0));
    h.write_u32(corpse.owner_faction.map_or(u32::MAX, |t| t.0));
    h.write_u64(corpse.created_tick);
    h.write_u64(corpse.despawn_at_tick);
    h.write_bool(corpse.ragdoll_settled);
    h.write_bool(corpse.looted_empty);
    h.write_u32(corpse.loot_lock_ticks);
}

/// Feeds a [`HarvestableTree`] into `h`.
pub fn hash_harvestable_tree(h: &mut SimHasher, tree: &HarvestableTree) {
    h.write_u64(tree.tree_id);
    h.write_f32(tree.hp);
    h.write_f32(tree.max_hp);
    h.write_u8(tree.required_tool_tier);
    h.write_u32(tree.log_item.0);
    h.write_u32(tree.log_yield);
    h.write_u64(tree.stump_regrow_ticks);
    h.write_u32(tree.fall_duration_ticks);
    h.write_bool(tree.swapped_from_instanced);
    match tree.lifecycle {
        TreeLifecycle::Standing => h.write_u8(0),
        TreeLifecycle::Falling {
            progress_ticks,
            duration_ticks,
            fall_dir,
        } => {
            h.write_u8(1);
            h.write_u32(progress_ticks);
            h.write_u32(duration_ticks);
            hash_vec3_f32(h, fall_dir);
        }
        TreeLifecycle::Stump { regrow_at_tick } => {
            h.write_u8(2);
            h.write_u64(regrow_at_tick);
        }
    }
}

/// Feeds a [`MountSeats`] component into `h`.
pub fn hash_mount_seats(h: &mut SimHasher, mount: &MountSeats) {
    h.write_u8(match mount.kind {
        MountKind::Creature => 0,
        MountKind::GroundVehicle => 1,
        MountKind::Watercraft => 2,
        MountKind::Aircraft => 3,
        MountKind::Turret => 4,
    });
    h.write_u32(mount.max_seats as u32);
    h.write_bool(mount.locked);
    h.write_u32(mount.seats.len() as u32);
    for seat in &mount.seats {
        hash_vec3_f32(h, seat.local_offset);
        h.write_u8(match seat.role {
            SeatRole::Driver => 0,
            SeatRole::Gunner => 1,
            SeatRole::Passenger => 2,
        });
        hash_vec3_f32(h, seat.exit_offset);
    }
    h.write_u32(mount.occupants.len() as u32);
    for occ in &mount.occupants {
        h.write_u64(occ.map_or(u64::MAX, |id| id.0));
    }
}

/// Feeds a [`RiderState`] component into `h`.
pub fn hash_rider_state(h: &mut SimHasher, rider: &RiderState) {
    h.write_u64(rider.mount.0);
    h.write_u32(rider.seat_index as u32);
}

/// Feeds a [`KinematicSurfaceMover`] component into `h`.
pub fn hash_kinematic_surface_mover(h: &mut SimHasher, mover: &KinematicSurfaceMover) {
    h.write_u8(match mover.mode {
        SurfaceMoverMode::PingPong => 0,
        SurfaceMoverMode::Loop => 1,
        SurfaceMoverMode::Once => 2,
    });
    h.write_u32(mover.waypoints.len() as u32);
    for &wp in &mover.waypoints {
        hash_vec3_f32(h, wp);
    }
    h.write_u32(mover.waypoint_yaws.len() as u32);
    for &yaw in &mover.waypoint_yaws {
        h.write_f32(yaw);
    }
    h.write_f32(mover.speed_mps);
    h.write_u32(mover.pause_ticks);
    hash_vec3_f32(h, mover.current_pos);
    hash_vec3_f32(h, mover.prev_pos);
    h.write_f32(mover.current_yaw);
    h.write_f32(mover.prev_yaw);
    hash_vec3_f32(h, mover.delta_pos);
    h.write_f32(mover.delta_yaw);
    h.write_bool(mover.active);
    h.write_u32(mover.target_index as u32);
    h.write_bool(mover.forward);
    h.write_u32(mover.pause_remaining);
    h.write_bool(mover.completed);
    hash_vec3_f32(h, mover.segment_start_pos);
    h.write_f32(mover.segment_start_yaw);
    h.write_f64(mover.segment_traveled_m);
}

/// Feeds a [`SurfaceRider`] component into `h`.
pub fn hash_surface_rider(h: &mut SimHasher, rider: &SurfaceRider) {
    h.write_u64(rider.surface_entity.map_or(u64::MAX, |id| id.0));
    hash_vec3_f32(h, rider.carried_pos);
    h.write_f32(rider.carried_yaw);
}

/// Feeds a [`WaypointRouteCatalog`] resource into `h`.
pub fn hash_waypoint_route_catalog(h: &mut SimHasher, catalog: &WaypointRouteCatalog) {
    h.write_u32(catalog.routes.len() as u32);
    for entry in &catalog.routes {
        if let Some(route) = entry {
            h.write_u8(1);
            h.write_u32(route.id.0);
            h.write_u8(match route.mode {
                RouteLoopMode::Once => 0,
                RouteLoopMode::Loop => 1,
                RouteLoopMode::PingPong => 2,
            });
            h.write_f32(route.default_speed_mps);
            h.write_u32(route.nodes.len() as u32);
            for node in &route.nodes {
                hash_vec3_f32(h, node.pos);
                h.write_u32(node.dwell_ticks);
                h.write_f32(node.speed_override.unwrap_or(-1.0));
                h.write_u32(node.action_tag.map_or(u32::MAX, |t| t.0));
            }
        } else {
            h.write_u8(0);
        }
    }
}

/// Feeds a [`RouteFollower`] component into `h`.
pub fn hash_route_follower(h: &mut SimHasher, follower: &RouteFollower) {
    h.write_u32(follower.route_id.0);
    h.write_u32(follower.current_node as u32);
    h.write_bool(follower.forward_dir);
    h.write_u32(follower.dwell_remaining);
    h.write_bool(follower.paused);
    h.write_bool(follower.completed);
    hash_vec3_f32(h, follower.pos);
}

/// Computes a canonical FNV-1a 64-bit digest over all world-interaction ECS state in `world`,
/// sorting entities by [`StableSimId`].
pub fn compute_world_interaction_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u8(0x01);
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }
    if let Some(catalog) = world.get_resource::<WaypointRouteCatalog>() {
        h.write_u8(0x02);
        hash_waypoint_route_catalog(&mut h, catalog);
    }

    let mut entities: Vec<(StableSimId, Entity)> = {
        let mut q = world.query::<(Entity, &StableSimId)>();
        q.iter(world).map(|(e, &id)| (id, e)).collect()
    };
    entities.sort_by_key(|(id, _)| *id);

    h.write_u8(0x03);
    h.write_u32(entities.len() as u32);
    for (stable_id, entity) in entities {
        h.write_u64(stable_id.0);
        if let Some(corpse) = world.get::<CorpseState>(entity) {
            h.write_u8(0xA1);
            hash_corpse_state(&mut h, corpse);
        }
        if let Some(inv) = world.get::<SimInventory>(entity) {
            h.write_u8(0xA2);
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
        if let Some(tree) = world.get::<HarvestableTree>(entity) {
            h.write_u8(0xA3);
            hash_harvestable_tree(&mut h, tree);
        }
        if let Some(mount) = world.get::<MountSeats>(entity) {
            h.write_u8(0xA4);
            hash_mount_seats(&mut h, mount);
        }
        if let Some(rider) = world.get::<RiderState>(entity) {
            h.write_u8(0xA5);
            hash_rider_state(&mut h, rider);
        }
        if let Some(mover) = world.get::<KinematicSurfaceMover>(entity) {
            h.write_u8(0xA6);
            hash_kinematic_surface_mover(&mut h, mover);
        }
        if let Some(srider) = world.get::<SurfaceRider>(entity) {
            h.write_u8(0xA7);
            hash_surface_rider(&mut h, srider);
        }
        if let Some(follower) = world.get::<RouteFollower>(entity) {
            h.write_u8(0xA8);
            hash_route_follower(&mut h, follower);
        }
    }

    h.finish()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::advance_clock;
    use crate::events::SimOutcome;
    use crate::ids::StringInterner;
    use crate::inventory::SimItemDef;
    use bevy_ecs::prelude::{IntoScheduleConfigs, Schedule};
    use foreplay_rpg::inventory::EquipSlot;

    fn setup_world_with_items() -> (World, ItemId, ItemId, ItemId, TagId) {
        let mut world = World::new();
        world.insert_resource(SimClock::new(120));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());
        world.insert_resource(SimEventQueue::<CorpseEvent>::new());
        world.insert_resource(SimEventQueue::<TreeEvent>::new());
        world.insert_resource(SimEventQueue::<ChopAttempt>::new());
        world.insert_resource(SimEventQueue::<MountEvent>::new());
        world.insert_resource(SimEventQueue::<RouteEvent>::new());
        world.insert_resource(WaypointRouteCatalog::new());

        let mut interner = StringInterner::new();
        let wood_log = interner.intern_item("wood_log");
        let iron_axe = interner.intern_item("iron_axe");
        let potion = interner.intern_item("healing_potion");
        let faction_bandit = interner.intern_tag("faction.bandit");

        let mut catalog = SimItemCatalog::new();
        catalog.register(SimItemDef {
            id: wood_log,
            max_stack: 50,
            weight: 1.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: iron_axe,
            max_stack: 1,
            weight: 3.0,
            equip_slot: Some(EquipSlot::MainHand),
        });
        catalog.register(SimItemDef {
            id: potion,
            max_stack: 10,
            weight: 0.5,
            equip_slot: None,
        });
        world.insert_resource(catalog);
        world.insert_resource(interner);

        (world, wood_log, iron_axe, potion, faction_bandit)
    }

    fn spawn_test_entity<B: bevy_ecs::bundle::Bundle>(world: &mut World, bundle: B) -> StableSimId {
        let id = world.resource_mut::<StableIdAllocator>().alloc();
        let entity = world.spawn((id, bundle)).id();
        world
            .resource_mut::<StableEntityIndex>()
            .register(id, entity);
        id
    }

    // ------------------------------------------------------------------------
    // 1. Lootable Corpse Tests
    // ------------------------------------------------------------------------

    #[test]
    fn corpse_item_conservation_killer_priority_and_expiry() {
        let (mut world, wood_log, iron_axe, potion, faction) = setup_world_with_items();
        let catalog = world.resource::<SimItemCatalog>().clone();

        let mut victim_inv = SimInventory::new(10, 100.0);
        victim_inv.add(wood_log, 12, &catalog).unwrap();
        victim_inv.add(iron_axe, 1, &catalog).unwrap();
        victim_inv
            .equip(EquipSlot::MainHand, iron_axe, &catalog)
            .unwrap();
        victim_inv.add(potion, 3, &catalog).unwrap();

        let victim_id = spawn_test_entity(&mut world, victim_inv);
        let killer_id = spawn_test_entity(&mut world, SimInventory::new(10, 100.0));
        let scavenger_id = spawn_test_entity(&mut world, SimInventory::new(10, 100.0));

        // Spawn corpse with 60-tick killer lock and 120-tick despawn timer.
        let corpse_id = spawn_lootable_corpse(
            &mut world,
            victim_id,
            Some(killer_id),
            Some(faction),
            120,
            60,
        )
        .unwrap();

        // Victim inventory must be completely cleared (zero duplication).
        let victim_entity = world
            .resource::<StableEntityIndex>()
            .get(victim_id)
            .unwrap();
        let v_inv = world.get::<SimInventory>(victim_entity).unwrap();
        assert!(inventory_is_empty(v_inv));

        // Corpse holds both stack items and equipped gear.
        let corpse_entity = world
            .resource::<StableEntityIndex>()
            .get(corpse_id)
            .unwrap();
        let c_inv = world.get::<SimInventory>(corpse_entity).unwrap();
        assert_eq!(c_inv.count(wood_log), 12);
        assert_eq!(c_inv.count(potion), 3);
        assert_eq!(c_inv.equipped_in(EquipSlot::MainHand), Some(iron_axe));

        // Scavenger is blocked during killer priority lock window.
        let lock_err = loot_from_corpse_in_world(&mut world, corpse_id, scavenger_id, wood_log, 4)
            .unwrap_err();
        assert!(matches!(lock_err, WorldInteractionError::LootLocked { .. }));

        // Killer can loot both stack items and equipped weapon immediately.
        assert_eq!(
            loot_from_corpse_in_world(&mut world, corpse_id, killer_id, wood_log, 12).unwrap(),
            12
        );
        assert_eq!(
            loot_from_corpse_in_world(&mut world, corpse_id, killer_id, iron_axe, 1).unwrap(),
            1
        );

        let mut schedule = Schedule::default();
        schedule.add_systems((advance_clock, step_corpses_system).chain());

        // Advance past lock window (tick 60) but before despawn (tick 120).
        for _ in 0..60 {
            schedule.run(&mut world);
        }
        assert!(
            world
                .resource::<StableEntityIndex>()
                .get(corpse_id)
                .is_some()
        );

        // Now scavenger can loot the remaining potions.
        assert_eq!(
            loot_from_corpse_in_world(&mut world, corpse_id, scavenger_id, potion, 3).unwrap(),
            3
        );
        let c_state = world.get::<CorpseState>(corpse_entity).unwrap();
        assert!(c_state.looted_empty);

        // Conservation check: total across killer + scavenger equals original victim items.
        let killer_entity = world
            .resource::<StableEntityIndex>()
            .get(killer_id)
            .unwrap();
        let scav_entity = world
            .resource::<StableEntityIndex>()
            .get(scavenger_id)
            .unwrap();
        let k_inv = world.get::<SimInventory>(killer_entity).unwrap();
        let s_inv = world.get::<SimInventory>(scav_entity).unwrap();
        assert_eq!(k_inv.count(wood_log), 12);
        assert_eq!(k_inv.count(iron_axe), 1);
        assert_eq!(s_inv.count(potion), 3);

        // Next corpse step cleans up the emptied corpse.
        schedule.run(&mut world);
        assert!(
            world
                .resource::<StableEntityIndex>()
                .get(corpse_id)
                .is_none()
        );
        assert!(world.get_entity(corpse_entity).is_err());

        // Separate test: unlooted corpse expires strictly at despawn_at_tick.
        let victim2_inv = {
            let mut inv = SimInventory::new(4, 50.0);
            inv.add(wood_log, 2, &catalog).unwrap();
            inv
        };
        let v2 = spawn_test_entity(&mut world, victim2_inv);
        let c2 = spawn_lootable_corpse(&mut world, v2, None, None, 10, 0).unwrap();
        for _ in 0..9 {
            schedule.run(&mut world);
            assert!(world.resource::<StableEntityIndex>().get(c2).is_some());
        }
        schedule.run(&mut world);
        assert!(world.resource::<StableEntityIndex>().get(c2).is_none());
    }

    // ------------------------------------------------------------------------
    // 2. Choppable Trees Tests
    // ------------------------------------------------------------------------

    #[test]
    fn tree_tool_tier_gating_felling_log_yield_and_regrowth() {
        let (mut world, wood_log, _, _, _) = setup_world_with_items();
        let actor = spawn_test_entity(&mut world, ());

        let mut tree = HarvestableTree::new(42, 100.0, 2, wood_log, 6, 120);
        tree.fall_duration_ticks = 60; // 0.5 s at 120 Hz
        let tree_entity = spawn_test_entity(&mut world, tree);

        // Tier 1 tool is rejected by tier 2 tree.
        let err = {
            let e = world
                .resource::<StableEntityIndex>()
                .get(tree_entity)
                .unwrap();
            let mut t = world.get_mut::<HarvestableTree>(e).unwrap();
            chop_tree(&mut t, actor, 1, 50.0, [1.0, 0.0, 0.0]).unwrap_err()
        };
        assert_eq!(
            err,
            WorldInteractionError::InsufficientToolTier {
                required: 2,
                actual: 1
            }
        );

        // Two tier-2 hits fell the tree.
        let e = world
            .resource::<StableEntityIndex>()
            .get(tree_entity)
            .unwrap();
        {
            let mut t = world.get_mut::<HarvestableTree>(e).unwrap();
            let ev1 = chop_tree(&mut t, actor, 2, 60.0, [0.0, 0.0, 1.0]).unwrap();
            assert_eq!(ev1.len(), 1);
            assert_eq!(t.lifecycle, TreeLifecycle::Standing);

            let ev2 = chop_tree(&mut t, actor, 2, 50.0, [0.0, 0.0, 2.0]).unwrap();
            assert_eq!(ev2.len(), 2);
            assert!(matches!(ev2[1], TreeEvent::TreeFelled { .. }));
            assert!(t.swapped_from_instanced);
            assert!(matches!(
                t.lifecycle,
                TreeLifecycle::Falling {
                    progress_ticks: 0,
                    duration_ticks: 60,
                    ..
                }
            ));
        }

        let mut schedule = Schedule::default();
        schedule.add_systems((advance_clock, step_choppable_trees_system).chain());

        // Step 59 ticks: still falling, angle strictly increasing toward PI / 2.
        for _ in 0..59 {
            schedule.run(&mut world);
        }
        {
            let t = world.get::<HarvestableTree>(e).unwrap();
            let angle = t.lifecycle.fall_angle_rad();
            assert!(angle > 1.4 && angle < FRAC_PI_2);
        }

        // Tick 60 completes the fall -> Stump + LogsSpawned.
        schedule.run(&mut world);
        {
            let t = world.get::<HarvestableTree>(e).unwrap();
            assert_eq!(
                t.lifecycle,
                TreeLifecycle::Stump {
                    regrow_at_tick: 60 + 120
                }
            );
            let ev = world.resource::<SimEventQueue<TreeEvent>>().as_slice();
            assert!(ev.contains(&TreeEvent::LogsSpawned {
                tree_id: 42,
                log_item: wood_log,
                quantity: 6,
            }));
        }
        world.resource_mut::<SimEventQueue<TreeEvent>>().clear();

        // Advance 120 ticks to trigger regrowth.
        for _ in 0..120 {
            schedule.run(&mut world);
        }
        {
            let t = world.get::<HarvestableTree>(e).unwrap();
            assert_eq!(t.lifecycle, TreeLifecycle::Standing);
            assert_eq!(t.hp, 100.0);
            assert!(!t.swapped_from_instanced);
            let ev = world.resource::<SimEventQueue<TreeEvent>>().as_slice();
            assert!(ev.contains(&TreeEvent::TreeRegrown { tree_id: 42 }));
        }
    }

    // ------------------------------------------------------------------------
    // 3. Mount System & Vehicle Seats Tests
    // ------------------------------------------------------------------------

    #[test]
    fn multi_seat_mount_seat_swap_and_blocked_dismount_fallback() {
        let (mut world, _, _, _, _) = setup_world_with_items();
        let vehicle = spawn_test_entity(
            &mut world,
            MountSeats::new(
                MountKind::GroundVehicle,
                vec![
                    SeatDef {
                        local_offset: [-0.5, 0.5, 0.2],
                        role: SeatRole::Driver,
                        exit_offset: [-2.0, 0.0, 0.0],
                    },
                    SeatDef {
                        local_offset: [0.5, 0.5, 0.2],
                        role: SeatRole::Passenger,
                        exit_offset: [2.0, 0.0, 0.0],
                    },
                    SeatDef {
                        local_offset: [0.0, 1.2, -0.8],
                        role: SeatRole::Gunner,
                        exit_offset: [0.0, 0.0, -2.5],
                    },
                ],
            ),
        );
        let rider_a = spawn_test_entity(&mut world, ());
        let rider_b = spawn_test_entity(&mut world, ());

        assert_eq!(mount_entity(&mut world, rider_a, vehicle, None).unwrap(), 0);
        assert_eq!(mount_entity(&mut world, rider_b, vehicle, None).unwrap(), 1);

        // Seat 1 is occupied by rider_b; rider_a cannot swap there, but can swap to Gunner seat 2.
        let occ_err = switch_seat(&mut world, rider_a, 1).unwrap_err();
        assert!(matches!(
            occ_err,
            WorldInteractionError::SeatOccupied { seat_index: 1, .. }
        ));
        assert_eq!(switch_seat(&mut world, rider_a, 2).unwrap(), 2);

        // Rider B can now take the vacated Driver seat 0.
        assert_eq!(switch_seat(&mut world, rider_b, 0).unwrap(), 0);

        // Primary exit for Driver seat 0 is [-2, 0, 0] + [10, 0, 0] = [8, 0, 0].
        // Block primary exit [8, 0, 0] -> should fall back to opposite side [12, 0, 0].
        let exit_pos = dismount_entity(&mut world, rider_b, [10.0, 0.0, 0.0], 0.0, |pos| {
            (pos[0] - 8.0).abs() < 0.1
        })
        .unwrap();
        assert_eq!(exit_pos, [12.0, 0.0, 0.0]);

        let rider_b_entity = world.resource::<StableEntityIndex>().get(rider_b).unwrap();
        assert!(world.get::<RiderState>(rider_b_entity).is_none());

        // Block ALL candidate exits for rider_a -> NoSafeDismountPoint, rider remains mounted.
        let err =
            dismount_entity(&mut world, rider_a, [10.0, 0.0, 0.0], 0.0, |_| true).unwrap_err();
        assert_eq!(err, WorldInteractionError::NoSafeDismountPoint(vehicle));
        let rider_a_entity = world.resource::<StableEntityIndex>().get(rider_a).unwrap();
        assert_eq!(
            world.get::<RiderState>(rider_a_entity).copied(),
            Some(RiderState {
                mount: vehicle,
                seat_index: 2
            })
        );
    }

    // ------------------------------------------------------------------------
    // 4. Surface Mover Tests
    // ------------------------------------------------------------------------

    #[test]
    fn surface_mover_exact_delta_carry_across_ping_pong_turnaround() {
        let (mut world, _, _, _, _) = setup_world_with_items();
        // Speed 6.0 m/s at 120 Hz => exactly 0.05 m per tick; 3.0 m span => exactly 60 ticks.
        let mover = KinematicSurfaceMover::new(
            SurfaceMoverMode::PingPong,
            vec![[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            6.0,
            10,
        );
        let platform_id = spawn_test_entity(&mut world, mover);
        let rider_id = spawn_test_entity(
            &mut world,
            SurfaceRider {
                surface_entity: Some(platform_id),
                carried_pos: [0.5, 1.0, -0.25],
                carried_yaw: 0.0,
            },
        );

        let mut schedule = Schedule::default();
        schedule.add_systems((advance_clock, step_surface_movers_system).chain());

        // 60 ticks forward to [3.0, 0.0, 0.0]
        for _ in 0..60 {
            schedule.run(&mut world);
        }
        let platform_entity = world
            .resource::<StableEntityIndex>()
            .get(platform_id)
            .unwrap();
        let rider_entity = world.resource::<StableEntityIndex>().get(rider_id).unwrap();

        let m = world.get::<KinematicSurfaceMover>(platform_entity).unwrap();
        let r = world.get::<SurfaceRider>(rider_entity).unwrap();
        assert_eq!(m.current_pos, [3.0, 0.0, 0.0]);
        assert!((r.carried_pos[0] - 3.5).abs() < 1e-5);
        assert_eq!(r.carried_pos[1], 1.0);
        assert_eq!(r.carried_pos[2], -0.25);

        // 10 pause ticks at turnaround: zero drift.
        for _ in 0..10 {
            schedule.run(&mut world);
            let m = world.get::<KinematicSurfaceMover>(platform_entity).unwrap();
            assert_eq!(m.delta_pos, [0.0, 0.0, 0.0]);
        }

        // 60 ticks back to [0.0, 0.0, 0.0]
        for _ in 0..60 {
            schedule.run(&mut world);
        }
        let m = world.get::<KinematicSurfaceMover>(platform_entity).unwrap();
        let r = world.get::<SurfaceRider>(rider_entity).unwrap();
        assert_eq!(m.current_pos, [0.0, 0.0, 0.0]);
        assert!((r.carried_pos[0] - 0.5).abs() < 1e-5);
        assert_eq!(r.carried_pos[1], 1.0);
        assert_eq!(r.carried_pos[2], -0.25);
    }

    // ------------------------------------------------------------------------
    // 5. Waypoint Routes Tests
    // ------------------------------------------------------------------------

    #[test]
    fn waypoint_routes_once_loop_pingpong_and_dwell() {
        let (mut world, _, _, _, action_tag) = setup_world_with_items();
        let route_once = RouteId(0);
        let route_loop = RouteId(1);
        let route_pp = RouteId(2);

        {
            let mut cat = world.resource_mut::<WaypointRouteCatalog>();
            cat.register(WaypointRoute {
                id: route_once,
                mode: RouteLoopMode::Once,
                default_speed_mps: 12.0, // 0.1 m / tick @ 120 Hz
                nodes: vec![
                    WaypointNode {
                        pos: [0.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                    WaypointNode {
                        pos: [1.0, 0.0, 0.0],
                        dwell_ticks: 5,
                        speed_override: None,
                        action_tag: Some(action_tag),
                    },
                    WaypointNode {
                        pos: [2.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                ],
            });
            cat.register(WaypointRoute {
                id: route_loop,
                mode: RouteLoopMode::Loop,
                default_speed_mps: 12.0,
                nodes: vec![
                    WaypointNode {
                        pos: [0.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                    WaypointNode {
                        pos: [1.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                ],
            });
            cat.register(WaypointRoute {
                id: route_pp,
                mode: RouteLoopMode::PingPong,
                default_speed_mps: 12.0,
                nodes: vec![
                    WaypointNode {
                        pos: [0.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                    WaypointNode {
                        pos: [1.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                    WaypointNode {
                        pos: [2.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                ],
            });
        }

        let f_once = spawn_test_entity(&mut world, RouteFollower::new(route_once, [0.0, 0.0, 0.0]));
        let f_loop = spawn_test_entity(&mut world, RouteFollower::new(route_loop, [0.0, 0.0, 0.0]));
        let f_pp = spawn_test_entity(&mut world, RouteFollower::new(route_pp, [0.0, 0.0, 0.0]));

        let mut schedule = Schedule::default();
        schedule.add_systems((advance_clock, step_waypoint_routes_system).chain());

        // Tick 1 reaches node 0 at [0,0,0]. Next 10 ticks reach node 1 at [1,0,0].
        for _ in 0..11 {
            schedule.run(&mut world);
        }

        let e_once = world.resource::<StableEntityIndex>().get(f_once).unwrap();
        let st_once = world.get::<RouteFollower>(e_once).unwrap();
        assert_eq!(st_once.pos, [1.0, 0.0, 0.0]);
        assert_eq!(st_once.dwell_remaining, 5);
        assert!(!st_once.completed);

        let events = world.resource::<SimEventQueue<RouteEvent>>().as_slice();
        assert!(events.contains(&RouteEvent::NodeReached {
            entity: f_once,
            route_id: route_once,
            node_index: 1,
            action_tag: Some(action_tag),
        }));

        // Step 5 dwell ticks + 10 travel ticks to reach node 2 and complete Once route.
        for _ in 0..15 {
            schedule.run(&mut world);
        }
        let st_once = world.get::<RouteFollower>(e_once).unwrap();
        assert!(st_once.completed);
        assert_eq!(st_once.pos, [2.0, 0.0, 0.0]);

        // Verify PingPong reverses after node 2 and Loop cycles cleanly.
        let e_pp = world.resource::<StableEntityIndex>().get(f_pp).unwrap();
        let st_pp = world.get::<RouteFollower>(e_pp).unwrap();
        assert!(!st_pp.forward_dir);
        assert_eq!(st_pp.current_node, 1);

        let e_loop = world.resource::<StableEntityIndex>().get(f_loop).unwrap();
        let st_loop = world.get::<RouteFollower>(e_loop).unwrap();
        assert!(!st_loop.completed);
    }

    // ------------------------------------------------------------------------
    // 6. Serde Round-Trip & Bit-Exact Determinism
    // ------------------------------------------------------------------------

    fn run_full_determinism_scenario() -> u64 {
        let (mut world, wood_log, iron_axe, _, faction) = setup_world_with_items();
        let catalog = world.resource::<SimItemCatalog>().clone();

        let mut v_inv = SimInventory::new(8, 100.0);
        v_inv.add(wood_log, 10, &catalog).unwrap();
        v_inv.add(iron_axe, 1, &catalog).unwrap();
        v_inv
            .equip(EquipSlot::MainHand, iron_axe, &catalog)
            .unwrap();
        let victim = spawn_test_entity(&mut world, v_inv);
        let killer = spawn_test_entity(&mut world, SimInventory::new(8, 100.0));
        let corpse =
            spawn_lootable_corpse(&mut world, victim, Some(killer), Some(faction), 240, 30)
                .unwrap();

        let mut tree = HarvestableTree::new(7, 50.0, 1, wood_log, 4, 60);
        tree.fall_duration_ticks = 20;
        let tree_id = spawn_test_entity(&mut world, tree);

        let mount = spawn_test_entity(
            &mut world,
            MountSeats::new(
                MountKind::Aircraft,
                vec![
                    SeatDef {
                        local_offset: [0.0, 0.5, 1.0],
                        role: SeatRole::Driver,
                        exit_offset: [-2.0, 0.0, 0.0],
                    },
                    SeatDef {
                        local_offset: [0.0, 0.5, -1.0],
                        role: SeatRole::Passenger,
                        exit_offset: [2.0, 0.0, 0.0],
                    },
                ],
            ),
        );
        mount_entity(&mut world, killer, mount, Some(0)).unwrap();
        switch_seat(&mut world, killer, 1).unwrap();

        let platform = spawn_test_entity(
            &mut world,
            KinematicSurfaceMover::new(
                SurfaceMoverMode::Loop,
                vec![[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
                6.0,
                4,
            ),
        );
        let _srider = spawn_test_entity(
            &mut world,
            SurfaceRider {
                surface_entity: Some(platform),
                carried_pos: [0.0, 1.0, 0.0],
                carried_yaw: 0.0,
            },
        );

        let rid = RouteId(0);
        world
            .resource_mut::<WaypointRouteCatalog>()
            .register(WaypointRoute {
                id: rid,
                mode: RouteLoopMode::PingPong,
                default_speed_mps: 12.0,
                nodes: vec![
                    WaypointNode {
                        pos: [0.0, 0.0, 0.0],
                        dwell_ticks: 0,
                        speed_override: None,
                        action_tag: None,
                    },
                    WaypointNode {
                        pos: [1.2, 0.0, 0.0],
                        dwell_ticks: 3,
                        speed_override: None,
                        action_tag: None,
                    },
                ],
            });
        let _follower = spawn_test_entity(&mut world, RouteFollower::new(rid, [0.0, 0.0, 0.0]));

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                advance_clock,
                step_corpses_system,
                step_choppable_trees_system,
                step_surface_movers_system,
                step_waypoint_routes_system,
            )
                .chain(),
        );

        world
            .resource_mut::<SimEventQueue<ChopAttempt>>()
            .push(ChopAttempt {
                actor_id: killer,
                tree_entity: tree_id,
                tool_tier: 1,
                damage: 50.0,
                hit_dir: [1.0, 0.0, 0.0],
            });

        for tick in 0..90 {
            if tick == 5 {
                loot_from_corpse_in_world(&mut world, corpse, killer, wood_log, 5).unwrap();
            }
            schedule.run(&mut world);
        }

        compute_world_interaction_digest(&mut world)
    }

    #[test]
    fn bit_exact_determinism_and_serde_round_trip() {
        assert_eq!(
            run_full_determinism_scenario(),
            run_full_determinism_scenario()
        );

        let corpse = CorpseState {
            victim_id: StableSimId(1),
            killer_id: Some(StableSimId(2)),
            owner_faction: Some(TagId(3)),
            created_tick: 10,
            despawn_at_tick: 250,
            ragdoll_settled: true,
            looted_empty: false,
            loot_lock_ticks: 60,
        };
        let tree = HarvestableTree::new(9, 100.0, 2, ItemId(1), 5, 3600);
        let mount = MountSeats::new(
            MountKind::Watercraft,
            vec![SeatDef {
                local_offset: [0.0, 0.5, 0.0],
                role: SeatRole::Driver,
                exit_offset: [1.5, 0.0, 0.0],
            }],
        );
        let mover = KinematicSurfaceMover::new(
            SurfaceMoverMode::PingPong,
            vec![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            2.5,
            12,
        );
        let follower = RouteFollower::new(RouteId(4), [1.0, 2.0, 3.0]);

        let c_rt: CorpseState =
            serde_json::from_str(&serde_json::to_string(&corpse).unwrap()).unwrap();
        let t_rt: HarvestableTree =
            serde_json::from_str(&serde_json::to_string(&tree).unwrap()).unwrap();
        let m_rt: MountSeats =
            serde_json::from_str(&serde_json::to_string(&mount).unwrap()).unwrap();
        let mv_rt: KinematicSurfaceMover =
            serde_json::from_str(&serde_json::to_string(&mover).unwrap()).unwrap();
        let rf_rt: RouteFollower =
            serde_json::from_str(&serde_json::to_string(&follower).unwrap()).unwrap();

        assert_eq!(c_rt, corpse);
        assert_eq!(t_rt, tree);
        assert_eq!(m_rt, mount);
        assert_eq!(mv_rt, mover);
        assert_eq!(rf_rt, follower);
    }

    #[test]
    fn corpse_spawn_and_loot_skip_dirty_reinsert_and_preserve_digest() {
        use bevy_ecs::prelude::Changed;

        fn run_scenario(pre_dirty: bool) -> (u64, u32, usize) {
            let (mut world, wood_log, _, _, faction) = setup_world_with_items();
            let catalog = world.resource::<SimItemCatalog>().clone();
            let mut v_inv = SimInventory::new(8, 100.0);
            v_inv.add(wood_log, 10, &catalog).unwrap();
            let victim = spawn_test_entity(&mut world, v_inv);
            let looter = spawn_test_entity(&mut world, SimInventory::new(8, 100.0));
            let victim_ent = world.resource::<StableEntityIndex>().get(victim).unwrap();
            let looter_ent = world.resource::<StableEntityIndex>().get(looter).unwrap();

            if pre_dirty {
                world.entity_mut(victim_ent).insert(DirtyInventory);
                world.entity_mut(looter_ent).insert(DirtyInventory);
            }
            world.clear_trackers();

            let corpse =
                spawn_lootable_corpse(&mut world, victim, Some(looter), Some(faction), 240, 0)
                    .unwrap();
            let corpse_ent = world.resource::<StableEntityIndex>().get(corpse).unwrap();
            if pre_dirty {
                world.entity_mut(corpse_ent).insert(DirtyInventory);
            }
            world.clear_trackers();

            let looted =
                loot_from_corpse_in_world(&mut world, corpse, looter, wood_log, 4).unwrap();
            assert_eq!(looted, 4);
            assert!(world.entity(victim_ent).contains::<DirtyInventory>());
            assert!(world.entity(corpse_ent).contains::<DirtyInventory>());
            assert!(world.entity(looter_ent).contains::<DirtyInventory>());

            let mut changed_q = world.query_filtered::<Entity, Changed<DirtyInventory>>();
            let changed_count = changed_q.iter(&world).count();
            let looter_wood = world
                .get::<SimInventory>(looter_ent)
                .unwrap()
                .count(wood_log);
            (
                compute_world_interaction_digest(&mut world),
                looter_wood,
                changed_count,
            )
        }

        let (digest_clean, wood_clean, changed_clean) = run_scenario(false);
        let (digest_dirty, wood_dirty, changed_dirty) = run_scenario(true);

        assert_eq!(digest_clean, digest_dirty);
        assert_eq!(wood_clean, 4);
        assert_eq!(wood_dirty, 4);
        assert_eq!(changed_clean, 2);
        assert_eq!(changed_dirty, 0);

        // Also verify spawn_lootable_corpse skips re-inserting DirtyInventory on victim.
        let (mut world, wood_log, _, _, faction) = setup_world_with_items();
        let catalog = world.resource::<SimItemCatalog>().clone();
        let mut v_inv = SimInventory::new(8, 100.0);
        v_inv.add(wood_log, 2, &catalog).unwrap();
        let victim = spawn_test_entity(&mut world, v_inv);
        let victim_ent = world.resource::<StableEntityIndex>().get(victim).unwrap();
        world.entity_mut(victim_ent).insert(DirtyInventory);
        world.clear_trackers();
        let _corpse =
            spawn_lootable_corpse(&mut world, victim, None, Some(faction), 240, 0).unwrap();
        let mut changed_q = world.query_filtered::<Entity, Changed<DirtyInventory>>();
        assert_eq!(changed_q.iter(&world).count(), 0);
    }
}
