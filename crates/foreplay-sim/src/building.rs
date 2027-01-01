//! Headless pure-math building snap & placement solver atop `foreplay_rpg::building_survival::BuildGridGraph`.

use std::collections::HashMap;

use bevy_ecs::prelude::{Commands, Component, Entity, Has, Local, Query, Res, ResMut, Resource};
use bevy_math::Vec3;
pub use foreplay_rpg::building_survival::{
    BuildGridGraph, BuildMaterial, BuildPieceKind, BuildPiecePlacement, BuildingSurvivalError,
    CardinalDir, CollapseReport, GridCoord, SnapSlot,
};
use serde::{Deserialize, Serialize};

use crate::SimError;
use crate::crafting::CraftingQueue;
use crate::events::{BuildCmd, SimEventQueue, SimOutcome};
use crate::ids::{BlueprintId, StableEntityIndex, StableIdAllocator, StableSimId, StringInterner};
use crate::inventory::{DirtyInventory, SimInventory, SimItemCatalog};

/// Headless terrain / obstacle query surface for slope, height, and AABB overlap checks.
pub trait SnapSurface: Send + Sync + std::fmt::Debug {
    /// Returns terrain elevation at `(x, z)`.
    fn sample_height(&self, x: f32, z: f32) -> f32;
    /// Returns terrain slope in degrees at `(x, z)`.
    fn sample_slope_deg(&self, x: f32, z: f32) -> f32;
    /// Returns `true` if a candidate bounding box overlaps an existing obstacle.
    fn has_overlap(&self, pos: Vec3, half_extents: Vec3) -> bool;
}

/// Infinite flat plane snap surface with zero slope and no obstacles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlatSnapSurface {
    pub height: f32,
}

impl SnapSurface for FlatSnapSurface {
    fn sample_height(&self, _x: f32, _z: f32) -> f32 {
        self.height
    }

    fn sample_slope_deg(&self, _x: f32, _z: f32) -> f32 {
        0.0
    }

    fn has_overlap(&self, _pos: Vec3, _half_extents: Vec3) -> bool {
        false
    }
}

/// Configurable headless test/simulation surface with uniform slope and AABB obstacles.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoxObstacleSnapSurface {
    pub height: f32,
    pub slope_deg: f32,
    /// List of `(center, half_extents)` AABB obstacles.
    pub obstacles: Vec<(Vec3, Vec3)>,
}

impl SnapSurface for BoxObstacleSnapSurface {
    fn sample_height(&self, _x: f32, _z: f32) -> f32 {
        self.height
    }

    fn sample_slope_deg(&self, _x: f32, _z: f32) -> f32 {
        self.slope_deg
    }

    fn has_overlap(&self, pos: Vec3, half_extents: Vec3) -> bool {
        self.obstacles.iter().any(|&(center, ext)| {
            (pos.x - center.x).abs() < (half_extents.x + ext.x)
                && (pos.y - center.y).abs() < (half_extents.y + ext.y)
                && (pos.z - center.z).abs() < (half_extents.z + ext.z)
        })
    }
}

/// Resource configuring building snap dimensions, slope tolerance, and headless query surface.
#[derive(Resource, Debug)]
pub struct BuildingSnapConfig {
    pub max_slope_deg: f32,
    pub cell_size: f32,
    pub story_height: f32,
    pub surface: Box<dyn SnapSurface>,
}

impl Default for BuildingSnapConfig {
    fn default() -> Self {
        Self {
            max_slope_deg: 35.0,
            cell_size: 4.0,
            story_height: 3.0,
            surface: Box::new(FlatSnapSurface { height: 0.0 }),
        }
    }
}

/// ECS component attached to each placed modular structure entity.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacedStructure {
    pub piece_id: u64,
    pub blueprint: BlueprintId,
    pub kind: BuildPieceKind,
    pub material: BuildMaterial,
    pub slot: SnapSlot,
    pub facing: CardinalDir,
}

/// Snaps a world-space position to the nearest discrete [`GridCoord`].
#[must_use]
pub fn snap_world_to_grid(pos: Vec3, cell_size: f32, story_height: f32) -> GridCoord {
    let cs = cell_size.max(0.001);
    let sh = story_height.max(0.001);
    GridCoord::new(
        (pos.x / cs).round() as i32,
        (pos.y / sh).round() as i32,
        (pos.z / cs).round() as i32,
    )
}

/// Converts a discrete [`GridCoord`] back to its canonical world-space cell center.
#[must_use]
pub fn grid_to_world(coord: GridCoord, cell_size: f32, story_height: f32) -> Vec3 {
    Vec3::new(
        (coord.x as f32) * cell_size,
        (coord.y as f32) * story_height,
        (coord.z as f32) * cell_size,
    )
}

/// Performs deterministic 4-way 90-degree rotation on a [`CardinalDir`].
#[must_use]
pub const fn rotate_facing(facing: CardinalDir, clockwise: bool) -> CardinalDir {
    if clockwise {
        facing.rotate_cw()
    } else {
        facing.rotate_ccw()
    }
}

/// Returns conservative AABB half-extents for overlap checks of a modular piece kind.
#[must_use]
pub fn piece_half_extents(kind: BuildPieceKind, cell_size: f32, story_height: f32) -> Vec3 {
    let half_c = cell_size * 0.45;
    let half_h = story_height * 0.45;
    match kind {
        BuildPieceKind::Foundation | BuildPieceKind::FloorCeiling | BuildPieceKind::Roof => {
            Vec3::new(half_c, 0.25, half_c)
        }
        BuildPieceKind::Wall => Vec3::new(half_c, half_h, 0.2),
        BuildPieceKind::Pillar => Vec3::new(0.25, half_h, 0.25),
        BuildPieceKind::Stairs => Vec3::new(half_c, half_h, half_c),
    }
}

fn find_inv_entity(
    stable: StableSimId,
    index: &StableEntityIndex,
    inventories: &Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) -> Option<Entity> {
    if let Some(e) = index.get(stable)
        && inventories.contains(e)
    {
        return Some(e);
    }
    inventories
        .iter()
        .find(|(_, id, _, _)| **id == stable)
        .map(|(e, _, _, _)| e)
}

/// Reusable self-healing `piece_id -> Entity` index eliminating `O(C * S)` ECS scans on
/// building rotations and multi-piece cascade collapses.
#[derive(Debug, Default)]
pub struct BuildingPieceIndexCache {
    by_piece_id: HashMap<u64, Entity>,
}

fn rebuild_piece_cache(
    cache: &mut BuildingPieceIndexCache,
    structures: &Query<(
        Entity,
        &StableSimId,
        &mut PlacedStructure,
        Option<&CraftingQueue>,
    )>,
) {
    cache.by_piece_id.clear();
    let (lower, _) = structures.iter().size_hint();
    if cache.by_piece_id.capacity() < lower {
        cache.by_piece_id.reserve(lower - cache.by_piece_id.len());
    }
    for (entity, _, placed, _) in structures.iter() {
        cache.by_piece_id.insert(placed.piece_id, entity);
    }
}

fn resolve_piece_entity(
    piece_id: u64,
    cache: &mut BuildingPieceIndexCache,
    rebuilt_this_tick: &mut bool,
    structures: &Query<(
        Entity,
        &StableSimId,
        &mut PlacedStructure,
        Option<&CraftingQueue>,
    )>,
) -> Option<Entity> {
    if let Some(&entity) = cache.by_piece_id.get(&piece_id)
        && structures
            .get(entity)
            .is_ok_and(|(_, _, p, _)| p.piece_id == piece_id)
    {
        return Some(entity);
    }
    if !*rebuilt_this_tick {
        rebuild_piece_cache(cache, structures);
        *rebuilt_this_tick = true;
        if let Some(&entity) = cache.by_piece_id.get(&piece_id)
            && structures
                .get(entity)
                .is_ok_and(|(_, _, p, _)| p.piece_id == piece_id)
        {
            return Some(entity);
        }
    }
    None
}

/// `SimPhase::Building` system: validates slope/overlap/stability and applies [`BuildCmd`]s.
#[allow(clippy::too_many_arguments)]
pub fn process_building_commands(
    mut commands: Commands,
    mut cmd_queue: ResMut<SimEventQueue<BuildCmd>>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
    mut graph: ResMut<BuildGridGraph>,
    mut allocator: ResMut<StableIdAllocator>,
    mut index: ResMut<StableEntityIndex>,
    snap_config: Res<BuildingSnapConfig>,
    interner: Res<StringInterner>,
    item_catalog: Res<SimItemCatalog>,
    mut piece_cache: Local<BuildingPieceIndexCache>,
    mut structures: Query<(
        Entity,
        &StableSimId,
        &mut PlacedStructure,
        Option<&CraftingQueue>,
    )>,
    mut inventories: Query<(Entity, &StableSimId, &mut SimInventory, Has<DirtyInventory>)>,
) {
    if cmd_queue.is_empty() {
        return;
    }

    let mut rebuilt_this_tick = false;
    let mut to_despawn: Vec<(u64, Entity, StableSimId)> = Vec::new();

    for cmd in cmd_queue.drain() {
        match cmd {
            BuildCmd::Place {
                actor: _,
                blueprint,
                kind,
                material,
                slot,
                facing,
                is_grounded,
                world_pos,
            } => {
                let slope = snap_config
                    .surface
                    .sample_slope_deg(world_pos.x, world_pos.z);
                if slope > snap_config.max_slope_deg {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::SlopeTooSteep {
                            slope_deg: slope,
                            max_slope_deg: snap_config.max_slope_deg,
                        },
                    });
                    continue;
                }
                let half_ext =
                    piece_half_extents(kind, snap_config.cell_size, snap_config.story_height);
                if snap_config.surface.has_overlap(world_pos, half_ext) {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::PlacementOverlap,
                    });
                    continue;
                }

                let placement =
                    BuildPiecePlacement::new(kind, material, slot, is_grounded).with_facing(facing);
                match graph.place_piece(placement) {
                    Ok(piece_id) => {
                        let stable_id = allocator.alloc();
                        let entity = commands
                            .spawn((
                                stable_id,
                                PlacedStructure {
                                    piece_id,
                                    blueprint,
                                    kind,
                                    material,
                                    slot,
                                    facing,
                                },
                            ))
                            .id();
                        index.register(stable_id, entity);
                        piece_cache.by_piece_id.insert(piece_id, entity);
                        outcomes.push(SimOutcome::StructurePlaced {
                            piece_id,
                            entity: stable_id,
                            slot,
                            facing,
                        });
                    }
                    Err(err) => {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::Building(err.to_string()),
                        });
                    }
                }
            }
            BuildCmd::Rotate {
                piece_id,
                clockwise,
            } => {
                let Some(existing) = graph.piece(piece_id) else {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::UnknownStructure(piece_id),
                    });
                    continue;
                };
                let new_facing = rotate_facing(existing.facing, clockwise);
                if let Err(err) = graph.rotate_piece(piece_id, new_facing) {
                    outcomes.push(SimOutcome::CommandRejected {
                        error: SimError::Building(err.to_string()),
                    });
                    continue;
                }
                if let Some(entity) = resolve_piece_entity(
                    piece_id,
                    &mut piece_cache,
                    &mut rebuilt_this_tick,
                    &structures,
                ) && let Ok((_, _, mut placed, _)) = structures.get_mut(entity)
                {
                    placed.facing = new_facing;
                }
                outcomes.push(SimOutcome::StructureRotated {
                    piece_id,
                    facing: new_facing,
                });
            }
            BuildCmd::Dismantle { actor, piece_id } => {
                let mut preview_graph = graph.clone();
                match preview_graph.destroy_piece(piece_id) {
                    Ok(report) => {
                        // Refuse dismantle if the target or any cascade-collapsed piece is a live
                        // crafting station or non-empty container. Resolve each collapsed piece
                        // in O(1) via `piece_cache` (self-healing once per batch on cache miss)
                        // and stash `(piece_id, entity, stable_id)` to avoid a second lookup pass.
                        to_despawn.clear();
                        let mut live_blocked = None;
                        for collapsed in &report.collapsed_pieces {
                            if let Some(struct_entity) = resolve_piece_entity(
                                collapsed.id,
                                &mut piece_cache,
                                &mut rebuilt_this_tick,
                                &structures,
                            ) && let Ok((_, &stable_id, _, queue_opt)) =
                                structures.get(struct_entity)
                            {
                                let has_active_queue = queue_opt.is_some_and(|q| !q.is_empty());
                                let has_stored_items = inventories.get(struct_entity).is_ok_and(
                                    |(_, _, inv, _)| {
                                        !inv.slots.is_empty() || !inv.equipped.is_empty()
                                    },
                                );
                                if has_active_queue || has_stored_items {
                                    live_blocked = Some(collapsed.id);
                                    break;
                                }
                                to_despawn.push((collapsed.id, struct_entity, stable_id));
                            }
                        }
                        if let Some(blocked_id) = live_blocked {
                            outcomes.push(SimOutcome::CommandRejected {
                                error: SimError::Building(format!(
                                    "cannot dismantle piece {piece_id}: live station or container {blocked_id} has active jobs or stored items"
                                )),
                            });
                            continue;
                        }

                        // Atomically verify all salvage fits in actor inventory before mutating graph.
                        let actor_entity_opt = find_inv_entity(actor, &index, &inventories);
                        let mut staged_inv = None;
                        if let Some(actor_entity) = actor_entity_opt
                            && let Ok((_, _, inv, _)) = inventories.get(actor_entity)
                        {
                            let mut staged = inv.clone();
                            let mut salvage_err = None;
                            for stack in &report.total_salvage {
                                if let Some(raw_id) = interner.get(&stack.item_id)
                                    && let Err(error) = staged.add(
                                        crate::ids::ItemId(raw_id),
                                        stack.quantity,
                                        &item_catalog,
                                    )
                                {
                                    salvage_err = Some(error);
                                    break;
                                }
                            }
                            if let Some(error) = salvage_err {
                                outcomes.push(SimOutcome::CommandRejected { error });
                                continue;
                            }
                            staged_inv = Some(staged);
                        }

                        *graph = preview_graph;
                        let collapsed_count = report.collapsed_pieces.len();
                        for (pid, entity, stable_id) in to_despawn.drain(..) {
                            piece_cache.by_piece_id.remove(&pid);
                            index.unregister(stable_id);
                            commands.entity(entity).despawn();
                        }
                        if let (Some(actor_entity), Some(staged)) = (actor_entity_opt, staged_inv)
                            && let Ok((_, _, mut inv, is_dirty)) = inventories.get_mut(actor_entity)
                            && *inv != staged
                        {
                            *inv = staged;
                            if !is_dirty {
                                commands.entity(actor_entity).insert(DirtyInventory);
                            }
                        }
                        outcomes.push(SimOutcome::StructureDismantled {
                            piece_id,
                            collapsed_count,
                        });
                    }
                    Err(err) => {
                        outcomes.push(SimOutcome::CommandRejected {
                            error: SimError::Building(err.to_string()),
                        });
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::SimItemDef;
    use crate::{SimConfig, SimWorld};

    #[test]
    fn building_snap_rotation_slope_overlap_and_dismantle_reclaim() {
        let mut world = SimWorld::new(SimConfig::default());
        let (wood, bp) = {
            let mut interner = world.world_mut().resource_mut::<StringInterner>();
            (
                interner.intern_item("wood_plank"),
                interner.intern_blueprint("wood_foundation"),
            )
        };
        world
            .world_mut()
            .resource_mut::<SimItemCatalog>()
            .register(SimItemDef {
                id: wood,
                max_stack: 100,
                weight: 0.5,
                equip_slot: None,
            });
        let player = world.spawn_sim_entity(SimInventory::new(16, 200.0));

        // Place grounded foundation at (0, 0, 0)
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Wood,
            slot: SnapSlot::floor(0, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::ZERO,
        });
        world.step_tick();
        let piece_id = match world.outcomes().first() {
            Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
            other => panic!("expected StructurePlaced, got {other:?}"),
        };

        // Rotate 90 degrees CW: North -> East
        world.push_build_cmd(BuildCmd::Rotate {
            piece_id,
            clockwise: true,
        });
        world.step_tick();
        assert_eq!(
            world
                .world()
                .resource::<BuildGridGraph>()
                .piece(piece_id)
                .unwrap()
                .facing,
            CardinalDir::East
        );

        // Configure steep slope and obstacle -> must reject both
        world
            .world_mut()
            .resource_mut::<BuildingSnapConfig>()
            .surface = Box::new(BoxObstacleSnapSurface {
            height: 0.0,
            slope_deg: 50.0,
            obstacles: vec![(Vec3::new(4.0, 0.0, 0.0), Vec3::splat(1.0))],
        });
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Wood,
            slot: SnapSlot::floor(1, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::new(4.0, 0.0, 0.0),
        });
        world.step_tick();
        assert!(matches!(
            world.outcomes().first(),
            Some(SimOutcome::CommandRejected {
                error: SimError::SlopeTooSteep { .. }
            })
        ));

        // Lower slope below limit, keep obstacle -> must reject with PlacementOverlap
        world
            .world_mut()
            .resource_mut::<BuildingSnapConfig>()
            .surface = Box::new(BoxObstacleSnapSurface {
            height: 0.0,
            slope_deg: 10.0,
            obstacles: vec![(Vec3::new(4.0, 0.0, 0.0), Vec3::splat(1.0))],
        });
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Wood,
            slot: SnapSlot::floor(1, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::new(4.0, 0.0, 0.0),
        });
        world.step_tick();
        assert!(matches!(
            world.outcomes().first(),
            Some(SimOutcome::CommandRejected {
                error: SimError::PlacementOverlap
            })
        ));

        // Dismantle foundation -> reclaims 50% salvage (3 wood_plank) into player inventory
        world.push_build_cmd(BuildCmd::Dismantle {
            actor: player,
            piece_id,
        });
        world.step_tick();
        assert_eq!(world.world().resource::<BuildGridGraph>().piece_count(), 0);
        let player_ent = world.entity_of(player).unwrap();
        assert_eq!(
            world
                .world()
                .get::<SimInventory>(player_ent)
                .unwrap()
                .count(wood),
            3
        );
    }

    #[test]
    fn dismantle_skips_dirty_reinsert_and_preserves_digest() {
        use bevy_ecs::prelude::Changed;

        fn run_scenario(pre_dirty: bool) -> (u64, u32, usize) {
            let mut world = SimWorld::new(SimConfig::default());
            let (wood, bp) = {
                let mut interner = world.world_mut().resource_mut::<StringInterner>();
                (
                    interner.intern_item("wood_plank"),
                    interner.intern_blueprint("wood_foundation"),
                )
            };
            world
                .world_mut()
                .resource_mut::<SimItemCatalog>()
                .register(SimItemDef {
                    id: wood,
                    max_stack: 100,
                    weight: 0.5,
                    equip_slot: None,
                });
            let player = world.spawn_sim_entity(SimInventory::new(16, 200.0));
            let player_ent = world.entity_of(player).unwrap();

            world.push_build_cmd(BuildCmd::Place {
                actor: player,
                blueprint: bp,
                kind: BuildPieceKind::Foundation,
                material: BuildMaterial::Wood,
                slot: SnapSlot::floor(0, 0, 0),
                facing: CardinalDir::North,
                is_grounded: true,
                world_pos: Vec3::ZERO,
            });
            world.step_tick();
            let piece_id = match world.outcomes().first() {
                Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
                other => panic!("expected StructurePlaced, got {other:?}"),
            };

            if pre_dirty {
                world
                    .world_mut()
                    .entity_mut(player_ent)
                    .insert(DirtyInventory);
            }
            world.world_mut().clear_trackers();

            world.push_build_cmd(BuildCmd::Dismantle {
                actor: player,
                piece_id,
            });
            world.step_tick();
            assert!(
                world
                    .world()
                    .entity(player_ent)
                    .contains::<DirtyInventory>()
            );

            let mut changed_q = world
                .world_mut()
                .query_filtered::<Entity, Changed<DirtyInventory>>();
            let changed_count = changed_q.iter(world.world()).count();
            let wood_count = world
                .world()
                .get::<SimInventory>(player_ent)
                .unwrap()
                .count(wood);
            (world.digest(), wood_count, changed_count)
        }

        let (digest_clean, wood_clean, changed_clean) = run_scenario(false);
        let (digest_dirty, wood_dirty, changed_dirty) = run_scenario(true);

        assert_eq!(digest_clean, digest_dirty);
        assert_eq!(wood_clean, 3);
        assert_eq!(wood_dirty, 3);
        assert_eq!(changed_clean, 1);
        assert_eq!(changed_dirty, 0);
    }

    #[test]
    fn multi_piece_collapse_index_parity_live_block_and_fallback() {
        let mut world = SimWorld::new(SimConfig::default());
        let (metal, bp) = {
            let mut interner = world.world_mut().resource_mut::<StringInterner>();
            (
                interner.intern_item("metal_ingot"),
                interner.intern_blueprint("metal_piece"),
            )
        };
        world
            .world_mut()
            .resource_mut::<SimItemCatalog>()
            .register(SimItemDef {
                id: metal,
                max_stack: 100_000,
                weight: 0.01,
                equip_slot: None,
            });
        let player = world.spawn_sim_entity(SimInventory::new(64, 100_000.0));

        // 1. Place grounded foundation + 20-piece supported structure via BuildCmd::Place.
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Metal,
            slot: SnapSlot::floor(0, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::ZERO,
        });
        world.step_tick();
        let root_id = match world.outcomes().first() {
            Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
            other => panic!("expected root StructurePlaced, got {other:?}"),
        };

        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Pillar,
            material: BuildMaterial::Metal,
            slot: SnapSlot::CenterPillar(GridCoord::new(0, 0, 0)),
            facing: CardinalDir::North,
            is_grounded: false,
            world_pos: Vec3::ZERO,
        });
        world.step_tick();

        let mut leaf_entity = None;
        for r in 0i32..=2 {
            for dx in -r..=r {
                for dz in -r..=r {
                    if dx.abs() + dz.abs() != r {
                        continue;
                    }
                    world.push_build_cmd(BuildCmd::Place {
                        actor: player,
                        blueprint: bp,
                        kind: BuildPieceKind::FloorCeiling,
                        material: BuildMaterial::Metal,
                        slot: SnapSlot::floor(dx, 1, dz),
                        facing: CardinalDir::North,
                        is_grounded: false,
                        world_pos: Vec3::new(dx as f32 * 4.0, 3.0, dz as f32 * 4.0),
                    });
                }
            }
            world.step_tick();
            if let Some(SimOutcome::StructurePlaced { entity, .. }) = world.outcomes().last() {
                leaf_entity = world.entity_of(*entity);
            }
        }
        let expected_pieces = world.world().resource::<BuildGridGraph>().piece_count();
        assert_eq!(expected_pieces, 15);

        // 2. Attach a non-empty inventory to a cascade leaf -> dismantle of root MUST reject atomically!
        let leaf_ent = leaf_entity.expect("leaf entity present");
        let mut container_inv = SimInventory::new(4, 100.0);
        container_inv
            .add(metal, 5, world.world().resource::<SimItemCatalog>())
            .unwrap();
        world
            .world_mut()
            .entity_mut(leaf_ent)
            .insert(container_inv);

        world.push_build_cmd(BuildCmd::Dismantle {
            actor: player,
            piece_id: root_id,
        });
        world.step_tick();
        assert!(matches!(
            world.outcomes().first(),
            Some(SimOutcome::CommandRejected {
                error: SimError::Building(_)
            })
        ));
        assert_eq!(
            world.world().resource::<BuildGridGraph>().piece_count(),
            expected_pieces,
            "blocked dismantle must not mutate BuildGridGraph"
        );

        // 3. Rotate root piece via index cache -> ECS PlacedStructure.facing matches graph.
        world.push_build_cmd(BuildCmd::Rotate {
            piece_id: root_id,
            clockwise: true,
        });
        world.step_tick();
        let root_facing = world
            .world_mut()
            .query::<&PlacedStructure>()
            .iter(world.world())
            .find(|p| p.piece_id == root_id)
            .expect("root PlacedStructure exists")
            .facing;
        assert_eq!(root_facing, CardinalDir::East);

        // 4. Empty the leaf container, then dismantle root -> all 15 pieces collapse & despawn!
        world
            .world_mut()
            .entity_mut(leaf_ent)
            .get_mut::<SimInventory>()
            .unwrap()
            .slots
            .clear();
        world.push_build_cmd(BuildCmd::Dismantle {
            actor: player,
            piece_id: root_id,
        });
        world.step_tick();
        assert!(matches!(
            world.outcomes().first(),
            Some(SimOutcome::StructureDismantled {
                piece_id,
                collapsed_count: 15
            }) if *piece_id == root_id
        ));
        assert_eq!(world.world().resource::<BuildGridGraph>().piece_count(), 0);
        assert_eq!(
            world
                .world_mut()
                .query::<&PlacedStructure>()
                .iter(world.world())
                .count(),
            0
        );

        // 5. Self-healing cache fallback: manually place in graph & spawn PlacedStructure outside BuildCmd::Place.
        let manual_pid = world
            .world_mut()
            .resource_mut::<BuildGridGraph>()
            .place_piece(BuildPiecePlacement::new(
                BuildPieceKind::Foundation,
                BuildMaterial::Metal,
                SnapSlot::floor(5, 0, 5),
                true,
            ))
            .unwrap();
        let manual_sid = world.spawn_sim_entity(PlacedStructure {
            piece_id: manual_pid,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Metal,
            slot: SnapSlot::floor(5, 0, 5),
            facing: CardinalDir::North,
        });
        world.push_build_cmd(BuildCmd::Dismantle {
            actor: player,
            piece_id: manual_pid,
        });
        world.step_tick();
        assert!(matches!(
            world.outcomes().first(),
            Some(SimOutcome::StructureDismantled {
                piece_id,
                collapsed_count: 1
            }) if *piece_id == manual_pid
        ));
        assert!(world.entity_of(manual_sid).is_none());
        assert_eq!(
            world
                .world_mut()
                .query::<&PlacedStructure>()
                .iter(world.world())
                .count(),
            0
        );
    }

    #[test]
    #[ignore = "manual release perf benchmark for Wave 12 building 500-piece collapse"]
    fn bench_w12_building_500_piece_collapse() {
        use std::hint::black_box;
        use std::time::Instant;

        fn build_500_piece_world() -> (SimWorld, StableSimId, u64) {
            let mut world = SimWorld::new(SimConfig::default());
            let (metal, bp) = {
                let mut interner = world.world_mut().resource_mut::<StringInterner>();
                (
                    interner.intern_item("metal_ingot"),
                    interner.intern_blueprint("metal_piece"),
                )
            };
            world
                .world_mut()
                .resource_mut::<SimItemCatalog>()
                .register(SimItemDef {
                    id: metal,
                    max_stack: 100_000,
                    weight: 0.01,
                    equip_slot: None,
                });
            let player = world.spawn_sim_entity(SimInventory::new(64, 100_000.0));

            // Grounded root foundation at (0, 0, 0).
            world.push_build_cmd(BuildCmd::Place {
                actor: player,
                blueprint: bp,
                kind: BuildPieceKind::Foundation,
                material: BuildMaterial::Metal,
                slot: SnapSlot::floor(0, 0, 0),
                facing: CardinalDir::North,
                is_grounded: true,
                world_pos: Vec3::ZERO,
            });
            world.step_tick();
            let root_id = match world.outcomes().first() {
                Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
                other => panic!("expected root StructurePlaced, got {other:?}"),
            };

            // Build a 499-piece canopy supported strictly through (0, 0, 0):
            // Center pillars y=0..=4 (5 pieces) + horizontal FloorCeiling diamond at each y=1..=5
            // within Manhattan radius 6 (1 + 4*(1+2+3+4+5+6) = 85 per story -> 5*85 = 425) + walls on y=1..=2.
            let mut placed = 1usize;
            for y in 0..=4 {
                if placed >= 500 {
                    break;
                }
                world.push_build_cmd(BuildCmd::Place {
                    actor: player,
                    blueprint: bp,
                    kind: BuildPieceKind::Pillar,
                    material: BuildMaterial::Metal,
                    slot: SnapSlot::CenterPillar(GridCoord::new(0, y, 0)),
                    facing: CardinalDir::North,
                    is_grounded: false,
                    world_pos: Vec3::new(0.0, y as f32 * 3.0, 0.0),
                });
                placed += 1;
            }
            world.step_tick();

            // Place concentric rings of FloorCeilings on stories y=1..=5 (all supported via center pillar at (0,y-1,0)).
            for y in 1i32..=5 {
                let max_r: i32 = 10 - y; // Metal loses 0.08/hop, so total hops (y + r) <= 10 => stability >= 0.20 > 0.05!
                for r in 0i32..=max_r {
                    for dx in -r..=r {
                        for dz in -r..=r {
                            if dx.abs() + dz.abs() != r {
                                continue;
                            }
                            if placed >= 500 {
                                break;
                            }
                            world.push_build_cmd(BuildCmd::Place {
                                actor: player,
                                blueprint: bp,
                                kind: BuildPieceKind::FloorCeiling,
                                material: BuildMaterial::Metal,
                                slot: SnapSlot::floor(dx, y, dz),
                                facing: CardinalDir::North,
                                is_grounded: false,
                                world_pos: Vec3::new(dx as f32 * 4.0, y as f32 * 3.0, dz as f32 * 4.0),
                            });
                            placed += 1;
                        }
                    }
                    world.step_tick();
                }
            }

            let count = world.world().resource::<BuildGridGraph>().piece_count();
            assert_eq!(count, 500, "expected 500 placed pieces, got {count}");
            (world, player, root_id)
        }

        let iters = 20usize;
        let mut worlds: Vec<(SimWorld, StableSimId, u64)> =
            (0..iters).map(|_| build_500_piece_world()).collect();

        let mut last_digest = 0u64;
        let t0 = Instant::now();
        for (w, player, root_id) in &mut worlds {
            w.push_build_cmd(BuildCmd::Dismantle {
                actor: *player,
                piece_id: *root_id,
            });
            w.step_tick();
            black_box(w.outcomes());
        }
        let elapsed = t0.elapsed();
        for (w, _, root_id) in &mut worlds {
            assert_eq!(w.world().resource::<BuildGridGraph>().piece_count(), 0);
            assert!(matches!(
                w.outcomes().first(),
                Some(SimOutcome::StructureDismantled {
                    piece_id,
                    collapsed_count: 500
                }) if *piece_id == *root_id
            ));
            last_digest = w.digest();
        }
        let us_per_collapse = elapsed.as_secs_f64() * 1e6 / iters as f64;
        println!(
            "[W12_BUILDING_BENCH] pieces=500 iters={iters} avg={us_per_collapse:9.2} us/collapse digest=0x{last_digest:016x}"
        );
    }
}
