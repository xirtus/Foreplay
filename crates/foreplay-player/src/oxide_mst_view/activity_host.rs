// SPDX-License-Identifier: MPL-2.0
use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_player::oxide_mst::combat_ui::BuildCategory;
use oxide_mst::building::{BuildingSystem, PlacementQuery, resolve_buildable};
use oxide_mst::fishing::{CastState, FishingEvent, FishingWorld, cast_distance_from_charge};
use oxide_mst::ids::{PersistentActorId, WaterId};
use oxide_mst::production::ProductionWorld;
use oxide_mst::progression::{DatabankJournal, PlayerProgression};
use oxide_mst::replication::DeltaReplicationLog;

use super::{JigsawContainer, MstRegistry, NodeBinding, PlayerId, QualityTier, SurvivalHost};
use crate::oxide_mst_view::activity::{
    AnglingView, BuildIntent, BuildMaintenance, FishingIntent, SharedCatch,
};
use crate::oxide_mst_view::{OxideCollisionWorld, PlacedStructure};

const FISHING_REACH: f32 = 4.2;
const CATCH_DISPLAY_SECONDS: f32 = 12.0;
const BUILD_MAINTENANCE_REACH: f32 = 4.2;
const REPAIR_INTERVAL: f32 = 0.5;

#[derive(Debug, Default)]
pub(super) struct Activities {
    pub(super) structures: Vec<PlacedStructure>,
    pub(super) next_scene_node: usize,
    anglers: BTreeMap<PlayerId, AnglerTrack>,
    catches: BTreeMap<PlayerId, CatchTrack>,
    repair_ready: BTreeMap<PlayerId, f64>,
    time: f64,
    sequence: u64,
}

#[derive(Debug)]
struct AnglerTrack {
    node: usize,
    bobber: Option<Vec3>,
}

#[derive(Debug)]
struct CatchTrack {
    view: SharedCatch,
    water: WaterId,
    time: f64,
}

fn build_space(pos: Vec3) -> Vec3 {
    Vec3::new(pos.x, -pos.z, pos.y)
}

fn scene_space(pos: Vec3) -> Vec3 {
    Vec3::new(pos.x, pos.z, -pos.y)
}

impl SurvivalHost {
    pub(in crate::oxide_mst_view) fn place_build(
        &mut self,
        player: PlayerId,
        intent: BuildIntent,
        collider: &OxideCollisionWorld,
    ) -> Result<PlacedStructure, String> {
        if !intent.aim_yaw.is_finite() || !intent.aim_pitch.is_finite() {
            return Err("Invalid building aim".into());
        }
        let world = &mut self.server.world;
        let pos = world.player_pos(player).ok_or("Unknown builder")?;
        let row = intent.category.buildable_row();
        let id = world
            .registry()
            .buildable_id(row)
            .ok_or("Unknown building piece")?;
        let spec = resolve_buildable(world.registry(), id).map_err(|err| err.to_string())?;
        let yaw = intent.aim_yaw.rem_euclid(std::f32::consts::TAU);
        let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
        let pitch = intent.aim_pitch.clamp(-1.2, 1.2);
        let reach = (3.2 + pitch.max(0.0) * 1.8).clamp(2.0, 5.5);
        let target = pos + forward * reach;
        let surface =
            |point: Vec3| collider.ground_height_at(point.x, point.z, pos.y + 1.3, pos.y - 3.0);
        let ground = surface(target);
        let snap_height = match intent.category {
            BuildCategory::FloorCeiling | BuildCategory::Roof => pos.y + 1.5,
            _ => ground.unwrap_or(pos.y),
        };
        let snap = world
            .find_best_snap_socket(row, build_space(target.with_y(snap_height)), 2.1)
            .map_err(|err| err.to_string())?
            .filter(|snap| scene_space(snap.world_pos).distance(pos) <= 6.1);
        let rotation = i32::from(intent.quarter_turns % 4);
        let query = if let Some(snap) = snap {
            let mut query = PlacementQuery::snapped(snap.parent_id, snap.socket_index);
            if spec.can_rotate_while_snapped && spec.rotation_step_deg > 0.0 {
                query.snapped_rotation_steps =
                    (90.0 * rotation as f32 / spec.rotation_step_deg).round() as i32;
            }
            query
        } else {
            if spec.snap_only {
                return Err(format!(
                    "Aim {} at a compatible timber socket",
                    intent.category.label()
                ));
            }
            let ground = ground
                .filter(|y| *y >= collider.water_level_y + 0.04)
                .ok_or("Aim at dry, reachable ground")?;
            let anchor = target.with_y(ground);
            if self
                .activities
                .structures
                .iter()
                .any(|piece| piece.pos.distance(anchor) < 1.0)
            {
                return Err("That building space is occupied".into());
            }
            let mut query = PlacementQuery::at(build_space(anchor));
            query.yaw_deg = yaw.to_degrees() + 90.0 * rotation as f32;
            let east = surface(target + Vec3::X * 0.5);
            let west = surface(target - Vec3::X * 0.5);
            let north = surface(target - Vec3::Z * 0.5);
            let south = surface(target + Vec3::Z * 0.5);
            if let (Some(e), Some(w), Some(n), Some(s)) = (east, west, north, south) {
                let normal = Vec3::new(w - e, 1.0, n - s).normalize();
                query.surface_angle_deg = Some(normal.y.acos().to_degrees());
                query.surface_normal = Some(build_space(normal));
            }
            query
        };

        // The MST direct-placement path bypasses the ghost's resource feed.
        // Stage charges for those rows and apply them only after placement commits.
        let paid_bag = if spec.uses_direct_placement && !spec.build_costs.is_empty() {
            let mut bag = world
                .player_inventory(player)
                .ok_or("Missing builder inventory")?
                .clone();
            for cost in spec.build_costs {
                if cost.amount > 0 {
                    bag.remove_item_qty(cost.item, cost.amount).map_err(|_| {
                        format!("{} requires more materials", intent.category.label())
                    })?;
                }
            }
            Some(bag)
        } else {
            None
        };
        let actor = world
            .place_and_build(player, row, query)
            .map_err(|err| err.to_string())?;
        if let Some(bag) = paid_bag {
            let entity = world.player_entity(player).ok_or("Missing builder")?;
            world.ecs.entity_mut(entity).insert(bag);
        }
        let build = world
            .building()
            .get(actor)
            .ok_or("Missing committed building piece")?;
        let piece = PlacedStructure {
            id: actor,
            category: intent.category,
            pos: scene_space(build.pos),
            yaw: build.yaw_deg.to_radians(),
            scene_node: matches!(
                intent.category,
                BuildCategory::Workbench | BuildCategory::Campfire
            )
            .then_some(self.activities.next_scene_node),
        };
        if let Some(index) = piece.scene_node {
            let binding = match piece.category {
                BuildCategory::Campfire => NodeBinding::Campfire,
                _ => NodeBinding::Station,
            };
            self.nodes.insert(index, (piece.pos, binding));
            self.activities.next_scene_node += 1;
        }
        self.activities.structures.push(piece);
        Ok(piece)
    }

    pub(in crate::oxide_mst_view) fn maintain_build(
        &mut self,
        player: PlayerId,
        action: BuildMaintenance,
    ) -> Result<(String, Vec<PersistentActorId>), String> {
        let id = match action {
            BuildMaintenance::Repair(id)
            | BuildMaintenance::Demolish(id)
            | BuildMaintenance::Upgrade(id) => id,
        };
        let piece = self
            .activities
            .structures
            .iter()
            .find(|piece| piece.id == id)
            .copied()
            .ok_or("That building piece is no longer present")?;
        let world = &self.server.world;
        let player_pos = world.player_pos(player).ok_or("Unknown builder")?;
        if world
            .player_vitals(player)
            .is_none_or(|vitals| vitals.dead || vitals.downed)
        {
            return Err("Stand up before maintaining a building piece".into());
        }
        if player_pos.distance(piece.pos) > BUILD_MAINTENANCE_REACH {
            return Err("Move closer to the building piece".into());
        }
        let build = world
            .building()
            .get(id)
            .filter(|build| !build.destructed && !build.is_ghost)
            .ok_or("That building piece is no longer present")?;
        if build.owner != player
            || !world
                .building()
                .is_player_authorized_to_build(player, build.pos)
        {
            return Err("Only the owner can maintain this building piece".into());
        }

        match action {
            BuildMaintenance::Repair(_) => self
                .repair_build(player, piece)
                .map(|notice| (notice, Vec::new())),
            BuildMaintenance::Demolish(_) => self.demolish_build(player, piece),
            BuildMaintenance::Upgrade(_) => {
                let (target, _) = world
                    .building()
                    .upgrade_cost(world.registry(), id)
                    .map_err(|err| err.to_string())?;
                let spec =
                    resolve_buildable(world.registry(), target).map_err(|err| err.to_string())?;
                let name = spec.row_name.replace('_', " ");
                // The current upgrade targets are stone modules. Committing one
                // with the timber mesh would misrepresent both material and collision.
                Err(format!(
                    "{name} needs a matching replacement mesh before it can be built"
                ))
            }
        }
    }

    fn repair_build(&mut self, player: PlayerId, piece: PlacedStructure) -> Result<String, String> {
        let time = self.activities.time;
        self.activities
            .repair_ready
            .retain(|_, ready| *ready > time);
        if self
            .activities
            .repair_ready
            .get(&player)
            .is_some_and(|&ready| ready > self.activities.time)
        {
            return Err("Wait for the hammer to recover".into());
        }
        let world = &mut self.server.world;
        let entity = world.player_entity(player).ok_or("Unknown builder")?;
        let result = world
            .ecs
            .resource_scope::<MstRegistry, _>(|ecs, registry| {
                let hammer = registry
                    .item_id("Hammer")
                    .and_then(|id| registry.item(id))
                    .ok_or("Hammer is not available")?;
                let mut bag = ecs
                    .get::<JigsawContainer>(entity)
                    .ok_or("Missing backpack")?
                    .clone();
                let uid = bag
                    .placements
                    .iter()
                    .find(|item| item.instance.item == hammer.id && item.instance.durability > 0.0)
                    .map(|item| item.instance.uid)
                    .ok_or("Craft a hammer to repair a building piece")?;
                if hammer.has_use_decay {
                    bag.consume_durability(uid, hammer.decay_per_use, &registry)
                        .map_err(|err| err.to_string())?;
                }
                let result = ecs
                    .resource_mut::<BuildingSystem>()
                    .apply_hammer_repair(&registry, piece.id, REPAIR_INTERVAL)
                    .map_err(|err| err.to_string())?;
                if result.hp_restored > 0.0 {
                    ecs.entity_mut(entity).insert(bag);
                    let _ = ecs
                        .resource_mut::<DeltaReplicationLog>()
                        .set_hp(piece.id, result.hp);
                }
                Ok::<_, String>(result)
            })?;
        if result.hp_restored == 0.0 {
            return Ok(format!(
                "{} is already at full health",
                piece.category.label()
            ));
        }
        self.activities
            .repair_ready
            .insert(player, self.activities.time + f64::from(REPAIR_INTERVAL));
        Ok(format!(
            "Repaired {} to {:.0}/{:.0} HP",
            piece.category.label(),
            result.hp,
            result.max_hp
        ))
    }

    fn demolish_build(
        &mut self,
        player: PlayerId,
        piece: PlacedStructure,
    ) -> Result<(String, Vec<PersistentActorId>), String> {
        let world = &mut self.server.world;
        let entity = world.player_entity(player).ok_or("Unknown builder")?;
        // Stage the exact native destruction and refund. A full pack, work in
        // progress or a foreign dependent must leave every piece untouched.
        let live = world.building();
        let mut staged = live.clone();
        let refunds = staged
            .demolish_authorized(world.registry(), piece.id, player)
            .map_err(|err| err.to_string())?;
        let mut removed = Vec::new();
        let mut damaged = Vec::new();
        for before in live.iter().filter(|build| !build.destructed) {
            let Some(after) = staged.get(before.id) else {
                continue;
            };
            if before.hp == after.hp && !after.destructed {
                continue;
            }
            if before.owner != player {
                return Err("Another player's piece depends on this structure".into());
            }
            if after.destructed {
                removed.push(before.id);
            } else {
                damaged.push((before.id, after.hp));
            }
        }
        let removed_nodes: Vec<_> = self
            .activities
            .structures
            .iter()
            .filter(|structure| removed.contains(&structure.id))
            .filter_map(|structure| structure.scene_node)
            .collect();
        let stations: Vec<_> = self
            .stations
            .iter()
            .filter(|((_, node), _)| node.is_some_and(|node| removed_nodes.contains(&node)))
            .map(|(&key, &id)| (key, id))
            .collect();
        if stations.iter().any(|(_, id)| {
            world
                .production()
                .station(*id)
                .is_some_and(|station| !station.queue.is_empty())
        }) {
            return Err("Finish crafting before demolishing this structure".into());
        }
        let mut bag = world
            .player_inventory(player)
            .ok_or("Missing backpack")?
            .clone();
        for refund in &refunds {
            bag.add_item_auto(
                refund.item,
                refund.amount,
                QualityTier::Bronze,
                world.registry(),
            )
            .map_err(|_| "Make room in your pack for the recovered materials")?;
        }
        let recovered = super::item_quantities(world.registry(), &refunds);
        world.ecs.insert_resource(staged);
        world.ecs.entity_mut(entity).insert(bag);
        {
            let mut delta = world.ecs.resource_mut::<DeltaReplicationLog>();
            for &id in &removed {
                delta.remove_entity(id);
            }
            for (id, hp) in damaged {
                let _ = delta.set_hp(id, hp);
            }
            for &(_, station) in &stations {
                delta.remove_entity(station);
            }
        }
        for (key, id) in stations {
            self.stations.remove(&key);
            world
                .ecs
                .resource_mut::<ProductionWorld>()
                .stations
                .remove(&id);
        }
        for node in removed_nodes {
            self.nodes.remove(&node);
        }
        self.activities
            .structures
            .retain(|structure| !removed.contains(&structure.id));
        let notice = if refunds.is_empty() {
            format!("Demolished {}", piece.category.label())
        } else {
            format!(
                "Demolished {} and recovered {recovered}",
                piece.category.label()
            )
        };
        Ok((notice, removed))
    }

    pub(in crate::oxide_mst_view) fn fish(
        &mut self,
        player: PlayerId,
        intent: FishingIntent,
        collider: Option<&OxideCollisionWorld>,
    ) -> Result<String, String> {
        match intent {
            FishingIntent::Start { node } => {
                self.store_catch(player);
                if self
                    .activities
                    .catches
                    .get(&player)
                    .is_some_and(|track| !track.view.stored)
                {
                    return Err("Make room in your pack to collect the previous catch".into());
                }
                self.fishing_site(player, node)?;
                self.server
                    .world
                    .ecs
                    .resource_mut::<FishingWorld>()
                    .start_cast_charge(player)
                    .map_err(|err| err.to_string())?;
                self.activities
                    .anglers
                    .insert(player, AnglerTrack { node, bobber: None });
                Ok(String::new())
            }
            FishingIntent::Release { aim_yaw } => {
                if !aim_yaw.is_finite() {
                    return Err("Invalid cast aim".into());
                }
                let collider = collider.ok_or("No fishing water in this scene")?;
                let node = self
                    .activities
                    .anglers
                    .get(&player)
                    .ok_or("Ready your line first")?
                    .node;
                let (origin, site) = self.fishing_site(player, node)?;
                let CastState::Charging { charge, .. } =
                    *self.server.world.fishing().angler_state(player)
                else {
                    return Err("Charge the cast first".into());
                };
                let forward = Vec3::new(-aim_yaw.sin(), 0.0, -aim_yaw.cos());
                let target = origin + forward * cast_distance_from_charge(charge);
                let Some(surface) = collider
                    .heightfield
                    .sample_height(target.x, target.z)
                    .and_then(|_| crate::oxide_mst_view::water::locomotion_water(collider, target))
                    .filter(|surface| surface.depth > 0.12)
                else {
                    self.cancel_angling(player);
                    return Err("Cast away from the bank into deeper water".into());
                };
                let origin = origin.with_y(surface.surface_height + 0.04);
                let landing = target.with_y(surface.surface_height + 0.04);
                let mut fishing = self.server.world.ecs.resource_mut::<FishingWorld>();
                let water = fishing.spot(site).ok_or("Missing fishing school")?.water;
                fishing
                    .release_cast(player, origin, forward)
                    .map_err(|err| err.to_string())?;
                fishing
                    .land_bobber_in_water(player, water, Some(site))
                    .map_err(|err| err.to_string())?;
                if let Some(track) = self.activities.anglers.get_mut(&player) {
                    track.bobber = Some(landing);
                }
                Ok(String::new())
            }
            FishingIntent::Reel(reeling) => {
                if matches!(
                    self.server.world.fishing().angler_state(player),
                    CastState::HookedMinigame(_)
                ) {
                    self.server
                        .world
                        .ecs
                        .resource_mut::<FishingWorld>()
                        .set_reeling(player, reeling)
                        .map_err(|err| err.to_string())?;
                }
                Ok(String::new())
            }
            FishingIntent::Cancel => {
                self.cancel_angling(player);
                Ok(String::new())
            }
        }
    }

    fn fishing_site(&self, player: PlayerId, node: usize) -> Result<(Vec3, u32), String> {
        let &(pos, NodeBinding::Fishing(site)) =
            self.nodes.get(&node).ok_or("Unknown fishing spot")?
        else {
            return Err("Find a fishing spot at the pier".into());
        };
        let player_pos = self
            .server
            .world
            .player_pos(player)
            .ok_or("Unknown angler")?;
        if player_pos.distance(pos) > FISHING_REACH {
            return Err("Move closer to the fishing spot".into());
        }
        Ok((player_pos, site))
    }

    pub(super) fn cancel_angling(&mut self, player: PlayerId) {
        self.server
            .world
            .ecs
            .resource_mut::<FishingWorld>()
            .cancel_fishing(player);
        self.activities.anglers.remove(&player);
    }

    pub(super) fn tick_activities(&mut self, dt: f32) {
        self.activities.time += f64::from(dt);
        let events = self
            .server
            .world
            .ecs
            .resource_mut::<FishingWorld>()
            .drain_events();
        for event in events {
            if let FishingEvent::FishCaught { player, caught } = event
                && let Some(track) = self.activities.anglers.get(&player)
                && let Some((_, NodeBinding::Fishing(site))) = self.nodes.get(&track.node)
                && let Some(spot) = self.server.world.fishing().spot(*site)
            {
                self.activities.sequence += 1;
                let name = self
                    .server
                    .world
                    .registry()
                    .fish(caught.fish)
                    .map_or_else(|| "Fish".into(), |fish| fish.name.clone());
                let angler_name = self
                    .server
                    .world
                    .ecs
                    .resource::<super::PlayerManager>()
                    .players
                    .get(&player)
                    .map_or_else(|| "Traveler".into(), |record| record.name.clone());
                self.activities.catches.insert(
                    player,
                    CatchTrack {
                        view: SharedCatch {
                            player,
                            sequence: self.activities.sequence,
                            angler_name,
                            name,
                            fish: caught,
                            stored: false,
                        },
                        water: spot.water,
                        time: self.activities.time,
                    },
                );
                self.store_catch(player);
            }
        }
        let finished: Vec<_> = self
            .activities
            .anglers
            .iter()
            .filter_map(|(&id, track)| {
                (matches!(
                    self.server.world.fishing().angler_state(id),
                    CastState::Idle
                ) || self.fishing_site(id, track.node).is_err())
                .then_some(id)
            })
            .collect();
        for id in finished {
            self.cancel_angling(id);
        }
        self.activities.catches.retain(|_, record| {
            !record.view.stored
                || self.activities.time - record.time <= f64::from(CATCH_DISPLAY_SECONDS)
        });
    }

    fn store_catch(&mut self, player: PlayerId) {
        let Some(record) = self
            .activities
            .catches
            .get_mut(&player)
            .filter(|record| !record.view.stored)
        else {
            return;
        };
        let world = &mut self.server.world;
        let Some(entity) = world.player_entity(player) else {
            return;
        };
        let fish = &record.view.fish;
        let time = self.activities.time;
        record.view.stored = world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
            if fish.item.is_valid() {
                let Some(mut bag) = ecs.get_mut::<JigsawContainer>(entity) else {
                    return false;
                };
                let mut candidate = bag.clone();
                if candidate
                    .add_item_auto(fish.item, 1, fish.quality, &registry)
                    .is_err()
                {
                    return false;
                }
                *bag = candidate;
            }
            if let Some(mut journal) = ecs.get_mut::<DatabankJournal>(entity) {
                journal.discover_fish(fish.fish, time);
                journal.discover_item(fish.item, time);
                journal.discover_water_biome(record.water, &registry, time);
            }
            if let Some(skill) = registry.skill_id("Fishing")
                && let Some(mut progress) = ecs.get_mut::<PlayerProgression>(entity)
            {
                let _ = progress.add_xp(skill, 15.0 * fish.quality_multiplier, &registry);
            }
            true
        });
    }

    pub(super) fn angling_views(&self) -> Vec<AnglingView> {
        self.activities
            .anglers
            .iter()
            .map(|(&player, track)| AnglingView {
                player,
                state: self.server.world.fishing().angler_state(player).clone(),
                bobber: track.bobber,
            })
            .collect()
    }

    pub(super) fn shared_catches(&self) -> Vec<SharedCatch> {
        self.activities
            .catches
            .values()
            .filter(|record| self.activities.time - record.time <= f64::from(CATCH_DISPLAY_SECONDS))
            .map(|record| record.view.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant(host: &mut SurvivalHost, player: PlayerId, row: &str, amount: u32) {
        let world = &mut host.server.world;
        let entity = world.player_entity(player).unwrap();
        world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
            let item = registry.item_id(row).unwrap();
            ecs.get_mut::<JigsawContainer>(entity)
                .unwrap()
                .add_item_auto(item, amount, QualityTier::Bronze, &registry)
                .unwrap();
        });
    }

    fn place(
        host: &mut SurvivalHost,
        player: PlayerId,
        category: BuildCategory,
        query: PlacementQuery,
    ) -> PersistentActorId {
        let world = &mut host.server.world;
        let id = world
            .place_and_build(player, category.buildable_row(), query)
            .unwrap();
        let build = world.building().get(id).unwrap();
        host.activities.structures.push(PlacedStructure {
            id,
            category,
            pos: scene_space(build.pos),
            yaw: build.yaw_deg.to_radians(),
            scene_node: None,
        });
        id
    }

    fn scene() -> (SurvivalHost, PlayerId, PlayerId, PersistentActorId) {
        let mut host = SurvivalHost::new().unwrap();
        let owner = host.connect("Mason").unwrap();
        let guest = host.connect("Visitor").unwrap();
        host.move_player(owner, Vec3::X * 2.0, 0.0).unwrap();
        host.move_player(guest, Vec3::X, 0.0).unwrap();
        grant(&mut host, owner, "Wooden_Plank", 5);
        let id = place(
            &mut host,
            owner,
            BuildCategory::Foundation,
            PlacementQuery::at(Vec3::ZERO),
        );
        (host, owner, guest, id)
    }

    #[test]
    fn oxide_mst_build_maintenance_repairs_then_refunds_once_only_to_owner() {
        let (mut host, owner, guest, id) = scene();
        assert!(
            host.maintain_build(guest, BuildMaintenance::Repair(id))
                .unwrap_err()
                .contains("owner")
        );
        assert!(
            host.maintain_build(guest, BuildMaintenance::Demolish(id))
                .unwrap_err()
                .contains("owner")
        );
        assert!(
            host.maintain_build(guest, BuildMaintenance::Upgrade(id))
                .unwrap_err()
                .contains("owner")
        );
        assert!(
            host.maintain_build(owner, BuildMaintenance::Upgrade(id))
                .unwrap_err()
                .contains("matching replacement")
        );
        let hp = {
            let world = &mut host.server.world;
            world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
                ecs.resource_mut::<BuildingSystem>()
                    .apply_damage(&registry, id, 42.0)
                    .unwrap()
                    .remaining_hp
            })
        };
        assert!(
            host.maintain_build(owner, BuildMaintenance::Repair(id))
                .unwrap_err()
                .contains("hammer")
        );
        grant(&mut host, owner, "Hammer", 1);
        let (_, removed) = host
            .maintain_build(owner, BuildMaintenance::Repair(id))
            .unwrap();
        assert!(removed.is_empty());
        assert_eq!(host.server.world.building().get(id).unwrap().hp, hp + 10.0);
        assert!(
            host.maintain_build(owner, BuildMaintenance::Repair(id))
                .unwrap_err()
                .contains("recover")
        );

        let world = &host.server.world;
        let mut staged = world.building().clone();
        let refunds = staged
            .demolish_authorized(world.registry(), id, owner)
            .unwrap();
        assert!(!refunds.is_empty());
        let before = world.player_inventory(owner).unwrap().clone();
        let (_, removed) = host
            .maintain_build(owner, BuildMaintenance::Demolish(id))
            .unwrap();
        assert_eq!(removed, [id]);
        assert!(host.structures().is_empty());
        assert!(host.server.world.building().get(id).unwrap().destructed);
        let refunded = host.server.world.player_inventory(owner).unwrap().clone();
        for refund in refunds {
            assert_eq!(
                refunded.count_item(refund.item),
                before.count_item(refund.item) + refund.amount
            );
        }
        assert!(
            host.maintain_build(owner, BuildMaintenance::Demolish(id))
                .is_err()
        );
        assert_eq!(
            host.server.world.player_inventory(owner).unwrap(),
            &refunded
        );
    }

    #[test]
    fn oxide_mst_build_maintenance_rejects_foreign_dependents() {
        let (mut host, owner, guest, id) = scene();
        grant(&mut host, guest, "Wooden_Plank", 3);
        let socket = host
            .server
            .world
            .find_best_snap_socket(
                BuildCategory::Wall.buildable_row(),
                Vec3::new(0.0, 1.5, 0.875),
                0.6,
            )
            .unwrap()
            .unwrap();
        assert_eq!(socket.parent_id, id);
        let wall = place(
            &mut host,
            guest,
            BuildCategory::Wall,
            PlacementQuery::snapped(id, socket.socket_index),
        );
        let original_hp = host.server.world.building().get(wall).unwrap().hp;
        assert!(
            host.maintain_build(owner, BuildMaintenance::Demolish(id))
                .unwrap_err()
                .contains("depends on")
        );
        assert!(!host.server.world.building().get(id).unwrap().destructed);
        assert_eq!(
            host.server.world.building().get(wall).unwrap().hp,
            original_hp
        );
    }

    #[test]
    fn oxide_mst_build_maintenance_keeps_structure_when_refund_does_not_fit() {
        let (mut host, owner, _, id) = scene();
        let world = &mut host.server.world;
        let entity = world.player_entity(owner).unwrap();
        world.ecs.entity_mut(entity).insert(JigsawContainer {
            width: 1,
            height: 1,
            ..JigsawContainer::default()
        });
        grant(&mut host, owner, "Potato_Seed", 1);
        let bag = host.server.world.player_inventory(owner).unwrap().clone();
        assert!(
            host.maintain_build(owner, BuildMaintenance::Demolish(id))
                .unwrap_err()
                .contains("Make room")
        );
        assert!(!host.server.world.building().get(id).unwrap().destructed);
        assert_eq!(host.structures()[0].id, id);
        assert_eq!(host.server.world.player_inventory(owner).unwrap(), &bag);
    }
}
