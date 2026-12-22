// SPDX-License-Identifier: MPL-2.0

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::OnceLock;

use bevy_math::Vec3;
use foreplay_core::causal_field::ResponseEnv;
use foreplay_player::oxide_mst::combat_ui::FarmUiAction;
use foreplay_player::oxide_mst::weapons::{OxideAmmoKind, OxideWeaponKind};
use oxide_mst::data::ItemQty;
use oxide_mst::farming::{FarmPlot, FarmingWorld, PlotSize};
use oxide_mst::harvesting::{
    BerryColor, FoliagePickupKind, HarvestingWorld, IsmInstanceKey, OreKind, RespawnPreset,
};
use oxide_mst::inventory::{
    EquipmentLoadout, EquipmentSlot, ItemInstance, JigsawContainer, grant_mst_startkit,
};
use oxide_mst::multiplayer::PlayerManager;
use oxide_mst::progression::DatabankJournal;
use oxide_mst::vitals::{HitBone, PlayerVitals};
use oxide_mst::world::WorldHarvestingCatalog;
use oxide_mst::{
    MstRegistry, MstServer, MstWorld, PersistentActorId, PlayerId, QualityTier, SimTick,
};
use serde::{Deserialize, Serialize};

use super::activity::{AnglingView, BagCell, SharedCatch};
use super::{CreatureArchetype, ISLAND_POIS, InteractNode, InteractNodeKind, PlacedStructure};

#[path = "activity_host.rs"]
mod activity_host;
#[path = "host_save.rs"]
pub(super) mod host_save;

pub(super) const HUNTING_BLADE_ROW: &str = "Basic_Iron_Dagger";

pub(super) const RECIPES: &[(&str, &str)] = &[
    ("Campfire", "Handcraft"),
    ("Torch", "Handcraft"),
    ("Wooden_Plank", "Workbench"),
    ("Basic_Wooden_Sword", "Workbench"),
    ("Bed_Single_Wooden", "Workbench"),
    ("Cooked_Fish", "Campfire"),
    ("Cooked_Meat", "Campfire"),
    ("Hammer", "Handcraft"),
    ("Wooden_Bow", "Handcraft"),
    ("Wooden_Arrow", "Handcraft"),
    ("Stone_Arrow", "Handcraft"),
    ("9mm_ammo", "Workbench"),
    ("762_39mm_ammo", "Workbench"),
    ("Buckshot_Ammo", "Workbench"),
    ("Iron_Arrow", "Workbench"),
    ("Steel_Arrow", "Workbench"),
    ("Basic_Iron_Dagger", "Forge"),
    ("Pistol_Basic", "Forge"),
    ("Rifle_Basic", "Forge"),
    ("Shotgun_Basic", "Forge"),
    ("Iron_Ingot", "Smelter"),
    ("Steel_Ingot", "Smelter"),
    ("Gunpowder", "Mortar & Pestle"),
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct PlayerSnapshot {
    pub inventory: HashMap<String, u32>,
    pub bag: JigsawContainer,
    pub angling: Vec<AnglingView>,
    pub catches: Vec<SharedCatch>,
    pub nearby_plots: Vec<(usize, FarmPlot)>,
    pub health: f32,
    pub max_health: f32,
    pub stamina: f32,
    pub max_stamina: f32,
    pub hunger: f32,
    pub thirst: f32,
    pub depleted_nodes: Vec<usize>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum NodeBinding {
    Tree(IsmInstanceKey),
    Ore(PersistentActorId),
    Berry(PersistentActorId),
    Foliage(PersistentActorId),
    Station,
    Forge,
    Smelter,
    MortarAndPestle,
    Campfire,
    Chest,
    Farm(u32),
    Fishing(u32),
}

impl NodeBinding {
    fn crafting_station(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::Station => Some(("Workbench", "Workbench")),
            Self::Campfire => Some(("Campfire", "Campfire")),
            Self::Forge => Some(("Forge", "Forge")),
            Self::Smelter => Some(("Smelter", "Smelter")),
            Self::MortarAndPestle => Some(("Mortar & Pestle", "MortarAndPestle")),
            _ => None,
        }
    }
}

pub(super) fn weapon_rows(kind: OxideWeaponKind) -> &'static [&'static str] {
    match kind {
        OxideWeaponKind::Pistol => &["Pistol", "Pistol_Basic"],
        OxideWeaponKind::Rifle => &["Rifle_Basic", "AK_47"],
        OxideWeaponKind::Shotgun => &["Shotgun", "Shotgun_Basic"],
        OxideWeaponKind::Bow => &["Wooden_Bow", "Legend_Bow"],
    }
}

fn ammo_rows(ammo: OxideAmmoKind) -> &'static [&'static str] {
    match ammo {
        OxideAmmoKind::NineMm => &["9mm_ammo"],
        OxideAmmoKind::SevenSixTwo => &["762_39mm_ammo"],
        OxideAmmoKind::Buckshot => &["Buckshot_Ammo"],
        OxideAmmoKind::Arrow => &["Wooden_Arrow", "Stone_Arrow", "Iron_Arrow", "Steel_Arrow"],
    }
}

#[derive(Debug)]
pub(super) struct SurvivalHost {
    server: MstServer,
    nodes: HashMap<usize, (Vec3, NodeBinding)>,
    chests: HashMap<usize, JigsawContainer>,
    stations: HashMap<(PlayerId, Option<usize>), PersistentActorId>,
    elapsed: f32,
    activities: activity_host::Activities,
    combat_loot: HashMap<PlayerId, Vec<CreatureArchetype>>,
    combat_magazines: HashMap<PlayerId, [u32; 4]>,
    traveler_ids: HashMap<String, PlayerId>,
    parked_vitals: HashMap<PlayerId, PlayerVitals>,
}

impl SurvivalHost {
    pub(super) fn new() -> Result<Self, String> {
        Ok(Self {
            server: MstServer::host_survival_island(42).map_err(|err| err.to_string())?,
            nodes: HashMap::new(),
            chests: HashMap::new(),
            stations: HashMap::new(),
            elapsed: 0.0,
            activities: activity_host::Activities::default(),
            combat_loot: HashMap::new(),
            combat_magazines: HashMap::new(),
            traveler_ids: HashMap::new(),
            parked_vitals: HashMap::new(),
        })
    }

    pub(super) fn connect(&mut self, name: &str) -> Result<PlayerId, String> {
        let registry = self.server.world.registry();
        let mut bag = JigsawContainer::player_backpack_6x6();
        grant_mst_startkit(&mut bag, registry).map_err(|err| err.to_string())?;
        // Keep healing and building supplies. Players can cook meals at camp, so
        // leave the prepared ration out of the starter pack to make room for loot.
        if let Some(ration) = registry.item_id("Cooked_Meat") {
            let quantity = bag.count_item(ration);
            if quantity > 0 {
                bag.remove_item_qty(ration, quantity)
                    .map_err(|error| error.to_string())?;
            }
        }
        let starter = OxideWeaponKind::Pistol;
        let rounds = starter.spec().mag_capacity;
        let reserve = starter.ammo_kind().default_reserve();
        for (row, quantity) in [
            (HUNTING_BLADE_ROW, 1),
            ("Pistol", 1),
            ("9mm_ammo", rounds + reserve),
        ] {
            let item = registry
                .item_id(row)
                .ok_or_else(|| format!("Missing starter item {row}"))?;
            bag.add_item_auto(item, quantity, QualityTier::Bronze, registry)
                .map_err(|err| err.to_string())?;
        }
        let ammo = registry
            .item_id("9mm_ammo")
            .ok_or("Missing starter ammunition")?;
        bag.remove_item_qty(ammo, rounds)
            .map_err(|err| err.to_string())?;

        // Pack large items first, leaving contiguous room for campfire crafting and loot.
        let mut placements = std::mem::take(&mut bag.placements);
        placements.sort_by_key(|placement| {
            let (width, height) = placement.footprint(registry);
            Reverse(u16::from(width) * u16::from(height))
        });
        for placement in placements {
            let item = placement.instance;
            let (x, y, rotated) = bag
                .find_fit(item.item, registry)
                .ok_or("Starter supplies do not fit")?;
            bag.place_at(x, y, rotated, item, registry)
                .map_err(|error| error.to_string())?;
        }

        // Keep the basic harvesting tools in the native equipment loadout so their
        // footprints do not crowd out the supplies and base-building materials.
        let mut equipment = EquipmentLoadout::default();
        for (slot, row) in [
            (EquipmentSlot::PrimaryWeapon, "Stone_Hatchet"),
            (EquipmentSlot::Tool, "Stone_Pickaxe"),
        ] {
            let item = registry
                .item_id(row)
                .ok_or_else(|| format!("Missing starter item {row}"))?;
            // The backpack's allocator scans bag placements only. Reserve IDs for worn gear.
            let uid = (1_u64 << 48) + ((slot.index() as u64) << 32);
            let instance = ItemInstance::new(uid, item, 1, registry);
            equipment
                .equip(slot, instance, registry)
                .map_err(|err| err.to_string())?;
        }

        let player = self
            .server
            .connect_client(name)
            .map(|client| client.player_id)
            .map_err(|err| err.to_string())?;
        let world = &mut self.server.world;
        let entity = world.player_entity(player).ok_or("Missing new traveler")?;
        let now = world.current_tick().as_secs_f64();
        if let Some(mut journal) = world.ecs.get_mut::<DatabankJournal>(entity) {
            for item in bag
                .placements
                .iter()
                .map(|placement| &placement.instance)
                .chain(equipment.slots.iter().flatten())
            {
                journal.discover_item(item.item, now);
            }
        }
        world.ecs.entity_mut(entity).insert((bag, equipment));
        self.set_combat_magazine(player, starter, rounds);
        Ok(player)
    }

    pub(super) fn disconnect(&mut self, player: PlayerId) -> Result<(), String> {
        self.cancel_angling(player);
        self.server
            .world
            .ecs
            .resource_mut::<PlayerManager>()
            .disconnect_player(player)
            .map_err(|err| err.to_string())?;
        self.park_saved_traveler(player);
        Ok(())
    }

    pub(super) fn move_player(
        &mut self,
        player: PlayerId,
        position: Vec3,
        yaw: f32,
    ) -> Result<(), String> {
        if !position.is_finite() || !yaw.is_finite() {
            return Err("Invalid player transform".into());
        }
        self.server
            .world
            .move_player(player, position, yaw.to_degrees())
            .map_err(|err| err.to_string())
    }

    pub(super) fn delta_since(
        &mut self,
        player: PlayerId,
        baseline: SimTick,
    ) -> oxide_mst::replication::DeltaSnapshot {
        self.server.poll_client_delta_since(player, baseline)
    }

    pub(super) fn tick(&mut self, dt: f32) {
        self.elapsed += dt.clamp(0.0, 0.25);
        while self.elapsed >= SimTick::FIXED_DT {
            self.server.tick_fixed();
            self.tick_activities(SimTick::FIXED_DT);
            self.elapsed -= SimTick::FIXED_DT;
        }
        if !self.combat_loot.is_empty() {
            let owners: Vec<_> = self.combat_loot.keys().copied().collect();
            for id in owners {
                self.claim_combat_loot(id);
            }
        }
    }

    pub(super) fn road_weather(&self, elevation_m: f32) -> ResponseEnv {
        use oxide_mst::weather::STORM_WATERING_RATE;

        let weather = self.server.world.weather();
        ResponseEnv {
            ambient_temp_c: weather.ambient_temperature_c(elevation_m),
            // The host publishes relative rain intensity in crop units. A
            // dimensionless ratio drives the response model without minting water.
            precip_rate: (weather.rain_watering_rate() / STORM_WATERING_RATE).clamp(0.0, 1.0),
            ..ResponseEnv::default()
        }
    }

    #[cfg(test)]
    pub(super) fn set_test_weather(&mut self, kind: oxide_mst::weather::WeatherKind) {
        self.server
            .world
            .ecs
            .resource_mut::<oxide_mst::weather::WeatherAndTimeWorld>()
            .set_weather_override(kind);
    }

    pub(super) fn combat_position(&self, id: PlayerId) -> Option<Vec3> {
        self.server.world.player_pos(id)
    }

    pub(super) fn combat_is_alive(&self, id: PlayerId) -> bool {
        self.server
            .world
            .player_vitals(id)
            .is_some_and(|vitals| !vitals.downed && !vitals.dead && vitals.health > 0.0)
    }

    pub(super) fn combat_try_spend_stamina(&mut self, id: PlayerId, amount: f32) -> bool {
        let world = &mut self.server.world;
        world
            .player_entity(id)
            .and_then(|entity| world.ecs.get_mut::<PlayerVitals>(entity))
            .is_some_and(|mut vitals| !vitals.downed && vitals.spend_stamina(amount))
    }

    pub(super) fn combat_has_item(&self, id: PlayerId, row: &str) -> bool {
        let world = &self.server.world;
        let Some(item) = world.registry().item_id(row) else {
            return false;
        };
        world
            .player_inventory(id)
            .is_some_and(|bag| bag.count_item(item) > 0)
            || world
                .player_entity(id)
                .and_then(|entity| world.ecs.get::<EquipmentLoadout>(entity))
                .is_some_and(|gear| {
                    gear.slots
                        .iter()
                        .flatten()
                        .any(|slot| slot.item == item && slot.quantity > 0)
                })
    }

    pub(super) fn combat_has_weapon(&self, id: PlayerId, kind: OxideWeaponKind) -> bool {
        weapon_rows(kind)
            .iter()
            .any(|row| self.combat_has_item(id, row))
    }

    pub(super) fn combat_ammo(&self, id: PlayerId, ammo: OxideAmmoKind) -> u32 {
        let world = &self.server.world;
        let Some(bag) = world.player_inventory(id) else {
            return 0;
        };
        ammo_rows(ammo)
            .iter()
            .filter_map(|row| world.registry().item_id(row))
            .map(|item| bag.count_item(item))
            .sum()
    }

    pub(super) fn take_combat_ammo(
        &mut self,
        id: PlayerId,
        ammo: OxideAmmoKind,
        requested: u32,
    ) -> u32 {
        let world = &mut self.server.world;
        let Some(entity) = world.player_entity(id) else {
            return 0;
        };
        world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
            let Some(mut bag) = ecs.get_mut::<JigsawContainer>(entity) else {
                return 0;
            };
            let mut remaining = requested;
            for item in ammo_rows(ammo)
                .iter()
                .filter_map(|row| registry.item_id(row))
            {
                let count = remaining.min(bag.count_item(item));
                if count > 0 && bag.remove_item_qty(item, count).is_ok() {
                    remaining -= count;
                }
                if remaining == 0 {
                    break;
                }
            }
            requested - remaining
        })
    }

    pub(super) fn combat_magazine(&self, id: PlayerId, weapon: OxideWeaponKind) -> u32 {
        self.combat_magazines
            .get(&id)
            .map_or(0, |mags| mags[weapon.index()])
    }

    pub(super) fn set_combat_magazine(
        &mut self,
        id: PlayerId,
        weapon: OxideWeaponKind,
        rounds: u32,
    ) {
        self.combat_magazines.entry(id).or_default()[weapon.index()] =
            rounds.min(weapon.spec().mag_capacity);
    }

    pub(super) fn combat_respawn(&mut self, id: PlayerId) -> bool {
        if self.combat_is_alive(id) {
            return false;
        }
        let world = &mut self.server.world;
        let Some(entity) = world.player_entity(id) else {
            return false;
        };
        let spawn = &ISLAND_POIS[1];
        if world
            .move_player(id, spawn.pos, spawn.yaw.to_degrees())
            .is_err()
        {
            return false;
        }
        let Some(mut vitals) = world.ecs.get_mut::<PlayerVitals>(entity) else {
            return false;
        };
        vitals.health = vitals.max_health;
        vitals.stamina = vitals.max_stamina;
        vitals.downed_health = vitals.downed_max_health;
        vitals.revive_progress_s = 0.0;
        vitals.shield = vitals.max_shield;
        vitals.oxygen = vitals.max_oxygen;
        vitals.downed = false;
        vitals.dead = false;
        vitals.submerged = false;
        vitals.status_effects = Default::default();
        true
    }

    pub(super) fn combat_reward(&mut self, id: PlayerId, archetype: CreatureArchetype) {
        self.combat_loot.entry(id).or_default().push(archetype);
        self.claim_combat_loot(id);
    }

    pub(super) fn pack_combat_reward(
        bag: &JigsawContainer,
        archetype: CreatureArchetype,
        registry: &MstRegistry,
    ) -> Option<JigsawContainer> {
        let quality = if archetype == CreatureArchetype::Khaimera {
            QualityTier::Silver
        } else {
            QualityTier::Bronze
        };
        let quantity = if archetype == CreatureArchetype::Khaimera {
            3
        } else {
            1
        };
        // A meat stack can occupy the only two-by-two opening that accepts
        // the hide. Retry the other order against the original bag.
        [["Raw_Meat", "Hide"], ["Hide", "Raw_Meat"]]
            .into_iter()
            .find_map(|rows| {
                let mut next = bag.clone();
                rows.into_iter()
                    .all(|row| {
                        registry.item_id(row).is_some_and(|item| {
                            next.add_item_auto(item, quantity, quality, registry)
                                .is_ok()
                        })
                    })
                    .then_some(next)
            })
    }

    fn claim_combat_loot(&mut self, id: PlayerId) {
        let Some(rewards) = self.combat_loot.get_mut(&id) else {
            return;
        };
        let world = &mut self.server.world;
        let Some(entity) = world.player_entity(id) else {
            return;
        };
        world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
            let Some(mut bag) = ecs.get_mut::<JigsawContainer>(entity) else {
                return;
            };
            rewards.retain(|&archetype| {
                if let Some(next) = Self::pack_combat_reward(&bag, archetype, &registry) {
                    *bag = next;
                    false
                } else {
                    true
                }
            });
        });
        if rewards.is_empty() {
            self.combat_loot.remove(&id);
        }
    }

    pub(super) fn register_node(
        &mut self,
        index: usize,
        node: &InteractNode,
    ) -> Result<(), String> {
        self.activities.next_scene_node = self.activities.next_scene_node.max(index + 1);
        if self.nodes.contains_key(&index) {
            return Ok(());
        }
        let world = &mut self.server.world;
        let binding = match node.kind {
            InteractNodeKind::Tree => {
                let key = IsmInstanceKey {
                    // Keep the scene group outside the built-in island groups.
                    mesh_group_id: 9,
                    instance_index: index as u32,
                };
                world
                    .ecs
                    .resource_mut::<HarvestingWorld>()
                    .ism_swap
                    .register_instance(key, node.pos);
                NodeBinding::Tree(key)
            }
            InteractNodeKind::Ore if node.label == "Sulfur Deposit" => NodeBinding::Foliage(
                world
                    .ecs
                    .resource_mut::<HarvestingWorld>()
                    .spawn_foliage_pickup(
                        node.pos,
                        FoliagePickupKind::Sulfur,
                        RespawnPreset::Default,
                    ),
            ),
            InteractNodeKind::Ore => {
                let ore = match node.label.as_str() {
                    "Iron Vein" => OreKind::Iron,
                    "Copper Vein" => OreKind::Copper,
                    "Coal Seam" => OreKind::Coal,
                    "Radiant Ore" => OreKind::Uranium,
                    _ => OreKind::Stone,
                };
                let config = world
                    .ecs
                    .resource::<WorldHarvestingCatalog>()
                    .0
                    .staged_rock(ore)
                    .cloned()
                    .ok_or_else(|| format!("No rock configuration for {ore:?}"))?;
                NodeBinding::Ore(
                    world
                        .ecs
                        .resource_mut::<HarvestingWorld>()
                        .spawn_rock(node.pos, &config),
                )
            }
            InteractNodeKind::BerryFlora if node.label == "Wild Berries" => NodeBinding::Berry(
                world
                    .ecs
                    .resource_mut::<HarvestingWorld>()
                    .spawn_berry_bush(node.pos, BerryColor::Red, RespawnPreset::Default),
            ),
            InteractNodeKind::BerryFlora if node.label == "Wild Fiber" => NodeBinding::Foliage(
                world
                    .ecs
                    .resource_mut::<HarvestingWorld>()
                    .spawn_foliage_pickup(
                        node.pos,
                        FoliagePickupKind::Fiber,
                        RespawnPreset::Default,
                    ),
            ),
            InteractNodeKind::Chest if node.label == "Supply Chest" => {
                let mut loot = JigsawContainer::chest_medium();
                let registry = world.registry();
                for (row, count) in [
                    ("Potato_Seed", 4),
                    ("Fertilizer", 4),
                    ("Health_Potion", 1),
                    ("Wooden_Log", 4),
                    ("Iron_Ore", 2),
                ] {
                    let item = registry
                        .item_id(row)
                        .ok_or_else(|| format!("Unknown supply item {row}"))?;
                    loot.add_item_auto(item, count, QualityTier::Bronze, registry)
                        .map_err(|err| err.to_string())?;
                }
                self.chests.insert(index, loot);
                NodeBinding::Chest
            }
            InteractNodeKind::Farm if node.label != "Crop Plot Display" => {
                let size = match node.label.as_str() {
                    "Large Crop Plot" => PlotSize::Large,
                    "Medium Crop Plot" => PlotSize::Medium,
                    _ => PlotSize::Small,
                };
                NodeBinding::Farm(
                    world
                        .ecs
                        .resource_mut::<FarmingWorld>()
                        .add_plot(size, node.pos, true),
                )
            }
            InteractNodeKind::Station if node.label == "Workbench" => NodeBinding::Station,
            InteractNodeKind::Station if node.label == "Forge" => NodeBinding::Forge,
            InteractNodeKind::Station if node.label == "Smelter" => NodeBinding::Smelter,
            InteractNodeKind::Station if node.label == "Mortar & Pestle" => {
                NodeBinding::MortarAndPestle
            }
            InteractNodeKind::Campfire => NodeBinding::Campfire,
            InteractNodeKind::FishingSpot => {
                let ocean = world
                    .registry()
                    .water_id("Ocean")
                    .ok_or("Missing ocean biome")?;
                NodeBinding::Fishing(
                    world
                        .ecs
                        .resource_mut::<oxide_mst::fishing::FishingWorld>()
                        .add_spot(ocean, node.pos, 15.0, 900.0),
                )
            }
            _ => return Ok(()),
        };
        self.nodes.insert(index, (node.pos, binding));
        Ok(())
    }

    pub(super) fn supports_node(node: &InteractNode) -> bool {
        match node.kind {
            InteractNodeKind::Tree | InteractNodeKind::Ore => true,
            InteractNodeKind::Station => matches!(
                node.label.as_str(),
                "Workbench" | "Forge" | "Smelter" | "Mortar & Pestle"
            ),
            InteractNodeKind::Chest => node.label == "Supply Chest",
            InteractNodeKind::Farm => node.label != "Crop Plot Display",
            InteractNodeKind::FishingSpot | InteractNodeKind::Campfire => true,
            InteractNodeKind::BerryFlora => {
                matches!(node.label.as_str(), "Wild Berries" | "Wild Fiber")
            }
        }
    }

    pub(super) fn interact(&mut self, player: PlayerId, index: usize) -> Result<String, String> {
        let (pos, binding) = *self
            .nodes
            .get(&index)
            .ok_or("This prop has no survival action")?;
        let world = &mut self.server.world;
        let player_pos = world.player_pos(player).ok_or("Unknown survival player")?;
        let range = if matches!(binding, NodeBinding::Tree(_)) {
            4.2
        } else {
            3.4
        };
        if player_pos.distance(pos) > range {
            return Err("Move closer to interact".into());
        }
        let drops = match binding {
            NodeBinding::Tree(key) => world
                .chop_ism_tree(
                    player,
                    key,
                    "Items.Equipment.Melee.Hatchet.Iron_Hatchet",
                    100.0,
                )
                .map_err(|err| err.to_string())?,
            NodeBinding::Ore(id) => world
                .mine_rock(
                    player,
                    id,
                    "Items.Equipment.Melee.Pickaxe.Iron_Pickaxe",
                    150.0,
                )
                .map_err(|err| err.to_string())?,
            NodeBinding::Berry(id) | NodeBinding::Foliage(id) => {
                let registry = world.registry().clone();
                let entity = world
                    .player_entity(player)
                    .ok_or("Unknown survival player")?;
                let mut inventory = world
                    .player_inventory(player)
                    .ok_or("Missing inventory")?
                    .clone();
                let berry = matches!(binding, NodeBinding::Berry(_));
                let row = if berry {
                    world
                        .harvesting()
                        .berry_bushes
                        .get(&id)
                        .ok_or("Berries are depleted")?
                        .color
                        .item_row()
                } else {
                    world
                        .harvesting()
                        .foliage_pickups
                        .get(&id)
                        .ok_or("Flora is depleted")?
                        .kind
                        .item_row()
                };
                let item = registry.item_id(row).ok_or("Unknown harvest item")?;
                inventory
                    .add_item_auto(item, 1, QualityTier::Bronze, &registry)
                    .map_err(|err| err.to_string())?;
                let mut harvesting = world.ecs.resource_mut::<HarvestingWorld>();
                let drop = if berry {
                    harvesting.pluck_berry(id, None, &registry)
                } else {
                    harvesting.collect_foliage(id, &registry)
                }
                .map_err(|err| err.to_string())?;
                *world
                    .ecs
                    .get_mut::<JigsawContainer>(entity)
                    .ok_or("Missing inventory")? = inventory;
                vec![ItemQty {
                    item: drop.item,
                    amount: drop.amount,
                }]
            }
            NodeBinding::Chest => {
                let chest = self.chests.get_mut(&index).ok_or("Unknown supply chest")?;
                if chest.placements.is_empty() {
                    return Err("Supply chest is empty".into());
                }
                let entity = world
                    .player_entity(player)
                    .ok_or("Unknown survival player")?;
                let mut inventory = world
                    .player_inventory(player)
                    .ok_or("Missing inventory")?
                    .clone();
                let mut drops = Vec::new();
                let mut taken = Vec::new();
                for placement in &chest.placements {
                    let stack = &placement.instance;
                    if inventory
                        .add_item_auto(stack.item, stack.quantity, stack.quality, world.registry())
                        .is_ok()
                    {
                        taken.push(stack.uid);
                        drops.push(ItemQty {
                            item: stack.item,
                            amount: stack.quantity,
                        });
                    }
                }
                if taken.is_empty() {
                    return Err("Inventory has no space for the chest supplies".into());
                }
                *world
                    .ecs
                    .get_mut::<JigsawContainer>(entity)
                    .ok_or("Missing inventory")? = inventory;
                for uid in taken {
                    chest.remove_instance(uid);
                }
                let suffix = if chest.placements.is_empty() {
                    ""
                } else {
                    " (more remains in the chest)"
                };
                return Ok(format!(
                    "Looted {}{suffix}",
                    item_quantities(world.registry(), &drops)
                ));
            }
            NodeBinding::Farm(plot) => return tend_plot(world, player, plot),
            NodeBinding::Station
            | NodeBinding::Campfire
            | NodeBinding::Forge
            | NodeBinding::Smelter
            | NodeBinding::MortarAndPestle => {
                let (label, _) = binding
                    .crafting_station()
                    .expect("registered crafting station");
                return Ok(format!("Opened {label} crafting"));
            }
            NodeBinding::Fishing(_) => return Err("Ready your fishing line at the pier".into()),
        };

        if drops.is_empty() {
            return Ok(match binding {
                NodeBinding::Tree(_) => "Chopped timber",
                _ => "Struck ore deposit",
            }
            .into());
        }
        Ok(format!(
            "Gathered {}",
            item_quantities(world.registry(), &drops)
        ))
    }

    pub(super) fn craft(
        &mut self,
        player: PlayerId,
        recipe: usize,
        station: Option<usize>,
    ) -> Result<String, String> {
        let &(row, kind) = RECIPES.get(recipe).ok_or("Unknown crafting recipe")?;
        let world = &mut self.server.world;
        let player_pos = world.player_pos(player).ok_or("Unknown survival player")?;
        let (station_key, pos, station_name) = if kind == "Handcraft" {
            (None, player_pos, "InventoryTypes.Player")
        } else {
            let index = station.ok_or_else(|| format!("Use a nearby {kind}"))?;
            let &(pos, binding) = self.nodes.get(&index).ok_or("Unknown crafting station")?;
            let Some((label, station_name)) = binding.crafting_station() else {
                return Err(format!("Use a nearby {kind}"));
            };
            if label != kind {
                return Err(format!("Use a nearby {kind}"));
            }
            if player_pos.distance(pos) > 3.4 {
                return Err(format!("Move closer to the {kind}"));
            }
            (Some(index), pos, station_name)
        };
        // A dedicated queue per station and player keeps Oxide's output owner stable.
        let key = (player, station_key);
        let id = if let Some(&id) = self.stations.get(&key) {
            id
        } else {
            let id = world
                .place_and_fuel_station(player, station_name, pos, true, None, 0)
                .map_err(|err| err.to_string())?;
            self.stations.insert(key, id);
            id
        };
        let fuel = if world.production().station(id).is_some_and(|station| {
            station.requires_fuel && !station.has_available_fuel(world.registry())
        }) {
            let stick = world
                .registry()
                .item_id("Stick")
                .ok_or("Missing firewood item")?;
            if world
                .player_inventory(player)
                .is_none_or(|bag| bag.count_item(stick) == 0)
            {
                return Err(format!("The {kind} needs a stick for fuel"));
            }
            Some(stick)
        } else {
            None
        };
        world
            .enqueue_craft(player, id, row, 1)
            .map_err(|err| err.to_string())?;
        if let Some(stick) = fuel {
            use oxide_mst::production::ProductionWorld;
            let entity = world
                .player_entity(player)
                .ok_or("Unknown survival player")?;
            let raining = world.weather().extinguishes_uncovered_fuel();
            world
                .ecs
                .resource_scope::<MstRegistry, _>(|ecs, registry| {
                    ecs.get_mut::<JigsawContainer>(entity)
                        .ok_or("Missing backpack")?
                        .remove_item_qty(stick, 1)
                        .map_err(|err| err.to_string())?;
                    let mut production = ecs.resource_mut::<ProductionWorld>();
                    production
                        .add_fuel(id, stick, 1, &registry)
                        .map_err(|err| err.to_string())?;
                    production
                        .turn_on(id, raining, &registry)
                        .map_err(|err| err.to_string())?;
                    Ok::<(), String>(())
                })?;
        }
        Ok(format!("Queued {}", row.replace('_', " ")))
    }

    pub(super) fn consume(&mut self, player: PlayerId) -> Result<String, String> {
        let world = &mut self.server.world;
        let entity = world
            .player_entity(player)
            .ok_or("Unknown survival player")?;
        let registry = world.registry().clone();
        let vitals = world
            .player_vitals(player)
            .ok_or("Missing survival vitals")?;
        let row = if vitals.health < vitals.max_health {
            "Health_Potion"
        } else {
            "Cooked_Meat"
        };
        let item = registry.item_id(row).ok_or("Unknown consumable")?;
        let def = registry.item(item).ok_or("Unknown consumable")?;
        world
            .ecs
            .get_mut::<JigsawContainer>(entity)
            .ok_or("Missing inventory")?
            .remove_item_qty(item, 1)
            .map_err(|err| err.to_string())?;
        world
            .ecs
            .get_mut::<PlayerVitals>(entity)
            .ok_or("Missing survival vitals")?
            .consume_item_with_registry(def, &registry);
        Ok(format!("Used {}", def.display_name))
    }

    pub(super) fn set_activity(&mut self, player: PlayerId, sprinting: bool, swimming: bool) {
        let world = &mut self.server.world;
        if let Some(entity) = world.player_entity(player)
            && let Some(mut vitals) = world.ecs.get_mut::<PlayerVitals>(entity)
        {
            vitals.sprinting = sprinting && !swimming;
        }
    }

    pub(super) fn spend_stamina(&mut self, player: PlayerId, amount: f32) {
        let world = &mut self.server.world;
        if let Some(entity) = world.player_entity(player)
            && let Some(mut vitals) = world.ecs.get_mut::<PlayerVitals>(entity)
        {
            vitals.spend_stamina(amount);
        }
    }

    pub(super) fn damage(&mut self, player: PlayerId, amount: f32) {
        let world = &mut self.server.world;
        if let Some(entity) = world.player_entity(player)
            && let Some(mut vitals) = world.ecs.get_mut::<PlayerVitals>(entity)
        {
            vitals.apply_damage(amount, HitBone::Torso);
        }
    }

    pub(super) fn snapshot(&self, player: PlayerId) -> Option<PlayerSnapshot> {
        let world = &self.server.world;
        let vitals = world.player_vitals(player)?;
        let mut inventory = HashMap::new();
        let bag = world.player_inventory(player)?;
        let pos = world.player_pos(player)?;
        let mut nearby_plots: Vec<_> = self
            .nodes
            .iter()
            .filter_map(|(&index, &(center, node))| {
                if let NodeBinding::Farm(_) = node
                    && pos.distance_squared(center) <= 4.5 * 4.5
                {
                    return self
                        .farm_plot_for_node(index)
                        .cloned()
                        .map(|plot| (index, plot));
                }
                None
            })
            .collect();
        nearby_plots.sort_by_key(|(index, _)| *index);
        for stack in &bag.placements {
            if let Some(item) = world.registry().item(stack.instance.item) {
                *inventory.entry(item.row_name.clone()).or_insert(0) += stack.instance.quantity;
            }
        }
        let harvest = world.harvesting();
        let mut depleted_nodes: Vec<_> = self
            .nodes
            .iter()
            .filter_map(|(&index, (_, node))| {
                let depleted = match *node {
                    NodeBinding::Tree(key) => {
                        harvest.ism_swap.is_removed(key)
                            && !harvest
                                .ism_swap
                                .swapped_actors
                                .get(&key)
                                .is_some_and(|id| harvest.trees.contains_key(id))
                    }
                    NodeBinding::Ore(id) => !harvest.rocks.contains_key(&id),
                    NodeBinding::Berry(id) => harvest
                        .berry_bushes
                        .get(&id)
                        .is_none_or(|bush| bush.active_berries() == 0),
                    NodeBinding::Foliage(id) => !harvest.foliage_pickups.contains_key(&id),
                    NodeBinding::Chest => self
                        .chests
                        .get(&index)
                        .is_none_or(|chest| chest.placements.is_empty()),
                    NodeBinding::Station
                    | NodeBinding::Campfire
                    | NodeBinding::Forge
                    | NodeBinding::Smelter
                    | NodeBinding::MortarAndPestle
                    | NodeBinding::Farm(_)
                    | NodeBinding::Fishing(_) => false,
                };
                depleted.then_some(index)
            })
            .collect();
        depleted_nodes.sort_unstable();
        Some(PlayerSnapshot {
            inventory,
            bag: bag.clone(),
            angling: self.angling_views(),
            catches: self.shared_catches(),
            nearby_plots,
            health: vitals.health,
            max_health: vitals.max_health,
            stamina: vitals.stamina,
            max_stamina: vitals.max_stamina,
            hunger: vitals.food / vitals.max_food * 100.0,
            thirst: vitals.hydration / vitals.max_hydration * 100.0,
            depleted_nodes,
        })
    }

    pub(super) fn arrange_bag(
        &mut self,
        player: PlayerId,
        layout: Vec<BagCell>,
    ) -> Result<String, String> {
        let world = &mut self.server.world;
        let entity = world.player_entity(player).ok_or("Unknown player")?;
        world.ecs.resource_scope::<MstRegistry, _>(|ecs, registry| {
            let mut bag = ecs
                .get_mut::<JigsawContainer>(entity)
                .ok_or("No backpack")?;
            if layout.len() != bag.placements.len() {
                return Err("Your backpack changed. Try the new layout again.".into());
            }
            let mut candidate = bag.clone();
            let mut remaining = std::mem::take(&mut candidate.placements);
            for BagCell(uid, x, y, rotated) in layout {
                let index = remaining
                    .iter()
                    .position(|p| p.instance.uid == uid)
                    .ok_or("Your backpack changed. Try the new layout again.")?;
                let mut item = remaining.swap_remove(index);
                item.x = x;
                item.y = y;
                item.rotated = rotated;
                let (w, h) = item.footprint(&registry);
                if !candidate.fits_at(x, y, w, h, None, &registry) {
                    return Err("The backpack layout overlaps or exceeds its grid".into());
                }
                candidate.placements.push(item);
            }
            candidate.dirty = true;
            *bag = candidate;
            Ok("Backpack arranged".into())
        })
    }

    pub(super) fn structures(&self) -> &[PlacedStructure] {
        &self.activities.structures
    }

    pub(super) fn farm_plot_for_node(&self, index: usize) -> Option<&FarmPlot> {
        let &(_, NodeBinding::Farm(plot_id)) = self.nodes.get(&index)? else {
            return None;
        };
        self.server
            .world
            .ecs
            .resource::<FarmingWorld>()
            .plot(plot_id)
    }

    pub(super) fn farm_action(
        &mut self,
        player: PlayerId,
        index: usize,
        action: FarmUiAction,
    ) -> Result<String, String> {
        let &(position, NodeBinding::Farm(plot)) = self
            .nodes
            .get(&index)
            .ok_or("No registered crop plot for this node")?
        else {
            return Err("Target node is not a crop plot".into());
        };
        let world = &mut self.server.world;
        if world
            .player_pos(player)
            .is_none_or(|pos| pos.distance(position) > 3.4)
        {
            return Err("Move closer to the crop plot".into());
        }
        let entity = world
            .player_entity(player)
            .ok_or("Unknown survival player")?;
        let registry = world.registry().clone();
        let mut inventory = world
            .player_inventory(player)
            .ok_or("Missing inventory")?
            .clone();
        let slot_idx = match action {
            FarmUiAction::Plant { slot_idx, .. }
            | FarmUiAction::Water { slot_idx, .. }
            | FarmUiAction::Fertilize { slot_idx, .. }
            | FarmUiAction::Cure { slot_idx, .. }
            | FarmUiAction::Harvest { slot_idx, .. } => slot_idx,
        };
        let mut update_inventory = false;
        let msg = match action {
            FarmUiAction::Plant { .. } => {
                let seed = registry
                    .item_id("Potato_Seed")
                    .ok_or("Unknown potato seed")?;
                if inventory.count_item(seed) == 0 {
                    return Err("Need Potato Seed (check Supply Chest)".into());
                }
                let potato = registry.crop_id("Potato").ok_or("Unknown potato crop")?;
                {
                    let mut farming = world.ecs.resource_mut::<FarmingWorld>();
                    let deceased = farming
                        .crop(plot, slot_idx)
                        .filter(|crop| crop.is_decayed)
                        .cloned();
                    if deceased.is_some() {
                        farming
                            .clear_socket(plot, slot_idx)
                            .map_err(|err| err.to_string())?;
                    }
                    if let Err(err) = farming.plant_seed(plot, slot_idx, potato, &registry) {
                        if let Some(crop) = deceased
                            && let Some(plot) = farming.plot_mut(plot)
                        {
                            plot.sockets[slot_idx] = Some(crop);
                        }
                        return Err(err.to_string());
                    }
                    let _ = farming.water_plant(plot, slot_idx);
                }
                inventory
                    .remove_item_qty(seed, 1)
                    .map_err(|err| err.to_string())?;
                update_inventory = true;
                format!("Planted Potato Seed in slot {}", slot_idx + 1)
            }
            FarmUiAction::Water { .. } => {
                let mut farming = world.ecs.resource_mut::<FarmingWorld>();
                let water = farming
                    .water_plant(plot, slot_idx)
                    .map_err(|err| err.to_string())?;
                format!("Watered slot {} ({water:.0}% moisture)", slot_idx + 1)
            }
            FarmUiAction::Fertilize { .. } => {
                let fertilizer = registry.item_id("Fertilizer").ok_or("Unknown fertilizer")?;
                inventory
                    .remove_item_qty(fertilizer, 1)
                    .map_err(|_| "Need Fertilizer")?;
                {
                    let mut farming = world.ecs.resource_mut::<FarmingWorld>();
                    farming
                        .fertilize_plant(plot, slot_idx)
                        .map_err(|err| err.to_string())?;
                }
                update_inventory = true;
                format!("Fertilized crop slot {}", slot_idx + 1)
            }
            FarmUiAction::Cure { .. } => {
                let mut farming = world.ecs.resource_mut::<FarmingWorld>();
                farming
                    .cure_plant(plot, slot_idx)
                    .map_err(|err| err.to_string())?;
                format!("Cured crop slot {}", slot_idx + 1)
            }
            FarmUiAction::Harvest { .. } => {
                let (item, amount) = {
                    let mut farming = world.ecs.resource_mut::<FarmingWorld>();
                    let p = farming.plot(plot).ok_or("Unknown crop plot")?;
                    let Some(Some(crop)) = p.sockets.get(slot_idx) else {
                        return Err("Empty crop slot".into());
                    };
                    let def = registry.crop(crop.crop_id).ok_or("Unknown crop")?;
                    let item = def
                        .yield_item_row
                        .as_ref()
                        .and_then(|row| registry.item_id(row))
                        .ok_or("Unknown crop yield")?;
                    let amount = crop.pluckable_yield_remaining.max(1);
                    inventory
                        .add_item_auto(item, amount, crop.quality, &registry)
                        .map_err(|err| err.to_string())?;
                    farming
                        .harvest_plant(plot, slot_idx, &registry)
                        .map_err(|err| err.to_string())?;
                    (item, amount)
                };
                update_inventory = true;
                format!(
                    "Harvested {}",
                    item_quantities(&registry, &[ItemQty { item, amount }])
                )
            }
        };
        if update_inventory {
            *world
                .ecs
                .get_mut::<JigsawContainer>(entity)
                .ok_or("Missing inventory")? = inventory;
        }
        Ok(msg)
    }
}

fn tend_plot(world: &mut MstWorld, player: PlayerId, plot: u32) -> Result<String, String> {
    let entity = world
        .player_entity(player)
        .ok_or("Unknown survival player")?;
    let registry = world.registry().clone();
    let mut inventory = world
        .player_inventory(player)
        .ok_or("Missing inventory")?
        .clone();
    let mut farming = world.ecs.resource_mut::<FarmingWorld>();
    let sockets = &farming.plot(plot).ok_or("Unknown crop plot")?.sockets;

    if let Some((socket, crop)) = sockets.iter().enumerate().find_map(|(index, crop)| {
        crop.as_ref()
            .filter(|crop| crop.is_mature && !crop.is_decayed && crop.pluckable_yield_remaining > 0)
            .map(|crop| (index, crop))
    }) {
        let def = registry.crop(crop.crop_id).ok_or("Unknown crop")?;
        let item = def
            .yield_item_row
            .as_ref()
            .and_then(|row| registry.item_id(row))
            .ok_or("Unknown crop yield")?;
        let amount = crop.pluckable_yield_remaining;
        inventory
            .add_item_auto(item, amount, crop.quality, &registry)
            .map_err(|err| err.to_string())?;
        farming
            .harvest_plant(plot, socket, &registry)
            .map_err(|err| err.to_string())?;
        *world
            .ecs
            .get_mut::<JigsawContainer>(entity)
            .ok_or("Missing inventory")? = inventory;
        return Ok(format!(
            "Harvested {}",
            item_quantities(&registry, &[ItemQty { item, amount }])
        ));
    }

    let seed = registry
        .item_id("Potato_Seed")
        .ok_or("Unknown potato seed")?;
    if let Some(socket) = sockets
        .iter()
        .position(|crop| crop.as_ref().is_none_or(|crop| crop.is_decayed))
        && inventory.count_item(seed) > 0
    {
        let potato = registry.crop_id("Potato").ok_or("Unknown potato crop")?;
        let old_plot = farming.plot(plot).expect("registered plot").clone();
        if old_plot.sockets[socket].is_some() {
            farming
                .clear_socket(plot, socket)
                .map_err(|err| err.to_string())?;
        }
        if let Err(err) = farming.plant_seed(plot, socket, potato, &registry) {
            *farming.plot_mut(plot).expect("registered plot") = old_plot;
            return Err(err.to_string());
        }
        inventory
            .remove_item_qty(seed, 1)
            .map_err(|err| err.to_string())?;
        farming
            .water_plant(plot, socket)
            .map_err(|err| err.to_string())?;
        *world
            .ecs
            .get_mut::<JigsawContainer>(entity)
            .ok_or("Missing inventory")? = inventory;
        return Ok("Planted and watered a potato seed".into());
    }

    let Some((socket, crop)) = sockets
        .iter()
        .enumerate()
        .filter_map(|(index, crop)| {
            crop.as_ref()
                .filter(|crop| !crop.is_decayed && !crop.is_mature)
                .map(|crop| (index, crop))
        })
        .min_by(|(_, left), (_, right)| left.water.total_cmp(&right.water))
    else {
        return Err("Find potato seeds in a supply chest".into());
    };
    let fertilizer = registry.item_id("Fertilizer").ok_or("Unknown fertilizer")?;
    let fertilize = crop.fertilizer <= 75.0 && inventory.count_item(fertilizer) > 0;
    let water = farming
        .water_plant(plot, socket)
        .map_err(|err| err.to_string())?;
    if fertilize {
        inventory
            .remove_item_qty(fertilizer, 1)
            .map_err(|err| err.to_string())?;
        farming
            .fertilize_plant(plot, socket)
            .map_err(|err| err.to_string())?;
        *world
            .ecs
            .get_mut::<JigsawContainer>(entity)
            .ok_or("Missing inventory")? = inventory;
        return Ok(format!(
            "Watered and fertilized the crop ({water:.0}% moisture)"
        ));
    }
    Ok(format!("Watered the crop ({water:.0}% moisture)"))
}

pub(super) fn catalog() -> &'static MstRegistry {
    static CATALOG: OnceLock<MstRegistry> = OnceLock::new();
    CATALOG.get_or_init(|| MstRegistry::builtin().expect("Oxide's embedded crafting catalog"))
}

pub(super) fn item_quantities(registry: &MstRegistry, items: &[ItemQty]) -> String {
    items
        .iter()
        .filter_map(|quantity| {
            let def = registry.item(quantity.item)?;
            Some(format!("{} × {}", quantity.amount, def.display_name))
        })
        .collect::<Vec<_>>()
        .join(", ")
}
