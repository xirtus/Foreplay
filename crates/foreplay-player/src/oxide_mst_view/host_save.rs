// SPDX-License-Identifier: MPL-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use oxide_mst::inventory::ItemAllocator;
use oxide_mst::persistence::MstWorldSaveEnvelope;
use oxide_mst::production::ProductionWorld;
use oxide_mst::world::PlayerWorldMeta;
use serde::de::DeserializeOwned;

use super::*;

const SAVE_VERSION: u32 = 1;

type SceneNodes = BTreeMap<usize, (Vec3, NodeBinding)>;

#[derive(Serialize, Deserialize)]
struct Checkpoint<T> {
    version: u32,
    world: MstWorldSaveEnvelope,
    allocator: ItemAllocator,
    nodes: SceneNodes,
    chests: BTreeMap<usize, JigsawContainer>,
    stations: Vec<StationBinding>,
    structures: Vec<PlacedStructure>,
    next_scene_node: usize,
    combat_loot: BTreeMap<PlayerId, Vec<CreatureArchetype>>,
    combat_magazines: BTreeMap<PlayerId, [u32; 4]>,
    travelers: BTreeMap<String, PlayerId>,
    network: T,
}

#[derive(Serialize, Deserialize)]
struct StationBinding {
    owner: PlayerId,
    node: Option<usize>,
    actor: PersistentActorId,
}

impl SurvivalHost {
    pub(in crate::oxide_mst_view) fn has_saved_traveler(&self, key: &str) -> bool {
        self.traveler_ids.contains_key(key)
    }

    pub(super) fn park_saved_traveler(&mut self, id: PlayerId) {
        if self.parked_vitals.contains_key(&id) {
            return;
        }
        let world = &mut self.server.world;
        if let Some(entity) = world.player_entity(id)
            && let Some(mut vitals) = world.ecs.get_mut::<PlayerVitals>(entity)
        {
            self.parked_vitals.insert(id, vitals.clone());
            // Native vitals ticks otherwise continue draining disconnected players.
            vitals.dead = true;
        }
    }

    pub(in crate::oxide_mst_view) fn connect_saved(
        &mut self,
        name: &str,
        traveler_key: &str,
    ) -> Result<(PlayerId, Option<(Vec3, f32)>), String> {
        if !valid_key(traveler_key) {
            return Err("Invalid traveler credential".into());
        }
        let Some(&id) = self.traveler_ids.get(traveler_key) else {
            let id = self.connect(name)?;
            let camp = &ISLAND_POIS[1];
            self.move_player(id, camp.pos, camp.yaw)?;
            self.traveler_ids.insert(traveler_key.to_owned(), id);
            return Ok((id, None));
        };

        let world = &mut self.server.world;
        let player = world
            .player_mgr()
            .players
            .get(&id)
            .ok_or("Traveler is absent from the saved roster")?;
        if player.connected {
            return Err("This traveler is already connected".into());
        }
        let entity = world.player_entity(id).ok_or("Missing saved traveler")?;
        let meta = world
            .ecs
            .get::<PlayerWorldMeta>(entity)
            .ok_or("Missing saved traveler position")?;
        let transform = (meta.pos, meta.yaw_deg.to_radians());
        let tick = world.current_tick();
        let name = player.name.clone();
        world
            .ecs
            .resource_mut::<PlayerManager>()
            .join_player(id, name, tick)
            .map_err(|error| error.to_string())?;
        if let Some(vitals) = self.parked_vitals.remove(&id) {
            world.ecs.entity_mut(entity).insert(vitals);
        }
        Ok((id, Some(transform)))
    }

    pub(in crate::oxide_mst_view) fn read_checkpoint<T: DeserializeOwned>(
        path: &Path,
    ) -> Result<Option<(Self, T)>, String> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(format!("Open Oxide checkpoint {}: {error}", path.display())),
        };
        let checkpoint: Checkpoint<T> = serde_json::from_reader(BufReader::new(file))
            .map_err(|error| format!("Read Oxide checkpoint {}: {error}", path.display()))?;
        checkpoint
            .restore()
            .map(Some)
            .map_err(|error| format!("Restore Oxide checkpoint {}: {error}", path.display()))
    }

    pub(in crate::oxide_mst_view) fn write_checkpoint<T: Serialize>(
        &self,
        path: &Path,
        network: &T,
    ) -> Result<(), String> {
        let mut world = self.server.world.to_save_envelope();
        if !self.parked_vitals.is_empty() {
            for (&id, vitals) in &self.parked_vitals {
                if let Some(player) = world.players.get_mut(&id.0) {
                    player.vitals.clone_from(vitals);
                }
            }
            world.finalize().map_err(|error| error.to_string())?;
        }
        let checkpoint = Checkpoint {
            version: SAVE_VERSION,
            world,
            allocator: self.server.world.ecs.resource::<ItemAllocator>().clone(),
            nodes: self
                .nodes
                .iter()
                .map(|(&node, &binding)| (node, binding))
                .collect(),
            chests: self
                .chests
                .iter()
                .map(|(&node, chest)| (node, chest.clone()))
                .collect(),
            stations: self
                .stations
                .iter()
                .map(|(&(owner, node), &actor)| StationBinding { owner, node, actor })
                .collect(),
            structures: self.activities.structures.clone(),
            next_scene_node: self.activities.next_scene_node,
            combat_loot: self
                .combat_loot
                .iter()
                .map(|(&id, loot)| (id, loot.clone()))
                .collect(),
            combat_magazines: self
                .combat_magazines
                .iter()
                .map(|(&id, &rounds)| (id, rounds))
                .collect(),
            travelers: self
                .traveler_ids
                .iter()
                .map(|(key, &id)| (key.clone(), id))
                .collect(),
            network,
        };
        if checkpoint.world.payload_sha256.is_empty() {
            return Err("Oxide could not finalize the world checkpoint".into());
        }
        write_atomic(path, &checkpoint)
            .map_err(|error| format!("Save Oxide checkpoint {}: {error}", path.display()))
    }
}

impl<T> Checkpoint<T> {
    fn restore(self) -> Result<(SurvivalHost, T), String> {
        if self.version != SAVE_VERSION {
            return Err(format!("Unsupported checkpoint version {}", self.version));
        }
        let ids: BTreeSet<_> = self.travelers.values().copied().collect();
        if ids.len() != self.travelers.len()
            || self.travelers.keys().any(|key| !valid_key(key))
            || ids.iter().any(|id| {
                !self.world.player_mgr.players.contains_key(id)
                    || self
                        .world
                        .players
                        .get(&id.0)
                        .is_none_or(|player| player.id != *id)
            })
        {
            return Err("Invalid saved traveler roster".into());
        }

        let mut server =
            MstServer::from_save_envelope(&self.world).map_err(|error| error.to_string())?;
        let world = &mut server.world;
        world.ecs.insert_resource(self.allocator);
        // Socket presence, live bobbers and queued client events expire at the host boundary.
        for record in world
            .ecs
            .resource_mut::<PlayerManager>()
            .players
            .values_mut()
        {
            record.connected = false;
        }
        {
            let mut fishing = world.ecs.resource_mut::<oxide_mst::fishing::FishingWorld>();
            fishing.anglers.clear();
            fishing.events.clear();
        }

        let stations = restore_stations(world, &self.nodes, self.stations)?;
        let mut activities = activity_host::Activities::default();
        activities.structures = self.structures;
        activities.next_scene_node = self.next_scene_node;
        let mut host = SurvivalHost {
            server,
            nodes: self.nodes.into_iter().collect(),
            chests: self.chests.into_iter().collect(),
            stations,
            elapsed: 0.0,
            activities,
            combat_loot: self.combat_loot.into_iter().collect(),
            combat_magazines: self.combat_magazines.into_iter().collect(),
            traveler_ids: self.travelers.into_iter().collect(),
            parked_vitals: HashMap::new(),
        };
        for id in ids {
            host.park_saved_traveler(id);
        }
        Ok((host, self.network))
    }
}

fn valid_key(key: &str) -> bool {
    (1..=128).contains(&key.len()) && key.bytes().all(|byte| byte.is_ascii_graphic())
}

fn restore_stations(
    world: &mut MstWorld,
    nodes: &SceneNodes,
    bindings: Vec<StationBinding>,
) -> Result<HashMap<(PlayerId, Option<usize>), PersistentActorId>, String> {
    // The native envelope preserves the queues and fuel. The native placement API
    // also binds their owners and world positions, which the envelope omits.
    let next_id = world.production().next_station_actor_id;
    let mut stations = HashMap::new();
    let mut restored_actors = BTreeSet::new();
    for binding in bindings {
        let pos = match binding.node {
            Some(node) => nodes
                .get(&node)
                .filter(|(_, kind)| kind.crafting_station().is_some())
                .map(|(pos, _)| *pos)
                .ok_or("Saved crafting station references an unknown scene node")?,
            None => world
                .player_pos(binding.owner)
                .ok_or("Saved crafting station has no owner")?,
        };
        if !restored_actors.insert(binding.actor)
            || stations
                .insert((binding.owner, binding.node), binding.actor)
                .is_some()
        {
            return Err("Duplicate saved crafting station".into());
        }
        let mut saved = {
            let mut production = world.ecs.resource_mut::<ProductionWorld>();
            production.next_station_actor_id = binding.actor.0;
            production
                .stations
                .remove(&binding.actor)
                .ok_or("Saved crafting station has no production queue")?
        };
        let restored_id = world
            .place_and_fuel_station(
                binding.owner,
                &saved.station_tag,
                pos,
                saved.is_sheltered,
                None,
                0,
            )
            .map_err(|error| error.to_string())?;
        if restored_id != binding.actor {
            return Err("Saved crafting station ID could not be restored".into());
        }
        saved.dirty = true;
        world
            .ecs
            .resource_mut::<ProductionWorld>()
            .insert_station(saved);
    }
    world
        .ecs
        .resource_mut::<ProductionWorld>()
        .next_station_actor_id = next_id;
    Ok(stations)
}

fn write_atomic(path: &Path, checkpoint: &impl Serialize) -> io::Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Checkpoint path needs a file name",
        )
    })?;
    std::fs::create_dir_all(parent)?;
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let (temp, file) = loop {
        let mut temp_name = std::ffi::OsString::from(".");
        temp_name.push(name);
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        temp_name.push(format!(".{}.{sequence}.tmp", std::process::id()));
        let temp = parent.join(temp_name);
        match options.open(&temp) {
            Ok(file) => break (temp, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };

    let result = (|| {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, checkpoint).map_err(io::Error::other)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        std::fs::rename(&temp, path)?;
        #[cfg(unix)]
        File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use foreplay_player::oxide_mst::combat_ui::BuildCategory;
    use oxide_mst::building::PlacementQuery;

    use super::*;

    struct TestDirectory(PathBuf);

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn oxide_mst_checkpoint_restores_builders_and_finishes_saved_craft() {
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).unwrap();
        let directory = TestDirectory(std::env::temp_dir().join(format!(
            "oxide-checkpoint-{:032x}",
            u128::from_le_bytes(nonce)
        )));
        let path = directory.0.join("frontier.json");
        assert!(
            SurvivalHost::read_checkpoint::<u64>(&path)
                .unwrap()
                .is_none()
        );

        let mut host = SurvivalHost::new().unwrap();
        let (forester, initial) = host.connect_saved("Forester", "forester-key").unwrap();
        assert_eq!(initial, None);
        let (angler, _) = host.connect_saved("Angler", "angler-key").unwrap();
        assert_ne!(forester, angler);
        assert!(host.connect_saved("Other", "forester-key").is_err());
        let pos = Vec3::new(3.0, 0.5, -6.0);
        let yaw = 0.75;
        host.move_player(forester, pos, yaw).unwrap();
        host.combat_magazines.insert(forester, [2, 0, 1, 0]);

        const BENCH: usize = 9;
        host.nodes.insert(BENCH, (pos, NodeBinding::Station));
        host.activities.next_scene_node = BENCH + 1;
        let recipe = RECIPES
            .iter()
            .position(|&(row, _)| row == "Wooden_Plank")
            .unwrap();
        host.craft(forester, recipe, Some(BENCH)).unwrap();
        let costed_bag = host
            .server
            .world
            .player_inventory(forester)
            .unwrap()
            .clone();
        let vitals = host.server.world.player_vitals(forester).unwrap().clone();

        let build_pos = Vec3::new(4.0, 0.0, -3.0);
        let mut query = PlacementQuery::at(Vec3::new(build_pos.x, -build_pos.z, build_pos.y));
        query.direct_placement = true;
        let category = BuildCategory::Foundation;
        let structure = host
            .server
            .world
            .place_and_build(forester, category.buildable_row(), query)
            .unwrap();
        let piece = PlacedStructure {
            id: structure,
            category,
            pos: build_pos,
            yaw: 0.0,
            scene_node: None,
        };
        host.activities.structures.push(piece);

        host.write_checkpoint(&path, &42_u64).unwrap();
        host.write_checkpoint(&path, &43_u64).unwrap();
        drop(host);
        let (mut restored, network) = SurvivalHost::read_checkpoint::<u64>(&path)
            .unwrap()
            .unwrap();
        assert_eq!(network, 43);
        assert!(restored.has_saved_traveler("forester-key"));
        assert!(!restored.has_saved_traveler("unknown-key"));
        let (same_forester, transform) =
            restored.connect_saved("Forester", "forester-key").unwrap();
        let (same_angler, _) = restored.connect_saved("Angler", "angler-key").unwrap();
        assert_eq!(same_forester, forester);
        assert_eq!(same_angler, angler);
        let (saved_pos, saved_yaw) = transform.unwrap();
        assert_eq!(saved_pos, pos);
        assert!((saved_yaw - yaw).abs() < 1e-6);
        assert_eq!(restored.combat_magazines[&forester], [2, 0, 1, 0]);
        assert_eq!(restored.activities.structures, vec![piece]);
        assert_eq!(restored.activities.next_scene_node, BENCH + 1);
        let world = &restored.server.world;
        assert_eq!(world.player_inventory(forester).unwrap(), &costed_bag);
        assert_eq!(world.player_vitals(forester).unwrap(), &vitals);
        assert_eq!(world.building().get(structure).unwrap().owner, forester);

        let plank = world.registry().item_id("Wooden_Plank").unwrap();
        for _ in 0..120 {
            restored.tick(0.25);
        }
        let world = &restored.server.world;
        assert_eq!(
            world.player_inventory(forester).unwrap().count_item(plank),
            4
        );
        assert_eq!(world.player_inventory(angler).unwrap().count_item(plank), 0);

        let last_vitals = world.player_vitals(forester).unwrap().clone();
        restored.disconnect(forester).unwrap();
        for _ in 0..16 {
            restored.tick(0.25);
        }
        restored.write_checkpoint(&path, &44_u64).unwrap();
        assert_eq!(
            restored
                .connect_saved("Forester", "forester-key")
                .unwrap()
                .0,
            forester
        );
        assert_eq!(
            restored.server.world.player_vitals(forester).unwrap(),
            &last_vitals
        );
        let (mut restarted, network) = SurvivalHost::read_checkpoint::<u64>(&path)
            .unwrap()
            .unwrap();
        assert_eq!(network, 44);
        restarted.connect_saved("Forester", "forester-key").unwrap();
        assert_eq!(
            restarted.server.world.player_vitals(forester).unwrap(),
            &last_vitals
        );
        std::fs::write(&path, b"{\"version\":1,\"world\":{}").unwrap();
        assert!(SurvivalHost::read_checkpoint::<u64>(&path).is_err());
    }
}
