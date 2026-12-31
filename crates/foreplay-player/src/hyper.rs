// SPDX-License-Identifier: MPL-2.0
//! A local project mount. Data flows from the read-only package index into
//! IrScene, then into the player. No guest machine code or editor is loaded.
//!
//! Mirrors ULevel::Serialize (Level.cpp), USceneComponent::CalcNewComponentToWorld
//! (SceneComponent.cpp) and ULevelStreamingLevelInstance::OnLevelLoadedChanged
//! (LevelInstanceLevelStreaming.cpp). Preserve the source hierarchy, world-space
//! tags, sublevel pivot semantics and file-local signed object identities.
//! UE coordinates stay in cm until the final placement. Column vectors are
//! [UE.Y, UE.Z, -UE.X] in Foreplay metres. Native matrices are stored row-major
//! and therefore the serialized words already form columns after transposition.

mod batching;
pub mod ground;
pub mod identity;
pub mod loading;
pub mod provider;
pub mod session;
mod signs;
pub mod tags;
pub mod travel;
pub mod workbench;
use bevy_math::{Mat4, Quat, Vec3, Vec4};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::Mutex,
    time::UNIX_EPOCH,
};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 300_000;
const MAX_INSTANCES: usize = 1_000_000;
type Fields = BTreeMap<String, IrValue>;
pub type Draw = (u32, Mat4, Vec<u32>);

/// Mounted input modifiers and relay operations use tagged and untagged enums.
/// Serde buffers their decimals as maps when arbitrary_precision is enabled.
/// Canonicalize only floating-point literals for these game-data contracts,
/// leaving integer IDs and strings intact.
pub(crate) fn decode_gameplay_enums<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, String> {
    fn normalize(value: &mut serde_json::Value) -> Result<(), String> {
        use serde_json::Value;
        match value {
            Value::Number(n) if n.is_f64() => {
                *n = n
                    .as_f64()
                    .and_then(serde_json::Number::from_f64)
                    .ok_or("invalid gameplay decimal")?;
            }
            Value::Array(a) => a.iter_mut().try_for_each(normalize)?,
            Value::Object(o) => o.values_mut().try_for_each(normalize)?,
            _ => {}
        }
        Ok(())
    }
    let mut value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    normalize(&mut value)?;
    serde_json::from_value(value).map_err(|e| e.to_string())
}

pub(crate) fn bounded(file: &Path, limit: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    File::open(file)
        .and_then(|f| f.take(limit as u64 + 1).read_to_end(&mut out))
        .map_err(|e| format!("{}  {e}", file.display()))?;
    if out.len() > limit {
        return Err(format!("Oversized mount {}", file.display()));
    }
    Ok(out)
}
#[derive(Debug, Deserialize)]
struct Source {
    schema: String,
    startup: BTreeMap<String, u32>,
    classes: BTreeMap<String, Class>,
    maps: Vec<Map>,
    property_sha256: String,
}
#[derive(Debug, Deserialize)]
struct Class {
    id: u32,
    framework: BTreeMap<String, (String, u32)>,
}
#[derive(Debug, Deserialize)]
struct Map {
    id: u32,
    name: String,
    source: String,
    pivot: [f32; 3],
    mode: String,
    mode_id: u32,
    actors: Vec<Actor>,
}
#[derive(Debug, Deserialize)]
struct Actor {
    owner: u32,
    id: u32,
    #[serde(rename = "class")]
    kind: String,
    class_id: u32,
    name: String,
    guid: String,
    start: Option<String>,
    tags: Vec<String>,
    child: u32,
    hidden: bool,
    pickup: Option<Pickup>,
    chain: Vec<Local>,
    parts: Vec<Part>,
    fields: serde_json::Value,
}
#[derive(Debug, Deserialize)]
struct Pickup {
    id: String,
    row: String,
    quantity: u32,
}
#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Spline {
    start_pos: [f32; 3],
    end_pos: [f32; 3],
    start_tangent: [f32; 3],
    end_tangent: [f32; 3],
}
#[derive(Debug, Deserialize)]
struct Part {
    id: u32,
    mesh: u32,
    #[serde(default)]
    spline_id: u32,
    #[serde(default)]
    spline: Option<Spline>,
    source: String,
    materials: Vec<u32>,
    chain: Vec<Local>,
    collision: bool,
    hidden: bool,
    instances: Option<Vec<[f32; 16]>>,
}
#[derive(Debug, Clone, Deserialize)]
struct Local {
    trs: [[f32; 3]; 3],
    absolute: u8,
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    p: Vec3,
    q: Quat,
    s: Vec3,
}
impl Frame {
    const ID: Self = Self {
        p: Vec3::ZERO,
        q: Quat::IDENTITY,
        s: Vec3::ONE,
    };
    fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.s, self.q, self.p)
    }
    fn child(self, r: Self) -> Self {
        Self {
            p: self.q * (self.s * r.p) + self.p,
            q: (self.q * r.q).normalize(),
            s: self.s * r.s,
        }
    }
    fn follow(self, links: &[Local]) -> Result<Self, String> {
        if links.len() > 128 {
            return Err("Placement chain too deep".into());
        }
        let mut parent = Self::ID;
        for step in links {
            let [x, angles, s] = step.trs;
            let [pitch, yaw, roll] = angles.map(f32::to_radians);
            let local = Self {
                p: Vec3::from_array(x),
                s: Vec3::from_array(s),
                q: Quat::from_rotation_z(yaw)
                    * Quat::from_rotation_y(-pitch)
                    * Quat::from_rotation_x(-roll),
            };
            parent = parent.child(local);
            if step.absolute & 1 != 0 {
                parent.p = local.p
            }
            if step.absolute & 2 != 0 {
                parent.q = local.q
            }
            if step.absolute & 4 != 0 {
                parent.s = local.s
            }
            if step.absolute > 7 {
                return Err("Invalid component transform flags".into());
            }
        }
        let placed = self.child(parent);
        if !placed.matrix().is_finite() || placed.p.abs().max_element() > 1.0e10_f32 {
            return Err("Non-finite or out-of-world placement".into());
        }
        Ok(placed)
    }
}
/// Resolve a sign in a mounted level. All external placement parents have
/// already been evaluated by the compiler. Keep this in the same basis as meshes.
pub fn world_sign_matrix(parent: &IrNode, chain: &serde_json::Value) -> Result<Mat4, String> {
    let world = read_matrix(
        parent
            .properties
            .get("world_cm")
            .ok_or("Missing level transform")?,
    )?;
    let local: Vec<Local> = serde_json::from_value(chain.clone()).map_err(|e| e.to_string())?;
    Ok(basis() * world * Frame::ID.follow(&local)?.matrix())
}
pub fn basis() -> Mat4 {
    Mat4::from_cols(-Vec4::Z * 0.01, Vec4::X * 0.01, Vec4::Y * 0.01, Vec4::W)
}
pub fn world_position(ue_cm: Vec3) -> Vec3 {
    basis().transform_point3(ue_cm)
}
fn fields<const N: usize>(pairs: [(&str, IrValue); N]) -> Fields {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}
fn id(a: u32) -> IrValue {
    IrValue::I64(i64::from(a))
}
fn string(s: &str) -> IrValue {
    IrValue::String(s.to_owned())
}
fn text<'a>(n: &'a IrNode, k: &str) -> Option<&'a str> {
    if let Some(IrValue::String(v)) = n.properties.get(k) {
        Some(v)
    } else {
        None
    }
}
fn num(n: &IrNode, k: &str) -> Result<u32, String> {
    if let Some(IrValue::I64(v)) = n.properties.get(k)
        && let Ok(w) = u32::try_from(*v)
    {
        return Ok(w);
    }
    Err(format!("Missing numeric field {} on {}", k, n.name))
}
fn matrix(m: Mat4) -> IrValue {
    IrValue::Array(
        m.to_cols_array()
            .into_iter()
            .map(|v| IrValue::F64(f64::from(v)))
            .collect(),
    )
}
fn read_matrix(v: &IrValue) -> Result<Mat4, String> {
    let IrValue::Array(row) = v else {
        return Err("Missing matrix".into());
    };
    let mut flat = [0.; 16];
    if row.len() != flat.len() {
        return Err("Need 16 matrix components".into());
    }
    for (slot, item) in flat.iter_mut().zip(row) {
        let IrValue::F64(n) = item else {
            return Err("Non-number in transform".into());
        };
        *slot = *n as f32;
    }
    let m = Mat4::from_cols_array(&flat);
    if !m.is_finite() || m.row(3) != Vec4::W {
        return Err("Invalid affine transform".into());
    }
    Ok(m)
}
fn add(
    scene: &mut IrScene,
    parent: Option<NodeId>,
    name: &str,
    kind: &str,
    group: &str,
    properties: Fields,
) -> Result<NodeId, String> {
    if scene.nodes.len() >= MAX_NODES || name.len() > 4096 || kind.is_empty() || kind.len() > 512 {
        return Err("Invalid scene node or node count".into());
    }
    let id = NodeId::new(scene.nodes.len() as u32 + 1, 1).ok_or("Invalid node id")?;
    scene.nodes.insert(
        id,
        IrNode {
            id,
            parent,
            name: name.to_owned(),
            class_name: kind.to_owned(),
            instance_scene: None,
            groups: vec![group.to_owned()],
            properties,
        },
    );
    Ok(id)
}
type FileStamp = (u64, Option<u128>);

const COMMON_GAME_ID_FILES: [&str; 17] = [
    "gameplay/input.json",
    "items.json",
    "play.json",
    "routes.json",
    "interactions.json",
    "survival.json",
    "progress.json",
    "skill-scaling.json",
    "narrative.json",
    "building.json",
    "motion/wearable-slots.json",
    "fixtures.json",
    "event-relays.json",
    "profile.json",
    "practice.json",
    "scene/collision.json",
    "scene/mesh-bounds.json",
];

fn file_stamp(file: &Path) -> Result<FileStamp, String> {
    let meta = std::fs::metadata(file).map_err(|e| format!("{}  {e}", file.display()))?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    Ok((meta.len(), mtime_ns))
}

fn stat_files(archive: &Path, files: &[&str]) -> Result<Vec<FileStamp>, String> {
    let mut stamps = Vec::with_capacity(files.len());
    for file in files {
        stamps.push(file_stamp(&archive.join(file))?);
    }
    Ok(stamps)
}

#[derive(Debug, Default)]
struct GameIdCache {
    common: BTreeMap<PathBuf, (Vec<FileStamp>, u64)>,
    per_map: BTreeMap<(PathBuf, u32), (Vec<FileStamp>, Vec<FileStamp>, String)>,
    #[cfg(test)]
    common_hits: AtomicUsize,
    #[cfg(test)]
    map_hits: AtomicUsize,
}

#[derive(Debug)]
pub struct Project {
    tags: Option<tags::MountedTags>,
    version: Option<identity::Version>,
    world_hash: u64,
    game_id_cache: Mutex<GameIdCache>,
    data: Source,
    lookup: BTreeMap<u32, usize>,
    pub menu: u32,
    pub showcase: u32,
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Counts {
    pub levels: usize,
    pub actors: usize,
    pub starts: usize,
    pub pickups: usize,
    pub components: usize,
    pub instances: usize,
    pub unresolved: usize,
    pub collapsed: usize,
    pub splines: usize,
    pub gameplay_classes: usize,
}
#[derive(Debug)]
pub struct World {
    pub scene: IrScene,
    pub counts: Counts,
}
#[derive(Debug, Clone)]
pub struct Arrival {
    pub node: NodeId,
    pub level: u32,
    pub title: String,
    pub tag: String,
    pub position: Vec3,
    pub yaw: f32,
}
#[derive(Debug, Clone)]
pub struct Placement {
    pub node: NodeId,
    pub owner: NodeId,
    pub mesh: u32,
    pub matrix: Mat4,
    pub materials: Vec<u32>,
    pub collision: bool,
}
// Stable local compatibility check. Source authenticity is verified by the
// offline import receipts and the original package SHA-256s.
fn fingerprint(seed: u64, bytes: &[u8]) -> u64 {
    (bytes.len() as u64)
        .to_le_bytes()
        .iter()
        .chain(bytes)
        .fold(seed, |h, v| (h ^ u64::from(*v)).wrapping_mul(0x100000001b3))
}
impl Project {
    fn game_id(&self, archive: &Path, map: u32) -> Result<String, String> {
        let map_files: &[&str] = if map == self.showcase {
            &["scene/terrain.fpl", "scene/travel/atlas.json"]
        } else if map == 8873 {
            &["scene/terrain-8873.fpl"]
        } else {
            &[]
        };
        let common_stamps = stat_files(archive, &COMMON_GAME_ID_FILES)?;
        let map_stamps = stat_files(archive, map_files)?;
        let archive_key = archive.to_path_buf();

        let cached_common = {
            let cache = self
                .game_id_cache
                .lock()
                .map_err(|_| "game_id cache poisoned")?;
            if let Some((cs, ms, id)) = cache.per_map.get(&(archive_key.clone(), map))
                && *cs == common_stamps
                && *ms == map_stamps
            {
                #[cfg(test)]
                cache.map_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(id.clone());
            }
            cache
                .common
                .get(&archive_key)
                .filter(|(cs, _)| *cs == common_stamps)
                .map(|(_, h)| {
                    #[cfg(test)]
                    cache.common_hits.fetch_add(1, Ordering::Relaxed);
                    *h
                })
        };

        let common_hash = if let Some(h) = cached_common {
            h
        } else {
            let mut id = self.world_hash;
            for file in COMMON_GAME_ID_FILES {
                let bytes = bounded(&archive.join(file), 16 << 20)?;
                id = fingerprint(fingerprint(id, file.as_bytes()), &bytes);
            }
            id
        };

        let mut id = common_hash;
        for file in map_files {
            let limit = if file.ends_with(".fpl") {
                64 << 20
            } else {
                1 << 20
            };
            let bytes = bounded(&archive.join(file), limit)?;
            id = fingerprint(fingerprint(id, file.as_bytes()), &bytes);
        }
        let result = format!("{}-{id:016x}", self.data.property_sha256);

        if let Ok(mut cache) = self.game_id_cache.lock() {
            if cached_common.is_none() {
                cache
                    .common
                    .insert(archive_key.clone(), (common_stamps.clone(), common_hash));
            }
            cache
                .per_map
                .insert((archive_key, map), (common_stamps, map_stamps, result.clone()));
        }
        Ok(result)
    }

    #[cfg(test)]
    fn game_id_cache_hits(&self) -> (usize, usize) {
        let cache = self.game_id_cache.lock().unwrap();
        (
            cache.common_hits.load(Ordering::Relaxed),
            cache.map_hits.load(Ordering::Relaxed),
        )
    }
    pub fn mount(archive: &Path) -> Result<Self, String> {
        let mut project = Self::decode(&bounded(&archive.join("scene/world.json"), 128 << 20)?)?;
        project.tags = tags::load(archive, &project)?;
        project.version = identity::mount(archive, &project.data.property_sha256)?;
        signs::apply(archive, &mut project)?;
        loading::apply(archive, &mut project)?;
        Ok(project)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        let data: Source =
            serde_json::from_slice(bytes).map_err(|e| format!("Invalid mounted world   {e}"))?;
        if data.schema != "foreplay.mounted_world/1"
            || data.property_sha256.len() != 64
            || !data.property_sha256.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err("Unsupported project format or provenance".into());
        }
        let mut lookup = BTreeMap::new();
        for (i, map) in data.maps.iter().enumerate() {
            if map.id == 0 || lookup.insert(map.id, i).is_some() {
                return Err("Duplicate or empty map identity".into());
            }
            let mut actors = BTreeSet::new();
            for a in &map.actors {
                if a.owner == 0 || a.id == 0 || !actors.insert((a.owner, a.id)) {
                    return Err(format!("Duplicate actor in {}", map.name));
                }
                if a.pickup.as_ref().is_some_and(|p| {
                    p.quantity == 0
                        || p.id.len() != 24
                        || !p.id.bytes().all(|c| c.is_ascii_hexdigit())
                }) {
                    return Err("Invalid pickup handle".into());
                }
            }
        }
        let root = |key| {
            data.startup
                .get(key)
                .filter(|v| lookup.contains_key(v))
                .copied()
                .ok_or_else(|| format!("Missing startup map {key}"))
        };
        let menu = root("GameDefaultMap")?;
        let showcase = root("ServerDefaultMap")?;
        Ok(Self {
            tags: None,
            version: None,
            world_hash: fingerprint(0xcbf29ce484222325, bytes),
            game_id_cache: Mutex::new(GameIdCache::default()),
            data,
            lookup,
            menu,
            showcase,
        })
    }
    pub fn maps(&self) -> impl Iterator<Item = (u32, &str)> {
        self.data.maps.iter().map(|m| (m.id, m.name.as_str()))
    }
    pub fn resolve(&self, name: &str) -> Result<u32, String> {
        match name {
            "menu" => return Ok(self.menu),
            "showcase" => return Ok(self.showcase),
            _ => {}
        }
        if let Some(id) = self.tags().and_then(|tags| tags.resolve_map(name)) {
            return Ok(id);
        }
        let mut matches = self.maps().filter(|(id, n)| {
            n.eq_ignore_ascii_case(name) || name.parse::<u32>().ok() == Some(*id)
        });
        match (matches.next(), matches.next()) {
            (Some((id, _)), None) => Ok(id),
            _ => Err(format!("Unknown or ambiguous level {name}")),
        }
    }
    fn map(&self, k: u32) -> Result<&Map, String> {
        self.lookup
            .get(&k)
            .map(|&i| &self.data.maps[i])
            .ok_or_else(|| format!("Missing mounted level {k}"))
    }
    pub fn instantiate(&self, key: u32) -> Result<World, String> {
        let mut world = World {
            scene: IrScene::new(self.map(key)?.name.clone()),
            counts: Counts::default(),
        };
        self.expand(&mut world, key, Frame::ID, None, &mut vec![])?;
        Ok(world)
    }
    fn expand(
        &self,
        world: &mut World,
        k: u32,
        parent_frame: Frame,
        parent: Option<NodeId>,
        stack: &mut Vec<u32>,
    ) -> Result<(), String> {
        if stack.len() >= MAX_DEPTH || stack.contains(&k) {
            return Err("Recursive level instance".into());
        }
        let map = self.map(k)?;
        stack.push(k);
        let placement = if parent.is_some() {
            parent_frame.child(Frame {
                p: Vec3::from_array(map.pivot),
                ..Frame::ID
            })
        } else {
            parent_frame
        };
        let mut props = fields([
            ("map_id", id(k)),
            ("source", string(&map.source)),
            ("mode_id", id(map.mode_id)),
            ("mode", string(&map.mode)),
            ("world_cm", matrix(placement.matrix())),
        ]);
        if let Some((alias, _)) = self
            .tags()
            .and_then(|t| t.map_aliases().find(|(_, id)| *id == k))
        {
            props.insert("playable_map".into(), string(alias));
        }
        if let Some(class) = self.data.classes.get(&map.mode) {
            if class.id != map.mode_id {
                return Err("Inconsistent game mode".into());
            }
            for (role, (name, object)) in &class.framework {
                props.insert(role.clone(), string(name));
                props.insert(format!("{role}_id"), id(*object));
            }
        }
        if let Some(v) = self.data.startup.get("GameInstanceClass") {
            props.insert("GameInstanceClass_id".into(), id(*v));
        }
        let level = add(
            &mut world.scene,
            parent,
            &map.name,
            "Node3D",
            "mounted_level",
            props,
        )?;
        world.counts.levels += 1;
        for a in &map.actors {
            let transform = placement.follow(&a.chain)?;
            let mut props = fields([
                ("class_id", id(a.class_id)),
                ("package_id", id(a.owner)),
                ("export_id", id(a.id)),
                ("map_id", id(k)),
                ("guid", string(&a.guid)),
                ("fields", string(&a.fields.to_string())),
                (
                    "position",
                    IrValue::Vec3(world_position(transform.p).to_array()),
                ),
                ("world_cm", matrix(transform.matrix())),
                (
                    "tags",
                    IrValue::Array(a.tags.iter().map(|tag| string(tag)).collect()),
                ),
                ("hidden", IrValue::Bool(a.hidden)),
            ]);
            if let Some(tags) = self.tags() {
                tags.annotate(a, &mut props);
            }
            if let Some(item) = &a.pickup {
                props.insert("item_id".into(), string(&item.id));
                props.insert("row_name".into(), string(&item.row));
                props.insert("quantity".into(), id(item.quantity));
                world.counts.pickups += 1;
            }
            if let Some(tag) = &a.start {
                props.insert("start_tag".into(), string(tag));
                world.counts.starts += 1;
            }
            let owner = add(
                &mut world.scene,
                Some(level),
                &a.name,
                &a.kind,
                "mounted_actor",
                props,
            )?;
            world.counts.actors += 1;
            if a.class_id != 0 {
                world.counts.gameplay_classes += 1
            }
            if a.child != 0 {
                self.expand(world, a.child, transform, Some(owner), stack)?
            }
            if a.hidden || a.kind == "WorldPartitionHLOD" {
                continue;
            }
            for part in a.parts.iter().filter(|p| !p.hidden) {
                if part.mesh == 0 {
                    if !part.source.is_empty() {
                        world.counts.unresolved += 1
                    }
                    continue;
                }
                let m = basis() * placement.follow(&part.chain)?.matrix();
                let mut batch = Vec::new();
                let single = [Mat4::IDENTITY.to_cols_array()];
                for inst in part.instances.as_deref().unwrap_or(&single) {
                    let m = m * Mat4::from_cols_array(inst);
                    if !m.is_finite() || m.row(3) != Vec4::W {
                        return Err("Invalid component placement".into());
                    }
                    if m.determinant().abs() < 1e-17 {
                        world.counts.collapsed += 1;
                        continue;
                    }
                    world.counts.instances += 1;
                    if world.counts.instances > MAX_INSTANCES {
                        return Err("Instance limit exceeded".into());
                    }
                    batch.push(matrix(m));
                }
                if batch.is_empty() {
                    continue;
                }
                let target = if part.spline_id != 0 {
                    world.counts.splines += 1;
                    2_000_000u32
                        .checked_add(part.spline_id)
                        .ok_or("Spline identity overflow")?
                } else {
                    part.mesh
                };
                let props = fields([
                    ("mesh_id", id(target)),
                    ("source_mesh_id", id(part.mesh)),
                    ("export_id", id(part.id)),
                    (
                        "collision",
                        IrValue::Bool(part.collision && a.pickup.is_none()),
                    ),
                    (
                        "material_ids",
                        IrValue::Array(part.materials.iter().map(|&x| id(x)).collect()),
                    ),
                    ("placements", IrValue::Array(batch)),
                ]);
                add(
                    &mut world.scene,
                    Some(owner),
                    &format!("Mesh {}", part.id),
                    "MultiMeshInstance3D",
                    "mounted_mesh",
                    props,
                )?;
                world.counts.components += 1;
            }
        }
        stack.pop();
        Ok(())
    }
}

impl World {
    pub fn arrivals(&self) -> Result<Vec<Arrival>, String> {
        let mut out = Vec::with_capacity(self.counts.starts);
        for n in self.scene.nodes.values() {
            let Some(t) = text(n, "start_tag") else {
                continue;
            };
            let matrix = read_matrix(
                n.properties
                    .get("world_cm")
                    .ok_or("Missing spawn transform")?,
            )?;
            let forward = matrix.transform_vector3(Vec3::X);
            out.push(Arrival {
                node: n.id,
                level: num(n, "map_id")?,
                title: n.name.clone(),
                tag: t.into(),
                position: world_position(matrix.w_axis.truncate()),
                yaw: forward.y.atan2(forward.x),
            });
        }
        Ok(out)
    }
    pub fn placements(&self) -> Result<Vec<Placement>, String> {
        let mut out = Vec::with_capacity(self.counts.instances);
        for n in self
            .scene
            .nodes
            .values()
            .filter(|n| n.groups.iter().any(|g| g == "mounted_mesh"))
        {
            let mesh = num(n, "mesh_id")?;
            let owner = n
                .parent
                .filter(|k| self.scene.nodes.contains_key(k))
                .ok_or("Orphan mesh")?;
            let Some(IrValue::Array(items)) = n.properties.get("placements") else {
                return Err("Missing placements".into());
            };
            let Some(IrValue::Array(slots)) = n.properties.get("material_ids") else {
                return Err("Missing slot list".into());
            };
            let materials: Vec<u32> = slots
                .iter()
                .map(|item| match item {
                    IrValue::I64(raw) => u32::try_from(*raw).map_err(|_| "Invalid material handle"),
                    _ => Err("Invalid slot type"),
                })
                .collect::<Result<_, _>>()?;
            let collision = matches!(n.properties.get("collision"), Some(IrValue::Bool(true)));
            if out.len() + items.len() > MAX_INSTANCES {
                return Err("Instance count exceeds budget".into());
            }
            for inst in items {
                out.push(Placement {
                    node: n.id,
                    owner,
                    mesh,
                    matrix: read_matrix(inst)?,
                    materials: materials.clone(),
                    collision,
                })
            }
        }
        Ok(out)
    }
}
impl Placement {
    pub fn draw(&self) -> Draw {
        (self.mesh, self.matrix, self.materials.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centimetres_and_axis_conventions() {
        assert_eq!(
            world_position(Vec3::new(100., 200., 300.)),
            Vec3::new(2., 3., -1.)
        );
        let local = |p: [f32; 3], flags| Local {
            trs: [p, [0., 90., 0.], [1.; 3]],
            absolute: flags,
        };
        let a = local([100., 0., 0.], 0);
        let mut b = local([100., 0., 0.], 0);
        let f = Frame::ID.follow(&[a.clone(), b.clone()]).unwrap();
        assert!(f.p.distance(Vec3::new(100., 100., 0.)) < 0.001);
        b.absolute = 1;
        let f = Frame::ID.follow(&[a, b]).unwrap();
        assert_eq!(f.p, Vec3::X * 100.);
        assert_eq!(read_matrix(&matrix(f.matrix())).unwrap(), f.matrix());
    }
    #[test]
    fn rejects_recursive_level_and_actor_duplicates() {
        let json = serde_json::json!({
            "schema":"foreplay.mounted_world/1","property_sha256":"0".repeat(64),
            "startup":{"GameDefaultMap":7,"ServerDefaultMap":7},
            "classes":{},"maps":[{"id":7,"mode_id":0,"mode":"","source":"room","pivot":[1.,0.,0.],"name":"room","actors":[{
                "owner":7,"id":6,"class":"LevelInstance","class_id":0,"name":"root","guid":"","tags":[],
                "start":null,"child":7,"hidden":false,"pickup":null,"chain":[],"fields":{},"parts":[]}]}]
        });
        let proj = Project::decode(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert!(proj.instantiate(7).unwrap_err().contains("Recursive"));
        let mut wrong = json;
        let actor = wrong["maps"][0]["actors"][0].clone();
        wrong["maps"][0]["actors"]
            .as_array_mut()
            .unwrap()
            .push(actor);
        assert!(Project::decode(&serde_json::to_vec(&wrong).unwrap()).is_err());
    }

    #[test]
    fn game_id_cache_reuses_and_invalidates_on_file_change() {
        let dir = std::env::temp_dir().join(format!(
            "fp-game-id-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        for file in COMMON_GAME_ID_FILES {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"{}").unwrap();
        }
        for file in ["scene/terrain.fpl", "scene/travel/atlas.json", "scene/terrain-8873.fpl"] {
            let path = dir.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"terrain").unwrap();
        }

        let json = serde_json::json!({
            "schema":"foreplay.mounted_world/1","property_sha256":"0".repeat(64),
            "startup":{"GameDefaultMap":7,"ServerDefaultMap":7},
            "classes":{},"maps":[{"id":7,"mode_id":0,"mode":"","source":"room","pivot":[0.,0.,0.],"name":"room","actors":[]}]
        });
        let proj = Project::decode(&serde_json::to_vec(&json).unwrap()).unwrap();

        let id1 = proj.game_id(&dir, 7).unwrap();
        assert_eq!(proj.game_id_cache_hits(), (0, 0));

        // Repeat call hits full per-map cache.
        let id2 = proj.game_id(&dir, 7).unwrap();
        assert_eq!(id1, id2);
        assert_eq!(proj.game_id_cache_hits(), (0, 1));

        // Switching map reuses the 17-file common hash cache.
        let id_8873 = proj.game_id(&dir, 8873).unwrap();
        assert_ne!(id_8873, id1);
        assert_eq!(proj.game_id_cache_hits(), (1, 1));

        // Mutating a common JSON file invalidates both caches immediately.
        std::fs::write(dir.join("items.json"), br#"{"changed":true}"#).unwrap();
        let id3 = proj.game_id(&dir, 7).unwrap();
        assert_ne!(id3, id1);
        assert_eq!(proj.game_id_cache_hits(), (1, 1));

        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    #[ignore = "requires the user's private mounted source receipts"]
    fn private_world() {
        let archive = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").expect("set archive path");
        let root = Path::new(&archive);
        let project = Project::mount(root).unwrap();
        assert_eq!(project.maps().count(), 71);
        for (id, name) in project.maps() {
            let map = project
                .instantiate(id)
                .unwrap_or_else(|err| panic!("{name}   {err}"));
            let placements = map.placements().unwrap();
            assert_eq!(placements.len(), map.counts.instances);
            assert!(placements.iter().all(|m| m.matrix.inverse().is_finite()));
            if id == project.showcase {
                let starts = map.arrivals().unwrap();
                let start = starts
                    .iter()
                    .find(|p| p.tag == "CoreCentralStation")
                    .unwrap();
                println!("Showcase {:?}, station {:?}", map.counts, start);
                assert_eq!(
                    (
                        map.counts.levels,
                        map.counts.actors,
                        starts.len(),
                        map.counts.pickups
                    ),
                    (60, 6441, 52, 387)
                );
                assert!((start.position - Vec3::new(84.4344, 6.175, -198.6063)).length() < 0.0001);
                assert!((start.yaw.to_degrees() - 36.57468).abs() < 0.0001);
                assert_eq!(map.counts.instances + map.counts.collapsed, 16_002);
                assert_eq!(map.counts.splines, 1127);
            }
        }
    }
}
