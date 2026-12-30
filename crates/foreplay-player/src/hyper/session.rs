// SPDX-License-Identifier: MPL-2.0
//! Fixed-step native game loop for a supplied project. The map picker is a
//! development tool, distinct from the authored menu. Checkpoints retain mutable state.
//! Short command replays remain a separate verification path.
mod open_spawn;
pub use open_spawn::{OpenSpawn, SpawnChoice};
mod pooling;
pub use pooling::{PoolDisplay, PoolMark};
mod hearth;
mod replication;
pub use replication::{Replica, ReplicaTracker};
pub(crate) mod exhibits;
mod paint;
mod transfer;
pub use transfer::Transfer;
mod cable;
mod palette;
mod ping;
mod village;
pub use palette::PaletteView;
mod focus;
pub use focus::FocusView;
mod distance;
mod outliner;
pub use distance::ProximityDisplay;
#[path = "../hyper_roam.rs"]
pub mod roam;
pub use roam::LeaderHint;
mod swimming;
pub use swimming::swimming_tour;
mod catch;
mod gates;
mod roll;
mod sliding;
mod training;
pub use gates::GateView;
mod starwheel;
pub use starwheel::StarwheelView;
mod regions;
pub use regions::{RegionChange, RegionView, RouteView};
mod steed;
pub use steed::Steed;
mod homestead;
mod level_clock;
mod wayfarer;
pub use crate::hyper_play::{FieldHint, FieldKind, FieldSite};
pub use training::{catch_tour, roll_tour, sliding_tour, trail_tour, training_tour};
mod checkpoint;
use super::{Arrival, Counts, Placement, Project, World, ground::Ground};
use crate::hyper_play::{PlayInput, PlayState};
use bevy_math::{Vec2, Vec3};
use cable::{Cable, Ride};
pub use checkpoint::SaveInfo;
use foreplay_ir::{IrValue, NodeId};
use foreplay_physics::expedition::{Expedition, Input, Mode, RADIUS, Traversal};
use foreplay_platform::save_slot::SaveSlot;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use foreplay_core::mounted_input::InputMap;
use foreplay_physics::expedition::MovementTuning;
#[derive(Debug, Clone, Copy)]
pub struct Tuning {
    pub jet_enabled: bool,
    pub jet_speed: f32,
    pub jet_time: f32,
    pub walk: f32,
    pub jog: f32,
    pub sprint: f32,
    pub acceleration: f32,
    pub fov: f32,
    pub first_fov: f32,
    pub min_zoom: f32,
    pub max_zoom: f32,
    pub zoom_step: f32,
    pub left: f32,
    pub right: f32,
}
pub fn load_input_map(dir: &Path) -> Result<InputMap, String> {
    let bytes = super::bounded(&dir.join("gameplay/input.json"), 8 << 20)?;
    super::decode_gameplay_enums(&bytes).map_err(|e| format!("gameplay/input.json: {e}"))
}
impl Tuning {
    fn load(dir: &Path) -> Result<Self, String> {
        let m = load_input_map(dir)?;
        let get = |k: &str| -> Result<f32, String> {
            m.default_value("AC_CH_Extended_Movement", k)
                .and_then(|x| x.number())
                .map(|a| a as f32)
                .filter(|a| a.is_finite())
                .ok_or_else(|| format!("Missing inherited character setting {k}"))
        };
        let jet = |key| {
            m.default_value("AC_Jetpack", key)
                .and_then(|v| v.number())
                .map(|n| n as f32)
                .ok_or("Missing jetpack parameter")
        };
        let t = Self {
            jet_enabled: m
                .default_value("AC_Jetpack", "Allow Jetpack")
                .and_then(|v| v.boolean())
                .unwrap_or(false),
            jet_speed: jet("Jetpack Vertical Speed")? * 0.01,
            jet_time: jet("Jetpack_Thruster_Time_Max")?,
            walk: get("Walking_Speed")? * 0.01,
            jog: get("Jogging_Speed")? * 0.01,
            sprint: get("Sprinting_Speed")? * 0.01,
            acceleration: get("Default Acceleration")? * 0.01,
            fov: get("Original Field Of View Third Person Camera")?,
            first_fov: get("Original Field Of View First Person Camera")?,
            min_zoom: get("Maximum Zoom in Distance")? * 0.01,
            max_zoom: get("Maximum Zoom out Distance")? * 0.01,
            zoom_step: get("Zoom Step")? * 0.01,
            left: get("Shoulder_Camera_Location_Left.Y")? * 0.01,
            right: get("Shoulder_Camera_Location_Right.Y")? * 0.01,
        };
        if t.min_zoom <= 0.
            || t.max_zoom < t.min_zoom
            || t.max_zoom > 20.
            || !(20.0..160.).contains(&t.fov)
            || !(20.0..160.).contains(&t.first_fov)
        {
            return Err("Invalid camera settings".into());
        }
        Ok(t)
    }
}
// Mirrors AC_TraversalTracer, SandboxCharacter_CMC::CharMoveComp
// and BP_MM_HyperSwimming. Legacy mounts keep their former controls.
#[derive(Debug, Copy, Clone, Deserialize)]
struct Movement {
    poles: [[f32; 3]; 2],
    width: f32,
    depth: f32,
    lateral: f32,
    crouch_height: f32,
    walk: [f32; 3],
    crouch: [f32; 3],
    swim: [f32; 2],
    #[serde(skip)]
    signature: u64,
}
impl Movement {
    fn load(dir: &Path) -> Result<Option<Self>, String> {
        let file = dir.join("motion/traversal.json");
        if !file.try_exists().map_err(|e| e.to_string())? {
            return Ok(None);
        }
        let raw = super::bounded(&file, 64 << 10)?;
        let mut m: Self = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if !(0.66..=1.5).contains(&m.width)
            || !(0.33..=0.7).contains(&m.depth)
            || !(0.1..=1.5).contains(&m.lateral)
            || !(1.0..=1.6).contains(&m.crouch_height)
            || !m
                .walk
                .into_iter()
                .chain(m.crouch)
                .chain(m.swim)
                .all(|v| (0.2..=7.).contains(&v))
            || m.swim[1] < m.swim[0]
        {
            return Err("Invalid movement tuning".into());
        }
        m.signature = super::fingerprint(0xcbf29ce484222325, &raw);
        Ok(Some(m))
    }
}
const LIMIT: u32 = 120 * 60 * 60;
const SEGMENTS: usize = 65536;
pub const JUMP: u32 = 1;
pub const SPRINT: u32 = 2;
pub const VAULT: u32 = 4;
pub const CAMERA: u32 = 8;
pub const INTERACT: u32 = 16;
pub const ALTERNATE: u32 = 32;
pub const CONFIRM: u32 = 64;
pub const PREVIOUS: u32 = 128;
pub const NEXT: u32 = 256;
pub const BACK: u32 = 512;
pub const INVENTORY: u32 = 1024;
pub const QUESTS: u32 = 2048;
pub const CRAFT: u32 = 4096;
pub const MOUNT: u32 = 8192;
pub const SHOULDER: u32 = 16384;
pub const REAR: u32 = 32768;
pub const CROUCH: u32 = 65536;
pub const JET: u32 = 1 << 17;
pub const LIFT: u32 = 1 << 18;
pub const WALK: u32 = 1 << 19;
pub const BUILD: u32 = 1 << 20;
pub const GUEST: u32 = 1 << 21;
pub const PROFILE: u32 = 1 << 22;
/// Marks an active room. A guest reads the host circuit. Older pickup-only guest replays continue
/// using their own pressure checks when this bit is absent.
pub const MIRROR_CIRCUIT: u32 = 1 << 23;
/// Host-only local mask computed from mounted trigger volumes, never from
/// a peer-provided button field. Eight distinct volumes fit a command.
pub const PLATE_SHIFT: u32 = 24;

#[derive(Default, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Command {
    pub movement: [f32; 3],
    pub look: [f32; 2],
    pub buttons: u32,
    /// 1–9 inventory and 17 focus. Wayfarer permits 10–12 class, 13–16
    /// spell, 18 light pulse, 19 field action and 20 leader signal.
    pub slot: u8,
    pub arrival: Option<u32>,
}
impl Command {
    fn valid(self) -> bool {
        self.movement.iter().all(|x| x.is_finite() && x.abs() <= 1.)
            && self.look.iter().all(|x| x.is_finite() && x.abs() <= 4.)
            && (self.buttons & GUEST == 0 || self.buttons >> PLATE_SHIFT == 0)
            && self.slot <= 21
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
enum Remote {
    Join {
        feet: [f32; 3],
        yaw: f32,
    },
    Pickup {
        node: NodeId,
        reward: bool,
    },
    Control {
        feet: [f32; 3],
        node: NodeId,
        expected: bool,
    },
    Fixtures(Vec<u8>),
    QuestMode(bool),
    Quest {
        feet: [f32; 3],
        target: NodeId,
        action: crate::hyper_play::RoomQuestAction,
    },
    QuestPickup {
        feet: [f32; 3],
        node: NodeId,
    },
}
const MAX_REMOTE: usize = 4096;

#[derive(Debug, Serialize, Deserialize)]
struct Snapshot {
    version: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    level_clock_v1: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    perspective_v1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    world_line_v1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    palette_v1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    village_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exhibits_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paint_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replication_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pooling_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    queue_v1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    batch_delivery_v1: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cinema_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    roster_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    food_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    market_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fuel_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recovery_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pack_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sliding_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    catch_v1: Option<(u64, u32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    roll_v1: Option<(u64, u32)>,
    source: String,
    map: u32,
    start: u32,
    tick: u32,
    digest: u64,
    runs: Vec<(u32, Command)>,
    network: Vec<(u32, Remote)>,
}
#[derive(Debug)]
pub struct Campaign {
    residents: roam::Population,
    survey: Option<ping::Survey>,
    focus: focus::Focus,
    palette: palette::Palette,
    outliner: Option<outliner::Outliner>,
    distance: Option<distance::Field>,
    pub tuning: Tuning,
    motion: Option<Movement>,
    slide: sliding::Drive,
    catch: Option<catch::Probe>,
    roll: roll::Roll,
    gates: Option<gates::Gates>,
    wheel_rules: Option<starwheel::Rules>,
    wheel: Option<starwheel::Run>,
    districts: regions::Districts,
    steed: Option<Steed>,
    cable: Option<Cable>,
    ride: Option<Ride>,
    pub world: World,
    pub placements: Vec<Placement>,
    pub arrivals: Vec<Arrival>,
    pub atlas: Option<super::travel::Atlas>,
    pub map: u32,
    pub player: Expedition,
    pub floor: Ground,
    pub extra_floor: Option<fn(f32, f32, f32) -> Option<f32>>,
    pub play: PlayState,
    pub tick: u32,
    pub yaw: f32,
    pub side: f32,
    pub jet: bool,
    pub last_command: Command,
    pub rear: bool,
    pub current: usize,
    pub water: Option<(usize, f32, f32)>,
    pools: Vec<swimming::Pool>,
    pub pickup_parts: Vec<(usize, NodeId)>,
    dir: PathBuf,
    source: String,
    first: usize,
    history: Vec<(u32, Command)>,
    doors: Option<transfer::Doors>,
    village: Option<village::Manager>,
    exhibits: Option<exhibits::Exhibits>,
    paint: Option<paint::Paint>,
    replication: Option<replication::Triggers>,
    replication_from: u32,
    pooling: Option<pooling::Pools>,
    pooling_from: u32,
    paint_from: u32,
    exhibits_from: u32,
    village_from: u32,
    perspective_from: u32,
    world_line_from: u32,
    queue_from: u32,
    batch_delivery_from: u32,
    cinema_from: u32,
    roster_from: u32,
    food_from: u32,
    market_from: u32,
    fuel_from: u32,
    recovery_from: u32,
    pack_from: u32,
    network: Vec<(u32, Remote)>,
    overflow: bool,
    revision: Option<u64>,
}
fn station(s: &Arrival, t: &str) -> bool {
    t.eq_ignore_ascii_case(&s.title)
        || (!t.is_empty() && s.tag.eq_ignore_ascii_case(t))
        || t.parse::<u32>().ok() == Some(s.level)
}
/// Lightweight mutable gameplay state captured before releasing world memory
/// so a failed `swap_scene_level` restores unsaved progress onto the reloaded map.
pub struct SwapState {
    source: String,
    map: u32,
    first: usize,
    current: usize,
    tick: u32,
    player: Expedition,
    ride: Option<Ride>,
    steed: Option<Steed>,
    wheel: Option<starwheel::Run>,
    gate: Option<gates::Run>,
    sliding: Option<(u64, sliding::State)>,
    roll: Option<(u64, roll::Active)>,
    yaw: f32,
    side: f32,
    jet: bool,
    rear: bool,
    command: Command,
    water: Option<(usize, f32, f32)>,
    play: crate::hyper_play::PlaySnapshot,
    residents: roam::Snapshot,
    outline: Option<u8>,
    distance: Option<distance::Snapshot>,
    village: Option<(u64, u8)>,
    exhibits: Option<(u64, exhibits::State)>,
    paint: Option<paint::Journal>,
    replication: Option<(u64, ReplicaTracker)>,
    focus: Option<focus::State>,
    palette: Option<palette::State>,
    pooling: Option<pooling::Snapshot>,
    visits: Option<transfer::Visits>,
    history: Vec<(u32, Command)>,
    network: Vec<(u32, Remote)>,
    overflow: bool,
    revision: Option<u64>,
    replication_from: u32,
    pooling_from: u32,
    paint_from: u32,
    exhibits_from: u32,
    village_from: u32,
    perspective_from: u32,
    world_line_from: u32,
    queue_from: u32,
    batch_delivery_from: u32,
    cinema_from: u32,
    roster_from: u32,
    food_from: u32,
    market_from: u32,
    fuel_from: u32,
    recovery_from: u32,
    pack_from: u32,
    wayfarer: bool,
    level_clock: bool,
    extra_floor: Option<fn(f32, f32, f32) -> Option<f32>>,
    digest: u64,
}

impl std::fmt::Debug for SwapState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapState")
            .field("map", &self.map)
            .field("tick", &self.tick)
            .field("position", &self.player.position)
            .field("history_len", &self.history.len())
            .field("network_len", &self.network.len())
            .field("digest", &self.digest)
            .finish()
    }
}

impl Campaign {
    /// Captures mutable gameplay state before `release_world_memory()` so a
    /// failed scene swap can restore unsaved progress onto the reloaded map.
    /// Moves `history` and `network` out without copying them.
    pub fn capture_swap_state(&mut self) -> SwapState {
        let digest = self.digest();
        SwapState {
            source: self.source.clone(),
            map: self.map,
            first: self.first,
            current: self.current,
            tick: self.tick,
            player: self.player,
            ride: self.ride,
            steed: self.steed_state(),
            wheel: self.wheel,
            gate: self.gates.as_ref().and_then(gates::Gates::state),
            sliding: self.slide.record(),
            roll: self.roll.record(),
            yaw: self.yaw,
            side: self.side,
            jet: self.jet,
            rear: self.rear,
            command: self.last_command,
            water: self.water,
            play: self.play.snapshot(),
            residents: self.residents.snapshot(),
            outline: self.outliner.as_ref().map(|o| o.state),
            distance: self.distance_snapshot(),
            village: self.village_snapshot(),
            exhibits: self.exhibit_snapshot(),
            paint: self.paint_snapshot(),
            replication: self.replica_snapshot(),
            focus: self.focus_snapshot(),
            palette: self.palette_snapshot(),
            pooling: self.pooling_snapshot(),
            visits: self.visits(),
            history: std::mem::take(&mut self.history),
            network: std::mem::take(&mut self.network),
            overflow: self.overflow,
            revision: self.revision,
            replication_from: self.replication_from,
            pooling_from: self.pooling_from,
            paint_from: self.paint_from,
            exhibits_from: self.exhibits_from,
            village_from: self.village_from,
            perspective_from: self.perspective_from,
            world_line_from: self.world_line_from,
            queue_from: self.queue_from,
            batch_delivery_from: self.batch_delivery_from,
            cinema_from: self.cinema_from,
            roster_from: self.roster_from,
            food_from: self.food_from,
            market_from: self.market_from,
            fuel_from: self.fuel_from,
            recovery_from: self.recovery_from,
            pack_from: self.pack_from,
            wayfarer: self.play.wayfarer_enabled(),
            level_clock: self.play.player_level_clock(),
            extra_floor: self.extra_floor,
            digest,
        }
    }

    /// Restores mutable gameplay state captured by `capture_swap_state()` onto
    /// a freshly opened campaign for the same source and map.
    pub fn restore_swap_state(
        &mut self,
        project: &Project,
        saved: SwapState,
    ) -> Result<(), String> {
        if self.source != saved.source || self.map != saved.map {
            return Err("Swap rollback campaign does not match source or map".into());
        }
        if saved.wayfarer && !self.play.wayfarer_enabled() {
            self.enable_wayfarer(project)?;
        }
        if saved.level_clock && !self.play.player_level_clock() {
            self.enable_player_level_clock()?;
        }
        self.extra_floor = saved.extra_floor;
        self.first = saved.first;
        self.current = saved.current;
        self.tick = saved.tick;
        if let Some(s) = &mut self.survey {
            s.sync(self.tick, &mut self.floor);
        }
        self.player = saved.player;
        self.ride = saved.ride;
        self.slide.restore(saved.sliding)?;
        self.roll.restore(saved.roll)?;
        self.yaw = saved.yaw;
        self.side = saved.side;
        self.jet = saved.jet;
        self.rear = saved.rear;
        self.last_command = saved.command;
        self.water = saved.water;
        self.restore_village(saved.village)?;
        self.restore_exhibits(saved.exhibits)?;
        self.restore_paint(saved.paint)?;
        self.restore_replication(saved.replication)?;
        self.restore_pools(saved.pooling)?;
        self.restore_visits(saved.visits)?;
        self.validate_player()?;
        self.play.restore(saved.play)?;
        self.restore_focus(saved.focus)?;
        if let Some(state) = saved.outline {
            if (state >> 4).count_ones() > 1 {
                return Err("Conflicting outline sensors".into());
            }
            self.outliner.as_mut().ok_or("Missing outliner")?.state = state;
        }
        self.restore_distances(saved.distance)?;
        self.residents.hydrate(saved.residents, self.tick)?;
        self.play.social_focus(self.player.position);
        self.play.camera_focus(self.player.position);
        self.floor.sync(&self.play);
        self.districts
            .advance(self.player.position, self.tick, true);
        self.restore_steed(saved.steed)?;
        self.restore_wheel(saved.wheel)?;
        self.restore_gate(saved.gate)?;
        self.restore_palette(saved.palette)?;
        self.validate_leader()?;
        self.play
            .build_focus(self.player.position, self.player.forward(), &self.floor);
        self.history = saved.history;
        self.network = saved.network;
        self.overflow = saved.overflow;
        self.revision = saved.revision;
        self.replication_from = saved.replication_from;
        self.pooling_from = saved.pooling_from;
        self.paint_from = saved.paint_from;
        self.exhibits_from = saved.exhibits_from;
        self.village_from = saved.village_from;
        self.perspective_from = saved.perspective_from;
        self.world_line_from = saved.world_line_from;
        self.queue_from = saved.queue_from;
        self.batch_delivery_from = saved.batch_delivery_from;
        self.cinema_from = saved.cinema_from;
        self.roster_from = saved.roster_from;
        self.food_from = saved.food_from;
        self.market_from = saved.market_from;
        self.fuel_from = saved.fuel_from;
        self.recovery_from = saved.recovery_from;
        self.pack_from = saved.pack_from;
        if self.digest() != saved.digest {
            return Err("Restored swap gameplay state did not reconcile".into());
        }
        Ok(())
    }

    /// Drops CPU scene, placements, heightfield, colliders, and per-map managers
    /// before constructing a replacement map so two full worlds never coexist in RAM.
    pub fn release_world_memory(&mut self) {
        self.world.scene.nodes = std::collections::BTreeMap::new();
        self.world.counts = Counts::default();
        self.placements = Vec::new();
        self.arrivals = Vec::new();
        self.atlas = None;
        self.floor = Ground::default();
        self.pickup_parts = Vec::new();
        self.pools = Vec::new();
        self.history = Vec::new();
        self.network = Vec::new();
        self.survey = None;
        self.outliner = None;
        self.distance = None;
        self.doors = None;
        self.village = None;
        self.exhibits = None;
        self.paint = None;
        self.replication = None;
        self.pooling = None;
    }

    pub fn open(
        dir: &Path,
        proj: &Project,
        key: u32,
        where_: Option<&str>,
    ) -> Result<Self, String> {
        let mut world = proj.instantiate(key)?;
        let mut village = village::Manager::attach(dir, proj, &mut world)?;
        let mut exhibits = exhibits::Exhibits::attach(dir, proj, &mut world)?;
        let mut placements = world.placements()?;
        if let Some(v) = &mut exhibits {
            v.bind(&placements)?;
        }
        if let Some(v) = &mut village {
            v.bind(&world, &placements)?;
        }
        let pools = swimming::bind(&world)?;
        let mut arrivals = world.arrivals()?;
        let play = PlayState::load(dir, &world.scene)?;
        let gathered: std::collections::BTreeSet<_> = play.gathering_nodes().collect();
        for placement in &mut placements {
            if gathered.contains(&placement.owner) {
                placement.collision = false;
            }
        }
        let mut survey = ping::Survey::load(dir, &world, &placements)?;
        let preview = super::loading::contacts(proj, key, &placements)?;
        let mut floor = Ground::build_with_marker(
            dir,
            key,
            proj.showcase,
            preview.as_deref().unwrap_or(&placements),
            &play,
            survey.as_ref().and_then(|s| s.part()),
            village.as_ref().map(|v| &v.parts),
        )?;
        if let Some(s) = &mut survey {
            s.sync(0, &mut floor);
        }
        let mut water = None;
        let mut pickup_parts = vec![];
        for (i, p) in placements.iter().enumerate() {
            let owner = &world.scene.nodes[&p.owner];
            if owner.properties.contains_key("item_id") || gathered.contains(&p.owner) {
                pickup_parts.push((i, p.owner))
            }
            if owner.name == "Hyper Water channels" {
                water = Some((i, p.matrix.w_axis.y, p.matrix.x_axis.length() * 50.));
            }
        }
        if arrivals.is_empty() {
            // A standalone child level can have no PlayerStart. Use an explicit
            // inspection spawn so a preview is never counted as authored play.
            let root = world
                .scene
                .nodes
                .keys()
                .next()
                .copied()
                .ok_or("Empty world")?;
            let point = placements
                .iter()
                .find(|n| n.collision)
                .map_or(Vec3::ZERO, |p| p.matrix.w_axis.truncate());
            arrivals.push(Arrival {
                node: root,
                title: "Inspection spawn".into(),
                level: key,
                tag: String::new(),
                position: point + Vec3::Y * 1.5,
                yaw: 0.,
            });
        }
        let atlas = if key == proj.showcase {
            Some(super::travel::Atlas::mount(
                dir,
                key,
                &world,
                &mut arrivals,
            )?)
        } else {
            None
        };
        let first = if let Some(dest) = where_ {
            arrivals
                .iter()
                .position(|a| station(a, dest))
                .ok_or_else(|| format!("Missing player start {dest}"))?
        } else {
            arrivals.iter().position(|s| s.level == key).unwrap_or(0)
        };
        let motion = Movement::load(dir)?;
        let cable = Cable::mount(&world, &floor, motion)?;
        let mut c = Self {
            districts: regions::Districts::mount(
                proj,
                atlas.as_ref(),
                &arrivals,
                &placements,
                dir,
            )?,
            survey,
            focus: focus::Focus::load(&world),
            palette: palette::Palette::load(&world, &placements),
            doors: transfer::Doors::load(dir, proj, key, &world)?,
            paint: paint::Paint::load(dir, proj, key, &world, &placements)?,
            replication: replication::Triggers::load(dir, proj, &world)?,
            replication_from: 0,
            pooling: pooling::Pools::load(dir, proj, &world)?,
            pooling_from: 0,
            paint_from: 0,
            outliner: outliner::Outliner::load(dir, &world, &placements)?,
            distance: distance::Field::load(dir, &world, &placements, &proj.data.property_sha256)?,
            residents: roam::Population::load(dir, &world.scene)?,
            world,
            placements,
            arrivals,
            atlas,
            map: key,
            player: Expedition::new(Vec3::ZERO),
            floor,
            play,
            tick: 0,
            yaw: 0.,
            tuning: Tuning::load(dir)?,
            motion,
            slide: sliding::Drive::load(dir)?,
            catch: catch::Probe::load(dir)?,
            roll: roll::Roll::load(dir)?,
            gates: None,
            wheel_rules: None,
            wheel: None,
            steed: None,
            cable,
            ride: None,
            side: 1.,
            jet: false,
            last_command: Default::default(),
            rear: false,
            current: first,
            water,
            pools,
            pickup_parts,
            dir: dir.into(),
            source: proj.game_id(dir, key)?,
            first,
            history: vec![],
            village,
            exhibits,
            exhibits_from: 0,
            village_from: 0,
            perspective_from: 0,
            world_line_from: 0,
            queue_from: 0,
            batch_delivery_from: 0,
            cinema_from: 0,
            roster_from: 0,
            extra_floor: None,
            food_from: 0,
            market_from: 0,
            fuel_from: 0,
            recovery_from: 0,
            pack_from: 0,
            network: vec![],
            overflow: false,
            revision: None,
        };
        c.arrive(first)?;
        c.districts.advance(c.player.position, c.tick, true);
        Ok(c)
    }
    pub fn counts(&self) -> Counts {
        let mut counts = self.world.counts;
        // Each optional tide gate contributes one retained frame and leaf.
        // Moving the leaf substitutes its draw without adding a placement.
        counts.instances += 2 * self.gates().count();
        counts
    }
    pub fn arrival(&self) -> &Arrival {
        &self.arrivals[self.current]
    }
    pub fn go_to(&self, name: &str) -> Option<u32> {
        self.arrivals
            .iter()
            .position(|a| station(a, name))
            .map(|i| i as u32)
    }
    pub fn nearest_sign(&self) -> Option<(&str, Vec3)> {
        let here = self.player.position;
        self.world
            .scene
            .nodes
            .values()
            .filter_map(|n| {
                if !matches!(
                    &*n.class_name,
                    "TextRenderActor"
                        | "BP_InformationPoint_C"
                        | "BP_FastTravel_Preset_C"
                        | "LevelInstance"
                ) {
                    return None;
                }
                let IrValue::Vec3(p) = n.properties.get("position")? else {
                    return None;
                };
                let d = Vec3::from_array(*p);
                (here.distance_squared(d) < 900.).then_some((n.name.as_str(), d))
            })
            .min_by(|a, b| {
                a.1.distance_squared(here)
                    .total_cmp(&b.1.distance_squared(here))
            })
    }
    fn arrive(&mut self, i: usize) -> Result<(), String> {
        let s = self.arrivals.get(i).ok_or("Bad arrival")?;
        let p = self.safe_position(s.position, false).unwrap_or(s.position);
        let yaw = s.yaw;
        self.current = i;
        self.play.cancel_respawn();
        self.reset_body(p, yaw);
        Ok(())
    }
    fn safe_position(&self, p: Vec3, check_buildings: bool) -> Option<Vec3> {
        let mut best = None;
        for ring in 0..=8 {
            let n = if ring == 0 { 1 } else { 16 };
            for j in 0..n {
                let (sin, cos) = (std::f32::consts::TAU * j as f32 / n as f32).sin_cos();
                let mut pos = p + Vec3::new(cos, 0., sin) * (ring as f32 * 0.42);
                pos.y = self.floor.floor(pos.x, pos.z, p.y + 0.4);
                if pos.y > -79.
                    && !self.floor.blocked(pos, 0.33)
                    && !self.steed.is_some_and(|s| s.overlaps(pos, RADIUS))
                    && !self
                        .gates
                        .as_ref()
                        .is_some_and(|g| g.blocked(pos, RADIUS, 1.72))
                    && (!check_buildings || !self.play.building_blocked(pos, RADIUS))
                {
                    let error = (p.y - pos.y - 0.92).abs() + ring as f32 * 0.42;
                    if best.is_none_or(|(e, _)| error < e) {
                        best = Some((error, pos));
                    }
                }
            }
            if best.is_some_and(|(e, _)| e < 0.45) {
                break;
            }
        }
        best.map(|(_, q)| q)
    }
    fn reset_body(&mut self, p: Vec3, yaw: f32) {
        self.wheel = None;
        if let Some(s) = &mut self.steed {
            s.parked();
        }
        self.play.reset_action();
        self.ride = None;
        self.slide.state = None;
        self.roll.active = None;
        self.player = Expedition::new(p);
        self.player.yaw = yaw;
        self.player.pitch = -0.12;
        self.yaw = yaw;
    }
    pub fn camera(&self, zoom: f32) -> (Vec3, Vec3) {
        self.camera_facing(zoom, None)
    }
    pub fn camera_facing(&self, zoom: f32, follow: Option<f32>) -> (Vec3, Vec3) {
        let p = self.player.position;
        let forward = follow.filter(|_| !self.player.first_person).map_or_else(
            || self.player.forward(),
            |yaw| Vec3::new(yaw.sin(), -0.23, -yaw.cos()).normalize(),
        );
        let forward = if self.rear {
            Vec3::new(-forward.x, forward.y, -forward.z)
        } else {
            forward
        };
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let low = self.last_command.buttons & CROUCH != 0 && self.player.mode == Mode::Grounded;
        let height = if self.player.mounted {
            1.62
        } else if low {
            self.motion.map_or(1.05, |m| m.crouch_height - 0.15)
        } else if self.player.first_person {
            // CH_Base_Mover's half capsule plus the camera parent height.
            0.86 + 0.80
        } else {
            1.48
        };
        let focus = p + Vec3::Y * height;
        if self.player.first_person {
            // CH_Base_Mover_FP's socket-local translation, approximating the
            // animated socket with the view basis at the body anchor.
            let eye = focus + forward.with_y(0.).normalize_or_zero() * 0.042 + right * 0.032;
            let eye = if self.floor.obstructed(eye) {
                focus
            } else {
                eye
            };
            return (eye, eye + forward);
        }
        let shoulder = right
            * if self.side < 0. {
                self.tuning.left
            } else {
                self.tuning.right
            };
        let boom = if self.player.mounted { 1.25 } else { 1. };
        let desired = -forward * (zoom.clamp(self.tuning.min_zoom, self.tuning.max_zoom) * boom)
            + Vec3::Y * 0.62
            + shoulder;
        // Sample a finite-width boom against the same columns as gameplay.
        // Stop before the near plane enters a narrow wall, then refine the hit.
        let edge = right * 0.075;
        let blocked = |t: f32| {
            let c = focus + desired * t;
            self.floor.obstructed(c)
                || self.floor.obstructed(c + edge)
                || self.floor.obstructed(c - edge)
                || self
                    .gates
                    .as_ref()
                    .is_some_and(|g| g.blocked(c, 0.075, 0.075))
        };
        let samples = (desired.length() / 0.08).ceil().clamp(12., 128.) as u32;
        let mut fraction = 1.;
        for j in 1..=samples {
            let mut hi = j as f32 / samples as f32;
            if blocked(hi) {
                let mut lo = (j - 1) as f32 / samples as f32;
                for _ in 0..4 {
                    let mid = (lo + hi) * 0.5;
                    if blocked(mid) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                fraction = (lo - 0.09 / desired.length().max(0.001)).max(0.);
                break;
            }
        }
        fraction = fraction.min(self.floor.boom_limit(focus, desired));
        (
            focus + desired * fraction,
            focus + forward * 1.35 + shoulder * 0.85,
        )
    }
    /// The guest chooses a collision-free adjacent spawn, never the peer's
    /// exact position. Store the request, so the local world revalidates it
    /// when the save is replayed. Supports joins before the first input.
    pub fn join_near(&mut self, feet: Vec3, yaw: f32) -> Result<(), String> {
        self.network_allowed()?;
        let p = self.spawn_point(feet, yaw)?;
        self.enter_room(feet, yaw, p);
        Ok(())
    }
    /// Install the late-join image before testing adjacent spawn positions.
    /// Failed entries restore collision and avoid changing the replay journal.
    pub fn room_join(&mut self, feet: Vec3, yaw: f32, bytes: &[u8]) -> Result<(), String> {
        self.network_allowed()?;
        let old = self.play.room_fixtures()?;
        if old == bytes {
            return self.join_near(feet, yaw);
        }
        self.play.receive_fixtures(bytes)?;
        self.floor.sync(&self.play);
        let p = match self.spawn_point(feet, yaw) {
            Ok(p) => p,
            Err(reason) => {
                self.play.receive_fixtures(&old)?;
                self.floor.sync(&self.play);
                return Err(reason);
            }
        };
        self.record_remote(Remote::Fixtures(bytes.to_vec()));
        self.enter_room(feet, yaw, p);
        Ok(())
    }
    fn spawn_point(&self, feet: Vec3, yaw: f32) -> Result<Vec3, String> {
        if !feet.is_finite()
            || !yaw.is_finite()
            || feet.abs().max_element() > 20000.
            || yaw.abs() > 100000.
        {
            return Err("Invalid guest entry".into());
        }
        for ring in [1.35, 1.95, 2.55, 3.15] {
            for i in 0..16 {
                let (s, c) = (yaw + std::f32::consts::TAU * i as f32 / 16.).sin_cos();
                let mut p = feet + Vec3::new(c, 0., s) * ring;
                p.y = self.floor.floor(p.x, p.z, feet.y + 0.35);
                if (p.y - feet.y).abs() > 1.25
                    || p.y < -45.
                    || self.floor.blocked(p, 0.36)
                    || self.play.building_blocked(p, 0.36)
                {
                    continue;
                }
                return Ok(p);
            }
        }
        Err("No safe ground near the host".into())
    }
    fn enter_room(&mut self, feet: Vec3, yaw: f32, p: Vec3) {
        self.play.reset_action();
        self.play.freeze_pickups();
        self.ride = None;
        self.slide.state = None;
        self.roll.active = None;
        self.player = Expedition::new(p);
        self.player.yaw = yaw;
        self.player.pitch = -0.12;
        self.yaw = yaw;
        self.jet = false;
        self.rear = false;
        self.record_remote(Remote::Join {
            feet: feet.to_array(),
            yaw,
        });
    }
    /// Network events may occur between input ticks, including immediately
    /// before saving. The input journal preserves their original ordering.
    pub fn shared_pickup(&mut self, node: NodeId, reward: bool) -> Result<(), String> {
        self.network_allowed()?;
        if self.play.taken(node) && self.play.pickup_seconds(node).is_none() {
            return Ok(());
        }
        if reward {
            self.play.award_pickup(node)?
        } else {
            self.play.mark_taken(node)?
        }
        self.record_remote(Remote::Pickup { node, reward });
        Ok(())
    }
    /// Compatibility fingerprint for room discovery, derived from the
    /// same map and gameplay inputs used for checkpoint compatibility.
    pub fn room_id(&self) -> u64 {
        super::fingerprint(0xcbf29ce484222325, self.source.as_bytes())
            ^ self.play.social_id()
            ^ 0x7175_6573_7473_0001
            ^ self.motion.map_or(0, |m| m.signature)
            ^ self.slide.signature
            ^ self.roll.signature
            ^ self.catch.as_ref().map_or(0, |p| p.signature)
            ^ self.replication.as_ref().map_or(0, |v| v.revision)
    }
    /// Host validates proximity, eligibility and the observed state before
    /// operating a single ordinary control. No guest command is executed.
    pub fn room_control(&mut self, feet: Vec3, node: NodeId, expected: bool) -> Result<(), String> {
        self.network_allowed()?;
        if !feet.is_finite() {
            return Err("Invalid room position".into());
        }
        self.play.accept_control(feet, node, expected)?;
        self.floor.sync(&self.play);
        self.record_remote(Remote::Control {
            feet: feet.to_array(),
            node,
            expected,
        });
        Ok(())
    }
    /// Guest receives the already validated local circuit in mounted order.
    /// Ignore duplicate snapshots to keep a short, replayable network journal.
    pub fn room_receive(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.network_allowed()?;
        if self.play.room_fixtures()? != bytes {
            self.play.receive_fixtures(bytes)?;
            self.floor.sync(&self.play);
            self.record_remote(Remote::Fixtures(bytes.to_vec()));
        }
        Ok(())
    }
    pub fn room_quest_mode(&mut self, active: bool) -> Result<(), String> {
        if active {
            self.network_allowed()?;
        }
        if self.play.set_guest_quests(active) {
            self.record_remote(Remote::QuestMode(active));
        }
        Ok(())
    }

    pub fn room_quest(
        &mut self,
        feet: Vec3,
        target: NodeId,
        action: crate::hyper_play::RoomQuestAction,
    ) -> Result<(), String> {
        self.network_allowed()?;
        if !feet.is_finite() {
            return Err("Invalid quest participant position".into());
        }
        self.play.accept_room_quest(feet, target, action)?;
        self.floor.sync(&self.play);
        self.record_remote(Remote::Quest {
            feet: feet.to_array(),
            target,
            action,
        });
        Ok(())
    }

    pub fn room_quest_pickup(&mut self, feet: Vec3, node: NodeId) -> Result<(), String> {
        self.network_allowed()?;
        if self.play.pickup_claim(feet) != Some(node) {
            return Err("Unavailable shared pickup".into());
        }
        self.play.collect_for_room_quests(node)?;
        self.record_remote(Remote::QuestPickup {
            feet: feet.to_array(),
            node,
        });
        Ok(())
    }

    fn end_recording(&mut self) {
        self.overflow = true;
        self.history = Vec::new();
        self.network = Vec::new();
    }
    fn record_remote(&mut self, event: Remote) {
        if !self.overflow {
            if self.network.len() >= MAX_REMOTE {
                self.end_recording()
            } else {
                self.network.push((self.tick, event))
            }
        }
    }
    fn replay_network(&mut self, events: &mut &[(u32, Remote)]) -> Result<(), String> {
        while let Some(&(tick, ref event)) = events.first() {
            if tick != self.tick {
                break;
            }
            match event {
                Remote::Join { feet, yaw } => self.join_near(Vec3::from_array(*feet), *yaw)?,
                Remote::Pickup { node, reward } => self.shared_pickup(*node, *reward)?,
                Remote::Control {
                    feet,
                    node,
                    expected,
                } => self.room_control(Vec3::from_array(*feet), *node, *expected)?,
                Remote::Fixtures(bytes) => self.room_receive(bytes)?,
                Remote::QuestMode(active) => self.room_quest_mode(*active)?,
                Remote::Quest {
                    feet,
                    target,
                    action,
                } => {
                    self.room_quest(Vec3::from_array(*feet), *target, *action)?;
                }
                Remote::QuestPickup { feet, node } => {
                    self.room_quest_pickup(Vec3::from_array(*feet), *node)?
                }
            }
            *events = &events[1..];
        }
        Ok(())
    }
    pub fn step(&mut self, c: Command) -> Result<(), String> {
        if (self.visiting()
            && (c.arrival.is_some()
                || c.buttons & (GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)) != 0))
            || !c.valid()
            || !self.valid_variant(c)
            || !self.play.valid_pressure((c.buttons >> PLATE_SHIFT) as u8)
        {
            return Err("Invalid mounted controls".into());
        }
        let recorded = c;
        let previous_feet = self.player.position;
        if let Some(destination) = c.arrival {
            self.arrive(destination as usize)?;
            self.play.stop_cinema();
        }
        // Keep pressure mirroring and client identity during a local cut.
        self.play.camera_focus(self.player.position);
        // AHyperLoadingPreviewCharacter (HyperLoadingPreviewCharacter.cpp)
        // exposes only locomotion, view axes and jump in the isolated viewport.
        let preview = matches!(self.map, 14009 | 14010);
        let c = if preview {
            if c.buttons & JUMP != 0 && self.player.mode == Mode::Grounded {
                self.player.pad_launch(4.5);
            }
            Command {
                movement: c.movement,
                look: c.look,
                ..Default::default()
            }
        } else if self.play.showing_sequence() {
            Command {
                buttons: c.buttons & (CONFIRM | GUEST | MIRROR_CIRCUIT | (u32::MAX << PLATE_SHIFT)),
                ..Default::default()
            }
        } else if self.tick >= self.perspective_from
            && c.buttons & INTERACT != 0
            && self.play.at_camera_switch()
        {
            Command {
                buttons: (c.buttons & !INTERACT) | CAMERA,
                ..c
            }
        } else {
            c
        };
        let c = self.wheel_input(c);
        let c = self.steed_control(c);
        let c = self.gate_input(c);
        let held = |b| c.buttons & b != 0;
        // Keep the effective stance visible to local and network presentation.
        // Save the raw command in history so an attempted rise is replayable.
        let h = &self.floor;
        let low = self.motion.is_some()
            && !self.player.mounted
            && ((self.player.mode == Mode::Grounded && held(CROUCH))
                || (c.arrival.is_none()
                    && self.last_command.buttons & CROUCH != 0
                    && h.blocked(self.player.position, RADIUS)));
        let painted = c.arrival.is_none() && self.advance_color(c);
        self.last_command = c;
        if low {
            self.last_command.buttons |= CROUCH;
        }
        if held(JET) && self.tuning.jet_enabled {
            self.jet = !self.jet;
        }
        if !self.player.set_jetpack(
            self.jet,
            held(LIFT) && !low,
            self.tuning.jet_speed,
            self.tuning.jet_time,
        ) {
            return Err("Jetpack configuration".into());
        }
        let on_cable = self.step_steed(c) || self.ride_tick(c);
        let mut submerged = false;
        if !on_cable {
            let h = &self.floor;
            let m = &self.player;
            let dir = m.forward().with_y(0.).normalize_or(Vec3::NEG_Z);
            let [x, y, z] = c.movement;
            let mut movement = dir * z + dir.cross(Vec3::Y) * x + Vec3::Y * y;
            let scale = self.play.movement_scale();
            let mut movement_tuning = if preview {
                // Expedition limits airborne acceleration to 7 m/s² (35%).
                MovementTuning {
                    walk: 4.5,
                    sprint: 4.5,
                    acceleration: 20.,
                }
            } else {
                MovementTuning {
                    walk: (if let Some(g) = self.motion
                        && (low || held(WALK))
                    {
                        let speeds = if low { g.crouch } else { g.walk };
                        let along = z / x.hypot(z).max(0.001);
                        let end = if along >= 0. { speeds[0] } else { speeds[2] };
                        speeds[1] + (end - speeds[1]) * along.abs()
                    } else if held(CROUCH | WALK) {
                        self.tuning.walk
                    } else {
                        self.tuning.jog
                    }) * scale,
                    sprint: self.tuning.sprint * scale,
                    acceleration: self.tuning.acceleration,
                }
            };
            let slide = self.slide_command(&mut movement, &mut movement_tuning, low);
            let roll = self.roll_request(&mut movement, &mut movement_tuning);
            let committed = self.rolling() && roll.is_some();
            let heading =
                movement
                    .with_y(0.)
                    .normalize_or(Vec3::new(self.yaw.sin(), 0., -self.yaw.cos()));
            let catch = self.catch_landing(heading);
            let ceiling = catch.map_or(m.position.y + 0.43, |q| q.y + 0.08);
            let previous_mode = self.player.mode;
            let landing = self
                .motion
                .filter(|_| held(VAULT) && !low && !committed && previous_mode == Mode::Grounded)
                .and_then(|g| {
                    h.ledge(
                        m.position,
                        movement.with_y(0.).normalize_or(dir),
                        g.width,
                        g.depth,
                        g.lateral,
                    )
                });
            let height = self
                .motion
                .filter(|_| low)
                .map_or(1.72, |g| g.crouch_height);
            let extra_floor = self.extra_floor;
            let report = self.player.step_with_air_catch(
                Input {
                    movement: if catch.is_some() { heading } else { movement },
                    look: Vec2::from_array(c.look),
                    sprint: held(SPRINT) && !low && !committed,
                    jump: held(JUMP) && !self.jet && !low && !committed,
                    toggle_mount: false,
                    toggle_view: held(CAMERA),
                    vault: catch.is_some() || held(VAULT) && !low && !committed,
                    water: self.water_surface_at(m.position),
                    ..Default::default()
                },
                movement_tuning,
                Traversal {
                    landing: catch.or(landing),
                    swim_speed: self.motion.map(|g| g.swim),
                },
                |x, z| {
                    let base = h.floor(x, z, ceiling);
                    let hint = extra_floor.and_then(|f| f(x, z, ceiling));
                    match (base.is_finite(), hint) {
                        (true, Some(hf)) => base.max(hf),
                        (false, Some(hf)) => hf,
                        _ => base,
                    }
                },
                |p, r| {
                    h.blocked_height(p, r, height)
                        || self.play.building_blocked(p, r)
                        || self.steed.is_some_and(|s| s.overlaps(p, r))
                        || self.gates.as_ref().is_some_and(|g| g.blocked(p, r, height))
                },
            );
            submerged = report.submerged;
            if !report.valid {
                if self.extra_floor.is_some() {
                    self.player.position = previous_feet;
                    self.player.velocity = Vec3::ZERO;
                } else {
                    return Err("Unrepresentable traversal step".into());
                }
            }
            self.slide.state = slide.map(|(state, _)| state);
            if let Some((_, cost)) = slide
                && cost > 0.
            {
                self.play.debit_slide(cost);
            }
            self.finish_roll(roll, report.blocked);
            if c.arrival.is_none() {
                self.play.traversal(previous_mode, self.player.mode);
            }
        } else {
            self.slide.state = None;
        }
        if held(SHOULDER) {
            self.side = -self.side
        }
        self.rear = held(REAR);
        let v = self.player.velocity;
        if let Some((_, heading)) = self.player.ascent() {
            self.yaw = heading.x.atan2(-heading.z);
        } else if !self.rolling() && !self.player.mounted && v.x.hypot(v.z) > 0.05 {
            let strafe = self.motion.is_some()
                && !self.sliding()
                && (low || held(WALK) && !held(SPRINT) || self.player.mode == Mode::Swimming);
            let angle = (if strafe {
                self.player.yaw
            } else {
                v.x.atan2(-v.z)
            }) - self.yaw;
            let limit = if preview {
                540f32.to_radians() / 120.
            } else {
                0.14
            };
            self.yaw += angle.sin().atan2(angle.cos()).clamp(-limit, limit);
        }
        if self.player.position.y < -50. {
            self.arrive(self.current)?
        }
        self.play
            .build_focus(self.player.position, self.player.forward(), &self.floor);
        self.play.suspend_queue(self.tick < self.queue_from);
        self.play
            .suspend_batch_delivery(self.tick < self.batch_delivery_from);
        self.play.suspend_cinema(self.tick < self.cinema_from);
        self.play.suspend_roster(self.tick < self.roster_from);
        self.play.suspend_aging(self.tick < self.food_from);
        self.play.suspend_market(self.tick < self.market_from);
        self.play.suspend_fuel(self.tick < self.fuel_from);
        self.play.suspend_recovery(self.tick < self.recovery_from);
        self.play.suspend_pack(self.tick < self.pack_from);
        let eligible = self.play.start_cycle_tick(
            held(GUEST | MIRROR_CIRCUIT) || c.buttons >> PLATE_SHIFT != 0,
            Some(&self.floor),
        );
        let magic =
            (10..=16).contains(&c.slot) && self.play.walking() && !on_cable && c.arrival.is_none();
        let launch = self.play.step_room_at_depth(
            self.player.position,
            PlayInput {
                use_object: !on_cable && !painted && held(INTERACT),
                alternate: held(ALTERNATE),
                previous: held(PREVIOUS),
                next: held(NEXT),
                confirm: held(CONFIRM),
                back: held(BACK),
                inventory: held(INVENTORY),
                quests: held(QUESTS),
                craft: held(CRAFT),
                build: held(BUILD) && !self.visiting(),
                guest: held(GUEST),
                profile: held(PROFILE),
                single: held(SPRINT),
                selected: (1..=9).contains(&c.slot).then_some(c.slot),
            },
            (c.buttons >> PLATE_SHIFT) as u8,
            held(GUEST) && held(MIRROR_CIRCUIT),
            submerged,
        );
        if self.player.mode == Mode::Swimming
            && let Some((oxygen, maximum)) = self.play.attribute_values("Oxygen")
        {
            // Expedition expresses its indicator in a normalized 30-second
            // range. Mounted rates, thresholds and effects own the gauge.
            self.player.oxygen = (30. * oxygen / maximum).clamp(0., 30.) as f32;
        }
        if magic {
            self.play.wayfarer_input(c.slot);
        }
        self.field_tick(c.slot == 19, !on_cable && c.arrival.is_none());
        self.play.finish_cycle_tick(eligible);
        if self.tick >= self.world_line_from
            && recorded.arrival.is_none()
            && previous_feet.distance_squared(self.player.position) < 0.25
        {
            self.play
                .world_crossing(previous_feet, self.player.position);
        }
        if let Some(speed) = launch {
            self.player.pad_launch(speed);
        }
        self.floor.sync(&self.play);
        if let Some(points) = self.play.take_respawn() {
            let destination = points
                .into_iter()
                .find_map(|(p, yaw)| self.safe_position(p, true).map(|q| (q, yaw)));
            if let Some((p, yaw)) = destination {
                self.reset_body(p, yaw);
                self.play.build_focus(p, self.player.forward(), &self.floor);
            }
            self.play.respawn_result(destination.is_some());
        }
        self.update_village();
        self.update_exhibits();
        self.step_replicas();
        self.step_pools();
        if self.rolling() && !self.can_roll() {
            self.roll.active = None;
        }
        if !self.slide_eligible() {
            self.slide.state = None;
        }
        let loud =
            self.player.velocity.with_y(0.).length_squared() > 16. || self.player.jetpack_active();
        self.signal_leader(c.slot == 20, c.arrival.is_some());
        self.residents
            .tick(&self.floor, &self.play, self.player.position, loud);
        if let Some(o) = &mut self.outliner {
            o.tick(
                self.player.position,
                self.last_command.buttons & CROUCH != 0,
            );
        }
        self.tick = self.tick.saturating_add(1);
        if let Some(field) = &mut self.distance {
            let height = if self.last_command.buttons & CROUCH != 0 {
                self.motion.map_or(0.525, |m| m.crouch_height * 0.5)
            } else {
                0.86
            };
            field.sample(self.tick, &[self.player.position + Vec3::Y * height])
        }
        if let Some(s) = &mut self.survey {
            s.sync(self.tick, &mut self.floor);
        }
        self.districts
            .advance(self.player.position, self.tick, recorded.arrival.is_some());
        self.step_focus(c.slot, c.arrival.is_some());
        self.step_palette(c.slot, c.arrival.is_some());
        if self.overflow {
            return Ok(());
        }
        if self.tick > LIMIT {
            self.end_recording();
            return Ok(());
        }
        if let Some((count, sample)) = self.history.last_mut()
            && *sample == recorded
            && *count < LIMIT
        {
            *count += 1
        } else if self.history.len() < SEGMENTS {
            self.history.push((1, recorded))
        } else {
            self.end_recording();
        }
        Ok(())
    }
    pub fn digest(&self) -> u64 {
        let mut h = self.play.digest();
        for v in self
            .player
            .position
            .to_array()
            .into_iter()
            .chain(self.player.velocity.to_array())
            .chain([
                self.player.yaw,
                self.player.pitch,
                self.yaw,
                self.player.stamina,
                self.player.oxygen,
                self.side,
            ])
        {
            h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
        }
        for v in [
            self.tick,
            self.current as u32,
            self.player.mode as u32,
            self.player.first_person as u32,
            self.player.mounted as u32,
            self.rear as u32,
            self.jet as u32,
            self.player.jetpack_seconds().to_bits(),
        ] {
            h = (h ^ u64::from(v)).wrapping_mul(0x100000001b3);
        }
        if let Some((revision, mask)) = self.village_snapshot()
            && mask != 0
        {
            h = (h ^ revision ^ u64::from(mask)).wrapping_mul(0x100000001b3);
        }
        let h = self.wheel_digest(self.gate_digest(h));
        let h = self.steed_digest(self.roll.digest(self.slide.digest(h)));
        let h = self.paint_digest(self.visit_digest(self.ride_digest(self.exhibit_digest(h))));
        let h = self.palette_digest(h);
        self.leader_digest(self.focus_digest(self.replica_digest(self.pooling_digest(h))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mounted_decimal_input() {
        let input: InputMap = crate::hyper::decode_gameplay_enums(
            br#"{
          "contexts":[],"bindings":[],
          "actions":[{"file_id":4294967295,"name":"Move","dimensions":1,"consume":true,
            "modifiers":[{"kind":"Negate","vector":[-1.00,0.0,0.0]}],"triggers":[]}],
          "defaults":[{"owner_id":1,"owner":"Player","class_name":"Character","components":{},
            "values":{"Speed":1.50,"Code":"01","Enabled":true}}]
        }"#,
        )
        .unwrap();
        assert_eq!(input.actions[0].file_id, u32::MAX);
        assert_eq!(
            input.default_value("Player", "Speed").unwrap().number(),
            Some(1.5)
        );
        assert_eq!(
            input.default_value("Player", "Enabled").unwrap().boolean(),
            Some(true)
        );
        assert!(
            input
                .default_value("Player", "Code")
                .unwrap()
                .number()
                .is_none()
        );
    }

    #[test]
    #[ignore = "needs the mounted project"]
    fn mounted_yard_ledge_and_stance() -> Result<(), String> {
        let dir = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap();
        let root = Path::new(&dir);
        let project = Project::mount(root)?;
        let mut c = Campaign::open(root, &project, project.showcase, None)?;
        let cfg = c.motion.unwrap();
        for (id, target) in [(217, 1.), (245, 2.5)] {
            let part = c
                .placements
                .iter()
                .find(|p| {
                    let node = &c.world.scene.nodes[&p.owner];
                    node.properties.get("package_id") == Some(&IrValue::I64(5434))
                        && node.properties.get("export_id") == Some(&IrValue::I64(id))
                })
                .ok_or("missing authored ledge")?;
            let origin = part.matrix.transform_point3(Vec3::new(50., 50., 0.));
            let mut spot = None;
            let x = part.matrix.x_axis.truncate().normalize();
            let z = part.matrix.y_axis.truncate().normalize();
            for heading in [z, -z, x, -x] {
                for i in 0..130 {
                    let point = origin - heading * (i as f32 * 0.05);
                    let feet = point.with_y(c.floor.floor(point.x, point.z, origin.y + 0.35));
                    if (feet.y - origin.y).abs() > 0.3 || c.floor.blocked(feet, 0.36) {
                        continue;
                    }
                    if let Some(top) =
                        c.floor
                            .ledge(feet, heading, cfg.width, cfg.depth, cfg.lateral)
                        && (top.y - feet.y - target).abs() < 0.15
                    {
                        spot = Some((feet, heading, top));
                        break;
                    }
                }
                if spot.is_some() {
                    break;
                }
            }
            let (feet, dir, end) = spot.ok_or_else(|| format!("ledge {id} {origin:?}"))?;
            let yaw = dir.x.atan2(-dir.z);
            c.join_near(feet - Vec3::new(yaw.cos(), 0., yaw.sin()) * 1.35, yaw)?;
            eprintln!("{id}: {:?} {dir:?} to {end:?}", c.player.position);
            assert!(c.player.position.distance(feet) < 0.02);
            c.step(Command {
                buttons: VAULT,
                movement: [0., 0., 1.],
                ..Default::default()
            })?;
            assert!(c.player.ascent().is_some());
            let ticks = if id == 217 { 144 } else { 240 };
            for _ in 1..ticks {
                assert!(c.player.valid_checkpoint());
                assert!(c.player.ascent().is_some());
                c.step(Command::default())?;
            }
            assert_eq!(c.player.mode, Mode::Grounded);
            assert!(c.player.position.distance(end) < 0.01);
        }
        for _ in 0..24 {
            c.step(Command {
                buttons: CROUCH | SPRINT,
                movement: [0., 0., 1.],
                ..Default::default()
            })?;
        }
        assert!(c.player.velocity.length() <= 2.26);
        c.player.first_person = true;
        let (eye, _) = c.camera_facing(0., None);
        assert!((eye.y - c.player.position.y - 1.05).abs() < 0.01);
        Ok(())
    }
    #[test]
    #[ignore = "needs the mounted project"]
    fn guest_spawn_and_contested_items_replay_in_original_order() {
        let dir = std::env::var_os("FOREPLAY_HYPER_ARCHIVE").unwrap();
        let root = Path::new(&dir);
        let p = Project::mount(root).unwrap();
        let mut c = Campaign::open(root, &p, p.showcase, None).unwrap();
        let path = std::env::temp_dir().join(format!(
            "fp-join-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        let slot = SaveSlot::in_directory(&path, "journal").unwrap();
        let host = c.player.position;
        let yaw = c.player.yaw;
        assert!(c.join_near(Vec3::splat(f32::INFINITY), yaw).is_err());
        assert!(c.join_near(host, f32::NAN).is_err());
        assert!(c.join_near(host + Vec3::Y * 100., yaw).is_err());
        assert!(c.network.is_empty());
        c.join_near(host, yaw).unwrap();
        assert!(c.player.position.distance(host) >= 1.);
        let guest = Command {
            buttons: GUEST,
            ..Default::default()
        };
        for _ in 0..8 {
            c.step(guest).unwrap();
        }
        let mut ids = c
            .pickup_parts
            .iter()
            .filter_map(|(_, id)| {
                let n = c.world.scene.nodes.get(id)?;
                let IrValue::Vec3(p) = n.properties.get("position")? else {
                    return None;
                };
                (c.play.pickup_claim(Vec3::from_array(*p)) == Some(*id)).then_some(*id)
            })
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter();
        let first = ids.next().unwrap();
        let second = ids.next().unwrap();
        c.shared_pickup(first, false).unwrap();
        c.shared_pickup(first, true).unwrap();
        assert_eq!(c.network.len(), 2);
        assert!(c.play.hero().bag.slots.is_empty());
        for _ in 0..9 {
            c.step(guest).unwrap();
        }
        assert_eq!(c.history.len(), 1);
        assert!(
            c.shared_pickup(NodeId::new(999999, 1).unwrap(), false)
                .is_err()
        );
        c.shared_pickup(second, true).unwrap();
        c.shared_pickup(second, true).unwrap();
        assert!(!c.play.hero().bag.slots.is_empty());
        assert_eq!(c.network.len(), 3);
        let before = c.digest();
        let audit = c.export_replay().unwrap();
        let verified = c.verify_replay(&audit).unwrap();
        assert_eq!(verified.network.len(), 3);
        assert_eq!(verified.digest(), before);
        let version = c.save(&slot).unwrap();
        let (mut b, fallback) = c.load(&slot).unwrap();
        assert!(!fallback);
        assert_eq!(b.digest(), before);
        assert!(b.network.is_empty() && b.export_replay().is_err());
        b.step(guest).unwrap();
        c.step(guest).unwrap();
        assert_eq!(b.digest(), c.digest());
        let mut corruption: Snapshot = serde_json::from_slice(&audit).unwrap();
        corruption.network.reverse();
        slot.publish(version, &serde_json::to_vec(&corruption).unwrap())
            .unwrap();
        let (recovered, fallback) = b.load(&slot).unwrap();
        assert!(fallback);
        assert_eq!(recovered.digest(), before);
        assert!(b.save(&slot).is_err());
        std::fs::remove_dir_all(path).unwrap();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_every_showcase_arrival_steps_and_restores() -> Result<(), String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../port_mounts/port-archives/hyper-gamedev-suite");
    let project = Project::mount(&dir)?;
    let probe = Campaign::open(&dir, &project, project.showcase, None)?;
    assert_eq!(probe.counts().starts, 52);
    let starts = probe.arrivals.len();
    assert_eq!(starts, 65, "52 PlayerStarts and 13 fast-travel arrivals");
    let mut game = probe;
    let scratch = std::env::temp_dir().join(format!("fp-arrivals-{}", std::process::id()));
    std::fs::create_dir(&scratch).map_err(|e| e.to_string())?;
    let result = (|| {
        for index in 0..starts {
            game.step(Command {
                arrival: Some(index as u32),
                ..Command::default()
            })?;
            assert_eq!(game.current, index);
            let name = game.arrival().title.clone();
            for _ in 0..24 {
                game.step(Command::default())?;
                assert!(game.player.valid_checkpoint(), "{index} {name}");
            }
            let slot = SaveSlot::in_directory(&scratch, &format!("start-{index}"))
                .map_err(|e| e.to_string())?;
            game.save_to(&slot, None)
                .map_err(|e| format!("{name}: {e}"))?;
            let (saved, used_backup) = game.load(&slot)?;
            assert!(!used_backup, "{name}");
            assert_eq!(saved.digest(), game.digest(), "{name}");
            assert_eq!(saved.arrival().node, game.arrival().node, "{name}");
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&scratch).map_err(|e| e.to_string())?;
    result
}

#[cfg(test)]
#[test]
#[ignore = "requires mounted Hyper"]
fn mounted_swap_state_roundtrip_preserves_progress_and_digest() -> Result<(), String> {
    let dir = std::env::var_os("FOREPLAY_HYPER_ARCHIVE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite")
        });
    let project = Project::mount(&dir)?;
    let mut game = Campaign::open(&dir, &project, project.showcase, None)?;
    let start_pos = game.player.position;
    game.enable_player_level_clock()?;
    for _ in 0..12 {
        game.step(Command {
            movement: [0., 0., 1.],
            look: [0.05, 0.],
            ..Command::default()
        })?;
    }
    let item = game
        .pickup_parts
        .iter()
        .find_map(|(_, id)| {
            let n = game.world.scene.nodes.get(id)?;
            let IrValue::Vec3(p) = n.properties.get("position")? else {
                return None;
            };
            (game.play.pickup_claim(Vec3::from_array(*p)) == Some(*id)).then_some(*id)
        })
        .ok_or("No pickup item in showcase")?;
    game.shared_pickup(item, true)?;
    let expected_tick = game.tick;
    let expected_pos = game.player.position;
    let expected_yaw = game.yaw;
    let expected_side = game.side;
    let expected_bag = serde_json::to_vec(&game.play.hero().bag.slots).unwrap();
    let expected_history_len = game.history.len();
    let expected_network_len = game.network.len();
    let expected_digest = game.digest();
    assert!(expected_tick > 0);
    assert!(expected_pos.distance(start_pos) > 0.05);
    assert!(!game.play.hero().bag.slots.is_empty());

    let saved = game.capture_swap_state();
    game.release_world_memory();
    drop(game);

    let mut restored = Campaign::open(&dir, &project, project.showcase, None)?;
    assert_eq!(restored.tick, 0);
    restored.restore_swap_state(&project, saved)?;
    assert_eq!(restored.tick, expected_tick);
    assert_eq!(restored.player.position, expected_pos);
    assert_eq!(restored.yaw, expected_yaw);
    assert_eq!(restored.side, expected_side);
    assert_eq!(
        serde_json::to_vec(&restored.play.hero().bag.slots).unwrap(),
        expected_bag
    );
    assert_eq!(restored.history.len(), expected_history_len);
    assert_eq!(restored.network.len(), expected_network_len);
    assert_eq!(restored.digest(), expected_digest);
    Ok(())
}
