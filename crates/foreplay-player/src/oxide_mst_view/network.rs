// SPDX-License-Identifier: MPL-2.0
//! LAN transport for the Oxide scene. The host owns survival state. Traveler
//! poses come from the local scene controller and are relayed to other views.

use super::activity::{BagCell, BuildIntent, BuildMaintenance, FishingIntent};
use super::lan_combat::{CombatCheckpoint, CombatHost, CombatIntent, CombatSnapshot};
use super::systems::{PlayerSnapshot, SurvivalHost};
use super::{ISLAND_POIS, InteractNode, OxideCollisionWorld, PlacedStructure, TravelerLook};
use bevy_math::Vec3;
use foreplay_net::{
    RpcTransferMode, SERVER_PEER_ID, UdpConnectionStatus, UdpMultiplayerPeer, UdpPeerEvent,
    UdpTransportConfig,
};
use foreplay_player::oxide_mst::weapons::OxideWeaponKind;
use foreplay_player::oxide_mst::combat_ui::{DEFAULT_LAN_PLAYERS, MAX_LAN_PLAYERS};
use oxide_mst::ids::{PlayerId, SimTick};
use oxide_mst::replication::DeltaSnapshot;
use oxide_mst::MstClient;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CONTROL: u8 = 0;
const POSES: u8 = 1;
const SAMPLE_TIME: Duration = Duration::from_millis(42);
const JOIN_TIMEOUT: Duration = Duration::from_secs(7);
const MAX_COMMAND_BYTES: usize = 2048;
const PROTOCOL_VERSION: u16 = 4;
const CONSTRUCTION_CHUNK_PIECES: usize = 8;
const RELIABLE_BACKLOG_LIMIT: usize = 32;
const CHECKPOINT_INTERVAL_S: f32 = 2.0;

fn lock_checkpoint(path: &Path) -> Result<File, String> {
    let lock_path = path.with_extension(
        path.extension().map_or_else(
            || std::ffi::OsString::from("lock"),
            |ext| {
                let mut name = ext.to_os_string();
                name.push(".lock");
                name
            },
        ),
    );
    let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(&lock_path)
        .map_err(|error| format!("Open checkpoint lock {}: {error}", lock_path.display()))?;
    lock.try_lock()
        .map_err(|error| format!("Lock checkpoint {}: {error}", path.display()))?;
    Ok(lock)
}

#[derive(Clone)]
pub(super) struct TravelerKey(String);

impl std::fmt::Debug for TravelerKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("TravelerKey(..)")
    }
}

impl TravelerKey {
    fn generate() -> Result<Self, String> {
        use std::fmt::Write as _;
        let mut random = [0u8; 32];
        getrandom::fill(&mut random).map_err(|error| format!("Create traveler key: {error}"))?;
        let mut key = String::with_capacity(64);
        for byte in random {
            write!(key, "{byte:02x}").expect("writing to a String cannot fail");
        }
        Ok(Self(key))
    }

    fn valid(key: &str) -> bool {
        key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit())
    }

    pub(super) fn from_file(path: &Path) -> Result<Self, String> {
        use std::io::Write as _;
        let read = || {
            let bytes = std::fs::read_to_string(path)
                .map_err(|error| format!("Read traveler profile at {}: {error}", path.display()))?;
            let key = bytes.trim();
            if !Self::valid(key) {
                return Err(format!("Invalid traveler profile at {}", path.display()));
            }
            Ok(Self(key.to_owned()))
        };
        if path.exists() {
            return read();
        }
        let key = Self::generate()?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(path) {
            Ok(mut file) => {
                file.write_all(key.0.as_bytes()).and_then(|()| file.sync_all())
                    .map_err(|error| format!("Save traveler profile at {}: {error}", path.display()))?;
                Ok(key)
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => read(),
            Err(error) => Err(format!("Create traveler profile at {}: {error}", path.display())),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct TravelerPose {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub yaw: f32,
    pub grounded: bool,
    pub swimming: bool,
    #[serde(default)]
    pub wingsuit: bool,
    pub athletic: bool,
    #[serde(default)]
    andreas: bool,
}

impl Default for TravelerPose {
    fn default() -> Self {
        let camp = &ISLAND_POIS[1];
        Self {
            position: camp.pos.to_array(),
            velocity: [0.0; 3],
            yaw: camp.yaw,
            grounded: true,
            swimming: false,
            wingsuit: false,
            athletic: false,
            andreas: false,
        }
    }
}

impl TravelerPose {
    pub(super) fn look(self) -> TravelerLook {
        if self.andreas {
            TravelerLook::Andreas
        } else if self.athletic {
            TravelerLook::Athletic
        } else {
            TravelerLook::Casual
        }
    }

    fn valid(self) -> bool {
        self.position
            .iter()
            .all(|p| p.is_finite() && p.abs() <= 1024.0)
            && self
                .velocity
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 80.0)
            && self.yaw.is_finite()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct RemotePlayer {
    pub id: PlayerId,
    pub pose: TravelerPose,
    pub weapon: Option<OxideWeaponKind>,
    pub hunting_blade: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct LiveSession {
    pub name: String,
    pub max_players: u32,
    pub callsigns: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
enum Action {
    Craft {
        recipe: usize,
        station: Option<usize>,
    },
    Interact {
        node: usize,
    },
    Consume,
    Combat(CombatIntent),
    Build(BuildIntent),
    MaintainBuild(BuildMaintenance),
    Fish(FishingIntent),
    ArrangeBag(Vec<BagCell>),
    Farm {
        node: usize,
        action: foreplay_player::oxide_mst::combat_ui::FarmUiAction,
    },
}

#[derive(Debug, Serialize, Deserialize)]
enum Request {
    Join {
        name: String,
        #[serde(default)]
        protocol: u16,
        #[serde(default)]
        traveler_key: String,
        #[serde(default)]
        returning: bool,
    },
    Move(TravelerPose),
    Act {
        action: Action,
        pose: TravelerPose,
    },
}

#[derive(Debug, Serialize, Deserialize)]
enum Reply {
    Admission {
        self_id: PlayerId,
        resume: Option<TravelerPose>,
    },
    Frame {
        self_id: PlayerId,
        tick: u64,
        snapshot: PlayerSnapshot,
        combat: CombatSnapshot,
        travelers: Vec<RemotePlayer>,
        #[serde(default)]
        session: Option<LiveSession>,
    },
    World {
        self_id: PlayerId,
        delta: DeltaSnapshot,
    },
    Notice(String),
    JoinRejected(String),
    Construction(ConstructionChunk),
    Respawn {
        sequence: u64,
        position: Vec3,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct ConstructionChunk {
    revision: u64,
    start: usize,
    total: usize,
    pieces: Vec<PlacedStructure>,
}

#[derive(Debug, Default)]
struct ConstructionSnapshot {
    revision: u64,
    pieces: Vec<PlacedStructure>,
}

#[derive(Debug, Default)]
struct ConstructionReplay {
    sent_revision: Option<u64>,
    active: Option<(Arc<ConstructionSnapshot>, usize)>,
}

impl ConstructionReplay {
    fn send_next(
        &mut self,
        latest: &Arc<ConstructionSnapshot>,
        send_chunk: impl FnOnce(ConstructionChunk) -> bool,
    ) {
        if self.active.is_none() {
            if self.sent_revision == Some(latest.revision) {
                return;
            }
            self.active = Some((Arc::clone(latest), 0));
        }
        let Some((snapshot, start)) = &mut self.active else {
            return;
        };
        let total = snapshot.pieces.len();
        let end = (*start + CONSTRUCTION_CHUNK_PIECES).min(total);
        if !send_chunk(ConstructionChunk {
            revision: snapshot.revision,
            start: *start,
            total,
            pieces: snapshot.pieces[*start..end].to_vec(),
        }) {
            return;
        }
        if end == total {
            self.sent_revision = Some(snapshot.revision);
            self.active = None;
        } else {
            *start = end;
        }
    }
}

#[derive(Debug, Default)]
struct ConstructionMirror {
    revision: Option<u64>,
    standing: Vec<PlacedStructure>,
    pending: Option<(ConstructionSnapshot, usize)>,
}

impl ConstructionMirror {
    fn apply(&mut self, chunk: ConstructionChunk) {
        let ConstructionChunk {
            revision,
            start,
            total,
            pieces,
        } = chunk;
        if self.revision.is_some_and(|applied| revision <= applied)
            || start > total
            || pieces.len() != (total - start).min(CONSTRUCTION_CHUNK_PIECES)
            || (start != 0 && start == total)
        {
            return;
        }
        if start == 0
            && self
                .pending
                .as_ref()
                .is_none_or(|(pending, _)| revision > pending.revision)
        {
            self.pending = Some((
                ConstructionSnapshot {
                    revision,
                    pieces: Vec::new(),
                },
                total,
            ));
        }
        let Some((pending, pending_total)) = &mut self.pending else {
            return;
        };
        if pending.revision != revision || *pending_total != total || pending.pieces.len() != start
        {
            return;
        }
        pending.pieces.extend(pieces);
        if pending.pieces.len() == total {
            self.revision = Some(revision);
            self.standing = std::mem::take(&mut pending.pieces);
            self.pending = None;
        }
    }
}

fn send(
    peer: &mut UdpMultiplayerPeer,
    to: i32,
    channel: u8,
    mode: RpcTransferMode,
    message: &impl Serialize,
) -> Result<(), String> {
    let bytes = serde_json::to_vec(message).map_err(|err| err.to_string())?;
    peer.send_packet(to, channel, mode, &bytes)
        .map(|_| ())
        .map_err(|err| err.to_string())
}

fn reliable_room(peer: &UdpMultiplayerPeer, target: i32) -> bool {
    peer.peer_stats(target).is_some_and(|stats| {
        stats
            .reliable_in_flight
            .saturating_add(stats.reliable_queued)
            < RELIABLE_BACKLOG_LIMIT
    })
}

fn config(max_players: u32) -> UdpTransportConfig {
    UdpTransportConfig {
        max_clients: max_players as usize,
        channel_count: 2,
        max_message_bytes: 64 * 1024,
        // GPU readbacks can hold the loopback fixture between transport polls.
        #[cfg(test)]
        peer_timeout: Duration::from_secs(120),
        ..Default::default()
    }
}

pub(super) struct Host {
    socket: UdpMultiplayerPeer,
    survival: SurvivalHost,
    collider: Arc<OxideCollisionWorld>,
    players: BTreeMap<i32, RemotePlayer>,
    session_name: String,
    max_players: u32,
    callsigns: BTreeMap<i32, String>,
    world_baselines: BTreeMap<i32, SimTick>,
    construction: Arc<ConstructionSnapshot>,
    construction_replays: BTreeMap<i32, ConstructionReplay>,
    combat: CombatHost,
    awaiting_spawn_pose: BTreeMap<i32, (Vec3, u64)>,
    spawn_sequence: u64,
    frame: u64,
    since_frame: f32,
    save_path: Option<PathBuf>,
    _checkpoint_lock: Option<File>,
    since_checkpoint: f32,
    checkpoint_dirty: bool,
}

impl Host {
    pub(super) fn bind(
        address: SocketAddr,
        nodes: &[InteractNode],
        collider: Arc<OxideCollisionWorld>,
    ) -> Result<Self, String> {
        Self::bind_saved(address, nodes, collider, None)
    }

    pub(super) fn bind_saved(
        address: SocketAddr,
        nodes: &[InteractNode],
        collider: Arc<OxideCollisionWorld>,
        save_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::open_session(address, nodes, collider, "Oxide Island", DEFAULT_LAN_PLAYERS, save_path)
    }

    pub(super) fn bind_session(
        address: SocketAddr,
        nodes: &[InteractNode],
        collider: Arc<OxideCollisionWorld>,
        name: &str,
        max_players: u32,
    ) -> Result<Self, String> {
        Self::open_session(address, nodes, collider, name, max_players, None)
    }

    fn open_session(
        address: SocketAddr,
        nodes: &[InteractNode],
        collider: Arc<OxideCollisionWorld>,
        name: &str,
        max_players: u32,
        save_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let name = name.trim();
        if !(1..=MAX_LAN_PLAYERS).contains(&max_players) {
            return Err(format!("Choose between 1 and {MAX_LAN_PLAYERS} players"));
        }
        if name.is_empty() || name.len() > 64 || name.chars().any(char::is_control) {
            return Err("Session names must contain 1–64 bytes and no control characters".into());
        }
        let checkpoint_lock = save_path.as_deref().map(lock_checkpoint).transpose()?;
        let mut combat = CombatHost::new(&collider);
        let restored = match save_path.as_deref() {
            Some(path) => SurvivalHost::read_checkpoint::<CombatCheckpoint>(path)?,
            None => None,
        };
        let mut survival = match restored {
            Some((survival, checkpoint)) => {
                combat.restore_checkpoint(checkpoint);
                survival
            }
            None => SurvivalHost::new()?,
        };
        for (key, node) in nodes.iter().enumerate() {
            survival.register_node(key, node)?;
        }
        let socket =
            UdpMultiplayerPeer::create_server(address, config(max_players)).map_err(|e| e.to_string())?;
        let host = Self {
            socket,
            survival,
            collider,
            players: BTreeMap::new(),
            session_name: name.to_owned(),
            max_players,
            callsigns: BTreeMap::new(),
            world_baselines: BTreeMap::new(),
            construction: Arc::default(),
            construction_replays: BTreeMap::new(),
            combat,
            awaiting_spawn_pose: BTreeMap::new(),
            spawn_sequence: 0,
            frame: 0,
            since_frame: 0.0,
            save_path,
            _checkpoint_lock: checkpoint_lock,
            since_checkpoint: 0.0,
            checkpoint_dirty: false,
        };
        if host.save_path.as_ref().is_some_and(|path| !path.exists()) {
            host.checkpoint()?;
        }
        Ok(host)
    }

    pub(super) fn checkpoint(&self) -> Result<(), String> {
        if let Some(path) = &self.save_path {
            self.survival.write_checkpoint(path, &self.combat.checkpoint())?;
        }
        Ok(())
    }

    pub(super) fn address(&self) -> Result<SocketAddr, String> {
        self.socket.local_addr().map_err(|e| e.to_string())
    }

    fn live_session(&self) -> LiveSession {
        LiveSession {
            name: self.session_name.clone(),
            max_players: self.max_players,
            callsigns: self.callsigns.values().cloned().collect(),
        }
    }

    fn update_pose(&mut self, peer: i32, mut pose: TravelerPose) -> Option<PlayerId> {
        let remote = self.players.get_mut(&peer)?;
        if !pose.valid() {
            return None;
        }
        if !self.survival.combat_is_alive(remote.id) {
            remote.pose.velocity = [0.0; 3];
            return Some(remote.id);
        }
        if let Some((spawn, _)) = self.awaiting_spawn_pose.get(&peer) {
            if spawn.distance_squared(Vec3::from_array(pose.position)) > 16.0 {
                return Some(remote.id);
            }
            self.awaiting_spawn_pose.remove(&peer);
        }
        pose.yaw = pose.yaw.rem_euclid(std::f32::consts::TAU);
        pose.wingsuit &= !pose.grounded && !pose.swimming;
        self.survival
            .move_player(remote.id, Vec3::from_array(pose.position), pose.yaw)
            .ok()?;
        let speed = Vec3::from_array(pose.velocity).with_y(0.0).length();
        self.survival
            .set_activity(remote.id, speed > 6.0, pose.swimming);
        remote.pose = pose;
        Some(remote.id)
    }

    pub(super) fn pump(&mut self, dt: f32) -> Result<(), String> {
        self.socket.poll().map_err(|e| e.to_string())?;
        for event in self.socket.drain_events() {
            if let UdpPeerEvent::PeerDisconnected { peer_id, .. } = event
                && let Some(player) = self.players.remove(&peer_id)
            {
                let _ = self.survival.disconnect(player.id);
                self.callsigns.remove(&peer_id);
                self.combat.disconnect(player.id);
                self.world_baselines.remove(&peer_id);
                self.construction_replays.remove(&peer_id);
                self.awaiting_spawn_pose.remove(&peer_id);
                self.checkpoint_dirty = true;
            }
        }
        for packet in self.socket.drain_inbound_packets() {
            let peer = packet.sender_peer;
            if packet.payload.len() > MAX_COMMAND_BYTES {
                continue;
            }
            let Ok(request) = serde_json::from_slice::<Request>(&packet.payload) else {
                continue;
            };
            match request {
                Request::Join { name, protocol, traveler_key, returning } if packet.channel == CONTROL => {
                    if self.players.contains_key(&peer) {
                        continue;
                    }
                    let name = name.trim();
                    if protocol != PROTOCOL_VERSION {
                        let _ = send(
                            &mut self.socket,
                            peer,
                            CONTROL,
                            RpcTransferMode::Reliable,
                            &Reply::JoinRejected(
                                "This session requires a matching Oxide build".to_owned(),
                            ),
                        );
                        continue;
                    }
                    if name.is_empty() || name.len() > 32 || name.chars().any(char::is_control) {
                        let _ = send(
                            &mut self.socket,
                            peer,
                            CONTROL,
                            RpcTransferMode::Reliable,
                            &Reply::JoinRejected("Callsigns must contain 1–32 bytes and no control characters".to_owned()),
                        );
                        continue;
                    }
                    let admission = if !TravelerKey::valid(&traveler_key) {
                        Err("Invalid traveler profile".to_owned())
                    } else if returning && !self.survival.has_saved_traveler(&traveler_key) {
                        Err("This host does not have the saved traveler".to_owned())
                    } else {
                        self.survival.connect_saved(name, &traveler_key)
                    };
                    match admission {
                        Ok((id, position)) => {
                            let resume = position.map(|(position, yaw)| TravelerPose {
                                position: position.to_array(),
                                yaw,
                                ..TravelerPose::default()
                            });
                            self.callsigns.insert(peer, name.to_owned());
                            self.players.insert(
                                peer,
                                RemotePlayer {
                                    id,
                                    pose: resume.unwrap_or_default(),
                                    weapon: None,
                                    hunting_blade: false,
                                },
                            );
                            // Commit the new profile before acknowledging admission.
                            self.checkpoint()?;
                            send(
                                &mut self.socket, peer, CONTROL, RpcTransferMode::Reliable,
                                &Reply::Admission { self_id: id, resume },
                            )?;
                            self.since_frame = SAMPLE_TIME.as_secs_f32();
                        }
                        Err(message) => {
                            let _ = send(
                                &mut self.socket,
                                peer,
                                CONTROL,
                                RpcTransferMode::Reliable,
                                &Reply::JoinRejected(message),
                            );
                        }
                    }
                }
                Request::Move(pose) if packet.channel == POSES => {
                    self.update_pose(peer, pose);
                }
                Request::Act { action, pose } if packet.channel == CONTROL => {
                    let Some(id) = self.update_pose(peer, pose) else {
                        continue;
                    };
                    let alive = self.survival.combat_is_alive(id);
                    let result = match action {
                        Action::Combat(intent) => {
                            let respawning = matches!(&intent, CombatIntent::Respawn);
                            self.combat
                                .act(id, intent, &mut self.survival, &self.collider)
                                .map(|()| {
                                    if respawning
                                        && let Some(spawn) = self.survival.combat_position(id)
                                        && let Some(remote) = self.players.get_mut(&peer)
                                    {
                                        remote.pose.position = spawn.to_array();
                                        remote.pose.velocity = [0.0; 3];
                                        remote.pose.swimming = false;
                                        remote.pose.grounded = true;
                                        remote.pose.wingsuit = false;
                                        self.spawn_sequence += 1;
                                        self.awaiting_spawn_pose
                                            .insert(peer, (spawn, self.spawn_sequence));
                                        // Retried until a pose at the accepted spawn arrives.
                                    }
                                    String::new()
                                })
                        }
                        _ if !alive => Err("Return to camp before taking another action".into()),
                        Action::Craft { recipe, station } => {
                            self.survival.craft(id, recipe, station)
                        }
                        Action::Interact { node } => self.survival.interact(id, node),
                        Action::Consume => self.survival.consume(id),
                        Action::Build(intent) => self
                            .survival
                            .place_build(id, intent, &self.collider)
                            .map(|piece| format!("Built {}", piece.category.label())),
                        Action::Fish(intent) => {
                            self.survival.fish(id, intent, Some(&self.collider))
                        }
                        Action::MaintainBuild(intent) => self
                            .survival
                            .maintain_build(id, intent)
                            .map(|(message, _)| message),
                        Action::ArrangeBag(layout) => self.survival.arrange_bag(id, layout),
                        Action::Farm { node, action } => {
                            self.survival.farm_action(id, node, action)
                        }
                    };
                    let message = result.unwrap_or_else(|message| message);
                    if !message.is_empty() {
                        let _ = send(
                            &mut self.socket,
                            peer,
                            CONTROL,
                            RpcTransferMode::Reliable,
                            &Reply::Notice(message),
                        );
                    }
                }
                _ => {}
            }
        }
        self.survival.tick(dt);
        self.combat
            .step(dt, &self.players, &mut self.survival, &self.collider);
        if self.save_path.is_some() && (!self.players.is_empty() || self.checkpoint_dirty) {
            self.since_checkpoint += dt;
            if self.since_checkpoint >= CHECKPOINT_INTERVAL_S {
                self.checkpoint()?;
                self.since_checkpoint = 0.0;
                self.checkpoint_dirty = false;
            }
        }
        self.since_frame += dt;
        if self.since_frame < SAMPLE_TIME.as_secs_f32() {
            return Ok(());
        }
        self.since_frame = 0.0;
        self.frame += 1;
        let session = self.live_session();
        // Sample the commit set only after advancing the world. If a mutation
        // landed on a pump without a frame, the next sample still stages it.
        if self.construction.pieces.as_slice() != self.survival.structures() {
            self.construction = Arc::new(ConstructionSnapshot {
                revision: self.construction.revision + 1,
                pieces: self.survival.structures().to_vec(),
            });
        }
        for (&peer, player) in &self.players {
            if let Some(&(position, sequence)) = self.awaiting_spawn_pose.get(&peer) {
                let _ = send(
                    &mut self.socket,
                    peer,
                    CONTROL,
                    RpcTransferMode::Reliable,
                    &Reply::Respawn { sequence, position },
                );
            }
            if reliable_room(&self.socket, peer) {
                let socket = &mut self.socket;
                self.construction_replays
                    .entry(peer)
                    .or_default()
                    .send_next(&self.construction, |chunk| {
                        send(
                            socket,
                            peer,
                            CONTROL,
                            RpcTransferMode::Reliable,
                            &Reply::Construction(chunk),
                        )
                        .is_ok()
                    });
            }
            if reliable_room(&self.socket, peer) {
                let baseline = self.world_baselines.entry(peer).or_insert(SimTick(0));
                let delta = self.survival.delta_since(player.id, *baseline);
                let tick = delta.tick;
                if (!delta.is_empty() || *baseline == SimTick(0))
                    && send(
                        &mut self.socket,
                        peer,
                        CONTROL,
                        RpcTransferMode::Reliable,
                        &Reply::World { self_id: player.id, delta },
                    )
                    .is_ok()
                {
                    *baseline = tick;
                }
            }
            if let Some(snapshot) = self.survival.snapshot(player.id) {
                let travelers = self
                    .players
                    .values()
                    .filter(|remote| remote.id != player.id)
                    .map(|remote| RemotePlayer {
                        id: remote.id,
                        pose: remote.pose,
                        weapon: self.combat.weapon_kind(remote.id),
                        hunting_blade: self.combat.held_hunting_blade(remote.id),
                    })
                    .collect();
                let frame = Reply::Frame {
                    self_id: player.id,
                    tick: self.frame,
                    snapshot,
                    combat: self.combat.snapshot(player.id),
                    travelers,
                    session: Some(session.clone()),
                };
                send(
                    &mut self.socket,
                    peer,
                    POSES,
                    RpcTransferMode::UnreliableOrdered,
                    &frame,
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CombatInput {
    pub weapon: Option<OxideWeaponKind>,
    pub hunting_blade: bool,
    pub trigger: bool,
    pub guard: bool,
    pub reload: bool,
    pub aim_yaw: f32,
    pub aim_pitch: f32,
}

#[derive(Debug)]
pub(super) struct Client {
    socket: UdpMultiplayerPeer,
    address: SocketAddr,
    name: String,
    traveler_key: TravelerKey,
    returning: bool,
    joined: bool,
    self_id: Option<PlayerId>,
    mst: Option<MstClient>,
    frame: u64,
    live_snapshot: Option<PlayerSnapshot>,
    combat_snapshot: Option<CombatSnapshot>,
    last_combat_input: Option<(Instant, CombatInput)>,
    pending_respawn: Option<Vec3>,
    pending_resume: Option<TravelerPose>,
    last_respawn: u64,
    travelers: Vec<RemotePlayer>,
    construction: ConstructionMirror,
    notice: Option<String>,
    pose: TravelerPose,
    last_send: Instant,
    join_started: Instant,
    session: Option<LiveSession>,
    connection_error: Option<String>,
}

impl Client {
    pub(super) fn connect(address: SocketAddr, name: String) -> Result<Self, String> {
        Self::connect_as(address, name, None)
    }

    pub(super) fn connect_as(
        address: SocketAddr,
        name: String,
        profile: Option<(TravelerKey, bool)>,
    ) -> Result<Self, String> {
        let name = name.trim();
        if name.is_empty() || name.len() > 32 || name.chars().any(char::is_control) {
            return Err("Callsigns must contain 1–32 bytes and no control characters".to_owned());
        }
        let bind = if address.is_ipv4() {
            "0.0.0.0:0"
        } else {
            "[::]:0"
        };
        let socket = UdpMultiplayerPeer::create_client(bind.parse().unwrap(), address, config(DEFAULT_LAN_PLAYERS))
            .map_err(|e| e.to_string())?;
        let (traveler_key, returning) = match profile {
            Some(profile) => profile,
            None => (TravelerKey::generate()?, false),
        };
        Ok(Self {
            socket,
            address,
            name: name.to_owned(),
            traveler_key,
            returning,
            joined: false,
            self_id: None,
            mst: None,
            frame: 0,
            live_snapshot: None,
            combat_snapshot: None,
            last_combat_input: None,
            pending_respawn: None,
            pending_resume: None,
            last_respawn: 0,
            travelers: Vec::new(),
            construction: ConstructionMirror::default(),
            notice: None,
            pose: TravelerPose::default(),
            last_send: Instant::now(),
            join_started: Instant::now(),
            session: None,
            connection_error: None,
        })
    }

    pub(super) fn pump(&mut self) -> Result<(), String> {
        if let Some(error) = &self.connection_error {
            return Err(error.clone());
        }
        if let Err(error) = self.socket.poll() {
            return self.fail_connection(error.to_string());
        }
        match self.socket.connection_status() {
            UdpConnectionStatus::Connecting if self.join_started.elapsed() < JOIN_TIMEOUT => return Ok(()),
            UdpConnectionStatus::Connecting => {
                return self.fail_connection("No session response. Check the address and available player slots");
            }
            UdpConnectionStatus::Disconnected => {
                let message = if self.self_id.is_some() {
                    "Lost connection to the Oxide host"
                } else {
                    "The Oxide host closed the connection before admitting this player"
                };
                return self.fail_connection(message);
            }
            UdpConnectionStatus::Connected => {}
        }
        if !self.joined {
            let join = Request::Join {
                name: self.name.clone(),
                protocol: PROTOCOL_VERSION,
                traveler_key: self.traveler_key.0.clone(),
                returning: self.returning,
            };
            send(
                &mut self.socket,
                SERVER_PEER_ID,
                CONTROL,
                RpcTransferMode::Reliable,
                &join,
            )?;
            self.joined = true;
        }
        for packet in self.socket.drain_inbound_packets() {
            if packet.sender_peer != SERVER_PEER_ID {
                continue;
            }
            if let Ok(reply) = serde_json::from_slice::<Reply>(&packet.payload) {
                match reply {
                    Reply::Admission { self_id, resume } if self.self_id.is_none() => {
                        self.self_id = Some(self_id);
                        self.returning = true;
                        if let Some(pose) = resume {
                            self.pose.position = pose.position;
                            self.pose.yaw = pose.yaw;
                            self.pose.velocity = [0.0; 3];
                            self.pending_resume = Some(pose);
                        }
                    }
                    Reply::Frame {
                        self_id,
                        tick,
                        snapshot,
                        combat,
                        travelers,
                        session,
                    } if self.self_id == Some(self_id) && tick > self.frame => {
                        self.frame = tick;
                        self.live_snapshot = Some(snapshot);
                        self.combat_snapshot = Some(combat);
                        self.travelers = travelers;
                        self.session = session;
                    }
                    Reply::World { self_id, delta } => {
                        let client = self.mst.get_or_insert_with(|| MstClient::new(self_id));
                        if client.player_id == self_id {
                            client.apply_server_delta(&delta);
                            client.clear_cosmetics();
                        }
                    }
                    Reply::Notice(message) => self.notice = Some(message),
                    Reply::JoinRejected(message) if self.self_id.is_none() => {
                        return self.fail_connection(message);
                    }
                    Reply::Construction(chunk) => self.construction.apply(chunk),
                    Reply::Respawn { sequence, position } if sequence > self.last_respawn => {
                        self.last_respawn = sequence;
                        self.pose.position = position.to_array();
                        self.pose.velocity = [0.0; 3];
                        self.pose.grounded = true;
                        self.pose.swimming = false;
                        self.pose.wingsuit = false;
                        self.pending_respawn = Some(position);
                    }
                    _ => {}
                }
            }
        }
        if self.self_id.is_none() && self.join_started.elapsed() >= JOIN_TIMEOUT {
            return self.fail_connection("The host did not admit this player. Check the session and game version");
        }
        if self.self_id.is_some() && self.last_send.elapsed() >= SAMPLE_TIME {
            send(
                &mut self.socket,
                SERVER_PEER_ID,
                POSES,
                RpcTransferMode::UnreliableOrdered,
                &Request::Move(self.pose),
            )?;
            self.last_send = Instant::now();
        }
        Ok(())
    }

    pub(super) fn move_player(
        &mut self,
        position: Vec3,
        yaw: f32,
        velocity: Vec3,
        grounded: bool,
        swimming: bool,
    ) {
        self.pose.position = position.to_array();
        self.pose.yaw = yaw;
        self.pose.velocity = velocity.to_array();
        self.pose.grounded = grounded;
        self.pose.swimming = swimming;
        self.pose.wingsuit &= !grounded && !swimming;
    }

    pub(super) fn set_wingsuit(&mut self, wingsuit: bool) {
        self.pose.wingsuit = wingsuit && !self.pose.grounded && !self.pose.swimming;
    }

    pub(super) fn set_look(&mut self, traveler: TravelerLook) {
        self.pose.andreas = traveler == TravelerLook::Andreas;
        self.pose.athletic = traveler != TravelerLook::Casual;
    }

    fn act(&mut self, action: Action) -> Result<String, String> {
        if self.self_id.is_none() {
            return Err("Waiting for the Oxide host".to_owned());
        }
        send(
            &mut self.socket,
            SERVER_PEER_ID,
            CONTROL,
            RpcTransferMode::Reliable,
            &Request::Act {
                action,
                pose: self.pose,
            },
        )?;
        Ok("Sent to host".to_owned())
    }

    pub(super) fn craft(
        &mut self,
        recipe: usize,
        station: Option<usize>,
    ) -> Result<String, String> {
        self.act(Action::Craft { recipe, station })
    }

    pub(super) fn interact(&mut self, node: usize) -> Result<String, String> {
        self.act(Action::Interact { node })
    }

    pub(super) fn consume(&mut self) -> Result<String, String> {
        self.act(Action::Consume)
    }

    pub(super) fn build(&mut self, intent: BuildIntent) -> Result<String, String> {
        self.act(Action::Build(intent))
    }

    pub(super) fn maintain_build(&mut self, action: BuildMaintenance) -> Result<String, String> {
        self.act(Action::MaintainBuild(action))
    }

    pub(super) fn fish(&mut self, intent: FishingIntent) -> Result<String, String> {
        self.act(Action::Fish(intent))
    }

    pub(super) fn arrange_bag(&mut self, layout: Vec<BagCell>) -> Result<String, String> {
        self.act(Action::ArrangeBag(layout))
    }

    pub(super) fn farm(
        &mut self,
        node: usize,
        action: foreplay_player::oxide_mst::combat_ui::FarmUiAction,
    ) -> Result<String, String> {
        self.act(Action::Farm { node, action })
    }

    pub(super) fn self_id(&self) -> Option<PlayerId> {
        self.self_id
    }

    pub(super) fn profile(&self) -> (TravelerKey, bool) {
        (self.traveler_key.clone(), self.returning)
    }

    pub(super) fn endpoint(&self) -> (SocketAddr, String) {
        (self.address, self.name.clone())
    }

    pub(super) fn take_resume_pose(&mut self) -> Option<TravelerPose> {
        self.pending_resume.take()
    }

    fn fail_connection(&mut self, message: impl Into<String>) -> Result<(), String> {
        let message = message.into();
        self.connection_error = Some(message.clone());
        self.self_id = None;
        self.session = None;
        self.travelers.clear();
        self.construction = ConstructionMirror::default();
        self.live_snapshot = None;
        self.combat_snapshot = None;
        self.mst = None;
        self.pending_resume = None;
        self.pending_respawn = None;
        Err(message)
    }

    pub(super) fn session(&self) -> Option<&LiveSession> {
        self.session.as_ref()
    }

    pub(super) fn connection_error(&self) -> Option<&str> {
        self.connection_error.as_deref()
    }

    pub(super) fn structures(&self) -> &[PlacedStructure] {
        &self.construction.standing
    }

    pub(super) fn dodge(&mut self) -> bool {
        self.combat(CombatIntent::Dodge).is_ok()
    }

    pub(super) fn combat(&mut self, intent: CombatIntent) -> Result<(), String> {
        self.act(Action::Combat(intent)).map(|_| ())
    }

    pub(super) fn set_combat_input(&mut self, input: CombatInput) -> Result<(), String> {
        let now = Instant::now();
        if self.last_combat_input.is_some_and(|(sent, previous)| {
            previous.trigger == input.trigger
                && previous.guard == input.guard
                && previous.weapon == input.weapon
                && previous.hunting_blade == input.hunting_blade
                && !input.reload
                && ((!input.trigger && !input.guard) || now - sent < SAMPLE_TIME)
        }) {
            return Ok(());
        }
        self.combat(CombatIntent::Control {
            weapon: input.weapon,
            hunting_blade: input.hunting_blade,
            trigger: input.trigger,
            guard: input.guard,
            reload: input.reload,
            aim_yaw: input.aim_yaw,
            aim_pitch: input.aim_pitch,
        })?;
        self.last_combat_input = Some((now, input));
        Ok(())
    }

    pub(super) fn combat_snapshot(&self) -> Option<&CombatSnapshot> {
        self.combat_snapshot.as_ref()
    }

    pub(super) fn take_respawn(&mut self) -> Option<Vec3> {
        self.pending_respawn.take()
    }

    pub(super) fn snapshot(&self) -> Option<&PlayerSnapshot> {
        self.live_snapshot.as_ref()
    }

    pub(super) fn remote_players(&self) -> &[RemotePlayer] {
        &self.travelers
    }

    #[cfg(test)]
    pub(super) fn mirrored_player_count(&self) -> usize {
        self.mst.as_ref().map_or(0, |client| {
            client
                .mirror
                .entities
                .values()
                .filter(|state| state.kind == oxide_mst::world::ENTITY_KIND_PLAYER)
                .count()
        })
    }

    pub(super) fn take_notice(&mut self) -> Option<String> {
        self.notice.take()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.socket.close();
    }
}

#[cfg(test)]
mod construction_tests {
    use super::*;
    use foreplay_player::oxide_mst::combat_ui::BuildCategory;
    use oxide_mst::PersistentActorId;

    fn pieces(count: u32) -> Vec<PlacedStructure> {
        (1..=count)
            .map(|id| PlacedStructure {
                id: PersistentActorId(id),
                category: BuildCategory::Workbench,
                pos: Vec3::X * id as f32,
                yaw: 0.0,
                scene_node: Some(id as usize * 2),
            })
            .collect()
    }

    #[test]
    fn oxide_mst_construction_replay_finishes_in_order_without_partial_state() {
        let mut replay = ConstructionReplay::default();
        let mut mirror = ConstructionMirror::default();
        let initial = Arc::new(ConstructionSnapshot {
            revision: 1,
            pieces: pieces(75),
        });
        let modified = Arc::new(ConstructionSnapshot {
            revision: 2,
            pieces: initial.pieces[16..19].to_vec(),
        });
        let mut next_offset = 0;
        for expected in (0..initial.pieces.len()).step_by(CONSTRUCTION_CHUNK_PIECES) {
            let latest = if expected == 0 { &initial } else { &modified };
            replay.send_next(latest, |chunk| {
                assert_eq!(chunk.revision, 1);
                assert_eq!(chunk.start, expected);
                assert!(chunk.pieces.len() <= CONSTRUCTION_CHUNK_PIECES);
                next_offset = chunk.start + chunk.pieces.len();
                mirror.apply(chunk);
                true
            });
            assert!(next_offset > expected);
            if next_offset < initial.pieces.len() {
                assert!(mirror.standing.is_empty());
            }
        }
        assert_eq!(mirror.standing, initial.pieces);
        replay.send_next(&modified, |chunk| {
            mirror.apply(chunk);
            true
        });
        assert_eq!(mirror.standing, modified.pieces);
        replay.send_next(&modified, |_| panic!("a settled revision should not be retransmitted"));
        let empty = Arc::new(ConstructionSnapshot {
            revision: 3,
            pieces: Vec::new(),
        });
        replay.send_next(&empty, |chunk| {
            mirror.apply(chunk);
            true
        });
        assert!(mirror.standing.is_empty());
    }

    #[test]
    fn oxide_mst_construction_replay_retries_rejected_send_without_advancing() {
        let mut replay = ConstructionReplay::default();
        let mut mirror = ConstructionMirror::default();
        let snapshot = Arc::new(ConstructionSnapshot {
            revision: 1,
            pieces: pieces(10),
        });
        replay.send_next(&snapshot, |chunk| {
            assert_eq!(chunk.start, 0);
            mirror.apply(chunk);
            true
        });
        assert!(mirror.standing.is_empty());
        replay.send_next(&snapshot, |chunk| {
            assert_eq!(chunk.start, CONSTRUCTION_CHUNK_PIECES);
            false
        });
        assert!(mirror.standing.is_empty());
        replay.send_next(&snapshot, |chunk| {
            assert_eq!(chunk.start, CONSTRUCTION_CHUNK_PIECES);
            mirror.apply(chunk);
            true
        });
        assert_eq!(mirror.standing, snapshot.pieces);
        replay.send_next(&snapshot, |_| panic!("a settled revision should not be retransmitted"));
    }
}
