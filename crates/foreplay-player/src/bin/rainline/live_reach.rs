// SPDX-License-Identifier: MPL-2.0
//! Prepare Causeway, RockForge, Neptune, and Flora revisions away from the render loop.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    mpsc::{self, Receiver, SyncSender, TryRecvError},
};
use std::time::{Duration, Instant};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::rainline_bank::{RainlineBankPin, RainlineBankRecipe, validate_bank_position};
use foreplay_polyamour::{
    RAINLINE_CAVE_PORTAL_PAGE_SIZE, RainlineAuthoringCommand, RainlineAuthoringRequest,
    RainlineAuthoringResponse, RainlineAuthoringServer, RainlineCavePortalId,
    RainlineCavePortalPose,
};

use super::{
    Mesh,
    checkpoint::{CaveSceneSource, Checkpoint, SavedCavePortal},
    flora::{CaveCover, DitchCover, RiverCover},
    ground::RiverBoulder,
    live_cave::{
        CaveEndpoint, CaveEndpointEdit, CaveEndpointId, CaveEndpointState, CaveNavPath,
        CaveNavigation, LiveCave,
    },
    road::LiveDitch,
    water::{CaveWaterEdit, Creek, CreekEdit, DitchWaterEdit, LIVE_DT},
};

const BOULDER_STAMP_ID: u64 = 0;
const WATER_REFRESH_TICKS: u64 = 8;
const PUBLICATION_TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Clone)]
pub(super) struct ReachAssets {
    pub boulder: Arc<RiverBoulder>,
    pub cover: Arc<RiverCover>,
    pub ditch: Arc<LiveDitch>,
    pub ditch_cover: Arc<DitchCover>,
    pub cave: CaveAssets,
}

#[derive(Clone)]
pub(super) struct CaveAssets {
    pub terrain: Arc<LiveCave>,
    pub cover: Arc<CaveCover>,
    pub navigation: Arc<CaveNavigation>,
}

#[derive(Clone, Copy)]
struct Saved {
    revision: u64,
    tick: u64,
}

pub(super) struct Reach {
    assets: ReachAssets,
    creek: Creek,
    revision: u64,
    project: Option<PathBuf>,
    saved: Option<Saved>,
    cave_scene: Option<CaveSceneSource>,
}

pub(super) struct Publication {
    pub change: ReachChange,
    pub water: Mesh,
    pub lips: Vec<neptune::GpuLipSegment>,
    pub bank_film: super::water::bank_film::BankFilm,
    pub revision: u64,
    saved: Option<Saved>,
}

pub(super) enum ReachChange {
    Rock(RockUpdate),
    Ditch(DitchUpdate),
    CavePortal(CaveUpdate),
    CaveSelected(CaveAssets),
    Reload(ReachAssets),
}

pub(super) struct RockUpdate {
    pub boulder: Arc<RiverBoulder>,
    pub cover: Arc<RiverCover>,
    pub creek: CreekEdit,
    pub destination_depth_m: [f32; 2],
    pub changed_plants: usize,
    pub ticks_during_cook: u64,
}

pub(super) struct DitchUpdate {
    pub ditch: Arc<LiveDitch>,
    pub cover: Arc<DitchCover>,
    pub creek: DitchWaterEdit,
    pub changed_plants: usize,
    pub ticks_during_cook: u64,
}

pub(super) struct CaveUpdate {
    pub assets: CaveAssets,
    pub water: CaveWaterEdit,
    pub changed_plants: usize,
    pub ticks_during_cook: u64,
}

pub(super) struct WaterRefresh {
    pub mesh: Mesh,
    pub lips: Vec<neptune::GpuLipSegment>,
    pub bank_film: super::water::bank_film::BankFilm,
    pub tick: u64,
    pub runoff: Option<foreplay_player::road_neptune::RoadNeptuneReceipt>,
    revision: u64,
}

impl Reach {
    pub fn new(
        boulder: RiverBoulder,
        ditch: LiveDitch,
        cave: LiveCave,
        creek: Creek,
    ) -> Result<Self, String> {
        let navigation = Arc::new(CaveNavigation::build(&cave)?);
        Ok(Self {
            assets: ReachAssets {
                cover: Arc::new(RiverCover::build(&boulder)),
                ditch_cover: Arc::new(DitchCover::build(&ditch)),
                boulder: Arc::new(boulder),
                ditch: Arc::new(ditch),
                cave: CaveAssets {
                    cover: Arc::new(CaveCover::build(&cave)),
                    terrain: Arc::new(cave),
                    navigation,
                },
            },
            creek,
            revision: 0,
            project: None,
            saved: None,
            cave_scene: None,
        })
    }

    pub fn set_cave_scene(&mut self, source: CaveSceneSource) {
        self.cave_scene = Some(source);
    }

    pub fn open_project(&mut self, path: PathBuf) -> Result<(), String> {
        match Checkpoint::read(&path) {
            Ok(file) => {
                let revision = file.revision;
                let (assets, creek, saved) = self.restore(file)?;
                self.assets = assets;
                self.creek = creek;
                self.saved = Some(saved);
                self.revision = revision;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("read Rainline project: {error}")),
        }
        self.project = Some(path);
        Ok(())
    }

    pub fn render_water(&self) -> Result<(Mesh, Vec<neptune::GpuLipSegment>), String> {
        self.creek.render()
    }

    pub fn bank_film(&self, lips: &[neptune::GpuLipSegment]) -> super::water::bank_film::BankFilm {
        self.creek.bank_film(lips)
    }

    pub fn cave_pressure_stats(&self) -> Option<super::water::CavePressureStats> {
        self.creek.cave_pressure_stats()
    }

    pub fn verify_restored_water(&self, file: &Checkpoint) -> Result<([u32; 2], f64), String> {
        if self.creek.checkpoint() != file.creek {
            return Err(
                "reopened Neptune depth, flux, foam or Causeway runoff differs from disk".into(),
            );
        }
        self.creek.verify_next_runoff()
    }

    pub fn boulder(&self) -> &RiverBoulder {
        &self.assets.boulder
    }

    pub fn cover(&self) -> &RiverCover {
        &self.assets.cover
    }

    pub fn ditch(&self) -> &LiveDitch {
        &self.assets.ditch
    }

    pub fn ditch_cover(&self) -> &DitchCover {
        &self.assets.ditch_cover
    }

    pub fn cave(&self) -> &CaveAssets {
        &self.assets.cave
    }

    fn prepare_rock(
        &self,
        prepared: PreparedRock,
        started_tick: u64,
    ) -> Result<(Self, Publication), String> {
        let PreparedRock { boulder, cover } = prepared;
        let mut assets = self.assets.clone();
        let (creek, change) = self
            .creek
            .prepare_rock_move(BOULDER_STAMP_ID, boulder.mesh())?;
        let changed_plants = assets.cover.changed_plants(&cover);
        let xz = boulder.position().xz();
        let destination_depth_m = [
            self.creek
                .depth_at(xz)
                .ok_or("boulder leaves the Neptune grid")?,
            creek
                .depth_at(xz)
                .ok_or("boulder leaves the edited Neptune grid")?,
        ];
        assets.boulder = Arc::clone(&boulder);
        assets.cover = Arc::clone(&cover);
        let change = ReachChange::Rock(RockUpdate {
            boulder,
            cover,
            creek: change,
            destination_depth_m,
            changed_plants,
            ticks_during_cook: self.creek.tick().saturating_sub(started_tick),
        });
        self.stage(assets, creek, change, self.saved)
    }

    fn prepare_ditch(
        &self,
        prepared: PreparedDitch,
        started_tick: u64,
    ) -> Result<(Self, Publication), String> {
        let mut assets = self.assets.clone();
        let PreparedDitch { ditch, cover } = prepared;
        let (creek, change) = self.creek.prepare_ditch_move(&assets.ditch, &ditch)?;
        let changed_plants = assets.ditch_cover.changed_plants(&cover);
        assets.ditch = Arc::clone(&ditch);
        assets.ditch_cover = Arc::clone(&cover);
        let change = ReachChange::Ditch(DitchUpdate {
            ditch,
            cover,
            creek: change,
            changed_plants,
            ticks_during_cook: self.creek.tick().saturating_sub(started_tick),
        });
        self.stage(assets, creek, change, self.saved)
    }

    fn prepare_cave(
        &self,
        cave: CaveAssets,
        started_tick: u64,
    ) -> Result<(Self, Publication), String> {
        let mut assets = self.assets.clone();
        let (creek, water) = self.creek.prepare_cave_move(&cave.terrain)?;
        let changed_plants = self.cave().cover.changed_plants(&cave.cover);
        assets.cave = cave.clone();
        let change = ReachChange::CavePortal(CaveUpdate {
            assets: cave,
            water,
            changed_plants,
            ticks_during_cook: self.creek.tick().saturating_sub(started_tick),
        });
        self.stage(assets, creek, change, self.saved)
    }

    fn prepare_cave_selection(&self, cave: CaveAssets) -> Result<(Self, Publication), String> {
        let mut assets = self.assets.clone();
        assets.cave = cave.clone();
        self.stage(
            assets,
            self.creek.clone(),
            ReachChange::CaveSelected(cave),
            self.saved,
        )
    }

    fn save(&mut self) -> Result<Saved, String> {
        let path = self
            .project
            .as_ref()
            .ok_or("Rainline project persistence is disabled")?;
        let position = self.boulder().position();
        let mut file = Checkpoint::new(
            self.revision,
            [position.x, position.z],
            self.ditch().outlet().receiver_xz.to_array(),
            self.cave().terrain.portal().xz().to_array(),
            self.creek.checkpoint(),
        );
        file.bank_recipe = self.ditch().bank_recipe().clone();
        if let Some(scene) = self.cave_scene {
            let selected = self.cave().terrain.selected_endpoint();
            file.cave_scene = Some(CaveSceneSource {
                fingerprint: scene.fingerprint,
                source: selected.source,
                passage: selected.passage,
                end: selected.endpoint == CaveEndpoint::End,
            });
            file.cave_portals = Some(
                self.cave()
                    .terrain
                    .endpoint_edits()
                    .iter()
                    .map(|edit| SavedCavePortal {
                        id: portal_id(edit.id),
                        xz_m: edit.xz.to_array(),
                    })
                    .collect(),
            );
        }
        let saved = Saved {
            revision: file.revision,
            tick: file.creek.tick,
        };
        file.write(path)
            .map_err(|error| format!("save Rainline project: {error}"))?;
        self.saved = Some(saved);
        Ok(saved)
    }

    fn restore(&self, file: Checkpoint) -> Result<(ReachAssets, Creek, Saved), String> {
        if file.cave_scene.map(|source| source.fingerprint)
            != self.cave_scene.map(|source| source.fingerprint)
        {
            return Err("Rainline checkpoint belongs to a different FSCN scene".into());
        }
        let saved = Saved {
            revision: file.revision,
            tick: file.creek.tick,
        };
        let boulder = self
            .boulder()
            .translated_to(Vec2::from_array(file.boulder_xz_m))?;
        let ditch = self
            .ditch()
            .recooked(Vec2::from_array(file.ditch_receiver_xz_m), file.bank_recipe)?;
        let cave_xz = file
            .cave_portal_xz_m
            .map_or_else(LiveCave::original_xz, Vec2::from_array);
        let cave = if let Some(scene) = file.cave_scene {
            let selected = CaveEndpointId {
                source: scene.source,
                passage: scene.passage,
                endpoint: if scene.end {
                    CaveEndpoint::End
                } else {
                    CaveEndpoint::Start
                },
            };
            let edits = if let Some(edits) = file.cave_portals {
                edits
                    .into_iter()
                    .map(|edit| {
                        Ok(CaveEndpointEdit {
                            id: endpoint_id(edit.id)?,
                            xz: Vec2::from_array(edit.xz_m),
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?
            } else {
                vec![CaveEndpointEdit {
                    id: selected,
                    xz: cave_xz,
                }]
            };
            let terrain = self
                .cave()
                .terrain
                .restore_endpoints(&edits)?
                .select_endpoint(selected)?;
            if terrain.portal().xz() != cave_xz {
                return Err("saved cave selection does not match its portal positions".into());
            }
            CaveAssets::hydrate(terrain)?
        } else if self.cave().terrain.portal().xz() == cave_xz {
            self.cave().clone()
        } else {
            self.cave().recook(cave_xz)?
        };
        let creek = self.creek.restored(
            file.creek,
            BOULDER_STAMP_ID,
            boulder.mesh(),
            self.ditch(),
            &ditch,
            &cave.terrain,
        )?;
        let cover = RiverCover::build(&boulder);
        let ditch_cover = DitchCover::build(&ditch);
        for mesh in [
            boulder.mesh(),
            ditch.mesh(),
            cover.mesh(),
            ditch_cover.mesh(),
        ] {
            mesh.validate()?;
        }
        Ok((
            ReachAssets {
                boulder: Arc::new(boulder),
                ditch: Arc::new(ditch),
                cover: Arc::new(cover),
                ditch_cover: Arc::new(ditch_cover),
                cave,
            },
            creek,
            saved,
        ))
    }

    fn prepare_reload(&self) -> Result<(Self, Publication), String> {
        let path = self
            .project
            .as_ref()
            .ok_or("Rainline project persistence is disabled")?;
        let file =
            Checkpoint::read(path).map_err(|error| format!("read Rainline project: {error}"))?;
        let (assets, creek, saved) = self.restore(file)?;
        let change = ReachChange::Reload(assets.clone());
        self.stage(assets, creek, change, Some(saved))
    }

    fn stage(
        &self,
        assets: ReachAssets,
        creek: Creek,
        change: ReachChange,
        saved: Option<Saved>,
    ) -> Result<(Self, Publication), String> {
        let (water, lips) = if matches!(&change, ReachChange::CaveSelected(_)) {
            (Mesh::default(), Vec::new())
        } else {
            let (water, lips) = creek.render()?;
            water.validate()?;
            if lips.len() > 128 {
                return Err("updated reach exceeds the waterfall lip budget".into());
            }
            (water, lips)
        };
        let revision = self
            .revision
            .checked_add(1)
            .ok_or("revision limit reached")?;
        let publication = Publication {
            change,
            water,
            bank_film: creek.bank_film(&lips),
            lips,
            revision,
            saved,
        };
        Ok((
            Self {
                assets,
                creek,
                revision,
                saved,
                project: self.project.clone(),
                cave_scene: self.cave_scene,
            },
            publication,
        ))
    }
}

impl CaveAssets {
    fn hydrate(terrain: LiveCave) -> Result<Self, String> {
        let navigation = Arc::new(CaveNavigation::build(&terrain)?);
        let cover = Arc::new(CaveCover::build(&terrain));
        Ok(Self {
            terrain: Arc::new(terrain),
            cover,
            navigation,
        })
    }

    fn select(&self, id: CaveEndpointId) -> Result<Self, String> {
        let terrain = self.terrain.select_endpoint(id)?;
        let navigation = Arc::new(self.navigation.for_selection(&terrain)?);
        Ok(Self {
            terrain: Arc::new(terrain),
            cover: Arc::clone(&self.cover),
            navigation,
        })
    }

    fn recook(&self, portal: Vec2) -> Result<Self, String> {
        let terrain = self.terrain.edited_to(portal)?;
        let cover = self.cover.edited(&self.terrain, &terrain);
        let navigation = Arc::new(CaveNavigation::build(&terrain)?);
        terrain.mesh().validate()?;
        if !cover.mesh().indices.is_empty() {
            cover.mesh().validate()?;
        }
        Ok(Self {
            terrain: Arc::new(terrain),
            cover: Arc::new(cover),
            navigation,
        })
    }
}

#[derive(Clone, Copy)]
enum Target {
    Rock,
    Ditch,
    CavePortal,
}

struct Move {
    target: Target,
    xz: Vec2,
}

struct PreparedRock {
    boulder: Arc<RiverBoulder>,
    cover: Arc<RiverCover>,
}

impl PreparedRock {
    fn cook(assets: &ReachAssets, xz: Vec2) -> Result<Self, String> {
        let boulder = Arc::new(assets.boulder.translated_to(xz)?);
        let cover = Arc::new(assets.cover.edited(&assets.boulder, &boulder));
        boulder.mesh().validate()?;
        if !cover.mesh().indices.is_empty() {
            cover.mesh().validate()?;
        }
        Ok(Self { boulder, cover })
    }
}

struct PreparedDitch {
    ditch: Arc<LiveDitch>,
    cover: Arc<DitchCover>,
}

impl PreparedDitch {
    fn cook(assets: &ReachAssets, xz: Vec2, recipe: RainlineBankRecipe) -> Result<Self, String> {
        let ditch = Arc::new(assets.ditch.recooked(xz, recipe)?);
        let cover = Arc::new(assets.ditch_cover.edited(&assets.ditch, &ditch));
        cover.mesh().validate()?;
        Ok(Self { ditch, cover })
    }
}

enum Work {
    Move(Move),
    EditBank(RainlineBankRecipe),
    SelectCave(CaveEndpointId),
    Rock {
        prepared: Result<PreparedRock, String>,
        started_tick: u64,
    },
    Ditch {
        prepared: Result<PreparedDitch, String>,
        started_tick: u64,
    },
    Cave {
        prepared: Result<CaveAssets, String>,
        started_tick: u64,
        selection_only: bool,
    },
    Save,
    Reload,
}

enum WorkerResult {
    Staged(Staged),
    Saved(Saved),
}

struct Staged {
    publication: Publication,
    accept: SyncSender<bool>,
    available: Arc<AtomicBool>,
}

struct Worker {
    submit: SyncSender<Work>,
    receive: Receiver<Result<WorkerResult, String>>,
    tick: Arc<AtomicU64>,
    peak_pressure: Arc<AtomicU32>,
    water: Receiver<WaterRefresh>,
}

impl Worker {
    fn start(mut reach: Reach) -> std::io::Result<Self> {
        let (submit, requests) = mpsc::sync_channel::<Work>(1);
        let (results, receive) = mpsc::sync_channel(1);
        let (record_water, water) = mpsc::sync_channel(1);
        let tick = Arc::new(AtomicU64::new(reach.creek.tick()));
        let worker_tick = Arc::clone(&tick);
        let peak_pressure = Arc::new(AtomicU32::new(0));
        let worker_pressure = Arc::clone(&peak_pressure);
        std::thread::Builder::new()
            .name("rainline-creek".into())
            .spawn(move || {
                let interval = Duration::from_secs_f32(LIVE_DT);
                let mut next_tick = Instant::now() + interval;
                let mut next_water = reach.creek.tick() + WATER_REFRESH_TICKS;
                loop {
                    let now = Instant::now();
                    if now >= next_tick {
                        let runoff = reach.creek.step();
                        worker_tick.store(reach.creek.tick(), Ordering::Relaxed);
                        if let Some(stats) = reach.creek.cave_pressure_stats() {
                            worker_pressure
                                .fetch_max(stats.max_head_m.to_bits(), Ordering::Relaxed);
                        }
                        // A slow cook should not create a backlog of simulation work.
                        next_tick = now + interval;
                        if reach.creek.tick() >= next_water {
                            next_water = reach.creek.tick() + WATER_REFRESH_TICKS;
                            if let Ok((mesh, lips)) = reach.creek.render() {
                                let _ = record_water.try_send(WaterRefresh {
                                    mesh,
                                    bank_film: reach.creek.bank_film(&lips),
                                    lips,
                                    tick: reach.creek.tick(),
                                    runoff,
                                    revision: reach.revision,
                                });
                            }
                        }
                    }
                    match requests.recv_timeout(next_tick.saturating_duration_since(Instant::now()))
                    {
                        Ok(Work::Save) => {
                            if results.send(reach.save().map(WorkerResult::Saved)).is_err() {
                                break;
                            }
                        }
                        Ok(work) => match match work {
                            Work::Ditch {
                                prepared,
                                started_tick,
                            } => {
                                prepared.and_then(|ditch| reach.prepare_ditch(ditch, started_tick))
                            }
                            Work::Rock {
                                prepared,
                                started_tick,
                            } => prepared.and_then(|rock| reach.prepare_rock(rock, started_tick)),
                            Work::Cave {
                                prepared,
                                started_tick,
                                selection_only,
                            } => prepared.and_then(|cave| {
                                if selection_only {
                                    reach.prepare_cave_selection(cave)
                                } else {
                                    reach.prepare_cave(cave, started_tick)
                                }
                            }),
                            Work::Move(_) | Work::SelectCave(_) | Work::EditBank(_) => {
                                unreachable!("reach geometry is prepared off-thread")
                            }
                            Work::Reload => reach.prepare_reload(),
                            Work::Save => unreachable!("save is acknowledged without a frame"),
                        } {
                            Ok((candidate, publication)) => {
                                let (accept, decision) = mpsc::sync_channel(1);
                                let available = Arc::new(AtomicBool::new(true));
                                if results
                                    .send(Ok(WorkerResult::Staged(Staged {
                                        publication,
                                        accept,
                                        available: Arc::clone(&available),
                                    })))
                                    .is_err()
                                {
                                    break;
                                }
                                let accepted = match decision.recv_timeout(PUBLICATION_TIMEOUT) {
                                    Ok(accepted) => accepted,
                                    Err(mpsc::RecvTimeoutError::Timeout)
                                        if !available.swap(false, Ordering::AcqRel) =>
                                    {
                                        // The renderer has taken the edit for an acquired frame.
                                        decision.recv().unwrap_or(false)
                                    }
                                    Err(_) => false,
                                };
                                if accepted {
                                    reach = candidate;
                                    worker_tick.store(reach.creek.tick(), Ordering::Relaxed);
                                    next_water = reach.creek.tick() + WATER_REFRESH_TICKS;
                                }
                            }
                            Err(reason) => {
                                if results.send(Err(reason)).is_err() {
                                    break;
                                }
                            }
                        },
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })?;
        Ok(Self {
            submit,
            receive,
            tick,
            peak_pressure,
            water,
        })
    }
}

pub(super) struct Authoring {
    server: RainlineAuthoringServer,
    worker: Worker,
    assets: ReachAssets,
    revision: u64,
    project_enabled: bool,
    saved: Option<Saved>,
    pending: Option<RainlineAuthoringRequest>,
    presentation: Option<SyncSender<bool>>,
}

impl Authoring {
    pub fn start(address: SocketAddr, reach: Reach) -> std::io::Result<Self> {
        let server = RainlineAuthoringServer::bind(address)?;
        let assets = reach.assets.clone();
        let (revision, project_enabled, saved) =
            (reach.revision, reach.project.is_some(), reach.saved);
        let worker = Worker::start(reach)?;
        Ok(Self {
            worker,
            server,
            assets,
            revision,
            project_enabled,
            saved,
            pending: None,
            presentation: None,
        })
    }

    pub fn address(&self) -> std::io::Result<SocketAddr> {
        self.server.local_addr()
    }

    pub fn boulder(&self) -> &RiverBoulder {
        &self.assets.boulder
    }

    pub fn ditch(&self) -> &LiveDitch {
        &self.assets.ditch
    }

    pub fn ditch_cover(&self) -> &DitchCover {
        &self.assets.ditch_cover
    }

    pub fn cave(&self) -> &CaveAssets {
        &self.assets.cave
    }

    pub fn tick(&self) -> u64 {
        self.worker.tick.load(Ordering::Relaxed)
    }

    pub fn peak_pressure_head_m(&self) -> f32 {
        f32::from_bits(self.worker.peak_pressure.load(Ordering::Relaxed))
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn is_preparing(&self) -> bool {
        self.pending.is_some() && self.presentation.is_none()
    }

    pub fn refreshed_water(&self) -> Option<WaterRefresh> {
        let update = self.worker.water.try_recv().ok()?;
        (update.revision == self.revision && self.presentation.is_none()).then_some(update)
    }

    fn reply(&mut self, request: RainlineAuthoringRequest, reply: RainlineAuthoringResponse) {
        self.server.reply(request, reply);
    }

    fn position(&self, target: Target) -> Vec2 {
        match target {
            Target::Rock => {
                let position = self.boulder().position();
                Vec2::new(position.x, position.z)
            }
            Target::Ditch => self.ditch().outlet().receiver_xz,
            Target::CavePortal => self.cave().terrain.portal().xz(),
        }
    }

    fn state(&self, target: Target) -> RainlineAuthoringResponse {
        let Vec2 { x: x_m, y: z_m } = self.position(target);
        let revision = self.revision;
        match target {
            Target::Rock => RainlineAuthoringResponse::RockState { revision, x_m, z_m },
            Target::Ditch => RainlineAuthoringResponse::DitchState { revision, x_m, z_m },
            Target::CavePortal => RainlineAuthoringResponse::CavePortalState { revision, x_m, z_m },
        }
    }

    fn bank_state(&self) -> RainlineAuthoringResponse {
        RainlineAuthoringResponse::BankState {
            revision: self.revision,
            recipe: self.ditch().bank_recipe().clone(),
        }
    }

    fn find_bank_plant(&self, xz: Vec2) -> RainlineAuthoringResponse {
        if let Err(reason) = validate_bank_position(xz.to_array()) {
            return RainlineAuthoringResponse::Rejected {
                reason: reason.into(),
            };
        }
        let nearest = self
            .ditch_cover()
            .states()
            .iter()
            .filter(|plant| {
                plant.blades > 0
                    && plant.root.xz().distance_squared(xz) <= 1.5 * 1.5
                    && self.ditch().allows_pin(plant.root.xz())
            })
            .min_by(|a, b| {
                a.root
                    .xz()
                    .distance_squared(xz)
                    .total_cmp(&b.root.xz().distance_squared(xz))
            });
        match nearest {
            Some(plant) => RainlineAuthoringResponse::BankPlant {
                revision: self.revision,
                pin: RainlineBankPin {
                    slot: plant.id as u16,
                    root_xz_m: plant.root.xz().to_array(),
                },
            },
            None => RainlineAuthoringResponse::Rejected {
                reason: "no visible bank plant can attach within 1.5 m of that point".into(),
            },
        }
    }

    fn project_state(&self) -> RainlineAuthoringResponse {
        RainlineAuthoringResponse::ProjectState {
            revision: self.revision,
            enabled: self.project_enabled,
            saved_revision: self.saved.map(|saved| saved.revision),
            saved_tick: self.saved.map(|saved| saved.tick),
        }
    }

    fn path_state(&self, path: Option<&CaveNavPath>) -> RainlineAuthoringResponse {
        let Some(path) = path else {
            return RainlineAuthoringResponse::Rejected {
                reason: "no connected cave route between those floors".into(),
            };
        };
        RainlineAuthoringResponse::CavePathState {
            revision: self.revision,
            waypoints: path.points.len(),
            tiles: path
                .owners
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            length_m: path
                .points
                .windows(2)
                .map(|pair| pair[0].distance(pair[1]))
                .sum(),
        }
    }

    fn cave_portals(&self, offset: u32) -> RainlineAuthoringResponse {
        let cave = &self.cave().terrain;
        let all = cave.endpoints();
        let Some(page) = all.get(offset as usize..) else {
            return RainlineAuthoringResponse::Rejected {
                reason: "portal page is outside the scene".into(),
            };
        };
        RainlineAuthoringResponse::CavePortals {
            revision: self.revision,
            offset,
            total: all.len() as u32,
            selected: portal_id(cave.selected_endpoint()),
            portals: page
                .iter()
                .take(RAINLINE_CAVE_PORTAL_PAGE_SIZE)
                .map(portal_pose)
                .collect(),
        }
    }

    fn cave_selected(&self) -> RainlineAuthoringResponse {
        let cave = &self.cave().terrain;
        cave.endpoints()
            .iter()
            .find(|portal| portal.id == cave.selected_endpoint())
            .map_or_else(
                || RainlineAuthoringResponse::Rejected {
                    reason: "selected portal is missing from the active scene".into(),
                },
                |portal| RainlineAuthoringResponse::CavePortalSelected {
                    revision: self.revision,
                    portal: portal_pose(portal),
                },
            )
    }

    fn submit(&mut self, request: RainlineAuthoringRequest, expected_revision: u64, work: Work) {
        if expected_revision != self.revision {
            self.reply(
                request,
                RainlineAuthoringResponse::Rejected {
                    reason: format!(
                        "stale revision {}; current revision is {}",
                        expected_revision, self.revision
                    ),
                },
            );
        } else {
            if let Work::Move(edit) = &work
                && edit.xz == self.position(edit.target)
            {
                self.reply(request, self.state(edit.target));
                return;
            }
            if let Work::SelectCave(id) = &work
                && *id == self.cave().terrain.selected_endpoint()
            {
                self.reply(request, self.cave_selected());
                return;
            }
            if let Work::EditBank(recipe) = &work
                && recipe == self.ditch().bank_recipe()
            {
                self.reply(request, self.bank_state());
                return;
            }
            self.pending = Some(request);
            if matches!(
                &work,
                Work::Move(_) | Work::SelectCave(_) | Work::EditBank(_)
            ) {
                let assets = self.assets.clone();
                let submit = self.worker.submit.clone();
                let started_tick = self.tick();
                let cook = std::thread::Builder::new()
                    .name("rainline-reach-cook".into())
                    .spawn(move || {
                        // The Neptune worker can keep integrating while RockForge and Flora cook.
                        let prepared = match work {
                            Work::Move(Move {
                                target: Target::Rock,
                                xz,
                            }) => Work::Rock {
                                prepared: PreparedRock::cook(&assets, xz),
                                started_tick,
                            },
                            Work::Move(Move {
                                target: Target::Ditch,
                                xz,
                            }) => Work::Ditch {
                                prepared: PreparedDitch::cook(
                                    &assets,
                                    xz,
                                    assets.ditch.bank_recipe().clone(),
                                ),
                                started_tick,
                            },
                            Work::EditBank(recipe) => Work::Ditch {
                                prepared: PreparedDitch::cook(
                                    &assets,
                                    assets.ditch.outlet().receiver_xz,
                                    recipe,
                                ),
                                started_tick,
                            },
                            Work::Move(Move {
                                target: Target::CavePortal,
                                xz,
                            }) => Work::Cave {
                                prepared: assets.cave.recook(xz),
                                started_tick,
                                selection_only: false,
                            },
                            Work::SelectCave(id) => Work::Cave {
                                prepared: assets.cave.select(id),
                                started_tick,
                                selection_only: true,
                            },
                            _ => unreachable!("only reach geometry authoring uses this worker"),
                        };
                        let _ = submit.send(prepared);
                    });
                if let Err(error) = cook {
                    self.reject(format!("start Rainline reach cook: {error}"));
                }
            } else if let Err(error) = self.worker.submit.try_send(work) {
                self.reject(format!("reach cook unavailable: {error}"));
            }
        }
    }

    fn ready_stage(&mut self) -> Option<Staged> {
        let staged = match self.worker.receive.try_recv() {
            Ok(Ok(WorkerResult::Staged(staged))) => staged,
            Ok(Ok(WorkerResult::Saved(saved))) => {
                self.saved = Some(saved);
                if let Some(request) = self.pending.take() {
                    self.reply(request, self.project_state());
                }
                return None;
            }
            Ok(Err(reason)) => {
                self.reject(reason);
                return None;
            }
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                self.reject("reach cook worker stopped".into());
                return None;
            }
        };
        if !staged.available.swap(false, Ordering::AcqRel) {
            self.reject("reach cook expired before a drawable frame".into());
            return None;
        }
        Some(staged)
    }

    /// Take a complete candidate for the next frame. The worker adopts it after presentation.
    pub fn next(&mut self, eye: Vec3) -> Option<Publication> {
        if self.presentation.is_some() {
            return None;
        }
        if self.pending.is_some() {
            let staged = self.ready_stage()?;
            if !self
                .pending
                .as_ref()
                .is_some_and(|request| self.server.awaiting_reply(request))
            {
                let _ = staged.accept.send(false);
                self.reject("Rainline authoring request expired before publication".into());
                return None;
            }
            let floor = eye.y - 1.68;
            let rock_overlaps = |boulder: &RiverBoulder| {
                boulder
                    .support_below(eye + Vec3::Y * 2.0)
                    .is_some_and(|(height, _)| height > floor + 0.05)
            };
            let ditch_overlaps = |ditch: &LiveDitch| {
                let xz = Vec2::new(eye.x, eye.z);
                let before = self.ditch().height_at(xz);
                let after = ditch.height_at(xz);
                matches!((before, after), (Some(a), Some(b)) if b > a + 0.05 && b > floor + 0.05)
            };
            let overlaps_player = match &staged.publication.change {
                ReachChange::Rock(edit) => rock_overlaps(&edit.boulder),
                ReachChange::Ditch(edit) => ditch_overlaps(&edit.ditch),
                ReachChange::CavePortal(edit) => edit.assets.terrain.overlaps_player(eye),
                ReachChange::CaveSelected(_) => false,
                ReachChange::Reload(assets) => {
                    let previous = &self.cave().terrain;
                    let incoming = &assets.cave.terrain;
                    let cave_changed = if incoming.is_scene() {
                        incoming.endpoint_edits() != previous.endpoint_edits()
                    } else {
                        incoming.portal() != previous.portal()
                    };
                    (assets.boulder.position() != self.boulder().position()
                        && rock_overlaps(&assets.boulder))
                        || ditch_overlaps(&assets.ditch)
                        || (cave_changed && incoming.overlaps_player(eye))
                }
            };
            if overlaps_player {
                let _ = staged.accept.send(false);
                self.reject("move would overlap the player".into());
                return None;
            }
            self.revision = staged.publication.revision;
            self.saved = staged.publication.saved;
            match &staged.publication.change {
                ReachChange::Rock(edit) => {
                    self.assets.boulder = Arc::clone(&edit.boulder);
                    self.assets.cover = Arc::clone(&edit.cover);
                }
                ReachChange::Ditch(edit) => {
                    self.assets.ditch = Arc::clone(&edit.ditch);
                    self.assets.ditch_cover = Arc::clone(&edit.cover);
                }
                ReachChange::CavePortal(edit) => self.assets.cave = edit.assets.clone(),
                ReachChange::CaveSelected(cave) => self.assets.cave = cave.clone(),
                ReachChange::Reload(assets) => self.assets = assets.clone(),
            }
            self.presentation = Some(staged.accept);
            return Some(staged.publication);
        }

        let request = self.server.poll()?;
        match request.command {
            RainlineAuthoringCommand::ReadRock => self.reply(request, self.state(Target::Rock)),
            RainlineAuthoringCommand::ReadDitch => self.reply(request, self.state(Target::Ditch)),
            RainlineAuthoringCommand::ReadBank => self.reply(request, self.bank_state()),
            RainlineAuthoringCommand::FindBankPlant { x_m, z_m } => {
                let reply = self.find_bank_plant(Vec2::new(x_m, z_m));
                self.reply(request, reply);
            }
            RainlineAuthoringCommand::EditBank {
                expected_revision,
                recipe,
            } => {
                self.submit(request, expected_revision, Work::EditBank(recipe));
            }
            RainlineAuthoringCommand::ReadCavePortal => {
                self.reply(request, self.state(Target::CavePortal))
            }
            RainlineAuthoringCommand::ReadSelectedCavePortal => {
                self.reply(request, self.cave_selected())
            }
            RainlineAuthoringCommand::ReadCavePortals { offset } => {
                self.reply(request, self.cave_portals(offset))
            }
            RainlineAuthoringCommand::SelectCavePortal {
                expected_revision,
                id,
            } => match endpoint_id(id) {
                Ok(id) => self.submit(request, expected_revision, Work::SelectCave(id)),
                Err(reason) => self.reply(request, RainlineAuthoringResponse::Rejected { reason }),
            },
            RainlineAuthoringCommand::ReadCavePath => {
                self.reply(
                    request,
                    self.path_state(self.cave().navigation.portal_path()),
                );
            }
            RainlineAuthoringCommand::FindCavePath {
                from_floor_m,
                to_floor_m,
            } => {
                let path = self
                    .cave()
                    .navigation
                    .find_path(Vec3::from_array(from_floor_m), Vec3::from_array(to_floor_m));
                self.reply(request, self.path_state(path.as_ref()));
            }
            RainlineAuthoringCommand::ReadProject => self.reply(request, self.project_state()),
            RainlineAuthoringCommand::SaveProject { expected_revision } => {
                self.submit(request, expected_revision, Work::Save);
            }
            RainlineAuthoringCommand::ReloadProject { expected_revision } => {
                self.submit(request, expected_revision, Work::Reload);
            }
            RainlineAuthoringCommand::MoveRock {
                expected_revision,
                x_m,
                z_m,
            } => self.submit(
                request,
                expected_revision,
                Work::Move(Move {
                    target: Target::Rock,
                    xz: Vec2::new(x_m, z_m),
                }),
            ),
            RainlineAuthoringCommand::MoveDitch {
                expected_revision,
                x_m,
                z_m,
            } => {
                self.submit(
                    request,
                    expected_revision,
                    Work::Move(Move {
                        target: Target::Ditch,
                        xz: Vec2::new(x_m, z_m),
                    }),
                );
            }
            RainlineAuthoringCommand::MoveCavePortal {
                expected_revision,
                x_m,
                z_m,
            } => self.submit(
                request,
                expected_revision,
                Work::Move(Move {
                    target: Target::CavePortal,
                    xz: Vec2::new(x_m, z_m),
                }),
            ),
            RainlineAuthoringCommand::MoveSelectedCavePortal {
                expected_revision,
                id,
                x_m,
                z_m,
            } => {
                if id != portal_id(self.cave().terrain.selected_endpoint()) {
                    self.reply(
                        request,
                        RainlineAuthoringResponse::Rejected {
                            reason:
                                "cave selection changed; read the active portal before moving it"
                                    .into(),
                        },
                    );
                } else if expected_revision == self.revision
                    && Vec2::new(x_m, z_m) == self.position(Target::CavePortal)
                {
                    self.reply(request, self.cave_selected());
                } else {
                    self.submit(
                        request,
                        expected_revision,
                        Work::Move(Move {
                            target: Target::CavePortal,
                            xz: Vec2::new(x_m, z_m),
                        }),
                    );
                }
            }
        }
        None
    }

    fn reject(&mut self, reason: String) {
        if let Some(request) = self.pending.take() {
            self.reply(request, RainlineAuthoringResponse::Rejected { reason });
        }
    }

    pub fn presented(&mut self) {
        if let Some(accept) = self.presentation.take() {
            let _ = accept.send(true);
            if let Some(request) = self.pending.take() {
                let reply = match request.command {
                    RainlineAuthoringCommand::MoveDitch { .. } => self.state(Target::Ditch),
                    RainlineAuthoringCommand::EditBank { .. } => self.bank_state(),
                    RainlineAuthoringCommand::MoveRock { .. } => self.state(Target::Rock),
                    RainlineAuthoringCommand::MoveCavePortal { .. } => {
                        self.state(Target::CavePortal)
                    }
                    RainlineAuthoringCommand::SelectCavePortal { .. } => self.cave_selected(),
                    RainlineAuthoringCommand::MoveSelectedCavePortal { .. } => self.cave_selected(),
                    RainlineAuthoringCommand::ReloadProject { .. } => self.project_state(),
                    _ => unreachable!("only a committed edit publishes a frame"),
                };
                self.reply(request, reply);
            }
        }
    }
}

fn endpoint_id(id: RainlineCavePortalId) -> Result<CaveEndpointId, String> {
    Ok(CaveEndpointId {
        source: foreplay_ir::NodeId::new(id.source, id.generation)
            .ok_or("invalid cave source generation")?,
        passage: id.passage as usize,
        endpoint: if id.end {
            CaveEndpoint::End
        } else {
            CaveEndpoint::Start
        },
    })
}

fn portal_id(id: CaveEndpointId) -> RainlineCavePortalId {
    RainlineCavePortalId {
        source: id.source.index,
        generation: id.source.generation.get(),
        passage: id.passage as u32,
        end: id.endpoint == CaveEndpoint::End,
    }
}

fn portal_pose(portal: &CaveEndpointState) -> RainlineCavePortalPose {
    RainlineCavePortalPose {
        id: portal_id(portal.id),
        xz_m: portal.position.xz().to_array(),
        surface_open: portal.surface_open,
    }
}

pub(super) fn walking_support(
    rock: Option<&RiverBoulder>,
    ditch: Option<&LiveDitch>,
    x: f32,
    z: f32,
    eye_y: f32,
) -> f32 {
    let base = ditch
        .map_or_else(
            || super::road::support_height(x, z),
            |ditch| {
                let step_ceiling = eye_y - 1.68 + 0.34;
                ditch
                    .support_below(Vec3::new(x, step_ceiling, z))
                    .or_else(|| ditch.support_below(Vec3::new(x, f32::MAX, z)))
                    .map(|support| support.height_m)
            },
        )
        .unwrap_or_else(|| super::terrain_height(x, z));
    rock.and_then(|rock| rock.support_below(Vec3::new(x, eye_y + 2.0, z)))
        .map_or(base, |(height, _)| base.max(height))
}
