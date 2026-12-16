//! Convergence §13 — 4-Block Twilight Showcase District Runtime Fixture
//! (`foreplay-core::showcase_district`, `MPL-2.0`).
//!
//! Deterministic 120 Hz urban showcase district built atop `crate::seed_tree_pcg`:
//! - **Four Procedural Blocks:** `NeonDiner`, `TwilightMotel`, `MultiLaneIntersection`,
//!   and `RainAlleys`, all derived from a single root `world_seed` + `RuleSetVersion`
//!   through hierarchical `SeedPath` addressing and continuous `WorldInfluenceFields`.
//! - **Zero-Softlock Modular Interiors:** `NeonDiner` (ground floor) and `TwilightMotel`
//!   (ground + upper floor) generated via `ModularKitCatalog` and verified with
//!   `validate_floor_plan`, with sparse player/scenario mutations persisted in
//!   `ProceduralDiffLog` and replayed idempotently onto freshly regenerated geometry.
//! - **Wet-Night Atmosphere, Traffic, Pedestrians & Co-op Handoff:**
//!   Deterministic 120 Hz simulation of twilight rain wetness, puddles, neon reflections,
//!   4-way multi-lane traffic signals & vehicle throughput/rerouting, alley parkour foot
//!   chases, and `<= 1` tick co-op shard authority handoff.
//! - **Four Acceptance Stories (`ShowcaseScenario`):**
//!   1. `RushHourInTheRain`
//!   2. `DinerAltercation`
//!   3. `AlleywayFootChase`
//!   4. `SeamlessCoopTakeover`

use crate::seed_tree_pcg::{
    CardinalDir, ContentBytesAccounting, DiffOp, FloorPlan, FloorPlanValidationReport,
    InfluenceSample, ModularKitCatalog, ProceduralDiffLog, RuleSetVersion, SeedPath, SeedTreeRng,
    WorldInfluenceFields, validate_floor_plan,
};
use serde::{Deserialize, Serialize};

/// Canonical fixed simulation tick rate for the Showcase District (120 Hz).
pub const SHOWCASE_TICK_HZ: u64 = 120;

/// Fixed timestep duration in seconds (`1.0 / 120.0`).
pub const SHOWCASE_FIXED_DT_S: f32 = 1.0 / 120.0;

/// Default deterministic root world seed for the 4-Block Twilight Showcase District.
pub const DEFAULT_SHOWCASE_WORLD_SEED: u64 = 0x5457_494C_4947_4854;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The four canonical urban blocks composing the Twilight Showcase District.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ShowcaseBlockKind {
    /// 24-hour neon-lit diner with an enterable, destructible procedural interior.
    NeonDiner = 0,
    /// Multi-floor twilight motel with validated procedural interiors.
    TwilightMotel = 1,
    /// Busy 4-way multi-lane intersection with traffic signals, jams, and reroutes.
    MultiLaneIntersection = 2,
    /// Rain-slicked back alleys with procedural parkour vault obstacles and puddles.
    RainAlleys = 3,
}

impl ShowcaseBlockKind {
    /// All four showcase blocks in canonical deterministic order.
    pub const ALL: [Self; 4] = [
        Self::NeonDiner,
        Self::TwilightMotel,
        Self::MultiLaneIntersection,
        Self::RainAlleys,
    ];

    /// Deterministic block index inside district `0`.
    pub const fn block_id(self) -> i32 {
        self as i32
    }

    /// World-space origin `(x, z)` in meters on the 2x2 district grid (64 m blocks).
    pub const fn world_origin(self) -> [f32; 2] {
        match self {
            Self::NeonDiner => [0.0, 0.0],
            Self::TwilightMotel => [64.0, 0.0],
            Self::MultiLaneIntersection => [0.0, 64.0],
            Self::RainAlleys => [64.0, 64.0],
        }
    }
}

/// The four Showcase District acceptance story scenarios (`PLAN.md` §13).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ShowcaseScenario {
    /// Wet-night multi-lane traffic flow, signal cycling, tire spray, and queue rerouting.
    RushHourInTheRain = 0,
    /// Seamless street-to-diner entry, prop/wall destruction via sparse diff-log, and
    /// zero-softlock interior replay validation.
    DinerAltercation = 1,
    /// High-speed rain-alley foot chase across procedural parkour vault obstacles.
    AlleywayFootChase = 2,
    /// Mid-session co-op peer join, compact diff-log sync, and `<= 1` tick authority handoff.
    SeamlessCoopTakeover = 3,
}

/// Parkour vault obstacle placed deterministically along `RainAlleys`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AlleyVaultPoint {
    pub id: u32,
    pub path: SeedPath,
    pub distance_along_alley_m: f32,
    pub height_m: f32,
    pub wet_slip_risk: f32,
}

/// Generated procedural block within the 4-Block Twilight Showcase District.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShowcaseBlock {
    pub kind: ShowcaseBlockKind,
    pub block_id: i32,
    pub seed_path: SeedPath,
    pub world_origin: [f32; 2],
    pub influence: InfluenceSample,
    pub neon_luminance_nits: f32,
    pub interiors: Vec<FloorPlan>,
    pub interior_validations: Vec<FloorPlanValidationReport>,
    pub alley_vaults: Vec<AlleyVaultPoint>,
}

/// Wet-night twilight atmosphere and surface wetness state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WetNightAtmosphere {
    /// Rainfall intensity in `[0.0, 1.0]`.
    pub rain_intensity: f32,
    /// Asphalt/pavement wetness film in `[0.0, 1.0]`.
    pub road_wetness: f32,
    /// Standing puddle area coverage in `[0.0, 1.0]`.
    pub puddle_coverage: f32,
    /// Volumetric twilight fog density in `[0.0, 1.0]`.
    pub fog_density: f32,
    /// Effective glossy neon reflection multiplier derived from wetness & puddles.
    pub neon_reflection_intensity: f32,
    /// Surface wind speed in meters per second.
    pub wind_speed_mps: f32,
    /// Cumulative vehicle tire-spray bursts triggered on wet lanes.
    pub tire_spray_events: u32,
}

impl WetNightAtmosphere {
    /// Initializes twilight wet-night atmosphere modulated by district climate moisture.
    pub fn from_moisture(climate_moisture: f32) -> Self {
        let moisture = climate_moisture.clamp(0.0, 1.0);
        let rain_intensity = (0.65 + moisture * 0.25).clamp(0.55, 0.95);
        let road_wetness = (0.55 + moisture * 0.25).clamp(0.5, 0.9);
        let puddle_coverage = (0.35 + moisture * 0.30).clamp(0.25, 0.85);
        let fog_density = (0.28 + moisture * 0.18).clamp(0.2, 0.65);
        let neon_reflection_intensity = 1.0 + road_wetness * 0.85 + puddle_coverage * 0.65;
        Self {
            rain_intensity,
            road_wetness,
            puddle_coverage,
            fog_density,
            neon_reflection_intensity,
            wind_speed_mps: 4.5 + moisture * 3.0,
            tire_spray_events: 0,
        }
    }

    /// Advances rain accumulation, puddles, and wet neon reflection deterministically.
    pub fn step(&mut self, dt_s: f32, storm_boost: f32) {
        let effective_rain = (self.rain_intensity + storm_boost).clamp(0.0, 1.0);
        let target_wetness = (0.40 + effective_rain * 0.58).clamp(0.0, 1.0);
        let target_puddles = (0.20 + effective_rain * 0.68).clamp(0.0, 1.0);
        let rate = (dt_s * 0.75).clamp(0.0, 1.0);
        self.road_wetness += (target_wetness - self.road_wetness) * rate;
        self.puddle_coverage += (target_puddles - self.puddle_coverage) * (rate * 0.65);
        self.neon_reflection_intensity =
            1.0 + self.road_wetness * 0.85 + self.puddle_coverage * 0.65;
    }
}

/// Active phase of the 4-way multi-lane intersection traffic signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum TrafficPhase {
    NorthSouthGreen = 0,
    NorthSouthYellow = 1,
    EastWestGreen = 2,
    EastWestYellow = 3,
}

/// Deterministic traffic signal controller at `MultiLaneIntersection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrafficSignalState {
    pub phase: TrafficPhase,
    pub phase_ticks: u64,
    pub green_duration_ticks: u64,
    pub yellow_duration_ticks: u64,
    pub cycle_count: u32,
}

impl Default for TrafficSignalState {
    fn default() -> Self {
        Self {
            phase: TrafficPhase::NorthSouthGreen,
            phase_ticks: 0,
            green_duration_ticks: 144, // 1.2 s @ 120 Hz for brisk showcase cycling
            yellow_duration_ticks: 36, // 0.3 s @ 120 Hz
            cycle_count: 0,
        }
    }
}

impl TrafficSignalState {
    /// Advances the traffic signal by one fixed 120 Hz tick.
    pub fn step(&mut self) {
        self.phase_ticks += 1;
        match self.phase {
            TrafficPhase::NorthSouthGreen if self.phase_ticks >= self.green_duration_ticks => {
                self.phase = TrafficPhase::NorthSouthYellow;
                self.phase_ticks = 0;
            }
            TrafficPhase::NorthSouthYellow if self.phase_ticks >= self.yellow_duration_ticks => {
                self.phase = TrafficPhase::EastWestGreen;
                self.phase_ticks = 0;
            }
            TrafficPhase::EastWestGreen if self.phase_ticks >= self.green_duration_ticks => {
                self.phase = TrafficPhase::EastWestYellow;
                self.phase_ticks = 0;
            }
            TrafficPhase::EastWestYellow if self.phase_ticks >= self.yellow_duration_ticks => {
                self.phase = TrafficPhase::NorthSouthGreen;
                self.phase_ticks = 0;
                self.cycle_count += 1;
            }
            _ => {}
        }
    }

    /// Returns `true` if `lane` currently has a green signal.
    pub const fn is_green_for(self, lane: VehicleLane) -> bool {
        match lane {
            VehicleLane::Northbound | VehicleLane::Southbound => {
                matches!(self.phase, TrafficPhase::NorthSouthGreen)
            }
            VehicleLane::Eastbound | VehicleLane::Westbound => {
                matches!(self.phase, TrafficPhase::EastWestGreen)
            }
        }
    }
}

/// Cardinal traffic lane through `MultiLaneIntersection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum VehicleLane {
    Northbound = 0,
    Southbound = 1,
    Eastbound = 2,
    Westbound = 3,
}

impl VehicleLane {
    pub const ALL: [Self; 4] = [
        Self::Northbound,
        Self::Southbound,
        Self::Eastbound,
        Self::Westbound,
    ];

    /// Alternate perpendicular lane used when rerouting around a backed-up queue.
    pub const fn reroute_lane(self) -> Self {
        match self {
            Self::Northbound => Self::Eastbound,
            Self::Southbound => Self::Westbound,
            Self::Eastbound => Self::Southbound,
            Self::Westbound => Self::Northbound,
        }
    }
}

/// Simulated vehicle navigating `MultiLaneIntersection`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleAgent {
    pub id: u32,
    pub lane: VehicleLane,
    /// Signed longitudinal coordinate in meters (`0.0` is the stop line; `+12.0` clears the box).
    pub position_m: f32,
    pub speed_mps: f32,
    pub max_speed_mps: f32,
    pub stopped_ticks: u32,
    pub rerouted: bool,
    pub crossings_completed: u32,
}

/// Functional role for district pedestrian / chase agents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PedestrianRole {
    Patron = 0,
    Bystander = 1,
    Runner = 2,
    Chaser = 3,
}

/// Pedestrian or foot-chase participant simulated in the district.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PedestrianAgent {
    pub id: u32,
    pub role: PedestrianRole,
    pub block: ShowcaseBlockKind,
    pub pos_m: [f32; 2],
    pub speed_mps: f32,
    pub stamina: f32,
    pub vaults_completed: u32,
    pub next_vault_idx: usize,
    pub cover_transitions: u32,
    pub alert_level: f32,
}

/// Authority lifecycle state for seamless co-op shard handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CoopAuthorityState {
    HostAuthoritative = 0,
    HandoffPending = 1,
    PeerAuthoritative = 2,
}

/// Deterministic co-op peer handoff & sparse diff replication state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoopHandoffState {
    pub shard_id: u32,
    pub host_peer_id: u32,
    pub joining_peer_id: Option<u32>,
    pub authority_peer_id: u32,
    pub state: CoopAuthorityState,
    pub handoff_requested_tick: Option<u64>,
    pub handoff_completed_tick: Option<u64>,
    pub handoff_latency_ticks: u64,
    pub replicated_diff_entries: usize,
    pub synced_world_digest: u64,
}

impl Default for CoopHandoffState {
    fn default() -> Self {
        Self {
            shard_id: 1,
            host_peer_id: 1,
            joining_peer_id: None,
            authority_peer_id: 1,
            state: CoopAuthorityState::HostAuthoritative,
            handoff_requested_tick: None,
            handoff_completed_tick: None,
            handoff_latency_ticks: 0,
            replicated_diff_entries: 0,
            synced_world_digest: 0,
        }
    }
}

/// Detailed quantitative metrics captured from a Showcase District scenario run.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioMetrics {
    pub traffic_throughput: u32,
    pub traffic_signal_cycles: u32,
    pub traffic_reroutes: u32,
    pub tire_spray_events: u32,
    pub road_wetness: f32,
    pub puddle_coverage: f32,
    pub interior_total_rooms: usize,
    pub interior_reachable_rooms: usize,
    pub interior_zero_softlocks: bool,
    pub diff_log_entries: usize,
    pub diff_replay_verified: bool,
    pub chase_vaults_completed: u32,
    pub chase_min_separation_m: f32,
    pub chase_final_separation_m: f32,
    pub coop_handoff_completed: bool,
    pub coop_handoff_latency_ticks: u64,
    pub coop_replicated_diffs: usize,
}

/// Verification receipt returned by `run_scenario`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScenarioReceipt {
    pub scenario: ShowcaseScenario,
    pub world_seed: u64,
    pub rule_set: RuleSetVersion,
    pub ticks_executed: u64,
    pub tick_hz: u64,
    pub digest: u64,
    pub passed: bool,
    pub metrics: ScenarioMetrics,
    pub content_bytes_ratio: f64,
}

/// Deterministic runtime fixture for the 4-Block Twilight Showcase District.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShowcaseDistrictWorld {
    pub world_seed: u64,
    pub rule_set: RuleSetVersion,
    pub tick: u64,
    pub catalog: ModularKitCatalog,
    pub influence_fields: WorldInfluenceFields,
    pub blocks: Vec<ShowcaseBlock>,
    pub diff_log: ProceduralDiffLog,
    pub atmosphere: WetNightAtmosphere,
    pub traffic_signal: TrafficSignalState,
    pub vehicles: Vec<VehicleAgent>,
    pub traffic_throughput: u32,
    pub traffic_reroutes: u32,
    pub pedestrians: Vec<PedestrianAgent>,
    pub coop: CoopHandoffState,
    chase_min_separation_m: f32,
    chase_final_separation_m: f32,
    diff_replay_verified: bool,
}

impl ShowcaseDistrictWorld {
    /// Generates all 4 deterministic Showcase District blocks from a single root
    /// `(world_seed, rule_set)` via `seed_tree_pcg`, validating zero softlocks on
    /// all diner & motel interiors and spawning initial traffic, atmosphere,
    /// pedestrian/chaser, and co-op shard state.
    pub fn new(world_seed: u64, rule_set: RuleSetVersion) -> Self {
        let catalog = ModularKitCatalog::default_urban_kit();
        let influence_fields = WorldInfluenceFields::new(world_seed, rule_set);
        let diff_log = ProceduralDiffLog::new(world_seed, rule_set);

        let mut blocks = Vec::with_capacity(ShowcaseBlockKind::ALL.len());
        let mut moisture_sum = 0.0_f32;

        for kind in ShowcaseBlockKind::ALL {
            let block_id = kind.block_id();
            let origin = kind.world_origin();
            let block_path = SeedPath::world().district(0).block(block_id);
            let influence = influence_fields.sample(origin[0] + 32.0, origin[1] + 32.0);
            moisture_sum += influence.climate_moisture;

            let mut interiors = Vec::new();
            let mut interior_validations = Vec::new();
            let mut alley_vaults = Vec::new();

            match kind {
                ShowcaseBlockKind::NeonDiner => {
                    let lot_path = block_path.lot(0);
                    let diner_plan =
                        catalog.generate_floor_plan(world_seed, rule_set, lot_path, 0, 0, influence);
                    let validation = validate_floor_plan(&diner_plan);
                    interiors.push(diner_plan);
                    interior_validations.push(validation);
                }
                ShowcaseBlockKind::TwilightMotel => {
                    let lot_path = block_path.lot(0);
                    for floor_idx in 0..=1_i16 {
                        let motel_floor = catalog.generate_floor_plan(
                            world_seed,
                            rule_set,
                            lot_path,
                            0,
                            floor_idx,
                            influence,
                        );
                        let validation = validate_floor_plan(&motel_floor);
                        interiors.push(motel_floor);
                        interior_validations.push(validation);
                    }
                }
                ShowcaseBlockKind::MultiLaneIntersection => {}
                ShowcaseBlockKind::RainAlleys => {
                    let alley_lot = block_path.lot(0);
                    let mut alley_rng = SeedTreeRng::from_path(world_seed, rule_set, alley_lot);
                    for v_idx in 0..5_u32 {
                        let vault_path = alley_lot.prop(v_idx);
                        let base_dist = 8.0 + (v_idx as f32) * 11.0;
                        let jitter = alley_rng.range_f32(-1.25, 1.25);
                        alley_vaults.push(AlleyVaultPoint {
                            id: v_idx,
                            path: vault_path,
                            distance_along_alley_m: base_dist + jitter,
                            height_m: alley_rng.range_f32(0.85, 1.35),
                            wet_slip_risk: alley_rng.range_f32(0.10, 0.32),
                        });
                    }
                }
            }

            let neon_luminance_nits = match kind {
                ShowcaseBlockKind::NeonDiner => 950.0,
                ShowcaseBlockKind::TwilightMotel => 480.0,
                ShowcaseBlockKind::MultiLaneIntersection => 340.0,
                ShowcaseBlockKind::RainAlleys => 160.0,
            };

            blocks.push(ShowcaseBlock {
                kind,
                block_id,
                seed_path: block_path,
                world_origin: origin,
                influence,
                neon_luminance_nits,
                interiors,
                interior_validations,
                alley_vaults,
            });
        }

        let avg_moisture = moisture_sum / (ShowcaseBlockKind::ALL.len() as f32);
        let atmosphere = WetNightAtmosphere::from_moisture(avg_moisture);

        // Spawn deterministic vehicles across all 4 cardinal lanes of MultiLaneIntersection
        let traffic_path = SeedPath::world()
            .district(0)
            .block(ShowcaseBlockKind::MultiLaneIntersection.block_id())
            .lot(1);
        let mut traffic_rng = SeedTreeRng::from_path(world_seed, rule_set, traffic_path);
        let mut vehicles = Vec::with_capacity(12);
        let mut next_vehicle_id = 0_u32;
        for lane in VehicleLane::ALL {
            for slot in 0..3_u32 {
                let start_pos = -6.0 - (slot as f32) * 11.0 - traffic_rng.range_f32(0.0, 2.0);
                let max_speed_mps = traffic_rng.range_f32(11.5, 15.5);
                vehicles.push(VehicleAgent {
                    id: next_vehicle_id,
                    lane,
                    position_m: start_pos,
                    speed_mps: max_speed_mps * 0.5,
                    max_speed_mps,
                    stopped_ticks: 0,
                    rerouted: false,
                    crossings_completed: 0,
                });
                next_vehicle_id += 1;
            }
        }

        // Spawn deterministic pedestrians: diner patron, bystanders, alley runner & chaser
        let pedestrians = vec![
            PedestrianAgent {
                id: 0,
                role: PedestrianRole::Patron,
                block: ShowcaseBlockKind::NeonDiner,
                pos_m: [16.0, 4.0],
                speed_mps: 1.8,
                stamina: 1.0,
                vaults_completed: 0,
                next_vault_idx: 0,
                cover_transitions: 0,
                alert_level: 0.1,
            },
            PedestrianAgent {
                id: 1,
                role: PedestrianRole::Bystander,
                block: ShowcaseBlockKind::NeonDiner,
                pos_m: [22.0, 12.0],
                speed_mps: 1.2,
                stamina: 1.0,
                vaults_completed: 0,
                next_vault_idx: 0,
                cover_transitions: 0,
                alert_level: 0.05,
            },
            PedestrianAgent {
                id: 2,
                role: PedestrianRole::Bystander,
                block: ShowcaseBlockKind::TwilightMotel,
                pos_m: [72.0, 14.0],
                speed_mps: 1.3,
                stamina: 1.0,
                vaults_completed: 0,
                next_vault_idx: 0,
                cover_transitions: 0,
                alert_level: 0.05,
            },
            PedestrianAgent {
                id: 3,
                role: PedestrianRole::Runner,
                block: ShowcaseBlockKind::RainAlleys,
                pos_m: [68.0, 68.0],
                speed_mps: 6.4,
                stamina: 1.0,
                vaults_completed: 0,
                next_vault_idx: 0,
                cover_transitions: 0,
                alert_level: 0.85,
            },
            PedestrianAgent {
                id: 4,
                role: PedestrianRole::Chaser,
                block: ShowcaseBlockKind::RainAlleys,
                pos_m: [64.0, 68.0],
                speed_mps: 6.1,
                stamina: 1.0,
                vaults_completed: 0,
                next_vault_idx: 0,
                cover_transitions: 0,
                alert_level: 0.95,
            },
        ];

        Self {
            world_seed,
            rule_set,
            tick: 0,
            catalog,
            influence_fields,
            blocks,
            diff_log,
            atmosphere,
            traffic_signal: TrafficSignalState::default(),
            vehicles,
            traffic_throughput: 0,
            traffic_reroutes: 0,
            pedestrians,
            coop: CoopHandoffState::default(),
            chase_min_separation_m: 4.0,
            chase_final_separation_m: 4.0,
            diff_replay_verified: false,
        }
    }

    /// Returns a reference to the requested block.
    pub fn block(&self, kind: ShowcaseBlockKind) -> Option<&ShowcaseBlock> {
        self.blocks.iter().find(|b| b.kind == kind)
    }

    /// Returns a mutable reference to the requested block.
    pub fn block_mut(&mut self, kind: ShowcaseBlockKind) -> Option<&mut ShowcaseBlock> {
        self.blocks.iter_mut().find(|b| b.kind == kind)
    }

    /// Returns `true` if every generated interior floor plan across all blocks passes
    /// `validate_floor_plan` with zero softlocks and zero overlapping cells.
    pub fn all_interiors_valid(&self) -> bool {
        let mut any_interior = false;
        for block in &self.blocks {
            for report in &block.interior_validations {
                any_interior = true;
                if !report.is_valid {
                    return false;
                }
            }
        }
        any_interior
    }

    /// Computes procedural vs. static-baked content-bytes accounting across all
    /// generated interiors in the district.
    pub fn content_bytes_accounting(&self) -> ContentBytesAccounting {
        let plans: Vec<&FloorPlan> = self
            .blocks
            .iter()
            .flat_map(|b| b.interiors.iter())
            .collect();
        self.diff_log.content_bytes_accounting(&plans)
    }

    /// Regenerates all interiors from scratch from `(world_seed, rule_set)` and replays
    /// `self.diff_log`, verifying bit-exact equivalence and zero-softlock reachability.
    pub fn verify_diff_log_replay(&mut self) -> bool {
        let mut all_matched = true;
        for block in &mut self.blocks {
            for (idx, live_plan) in block.interiors.iter().enumerate() {
                let mut regenerated = self.catalog.generate_floor_plan(
                    self.world_seed,
                    self.rule_set,
                    live_plan.lot_path,
                    live_plan.building_path.building.unwrap_or(0),
                    live_plan.floor_index,
                    live_plan.influence,
                );
                let _summary = self.diff_log.apply_to_floor_plan(&mut regenerated);
                let report = validate_floor_plan(&regenerated);
                if regenerated != *live_plan || !report.is_valid {
                    all_matched = false;
                }
                if let Some(slot) = block.interior_validations.get_mut(idx) {
                    *slot = report;
                }
            }
        }
        self.diff_replay_verified = all_matched;
        all_matched
    }

    /// Executes a single deterministic 120 Hz step for the active `scenario`.
    pub fn step(&mut self, scenario: ShowcaseScenario, total_ticks: u64) {
        self.tick += 1;

        let storm_boost = match scenario {
            ShowcaseScenario::RushHourInTheRain => 0.18,
            ShowcaseScenario::AlleywayFootChase => 0.12,
            ShowcaseScenario::DinerAltercation | ShowcaseScenario::SeamlessCoopTakeover => 0.05,
        };
        self.atmosphere.step(SHOWCASE_FIXED_DT_S, storm_boost);

        self.step_traffic(scenario);
        self.step_scenario_events(scenario, total_ticks);
    }

    fn step_traffic(&mut self, scenario: ShowcaseScenario) {
        self.traffic_signal.step();

        let wetness = self.atmosphere.road_wetness;
        let wet_grip = (1.0 - wetness * 0.22).clamp(0.65, 1.0);
        let allow_reroute = matches!(scenario, ShowcaseScenario::RushHourInTheRain);

        // Snapshot lane positions for deterministic headway calculation
        let snapshot: Vec<(u32, VehicleLane, f32)> = self
            .vehicles
            .iter()
            .map(|v| (v.id, v.lane, v.position_m))
            .collect();

        for vehicle in &mut self.vehicles {
            let green = self.traffic_signal.is_green_for(vehicle.lane);
            let mut min_gap = f32::INFINITY;
            for &(other_id, other_lane, other_pos) in &snapshot {
                if other_id != vehicle.id && other_lane == vehicle.lane {
                    let gap = other_pos - vehicle.position_m;
                    if gap > 0.0 && gap < min_gap {
                        min_gap = gap;
                    }
                }
            }

            let approaching_stop = vehicle.position_m > -9.0 && vehicle.position_m <= 0.2;
            let must_stop = (!green && approaching_stop) || min_gap < 6.5;

            if must_stop {
                let decel = 14.0 * wet_grip;
                vehicle.speed_mps = (vehicle.speed_mps - decel * SHOWCASE_FIXED_DT_S).max(0.0);
                if vehicle.speed_mps < 0.25 {
                    vehicle.stopped_ticks += 1;
                }
                if allow_reroute && !vehicle.rerouted && vehicle.stopped_ticks >= 48 {
                    vehicle.lane = vehicle.lane.reroute_lane();
                    vehicle.position_m = -18.0;
                    vehicle.stopped_ticks = 0;
                    vehicle.rerouted = true;
                    self.traffic_reroutes += 1;
                }
            } else {
                vehicle.stopped_ticks = 0;
                let target_speed = vehicle.max_speed_mps * wet_grip;
                let accel = 7.5 * wet_grip;
                vehicle.speed_mps =
                    (vehicle.speed_mps + accel * SHOWCASE_FIXED_DT_S).min(target_speed);
            }

            let prev_pos = vehicle.position_m;
            vehicle.position_m += vehicle.speed_mps * SHOWCASE_FIXED_DT_S;

            // Crossing the intersection clearance line (+12.0 m) counts as throughput
            if prev_pos < 12.0 && vehicle.position_m >= 12.0 {
                vehicle.crossings_completed += 1;
                self.traffic_throughput += 1;
                if wetness >= 0.45 && vehicle.speed_mps >= 4.0 {
                    self.atmosphere.tire_spray_events += 1;
                }
            }

            // Wrap vehicles smoothly back onto the approach corridor
            if vehicle.position_m >= 36.0 {
                vehicle.position_m -= 72.0;
            }
        }
    }

    fn step_scenario_events(&mut self, scenario: ShowcaseScenario, total_ticks: u64) {
        match scenario {
            ShowcaseScenario::RushHourInTheRain => {
                // Pedestrians wait near crosswalks and shelter awnings
                for ped in &mut self.pedestrians {
                    ped.pos_m[0] += ped.speed_mps * 0.2 * SHOWCASE_FIXED_DT_S;
                    ped.alert_level = (ped.alert_level + 0.001).min(0.4);
                }
            }
            ShowcaseScenario::DinerAltercation => {
                self.step_diner_altercation(total_ticks);
            }
            ShowcaseScenario::AlleywayFootChase => {
                self.step_alleyway_foot_chase();
            }
            ShowcaseScenario::SeamlessCoopTakeover => {
                self.step_coop_takeover(total_ticks);
            }
        }
    }

    fn step_diner_altercation(&mut self, total_ticks: u64) {
        let open_tick = (total_ticks / 6).max(1);
        let smash_tick = (total_ticks / 3).max(2);
        let breach_tick = (total_ticks / 2).max(3);
        let verify_tick = total_ticks.max(4);

        if self.tick == open_tick
            && let Some(diner) = self
                .blocks
                .iter_mut()
                .find(|b| b.kind == ShowcaseBlockKind::NeonDiner)
            && let Some(plan) = diner.interiors.first_mut()
            && let Some(entry_portal) = plan.door_portals.first()
        {
            let door_path = entry_portal.path;
            self.diff_log
                .record(door_path, self.tick, DiffOp::SetDoorOpen { open: true });
            self.diff_log.apply_to_floor_plan(plan);
        }

        if self.tick == smash_tick
            && let Some(diner) = self
                .blocks
                .iter_mut()
                .find(|b| b.kind == ShowcaseBlockKind::NeonDiner)
            && let Some(plan) = diner.interiors.first_mut()
            && let Some(prop) = plan.props.first()
        {
            let prop_path = prop.path;
            self.diff_log
                .record(prop_path, self.tick, DiffOp::RemoveProp);
            self.diff_log.apply_to_floor_plan(plan);
        }

        if self.tick == breach_tick
            && let Some(diner) = self
                .blocks
                .iter_mut()
                .find(|b| b.kind == ShowcaseBlockKind::NeonDiner)
            && let Some(plan) = diner.interiors.first_mut()
        {
            let breach_cell = plan.entry_door_cell;
            let breach_path = plan.floor_path.room(0).prop(88_001);
            let cover_prop_path = plan.floor_path.room(0).prop(88_002);
            self.diff_log.record(
                breach_path,
                self.tick,
                DiffOp::BreachWall {
                    cell: breach_cell,
                    dir: CardinalDir::North,
                },
            );
            self.diff_log.record(
                cover_prop_path,
                self.tick,
                DiffOp::PlaceProp {
                    kit_piece_id: 701,
                    cell: breach_cell,
                    local_offset: [0.35, 0.0, 0.25],
                    yaw_deg: 90.0,
                },
            );
            self.diff_log.apply_to_floor_plan(plan);
            if let Some(report) = diner.interior_validations.first_mut() {
                *report = validate_floor_plan(plan);
            }
        }

        // Update patron & bystanders reacting inside the diner
        for ped in &mut self.pedestrians {
            if ped.block == ShowcaseBlockKind::NeonDiner {
                ped.alert_level = (ped.alert_level + 0.015).min(1.0);
                if self.tick == smash_tick || self.tick == breach_tick {
                    ped.cover_transitions += 1;
                }
                ped.pos_m[1] += ped.speed_mps * SHOWCASE_FIXED_DT_S;
            }
        }

        if self.tick == verify_tick {
            let _ = self.verify_diff_log_replay();
        }
    }

    fn step_alleyway_foot_chase(&mut self) {
        let vaults: Vec<AlleyVaultPoint> = self
            .block(ShowcaseBlockKind::RainAlleys)
            .map(|b| b.alley_vaults.clone())
            .unwrap_or_default();
        let wetness = self.atmosphere.road_wetness;
        let wet_traction = (1.0 - wetness * 0.14).clamp(0.75, 1.0);

        let mut runner_x = 0.0_f32;
        let mut chaser_x = 0.0_f32;

        for ped in &mut self.pedestrians {
            if !matches!(ped.role, PedestrianRole::Runner | PedestrianRole::Chaser) {
                continue;
            }
            let base_sprint = match ped.role {
                PedestrianRole::Runner => 7.2,
                PedestrianRole::Chaser => 6.85,
                _ => ped.speed_mps,
            };
            ped.speed_mps = base_sprint * wet_traction;
            ped.pos_m[0] += ped.speed_mps * SHOWCASE_FIXED_DT_S;
            ped.stamina = (ped.stamina - 0.0005).max(0.25);

            // Check if the agent reached the next procedural alley vault obstacle
            let alley_origin_x = ShowcaseBlockKind::RainAlleys.world_origin()[0];
            let local_dist = ped.pos_m[0] - alley_origin_x;
            if let Some(vault) = vaults.get(ped.next_vault_idx)
                && local_dist >= vault.distance_along_alley_m
            {
                ped.vaults_completed += 1;
                ped.next_vault_idx += 1;
                // Deterministic vault momentum boost attenuated slightly by wet slip risk
                let boost = (1.0 - vault.wet_slip_risk * wetness) * 0.85;
                ped.pos_m[0] += boost.max(0.25);
            }

            match ped.role {
                PedestrianRole::Runner => runner_x = ped.pos_m[0],
                PedestrianRole::Chaser => chaser_x = ped.pos_m[0],
                _ => {}
            }
        }

        let separation = libm::fabsf(runner_x - chaser_x);
        if self.tick == 1 || separation < self.chase_min_separation_m {
            self.chase_min_separation_m = separation;
        }
        self.chase_final_separation_m = separation;
    }

    fn step_coop_takeover(&mut self, total_ticks: u64) {
        let mutate_tick = (total_ticks / 4).max(1);
        let request_tick = (total_ticks / 2).max(2);

        // Host records live world mutations before peer takeover
        if self.tick == mutate_tick {
            if let Some(diner) = self
                .blocks
                .iter_mut()
                .find(|b| b.kind == ShowcaseBlockKind::NeonDiner)
                && let Some(plan) = diner.interiors.first_mut()
                && let Some(portal) = plan.door_portals.first()
            {
                let path = portal.path;
                self.diff_log
                    .record(path, self.tick, DiffOp::SetDoorOpen { open: true });
                self.diff_log.apply_to_floor_plan(plan);
            }
            if let Some(motel) = self
                .blocks
                .iter_mut()
                .find(|b| b.kind == ShowcaseBlockKind::TwilightMotel)
                && let Some(plan) = motel.interiors.first_mut()
                && let Some(prop) = plan.props.first()
            {
                let path = prop.path;
                self.diff_log
                    .record(path, self.tick, DiffOp::RemoveProp);
                self.diff_log.apply_to_floor_plan(plan);
            }
        }

        // Tick N: Peer #2 joins shard and requests authority takeover
        if self.tick == request_tick && self.coop.state == CoopAuthorityState::HostAuthoritative {
            self.coop.joining_peer_id = Some(2);
            self.coop.handoff_requested_tick = Some(self.tick);
            self.coop.state = CoopAuthorityState::HandoffPending;
            return;
        }

        // Tick N+1: Peer #2 replays compact sparse diff-log, confirms zero softlocks,
        // and assumes shard authority within 1 tick (`handoff_latency_ticks == 1`).
        if self.coop.state == CoopAuthorityState::HandoffPending
            && let Some(req_tick) = self.coop.handoff_requested_tick
            && self.tick > req_tick
        {
            let verified = self.verify_diff_log_replay();
            if verified {
                let new_peer = self.coop.joining_peer_id.unwrap_or(2);
                self.coop.authority_peer_id = new_peer;
                self.coop.handoff_completed_tick = Some(self.tick);
                self.coop.handoff_latency_ticks = self.tick - req_tick;
                self.coop.replicated_diff_entries = self.diff_log.len();
                self.coop.state = CoopAuthorityState::PeerAuthoritative;
                self.coop.synced_world_digest =
                    self.canonical_digest(ShowcaseScenario::SeamlessCoopTakeover);
            }
        }
    }

    /// Computes a canonical, cross-platform FNV-1a 64-bit digest of the entire
    /// Showcase District simulation state.
    pub fn canonical_digest(&self, scenario: ShowcaseScenario) -> u64 {
        let mut h = FNV1A_64_OFFSET_BASIS;
        h = fnv1a_mix_bytes(h, b"FP_SHOWCASE_DISTRICT_V1");
        h = fnv1a_mix_u64(h, self.world_seed);
        h = fnv1a_mix_u64(h, self.rule_set.pack_u64());
        h = fnv1a_mix_byte(h, scenario as u8);
        h = fnv1a_mix_u64(h, self.tick);

        // Atmosphere
        h = fnv1a_mix_f32(h, self.atmosphere.rain_intensity);
        h = fnv1a_mix_f32(h, self.atmosphere.road_wetness);
        h = fnv1a_mix_f32(h, self.atmosphere.puddle_coverage);
        h = fnv1a_mix_f32(h, self.atmosphere.fog_density);
        h = fnv1a_mix_f32(h, self.atmosphere.neon_reflection_intensity);
        h = fnv1a_mix_u32(h, self.atmosphere.tire_spray_events);

        // Traffic
        h = fnv1a_mix_byte(h, self.traffic_signal.phase as u8);
        h = fnv1a_mix_u64(h, self.traffic_signal.phase_ticks);
        h = fnv1a_mix_u32(h, self.traffic_signal.cycle_count);
        h = fnv1a_mix_u32(h, self.traffic_throughput);
        h = fnv1a_mix_u32(h, self.traffic_reroutes);
        for v in &self.vehicles {
            h = fnv1a_mix_u32(h, v.id);
            h = fnv1a_mix_byte(h, v.lane as u8);
            h = fnv1a_mix_f32(h, v.position_m);
            h = fnv1a_mix_f32(h, v.speed_mps);
            h = fnv1a_mix_byte(h, u8::from(v.rerouted));
            h = fnv1a_mix_u32(h, v.crossings_completed);
        }

        // Pedestrians & chase
        for p in &self.pedestrians {
            h = fnv1a_mix_u32(h, p.id);
            h = fnv1a_mix_byte(h, p.role as u8);
            h = fnv1a_mix_byte(h, p.block as u8);
            h = fnv1a_mix_f32(h, p.pos_m[0]);
            h = fnv1a_mix_f32(h, p.pos_m[1]);
            h = fnv1a_mix_u32(h, p.vaults_completed);
            h = fnv1a_mix_u32(h, p.cover_transitions);
            h = fnv1a_mix_f32(h, p.alert_level);
        }

        // Procedural blocks, interiors & diff-log
        for b in &self.blocks {
            h = fnv1a_mix_byte(h, b.kind as u8);
            h = fnv1a_mix_u32(h, b.interiors.len() as u32);
            for plan in &b.interiors {
                h = fnv1a_mix_u32(h, plan.rooms.len() as u32);
                h = fnv1a_mix_u32(h, plan.cells.len() as u32);
                let open_doors = plan.door_portals.iter().filter(|d| d.is_open).count() as u32;
                let removed_props = plan.props.iter().filter(|p| p.removed).count() as u32;
                let breached_cells = plan
                    .cells
                    .iter()
                    .filter(|c| c.breached_walls != 0)
                    .count() as u32;
                h = fnv1a_mix_u32(h, open_doors);
                h = fnv1a_mix_u32(h, removed_props);
                h = fnv1a_mix_u32(h, breached_cells);
            }
            for rep in &b.interior_validations {
                h = fnv1a_mix_byte(h, u8::from(rep.is_valid));
                h = fnv1a_mix_u32(h, rep.reachable_rooms as u32);
            }
        }
        h = fnv1a_mix_u32(h, self.diff_log.len() as u32);
        h = fnv1a_mix_u32(h, self.diff_log.diff_entries_bytes() as u32);

        // Co-op handoff state
        h = fnv1a_mix_u32(h, self.coop.authority_peer_id);
        h = fnv1a_mix_byte(h, self.coop.state as u8);
        h = fnv1a_mix_u64(h, self.coop.handoff_latency_ticks);
        h = fnv1a_mix_u32(h, self.coop.replicated_diff_entries as u32);

        h
    }

    /// Runs `scenario` deterministically for `ticks` fixed 120 Hz steps and returns
    /// its verification `ScenarioReceipt`.
    pub fn run_scenario(&mut self, scenario: ShowcaseScenario, ticks: u64) -> ScenarioReceipt {
        for _ in 0..ticks {
            self.step(scenario, ticks);
        }

        let mut interior_total_rooms = 0usize;
        let mut interior_reachable_rooms = 0usize;
        for block in &self.blocks {
            for report in &block.interior_validations {
                interior_total_rooms += report.total_rooms;
                interior_reachable_rooms += report.reachable_rooms;
            }
        }
        let interior_zero_softlocks = self.all_interiors_valid();

        let chase_vaults_completed = self
            .pedestrians
            .iter()
            .filter(|p| matches!(p.role, PedestrianRole::Runner))
            .map(|p| p.vaults_completed)
            .sum();

        let accounting = self.content_bytes_accounting();
        let content_bytes_ratio = accounting.compression_ratio;

        let coop_handoff_completed = self.coop.state == CoopAuthorityState::PeerAuthoritative
            && self.coop.handoff_completed_tick.is_some();

        let metrics = ScenarioMetrics {
            traffic_throughput: self.traffic_throughput,
            traffic_signal_cycles: self.traffic_signal.cycle_count,
            traffic_reroutes: self.traffic_reroutes,
            tire_spray_events: self.atmosphere.tire_spray_events,
            road_wetness: self.atmosphere.road_wetness,
            puddle_coverage: self.atmosphere.puddle_coverage,
            interior_total_rooms,
            interior_reachable_rooms,
            interior_zero_softlocks,
            diff_log_entries: self.diff_log.len(),
            diff_replay_verified: self.diff_replay_verified,
            chase_vaults_completed,
            chase_min_separation_m: self.chase_min_separation_m,
            chase_final_separation_m: self.chase_final_separation_m,
            coop_handoff_completed,
            coop_handoff_latency_ticks: self.coop.handoff_latency_ticks,
            coop_replicated_diffs: self.coop.replicated_diff_entries,
        };

        let base_ok = self.blocks.len() == 4
            && interior_zero_softlocks
            && interior_total_rooms > 0
            && interior_reachable_rooms == interior_total_rooms
            && content_bytes_ratio > 100.0;

        let scenario_ok = match scenario {
            ShowcaseScenario::RushHourInTheRain => {
                metrics.traffic_throughput > 0
                    && metrics.traffic_signal_cycles > 0
                    && metrics.road_wetness >= 0.5
                    && metrics.tire_spray_events > 0
            }
            ShowcaseScenario::DinerAltercation => {
                metrics.diff_log_entries >= 3
                    && metrics.diff_replay_verified
                    && metrics.interior_zero_softlocks
            }
            ShowcaseScenario::AlleywayFootChase => {
                metrics.chase_vaults_completed >= 2
                    && metrics.chase_final_separation_m > 0.0
                    && metrics.chase_min_separation_m.is_finite()
            }
            ShowcaseScenario::SeamlessCoopTakeover => {
                metrics.coop_handoff_completed
                    && metrics.coop_handoff_latency_ticks <= 1
                    && metrics.coop_replicated_diffs > 0
                    && metrics.diff_replay_verified
            }
        };

        let digest = self.canonical_digest(scenario);

        ScenarioReceipt {
            scenario,
            world_seed: self.world_seed,
            rule_set: self.rule_set,
            ticks_executed: self.tick,
            tick_hz: SHOWCASE_TICK_HZ,
            digest,
            passed: base_ok && scenario_ok,
            metrics,
            content_bytes_ratio,
        }
    }
}

/// Convenience entry point that instantiates the canonical 4-Block Twilight Showcase
/// District (`DEFAULT_SHOWCASE_WORLD_SEED`, `RuleSetVersion::default()`) and runs
/// `scenario` deterministically at 120 Hz for `ticks` steps.
pub fn run_scenario(scenario: ShowcaseScenario, ticks: u64) -> ScenarioReceipt {
    let mut world =
        ShowcaseDistrictWorld::new(DEFAULT_SHOWCASE_WORLD_SEED, RuleSetVersion::default());
    world.run_scenario(scenario, ticks)
}

#[inline]
const fn fnv1a_mix_byte(hash: u64, byte: u8) -> u64 {
    (hash ^ (byte as u64)).wrapping_mul(FNV1A_64_PRIME)
}

#[inline]
fn fnv1a_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = fnv1a_mix_byte(hash, b);
    }
    hash
}

#[inline]
fn fnv1a_mix_u32(hash: u64, val: u32) -> u64 {
    fnv1a_mix_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv1a_mix_u64(hash: u64, val: u64) -> u64 {
    fnv1a_mix_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv1a_mix_f32(hash: u64, val: f32) -> u64 {
    let canonical_bits = if val == 0.0 {
        0.0_f32.to_bits()
    } else {
        val.to_bits()
    };
    fnv1a_mix_u32(hash, canonical_bits)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_four_blocks_with_zero_softlocks_across_interiors() {
        let world =
            ShowcaseDistrictWorld::new(DEFAULT_SHOWCASE_WORLD_SEED, RuleSetVersion::default());
        assert_eq!(world.blocks.len(), 4);
        assert!(world.block(ShowcaseBlockKind::NeonDiner).is_some());
        assert!(world.block(ShowcaseBlockKind::TwilightMotel).is_some());
        assert!(
            world
                .block(ShowcaseBlockKind::MultiLaneIntersection)
                .is_some()
        );
        assert!(world.block(ShowcaseBlockKind::RainAlleys).is_some());

        let diner = world.block(ShowcaseBlockKind::NeonDiner).unwrap();
        assert_eq!(diner.interiors.len(), 1);
        assert!(diner.interior_validations[0].is_valid);

        let motel = world.block(ShowcaseBlockKind::TwilightMotel).unwrap();
        assert_eq!(motel.interiors.len(), 2);
        assert!(motel.interior_validations.iter().all(|v| v.is_valid));

        let alleys = world.block(ShowcaseBlockKind::RainAlleys).unwrap();
        assert_eq!(alleys.alley_vaults.len(), 5);

        assert!(world.all_interiors_valid());
        let accounting = world.content_bytes_accounting();
        assert!(
            accounting.compression_ratio > 100.0,
            "expected >100x procedural compression, got {:.1}x",
            accounting.compression_ratio
        );
    }

    #[test]
    fn scenario_rush_hour_in_the_rain_passes_deterministically() {
        let receipt = run_scenario(ShowcaseScenario::RushHourInTheRain, 600);
        assert!(receipt.passed, "RushHourInTheRain failed: {receipt:?}");
        assert_eq!(receipt.tick_hz, SHOWCASE_TICK_HZ);
        assert_eq!(receipt.ticks_executed, 600);
        assert!(receipt.metrics.traffic_throughput > 0);
        assert!(receipt.metrics.traffic_signal_cycles > 0);
        assert!(receipt.metrics.road_wetness >= 0.5);
        assert!(receipt.metrics.tire_spray_events > 0);
        assert!(receipt.metrics.interior_zero_softlocks);
        assert!(receipt.content_bytes_ratio > 100.0);
    }

    #[test]
    fn scenario_diner_altercation_preserves_diff_log_and_zero_softlocks() {
        let receipt = run_scenario(ShowcaseScenario::DinerAltercation, 360);
        assert!(receipt.passed, "DinerAltercation failed: {receipt:?}");
        assert!(receipt.metrics.diff_log_entries >= 4);
        assert!(receipt.metrics.diff_replay_verified);
        assert!(receipt.metrics.interior_zero_softlocks);
        assert_eq!(
            receipt.metrics.interior_reachable_rooms,
            receipt.metrics.interior_total_rooms
        );
        assert!(receipt.content_bytes_ratio > 100.0);
    }

    #[test]
    fn scenario_alleyway_foot_chase_completes_vaults_with_positive_separation() {
        let receipt = run_scenario(ShowcaseScenario::AlleywayFootChase, 600);
        assert!(receipt.passed, "AlleywayFootChase failed: {receipt:?}");
        assert!(receipt.metrics.chase_vaults_completed >= 2);
        assert!(receipt.metrics.chase_final_separation_m > 0.0);
        assert!(receipt.metrics.chase_min_separation_m > 0.0);
        assert!(receipt.metrics.interior_zero_softlocks);
    }

    #[test]
    fn scenario_seamless_coop_takeover_completes_within_one_tick() {
        let receipt = run_scenario(ShowcaseScenario::SeamlessCoopTakeover, 360);
        assert!(receipt.passed, "SeamlessCoopTakeover failed: {receipt:?}");
        assert!(receipt.metrics.coop_handoff_completed);
        assert!(
            receipt.metrics.coop_handoff_latency_ticks <= 1,
            "expected <= 1 tick handoff latency, got {}",
            receipt.metrics.coop_handoff_latency_ticks
        );
        assert!(receipt.metrics.coop_replicated_diffs >= 2);
        assert!(receipt.metrics.diff_replay_verified);
    }

    #[test]
    fn all_four_scenarios_have_bit_exact_replay_digests() {
        let cases = [
            (ShowcaseScenario::RushHourInTheRain, 600_u64),
            (ShowcaseScenario::DinerAltercation, 360_u64),
            (ShowcaseScenario::AlleywayFootChase, 600_u64),
            (ShowcaseScenario::SeamlessCoopTakeover, 360_u64),
        ];

        for (scenario, ticks) in cases {
            let run_a = run_scenario(scenario, ticks);
            let run_b = run_scenario(scenario, ticks);
            assert!(run_a.passed, "{scenario:?} did not pass");
            assert_eq!(
                run_a.digest, run_b.digest,
                "non-deterministic digest for {scenario:?}"
            );
            assert_eq!(run_a, run_b);
        }
    }

    #[test]
    fn multiple_world_seeds_generate_zero_softlock_interiors() {
        let seeds = [
            DEFAULT_SHOWCASE_WORLD_SEED,
            0x0123_4567_89AB_CDEF,
            0xDEAD_BEEF_CAFE_BABE,
            0x1111_2222_3333_4444,
            0x9999_8888_7777_6666,
        ];
        let rules = RuleSetVersion::new(1, 0, 0);

        for seed in seeds {
            let world = ShowcaseDistrictWorld::new(seed, rules);
            assert!(
                world.all_interiors_valid(),
                "seed {seed:#x} produced a softlocked interior"
            );
            assert!(world.content_bytes_accounting().compression_ratio > 100.0);
        }
    }
}
