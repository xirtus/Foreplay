//! MassCity Traffic Signal Graph & GPU VAT Crowd Batcher (`foreplay-core::mass_city`).
//!
//! Clean-room, deterministic `MPL-2.0` Rust architecture for UE5 City Sample–scale
//! (`MassTraffic` + `MassCrowd`) urban simulation integrated with [`crate::world_director`]:
//! - **`TrafficIntersectionController`**:
//!   - 4-way and general N-approach traffic signal state machine (`NorthSouthGreen`,
//!     `NorthSouthLeftTurn`, `AllRedClearance`, `EastWestGreen`, `EastWestLeftTurn`,
//!     `PedestrianScrambleWalk`, and `ApproachGreen(id)`) with configurable phase durations
//!     and mandatory `AllRedClearance` safety ticks between conflicting movements.
//!   - **Conflict & Downstream Exit-Space Reservation (`can_enter_intersection`)**:
//!     Prevents intersection gridlock ("don't block the box" when downstream lane
//!     `occupancy + reserved >= capacity`) and enforces yield/stop-line braking distance
//!     guidance compatible with `foreplay_physics::vehicle::TrafficVehicleFollower`.
//!   - **Emergency Vehicle Preemption**: Smoothly transitions `current green -> yellow ->
//!     all-red -> emergency approach green` whenever a siren/emergency actor approaches,
//!     never skipping yellow or mandatory all-red clearance intervals.
//! - **`VatCrowdBatcher` (Vertex Animation Texture Instanced Crowd)**:
//!   - Zero-skeleton-cost GPU instanced crowd packer converting thousands of
//!     `Tier2InstancedProxy` / `MassCrowd` pedestrians into compact `#[repr(C)]` 64-byte
//!     [`VatCrowdInstance`] records.
//!   - **Deterministic Modular MetaHuman Appearance Generator (`generate_modular_crowd_appearance`)**:
//!     `SplitMix64` + golden-ratio Weyl hashing across head, hair, upper, lower, footwear,
//!     skin, and fabric palettes with spatial neighbor de-duplication so adjacent pedestrians
//!     do not appear as clones.
//! - **`CitySampleCrowd` Character DataAsset & `AnimToTexture` VAT Atlas Layout**:
//!   - Clean-room representation of `BP_CrowdCharacterDataAsset` (`CrowdSkeletonGender`,
//!     `CrowdBodyWeight`, `CrowdSkinMelanin`, `CrowdHairColorSpec`, `CrowdOutfitCompatibility`,
//!     `CrowdCharacterDataAsset`) enforcing `(gender, body_weight)` non-clipping garment/accessory
//!     compatibility tables.
//!   - **`AnimToTextureAtlasLayout`**: Maps `(clip_index, normalized_time, bone_or_vertex_index)`
//!     to exact texel coordinates, `(u, v)` texture coordinates, and sub-frame interpolation alpha
//!     for GPU Vertex/Bone Animation Textures (`AnimToTexture` plugin parity).
//! - **`MassCityFeelSpec`**: Live-tunable `FeelSpecKnob` metadata for editor/AI inspection.

use crate::world_director::{DirectorObserver, DirectorTier, WorldDirector};
use bevy_ecs::prelude::Resource;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

// ============================================================================
// Constants & Deterministic Hashing
// ============================================================================

/// 64-bit golden-ratio Weyl increment (`floor(2^64 / phi)`).
const GOLDEN_RATIO_64: u64 = 0x9E37_79B9_7F4A_7C15;

/// Deterministic SplitMix64 mixing function.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(GOLDEN_RATIO_64);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Converts a 64-bit hash into a deterministic `f32` in `[0.0, 1.0)`.
#[inline]
fn hash_to_unit_f32(hash: u64) -> f32 {
    ((hash >> 40) as f32) / 16_777_216.0
}

// ============================================================================
// MassTraffic Signal State Machine & Intersection Controller
// ============================================================================

/// Canonical approach indices for standard 4-way intersections.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
#[repr(u32)]
pub enum CardinalApproach {
    /// Northbound/Southbound North approach (`id = 0`).
    North = 0,
    /// Eastbound/Westbound East approach (`id = 1`).
    East = 1,
    /// Northbound/Southbound South approach (`id = 2`).
    South = 2,
    /// Eastbound/Westbound West approach (`id = 3`).
    West = 3,
}

impl CardinalApproach {
    /// Returns the numeric approach identifier (`0..=3`).
    #[must_use]
    pub const fn id(self) -> u32 {
        self as u32
    }
}

/// Signalized movement category from an intersection approach.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum MovementKind {
    /// Straight-through vehicular movement.
    Through,
    /// Right-turn vehicular movement.
    RightTurn,
    /// Protected left-turn vehicular movement.
    LeftTurn,
    /// Pedestrian crosswalk movement.
    PedestrianCrosswalk,
}

/// Signal lamp / crosswalk state presented to an approach movement.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum SignalAspect {
    /// Vehicular movement must stop before the stop line.
    Red,
    /// Clearance warning before `Red`.
    Yellow,
    /// Vehicular movement may enter if downstream exit space and box conflict checks pass.
    Green,
    /// Pedestrian scramble walk signal active.
    Walk,
    /// Pedestrian crosswalk must not be entered.
    DontWalk,
}

/// Discrete phase of [`TrafficIntersectionController`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum TrafficSignalPhase {
    /// North-South through and right-turn movements are green.
    NorthSouthGreen,
    /// North-South through and right-turn yellow clearance before all-red.
    NorthSouthYellow,
    /// North-South protected left-turn movements are green.
    NorthSouthLeftTurn,
    /// North-South protected left-turn yellow clearance before all-red.
    NorthSouthLeftYellow,
    /// Mandatory all-red safety clearance interval across all approaches and crosswalks.
    AllRedClearance,
    /// East-West through and right-turn movements are green.
    EastWestGreen,
    /// East-West through and right-turn yellow clearance before all-red.
    EastWestYellow,
    /// East-West protected left-turn movements are green.
    EastWestLeftTurn,
    /// East-West protected left-turn yellow clearance before all-red.
    EastWestLeftYellow,
    /// Dedicated all-way pedestrian scramble interval (all vehicles held red).
    PedestrianScrambleWalk,
    /// Dedicated single-approach green phase (used for N-approach intersections and emergency preemption).
    ApproachGreen(u32),
    /// Dedicated single-approach yellow clearance before mandatory all-red.
    ApproachYellow(u32),
}

impl TrafficSignalPhase {
    /// Returns `true` if this phase is a yellow clearance interval.
    #[must_use]
    pub const fn is_yellow(self) -> bool {
        matches!(
            self,
            Self::NorthSouthYellow
                | Self::NorthSouthLeftYellow
                | Self::EastWestYellow
                | Self::EastWestLeftYellow
                | Self::ApproachYellow(_)
        )
    }

    /// Returns `true` if this phase is a vehicular green phase.
    #[must_use]
    pub const fn is_vehicle_green(self) -> bool {
        matches!(
            self,
            Self::NorthSouthGreen
                | Self::NorthSouthLeftTurn
                | Self::EastWestGreen
                | Self::EastWestLeftTurn
                | Self::ApproachGreen(_)
        )
    }

    /// Returns the matching yellow phase for a vehicular green phase, if applicable.
    #[must_use]
    pub const fn matching_yellow(self) -> Option<Self> {
        match self {
            Self::NorthSouthGreen => Some(Self::NorthSouthYellow),
            Self::NorthSouthLeftTurn => Some(Self::NorthSouthLeftYellow),
            Self::EastWestGreen => Some(Self::EastWestYellow),
            Self::EastWestLeftTurn => Some(Self::EastWestLeftYellow),
            Self::ApproachGreen(id) => Some(Self::ApproachYellow(id)),
            Self::NorthSouthYellow
            | Self::NorthSouthLeftYellow
            | Self::AllRedClearance
            | Self::EastWestYellow
            | Self::EastWestLeftYellow
            | Self::PedestrianScrambleWalk
            | Self::ApproachYellow(_) => None,
        }
    }
}

/// Configuration for [`TrafficIntersectionController`] phase durations and safety margins.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrafficSignalConfig {
    /// Duration of `NorthSouthGreen` in simulation ticks.
    pub north_south_green_ticks: u32,
    /// Duration of `NorthSouthLeftTurn` in simulation ticks.
    pub north_south_left_ticks: u32,
    /// Duration of `EastWestGreen` in simulation ticks.
    pub east_west_green_ticks: u32,
    /// Duration of `EastWestLeftTurn` in simulation ticks.
    pub east_west_left_ticks: u32,
    /// Duration of each N-approach `ApproachGreen(id)` phase in simulation ticks.
    pub n_approach_green_ticks: u32,
    /// Yellow clearance interval in ticks (clamped to `>= 1`).
    pub yellow_ticks: u32,
    /// Mandatory all-red safety clearance interval in ticks (clamped to `>= 1`).
    pub mandatory_all_red_ticks: u32,
    /// Duration of `PedestrianScrambleWalk` in ticks.
    pub pedestrian_scramble_ticks: u32,
    /// Whether protected left-turn phases are included in the 4-way cycle.
    pub include_left_turn_phases: bool,
    /// Whether an all-way pedestrian scramble phase is included in the cycle.
    pub include_pedestrian_scramble: bool,
    /// Minimum green ticks elapsed before normal preemption interrupt (0 = immediate yellow transition).
    pub min_green_before_preempt_ticks: u32,
    /// Safety ceiling on how long an emergency preemption green hold lasts without refresh.
    pub max_preemption_hold_ticks: u32,
    /// Whether vehicles inside the yellow dilemma zone (cannot comfortably stop before the stop line)
    /// are allowed to clear when downstream space and box clearance permit.
    pub allow_yellow_dilemma_clearance: bool,
    /// Maximum distance to stop line (m) allowed for yellow dilemma-zone clearance.
    pub max_dilemma_clear_distance_m: f32,
}

impl Default for TrafficSignalConfig {
    fn default() -> Self {
        Self {
            north_south_green_ticks: 180,
            north_south_left_ticks: 90,
            east_west_green_ticks: 180,
            east_west_left_ticks: 90,
            n_approach_green_ticks: 150,
            yellow_ticks: 45,
            mandatory_all_red_ticks: 30,
            pedestrian_scramble_ticks: 120,
            include_left_turn_phases: true,
            include_pedestrian_scramble: true,
            min_green_before_preempt_ticks: 0,
            max_preemption_hold_ticks: 900,
            allow_yellow_dilemma_clearance: true,
            max_dilemma_clear_distance_m: 12.0,
        }
    }
}

impl TrafficSignalConfig {
    /// Returns validated yellow duration (always `>= 1` tick).
    #[must_use]
    pub fn validated_yellow_ticks(&self) -> u32 {
        self.yellow_ticks.max(1)
    }

    /// Returns validated mandatory all-red clearance duration (always `>= 1` tick).
    #[must_use]
    pub fn validated_all_red_ticks(&self) -> u32 {
        self.mandatory_all_red_ticks.max(1)
    }
}

/// Occupancy and capacity tracking for a downstream exit lane leaving the intersection.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct DownstreamLaneState {
    /// Total vehicles currently occupying the downstream lane segment.
    pub occupancy: u32,
    /// Maximum vehicles the downstream lane segment can accommodate without blocking the box.
    pub capacity: u32,
    /// Vehicles currently inside the intersection box reserved to exit into this lane.
    pub reserved: u32,
}

impl DownstreamLaneState {
    /// Creates a new downstream lane state.
    #[must_use]
    pub const fn new(occupancy: u32, capacity: u32) -> Self {
        Self {
            occupancy,
            capacity,
            reserved: 0,
        }
    }

    /// Returns `true` if at least one more vehicle can exit into this lane without spilling back.
    #[must_use]
    pub const fn has_exit_space(self) -> bool {
        self.occupancy.saturating_add(self.reserved) < self.capacity
    }

    /// Remaining vehicle slots available in this exit lane.
    #[must_use]
    pub const fn available_slots(self) -> u32 {
        self.capacity
            .saturating_sub(self.occupancy.saturating_add(self.reserved))
    }
}

/// Active reservation held by a vehicle currently traversing the intersection box.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct BoxReservationTicket {
    /// Vehicle identifier holding the reservation.
    pub vehicle_id: u64,
    /// Entry approach identifier.
    pub approach_id: u32,
    /// Movement kind inside the intersection box.
    pub movement: MovementKind,
    /// Downstream exit lane identifier into which this vehicle will depart.
    pub exit_lane_id: u32,
    /// Simulation tick when the reservation was granted.
    pub granted_tick: u64,
}

/// Reason a vehicle was denied entry into the intersection box.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum IntersectionDenyReason {
    /// Current signal phase is `Red` (or `DontWalk`) for this movement.
    SignalRed,
    /// Current signal phase is `Yellow` and the vehicle can safely stop before the stop line.
    SignalYellowMustStop,
    /// All-way pedestrian scramble is active and holds all vehicles.
    PedestrianScrambleActive,
    /// Downstream exit lane occupancy + active reservations >= capacity ("don't block the box").
    DownstreamLaneFull,
    /// Another vehicle with a conflicting movement still holds an active box reservation.
    ConflictingActiveReservation,
    /// Emergency vehicle preemption holds priority for another approach.
    EmergencyPreemptionActive,
    /// Requested approach ID is unknown to this controller.
    UnknownApproach,
}

/// Query submitted by an approaching vehicle (e.g., `TrafficVehicleFollower`) to evaluate entry.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct IntersectionEntryRequest {
    /// Unique vehicle identifier.
    pub vehicle_id: u64,
    /// Incoming approach identifier (`0..N`).
    pub approach_id: u32,
    /// Requested movement through the intersection.
    pub movement: MovementKind,
    /// Downstream lane ID receiving traffic upon exit.
    pub exit_lane_id: u32,
    /// Distance from the vehicle's front bumper to the intersection stop line in meters.
    pub distance_to_stop_line_m: f32,
    /// Current longitudinal speed of the approaching vehicle in `m/s`.
    pub speed_mps: f32,
    /// Comfortable braking deceleration in `m/s^2` (matches `TrafficIdmConfig::comfortable_decel_mps2`).
    pub comfortable_decel_mps2: f32,
    /// Perception/reaction margin in seconds before braking engages.
    pub reaction_time_s: f32,
    /// Whether this vehicle is an emergency responder with active lights/siren.
    pub is_emergency: bool,
}

impl IntersectionEntryRequest {
    /// Convenience constructor with default IDM braking comfort (`3.0 m/s^2`, `0.35 s` reaction).
    #[must_use]
    pub const fn new(
        vehicle_id: u64,
        approach_id: u32,
        movement: MovementKind,
        exit_lane_id: u32,
        distance_to_stop_line_m: f32,
        speed_mps: f32,
    ) -> Self {
        Self {
            vehicle_id,
            approach_id,
            movement,
            exit_lane_id,
            distance_to_stop_line_m,
            speed_mps,
            comfortable_decel_mps2: 3.0,
            reaction_time_s: 0.35,
            is_emergency: false,
        }
    }
}

/// Result returned by [`TrafficIntersectionController::can_enter_intersection`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct IntersectionEntryDecision {
    /// `true` if the vehicle is cleared to enter the intersection box.
    pub allowed: bool,
    /// Specific denial reason when `allowed == false`.
    pub deny_reason: Option<IntersectionDenyReason>,
    /// Signal aspect currently governing the requested movement.
    pub signal_aspect: SignalAspect,
    /// Clamped distance from front bumper to stop line (`m`).
    pub stop_line_gap_m: f32,
    /// Computed safe stopping distance `v*t_r + v^2/(2b)` (`m`).
    pub stopping_distance_m: f32,
    /// Required constant deceleration `v^2/(2d)` (`m/s^2`) to stop at the stop line.
    pub required_decel_mps2: f32,
    /// `Some(0.0)` when the stop line acts as a virtual stopped obstacle for `TrafficVehicleFollower`.
    pub virtual_lead_speed_mps: Option<f32>,
}

impl IntersectionEntryDecision {
    /// Returns `true` if entry is permitted.
    #[must_use]
    pub const fn is_allowed(&self) -> bool {
        self.allowed
    }

    /// Returns `(gap_m, speed_mps)` suitable for `TrafficVehicleFollower`'s `LeadVehicleObservation`
    /// whenever the vehicle must brake or yield at the stop line.
    #[must_use]
    pub const fn to_virtual_lead_observation(&self) -> Option<(f32, f32)> {
        match self.virtual_lead_speed_mps {
            Some(speed) => Some((self.stop_line_gap_m, speed)),
            None => None,
        }
    }
}

/// Emergency vehicle preemption request for an intersection approach.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct EmergencyPreemptionRequest {
    /// Unique emergency vehicle identifier.
    pub vehicle_id: u64,
    /// Approach from which the emergency vehicle is entering (`0..N`).
    pub approach_id: u32,
    /// Desired movement through the intersection (typically `Through` or `LeftTurn`).
    pub movement: MovementKind,
    /// Priority tier (`> 0`; higher values preempt lower values).
    pub priority: u8,
    /// Estimated time to arrival at the stop line in seconds.
    pub eta_seconds: f32,
    /// Whether the siren/preemption emitter is currently active.
    pub siren_active: bool,
    /// Maximum ticks before this preemption expires automatically unless refreshed.
    pub ttl_ticks: u32,
}

impl EmergencyPreemptionRequest {
    /// Creates an active emergency preemption request with sensible defaults.
    #[must_use]
    pub const fn new(vehicle_id: u64, approach_id: u32, eta_seconds: f32) -> Self {
        Self {
            vehicle_id,
            approach_id,
            movement: MovementKind::Through,
            priority: 1,
            eta_seconds,
            siren_active: true,
            ttl_ticks: 600,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
struct ActivePreemptionEntry {
    request: EmergencyPreemptionRequest,
    requested_tick: u64,
    remaining_ttl_ticks: u32,
}

/// Telemetry emitted for each [`TrafficIntersectionController::step`] tick.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct IntersectionTickReport {
    /// Intersection identifier.
    pub intersection_id: u32,
    /// Current global controller tick.
    pub tick: u64,
    /// Signal phase at the end of this tick.
    pub phase: TrafficSignalPhase,
    /// Ticks elapsed within the current phase.
    pub phase_elapsed_ticks: u32,
    /// Whether an emergency preemption transition or hold is currently active.
    pub emergency_active: bool,
    /// Active box reservations currently inside the intersection.
    pub active_box_reservations: usize,
}

/// Deterministic 4-way and N-approach traffic signal state machine with anti-gridlock box
/// reservations and emergency preemption (`MassTraffic` parity).
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct TrafficIntersectionController {
    /// Unique intersection node identifier.
    pub intersection_id: u32,
    /// Number of incoming approaches (`>= 2`).
    num_approaches: u32,
    /// Whether approaches `0..=3` follow coupled 4-way North-South / East-West axis phasing.
    four_way_axis_coupled: bool,
    /// Signal phase timing and safety configuration.
    config: TrafficSignalConfig,
    /// Current active phase.
    current_phase: TrafficSignalPhase,
    /// Ticks elapsed in `current_phase`.
    phase_elapsed_ticks: u32,
    /// Index into the normal repeating cycle schedule.
    cycle_index: usize,
    /// Repeating sequence of green/walk phases for normal operation.
    normal_cycle: Vec<TrafficSignalPhase>,
    /// Next non-preemption phase queued to resume after `AllRedClearance`.
    pending_next_phase: Option<TrafficSignalPhase>,
    /// Monotonic simulation tick count.
    tick: u64,
    /// Non-conflicting approach pairs explicitly permitted in custom N-way topologies.
    non_conflicting_pairs: BTreeSet<(u32, u32)>,
    /// Downstream exit lane occupancy and reservation capacities keyed by `exit_lane_id`.
    downstream_lanes: BTreeMap<u32, DownstreamLaneState>,
    /// Vehicles currently occupying the intersection box keyed by `vehicle_id`.
    active_reservations: BTreeMap<u64, BoxReservationTicket>,
    /// Active emergency preemption requests keyed by `vehicle_id`.
    active_preemptions: BTreeMap<u64, ActivePreemptionEntry>,
    /// Approach currently receiving (or transitioning toward) emergency preemption.
    preempted_target_approach: Option<u32>,
    /// Number of ticks spent holding an emergency preemption green phase.
    preemption_hold_ticks: u32,
    /// `true` while executing an emergency-only `ApproachGreen` phase entered via preemption.
    in_preemption_phase: bool,
}

impl Default for TrafficIntersectionController {
    fn default() -> Self {
        Self::new_four_way(0, TrafficSignalConfig::default())
    }
}

impl TrafficIntersectionController {
    /// Creates a standard 4-way intersection (`North=0`, `East=1`, `South=2`, `West=3`)
    /// starting in `NorthSouthGreen`.
    #[must_use]
    pub fn new_four_way(intersection_id: u32, config: TrafficSignalConfig) -> Self {
        let normal_cycle = Self::build_four_way_cycle(&config);
        let initial_phase = normal_cycle
            .first()
            .copied()
            .unwrap_or(TrafficSignalPhase::NorthSouthGreen);
        Self {
            intersection_id,
            num_approaches: 4,
            four_way_axis_coupled: true,
            config,
            current_phase: initial_phase,
            phase_elapsed_ticks: 0,
            cycle_index: 0,
            normal_cycle,
            pending_next_phase: None,
            tick: 0,
            non_conflicting_pairs: BTreeSet::new(),
            downstream_lanes: BTreeMap::new(),
            active_reservations: BTreeMap::new(),
            active_preemptions: BTreeMap::new(),
            preempted_target_approach: None,
            preemption_hold_ticks: 0,
            in_preemption_phase: false,
        }
    }

    /// Creates a general N-approach intersection (`0..num_approaches`, clamped to `>= 2`),
    /// giving each approach an isolated `ApproachGreen(i) -> ApproachYellow(i) -> AllRedClearance`
    /// turn so arbitrary T-junctions, 5-way plazas, and multi-leg hubs never conflict.
    #[must_use]
    pub fn new_n_way(
        intersection_id: u32,
        num_approaches: u32,
        config: TrafficSignalConfig,
    ) -> Self {
        let count = num_approaches.max(2);
        let mut normal_cycle = Vec::with_capacity(count as usize + 1);
        for i in 0..count {
            normal_cycle.push(TrafficSignalPhase::ApproachGreen(i));
        }
        if config.include_pedestrian_scramble {
            normal_cycle.push(TrafficSignalPhase::PedestrianScrambleWalk);
        }
        let initial_phase = normal_cycle
            .first()
            .copied()
            .unwrap_or(TrafficSignalPhase::ApproachGreen(0));

        Self {
            intersection_id,
            num_approaches: count,
            four_way_axis_coupled: false,
            config,
            current_phase: initial_phase,
            phase_elapsed_ticks: 0,
            cycle_index: 0,
            normal_cycle,
            pending_next_phase: None,
            tick: 0,
            non_conflicting_pairs: BTreeSet::new(),
            downstream_lanes: BTreeMap::new(),
            active_reservations: BTreeMap::new(),
            active_preemptions: BTreeMap::new(),
            preempted_target_approach: None,
            preemption_hold_ticks: 0,
            in_preemption_phase: false,
        }
    }

    fn build_four_way_cycle(config: &TrafficSignalConfig) -> Vec<TrafficSignalPhase> {
        let mut cycle = Vec::with_capacity(5);
        cycle.push(TrafficSignalPhase::NorthSouthGreen);
        if config.include_left_turn_phases {
            cycle.push(TrafficSignalPhase::NorthSouthLeftTurn);
        }
        cycle.push(TrafficSignalPhase::EastWestGreen);
        if config.include_left_turn_phases {
            cycle.push(TrafficSignalPhase::EastWestLeftTurn);
        }
        if config.include_pedestrian_scramble {
            cycle.push(TrafficSignalPhase::PedestrianScrambleWalk);
        }
        cycle
    }

    /// Returns the number of configured approaches (`0..num_approaches`).
    #[must_use]
    pub const fn num_approaches(&self) -> u32 {
        self.num_approaches
    }

    /// Returns the active [`TrafficSignalPhase`].
    #[must_use]
    pub const fn current_phase(&self) -> TrafficSignalPhase {
        self.current_phase
    }

    /// Returns the number of ticks elapsed in `current_phase`.
    #[must_use]
    pub const fn phase_elapsed_ticks(&self) -> u32 {
        self.phase_elapsed_ticks
    }

    /// Returns the total simulation ticks stepped on this intersection.
    #[must_use]
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns a reference to the current signal configuration.
    #[must_use]
    pub const fn config(&self) -> &TrafficSignalConfig {
        &self.config
    }

    /// Marks two custom N-way approaches as geometrically non-conflicting (e.g., opposing
    /// lanes in an uncoupled intersection).
    pub fn set_non_conflicting_pair(&mut self, a: u32, b: u32) {
        if a < self.num_approaches && b < self.num_approaches && a != b {
            let pair = if a < b { (a, b) } else { (b, a) };
            self.non_conflicting_pairs.insert(pair);
        }
    }

    /// Returns `true` if two movements geometrically conflict inside the intersection box.
    #[must_use]
    pub fn are_movements_conflicting(
        &self,
        approach_a: u32,
        mov_a: MovementKind,
        approach_b: u32,
        mov_b: MovementKind,
    ) -> bool {
        // Any pedestrian crosswalk conflicts with every vehicular movement.
        if matches!(mov_a, MovementKind::PedestrianCrosswalk)
            || matches!(mov_b, MovementKind::PedestrianCrosswalk)
        {
            return !(matches!(mov_a, MovementKind::PedestrianCrosswalk)
                && matches!(mov_b, MovementKind::PedestrianCrosswalk));
        }

        // Same approach movements sharing the same signal head do not conflict if identical or
        // when yielded in a dedicated approach green; however, left-turn vs through on opposite
        // approaches always conflicts.
        if approach_a == approach_b {
            return false;
        }

        if self.four_way_axis_coupled && approach_a < 4 && approach_b < 4 {
            let ns_a = approach_a == 0 || approach_a == 2;
            let ns_b = approach_b == 0 || approach_b == 2;
            // Perpendicular axes always conflict.
            if ns_a != ns_b {
                return true;
            }
            // Same axis (North & South, or East & West):
            // Opposing LeftTurns are compatible with each other; opposing Through/Right are
            // compatible with each other; LeftTurn conflicts with oncoming Through/Right.
            let left_a = matches!(mov_a, MovementKind::LeftTurn);
            let left_b = matches!(mov_b, MovementKind::LeftTurn);
            return left_a != left_b;
        }

        let pair = if approach_a < approach_b {
            (approach_a, approach_b)
        } else {
            (approach_b, approach_a)
        };
        if self.non_conflicting_pairs.contains(&pair) {
            let left_a = matches!(mov_a, MovementKind::LeftTurn);
            let left_b = matches!(mov_b, MovementKind::LeftTurn);
            return left_a != left_b;
        }

        true
    }

    /// Evaluates the [`SignalAspect`] presented to `(approach_id, movement)` in the current phase.
    #[must_use]
    pub fn signal_aspect(&self, approach_id: u32, movement: MovementKind) -> SignalAspect {
        if approach_id >= self.num_approaches {
            return match movement {
                MovementKind::PedestrianCrosswalk => SignalAspect::DontWalk,
                _ => SignalAspect::Red,
            };
        }

        if matches!(movement, MovementKind::PedestrianCrosswalk) {
            return match self.current_phase {
                TrafficSignalPhase::PedestrianScrambleWalk => SignalAspect::Walk,
                _ => SignalAspect::DontWalk,
            };
        }

        let is_ns = self.four_way_axis_coupled && (approach_id == 0 || approach_id == 2);
        let is_ew = self.four_way_axis_coupled && (approach_id == 1 || approach_id == 3);

        match self.current_phase {
            TrafficSignalPhase::NorthSouthGreen => {
                if is_ns && matches!(movement, MovementKind::Through | MovementKind::RightTurn) {
                    SignalAspect::Green
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::NorthSouthYellow => {
                if is_ns && matches!(movement, MovementKind::Through | MovementKind::RightTurn) {
                    SignalAspect::Yellow
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::NorthSouthLeftTurn => {
                if is_ns && matches!(movement, MovementKind::LeftTurn) {
                    SignalAspect::Green
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::NorthSouthLeftYellow => {
                if is_ns && matches!(movement, MovementKind::LeftTurn) {
                    SignalAspect::Yellow
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::EastWestGreen => {
                if is_ew && matches!(movement, MovementKind::Through | MovementKind::RightTurn) {
                    SignalAspect::Green
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::EastWestYellow => {
                if is_ew && matches!(movement, MovementKind::Through | MovementKind::RightTurn) {
                    SignalAspect::Yellow
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::EastWestLeftTurn => {
                if is_ew && matches!(movement, MovementKind::LeftTurn) {
                    SignalAspect::Green
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::EastWestLeftYellow => {
                if is_ew && matches!(movement, MovementKind::LeftTurn) {
                    SignalAspect::Yellow
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::ApproachGreen(target_approach) => {
                if approach_id == target_approach {
                    SignalAspect::Green
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::ApproachYellow(target_approach) => {
                if approach_id == target_approach {
                    SignalAspect::Yellow
                } else {
                    SignalAspect::Red
                }
            }
            TrafficSignalPhase::AllRedClearance | TrafficSignalPhase::PedestrianScrambleWalk => {
                SignalAspect::Red
            }
        }
    }

    /// Safety invariant check: returns `true` if any two conflicting movements simultaneously
    /// hold `Green` (or `Walk` alongside a vehicular `Green`). Must ALWAYS be `false`.
    #[must_use]
    pub fn has_conflicting_greens(&self) -> bool {
        let movs = [
            MovementKind::Through,
            MovementKind::RightTurn,
            MovementKind::LeftTurn,
            MovementKind::PedestrianCrosswalk,
        ];
        let mut active: Vec<(u32, MovementKind)> = Vec::new();
        for approach in 0..self.num_approaches {
            for mov in movs {
                let aspect = self.signal_aspect(approach, mov);
                if matches!(aspect, SignalAspect::Green | SignalAspect::Walk) {
                    active.push((approach, mov));
                }
            }
        }
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let (a, ma) = active[i];
                let (b, mb) = active[j];
                if self.are_movements_conflicting(a, ma, b, mb) {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if an emergency preemption request is active or holding.
    #[must_use]
    pub fn is_emergency_preempted(&self) -> bool {
        !self.active_preemptions.is_empty() || self.preempted_target_approach.is_some()
    }

    /// Returns the approach ID targeted by the highest-priority active emergency preemption.
    #[must_use]
    pub fn preempted_approach(&self) -> Option<u32> {
        self.preempted_target_approach
    }

    /// Updates occupancy and capacity for a downstream exit lane (`exit_lane_id`).
    /// Preserves the count of active in-box reservations currently bound for that lane.
    pub fn set_downstream_lane_state(&mut self, lane_id: u32, occupancy: u32, capacity: u32) {
        let reserved = self
            .downstream_lanes
            .get(&lane_id)
            .map_or(0, |s| s.reserved);
        self.downstream_lanes.insert(
            lane_id,
            DownstreamLaneState {
                occupancy,
                capacity,
                reserved,
            },
        );
    }

    /// Returns the state of a registered downstream exit lane.
    #[must_use]
    pub fn downstream_lane_state(&self, lane_id: u32) -> Option<DownstreamLaneState> {
        self.downstream_lanes.get(&lane_id).copied()
    }

    /// Registers or refreshes an emergency vehicle preemption request.
    ///
    /// If `siren_active` is `false`, any existing request for `request.vehicle_id` is removed.
    pub fn request_emergency_preemption(&mut self, request: EmergencyPreemptionRequest) {
        if !request.siren_active || request.approach_id >= self.num_approaches {
            self.clear_emergency_preemption(request.vehicle_id);
            return;
        }
        let ttl = request.ttl_ticks.max(1);
        self.active_preemptions.insert(
            request.vehicle_id,
            ActivePreemptionEntry {
                request,
                requested_tick: self.tick,
                remaining_ttl_ticks: ttl,
            },
        );
        self.refresh_preemption_target();
    }

    /// Clears a vehicle's emergency preemption request (e.g., once it exits the intersection).
    pub fn clear_emergency_preemption(&mut self, vehicle_id: u64) {
        self.active_preemptions.remove(&vehicle_id);
        self.refresh_preemption_target();
    }

    fn refresh_preemption_target(&mut self) {
        self.preempted_target_approach = self
            .active_preemptions
            .values()
            .max_by(|a, b| {
                a.request
                    .priority
                    .cmp(&b.request.priority)
                    .then_with(|| b.requested_tick.cmp(&a.requested_tick))
                    .then_with(|| b.request.vehicle_id.cmp(&a.request.vehicle_id))
            })
            .map(|e| e.request.approach_id);
    }

    fn active_preemption_entry(&self) -> Option<&ActivePreemptionEntry> {
        self.active_preemptions.values().max_by(|a, b| {
            a.request
                .priority
                .cmp(&b.request.priority)
                .then_with(|| b.requested_tick.cmp(&a.requested_tick))
                .then_with(|| b.request.vehicle_id.cmp(&a.request.vehicle_id))
        })
    }

    /// Evaluates whether an approaching vehicle may enter the intersection box right now.
    ///
    /// Enforces:
    /// 1. Signal phase legality (Green vs Red vs Yellow dilemma zone).
    /// 2. Conflict isolation against active in-box reservations.
    /// 3. Anti-gridlock downstream exit-space reservation ("don't block the box").
    /// 4. Yield/stop-line stopping distance and virtual lead speed for `TrafficVehicleFollower`.
    #[must_use]
    pub fn can_enter_intersection(
        &self,
        request: &IntersectionEntryRequest,
    ) -> IntersectionEntryDecision {
        let gap = request.distance_to_stop_line_m.max(0.0);
        let v = request.speed_mps.max(0.0);
        let decel = request.comfortable_decel_mps2.max(0.5);
        let t_react = request.reaction_time_s.max(0.0);
        let stopping_distance_m = v * t_react + (v * v) / (2.0 * decel);
        let required_decel_mps2 = if v <= 1e-4 {
            0.0
        } else {
            (v * v) / (2.0 * gap.max(0.05))
        };

        let aspect = self.signal_aspect(request.approach_id, request.movement);

        if request.approach_id >= self.num_approaches {
            return IntersectionEntryDecision {
                allowed: false,
                deny_reason: Some(IntersectionDenyReason::UnknownApproach),
                signal_aspect: aspect,
                stop_line_gap_m: gap,
                stopping_distance_m,
                required_decel_mps2,
                virtual_lead_speed_mps: Some(0.0),
            };
        }

        // Check active emergency preemption blocking other approaches.
        if let Some(target_approach) = self.preempted_target_approach
            && !request.is_emergency
            && request.approach_id != target_approach
        {
            return IntersectionEntryDecision {
                allowed: false,
                deny_reason: Some(IntersectionDenyReason::EmergencyPreemptionActive),
                signal_aspect: aspect,
                stop_line_gap_m: gap,
                stopping_distance_m,
                required_decel_mps2,
                virtual_lead_speed_mps: Some(0.0),
            };
        }

        // Check signal aspect first (Red / PedestrianScrambleWalk / Yellow dilemma zone).
        match aspect {
            SignalAspect::Red | SignalAspect::DontWalk => {
                let reason = if self.current_phase == TrafficSignalPhase::PedestrianScrambleWalk {
                    IntersectionDenyReason::PedestrianScrambleActive
                } else {
                    IntersectionDenyReason::SignalRed
                };
                return IntersectionEntryDecision {
                    allowed: false,
                    deny_reason: Some(reason),
                    signal_aspect: aspect,
                    stop_line_gap_m: gap,
                    stopping_distance_m,
                    required_decel_mps2,
                    virtual_lead_speed_mps: Some(0.0),
                };
            }
            SignalAspect::Yellow => {
                let can_comfortably_stop = gap >= stopping_distance_m;
                let inside_dilemma = self.config.allow_yellow_dilemma_clearance
                    && !can_comfortably_stop
                    && gap <= self.config.max_dilemma_clear_distance_m;
                if !inside_dilemma {
                    return IntersectionEntryDecision {
                        allowed: false,
                        deny_reason: Some(IntersectionDenyReason::SignalYellowMustStop),
                        signal_aspect: aspect,
                        stop_line_gap_m: gap,
                        stopping_distance_m,
                        required_decel_mps2,
                        virtual_lead_speed_mps: Some(0.0),
                    };
                }
            }
            SignalAspect::Green | SignalAspect::Walk => {}
        }

        // Check for conflicting active reservations still clearing the box.
        let has_conflict = self.active_reservations.values().any(|ticket| {
            ticket.vehicle_id != request.vehicle_id
                && self.are_movements_conflicting(
                    request.approach_id,
                    request.movement,
                    ticket.approach_id,
                    ticket.movement,
                )
        });
        if has_conflict {
            return IntersectionEntryDecision {
                allowed: false,
                deny_reason: Some(IntersectionDenyReason::ConflictingActiveReservation),
                signal_aspect: aspect,
                stop_line_gap_m: gap,
                stopping_distance_m,
                required_decel_mps2,
                virtual_lead_speed_mps: Some(0.0),
            };
        }

        // Anti-gridlock "don't block the box": reject entry if downstream lane lacks space
        // (unless this vehicle already holds a reservation for that exit lane).
        if !self.active_reservations.contains_key(&request.vehicle_id)
            && let Some(lane) = self.downstream_lanes.get(&request.exit_lane_id)
            && !lane.has_exit_space()
        {
            return IntersectionEntryDecision {
                allowed: false,
                deny_reason: Some(IntersectionDenyReason::DownstreamLaneFull),
                signal_aspect: aspect,
                stop_line_gap_m: gap,
                stopping_distance_m,
                required_decel_mps2,
                virtual_lead_speed_mps: Some(0.0),
            };
        }

        IntersectionEntryDecision {
            allowed: true,
            deny_reason: None,
            signal_aspect: aspect,
            stop_line_gap_m: gap,
            stopping_distance_m,
            required_decel_mps2,
            virtual_lead_speed_mps: None,
        }
    }

    /// Atomically verifies `can_enter_intersection` and reserves downstream exit capacity
    /// plus box occupancy for `request.vehicle_id`.
    pub fn reserve_intersection_passage(
        &mut self,
        request: &IntersectionEntryRequest,
    ) -> Result<BoxReservationTicket, IntersectionDenyReason> {
        if let Some(&existing) = self.active_reservations.get(&request.vehicle_id) {
            return Ok(existing);
        }

        let decision = self.can_enter_intersection(request);
        if !decision.allowed {
            return Err(decision
                .deny_reason
                .unwrap_or(IntersectionDenyReason::SignalRed));
        }

        if let Some(lane) = self.downstream_lanes.get_mut(&request.exit_lane_id) {
            lane.reserved = lane.reserved.saturating_add(1);
        }

        let ticket = BoxReservationTicket {
            vehicle_id: request.vehicle_id,
            approach_id: request.approach_id,
            movement: request.movement,
            exit_lane_id: request.exit_lane_id,
            granted_tick: self.tick,
        };
        self.active_reservations.insert(request.vehicle_id, ticket);
        Ok(ticket)
    }

    /// Releases a vehicle's active box reservation upon exiting into its downstream lane.
    pub fn release_intersection_passage(
        &mut self,
        vehicle_id: u64,
    ) -> Option<BoxReservationTicket> {
        let ticket = self.active_reservations.remove(&vehicle_id)?;
        if let Some(lane) = self.downstream_lanes.get_mut(&ticket.exit_lane_id) {
            lane.reserved = lane.reserved.saturating_sub(1);
        }
        Some(ticket)
    }

    /// Returns the number of vehicles currently holding active box reservations.
    #[must_use]
    pub fn active_reservation_count(&self) -> usize {
        self.active_reservations.len()
    }

    fn phase_duration_ticks(&self, phase: TrafficSignalPhase) -> u32 {
        match phase {
            TrafficSignalPhase::NorthSouthGreen => self.config.north_south_green_ticks.max(1),
            TrafficSignalPhase::NorthSouthLeftTurn => self.config.north_south_left_ticks.max(1),
            TrafficSignalPhase::EastWestGreen => self.config.east_west_green_ticks.max(1),
            TrafficSignalPhase::EastWestLeftTurn => self.config.east_west_left_ticks.max(1),
            TrafficSignalPhase::ApproachGreen(_) => self.config.n_approach_green_ticks.max(1),
            TrafficSignalPhase::NorthSouthYellow
            | TrafficSignalPhase::NorthSouthLeftYellow
            | TrafficSignalPhase::EastWestYellow
            | TrafficSignalPhase::EastWestLeftYellow
            | TrafficSignalPhase::ApproachYellow(_) => self.config.validated_yellow_ticks(),
            TrafficSignalPhase::AllRedClearance => self.config.validated_all_red_ticks(),
            TrafficSignalPhase::PedestrianScrambleWalk => {
                self.config.pedestrian_scramble_ticks.max(1)
            }
        }
    }

    fn advance_cycle_phase(&mut self) -> TrafficSignalPhase {
        if self.normal_cycle.is_empty() {
            return TrafficSignalPhase::NorthSouthGreen;
        }
        self.cycle_index = (self.cycle_index + 1) % self.normal_cycle.len();
        self.normal_cycle[self.cycle_index]
    }

    /// Advances the traffic signal state machine by one simulation tick.
    ///
    /// Guarantees:
    /// - Every vehicular green phase exits via its matching `*Yellow` phase before entering
    ///   `AllRedClearance` for `mandatory_all_red_ticks` (`>= 1`).
    /// - Emergency preemption transitions `current green -> yellow -> all-red -> emergency approach green`
    ///   without ever skipping safety clearance intervals.
    pub fn step(&mut self) -> IntersectionTickReport {
        self.tick = self.tick.saturating_add(1);

        // Expire stale emergency preemption TTLs deterministically.
        let mut expired = Vec::new();
        for (&veh_id, entry) in &mut self.active_preemptions {
            if entry.remaining_ttl_ticks <= 1 {
                expired.push(veh_id);
            } else {
                entry.remaining_ttl_ticks -= 1;
            }
        }
        for veh_id in expired {
            self.active_preemptions.remove(&veh_id);
        }
        self.refresh_preemption_target();

        let active_preempt = self.active_preemption_entry().map(|e| e.request);
        self.phase_elapsed_ticks = self.phase_elapsed_ticks.saturating_add(1);

        match self.current_phase {
            TrafficSignalPhase::AllRedClearance => {
                if self.phase_elapsed_ticks >= self.config.validated_all_red_ticks() {
                    let next = if let Some(preempt) = active_preempt {
                        self.preemption_hold_ticks = 0;
                        self.in_preemption_phase = true;
                        TrafficSignalPhase::ApproachGreen(preempt.approach_id)
                    } else {
                        self.in_preemption_phase = false;
                        self.pending_next_phase
                            .take()
                            .unwrap_or_else(|| self.advance_cycle_phase())
                    };
                    self.current_phase = next;
                    self.phase_elapsed_ticks = 0;
                }
            }
            phase if phase.is_yellow() => {
                if self.phase_elapsed_ticks >= self.config.validated_yellow_ticks() {
                    if active_preempt.is_none() && self.pending_next_phase.is_none() {
                        self.pending_next_phase = Some(self.advance_cycle_phase());
                    }
                    self.current_phase = TrafficSignalPhase::AllRedClearance;
                    self.phase_elapsed_ticks = 0;
                }
            }
            TrafficSignalPhase::PedestrianScrambleWalk => {
                let preempt_interrupts = active_preempt.is_some();
                let expired_normal =
                    self.phase_elapsed_ticks >= self.phase_duration_ticks(self.current_phase);
                if preempt_interrupts || expired_normal {
                    if !preempt_interrupts {
                        self.pending_next_phase = Some(self.advance_cycle_phase());
                    }
                    self.current_phase = TrafficSignalPhase::AllRedClearance;
                    self.phase_elapsed_ticks = 0;
                }
            }
            phase if phase.is_vehicle_green() => {
                let mut should_exit_to_yellow = false;
                let mut timed_out_preempt_vehicle: Option<u64> = None;

                if let Some(preempt) = active_preempt {
                    let served_by_current = self
                        .signal_aspect(preempt.approach_id, preempt.movement)
                        == SignalAspect::Green;
                    if served_by_current {
                        // Hold current green safely while emergency approaches (within ceiling).
                        self.preemption_hold_ticks = self.preemption_hold_ticks.saturating_add(1);
                        if self.preemption_hold_ticks
                            >= self.config.max_preemption_hold_ticks.max(1)
                        {
                            timed_out_preempt_vehicle = Some(preempt.vehicle_id);
                            should_exit_to_yellow = true;
                        }
                    } else if self.phase_elapsed_ticks >= self.config.min_green_before_preempt_ticks
                    {
                        // Current green does NOT serve the emergency approach: transition
                        // smoothly via yellow -> all-red -> emergency approach green.
                        should_exit_to_yellow = true;
                    }
                } else if self.in_preemption_phase
                    || self.phase_elapsed_ticks >= self.phase_duration_ticks(phase)
                {
                    should_exit_to_yellow = true;
                }

                if let Some(veh_id) = timed_out_preempt_vehicle {
                    self.active_preemptions.remove(&veh_id);
                    self.refresh_preemption_target();
                }

                if should_exit_to_yellow {
                    self.preemption_hold_ticks = 0;
                    self.in_preemption_phase = false;
                    let has_remaining_preempt = self.active_preemption_entry().is_some();
                    if !has_remaining_preempt {
                        self.pending_next_phase = Some(self.advance_cycle_phase());
                    } else {
                        self.pending_next_phase = None;
                    }
                    self.current_phase = phase
                        .matching_yellow()
                        .unwrap_or(TrafficSignalPhase::AllRedClearance);
                    self.phase_elapsed_ticks = 0;
                }
            }
            _ => {
                self.current_phase = TrafficSignalPhase::AllRedClearance;
                self.phase_elapsed_ticks = 0;
            }
        }

        IntersectionTickReport {
            intersection_id: self.intersection_id,
            tick: self.tick,
            phase: self.current_phase,
            phase_elapsed_ticks: self.phase_elapsed_ticks,
            emergency_active: self.is_emergency_preempted(),
            active_box_reservations: self.active_reservations.len(),
        }
    }
}

// ============================================================================
// MassCrowd GPU VAT Instancing & Modular MetaHuman Appearance Generator
// ============================================================================

/// High-level pedestrian animation state mapped to rows in the Vertex Animation Texture (VAT).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
#[repr(u32)]
pub enum VatCrowdAnimState {
    /// Standing idle / waiting at crosswalk.
    #[default]
    Idle = 0,
    /// Normal sidewalk walking cycle.
    Walk = 1,
    /// Brisk jog / hurried crosswalk crossing.
    Jog = 2,
    /// Fast run / fleeing crowd panic sprint.
    Run = 3,
    /// Custom designer-authored VAT clip row (`>= 4`).
    Custom(u32),
}

impl VatCrowdAnimState {
    /// Returns the 0-based texture row index inside the VAT atlas.
    #[must_use]
    pub const fn vat_row(self) -> u32 {
        match self {
            Self::Idle => 0,
            Self::Walk => 1,
            Self::Jog => 2,
            Self::Run => 3,
            Self::Custom(row) => row,
        }
    }

    /// Selects a locomotion clip row smoothly from world-space ground speed (`m/s`).
    #[must_use]
    pub fn from_speed_mps(speed_mps: f32) -> Self {
        let s = speed_mps.abs();
        if s < 0.15 {
            Self::Idle
        } else if s < 2.35 {
            Self::Walk
        } else if s < 4.50 {
            Self::Jog
        } else {
            Self::Run
        }
    }
}

/// Catalog counts and color palettes for modular MetaHuman crowd assembly.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ModularCrowdCatalog {
    /// Number of head mesh variants (`>= 1`).
    pub head_count: u8,
    /// Number of hair mesh variants (`>= 1`).
    pub hair_count: u8,
    /// Number of upper garment mesh variants (`>= 1`).
    pub upper_count: u8,
    /// Number of lower garment mesh variants (`>= 1`).
    pub lower_count: u8,
    /// Number of footwear mesh variants (`>= 1`).
    pub footwear_count: u8,
    /// Number of skin tone palette entries (`>= 1`).
    pub skin_palette_count: u8,
    /// Upper garment fabric palette RGBA8 entries.
    pub upper_fabric_palette: Vec<[u8; 4]>,
    /// Lower garment fabric palette RGBA8 entries.
    pub lower_fabric_palette: Vec<[u8; 4]>,
}

impl Default for ModularCrowdCatalog {
    fn default() -> Self {
        Self {
            head_count: 12,
            hair_count: 16,
            upper_count: 14,
            lower_count: 10,
            footwear_count: 8,
            skin_palette_count: 8,
            upper_fabric_palette: vec![
                [42, 62, 88, 255],    // Slate Navy
                [168, 56, 48, 255],   // Brick Crimson
                [64, 110, 78, 255],   // Olive Moss
                [214, 178, 92, 255],  // Mustard Ochre
                [88, 72, 114, 255],   // Muted Plum
                [218, 222, 226, 255], // Stone Chalk
                [48, 52, 58, 255],    // Charcoal Ink
                [196, 108, 54, 255],  // Terracotta Amber
                [56, 128, 138, 255],  // Petrol Teal
                [146, 124, 98, 255],  // Camel Khaki
                [118, 44, 62, 255],   // Burgundy Wine
                [92, 140, 184, 255],  // Sky Denim
                [226, 198, 174, 255], // Warm Sand
                [76, 86, 68, 255],    // Sage Drab
                [184, 84, 116, 255],  // Rosewood
                [34, 42, 52, 255],    // Midnight
            ],
            lower_fabric_palette: vec![
                [38, 48, 64, 255],    // Indigo Denim
                [32, 34, 38, 255],    // Jet Black
                [136, 122, 98, 255],  // Chino Tan
                [72, 76, 82, 255],    // Heather Slate
                [92, 68, 52, 255],    // Espresso Brown
                [54, 66, 56, 255],    // Cargo Olive
                [164, 168, 172, 255], // Light Ash
                [66, 86, 116, 255],   // Washed Blue
                [108, 96, 84, 255],   // Taupe Twill
                [44, 40, 48, 255],    // Aubergine Dark
                [188, 178, 158, 255], // Cream Linen
                [58, 74, 82, 255],    // Steel Blue
            ],
        }
    }
}

impl ModularCrowdCatalog {
    /// Looks up the RGBA8 color tint for an upper fabric palette index.
    #[must_use]
    pub fn upper_tint(&self, idx: u8) -> [u8; 4] {
        if self.upper_fabric_palette.is_empty() {
            [255, 255, 255, 255]
        } else {
            self.upper_fabric_palette[usize::from(idx) % self.upper_fabric_palette.len()]
        }
    }

    /// Looks up the RGBA8 color tint for a lower fabric palette index.
    #[must_use]
    pub fn lower_tint(&self, idx: u8) -> [u8; 4] {
        if self.lower_fabric_palette.is_empty() {
            [255, 255, 255, 255]
        } else {
            self.lower_fabric_palette[usize::from(idx) % self.lower_fabric_palette.len()]
        }
    }
}

/// Deterministic modular MetaHuman appearance selection packed cleanly into 64 bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ModularCrowdAppearance {
    pub head_mesh_idx: u8,
    pub hair_mesh_idx: u8,
    pub upper_mesh_idx: u8,
    pub lower_mesh_idx: u8,
    pub footwear_mesh_idx: u8,
    pub skin_palette_idx: u8,
    pub upper_fabric_palette_idx: u8,
    pub lower_fabric_palette_idx: u8,
    /// Lossless 64-bit packed representation (`8 x 8` bits) uploaded to GPU instancing buffers.
    pub packed_bits: u64,
}

impl ModularCrowdAppearance {
    /// Packs the 8 modular byte indices `[head, hair, upper, lower, footwear, skin, upper_fabric, lower_fabric]`
    /// into a 64-bit word (`bits 0..64`).
    #[must_use]
    pub const fn pack_bits(slots: [u8; 8]) -> u64 {
        u64::from_le_bytes(slots)
    }

    /// Unpacks a 64-bit `modular_appearance_bits` word back into structured indices.
    #[must_use]
    pub const fn from_packed_bits(bits: u64) -> Self {
        Self {
            head_mesh_idx: (bits & 0xFF) as u8,
            hair_mesh_idx: ((bits >> 8) & 0xFF) as u8,
            upper_mesh_idx: ((bits >> 16) & 0xFF) as u8,
            lower_mesh_idx: ((bits >> 24) & 0xFF) as u8,
            footwear_mesh_idx: ((bits >> 32) & 0xFF) as u8,
            skin_palette_idx: ((bits >> 40) & 0xFF) as u8,
            upper_fabric_palette_idx: ((bits >> 48) & 0xFF) as u8,
            lower_fabric_palette_idx: ((bits >> 56) & 0xFF) as u8,
            packed_bits: bits,
        }
    }

    /// Computes a weighted visual similarity penalty against another pedestrian appearance
    /// (higher score = more noticeably clone-like).
    #[must_use]
    pub const fn similarity_score(self, other: Self) -> u32 {
        let mut score = 0u32;
        if self.packed_bits == other.packed_bits {
            score += 1000;
        }
        if self.upper_mesh_idx == other.upper_mesh_idx
            && self.upper_fabric_palette_idx == other.upper_fabric_palette_idx
        {
            score += 40;
        } else if self.upper_fabric_palette_idx == other.upper_fabric_palette_idx {
            score += 10;
        }
        if self.hair_mesh_idx == other.hair_mesh_idx {
            score += 15;
        }
        if self.head_mesh_idx == other.head_mesh_idx {
            score += 12;
        }
        if self.lower_mesh_idx == other.lower_mesh_idx
            && self.lower_fabric_palette_idx == other.lower_fabric_palette_idx
        {
            score += 8;
        }
        if self.skin_palette_idx == other.skin_palette_idx {
            score += 4;
        }
        if self.footwear_mesh_idx == other.footwear_mesh_idx {
            score += 2;
        }
        score
    }
}

fn sample_appearance_raw(
    seed: u64,
    actor_id: u64,
    probe: u64,
    catalog: &ModularCrowdCatalog,
) -> ModularCrowdAppearance {
    // Combine world seed, golden-ratio hashed actor_id, and golden-ratio probe index.
    let base = splitmix64(
        seed ^ actor_id.wrapping_mul(GOLDEN_RATIO_64) ^ probe.wrapping_mul(0xD6E8_FEB8_6659_FD93),
    );
    let h0 = splitmix64(base);
    let h1 = splitmix64(h0);
    let h2 = splitmix64(h1);
    let h3 = splitmix64(h2);

    let mod_u8 = |val: u64, count: usize| -> u8 {
        let c = count.max(1) as u64;
        (val % c) as u8
    };

    let head = mod_u8(h0, usize::from(catalog.head_count));
    let hair = mod_u8(h0 >> 32, usize::from(catalog.hair_count));
    let upper = mod_u8(h1, usize::from(catalog.upper_count));
    let lower = mod_u8(h1 >> 32, usize::from(catalog.lower_count));
    let footwear = mod_u8(h2, usize::from(catalog.footwear_count));
    let skin = mod_u8(h2 >> 32, usize::from(catalog.skin_palette_count));
    let upper_fabric = mod_u8(h3, catalog.upper_fabric_palette.len());
    let lower_fabric = mod_u8(h3 >> 32, catalog.lower_fabric_palette.len());

    let packed_bits = ModularCrowdAppearance::pack_bits([
        head,
        hair,
        upper,
        lower,
        footwear,
        skin,
        upper_fabric,
        lower_fabric,
    ]);

    ModularCrowdAppearance {
        head_mesh_idx: head,
        hair_mesh_idx: hair,
        upper_mesh_idx: upper,
        lower_mesh_idx: lower,
        footwear_mesh_idx: footwear,
        skin_palette_idx: skin,
        upper_fabric_palette_idx: upper_fabric,
        lower_fabric_palette_idx: lower_fabric,
        packed_bits,
    }
}

/// Deterministically generates a modular MetaHuman crowd appearance using `SplitMix64` and
/// golden-ratio probing to de-duplicate against neighboring pedestrians.
///
/// Adjacent pedestrians passed in `neighbor_appearances` force golden-ratio candidate probing
/// so neighbors do not wear identical outfits or look like clones.
#[must_use]
pub fn generate_modular_crowd_appearance(
    seed: u64,
    actor_id: u64,
    catalog: &ModularCrowdCatalog,
    neighbor_appearances: &[ModularCrowdAppearance],
) -> ModularCrowdAppearance {
    const MAX_PROBES: u64 = 32;

    if neighbor_appearances.is_empty() {
        return sample_appearance_raw(seed, actor_id, 0, catalog);
    }

    let mut best = sample_appearance_raw(seed, actor_id, 0, catalog);
    let mut best_penalty = u32::MAX;

    for probe in 0..MAX_PROBES {
        let candidate = sample_appearance_raw(seed, actor_id, probe, catalog);
        let mut total_penalty = 0u32;
        let mut max_single_penalty = 0u32;
        for &neighbor in neighbor_appearances {
            let sim = candidate.similarity_score(neighbor);
            total_penalty = total_penalty.saturating_add(sim);
            if sim > max_single_penalty {
                max_single_penalty = sim;
            }
        }
        // Rank primarily by worst-case neighbor similarity, secondarily by total crowd similarity.
        let combined = max_single_penalty
            .saturating_mul(16)
            .saturating_add(total_penalty);
        if combined < best_penalty {
            best = candidate;
            best_penalty = combined;
            if max_single_penalty == 0 {
                break;
            }
        }
    }

    best
}

/// Compact `#[repr(C)]` 64-byte GPU instanced pedestrian descriptor for Vertex Animation Texture
/// (`VAT`) crowd rendering (zero skeletal skinning matrices).
#[repr(C, align(16))]
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct VatCrowdInstance {
    /// World-space root translation `[x, y, z]`.
    pub position_xyz: [f32; 3],
    /// Facing yaw angle in radians.
    pub yaw_rad: f32,
    /// Uniform height/body scale factor.
    pub scale: f32,
    /// Current Vertex Animation Texture clip row index.
    pub vat_clip_row: u32,
    /// Normalized current animation phase `[0.0, 1.0)`.
    pub vat_frame_phase: f32,
    /// Normalized previous tick animation phase `[0.0, 1.0)` for motion vectors / sub-frame lerp.
    pub prev_frame_phase: f32,
    /// Previous VAT clip row index for smooth GPU cross-clip blending.
    pub prev_vat_clip_row: u32,
    /// Cross-clip blend factor `[0.0, 1.0]` (`1.0` = fully in `vat_clip_row`).
    pub clip_blend_alpha: f32,
    /// Screen-door stipple LOD dissolve factor (`0.0` = invisible, `1.0` = fully opaque).
    pub lod_dither: f32,
    /// Primary upper-garment RGBA8 color tint.
    pub color_tint_rgba8: [u8; 4],
    /// Packed 64-bit modular MetaHuman mesh/palette indices (`ModularCrowdAppearance::packed_bits`).
    pub modular_appearance_bits: u64,
    /// Secondary lower-garment RGBA8 color tint.
    pub secondary_tint_rgba8: [u8; 4],
    /// Compact GPU visibility/variation flags (bit 0 = active, bit 1 = crosswalk/cautious).
    pub crowd_flags: u32,
}

const _: () = assert!(std::mem::size_of::<VatCrowdInstance>() == 64);
const _: () = assert!(std::mem::align_of::<VatCrowdInstance>() == 16);

impl VatCrowdInstance {
    /// Encodes this 64-byte instance record into little-endian bytes for direct GPU buffer upload
    /// without requiring `unsafe` code.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.position_xyz[0].to_le_bytes());
        out[4..8].copy_from_slice(&self.position_xyz[1].to_le_bytes());
        out[8..12].copy_from_slice(&self.position_xyz[2].to_le_bytes());
        out[12..16].copy_from_slice(&self.yaw_rad.to_le_bytes());
        out[16..20].copy_from_slice(&self.scale.to_le_bytes());
        out[20..24].copy_from_slice(&self.vat_clip_row.to_le_bytes());
        out[24..28].copy_from_slice(&self.vat_frame_phase.to_le_bytes());
        out[28..32].copy_from_slice(&self.prev_frame_phase.to_le_bytes());
        out[32..36].copy_from_slice(&self.prev_vat_clip_row.to_le_bytes());
        out[36..40].copy_from_slice(&self.clip_blend_alpha.to_le_bytes());
        out[40..44].copy_from_slice(&self.lod_dither.to_le_bytes());
        out[44..48].copy_from_slice(&self.color_tint_rgba8);
        out[48..56].copy_from_slice(&self.modular_appearance_bits.to_le_bytes());
        out[56..60].copy_from_slice(&self.secondary_tint_rgba8);
        out[60..64].copy_from_slice(&self.crowd_flags.to_le_bytes());
        out
    }

    /// Samples GPU [`AnimToTextureSample`] UV and texel coordinates for this instance against
    /// an [`AnimToTextureAtlasLayout`].
    pub fn sample_vat_uv(
        &self,
        layout: &AnimToTextureAtlasLayout,
        bone_or_vertex_index: u32,
    ) -> Result<AnimToTextureSample, AnimToTextureError> {
        layout.sample_texel(
            self.vat_clip_row as usize,
            self.vat_frame_phase,
            bone_or_vertex_index,
        )
    }
}

/// Input pedestrian descriptor fed into [`VatCrowdBatcher`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct MassCrowdAgent {
    /// Stable pedestrian identifier.
    pub actor_id: u64,
    /// World-space position.
    pub position: Vec3,
    /// World-space velocity vector (`m/s`).
    pub velocity: Vec3,
    /// Facing yaw in radians.
    pub yaw_rad: f32,
    /// Uniform height/build scale (`0.0` defaults to deterministic seeded variation around `1.0`).
    pub scale: f32,
    /// Explicit VAT animation clip state.
    pub anim_state: VatCrowdAnimState,
    /// Per-agent appearance seed (combined with `world_seed` and `actor_id`).
    pub appearance_seed: u64,
}

impl MassCrowdAgent {
    /// Creates a crowd agent deriving `anim_state` automatically from velocity magnitude.
    #[must_use]
    pub fn from_kinematics(actor_id: u64, position: Vec3, velocity: Vec3, yaw_rad: f32) -> Self {
        Self {
            actor_id,
            position,
            velocity,
            yaw_rad,
            scale: 0.0,
            anim_state: VatCrowdAnimState::from_speed_mps(velocity.length()),
            appearance_seed: actor_id,
        }
    }
}

/// Configuration for [`VatCrowdBatcher`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct VatCrowdBatcherConfig {
    /// Deterministic world seed for modular crowd generation.
    pub world_seed: u64,
    /// Spatial radius (m) within which adjacent pedestrians are de-duplicated.
    pub neighbor_dedup_radius_m: f32,
    /// Distance (m) where Tier 2 LOD dither fade starts approaching Tier 3 culling.
    pub lod_fade_start_m: f32,
    /// Distance (m) where Tier 2 LOD dither reaches `0.0` (fully dissolved).
    pub lod_fade_end_m: f32,
    /// Base VAT animation frequency in cycles/second for walking.
    pub walk_cycle_hz: f32,
    /// Cross-clip blend speed (`1/s`) when transitioning between VAT clip rows.
    pub clip_blend_rate: f32,
    /// Minimum/maximum seeded pedestrian height scale variation (`[min, max]`).
    pub scale_range: [f32; 2],
}

impl Default for VatCrowdBatcherConfig {
    fn default() -> Self {
        Self {
            world_seed: 0xC177_5A3D_0000_0001,
            neighbor_dedup_radius_m: 4.0,
            lod_fade_start_m: 200.0,
            lod_fade_end_m: 260.0,
            walk_cycle_hz: 1.05,
            clip_blend_rate: 6.0,
            scale_range: [0.94, 1.07],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct VatTemporalState {
    prev_phase: f32,
    current_row: u32,
    prev_row: u32,
    blend_alpha: f32,
}

/// High-throughput GPU VAT instanced crowd packer (`MassCrowd` + `Tier2InstancedProxy`).
///
/// Packs thousands of pedestrians per frame into contiguous 64-byte [`VatCrowdInstance`] buffers
/// with deterministic modular appearance de-duplication, staggered VAT phases, and LOD dither.
#[derive(Resource, Clone, PartialEq, Debug)]
pub struct VatCrowdBatcher {
    /// Batcher configuration.
    pub config: VatCrowdBatcherConfig,
    /// Modular MetaHuman mesh and fabric palette catalog.
    pub catalog: ModularCrowdCatalog,
    instances: Vec<VatCrowdInstance>,
    temporal_states: BTreeMap<u64, VatTemporalState>,
}

impl Default for VatCrowdBatcher {
    fn default() -> Self {
        Self::new(
            VatCrowdBatcherConfig::default(),
            ModularCrowdCatalog::default(),
        )
    }
}

impl VatCrowdBatcher {
    /// Creates a new `VatCrowdBatcher` with the supplied configuration and modular catalog.
    #[must_use]
    pub fn new(config: VatCrowdBatcherConfig, catalog: ModularCrowdCatalog) -> Self {
        Self {
            config,
            catalog,
            instances: Vec::new(),
            temporal_states: BTreeMap::new(),
        }
    }

    /// Returns the packed 64-byte GPU instances from the most recent batch pass.
    #[must_use]
    pub fn instances(&self) -> &[VatCrowdInstance] {
        &self.instances
    }

    /// Returns the number of packed instances.
    #[must_use]
    pub fn instance_count(&self) -> usize {
        self.instances.len()
    }

    /// Packs all instances into a flat little-endian GPU vertex/storage byte buffer (`64 * N` bytes).
    #[must_use]
    pub fn to_gpu_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.instances.len() * 64);
        for inst in &self.instances {
            bytes.extend_from_slice(&inst.to_le_bytes());
        }
        bytes
    }

    /// Computes `[0.0, 1.0]` screen-door LOD dither opacity from observer distances.
    #[must_use]
    pub fn compute_lod_dither(&self, pos: Vec3, observers: &[DirectorObserver]) -> f32 {
        if observers.is_empty() {
            return 1.0;
        }
        let min_dist = observers
            .iter()
            .map(|o| pos.distance(o.position))
            .fold(f32::INFINITY, f32::min);
        let start = self.config.lod_fade_start_m.max(0.0);
        let end = self.config.lod_fade_end_m.max(start + 0.01);
        if min_dist <= start {
            1.0
        } else if min_dist >= end {
            0.0
        } else {
            1.0 - ((min_dist - start) / (end - start)).clamp(0.0, 1.0)
        }
    }

    /// Packs all `Tier2InstancedProxy` actors currently managed by a [`WorldDirector`] into
    /// 64-byte GPU [`VatCrowdInstance`] records.
    pub fn pack_from_world_director(
        &mut self,
        director: &WorldDirector,
        observers: &[DirectorObserver],
        dt: f32,
    ) -> &[VatCrowdInstance] {
        let tier2_ids = director.actors_in_tier(DirectorTier::Tier2InstancedProxy);
        let mut agents = Vec::with_capacity(tier2_ids.len());
        for id in tier2_ids {
            if let Some(actor) = director.actor(id) {
                agents.push(MassCrowdAgent::from_kinematics(
                    actor.id.0,
                    actor.position,
                    actor.velocity,
                    actor.yaw,
                ));
            }
        }
        self.pack_agents(&agents, observers, dt)
    }

    /// Packs an arbitrary slice of [`MassCrowdAgent`] pedestrians into 64-byte
    /// [`VatCrowdInstance`] records, enforcing spatial neighbor appearance de-duplication.
    pub fn pack_agents(
        &mut self,
        agents: &[MassCrowdAgent],
        observers: &[DirectorObserver],
        dt: f32,
    ) -> &[VatCrowdInstance] {
        self.instances.clear();
        self.instances.reserve(agents.len());

        let dt = dt.max(0.0);
        let cell_size = self.config.neighbor_dedup_radius_m.max(0.5);
        let inv_cell = 1.0 / cell_size;
        let dedup_r2 = cell_size * cell_size;

        // Spatial hash grid storing (position, appearance) for O(1) neighbor de-duplication.
        let mut spatial_cells: BTreeMap<(i32, i32), Vec<(Vec3, ModularCrowdAppearance)>> =
            BTreeMap::new();
        let mut nearby_appearances: Vec<ModularCrowdAppearance> = Vec::with_capacity(32);

        for agent in agents {
            let cx = (agent.position.x * inv_cell).floor() as i32;
            let cz = (agent.position.z * inv_cell).floor() as i32;

            nearby_appearances.clear();
            for dx in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = spatial_cells.get(&(cx + dx, cz + dz)) {
                        for &(neighbor_pos, neighbor_app) in bucket {
                            if agent.position.distance_squared(neighbor_pos) <= dedup_r2 {
                                nearby_appearances.push(neighbor_app);
                            }
                        }
                    }
                }
            }

            let appearance = generate_modular_crowd_appearance(
                self.config.world_seed ^ agent.appearance_seed,
                agent.actor_id,
                &self.catalog,
                &nearby_appearances,
            );

            spatial_cells
                .entry((cx, cz))
                .or_default()
                .push((agent.position, appearance));

            // Deterministic per-agent animation rate and staggered initial phase.
            let actor_hash = splitmix64(self.config.world_seed ^ agent.actor_id);
            let phase_jitter = hash_to_unit_f32(actor_hash);
            let speed = agent.velocity.length();
            let target_row = agent.anim_state.vat_row();
            let cycle_rate = match agent.anim_state {
                VatCrowdAnimState::Idle => 0.35,
                VatCrowdAnimState::Walk => {
                    self.config.walk_cycle_hz * (speed / 1.4).clamp(0.65, 1.4)
                }
                VatCrowdAnimState::Jog => self.config.walk_cycle_hz * 1.45,
                VatCrowdAnimState::Run => self.config.walk_cycle_hz * 2.0,
                VatCrowdAnimState::Custom(_) => self.config.walk_cycle_hz,
            };

            let lod_dither = self.compute_lod_dither(agent.position, observers);
            let upper_tint = self.catalog.upper_tint(appearance.upper_fabric_palette_idx);
            let lower_tint = self.catalog.lower_tint(appearance.lower_fabric_palette_idx);

            let state = self
                .temporal_states
                .entry(agent.actor_id)
                .or_insert(VatTemporalState {
                    prev_phase: phase_jitter,
                    current_row: target_row,
                    prev_row: target_row,
                    blend_alpha: 1.0,
                });

            let prev_phase = state.prev_phase;
            let next_phase = (prev_phase + dt * cycle_rate).rem_euclid(1.0);
            if state.current_row != target_row {
                state.prev_row = state.current_row;
                state.current_row = target_row;
                state.blend_alpha = 0.0;
            }
            state.blend_alpha =
                (state.blend_alpha + dt * self.config.clip_blend_rate.max(0.1)).clamp(0.0, 1.0);
            state.prev_phase = next_phase;

            let scale = if agent.scale > 0.0 {
                agent.scale
            } else {
                let min_s = self.config.scale_range[0].min(self.config.scale_range[1]);
                let max_s = self.config.scale_range[0].max(self.config.scale_range[1]);
                let t = hash_to_unit_f32(splitmix64(actor_hash ^ 0xA5A5_5A5A));
                min_s + (max_s - min_s) * t
            };

            self.instances.push(VatCrowdInstance {
                position_xyz: [agent.position.x, agent.position.y, agent.position.z],
                yaw_rad: agent.yaw_rad,
                scale,
                vat_clip_row: state.current_row,
                vat_frame_phase: next_phase,
                prev_frame_phase: prev_phase,
                prev_vat_clip_row: state.prev_row,
                clip_blend_alpha: state.blend_alpha,
                lod_dither,
                color_tint_rgba8: upper_tint,
                modular_appearance_bits: appearance.packed_bits,
                secondary_tint_rgba8: lower_tint,
                crowd_flags: 1,
            });
        }

        &self.instances
    }

    /// Evaluates GPU [`AnimToTextureSample`] UV and texel coordinates for a packed
    /// [`VatCrowdInstance`] against an [`AnimToTextureAtlasLayout`].
    pub fn sample_instance_vat_uv(
        instance: &VatCrowdInstance,
        layout: &AnimToTextureAtlasLayout,
        bone_or_vertex_index: u32,
    ) -> Result<AnimToTextureSample, AnimToTextureError> {
        instance.sample_vat_uv(layout, bone_or_vertex_index)
    }
}

// ============================================================================
// CitySampleCrowd Character DataAsset & AnimToTexture VAT Atlas Layout
// ============================================================================

/// MetaHuman crowd skeleton gender archetype mirroring `CitySampleCrowd` `CrowdSkeleton`
/// (`Skeleton A` / `Male` and `Skeleton B` / `Female`).
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub enum CrowdSkeletonGender {
    /// Masculine skeleton (`m_tal_*`, supports mustache/beard definitions and masculine tailoring).
    #[default]
    Masculine,
    /// Feminine skeleton (`f_tal_*`, supports feminine tailoring and purses/skirts).
    Feminine,
}

impl CrowdSkeletonGender {
    /// All skeleton gender archetypes.
    pub const ALL: [Self; 2] = [Self::Masculine, Self::Feminine];

    /// Asset prefix used in `CitySampleCrowd` skeletal meshes (`"m_tal"` or `"f_tal"`).
    #[must_use]
    pub const fn mesh_prefix(self) -> &'static str {
        match self {
            Self::Masculine => "m_tal",
            Self::Feminine => "f_tal",
        }
    }
}

/// MetaHuman crowd body silhouette tier mirroring `CitySampleCrowd` `CrowdBodyType`
/// (`UnderWeight`, `NormalWeight`, `OverWeight`).
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub enum CrowdBodyWeight {
    /// Lean silhouette (`unw` / `uvw`).
    Underweight,
    /// Standard silhouette (`nrw`).
    #[default]
    Normal,
    /// Heavy silhouette (`ovw`).
    Overweight,
}

impl CrowdBodyWeight {
    /// All three body weight tiers.
    pub const ALL: [Self; 3] = [Self::Underweight, Self::Normal, Self::Overweight];

    /// Short body-weight tag used in `CitySampleCrowd` character mesh paths.
    #[must_use]
    pub const fn weight_code(self) -> &'static str {
        match self {
            Self::Underweight => "unw",
            Self::Normal => "nrw",
            Self::Overweight => "ovw",
        }
    }

    /// Returns the weight-and-gender-specific backpack mesh prefix matching `Character/Accessories/`.
    #[must_use]
    pub const fn backpack_prefix(self, gender: CrowdSkeletonGender) -> &'static str {
        match (gender, self) {
            (CrowdSkeletonGender::Masculine, Self::Underweight) => "m_uvw",
            (CrowdSkeletonGender::Masculine, Self::Normal) => "m_nrw",
            (CrowdSkeletonGender::Masculine, Self::Overweight) => "m_ovw",
            (CrowdSkeletonGender::Feminine, Self::Underweight) => "f_unw",
            (CrowdSkeletonGender::Feminine, Self::Normal) => "f_nrw",
            (CrowdSkeletonGender::Feminine, Self::Overweight) => "f_ovw",
        }
    }
}

/// MetaHuman skin melanin, hemoglobin redness, and surface roughness specification
/// mirroring `CrowdSkinTextureDefinition` / `CrowdSkinTextureModifierDefinition` /
/// `M_Crowd_BodySkin` / `M_Crowd_Head_v2`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CrowdSkinMelanin {
    /// Melanin concentration in `0.0..=1.0` (`0.0` = fairest alabaster, `1.0` = deepest ebony).
    pub melanin: f32,
    /// Hemoglobin/rosacea redness warmth in `0.0..=1.0` (`SourceV`/`OffsetV` axis on `BodyColorAtlas`).
    pub redness: f32,
    /// Skin microsurface base roughness in `0.05..=1.0` (`GlobalRoughness` / `Roughness_MAIN`).
    pub roughness: f32,
    /// Scalar albedo multiplier (`CrowdSkinTextureDefinition::AlbedoMultiplier`).
    pub albedo_multiplier: f32,
    /// Atlas page index (`CrowdSkinTextureDefinition::TextureAtlasIndex`).
    pub atlas_index: u8,
}

impl Default for CrowdSkinMelanin {
    fn default() -> Self {
        Self {
            melanin: 0.42,
            redness: 0.35,
            roughness: 0.48,
            albedo_multiplier: 1.0,
            atlas_index: 0,
        }
    }
}

impl CrowdSkinMelanin {
    /// Creates a clamped skin melanin specification (`melanin 0.0..=1.0`, `redness 0.0..=1.0`,
    /// `roughness 0.05..=1.0`).
    #[must_use]
    pub fn new(melanin: f32, redness: f32, roughness: f32) -> Self {
        Self {
            melanin: melanin.clamp(0.0, 1.0),
            redness: redness.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.05, 1.0),
            albedo_multiplier: 1.0,
            atlas_index: 0,
        }
    }

    /// Maps `BodyColorAtlas` `(SourceU + OffsetU, SourceV + OffsetV)` coordinates directly
    /// into `(melanin, redness, roughness)`.
    #[must_use]
    pub fn from_atlas_uv(u: f32, v: f32, roughness: f32) -> Self {
        Self::new(u, v, roughness)
    }

    /// Converts `(melanin, redness)` into normalized `[u, v]` coordinates for `BodyColorAtlas` sampling.
    #[must_use]
    pub fn to_atlas_uv(self) -> [f32; 2] {
        [self.melanin.clamp(0.0, 1.0), self.redness.clamp(0.0, 1.0)]
    }

    /// Samples a deterministic, diverse [`CrowdSkinMelanin`] profile from a 64-bit seed.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let h0 = splitmix64(seed);
        let h1 = splitmix64(h0);
        let h2 = splitmix64(h1);
        let melanin = hash_to_unit_f32(h0);
        let redness = 0.15 + 0.65 * hash_to_unit_f32(h1);
        let roughness = 0.36 + 0.28 * hash_to_unit_f32(h2);
        let atlas_index = ((h2 >> 16) % 6) as u8;
        Self {
            melanin: melanin.clamp(0.0, 1.0),
            redness: redness.clamp(0.0, 1.0),
            roughness: roughness.clamp(0.05, 1.0),
            albedo_multiplier: 1.0,
            atlas_index,
        }
    }

    /// Computes a physically grounded sRGB RGBA8 skin albedo tint from melanin absorption and
    /// hemoglobin redness scatter.
    #[must_use]
    pub fn to_skin_rgba8(self) -> [u8; 4] {
        let m = self.melanin.clamp(0.0, 1.0);
        let red = self.redness.clamp(0.0, 1.0);
        let mult = self.albedo_multiplier.clamp(0.4, 1.4);

        // Melanin exponentially attenuates shorter wavelengths (blue -> green -> red),
        // while hemoglobin redness shifts subtle warmth into R vs G/B.
        let base_r = 0.94 * (-1.55 * m).exp() + 0.08 * (1.0 - m);
        let base_g = 0.78 * (-2.05 * m).exp() + 0.04 * (1.0 - m);
        let base_b = 0.66 * (-2.45 * m).exp() + 0.02 * (1.0 - m);

        let r = ((base_r + 0.09 * red * (1.0 - 0.5 * m)) * mult).clamp(0.05, 1.0);
        let g = ((base_g - 0.04 * red * (1.0 - 0.4 * m)) * mult).clamp(0.03, 1.0);
        let b = ((base_b - 0.06 * red * (1.0 - 0.4 * m)) * mult).clamp(0.02, 1.0);

        [
            (r * 255.0).round() as u8,
            (g * 255.0).round() as u8,
            (b * 255.0).round() as u8,
            255,
        ]
    }
}

/// Hair/facial-hair pigment specification mirroring `CrowdHairColorDefinition` and `MPC_HairColor`.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CrowdHairColorSpec {
    /// Melanin pigment concentration (`0.0..=1.0`).
    pub hair_melanin: f32,
    /// Pheomelanin redness (`0.0..=1.0`, UE default `0.25`).
    pub hair_redness: f32,
    /// Anisotropic strand roughness (`0.1..=1.0`, UE default `0.37`).
    pub hair_roughness: f32,
}

impl Default for CrowdHairColorSpec {
    fn default() -> Self {
        Self {
            hair_melanin: 0.45,
            hair_redness: 0.25,
            hair_roughness: 0.37,
        }
    }
}

/// Modular slot covered by [`CrowdOutfitCompatibility`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum CrowdGarmentSlot {
    Top,
    Bottom,
    Shoes,
    Hair,
    FacialHair,
    Accessory,
}

/// Compatibility descriptor for a single modular garment, groom, or accessory item in
/// [`CrowdOutfitCompatibility`].
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CrowdOutfitItemSpec {
    /// Canonical item identifier (e.g. `"buttonDown_blazer"`, `"skirt"`, `"f_nrw_backpackA"`).
    pub id: String,
    /// Garment/groom slot.
    pub slot: CrowdGarmentSlot,
    /// Allowed skeleton genders (`Masculine`, `Feminine`).
    pub allowed_genders: Vec<CrowdSkeletonGender>,
    /// Allowed body weights (`Underweight`, `Normal`, `Overweight`).
    pub allowed_weights: Vec<CrowdBodyWeight>,
    /// Optional socket attachment point (e.g. `"weapon_r"`, `"weapon_l"`, `"spine_03"`).
    pub socket_name: Option<String>,
    /// Whether this torso item has bulky collar/cape/lapel geometry that clips with backpacks.
    pub blocks_backpack_strap: bool,
    /// Whether this accessory sits on the torso/back and clips with bulky outer garments.
    pub is_torso_backpack: bool,
}

impl CrowdOutfitItemSpec {
    /// Returns `true` if this item fits `(gender, weight)` cleanly without rigging/mesh mismatch.
    #[must_use]
    pub fn supports(&self, gender: CrowdSkeletonGender, weight: CrowdBodyWeight) -> bool {
        self.allowed_genders.contains(&gender) && self.allowed_weights.contains(&weight)
    }
}

/// Explicit selection of modular `CitySampleCrowd` character parts for one pedestrian.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct CrowdCharacterSelection {
    pub gender: CrowdSkeletonGender,
    pub body_weight: CrowdBodyWeight,
    pub head_idx: usize,
    pub top_idx: usize,
    pub bottom_idx: usize,
    pub shoes_idx: usize,
    pub hair_idx: usize,
    pub facial_hair_idx: usize,
    pub accessory_idx: usize,
    pub scale_factor_idx: usize,
}

/// Validation failure reported when a [`CrowdCharacterSelection`] violates gender, body-weight,
/// or anti-clipping rules in [`CrowdOutfitCompatibility`].
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum CrowdOutfitConflict {
    #[error("index {index} out of bounds for slot {slot:?} (catalog len {catalog_len})")]
    IndexOutOfBounds {
        slot: CrowdGarmentSlot,
        index: usize,
        catalog_len: usize,
    },
    #[error("head index {head_idx} out of bounds for {gender:?} (count {head_count})")]
    HeadOutOfBounds {
        gender: CrowdSkeletonGender,
        head_idx: usize,
        head_count: usize,
    },
    #[error("item '{item_id}' in slot {slot:?} is not compatible with gender {gender:?}")]
    GenderMismatch {
        slot: CrowdGarmentSlot,
        item_id: String,
        gender: CrowdSkeletonGender,
    },
    #[error("item '{item_id}' in slot {slot:?} is not fitted for body weight {body_weight:?}")]
    BodyWeightMismatch {
        slot: CrowdGarmentSlot,
        item_id: String,
        body_weight: CrowdBodyWeight,
    },
    #[error("facial hair item '{item_id}' is unsupported on {gender:?} skeletons")]
    FacialHairUnsupportedForGender {
        item_id: String,
        gender: CrowdSkeletonGender,
    },
    #[error("accessory '{accessory_id}' clips with torso garment '{top_id}'")]
    AccessoryTorsoClipping {
        accessory_id: String,
        top_id: String,
    },
}

/// Compatibility matrix ensuring selected top, bottom, shoes, hair, facial hair, and accessory
/// items strictly match `(CrowdSkeletonGender, CrowdBodyWeight)` tables without mesh clipping.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct CrowdOutfitCompatibility {
    pub masculine_head_count: usize,
    pub feminine_head_count: usize,
    pub tops: Vec<CrowdOutfitItemSpec>,
    pub bottoms: Vec<CrowdOutfitItemSpec>,
    pub shoes: Vec<CrowdOutfitItemSpec>,
    pub hairs: Vec<CrowdOutfitItemSpec>,
    pub facial_hairs: Vec<CrowdOutfitItemSpec>,
    pub accessories: Vec<CrowdOutfitItemSpec>,
}

impl Default for CrowdOutfitCompatibility {
    fn default() -> Self {
        Self::city_sample_default()
    }
}

impl CrowdOutfitCompatibility {
    /// Builds the authentic `CitySampleCrowd` compatibility table derived from
    /// `Content/CitySampleCrowd/Character/{Male,Female,Accessories}`.
    #[must_use]
    pub fn city_sample_default() -> Self {
        let both_genders = vec![
            CrowdSkeletonGender::Masculine,
            CrowdSkeletonGender::Feminine,
        ];
        let masc_only = vec![CrowdSkeletonGender::Masculine];
        let fem_only = vec![CrowdSkeletonGender::Feminine];
        let all_weights = vec![
            CrowdBodyWeight::Underweight,
            CrowdBodyWeight::Normal,
            CrowdBodyWeight::Overweight,
        ];

        let item = |id: &str,
                    slot: CrowdGarmentSlot,
                    genders: Vec<CrowdSkeletonGender>,
                    weights: Vec<CrowdBodyWeight>,
                    socket_name: Option<&str>,
                    blocks_backpack_strap: bool,
                    is_torso_backpack: bool| CrowdOutfitItemSpec {
            id: id.into(),
            slot,
            allowed_genders: genders,
            allowed_weights: weights,
            socket_name: socket_name.map(str::to_owned),
            blocks_backpack_strap,
            is_torso_backpack,
        };

        Self {
            masculine_head_count: 6,
            feminine_head_count: 6,
            tops: vec![
                item(
                    "buttonDown",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "buttonDown_blazer",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "buttonOpen",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "buttonOpen_blazer",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "turtleneck",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "turtleneck_blazer",
                    CrowdGarmentSlot::Top,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "scoopneck",
                    CrowdGarmentSlot::Top,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "scoopneck_blazer",
                    CrowdGarmentSlot::Top,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "scoopneck_croppedJacket",
                    CrowdGarmentSlot::Top,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "buttonDown_tie",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "buttonDown_tie_blazer",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "buttonDown_tie_vest",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "buttonDown_tie_vest_blazer",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
                item(
                    "crewneck",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "crewneck_blazer",
                    CrowdGarmentSlot::Top,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    true,
                    false,
                ),
            ],
            bottoms: vec![
                item(
                    "jeans",
                    CrowdGarmentSlot::Bottom,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "jeans_belt",
                    CrowdGarmentSlot::Bottom,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "slacks",
                    CrowdGarmentSlot::Bottom,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "slacks_belt",
                    CrowdGarmentSlot::Bottom,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "skirt",
                    CrowdGarmentSlot::Bottom,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "jeansLong",
                    CrowdGarmentSlot::Bottom,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "jeansLong_belt",
                    CrowdGarmentSlot::Bottom,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
            ],
            shoes: vec![
                item(
                    "loafers",
                    CrowdGarmentSlot::Shoes,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "oxfords",
                    CrowdGarmentSlot::Shoes,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "dressFlats",
                    CrowdGarmentSlot::Shoes,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
            ],
            hairs: vec![
                item(
                    "Hair_M_BobCurly",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_Coil",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_LowPonytail",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_Messy",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_Pixie",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_Updo",
                    CrowdGarmentSlot::Hair,
                    fem_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_AfroFade",
                    CrowdGarmentSlot::Hair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_M_SideSweptFringe",
                    CrowdGarmentSlot::Hair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_BuzzCut",
                    CrowdGarmentSlot::Hair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_PulledBack",
                    CrowdGarmentSlot::Hair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Hair_S_HairLoss",
                    CrowdGarmentSlot::Hair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
            ],
            facial_hairs: vec![
                item(
                    "None",
                    CrowdGarmentSlot::FacialHair,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Beard_S_Full",
                    CrowdGarmentSlot::FacialHair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Beard_S_Stubble",
                    CrowdGarmentSlot::FacialHair,
                    masc_only.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "Goatee_S_ChinStrap",
                    CrowdGarmentSlot::FacialHair,
                    masc_only,
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
            ],
            accessories: vec![
                item(
                    "None",
                    CrowdGarmentSlot::Accessory,
                    both_genders.clone(),
                    all_weights.clone(),
                    None,
                    false,
                    false,
                ),
                item(
                    "briefcaseA",
                    CrowdGarmentSlot::Accessory,
                    both_genders.clone(),
                    all_weights.clone(),
                    Some("weapon_r"),
                    false,
                    false,
                ),
                item(
                    "cupA",
                    CrowdGarmentSlot::Accessory,
                    both_genders.clone(),
                    all_weights.clone(),
                    Some("weapon_r"),
                    false,
                    false,
                ),
                item(
                    "phoneA",
                    CrowdGarmentSlot::Accessory,
                    both_genders,
                    all_weights,
                    Some("weapon_r"),
                    false,
                    false,
                ),
                item(
                    "purseA",
                    CrowdGarmentSlot::Accessory,
                    fem_only.clone(),
                    vec![
                        CrowdBodyWeight::Underweight,
                        CrowdBodyWeight::Normal,
                        CrowdBodyWeight::Overweight,
                    ],
                    Some("weapon_l"),
                    false,
                    false,
                ),
                item(
                    "f_unw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    fem_only.clone(),
                    vec![CrowdBodyWeight::Underweight],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
                item(
                    "f_nrw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    fem_only.clone(),
                    vec![CrowdBodyWeight::Normal],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
                item(
                    "f_ovw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    fem_only,
                    vec![CrowdBodyWeight::Overweight],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
                item(
                    "m_uvw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    vec![CrowdSkeletonGender::Masculine],
                    vec![CrowdBodyWeight::Underweight],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
                item(
                    "m_nrw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    vec![CrowdSkeletonGender::Masculine],
                    vec![CrowdBodyWeight::Normal],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
                item(
                    "m_ovw_backpackA",
                    CrowdGarmentSlot::Accessory,
                    vec![CrowdSkeletonGender::Masculine],
                    vec![CrowdBodyWeight::Overweight],
                    Some("Accessory_Backpack"),
                    false,
                    true,
                ),
            ],
        }
    }

    /// Returns all compatible indices in `slot` for `(gender, body_weight)`.
    #[must_use]
    pub fn compatible_indices(
        &self,
        slot: CrowdGarmentSlot,
        gender: CrowdSkeletonGender,
        body_weight: CrowdBodyWeight,
    ) -> Vec<usize> {
        self.items_for_slot(slot)
            .iter()
            .enumerate()
            .filter_map(|(idx, item)| item.supports(gender, body_weight).then_some(idx))
            .collect()
    }

    fn items_for_slot(&self, slot: CrowdGarmentSlot) -> &[CrowdOutfitItemSpec] {
        match slot {
            CrowdGarmentSlot::Top => &self.tops,
            CrowdGarmentSlot::Bottom => &self.bottoms,
            CrowdGarmentSlot::Shoes => &self.shoes,
            CrowdGarmentSlot::Hair => &self.hairs,
            CrowdGarmentSlot::FacialHair => &self.facial_hairs,
            CrowdGarmentSlot::Accessory => &self.accessories,
        }
    }

    /// Validates a [`CrowdCharacterSelection`] against `(gender, body_weight)` and anti-clipping
    /// compatibility rules.
    pub fn validate_selection(
        &self,
        selection: &CrowdCharacterSelection,
    ) -> Result<(), CrowdOutfitConflict> {
        let head_count = match selection.gender {
            CrowdSkeletonGender::Masculine => self.masculine_head_count,
            CrowdSkeletonGender::Feminine => self.feminine_head_count,
        };
        if selection.head_idx >= head_count {
            return Err(CrowdOutfitConflict::HeadOutOfBounds {
                gender: selection.gender,
                head_idx: selection.head_idx,
                head_count,
            });
        }

        let check_slot = |slot: CrowdGarmentSlot,
                          idx: usize|
         -> Result<&CrowdOutfitItemSpec, CrowdOutfitConflict> {
            let items = self.items_for_slot(slot);
            let Some(item) = items.get(idx) else {
                return Err(CrowdOutfitConflict::IndexOutOfBounds {
                    slot,
                    index: idx,
                    catalog_len: items.len(),
                });
            };
            if !item.allowed_genders.contains(&selection.gender) {
                if slot == CrowdGarmentSlot::FacialHair {
                    return Err(CrowdOutfitConflict::FacialHairUnsupportedForGender {
                        item_id: item.id.clone(),
                        gender: selection.gender,
                    });
                }
                return Err(CrowdOutfitConflict::GenderMismatch {
                    slot,
                    item_id: item.id.clone(),
                    gender: selection.gender,
                });
            }
            if !item.allowed_weights.contains(&selection.body_weight) {
                return Err(CrowdOutfitConflict::BodyWeightMismatch {
                    slot,
                    item_id: item.id.clone(),
                    body_weight: selection.body_weight,
                });
            }
            Ok(item)
        };

        let top = check_slot(CrowdGarmentSlot::Top, selection.top_idx)?;
        let _bottom = check_slot(CrowdGarmentSlot::Bottom, selection.bottom_idx)?;
        let _shoes = check_slot(CrowdGarmentSlot::Shoes, selection.shoes_idx)?;
        let _hair = check_slot(CrowdGarmentSlot::Hair, selection.hair_idx)?;
        let _facial = check_slot(CrowdGarmentSlot::FacialHair, selection.facial_hair_idx)?;
        let accessory = check_slot(CrowdGarmentSlot::Accessory, selection.accessory_idx)?;

        if top.blocks_backpack_strap && accessory.is_torso_backpack {
            return Err(CrowdOutfitConflict::AccessoryTorsoClipping {
                accessory_id: accessory.id.clone(),
                top_id: top.id.clone(),
            });
        }

        Ok(())
    }
}

/// Complete resolved `CitySampleCrowd` character outfit + skin melanin + hair color record.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct ResolvedCrowdCharacter {
    pub selection: CrowdCharacterSelection,
    pub skin: CrowdSkinMelanin,
    pub hair_color: CrowdHairColorSpec,
    pub height_scale: f32,
    pub top_id: String,
    pub bottom_id: String,
    pub shoes_id: String,
    pub hair_id: String,
    pub facial_hair_id: String,
    pub accessory_id: String,
}

impl ResolvedCrowdCharacter {
    /// Packs the resolved character indices into a GPU [`ModularCrowdAppearance`] 64-bit word.
    #[must_use]
    pub fn to_modular_appearance(
        &self,
        upper_fabric_idx: u8,
        lower_fabric_idx: u8,
    ) -> ModularCrowdAppearance {
        let slots = [
            self.selection.head_idx as u8,
            self.selection.hair_idx as u8,
            self.selection.top_idx as u8,
            self.selection.bottom_idx as u8,
            self.selection.shoes_idx as u8,
            ((self.skin.melanin * 7.0).round() as u8).min(7),
            upper_fabric_idx,
            lower_fabric_idx,
        ];
        ModularCrowdAppearance {
            head_mesh_idx: slots[0],
            hair_mesh_idx: slots[1],
            upper_mesh_idx: slots[2],
            lower_mesh_idx: slots[3],
            footwear_mesh_idx: slots[4],
            skin_palette_idx: slots[5],
            upper_fabric_palette_idx: slots[6],
            lower_fabric_palette_idx: slots[7],
            packed_bits: ModularCrowdAppearance::pack_bits(slots),
        }
    }
}

/// Clean-room representation of UE5 `BP_CrowdCharacterDataAsset` (`CrowdCharacterDataAsset.uasset`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct CrowdCharacterDataAsset {
    pub compatibility: CrowdOutfitCompatibility,
    /// Height scale factors matching `BP_CrowdCharacter` (`0` = baseline, `1..=2` shorter, `3..=4` taller).
    pub scale_factors: [f32; 5],
    /// Hair color presets (`HairColors` array in `BP_CrowdCharacterDataAsset`).
    pub hair_colors: Vec<CrowdHairColorSpec>,
}

impl Default for CrowdCharacterDataAsset {
    fn default() -> Self {
        Self {
            compatibility: CrowdOutfitCompatibility::city_sample_default(),
            scale_factors: [1.0, 0.94, 0.97, 1.03, 1.07],
            hair_colors: vec![
                CrowdHairColorSpec {
                    hair_melanin: 0.95,
                    hair_redness: 0.15,
                    hair_roughness: 0.35,
                },
                CrowdHairColorSpec {
                    hair_melanin: 0.65,
                    hair_redness: 0.25,
                    hair_roughness: 0.37,
                },
                CrowdHairColorSpec {
                    hair_melanin: 0.30,
                    hair_redness: 0.45,
                    hair_roughness: 0.40,
                },
                CrowdHairColorSpec {
                    hair_melanin: 0.12,
                    hair_redness: 0.85,
                    hair_roughness: 0.38,
                },
                CrowdHairColorSpec {
                    hair_melanin: 0.05,
                    hair_redness: 0.20,
                    hair_roughness: 0.37,
                },
                CrowdHairColorSpec {
                    hair_melanin: 0.00,
                    hair_redness: 0.05,
                    hair_roughness: 0.44,
                },
            ],
        }
    }
}

impl CrowdCharacterDataAsset {
    /// Deterministically resolves a valid, non-clipping [`ResolvedCrowdCharacter`] from `seed`
    /// and `actor_id` using [`CrowdOutfitCompatibility`] tables.
    #[must_use]
    pub fn resolve_character(&self, seed: u64, actor_id: u64) -> ResolvedCrowdCharacter {
        let h0 = splitmix64(seed ^ actor_id.wrapping_mul(GOLDEN_RATIO_64));
        let h1 = splitmix64(h0);
        let h2 = splitmix64(h1);
        let h3 = splitmix64(h2);

        let gender = CrowdSkeletonGender::ALL[(h0 & 1) as usize];
        let body_weight = CrowdBodyWeight::ALL[((h0 >> 8) as usize) % CrowdBodyWeight::ALL.len()];
        let head_count = match gender {
            CrowdSkeletonGender::Masculine => self.compatibility.masculine_head_count.max(1),
            CrowdSkeletonGender::Feminine => self.compatibility.feminine_head_count.max(1),
        };
        let head_idx = ((h0 >> 16) as usize) % head_count;

        let pick_valid = |slot: CrowdGarmentSlot, hash: u64| -> usize {
            let valid = self
                .compatibility
                .compatible_indices(slot, gender, body_weight);
            if valid.is_empty() {
                0
            } else {
                valid[(hash as usize) % valid.len()]
            }
        };

        let top_idx = pick_valid(CrowdGarmentSlot::Top, h1);
        let bottom_idx = pick_valid(CrowdGarmentSlot::Bottom, h1 >> 16);
        let shoes_idx = pick_valid(CrowdGarmentSlot::Shoes, h1 >> 32);
        let hair_idx = pick_valid(CrowdGarmentSlot::Hair, h2);
        let facial_hair_idx = pick_valid(CrowdGarmentSlot::FacialHair, h2 >> 16);

        // Enforce anti-clipping: filter out torso backpacks if selected top blocks straps.
        let top_blocks_pack = self
            .compatibility
            .tops
            .get(top_idx)
            .is_some_and(|t| t.blocks_backpack_strap);
        let valid_accessories: Vec<usize> = self
            .compatibility
            .compatible_indices(CrowdGarmentSlot::Accessory, gender, body_weight)
            .into_iter()
            .filter(|&idx| {
                !top_blocks_pack
                    || !self
                        .compatibility
                        .accessories
                        .get(idx)
                        .is_some_and(|a| a.is_torso_backpack)
            })
            .collect();
        let accessory_idx = if valid_accessories.is_empty() {
            0
        } else {
            valid_accessories[((h2 >> 32) as usize) % valid_accessories.len()]
        };

        let scale_factor_idx = ((h3 >> 8) as usize) % self.scale_factors.len();
        let height_scale = self.scale_factors[scale_factor_idx];
        let skin = CrowdSkinMelanin::from_seed(h3 ^ 0xA11C_E550_0001);
        let hair_color = if self.hair_colors.is_empty() {
            CrowdHairColorSpec::default()
        } else {
            self.hair_colors[((h3 >> 24) as usize) % self.hair_colors.len()]
        };

        let selection = CrowdCharacterSelection {
            gender,
            body_weight,
            head_idx,
            top_idx,
            bottom_idx,
            shoes_idx,
            hair_idx,
            facial_hair_idx,
            accessory_idx,
            scale_factor_idx,
        };

        let name_at = |items: &[CrowdOutfitItemSpec], idx: usize| -> String {
            items
                .get(idx)
                .map_or_else(|| "None".into(), |i| i.id.clone())
        };

        ResolvedCrowdCharacter {
            selection,
            skin,
            hair_color,
            height_scale,
            top_id: name_at(&self.compatibility.tops, top_idx),
            bottom_id: name_at(&self.compatibility.bottoms, bottom_idx),
            shoes_id: name_at(&self.compatibility.shoes, shoes_idx),
            hair_id: name_at(&self.compatibility.hairs, hair_idx),
            facial_hair_id: name_at(&self.compatibility.facial_hairs, facial_hair_idx),
            accessory_id: name_at(&self.compatibility.accessories, accessory_idx),
        }
    }
}

/// GPU Animation-to-Texture baking mode mirroring UE5's `AnimToTexture` plugin
/// (`Bone` skinning texture vs `Vertex` position/normal delta texture).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum AnimToTextureMode {
    /// Stores per-bone transform texels per frame (`10- BoneAnimation` / `UseBoneAnimation`).
    #[default]
    Bone,
    /// Stores per-vertex position/normal texels per frame.
    Vertex,
}

/// Single animation clip range packed sequentially inside an [`AnimToTextureAtlasLayout`].
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct AnimToTextureClipInfo {
    /// Clip name (e.g. `"Idle"`, `"Walk"`, `"Jog"`, `"Run"`).
    pub name: String,
    /// First global frame index of this clip in the atlas.
    pub start_frame: u32,
    /// Number of authored frames in this clip (`>= 1`).
    pub num_frames: u32,
    /// Playback frame rate in frames per second (`> 0.0`).
    pub fps: f32,
    /// Whether playback wraps from the final frame back to `start_frame`.
    pub looping: bool,
}

/// Exact texel and normalized UV lookup result produced by [`AnimToTextureAtlasLayout`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct AnimToTextureSample {
    /// Horizontal texel-center UV coordinate (`[0.0, 1.0]`).
    pub u: f32,
    /// Vertical texel-center UV coordinate for `frame0` (`[0.0, 1.0]`).
    pub v: f32,
    /// Vertical texel-center UV coordinate for `frame1` (`[0.0, 1.0]`) for frame blending.
    pub next_v: f32,
    /// Integer X texel coordinate (`0..texture_width`).
    pub texel_x: u32,
    /// Integer Y texel coordinate for `frame0` (`0..texture_height`).
    pub texel_y: u32,
    /// Integer Y texel coordinate for `frame1` (`0..texture_height`).
    pub next_texel_y: u32,
    /// Global frame index `0` sampled for interpolation.
    pub frame0: u32,
    /// Global frame index `1` sampled for interpolation.
    pub frame1: u32,
    /// Sub-frame linear interpolation factor `[0.0, 1.0]` between `frame0` and `frame1`.
    pub frame_alpha: f32,
}

/// Validation or sampling error from [`AnimToTextureAtlasLayout`].
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
pub enum AnimToTextureError {
    #[error("atlas texture dimensions must be non-zero ({width}x{height})")]
    InvalidDimensions { width: u32, height: u32 },
    #[error(
        "num_elements ({num_elements}) and texels_per_element ({texels_per_element}) must be >= 1"
    )]
    InvalidElementCount {
        num_elements: u32,
        texels_per_element: u32,
    },
    #[error("atlas layout contains no animation clips")]
    EmptyClips,
    #[error("clip index {clip_index} out of bounds (clip_count = {clip_count})")]
    ClipOutOfBounds {
        clip_index: usize,
        clip_count: usize,
    },
    #[error("clip '{name}' must have at least 1 frame")]
    EmptyClipFrames { name: String },
    #[error("bone/vertex index {index} out of bounds (num_elements = {num_elements})")]
    ElementOutOfBounds { index: u32, num_elements: u32 },
    #[error("sub-texel offset {offset} >= texels_per_element {texels_per_element}")]
    SubTexelOutOfBounds {
        offset: u32,
        texels_per_element: u32,
    },
    #[error(
        "required atlas height {required_rows} exceeds configured texture_height {texture_height}"
    )]
    AtlasHeightExceeded {
        required_rows: u32,
        texture_height: u32,
    },
}

/// GPU Vertex/Bone Animation Texture atlas layout (`AnimToTexture` plugin parity).
///
/// Supports multi-row wrapping (`rows_per_frame = ceil(num_elements * texels_per_element / texture_width)`)
/// and maps `(clip_index, normalized_time, bone_or_vertex_index)` to exact texel coordinates,
/// texel-center `(u, v)` coordinates, and frame interpolation alpha.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct AnimToTextureAtlasLayout {
    pub mode: AnimToTextureMode,
    /// Atlas width in texels (`>= 1`).
    pub texture_width: u32,
    /// Atlas height in texels (`>= required_texture_height()`).
    pub texture_height: u32,
    /// Number of bones (`Bone` mode) or vertices (`Vertex` mode).
    pub num_elements: u32,
    /// Texels stored per bone/vertex per frame (e.g. `1` for vertex position, `3` for 3x4 bone matrix).
    pub texels_per_element: u32,
    /// Contiguous animation clips encoded along the atlas Y axis.
    pub clips: Vec<AnimToTextureClipInfo>,
}

impl Default for AnimToTextureAtlasLayout {
    fn default() -> Self {
        Self::city_sample_crowd_bone_preset()
    }
}

impl AnimToTextureAtlasLayout {
    /// Standard `CitySampleCrowd` `Bone` VAT atlas preset (`128` MetaHuman LOD2/3 bones,
    /// `3` texels/bone for 3x4 dual-quaternion/affine rows, `256` width -> `2` rows per frame,
    /// covering `Idle`, `Walk`, `Jog`, `Run`, `PhoneTalk`, `BackpackWalk`).
    #[must_use]
    pub fn city_sample_crowd_bone_preset() -> Self {
        Self {
            mode: AnimToTextureMode::Bone,
            texture_width: 256,
            texture_height: 512,
            num_elements: 128,
            texels_per_element: 3,
            clips: vec![
                AnimToTextureClipInfo {
                    name: "Idle".into(),
                    start_frame: 0,
                    num_frames: 45,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Walk".into(),
                    start_frame: 45,
                    num_frames: 32,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Jog".into(),
                    start_frame: 77,
                    num_frames: 24,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Run".into(),
                    start_frame: 101,
                    num_frames: 20,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "PhoneTalk".into(),
                    start_frame: 121,
                    num_frames: 60,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "BackpackWalk".into(),
                    start_frame: 181,
                    num_frames: 32,
                    fps: 30.0,
                    looping: true,
                },
            ],
        }
    }

    /// Standard `CitySampleCrowd` `Vertex` VAT atlas preset (`2048` LOD3 vertices, `1` texel/vertex,
    /// `1024` width -> `2` rows per frame).
    #[must_use]
    pub fn city_sample_crowd_vertex_preset() -> Self {
        Self {
            mode: AnimToTextureMode::Vertex,
            texture_width: 1024,
            texture_height: 512,
            num_elements: 2048,
            texels_per_element: 1,
            clips: vec![
                AnimToTextureClipInfo {
                    name: "Idle".into(),
                    start_frame: 0,
                    num_frames: 45,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Walk".into(),
                    start_frame: 45,
                    num_frames: 32,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Jog".into(),
                    start_frame: 77,
                    num_frames: 24,
                    fps: 30.0,
                    looping: true,
                },
                AnimToTextureClipInfo {
                    name: "Run".into(),
                    start_frame: 101,
                    num_frames: 20,
                    fps: 30.0,
                    looping: true,
                },
            ],
        }
    }

    /// Number of texture rows consumed by a single animation frame (`RowsPerFrame`).
    #[must_use]
    pub fn rows_per_frame(&self) -> u32 {
        let w = self.texture_width.max(1);
        let total_texels = self
            .num_elements
            .max(1)
            .saturating_mul(self.texels_per_element.max(1));
        total_texels.div_ceil(w).max(1)
    }

    /// Total number of frames referenced across all clips.
    #[must_use]
    pub fn total_frames(&self) -> u32 {
        self.clips
            .iter()
            .map(|c| c.start_frame.saturating_add(c.num_frames))
            .max()
            .unwrap_or(0)
    }

    /// Minimum texture height (in rows) required to hold every frame of every clip.
    #[must_use]
    pub fn required_texture_height(&self) -> u32 {
        self.total_frames().saturating_mul(self.rows_per_frame())
    }

    /// Validates dimensions, clip definitions, and texture height bounds.
    pub fn validate(&self) -> Result<(), AnimToTextureError> {
        if self.texture_width == 0 || self.texture_height == 0 {
            return Err(AnimToTextureError::InvalidDimensions {
                width: self.texture_width,
                height: self.texture_height,
            });
        }
        if self.num_elements == 0 || self.texels_per_element == 0 {
            return Err(AnimToTextureError::InvalidElementCount {
                num_elements: self.num_elements,
                texels_per_element: self.texels_per_element,
            });
        }
        if self.clips.is_empty() {
            return Err(AnimToTextureError::EmptyClips);
        }
        for clip in &self.clips {
            if clip.num_frames == 0 {
                return Err(AnimToTextureError::EmptyClipFrames {
                    name: clip.name.clone(),
                });
            }
        }
        let required_rows = self.required_texture_height();
        if required_rows > self.texture_height {
            return Err(AnimToTextureError::AtlasHeightExceeded {
                required_rows,
                texture_height: self.texture_height,
            });
        }
        Ok(())
    }

    /// Maps `(clip_index, normalized_time, bone_or_vertex_index)` to exact texel coordinates,
    /// normalized texel-center `(u, v)` coordinates, and frame interpolation alpha.
    pub fn sample_texel(
        &self,
        clip_index: usize,
        normalized_time: f32,
        bone_or_vertex_index: u32,
    ) -> Result<AnimToTextureSample, AnimToTextureError> {
        self.sample_texel_with_offset(clip_index, normalized_time, bone_or_vertex_index, 0)
    }

    /// Maps `(clip_index, normalized_time, bone_or_vertex_index, sub_texel_offset)` to exact
    /// texel/UV coordinates for multi-texel elements (e.g. 3-texel bone transform rows).
    pub fn sample_texel_with_offset(
        &self,
        clip_index: usize,
        normalized_time: f32,
        bone_or_vertex_index: u32,
        sub_texel_offset: u32,
    ) -> Result<AnimToTextureSample, AnimToTextureError> {
        self.validate()?;

        let Some(clip) = self.clips.get(clip_index) else {
            return Err(AnimToTextureError::ClipOutOfBounds {
                clip_index,
                clip_count: self.clips.len(),
            });
        };
        if bone_or_vertex_index >= self.num_elements {
            return Err(AnimToTextureError::ElementOutOfBounds {
                index: bone_or_vertex_index,
                num_elements: self.num_elements,
            });
        }
        if sub_texel_offset >= self.texels_per_element {
            return Err(AnimToTextureError::SubTexelOutOfBounds {
                offset: sub_texel_offset,
                texels_per_element: self.texels_per_element,
            });
        }

        let clean_time = if normalized_time.is_finite() {
            normalized_time
        } else {
            0.0
        };

        let (f0_local, f1_local, frame_alpha) = if clip.looping {
            let t = clean_time.rem_euclid(1.0);
            let local_f = t * (clip.num_frames as f32);
            let f0 = (local_f.floor() as u32) % clip.num_frames;
            let f1 = (f0 + 1) % clip.num_frames;
            let alpha = if clip.num_frames <= 1 {
                0.0
            } else {
                local_f.fract().clamp(0.0, 1.0)
            };
            (f0, f1, alpha)
        } else {
            let t = clean_time.clamp(0.0, 1.0);
            let max_idx = clip.num_frames.saturating_sub(1);
            let local_f = t * (max_idx as f32);
            let f0 = (local_f.floor() as u32).min(max_idx);
            let f1 = (f0 + 1).min(max_idx);
            let alpha = if f0 == f1 {
                0.0
            } else {
                local_f.fract().clamp(0.0, 1.0)
            };
            (f0, f1, alpha)
        };

        let frame0 = clip.start_frame + f0_local;
        let frame1 = clip.start_frame + f1_local;

        let linear_texel = bone_or_vertex_index * self.texels_per_element + sub_texel_offset;
        let texel_x = linear_texel % self.texture_width;
        let row_offset = linear_texel / self.texture_width;
        let rows_per_frame = self.rows_per_frame();

        let texel_y = frame0 * rows_per_frame + row_offset;
        let next_texel_y = frame1 * rows_per_frame + row_offset;

        let u = (texel_x as f32 + 0.5) / (self.texture_width as f32);
        let v = (texel_y as f32 + 0.5) / (self.texture_height as f32);
        let next_v = (next_texel_y as f32 + 0.5) / (self.texture_height as f32);

        Ok(AnimToTextureSample {
            u,
            v,
            next_v,
            texel_x,
            texel_y,
            next_texel_y,
            frame0,
            frame1,
            frame_alpha,
        })
    }
}

// ============================================================================
// MassCity FeelSpec Knobs
// ============================================================================

/// Live-tunable simulation parameters for `MassCity` traffic signals and VAT crowd batching.
#[derive(Resource, Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct MassCityFeelSpec {
    /// Green phase duration in seconds (at 60 Hz simulation ticks).
    pub green_phase_duration_s: f32,
    /// Protected left-turn green duration in seconds.
    pub left_turn_duration_s: f32,
    /// Yellow clearance interval in seconds.
    pub yellow_clearance_duration_s: f32,
    /// Mandatory all-red safety clearance interval in seconds.
    pub mandatory_all_red_duration_s: f32,
    /// Pedestrian scramble walk duration in seconds.
    pub pedestrian_scramble_duration_s: f32,
    /// Comfortable deceleration used for stop-line braking & dilemma zone evaluation (`m/s^2`).
    pub stop_line_comfort_decel_mps2: f32,
    /// Driver perception/reaction time margin (`s`).
    pub stop_line_reaction_time_s: f32,
    /// Emergency preemption lookahead window (`s`).
    pub emergency_preempt_lookahead_s: f32,
    /// Distance at which Tier 2 VAT crowd proxies finish stipple LOD fade (`m`).
    pub vat_crowd_lod_fade_distance_m: f32,
    /// Spatial radius within which adjacent pedestrians are de-duplicated (`m`).
    pub vat_neighbor_dedup_radius_m: f32,
    /// Base VAT walk cycle frequency (`Hz`).
    pub vat_walk_cycle_hz: f32,
}

impl Default for MassCityFeelSpec {
    fn default() -> Self {
        Self {
            green_phase_duration_s: 3.0,
            left_turn_duration_s: 1.5,
            yellow_clearance_duration_s: 0.75,
            mandatory_all_red_duration_s: 0.5,
            pedestrian_scramble_duration_s: 2.0,
            stop_line_comfort_decel_mps2: 3.0,
            stop_line_reaction_time_s: 0.35,
            emergency_preempt_lookahead_s: 8.0,
            vat_crowd_lod_fade_distance_m: 260.0,
            vat_neighbor_dedup_radius_m: 4.0,
            vat_walk_cycle_hz: 1.05,
        }
    }
}

impl MassCityFeelSpec {
    /// Converts this feel spec into a [`TrafficSignalConfig`] assuming a fixed tick rate `tick_hz`.
    #[must_use]
    pub fn to_traffic_signal_config(&self, tick_hz: f32) -> TrafficSignalConfig {
        let hz = tick_hz.max(1.0);
        let to_ticks = |secs: f32| -> u32 { (secs.max(0.01) * hz).round().max(1.0) as u32 };
        TrafficSignalConfig {
            north_south_green_ticks: to_ticks(self.green_phase_duration_s),
            north_south_left_ticks: to_ticks(self.left_turn_duration_s),
            east_west_green_ticks: to_ticks(self.green_phase_duration_s),
            east_west_left_ticks: to_ticks(self.left_turn_duration_s),
            n_approach_green_ticks: to_ticks(self.green_phase_duration_s),
            yellow_ticks: to_ticks(self.yellow_clearance_duration_s),
            mandatory_all_red_ticks: to_ticks(self.mandatory_all_red_duration_s),
            pedestrian_scramble_ticks: to_ticks(self.pedestrian_scramble_duration_s),
            max_preemption_hold_ticks: to_ticks(self.emergency_preempt_lookahead_s.max(2.0)),
            ..Default::default()
        }
    }

    /// Converts this feel spec into a [`VatCrowdBatcherConfig`].
    #[must_use]
    pub fn to_vat_batcher_config(&self, world_seed: u64) -> VatCrowdBatcherConfig {
        let fade_end = self.vat_crowd_lod_fade_distance_m.max(20.0);
        VatCrowdBatcherConfig {
            world_seed,
            neighbor_dedup_radius_m: self.vat_neighbor_dedup_radius_m.max(0.5),
            lod_fade_start_m: (fade_end * 0.77).max(10.0),
            lod_fade_end_m: fade_end,
            walk_cycle_hz: self.vat_walk_cycle_hz.max(0.2),
            ..Default::default()
        }
    }

    /// Exports live-tunable [`FeelSpecKnob`] definitions for Foreplay's Inspector and AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "mass_city.green_phase_duration_s".into(),
                intent: "Duration of primary through-traffic green signal phase".into(),
                unit: "s".into(),
                min: 1.0,
                max: 60.0,
                default_value: f64::from(self.green_phase_duration_s),
            },
            FeelSpecKnob {
                key: "mass_city.left_turn_duration_s".into(),
                intent: "Duration of protected left-turn green signal phase".into(),
                unit: "s".into(),
                min: 0.5,
                max: 30.0,
                default_value: f64::from(self.left_turn_duration_s),
            },
            FeelSpecKnob {
                key: "mass_city.yellow_clearance_duration_s".into(),
                intent: "Yellow warning interval before all-red clearance".into(),
                unit: "s".into(),
                min: 0.25,
                max: 8.0,
                default_value: f64::from(self.yellow_clearance_duration_s),
            },
            FeelSpecKnob {
                key: "mass_city.mandatory_all_red_duration_s".into(),
                intent: "Mandatory all-red safety clearance interval between conflicting movements"
                    .into(),
                unit: "s".into(),
                min: 0.1,
                max: 5.0,
                default_value: f64::from(self.mandatory_all_red_duration_s),
            },
            FeelSpecKnob {
                key: "mass_city.pedestrian_scramble_duration_s".into(),
                intent: "Duration of all-way pedestrian scramble crossing interval".into(),
                unit: "s".into(),
                min: 0.5,
                max: 30.0,
                default_value: f64::from(self.pedestrian_scramble_duration_s),
            },
            FeelSpecKnob {
                key: "mass_city.stop_line_comfort_decel_mps2".into(),
                intent: "Comfortable braking deceleration threshold at intersection stop lines"
                    .into(),
                unit: "m/s^2".into(),
                min: 1.0,
                max: 8.0,
                default_value: f64::from(self.stop_line_comfort_decel_mps2),
            },
            FeelSpecKnob {
                key: "mass_city.stop_line_reaction_time_s".into(),
                intent: "Driver reaction time margin used for stop-line dilemma zone check".into(),
                unit: "s".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.stop_line_reaction_time_s),
            },
            FeelSpecKnob {
                key: "mass_city.emergency_preempt_lookahead_s".into(),
                intent: "Emergency siren preemption hold and lookahead horizon".into(),
                unit: "s".into(),
                min: 1.0,
                max: 30.0,
                default_value: f64::from(self.emergency_preempt_lookahead_s),
            },
            FeelSpecKnob {
                key: "mass_city.vat_crowd_lod_fade_distance_m".into(),
                intent: "Distance at which Tier 2 VAT crowd instances finish stipple LOD fade"
                    .into(),
                unit: "m".into(),
                min: 40.0,
                max: 1000.0,
                default_value: f64::from(self.vat_crowd_lod_fade_distance_m),
            },
            FeelSpecKnob {
                key: "mass_city.vat_neighbor_dedup_radius_m".into(),
                intent: "Spatial radius for golden-ratio neighbor outfit de-duplication".into(),
                unit: "m".into(),
                min: 0.5,
                max: 20.0,
                default_value: f64::from(self.vat_neighbor_dedup_radius_m),
            },
            FeelSpecKnob {
                key: "mass_city.vat_walk_cycle_hz".into(),
                intent: "Base Vertex Animation Texture stride cycle frequency".into(),
                unit: "Hz".into(),
                min: 0.25,
                max: 4.0,
                default_value: f64::from(self.vat_walk_cycle_hz),
            },
        ]
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_director::{WorldDirector, WorldDirectorConfig};
    use std::collections::HashSet;

    #[test]
    fn signal_cycle_never_permits_conflicting_perpendicular_green_movements() {
        let cfg = TrafficSignalConfig {
            north_south_green_ticks: 10,
            north_south_left_ticks: 6,
            east_west_green_ticks: 10,
            east_west_left_ticks: 6,
            yellow_ticks: 4,
            mandatory_all_red_ticks: 3,
            pedestrian_scramble_ticks: 8,
            include_left_turn_phases: true,
            include_pedestrian_scramble: true,
            ..Default::default()
        };
        let mut ctrl = TrafficIntersectionController::new_four_way(1, cfg);

        let mut seen_phases = Vec::new();
        let mut prev_phase = ctrl.current_phase();
        seen_phases.push(prev_phase);

        for _ in 0..200 {
            assert!(
                !ctrl.has_conflicting_greens(),
                "conflicting green detected during phase {:?}",
                ctrl.current_phase()
            );

            // Explicitly verify North-South and East-West can never be green at the same time.
            let ns_green = ctrl.signal_aspect(CardinalApproach::North.id(), MovementKind::Through)
                == SignalAspect::Green
                || ctrl.signal_aspect(CardinalApproach::North.id(), MovementKind::LeftTurn)
                    == SignalAspect::Green;
            let ew_green = ctrl.signal_aspect(CardinalApproach::East.id(), MovementKind::Through)
                == SignalAspect::Green
                || ctrl.signal_aspect(CardinalApproach::East.id(), MovementKind::LeftTurn)
                    == SignalAspect::Green;
            assert!(
                !(ns_green && ew_green),
                "perpendicular movements were simultaneously green"
            );

            let report = ctrl.step();
            if report.phase != prev_phase {
                // Verify mandatory AllRedClearance precedes every non-yellow, non-all-red phase.
                if report.phase.is_vehicle_green()
                    || report.phase == TrafficSignalPhase::PedestrianScrambleWalk
                {
                    assert_eq!(
                        prev_phase,
                        TrafficSignalPhase::AllRedClearance,
                        "transition into {:?} skipped mandatory AllRedClearance (was {:?})",
                        report.phase,
                        prev_phase
                    );
                }
                seen_phases.push(report.phase);
                prev_phase = report.phase;
            }
        }

        assert!(seen_phases.contains(&TrafficSignalPhase::NorthSouthGreen));
        assert!(seen_phases.contains(&TrafficSignalPhase::NorthSouthLeftTurn));
        assert!(seen_phases.contains(&TrafficSignalPhase::EastWestGreen));
        assert!(seen_phases.contains(&TrafficSignalPhase::EastWestLeftTurn));
        assert!(seen_phases.contains(&TrafficSignalPhase::PedestrianScrambleWalk));
        assert!(seen_phases.contains(&TrafficSignalPhase::AllRedClearance));

        // Also verify N-approach (5-way) controller never emits conflicting greens.
        let mut five_way = TrafficIntersectionController::new_n_way(
            2,
            5,
            TrafficSignalConfig {
                n_approach_green_ticks: 5,
                yellow_ticks: 2,
                mandatory_all_red_ticks: 2,
                ..Default::default()
            },
        );
        for _ in 0..120 {
            assert!(!five_way.has_conflicting_greens());
            five_way.step();
        }
    }

    #[test]
    fn downstream_full_lane_blocks_box_entry_and_enforces_stop_line_braking() {
        let mut ctrl =
            TrafficIntersectionController::new_four_way(10, TrafficSignalConfig::default());
        // Exit lane 42 has capacity 3 and is already full (occupancy 3).
        ctrl.set_downstream_lane_state(42, 3, 3);
        // Exit lane 43 has capacity 3 with 2 occupied (1 slot free).
        ctrl.set_downstream_lane_state(43, 2, 3);

        // Even though NorthSouthGreen is active, full downstream lane 42 MUST deny box entry!
        let blocked_req = IntersectionEntryRequest::new(
            100,
            CardinalApproach::North.id(),
            MovementKind::Through,
            42,
            18.0,
            15.0,
        );
        let decision = ctrl.can_enter_intersection(&blocked_req);
        assert!(!decision.is_allowed());
        assert_eq!(
            decision.deny_reason,
            Some(IntersectionDenyReason::DownstreamLaneFull)
        );
        assert_eq!(decision.signal_aspect, SignalAspect::Green);
        assert_eq!(decision.to_virtual_lead_observation(), Some((18.0, 0.0)));
        assert!(
            decision.stopping_distance_m > 40.0,
            "stopping distance at 15 m/s should exceed 40m"
        );
        assert!(decision.required_decel_mps2 > 3.0);

        // On lane 43 (occupancy 2 < capacity 3): vehicle 101 can reserve passage.
        let ok_req_101 = IntersectionEntryRequest::new(
            101,
            CardinalApproach::North.id(),
            MovementKind::Through,
            43,
            8.0,
            10.0,
        );
        assert!(ctrl.can_enter_intersection(&ok_req_101).is_allowed());
        ctrl.reserve_intersection_passage(&ok_req_101)
            .expect("first vehicle should reserve last slot");

        // Now lane 43 has occupancy(2) + reserved(1) == capacity(3), so trailing vehicle 102
        // MUST NOT block the box!
        let blocked_req_102 = IntersectionEntryRequest::new(
            102,
            CardinalApproach::North.id(),
            MovementKind::Through,
            43,
            14.0,
            10.0,
        );
        let decision_102 = ctrl.can_enter_intersection(&blocked_req_102);
        assert!(!decision_102.is_allowed());
        assert_eq!(
            decision_102.deny_reason,
            Some(IntersectionDenyReason::DownstreamLaneFull)
        );

        // Once 101 exits the box, slot frees again.
        ctrl.release_intersection_passage(101);
        assert!(ctrl.can_enter_intersection(&blocked_req_102).is_allowed());
    }

    #[test]
    fn emergency_preemption_passes_through_yellow_and_all_red_before_emergency_green() {
        let cfg = TrafficSignalConfig {
            north_south_green_ticks: 100,
            yellow_ticks: 3,
            mandatory_all_red_ticks: 2,
            min_green_before_preempt_ticks: 0,
            ..Default::default()
        };
        let mut ctrl = TrafficIntersectionController::new_four_way(7, cfg);
        assert_eq!(ctrl.current_phase(), TrafficSignalPhase::NorthSouthGreen);

        // Advance a few ticks in NorthSouthGreen.
        ctrl.step();
        ctrl.step();
        assert_eq!(ctrl.current_phase(), TrafficSignalPhase::NorthSouthGreen);

        // Emergency siren approaches on East (id = 1)!
        ctrl.request_emergency_preemption(EmergencyPreemptionRequest::new(
            999,
            CardinalApproach::East.id(),
            4.5,
        ));

        let mut transition_trace = Vec::new();
        for _ in 0..8 {
            let r = ctrl.step();
            assert!(!ctrl.has_conflicting_greens());
            transition_trace.push(r.phase);
        }

        // Exact safety sequence: 3 ticks Yellow -> 2 ticks AllRedClearance -> ApproachGreen(East)!
        assert_eq!(
            transition_trace,
            vec![
                TrafficSignalPhase::NorthSouthYellow,
                TrafficSignalPhase::NorthSouthYellow,
                TrafficSignalPhase::NorthSouthYellow,
                TrafficSignalPhase::AllRedClearance,
                TrafficSignalPhase::AllRedClearance,
                TrafficSignalPhase::ApproachGreen(1),
                TrafficSignalPhase::ApproachGreen(1),
                TrafficSignalPhase::ApproachGreen(1),
            ]
        );
        assert_eq!(
            ctrl.signal_aspect(CardinalApproach::East.id(), MovementKind::Through),
            SignalAspect::Green
        );
        assert_eq!(
            ctrl.signal_aspect(CardinalApproach::North.id(), MovementKind::Through),
            SignalAspect::Red
        );

        // Clearing emergency preemption exits cleanly via ApproachYellow -> AllRedClearance.
        ctrl.clear_emergency_preemption(999);
        let mut exit_trace = Vec::new();
        for _ in 0..6 {
            exit_trace.push(ctrl.step().phase);
        }
        assert_eq!(
            &exit_trace[0..5],
            &[
                TrafficSignalPhase::ApproachYellow(1),
                TrafficSignalPhase::ApproachYellow(1),
                TrafficSignalPhase::ApproachYellow(1),
                TrafficSignalPhase::AllRedClearance,
                TrafficSignalPhase::AllRedClearance,
            ]
        );
        assert!(exit_trace[5].is_vehicle_green());
    }

    #[test]
    fn vat_crowd_instance_is_exactly_64_bytes() {
        assert_eq!(std::mem::size_of::<VatCrowdInstance>(), 64);
        assert_eq!(std::mem::align_of::<VatCrowdInstance>(), 16);

        let inst = VatCrowdInstance::default();
        assert_eq!(inst.to_le_bytes().len(), 64);
    }

    #[test]
    fn vat_crowd_batcher_packs_2000_pedestrians_deterministically() {
        let mut director = WorldDirector::new(WorldDirectorConfig {
            max_promotions_per_tick: 4096,
            max_demotions_per_tick: 4096,
            ..Default::default()
        });

        // Place 2,000 pedestrians inside the Tier2InstancedProxy ring (105m..215m from origin).
        for i in 0..2_000_u32 {
            let ring_z = -110.0 - ((i % 100) as f32) * 0.9;
            let x = ((i / 100) as f32 - 10.0) * 3.0;
            let id = director.spawn_actor("city_pedestrian", Vec3::new(x, 0.0, ring_z), None);
            if let Some(actor) = director.actor_mut(id) {
                actor.velocity = Vec3::new(0.0, 0.0, 1.45);
                actor.yaw = 0.0;
            }
        }

        let obs = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);
        let report = director.step(&[obs], 1.0 / 60.0);
        assert_eq!(
            report.tier_counts[DirectorTier::Tier2InstancedProxy.as_usize()],
            2_000
        );

        let mut batcher_a = VatCrowdBatcher::default();
        let mut batcher_b = VatCrowdBatcher::default();

        batcher_a.pack_from_world_director(&director, &[obs], 1.0 / 60.0);
        batcher_b.pack_from_world_director(&director, &[obs], 1.0 / 60.0);

        assert_eq!(batcher_a.instance_count(), 2_000);
        assert_eq!(batcher_a.instances(), batcher_b.instances());
        assert_eq!(batcher_a.to_gpu_bytes().len(), 2_000 * 64);

        for inst in batcher_a.instances() {
            assert_eq!(inst.vat_clip_row, VatCrowdAnimState::Walk.vat_row());
            assert!((0.0..1.0).contains(&inst.vat_frame_phase));
            assert!((0.0..1.0).contains(&inst.prev_frame_phase));
            assert!(inst.lod_dither >= 0.0 && inst.lod_dither <= 1.0);
            assert!(inst.scale > 0.8 && inst.scale < 1.2);
            assert_eq!(inst.color_tint_rgba8[3], 255);
        }
    }

    #[test]
    fn neighbor_modular_appearance_variety_prevents_adjacent_clones() {
        let catalog = ModularCrowdCatalog::default();
        let seed = 0x5555_1234_9876_ABCD;

        // Direct neighbor de-duplication guarantee.
        let first = generate_modular_crowd_appearance(seed, 1, &catalog, &[]);
        let second = generate_modular_crowd_appearance(seed, 2, &catalog, &[first]);
        let third = generate_modular_crowd_appearance(seed, 3, &catalog, &[first, second]);
        assert_ne!(first.packed_bits, second.packed_bits);
        assert_ne!(first.packed_bits, third.packed_bits);
        assert_ne!(second.packed_bits, third.packed_bits);

        // Dense 10x10 plaza grid (100 pedestrians spaced 1.5m apart, dedup radius 4.0m):
        // verify zero identical appearances within neighbor_dedup_radius_m and high diversity.
        let mut agents = Vec::with_capacity(100);
        for gx in 0..10 {
            for gz in 0..10 {
                let id = (gx * 10 + gz + 1) as u64;
                agents.push(MassCrowdAgent::from_kinematics(
                    id,
                    Vec3::new(gx as f32 * 1.5, 0.0, gz as f32 * 1.5),
                    Vec3::new(1.2, 0.0, 0.0),
                    0.0,
                ));
            }
        }

        let mut batcher = VatCrowdBatcher::default();
        let packed = batcher.pack_agents(&agents, &[], 1.0 / 60.0);
        assert_eq!(packed.len(), 100);

        let dedup_r2 = 4.0_f32 * 4.0_f32;
        let mut unique_bits = HashSet::new();
        for (i, inst_i) in packed.iter().enumerate() {
            unique_bits.insert(inst_i.modular_appearance_bits);
            let pos_i = Vec3::from_array(inst_i.position_xyz);
            for (j, inst_j) in packed.iter().enumerate().skip(i + 1) {
                let pos_j = Vec3::from_array(inst_j.position_xyz);
                if pos_i.distance_squared(pos_j) <= dedup_r2 {
                    assert_ne!(
                        inst_i.modular_appearance_bits, inst_j.modular_appearance_bits,
                        "adjacent pedestrians {i} and {j} appeared as clones"
                    );
                }
            }
        }
        assert!(
            unique_bits.len() >= 95,
            "expected >= 95 unique appearances in 100-person plaza, got {}",
            unique_bits.len()
        );

        // Verify MassCityFeelSpec exports valid FeelSpecKnobs.
        let spec = MassCityFeelSpec::default();
        let knobs = spec.to_feel_spec_knobs();
        assert!(knobs.len() >= 10);
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "mass_city.mandatory_all_red_duration_s")
        );
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "mass_city.vat_neighbor_dedup_radius_m")
        );
    }

    #[test]
    fn yellow_dilemma_zone_and_conflicting_box_reservation_checks() {
        let cfg = TrafficSignalConfig {
            north_south_green_ticks: 2,
            yellow_ticks: 4,
            mandatory_all_red_ticks: 2,
            ..Default::default()
        };
        let mut ctrl = TrafficIntersectionController::new_four_way(21, cfg);
        ctrl.set_downstream_lane_state(1, 0, 5);
        ctrl.set_downstream_lane_state(2, 0, 5);

        // Vehicle 50 enters box on North -> South while green.
        let north_veh = IntersectionEntryRequest::new(
            50,
            CardinalApproach::North.id(),
            MovementKind::Through,
            1,
            2.0,
            12.0,
        );
        ctrl.reserve_intersection_passage(&north_veh)
            .expect("north vehicle enters on green");
        assert_eq!(ctrl.active_reservation_count(), 1);

        // Advance into NorthSouthYellow (2 ticks -> Yellow).
        ctrl.step();
        let report = ctrl.step();
        assert_eq!(report.phase, TrafficSignalPhase::NorthSouthYellow);

        // Far vehicle (40m away at 10 m/s -> stopping distance ~ 20.17m) MUST stop on Yellow!
        let far_yellow = IntersectionEntryRequest::new(
            51,
            CardinalApproach::North.id(),
            MovementKind::Through,
            1,
            40.0,
            10.0,
        );
        let far_dec = ctrl.can_enter_intersection(&far_yellow);
        assert!(!far_dec.is_allowed());
        assert_eq!(
            far_dec.deny_reason,
            Some(IntersectionDenyReason::SignalYellowMustStop)
        );
        assert_eq!(far_dec.to_virtual_lead_observation(), Some((40.0, 0.0)));

        // Close vehicle (5m away at 12 m/s -> stopping distance ~ 28.2m) is past point of no
        // return inside dilemma zone and cleared when exit lane is free.
        let dilemma_yellow = IntersectionEntryRequest::new(
            52,
            CardinalApproach::North.id(),
            MovementKind::Through,
            1,
            5.0,
            12.0,
        );
        assert!(ctrl.can_enter_intersection(&dilemma_yellow).is_allowed());

        // Advance until NorthSouthLeftTurn turns green while vehicle 50 is STILL stuck in box!
        while ctrl.current_phase() != TrafficSignalPhase::NorthSouthLeftTurn {
            ctrl.step();
        }
        let conflicting_left = IntersectionEntryRequest::new(
            53,
            CardinalApproach::South.id(),
            MovementKind::LeftTurn,
            2,
            4.0,
            8.0,
        );
        let conflict_dec = ctrl.can_enter_intersection(&conflicting_left);
        assert!(!conflict_dec.is_allowed());
        assert_eq!(
            conflict_dec.deny_reason,
            Some(IntersectionDenyReason::ConflictingActiveReservation)
        );

        // Once vehicle 50 clears the box, left-turn vehicle 53 is permitted.
        ctrl.release_intersection_passage(50);
        assert!(ctrl.can_enter_intersection(&conflicting_left).is_allowed());
    }

    #[test]
    fn emergency_preemption_interrupting_pedestrian_scramble_passes_through_all_red() {
        let cfg = TrafficSignalConfig {
            north_south_green_ticks: 2,
            east_west_green_ticks: 2,
            yellow_ticks: 1,
            mandatory_all_red_ticks: 2,
            pedestrian_scramble_ticks: 30,
            include_left_turn_phases: false,
            include_pedestrian_scramble: true,
            ..Default::default()
        };
        let mut ctrl = TrafficIntersectionController::new_four_way(33, cfg);

        while ctrl.current_phase() != TrafficSignalPhase::PedestrianScrambleWalk {
            ctrl.step();
        }
        assert_eq!(
            ctrl.signal_aspect(0, MovementKind::PedestrianCrosswalk),
            SignalAspect::Walk
        );

        // Siren approaches on West (id = 3) during pedestrian scramble.
        ctrl.request_emergency_preemption(EmergencyPreemptionRequest::new(
            777,
            CardinalApproach::West.id(),
            3.0,
        ));

        let p1 = ctrl.step().phase;
        let p2 = ctrl.step().phase;
        let p3 = ctrl.step().phase;
        assert_eq!(p1, TrafficSignalPhase::AllRedClearance);
        assert_eq!(p2, TrafficSignalPhase::AllRedClearance);
        assert_eq!(p3, TrafficSignalPhase::ApproachGreen(3));
        assert_eq!(
            ctrl.signal_aspect(0, MovementKind::PedestrianCrosswalk),
            SignalAspect::DontWalk
        );
    }

    #[test]
    fn vat_crowd_lod_dither_and_clip_crossfade_progression() {
        let spec = MassCityFeelSpec::default();
        let mut batcher = VatCrowdBatcher::new(
            spec.to_vat_batcher_config(0xDEAD_BEEF),
            ModularCrowdCatalog::default(),
        );
        let obs = DirectorObserver::new(1, Vec3::ZERO, -Vec3::Z);

        // Agent starts Idle near fade start (150m -> dither 1.0), then transitions to Run
        // inside fade band (230m -> dither ~0.5).
        let agent_idle = MassCrowdAgent {
            actor_id: 42,
            position: Vec3::new(0.0, 0.0, -150.0),
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            scale: 1.0,
            anim_state: VatCrowdAnimState::Idle,
            appearance_seed: 42,
        };
        let frame1 = batcher.pack_agents(&[agent_idle], &[obs], 1.0 / 60.0);
        assert_eq!(frame1[0].vat_clip_row, VatCrowdAnimState::Idle.vat_row());
        assert!((frame1[0].lod_dither - 1.0).abs() < 1e-4);

        let agent_run = MassCrowdAgent {
            position: Vec3::new(0.0, 0.0, -230.0),
            velocity: Vec3::new(0.0, 0.0, -5.5),
            anim_state: VatCrowdAnimState::Run,
            ..agent_idle
        };
        let frame2 = batcher.pack_agents(&[agent_run], &[obs], 1.0 / 60.0);
        assert_eq!(frame2[0].vat_clip_row, VatCrowdAnimState::Run.vat_row());
        assert_eq!(
            frame2[0].prev_vat_clip_row,
            VatCrowdAnimState::Idle.vat_row()
        );
        assert!(frame2[0].clip_blend_alpha > 0.0 && frame2[0].clip_blend_alpha < 1.0);
        assert!(frame2[0].lod_dither > 0.1 && frame2[0].lod_dither < 0.9);
    }

    #[test]
    fn crowd_data_asset_resolves_compatible_non_clipping_outfits_and_rejects_mismatches() {
        let asset = CrowdCharacterDataAsset::default();
        let compat = &asset.compatibility;

        let mut seen_genders = HashSet::new();
        let mut seen_weights = HashSet::new();
        for i in 0..400_u64 {
            let resolved = asset.resolve_character(0xC00D_1234, i + 1);
            compat
                .validate_selection(&resolved.selection)
                .expect("deterministic character selection must strictly obey compatibility");
            seen_genders.insert(resolved.selection.gender);
            seen_weights.insert(resolved.selection.body_weight);
            assert!(resolved.height_scale > 0.85 && resolved.height_scale < 1.15);
            assert!((0.0..=1.0).contains(&resolved.skin.melanin));
            assert!((0.0..=1.0).contains(&resolved.skin.redness));
            assert!((0.05..=1.0).contains(&resolved.skin.roughness));

            // Feminine skeletons must never receive masculine facial hair.
            if resolved.selection.gender == CrowdSkeletonGender::Feminine {
                assert_eq!(resolved.facial_hair_id, "None");
            }
        }
        assert_eq!(seen_genders.len(), 2);
        assert_eq!(seen_weights.len(), 3);

        // Explicit negative checks for gender, body weight, facial hair, and torso clipping:
        let base_fem = CrowdCharacterSelection {
            gender: CrowdSkeletonGender::Feminine,
            body_weight: CrowdBodyWeight::Normal,
            head_idx: 0,
            top_idx: 0,         // buttonDown (unisex)
            bottom_idx: 4,      // skirt (feminine)
            shoes_idx: 2,       // dressFlats (feminine)
            hair_idx: 0,        // Hair_M_BobCurly (feminine)
            facial_hair_idx: 0, // None
            accessory_idx: 6,   // f_nrw_backpackA (feminine + normal)
            scale_factor_idx: 0,
        };
        assert!(compat.validate_selection(&base_fem).is_ok());

        // 1. Feminine + beard -> FacialHairUnsupportedForGender
        let fem_beard = CrowdCharacterSelection {
            facial_hair_idx: 1, // Beard_S_Full
            ..base_fem
        };
        assert!(matches!(
            compat.validate_selection(&fem_beard),
            Err(CrowdOutfitConflict::FacialHairUnsupportedForGender { .. })
        ));

        // 2. Feminine + masculine tie top -> GenderMismatch
        let fem_tie = CrowdCharacterSelection {
            top_idx: 9, // buttonDown_tie
            ..base_fem
        };
        assert!(matches!(
            compat.validate_selection(&fem_tie),
            Err(CrowdOutfitConflict::GenderMismatch {
                slot: CrowdGarmentSlot::Top,
                ..
            })
        ));

        // 3. Overweight feminine + Normalweight backpack -> BodyWeightMismatch
        let wrong_weight_pack = CrowdCharacterSelection {
            body_weight: CrowdBodyWeight::Overweight,
            ..base_fem
        };
        assert!(matches!(
            compat.validate_selection(&wrong_weight_pack),
            Err(CrowdOutfitConflict::BodyWeightMismatch {
                slot: CrowdGarmentSlot::Accessory,
                ..
            })
        ));

        // 4. Bulky blazer + torso backpack -> AccessoryTorsoClipping
        let blazer_clip = CrowdCharacterSelection {
            top_idx: 1, // buttonDown_blazer (blocks_backpack_strap = true)
            ..base_fem
        };
        assert!(matches!(
            compat.validate_selection(&blazer_clip),
            Err(CrowdOutfitConflict::AccessoryTorsoClipping { .. })
        ));
    }

    #[test]
    fn crowd_skin_melanin_clamping_atlas_uv_and_albedo_gradient() {
        let fair = CrowdSkinMelanin::new(-0.5, 0.2, 0.4);
        assert_eq!(fair.melanin, 0.0);
        assert_eq!(fair.redness, 0.2);

        let dark = CrowdSkinMelanin::new(1.5, 0.2, 0.4);
        assert_eq!(dark.melanin, 1.0);

        let fair_rgb = fair.to_skin_rgba8();
        let dark_rgb = dark.to_skin_rgba8();
        assert!(fair_rgb[0] > dark_rgb[0]);
        assert!(fair_rgb[1] > dark_rgb[1]);
        assert!(fair_rgb[2] > dark_rgb[2]);

        let uv = CrowdSkinMelanin::new(0.68, 0.44, 0.5).to_atlas_uv();
        let roundtrip = CrowdSkinMelanin::from_atlas_uv(uv[0], uv[1], 0.5);
        assert!((roundtrip.melanin - 0.68).abs() < 1e-6);
        assert!((roundtrip.redness - 0.44).abs() < 1e-6);
    }

    #[test]
    fn anim_to_texture_atlas_layout_maps_wrapped_rows_uvs_and_interpolation_alpha() {
        let layout = AnimToTextureAtlasLayout::city_sample_crowd_bone_preset();
        layout
            .validate()
            .expect("default bone preset must be valid");
        // 128 bones * 3 texels/bone = 384 texels across width 256 -> 2 rows per frame!
        assert_eq!(layout.rows_per_frame(), 2);
        assert_eq!(layout.total_frames(), 213);
        assert_eq!(layout.required_texture_height(), 426);

        // Clip 1 ("Walk": start_frame = 45, num_frames = 32, looping = true).
        // Normalized time 0.5 / 32.0 => exactly halfway between local frame 0 (global 45) and 1 (global 46).
        let t_half_frame = 0.5 / 32.0;
        // Bone index 90 -> linear_texel = 90 * 3 = 270 -> wraps onto row_offset = 1, texel_x = 14!
        let sample = layout
            .sample_texel(1, t_half_frame, 90)
            .expect("wrapped bone sample must succeed");
        assert_eq!(sample.frame0, 45);
        assert_eq!(sample.frame1, 46);
        assert!((sample.frame_alpha - 0.5).abs() < 1e-4);
        assert_eq!(sample.texel_x, 14);
        assert_eq!(sample.texel_y, 45 * 2 + 1);
        assert_eq!(sample.next_texel_y, 46 * 2 + 1);
        assert!((sample.u - (14.5 / 256.0)).abs() < 1e-6);
        assert!((sample.v - (91.5 / 512.0)).abs() < 1e-6);
        assert!((sample.next_v - (93.5 / 512.0)).abs() < 1e-6);

        // Verify looping wrap-around at final frame (local frame 31.5 -> wraps to frame 45).
        let wrap_sample = layout
            .sample_texel(1, 31.5 / 32.0, 0)
            .expect("loop wrap sample must succeed");
        assert_eq!(wrap_sample.frame0, 45 + 31);
        assert_eq!(wrap_sample.frame1, 45);
        assert!((wrap_sample.frame_alpha - 0.5).abs() < 1e-4);

        // Integration check with VatCrowdBatcher instance.
        let mut batcher = VatCrowdBatcher::default();
        let agent = MassCrowdAgent::from_kinematics(7, Vec3::ZERO, Vec3::new(0.0, 0.0, 1.5), 0.0);
        let packed = batcher.pack_agents(&[agent], &[], 1.0 / 60.0);
        let vat_uv = packed[0]
            .sample_vat_uv(&layout, 10)
            .expect("instance VAT lookup must succeed");
        assert!((0.0..=1.0).contains(&vat_uv.u));
        assert!((0.0..=1.0).contains(&vat_uv.v));
        assert_eq!(
            VatCrowdBatcher::sample_instance_vat_uv(&packed[0], &layout, 10).expect("helper match"),
            vat_uv
        );

        // Bounds error checks.
        assert!(matches!(
            layout.sample_texel(99, 0.0, 0),
            Err(AnimToTextureError::ClipOutOfBounds { .. })
        ));
        assert!(matches!(
            layout.sample_texel(0, 0.0, 128),
            Err(AnimToTextureError::ElementOutOfBounds { .. })
        ));
    }
}
