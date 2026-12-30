// SPDX-License-Identifier: MPL-2.0
//! RAGE-Surpassing 3-Tier Macro-to-Micro Urban Traffic Simulation (`foreplay-core::gpu_traffic_tiers`).
//!
//! Deterministic 120 Hz urban traffic solver with three seamlessly coupled fidelity tiers
//! around the player, using hysteresis bands to prevent tier-boundary thrashing and
//! exact state projection to guarantee zero-pop position/velocity continuity:
//!
//! - **Tier 0 (`MacroFlow`):** Lightweight Godunov/LWR continuum density & wave-flux advection
//!   along lane segments at O(1) per cell, with red-light queue accumulation and green-wave discharge.
//! - **Tier 1 (`MesoIdm`):** Intelligent Driver Model (IDM) longitudinal car-following, red/yellow
//!   traffic-signal braking, MOBIL safe lane-change evaluation, and wet-asphalt grip scaling.
//! - **Tier 2 (`MicroPhysics`):** Full 4-wheel suspension spring-damper, load-transfer pitch/roll,
//!   wheel-spin, and bicycle steering dynamics synchronized seamlessly with `MesoIdm`.
//!
//! Exports dense 64-byte column-major `GpuVehicleInstance` transforms for GPU instancing and
//! computes a canonical 64-bit FNV-1a `state_digest()` for bit-exact lockstep verification.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Canonical fixed simulation frequency (120 Hz).
pub const TRAFFIC_SIM_HZ: f32 = 120.0;

/// Canonical fixed timestep (`1 / 120` s).
pub const TRAFFIC_FIXED_DT: f32 = 1.0 / TRAFFIC_SIM_HZ;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const TAU: f32 = core::f32::consts::TAU;

/// Simulation fidelity tier for an urban traffic vehicle.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum TrafficTier {
    /// Tier 0: Lightweight continuum density / wave-flux advection (distant traffic).
    #[default]
    MacroFlow = 0,
    /// Tier 1: Intelligent Driver Model (IDM) car-following + MOBIL lane changes (mid-range).
    MesoIdm = 1,
    /// Tier 2: Full 4-wheel suspension, wheel-spin, and steer dynamics (near player).
    MicroPhysics = 2,
}

/// Traffic light signal phase controlling a lane's stop line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalPhase {
    #[default]
    Green,
    Yellow,
    Red,
}

/// Configuration for tier hysteresis distances, IDM/MOBIL tuning, macro flow, and micro chassis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrafficTierConfig {
    /// Distance (m) within which a `MesoIdm` vehicle promotes to `MicroPhysics`.
    pub micro_promote_m: f32,
    /// Distance (m) beyond which a `MicroPhysics` vehicle demotes to `MesoIdm`.
    pub micro_demote_m: f32,
    /// Distance (m) within which a `MacroFlow` vehicle promotes to `MesoIdm`.
    pub meso_promote_m: f32,
    /// Distance (m) beyond which a `MesoIdm` vehicle demotes to `MacroFlow`.
    pub meso_demote_m: f32,

    /// IDM desired time headway `T` (seconds).
    pub idm_desired_headway_s: f32,
    /// IDM minimum bumper-to-bumper jam gap `s0` (meters).
    pub idm_min_gap_m: f32,
    /// IDM maximum free-road acceleration `a` (m/s²).
    pub idm_max_accel_mps2: f32,
    /// IDM comfortable braking deceleration `b` (m/s²).
    pub idm_comfort_decel_mps2: f32,
    /// IDM emergency braking deceleration limit (m/s²).
    pub idm_max_decel_mps2: f32,
    /// IDM acceleration exponent `delta`.
    pub idm_delta: f32,

    /// MOBIL politeness factor `p` in `[0, 1]`.
    pub mobil_politeness: f32,
    /// MOBIL minimum net acceleration gain threshold (m/s²).
    pub mobil_threshold_mps2: f32,
    /// MOBIL maximum safe braking imposed on new follower (m/s²).
    pub mobil_safe_decel_mps2: f32,
    /// Lateral lane-change centering speed (m/s).
    pub lane_change_rate_mps: f32,
    /// Standard lane width (m).
    pub lane_width_m: f32,

    /// Tier 0 macro cell length (m).
    pub macro_cell_length_m: f32,
    /// Tier 0 macro jam density (vehicles/m).
    pub macro_jam_density_vpm: f32,

    /// Tier 2 wheel radius (m).
    pub wheel_radius_m: f32,
    /// Tier 2 wheelbase length (m).
    pub wheelbase_m: f32,
    /// Tier 2 suspension stiffness (1/s² normalized).
    pub suspension_stiffness: f32,
    /// Tier 2 suspension damping (1/s normalized).
    pub suspension_damping: f32,
    /// Tier 2 maximum suspension travel (m).
    pub suspension_max_travel_m: f32,
}

impl Default for TrafficTierConfig {
    fn default() -> Self {
        Self {
            micro_promote_m: 65.0,
            micro_demote_m: 80.0,
            meso_promote_m: 260.0,
            meso_demote_m: 300.0,
            idm_desired_headway_s: 1.5,
            idm_min_gap_m: 2.5,
            idm_max_accel_mps2: 2.4,
            idm_comfort_decel_mps2: 3.0,
            idm_max_decel_mps2: 8.5,
            idm_delta: 4.0,
            mobil_politeness: 0.35,
            mobil_threshold_mps2: 0.30,
            mobil_safe_decel_mps2: 3.5,
            lane_change_rate_mps: 1.8,
            lane_width_m: 3.5,
            macro_cell_length_m: 50.0,
            macro_jam_density_vpm: 0.14,
            wheel_radius_m: 0.34,
            wheelbase_m: 2.75,
            suspension_stiffness: 32.0,
            suspension_damping: 6.5,
            suspension_max_travel_m: 0.14,
        }
    }
}

impl TrafficTierConfig {
    /// Ensures hysteresis thresholds remain monotonically ordered (`micro_promote <= micro_demote <= meso_promote <= meso_demote`).
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.micro_promote_m = self.micro_promote_m.max(1.0);
        self.micro_demote_m = self.micro_demote_m.max(self.micro_promote_m);
        self.meso_promote_m = self.meso_promote_m.max(self.micro_demote_m);
        self.meso_demote_m = self.meso_demote_m.max(self.meso_promote_m);
        self.idm_desired_headway_s = self.idm_desired_headway_s.max(0.2);
        self.idm_min_gap_m = self.idm_min_gap_m.max(0.5);
        self.idm_max_accel_mps2 = self.idm_max_accel_mps2.max(0.2);
        self.idm_comfort_decel_mps2 = self.idm_comfort_decel_mps2.max(0.5);
        self.idm_max_decel_mps2 = self.idm_max_decel_mps2.max(self.idm_comfort_decel_mps2);
        self.macro_cell_length_m = self.macro_cell_length_m.max(5.0);
        self.macro_jam_density_vpm = self.macro_jam_density_vpm.max(0.02);
        self.wheel_radius_m = self.wheel_radius_m.max(0.1);
        self.wheelbase_m = self.wheelbase_m.max(0.5);
        self
    }
}

/// Directed urban traffic lane with signal state and Tier 0 continuum density cells.
#[derive(Clone, Debug, PartialEq)]
pub struct TrafficLane {
    /// Unique lane identifier.
    pub id: u32,
    /// World-space lane start point (m, +Y up).
    pub origin: Vec3,
    /// Unit forward direction vector along the lane.
    pub direction: Vec3,
    /// Total lane length (m).
    pub length: f32,
    /// Posted speed limit (m/s).
    pub speed_limit_mps: f32,
    /// Current traffic signal phase at `stop_line_s`.
    pub signal_phase: SignalPhase,
    /// Arc-length position of the signal stop line along the lane (m).
    pub stop_line_s: f32,
    /// Optional adjacent left lane ID for MOBIL lane changes.
    pub left_neighbor: Option<u32>,
    /// Optional adjacent right lane ID for MOBIL lane changes.
    pub right_neighbor: Option<u32>,
    /// Optional downstream continuation lane ID; if `None`, vehicles wrap around the lane.
    pub next_lane: Option<u32>,
    /// Tier 0 MacroFlow cell densities (vehicles/m).
    pub macro_cells: Vec<f32>,
    /// Cumulative Tier 0 macroscopic vehicle flux passed through this lane.
    pub macro_flux_accum: f32,
}

impl TrafficLane {
    /// Creates a new straight traffic lane with initialized Tier 0 macro cells.
    #[must_use]
    pub fn new(id: u32, origin: Vec3, direction: Vec3, length: f32, speed_limit_mps: f32) -> Self {
        let dir = if direction.length_squared() > 1e-8 {
            direction.normalize()
        } else {
            Vec3::X
        };
        let len = length.max(10.0);
        let cell_count = ((len / 50.0).ceil() as usize).max(2);
        Self {
            id,
            origin,
            direction: dir,
            length: len,
            speed_limit_mps: speed_limit_mps.max(1.0),
            signal_phase: SignalPhase::Green,
            stop_line_s: (len - 5.0).max(0.0),
            left_neighbor: None,
            right_neighbor: None,
            next_lane: None,
            macro_cells: vec![0.02; cell_count],
            macro_flux_accum: 0.0,
        }
    }

    /// Right-hand lateral unit axis perpendicular to `direction` in the horizontal XZ plane.
    #[inline]
    #[must_use]
    pub fn right_axis(&self) -> Vec3 {
        let r = self.direction.cross(Vec3::Y);
        if r.length_squared() > 1e-8 {
            r.normalize()
        } else {
            Vec3::Z
        }
    }

    /// Heading angle (radians) in the XZ plane (`atan2(dir.x, dir.z)`).
    #[inline]
    #[must_use]
    pub fn heading_rad(&self) -> f32 {
        libm::atan2f(self.direction.x, self.direction.z)
    }

    /// Computes world-space position from longitudinal arc-length `s_pos` and `lateral_offset`.
    #[inline]
    #[must_use]
    pub fn world_pos(&self, s_pos: f32, lateral_offset: f32) -> Vec3 {
        self.origin + self.direction * s_pos + self.right_axis() * lateral_offset
    }

    /// Projects a world-space position onto `(s_pos, lateral_offset)` in this lane's local frame.
    #[inline]
    #[must_use]
    pub fn project_pos(&self, pos: Vec3) -> (f32, f32) {
        let rel = pos - self.origin;
        let s = rel.dot(self.direction);
        let lat = rel.dot(self.right_axis());
        (s, lat)
    }

    /// Total integrated Tier 0 macroscopic vehicle count across all cells in this lane.
    #[must_use]
    pub fn macro_vehicle_count(&self) -> f32 {
        if self.macro_cells.is_empty() {
            return 0.0;
        }
        let cell_len = self.length / self.macro_cells.len() as f32;
        self.macro_cells.iter().copied().sum::<f32>() * cell_len
    }

    /// Samples local Tier 0 continuum density (vehicles/m) at arc-length `s_pos`.
    #[must_use]
    pub fn sample_macro_density(&self, s_pos: f32) -> f32 {
        if self.macro_cells.is_empty() {
            return 0.0;
        }
        let norm = (s_pos / self.length).clamp(0.0, 0.999_999);
        let idx = ((norm * self.macro_cells.len() as f32) as usize).min(self.macro_cells.len() - 1);
        self.macro_cells[idx]
    }
}

/// Full 4-wheel suspension, wheel-spin, and steering state for Tier 2 (`MicroPhysics`) vehicles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicroPhysicsState {
    /// World-space chassis center position (m).
    pub world_pos: Vec3,
    /// World-space chassis linear velocity (m/s).
    pub world_vel: Vec3,
    /// Yaw heading angle in XZ plane (radians).
    pub heading_rad: f32,
    /// Front-axle steering angle (radians).
    pub steer_angle_rad: f32,
    /// Individual wheel spin angles `[FL, FR, RL, RR]` in `[0, 2π)`.
    pub wheel_spin_rad: [f32; 4],
    /// Normalized spring compression `[FL, FR, RL, RR]` in `[0.0, 1.0]`.
    pub wheel_compression: [f32; 4],
    /// Spring compression velocity `[FL, FR, RL, RR]` (1/s).
    pub wheel_compression_vel: [f32; 4],
    /// Chassis pitch angle from longitudinal load transfer (radians).
    pub pitch_rad: f32,
    /// Chassis roll angle from lateral load transfer (radians).
    pub roll_rad: f32,
}

impl Default for MicroPhysicsState {
    fn default() -> Self {
        Self {
            world_pos: Vec3::ZERO,
            world_vel: Vec3::ZERO,
            heading_rad: 0.0,
            steer_angle_rad: 0.0,
            wheel_spin_rad: [0.0; 4],
            wheel_compression: [0.35; 4],
            wheel_compression_vel: [0.0; 4],
            pitch_rad: 0.0,
            roll_rad: 0.0,
        }
    }
}

/// Single urban traffic vehicle simulated seamlessly across `MacroFlow`, `MesoIdm`, and `MicroPhysics`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrafficVehicle {
    /// Unique deterministic vehicle identifier.
    pub id: u32,
    /// Current active fidelity tier.
    pub tier: TrafficTier,
    /// Current lane identifier.
    pub lane_id: u32,
    /// Longitudinal arc-length position along the lane (m).
    pub s_pos: f32,
    /// Forward speed (m/s).
    pub speed_mps: f32,
    /// Longitudinal acceleration (m/s²).
    pub accel_mps2: f32,
    /// Lateral offset from lane centerline (m, +right / -left).
    pub lateral_offset: f32,
    /// Road-tire grip multiplier in `[0.15, 1.0]` (`1.0` = dry asphalt, `< 1.0` = wet/slick).
    pub wet_grip_factor: f32,
    /// Mean normalized 4-wheel suspension compression in `[0.0, 1.0]`.
    pub suspension_compression: f32,
    /// Whether brake lights are illuminated this tick.
    pub brake_light: bool,
    /// Desired cruise speed (m/s, clamped to lane speed limit).
    pub desired_speed_mps: f32,
    /// Bumper-to-bumper vehicle length (m).
    pub length_m: f32,
    /// World-space position kept synchronized across all tiers.
    pub world_pos: Vec3,
    /// World-space linear velocity kept synchronized across all tiers.
    pub world_vel: Vec3,
    /// Tier 2 4-wheel dynamics state.
    pub micro: MicroPhysicsState,
}

impl TrafficVehicle {
    /// Constructs a new traffic vehicle placed on `lane_id` at `s_pos`.
    #[must_use]
    pub fn new(id: u32, lane_id: u32, s_pos: f32, speed_mps: f32) -> Self {
        Self {
            id,
            tier: TrafficTier::MacroFlow,
            lane_id,
            s_pos,
            speed_mps: speed_mps.max(0.0),
            accel_mps2: 0.0,
            lateral_offset: 0.0,
            wet_grip_factor: 1.0,
            suspension_compression: 0.35,
            brake_light: false,
            desired_speed_mps: 16.0,
            length_m: 4.5,
            world_pos: Vec3::ZERO,
            world_vel: Vec3::ZERO,
            micro: MicroPhysicsState::default(),
        }
    }
}

/// Dense 64-byte column-major 4x4 affine transform ready for GPU instanced rendering.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuVehicleInstance {
    /// Column-major 4x4 model matrix (`[col0, col1, col2, col3]`), exactly 64 bytes.
    pub model_cols: [[f32; 4]; 4],
}

const _: () = assert!(core::mem::size_of::<GpuVehicleInstance>() == 64);

impl GpuVehicleInstance {
    /// Builds a 64-byte column-major affine transform from chassis pose.
    #[must_use]
    pub fn from_pose(pos: Vec3, yaw: f32, pitch: f32, roll: f32) -> Self {
        let (sy, cy) = (libm::sinf(yaw), libm::cosf(yaw));
        let (sp, cp) = (libm::sinf(pitch), libm::cosf(pitch));
        let (sr, cr) = (libm::sinf(roll), libm::cosf(roll));

        // R = Ry(yaw) * Rx(pitch) * Rz(roll)
        let r00 = cy * cr + sy * sp * sr;
        let r10 = cp * sr;
        let r20 = -sy * cr + cy * sp * sr;

        let r01 = -cy * sr + sy * sp * cr;
        let r11 = cp * cr;
        let r21 = sy * sr + cy * sp * cr;

        let r02 = sy * cp;
        let r12 = -sp;
        let r22 = cy * cp;

        Self {
            model_cols: [
                [r00, r10, r20, 0.0],
                [r01, r11, r21, 0.0],
                [r02, r12, r22, 0.0],
                [pos.x, pos.y, pos.z, 1.0],
            ],
        }
    }
}

/// Diagnostic counters recorded during a simulation step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrafficStepStats {
    pub macro_count: usize,
    pub meso_count: usize,
    pub micro_count: usize,
    pub promotions: usize,
    pub demotions: usize,
    pub lane_changes: usize,
}

/// Deterministic 3-tier macro-to-micro urban traffic simulation world.
#[derive(Clone, Debug)]
pub struct ThreeTierTrafficWorld {
    pub config: TrafficTierConfig,
    pub lanes: BTreeMap<u32, TrafficLane>,
    pub vehicles: BTreeMap<u32, TrafficVehicle>,
    pub tick_count: u64,
    pub last_stats: TrafficStepStats,
}

impl Default for ThreeTierTrafficWorld {
    fn default() -> Self {
        Self::new(TrafficTierConfig::default())
    }
}

impl ThreeTierTrafficWorld {
    /// Creates an empty 3-tier traffic world with sanitized configuration.
    #[must_use]
    pub fn new(config: TrafficTierConfig) -> Self {
        Self {
            config: config.sanitized(),
            lanes: BTreeMap::new(),
            vehicles: BTreeMap::new(),
            tick_count: 0,
            last_stats: TrafficStepStats::default(),
        }
    }

    /// Registers a lane in the traffic network.
    pub fn add_lane(&mut self, lane: TrafficLane) {
        self.lanes.insert(lane.id, lane);
    }

    /// Spawns a vehicle and initializes its synchronized world-space pose from its lane.
    pub fn add_vehicle(&mut self, mut vehicle: TrafficVehicle) {
        if let Some(lane) = self.lanes.get(&vehicle.lane_id) {
            vehicle.s_pos = vehicle.s_pos.clamp(0.0, lane.length);
            vehicle.world_pos = lane.world_pos(vehicle.s_pos, vehicle.lateral_offset);
            vehicle.world_vel = lane.direction * vehicle.speed_mps;
            vehicle.micro.world_pos = vehicle.world_pos;
            vehicle.micro.world_vel = vehicle.world_vel;
            vehicle.micro.heading_rad = lane.heading_rad();
        }
        self.vehicles.insert(vehicle.id, vehicle);
    }

    /// Sets the traffic signal phase on a lane.
    pub fn set_signal_phase(&mut self, lane_id: u32, phase: SignalPhase) {
        if let Some(lane) = self.lanes.get_mut(&lane_id) {
            lane.signal_phase = phase;
        }
    }

    /// Updates road wetness globally for all vehicles (`1.0` = dry, `< 1.0` = wet).
    pub fn set_global_wet_grip(&mut self, wet_grip_factor: f32) {
        let grip = wet_grip_factor.clamp(0.15, 1.0);
        for v in self.vehicles.values_mut() {
            v.wet_grip_factor = grip;
        }
    }

    /// Advances the entire 3-tier traffic world by one fixed 120 Hz tick (`1/120` s).
    pub fn step_120hz(&mut self, player_pos: Vec3) -> TrafficStepStats {
        self.step(TRAFFIC_FIXED_DT, player_pos)
    }

    /// Advances the entire 3-tier traffic world by `dt` seconds around `player_pos`.
    pub fn step(&mut self, dt: f32, player_pos: Vec3) -> TrafficStepStats {
        let dt = dt.clamp(1e-4, 0.05);
        let mut stats = TrafficStepStats::default();

        // 1. Update Tier 0 MacroFlow continuum density waves along every lane (O(cells)).
        self.step_macro_lanes(dt);

        // 2. Hysteresis tier promotion / demotion around player_pos with zero-pop handoff.
        self.update_tiers_with_hysteresis(player_pos, &mut stats);

        // 3. Build deterministic per-lane sorted occupancy snapshot for IDM & MOBIL queries.
        let occupancy = self.build_lane_occupancy();

        // 4. Compute accelerations and MOBIL lane-change decisions from the snapshot.
        let mut next_accels: BTreeMap<u32, (f32, bool)> = BTreeMap::new();
        let mut lane_change_plan: Vec<(u32, u32, f32)> = Vec::new();

        for (&vid, vehicle) in &self.vehicles {
            let Some(lane) = self.lanes.get(&vehicle.lane_id) else {
                continue;
            };
            match vehicle.tier {
                TrafficTier::MacroFlow => {
                    stats.macro_count += 1;
                    let accel = self.compute_macro_vehicle_accel(vehicle, lane);
                    let braking = accel < -0.5
                        || (vehicle.speed_mps < 0.25
                            && lane.signal_phase == SignalPhase::Red
                            && vehicle.s_pos < lane.stop_line_s);
                    next_accels.insert(vid, (accel, braking));
                }
                TrafficTier::MesoIdm => {
                    stats.meso_count += 1;
                    let accel = self.compute_idm_and_signal_accel(vehicle, lane, &occupancy);
                    if let Some((target_lane, initial_lat)) =
                        self.evaluate_mobil_lane_change(vehicle, lane, accel, &occupancy)
                    {
                        lane_change_plan.push((vid, target_lane, initial_lat));
                    }
                    let braking = accel < -0.5
                        || (vehicle.speed_mps < 0.25
                            && lane.signal_phase == SignalPhase::Red
                            && vehicle.s_pos < lane.stop_line_s);
                    next_accels.insert(vid, (accel, braking));
                }
                TrafficTier::MicroPhysics => {
                    stats.micro_count += 1;
                    let accel = self.compute_idm_and_signal_accel(vehicle, lane, &occupancy);
                    let braking = accel < -0.5
                        || (vehicle.speed_mps < 0.25
                            && lane.signal_phase == SignalPhase::Red
                            && vehicle.s_pos < lane.stop_line_s);
                    next_accels.insert(vid, (accel, braking));
                }
            }
        }

        // Apply approved MOBIL lane changes deterministically.
        for (vid, target_lane, initial_lat) in lane_change_plan {
            if let Some(v) = self.vehicles.get_mut(&vid) {
                v.lane_id = target_lane;
                v.lateral_offset = initial_lat;
                stats.lane_changes += 1;
            }
        }

        // 5. Integrate kinematics / 4-wheel dynamics per tier.
        let cfg = self.config;
        let ids: Vec<u32> = self.vehicles.keys().copied().collect();
        for vid in ids {
            let Some(&(accel, brake_light)) = next_accels.get(&vid) else {
                continue;
            };
            let lane_id = self.vehicles[&vid].lane_id;
            let Some(lane) = self.lanes.get(&lane_id).cloned() else {
                continue;
            };

            let vehicle = self.vehicles.get_mut(&vid).expect("vehicle exists");
            vehicle.accel_mps2 = accel;
            vehicle.brake_light = brake_light;

            match vehicle.tier {
                TrafficTier::MacroFlow | TrafficTier::MesoIdm => {
                    integrate_lane_vehicle(vehicle, &lane, &cfg, dt);
                }
                TrafficTier::MicroPhysics => {
                    integrate_micro_vehicle(vehicle, &lane, &cfg, dt);
                }
            }
        }

        // 6. Enforce hard bumper-to-bumper non-overlap safety pass for Meso/Micro vehicles.
        self.enforce_non_overlap_safety();

        self.tick_count = self.tick_count.wrapping_add(1);
        self.last_stats = stats;
        stats
    }

    /// Exports dense 64-byte column-major GPU instancing transforms sorted by vehicle ID.
    #[must_use]
    pub fn export_gpu_instance_transforms(&self) -> Vec<GpuVehicleInstance> {
        let mut out = Vec::with_capacity(self.vehicles.len());
        let travel = self.config.suspension_max_travel_m;

        for v in self.vehicles.values() {
            let (yaw, pitch, roll) = if v.tier == TrafficTier::MicroPhysics {
                (v.micro.heading_rad, v.micro.pitch_rad, v.micro.roll_rad)
            } else {
                let yaw = self
                    .lanes
                    .get(&v.lane_id)
                    .map_or(v.micro.heading_rad, TrafficLane::heading_rad);
                (yaw, 0.0, 0.0)
            };
            let heave = (0.35 - v.suspension_compression) * travel;
            let pos = Vec3::new(v.world_pos.x, v.world_pos.y + heave, v.world_pos.z);
            out.push(GpuVehicleInstance::from_pose(pos, yaw, pitch, roll));
        }
        out
    }

    /// Computes a canonical 64-bit FNV-1a digest over all deterministic world state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV1A_OFFSET_BASIS;
        fnv_u64(&mut h, self.tick_count);

        for lane in self.lanes.values() {
            fnv_u32(&mut h, lane.id);
            fnv_u8(&mut h, lane.signal_phase as u8);
            fnv_f32(&mut h, lane.macro_flux_accum);
            for &rho in &lane.macro_cells {
                fnv_f32(&mut h, rho);
            }
        }

        for v in self.vehicles.values() {
            fnv_u32(&mut h, v.id);
            fnv_u8(&mut h, v.tier as u8);
            fnv_u32(&mut h, v.lane_id);
            fnv_f32(&mut h, v.s_pos);
            fnv_f32(&mut h, v.speed_mps);
            fnv_f32(&mut h, v.accel_mps2);
            fnv_f32(&mut h, v.lateral_offset);
            fnv_f32(&mut h, v.wet_grip_factor);
            fnv_f32(&mut h, v.suspension_compression);
            fnv_u8(&mut h, u8::from(v.brake_light));
            fnv_vec3(&mut h, v.world_pos);
            fnv_vec3(&mut h, v.world_vel);
            fnv_f32(&mut h, v.micro.heading_rad);
            fnv_f32(&mut h, v.micro.steer_angle_rad);
            fnv_f32(&mut h, v.micro.pitch_rad);
            fnv_f32(&mut h, v.micro.roll_rad);
            for i in 0..4 {
                fnv_f32(&mut h, v.micro.wheel_spin_rad[i]);
                fnv_f32(&mut h, v.micro.wheel_compression[i]);
            }
        }
        h
    }

    /// Tier 0: Advances continuum LWR/Godunov traffic density along every lane in O(cells).
    fn step_macro_lanes(&mut self, dt: f32) {
        let rho_jam = self.config.macro_jam_density_vpm;
        let rho_crit = 0.5 * rho_jam;

        for lane in self.lanes.values_mut() {
            let n = lane.macro_cells.len();
            if n < 2 {
                continue;
            }
            let dx = (lane.length / n as f32).max(1.0);
            let vf = lane.speed_limit_mps;
            let stop_cell = (((lane.stop_line_s / lane.length).clamp(0.0, 0.999) * n as f32)
                as usize)
                .min(n - 1);

            let flow = |rho: f32| -> f32 {
                let r = rho.clamp(0.0, rho_jam);
                r * vf * (1.0 - r / rho_jam)
            };

            let mut fluxes = vec![0.0_f32; n + 1];
            // Periodic inflow from last cell -> cell 0 for conserved corridor flow.
            let demand_last = flow(lane.macro_cells[n - 1].min(rho_crit));
            let supply_first = flow(lane.macro_cells[0].max(rho_crit));
            let boundary_flux = demand_last.min(supply_first);
            fluxes[0] = boundary_flux;
            fluxes[n] = boundary_flux;

            for i in 0..(n - 1) {
                let demand = flow(lane.macro_cells[i].min(rho_crit));
                let supply = flow(lane.macro_cells[i + 1].max(rho_crit));
                let mut f = demand.min(supply);
                if lane.signal_phase == SignalPhase::Red && i == stop_cell {
                    f = 0.0;
                }
                fluxes[i + 1] = f;
            }

            let dt_over_dx = dt / dx;
            for i in 0..n {
                let updated = lane.macro_cells[i] + dt_over_dx * (fluxes[i] - fluxes[i + 1]);
                lane.macro_cells[i] = updated.clamp(0.0, rho_jam);
            }
            lane.macro_flux_accum += fluxes[n] * dt;
        }
    }

    /// Applies hysteresis promotion/demotion around `player_pos` with zero-pop state handoff.
    fn update_tiers_with_hysteresis(&mut self, player_pos: Vec3, stats: &mut TrafficStepStats) {
        let cfg = self.config;
        for vehicle in self.vehicles.values_mut() {
            let Some(lane) = self.lanes.get(&vehicle.lane_id) else {
                continue;
            };
            let dist = (vehicle.world_pos - player_pos).length();
            let old_tier = vehicle.tier;

            let new_tier = match old_tier {
                TrafficTier::MacroFlow => {
                    if dist <= cfg.micro_promote_m {
                        TrafficTier::MicroPhysics
                    } else if dist <= cfg.meso_promote_m {
                        TrafficTier::MesoIdm
                    } else {
                        TrafficTier::MacroFlow
                    }
                }
                TrafficTier::MesoIdm => {
                    if dist <= cfg.micro_promote_m {
                        TrafficTier::MicroPhysics
                    } else if dist >= cfg.meso_demote_m {
                        TrafficTier::MacroFlow
                    } else {
                        TrafficTier::MesoIdm
                    }
                }
                TrafficTier::MicroPhysics => {
                    if dist >= cfg.meso_demote_m {
                        TrafficTier::MacroFlow
                    } else if dist >= cfg.micro_demote_m {
                        TrafficTier::MesoIdm
                    } else {
                        TrafficTier::MicroPhysics
                    }
                }
            };

            if new_tier == old_tier {
                continue;
            }

            if new_tier > old_tier {
                stats.promotions += 1;
                if new_tier == TrafficTier::MicroPhysics {
                    // Zero-pop promotion: seed MicroPhysics directly from current world_pos/vel.
                    vehicle.micro.world_pos = vehicle.world_pos;
                    vehicle.micro.world_vel = vehicle.world_vel;
                    vehicle.micro.heading_rad = lane.heading_rad();
                    vehicle.micro.steer_angle_rad = 0.0;
                    vehicle.micro.pitch_rad = 0.0;
                    vehicle.micro.roll_rad = 0.0;
                    let c = vehicle.suspension_compression.clamp(0.0, 1.0);
                    vehicle.micro.wheel_compression = [c; 4];
                    vehicle.micro.wheel_compression_vel = [0.0; 4];
                }
            } else {
                stats.demotions += 1;
                if old_tier == TrafficTier::MicroPhysics {
                    // Zero-pop demotion: project live 3D micro state back onto lane coordinates.
                    let (s_proj, lat_proj) = lane.project_pos(vehicle.micro.world_pos);
                    vehicle.s_pos = s_proj.clamp(0.0, lane.length);
                    vehicle.lateral_offset = lat_proj;
                    let forward_speed = vehicle.micro.world_vel.dot(lane.direction).max(0.0);
                    vehicle.speed_mps = forward_speed;
                    vehicle.world_pos = lane.world_pos(vehicle.s_pos, vehicle.lateral_offset);
                    vehicle.world_vel = lane.direction * vehicle.speed_mps;
                }
            }

            vehicle.tier = new_tier;
        }
    }

    /// Builds per-lane sorted vehicle snapshots `(s_pos, id, speed_mps, length_m)`.
    fn build_lane_occupancy(&self) -> BTreeMap<u32, Vec<LaneOccupant>> {
        let mut map: BTreeMap<u32, Vec<LaneOccupant>> = BTreeMap::new();
        for v in self.vehicles.values() {
            map.entry(v.lane_id).or_default().push(LaneOccupant {
                id: v.id,
                s_pos: v.s_pos,
                speed_mps: v.speed_mps,
                length_m: v.length_m,
            });
        }
        for list in map.values_mut() {
            list.sort_by(|a, b| a.s_pos.total_cmp(&b.s_pos).then_with(|| a.id.cmp(&b.id)));
        }
        map
    }

    /// Tier 0 vehicle acceleration from local continuum speed + red-light stop line.
    fn compute_macro_vehicle_accel(&self, v: &TrafficVehicle, lane: &TrafficLane) -> f32 {
        let rho = lane.sample_macro_density(v.s_pos);
        let rho_jam = self.config.macro_jam_density_vpm;
        let density_factor = (1.0 - rho / rho_jam).clamp(0.05, 1.0);
        let target_v = v.desired_speed_mps.min(lane.speed_limit_mps) * density_factor;
        let grip = v.wet_grip_factor.clamp(0.15, 1.0);

        let mut accel = (target_v - v.speed_mps).clamp(
            -self.config.idm_comfort_decel_mps2 * grip,
            self.config.idm_max_accel_mps2 * grip,
        );

        if lane.signal_phase == SignalPhase::Red && v.s_pos < lane.stop_line_s {
            let gap = (lane.stop_line_s - v.s_pos - 0.5 * v.length_m).max(0.1);
            let sig_accel = self.idm_accel_for_gap(v.speed_mps, target_v, gap, v.speed_mps, grip);
            accel = accel.min(sig_accel);
        }
        accel
    }

    /// Tier 1/2 longitudinal IDM car-following + red/yellow signal braking + wet-asphalt scaling.
    fn compute_idm_and_signal_accel(
        &self,
        v: &TrafficVehicle,
        lane: &TrafficLane,
        occupancy: &BTreeMap<u32, Vec<LaneOccupant>>,
    ) -> f32 {
        let v0 = v.desired_speed_mps.min(lane.speed_limit_mps).max(0.5);
        let grip = v.wet_grip_factor.clamp(0.15, 1.0);

        let mut accel = self.idm_free_accel(v.speed_mps, v0, grip);

        // Immediate leader on the same lane.
        if let Some(leader) = find_leader_in_lane(v.id, v.s_pos, lane.id, occupancy) {
            let gap = (leader.s_pos - v.s_pos - leader.length_m).max(0.05);
            let delta_v = v.speed_mps - leader.speed_mps;
            let follow_accel = self.idm_accel_for_gap(v.speed_mps, v0, gap, delta_v, grip);
            accel = accel.min(follow_accel);
            if leader.speed_mps < 0.1
                && gap <= self.config.idm_min_gap_m + 1.5
                && v.speed_mps <= 2.0
            {
                accel = accel.min(-self.config.idm_comfort_decel_mps2 * grip);
            }
        }

        // Virtual stationary obstacle at stop line for Red (and stoppable Yellow) signals.
        if v.s_pos < lane.stop_line_s {
            let dist_to_line = (lane.stop_line_s - v.s_pos - 0.5 * v.length_m).max(0.05);
            let should_stop = match lane.signal_phase {
                SignalPhase::Red => true,
                SignalPhase::Yellow => {
                    let b_comf = self.config.idm_comfort_decel_mps2 * grip;
                    let stop_dist = (v.speed_mps * v.speed_mps) / (2.0 * b_comf.max(0.5));
                    dist_to_line >= stop_dist * 0.75
                }
                SignalPhase::Green => false,
            };
            if should_stop {
                let sig_accel =
                    self.idm_accel_for_gap(v.speed_mps, v0, dist_to_line, v.speed_mps, grip);
                accel = accel.min(sig_accel);
                // Crisp full-stop hold near the stop line to prevent asymptotic IDM creep.
                if lane.signal_phase == SignalPhase::Red
                    && dist_to_line <= self.config.idm_min_gap_m + 1.5
                    && v.speed_mps <= 2.0
                {
                    accel = accel.min(-self.config.idm_comfort_decel_mps2 * grip);
                }
            }
        }

        accel.clamp(
            -self.config.idm_max_decel_mps2 * grip,
            self.config.idm_max_accel_mps2 * grip,
        )
    }

    #[inline]
    fn idm_free_accel(&self, speed: f32, desired_speed: f32, grip: f32) -> f32 {
        let a = self.config.idm_max_accel_mps2 * grip;
        let ratio = (speed / desired_speed.max(0.5)).max(0.0);
        a * (1.0 - libm::powf(ratio, self.config.idm_delta))
    }

    #[inline]
    fn idm_accel_for_gap(
        &self,
        speed: f32,
        desired_speed: f32,
        gap: f32,
        delta_v: f32,
        grip: f32,
    ) -> f32 {
        let a = self.config.idm_max_accel_mps2 * grip;
        let b = self.config.idm_comfort_decel_mps2 * grip;
        let s0 = self.config.idm_min_gap_m;
        let t = self.config.idm_desired_headway_s;

        let braking_term = (speed * delta_v) / (2.0 * libm::sqrtf((a * b).max(1e-4)));
        let s_star = s0 + (speed * t + braking_term).max(0.0);

        let free_term = libm::powf(
            (speed / desired_speed.max(0.5)).max(0.0),
            self.config.idm_delta,
        );
        let interaction = s_star / gap.max(0.05);
        let raw = a * (1.0 - free_term - interaction * interaction);
        raw.clamp(-self.config.idm_max_decel_mps2 * grip, a)
    }

    /// Evaluates MOBIL safe lane-change criteria to adjacent left/right lanes.
    fn evaluate_mobil_lane_change(
        &self,
        v: &TrafficVehicle,
        current_lane: &TrafficLane,
        current_accel: f32,
        occupancy: &BTreeMap<u32, Vec<LaneOccupant>>,
    ) -> Option<(u32, f32)> {
        // Do not start a new lane change while mid-maneuver or stopped at a red light.
        if v.lateral_offset.abs() > 0.35 || v.speed_mps < 2.0 {
            return None;
        }
        let grip = v.wet_grip_factor.clamp(0.15, 1.0);
        let candidates = [
            (current_lane.left_neighbor, self.config.lane_width_m),
            (current_lane.right_neighbor, -self.config.lane_width_m),
        ];

        let mut best: Option<(u32, f32, f32)> = None; // (target_lane, initial_lat, incentive)

        for (maybe_target, initial_lat) in candidates {
            let Some(target_id) = maybe_target else {
                continue;
            };
            let Some(target_lane) = self.lanes.get(&target_id) else {
                continue;
            };
            let v0_target = v
                .desired_speed_mps
                .min(target_lane.speed_limit_mps)
                .max(0.5);

            // Check clearance to new leader in target lane.
            let new_self_accel = if let Some(new_leader) =
                find_leader_in_lane(v.id, v.s_pos, target_id, occupancy)
            {
                let gap = new_leader.s_pos - v.s_pos - new_leader.length_m;
                if gap < self.config.idm_min_gap_m {
                    continue;
                }
                self.idm_accel_for_gap(
                    v.speed_mps,
                    v0_target,
                    gap,
                    v.speed_mps - new_leader.speed_mps,
                    grip,
                )
            } else {
                self.idm_free_accel(v.speed_mps, v0_target, grip)
            };

            // Check safety and politeness for new follower in target lane.
            let follower_delta = if let Some(new_follower) =
                find_follower_in_lane(v.id, v.s_pos, target_id, occupancy)
            {
                let gap = v.s_pos - new_follower.s_pos - v.length_m;
                if gap < self.config.idm_min_gap_m {
                    continue;
                }
                let f_v0 = target_lane.speed_limit_mps.max(0.5);
                let a_after = self.idm_accel_for_gap(
                    new_follower.speed_mps,
                    f_v0,
                    gap,
                    new_follower.speed_mps - v.speed_mps,
                    grip,
                );
                if a_after < -self.config.mobil_safe_decel_mps2 * grip {
                    continue;
                }
                let a_before = self.idm_free_accel(new_follower.speed_mps, f_v0, grip);
                a_after - a_before
            } else {
                0.0
            };

            let incentive =
                (new_self_accel - current_accel) + self.config.mobil_politeness * follower_delta;

            if incentive > self.config.mobil_threshold_mps2
                && best.is_none_or(|(_, _, prev_inc)| incentive > prev_inc)
            {
                best = Some((target_id, initial_lat, incentive));
            }
        }

        best.map(|(id, lat, _)| (id, lat))
    }

    /// Guarantees strict non-overlap between vehicles sharing a lane in Meso/Micro tiers.
    fn enforce_non_overlap_safety(&mut self) {
        let mut by_lane: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for v in self.vehicles.values() {
            if v.tier != TrafficTier::MacroFlow {
                by_lane.entry(v.lane_id).or_default().push(v.id);
            }
        }

        for (lane_id, mut vids) in by_lane {
            let Some(lane) = self.lanes.get(&lane_id).cloned() else {
                continue;
            };
            vids.sort_by(|a, b| {
                self.vehicles[a]
                    .s_pos
                    .total_cmp(&self.vehicles[b].s_pos)
                    .then_with(|| a.cmp(b))
            });

            // Iterate from frontmost to rearmost so followers clamp cleanly behind leaders.
            for idx in (0..vids.len().saturating_sub(1)).rev() {
                let leader_id = vids[idx + 1];
                let follower_id = vids[idx];
                let (leader_s, leader_len, leader_speed) = {
                    let l = &self.vehicles[&leader_id];
                    (l.s_pos, l.length_m, l.speed_mps)
                };
                let max_follower_s = (leader_s - leader_len - 0.15).max(0.0);
                let f = self
                    .vehicles
                    .get_mut(&follower_id)
                    .expect("follower exists");
                if f.s_pos > max_follower_s {
                    f.s_pos = max_follower_s;
                    f.speed_mps = f.speed_mps.min(leader_speed);
                    f.brake_light = true;
                    f.world_pos = lane.world_pos(f.s_pos, f.lateral_offset);
                    f.world_vel = lane.direction * f.speed_mps;
                    if f.tier == TrafficTier::MicroPhysics {
                        f.micro.world_pos = f.world_pos;
                        f.micro.world_vel = f.world_vel;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LaneOccupant {
    id: u32,
    s_pos: f32,
    speed_mps: f32,
    length_m: f32,
}

fn find_leader_in_lane(
    self_id: u32,
    s_pos: f32,
    lane_id: u32,
    occupancy: &BTreeMap<u32, Vec<LaneOccupant>>,
) -> Option<LaneOccupant> {
    let list = occupancy.get(&lane_id)?;
    list.iter()
        .find(|&&occ| occ.id != self_id && occ.s_pos > s_pos)
        .copied()
}

fn find_follower_in_lane(
    self_id: u32,
    s_pos: f32,
    lane_id: u32,
    occupancy: &BTreeMap<u32, Vec<LaneOccupant>>,
) -> Option<LaneOccupant> {
    let list = occupancy.get(&lane_id)?;
    let mut best: Option<LaneOccupant> = None;
    for &occ in list {
        if occ.id != self_id && occ.s_pos < s_pos {
            best = Some(occ);
        }
    }
    best
}

/// Integrates Tier 0 (`MacroFlow`) and Tier 1 (`MesoIdm`) lane kinematics.
fn integrate_lane_vehicle(
    v: &mut TrafficVehicle,
    lane: &TrafficLane,
    cfg: &TrafficTierConfig,
    dt: f32,
) {
    let prev_s = v.s_pos;
    v.speed_mps = (v.speed_mps + v.accel_mps2 * dt).max(0.0);
    v.s_pos += v.speed_mps * dt;

    // Prevent low-speed red-light stop-line creep overshoot without violating high-speed wet braking physics.
    let stop_limit = (lane.stop_line_s - 0.5 * v.length_m).max(0.0);
    if lane.signal_phase == SignalPhase::Red
        && prev_s <= stop_limit
        && v.s_pos > stop_limit
        && v.speed_mps < 2.0
    {
        v.s_pos = stop_limit;
        v.speed_mps = 0.0;
        v.brake_light = true;
    }

    // Smooth lateral centering after a MOBIL lane change.
    if v.lateral_offset.abs() > 1e-4 {
        let step = cfg.lane_change_rate_mps * dt;
        if v.lateral_offset.abs() <= step {
            v.lateral_offset = 0.0;
        } else {
            v.lateral_offset -= v.lateral_offset.signum() * step;
        }
    }

    // Wrap around closed-loop lane if exceeding lane length.
    if v.s_pos >= lane.length {
        if let Some(next_id) = lane.next_lane {
            v.lane_id = next_id;
            v.s_pos -= lane.length;
        } else {
            v.s_pos %= lane.length;
        }
    }

    v.world_pos = lane.world_pos(v.s_pos, v.lateral_offset);
    v.world_vel = lane.direction * v.speed_mps;
    v.micro.world_pos = v.world_pos;
    v.micro.world_vel = v.world_vel;
    v.micro.heading_rad = lane.heading_rad();
}

/// Integrates Tier 2 (`MicroPhysics`) 4-wheel suspension, wheel-spin, and bicycle steering dynamics.
fn integrate_micro_vehicle(
    v: &mut TrafficVehicle,
    lane: &TrafficLane,
    cfg: &TrafficTierConfig,
    dt: f32,
) {
    let prev_s = v.s_pos;
    let lane_heading = lane.heading_rad();

    // Update speed with longitudinal acceleration.
    v.speed_mps = (v.speed_mps + v.accel_mps2 * dt).max(0.0);

    // Steering controller to track lane centerline cleanly.
    let heading_err = wrap_angle(lane_heading - v.micro.heading_rad);
    let cross_track_term = libm::atan2f(-1.2 * v.lateral_offset, v.speed_mps + 2.5);
    let target_steer = (heading_err + cross_track_term).clamp(-0.45, 0.45);
    let steer_blend = (8.0 * dt).min(1.0);
    v.micro.steer_angle_rad += (target_steer - v.micro.steer_angle_rad) * steer_blend;

    // Bicycle kinematics for yaw rate and lateral acceleration.
    let tan_steer = libm::tanf(v.micro.steer_angle_rad);
    let yaw_rate = (v.speed_mps / cfg.wheelbase_m) * tan_steer;
    let lat_accel = v.speed_mps * yaw_rate;
    v.micro.heading_rad = wrap_angle(v.micro.heading_rad + yaw_rate * dt);

    // Integrate 3D world velocity and position.
    let forward = Vec3::new(
        libm::sinf(v.micro.heading_rad),
        0.0,
        libm::cosf(v.micro.heading_rad),
    );
    v.micro.world_vel = forward * v.speed_mps;
    v.micro.world_pos += v.micro.world_vel * dt;

    // Project onto lane coordinates and enforce red-light stop line.
    let (mut s_proj, mut lat_proj) = lane.project_pos(v.micro.world_pos);
    let stop_limit = (lane.stop_line_s - 0.5 * v.length_m).max(0.0);
    if lane.signal_phase == SignalPhase::Red && prev_s <= stop_limit && s_proj > stop_limit {
        s_proj = stop_limit;
        v.speed_mps = 0.0;
        v.brake_light = true;
        v.micro.world_pos = lane.world_pos(s_proj, lat_proj);
        v.micro.world_vel = Vec3::ZERO;
    }

    if s_proj >= lane.length {
        if let Some(next_id) = lane.next_lane {
            v.lane_id = next_id;
            s_proj -= lane.length;
        } else {
            s_proj %= lane.length;
        }
        lat_proj = lat_proj.clamp(-cfg.lane_width_m, cfg.lane_width_m);
        v.micro.world_pos = lane.world_pos(s_proj, lat_proj);
    }

    v.s_pos = s_proj.max(0.0);
    v.lateral_offset = lat_proj;
    v.world_pos = v.micro.world_pos;
    v.world_vel = v.micro.world_vel;

    // 4-wheel spin integration (FL, FR, RL, RR) with slight wet-brake slip modulation.
    let slip_scale = if v.brake_light {
        (0.85 + 0.15 * v.wet_grip_factor).clamp(0.7, 1.0)
    } else {
        1.0
    };
    let omega = (v.speed_mps / cfg.wheel_radius_m) * slip_scale;
    for spin in &mut v.micro.wheel_spin_rad {
        *spin = (*spin + omega * dt).rem_euclid(TAU);
    }

    // 4-wheel spring-damper suspension with longitudinal & lateral load transfer.
    let long_transfer = (-v.accel_mps2 * 0.025).clamp(-0.22, 0.22); // +front on braking
    let lat_transfer = (lat_accel * 0.02).clamp(-0.18, 0.18); // +right on left turn
    let road_bump = 0.015 * libm::sinf(v.s_pos * 0.7);
    let targets = [
        (0.35 + long_transfer - lat_transfer + road_bump).clamp(0.05, 0.95), // FL
        (0.35 + long_transfer + lat_transfer - road_bump).clamp(0.05, 0.95), // FR
        (0.35 - long_transfer - lat_transfer - road_bump).clamp(0.05, 0.95), // RL
        (0.35 - long_transfer + lat_transfer + road_bump).clamp(0.05, 0.95), // RR
    ];

    let mut sum_comp = 0.0;
    for (w, &target) in targets.iter().enumerate() {
        let disp = target - v.micro.wheel_compression[w];
        let spring_acc = cfg.suspension_stiffness * disp
            - cfg.suspension_damping * v.micro.wheel_compression_vel[w];
        v.micro.wheel_compression_vel[w] += spring_acc * dt;
        v.micro.wheel_compression[w] =
            (v.micro.wheel_compression[w] + v.micro.wheel_compression_vel[w] * dt).clamp(0.0, 1.0);
        sum_comp += v.micro.wheel_compression[w];
    }
    v.suspension_compression = sum_comp * 0.25;

    let front_avg = 0.5 * (v.micro.wheel_compression[0] + v.micro.wheel_compression[1]);
    let rear_avg = 0.5 * (v.micro.wheel_compression[2] + v.micro.wheel_compression[3]);
    let left_avg = 0.5 * (v.micro.wheel_compression[0] + v.micro.wheel_compression[2]);
    let right_avg = 0.5 * (v.micro.wheel_compression[1] + v.micro.wheel_compression[3]);

    v.micro.pitch_rad =
        ((front_avg - rear_avg) * cfg.suspension_max_travel_m / cfg.wheelbase_m).clamp(-0.15, 0.15);
    v.micro.roll_rad =
        ((right_avg - left_avg) * cfg.suspension_max_travel_m / 1.6).clamp(-0.15, 0.15);
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    (a + core::f32::consts::PI).rem_euclid(TAU) - core::f32::consts::PI
}

#[inline]
fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV1A_PRIME);
    }
}

#[inline]
fn fnv_u8(h: &mut u64, v: u8) {
    fnv_bytes(h, &[v]);
}

#[inline]
fn fnv_u32(h: &mut u64, v: u32) {
    fnv_bytes(h, &v.to_le_bytes());
}

#[inline]
fn fnv_u64(h: &mut u64, v: u64) {
    fnv_bytes(h, &v.to_le_bytes());
}

#[inline]
fn fnv_f32(h: &mut u64, v: f32) {
    let bits = if v == 0.0 {
        0u32
    } else if v.is_nan() {
        0x7fc0_0000
    } else {
        v.to_bits()
    };
    fnv_u32(h, bits);
}

#[inline]
fn fnv_vec3(h: &mut u64, v: Vec3) {
    fnv_f32(h, v.x);
    fnv_f32(h, v.y);
    fnv_f32(h, v.z);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idm_safe_headway_and_zero_rear_end_collisions() {
        let mut world = ThreeTierTrafficWorld::default();
        let lane = TrafficLane::new(0, Vec3::ZERO, Vec3::X, 600.0, 20.0);
        world.add_lane(lane);

        // Slow leader ahead at s = 120 m, followed by a dense platoon of 8 faster vehicles.
        let mut leader = TrafficVehicle::new(0, 0, 120.0, 4.0);
        leader.desired_speed_mps = 4.0;
        world.add_vehicle(leader);

        for i in 1..=8u32 {
            let mut v = TrafficVehicle::new(i, 0, 120.0 - (i as f32) * 11.0, 18.0);
            v.desired_speed_mps = 18.0;
            world.add_vehicle(v);
        }

        // Player at x = 150 m keeps all vehicles in MesoIdm/MicroPhysics.
        let player = Vec3::new(150.0, 0.0, 0.0);
        for _ in 0..600 {
            world.step_120hz(player);

            // Verify zero rear-end collisions on every single 120 Hz tick.
            for i in 1..=8u32 {
                let lead = &world.vehicles[&(i - 1)];
                let foll = &world.vehicles[&i];
                let bumper_gap = lead.s_pos - foll.s_pos - lead.length_m;
                assert!(
                    bumper_gap >= 0.0,
                    "Rear-end collision between {} (s={}) and {} (s={}), gap={}",
                    i - 1,
                    lead.s_pos,
                    i,
                    foll.s_pos,
                    bumper_gap
                );
            }
        }

        // After 5 seconds, followers should have stabilized near the leader's 4 m/s speed with safe headway.
        let lead = &world.vehicles[&0];
        let foll = &world.vehicles[&1];
        assert!(
            foll.speed_mps < 6.0,
            "Follower should match slow leader speed, got {}",
            foll.speed_mps
        );
        assert!(
            lead.s_pos - foll.s_pos - lead.length_m >= world.config.idm_min_gap_m * 0.9,
            "Follower should maintain safe IDM headway"
        );
    }

    #[test]
    fn red_light_stopping_and_green_light_wave_discharge() {
        let mut world = ThreeTierTrafficWorld::default();
        let mut lane = TrafficLane::new(0, Vec3::ZERO, Vec3::X, 400.0, 16.0);
        lane.stop_line_s = 150.0;
        lane.signal_phase = SignalPhase::Red;
        world.add_lane(lane);

        for i in 0..5u32 {
            let mut v = TrafficVehicle::new(i, 0, 90.0 - (i as f32) * 14.0, 14.0);
            v.desired_speed_mps = 14.0;
            world.add_vehicle(v);
        }

        // Place player at x = 250 m (within MesoIdm band 100..200 m away).
        let player = Vec3::new(250.0, 0.0, 0.0);
        for _ in 0..1800 {
            world.step_120hz(player);
        }

        // Every vehicle must have come to a full stop behind the red-light stop line.
        for v in world.vehicles.values() {
            assert!(
                v.s_pos <= 150.0,
                "Vehicle {} overshot red stop line: s={}",
                v.id,
                v.s_pos
            );
            assert!(
                v.speed_mps < 0.2,
                "Vehicle {} failed to stop at red light: v={}",
                v.id,
                v.speed_mps
            );
            assert!(
                v.brake_light,
                "Stopped vehicle {} at red light should show brake light",
                v.id
            );
        }

        // Switch signal to Green and verify wave discharge past stop_line_s.
        world.set_signal_phase(0, SignalPhase::Green);
        for _ in 0..1800 {
            world.step_120hz(player);
        }

        let lead_s = world.vehicles[&0].s_pos;
        let tail_s = world.vehicles[&4].s_pos;
        assert!(
            lead_s > 200.0,
            "Lead vehicle should discharge well past stop line on green, got s={lead_s}"
        );
        assert!(
            tail_s > 155.0,
            "Tail vehicle should also clear stop line in green wave discharge, got s={tail_s}"
        );
    }

    #[test]
    fn hysteresis_band_prevents_tier_thrash() {
        let mut world = ThreeTierTrafficWorld::default();
        let lane = TrafficLane::new(0, Vec3::ZERO, Vec3::X, 500.0, 15.0);
        world.add_lane(lane);

        // Stationary vehicle at origin so distance == player.x exactly.
        let mut v = TrafficVehicle::new(0, 0, 0.0, 0.0);
        v.desired_speed_mps = 0.0;
        world.add_vehicle(v);

        // 1. Start far away -> MacroFlow.
        world.step_120hz(Vec3::new(400.0, 0.0, 0.0));
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MacroFlow);

        // 2. Enter MesoIdm (< 260 m).
        world.step_120hz(Vec3::new(250.0, 0.0, 0.0));
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MesoIdm);

        // 3. Oscillate inside Meso<->Macro hysteresis band (260..300 m) -> ZERO transitions!
        for i in 0..40 {
            let x = if i % 2 == 0 { 262.0 } else { 298.0 };
            let stats = world.step_120hz(Vec3::new(x, 0.0, 0.0));
            assert_eq!(stats.promotions, 0);
            assert_eq!(stats.demotions, 0);
            assert_eq!(world.vehicles[&0].tier, TrafficTier::MesoIdm);
        }

        // 4. Enter MicroPhysics (<= 65 m).
        let stats = world.step_120hz(Vec3::new(60.0, 0.0, 0.0));
        assert_eq!(stats.promotions, 1);
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MicroPhysics);

        // 5. Oscillate inside Micro<->Meso hysteresis band (65..80 m) -> ZERO transitions!
        for i in 0..60 {
            let x = if i % 2 == 0 { 66.0 } else { 79.0 };
            let stats = world.step_120hz(Vec3::new(x, 0.0, 0.0));
            assert_eq!(
                stats.promotions, 0,
                "Unexpected promotion inside hysteresis band"
            );
            assert_eq!(
                stats.demotions, 0,
                "Unexpected demotion inside hysteresis band"
            );
            assert_eq!(world.vehicles[&0].tier, TrafficTier::MicroPhysics);
        }

        // 6. Cross micro_demote_m (>= 80 m) -> demotes cleanly to MesoIdm.
        let stats = world.step_120hz(Vec3::new(82.0, 0.0, 0.0));
        assert_eq!(stats.demotions, 1);
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MesoIdm);

        // 7. Cross meso_demote_m (>= 300 m) -> demotes cleanly to MacroFlow.
        let stats = world.step_120hz(Vec3::new(305.0, 0.0, 0.0));
        assert_eq!(stats.demotions, 1);
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MacroFlow);
    }

    #[test]
    fn zero_pop_continuity_on_meso_micro_promotion_and_demotion() {
        let mut world = ThreeTierTrafficWorld::default();
        let lane = TrafficLane::new(0, Vec3::ZERO, Vec3::X, 600.0, 18.0);
        world.add_lane(lane);

        let mut v = TrafficVehicle::new(0, 0, 50.0, 15.0);
        v.desired_speed_mps = 15.0;
        world.add_vehicle(v);

        // Run in MesoIdm (player 150 m away).
        let meso_player = Vec3::new(200.0, 0.0, 0.0);
        for _ in 0..30 {
            world.step_120hz(meso_player);
        }
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MesoIdm);

        let pos_before_promote = world.vehicles[&0].world_pos;
        let vel_before_promote = world.vehicles[&0].world_vel;

        // Promote to MicroPhysics by placing player right beside the vehicle.
        let near_player = pos_before_promote + Vec3::new(10.0, 0.0, 0.0);
        world.step_120hz(near_player);
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MicroPhysics);

        let pos_after_promote = world.vehicles[&0].world_pos;
        let vel_after_promote = world.vehicles[&0].world_vel;
        let expected_pos = pos_before_promote + vel_before_promote * TRAFFIC_FIXED_DT;

        assert!(
            (pos_after_promote - expected_pos).length() < 0.05,
            "Position pop detected on Meso->Micro promotion: got {pos_after_promote:?}, expected {expected_pos:?}"
        );
        assert!(
            (vel_after_promote - vel_before_promote).length() < 0.1,
            "Velocity pop detected on Meso->Micro promotion: got {vel_after_promote:?}, before {vel_before_promote:?}"
        );

        // Step several ticks in MicroPhysics to verify 4-wheel spin & suspension active.
        for _ in 0..30 {
            world.step_120hz(world.vehicles[&0].world_pos + Vec3::new(10.0, 0.0, 0.0));
        }
        assert!(world.vehicles[&0].micro.wheel_spin_rad[0] > 0.0);

        let pos_before_demote = world.vehicles[&0].world_pos;
        let vel_before_demote = world.vehicles[&0].world_vel;

        // Demote back to MesoIdm (player 120 m away).
        let demote_player = pos_before_demote + Vec3::new(120.0, 0.0, 0.0);
        world.step_120hz(demote_player);
        assert_eq!(world.vehicles[&0].tier, TrafficTier::MesoIdm);

        let pos_after_demote = world.vehicles[&0].world_pos;
        let vel_after_demote = world.vehicles[&0].world_vel;
        let expected_demote_pos = pos_before_demote + vel_before_demote * TRAFFIC_FIXED_DT;

        assert!(
            (pos_after_demote - expected_demote_pos).length() < 0.05,
            "Position pop detected on Micro->Meso demotion: got {pos_after_demote:?}, expected {expected_demote_pos:?}"
        );
        assert!(
            (vel_after_demote - vel_before_demote).length() < 0.1,
            "Velocity pop detected on Micro->Meso demotion: got {vel_after_demote:?}, before {vel_before_demote:?}"
        );
    }

    #[test]
    fn wet_road_increases_braking_distance() {
        // Measure braking distance from the moment braking starts (brake_light == true)
        // when a red light appears 45 m ahead at 22 m/s.
        let run_braking_trial = |wet_grip: f32| -> f32 {
            let mut world = ThreeTierTrafficWorld::default();
            let mut lane = TrafficLane::new(0, Vec3::ZERO, Vec3::X, 400.0, 25.0);
            lane.stop_line_s = 65.0;
            lane.signal_phase = SignalPhase::Red;
            world.add_lane(lane);

            let mut v = TrafficVehicle::new(0, 0, 20.0, 22.0);
            v.desired_speed_mps = 22.0;
            v.wet_grip_factor = wet_grip;
            world.add_vehicle(v);

            let player = Vec3::new(150.0, 0.0, 0.0);
            for _ in 0..960 {
                world.step_120hz(player);
                if world.vehicles[&0].speed_mps < 0.5 {
                    return world.vehicles[&0].s_pos - 20.0;
                }
            }
            world.vehicles[&0].s_pos - 20.0
        };

        let dry_dist = run_braking_trial(1.0);
        let wet_dist = run_braking_trial(0.35);

        assert!(
            wet_dist > dry_dist + 10.0,
            "Wet road should significantly increase braking distance: dry={dry_dist:.2}m, wet={wet_dist:.2}m"
        );
    }

    #[test]
    fn mobil_lane_change_overtakes_slow_blocker() {
        let mut world = ThreeTierTrafficWorld::default();
        let mut lane0 = TrafficLane::new(0, Vec3::new(0.0, 0.0, 0.0), Vec3::X, 500.0, 20.0);
        lane0.left_neighbor = Some(1);
        let mut lane1 = TrafficLane::new(1, Vec3::new(0.0, 0.0, -3.5), Vec3::X, 500.0, 20.0);
        lane1.right_neighbor = Some(0);
        world.add_lane(lane0);
        world.add_lane(lane1);

        let mut blocker = TrafficVehicle::new(0, 0, 80.0, 4.0);
        blocker.desired_speed_mps = 4.0;
        world.add_vehicle(blocker);

        let mut overtaker = TrafficVehicle::new(1, 0, 55.0, 18.0);
        overtaker.desired_speed_mps = 18.0;
        world.add_vehicle(overtaker);

        // Keep both in MesoIdm (player 140 m away).
        let player = Vec3::new(200.0, 0.0, 0.0);
        for _ in 0..360 {
            world.step_120hz(player);
        }

        assert_eq!(
            world.vehicles[&1].lane_id, 1,
            "Fast vehicle should perform a safe MOBIL lane change into open left lane"
        );
    }

    #[test]
    fn determinism_512_vehicles_120hz_bit_exact() {
        assert_eq!(core::mem::size_of::<GpuVehicleInstance>(), 64);

        let build_city = || -> ThreeTierTrafficWorld {
            let mut world = ThreeTierTrafficWorld::default();
            for l in 0..8u32 {
                let z = (l as f32) * 3.5;
                let mut lane = TrafficLane::new(l, Vec3::new(0.0, 0.0, z), Vec3::X, 1200.0, 18.0);
                if l > 0 {
                    lane.left_neighbor = Some(l - 1);
                }
                if l < 7 {
                    lane.right_neighbor = Some(l + 1);
                }
                lane.signal_phase = if l % 3 == 0 {
                    SignalPhase::Red
                } else {
                    SignalPhase::Green
                };
                lane.stop_line_s = 600.0;
                world.add_lane(lane);
            }

            // Spawn 512 vehicles (64 per lane) spanning all 3 tiers.
            for id in 0..512u32 {
                let lane_id = id % 8;
                let slot = id / 8;
                let s_pos = (slot as f32) * 18.0 + 4.0;
                let speed = 10.0 + ((id % 7) as f32);
                let mut v = TrafficVehicle::new(id, lane_id, s_pos, speed);
                v.desired_speed_mps = 14.0 + ((id % 5) as f32);
                v.wet_grip_factor = if id % 4 == 0 { 0.65 } else { 1.0 };
                world.add_vehicle(v);
            }
            world
        };

        let mut world_a = build_city();
        let mut world_b = build_city();

        for tick in 0..240u32 {
            // Sweep player across the corridor so all 3 tiers exercise promotions/demotions.
            let player = Vec3::new(250.0 + (tick as f32) * 1.5, 0.0, 12.0);
            if tick == 120 {
                world_a.set_signal_phase(0, SignalPhase::Green);
                world_b.set_signal_phase(0, SignalPhase::Green);
            }
            world_a.step_120hz(player);
            world_b.step_120hz(player);
        }

        // Verify all 3 tiers were active simultaneously.
        assert!(world_a.last_stats.macro_count > 0);
        assert!(world_a.last_stats.meso_count > 0);
        assert!(world_a.last_stats.micro_count > 0);

        // Verify bit-exact digest and GPU instance transforms.
        assert_eq!(world_a.state_digest(), world_b.state_digest());
        let gpu_a = world_a.export_gpu_instance_transforms();
        let gpu_b = world_b.export_gpu_instance_transforms();
        assert_eq!(gpu_a.len(), 512);
        assert_eq!(gpu_a, gpu_b);
    }

    #[test]
    fn wrap_angle_is_o1_and_finite_guarded() {
        let pi = core::f32::consts::PI;
        assert_eq!(wrap_angle(0.0), 0.0);
        for x in [pi, -pi, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle(x);
            assert!(w.is_finite() && (-pi..=pi).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle(f32::NAN), 0.0);
    }
}
