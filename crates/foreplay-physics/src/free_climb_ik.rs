// SPDX-License-Identifier: MPL-2.0
//! Procedural 4-Limb Free-Climbing, Dyno-Leap, & Mantle-Crest IK System (`MPL-2.0`).
//!
//! Deterministic 120 Hz kinematic solver inspired by Uncharted, Breath of the Wild,
//! and Assassin's Creed free-climbing:
//! - **4-Limb Alternating Reach Graph:** Moves one limb at a time in contralateral
//!   sequence (`LeftHand -> RightFoot -> RightHand -> LeftFoot`), always keeping at
//!   least 3 limbs anchored while traversing walls and overhangs.
//! - **Exact 2-Bone Analytic Pole IK:** Law-of-cosines elbow/knee solver preserving
//!   exact bone lengths `L1` and `L2` across the full reach envelope without drift.
//! - **Pelvis Normal Offset & Spine Slope Tilt:** Holds the pelvis cleanly at `0.34 m`
//!   along the local surface normal and pitches the spine to match vertical and
//!   overhanging rock faces.
//! - **Overhang Stamina Fatigue:** Steep overhangs (`normal.y < -0.15`) accelerate
//!   stamina drain; reaching `0.0` triggers `ClimbState::ExhaustedSlip`.
//! - **Dyno-Leap:** Directional burst jump along/up the wall that consumes stamina
//!   and automatically catches the next valid hold within reach.
//! - **Smooth Mantle-Over-Crest:** Detecting `is_ledge_crest` transitions smoothly
//!   through `ClimbState::MantlingCrest` and deposits the climber standing on top of
//!   the ledge with preserved forward momentum.

use bevy_math::Vec3;
use std::f32::consts::PI;

/// Fixed free-climbing simulation frequency in Hz.
pub const CLIMB_SIM_HZ: u32 = 120;
/// Fixed simulation timestep in seconds (`1 / 120`).
pub const CLIMB_SIM_DT: f32 = 1.0 / CLIMB_SIM_HZ as f32;
/// Canonical pelvis clearance along the outward wall normal (meters).
pub const PELVIS_WALL_OFFSET: f32 = 0.34;
/// Wall normal Y threshold below which a surface counts as an overhang.
pub const OVERHANG_NORMAL_Y_THRESHOLD: f32 = -0.15;

/// High-level state machine for procedural 4-limb free-climbing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClimbState {
    /// Not attached to a climbable surface.
    Detached,
    /// Attached to a wall with all 4 limbs anchored.
    WallAttached,
    /// Actively swinging 1 limb to a new hold while at least 3 limbs remain anchored.
    Reaching,
    /// Airborne directional dyno-leap along or up the wall seeking a catch hold.
    DynoLeap,
    /// Smoothly mantling up and over a detected ledge crest.
    MantlingCrest,
    /// Stamina depleted on the wall; slipping off under gravity.
    ExhaustedSlip,
}

/// Surface query result returned by a [`ClimbSurfaceQuery`] implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClimbSurfaceSample {
    /// Whether a climbable hold or ledge crest was found.
    pub valid: bool,
    /// World-space contact point on the climbable surface.
    pub point: [f32; 3],
    /// Unit outward surface normal at `point`.
    pub normal: [f32; 3],
    /// Hold quality in `0.0..=1.0` (higher = firmer grip, lower stamina drain).
    pub grip_quality: f32,
    /// `true` when this sample lies on a top-out ledge crest ready for mantling.
    pub is_ledge_crest: bool,
}

impl ClimbSurfaceSample {
    /// Returns an invalid empty surface sample.
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            valid: false,
            point: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            grip_quality: 0.0,
            is_ledge_crest: false,
        }
    }
}

/// Spatial surface query abstraction for procedural hold discovery and crest detection.
pub trait ClimbSurfaceQuery {
    /// Probes for a climbable surface hold near `probe_point` searching along `search_dir`.
    fn query_hold(&self, probe_point: [f32; 3], search_dir: [f32; 3]) -> ClimbSurfaceSample;
}

/// Test fixture: vertical planar wall facing `+Z` (`normal = [0, 0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalWallClimbSurface {
    /// Z coordinate of the vertical wall face.
    pub wall_z: f32,
    /// Minimum/maximum X span of the wall.
    pub min_x: f32,
    pub max_x: f32,
    /// Minimum/maximum Y span of the wall.
    pub min_y: f32,
    pub max_y: f32,
    /// Maximum distance from the wall plane for a probe to register a hit.
    pub max_probe_distance: f32,
    /// Uniform grip quality in `0.0..=1.0`.
    pub grip_quality: f32,
}

impl Default for VerticalWallClimbSurface {
    fn default() -> Self {
        Self {
            wall_z: 0.0,
            min_x: -10.0,
            max_x: 10.0,
            min_y: 0.0,
            max_y: 25.0,
            max_probe_distance: 1.5,
            grip_quality: 0.9,
        }
    }
}

impl ClimbSurfaceQuery for VerticalWallClimbSurface {
    fn query_hold(&self, probe_point: [f32; 3], _search_dir: [f32; 3]) -> ClimbSurfaceSample {
        let dist = (probe_point[2] - self.wall_z).abs();
        if dist <= self.max_probe_distance
            && probe_point[0] >= self.min_x
            && probe_point[0] <= self.max_x
            && probe_point[1] >= self.min_y
            && probe_point[1] <= self.max_y
        {
            ClimbSurfaceSample {
                valid: true,
                point: [probe_point[0], probe_point[1], self.wall_z],
                normal: [0.0, 0.0, 1.0],
                grip_quality: self.grip_quality,
                is_ledge_crest: false,
            }
        } else {
            ClimbSurfaceSample::invalid()
        }
    }
}

/// Test fixture: overhanging inclined rock face with downward-tilted normal (`normal.y < -0.15`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverhangClimbSurface {
    /// Reference point on the overhang plane.
    pub origin: [f32; 3],
    /// Outward unit normal of the overhang (must have `normal.y < -0.15`).
    pub normal: [f32; 3],
    /// Horizontal half-width along X.
    pub half_width: f32,
    /// Minimum/maximum Y extent of the overhang.
    pub min_y: f32,
    pub max_y: f32,
    /// Maximum perpendicular distance from the plane to return a valid hold.
    pub max_probe_distance: f32,
    /// Uniform grip quality in `0.0..=1.0`.
    pub grip_quality: f32,
}

impl Default for OverhangClimbSurface {
    fn default() -> Self {
        // 30-degree overhang: normal.y = -0.5 (< -0.15), normal.z = 0.8660254.
        let angle = 30.0_f32.to_radians();
        Self {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, -angle.sin(), angle.cos()],
            half_width: 10.0,
            min_y: 0.0,
            max_y: 25.0,
            max_probe_distance: 1.8,
            grip_quality: 0.72,
        }
    }
}

impl ClimbSurfaceQuery for OverhangClimbSurface {
    fn query_hold(&self, probe_point: [f32; 3], _search_dir: [f32; 3]) -> ClimbSurfaceSample {
        let p = Vec3::from_array(probe_point);
        let o = Vec3::from_array(self.origin);
        let n = Vec3::from_array(self.normal).normalize_or_zero();
        let signed_dist = (p - o).dot(n);
        let projected = p - n * signed_dist;

        if signed_dist.abs() <= self.max_probe_distance
            && (projected.x - o.x).abs() <= self.half_width
            && projected.y >= self.min_y
            && projected.y <= self.max_y
        {
            ClimbSurfaceSample {
                valid: true,
                point: projected.to_array(),
                normal: n.to_array(),
                grip_quality: self.grip_quality,
                is_ledge_crest: false,
            }
        } else {
            ClimbSurfaceSample::invalid()
        }
    }
}

/// Test fixture: vertical climbable wall topped by a mantleable ledge crest at `crest_y`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteppedLedgeClimbSurface {
    /// Z coordinate of the vertical wall face.
    pub wall_z: f32,
    /// Horizontal half-width along X.
    pub half_width: f32,
    /// Bottom Y of the climbable wall.
    pub min_y: f32,
    /// Height Y of the top-out ledge crest.
    pub crest_y: f32,
    /// Vertical capture band around `crest_y` that reports `is_ledge_crest = true`.
    pub crest_band: f32,
    /// Maximum distance from the wall plane for a valid query.
    pub max_probe_distance: f32,
    /// Grip quality along the wall and lip.
    pub grip_quality: f32,
}

impl Default for SteppedLedgeClimbSurface {
    fn default() -> Self {
        Self {
            wall_z: 0.0,
            half_width: 10.0,
            min_y: 0.0,
            crest_y: 4.0,
            crest_band: 0.35,
            max_probe_distance: 1.5,
            grip_quality: 0.92,
        }
    }
}

impl ClimbSurfaceQuery for SteppedLedgeClimbSurface {
    fn query_hold(&self, probe_point: [f32; 3], _search_dir: [f32; 3]) -> ClimbSurfaceSample {
        let dist = (probe_point[2] - self.wall_z).abs();
        if dist > self.max_probe_distance || probe_point[0].abs() > self.half_width {
            return ClimbSurfaceSample::invalid();
        }
        if probe_point[1] >= self.crest_y - self.crest_band
            && probe_point[1] <= self.crest_y + self.crest_band * 2.0
        {
            return ClimbSurfaceSample {
                valid: true,
                point: [probe_point[0], self.crest_y, self.wall_z],
                normal: [0.0, 0.0, 1.0],
                grip_quality: self.grip_quality,
                is_ledge_crest: true,
            };
        }
        if probe_point[1] >= self.min_y && probe_point[1] < self.crest_y - self.crest_band {
            return ClimbSurfaceSample {
                valid: true,
                point: [probe_point[0], probe_point[1], self.wall_z],
                normal: [0.0, 0.0, 1.0],
                grip_quality: self.grip_quality,
                is_ledge_crest: false,
            };
        }
        ClimbSurfaceSample::invalid()
    }
}

/// Identifier for each of the four climbing limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LimbId {
    LeftHand,
    RightHand,
    LeftFoot,
    RightFoot,
}

impl LimbId {
    /// All four limbs in canonical storage order.
    pub const ALL: [Self; 4] = [
        Self::LeftHand,
        Self::RightHand,
        Self::LeftFoot,
        Self::RightFoot,
    ];

    /// Contralateral alternating reach order for natural 4-limb climbing cadence.
    pub const CONTRALATERAL_ORDER: [Self; 4] = [
        Self::LeftHand,
        Self::RightFoot,
        Self::RightHand,
        Self::LeftFoot,
    ];

    /// Returns the array index (`0..4`) for this limb.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::LeftHand => 0,
            Self::RightHand => 1,
            Self::LeftFoot => 2,
            Self::RightFoot => 3,
        }
    }

    /// Returns `true` for hands, `false` for feet.
    #[must_use]
    pub const fn is_hand(self) -> bool {
        matches!(self, Self::LeftHand | Self::RightHand)
    }

    /// Rest hold offset `(right, up)` in meters relative to the wall-projected pelvis.
    #[must_use]
    pub const fn rest_wall_offset(self) -> [f32; 2] {
        match self {
            Self::LeftHand => [-0.28, 0.52],
            Self::RightHand => [0.28, 0.52],
            Self::LeftFoot => [-0.20, -0.54],
            Self::RightFoot => [0.20, -0.54],
        }
    }

    /// Socket offset `(right, up, normal)` in meters relative to the pelvis center.
    #[must_use]
    pub const fn socket_local_offset(self) -> [f32; 3] {
        match self {
            Self::LeftHand => [-0.20, 0.44, 0.0],
            Self::RightHand => [0.20, 0.44, 0.0],
            Self::LeftFoot => [-0.11, -0.06, 0.0],
            Self::RightFoot => [0.11, -0.06, 0.0],
        }
    }

    /// Default upper (`L1`) and lower (`L2`) bone lengths in meters.
    #[must_use]
    pub const fn default_bone_lengths(self) -> (f32, f32) {
        if self.is_hand() {
            // Upper arm + forearm.
            (0.32, 0.30)
        } else {
            // Thigh + shin.
            (0.43, 0.42)
        }
    }
}

/// Output of the exact 2-bone analytic elbow/knee pole IK solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBoneIkSolution {
    /// Root joint position (shoulder or hip) in world space.
    pub root: [f32; 3],
    /// Solved mid joint position (elbow or knee) in world space.
    pub mid: [f32; 3],
    /// Solved end effector position (hand or foot) in world space.
    pub end: [f32; 3],
    /// `true` if target distance exceeded `(L1 + L2)` or fell below `|L1 - L2|`.
    pub clamped: bool,
}

impl TwoBoneIkSolution {
    /// Solved upper bone length `|mid - root|`.
    #[must_use]
    pub fn upper_length(&self) -> f32 {
        (Vec3::from_array(self.mid) - Vec3::from_array(self.root)).length()
    }

    /// Solved lower bone length `|end - mid|`.
    #[must_use]
    pub fn lower_length(&self) -> f32 {
        (Vec3::from_array(self.end) - Vec3::from_array(self.mid)).length()
    }
}

/// Solves exact 2-bone analytic IK preserving bone lengths `l1` and `l2` using the law of cosines.
///
/// The elbow/knee joint (`mid`) bends cleanly toward `pole_hint` in the plane orthogonal to the
/// root-to-target axis. For every finite input with `l1 > 0` and `l2 > 0`, the returned joint
/// positions satisfy `|mid - root| == l1` and `|end - mid| == l2`.
#[must_use]
pub fn solve_two_bone_ik(
    root: [f32; 3],
    target: [f32; 3],
    pole_hint: [f32; 3],
    l1: f32,
    l2: f32,
) -> TwoBoneIkSolution {
    let root_v = Vec3::from_array(root);
    let target_v = Vec3::from_array(target);
    let pole_v = Vec3::from_array(pole_hint);
    let safe_l1 = l1.max(1e-4);
    let safe_l2 = l2.max(1e-4);

    let to_target = target_v - root_v;
    let raw_dist = to_target.length();
    let dir = if raw_dist > 1e-6 {
        to_target / raw_dist
    } else {
        Vec3::Y
    };

    let min_reach = (safe_l1 - safe_l2).abs() + 1e-5;
    let max_reach = safe_l1 + safe_l2 - 1e-5;
    let clamped = raw_dist < min_reach || raw_dist > max_reach;
    let dist = raw_dist.clamp(min_reach, max_reach);

    let cos_angle = ((safe_l1 * safe_l1 + dist * dist - safe_l2 * safe_l2)
        / (2.0 * safe_l1 * dist))
        .clamp(-1.0, 1.0);
    let sin_angle = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();

    let pole_rel = pole_v - root_v;
    let pole_perp = pole_rel - dir * pole_rel.dot(dir);
    let bend_dir = if pole_perp.length_squared() > 1e-8 {
        pole_perp.normalize()
    } else {
        let fallback = if dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Z };
        dir.cross(fallback).normalize_or_zero()
    };

    let mid_v = root_v + dir * (safe_l1 * cos_angle) + bend_dir * (safe_l1 * sin_angle);
    let end_v = root_v + dir * dist;

    TwoBoneIkSolution {
        root: root_v.to_array(),
        mid: mid_v.to_array(),
        end: end_v.to_array(),
        clamped,
    }
}

/// Per-limb reach, swing arc, anchor status, and 2-bone IK solution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimbReachState {
    /// Which limb this state tracks.
    pub limb: LimbId,
    /// Current world-space hold/effector position.
    pub current_hold: [f32; 3],
    /// World-space hold where the current swing began.
    pub start_hold: [f32; 3],
    /// Destination world-space hold for the current/latest reach.
    pub target_hold: [f32; 3],
    /// Normalized swing progress in `0.0..=1.0` (`1.0` when settled on hold).
    pub swing_progress: f32,
    /// Whether this limb is currently anchored firmly to the wall.
    pub anchored: bool,
    /// Quality of the current hold in `0.0..=1.0`.
    pub grip_quality: f32,
    /// Upper segment bone length (`L1`, meters).
    pub upper_bone_length: f32,
    /// Lower segment bone length (`L2`, meters).
    pub lower_bone_length: f32,
    /// Latest exact 2-bone analytic IK solution for this limb.
    pub ik: TwoBoneIkSolution,
}

impl LimbReachState {
    /// Constructs a new limb reach state with anatomical default bone lengths.
    #[must_use]
    pub fn new(limb: LimbId, initial_hold: [f32; 3]) -> Self {
        let (l1, l2) = limb.default_bone_lengths();
        let ik = solve_two_bone_ik(initial_hold, initial_hold, [0.0, 0.0, 1.0], l1, l2);
        Self {
            limb,
            current_hold: initial_hold,
            start_hold: initial_hold,
            target_hold: initial_hold,
            swing_progress: 1.0,
            anchored: false,
            grip_quality: 1.0,
            upper_bone_length: l1,
            lower_bone_length: l2,
            ik,
        }
    }

    /// Evaluates and stores the exact 2-bone analytic IK from `root` to `current_hold`.
    pub fn update_ik(&mut self, root: [f32; 3], pole_hint: [f32; 3]) -> TwoBoneIkSolution {
        let sol = solve_two_bone_ik(
            root,
            self.current_hold,
            pole_hint,
            self.upper_bone_length,
            self.lower_bone_length,
        );
        self.ik = sol;
        sol
    }
}

/// Tuning parameters for [`FreeClimbController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeClimbConfig {
    /// Pelvis clearance offset along the outward wall normal (meters).
    pub pelvis_wall_offset: f32,
    /// Maximum tangential stride distance per single-limb reach (meters).
    pub reach_stride: f32,
    /// Duration of a single limb swing arc (seconds).
    pub reach_duration_sec: f32,
    /// Outward arc clearance height during limb swing (meters).
    pub swing_arc_lift: f32,
    /// Wall normal Y threshold below which overhang fatigue applies.
    pub overhang_normal_y_threshold: f32,
    /// Baseline stamina drain per second while holding a vertical wall.
    pub base_stamina_drain_per_sec: f32,
    /// Additional stamina drain per second at full directional climb input.
    pub move_stamina_drain_per_sec: f32,
    /// Multiplier applied to stamina drain on overhanging surfaces.
    pub overhang_drain_multiplier: f32,
    /// Stamina recovery rate per second while detached.
    pub detached_stamina_regen_per_sec: f32,
    /// Stamina cost to launch a Dyno-Leap.
    pub dyno_stamina_cost: f32,
    /// Initial launch speed for a Dyno-Leap (m/s).
    pub dyno_speed: f32,
    /// Maximum flight time before an uncaught Dyno-Leap detaches (seconds).
    pub max_dyno_duration_sec: f32,
    /// Catch distance from the wall plane during a Dyno-Leap (meters).
    pub dyno_catch_radius: f32,
    /// Gravity acceleration used during Dyno-Leap and ExhaustedSlip (m/s^2).
    pub gravity: f32,
    /// Duration of a smooth mantle-over-crest transition (seconds).
    pub mantle_duration_sec: f32,
    /// Preserved forward exit speed when completing a mantle-over-crest (m/s).
    pub mantle_exit_speed: f32,
}

impl Default for FreeClimbConfig {
    fn default() -> Self {
        Self {
            pelvis_wall_offset: PELVIS_WALL_OFFSET,
            reach_stride: 0.42,
            reach_duration_sec: 0.16,
            swing_arc_lift: 0.10,
            overhang_normal_y_threshold: OVERHANG_NORMAL_Y_THRESHOLD,
            base_stamina_drain_per_sec: 0.03,
            move_stamina_drain_per_sec: 0.05,
            overhang_drain_multiplier: 6.5,
            detached_stamina_regen_per_sec: 0.35,
            dyno_stamina_cost: 0.22,
            dyno_speed: 6.0,
            max_dyno_duration_sec: 0.75,
            dyno_catch_radius: 1.15,
            gravity: 9.81,
            mantle_duration_sec: 0.36,
            mantle_exit_speed: 3.2,
        }
    }
}

/// Per-tick player intent fed into [`FreeClimbController::step_120hz`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FreeClimbInput {
    /// Wall-space directional movement `[right, up]`, each clamped to `-1.0..=1.0`.
    pub move_input: [f32; 2],
    /// Request a directional Dyno-Leap burst along the wall.
    pub dyno_jump: bool,
    /// Request immediate detachment from the wall.
    pub detach: bool,
    /// Request attachment to a nearby wall when currently `Detached`.
    pub grab_wall: bool,
}

/// Snapshot emitted after each 120 Hz step of [`FreeClimbController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeClimbStepOutput {
    pub state: ClimbState,
    pub pelvis_pos: [f32; 3],
    pub velocity: [f32; 3],
    pub wall_normal: [f32; 3],
    pub spine_tilt_rad: f32,
    pub stamina: f32,
    pub anchored_limbs: usize,
    pub active_swing_limb: Option<LimbId>,
    pub mantle_completed_this_tick: bool,
    pub dyno_caught_this_tick: bool,
}

#[inline]
fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_mix_f32(hash: &mut u64, value: f32) {
    let normalized = if value == 0.0 { 0.0_f32 } else { value };
    fnv1a_mix(hash, &normalized.to_bits().to_le_bytes());
}

#[inline]
fn fnv1a_mix_vec3(hash: &mut u64, v: [f32; 3]) {
    fnv1a_mix_f32(hash, v[0]);
    fnv1a_mix_f32(hash, v[1]);
    fnv1a_mix_f32(hash, v[2]);
}

/// Computes an orthonormal wall tangent frame `(wall_right, wall_up, wall_normal)` from `normal`.
fn wall_tangent_frame(normal: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = if normal.length_squared() > 1e-8 {
        normal.normalize()
    } else {
        Vec3::Z
    };
    let raw_right = Vec3::Y.cross(n);
    let right = if raw_right.length_squared() > 1e-6 {
        raw_right.normalize()
    } else {
        Vec3::X
    };
    let up = n.cross(right).normalize_or_zero();
    (right, up, n)
}

/// Procedural 4-limb free-climbing, dyno-leap, and mantle-crest controller stepped at 120 Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeClimbController {
    pub config: FreeClimbConfig,
    pub state: ClimbState,
    pub pelvis_pos: [f32; 3],
    pub velocity: [f32; 3],
    pub wall_normal: [f32; 3],
    pub wall_right: [f32; 3],
    pub wall_up: [f32; 3],
    pub spine_tilt_rad: f32,
    pub stamina: f32,
    pub limbs: [LimbReachState; 4],
    pub active_swing_limb: Option<LimbId>,
    pub next_limb_cursor: usize,
    pub dyno_timer: f32,
    pub mantle_progress: f32,
    pub mantle_start_pos: [f32; 3],
    pub mantle_target_pos: [f32; 3],
    pub mantle_exit_forward: [f32; 3],
    pub tick: u64,
    pub total_reaches_completed: u32,
    pub total_dynos_caught: u32,
    pub total_mantles_completed: u32,
}

impl Default for FreeClimbController {
    fn default() -> Self {
        Self::new([0.0, 1.0, 0.34], FreeClimbConfig::default())
    }
}

impl FreeClimbController {
    /// Creates a new detached free-climb controller positioned at `pelvis_pos`.
    #[must_use]
    pub fn new(pelvis_pos: [f32; 3], config: FreeClimbConfig) -> Self {
        let limbs = [
            LimbReachState::new(LimbId::LeftHand, pelvis_pos),
            LimbReachState::new(LimbId::RightHand, pelvis_pos),
            LimbReachState::new(LimbId::LeftFoot, pelvis_pos),
            LimbReachState::new(LimbId::RightFoot, pelvis_pos),
        ];
        Self {
            config,
            state: ClimbState::Detached,
            pelvis_pos,
            velocity: [0.0; 3],
            wall_normal: [0.0, 0.0, 1.0],
            wall_right: [1.0, 0.0, 0.0],
            wall_up: [0.0, 1.0, 0.0],
            spine_tilt_rad: 0.0,
            stamina: 1.0,
            limbs,
            active_swing_limb: None,
            next_limb_cursor: 0,
            dyno_timer: 0.0,
            mantle_progress: 0.0,
            mantle_start_pos: pelvis_pos,
            mantle_target_pos: pelvis_pos,
            mantle_exit_forward: [0.0, 0.0, -1.0],
            tick: 0,
            total_reaches_completed: 0,
            total_dynos_caught: 0,
            total_mantles_completed: 0,
        }
    }

    /// Returns the number of limbs currently anchored to the surface (`0..=4`).
    #[must_use]
    pub fn anchored_limb_count(&self) -> usize {
        self.limbs.iter().filter(|l| l.anchored).count()
    }

    /// Attempts to attach to a climbable surface probed along `search_dir`.
    pub fn try_attach<Q: ClimbSurfaceQuery>(&mut self, surface: &Q, search_dir: [f32; 3]) -> bool {
        if self.stamina <= 0.05 {
            return false;
        }
        let sample = surface.query_hold(self.pelvis_pos, search_dir);
        if !sample.valid || sample.grip_quality <= 0.05 {
            return false;
        }
        self.attach_at_sample(surface, sample);
        true
    }

    fn attach_at_sample<Q: ClimbSurfaceQuery>(&mut self, surface: &Q, sample: ClimbSurfaceSample) {
        let (right, up, normal) = wall_tangent_frame(Vec3::from_array(sample.normal));
        self.wall_right = right.to_array();
        self.wall_up = up.to_array();
        self.wall_normal = normal.to_array();
        self.spine_tilt_rad = (-normal.y).clamp(-1.0, 1.0).asin();

        let wall_center = Vec3::from_array(sample.point);
        let pelvis = wall_center + normal * self.config.pelvis_wall_offset;
        self.pelvis_pos = pelvis.to_array();
        self.velocity = [0.0; 3];
        self.active_swing_limb = None;
        self.dyno_timer = 0.0;
        self.state = ClimbState::WallAttached;

        for limb_id in LimbId::ALL {
            let [rx, ry] = limb_id.rest_wall_offset();
            let desired = wall_center + right * rx + up * ry;
            let limb_sample = surface.query_hold(desired.to_array(), (-normal).to_array());
            let hold_pt = if limb_sample.valid {
                limb_sample.point
            } else {
                desired.to_array()
            };
            let limb = &mut self.limbs[limb_id.index()];
            limb.current_hold = hold_pt;
            limb.start_hold = hold_pt;
            limb.target_hold = hold_pt;
            limb.swing_progress = 1.0;
            limb.anchored = true;
            limb.grip_quality = if limb_sample.valid {
                limb_sample.grip_quality
            } else {
                sample.grip_quality
            };
        }

        self.solve_all_limb_ik();
    }

    fn start_mantle(&mut self, crest_sample: ClimbSurfaceSample) {
        let normal = Vec3::from_array(crest_sample.normal).normalize_or_zero();
        let horiz_fwd = Vec3::new(-normal.x, 0.0, -normal.z);
        let exit_fwd = if horiz_fwd.length_squared() > 1e-6 {
            horiz_fwd.normalize()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        let crest_pt = Vec3::from_array(crest_sample.point);
        let target = crest_pt + exit_fwd * 0.55 + Vec3::Y * 0.92;

        self.state = ClimbState::MantlingCrest;
        self.active_swing_limb = None;
        self.mantle_progress = 0.0;
        self.mantle_start_pos = self.pelvis_pos;
        self.mantle_target_pos = target.to_array();
        self.mantle_exit_forward = exit_fwd.to_array();

        // Plant both hands onto the ledge crest lip for visual IK continuity.
        let right = Vec3::from_array(self.wall_right);
        for (limb_id, side) in [(LimbId::LeftHand, -0.24_f32), (LimbId::RightHand, 0.24_f32)] {
            let lip_hold = (crest_pt + right * side).to_array();
            let limb = &mut self.limbs[limb_id.index()];
            limb.current_hold = lip_hold;
            limb.target_hold = lip_hold;
            limb.swing_progress = 1.0;
            limb.anchored = true;
        }
        self.solve_all_limb_ik();
    }

    fn solve_all_limb_ik(&mut self) {
        let pelvis = Vec3::from_array(self.pelvis_pos);
        let right = Vec3::from_array(self.wall_right);
        let up = Vec3::from_array(self.wall_up);
        let normal = Vec3::from_array(self.wall_normal);

        for limb_id in LimbId::ALL {
            let [sx, sy, sz] = limb_id.socket_local_offset();
            let root = pelvis + right * sx + up * sy + normal * sz;
            // Elbows flare slightly outward and downward; knees flare outward along wall normal.
            let side_sign = if matches!(limb_id, LimbId::LeftHand | LimbId::LeftFoot) {
                -1.0
            } else {
                1.0
            };
            let pole_hint = if limb_id.is_hand() {
                root + right * (side_sign * 0.35) - up * 0.25 + normal * 0.25
            } else {
                root + right * (side_sign * 0.22) + up * 0.10 + normal * 0.45
            };
            self.limbs[limb_id.index()].update_ik(root.to_array(), pole_hint.to_array());
        }
    }

    /// Advances the free-climbing simulation by one deterministic 120 Hz tick.
    pub fn step_120hz<Q: ClimbSurfaceQuery>(
        &mut self,
        surface: &Q,
        input: FreeClimbInput,
    ) -> FreeClimbStepOutput {
        self.tick = self.tick.saturating_add(1);
        let dt = CLIMB_SIM_DT;
        let mut mantle_completed_this_tick = false;
        let mut dyno_caught_this_tick = false;

        match self.state {
            ClimbState::Detached => {
                self.stamina = (self.stamina + self.config.detached_stamina_regen_per_sec * dt)
                    .clamp(0.0, 1.0);
                if input.grab_wall {
                    let search_dir = (-Vec3::from_array(self.wall_normal)).to_array();
                    let _ = self.try_attach(surface, search_dir);
                }
            }
            ClimbState::ExhaustedSlip => {
                let mut vel = Vec3::from_array(self.velocity);
                let mut pos = Vec3::from_array(self.pelvis_pos);
                vel.y -= self.config.gravity * dt;
                pos += vel * dt;
                self.velocity = vel.to_array();
                self.pelvis_pos = pos.to_array();
                self.solve_all_limb_ik();
            }
            ClimbState::DynoLeap => {
                let mut vel = Vec3::from_array(self.velocity);
                let mut pos = Vec3::from_array(self.pelvis_pos);
                vel.y -= self.config.gravity * dt;
                pos += vel * dt;
                self.velocity = vel.to_array();
                self.pelvis_pos = pos.to_array();
                self.dyno_timer += dt;

                // After brief launch clearance, probe for a catchable hold or crest.
                if self.dyno_timer >= 0.08 {
                    let normal = Vec3::from_array(self.wall_normal);
                    let up = Vec3::from_array(self.wall_up);
                    let probe = pos + up * 0.42;
                    let sample = surface.query_hold(probe.to_array(), (-normal).to_array());
                    if sample.valid {
                        let dist = (probe - Vec3::from_array(sample.point)).length();
                        if dist <= self.config.dyno_catch_radius {
                            if sample.is_ledge_crest {
                                self.start_mantle(sample);
                            } else {
                                self.attach_at_sample(surface, sample);
                                self.total_dynos_caught = self.total_dynos_caught.saturating_add(1);
                                dyno_caught_this_tick = true;
                            }
                        }
                    }
                }

                if self.state == ClimbState::DynoLeap
                    && self.dyno_timer >= self.config.max_dyno_duration_sec
                {
                    self.state = ClimbState::Detached;
                }
                self.solve_all_limb_ik();
            }
            ClimbState::MantlingCrest => {
                let dur = self.config.mantle_duration_sec.max(1e-3);
                self.mantle_progress = (self.mantle_progress + dt / dur).min(1.0);
                let t = self.mantle_progress;
                // Smoothstep horizontal glide + faster vertical lift so pelvis clears the lip cleanly.
                let smooth_t = t * t * (3.0 - 2.0 * t);
                let lift_t = (t * 1.45).min(1.0);
                let smooth_lift = lift_t * lift_t * (3.0 - 2.0 * lift_t);

                let start = Vec3::from_array(self.mantle_start_pos);
                let target = Vec3::from_array(self.mantle_target_pos);
                let pos = Vec3::new(
                    start.x + (target.x - start.x) * smooth_t,
                    start.y + (target.y - start.y) * smooth_lift,
                    start.z + (target.z - start.z) * smooth_t,
                );
                self.pelvis_pos = pos.to_array();
                self.spine_tilt_rad *= 1.0 - smooth_t;

                if self.mantle_progress >= 1.0 {
                    self.pelvis_pos = self.mantle_target_pos;
                    let exit_fwd = Vec3::from_array(self.mantle_exit_forward);
                    self.velocity = (exit_fwd * self.config.mantle_exit_speed).to_array();
                    self.spine_tilt_rad = 0.0;
                    for limb in &mut self.limbs {
                        limb.anchored = false;
                    }
                    self.state = ClimbState::Detached;
                    self.total_mantles_completed = self.total_mantles_completed.saturating_add(1);
                    mantle_completed_this_tick = true;
                }
                self.solve_all_limb_ik();
            }
            ClimbState::WallAttached | ClimbState::Reaching => {
                if input.detach {
                    for limb in &mut self.limbs {
                        limb.anchored = false;
                    }
                    self.active_swing_limb = None;
                    self.state = ClimbState::Detached;
                } else {
                    self.step_attached_climbing(surface, input, dt);
                }
            }
        }

        FreeClimbStepOutput {
            state: self.state,
            pelvis_pos: self.pelvis_pos,
            velocity: self.velocity,
            wall_normal: self.wall_normal,
            spine_tilt_rad: self.spine_tilt_rad,
            stamina: self.stamina,
            anchored_limbs: self.anchored_limb_count(),
            active_swing_limb: self.active_swing_limb,
            mantle_completed_this_tick,
            dyno_caught_this_tick,
        }
    }

    fn step_attached_climbing<Q: ClimbSurfaceQuery>(
        &mut self,
        surface: &Q,
        input: FreeClimbInput,
        dt: f32,
    ) {
        let move_r = input.move_input[0].clamp(-1.0, 1.0);
        let move_u = input.move_input[1].clamp(-1.0, 1.0);
        let move_mag = (move_r * move_r + move_u * move_u).sqrt().min(1.0);

        // 1. Overhang-aware stamina fatigue.
        let mut drain = self.config.base_stamina_drain_per_sec
            + self.config.move_stamina_drain_per_sec * move_mag;
        if self.wall_normal[1] < self.config.overhang_normal_y_threshold {
            let severity = ((-self.wall_normal[1] - (-self.config.overhang_normal_y_threshold))
                / (1.0 - (-self.config.overhang_normal_y_threshold)))
                .clamp(0.0, 1.0);
            drain *= self.config.overhang_drain_multiplier * (1.0 + severity);
        }
        self.stamina = (self.stamina - drain * dt).max(0.0);

        if self.stamina <= 0.0 {
            let n = Vec3::from_array(self.wall_normal);
            self.velocity = (n * 1.4 + Vec3::new(0.0, -1.8, 0.0)).to_array();
            for limb in &mut self.limbs {
                limb.anchored = false;
            }
            self.active_swing_limb = None;
            self.state = ClimbState::ExhaustedSlip;
            self.solve_all_limb_ik();
            return;
        }

        let right = Vec3::from_array(self.wall_right);
        let up = Vec3::from_array(self.wall_up);
        let normal = Vec3::from_array(self.wall_normal);

        // 2. Dyno-Leap launch.
        if input.dyno_jump && self.stamina >= self.config.dyno_stamina_cost {
            self.stamina = (self.stamina - self.config.dyno_stamina_cost).max(0.0);
            let tangent_dir = if move_mag > 0.1 {
                (right * move_r + up * move_u).normalize_or_zero()
            } else {
                up
            };
            let launch_dir = (tangent_dir + normal * 0.18).normalize_or_zero();
            self.velocity = (launch_dir * self.config.dyno_speed).to_array();
            for limb in &mut self.limbs {
                limb.anchored = false;
            }
            self.active_swing_limb = None;
            self.dyno_timer = 0.0;
            self.state = ClimbState::DynoLeap;
            self.solve_all_limb_ik();
            return;
        }

        // 3. Ledge-crest detection when climbing upward.
        if move_u > 0.1 {
            let crest_probe = Vec3::from_array(self.pelvis_pos) + up * 0.72;
            let crest_sample = surface.query_hold(crest_probe.to_array(), (-normal).to_array());
            if crest_sample.valid && crest_sample.is_ledge_crest {
                self.start_mantle(crest_sample);
                return;
            }
        }

        // 4. Advance active single-limb swing arc (keeping >= 3 limbs anchored).
        if let Some(swing_id) = self.active_swing_limb {
            let dur = self.config.reach_duration_sec.max(1e-3);
            let limb = &mut self.limbs[swing_id.index()];
            limb.swing_progress = (limb.swing_progress + dt / dur).min(1.0);
            let t = limb.swing_progress;
            let smooth = t * t * (3.0 - 2.0 * t);
            let start = Vec3::from_array(limb.start_hold);
            let target = Vec3::from_array(limb.target_hold);
            let lift = (PI * t).sin() * self.config.swing_arc_lift;
            let pos = start.lerp(target, smooth) + normal * lift;
            limb.current_hold = pos.to_array();

            if limb.swing_progress >= 1.0 {
                limb.current_hold = limb.target_hold;
                limb.anchored = true;
                self.active_swing_limb = None;
                self.state = ClimbState::WallAttached;
                self.total_reaches_completed = self.total_reaches_completed.saturating_add(1);
            }
        }

        // 5. Initiate next contralateral single-limb reach when all 4 limbs are anchored.
        if self.active_swing_limb.is_none() && move_mag > 0.05 {
            let chosen = LimbId::CONTRALATERAL_ORDER[self.next_limb_cursor % 4];
            self.next_limb_cursor = (self.next_limb_cursor + 1) % 4;

            let pelvis = Vec3::from_array(self.pelvis_pos);
            let [rx, ry] = chosen.rest_wall_offset();
            let desired = pelvis
                + right * (rx + move_r * self.config.reach_stride)
                + up * (ry + move_u * self.config.reach_stride)
                - normal * self.config.pelvis_wall_offset;

            let sample = surface.query_hold(desired.to_array(), (-normal).to_array());
            if sample.valid {
                if sample.is_ledge_crest && move_u > 0.0 {
                    self.start_mantle(sample);
                    return;
                }
                let limb = &mut self.limbs[chosen.index()];
                limb.start_hold = limb.current_hold;
                limb.target_hold = sample.point;
                limb.swing_progress = 0.0;
                limb.anchored = false;
                limb.grip_quality = sample.grip_quality;
                self.active_swing_limb = Some(chosen);
                self.state = ClimbState::Reaching;
            }
        }

        // 6. Smooth pelvis tracking along wall tangent & exact normal offset + spine tilt.
        let mut hold_centroid = Vec3::ZERO;
        for limb in &self.limbs {
            hold_centroid += Vec3::from_array(limb.target_hold);
        }
        hold_centroid *= 0.25;

        let center_sample = surface.query_hold(hold_centroid.to_array(), (-normal).to_array());
        if center_sample.valid {
            let (new_r, new_u, new_n) = wall_tangent_frame(Vec3::from_array(center_sample.normal));
            self.wall_right = new_r.to_array();
            self.wall_up = new_u.to_array();
            self.wall_normal = new_n.to_array();
            self.spine_tilt_rad = (-new_n.y).clamp(-1.0, 1.0).asin();

            let target_pelvis =
                Vec3::from_array(center_sample.point) + new_n * self.config.pelvis_wall_offset;
            let current_pelvis = Vec3::from_array(self.pelvis_pos);
            let blend = (14.0 * dt).clamp(0.0, 1.0);
            let next_pelvis = current_pelvis.lerp(target_pelvis, blend);
            self.velocity = ((next_pelvis - current_pelvis) / dt).to_array();
            self.pelvis_pos = next_pelvis.to_array();
        }

        self.solve_all_limb_ik();
    }

    /// Canonical 64-bit FNV-1a digest over all deterministic climbing & IK state fields.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_mix(&mut h, b"foreplay.free_climb_ik.v1");
        let state_id: u8 = match self.state {
            ClimbState::Detached => 0,
            ClimbState::WallAttached => 1,
            ClimbState::Reaching => 2,
            ClimbState::DynoLeap => 3,
            ClimbState::MantlingCrest => 4,
            ClimbState::ExhaustedSlip => 5,
        };
        fnv1a_mix(&mut h, &[state_id]);
        fnv1a_mix_vec3(&mut h, self.pelvis_pos);
        fnv1a_mix_vec3(&mut h, self.velocity);
        fnv1a_mix_vec3(&mut h, self.wall_normal);
        fnv1a_mix_f32(&mut h, self.spine_tilt_rad);
        fnv1a_mix_f32(&mut h, self.stamina);
        for limb in &self.limbs {
            fnv1a_mix(&mut h, &[limb.limb.index() as u8, u8::from(limb.anchored)]);
            fnv1a_mix_vec3(&mut h, limb.current_hold);
            fnv1a_mix_vec3(&mut h, limb.target_hold);
            fnv1a_mix_f32(&mut h, limb.swing_progress);
            fnv1a_mix_vec3(&mut h, limb.ik.mid);
            fnv1a_mix_vec3(&mut h, limb.ik.end);
        }
        let swing_id: u8 = self.active_swing_limb.map_or(255, |l| l.index() as u8);
        fnv1a_mix(&mut h, &[swing_id, (self.next_limb_cursor & 0xff) as u8]);
        fnv1a_mix_f32(&mut h, self.dyno_timer);
        fnv1a_mix_f32(&mut h, self.mantle_progress);
        fnv1a_mix(&mut h, &self.tick.to_le_bytes());
        fnv1a_mix(&mut h, &self.total_reaches_completed.to_le_bytes());
        fnv1a_mix(&mut h, &self.total_dynos_caught.to_le_bytes());
        fnv1a_mix(&mut h, &self.total_mantles_completed.to_le_bytes());
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_limb_alternating_reach_keeps_at_least_three_anchored_holds() {
        let wall = VerticalWallClimbSurface::default();
        let mut ctrl = FreeClimbController::new([0.0, 2.0, 0.34], FreeClimbConfig::default());
        assert!(ctrl.try_attach(&wall, [0.0, 0.0, -1.0]));
        assert_eq!(ctrl.state, ClimbState::WallAttached);
        assert_eq!(ctrl.anchored_limb_count(), 4);

        let start_y = ctrl.pelvis_pos[1];
        let mut saw_reaching = false;
        let mut moved_limbs = [false; 4];

        for _ in 0..240 {
            let out = ctrl.step_120hz(
                &wall,
                FreeClimbInput {
                    move_input: [0.25, 1.0],
                    ..Default::default()
                },
            );
            assert!(
                out.anchored_limbs >= 3,
                "4-limb reach graph must keep >= 3 limbs anchored, got {}",
                out.anchored_limbs
            );
            if let Some(swing) = out.active_swing_limb {
                saw_reaching = true;
                moved_limbs[swing.index()] = true;
            }
            // Pelvis stays cleanly offset 0.34 m along wall normal.
            assert!(
                (out.pelvis_pos[2] - (wall.wall_z + PELVIS_WALL_OFFSET)).abs() < 1e-3,
                "pelvis normal offset drifted: z={}",
                out.pelvis_pos[2]
            );
        }

        assert!(saw_reaching, "climber should enter Reaching state");
        assert!(
            moved_limbs.iter().all(|&m| m),
            "all 4 limbs should alternate reaches: {moved_limbs:?}"
        );
        assert!(
            ctrl.pelvis_pos[1] > start_y + 1.0,
            "climber should ascend significantly: start={start_y}, end={}",
            ctrl.pelvis_pos[1]
        );
        assert!(ctrl.total_reaches_completed >= 8);
    }

    #[test]
    fn two_bone_analytic_ik_preserves_bone_lengths_across_reach_envelope() {
        let root = [0.2, 1.5, 0.34];
        let pole = [0.5, 1.3, 0.70];
        let l1 = 0.32_f32;
        let l2 = 0.30_f32;

        let targets = [
            [0.25, 1.85, 0.05],  // mid-range reachable
            [0.20, 1.55, 0.30],  // very close (compressed)
            [0.80, 2.60, 0.00],  // far beyond L1 + L2 (clamped full reach)
            [-0.10, 1.90, 0.15], // cross-body reach
        ];

        for target in targets {
            let sol = solve_two_bone_ik(root, target, pole, l1, l2);
            assert!(
                (sol.upper_length() - l1).abs() < 1e-4,
                "upper bone length mismatch: got {}, expected {l1}",
                sol.upper_length()
            );
            assert!(
                (sol.lower_length() - l2).abs() < 1e-4,
                "lower bone length mismatch: got {}, expected {l2}",
                sol.lower_length()
            );
            let target_dist = (Vec3::from_array(target) - Vec3::from_array(root)).length();
            if target_dist > (l1 - l2).abs() + 1e-3 && target_dist < l1 + l2 - 1e-3 {
                assert!(!sol.clamped);
                let end_err = (Vec3::from_array(sol.end) - Vec3::from_array(target)).length();
                assert!(
                    end_err < 1e-4,
                    "reachable target error too large: {end_err}"
                );
            }
        }
    }

    #[test]
    fn overhang_stamina_fatigue_drains_faster_and_triggers_exhausted_slip() {
        let vertical = VerticalWallClimbSurface::default();
        let overhang = OverhangClimbSurface::default();
        assert!(overhang.normal[1] < OVERHANG_NORMAL_Y_THRESHOLD);

        let mut vert_ctrl = FreeClimbController::new([0.0, 2.0, 0.34], FreeClimbConfig::default());
        let mut over_ctrl = FreeClimbController::new([0.0, 2.0, 1.50], FreeClimbConfig::default());
        assert!(vert_ctrl.try_attach(&vertical, [0.0, 0.0, -1.0]));
        assert!(over_ctrl.try_attach(&overhang, [0.0, 0.5, -0.866]));

        // Spine tilts cleanly to match the 30-degree overhang slope.
        assert!(
            over_ctrl.spine_tilt_rad > 0.45,
            "spine should tilt on overhang: tilt={}",
            over_ctrl.spine_tilt_rad
        );
        assert!(vert_ctrl.spine_tilt_rad.abs() < 1e-4);

        // After 1 second of holding, overhang drains significantly more stamina than vertical.
        for _ in 0..CLIMB_SIM_HZ {
            vert_ctrl.step_120hz(&vertical, FreeClimbInput::default());
            over_ctrl.step_120hz(&overhang, FreeClimbInput::default());
        }
        assert!(
            over_ctrl.stamina < vert_ctrl.stamina - 0.15,
            "overhang should drain stamina much faster: over={}, vert={}",
            over_ctrl.stamina,
            vert_ctrl.stamina
        );

        // Continuing on the overhang drains stamina to 0.0 and triggers ExhaustedSlip.
        for _ in 0..(CLIMB_SIM_HZ * 6) {
            over_ctrl.step_120hz(
                &overhang,
                FreeClimbInput {
                    move_input: [0.0, 1.0],
                    ..Default::default()
                },
            );
            if over_ctrl.state == ClimbState::ExhaustedSlip {
                break;
            }
        }
        assert_eq!(over_ctrl.state, ClimbState::ExhaustedSlip);
        assert_eq!(over_ctrl.stamina, 0.0);
        assert_eq!(over_ctrl.anchored_limb_count(), 0);
        assert!(over_ctrl.velocity[1] < 0.0);
    }

    #[test]
    fn dyno_leap_bursts_upward_consumes_stamina_and_recatches_hold() {
        let wall = VerticalWallClimbSurface::default();
        let mut ctrl = FreeClimbController::new([0.0, 2.0, 0.34], FreeClimbConfig::default());
        assert!(ctrl.try_attach(&wall, [0.0, 0.0, -1.0]));

        let start_y = ctrl.pelvis_pos[1];
        let start_stamina = ctrl.stamina;

        let launch = ctrl.step_120hz(
            &wall,
            FreeClimbInput {
                move_input: [0.0, 1.0],
                dyno_jump: true,
                ..Default::default()
            },
        );
        assert_eq!(launch.state, ClimbState::DynoLeap);
        assert!(
            launch.stamina < start_stamina - 0.20,
            "dyno-leap must consume stamina: before={start_stamina}, after={}",
            launch.stamina
        );
        assert!(launch.velocity[1] > 4.5, "dyno-leap must burst upward");

        let mut caught = false;
        for _ in 0..90 {
            let out = ctrl.step_120hz(&wall, FreeClimbInput::default());
            if out.dyno_caught_this_tick {
                caught = true;
                break;
            }
        }
        assert!(caught, "dyno-leap should auto-catch the next valid hold");
        assert_eq!(ctrl.state, ClimbState::WallAttached);
        assert_eq!(ctrl.anchored_limb_count(), 4);
        assert!(
            ctrl.pelvis_pos[1] > start_y + 0.5,
            "dyno-leap should gain substantial height: start={start_y}, end={}",
            ctrl.pelvis_pos[1]
        );
    }

    #[test]
    fn ledge_crest_mantle_transitions_smoothly_and_preserves_forward_momentum() {
        let ledge = SteppedLedgeClimbSurface {
            crest_y: 3.4,
            ..Default::default()
        };
        let mut ctrl = FreeClimbController::new([0.0, 2.5, 0.34], FreeClimbConfig::default());
        assert!(ctrl.try_attach(&ledge, [0.0, 0.0, -1.0]));

        let mut entered_mantle = false;
        let mut completed_mantle = false;
        for _ in 0..240 {
            let out = ctrl.step_120hz(
                &ledge,
                FreeClimbInput {
                    move_input: [0.0, 1.0],
                    ..Default::default()
                },
            );
            if out.state == ClimbState::MantlingCrest {
                entered_mantle = true;
            }
            if out.mantle_completed_this_tick {
                completed_mantle = true;
                break;
            }
        }

        assert!(
            entered_mantle,
            "climbing into crest should enter MantlingCrest"
        );
        assert!(completed_mantle, "mantle should complete cleanly");
        assert_eq!(ctrl.state, ClimbState::Detached);
        assert_eq!(ctrl.total_mantles_completed, 1);
        assert!(
            ctrl.pelvis_pos[1] > ledge.crest_y + 0.8,
            "climber should stand cleanly on top of ledge: y={}",
            ctrl.pelvis_pos[1]
        );
        assert!(
            ctrl.pelvis_pos[2] < ledge.wall_z - 0.3,
            "climber should step forward onto ledge top: z={}",
            ctrl.pelvis_pos[2]
        );
        assert!(
            ctrl.velocity[2] < -2.5,
            "mantle exit must preserve forward momentum onto ledge: vel={:?}",
            ctrl.velocity
        );
    }

    #[test]
    fn free_climb_120hz_simulation_is_bit_exact_deterministic() {
        fn run_trace() -> ([f32; 3], u64) {
            let wall = VerticalWallClimbSurface::default();
            let mut ctrl = FreeClimbController::new([0.0, 1.8, 0.34], FreeClimbConfig::default());
            assert!(ctrl.try_attach(&wall, [0.0, 0.0, -1.0]));

            for i in 0..180 {
                let input = if i == 90 {
                    FreeClimbInput {
                        move_input: [0.2, 1.0],
                        dyno_jump: true,
                        ..Default::default()
                    }
                } else {
                    FreeClimbInput {
                        move_input: [0.35, 0.9],
                        ..Default::default()
                    }
                };
                ctrl.step_120hz(&wall, input);
            }
            (ctrl.pelvis_pos, ctrl.state_digest())
        }

        let (pos_a, digest_a) = run_trace();
        let (pos_b, digest_b) = run_trace();
        assert_eq!(pos_a.map(f32::to_bits), pos_b.map(f32::to_bits));
        assert_eq!(digest_a, digest_b);
    }
}
