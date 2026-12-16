//! Super-Realistic Driving Dynamics & Live Vehicle Demolition (`foreplay-physics::vehicle_demolition`).
//!
//! Clean-room `MPL-2.0` vehicle physics module coupling:
//! 1. **4-Wheel Pacejka Magic-Formula Tire Dynamics:** Longitudinal slip ratio + lateral slip
//!    angle, load-sensitive peak grip, combined-slip friction ellipse, surface friction multipliers
//!    (`Asphalt`, `DrySand`, `WetSand`, `Snow`, `Ice`), handbrake rear-lock drift physics, and
//!    per-wheel tire-smoke / skidmark / metal-spark intensity telemetry.
//! 2. **Progressive Suspension & Weight Transfer:** 4-corner progressive spring-damper suspension
//!    with asymmetric compression/rebound damping, front/rear anti-roll bars, longitudinal and
//!    lateral weight transfer under braking/acceleration/cornering, airborne detection, and
//!    rollover torque stability.
//! 3. **6-Speed Drivetrain:** Automatic and manual 6-speed + reverse gearbox, RPM torque curve,
//!    turbo spool & nitrous boost, and engine-damage power-loss scaling.
//! 4. **Live Vehicle Demolition Coupling:** High-impulse collisions route directly into
//!    [`crate::crush_collapse::VehicleCrushBody`] 8-zone plastic deformation and 10 detachable
//!    parts (plus rear spoiler & windshield shatter state), dropping detached wheels into
//!    realistic 3-wheel/2-wheel limp & spark-drag dynamics, and triggering engine smoke/fire
//!    telemetry when front-zone crush exceeds critical thresholds.
//!
//! Coordinate convention (matching [`crate::crush_collapse::VehicleCrushBody`]):
//! `+Z` forward, `+X` right, `+Y` up. Positive steering (`+1.0`) turns right (`+Y` yaw).

#![forbid(unsafe_code)]

use crate::crush_collapse::{
    PartLatchState, VehicleCrushBody, VehiclePartKind, PERIMETER_CRUSH_ZONE_COUNT,
};
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

// ============================================================================
// Canonical FNV-1a 64-bit State Digest Helper
// ============================================================================

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Clone, Copy, Debug)]
struct Fnv1a64 {
    hash: u64,
}

impl Fnv1a64 {
    const fn new() -> Self {
        Self {
            hash: FNV_OFFSET_BASIS,
        }
    }

    fn update_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash ^= u64::from(b);
            self.hash = self.hash.wrapping_mul(FNV_PRIME);
        }
    }

    fn update_u8(&mut self, value: u8) {
        self.update_bytes(&[value]);
    }

    fn update_i8(&mut self, value: i8) {
        self.update_bytes(&value.to_le_bytes());
    }

    fn update_bool(&mut self, value: bool) {
        self.update_u8(u8::from(value));
    }

    fn update_u64(&mut self, value: u64) {
        self.update_bytes(&value.to_le_bytes());
    }

    fn update_f32(&mut self, value: f32) {
        let canonical = if value == 0.0 { 0.0_f32 } else { value };
        self.update_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn update_vec3(&mut self, value: Vec3) {
        self.update_f32(value.x);
        self.update_f32(value.y);
        self.update_f32(value.z);
    }

    fn update_quat(&mut self, value: Quat) {
        self.update_f32(value.x);
        self.update_f32(value.y);
        self.update_f32(value.z);
        self.update_f32(value.w);
    }

    const fn finish(self) -> u64 {
        self.hash
    }
}

// ============================================================================
// Surface, Tire, Suspension, Drivetrain, and Demolition Configuration Types
// ============================================================================

/// Drivable terrain surface controlling tire peak grip and rolling resistance.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum DrivingSurface {
    /// Dry tarmac / paved road (`mu = 1.00`).
    #[default]
    Asphalt,
    /// Loose dry beach or desert sand (`mu = 0.72`, elevated rolling drag).
    DrySand,
    /// Packed damp sand (`mu = 0.62`, moderate rolling drag).
    WetSand,
    /// Packed winter snow (`mu = 0.48`).
    Snow,
    /// Glare ice (`mu = 0.22`).
    Ice,
}

impl DrivingSurface {
    /// Peak tire-to-road friction multiplier relative to dry asphalt.
    #[must_use]
    pub const fn friction_multiplier(self) -> f32 {
        match self {
            Self::Asphalt => 1.00,
            Self::DrySand => 0.72,
            Self::WetSand => 0.62,
            Self::Snow => 0.48,
            Self::Ice => 0.22,
        }
    }

    /// Rolling resistance multiplier relative to dry asphalt.
    #[must_use]
    pub const fn rolling_resistance_multiplier(self) -> f32 {
        match self {
            Self::Asphalt => 1.00,
            Self::DrySand => 2.40,
            Self::WetSand => 1.95,
            Self::Snow => 1.75,
            Self::Ice => 0.85,
        }
    }
}

/// Pacejka Magic-Formula tire curve parameters with vertical load sensitivity.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PacejkaParams {
    /// Longitudinal stiffness factor `B`.
    pub b_long: f32,
    /// Longitudinal shape factor `C`.
    pub c_long: f32,
    /// Longitudinal peak friction coefficient `D` at nominal load.
    pub d_long: f32,
    /// Longitudinal curvature factor `E`.
    pub e_long: f32,
    /// Lateral stiffness factor `B`.
    pub b_lat: f32,
    /// Lateral shape factor `C`.
    pub c_lat: f32,
    /// Lateral peak friction coefficient `D` at nominal load.
    pub d_lat: f32,
    /// Lateral curvature factor `E`.
    pub e_lat: f32,
    /// Nominal per-wheel vertical load (`N`) for load-sensitivity scaling.
    pub nominal_load_n: f32,
    /// Load-sensitivity slope (higher load slightly reduces effective friction coefficient).
    pub load_sensitivity: f32,
}

impl Default for PacejkaParams {
    fn default() -> Self {
        Self {
            b_long: 10.5,
            c_long: 1.65,
            d_long: 1.18,
            e_long: 0.40,
            b_lat: 8.5,
            c_lat: 1.50,
            d_lat: 1.22,
            e_lat: 0.22,
            nominal_load_n: 3_600.0,
            load_sensitivity: 0.12,
        }
    }
}

impl PacejkaParams {
    /// Evaluate Pacejka Magic Formula `D * sin(C * atan(B*x - E*(B*x - atan(B*x))))`.
    #[must_use]
    pub fn magic_formula(x: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
        let bx = b * x;
        let inner = bx - e * (bx - bx.atan());
        d * (c * inner.atan()).sin()
    }

    /// Compute load-sensitive friction multiplier for a given vertical load `normal_load_n`.
    #[must_use]
    pub fn load_friction_scale(&self, normal_load_n: f32) -> f32 {
        let nom = self.nominal_load_n.max(1.0);
        let ratio = (normal_load_n - nom) / nom;
        (1.0 - self.load_sensitivity * ratio).clamp(0.65, 1.22)
    }
}

/// Drivetrain axle torque distribution layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum DriveLayout {
    /// Rear-wheel drive (`0%` front / `100%` rear).
    Rwd,
    /// Front-wheel drive (`100%` front / `0%` rear).
    Fwd,
    /// Rear-biased all-wheel drive (`30%` front / `70%` rear).
    #[default]
    Awd,
}

impl DriveLayout {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Rwd => 0,
            Self::Fwd => 1,
            Self::Awd => 2,
        }
    }
}

/// Gearbox shift mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum TransmissionMode {
    /// Automatic upshift/downshift based on RPM thresholds.
    #[default]
    Automatic,
    /// Driver-controlled manual shifts via [`VehicleDemolitionInput::shift_delta`].
    Manual,
}

impl TransmissionMode {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Automatic => 0,
            Self::Manual => 1,
        }
    }
}

/// Windshield damage progression state.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum WindshieldState {
    /// Intact, clear glass.
    #[default]
    Intact,
    /// Spiderweb-cracked glass from moderate impact.
    Cracked,
    /// Completely shattered windshield from high-impulse crash.
    Shattered,
}

impl WindshieldState {
    const fn discriminant(self) -> u8 {
        match self {
            Self::Intact => 0,
            Self::Cracked => 1,
            Self::Shattered => 2,
        }
    }
}

/// Static 4-corner wheel mount and progressive suspension configuration.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DemolitionWheelConfig {
    /// Vehicle-local suspension hardpoint (`+Z` forward, `+X` right, `+Y` up).
    pub mount_local: Vec3,
    /// Unloaded suspension rest length in meters.
    pub rest_length_m: f32,
    /// Maximum suspension compression travel in meters.
    pub max_travel_m: f32,
    /// Tire outer radius in meters.
    pub radius_m: f32,
    /// Base spring stiffness (`N/m`).
    pub spring_stiffness: f32,
    /// Progressive spring stiffening factor at full travel.
    pub progressive_rate: f32,
    /// Compression damper coefficient (`N*s/m`).
    pub damping_compression: f32,
    /// Rebound damper coefficient (`N*s/m`).
    pub damping_rebound: f32,
    /// Whether this wheel steers with front steering input.
    pub is_steerable: bool,
    /// Whether this wheel is locked by the handbrake.
    pub is_handbrake: bool,
    /// Corresponding detachable wheel part in [`VehicleCrushBody`].
    pub part_kind: VehiclePartKind,
}

impl DemolitionWheelConfig {
    /// Standard 4-wheel layout `[FL, FR, RL, RR]` aligned with [`VehicleCrushBody::new_sedan`].
    #[must_use]
    pub const fn standard_four_wheel() -> [Self; 4] {
        [
            Self {
                mount_local: Vec3::new(-0.88, -0.05, 1.40),
                rest_length_m: 0.42,
                max_travel_m: 0.32,
                radius_m: 0.34,
                spring_stiffness: 24_500.0,
                progressive_rate: 0.65,
                damping_compression: 3_400.0,
                damping_rebound: 4_400.0,
                is_steerable: true,
                is_handbrake: false,
                part_kind: VehiclePartKind::WheelFL,
            },
            Self {
                mount_local: Vec3::new(0.88, -0.05, 1.40),
                rest_length_m: 0.42,
                max_travel_m: 0.32,
                radius_m: 0.34,
                spring_stiffness: 24_500.0,
                progressive_rate: 0.65,
                damping_compression: 3_400.0,
                damping_rebound: 4_400.0,
                is_steerable: true,
                is_handbrake: false,
                part_kind: VehiclePartKind::WheelFR,
            },
            Self {
                mount_local: Vec3::new(-0.88, -0.05, -1.40),
                rest_length_m: 0.42,
                max_travel_m: 0.32,
                radius_m: 0.34,
                spring_stiffness: 25_500.0,
                progressive_rate: 0.70,
                damping_compression: 3_600.0,
                damping_rebound: 4_600.0,
                is_steerable: false,
                is_handbrake: true,
                part_kind: VehiclePartKind::WheelRL,
            },
            Self {
                mount_local: Vec3::new(0.88, -0.05, -1.40),
                rest_length_m: 0.42,
                max_travel_m: 0.32,
                radius_m: 0.34,
                spring_stiffness: 25_500.0,
                progressive_rate: 0.70,
                damping_compression: 3_600.0,
                damping_rebound: 4_600.0,
                is_steerable: false,
                is_handbrake: true,
                part_kind: VehiclePartKind::WheelRR,
            },
        ]
    }
}

/// Live per-wheel physics and visual telemetry state.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct DemolitionWheelState {
    /// Whether this wheel is still attached to the chassis.
    pub attached: bool,
    /// Whether the tire (or bare hub if detached) is contacting the ground.
    pub grounded: bool,
    /// Current suspension compression in meters (`0.0..=max_travel_m`).
    pub compression_m: f32,
    /// Previous step's suspension compression for damper velocity.
    pub prev_compression_m: f32,
    /// Current steering angle in radians (positive = right turn).
    pub steer_angle_rad: f32,
    /// Wheel rotational angular velocity (`rad/s`).
    pub angular_velocity_rad_s: f32,
    /// Visual wheel spin angle (`rad`).
    pub spin_angle_rad: f32,
    /// Vertical normal load supported at this corner (`N`).
    pub normal_load_n: f32,
    /// Longitudinal slip ratio (`kappa`).
    pub slip_ratio: f32,
    /// Lateral slip angle (`alpha`, radians).
    pub slip_angle_rad: f32,
    /// Longitudinal tire force in wheel frame (`N`).
    pub longitudinal_force_n: f32,
    /// Lateral tire force in wheel frame (`N`).
    pub lateral_force_n: f32,
    /// Tire smoke intensity in `[0.0, 1.0]`.
    pub smoke_intensity: f32,
    /// Tire skidmark darkness intensity in `[0.0, 1.0]`.
    pub skidmark_intensity: f32,
    /// Metal-on-ground hub spark intensity in `[0.0, 1.0]` when wheel is detached.
    pub spark_intensity: f32,
}

/// 6-speed + reverse drivetrain configuration and live telemetry.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DemolitionDrivetrain {
    /// Automatic vs. manual shift mode.
    pub mode: TransmissionMode,
    /// Axle torque split layout.
    pub layout: DriveLayout,
    /// Current gear (`-1` = Reverse, `0` = Neutral, `1..=6` = Forward).
    pub gear: i8,
    /// Current engine RPM.
    pub rpm: f32,
    /// Idle RPM floor.
    pub idle_rpm: f32,
    /// Redline RPM ceiling.
    pub redline_rpm: f32,
    /// Automatic upshift RPM threshold.
    pub upshift_rpm: f32,
    /// Automatic downshift RPM threshold.
    pub downshift_rpm: f32,
    /// Peak naturally-aspirated engine torque (`N*m`).
    pub peak_torque_nm: f32,
    /// Reverse gear ratio (positive magnitude).
    pub reverse_ratio: f32,
    /// 6 forward gear ratios (`[1st, 2nd, 3rd, 4th, 5th, 6th]`).
    pub forward_ratios: [f32; 6],
    /// Final drive differential ratio.
    pub final_drive: f32,
    /// Remaining shift clutch-cut timer (`s`).
    pub shift_timer_s: f32,
    /// Shift duration (`s`).
    pub shift_duration_s: f32,
    /// Current turbo boost pressure in bar (`0.0..=max_turbo_bar`).
    pub turbo_boost_bar: f32,
    /// Maximum turbo boost pressure in bar.
    pub max_turbo_bar: f32,
    /// Remaining nitrous oxide tank fraction (`0.0..=1.0`).
    pub nitrous_remaining: f32,
    /// Whether nitrous boost is actively firing on the current tick.
    pub nitrous_active: bool,
}

impl Default for DemolitionDrivetrain {
    fn default() -> Self {
        Self {
            mode: TransmissionMode::Automatic,
            layout: DriveLayout::Awd,
            gear: 1,
            rpm: 950.0,
            idle_rpm: 950.0,
            redline_rpm: 7_200.0,
            upshift_rpm: 6_350.0,
            downshift_rpm: 2_350.0,
            peak_torque_nm: 540.0,
            reverse_ratio: 3.30,
            forward_ratios: [3.80, 2.55, 1.85, 1.38, 1.06, 0.84],
            final_drive: 4.10,
            shift_timer_s: 0.0,
            shift_duration_s: 0.11,
            turbo_boost_bar: 0.0,
            max_turbo_bar: 1.35,
            nitrous_remaining: 1.0,
            nitrous_active: false,
        }
    }
}

impl DemolitionDrivetrain {
    /// Active gear ratio magnitude (`0.0` in Neutral).
    #[must_use]
    pub fn current_gear_ratio(&self) -> f32 {
        match self.gear {
            -1 => -self.reverse_ratio,
            1..=6 => self.forward_ratios[(self.gear - 1) as usize],
            _ => 0.0,
        }
    }

    /// Evaluate smooth RPM torque curve in `N*m` before turbo/nitrous/damage scaling.
    #[must_use]
    pub fn base_torque_at_rpm(&self, rpm: f32) -> f32 {
        let clamped = rpm.clamp(self.idle_rpm, self.redline_rpm);
        let norm = ((clamped - self.idle_rpm) / (self.redline_rpm - self.idle_rpm).max(1.0))
            .clamp(0.0, 1.0);
        // Peak torque around norm = 0.62 (~4,800 RPM), strong mid-range, slight taper at redline.
        let bell = 1.0 - 0.55 * (norm - 0.62).powi(2) * 2.6;
        let low_end = 0.58 + 0.42 * (norm * 3.0).min(1.0);
        self.peak_torque_nm * (bell * low_end).clamp(0.45, 1.0)
    }
}

/// Static axis-aligned barrier obstacle for live collision & demolition testing.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct BarrierAabb {
    /// World-space minimum corner.
    pub min: Vec3,
    /// World-space maximum corner.
    pub max: Vec3,
    /// Collision restitution coefficient (`0.0..=1.0`).
    pub restitution: f32,
}

impl BarrierAabb {
    /// Create a rigid concrete barrier AABB with default low restitution (`0.12`).
    #[must_use]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self {
            min,
            max,
            restitution: 0.12,
        }
    }
}

/// Per-tick driver control inputs for [`VehicleDemolitionRig`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct VehicleDemolitionInput {
    /// Accelerator pedal in `0.0..=1.0`.
    pub throttle: f32,
    /// Service brake / reverse pedal in `0.0..=1.0`.
    pub brake: f32,
    /// Steering wheel input in `-1.0..=1.0` (`+1.0` = right, `-1.0` = left).
    pub steer: f32,
    /// Handbrake / drift lever in `0.0..=1.0`.
    pub handbrake: f32,
    /// Nitrous boost button.
    pub nitrous: bool,
    /// Manual gear shift request (`-1`, `0`, `+1`); ignored in [`TransmissionMode::Automatic`].
    pub shift_delta: i8,
    /// Active driving surface under the vehicle.
    pub surface: DrivingSurface,
}

/// Per-tick telemetry summary returned by [`VehicleDemolitionRig::step`].
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct VehicleDemolitionStepOutput {
    /// Forward ground speed in `m/s` (signed along vehicle `+Z`).
    pub forward_speed_mps: f32,
    /// Total scalar speed in `m/s`.
    pub speed_mps: f32,
    /// Vehicle body slip angle (drift angle) in radians.
    pub drift_slip_angle_rad: f32,
    /// Current active gear (`-1` = R, `0` = N, `1..=6`).
    pub gear: i8,
    /// Current engine RPM.
    pub rpm: f32,
    /// Longitudinal acceleration in `g` units (`+` forward accel, `-` braking).
    pub longitudinal_g: f32,
    /// Lateral acceleration in `g` units.
    pub lateral_g: f32,
    /// Chassis pitch angle in radians (`+` nose down / dive).
    pub pitch_rad: f32,
    /// Chassis roll angle in radians (`+` roll right).
    pub roll_rad: f32,
    /// True when no wheel or hub is contacting the ground.
    pub airborne: bool,
    /// True if chassis has rolled past critical rollover angle.
    pub rolled_over: bool,
    /// Count of attached road wheels (`0..=4`).
    pub attached_wheels: usize,
    /// Maximum tire smoke intensity across all 4 corners (`0.0..=1.0`).
    pub max_tire_smoke: f32,
    /// Maximum tire skidmark intensity across all 4 corners (`0.0..=1.0`).
    pub max_skidmark: f32,
    /// Maximum metal-on-ground spark intensity from missing wheels (`0.0..=1.0`).
    pub max_spark_intensity: f32,
    /// Engine smoke plume intensity (`0.0..=1.0`).
    pub engine_smoke_intensity: f32,
    /// Engine fire intensity (`0.0..=1.0`).
    pub engine_fire_intensity: f32,
    /// Remaining engine health (`0.0..=1.0`).
    pub engine_health: f32,
    /// Current windshield state.
    pub windshield: WindshieldState,
    /// Whether the rear spoiler is still attached.
    pub spoiler_attached: bool,
    /// True if a barrier collision occurred during this tick.
    pub collided_this_tick: bool,
    /// Peak collision impulse (`N*s`) experienced on this tick.
    pub impact_impulse_ns: f32,
}

// ============================================================================
// VehicleDemolitionRig
// ============================================================================

/// High-fidelity 4-wheel Pacejka driving rig coupled directly to
/// [`crate::crush_collapse::VehicleCrushBody`] live 8-zone demolition and part detachment.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct VehicleDemolitionRig {
    /// World-space chassis center-of-mass position (`m`).
    pub position: Vec3,
    /// World-space chassis orientation (`+Z` forward, `+X` right, `+Y` up).
    pub orientation: Quat,
    /// World-space chassis linear velocity (`m/s`).
    pub velocity: Vec3,
    /// World-space chassis angular velocity (`rad/s`).
    pub angular_velocity: Vec3,
    /// Half-extents of the vehicle collision OBB (`m`).
    pub half_extents: Vec3,
    /// Ground elevation (`m`).
    pub ground_y: f32,
    /// Gravitational acceleration magnitude (`m/s^2`).
    pub gravity: f32,
    /// Maximum front-wheel steering angle in radians.
    pub max_steer_angle_rad: f32,
    /// Front anti-roll bar stiffness (`N/m`).
    pub front_arb_stiffness: f32,
    /// Rear anti-roll bar stiffness (`N/m`).
    pub rear_arb_stiffness: f32,
    /// Aerodynamic drag area coefficient (`0.5 * rho * Cd * A`).
    pub aero_drag_coeff: f32,
    /// Pacejka Magic-Formula tire parameters.
    pub pacejka: PacejkaParams,
    /// 4-corner wheel and suspension configs `[FL, FR, RL, RR]`.
    pub wheel_configs: [DemolitionWheelConfig; 4],
    /// Live per-wheel state `[FL, FR, RL, RR]`.
    pub wheels: [DemolitionWheelState; 4],
    /// 6-speed + reverse drivetrain with turbo and nitrous.
    pub drivetrain: DemolitionDrivetrain,
    /// Coupled 8-zone vehicle crush body and 10 detachable parts (`crush_collapse.rs`).
    pub crush_body: VehicleCrushBody,
    /// Remaining engine health in `[0.0, 1.0]`.
    pub engine_health: f32,
    /// Engine smoke intensity in `[0.0, 1.0]`.
    pub engine_smoke_intensity: f32,
    /// Engine fire intensity in `[0.0, 1.0]`.
    pub engine_fire_intensity: f32,
    /// Windshield damage state.
    pub windshield: WindshieldState,
    /// Windshield structural integrity in `[0.0, 1.0]`.
    pub windshield_health: f32,
    /// Whether the rear spoiler is still attached.
    pub spoiler_attached: bool,
    /// Rear spoiler mount integrity in `[0.0, 1.0]`.
    pub spoiler_health: f32,
    /// Continuous airborne duration in seconds.
    pub airborne_time_s: f32,
    /// True when no corner is contacting the ground.
    pub airborne: bool,
    /// True when chassis roll exceeds critical rollover angle.
    pub rolled_over: bool,
    /// Smoothed longitudinal acceleration (`g`) for weight-transfer telemetry.
    pub longitudinal_g: f32,
    /// Smoothed lateral acceleration (`g`) for weight-transfer telemetry.
    pub lateral_g: f32,
    /// Previous tick world-space velocity for acceleration/weight-transfer estimation.
    prev_velocity: Vec3,
    /// Fixed-timestep tick counter.
    pub tick: u64,
}

impl Default for VehicleDemolitionRig {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, 0.65, 0.0))
    }
}

impl VehicleDemolitionRig {
    /// Construct a new intact 4-wheel [`VehicleDemolitionRig`] at `position` facing `+Z`.
    #[must_use]
    pub fn new(position: Vec3) -> Self {
        let mut wheels = [DemolitionWheelState::default(); 4];
        for w in &mut wheels {
            w.attached = true;
        }
        Self {
            position,
            orientation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            half_extents: Vec3::new(0.95, 0.55, 2.20),
            ground_y: 0.0,
            gravity: 9.81,
            max_steer_angle_rad: 0.56,
            front_arb_stiffness: 9_500.0,
            rear_arb_stiffness: 11_000.0,
            aero_drag_coeff: 0.42,
            pacejka: PacejkaParams::default(),
            wheel_configs: DemolitionWheelConfig::standard_four_wheel(),
            wheels,
            drivetrain: DemolitionDrivetrain::default(),
            crush_body: VehicleCrushBody::new_sedan(position, Vec3::ZERO),
            engine_health: 1.0,
            engine_smoke_intensity: 0.0,
            engine_fire_intensity: 0.0,
            windshield: WindshieldState::Intact,
            windshield_health: 1.0,
            spoiler_attached: true,
            spoiler_health: 1.0,
            airborne_time_s: 0.0,
            airborne: false,
            rolled_over: false,
            longitudinal_g: 0.0,
            lateral_g: 0.0,
            prev_velocity: Vec3::ZERO,
            tick: 0,
        }
    }

    /// Current effective vehicle mass (`kg`) from the coupled [`VehicleCrushBody`].
    #[must_use]
    pub fn current_mass_kg(&self) -> f32 {
        (self.crush_body.attached_mass_kg() as f32).max(400.0)
    }

    /// Engine power scaling factor in `[0.18, 1.0]` based on [`Self::engine_health`].
    #[must_use]
    pub fn engine_power_scale(&self) -> f32 {
        if self.engine_health <= 0.0 {
            0.18
        } else {
            (0.18 + 0.82 * self.engine_health.clamp(0.0, 1.0)).clamp(0.18, 1.0)
        }
    }

    /// Maximum front-zone crush ratio across zones `0` (FL), `1` (FC), and `2` (FR).
    #[must_use]
    pub fn front_crush_ratio(&self) -> f32 {
        let z0 = self.crush_body.crush_zones[0].crush_ratio();
        let z1 = self.crush_body.crush_zones[1].crush_ratio();
        let z2 = self.crush_body.crush_zones[2].crush_ratio();
        z0.max(z1).max(z2)
    }

    /// Mean front-zone crush ratio across zones `0`, `1`, and `2`.
    #[must_use]
    pub fn mean_front_crush_ratio(&self) -> f32 {
        (self.crush_body.crush_zones[0].crush_ratio()
            + self.crush_body.crush_zones[1].crush_ratio()
            + self.crush_body.crush_zones[2].crush_ratio())
            / 3.0
    }

    /// Returns `true` if the specified detachable part is still attached on [`Self::crush_body`].
    #[must_use]
    pub fn is_part_attached(&self, kind: VehiclePartKind) -> bool {
        self.crush_body
            .part(kind)
            .is_some_and(|p| p.state != PartLatchState::Detached)
    }

    /// Returns `true` if all core rigid-body and wheel scalars are finite (no NaN/Inf).
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.position.is_finite()
            && self.orientation.is_finite()
            && self.velocity.is_finite()
            && self.angular_velocity.is_finite()
            && self.drivetrain.rpm.is_finite()
            && self.engine_health.is_finite()
            && self.wheels.iter().all(|w| {
                w.compression_m.is_finite()
                    && w.normal_load_n.is_finite()
                    && w.slip_ratio.is_finite()
                    && w.slip_angle_rad.is_finite()
                    && w.longitudinal_force_n.is_finite()
                    && w.lateral_force_n.is_finite()
                    && w.angular_velocity_rad_s.is_finite()
            })
    }

    /// Apply a direct external collision impact at `world_hit_point` with outward surface
    /// `world_normal` and closing speed `impact_speed_mps`, routing directly into
    /// [`VehicleCrushBody::apply_impact`] and updating windshield, spoiler, and engine telemetry.
    pub fn apply_collision_impact(
        &mut self,
        world_hit_point: Vec3,
        world_normal: Vec3,
        impact_speed_mps: f32,
        restitution: f32,
    ) -> f32 {
        let normal = world_normal.normalize_or_zero();
        let speed = impact_speed_mps.max(0.0);
        if normal.length_squared() < 0.5 || speed <= 0.1 {
            return 0.0;
        }

        let mass = self.current_mass_kg();
        let rest = restitution.clamp(0.0, 0.9);
        let impulse_mag = mass * speed * (1.0 + rest);
        let world_impulse = normal * impulse_mag;

        // Convert world hit point into vehicle local space (+Z forward, +X right, +Y up).
        let inv_rot = self.orientation.inverse();
        let local_hit = inv_rot * (world_hit_point - self.position);

        // Route 65% of raw inelastic impact kinetic energy into localized body-panel crush
        // and mount shear (remainder dissipates into chassis rail compression & rebound).
        let raw_energy_j = 0.5 * mass * speed * speed;
        let crush_energy_j = raw_energy_j * 0.65;

        // Sync crush_body kinematics before impact so detached parts inherit live velocity.
        self.crush_body.position = self.position;
        self.crush_body.velocity = self.velocity;
        self.crush_body.angular_velocity = self.angular_velocity;
        if local_hit.z > 0.75 && local_hit.x.abs() > 0.45 && speed > 10.0 {
            // High-speed offset frontal barrier crash loads both the struck front corner
            // (wheel/fender) and the front-center crossmember (bumper/hood/radiator).
            self.crush_body
                .apply_impact(local_hit, world_impulse * 0.55, crush_energy_j * 0.55);
            let center_hit = Vec3::new(0.0, local_hit.y, local_hit.z);
            self.crush_body
                .apply_impact(center_hit, world_impulse * 0.45, crush_energy_j * 0.45);
        } else {
            self.crush_body
                .apply_impact(local_hit, world_impulse, crush_energy_j);
        }

        // Apply rigid-body velocity and yaw/pitch/roll impulse response on the rig.
        self.velocity += world_impulse / mass;
        let r_world = world_hit_point - self.position;
        let inv_inertia = Vec3::new(1.0 / 2_400.0, 1.0 / 3_200.0, 1.0 / 1_100.0);
        let world_ang_imp = r_world.cross(world_impulse);
        let local_ang_imp = inv_rot * world_ang_imp;
        let delta_omega = self.orientation * (local_ang_imp * inv_inertia);
        self.angular_velocity += delta_omega.clamp_length_max(6.0);

        // Update windshield integrity on high-impulse impacts (especially front/side).
        let front_factor = if local_hit.z > 0.3 { 1.0 } else { 0.45 };
        let glass_dmg = ((impulse_mag * front_factor - 9_000.0) / 18_000.0).clamp(0.0, 1.0);
        if glass_dmg > 0.0 {
            self.windshield_health = (self.windshield_health - glass_dmg).max(0.0);
        }

        // Update rear spoiler attachment on rear impacts.
        if self.spoiler_attached && local_hit.z < -0.75 {
            let spoiler_dmg = ((crush_energy_j - 6_000.0) / 12_000.0).clamp(0.0, 1.0);
            self.spoiler_health = (self.spoiler_health - spoiler_dmg).max(0.0);
            if self.spoiler_health <= 0.0 {
                self.spoiler_attached = false;
            }
        }

        self.sync_damage_telemetry();
        impulse_mag
    }

    /// Synchronize wheel attachment flags, windshield state, engine health, and smoke/fire
    /// telemetry from the underlying [`VehicleCrushBody`].
    fn sync_damage_telemetry(&mut self) {
        for i in 0..4 {
            let kind = self.wheel_configs[i].part_kind;
            let attached = self.is_part_attached(kind);
            self.wheels[i].attached = attached;
            if !attached {
                self.wheels[i].angular_velocity_rad_s = 0.0;
                self.wheels[i].smoke_intensity = 0.0;
                self.wheels[i].skidmark_intensity = 0.0;
            }
        }

        // Front crush zones (0: FL, 1: FC, 2: FR) drive engine damage, smoke, and fire.
        let z0 = self.crush_body.crush_zones[0].crush_ratio();
        let z1 = self.crush_body.crush_zones[1].crush_ratio();
        let z2 = self.crush_body.crush_zones[2].crush_ratio();
        let engine_crush = (0.55 * z1 + 0.225 * z0 + 0.225 * z2).clamp(0.0, 1.0);

        let target_health = (1.0 - engine_crush * 0.92).clamp(0.0, 1.0);
        self.engine_health = self.engine_health.min(target_health);

        // Engine smoke triggers once front crush exceeds 0.35; fire ignites above 0.70.
        self.engine_smoke_intensity = if engine_crush > 0.35 {
            ((engine_crush - 0.35) / 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.engine_fire_intensity = if engine_crush > 0.70 {
            ((engine_crush - 0.70) / 0.28).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Severe front crush also shatters the windshield via cowl deformation.
        if engine_crush > 0.65 {
            self.windshield_health = 0.0;
        }
        self.windshield = if self.windshield_health <= 0.05 {
            WindshieldState::Shattered
        } else if self.windshield_health < 0.65 {
            WindshieldState::Cracked
        } else {
            WindshieldState::Intact
        };

        // Rear crush zones (4: RR, 5: RC, 6: RL) can also shear off the spoiler.
        let rear_crush = self.crush_body.crush_zones[5]
            .crush_ratio()
            .max(self.crush_body.crush_zones[4].crush_ratio() * 0.7)
            .max(self.crush_body.crush_zones[6].crush_ratio() * 0.7);
        if rear_crush > 0.60 {
            self.spoiler_health = 0.0;
            self.spoiler_attached = false;
        }
    }

    /// Advance the vehicle driving and demolition simulation by `dt` seconds on open flat ground.
    pub fn step(
        &mut self,
        input: VehicleDemolitionInput,
        dt: f32,
    ) -> VehicleDemolitionStepOutput {
        self.step_with_barriers(input, dt, &[])
    }

    /// Advance the vehicle driving and demolition simulation by `dt` seconds with static
    /// [`BarrierAabb`] obstacles.
    pub fn step_with_barriers(
        &mut self,
        input: VehicleDemolitionInput,
        dt: f32,
        barriers: &[BarrierAabb],
    ) -> VehicleDemolitionStepOutput {
        let dt = dt.clamp(1e-4, 0.05);
        self.tick += 1;

        let throttle = input.throttle.clamp(0.0, 1.0);
        let brake = input.brake.clamp(0.0, 1.0);
        let steer = input.steer.clamp(-1.0, 1.0);
        let handbrake = input.handbrake.clamp(0.0, 1.0);

        self.sync_damage_telemetry();

        let mass = self.current_mass_kg();
        let inv_rot = self.orientation.inverse();
        let forward = self.orientation * Vec3::Z;
        let right = self.orientation * Vec3::X;
        let up = self.orientation * Vec3::Y;

        let local_vel = inv_rot * self.velocity;
        let forward_speed = local_vel.z;
        let lateral_speed = local_vel.x;

        // 1. Update drivetrain (gear selection, RPM, turbo spool, nitrous boost).
        let drive_torque_total = self.update_drivetrain(
            throttle,
            brake,
            input.nitrous,
            input.shift_delta,
            forward_speed,
            handbrake,
            dt,
        );

        // 2. Compute 4-corner suspension compressions & anti-roll bar forces.
        let mut compressions = [0.0_f32; 4];
        let mut wheel_world_mounts = [Vec3::ZERO; 4];
        let mut wheel_contact_pts = [Vec3::ZERO; 4];
        let mut grounded_flags = [false; 4];
        let mut scraping_hub = [false; 4];

        for i in 0..4 {
            let cfg = self.wheel_configs[i];
            let mount_world = self.position + self.orientation * cfg.mount_local;
            wheel_world_mounts[i] = mount_world;

            if self.wheels[i].attached {
                let ray_len = cfg.rest_length_m + cfg.radius_m;
                let dist_to_ground = mount_world.y - self.ground_y;
                if dist_to_ground < ray_len && up.y > 0.15 {
                    let comp = (ray_len - dist_to_ground).clamp(0.0, cfg.max_travel_m);
                    compressions[i] = comp;
                    grounded_flags[i] = true;
                    wheel_contact_pts[i] = Vec3::new(mount_world.x, self.ground_y, mount_world.z);
                } else {
                    compressions[i] = 0.0;
                    grounded_flags[i] = false;
                }
            } else {
                // Detached wheel: bare hub/control arm drops until it scrapes the ground.
                let hub_clearance = 0.24_f32;
                let dist_to_ground = mount_world.y - self.ground_y;
                if dist_to_ground < hub_clearance {
                    compressions[i] = (hub_clearance - dist_to_ground).clamp(0.0, 0.25);
                    grounded_flags[i] = true;
                    scraping_hub[i] = true;
                    wheel_contact_pts[i] = Vec3::new(mount_world.x, self.ground_y, mount_world.z);
                } else {
                    compressions[i] = 0.0;
                    grounded_flags[i] = false;
                }
            }
        }

        // Anti-roll bar transfer between left & right on front (0,1) and rear (2,3) axles.
        let front_arb = if self.wheels[0].attached && self.wheels[1].attached {
            (compressions[0] - compressions[1]) * self.front_arb_stiffness
        } else {
            0.0
        };
        let rear_arb = if self.wheels[2].attached && self.wheels[3].attached {
            (compressions[2] - compressions[3]) * self.rear_arb_stiffness
        } else {
            0.0
        };
        let arb_deltas = [front_arb, -front_arb, rear_arb, -rear_arb];

        // 3. Accumulate forces and torques in world space.
        let mut total_force = Vec3::new(0.0, -mass * self.gravity, 0.0);
        let mut total_torque = Vec3::ZERO;

        // Speed-sensitive steering limit for smooth high-speed stability.
        let speed_steer_factor = (1.0 / (1.0 + 0.018 * forward_speed.abs())).clamp(0.32, 1.0);
        let target_steer_angle = steer * self.max_steer_angle_rad * speed_steer_factor;

        // Compute per-wheel axle drive torque split (only across attached driven wheels).
        let (front_split, rear_split) = match self.drivetrain.layout {
            DriveLayout::Rwd => (0.0_f32, 1.0_f32),
            DriveLayout::Fwd => (1.0_f32, 0.0_f32),
            DriveLayout::Awd => {
                // Disengage rear drive under handbrake so rear tires lock cleanly for drifts.
                if handbrake > 0.35 {
                    (0.55_f32, 0.0_f32)
                } else {
                    (0.30_f32, 0.70_f32)
                }
            }
        };
        let front_attached_count = usize::from(self.wheels[0].attached)
            + usize::from(self.wheels[1].attached);
        let rear_attached_count = usize::from(self.wheels[2].attached)
            + usize::from(self.wheels[3].attached);

        let surface_mu = input.surface.friction_multiplier();
        let rolling_mult = input.surface.rolling_resistance_multiplier();
        let stability = self.crush_body.drive_stability();

        // Weight-transfer normal load delta (quasi-static pitch/roll load transfer).
        let cg_height = 0.52_f32;
        let wheelbase = 2.80_f32;
        let track_width = 1.76_f32;
        let long_transfer_per_wheel = 0.5 * mass * (self.longitudinal_g * self.gravity) * cg_height / wheelbase;
        let lat_transfer_per_wheel = 0.5 * mass * (self.lateral_g * self.gravity) * cg_height / track_width;

        let mut grounded_count = 0usize;
        let mut max_tire_smoke = 0.0_f32;
        let mut max_skidmark = 0.0_f32;
        let mut max_spark = 0.0_f32;

        for i in 0..4 {
            let cfg = self.wheel_configs[i];
            let prev_comp = self.wheels[i].compression_m;
            let comp = compressions[i];
            let comp_vel = (comp - prev_comp) / dt;

            self.wheels[i].prev_compression_m = prev_comp;
            self.wheels[i].compression_m = comp;
            self.wheels[i].grounded = grounded_flags[i];

            // Update steering angle smoothly.
            let desired_steer = if cfg.is_steerable && self.wheels[i].attached {
                target_steer_angle
            } else {
                0.0
            };
            self.wheels[i].steer_angle_rad +=
                (desired_steer - self.wheels[i].steer_angle_rad) * (14.0 * dt).min(1.0);

            if !grounded_flags[i] {
                self.wheels[i].normal_load_n = 0.0;
                self.wheels[i].slip_ratio = 0.0;
                self.wheels[i].slip_angle_rad = 0.0;
                self.wheels[i].longitudinal_force_n = 0.0;
                self.wheels[i].lateral_force_n = 0.0;
                self.wheels[i].smoke_intensity = 0.0;
                self.wheels[i].skidmark_intensity = 0.0;
                self.wheels[i].spark_intensity = 0.0;
                // Free-spinning airborne wheel gently decays.
                self.wheels[i].angular_velocity_rad_s *= (1.0 - 0.8 * dt).max(0.0);
                self.wheels[i].spin_angle_rad += self.wheels[i].angular_velocity_rad_s * dt;
                continue;
            }

            grounded_count += 1;
            let contact_pt = wheel_contact_pts[i];
            let r_contact = contact_pt - self.position;
            let vel_at_contact = self.velocity + self.angular_velocity.cross(r_contact);

            if scraping_hub[i] {
                // Detached wheel: bare hub/control arm scrapes ground with metal sparks & yaw drag!
                let hub_k = 42_000.0_f32;
                let hub_c = 5_500.0_f32;
                let normal_load = (comp * hub_k + comp_vel * hub_c).max(0.0);
                self.wheels[i].normal_load_n = normal_load;

                let horiz_vel = Vec3::new(vel_at_contact.x, 0.0, vel_at_contact.z);
                let scrape_speed = horiz_vel.length();
                let drag_dir = if scrape_speed > 0.05 {
                    -horiz_vel / scrape_speed
                } else {
                    Vec3::ZERO
                };
                let mu_metal = 0.48_f32;
                let drag_force = drag_dir * (mu_metal * normal_load);

                let corner_force = Vec3::Y * normal_load + drag_force;
                total_force += corner_force;
                // Apply drag torque with modest vertical lever arm to prevent unrealistic flips.
                let torque_arm = Vec3::new(r_contact.x, -0.20, r_contact.z);
                total_torque += torque_arm.cross(corner_force);

                let spark = if scrape_speed > 0.5 && normal_load > 100.0 {
                    ((scrape_speed / 12.0) * (normal_load / 2_500.0).min(1.0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                self.wheels[i].spark_intensity = spark;
                self.wheels[i].smoke_intensity = 0.0;
                self.wheels[i].skidmark_intensity = spark * 0.65;
                self.wheels[i].longitudinal_force_n = drag_force.dot(forward);
                self.wheels[i].lateral_force_n = drag_force.dot(right);
                self.wheels[i].slip_ratio = 0.0;
                self.wheels[i].slip_angle_rad = 0.0;
                max_spark = max_spark.max(spark);
                max_skidmark = max_skidmark.max(self.wheels[i].skidmark_intensity);
                continue;
            }

            // Attached wheel: progressive spring + asymmetric compression/rebound damping + ARB.
            let travel_ratio = (comp / cfg.max_travel_m.max(1e-3)).clamp(0.0, 1.0);
            let k_eff = cfg.spring_stiffness * (1.0 + cfg.progressive_rate * travel_ratio * travel_ratio);
            let bump_stop = if travel_ratio > 0.88 {
                (travel_ratio - 0.88) * 140_000.0
            } else {
                0.0
            };
            let damper_coeff = if comp_vel >= 0.0 {
                cfg.damping_compression
            } else {
                cfg.damping_rebound
            };
            let raw_susp_force = comp * k_eff + comp_vel * damper_coeff + bump_stop + arb_deltas[i];
            let susp_force = raw_susp_force.clamp(0.0, mass * self.gravity * 1.45);

            // Apply quasi-static pitch/roll weight transfer to effective tire normal load.
            let is_front = i < 2;
            let is_right = i == 1 || i == 3;
            let long_sign = if is_front { -1.0 } else { 1.0 };
            let lat_sign = if is_right { 1.0 } else { -1.0 };
            let tire_normal_load = (susp_force
                + long_sign * long_transfer_per_wheel
                + lat_sign * lat_transfer_per_wheel)
                .clamp(0.0, mass * self.gravity * 1.5);

            self.wheels[i].normal_load_n = tire_normal_load;
            self.wheels[i].spark_intensity = 0.0;

            // Compute wheel-local forward and right directions on the ground plane.
            let wheel_rot = Quat::from_rotation_y(self.wheels[i].steer_angle_rad);
            let wheel_fwd = (self.orientation * (wheel_rot * Vec3::Z))
                .with_y(0.0)
                .normalize_or_zero();
            let wheel_right = (self.orientation * (wheel_rot * Vec3::X))
                .with_y(0.0)
                .normalize_or_zero();

            let v_long = vel_at_contact.dot(wheel_fwd);
            let v_lat = vel_at_contact.dot(wheel_right);

            // Per-wheel drive torque & brake torque.
            let wheel_drive_torque = if is_front && front_attached_count > 0 {
                drive_torque_total * front_split / (front_attached_count as f32)
            } else if !is_front && rear_attached_count > 0 {
                drive_torque_total * rear_split / (rear_attached_count as f32)
            } else {
                0.0
            };

            let service_brake_torque = brake * if is_front { 2_600.0 } else { 1_750.0 };
            let handbrake_torque = if cfg.is_handbrake {
                handbrake * 5_200.0
            } else {
                0.0
            };
            let total_brake_torque = service_brake_torque + handbrake_torque;

            // Effective Pacejka friction with load sensitivity, surface multiplier, and wheel-loss limp scaling.
            let load_scale = self.pacejka.load_friction_scale(tire_normal_load);
            let limp_grip = 0.65 + 0.35 * stability;
            let eff_mu = surface_mu * load_scale * limp_grip;

            // Handbrake locks rear wheels and slashes rear lateral grip for crisp controllable drifts.
            let handbrake_lat_scale = if cfg.is_handbrake && handbrake > 0.05 {
                (1.0 - 0.56 * handbrake).clamp(0.35, 1.0)
            } else {
                1.0
            };

            // Update wheel angular velocity (2 sub-steps for high-frequency Pacejka stability).
            let wheel_inertia = 1.65_f32;
            let sub_dt = dt * 0.5;
            let mut omega = self.wheels[i].angular_velocity_rad_s;
            let mut f_long_final = 0.0_f32;
            let mut f_lat_final = 0.0_f32;
            let mut slip_ratio_final = 0.0_f32;
            let mut slip_angle_final = 0.0_f32;

            for _ in 0..2 {
                let wheel_lin_vel = omega * cfg.radius_m;
                let denom_long = v_long.abs().max(wheel_lin_vel.abs()).max(1.5);
                let slip_ratio = ((wheel_lin_vel - v_long) / denom_long).clamp(-1.5, 1.5);
                let slip_angle = (-v_lat).atan2(v_long.abs().max(1.0));

                let d_long = self.pacejka.d_long * eff_mu;
                let d_lat = self.pacejka.d_lat * eff_mu * handbrake_lat_scale;

                let mut f_long = tire_normal_load
                    * PacejkaParams::magic_formula(
                        slip_ratio,
                        self.pacejka.b_long,
                        self.pacejka.c_long,
                        d_long,
                        self.pacejka.e_long,
                    );
                let mut f_lat = tire_normal_load
                    * PacejkaParams::magic_formula(
                        slip_angle,
                        self.pacejka.b_lat,
                        self.pacejka.c_lat,
                        d_lat,
                        self.pacejka.e_lat,
                    );

                // Friction ellipse (combined-slip saturation).
                let f_long_max = (tire_normal_load * d_long).max(1.0);
                let f_lat_max = (tire_normal_load * d_lat).max(1.0);
                let ellipse =
                    ((f_long / f_long_max).powi(2) + (f_lat / f_lat_max).powi(2)).sqrt();
                if ellipse > 1.0 {
                    let inv = 1.0 / ellipse;
                    f_long *= inv;
                    f_lat *= inv;
                }

                // Rolling resistance opposing wheel velocity.
                let rolling_force = -v_long.clamp(-1.0, 1.0) * 0.015 * rolling_mult * tire_normal_load;
                let total_f_long = f_long + rolling_force;

                // Wheel spin integration.
                let net_torque = wheel_drive_torque - f_long * cfg.radius_m;
                omega += (net_torque / wheel_inertia) * sub_dt;

                // Apply brake torque opposing spin without reversing direction.
                if total_brake_torque > 0.0 {
                    let brake_delta = (total_brake_torque / wheel_inertia) * sub_dt;
                    if omega.abs() <= brake_delta {
                        omega = 0.0;
                    } else {
                        omega -= omega.signum() * brake_delta;
                    }
                }
                omega = omega.clamp(-240.0, 240.0);

                f_long_final = total_f_long;
                f_lat_final = f_lat;
                slip_ratio_final = slip_ratio;
                slip_angle_final = slip_angle;
            }

            // Low-speed static lateral damping to prevent micro-jitter at rest.
            if v_long.abs() < 0.35 && v_lat.abs() < 0.35 && throttle < 0.05 {
                f_lat_final *= 0.25;
            }

            self.wheels[i].angular_velocity_rad_s = omega;
            self.wheels[i].spin_angle_rad += omega * dt;
            self.wheels[i].slip_ratio = slip_ratio_final;
            self.wheels[i].slip_angle_rad = slip_angle_final;
            self.wheels[i].longitudinal_force_n = f_long_final;
            self.wheels[i].lateral_force_n = f_lat_final;

            // Tire smoke and skidmark intensity from combined slip + vertical load.
            let combined_slip =
                (slip_ratio_final.abs() * 1.15).hypot(slip_angle_final.abs() * 1.6);
            let load_factor = (tire_normal_load / 2_800.0).clamp(0.0, 1.2);
            let speed_gate = (vel_at_contact.length() / 2.5).clamp(0.0, 1.0);
            let skid = ((combined_slip - 0.14) / 0.45 * load_factor * speed_gate).clamp(0.0, 1.0);
            let smoke = ((combined_slip - 0.22) / 0.50 * load_factor * speed_gate).clamp(0.0, 1.0);
            self.wheels[i].skidmark_intensity = skid;
            self.wheels[i].smoke_intensity = smoke;
            max_skidmark = max_skidmark.max(skid);
            max_tire_smoke = max_tire_smoke.max(smoke);

            // Apply suspension and tire forces to chassis.
            let susp_vec = Vec3::Y * susp_force;
            let tire_vec = wheel_fwd * f_long_final + wheel_right * f_lat_final;
            total_force += susp_vec + tire_vec;

            // Suspension acts at mount lever arm; tire force acts at reduced roll-center height
            // for realistic body roll without premature tripping.
            let susp_arm = wheel_world_mounts[i] - self.position;
            let tire_arm = Vec3::new(r_contact.x, -0.24, r_contact.z);
            total_torque += susp_arm.cross(susp_vec) + tire_arm.cross(tire_vec);
        }

        // 4. Aerodynamic drag & downforce.
        let speed = self.velocity.length();
        if speed > 0.01 {
            // Crushed body panels increase aerodynamic drag slightly.
            let drag_damage = 1.0 + 0.35 * self.mean_front_crush_ratio();
            let aero_drag = -self.velocity * (speed * self.aero_drag_coeff * drag_damage);
            total_force += aero_drag;
            // Rear spoiler adds subtle high-speed downforce when attached.
            if self.spoiler_attached {
                let downforce = -0.18 * forward_speed * forward_speed;
                total_force.y += downforce;
            }
        }

        // 5. Rollover torque stability & aerodynamic angular damping.
        let (pitch_rad, roll_rad) = self.chassis_pitch_and_roll();
        self.rolled_over = roll_rad.abs() > 1.30; // ~75 deg
        if grounded_count > 0 && !self.rolled_over {
            // Subtle anti-rollover stabilization torque keeps aggressive drifts planted.
            let local_ang = inv_rot * self.angular_velocity;
            let roll_restore = -roll_rad * 6_200.0 - local_ang.z * 2_200.0;
            let pitch_restore = -pitch_rad * 4_500.0 - local_ang.x * 2_400.0;
            let yaw_damp = -local_ang.y * 650.0;
            total_torque += self.orientation * Vec3::new(pitch_restore, yaw_damp, roll_restore);
        } else {
            // Airborne gentle angular damping.
            total_torque -= self.angular_velocity * 320.0;
        }

        // 6. Semi-implicit Euler integration of chassis linear & angular kinematics.
        let accel = total_force / mass;
        self.velocity += accel * dt;

        // Clean stop at very low speed with brakes applied and no throttle.
        if grounded_count > 0
            && throttle < 0.05
            && (brake > 0.1 || handbrake > 0.1)
            && self.velocity.length() < 0.25
        {
            self.velocity.x = 0.0;
            self.velocity.z = 0.0;
        }

        let inv_inertia = Vec3::new(1.0 / 2_400.0, 1.0 / 3_200.0, 1.0 / 1_100.0);
        let local_torque = inv_rot * total_torque;
        let local_ang_accel = local_torque * inv_inertia;
        self.angular_velocity += (self.orientation * local_ang_accel) * dt;
        self.angular_velocity = self.angular_velocity.clamp_length_max(12.0);

        self.position += self.velocity * dt;

        // Prevent chassis belly from sinking beneath ground plane.
        let min_belly_y = self.ground_y + 0.22;
        if self.position.y < min_belly_y {
            self.position.y = min_belly_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
        }

        let omega_len = self.angular_velocity.length();
        if omega_len > 1e-6 {
            let dq = Quat::from_axis_angle(self.angular_velocity / omega_len, omega_len * dt);
            self.orientation = (dq * self.orientation).normalize();
        }

        // 7. Resolve live barrier collisions and route high impulses into VehicleCrushBody.
        let (collided_this_tick, impact_impulse_ns) = self.resolve_barrier_collisions(barriers);

        // 8. Sync & advance coupled VehicleCrushBody (swinging unlatched panels & detached debris).
        self.crush_body.position = self.position;
        self.crush_body.velocity = self.velocity;
        self.crush_body.angular_velocity = self.angular_velocity;
        self.crush_body.step(dt);
        // Keep rig position/velocity authoritative; crush_body.step() advances debris & panel swings.
        self.crush_body.position = self.position;
        self.crush_body.velocity = self.velocity;
        self.crush_body.angular_velocity = self.angular_velocity;

        // 9. Update smoothed G-forces, airborne state, and output telemetry.
        let dv = (self.velocity - self.prev_velocity) / dt;
        let local_accel = self.orientation.inverse() * dv;
        let smooth = (8.0 * dt).min(1.0);
        self.longitudinal_g += (local_accel.z / self.gravity - self.longitudinal_g) * smooth;
        self.lateral_g += (local_accel.x / self.gravity - self.lateral_g) * smooth;
        self.prev_velocity = self.velocity;

        self.airborne = grounded_count == 0;
        if self.airborne {
            self.airborne_time_s += dt;
        } else {
            self.airborne_time_s = 0.0;
        }

        let new_local_vel = self.orientation.inverse() * self.velocity;
        let drift_slip_angle_rad = if new_local_vel.z.abs() > 1.0 || new_local_vel.x.abs() > 1.0 {
            new_local_vel.x.atan2(new_local_vel.z.abs().max(0.5))
        } else {
            0.0
        };
        let (out_pitch, out_roll) = self.chassis_pitch_and_roll();

        // Suppress unused warning on lateral_speed (kept for potential future yaw assist).
        let _ = lateral_speed;

        VehicleDemolitionStepOutput {
            forward_speed_mps: new_local_vel.z,
            speed_mps: self.velocity.length(),
            drift_slip_angle_rad,
            gear: self.drivetrain.gear,
            rpm: self.drivetrain.rpm,
            longitudinal_g: self.longitudinal_g,
            lateral_g: self.lateral_g,
            pitch_rad: out_pitch,
            roll_rad: out_roll,
            airborne: self.airborne,
            rolled_over: self.rolled_over,
            attached_wheels: self.crush_body.attached_wheel_count(),
            max_tire_smoke,
            max_skidmark,
            max_spark_intensity: max_spark,
            engine_smoke_intensity: self.engine_smoke_intensity,
            engine_fire_intensity: self.engine_fire_intensity,
            engine_health: self.engine_health,
            windshield: self.windshield,
            spoiler_attached: self.spoiler_attached,
            collided_this_tick,
            impact_impulse_ns,
        }
    }

    /// Update gearbox, RPM, turbo spool, and nitrous boost; returns total wheel-axle drive torque (`N*m`).
    #[allow(clippy::too_many_arguments)]
    fn update_drivetrain(
        &mut self,
        throttle: f32,
        brake: f32,
        nitrous_btn: bool,
        shift_delta: i8,
        forward_speed: f32,
        handbrake: f32,
        dt: f32,
    ) -> f32 {
        let dt_sec = dt;

        // Tick shift clutch timer.
        if self.drivetrain.shift_timer_s > 0.0 {
            self.drivetrain.shift_timer_s = (self.drivetrain.shift_timer_s - dt_sec).max(0.0);
        }

        // Manual vs. automatic gear selection.
        match self.drivetrain.mode {
            TransmissionMode::Manual => {
                if shift_delta != 0 && self.drivetrain.shift_timer_s <= 0.0 {
                    let next = (self.drivetrain.gear + shift_delta).clamp(-1, 6);
                    if next != self.drivetrain.gear {
                        self.drivetrain.gear = next;
                        self.drivetrain.shift_timer_s = self.drivetrain.shift_duration_s;
                    }
                }
            }
            TransmissionMode::Automatic => {
                if brake > 0.25 && throttle < 0.05 && forward_speed <= 0.35 {
                    self.drivetrain.gear = -1;
                } else if throttle > 0.05 && self.drivetrain.gear <= 0 && forward_speed >= -0.35 {
                    self.drivetrain.gear = 1;
                } else if self.drivetrain.gear >= 1 && self.drivetrain.shift_timer_s <= 0.0 {
                    if self.drivetrain.rpm >= self.drivetrain.upshift_rpm
                        && self.drivetrain.gear < 6
                    {
                        self.drivetrain.gear += 1;
                        self.drivetrain.shift_timer_s = self.drivetrain.shift_duration_s;
                    } else if self.drivetrain.rpm <= self.drivetrain.downshift_rpm
                        && self.drivetrain.gear > 1
                    {
                        self.drivetrain.gear -= 1;
                        self.drivetrain.shift_timer_s = self.drivetrain.shift_duration_s;
                    }
                }
            }
        }

        // Compute driven wheel speed -> engine RPM coupling.
        let wheel_radius = self.wheel_configs[2].radius_m.max(0.1);
        let gear_ratio = self.drivetrain.current_gear_ratio();
        let total_ratio = gear_ratio * self.drivetrain.final_drive;

        let target_rpm = if total_ratio.abs() > 0.01 {
            let wheel_rpm = (forward_speed / (std::f32::consts::TAU * wheel_radius)) * 60.0;
            let coupled = (wheel_rpm * total_ratio).abs();
            // Add clutch slip at low speed under throttle so launches pull strongly.
            let launch_rpm = self.drivetrain.idle_rpm + throttle * 2_200.0;
            coupled.max(launch_rpm)
        } else {
            self.drivetrain.idle_rpm + throttle * 4_500.0
        };

        let clamped_rpm = target_rpm.clamp(self.drivetrain.idle_rpm, self.drivetrain.redline_rpm);
        self.drivetrain.rpm += (clamped_rpm - self.drivetrain.rpm) * (16.0 * dt_sec).min(1.0);

        // Turbo spool pressure responds smoothly to throttle and RPM.
        let rpm_norm = ((self.drivetrain.rpm - self.drivetrain.idle_rpm)
            / (self.drivetrain.redline_rpm - self.drivetrain.idle_rpm).max(1.0))
        .clamp(0.0, 1.0);
        let target_boost = if throttle > 0.2 && self.drivetrain.shift_timer_s <= 0.0 {
            self.drivetrain.max_turbo_bar * throttle * rpm_norm
        } else {
            0.0
        };
        let spool_rate = if target_boost > self.drivetrain.turbo_boost_bar {
            3.2
        } else {
            6.5
        };
        self.drivetrain.turbo_boost_bar +=
            (target_boost - self.drivetrain.turbo_boost_bar) * (spool_rate * dt_sec).min(1.0);

        // Nitrous boost firing.
        self.drivetrain.nitrous_active = nitrous_btn
            && throttle > 0.25
            && self.drivetrain.nitrous_remaining > 0.0
            && self.drivetrain.gear >= 1
            && self.engine_health > 0.15;
        if self.drivetrain.nitrous_active {
            self.drivetrain.nitrous_remaining =
                (self.drivetrain.nitrous_remaining - 0.18 * dt_sec).max(0.0);
        }

        // Compute total wheel torque with turbo, nitrous, engine health, and shift cut.
        if self.drivetrain.shift_timer_s > 0.0 || self.drivetrain.gear == 0 {
            return 0.0;
        }
        let effective_throttle = if self.drivetrain.gear == -1 {
            // In reverse, either brake (automatic) or throttle drives backward.
            throttle.max(brake)
        } else {
            throttle * (1.0 - 0.35 * handbrake)
        };
        if effective_throttle <= 0.01 {
            return 0.0;
        }

        let base_torque = self.drivetrain.base_torque_at_rpm(self.drivetrain.rpm);
        let turbo_mult = 1.0 + 0.18 * self.drivetrain.turbo_boost_bar;
        let nitrous_mult = if self.drivetrain.nitrous_active {
            1.42
        } else {
            1.0
        };
        let damage_mult = self.engine_power_scale();
        let drivetrain_eff = 0.88_f32;

        // Soft rev-limiter near redline.
        let rev_limit_scale = if self.drivetrain.rpm > self.drivetrain.redline_rpm - 180.0 {
            0.25
        } else {
            1.0
        };

        base_torque
            * effective_throttle
            * turbo_mult
            * nitrous_mult
            * damage_mult
            * drivetrain_eff
            * rev_limit_scale
            * total_ratio
    }

    /// Detect and resolve collisions against static [`BarrierAabb`] obstacles, routing high-impulse
    /// hits directly into [`Self::apply_collision_impact`] and [`VehicleCrushBody`].
    fn resolve_barrier_collisions(&mut self, barriers: &[BarrierAabb]) -> (bool, f32) {
        if barriers.is_empty() {
            return (false, 0.0);
        }

        let hx = self.half_extents.x;
        let hy = self.half_extents.y * 0.7;
        let hz = self.half_extents.z;

        // 10 perimeter probe points in vehicle local space (front/rear corners + centers + sides).
        let local_probes = [
            Vec3::new(0.0, 0.0, hz),    // FrontCenter
            Vec3::new(-hx, 0.0, hz),    // FrontLeft
            Vec3::new(hx, 0.0, hz),     // FrontRight
            Vec3::new(0.0, 0.0, -hz),   // RearCenter
            Vec3::new(-hx, 0.0, -hz),   // RearLeft
            Vec3::new(hx, 0.0, -hz),    // RearRight
            Vec3::new(-hx, 0.0, 0.0),   // SideLeft
            Vec3::new(hx, 0.0, 0.0),    // SideRight
            Vec3::new(-hx, -hy, hz),    // Lower FrontLeft
            Vec3::new(hx, -hy, hz),     // Lower FrontRight
        ];

        let mut any_hit = false;
        let mut peak_impulse = 0.0_f32;

        for barrier in barriers {
            let mut deepest_pen = 0.0_f32;
            let mut hit_normal = Vec3::ZERO;
            let mut hit_point_sum = Vec3::ZERO;
            let mut hit_count = 0usize;

            for &local_p in &local_probes {
                let world_p = self.position + self.orientation * local_p;
                if world_p.x >= barrier.min.x
                    && world_p.x <= barrier.max.x
                    && world_p.y >= barrier.min.y
                    && world_p.y <= barrier.max.y
                    && world_p.z >= barrier.min.z
                    && world_p.z <= barrier.max.z
                {
                    let dx_min = world_p.x - barrier.min.x;
                    let dx_max = barrier.max.x - world_p.x;
                    let dy_min = world_p.y - barrier.min.y;
                    let dy_max = barrier.max.y - world_p.y;
                    let dz_min = world_p.z - barrier.min.z;
                    let dz_max = barrier.max.z - world_p.z;

                    let (pen, normal) = [
                        (dx_min, -Vec3::X),
                        (dx_max, Vec3::X),
                        (dy_min, -Vec3::Y),
                        (dy_max, Vec3::Y),
                        (dz_min, -Vec3::Z),
                        (dz_max, Vec3::Z),
                    ]
                    .into_iter()
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap_or((0.0, Vec3::Y));

                    hit_point_sum += world_p;
                    hit_count += 1;
                    if pen > deepest_pen {
                        deepest_pen = pen;
                        hit_normal = normal;
                    }
                }
            }

            if hit_count > 0 && deepest_pen > 0.0 {
                let avg_hit_world = hit_point_sum / (hit_count as f32);
                // Separate chassis out of barrier.
                self.position += hit_normal * (deepest_pen + 0.002);

                let r = avg_hit_world - self.position;
                let v_contact = self.velocity + self.angular_velocity.cross(r);
                let closing_speed = -v_contact.dot(hit_normal);
                if closing_speed > 0.25 {
                    let imp = self.apply_collision_impact(
                        avg_hit_world,
                        hit_normal,
                        closing_speed,
                        barrier.restitution,
                    );
                    any_hit = true;
                    peak_impulse = peak_impulse.max(imp);
                }
            }
        }

        (any_hit, peak_impulse)
    }

    /// Compute `(pitch_rad, roll_rad)` from chassis orientation (`+` pitch = nose down, `+` roll = right).
    #[must_use]
    pub fn chassis_pitch_and_roll(&self) -> (f32, f32) {
        let fwd = self.orientation * Vec3::Z;
        let right = self.orientation * Vec3::X;
        let pitch = (-fwd.y).clamp(-1.0, 1.0).asin();
        let roll = (-right.y).clamp(-1.0, 1.0).asin();
        (pitch, roll)
    }

    /// Snapshot of all 8 perimeter crush zone ratios (`0.0..=1.0`).
    #[must_use]
    pub fn crush_zone_ratios(&self) -> [f32; PERIMETER_CRUSH_ZONE_COUNT] {
        let mut out = [0.0_f32; PERIMETER_CRUSH_ZONE_COUNT];
        for (i, z) in self.crush_body.crush_zones.iter().enumerate() {
            out[i] = z.crush_ratio();
        }
        out
    }

    /// Canonical FNV-1a 64-bit state digest for bit-exact determinism verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.update_u64(self.tick);
        h.update_vec3(self.position);
        h.update_quat(self.orientation);
        h.update_vec3(self.velocity);
        h.update_vec3(self.angular_velocity);
        h.update_u8(self.drivetrain.mode.discriminant());
        h.update_u8(self.drivetrain.layout.discriminant());
        h.update_i8(self.drivetrain.gear);
        h.update_f32(self.drivetrain.rpm);
        h.update_f32(self.drivetrain.shift_timer_s);
        h.update_f32(self.drivetrain.turbo_boost_bar);
        h.update_f32(self.drivetrain.nitrous_remaining);
        h.update_bool(self.drivetrain.nitrous_active);
        h.update_f32(self.engine_health);
        h.update_f32(self.engine_smoke_intensity);
        h.update_f32(self.engine_fire_intensity);
        h.update_u8(self.windshield.discriminant());
        h.update_f32(self.windshield_health);
        h.update_bool(self.spoiler_attached);
        h.update_f32(self.spoiler_health);
        h.update_bool(self.airborne);
        h.update_f32(self.airborne_time_s);
        h.update_bool(self.rolled_over);
        h.update_f32(self.longitudinal_g);
        h.update_f32(self.lateral_g);
        for w in &self.wheels {
            h.update_bool(w.attached);
            h.update_bool(w.grounded);
            h.update_f32(w.compression_m);
            h.update_f32(w.steer_angle_rad);
            h.update_f32(w.angular_velocity_rad_s);
            h.update_f32(w.normal_load_n);
            h.update_f32(w.slip_ratio);
            h.update_f32(w.slip_angle_rad);
            h.update_f32(w.longitudinal_force_n);
            h.update_f32(w.lateral_force_n);
            h.update_f32(w.smoke_intensity);
            h.update_f32(w.skidmark_intensity);
            h.update_f32(w.spark_intensity);
        }
        h.update_u64(self.crush_body.state_digest());
        h.finish()
    }
}

// ============================================================================
// Tests (1,200-Tick 120 Hz Drift + Barrier Crash + Demolition + Determinism)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Run a complete 1,200-tick (10 s @ 120 Hz) high-speed acceleration, handbrake drift,
    /// barrier crash, and post-crash limp scenario.
    fn run_1200_tick_drift_and_demolition_scenario() -> (
        VehicleDemolitionRig,
        i8,
        f32,
        f32,
        f32,
        bool,
        f32,
    ) {
        let dt = 1.0_f32 / 120.0;
        let mut rig = VehicleDemolitionRig::new(Vec3::new(0.0, 0.65, 0.0));

        // Concrete barrier placed straight ahead on the drift/crash corridor; we dynamically
        // place it at tick 660 directly in front of the car's heading so the high-speed crash
        // always strikes squarely after the drift maneuver!
        let mut barriers: Vec<BarrierAabb> = Vec::new();

        let mut max_gear_reached: i8 = 1;
        let mut max_drift_slip_rad: f32 = 0.0;
        let mut peak_pre_crash_speed: f32 = 0.0;
        let mut peak_post_crash_speed: f32 = 0.0;
        let mut crash_occurred = false;
        let mut peak_spark: f32 = 0.0;

        for tick in 0..1_200_u32 {
            // Phase 1 (ticks 0..540, 4.5 s): Full-throttle acceleration through gears 1 -> 4.
            // Phase 2 (ticks 540..660, 1.0 s): High-speed handbrake drift turn.
            // Phase 3 (ticks 660..820): Straighten into concrete barrier -> live demolition!
            // Phase 4 (ticks 820..1200): Attempt full-throttle limp acceleration post-crash.
            let input = if tick < 560 {
                VehicleDemolitionInput {
                    throttle: 1.0,
                    brake: 0.0,
                    steer: 0.0,
                    handbrake: 0.0,
                    nitrous: (120..400).contains(&tick),
                    shift_delta: 0,
                    surface: DrivingSurface::Asphalt,
                }
            } else if tick < 670 {
                VehicleDemolitionInput {
                    throttle: 0.85,
                    brake: 0.0,
                    steer: 0.78,
                    handbrake: if tick < 620 { 0.90 } else { 0.0 },
                    nitrous: false,
                    shift_delta: 0,
                    surface: DrivingSurface::Asphalt,
                }
            } else {
                VehicleDemolitionInput {
                    throttle: 1.0,
                    brake: 0.0,
                    steer: 0.0,
                    handbrake: 0.0,
                    nitrous: false,
                    shift_delta: 0,
                    surface: DrivingSurface::Asphalt,
                }
            };

            // Place a heavy concrete barrier directly ahead of the vehicle nose at tick 730
            // after it recovers from the drift and builds back to high speed.
            if tick == 730 {
                let fwd = (rig.orientation * Vec3::Z).with_y(0.0).normalize_or_zero();
                let wall_center = rig.position + fwd * 5.5;
                barriers.push(BarrierAabb::new(
                    wall_center - Vec3::new(3.0, 1.0, 3.0),
                    wall_center + Vec3::new(3.0, 3.0, 3.0),
                ));
            }

            // Clear barrier after crash rebound so phase 4 measures post-crash limp top speed.
            if tick == 860 {
                barriers.clear();
            }

            let out = rig.step_with_barriers(input, dt, &barriers);
            assert!(
                rig.is_finite(),
                "non-finite vehicle state at tick {tick}"
            );

            if out.gear > max_gear_reached {
                max_gear_reached = out.gear;
            }
            if (560..670).contains(&tick) {
                max_drift_slip_rad = max_drift_slip_rad.max(out.drift_slip_angle_rad.abs());
            }
            if tick < 730 {
                peak_pre_crash_speed = peak_pre_crash_speed.max(out.forward_speed_mps);
            }
            if out.collided_this_tick {
                crash_occurred = true;
            }
            if tick >= 860 {
                peak_post_crash_speed = peak_post_crash_speed.max(out.forward_speed_mps.abs());
                peak_spark = peak_spark.max(out.max_spark_intensity);
            }
        }

        (
            rig,
            max_gear_reached,
            max_drift_slip_rad,
            peak_pre_crash_speed,
            peak_post_crash_speed,
            crash_occurred,
            peak_spark,
        )
    }

    #[test]
    fn vehicle_demolition_1200_tick_drift_crash_and_determinism() {
        let (
            rig_a,
            max_gear,
            max_drift_slip,
            pre_crash_speed,
            post_crash_speed,
            crash_occurred,
            peak_spark,
        ) = run_1200_tick_drift_and_demolition_scenario();

        // 1. Smooth acceleration through gears 1 -> 4, realistic drift slip angle, zero NaN.
        assert!(
            max_gear >= 4,
            "expected vehicle to shift through gears 1->4, reached gear {max_gear}"
        );
        assert!(
            pre_crash_speed > 35.0,
            "expected high pre-crash speed > 35 m/s, got {pre_crash_speed:.2}"
        );
        assert!(
            max_drift_slip > 0.18,
            "expected realistic handbrake drift slip angle > 0.18 rad (~10 deg), got {max_drift_slip:.3}"
        );

        // 2. High-speed barrier collision crushes front zones, detaches bumper/hood/wheel,
        //    shatters windshield, triggers engine smoke, and degrades top speed cleanly.
        assert!(crash_occurred, "expected barrier collision to occur");
        assert!(
            rig_a.front_crush_ratio() > 0.65,
            "expected heavy front crush > 0.65, got {:.2}",
            rig_a.front_crush_ratio()
        );
        assert!(
            !rig_a.is_part_attached(VehiclePartKind::FrontBumper),
            "expected FrontBumper to detach in high-speed barrier crash"
        );
        assert!(
            !rig_a.is_part_attached(VehiclePartKind::Hood),
            "expected Hood to detach in high-speed barrier crash"
        );
        let front_wheel_detached = !rig_a.is_part_attached(VehiclePartKind::WheelFL)
            || !rig_a.is_part_attached(VehiclePartKind::WheelFR);
        assert!(
            front_wheel_detached,
            "expected at least one front wheel to detach in high-speed barrier crash"
        );
        assert_eq!(
            rig_a.windshield,
            WindshieldState::Shattered,
            "expected windshield to shatter on high-speed barrier crash"
        );
        assert!(
            rig_a.engine_smoke_intensity > 0.3,
            "expected engine smoke telemetry > 0.3, got {:.2}",
            rig_a.engine_smoke_intensity
        );
        assert!(
            post_crash_speed < pre_crash_speed * 0.65,
            "expected post-crash top speed ({post_crash_speed:.2} m/s) to degrade cleanly vs pre-crash ({pre_crash_speed:.2} m/s)"
        );
        assert!(
            peak_spark > 0.05,
            "expected detached wheel limp mode to emit metal-on-ground sparks, got {peak_spark:.3}"
        );

        // 3. Bit-exact determinism across two independent 1,200-tick runs.
        let (rig_b, ..) = run_1200_tick_drift_and_demolition_scenario();
        assert_eq!(
            rig_a.state_digest(),
            rig_b.state_digest(),
            "1,200-tick runs must be bit-exact deterministic"
        );
        assert_eq!(rig_a.position, rig_b.position);
        assert_eq!(rig_a.velocity, rig_b.velocity);
        assert_eq!(rig_a.orientation, rig_b.orientation);
    }

    #[test]
    fn vehicle_demolition_surface_friction_ordering() {
        let dt = 1.0_f32 / 120.0;
        let surfaces = [
            DrivingSurface::Asphalt,
            DrivingSurface::DrySand,
            DrivingSurface::WetSand,
            DrivingSurface::Snow,
            DrivingSurface::Ice,
        ];
        let mut speeds = Vec::new();

        for surface in surfaces {
            let mut rig = VehicleDemolitionRig::new(Vec3::new(0.0, 0.65, 0.0));
            let input = VehicleDemolitionInput {
                throttle: 1.0,
                surface,
                ..Default::default()
            };
            let mut last_speed = 0.0_f32;
            for _ in 0..240 {
                last_speed = rig.step(input, dt).forward_speed_mps;
            }
            speeds.push(last_speed);
        }

        // Asphalt acceleration must significantly beat Snow and Ice.
        assert!(
            speeds[0] > speeds[1] && speeds[1] > speeds[3] && speeds[3] > speeds[4],
            "expected surface acceleration ordering Asphalt > DrySand > Snow > Ice, got {speeds:?}"
        );
    }

    #[test]
    fn vehicle_demolition_manual_gearbox_and_reverse() {
        let dt = 1.0_f32 / 120.0;
        let mut rig = VehicleDemolitionRig::new(Vec3::new(0.0, 0.65, 0.0));
        rig.drivetrain.mode = TransmissionMode::Manual;
        rig.drivetrain.gear = 1;

        // Shift down twice: 1 -> 0 (Neutral) -> -1 (Reverse).
        rig.step(
            VehicleDemolitionInput {
                shift_delta: -1,
                ..Default::default()
            },
            dt,
        );
        assert_eq!(rig.drivetrain.gear, 0);

        for _ in 0..20 {
            rig.step(VehicleDemolitionInput::default(), dt);
        }
        rig.step(
            VehicleDemolitionInput {
                shift_delta: -1,
                ..Default::default()
            },
            dt,
        );
        assert_eq!(rig.drivetrain.gear, -1);

        // Drive in reverse for 1 second.
        let mut speed = 0.0_f32;
        for _ in 0..120 {
            speed = rig
                .step(
                    VehicleDemolitionInput {
                        throttle: 0.9,
                        ..Default::default()
                    },
                    dt,
                )
                .forward_speed_mps;
        }
        assert!(
            speed < -4.0,
            "expected reverse gear to accelerate backward (< -4 m/s), got {speed:.2}"
        );
    }

    #[test]
    fn vehicle_demolition_rear_impact_detaches_bumper_trunk_and_spoiler() {
        let mut rig = VehicleDemolitionRig::new(Vec3::new(0.0, 0.65, 0.0));
        assert!(rig.spoiler_attached);
        assert!(rig.is_part_attached(VehiclePartKind::RearBumper));
        assert!(rig.is_part_attached(VehiclePartKind::Trunk));

        // High-speed rear-end collision at local z = -2.2.
        let hit_world = rig.position + Vec3::new(0.0, 0.0, -2.2);
        rig.apply_collision_impact(hit_world, Vec3::Z, 24.0, 0.15);

        assert!(!rig.is_part_attached(VehiclePartKind::RearBumper));
        assert!(!rig.is_part_attached(VehiclePartKind::Trunk));
        assert!(!rig.spoiler_attached);
    }

    #[test]
    fn vehicle_demolition_airborne_detection_and_landing() {
        let dt = 1.0_f32 / 120.0;
        let mut rig = VehicleDemolitionRig::new(Vec3::new(0.0, 3.5, 0.0));

        let out_air = rig.step(VehicleDemolitionInput::default(), dt);
        assert!(out_air.airborne, "expected elevated spawn to be airborne");

        for _ in 0..240 {
            rig.step(VehicleDemolitionInput::default(), dt);
        }
        assert!(
            !rig.airborne,
            "expected vehicle to land and settle on ground"
        );
        assert!(rig.is_finite());
    }
}
