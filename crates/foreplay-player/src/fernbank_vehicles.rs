// SPDX-License-Identifier: MPL-2.0
//! Live CitySample-Style Driving & Vehicle Demolition World Mode (`foreplay-player::fernbank_vehicles`).
//!
//! Pure-`std`, zero-dependency (`MPL-2.0`) vehicle district simulation and procedural 3D GPU mesh/VFX
//! exporter designed to plug directly into `foreplay-player --fernbank` while mirroring the 8-zone
//! chassis crush and 10-part detachment contract of `foreplay_physics::vehicle_demolition`.
//!
//! Coordinate convention (right-handed Y-up matching `showcase_draw::look_at` and cooked `.fpa` vehicles):
//! `+Z` forward, `-X` right (`+X` left), `+Y` up. Positive steering (`+1.0`) turns right (increasing `yaw_rad`).

#![forbid(unsafe_code)]

use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// World-space origin of the Fernbank `CitySampleHighway` vehicle district (`[x, y, z]` meters).
pub const CITY_SAMPLE_HIGHWAY_ORIGIN: [f32; 3] = [-160.0, 8.0, 110.0];

/// Fixed simulation timestep (`120 Hz`).
pub const VEHICLE_FIXED_DT: f32 = 1.0 / 120.0;

/// Gravitational acceleration (`m/s²`).
pub const GRAVITY_MPS2: f32 = 9.81;

/// Number of perimeter body-panel crush zones around the vehicle chassis.
///
/// Indexing (clockwise from front-left in vehicle local space where `+Z` is forward and `+X` is right):
/// - `0`: Front-Left
/// - `1`: Front-Center
/// - `2`: Front-Right
/// - `3`: Side-Right
/// - `4`: Rear-Right
/// - `5`: Rear-Center
/// - `6`: Rear-Left
/// - `7`: Side-Left
pub const CRUSH_ZONE_COUNT: usize = 8;

/// Number of detachable vehicle parts mirroring `foreplay_physics::crush_collapse::VehiclePartKind`.
pub const DETACHABLE_PART_COUNT: usize = 10;

/// Front crush threshold above which continuous engine smoke particles emit.
pub const ENGINE_SMOKE_CRUSH_THRESHOLD: f32 = 0.65;

/// Front crush threshold above which continuous engine fire particles emit.
pub const ENGINE_FIRE_CRUSH_THRESHOLD: f32 = 0.80;

// ============================================================================
// 1. Pure-std Math & Deterministic Hash Helpers
// ============================================================================

#[inline]
fn v3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_len_sq(a: [f32; 3]) -> f32 {
    v3_dot(a, a)
}

#[inline]
fn v3_len(a: [f32; 3]) -> f32 {
    v3_len_sq(a).sqrt()
}

#[inline]
fn v3_normalize(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len = v3_len(a);
    if len > 1e-6 && len.is_finite() {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

#[inline]
fn v3_is_finite(a: [f32; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn det_hash01(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    (x as f32) / (u32::MAX as f32)
}

#[inline]
fn det_signed(seed: u32) -> f32 {
    det_hash01(seed) * 2.0 - 1.0
}

/// Orthonormal 3D vehicle basis (`right = -X`, `up = +Y`, `forward = +Z` at zero pose).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Basis3 {
    right: [f32; 3],
    up: [f32; 3],
    forward: [f32; 3],
}

impl Basis3 {
    /// Constructs a vehicle basis from heading `yaw_rad` (`0` = `+Z`, positive turns right toward `-X`),
    /// `pitch_rad` (positive pitches nose up), and `roll_rad` (positive rolls right side down).
    fn from_yaw_pitch_roll(yaw_rad: f32, pitch_rad: f32, roll_rad: f32) -> Self {
        let (sy, cy) = yaw_rad.sin_cos();
        let (sp, cp) = pitch_rad.sin_cos();
        let (sr, cr) = roll_rad.sin_cos();

        // Yaw around +Y in right-handed world: forward0 = [-sy, 0, cy], right0 = forward0 x up0 = [-cy, 0, -sy].
        let f0 = [-sy, 0.0, cy];
        let r0 = [-cy, 0.0, -sy];
        let u0 = [0.0, 1.0, 0.0];

        // Pitch nose up: forward1 = cp * f0 + sp * u0, up1 = -sp * f0 + cp * u0.
        let f1 = v3_add(v3_scale(f0, cp), v3_scale(u0, sp));
        let u1 = v3_add(v3_scale(f0, -sp), v3_scale(u0, cp));

        // Roll right side down: right2 = cr * r0 - sr * u1, up2 = sr * r0 + cr * u1.
        let r2 = v3_add(v3_scale(r0, cr), v3_scale(u1, -sr));
        let u2 = v3_add(v3_scale(r0, sr), v3_scale(u1, cr));

        Self {
            right: v3_normalize(r2, [-1.0, 0.0, 0.0]),
            up: v3_normalize(u2, [0.0, 1.0, 0.0]),
            forward: v3_normalize(f1, [0.0, 0.0, 1.0]),
        }
    }

    #[inline]
    fn local_dir_to_world(&self, local: [f32; 3]) -> [f32; 3] {
        [
            self.right[0] * local[0] + self.up[0] * local[1] + self.forward[0] * local[2],
            self.right[1] * local[0] + self.up[1] * local[1] + self.forward[1] * local[2],
            self.right[2] * local[0] + self.up[2] * local[1] + self.forward[2] * local[2],
        ]
    }

    #[inline]
    fn local_point_to_world(&self, origin: [f32; 3], local: [f32; 3]) -> [f32; 3] {
        v3_add(origin, self.local_dir_to_world(local))
    }

    #[inline]
    fn world_dir_to_local(&self, world: [f32; 3]) -> [f32; 3] {
        [
            v3_dot(world, self.right),
            v3_dot(world, self.up),
            v3_dot(world, self.forward),
        ]
    }
}

// ============================================================================
// 2. Vehicle Archetypes & Specifications
// ============================================================================

/// The 3 CitySample-inspired Fernbank drivable vehicle archetypes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VehicleArchetype {
    /// Low-slung twin-turbo sports coupe: crimson/carbon, high grip, top speed `72 m/s`, agile drift.
    #[default]
    ApexGT,
    /// Heavy V8 interceptor: obsidian/gold stripe, massive torque, smoky handbrake drifts, heavy ramming mass.
    VanguardMuscle,
    /// Lifted coastal off-roader: emerald/matte-black, high suspension travel, crushes dunes & ramps.
    Outlander4x4,
}

impl VehicleArchetype {
    /// All available vehicle archetypes in cycle order.
    pub const ALL: [Self; 3] = [Self::ApexGT, Self::VanguardMuscle, Self::Outlander4x4];

    /// Cycles to the next vehicle archetype.
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::ApexGT => Self::VanguardMuscle,
            Self::VanguardMuscle => Self::Outlander4x4,
            Self::Outlander4x4 => Self::ApexGT,
        }
    }

    /// Cycles to the previous vehicle archetype.
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::ApexGT => Self::Outlander4x4,
            Self::VanguardMuscle => Self::ApexGT,
            Self::Outlander4x4 => Self::VanguardMuscle,
        }
    }

    /// Human-readable Fernbank display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ApexGT => "Apex GT Twin-Turbo",
            Self::VanguardMuscle => "Vanguard V8 Interceptor",
            Self::Outlander4x4 => "Outlander Coastal 4x4",
        }
    }

    /// Physical, drivetrain, suspension, and visual specification for this archetype.
    #[must_use]
    pub const fn spec(self) -> VehicleArchetypeSpec {
        match self {
            Self::ApexGT => VehicleArchetypeSpec {
                archetype: Self::ApexGT,
                mass_kg: 1380.0,
                half_extents: [0.96, 0.42, 2.26],
                cabin_height_m: 0.46,
                wheel_radius_m: 0.34,
                wheel_width_m: 0.28,
                wheelbase_half_z: 1.40,
                track_half_x: 0.86,
                suspension_rest_m: 0.26,
                suspension_travel_m: 0.16,
                suspension_stiffness: 42_000.0,
                suspension_damping: 4_800.0,
                top_speed_mps: 72.0,
                peak_drive_force_n: 18_800.0,
                brake_force_n: 26_000.0,
                max_steer_rad: 0.56,
                tire_grip: 1.24,
                drift_grip_scale: 0.52,
                nitrous_force_mult: 1.42,
                awd_front_bias: 0.20,
                ram_resistance: 0.85,
                primary_color: [0.82, 0.09, 0.12, 1.0],
                secondary_color: [0.10, 0.11, 0.13, 1.0],
                stripe_color: [0.14, 0.15, 0.18, 1.0],
                rim_color: [0.76, 0.78, 0.82, 1.0],
                has_racing_stripe: false,
                has_rear_wing: true,
                gear_ratios: [3.45, 2.38, 1.72, 1.30, 1.02, 0.82],
                redline_rpm: 8200.0,
            },
            Self::VanguardMuscle => VehicleArchetypeSpec {
                archetype: Self::VanguardMuscle,
                mass_kg: 1860.0,
                half_extents: [1.02, 0.48, 2.46],
                cabin_height_m: 0.50,
                wheel_radius_m: 0.37,
                wheel_width_m: 0.30,
                wheelbase_half_z: 1.50,
                track_half_x: 0.92,
                suspension_rest_m: 0.32,
                suspension_travel_m: 0.22,
                suspension_stiffness: 48_000.0,
                suspension_damping: 5_400.0,
                top_speed_mps: 64.0,
                peak_drive_force_n: 23_400.0,
                brake_force_n: 28_500.0,
                max_steer_rad: 0.54,
                tire_grip: 1.08,
                drift_grip_scale: 0.40,
                nitrous_force_mult: 1.46,
                awd_front_bias: 0.05,
                ram_resistance: 1.22,
                primary_color: [0.07, 0.08, 0.10, 1.0],
                secondary_color: [0.12, 0.13, 0.15, 1.0],
                stripe_color: [0.92, 0.74, 0.18, 1.0],
                rim_color: [0.85, 0.68, 0.22, 1.0],
                has_racing_stripe: true,
                has_rear_wing: false,
                gear_ratios: [3.20, 2.18, 1.56, 1.18, 0.94, 0.76],
                redline_rpm: 6800.0,
            },
            Self::Outlander4x4 => VehicleArchetypeSpec {
                archetype: Self::Outlander4x4,
                mass_kg: 2150.0,
                half_extents: [1.06, 0.60, 2.38],
                cabin_height_m: 0.62,
                wheel_radius_m: 0.46,
                wheel_width_m: 0.34,
                wheelbase_half_z: 1.46,
                track_half_x: 0.96,
                suspension_rest_m: 0.54,
                suspension_travel_m: 0.36,
                suspension_stiffness: 52_000.0,
                suspension_damping: 6_200.0,
                top_speed_mps: 54.0,
                peak_drive_force_n: 22_000.0,
                brake_force_n: 29_000.0,
                max_steer_rad: 0.58,
                tire_grip: 1.14,
                drift_grip_scale: 0.58,
                nitrous_force_mult: 1.32,
                awd_front_bias: 0.50,
                ram_resistance: 1.30,
                primary_color: [0.08, 0.42, 0.24, 1.0],
                secondary_color: [0.11, 0.12, 0.13, 1.0],
                stripe_color: [0.16, 0.17, 0.18, 1.0],
                rim_color: [0.22, 0.24, 0.26, 1.0],
                has_racing_stripe: false,
                has_rear_wing: false,
                gear_ratios: [3.85, 2.52, 1.78, 1.32, 1.00, 0.80],
                redline_rpm: 6200.0,
            },
        }
    }
}

/// Complete physical and visual parameter table for a [`VehicleArchetype`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleArchetypeSpec {
    pub archetype: VehicleArchetype,
    pub mass_kg: f32,
    pub half_extents: [f32; 3],
    pub cabin_height_m: f32,
    pub wheel_radius_m: f32,
    pub wheel_width_m: f32,
    pub wheelbase_half_z: f32,
    pub track_half_x: f32,
    pub suspension_rest_m: f32,
    pub suspension_travel_m: f32,
    pub suspension_stiffness: f32,
    pub suspension_damping: f32,
    pub top_speed_mps: f32,
    pub peak_drive_force_n: f32,
    pub brake_force_n: f32,
    pub max_steer_rad: f32,
    pub tire_grip: f32,
    pub drift_grip_scale: f32,
    pub nitrous_force_mult: f32,
    pub awd_front_bias: f32,
    pub ram_resistance: f32,
    pub primary_color: [f32; 4],
    pub secondary_color: [f32; 4],
    pub stripe_color: [f32; 4],
    pub rim_color: [f32; 4],
    pub has_racing_stripe: bool,
    pub has_rear_wing: bool,
    pub gear_ratios: [f32; 6],
    pub redline_rpm: f32,
}

impl VehicleArchetypeSpec {
    /// Standing chassis center height above flat ground.
    #[must_use]
    pub fn ride_height_m(&self) -> f32 {
        self.wheel_radius_m + self.suspension_rest_m * 0.65 + self.half_extents[1] * 0.45
    }
}

// ============================================================================
// 3. CitySample Highway District Geometry (Straightaway, Drift Corner, Barriers, Ramp)
// ============================================================================

/// Surface friction classification in the `CitySampleHighway` district.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DistrictSurface {
    #[default]
    Asphalt,
    RampSteel,
    CoastalSand,
}

impl DistrictSurface {
    /// Peak tire friction multiplier relative to dry asphalt.
    #[must_use]
    pub const fn friction_multiplier(self) -> f32 {
        match self {
            Self::Asphalt => 1.00,
            Self::RampSteel => 0.94,
            Self::CoastalSand => 0.74,
        }
    }
}

/// Axis-aligned concrete crash barrier in the `CitySampleHighway` district.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcreteBarrier {
    pub id: u32,
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
}

impl ConcreteBarrier {
    /// Minimum AABB corner.
    #[must_use]
    pub fn min(&self) -> [f32; 3] {
        v3_sub(self.center, self.half_extents)
    }

    /// Maximum AABB corner.
    #[must_use]
    pub fn max(&self) -> [f32; 3] {
        v3_add(self.center, self.half_extents)
    }
}

/// Sloped stunt launch ramp aligned along `+Z` in the `CitySampleHighway` district.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StuntRamp {
    /// World-space center of the ramp's base entry edge (`x`, ground `y`, entry `z`).
    pub entry_center: [f32; 3],
    /// Total ramp width along `X` in meters.
    pub width_m: f32,
    /// Horizontal run length along `+Z` in meters.
    pub length_m: f32,
    /// Peak launch lip elevation above `entry_center[1]` in meters.
    pub peak_height_m: f32,
}

impl StuntRamp {
    /// Evaluates ramp deck elevation and surface normal if `(x, z)` lies within the ramp footprint.
    #[must_use]
    pub fn sample_height_and_normal(&self, x: f32, z: f32) -> Option<(f32, [f32; 3])> {
        let half_w = self.width_m * 0.5;
        if (x - self.entry_center[0]).abs() > half_w {
            return None;
        }
        let dz = z - self.entry_center[2];
        if dz < 0.0 || dz > self.length_m {
            return None;
        }
        let t = (dz / self.length_m).clamp(0.0, 1.0);
        // Slightly concave kicker profile for clean airborne arc without bottoming out at entry.
        let profile = t.powf(1.18);
        let y = self.entry_center[1] + self.peak_height_m * profile;
        let dy_dz = (self.peak_height_m / self.length_m) * 1.18 * t.max(0.05).powf(0.18);
        let normal = v3_normalize([0.0, 1.0, -dy_dz], [0.0, 1.0, 0.0]);
        Some((y, normal))
    }

    /// Launch slope angle at the ramp lip in radians.
    #[must_use]
    pub fn lip_pitch_rad(&self) -> f32 {
        let dy_dz = (self.peak_height_m / self.length_m) * 1.18;
        dy_dz.atan()
    }
}

/// Complete `CitySampleHighway` driving & demolition playground centered around `[-160.0, 8.0, 110.0]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CitySampleHighwayTrack {
    pub origin: [f32; 3],
    pub straight_length_m: f32,
    pub road_width_m: f32,
    pub drift_corner_center: [f32; 3],
    pub drift_corner_radius_m: f32,
    pub barriers: [ConcreteBarrier; 2],
    pub stunt_ramp: StuntRamp,
}

impl Default for CitySampleHighwayTrack {
    fn default() -> Self {
        let o = CITY_SAMPLE_HIGHWAY_ORIGIN;
        Self {
            origin: o,
            straight_length_m: 180.0,
            road_width_m: 22.0,
            drift_corner_center: [o[0] + 55.0, o[1], o[2] + 160.0],
            drift_corner_radius_m: 55.0,
            barriers: [
                // Barrier 0: Right-lane concrete Jersey barrier chicane along the straightaway.
                ConcreteBarrier {
                    id: 0,
                    center: [o[0] + 6.8, o[1] + 0.85, o[2] + 54.0],
                    half_extents: [2.8, 0.85, 1.0],
                },
                // Barrier 1: Heavy centerline concrete crash wall beyond the stunt landing zone.
                ConcreteBarrier {
                    id: 1,
                    center: [o[0], o[1] + 0.95, o[2] + 128.0],
                    half_extents: [6.2, 0.95, 1.15],
                },
            ],
            // Stunt launch ramp positioned straight ahead of the spawn pad along +Z.
            stunt_ramp: StuntRamp {
                entry_center: [o[0], o[1], o[2] + 34.0],
                width_m: 7.4,
                length_m: 14.5,
                peak_height_m: 3.6,
            },
        }
    }
}

impl CitySampleHighwayTrack {
    /// Samples ground height, surface normal, and surface material at `(x, z)`.
    #[must_use]
    pub fn sample_ground(&self, x: f32, z: f32) -> (f32, [f32; 3], DistrictSurface) {
        if let Some((y, normal)) = self.stunt_ramp.sample_height_and_normal(x, z) {
            return (y, normal, DistrictSurface::RampSteel);
        }
        let on_straight = (x - self.origin[0]).abs() <= self.road_width_m * 0.5
            && z >= self.origin[2] - 24.0
            && z <= self.origin[2] + self.straight_length_m;

        let dx = x - self.drift_corner_center[0];
        let dz = z - self.drift_corner_center[2];
        let r = (dx * dx + dz * dz).sqrt();
        let on_corner =
            (r - self.drift_corner_radius_m).abs() <= self.road_width_m * 0.62 && dz >= -18.0;

        let surface = if on_straight || on_corner {
            DistrictSurface::Asphalt
        } else {
            DistrictSurface::CoastalSand
        };
        (self.origin[1], [0.0, 1.0, 0.0], surface)
    }
}

// ============================================================================
// 4. Driving Controls, Drivetrain, Wheels, Crush Zones & Detachable Debris
// ============================================================================

/// Per-frame driver control inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleControlInput {
    /// Accelerator pedal (`0.0..=1.0`).
    pub throttle: f32,
    /// Brake / reverse pedal (`0.0..=1.0`).
    pub brake_reverse: f32,
    /// Steering input (`-1.0` full left .. `+1.0` full right).
    pub steer: f32,
    /// Rear-wheel handbrake drift lock (`Space`).
    pub handbrake: bool,
    /// Nitrous boost trigger (`Shift`).
    pub nitrous: bool,
}

/// Automatic 6-speed + reverse drivetrain telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrivetrainState {
    /// Active gear (`-1` = Reverse, `1..=6` = Forward).
    pub gear: i8,
    /// Engine speed in RPM (`850.0..=redline`).
    pub rpm: f32,
    /// Signed forward speed in `m/s`.
    pub forward_speed_mps: f32,
    /// Total 3D speed in `km/h`.
    pub speed_kmh: f32,
    /// Remaining nitrous reserve (`0.0..=1.0`).
    pub nitrous_charge: f32,
    /// Whether nitrous boost is actively firing blue exhaust flames.
    pub nitrous_active: bool,
    /// Engine mechanical health (`0.0..=1.0`), degraded by front crush.
    pub engine_health: f32,
}

impl Default for DrivetrainState {
    fn default() -> Self {
        Self {
            gear: 1,
            rpm: 900.0,
            forward_speed_mps: 0.0,
            speed_kmh: 0.0,
            nitrous_charge: 1.0,
            nitrous_active: false,
            engine_health: 1.0,
        }
    }
}

/// Wheel corner index (`0=FL`, `1=FR`, `2=RL`, `3=RR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WheelCorner {
    FrontLeft = 0,
    FrontRight = 1,
    RearLeft = 2,
    RearRight = 3,
}

impl WheelCorner {
    pub const ALL: [Self; 4] = [
        Self::FrontLeft,
        Self::FrontRight,
        Self::RearLeft,
        Self::RearRight,
    ];

    #[must_use]
    pub const fn is_front(self) -> bool {
        matches!(self, Self::FrontLeft | Self::FrontRight)
    }

    #[must_use]
    pub const fn is_left(self) -> bool {
        matches!(self, Self::FrontLeft | Self::RearLeft)
    }

    #[must_use]
    pub const fn part_kind(self) -> DetachablePartKind {
        match self {
            Self::FrontLeft => DetachablePartKind::WheelFL,
            Self::FrontRight => DetachablePartKind::WheelFR,
            Self::RearLeft => DetachablePartKind::WheelRL,
            Self::RearRight => DetachablePartKind::WheelRR,
        }
    }
}

/// Per-wheel suspension, Pacejka slip, and VFX telemetry state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelState {
    pub corner: WheelCorner,
    pub attached: bool,
    pub grounded: bool,
    /// Suspension compression fraction (`0.0` fully extended .. `1.0` bump stop).
    pub compression: f32,
    /// Steering angle in radians (non-zero on front wheels).
    pub steer_angle_rad: f32,
    /// Visual wheel spin angle in radians.
    pub spin_angle_rad: f32,
    /// Longitudinal slip ratio (`-1.0..=1.0`).
    pub slip_ratio: f32,
    /// Lateral slip angle in radians.
    pub slip_angle_rad: f32,
    /// Tire smoke intensity (`0.0..=1.0`).
    pub tire_smoke_intensity: f32,
    /// Metal hub spark intensity when wheel is detached and scraping pavement (`0.0..=1.0`).
    pub hub_spark_intensity: f32,
    /// Live world-space wheel hub center.
    pub world_pos: [f32; 3],
}

impl WheelState {
    fn new(corner: WheelCorner, world_pos: [f32; 3]) -> Self {
        Self {
            corner,
            attached: true,
            grounded: true,
            compression: 0.35,
            steer_angle_rad: 0.0,
            spin_angle_rad: 0.0,
            slip_ratio: 0.0,
            slip_angle_rad: 0.0,
            tire_smoke_intensity: 0.0,
            hub_spark_intensity: 0.0,
            world_pos,
        }
    }
}

/// Detachable body panels and wheel assemblies mirroring `foreplay_physics::crush_collapse::VehiclePartKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DetachablePartKind {
    Hood = 0,
    Trunk = 1,
    FrontLeftDoor = 2,
    FrontRightDoor = 3,
    FrontBumper = 4,
    RearBumper = 5,
    WheelFL = 6,
    WheelFR = 7,
    WheelRL = 8,
    WheelRR = 9,
}

impl DetachablePartKind {
    pub const ALL: [Self; DETACHABLE_PART_COUNT] = [
        Self::Hood,
        Self::Trunk,
        Self::FrontLeftDoor,
        Self::FrontRightDoor,
        Self::FrontBumper,
        Self::RearBumper,
        Self::WheelFL,
        Self::WheelFR,
        Self::WheelRL,
        Self::WheelRR,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn is_wheel(self) -> bool {
        matches!(
            self,
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR
        )
    }

    /// Primary crush zone driving this part's latch failure.
    #[must_use]
    pub const fn primary_zone(self) -> usize {
        match self {
            Self::Hood | Self::FrontBumper => 1,
            Self::Trunk | Self::RearBumper => 5,
            Self::FrontLeftDoor => 7,
            Self::FrontRightDoor => 3,
            Self::WheelFL => 0,
            Self::WheelFR => 2,
            Self::WheelRL => 6,
            Self::WheelRR => 4,
        }
    }

    /// Normalized crush threshold at which this part shears off completely.
    #[must_use]
    pub const fn detach_threshold(self) -> f32 {
        match self {
            Self::FrontBumper | Self::RearBumper => 0.30,
            Self::Hood | Self::Trunk => 0.45,
            Self::FrontLeftDoor | Self::FrontRightDoor => 0.56,
            Self::WheelFL | Self::WheelFR | Self::WheelRL | Self::WheelRR => 0.74,
        }
    }
}

/// Structural attachment state of a detachable vehicle panel or wheel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartAttachmentState {
    #[default]
    Intact,
    Bent,
    Detached,
}

/// Windshield fracture state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindshieldState {
    #[default]
    Intact,
    Cracked,
    Shattered,
}

/// Detached flying & bouncing vehicle part simulated with 3D gravity, spin, and ground bounce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebrisPiece {
    pub part: DetachablePartKind,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub rotation_euler: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub half_extents: [f32; 3],
    pub color: [f32; 4],
    pub bounce_count: u32,
    pub age_s: f32,
    pub grounded: bool,
}

/// Live 8-zone chassis crumple and detachable-part demolition state.
#[derive(Clone, Debug, PartialEq)]
pub struct ChassisDamageState {
    /// Monotonic normalized crush depth `[0.0..=1.0]` for the 8 perimeter zones.
    pub crush_zones: [f32; CRUSH_ZONE_COUNT],
    /// Attachment state for all 10 detachable parts.
    pub part_states: [PartAttachmentState; DETACHABLE_PART_COUNT],
    /// Windshield fracture progression.
    pub windshield: WindshieldState,
    /// Maximum crush across front zones `[0, 1, 2]`.
    pub front_crush_peak: f32,
    /// True when `front_crush_peak > 0.65`, emitting continuous engine smoke.
    pub engine_smoke_active: bool,
    /// True when `front_crush_peak > 0.80`, emitting continuous engine fire.
    pub engine_fire_active: bool,
    /// Cumulative count of recorded collisions.
    pub total_impacts: u32,
    /// Impulse magnitude (N·s) of the most recent collision.
    pub last_impact_impulse_ns: f32,
}

impl Default for ChassisDamageState {
    fn default() -> Self {
        Self {
            crush_zones: [0.0; CRUSH_ZONE_COUNT],
            part_states: [PartAttachmentState::Intact; DETACHABLE_PART_COUNT],
            windshield: WindshieldState::Intact,
            front_crush_peak: 0.0,
            engine_smoke_active: false,
            engine_fire_active: false,
            total_impacts: 0,
            last_impact_impulse_ns: 0.0,
        }
    }
}

impl ChassisDamageState {
    /// Number of wheels currently attached (`0..=4`).
    #[must_use]
    pub fn attached_wheel_count(&self) -> usize {
        [
            DetachablePartKind::WheelFL,
            DetachablePartKind::WheelFR,
            DetachablePartKind::WheelRL,
            DetachablePartKind::WheelRR,
        ]
        .iter()
        .filter(|&&p| self.part_states[p.index()] != PartAttachmentState::Detached)
        .count()
    }

    /// Returns `true` if the specified part has detached from the vehicle.
    #[must_use]
    pub fn is_part_detached(&self, part: DetachablePartKind) -> bool {
        self.part_states[part.index()] == PartAttachmentState::Detached
    }
}

// ============================================================================
// 5. Live 3D GPU Render Data & VFX Events
// ============================================================================

/// Interleaved 3D vertex ready for GPU upload in `foreplay-player`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleRenderVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
}

/// Particle / VFX event categories emitted by the live vehicle simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VehicleVfxKind {
    TireSmoke,
    HubSpark,
    NitrousFlame,
    EngineSmoke,
    EngineFire,
    GlassShatter,
    ImpactSparks,
}

/// World-space particle/VFX emitter event consumed by `fernbank_vfx_pass`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleVfxEvent {
    pub kind: VehicleVfxKind,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub color: [f32; 4],
    pub radius_m: f32,
    pub lifetime_s: f32,
    pub intensity: f32,
}

/// Complete per-frame 3D triangle mesh and VFX payload exported by [`FernbankVehicleMode::build_live_vehicle_render_data`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveVehicleRenderData {
    /// World-space deformed chassis & attached-panel triangles (vertices physically pushed inward by crush zones).
    pub chassis_vertices: Vec<VehicleRenderVertex>,
    pub chassis_indices: Vec<u32>,
    /// World-space rotating & steering 3D wheel cylinders (detached wheels omitted).
    pub wheel_vertices: Vec<VehicleRenderVertex>,
    pub wheel_indices: Vec<u32>,
    /// World-space tumbling detached debris part meshes.
    pub debris_vertices: Vec<VehicleRenderVertex>,
    pub debris_indices: Vec<u32>,
    /// Concrete crash barriers, stunt launch ramp, and highway road apron meshes.
    pub world_prop_vertices: Vec<VehicleRenderVertex>,
    pub world_prop_indices: Vec<u32>,
    /// Live tire-smoke, hub-spark, nitrous-flame, engine-smoke/fire, and collision VFX events.
    pub vfx_events: Vec<VehicleVfxEvent>,
}

/// Speed-reactive chase camera pose with crash trauma shake.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseCameraPose {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub fov_deg: f32,
    pub trauma: f32,
}

// ============================================================================
// 6. FernbankVehicleMode — Full 120 Hz Driving & Demolition Simulation
// ============================================================================

/// Live CitySample-style Fernbank driving & vehicle demolition world mode.
#[derive(Clone, Debug)]
pub struct FernbankVehicleMode {
    pub track: CitySampleHighwayTrack,
    pub archetype: VehicleArchetype,
    pub occupied: bool,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub yaw_rad: f32,
    pub yaw_rate_rad_s: f32,
    pub pitch_rad: f32,
    pub pitch_rate_rad_s: f32,
    pub roll_rad: f32,
    pub roll_rate_rad_s: f32,
    pub airborne: bool,
    pub airborne_time_s: f32,
    pub max_airborne_time_s: f32,
    pub drift_angle_rad: f32,
    pub is_drifting: bool,
    pub limp_mode_active: bool,
    pub camera_trauma: f32,
    pub drivetrain: DrivetrainState,
    pub wheels: [WheelState; 4],
    pub damage: ChassisDamageState,
    pub debris: Vec<DebrisPiece>,
    pub sim_time_s: f32,
    pub tick_count: u64,
    pub external_wheel_ground_y: Option<[f32; 4]>,
    pub external_center_ground_y: Option<f32>,
    pub external_surface: Option<DistrictSurface>,
    pub external_offroad: bool,
    time_accumulator_s: f32,
    transient_vfx: Vec<VehicleVfxEvent>,
}

impl Default for FernbankVehicleMode {
    fn default() -> Self {
        Self::new(VehicleArchetype::ApexGT)
    }
}

impl FernbankVehicleMode {
    /// Creates a new vehicle district mode spawned on the `CitySampleHighway` straightaway.
    #[must_use]
    pub fn new(archetype: VehicleArchetype) -> Self {
        let track = CitySampleHighwayTrack::default();
        let spec = archetype.spec();
        let spawn_pos = [
            track.origin[0],
            track.origin[1] + spec.ride_height_m(),
            track.origin[2],
        ];
        let wheels = Self::initial_wheels(spawn_pos, 0.0, 0.0, 0.0, &spec);
        Self {
            track,
            archetype,
            occupied: false,
            position: spawn_pos,
            velocity: [0.0, 0.0, 0.0],
            yaw_rad: 0.0,
            yaw_rate_rad_s: 0.0,
            pitch_rad: 0.0,
            pitch_rate_rad_s: 0.0,
            roll_rad: 0.0,
            roll_rate_rad_s: 0.0,
            airborne: false,
            airborne_time_s: 0.0,
            max_airborne_time_s: 0.0,
            drift_angle_rad: 0.0,
            is_drifting: false,
            limp_mode_active: false,
            camera_trauma: 0.0,
            drivetrain: DrivetrainState::default(),
            wheels,
            damage: ChassisDamageState::default(),
            debris: Vec::new(),
            sim_time_s: 0.0,
            tick_count: 0,
            external_wheel_ground_y: None,
            external_center_ground_y: None,
            external_surface: None,
            external_offroad: false,
            time_accumulator_s: 0.0,
            transient_vfx: Vec::new(),
        }
    }

    /// World-space forward unit vector along the vehicle's front bumper.
    #[must_use]
    pub fn forward_vec(&self) -> [f32; 3] {
        Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad, self.roll_rad).forward
    }

    /// World-space right unit vector (`forward × up`).
    #[must_use]
    pub fn right_vec(&self) -> [f32; 3] {
        Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad, self.roll_rad).right
    }

    /// World-space `[x, z]` coordinates of the 4 wheel ground contact probes `[FL, FR, RL, RR]`.
    #[must_use]
    pub fn wheel_ground_probe_xz(&self) -> [[f32; 2]; 4] {
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        let offsets = [
            [-spec.track_half_x, 0.0, spec.wheelbase_half_z],
            [spec.track_half_x, 0.0, spec.wheelbase_half_z],
            [-spec.track_half_x, 0.0, -spec.wheelbase_half_z],
            [spec.track_half_x, 0.0, -spec.wheelbase_half_z],
        ];
        offsets.map(|off| {
            let wp = basis.local_point_to_world(self.position, off);
            [wp[0], wp[2]]
        })
    }

    /// World-space 8 perimeter collision probes (FL, FC, FR, SR, RR, RC, RL, SL).
    #[must_use]
    pub fn chassis_collision_probes(&self) -> [[f32; 3]; 8] {
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        let hx = spec.half_extents[0];
        let hz = spec.half_extents[2];
        let local = [
            [-hx, 0.0, hz],
            [0.0, 0.0, hz],
            [hx, 0.0, hz],
            [hx, 0.0, 0.0],
            [hx, 0.0, -hz],
            [0.0, 0.0, -hz],
            [-hx, 0.0, -hz],
            [-hx, 0.0, 0.0],
        ];
        local.map(|off| basis.local_point_to_world(self.position, off))
    }

    /// Supplies external 4-wheel world terrain heights `[FL, FR, RL, RR]`, center height,
    /// surface friction class, and off-road flag for the next simulation ticks.
    pub fn set_external_ground_samples(
        &mut self,
        wheel_ground_y: [f32; 4],
        center_ground_y: f32,
        surface: DistrictSurface,
        offroad: bool,
    ) {
        if wheel_ground_y.iter().all(|y| y.is_finite()) && center_ground_y.is_finite() {
            self.external_wheel_ground_y = Some(wheel_ground_y);
            self.external_center_ground_y = Some(center_ground_y);
            self.external_surface = Some(surface);
            self.external_offroad = offroad;
        }
    }

    /// Clears external terrain overrides so the vehicle falls back to `CitySampleHighwayTrack`.
    pub fn clear_external_ground_samples(&mut self) {
        self.external_wheel_ground_y = None;
        self.external_center_ground_y = None;
        self.external_surface = None;
        self.external_offroad = false;
    }

    /// Steps one `120 Hz` tick using supplied 4-wheel terrain heights `[FL, FR, RL, RR]`.
    pub fn step_fixed_120hz_with_terrain(
        &mut self,
        raw_input: VehicleControlInput,
        wheel_ground_y: [f32; 4],
        center_ground_y: f32,
        surface: DistrictSurface,
        offroad: bool,
    ) {
        self.set_external_ground_samples(wheel_ground_y, center_ground_y, surface, offroad);
        self.step_fixed_120hz(raw_input);
    }

    fn initial_wheels(
        pos: [f32; 3],
        yaw: f32,
        pitch: f32,
        roll: f32,
        spec: &VehicleArchetypeSpec,
    ) -> [WheelState; 4] {
        let basis = Basis3::from_yaw_pitch_roll(yaw, pitch, roll);
        let y_off = -(spec.ride_height_m() - spec.wheel_radius_m);
        let offsets = [
            [-spec.track_half_x, y_off, spec.wheelbase_half_z],
            [spec.track_half_x, y_off, spec.wheelbase_half_z],
            [-spec.track_half_x, y_off, -spec.wheelbase_half_z],
            [spec.track_half_x, y_off, -spec.wheelbase_half_z],
        ];
        [
            WheelState::new(
                WheelCorner::FrontLeft,
                basis.local_point_to_world(pos, offsets[0]),
            ),
            WheelState::new(
                WheelCorner::FrontRight,
                basis.local_point_to_world(pos, offsets[1]),
            ),
            WheelState::new(
                WheelCorner::RearLeft,
                basis.local_point_to_world(pos, offsets[2]),
            ),
            WheelState::new(
                WheelCorner::RearRight,
                basis.local_point_to_world(pos, offsets[3]),
            ),
        ]
    }

    /// Enters the active vehicle so driving controls and chase camera engage.
    pub fn enter_vehicle(&mut self) {
        self.occupied = true;
    }

    /// Exits the active vehicle and returns a safe driver-side world position for the player character.
    pub fn exit_vehicle(&mut self) -> [f32; 3] {
        self.occupied = false;
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        let dismount_local = [-(spec.half_extents[0] + 1.35), 0.0, 0.0];
        let mut world = basis.local_point_to_world(self.position, dismount_local);
        let ground_y = self
            .external_center_ground_y
            .unwrap_or_else(|| self.track.sample_ground(world[0], world[2]).0);
        world[1] = ground_y;
        world
    }

    /// Cycles to the next [`VehicleArchetype`] and repairs/resets the vehicle at the current spot.
    pub fn cycle_archetype(&mut self) -> VehicleArchetype {
        self.archetype = self.archetype.next();
        self.repair_in_place();
        self.archetype
    }

    /// Switches directly to a specific [`VehicleArchetype`] and repairs/resets at the highway origin.
    pub fn set_archetype(&mut self, archetype: VehicleArchetype) {
        self.archetype = archetype;
        self.repair_and_reset();
    }

    /// Repairs all crush zones, reattaches all 10 parts, clears debris, and resets onto the highway start line.
    pub fn repair_and_reset(&mut self) {
        let spec = self.archetype.spec();
        self.position = [
            self.track.origin[0],
            self.track.origin[1] + spec.ride_height_m(),
            self.track.origin[2],
        ];
        self.velocity = [0.0, 0.0, 0.0];
        self.yaw_rad = 0.0;
        self.yaw_rate_rad_s = 0.0;
        self.pitch_rad = 0.0;
        self.pitch_rate_rad_s = 0.0;
        self.roll_rad = 0.0;
        self.roll_rate_rad_s = 0.0;
        self.airborne = false;
        self.airborne_time_s = 0.0;
        self.max_airborne_time_s = 0.0;
        self.drift_angle_rad = 0.0;
        self.is_drifting = false;
        self.limp_mode_active = false;
        self.camera_trauma = 0.0;
        self.drivetrain = DrivetrainState::default();
        self.damage = ChassisDamageState::default();
        self.debris.clear();
        self.transient_vfx.clear();
        self.clear_external_ground_samples();
        self.wheels = Self::initial_wheels(self.position, 0.0, 0.0, 0.0, &spec);
    }

    fn repair_in_place(&mut self) {
        let spec = self.archetype.spec();
        let (ground_y, _, _) = self.track.sample_ground(self.position[0], self.position[2]);
        self.position[1] = ground_y + spec.ride_height_m();
        self.velocity = [0.0, 0.0, 0.0];
        self.yaw_rate_rad_s = 0.0;
        self.pitch_rad = 0.0;
        self.pitch_rate_rad_s = 0.0;
        self.roll_rad = 0.0;
        self.roll_rate_rad_s = 0.0;
        self.airborne = false;
        self.airborne_time_s = 0.0;
        self.drift_angle_rad = 0.0;
        self.is_drifting = false;
        self.limp_mode_active = false;
        self.camera_trauma = 0.0;
        self.drivetrain = DrivetrainState::default();
        self.damage = ChassisDamageState::default();
        self.debris.clear();
        self.transient_vfx.clear();
        self.wheels = Self::initial_wheels(self.position, self.yaw_rad, 0.0, 0.0, &spec);
    }

    /// Advances the simulation by `dt_s` using fixed `120 Hz` substeps.
    pub fn step(&mut self, input: VehicleControlInput, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let clamped_dt = dt_s.min(0.10);
        self.time_accumulator_s += clamped_dt;
        while self.time_accumulator_s >= VEHICLE_FIXED_DT {
            self.step_fixed_120hz(input);
            self.time_accumulator_s -= VEHICLE_FIXED_DT;
        }
    }

    /// Advances the simulation by exactly one `120 Hz` tick (`1.0 / 120.0` seconds).
    pub fn step_fixed_120hz(&mut self, raw_input: VehicleControlInput) {
        let dt = VEHICLE_FIXED_DT;
        let spec = self.archetype.spec();
        self.tick_count = self.tick_count.wrapping_add(1);
        self.sim_time_s += dt;
        self.transient_vfx.clear();

        // Decay camera trauma smoothly.
        self.camera_trauma = (self.camera_trauma - dt * 1.15).max(0.0);

        let input = if self.occupied {
            VehicleControlInput {
                throttle: raw_input.throttle.clamp(0.0, 1.0),
                brake_reverse: raw_input.brake_reverse.clamp(0.0, 1.0),
                steer: raw_input.steer.clamp(-1.0, 1.0),
                handbrake: raw_input.handbrake,
                nitrous: raw_input.nitrous,
            }
        } else {
            VehicleControlInput {
                throttle: 0.0,
                brake_reverse: 0.35,
                steer: 0.0,
                handbrake: true,
                nitrous: false,
            }
        };

        // Sync wheel attachment flags from damage state.
        for (i, corner) in WheelCorner::ALL.iter().enumerate() {
            self.wheels[i].attached = !self.damage.is_part_detached(corner.part_kind());
        }
        let attached_wheels = self.damage.attached_wheel_count();
        self.limp_mode_active = attached_wheels < 4;

        let basis_yaw = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        let local_vel = basis_yaw.world_dir_to_local(self.velocity);
        let vx = local_vel[0]; // lateral (+right)
        let vz = local_vel[2]; // longitudinal (+forward)

        // Sample ground under all 4 wheels and chassis center (external world terrain + stunt ramp).
        let wheel_xz = self.wheel_ground_probe_xz();
        let (track_center_y, track_center_n, track_surface) =
            self.track.sample_ground(self.position[0], self.position[2]);
        let wheel_ground_y: [f32; 4] = if let Some(ext_w) = self.external_wheel_ground_y {
            [0, 1, 2, 3].map(|i| {
                let ramp_y = self
                    .track
                    .stunt_ramp
                    .sample_height_and_normal(wheel_xz[i][0], wheel_xz[i][1])
                    .map(|(ry, _)| ry);
                ramp_y.map_or(ext_w[i], |ry| ry.max(ext_w[i]))
            })
        } else {
            wheel_xz.map(|[wx, wz]| self.track.sample_ground(wx, wz).0)
        };
        let avg_wheel_ground_y =
            0.25 * (wheel_ground_y[0] + wheel_ground_y[1] + wheel_ground_y[2] + wheel_ground_y[3]);
        let (ground_y, surface) = if let Some(ext_c) = self.external_center_ground_y {
            let ramp_c = self
                .track
                .stunt_ramp
                .sample_height_and_normal(self.position[0], self.position[2]);
            if let Some((ry, _)) = ramp_c {
                if ry >= ext_c - 0.05 {
                    (ry.max(avg_wheel_ground_y), DistrictSurface::RampSteel)
                } else {
                    (
                        avg_wheel_ground_y,
                        self.external_surface.unwrap_or(track_surface),
                    )
                }
            } else {
                let blended = 0.5 * (ext_c + avg_wheel_ground_y);
                (blended, self.external_surface.unwrap_or(track_surface))
            }
        } else {
            (
                if track_surface == DistrictSurface::RampSteel {
                    track_center_y
                } else {
                    0.5 * (track_center_y + avg_wheel_ground_y)
                },
                track_surface,
            )
        };

        let front_y = 0.5 * (wheel_ground_y[0] + wheel_ground_y[1]);
        let rear_y = 0.5 * (wheel_ground_y[2] + wheel_ground_y[3]);
        let left_y = 0.5 * (wheel_ground_y[0] + wheel_ground_y[2]);
        let right_y = 0.5 * (wheel_ground_y[1] + wheel_ground_y[3]);
        let wheel_slope_pitch = ((front_y - rear_y) / (2.0 * spec.wheelbase_half_z.max(0.2)))
            .atan()
            .clamp(-0.62, 0.62);
        let wheel_slope_roll = ((left_y - right_y) / (2.0 * spec.track_half_x.max(0.2)))
            .atan()
            .clamp(-0.52, 0.52);

        let target_ride_y = ground_y + spec.ride_height_m();
        let height_above_target = self.position[1] - target_ride_y;

        // Check if currently grounded or airborne (crests launch cleanly when ground drops beneath wheels).
        let was_airborne = self.airborne;
        let crest_launch = !was_airborne && self.velocity[1] > 1.25 && height_above_target > 0.14;
        let grounded_now = !crest_launch && height_above_target <= 0.24 && self.velocity[1] <= 3.5;

        // Detect stunt ramp launch lip: if moving fast up the ramp and reaching the lip, launch upward!
        let on_ramp = surface == DistrictSurface::RampSteel;
        if on_ramp && grounded_now && vz > 8.0 {
            let dz = self.position[2] - self.track.stunt_ramp.entry_center[2];
            let ramp_pitch = self.track.stunt_ramp.lip_pitch_rad();
            let desired_vy = vz * ramp_pitch.tan() * 0.96;
            if self.velocity[1] < desired_vy {
                self.velocity[1] = lerp(self.velocity[1], desired_vy, 0.35);
            }
            // Pitch nose to match ramp angle.
            self.pitch_rad = lerp(self.pitch_rad, ramp_pitch * 0.92, 0.28);
            // If cresting the lip (last 1.8m of ramp), kick clean ballistic launch.
            if dz >= self.track.stunt_ramp.length_m - 1.8 {
                let launch_vy = (vz * ramp_pitch.sin() * 1.18).max(4.5);
                if self.velocity[1] < launch_vy {
                    self.velocity[1] = launch_vy;
                }
                self.airborne = true;
            } else {
                self.airborne = false;
            }
        } else {
            self.airborne = !grounded_now;
        }

        // Update airborne timer and detect hard landing impact.
        if self.airborne {
            self.airborne_time_s += dt;
            if self.airborne_time_s > self.max_airborne_time_s {
                self.max_airborne_time_s = self.airborne_time_s;
            }
        } else {
            if was_airborne && self.velocity[1] < -6.8 {
                let impact_speed = -self.velocity[1];
                let landing_impulse = spec.mass_kg * (impact_speed - 5.5).max(0.0) * 0.95;
                if landing_impulse > 2_500.0 {
                    let hit_local = if self.pitch_rad < -0.04 {
                        [0.0, -spec.half_extents[1], spec.half_extents[2] * 0.85]
                    } else if self.pitch_rad > 0.08 {
                        [0.0, -spec.half_extents[1], -spec.half_extents[2] * 0.85]
                    } else {
                        [0.0, -spec.half_extents[1], spec.half_extents[2] * 0.5]
                    };
                    let hit_world = basis_yaw.local_point_to_world(self.position, hit_local);
                    self.apply_impact_impulse(hit_world, [0.0, 1.0, 0.0], landing_impulse);
                }
            }
            self.airborne_time_s = 0.0;
        }

        // Nitrous charge & activation.
        let want_nitrous =
            input.nitrous && input.throttle > 0.1 && self.drivetrain.nitrous_charge > 0.02;
        self.drivetrain.nitrous_active = want_nitrous;
        if want_nitrous {
            self.drivetrain.nitrous_charge = (self.drivetrain.nitrous_charge - dt * 0.28).max(0.0);
        } else {
            let drift_bonus = if self.is_drifting { 0.14 } else { 0.05 };
            self.drivetrain.nitrous_charge =
                (self.drivetrain.nitrous_charge + dt * drift_bonus).min(1.0);
        }

        // Engine health scaling from front crush.
        self.drivetrain.engine_health =
            (1.0 - self.damage.front_crush_peak * 0.58).clamp(0.32, 1.0);

        // Speed-sensitive steering angle (keeps ample authority at high speeds too).
        let speed_abs = vz.abs();
        let speed_steer_damp = 1.0 / (1.0 + (speed_abs / 42.0).powi(2));
        let steer_angle = input.steer * spec.max_steer_rad * (0.42 + 0.58 * speed_steer_damp);

        // Compute longitudinal, lateral, and yaw forces when grounded.
        let mut long_force = 0.0_f32;
        let mut lat_force = 0.0_f32;
        let mut yaw_torque = 0.0_f32;
        let yaw_inertia =
            (spec.mass_kg * (spec.half_extents[0].powi(2) + spec.half_extents[2].powi(2)) * 0.30)
                .max(100.0);

        if !self.airborne {
            // Vertical suspension spring-damper + terrain slope vertical momentum.
            if !on_ramp {
                let slope_vy = vz * wheel_slope_pitch.tan();
                let spring_err = target_ride_y - self.position[1];
                let ay =
                    (spring_err * 95.0 + (slope_vy - self.velocity[1]) * 14.0).clamp(-35.0, 45.0);
                self.velocity[1] += ay * dt;
            } else {
                // Smoothly follow ramp slope while on the ramp.
                if self.position[1] < target_ride_y {
                    self.position[1] = target_ride_y;
                }
            }

            // Gravitational grade component on sloped terrain.
            long_force -= spec.mass_kg * GRAVITY_MPS2 * wheel_slope_pitch.sin();
            lat_force += spec.mass_kg * GRAVITY_MPS2 * wheel_slope_roll.sin();

            let surface_mu = surface.friction_multiplier();
            let wheel_fraction = (attached_wheels as f32 / 4.0).max(0.18);
            let peak_mu = spec.tire_grip * surface_mu * wheel_fraction;

            // Drivetrain propulsion / braking / reverse.
            let nitrous_mult = if self.drivetrain.nitrous_active {
                spec.nitrous_force_mult
            } else {
                1.0
            };
            let max_speed = spec.top_speed_mps
                * (if self.drivetrain.nitrous_active {
                    1.14
                } else {
                    1.0
                })
                * self.drivetrain.engine_health.sqrt()
                * (if self.limp_mode_active { 0.72 } else { 1.0 });

            // Speed-curve torque falloff approaching top speed.
            let speed_ratio = (vz / max_speed.max(1.0)).clamp(0.0, 1.25);
            let torque_curve = (1.08 - 0.72 * speed_ratio * speed_ratio).clamp(0.12, 1.10);

            if input.throttle > 0.01 {
                if vz < -1.0 {
                    // Braking from reverse.
                    long_force += spec.brake_force_n * input.throttle;
                } else {
                    long_force += spec.peak_drive_force_n
                        * input.throttle
                        * torque_curve
                        * nitrous_mult
                        * self.drivetrain.engine_health
                        * wheel_fraction;
                }
            }

            if input.brake_reverse > 0.01 {
                if vz > 1.2 {
                    long_force -= spec.brake_force_n * input.brake_reverse;
                } else if vz > -18.0 {
                    // Reverse gear.
                    long_force -=
                        spec.peak_drive_force_n * 0.52 * input.brake_reverse * wheel_fraction;
                }
            }

            if input.handbrake {
                let hb_drag = spec.brake_force_n * 0.58 * vz.signum();
                if vz.abs() > 0.3 {
                    long_force -= hb_drag;
                } else {
                    long_force -= vz * spec.mass_kg * 12.0;
                }
            }

            // Pacejka-style lateral slip forces for front and rear axles.
            let front_attached =
                usize::from(self.wheels[0].attached) + usize::from(self.wheels[1].attached);
            let rear_attached =
                usize::from(self.wheels[2].attached) + usize::from(self.wheels[3].attached);

            let vz_eff = vz.abs().max(2.0);
            let front_lat_v = vx + self.yaw_rate_rad_s * spec.wheelbase_half_z;
            let rear_lat_v = vx - self.yaw_rate_rad_s * spec.wheelbase_half_z;

            let steer_sign = if vz >= -0.2 { 1.0 } else { -1.0 };
            let alpha_f = (front_lat_v / vz_eff).atan() - steer_angle * steer_sign;
            let alpha_r = (rear_lat_v / vz_eff).atan();

            let normal_load_axle = spec.mass_kg * GRAVITY_MPS2 * 0.5;
            let pacejka = |alpha: f32, mu: f32| -> f32 {
                let b = 8.5_f32;
                let c = 1.35_f32;
                let e = -0.35_f32;
                let ba = b * alpha;
                -mu * normal_load_axle * (c * (ba - e * (ba - ba.atan())).atan()).sin()
            };

            let front_mu = peak_mu * 1.15 * (front_attached as f32 * 0.5).max(0.12);
            let rear_drift_scale = if input.handbrake {
                spec.drift_grip_scale
            } else {
                1.0
            };
            let rear_mu = peak_mu * rear_drift_scale * (rear_attached as f32 * 0.5).max(0.12);

            let fy_front = pacejka(alpha_f, front_mu);
            let fy_rear = pacejka(alpha_r, rear_mu);

            // Fade lateral tire forces cleanly to zero at crawl speed to prevent oscillation.
            let low_speed_blend = (v3_len([vx, 0.0, vz]) / 0.8).clamp(0.0, 1.0);
            lat_force += (fy_front + fy_rear) * low_speed_blend;
            yaw_torque = (fy_front * spec.wheelbase_half_z - fy_rear * spec.wheelbase_half_z)
                * low_speed_blend;

            // Crisp speed-adaptive yaw steering & counter-steer assist when turning.
            if input.steer.abs() > 0.02 && !input.handbrake && speed_abs > 0.6 {
                let desired_yr = input.steer * steer_sign * (1.28 / (1.0 + speed_abs / 38.0));
                yaw_torque += (desired_yr - self.yaw_rate_rad_s) * yaw_inertia * 3.8;
            }

            // Handbrake drift initiation yaw kick when steering at speed.
            if input.handbrake && vz > 6.0 && input.steer.abs() > 0.05 {
                yaw_torque += input.steer * spec.mass_kg * 3.8 * (vz / 18.0).clamp(0.4, 1.5);
            }

            // 3-wheel spark-drag limp physics: missing wheels pull yaw and add scraping drag!
            if self.limp_mode_active {
                let left_missing =
                    usize::from(!self.wheels[0].attached) + usize::from(!self.wheels[2].attached);
                let right_missing =
                    usize::from(!self.wheels[1].attached) + usize::from(!self.wheels[3].attached);
                let asym = (right_missing as f32) - (left_missing as f32);
                if vz.abs() > 0.5 {
                    long_force -= vz.signum() * (4 - attached_wheels) as f32 * 2_400.0;
                    yaw_torque += asym * vz.abs().min(30.0) * 420.0;
                }
            }

            // Aerodynamic drag & rolling resistance.
            let aero_drag = 0.42 * vz * vz.abs();
            let rolling_drag = 140.0 * vz.signum() * (vz.abs().min(1.0));
            long_force -= aero_drag + rolling_drag;

            // Update drift state telemetry.
            let slip_rad = if vz.abs() > 3.0 {
                (vx / vz.abs()).atan().abs()
            } else {
                0.0
            };
            self.drift_angle_rad = slip_rad;
            self.is_drifting =
                vz > 6.5 && (slip_rad > 0.16 || (input.handbrake && input.steer.abs() > 0.15));

            // Update per-wheel telemetry & spin.
            for (i, w) in self.wheels.iter_mut().enumerate() {
                w.grounded = w.attached;
                w.steer_angle_rad = if w.corner.is_front() {
                    steer_angle
                } else {
                    0.0
                };
                let wheel_slip_angle = if w.corner.is_front() {
                    alpha_f
                } else {
                    alpha_r
                };
                w.slip_angle_rad = wheel_slip_angle;

                if w.attached {
                    let wheel_lock = input.handbrake && !w.corner.is_front();
                    let spin_rate = if wheel_lock {
                        0.0
                    } else {
                        let drive_spin = if input.throttle > 0.5 && vz.abs() < 12.0 {
                            1.35
                        } else {
                            1.0
                        };
                        (vz / spec.wheel_radius_m) * drive_spin
                    };
                    w.spin_angle_rad = (w.spin_angle_rad + spin_rate * dt).rem_euclid(TAU);
                    w.slip_ratio = if wheel_lock && vz.abs() > 2.0 {
                        -1.0
                    } else {
                        (input.throttle * 0.45 * (1.0 - speed_ratio.min(1.0))).clamp(-1.0, 1.0)
                    };
                    let smoke = if wheel_lock && vz.abs() > 4.0 {
                        (vz.abs() / 22.0).clamp(0.35, 1.0)
                    } else if wheel_slip_angle.abs() > 0.18 && vz.abs() > 6.0 {
                        ((wheel_slip_angle.abs() - 0.16) * 2.4).clamp(0.0, 1.0)
                    } else if input.throttle > 0.85 && vz.abs() < 8.0 && !w.corner.is_front() {
                        0.45
                    } else {
                        0.0
                    };
                    w.tire_smoke_intensity = smoke;
                    w.hub_spark_intensity = 0.0;
                    w.compression =
                        (0.38 + (target_ride_y - self.position[1]) * 1.6).clamp(0.05, 0.95);
                } else {
                    w.slip_ratio = 0.0;
                    w.tire_smoke_intensity = 0.0;
                    w.hub_spark_intensity = if vz.abs() > 1.5 {
                        (vz.abs() / 18.0).clamp(0.25, 1.0)
                    } else {
                        0.0
                    };
                    w.compression = 0.0;
                }
                let _ = i;
            }
        } else {
            // Airborne ballistic flight.
            self.velocity[1] -= GRAVITY_MPS2 * dt;
            // Subtle aerodynamic drag in air.
            self.velocity[0] *= 1.0 - 0.08 * dt;
            self.velocity[2] *= 1.0 - 0.08 * dt;
            self.is_drifting = false;
            self.drift_angle_rad = 0.0;

            for w in &mut self.wheels {
                w.grounded = false;
                w.compression = lerp(w.compression, 0.05, 0.2);
                w.steer_angle_rad = if w.corner.is_front() {
                    steer_angle
                } else {
                    0.0
                };
                w.tire_smoke_intensity = 0.0;
                w.hub_spark_intensity = 0.0;
                if w.attached {
                    w.spin_angle_rad =
                        (w.spin_angle_rad + (vz / spec.wheel_radius_m) * 0.85 * dt).rem_euclid(TAU);
                }
            }
        }

        // Integrate horizontal velocity in world space.
        let local_ax = lat_force / spec.mass_kg;
        let local_az = long_force / spec.mass_kg;
        let world_accel_xz = basis_yaw.local_dir_to_world([local_ax, 0.0, local_az]);
        self.velocity[0] += world_accel_xz[0] * dt;
        self.velocity[2] += world_accel_xz[2] * dt;

        // Damp tiny crawl drift when stopped.
        if !self.airborne
            && input.throttle < 0.01
            && input.brake_reverse < 0.01
            && v3_len([self.velocity[0], 0.0, self.velocity[2]]) < 0.15
        {
            self.velocity[0] *= 0.85;
            self.velocity[2] *= 0.85;
        }

        // Integrate yaw rate and heading with natural frame-rate-independent yaw damping.
        let yaw_accel = yaw_torque / yaw_inertia;
        self.yaw_rate_rad_s += yaw_accel * dt;
        let yaw_damp_rate = if self.airborne {
            0.8
        } else if input.steer.abs() <= 0.05 && !input.handbrake {
            3.2
        } else if input.handbrake {
            0.6
        } else {
            1.2
        };
        self.yaw_rate_rad_s *= (-yaw_damp_rate * dt).exp();
        self.yaw_rate_rad_s = self.yaw_rate_rad_s.clamp(-3.2, 3.2);
        self.yaw_rad = (self.yaw_rad + self.yaw_rate_rad_s * dt).rem_euclid(TAU);

        // Weight-transfer & 4-wheel terrain slope pitch & roll (plus limp-mode missing-wheel sag).
        let limp_roll_bias = {
            let l = usize::from(!self.wheels[0].attached) + usize::from(!self.wheels[2].attached);
            let r = usize::from(!self.wheels[1].attached) + usize::from(!self.wheels[3].attached);
            ((r as f32) - (l as f32)) * 0.09
        };
        let limp_pitch_bias = {
            let f = usize::from(!self.wheels[0].attached) + usize::from(!self.wheels[1].attached);
            let b = usize::from(!self.wheels[2].attached) + usize::from(!self.wheels[3].attached);
            ((b as f32) - (f as f32)) * 0.07
        };

        if !self.airborne {
            let slope_pitch = if on_ramp {
                self.track.stunt_ramp.lip_pitch_rad() * 0.85
            } else if self.external_wheel_ground_y.is_some() {
                wheel_slope_pitch
            } else {
                (-v3_dot(track_center_n, basis_yaw.forward))
                    .clamp(-0.98, 0.98)
                    .asin()
            };
            let slope_roll = if self.external_wheel_ground_y.is_some() {
                wheel_slope_roll
            } else {
                v3_dot(track_center_n, basis_yaw.right)
                    .clamp(-0.98, 0.98)
                    .asin()
            };
            let target_pitch =
                (slope_pitch + (local_az / 95.0).clamp(-0.08, 0.09) + limp_pitch_bias)
                    .clamp(-0.55, 0.58);
            let target_roll = (slope_roll + (-local_ax / 68.0).clamp(-0.14, 0.14) + limp_roll_bias)
                .clamp(-0.48, 0.48);
            self.pitch_rad = lerp(self.pitch_rad, target_pitch, 0.18);
            self.roll_rad = lerp(self.roll_rad, target_roll, 0.18);
        } else {
            // Subtle nose-down gravity pitch during airborne flight.
            self.pitch_rad = (self.pitch_rad - 0.16 * dt).clamp(-0.48, 0.55);
            self.roll_rad = lerp(self.roll_rad, 0.0, 0.04);
        }

        // Advance world position.
        self.position[0] += self.velocity[0] * dt;
        self.position[1] += self.velocity[1] * dt;
        self.position[2] += self.velocity[2] * dt;

        // Ground floor clamp so chassis never sinks below terrain/pavement/ramp.
        let post_ground_y = if let Some(ext_c) = self.external_center_ground_y {
            let ramp_c = self
                .track
                .stunt_ramp
                .sample_height_and_normal(self.position[0], self.position[2])
                .map(|(ry, _)| ry);
            ramp_c.map_or(ext_c, |ry| ry.max(ext_c))
        } else {
            self.track
                .sample_ground(self.position[0], self.position[2])
                .0
        };
        let min_y = post_ground_y
            + spec.half_extents[1] * 0.72
            + if self.limp_mode_active {
                0.05
            } else {
                spec.wheel_radius_m * 0.55
            };
        if self.position[1] < min_y {
            self.position[1] = min_y;
            if self.velocity[1] < 0.0 {
                self.velocity[1] = 0.0;
            }
        }

        // Resolve collisions against the 2 concrete crash barriers.
        self.resolve_barrier_collisions(&spec);

        // Update 6-speed automatic gearbox & RPM telemetry.
        self.update_drivetrain(&spec, input.throttle);

        // Update per-wheel suspension compression & world-space hub positions from terrain + chassis pose.
        let final_basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad, self.roll_rad);
        let y_off = -(spec.ride_height_m() - spec.wheel_radius_m);
        let local_wheel_offsets = [
            [-spec.track_half_x, y_off, spec.wheelbase_half_z],
            [spec.track_half_x, y_off, spec.wheelbase_half_z],
            [-spec.track_half_x, y_off, -spec.wheelbase_half_z],
            [spec.track_half_x, y_off, -spec.wheelbase_half_z],
        ];
        for (i, offset) in local_wheel_offsets.iter().enumerate() {
            let rest_hub = final_basis.local_point_to_world(self.position, *offset);
            if !self.airborne && self.wheels[i].attached {
                let target_hub_y = wheel_ground_y[i] + spec.wheel_radius_m;
                let delta_y = (target_hub_y - rest_hub[1]).clamp(
                    -spec.suspension_travel_m * 0.65,
                    spec.suspension_travel_m * 0.75,
                );
                self.wheels[i].compression = (0.38
                    + (delta_y / spec.suspension_travel_m.max(0.08)) * 0.55)
                    .clamp(0.02, 0.98);
                self.wheels[i].grounded =
                    target_hub_y >= rest_hub[1] - spec.suspension_travel_m * 0.85;
                self.wheels[i].world_pos = [rest_hub[0], rest_hub[1] + delta_y, rest_hub[2]];
            } else {
                let lift = (self.wheels[i].compression - 0.35) * spec.suspension_travel_m * 0.6;
                self.wheels[i].world_pos = final_basis
                    .local_point_to_world(self.position, [offset[0], offset[1] + lift, offset[2]]);
            }
        }

        // Advance all detached flying debris pieces with gravity, spin, and ground bounce.
        self.step_debris(dt);
    }

    fn update_drivetrain(&mut self, spec: &VehicleArchetypeSpec, throttle: f32) {
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        let fwd_speed = v3_dot(self.velocity, basis.forward);
        self.drivetrain.forward_speed_mps = fwd_speed;
        self.drivetrain.speed_kmh = v3_len(self.velocity) * 3.6;

        if fwd_speed < -0.5 {
            self.drivetrain.gear = -1;
            let rev_frac = (fwd_speed.abs() / 18.0).clamp(0.0, 1.0);
            self.drivetrain.rpm = lerp(1100.0, spec.redline_rpm * 0.72, rev_frac);
            return;
        }

        // Shift points scaled smoothly across 6 forward gears up to top_speed_mps.
        let norm_speed = (fwd_speed.max(0.0) / spec.top_speed_mps).clamp(0.0, 1.15);
        let gear: i8 = if norm_speed < 0.16 {
            1
        } else if norm_speed < 0.30 {
            2
        } else if norm_speed < 0.46 {
            3
        } else if norm_speed < 0.64 {
            4
        } else if norm_speed < 0.83 {
            5
        } else {
            6
        };
        self.drivetrain.gear = gear;

        let band_lo = match gear {
            1 => 0.0,
            2 => 0.14,
            3 => 0.27,
            4 => 0.43,
            5 => 0.61,
            _ => 0.80,
        };
        let band_hi = match gear {
            1 => 0.18,
            2 => 0.32,
            3 => 0.48,
            4 => 0.66,
            5 => 0.85,
            _ => 1.08,
        };
        let in_gear = ((norm_speed - band_lo) / (band_hi - band_lo).max(0.05)).clamp(0.0, 1.0);
        let idle = 900.0 + throttle * 650.0;
        let target_rpm = lerp(idle, spec.redline_rpm, in_gear.powf(0.85));
        self.drivetrain.rpm =
            lerp(self.drivetrain.rpm, target_rpm, 0.25).clamp(850.0, spec.redline_rpm);
    }

    fn resolve_barrier_collisions(&mut self, spec: &VehicleArchetypeSpec) {
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, 0.0, 0.0);
        // Approximate vehicle horizontal bounding radius from oriented half-extents.
        let hx = spec.half_extents[0];
        let hy = spec.half_extents[1];
        let hz = spec.half_extents[2];

        // Sample 8 perimeter corners of the vehicle box against each barrier AABB.
        let local_probes = [
            [-hx, 0.0, hz],
            [0.0, 0.0, hz],
            [hx, 0.0, hz],
            [hx, 0.0, 0.0],
            [hx, 0.0, -hz],
            [0.0, 0.0, -hz],
            [-hx, 0.0, -hz],
            [-hx, 0.0, 0.0],
        ];

        for barrier in self.track.barriers {
            let bmin = barrier.min();
            let bmax = barrier.max();

            // Broadphase check.
            let max_r = (hx * hx + hz * hz).sqrt() + 0.25;
            if self.position[0] + max_r < bmin[0]
                || self.position[0] - max_r > bmax[0]
                || self.position[2] + max_r < bmin[2]
                || self.position[2] - max_r > bmax[2]
                || self.position[1] - hy > bmax[1]
                || self.position[1] + hy < bmin[1]
            {
                continue;
            }

            let mut deepest_pen = 0.0_f32;
            let mut best_normal = [0.0, 0.0, -1.0];
            let mut best_point = self.position;

            for &probe in &local_probes {
                let wp = basis.local_point_to_world(self.position, probe);
                if wp[0] >= bmin[0]
                    && wp[0] <= bmax[0]
                    && wp[2] >= bmin[2]
                    && wp[2] <= bmax[2]
                    && wp[1] - hy <= bmax[1]
                    && wp[1] + hy >= bmin[1]
                {
                    let px_min = wp[0] - bmin[0];
                    let px_max = bmax[0] - wp[0];
                    let pz_min = wp[2] - bmin[2];
                    let pz_max = bmax[2] - wp[2];

                    let (pen, normal) = if px_min <= px_max && px_min <= pz_min && px_min <= pz_max
                    {
                        (px_min, [-1.0, 0.0, 0.0])
                    } else if px_max <= pz_min && px_max <= pz_max {
                        (px_max, [1.0, 0.0, 0.0])
                    } else if pz_min <= pz_max {
                        (pz_min, [0.0, 0.0, -1.0])
                    } else {
                        (pz_max, [0.0, 0.0, 1.0])
                    };

                    if pen > deepest_pen {
                        deepest_pen = pen;
                        best_normal = normal;
                        best_point = wp;
                    }
                }
            }

            if deepest_pen > 0.0 {
                self.apply_surface_collision_response(&spec, best_point, best_normal, deepest_pen);
            }
        }
    }

    /// Resolves collision against an external world obstacle (rock, tree, wall, or building)
    /// using an outward `world_normal` and `penetration_m`, returning the impact impulse (`N·s`).
    pub fn resolve_external_obstacle_hit(
        &mut self,
        hit_world: [f32; 3],
        outward_normal: [f32; 3],
        penetration_m: f32,
    ) -> f32 {
        let spec = self.archetype.spec();
        self.apply_surface_collision_response(&spec, hit_world, outward_normal, penetration_m)
    }

    fn apply_surface_collision_response(
        &mut self,
        spec: &VehicleArchetypeSpec,
        hit_point: [f32; 3],
        outward_normal: [f32; 3],
        penetration: f32,
    ) -> f32 {
        let normal = v3_normalize(outward_normal, [0.0, 0.0, -1.0]);
        if penetration > 0.0 && penetration.is_finite() {
            self.position = v3_add(self.position, v3_scale(normal, penetration + 0.02));
        }
        let vn = v3_dot(self.velocity, normal);
        if vn < 0.0 {
            let closing_speed = -vn;
            let restitution = 0.24;
            let dv = (1.0 + restitution) * closing_speed;
            let impulse_ns = spec.mass_kg * dv;

            // Apply rebound velocity and scrub tangential velocity slightly.
            self.velocity = v3_add(self.velocity, v3_scale(normal, dv));
            self.velocity[0] *= 0.78;
            self.velocity[2] *= 0.78;

            // Spin vehicle from off-center corner hit around +Y matching Basis3 yaw sign.
            let arm = v3_sub(hit_point, self.position);
            let spin_kick = -(arm[2] * normal[0] - arm[0] * normal[2]) * closing_speed * 0.08;
            self.yaw_rate_rad_s = (self.yaw_rate_rad_s + spin_kick).clamp(-3.2, 3.2);

            self.apply_impact_impulse(hit_point, normal, impulse_ns);
            impulse_ns
        } else {
            0.0
        }
    }

    /// Applies a structural collision impulse at `world_point` with outward barrier `world_normal`,
    /// permanently deforming the impacted chassis crush zones, shattering the windshield, and
    /// launching detached body panels / wheels as spinning bouncing [`DebrisPiece`]s.
    pub fn apply_impact_impulse(
        &mut self,
        world_point: [f32; 3],
        world_normal: [f32; 3],
        impulse_ns: f32,
    ) {
        if !impulse_ns.is_finite() || impulse_ns <= 1_200.0 {
            return;
        }
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad, self.roll_rad);
        let local_hit = basis.world_dir_to_local(v3_sub(world_point, self.position));

        // Map local hit point to one of the 8 perimeter crush zones.
        let primary_zone = Self::local_point_to_crush_zone(local_hit, &spec);
        let prev_zone = (primary_zone + CRUSH_ZONE_COUNT - 1) % CRUSH_ZONE_COUNT;
        let next_zone = (primary_zone + 1) % CRUSH_ZONE_COUNT;

        // Normalize impulse into [0..1] crush increment scaled by archetype ram resistance.
        let crush_delta =
            ((impulse_ns - 1_200.0) / (46_000.0 * spec.ram_resistance)).clamp(0.0, 0.95);
        self.damage.crush_zones[primary_zone] =
            (self.damage.crush_zones[primary_zone] + crush_delta).clamp(0.0, 1.0);
        self.damage.crush_zones[prev_zone] =
            (self.damage.crush_zones[prev_zone] + crush_delta * 0.58).clamp(0.0, 1.0);
        self.damage.crush_zones[next_zone] =
            (self.damage.crush_zones[next_zone] + crush_delta * 0.58).clamp(0.0, 1.0);

        self.damage.total_impacts = self.damage.total_impacts.saturating_add(1);
        self.damage.last_impact_impulse_ns = impulse_ns;

        // Camera crash trauma proportional to impact severity.
        self.camera_trauma =
            (self.camera_trauma + (crush_delta * 1.35).clamp(0.18, 1.0)).clamp(0.0, 1.0);

        // Update front crush peak & engine smoke/fire flags.
        self.damage.front_crush_peak = self.damage.crush_zones[0]
            .max(self.damage.crush_zones[1])
            .max(self.damage.crush_zones[2]);
        self.damage.engine_smoke_active =
            self.damage.front_crush_peak > ENGINE_SMOKE_CRUSH_THRESHOLD;
        self.damage.engine_fire_active = self.damage.front_crush_peak > ENGINE_FIRE_CRUSH_THRESHOLD;

        // Windshield cracking / shattering on severe front/high-energy impacts.
        let max_crush = self
            .damage
            .crush_zones
            .iter()
            .copied()
            .fold(0.0_f32, f32::max);
        if self.damage.front_crush_peak > 0.52 || impulse_ns > 32_000.0 {
            if self.damage.windshield != WindshieldState::Shattered {
                self.damage.windshield = WindshieldState::Shattered;
                let glass_pos = basis.local_point_to_world(
                    self.position,
                    [
                        0.0,
                        spec.half_extents[1] + spec.cabin_height_m * 0.45,
                        spec.half_extents[2] * 0.32,
                    ],
                );
                self.transient_vfx.push(VehicleVfxEvent {
                    kind: VehicleVfxKind::GlassShatter,
                    position: glass_pos,
                    velocity: v3_add(self.velocity, [0.0, 3.2, 0.0]),
                    color: [0.78, 0.90, 0.98, 0.85],
                    radius_m: 0.45,
                    lifetime_s: 0.65,
                    intensity: 1.0,
                });
            }
        } else if (self.damage.front_crush_peak > 0.25 || max_crush > 0.45)
            && self.damage.windshield == WindshieldState::Intact
        {
            self.damage.windshield = WindshieldState::Cracked;
        }

        // Queue impact spark burst at contact point.
        self.transient_vfx.push(VehicleVfxEvent {
            kind: VehicleVfxKind::ImpactSparks,
            position: world_point,
            velocity: v3_add(v3_scale(world_normal, 6.5), [0.0, 2.8, 0.0]),
            color: [1.0, 0.78, 0.28, 1.0],
            radius_m: 0.35,
            lifetime_s: 0.45,
            intensity: crush_delta.clamp(0.3, 1.0),
        });

        // Evaluate all 10 detachable parts for bending or full shear detachment.
        for &part in &DetachablePartKind::ALL {
            let idx = part.index();
            if self.damage.part_states[idx] == PartAttachmentState::Detached {
                continue;
            }
            let zone_crush = self.damage.crush_zones[part.primary_zone()];
            let thresh = part.detach_threshold();
            if zone_crush >= thresh {
                self.damage.part_states[idx] = PartAttachmentState::Detached;
                self.spawn_debris_piece(part, &spec, &basis, world_normal, impulse_ns);
            } else if zone_crush >= thresh * 0.55 {
                self.damage.part_states[idx] = PartAttachmentState::Bent;
            }
        }
    }

    fn local_point_to_crush_zone(local: [f32; 3], spec: &VehicleArchetypeSpec) -> usize {
        let nx = local[0] / spec.half_extents[0].max(0.1);
        let nz = local[2] / spec.half_extents[2].max(0.1);
        if nz >= 0.40 {
            if nx < -0.35 {
                0 // Front-Left
            } else if nx > 0.35 {
                2 // Front-Right
            } else {
                1 // Front-Center
            }
        } else if nz <= -0.40 {
            if nx < -0.35 {
                6 // Rear-Left
            } else if nx > 0.35 {
                4 // Rear-Right
            } else {
                5 // Rear-Center
            }
        } else if nx >= 0.0 {
            3 // Side-Right
        } else {
            7 // Side-Left
        }
    }

    fn spawn_debris_piece(
        &mut self,
        part: DetachablePartKind,
        spec: &VehicleArchetypeSpec,
        basis: &Basis3,
        impact_normal: [f32; 3],
        impulse_ns: f32,
    ) {
        let hx = spec.half_extents[0];
        let hy = spec.half_extents[1];
        let hz = spec.half_extents[2];
        let y_wheel = -(spec.ride_height_m() - spec.wheel_radius_m);

        let (local_pos, half_extents, color) = match part {
            DetachablePartKind::Hood => (
                [0.0, hy * 0.92, hz * 0.56],
                [hx * 0.78, 0.06, hz * 0.36],
                spec.primary_color,
            ),
            DetachablePartKind::Trunk => (
                [0.0, hy * 0.88, -hz * 0.62],
                [hx * 0.76, 0.06, hz * 0.28],
                spec.primary_color,
            ),
            DetachablePartKind::FrontLeftDoor => (
                [-hx * 0.98, hy * 0.25, 0.05],
                [0.08, hy * 0.78, hz * 0.34],
                spec.primary_color,
            ),
            DetachablePartKind::FrontRightDoor => (
                [hx * 0.98, hy * 0.25, 0.05],
                [0.08, hy * 0.78, hz * 0.34],
                spec.primary_color,
            ),
            DetachablePartKind::FrontBumper => (
                [0.0, -hy * 0.25, hz * 1.02],
                [hx * 0.96, hy * 0.36, 0.16],
                spec.secondary_color,
            ),
            DetachablePartKind::RearBumper => (
                [0.0, -hy * 0.22, -hz * 1.02],
                [hx * 0.96, hy * 0.34, 0.16],
                spec.secondary_color,
            ),
            DetachablePartKind::WheelFL => (
                [-spec.track_half_x, y_wheel, spec.wheelbase_half_z],
                [
                    spec.wheel_width_m * 0.5,
                    spec.wheel_radius_m,
                    spec.wheel_radius_m,
                ],
                [0.12, 0.12, 0.13, 1.0],
            ),
            DetachablePartKind::WheelFR => (
                [spec.track_half_x, y_wheel, spec.wheelbase_half_z],
                [
                    spec.wheel_width_m * 0.5,
                    spec.wheel_radius_m,
                    spec.wheel_radius_m,
                ],
                [0.12, 0.12, 0.13, 1.0],
            ),
            DetachablePartKind::WheelRL => (
                [-spec.track_half_x, y_wheel, -spec.wheelbase_half_z],
                [
                    spec.wheel_width_m * 0.5,
                    spec.wheel_radius_m,
                    spec.wheel_radius_m,
                ],
                [0.12, 0.12, 0.13, 1.0],
            ),
            DetachablePartKind::WheelRR => (
                [spec.track_half_x, y_wheel, -spec.wheelbase_half_z],
                [
                    spec.wheel_width_m * 0.5,
                    spec.wheel_radius_m,
                    spec.wheel_radius_m,
                ],
                [0.12, 0.12, 0.13, 1.0],
            ),
        };

        let world_pos = basis.local_point_to_world(self.position, local_pos);
        let seed = (self.tick_count as u32)
            .wrapping_mul(31)
            .wrapping_add(part.index() as u32 * 997);
        let eject_speed = (4.5 + (impulse_ns / 14_000.0)).clamp(4.5, 16.0);
        let outward = v3_normalize(
            v3_add(
                basis.local_dir_to_world(local_pos),
                v3_scale(impact_normal, 0.8),
            ),
            [0.0, 1.0, 0.0],
        );
        let eject_vel = [
            self.velocity[0] * 0.65 + outward[0] * eject_speed + det_signed(seed) * 2.2,
            self.velocity[1].max(0.0) + 4.8 + det_hash01(seed + 1) * 4.5,
            self.velocity[2] * 0.65 + outward[2] * eject_speed + det_signed(seed + 2) * 2.2,
        ];
        let ang_vel = [
            det_signed(seed + 3) * 8.5,
            det_signed(seed + 4) * 7.5,
            det_signed(seed + 5) * 9.0,
        ];

        self.debris.push(DebrisPiece {
            part,
            position: world_pos,
            velocity: eject_vel,
            rotation_euler: [self.pitch_rad, self.yaw_rad, self.roll_rad],
            angular_velocity: ang_vel,
            half_extents,
            color,
            bounce_count: 0,
            age_s: 0.0,
            grounded: false,
        });
    }

    fn step_debris(&mut self, dt: f32) {
        for piece in &mut self.debris {
            piece.age_s += dt;
            piece.velocity[1] -= GRAVITY_MPS2 * dt;
            piece.position[0] += piece.velocity[0] * dt;
            piece.position[1] += piece.velocity[1] * dt;
            piece.position[2] += piece.velocity[2] * dt;

            piece.rotation_euler[0] += piece.angular_velocity[0] * dt;
            piece.rotation_euler[1] += piece.angular_velocity[1] * dt;
            piece.rotation_euler[2] += piece.angular_velocity[2] * dt;

            let (ground_y, _, _) = self
                .track
                .sample_ground(piece.position[0], piece.position[2]);
            let min_y = ground_y + piece.half_extents[1].max(0.06);
            if piece.position[1] <= min_y {
                piece.position[1] = min_y;
                if piece.velocity[1] < -0.85 {
                    piece.velocity[1] = -piece.velocity[1] * 0.42;
                    piece.velocity[0] *= 0.72;
                    piece.velocity[2] *= 0.72;
                    piece.angular_velocity[0] *= 0.70;
                    piece.angular_velocity[1] *= 0.70;
                    piece.angular_velocity[2] *= 0.70;
                    piece.bounce_count = piece.bounce_count.saturating_add(1);
                    piece.grounded = false;
                } else {
                    piece.velocity[1] = 0.0;
                    piece.velocity[0] *= 0.88;
                    piece.velocity[2] *= 0.88;
                    piece.angular_velocity[0] *= 0.82;
                    piece.angular_velocity[1] *= 0.82;
                    piece.angular_velocity[2] *= 0.82;
                    piece.grounded = true;
                }
            }
        }
    }

    // ========================================================================
    // 7. Chase Camera with Speed-Reactive FOV & Crash Trauma
    // ========================================================================

    /// Computes a smooth chase-camera pose with speed-reactive dynamic FOV and crash camera trauma.
    #[must_use]
    pub fn chase_camera_eye_and_target(&self) -> ChaseCameraPose {
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad * 0.35, 0.0);
        let speed = v3_len(self.velocity);
        let speed_norm = (speed / spec.top_speed_mps).clamp(0.0, 1.2);

        let dist_back = lerp(6.6, 8.2, speed_norm.min(1.0));
        let height_up = lerp(2.35, 2.75, speed_norm.min(1.0));

        let mut eye = basis.local_point_to_world(self.position, [0.0, height_up, -dist_back]);
        let mut target = basis.local_point_to_world(self.position, [0.0, 0.85, 3.8]);

        // Keep camera cleanly above road/ramp/terrain surface.
        let cam_ground_y = if let Some(ext_c) = self.external_center_ground_y {
            let (track_y, _, surf) = self.track.sample_ground(eye[0], eye[2]);
            if surf == DistrictSurface::RampSteel {
                track_y.max(ext_c)
            } else {
                ext_c
            }
        } else {
            self.track.sample_ground(eye[0], eye[2]).0
        };
        if eye[1] < cam_ground_y + 0.85 {
            eye[1] = cam_ground_y + 0.85;
        }

        // Apply deterministic trauma shake when trauma > 0.
        if self.camera_trauma > 0.001 {
            let shake = self.camera_trauma * self.camera_trauma * 0.42;
            let t = self.sim_time_s;
            let ox = (t * 47.0).sin() * shake;
            let oy = (t * 53.0 + 1.3).cos() * shake;
            let oz = (t * 41.0 + 2.7).sin() * shake * 0.6;
            eye = v3_add(eye, [ox, oy, oz]);
            target = v3_add(target, [ox * 0.4, oy * 0.4, 0.0]);
        }

        let nitrous_fov = if self.drivetrain.nitrous_active {
            6.0
        } else {
            0.0
        };
        let fov_deg = (62.0 + 22.0 * speed_norm.min(1.0) + nitrous_fov).clamp(60.0, 92.0);

        ChaseCameraPose {
            eye,
            target,
            up: [0.0, 1.0, 0.0],
            fov_deg,
            trauma: self.camera_trauma,
        }
    }

    // ========================================================================
    // 8. Live 3D GPU Mesh & VFX Export (`build_live_vehicle_render_data`)
    // ========================================================================

    /// Exports live 3D deformed chassis triangles, 4 rotating/steering wheels (omitting detached wheels),
    /// tumbling detached debris meshes, concrete barriers, stunt ramp, and live VFX particle events.
    #[must_use]
    pub fn build_live_vehicle_render_data(&self) -> LiveVehicleRenderData {
        let mut out = LiveVehicleRenderData::default();
        let spec = self.archetype.spec();
        let basis = Basis3::from_yaw_pitch_roll(self.yaw_rad, self.pitch_rad, self.roll_rad);

        // 1. Deformed chassis body (vertices physically pushed inward by the 8 crush zones!).
        self.emit_deformed_chassis(
            &spec,
            &basis,
            &mut out.chassis_vertices,
            &mut out.chassis_indices,
        );

        // 2. Rotating & steering 3D wheel cylinders (skip detached wheels).
        for wheel in &self.wheels {
            if !wheel.attached {
                continue;
            }
            let wheel_basis = Basis3::from_yaw_pitch_roll(
                self.yaw_rad + wheel.steer_angle_rad,
                self.pitch_rad,
                self.roll_rad,
            );
            emit_wheel_cylinder(
                wheel.world_pos,
                &wheel_basis,
                spec.wheel_radius_m,
                spec.wheel_width_m,
                wheel.spin_angle_rad,
                [0.10, 0.10, 0.11, 1.0],
                spec.rim_color,
                &mut out.wheel_vertices,
                &mut out.wheel_indices,
            );
        }

        // 3. Tumbling detached debris meshes.
        for piece in &self.debris {
            let dbasis = Basis3::from_yaw_pitch_roll(
                piece.rotation_euler[1],
                piece.rotation_euler[0],
                piece.rotation_euler[2],
            );
            if piece.part.is_wheel() {
                emit_wheel_cylinder(
                    piece.position,
                    &dbasis,
                    piece.half_extents[1],
                    piece.half_extents[0] * 2.0,
                    piece.rotation_euler[0],
                    piece.color,
                    spec.rim_color,
                    &mut out.debris_vertices,
                    &mut out.debris_indices,
                );
            } else {
                emit_oriented_box(
                    piece.position,
                    &dbasis,
                    piece.half_extents,
                    piece.color,
                    0.35,
                    0.75,
                    &mut out.debris_vertices,
                    &mut out.debris_indices,
                );
            }
        }

        // 4. World props: 2 concrete crash barriers + stunt launch ramp + paved highway strip.
        self.emit_world_props(&mut out.world_prop_vertices, &mut out.world_prop_indices);

        // 5. Live VFX particle events (tire smoke, hub sparks, nitrous flame, engine smoke/fire, transient bursts).
        self.emit_live_vfx(&spec, &basis, &mut out.vfx_events);

        out
    }

    fn deform_local_chassis_vertex(
        &self,
        local: [f32; 3],
        spec: &VehicleArchetypeSpec,
    ) -> [f32; 3] {
        let hx = spec.half_extents[0].max(0.1);
        let hz = spec.half_extents[2].max(0.1);
        let nx = (local[0] / hx).clamp(-1.2, 1.2);
        let nz = (local[2] / hz).clamp(-1.2, 1.2);

        // 8 perimeter zone anchor directions in normalized (nx, nz) plane.
        const ZONE_ANCHORS: [[f32; 2]; CRUSH_ZONE_COUNT] = [
            [-0.85, 0.90],  // 0: FL
            [0.00, 1.00],   // 1: FC
            [0.85, 0.90],   // 2: FR
            [1.00, 0.00],   // 3: SR
            [0.85, -0.90],  // 4: RR
            [0.00, -1.00],  // 5: RC
            [-0.85, -0.90], // 6: RL
            [-1.00, 0.00],  // 7: SL
        ];

        let mut weighted_crush = 0.0_f32;
        let mut weight_sum = 0.0_f32;
        for (i, anchor) in ZONE_ANCHORS.iter().enumerate() {
            let dx = nx - anchor[0];
            let dz = nz - anchor[1];
            let d2 = dx * dx + dz * dz;
            let w = (-d2 * 2.4).exp();
            weighted_crush += self.damage.crush_zones[i] * w;
            weight_sum += w;
        }
        let local_crush = if weight_sum > 1e-5 {
            (weighted_crush / weight_sum).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if local_crush <= 1e-4 {
            return local;
        }

        // Push vertices physically inward toward the rigid chassis core [0, 0, 0] + subtle metallic buckle.
        let inward_scale = 1.0 - local_crush * 0.42;
        let buckle_y = (local[0] * 5.7 + local[2] * 3.9).sin() * local_crush * 0.08;
        [
            local[0] * inward_scale,
            local[1] + buckle_y - local_crush * 0.06,
            local[2] * inward_scale,
        ]
    }

    fn emit_deformed_chassis(
        &self,
        spec: &VehicleArchetypeSpec,
        basis: &Basis3,
        verts: &mut Vec<VehicleRenderVertex>,
        indices: &mut Vec<u32>,
    ) {
        let hx = spec.half_extents[0];
        let hy = spec.half_extents[1];
        let hz = spec.half_extents[2];

        // Subdivided 3x2x4 chassis body grid (deformed vertex-by-vertex by the 8 crush zones).
        emit_deformed_subdivided_box(
            [0.0, 0.0, 0.0],
            [hx, hy, hz * 0.94],
            spec.primary_color,
            0.26,
            0.68,
            |p| {
                let d = self.deform_local_chassis_vertex(p, spec);
                basis.local_point_to_world(self.position, d)
            },
            verts,
            indices,
        );

        // Upper greenhouse cabin (tapered roof & pillars).
        emit_deformed_subdivided_box(
            [0.0, hy + spec.cabin_height_m * 0.48, -hz * 0.08],
            [hx * 0.78, spec.cabin_height_m * 0.48, hz * 0.44],
            spec.secondary_color,
            0.22,
            0.55,
            |p| {
                let d = self.deform_local_chassis_vertex(p, spec);
                basis.local_point_to_world(self.position, d)
            },
            verts,
            indices,
        );

        // Windshield pane (omitted when Shattered, frosted when Cracked).
        if self.damage.windshield != WindshieldState::Shattered {
            let glass_color = match self.damage.windshield {
                WindshieldState::Intact => [0.12, 0.18, 0.24, 0.88],
                WindshieldState::Cracked => [0.64, 0.72, 0.78, 0.92],
                WindshieldState::Shattered => [0.0, 0.0, 0.0, 0.0],
            };
            emit_deformed_subdivided_box(
                [0.0, hy + spec.cabin_height_m * 0.42, hz * 0.34],
                [hx * 0.74, spec.cabin_height_m * 0.38, 0.06],
                glass_color,
                0.08,
                0.15,
                |p| {
                    let d = self.deform_local_chassis_vertex(p, spec);
                    basis.local_point_to_world(self.position, d)
                },
                verts,
                indices,
            );
        }

        // Racing stripe for VanguardMuscle.
        if spec.has_racing_stripe {
            emit_deformed_subdivided_box(
                [0.0, hy + 0.03, 0.0],
                [hx * 0.24, 0.03, hz * 0.92],
                spec.stripe_color,
                0.24,
                0.78,
                |p| {
                    let d = self.deform_local_chassis_vertex(p, spec);
                    basis.local_point_to_world(self.position, d)
                },
                verts,
                indices,
            );
        }

        // Rear wing for ApexGT.
        if spec.has_rear_wing {
            emit_deformed_subdivided_box(
                [0.0, hy + 0.28, -hz * 0.92],
                [hx * 0.92, 0.05, 0.18],
                spec.secondary_color,
                0.22,
                0.60,
                |p| {
                    let d = self.deform_local_chassis_vertex(p, spec);
                    basis.local_point_to_world(self.position, d)
                },
                verts,
                indices,
            );
        }

        // Attached detachable panels (omitted once Detached; tilted/lifted if Bent).
        let panels = [
            (
                DetachablePartKind::Hood,
                [0.0, hy * 0.96, hz * 0.56],
                [hx * 0.78, 0.05, hz * 0.34],
                spec.primary_color,
            ),
            (
                DetachablePartKind::FrontBumper,
                [0.0, -hy * 0.22, hz * 1.00],
                [hx * 0.96, hy * 0.34, 0.14],
                spec.secondary_color,
            ),
            (
                DetachablePartKind::RearBumper,
                [0.0, -hy * 0.20, -hz * 1.00],
                [hx * 0.96, hy * 0.32, 0.14],
                spec.secondary_color,
            ),
            (
                DetachablePartKind::Trunk,
                [0.0, hy * 0.92, -hz * 0.62],
                [hx * 0.76, 0.05, hz * 0.26],
                spec.primary_color,
            ),
            (
                DetachablePartKind::FrontLeftDoor,
                [-hx * 1.01, hy * 0.18, 0.06],
                [0.05, hy * 0.72, hz * 0.32],
                spec.primary_color,
            ),
            (
                DetachablePartKind::FrontRightDoor,
                [hx * 1.01, hy * 0.18, 0.06],
                [0.05, hy * 0.72, hz * 0.32],
                spec.primary_color,
            ),
        ];

        for (part, mut center, half, color) in panels {
            match self.damage.part_states[part.index()] {
                PartAttachmentState::Detached => continue,
                PartAttachmentState::Bent => {
                    // Buckled upward/outward when bent prior to full detachment.
                    center[1] += 0.14;
                }
                PartAttachmentState::Intact => {}
            }
            emit_deformed_subdivided_box(
                center,
                half,
                color,
                0.28,
                0.70,
                |p| {
                    let d = self.deform_local_chassis_vertex(p, spec);
                    basis.local_point_to_world(self.position, d)
                },
                verts,
                indices,
            );
        }
    }

    fn emit_world_props(&self, verts: &mut Vec<VehicleRenderVertex>, indices: &mut Vec<u32>) {
        let identity = Basis3::from_yaw_pitch_roll(0.0, 0.0, 0.0);

        // 1. Concrete crash barriers (2 barriers with high-visibility hazard cap).
        for barrier in self.track.barriers {
            emit_oriented_box(
                barrier.center,
                &identity,
                barrier.half_extents,
                [0.58, 0.59, 0.60, 1.0],
                0.88,
                0.05,
                verts,
                indices,
            );
            // Yellow-black hazard top strip.
            emit_oriented_box(
                [
                    barrier.center[0],
                    barrier.center[1] + barrier.half_extents[1] + 0.05,
                    barrier.center[2],
                ],
                &identity,
                [
                    barrier.half_extents[0] * 0.96,
                    0.05,
                    barrier.half_extents[2] * 0.85,
                ],
                [0.94, 0.72, 0.10, 1.0],
                0.55,
                0.15,
                verts,
                indices,
            );
        }

        // 2. Stunt launch ramp wedge mesh.
        let r = self.track.stunt_ramp;
        let hw = r.width_m * 0.5;
        let y0 = r.entry_center[1];
        let y1 = r.entry_center[1] + r.peak_height_m;
        let z0 = r.entry_center[2];
        let z1 = r.entry_center[2] + r.length_m;
        let x0 = r.entry_center[0] - hw;
        let x1 = r.entry_center[0] + hw;

        // Top sloped deck quad.
        let slope_n = v3_normalize([0.0, r.length_m, -r.peak_height_m], [0.0, 1.0, 0.0]);
        emit_quad(
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z1],
            [x0, y1, z1],
            slope_n,
            [0.24, 0.28, 0.34, 1.0],
            0.52,
            0.45,
            verts,
            indices,
        );
        // Back vertical face.
        emit_quad(
            [x0, y0, z1],
            [x0, y1, z1],
            [x1, y1, z1],
            [x1, y0, z1],
            [0.0, 0.0, 1.0],
            [0.86, 0.38, 0.12, 1.0],
            0.60,
            0.25,
            verts,
            indices,
        );
        // Left & right triangular side walls.
        emit_tri(
            [x0, y0, z0],
            [x0, y1, z1],
            [x0, y0, z1],
            [-1.0, 0.0, 0.0],
            [0.36, 0.38, 0.42, 1.0],
            0.70,
            0.30,
            verts,
            indices,
        );
        emit_tri(
            [x1, y0, z0],
            [x1, y0, z1],
            [x1, y1, z1],
            [1.0, 0.0, 0.0],
            [0.36, 0.38, 0.42, 1.0],
            0.70,
            0.30,
            verts,
            indices,
        );

        // 3. Paved highway straightaway deck strip.
        let o = self.track.origin;
        let rw = self.track.road_width_m * 0.5;
        emit_quad(
            [o[0] - rw, o[1] - 0.02, o[2] - 24.0],
            [o[0] + rw, o[1] - 0.02, o[2] - 24.0],
            [o[0] + rw, o[1] - 0.02, o[2] + self.track.straight_length_m],
            [o[0] - rw, o[1] - 0.02, o[2] + self.track.straight_length_m],
            [0.0, 1.0, 0.0],
            [0.14, 0.15, 0.17, 1.0],
            0.84,
            0.02,
            verts,
            indices,
        );
    }

    fn emit_live_vfx(
        &self,
        spec: &VehicleArchetypeSpec,
        basis: &Basis3,
        events: &mut Vec<VehicleVfxEvent>,
    ) {
        // Carry over transient impact / shatter bursts from the latest tick.
        events.extend_from_slice(&self.transient_vfx);

        // Tire smoke & missing-wheel hub sparks.
        for w in &self.wheels {
            if w.tire_smoke_intensity > 0.08 {
                events.push(VehicleVfxEvent {
                    kind: VehicleVfxKind::TireSmoke,
                    position: [
                        w.world_pos[0],
                        w.world_pos[1] - spec.wheel_radius_m * 0.75,
                        w.world_pos[2],
                    ],
                    velocity: [
                        self.velocity[0] * 0.25,
                        1.2 + w.tire_smoke_intensity * 1.4,
                        self.velocity[2] * 0.25,
                    ],
                    color: [0.84, 0.85, 0.88, 0.65 * w.tire_smoke_intensity],
                    radius_m: 0.38 + w.tire_smoke_intensity * 0.45,
                    lifetime_s: 0.95,
                    intensity: w.tire_smoke_intensity,
                });
            }
            if w.hub_spark_intensity > 0.08 {
                events.push(VehicleVfxEvent {
                    kind: VehicleVfxKind::HubSpark,
                    position: [w.world_pos[0], w.world_pos[1] - 0.15, w.world_pos[2]],
                    velocity: v3_add(v3_scale(basis.forward, -8.5), [0.0, 2.4, 0.0]),
                    color: [1.0, 0.76, 0.24, 1.0],
                    radius_m: 0.16,
                    lifetime_s: 0.32,
                    intensity: w.hub_spark_intensity,
                });
            }
        }

        // Electric-blue twin exhaust nitrous flames when Shift boost is active.
        if self.drivetrain.nitrous_active {
            for side in [-0.42_f32, 0.42_f32] {
                let exhaust_pos = basis.local_point_to_world(
                    self.position,
                    [
                        side,
                        -spec.half_extents[1] * 0.48,
                        -spec.half_extents[2] * 1.04,
                    ],
                );
                events.push(VehicleVfxEvent {
                    kind: VehicleVfxKind::NitrousFlame,
                    position: exhaust_pos,
                    velocity: v3_add(self.velocity, v3_scale(basis.forward, -16.0)),
                    color: [0.18, 0.62, 1.0, 0.96],
                    radius_m: 0.22,
                    lifetime_s: 0.14,
                    intensity: 1.0,
                });
            }
        }

        // Continuous engine smoke when front crush > 0.65, and engine fire when > 0.80.
        if self.damage.engine_smoke_active {
            let hood_pos = basis.local_point_to_world(
                self.position,
                [
                    0.0,
                    spec.half_extents[1] + 0.12,
                    spec.half_extents[2] * 0.62,
                ],
            );
            let smoke_intensity = ((self.damage.front_crush_peak - ENGINE_SMOKE_CRUSH_THRESHOLD)
                / 0.35)
                .clamp(0.25, 1.0);
            events.push(VehicleVfxEvent {
                kind: VehicleVfxKind::EngineSmoke,
                position: hood_pos,
                velocity: [
                    self.velocity[0] * 0.3,
                    3.2 + smoke_intensity * 2.0,
                    self.velocity[2] * 0.3,
                ],
                color: [0.18, 0.18, 0.20, 0.78],
                radius_m: 0.55 + smoke_intensity * 0.45,
                lifetime_s: 1.35,
                intensity: smoke_intensity,
            });
            if self.damage.engine_fire_active {
                let fire_intensity = ((self.damage.front_crush_peak - ENGINE_FIRE_CRUSH_THRESHOLD)
                    / 0.20)
                    .clamp(0.35, 1.0);
                events.push(VehicleVfxEvent {
                    kind: VehicleVfxKind::EngineFire,
                    position: hood_pos,
                    velocity: [self.velocity[0] * 0.4, 4.4, self.velocity[2] * 0.4],
                    color: [1.0, 0.42, 0.06, 0.95],
                    radius_m: 0.42 + fire_intensity * 0.28,
                    lifetime_s: 0.42,
                    intensity: fire_intensity,
                });
            }
        }
    }

    /// Deterministic FNV-1a 64-bit state digest for replay and verification.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_bytes = |hash: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *hash ^= u64::from(b);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_f32 = |hash: &mut u64, v: f32| {
            let c = if v == 0.0 { 0.0_f32 } else { v };
            mix_bytes(hash, &c.to_bits().to_le_bytes());
        };
        mix_bytes(&mut h, &[self.archetype as u8, u8::from(self.occupied)]);
        for &c in &self.position {
            mix_f32(&mut h, c);
        }
        for &c in &self.velocity {
            mix_f32(&mut h, c);
        }
        mix_f32(&mut h, self.yaw_rad);
        for &z in &self.damage.crush_zones {
            mix_f32(&mut h, z);
        }
        mix_bytes(&mut h, &(self.debris.len() as u64).to_le_bytes());
        h
    }
}

// ============================================================================
// 9. Procedural 3D Geometry Builders (Zero External Dependencies)
// ============================================================================

fn emit_tri(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    verts: &mut Vec<VehicleRenderVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let n = v3_normalize(normal, [0.0, 1.0, 0.0]);
    let (a, b, c) = if v3_dot(v3_cross(v3_sub(p1, p0), v3_sub(p2, p0)), n) < 0.0 {
        (p0, p2, p1)
    } else {
        (p0, p1, p2)
    };
    for p in [a, b, c] {
        verts.push(VehicleRenderVertex {
            position: p,
            normal: n,
            color,
            roughness,
            metallic,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2]);
}

fn emit_quad(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    verts: &mut Vec<VehicleRenderVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let n = v3_normalize(normal, [0.0, 1.0, 0.0]);
    let (q1, q3) = if v3_dot(v3_cross(v3_sub(p1, p0), v3_sub(p3, p0)), n) < 0.0 {
        (p3, p1)
    } else {
        (p1, p3)
    };
    for p in [p0, q1, p2, q3] {
        verts.push(VehicleRenderVertex {
            position: p,
            normal: n,
            color,
            roughness,
            metallic,
        });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn emit_deformed_subdivided_box<F>(
    center: [f32; 3],
    half: [f32; 3],
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    mut transform: F,
    verts: &mut Vec<VehicleRenderVertex>,
    indices: &mut Vec<u32>,
) where
    F: FnMut([f32; 3]) -> [f32; 3],
{
    // Subdivide each of the 6 faces into a 2x2 quad grid so perimeter crush zones visibly dent corners & mid-panels.
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // +Z Front
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // -Z Rear
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]), // +X Right
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), // -X Left
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]), // +Y Top
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), // -Y Bottom
    ];

    let steps = 2usize;
    for (n_axis, u_axis, v_axis) in faces {
        let mut grid = [[0.0_f32; 3]; 9];
        for iv in 0..=steps {
            let fv = (iv as f32 / steps as f32) * 2.0 - 1.0;
            for iu in 0..=steps {
                let fu = (iu as f32 / steps as f32) * 2.0 - 1.0;
                let local = [
                    center[0] + (n_axis[0] + u_axis[0] * fu + v_axis[0] * fv) * half[0],
                    center[1] + (n_axis[1] + u_axis[1] * fu + v_axis[1] * fv) * half[1],
                    center[2] + (n_axis[2] + u_axis[2] * fu + v_axis[2] * fv) * half[2],
                ];
                grid[iv * 3 + iu] = transform(local);
            }
        }
        for iv in 0..steps {
            for iu in 0..steps {
                let p00 = grid[iv * 3 + iu];
                let p10 = grid[iv * 3 + (iu + 1)];
                let p11 = grid[(iv + 1) * 3 + (iu + 1)];
                let p01 = grid[(iv + 1) * 3 + iu];
                let face_n = v3_normalize(
                    v3_cross(v3_sub(p01, p00), v3_sub(p10, p00)),
                    basis_face_hint(n_axis, p00, p10, p01),
                );
                emit_quad(
                    p00, p10, p11, p01, face_n, color, roughness, metallic, verts, indices,
                );
            }
        }
    }
}

fn basis_face_hint(n_axis: [f32; 3], p00: [f32; 3], p10: [f32; 3], p01: [f32; 3]) -> [f32; 3] {
    let _ = n_axis;
    v3_cross(v3_sub(p10, p00), v3_sub(p01, p00))
}

fn emit_oriented_box(
    center: [f32; 3],
    basis: &Basis3,
    half: [f32; 3],
    color: [f32; 4],
    roughness: f32,
    metallic: f32,
    verts: &mut Vec<VehicleRenderVertex>,
    indices: &mut Vec<u32>,
) {
    let corners = [
        [-half[0], -half[1], -half[2]],
        [half[0], -half[1], -half[2]],
        [half[0], half[1], -half[2]],
        [-half[0], half[1], -half[2]],
        [-half[0], -half[1], half[2]],
        [half[0], -half[1], half[2]],
        [half[0], half[1], half[2]],
        [-half[0], half[1], half[2]],
    ];
    let w: [[f32; 3]; 8] = corners.map(|c| basis.local_point_to_world(center, c));
    let quads = [
        (4, 5, 6, 7, basis.forward),
        (1, 0, 3, 2, v3_scale(basis.forward, -1.0)),
        (5, 1, 2, 6, basis.right),
        (0, 4, 7, 3, v3_scale(basis.right, -1.0)),
        (7, 6, 2, 3, basis.up),
        (0, 1, 5, 4, v3_scale(basis.up, -1.0)),
    ];
    for (a, b, c, d, n) in quads {
        emit_quad(
            w[a], w[b], w[c], w[d], n, color, roughness, metallic, verts, indices,
        );
    }
}

fn emit_wheel_cylinder(
    center: [f32; 3],
    basis: &Basis3,
    radius: f32,
    width: f32,
    spin_rad: f32,
    tire_color: [f32; 4],
    rim_color: [f32; 4],
    verts: &mut Vec<VehicleRenderVertex>,
    indices: &mut Vec<u32>,
) {
    const SEGMENTS: usize = 10;
    let hw = width * 0.5;
    let mut ring_l = [[0.0_f32; 3]; SEGMENTS];
    let mut ring_r = [[0.0_f32; 3]; SEGMENTS];

    for i in 0..SEGMENTS {
        let ang = spin_rad + (i as f32 / SEGMENTS as f32) * TAU;
        let (sa, ca) = ang.sin_cos();
        ring_l[i] = basis.local_point_to_world(center, [-hw, radius * ca, radius * sa]);
        ring_r[i] = basis.local_point_to_world(center, [hw, radius * ca, radius * sa]);
    }

    let center_l = basis.local_point_to_world(center, [-hw, 0.0, 0.0]);
    let center_r = basis.local_point_to_world(center, [hw, 0.0, 0.0]);
    let left_n = v3_scale(basis.right, -1.0);
    let right_n = basis.right;

    for i in 0..SEGMENTS {
        let next = (i + 1) % SEGMENTS;
        let mid_ang = spin_rad + ((i as f32 + 0.5) / SEGMENTS as f32) * TAU;
        let tread_n = basis.local_dir_to_world([0.0, mid_ang.cos(), mid_ang.sin()]);
        emit_quad(
            ring_l[i],
            ring_r[i],
            ring_r[next],
            ring_l[next],
            tread_n,
            tire_color,
            0.86,
            0.04,
            verts,
            indices,
        );
        // Sidewall / alloy rim caps (alternating spoke tint so wheel spin is visible).
        let cap_color = if i % 2 == 0 { rim_color } else { tire_color };
        emit_tri(
            center_l,
            ring_l[next],
            ring_l[i],
            left_n,
            cap_color,
            0.35,
            0.72,
            verts,
            indices,
        );
        emit_tri(
            center_r,
            ring_r[i],
            ring_r[next],
            right_n,
            cap_color,
            0.35,
            0.72,
            verts,
            indices,
        );
    }
}

/// Helper verifying that every vertex position and normal in a slice is finite (non-NaN, non-Inf).
#[must_use]
pub fn vertices_are_all_finite(verts: &[VehicleRenderVertex]) -> bool {
    verts.iter().all(|v| {
        v3_is_finite(v.position)
            && v3_is_finite(v.normal)
            && v.roughness.is_finite()
            && v.metallic.is_finite()
    })
}

// Keep unused math constant clean if not referenced elsewhere.
#[allow(dead_code)]
const _ANGLE_REF: (f32, f32) = (FRAC_PI_2, PI);

// ============================================================================
// 10. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_archetypes_accelerate_shift_and_boost() {
        for &archetype in &VehicleArchetype::ALL {
            let mut mode = FernbankVehicleMode::new(archetype);
            mode.enter_vehicle();
            // Move laterally clear of the stunt ramp so we test clean straight-line acceleration & shifting.
            mode.position[0] = mode.track.origin[0] - 8.5;

            let throttle_input = VehicleControlInput {
                throttle: 1.0,
                brake_reverse: 0.0,
                steer: 0.0,
                handbrake: false,
                nitrous: false,
            };

            let mut max_gear = 1_i8;
            for _ in 0..720 {
                // 6.0 seconds at 120 Hz
                mode.step_fixed_120hz(throttle_input);
                if mode.drivetrain.gear > max_gear {
                    max_gear = mode.drivetrain.gear;
                }
            }

            assert!(
                mode.drivetrain.forward_speed_mps > 32.0,
                "{:?} should accelerate briskly, got {} m/s",
                archetype,
                mode.drivetrain.forward_speed_mps
            );
            assert!(
                max_gear >= 4,
                "{:?} should shift through at least 4 gears, reached gear {}",
                archetype,
                max_gear
            );
            assert!(
                mode.drivetrain.rpm >= 900.0 && mode.drivetrain.rpm <= archetype.spec().redline_rpm
            );

            // Engage nitrous boost and confirm blue nitrous flame VFX and FOV increase.
            let pre_fov = mode.chase_camera_eye_and_target().fov_deg;
            let boost_input = VehicleControlInput {
                throttle: 1.0,
                nitrous: true,
                ..Default::default()
            };
            mode.step_fixed_120hz(boost_input);
            assert!(mode.drivetrain.nitrous_active);
            assert!(mode.chase_camera_eye_and_target().fov_deg > pre_fov);

            let render = mode.build_live_vehicle_render_data();
            assert!(
                render
                    .vfx_events
                    .iter()
                    .any(|e| e.kind == VehicleVfxKind::NitrousFlame),
                "{:?} should emit blue NitrousFlame VFX when boosting",
                archetype
            );
        }
    }

    #[test]
    fn handbrake_drift_generates_slip_angle_and_tire_smoke() {
        let mut mode = FernbankVehicleMode::new(VehicleArchetype::VanguardMuscle);
        mode.enter_vehicle();
        mode.position[0] = mode.track.origin[0] - 8.0;

        // Build speed up to ~28 m/s.
        let accel = VehicleControlInput {
            throttle: 1.0,
            ..Default::default()
        };
        for _ in 0..300 {
            mode.step_fixed_120hz(accel);
        }
        assert!(mode.drivetrain.forward_speed_mps > 20.0);

        // Initiate handbrake drift into a right-hand turn.
        let drift_input = VehicleControlInput {
            throttle: 0.65,
            steer: 0.9,
            handbrake: true,
            ..Default::default()
        };
        let mut peak_drift_angle = 0.0_f32;
        let mut saw_drifting = false;
        let mut saw_tire_smoke = false;

        for _ in 0..90 {
            mode.step_fixed_120hz(drift_input);
            peak_drift_angle = peak_drift_angle.max(mode.drift_angle_rad);
            if mode.is_drifting {
                saw_drifting = true;
            }
            let render = mode.build_live_vehicle_render_data();
            if render
                .vfx_events
                .iter()
                .any(|e| e.kind == VehicleVfxKind::TireSmoke)
            {
                saw_tire_smoke = true;
            }
        }

        assert!(
            saw_drifting,
            "expected handbrake turn to trigger drift state"
        );
        assert!(
            peak_drift_angle > 0.14,
            "expected substantial drift slip angle, got {peak_drift_angle} rad"
        );
        assert!(
            saw_tire_smoke,
            "expected handbrake drift to emit TireSmoke VFX"
        );
    }

    #[test]
    fn stunt_ramp_launches_vehicle_airborne() {
        let mut mode = FernbankVehicleMode::new(VehicleArchetype::Outlander4x4);
        mode.enter_vehicle();

        // Spawn directly aligned with the stunt ramp on the highway centerline.
        let accel = VehicleControlInput {
            throttle: 1.0,
            nitrous: true,
            ..Default::default()
        };
        let mut peak_y = mode.position[1];
        let mut saw_airborne = false;

        for _ in 0..480 {
            mode.step_fixed_120hz(accel);
            peak_y = peak_y.max(mode.position[1]);
            if mode.airborne {
                saw_airborne = true;
            }
        }

        assert!(
            saw_airborne,
            "expected vehicle driving straight over stunt ramp to go airborne"
        );
        assert!(
            mode.max_airborne_time_s > 0.35,
            "expected meaningful stunt hang time, got {} s",
            mode.max_airborne_time_s
        );
        assert!(
            peak_y > mode.track.origin[1] + mode.track.stunt_ramp.peak_height_m + 0.5,
            "expected airborne apex well above ramp lip, got {peak_y}"
        );
    }

    #[test]
    fn high_speed_barrier_collision_crushes_detaches_bounces_debris_and_emits_engine_smoke() {
        let mut mode = FernbankVehicleMode::new(VehicleArchetype::ApexGT);
        mode.enter_vehicle();

        // Position vehicle 26 m in front of Concrete Crash Barrier 1 heading straight at it at 58 m/s.
        let barrier = mode.track.barriers[1];
        mode.position = [
            barrier.center[0],
            mode.track.origin[1] + mode.archetype.spec().ride_height_m(),
            barrier.center[2] - 26.0,
        ];
        mode.velocity = [0.0, 0.0, 58.0];
        mode.yaw_rad = 0.0;

        let full_gas = VehicleControlInput {
            throttle: 1.0,
            nitrous: true,
            ..Default::default()
        };
        for _ in 0..240 {
            mode.step_fixed_120hz(full_gas);
        }

        assert!(
            mode.damage.total_impacts >= 1,
            "expected collision with concrete barrier"
        );
        assert!(
            mode.damage.front_crush_peak > ENGINE_SMOKE_CRUSH_THRESHOLD,
            "expected heavy front crush > 0.65, got {}",
            mode.damage.front_crush_peak
        );
        assert!(
            mode.damage
                .is_part_detached(DetachablePartKind::FrontBumper),
            "expected FrontBumper to detach on high-speed barrier crash"
        );
        assert!(
            mode.damage.is_part_detached(DetachablePartKind::Hood),
            "expected Hood to detach on high-speed barrier crash"
        );
        assert_eq!(
            mode.damage.windshield,
            WindshieldState::Shattered,
            "expected windshield to shatter on high-speed barrier crash"
        );
        assert!(
            !mode.debris.is_empty(),
            "expected detached parts to spawn flying DebrisPiece instances"
        );
        assert!(
            mode.debris
                .iter()
                .any(|d| d.bounce_count >= 1 || d.grounded),
            "expected flying debris to arc under gravity and bounce on the ground"
        );
        assert!(
            mode.damage.engine_smoke_active,
            "expected engine_smoke_active when front crush > 0.65"
        );

        let render = mode.build_live_vehicle_render_data();
        assert!(
            render
                .vfx_events
                .iter()
                .any(|e| e.kind == VehicleVfxKind::EngineSmoke),
            "expected EngineSmoke VFX emission after heavy front crash"
        );
        assert!(
            !render.debris_vertices.is_empty() && !render.debris_indices.is_empty(),
            "expected detached debris pieces to export 3D meshes"
        );
    }

    #[test]
    fn wheel_detachment_triggers_three_wheel_spark_drag_limp_physics() {
        let mut mode = FernbankVehicleMode::new(VehicleArchetype::VanguardMuscle);
        mode.enter_vehicle();
        mode.position[0] = mode.track.origin[0] - 8.0;

        // Deliver a heavy front-left corner impact (+X is left when facing +Z) sufficient to shear off WheelFL.
        let spec = mode.archetype.spec();
        let hit_world = [
            mode.position[0] + spec.half_extents[0],
            mode.position[1],
            mode.position[2] + spec.half_extents[2],
        ];
        mode.apply_impact_impulse(hit_world, [-0.5, 0.0, -0.86], 52_000.0);

        assert!(
            mode.damage.is_part_detached(DetachablePartKind::WheelFL),
            "expected WheelFL to shear off on extreme front-left corner impact"
        );
        assert_eq!(mode.damage.attached_wheel_count(), 3);

        // Drive forward on 3 wheels and confirm limp mode + hub sparks + omitted 4th wheel mesh.
        let intact_wheel_verts = {
            let clean = FernbankVehicleMode::new(VehicleArchetype::VanguardMuscle);
            clean.build_live_vehicle_render_data().wheel_vertices.len()
        };

        let drive = VehicleControlInput {
            throttle: 1.0,
            ..Default::default()
        };
        for _ in 0..90 {
            mode.step_fixed_120hz(drive);
        }

        assert!(mode.limp_mode_active);
        let render = mode.build_live_vehicle_render_data();
        assert!(
            render.wheel_vertices.len() < intact_wheel_verts,
            "detached wheel must be omitted from wheel_vertices"
        );
        assert!(
            render
                .vfx_events
                .iter()
                .any(|e| e.kind == VehicleVfxKind::HubSpark),
            "missing wheel hub must emit HubSpark VFX while moving"
        );
    }

    #[test]
    fn deformed_3d_meshes_and_lifecycle_controls_remain_finite_and_valid() {
        let mut mode = FernbankVehicleMode::new(VehicleArchetype::ApexGT);
        mode.enter_vehicle();
        let clean_render = mode.build_live_vehicle_render_data();
        assert!(!clean_render.chassis_vertices.is_empty());
        assert!(!clean_render.wheel_vertices.is_empty());
        assert!(!clean_render.world_prop_vertices.is_empty());

        // Apply heavy front crush and verify vertices visibly deform and stay finite.
        let hit = [
            mode.position[0],
            mode.position[1],
            mode.position[2] + mode.archetype.spec().half_extents[2],
        ];
        mode.apply_impact_impulse(hit, [0.0, 0.0, -1.0], 45_000.0);
        mode.step(VehicleControlInput::default(), 0.25);

        let crushed_render = mode.build_live_vehicle_render_data();
        assert!(vertices_are_all_finite(&crushed_render.chassis_vertices));
        assert!(vertices_are_all_finite(&crushed_render.wheel_vertices));
        assert!(vertices_are_all_finite(&crushed_render.debris_vertices));
        assert!(vertices_are_all_finite(&crushed_render.world_prop_vertices));

        // Verify vertices physically moved inward compared to the undamaged chassis.
        let clean_max_z = clean_render
            .chassis_vertices
            .iter()
            .map(|v| v.position[2])
            .fold(f32::NEG_INFINITY, f32::max);
        let crushed_max_z = crushed_render
            .chassis_vertices
            .iter()
            .map(|v| v.position[2])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            crushed_max_z < clean_max_z - 0.15,
            "expected front crush to push chassis vertices physically inward (clean {clean_max_z} vs crushed {crushed_max_z})"
        );

        // Verify cycle_archetype, exit_vehicle, and repair_and_reset.
        let next = mode.cycle_archetype();
        assert_eq!(next, VehicleArchetype::VanguardMuscle);
        assert_eq!(mode.damage.front_crush_peak, 0.0);
        let dismount = mode.exit_vehicle();
        assert!(!mode.occupied);
        assert!(v3_is_finite(dismount));
        mode.repair_and_reset();
        assert_eq!(mode.damage.total_impacts, 0);
        assert!(mode.debris.is_empty());
    }

    #[test]
    fn steering_left_right_and_forward_chase_camera_alignment() {
        // Facing +Z at yaw=0: left = +X, right = -X, forward = +Z.
        let mut car = FernbankVehicleMode::new(VehicleArchetype::ApexGT);
        car.enter_vehicle();
        car.track.barriers[0].center[0] += 80.0;
        car.track.barriers[1].center[2] += 400.0;

        let accel = VehicleControlInput {
            throttle: 1.0,
            ..Default::default()
        };
        for _ in 0..90 {
            car.step_fixed_120hz(accel);
        }
        let pose0 = car.chase_camera_eye_and_target();
        let cam_fwd = v3_normalize(v3_sub(pose0.target, pose0.eye), [0.0, 0.0, 1.0]);
        let vel_dir = v3_normalize([car.velocity[0], 0.0, car.velocity[2]], [0.0, 0.0, 1.0]);
        assert!(
            v3_dot(cam_fwd, vel_dir) > 0.99,
            "W throttle must accelerate along chase-camera forward (cam={cam_fwd:?}, vel={vel_dir:?})"
        );

        // Steer LEFT (A => steer=-1.0): heading forward rotates toward +X (positive x component).
        let steer_left = VehicleControlInput {
            throttle: 0.75,
            steer: -1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            car.step_fixed_120hz(steer_left);
        }
        let fwd_after_left = car.forward_vec();
        assert!(
            fwd_after_left[0] > 0.20 && car.yaw_rate_rad_s < -0.15,
            "A (steer=-1) must turn crisply LEFT toward +X without lock (fwd={fwd_after_left:?}, yr={})",
            car.yaw_rate_rad_s
        );

        // Steer RIGHT (D => steer=+1.0) even at high speed (>26 m/s): recovers and turns right (-X).
        let mut fast = FernbankVehicleMode::new(VehicleArchetype::ApexGT);
        fast.enter_vehicle();
        fast.track.barriers[0].center[0] += 80.0;
        fast.track.barriers[1].center[2] += 400.0;
        fast.velocity = [0.0, 0.0, 28.0];
        let steer_right = VehicleControlInput {
            throttle: 0.75,
            steer: 1.0,
            ..Default::default()
        };
        for _ in 0..60 {
            fast.step_fixed_120hz(steer_right);
        }
        let fwd_after_right = fast.forward_vec();
        assert!(
            fwd_after_right[0] < -0.20 && fast.yaw_rate_rad_s > 0.15,
            "D (steer=+1) at 28 m/s must turn crisply RIGHT toward -X (fwd={fwd_after_right:?}, yr={})",
            fast.yaw_rate_rad_s
        );
    }

    #[test]
    fn four_wheel_terrain_slope_pitch_roll_and_crest_launch() {
        let mut truck = FernbankVehicleMode::new(VehicleArchetype::Outlander4x4);
        truck.enter_vehicle();
        let spec = truck.archetype.spec();
        let base_y = truck.track.origin[1];

        // Front wheels elevated (+0.9m) and left wheels elevated (+0.5m) relative to right/rear.
        for _ in 0..45 {
            truck.step_fixed_120hz_with_terrain(
                VehicleControlInput::default(),
                [base_y + 1.15, base_y + 0.65, base_y + 0.25, base_y - 0.25],
                base_y + 0.45,
                DistrictSurface::CoastalSand,
                true,
            );
        }
        assert!(
            truck.pitch_rad > 0.12,
            "uphill front wheels must pitch chassis nose-up (pitch={})",
            truck.pitch_rad
        );
        assert!(
            truck.roll_rad > 0.08,
            "higher left wheels must roll right side down (roll={})",
            truck.roll_rad
        );

        // Crest launch: fast upward vertical velocity followed by sudden ground drop.
        truck.position[1] = base_y + spec.ride_height_m() + 0.30;
        truck.velocity = [0.0, 4.2, 24.0];
        truck.step_fixed_120hz_with_terrain(
            VehicleControlInput::default(),
            [base_y - 1.5; 4],
            base_y - 1.5,
            DistrictSurface::CoastalSand,
            true,
        );
        assert!(
            truck.airborne,
            "fast crest over drop-off terrain must launch vehicle smoothly airborne"
        );
    }

    #[test]
    fn external_obstacle_hit_rebounds_crushes_and_triggers_trauma() {
        let mut car = FernbankVehicleMode::new(VehicleArchetype::VanguardMuscle);
        car.enter_vehicle();
        car.velocity = [0.0, 0.0, 26.0];
        let spec = car.archetype.spec();
        let front_bumper = [
            car.position[0],
            car.position[1],
            car.position[2] + spec.half_extents[2],
        ];
        let impulse = car.resolve_external_obstacle_hit(front_bumper, [0.0, 0.0, -1.0], 0.32);
        assert!(
            impulse > 10_000.0,
            "expected strong impact impulse, got {impulse}"
        );
        assert!(
            car.velocity[2] < 0.0,
            "front wall bounce must reverse forward velocity (vz={})",
            car.velocity[2]
        );
        assert!(car.damage.total_impacts > 0);
        assert!(car.damage.front_crush_peak > 0.0);
        assert!(car.camera_trauma > 0.25);
    }
}
