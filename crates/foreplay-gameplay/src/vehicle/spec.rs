//! Vehicle archetypes and their physical / visual tables.
//!
//! Mirrors `VehicleArchetype` / `VehicleArchetypeSpec`
//! (foreplay-player/src/fernbank_vehicles.rs): the three Fernbank cars with
//! their masses, body extents, suspension, drivetrain, grip and paint. The
//! table gains a derived engine (torque, final drive) so the 6-speed gearbox
//! here is a real torque path instead of the original speed-band lookup.

use crate::Surface;

/// The drivable cars.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VehicleArchetype {
    /// Low-slung twin-turbo coupe: high grip, rear wing, agile.
    #[default]
    ApexGT,
    /// Heavy V8 interceptor: torque, smoky drifts, ramming mass.
    VanguardMuscle,
    /// Lifted coastal off-roader: long travel, AWD.
    Outlander4x4,
}

impl VehicleArchetype {
    pub const ALL: [Self; 3] = [Self::ApexGT, Self::VanguardMuscle, Self::Outlander4x4];

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ApexGT => "Apex GT",
            Self::VanguardMuscle => "Vanguard V8",
            Self::Outlander4x4 => "Outlander 4x4",
        }
    }

    /// Mirrors `VehicleArchetype::spec` (fernbank_vehicles.rs).
    #[must_use]
    pub fn spec(self) -> VehicleSpec {
        match self {
            Self::ApexGT => VehicleSpec {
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
                front_drive_bias: 0.20,
                ram_resistance: 0.85,
                gear_ratios: [3.45, 2.38, 1.72, 1.30, 1.02, 0.82],
                redline_rpm: 8200.0,
                drag_area: 0.62,
                ride_offset: 0.0,
                paint: [0.82, 0.09, 0.12, 1.0],
                trim: [0.10, 0.11, 0.13, 1.0],
                stripe: None,
                rim: [0.76, 0.78, 0.82, 1.0],
                rear_wing: true,
            },
            Self::VanguardMuscle => VehicleSpec {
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
                front_drive_bias: 0.0,
                ram_resistance: 1.22,
                gear_ratios: [3.20, 2.18, 1.56, 1.18, 0.94, 0.76],
                redline_rpm: 6800.0,
                drag_area: 0.78,
                ride_offset: 0.0,
                paint: [0.07, 0.08, 0.10, 1.0],
                trim: [0.12, 0.13, 0.15, 1.0],
                stripe: Some([0.92, 0.74, 0.18, 1.0]),
                rim: [0.85, 0.68, 0.22, 1.0],
                rear_wing: false,
            },
            Self::Outlander4x4 => VehicleSpec {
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
                front_drive_bias: 0.50,
                ram_resistance: 1.30,
                gear_ratios: [3.85, 2.52, 1.78, 1.32, 1.00, 0.80],
                redline_rpm: 6200.0,
                drag_area: 1.05,
                ride_offset: 0.08,
                paint: [0.08, 0.42, 0.24, 1.0],
                trim: [0.11, 0.12, 0.13, 1.0],
                stripe: None,
                rim: [0.22, 0.24, 0.26, 1.0],
                rear_wing: false,
            },
        }
    }
}

/// Physical and visual parameters of one car.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleSpec {
    pub mass_kg: f32,
    /// Chassis box half extents (x half width, y half height, z half length).
    pub half_extents: [f32; 3],
    pub cabin_height_m: f32,
    pub wheel_radius_m: f32,
    pub wheel_width_m: f32,
    pub wheelbase_half_z: f32,
    pub track_half_x: f32,
    pub suspension_rest_m: f32,
    pub suspension_travel_m: f32,
    /// Per wheel spring rate (N/m).
    pub suspension_stiffness: f32,
    /// Per wheel damper rate (N·s/m).
    pub suspension_damping: f32,
    pub top_speed_mps: f32,
    /// Wheel force at peak torque in first gear (N).
    pub peak_drive_force_n: f32,
    /// Total brake force at the contact patches (N).
    pub brake_force_n: f32,
    pub max_steer_rad: f32,
    pub tire_grip: f32,
    /// Rear lateral grip while the handbrake is pulled.
    pub drift_grip_scale: f32,
    /// Fraction of drive torque to the front axle (0 RWD, 0.5 AWD).
    pub front_drive_bias: f32,
    /// Crush resistance multiplier.
    pub ram_resistance: f32,
    pub gear_ratios: [f32; 6],
    pub redline_rpm: f32,
    /// Cd·A (m²).
    pub drag_area: f32,
    /// Extra mount height for lifted cars (m).
    pub ride_offset: f32,
    pub paint: [f32; 4],
    pub trim: [f32; 4],
    pub stripe: Option<[f32; 4]>,
    pub rim: [f32; 4],
    pub rear_wing: bool,
}

pub const IDLE_RPM: f32 = 900.0;
pub const REVERSE_RATIO: f32 = 3.3;

impl VehicleSpec {
    /// Final drive so that top gear at redline reaches the top speed.
    #[must_use]
    pub fn final_drive(&self) -> f32 {
        let w = self.redline_rpm * std::f32::consts::TAU / 60.0;
        w * self.wheel_radius_m / (self.gear_ratios[5] * self.top_speed_mps * 1.04)
    }
    /// Peak engine torque (N·m).
    #[must_use]
    pub fn peak_torque(&self) -> f32 {
        self.peak_drive_force_n * self.wheel_radius_m / (self.gear_ratios[0] * self.final_drive())
    }
    /// Normalised torque curve (0..1) over rpm.
    #[must_use]
    pub fn torque_curve(&self, rpm: f32) -> f32 {
        let x = ((rpm - IDLE_RPM) / (self.redline_rpm - IDLE_RPM)).clamp(0.0, 1.05);
        if x > 1.0 {
            return 0.0; // limiter
        }
        let rise = 0.68 + 0.32 * (x / 0.55).min(1.0).powf(0.7);
        let fall = 1.0 - 0.35 * ((x - 0.7) / 0.3).max(0.0).powi(2);
        rise * fall
    }
    /// Wheel spin inertia (kg·m²).
    #[must_use]
    pub fn wheel_inertia(&self) -> f32 {
        0.5 * (12.0 + 30.0 * self.wheel_radius_m) * self.wheel_radius_m * self.wheel_radius_m * 1.6
    }
    /// Rigid-body inertia of the chassis box (diagonal, local).
    #[must_use]
    pub fn inertia(&self) -> [f32; 3] {
        let [x, y, z] = self.half_extents;
        let (w, h, l) = (2.0 * x, 2.0 * (y + self.cabin_height_m * 0.5), 2.0 * z);
        let m = self.mass_kg;
        [m * (h * h + l * l) / 12.0, m * (w * w + l * l) / 12.0, m * (w * w + h * h) / 12.0]
    }
}

/// Tyre friction multiplier per surface (dry asphalt = 1).
#[must_use]
pub fn surface_grip(s: Surface) -> f32 {
    match s {
        Surface::Asphalt => 1.0,
        Surface::Cobble => 0.88,
        Surface::Rock => 0.85,
        Surface::Dirt => 0.72,
        Surface::Grass => 0.62,
        Surface::Sand => 0.55,
        Surface::Shallows => 0.45,
    }
}

/// Rolling resistance coefficient per surface.
#[must_use]
pub fn surface_rolling(s: Surface) -> f32 {
    match s {
        Surface::Asphalt => 0.013,
        Surface::Cobble => 0.02,
        Surface::Rock => 0.025,
        Surface::Dirt => 0.04,
        Surface::Grass => 0.06,
        Surface::Sand => 0.14,
        Surface::Shallows => 0.18,
    }
}
