//! AAA Just Cause / Far Cry / Battlefield-class **Wingsuit, Parachute & Aerial Combat
//! Aerodynamics** controller.
//!
//! Clean-room, zero-`unsafe`, rollback-deterministic aerial flight simulation implementing:
//! - [`AerodynamicPolar`]: Physically-based ram-air wingsuit lift/drag polars with linear lift
//!   slope up to stall (~22°), smooth post-stall flow-separation drop, parasitic + induced drag
//!   (`Cd0 + Cl^2 / (pi * AR * e)`), and `~2.8:1` peak glide ratio at optimal angle of attack.
//! - [`WingsuitAerialController`]:
//!   - **Freefall → Wingsuit Deploy**: Smooth momentum-preserving aerodynamic transition; steep
//!     dives build speed up to `72 m/s`, pull-ups convert kinetic energy into climb, and banked
//!     roll turns coordinate yaw smoothly without lateral slip or nausea.
//!   - **Wind-Shear Turbulence**: Deterministic 3D altitude-shear and gusting eddy field.
//!   - **Parachute Deploy, Flare & 1P Aerial Combat**: High-drag canopy deceleration to `~4.8 m/s`
//!     terminal sink, landing flare slowing sink to `< 1.8 m/s` for zero-damage touchdown, and
//!     full 1P weapon aiming/firing while descending under canopy.
//!   - **Grapple Reel-In Boost**: Mid-air terrain/cliff anchor sling-boost that builds airspeed
//!     while skimming terrain and cleanly releases back into wingsuit glide.
//!   - **1P Immersion Outputs ([`AerialCameraAudioCue`])**: Dynamic wide-angle speed-FOV
//!     (`90° -> 114°`), subtle high-speed fisheye boost, camera roll banking, near-stall airframe
//!     buffeting vibration, and wind-rush / canopy-flap / grapple-winch audio gains.
//!   - **Canonical FNV-1a `state_digest()`**: Bit-exact 120 Hz determinism verification.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::PI;

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

const GRAVITY_MPS2: f32 = 9.81;
const AIR_DENSITY_KG_M3: f32 = 1.225;

mod serde_opt_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<Vec3>, s: S) -> Result<S::Ok, S::Error> {
        v.map(|p| [p.x, p.y, p.z]).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec3>, D::Error> {
        let opt = Option::<[f32; 3]>::deserialize(d)?;
        Ok(opt.map(|[x, y, z]| Vec3::new(x, y, z)))
    }
}

/// Active flight / locomotion regime for [`WingsuitAerialController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AerialMode {
    /// Standing or sliding to a stop on solid terrain.
    Grounded,
    /// Unpowered skydiving descent prior to wingsuit or parachute deployment.
    Freefall,
    /// Ram-air wingsuit flight with lift/drag polars and dive-to-climb energy exchange.
    Wingsuit,
    /// High-drag ram-air parachute canopy with landing flare and 1P weapon aiming/firing.
    Parachute,
    /// Mid-air grapple reel-in sling-boost toward a terrain or cliff anchor point.
    GrappleBoost,
}

impl AerialMode {
    /// Stable numeric discriminant for canonical FNV-1a hashing.
    #[must_use]
    pub const fn discriminant(self) -> u8 {
        match self {
            Self::Grounded => 0,
            Self::Freefall => 1,
            Self::Wingsuit => 2,
            Self::Parachute => 3,
            Self::GrappleBoost => 4,
        }
    }
}

/// Physically-based wingsuit lift & drag polar model.
///
/// Models a low-aspect-ratio cambered ram-air wingsuit:
/// - Linear lift slope up to `stall_angle_rad` (~22°), followed by a smooth post-stall drop
///   as flow separates over the upper wing surface.
/// - Total drag `Cd(alpha) = cd0 + Cl^2 / (pi * AR * e) + cd_post_stall(alpha)`.
/// - Default parameters achieve a peak glide ratio (`L/D`) of `~2.80:1` at optimal AoA.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AerodynamicPolar {
    /// Zero-lift angle of attack (radians, slightly negative for a cambered ram-air suit).
    pub zero_lift_aoa_rad: f32,
    /// Linear lift-curve slope `dCl / d(alpha)` below stall (per radian).
    pub lift_slope_per_rad: f32,
    /// Stall angle of attack (radians, ~22° = 0.384 rad).
    pub stall_angle_rad: f32,
    /// Smooth post-stall decay rate controlling how rapidly lift drops past stall.
    pub post_stall_decay: f32,
    /// Zero-lift parasitic drag coefficient `Cd0`.
    pub cd0: f32,
    /// Effective wingsuit aspect ratio `AR = b^2 / S`.
    pub aspect_ratio: f32,
    /// Oswald span efficiency factor `e` (`0.0 < e <= 1.0`).
    pub oswald_efficiency: f32,
    /// Additional separated-flow pressure drag coefficient deep into stall.
    pub post_stall_drag_coeff: f32,
}

impl Default for AerodynamicPolar {
    fn default() -> Self {
        Self {
            zero_lift_aoa_rad: -3.0_f32.to_radians(),
            lift_slope_per_rad: 2.65,
            stall_angle_rad: 22.0_f32.to_radians(),
            post_stall_decay: 3.4,
            cd0: 0.16,
            aspect_ratio: 2.0,
            oswald_efficiency: 0.80,
            post_stall_drag_coeff: 0.95,
        }
    }
}

impl AerodynamicPolar {
    /// Evaluates lift coefficient `Cl(alpha_rad)`.
    ///
    /// Linear in `(alpha_rad - zero_lift_aoa_rad)` up to `stall_angle_rad`, then transitions
    /// smoothly into a post-stall decay curve without discontinuities.
    #[must_use]
    pub fn lift_coeff(&self, alpha_rad: f32) -> f32 {
        let clamped = alpha_rad.clamp(-PI * 0.5, PI * 0.5);
        let eff = clamped - self.zero_lift_aoa_rad;
        let stall_eff = (self.stall_angle_rad - self.zero_lift_aoa_rad).max(0.05);

        let abs_eff = eff.abs();
        if abs_eff <= stall_eff {
            self.lift_slope_per_rad * eff
        } else {
            let sign = eff.signum();
            let cl_peak = self.lift_slope_per_rad * stall_eff;
            let excess = abs_eff - stall_eff;
            // Smooth exponential drop toward separated flat-plate lift while staying C0/C1 smooth
            // near the stall peak.
            let decay = (-self.post_stall_decay * excess * excess).exp();
            let separated = 0.85 * (2.0 * abs_eff).sin().max(0.0);
            sign * (cl_peak * decay + separated * (1.0 - decay))
        }
    }

    /// Evaluates total drag coefficient `Cd(alpha_rad)`:
    /// parasitic `Cd0` + induced `Cl^2 / (pi * AR * e)` + post-stall separation drag.
    #[must_use]
    pub fn drag_coeff(&self, alpha_rad: f32) -> f32 {
        let clamped = alpha_rad.clamp(-PI * 0.5, PI * 0.5);
        let cl = self.lift_coeff(clamped);
        let denom = (PI * self.aspect_ratio * self.oswald_efficiency).max(0.1);
        let induced = (cl * cl) / denom;

        let eff = (clamped - self.zero_lift_aoa_rad).abs();
        let stall_eff = (self.stall_angle_rad - self.zero_lift_aoa_rad).max(0.05);
        let post_stall = if eff > stall_eff {
            let excess = eff - stall_eff;
            let s = excess.sin();
            self.post_stall_drag_coeff * s * s
        } else {
            0.0
        };

        (self.cd0 + induced + post_stall).max(0.02)
    }

    /// Aerodynamic glide ratio `L / D = Cl / Cd` at the given angle of attack.
    #[must_use]
    pub fn glide_ratio(&self, alpha_rad: f32) -> f32 {
        let cd = self.drag_coeff(alpha_rad);
        self.lift_coeff(alpha_rad) / cd.max(1e-4)
    }

    /// Returns the angle of attack (radians) that maximizes `L / D` in the attached-flow regime.
    #[must_use]
    pub fn optimal_aoa_rad(&self) -> f32 {
        // Maximum L/D occurs when induced drag equals parasitic drag:
        // Cl* = sqrt(Cd0 * pi * AR * e)
        let cl_star = (self.cd0 * PI * self.aspect_ratio * self.oswald_efficiency)
            .max(0.0)
            .sqrt();
        let alpha_star = self.zero_lift_aoa_rad + cl_star / self.lift_slope_per_rad.max(0.1);
        alpha_star.clamp(self.zero_lift_aoa_rad, self.stall_angle_rad)
    }

    /// Normalized proximity to stall in `[0.0, 1.0]`.
    ///
    /// Begins rising past 75% of the stall angle and reaches `1.0` at or beyond stall.
    #[must_use]
    pub fn stall_proximity(&self, alpha_rad: f32) -> f32 {
        let eff = (alpha_rad - self.zero_lift_aoa_rad).max(0.0);
        let stall_eff = (self.stall_angle_rad - self.zero_lift_aoa_rad).max(0.05);
        let ratio = eff / stall_eff;
        ((ratio - 0.72) / 0.28).clamp(0.0, 1.0)
    }
}

/// Deterministic 3D wind-shear and atmospheric turbulence configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindShearConfig {
    /// Ambient horizontal wind vector at sea level (m/s).
    #[serde(with = "crate::serde_vec3")]
    pub base_wind_mps: Vec3,
    /// Additional horizontal wind shear per 100 m of altitude (m/s per 100 m).
    #[serde(with = "crate::serde_vec3")]
    pub altitude_shear_per_100m: Vec3,
    /// Peak amplitude of deterministic turbulent gust eddies (m/s).
    pub turbulence_amplitude_mps: f32,
    /// Spatial frequency of turbulent eddies (radians per meter).
    pub spatial_frequency: f32,
    /// Temporal gust evolution frequency (radians per second).
    pub temporal_frequency: f32,
}

impl Default for WindShearConfig {
    fn default() -> Self {
        Self {
            base_wind_mps: Vec3::new(1.2, 0.0, -0.5),
            altitude_shear_per_100m: Vec3::new(1.5, 0.0, 0.8),
            turbulence_amplitude_mps: 1.4,
            spatial_frequency: 0.035,
            temporal_frequency: 0.9,
        }
    }
}

impl WindShearConfig {
    /// Zero wind / calm air preset useful for isolating pure aerodynamic tests.
    #[must_use]
    pub fn calm() -> Self {
        Self {
            base_wind_mps: Vec3::ZERO,
            altitude_shear_per_100m: Vec3::ZERO,
            turbulence_amplitude_mps: 0.0,
            spatial_frequency: 0.0,
            temporal_frequency: 0.0,
        }
    }

    /// Evaluates the deterministic wind velocity vector (m/s) and local turbulence intensity
    /// (`0.0..=1.0`) at the given world position and simulation time.
    #[must_use]
    pub fn sample(&self, position: Vec3, time_s: f32) -> (Vec3, f32) {
        let alt_factor = (position.y.max(0.0) / 100.0).min(15.0);
        let shear = self.base_wind_mps + self.altitude_shear_per_100m * alt_factor;

        if self.turbulence_amplitude_mps <= 0.0 {
            return (shear, 0.0);
        }

        let k = self.spatial_frequency;
        let w = self.temporal_frequency;
        let px = position.x * k;
        let py = position.y * k * 1.3;
        let pz = position.z * k;
        let t = time_s * w;

        let gx = (px + t).sin() * (pz * 0.7 - t * 0.6).cos();
        let gy = 0.45 * (py * 1.1 + t * 1.3).sin() * (px * 0.5 + pz * 0.5).cos();
        let gz = (pz - t * 0.8).cos() * (py * 0.8 + t * 0.5).sin();

        let gust = Vec3::new(gx, gy, gz) * self.turbulence_amplitude_mps;
        let intensity = (gust.length() / self.turbulence_amplitude_mps.max(1e-4)).clamp(0.0, 1.0);
        (shear + gust, intensity)
    }
}

/// Tuning parameters for [`WingsuitAerialController`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WingsuitAerialConfig {
    /// Pilot + gear mass (kg).
    pub pilot_mass_kg: f32,
    /// Effective wingsuit planform area (m²).
    pub wing_area_m2: f32,
    /// Aerodynamic lift/drag polar for wingsuit flight.
    pub polar: AerodynamicPolar,
    /// Atmospheric wind-shear & turbulence configuration.
    pub wind: WindShearConfig,
    /// Maximum wingsuit dive airspeed (m/s).
    pub max_wingsuit_speed_mps: f32,
    /// Belly-to-earth freefall terminal velocity (m/s).
    pub freefall_terminal_speed_mps: f32,
    /// Wingsuit deployment blend duration (seconds).
    pub wingsuit_deploy_duration_s: f32,
    /// Maximum wingsuit bank roll angle (radians).
    pub max_bank_roll_rad: f32,
    /// Maximum wingsuit nose-up pitch angle (radians).
    pub max_pitch_up_rad: f32,
    /// Maximum wingsuit nose-down dive pitch angle (radians).
    pub max_pitch_down_rad: f32,
    /// Pitch angular control rate (rad/s).
    pub pitch_rate_rad_s: f32,
    /// Roll angular control rate (rad/s).
    pub roll_rate_rad_s: f32,
    /// Parachute canopy inflation duration (seconds).
    pub parachute_deploy_duration_s: f32,
    /// Steady-state canopy sink speed without flare (m/s, `~4.8 m/s`).
    pub parachute_terminal_sink_mps: f32,
    /// Target sink speed during full landing flare (m/s, `< 1.8 m/s`).
    pub parachute_flare_sink_mps: f32,
    /// Steady forward cruise speed under parachute canopy (m/s).
    pub parachute_cruise_speed_mps: f32,
    /// Maximum safe touchdown sink rate with zero fall damage (m/s).
    pub safe_touchdown_sink_mps: f32,
    /// Fall damage multiplier per m/s above `safe_touchdown_sink_mps`.
    pub fall_damage_per_mps: f32,
    /// Maximum grapple anchor range (meters).
    pub grapple_max_range_m: f32,
    /// Grapple winch reel-in acceleration (m/s²).
    pub grapple_reel_accel_mps2: f32,
    /// Upward terrain-skim clearance lift applied during grapple boost (m/s²).
    pub grapple_skim_lift_mps2: f32,
    /// Distance to anchor at which grapple auto-releases into wingsuit glide (meters).
    pub grapple_release_distance_m: f32,
    /// Maximum continuous grapple reel-in duration (seconds).
    pub grapple_max_duration_s: f32,
    /// Cooldown between grapple launches (seconds).
    pub grapple_cooldown_s: f32,
    /// Base first-person horizontal FOV at low speed (degrees).
    pub base_fov_deg: f32,
    /// Maximum wide-angle speed-FOV at peak dive/grapple airspeed (degrees).
    pub max_fov_deg: f32,
}

impl Default for WingsuitAerialConfig {
    fn default() -> Self {
        Self {
            pilot_mass_kg: 80.0,
            wing_area_m2: 2.25,
            polar: AerodynamicPolar::default(),
            wind: WindShearConfig::default(),
            max_wingsuit_speed_mps: 72.0,
            freefall_terminal_speed_mps: 54.0,
            wingsuit_deploy_duration_s: 0.35,
            max_bank_roll_rad: 52.0_f32.to_radians(),
            max_pitch_up_rad: 55.0_f32.to_radians(),
            max_pitch_down_rad: -68.0_f32.to_radians(),
            pitch_rate_rad_s: 2.2,
            roll_rate_rad_s: 3.1,
            parachute_deploy_duration_s: 0.65,
            parachute_terminal_sink_mps: 4.8,
            parachute_flare_sink_mps: 1.25,
            parachute_cruise_speed_mps: 7.5,
            safe_touchdown_sink_mps: 2.6,
            fall_damage_per_mps: 12.0,
            grapple_max_range_m: 120.0,
            grapple_reel_accel_mps2: 42.0,
            grapple_skim_lift_mps2: 11.5,
            grapple_release_distance_m: 10.0,
            grapple_max_duration_s: 2.4,
            grapple_cooldown_s: 1.5,
            base_fov_deg: 90.0,
            max_fov_deg: 114.0,
        }
    }
}

/// Per-tick player & environment inputs fed into [`WingsuitAerialController::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AerialInput {
    /// Pitch control stick/axis (`-1.0` = dive nose down, `+1.0` = pull up / climb).
    pub pitch_input: f32,
    /// Bank / turn control axis (`-1.0` = bank left, `+1.0` = bank right).
    pub roll_input: f32,
    /// Optional yaw trim / rudder input (`-1.0..=1.0`, primarily used in parachute or freefall).
    pub yaw_input: f32,
    /// Edge-triggered request to deploy the wingsuit (from freefall or parachute cut-away).
    pub deploy_wingsuit: bool,
    /// Edge-triggered request to deploy the parachute canopy.
    pub deploy_parachute: bool,
    /// Held input to pull parachute landing flare brakes.
    pub flare_held: bool,
    /// World-space target point when firing the mid-air grapple hook this tick.
    #[serde(with = "serde_opt_vec3")]
    pub grapple_fire_anchor: Option<Vec3>,
    /// Edge-triggered request to manually release an active grapple cable.
    pub grapple_release: bool,
    /// Held input to aim 1P weapon (active during parachute descent & grounded).
    pub weapon_aim_held: bool,
    /// Edge-triggered input to fire 1P weapon (active during parachute descent & grounded).
    pub weapon_fire_pressed: bool,
    /// Terrain height directly beneath the pilot (meters, Y-up).
    pub ground_height_m: f32,
}

impl Default for AerialInput {
    fn default() -> Self {
        Self {
            pitch_input: 0.0,
            roll_input: 0.0,
            yaw_input: 0.0,
            deploy_wingsuit: false,
            deploy_parachute: false,
            flare_held: false,
            grapple_fire_anchor: None,
            grapple_release: false,
            weapon_aim_held: false,
            weapon_fire_pressed: false,
            ground_height_m: 0.0,
        }
    }
}

/// First-person camera and audio immersion cues emitted each simulation tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AerialCameraAudioCue {
    /// Dynamic wide-angle speed-FOV in degrees (`90.0° -> 114.0°`).
    pub fov_deg: f32,
    /// Subtle peripheral fisheye distortion intensity at high airspeed (`0.0..=0.20`).
    pub fisheye_boost: f32,
    /// First-person camera roll banking angle in degrees (positive = right bank).
    pub camera_roll_deg: f32,
    /// Airframe buffeting / shake intensity (`0.0..=1.0`) near stall, high-G, or turbulence.
    pub buffeting_intensity: f32,
    /// True when wingsuit AoA is approaching or exceeding the stall angle.
    pub stall_warning: bool,
    /// Continuous aerodynamic wind-rush audio gain (`0.0..=1.0`).
    pub wind_rush_gain: f32,
    /// Parachute fabric flutter & canopy-flap audio gain (`0.0..=1.0`).
    pub canopy_flap_gain: f32,
    /// Grapple reel-in winch & cable-tension audio gain (`0.0..=1.0`).
    pub grapple_winch_gain: f32,
}

impl Default for AerialCameraAudioCue {
    fn default() -> Self {
        Self {
            fov_deg: 90.0,
            fisheye_boost: 0.0,
            camera_roll_deg: 0.0,
            buffeting_intensity: 0.0,
            stall_warning: false,
            wind_rush_gain: 0.0,
            canopy_flap_gain: 0.0,
            grapple_winch_gain: 0.0,
        }
    }
}

/// Per-tick telemetry & event summary returned by [`WingsuitAerialController::tick`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AerialTickOutput {
    /// Active mode at the end of this tick.
    pub mode: AerialMode,
    /// True airspeed relative to the local wind field (m/s).
    pub airspeed_mps: f32,
    /// Instantaneous angle of attack (radians).
    pub aoa_rad: f32,
    /// Instantaneous lift-to-drag glide ratio (meaningful in `Wingsuit` mode).
    pub glide_ratio: f32,
    /// Vertical sink rate (positive downward, negative when climbing, m/s).
    pub sink_rate_mps: f32,
    /// True if 1P weapon aiming is permitted in the current flight state.
    pub can_aim_weapon: bool,
    /// True if a 1P weapon shot was fired this tick (e.g., while descending under parachute).
    pub weapon_fired: bool,
    /// Weapon aim stability factor (`0.0..=1.0`) accounting for canopy swing and flare.
    pub weapon_aim_stability: f32,
    /// True on the exact tick the pilot touches down on terrain.
    pub touched_down: bool,
    /// True if touchdown occurred within the zero-damage soft landing sink threshold.
    pub soft_landing: bool,
    /// Fall damage incurred on touchdown (`0.0` for soft landings or non-touchdown ticks).
    pub touchdown_damage: f32,
    /// 1P camera FOV/roll/buffeting and wind/canopy/grapple audio cues.
    pub cue: AerialCameraAudioCue,
}

/// Deterministic Wingsuit, Parachute & Aerial Combat Aerodynamics controller.
///
/// Right-handed Y-up coordinate system (`+Y` up, `yaw = 0` faces `+Z`, `+roll` banks right and
/// turns yaw toward `+X`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Component)]
pub struct WingsuitAerialController {
    /// Immutable aerodynamic & control tuning configuration.
    pub config: WingsuitAerialConfig,
    /// Current flight regime.
    pub mode: AerialMode,
    /// World-space pilot position (meters, Y-up).
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    /// World-space pilot velocity (m/s).
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Heading yaw angle in radians (`0` = `+Z`, positive turns right toward `+X`).
    pub yaw_rad: f32,
    /// Body pitch angle in radians (positive = nose up, negative = dive nose down).
    pub pitch_rad: f32,
    /// Body bank roll angle in radians (positive = right wing down).
    pub roll_rad: f32,
    /// Wingsuit deployment blend progress (`0.0..=1.0`).
    pub wingsuit_deploy_alpha: f32,
    /// Parachute canopy inflation progress (`0.0..=1.0`).
    pub canopy_deploy_alpha: f32,
    /// Parachute landing flare blend (`0.0..=1.0`).
    pub flare_alpha: f32,
    /// Active grapple anchor point when in [`AerialMode::GrappleBoost`].
    #[serde(with = "serde_opt_vec3")]
    pub grapple_anchor: Option<Vec3>,
    /// Elapsed time on the active grapple reel-in (seconds).
    pub grapple_elapsed_s: f32,
    /// Remaining cooldown before the grapple can fire again (seconds).
    pub grapple_cooldown_remaining_s: f32,
    /// Most recent aerodynamic angle of attack (radians).
    pub last_aoa_rad: f32,
    /// Most recent true airspeed (m/s).
    pub last_airspeed_mps: f32,
    /// Most recent 1P camera & audio cues (smoothed across ticks).
    pub last_cue: AerialCameraAudioCue,
    /// Cumulative simulation time (seconds).
    pub sim_time_s: f32,
    /// Monotonic simulation tick counter.
    pub tick_count: u64,
}

impl Default for WingsuitAerialController {
    fn default() -> Self {
        Self::new(WingsuitAerialConfig::default())
    }
}

impl WingsuitAerialController {
    /// Creates a grounded controller with the given configuration.
    #[must_use]
    pub fn new(config: WingsuitAerialConfig) -> Self {
        let base_fov = config.base_fov_deg;
        Self {
            config,
            mode: AerialMode::Grounded,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            roll_rad: 0.0,
            wingsuit_deploy_alpha: 0.0,
            canopy_deploy_alpha: 0.0,
            flare_alpha: 0.0,
            grapple_anchor: None,
            grapple_elapsed_s: 0.0,
            grapple_cooldown_remaining_s: 0.0,
            last_aoa_rad: 0.0,
            last_airspeed_mps: 0.0,
            last_cue: AerialCameraAudioCue {
                fov_deg: base_fov,
                ..AerialCameraAudioCue::default()
            },
            sim_time_s: 0.0,
            tick_count: 0,
        }
    }

    /// Initializes the controller directly in an airborne state (e.g. jumping from an aircraft or
    /// cliff) with the specified mode, position, velocity, and heading.
    #[must_use]
    pub fn airborne(
        config: WingsuitAerialConfig,
        mode: AerialMode,
        position: Vec3,
        velocity: Vec3,
        yaw_rad: f32,
        pitch_rad: f32,
    ) -> Self {
        let mut ctrl = Self::new(config);
        ctrl.mode = mode;
        ctrl.position = position;
        ctrl.velocity = velocity;
        ctrl.yaw_rad = wrap_angle_rad(yaw_rad);
        ctrl.pitch_rad = pitch_rad.clamp(config.max_pitch_down_rad, config.max_pitch_up_rad);
        ctrl.wingsuit_deploy_alpha = if matches!(mode, AerialMode::Wingsuit) {
            1.0
        } else {
            0.0
        };
        ctrl.canopy_deploy_alpha = if matches!(mode, AerialMode::Parachute) {
            1.0
        } else {
            0.0
        };
        ctrl.last_airspeed_mps = velocity.length();
        ctrl
    }

    /// Returns the unit forward vector of the pilot's body in world space.
    #[must_use]
    pub fn body_forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let (sp, cp) = self.pitch_rad.sin_cos();
        Vec3::new(sy * cp, sp, cy * cp)
    }

    /// Returns `(forward, wing_right, wing_up)` orthonormal basis vectors of the banked body.
    #[must_use]
    pub fn body_basis(&self) -> (Vec3, Vec3, Vec3) {
        let (sy, cy) = self.yaw_rad.sin_cos();
        let (sp, cp) = self.pitch_rad.sin_cos();
        let (sr, cr) = self.roll_rad.sin_cos();

        let forward = Vec3::new(sy * cp, sp, cy * cp);
        let right_unbanked = Vec3::new(cy, 0.0, -sy);
        let up_unbanked = Vec3::new(-sy * sp, cp, -cy * sp);

        let wing_right = right_unbanked * cr - up_unbanked * sr;
        let wing_up = up_unbanked * cr + right_unbanked * sr;
        (forward, wing_right, wing_up)
    }

    /// True if 1P weapon aiming and firing are allowed in the current flight state.
    #[must_use]
    pub fn can_aim_weapon(&self) -> bool {
        match self.mode {
            AerialMode::Grounded => true,
            AerialMode::Parachute => self.canopy_deploy_alpha >= 0.35,
            AerialMode::Freefall | AerialMode::Wingsuit | AerialMode::GrappleBoost => false,
        }
    }

    /// Advances the aerial flight simulation by one fixed step `dt` (seconds).
    pub fn tick(&mut self, dt: f32, input: AerialInput) -> AerialTickOutput {
        if dt <= 0.0 || !dt.is_finite() {
            return AerialTickOutput {
                mode: self.mode,
                airspeed_mps: self.last_airspeed_mps,
                aoa_rad: self.last_aoa_rad,
                glide_ratio: 0.0,
                sink_rate_mps: -self.velocity.y,
                can_aim_weapon: self.can_aim_weapon(),
                weapon_fired: false,
                weapon_aim_stability: 0.0,
                touched_down: false,
                soft_landing: false,
                touchdown_damage: 0.0,
                cue: self.last_cue,
            };
        }

        let pitch_in = input.pitch_input.clamp(-1.0, 1.0);
        let roll_in = input.roll_input.clamp(-1.0, 1.0);
        let yaw_in = input.yaw_input.clamp(-1.0, 1.0);

        self.sim_time_s += dt;
        self.tick_count = self.tick_count.wrapping_add(1);
        self.grapple_cooldown_remaining_s = (self.grapple_cooldown_remaining_s - dt).max(0.0);

        // 1. Handle explicit mode transitions.
        self.handle_mode_transitions(&input);

        // 2. Sample deterministic wind shear & turbulence at current position.
        let (wind_vel, turbulence_intensity) =
            self.config.wind.sample(self.position, self.sim_time_s);

        // 3. Step mode-specific aerodynamics & kinematics.
        let (aoa_rad, glide_ratio, stall_proximity, inflation_shock) = match self.mode {
            AerialMode::Grounded => {
                self.step_grounded(dt, input.ground_height_m);
                (0.0, 0.0, 0.0, 0.0)
            }
            AerialMode::Freefall => {
                self.step_freefall(dt, pitch_in, roll_in, yaw_in, wind_vel);
                (0.0, 0.0, 0.0, 0.0)
            }
            AerialMode::Wingsuit => self.step_wingsuit(dt, pitch_in, roll_in, wind_vel),
            AerialMode::Parachute => {
                let shock =
                    self.step_parachute(dt, pitch_in, roll_in, yaw_in, input.flare_held, wind_vel);
                (0.0, 0.0, 0.0, shock)
            }
            AerialMode::GrappleBoost => {
                self.step_grapple_boost(dt, pitch_in, roll_in, input.grapple_release, wind_vel);
                (0.0, 0.0, 0.0, 0.0)
            }
        };

        // 4. Integrate position.
        self.position += self.velocity * dt;

        // 5. Terrain touchdown & soft-landing check.
        let (touched_down, soft_landing, touchdown_damage) =
            self.resolve_ground_contact(input.ground_height_m);

        // 6. Compute airspeed, 1P weapon combat availability, and camera/audio immersion cues.
        let airspeed_mps = (self.velocity - wind_vel).length();
        self.last_aoa_rad = aoa_rad;
        self.last_airspeed_mps = airspeed_mps;

        let can_aim = self.can_aim_weapon();
        let weapon_fired = can_aim && input.weapon_fire_pressed;
        let weapon_aim_stability = if !can_aim {
            0.0
        } else if self.mode == AerialMode::Grounded {
            1.0
        } else {
            // Under parachute canopy: stable enough for crisp 1P shots, slightly perturbed by
            // flare, turn banking, and wind turbulence.
            let swing_penalty = (self.roll_rad.abs() / 0.5).min(0.25);
            let flare_penalty = 0.12 * self.flare_alpha;
            let turb_penalty = 0.15 * turbulence_intensity;
            let ads_bonus = if input.weapon_aim_held { 0.10 } else { 0.0 };
            (0.88 - swing_penalty - flare_penalty - turb_penalty + ads_bonus).clamp(0.35, 1.0)
        };

        let cue = self.update_camera_audio_cue(
            dt,
            airspeed_mps,
            stall_proximity,
            turbulence_intensity,
            inflation_shock,
        );
        self.last_cue = cue;

        AerialTickOutput {
            mode: self.mode,
            airspeed_mps,
            aoa_rad,
            glide_ratio,
            sink_rate_mps: -self.velocity.y,
            can_aim_weapon: can_aim,
            weapon_fired,
            weapon_aim_stability,
            touched_down,
            soft_landing,
            touchdown_damage,
            cue,
        }
    }

    fn handle_mode_transitions(&mut self, input: &AerialInput) {
        // Stepping off a cliff from Grounded enters Freefall automatically.
        if self.mode == AerialMode::Grounded && self.position.y > input.ground_height_m + 1.5 {
            self.mode = AerialMode::Freefall;
        }

        // Grapple fire takes priority while airborne when anchor is in range & off cooldown.
        if let Some(anchor) = input.grapple_fire_anchor
            && self.mode != AerialMode::Grounded
            && self.mode != AerialMode::GrappleBoost
            && self.grapple_cooldown_remaining_s <= 0.0
        {
            let dist = (anchor - self.position).length();
            if dist > self.config.grapple_release_distance_m
                && dist <= self.config.grapple_max_range_m
            {
                self.mode = AerialMode::GrappleBoost;
                self.grapple_anchor = Some(anchor);
                self.grapple_elapsed_s = 0.0;
                self.canopy_deploy_alpha = 0.0;
                self.flare_alpha = 0.0;
                self.wingsuit_deploy_alpha = self.wingsuit_deploy_alpha.max(0.5);
                return;
            }
        }

        // Parachute deploy from Freefall, Wingsuit, or GrappleBoost.
        if input.deploy_parachute
            && matches!(
                self.mode,
                AerialMode::Freefall | AerialMode::Wingsuit | AerialMode::GrappleBoost
            )
        {
            self.mode = AerialMode::Parachute;
            self.canopy_deploy_alpha = 0.0;
            self.flare_alpha = 0.0;
            self.grapple_anchor = None;
            return;
        }

        // Wingsuit deploy from Freefall (or cut-away from Parachute).
        if input.deploy_wingsuit
            && matches!(self.mode, AerialMode::Freefall | AerialMode::Parachute)
        {
            let speed = self.velocity.length();
            if speed > 2.0 {
                // Align heading with current horizontal velocity so deployment preserves momentum
                // smoothly without a sudden snap.
                let horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
                if horiz.length_squared() > 1.0 {
                    self.yaw_rad = horiz.x.atan2(horiz.z);
                }
                let flight_pitch = (self.velocity.y / speed).clamp(-1.0, 1.0).asin();
                self.pitch_rad = (flight_pitch + self.config.polar.optimal_aoa_rad())
                    .clamp(self.config.max_pitch_down_rad, self.config.max_pitch_up_rad);
            }
            self.mode = AerialMode::Wingsuit;
            self.wingsuit_deploy_alpha = 0.0;
            self.canopy_deploy_alpha = 0.0;
            self.flare_alpha = 0.0;
        }
    }

    fn step_grounded(&mut self, dt: f32, ground_height_m: f32) {
        self.position.y = ground_height_m;
        self.velocity.y = 0.0;
        let decel = (-8.0 * dt).exp();
        self.velocity.x *= decel;
        self.velocity.z *= decel;
        self.roll_rad *= (-10.0 * dt).exp();
        self.pitch_rad *= (-10.0 * dt).exp();
        self.wingsuit_deploy_alpha = 0.0;
        self.canopy_deploy_alpha = 0.0;
        self.flare_alpha = 0.0;
    }

    fn step_freefall(&mut self, dt: f32, pitch_in: f32, roll_in: f32, yaw_in: f32, wind_vel: Vec3) {
        // Skydiving orientation and air-steering.
        self.yaw_rad = wrap_angle_rad(self.yaw_rad + (yaw_in * 1.4 + roll_in * 0.8) * dt);
        let target_pitch = -0.35 + pitch_in * 0.65;
        self.pitch_rad = approach_exp(self.pitch_rad, target_pitch, 4.0, dt);
        self.roll_rad = approach_exp(self.roll_rad, roll_in * 0.45, 5.0, dt);

        let v_air = self.velocity - wind_vel;
        let speed = v_air.length();

        // Quadratic drag tuned to freefall terminal speed (54 m/s belly-to-earth).
        let drag_k = GRAVITY_MPS2 / (self.config.freefall_terminal_speed_mps.max(10.0).powi(2));
        let drag_accel = if speed > 1e-4 {
            -v_air * (drag_k * speed)
        } else {
            Vec3::ZERO
        };

        // Modest horizontal body-tracking thrust in freefall.
        let (sy, cy) = self.yaw_rad.sin_cos();
        let fwd_xz = Vec3::new(sy, 0.0, cy);
        let right_xz = Vec3::new(cy, 0.0, -sy);
        let track_accel =
            (fwd_xz * (-pitch_in * 6.0) + right_xz * (roll_in * 5.0)).clamp_length_max(7.5);

        let accel = Vec3::new(0.0, -GRAVITY_MPS2, 0.0) + drag_accel + track_accel;
        self.velocity += accel * dt;
    }

    fn step_wingsuit(
        &mut self,
        dt: f32,
        pitch_in: f32,
        roll_in: f32,
        wind_vel: Vec3,
    ) -> (f32, f32, f32, f32) {
        // Smoothly finish wingsuit inflation after deploy.
        let deploy_rate = 1.0 / self.config.wingsuit_deploy_duration_s.max(0.05);
        self.wingsuit_deploy_alpha = (self.wingsuit_deploy_alpha + deploy_rate * dt).min(1.0);

        // Longitudinal aerodynamic pitch trim (weathercock stability + pilot AoA authority):
        // - Neutral stick (pitch_in = 0) trims near optimal glide AoA (~2.8:1 L/D).
        // - Pulling up (pitch_in > 0) commands higher AoA up to & slightly past stall (~28 deg)
        //   for high-G dive-to-climb zoom pullouts and realistic stall warning/buffeting.
        // - Pushing down (pitch_in < 0) pitches smoothly into a tucked high-speed dive.
        let speed_now = self.velocity.length();
        let flight_pitch = if speed_now > 1.0 {
            (self.velocity.y / speed_now).clamp(-1.0, 1.0).asin()
        } else {
            self.pitch_rad
        };
        let opt_aoa = self.config.polar.optimal_aoa_rad();
        let stall_aoa = self.config.polar.stall_angle_rad;
        let target_pitch = if pitch_in >= 0.0 {
            let desired_aoa = if pitch_in <= 0.8 {
                lerp(opt_aoa, stall_aoa, pitch_in / 0.8)
            } else {
                lerp(
                    stall_aoa,
                    stall_aoa + 6.5_f32.to_radians(),
                    (pitch_in - 0.8) / 0.2,
                )
            };
            (flight_pitch + desired_aoa)
                .clamp(self.config.max_pitch_down_rad, self.config.max_pitch_up_rad)
        } else {
            let dive_alpha = -pitch_in;
            lerp(
                (flight_pitch + opt_aoa)
                    .clamp(self.config.max_pitch_down_rad, self.config.max_pitch_up_rad),
                self.config.max_pitch_down_rad,
                dive_alpha,
            )
        };
        self.pitch_rad = approach_exp(
            self.pitch_rad,
            target_pitch,
            self.config.pitch_rate_rad_s * 2.4,
            dt,
        );
        let target_roll = roll_in * self.config.max_bank_roll_rad;
        self.roll_rad = approach_exp(
            self.roll_rad,
            target_roll,
            self.config.roll_rate_rad_s * 2.2,
            dt,
        );

        let (forward, wing_right, wing_up) = self.body_basis();
        let v_air = self.velocity - wind_vel;
        let airspeed = v_air.length();

        let (aoa_rad, glide_ratio, stall_prox) = if airspeed > 0.5 {
            let vel_dir = v_air / airspeed;
            let v_fwd = v_air.dot(forward);
            let v_up = v_air.dot(wing_up);
            let v_side = v_air.dot(wing_right);

            // Angle of attack in the body's symmetry plane.
            let aoa = (-v_up).atan2(v_fwd.max(0.5));
            let polar = &self.config.polar;

            // A flexible ram-air wingsuit streamlines/luffs when pitched steeply nose-down
            // rather than stalling inverted; clamp aerodynamic AoA floor near zero-lift so
            // steep dives accelerate smoothly without inverted drag or vertical nosedive lock.
            let aero_aoa = aoa.max(polar.zero_lift_aoa_rad - 2.5_f32.to_radians());
            let cl = polar.lift_coeff(aero_aoa) * self.wingsuit_deploy_alpha;

            // Aerodynamic tuck when actively diving nose-down contracts effective wing area &
            // parasitic drag so terminal dive speed smoothly builds up to `max_wingsuit_speed_mps`
            // (~72 m/s). Pulling up (`pitch_in >= 0`) immediately spreads full wing area for
            // high-G dive-to-climb zoom energy exchange.
            let dive_tuck =
                (-pitch_in).clamp(0.0, 1.0) * ((-self.pitch_rad - 0.20) / 0.75).clamp(0.0, 1.0);
            let tuck_area_scale = 1.0 - 0.50 * dive_tuck;
            let tuck_drag_scale = 1.0 - 0.38 * dive_tuck;
            let eff_area = self.config.wing_area_m2 * tuck_area_scale;
            let cd = (polar.drag_coeff(aero_aoa) * tuck_drag_scale).max(0.08);

            let q = 0.5 * AIR_DENSITY_KG_M3 * airspeed * airspeed;
            let lift_mag = q * eff_area * cl;
            let drag_mag = q * eff_area * cd;

            // Lift acts perpendicular to v_air in the wing_up plane (tilting laterally when banked).
            let lift_dir = (wing_up - vel_dir * wing_up.dot(vel_dir)).normalize_or_zero();
            let drag_dir = -vel_dir;

            // Strong lateral keel stability eliminates sideways slip for smooth coordinated turns.
            let sideslip_damping = -wing_right * (v_side * 4.5 * self.wingsuit_deploy_alpha);

            let mass = self.config.pilot_mass_kg.max(10.0);
            let aero_accel = (lift_dir * lift_mag + drag_dir * drag_mag) / mass;
            let total_accel = Vec3::new(0.0, -GRAVITY_MPS2, 0.0) + aero_accel + sideslip_damping;

            self.velocity += total_accel * dt;

            // Enforce maximum dive speed cap smoothly.
            let new_speed = self.velocity.length();
            if new_speed > self.config.max_wingsuit_speed_mps {
                self.velocity *= self.config.max_wingsuit_speed_mps / new_speed;
            }

            // Coordinated banked turn: bank angle drives smooth yaw rate and keel authority curves
            // the horizontal velocity vector in lockstep so there is zero nausea-inducing slip.
            let horiz_speed = Vec3::new(self.velocity.x, 0.0, self.velocity.z).length();
            if horiz_speed > 2.0 {
                let bank_yaw_rate = (GRAVITY_MPS2 * self.roll_rad.tan() / horiz_speed.max(10.0)
                    * 1.45)
                    .clamp(-2.8, 2.8);
                self.yaw_rad = wrap_angle_rad(self.yaw_rad + bank_yaw_rate * dt);

                let (sy, cy) = self.yaw_rad.sin_cos();
                let desired_horiz = Vec3::new(sy, 0.0, cy) * horiz_speed;
                let align_alpha = 1.0 - (-4.2 * self.wingsuit_deploy_alpha * dt).exp();
                self.velocity.x += (desired_horiz.x - self.velocity.x) * align_alpha;
                self.velocity.z += (desired_horiz.z - self.velocity.z) * align_alpha;
            }

            let ratio = if cd > 1e-4 { cl / cd } else { 0.0 };
            let stall = polar.stall_proximity(aoa);
            (aoa, ratio, stall)
        } else {
            self.velocity.y -= GRAVITY_MPS2 * dt;
            (0.0, 0.0, 0.0)
        };

        (aoa_rad, glide_ratio, stall_prox, 0.0)
    }

    fn step_parachute(
        &mut self,
        dt: f32,
        pitch_in: f32,
        roll_in: f32,
        yaw_in: f32,
        flare_held: bool,
        wind_vel: Vec3,
    ) -> f32 {
        let prev_alpha = self.canopy_deploy_alpha;
        let deploy_rate = 1.0 / self.config.parachute_deploy_duration_s.max(0.1);
        self.canopy_deploy_alpha = (self.canopy_deploy_alpha + deploy_rate * dt).min(1.0);
        let inflation_shock = if self.canopy_deploy_alpha < 1.0 {
            ((self.canopy_deploy_alpha - prev_alpha) / dt.max(1e-4) * 0.45).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Smooth landing flare response.
        let target_flare = if flare_held && self.canopy_deploy_alpha > 0.5 {
            1.0
        } else {
            0.0
        };
        self.flare_alpha = approach_exp(self.flare_alpha, target_flare, 6.5, dt);

        // Canopy steering & subtle pendulum roll.
        let turn_rate = (roll_in * 1.45 + yaw_in * 1.1) * self.canopy_deploy_alpha;
        self.yaw_rad = wrap_angle_rad(self.yaw_rad + turn_rate * dt);
        let target_roll = roll_in * 14.0_f32.to_radians();
        self.roll_rad = approach_exp(self.roll_rad, target_roll, 4.5, dt);
        let target_pitch = 0.08 + self.flare_alpha * 0.24 - pitch_in * 0.12;
        self.pitch_rad = approach_exp(self.pitch_rad, target_pitch, 5.0, dt);

        // Target sink speed: ~4.8 m/s steady canopy, slowed to < 1.8 m/s when flaring.
        let target_sink = lerp(
            self.config.parachute_terminal_sink_mps,
            self.config.parachute_flare_sink_mps,
            self.flare_alpha,
        );
        let target_vy = -target_sink;

        // Forward ram-air canopy glide speed (braked down during flare).
        let (sy, cy) = self.yaw_rad.sin_cos();
        let fwd_xz = Vec3::new(sy, 0.0, cy);
        let forward_speed = self.config.parachute_cruise_speed_mps
            * (1.0 - 0.55 * self.flare_alpha)
            * (1.0 - 0.35 * pitch_in.clamp(-0.5, 1.0));
        let target_horiz =
            fwd_xz * forward_speed.max(1.5) + Vec3::new(wind_vel.x, 0.0, wind_vel.z) * 0.55;

        // Strong high-drag canopy deceleration pulls velocity rapidly toward canopy equilibrium.
        let drag_stiffness_y = 1.8 + 5.2 * self.canopy_deploy_alpha + 2.5 * self.flare_alpha;
        let drag_stiffness_xz = 1.2 + 3.6 * self.canopy_deploy_alpha;

        self.velocity.y = approach_exp(self.velocity.y, target_vy, drag_stiffness_y, dt);
        self.velocity.x = approach_exp(self.velocity.x, target_horiz.x, drag_stiffness_xz, dt);
        self.velocity.z = approach_exp(self.velocity.z, target_horiz.z, drag_stiffness_xz, dt);

        inflation_shock
    }

    fn step_grapple_boost(
        &mut self,
        dt: f32,
        pitch_in: f32,
        roll_in: f32,
        release_requested: bool,
        wind_vel: Vec3,
    ) {
        self.grapple_elapsed_s += dt;
        let Some(anchor) = self.grapple_anchor else {
            self.exit_grapple_to_wingsuit();
            return;
        };

        let to_anchor = anchor - self.position;
        let dist = to_anchor.length();

        if release_requested
            || dist <= self.config.grapple_release_distance_m
            || self.grapple_elapsed_s >= self.config.grapple_max_duration_s
        {
            self.exit_grapple_to_wingsuit();
            return;
        }

        let dir = to_anchor / dist.max(1e-4);

        // Winch reel-in thrust + upward terrain-skim bias so skimming cliffs/ground builds huge
        // sling-boost airspeed without slamming into the ground.
        let skim_up = Vec3::Y * (self.config.grapple_skim_lift_mps2 + pitch_in * 4.0);
        let v_air = self.velocity - wind_vel;
        let light_drag = -v_air * (0.004 * v_air.length());
        let accel = dir * self.config.grapple_reel_accel_mps2
            + skim_up
            + Vec3::new(0.0, -GRAVITY_MPS2 * 0.35, 0.0)
            + light_drag;

        self.velocity += accel * dt;
        let speed = self.velocity.length();
        if speed > self.config.max_wingsuit_speed_mps {
            self.velocity *= self.config.max_wingsuit_speed_mps / speed;
        }

        // Orient pilot toward the sling trajectory with subtle bank feedback.
        let horiz = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        if horiz.length_squared() > 1.0 {
            let target_yaw = horiz.x.atan2(horiz.z);
            let yaw_err = wrap_angle_rad(target_yaw - self.yaw_rad);
            self.yaw_rad = wrap_angle_rad(self.yaw_rad + yaw_err * (6.0 * dt).min(1.0));
        }
        let target_pitch = (self.velocity.y / speed.max(1.0))
            .clamp(-0.9, 0.9)
            .asin()
            .clamp(self.config.max_pitch_down_rad, self.config.max_pitch_up_rad);
        self.pitch_rad = approach_exp(self.pitch_rad, target_pitch, 6.0, dt);
        self.roll_rad = approach_exp(self.roll_rad, roll_in * 0.45, 5.0, dt);
        self.wingsuit_deploy_alpha = 1.0;
    }

    fn exit_grapple_to_wingsuit(&mut self) {
        self.grapple_anchor = None;
        self.grapple_elapsed_s = 0.0;
        self.grapple_cooldown_remaining_s = self.config.grapple_cooldown_s;
        self.mode = AerialMode::Wingsuit;
        self.wingsuit_deploy_alpha = 1.0;
    }

    fn resolve_ground_contact(&mut self, ground_height_m: f32) -> (bool, bool, f32) {
        if self.mode == AerialMode::Grounded {
            self.position.y = ground_height_m;
            return (false, false, 0.0);
        }

        if self.position.y <= ground_height_m && self.velocity.y <= 0.0 {
            let impact_sink_mps = (-self.velocity.y).max(0.0);
            let soft = impact_sink_mps <= self.config.safe_touchdown_sink_mps;
            let damage = if soft {
                0.0
            } else {
                (impact_sink_mps - self.config.safe_touchdown_sink_mps)
                    * self.config.fall_damage_per_mps
            };

            self.position.y = ground_height_m;
            self.velocity.y = 0.0;
            self.mode = AerialMode::Grounded;
            self.grapple_anchor = None;
            self.wingsuit_deploy_alpha = 0.0;
            self.canopy_deploy_alpha = 0.0;
            self.flare_alpha = 0.0;
            return (true, soft, damage);
        }

        (false, false, 0.0)
    }

    fn update_camera_audio_cue(
        &self,
        dt: f32,
        airspeed_mps: f32,
        stall_proximity: f32,
        turbulence_intensity: f32,
        inflation_shock: f32,
    ) -> AerialCameraAudioCue {
        // Dynamic wide-angle speed-FOV (90° -> 114°).
        let speed_norm =
            ((airspeed_mps - 8.0) / (self.config.max_wingsuit_speed_mps - 8.0)).clamp(0.0, 1.0);
        let grapple_fov_bonus = if self.mode == AerialMode::GrappleBoost {
            0.12
        } else {
            0.0
        };
        let target_fov = lerp(
            self.config.base_fov_deg,
            self.config.max_fov_deg,
            (speed_norm + grapple_fov_bonus).min(1.0),
        );
        let fov_deg = approach_exp(self.last_cue.fov_deg, target_fov, 8.0, dt);

        // Subtle peripheral fisheye boost kicking in above ~32 m/s.
        let high_speed_norm = ((airspeed_mps - 32.0) / 40.0).clamp(0.0, 1.0);
        let target_fisheye = (high_speed_norm * high_speed_norm * 0.16
            + if self.mode == AerialMode::GrappleBoost {
                0.04
            } else {
                0.0
            })
        .clamp(0.0, 0.20);
        let fisheye_boost = approach_exp(self.last_cue.fisheye_boost, target_fisheye, 7.0, dt);

        // Smooth camera roll banking.
        let target_roll_deg = self.roll_rad.to_degrees() * 0.72;
        let camera_roll_deg =
            approach_exp(self.last_cue.camera_roll_deg, target_roll_deg, 10.0, dt);

        // Airframe buffeting vibration near stall, turbulence, or canopy inflation.
        let stall_buffet = if self.mode == AerialMode::Wingsuit {
            stall_proximity * stall_proximity * 0.85
        } else {
            0.0
        };
        let turb_buffet = turbulence_intensity * speed_norm * 0.35;
        let target_buffet = (stall_buffet + turb_buffet + inflation_shock * 0.75).clamp(0.0, 1.0);
        let buffeting_intensity =
            approach_exp(self.last_cue.buffeting_intensity, target_buffet, 12.0, dt);

        let stall_warning = self.mode == AerialMode::Wingsuit && stall_proximity >= 0.65;

        // Wind-rush gain scales smoothly with dynamic pressure / airspeed.
        let target_wind = if self.mode == AerialMode::Grounded {
            0.0
        } else {
            (speed_norm.powf(0.85) * 0.92 + turbulence_intensity * 0.08).clamp(0.0, 1.0)
        };
        let wind_rush_gain = approach_exp(self.last_cue.wind_rush_gain, target_wind, 9.0, dt);

        // Canopy-flap audio gain during parachute inflation, flaring, and turbulent descent.
        let target_canopy = if self.mode == AerialMode::Parachute {
            (0.22 + inflation_shock * 0.7 + self.flare_alpha * 0.35 + turbulence_intensity * 0.25)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let canopy_flap_gain =
            approach_exp(self.last_cue.canopy_flap_gain, target_canopy, 10.0, dt);

        let target_winch = if self.mode == AerialMode::GrappleBoost {
            (0.55 + 0.45 * speed_norm).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let grapple_winch_gain =
            approach_exp(self.last_cue.grapple_winch_gain, target_winch, 14.0, dt);

        AerialCameraAudioCue {
            fov_deg,
            fisheye_boost,
            camera_roll_deg,
            buffeting_intensity,
            stall_warning,
            wind_rush_gain,
            canopy_flap_gain,
            grapple_winch_gain,
        }
    }

    /// Canonical 64-bit FNV-1a digest of the complete deterministic simulation state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u8(self.mode.discriminant());
        h.write_vec3(self.position);
        h.write_vec3(self.velocity);
        h.write_f32(self.yaw_rad);
        h.write_f32(self.pitch_rad);
        h.write_f32(self.roll_rad);
        h.write_f32(self.wingsuit_deploy_alpha);
        h.write_f32(self.canopy_deploy_alpha);
        h.write_f32(self.flare_alpha);
        match self.grapple_anchor {
            Some(anchor) => {
                h.write_u8(1);
                h.write_vec3(anchor);
            }
            None => h.write_u8(0),
        }
        h.write_f32(self.grapple_elapsed_s);
        h.write_f32(self.grapple_cooldown_remaining_s);
        h.write_f32(self.last_aoa_rad);
        h.write_f32(self.last_airspeed_mps);
        h.write_f32(self.last_cue.fov_deg);
        h.write_f32(self.last_cue.fisheye_boost);
        h.write_f32(self.last_cue.camera_roll_deg);
        h.write_f32(self.last_cue.buffeting_intensity);
        h.write_u8(u8::from(self.last_cue.stall_warning));
        h.write_f32(self.last_cue.wind_rush_gain);
        h.write_f32(self.last_cue.canopy_flap_gain);
        h.write_f32(self.last_cue.grapple_winch_gain);
        h.write_f32(self.sim_time_s);
        h.write_u64(self.tick_count);
        h.finish()
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn approach_exp(current: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let alpha = 1.0 - (-rate * dt).exp();
    current + (target - current) * alpha
}

#[inline]
fn wrap_angle_rad(mut angle: f32) -> f32 {
    while angle > PI {
        angle -= 2.0 * PI;
    }
    while angle < -PI {
        angle += 2.0 * PI;
    }
    angle
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        // Canonicalize -0.0 to +0.0 for cross-platform bit-exactness.
        let canonical = if v == 0.0 { 0.0_f32 } else { v };
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }

    fn write_vec3(&mut self, v: Vec3) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
    }

    const fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT_120HZ: f32 = 1.0 / 120.0;

    #[test]
    fn dive_to_climb_kinetic_energy_exchange() {
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };

        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Wingsuit,
            Vec3::new(0.0, 900.0, 0.0),
            Vec3::new(0.0, -5.0, 26.0),
            0.0,
            -10.0_f32.to_radians(),
        );

        // Phase 1: Steep dive to build high kinetic energy (approaching 72 m/s).
        let mut peak_dive_speed = 0.0_f32;
        for _ in 0..960 {
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    pitch_input: -1.0,
                    ..AerialInput::default()
                },
            );
            peak_dive_speed = peak_dive_speed.max(out.airspeed_mps);
        }
        assert!(
            peak_dive_speed > 64.0 && peak_dive_speed <= cfg.max_wingsuit_speed_mps + 1e-3,
            "dive should build high airspeed up to 72 m/s, got {peak_dive_speed:.2}"
        );

        // Phase 2: Pull up smoothly near optimal AoA to convert kinetic energy into climb altitude.
        let mut climbed = false;
        let mut min_y_after_pull = ctrl.position.y;
        let mut max_y_after_bottom = f32::NEG_INFINITY;
        for _ in 0..420 {
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    pitch_input: 0.45,
                    ..AerialInput::default()
                },
            );
            if ctrl.position.y < min_y_after_pull {
                min_y_after_pull = ctrl.position.y;
            }
            if out.sink_rate_mps < 0.0 {
                climbed = true;
                max_y_after_bottom = max_y_after_bottom.max(ctrl.position.y);
            }
        }

        assert!(
            climbed,
            "pulling up out of a high-speed dive must produce positive climb"
        );
        assert!(
            max_y_after_bottom > min_y_after_pull + 5.0,
            "kinetic energy exchange should gain > 5 m altitude, gained {:.2} m",
            max_y_after_bottom - min_y_after_pull
        );
        assert!(
            ctrl.last_airspeed_mps < peak_dive_speed - 8.0,
            "climbing must bleed kinetic energy (airspeed)"
        );
    }

    #[test]
    fn optimal_aoa_glide_ratio_and_stall_warning() {
        let polar = AerodynamicPolar::default();
        let opt_aoa = polar.optimal_aoa_rad();
        let peak_ld = polar.glide_ratio(opt_aoa);
        assert!(
            (2.65..=2.95).contains(&peak_ld),
            "optimal wingsuit glide ratio should be ~2.8:1, got {peak_ld:.3}"
        );

        // Lift must rise linearly up to stall (~22 deg) and drop smoothly post-stall.
        let cl_10 = polar.lift_coeff(10.0_f32.to_radians());
        let cl_20 = polar.lift_coeff(20.0_f32.to_radians());
        let cl_stall = polar.lift_coeff(polar.stall_angle_rad);
        let cl_post_stall = polar.lift_coeff(40.0_f32.to_radians());
        assert!(cl_20 > cl_10);
        assert!(cl_stall > cl_20);
        assert!(
            cl_post_stall < cl_stall,
            "post-stall lift ({cl_post_stall:.3}) must drop below stall peak ({cl_stall:.3})"
        );
        assert!(
            polar.drag_coeff(40.0_f32.to_radians()) > polar.drag_coeff(opt_aoa),
            "post-stall drag must exceed optimal glide drag"
        );

        // In-flight high-AoA pull-up must trigger stall_warning and elevated buffeting.
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Wingsuit,
            Vec3::new(0.0, 500.0, 0.0),
            Vec3::new(0.0, -7.0, 22.0),
            0.0,
            10.0_f32.to_radians(),
        );

        let mut saw_stall_warning = false;
        let mut max_buffeting = 0.0_f32;
        for _ in 0..180 {
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    pitch_input: 1.0,
                    ..AerialInput::default()
                },
            );
            saw_stall_warning |= out.cue.stall_warning;
            max_buffeting = max_buffeting.max(out.cue.buffeting_intensity);
        }
        assert!(
            saw_stall_warning,
            "high-AoA pull-up must trigger stall warning"
        );
        assert!(
            max_buffeting > 0.4,
            "near-stall flight must produce airframe buffeting, got {max_buffeting:.3}"
        );
    }

    #[test]
    fn banked_coordinated_turn_curves_yaw_and_velocity_smoothly() {
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Wingsuit,
            Vec3::new(0.0, 600.0, 0.0),
            Vec3::new(0.0, -8.0, 32.0),
            0.0,
            -4.0_f32.to_radians(),
        );

        let mut last_out = AerialTickOutput {
            mode: AerialMode::Wingsuit,
            airspeed_mps: 0.0,
            aoa_rad: 0.0,
            glide_ratio: 0.0,
            sink_rate_mps: 0.0,
            can_aim_weapon: false,
            weapon_fired: false,
            weapon_aim_stability: 0.0,
            touched_down: false,
            soft_landing: false,
            touchdown_damage: 0.0,
            cue: AerialCameraAudioCue::default(),
        };

        // Bank right for 2 seconds.
        for _ in 0..240 {
            last_out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    roll_input: 0.8,
                    ..AerialInput::default()
                },
            );
        }

        assert!(
            ctrl.yaw_rad > 0.35,
            "right bank must turn heading right (+yaw), got {:.3} rad",
            ctrl.yaw_rad
        );
        assert!(
            ctrl.velocity.x > 8.0,
            "right bank lift vector must curve velocity toward +X, got {:.2} m/s",
            ctrl.velocity.x
        );
        assert!(
            last_out.cue.camera_roll_deg > 20.0,
            "1P camera roll must bank with turn, got {:.1} deg",
            last_out.cue.camera_roll_deg
        );

        // Verify coordinated turn: heading yaw stays closely aligned with velocity yaw.
        let vel_yaw = ctrl.velocity.x.atan2(ctrl.velocity.z);
        let slip_rad = wrap_angle_rad(vel_yaw - ctrl.yaw_rad).abs();
        assert!(
            slip_rad < 0.20,
            "coordinated turn should minimize lateral slip, got {:.3} rad",
            slip_rad
        );
    }

    #[test]
    fn parachute_deploy_deceleration_flare_soft_landing_and_1p_weapon() {
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Wingsuit,
            Vec3::new(0.0, 45.0, 0.0),
            Vec3::new(0.0, -32.0, 46.0),
            0.0,
            -25.0_f32.to_radians(),
        );

        // Deploy parachute from high-speed wingsuit flight.
        let first = ctrl.tick(
            DT_120HZ,
            AerialInput {
                deploy_parachute: true,
                ..AerialInput::default()
            },
        );
        assert_eq!(first.mode, AerialMode::Parachute);

        // Descend for 2.5 seconds under open canopy without flaring: settle near ~4.8 m/s sink
        // and verify 1P weapon aiming + firing works mid-descent.
        let mut fired_in_parachute = false;
        let mut saw_canopy_flap = false;
        let mut steady_sink = 0.0_f32;
        for i in 0..300 {
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    weapon_aim_held: true,
                    weapon_fire_pressed: i == 150,
                    ..AerialInput::default()
                },
            );
            fired_in_parachute |= out.weapon_fired;
            saw_canopy_flap |= out.cue.canopy_flap_gain > 0.2;
            steady_sink = out.sink_rate_mps;
        }
        assert!(
            (4.3..=5.3).contains(&steady_sink),
            "parachute terminal sink should settle near 4.8 m/s, got {steady_sink:.2}"
        );
        assert!(
            fired_in_parachute,
            "1P weapon firing must work while descending under parachute"
        );
        assert!(
            saw_canopy_flap,
            "canopy flap audio gain must be active under parachute"
        );

        // Continue descending and pull landing flare once within 8 m of ground until touchdown.
        let mut landed = false;
        let mut soft = false;
        let mut damage = -1.0_f32;
        let mut pre_touchdown_sink = steady_sink;
        for _ in 0..2400 {
            let sink_before = -ctrl.velocity.y;
            let flare = ctrl.position.y <= 8.0;
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    flare_held: flare,
                    ground_height_m: 0.0,
                    ..AerialInput::default()
                },
            );
            if out.touched_down {
                pre_touchdown_sink = sink_before;
                landed = true;
                soft = out.soft_landing;
                damage = out.touchdown_damage;
                break;
            }
        }

        assert!(landed, "pilot must reach touchdown");
        assert!(
            pre_touchdown_sink < 1.8,
            "landing flare must slow sink below 1.8 m/s, got {pre_touchdown_sink:.2}"
        );
        assert!(soft, "flared landing must be a soft touchdown");
        assert!(
            (damage - 0.0).abs() < 1e-6,
            "flared landing must deal zero damage"
        );
        assert_eq!(ctrl.mode, AerialMode::Grounded);
    }

    #[test]
    fn grapple_sling_boost_increases_airspeed_and_returns_to_wingsuit() {
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Wingsuit,
            Vec3::new(0.0, 22.0, 0.0),
            Vec3::new(0.0, -4.0, 22.0),
            0.0,
            -2.0_f32.to_radians(),
        );
        let initial_speed = ctrl.velocity.length();

        // Fire grapple at a cliff/ground anchor 65 m ahead.
        let anchor = Vec3::new(0.0, 12.0, 65.0);
        let launch = ctrl.tick(
            DT_120HZ,
            AerialInput {
                grapple_fire_anchor: Some(anchor),
                ..AerialInput::default()
            },
        );
        assert_eq!(launch.mode, AerialMode::GrappleBoost);

        let mut peak_speed = initial_speed;
        let mut saw_winch_audio = false;
        let mut returned_to_wingsuit = false;
        for _ in 0..360 {
            let out = ctrl.tick(DT_120HZ, AerialInput::default());
            peak_speed = peak_speed.max(out.airspeed_mps);
            saw_winch_audio |= out.cue.grapple_winch_gain > 0.4;
            if out.mode == AerialMode::Wingsuit {
                returned_to_wingsuit = true;
                break;
            }
        }

        assert!(
            saw_winch_audio,
            "grapple boost must drive grapple winch audio gain"
        );
        assert!(
            returned_to_wingsuit,
            "grapple must auto-release back into Wingsuit upon reaching anchor clearance"
        );
        assert!(
            peak_speed > initial_speed + 15.0,
            "grapple sling-boost must substantially increase airspeed ({initial_speed:.1} -> {peak_speed:.1})"
        );
    }

    #[test]
    fn freefall_to_wingsuit_preserves_momentum_and_drives_speed_fov_cues() {
        let cfg = WingsuitAerialConfig {
            wind: WindShearConfig::calm(),
            ..WingsuitAerialConfig::default()
        };
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Freefall,
            Vec3::new(0.0, 800.0, 0.0),
            Vec3::new(0.0, -35.0, 12.0),
            0.0,
            -20.0_f32.to_radians(),
        );
        assert!(!ctrl.can_aim_weapon());

        // Fall briefly, then deploy wingsuit.
        for _ in 0..60 {
            ctrl.tick(DT_120HZ, AerialInput::default());
        }
        let speed_before = ctrl.velocity.length();
        let deploy_out = ctrl.tick(
            DT_120HZ,
            AerialInput {
                deploy_wingsuit: true,
                ..AerialInput::default()
            },
        );
        assert_eq!(deploy_out.mode, AerialMode::Wingsuit);
        assert!(
            (deploy_out.airspeed_mps - speed_before).abs() < 2.5,
            "freefall -> wingsuit transition must preserve momentum"
        );

        // Dive hard to verify speed-FOV (90 -> 114 deg), fisheye boost, and wind-rush gain.
        let mut last_cue = deploy_out.cue;
        for _ in 0..360 {
            let out = ctrl.tick(
                DT_120HZ,
                AerialInput {
                    pitch_input: -1.0,
                    ..AerialInput::default()
                },
            );
            last_cue = out.cue;
        }

        assert!(
            last_cue.fov_deg > 106.0 && last_cue.fov_deg <= 114.01,
            "high-speed dive must widen 1P FOV toward 114 deg, got {:.2}",
            last_cue.fov_deg
        );
        assert!(
            last_cue.fisheye_boost > 0.04,
            "high-speed dive must engage subtle fisheye boost, got {:.3}",
            last_cue.fisheye_boost
        );
        assert!(
            last_cue.wind_rush_gain > 0.7,
            "high-speed dive must drive strong wind-rush audio gain, got {:.3}",
            last_cue.wind_rush_gain
        );
    }

    #[test]
    fn determinism_120hz_bit_exact_state_digest() {
        let run_choreography = || -> Vec<u64> {
            let cfg = WingsuitAerialConfig::default();
            let mut ctrl = WingsuitAerialController::airborne(
                cfg,
                AerialMode::Freefall,
                Vec3::new(10.0, 650.0, -25.0),
                Vec3::new(2.0, -18.0, 14.0),
                0.25,
                -15.0_f32.to_radians(),
            );

            let mut digests = Vec::with_capacity(600);
            for tick in 0..600_u32 {
                let mut input = AerialInput::default();
                match tick {
                    0..=39 => {}
                    40 => input.deploy_wingsuit = true,
                    41..=180 => {
                        input.pitch_input = -0.85;
                    }
                    181..=280 => {
                        input.pitch_input = 0.5;
                        input.roll_input = 0.7;
                    }
                    281 => {
                        input.grapple_fire_anchor =
                            Some(ctrl.position + Vec3::new(15.0, -5.0, 55.0));
                    }
                    282..=380 => {
                        input.pitch_input = 0.2;
                    }
                    381 => input.deploy_parachute = true,
                    382..=480 => {
                        input.roll_input = -0.4;
                        input.weapon_aim_held = true;
                        input.weapon_fire_pressed = tick % 30 == 0;
                    }
                    _ => {
                        input.flare_held = true;
                    }
                }
                ctrl.tick(DT_120HZ, input);
                digests.push(ctrl.state_digest());
            }
            digests
        };

        let run_a = run_choreography();
        let run_b = run_choreography();
        assert_eq!(
            run_a, run_b,
            "120 Hz simulation must be bit-exact across runs"
        );
        assert_ne!(run_a.first(), run_a.last());
    }
}
