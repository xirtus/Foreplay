#![forbid(unsafe_code)]
//! Deterministic Surfing & Barrel-Wave Physics (`foreplay-physics::surf`).
//!
//! Clean-room `MPL-2.0` port of the SupraSurfer / 3JSurfTricky surfing engine:
//! - [`SurfFeelConfig`]: Tuned feel parameters sourced from `templates/suprasurfer-3jsurf/surf_feel_spec.json`
//!   (`3jsurftricky/src/game/mech.js`, `Tricks.js`, `Rider.js`) and SupraSurfer
//!   (`suprasurfer/src/perfect/PerfectWave.js`, `WaveGeometry.js`, `TubeRider.js`,
//!   `suprasurfer/src/game/BalanceMeter.js`).
//! - [`PerfectWaveField`]: Sculpted curling barrel wave with shoulder swell, steep face,
//!   pocket sweet-spot, overhanging lip wrap up to 310°+, whitewater foam ball push,
//!   analytic [`PerfectWaveField::sample_wave`] queries, and 1:1 CPU/GPU mesh generation
//!   via [`PerfectWaveField::build_barrel_mesh_points`].
//! - [`SurfboardController`]: 5-ray analytic hull suspension (nose, tail, left rail,
//!   right rail, center) with spring-damper pitch/roll/heave alignment, gravity down the
//!   wave face, rail-bite carving, face pumping, [`BalanceMeter`] tube riding with
//!   spit-out burst, lip-launch air tricks with clean-landing kick / zero-drag boost /
//!   combo chains / repeat-trick decay, and deterministic 64-bit FNV-1a [`SurfboardController::state_digest`].

use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

/// Fixed simulation step rate reference (`60 Hz`, matching `3jsurftricky` & `BalanceMeter`).
pub const SURF_FIXED_DT: f32 = 1.0 / 60.0;

const GRAVITY_MPS2: f32 = 9.81;
const AIR_GRAVITY_MPS2: f32 = 11.3726; // M.GRAVITY (0.1226) + M.AIR_GRAVITY (11.25) from mech.js
const LINEAR_DAMPING: f32 = 0.5;
const SUSPENSION_RAY_LEN: f32 = 0.4375;
const SUSPENSION_RAY_DROP: f32 = -0.01375;
const SUSPENSION_REST_LEN: f32 = 0.26875;
const SUSPENSION_DAMP_FALLING_MULT: f32 = 1.5;
const BOARD_HALF_WIDTH: f32 = 0.28;
const BOARD_HALF_LENGTH: f32 = 1.15;
const BOARD_HULL_CLEARANCE: f32 = 0.13;
const BOARD_CONTACT_SMOOTH: f32 = 25.0;
const TURN_RATE_LERP: f32 = 10.0;
const ROLL_MAX_RAD: f32 = 0.5;
const PITCH_MAX_RAD: f32 = 0.17;
const LEAN_IN_RATE: f32 = 5.0;
const LEAN_OUT_RATE: f32 = 10.0;
const ROLL_DECAY_AIR_RATE: f32 = 2.0;
const AIR_FLIP_RATE_RAD_S: f32 = 1.0;
const GRIP_EXTRA: f32 = 0.5;
const GRIP_EXTRA_MIN_SPEED: f32 = 0.0625;
const SLOPE_UPHILL_CAP_RATIO: f32 = 0.8;
const NORMAL_LERP: f32 = 0.3;
const NORMAL_MIN_Y: f32 = 0.1;

// BalanceMeter constants (Mirrors BalanceMeter.js / KSPS controller.cpp)
const BM_USER_BALANCE_INC: f32 = 1.0;
const BM_TIME_BALANCE_INC: f32 = 0.005;
const BM_BALANCE_SCALE: f32 = 10.0;
const BM_DELTA_OFFSET: f32 = 0.7;
const BM_ACC_DAMPING: f32 = 0.985;

// 64-bit FNV-1a constants for deterministic state digest.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv1a_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_u32(hash: &mut u64, value: u32) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

#[inline]
fn fnv1a_f32(hash: &mut u64, value: f32) {
    let canonical = if value == 0.0 { 0.0_f32 } else { value };
    fnv1a_u32(hash, canonical.to_bits());
}

#[inline]
fn fnv1a_bool(hash: &mut u64, value: bool) {
    fnv1a_u32(hash, u32::from(value));
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn wrap_angle(a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    (a + PI).rem_euclid(TAU) - PI
}

/// Complete tuned surfing feel specification.
///
/// Defaults match `templates/suprasurfer-3jsurf/surf_feel_spec.json` (`1.0.0`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfFeelConfig {
    // --- Wave Carving (3jsurftricky / mech.js) ---
    pub max_speed_mps: f32,
    pub suspension_spring: f32,
    pub suspension_damp: f32,
    pub throttle_accel_mps2: f32,
    pub turn_rate_low_speed_rad_s: f32,
    pub turn_rate_high_speed_rad_s: f32,
    pub heading_pull_straight: f32,
    pub heading_pull_carving: f32,

    // --- Barrel Tube (SupraSurfer / PerfectWave.js) ---
    pub wave_height_m: f32,
    pub tube_length_m: f32,
    pub lip_wrap_deg: f32,
    pub lip_thickness_m: f32,
    pub peel_direction: f32,
    pub pocket_sweet_spot_offset: f32,
    pub foam_ball_push_gain: f32,

    // --- Air Tricks & Combos (3jsurftricky / Tricks.js) ---
    pub jump_impulse_mps: f32,
    pub air_yaw_rate_rad_s: f32,
    pub air_frames_for_trick: u32,
    pub landing_alignment_tolerance: f32,
    pub clean_landing_kick_mps: f32,
    pub clean_landing_zero_drag_secs: f32,
    pub combo_chain_grace_secs: f32,
    pub repeat_trick_decay: f32,
}

impl Default for SurfFeelConfig {
    fn default() -> Self {
        Self {
            max_speed_mps: 15.0,
            suspension_spring: 10.0,
            suspension_damp: 1.0,
            throttle_accel_mps2: 6.75,
            turn_rate_low_speed_rad_s: 4.5,
            turn_rate_high_speed_rad_s: 1.35,
            heading_pull_straight: 8.0,
            heading_pull_carving: 4.0,
            wave_height_m: 6.5,
            tube_length_m: 28.0,
            lip_wrap_deg: 310.0,
            lip_thickness_m: 0.65,
            peel_direction: 1.0,
            pocket_sweet_spot_offset: 0.42,
            foam_ball_push_gain: 1.35,
            jump_impulse_mps: 3.0,
            air_yaw_rate_rad_s: 9.0,
            air_frames_for_trick: 45,
            landing_alignment_tolerance: 0.5,
            clean_landing_kick_mps: 0.75,
            clean_landing_zero_drag_secs: 2.0,
            combo_chain_grace_secs: 1.8,
            repeat_trick_decay: 0.75,
        }
    }
}

/// Analytic sample of the wave field at a world XZ coordinate and simulation time.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveSample {
    /// Rideable water surface height (meters).
    pub height: f32,
    /// Unit outward normal of the rideable water surface.
    pub normal: Vec3,
    /// Water flow velocity vector (m/s), including peel flow, face suction, and foam-ball push.
    pub flow_velocity: Vec3,
    /// Magnitude of the surface slope gradient `|∇h|`.
    pub slope_grade: f32,
    /// Whitewater / aeration intensity in `[0.0, 1.0]`.
    pub foam: f32,
    /// Whether `(world_xz, time_s)` sits beneath the curling overhanging barrel roof.
    pub in_barrel: bool,
    /// Pocket sweet-spot energy factor in `[0.0, 1.0]`.
    pub pocket_factor: f32,
    /// Height of the overhanging curling lip above this XZ point (`0.0` if no overhang).
    pub lip_overhang_y: f32,
}

impl Default for WaveSample {
    fn default() -> Self {
        Self {
            height: 0.0,
            normal: Vec3::Y,
            flow_velocity: Vec3::ZERO,
            slope_grade: 0.0,
            foam: 0.0,
            in_barrel: false,
            pocket_factor: 0.0,
            lip_overhang_y: 0.0,
        }
    }
}

/// Internal blend weights along the peel axis `d`.
/// Mirrors `PerfectWave.weights(d)` (`suprasurfer/src/perfect/PerfectWave.js`).
#[derive(Clone, Copy, Debug)]
struct WaveWeights {
    /// Shoulder swell -> standing face/tube (`0..1`).
    m: f32,
    /// Lip throw (`0..1`).
    w: f32,
    /// Collapse into the foam ball (`0..1`).
    c: f32,
    /// Smooth fade-out at wave footprint boundaries (`0..1`).
    fade: f32,
    /// Shoulder height taper (`0.5..1.0`).
    hs: f32,
}

/// Sculpted curling barrel wave field.
///
/// Mirrors `PerfectWave` (`suprasurfer/src/perfect/PerfectWave.js`) and
/// `buildWaveGeometry` (`suprasurfer/src/perfect/WaveGeometry.js`) in a configurable
/// world-space frame (`center_xz`, `peel_axis`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerfectWaveField {
    /// World XZ center of the break at `time_s = 0`.
    pub center_xz: Vec2,
    /// Unit horizontal direction along which the wave peels.
    pub peel_axis: Vec2,
    /// Tuned wave & surfing feel parameters.
    pub config: SurfFeelConfig,
}

impl Default for PerfectWaveField {
    fn default() -> Self {
        Self::new(Vec2::ZERO, Vec2::X, SurfFeelConfig::default())
    }
}

impl PerfectWaveField {
    /// Construct a new curling barrel wave field.
    #[must_use]
    pub fn new(center_xz: Vec2, peel_axis: Vec2, config: SurfFeelConfig) -> Self {
        let axis = peel_axis.normalize_or_zero();
        let peel_axis = if axis.length_squared() < 1e-6 {
            Vec2::X
        } else {
            axis
        };
        Self {
            center_xz,
            peel_axis,
            config,
        }
    }

    /// Wave peel celerity (m/s), scaling with `0.95 * sqrt(g * H)`.
    #[must_use]
    pub fn peel_speed(&self) -> f32 {
        0.95 * (GRAVITY_MPS2 * self.config.wave_height_m.max(0.5)).sqrt()
    }

    /// Signed peel direction (`+1.0` right-hander, `-1.0` left-hander).
    #[must_use]
    pub fn peel_sign(&self) -> f32 {
        if self.config.peel_direction < 0.0 {
            -1.0
        } else {
            1.0
        }
    }

    /// Unit cross-wave axis pointing toward the open front flats / trough.
    #[must_use]
    pub fn cross_axis(&self) -> Vec2 {
        Vec2::new(-self.peel_axis.y, self.peel_axis.x)
    }

    /// World XZ position of the breaking curl at `time_s`.
    #[must_use]
    pub fn curl_world_xz(&self, time_s: f32) -> Vec2 {
        self.center_xz + self.peel_axis * (self.peel_sign() * self.peel_speed() * time_s)
    }

    /// Convert world XZ to wave-local `(d, l)`:
    /// - `d`: distance ahead of the curl along peel direction (`>0` shoulder, `<0` barrel/foam).
    /// - `l`: cross-wave coordinate (`>0` front trough/flats, `0` tube axis, `<0` wall/back).
    #[must_use]
    pub fn world_to_local(&self, world_xz: Vec2, time_s: f32) -> (f32, f32) {
        let rel = world_xz - self.curl_world_xz(time_s);
        let d = rel.dot(self.peel_axis) * self.peel_sign();
        let l = rel.dot(self.cross_axis());
        (d, l)
    }

    /// Convert wave-local `(d, l)` back to world XZ at `time_s`.
    #[must_use]
    pub fn local_to_world(&self, d: f32, l: f32, time_s: f32) -> Vec2 {
        self.curl_world_xz(time_s) + self.peel_axis * (d * self.peel_sign()) + self.cross_axis() * l
    }

    /// Inner tube half-height `b` and half-width `a`.
    #[inline]
    fn tube_radii(&self) -> (f32, f32) {
        let h = self.config.wave_height_m.max(0.5);
        let b = 0.43 * h;
        let a = b * 1.15; // wave_aspect = 1.15 from surf_feel_spec.json
        (a, b)
    }

    #[inline]
    fn extents(&self) -> (f32, f32, f32) {
        let h = self.config.wave_height_m.max(0.5);
        let tube_len = self.config.tube_length_m.max(2.0);
        let shoulder_len = (18.0 * h).min(420.0);
        let d_min = -(tube_len + 3.0 * h + 70.0);
        let d_max = shoulder_len;
        (d_min, d_max, shoulder_len)
    }

    #[inline]
    fn weights(&self, d: f32) -> WaveWeights {
        let h = self.config.wave_height_m.max(0.5);
        let tube_len = self.config.tube_length_m.max(2.0);
        let (d_min, d_max, shoulder_len) = self.extents();
        WaveWeights {
            m: smoothstep(4.5 * h, 0.3 * h, d),
            w: smoothstep(1.0 * h, -1.4 * h, d),
            c: smoothstep(-tube_len, -tube_len - 2.6 * h, d),
            fade: smoothstep(d_min + 8.0, d_min + 70.0, d)
                * smoothstep(d_max - 8.0, d_max * 0.55, d),
            hs: 0.5 + 0.5 * smoothstep(shoulder_len * 0.8, 0.0, d),
        }
    }

    #[inline]
    fn sweep_max_rad(&self) -> f32 {
        self.config.lip_wrap_deg.clamp(180.0, 330.0).to_radians()
    }

    /// Inner barrel ellipse point `(l, y)` and outward normal `(nl, ny)` at angle `phi`.
    #[inline]
    fn inner_ellipse(&self, phi: f32) -> (f32, f32, f32, f32) {
        let (a, b) = self.tube_radii();
        let cos_p = phi.cos();
        let sin_p = phi.sin();
        let l = a * cos_p;
        let y = b + b * sin_p;
        let nl = b * cos_p;
        let ny = a * sin_p;
        let len = nl.hypot(ny).max(1e-6);
        (l, y, nl / len, ny / len)
    }

    /// Ambient open-ocean swell so water outside the break remains alive and smooth.
    #[inline]
    fn ambient_swell(&self, world_xz: Vec2, time_s: f32) -> f32 {
        let p1 = world_xz.x * 0.055 + world_xz.y * 0.032 - time_s * 0.85;
        let p2 = world_xz.x * 0.028 - world_xz.y * 0.064 - time_s * 0.62;
        0.06 * p1.sin() + 0.035 * p2.cos()
    }

    /// Analytic rideable surface height at local `(d, l)` (never jumps to the overhanging lip).
    /// Mirrors `PerfectWave.heightAt` (`suprasurfer/src/perfect/PerfectWave.js`).
    fn rideable_height_local(&self, d: f32, l: f32) -> f32 {
        let h = self.config.wave_height_m.max(0.5);
        let (a, b) = self.tube_radii();
        let (d_min, d_max, _) = self.extents();
        if d < d_min || d > d_max {
            return 0.0;
        }
        let w = self.weights(d);
        let back_len = 3.2 * h;
        let t_body = 0.5 * h;

        // Barrel profile lower/back surface (B)
        let y_b = if l < a && l > -a {
            let cz = (l / a).clamp(-1.0, 1.0);
            if l > 0.0 {
                // Smooth glassy trough in front of tube axis
                -0.05
                    * h
                    * (-((l - 0.5 * a) / (1.4 * h)).powi(2)).exp()
                    * smoothstep(0.0, 0.9 * a, l)
            } else {
                // Concave inner barrel wall rising cleanly from floor
                b - b * (1.0 - cz * cz).max(0.0).sqrt()
            }
        } else if l <= -a {
            let t = ((-l - a) / (t_body + back_len)).clamp(0.0, 1.0);
            2.0 * b * 0.5 * (1.0 + (PI * t).cos())
        } else {
            0.0
        };

        // Shoulder rolling swell profile (A)
        let toe_a = 1.7 * h;
        let crest_a = -0.25 * h;
        let back_span_a = 2.4 * h;
        let y_a = if l < toe_a && l > crest_a - back_span_a {
            if l > crest_a {
                let t = ((toe_a - l) / (toe_a - crest_a)).clamp(0.0, 1.0);
                h * w.hs * (1.0 - (1.0 - t).powf(1.7)) * (0.25 + 0.75 * t)
            } else {
                let t = ((crest_a - l) / back_span_a).clamp(0.0, 1.0);
                h * w.hs * 0.5 * (1.0 + (PI * t).cos())
            }
        } else {
            0.0
        };

        let mut y = lerp_f32(y_a, y_b, w.m);
        if w.c > 0.0 {
            let bore = 0.28 * h * (-((l + 0.2 * a) / (1.1 * h)).powi(2)).exp();
            y = y * (1.0 - 0.8 * w.c) + bore * w.c;
        }
        y * w.fade
    }

    /// Evaluate the analytic wave surface, normal, flow velocity, pocket energy, foam,
    /// and barrel overhang at `(world_xz, time_s)`.
    #[must_use]
    pub fn sample_wave(&self, world_xz: Vec2, time_s: f32) -> WaveSample {
        let h = self.config.wave_height_m.max(0.5);
        let (a, b) = self.tube_radii();
        let tube_len = self.config.tube_length_m.max(2.0);
        let (d, l) = self.world_to_local(world_xz, time_s);
        let w = self.weights(d);

        let swell = self.ambient_swell(world_xz, time_s) * (1.0 - 0.85 * w.m * w.fade);
        let base_h = self.rideable_height_local(d, l);
        let height = base_h + swell;

        // Analytic central-difference gradient for smooth surface normal & slope grade.
        let eps = 0.15;
        let hx_p = self.rideable_height_local_world(world_xz + Vec2::new(eps, 0.0), time_s);
        let hx_m = self.rideable_height_local_world(world_xz - Vec2::new(eps, 0.0), time_s);
        let hz_p = self.rideable_height_local_world(world_xz + Vec2::new(0.0, eps), time_s);
        let hz_m = self.rideable_height_local_world(world_xz - Vec2::new(0.0, eps), time_s);
        let dh_dx = (hx_p - hx_m) / (2.0 * eps);
        let dh_dz = (hz_p - hz_m) / (2.0 * eps);
        let normal = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
        let normal = if normal.length_squared() < 1e-6 {
            Vec3::Y
        } else {
            normal
        };
        let slope_grade = dh_dx.hypot(dh_dz);

        // Overhanging lip ceiling calculation inside the curling barrel.
        let sweep = PI + (self.sweep_max_rad() - PI) * w.w;
        let phi_end = 1.5 * PI - sweep;
        let lip_tip_l = a * phi_end.cos();
        let lip_drop = 0.24 * b * w.w;

        let in_barrel_d = d <= 0.15 * h && d >= -tube_len - 0.35 * h;
        let lip_span_l = l >= -a * 0.96 && l <= lip_tip_l.max(a * 0.85);
        let lip_overhang_y = if w.w > 0.3 && w.c < 0.85 && in_barrel_d && lip_span_l {
            let cz = (l / a).clamp(-0.99, 0.99);
            let ceiling = b + b * (1.0 - cz * cz).max(0.0).sqrt() - lip_drop * 0.35;
            (ceiling * w.w * (1.0 - 0.75 * w.c) * w.fade).max(0.0)
        } else {
            0.0
        };

        let in_barrel = w.w > 0.45
            && w.c < 0.75
            && d <= 0.1 * h
            && d >= -tube_len
            && l >= -a * 0.92
            && l <= a * 0.88
            && lip_overhang_y > height + 0.55;

        // Pocket sweet spot: highest energy near the curl mouth and along the barrel wall.
        let d_pocket = self.config.pocket_sweet_spot_offset * h;
        let pocket_mouth =
            (-((d - d_pocket) / (1.6 * h)).powi(2) - ((l + 0.25 * a) / (0.85 * a)).powi(2)).exp();
        let barrel_wall = if in_barrel {
            0.85 * (-((l + 0.3 * a) / (0.95 * a)).powi(2)).exp()
        } else {
            0.0
        };
        let pocket_factor =
            (pocket_mouth.max(barrel_wall) * w.fade * (1.0 - 0.6 * w.c)).clamp(0.0, 1.0);

        // Foam ball & lip impact aeration.
        let lip_slam_foam =
            0.95 * w.w * (1.0 - w.c) * (-((l - lip_tip_l) / (0.22 * h + 0.45)).powi(2)).exp();
        let foam_ball = (-((d + tube_len + 0.8 * h) / (1.8 * h)).powi(2)).exp()
            * (-((l + 0.1 * a) / (1.3 * h)).powi(2)).exp();
        let whitewater_tail = w.c * (smoothstep(-0.7 * h, 0.45 * h, l) * 0.95 + 0.25);
        let foam = (lip_slam_foam.max(foam_ball).max(whitewater_tail) * w.fade).clamp(0.0, 1.0);

        // Flow velocity: down-the-line peel push + foam-ball push behind pocket + face updraft.
        let peel_dir_world = self.peel_axis * self.peel_sign();
        let cross_dir_world = self.cross_axis();
        let peel_v = self.peel_speed();

        // Foam ball pushes riders forward out of the deep barrel pocket!
        let foam_push_zone = (-((d + tube_len * 0.85) / (2.2 * h)).powi(2)).exp()
            * (-((l) / (1.2 * a)).powi(2)).exp();
        let along_speed = (peel_v * 0.42 * pocket_factor
            + peel_v * 0.55 * self.config.foam_ball_push_gain * foam_push_zone.max(foam_ball))
            * w.fade;
        // Water drawn up the face toward the lip (-cross_axis, +Y)
        let up_face = 1.6 * w.m * (1.0 - w.c) * w.fade * (-((l) / (1.4 * a)).powi(2)).exp();
        let flow_xz = peel_dir_world * along_speed - cross_dir_world * (up_face * 0.65);
        let flow_velocity = Vec3::new(flow_xz.x, up_face * 0.45, flow_xz.y);

        WaveSample {
            height,
            normal,
            flow_velocity,
            slope_grade,
            foam,
            in_barrel,
            pocket_factor,
            lip_overhang_y,
        }
    }

    #[inline]
    fn rideable_height_local_world(&self, world_xz: Vec2, time_s: f32) -> f32 {
        let (d, l) = self.world_to_local(world_xz, time_s);
        let w = self.weights(d);
        let swell = self.ambient_swell(world_xz, time_s) * (1.0 - 0.85 * w.m * w.fade);
        self.rideable_height_local(d, l) + swell
    }

    /// Evaluate a single cross-section point along the continuous profile parameter `v_norm in [0, 1]`
    /// at distance `d` ahead of the curl, returning `(l, y, foam)`.
    ///
    /// Mirrors `PerfectWave.section(d)` (`suprasurfer/src/perfect/PerfectWave.js`):
    /// front flat -> inner barrel ellipse -> lip tip cap -> outer lip -> back slope -> back flat.
    fn eval_section_profile(&self, d: f32, v_norm: f32) -> (f32, f32, f32) {
        let h = self.config.wave_height_m.max(0.5);
        let (a, b) = self.tube_radii();
        let w = self.weights(d);
        let hs = h * w.hs;
        let sweep = PI + (self.sweep_max_rad() - PI) * w.w;
        let phi_end = 1.5 * PI - sweep;
        let lip_drop = 0.24 * b * w.w;
        let back_len = 3.2 * h;
        let t_body = 0.5 * h;
        let t_root = 0.11 * h * self.config.lip_thickness_m.max(0.15);
        let t_tip = (0.02 * h).max(0.12) * self.config.lip_thickness_m.max(0.15);

        let toe_a = 1.7 * h;
        let crest_a = -0.25 * h;
        let back_a = crest_a - 2.4 * h;
        let z_front = 4.5 * h + 20.0;
        let z_back = -(a + t_body + back_len + 1.5 * h + 15.0);
        let tip_l = a * phi_end.cos();

        let face_a = |t: f32| -> (f32, f32) {
            let z = toe_a + (crest_a - toe_a) * t.powf(0.8);
            let y = hs * (1.0 - (1.0 - t).powf(1.7)) * (0.25 + 0.75 * t);
            (z, y)
        };
        let back_at = |t: f32| -> (f32, f32) {
            let z = crest_a + (back_a - crest_a) * t;
            let y = hs * 0.5 * (1.0 + (PI * t).cos());
            (z, y)
        };

        // Partition v_norm in [0, 1] into the 6 continuous profile zones:
        // [0.00..0.12] F (front flat -> toe)
        // [0.12..0.48] IN (inner wall -> ceiling -> lip underside)
        // [0.48..0.52] TIP (half-round lip edge)
        // [0.52..0.76] OUT (lip outside -> upper back)
        // [0.76..0.90] BACK (down the back into sea)
        // [0.90..1.00] BF (back flat)
        let v = v_norm.clamp(0.0, 1.0);
        let (l_a, y_a, l_b, mut y_b, mut foam, drop_w) = if v < 0.12 {
            let t = v / 0.12;
            let e = 1.0 - (1.0 - t).powf(2.2);
            let za = lerp_f32(z_front, toe_a + 0.4, e);
            let zb = lerp_f32(z_front, 0.35, e);
            let trough_a = -0.05
                * h
                * smoothstep(4.0 * h, 0.0, za - toe_a)
                * (1.0 - smoothstep(0.0, 0.4 * h, toe_a - za));
            let trough_b = -0.06
                * h
                * (-((zb - 0.5 * a) / (1.4 * h)).powi(2)).exp()
                * smoothstep(0.0, 0.9 * a, zb);
            let slam =
                (1.25 * w.w * (1.0 - w.c) * (-((zb - tip_l) / (0.16 * h + 0.5)).powi(2)).exp())
                    .min(1.0);
            (za, trough_a, zb, trough_b, slam, 0.0)
        } else if v < 0.48 {
            let t = (v - 0.12) / 0.36;
            let (za, ya) = face_a(t);
            let phi = 1.5 * PI - sweep * t;
            let (zb, yb, _, _) = self.inner_ellipse(phi);
            let foam = 0.03 + 0.55 * smoothstep(0.86, 1.0, t) * w.w;
            (za, ya, zb, yb, foam, smoothstep(0.72, 1.0, t))
        } else if v < 0.52 {
            let t = (v - 0.48) / 0.04;
            let (il, iy, inl, iny) = self.inner_ellipse(phi_end);
            let tl = a * phi_end.sin();
            let ty = -b * phi_end.cos();
            let tlen = tl.hypot(ty).max(1e-6);
            let (tl, ty) = (tl / tlen, ty / tlen);
            let r = t_tip * 0.5;
            let cl = il + inl * r;
            let cy = iy + iny * r;
            let ang = PI * t;
            let zb = cl - inl * r * ang.cos() + tl * r * ang.sin();
            let yb = cy - iny * r * ang.cos() + ty * r * ang.sin();
            (crest_a + 0.05 * t, hs, zb, yb, 0.9 * w.w, 1.0)
        } else if v < 0.76 {
            let t = (v - 0.52) / 0.24;
            let (za, ya) = back_at(t * 0.5);
            let phi_out_end = 150.0_f32.to_radians();
            let phi = phi_end + (phi_out_end - phi_end) * t;
            let (il, iy, inl, iny) = self.inner_ellipse(phi);
            let th = if phi < 0.5 * PI {
                t_tip + (t_root - t_tip) * smoothstep(phi_end, 0.5 * PI, phi)
            } else {
                t_root + (0.36 * h - t_root) * smoothstep(0.5 * PI, phi_out_end, phi)
            };
            let zb = il + inl * th;
            let yb = iy + iny * th;
            let foam = 0.75 * w.w * smoothstep(0.2, 0.0, t);
            (za, ya, zb, yb, foam, smoothstep(0.3, 0.0, t))
        } else if v < 0.90 {
            let t = (v - 0.76) / 0.14;
            let (za, ya) = back_at(0.5 + 0.5 * t);
            let phi_out_end = 150.0_f32.to_radians();
            let (il, iy, inl, iny) = self.inner_ellipse(phi_out_end);
            let th = 0.36 * h;
            let op_z = il + inl * th;
            let op_y = iy + iny * th;
            let zb = op_z - back_len * t;
            let yb = op_y * (0.5 * (1.0 + (PI * t).cos())).powf(0.85);
            (za, ya, zb, yb, 0.0, 0.0)
        } else {
            let t = (v - 0.90) / 0.10;
            let e = t * t;
            let phi_out_end = 150.0_f32.to_radians();
            let (il, _, inl, _) = self.inner_ellipse(phi_out_end);
            let op_z = il + inl * (0.36 * h);
            let za = lerp_f32(back_a - 0.4, z_back, e);
            let zb = lerp_f32(op_z - back_len - 0.4, z_back, e);
            (za, 0.0, zb, 0.0, 0.0, 0.0)
        };

        y_b -= drop_w * lip_drop;
        let mut l = lerp_f32(l_a, l_b, w.m);
        let mut y = lerp_f32(y_a, y_b, w.m);
        if w.c > 0.0 {
            let bore = 0.28 * h * (-((l + 0.2 * a) / (1.1 * h)).powi(2)).exp();
            y = y * (1.0 - 0.8 * w.c) + bore * w.c;
            l *= 1.0 - 0.35 * w.c;
            foam = foam.max(w.c * smoothstep(-0.6 * h, 0.4 * h, l) * 0.95 + w.c * 0.25);
        }
        y *= w.fade;
        foam = (foam * w.fade).clamp(0.0, 1.0);
        (l, y, foam)
    }

    /// Generate live curling barrel mesh vertices `(position, normal, foam, uv)` for wgpu
    /// rendering with 1:1 CPU/GPU parity.
    ///
    /// Grid layout: `u_count = u_segs.max(2)` columns along the peel axis `d` (clustered
    /// densely through the barrel & curl) by `v_count = v_segs.max(2)` profile points around
    /// the cross-section (`front flat -> inner face -> ceiling -> lip -> back`).
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn build_barrel_mesh_points(
        &self,
        time_s: f32,
        u_segs: usize,
        v_segs: usize,
    ) -> Vec<([f32; 3], [f32; 3], f32, [f32; 2])> {
        let nu = u_segs.max(2);
        let nv = v_segs.max(2);
        let h = self.config.wave_height_m.max(0.5);
        let tube_len = self.config.tube_length_m.max(2.0);
        let d_min = -(tube_len + 3.0 * h + 24.0);
        let d_max = 6.5 * h + 24.0;

        // Build non-uniform column spacing crowded around the barrel + curl.
        let mut cols = Vec::with_capacity(nu);
        for i in 0..nu {
            let u = i as f32 / (nu - 1) as f32;
            // S-curve concentration around the barrel/curl region
            let d = d_min + (d_max - d_min) * u;
            cols.push(d);
        }

        let total = nu * nv;
        let mut positions = vec![Vec3::ZERO; total];
        let mut foams = vec![0.0_f32; total];
        let mut uvs = vec![[0.0_f32; 2]; total];

        for (i, &d) in cols.iter().enumerate().take(nu) {
            let u_norm = i as f32 / (nu - 1) as f32;
            for j in 0..nv {
                let v_norm = j as f32 / (nv - 1) as f32;
                let (l, y, foam) = self.eval_section_profile(d, v_norm);
                let xz = self.local_to_world(d, l, time_s);
                let idx = j * nu + i;
                positions[idx] = Vec3::new(xz.x, y, xz.y);
                foams[idx] = foam;
                uvs[idx] = [u_norm, v_norm];
            }
        }

        // Compute smooth vertex normals via central differences.
        let peel_sign = self.peel_sign();
        let mut out = Vec::with_capacity(total);
        for j in 0..nv {
            for i in 0..nu {
                let idx = j * nu + i;
                let i0 = i.saturating_sub(1);
                let i1 = (i + 1).min(nu - 1);
                let j0 = j.saturating_sub(1);
                let j1 = (j + 1).min(nv - 1);

                let du = positions[j * nu + i1] - positions[j * nu + i0];
                let dv = positions[j1 * nu + i] - positions[j0 * nu + i];
                let mut n = du.cross(dv);
                if peel_sign < 0.0 {
                    n = -n;
                }
                let n = if n.length_squared() > 1e-10 {
                    n.normalize()
                } else {
                    Vec3::Y
                };

                let p = positions[idx];
                out.push(([p.x, p.y, p.z], [n.x, n.y, n.z], foams[idx], uvs[idx]));
            }
        }
        out
    }
}

/// Per-tick rider control input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SurfInput {
    /// Forward drive / paddle / trim throttle in `[-1.0, 1.0]`.
    pub throttle: f32,
    /// Carving / air-spin steering in `[-1.0, 1.0]` (`+1` = left, `-1` = right).
    pub steer: f32,
    /// Crouch / pump impulse on the wave face.
    pub pump_crouch: bool,
    /// Ollie / lip launch jump button.
    pub jump_pressed: bool,
    /// Board grab during air tricks (or rail-grab stability inside the tube).
    pub grab_trick: bool,
    /// Tube balance / trim lean correction in `[-1.0, 1.0]`.
    pub trim_lean: f32,
}

/// Deterministic tube-riding balance meter.
///
/// Mirrors `BalanceMeter` (`suprasurfer/src/game/BalanceMeter.js`), with deterministic
/// initial perturbation (no RNG) for bit-exact replay parity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BalanceMeter {
    /// Current balance position: `[-1.0, 1.0]` is safe; `|balance| > 1.0` causes a wipeout.
    pub balance: f32,
    /// Balance drift velocity.
    pub acc: f32,
    /// Accumulated tube time in seconds.
    pub total_time: f32,
    /// Difficulty time scale (seconds to full instability ramp).
    pub time_to_full: f32,
    /// Stability multiplier (`< 1.0` is more stable, e.g. in pocket sweet spot or rail grab).
    pub stability: f32,
    carry_s: f32,
    kick_sign: f32,
}

impl Default for BalanceMeter {
    fn default() -> Self {
        Self::new(3.0, 0.6)
    }
}

impl BalanceMeter {
    /// Initialize a new balance meter (`base_time = 3.0`, `stat_bonus = 0.6` default).
    #[must_use]
    pub fn new(base_time: f32, stat_bonus: f32) -> Self {
        let time_to_full = (base_time + base_time * stat_bonus).max(0.5);
        Self {
            balance: 0.0,
            acc: 0.0,
            total_time: time_to_full * 0.5,
            time_to_full,
            stability: 1.0,
            carry_s: 0.0,
            kick_sign: 1.0,
        }
    }

    /// Reset balance meter for a fresh barrel entry.
    pub fn reset(&mut self, kick_positive: bool) {
        self.balance = 0.0;
        self.acc = 0.0;
        self.total_time = self.time_to_full * 0.5;
        self.carry_s = 0.0;
        self.kick_sign = if kick_positive { 1.0 } else { -1.0 };
    }

    /// Maximum 60 Hz internal substeps executed in a single `BalanceMeter::update` call.
    /// Caps huge finite `dt` inputs so a single frame cannot stall or lose `carry_s` precision.
    const MAX_UPDATE_SUBSTEPS: u32 = 300;
    /// Maximum accumulated carry time accepted in one call (`MAX_UPDATE_SUBSTEPS * SURF_FIXED_DT`).
    const MAX_CARRY_S: f32 = (Self::MAX_UPDATE_SUBSTEPS as f32) * SURF_FIXED_DT;

    /// Advance the balance meter using fixed 60 Hz internal ticks.
    /// Returns the updated balance value (`|balance| <= 1.0` is safe).
    pub fn update(&mut self, trim_direction: f32, stability: f32, dt: f32) -> f32 {
        if stability.is_finite() {
            self.stability = stability.clamp(0.35, 1.6);
        }
        if !self.carry_s.is_finite() || self.carry_s < 0.0 {
            self.carry_s = 0.0;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return self.balance;
        }
        let dir = if trim_direction.is_finite() {
            trim_direction.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.carry_s = (self.carry_s + dt.min(Self::MAX_CARRY_S)).min(Self::MAX_CARRY_S);
        let mut steps = 0_u32;
        while self.carry_s >= SURF_FIXED_DT - 1e-6 && steps < Self::MAX_UPDATE_SUBSTEPS {
            self.carry_s = (self.carry_s - SURF_FIXED_DT).max(0.0);
            self.tick(dir);
            steps += 1;
        }
        self.balance
    }

    fn tick(&mut self, direction: f32) {
        self.total_time += SURF_FIXED_DT;
        let to_full = self.total_time / self.time_to_full;
        if self.balance == 0.0 {
            let kick = BM_USER_BALANCE_INC * SURF_FIXED_DT * to_full * BM_DELTA_OFFSET;
            self.balance = self.kick_sign * kick;
        }
        self.acc +=
            direction * BM_USER_BALANCE_INC * (SURF_FIXED_DT * 0.5) * to_full * BM_DELTA_OFFSET;
        let drift = BM_TIME_BALANCE_INC
            * SURF_FIXED_DT
            * self.balance.abs()
            * BM_BALANCE_SCALE
            * self.stability;
        if self.acc >= 0.0 {
            self.acc += drift;
        } else {
            self.acc -= drift;
        }
        self.acc *= BM_ACC_DAMPING;
        self.balance += self.acc * self.stability;
    }

    /// True when the rider has lost tube balance (`|balance| > 1.0`).
    #[must_use]
    pub fn is_wiped_out(&self) -> bool {
        self.balance.abs() > 1.0
    }
}

/// Registered trick classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfTrickKind {
    Air360,
    GrabSpin,
    LipBoost,
    BarrelTube,
    BigAir,
}

impl SurfTrickKind {
    /// Human-readable HUD name for this trick.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Air360 => "360 Air",
            Self::GrabSpin => "Grab Spin",
            Self::LipBoost => "Lip Boost",
            Self::BarrelTube => "Barrel Tube",
            Self::BigAir => "Big Air",
        }
    }

    #[must_use]
    const fn disc(self) -> u32 {
        match self {
            Self::Air360 => 1,
            Self::GrabSpin => 2,
            Self::LipBoost => 3,
            Self::BarrelTube => 4,
            Self::BigAir => 5,
        }
    }
}

/// Event emitted when a trick or clean barrel exit is banked.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfTrickEvent {
    pub kind: SurfTrickKind,
    pub base_points: u32,
    pub awarded_points: u32,
    pub combo: u32,
    pub repeat_multiplier: f32,
}

/// Per-tick telemetry returned by [`SurfboardController::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfStepOutput {
    pub speed_mps: f32,
    pub grounded: bool,
    pub in_barrel: bool,
    pub just_landed_clean: bool,
    pub just_wiped_out: bool,
    pub spit_out_triggered: bool,
    pub trick_event: Option<SurfTrickEvent>,
    pub wave_sample: WaveSample,
}

/// 5-ray analytic surfboard physics controller with barrel tube riding & air tricks.
///
/// Mirrors `Rider` (`3jsurftricky/src/game/Rider.js`), `Tricks` (`Tricks.js`), and
/// `Surfer` / `BalanceMeter` (`suprasurfer/src/perfect/Surfer.js`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfboardController {
    pub config: SurfFeelConfig,
    pub position: Vec3,
    pub velocity: Vec3,
    /// Board heading in radians (`forward = (sin(yaw), 0, cos(yaw))`).
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub turn_rate: f32,
    pub surface_normal: Vec3,
    pub grounded: bool,
    pub in_barrel: bool,
    pub air_frames: u32,
    pub ground_frames: u32,
    pub zero_drag_timer: f32,
    pub wipeout_timer: f32,
    pub pump_cooldown: f32,
    pub balance_meter: BalanceMeter,
    pub tube_time_s: f32,
    pub tube_score_accum: f32,
    pub score: u64,
    pub combo_count: u32,
    pub combo_timer: f32,
    pub last_trick_kind: Option<SurfTrickKind>,
    pub repeat_trick_count: u32,
    pub last_trick_event: Option<SurfTrickEvent>,
    /// Smoothed contact heights for the 5 hull rays: `[nose, tail, left_rail, right_rail, center]`.
    pub ray_contacts: [f32; 5],
    pub last_wave_sample: WaveSample,
    pub spit_out_bursts: u32,
    pub clean_landings: u32,
    pub wipeouts: u32,

    was_grounded: bool,
    was_in_barrel: bool,
    was_pump_crouch: bool,
    was_jump_pressed: bool,
    air_spin_accum: f32,
    air_grab_frames: u32,
    launched_from_lip: bool,
    contact_initialized: bool,
    sim_time_s: f32,
    tick_count: u64,
}

impl SurfboardController {
    /// Create a new surfboard controller placed at `spawn_xz` on `wave` facing `initial_yaw`.
    #[must_use]
    pub fn new(wave: &PerfectWaveField, spawn_xz: Vec2, initial_yaw: f32) -> Self {
        let sample = wave.sample_wave(spawn_xz, 0.0);
        let y = sample.height + SUSPENSION_REST_LEN;
        Self {
            config: wave.config,
            position: Vec3::new(spawn_xz.x, y, spawn_xz.y),
            velocity: Vec3::ZERO,
            yaw: wrap_angle(initial_yaw),
            pitch: 0.0,
            roll: 0.0,
            turn_rate: 0.0,
            surface_normal: sample.normal,
            grounded: true,
            in_barrel: sample.in_barrel,
            air_frames: 0,
            ground_frames: 0,
            zero_drag_timer: 0.0,
            wipeout_timer: 0.0,
            pump_cooldown: 0.0,
            balance_meter: BalanceMeter::default(),
            tube_time_s: 0.0,
            tube_score_accum: 0.0,
            score: 0,
            combo_count: 0,
            combo_timer: 0.0,
            last_trick_kind: None,
            repeat_trick_count: 0,
            last_trick_event: None,
            ray_contacts: [sample.height; 5],
            last_wave_sample: sample,
            spit_out_bursts: 0,
            clean_landings: 0,
            wipeouts: 0,
            was_grounded: true,
            was_in_barrel: sample.in_barrel,
            was_pump_crouch: false,
            was_jump_pressed: false,
            air_spin_accum: 0.0,
            air_grab_frames: 0,
            launched_from_lip: false,
            contact_initialized: false,
            sim_time_s: 0.0,
            tick_count: 0,
        }
    }

    /// Horizontal forward unit vector derived from `yaw`.
    #[must_use]
    pub fn forward_xz(&self) -> Vec2 {
        Vec2::new(self.yaw.sin(), self.yaw.cos())
    }

    /// Horizontal right unit vector derived from `yaw`.
    #[must_use]
    pub fn right_xz(&self) -> Vec2 {
        Vec2::new(self.yaw.cos(), -self.yaw.sin())
    }

    /// Advance the surfboard simulation by `dt` seconds against `wave`.
    pub fn step(&mut self, wave: &PerfectWaveField, input: SurfInput, dt: f32) -> SurfStepOutput {
        let dt = dt.clamp(1e-4, 0.05);
        self.sim_time_s += dt;
        self.tick_count = self.tick_count.wrapping_add(1);
        let t = self.sim_time_s;

        let throttle = input.throttle.clamp(-1.0, 1.0);
        let steer = input.steer.clamp(-1.0, 1.0);
        let trim_lean = input.trim_lean.clamp(-1.0, 1.0);

        // Update timers.
        if self.combo_timer > 0.0 {
            self.combo_timer = (self.combo_timer - dt).max(0.0);
            if self.combo_timer == 0.0 {
                self.combo_count = 0;
                self.last_trick_kind = None;
                self.repeat_trick_count = 0;
            }
        }
        if self.zero_drag_timer > 0.0 {
            self.zero_drag_timer = (self.zero_drag_timer - dt).max(0.0);
        }
        if self.wipeout_timer > 0.0 {
            self.wipeout_timer = (self.wipeout_timer - dt).max(0.0);
        }
        if self.pump_cooldown > 0.0 {
            self.pump_cooldown = (self.pump_cooldown - dt).max(0.0);
        }

        let fwd = self.forward_xz();
        let rgt = self.right_xz();

        // --- 1. 5-ray analytic hull suspension (nose, tail, left rail, right rail, center) ---
        let ray_offsets: [(f32, f32); 5] = [
            (0.0, BOARD_HALF_LENGTH),  // 0: nose
            (0.0, -BOARD_HALF_LENGTH), // 1: tail
            (-BOARD_HALF_WIDTH, 0.0),  // 2: left rail
            (BOARD_HALF_WIDTH, 0.0),   // 3: right rail
            (0.0, 0.0),                // 4: center
        ];

        let mut normal_sum = Vec3::ZERO;
        let mut hits = 0_u32;
        let mut spring_accel_y = 0.0_f32;
        let mut center_sample = WaveSample::default();

        for (i, &(ox, oz)) in ray_offsets.iter().enumerate() {
            let ray_xz = Vec2::new(self.position.x, self.position.z) + rgt * ox + fwd * oz;
            let sample = wave.sample_wave(ray_xz, t);
            if i == 4 {
                center_sample = sample;
            }
            let oy = self.position.y + SUSPENSION_RAY_DROP;
            let toi = oy - sample.height;
            let contact_target = if toi < SUSPENSION_RAY_LEN {
                sample.height
            } else {
                oy - SUSPENSION_RAY_LEN
            };
            self.ray_contacts[i] = if self.contact_initialized {
                lerp_f32(
                    self.ray_contacts[i],
                    contact_target,
                    BOARD_CONTACT_SMOOTH * dt,
                )
            } else {
                contact_target
            };

            if toi <= SUSPENSION_RAY_LEN {
                hits += 1;
                normal_sum += sample.normal;
                let compression = SUSPENSION_REST_LEN - toi;
                let damp = if self.velocity.y < 0.0 {
                    self.config.suspension_damp * SUSPENSION_DAMP_FALLING_MULT
                } else {
                    self.config.suspension_damp
                };
                spring_accel_y +=
                    self.config.suspension_spring * compression - damp * self.velocity.y;
            }
        }
        self.contact_initialized = true;
        self.grounded = hits > 0;
        self.last_wave_sample = center_sample;

        // Smooth surface normal from ray hits.
        if hits > 0 {
            let avg_n = (normal_sum / hits as f32).normalize_or_zero();
            if avg_n.y > NORMAL_MIN_Y {
                self.surface_normal = self
                    .surface_normal
                    .lerp(avg_n, NORMAL_LERP)
                    .normalize_or_zero();
            }
        }

        // Compute hull pitch & roll from the 5-ray contacts.
        let hull_pitch =
            ((self.ray_contacts[0] - self.ray_contacts[1]) / (2.0 * BOARD_HALF_LENGTH)).atan();
        let hull_roll =
            ((self.ray_contacts[2] - self.ray_contacts[3]) / (2.0 * BOARD_HALF_WIDTH)).atan();

        let mut accel = Vec3::ZERO;
        if self.grounded {
            accel.y = -GRAVITY_MPS2 + spring_accel_y;
        } else {
            accel.y = -AIR_GRAVITY_MPS2;
        }

        // --- 2. Takeoff / Landing detection & Air Trick scoring ---
        let mut just_landed_clean = false;
        let mut just_wiped_out = false;
        let mut spit_out_triggered = false;
        let mut trick_event: Option<SurfTrickEvent> = None;

        if self.grounded && !self.was_grounded {
            // Landed from air!
            if self.air_frames >= self.config.air_frames_for_trick {
                let tol = self.config.landing_alignment_tolerance;
                if self.pitch.abs() <= tol && self.roll.abs() <= tol {
                    // Clean landing!
                    just_landed_clean = true;
                    self.clean_landings = self.clean_landings.saturating_add(1);
                    self.velocity.x += fwd.x * self.config.clean_landing_kick_mps;
                    self.velocity.z += fwd.y * self.config.clean_landing_kick_mps;
                    self.zero_drag_timer = self.config.clean_landing_zero_drag_secs;

                    let spin_deg = self.air_spin_accum.abs().to_degrees();
                    let (kind, base_pts) = if self.air_grab_frames >= 6 && spin_deg >= 135.0 {
                        (SurfTrickKind::GrabSpin, 450 + (spin_deg * 2.0) as u32)
                    } else if spin_deg >= 270.0 {
                        (SurfTrickKind::Air360, 400 + (spin_deg * 2.2) as u32)
                    } else if self.launched_from_lip {
                        (SurfTrickKind::LipBoost, 350 + (self.air_frames * 4))
                    } else {
                        (SurfTrickKind::BigAir, 250 + (self.air_frames * 4))
                    };
                    let ev = self.bank_trick(kind, base_pts);
                    trick_event = Some(ev);
                } else {
                    // Crooked landing -> wipeout!
                    just_wiped_out = true;
                    self.apply_wipeout();
                }
            }

            // Re-align heading subtly on landing if moving fast.
            let hs = self.velocity.x.hypot(self.velocity.z);
            if hs > GRIP_EXTRA_MIN_SPEED && !just_wiped_out {
                let vel_yaw = self.velocity.x.atan2(self.velocity.z);
                self.yaw = wrap_angle(self.yaw + wrap_angle(vel_yaw - self.yaw) * 0.35);
            }
            self.air_frames = 0;
            self.air_spin_accum = 0.0;
            self.air_grab_frames = 0;
            self.launched_from_lip = false;
        } else if !self.grounded && self.was_grounded {
            // Took off into air!
            self.air_frames = 0;
            self.air_spin_accum = 0.0;
            self.air_grab_frames = 0;
            self.launched_from_lip =
                center_sample.slope_grade > 0.35 || center_sample.pocket_factor > 0.35;
        }
        self.was_grounded = self.grounded;

        let speed = self.velocity.length();

        // --- 3. Steering, Carving, & Air Spin ---
        if self.grounded {
            self.ground_frames = self.ground_frames.saturating_add(1);
            let speed_ratio = (speed / self.config.max_speed_mps.max(1.0)).clamp(0.0, 1.0);
            let max_turn = lerp_f32(
                self.config.turn_rate_low_speed_rad_s,
                self.config.turn_rate_high_speed_rad_s,
                speed_ratio,
            );
            let target_turn = steer * max_turn;
            self.turn_rate = lerp_f32(self.turn_rate, target_turn, TURN_RATE_LERP * dt);
            self.yaw = wrap_angle(self.yaw + self.turn_rate * dt);

            // Pitch/roll blend rider carve lean with 5-ray hull slope alignment.
            let pitch_target = hull_pitch * 0.65 - throttle * PITCH_MAX_RAD * (1.0 - speed_ratio);
            let roll_target = hull_roll * 0.5 - steer * ROLL_MAX_RAD;
            let pitch_rate = if throttle.abs() > 0.01 {
                LEAN_IN_RATE
            } else {
                LEAN_OUT_RATE
            };
            let roll_rate = if steer.abs() > 0.01 {
                LEAN_IN_RATE
            } else {
                LEAN_OUT_RATE
            };
            self.pitch = lerp_f32(self.pitch, pitch_target, pitch_rate * dt);
            self.roll = lerp_f32(self.roll, roll_target, roll_rate * dt);
        } else {
            self.ground_frames = 0;
            self.air_frames = self.air_frames.saturating_add(1);
            // Fast air yaw spin!
            let dyaw = steer * self.config.air_yaw_rate_rad_s * dt;
            self.yaw = wrap_angle(self.yaw + dyaw);
            self.air_spin_accum += dyaw;
            if input.grab_trick {
                self.air_grab_frames = self.air_grab_frames.saturating_add(1);
            }
            if throttle.abs() > 0.05 {
                self.pitch += throttle * AIR_FLIP_RATE_RAD_S * dt;
            } else {
                self.pitch = lerp_f32(self.pitch, 0.0, ROLL_DECAY_AIR_RATE * dt);
            }
            self.roll = lerp_f32(self.roll, 0.0, ROLL_DECAY_AIR_RATE * dt);
        }

        let fwd = self.forward_xz();

        // --- 4. Grounded Wave Forces: Gravity down face, Throttle, Pumping, Foam-ball push, Carving ---
        if self.grounded && self.wipeout_timer <= 0.0 {
            // (a) Gravity down the wave face, capped uphill at 0.8 * throttle so no wall is a trap.
            let n = center_sample.normal;
            let slope_pull_x = GRAVITY_MPS2 * n.x * n.y;
            let slope_pull_z = GRAVITY_MPS2 * n.z * n.y;
            let mut pull = Vec2::new(slope_pull_x, slope_pull_z);
            let along = pull.dot(fwd);
            let uphill_limit = -self.config.throttle_accel_mps2 * SLOPE_UPHILL_CAP_RATIO;
            if along < uphill_limit && along < -1e-5 {
                let s = uphill_limit / along;
                pull *= s;
            }
            accel.x += pull.x;
            accel.z += pull.y;

            // (b) Throttle drive along board heading.
            if throttle > 0.0 && speed < self.config.max_speed_mps {
                accel.x += fwd.x * throttle * self.config.throttle_accel_mps2;
                accel.z += fwd.y * throttle * self.config.throttle_accel_mps2;
            } else if throttle < 0.0 {
                // Stall / check speed (useful to pull deep into the barrel)
                accel.x += fwd.x * throttle * self.config.throttle_accel_mps2 * 0.55;
                accel.z += fwd.y * throttle * self.config.throttle_accel_mps2 * 0.55;
            }

            // (c) Face pumping speed boost (rising edge of pump_crouch on the wave face).
            if input.pump_crouch
                && !self.was_pump_crouch
                && self.pump_cooldown <= 0.0
                && (center_sample.slope_grade > 0.04 || center_sample.pocket_factor > 0.1)
            {
                let pump_boost =
                    1.65 * (1.0 - (speed / (self.config.max_speed_mps * 1.15)).clamp(0.0, 0.9));
                self.velocity.x += fwd.x * pump_boost;
                self.velocity.z += fwd.y * pump_boost;
                self.pump_cooldown = 0.35;
            }

            // (d) Wave pocket & foam-ball flow push.
            let flow_gain = 0.55 + 0.65 * center_sample.pocket_factor;
            accel.x += center_sample.flow_velocity.x * flow_gain;
            accel.z += center_sample.flow_velocity.z * flow_gain;

            // (e) Rail-bite carving: velocity swings onto board heading.
            let hs = self.velocity.x.hypot(self.velocity.z);
            let carving = steer.abs() > 0.05;
            let grip_rate = if carving {
                self.config.heading_pull_carving
            } else {
                self.config.heading_pull_straight
            };
            accel.x += (fwd.x * hs - self.velocity.x) * grip_rate;
            accel.z += (fwd.y * hs - self.velocity.z) * grip_rate;
            if carving && hs > GRIP_EXTRA_MIN_SPEED {
                accel.x += (fwd.x * hs - self.velocity.x) * GRIP_EXTRA;
                accel.z += (fwd.y * hs - self.velocity.z) * GRIP_EXTRA;
            }
        }
        self.was_pump_crouch = input.pump_crouch;

        // --- 5. BalanceMeter Tube Riding & Spit-Out Burst ---
        self.in_barrel = self.grounded && center_sample.in_barrel && self.wipeout_timer <= 0.0;
        if self.in_barrel {
            if !self.was_in_barrel {
                self.balance_meter.reset((self.tick_count & 1) == 0);
                self.tube_time_s = 0.0;
                self.tube_score_accum = 0.0;
            }
            // Pocket sweet spot and rail grab improve tube stability.
            let grab_stab = if input.grab_trick { 0.72 } else { 1.0 };
            let pocket_stab = 1.15 - 0.35 * center_sample.pocket_factor;
            self.balance_meter
                .update(trim_lean, grab_stab * pocket_stab, dt);

            self.tube_time_s += dt;
            let pts_per_sec = 240.0 + 180.0 * center_sample.pocket_factor;
            self.tube_score_accum += pts_per_sec * dt;

            if self.balance_meter.is_wiped_out() {
                just_wiped_out = true;
                self.in_barrel = false;
                self.tube_time_s = 0.0;
                self.tube_score_accum = 0.0;
                self.apply_wipeout();
            }
        } else if self.was_in_barrel && !just_wiped_out {
            // Exited the barrel cleanly! Award tube score + spit-out speed burst!
            if self.tube_time_s >= 0.25 {
                spit_out_triggered = true;
                self.spit_out_bursts = self.spit_out_bursts.saturating_add(1);
                let peel_dir = wave.peel_axis * wave.peel_sign();
                let burst_dir = (fwd * 0.65 + peel_dir * 0.35).normalize_or_zero();
                let burst_speed = 2.4 * self.config.foam_ball_push_gain;
                self.velocity.x += burst_dir.x * burst_speed;
                self.velocity.z += burst_dir.y * burst_speed;
                self.zero_drag_timer = self.zero_drag_timer.max(1.0);

                let base_pts = self.tube_score_accum.round().max(150.0) as u32;
                let ev = self.bank_trick(SurfTrickKind::BarrelTube, base_pts);
                trick_event = Some(ev);
            }
            self.tube_time_s = 0.0;
            self.tube_score_accum = 0.0;
        }
        self.was_in_barrel = self.in_barrel;

        // --- 6. Lip Launch / Ollie Jump ---
        if input.jump_pressed
            && !self.was_jump_pressed
            && self.grounded
            && self.wipeout_timer <= 0.0
        {
            let lip_bonus = 1.0 + 0.35 * center_sample.slope_grade.clamp(0.0, 1.0);
            self.velocity.y = self.velocity.y.max(0.0) + self.config.jump_impulse_mps * lip_bonus;
            self.grounded = false;
            self.launched_from_lip =
                center_sample.slope_grade > 0.25 || center_sample.pocket_factor > 0.3;
        }
        self.was_jump_pressed = input.jump_pressed;

        // --- 7. Integrate velocity & position with Rapier-equivalent linear damping ---
        self.velocity += accel * dt;
        let damping = if self.zero_drag_timer > 0.0 {
            0.0
        } else if self.wipeout_timer > 0.0 {
            2.4
        } else {
            LINEAR_DAMPING
        };
        let damp_factor = 1.0 / (1.0 + damping * dt);
        self.velocity *= damp_factor;

        // Clamp horizontal speed gracefully (allow clean-landing / spit-out burst headroom).
        let speed_cap = self.config.max_speed_mps * 1.35;
        let h_speed = self.velocity.x.hypot(self.velocity.z);
        if h_speed > speed_cap {
            let s = speed_cap / h_speed;
            self.velocity.x *= s;
            self.velocity.z *= s;
        }

        self.position += self.velocity * dt;

        // Prevent the hull belly from ever sinking beneath the analytic water surface.
        let post_sample =
            wave.sample_wave(Vec2::new(self.position.x, self.position.z), self.sim_time_s);
        let floor_y = post_sample.height + BOARD_HULL_CLEARANCE;
        if self.position.y < floor_y {
            self.position.y = floor_y;
            if self.velocity.y < 0.0 {
                self.velocity.y = 0.0;
            }
        }

        if let Some(ev) = trick_event {
            self.last_trick_event = Some(ev);
        }

        SurfStepOutput {
            speed_mps: self.velocity.length(),
            grounded: self.grounded,
            in_barrel: self.in_barrel,
            just_landed_clean,
            just_wiped_out,
            spit_out_triggered,
            trick_event,
            wave_sample: post_sample,
        }
    }

    fn bank_trick(&mut self, kind: SurfTrickKind, base_points: u32) -> SurfTrickEvent {
        if self.combo_timer > 0.0 && self.last_trick_kind == Some(kind) {
            self.repeat_trick_count = self.repeat_trick_count.saturating_add(1);
        } else {
            self.repeat_trick_count = 0;
        }
        self.last_trick_kind = Some(kind);
        self.combo_count = self.combo_count.saturating_add(1);
        self.combo_timer = self.config.combo_chain_grace_secs;

        let repeat_multiplier = self
            .config
            .repeat_trick_decay
            .clamp(0.1, 1.0)
            .powi(self.repeat_trick_count as i32);
        let awarded = ((base_points as f32) * repeat_multiplier * (self.combo_count as f32))
            .round()
            .max(1.0) as u32;
        self.score = self.score.saturating_add(u64::from(awarded));

        SurfTrickEvent {
            kind,
            base_points,
            awarded_points: awarded,
            combo: self.combo_count,
            repeat_multiplier,
        }
    }

    fn apply_wipeout(&mut self) {
        self.wipeouts = self.wipeouts.saturating_add(1);
        self.combo_count = 0;
        self.combo_timer = 0.0;
        self.last_trick_kind = None;
        self.repeat_trick_count = 0;
        self.zero_drag_timer = 0.0;
        self.wipeout_timer = 1.25;
        self.velocity.x *= 0.35;
        self.velocity.z *= 0.35;
        self.pitch = 0.0;
        self.roll = 0.0;
    }

    /// Deterministic 64-bit FNV-1a digest of the full controller simulation state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv1a_f32(&mut h, self.position.x);
        fnv1a_f32(&mut h, self.position.y);
        fnv1a_f32(&mut h, self.position.z);
        fnv1a_f32(&mut h, self.velocity.x);
        fnv1a_f32(&mut h, self.velocity.y);
        fnv1a_f32(&mut h, self.velocity.z);
        fnv1a_f32(&mut h, self.yaw);
        fnv1a_f32(&mut h, self.pitch);
        fnv1a_f32(&mut h, self.roll);
        fnv1a_f32(&mut h, self.turn_rate);
        fnv1a_bool(&mut h, self.grounded);
        fnv1a_bool(&mut h, self.in_barrel);
        fnv1a_u32(&mut h, self.air_frames);
        fnv1a_u32(&mut h, self.ground_frames);
        fnv1a_f32(&mut h, self.zero_drag_timer);
        fnv1a_f32(&mut h, self.wipeout_timer);
        fnv1a_f32(&mut h, self.balance_meter.balance);
        fnv1a_f32(&mut h, self.balance_meter.acc);
        fnv1a_f32(&mut h, self.tube_time_s);
        fnv1a_f32(&mut h, self.tube_score_accum);
        fnv1a_u64(&mut h, self.score);
        fnv1a_u32(&mut h, self.combo_count);
        fnv1a_f32(&mut h, self.combo_timer);
        fnv1a_u32(&mut h, self.last_trick_kind.map_or(0, SurfTrickKind::disc));
        fnv1a_u32(&mut h, self.repeat_trick_count);
        for c in self.ray_contacts {
            fnv1a_f32(&mut h, c);
        }
        fnv1a_u32(&mut h, self.spit_out_bursts);
        fnv1a_u32(&mut h, self.clean_landings);
        fnv1a_u32(&mut h, self.wipeouts);
        fnv1a_u64(&mut h, self.tick_count);
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_wave_height_normal_barrel_and_mesh_parity() {
        let wave = PerfectWaveField::default();

        // Sample inside the barrel pocket (d = -10m behind curl, l = -0.8m on inner wall).
        let barrel_xz = wave.local_to_world(-10.0, -0.8, 0.0);
        let s_barrel = wave.sample_wave(barrel_xz, 0.0);
        assert!(
            s_barrel.in_barrel,
            "expected point (-10, -0.8) to be inside barrel"
        );
        assert!(
            s_barrel.lip_overhang_y > s_barrel.height + 1.5,
            "expected curling lip overhang above rider, got overhang={} height={}",
            s_barrel.lip_overhang_y,
            s_barrel.height
        );
        assert!(
            s_barrel.pocket_factor > 0.35,
            "expected high pocket energy inside barrel"
        );
        assert!((s_barrel.normal.length() - 1.0).abs() < 1e-4);

        // Sample on the open shoulder ahead of the curl (d = 14m, l = 0m).
        let shoulder_xz = wave.local_to_world(14.0, 0.0, 0.0);
        let s_shoulder = wave.sample_wave(shoulder_xz, 0.0);
        assert!(
            !s_shoulder.in_barrel,
            "shoulder should not be inside barrel"
        );
        assert!(
            s_shoulder.height > 1.0,
            "shoulder swell should rise above sea level"
        );
        assert!(s_shoulder.slope_grade > 0.05);

        // Sample in the foam ball behind the tube (d = -32m, l = 0m).
        let foam_xz = wave.local_to_world(-32.0, 0.0, 0.0);
        let s_foam = wave.sample_wave(foam_xz, 0.0);
        assert!(
            s_foam.foam > 0.25,
            "expected whitewater foam behind barrel, got {}",
            s_foam.foam
        );
        assert!(
            s_foam.flow_velocity.x > 0.5,
            "expected foam-ball push along peel axis"
        );

        // Verify live curling barrel mesh generation returns finite, normalized geometry.
        let mesh = wave.build_barrel_mesh_points(0.5, 24, 32);
        assert_eq!(mesh.len(), 24 * 32);
        let mut max_y = 0.0_f32;
        for (pos, nor, foam, uv) in &mesh {
            assert!(pos.iter().all(|v| v.is_finite()));
            assert!(nor.iter().all(|v| v.is_finite()));
            let nlen = Vec3::from_array(*nor).length();
            assert!((nlen - 1.0).abs() < 1e-3, "normal not unit length: {nlen}");
            assert!((0.0..=1.0).contains(foam));
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
            max_y = max_y.max(pos[1]);
        }
        assert!(
            max_y > wave.config.wave_height_m * 0.7,
            "mesh crest too low: {max_y}"
        );
    }

    #[test]
    fn five_ray_suspension_stability_and_rail_carving_turn_response() {
        let wave = PerfectWaveField::default();
        // Spawn on the open shoulder riding along +X (yaw = PI/2).
        let spawn = wave.local_to_world(18.0, 1.5, 0.0);
        let mut board = SurfboardController::new(&wave, spawn, PI * 0.5);

        // Straight throttle run: board should stay grounded, accelerate, and stay stable.
        for _ in 0..90 {
            let out = board.step(
                &wave,
                SurfInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                SURF_FIXED_DT,
            );
            assert!(out.speed_mps.is_finite());
        }
        assert!(
            board.grounded,
            "board should stay planted via 5-ray suspension"
        );
        let straight_speed = board.velocity.length();
        assert!(
            straight_speed > 5.0,
            "expected board to accelerate, got {straight_speed}"
        );
        let yaw_before_carve = board.yaw;

        // Carve hard left for 0.5s: yaw should turn cleanly and roll should lean into the carve.
        for _ in 0..30 {
            board.step(
                &wave,
                SurfInput {
                    throttle: 1.0,
                    steer: 1.0,
                    ..Default::default()
                },
                SURF_FIXED_DT,
            );
        }
        let yaw_delta = wrap_angle(board.yaw - yaw_before_carve);
        assert!(
            yaw_delta > 0.35,
            "expected strong carving yaw turn, got {yaw_delta}"
        );
        assert!(
            board.roll < -0.1,
            "expected board roll lean into left carve, got {}",
            board.roll
        );
    }

    #[test]
    fn tube_riding_balance_meter_score_and_spit_out() {
        let wave = PerfectWaveField::default();
        // Spawn inside the barrel matching the peel velocity so we ride inside the tube.
        let spawn = wave.local_to_world(-12.0, -0.5, 0.0);
        let mut board = SurfboardController::new(&wave, spawn, PI * 0.5);
        board.velocity = Vec3::new(wave.peel_speed(), 0.0, 0.0);

        let mut max_tube_time = 0.0_f32;
        let mut saw_in_barrel = false;
        let mut spit_out = false;

        // Ride inside the barrel for 1.0s with active trim_lean keeping balance centered.
        for _ in 0..60 {
            let trim = -board.balance_meter.balance.clamp(-1.0, 1.0);
            let out = board.step(
                &wave,
                SurfInput {
                    throttle: 0.45,
                    grab_trick: true,
                    trim_lean: trim,
                    ..Default::default()
                },
                SURF_FIXED_DT,
            );
            if out.in_barrel {
                saw_in_barrel = true;
                max_tube_time = max_tube_time.max(board.tube_time_s);
            }
            assert!(
                !board.balance_meter.is_wiped_out(),
                "active trim_lean should keep balance meter safe: {}",
                board.balance_meter.balance
            );
        }
        assert!(saw_in_barrel, "expected rider to be inside the barrel");
        assert!(
            max_tube_time >= 0.4,
            "expected sustained tube ride, got {max_tube_time}s"
        );

        // Now accelerate + pump out the mouth of the barrel to trigger clean exit & spit-out!
        for step_i in 0..240 {
            let trim = -board.balance_meter.balance.clamp(-1.0, 1.0);
            let out = board.step(
                &wave,
                SurfInput {
                    throttle: 1.0,
                    pump_crouch: step_i % 30 == 0,
                    trim_lean: trim,
                    ..Default::default()
                },
                SURF_FIXED_DT,
            );
            if out.spit_out_triggered {
                spit_out = true;
                break;
            }
        }
        assert!(
            spit_out,
            "expected clean barrel exit to trigger spit-out speed burst"
        );
        assert!(
            board.score >= 150,
            "expected barrel tube score banked, got {}",
            board.score
        );
        assert_eq!(board.spit_out_bursts, 1);
    }

    #[test]
    fn lip_launch_air_trick_clean_landing_kick_and_combo_decay() {
        let config = SurfFeelConfig {
            // Give extra jump impulse so a single test jump clears 45 air frames cleanly on flat/face.
            jump_impulse_mps: 6.5,
            ..SurfFeelConfig::default()
        };
        let wave = PerfectWaveField::new(Vec2::ZERO, Vec2::X, config);
        let spawn = wave.local_to_world(16.0, 0.5, 0.0);
        let mut board = SurfboardController::new(&wave, spawn, PI * 0.5);
        board.velocity = Vec3::new(9.0, 0.0, 0.0);

        // Execute two consecutive 360 Grab Spins within combo_chain_grace_secs to test:
        // 1) 45-frame air trick registration
        // 2) Clean landing kick + zero-drag boost
        // 3) Combo chain multiplier & repeat_trick_decay (0.75)
        let mut landed_events = Vec::new();
        for jump_idx in 0..2 {
            // Press jump on frame 0
            board.step(
                &wave,
                SurfInput {
                    throttle: 1.0,
                    jump_pressed: true,
                    ..Default::default()
                },
                SURF_FIXED_DT,
            );
            assert!(
                !board.grounded,
                "jump {jump_idx} should launch board airborne"
            );

            // Spin + grab in the air until landing
            let mut landed = false;
            for _ in 0..180 {
                let out = board.step(
                    &wave,
                    SurfInput {
                        throttle: 0.0,
                        steer: 1.0,
                        grab_trick: true,
                        ..Default::default()
                    },
                    SURF_FIXED_DT,
                );
                if out.just_landed_clean {
                    landed = true;
                    assert!(
                        board.zero_drag_timer >= config.clean_landing_zero_drag_secs - 0.05,
                        "expected zero-drag boost timer on clean landing"
                    );
                    if let Some(ev) = out.trick_event {
                        landed_events.push(ev);
                    }
                    break;
                }
            }
            assert!(landed, "expected clean landing on jump {jump_idx}");
            // Ride 10 grounded frames (< 1.8s combo grace) before second jump
            for _ in 0..10 {
                board.step(
                    &wave,
                    SurfInput {
                        throttle: 1.0,
                        ..Default::default()
                    },
                    SURF_FIXED_DT,
                );
            }
        }

        assert_eq!(landed_events.len(), 2);
        assert_eq!(landed_events[0].kind, SurfTrickKind::GrabSpin);
        assert_eq!(landed_events[0].combo, 1);
        assert!((landed_events[0].repeat_multiplier - 1.0).abs() < 1e-5);

        assert_eq!(landed_events[1].kind, SurfTrickKind::GrabSpin);
        assert_eq!(landed_events[1].combo, 2);
        assert!(
            (landed_events[1].repeat_multiplier - config.repeat_trick_decay).abs() < 1e-5,
            "expected repeat trick decay {}, got {}",
            config.repeat_trick_decay,
            landed_events[1].repeat_multiplier
        );
        assert_eq!(board.clean_landings, 2);
    }

    #[test]
    fn bit_exact_determinism_across_identical_runs() {
        let wave = PerfectWaveField::default();
        let spawn = wave.local_to_world(10.0, 0.2, 0.0);

        let run_sim = || {
            let mut board = SurfboardController::new(&wave, spawn, PI * 0.45);
            for i in 0..300 {
                let input = SurfInput {
                    throttle: if i % 90 < 75 { 1.0 } else { -0.2 },
                    steer: if i % 60 < 20 {
                        0.85
                    } else if i % 60 < 40 {
                        -0.6
                    } else {
                        0.0
                    },
                    pump_crouch: i % 45 == 10,
                    jump_pressed: i == 120 || i == 220,
                    grab_trick: (122..170).contains(&i),
                    trim_lean: ((i as f32) * 0.1).sin() * 0.5,
                };
                board.step(&wave, input, SURF_FIXED_DT);
            }
            (
                board.state_digest(),
                board.position,
                board.velocity,
                board.score,
            )
        };

        let (digest_a, pos_a, vel_a, score_a) = run_sim();
        let (digest_b, pos_b, vel_b, score_b) = run_sim();

        assert_eq!(digest_a, digest_b, "FNV-1a state digest must be bit-exact");
        assert_eq!(pos_a, pos_b);
        assert_eq!(vel_a, vel_b);
        assert_eq!(score_a, score_b);
    }

    #[test]
    fn wrap_angle_is_o1_and_finite_guarded() {
        assert_eq!(wrap_angle(0.0), 0.0);
        for x in [PI, -PI, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle(x);
            assert!(w.is_finite() && (-PI..=PI).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle(f32::NAN), 0.0);
    }

    #[test]
    fn balance_meter_nonfinite_and_huge_dt_bounded_without_hang() {
        let mut meter = BalanceMeter::default();
        let initial = meter.balance;

        // Non-finite / non-positive dt must return immediately without mutating balance or hanging.
        for bad_dt in [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -1.0,
            -1.0e12,
            0.0,
        ] {
            let b = meter.update(0.5, 1.0, bad_dt);
            assert_eq!(b, initial, "bad_dt={bad_dt} must not advance balance");
            assert!(meter.balance.is_finite());
            assert!(meter.acc.is_finite());
            assert!(meter.carry_s.is_finite());
        }

        // NaN trim/stability must not poison meter state.
        let b_nan_inputs = meter.update(f32::NAN, f32::NAN, SURF_FIXED_DT);
        assert!(b_nan_inputs.is_finite());
        assert!(meter.stability.is_finite());
        assert!(meter.acc.is_finite());

        // Huge finite dt where `carry_s - SURF_FIXED_DT == carry_s` in f32 must terminate boundedly.
        for huge_dt in [1.0e6_f32, 1.0e20_f32, f32::MAX] {
            let mut m = BalanceMeter::default();
            let b = m.update(0.0, 1.0, huge_dt);
            assert!(b.is_finite(), "huge_dt={huge_dt} produced non-finite balance");
            assert!(m.carry_s.is_finite() && m.carry_s >= 0.0 && m.carry_s < SURF_FIXED_DT);
        }

        // Normal fixed-step accumulation remains exact.
        let mut normal_one = BalanceMeter::default();
        let mut normal_split = BalanceMeter::default();
        let b1 = normal_one.update(0.25, 1.0, SURF_FIXED_DT * 3.0);
        for _ in 0..3 {
            normal_split.update(0.25, 1.0, SURF_FIXED_DT);
        }
        assert!((b1 - normal_split.balance).abs() < 1e-6);
    }
}
