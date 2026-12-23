// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lean, Data-Oriented 120 Hz Skateboard Locomotion, Board-Flick Trick Recognizer,
//! Grind/Manual/Transition Dynamics & Active-Ragdoll Bail Handoff (`skate_v2`).
//!
//! Deterministic engine-level skate physics (`MPL-2.0`, zero `unsafe`):
//! - **Decoupled Board / Body / Feet State** (`SkateRigV2`, `BoardPose`, `FootStance`,
//!   `SkateState`): independent board pitch/roll/yaw spin dynamics (`flip_vel`, `shuv_vel`)
//!   decoupled from rider center-of-mass and world-space foot-plant IK targets
//!   (`front_foot_target`, `back_foot_target`).
//! - **Lean-to-Carve & Powerslide Slip** (`PowerslideSlip`): truck steering with a
//!   lateral wheel grip / powerslide slip curve and curvature pump-gain on bowls and
//!   curved transitions.
//! - **120 Hz Dual-Stick Gesture Recognizer** (`FlickItBuffer`, `SkateTrick`): fixed-size
//!   ring buffer recognizing crouch-load + flick/scoop gestures (Ollie, Nollie, Kickflip,
//!   Heelflip, PopShuvit, Treflip) with pop height scaled by load duration and configurable
//!   catch timing (`auto_catch` vs manual catch).
//! - **Grind, Manual, Transition, Wallride & Bail Physics**: polyline rail/ledge snapping
//!   (`GrindRail`) with friction and balance meter, manual/nose-manual pitch balance,
//!   ground reverts, curved-ramp pumping, acid drops, spine transfers, wallride normal
//!   adhesion, landing alignment checks (>45° sideways or inverted triggers `Bailed` with
//!   exact linear/angular impulse handoff for [`ActiveRagdollRig`]), and canonical FNV-1a
//!   `state_digest()`.
//! - **Real terrain** ([`SkateField`], `skate_v2/field.rs`): bowls, quarter pipes, banks and
//!   hips given as one height function. The board keeps its own forward and up on any slope,
//!   leaves lips and kickers when the ground really falls away, spins and lands lined up with
//!   where it is going, and can be grabbed ([`SkateGrab`]).

use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};

use crate::active_ragdoll_locomotion::{ActiveRagdollRig, HumanoidSegment};

mod field;
pub use field::{AirPlan, FieldContact, SkateField, SkateGrab, TrickSpec, trick_spec};

/// Fixed simulation timestep for 120 Hz deterministic stepping.
pub const FIXED_DT_120HZ: f32 = 1.0 / 120.0;

/// Standard Earth gravity magnitude (`m/s²`).
pub const GRAVITY_MPS2: f32 = 9.81;

/// Ring buffer length for right-stick gesture recognition (300 ms at 120 Hz).
pub const FLICK_BUFFER_CAPACITY: usize = 36;

/// Standard skateboard deck half-length (`m`).
pub const DECK_HALF_LENGTH: f32 = 0.40;

/// Standard skateboard deck half-width (`m`).
pub const DECK_HALF_WIDTH: f32 = 0.105;

/// Nominal height of deck center above rolling surface (`m`).
pub const DECK_RIDE_HEIGHT: f32 = 0.10;

/// Standing rider center-of-mass height above the deck (`m`).
pub const RIDER_COM_HEIGHT: f32 = 0.92;

/// Maximum landing yaw/roll misalignment (`rad`, 45°) before triggering a bail.
pub const MAX_LANDING_MISALIGNMENT_RAD: f32 = FRAC_PI_4;

/// Rider foot stance on the deck.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FootStance {
    /// Left foot forward, right foot on tail.
    Regular,
    /// Right foot forward, left foot on tail.
    Goofy,
    /// Non-dominant foot forward, riding in opposite stance.
    Switch,
    /// Riding backwards in primary stance with tail leading.
    Fakie,
}

impl FootStance {
    /// Returns `+1.0` for left-forward stances (`Regular`/`Fakie`) and `-1.0` for
    /// right-forward stances (`Goofy`/`Switch`), mirroring lateral flick axes.
    #[must_use]
    pub const fn lateral_sign(self) -> f32 {
        match self {
            Self::Regular | Self::Fakie => 1.0,
            Self::Goofy | Self::Switch => -1.0,
        }
    }

    /// Flip stance after a 180° ground revert.
    #[must_use]
    pub const fn after_revert(self) -> Self {
        match self {
            Self::Regular => Self::Fakie,
            Self::Fakie => Self::Regular,
            Self::Goofy => Self::Switch,
            Self::Switch => Self::Goofy,
        }
    }
}

/// Primary locomotion state of the skate rig.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SkateState {
    Rolling,
    Pumping,
    Manual,
    NoseManual,
    Airborne,
    Grinding,
    Wallride,
    Bailed,
}

/// Recognized tricks and maneuver states.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SkateTrick {
    Ollie,
    Nollie,
    Kickflip,
    Heelflip,
    PopShuvit,
    Treflip,
    Manual,
    NoseManual,
    FiftyFiftyGrind,
    Boardslide,
    Revert,
    AcidDrop,
    SpineTransfer,
    Wallride,
    /// Kickflip with a 180° shove-it.
    VarialKickflip,
    /// Out of the top of a transition and back in, without a pop.
    Air,
    /// Grind on the back truck, nose up.
    FiveO,
    /// Grind on the front truck, tail up.
    Nosegrind,
}

/// Cause of a bail transition for telemetry and ragdoll impulse tuning.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BailReason {
    SidewaysLanding,
    InvertedLanding,
    GrindBalanceLoss,
    WallImpact,
}

/// Exact impulse handoff emitted when the rider bails, compatible with [`ActiveRagdollRig`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BailImpulseHandoff {
    /// World-space linear impulse (`N·s`) scaled to [`ActiveRagdollRig::total_mass_kg`].
    pub linear_impulse: Vec3,
    /// World-space rotational velocity kick (`rad/s`) to apply to the ragdoll pelvis.
    pub angular_impulse: Vec3,
    /// Primary segment receiving the impact impulse.
    pub struck_segment: HumanoidSegment,
    /// Ejected board linear velocity (`m/s`).
    pub board_eject_velocity: Vec3,
    /// Ejected board angular velocity (`rad/s`).
    pub board_eject_angular_velocity: Vec3,
    /// Landing angle misalignment (`rad`) that triggered the bail.
    pub impact_misalignment_rad: f32,
    /// Categorized reason for the bail.
    pub reason: BailReason,
}

impl BailImpulseHandoff {
    /// Deliver this bail's linear and angular impulse directly into an [`ActiveRagdollRig`].
    pub fn apply_to_ragdoll(&self, rig: &mut ActiveRagdollRig) {
        rig.apply_external_impulse(self.linear_impulse, self.struck_segment);
        let pelvis_idx = HumanoidSegment::Pelvis.index();
        rig.joints[pelvis_idx].angular_velocity += self.angular_impulse;
    }
}

/// Decoupled board pose and independent rotational dynamics.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BoardPose {
    /// World-space center of the skateboard deck (`m`).
    pub position: Vec3,
    /// World-space orientation of the deck.
    pub orientation: Quat,
    /// Board pitch angle relative to surface/rider frame (`rad`, nose-up positive).
    pub pitch_angle: f32,
    /// Independent longitudinal roll/flip angle (`rad`).
    pub flip_angle: f32,
    /// Independent yaw/shuvit angle relative to rider yaw (`rad`).
    pub shuv_angle: f32,
    /// Pitch angular velocity (`rad/s`).
    pub pitch_vel: f32,
    /// Flip (roll) angular velocity (`rad/s`).
    pub flip_vel: f32,
    /// Shuvit (yaw) angular velocity (`rad/s`).
    pub shuv_vel: f32,
    /// Whether the front truck wheels are contacting the riding surface.
    pub front_wheels_grounded: bool,
    /// Whether the back truck wheels are contacting the riding surface.
    pub back_wheels_grounded: bool,
    /// Whether the rider's feet have caught and stabilized the board mid-air.
    pub board_caught: bool,
    /// Independent board linear velocity (`m/s`), active when ejected on bail.
    pub linear_velocity: Vec3,
}

impl Default for BoardPose {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, DECK_RIDE_HEIGHT, 0.0),
            orientation: Quat::IDENTITY,
            pitch_angle: 0.0,
            flip_angle: 0.0,
            shuv_angle: 0.0,
            pitch_vel: 0.0,
            flip_vel: 0.0,
            shuv_vel: 0.0,
            front_wheels_grounded: true,
            back_wheels_grounded: true,
            board_caught: true,
            linear_velocity: Vec3::ZERO,
        }
    }
}

/// Wheel grip and powerslide slip curve parameters and live state.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PowerslideSlip {
    /// Peak lateral urethane grip coefficient before breaking traction.
    pub grip_coefficient: f32,
    /// Slip angle (`rad`) above which wheels break into a powerslide.
    pub slip_angle_threshold_rad: f32,
    /// Kinetic slide deceleration (`m/s²`) when powersliding.
    pub powerslide_drag: f32,
    /// Most recent lateral slip angle (`rad`).
    pub current_slip_angle_rad: f32,
    /// Normalized slip ratio in `[0.0, 1.0]` (`0` = full grip, `1` = full slide).
    pub current_slip_ratio: f32,
    /// True when the wheels are actively sliding sideways.
    pub is_sliding: bool,
}

impl Default for PowerslideSlip {
    fn default() -> Self {
        Self {
            grip_coefficient: 0.88,
            slip_angle_threshold_rad: 0.36,
            powerslide_drag: 7.2,
            current_slip_angle_rad: 0.0,
            current_slip_ratio: 0.0,
            is_sliding: false,
        }
    }
}

impl PowerslideSlip {
    /// Evaluate wheel lateral grip vs powerslide slip acceleration in the surface plane.
    #[must_use]
    pub fn evaluate(
        &mut self,
        board_forward: Vec3,
        board_right: Vec3,
        velocity: Vec3,
        powerslide_input: bool,
    ) -> Vec3 {
        let speed = velocity.length();
        if speed < 0.05 {
            self.current_slip_angle_rad = 0.0;
            self.current_slip_ratio = 0.0;
            self.is_sliding = false;
            return Vec3::ZERO;
        }

        let v_fwd = velocity.dot(board_forward);
        let v_lat = velocity.dot(board_right);
        let slip_angle = v_lat.abs().atan2(v_fwd.abs().max(0.05));
        self.current_slip_angle_rad = slip_angle;

        let threshold = self.slip_angle_threshold_rad.max(0.08);
        let raw_ratio = if powerslide_input {
            ((slip_angle / threshold) * 0.7 + 0.55).clamp(0.0, 1.0)
        } else {
            ((slip_angle - threshold * 0.65) / (threshold * 1.1)).clamp(0.0, 1.0)
        };
        self.current_slip_ratio = raw_ratio;
        self.is_sliding = powerslide_input || slip_angle > threshold;

        if self.is_sliding {
            // Kinetic powerslide: reduced lateral bite + strong speed scrub along velocity.
            let slide_grip = self.grip_coefficient * (1.0 - 0.55 * raw_ratio);
            let lat_accel = -board_right * v_lat.clamp(-6.0, 6.0) * (slide_grip * 4.0);
            let scrub =
                -velocity.normalize_or_zero() * (self.powerslide_drag * (0.45 + 0.55 * raw_ratio));
            lat_accel + scrub
        } else {
            // High urethane lateral grip: strongly cancels sideways drift while carving cleanly.
            -board_right * (v_lat * self.grip_coefficient * 11.5)
        }
    }
}

/// Single timestamped sample inside [`FlickItBuffer`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FlickItSample {
    pub stick: Vec2,
    pub tick: u64,
}

/// Output of a recognized board-flick gesture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RecognizedFlick {
    pub trick: SkateTrick,
    /// Duration the crouch-load was held before flicking (`s`).
    pub load_duration_s: f32,
    /// Normalized pop strength in `[0.0, 1.0]` derived from `load_duration_s`.
    pub pop_strength: f32,
    /// Final flick vector (`Vec2`) that completed the gesture.
    pub flick_vector: Vec2,
}

/// Fixed-size 120 Hz ring buffer recognizing crouch-load + flick/scoop gestures.
#[derive(Clone, Debug)]
pub struct FlickItBuffer {
    samples: [FlickItSample; FLICK_BUFFER_CAPACITY],
    head: usize,
    len: usize,
    load_ticks: u32,
    /// `-1` for tail load (stick down), `+1` for nose load (stick up), `0` for neutral.
    load_polarity: i8,
    /// Accumulated horizontal sweep (`|dx|`) while stick is in the load hemisphere.
    scoop_travel: f32,
    /// Peak lateral offset observed during the load phase.
    peak_load_x: f32,
    /// Cooldown ticks after a recognized flick to prevent double-firing.
    cooldown_ticks: u32,
}

impl Default for FlickItBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl FlickItBuffer {
    /// Construct an empty 120 Hz gesture ring buffer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            samples: [FlickItSample::default(); FLICK_BUFFER_CAPACITY],
            head: 0,
            len: 0,
            load_ticks: 0,
            load_polarity: 0,
            scoop_travel: 0.0,
            peak_load_x: 0.0,
            cooldown_ticks: 0,
        }
    }

    /// Clear accumulated load state (e.g. after landing or bailing).
    pub fn reset_load(&mut self) {
        self.load_ticks = 0;
        self.load_polarity = 0;
        self.scoop_travel = 0.0;
        self.peak_load_x = 0.0;
    }

    /// Number of samples currently stored in the ring buffer.
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.len
    }

    /// Whether the rider is currently holding a crouch-load on the right stick.
    #[must_use]
    pub const fn is_loading(&self) -> bool {
        self.load_polarity != 0 && self.load_ticks > 0
    }

    /// Current crouch-load duration in seconds.
    #[must_use]
    pub fn load_duration_s(&self) -> f32 {
        self.load_ticks as f32 * FIXED_DT_120HZ
    }

    /// Push one 120 Hz right-stick sample and check for a completed flick gesture.
    pub fn push(
        &mut self,
        raw_stick: Vec2,
        tick: u64,
        stance: FootStance,
    ) -> Option<RecognizedFlick> {
        let stick = if raw_stick.is_finite() {
            raw_stick.clamp_length_max(1.0)
        } else {
            Vec2::ZERO
        };

        let prev_stick = if self.len > 0 {
            let prev_idx = (self.head + FLICK_BUFFER_CAPACITY - 1) % FLICK_BUFFER_CAPACITY;
            self.samples[prev_idx].stick
        } else {
            Vec2::ZERO
        };

        self.samples[self.head] = FlickItSample { stick, tick };
        self.head = (self.head + 1) % FLICK_BUFFER_CAPACITY;
        if self.len < FLICK_BUFFER_CAPACITY {
            self.len += 1;
        }

        if self.cooldown_ticks > 0 {
            self.cooldown_ticks -= 1;
            return None;
        }

        // Track tail load (y <= -0.55) or nose load (y >= 0.55).
        if self.load_polarity == 0 {
            if stick.y <= -0.55 {
                self.load_polarity = -1;
                self.load_ticks = 1;
                self.scoop_travel = 0.0;
                self.peak_load_x = stick.x;
            } else if stick.y >= 0.55 {
                self.load_polarity = 1;
                self.load_ticks = 1;
                self.scoop_travel = 0.0;
                self.peak_load_x = stick.x;
            }
            return None;
        }

        // Currently loading on tail (down) or nose (up).
        if self.load_polarity == -1 {
            if stick.y <= -0.35 {
                self.load_ticks = self.load_ticks.saturating_add(1);
                self.scoop_travel += (stick.x - prev_stick.x).abs();
                if stick.x.abs() > self.peak_load_x.abs() {
                    self.peak_load_x = stick.x;
                }
                return None;
            }

            // Stick exited lower hemisphere: evaluate flick or scoop.
            let load_duration_s = self.load_duration_s();
            let pop_strength = ((load_duration_s - 0.03) / 0.32).clamp(0.15, 1.0);
            let has_scoop = self.scoop_travel >= 0.55
                || (self.peak_load_x.abs() >= 0.45 && (stick.x - self.peak_load_x).abs() >= 0.45);
            let stance_x = stick.x * stance.lateral_sign();

            // Check upward flick completion.
            if stick.y >= 0.45 {
                let trick = if has_scoop && stance_x.abs() >= 0.28 {
                    SkateTrick::Treflip
                } else if has_scoop {
                    SkateTrick::PopShuvit
                } else if stance_x <= -0.32 {
                    SkateTrick::Kickflip
                } else if stance_x >= 0.32 {
                    SkateTrick::Heelflip
                } else {
                    SkateTrick::Ollie
                };
                self.reset_load();
                self.cooldown_ticks = 14;
                return Some(RecognizedFlick {
                    trick,
                    load_duration_s,
                    pop_strength,
                    flick_vector: stick,
                });
            }

            // Pure horizontal scoop release (Pop Shuvit without upward flick).
            if has_scoop && stick.y >= -0.10 {
                self.reset_load();
                self.cooldown_ticks = 14;
                return Some(RecognizedFlick {
                    trick: SkateTrick::PopShuvit,
                    load_duration_s,
                    pop_strength,
                    flick_vector: stick,
                });
            }

            // Wait a few ticks while passing through center before resetting load.
            if stick.length() < 0.20 {
                self.load_ticks = self.load_ticks.saturating_add(1);
                if self.load_ticks > 180 {
                    self.reset_load();
                }
            }
            return None;
        }

        // Nose load (load_polarity == +1) -> Nollie on downward flick.
        if stick.y >= 0.35 {
            self.load_ticks = self.load_ticks.saturating_add(1);
            return None;
        }
        if stick.y <= -0.45 {
            let load_duration_s = self.load_duration_s();
            let pop_strength = ((load_duration_s - 0.03) / 0.32).clamp(0.15, 1.0);
            self.reset_load();
            self.cooldown_ticks = 14;
            return Some(RecognizedFlick {
                trick: SkateTrick::Nollie,
                load_duration_s,
                pop_strength,
                flick_vector: stick,
            });
        }
        if stick.length() < 0.20 && self.load_ticks > 180 {
            self.reset_load();
        }
        None
    }
}

/// Closest-point query result along a [`GrindRail`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RailSample {
    pub point: Vec3,
    pub tangent: Vec3,
    pub distance: f32,
    /// Normalized arc-length progress in `[0.0, 1.0]`.
    pub arc_t: f32,
    pub total_length: f32,
}

/// Polyline/spline grind rail or ledge geometry with friction and snap radius.
#[derive(Clone, PartialEq, Debug)]
pub struct GrindRail {
    pub points: Vec<Vec3>,
    pub radius: f32,
    pub friction: f32,
}

impl GrindRail {
    /// Construct a straight rail segment between `start` and `end`.
    #[must_use]
    pub fn segment(start: Vec3, end: Vec3, radius: f32) -> Self {
        Self {
            points: vec![start, end],
            radius: radius.max(0.02),
            friction: 0.45,
        }
    }

    /// Construct a curved/multi-segment polyline rail.
    #[must_use]
    pub fn polyline(points: Vec<Vec3>, radius: f32, friction: f32) -> Self {
        Self {
            points,
            radius: radius.max(0.02),
            friction: friction.max(0.0),
        }
    }

    /// Total arc length of the rail (`m`).
    #[must_use]
    pub fn total_length(&self) -> f32 {
        if self.points.len() < 2 {
            return 0.0;
        }
        let mut total = 0.0_f32;
        for pair in self.points.windows(2) {
            total += pair[0].distance(pair[1]);
        }
        total
    }

    /// Find the closest point and unit tangent on this rail to `pos`.
    #[must_use]
    pub fn closest_point(&self, pos: Vec3) -> Option<RailSample> {
        if self.points.len() < 2 {
            return None;
        }
        let total_length = self.total_length();
        if total_length <= 1e-5 {
            return None;
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best_point = self.points[0];
        let mut best_tangent = Vec3::Z;
        let mut best_arc = 0.0_f32;
        let mut accum_len = 0.0_f32;

        for pair in self.points.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let ab = b - a;
            let seg_len_sq = ab.length_squared();
            if seg_len_sq <= 1e-8 {
                continue;
            }
            let seg_len = seg_len_sq.sqrt();
            let t = ((pos - a).dot(ab) / seg_len_sq).clamp(0.0, 1.0);
            let candidate = a + ab * t;
            let dist_sq = pos.distance_squared(candidate);
            if dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_point = candidate;
                best_tangent = ab / seg_len;
                best_arc = accum_len + seg_len * t;
            }
            accum_len += seg_len;
        }

        Some(RailSample {
            point: best_point,
            tangent: best_tangent,
            distance: best_dist_sq.sqrt(),
            arc_t: (best_arc / total_length).clamp(0.0, 1.0),
            total_length,
        })
    }
}

/// Curved quarter-pipe / bowl / spine transition surface.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CurvedTransition {
    /// Bottom trough point where flat ground enters the transition curve.
    pub origin: Vec3,
    /// Unit horizontal direction climbing up the transition toward coping.
    pub run_dir: Vec3,
    /// Circular transition radius (`m`, curvature `kappa = 1 / radius`).
    pub radius: f32,
    /// Lateral half-width of the transition (`m`).
    pub half_width: f32,
    /// Maximum climb angle from flat (`rad`, e.g. `1.25` for bank/bowl, `FRAC_PI_2` for vert).
    pub max_angle_rad: f32,
    /// True if this transition forms one face of a spine transfer pair.
    pub is_spine_face: bool,
}

/// Sampled surface geometry on a [`CurvedTransition`] or flat ground.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SurfaceSample {
    pub height_y: f32,
    pub normal: Vec3,
    /// Surface curvature `1 / R` (`0.0` on flat ground).
    pub curvature: f32,
    /// Climb angle (`rad`, `0.0` on flat ground).
    pub slope_angle_rad: f32,
    /// Whether the sample is near the top coping lip of a transition.
    pub near_coping: bool,
    /// Whether this transition is part of a spine.
    pub is_spine_face: bool,
    /// Horizontal climb direction of the transition (`Vec3::ZERO` on flat ground).
    pub run_dir: Vec3,
}

impl CurvedTransition {
    /// Sample this curved transition at world position `pos`, returning `None` if outside its footprint.
    #[must_use]
    pub fn sample(&self, pos: Vec3) -> Option<SurfaceSample> {
        let run = Vec3::new(self.run_dir.x, 0.0, self.run_dir.z).normalize_or_zero();
        if run.length_squared() <= 1e-6 || self.radius <= 0.1 {
            return None;
        }
        let lateral = Vec3::Y.cross(run).normalize_or_zero();
        let rel = pos - self.origin;
        let lat_dist = rel.dot(lateral).abs();
        if lat_dist > self.half_width {
            return None;
        }

        let along = rel.dot(run);
        let max_along = self.radius * self.max_angle_rad.sin();
        if along < 0.0 || along > max_along + 0.02 {
            return None;
        }

        let clamped_along = along.clamp(0.0, max_along);
        let sin_theta = (clamped_along / self.radius).clamp(0.0, 0.999);
        let theta = sin_theta.asin().min(self.max_angle_rad);
        let cos_theta = theta.cos();
        let height_y = self.origin.y + self.radius * (1.0 - cos_theta);

        // Outward normal points inward toward the circle center (origin + Y * radius).
        let normal = (Vec3::Y * cos_theta - run * sin_theta).normalize_or_zero();
        let near_coping = theta >= (self.max_angle_rad - 0.10);

        Some(SurfaceSample {
            height_y,
            normal,
            curvature: 1.0 / self.radius,
            slope_angle_rad: theta,
            near_coping,
            is_spine_face: self.is_spine_face,
            run_dir: run,
        })
    }
}

/// Vertical or near-vertical wallride surface.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WallrideSurface {
    /// Center of the wall panel in world space.
    pub origin: Vec3,
    /// Unit outward normal pointing away from the wall into the riding space.
    pub normal: Vec3,
    /// Half-width along the horizontal tangent (`m`).
    pub half_width: f32,
    /// Half-height vertically (`m`).
    pub half_height: f32,
}

impl WallrideSurface {
    /// Check if `pos` is within `margin` meters of the front face of this wall.
    #[must_use]
    pub fn sample_contact(&self, pos: Vec3, margin: f32) -> Option<(Vec3, Vec3)> {
        let n = Vec3::new(self.normal.x, 0.0, self.normal.z).normalize_or_zero();
        if n.length_squared() <= 1e-6 {
            return None;
        }
        let tangent = Vec3::Y.cross(n).normalize_or_zero();
        let rel = pos - self.origin;
        let signed_dist = rel.dot(n);
        if signed_dist < -0.25 || signed_dist > margin {
            return None;
        }
        let along = rel.dot(tangent);
        let vert = rel.y;
        if along.abs() > self.half_width || vert.abs() > self.half_height {
            return None;
        }
        let closest = self.origin + tangent * along + Vec3::Y * vert;
        Some((closest, n))
    }
}

/// Complete skatepark/world collision environment queried by [`SkateRigV2`].
#[derive(Clone, PartialEq, Debug)]
pub struct SkateEnvironment {
    pub ground_y: f32,
    pub rails: Vec<GrindRail>,
    pub transitions: Vec<CurvedTransition>,
    pub walls: Vec<WallrideSurface>,
    /// The whole riding surface as one height function. When set it replaces
    /// `ground_y` and `transitions`; rails and walls still count.
    pub field: Option<SkateField>,
}

impl Default for SkateEnvironment {
    fn default() -> Self {
        Self {
            ground_y: 0.0,
            rails: Vec::new(),
            transitions: Vec::new(),
            walls: Vec::new(),
            field: None,
        }
    }
}

impl SkateEnvironment {
    /// Sample highest supporting surface (curved transition or flat ground) at `pos`.
    #[must_use]
    pub fn sample_surface(&self, pos: Vec3) -> SurfaceSample {
        if let Some(field) = &self.field {
            return field.surface(pos);
        }
        let mut best = SurfaceSample {
            height_y: self.ground_y,
            normal: Vec3::Y,
            curvature: 0.0,
            slope_angle_rad: 0.0,
            near_coping: false,
            is_spine_face: false,
            run_dir: Vec3::ZERO,
        };

        for transition in &self.transitions {
            if let Some(sample) = transition.sample(pos)
                && sample.height_y > best.height_y
            {
                best = sample;
            }
        }
        best
    }
}

/// Per-tick rider control inputs for [`SkateRigV2`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct SkateInput {
    /// Left stick: `x` = lean/carve/grind-balance (`-1..1`), `y` = forward/back weight (`-1..1`).
    pub left_stick: Vec2,
    /// Right stick: board-flick trick gestures and manual pitch balance (`-1..1`).
    pub right_stick: Vec2,
    /// Foot push acceleration while grounded.
    pub push: bool,
    /// Pump/unweight through curved transitions and bowls.
    pub pump: bool,
    /// Break rear wheel traction into an intentional powerslide.
    pub powerslide: bool,
    /// Trigger a 180° ground revert.
    pub revert: bool,
    /// Manual airborne board catch (used when `SkateConfig::auto_catch == false`).
    pub catch_board: bool,
    /// Initiate a spine transfer when launching off a spine coping lip.
    pub spine_transfer: bool,
    /// Crouch to load a pop without the stick gesture (one-button and AI riders).
    pub load: bool,
    /// Pop this trick now, as high as the crouch was long; the button version of a flick.
    pub pop: Option<SkateTrick>,
    /// Hold the board in the air.
    pub grab: Option<SkateGrab>,
    /// How hard the pop of [`Self::pop`] is (`0..1`); 0 lets the crouch decide.
    pub strength: f32,
    /// Carry on over a lip (onto the deck, over a spine) instead of coming back in.
    pub transfer: bool,
}

/// Tuning parameters for [`SkateRigV2`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SkateConfig {
    /// Automatically catch spinning flips when aligned near level; set `false` for manual catch.
    pub auto_catch: bool,
    /// Maximum rolling speed from pushes (`m/s`).
    pub max_roll_speed: f32,
    /// Forward acceleration per push (`m/s²`).
    pub push_accel: f32,
    /// Maximum carve yaw rate at full lean (`rad/s`).
    pub carve_turn_rate: f32,
    /// Linear rolling drag coefficient (`1/s`).
    pub rolling_drag: f32,
    /// Minimum vertical pop speed for a quick flick (`m/s`).
    pub min_pop_velocity: f32,
    /// Maximum vertical pop speed for a full crouch-load (`m/s`).
    pub max_pop_velocity: f32,
    /// Speed-gain multiplier when pumping curved transitions.
    pub pump_gain: f32,
    /// Snap distance from deck to rail centerline (`m`).
    pub rail_snap_radius: f32,
    /// Minimum tangential speed to adhere to a wallride surface (`m/s`).
    pub wallride_min_speed: f32,
    /// Gravity multiplier while adhered to a wallride (`0..1`).
    pub wallride_gravity_scale: f32,
    /// Maximum landing misalignment angle (`rad`) before bailing.
    pub max_landing_angle_rad: f32,
    /// How fast the rider spins in the air at full stick (`rad/s`), on a [`SkateField`].
    pub air_spin_rate: f32,
    /// Highest edge the wheels roll up, on a [`SkateField`] (`m`).
    pub step_up: f32,
}

impl Default for SkateConfig {
    fn default() -> Self {
        Self {
            auto_catch: true,
            max_roll_speed: 14.0,
            push_accel: 7.5,
            carve_turn_rate: 2.6,
            rolling_drag: 0.22,
            min_pop_velocity: 4.2,
            max_pop_velocity: 6.8,
            pump_gain: 1.65,
            rail_snap_radius: 0.42,
            wallride_min_speed: 4.5,
            wallride_gravity_scale: 0.28,
            max_landing_angle_rad: MAX_LANDING_MISALIGNMENT_RAD,
            air_spin_rate: 5.2,
            step_up: 0.06,
        }
    }
}

/// Events emitted on a single simulation step of [`SkateRigV2`].
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct SkateStepEvents {
    pub triggered_trick: Option<SkateTrick>,
    pub landed_trick: Option<SkateTrick>,
    pub bail_handoff: Option<BailImpulseHandoff>,
    pub caught_board: bool,
}

/// 120 Hz decoupled skateboard + rider locomotion rig.
#[derive(Clone, Debug)]
pub struct SkateRigV2 {
    pub state: SkateState,
    pub stance: FootStance,
    pub config: SkateConfig,
    /// Rider center-of-mass world position (`m`).
    pub rider_pos: Vec3,
    /// Rider center-of-mass linear velocity (`m/s`).
    pub rider_vel: Vec3,
    /// Rider horizontal heading yaw (`rad`, `0` = `+Z`).
    pub rider_yaw: f32,
    /// Current supporting surface normal.
    pub surface_normal: Vec3,
    /// Rider knee crouch depth (`m`, `0.0` = standing, `0.32` = deep load).
    pub crouch_depth: f32,
    /// Independent board pose and spin state.
    pub board: BoardPose,
    /// World-space front foot IK target.
    pub front_foot_target: Vec3,
    /// World-space back foot IK target.
    pub back_foot_target: Vec3,
    /// Wheel grip / powerslide slip evaluator.
    pub slip: PowerslideSlip,
    /// 120 Hz right-stick board-flick gesture recognizer.
    pub flick_buffer: FlickItBuffer,
    /// Trick currently in progress (airborne, grinding, manual, wallride).
    pub active_trick: Option<SkateTrick>,
    /// Most recently landed clean trick.
    pub last_landed_trick: Option<SkateTrick>,
    /// Chronological list of landed tricks.
    pub trick_history: Vec<SkateTrick>,
    /// Balance meter in `[-1.0, 1.0]` used during manuals and grinds.
    pub balance_meter: f32,
    /// Elapsed airborne time (`s`).
    pub air_time_s: f32,
    /// Peak height reached during current air (`m`).
    pub air_peak_y: f32,
    /// Active rail index in [`SkateEnvironment::rails`] when grinding.
    pub active_rail_index: Option<usize>,
    /// Current normalized arc progress along the active rail.
    pub active_rail_arc_t: f32,
    /// Cooldown ticks preventing immediate re-snap onto a rail just exited.
    rail_regrab_cooldown: u32,
    /// Active wall index in [`SkateEnvironment::walls`] when wallriding.
    pub active_wall_index: Option<usize>,
    /// Outward normal of the active wallride surface.
    pub wallride_normal: Vec3,
    /// Cooldown ticks after a revert to avoid rapid re-triggering.
    revert_cooldown: u32,
    /// Most recent bail impulse handoff, if any.
    pub last_bail: Option<BailImpulseHandoff>,
    /// Where the nose points and where the deck's top faces, on any slope
    /// (kept on a [`SkateField`]; elsewhere they follow `rider_yaw`).
    pub forward: Vec3,
    pub up: Vec3,
    /// The current flight, on a [`SkateField`].
    pub air: Option<AirPlan>,
    /// The grab being held and how far the hand has got (`0..1`).
    pub grab: Option<SkateGrab>,
    pub grab_reach: f32,
    /// Seconds the crouch has been loaded with [`SkateInput::load`].
    pub load_s: f32,
    /// Where the pushing foot is in its stride (`0..1`), `0` when not pushing.
    pub push_phase: f32,
    /// Board turned sideways in a powerslide (`rad`).
    pub slide_yaw: f32,
    /// Speed into the ground at the last touchdown (`m/s`) and seconds since.
    pub landing_speed: f32,
    pub since_landing_s: f32,
    /// What is left of the last sudden change of the board's pose; see
    /// [`SkateRigV2::board_look`].
    settle_p: Vec3,
    settle_q: Quat,
    /// Whether the board rolls tail first after a half-turn trick. It looks
    /// the same to the rig; whoever draws it wants to know.
    pub turned_round: bool,
    /// Deterministic fixed-step tick counter.
    pub tick: u64,
}

impl SkateRigV2 {
    /// Spawn a grounded skate rig at `ground_position` facing `+Z`.
    #[must_use]
    pub fn new(ground_position: Vec3, stance: FootStance) -> Self {
        let board_pos = ground_position + Vec3::Y * DECK_RIDE_HEIGHT;
        let rider_pos = board_pos + Vec3::Y * RIDER_COM_HEIGHT;
        let mut rig = Self {
            state: SkateState::Rolling,
            stance,
            config: SkateConfig::default(),
            rider_pos,
            rider_vel: Vec3::ZERO,
            rider_yaw: 0.0,
            surface_normal: Vec3::Y,
            crouch_depth: 0.0,
            board: BoardPose {
                position: board_pos,
                ..BoardPose::default()
            },
            front_foot_target: board_pos + Vec3::new(0.0, 0.03, 0.22),
            back_foot_target: board_pos + Vec3::new(0.0, 0.03, -0.22),
            slip: PowerslideSlip::default(),
            flick_buffer: FlickItBuffer::new(),
            active_trick: None,
            last_landed_trick: None,
            trick_history: Vec::new(),
            balance_meter: 0.0,
            air_time_s: 0.0,
            air_peak_y: board_pos.y,
            active_rail_index: None,
            active_rail_arc_t: 0.0,
            rail_regrab_cooldown: 0,
            active_wall_index: None,
            wallride_normal: Vec3::ZERO,
            revert_cooldown: 0,
            last_bail: None,
            forward: Vec3::Z,
            up: Vec3::Y,
            air: None,
            grab: None,
            grab_reach: 0.0,
            load_s: 0.0,
            push_phase: 0.0,
            slide_yaw: 0.0,
            landing_speed: 0.0,
            since_landing_s: 10.0,
            settle_p: Vec3::ZERO,
            settle_q: Quat::IDENTITY,
            turned_round: false,
            tick: 0,
        };
        rig.update_foot_ik_targets();
        rig
    }

    /// Reset the rig upright onto the board after a bail.
    pub fn reset_from_bail(&mut self, ground_position: Vec3, yaw: f32) {
        self.state = SkateState::Rolling;
        self.rider_yaw = wrap_angle_rad(yaw);
        self.surface_normal = Vec3::Y;
        self.crouch_depth = 0.0;
        self.rider_vel = Vec3::ZERO;
        self.board = BoardPose {
            position: ground_position + Vec3::Y * DECK_RIDE_HEIGHT,
            orientation: Quat::from_rotation_y(self.rider_yaw),
            ..BoardPose::default()
        };
        self.rider_pos = self.board.position + Vec3::Y * RIDER_COM_HEIGHT;
        self.active_trick = None;
        self.balance_meter = 0.0;
        self.air_time_s = 0.0;
        self.active_rail_index = None;
        self.active_wall_index = None;
        self.flick_buffer.reset_load();
        self.forward = self.heading_forward();
        self.up = Vec3::Y;
        self.air = None;
        self.grab = None;
        self.grab_reach = 0.0;
        self.slide_yaw = 0.0;
        self.settle_p = Vec3::ZERO;
        self.settle_q = Quat::IDENTITY;
        self.turned_round = false;
        self.update_foot_ik_targets();
    }

    /// Advance the skate rig by one deterministic 120 Hz fixed step.
    pub fn step_120hz(&mut self, input: &SkateInput, env: &SkateEnvironment) -> SkateStepEvents {
        self.step(FIXED_DT_120HZ, input, env)
    }

    /// Advance the skate rig by `dt` seconds.
    pub fn step(&mut self, dt: f32, input: &SkateInput, env: &SkateEnvironment) -> SkateStepEvents {
        let mut events = SkateStepEvents::default();
        if dt <= 0.0 || !dt.is_finite() {
            return events;
        }

        if self.rail_regrab_cooldown > 0 {
            self.rail_regrab_cooldown -= 1;
        }
        if self.revert_cooldown > 0 {
            self.revert_cooldown -= 1;
        }

        // Feed right stick into the 120 Hz flick recognizer.
        let recognized = self
            .flick_buffer
            .push(input.right_stick, self.tick, self.stance)
            .or_else(|| self.button_pop(dt, input));
        let look = self.board_look();

        // Update rider crouch depth from load state or pump input.
        let target_crouch = if self.flick_buffer.is_loading() {
            (0.12 + self.flick_buffer.load_duration_s() * 0.65).min(0.32)
        } else if input.load {
            (0.12 + self.load_s * 0.65).min(0.32)
        } else if input.pump {
            0.22
        } else {
            0.0
        };
        let crouch_alpha = (14.0 * dt).min(1.0);
        self.crouch_depth += (target_crouch - self.crouch_depth) * crouch_alpha;

        let field = env.field.as_ref();
        match self.state {
            SkateState::Rolling
            | SkateState::Pumping
            | SkateState::Manual
            | SkateState::NoseManual
                if field.is_some() =>
            {
                self.step_field_ground(dt, input, env, recognized, &mut events);
            }
            SkateState::Airborne if field.is_some() => {
                self.step_field_air(dt, input, env, &mut events);
            }
            SkateState::Rolling | SkateState::Pumping => {
                self.step_grounded(dt, input, env, recognized, &mut events);
            }
            SkateState::Manual | SkateState::NoseManual => {
                self.step_manual(dt, input, env, recognized, &mut events);
            }
            SkateState::Airborne => {
                self.step_airborne(dt, input, env, &mut events);
            }
            SkateState::Grinding => {
                self.step_grinding(dt, input, env, recognized, &mut events);
            }
            SkateState::Wallride => {
                self.step_wallride(dt, env, recognized, &mut events);
            }
            SkateState::Bailed => {
                self.step_bailed(dt, env);
            }
        }

        self.settle(dt, look);
        self.update_foot_ik_targets();
        self.tick = self.tick.wrapping_add(1);
        events
    }

    fn heading_forward(&self) -> Vec3 {
        Vec3::new(self.rider_yaw.sin(), 0.0, self.rider_yaw.cos()).normalize()
    }

    fn surface_basis(&self, normal: Vec3) -> (Vec3, Vec3) {
        let horiz_fwd = self.heading_forward();
        let fwd = (horiz_fwd - normal * horiz_fwd.dot(normal)).normalize_or_zero();
        let fwd = if fwd.length_squared() > 1e-6 {
            fwd
        } else {
            Vec3::Z
        };
        let right = normal.cross(fwd).normalize_or_zero();
        (fwd, right)
    }

    fn step_grounded(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        recognized: Option<RecognizedFlick>,
        events: &mut SkateStepEvents,
    ) {
        let surface = env.sample_surface(self.board.position);
        self.surface_normal = surface.normal;

        // 1. Check 180° ground revert.
        if input.revert && self.revert_cooldown == 0 && self.rider_vel.length() > 1.2 {
            self.rider_yaw = wrap_angle_rad(self.rider_yaw + PI);
            self.stance = self.stance.after_revert();
            self.revert_cooldown = 36;
            self.slip.is_sliding = true;
            self.slip.current_slip_ratio = 0.85;
            // Scrub a realistic fraction of speed during the urethane pivot.
            self.rider_vel *= 0.86;
            self.last_landed_trick = Some(SkateTrick::Revert);
            self.trick_history.push(SkateTrick::Revert);
            events.triggered_trick = Some(SkateTrick::Revert);
            events.landed_trick = Some(SkateTrick::Revert);
        }

        // 2. Check flick-it pop launch into Airborne.
        if let Some(flick) = recognized {
            self.launch_pop(flick, surface, input, events);
            return;
        }

        // 3. Check entry into Manual / NoseManual via gentle right-stick deflection.
        let rs_y = input.right_stick.y;
        let rs_x = input.right_stick.x;
        if !self.flick_buffer.is_loading() && rs_x.abs() < 0.30 && self.rider_vel.length() > 1.0 {
            if (-0.52..=-0.22).contains(&rs_y) {
                self.state = SkateState::Manual;
                self.active_trick = Some(SkateTrick::Manual);
                self.balance_meter = 0.0;
                events.triggered_trick = Some(SkateTrick::Manual);
                self.step_manual(dt, input, env, None, events);
                return;
            } else if (0.22..=0.52).contains(&rs_y) {
                self.state = SkateState::NoseManual;
                self.active_trick = Some(SkateTrick::NoseManual);
                self.balance_meter = 0.0;
                events.triggered_trick = Some(SkateTrick::NoseManual);
                self.step_manual(dt, input, env, None, events);
                return;
            }
        }

        // 4. Lean-to-carve truck steering.
        let lean = input.left_stick.x.clamp(-1.0, 1.0);
        let speed = self.rider_vel.length();
        let steer_authority = (speed / 3.0).clamp(0.25, 1.0);
        self.rider_yaw = wrap_angle_rad(
            self.rider_yaw - lean * self.config.carve_turn_rate * steer_authority * dt,
        );

        let (surf_fwd, surf_right) = self.surface_basis(surface.normal);

        // 5. Push acceleration + gravity projection along slope.
        if input.push && speed < self.config.max_roll_speed {
            self.rider_vel += surf_fwd * (self.config.push_accel * dt);
        }
        let gravity_vec = Vec3::new(0.0, -GRAVITY_MPS2, 0.0);
        let gravity_tangent = gravity_vec - surface.normal * gravity_vec.dot(surface.normal);
        self.rider_vel += gravity_tangent * dt;

        // 6. Curved transition pumping speed gain.
        if input.pump && surface.curvature > 0.05 && speed > 1.0 {
            self.state = SkateState::Pumping;
            let travel_dir = self.rider_vel.normalize_or_zero();
            // Centrifugal pumping gain scales with surface curvature and rider speed.
            let pump_accel = self.config.pump_gain * surface.curvature * speed.min(12.0) * 1.4;
            self.rider_vel += travel_dir * (pump_accel * dt);
        } else {
            self.state = SkateState::Rolling;
        }

        // 7. Wheel grip / powerslide slip curve.
        let slip_accel = self
            .slip
            .evaluate(surf_fwd, surf_right, self.rider_vel, input.powerslide);
        self.rider_vel += slip_accel * dt;

        // Rolling resistance.
        let drag = (-self.config.rolling_drag * dt).exp();
        self.rider_vel *= drag;

        // Project velocity onto surface tangent plane.
        self.rider_vel -= surface.normal * self.rider_vel.dot(surface.normal);

        // Integrate board position along surface.
        let next_pos = self.board.position + self.rider_vel * dt;
        let next_surface = env.sample_surface(next_pos);

        // Check coping launch / spine transfer on curved transitions.
        if surface.near_coping
            && self.rider_vel.y > 1.8
            && surface.is_spine_face
            && input.spine_transfer
        {
            self.state = SkateState::Airborne;
            self.active_trick = Some(SkateTrick::SpineTransfer);
            self.air_time_s = 0.0;
            self.air_peak_y = next_pos.y;
            self.board.board_caught = true;
            self.board.front_wheels_grounded = false;
            self.board.back_wheels_grounded = false;
            // Propel over coping cleanly into the opposing spine face.
            let over_dir = surface.run_dir.normalize_or_zero();
            let over_speed = (self.rider_vel.length() * 0.48).clamp(2.8, 4.5);
            let lift_speed = (self.rider_vel.y * 0.72).clamp(3.6, 5.8);
            self.rider_vel = over_dir * over_speed + Vec3::Y * lift_speed;
            self.board.position = next_pos + Vec3::Y * 0.12;
            self.rider_pos = self.board.position + Vec3::Y * (RIDER_COM_HEIGHT - self.crouch_depth);
            events.triggered_trick = Some(SkateTrick::SpineTransfer);
            return;
        }

        self.board.position = Vec3::new(
            next_pos.x,
            next_surface.height_y + DECK_RIDE_HEIGHT,
            next_pos.z,
        );
        self.board.linear_velocity = self.rider_vel;
        self.board.front_wheels_grounded = true;
        self.board.back_wheels_grounded = true;
        self.board.board_caught = true;
        self.board.pitch_angle = 0.0;
        self.board.flip_angle = 0.0;
        self.board.shuv_angle = 0.0;
        self.board.pitch_vel = 0.0;
        self.board.flip_vel = 0.0;
        self.board.shuv_vel = 0.0;

        self.surface_normal = next_surface.normal;
        self.sync_board_orientation_grounded(next_surface.normal, lean * 0.18);
        self.rider_pos =
            self.board.position + next_surface.normal * (RIDER_COM_HEIGHT - self.crouch_depth);
    }

    fn step_manual(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        recognized: Option<RecognizedFlick>,
        events: &mut SkateStepEvents,
    ) {
        let surface = env.sample_surface(self.board.position);
        self.surface_normal = surface.normal;

        // Allow popping directly out of a manual.
        if let Some(flick) = recognized {
            self.launch_pop(flick, surface, input, events);
            return;
        }

        // Exit manual cleanly if right stick returns near neutral.
        if input.right_stick.y.abs() < 0.12 {
            let trick = if self.state == SkateState::NoseManual {
                SkateTrick::NoseManual
            } else {
                SkateTrick::Manual
            };
            self.state = SkateState::Rolling;
            self.active_trick = None;
            self.last_landed_trick = Some(trick);
            self.trick_history.push(trick);
            self.balance_meter = 0.0;
            events.landed_trick = Some(trick);
            return;
        }

        // Balance meter dynamics: unstable inverted pendulum countered by right-stick pitch.
        let is_nose = self.state == SkateState::NoseManual;
        let ideal_y = if is_nose { 0.36 } else { -0.36 };
        let pitch_control = (input.right_stick.y - ideal_y) * 3.8;
        let instability = self.balance_meter * 1.45;
        self.balance_meter += (instability + pitch_control) * dt;

        // If balance exceeds [-1.0, 1.0], nose/tail touches down and exits manual.
        if self.balance_meter.abs() > 1.0 {
            self.state = SkateState::Rolling;
            self.active_trick = None;
            self.balance_meter = 0.0;
            return;
        }

        // Gentle carve while holding manual.
        let lean = input.left_stick.x.clamp(-1.0, 1.0);
        self.rider_yaw =
            wrap_angle_rad(self.rider_yaw - lean * self.config.carve_turn_rate * 0.55 * dt);
        let (surf_fwd, surf_right) = self.surface_basis(surface.normal);
        let slip_accel = self
            .slip
            .evaluate(surf_fwd, surf_right, self.rider_vel, false);
        self.rider_vel += slip_accel * dt;
        self.rider_vel *= (-self.config.rolling_drag * 1.15 * dt).exp();
        self.rider_vel -= surface.normal * self.rider_vel.dot(surface.normal);

        let next_pos = self.board.position + self.rider_vel * dt;
        let next_surface = env.sample_surface(next_pos);
        self.board.position = Vec3::new(
            next_pos.x,
            next_surface.height_y + DECK_RIDE_HEIGHT,
            next_pos.z,
        );
        self.board.linear_velocity = self.rider_vel;
        self.board.pitch_angle = if is_nose {
            -0.26 + self.balance_meter * 0.14
        } else {
            0.26 + self.balance_meter * 0.14
        };
        self.board.front_wheels_grounded = is_nose;
        self.board.back_wheels_grounded = !is_nose;
        self.board.board_caught = true;

        self.sync_board_orientation_grounded(next_surface.normal, lean * 0.12);
        self.rider_pos =
            self.board.position + next_surface.normal * (RIDER_COM_HEIGHT - self.crouch_depth);
    }

    fn launch_pop(
        &mut self,
        flick: RecognizedFlick,
        surface: SurfaceSample,
        input: &SkateInput,
        events: &mut SkateStepEvents,
    ) {
        let pop_speed = self.config.min_pop_velocity
            + (self.config.max_pop_velocity - self.config.min_pop_velocity) * flick.pop_strength;

        self.state = SkateState::Airborne;
        self.active_trick = Some(flick.trick);
        self.air_time_s = 0.0;
        self.air_peak_y = self.board.position.y;
        self.board.front_wheels_grounded = false;
        self.board.back_wheels_grounded = false;
        self.board.flip_angle = 0.0;
        self.board.shuv_angle = 0.0;
        self.board.pitch_angle = 0.22;

        // Pop velocity along blend of world up and surface normal.
        let pop_dir = (Vec3::Y * 0.8 + surface.normal * 0.2).normalize();
        self.rider_vel += pop_dir * pop_speed;

        // Assign independent board flip & shuvit angular velocities.
        let sign = self.stance.lateral_sign();
        match flick.trick {
            SkateTrick::Ollie | SkateTrick::Nollie => {
                self.board.flip_vel = 0.0;
                self.board.shuv_vel = 0.0;
                self.board.board_caught = true;
            }
            SkateTrick::Kickflip => {
                // One clean 360° flip in ~0.42 s.
                self.board.flip_vel = sign * (TAU / 0.42);
                self.board.shuv_vel = 0.0;
                self.board.board_caught = false;
            }
            SkateTrick::Heelflip => {
                self.board.flip_vel = -sign * (TAU / 0.44);
                self.board.shuv_vel = 0.0;
                self.board.board_caught = false;
            }
            SkateTrick::PopShuvit => {
                self.board.flip_vel = 0.0;
                self.board.shuv_vel = sign * (PI / 0.34);
                self.board.board_caught = false;
            }
            SkateTrick::VarialKickflip => {
                self.board.flip_vel = sign * (TAU / 0.42);
                self.board.shuv_vel = sign * (PI / 0.42);
                self.board.board_caught = false;
            }
            SkateTrick::Treflip => {
                // Full 360° flip + 360° shuvit simultaneously.
                self.board.flip_vel = sign * (TAU / 0.46);
                self.board.shuv_vel = sign * (TAU / 0.46);
                self.board.board_caught = false;
            }
            _ => {
                self.board.flip_vel = 0.0;
                self.board.shuv_vel = 0.0;
                self.board.board_caught = true;
            }
        }

        // Small spine transfer boost if popping near a spine coping lip.
        if surface.near_coping && surface.is_spine_face && input.spine_transfer {
            self.active_trick = Some(SkateTrick::SpineTransfer);
            self.rider_vel += surface.run_dir * 2.5;
        }

        events.triggered_trick = self.active_trick;
    }

    fn step_airborne(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        events: &mut SkateStepEvents,
    ) {
        self.air_time_s += dt;
        self.rider_vel.y -= GRAVITY_MPS2 * dt;

        // Rider air yaw spin via left stick.
        let air_spin = input.left_stick.x.clamp(-1.0, 1.0);
        self.rider_yaw = wrap_angle_rad(self.rider_yaw - air_spin * 2.4 * dt);

        // Advance board and rider CoM.
        self.board.position += self.rider_vel * dt;
        self.board.linear_velocity = self.rider_vel;
        if self.board.position.y > self.air_peak_y {
            self.air_peak_y = self.board.position.y;
        }

        // Independent board spin integration when uncaught.
        if !self.board.board_caught {
            self.board.flip_angle += self.board.flip_vel * dt;
            self.board.shuv_angle += self.board.shuv_vel * dt;

            // Evaluate auto-catch or manual catch.
            let should_catch = if self.config.auto_catch {
                self.should_auto_catch()
            } else {
                input.catch_board
            };

            if should_catch {
                self.board.board_caught = true;
                self.board.flip_vel = 0.0;
                self.board.shuv_vel = 0.0;
                // Snap cleanly to nearest full rotation if close (within 35°), otherwise hold current angle.
                let flip_rem = wrap_angle_rad(self.board.flip_angle);
                if flip_rem.abs() < 0.62 {
                    self.board.flip_angle -= flip_rem;
                }
                let shuv_rem = wrap_angle_rad(self.board.shuv_angle);
                if shuv_rem.abs() < 0.62 {
                    self.board.shuv_angle -= shuv_rem;
                }
                events.caught_board = true;
            }
        }

        // Smoothly level pitch back toward 0 while airborne.
        self.board.pitch_angle *= (-4.0 * dt).exp();
        self.update_board_orientation_airborne();
        self.rider_pos = self.board.position + Vec3::Y * (RIDER_COM_HEIGHT - self.crouch_depth);

        // 1. Check wallride adhesion.
        if self.air_time_s > 0.04 {
            for (idx, wall) in env.walls.iter().enumerate() {
                if let Some((contact_pt, wall_normal)) =
                    wall.sample_contact(self.board.position, 0.35)
                {
                    let vel_tangent =
                        self.rider_vel - wall_normal * self.rider_vel.dot(wall_normal);
                    let horiz_tangent_speed = Vec2::new(vel_tangent.x, vel_tangent.z).length();
                    let approach_dot = self.rider_vel.normalize_or_zero().dot(-wall_normal);
                    if horiz_tangent_speed >= self.config.wallride_min_speed && approach_dot < 0.72
                    {
                        self.state = SkateState::Wallride;
                        self.active_wall_index = Some(idx);
                        self.wallride_normal = wall_normal;
                        self.surface_normal = wall_normal;
                        self.active_trick = Some(SkateTrick::Wallride);
                        self.board.position = contact_pt + wall_normal * DECK_RIDE_HEIGHT;
                        self.rider_vel = vel_tangent;
                        self.board.board_caught = true;
                        self.board.flip_vel = 0.0;
                        self.board.shuv_vel = 0.0;
                        self.board.flip_angle = 0.0;
                        self.board.shuv_angle = 0.0;
                        let fwd = vel_tangent.normalize_or_zero();
                        let fwd = if fwd.length_squared() > 1e-6 {
                            fwd
                        } else {
                            Vec3::Z
                        };
                        self.rider_yaw = fwd.x.atan2(fwd.z);
                        let align = Quat::from_rotation_arc(Vec3::Y, wall_normal);
                        self.board.orientation =
                            (align * Quat::from_rotation_y(self.rider_yaw)).normalize();
                        self.rider_pos =
                            self.board.position + wall_normal * (RIDER_COM_HEIGHT * 0.85);
                        events.triggered_trick = Some(SkateTrick::Wallride);
                        return;
                    }
                }
            }
        }

        // 2. Check grind rail snapping while descending or cresting near rail.
        if self.rail_regrab_cooldown == 0 && self.rider_vel.y <= 1.2 {
            for (idx, rail) in env.rails.iter().enumerate() {
                if let Some(sample) = rail.closest_point(self.board.position) {
                    let snap_dist = rail.radius + self.config.rail_snap_radius;
                    if sample.distance <= snap_dist
                        && self.board.position.y >= sample.point.y - 0.15
                    {
                        self.enter_grind(idx, sample, input, events);
                        return;
                    }
                }
            }
        }

        // 3. Check ground / transition touchdown.
        let surface = env.sample_surface(self.board.position);
        let deck_floor_y = surface.height_y + DECK_RIDE_HEIGHT;
        if self.board.position.y <= deck_floor_y && self.rider_vel.y <= 0.0 {
            self.handle_landing(surface, events);
        }
    }

    fn should_auto_catch(&self) -> bool {
        if self.air_time_s < 0.18 {
            return false;
        }
        let needs_flip = self.board.flip_vel.abs() > 0.5;
        let needs_shuv = self.board.shuv_vel.abs() > 0.5;
        let flip_ok = !needs_flip
            || (self.board.flip_angle.abs() >= TAU * 0.85
                && wrap_angle_rad(self.board.flip_angle).abs() <= 0.35);
        let shuv_ok = !needs_shuv
            || (self.board.shuv_angle.abs() >= PI * 0.85
                && wrap_angle_rad(self.board.shuv_angle).abs() <= 0.35);
        flip_ok && shuv_ok
    }

    fn enter_grind(
        &mut self,
        rail_idx: usize,
        sample: RailSample,
        input: &SkateInput,
        events: &mut SkateStepEvents,
    ) {
        self.state = SkateState::Grinding;
        self.active_rail_index = Some(rail_idx);
        self.active_rail_arc_t = sample.arc_t;
        self.balance_meter = 0.0;
        self.board.board_caught = true;
        self.board.flip_vel = 0.0;
        self.board.shuv_vel = 0.0;
        self.board.flip_angle = 0.0;

        // Align tangent along travel direction.
        let travel_sign = if self.rider_vel.dot(sample.tangent) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let grind_dir = sample.tangent * travel_sign;
        let speed = self.rider_vel.length().max(3.0);
        self.rider_vel = grind_dir * speed;
        self.air = None;

        // Distinguish FiftyFiftyGrind (aligned) vs Boardslide (yawed > 30° across rail).
        let board_fwd = self.board.orientation * Vec3::Z;
        let align_dot = board_fwd.dot(grind_dir).abs().clamp(0.0, 1.0);
        let angle_to_rail = align_dot.acos();
        let grind_trick = if angle_to_rail > 0.52 || input.powerslide {
            // Lock deck perpendicular for Boardslide.
            self.board.shuv_angle = FRAC_PI_2;
            SkateTrick::Boardslide
        } else {
            self.board.shuv_angle = 0.0;
            if input.left_stick.y < -0.5 {
                SkateTrick::FiveO
            } else if input.left_stick.y > 0.5 {
                SkateTrick::Nosegrind
            } else {
                SkateTrick::FiftyFiftyGrind
            }
        };
        self.board.pitch_angle = grind_pitch(grind_trick);
        self.board.position = sample.point + Vec3::Y * grind_lift(grind_trick);

        self.rider_yaw = grind_dir.x.atan2(grind_dir.z);
        self.active_trick = Some(grind_trick);
        events.triggered_trick = Some(grind_trick);
    }

    fn step_grinding(
        &mut self,
        dt: f32,
        input: &SkateInput,
        env: &SkateEnvironment,
        recognized: Option<RecognizedFlick>,
        events: &mut SkateStepEvents,
    ) {
        let Some(rail_idx) = self.active_rail_index else {
            self.state = SkateState::Airborne;
            return;
        };
        let Some(rail) = env.rails.get(rail_idx) else {
            self.active_rail_index = None;
            self.state = SkateState::Airborne;
            return;
        };

        // Pop off the rail cleanly on a flick gesture.
        if let Some(flick) = recognized {
            let grind_trick = self.active_trick;
            self.active_rail_index = None;
            self.rail_regrab_cooldown = 24;
            if let Some(t) = grind_trick {
                self.last_landed_trick = Some(t);
                self.trick_history.push(t);
                events.landed_trick = Some(t);
            }
            let flat = SurfaceSample {
                height_y: self.board.position.y,
                normal: Vec3::Y,
                curvature: 0.0,
                slope_angle_rad: 0.0,
                near_coping: false,
                is_spine_face: false,
                run_dir: Vec3::ZERO,
            };
            self.launch_pop(flick, flat, input, events);
            return;
        }

        // Balance meter dynamics on rail: deterministic drift + instability countered by left_stick.x.
        let drift_dir = if (self.tick / 30).is_multiple_of(2) {
            0.35
        } else {
            -0.35
        };
        let instability = self.balance_meter * 1.6 + drift_dir;
        let correction = input.left_stick.x.clamp(-1.0, 1.0) * 3.2;
        self.balance_meter += (instability + correction) * dt;

        if self.balance_meter.abs() > 1.0 {
            // Lost balance on rail -> bail off to the side.
            let side = Vec3::Y
                .cross(self.rider_vel.normalize_or_zero())
                .normalize_or_zero();
            self.rider_vel += side * (self.balance_meter.signum() * 2.5);
            self.active_rail_index = None;
            self.rail_regrab_cooldown = 30;
            self.trigger_bail(BailReason::GrindBalanceLoss, 1.0, events);
            return;
        }

        // Advance along rail with friction and gravity along rail tangent.
        let Some(sample) = rail.closest_point(self.board.position) else {
            self.active_rail_index = None;
            self.state = SkateState::Airborne;
            return;
        };
        let travel_sign = if self.rider_vel.dot(sample.tangent) < 0.0 {
            -1.0
        } else {
            1.0
        };
        let grind_dir = sample.tangent * travel_sign;
        let gravity_along = Vec3::new(0.0, -GRAVITY_MPS2, 0.0).dot(grind_dir);
        let new_speed = (self.rider_vel.length() + (gravity_along - rail.friction) * dt).max(0.0);
        self.rider_vel = grind_dir * new_speed;

        let next_pos = sample.point + self.rider_vel * dt;
        let next_sample = rail.closest_point(next_pos);

        // Exit rail cleanly at either end or when momentum stops.
        let reached_end = match next_sample {
            Some(ns) => {
                (ns.arc_t >= 0.995 && travel_sign > 0.0)
                    || (ns.arc_t <= 0.005 && travel_sign < 0.0)
                    || new_speed < 0.4
            }
            None => true,
        };

        if reached_end {
            let grind_trick = self.active_trick;
            self.active_rail_index = None;
            self.rail_regrab_cooldown = 24;
            self.state = SkateState::Airborne;
            self.air_time_s = 0.0;
            let across = std::mem::take(&mut self.board.shuv_angle);
            if env.field.is_some() && grind_trick == Some(SkateTrick::Boardslide) {
                // The board swings back in the air.
                self.slide_yaw = across;
            }
            self.rider_vel.y = self.rider_vel.y.max(1.2);
            if let Some(t) = grind_trick {
                self.last_landed_trick = Some(t);
                self.trick_history.push(t);
                events.landed_trick = Some(t);
            }
            return;
        }

        if let Some(ns) = next_sample {
            self.active_rail_arc_t = ns.arc_t;
            let trick = self.active_trick.unwrap_or(SkateTrick::FiftyFiftyGrind);
            self.board.position = ns.point + Vec3::Y * grind_lift(trick);
            self.rider_yaw = grind_dir.x.atan2(grind_dir.z);
            self.forward = grind_dir;
            self.up = Vec3::Y;
            if trick == SkateTrick::Boardslide {
                let across = FRAC_PI_2.copysign(self.board.shuv_angle);
                self.board.shuv_angle += (across - self.board.shuv_angle) * (dt * 10.0).min(1.0);
            }
            // Along the rail, also when it goes down a slope.
            let slope = Quat::from_rotation_x(-grind_dir.y.clamp(-1.0, 1.0).asin());
            self.board.orientation = Quat::from_rotation_y(self.rider_yaw)
                * slope
                * Quat::from_rotation_y(self.board.shuv_angle)
                * Quat::from_rotation_x(-self.board.pitch_angle)
                * Quat::from_rotation_z(self.balance_meter * 0.12);
            self.rider_pos = self.board.position + Vec3::Y * (RIDER_COM_HEIGHT - self.crouch_depth);
        }
    }

    fn step_wallride(
        &mut self,
        dt: f32,
        env: &SkateEnvironment,
        recognized: Option<RecognizedFlick>,
        events: &mut SkateStepEvents,
    ) {
        let Some(wall_idx) = self.active_wall_index else {
            self.state = SkateState::Airborne;
            return;
        };
        let Some(wall) = env.walls.get(wall_idx) else {
            self.active_wall_index = None;
            self.state = SkateState::Airborne;
            return;
        };

        // Pop off wall cleanly.
        if let Some(flick) = recognized {
            self.active_wall_index = None;
            self.state = SkateState::Airborne;
            self.air_time_s = 0.0;
            self.rider_vel +=
                self.wallride_normal * 3.2 + Vec3::Y * (3.5 + flick.pop_strength * 1.5);
            self.last_landed_trick = Some(SkateTrick::Wallride);
            self.trick_history.push(SkateTrick::Wallride);
            events.landed_trick = Some(SkateTrick::Wallride);
            events.triggered_trick = Some(flick.trick);
            return;
        }

        // Reduced gravity while adhered to wall; slight wall drag.
        self.rider_vel.y -= GRAVITY_MPS2 * self.config.wallride_gravity_scale * dt;
        self.rider_vel -= self.wallride_normal * self.rider_vel.dot(self.wallride_normal);
        self.rider_vel *= (-0.35 * dt).exp();

        let next_pos = self.board.position + self.rider_vel * dt;
        let horiz_speed = Vec2::new(self.rider_vel.x, self.rider_vel.z).length();

        if let Some((contact_pt, n)) = wall.sample_contact(next_pos, 0.45)
            && horiz_speed >= self.config.wallride_min_speed * 0.65
            && next_pos.y > env.ground_y + 0.3
        {
            self.wallride_normal = n;
            self.surface_normal = n;
            self.board.position = contact_pt + n * DECK_RIDE_HEIGHT;
            let fwd = self.rider_vel.normalize_or_zero();
            let fwd = if fwd.length_squared() > 1e-6 {
                fwd
            } else {
                Vec3::Z
            };
            self.rider_yaw = fwd.x.atan2(fwd.z);
            // Align deck up-axis with wall outward normal.
            let align = Quat::from_rotation_arc(Vec3::Y, n);
            self.board.orientation = (align * Quat::from_rotation_y(self.rider_yaw)).normalize();
            self.rider_pos = self.board.position + n * (RIDER_COM_HEIGHT * 0.85);
            return;
        }

        // Detach smoothly from wall back into Airborne.
        self.active_wall_index = None;
        self.state = SkateState::Airborne;
        self.air_time_s = 0.0;
        self.rider_vel += self.wallride_normal * 1.8;
    }

    fn handle_landing(&mut self, surface: SurfaceSample, events: &mut SkateStepEvents) {
        self.board.position.y = surface.height_y + DECK_RIDE_HEIGHT;
        self.surface_normal = surface.normal;

        // 1. Check board uprightness (upside-down or rolled > max_landing_angle_rad).
        //    Caught boards match steep ramp/spine pitch on touchdown, so evaluate deck roll
        //    directly against the upright plane rather than penalizing steep transition normals.
        let roll_misalign = wrap_angle_rad(self.board.flip_angle).abs();
        if roll_misalign > self.config.max_landing_angle_rad {
            self.trigger_bail(BailReason::InvertedLanding, roll_misalign, events);
            return;
        }

        // 2. Check board yaw alignment against travel direction (> 45° sideways triggers bail).
        let horiz_vel = Vec3::new(self.rider_vel.x, 0.0, self.rider_vel.z);
        if horiz_vel.length() > 1.2 {
            let board_fwd = self.board.orientation * Vec3::Z;
            let board_horiz = Vec3::new(board_fwd.x, 0.0, board_fwd.z).normalize_or_zero();
            let vel_dir = horiz_vel.normalize_or_zero();
            let yaw_dot = board_horiz.dot(vel_dir).abs().clamp(0.0, 1.0);
            let yaw_misalign = yaw_dot.acos();
            if yaw_misalign > self.config.max_landing_angle_rad {
                self.trigger_bail(BailReason::SidewaysLanding, yaw_misalign, events);
                return;
            }
        }

        // Clean landing! Detect AcidDrop when dropping from height onto a sloped transition.
        let drop_height = (self.air_peak_y - self.board.position.y).max(0.0);
        let landed =
            if self.active_trick.is_none() && surface.slope_angle_rad > 0.22 && drop_height >= 0.85
            {
                Some(SkateTrick::AcidDrop)
            } else {
                self.active_trick
            };

        self.state = SkateState::Rolling;
        self.rider_vel -= surface.normal * self.rider_vel.dot(surface.normal);
        self.board.front_wheels_grounded = true;
        self.board.back_wheels_grounded = true;
        self.board.board_caught = true;
        self.board.flip_angle = 0.0;
        self.board.shuv_angle = 0.0;
        self.board.pitch_angle = 0.0;
        self.board.flip_vel = 0.0;
        self.board.shuv_vel = 0.0;
        self.board.pitch_vel = 0.0;
        self.air_time_s = 0.0;
        self.active_trick = None;

        if let Some(trick) = landed {
            self.last_landed_trick = Some(trick);
            self.trick_history.push(trick);
            events.landed_trick = Some(trick);
        }

        self.sync_board_orientation_grounded(surface.normal, 0.0);
        self.rider_pos =
            self.board.position + surface.normal * (RIDER_COM_HEIGHT - self.crouch_depth);
    }

    fn trigger_bail(
        &mut self,
        reason: BailReason,
        misalignment_rad: f32,
        events: &mut SkateStepEvents,
    ) {
        self.state = SkateState::Bailed;
        self.active_trick = None;
        self.board.board_caught = false;
        self.board.front_wheels_grounded = false;
        self.board.back_wheels_grounded = false;

        let ragdoll_mass = ActiveRagdollRig::total_mass_kg();
        // Forward momentum + upward stumble pop translated into exact N·s impulse.
        let tumble_vel = Vec3::new(
            self.rider_vel.x * 0.85,
            self.rider_vel.y.abs().clamp(1.2, 4.5),
            self.rider_vel.z * 0.85,
        );
        let linear_impulse = tumble_vel * ragdoll_mass;

        let speed = self.rider_vel.length().max(2.0);
        let angular_impulse = match reason {
            BailReason::InvertedLanding => Vec3::new(speed * 0.9, 0.6, speed * 0.7),
            BailReason::SidewaysLanding => Vec3::new(speed * 0.6, 1.4, -speed * 0.85),
            BailReason::GrindBalanceLoss => Vec3::new(0.8, 0.5, self.balance_meter.signum() * 4.2),
            BailReason::WallImpact => Vec3::new(-speed * 0.7, 0.9, speed * 0.4),
        };
        let struck_segment = match reason {
            BailReason::InvertedLanding | BailReason::WallImpact => HumanoidSegment::Chest,
            BailReason::SidewaysLanding | BailReason::GrindBalanceLoss => HumanoidSegment::Pelvis,
        };

        // Eject board away from rider.
        let eject_vel = self.rider_vel * 1.15 + Vec3::new(1.4, 2.2, -0.8);
        let eject_ang = Vec3::new(9.5, 4.2, -6.8);
        self.board.linear_velocity = eject_vel;
        self.board.flip_vel = eject_ang.z;
        self.board.shuv_vel = eject_ang.y;
        self.board.pitch_vel = eject_ang.x;
        if reason == BailReason::WallImpact {
            // It stops at the wall and drops; the rider is what flies on.
            // `rider_vel` points back already.
            self.board.linear_velocity = self.rider_vel * 0.8 + Vec3::Y * 0.9;
            self.board.flip_vel = 0.8;
            self.board.shuv_vel = 1.1;
            self.board.pitch_vel = -3.2;
        }

        let handoff = BailImpulseHandoff {
            linear_impulse,
            angular_impulse,
            struck_segment,
            board_eject_velocity: self.board.linear_velocity,
            board_eject_angular_velocity: eject_ang,
            impact_misalignment_rad: misalignment_rad,
            reason,
        };
        self.last_bail = Some(handoff);
        events.bail_handoff = Some(handoff);
    }

    fn step_bailed(&mut self, dt: f32, env: &SkateEnvironment) {
        // Simulate ejected board sliding/tumbling independently while rider ragdoll runs.
        self.board.linear_velocity.y -= GRAVITY_MPS2 * dt;
        self.board.position += self.board.linear_velocity * dt;
        self.board.flip_angle += self.board.flip_vel * dt;
        self.board.shuv_angle += self.board.shuv_vel * dt;
        self.board.pitch_angle += self.board.pitch_vel * dt;

        let surface = env.sample_surface(self.board.position);
        // Wheels, deck or an end of it: whichever is lowest.
        let (tip, side) = (self.board.pitch_angle.sin(), self.board.flip_angle.sin());
        let stands = 0.5 + 0.5 * self.board.pitch_angle.cos() * self.board.flip_angle.cos();
        let min_y = surface.height_y
            + (DECK_RIDE_HEIGHT * stands).max(0.38 * tip.abs()).max(DECK_HALF_WIDTH * side.abs());
        if self.board.position.y <= min_y {
            self.board.position.y = min_y;
            if self.board.linear_velocity.y < 0.0 {
                self.board.linear_velocity.y *= -0.25;
            }
            let damp = (-4.5 * dt).exp();
            self.board.linear_velocity.x *= damp;
            self.board.linear_velocity.z *= damp;
            self.board.flip_vel *= damp;
            self.board.shuv_vel *= damp;
            self.board.pitch_vel *= damp;
        }
        if self.board.position.y < min_y + 0.03 {
            // It tips over onto its wheels or its back.
            let fall = (9.0 * dt).min(1.0);
            for angle in [&mut self.board.pitch_angle, &mut self.board.flip_angle] {
                *angle += ((*angle / PI).round() * PI - *angle) * fall;
            }
        }
        self.update_board_orientation_airborne();
    }

    fn sync_board_orientation_grounded(&mut self, normal: Vec3, carve_roll: f32) {
        let align_up = Quat::from_rotation_arc(Vec3::Y, normal.normalize_or_zero());
        let yaw_q = Quat::from_rotation_y(self.rider_yaw);
        let pitch_q = Quat::from_rotation_x(-self.board.pitch_angle);
        let roll_q = Quat::from_rotation_z(carve_roll);
        self.board.orientation = (align_up * yaw_q * pitch_q * roll_q).normalize();
    }

    fn update_board_orientation_airborne(&mut self) {
        let yaw_q = Quat::from_rotation_y(self.rider_yaw + self.board.shuv_angle);
        let pitch_q = Quat::from_rotation_x(-self.board.pitch_angle);
        let flip_q = Quat::from_rotation_z(self.board.flip_angle);
        self.board.orientation = (yaw_q * pitch_q * flip_q).normalize();
    }

    fn update_foot_ik_targets(&mut self) {
        let deck_fwd = self.board.orientation * Vec3::Z;
        let deck_up = self.board.orientation * Vec3::Y;

        // When board is spinning uncaught mid-air, lift feet clear above the deck so
        // rider IK targets remain decoupled from the flipping board.
        if self.state == SkateState::Airborne && !self.board.board_caught {
            let rider_fwd = self.heading_forward();
            let hover_center = self.board.position + Vec3::Y * 0.24;
            self.front_foot_target = hover_center + rider_fwd * 0.20;
            self.back_foot_target = hover_center - rider_fwd * 0.20;
        } else {
            let front_bolt = 0.22_f32;
            let back_bolt = -0.24_f32;
            self.front_foot_target = self.board.position + deck_fwd * front_bolt + deck_up * 0.03;
            self.back_foot_target = self.board.position + deck_fwd * back_bolt + deck_up * 0.03;
        }
    }

    /// Compute a canonical bit-exact FNV-1a 64-bit digest of the entire skate rig state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u32 = |h: &mut u64, v: u32| {
            for b in v.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f32 = |h: &mut u64, f: f32| {
            let canonical = if f == 0.0 { 0.0_f32 } else { f };
            mix_u32(h, canonical.to_bits());
        };
        let mix_vec3 = |h: &mut u64, v: Vec3| {
            mix_f32(h, v.x);
            mix_f32(h, v.y);
            mix_f32(h, v.z);
        };
        let mix_quat = |h: &mut u64, q: Quat| {
            mix_f32(h, q.x);
            mix_f32(h, q.y);
            mix_f32(h, q.z);
            mix_f32(h, q.w);
        };

        mix_u32(&mut hash, self.state as u32);
        mix_u32(&mut hash, self.stance as u32);
        mix_vec3(&mut hash, self.rider_pos);
        mix_vec3(&mut hash, self.rider_vel);
        mix_f32(&mut hash, self.rider_yaw);
        mix_f32(&mut hash, self.crouch_depth);
        mix_vec3(&mut hash, self.board.position);
        mix_quat(&mut hash, self.board.orientation);
        mix_f32(&mut hash, self.board.pitch_angle);
        mix_f32(&mut hash, self.board.flip_angle);
        mix_f32(&mut hash, self.board.shuv_angle);
        mix_f32(&mut hash, self.board.flip_vel);
        mix_f32(&mut hash, self.board.shuv_vel);
        mix_vec3(&mut hash, self.front_foot_target);
        mix_vec3(&mut hash, self.back_foot_target);
        mix_f32(&mut hash, self.balance_meter);
        mix_f32(&mut hash, self.slip.current_slip_ratio);
        mix_u32(&mut hash, (self.tick & 0xffff_ffff) as u32);
        mix_u32(&mut hash, self.trick_history.len() as u32);
        hash
    }
}

/// Height of the deck's middle over the top of a rail in each grind (`m`).
fn grind_lift(trick: SkateTrick) -> f32 {
    match trick {
        // The deck itself lies on the rail between the trucks.
        SkateTrick::Boardslide => 0.012,
        // One truck on, the middle higher.
        SkateTrick::FiveO | SkateTrick::Nosegrind => 0.055 + 0.21 * GRIND_TILT.sin(),
        _ => 0.055,
    }
}

const GRIND_TILT: f32 = 0.33;

fn grind_pitch(trick: SkateTrick) -> f32 {
    match trick {
        SkateTrick::FiveO => GRIND_TILT,
        SkateTrick::Nosegrind => -GRIND_TILT,
        _ => 0.0,
    }
}

fn wrap_angle_rad(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neutral_input() -> SkateInput {
        SkateInput::default()
    }

    #[test]
    fn flick_it_kickflip_and_treflip_recognition_rotation_and_clean_catch() {
        let env = SkateEnvironment::default();

        // 1. Kickflip: crouch-load down -> flick up-left -> airborne flip -> auto-catch -> clean land.
        let mut rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        rig.rider_vel = Vec3::new(0.0, 0.0, 5.0);

        // Hold crouch-load down for 18 ticks (150 ms).
        for _ in 0..18 {
            let input = SkateInput {
                right_stick: Vec2::new(0.0, -0.85),
                ..neutral_input()
            };
            let ev = rig.step_120hz(&input, &env);
            assert!(ev.triggered_trick.is_none());
        }
        assert!(rig.flick_buffer.is_loading());
        assert!(rig.crouch_depth > 0.10);

        // Flick up-left for Regular Kickflip.
        let flick_ev = rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(-0.68, 0.72),
                ..neutral_input()
            },
            &env,
        );
        assert_eq!(flick_ev.triggered_trick, Some(SkateTrick::Kickflip));
        assert_eq!(rig.state, SkateState::Airborne);
        assert!(rig.board.flip_vel.abs() > 10.0);
        assert!(!rig.board.board_caught);

        let mut saw_decoupled_spin = false;
        let mut saw_catch = false;
        let mut landed_trick = None;

        for _ in 0..180 {
            let ev = rig.step_120hz(&neutral_input(), &env);
            if rig.state == SkateState::Airborne
                && !rig.board.board_caught
                && rig.board.flip_angle.abs() > 1.0
            {
                // Feet hover clear above flipping deck.
                assert!(rig.front_foot_target.y > rig.board.position.y + 0.15);
                saw_decoupled_spin = true;
            }
            if ev.caught_board {
                saw_catch = true;
            }
            if let Some(t) = ev.landed_trick {
                landed_trick = Some(t);
                break;
            }
        }
        assert!(
            saw_decoupled_spin,
            "board should spin independently while feet hover"
        );
        assert!(saw_catch, "auto_catch should catch the Kickflip cleanly");
        assert_eq!(landed_trick, Some(SkateTrick::Kickflip));
        assert_eq!(rig.state, SkateState::Rolling);

        // 2. Treflip: scoop across lower hemisphere then flick up-left -> both flip_vel & shuv_vel active.
        let mut tre_rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        tre_rig.rider_vel = Vec3::new(0.0, 0.0, 5.5);

        let scoop_sequence = [
            Vec2::new(0.55, -0.80),
            Vec2::new(0.45, -0.85),
            Vec2::new(0.20, -0.92),
            Vec2::new(-0.10, -0.92),
            Vec2::new(-0.45, -0.80),
            Vec2::new(-0.62, -0.65),
        ];
        for &stick in &scoop_sequence {
            for _ in 0..4 {
                tre_rig.step_120hz(
                    &SkateInput {
                        right_stick: stick,
                        ..neutral_input()
                    },
                    &env,
                );
            }
        }
        let tre_ev = tre_rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(-0.65, 0.72),
                ..neutral_input()
            },
            &env,
        );
        assert_eq!(tre_ev.triggered_trick, Some(SkateTrick::Treflip));
        assert!(tre_rig.board.flip_vel.abs() > 10.0);
        assert!(tre_rig.board.shuv_vel.abs() > 10.0);

        let mut tre_landed = None;
        for _ in 0..200 {
            let ev = tre_rig.step_120hz(&neutral_input(), &env);
            if let Some(t) = ev.landed_trick {
                tre_landed = Some(t);
                break;
            }
        }
        assert_eq!(tre_landed, Some(SkateTrick::Treflip));
        assert_eq!(tre_rig.state, SkateState::Rolling);
    }

    #[test]
    fn manual_balance_and_ground_revert() {
        let env = SkateEnvironment::default();
        let mut rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        rig.rider_vel = Vec3::new(0.0, 0.0, 6.0);

        // Enter Manual via gentle downward right-stick hold.
        let mut entered = false;
        for _ in 0..60 {
            // Apply tiny counter-balance correction around ideal -0.36.
            let corr = -rig.balance_meter * 0.10;
            let ev = rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.36 + corr),
                    ..neutral_input()
                },
                &env,
            );
            if ev.triggered_trick == Some(SkateTrick::Manual) {
                entered = true;
            }
        }
        assert!(entered);
        assert_eq!(rig.state, SkateState::Manual);
        assert!(rig.board.pitch_angle > 0.15);
        assert!(!rig.board.front_wheels_grounded);
        assert!(rig.board.back_wheels_grounded);
        assert!(rig.balance_meter.abs() < 0.8);

        // Release right stick to land the Manual cleanly.
        let land_ev = rig.step_120hz(&neutral_input(), &env);
        assert_eq!(land_ev.landed_trick, Some(SkateTrick::Manual));
        assert_eq!(rig.state, SkateState::Rolling);

        // Trigger 180° ground Revert.
        let yaw_before = rig.rider_yaw;
        let speed_before = rig.rider_vel.length();
        let rev_ev = rig.step_120hz(
            &SkateInput {
                revert: true,
                ..neutral_input()
            },
            &env,
        );
        assert_eq!(rev_ev.triggered_trick, Some(SkateTrick::Revert));
        assert_eq!(rig.stance, FootStance::Fakie);
        assert!((wrap_angle_rad(rig.rider_yaw - yaw_before).abs() - PI).abs() < 0.05);
        assert!(rig.rider_vel.length() < speed_before);
    }

    #[test]
    fn rail_grind_snapping_and_balance_exit() {
        let mut env = SkateEnvironment::default();
        env.rails.push(GrindRail::segment(
            Vec3::new(0.0, 0.65, 1.5),
            Vec3::new(0.0, 0.65, 9.5),
            0.08,
        ));

        let mut rig = SkateRigV2::new(Vec3::new(0.0, 0.0, 0.0), FootStance::Regular);
        rig.rider_vel = Vec3::new(0.0, 0.0, 6.5);

        // Load and Ollie onto the rail.
        for _ in 0..14 {
            rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            &env,
        );

        let mut entered_grind = false;
        let mut exited_cleanly = false;
        for _ in 0..240 {
            let balance_input = -rig.balance_meter.clamp(-1.0, 1.0);
            let ev = rig.step_120hz(
                &SkateInput {
                    left_stick: Vec2::new(balance_input, 0.0),
                    ..neutral_input()
                },
                &env,
            );
            if rig.state == SkateState::Grinding {
                entered_grind = true;
            }
            if entered_grind && ev.landed_trick == Some(SkateTrick::FiftyFiftyGrind) {
                exited_cleanly = true;
                break;
            }
        }
        assert!(entered_grind, "rider should snap onto the rail");
        assert!(
            exited_cleanly,
            "rider should grind to rail end and exit cleanly"
        );

        // Second rail test: deliberately lean off balance to trigger GrindBalanceLoss bail.
        let mut bail_rig = SkateRigV2::new(Vec3::new(0.0, 0.0, 0.0), FootStance::Regular);
        bail_rig.rider_vel = Vec3::new(0.0, 0.0, 6.5);
        for _ in 0..14 {
            bail_rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        bail_rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            &env,
        );

        let mut bailed_from_grind = false;
        for _ in 0..240 {
            let ev = bail_rig.step_120hz(
                &SkateInput {
                    left_stick: Vec2::new(1.0, 0.0),
                    ..neutral_input()
                },
                &env,
            );
            if let Some(handoff) = ev.bail_handoff {
                assert_eq!(handoff.reason, BailReason::GrindBalanceLoss);
                bailed_from_grind = true;
                break;
            }
        }
        assert!(
            bailed_from_grind,
            "losing grind balance should trigger bail handoff"
        );
    }

    #[test]
    fn curved_ramp_pump_speed_gain_and_spine_transfer() {
        let mut env = SkateEnvironment::default();
        // Side A climbs along +Z from z=2.0 with radius 2.5 m up to coping.
        let radius = 2.5_f32;
        let max_angle = 1.25_f32;
        env.transitions.push(CurvedTransition {
            origin: Vec3::new(0.0, 0.0, 2.0),
            run_dir: Vec3::Z,
            radius,
            half_width: 3.0,
            max_angle_rad: max_angle,
            is_spine_face: true,
        });
        // Opposing spine face B descending along +Z (its run_dir points -Z back toward coping).
        let coping_z = 2.0 + radius * max_angle.sin();
        env.transitions.push(CurvedTransition {
            origin: Vec3::new(0.0, 0.0, coping_z + radius * max_angle.sin() + 0.15),
            run_dir: Vec3::NEG_Z,
            radius,
            half_width: 3.0,
            max_angle_rad: max_angle,
            is_spine_face: true,
        });

        // 1. Compare pumping vs non-pumping through the curved transition.
        let mut rig_no_pump = SkateRigV2::new(Vec3::new(0.0, 0.0, 2.2), FootStance::Regular);
        rig_no_pump.rider_vel = Vec3::new(0.0, 0.0, 6.0);

        let mut rig_pump = SkateRigV2::new(Vec3::new(0.0, 0.0, 2.2), FootStance::Regular);
        rig_pump.rider_vel = Vec3::new(0.0, 0.0, 6.0);

        let mut saw_pumping_state = false;
        for _ in 0..30 {
            rig_no_pump.step_120hz(&neutral_input(), &env);
            rig_pump.step_120hz(
                &SkateInput {
                    pump: true,
                    ..neutral_input()
                },
                &env,
            );
            if rig_pump.state == SkateState::Pumping {
                saw_pumping_state = true;
            }
        }
        assert!(saw_pumping_state);
        assert!(
            rig_pump.rider_vel.length() > rig_no_pump.rider_vel.length() + 0.35,
            "pumping on a curved transition should measurably boost speed ({} vs {})",
            rig_pump.rider_vel.length(),
            rig_no_pump.rider_vel.length(),
        );

        // 2. Spine transfer over coping onto the opposite transition.
        let mut spine_rig = SkateRigV2::new(Vec3::new(0.0, 0.0, 2.1), FootStance::Regular);
        spine_rig.rider_vel = Vec3::new(0.0, 0.0, 8.8);

        let mut triggered_spine = false;
        let mut landed_spine = false;
        for _ in 0..220 {
            let ev = spine_rig.step_120hz(
                &SkateInput {
                    pump: true,
                    spine_transfer: true,
                    ..neutral_input()
                },
                &env,
            );
            if ev.triggered_trick == Some(SkateTrick::SpineTransfer) {
                triggered_spine = true;
            }
            if ev.landed_trick == Some(SkateTrick::SpineTransfer) {
                landed_spine = true;
                break;
            }
        }
        assert!(
            triggered_spine,
            "should launch into SpineTransfer at spine coping"
        );
        assert!(landed_spine, "should land cleanly on opposite spine face");
        assert!(spine_rig.board.position.z > coping_z);
    }

    #[test]
    fn bad_angle_landing_triggers_bail_and_ragdoll_impulse_handoff() {
        let env = SkateEnvironment::default();
        let mut rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        rig.config.auto_catch = false;
        rig.rider_vel = Vec3::new(0.0, 0.0, 6.0);

        // Pop an uncaught Kickflip and force inverted orientation near landing.
        for _ in 0..16 {
            rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(-0.70, 0.70),
                ..neutral_input()
            },
            &env,
        );
        assert_eq!(rig.state, SkateState::Airborne);

        // Freeze board upside-down mid-air so landing violates >45° upright check.
        rig.board.flip_angle = PI;
        rig.board.flip_vel = 0.0;

        let mut handoff_opt = None;
        for _ in 0..180 {
            let ev = rig.step_120hz(&neutral_input(), &env);
            if let Some(h) = ev.bail_handoff {
                handoff_opt = Some(h);
                break;
            }
        }

        let handoff = handoff_opt.expect("inverted landing must emit BailImpulseHandoff");
        assert_eq!(rig.state, SkateState::Bailed);
        assert_eq!(handoff.reason, BailReason::InvertedLanding);
        assert!(handoff.linear_impulse.length() > 100.0);
        assert!(handoff.impact_misalignment_rad > MAX_LANDING_MISALIGNMENT_RAD);

        // Apply handoff directly into a real ActiveRagdollRig.
        let mut ragdoll = ActiveRagdollRig::new(rig.board.position);
        let vel_before = ragdoll.root_velocity;
        handoff.apply_to_ragdoll(&mut ragdoll);
        assert!(ragdoll.root_velocity.distance(vel_before) > 1.0);
        assert!(ragdoll.root_velocity.is_finite());
        assert!(
            ragdoll.joints[HumanoidSegment::Pelvis.index()]
                .angular_velocity
                .length()
                > 0.5
        );
    }

    #[test]
    fn wallride_adhesion_and_pop_off() {
        let mut env = SkateEnvironment::default();
        env.walls.push(WallrideSurface {
            origin: Vec3::new(1.0, 1.5, 5.0),
            normal: Vec3::NEG_X,
            half_width: 6.0,
            half_height: 2.0,
        });

        let mut rig = SkateRigV2::new(Vec3::new(0.65, 0.0, 0.5), FootStance::Regular);
        rig.rider_vel = Vec3::new(1.1, 0.0, 7.5);

        // Ollie into the wall.
        for _ in 0..14 {
            rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            &env,
        );

        let mut wallride_ticks = 0u32;
        let mut max_wall_z = 0.0_f32;
        for _ in 0..120 {
            rig.step_120hz(&neutral_input(), &env);
            if rig.state == SkateState::Wallride {
                wallride_ticks += 1;
                max_wall_z = max_wall_z.max(rig.board.position.z);
                // Board up-axis aligns with wall normal (-X).
                let board_up = rig.board.orientation * Vec3::Y;
                assert!(board_up.dot(Vec3::NEG_X) > 0.85);
            }
        }
        assert!(
            wallride_ticks >= 15,
            "rider should adhere to wallride for multiple ticks"
        );
        assert!(max_wall_z > 2.5);
    }

    #[test]
    fn bit_exact_120hz_determinism() {
        let mut env = SkateEnvironment::default();
        env.rails.push(GrindRail::segment(
            Vec3::new(0.0, 0.60, 4.0),
            Vec3::new(0.0, 0.60, 10.0),
            0.08,
        ));

        let mut rig_a = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        let mut rig_b = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);

        for tick in 0..300u32 {
            let input = match tick {
                0..=59 => SkateInput {
                    push: true,
                    left_stick: Vec2::new(0.15, 0.0),
                    ..neutral_input()
                },
                60..=75 => SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                76 => SkateInput {
                    right_stick: Vec2::new(-0.65, 0.72),
                    ..neutral_input()
                },
                180..=210 => SkateInput {
                    powerslide: true,
                    left_stick: Vec2::new(-0.8, 0.0),
                    ..neutral_input()
                },
                _ => neutral_input(),
            };

            rig_a.step_120hz(&input, &env);
            rig_b.step_120hz(&input, &env);
            assert_eq!(
                rig_a.state_digest(),
                rig_b.state_digest(),
                "determinism diverged at tick {tick}",
            );
        }
        assert_ne!(rig_a.state_digest(), 0);
    }

    #[test]
    fn powerslide_slip_curve_and_load_scaled_pop_height() {
        let env = SkateEnvironment::default();

        // 1. Short crouch-load vs long crouch-load produces strictly higher Ollie apex.
        let mut short_rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        for _ in 0..5 {
            short_rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        short_rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            &env,
        );
        for _ in 0..150 {
            short_rig.step_120hz(&neutral_input(), &env);
        }

        let mut long_rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        for _ in 0..36 {
            long_rig.step_120hz(
                &SkateInput {
                    right_stick: Vec2::new(0.0, -0.85),
                    ..neutral_input()
                },
                &env,
            );
        }
        long_rig.step_120hz(
            &SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            &env,
        );
        for _ in 0..180 {
            long_rig.step_120hz(&neutral_input(), &env);
        }
        assert!(
            long_rig.air_peak_y > short_rig.air_peak_y + 0.35,
            "longer crouch-load should yield higher pop ({} vs {})",
            long_rig.air_peak_y,
            short_rig.air_peak_y,
        );

        // 2. Powerslide slows down faster than carving with grip.
        let mut grip_rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        grip_rig.rider_vel = Vec3::new(0.0, 0.0, 10.0);
        let mut slide_rig = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        slide_rig.rider_vel = Vec3::new(0.0, 0.0, 10.0);

        for _ in 0..45 {
            grip_rig.step_120hz(
                &SkateInput {
                    left_stick: Vec2::new(0.6, 0.0),
                    ..neutral_input()
                },
                &env,
            );
            slide_rig.step_120hz(
                &SkateInput {
                    left_stick: Vec2::new(0.85, 0.0),
                    powerslide: true,
                    ..neutral_input()
                },
                &env,
            );
        }
        assert!(slide_rig.slip.is_sliding);
        assert!(slide_rig.rider_vel.length() < grip_rig.rider_vel.length() - 1.0);
    }

    fn assert_skate_invariants(rig: &SkateRigV2, env: &SkateEnvironment, frame: usize) {
        assert!(
            rig.rider_pos.is_finite()
                && rig.rider_vel.is_finite()
                && rig.rider_yaw.is_finite()
                && rig.crouch_depth.is_finite()
                && rig.balance_meter.is_finite()
                && rig.board.position.is_finite()
                && rig.board.orientation.is_finite()
                && rig.board.linear_velocity.is_finite()
                && rig.front_foot_target.is_finite()
                && rig.back_foot_target.is_finite(),
            "non-finite skate state detected at frame {frame}"
        );
        let min_board_y = env.ground_y + DECK_RIDE_HEIGHT * 0.5 - 1e-4;
        assert!(
            rig.board.position.y >= min_board_y,
            "board penetrated ground at frame {frame}: y={} < {min_board_y}",
            rig.board.position.y
        );
        assert!(
            rig.rider_pos.y >= env.ground_y - 1e-4,
            "rider CoM penetrated ground at frame {frame}: y={}",
            rig.rider_pos.y
        );
    }

    fn gauntlet_step_input(frame: usize, rig: &SkateRigV2) -> SkateInput {
        match frame {
            // Phase 1: Push acceleration from standstill along +Z.
            0..=79 => SkateInput {
                push: true,
                ..neutral_input()
            },
            // Phase 2: Crouch-load + Kickflip air trick (auto-catch + clean land).
            80..=95 => SkateInput {
                right_stick: Vec2::new(0.0, -0.85),
                ..neutral_input()
            },
            96 => SkateInput {
                right_stick: Vec2::new(-0.68, 0.72),
                ..neutral_input()
            },
            97..=219 => neutral_input(),
            // Phase 3: Build speed, Ollie onto rail, balance along grind, exit cleanly.
            220..=259 => SkateInput {
                push: true,
                ..neutral_input()
            },
            260..=273 => SkateInput {
                right_stick: Vec2::new(0.0, -0.85),
                ..neutral_input()
            },
            274 => SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            275..=469 => {
                if rig.state == SkateState::Grinding {
                    SkateInput {
                        left_stick: Vec2::new(-rig.balance_meter.clamp(-1.0, 1.0), 0.0),
                        ..neutral_input()
                    }
                } else {
                    neutral_input()
                }
            }
            // Phase 4: Carving / turn grip (spans across frame-500 rollback boundary).
            470..=509 => SkateInput {
                push: true,
                left_stick: Vec2::new(0.45, 0.0),
                ..neutral_input()
            },
            510..=549 => SkateInput {
                push: true,
                left_stick: Vec2::new(-0.45, 0.0),
                ..neutral_input()
            },
            // Phase 5: Manual balance hold + clean release.
            550..=564 => SkateInput {
                push: true,
                ..neutral_input()
            },
            565..=634 => {
                let corr = -rig.balance_meter * 0.12;
                SkateInput {
                    right_stick: Vec2::new(0.0, -0.36 + corr),
                    ..neutral_input()
                }
            }
            635..=659 => neutral_input(),
            // Phase 6: 180° ground revert spin.
            660..=669 => SkateInput {
                push: true,
                ..neutral_input()
            },
            670 => SkateInput {
                revert: true,
                ..neutral_input()
            },
            671..=709 => neutral_input(),
            // Phase 7: High-speed push + Ollie + intentional 90° sideways air spin -> bail handoff.
            710..=809 => SkateInput {
                push: true,
                ..neutral_input()
            },
            810..=823 => SkateInput {
                right_stick: Vec2::new(0.0, -0.85),
                ..neutral_input()
            },
            824 => SkateInput {
                right_stick: Vec2::new(0.0, 0.85),
                ..neutral_input()
            },
            825..=899 => {
                if rig.state == SkateState::Airborne {
                    SkateInput {
                        left_stick: Vec2::new(1.0, 0.0),
                        ..neutral_input()
                    }
                } else {
                    neutral_input()
                }
            }
            900..=999 => neutral_input(),
            _ => neutral_input(),
        }
    }

    #[test]
    fn skate3_1000_frame_deterministic_replay_rollback_oracle_gauntlet() {
        const TOTAL_FRAMES: usize = 1000;
        const ROLLBACK_FRAME: usize = 500;

        let mut env = SkateEnvironment::default();
        env.rails.push(GrindRail::segment(
            Vec3::new(0.0, 0.65, 11.0),
            Vec3::new(0.0, 0.65, 22.0),
            0.10,
        ));

        let mut rig_a = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        let mut recorded_inputs = Vec::with_capacity(TOTAL_FRAMES);
        let mut digests_a = Vec::with_capacity(TOTAL_FRAMES);
        let mut snapshot_500: Option<SkateRigV2> = None;

        // Telemetry flags confirming every maneuver in the gauntlet occurred.
        let mut max_push_speed = 0.0_f32;
        let mut saw_carve_turn_with_grip = false;
        let mut saw_ollie_trigger = false;
        let mut saw_kickflip_land = false;
        let mut saw_rail_grind = false;
        let mut saw_grind_exit = false;
        let mut saw_manual_state = false;
        let mut saw_manual_land = false;
        let mut saw_revert_land = false;
        let mut bail_handoff_opt: Option<BailImpulseHandoff> = None;
        let mut ragdoll_opt: Option<ActiveRagdollRig> = None;

        for frame in 0..TOTAL_FRAMES {
            if frame == ROLLBACK_FRAME {
                snapshot_500 = Some(rig_a.clone());
            }

            let input = gauntlet_step_input(frame, &rig_a);
            recorded_inputs.push(input);
            let ev = rig_a.step_120hz(&input, &env);
            assert_skate_invariants(&rig_a, &env, frame);
            digests_a.push(rig_a.state_digest());

            if frame < 80 {
                max_push_speed = max_push_speed.max(rig_a.rider_vel.length());
            }
            if (470..550).contains(&frame) && rig_a.rider_yaw.abs() > 0.15 && !rig_a.slip.is_sliding
            {
                saw_carve_turn_with_grip = true;
            }
            if ev.triggered_trick == Some(SkateTrick::Ollie) {
                saw_ollie_trigger = true;
            }
            if ev.landed_trick == Some(SkateTrick::Kickflip) {
                saw_kickflip_land = true;
            }
            if rig_a.state == SkateState::Grinding {
                saw_rail_grind = true;
            }
            if ev.landed_trick == Some(SkateTrick::FiftyFiftyGrind) {
                saw_grind_exit = true;
            }
            if rig_a.state == SkateState::Manual {
                saw_manual_state = true;
            }
            if ev.landed_trick == Some(SkateTrick::Manual) {
                saw_manual_land = true;
            }
            if ev.landed_trick == Some(SkateTrick::Revert) {
                saw_revert_land = true;
            }
            if let Some(handoff) = ev.bail_handoff
                && bail_handoff_opt.is_none()
            {
                let mut ragdoll = ActiveRagdollRig::new(rig_a.board.position);
                handoff.apply_to_ragdoll(&mut ragdoll);
                bail_handoff_opt = Some(handoff);
                ragdoll_opt = Some(ragdoll);
            }
        }

        // 1. Verify all 7 gauntlet maneuvers executed cleanly.
        assert!(
            max_push_speed > 4.0,
            "push acceleration should exceed 4.0 m/s, got {max_push_speed}"
        );
        assert!(
            saw_carve_turn_with_grip,
            "carving phase must turn with urethane grip"
        );
        assert!(saw_ollie_trigger, "gauntlet must trigger an Ollie");
        assert!(saw_kickflip_land, "gauntlet must land a Kickflip cleanly");
        assert!(saw_rail_grind, "gauntlet must snap into rail grind");
        assert!(saw_grind_exit, "gauntlet must exit rail grind cleanly");
        assert!(
            saw_manual_state && saw_manual_land,
            "gauntlet must hold and land a Manual"
        );
        assert!(saw_revert_land, "gauntlet must execute a 180° Revert");
        assert_eq!(rig_a.stance, FootStance::Fakie);

        let handoff =
            bail_handoff_opt.expect("high-speed sideways landing must trigger bail handoff");
        assert_eq!(rig_a.state, SkateState::Bailed);
        assert_eq!(handoff.reason, BailReason::SidewaysLanding);
        assert!(handoff.linear_impulse.length() > 150.0);

        let ragdoll = ragdoll_opt.expect("ragdoll must receive bail handoff");
        assert!(ragdoll.root_velocity.is_finite());
        assert!(ragdoll.root_velocity.length() > 1.5);
        assert!(
            ragdoll.joints[HumanoidSegment::Pelvis.index()]
                .angular_velocity
                .length()
                > 1.0
        );

        // 2. Bit-exact determinism: independent Run B produces identical digests on all 1,000 frames.
        let mut rig_b = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
        for (frame, input) in recorded_inputs.iter().enumerate() {
            rig_b.step_120hz(input, &env);
            assert_skate_invariants(&rig_b, &env, frame);
            assert_eq!(
                rig_b.state_digest(),
                digests_a[frame],
                "independent run diverged at frame {frame}"
            );
        }
        assert_eq!(rig_a.state_digest(), rig_b.state_digest());
        assert_eq!(rig_a.tick, TOTAL_FRAMES as u64);

        // 3. Mid-run snapshot + rollback at frame 500 + replay 500..1000 produces bit-exact frame-1000 digest.
        let mut rolled_back = snapshot_500.expect("snapshot captured at frame 500");
        assert_eq!(rolled_back.tick, ROLLBACK_FRAME as u64);
        for frame in ROLLBACK_FRAME..TOTAL_FRAMES {
            rolled_back.step_120hz(&recorded_inputs[frame], &env);
            assert_skate_invariants(&rolled_back, &env, frame);
            assert_eq!(
                rolled_back.state_digest(),
                digests_a[frame],
                "rollback replay diverged at frame {frame}"
            );
        }
        assert_eq!(
            rolled_back.state_digest(),
            digests_a[TOTAL_FRAMES - 1],
            "frame-1000 digest after rollback at frame 500 must be bit-exact"
        );
    }
}
