//! Procedural animation: one pose generator per [`AvatarMode`], driven by
//! [`AnimState`], blended across mode changes, with leg IK onto the terrain.
//!
//! Locomotion uses parametric gait knobs (Mirrors `GaitStyleKnobs::from_archetype`
//! (foreplay-core/src/locomotion_crafter.rs): `HeavyBrawlerStride` is the Andreas
//! swagger walk, `AthleticJog`, `HeroicSprint`, `StealthCrouchWalk`). Feet follow
//! planted stance trajectories whose length matches the body speed, so feet do
//! not slide, and are placed on the ground with two-bone IK.

use foreplay_gameplay::vehicle::seat::Cockpit;
use super::rig::{self, *};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Gait knobs (subset of `GaitStyleKnobs`).
#[derive(Clone, Copy, Debug)]
pub struct Gait {
    pub cadence_hz: f32,
    pub stride_m: f32,
    pub bounce_m: f32,
    pub hip_sway: f32,
    pub hip_twist: f32,
    pub pelvis_tilt: f32,
    pub torso_lean: f32,
    pub counter_twist: f32,
    pub swagger: f32,
    pub arm_swing: f32,
    pub elbow: f32,
    pub knee_lift: f32,
    pub crouch_m: f32,
    pub head_bob: f32,
}

impl Gait {
    /// Andreas walk: `GaitArchetype::HeavyBrawlerStride`.
    pub const BRAWLER: Gait = Gait {
        cadence_hz: 0.84,
        stride_m: 1.72,
        bounce_m: 0.052,
        hip_sway: 0.04,
        hip_twist: 0.125,
        pelvis_tilt: 0.05,
        torso_lean: 0.11,
        counter_twist: 0.85,
        swagger: 0.165,
        arm_swing: 0.54,
        elbow: 0.58,
        knee_lift: 0.44,
        crouch_m: 0.055,
        head_bob: 0.018,
    };
    /// `GaitArchetype::NeutralWalk` (townsfolk).
    pub const NEUTRAL: Gait = Gait {
        cadence_hz: 0.95,
        stride_m: 1.50,
        bounce_m: 0.032,
        hip_sway: 0.055,
        hip_twist: 0.09,
        pelvis_tilt: 0.02,
        torso_lean: 0.04,
        counter_twist: 0.90,
        swagger: 0.05,
        arm_swing: 0.42,
        elbow: 0.30,
        knee_lift: 0.48,
        crouch_m: 0.0,
        head_bob: 0.012,
    };
    /// `GaitArchetype::AthleticJog`.
    pub const JOG: Gait = Gait {
        cadence_hz: 1.35,
        stride_m: 2.60,
        bounce_m: 0.065,
        hip_sway: 0.045,
        hip_twist: 0.14,
        pelvis_tilt: 0.06,
        torso_lean: 0.14,
        counter_twist: 1.05,
        swagger: 0.07,
        arm_swing: 0.72,
        elbow: 1.05,
        knee_lift: 0.74,
        crouch_m: 0.03,
        head_bob: 0.018,
    };
    /// `GaitArchetype::HeroicSprint`.
    pub const SPRINT: Gait = Gait {
        cadence_hz: 1.78,
        stride_m: 3.80,
        bounce_m: 0.085,
        hip_sway: 0.04,
        hip_twist: 0.19,
        pelvis_tilt: 0.10,
        torso_lean: 0.28,
        counter_twist: 1.10,
        swagger: 0.09,
        arm_swing: 0.96,
        elbow: 1.50,
        knee_lift: 1.06,
        crouch_m: 0.06,
        head_bob: 0.022,
    };
    /// `GaitArchetype::StealthCrouchWalk`.
    pub const CROUCH: Gait = Gait {
        cadence_hz: 0.78,
        stride_m: 1.24,
        bounce_m: 0.015,
        hip_sway: 0.035,
        hip_twist: 0.11,
        pelvis_tilt: 0.14,
        torso_lean: 0.32,
        counter_twist: 0.95,
        swagger: 0.04,
        arm_swing: 0.28,
        elbow: 0.95,
        knee_lift: 0.70,
        crouch_m: 0.26,
        head_bob: 0.006,
    };

    pub fn lerp(&self, o: &Gait, t: f32) -> Gait {
        let l = |a: f32, b: f32| a + (b - a) * t;
        Gait {
            cadence_hz: l(self.cadence_hz, o.cadence_hz),
            stride_m: l(self.stride_m, o.stride_m),
            bounce_m: l(self.bounce_m, o.bounce_m),
            hip_sway: l(self.hip_sway, o.hip_sway),
            hip_twist: l(self.hip_twist, o.hip_twist),
            pelvis_tilt: l(self.pelvis_tilt, o.pelvis_tilt),
            torso_lean: l(self.torso_lean, o.torso_lean),
            counter_twist: l(self.counter_twist, o.counter_twist),
            swagger: l(self.swagger, o.swagger),
            arm_swing: l(self.arm_swing, o.arm_swing),
            elbow: l(self.elbow, o.elbow),
            knee_lift: l(self.knee_lift, o.knee_lift),
            crouch_m: l(self.crouch_m, o.crouch_m),
            head_bob: l(self.head_bob, o.head_bob),
        }
    }

    /// Knobs for a speed (m/s), from a base walk style.
    pub fn for_speed(walk: &Gait, v: f32) -> Gait {
        if v < 2.2 {
            *walk
        } else if v < 3.6 {
            walk.lerp(&Gait::JOG, smooth((v - 2.2) / 1.4))
        } else if v < 6.0 {
            Gait::JOG.lerp(&Gait::SPRINT, smooth((v - 3.6) / 2.4))
        } else {
            Gait::SPRINT
        }
    }
}

/// What the hero is holding (set by the game; combat owns it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Held {
    #[default]
    None,
    Rifle,
    Pistol,
    Machete,
    /// A sword for both hands.
    Great,
    /// Two blades, one in each hand.
    Dual,
    /// Quarterstaff held with spaced two-hand grip.
    Staff,
    /// Spear or halberd held with wide two-hand grip.
    Spear,
    /// Short close-quarters blade.
    Dagger,
    /// One-handed hatchet or axe.
    Hatchet,
}

pub fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn rx(a: f32) -> Quat {
    Quat::from_rotation_x(a)
}
fn ry(a: f32) -> Quat {
    Quat::from_rotation_y(a)
}
fn rz(a: f32) -> Quat {
    Quat::from_rotation_z(a)
}

/// Side-indexed joint sets.
#[derive(Clone, Copy, Debug)]
pub struct Limb {
    pub side: f32,
    pub clav: usize,
    pub uarm: usize,
    pub farm: usize,
    pub hand: usize,
    pub f1: usize,
    pub f2: usize,
    pub thumb: usize,
    pub thigh: usize,
    pub shin: usize,
    pub foot: usize,
    pub toe: usize,
}

pub const LEFT: Limb = Limb {
    side: 1.0,
    clav: L_CLAV,
    uarm: L_UARM,
    farm: L_FARM,
    hand: L_HAND,
    f1: L_FING1,
    f2: L_FING2,
    thumb: L_THUMB,
    thigh: L_THIGH,
    shin: L_SHIN,
    foot: L_FOOT,
    toe: L_TOE,
};
pub const RIGHT: Limb = Limb {
    side: -1.0,
    clav: R_CLAV,
    uarm: R_UARM,
    farm: R_FARM,
    hand: R_HAND,
    f1: R_FING1,
    f2: R_FING2,
    thumb: R_THUMB,
    thigh: R_THIGH,
    shin: R_SHIN,
    foot: R_FOOT,
    toe: R_TOE,
};

/// Arm by angles: `swing` forward (shoulder flexion), `abduct` out to the side
/// from hanging, `twist` about the bone, `elbow` flexion.
pub fn set_arm(pose: &mut Pose, l: Limb, swing: f32, abduct: f32, twist: f32, elbow: f32) {
    let s = l.side;
    let hang = rz(-s * (FRAC_PI_2 - ARM_DROP));
    let tw = Quat::from_axis_angle(arm_dir(s), twist * s);
    pose.rot[l.uarm] = rx(-swing) * rz(s * abduct) * hang * tw;
    pose.rot[l.farm] = Quat::from_axis_angle(s * palm_dir(s), elbow.max(0.0));
}

/// Finger curl 0 (open) .. 1 (fist), thumb 0..1.
pub fn set_fingers(pose: &mut Pose, l: Limb, curl: f32, thumb: f32) {
    let ax = Vec3::new(0.0, 0.0, -l.side);
    pose.rot[l.f1] = Quat::from_axis_angle(ax, curl * 1.35);
    pose.rot[l.f2] = Quat::from_axis_angle(ax, curl * 1.65);
    let tax = (ax + arm_dir(l.side) * 0.3).normalize();
    pose.rot[l.thumb] = Quat::from_axis_angle(tax, thumb * 0.7) * Quat::from_axis_angle(Vec3::Y, -l.side * thumb * 0.3);
}

/// Wrist flexion (towards the palm) and deviation.
pub fn set_wrist(pose: &mut Pose, l: Limb, flex: f32, dev: f32) {
    let s = l.side;
    pose.rot[l.hand] = Quat::from_axis_angle(s * palm_dir(s), flex) * Quat::from_axis_angle(Vec3::new(0.0, 0.0, -s), dev);
}

/// Leg by angles (hip flexion forward, abduction, knee flexion, ankle plantar-flexion).
pub fn set_leg(pose: &mut Pose, l: Limb, flex: f32, abduct: f32, knee: f32, ankle: f32) {
    pose.rot[l.thigh] = rx(-flex) * rz(l.side * abduct);
    pose.rot[l.shin] = rx(knee.max(0.0));
    pose.rot[l.foot] = rx(ankle);
}

/// Distribute a rotation over the three spine joints.
pub fn set_spine(pose: &mut Pose, pitch: f32, yaw: f32, roll: f32) {
    let q = |w: f32| ry(yaw * w) * rx(pitch * w) * rz(roll * w);
    pose.rot[SPINE] = q(0.3) * pose.rot[SPINE];
    pose.rot[SPINE1] = q(0.35) * pose.rot[SPINE1];
    pose.rot[CHEST] = q(0.35) * pose.rot[CHEST];
}

/// Everything the pose generators need for one evaluation.
#[allow(missing_debug_implementations)] // holds `&dyn WorldQuery`
pub struct Ctx<'a> {
    pub sk: &'a Skeleton,
    pub a: &'a AnimState,
    pub world: &'a dyn WorldQuery,
    pub t: f32,
    pub dt: f32,
    /// Gait phase 0..1 (left foot strike at 0).
    pub phase: f32,
    /// Base walk style.
    pub walk: Gait,
    /// Model matrix (character -> world) without per-mode extras.
    pub model: Mat4,
    pub held: Held,
    /// Steering (-1..1) for the driving pose.
    pub steer: f32,
    /// The seat of a car made of real parts, and how the car leans under its heading.
    pub seat: Option<(Cockpit, Quat)>,
    /// 0..1 speech intensity (jaw + gestures).
    pub talk: f32,
    /// World point to look at.
    pub look_at: Option<Vec3>,
    /// Seconds since landing (for the landing dip), large if not landing.
    pub since_land: f32,
    pub land_impact: f32,
    /// Standing idle of this character.
    pub idle: super::idle::IdleStyle,
}

impl Ctx<'_> {
    /// Ground height (character space y) under a character-space xz point.
    pub fn ground_local(&self, p: Vec3) -> f32 {
        let w = self.model.transform_point3(Vec3::new(p.x, 0.0, p.z));
        // the walkable floor reachable from the feet (decks, stairs, road tops)
        self.world.ground_below(Vec3::new(w.x, self.a.pos.y + 0.5, w.z)) - self.a.pos.y
    }
}

// ------------------------------------------------------------ idle & locomotion

/// Breathing / idle overlay (always applied lightly).
fn breathe(pose: &mut Pose, t: f32, amt: f32) {
    let b = (t * TAU / 4.2).sin();
    pose.rot[SPINE1] = rx(-0.012 * b * amt) * pose.rot[SPINE1];
    pose.rot[CHEST] = rx(-0.018 * b * amt) * pose.rot[CHEST];
    pose.rot[L_CLAV] = rz(0.012 * b * amt) * pose.rot[L_CLAV];
    pose.rot[R_CLAV] = rz(-0.012 * b * amt) * pose.rot[R_CLAV];
    pose.rot[NECK] = rx(0.010 * b * amt) * pose.rot[NECK];
}

/// Standing / walking / running / crouching on the ground with planted feet.
pub fn locomotion(c: &Ctx, crouch: f32) -> Pose {
    let mut pose = Pose::default();
    let v = c.a.speed.max(0.0);
    let move_w = smooth(v / 0.6);
    let mut g = Gait::for_speed(&c.walk, v);
    if crouch > 0.0 {
        g = g.lerp(&Gait::CROUCH, crouch);
    }
    let run_w = smooth((v - 2.4) / 1.6);
    let ph = c.phase;
    let t = c.t;
    // duty factor: walking ~0.62, running ~0.36
    let duty = 0.62 - 0.26 * run_w;
    let cad = g.cadence_hz * (0.8 + 0.2 * (v / (g.cadence_hz * g.stride_m).max(0.5)).min(1.6));
    let stride = v / cad.max(0.1);
    let sk = c.sk;
    let hip_y = sk.bind[HIPS].y;
    let s = sk.scale();

    // ---- pelvis
    let bounce_walk = 0.5 * (TAU * 2.0 * (ph - duty * 0.5)).cos();
    let bounce = g.bounce_m * move_w * (bounce_walk * (1.0 - run_w) - bounce_walk * run_w);
    let idle_sway = (t * TAU / 5.3).sin() * 0.012 * (1.0 - move_w);
    let sway = (TAU * ph).sin() * 0.022 * move_w * (1.0 - 0.6 * run_w);
    pose.hips = Vec3::new(sway + idle_sway, bounce - g.crouch_m * move_w - crouch * 0.05 - 0.012 * (1.0 - move_w), 0.0);
    let twist = g.hip_twist * (TAU * ph).sin() * move_w;
    let tilt = g.hip_sway * (TAU * ph).cos() * move_w;
    let lean_fwd = (g.torso_lean * move_w + c.a.lean.y * 0.6).clamp(-0.5, 0.9) + crouch * 0.25;
    pose.rot[HIPS] = ry(twist) * rz(tilt + c.a.lean.x * 0.35) * rx(g.pelvis_tilt * move_w + crouch * 0.25 + idle_sway * 0.5);
    // ---- spine: counter-twist, lean, swagger
    let swag = g.swagger * (TAU * ph).sin() * move_w;
    set_spine(&mut pose, lean_fwd - g.pelvis_tilt * move_w * 0.8 - crouch * 0.1, -twist * g.counter_twist - twist * 0.15, -tilt * 0.6 + swag * 0.35);
    pose.rot[L_CLAV] = rz(swag * 0.5);
    pose.rot[R_CLAV] = rz(swag * 0.5);
    // head keeps the gaze level
    pose.rot[NECK] = rx(-lean_fwd * 0.45) * ry(twist * 0.3);
    pose.rot[HEAD] = rx(-lean_fwd * 0.35 + (TAU * 2.0 * ph).sin() * 0.02 * move_w);
    // ---- arms swing opposite the legs
    let sw = (TAU * ph).cos();
    let elbow = g.elbow * (0.6 + 0.4 * move_w) + 0.1;
    for l in [LEFT, RIGHT] {
        let dir = if l.side > 0.0 { -1.0 } else { 1.0 };
        let swing = dir * g.arm_swing * sw * move_w + 0.05 + crouch * 0.3;
        let fwd_bias = (swing.max(0.0)) * 0.35;
        let abd = 0.11 + 0.05 * run_w + 0.04 * (1.0 - move_w);
        set_arm(&mut pose, l, swing, abd, 0.15, elbow + fwd_bias * (0.5 + run_w));
        set_wrist(&mut pose, l, 0.12, 0.0);
        set_fingers(&mut pose, l, 0.25 + 0.45 * run_w, 0.25 + 0.3 * run_w);
    }
    // ---- legs: planted stance + swing arcs, IK onto the ground
    let mut lowest = 0.0f32;
    let mut targets = [(Vec3::ZERO, 0.0f32, 0.0f32); 2];
    for (k, l) in [LEFT, RIGHT].iter().enumerate() {
        let u = (ph + if l.side > 0.0 { 0.0 } else { 0.5 }).rem_euclid(1.0);
        let half = stride * duty * 0.5;
        let (z, lift, pitch) = if u < duty {
            let st = u / duty;
            // heel strike -> flat -> heel rise
            let pitch = -0.25 * (1.0 - smooth(st / 0.15)) + 0.55 * smooth((st - 0.65) / 0.35) * move_w;
            (half - st * 2.0 * half, 0.0, pitch)
        } else {
            let sw = (u - duty) / (1.0 - duty);
            let z = -half + smooth(sw) * 2.0 * half;
            let h = (sw * PI).sin() * (0.06 + 0.22 * g.knee_lift * (0.5 + run_w)) * move_w + (1.0 - sw).powi(3) * 0.12 * run_w;
            (z, h, 0.3 * (1.0 - smooth(sw * 1.6)) * move_w - 0.25 * smooth((sw - 0.7) / 0.3))
        };
        let x = sk.bind[l.foot].x + l.side * (0.015 + 0.02 * crouch) * s;
        let fz = sk.bind[l.foot].z + z * move_w;
        let gy = c.ground_local(Vec3::new(x, 0.0, fz));
        lowest = lowest.min(gy);
        targets[k] = (Vec3::new(x, gy + lift, fz), pitch, gy);
    }
    // drop the pelvis so the lower foot can reach
    let avg = (targets[0].2 + targets[1].2) * 0.5;
    pose.hips.y += lowest.min(avg).min(0.0) * 0.9 + (avg - lowest).min(0.0) * 0.1;
    let _ = hip_y;
    for (k, l) in [LEFT, RIGHT].iter().enumerate() {
        let (tgt, pitch, _gy) = targets[k];
        place_foot(sk, &mut pose, *l, tgt, pitch, 0.0);
    }
    breathe(&mut pose, t, 0.3 * move_w);
    // standing still: the character's own idle (breathing, weight shift,
    // glances, fidgets), blended out as the gait comes in
    if crouch <= 0.0 && move_w < 1.0 {
        let idle = super::idle::idle_pose(c);
        return if move_w <= 0.0 { idle } else { idle.blend(&pose, smooth(move_w)) };
    }
    pose
}

/// IK a leg so the sole's ankle lands at `sole` (ankle height added), foot pitched
/// by `pitch` (positive = heel up, rolling over the ball).
pub fn place_foot(sk: &Skeleton, pose: &mut Pose, l: Limb, sole: Vec3, pitch: f32, yaw: f32) {
    let ank_h = sk.bind[l.foot].y;
    let ball = sk.bind[l.toe] - sk.bind[l.foot];
    // rolling about the ball when the heel rises, about the heel when toes lift
    let q = rx(-0.0) * ry(yaw);
    let ankle = if pitch > 0.0 {
        // pivot at the ball: ankle rises
        let piv = sole + q * Vec3::new(0.0, 0.0, ball.z);
        piv + q * (rx(-pitch) * Vec3::new(0.0, ank_h, -ball.z))
    } else {
        let heel = Vec3::new(0.0, 0.0, -0.06 * sk.scale());
        let piv = sole + q * heel;
        piv + q * (rx(-pitch) * (Vec3::new(0.0, ank_h, 0.0) - heel))
    };
    let pole = Vec3::new(l.side * 0.08, 0.0, 1.0);
    two_bone_ik(sk, pose, l.thigh, l.shin, l.foot, ankle, pole);
    // foot orientation in character space
    let g = Globals::solve(sk, pose);
    let want = q * rx(pitch.max(-0.6));
    pose.rot[l.foot] = (g.rot[l.shin].inverse() * want).normalize();
    // toes stay flat when the heel is up
    pose.rot[l.toe] = rx(-pitch.max(0.0) * 0.9);
}

// ------------------------------------------------------------ air

pub fn air(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let vy = c.a.velocity.y;
    let rise = smooth(vy / 4.0);
    let fall = smooth(-vy / 8.0);
    let t = c.t;
    let tuck = rise * 0.9 + 0.2;
    let flail = fall * (t * 5.5).sin();
    pose.rot[HIPS] = rx(0.1 * rise - 0.08 * fall + c.a.lean.y * 0.3);
    set_spine(&mut pose, 0.15 * rise - 0.1 * fall, 0.0, flail * 0.05);
    set_leg(&mut pose, LEFT, 0.9 * tuck + 0.15 * fall, 0.06, 1.3 * tuck + 0.3 * fall, 0.2);
    set_leg(&mut pose, RIGHT, 0.35 * tuck - 0.1 * fall + 0.1 * flail, 0.06, 0.9 * tuck + 0.45, 0.35);
    for l in [LEFT, RIGHT] {
        let up = 0.6 * fall + 0.25;
        set_arm(&mut pose, l, 0.4 * rise + 0.3 * fall + l.side * flail * 0.2, 0.35 + up, 0.0, 0.6 - 0.3 * fall);
        set_fingers(&mut pose, l, 0.3, 0.3);
    }
    pose.rot[HEAD] = rx(0.15 * fall);
    pose
}

// ------------------------------------------------------------ slide

pub fn slide(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    pose.hips = Vec3::new(0.0, -0.58 * sk.scale(), -0.1);
    pose.rot[HIPS] = rx(-0.55) * ry(0.25);
    set_spine(&mut pose, 0.35, -0.15, 0.0);
    pose.rot[HEAD] = rx(0.25);
    // lead leg out in front, trail leg folded underneath
    let g = c.ground_local(Vec3::ZERO);
    let lead = Vec3::new(0.12, g + 0.08, 0.85);
    let trail = Vec3::new(-0.16, g + 0.10, 0.05);
    let pl = Vec3::Z;
    two_bone_ik(sk, &mut pose, L_THIGH, L_SHIN, L_FOOT, lead, pl + Vec3::Y);
    pose.rot[L_FOOT] = rx(-0.5);
    two_bone_ik(sk, &mut pose, R_THIGH, R_SHIN, R_FOOT, trail, Vec3::new(-0.6, 0.5, 1.0));
    pose.rot[R_FOOT] = rx(0.6);
    set_arm(&mut pose, LEFT, 0.9, 0.5, 0.0, 0.8);
    set_arm(&mut pose, RIGHT, -0.45, 0.55, 0.2, 0.15);
    set_fingers(&mut pose, LEFT, 0.3, 0.3);
    set_fingers(&mut pose, RIGHT, 0.1, 0.1);
    pose
}

// ------------------------------------------------------------ roll / wall run

/// Forward shoulder roll (dodge roll and landing roll): `AnimState::action`
/// is the progress, the hips somersault once while the body tucks.
pub fn roll(c: &Ctx) -> Pose {
    let mut pose = locomotion(c, 1.0);
    let act = c.a.action.clamp(0.0, 1.0);
    let r = smooth(act);
    let tuck = (act * PI).sin();
    pose.rot[HIPS] = rx(r * TAU) * pose.rot[HIPS];
    pose.hips.y -= 0.5 * tuck * c.sk.scale();
    set_spine(&mut pose, 0.8 * tuck, 0.0, 0.0);
    pose.rot[HEAD] = rx(0.5 * tuck);
    for l in [LEFT, RIGHT] {
        set_leg(&mut pose, l, 1.7 * tuck, 0.1, 2.1 * tuck, 0.3);
        set_arm(&mut pose, l, 1.1 * tuck, 0.35, 0.0, 1.6 * tuck);
        set_fingers(&mut pose, l, 0.5, 0.4);
    }
    // Rolls on whatever of it is lowest: soles, then hands, back and seat.
    let g = Globals::solve(c.sk, &pose);
    let round = |j: usize| match j {
        HIPS | SPINE | CHEST => 0.12,
        HEAD => 0.16,
        _ => c.sk.bind[j].y.min(0.07),
    } * if j == HIPS || j == HEAD { c.sk.scale() } else { 1.0 };
    let low = (0..NJ).map(|j| g.pos[j].y - round(j) - c.ground_local(g.pos[j]).clamp(-0.4, 0.4)).fold(f32::MAX, f32::min);
    pose.hips.y -= low;
    pose
}

/// Running along a wall: sprint cycle, body tilted away from the wall.
pub fn wallrun(c: &Ctx) -> Pose {
    let mut pose = locomotion(c, 0.0);
    pose.rot[HIPS] = rz(-c.a.lean.x * 0.9) * pose.rot[HIPS];
    pose
}

// ------------------------------------------------------------ climb

pub fn climb(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let s = sk.scale();
    let ph = c.phase;
    pose.hips = Vec3::new(0.0, 0.15 + 0.06 * (TAU * 2.0 * ph).sin(), 0.10);
    pose.rot[HIPS] = rx(-0.12);
    set_spine(&mut pose, 0.05, 0.0, 0.0);
    pose.rot[HEAD] = rx(-0.35);
    for l in [LEFT, RIGHT] {
        let u = (ph + if l.side > 0.0 { 0.0 } else { 0.5 }).rem_euclid(1.0);
        let reach = smooth(((u * TAU).sin() * 0.5 + 0.5).clamp(0.0, 1.0));
        let hand = Vec3::new(l.side * 0.24 * s, (1.85 + 0.40 * reach) * s + pose.hips.y, 0.38);
        two_bone_ik(sk, &mut pose, l.uarm, l.farm, l.hand, hand, Vec3::new(l.side, -1.0, -0.6));
        set_fingers(&mut pose, l, 0.75, 0.6);
        set_wrist(&mut pose, l, -0.4, 0.0);
        let fu = 1.0 - reach;
        let foot = Vec3::new(l.side * 0.15 * s, (0.30 + 0.45 * fu) * s + pose.hips.y, 0.30);
        two_bone_ik(sk, &mut pose, l.thigh, l.shin, l.foot, foot, Vec3::new(l.side * 0.4, 0.0, 1.0));
        pose.rot[l.foot] = rx(-0.2);
    }
    pose
}

// ------------------------------------------------------------ flight

/// Wingsuit: body horizontal, limbs spread to tension the membranes.
pub fn wingsuit(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let t = c.t;
    let flutter = (t * 9.0).sin() * 0.02;
    let pitch = FRAC_PI_2 - 0.18 + c.a.lean.y * 0.4;
    pose.rot[HIPS] = rz(-c.a.lean.x * 0.9) * rx(pitch);
    set_spine(&mut pose, -0.12, 0.0, 0.0);
    pose.rot[NECK] = rx(-0.55);
    pose.rot[HEAD] = rx(-0.45);
    for l in [LEFT, RIGHT] {
        // arms out wide and slightly back, palms down
        set_arm(&mut pose, l, -0.25 + c.a.lean.x * l.side * 0.15, 1.30 + flutter, -0.4, 0.06);
        set_fingers(&mut pose, l, 0.08, 0.0);
        set_leg(&mut pose, l, -0.08, 0.32, 0.08, 0.6);
    }
    pose
}

/// Parachute: hanging upright, hands up on the toggles.
pub fn parachute(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let s = sk.scale();
    let sway = (c.t * 1.3).sin() * 0.05;
    pose.rot[HIPS] = rz(sway - c.a.lean.x * 0.25) * rx(0.12);
    set_spine(&mut pose, -0.05, 0.0, 0.0);
    pose.rot[HEAD] = rx(0.25);
    for l in [LEFT, RIGHT] {
        let pull = (c.a.lean.x * l.side).max(0.0) * 0.25;
        let hand = Vec3::new(l.side * 0.27 * s, (2.02 - pull) * s, 0.04);
        two_bone_ik(sk, &mut pose, l.uarm, l.farm, l.hand, hand, Vec3::new(l.side, -0.4, -0.5));
        set_fingers(&mut pose, l, 0.85, 0.7);
        set_leg(&mut pose, l, 0.25 + 0.06 * (c.t * 1.7 + l.side).sin(), 0.05, 0.35, 0.45);
    }
    pose
}

// ------------------------------------------------------------ water

/// Lying on the board, chest up, paddling.
pub fn paddle(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let ph = c.phase;
    let v = c.a.speed;
    let mv = smooth(v / 1.0);
    pose.rot[HIPS] = rx(FRAC_PI_2 - 0.04);
    // chest lifted just off the deck, eyes up the line of the wave
    set_spine(&mut pose, -0.22, 0.0, 0.0);
    pose.rot[NECK] = rx(-0.45);
    pose.rot[HEAD] = rx(-0.30);
    for l in [LEFT, RIGHT] {
        let u = (ph + if l.side > 0.0 { 0.0 } else { 0.5 }).rem_euclid(1.0);
        let swing = PI * 0.85 - u * PI * 1.2;
        let arm_swing = swing * mv + (1.0 - mv) * 0.6;
        set_arm(&mut pose, l, arm_swing, 0.35 + 0.2 * (u > 0.55) as u8 as f32 * mv, 0.5, 0.25 + 0.6 * ((u - 0.55) / 0.45 * PI).sin().max(0.0) * mv);
        set_fingers(&mut pose, l, 0.1, 0.05);
        // legs lie along the board, shins lifting a touch in rhythm
        set_leg(&mut pose, l, -0.02, 0.04, 0.12 + 0.08 * (c.t * 2.0 + l.side).sin().max(0.0), 0.75);
    }
    pose
}

/// Standing on the board across it, knees bent, carve lean from `lean.x`.
pub fn surf(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let s = sk.scale();
    let carve = c.a.lean.x.clamp(-1.0, 1.0);
    let compress = 0.22 + 0.10 * carve.abs() + 0.03 * (c.t * 2.3).sin();
    // body turned sideways: left foot towards the nose (+Z)
    pose.hips = Vec3::new(0.0, -compress, 0.0);
    pose.rot[HIPS] = ry(-FRAC_PI_2 + 0.25) * rz(carve * 0.0) * rx(0.25 + 0.1 * compress);
    // chest opens towards the nose, leans into the turn
    set_spine(&mut pose, 0.15, 0.55, carve * 0.3);
    pose.rot[NECK] = ry(0.35);
    pose.rot[HEAD] = ry(0.25) * rx(0.05);
    // arms out for balance
    set_arm(&mut pose, LEFT, 0.65 + carve * 0.4, 0.75, 0.0, 0.45);
    set_arm(&mut pose, RIGHT, -0.25 - carve * 0.3, 0.70, 0.2, 0.55);
    set_fingers(&mut pose, LEFT, 0.2, 0.1);
    set_fingers(&mut pose, RIGHT, 0.2, 0.1);
    // feet on the deck along the stringer (board local z), in character space
    // the board runs along +Z of the model, the body faces -X.
    let deck = 0.075;
    let front = Vec3::new(0.0, deck, 0.30 * s);
    let back = Vec3::new(0.0, deck, -0.32 * s);
    let pole_f = Vec3::new(-1.0, 0.0, 0.25);
    place_foot_yawed(sk, &mut pose, LEFT, front, -1.2, pole_f);
    place_foot_yawed(sk, &mut pose, RIGHT, back, -1.45, pole_f);
    pose
}

fn place_foot_yawed(sk: &Skeleton, pose: &mut Pose, l: Limb, sole: Vec3, yaw: f32, pole: Vec3) {
    let ank = sole + Vec3::new(0.0, sk.bind[l.foot].y, 0.0);
    two_bone_ik(sk, pose, l.thigh, l.shin, l.foot, ank, pole);
    let g = Globals::solve(sk, pose);
    pose.rot[l.foot] = (g.rot[l.shin].inverse() * ry(yaw)).normalize();
}

/// Wipeout: tumbling through the whitewater.
pub fn wipeout(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let t = c.a.mode_time;
    let axis = Vec3::new((t * 1.3).sin(), 0.4, (t * 0.9).cos()).normalize();
    pose.rot[HIPS] = Quat::from_axis_angle(axis, t * 4.5) * rx(0.6);
    set_spine(&mut pose, 0.5 * (t * 3.0).sin(), 0.3 * (t * 2.1).cos(), 0.2);
    for l in [LEFT, RIGHT] {
        let k = (t * 6.0 + l.side * 1.7).sin();
        set_arm(&mut pose, l, 1.2 * k, 0.9 + 0.4 * (t * 4.0).cos(), 0.0, 0.6 + 0.4 * k);
        set_leg(&mut pose, l, 0.8 + 0.5 * k, 0.3, 1.0 + 0.5 * k, 0.4);
        set_fingers(&mut pose, l, 0.4, 0.3);
    }
    pose
}

// ------------------------------------------------------------ skateboard

/// Board pose in character space: (deck centre, orientation, rider-frame yaw only).
fn board_local(c: &Ctx) -> Option<(Vec3, Quat, foreplay_gameplay::BoardAnim)> {
    let b = c.a.board?;
    let inv = c.model.inverse();
    let (_, mr, _) = c.model.to_scale_rotation_translation();
    Some((inv.transform_point3(b.pos), (mr.inverse() * b.rot).normalize(), b))
}

/// Riding a skateboard (`AvatarMode::Skate` / `Grind`): our own stance
/// generator. Sideways stance with the left foot over the front bolts
/// (regular), knees loaded by the rig's crouch depth, a push cycle with the
/// back foot, crouch-pop, feet lifting off a flipping deck and re-catching it,
/// manual lean, powerslide lean-back, grind crouch with arms out, and the
/// bail tumble / lie / get-up.
pub fn skate(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let s = sk.scale();
    let Some((bp, bq, b)) = board_local(c) else { return surf(c) };
    if b.bail >= 0.0 {
        return skate_bail(c, b.bail);
    }
    let grind = c.a.mode == AvatarMode::Grind;
    let air = !c.a.grounded;
    let push = if b.push >= 0.0 && !air && !grind { b.push } else { -1.0 };
    let pushing = push >= 0.0;
    let crouch = b.crouch.clamp(0.0, 0.35) + if grind { 0.16 } else { 0.06 } + if air && b.caught { 0.12 } else { 0.0 };
    let manual = (b.trick_id == 7 || b.trick_id == 8) && !air;
    let nose = b.trick_id == 8;
    let carve = c.a.lean.x.clamp(-1.0, 1.0);
    let bal = if grind { b.balance.clamp(-1.0, 1.0) } else { 0.0 };
    // push stroke: body squares up to the nose, front leg bends, back foot sweeps the ground
    let pw = if pushing { smooth((push / 0.12).min((1.0 - push) / 0.15).min(1.0)) } else { 0.0 };
    let hip_yaw = -FRAC_PI_2 + 0.3 + pw * 1.0 + b.slide * 0.6;
    let man_shift = if manual { if nose { 0.09 } else { -0.10 } } else { 0.0 };
    pose.hips = Vec3::new(b.slide * 0.08 * s, -crouch * 0.9 - 0.04 - pw * 0.06 - b.slide * 0.12, man_shift * s);
    // powerslide: sit back against the sliding deck, hips turned with it
    let slide_back = b.slide * 0.55;
    pose.rot[HIPS] = ry(hip_yaw) * rz(bal * 0.25 + carve * 0.12) * rx(0.22 + crouch * 0.6 - slide_back + if manual { if nose { 0.2 } else { -0.18 } } else { 0.0 });
    set_spine(&mut pose, 0.18 + crouch * 0.5 + pw * 0.15 - slide_back * 0.5, (1.0 - pw) * 0.5, bal * 0.35 + carve * 0.2);
    pose.rot[NECK] = ry(0.35 * (1.0 - pw));
    pose.rot[HEAD] = ry(0.25 * (1.0 - pw)) * rx(0.08);
    // arms: relaxed when cruising, out wide on rails / manuals / in the air, swinging when pushing
    let wide = if grind || manual { 1.0 } else if air { 0.7 } else { 0.15 + 0.75 * b.slide };
    let sw = if pushing { (TAU * push).sin() } else { 0.0 };
    set_arm(&mut pose, LEFT, 0.25 + 0.5 * wide - bal * 0.4 + sw * 0.4 * pw, 0.25 + 0.85 * wide + bal * 0.3, 0.0, 0.45 + 0.2 * (1.0 - wide));
    set_arm(&mut pose, RIGHT, -0.1 + 0.2 * wide + bal * 0.4 - sw * 0.4 * pw, 0.25 + 0.8 * wide - bal * 0.3, 0.2, 0.5);
    set_fingers(&mut pose, LEFT, 0.3, 0.2);
    set_fingers(&mut pose, RIGHT, 0.3, 0.2);
    // feet: front over the front bolts, back on the tail bolts (deck frame)
    let deck_top = 0.008;
    let fwd = bq * Vec3::Z;
    let up = bq * Vec3::Y;
    let front_bolt = bp + fwd * (0.19 * s) + up * deck_top;
    let back_bolt = bp - fwd * (0.21 * s) + up * deck_top;
    let pole = Vec3::new(-1.0, 0.0, 0.25);
    let (mut fsole, mut bsole) = (front_bolt, back_bolt);
    if air && !b.caught {
        // board flips under the feet: tuck them up clear of the deck, over the rider frame
        let lift = 0.24;
        fsole = Vec3::new(bp.x, bp.y + lift, bp.z + 0.2 * s);
        bsole = Vec3::new(bp.x, bp.y + lift - 0.03, bp.z - 0.2 * s);
    } else if air {
        // caught: knees pulled up, feet pressed on the deck
        fsole = front_bolt;
        bsole = back_bolt;
    }
    place_foot_yawed(sk, &mut pose, LEFT, fsole, -1.25 + pw * 1.0, pole);
    if pushing {
        // back (right) foot: off the deck, down beside it on the toe side,
        // sweeping back along the ground, then back onto the tail
        let ground_y = bp.y - 0.10;
        let side_x = -0.16 * s;
        let (z, y) = if push < 0.12 {
            let k = smooth(push / 0.12);
            (back_bolt.z * (1.0 - k) + 0.12 * s * k, back_bolt.y * (1.0 - k) + (ground_y + 0.03) * k + (k * PI).sin() * 0.05)
        } else if push < 0.62 {
            let k = (push - 0.12) / 0.5;
            (0.12 * s - k * 0.62 * s, ground_y)
        } else {
            let k = smooth((push - 0.62) / 0.38);
            (-0.5 * s * (1.0 - k) + back_bolt.z * k, ground_y * (1.0 - k) + back_bolt.y * k + (k * PI).sin() * 0.12)
        };
        let x = side_x * (1.0 - smooth((push - 0.75) / 0.25)) + back_bolt.x * smooth((push - 0.75) / 0.25);
        place_foot(sk, &mut pose, RIGHT, Vec3::new(x, y, z), 0.2 * (push < 0.62) as u8 as f32, 0.0);
    } else {
        place_foot_yawed(sk, &mut pose, RIGHT, bsole, -1.5, pole);
    }
    pose
}

/// Bail: thrown down (0..0.55 s), lying (to 1.35 s), getting back up (to 1.9 s).
fn skate_bail(c: &Ctx, t: f32) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let hip_y = sk.bind[HIPS].y;
    let fall = smooth(t / 0.55);
    let up = smooth((t - 1.35) / 0.55);
    let lie = fall * (1.0 - up);
    let roll = (t * 9.0).min(PI * 1.2) * (1.0 - fall * 0.2);
    pose.hips = Vec3::new(0.0, -(hip_y - 0.16) * lie - 0.25 * up * (1.0 - up) * 4.0 * 0.25, 0.0);
    pose.rot[HIPS] = rx(-1.42 * lie) * rz(0.35 * lie * (roll * 0.5).sin());
    set_spine(&mut pose, 0.35 * (1.0 - lie) + 0.2 * lie * (t * 3.0).sin().max(0.0), 0.1, 0.15 * lie);
    for l in [LEFT, RIGHT] {
        let flail = (1.0 - fall) * (t * 14.0 + l.side).sin();
        set_arm(&mut pose, l, 0.6 * lie + 1.0 * flail + 0.5 * up, 0.5 + 0.4 * lie, 0.0, 0.5 + 0.4 * up);
        set_leg(&mut pose, l, 0.25 * lie + 0.9 * up + 0.3 * flail, 0.12, 0.3 * lie + 1.4 * up, 0.2);
        set_fingers(&mut pose, l, 0.4, 0.3);
    }
    pose.rot[HEAD] = rx(0.3 * lie);
    pose
}

// ------------------------------------------------------------ driving

/// Seated at the wheel; the model origin is the seat H-point.
pub fn driving(c: &Ctx) -> Pose {
    let mut pose = Pose::default();
    let sk = c.sk;
    let s = sk.scale();
    pose.hips = Vec3::new(0.0, -sk.bind[HIPS].y, 0.0);
    // where wheel and pedals are, from the hips; cars drawn as one shell get an ordinary cabin
    let (back, wheel_c, wheel_r, tilt, feet) = c.seat.map_or(
        (0.22, Vec3::new(0.0, 0.36, 0.42) * s, 0.185 * s, 0.45, Vec3::new(0.0, -0.42, 0.62) * s),
        |(k, _)| (k.recline + 0.10, k.wheel - k.hip, k.radius, -k.tilt, k.feet - k.hip),
    );
    pose.rot[HIPS] = rx(-back);
    set_spine(&mut pose, 0.12 + c.a.lean.y * 0.2, 0.0, -c.a.lean.x * 0.15);
    // the head stays level however far the seat leans
    pose.rot[HEAD] = rx(back - 0.17) * ry(c.steer * 0.25);
    // hands at ten-to-two, rotated with the steering wheel
    let tilt = rx(-tilt);
    let ang = -c.steer * 0.9;
    for l in [LEFT, RIGHT] {
        let a0 = c.seat.map_or(l.side * 0.95 + ang, |(k, _)| k.held_at(l.side));
        let local = Vec3::new(a0.sin() * wheel_r * l.side.signum() * l.side, a0.cos() * wheel_r, 0.0);
        let hand = wheel_c + tilt * local;
        two_bone_ik(sk, &mut pose, l.uarm, l.farm, l.hand, hand - Vec3::new(0.0, 0.0, 0.03), Vec3::new(l.side * 0.8, -1.0, -0.3));
        set_fingers(&mut pose, l, 0.8, 0.6);
        set_wrist(&mut pose, l, 0.2, 0.2 * l.side);
        // feet on the pedals
        let foot = feet + Vec3::X * (l.side * if c.seat.is_some() { 0.10 } else { 0.17 * s });
        two_bone_ik(sk, &mut pose, l.thigh, l.shin, l.foot, foot, Vec3::new(l.side * 0.2, 1.0, 0.6));
        pose.rot[l.foot] = rx(-0.3);
    }
    pose
}

// ------------------------------------------------------------ upper-body layers

/// Weapon handling / melee layered over the base pose.
pub fn upper_layer(c: &Ctx, base: &mut Pose) {
    let sk = c.sk;
    let s = sk.scale();
    let act = c.a.action;
    let id = c.a.action_id;
    let aim = c.a.aim_pitch.clamp(-1.2, 1.2);
    let armed = matches!(c.held, Held::Rifle | Held::Pistol);
    if (armed && !matches!(id, 1 | 2 | 3 | 6)) || (id == 4 || id == 5) {
        // shouldered weapon: spine carries part of the aim, IK hands to the grip points
        let g0 = Globals::solve(sk, base);
        let chest = g0.pos[CHEST];
        let pitch = -aim;
        base.rot[CHEST] = rx(pitch * 0.35) * base.rot[CHEST];
        base.rot[NECK] = rx(pitch * 0.25) * base.rot[NECK];
        let g = Globals::solve(sk, base);
        let yaw_q = Quat::from_rotation_y(0.0);
        let aim_q = yaw_q * rx(pitch);
        let shoulder = chest + Vec3::new(-0.10 * s, 0.13 * s, 0.0);
        let recoil = if id == 4 && act >= 0.0 { (1.0 - act).powi(3) * 0.05 } else { 0.0 };
        let (grip, fore) = match c.held {
            Held::Pistol => (Vec3::new(0.02, -0.04, 0.42), Vec3::new(0.05, -0.06, 0.40)),
            // The butt in the pocket of the shoulder.
            _ => (Vec3::new(-0.05, -0.05, 0.24), Vec3::new(0.04, -0.03, 0.50)),
        };
        let grip_w = shoulder + aim_q * (grip * s - Vec3::Z * recoil);
        let mut fore_w = shoulder + aim_q * (fore * s - Vec3::Z * recoil);
        if id == 5 && act >= 0.0 {
            // reload: support hand to the magazine, then to the hip pouch and back
            let mag = shoulder + aim_q * Vec3::new(0.0, -0.16, 0.22) * s;
            let pouch = g.pos[HIPS] + Vec3::new(0.12, 0.05, 0.12) * s;
            let k = if act < 0.25 {
                fore_w.lerp(mag, smooth(act / 0.25))
            } else if act < 0.55 {
                mag.lerp(pouch, smooth((act - 0.25) / 0.3))
            } else if act < 0.8 {
                pouch.lerp(mag, smooth((act - 0.55) / 0.25))
            } else {
                mag.lerp(fore_w, smooth((act - 0.8) / 0.2))
            };
            fore_w = k;
        }
        two_bone_ik(sk, base, R_UARM, R_FARM, R_HAND, grip_w, Vec3::new(-0.7, -0.8, -0.2));
        two_bone_ik(sk, base, L_UARM, L_FARM, L_HAND, fore_w, Vec3::new(0.6, -1.0, -0.2));
        set_fingers(base, RIGHT, 0.75, 0.55);
        set_fingers(base, LEFT, 0.6, 0.4);
        let gg = Globals::solve(sk, base);
        // wrists follow the aim
        for (h, fa) in [(R_HAND, R_FARM), (L_HAND, L_FARM)] {
            let want = aim_q * Quat::from_rotation_arc(Vec3::Z, Vec3::NEG_Y) * Quat::IDENTITY;
            let _ = want;
            let _ = (h, fa, gg.rot[fa]);
        }
        return;
    }
    if act < 0.0 {
        return;
    }
    match id {
        1 => {
            // light: right straight / machete slash
            let wind = smooth(act / 0.25);
            let strike = smooth((act - 0.25) / 0.2);
            let rec = smooth((act - 0.55) / 0.45);
            let k = wind * (1.0 - strike) + 0.0;
            let e = strike * (1.0 - rec);
            set_spine(base, 0.1 * e, 0.45 * k - 0.6 * e, 0.0);
            set_arm(base, RIGHT, 0.4 * k + 1.5 * e, 0.45 * k + 0.2, -0.3, 1.9 * k + 0.15 * e + 0.4 * (1.0 - k - e));
            set_arm(base, LEFT, 0.7, 0.3, 0.0, 1.8);
            set_fingers(base, RIGHT, 0.95, 0.9);
            set_fingers(base, LEFT, 0.9, 0.8);
        }
        2 => {
            // heavy: two-handed overhead smash
            let up = smooth(act / 0.4);
            let down = smooth((act - 0.4) / 0.15);
            let rec = smooth((act - 0.65) / 0.35);
            let raise = up * (1.0 - down);
            let hit = down * (1.0 - rec);
            set_spine(base, -0.35 * raise + 0.55 * hit, 0.0, 0.0);
            base.hips.y -= 0.12 * hit;
            for l in [LEFT, RIGHT] {
                set_arm(base, l, 2.7 * raise + 0.9 * hit + 0.1, 0.15, 0.0, 1.2 * raise + 0.2 * hit + 0.4 * (1.0 - raise - hit));
                set_fingers(base, l, 0.95, 0.9);
            }
        }
        6 => {
            // landing roll: tuck, over the shoulder and hip, up onto the feet
            // running (the hips carry one full turn about the side axis)
            let r = smooth(act);
            let tuck = (act * PI).sin();
            base.rot[HIPS] = rx(r * TAU) * base.rot[HIPS];
            base.hips.y -= 0.6 * tuck;
            set_spine(base, 0.9 * tuck, 0.0, 0.25 * tuck);
            for l in [LEFT, RIGHT] {
                set_leg(base, l, 1.8 * tuck, 0.08, 2.2 * tuck, 0.3);
                set_arm(base, l, 1.2 * tuck, 0.45, 0.0, 1.5 * tuck);
            }
        }
        3 => {
            // dodge roll sideways
            let r = smooth(act);
            let tuck = (act * PI).sin();
            base.rot[HIPS] = rz(-r * TAU) * base.rot[HIPS];
            base.hips.y -= 0.55 * tuck;
            set_spine(base, 0.7 * tuck, 0.0, 0.0);
            for l in [LEFT, RIGHT] {
                set_leg(base, l, 1.6 * tuck, 0.1, 2.0 * tuck, 0.3);
                set_arm(base, l, 1.0 * tuck, 0.3, 0.0, 1.8 * tuck);
            }
        }
        _ => {}
    }
}

/// Talk gestures + jaw: phrases of open-palm gestures with beats on the
/// stressed syllables, alternating hands, head nods and a little chest turn.
pub fn talk_layer(c: &Ctx, pose: &mut Pose) {
    if c.talk <= 0.0 {
        return;
    }
    let t = c.t;
    let k = c.talk;
    let syll = ((t * 11.0).sin() * 0.5 + 0.5) * ((t * 3.7).sin() * 0.5 + 0.5);
    pose.rot[JAW] = rx(0.16 * syll * k);
    // a gesture phrase every ~2.4 s: which hands and how big
    let slot = 2.4;
    let n = (t / slot).floor();
    let u = t / slot - n;
    let h = |x: f32| super::idle::hash(n * 1.7 + x);
    let env = smooth(u / 0.25) * smooth((1.0 - u) / 0.3);
    let size = 0.5 + 0.5 * h(1.0);
    let both = h(2.0) < 0.35;
    let lead_right = h(3.0) < 0.6;
    let beat = (t * 5.2).sin().max(0.0).powi(3);
    for l in [LEFT, RIGHT] {
        let lead = (l.side < 0.0) == lead_right;
        let g = if lead || both { env * size * k } else { env * 0.25 * k };
        if g <= 1e-3 {
            continue;
        }
        // forearm up, palm turning up and out, beats on the wrist
        let elbow = 0.35 + 1.05 * g + 0.12 * beat * g;
        let swing = 0.12 + 0.45 * g;
        let abd = 0.12 + 0.18 * g;
        let mut p = *pose;
        set_arm(&mut p, l, swing, abd, -0.55 * g, elbow);
        set_wrist(&mut p, l, -0.25 * g + 0.15 * beat * g, 0.15 * g);
        set_fingers(&mut p, l, 0.18, 0.15);
        let w = smooth(g / 0.35);
        for j in [l.uarm, l.farm, l.hand, l.f1, l.f2, l.thumb] {
            pose.rot[j] = slerp_short(pose.rot[j], p.rot[j], w);
        }
    }
    let turn = if lead_right { -0.06 } else { 0.06 } * env * k;
    pose.rot[CHEST] = ry(turn) * pose.rot[CHEST];
    pose.rot[HEAD] = rx(0.06 * (t * 2.1).sin() * k + 0.04 * beat * k) * ry(0.08 * (t * 0.9).sin() * k - turn) * pose.rot[HEAD];
}

/// Head (and neck) turn towards a world point.
pub fn look_layer(c: &Ctx, pose: &mut Pose) {
    let Some(target) = c.look_at else { return };
    let g = Globals::solve(c.sk, pose);
    let inv = c.model.inverse();
    let local = inv.transform_point3(target);
    let head = g.pos[HEAD] + Vec3::new(0.0, 0.1, 0.0);
    let d = local - head;
    // in the chest frame
    let dl = g.rot[CHEST].inverse() * d;
    let yaw = dl.x.atan2(dl.z).clamp(-1.2, 1.2);
    let pitch = (-dl.y).atan2(Vec2::new(dl.x, dl.z).length()).clamp(-0.6, 0.7);
    if dl.z < -0.2 && yaw.abs() > 1.15 {
        return;
    }
    pose.rot[NECK] = ry(yaw * 0.4) * rx(pitch * 0.4);
    pose.rot[HEAD] = ry(yaw * 0.6) * rx(pitch * 0.6);
}

/// Landing dip after touchdown.
pub fn land_layer(c: &Ctx, pose: &mut Pose) {
    if c.since_land > 0.5 {
        return;
    }
    let k = c.since_land / 0.5;
    let dip = (k * PI).sin() * (1.0 - k) * 2.0 * c.land_impact;
    pose.hips.y -= 0.16 * dip;
    pose.rot[SPINE1] = rx(0.25 * dip) * pose.rot[SPINE1];
}

/// Dispatch one mode.
pub fn mode_pose(c: &Ctx, mode: AvatarMode) -> Pose {
    match mode {
        AvatarMode::Walk | AvatarMode::Sprint => locomotion(c, 0.0),
        AvatarMode::Crouch => locomotion(c, 1.0),
        AvatarMode::Slide => slide(c),
        AvatarMode::Air | AvatarMode::Jetpack => air(c),
        AvatarMode::Climb => climb(c),
        AvatarMode::Wingsuit => wingsuit(c),
        AvatarMode::Parachute => parachute(c),
        // `swimming` does these.
        AvatarMode::Swim | AvatarMode::Dive => Pose::default(),
        AvatarMode::Paddle => paddle(c),
        AvatarMode::Surf => surf(c),
        AvatarMode::Wipeout => wipeout(c),
        AvatarMode::Driving => driving(c),
        AvatarMode::Skate | AvatarMode::Grind => skate(c),
        AvatarMode::Roll => roll(c),
        AvatarMode::WallRun => wallrun(c),
    }
}

/// Blend durations between modes (s).
pub fn blend_time(from: AvatarMode, to: AvatarMode) -> f32 {
    use AvatarMode::*;
    match (from, to) {
        (_, Wipeout) => 0.12,
        (Skate, Grind) | (Grind, Skate) => 0.1,
        (Walk | Sprint | Crouch, Skate) | (Skate, Walk | Sprint | Crouch) => 0.3,
        (Air, Walk | Sprint | Crouch) => 0.12,
        (Walk | Sprint | Crouch, Air) => 0.18,
        (Driving, _) | (_, Driving) => 0.35,
        (Swim, Dive) | (Dive, Swim) => 0.45,
        (Air, Wingsuit) | (Wingsuit, Parachute) => 0.4,
        _ => 0.25,
    }
}

/// Stateful animator: phase tracking, cross-fades and timers.
#[derive(Debug)]
pub struct Animator {
    pub walk: Gait,
    phase: f32,
    last_sim_phase: f32,
    last_t: f32,
    mode: AvatarMode,
    from: Pose,
    blend_dur: f32,
    blend_t: f32,
    pub last: Pose,
    since_land: f32,
    land_impact: f32,
    min_vy: f32,
    speed_s: f32,
    lean_s: Vec2,
    pub held: Held,
    pub steer: f32,
    pub seat: Option<(Cockpit, Quat)>,
    pub talk: f32,
    pub look_at: Option<Vec3>,
    /// Which way the player looks (the camera's heading), when there is one.
    pub gaze: Option<Vec3>,
    /// How much something inside has their mind (0..1), and how tired they are.
    pub elsewhere: f32,
    /// What they feel, for how they carry themselves (`foreplay_motion::mood`).
    pub feels: [f32; 7],
    pub tired: f32,
    /// Standing idle (stance, breathing, weight shift, glances, fidgets).
    pub idle: super::idle::IdleStyle,
    /// Learned walking and running (plugin `learned-motion`), once built.
    pub learned: Option<super::learned::Learned>,
    /// Hand to hand (plugin `combat`), and what the fight wants now.
    pub fight: Option<super::fight::Fight>,
    pub cue: Option<crate::play::combat::fight::Cue>,
    /// Torso giving to a hit: back and sideways, radians.
    pub flinch: Vec2,
    /// The imported body plants its own feet: leave them on a flat floor.
    pub flat_feet: bool,
    /// The learned motion drove the last frame.
    pub learned_on: bool,
    /// The jump under way and the last landing, with the learned motion.
    jump: super::jump::Jump,
    landing: Option<super::jump::Landing>,
    started: bool,
    /// Strokes, made when first needed.
    pub swimming: Option<super::swimming::Swimming>,
}

impl Animator {
    pub fn new(walk: Gait) -> Self {
        Self {
            walk,
            phase: 0.0,
            last_sim_phase: -1.0,
            last_t: 0.0,
            mode: AvatarMode::Walk,
            from: Pose::default(),
            blend_dur: 0.25,
            blend_t: 1.0,
            last: Pose::default(),
            since_land: 10.0,
            land_impact: 0.0,
            min_vy: 0.0,
            gaze: None,
            elsewhere: 0.0,
            feels: [0.0; 7],
            tired: 0.0,
            speed_s: 0.0,
            lean_s: Vec2::ZERO,
            held: Held::None,
            steer: 0.0,
            seat: None,
            talk: 0.0,
            look_at: None,
            idle: super::idle::IdleStyle::HERO,
            learned: None,
            fight: None,
            cue: None,
            flinch: Vec2::ZERO,
            flat_feet: false,
            learned_on: false,
            jump: Default::default(),
            landing: None,
            started: false,
            swimming: None,
        }
    }

    /// Model matrix for a state (character space -> world), including the
    /// per-mode body placement (water line, board, seat).
    pub fn model_for(&self, a: &AnimState, world: &dyn WorldQuery, t: f32) -> Mat4 {
        let base = Mat4::from_translation(a.pos) * Mat4::from_quat(Quat::from_rotation_y(a.yaw));
        match a.mode {
            AvatarMode::Swim | AvatarMode::Paddle => {
                let wl = world.water(a.pos.x, a.pos.z, t).map(|w| w.height).unwrap_or(a.pos.y);
                let drop = if a.mode == AvatarMode::Swim { -super::swimming::FEET_UNDER } else { -0.86 };
                Mat4::from_translation(Vec3::new(a.pos.x, wl + drop, a.pos.z)) * Mat4::from_quat(Quat::from_rotation_y(a.yaw))
            }
            AvatarMode::Surf => base * Mat4::from_quat(rz(-a.lean.x * 0.45) * rx(a.lean.y * 0.2)),
            AvatarMode::Driving => base * Mat4::from_quat(self.seat.map_or_else(|| rz(-a.lean.x * 0.08), |(_, lean)| lean)),
            _ => base,
        }
    }

    /// How well they mind their feet: worse in a talk, looking elsewhere, on
    /// the run, or with much on their mind; never in a fight.
    pub(super) fn wits(&self, a: &AnimState) -> foreplay_motion::reflex::Wits {
        let tired = self.tired.clamp(0.0, 1.0);
        if self.cue.is_some() {
            return foreplay_motion::reflex::Wits { attention: 1.0, tired };
        }
        let way = a.velocity.with_y(0.0).normalize_or_zero();
        let aside = [self.look_at.map(|p| p - a.pos), self.gaze]
            .into_iter()
            .flatten()
            .map(|to| smooth((0.8 - to.with_y(0.0).normalize_or_zero().dot(way)) / 0.8))
            .fold(0.0, f32::max);
        // GUESS: nobody has measured these; talking and looking away each cost
        // about a third.
        let share = [0.35 * self.talk, 0.35 * aside, 0.10 * smooth((a.speed - 2.5) / 3.0), 0.6 * self.elsewhere];
        let attention = share.iter().map(|s| 1.0 - s.clamp(0.0, 1.0)).product();
        foreplay_motion::reflex::Wits { attention, tired }
    }

    /// Evaluate the pose for this frame.
    pub fn evaluate(&mut self, sk: &Skeleton, a: &AnimState, world: &dyn WorldQuery, t: f32) -> (Pose, Mat4) {
        let dt = if self.started { (t - self.last_t).clamp(0.0, 0.1) } else { 1.0 / 60.0 };
        self.last_t = t;
        // ---- gait phase: follow the simulation when it drives one
        let sim_driven = self.started && (a.gait_phase - self.last_sim_phase).abs() > 1e-6;
        self.last_sim_phase = a.gait_phase;
        let v = a.speed.max(0.0);
        let g = Gait::for_speed(&self.walk, v);
        let cad = g.cadence_hz * (0.8 + 0.2 * (v / (g.cadence_hz * g.stride_m).max(0.5)).min(1.6));
        let rate = match a.mode {
            AvatarMode::Paddle => 0.7 + 0.2 * v,
            AvatarMode::Climb => 0.6 * (0.3 + v),
            _ => if v > 0.05 { cad } else { 0.0 },
        };
        if sim_driven && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) {
            self.phase = a.gait_phase.rem_euclid(1.0);
        } else {
            self.phase = (self.phase + rate * dt).rem_euclid(1.0);
        }
        // ---- landing detection
        if a.mode == AvatarMode::Air {
            self.min_vy = self.min_vy.min(a.velocity.y);
        }
        if self.mode == AvatarMode::Air && a.mode != AvatarMode::Air {
            self.since_land = 0.0;
            self.land_impact = smooth((-self.min_vy - 2.0) / 8.0);
            if let Some(l) = self.learned.as_mut() {
                l.lead = Some(self.jump.right_leads as usize);
                self.landing = Some(super::jump::Landing::new(-self.min_vy, v));
            }
            self.min_vy = 0.0;
        } else {
            self.since_land += dt;
        }
        if let Some(l) = self.learned.as_ref().filter(|_| a.mode == AvatarMode::Air) {
            if self.mode != AvatarMode::Air {
                self.jump = super::jump::Jump::start(a, l.stands());
            }
            self.jump.time += dt;
        }
        // ---- smoothing
        let k = 1.0 - (-dt * 10.0).exp();
        self.speed_s += (v - self.speed_s) * k;
        self.lean_s += (a.lean - self.lean_s) * k;
        let mut a2 = *a;
        a2.speed = self.speed_s;
        a2.lean = self.lean_s;
        // ---- mode change -> cross-fade from the last output
        if a.mode != self.mode {
            if self.started {
                self.from = self.last;
                self.blend_dur = blend_time(self.mode, a.mode);
                self.blend_t = 0.0;
            }
            self.mode = a.mode;
        }
        let model = self.model_for(&a2, world, t);
        let c = Ctx {
            sk,
            a: &a2,
            world,
            t,
            dt,
            phase: self.phase,
            walk: self.walk,
            model,
            held: self.held,
            steer: self.steer,
            seat: self.seat,
            talk: self.talk,
            look_at: self.look_at,
            since_land: self.since_land,
            land_impact: self.land_impact,
            idle: self.idle,
        };
        let mut pose = if a.mode == AvatarMode::Air && self.learned.is_some() { self.jump.pose(&c) } else { mode_pose(&c, a.mode) };
        if super::swimming::Swimming::covers(a) {
            if self.swimming.is_none() {
                self.swimming = super::swimming::Swimming::new(sk);
            }
            if let Some(s) = self.swimming.as_mut() {
                pose = s.pose(sk, &a2, dt, &pose);
            }
        } else if let Some(s) = self.swimming.as_mut() {
            s.leave();
        }
        let wits = self.wits(a);
        // Imported bodies plant their own feet: a flat floor for them.
        let ground = |p: Vec3| world.ground_below(p);
        let ground: Option<&dyn Fn(Vec3) -> f32> = if self.flat_feet { None } else { Some(&ground) };
        let learned = self.learned.as_mut().and_then(|l| {
            l.wits = wits;
            l.mood = if self.cue.is_some() { [0.0; 7] } else { self.feels };
            l.pose(sk, a, dt, &pose, ground)
        });
        if learned.is_some() != self.learned_on {
            self.learned_on = learned.is_some();
            // A preloaded gait has no prior pose to blend from. Cross-fading
            // from the bind pose would also undo the first frame's hand IK.
            if self.started && self.blend_t >= 1.0 {
                (self.from, self.blend_dur, self.blend_t) = (self.last, 0.25, 0.0);
            }
        }
        if let Some(p) = learned {
            pose = p;
        }
        if matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch) {
            match self.landing.as_mut().filter(|_| self.learned_on) {
                Some(l) => {
                    l.time += dt;
                    l.apply(sk, &mut pose);
                }
                None => land_layer(&c, &mut pose),
            }
        }
        if self.flinch != Vec2::ZERO {
            let give = Quat::from_rotation_x(-0.6 * self.flinch.x) * Quat::from_rotation_z(0.5 * self.flinch.y);
            for j in [SPINE, CHEST] {
                pose.rot[j] = (Quat::IDENTITY.slerp(give, 0.5) * pose.rot[j]).normalize();
            }
        }
        // ---- hand to hand
        let mut planted = None;
        let fighting = match self.fight.as_mut() {
            Some(f) => {
                let shown = f.apply(sk, a, self.cue.as_ref(), dt, &mut pose);
                if shown.whole {
                    if !self.flat_feet {
                        super::learned::onto_ground(sk, &mut pose, |p| c.ground_local(p));
                    }
                    planted = Some(super::fight::ankles(sk, &pose));
                }
                if let Some(s) = shown.fade {
                    (self.from, self.blend_dur, self.blend_t) = (self.last, s, 0.0);
                }
                f.on()
            }
            None => false,
        };
        if !fighting && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air | AvatarMode::Slide) {
            upper_layer(&c, &mut pose);
        }
        talk_layer(&c, &mut pose);
        if !fighting && !matches!(a.mode, AvatarMode::Wipeout | AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Wingsuit) {
            look_layer(&c, &mut pose);
        }
        if self.blend_t < 1.0 {
            self.blend_t = (self.blend_t + dt / self.blend_dur.max(1e-3)).min(1.0);
            pose = self.from.blend(&pose, smooth(self.blend_t));
            // A fighter's feet stand through the change.
            if let Some(feet) = &planted {
                super::fight::replant(sk, &mut pose, feet, smooth(self.blend_t * 2.5));
            }
        }
        self.started = true;
        self.last = pose;
        (pose, model)
    }

    pub fn mode(&self) -> AvatarMode {
        self.mode
    }

    /// Landing dip 0..1 (knees absorbing a touchdown).
    pub fn landing_dip(&self) -> f32 {
        // With the learned motion the pose has it already.
        if self.since_land > 0.5 || self.learned_on {
            return 0.0;
        }
        let k = self.since_land / 0.5;
        (k * PI).sin() * (1.0 - k) * 2.0 * self.land_impact
    }
}

/// The joint every prop attaches to and its local offset.
pub fn joint_world(sk: &Skeleton, pose: &Pose, model: Mat4, j: usize) -> (Vec3, Quat) {
    let g = Globals::solve(sk, pose);
    let (_, r, _) = model.to_scale_rotation_translation();
    (model.transform_point3(g.pos[j]), r * g.rot[j])
}

#[allow(dead_code)]
fn unused() -> usize {
    rig::NJ
}

#[cfg(test)]
mod startup_tests {
    use super::*;
    use crate::play::hero::StartupHero;
    use crate::settings::Clothes;
    use foreplay_gameplay::testworld::TestWorld;

    #[test]
    fn startup_hero_has_both_hands_ready_before_the_first_blend() {
        let mut player = StartupHero::begin(Clothes::Dark, true).finish(|| Ok(())).unwrap();
        let world = TestWorld::flat();
        let a = AnimState { mode: AvatarMode::Walk, grounded: true, action: -1.0, ..Default::default() };
        let sk = &player.ch.sk;
        let anim = &mut player.anim;
        anim.held = Held::Rifle;
        let (pose, _) = anim.evaluate(sk, &a, &world, 0.0);
        assert!(anim.learned_on);
        assert_eq!(anim.blend_t, 1.0);
        // Both hands must already be ahead of the chest on the weapon.
        let body = Globals::solve(sk, &pose);
        for hand in [L_HAND, R_HAND] {
            assert!(body.pos[hand].z > body.pos[CHEST].z + 0.1 * sk.scale());
        }

        // A later switch really does have a previous pose to blend from.
        anim.learned = None;
        anim.evaluate(sk, &a, &world, 1.0 / 60.0);
        assert!(!anim.learned_on && anim.blend_t > 0.0 && anim.blend_t < 1.0);
    }
}
