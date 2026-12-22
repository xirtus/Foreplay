//! Standing idles for the 30-joint rig: the "doing nothing" that makes a
//! character read as alive.
//!
//! Every idle is a layered procedural clip, evaluated in closed form from the
//! clock (no state), so it loops seamlessly and stays deterministic:
//! - a stance (feet width, toe-out, arm carriage: relaxed, confident, hands
//!   on hips, arms crossed, hands behind the back, contrapposto);
//! - breathing (chest, clavicles, arms) and a low sway of the pelvis;
//! - weight shift between the feet: the pelvis moves over the support foot,
//!   the free hip drops, the free heel peels up and the spine counters so the
//!   head stays level (the gait crafter's hip-sway / counter-twist knobs,
//!   `GaitStyleKnobs` in foreplay-core's `locomotion_crafter`, at zero speed);
//! - an occasional look-around (neck + head + a little chest), scheduled per
//!   character from a hash of the clock so neighbours never glance in sync;
//! - occasional fidgets: shoulder roll, neck stretch, scratching the head,
//!   checking the wrist, shaking out the hands, rubbing the hands.
//!
//! Feet are planted on the ground with the rig's two-bone IK; on imported
//! bodies `motion::Grounding` re-plants them on the model's real soles.

use super::anim::{place_foot, set_arm, set_fingers, set_spine, set_wrist, smooth, Ctx, Limb, LEFT, RIGHT};
use super::rig::*;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// Arm carriage / overall attitude of a standing character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    /// Arms hanging loose.
    Relaxed,
    /// Chest up, arms a little away from the body, wider feet (the hero).
    Confident,
    HandsOnHips,
    ArmsCrossed,
    HandsBehind,
    /// Weight held on one leg, one hand on the hip.
    Contrapposto,
}

/// Knobs of one character's idle.
#[derive(Clone, Copy, Debug)]
pub struct IdleStyle {
    pub stance: Stance,
    /// De-synchronises the cycles between characters (any value).
    pub seed: f32,
    /// Extra half stance width (m).
    pub width: f32,
    /// Weight-shift amplitude 0..1.
    pub shift: f32,
    /// Seconds for a full left-right-left weight shift.
    pub shift_period: f32,
    pub breath_period: f32,
    /// 0..1: how often and how far the head glances around.
    pub look_around: f32,
    /// 0..1: how often fidgets play.
    pub fidget: f32,
}

impl IdleStyle {
    /// Andreas: planted, chest up, rolls his shoulders and looks around.
    pub const HERO: IdleStyle = IdleStyle { stance: Stance::Confident, seed: 0.37, width: 0.035, shift: 0.8, shift_period: 9.5, breath_period: 4.4, look_around: 0.7, fidget: 0.6 };

    /// A townsperson's idle: `stance` plus knobs varied from `seed`.
    pub fn townsfolk(stance: Stance, seed: u32) -> Self {
        let h = |k: u32| hash(seed as f32 * 1.618 + k as f32 * 7.31);
        IdleStyle {
            stance,
            seed: seed as f32 * 3.17 + 0.5,
            width: 0.0 + 0.03 * h(1),
            shift: 0.5 + 0.5 * h(2),
            shift_period: 7.0 + 6.0 * h(3),
            breath_period: 3.6 + 1.2 * h(4),
            look_around: 0.35 + 0.5 * h(5),
            fidget: 0.3 + 0.5 * h(6),
        }
    }

    /// A stance for a seed (variety for characters without a role).
    pub fn varied(seed: u32) -> Self {
        let stances = [Stance::Relaxed, Stance::Contrapposto, Stance::HandsBehind, Stance::ArmsCrossed, Stance::HandsOnHips, Stance::Relaxed];
        Self::townsfolk(stances[(seed as usize * 7 + 3) % stances.len()], seed)
    }
}

impl Default for IdleStyle {
    fn default() -> Self {
        Self::townsfolk(Stance::Relaxed, 1)
    }
}

/// Deterministic hash to 0..1.
pub fn hash(x: f32) -> f32 {
    let s = (x * 12.9898 + 78.233).sin() * 43758.547;
    s - s.floor()
}

/// Ease in over `a`, hold, ease out over `b`, for a window of length `d`.
fn envelope(tau: f32, d: f32, a: f32, b: f32) -> f32 {
    if tau < 0.0 || tau > d {
        return 0.0;
    }
    smooth(tau / a) * smooth((d - tau) / b)
}

/// Weight on the LEFT foot (+1) .. RIGHT foot (-1), dwelling at each side.
pub fn weight_shift(st: &IdleStyle, t: f32) -> f32 {
    let u = t / st.shift_period.max(1.0) + st.seed * 0.13;
    let raw = (TAU * u).sin() + 0.25 * (TAU * 2.3 * u + 1.0).sin();
    let w = smooth(raw * 0.9 * 0.5 + 0.5) * 2.0 - 1.0;
    match st.stance {
        // hold one leg, sway a little around it
        Stance::Contrapposto => -0.8 + 0.2 * w,
        _ => w * st.shift,
    }
}

/// Look-around glance: (yaw, pitch, weight) for the head.
pub fn glance(st: &IdleStyle, t: f32) -> (f32, f32, f32) {
    let slot = 4.5 + 2.5 * hash(st.seed);
    let tt = t + st.seed * 11.0;
    let k = (tt / slot).floor();
    let tau = tt - k * slot;
    if hash(k * 1.31 + st.seed) > st.look_around {
        return (0.0, 0.0, 0.0);
    }
    let d = slot * (0.45 + 0.3 * hash(k * 2.7 + st.seed));
    let start = (slot - d) * hash(k * 5.1 + st.seed);
    let e = envelope(tau - start, d, 0.7, 0.9);
    let side = if hash(k * 3.3 + st.seed) < 0.5 { -1.0 } else { 1.0 };
    let yaw = side * (0.35 + 0.6 * hash(k * 4.9 + st.seed));
    let pitch = (hash(k * 6.1 + st.seed) - 0.6) * 0.3;
    (yaw, pitch, e)
}

/// Fidget kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fidget {
    ShoulderRoll,
    NeckStretch,
    ScratchHead,
    CheckWrist,
    ShakeHands,
    RubHands,
}

/// Current fidget: (kind, local time, duration, envelope).
pub fn fidget(st: &IdleStyle, t: f32) -> Option<(Fidget, f32, f32, f32)> {
    let slot = 9.0 + 5.0 * hash(st.seed * 2.0);
    let tt = t + st.seed * 17.0;
    let k = (tt / slot).floor();
    let tau = tt - k * slot;
    if hash(k * 1.77 + st.seed * 3.0) > st.fidget {
        return None;
    }
    let kinds = [Fidget::ShoulderRoll, Fidget::NeckStretch, Fidget::ScratchHead, Fidget::CheckWrist, Fidget::ShakeHands, Fidget::RubHands];
    let kind = kinds[(hash(k * 2.3 + st.seed) * kinds.len() as f32) as usize % kinds.len()];
    let d = match kind {
        Fidget::ShoulderRoll => 2.0,
        Fidget::NeckStretch => 2.6,
        Fidget::ScratchHead => 2.8,
        Fidget::CheckWrist => 2.4,
        Fidget::ShakeHands => 1.6,
        Fidget::RubHands => 2.4,
    };
    let start = (slot - d - 0.5) * hash(k * 4.4 + st.seed);
    let tau = tau - start;
    let e = envelope(tau, d, 0.45, 0.55);
    (e > 0.0).then_some((kind, tau, d, e))
}

/// Arms of a stance on `pose` (spine and pelvis already set).
fn stance_arms(c: &Ctx, pose: &mut Pose, stance: Stance, breath: f32, w: f32) {
    let sk = c.sk;
    let s = sk.scale();
    let relaxed = |pose: &mut Pose, l: Limb, abd: f32, elbow: f32, curl: f32| {
        set_arm(pose, l, 0.05 + 0.01 * breath, abd + 0.012 * breath, 0.18, elbow);
        set_wrist(pose, l, 0.12, 0.05);
        set_fingers(pose, l, curl, 0.3);
    };
    match stance {
        Stance::Relaxed => {
            for l in [LEFT, RIGHT] {
                relaxed(pose, l, 0.09, 0.24, 0.35);
            }
        }
        Stance::Confident => {
            for l in [LEFT, RIGHT] {
                relaxed(pose, l, 0.17, 0.32, 0.5);
            }
        }
        Stance::HandsOnHips | Stance::Contrapposto => {
            for l in [LEFT, RIGHT] {
                // contrapposto: one hand on the hip of the loaded side, the other loose
                if stance == Stance::Contrapposto && (l.side > 0.0) != (w > 0.0) {
                    relaxed(pose, l, 0.1, 0.3, 0.35);
                    continue;
                }
                let g = Globals::solve(sk, pose);
                let hip = g.pos[HIPS] + g.rot[HIPS] * (Vec3::new(l.side * (sk.prop.hip_half * s + 0.105 * s), 0.075 * s, 0.01 * s));
                two_bone_ik(sk, pose, l.uarm, l.farm, l.hand, hip, Vec3::new(l.side * 1.0, 0.1, -0.7));
                set_wrist(pose, l, -0.35, 0.25);
                set_fingers(pose, l, 0.2, 0.15);
            }
        }
        Stance::ArmsCrossed => {
            let g = Globals::solve(sk, pose);
            let ch = g.pos[CHEST];
            let r = g.rot[CHEST];
            // forearms stacked in front of the ribs, hands at the opposite elbows
            let lh = ch + r * (Vec3::new(-0.115, -0.135, 0.150) * s);
            let rh = ch + r * (Vec3::new(0.110, -0.105, 0.185) * s);
            two_bone_ik(sk, pose, L_UARM, L_FARM, L_HAND, lh, r * Vec3::new(0.7, -0.9, 0.1));
            two_bone_ik(sk, pose, R_UARM, R_FARM, R_HAND, rh, r * Vec3::new(-0.7, -0.9, 0.2));
            for l in [LEFT, RIGHT] {
                set_wrist(pose, l, 0.1, 0.0);
                set_fingers(pose, l, 0.45, 0.4);
            }
        }
        Stance::HandsBehind => {
            let g = Globals::solve(sk, pose);
            for l in [LEFT, RIGHT] {
                let tgt = g.pos[HIPS] + g.rot[HIPS] * (Vec3::new(l.side * 0.035 * s, 0.03 * s, -0.175 * s));
                two_bone_ik(sk, pose, l.uarm, l.farm, l.hand, tgt, Vec3::new(l.side * 0.9, -0.3, -0.5));
                set_wrist(pose, l, 0.2, 0.0);
                set_fingers(pose, l, 0.4, 0.3);
            }
        }
    }
}

/// Copy the arm joints of `from` onto `to`, blended by `k`.
fn blend_arms(to: &mut Pose, from: &Pose, k: f32) {
    if k <= 0.0 {
        return;
    }
    for j in [L_CLAV, L_UARM, L_FARM, L_HAND, L_FING1, L_FING2, L_THUMB, R_CLAV, R_UARM, R_FARM, R_HAND, R_FING1, R_FING2, R_THUMB] {
        to.rot[j] = slerp_short(to.rot[j], from.rot[j], k);
    }
}

/// The standing idle pose of `c.idle` at time `c.t`.
pub fn idle_pose(c: &Ctx) -> Pose {
    let st = c.idle;
    let sk = c.sk;
    let s = sk.scale();
    let t = c.t;
    let mut pose = Pose::default();
    let breath = (TAU * t / st.breath_period.max(2.0) + st.seed).sin();
    let w = weight_shift(&st, t);
    let aw = w.abs();
    // ---- pelvis: over the support foot, free hip drops, a slow sway
    let sway_x = 0.004 * (t * 0.53 + st.seed).sin() + 0.003 * (t * 1.13 + 2.0 * st.seed).sin();
    let sway_z = 0.006 * (t * 0.37 + st.seed * 1.7).sin();
    pose.hips = Vec3::new(0.042 * w * s + sway_x, -0.012 - 0.014 * aw, sway_z);
    let roll = 0.065 * w;
    let confident = st.stance == Stance::Confident;
    pose.rot[HIPS] = Quat::from_rotation_y(0.05 * w) * Quat::from_rotation_z(roll) * Quat::from_rotation_x(0.02 + sway_z * 0.6);
    // ---- spine counters the hip roll, keeps the chest over the feet
    let chest_up = if confident { -0.05 } else { 0.015 };
    set_spine(&mut pose, chest_up - 0.012 * breath, -0.04 * w, -roll * 0.75);
    pose.rot[CHEST] = Quat::from_rotation_x(-0.018 * breath) * pose.rot[CHEST];
    let clav = 0.014 * breath + if confident { 0.03 } else { 0.0 };
    pose.rot[L_CLAV] = Quat::from_rotation_z(clav) * Quat::from_rotation_x(if confident { 0.04 } else { 0.0 });
    pose.rot[R_CLAV] = Quat::from_rotation_z(-clav) * Quat::from_rotation_x(if confident { 0.04 } else { 0.0 });
    // ---- head: level against the roll, glances
    let (gy, gp, ge) = glance(&st, t);
    pose.rot[NECK] = Quat::from_rotation_y(gy * ge * 0.35) * Quat::from_rotation_x(0.01 * breath + gp * ge * 0.4) * Quat::from_rotation_z(-roll * 0.3);
    pose.rot[HEAD] = Quat::from_rotation_y(gy * ge * 0.45) * Quat::from_rotation_x(-chest_up * 0.8 + gp * ge * 0.6) * Quat::from_rotation_z(-roll * 0.2);
    pose.rot[CHEST] = Quat::from_rotation_y(gy * ge * 0.12) * pose.rot[CHEST];
    // ---- arms: stance, uncrossed while talking
    stance_arms(c, &mut pose, st.stance, breath, w);
    if c.talk > 0.05 && st.stance != Stance::Relaxed && st.stance != Stance::Confident {
        let mut loose = pose;
        stance_arms(c, &mut loose, Stance::Relaxed, breath, w);
        blend_arms(&mut pose, &loose, smooth(c.talk / 0.3));
    }
    // ---- fidgets
    if let Some((kind, tau, d, e)) = fidget(&st, t) {
        apply_fidget(c, &mut pose, kind, tau, d, e);
    }
    // ---- feet: planted, toes out, free heel peels with the weight shift
    let mut lowest = 0.0f32;
    let mut targets = [(Vec3::ZERO, 0.0f32, 0.0f32); 2];
    for (k, l) in [LEFT, RIGHT].iter().enumerate() {
        let x = sk.bind[l.foot].x + l.side * (0.012 + st.width) * s;
        let stagger = if confident { l.side * 0.035 } else if st.stance == Stance::Contrapposto { -l.side * 0.05 } else { 0.0 };
        let z = sk.bind[l.foot].z + stagger * s;
        let gy = c.ground_local(Vec3::new(x, 0.0, z));
        lowest = lowest.min(gy);
        // free foot (weight on the other side) rolls onto the ball a little
        let free = (-w * l.side).max(0.0);
        targets[k] = (Vec3::new(x, gy, z), 0.16 * smooth(free) * st.shift.max(0.5), gy);
    }
    let avg = (targets[0].2 + targets[1].2) * 0.5;
    pose.hips.y += lowest.min(avg).min(0.0) * 0.9 + (avg - lowest).min(0.0) * 0.1;
    for (k, l) in [LEFT, RIGHT].iter().enumerate() {
        let (tgt, pitch, _) = targets[k];
        place_foot(sk, &mut pose, *l, tgt, pitch, l.side * 0.13);
    }
    pose
}

fn apply_fidget(c: &Ctx, pose: &mut Pose, kind: Fidget, tau: f32, d: f32, e: f32) {
    let sk = c.sk;
    let s = sk.scale();
    let u = (tau / d).clamp(0.0, 1.0);
    let rx = Quat::from_rotation_x;
    let rz = Quat::from_rotation_z;
    match kind {
        Fidget::ShoulderRoll => {
            // shoulders circle up, back and down (twice)
            let a = TAU * 2.0 * u;
            for (j, side) in [(L_CLAV, 1.0f32), (R_CLAV, -1.0)] {
                pose.rot[j] = rz(side * 0.16 * e * (0.5 - 0.5 * a.cos())) * rx(0.12 * e * a.sin()) * pose.rot[j];
            }
            pose.rot[NECK] = rx(-0.05 * e * (0.5 - 0.5 * a.cos())) * pose.rot[NECK];
        }
        Fidget::NeckStretch => {
            let a = (TAU * u).sin();
            pose.rot[NECK] = rz(0.22 * e * a) * pose.rot[NECK];
            pose.rot[HEAD] = rz(0.18 * e * a) * rx(0.08 * e) * pose.rot[HEAD];
        }
        Fidget::ScratchHead => {
            let mut p = *pose;
            let g = Globals::solve(sk, &p);
            let scratch = 0.012 * (tau * 19.0).sin() * smooth((tau - 0.6) / 0.3);
            let tgt = g.pos[HEAD] + g.rot[HEAD] * (Vec3::new(-0.075 + scratch, 0.13, -0.01) * s);
            two_bone_ik(sk, &mut p, R_UARM, R_FARM, R_HAND, tgt, Vec3::new(-1.0, 0.2, 0.3));
            set_fingers(&mut p, RIGHT, 0.45, 0.2);
            blend_arms_side(pose, &p, RIGHT, e);
            pose.rot[HEAD] = rz(0.08 * e) * rx(0.06 * e) * pose.rot[HEAD];
        }
        Fidget::CheckWrist => {
            let mut p = *pose;
            set_arm(&mut p, LEFT, 0.95, 0.35, -0.9, 1.85);
            set_wrist(&mut p, LEFT, -0.1, 0.0);
            set_fingers(&mut p, LEFT, 0.5, 0.3);
            blend_arms_side(pose, &p, LEFT, e);
            pose.rot[NECK] = Quat::from_rotation_y(0.18 * e) * rx(0.25 * e) * pose.rot[NECK];
            pose.rot[HEAD] = Quat::from_rotation_y(0.15 * e) * rx(0.3 * e) * pose.rot[HEAD];
        }
        Fidget::ShakeHands => {
            let sh = (tau * 17.0).sin();
            for l in [LEFT, RIGHT] {
                let mut p = *pose;
                set_arm(&mut p, l, 0.12, 0.2, 0.2, 0.35 + 0.1 * sh);
                set_wrist(&mut p, l, 0.45 * sh, 0.1);
                set_fingers(&mut p, l, 0.05, 0.05);
                blend_arms_side(pose, &p, l, e);
            }
        }
        Fidget::RubHands => {
            let mut p = *pose;
            let g = Globals::solve(sk, &p);
            let rub = 0.025 * (tau * 9.0).sin();
            let mid = g.pos[HIPS] + Vec3::new(0.0, 0.17 * s, 0.24 * s);
            two_bone_ik(sk, &mut p, L_UARM, L_FARM, L_HAND, mid + Vec3::new(0.03 * s, 0.0, rub), Vec3::new(1.0, -0.6, -0.3));
            two_bone_ik(sk, &mut p, R_UARM, R_FARM, R_HAND, mid + Vec3::new(-0.03 * s, 0.0, -rub), Vec3::new(-1.0, -0.6, -0.3));
            set_fingers(&mut p, LEFT, 0.15, 0.1);
            set_fingers(&mut p, RIGHT, 0.15, 0.1);
            blend_arms(pose, &p, e);
            pose.rot[HEAD] = rx(0.12 * e) * pose.rot[HEAD];
        }
    }
    let _ = PI;
}

fn blend_arms_side(to: &mut Pose, from: &Pose, l: Limb, k: f32) {
    for j in [l.clav, l.uarm, l.farm, l.hand, l.f1, l.f2, l.thumb] {
        to.rot[j] = slerp_short(to.rot[j], from.rot[j], k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_schedules_are_smooth_and_varied() {
        let a = IdleStyle::HERO;
        let b = IdleStyle::townsfolk(Stance::HandsOnHips, 4);
        // continuous: no jumps between 1/60 s samples
        let mut prev = (weight_shift(&a, 0.0), glance(&a, 0.0).2);
        let (mut glances, mut fidgets) = (0, 0);
        let mut differ = 0;
        for f in 1..(60 * 120) {
            let t = f as f32 / 60.0;
            let w = weight_shift(&a, t);
            let g = glance(&a, t);
            assert!((w - prev.0).abs() < 0.03, "weight shift jumps at {t}");
            assert!((g.2 - prev.1).abs() < 0.08, "glance jumps at {t}");
            prev = (w, g.2);
            if g.2 > 0.99 {
                glances += 1;
            }
            if fidget(&a, t).is_some_and(|f| f.3 > 0.99) {
                fidgets += 1;
            }
            if (weight_shift(&b, t) - w).abs() > 0.3 {
                differ += 1;
            }
        }
        assert!(glances > 60 && fidgets > 60, "glances {glances} fidgets {fidgets}");
        assert!(differ > 600, "two characters shift weight in sync");
    }
}
