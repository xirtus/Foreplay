//! Jumps and landings that go with the learned motion: push off the foot that
//! stood last, carry the other knee, reach for the ground just before it
//! comes, then give in the knees with the feet where they landed.

use super::anim::{set_arm, set_fingers, set_leg, set_spine, Ctx, Limb, LEFT, RIGHT};
use super::rig::{self, Globals, Pose, Skeleton};
use bevy_math::{Quat, Vec3};
use foreplay_gameplay::AnimState;

/// Gravity on foot, m/s² (between the avatar's tunings).
const GRAVITY: f32 = 18.0;

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// One time off the ground.
#[derive(Clone, Copy, Debug, Default)]
pub struct Jump {
    /// Seconds in the air.
    pub time: f32,
    /// Left it by jumping, not by walking off an edge.
    pushed: bool,
    /// The right leg swings ahead (the left one pushed off).
    pub right_leads: bool,
    /// 0 = straight up, 1 = a running leap.
    run: f32,
}

/// Leg: hip and knee flexion, ankle. Arm: swing, abduction, elbow.
type Limb3 = [f32; 3];

fn mix(shapes: [(Limb3, f32); 3]) -> Limb3 {
    let mut out = [0.0; 3];
    for (s, w) in shapes {
        for k in 0..3 {
            out[k] += s[k] * w;
        }
    }
    out
}

fn lerp(a: Limb3, b: Limb3, t: f32) -> Limb3 {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

impl Jump {
    /// Off the ground now. `stood` = feet (left, right) that stood last.
    pub fn start(a: &AnimState, stood: [bool; 2]) -> Self {
        let ahead = a.velocity.dot(Vec3::new(a.yaw.sin(), 0.0, a.yaw.cos()));
        Self { time: 0.0, pushed: a.velocity.y > 2.0, right_leads: stood[0] && !stood[1], run: smooth((ahead - 1.0) / 2.5) }
    }

    /// Seconds until the feet meet the ground on the way.
    fn lands_in(c: &Ctx) -> f32 {
        let vy = c.a.velocity.y;
        let to = c.a.pos + Vec3::new(c.a.velocity.x, 0.0, c.a.velocity.z) * 0.15;
        let h = (c.a.pos.y - c.world.ground_below(to + Vec3::Y * 0.5)).max(0.0);
        (vy + (vy * vy + 2.0 * GRAVITY * h).sqrt()) / GRAVITY
    }

    pub fn pose(&self, c: &Ctx) -> Pose {
        let mut pose = Pose::default();
        // Three shapes: pushing off, carried, reaching for the ground.
        let push = if self.pushed { 1.0 - smooth(self.time / 0.22) } else { 0.0 };
        let reach = (1.0 - push) * (1.0 - smooth((Self::lands_in(c) - 0.05) / 0.25));
        let carry = 1.0 - push - reach;
        let w = |p: Limb3, m: Limb3, l: Limb3| mix([(p, push), (m, carry), (l, reach)]);
        // A long fall: the arms circle and the legs tread for balance.
        let fall = smooth((-c.a.velocity.y - 9.0) / 5.0);
        let wave = fall * (c.t * 6.0).sin();
        let run = self.run;

        pose.rot[rig::HIPS] = Quat::from_rotation_x(0.10 * run * (push + carry) + c.a.lean.y * 0.3);
        set_spine(&mut pose, 0.05 * push + 0.16 * carry + 0.14 * reach, 0.0, 0.05 * wave);
        for l in [LEFT, RIGHT] {
            let leads = (l.side < 0.0) == self.right_leads;
            let s = if leads { 1.0 } else { -1.0 };
            let leg = lerp(
                w([-0.02, 0.08, 0.75], [0.52 + 0.10 * s, 0.95 + 0.08 * s, 0.45], [0.28 + 0.06 * s, 0.40, 0.22]),
                if leads { w([1.10, 1.30, 0.25], [0.95, 1.05, 0.30], [0.48, 0.24, -0.12]) } else { w([-0.48, 0.20, 0.75], [-0.28, 0.90, 0.60], [-0.12, 0.95, 0.50]) },
                run,
            );
            set_leg(&mut pose, l, leg[0] + 0.25 * wave * s, 0.06, leg[1] + 0.15 * fall, leg[2]);
            // Running, each arm goes against its leg.
            let arm = lerp(
                w([1.45, 0.25, 0.50], [0.70, 0.45, 0.85], [0.35, 0.55, 0.70]),
                if leads { w([-0.70, 0.25, 1.15], [-0.35, 0.50, 0.90], [0.05, 0.60, 0.80]) } else { w([1.05, 0.20, 1.35], [0.60, 0.45, 1.10], [0.35, 0.50, 0.90]) },
                run,
            );
            set_arm(&mut pose, l, arm[0] + 0.5 * fall * (c.t * 7.0 + l.side).sin(), arm[1] + 0.5 * fall, 0.0, arm[2]);
            set_fingers(&mut pose, l, 0.3, 0.3);
        }
        // Eyes on where it comes down.
        pose.rot[rig::HEAD] = Quat::from_rotation_x(0.18 * reach + 0.12 * fall - 0.08 * push);
        keep_above_ground(c, &mut pose);
        pose
    }
}

/// Bend the legs of feet that would be in the ground.
fn keep_above_ground(c: &Ctx, pose: &mut Pose) {
    let g = Globals::solve(c.sk, pose);
    for l in [LEFT, RIGHT] {
        let under = [l.foot, l.toe].map(|j| c.ground_local(g.pos[j]) + c.sk.bind[j].y - g.pos[j].y);
        let up = under[0].max(under[1]);
        if up > 0.0 {
            move_foot(c.sk, pose, &g, l, g.pos[l.foot] + Vec3::Y * up);
        }
    }
}

/// Put an ankle at `target`, the sole turned as in `g`.
fn move_foot(sk: &Skeleton, pose: &mut Pose, g: &Globals, l: Limb, target: Vec3) {
    let mid = (g.pos[l.thigh] + g.pos[l.foot]) * 0.5;
    let pole = (g.pos[l.shin] - mid).normalize_or(Vec3::Z) + Vec3::Z * 0.2;
    rig::two_bone_ik(sk, pose, l.thigh, l.shin, l.foot, target, pole);
    let now = Globals::solve(sk, pose);
    pose.rot[l.foot] = (now.rot[l.shin].inverse() * g.rot[l.foot]).normalize();
}

/// A landing: how hard, and how long ago.
#[derive(Clone, Copy, Debug)]
pub struct Landing {
    pub time: f32,
    /// How deep the knees give at most, metres.
    depth: f32,
}

impl Landing {
    const DEEPEST_AT: f32 = 0.10;

    /// Down at `fall` m/s, moving on at `speed`.
    pub fn new(fall: f32, speed: f32) -> Self {
        let depth = 0.02 + 0.30 * smooth((fall - 1.0) / 13.0);
        Self { time: 0.0, depth: depth * (1.0 - 0.45 * smooth((speed - 1.0) / 4.0)) }
    }

    /// Down fast, up slowly.
    fn dip(&self) -> f32 {
        // The harder, the longer it takes.
        let x = self.time / (Self::DEEPEST_AT + 0.25 * self.depth);
        self.depth * x * (1.0 - x).exp()
    }

    pub fn apply(&self, sk: &Skeleton, pose: &mut Pose) {
        let dip = self.dip();
        if dip < 0.002 {
            return;
        }
        let g = Globals::solve(sk, pose);
        pose.hips.y -= dip * sk.scale();
        // The seat goes back, the chest forward over the feet.
        pose.hips.z -= 0.25 * dip * sk.scale();
        set_spine(pose, 1.5 * dip, 0.0, 0.0);
        pose.rot[rig::HEAD] = Quat::from_rotation_x(-0.8 * dip) * pose.rot[rig::HEAD];
        for l in [LEFT, RIGHT] {
            pose.rot[l.uarm] = Quat::from_rotation_x(-1.2 * dip) * Quat::from_rotation_z(l.side * 1.6 * dip) * pose.rot[l.uarm];
            move_foot(sk, pose, &g, l, g.pos[l.foot]);
        }
    }
}
