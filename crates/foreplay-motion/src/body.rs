// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Puts the motion skeleton's pose on another body, every frame.
//!
//! The motion clips have their own skeleton; a game person has theirs, with
//! other bone lengths, more vertebrae and real feet. [`BodyDriver`] copies
//! how far each source joint turned from its T-pose, places the hips by leg
//! length, and solves each leg so that the ankle stands exactly where the
//! motion's (already locked) foot stands and no sole goes under the floor.
//!
//! This is the live, per-frame path. Whole-clip retargeting with a report
//! lives in Polymour (`foreplay-polyamour::kinefx_retarget`).
//!
//! Both skeletons must rest in a T-pose, face +Z, with +Y up and +X the
//! character's left.

use crate::skeleton::{Globals, Leg, Rig, Skeleton};
use bevy_math::{Quat, Vec3};

/// One bone of the body being driven, at rest.
#[derive(Clone, Debug)]
pub struct BodyBone {
    pub name: String,
    pub parent: Option<usize>,
    /// Joint position at rest, metres, floor at y = 0.
    pub head: Vec3,
    pub tail: Vec3,
}

/// How one body bone follows the source skeleton.
#[derive(Clone, Copy, Debug)]
struct Link {
    /// Source joints and the blend between them (vertebrae sit in between).
    a: usize,
    b: usize,
    t: f32,
    /// Turns the body bone's rest direction onto the source bone's.
    align: Quat,
}

#[derive(Clone, Copy, Debug)]
struct BodyLeg {
    thigh: usize,
    shin: usize,
    foot: usize,
    toes: Option<usize>,
    /// Points on the sole at rest (y = 0): heel, ball, toe tip.
    sole: [Vec3; 3],
}

/// Bone names of the driven body.
pub struct BodyNames<'a> {
    /// (body bone, source joints to blend, blend 0..1).
    pub spine: &'a [(&'a str, &'a str, &'a str, f32)],
    /// (body bone stem, source joint stem, source child stem), per side.
    /// The child gives the source bone's rest direction; empty = keep.
    pub limbs: &'a [(&'a str, &'a str, &'a str)],
    /// Thigh, shin, foot, toes, heel bone: body stems.
    pub leg: [&'a str; 5],
    /// Side suffixes of the body: left, right.
    pub sides: [&'a str; 2],
}

/// Genny's anatomy skeleton (`foreplay-anatomy`), driven by Motifect / SOMA
/// style joint names.
pub const GENNY: BodyNames<'static> = BodyNames {
    spine: &[
        ("sacrum", "Hips", "Hips", 0.0),
        ("lumbar_5", "Hips", "Spine1", 0.4),
        ("lumbar_4", "Hips", "Spine1", 0.8),
        ("lumbar_3", "Spine1", "Spine2", 0.2),
        ("lumbar_2", "Spine1", "Spine2", 0.5),
        ("lumbar_1", "Spine1", "Spine2", 0.8),
        ("thoracic_12", "Spine2", "Chest", 0.2),
        ("thoracic_11", "Spine2", "Chest", 0.4),
        ("thoracic_10", "Spine2", "Chest", 0.7),
        ("thoracic_9", "Chest", "Chest", 0.0),
        ("cervical_7", "Chest", "Neck1", 0.5),
        ("cervical_5", "Neck1", "Neck2", 0.5),
        ("cervical_3", "Neck2", "Head", 0.5),
        ("skull", "Head", "Head", 0.0),
    ],
    limbs: &[
        ("clavicle", "Shoulder", ""),
        ("humerus", "Arm", "ForeArm"),
        ("ulna", "ForeArm", "Hand"),
        ("radius", "ForeArm", "Hand"),
        ("carpal_proximal", "Hand", ""),
        ("femur", "Leg", "Shin"),
        ("tibia", "Shin", "Foot"),
        ("talus", "Foot", ""),
        ("toe_phalanx_proximal_3", "ToeBase", ""),
    ],
    leg: ["femur", "tibia", "talus", "toe_phalanx_proximal_3", "calcaneus"],
    sides: [".L", ".R"],
};

/// A pose for the driven body.
#[derive(Clone, Debug, Default)]
pub struct BodyPose {
    /// Translation of the whole body from rest, metres.
    pub root: Vec3,
    /// Turn of each bone about its rest joint, in rest world axes, on top
    /// of its parent's (Genny's `PoseSpec` convention).
    pub local: Vec<Quat>,
    /// World turn from rest of each bone.
    pub world: Vec<Quat>,
    /// World joint positions.
    pub pos: Vec<Vec3>,
}

impl BodyPose {
    /// `(bone index, unit axis, degrees)` for every bone that turns.
    pub fn turns(&self) -> impl Iterator<Item = (usize, Vec3, f32)> + '_ {
        self.local.iter().enumerate().filter_map(|(i, q)| {
            let q = if q.w < 0.0 { -*q } else { *q };
            let (axis, angle) = q.to_axis_angle();
            (angle > 1e-5).then_some((i, axis, angle.to_degrees()))
        })
    }
}

/// Drives one body from the motion skeleton.
pub struct BodyDriver {
    pub bones: Vec<BodyBone>,
    links: Vec<Option<Link>>,
    legs: [BodyLeg; 2],
    src: Rig,
    /// Body leg length / source leg length. Scale the motion database by
    /// this (see [`Skeleton::scaled`]) so strides fit the body.
    pub leg_ratio: f32,
    src_ankle: f32,
    /// Smoothed sole correction per foot, metres.
    sole_fix: [f32; 2],
    /// Heels raised for reach, radians.
    heel_up: [f32; 2],
    hips_drop: f32,
    order: Vec<usize>,
}

/// The foot's turn that raises the heel by `angle` over the ball, which lies
/// at `ball` from the ankle.
pub fn heel_turn(ball: Vec3, angle: f32) -> Quat {
    let ahead = Vec3::new(ball.x, 0.0, ball.z).normalize_or(Vec3::Z);
    Quat::from_axis_angle(Vec3::Y.cross(ahead), angle)
}

/// How far (radians) the heel of a planted foot must come up over the ball for
/// a leg of length `reach` from `hip` to get to it: 0 when it does already or
/// when raising the heel does not help, as for a foot out in front.
pub fn heel_up(hip: Vec3, ankle: Vec3, ball: Vec3, reach: f32) -> f32 {
    const MOST: f32 = 0.7;
    let far = |angle: f32| (ankle + ball - heel_turn(ball, angle) * ball).distance(hip) - reach;
    if far(0.0) <= 0.0 || far(0.05) >= far(0.0) {
        return 0.0;
    }
    if far(MOST) > 0.0 {
        return MOST;
    }
    let (mut low, mut high) = (0.0, MOST);
    for _ in 0..12 {
        let mid = 0.5 * (low + high);
        if far(mid) > 0.0 { low = mid } else { high = mid }
    }
    high
}

impl BodyDriver {
    /// `None` when either skeleton misses a needed joint.
    pub fn new(src: &Skeleton, names: &BodyNames, bones: Vec<BodyBone>) -> Option<Self> {
        let rig = Rig::detect(src)?;
        let find = |n: &str| bones.iter().position(|b| b.name == n);
        let sf = |n: &str| src.find(&[n]);
        let mut links = vec![None; bones.len()];
        for (bone, a, b, t) in names.spine {
            if let (Some(i), Some(a), Some(b)) = (find(bone), sf(a), sf(b)) {
                links[i] = Some(Link { a, b, t: *t, align: Quat::IDENTITY });
            }
        }
        let mut legs = Vec::new();
        for (side, word) in names.sides.iter().zip(["Left", "Right"]) {
            let part = |stem: &str| find(&format!("{stem}{side}"));
            for (stem, joint, child) in names.limbs {
                let (Some(i), Some(j)) = (part(stem), sf(&format!("{word}{joint}"))) else { continue };
                let align = match sf(&format!("{word}{child}")) {
                    Some(c) if !child.is_empty() => {
                        Quat::from_rotation_arc((bones[i].tail - bones[i].head).normalize(), src.offsets[c].normalize())
                    }
                    _ => Quat::IDENTITY,
                };
                links[i] = Some(Link { a: j, b: j, t: 0.0, align });
            }
            let [thigh, shin, foot, toes, heel] = names.leg;
            let (thigh, shin, foot, toes, heel) = (part(thigh)?, part(shin)?, part(foot)?, part(toes), part(heel)?);
            let flat = |p: Vec3| Vec3::new(p.x, 0.0, p.z);
            let ball = toes.map_or(bones[foot].head + Vec3::Z * 0.13, |t| bones[t].head);
            // The shin's line runs knee to ankle joint, wherever its tail is.
            let shin_dir = (bones[foot].head - bones[shin].head).normalize();
            if let (Some(l), Some(c)) = (links[shin].as_mut(), sf(&format!("{word}Foot"))) {
                l.align = Quat::from_rotation_arc(shin_dir, src.offsets[c].normalize());
            }
            legs.push(BodyLeg {
                thigh,
                shin,
                foot,
                toes,
                sole: [flat(bones[heel].tail), flat(ball), flat(ball) + Vec3::Z * 0.04],
            });
        }
        let legs: [BodyLeg; 2] = legs.try_into().ok()?;
        let body_leg = |l: &BodyLeg| (bones[l.shin].head - bones[l.thigh].head).length() + (bones[l.foot].head - bones[l.shin].head).length();
        let src_leg = src.offsets[rig.legs[0].knee].length() + src.offsets[rig.legs[0].ankle].length();
        // Parents first.
        let mut order: Vec<usize> = Vec::with_capacity(bones.len());
        let mut placed = vec![false; bones.len()];
        while order.len() < bones.len() {
            let before = order.len();
            for i in 0..bones.len() {
                if !placed[i] && bones[i].parent.is_none_or(|p| placed[p]) {
                    placed[i] = true;
                    order.push(i);
                }
            }
            if order.len() == before {
                return None;
            }
        }
        Some(Self {
            leg_ratio: body_leg(&legs[0]) / src_leg,
            // Rest ankle height of the source: ankle to toe end, plus skin.
            src_ankle: {
                let l = rig.legs[0];
                let end = src.parents.iter().position(|p| *p == Some(l.toe)).map_or(0.0, |e| src.offsets[e].y);
                -(src.offsets[l.toe].y + end)
            },
            bones,
            links,
            legs,
            src: rig,
            sole_fix: [0.0; 2],
            hips_drop: 0.0,
            heel_up: [0.0; 2],
            order,
        })
    }

    /// The driven body's legs, as bone indices.
    pub fn legs(&self) -> [Leg; 2] {
        self.legs.map(|l| Leg { hip: l.thigh, knee: l.shin, ankle: l.foot, toe: l.toes.unwrap_or(l.foot) })
    }

    fn fk(&self, pose: &mut BodyPose) {
        for &i in &self.order {
            let b = &self.bones[i];
            pose.pos[i] = match b.parent {
                Some(p) => pose.pos[p] + pose.world[p] * (b.head - self.bones[p].head),
                None => pose.root + b.head,
            };
        }
    }

    /// Follow the source pose `g`. `floor` is the source's floor height,
    /// `contact` which feet stand, `dt` the frame time.
    pub fn drive(&mut self, g: &Globals, contact: [bool; 2], floor: f32, dt: f32, pose: &mut BodyPose) {
        let n = self.bones.len();
        pose.local.resize(n, Quat::IDENTITY);
        pose.world.resize(n, Quat::IDENTITY);
        pose.pos.resize(n, Vec3::ZERO);
        for &i in &self.order {
            pose.world[i] = match (self.links[i], self.bones[i].parent) {
                (Some(l), _) => g.rot[l.a].slerp(g.rot[l.b], l.t) * l.align,
                (None, Some(p)) => pose.world[p],
                // An unlinked root turns with the hips.
                (None, None) => g.rot[self.src.hips],
            };
        }
        // Hips: the middle of the hip joints, height by leg length.
        let mid = (g.pos[self.src.legs[0].hip] + g.pos[self.src.legs[1].hip]) * 0.5;
        let ankle_rest = self.bones[self.legs[0].foot].head.y;
        let want = Vec3::new(mid.x, ankle_rest + (mid.y - floor - self.src_ankle) * self.leg_ratio.min(1.0) , mid.z);
        pose.root = Vec3::ZERO;
        self.fk(pose);
        let have = (pose.pos[self.legs[0].thigh] + pose.pos[self.legs[1].thigh]) * 0.5;
        pose.root = want - have;
        self.fk(pose);

        // Where each ankle must be, with the sole on or above the floor.
        let mut targets = [Vec3::ZERO; 2];
        let blend = 1.0 - (-dt * std::f32::consts::LN_2 / 0.03).exp();
        for k in 0..2 {
            let (leg, src) = (self.legs[k], self.src.legs[k]);
            let a = g.pos[src.ankle];
            let mut t = Vec3::new(a.x, ankle_rest + (a.y - floor - self.src_ankle), a.z);
            let foot = self.bones[leg.foot].head;
            let (qf, qt) = (pose.world[leg.foot], leg.toes.map_or(pose.world[leg.foot], |i| pose.world[i]));
            let ball = qf * (leg.sole[1] - foot);
            let low = [qf * (leg.sole[0] - foot), ball, ball + qt * (leg.sole[2] - leg.sole[1])].iter().map(|p| t.y + p.y).fold(f32::INFINITY, f32::min);
            let goal = if contact[k] { -low } else { (-low).max(0.0) };
            self.sole_fix[k] += (goal - self.sole_fix[k]) * blend;
            // Never under the floor, even while the correction is easing.
            t.y += self.sole_fix[k].max(-low);
            targets[k] = t;
        }
        // A standing foot left behind out of reach comes up on its ball.
        for k in 0..2 {
            let leg = self.legs[k];
            let (l1, l2) = self.lengths(leg);
            let ball = pose.world[leg.foot] * (leg.sole[1] - self.bones[leg.foot].head);
            let heel_up = if contact[k] { heel_up(pose.pos[leg.thigh], targets[k], ball, (l1 + l2) * 0.985) } else { 0.0 };
            self.heel_up[k] = heel_up.max(self.heel_up[k] * (1.0 - blend));
            let turn = heel_turn(ball, self.heel_up[k]);
            targets[k] += ball - turn * ball;
            pose.world[leg.foot] = (turn * pose.world[leg.foot]).normalize();
        }
        // Lower the hips when a standing leg still cannot reach.
        let mut drop: f32 = 0.0;
        for k in 0..2 {
            let leg = self.legs[k];
            let (l1, l2) = self.lengths(leg);
            let reach = (l1 + l2) * 0.998;
            let d = targets[k] - pose.pos[leg.thigh];
            let flat = Vec3::new(d.x, 0.0, d.z).length();
            if contact[k] && d.length() > reach && flat < reach {
                drop = drop.max(-d.y - (reach * reach - flat * flat).sqrt());
            }
        }
        self.hips_drop += (drop.min(0.15) - self.hips_drop) * blend;
        pose.root.y -= self.hips_drop;
        self.fk(pose);
        for k in 0..2 {
            self.solve_leg(self.legs[k], targets[k], pose);
        }
        self.fk(pose);
        for &i in &self.order {
            pose.local[i] = match self.bones[i].parent {
                Some(p) => (pose.world[p].inverse() * pose.world[i]).normalize(),
                None => pose.world[i],
            };
        }
    }

    fn lengths(&self, l: BodyLeg) -> (f32, f32) {
        let (h, k, a) = (self.bones[l.thigh].head, self.bones[l.shin].head, self.bones[l.foot].head);
        ((k - h).length(), (a - k).length())
    }

    /// Thigh and shin reach `target`; the knee keeps bending the way the
    /// motion bends it.
    fn solve_leg(&self, l: BodyLeg, target: Vec3, pose: &mut BodyPose) {
        let (l1, l2) = self.lengths(l);
        let hip = pose.pos[l.thigh];
        let d = target - hip;
        let dist = d.length().clamp((l1 - l2).abs() + 1e-3, (l1 + l2) * 0.9995);
        let dir = d.normalize_or(Vec3::NEG_Y);
        // Knee side: where the motion's knee is, plus the thigh's own front
        // so that a straight leg still has a side.
        let thigh_now = pose.world[l.thigh] * (self.bones[l.shin].head - self.bones[l.thigh].head);
        let front = pose.world[l.thigh] * Vec3::Z;
        let side = |v: Vec3| v - dir * v.dot(dir);
        let pole = (side(thigh_now) + side(front) * (0.25 * l1)).normalize_or(side(Vec3::Z).normalize_or(Vec3::X));
        let along = (l1 * l1 - l2 * l2 + dist * dist) / (2.0 * dist);
        let out = (l1 * l1 - along * along).max(0.0).sqrt();
        let knee = hip + dir * along + pole * out;
        let ankle = hip + dir * dist;
        let shin_now = pose.world[l.shin] * (self.bones[l.foot].head - self.bones[l.shin].head);
        let turn = |from: Vec3, to: Vec3| Quat::from_rotation_arc(from.normalize(), to.normalize());
        let (old_thigh, old_shin) = (pose.world[l.thigh], pose.world[l.shin]);
        pose.world[l.thigh] = (turn(thigh_now, knee - hip) * old_thigh).normalize();
        pose.world[l.shin] = (turn(shin_now, ankle - knee) * old_shin).normalize();
        // Unlinked bones hanging off the leg (kneecap, small foot bones) turn
        // with their parent.
        for &i in &self.order {
            if self.links[i].is_none() {
                if let Some(p) = self.bones[i].parent {
                    pose.world[i] = pose.world[p];
                }
            }
        }
    }
}
