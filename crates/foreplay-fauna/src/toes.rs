//! Toes that bend, spread and hold on, and claws that come out.
//!
//! A paw is one bone in every [`Plan`]. That is enough across a meadow; close by, a
//! walking cat keeps its toes flat on the ground while the heel of its paw comes up,
//! lets them hang as it swings the paw, and spreads them over what it holds. For that
//! [`Plan::with_toes`] gives each paw an inner and an outer half that turn over the
//! middle joint of the toes, and each forepaw the claws that lie hidden in them.
//!
//! The skin is shared out by where it lies, so any shape of paw works.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::plan::{Bone, Plan};
use bevy_math::{Quat, Vec3, vec3};

/// How far along the foot the toes bend, 0 the knuckles and 1 the tips.
const JOINT: f32 = 0.52;

/// How far they stay flat on the ground behind the rising heel of the paw.
/// Then they peel off. A guess: X-rays give the knuckles' whole turn only.
pub(crate) const FLAT: f32 = 0.75;

/// How a paw holds its toes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Toes {
    /// Bent up against the paw, or, below 0, curled under it, in radians.
    pub bend: f32,
    /// How far the outer toes turn away from the middle, in radians.
    pub fan: f32,
    /// How far the claws are out, 0 to 1.
    pub claw: f32,
}

type Joint = (Quat, Vec3);

impl Plan {
    /// The same animal with toes that move, for one that is seen close by. Animals
    /// without paws, and those that walk on their soles, stay as they are.
    #[must_use]
    pub fn with_toes(&self) -> Self {
        let mut out = self.clone();
        let Some(paws) = self.paws.filter(|_| self.first_toe().is_none() && self.legs.iter().all(|l| !l.sole)) else {
            return out;
        };
        // Those of the face are always the last.
        let face = out.bones.split_off(self.first_of_face().unwrap_or(out.bones.len()));
        for (i, leg) in self.legs.iter().enumerate() {
            let (b, paw) = (self.bones[leg.foot], paws[usize::from(i >= 2)]);
            // The joint lies as high as the middle of a toe.
            let low = b.head.lerp(b.tail, JOINT);
            for side in [-1.0, 1.0] {
                let x = Vec3::X * 0.22 * paw.wide * side * b.head.x.signum();
                let head = vec3(low.x, paw.toe, low.z) + x;
                out.bones.push(Bone { parent: Some(leg.foot), head, tail: b.tail + x });
            }
            if self.hides(i) {
                let first = out.bones.len() - 2;
                for k in 0..2 {
                    let toe = out.bones[first + k];
                    out.bones.push(Bone { parent: Some(first + k), ..toe });
                }
            }
        }
        out.bones.extend(face);
        out
    }

    /// Whether this paw has claws that lie hidden: a cat's forepaws. (Those of the hind
    /// paws hardly show when it holds on.)
    fn hides(&self, leg: usize) -> bool {
        leg < 2 && self.sight.is_cat() && self.paws.is_some_and(|p| p[0].claw <= 0.0)
    }

    /// The first bone of its toes, if they move.
    pub(crate) fn first_toe(&self) -> Option<usize> {
        let last = self.legs[3].foot;
        (last + 1..self.bones.len()).find(|&k| self.bones[k].parent == Some(self.legs[0].foot))
    }

    /// The bones of one paw's toes: the inner half, the outer half.
    fn halves(&self, leg: usize) -> Option<[usize; 2]> {
        let first = self.first_toe()?;
        let before: usize = (0..leg).map(|i| if self.hides(i) { 4 } else { 2 }).sum();
        Some([first + before, first + before + 1])
    }

    /// Where the knuckles are when the toes, turned by `turn`, have their tips at `tip`.
    pub(crate) fn knuckle(&self, leg: usize, tip: Vec3, paw: Quat, bend: f32) -> Vec3 {
        let b = self.bones[self.legs[leg].foot];
        let Some([a, _]) = self.halves(leg) else {
            return tip - paw * (b.tail - b.head);
        };
        let joint = self.bones[a].head.with_x(b.head.lerp(b.tail, JOINT).x);
        tip - paw * (Quat::from_rotation_x(-bend) * (b.tail - joint) + joint - b.head)
    }

    /// Puts the toes of one paw where its foot is.
    pub(crate) fn spread(&self, pose: &mut [Joint], leg: usize, toes: &Toes) {
        let (Some(halves), Some(paws)) = (self.halves(leg), self.paws) else { return };
        let foot = self.legs[leg].foot;
        let (turn, at) = pose[foot];
        for (k, id) in halves.into_iter().enumerate() {
            let b = self.bones[id];
            let out = if k == 0 { -1.0 } else { 1.0 } * b.head.x.signum();
            let start = at + turn * (b.head - self.bones[foot].head);
            let turn = turn * Quat::from_rotation_x(-toes.bend) * Quat::from_rotation_y(out * toes.fan);
            pose[id] = (turn, start);
            if self.hides(leg) {
                let far = OUT * paws[0].toe * toes.claw;
                pose[id + 2] = (turn, start + turn * (far * WAY));
            }
        }
    }

    /// How much of a place on this paw goes with the outer half of its toes.
    fn share(&self, leg: usize, p: Vec3) -> f32 {
        let wide = self.paws.map_or(1.0, |paws| paws[usize::from(leg >= 2)].wide);
        let x = self.bones[self.legs[leg].foot].head.x;
        smooth(-0.40 * wide, 0.40 * wide, (p.x - x) * x.signum())
    }

    /// What a claw at `tip` that always shows goes with: with the toe it sits on, if they move.
    pub(crate) fn claw_goes(&self, leg: usize, tip: Vec3) -> ([u8; 4], [f32; 4]) {
        let far = self.share(leg, tip);
        match self.halves(leg) {
            Some([inner, outer]) => ([inner as u8, outer as u8, 0, 0], [1.0 - far, far, 0.0, 0.0]),
            None => ([self.legs[leg].foot as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        }
    }

    /// Hands the front of every paw over to its toes, and lays the claws in them.
    pub(crate) fn toed(&self, body: &mut Body) {
        let Some(paws) = self.paws.filter(|_| self.first_toe().is_some()) else { return };
        for leg in 0..4 {
            let Some([inner, outer]) = self.halves(leg) else { return };
            let (id, paw) = (self.legs[leg].foot, paws[usize::from(leg >= 2)]);
            let joint = self.bones[inner].head.z;
            for v in &mut body.vertices {
                let Some(at) = v.bones.iter().zip(v.weights).position(|(&b, w)| usize::from(b) == id && w > 0.0) else { continue };
                let much = v.weights[at] * smooth(-0.9 * paw.toe, 0.9 * paw.toe, v.pos.z - joint);
                if much <= 0.0 {
                    continue;
                }
                v.weights[at] -= much;
                let far = self.share(leg, v.pos);
                // Six bones at most: the four that pull hardest keep the place.
                let old = v.bones.iter().zip(v.weights).map(|(&b, w)| (b, w));
                let all: Vec<(u8, f32)> = old.chain([(inner as u8, much * (1.0 - far)), (outer as u8, much * far)]).collect();
                v.held(all);
            }
            if self.hides(leg) {
                for ([_, _, tip], r) in self.toes(leg) {
                    let far = self.share(leg, tip);
                    self.claw(body, tip, r, ([inner as u8 + 2, outer as u8 + 2, 0, 0], [1.0 - far, far, 0.0, 0.0]));
                }
            }
        }
    }

    /// One claw, drawn in: a hook, thin from side to side.
    fn claw(&self, body: &mut Body, tip: Vec3, r: f32, (bones, weights): ([u8; 4], [f32; 4])) {
        const AROUND: usize = 8;
        const ALONG: usize = 9;
        let first = body.vertices.len() as u32;
        let root = tip + vec3(0.0, 0.30, 0.10) * r - OUT * r * WAY;
        // A third of a circle, that leaves the toe ahead and ends pointing down.
        let bow = LONG * r / 1.9;
        for k in 0..=ALONG {
            let t = k as f32 / ALONG as f32;
            let a = 1.9 * t - 0.15;
            let mid = root + vec3(0.0, a.cos() - 0.989, a.sin() + 0.149) * bow;
            let up = vec3(0.0, a.cos(), a.sin());
            let thick = 0.30 * r * (1.0 - t).powf(0.62) + 0.004 * r;
            for j in 0..AROUND {
                let (s, c) = (std::f32::consts::TAU * j as f32 / AROUND as f32).sin_cos();
                let normal = (up * c + Vec3::X * s * 1.7).normalize();
                body.vertices.push(Vertex {
                    pos: mid + (up * c + Vec3::X * s * 0.55) * thick,
                    normal,
                    // Horn: darker at its root, clear at its tip.
                    colour: vec3(0.30, 0.235, 0.165).lerp(vec3(0.62, 0.56, 0.46), t),
                    rough: 0.28,
                    hair: 0.0,
                    grain: Vec3::Z,
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
        }
        let n = AROUND as u32;
        for k in 0..ALONG as u32 {
            for j in 0..n {
                let [a, b] = [first + k * n + j, first + k * n + (j + 1) % n];
                body.indices.extend([a, b, a + n, b, b + n, a + n]);
            }
        }
    }
}

/// How long a claw is, and how far it comes out, in the radius of a toe.
const LONG: f32 = 1.9;
const OUT: f32 = 2.0;
/// The way it comes out: ahead, and a little down.
const WAY: Vec3 = vec3(0.0, -0.26, 0.966);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flesh::field;

    #[test]
    fn claws_that_are_drawn_in_do_not_show() {
        for plan in [Plan::puma(3), Plan::lion(3), Plan::leopard(3), Plan::tiger(3), Plan::bobcat(3), Plan::lynx(3)] {
            let plan = plan.with_toes();
            let mut body = Body::default();
            plan.toed(&mut body);
            assert!(!body.vertices.is_empty(), "{} has claws", plan.name);
            let out = body.vertices.iter().map(|v| field(&plan.flesh, v.pos)).fold(f32::MIN, f32::max);
            assert!(out < 0.0, "{}: a claw stands {:.1} mm out", plan.name, 1000.0 * out);
        }
    }

    #[test]
    fn claws_that_always_show_go_with_the_toes() {
        let plan = Plan::wolf(3).with_toes();
        let (halves, foot) = ([0, 1, 2, 3].map(|i| plan.halves(i).unwrap()), plan.legs.map(|l| l.foot));
        let mut body = Body::default();
        plan.trim(&mut body, 0.5);
        let paws = |v: &&Vertex| v.pos.y < 0.2 * plan.hip;
        assert!(body.vertices.iter().filter(paws).count() > 100, "a wolf shows its claws");
        for v in body.vertices.iter().filter(paws) {
            let on = |id: usize| v.bones.iter().zip(v.weights).filter(|(b, _)| usize::from(**b) == id).map(|(_, w)| w).sum::<f32>();
            assert!(foot.iter().all(|&f| f == 0 || on(f) == 0.0), "a claw stays with the paw");
            assert!(halves.iter().any(|h| (on(h[0]) + on(h[1]) - 1.0).abs() < 1e-4), "a claw goes with one paw's toes");
        }
    }

    #[test]
    fn toes_and_jaws_go_together_either_way() {
        let (a, b) = (Plan::puma(3).with_jaws().with_toes(), Plan::puma(3).with_toes().with_jaws());
        assert_eq!(a.bones.len(), b.bones.len());
        assert!(a.bones.iter().zip(&b.bones).all(|(a, b)| a.head == b.head && a.parent == b.parent));
        assert_eq!(a.tail_bones(), Plan::puma(3).tail_bones());
        assert_eq!(Plan::deer(3).with_toes().bones.len(), Plan::deer(3).bones.len());
    }
}
