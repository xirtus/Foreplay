//! Bodies of apes and monkeys for a game: one skin on bones, with the eyes,
//! the coat as locks, and a door through which any [`Stance`] becomes a pose.

use super::body::{Body, Digit, Frame, On, Reach, Stance, flip, mirror};
use super::coat::{Tuft, tuft};
use super::head::Head;
use super::mouth::{Lips, Mouth};
use super::{Kind, body::Build};
use crate::coat::smooth;
use crate::flesh::{self, Vertex, each};
use crate::gait::{Effort, Glance, Pose};
use crate::shape::{Skin, nets};
use crate::sight::{Lids, MAMMAL};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};

const MM: f32 = 0.001;

/// The bones by number. The middle first, then one side and the other.
pub const PELVIS: usize = 0;
pub const CHEST: usize = 1;
pub const HEAD: usize = 2;
/// Upper arm, forearm, hand, thigh, shin, foot; five fingers and five toes
/// from thumb and great toe on, three bones each; then the other side.
pub const LEFT: usize = 3;
pub const RIGHT: usize = LEFT + SIDE;
/// How many bones one side has.
pub const SIDE: usize = 6 + 30;
/// The bones of the tail, from its root on, where there is one.
pub const TAIL: usize = LEFT + 2 * SIDE;
pub const TAILS: usize = 8;

/// A kind on its bones, ready to take poses.
#[derive(Clone, Debug)]
pub struct Rig {
    pub build: Build,
    /// Every bone at rest: its turn, and where it starts, in metres.
    pub rest: Vec<(Quat, Vec3)>,
    body: Body,
    lids: Lids,
    lips: Lips,
}

/// Upright, arms and thighs half raised to the front and out, digits spread:
/// halfway between all that it does, so that nothing bends too far.
fn spread(b: &Build) -> Stance {
    let [upper, fore, thigh, shin] = b.long;
    let (arm, leg, trunk) = (upper + fore, thigh + shin, b.shoulder.y);
    let hips = vec3(0.0, leg + b.heel, 0.0);
    let hand = hips + b.shoulder + vec3(0.62, -0.55, 0.56).normalize() * 0.95 * arm;
    let foot = hips + b.hip + vec3(0.36, -0.80, 0.48).normalize() * 0.93 * leg;
    let down = |from: Vec3, to: Vec3| Quat::from_rotation_arc(Vec3::NEG_Y, (to - from).normalize());
    let hands = Reach { at: hand, turn: down(hips + b.shoulder, hand), bend: vec3(0.5, 0.2, -1.0), curl: [0.05, -0.06, -0.12], thumb: [0.0, -0.05, -0.1] };
    let feet = Reach { at: foot, turn: Quat::from_rotation_y(0.4) * Quat::from_rotation_x(-0.2), bend: vec3(0.4, 0.2, 1.0), curl: [0.03, -0.06, -0.15], thumb: [0.03, -0.06, -0.15] };
    let root = hips + vec3(0.0, -0.17, -0.14) * trunk;
    Stance {
        hips,
        pelvis: Quat::IDENTITY,
        chest: Quat::IDENTITY,
        // The chin clear of the chest, or the two grow together.
        eyes: hips + vec3(0.0, 1.38, 0.20) * trunk,
        head: Quat::from_rotation_x(-0.45),
        hands: [hands; 2],
        feet: [feet; 2],
        tail: b.tail.map(|[long, ..]| [0.0, 0.33, 0.67, 1.0].map(|t| root + vec3(0.0, -0.5, -0.85) * long * t)),
    }
}

/// Every bone of a body: its turn, and where it starts, in metres.
fn bones(body: &Body) -> Vec<(Quat, Vec3)> {
    let mut all = Vec::with_capacity(TAIL + TAILS);
    let middle = |on: On| body.bone(0, on);
    let [pelvis, chest, head] = [On::Pelvis, On::Chest, On::Head].map(middle);
    all.push((pelvis.turn, pelvis.at * MM));
    all.push((chest.turn, chest.put(Vec3::Y * body.build.loin) * MM));
    all.push((head.turn, head.put(body.build.nape) * MM));
    for side in 0..2 {
        let own = |turn: Quat, at: Vec3| if side == 0 { (turn, at * MM) } else { (flip(turn), mirror(at) * MM) };
        for on in [On::Upper, On::Fore, On::Hand, On::Thigh, On::Shin, On::Foot] {
            let f = body.bone(side, on);
            all.push(own(f.turn, f.at));
        }
        for ray in body.rays[side].iter().flatten() {
            all.extend((0..3).map(|k| own(ray.turns[k], ray.joints[k])));
        }
    }
    if body.tail.len() > 3 * TAILS {
        // Each bone turns the shortest way from how it hangs on the last one.
        let mut turn = pelvis.turn;
        for k in 0..TAILS {
            let (a, b) = (body.tail[3 * k].0, body.tail[3 * k + 3].0);
            let way = (b - a).normalize_or(Vec3::NEG_Z);
            turn = Quat::from_rotation_arc(turn * vec3(0.0, -0.5, -0.85).normalize(), way) * turn;
            all.push((turn, a * MM));
        }
    }
    all
}

/// Along the slit of its left eye to the nose, and up across it, in the space of its head.
fn along(head: &Head) -> [Vec2; 2] {
    let nose = (head.corners[0] - head.corners[1]).normalize();
    [nose, vec2(nose.y, -nose.x)]
}

/// How far beside the opening of its lids a place is, along and across, all in radii of the
/// ball.
fn beside(head: &Head, x: f32, y: f32) -> f32 {
    let [nose, up] = along(head);
    let at = head.eye + ((nose * x + up * y) * head.ball).extend(0.0);
    let slit = head.slit(at);
    let middle = 0.5 * (head.corners[0] + head.corners[1]);
    // The slit counts from its middle, 1 on the rim, whichever way that is.
    let out = if slit > 1.0 { at.truncate().distance(middle) / slit } else { 0.5 * (head.open[0] + head.open[1]) };
    (slit - 1.0) * out / head.ball
}

/// Its eyes, which move on bones after the `first` others.
fn lids(body: &Body, first: usize) -> Lids {
    let head = body.build.head;
    let skull = body.bone(0, On::Head);
    let [nose, up] = along(&head).map(|v| v.extend(0.0));
    let axes = [nose, up, Vec3::Z].map(|a| skull.turn * a);
    let eye = (skull.put(head.eye) * MM, axes, head.ball * MM);
    Lids::new([HEAD, first], eye, |p| vec3(-p.x, p.y, p.z), MAMMAL, &|x, y| beside(&head, x, y), &|p| body.far(p / MM))
}

/// Where along its bones a digit is held at `p`: how much by the digit at
/// all, and the shares of its three bones.
fn on_digit(ray: &super::body::Ray, p: Vec3) -> (f32, [f32; 3]) {
    let [a, b, c, e] = ray.joints;
    let thick = ray.thick[0];
    let near = [(a, b), (b, c), (c, e)]
        .into_iter()
        .map(|(a, b)| {
            let t = ((p - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
            p.distance(a.lerp(b, t))
        })
        .fold(f32::MAX, f32::min);
    let past = |at: Vec3, from: Vec3, to: Vec3| smooth(-0.55 * thick, 0.55 * thick, (p - at).dot((to - from).normalize_or(Vec3::Y)));
    let all = smooth(-0.4 * thick, 0.9 * thick, (p - a).dot((b - a).normalize_or(Vec3::Y))) * smooth(2.0 * thick, 1.3 * thick, near);
    let (second, third) = (past(b, a, c), past(c, b, e));
    (all, [1.0 - second, second * (1.0 - third), second * third])
}

impl Rig {
    #[must_use]
    pub fn new(kind: &Kind) -> Self {
        let build = kind.shape.build();
        let mut open = build.clone();
        // Fingers apart, or the skin grows together between them.
        let part = |all: [Digit; 5], wide: f32| {
            let mut i = -2.0;
            all.map(|d| {
                i += 1.0;
                Digit { lean: d.lean + wide * if i < -1.0 { -1.0 } else { i - 0.5 }, ..d }
            })
        };
        open.fingers = part(open.fingers, 0.13);
        open.toes = part(open.toes, 0.10);
        let body = Body::new(open, &spread(&build));
        let rest = bones(&body);
        let lids = lids(&body, rest.len());
        let skull = body.bone(0, On::Head);
        let lips = Lips::new(kind.name, *build.head, (skull.turn, skull.at), rest.len() + lids.rest().into_iter().count());
        Self { build, rest, body, lids, lips }
    }

    /// The pose of a stance: what [`flesh::Body::posed`] asks for. Its eyes are open and look
    /// ahead.
    #[must_use]
    pub fn pose(&self, stance: &Stance) -> Pose {
        self.poses(stance, &Glance::default())
    }

    /// The same with its eyes, lids and brows as `glance` has them.
    #[must_use]
    pub fn poses(&self, stance: &Stance, glance: &Glance) -> Pose {
        self.faces(stance, glance, &Mouth::default())
    }

    /// And its mouth as `mouth` has it: see [`Mouth::of`].
    #[must_use]
    pub fn faces(&self, stance: &Stance, glance: &Glance, mouth: &Mouth) -> Pose {
        let body = Body::new(self.build.clone(), stance);
        let mut now = bones(&body);
        if self.rest.len() > now.len() {
            // A tail nobody told about goes with the pelvis.
            let (turn, at) = (now[PELVIS].0 * self.rest[PELVIS].0.inverse(), now[PELVIS].1);
            now.extend(self.rest[now.len()..].iter().map(|r| (turn * r.0, at + turn * (r.1 - self.rest[PELVIS].1))));
        }
        let mut joints: Vec<_> = now.iter().zip(&self.rest).map(|(n, r)| ((n.0 * r.0.inverse()).normalize(), n.1)).collect();
        self.lids.sees(&mut joints, self.rest[HEAD].1, glance);
        self.lips.opens(&mut joints, self.rest[HEAD].1, mouth);
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }

    /// Which bones carry a place on the skin at rest, in millimetres.
    fn held(&self, p: Vec3) -> Held {
        let mut all = [0.0f32; TAIL + TAILS];
        // Shoulders, hips and the neck give over a wide stretch of skin.
        let mut pulls = self.body.pulls(p);
        let sum: f32 = pulls.iter().map(|x| x.2).sum();
        pulls.iter_mut().for_each(|x| x.2 /= sum);
        let end: f32 = pulls.iter().filter(|x| matches!(x.1, On::Hand | On::Foot | On::Head | On::Tail)).map(|x| x.2).sum();
        if end < 0.98 {
            let wide = 60.0 * self.build.size * (1.0 - end);
            for d in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Y, Vec3::NEG_Z] {
                let more = self.body.pulls(p + d * wide);
                let sum: f32 = more.iter().map(|x| x.2).sum();
                pulls.extend(more.into_iter().map(|x| (x.0, x.1, x.2 / sum)));
            }
        }
        for (side, on, w) in pulls {
            let own = LEFT + side * SIDE;
            let q = if side == 0 { p } else { mirror(p) };
            let mut limb = |bone: usize, digits: usize| {
                let (all_of, ray) = (0..5).map(|i| (on_digit(&self.body.rays[side][digits][i], q), i)).max_by(|a, b| a.0.0.total_cmp(&b.0.0)).map_or(((0.0, [0.0; 3]), 0), |x| x);
                all[own + bone] += w * (1.0 - all_of.0);
                for k in 0..3 {
                    all[own + 6 + 15 * digits + 3 * ray + k] += w * all_of.0 * all_of.1[k];
                }
            };
            match on {
                On::Hand => limb(2, 0),
                On::Foot => limb(5, 1),
                On::Pelvis => all[PELVIS] += w,
                On::Chest => all[CHEST] += w,
                On::Head => all[HEAD] += w,
                On::Upper => all[own] += w,
                On::Fore => all[own + 1] += w,
                On::Thigh => all[own + 3] += w,
                On::Shin => all[own + 4] += w,
                On::Tail => {
                    let far = |i: usize| {
                        let (a, b) = (self.body.tail[i].0, self.body.tail[i + 1].0);
                        let t = ((p - a).dot(b - a) / a.distance_squared(b)).clamp(0.0, 1.0);
                        (p.distance(a.lerp(b, t)), i as f32 + t)
                    };
                    let at = (0..self.body.tail.len() - 1).map(far).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(0.0, |x| x.1) / 3.0 - 0.5;
                    let first = at.floor().clamp(0.0, (TAILS - 1) as f32);
                    let t = smooth(0.0, 1.0, at - first);
                    let first = first as usize;
                    all[TAIL + first] += w * (1.0 - t);
                    all[TAIL + (first + 1).min(TAILS - 1)] += w * t;
                }
            }
        }
        let mut held = ([0u8; 4], [0.0f32; 4]);
        for k in 0..4 {
            let best = (0..all.len()).max_by(|&a, &b| all[a].total_cmp(&all[b])).unwrap_or(0);
            held.0[k] = if all[best] > 0.0 { best as u8 } else { held.0[0] };
            held.1[k] = all[best].max(0.0);
            all[best] = 0.0;
        }
        let sum: f32 = held.1.iter().sum();
        held.1 = held.1.map(|w| w / sum.max(1e-6));
        held
    }
}

/// A box in some bone's space, and how fine the skin in it is.
struct Piece {
    frame: Frame,
    low: Vec3,
    high: Vec3,
    cell: f32,
}

/// The skin, piece by piece: each leaves out what an earlier, finer one has.
fn skins(body: &Body, fine: f32) -> Vec<Skin> {
    let head = body.build.head;
    let (k, size) = (head.scale, body.build.size);
    let skull = body.bone(0, On::Head);
    let mut all = Vec::new();
    for s in [1.0f32, -1.0] {
        let at = vec3(head.eye.x * s, head.eye.y, head.eye.z + 0.48 * head.ball);
        all.push(Piece { frame: skull, low: at - 2.0 * head.ball, high: at + 2.0 * head.ball, cell: 0.075 * head.ball });
    }
    let mouth = head.mouth;
    // The groove between the lips, along which they are cut.
    let [low, high] = [mouth[0].y.min(mouth[1].y) - 9.0 * k, mouth[0].y.max(mouth[1].y) + 9.0 * k];
    all.push(Piece { frame: skull, low: vec3(-1.16 * mouth[1].x, low, mouth[1].z - 12.0 * k), high: vec3(1.16 * mouth[1].x, high, mouth[0].z + 26.0 * k), cell: 1.1 * k });
    all.push(Piece {
        frame: skull,
        low: vec3(-2.1 * mouth[1].x, 1.5 * mouth[0].y, head.eye.z - 40.0 * k),
        high: vec3(2.1 * mouth[1].x, 52.0 * k, (mouth[0].z + 26.0 * k).max(95.0 * k)),
        cell: 2.6 * k,
    });
    all.push(Piece { frame: skull, low: vec3(-200.0, -245.0, -270.0) * k, high: vec3(200.0, 205.0, 160.0) * k, cell: 4.6 * k });
    let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
    for side in 0..2 {
        let turn = |p: Vec3| if side == 0 { p } else { mirror(p) };
        for (foot, on) in [On::Hand, On::Foot].into_iter().enumerate() {
            let f = body.bone(side, on);
            let frame = if side == 0 { f } else { Frame { at: mirror(f.at), turn: flip(f.turn) } };
            let heel = if foot == 1 { vec3(0.0, 0.0, -90.0 * size) } else { Vec3::ZERO };
            let (mut a, mut b) = (heel, Vec3::ZERO);
            for p in body.rays[side][foot].iter().flat_map(|r| r.joints) {
                let q = frame.own(turn(p));
                (a, b) = (a.min(q), b.max(q));
                (low, high) = (low.min(turn(p)), high.max(turn(p)));
            }
            let edge = 1.7 * body.rays[side][foot][0].thick[0];
            all.push(Piece { frame, low: a - edge, high: b + edge, cell: 0.21 * body.rays[side][foot][4].thick[1] });
        }
        for f in &body.bones[side] {
            (low, high) = (low.min(turn(f.at)), high.max(turn(f.at)));
        }
    }
    for (p, _) in &body.tail {
        (low, high) = (low.min(*p), high.max(*p));
    }
    let still = Frame { at: Vec3::ZERO, turn: Quat::IDENTITY };
    all.push(Piece { frame: still, low: low - 300.0 * size.max(0.4), high: high + 300.0 * size.max(0.4), cell: 11.0 * size.max(0.35) });
    let mut out = Vec::new();
    for (i, piece) in all.iter().enumerate() {
        let cell = piece.cell / fine;
        let grown = nets(piece.low, piece.high, cell, &|p| body.far(piece.frame.put(p)));
        let p: Vec<Vec3> = grown.p.iter().map(|&p| piece.frame.put(p)).collect();
        let had = |p: Vec3| {
            all[..i].iter().any(|f| {
                let q = f.frame.own(p);
                q.cmpgt(f.low + 1.5 * cell).all() && q.cmplt(f.high - 1.5 * cell).all()
            })
        };
        let had: Vec<bool> = p.iter().map(|&p| had(p)).collect();
        // Only what a face uses.
        let mut new = vec![usize::MAX; p.len()];
        let mut own = Skin { p: Vec::new(), n: Vec::new(), tris: Vec::new() };
        for t in grown.tris.iter().filter(|t| !t.iter().all(|&k| had[k])) {
            own.tris.push(t.map(|k| {
                if new[k] == usize::MAX {
                    new[k] = own.p.len();
                    own.p.push(p[k]);
                    own.n.push(piece.frame.turn * grown.n[k]);
                }
                new[k]
            }));
        }
        out.push(own);
    }
    out
}

impl Kind {
    /// The body of one for a game, in metres, with about `locks` locks of
    /// hair: 60,000 for one close by, 0 for none. [`Rig`] poses it. `fine` is
    /// 1 for one that is looked in the face, less for one far off.
    #[must_use]
    pub fn grow(&self, fine: f32, locks: usize) -> flesh::Body {
        let rig = Rig::new(self);
        let head = rig.build.head;
        let skull = rig.body.bone(0, On::Head);
        let mut c = Clay::default();
        for s in skins(&rig.body, fine) {
            let first = c.body.vertices.len() as u32;
            c.body.vertices.extend(each(s.p.len(), |i| {
                let (p, n) = (s.p[i], s.n[i]);
                let t: Tuft = tuft(&rig.body, self.pelt, p, n);
                let q = head.local(skull.own(p));
                let near = (q - head.eye).length();
                let wet = if near < 2.0 * head.ball { smooth(1.12, 1.0, head.slit(q)) * smooth(head.ball + 2.4, head.ball + 1.2, near) } else { 0.0 };
                let fur = smooth(2.0, 2.0 + 12.0 * rig.build.size.max(0.4), t.long) * t.thick.min(1.0);
                let (bones, weights) = rig.held(p);
                Vertex {
                    pos: p * MM,
                    normal: n,
                    colour: t.skin.lerp(t.colour.lerp(t.pale, 0.6 * t.silver), fur),
                    rough: 0.50 - 0.36 * wet + 0.12 * fur,
                    hair: if fur > 0.05 { t.long * MM } else { 0.0 },
                    grain: t.lie,
                    loose: 0.0,
                    bones,
                    weights,
                }
            }));
            c.body.indices.extend(s.tris.iter().flatten().map(|&i| first + i as u32));
        }
        rig.lids.wear(&mut c.body, &|x, y| beside(&head, x, y));
        rig.lips.cut(&mut c.body, 2.6 * head.scale / fine);
        c.body = c.body.furred_in(locks, 0.8);
        for s in [1.0f32, -1.0] {
            let side = vec3(s, 1.0, 1.0);
            let gaze = skull.turn * (head.gaze() * side);
            c.eye(self.sight, rig.lids.ball(s < 0.0) as u8, skull.put(head.eye * side) * MM, [gaze * head.ball * MM, skull.turn * (Vec3::NEG_X * s)], 0.70);
        }
        c.body.rest = rig.rest.iter().map(|r| r.1).chain(rig.lids.rest()).chain(rig.lips.rest()).collect();
        c.body
    }
}

#[cfg(test)]
mod tests {
    use super::super::ALL;
    use super::*;

    #[test]
    fn every_kind_has_a_body_that_takes_its_pose() {
        for kind in ALL {
            let rig = Rig::new(kind);
            let body = kind.grow(0.6, 500);
            let name = kind.name;
            let bones = if rig.build.tail.is_some() { TAIL + TAILS } else { TAIL };
            assert_eq!(body.rest.len(), bones + rig.lids.rest().into_iter().count() + super::super::mouth::BONES, "{name}");
            assert_eq!(body.eyes.len(), 2, "{name}");
            for v in &body.vertices {
                assert!(v.grain.is_finite() && v.normal.is_finite() && v.colour.is_finite(), "{name} {v:?}");
                assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3, "{name} {v:?}");
                assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()), "{name}");
            }
            let pose = rig.pose(&(kind.stands)(&rig.build));
            let at = body.posed(&pose);
            // Skin gives, but nowhere is it torn out long.
            let size = rig.build.size.max(0.3);
            let torn = body.indices.chunks_exact(3).filter(|t| (0..3).any(|k| at[t[k] as usize].0.distance(at[t[(k + 1) % 3] as usize].0) > 0.085 * size)).count();
            assert!(torn * 500 < body.indices.len() / 3, "{name}: {torn} long faces");
            let skin = body.locks.first().map_or(at.len(), |l| l.start as usize);
            let low = at[..skin].iter().map(|p| p.0.y).fold(f32::MAX, f32::min);
            if kind.rest == super::super::Rest::Ground {
                assert!(low.abs() < 0.06 * size.max(0.6), "{name} stands at {low}");
            }
        }
    }

    #[test]
    fn at_rest_nothing_moves() {
        let kind = super::super::called("mandrill").expect("we have one");
        let rig = Rig::new(kind);
        // Only the digits: at rest they are spread wider than a hand's.
        let pose = rig.pose(&spread(&rig.build));
        for (k, (j, r)) in pose.joints.iter().zip(&rig.rest).enumerate().filter(|(k, _)| *k < 9) {
            assert!(j.1.distance(r.1) < 1e-4 && j.0.angle_between(Quat::IDENTITY) < 1e-2, "bone {k}");
        }
        let tail = &pose.joints[TAIL..];
        assert!(tail.iter().all(|j| j.0.angle_between(Quat::IDENTITY) < 1e-2));
    }
}
