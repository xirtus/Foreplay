//! The body of an ape or a monkey: bones that take a pose, and flesh that
//! hangs on them and stretches from one to the next.
//!
//! Millimetres, `y` up, `z` ahead, `x` out to the left of the animal. The trunk
//! is laid out upright: its own nought lies between the hips, `z` is the
//! belly's side. Limbs hang down along their own `-y` with `z` ahead; a hand
//! has its back ahead, a foot its toes.

use super::head::Head;
use crate::shape::{egg, join, limb, noise};
use bevy_math::{Mat3, Quat, Vec3, vec3};

/// What flesh hangs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    Pelvis,
    Chest,
    Head,
    Upper,
    Fore,
    Hand,
    Thigh,
    Shin,
    Foot,
    Tail,
}

/// Bones of one side, or of the middle.
const BONES: usize = 10;

/// One mass of flesh.
#[derive(Clone, Copy, Debug)]
pub enum Flesh {
    /// From a place on one bone to a place on another.
    Limb { on: [On; 2], at: [Vec3; 2], thick: [f32; 2], soft: f32 },
    /// A round body, turned about `x` and `z`.
    Egg { on: On, at: Vec3, size: Vec3, turn: [f32; 2], soft: f32 },
}

/// Five fingers or toes: root, way, lengths of three bones, thickness.
#[derive(Clone, Copy, Debug)]
pub struct Digit {
    pub root: Vec3,
    /// Sideways lean from straight on, in radians.
    pub lean: f32,
    pub long: [f32; 3],
    pub thick: [f32; 2],
}

/// How one kind is built.
#[derive(Clone, Debug)]
pub struct Build {
    pub head: &'static Head,
    /// Where the skull sits on the neck, in the head's own space.
    pub nape: Vec3,
    /// Where the loins bend, up from the hips.
    pub loin: f32,
    pub shoulder: Vec3,
    pub hip: Vec3,
    /// Lengths: upper arm, forearm, thigh, shin.
    pub long: [f32; 4],
    pub flesh: Vec<Flesh>,
    pub fingers: [Digit; 5],
    pub toes: [Digit; 5],
    /// Ankle over the sole.
    pub heel: f32,
    /// Trunk beside a gorilla's: what is small has small creases.
    pub size: f32,
    /// Length of the tail, thickness at both ends.
    pub tail: Option<[f32; 3]>,
}

/// Where a hand or foot is and how it is held. Of the right side, everything
/// is mirrored: `x` is out there too.
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    pub at: Vec3,
    pub turn: Quat,
    /// Which way elbow or knee points.
    pub bend: Vec3,
    /// How each of the three bones of the digits leans, from straight on
    /// towards the back of the hand, in radians.
    pub curl: [f32; 3],
    /// The same of the thumb.
    pub thumb: [f32; 3],
}

/// A pose.
#[derive(Clone, Copy, Debug)]
pub struct Stance {
    pub hips: Vec3,
    pub pelvis: Quat,
    pub chest: Quat,
    /// Middle between the pupils, and how the head is turned.
    pub eyes: Vec3,
    pub head: Quat,
    pub hands: [Reach; 2],
    pub feet: [Reach; 2],
    /// Where the tail goes: a curve told by four points.
    pub tail: Option<[Vec3; 4]>,
}

/// Where a bone is.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub at: Vec3,
    pub turn: Quat,
}

impl Frame {
    #[must_use]
    pub fn put(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }
    #[must_use]
    pub fn own(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }
}

/// Flesh in the world, ready to be asked.
#[derive(Clone, Copy, Debug)]
struct Mass {
    on: On,
    limb: bool,
    a: Vec3,
    b: Vec3,
    size: Vec3,
    turn: Quat,
    soft: f32,
    middle: Vec3,
    reach: f32,
}

impl Mass {
    fn far(&self, p: Vec3) -> f32 {
        if self.limb {
            limb(p, self.a, self.b, self.size.x, self.size.y)
        } else {
            egg(self.turn.inverse() * (p - self.a), self.size)
        }
    }
    /// Never more than the distance.
    fn least(&self, p: Vec3) -> f32 {
        (p - self.middle).length() - self.reach
    }
}

/// One finger or toe in the world: its joints and its nail.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub joints: [Vec3; 4],
    pub thick: [f32; 2],
    /// Out of the nail.
    pub back: Vec3,
    /// How each of the three bones is turned; it runs along its `-y`.
    pub turns: [Quat; 3],
}

/// One animal in one pose.
#[derive(Clone, Debug)]
pub struct Body {
    pub build: Build,
    /// Of the left and of the right side, the right one mirrored.
    pub bones: [[Frame; BONES]; 2],
    masses: [Vec<Mass>; 2],
    /// Fingers, then toes.
    pub rays: [[[Ray; 5]; 2]; 2],
    /// Places along the tail and its thickness there.
    pub tail: Vec<(Vec3, f32)>,
}

/// The other side.
#[must_use]
pub fn mirror(p: Vec3) -> Vec3 {
    vec3(-p.x, p.y, p.z)
}

pub(super) fn flip(q: Quat) -> Quat {
    Quat::from_xyzw(q.x, -q.y, -q.z, q.w)
}

/// A bone that hangs from `a` to `b` with its front towards `ahead`.
fn hang(a: Vec3, b: Vec3, ahead: Vec3) -> Frame {
    let y = (a - b).normalize_or(Vec3::Y);
    let z = (ahead - y * ahead.dot(y)).normalize_or(y.any_orthonormal_vector());
    Frame { at: a, turn: Quat::from_mat3(&Mat3::from_cols(y.cross(z), y, z)) }
}

/// Where the joint between two bones goes.
fn knee(a: Vec3, c: Vec3, [l1, l2]: [f32; 2], bend: Vec3) -> Vec3 {
    let d = c - a;
    let far = d.length().clamp((l1 - l2).abs() + 1.0, l1 + l2 - 1.0);
    let way = d.normalize_or(Vec3::NEG_Y);
    let x = (far * far + l1 * l1 - l2 * l2) / (2.0 * far);
    let h = (l1 * l1 - x * x).max(0.0).sqrt();
    a + way * x + (bend - way * bend.dot(way)).normalize_or(Vec3::Z) * h
}

impl Body {
    #[must_use]
    pub fn new(build: Build, stance: &Stance) -> Self {
        let mut bones = [[Frame { at: Vec3::ZERO, turn: Quat::IDENTITY }; BONES]; 2];
        for (side, own) in bones.iter_mut().enumerate() {
            let turn = |q: Quat| if side == 0 { q } else { flip(q) };
            let at = |p: Vec3| if side == 0 { p } else { mirror(p) };
            let pelvis = Frame { at: at(stance.hips), turn: turn(stance.pelvis) };
            let loin = Vec3::Y * build.loin;
            let chest = turn(stance.chest);
            let chest = Frame { at: pelvis.put(loin) - chest * loin, turn: chest };
            let head = Frame { at: at(stance.eyes), turn: turn(stance.head) };
            let hand = stance.hands[side];
            let shoulder = chest.put(build.shoulder);
            let elbow = knee(shoulder, hand.at, [build.long[0], build.long[1]], hand.bend);
            let foot = stance.feet[side];
            let hip = pelvis.put(build.hip);
            let joint = knee(hip, foot.at, [build.long[2], build.long[3]], foot.bend);
            *own = [
                pelvis,
                chest,
                head,
                hang(shoulder, elbow, -hand.bend),
                // The forearm turns with the hand.
                hang(elbow, hand.at, hand.turn * Vec3::Z - hand.bend * 0.6),
                Frame { at: hand.at, turn: hand.turn },
                hang(hip, joint, foot.bend),
                hang(joint, foot.at, foot.bend),
                Frame { at: foot.at, turn: foot.turn },
                pelvis,
            ];
        }
        let masses = bones.map(|b| {
            build
                .flesh
                .iter()
                .map(|f| match *f {
                    Flesh::Limb { on, at, thick, soft } => {
                        let (p, q) = (b[on[0] as usize].put(at[0]), b[on[1] as usize].put(at[1]));
                        Mass {
                            on: on[1],
                            limb: true,
                            a: p,
                            b: q,
                            size: vec3(thick[0], thick[1], 0.0),
                            turn: Quat::IDENTITY,
                            soft,
                            middle: (p + q) * 0.5,
                            reach: p.distance(q) * 0.5 + thick[0].max(thick[1]),
                        }
                    }
                    Flesh::Egg { on, at, size, turn, soft } => {
                        let f = b[on as usize];
                        let p = f.put(at);
                        Mass {
                            on,
                            limb: false,
                            a: p,
                            b: p,
                            size,
                            turn: f.turn * Quat::from_rotation_z(turn[1]) * Quat::from_rotation_x(turn[0]),
                            soft,
                            middle: p,
                            reach: size.max_element(),
                        }
                    }
                })
                .collect()
        });
        let rays = [0, 1].map(|s| {
            [(On::Hand, build.fingers, stance.hands[s]), (On::Foot, build.toes, stance.feet[s])].map(|(on, all, held)| {
                let f = bones[s][on as usize];
                let foot = on == On::Foot;
                let mut i = 0;
                all.map(|d| {
                    let curl = if i == 0 { held.thumb } else { held.curl };
                    // Neighbours are never held quite alike.
                    let own = [0.0, 0.05, -0.03, 0.02, 0.09][i];
                    i += 1;
                    // Toes point ahead, fingers down; both curl about `x`.
                    let base = if foot { Quat::from_rotation_y(d.lean) * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2) } else { Quat::from_rotation_z(d.lean) };
                    let mut joints = [d.root; 4];
                    let mut back = Vec3::Z;
                    let mut turns = [f.turn; 3];
                    for k in 0..3 {
                        let turn = base * Quat::from_rotation_x(-curl[k] - own);
                        joints[k + 1] = joints[k] + turn * Vec3::NEG_Y * d.long[k];
                        back = turn * Vec3::Z;
                        turns[k] = f.turn * turn;
                    }
                    Ray { joints: joints.map(|p| f.put(p)), thick: d.thick, back: f.turn * back, turns }
                })
            })
        });
        let mut tail = Vec::new();
        if let (Some([_, a, b]), Some([p, q, r, s])) = (build.tail, stance.tail) {
            for i in 0..=24 {
                let t = i as f32 / 24.0;
                let u = 1.0 - t;
                tail.push((p * u * u * u + q * 3.0 * u * u * t + r * 3.0 * u * t * t + s * t * t * t, a + (b - a) * t));
            }
        }
        Self { build, bones, masses, rays, tail }
    }

    /// The bone of one side, 0 the left one.
    #[must_use]
    pub fn bone(&self, side: usize, on: On) -> Frame {
        self.bones[side][on as usize]
    }

    /// From the head's own space.
    #[must_use]
    pub fn face(&self, p: Vec3) -> Vec3 {
        self.bone(0, On::Head).put(p)
    }

    fn tail_far(&self, p: Vec3) -> f32 {
        self.tail.windows(2).map(|w| limb(p, w[0].0, w[1].0, w[0].1, w[1].1)).fold(f32::MAX, f32::min)
    }

    /// The bone a place on the skin is told by. On the tail `-y` runs to its
    /// tip, and `y` counts from its root.
    #[must_use]
    pub fn told(&self, side: usize, on: On, p: Vec3) -> Frame {
        if on != On::Tail || self.tail.len() < 2 {
            return self.bone(side, on);
        }
        let turn = |v: Vec3| if side == 0 { v } else { mirror(v) };
        let far = |i: usize| limb(turn(p), self.tail[i].0, self.tail[i + 1].0, 0.0, 0.0);
        let i = (0..self.tail.len() - 1).min_by(|&a, &b| far(a).total_cmp(&far(b))).unwrap_or(0);
        let (a, b) = (turn(self.tail[i].0), turn(self.tail[i + 1].0));
        let f = hang(a, b, Vec3::Y);
        Frame { at: a + f.turn * Vec3::Y * a.distance(b) * i as f32, turn: f.turn }
    }

    /// Fingers or toes of one side with their pads, `p` mirrored for the right.
    fn digits(&self, side: usize, foot: usize, p: Vec3) -> f32 {
        let mut d = f32::MAX;
        for r in &self.rays[side][foot] {
            let [a, b, c, e] = r.joints;
            let [t0, t1] = r.thick;
            if (p - c).length() > d + a.distance(e) + 2.0 * t0 {
                continue;
            }
            let mid = t0.midpoint(t1);
            let k = t0 / 20.0;
            let mut one = limb(p, a, b, t0 * 0.98, t0 * 0.95);
            one = join(one, limb(p, b, c, mid * 1.02, mid), 5.0 * k);
            one = join(one, limb(p, c, e, t1 * 1.02, t1 * 0.88), 4.0 * k);
            // Knuckles, and a pad under the tip.
            one = join(one, (p - b).length() - t0 * 1.03, 10.0 * k);
            one = join(one, (p - c).length() - mid * 1.02, 9.0 * k);
            // On their backs the skin lies in creases, none quite straight.
            for (at, way, t) in [(b, c - a, t0), (c, e - b, mid)] {
                let u = (p - at).dot(way.normalize_or(Vec3::Y)) / (0.26 * t);
                if u.abs() < 2.6 && one < t {
                    let u = u + 0.35 * noise(p / t * 1.3);
                    let back = crate::coat::smooth(0.1, 0.8, (p - at).dot(r.back) / t);
                    one += 0.040 * t * back * (0.7 + 0.6 * noise(p / t * 0.9 + 7.0)).clamp(0.0, 1.0) * (-0.35 * u * u).exp() * (0.5 + 0.5 * (std::f32::consts::TAU * u).cos());
                }
            }
            one = join(one, (p - c.lerp(e, 0.75) + r.back * t1 * 0.28).length() - t1 * 0.86, 4.0 * k);
            // The bed of the nail.
            let way = (e - c).normalize_or(Vec3::Y);
            let q = p - e.lerp(c, 0.12) - r.back * t1 * 0.62;
            let lift = q.dot(r.back) + 0.22 * (q.dot(way.cross(r.back))).powi(2) / t1;
            let along = q.dot(way).abs() - t1 * 0.72;
            one = join(one, lift.max(along).max(q.length() - t1 * 1.05), 1.2 * k);
            d = join(d, one, 3.0 * k);
        }
        d
    }

    /// Distance to everything of one side but the head, `p` mirrored for the
    /// right one.
    fn half(&self, side: usize, p: Vec3, mut d: f32) -> f32 {
        for m in &self.masses[side] {
            if m.least(p) < d + m.soft {
                d = join(d, m.far(p), m.soft);
            }
        }
        for (foot, on) in [On::Hand, On::Foot].into_iter().enumerate() {
            let at = self.bone(side, on).at;
            let long: f32 = if foot == 0 { self.build.fingers[2].long.iter().sum::<f32>() - self.build.fingers[2].root.y } else { self.build.toes[2].long.iter().sum::<f32>() + self.build.toes[2].root.z };
            let least = (p - at).length() - long * 1.25;
            let soft = 9.0 * self.build.size;
            if least < d + soft {
                d = join(d, if least > 60.0 { least } else { self.digits(side, foot, p) }, soft);
            }
        }
        d
    }

    /// Distance to the flesh of some bones alone; of one side, or of both.
    #[must_use]
    pub fn part_far(&self, side: Option<usize>, on: &[On], p: Vec3) -> f32 {
        let mut d = f32::MAX;
        for s in 0..2 {
            if side.is_some_and(|only| only != s) {
                continue;
            }
            let p = if s == 0 { p } else { mirror(p) };
            for m in self.masses[s].iter().filter(|m| on.contains(&m.on)) {
                d = join(d, m.far(p), m.soft);
            }
            for (foot, bone) in [On::Hand, On::Foot].into_iter().enumerate() {
                if on.contains(&bone) {
                    d = join(d, self.digits(s, foot, p), 9.0 * self.build.size);
                }
            }
        }
        d
    }

    /// Distance to the skin.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let q = self.bone(0, On::Head).own(p);
        let least = q.length() - 330.0;
        let head = &self.build.head;
        let own = if least > 60.0 { least } else { head.far(q) };
        let mut d = self.half(0, p, own);
        d = self.half(1, mirror(p), d);
        // The neck leaves the ears free.
        let ear = (vec3(q.x.abs(), q.y, q.z) - head.ear).length() / head.ear_size.x;
        d += (own - d) * crate::coat::smooth(1.25, 0.75, ear);
        if self.tail.is_empty() { d } else { join(d, self.tail_far(p), 30.0 * self.build.size) }
    }

    /// How near each bone's flesh is, as shares that add up to one, and which
    /// side: for coats and skins.
    #[must_use]
    pub fn shares(&self, p: Vec3) -> ([f32; BONES], usize) {
        let tail = self.tail_far(p);
        let mut best = ([0.0; BONES], 0, f32::MAX);
        let q = self.bone(0, On::Head).own(p);
        let head = if q.length() < 330.0 { self.build.head.far(q) } else { f32::MAX };
        for side in 0..2 {
            let p = if side == 0 { p } else { mirror(p) };
            let mut near = [f32::MAX; BONES];
            near[On::Head as usize] = head;
            near[On::Tail as usize] = tail;
            for m in &self.masses[side] {
                let i = m.on as usize;
                if m.least(p) < near[i] {
                    near[i] = near[i].min(m.far(p));
                }
            }
            near[On::Hand as usize] = near[On::Hand as usize].min(self.digits(side, 0, p));
            near[On::Foot as usize] = near[On::Foot as usize].min(self.digits(side, 1, p));
            let least = near.iter().copied().fold(f32::MAX, f32::min);
            if least < best.2 {
                let w = near.map(|d| (-(d - least) / (14.0 * self.build.size)).exp());
                let sum: f32 = w.iter().sum();
                best = (w.map(|x| x / sum), side, least);
            }
        }
        (best.0, best.1)
    }
}

impl Body {
    /// How much each bone moves a place on the skin, not yet as shares of one:
    /// `(side, bone, how much)`. Flesh between two bones goes from the one to
    /// the other along its length.
    pub(super) fn pulls(&self, p: Vec3) -> Vec<(usize, On, f32)> {
        let soft = 16.0 * self.build.size;
        let q = self.bone(0, On::Head).own(p);
        let head = if q.length() < 330.0 { self.build.head.far(q) } else { f32::MAX };
        let mut near = vec![(0, [On::Head; 2], 0.0, head)];
        if !self.tail.is_empty() {
            near.push((0, [On::Tail; 2], 0.0, self.tail_far(p)));
        }
        for side in 0..2 {
            let p = if side == 0 { p } else { mirror(p) };
            for (m, f) in self.masses[side].iter().zip(&self.build.flesh) {
                let (on, t) = match f {
                    Flesh::Limb { on, .. } => (*on, ((p - m.a).dot(m.b - m.a) / m.a.distance_squared(m.b).max(1.0)).clamp(0.0, 1.0)),
                    Flesh::Egg { on, .. } => ([*on; 2], 0.0),
                };
                near.push((side, on, crate::coat::smooth(0.15, 0.85, t), m.far(p)));
            }
            near.push((side, [On::Hand; 2], 0.0, self.digits(side, 0, p)));
            near.push((side, [On::Foot; 2], 0.0, self.digits(side, 1, p)));
        }
        let least = near.iter().map(|n| n.3).fold(f32::MAX, f32::min);
        near.into_iter()
            .filter(|n| n.3 - least < 6.0 * soft)
            .flat_map(|(side, on, t, d)| {
                let w = (-(d - least) / soft).exp();
                [(side, on[0], w * (1.0 - t)), (side, on[1], w * t)]
            })
            .filter(|x| x.2 > 1e-3)
            .collect()
    }
}

const fn l(on: [On; 2], a: [f32; 3], b: [f32; 3], ra: f32, rb: f32, soft: f32) -> Flesh {
    Flesh::Limb { on, at: [vec3(a[0], a[1], a[2]), vec3(b[0], b[1], b[2])], thick: [ra, rb], soft }
}

const fn e(on: On, at: [f32; 3], r: [f32; 3], turn: [f32; 2], soft: f32) -> Flesh {
    Flesh::Egg { on, at: vec3(at[0], at[1], at[2]), size: vec3(r[0], r[1], r[2]), turn, soft }
}

const fn digit(root: [f32; 3], lean: f32, long: [f32; 3], thick: [f32; 2]) -> Digit {
    Digit { root: vec3(root[0], root[1], root[2]), lean, long, thick }
}

use On::{Chest, Foot, Fore, Hand, Head as Skull, Pelvis, Shin, Tail, Thigh, Upper};

/// The muscles of a grown male mountain gorilla, after photographs from the
/// side. The other kinds are told as what differs from it.
const FLESH: &[Flesh] = &[
        // Rump and loins.
        e(Pelvis, [0.0, 110.0, -30.0], [150.0, 190.0, 125.0], [0.0, 0.0], 1.0),
        l([Pelvis, Thigh], [70.0, 20.0, -70.0], [10.0, -120.0, -40.0], 105.0, 100.0, 40.0),
        e(Pelvis, [85.0, -20.0, -30.0], [110.0, 120.0, 120.0], [0.0, 0.0], 40.0),
        // Belly and chest.
        e(Pelvis, [0.0, 230.0, 110.0], [205.0, 210.0, 215.0], [0.0, 0.0], 60.0),
        e(Chest, [0.0, 375.0, 135.0], [232.0, 250.0, 235.0], [0.0, 0.0], 60.0),
        e(Chest, [0.0, 610.0, 110.0], [225.0, 220.0, 240.0], [0.0, 0.0], 60.0),
        // The breast's muscles, to the arm.
        l([Chest, Upper], [70.0, 640.0, 285.0], [10.0, -110.0, 50.0], 78.0, 62.0, 40.0),
        // The broad one of the back.
        l([Chest, Upper], [110.0, 400.0, -30.0], [0.0, -90.0, -50.0], 80.0, 74.0, 60.0),
        // Shoulder blades and the hump to the skull.
        l([Chest, Chest], [95.0, 560.0, -65.0], [130.0, 760.0, -50.0], 72.0, 88.0, 50.0),
        l([Chest, Skull], [0.0, 690.0, -60.0], [0.0, 40.0, -165.0], 105.0, 92.0, 70.0),
        l([Chest, Skull], [130.0, 780.0, -10.0], [52.0, -20.0, -130.0], 85.0, 78.0, 60.0),
        // The throat.
        l([Chest, Skull], [0.0, 790.0, 170.0], [0.0, -120.0, -70.0], 125.0, 72.0, 60.0),
        // Upper arm.
        e(Upper, [22.0, -60.0, 0.0], [92.0, 165.0, 108.0], [0.0, 0.10], 40.0),
        l([Upper, Upper], [0.0, -120.0, 36.0], [0.0, -345.0, 26.0], 74.0, 52.0, 30.0),
        l([Upper, Upper], [4.0, -90.0, -40.0], [0.0, -370.0, -30.0], 80.0, 54.0, 30.0),
        // Forearm.
        l([Upper, Fore], [18.0, -330.0, 10.0], [20.0, -120.0, 10.0], 56.0, 62.0, 30.0),
        l([Fore, Fore], [0.0, 0.0, -6.0], [-6.0, -170.0, -4.0], 56.0, 62.0, 25.0),
        l([Fore, Fore], [0.0, -150.0, 0.0], [0.0, -345.0, 0.0], 62.0, 41.0, 25.0),
        // Palm: two sheets of bones side by side, ball of the thumb.
        l([Hand, Hand], [16.0, 0.0, 0.0], [38.0, -86.0, 2.0], 31.0, 24.0, 16.0),
        l([Hand, Hand], [-14.0, 0.0, 0.0], [-34.0, -90.0, 2.0], 31.0, 25.0, 16.0),
        l([Hand, Hand], [0.0, -10.0, 0.0], [2.0, -94.0, 3.0], 31.0, 26.0, 16.0),
        l([Hand, Hand], [-22.0, -14.0, -12.0], [-46.0, -52.0, -16.0], 20.0, 19.0, 14.0),
        // Thigh.
        l([Thigh, Thigh], [0.0, -20.0, 25.0], [0.0, -330.0, 5.0], 108.0, 74.0, 40.0),
        l([Thigh, Shin], [0.0, -60.0, -45.0], [0.0, -60.0, -36.0], 98.0, 50.0, 30.0),
        // Shin and calf.
        l([Shin, Shin], [0.0, 0.0, 8.0], [0.0, -285.0, 0.0], 62.0, 36.0, 25.0),
        l([Shin, Foot], [0.0, -90.0, -26.0], [0.0, 0.0, -36.0], 56.0, 26.0, 25.0),
        // Foot: heel, outer and inner beam.
        e(Foot, [0.0, -44.0, -44.0], [33.0, 31.0, 42.0], [0.0, 0.0], 18.0),
        l([Foot, Foot], [14.0, -24.0, -10.0], [30.0, -56.0, 112.0], 36.0, 20.0, 18.0),
        l([Foot, Foot], [-12.0, -20.0, -6.0], [-14.0, -52.0, 118.0], 38.0, 23.0, 18.0),
        l([Foot, Foot], [-14.0, -34.0, 10.0], [-42.0, -52.0, 56.0], 28.0, 23.0, 16.0),
];

const FINGERS: [Digit; 5] = [
        digit([-46.0, -50.0, -14.0], -0.50, [36.0, 26.0, 20.0], [17.0, 13.0]),
        digit([-52.0, -92.0, 2.0], -0.06, [58.0, 40.0, 27.0], [20.0, 16.0]),
        digit([-17.0, -98.0, 4.0], -0.01, [66.0, 46.0, 29.0], [21.0, 17.0]),
        digit([19.0, -96.0, 3.0], 0.03, [62.0, 43.0, 28.0], [20.5, 16.5]),
        digit([51.0, -86.0, 0.0], 0.08, [50.0, 33.0, 25.0], [18.0, 14.5]),
];

const TOES: [Digit; 5] = [
        digit([-40.0, -53.0, 52.0], -0.62, [58.0, 30.0, 24.0], [22.0, 18.5]),
        digit([-24.0, -55.0, 118.0], -0.05, [38.0, 24.0, 19.0], [16.0, 13.5]),
        digit([0.0, -57.0, 122.0], 0.0, [40.0, 25.0, 19.0], [16.0, 13.5]),
        digit([22.0, -59.0, 116.0], 0.05, [38.0, 23.0, 18.0], [15.0, 13.0]),
        digit([42.0, -60.0, 104.0], 0.12, [33.0, 20.0, 17.0], [14.0, 12.0]),
];

/// What a kind is beside a gorilla: everything is a share of its measure,
/// unless it is said to be millimetres.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub head: &'static Head,
    /// How big the skull is beside the gorilla's, for the neck.
    pub skull: f32,
    /// Hip to shoulder, in millimetres.
    pub trunk: f32,
    /// Trunk across and deep.
    pub wide: f32,
    pub deep: f32,
    /// Lengths of upper arm, forearm, thigh and shin, in millimetres, and how
    /// thick each is.
    pub long: [f32; 4],
    pub thick: [f32; 4],
    pub neck: f32,
    /// The throat under the chin, beside the rest of the neck.
    pub throat: f32,
    /// Palm: length and width; fingers: length, thickness; the thumb's length.
    pub hand: [f32; 5],
    pub foot: [f32; 5],
    /// Length and both thicknesses in millimetres.
    pub tail: Option<[f32; 3]>,
    /// Flesh no gorilla has, in millimetres.
    pub more: &'static [Flesh],
}

impl Shape {
    pub const GORILLA: Self = Self {
        head: &super::head::GORILLA,
        skull: 1.0,
        trunk: 820.0,
        wide: 1.07,
        deep: 1.0,
        long: [420.0, 350.0, 365.0, 300.0],
        thick: [1.24, 1.26, 1.20, 1.14],
        neck: 1.05,
        throat: 0.74,
        hand: [1.0; 5],
        foot: [1.0; 5],
        tail: None,
        more: &[],
    };

    /// How a place on a bone of the gorilla moves.
    fn at(&self, on: On, p: Vec3) -> Vec3 {
        let limb = |i: usize| vec3(self.thick[i], self.long[i] / Self::GORILLA.long[i], self.thick[i]);
        p * match on {
            Pelvis | Chest => vec3(self.wide, self.trunk / 765.0, self.deep),
            Skull => Vec3::splat(self.skull),
            Upper => limb(0),
            Fore => limb(1),
            Thigh => limb(2),
            Shin => limb(3),
            Hand => vec3(self.hand[1], self.hand[0], self.hand[1]),
            Foot => vec3(self.foot[1], self.foot[1], self.foot[0]),
            Tail => Vec3::ONE,
        }
    }

    fn girth(&self, on: On) -> f32 {
        match on {
            Pelvis | Chest => (self.wide + self.deep) * 0.5,
            Skull => self.neck,
            Upper => self.thick[0],
            Fore => self.thick[1],
            Thigh => self.thick[2],
            Shin => self.thick[3],
            Hand => self.hand[1],
            Foot => self.foot[1],
            Tail => 1.0,
        }
    }

    #[must_use]
    pub fn build(&self) -> Build {
        let flesh = FLESH
            .iter()
            .map(|f| match *f {
                Flesh::Limb { on, at, thick, soft } => {
                    let throat = if at[0][2] > 100.0 { self.throat } else { 1.0 };
                    let neck = if on[1] == Skull { self.neck * throat } else { self.girth(on[0]) };
                    Flesh::Limb { on, at: [self.at(on[0], at[0]), self.at(on[1], at[1])], thick: [thick[0] * neck, thick[1] * self.girth(on[1])], soft: soft * self.girth(on[1]) }
                }
                Flesh::Egg { on, at, size, turn, soft } => Flesh::Egg { on, at: self.at(on, at), size: self.at(on, size), turn, soft: soft * self.girth(on) },
            })
            .chain(self.more.iter().copied())
            .collect();
        let digits = |all: [Digit; 5], on: On, [_, _, long, thick, thumb]: [f32; 5]| {
            let mut i = 0;
            all.map(|d| {
                let k = if i == 0 { thumb } else { long };
                i += 1;
                Digit { root: self.at(on, d.root), lean: d.lean, long: d.long.map(|l| l * k), thick: d.thick.map(|t| t * thick) }
            })
        };
        Build {
            head: self.head,
            nape: vec3(0.0, -20.0, -150.0) * self.skull,
            loin: 0.39 * self.trunk,
            shoulder: self.at(Chest, vec3(205.0, 765.0, 20.0)),
            hip: self.at(Pelvis, vec3(105.0, 0.0, 0.0)),
            long: self.long,
            flesh,
            fingers: digits(FINGERS, Hand, self.hand),
            toes: digits(TOES, Foot, self.foot),
            heel: 77.0 * self.foot[1],
            size: self.trunk / 765.0,
            tail: self.tail,
        }
    }

    /// A grown male chimpanzee.
    pub const CHIMPANZEE: Self = Self {
        head: &super::head::CHIMPANZEE,
        skull: 0.70,
        trunk: 510.0,
        wide: 0.63,
        deep: 0.62,
        long: [305.0, 285.0, 298.0, 248.0],
        thick: [0.64, 0.68, 0.72, 0.74],
        neck: 0.58,
        throat: 1.0,
        hand: [0.98, 0.76, 1.12, 0.76, 0.95],
        foot: [0.84, 0.78, 0.95, 0.80, 0.90],
        tail: None,
        more: &[],
    };

    /// A grown male orangutan: arms and hands long, legs short, a sac under
    /// the throat.
    pub const ORANGUTAN: Self = Self {
        head: &super::head::ORANGUTAN,
        skull: 0.80,
        trunk: 620.0,
        wide: 0.84,
        deep: 0.78,
        long: [365.0, 370.0, 272.0, 245.0],
        thick: [0.72, 0.76, 0.70, 0.72],
        neck: 0.78,
        throat: 1.0,
        hand: [1.08, 0.82, 1.38, 0.80, 0.75],
        foot: [0.95, 0.76, 1.75, 0.84, 0.62],
        tail: None,
        more: &[e(Chest, [0.0, 445.0, 130.0], [130.0, 95.0, 80.0], [0.3, 0.0], 40.0)],
    };

    /// A white-handed gibbon: arms longer than all the rest.
    pub const GIBBON: Self = Self {
        head: &super::head::GIBBON,
        skull: 0.40,
        trunk: 290.0,
        wide: 0.32,
        deep: 0.29,
        long: [228.0, 262.0, 205.0, 180.0],
        thick: [0.24, 0.24, 0.28, 0.25],
        neck: 0.28,
        throat: 1.0,
        hand: [0.62, 0.30, 0.98, 0.34, 0.95],
        foot: [0.50, 0.32, 0.85, 0.35, 0.95],
        tail: None,
        more: &[],
    };

    /// A grown male mandrill: a heavy chest on four even legs, a stump of a
    /// tail.
    pub const MANDRILL: Self = Self {
        head: &super::head::MANDRILL,
        skull: 0.66,
        trunk: 508.0,
        wide: 0.47,
        deep: 0.50,
        long: [240.0, 255.0, 255.0, 235.0],
        thick: [0.50, 0.50, 0.59, 0.52],
        neck: 0.50,
        throat: 1.0,
        hand: [0.66, 0.50, 0.62, 0.52, 0.65],
        foot: [0.66, 0.50, 0.85, 0.52, 0.70],
        tail: Some([85.0, 14.0, 8.0]),
        more: &[],
    };

    /// A Japanese macaque.
    pub const MACAQUE: Self = Self {
        head: &super::head::MACAQUE,
        skull: 0.50,
        trunk: 435.0,
        wide: 0.48,
        deep: 0.42,
        long: [168.0, 170.0, 190.0, 172.0],
        thick: [0.36, 0.36, 0.48, 0.39],
        neck: 0.36,
        throat: 1.0,
        hand: [0.45, 0.38, 0.50, 0.38, 0.55],
        foot: [0.50, 0.38, 0.75, 0.38, 0.60],
        tail: Some([85.0, 10.0, 6.0]),
        more: &[],
    };

    /// A white-faced capuchin with its long gripping tail.
    pub const CAPUCHIN: Self = Self {
        head: &super::head::CAPUCHIN,
        skull: 0.36,
        trunk: 268.0,
        wide: 0.26,
        deep: 0.26,
        long: [108.0, 108.0, 136.0, 130.0],
        thick: [0.23, 0.23, 0.33, 0.27],
        neck: 0.29,
        throat: 1.0,
        hand: [0.31, 0.26, 0.44, 0.25, 0.50],
        foot: [0.38, 0.26, 0.62, 0.26, 0.55],
        tail: Some([450.0, 15.0, 8.0]),
        more: &[],
    };
}

/// On its knuckles and flat feet, one hand and one foot a little ahead: how
/// far the eyes are over and before the shoulders, in lengths of the trunk,
/// and how far the back is arched.
#[must_use]
pub fn on_knuckles(b: &Build, eyes: [f32; 2], nod: f32, arch: f32) -> Stance {
    stands(b, eyes, nod, arch, false)
}

/// On flat fingers and feet, as monkeys go.
#[must_use]
pub fn on_palms(b: &Build, eyes: [f32; 2], nod: f32, arch: f32) -> Stance {
    stands(b, eyes, nod, arch, true)
}

fn stands(b: &Build, eyes: [f32; 2], nod: f32, arch: f32, palms: bool) -> Stance {
    let [upper, fore, thigh, shin] = b.long;
    let (arm, leg, trunk) = (upper + fore, thigh + shin, b.shoulder.y);
    // Knuckles and the bones under the wrist.
    let wrist = -b.fingers[2].root.y + if palms { 0.28 } else { 0.62 } * b.fingers[2].long[0] + 0.9 * b.fingers[2].thick[0];
    let hips = if palms { 0.88 } else { 0.92 } * leg + b.heel;
    let shoulders = 0.925 * arm + wrist;
    let rise = ((shoulders - hips) / trunk).clamp(-0.5, 0.7).asin();
    let ahead = trunk * rise.cos();
    let pitch = |up: f32| Quat::from_rotation_x(std::f32::consts::FRAC_PI_2 - up);
    let hand = |x: f32, z: f32, turn: f32| Reach {
        at: vec3(x, wrist, z),
        turn: Quat::from_rotation_y(turn),
        bend: vec3(0.35, 0.0, -1.0),
        curl: if palms { [1.25, 1.52, 1.42] } else { [0.95, -1.52, -2.55] },
        thumb: if palms { [0.9, 1.3, 1.4] } else { [-0.25, -0.5, -0.7] },
    };
    let foot = |x: f32, z: f32, turn: f32| Reach {
        at: vec3(x, b.heel, z),
        turn: Quat::from_rotation_y(turn),
        bend: vec3(0.25, 0.0, 1.0),
        curl: [0.03, -0.12, -0.35],
        thumb: [0.03, -0.10, -0.25],
    };
    let (out, hip) = (b.shoulder.x, b.hip.x);
    Stance {
        hips: vec3(0.0, hips, 0.0),
        pelvis: pitch(rise + 0.61 * arch),
        chest: pitch(rise - 0.39 * arch),
        eyes: vec3(0.0, shoulders + eyes[0] * trunk, ahead + eyes[1] * trunk),
        head: Quat::from_rotation_x(nod),
        hands: [hand(0.83 * out, ahead + 0.05 * arm, 0.10), hand(0.90 * out, ahead - 0.15 * arm, 0.05)],
        feet: [foot(1.33 * hip, -0.105 * leg, 0.30), foot(1.43 * hip, 0.135 * leg, 0.35)],
        tail: b.tail.map(|[long, ..]| {
            // The long ones down behind and up again in a hook, a stump upright.
            let root = vec3(0.0, hips, 0.0) + pitch(rise + 0.61 * arch) * vec3(0.0, -0.04, -0.13) * trunk;
            let way = if long > trunk { [vec3(0.0, 0.0, -0.32), vec3(0.06, -0.50, -0.50), vec3(0.10, -0.42, -0.80)] } else { [vec3(0.0, 0.35, -0.25), vec3(0.02, 0.75, -0.40), vec3(0.03, 1.0, -0.35)] };
            [root, root + way[0] * long, root + way[1] * long, root + way[2] * long]
        }),
    }
}

/// Seated, knees up, the hands hanging over them, the back as round as `hunch`.
#[must_use]
pub fn sits(b: &Build, eyes: [f32; 2], nod: f32, hunch: f32) -> Stance {
    let [_, fore, thigh, shin] = b.long;
    let (leg, trunk, hip) = (thigh + shin, b.shoulder.y, b.hip.x);
    let hips = vec3(0.0, 0.19 * trunk, 0.0);
    let bend = vec3(0.55, 1.0, 0.25);
    let foot = |out: f32, ahead: f32| Reach { at: vec3(out * hip, b.heel, ahead * leg), turn: Quat::from_rotation_y(0.45), bend, curl: [0.0, -0.18, -0.45], thumb: [0.0, -0.15, -0.3] };
    let feet = [foot(2.0, 0.47), foot(1.8, 0.55)];
    let hands = [0usize, 1].map(|s| {
        let joint = knee(hips + b.hip, feet[s].at, [thigh, shin], bend);
        let (up, ahead) = if s == 0 { (0.16, 0.10) } else { (0.05, 0.22) };
        Reach {
            at: joint + vec3(-0.10 * fore, up * fore, ahead * fore) + vec3(0.0, 40.0 * b.size, 0.0),
            turn: Quat::from_rotation_y(-0.5) * Quat::from_rotation_x(-0.75),
            bend: vec3(0.45, -0.6, -0.55),
            curl: [-0.30, -0.75, -1.15],
            thumb: [-0.2, -0.4, -0.5],
        }
    });
    let (pelvis, lean) = (Quat::from_rotation_x(0.22 - 0.5 * hunch), Quat::from_rotation_x(0.22 + hunch));
    let top = hips + pelvis * vec3(0.0, b.loin, 0.0) + lean * vec3(0.0, trunk - b.loin, 0.0);
    Stance {
        hips,
        pelvis,
        chest: lean,
        eyes: top + vec3(0.0, eyes[0], eyes[1]) * trunk,
        head: Quat::from_rotation_x(nod),
        hands,
        feet,
        tail: b.tail.map(|[long, ..]| {
            let root = hips + vec3(0.0, 0.02, -0.16) * trunk;
            [root, root + vec3(0.1, -0.1, -0.4) * long, root + vec3(0.2, -0.12, -0.7) * long, root + vec3(0.4, -0.12, -0.9) * long]
        }),
    }
}

/// How thick the bough is that a hanging animal holds, in millimetres.
pub const BOUGH: f32 = 24.0;

/// Hanging by its hands from a bough that runs along `x`, legs drawn up. The
/// second is a place on the middle of the bough.
#[must_use]
pub fn hangs(b: &Build, eyes: [f32; 2], nod: f32) -> (Stance, Vec3) {
    let [upper, fore, thigh, shin] = b.long;
    let (arm, leg, trunk) = (upper + fore, thigh + shin, b.shoulder.y);
    let hips = vec3(0.0, 1350.0, 0.0);
    let lean = Quat::from_rotation_x(0.10);
    let top = hips + lean * vec3(0.0, trunk, 0.0);
    let high = top.y + 0.93 * arm;
    let hand = |out: f32| Reach {
        at: vec3(b.shoulder.x + out * arm, high, 0.05 * arm),
        turn: Quat::from_rotation_x(std::f32::consts::PI),
        bend: vec3(1.0, 0.0, -0.5),
        curl: [-0.35, -1.75, -3.0],
        thumb: [-0.4, -0.9, -1.3],
    };
    let foot = |out: f32, down: f32, ahead: f32| Reach {
        at: hips + vec3(out * b.hip.x, -down * leg, ahead * leg),
        turn: Quat::from_rotation_x(0.75),
        bend: vec3(0.45, 0.2, 1.0),
        curl: [-0.35, -0.8, -1.2],
        thumb: [-0.3, -0.6, -0.9],
    };
    let palm = -b.fingers[2].root.y;
    let bough = vec3(0.0, high + palm + 0.5 * b.fingers[2].long[0], 0.05 * arm + BOUGH + b.fingers[2].thick[0]);
    (
        Stance {
            hips,
            pelvis: Quat::from_rotation_x(-0.05),
            chest: lean,
            eyes: top + vec3(0.0, eyes[0], eyes[1]) * trunk,
            head: Quat::from_rotation_x(nod),
            hands: [hand(0.30), hand(0.02)],
            feet: [foot(1.6, 0.62, 0.34), foot(1.4, 0.74, 0.20)],
            tail: None,
        },
        bough,
    )
}
