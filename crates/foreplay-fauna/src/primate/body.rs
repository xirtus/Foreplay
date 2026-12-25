//! The body of an ape or a monkey: bones that take a pose, and flesh that
//! hangs on them and stretches from one to the next.
//!
//! Millimetres, `y` up, `z` ahead, `x` out to the left of the animal. The trunk
//! is laid out upright: its own nought lies between the hips, `z` is the
//! belly's side. Limbs hang down along their own `-y` with `z` ahead; a hand
//! has its back ahead, a foot its toes.

use super::head::Head;
use crate::shape::{egg, join, limb};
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
}

/// Bones of one side, or of the middle.
const BONES: usize = 9;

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
#[derive(Clone, Copy, Debug)]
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
    pub flesh: &'static [Flesh],
    pub fingers: [Digit; 5],
    pub toes: [Digit; 5],
    /// Ankle over the sole.
    pub heel: f32,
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
}

/// One animal in one pose.
pub struct Body {
    pub build: Build,
    /// Of the left and of the right side, the right one mirrored.
    pub bones: [[Frame; BONES]; 2],
    masses: [Vec<Mass>; 2],
    /// Fingers, then toes.
    pub rays: [[[Ray; 5]; 2]; 2],
}

/// The other side.
#[must_use]
pub fn mirror(p: Vec3) -> Vec3 {
    vec3(-p.x, p.y, p.z)
}

fn flip(q: Quat) -> Quat {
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
                    for k in 0..3 {
                        let turn = base * Quat::from_rotation_x(-curl[k] - own);
                        joints[k + 1] = joints[k] + turn * Vec3::NEG_Y * d.long[k];
                        back = turn * Vec3::Z;
                    }
                    Ray { joints: joints.map(|p| f.put(p)), thick: d.thick, back: f.turn * back }
                })
            })
        });
        Self { build, bones, masses, rays }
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
            let mut one = limb(p, a, b, t0 * 0.98, t0 * 0.95);
            one = join(one, limb(p, b, c, mid * 1.02, mid), 5.0);
            one = join(one, limb(p, c, e, t1 * 1.02, t1 * 0.88), 4.0);
            // Knuckles, and a pad under the tip.
            one = join(one, (p - b).length() - t0 * 1.10, 7.0);
            one = join(one, (p - c).length() - mid * 1.08, 6.0);
            one = join(one, (p - c.lerp(e, 0.75) + r.back * t1 * 0.28).length() - t1 * 0.86, 4.0);
            // The bed of the nail.
            let way = (e - c).normalize_or(Vec3::Y);
            let q = p - e.lerp(c, 0.12) - r.back * t1 * 0.62;
            let lift = q.dot(r.back) + 0.22 * (q.dot(way.cross(r.back))).powi(2) / t1;
            let along = q.dot(way).abs() - t1 * 0.72;
            one = join(one, lift.max(along).max(q.length() - t1 * 1.05), 1.2);
            d = join(d, one, 3.0);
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
            if least < d + 9.0 {
                d = join(d, if least > 60.0 { least } else { self.digits(side, foot, p) }, 9.0);
            }
        }
        d
    }

    /// Distance to the skin.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let q = self.bone(0, On::Head).own(p);
        let least = q.length() - 330.0;
        let mut d = if least > 60.0 { least } else { self.build.head.far(q) };
        d = self.half(0, p, d);
        self.half(1, mirror(p), d)
    }

    /// How near each bone's flesh is, as shares that add up to one, and which
    /// side: for coats and skins.
    #[must_use]
    pub fn shares(&self, p: Vec3) -> ([f32; BONES], usize) {
        let mut best = ([0.0; BONES], 0, f32::MAX);
        let q = self.bone(0, On::Head).own(p);
        let head = if q.length() < 330.0 { self.build.head.far(q) } else { f32::MAX };
        for side in 0..2 {
            let p = if side == 0 { p } else { mirror(p) };
            let mut near = [f32::MAX; BONES];
            near[On::Head as usize] = head;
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
                let w = near.map(|d| (-(d - least) / 14.0).exp());
                let sum: f32 = w.iter().sum();
                best = (w.map(|x| x / sum), side, least);
            }
        }
        (best.0, best.1)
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

use On::{Chest, Foot, Fore, Hand, Head as Skull, Pelvis, Shin, Thigh, Upper};

/// A grown male mountain gorilla, after photographs from the side.
pub const GORILLA: Build = Build {
    head: &super::head::GORILLA,
    nape: vec3(0.0, -20.0, -150.0),
    loin: 300.0,
    shoulder: vec3(205.0, 765.0, 20.0),
    hip: vec3(105.0, 0.0, 0.0),
    long: [420.0, 350.0, 365.0, 300.0],
    flesh: &[
        // Rump and loins.
        e(Pelvis, [0.0, 110.0, -30.0], [150.0, 190.0, 125.0], [0.0, 0.0], 1.0),
        l([Pelvis, Thigh], [70.0, 20.0, -70.0], [10.0, -120.0, -40.0], 105.0, 100.0, 40.0),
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
    ],
    fingers: [
        digit([-46.0, -50.0, -14.0], -0.50, [36.0, 26.0, 20.0], [17.0, 13.0]),
        digit([-52.0, -92.0, 2.0], -0.06, [58.0, 40.0, 27.0], [20.0, 16.0]),
        digit([-17.0, -98.0, 4.0], -0.01, [66.0, 46.0, 29.0], [21.0, 17.0]),
        digit([19.0, -96.0, 3.0], 0.03, [62.0, 43.0, 28.0], [20.5, 16.5]),
        digit([51.0, -86.0, 0.0], 0.08, [50.0, 33.0, 25.0], [18.0, 14.5]),
    ],
    toes: [
        digit([-40.0, -53.0, 52.0], -0.62, [58.0, 30.0, 24.0], [22.0, 18.5]),
        digit([-24.0, -55.0, 118.0], -0.05, [38.0, 24.0, 19.0], [16.0, 13.5]),
        digit([0.0, -57.0, 122.0], 0.0, [40.0, 25.0, 19.0], [16.0, 13.5]),
        digit([22.0, -59.0, 116.0], 0.05, [38.0, 23.0, 18.0], [15.0, 13.0]),
        digit([42.0, -60.0, 104.0], 0.12, [33.0, 20.0, 17.0], [14.0, 12.0]),
    ],
    heel: 75.0,
};

/// On its knuckles and flat feet, one hand and one foot a little ahead.
#[must_use]
pub fn gorilla_stands() -> Stance {
    let pitch = |up: f32| Quat::from_rotation_x((90.0 - up).to_radians());
    let hand = |x: f32, z: f32, turn: f32| Reach {
        at: vec3(x, 146.0, z),
        turn: Quat::from_rotation_y(turn),
        bend: vec3(0.35, 0.0, -1.0),
        curl: [0.95, -1.52, -2.55],
        thumb: [-0.25, -0.5, -0.7],
    };
    let foot = |x: f32, z: f32, turn: f32| Reach {
        at: vec3(x, 77.0, z),
        turn: Quat::from_rotation_y(turn),
        bend: vec3(0.25, 0.0, 1.0),
        curl: [0.03, -0.12, -0.35],
        thumb: [0.03, -0.10, -0.25],
    };
    Stance {
        hips: vec3(0.0, 690.0, 0.0),
        pelvis: pitch(8.0),
        chest: pitch(14.0),
        eyes: vec3(0.0, 1035.0, 1015.0),
        head: Quat::from_rotation_x(0.10),
        hands: [hand(170.0, 800.0, 0.10), hand(185.0, 640.0, 0.05)],
        feet: [foot(140.0, -70.0, 0.30), foot(150.0, 90.0, 0.35)],
    }
}
