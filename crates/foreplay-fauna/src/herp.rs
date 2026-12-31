//! Reptiles and amphibians on four legs, each from one table: rings round the
//! body read off a sharp photograph from the side, joints, toes, eyes, and the
//! rule of its skin. The crocodiles have a module of their own.
//!
//! A [`Kind`] is one distance ([`Kind::far`]), one dye ([`Kind::dye`]) and one
//! relief ([`Kind::grain`]) over the resting animal, so a picture can ask for
//! them as close as it likes; [`Kind::plan`] gives it bones, muscles, organs
//! and gaits like any other walker's.

pub mod furred;
pub mod wing;
pub mod kinds;
pub mod swims;

use crate::coat::{Skin, smooth};
use crate::flesh::{Body, Vertex};
use crate::gait::Pose;
use crate::plan::{Bone, Flesh, Gait, Limb, Plan, bone};
use crate::shape::{cut, join, limb, nets};
use crate::wild_coat::Wild;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::sync::OnceLock;

/// The first bone of a tail that is not [`bone::TAIL`].
pub(crate) const REST: usize = 27;

/// Fingers or toes of one foot.
#[derive(Clone, Copy, Debug)]
pub struct Toes {
    /// How long each is, from the inner one, and which way it points: 0
    /// straight on, more is outward, in turns of the whole foot.
    pub each: &'static [[f32; 2]],
    pub thick: f32,
    /// How long a claw is; 0 for none.
    pub claw: f32,
    /// How far out a web reaches between them, 0 to 1.
    pub web: f32,
}

/// All lengths are in points of the photograph: along it, down it, and half
/// widths out of it.
#[derive(Debug)]
pub struct Kind {
    pub name: &'static str,
    pub who: AnimalEye,
    /// Metres a point, the height of the ground, the point that is the middle,
    /// and 1 if it looks to the right there, -1 to the left.
    pub scale: f32,
    pub ground: f32,
    pub zero: f32,
    pub way: f32,
    /// Rings from the snout to the end: where, its top, its underside, half
    /// its width, and how boxy: 2 is an oval, more a box.
    pub rings: &'static [[f32; 5]],
    /// Where the bones of the spine meet: skull, nape, neck, chest, loin,
    /// pelvis; and those of the tail behind it, if it has one.
    pub spine: [f32; 6],
    pub tail: Option<[f32; 6]>,
    /// Shoulder, elbow, wrist, knuckles, tip; and hip, knee, ankle and so on.
    pub joints: [[[f32; 3]; 5]; 2],
    pub thick: [[f32; 5]; 2],
    pub toes: [Toes; 2],
    pub eye: [f32; 3],
    pub ball: f32,
    pub gaze: Vec3,
    /// Half of the opening between the lids, along and up, over the ball.
    pub open: Vec2,
    /// How far the lids stand off the ball, over its radius; 1 for none.
    pub lid: f32,
    pub nostril: [f32; 4],
    /// The line of the mouth from the front to its corner.
    pub mouth: &'static [[f32; 2]],
    /// How soft the legs run into the body.
    pub soft: f32,
    pub mass: f32,
    pub shape: fn(&Kind, Vec3, f32) -> f32,
    pub dye: fn(&Kind, &At) -> Dye,
    /// Height of its scales, warts and folds, in metres.
    pub grain: fn(&Kind, &At) -> f32,
    /// One that folds its legs flat against itself and throws them straight: its
    /// skin is grown in parts, so that none sticks to the part it lies on.
    pub apart: Option<Apart>,
}

/// The parts of a skin that lie on each other at rest.
#[derive(Clone, Copy, Debug)]
pub struct Apart {
    /// [`Kind::shape`] without legs.
    pub trunk: fn(&Kind, Vec3, f32) -> f32,
    /// What swells on hind thigh (0) and calf (1).
    pub swell: fn(&Kind, usize, Vec3) -> f32,
}

/// A place on one of them.
#[derive(Clone, Copy, Debug)]
pub struct At {
    /// In metres.
    pub p: Vec3,
    /// In points of its photograph.
    pub q: Vec3,
    /// 1 on the back, -1 under the belly.
    pub v: f32,
    /// 0 on the trunk, 1 on a leg; which pair; and how far down it, 0 to 4.
    pub leg: f32,
    pub hind: bool,
    pub down: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Dye {
    pub colour: Vec3,
    pub wet: f32,
    /// How much light goes through: fins and gills.
    pub thin: f32,
    /// How long its hairs are, in metres; 0 for bare skin.
    pub fur: f32,
}

/// A row of a table at `x`, eased between its rows. The first number of each
/// row is its place; they may go up or down.
pub(crate) fn along<const N: usize>(rows: &[[f32; N]], x: f32) -> [f32; N] {
    let up = rows[rows.len() - 1][0] > rows[0][0];
    let k = rows
        .windows(2)
        .position(|w| if up { x <= w[1][0] } else { x >= w[1][0] })
        .unwrap_or(rows.len() - 2);
    let (a, b) = (&rows[k], &rows[k + 1]);
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    let before = &rows[k.saturating_sub(1)];
    let after = &rows[(k + 2).min(rows.len() - 1)];
    let mut out = [0.0; N];
    out[0] = x;
    for i in 1..N {
        // A curve through all rows that never swings past them.
        let long = b[0] - a[0];
        let here = (b[i] - a[i]) / long;
        let lean = |l: &[f32; N], r: &[f32; N], other: f32| {
            let there = if (r[0] - l[0]).abs() < 1e-6 { here } else { (r[i] - l[i]) / (r[0] - l[0]) };
            if there * here <= 0.0 || other * here <= 0.0 { 0.0 } else { there.abs().min(2.5 * here.abs()) * here.signum() }
        };
        let first = if k == 0 { 1.4 * here } else { lean(before, b, (a[i] - before[i]) / (a[0] - before[0])) };
        let last = if k + 2 >= rows.len() { here } else { lean(a, after, (after[i] - b[i]) / (after[0] - b[0])) };
        let (t2, t3) = (t * t, t * t * t);
        out[i] = a[i] * (2.0 * t3 - 3.0 * t2 + 1.0)
            + b[i] * (3.0 * t2 - 2.0 * t3)
            + long * (first * (t3 - 2.0 * t2 + t) + last * (t3 - t2));
    }
    out
}

/// How far `q`, in points, is from a body of rings; and how high in its ring
/// it lies, -1 to 1.
pub(crate) fn loft(rows: &[[f32; 5]], q: Vec3) -> (f32, f32) {
    let (a, b) = (rows[0][0], rows[rows.len() - 1][0]);
    let x = q.x.clamp(a.min(b), a.max(b));
    let [_, top, low, wide, n] = along(rows, x);
    let h = (0.5 * (low - top)).max(0.3);
    let w = wide.max(0.3);
    let (u, v) = (q.z.abs() / w, (0.5 * (low + top) - q.y) / h);
    let (au, av) = (u.max(1e-4), v.abs().max(1e-4));
    let r = (au.powf(n) + av.powf(n)).powf(1.0 / n);
    let k = r.powf(1.0 - n);
    let lean = vec2(k * au.powf(n - 1.0) / w, k * av.powf(n - 1.0) / h).length();
    let d = ((r - 1.0) / lean.max(1e-4)).max(-w.min(h));
    let over = (q.x - x).abs();
    let d = if over > 0.0 { vec2(d.max(0.0), over).length() } else { d };
    (d, v.clamp(-1.0, 1.0))
}

/// How near `p` is to a line of points, and how far along it, in pieces.
pub(crate) fn line(way: &[Vec2], p: Vec2) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0);
    for (i, w) in way.windows(2).enumerate() {
        let d = w[1] - w[0];
        let t = ((p - w[0]).dot(d) / d.length_squared()).clamp(0.0, 1.0);
        let far = (w[0] + d * t).distance(p);
        if far < best.0 {
            best = (far, i as f32 + t);
        }
    }
    best
}

/// One finger: its root, its knuckle, its end, and the end of its claw.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Digit {
    pub bends: [Vec3; 4],
    pub thick: f32,
}

impl Kind {
    /// From points of the photograph to metres, on its left side.
    #[must_use]
    pub fn put(&self, q: Vec3) -> Vec3 {
        vec3(q.z, self.ground - q.y, (q.x - self.zero) * self.way) * self.scale
    }

    /// And back.
    #[must_use]
    pub fn back(&self, p: Vec3) -> Vec3 {
        let p = p / self.scale;
        vec3(self.zero + p.z * self.way, self.ground - p.y, p.x)
    }

    /// Fingers of a front foot, toes of a hind one, on its left.
    pub(crate) fn digits(&self, hind: usize) -> Vec<Digit> {
        let t = &self.toes[hind];
        let j = self.joints[hind].map(|j| Vec3::from_array(j));
        let sole = self.ground - t.thick * 0.80;
        let ahead = vec3(j[4].x - j[3].x, 0.0, j[4].z - j[3].z).normalize();
        let side = vec3(0.0, 0.0, 1.0);
        let side = (side - ahead * side.dot(ahead)).normalize_or(vec3(-self.way * ahead.z.signum(), 0.0, 0.0));
        let root = self.thick[hind][3];
        let many = t.each.len() as f32;
        t.each
            .iter()
            .enumerate()
            .map(|(i, &[long, turn])| {
                let a = turn * std::f32::consts::TAU;
                let way = ahead * a.cos() + side * a.sin();
                let out = side * (i as f32 / (many - 1.0) - 0.5) * 1.5 * root;
                let from = vec3(j[3].x, j[3].y, j[3].z) + out;
                let end = from + way * long;
                let knee = from.lerp(end, 0.45);
                if self.ground - j[4].y > 60.0 {
                    // One in the air points its toes.
                    let drop = vec3(0.0, (j[4].y - j[3].y) * long / t.each[2][0], 0.0);
                    return Digit { bends: [from, knee + 0.5 * drop, end + drop, end + drop + way * t.claw], thick: t.thick };
                }
                let knee = vec3(knee.x, sole - 0.55 * t.thick - 0.05 * long, knee.z);
                let end = vec3(end.x, sole + 0.1 * t.thick, end.z);
                let claw = end + way * t.claw + vec3(0.0, 0.30 * t.thick, 0.0);
                Digit { bends: [from, knee, end, claw], thick: t.thick }
            })
            .collect()
    }

    fn fingers(&self) -> &'static [Vec<Digit>; 2] {
        static ALL: OnceLock<Vec<(&'static str, [Vec<Digit>; 2])>> = OnceLock::new();
        let all = ALL.get_or_init(|| kinds::ALL.iter().map(|k| (k.name, [k.digits(0), k.digits(1)])).collect());
        &all.iter().find(|k| k.0 == self.name).expect("it is in the list").1
    }

    /// The trunk, the legs and what lies nearest; all in points.
    fn parts(&self, q: Vec3) -> (f32, f32, At) {
        let m = vec3(q.x, q.y, q.z.abs());
        let (trunk, v) = loft(self.rings, m);
        let mut legs = f32::MAX;
        let mut at = At { p: Vec3::ZERO, q, v, leg: 0.0, hind: false, down: 0.0 };
        for hind in 0..2 {
            let j = self.joints[hind].map(Vec3::from_array);
            let r = self.thick[hind];
            let reach = j[0].distance(j[1]).max(j[1].distance(j[2])) + 2.0 * self.toes[hind].each.get(2).map_or(0.0, |t| t[0]) + 80.0;
            let middle = j[1].distance(m).min(j[3].distance(m)) - reach;
            if middle > legs.min(trunk.max(0.0) + 40.0) + 60.0 {
                continue;
            }
            let mut leg = f32::MAX;
            for k in 0..3 {
                let d = limb(m, j[k], j[k + 1], r[k], r[k + 1]);
                if d < leg {
                    let way = j[k + 1] - j[k];
                    let t = ((m - j[k]).dot(way) / way.length_squared()).clamp(0.0, 1.0);
                    if d < legs {
                        (at.hind, at.down) = (hind == 1, k as f32 + t);
                    }
                }
                leg = join(leg, d, 0.6 * r[k + 1]);
            }
            let toes = &self.toes[hind];
            // Far from the foot its toes count as one ball.
            let long = toes.each.iter().map(|e| e[0]).fold(0.0, f32::max) + 2.0 * r[3];
            let ball = m.distance(j[3]) - long;
            if ball > 0.35 * long {
                legs = legs.min(leg).min(ball + 0.3 * long);
                continue;
            }
            for (i, d) in self.fingers()[hind].iter().enumerate() {
                let one = join(
                    limb(m, d.bends[0], d.bends[1], d.thick * 1.05, d.thick),
                    limb(m, d.bends[1], d.bends[2], d.thick, d.thick * 0.72),
                    0.6 * d.thick,
                );
                if one < leg && one < legs {
                    (at.hind, at.down) = (hind == 1, 3.0 + 0.9 * ((m - d.bends[0]).length() / toes.each[i][0]).min(1.0));
                }
                leg = join(leg, one, 0.7 * d.thick);
            }
            if toes.web > 0.0 {
                for w in self.fingers()[hind].windows(2) {
                    let [a, b] = [&w[0], &w[1]];
                    let end = |d: &Digit| d.bends[0].lerp(d.bends[2], toes.web);
                    let flat = tri(m, [a.bends[0].lerp(b.bends[0], 0.5), end(a), end(b)]);
                    leg = join(leg, flat - 0.10 * a.thick - 0.6, 0.3 * a.thick);
                }
            }
            legs = legs.min(leg);
        }
        at.leg = smooth(-0.35, 0.35, (trunk - legs) / self.soft.max(1.0));
        (trunk, legs, at)
    }

    /// How it swims, for those that do.
    #[must_use]
    pub fn water(&self) -> Option<&'static foreplay_motion::animal::water::Way> {
        (self.who == AnimalEye::Axolotl).then_some(&foreplay_motion::animal::water::AXOLOTL)
    }

    /// Where a place is on it.
    #[must_use]
    pub fn at(&self, p: Vec3) -> At {
        At { p, ..self.parts(self.back(p)).2 }
    }

    /// How far a place is from its skin, in metres.
    #[must_use]
    pub fn far(&self, p: Vec3) -> f32 {
        let q = self.back(p);
        let m = vec3(q.x, q.y, q.z.abs());
        let (trunk, legs, _) = self.parts(q);
        let d = (self.shape)(self, m, trunk);
        if d.min(legs) > 90.0 {
            return d.min(legs) * self.scale;
        }
        self.face(m, join(d, legs, self.soft)) * self.scale
    }

    /// The same without its legs, for one whose skin is grown in parts.
    fn far_trunk(&self, p: Vec3, apart: &Apart) -> f32 {
        let q = self.back(p);
        let m = vec3(q.x, q.y, q.z.abs());
        let d = (apart.trunk)(self, m, loft(self.rings, m).0);
        if d > 90.0 { d * self.scale } else { self.face(m, d) * self.scale }
    }

    /// And one piece of one leg on its left: from joint `k` to the next, where the
    /// pieces share a ball; the last is the foot with its toes.
    fn far_piece(&self, p: Vec3, apart: &Apart, hind: usize, k: usize) -> f32 {
        let m = self.back(p);
        let j = self.joints[hind].map(Vec3::from_array);
        let r = self.thick[hind];
        if k < 3 {
            let d = limb(m, j[k], j[k + 1], r[k], r[k + 1]);
            return if hind == 1 && k < 2 { join(d, (apart.swell)(self, k, m), 26.0) } else { d } * self.scale;
        }
        let mut d = m.distance(j[3]) - r[3];
        let fingers = &self.fingers()[hind];
        for f in fingers {
            let one = join(
                limb(m, f.bends[0], f.bends[1], f.thick * 1.05, f.thick),
                limb(m, f.bends[1], f.bends[2], f.thick, f.thick * 0.72),
                0.6 * f.thick,
            );
            d = join(d, one, 0.7 * f.thick);
        }
        let web = self.toes[hind].web;
        for w in fingers.windows(2).filter(|_| web > 0.0) {
            let end = |d: &Digit| d.bends[0].lerp(d.bends[2], web);
            let flat = tri(m, [w[0].bends[0].lerp(w[1].bends[0], 0.5), end(&w[0]), end(&w[1])]);
            d = join(d, flat - 0.10 * w[0].thick - 0.6, 0.3 * w[0].thick);
        }
        d * self.scale
    }

    /// Mouth, nostrils and lids cut into a skin at `d`; all in points.
    fn face(&self, m: Vec3, mut d: f32) -> f32 {
        // The line of the mouth.
        if !self.mouth.is_empty() {
            let way: Vec<Vec2> = self.mouth.iter().map(|p| vec2(p[0], p[1])).collect();
            let (off, t) = line(&way, vec2(m.x, m.y));
            let end = way.len() as f32 - 1.0;
            let much = smooth(end, end - 0.5, t);
            let wide = 0.10 * self.ball + 0.0011 / self.scale * 0.35;
            d += much * 1.5 * wide * (-(off / wide).powi(2)).exp();
        }
        let [x, y, z, r] = self.nostril;
        if r > 0.0 {
            d = cut(d, (m - vec3(x, y, z)).length() - r, 0.5 * r);
        }
        self.lids(m, d)
    }

    /// The skin round the eye: a soft hood over the ball, open in front of it.
    fn lids(&self, m: Vec3, d: f32) -> f32 {
        let e = m - Vec3::from_array(self.eye);
        let r = self.ball;
        if e.length() > 4.0 * r {
            return d;
        }
        // `gaze` is out, up, ahead.
        let look = vec3(self.gaze.z * self.way, -self.gaze.y, self.gaze.x).normalize();
        let up = (Vec3::NEG_Y - look * look.dot(Vec3::NEG_Y)).normalize();
        let side = look.cross(up);
        let (a, b, deep) = (e.dot(side) / r, e.dot(up) / r, e.dot(look) / r);
        let mut d = d;
        if self.lid > 1.0 {
            d = join(d, e.length() - self.lid * r, 0.55 * r);
        }
        // An almond: two arcs that meet at the corners.
        let t = (a / self.open.x).abs();
        let rim = (b.abs() - self.open.y * (1.0 - t.powf(2.2)).max(0.0)).max(t * self.open.x - self.open.x);
        let hole = (rim * r).max(-(deep - 0.15) * r);
        d = cut(d, hole, 0.16 * r);
        cut(d, e.length() - 1.005 * r, 0.03 * r)
    }

    #[must_use]
    pub fn dye(&self, p: Vec3) -> Dye {
        let at = self.at(p);
        let mut dye = (self.dye)(self, &at);
        // Claws.
        let m = vec3(at.q.x, at.q.y, at.q.z.abs());
        let _ = m;
        // The rim of the lids is dark and moist.
        let e = (m - Vec3::from_array(self.eye)).length() / self.ball;
        if self.lid > 1.0 {
            let rim = smooth(1.16, 1.03, e);
            dye.colour *= 1.0 - 0.72 * rim;
            dye.wet = dye.wet.max(rim * 0.9);
        }
        dye
    }

    #[must_use]
    pub fn grain(&self, p: Vec3) -> f32 {
        (self.grain)(self, &self.at(p))
    }

    /// How its relief slopes there: less than a scale round a place it is the
    /// same part of the animal.
    #[must_use]
    pub fn slant(&self, p: Vec3, e: f32) -> Vec3 {
        let at = self.at(p);
        let far = |v: Vec3| {
            let p = p + v;
            (self.grain)(self, &At { p, q: self.back(p), ..at })
        };
        let one = |v: Vec3| (far(v * e) - far(-v * e)) / (2.0 * e);
        vec3(one(Vec3::X), one(Vec3::Y), one(Vec3::Z))
    }

    /// Every claw on both sides: root, end, and how thick it is, in metres.
    #[must_use]
    pub fn claws(&self) -> Vec<([Vec3; 2], f32, usize)> {
        let mut all = Vec::new();
        for hind in 0..2 {
            if self.toes[hind].claw <= 0.0 {
                continue;
            }
            for d in &self.fingers()[hind] {
                for (s, leg) in [(1.0, 2 * hind), (-1.0, 2 * hind + 1)] {
                    let side = vec3(1.0, 1.0, s);
                    let root = d.bends[2].lerp(d.bends[1], 0.05) - vec3(0.0, 0.25 * d.thick, 0.0);
                    all.push(([self.put(root * side), self.put(d.bends[3] * side)], 0.52 * d.thick * self.scale, leg));
                }
            }
        }
        all
    }

    /// The box it fits in.
    #[must_use]
    pub fn room(&self) -> [Vec3; 2] {
        let (mut low, mut high) = (Vec3::MAX, Vec3::MIN);
        let mut grow = |q: Vec3, r: f32| {
            for s in [1.0, -1.0] {
                let p = self.put(q * vec3(1.0, 1.0, s));
                low = low.min(p - r * self.scale);
                high = high.max(p + r * self.scale);
            }
        };
        for r in self.rings {
            // Gills, fins and shells stand out of the rings.
            grow(vec3(r[0], r[1], r[3]), 180.0);
            grow(vec3(r[0], r[2], r[3]), 20.0);
        }
        for hind in 0..2 {
            for (j, r) in self.joints[hind].iter().zip(self.thick[hind]) {
                grow(Vec3::from_array(*j), 1.3 * r + 12.0);
            }
            for d in &self.fingers()[hind] {
                grow(d.bends[2], 3.0 * d.thick);
            }
        }
        [low, high]
    }

    /// Bones, flesh, legs and gaits.
    #[must_use]
    pub fn plan(&'static self, seed: u64) -> Plan {
        use bone::*;
        let ring = |x: f32| {
            let [_, top, low, wide, _] = along(self.rings, x);
            (0.5 * (top + low), 0.5 * (low - top), wide)
        };
        // The spine runs under the back.
        let spine = |x: f32| {
            let (y, h, _) = ring(x);
            self.put(vec3(x, y - 0.45 * h, 0.0))
        };
        let [poll, nape, neck, back, loin, rump] = self.spine;
        let nose = self.rings[0][0];
        let end = self.rings[self.rings.len() - 1][0];
        let tail = self.tail.unwrap_or_else(|| [0.0, 0.2, 0.4, 0.6, 0.8, 1.0].map(|t| rump + (end - rump) * t));
        let middle = |x: f32| {
            let (y, h, _) = ring(x);
            self.put(vec3(x, y - 0.1 * h, 0.0))
        };
        let limb = |hind: usize| self.joints[hind].map(|j| self.put(Vec3::from_array(j)));
        let front = limb(0);
        let (_, deep, wide) = ring(self.joints[0][0][0]);
        let blade = self.put(vec3(
            self.joints[0][0][0] - 0.25 * deep * self.way,
            self.joints[0][0][1] - 0.75 * deep,
            0.45 * wide,
        ));
        let ear = self.put(vec3(poll, ring(poll).0, 0.8 * ring(poll).2));
        let low_nose = {
            let (y, h, _) = ring(nose - 0.1 * (nose - poll));
            self.put(vec3(nose, y + 0.2 * h, 0.0))
        };
        let (mut bones, mut legs) = Plan::frame(
            [spine(loin), spine(back), spine(neck), spine(nape), spine(poll), low_nose],
            spine(rump),
            // Gills hang where others have ears.
            if self.who == AnimalEye::Axolotl { kinds::gill().map(|m| self.put(m)) } else { [ear, ear - Vec3::Z * 0.02 * (deep * self.scale)] },
            [middle(tail[0]), middle(tail[1])],
            &Limb { blade: Some(blade), joints: front },
            &Limb { blade: None, joints: limb(1) },
        );
        for leg in &mut legs {
            leg.sole = true;
        }
        debug_assert_eq!(bones.len(), REST);
        for k in 1..5 {
            bones.push(Bone {
                parent: Some(if k == 1 { TAIL } else { REST + k - 2 }),
                head: middle(tail[k]),
                tail: middle(tail[k + 1]),
            });
        }
        if self == &furred::BAT {
            wing::fingers(&mut bones, &legs);
        }
        let mut flesh = Vec::new();
        let mut put = |bone: usize, a: Vec3, b: Vec3, r: [f32; 2], wide: f32, soft: f32| {
            flesh.push(Flesh {
                bone,
                a,
                b,
                ra: r[0] * self.scale,
                rb: r[1] * self.scale,
                wide,
                soft: soft * self.scale,
                flush: false,
            });
        };
        // Along its back, how far each place is from the snout.
        let s = |x: f32| (nose - x).abs();
        let owner = |x: f32| match s(x) {
            x if x < s(poll) => HEAD,
            x if x < s(nape) => NAPE,
            x if x < s(neck) => NECK,
            x if x < s(back) => CHEST,
            x if x < s(loin) => LOIN,
            x if x < s(rump) => PELVIS,
            x => match tail[1..5].iter().filter(|j| x > s(**j)).count() {
                0 => TAIL,
                k => REST + k - 1,
            },
        };
        let many = 56;
        for i in 0..many {
            let [a, b] = [i, i + 1].map(|i| nose + (end - nose) * i as f32 / many as f32);
            let one = |x: f32| {
                let (y, h, w) = ring(x);
                (self.put(vec3(x, y, 0.0)), h.max(0.4), (w / h.max(0.4)).max(0.15))
            };
            let ((pa, ra, wa), (pb, rb, wb)) = (one(a), one(b));
            put(owner(0.5 * (a + b)), pa, pb, [ra, rb], 0.5 * (wa + wb), 4.0);
        }
        for (i, leg) in legs.iter().enumerate() {
            let hind = i / 2;
            let on = [leg.upper, leg.lower, leg.cannon, leg.foot];
            let r = self.thick[hind];
            for (k, id) in on.into_iter().enumerate() {
                let b = bones[id];
                put(id, b.head, b.tail, [r[k], r[k + 1]], 1.0, 4.0);
            }
            if let Some(id) = leg.blade {
                let b = bones[id];
                put(id, b.head, b.tail, [0.35 * deep, 0.5 * deep], 0.6, 6.0);
            }
        }
        let hip = bones[legs[2].upper].head.y;
        let walk = Gait {
            name: "walk",
            from: 0.0,
            lands: [0.42, 0.92, 0.0, 0.5],
            duty: 0.72,
            lift: 0.12,
            bob: [0.020, 2.0, 0.30],
            rock: [-0.012, 2.0, 0.05],
            arch: [0.0, 0.0],
            sway: if self.tail.is_some() { 0.11 } else { 0.03 },
            rush: 0.0,
            stride: 0.92,
            tip: 0.35,
        };
        let trot = Gait {
            name: "trot",
            from: 0.42 * (hip / 0.25).sqrt(),
            lands: [0.5, 0.0, 0.0, 0.5],
            duty: 0.54,
            lift: 0.14,
            ..walk
        };
        let eye = self.put(Vec3::from_array(self.eye));
        Plan {
            name: self.name,
            seed,
            bones,
            flesh,
            hollows: Vec::new(),
            legs,
            mass: self.mass,
            hip,
            mouth: self.mouth.first().map_or(low_nose, |m| self.put(vec3(m[0], m[1], 0.0))),
            eyes: [eye, eye * vec3(-1.0, 1.0, 1.0)],
            eye_radius: self.ball * self.scale,
            sight: self.who,
            gaze: self.gaze.normalize(),
            lean: 0.0,
            ribs: 12,
            antlers: Vec::new(),
            locks: Vec::new(),
            ear: [0.3, 1.0],
            easy: [0.05, 0.03, 0.02],
            high: [-0.06, -0.05, 0.06],
            graze: [0.42, 0.30, 0.02],
            bow: 0.25,
            flag: 0.0,
            gaits: vec![walk, trot],
            skin: Skin::wild(seed, Wild::Herp(self)),
            paws: None,
            whiskers: (low_nose, 0.0),
        }
    }
}

/// How far a place is from a flat triangle.
fn tri(p: Vec3, [a, b, c]: [Vec3; 3]) -> f32 {
    let n = (b - a).cross(c - a);
    let inside = [(a, b), (b, c), (c, a)].iter().all(|(u, v)| (*v - *u).cross(n).dot(p - *u) <= 0.0);
    if inside {
        return (p - a).dot(n.normalize_or(Vec3::Y)).abs();
    }
    let edge = |u: Vec3, v: Vec3| {
        let t = ((p - u).dot(v - u) / (v - u).length_squared().max(1e-6)).clamp(0.0, 1.0);
        (u + (v - u) * t).distance(p)
    };
    edge(a, b).min(edge(b, c)).min(edge(c, a))
}

impl PartialEq for Kind {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl Eq for Kind {}

/// The kind this plan is of.
pub(crate) fn who(plan: &Plan) -> Option<&'static Kind> {
    called(plan.name)
}

#[must_use]
pub fn called(name: &str) -> Option<&'static Kind> {
    kinds::ALL.iter().copied().find(|k| k.name == name)
}

/// The skin in one net, finer at the head and finest round the eyes.
pub(crate) fn grow(plan: &Plan, kind: &'static Kind, cell: f32) -> Body {
    let mut body = Body {
        rest: plan.bones.iter().map(|b| b.head).collect(),
        ..Default::default()
    };
    let bat = kind == &furred::BAT;
    let bare = if bat { &furred::HANDLESS } else { kind };
    let far = |p: Vec3| kind.apart.as_ref().map_or_else(|| bare.far(p), |a| kind.far_trunk(p, a));
    // The trunk goes with no leg where the legs are skins of their own, and bends
    // evenly from bone to bone.
    let mids: Vec<(usize, f32)> = [bone::PELVIS, bone::LOIN, bone::CHEST, bone::NECK, bone::NAPE, bone::HEAD]
        .map(|b| (b, 0.5 * (plan.bones[b].head.z + plan.bones[b].tail.z)))
        .to_vec();
    let bends = |v: Vertex| {
        if kind.apart.is_none() {
            return v;
        }
        let k = mids.partition_point(|m| m.1 < v.pos.z).clamp(1, mids.len() - 1);
        let ((a, from), (b, to)) = (mids[k - 1], mids[k]);
        let t = smooth(0.0, 1.0, (v.pos.z - from) / (to - from));
        Vertex { bones: [a as u8, b as u8, 0, 0], weights: [1.0 - t, t, 0.0, 0.0], ..v }
    };
    let [low, high] = kind.room();
    let long = high.z - low.z;
    let neck = kind.put(vec3(kind.spine[0], 0.0, 0.0)).z;
    let eye = plan.eyes[0];
    let round = 1.9 * plan.eye_radius;
    let near = |p: Vec3| (crate::croc::both(p) - eye).length() < round;
    let mut lay = |low: Vec3, high: Vec3, cell: f32, keep: &dyn Fn(Vec3) -> bool| {
        let [low, high] = snug(low, high, cell, &far);
        let skin = nets(low, high, cell, &far);
        let first = body.vertices.len() as u32;
        let dressed = crate::flesh::each(skin.p.len(), |i| {
            let (p, n) = (skin.p[i], skin.n[i]);
            let dye = kind.dye(p);
            let gills = |v: Vertex| {
                let q = kind.back(p);
                let part = if kind.who == AnimalEye::Axolotl { kinds::on_gill(vec3(q.x, q.y, q.z.abs())) } else { 0.0 };
                if part <= 0.0 || kind.at(p).leg > 0.5 {
                    return v;
                }
                // A hand that lies near must not pull at them.
                let mut v = v;
                for (b, w) in v.bones.iter_mut().zip(v.weights) {
                    if w > 0.0 && usize::from(*b) >= bone::LEGS {
                        *b = bone::NAPE as u8;
                    }
                }
                let least = (0..4).min_by(|&i, &j| v.weights[i].total_cmp(&v.weights[j])).unwrap_or(3);
                let others = (1.0 - v.weights[least]).max(1e-6);
                v.weights = v.weights.map(|w| w * (1.0 - part) / others);
                v.weights[least] = part;
                v.bones[least] = if p.x > 0.0 { bone::EAR_L } else { bone::EAR_R } as u8;
                v
            };
            let webs = |v: Vertex| if bat { wing::hang(plan, v) } else { v };
            webs(bends(gills(Vertex {
                colour: dye.colour,
                rough: 0.66 - 0.46 * dye.wet,
                hair: dye.fur,
                ..plan.dress(p, n)
            })))
        });
        body.vertices.extend(dressed);
        for t in &skin.tris {
            if t.iter().any(|&i| keep(skin.p[i])) {
                body.indices.extend(t.map(|i| first + i as u32));
            }
        }
    };
    // In pieces along it, or the net grows too large.
    let pieces = ((long / cell / 260.0).ceil() as usize).max(1);
    for k in 0..pieces {
        let [a, b] = [k, k + 1].map(|k| low.z + (neck - low.z) * k as f32 / pieces as f32);
        let over = 3.0 * cell;
        lay(
            vec3(low.x, low.y, a - over),
            vec3(high.x, high.y, b + over),
            cell,
            &|p| p.z >= a && (p.z < b) && !near(p),
        );
    }
    let fine = 0.55 * cell;
    lay(vec3(low.x, low.y, neck - 3.0 * fine), high, fine, &|p| p.z >= neck && !near(p));
    for s in [1.0f32, -1.0] {
        let at = eye * vec3(s, 1.0, 1.0);
        lay(at - round * 1.2, at + round * 1.2, (0.4 * fine).min(0.12 * plan.eye_radius), &near);
    }
    if let Some(apart) = &kind.apart {
        for i in 0..16 {
            piece(plan, kind, &mut body, apart, (i / 4, i % 4), cell);
        }
    }
    if bat {
        wing::sheet(plan, &mut body, cell);
    }
    crate::hippo::tidy(&mut body);
    body.muscles = plan.muscles();
    for ([a, b], r, leg) in kind.claws() {
        claw(&mut body, a, b, r, plan.legs[leg].foot);
    }
    for (s, at) in [1.0f32, -1.0].into_iter().zip(plan.eyes) {
        crate::hippo::ball(&mut body, kind.who, at, plan.gaze * vec3(s, 1.0, 1.0), plan.eye_radius);
    }
    body
}

/// Piece `k` of leg `leg`, stiff on its own bone.
fn piece(plan: &Plan, kind: &'static Kind, body: &mut Body, apart: &Apart, (leg, k): (usize, usize), cell: f32) {
    let hind = leg / 2;
    let side = vec3(if leg % 2 == 0 { 1.0 } else { -1.0 }, 1.0, 1.0);
    let far = |p: Vec3| kind.far_piece(p * side, apart, hind, k);
    let on = {
        let l = &plan.legs[leg];
        [l.upper, l.lower, l.cannon, l.foot][k]
    };
    let j = kind.joints[hind].map(Vec3::from_array);
    let wide = 1.6 * kind.thick[hind][k] + 6.0;
    let mut ends = vec![j[k]];
    if k < 3 { ends.push(j[k + 1]) } else { ends.extend(kind.fingers()[hind].iter().flat_map(|f| f.bends)) }
    let ends: Vec<Vec3> = ends.into_iter().map(|q| kind.put(q) * side).collect();
    let low = ends.iter().fold(Vec3::MAX, |a, &b| a.min(b)) - wide * kind.scale;
    let high = ends.iter().fold(Vec3::MIN, |a, &b| a.max(b)) + wide * kind.scale;
    let skin = nets(low, high, if k == 3 { 0.7 * cell } else { cell }, &far);
    let first = body.vertices.len() as u32;
    body.vertices.extend(crate::flesh::each(skin.p.len(), |i| {
        let (p, n) = (skin.p[i], skin.n[i]);
        let dye = kind.dye(p);
        Vertex {
            colour: dye.colour,
            rough: 0.66 - 0.46 * dye.wet,
            hair: dye.fur,
            bones: [on as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
            ..plan.dress(p, n)
        }
    }));
    body.indices.extend(skin.tris.iter().flatten().map(|&i| first + i as u32));
}

/// The part of a box that has skin in it.
fn snug(low: Vec3, high: Vec3, cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync)) -> [Vec3; 2] {
    let step = (9.0 * cell).max((high - low).max_element() / 90.0);
    let many = ((high - low) / step).ceil().as_uvec3() + 1;
    let slabs = crate::flesh::each(many.z as usize, |z| {
        let (mut a, mut b) = (Vec3::MAX, Vec3::MIN);
        for k in 0..many.x * many.y {
            let p = low + vec3((k % many.x) as f32, (k / many.x) as f32, z as f32) * step;
            if far(p) < 1.6 * step {
                (a, b) = (a.min(p), b.max(p));
            }
        }
        (a, b)
    });
    let (a, b) = slabs.into_iter().fold((Vec3::MAX, Vec3::MIN), |x, y| (x.0.min(y.0), x.1.max(y.1)));
    if a.x > b.x {
        return [low, low + cell * 3.0];
    }
    [(a - 1.7 * step).max(low), (b + 1.7 * step).min(high)]
}

/// A claw bent down to its point.
fn claw(body: &mut Body, a: Vec3, b: Vec3, r: f32, on: usize) {
    let way = (b - a).normalize_or(Vec3::Z);
    let (x, y) = way.any_orthonormal_pair();
    let first = body.vertices.len() as u32;
    for k in 0..6u32 {
        let v = k as f32 / 5.0;
        let up = Vec3::Y * 0.22 * (b - a).length() * 4.0 * v * (1.0 - v);
        for i in 0..8u32 {
            let (sin, cos) = (i as f32 * std::f32::consts::TAU / 8.0).sin_cos();
            let out = x * cos + y * sin;
            body.vertices.push(Vertex {
                pos: a.lerp(b, v) + up + out * r * (1.0 - v).powf(0.7).max(0.05),
                normal: (out + way * 0.3).normalize(),
                colour: vec3(0.030, 0.026, 0.022).lerp(vec3(0.10, 0.085, 0.065), v),
                rough: 0.30,
                hair: 0.0,
                grain: way,
                loose: 0.0,
                bones: [on as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
            if k < 5 {
                let j = (i + 1) % 8;
                let [p, q] = [i, j].map(|i| first + k * 8 + i);
                body.indices.extend([p, q, p + 8, q, q + 8, p + 8]);
            }
        }
    }
}

/// Where the middle of the tail may not go lower than, bone by bone.
pub(crate) fn drags(plan: &Plan) -> Vec<(usize, f32)> {
    let Some((kind, tail)) = who(plan).and_then(|k| k.tail.map(|t| (k, t))) else {
        return Vec::new();
    };
    [bone::TAIL, REST, REST + 1, REST + 2, REST + 3]
        .into_iter()
        .zip(&tail[1..])
        .map(|(id, &x)| {
            let [_, top, low, ..] = along(kind.rings, x);
            (id, 0.55 * (low - top) * kind.scale * plan.skin.size)
        })
        .collect()
}

/// The animal as it was drawn, on the ground.
#[must_use]
pub fn at_ease(plan: &Plan) -> Pose {
    Pose {
        joints: plan.bones.iter().map(|b| (bevy_math::Quat::IDENTITY, b.head)).collect(),
        stream: Vec3::ZERO,
        effort: crate::gait::Effort::default(),
    }
}

impl Plan {
    /// A grown male Komodo dragon, 2.6 metres long.
    #[must_use]
    pub fn komodo(seed: u64) -> Self {
        kinds::KOMODO.plan(seed)
    }

    /// A pale axolotl, 23 centimetres long.
    #[must_use]
    pub fn axolotl(seed: u64) -> Self {
        kinds::AXOLOTL.plan(seed)
    }

    /// An American bullfrog.
    #[must_use]
    pub fn bullfrog(seed: u64) -> Self {
        kinds::BULLFROG.plan(seed)
    }

    /// An American toad.
    #[must_use]
    pub fn toad(seed: u64) -> Self {
        kinds::TOAD.plan(seed)
    }

    /// A desert tortoise of the Mojave.
    #[must_use]
    pub fn tortoise(seed: u64) -> Self {
        kinds::TORTOISE.plan(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_axolotl_has_its_fin() {
        let k = &kinds::AXOLOTL;
        for (x, y) in [(1000.0, 600.0), (1450.0, 600.0), (1500.0, 805.0), (1900.0, 690.0)] {
            assert!(k.far(k.put(vec3(x, y, 0.0))) < 0.0, "at {x} {y}: {}", k.far(k.put(vec3(x, y, 0.0))) / k.scale);
        }
    }

    #[test]
    fn none_of_them_has_a_hole() {
        for k in kinds::ALL {
            let plan = k.plan(3);
            let [low, high] = k.room();
            let skin = nets(low, high, (high.z - low.z) / 500.0, &|p| k.far(p));
            let mut edges = std::collections::HashMap::new();
            for t in &skin.tris {
                for i in 0..3 {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
                }
            }
            let open = edges.values().filter(|&&v| v != 0).count();
            assert_eq!(open, 0, "the {} is cut off at {:?} {:?}", k.name, low, high);
            assert!(plan.bones.iter().all(|b| b.head.is_finite() && b.head.distance(b.tail) > 0.0));
        }
    }
}
