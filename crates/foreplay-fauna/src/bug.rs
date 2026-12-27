//! Insects and a scorpion, each from one table: hulls and legs drawn where
//! they are when it stands, measured on photographs. In millimetres, `z`
//! ahead, `y` up from the ground, `x` to its left. What lies on both sides is
//! given for the left.

pub mod kinds;

use crate::coat::smooth;
use crate::decapod::{self, Look, Near, Piece};
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::garibaldi::hash;
use crate::spider::{Fur, Strand};
use crate::wing::Clay;
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Chest,
    Head,
    Rear,
    Eye,
    Feeler,
    Jaw,
    Arm,
    Tail,
    Sting,
    Wing,
    Leg,
    Claw,
}

/// Bones. Of those that come in pairs this is the left one, and the right
/// one follows it.
pub const CHEST: usize = 0;
pub const HEAD: usize = 1;
pub const REAR: usize = 2;
pub const FEELER: usize = 3;
pub const JAW: usize = 5;
pub const ARM: usize = 7;
pub const TAIL: usize = 13;
pub const WING: usize = 19;
/// Hip, thigh, shin and foot of each leg, the left ones first.
pub const LEG: usize = 23;
pub const BONES: usize = LEG + 32;

const fn paired(bone: usize) -> bool {
    (bone >= FEELER && bone < TAIL) || bone >= WING
}

/// A body of round sections: middle, half its width, and its height above
/// and below that.
#[derive(Clone, Copy, Debug)]
pub struct Hull {
    pub part: Part,
    pub nth: usize,
    pub bone: usize,
    pub both: bool,
    /// 1 is an oval, less a box, more a lens.
    pub full: f32,
    pub up: [f32; 3],
    pub rows: &'static [[f32; 6]],
}

/// A left leg: from the body its hip, thigh, shin and foot, and half how thick
/// each is.
#[derive(Clone, Copy, Debug)]
pub struct Limb {
    pub at: [[f32; 3]; 5],
    pub thick: [f32; 4],
    /// Half how long the spines on its shin are.
    pub spines: f32,
}

/// A place on one.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub part: Part,
    pub nth: usize,
    pub seg: usize,
    pub side: f32,
    /// As it stands, brought to the left.
    pub p: Vec3,
    pub n: Vec3,
    /// Round it, 0 above, and along it.
    pub u: f32,
    pub t: f32,
}

/// How it gets along.
#[derive(Clone, Copy, Debug)]
pub enum Way {
    /// Every other leg at a time: how far a step is, how long it takes, and
    /// how high the feet go.
    Steps(f32, f32, f32),
    /// The middle legs strike the water together: how far, and how long.
    Rows(f32, f32),
    /// Wing beats: how far up and down, and how long one takes.
    Flaps(f32, f32),
}

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub name: &'static str,
    /// The bones it has besides the legs': which, on what, and where.
    pub bones: &'static [(usize, usize, [f32; 3])],
    pub hulls: &'static [Hull],
    pub legs: &'static [Limb],
    pub way: Way,
    pub paint: fn(&Spot) -> Look,
    pub fur: fn(&Spot) -> Fur,
    /// Hairs that stand in rows, such as the combs of a moth's feelers.
    pub combs: fn(&mut Vec<Strand>),
}

pub static ALL: &[&Plan] = &[
    &kinds::STAG_BEETLE,
    &kinds::WOOD_ANT,
    &kinds::FIREFLY,
    &kinds::LUNA,
    &kinds::STRIDER,
    &kinds::SCORPION,
];

#[must_use]
pub fn called(name: &str) -> Option<&'static Plan> {
    ALL.iter().find(|p| p.name == name).copied()
}

/// A piece of one, in place as it stands.
#[derive(Clone, Debug)]
pub struct Bit {
    pub part: Part,
    pub body: Piece,
}

impl Bit {
    #[must_use]
    pub fn spot(&self, u: f32, t: f32) -> Spot {
        let (p, n) = self.body.form(u, t);
        let side = self.body.side;
        let flip = vec3(if side == 0.0 { 1.0f32.copysign(p.x) } else { side }, 1.0, 1.0);
        Spot { part: self.part, nth: self.body.nth, seg: self.body.seg, side, p: p * flip, n: n * flip, u, t }
    }

    /// The skin with all that stands out of it.
    #[must_use]
    pub fn skin(&self, plan: &Plan, u: f32, t: f32) -> (Vec3, Look) {
        let (p, out) = self.body.form(u, t);
        let look = (plan.paint)(&self.spot(u, t));
        (p + out * look.lift * smooth(0.0, 0.03, t) * smooth(1.0, 0.97, t), look)
    }
}

fn chance(n: f32, k: f32) -> f32 {
    hash(vec2(n * 0.7131 + k, (n * 0.377).fract() * 61.0 + k * 3.3))
}

/// What its mover decides.
#[derive(Clone, Debug)]
pub struct Hold {
    /// The turn and shift of the chest.
    pub body: (Quat, Vec3),
    /// Turns of the bones before the legs, each on what carries it.
    pub turns: [Quat; LEG],
    /// How far each foot is from where it stands: the left ones first.
    pub feet: [Vec3; 8],
}

impl Default for Hold {
    fn default() -> Self {
        Self { body: (Quat::IDENTITY, Vec3::ZERO), turns: [Quat::IDENTITY; LEG], feet: [Vec3::ZERO; 8] }
    }
}

impl Plan {
    /// Where every bone starts as it stands, and what it hangs on.
    fn frame(&self) -> (Vec<Vec3>, Vec<usize>) {
        let mirror = vec3(-1.0, 1.0, 1.0);
        let root = self.bones[0].2;
        let mut at = vec![Vec3::from(root); BONES];
        let mut on = vec![CHEST; BONES];
        for &(bone, parent, p) in self.bones {
            at[bone] = Vec3::from(p);
            on[bone] = parent;
            if paired(bone) {
                at[bone + 1] = Vec3::from(p) * mirror;
                on[bone + 1] = parent + usize::from(paired(parent));
            }
        }
        for (k, l) in self.legs.iter().enumerate() {
            for side in 0..2 {
                for j in 0..4 {
                    let b = LEG + 4 * (k + 4 * side) + j;
                    at[b] = Vec3::from(l.at[j]) * if side == 0 { Vec3::ONE } else { mirror };
                    on[b] = if j == 0 { CHEST } else { b - 1 };
                }
            }
        }
        (at, on)
    }

    #[must_use]
    pub fn bits(&self) -> Vec<Bit> {
        let mut all = Vec::new();
        let mut put = |part, bone, [nth, seg]: [usize; 2], side, full, up, rows: Vec<(Vec3, Vec3)>| {
            let (way, size) = rows.into_iter().unzip();
            let body = Piece { bone, part: decapod::Part::Shell, nth, seg, side, way, size, up, full, fork: None };
            all.push(Bit { part, body });
        };
        for h in self.hulls {
            for side in 0..=usize::from(h.both) {
                let flip = vec3(1.0 - 2.0 * side as f32, 1.0, 1.0);
                let rows = h.rows.iter().map(|r| (vec3(r[0], r[1], r[2]) * flip, vec3(r[3], r[4], r[5]))).collect();
                let bone = h.bone + if paired(h.bone) { side } else { 0 };
                put(h.part, bone, [h.nth, 0], if h.both { flip.x } else { 0.0 }, h.full, Vec3::from(h.up) * flip, rows);
            }
        }
        for (k, l) in self.legs.iter().enumerate() {
            for side in 0..2 {
                let s = 1.0 - 2.0 * side as f32;
                let at = l.at.map(|p| Vec3::from(p) * vec3(s, 1.0, 1.0));
                for j in 0..4 {
                    let (a, b, r) = (at[j], at[j + 1], l.thick[j]);
                    let run = b - a;
                    let up = if run.y.abs() > 0.8 * run.length() { Vec3::Z } else { Vec3::Y };
                    // Slim at the joints, the thigh fullest in its upper half.
                    let form: &[[f32; 2]] = match j {
                        1 => &[[-0.02, 0.0], [-0.01, 0.5], [0.03, 0.72], [0.15, 0.92], [0.35, 1.05], [0.6, 0.98], [0.85, 0.80], [0.96, 0.76], [1.0, 0.6], [1.02, 0.0]],
                        2 => &[[-0.03, 0.0], [-0.02, 0.6], [0.02, 0.82], [0.08, 0.76], [0.3, 0.86], [0.7, 1.0], [0.93, 1.12], [0.99, 0.85], [1.01, 0.0]],
                        3 => &[[-0.02, 0.0], [0.0, 0.6], [0.05, 0.75], [0.30, 1.05], [0.36, 1.1], [0.37, 0.6], [0.40, 0.7], [0.54, 1.0], [0.55, 0.6], [0.58, 0.7], [0.70, 1.0], [0.71, 0.6], [0.74, 0.7], [0.93, 1.0], [0.99, 0.8], [1.01, 0.0]],
                        _ => &[[-0.1, 0.0], [-0.08, 0.7], [0.1, 1.0], [0.5, 1.05], [0.9, 0.9], [1.05, 0.7], [1.1, 0.0]],
                    };
                    let bow = if j == 2 { run.cross(Vec3::Y).cross(run).normalize_or_zero() * -0.02 * run.length() } else { Vec3::ZERO };
                    let rows = form.iter().map(|&[t, w]| (a + run * t + bow * (4.0 * t * (1.0 - t)), Vec3::splat(r * w))).collect();
                    let bone = LEG + 4 * (k + 4 * side) + j;
                    put(Part::Leg, bone, [k, j], s, 1.0, up, rows);
                    if j == 2 {
                        // Spines down the shin, and spurs at its end.
                        let across = run.cross(up).normalize_or(Vec3::X);
                        for n in 0..7 {
                            let t = [0.35, 0.50, 0.64, 0.77, 0.88, 0.98, 0.98][n];
                            let c = if n % 2 == 0 { 1.0 } else { -1.0 };
                            let long = 2.0 * l.spines * if n > 4 { 1.6 } else { 1.0 };
                            if long <= 0.0 {
                                break;
                            }
                            let root = a + run * t + across * c * r * 0.6;
                            let way = (run.normalize() + across * c * 0.9 - up * 0.3).normalize();
                            let rows = [[-0.1, 0.0], [0.0, 1.0], [0.5, 0.6], [1.0, 0.0]].map(|[t, w]| (root + way * long * t, Vec3::splat(0.13 * long * w)));
                            put(Part::Claw, bone, [k, 5], s, 1.0, Vec3::Y, rows.to_vec());
                        }
                    }
                }
                // Two hooks.
                let run = (at[4] - at[3]).normalize_or(Vec3::X);
                let across = run.cross(Vec3::Y).normalize_or(Vec3::Z);
                let r = l.thick[3];
                for c in [1.0f32, -1.0] {
                    let rows = (0..=6)
                        .map(|n| {
                            let t = n as f32 / 6.0;
                            let p = at[4] + run * r * (2.8 * t - 0.3) + across * c * r * (0.4 + 1.5 * t) + Vec3::Y * r * (0.2 + 0.7 * (t * 2.6).sin() - 0.9 * t * t);
                            (p, Vec3::splat(0.40 * r * (1.0 - t * t) * if n == 0 { 0.0 } else { 1.0 }))
                        })
                        .collect();
                    put(Part::Claw, LEG + 4 * (k + 4 * side) + 3, [k, 6], s, 1.0, Vec3::Y, rows);
                }
            }
        }
        all
    }

    /// Its hairs, `share` of all of them.
    #[must_use]
    pub fn hairs(&self, bits: &[Bit], share: f32) -> Vec<Strand> {
        let mut all = Vec::new();
        for (b, bit) in bits.iter().enumerate() {
            let (long, round) = bit.body.span();
            let area = long * round;
            let peak = (0..160).map(|k| (self.fur)(&bit.spot(chance(k as f32, 1.0), chance(k as f32, 2.0))).many).fold(0.0, f32::max);
            for k in 0..(area * peak * share) as usize {
                let n = k as f32 + 0.37 * b as f32;
                let (u, t) = (chance(n, 3.0), chance(n, 5.0));
                let fur = (self.fur)(&bit.spot(u, t));
                let here = bit.body.form(u + 0.02, t).0.distance(bit.body.form(u - 0.02, t).0) / 0.04;
                if chance(n, 7.0) * peak > fur.many * (here * long / area).min(1.4) {
                    continue;
                }
                let (_, out) = bit.body.form(u, t);
                let run = (bit.body.form(u, (t + 0.02).min(1.0)).0 - bit.body.form(u, (t - 0.02).max(0.0)).0).normalize_or(Vec3::Z) * fur.rise.signum();
                let across = run.cross(out);
                let (h, i) = (chance(n, 11.0) - 0.5, chance(n, 13.0) - 0.5);
                let rise = (fur.rise.abs() + 0.3 * i).clamp(0.02, 1.2);
                let way = (run * (1.0 - rise).max(0.0) + out * rise + across * 0.8 * h).normalize_or(out);
                let far = fur.long * (0.6 + 0.8 * chance(n, 17.0));
                let bow = (run - out * 0.35 + across * 0.8 * i) * far * 0.22;
                let from = bit.skin(self, u, t).0 - out * fur.wide;
                all.push(Strand {
                    bone: bit.body.bone,
                    way: [0.0f32, 0.35, 0.70, 1.0].map(|t| from + way * far * t + bow * t * t),
                    wide: fur.wide,
                    colour: fur.colour * (0.75 + 0.5 * chance(n, 19.0)),
                });
            }
        }
        let first = all.len();
        (self.combs)(&mut all);
        // The other side has the same.
        for k in first..all.len() {
            let mut s = all[k];
            s.bone += usize::from(paired(s.bone));
            s.way = s.way.map(|p| p * vec3(-1.0, 1.0, 1.0));
            all.push(s);
        }
        all
    }

    /// Every bone for a hold: its turn, and where it starts, in millimetres.
    #[must_use]
    pub fn stand(&self, h: &Hold) -> Vec<(Quat, Vec3)> {
        let (at, on) = self.frame();
        let mut all = vec![h.body; BONES];
        all[CHEST].1 += at[CHEST];
        // A finger hangs on a hand of a higher number, so it is set twice.
        for b in (1..LEG).chain(1..LEG) {
            let (q, o) = all[on[b]];
            all[b] = (q * h.turns[b], o + q * (at[b] - at[on[b]]));
        }
        for (k, l) in self.legs.iter().enumerate() {
            for side in 0..2 {
                let s = vec3(1.0 - 2.0 * side as f32, 1.0, 1.0);
                let b = LEG + 4 * (k + 4 * side);
                let (q, o) = all[CHEST];
                all[b] = (q, o + q * (at[b] - at[CHEST]));
                let hip = o + q * (at[b + 1] - at[CHEST]);
                let toe = Vec3::from(l.at[4]) * s + h.feet[k + 4 * side];
                // The foot keeps its slope and turns with the leg.
                let flat = |v: Vec3| vec3(v.x, 0.0, v.z);
                let yaw = Quat::from_rotation_arc(flat(Vec3::from(l.at[4]) * s - at[b + 1]).normalize_or(Vec3::X), flat(toe - hip).normalize_or(Vec3::X));
                let yaw = Quat::IDENTITY.slerp(yaw, 0.6);
                let ankle = toe - yaw * (Vec3::from(l.at[4]) * s - at[b + 3]);
                let (thigh, shin) = (at[b + 2] - at[b + 1], at[b + 3] - at[b + 2]);
                let (m, n) = (thigh.length(), shin.length());
                let far = ankle - hip;
                let d = far.length().clamp((m - n).abs() * 1.02, (m + n) * 0.999);
                let x = (m * m - n * n + d * d) / (2.0 * d);
                let up = (yaw * (thigh - (at[b + 3] - at[b + 1]).normalize_or(Vec3::X) * thigh.dot((at[b + 3] - at[b + 1]).normalize_or(Vec3::X)))).normalize_or(Vec3::Y);
                let way = far.normalize_or(Vec3::X);
                let up = (up - way * up.dot(way)).normalize_or(Vec3::Y);
                let knee = hip + way * x + up * (m * m - x * x).max(0.0).sqrt();
                let ankle = hip + way * d;
                all[b + 1] = (Quat::from_rotation_arc(thigh / m, (knee - hip) / m), hip);
                all[b + 2] = (Quat::from_rotation_arc(shin / n, (ankle - knee).normalize_or(Vec3::NEG_Y)), knee);
                all[b + 3] = (yaw, ankle);
            }
        }
        all
    }

    /// How far ahead of where it stands a foot swings about, so that a stride
    /// of `far` stays within the leg's reach.
    fn middle(&self, k: usize, far: f32) -> f32 {
        let at = self.legs[k % 4].at.map(Vec3::from);
        let v = at[3] - at[1];
        let long = 0.97 * (at[1].distance(at[2]) + at[2].distance(at[3]));
        let most = (long * long - v.x * v.x - v.y * v.y).max(0.0).sqrt();
        0.0f32.max(0.5 * far - most - v.z).min(most - v.z - 0.5 * far)
    }

    /// How it holds itself `time` seconds on its way, seen from beside it.
    #[must_use]
    pub fn goes(&self, time: f32) -> Hold {
        let mut h = Hold::default();
        let sway = |f: f32, a: f32| a * (time * f * TAU).sin();
        match self.way {
            Way::Steps(far, long, high) => {
                for (i, f) in h.feet.iter_mut().enumerate() {
                    if i % 4 >= self.legs.len() {
                        continue;
                    }
                    let phase = (time / long + 0.5 * ((i % 4 + i / 4) % 2) as f32 + 0.04 * (i % 4) as f32).fract();
                    // On the ground for six tenths of it.
                    if phase < 0.6 {
                        f.z = far * (0.5 - phase / 0.6);
                    } else {
                        let t = (phase - 0.6) / 0.4;
                        f.z = far * (smooth(0.0, 1.0, t) - 0.5);
                        f.y = high * (t * std::f32::consts::PI).sin();
                    }
                    f.z += self.middle(i, far);
                }
                let beat = 2.0 / long;
                h.body.1.y = 0.04 * high * (time * beat * TAU).sin();
                h.turns[HEAD] = Quat::from_rotation_y(sway(0.6, 0.06));
                for i in 0..2 {
                    h.turns[FEELER + i] = Quat::from_rotation_y(sway(2.1 + 0.7 * i as f32, 0.14)) * Quat::from_rotation_x(sway(2.7 - 0.5 * i as f32, 0.10));
                }
                for b in TAIL..TAIL + 6 {
                    h.turns[b] = Quat::from_rotation_x(sway(0.5, 0.012));
                }
            }
            Way::Rows(far, long) => {
                // A quick stroke back, and a slow way forward.
                let t = (time / long).fract();
                let at = if t < 0.16 { 0.5 - smooth(0.0, 0.16, t) } else { smooth(0.16, 0.75, t) - 0.5 };
                let lift = smooth(0.18, 0.35, t) * smooth(0.78, 0.60, t);
                for i in [1, 5] {
                    h.feet[i] = vec3(0.0, 0.10 * far * lift, far * at + self.middle(i, far));
                }
                h.body.1.z = 0.10 * far * smooth(0.0, 0.2, t) * smooth(1.0, 0.3, t);
            }
            Way::Flaps(far, long) => {
                let a = (time / long * TAU).cos() * far + 0.25 * far;
                for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
                    let twist = Quat::from_rotation_x(-0.25 * far * (time / long * TAU).sin());
                    h.turns[WING + i] = Quat::from_rotation_z(s * a) * twist;
                }
                h.body.1.y = 3.0 - 1.4 * (time / long * TAU).cos();
            }
        }
        h
    }

    /// The bones of [`Plan::grow`] for a hold, in metres.
    #[must_use]
    pub fn pose(&self, h: &Hold) -> Pose {
        Pose { joints: self.stand(h).into_iter().map(|(q, p)| (q, p * 0.001)).collect(), stream: Vec3::ZERO, effort: Effort::default() }
    }

    /// Half of how large its largest hull is.
    #[must_use]
    pub fn big(&self) -> f32 {
        self.hulls.iter().filter(|h| h.part != Part::Wing).flat_map(|h| h.rows).map(|r| r[3]).fold(0.0, f32::max)
    }

    /// A body for a game, in metres, on the bones that [`Plan::pose`] sets.
    /// Draw both sides.
    #[must_use]
    pub fn grow(&self, near: Near) -> Body {
        let mut c = Clay::default();
        let close = near == Near::Close;
        let bits = self.bits();
        let lone = |bone: usize| ([bone as u8, 0, 0, 0], [1.0f32, 0.0, 0.0, 0.0]);
        for b in &bits {
            if !close && b.part == Part::Claw {
                continue;
            }
            let (long, round) = b.body.span();
            let step = self.big() * if close { 0.05 } else { 0.22 };
            let least = if close { 7.0 } else { 4.0 };
            let across = (round / step).clamp(least, 96.0) as usize;
            let rows = (long / step).clamp(least, 120.0) as usize;
            let at = |k: usize| ((k % (across + 1)) as f32 / across as f32, (k / (across + 1)) as f32 / rows as f32);
            let mut rough = 0.0;
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (u, t) = at(k);
                    let (p, look) = b.skin(self, u, t);
                    let fur = (self.fur)(&b.spot(u, t));
                    let cover = (2.2 * fur.many * fur.long * fur.wide).min(0.75);
                    rough += look.rough + (0.7 - look.rough) * cover;
                    (p, look.colour.lerp(fur.colour * 0.7, cover))
                })
                .collect();
            c.sheet(across, rows, &grid, |k| b.body.form(at(k).0, at(k).1).1, [rough / grid.len() as f32, 0.0], |_| lone(b.body.bone));
            c.close(across, rows);
        }
        if close {
            let some = self.hairs(&bits, 0.02).len() as f32 / 0.02;
            let share = (9_000.0 / some.max(1.0)).min(1.0);
            let thick = share.powf(-0.36).min(3.2);
            for h in self.hairs(&bits, share) {
                let run = h.way[3] - h.way[0];
                let x = run.cross(vec3(0.3, 0.9, 0.2)).normalize_or(Vec3::X) * h.wide * thick;
                let grid = [
                    (h.way[0] - x, h.colour * 0.7),
                    (h.way[0] + x, h.colour * 0.7),
                    (h.way[2] - x * 0.6, h.colour),
                    (h.way[2] + x * 0.6, h.colour),
                    (h.way[3] - x * 0.06, h.colour * 1.15),
                    (h.way[3] + x * 0.06, h.colour * 1.15),
                ];
                let out = x.cross(run);
                c.sheet(1, 2, &grid, |_| out, [0.5, -1.0], |_| lone(h.bone));
            }
        }
        c.done(&self.frame().0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_stand_on_their_feet_and_keep_them_there() {
        for plan in ALL {
            let body = plan.grow(Near::Close);
            println!("{}: {} faces", plan.name, body.indices.len() / 3);
            assert!(body.vertices.iter().all(|v| v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite()), "{}", plan.name);
            let still = plan.pose(&Hold::default());
            for (v, p) in body.vertices.iter().zip(body.posed(&still)) {
                assert!(v.pos.distance(p.0) < 4e-6 * plan.big().max(2.5), "{}: {} goes to {}", plan.name, v.pos, p.0);
            }
            let low = body.vertices.iter().filter(|v| v.hair >= 0.0).map(|v| v.pos.y).fold(f32::MAX, f32::min);
            assert!(low.abs() < 0.0004 * plan.big().max(1.0), "{}: its lowest place is {low}", plan.name);
            if matches!(plan.way, Way::Flaps(..)) {
                continue;
            }
            for i in 0..60 {
                let hold = plan.goes(i as f32 * 0.013);
                let bones = plan.stand(&hold);
                for (k, l) in plan.legs.iter().enumerate() {
                    let (q, at) = bones[LEG + 4 * k + 3];
                    let toe = at + q * (Vec3::from(l.at[4]) - Vec3::from(l.at[3]));
                    let want = Vec3::from(l.at[4]) + hold.feet[k];
                    assert!(toe.distance(want) < 0.05 * plan.big(), "{}: leg {k} ends at {toe}, not {want}", plan.name);
                }
            }
        }
    }
}
