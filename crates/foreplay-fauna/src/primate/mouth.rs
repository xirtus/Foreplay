//! Mouths of apes and monkeys that open: the skin is grown with its lips shut, and here it is
//! cut along them; behind lie gums, palate, tongue and the teeth of [`super::skull`].
//!
//! [`crate::mien`] says what a face does; [`Mouth::of`] turns that into how the lips and the
//! jaw stand. How far each goes at a number of 1 is by eye.

use super::game::HEAD;
use super::head::Head;
use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::Glance;
use crate::mien::{self, Mien, apes};
use crate::shape::{egg, join, limb, nets};
use bevy_math::{Quat, Vec3, vec3};
use std::collections::HashMap;

/// How the mouth stands, 0 at rest and 1 as far as it goes; left and right apart.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mouth {
    /// How far the jaw hangs open, in radians.
    pub gape: f32,
    pub upper: [f32; 2],
    pub lower: [f32; 2],
    pub corner: [f32; 2],
    /// Both lips pushed forward, the corners drawn in.
    pub ahead: f32,
    /// Both lips pressed together.
    pub press: f32,
}

/// How far the jaw drops when it hangs open, and with the mouth stretched, in radians.
const DROPS: f32 = 0.30;
const WIDE: f32 = 0.62;

impl Mouth {
    /// What a face does with it.
    #[must_use]
    pub fn of(m: &Mien) -> Self {
        let both = |name| m.get(name)[0];
        let part = both(mien::LIPS_PART);
        let ahead = both(mien::PUCKER).max(both(apes::FUNNEL));
        // Lips in a funnel turn out: they stand open even with the teeth together.
        let gape = DROPS * both(mien::JAW) + (WIDE - DROPS) * both(mien::STRETCH) + 0.10 * part * ahead;
        // Lips that only part show little of the teeth.
        let hangs = 0.45 * both(mien::LOWER_LIP_HANGS);
        Self {
            gape,
            upper: m.get(mien::UPPER_LIP).map(|x| x.max(0.12 * part)),
            lower: m.get(mien::LOWER_LIP).map(|x| x.max(0.20 * part).max(hangs)),
            corner: m.get(mien::LIP_CORNER),
            ahead,
            press: both(mien::LIP_PRESS).max(0.6 * both(mien::CHIN)) * (1.0 - part),
        }
    }
}

/// What the same face does with eyes and brow, on top of how its eyes stand by themselves. A brow
/// that comes down only keeps the inner one from going up: it has no bone to go lower.
#[must_use]
pub fn looks(m: &Mien, own: Glance) -> Glance {
    let most = |name| m.get(name).into_iter().fold(0.0, f32::max);
    let (shut, cheek) = (m.get(mien::EYE_SHUT), m.get(apes::CHEEK));
    Glance {
        shut: std::array::from_fn(|i| own.shut[i].max(shut[i]).max(0.25 * cheek[i])),
        brow: own.brow.max(most(mien::BROW)) * (1.0 - most(apes::BROW_DOWN)),
        ..own
    }
}

/// The jaw, then left and right each the upper lip, the corner and the lower lip.
pub const BONES: usize = 7;

/// Gums, palate and the inside of the cheeks; the edge of the lips.
const PINK: Vec3 = vec3(0.40, 0.150, 0.150);
const DARK: Vec3 = vec3(0.030, 0.020, 0.020);

/// How the lips turn inwards, in a gorilla's millimetres: in, up.
const TURN: [[f32; 2]; 6] = [[0.0, 0.0], [1.4, 1.2], [3.6, 3.0], [6.0, 6.5], [7.5, 11.0], [9.0, 17.0]];
const DEEP: usize = 11;

/// How long each crown is along the row, upper and lower, from the middle to the back: two that
/// cut, the long pointed one, two small and three big ones that grind. Millimetres of a grown
/// male, but the row they stand in gives their true size. Remembered from books on teeth, not
/// looked up.
const APE: [[f32; 8]; 2] = [[12.6, 9.4, 15.0, 8.3, 7.4, 10.3, 10.4, 9.4], [8.6, 8.9, 12.5, 10.5, 7.8, 10.8, 11.3, 10.7]];
const GORILLA: [[f32; 8]; 2] = [[14.0, 10.5, 21.0, 11.5, 11.0, 15.0, 16.3, 15.0], [8.5, 9.8, 16.5, 15.5, 11.2, 15.8, 17.6, 17.3]];
const MONKEY: [[f32; 8]; 2] = [[6.6, 5.0, 9.0, 5.6, 5.8, 8.0, 9.2, 9.4], [4.6, 4.2, 7.0, 7.5, 5.9, 7.6, 8.8, 11.0]];

/// A crown: the middle of its neck, which way is out, along the row and to its edge, half its
/// length along the row and half its thickness, and its height.
#[derive(Clone, Copy, Debug)]
struct Crown {
    at: Vec3,
    out: Vec3,
    side: Vec3,
    down: Vec3,
    half: [f32; 2],
    high: f32,
    /// 0 to 1 cut, 2 is the long one, the rest grind.
    place: usize,
}

impl Crown {
    fn far(&self, m: Vec3) -> f32 {
        let q = m - self.at;
        let (u, v, w) = (q.dot(self.side), q.dot(self.out), q.dot(self.down));
        let t = (w / self.high).clamp(0.0, 1.0);
        let [a, b] = self.half;
        let least = 0.12 * a;
        let (a, b, bend, top) = match self.place {
            // A chisel, broadest at its edge.
            0 | 1 => (a * (0.86 + 0.14 * t), (b * (1.0 - 0.80 * t)).max(least), 0.12 * b * t, self.high - 0.35 * least * (u / a).powi(4)),
            2 => {
                let thin = (1.0 - t).max(0.0).powf(0.72);
                (a * (0.10 + 0.82 * thin), b * (0.10 + 0.82 * thin), 0.0, self.high)
            }
            // Two points across, two along on the big ones.
            n => {
                let dip = if n < 5 { 0.0 } else { (u / a * 1.6).abs().min(1.0) * 0.5 - 0.5 };
                let dip = dip + (v / b * 1.6).abs().min(1.0) - 1.0;
                (a * (0.94 - 0.10 * t), b * (0.98 - 0.22 * t), 0.0, self.high * (1.0 + 0.16 * dip))
            }
        };
        let round = (((u / a).abs().powi(3) + ((v + bend) / b).abs().powi(3)).cbrt() - 1.0) * a.min(b);
        // Below the neck it goes on into the gum.
        let ends = (w - top).max(-(0.6 * self.half[0]) - w);
        -join(-round, -ends, 0.25 * a.min(b))
    }
}

/// The numbers of one mouth, in the millimetres of its head.
#[derive(Clone, Debug)]
pub(super) struct Lips {
    head: Head,
    /// The first of its bones.
    first: usize,
    hinge: Vec3,
    /// From the corner to the middle of the lips.
    along: Vec3,
    long: f32,
    /// From the head's millimetres to metres, and its turn, at rest.
    skull: (Quat, Vec3),
    crowns: [[f32; 8]; 2],
    /// How high the long ones are beside their length along the row.
    fangs: f32,
}

const MM: f32 = 0.001;

impl Lips {
    pub(super) fn new(name: &str, head: Head, skull: (Quat, Vec3), first: usize) -> Self {
        let crowns = match name {
            "gorilla" => GORILLA,
            "chimpanzee" | "orangutan" => APE,
            _ => MONKEY,
        };
        let [mid, end] = head.mouth;
        let way = vec3(-end.x, 0.0, mid.z - end.z);
        Self { hinge: head.hinge(), along: way.normalize(), long: way.length(), head, first, skull, crowns, fangs: if name == "mandrill" { 2.3 } else { 1.45 } }
    }

    fn out(&self, p: Vec3) -> Vec3 {
        (self.skull.1 + self.skull.0 * p) * MM
    }

    fn own(&self, p: Vec3) -> Vec3 {
        self.skull.0.inverse() * (p / MM - self.skull.1)
    }

    /// Where its bones start: the hinge, and the places on the lips that they move.
    fn starts(&self) -> [Vec3; BONES] {
        let [mid, end] = self.head.mouth;
        let on = |t: f32| vec3(end.x * t, self.head.lips(end.x * t), mid.z + (end.z - mid.z) * t * t);
        let other = |p: Vec3| p * vec3(-1.0, 1.0, 1.0);
        [self.hinge, on(0.45), end, on(0.45), other(on(0.45)), other(end), other(on(0.45))]
    }

    pub(super) fn rest(&self) -> impl Iterator<Item = Vec3> {
        self.starts().map(|p| self.out(p)).into_iter()
    }

    /// How far above the line between the lips, and how far ahead of the corner.
    fn over(&self, p: Vec3) -> (f32, f32) {
        let end = self.head.mouth[1];
        let m = vec3(p.x.abs(), p.y, p.z);
        let ahead = (m - end).dot(self.along);
        if ahead < 0.0 {
            // Behind it the line goes on to the hinge.
            let t = (-ahead / (self.hinge - end).dot(-self.along)).min(1.0);
            return (p.y - end.y - (self.hinge.y - end.y) * t, ahead);
        }
        (self.head.gap(p, Vec3::new(m.x.min(end.x), m.y, m.z)), ahead)
    }

    /// How far the lips have come apart: they hang together at the corner.
    fn apart(&self, ahead: f32) -> f32 {
        let t = (ahead / (0.55 * self.long)).clamp(0.0, 1.0);
        t * (2.0 - t)
    }

    /// How much of the lower jaw is in a place of the face.
    fn jaw(&self, p: Vec3) -> f32 {
        let k = self.head.scale;
        let (over, ahead) = self.over(p);
        let half = 9.0 * k - 0.45 * ahead.min(0.0);
        let cheek = smooth(half, -half, over) * smooth(self.hinge.z - 5.0 * k, self.hinge.z + 60.0 * k, p.z);
        let lip = if over < 0.0 { 1.0 } else { 0.0 };
        cheek + (lip - cheek) * self.apart(ahead)
    }

    /// The shares of the lips, left and right each the upper one, the corner, the lower one.
    fn drawn(&self, p: Vec3, low: f32) -> [f32; 6] {
        let k = self.head.scale;
        let (over, ahead) = self.over(p);
        let along = smooth(0.04 * self.long, 0.55 * self.long, ahead);
        let upper = along * smooth(34.0 * k, 4.0 * k, over) * f32::from(over >= 0.0);
        let lower = along * smooth(-34.0 * k, -4.0 * k, over) * f32::from(over < 0.0);
        let d = vec3(0.0, over, ahead) / (0.42 * self.long + 8.0 * k);
        let corner = (1.0 - along) * (4.0 * low * (1.0 - low)).max(0.35).min(1.0) * (-d.length_squared()).exp();
        // Both halves of a lip hang together.
        let left = smooth(-0.35, 0.35, p.x / self.head.mouth[1].x);
        let side = f32::from(p.x > 0.0);
        [upper * left, corner * side, lower * left, upper * (1.0 - left), corner * (1.0 - side), lower * (1.0 - left)]
    }

    /// Lays jaw and lips into a pose whose head is set.
    pub(super) fn opens(&self, joints: &mut Vec<(Quat, Vec3)>, middle: Vec3, mouth: &Mouth) {
        let k = self.head.scale;
        let starts = self.starts().map(|p| self.out(p));
        let (turn, at) = joints[HEAD];
        let on = |p: Vec3| at + turn * (p - middle);
        let axis = self.skull.0 * Vec3::X;
        let jaw = (turn * Quat::from_axis_angle(axis, mouth.gape), on(starts[0]));
        let low = |p: Vec3| jaw.1 + jaw.0 * (p - starts[0]);
        let half = turn.slerp(jaw.0, 0.5);
        let way = |v: Vec3| self.skull.0 * v * k * MM;
        joints.truncate(self.first);
        joints.push(jaw);
        for side in 0..2 {
            let s = [1.0, -1.0][side];
            let ahead = mouth.ahead * (1.0 - 0.5 * mouth.corner[side]);
            let up = way(vec3(0.0, 13.0 * mouth.upper[side] - 5.0 * ahead - 1.5 * mouth.press, 15.0 * ahead - 1.0 * mouth.press - 2.0 * mouth.upper[side]));
            let down = way(vec3(0.0, -13.0 * mouth.lower[side] + 1.5 * mouth.press, -1.0 * mouth.press));
            // Out along the face, however far the jaw hangs back.
            let round = way(vec3(0.0, 12.0, 20.0) * ahead);
            let back = self.along * vec3(s, 1.0, 1.0);
            let corner = way(-back * 13.0 * mouth.corner[side] + vec3(0.0, 4.0 * mouth.corner[side], 0.0) + back * 13.0 * ahead + vec3(0.0, 0.0, 5.0 * ahead));
            let place = starts[2 + 3 * side];
            joints.push((turn, on(starts[1 + 3 * side]) + turn * up));
            joints.push((half, 0.5 * (on(place) + low(place)) + half * corner));
            joints.push((jaw.0, low(starts[3 + 3 * side]) + jaw.0 * down + turn * round));
        }
    }

    /// Takes what the skull carries at a place and shares it with jaw and lips.
    fn give(&self, v: &mut Vertex, p: Vec3, low: f32) {
        let Some(at) = v.bones.iter().zip(v.weights).position(|(&b, w)| b as usize == HEAD && w > 0.0) else { return };
        let own = v.weights[at];
        let lips = self.drawn(p, low);
        let left = 1.0 - lips.iter().sum::<f32>().min(1.0);
        let mut all: Vec<(u8, f32)> = (0..4).filter(|&i| i != at).map(|i| (v.bones[i], v.weights[i])).collect();
        all.push((HEAD as u8, own * left * (1.0 - low)));
        all.push((self.first as u8, own * left * low));
        all.extend(lips.iter().enumerate().map(|(i, w)| ((self.first + 1 + i) as u8, own * w)));
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        let sum: f32 = all[..4].iter().map(|x| x.1).sum();
        for i in 0..4 {
            (v.bones[i], v.weights[i]) = (all[i].0, all[i].1 / sum);
        }
    }

    /// Cuts the lips open and fills the mouth. `cell` in the head's millimetres.
    pub(super) fn cut(&self, body: &mut Body, cell: f32) {
        let k = self.head.scale;
        let count = body.vertices.len();
        let own: Vec<Vec3> = body.vertices.iter().map(|v| self.own(v.pos)).collect();
        let lies: Vec<Option<(f32, f32)>> = body
            .vertices
            .iter()
            .zip(&own)
            .map(|(v, &p)| {
                let on = v.bones.iter().zip(v.weights).any(|(&b, w)| b as usize == HEAD && w > 0.0);
                (on && p.z > self.hinge.z - 10.0 * k).then(|| self.over(p))
            })
            .collect();
        for i in 0..count {
            if lies[i].is_some() {
                self.give(&mut body.vertices[i], own[i], self.jaw(own[i]));
            }
        }
        // Faces across the lips are cut in two along them; each edge there gets a corner on
        // either lip.
        let mut cuts: HashMap<(u32, u32), [u32; 2]> = HashMap::new();
        let mut rims: Vec<([u32; 2], bool)> = Vec::new();
        let mut faces = Vec::with_capacity(body.indices.len());
        let mut whole = Vec::new();
        for t in body.indices.chunks_exact(3) {
            let t = [t[0], t[1], t[2]];
            let [Some(a), Some(b), Some(c)] = t.map(|i| lies[i as usize]) else {
                faces.extend(t);
                continue;
            };
            let up = [a, b, c].map(|l| l.0 >= 0.0);
            if up == [up[0]; 3] {
                faces.extend(t);
                continue;
            }
            if [a, b, c].iter().any(|l| l.1 < 0.0) {
                whole.push(t);
                continue;
            }
            let one = (0..3).find(|&k| up[(k + 1) % 3] == up[(k + 2) % 3]).unwrap_or(0);
            let [p, q, r] = [t[one], t[(one + 1) % 3], t[(one + 2) % 3]];
            let mut cut = |a: u32, b: u32| {
                *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (a, b) = (a.min(b) as usize, a.max(b) as usize);
                    let [da, db] = [a, b].map(|i| lies[i].map_or(0.0, |l| l.0));
                    let t = (da / (da - db)).clamp(0.02, 0.98);
                    let place = own[a].lerp(own[b], t);
                    let (va, vb) = (body.vertices[a], body.vertices[b]);
                    let ahead = self.over(place).1;
                    let first = body.vertices.len() as u32;
                    for high in [true, false] {
                        let apart = 0.5 * self.apart(ahead);
                        let low = if high { 0.5 - apart } else { 0.5 + apart };
                        let mut v = Vertex {
                            pos: va.pos.lerp(vb.pos, t),
                            normal: va.normal.lerp(vb.normal, t).normalize_or(va.normal),
                            colour: va.colour.lerp(vb.colour, t),
                            hair: 0.0,
                            bones: [HEAD as u8, 0, 0, 0],
                            weights: [1.0, 0.0, 0.0, 0.0],
                            ..va
                        };
                        self.give(&mut v, vec3(place.x, self.level(place, high), place.z), low);
                        body.vertices.push(v);
                    }
                    [first, first + 1]
                })
            };
            let (x, y) = (cut(p, q), cut(p, r));
            let (own, other) = if up[one] { (0, 1) } else { (1, 0) };
            faces.extend([p, x[own], y[own]]);
            faces.extend([x[other], q, r, x[other], r, y[other]]);
            rims.push(([y[own], x[own]], own == 0));
            rims.push(([x[other], y[other]], other == 0));
        }
        // Behind the corner the skin is whole; where it meets the cut it closes the mouth.
        let mut ends = Vec::new();
        for t in whole {
            let mut round = Vec::with_capacity(6);
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                round.push(a);
                if let Some(&[high, low]) = cuts.get(&(a.min(b), a.max(b))) {
                    let up = lies[a as usize].is_some_and(|l| l.0 >= 0.0);
                    let two = if up { [high, low] } else { [low, high] };
                    round.extend(two);
                    ends.push([two[1], two[0]]);
                }
            }
            for k in 1..round.len() - 1 {
                faces.extend([round[0], round[k], round[k + 1]]);
            }
        }
        self.inside(body, &mut faces, rims, &ends);
        body.indices = faces;
        self.filled(body, cell);
    }

    /// The height of a place on the lips' own line, just above or below it.
    fn level(&self, p: Vec3, high: bool) -> f32 {
        p.y - self.over(p).0 + if high { 0.01 } else { -0.01 }
    }

    /// Where the mouth becomes the throat.
    fn throat(&self) -> Vec3 {
        let row = self.head.row(1.0);
        vec3(0.0, self.head.mouth[0].y - 2.0 * self.head.scale, row.z - 6.0 * self.head.scale)
    }

    /// How much of what lies inside goes with the jaw, by how far back it is.
    fn goes(&self, p: Vec3, low: f32) -> f32 {
        let [mid, throat] = [self.head.mouth[0].z, self.throat().z];
        0.5 + (low - 0.5) * smooth(0.0, 0.4, (p.z - throat) / (mid - throat))
    }

    /// From the lips inwards: over the palate, or over the floor of the mouth.
    fn inside(&self, body: &mut Body, faces: &mut Vec<u32>, rims: Vec<([u32; 2], bool)>, ends: &[[u32; 2]]) {
        let k = self.head.scale;
        let throat = self.throat();
        let mut even: HashMap<u32, Vec3> = rims.iter().flat_map(|(rim, _)| rim.map(|i| (i, self.own(body.vertices[i as usize].pos)))).collect();
        // The edge runs in and out of the groove; what lies behind keeps to an even line.
        for _ in 0..40 {
            let mut sums: HashMap<u32, (Vec3, f32)> = HashMap::new();
            for (rim, _) in &rims {
                for (i, other) in [(rim[0], rim[1]), (rim[1], rim[0])] {
                    let sum = sums.entry(i).or_default();
                    *sum = (sum.0 + even[&other], sum.1 + 1.0);
                }
            }
            for (i, (sum, n)) in sums.into_iter().filter(|s| s.1.1 > 1.5) {
                let at = even.entry(i).or_default();
                *at = 0.5 * (*at + sum / n);
            }
        }
        let mut ways: HashMap<u32, u32> = HashMap::new();
        let mut strips = Vec::new();
        for (rim, upper) in rims {
            let sign = if upper { 1.0 } else { -1.0 };
            strips.push(rim.map(|i| {
                *ways.entry(i).or_insert_with(|| {
                    let from = body.vertices[i as usize];
                    let start = self.own(from.pos);
                    let open = self.apart(self.over(start).1.max(0.0));
                    let way = ((throat - start) * vec3(1.0, 0.0, 1.0)).normalize_or(Vec3::NEG_Z);
                    let lip = |j: usize| if j == 0 { start } else { even[&i] + (way * TURN[j][0] + Vec3::Y * sign * TURN[j][1] * (0.15 + 0.85 * open)) * k };
                    let place = |j: usize| {
                        if j < TURN.len() {
                            return (lip(j), 0.0);
                        }
                        let s = (j + 1 - TURN.len()) as f32 / (DEEP + 1 - TURN.len()) as f32;
                        let bow = (std::f32::consts::PI * s).sin() * sign * 6.0;
                        (lip(TURN.len() - 1).lerp(throat, s) + Vec3::Y * bow * k * open, s)
                    };
                    let first = body.vertices.len() as u32;
                    for j in 0..=DEEP {
                        let (at, s) = place(j);
                        let on = place((j + 1).min(DEEP)).0 - place(j.saturating_sub(1)).0;
                        let (inn, up) = (on.dot(way), on.y);
                        let normal = if upper { way * up - Vec3::Y * inn } else { Vec3::Y * inn - way * up };
                        let wet = (PINK * (1.0 - 0.35 * smooth(0.0, 0.25, s))).lerp(vec3(0.020, 0.005, 0.005), smooth(0.10, 0.70, s).sqrt());
                        let (bones, weights) = if j < 3 {
                            (from.bones, from.weights)
                        } else {
                            let low = self.goes(at, if upper { 0.5 - 0.5 * open } else { 0.5 + 0.5 * open });
                            // The inside of a lip goes most of the way with it.
                            let much = [0.8, 0.5, 0.2].get(j - 3).copied().unwrap_or(0.0);
                            let lip = (0..4).filter(|&n| usize::from(from.bones[n]) > self.first).max_by(|&a, &b| from.weights[a].total_cmp(&from.weights[b]));
                            let part = lip.map_or(0.0, |n| from.weights[n] * much);
                            let bone = lip.map_or(0, |n| from.bones[n]);
                            ([HEAD as u8, self.first as u8, bone, 0], [(1.0 - low) * (1.0 - part), low * (1.0 - part), part, 0.0])
                        };
                        body.vertices.push(Vertex {
                            pos: self.out(at),
                            normal: (self.skull.0 * normal).normalize_or(Vec3::Y),
                            colour: from.colour.lerp(DARK, 0.5).lerp(wet, smooth(1.0, 3.5, j as f32)),
                            rough: 0.42,
                            hair: 0.0,
                            grain: Vec3::Y,
                            loose: 0.0,
                            bones,
                            weights,
                        });
                    }
                    first
                })
            }));
        }
        // Palate and floor meet at the corners.
        strips.extend(ends.iter().filter_map(|e| Some([*ways.get(&e[0])?, *ways.get(&e[1])?])));
        for first in strips {
            for s in 0..DEEP as u32 {
                let [a, b, c, d] = [first[0] + s, first[1] + s, first[0] + s + 1, first[1] + s + 1];
                faces.extend([a, b, c, b, d, c]);
            }
        }
    }

    /// Teeth, gums and tongue.
    fn filled(&self, body: &mut Body, cell: f32) {
        let k = self.head.scale;
        // Skull and skin were measured apart: what would stand out of the shut face moves in.
        let steep = |p: Vec3| {
            let e = 0.6 * k;
            Vec3::from_array([Vec3::X, Vec3::Y, Vec3::Z].map(|d| self.head.bulk(p + d * e) - self.head.bulk(p - d * e))).normalize_or(Vec3::Z)
        };
        let out_of = |p: Vec3, r: f32| self.head.bulk(p) + r + 2.2 * k;
        let hidden = |mut p: Vec3, r: f32| {
            for _ in 0..12 {
                let far = out_of(p, r);
                if far <= 0.0 {
                    break;
                }
                // Back rather than up or down.
                p -= steep(p) * vec3(0.7, 0.15, 1.0) * far.min(3.0 * k);
            }
            p
        };
        // Where the edges of upper and lower teeth meet: a long upper lip hides the upper ones.
        let meet = self.head.mouth[0].y + 5.0 * k;
        let row: Vec<Vec3> = (0..=60).map(|i| self.head.row(i as f32 / 60.0)).collect();
        let long: f32 = row.windows(2).map(|w| w[0].distance(w[1])).sum();
        let along = |mut far: f32| {
            for w in row.windows(2) {
                let d = w[0].distance(w[1]);
                if far < d {
                    return (w[0].lerp(w[1], far / d), (w[1] - w[0]).normalize_or(Vec3::X));
                }
                far -= d;
            }
            (row[60], Vec3::NEG_Z)
        };
        let teeth: Vec<Crown> = [0, 1]
            .into_iter()
            .flat_map(|jaw| {
                let all = self.crowns[jaw];
                let s = [1.0, -1.0][jaw];
                // (A gap before the long upper one makes room for the lower.)
                let gap = [0.22 * all[2], 0.0][jaw];
                let fit = long / (all.iter().sum::<f32>() + gap);
                let mut from = 0.0;
                (0..8)
                    .map(|n| {
                        from += if n == 2 { gap * fit } else { 0.0 };
                        let wide = all[n] * fit;
                        let (at, side) = along(from + 0.5 * wide);
                        from += wide;
                        let out = side.cross(Vec3::NEG_Y).normalize_or(Vec3::Z);
                        let out = if out.dot(vec3(at.x, 0.0, 1.0)) < 0.0 { -out } else { out };
                        let high = wide * [0.95, 1.05, self.fangs, 0.85, 0.85, 0.68, 0.64, 0.62][n] * if jaw == 1 && n < 2 { 1.25 } else { 1.0 };
                        let thick = wide * [0.72, 0.85, 0.78, 1.28, 1.35, 1.12, 1.12, 1.10][n];
                        // The upper row stands outside the lower one.
                        let off = [0.8, -2.4][jaw] * k + if n == 2 { 0.10 * wide } else { 0.0 };
                        let neck = if n == 2 { s * (high - 0.42 * wide) } else { s * (high - 0.8 * k) };
                        let mut c = Crown { at: vec3(at.x, meet + neck, at.z) + out * off, out, side, down: Vec3::NEG_Y * s, half: [0.5 * wide, 0.5 * thick], high, place: n };
                        for _ in 0..16 {
                            // (Cheeks close in on the back ones as they stretch.)
                            let (ends, margin): (&[f32], f32) = if n > 2 { (&[-0.8, 0.8], if n > 4 { 7.0 * k } else { 2.0 * k }) } else { (&[0.0], 0.0) };
                            let worst = [-0.5, 0.3, 0.8]
                                .into_iter()
                                .flat_map(|t| ends.iter().map(move |e| (t, e)))
                                .map(|(t, e)| c.at + c.down * c.high * t + c.side * c.half[0] * *e + c.out * 0.45 * thick * (1.0 - 0.6 * t.max(0.0)))
                                .map(|p| (out_of(p, margin), p))
                                // (The long ones pass behind the groove between the lips.)
                                .chain((n == 2).then(|| c.at.with_y(self.head.lips(c.at.x)) + c.out * 0.36 * thick).map(|p| (out_of(p, 6.5 * k), p)))
                                .max_by(|a, b| a.0.total_cmp(&b.0));
                            let Some((far, p)) = worst.filter(|w| w.0 > 0.0) else { break };
                            // Front ones go back, and those of the cheeks go in.
                            if n > 2 {
                                c.at.x = (c.at.x - far.min(1.5 * k)).max(0.5 * thick + 7.0 * k);
                            } else {
                                c.at -= steep(p) * vec3(0.7, 0.0, 1.0) * far.min(3.0 * k);
                            }
                        }
                        c
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let (front, back) = (self.head.row(0.0), self.head.row(1.0));
        let mid = self.head.mouth[0].y;
        let (low, high) = (vec3(-back.x - 14.0 * k, mid - 40.0 * k, back.z - 14.0 * k), vec3(back.x + 14.0 * k, mid + 44.0 * k, front.z + 12.0 * k));
        let half = |p: Vec3| vec3(p.x.abs(), p.y, p.z);
        let mut add = |cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync), colour: &dyn Fn(Vec3) -> Vec3, rough: f32, low_share: &dyn Fn(Vec3) -> f32| {
            let grown = nets(low, high, cell, far);
            let base = body.vertices.len() as u32;
            body.vertices.extend(grown.p.iter().zip(&grown.n).map(|(&p, &n)| {
                let share = low_share(p);
                Vertex { pos: self.out(p), normal: self.skull.0 * n, colour: colour(p), rough, hair: 0.0, grain: Vec3::Y, loose: 0.0, bones: [HEAD as u8, self.first as u8, 0, 0], weights: [1.0 - share, share, 0.0, 0.0] }
            }));
            body.indices.extend(grown.tris.iter().flatten().map(|&i| base + i as u32));
        };
        // Nothing out of the flesh of a shut face, whatever was moved.
        let within = |d: f32, m: Vec3| -join(-d, -self.head.bulk(m) - 2.0 * k, 1.0 * k);
        for upper in [true, false] {
            let s = if upper { 1.0 } else { -1.0 };
            let part = if upper { &teeth[..8] } else { &teeth[8..] };
            let share = if upper { 0.0 } else { 1.0 };
            let ivory = |p: Vec3| vec3(0.72, 0.60, 0.40).lerp(vec3(0.50, 0.34, 0.16), smooth(2.0 * k, 13.0 * k, (p.y - meet) * s));
            add(cell * 0.40, &|p| { let m = half(p); within(part.iter().map(|t| t.far(m)).fold(f32::MAX, f32::min), m) }, &ivory, 0.22, &|_| share);
            // A wall behind the lip, that rises a little between the teeth.
            let necks: Vec<Vec3> = std::iter::once(part[0].at * vec3(0.0, 1.0, 1.0)).chain(part.iter().map(|t| t.at)).collect();
            let outs: Vec<Vec3> = std::iter::once(Vec3::Z).chain(part.iter().map(|t| t.out)).collect();
            let high = part[0].at.y;
            let rows: Vec<Vec<Vec3>> = [3.5, 9.5, 15.5].map(|up| necks.iter().zip(&outs).map(|(n, out)| hidden(vec3(n.x, high + s * up * k, n.z) + *out * if upper { 2.4 } else { 1.4 } * k, if upper { 5.0 } else { 6.5 } * k)).collect()).into();
            let gum = |p: Vec3| {
                let m = half(p);
                let wall = rows.iter().flat_map(|row| row.windows(2)).map(|w| limb(m, w[0], w[1], 5.0 * k, 5.0 * k)).fold(f32::MAX, |a, b| join(a, b, 3.0 * k));
                let all = part.iter().map(|t| limb(m, t.at - t.down * 7.0 * k, t.at - t.down * 0.5 * k, t.half[1].min(6.0 * k), t.half[1] * 1.16)).fold(wall, |a, b| join(a, b, 2.0 * k));
                // The wall ends below the nostrils.
                let [nose, wide] = self.head.nostril;
                within(all, m).max(wide.max_element() + 2.0 * k - m.distance(nose))
            };
            add(cell * 0.7, &gum, &|_| 1.1 * PINK, 0.30, &|p| self.goes(p, share));
        }
        let [tip, root] = [vec3(0.0, mid - 4.0 * k, front.z - 13.0 * k), vec3(0.0, mid - 6.0 * k, back.z)];
        let wide = 0.62 * back.x;
        let tongue = |p: Vec3| {
            let q = (p - tip.lerp(root, 0.5)) / vec3(1.0, 1.0, 1.0);
            let far = egg(q, vec3(wide, 7.0 * k, 0.56 * (tip.z - root.z)));
            far + 1.2 * k * smooth(3.0 * k, 0.0, p.x.abs()) * smooth(-2.0 * k, 4.0 * k, q.y)
        };
        let colour = |p: Vec3| vec3(0.50, 0.20, 0.205) * (1.0 - 0.9 * smooth(front.z - 30.0 * k, back.z, p.z));
        add(cell * 0.8, &tongue, &colour, 0.45, &|p| self.goes(p, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ALL, game::Rig};
    use super::*;

    #[test]
    fn a_shut_mouth_shows_no_teeth_and_an_open_one_opens() {
        for kind in ALL {
            let rig = Rig::new(kind);
            let body = kind.grow(0.6, 0);
            let first = body.rest.len() - BONES;
            let stance = (kind.stands)(&rig.build);
            let at = |mouth: &Mouth| body.posed(&rig.faces(&stance, &Glance::default(), mouth));
            let size = rig.build.head.scale;
            let shut = at(&Mouth::default());
            let still = body.posed(&rig.pose(&stance));
            assert!(shut.iter().zip(&still).all(|(a, b)| a.0.distance(b.0) < 1e-6), "{}", kind.name);
            // The jaw carries skin, and it goes down.
            let open = at(&Mouth { gape: 0.5, ..Mouth::default() });
            let far = body
                .vertices
                .iter()
                .enumerate()
                .filter(|(_, v)| v.bones.iter().zip(v.weights).any(|(&b, w)| usize::from(b) == first && w > 0.9))
                .map(|(i, _)| shut[i].0.distance(open[i].0))
                .fold(0.0, f32::max);
            assert!(far > 0.030 * size, "{}: the jaw goes {far}", kind.name);
            // Nothing is torn: the cheeks stretch, but no face of them grows by a third of the way
            // that the chin goes.
            let limit = 0.33 * far;
            for t in body.indices.chunks_exact(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a as usize, b as usize)) {
                    let more = open[a].0.distance(open[b].0) - shut[a].0.distance(shut[b].0);
                    assert!(more < limit, "{}: a face grows by {more}", kind.name);
                }
            }
        }
    }

    #[test]
    fn lips_do_what_the_face_says() {
        let after = |feeling| {
            let mut m = Mien::new(&apes::CHIMPANZEE, 3);
            (0..60).for_each(|_| m.step(1.0 / 60.0, &mien::Mood::of(feeling, 1.0)));
            Mouth::of(&m)
        };
        let play = after(mien::Feeling::Play);
        assert!(play.gape > 0.2, "{play:?}");
        let rest = after(mien::Feeling::Sleepy);
        assert!(rest.gape < 0.01 && rest.upper[0] < 0.01, "{rest:?}");
    }
}
