//! Butterflies that fly from flower to flower: the monarch and the blue
//! morpho of the portraits, with every vein and field of their wings, small
//! enough for a game. They look along +z, their left is +x.
//!
//! A game has no room for single scales: here each point of a wing takes the
//! mean colour of the scales around it, and the blue mirror of the morpho is
//! a plain colour.

use crate::coat::smooth;
use crate::creature::{Act, Creature};
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::scales::WingSkin;
use crate::wing::Clay;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Monarch,
    Morpho,
}

/// Where the wings turn, in millimetres: the front one and the hind one of the
/// left side, `y` up from the feet.
const HINGE: [Vec3; 2] = [Vec3::new(2.1, 13.6, 6.7), Vec3::new(1.9, 13.3, 4.2)];
/// Of the middle of the chest above the feet.
const CHEST: f32 = 11.6;
/// Between two points of a wing.
const fn step(kind: Kind) -> f32 {
    match kind {
        Kind::Monarch => 0.72,
        Kind::Morpho => 0.95,
    }
}

/// How a wing lies when it is flat out: turned a little forward or back, and
/// its front edge up.
fn lie(kind: Kind, pair: usize) -> Quat {
    let back = match (kind, pair) {
        (Kind::Monarch, 0) => 0.10,
        (Kind::Monarch, _) => -0.02,
        (_, 0) => 0.26,
        _ => -0.12,
    };
    Quat::from_rotation_y(back) * Quat::from_rotation_x(-0.10)
}

fn bones() -> Vec<Vec3> {
    let side = |p: Vec3, s: f32| vec3(p.x * s, p.y, p.z);
    let [fore, hind] = HINGE;
    vec![
        Vec3::Y * CHEST,
        side(fore, 1.0),
        side(fore, -1.0),
        side(hind, 1.0),
        side(hind, -1.0),
    ]
}

/// Mean colour of the scales round `p`.
fn field(skin: &WingSkin, kind: Kind, pair: usize, p: Vec2, under: bool) -> Vec3 {
    let mut sum = Vec3::ZERO;
    let mut n = 0.0;
    for k in 0..14 {
        let (s, c) = (k as f32 * 2.399).sin_cos();
        let q = p + vec2(c, s) * step(kind) * 0.42 * (k as f32 / 14.0).sqrt();
        if let Some(s) = skin.look(pair, q, under, 0.05) {
            // The light of a mirror, as it is with the sun behind you.
            let blue = vec3(0.012, 0.165, 0.62) * s.film.y.min(1.0);
            let blue = if kind == Kind::Morpho {
                blue
            } else {
                Vec3::ZERO
            };
            sum += s.colour * 1.15 + s.through * 0.10 + blue;
            n += 1.0;
        }
    }
    sum / f32::max(n, 1.0)
}

/// Both faces of one wing of the left side, or its mirror image.
fn blade(body: &mut Body, skin: &WingSkin, kind: Kind, pair: usize, side: f32) {
    let (low, size) = skin.reach(pair);
    let gap = step(kind);
    let across = (size.x / gap).ceil() as usize;
    let rows = (size.y / gap).ceil() as usize;
    let cell = vec2(size.x / across as f32, size.y / rows as f32);
    // Points just outside are drawn in to the edge, so that it runs smooth.
    let place = |i: usize, j: usize| {
        let mut p = low + cell * vec2(i as f32, j as f32);
        for _ in 0..3 {
            let d = skin.outside(pair, p) + 0.02;
            if d <= 0.0 || d > gap * 1.5 {
                break;
            }
            let e = 0.12;
            let slope = vec2(
                skin.outside(pair, p + Vec2::X * e) - skin.outside(pair, p - Vec2::X * e),
                skin.outside(pair, p + Vec2::Y * e) - skin.outside(pair, p - Vec2::Y * e),
            );
            p -= slope.normalize_or_zero() * d;
        }
        p
    };
    let points: Vec<Vec2> = (0..(across + 1) * (rows + 1))
        .map(|k| place(k % (across + 1), k / (across + 1)))
        .collect();
    let inside: Vec<bool> = points
        .iter()
        .map(|&p| skin.outside(pair, p) < 0.05)
        .collect();
    let turn = lie(kind, pair);
    let bone = (1 + 2 * pair + usize::from(side < 0.0)) as u8;
    let mirror = |v: Vec3| vec3(v.x * side, v.y, v.z);
    for (up, under) in [(1.0f32, false), (-1.0, true)] {
        let mut at = vec![u32::MAX; points.len()];
        for (k, &p) in points.iter().enumerate().filter(|&(k, _)| inside[k]) {
            at[k] = body.vertices.len() as u32;
            let z = |p| skin.height(pair, p);
            let e = 0.25;
            let n = vec3(
                z(p - Vec2::X * e) - z(p + Vec2::X * e),
                2.0 * e,
                z(p - Vec2::Y * e) - z(p + Vec2::Y * e),
            );
            let flat = vec3(p.x, z(p) + 0.22 * up, p.y);
            body.vertices.push(Vertex {
                pos: mirror(HINGE[pair] + turn * flat),
                normal: mirror(turn * n.normalize() * up),
                colour: field(skin, kind, pair, p, under),
                rough: if kind == Kind::Morpho && !under {
                    0.34
                } else {
                    0.62
                },
                hair: -1.0,
                grain: Vec3::X * side,
                loose: 0.0,
                bones: [bone, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        for j in 0..rows {
            for i in 0..across {
                let k = j * (across + 1) + i;
                let four = [k, k + 1, k + across + 1, k + across + 2].map(|k| at[k]);
                let [a, b, c, d] = four;
                for t in [[a, b, c], [b, d, c]] {
                    if t.iter().all(|&v| v != u32::MAX) {
                        body.indices.extend(t);
                    }
                }
            }
        }
    }
}

/// The body of one for a game, in metres, its feet at the ground. Draw both
/// sides.
#[must_use]
pub fn grow(kind: Kind) -> Body {
    let mut all = Body::default();
    // Chest, head, legs and feelers as the insect has them, on one bone.
    let insect = match kind {
        Kind::Monarch => Creature::monarch(4),
        Kind::Morpho => Creature::blue_morpho(4),
    };
    let whole = insect.grow(0.000_6);
    let posed = whole.posed(&insect.pose(Act::Rest, 0.4));
    let winged = |i: u32| (27..35).contains(&whole.vertices[i as usize].bones[0]);
    let chest = || {
        let on = posed.iter().zip(&whole.vertices);
        on.filter(|(_, v)| v.bones[0] == 2).map(|(p, _)| p.0)
    };
    let mid = chest().sum::<Vec3>() / chest().count().max(1) as f32;
    let mut at = vec![u32::MAX; posed.len()];
    for t in whole.indices.chunks_exact(3) {
        // Its legs are too thin for this net.
        let leg = |i: u32| (posed[i as usize].0.y - mid.y) * 1000.0 < -2.6;
        if t.iter().any(|&i| winged(i) || leg(i)) {
            continue;
        }
        for &i in t {
            let k = i as usize;
            if at[k] == u32::MAX {
                at[k] = all.vertices.len() as u32;
                let v = &whole.vertices[k];
                let brown = vec3(0.030, 0.019, 0.013)
                    + vec3(0.42, 0.29, 0.21) * v.colour.max_element().min(0.16);
                all.vertices.push(Vertex {
                    pos: (posed[k].0 - vec3(0.0, mid.y, 0.0)) * 1000.0 + Vec3::Y * CHEST,
                    normal: posed[k].1,
                    colour: if kind == Kind::Morpho {
                        brown
                    } else {
                        v.colour
                    },
                    rough: v.rough.clamp(0.2, 0.9),
                    hair: 0.0,
                    bones: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    ..*v
                });
            }
            all.indices.push(at[k]);
        }
    }
    // It stands on four; the front pair is drawn up to the chest.
    let mut clay = Clay { body: all };
    for side in [1.0f32, -1.0] {
        for (from, to) in [(6.0, 8.6), (4.0, 0.8)] {
            let way = [
                vec3(0.9 * side, CHEST - 1.8, from),
                vec3(3.4 * side, CHEST - 3.0, from * 0.4 + to * 0.6),
                vec3(4.6 * side, 3.6, to),
                vec3(5.4 * side, 0.9, to + 0.2 * (to - from)),
                vec3(6.0 * side, 0.15, to + 0.7 * (to - from)),
            ];
            clay.tube(&way, |t| 0.30 - 0.16 * t, Vec3::splat(0.016));
        }
    }
    let mut all = clay.body;
    let skin = match kind {
        Kind::Monarch => WingSkin::monarch(4),
        Kind::Morpho => WingSkin::morpho(4),
    };
    for pair in [1, 0] {
        for side in [1.0, -1.0] {
            blade(&mut all, &skin, kind, pair, side);
        }
    }
    for v in &mut all.vertices {
        v.pos *= 0.001;
    }
    all.rest = bones().into_iter().map(|p| p * 0.001).collect();
    all
}

/// One that flutters: a few beats, a short glide, never quite straight on,
/// and down on its feet where it wants to sit.
#[derive(Clone, Debug)]
pub struct Flutter {
    pub kind: Kind,
    /// Where its feet are.
    pub at: Vec3,
    /// Which way it looks: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    pub going: Vec3,
    /// 1 while it sits.
    pub sits: f32,
    /// Where in a beat its wings are: 0 up, 0.5 down.
    pub phase: f32,
    /// How hard it beats.
    beat: f32,
    bank: f32,
    time: f32,
    rest: Vec<Vec3>,
}

impl Flutter {
    #[must_use]
    pub fn new(kind: Kind, at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            kind,
            at,
            yaw,
            going: Vec3::ZERO,
            sits: 0.0,
            phase: (time * 3.7).fract(),
            beat: 1.0,
            bank: 0.0,
            time,
            rest: bones().into_iter().map(|p| p * 0.001).collect(),
        }
    }

    /// On by `dt` seconds towards `place`, to sit down there or to pass it.
    pub fn step(&mut self, dt: f32, place: Vec3, sit: bool) {
        self.time += dt;
        let t = self.time;
        let (fast, rate) = match self.kind {
            Kind::Monarch => (2.6, 9.5),
            Kind::Morpho => (3.2, 5.5),
        };
        let off = place - self.at;
        let far = off.length();
        if sit && far < 0.004 && self.going.length() < 0.25 {
            // Its feet have hold.
            self.at = place;
            self.going = Vec3::ZERO;
            self.sits = (self.sits + 3.0 * dt).min(1.0);
            self.beat *= (-8.0 * dt).exp();
            self.bank *= (-6.0 * dt).exp();
            return;
        }
        self.sits = (self.sits - 5.0 * dt).max(0.0);
        // It never goes the straight way until it is there.
        let stray = smooth(0.10, 0.9, far);
        let wild = vec3(
            (t * 2.1).sin() + 0.7 * (t * 4.7 + 1.0).sin(),
            0.8 * (t * 2.9 + 2.0).sin() + 0.6 * (t * 6.1).sin(),
            (t * 1.7 + 4.0).sin() + 0.7 * (t * 5.3).sin(),
        ) * 0.75
            * stray;
        let above =
            Vec3::Y * 0.35 * smooth(0.05, 0.5, off.with_y(0.0).length()) * f32::from(u8::from(sit));
        let to = off + above;
        let quick = fast * (1.0 - (-to.length() * 2.6 / fast).exp());
        let want = to.normalize_or_zero() * quick + wild;
        let push = (want - self.going).clamp_length_max(16.0 * dt);
        self.going += push;
        let glides = far > 0.6 && (t * 0.9).sin() + (t * 2.3).sin() > 1.0 && self.going.y < 0.4;
        let work = if glides { 0.0 } else { 1.0 };
        self.beat += (work - self.beat) * (1.0 - (-9.0 * dt).exp());
        self.phase = (self.phase + dt * rate * (0.25 + 0.75 * self.beat)).fract();
        // Every beat down throws the light body up.
        let bob = 0.42 * (self.phase * TAU).sin() * self.beat * smooth(0.02, 0.25, far);
        self.at += (self.going + Vec3::Y * bob) * dt;
        let flat = self.going.with_y(0.0);
        if flat.length() > 0.12 {
            let miss = (flat.x.atan2(flat.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            let turn = (miss * 7.0).clamp(-8.0, 8.0);
            self.yaw += turn * dt;
            self.bank += ((-0.09 * turn).clamp(-0.6, 0.6) - self.bank) * (1.0 - (-7.0 * dt).exp());
        }
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let sits = self.sits * self.sits * (3.0 - 2.0 * self.sits);
        let lift = 0.30 * (1.0 - sits) - 0.10 * self.beat * (self.phase * TAU).cos();
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_z(self.bank)
            * Quat::from_rotation_x(-lift);
        let mut joints = vec![(trunk, self.at + trunk * self.rest[0])];
        // At rest they stand shut above it, and open now and then in the sun.
        let slow = smooth(-0.2, 0.9, (t * 0.8).sin() + 0.4 * (t * 0.37).sin());
        let still = 1.42 - 1.15 * slow;
        for (i, side) in [(0, 1.0f32), (0, -1.0), (1, 1.0), (1, -1.0)] {
            let late = 0.05 * i as f32;
            let stroke = ((self.phase - late) * TAU).cos();
            let fly = 0.18 + self.beat * (0.22 + 0.95 * stroke);
            let up = fly + (still - fly) * sits;
            // The front edge leads, and the wing twists behind it.
            let twist = 0.32 * self.beat * ((self.phase - late) * TAU).sin() * (1.0 - sits);
            let turn = trunk * Quat::from_rotation_z(side * up) * Quat::from_rotation_x(twist);
            let k = joints.len();
            joints.push((turn.normalize(), self.at + trunk * self.rest[k]));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_finds_its_flower_and_sits_on_it() {
        for kind in [Kind::Monarch, Kind::Morpho] {
            let mut one = Flutter::new(kind, vec3(4.0, 1.0, -3.0), 0.0, 1.0);
            for place in [vec3(0.0, 0.6, 0.0), vec3(5.0, 1.4, 2.0)] {
                let mut sat = false;
                for _ in 0..60 * 20 {
                    let was = one.at;
                    one.step(1.0 / 60.0, place, true);
                    assert!(one.at.distance(was) < 0.09, "it jumped");
                    assert!(one.pose().joints.iter().all(|j| j.1.is_finite()));
                    sat |= one.sits >= 1.0;
                }
                assert!(sat && one.at == place, "{} off", one.at - place);
            }
        }
    }

    #[test]
    fn its_body_is_whole() {
        for (kind, wide) in [(Kind::Monarch, 0.099), (Kind::Morpho, 0.112)] {
            let body = grow(kind);
            let one = Flutter::new(kind, Vec3::ZERO, 0.0, 0.0);
            assert_eq!(one.pose().joints.len(), body.rest.len());
            let n = body.vertices.len() as u32;
            assert!(body.indices.iter().all(|&i| i < n));
            assert!(body.indices.len() / 3 < 60_000);
            for v in &body.vertices {
                assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
                assert!(usize::from(v.bones[0]) < body.rest.len());
            }
            let xs = body.vertices.iter().map(|v| v.pos.x);
            let span = xs.clone().fold(f32::MIN, f32::max) - xs.fold(f32::MAX, f32::min);
            assert!((span / wide - 1.0).abs() < 0.12, "{span} m across");
        }
    }
}
