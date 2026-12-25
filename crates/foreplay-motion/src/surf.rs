// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Onto a surfboard: out of the water onto its deck, and from lying on it to
//! standing. No clips: hands and feet hold on to places on the deck and the
//! body goes where they let it.
//!
//! Everything here is seen from the board: its deck at `y = 0`, its nose at
//! `+z`. [`crate::swim::Stroke::Paddle`] is what goes on in between.

use crate::ik::limb;
use crate::skeleton::{Globals, Skeleton};
use crate::swim::{Moment, PRONE, Stroke, Swimmer};
use bevy_math::{Mat3, Quat, Vec3};

/// Seconds from the last stroke to standing.
pub const POP_UP: f32 = 1.10;
/// Seconds from the hands on the rails to lying on the board.
pub const CLIMB: f32 = 1.5;
/// Where the hips of somebody who paddles lie (`m` from the middle of the board).
pub const LIES: f32 = -0.16;
/// Wrist over the deck when the palm is flat on it.
const WRIST: f32 = 0.055;

fn ease(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 0 at both ends and 1 in the middle, flat at all three.
fn arc(a: f32, b: f32, x: f32) -> f32 {
    let m = 0.5 * (a + b);
    ease(a, m, x) * (1.0 - ease(m, b, x))
}

/// How far the palms are flat on the deck during a pop-up, for the fingers.
#[must_use]
pub fn planted(at: f32) -> f32 {
    let u = at * POP_UP;
    ease(0.05, 0.20, u) * (1.0 - ease(0.60, 0.80, u))
}

/// Out of the water behind the tail, along the board on the belly. `at` runs from 0, hands
/// on the rails, to 1, lying ready to paddle; `phase` counts kicks.
pub fn climb_on(s: &Swimmer, size: f32, at: f32, phase: f32, out: &mut Moment) {
    // the chest comes up over the tail first, then the board slides under it
    let (up, along) = (ease(0.05, 0.60, at), ease(0.12, 1.0, at));
    s.at(Stroke::Flutter, phase, 0.34 * arc(0.0, 0.95, at), out);
    let mut lying = Moment::default();
    s.at(Stroke::Paddle, 0.0, 0.0, &mut lying);
    // the kick dies down as the legs come out of the water
    let calm = ease(0.55, 1.0, at);
    for (now, to) in out.rot.iter_mut().zip(&lying.rot) {
        *now = now.slerp(*to, calm).normalize();
    }
    out.root = Vec3::new(0.0, -0.26 + (PRONE * size + 0.26) * up + 0.04 * arc(0.2, 0.9, at), -1.02 + (LIES * size + 1.02) * along);
    s.sk.fk(out.root, &out.rot, &mut out.globals);
    // hands on the rails: first near the tail, walked up once, then off to paddle
    let free = ease(0.76, 1.0, at);
    for k in 0..2 {
        let side = if k == 0 { 1.0 } else { -1.0 };
        let step = 0.15 * k as f32;
        let walk = ease(0.18 + step, 0.42 + step, at);
        let rail = Vec3::new(side * 0.235, 0.03 + 0.07 * arc(0.18 + step, 0.42 + step, at), -0.42 + 0.56 * walk);
        s.hold(k, rail, Vec3::new(side * 0.8, 0.5, -0.6), Vec3::NEG_Y, Vec3::new(-side * 0.15, -0.1, 1.0).normalize(), out);
        for j in s.arm(k) {
            out.rot[j] = out.rot[j].slerp(lying.rot[j], free).normalize();
        }
    }
    s.sk.fk(out.root, &out.rot, &mut out.globals);
}

/// The turn that lays a flat hand on the deck, fingers to the nose.
fn flat_hand(side: f32) -> Quat {
    let from = Mat3::from_cols(Vec3::X * side, Vec3::NEG_Y, (Vec3::X * side).cross(Vec3::NEG_Y));
    let along = Vec3::new(-side * 0.18, 0.0, 1.0).normalize();
    let to = Mat3::from_cols(along, Vec3::NEG_Y, along.cross(Vec3::NEG_Y));
    Quat::from_mat3(&(to * from.transpose())).normalize()
}

/// From lying to standing. `from` is the body as it lay, `to` the body as it would stand now;
/// `at` runs from 0 to 1. Goofy riders bring the right foot to the front.
#[must_use]
pub fn pop_up(sk: &Skeleton, size: f32, goofy: bool, at: f32, from: &Globals, to: &Globals) -> Globals {
    let j = |n: &str| sk.names.iter().position(|m| m == n).expect("our own skeleton");
    let u = at.clamp(0.0, 1.0) * POP_UP;
    // Hands down and chest up, hips up with the feet coming under, then upright.
    let (press, pike, rise) = (ease(0.10, 0.40, u), ease(0.26, 0.64, u), ease(0.52, 1.0, u));
    let mut g = Globals { pos: vec![Vec3::ZERO; sk.len()], rot: vec![Quat::IDENTITY; sk.len()] };

    let high = Vec3::new(to.pos[0].x * 0.5, 0.49 * size, -0.22 * size);
    let mut hips = from.pos[0] + Vec3::Y * 0.05 * press * (1.0 - pike);
    hips = hips.lerp(high, pike).lerp(to.pos[0], rise);
    // chest over the hands, turned a little the way the feet will stand
    let stand = to.rot[0];
    let round = stand * Vec3::Z;
    let yaw = round.x.atan2(round.z);
    let bent = Quat::from_rotation_y(yaw * 0.45) * Quat::from_rotation_x(1.50);
    g.pos[0] = hips;
    g.rot[0] = from.rot[0].slerp(bent, pike).slerp(stand, rise).normalize();

    let local = |g: &Globals, k: usize| sk.parents[k].map_or(g.rot[k], |p| g.rot[p].inverse() * g.rot[k]);
    let spine = ["Spine1", "Spine2", "Chest"].map(j);
    for k in spine {
        let p = sk.parents[k].expect("a spine has a parent");
        let arched = local(from, k) * Quat::from_rotation_x(-0.10 * press);
        let turn = arched.slerp(Quat::from_rotation_x(0.10), pike).slerp(local(to, k), rise);
        g.pos[k] = g.pos[p] + g.rot[p] * sk.offsets[k];
        g.rot[k] = (g.rot[p] * turn).normalize();
    }
    // the eyes stay on the water ahead the whole way
    let chest = spine[2];
    let (a, b) = (from.rot[j("Head")], to.rot[j("Head")]);
    let ahead = Quat::from_rotation_y(yaw * 0.12) * Quat::from_rotation_x(0.22);
    let head = a.slerp(ahead, pike).slerp(b, rise);
    let own = [("Neck1", 0.30), ("Neck2", 0.64), ("Head", 1.0), ("HeadEnd", 1.0)];
    for (name, share) in own {
        let k = j(name);
        let p = sk.parents[k].expect("a neck has a parent");
        g.pos[k] = g.pos[p] + g.rot[p] * sk.offsets[k];
        // at both ends the neck bends just as it does there
        let mid = g.rot[chest].slerp(head, share);
        let near = (g.rot[p] * local(from, k)).slerp(mid, ease(0.0, 0.35, u));
        g.rot[k] = near.slerp(g.rot[p] * local(to, k), ease(0.75, 1.0, u)).normalize();
    }

    // Hands: flat beside the ribs, one after the other off again. The front hand leaves last.
    for (n, word) in ["Left", "Right"].into_iter().enumerate() {
        let side = if n == 0 { 1.0 } else { -1.0 };
        let front = (n == 0) != goofy;
        let late = if front { 0.05 } else { 0.0 };
        let clav = j(&format!("{word}Shoulder"));
        let [arm, fore, hand] = ["Arm", "ForeArm", "Hand"].map(|q| j(&format!("{word}{q}")));
        let (down, off) = (ease(0.0, 0.20, u), ease(0.56 + late, 0.98, u));
        let p = sk.parents[clav].expect("a collar bone has a parent");
        g.pos[clav] = g.pos[p] + g.rot[p] * sk.offsets[clav];
        g.rot[clav] = (g.rot[p] * local(from, clav).slerp(Quat::IDENTITY, press).slerp(local(to, clav), rise)).normalize();
        g.pos[arm] = g.pos[clav] + g.rot[clav] * sk.offsets[arm];
        let place = Vec3::new(side * 0.20 * size, WRIST * size, from.pos[chest].z + 0.02 * size);
        let lift = Vec3::Y * 0.10 * arc(0.0, 0.20, u);
        // an arm that gets straight gives a little instead of locking
        let way = place + lift - g.pos[arm];
        let whole = sk.offsets[fore].length() + sk.offsets[hand].length();
        let (far, free, most) = (way.length(), 0.90 * whole, 0.985 * whole);
        let reach = if far > free { free + (most - free) * (1.0 - (-(far - free) / (most - free)).exp()) } else { far };
        let goal = g.pos[arm] + way * (reach / far.max(1e-3));
        let back = Vec3::new(side * 0.45, 0.45, -0.9);
        limb(sk, &mut g, [arm, fore, hand], goal, back);
        g.rot[hand] = flat_hand(side);
        // before and after it holds the deck the arm bends as it did there, or will
        blend(sk, &mut g, [arm, fore, hand], (from, 1.0 - down), (to, off));
        follow(sk, &mut g, hand);
    }
    // Feet: the back one lands first, over the fins; the front one goes through between the hands.
    for (n, word) in ["Left", "Right"].into_iter().enumerate() {
        let front = (n == 0) != goofy;
        let [leg, shin, foot] = ["Leg", "Shin", "Foot"].map(|q| j(&format!("{word}{q}")));
        let (a, b) = if front { (0.34, 0.76) } else { (0.28, 0.62) };
        let go = ease(a, b, u);
        let hop = Vec3::Y * (0.10 * size) * arc(a, b, u);
        let goal = from.pos[foot].lerp(to.pos[foot], go) + hop;
        let side = if n == 0 { 1.0 } else { -1.0 };
        g.pos[leg] = g.pos[0] + g.rot[0] * sk.offsets[leg];
        // the knees come up beside the chest
        let way = (to.pos[foot] - to.pos[leg]).normalize_or(Vec3::NEG_Y);
        let knee = to.pos[shin] - to.pos[leg];
        let knee = (knee - way * knee.dot(way)).normalize_or(to.rot[0] * Vec3::Z);
        let up = Vec3::new(side * 1.0, 0.10, 0.45).normalize();
        limb(sk, &mut g, [leg, shin, foot], goal, up.lerp(knee, ease(b - 0.10, POP_UP, u)));
        g.rot[foot] = from.rot[foot].slerp(to.rot[foot], ease(a + 0.08, b, u)).normalize();
        blend(sk, &mut g, [leg, shin, foot], (from, 1.0 - ease(a - 0.14, a + 0.14, u)), (to, 0.0));
        follow(sk, &mut g, foot);
    }
    g
}

/// Mixes a solved limb with how it is bent in two other poses, joint by joint.
fn blend(sk: &Skeleton, g: &mut Globals, joints: [usize; 3], from: (&Globals, f32), to: (&Globals, f32)) {
    let p = sk.parents[joints[0]].expect("a limb has a parent");
    let bend = |g: &Globals, p: usize, k: usize| g.rot[p].inverse() * g.rot[k];
    let [a, b, c] = joints;
    let mixed = [(p, a), (a, b), (b, c)].map(|(p, k)| {
        let own = bend(g, p, k).slerp(bend(from.0, p, k), from.1);
        own.slerp(bend(to.0, p, k), to.1)
    });
    for ((p, k), turn) in [(p, a), (a, b), (b, c)].into_iter().zip(mixed) {
        g.pos[k] = g.pos[p] + g.rot[p] * sk.offsets[k];
        g.rot[k] = (g.rot[p] * turn).normalize();
    }
}

/// Takes what hangs on a joint along with it.
fn follow(sk: &Skeleton, g: &mut Globals, from: usize) {
    for k in from + 1..sk.len() {
        let Some(p) = sk.parents[k] else { continue };
        let mut a = Some(p);
        while let Some(q) = a.filter(|q| *q > from) {
            a = sk.parents[q];
        }
        if a == Some(from) {
            g.pos[k] = g.pos[p] + g.rot[p] * sk.offsets[k];
            g.rot[k] = g.rot[p];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crouch on the board, sideways, made with the same limbs.
    fn crouch(sk: &Skeleton, goofy: bool) -> Globals {
        let mut m = Globals::default();
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let sign = if goofy { 1.0 } else { -1.0 };
        rot[0] = Quat::from_rotation_y(sign * 1.1) * Quat::from_rotation_x(0.3);
        sk.fk(Vec3::new(0.0, 0.58, 0.0), &rot, &mut m);
        for word in ["Left", "Right"] {
            let [a, b, c] = ["Leg", "Shin", "Foot"].map(|q| sk.find(&[&format!("{word}{q}")]).unwrap());
            let front = (word == "Left") != goofy;
            let ahead = m.rot[0] * Vec3::Z;
            limb(sk, &mut m, [a, b, c], Vec3::new(0.0, 0.08, if front { 0.32 } else { -0.37 }), ahead);
            m.rot[c] = Quat::from_rotation_y(sign * 1.3);
            follow(sk, &mut m, c);
        }
        m
    }

    #[test]
    fn a_pop_up_flows_and_its_hands_and_feet_hold_the_deck() {
        let s = Swimmer::default();
        for goofy in [false, true] {
            for phase in [0.0, 0.3, 0.7] {
                let mut lies = Moment::default();
                s.at(Stroke::Paddle, phase, 0.0, &mut lies);
                let mut from = lies.globals.clone();
                from.pos.iter_mut().for_each(|p| p.z += LIES);
                let to = crouch(&s.sk, goofy);
                let n = 220;
                let all: Vec<Globals> = (0..=n).map(|i| pop_up(&s.sk, 1.0, goofy, i as f32 / n as f32, &from, &to)).collect();
                for k in 0..s.sk.len() {
                    assert!(all[0].pos[k].distance(from.pos[k]) < 0.03, "starts lying: {} {}", s.sk.names[k], all[0].pos[k].distance(from.pos[k]));
                    assert!(all[n].pos[k].distance(to.pos[k]) < 0.03, "ends standing: {} {}", s.sk.names[k], all[n].pos[k].distance(to.pos[k]));
                }
                let dt = POP_UP / n as f32;
                for k in 0..s.sk.len() {
                    let pull = |i: usize| (all[i + 1].pos[k] - 2.0 * all[i].pos[k] + all[i - 1].pos[k]).length() / (dt * dt);
                    let worst = (1..n).max_by(|a, b| pull(*a).total_cmp(&pull(*b))).unwrap();
                    assert!(pull(worst) < 420.0,  "{goofy} {phase} {} pops at {:.2} s: {:.0} m/s2", s.sk.names[k], worst as f32 * dt, pull(worst));
                }
                // palms stay where they press
                for word in ["LeftHand", "RightHand"] {
                    let h = s.sk.find(&[word]).unwrap();
                    let (a, b) = (all[n * 21 / 110].pos[h], all[n * 54 / 110].pos[h]);
                    assert!(a.distance(b) < 0.02, "{word} slides {}", a.distance(b));
                    assert!((a.y - WRIST).abs() < 0.02, "{word} at {a}");
                }
                for g in &all {
                    for (k, p) in g.pos.iter().enumerate() {
                        let over = p.x.abs() < 0.2 && p.z.abs() < 0.8;
                        assert!(!over || p.y > -0.02, "{} goes through the deck: {p}", s.sk.names[k]);
                    }
                }
            }
        }
    }

    #[test]
    fn climbing_on_ends_ready_to_paddle() {
        let s = Swimmer::default();
        let (mut m, mut lies) = (Moment::default(), Moment::default());
        s.at(Stroke::Paddle, 0.0, 0.0, &mut lies);
        let mut last: Option<Globals> = None;
        for i in 0..=180 {
            climb_on(&s, 1.0, i as f32 / 180.0, i as f32 / 120.0 / 0.62, &mut m);
            if let Some(l) = &last {
                for k in 0..s.sk.len() {
                    let v = m.globals.pos[k].distance(l.pos[k]) * 180.0 / CLIMB;
                    assert!(v < 6.0, "{} {i}: {v:.1} m/s", s.sk.names[k]);
                }
            }
            last = Some(m.globals.clone());
        }
        for k in 0..s.sk.len() {
            let to = lies.globals.pos[k] + Vec3::Z * LIES;
            assert!(m.globals.pos[k].distance(to) < 0.02, "{} {}", s.sk.names[k], m.globals.pos[k].distance(to));
        }
    }
}
