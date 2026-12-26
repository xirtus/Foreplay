//! The body of an ostrich for a game: one skin on twenty bones, its plumes as
//! tufts of broad ribbons.

use super::{
    BALL, BROW, Coat, EYE_AT, LEG, Part, Plume, TAIL, WING, arm, down, dye, far, gullet, horn,
    lashes, look, neck, plumes,
};
use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::shape::{luck, nets};
use crate::wing::{Clay, Held};
use bevy_math::{Vec3, vec3};
use foreplay_eyes::AnimalEye;

pub(super) const TRUNK: usize = 0;
pub(super) const RUMP: usize = 1;
pub(super) const NAPE: usize = 2;
pub(super) const SKULL: usize = 7;
/// Hip, knee, hock, the joint over the toes and the toes, left and right.
pub(super) const LEGS: [usize; 2] = [8, 13];
pub(super) const WINGS: usize = 18;
/// Where the neck bends, down from the skull, 0..1, the lowest first.
pub(super) const BENDS: [f32; 5] = [0.80, 0.66, 0.52, 0.37, 0.21];
const NOD: f32 = 0.055;
/// How far ahead on the big toe it bends.
pub(super) const BALLS: f32 = 88.0;

/// Its joints at rest, in millimetres.
#[must_use]
pub fn joints() -> Vec<Vec3> {
    let mut all = vec![vec3(0.0, LEG[0].y, LEG[0].z), TAIL[0]];
    all.extend(BENDS.map(|t| neck(t).0));
    all.push(neck(NOD).0);
    let [hip, knee, hock, ankle, tip] = LEG;
    let way = (tip - ankle).with_y(0.0).normalize();
    let toes = ankle.with_y(16.0) + way * BALLS;
    for s in [1.0, -1.0] {
        all.extend([hip, knee, hock, ankle, toes].map(|p| p * vec3(s, 1.0, 1.0)));
    }
    all.extend([1.0, -1.0].map(|s| WING[0] * vec3(s, 1.0, 1.0)));
    all
}

fn four(shares: &mut [(usize, f32)]) -> Held {
    shares.sort_by(|a, b| b.1.total_cmp(&a.1));
    let all: f32 = shares.iter().take(4).map(|s| s.1).sum();
    let mut held = ([0u8; 4], [0.0f32; 4]);
    for (k, s) in shares.iter().take(4).enumerate() {
        held.0[k] = s.0 as u8;
        held.1[k] = s.1 / all;
    }
    held
}

/// The bones that a place on its skin at rest hangs on.
#[must_use]
pub fn held(part: Part, p: Vec3) -> Held {
    if part == Part::Leg {
        let leg = LEGS[usize::from(p.x < 0.0)];
        let [_, _, hock, ankle, tip] = LEG;
        let (p, root) = (vec3(p.x.abs(), p.y, p.z), ankle.with_y(0.0));
        let shank = smooth(hock.y + 46.0, hock.y - 46.0, p.y + 0.25 * (p.z - hock.z));
        let foot = smooth(ankle.y + 34.0, ankle.y - 20.0, p.y - 0.30 * (p.z - ankle.z));
        let ahead = (p - root).dot((tip - ankle).with_y(0.0).normalize());
        let toes = smooth(BALLS - 24.0, BALLS + 24.0, ahead) * foot;
        return four(&mut [
            (leg + 1, 1.0 - shank),
            (leg + 2, shank * (1.0 - foot)),
            (leg + 3, foot * shank * (1.0 - toes)),
            (leg + 4, toes * shank),
        ]);
    }
    let (away, t) = gullet(p);
    // Its bill lies far from the neck, but goes with the skull.
    let head = p.distance(BROW) < 190.0 && p.y > BROW.y - 110.0;
    let on = if head { 1.0 } else { smooth(75.0, 15.0, away) };
    let mut all = Vec::with_capacity(8);
    let mut left = on;
    let nod = if p.z > BROW.z - 30.0 && head {
        1.0
    } else {
        smooth(NOD + 0.045, NOD - 0.045, t)
    };
    all.push((SKULL, left * nod));
    left *= 1.0 - nod;
    for (k, bend) in BENDS.iter().enumerate().rev() {
        let past = smooth(bend + 0.065, bend - 0.065, t);
        all.push((NAPE + k, left * past));
        left *= 1.0 - past;
    }
    let tail = {
        let way = TAIL[1] - TAIL[0];
        smooth(-0.35, 0.35, (p - TAIL[0]).dot(way) / way.length_squared())
    };
    let rest = left + 1.0 - on;
    all.push((RUMP, rest * tail));
    all.push((TRUNK, rest * (1.0 - tail)));
    four(&mut all)
}

/// The bones that a plume hangs on.
#[must_use]
pub fn held_plume(f: &Plume) -> Held {
    match f.coat {
        Coat::Wing | Coat::Arm => (
            [(WINGS + usize::from(f.root.x < 0.0)) as u8, 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
        ),
        Coat::Tail => ([RUMP as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        Coat::Body => held(Part::Trunk, f.root),
    }
}

/// A flat ribbon of `n` faces along `at`, half as wide as `fat` says.
fn ribbon(
    c: &mut Clay,
    n: usize,
    at: impl Fn(f32) -> Vec3,
    fat: impl Fn(f32) -> f32,
    out: Vec3,
    tint: impl Fn(f32) -> Vec3,
    rough: f32,
    held: Held,
) {
    let from = c.body.vertices.len() as u32;
    let e = 0.5 / n as f32;
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let way = at((t + e).min(1.0)) - at((t - e).max(0.0));
        let side = way.cross(out).normalize_or(Vec3::X);
        let up = side.cross(way).normalize_or(out);
        for x in [-1.0f32, 1.0] {
            c.body.vertices.push(Vertex {
                pos: at(t) + side * x * fat(t),
                // Round, so that light falls on it as on a bundle.
                normal: (up + side * x * 0.7 + out * 0.4).normalize_or(out),
                colour: tint(t),
                rough,
                hair: 0.0,
                grain: way.normalize_or(Vec3::Z),
                loose: 0.0,
                bones: held.0,
                weights: held.1,
            });
        }
    }
    for i in 0..n as u32 {
        let a = from + 2 * i;
        c.body
            .indices
            .extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
    }
}

/// What shows between the plumes of its body.
const UNDER: Vec3 = Vec3::new(0.011, 0.010, 0.010);

struct Fine {
    head: f32,
    neck: f32,
    trunk: f32,
    leg: f32,
    foot: f32,
    plumes: f32,
    /// Tufts of barbs to one side of a shaft.
    tufts: usize,
    /// Half as wide as a tuft is at its root.
    barb: f32,
    down: f32,
}

/// The body for a game, in metres, standing: some 320,000 triangles.
#[must_use]
pub fn grow() -> Body {
    grown(&Fine {
        head: 1.9,
        neck: 5.5,
        trunk: 26.0,
        leg: 6.0,
        foot: 4.2,
        plumes: 0.42,
        tufts: 11,
        barb: 3.0,
        down: 0.085,
    })
}

/// The same from afar, some 32,000 triangles.
#[must_use]
pub fn grow_far() -> Body {
    grown(&Fine {
        head: 8.5,
        neck: 17.0,
        trunk: 60.0,
        leg: 19.0,
        foot: 13.0,
        plumes: 0.11,
        tufts: 3,
        barb: 9.0,
        down: 0.0,
    })
}

fn grown(fine: &Fine) -> Body {
    let mut c = Clay::default();
    let boxes = [
        (
            Part::Head,
            vec3(-80.0, 1870.0, 400.0),
            vec3(80.0, 2012.0, 672.0),
            fine.head,
        ),
        (
            Part::Neck,
            vec3(-130.0, 1070.0, 380.0),
            vec3(130.0, 1870.0, 660.0),
            fine.neck,
        ),
        (
            Part::Trunk,
            vec3(-300.0, 850.0, -700.0),
            vec3(300.0, 1430.0, 580.0),
            fine.trunk,
        ),
        (
            Part::Leg,
            vec3(-10.0, 150.0, -160.0),
            vec3(330.0, 1190.0, 290.0),
            fine.leg,
        ),
        (
            Part::Leg,
            vec3(0.0, -14.0, -150.0),
            vec3(290.0, 150.0, 260.0),
            fine.foot,
        ),
    ];
    let mut turn = 0.0f32;
    let mut chance = move || {
        turn += 1.0;
        luck(turn * 0.617, 23.0)
    };
    for (part, low, high, cell) in boxes {
        // Each reaches a little into the next, so no gap shows.
        let high = high + Vec3::splat(1.6 * cell);
        let skin = nets(low - Vec3::splat(1.6 * cell), high, cell, &|p| far(part, p));
        let sides: &[f32] = if part == Part::Leg {
            &[1.0, -1.0]
        } else {
            &[1.0]
        };
        for &s in sides {
            let side = vec3(s, 1.0, 1.0);
            let from = c.body.vertices.len() as u32;
            // Fewer plumes than it has would let its skin shine through.
            let tint = |p: Vec3| {
                let (away, t) = gullet(p);
                let collar = if away < 25.0 {
                    smooth(0.690, 0.705, t)
                } else {
                    1.0
                };
                match part {
                    Part::Trunk => UNDER,
                    Part::Neck => dye(part, p).lerp(UNDER, collar),
                    _ => dye(part, p),
                }
            };
            for (&p, &n) in skin.p.iter().zip(&skin.n) {
                let (bones, weights) = held(part, p * side);
                let horn = if part == Part::Head {
                    horn(p - BROW)
                } else {
                    0.0
                };
                c.body.vertices.push(Vertex {
                    pos: p * side,
                    normal: n * side,
                    colour: tint(p),
                    rough: 0.62 - 0.22 * horn,
                    hair: 0.0,
                    grain: Vec3::NEG_Y,
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
            for t in &skin.tris {
                let t = if s < 0.0 { [t[0], t[2], t[1]] } else { *t };
                c.body.indices.extend(t.map(|i| from + i as u32));
            }
            if fine.down == 0.0 {
                continue;
            }
            // Its hairlike down, fewer and thicker than they are.
            for t in &skin.tris {
                let [a, b, e] = t.map(|i| skin.p[i]);
                let p = (a + b + e) / 3.0;
                let d = down(part, p);
                let area = 0.5 * (b - a).cross(e - a).length();
                if chance() > area * d.many * fine.down {
                    continue;
                }
                let n = skin.n[t[0]];
                let stray = vec3(chance(), chance(), chance()) - 0.5;
                let way = d.way + stray * 0.8;
                let way = (way - n * way.dot(n)).normalize_or(Vec3::NEG_Y);
                let long = d.long * (0.8 + 0.7 * chance());
                let go = (way + n * d.up).normalize();
                let (root, go) = (p * side, go * side);
                let shade = d.colour * (0.7 + 0.5 * chance());
                ribbon(
                    &mut c,
                    1,
                    |t| root + go * long * t,
                    |t| d.fat * 4.5 * (1.0 - 0.85 * t),
                    n * side,
                    |_| shade,
                    0.55,
                    held(part, root),
                );
            }
        }
    }
    // The arms, which show when it opens its wings.
    let low = WING.into_iter().reduce(Vec3::min).unwrap() - 45.0;
    let high = WING.into_iter().reduce(Vec3::max).unwrap() + 45.0;
    let skin = nets(low, high, (0.35 * fine.trunk).max(8.0), &arm);
    for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
        let side = vec3(s, 1.0, 1.0);
        let from = c.body.vertices.len() as u32;
        for (&p, &n) in skin.p.iter().zip(&skin.n) {
            c.body.vertices.push(Vertex {
                pos: p * side,
                normal: n * side,
                colour: UNDER,
                rough: 0.75,
                hair: 0.0,
                grain: Vec3::NEG_Y,
                loose: 0.0,
                bones: [(WINGS + i) as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        for t in &skin.tris {
            let t = if s < 0.0 { [t[0], t[2], t[1]] } else { *t };
            c.body.indices.extend(t.map(|i| from + i as u32));
        }
    }
    for f in plumes(fine.plumes) {
        let on = held_plume(&f);
        // Fewer plumes are each broader.
        let wide = (0.55 / fine.plumes).sqrt().clamp(1.0, 2.6);
        ribbon(
            &mut c,
            4,
            |t| f.shaft(t),
            |t| 3.4 * wide * (1.0 - 0.6 * t),
            f.out,
            |t| f.dye(t),
            0.6,
            on,
        );
        for k in 0..fine.tufts {
            for side in [1.0f32, -1.0] {
                let t = 0.06 + 0.94 * (k as f32 + chance()) / fine.tufts as f32;
                let [a, b, e] = f.barb(t, side, [chance(), chance(), chance()]);
                let (a, b, e) = (a, a + (b - a) * 1.15, a + (e - a) * 1.15);
                let tint = f.dye(t) * (0.75 + 0.5 * chance());
                ribbon(
                    &mut c,
                    2,
                    |u| a.lerp(b, u).lerp(b.lerp(e, u), u),
                    |u| fine.barb * wide * (0.40 + 2.4 * u * (1.0 - u) - 0.32 * u),
                    f.out,
                    |_| tint,
                    0.6,
                    on,
                );
            }
        }
    }
    let skull = ([SKULL as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    for s in [1.0f32, -1.0] {
        let side = vec3(s, 1.0, 1.0);
        let at = BROW + EYE_AT * side;
        c.eye(
            AnimalEye::Ostrich,
            SKULL as u8,
            at,
            [look() * side * BALL, Vec3::Z],
            0.76,
        );
        if fine.down == 0.0 {
            continue;
        }
        for ([a, b, e], fat) in lashes() {
            let [a, b, e] = [a, b, e].map(|p| BROW + p * side);
            ribbon(
                &mut c,
                2,
                |u| a.lerp(b, u).lerp(b.lerp(e, u), u),
                |u| fat * 1.5 * (1.0 - 0.8 * u),
                Vec3::Y,
                |_| vec3(0.018, 0.013, 0.011),
                0.4,
                skull,
            );
        }
    }
    let above = |p: Vec3| p.y - BROW.y - super::lips(p.z - BROW.z);
    let hinge = BROW + vec3(0.0, -30.0, -8.0);
    c.part(SKULL as u8, hinge, above, |p| smooth(-6.0, 14.0, p.z - BROW.z));
    c.done(&joints())
}
