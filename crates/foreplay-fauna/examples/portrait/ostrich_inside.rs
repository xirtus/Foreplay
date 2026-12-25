//! The ostrich without its coat: skeleton, muscles, organs, vessels and
//! nerves, in the millimetres of `foreplay_fauna::ostrich`.
//!
//! What sets it apart from birds that fly: a breastbone like a shallow bowl
//! with no keel, small breast muscles, shoulder bones grown into one, and pubic
//! bones that meet under the belly. Its strength is in thigh and calf. Below
//! the hock there are only sinews, long springs that give back much of what
//! each stride puts in. The third and fourth toe are all that is left. It has
//! no crop and no bladder of gall; the gizzard grinds with stones, and the hind gut is longer than
//! that of any other bird. Places are from general anatomy, not from a
//! dissection.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, RING, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, MEAT, RED, SOFT};
use crate::smooth;
use crate::trace::Tri;
use crate::{corner, sheet};
use bevy_math::{Vec3, vec3};
use foreplay_fauna::ostrich::{BALL, BROW, EYE_AT, LEG, TAIL, WING, neck};
use foreplay_fauna::shape::luck;
use std::f32::consts::{PI, TAU};

const WHITE: Vec3 = Vec3::new(0.70, 0.67, 0.60);
const GUT: Vec3 = Vec3::new(0.54, 0.27, 0.205);
const HIND: Vec3 = Vec3::new(0.36, 0.215, 0.135);
const LUNG: Vec3 = Vec3::new(0.62, 0.235, 0.20);
const LIVER: Vec3 = Vec3::new(0.150, 0.026, 0.017);

/// How much is taken away.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Open {
    Bones,
    Muscles,
    Inside,
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// A short piece of bone, round at both ends.
fn knob(c: &mut Clay, a: Vec3, b: Vec3, thick: f32) {
    c.rod(BONE, IVORY, &[a, a.lerp(b, 0.5), b], |t| {
        thick
            * (1.0 - (2.0 * t - 1.0).abs().powi(5))
                .max(0.0)
                .sqrt()
                .max(0.02)
    });
}

/// A broad flat muscle that lies on what is under it: `wide` and `deep` are
/// half its size across, in its middle.
fn strap(c: &mut Clay, dye: Vec3, way: &[Vec3], [wide, deep]: [f32; 2], core: Vec3) {
    let way = Bow::new(way);
    let long: f32 = way.way.windows(2).map(|w| w[0].distance(w[1])).sum();
    let skin = |u: f32, v: f32| {
        let p = way.at(v);
        let run = (way.at(v + 0.01) - way.at(v - 0.01)).normalize_or(Vec3::Y);
        let out = p - core.with_z(p.z);
        let out = (out - run * out.dot(run)).normalize_or(Vec3::X);
        let across = run.cross(out);
        let (s, k) = (u * TAU).sin_cos();
        let full = (v * PI).sin().max(0.0);
        p + across
            * (s * wide * (0.30 + 0.70 * full.powf(0.7)) * (1.0 - (2.0 * v - 1.0).abs().powi(20)))
            + out * (k * deep * (0.12 + 0.88 * full.powf(0.6)))
    };
    sheet(c.tris, MEAT, 36, 80, |u, v| {
        let mut k = corner(skin(u, v), crate::bent(skin, u, v), dye);
        if k.n.dot(k.p - way.at(v)) < 0.0 {
            k.n = -k.n;
        }
        // Sinew shows white at both ends.
        k.colour = dye.lerp(WHITE * 0.8, smooth(0.10, 0.02, v) + smooth(0.90, 0.98, v));
        k.uv = bevy_math::vec2(u * wide / 28.0, v * long * 0.35);
        k
    });
}

/// How many bones its neck has.
const NECK: usize = 17;

/// From the skull down the neck, up through the chest and along the back.
fn spine() -> Bow {
    let mut way: Vec<Vec3> = (0..=10).map(|i| neck(0.02 + 0.079 * i as f32).0).collect();
    way.extend([
        vec3(0.0, 1172.0, 500.0),
        vec3(0.0, 1192.0, 410.0),
        vec3(0.0, 1238.0, 310.0),
        vec3(0.0, 1282.0, 200.0),
        vec3(0.0, 1300.0, 70.0),
    ]);
    Bow::new(&way)
}

pub fn build(tris: &mut Vec<Tri>, open: Open) {
    let mut c = Clay { tris, mm: 1.0 };
    let back = spine();
    skull(&mut c, open);
    trunk(&mut c, &back);
    for side in [1.0f32, -1.0] {
        leg(&mut c, side);
        // An opened bird keeps the muscles of its far side.
        let bare = open == Open::Bones || (open == Open::Inside && side > 0.0);
        wing(&mut c, side);
        if open != Open::Bones {
            calf(&mut c, side, bare);
            throat(&mut c, &back, side);
            if !bare {
                flank(&mut c, side);
            }
            lines(&mut c, &back, side, open == Open::Inside);
        }
    }
    if open != Open::Bones {
        pipes(&mut c, &back);
    }
    if open == Open::Inside {
        organs(&mut c, &back);
    }
}

fn skull(c: &mut Clay, open: Open) {
    let b = |x: f32, y: f32, z: f32| BROW + vec3(x, y, z);
    // A small case for a brain smaller than either eye, and the thin wall
    // between the sockets.
    c.egg(
        BONE,
        IVORY,
        b(0.0, -1.0, -34.0),
        axes(25.0, 22.0, 23.0),
        0.015,
    );
    c.egg(BONE, IVORY, b(0.0, 17.0, -8.0), axes(19.0, 9.0, 32.0), 0.02);
    c.egg(BONE, IVORY, b(0.0, 0.0, 4.0), axes(3.0, 19.0, 32.0), 0.0);
    c.rod(
        BONE,
        IVORY,
        &[b(0.0, 12.0, 14.0), b(0.0, 4.0, 45.0), b(0.0, -8.0, 74.0)],
        |t| 10.0 - 4.0 * t,
    );
    c.bone(b(0.0, -20.0, -34.0), b(0.0, -24.0, 40.0), 4.2);
    for side in [1.0f32, -1.0] {
        let eye = BROW + EYE_AT * vec3(side, 1.0, 1.0);
        let wide = 1.22 * BALL;
        let ring = |a: f32, r: f32, out: f32| eye + vec3(side * out, a.sin() * r, a.cos() * r);
        let rim: Vec<Vec3> = (0..=20)
            .map(|k| ring((-0.08 + 0.66 * k as f32 / 20.0) * TAU, wide, -3.0))
            .collect();
        c.rod(BONE, IVORY, &rim, |t| 3.6 * (0.45 + 0.55 * (t * PI).sin()));
        // Little bony plates stiffen the front of the ball.
        let look = foreplay_fauna::ostrich::look() * vec3(side, 1.0, 1.0);
        let across = look.cross(Vec3::Y).normalize();
        let up = across.cross(look);
        for k in 0..15 {
            let on = |a: f32, r: f32| {
                let deep = (BALL * BALL - r * r).sqrt() - 0.4;
                eye + look * deep + (across * a.cos() + up * a.sin()) * r
            };
            let a = k as f32 / 15.0 * TAU;
            let mid = on(a, 20.3);
            let out = (mid - eye).normalize();
            let round = across * -a.sin() + up * a.cos();
            let along = (round + out * 0.10).normalize();
            c.egg(
                BONE,
                IVORY,
                mid,
                [along * 5.6, out * 1.1, out.cross(along) * 4.0],
                0.03,
            );
        }
        // The bar before the eye.
        c.rod(
            BONE,
            IVORY,
            &[
                b(15.0 * side, 16.0, 24.0),
                b(20.0 * side, 0.0, 27.0),
                b(19.0 * side, -23.0, 25.0),
            ],
            |t| 4.6 - 1.2 * t,
        );
        // Bar of the cheek, the loose bone its jaw hangs on, and the jaw.
        c.rod(
            BONE,
            IVORY,
            &[
                b(11.0 * side, -21.0, 66.0),
                b(22.0 * side, -28.0, 20.0),
                b(25.0 * side, -29.0, -30.0),
            ],
            |_| 2.2,
        );
        c.bone(
            b(22.0 * side, -8.0, -36.0),
            b(24.0 * side, -32.0, -31.0),
            5.0,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(8.0 * side, -31.0, 84.0),
                b(17.0 * side, -38.0, 40.0),
                b(24.0 * side, -40.0, -8.0),
                b(24.0 * side, -37.0, -42.0),
            ],
            |t| 3.4 + 2.0 * (t * PI).sin(),
        );
        // Horns of the tongue bone.
        c.rod(
            BONE,
            IVORY,
            &[
                b(2.0 * side, -38.0, 48.0),
                b(11.0 * side, -47.0, 5.0),
                b(20.0 * side, -42.0, -44.0),
            ],
            |t| 1.9 - 1.0 * t,
        );
        c.rod(
            SOFT,
            NERVE,
            &[
                eye - Vec3::X * side * 18.0,
                b(9.0 * side, -4.0, -12.0),
                b(4.0 * side, -8.0, -26.0),
            ],
            |_| 3.4,
        );
        if open == Open::Bones {
            continue;
        }
        for (from, mid, to, thick, dye) in [
            (
                [20.0, 2.0, -46.0],
                [30.0, -15.0, -36.0],
                [24.0, -36.0, -14.0],
                7.5,
                RED,
            ),
            (
                [14.0, -18.0, 12.0],
                [23.0, -26.0, 2.0],
                [23.0, -39.0, -16.0],
                6.5,
                DEEP,
            ),
            (
                [21.0, -6.0, -52.0],
                [28.0, -24.0, -52.0],
                [25.0, -38.0, -45.0],
                5.5,
                RED * 1.1,
            ),
        ] {
            let p = |[x, y, z]: [f32; 3]| b(x * side, y, z);
            c.meat(dye, &[p(from), p(mid), p(to)], thick);
        }
        c.meat(
            DEEP * 1.1,
            &[
                b(5.0 * side, -36.0, 62.0),
                b(10.0 * side, -42.0, 25.0),
                b(17.0 * side, -42.0, -20.0),
            ],
            5.0,
        );
    }
}

/// A bone of the back between two places, with its wings and crest.
fn vertebra(c: &mut Clay, [p, q]: [Vec3; 2], up: Vec3, thick: f32, crest: f32, wings: f32) {
    // Saddles at both ends, a waist between.
    c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| {
        let e = (2.0 * t - 1.0).abs();
        thick * (0.66 + 0.42 * e.powf(2.4)) * (1.0 - e.powi(18)).max(0.0).sqrt().max(0.02)
    });
    for side in [1.0f32, -1.0] {
        let x = Vec3::X * side;
        knob(
            c,
            p + (up + x) * thick * 0.35,
            p.lerp(q, 0.14) + (up * 0.95 + x * wings) * thick,
            0.44 * thick,
        );
        knob(
            c,
            q + (up + x) * thick * 0.35,
            p.lerp(q, 0.90) + (up * 1.15 + x * 0.70) * thick * 0.85,
            0.40 * thick,
        );
        // A bridge over the artery, and the little rib that grew on to it.
        knob(
            c,
            p.lerp(q, 0.06) + (x * wings - up * 0.45) * thick * 0.8,
            p.lerp(q, 0.62) + (x * 0.62 - up * 0.80) * thick,
            0.22 * thick,
        );
    }
    let mid = p.lerp(q, 0.5);
    knob(
        c,
        mid + up * 0.4 * thick,
        mid + up * (thick + crest),
        0.34 * thick,
    );
}

/// The bones of the neck end here along [`spine`].
fn joints() -> Vec<f32> {
    let share: Vec<f32> = (0..NECK + 5)
        .map(|i| 0.42 + 0.62 * smooth(0.0, 5.0, i as f32) - 0.22 * smooth(12.0, 18.0, i as f32))
        .collect();
    let all: f32 = share.iter().sum();
    let mut at = vec![0.0f32];
    for s in &share {
        at.push(at[at.len() - 1] + s / all);
    }
    at
}

fn trunk(c: &mut Clay, back: &Bow) {
    let at = joints();
    for (i, w) in at.windows(2).enumerate() {
        let far = i as f32 / (at.len() - 2) as f32;
        let gap = (w[1] - w[0]) * 0.035;
        let ends = [back.at(w[0] + gap), back.at(w[1] - gap)];
        let up = back.back((w[0] + w[1]) * 0.5);
        let up = if i > 2 && up.z > 0.0 && i < NECK {
            -up
        } else {
            up
        };
        let crest = 3.0 + 40.0 * smooth(0.74, 0.95, far);
        vertebra(c, ends, up, 11.0 + 9.0 * far, crest, 1.05);
    }
    // The hip shield: a steep narrow roof, grown together with the back.
    for i in 0..12 {
        let z = 55.0 - 46.0 * i as f32;
        let y = 1300.0 - 0.10 * (55.0 - z);
        c.bone(
            vec3(0.0, y, z),
            vec3(0.0, y - 4.4, z - 44.0),
            19.0 - 0.6 * i as f32,
        );
    }
    for i in 0..8 {
        let f = |k: f32| TAIL[0].lerp(TAIL[1], -0.25 + 1.2 * k / 8.0);
        let (p, q) = (f(i as f32), f(i as f32 + 0.9));
        c.bone(p, q, 11.0 - 0.7 * i as f32);
        let x = Vec3::X * (24.0 - 1.8 * i as f32);
        c.bone(p.lerp(q, 0.5) - x, p.lerp(q, 0.5) + x, 4.0);
    }
    for side in [1.0f32, -1.0] {
        let blade = move |u: f32, v: f32| {
            // `u` along it from the front, `v` down from the ridge.
            let z = 95.0 - 595.0 * u;
            let tall = 26.0 + 74.0 * smooth(0.0, 0.32, u) * (1.0 - 0.55 * smooth(0.42, 1.0, u));
            let top = 1322.0 - 62.0 * u * u - 20.0 * smooth(0.12, 0.0, u);
            let x = 9.0
                + 46.0
                    * smooth(0.0, 1.0, v)
                    * (0.6 + 0.5 * smooth(0.0, 0.35, u) * smooth(1.0, 0.5, u));
            vec3(side * x, top - tall * v, z)
        };
        for face in [0.0f32, 5.0] {
            sheet(c.tris, BONE, 90, 30, |u, v| {
                let n = crate::bent(blade, u, v);
                let n = if n.x * side < 0.0 { -n } else { n };
                let out = if face == 0.0 { n } else { -n };
                corner(blade(u, v) - n * face, out, IVORY)
            });
        }
        let edge: Vec<Vec3> = (0..=20).map(|i| blade(i as f32 / 20.0, 1.0)).collect();
        c.rod(BONE, IVORY, &edge, |_| 5.5);
        let hip = LEG[0] * vec3(side, 1.0, 1.0);
        let cup = hip - Vec3::X * side * 32.0;
        c.egg(BONE, IVORY, cup, axes(17.0, 38.0, 40.0), 0.03);
        // Seat bone, and the pubic bone, which meets its fellow and turns up:
        // the belly rests on it when the bird sits.
        c.rod(
            BONE,
            IVORY,
            &[
                cup + vec3(0.0, -4.0, -26.0),
                vec3(66.0 * side, 1128.0, -300.0),
                vec3(48.0 * side, 1100.0, -480.0),
            ],
            |t| 9.5 - 3.0 * t,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                cup + vec3(0.0, -24.0, -12.0),
                vec3(76.0 * side, 1062.0, -270.0),
                vec3(46.0 * side, 1000.0, -420.0),
                vec3(9.0 * side, 962.0, -430.0),
                vec3(5.0 * side, 940.0, -350.0),
            ],
            |t| 8.0 + 3.0 * smooth(0.7, 1.0, t),
        );
        // Ribs. Those in the middle reach the breastbone.
        for k in 0..9 {
            let s = k as f32 / 8.0;
            let root = back.at(0.80 + 0.19 * (1.0 - s).max(0.0) * 0.0 + 0.19 * s);
            let z = root.z;
            let wide = 122.0 + 42.0 * (s * PI * 0.62).sin();
            let whole = (1..=6).contains(&k);
            let low = if whole { 985.0 } else { 1080.0 };
            let turn = vec3(wide * side, 0.5 * (root.y + low) - 40.0, z - 52.0);
            c.rod(
                BONE,
                IVORY,
                &[
                    root + vec3(12.0 * side, 4.0, 0.0),
                    vec3(0.72 * wide * side, root.y - 26.0, z - 20.0),
                    vec3(0.99 * wide * side, 0.60 * root.y + 0.40 * low, z - 44.0),
                    turn,
                ],
                |t| 6.2 - 1.6 * t,
            );
            if whole {
                let foot = plate(0.5 + 0.47 * side, 0.12 + 0.62 * (6 - k) as f32 / 5.0);
                c.rod(
                    BONE,
                    IVORY,
                    &[
                        turn,
                        turn.lerp(foot, 0.5) + vec3(4.0 * side, -26.0, 0.0),
                        foot,
                    ],
                    |t| 4.6 + 1.4 * t,
                );
            }
            if (1..6).contains(&k) {
                let p = vec3(0.99 * wide * side, 0.60 * root.y + 0.40 * low, z - 44.0);
                c.bone(p, p + vec3(3.0 * side, 26.0, -44.0), 4.4);
            }
        }
        // Raven bone and shoulder blade are one piece.
        let shoulder = WING[0] * vec3(side, 1.0, 1.0);
        c.rod(
            BONE,
            IVORY,
            &[
                shoulder + vec3(-8.0 * side, 0.0, 6.0),
                vec3(104.0 * side, 1110.0, 330.0),
                vec3(50.0 * side, 1010.0, 368.0),
            ],
            |t| 12.0 + 7.0 * t,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                shoulder + vec3(-8.0 * side, 0.0, 0.0),
                vec3(136.0 * side, 1262.0, 130.0),
                vec3(112.0 * side, 1292.0, 20.0),
            ],
            |t| 10.0 - 5.0 * t,
        );
    }
    for face in [1.0f32, -1.0] {
        sheet(c.tris, BONE, 60, 60, |u, v| {
            let n = crate::bent(plate, u, v);
            let n = if n.y > 0.0 { -n } else { n };
            corner(plate(u, v) + n * 4.5 * face, n * face, IVORY)
        });
    }
    let brim: Vec<Vec3> = (0..=40)
        .map(|k| {
            let a = k as f32 / 40.0 * 4.0;
            let f = a.fract();
            let (u, v) = match a as usize {
                0 => (f, 0.0),
                1 => (1.0, f),
                2 => (1.0 - f, 1.0),
                3 => (0.0, 1.0 - f),
                _ => (0.0, 0.0),
            };
            plate(u, v)
        })
        .collect();
    c.rod(BONE, IVORY, &brim, |_| 6.5);
}

/// The breastbone: a bowl with no keel.
fn plate(u: f32, v: f32) -> Vec3 {
    let x = 2.0 * u - 1.0;
    let wide = 96.0 + 22.0 * smooth(0.0, 0.4, v) - 38.0 * smooth(0.6, 1.0, v);
    vec3(
        x * wide,
        930.0 + 62.0 * x * x + 60.0 * smooth(0.45, 0.0, v) * (1.0 - 0.4 * x * x),
        372.0 - 235.0 * v - 26.0 * x * x * v,
    )
}

fn wing(c: &mut Clay, side: f32) {
    let p = WING.map(|p| p * vec3(side, 1.0, 1.0));
    c.bone(p[0], p[1], 10.0);
    c.bone(p[1], p[2] + Vec3::Y * 6.0, 5.6);
    c.bone(p[1] - Vec3::Y * 12.0, p[2] - Vec3::Y * 8.0, 4.4);
    // Three fingers, two with a claw.
    c.bone(p[2], p[2].lerp(p[3], 0.62), 6.0);
    c.bone(p[2].lerp(p[3], 0.66), p[3], 4.6);
    c.bone(
        p[2] + vec3(0.0, -10.0, 12.0),
        p[2].lerp(p[3], 0.55) + vec3(0.0, -8.0, 14.0),
        4.0,
    );
    c.bone(
        p[2] + vec3(0.0, 10.0, 6.0),
        p[2] + vec3(0.0, 10.0, 34.0),
        3.6,
    );
    let claw = [
        p[3],
        p[3] + vec3(0.0, -13.0, -5.0),
        p[3] + vec3(0.0, -23.0, 1.0),
    ];
    c.rod(BONE, IVORY * 0.35, &claw, |t| 3.8 - 3.4 * t);
}

fn toes(side: f32) -> [Vec<Vec3>; 2] {
    let s = vec3(side, 1.0, 1.0);
    let foot = LEG[3];
    [
        [
            vec3(98.0, 70.0, -8.0),
            vec3(99.0, 44.0, 62.0),
            vec3(99.0, 34.0, 108.0),
            vec3(98.0, 25.0, 142.0),
            vec3(98.0, 9.0, 178.0),
        ]
        .to_vec(),
        [
            vec3(foot.x + 26.0, 62.0, -14.0),
            vec3(148.0, 36.0, 26.0),
            vec3(158.0, 28.0, 48.0),
            vec3(166.0, 24.0, 66.0),
            vec3(171.0, 20.0, 80.0),
            vec3(175.0, 12.0, 94.0),
        ]
        .to_vec(),
    ]
    .map(|t| t.into_iter().map(|p| p * s).collect())
}

fn leg(c: &mut Clay, side: f32) {
    let s = vec3(side, 1.0, 1.0);
    let [hip, knee, hock, ankle, _] = LEG.map(|p| p * s);
    // A short thick thigh bone, filled with air.
    knob(
        c,
        hip - Vec3::X * 28.0 * side,
        hip + vec3(16.0 * side, 14.0, 2.0),
        24.0,
    );
    c.bone(hip, knee, 25.0);
    for x in [15.0f32, -15.0] {
        c.egg(
            BONE,
            IVORY,
            knee + vec3(x, -6.0, -4.0),
            axes(15.0, 23.0, 25.0),
            0.02,
        );
    }
    // Two kneecaps, as no other animal has.
    c.egg(
        BONE,
        IVORY,
        knee + vec3(0.0, 13.0, 33.0),
        axes(14.0, 15.0, 9.0),
        0.04,
    );
    c.egg(
        BONE,
        IVORY,
        knee + vec3(0.0, -18.0, 36.0),
        axes(11.0, 13.0, 8.0),
        0.04,
    );
    let top = knee + vec3(0.0, -26.0, -4.0);
    c.bone(top, hock + Vec3::Y * 12.0, 21.0);
    c.rod(
        BONE,
        IVORY,
        &[
            top + vec3(23.0 * side, 0.0, -10.0),
            top.lerp(hock, 0.35) + vec3(20.0 * side, 0.0, -3.0),
            top.lerp(hock, 0.68) + vec3(11.0 * side, 0.0, 0.0),
        ],
        |t| 8.0 - 5.5 * t,
    );
    for x in [13.0f32, -13.0] {
        c.egg(
            BONE,
            IVORY,
            hock + vec3(x, 8.0, 3.0),
            axes(11.0, 24.0, 25.0),
            0.015,
        );
        c.egg(
            BONE,
            IVORY,
            hock + vec3(x, -22.0, 1.0),
            axes(12.0, 11.0, 19.0),
            0.02,
        );
    }
    c.bone(hock - Vec3::Y * 18.0, ankle + Vec3::Y * 20.0, 19.0);
    // Two pulleys below, the inner far larger.
    let [big, small] = toes(side);
    c.egg(
        BONE,
        IVORY,
        big[0] + vec3(0.0, 12.0, -16.0),
        axes(18.0, 21.0, 21.0),
        0.0,
    );
    c.egg(
        BONE,
        IVORY,
        small[0] + vec3(-4.0 * side, 10.0, -14.0),
        axes(10.0, 15.0, 15.0),
        0.0,
    );
    for (toe, thick) in [(&big, 14.0f32), (&small, 8.5)] {
        let n = toe.len() - 1;
        for k in 0..n - 1 {
            let thin = 1.0 - 0.32 * k as f32 / n as f32;
            let (a, b) = (toe[k], toe[k + 1]);
            c.bone(a.lerp(b, 0.04), a.lerp(b, 0.96), thick * thin);
        }
        let (a, b) = (toe[n - 1], toe[n]);
        c.rod(
            BONE,
            IVORY * 0.42,
            &[a, a.lerp(b, 0.55) + Vec3::Y * 2.0, b],
            |t| thick * 0.72 * (1.0 - 0.93 * t * t),
        );
    }
}

/// The lower leg: bellies above, sinews below, over the hock and to the toes.
fn calf(c: &mut Clay, side: f32, bare: bool) {
    let s = vec3(side, 1.0, 1.0);
    let [_, knee, hock, ankle, _] = LEG.map(|p| p * s);
    let on = |t: f32, x: f32, z: f32| knee.lerp(hock, t) + vec3(x * side, 0.0, z);
    for (from, belly, end, thick, dye) in [
        // The two heads of the great calf muscle, and one inside.
        (
            [0.02, 26.0, -26.0],
            [0.27, 30.0, -34.0],
            [0.66, 8.0, -28.0],
            40.0,
            RED,
        ),
        (
            [0.03, -20.0, -26.0],
            [0.26, -26.0, -32.0],
            [0.62, -7.0, -27.0],
            37.0,
            RED * 0.92,
        ),
        (
            [0.00, 2.0, -34.0],
            [0.30, 2.0, -48.0],
            [0.60, 0.0, -30.0],
            33.0,
            DEEP * 1.15,
        ),
        // Those that lift the foot and straighten the toes.
        (
            [0.02, 24.0, 20.0],
            [0.26, 30.0, 18.0],
            [0.63, 14.0, 17.0],
            27.0,
            RED * 1.08,
        ),
        (
            [0.03, -4.0, 28.0],
            [0.27, -8.0, 34.0],
            [0.68, -4.0, 20.0],
            26.0,
            DEEP * 1.25,
        ),
        // The long benders of the toes.
        (
            [0.10, 14.0, -18.0],
            [0.36, 15.0, -21.0],
            [0.74, 9.0, -21.0],
            19.0,
            DEEP,
        ),
    ] {
        if bare {
            continue;
        }
        let p = |[t, x, z]: [f32; 3]| on(t, x, z);
        c.meat(dye, &[p(from), p(belly), p(end)], thick);
    }
    let shank = |t: f32, x: f32, z: f32| hock.lerp(ankle, t) + vec3(x * side, 0.0, z);
    let [big, small] = toes(side);
    // The Achilles sinew runs on to the back of the shank.
    c.rod(
        BONE,
        WHITE,
        &[
            on(0.56, 2.0, -30.0),
            on(0.80, 1.0, -30.0),
            shank(-0.02, 0.0, -34.0),
            shank(0.12, 0.0, -29.0),
            shank(0.34, 0.0, -20.0),
        ],
        |t| 10.0 - 4.5 * t,
    );
    for (x, z, toe, r) in [
        (6.0f32, -27.0f32, &big, 6.2f32),
        (-6.0, -27.0, &big, 5.6),
        (13.0, -21.0, &small, 4.2),
    ] {
        let mut way = vec![
            on(0.68, x, -23.0),
            on(0.88, x, -27.0),
            shank(0.0, x, z - 8.0),
            shank(0.25, x, z - 2.0),
            shank(0.80, x, z),
            shank(0.98, x, z - 2.0),
        ];
        way.extend(
            toe.iter()
                .take(toe.len() - 1)
                .map(|p| *p - Vec3::Y * 0.42 * p.y),
        );
        c.rod(BONE, WHITE, &way, |_| r);
    }
    for (x, toe, r) in [(-3.0f32, &big, 5.4f32), (12.0, &small, 3.6)] {
        let mut way = vec![
            on(0.62, x, 20.0),
            on(0.88, x, 22.0),
            shank(0.0, x, 27.0),
            shank(0.18, x, 21.0),
            shank(0.82, x, 20.0),
        ];
        way.extend(
            toe.iter()
                .take(toe.len() - 1)
                .enumerate()
                .map(|(k, p)| *p + Vec3::Y * (17.0 - 3.0 * k as f32)),
        );
        c.rod(BONE, WHITE, &way, |_| r);
    }
    // Straps that hold them down at the hock.
    for (t, r) in [(-0.075f32, 30.0f32), (0.075, 27.0)] {
        let band: Vec<Vec3> = (0..=16)
            .map(|k| {
                let a = -0.5 * PI + PI * (k as f32 / 16.0 - 0.5) * 1.15 + PI;
                shank(t, r * a.cos() * 0.95, -r * a.sin().abs() - 3.0).with_y(shank(t, 0.0, 0.0).y)
            })
            .collect();
        c.rod(BONE, WHITE * 0.95, &band, |_| 3.6);
    }
    // Cushions of fat under its toes.
    for (toe, r) in [(&big, 17.0f32), (&small, 10.0)] {
        for p in &toe[..toe.len() - 1] {
            c.egg(
                SOFT,
                vec3(0.62, 0.45, 0.20),
                p.with_y(0.45 * r),
                axes(0.95 * r, 0.44 * r, 1.25 * r),
                0.08,
            );
        }
    }
    // Knee straps.
    c.rod(
        BONE,
        WHITE,
        &[
            knee + vec3(0.0, 40.0, 24.0),
            knee + vec3(0.0, 0.0, 42.0),
            on(0.12, 0.0, 26.0),
        ],
        |_| 9.0,
    );
}

/// Muscles of one side of thigh, belly, breast, shoulder and tail.
fn flank(c: &mut Clay, side: f32) {
    let v = |x: f32, y: f32, z: f32| vec3(x * side, y, z);
    let (hips, chest) = (v(30.0, 1090.0, 0.0), v(0.0, 1090.0, 0.0));
    let knee = LEG[1] * vec3(side, 1.0, 1.0);
    // The broad one over the thigh: a fan from the edge of the hip shield.
    for k in 0..9 {
        let t = k as f32 / 8.0;
        let from = v(
            38.0 + 22.0 * (t * PI).sin(),
            1300.0 - 34.0 * t,
            80.0 - 400.0 * t,
        );
        let to = knee + vec3(10.0 * side, 30.0 - 22.0 * t, 30.0 - 46.0 * t);
        let mid = from.lerp(to, 0.52) + vec3((66.0 - 18.0 * t) * side, 24.0, -8.0);
        let dye = RED * (0.92 + 0.16 * ((k * 5) % 4) as f32 / 3.0);
        strap(c, dye, &[from, mid, to], [40.0, 24.0], hips);
    }
    for (from, mid, to, thick, dye) in [
        // Along the back of the thigh, to the outside of the shin.
        (
            v(52.0, 1252.0, -330.0),
            v(150.0, 1110.0, -190.0),
            v(152.0, 930.0, 40.0),
            46.0,
            RED * 0.92,
        ),
        (
            v(46.0, 1226.0, -430.0),
            v(132.0, 1050.0, -260.0),
            v(128.0, 850.0, -20.0),
            42.0,
            RED * 1.06,
        ),
        (
            v(50.0, 1150.0, -460.0),
            v(108.0, 1000.0, -280.0),
            v(112.0, 850.0, -30.0),
            38.0,
            DEEP * 1.2,
        ),
        // In front of it.
        (
            v(40.0, 1295.0, 88.0),
            v(128.0, 1190.0, 150.0),
            v(140.0, 1062.0, 156.0),
            36.0,
            RED * 1.1,
        ),
        (
            v(100.0, 1180.0, -80.0),
            v(140.0, 1105.0, 40.0),
            v(146.0, 1050.0, 130.0),
            44.0,
            DEEP * 1.1,
        ),
        (
            v(70.0, 1130.0, -160.0),
            v(104.0, 1040.0, -20.0),
            v(128.0, 1016.0, 108.0),
            38.0,
            DEEP,
        ),
        // Tail.
        (
            v(26.0, 1262.0, -430.0),
            v(34.0, 1255.0, -520.0),
            v(12.0, 1282.0, -625.0),
            20.0,
            DEEP,
        ),
        (
            v(48.0, 1130.0, -480.0),
            v(48.0, 1170.0, -545.0),
            v(14.0, 1262.0, -628.0),
            22.0,
            RED,
        ),
        // Shoulder blade and arm.
        (
            v(108.0, 1290.0, 30.0),
            v(158.0, 1262.0, 130.0),
            v(158.0, 1204.0, 200.0),
            22.0,
            DEEP * 1.1,
        ),
        (
            v(24.0, 1282.0, 190.0),
            v(110.0, 1285.0, 190.0),
            v(158.0, 1205.0, 190.0),
            24.0,
            RED,
        ),
        (
            v(146.0, 1218.0, 215.0),
            v(206.0, 1192.0, 40.0),
            v(208.0, 1134.0, -118.0),
            20.0,
            RED * 1.08,
        ),
        (
            v(146.0, 1200.0, 210.0),
            v(192.0, 1150.0, 50.0),
            v(206.0, 1122.0, -110.0),
            17.0,
            DEEP * 1.1,
        ),
        (
            v(206.0, 1136.0, -120.0),
            v(224.0, 1160.0, -40.0),
            v(216.0, 1166.0, 62.0),
            14.0,
            RED,
        ),
        // The breast, small for so large a bird.
        (
            v(28.0, 942.0, 330.0),
            v(136.0, 1050.0, 330.0),
            v(154.0, 1190.0, 216.0),
            27.0,
            RED,
        ),
        (
            v(44.0, 930.0, 270.0),
            v(156.0, 1030.0, 290.0),
            v(160.0, 1184.0, 200.0),
            26.0,
            RED * 0.94,
        ),
        (
            v(56.0, 930.0, 210.0),
            v(166.0, 1030.0, 240.0),
            v(164.0, 1180.0, 188.0),
            24.0,
            RED * 1.05,
        ),
    ] {
        strap(
            c,
            dye,
            &[from, mid, to],
            [1.35 * thick, 0.80 * thick],
            chest,
        );
    }
    // Between the ribs, slanting.
    for k in 0..10 {
        let z = 330.0 - 34.0 * k as f32;
        let wide = 118.0 + 44.0 * smooth(330.0, 120.0, z);
        strap(
            c,
            DEEP * (1.0 + 0.10 * (k % 3) as f32),
            &[
                v(0.72 * wide, 1210.0, z + 14.0),
                v(wide, 1110.0, z - 14.0),
                v(0.88 * wide, 1000.0, z + 8.0),
            ],
            [25.0, 13.0],
            chest,
        );
    }
    // The belly wall, from the last ribs and breastbone to the pubic bone.
    for k in 0..9 {
        let t = k as f32 / 8.0;
        let low = 1.0 - t;
        strap(
            c,
            RED * (0.94 + 0.10 * (k % 2) as f32),
            &[
                v(18.0 + 138.0 * t, 912.0 + 178.0 * t, 160.0 - 40.0 * t),
                v(30.0 + 146.0 * t.sqrt(), 896.0 + 190.0 * t, -60.0),
                v(20.0 + 108.0 * t.sqrt(), 930.0 + 170.0 * t, -260.0),
                v(8.0 + 52.0 * t, 960.0 + 130.0 * t, -420.0 - 20.0 * low),
            ],
            [36.0, 14.0],
            chest,
        );
    }
    // Along the back.
    c.meat(
        DEEP * 1.1,
        &[
            v(20.0, 1236.0, 350.0),
            v(22.0, 1322.0, 160.0),
            v(17.0, 1345.0, 10.0),
        ],
        25.0,
    );
    c.meat(
        RED,
        &[
            v(46.0, 1222.0, 330.0),
            v(52.0, 1300.0, 160.0),
            v(36.0, 1326.0, 20.0),
        ],
        23.0,
    );
}

/// Slips of muscle that each leap over some bones of the neck.
fn throat(c: &mut Clay, back: &Bow, side: f32) {
    let at = joints();
    for k in 0..NECK {
        let (from, to) = (at[k], at[(k + 4).min(NECK + 2)]);
        let far = k as f32 / NECK as f32;
        for (up, x, dye) in [
            (0.80f32, 0.42f32, RED),
            (0.05, 0.95, DEEP * 1.15),
            (-0.75, 0.42, DEEP),
        ] {
            let lift = 15.0 + 11.0 * far * far;
            c.meat(
                dye * (0.93 + 0.14 * ((k * 5) % 3) as f32 / 2.0),
                &back.beside([from, to], up * lift, x * lift * side, 6),
                8.0 + 6.5 * far * far,
            );
        }
    }
}

/// Vessels and nerves of neck, wing and leg.
fn lines(c: &mut Clay, back: &Bow, side: f32, deep: bool) {
    let s = vec3(side, 1.0, 1.0);
    let [hip, knee, hock, ankle, _] = LEG.map(|p| p * s);
    let front = |up: f32, x: f32| back.beside([0.03, 0.80], up, x, 26);
    // The right vein of its neck is the larger.
    let fat = if side < 0.0 { 1.35 } else { 1.0 };
    c.rod(SOFT, VEIN, &front(-17.0, 21.0 * side), |t| {
        (4.4 + 2.4 * t) * fat
    });
    c.rod(SOFT, NERVE, &front(-11.0, 24.0 * side), |_| 2.0);
    c.rod(SOFT, ARTERY, &front(-21.0, 7.0 * side), |t| 3.0 + 1.6 * t);
    let way = |x: f32, z: f32| {
        let out = Vec3::X * side;
        [
            vec3(40.0 * side, 1200.0, -190.0),
            hip + out * (16.0 + x) + vec3(0.0, -34.0, -46.0 + z),
            knee + out * (18.0 + x) + vec3(0.0, -34.0, -58.0 + z),
            knee.lerp(hock, 0.45) + out * (20.0 + x) + Vec3::Z * (-16.0 + z),
            hock + out * (26.0 + 0.4 * x) + Vec3::Z * (-10.0 + 0.6 * z),
            hock.lerp(ankle, 0.5) + out * (20.0 + 0.4 * x) + Vec3::Z * (4.0 + 0.6 * z),
            ankle + out * (18.0 + 0.4 * x) + vec3(0.0, 10.0, 12.0 + 0.6 * z),
        ]
    };
    // They show where the muscles are gone, and below.
    let start = if deep && side > 0.0 { 0 } else { 3 };
    c.rod(SOFT, NERVE, &way(0.0, 0.0)[start..], |t| 4.6 - 2.8 * t);
    c.rod(SOFT, ARTERY, &way(2.0, 9.0)[start..], |t| 3.8 - 2.0 * t);
    c.rod(SOFT, VEIN, &way(1.0, -9.0)[start..], |t| 4.4 - 2.2 * t);
    let [_, elbow, wrist, _] = WING.map(|p| p * s);
    for (dy, dye, r) in [
        (0.0f32, ARTERY, 3.0f32),
        (-9.0, VEIN, 3.4),
        (8.0, NERVE, 2.4),
    ] {
        c.rod(
            SOFT,
            dye,
            &[
                vec3(48.0 * side, 1140.0 + dy, 330.0),
                vec3(152.0 * side, 1192.0 + dy, 206.0),
                vec3(200.0 * side, 1146.0 + dy, 20.0),
                elbow + vec3(12.0 * side, dy, 14.0),
                wrist + vec3(12.0 * side, dy, 0.0),
            ],
            |t| r * (1.0 - 0.55 * t),
        );
    }
}

/// Windpipe and gullet, down the front of the neck.
fn pipes(c: &mut Clay, back: &Bow) {
    let mut wind = back.beside([0.015, 0.74], -31.0, 9.0, 28);
    wind.extend([vec3(10.0, 1130.0, 420.0), vec3(6.0, 1150.0, 335.0)]);
    let parts = 14;
    let n = wind.len() - 1;
    for k in 0..parts {
        let mut line = wind[k * n / parts..=(k + 1) * n / parts].to_vec();
        if line.len() < 3 {
            line.insert(1, line[0].lerp(line[1], 0.5));
        }
        c.rod(SOFT, RING, &line, |t| {
            11.0 + 0.9 * (t * 66.0).sin().max(-0.4)
        });
    }
    let mut food = back.beside([0.015, 0.72], -29.0, -12.0, 28);
    food.extend([
        vec3(8.0, 1105.0, 430.0),
        vec3(34.0, 1120.0, 320.0),
        vec3(52.0, 1130.0, 210.0),
    ]);
    c.rod(SOFT, vec3(0.52, 0.215, 0.165), &food, |t| {
        9.5 + 5.0 * smooth(0.7, 1.0, t)
    });
}

/// What lies within, seen from its left.
fn organs(c: &mut Clay, back: &Bow) {
    // The heart of a bird that can run for half an hour: a kilogram.
    c.egg(
        SOFT,
        vec3(0.36, 0.026, 0.024),
        vec3(34.0, 1046.0, 292.0),
        [
            Vec3::X * 50.0,
            vec3(0.0, 66.0, 22.0),
            vec3(0.0, -18.0, 50.0),
        ],
        0.04,
    );
    for (x, z) in [(52.0f32, 262.0f32), (14.0, 318.0)] {
        c.egg(
            SOFT,
            vec3(0.27, 0.030, 0.040),
            vec3(x, 1100.0, z),
            axes(27.0, 21.0, 27.0),
            0.09,
        );
    }
    c.rod(
        SOFT,
        vec3(0.62, 0.45, 0.20),
        &[
            vec3(64.0, 1088.0, 250.0),
            vec3(80.0, 1076.0, 296.0),
            vec3(58.0, 1078.0, 334.0),
        ],
        |t| 6.0 * (0.3 + 0.7 * (t * PI).sin()),
    );
    for (a, b, d) in [
        (
            [70.0, 1072.0, 318.0],
            [86.0, 1035.0, 302.0],
            [66.0, 1000.0, 278.0],
        ),
        (
            [78.0, 1068.0, 280.0],
            [86.0, 1030.0, 274.0],
            [66.0, 1004.0, 264.0],
        ),
    ] {
        c.rod(
            SOFT,
            ARTERY * 1.1,
            &[Vec3::from(a), Vec3::from(b), Vec3::from(d)],
            |t| 3.0 - 2.2 * t,
        );
    }
    // Lungs pressed up between the ribs, which leave their marks.
    for side in [1.0f32, -1.0] {
        for k in 0..6 {
            let z = 262.0 - 36.0 * k as f32;
            c.egg(
                SOFT,
                LUNG * (1.0 + 0.05 * (k % 2) as f32),
                vec3(66.0 * side, 1204.0 + 0.22 * (262.0 - z), z),
                axes(43.0, 41.0, 24.0),
                0.05,
            );
        }
        // An air sac behind, thin as a bubble's skin, is left out.
        for k in 0..3 {
            let z = -70.0 - 98.0 * k as f32;
            c.egg(
                SOFT,
                vec3(0.215, 0.036, 0.027),
                vec3(31.0 * side, 1212.0 - 12.0 * k as f32, z),
                axes(20.0, 21.0, 53.0 - 6.0 * k as f32),
                0.08,
            );
        }
        c.rod(
            SOFT,
            WHITE,
            &[
                vec3(36.0 * side, 1210.0, -80.0),
                vec3(28.0 * side, 1180.0, -270.0),
                vec3(12.0 * side, 1185.0, -440.0),
            ],
            |_| 3.4,
        );
        c.rod(
            SOFT,
            RING,
            &[
                vec3(6.0, 1150.0, 335.0),
                vec3(28.0 * side, 1166.0, 300.0),
                vec3(54.0 * side, 1190.0, 250.0),
            ],
            |t| 8.4 + 0.7 * (t * 60.0).sin(),
        );
    }
    c.egg(
        SOFT,
        LIVER,
        vec3(52.0, 976.0, 214.0),
        [
            vec3(50.0, 0.0, 0.0),
            vec3(6.0, 46.0, -8.0),
            vec3(0.0, 10.0, 88.0),
        ],
        0.05,
    );
    c.egg(
        SOFT,
        LIVER,
        vec3(-52.0, 990.0, 200.0),
        axes(56.0, 58.0, 100.0),
        0.05,
    );
    // The glandular stomach hangs down behind the gizzard like a sack.
    c.rod(
        SOFT,
        vec3(0.60, 0.30, 0.22),
        &[
            vec3(52.0, 1130.0, 210.0),
            vec3(78.0, 1128.0, 110.0),
            vec3(84.0, 1096.0, 10.0),
            vec3(70.0, 1010.0, -42.0),
            vec3(60.0, 962.0, 0.0),
        ],
        |t| 18.0 + 42.0 * (t * PI).sin().max(0.0).powf(0.8),
    );
    gizzard(c);
    // The gut: small loops, two blind ends with a spiral fold, and the longest
    // hind gut of any bird.
    let loops = |from: Vec3, to: Vec3, turns: f32, wide: f32, x: f32, n: usize| -> Vec<Vec3> {
        (0..=n)
            .map(|k| {
                let t = k as f32 / n as f32;
                let a = t * TAU * turns;
                let w = wide * (0.72 + 0.28 * (t * PI).sin());
                from.lerp(to, t) + vec3(x * a.cos(), w * a.sin(), 0.35 * w * (a * 0.5).sin())
            })
            .collect()
    };
    for (way, r, dye) in [
        (
            loops(
                vec3(72.0, 1090.0, -105.0),
                vec3(62.0, 1130.0, -250.0),
                5.0,
                50.0,
                32.0,
                100,
            ),
            12.5f32,
            GUT,
        ),
        (
            loops(
                vec3(70.0, 985.0, -110.0),
                vec3(44.0, 1035.0, -390.0),
                6.5,
                58.0,
                40.0,
                130,
            ),
            18.5,
            HIND,
        ),
    ] {
        for part in 0..5 {
            let n = way.len() - 1;
            c.rod(SOFT, dye, &way[part * n / 5..=(part + 1) * n / 5], |t| {
                // Pouches along the hind gut.
                r * if r > 15.0 {
                    1.0 + 0.10 * (t * 46.0).sin()
                } else {
                    1.0
                }
            });
        }
    }
    for (dy, dz) in [(0.0f32, 0.0f32), (30.0, -16.0)] {
        c.rod(
            SOFT,
            HIND * vec3(0.85, 0.95, 0.80),
            &[
                vec3(60.0, 1150.0 + dy, -330.0 + dz),
                vec3(112.0, 1116.0 + dy, -250.0 + dz),
                vec3(122.0, 1066.0 + dy, -150.0 + dz),
                vec3(108.0, 1050.0 + dy, -70.0 + dz),
            ],
            |t| (13.0 - 7.0 * t) * (1.0 + 0.16 * (t * 95.0).sin()),
        );
    }
    c.rod(
        SOFT,
        HIND,
        &[
            vec3(44.0, 1035.0, -390.0),
            vec3(24.0, 1100.0, -450.0),
            vec3(6.0, 1160.0, -520.0),
        ],
        |t| 20.0 + 6.0 * t,
    );
    c.egg(
        SOFT,
        vec3(0.20, 0.018, 0.028),
        vec3(96.0, 1140.0, 6.0),
        axes(11.0, 12.0, 28.0),
        0.03,
    );
    // The great vessels.
    c.rod(
        SOFT,
        ARTERY,
        &[
            vec3(24.0, 1090.0, 300.0),
            vec3(0.0, 1160.0, 300.0),
            vec3(0.0, 1210.0, 230.0),
            vec3(6.0, 1262.0, 60.0),
            vec3(6.0, 1258.0, -160.0),
            vec3(4.0, 1225.0, -440.0),
        ],
        |t| 13.0 - 8.0 * t,
    );
    c.rod(
        SOFT,
        VEIN,
        &[
            vec3(36.0, 1090.0, 262.0),
            vec3(24.0, 1120.0, 150.0),
            vec3(22.0, 1180.0, 10.0),
            vec3(20.0, 1200.0, -200.0),
            vec3(12.0, 1195.0, -400.0),
        ],
        |t| 13.0 - 7.0 * t,
    );
    // The net that feeds the gut.
    for k in 0..7 {
        let f = k as f32 / 6.0;
        let to = vec3(
            104.0 - 10.0 * f,
            1088.0 + 18.0 * f - 40.0 * (k % 2) as f32,
            -70.0 - 190.0 * f,
        );
        let from = vec3(24.0, 1236.0, -30.0 - 40.0 * f);
        c.rod(
            SOFT,
            ARTERY,
            &[from, from.lerp(to, 0.5) + vec3(44.0, 8.0, 0.0), to],
            |t| 3.2 - 2.2 * t,
        );
        c.rod(
            SOFT,
            VEIN,
            &[
                from,
                from.lerp(to, 0.5) + vec3(45.0, -2.0, -9.0),
                to - Vec3::Z * 9.0,
            ],
            |t| 3.6 - 2.4 * t,
        );
    }
    for k in 0..5 {
        let from = back.at(0.80 + 0.035 * k as f32) + vec3(12.0, -4.0, 0.0);
        c.rod(
            SOFT,
            NERVE,
            &[
                from,
                vec3(92.0, from.y - 8.0, from.z - 14.0),
                vec3(134.0, 1196.0, 218.0),
            ],
            |t| 3.4 - 1.0 * t,
        );
    }
    for k in 0..4 {
        let from = vec3(10.0, 1262.0, -70.0 - 40.0 * k as f32);
        c.rod(
            SOFT,
            NERVE,
            &[
                from,
                from + vec3(12.0, -40.0, -20.0),
                vec3(40.0, 1200.0, -190.0),
            ],
            |_| 3.4,
        );
    }
}

/// The gizzard, its wall cut open on this side: two thick muscles around a
/// horny bag full of the stones it swallowed.
fn gizzard(c: &mut Clay) {
    let at = vec3(80.0, 972.0, 62.0);
    c.egg(
        SOFT,
        vec3(0.34, 0.050, 0.038),
        at - Vec3::X * 34.0,
        axes(46.0, 82.0, 88.0),
        0.03,
    );
    let ring = |r: f32, x: f32| -> Vec<Vec3> {
        (0..=40)
            .map(|k| {
                let a = k as f32 / 40.0 * TAU;
                at + vec3(x, r * 0.94 * a.sin(), r * a.cos())
            })
            .collect()
    };
    c.rod(SOFT, vec3(0.42, 0.065, 0.048), &ring(66.0, 2.0), |_| 17.0);
    c.rod(SOFT, vec3(0.46, 0.36, 0.15), &ring(49.0, 10.0), |_| 4.6);
    c.egg(
        SOFT,
        vec3(0.17, 0.125, 0.055),
        at - Vec3::X * 6.0,
        axes(12.0, 50.0, 52.0),
        0.05,
    );
    for k in 0..120 {
        let l = |o: f32| luck(k as f32 * 1.37, o);
        let r = 46.0 * l(1.0).sqrt();
        let a = l(2.0) * TAU;
        let y = 0.92 * r * a.sin();
        // Most lie at the bottom.
        if y > 4.0 && l(3.0) < 0.6 {
            continue;
        }
        let big = 4.5 + 5.5 * l(4.0);
        let tone = l(5.0);
        let dye = vec3(0.34, 0.31, 0.27).lerp(vec3(0.42, 0.24, 0.14), tone) * (0.5 + 0.9 * l(6.0));
        c.egg(
            SOFT,
            dye,
            at + vec3(5.0 + 5.0 * l(7.0), y, r * a.cos()),
            axes(0.7 * big, big * (0.7 + 0.3 * l(8.0)), big),
            0.12,
        );
    }
    // Straw between them.
    for k in 0..26 {
        let l = |o: f32| luck(k as f32 * 2.11, o + 20.0);
        let (r, a) = (38.0 * l(1.0).sqrt(), l(2.0) * TAU);
        let p = at + vec3(13.0, r * a.sin(), r * a.cos());
        let b = TAU * l(3.0);
        let d = vec3(0.0, b.sin(), b.cos()) * (7.0 + 9.0 * l(4.0));
        c.rod(
            SOFT,
            vec3(0.23, 0.22, 0.075),
            &[p - d, p + Vec3::X * 2.0, p + d],
            |_| 1.1,
        );
    }
}
