//! The same toucan without its coat: skeleton, muscles, organs, vessels and
//! nerves.
//!
//! The great bill is nearly nothing: a skin of horn on a foam of bony struts,
//! hollow in the middle (Seki, Schneider and Meyers 2005). The tongue is as
//! long as the bill, thin, with a fringe like a feather. No crop and no blind
//! guts, but a long gall bladder. Eyes and jaw go with a fruit eater: the
//! muscles that shut the bill are small.

use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw::tube;
use crate::macaw_inside::{Frame, below};
use crate::trace::Tri;
use bevy_math::{Vec2, Vec3, vec3};
use foreplay_fauna::Loft;
use foreplay_fauna::shape::luck;
use foreplay_fauna::toucan::{DOT, MOUTH, ROOT, beak, trail};
use std::f32::consts::{PI, TAU};

/// Is a place of the bill's skin cut away? `h` from the mouth up to its edge,
/// `v` from the root to the tip.
pub fn window(h: f32, v: f32) -> bool {
    let q = (Vec2::new(h, v) - Vec2::new(0.50, 0.45)).abs() / Vec2::new(0.40, 0.36);
    q.x.powi(4) + q.y.powi(4) < 1.0
}

/// The struts inside the bill.
fn foam(tris: &mut Vec<Tri>) {
    let mut dots: Vec<(Vec3, bool)> = Vec::new();
    for upper in [true, false] {
        for k in 0..12_000 {
            let own = |j: u32| {
                luck(
                    k as f32 * 0.0171 + if upper { 0.0 } else { 300.0 },
                    j as f32,
                )
            };
            let (v, h, s) = (
                0.03 + 0.88 * own(1),
                0.05 + 0.88 * own(2),
                1.88 * own(3) - 0.94,
            );
            // Hollow along the middle.
            if s.abs() < 0.42 && h < 0.62 {
                continue;
            }
            let p = beak(upper, 0.5 * h, v);
            let p = p.with_x(p.x * s);
            let near = |q: &(Vec3, bool)| q.0.distance_squared(p) < 2.9 * 2.9;
            if !dots.iter().any(near) {
                dots.push((p, upper));
            }
        }
    }
    let bone = IVORY.lerp(vec3(0.62, 0.50, 0.34), 0.5);
    for (i, &(p, upper)) in dots.iter().enumerate() {
        let mut near: Vec<(f32, usize)> = dots
            .iter()
            .enumerate()
            .filter(|(j, q)| *j != i && q.1 == upper)
            .map(|(j, q)| (q.0.distance_squared(p), j))
            .filter(|n| n.0 < 49.0)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, j) in near.iter().take(5).filter(|n| n.1 > i) {
            let from = tris.len();
            let q = dots[j].0;
            let mid = p.lerp(q, 0.5);
            tube(
                tris,
                BONE,
                &[p, mid, q],
                |t| 0.24 + 0.30 * (2.0 * t - 1.0).powi(2),
                7,
                6,
            );
            for c in tris[from..].iter_mut().flat_map(|t| &mut t.c) {
                c.colour = bone;
            }
        }
    }
}

/// `deep` opens its left side. `legs` are heel and sole of either foot.
pub fn build(tris: &mut Vec<Tri>, body: &Loft, legs: [[Vec3; 2]; 2], eyes: [Vec3; 2], deep: bool) {
    let own = Frame {
        shanks: true,
        body,
        map: &[[0.0, 0.0], [100.0, 100.0]],
        k: 1.0,
        front: 1.0,
        wings: None,
        paddles: false,
        neck: 12,
    };
    let b = |a: f32, back: f32, side: f32| own.at(a, back, side);
    let axes = |a: f32, along: f32, back: f32, side: f32| own.axes(a, along, back, side);
    if deep {
        foam(tris);
    }
    let mut c = Clay { tris, mm: 1.0 };
    // Skull: a small round case behind, the wide brow the bill is grown to.
    c.egg(
        BONE,
        IVORY,
        b(25.0, 0.16, 0.0),
        axes(25.0, 12.5, 15.0, 15.0),
        0.015,
    );
    c.egg(
        BONE,
        IVORY,
        b(8.0, 0.52, 0.0),
        axes(8.0, 10.0, 9.0, 12.5),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        b(9.0, 0.0, 0.0),
        axes(9.0, 11.0, 14.0, 1.8),
        0.0,
    );
    c.rod(
        BONE,
        IVORY * 0.9,
        &[b(1.0, 0.62, -0.66), b(0.5, 0.82, 0.0), b(1.0, 0.62, 0.66)],
        |_| 2.2,
    );
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let out = Vec3::X * side;
        // The rim of the socket, open below.
        let rim: Vec<Vec3> = (0..=20)
            .map(|k| {
                let a = (-0.10 + 0.72 * k as f32 / 20.0) * TAU;
                eyes[i] - out * 0.5 + vec3(0.0, a.sin() * 10.6, a.cos() * 10.4)
            })
            .collect();
        c.rod(BONE, IVORY, &rim, |t| 1.6 * (0.35 + 0.65 * (t * PI).sin()));
        c.rod(
            SOFT,
            NERVE,
            &[
                eyes[i] - out * 5.0,
                b(18.0, 0.10, 0.36 * side),
                b(22.0, 0.10, 0.10 * side),
            ],
            |_| 1.6,
        );
        // Bar of the cheek, the bone at the ear, the jaw.
        c.rod(
            BONE,
            IVORY,
            &[
                b(-2.0, -0.36, 0.80 * side),
                b(12.0, -0.40, 0.76 * side),
                b(26.0, -0.36, 0.62 * side),
            ],
            |_| 1.2,
        );
        c.bone(
            b(27.0, -0.04, 0.56 * side),
            b(26.0, -0.42, 0.58 * side),
            3.4,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(-6.0, -0.62, 0.84 * side),
                b(10.0, -0.62, 0.78 * side),
                b(30.0, -0.48, 0.60 * side),
            ],
            |t| 3.4 - 1.4 * t,
        );
        // Horns of the tongue bone.
        c.rod(
            BONE,
            IVORY,
            &[
                b(4.0, -0.74, 0.22 * side),
                b(24.0, -0.70, 0.46 * side),
                b(35.0, -0.34, 0.52 * side),
            ],
            |t| 0.9 - 0.4 * t,
        );
        // What shuts the bill, and what opens it.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                RED * (0.90 + 0.08 * k),
                &[
                    b(28.0 + 2.0 * k, 0.36 - 0.24 * k, 0.60 * side),
                    b(26.0 + 1.5 * k, -0.02 - 0.10 * k, 0.72 * side),
                    b(17.0 + 3.0 * k, -0.52, 0.72 * side),
                ],
                4.0,
            );
            c.meat(
                DEEP * 1.15,
                &[
                    b(8.0 + 3.0 * k, -0.24, 0.16 * side),
                    b(12.0 + 3.5 * k, -0.40, 0.40 * side),
                    b(18.0 + 3.0 * k, -0.56, 0.52 * side),
                ],
                4.2,
            );
        }
        c.meat(
            DEEP,
            &[
                b(38.0, 0.08, 0.42 * side),
                b(36.0, -0.22, 0.58 * side),
                b(30.0, -0.50, 0.58 * side),
            ],
            4.6,
        );
    }
    // The tongue, a long flat blade between the halves, fringed at its end.
    let along = |t: f32| {
        let m = trail(&MOUTH, t);
        vec3(0.0, (ROOT.y - m.y) / DOT - 0.6, (m.x - ROOT.x) / DOT)
    };
    let tongue = vec3(0.30, 0.10, 0.085);
    let line: Vec<Vec3> = (0..=10).map(|k| along(0.02 + 0.080 * k as f32)).collect();
    c.rod(SOFT, tongue, &line, |t| 1.9 - 1.3 * t);
    c.rod(
        SOFT,
        tongue,
        &[b(14.0, -0.60, 0.0), b(5.0, -0.48, 0.0), along(0.03)],
        |_| 2.2,
    );
    for k in 0..60 {
        let t = 0.42 + 0.40 * (k / 2) as f32 / 30.0;
        let side = if k % 2 == 0 { 1.0 } else { -1.0 };
        let p = along(t);
        let q = p + vec3(side * 3.6, 0.0, 3.4);
        c.rod(SOFT, tongue, &[p, p.lerp(q, 0.5), q], |t| 0.28 - 0.18 * t);
    }
    let frame = Frame {
        shanks: true,
        body,
        map: &[
            [0.0, 0.0],
            [47.0, 36.0],
            [95.0, 84.0],
            [110.0, 97.0],
            [200.0, 177.0],
            [268.0, 246.0],
            [290.0, 266.0],
        ],
        k: 0.87,
        front: 0.80,
        wings: None,
        paddles: false,
        neck: 12,
    };
    below(tris, &frame, legs, deep, [false, true]);
}
