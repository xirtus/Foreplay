//! The same crow without its coat: skeleton, muscles, organs, vessels and
//! nerves.
//!
//! For its size few birds have a brain as large, and the round case behind the
//! eyes shows it. The bill is bone under a sheath of horn; strong muscles shut
//! it, and strong ones open it too, so that it can push a crack apart. No crop
//! to speak of, only a throat that stretches, a gizzard for all kinds of food,
//! two tiny blind guts and a gall bladder. Places are from general anatomy, not
//! from a dissection.

use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw_inside::{Frame, below};
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::Loft;
use foreplay_fauna::crow::{MOUTH, RIDGE};
use foreplay_fauna::toucan::trail;
use std::f32::consts::{PI, TAU};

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
        neck: 13,
    };
    let b = |a: f32, back: f32, side: f32| own.at(a, back, side);
    let axes = |a: f32, along: f32, back: f32, side: f32| own.axes(a, along, back, side);
    let mut c = Clay { tris, mm: 1.0 };
    // Skull: the great round case of the brain, and the brow before it.
    c.egg(
        BONE,
        IVORY,
        b(31.0, 0.20, 0.0),
        axes(31.0, 16.5, 17.5, 15.5),
        0.015,
    );
    c.egg(
        BONE,
        IVORY,
        b(14.0, 0.50, 0.0),
        axes(14.0, 16.0, 9.0, 9.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        b(9.0, 0.0, 0.0),
        axes(9.0, 11.0, 11.0, 1.6),
        0.0,
    );
    c.rod(
        BONE,
        IVORY * 0.9,
        &[
            vec3(0.0, 11.0, -4.0),
            vec3(0.0, 11.0, 10.0),
            vec3(0.0, 8.0, 22.0),
        ],
        |t| 3.4 - 1.4 * t,
    );
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let out = Vec3::X * side;
        // The rim of the socket, open below.
        let rim: Vec<Vec3> = (0..=20)
            .map(|k| {
                let a = (-0.10 + 0.72 * k as f32 / 20.0) * TAU;
                eyes[i] - out * 0.5 + vec3(0.0, a.sin() * 9.4, a.cos() * 9.4)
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
                4.6,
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
    // The core of the bill between the sheaths, and the tongue.
    let line = |t: f32| {
        let (m, r) = (trail(&MOUTH, t), trail(&RIDGE, t));
        [
            vec3(0.0, m.y - 0.8, m.x),
            vec3(0.0, m.y + 0.45 * (r.y - m.y), m.x),
        ]
    };
    let tongue = vec3(0.30, 0.10, 0.085);
    let way: Vec<Vec3> = (0..=8).map(|k| line(0.04 + 0.075 * k as f32)[0]).collect();
    c.rod(SOFT, tongue, &way, |t| 2.6 - 2.0 * t);
    c.rod(
        SOFT,
        tongue,
        &[b(16.0, -0.58, 0.0), b(7.0, -0.50, 0.0), way[0]],
        |_| 2.4,
    );
    let frame = Frame {
        shanks: true,
        body,
        map: &[
            [0.0, 0.0],
            [47.0, 42.0],
            [95.0, 86.0],
            [110.0, 101.0],
            [200.0, 192.0],
            [268.0, 262.0],
            [290.0, 284.0],
        ],
        k: 0.98,
        front: 0.82,
        wings: None,
        paddles: false,
        neck: 13,
    };
    below(tris, &frame, legs, deep, [false, true]);
}
