//! The same owl without its coat: skeleton, muscles, organs, vessels and
//! nerves.
//!
//! Half of an owl is feathers: the body in it is slim, and the neck, a long S
//! of fourteen bones, hides in the ruff. The eyes are no balls but tubes, held
//! by a ring of small bony plates, and cannot turn in the head: so the head
//! turns, up to 270 degrees. The arteries lie loose in wide holes of the neck
//! bones and widen under the skull, so that blood goes on when the neck is
//! wrung (de Kok-Mercado and others 2013). No crop; two long blind guts that
//! end in clubs. Places are from general anatomy, not from a dissection.

use crate::flamingo_inside::{ARTERY, NERVE, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw_inside::{Frame, below};
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::owl::{BALL, EYE, OPEN};
use foreplay_fauna::{Loft, Slice};
use std::f32::consts::{PI, TAU};

/// The slim body inside the feathers, from the skull to the stump of the tail.
fn flesh() -> Loft {
    let s = |y: f32, z: f32, up: f32, down: f32, wide: f32| Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    };
    Loft::new(
        &[
            s(-12.0, -66.0, 26.0, 20.0, 26.0),
            s(-40.0, -78.0, 28.0, 26.0, 28.0),
            s(-72.0, -86.0, 32.0, 34.0, 36.0),
            s(-104.0, -92.0, 37.0, 50.0, 50.0),
            s(-140.0, -101.0, 41.0, 60.0, 58.0),
            s(-185.0, -115.0, 42.0, 62.0, 59.0),
            s(-230.0, -132.0, 38.0, 54.0, 53.0),
            s(-270.0, -149.0, 31.0, 40.0, 43.0),
            s(-305.0, -167.0, 22.0, 26.0, 32.0),
            s(-335.0, -184.0, 13.0, 14.0, 22.0),
            s(-370.0, -205.0, 8.0, 8.0, 20.0),
        ],
        Vec3::NEG_Z,
    )
}

/// `deep` opens its left side. `legs` are heel and sole of either foot.
pub fn build(tris: &mut Vec<Tri>, legs: [[Vec3; 2]; 2], deep: bool) {
    let mut c = Clay { tris, mm: 1.0 };
    let ball = |x: f32, y: f32, z: f32| [Vec3::X * x, Vec3::Y * y, Vec3::Z * z];
    // The brain case behind the eyes, broad and low, and the roof over them.
    c.egg(
        BONE,
        IVORY,
        vec3(0.0, 8.0, -58.0),
        ball(33.0, 24.0, 25.0),
        0.012,
    );
    c.egg(
        BONE,
        IVORY,
        vec3(0.0, 17.0, -31.0),
        ball(15.0, 11.0, 24.0),
        0.02,
    );
    // The thin wall between the eyes, and the root of the bill.
    c.egg(
        BONE,
        IVORY,
        vec3(0.0, 0.0, -30.0),
        ball(2.2, 16.0, 26.0),
        0.0,
    );
    c.egg(
        BONE,
        IVORY,
        vec3(0.0, -4.0, -8.0),
        ball(8.0, 9.0, 11.0),
        0.02,
    );
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let at = |x: f32, y: f32, z: f32| vec3(side * x, y, z);
        let opened = deep && i == 0;
        // The eye: a tube with a wide back, in its ring of fifteen plates.
        let front = EYE * vec3(side, 1.0, 1.0);
        let n = vec3(side * 0.13, 0.03, 1.0).normalize();
        let x = n.cross(Vec3::Y).normalize();
        let y = x.cross(n);
        for k in 0..15 {
            let a = (k as f32 + 0.5) / 15.0 * TAU;
            let out = x * a.cos() + y * a.sin();
            let round = y * a.cos() - x * a.sin();
            let from = front + out * (OPEN + 0.9) + n * (BALL * 0.69);
            let to = front + out * 17.5 - n * 9.0;
            c.egg(
                BONE,
                IVORY * (0.95 + 0.08 * (k % 2) as f32),
                from.lerp(to, 0.5),
                [
                    round * 3.9,
                    (to - from).cross(round).normalize() * 1.1,
                    (to - from) * 0.56,
                ],
                0.0,
            );
        }
        c.egg(
            SOFT,
            vec3(0.50, 0.42, 0.38),
            front - n * 15.0,
            [x * 18.5, y * 18.5, n * 12.5],
            0.0,
        );
        // Vessels over the back of the eye, and its nerve.
        for k in 0..7 {
            let a = k as f32 / 7.0 * TAU + 0.3;
            let out = x * a.cos() + y * a.sin();
            c.rod(
                SOFT,
                if k % 2 == 0 { ARTERY } else { VEIN },
                &[
                    front - n * 28.0 + out * 2.0,
                    front - n * 25.5 + out * 11.0,
                    front - n * 16.0 + out * 19.0,
                ],
                |t| 0.75 - 0.4 * t,
            );
        }
        c.rod(
            SOFT,
            NERVE,
            &[
                front - n * 26.0,
                at(14.0, -2.0, -48.0),
                at(4.0, -3.0, -54.0),
            ],
            |_| 2.6,
        );
        // Brow bone that juts over the eye.
        c.rod(
            BONE,
            IVORY,
            &[
                at(9.0, 14.0, -10.0),
                at(24.0, 21.0, -15.0),
                at(36.0, 20.0, -26.0),
                at(34.0, 12.0, -44.0),
            ],
            |t| 3.2 - 1.4 * t,
        );
        // Bar of the cheek, the bone at the ear, the jaw.
        c.rod(
            BONE,
            IVORY,
            &[
                at(8.0, -15.0, -6.0),
                at(24.0, -22.0, -26.0),
                at(32.0, -18.0, -52.0),
            ],
            |_| 1.5,
        );
        c.bone(at(30.0, 0.0, -54.0), at(31.0, -20.0, -53.0), 4.4);
        c.rod(
            BONE,
            IVORY,
            &[
                at(4.0, -28.0, -1.0),
                at(16.0, -28.0, -18.0),
                at(27.0, -26.0, -38.0),
                at(31.0, -22.0, -56.0),
            ],
            |t| 3.6 - 0.8 * (2.0 * t - 1.0).abs(),
        );
        // The great slit of the ear before its flap.
        c.rod(
            SOFT,
            vec3(0.30, 0.13, 0.10),
            &[
                at(36.0, 18.0, -52.0),
                at(41.0, 0.0, -48.0),
                at(37.0, -18.0, -50.0),
            ],
            |t| 2.6 * (0.5 + 0.5 * (t * PI).sin()),
        );
        c.egg(
            SOFT,
            vec3(0.060, 0.022, 0.018),
            at(36.5, 0.0, -53.0),
            ball(3.0, 11.0, 4.5),
            0.0,
        );
        // What shuts the bill: from the temple over the cheek bar to the jaw.
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                RED * (0.90 + 0.06 * k),
                &[
                    at(17.0 + 2.0 * k, 24.0 - 6.0 * k, -70.0 + 1.0 * k),
                    at(33.0, 8.0 - 5.0 * k, -58.0 + 2.0 * k),
                    at(28.0 - 1.0 * k, -24.0, -44.0 + 4.0 * k),
                ],
                5.0,
            );
        }
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                DEEP * 1.15,
                &[
                    at(5.0, -8.0, -24.0 - 6.0 * k),
                    at(14.0, -17.0, -34.0 - 5.0 * k),
                    at(25.0, -24.0, -46.0 - 4.0 * k),
                ],
                4.6,
            );
        }
        // What opens it, behind the ear.
        c.meat(
            DEEP,
            &[
                at(24.0, 0.0, -76.0),
                at(32.0, -14.0, -68.0),
                at(30.0, -25.0, -58.0),
            ],
            5.0,
        );
        // Broad ones that turn the head, down the nape.
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                RED * (0.86 + 0.06 * k),
                &[
                    at(4.0 + 7.0 * k, 16.0 - 5.0 * k, -80.0 + 2.5 * k),
                    at(7.0 + 5.5 * k, -22.0, -95.0 + 5.0 * k),
                    at(4.0 + 3.0 * k, -66.0, -93.0 + 5.0 * k),
                ],
                6.2,
            );
        }
        // The artery of the neck widens to a store under the skull.
        if opened {
            c.egg(
                SOFT,
                ARTERY,
                at(9.0, -19.0, -64.0),
                ball(4.5, 7.0, 4.5),
                0.0,
            );
        }
        c.rod(
            SOFT,
            ARTERY,
            &[
                at(9.0, -46.0, -68.0),
                at(10.0, -30.0, -66.0),
                at(9.0, -17.0, -64.0),
                at(18.0, -8.0, -56.0),
            ],
            |t| 2.1 - 0.8 * t,
        );
        // Horns of the tongue bone.
        c.rod(
            BONE,
            IVORY,
            &[
                at(2.0, -30.0, -14.0),
                at(16.0, -34.0, -46.0),
                at(24.0, -16.0, -76.0),
            ],
            |t| 1.1 - 0.5 * t,
        );
    }
    c.rod(
        SOFT,
        vec3(0.46, 0.17, 0.15),
        &[
            vec3(0.0, -27.0, 1.0),
            vec3(0.0, -26.0, -12.0),
            vec3(0.0, -29.0, -28.0),
        ],
        |t| 2.0 + 2.2 * t,
    );
    let slim = flesh();
    let frame = Frame {
        shanks: true,
        body: &slim,
        map: &[
            [0.0, 0.0],
            [47.0, 8.0],
            [95.0, 78.0],
            [110.0, 98.0],
            [200.0, 212.0],
            [268.0, 316.0],
            [290.0, 345.0],
        ],
        k: 1.20,
        front: 1.0,
        wings: None,
        paddles: false,
        neck: 14,
    };
    if deep {
        // Two long blind guts that end in clubs.
        for side in [0.18f32, 0.58] {
            let b = |a: f32, back: f32, x: f32| frame.at(a, back, x) * 1.20;
            let way = [
                b(250.0, 0.10, 0.5 * side),
                b(236.0, 0.04, 0.7 * side + 0.2),
                b(220.0, -0.02, side + 0.2),
                b(205.0, -0.12, side + 0.1),
            ];
            let mut c = Clay { tris, mm: 1.0 };
            c.rod(SOFT, vec3(0.30, 0.150, 0.085), &way, |t| {
                2.6 + 4.2 * club(t)
            });
        }
    }
    below(tris, &frame, legs, deep, [false, true]);
}

fn club(t: f32) -> f32 {
    crate::smooth(0.4, 0.85, t) * crate::smooth(1.04, 0.93, t)
}
