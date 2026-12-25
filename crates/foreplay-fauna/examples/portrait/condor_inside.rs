//! The soaring condor without its coat: skeleton, muscles, organs, vessels
//! and nerves. Its trunk is built as the other birds' (`macaw_inside`), its
//! wings open; the skull, long and low with a nostril one can look through, is
//! its own. It has a great crop and a bladder of gall. The knobs on the ulna
//! are where the quills of the arm are tied. Its gizzard is drawn like the
//! others', though that of a meat eater is thinner.

use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw_inside::{Frame, below};
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::Loft;
use foreplay_fauna::condor::{ARMS, BALL, FRONT, LOOK};
use foreplay_fauna::wing::{Wing, level};
use std::f32::consts::{PI, TAU};

/// `q` puts a place of the head, as the plan of the face has it, on the bird;
/// `deep` opens its left side.
pub fn build(tris: &mut Vec<Tri>, body: &Loft, q: impl Fn(Vec3) -> Vec3, deep: bool) {
    let mut c = Clay { tris, mm: 1.0 };
    // Ahead of the eyes the bones bow down to the root of the bill.
    let bow = |x: f32| 0.33 * (x - 14.0).max(0.0);
    let at = |x: f32, y: f32, z: f32| q(vec3(x, y - bow(x), z));
    let axes = |x: f32, y: f32, z: f32| {
        [Vec3::X * x, Vec3::Y * y, Vec3::Z * z].map(|a| q(a) - q(Vec3::ZERO))
    };
    // Case of the brain, brow, the long face, the palate.
    c.egg(
        BONE,
        IVORY,
        at(-27.0, 5.0, 0.0),
        axes(33.0, 25.0, 24.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        at(6.0, 13.0, 0.0),
        axes(28.0, 10.0, 17.0),
        0.02,
    );
    c.egg(BONE, IVORY, at(4.0, 0.0, 0.0), axes(26.0, 15.0, 1.8), 0.0);
    c.rod(
        BONE,
        IVORY,
        &[
            at(20.0, 14.5, 0.0),
            at(42.0, 11.0, 0.0),
            at(62.0, 2.0, 0.0),
            at(80.0, -10.0, 0.0),
        ],
        |t| 9.0 - 1.5 * t,
    );
    for s in [1.0f32, -1.0] {
        let at = |x: f32, y: f32, z: f32| at(x, y, z * s);
        // Under the wide hole of the nostril, and the bar of the cheek.
        c.rod(
            BONE,
            IVORY,
            &[
                at(24.0, 4.0, 11.0),
                at(38.0, -10.0, 11.5),
                at(56.0, -12.0, 10.0),
                at(72.0, -13.0, 6.0),
            ],
            |_| 4.4,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                at(44.0, -14.0, 11.0),
                at(14.0, -17.0, 18.5),
                at(-16.0, -17.0, 20.0),
            ],
            |_| 2.1,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                at(40.0, -15.0, 4.0),
                at(12.0, -13.0, 6.0),
                at(-16.0, -13.0, 9.0),
            ],
            |_| 2.6,
        );
        c.bone(at(-20.0, -4.0, 20.0), at(-15.0, -21.0, 19.0), 5.0);
        let rim: Vec<Vec3> = (0..=20)
            .map(|k| {
                let a = (-0.10 + 0.74 * k as f32 / 20.0) * TAU;
                at(LOOK.x + 13.5 * a.cos(), 13.0 * a.sin(), LOOK.z - 7.0)
            })
            .collect();
        c.rod(BONE, IVORY, &rim, |t| 2.7 * (0.35 + 0.65 * (t * PI).sin()));
        // The ring of small plates that keeps the ball in shape.
        for k in 0..15 {
            let a = k as f32 / 15.0 * TAU;
            let r = BALL * 0.90;
            c.egg(
                BONE,
                IVORY,
                at(LOOK.x + r * a.cos(), r * a.sin(), LOOK.z + 2.2),
                axes(1.9, 1.9, 0.8),
                0.0,
            );
        }
        c.rod(
            SOFT,
            NERVE,
            &[at(0.0, 0.0, 18.0), at(-6.0, 1.0, 9.0), at(-13.0, 1.0, 3.0)],
            |_| 2.0,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                at(74.0, -30.0, 3.0),
                at(48.0, -30.0, 11.0),
                at(14.0, -29.0, 17.5),
                at(-20.0, -25.0, 19.0),
            ],
            |t| 3.6 + 1.6 * (t * PI).sin(),
        );
        // Jaw muscles: strong for tearing.
        for k in 0..5 {
            let k = k as f32;
            c.meat(
                RED * (0.90 + 0.05 * k),
                &[
                    at(-46.0 + 6.0 * k, 17.0 + 1.0 * k, 17.0),
                    at(-38.0 + 5.0 * k, -3.0, 25.0),
                    at(-20.0 + 4.0 * k, -26.0, 19.0),
                ],
                8.0,
            );
        }
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                DEEP * 1.1,
                &[
                    at(-40.0 - 4.0 * k, 4.0 - 7.0 * k, 17.0),
                    at(-34.0 - 3.0 * k, -14.0, 22.0),
                    at(-23.0, -27.0, 17.0),
                ],
                7.5,
            );
            c.meat(
                DEEP,
                &[
                    at(44.0 - 12.0 * k, -31.0, 7.0),
                    at(16.0, -36.0, 9.0),
                    at(-16.0, -34.0, 12.0),
                ],
                5.0,
            );
        }
    }
    c.rod(
        SOFT,
        vec3(0.42, 0.12, 0.10),
        &[
            at(-6.0, -25.0, 0.0),
            at(30.0, -22.5, 0.0),
            at(64.0, -22.5, 0.0),
        ],
        |t| 5.5 - 2.6 * t,
    );

    let wings = [1.0f32, -1.0].map(|side| {
        let w = Wing { arm: &ARMS, side };
        [(ARMS.elbow, 108.0), (ARMS.wrist, 44.0), (940.0, 34.0)]
            .map(|(x, y)| w.mid(x, level(FRONT, x) + y))
    });
    let frame = Frame {
        shanks: true,
        body,
        map: &[
            [0.0, -68.0],
            [48.0, -8.0],
            [102.0, 112.0],
            [124.0, 160.0],
            [200.0, 336.0],
            [268.0, 545.0],
            [290.0, 600.0],
        ],
        k: 2.15,
        front: 0.86,
        wings: Some(wings),
        paddles: false,
        neck: 12,
    };
    let legs =
        [1.0f32, -1.0].map(|s| [vec3(46.0 * s, -84.0, -410.0), vec3(35.0 * s, -66.0, -520.0)]);
    below(tris, &frame, legs, deep, [true, true]);
}
