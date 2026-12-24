//! The same otter without its coat, lying on its back: skeleton, muscles,
//! organs, vessels and nerves.
//!
//! Fourteen pairs of ribs, no collar bones, lungs more than twice as large as
//! those of a land animal its size, kidneys made of many small ones to get rid
//! of the salt, and hind feet whose outer toe is the longest. Places are
//! millimetres: from the head back, up towards the belly, and to its left.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, RING, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SINEW, SOFT};
use crate::otter::{ARM, EYE_AT, Head, finger, leg, toe};
use crate::smooth;
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

/// Middle, half height and half width of the trunk at `x`, inside its fat.
fn trunk(x: f32) -> [f32; 3] {
    const BODY: [[f32; 4]; 9] = [
        [20.0, -50.0, 62.0, 70.0],
        [110.0, -62.0, 82.0, 98.0],
        [210.0, -62.0, 108.0, 128.0],
        [300.0, -58.0, 118.0, 140.0],
        [400.0, -44.0, 124.0, 146.0],
        [500.0, -26.0, 130.0, 148.0],
        [590.0, -18.0, 128.0, 140.0],
        [680.0, -22.0, 100.0, 112.0],
        [770.0, -36.0, 52.0, 58.0],
    ];
    let k = BODY.windows(2).position(|w| x < w[1][0]).unwrap_or(7);
    let (a, b) = (BODY[k], BODY[k + 1]);
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    [1, 2, 3].map(|i| (a[i] + (b[i] - a[i]) * t) * if i == 1 { 1.0 } else { 0.90 })
}

/// On the wall of the trunk: `r` is 0 at the middle of the belly and half a
/// turn at the spine.
fn wall(x: f32, r: f32, deep: f32) -> Vec3 {
    let [y, up, wide] = trunk(x);
    vec3(x, y + (up - deep) * r.cos(), (wide - deep) * r.sin())
}

/// `deep` opens it from the belly.
#[allow(clippy::too_many_lines)]
pub fn build(tris: &mut Vec<Tri>, head: &Head, deep: bool) {
    let mut c = Clay { tris, mm: 0.001 };
    let axes = |x: f32, y: f32, z: f32| [Vec3::X * x, Vec3::Y * y, Vec3::Z * z];
    let round = |t: f32| (1.0 - (2.0 * t - 1.0).abs().powi(8)).max(0.02).sqrt();

    // Skull: broad and blunt, with short strong jaws.
    let q = |x: f32, y: f32, z: f32| head.world(vec3(x, y, z) * 0.001) * 1000.0;
    let turned = |x: f32, y: f32, z: f32| axes(x, y, z).map(|a| head.turn * a);
    c.egg(
        BONE,
        IVORY,
        q(-32.0, 6.0, 0.0),
        turned(54.0, 36.0, 48.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        q(18.0, 6.0, 0.0),
        turned(34.0, 21.0, 21.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        q(52.0, -4.0, 0.0),
        turned(20.0, 15.0, 20.0),
        0.02,
    );
    c.rod(
        BONE,
        IVORY,
        &[
            q(-78.0, 8.0, 0.0),
            q(-60.0, 42.0, 0.0),
            q(-10.0, 41.0, 0.0),
            q(14.0, 27.0, 0.0),
        ],
        |t| 3.0 * round(t),
    );
    for s in [1.0f32, -1.0] {
        let hole: Vec<Vec3> = (0..=20)
            .map(|i| {
                let a = i as f32 / 20.0 * TAU;
                q(
                    EYE_AT.x * 1000.0 - 3.0 + 15.0 * a.cos(),
                    EYE_AT.y * 1000.0 + 14.0 * a.sin(),
                    s * (EYE_AT.z * 1000.0 - 6.0 - 6.0 * a.cos()),
                )
            })
            .collect();
        c.rod(BONE, IVORY, &hole, |_| 3.0);
        c.rod(
            BONE,
            IVORY,
            &[
                q(36.0, 0.0, 32.0 * s),
                q(12.0, -9.0, 57.0 * s),
                q(-20.0, -9.0, 61.0 * s),
                q(-44.0, -9.0, 46.0 * s),
            ],
            |_| 4.2,
        );
        // Lower jaw, up to its hinge, and the plate its muscles pull on.
        c.rod(
            BONE,
            IVORY,
            &[
                q(66.0, -28.0, 5.0 * s),
                q(44.0, -36.0, 19.0 * s),
                q(6.0, -38.0, 38.0 * s),
                q(-30.0, -30.0, 44.0 * s),
                q(-40.0, -13.0, 45.0 * s),
            ],
            |t| 7.5 - 2.6 * t,
        );
        c.egg(
            BONE,
            IVORY,
            q(-20.0, -10.0, 43.0 * s),
            turned(12.0, 25.0, 3.0),
            0.02,
        );
        // Teeth like cobbles, for breaking shells; long eye teeth in front.
        for k in 0..5 {
            let t = k as f32 / 4.0;
            for y in [-17.0f32, -26.0] {
                let size = 3.2 + 3.6 * t;
                c.egg(
                    BONE,
                    IVORY * 1.35,
                    q(48.0 - 40.0 * t, y, (17.0 + 14.0 * t) * s),
                    turned(size * 1.1, 5.0, size),
                    0.05,
                );
            }
        }
        for (x, from, to) in [(62.0f32, -13.0f32, -29.0f32), (64.0, -30.0, -15.0)] {
            c.rod(
                BONE,
                IVORY * 1.35,
                &[
                    q(x, from, 13.0 * s),
                    q(x + 2.5, (from + to) * 0.5, 14.0 * s),
                    q(x, to, 13.5 * s),
                ],
                |t| 3.6 * (1.0 - 0.85 * t),
            );
        }
        for k in 0..3 {
            c.egg(
                BONE,
                IVORY * 1.35,
                q(69.0, -18.0, (2.0 + 3.8 * k as f32) * s),
                turned(1.8, 5.0, 1.8),
                0.0,
            );
        }
        // Temple muscle over the case, cheek muscle over the jaw.
        for k in 0..5 {
            let t = k as f32 / 4.0;
            let a = 0.35 + 1.9 * t;
            let from = q(-34.0 + 46.0 * a.cos(), 6.0 + 36.0 * a.sin(), 20.0 * s);
            let to = q(-16.0, 2.0, 47.0 * s);
            c.meat(
                RED * (0.92 + 0.05 * k as f32),
                &[
                    from,
                    from.lerp(to, 0.5) + head.turn * vec3(0.0, 6.0, 17.0 * s),
                    to,
                ],
                13.0,
            );
        }
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                DEEP * (1.0 + 0.08 * k),
                &[
                    q(18.0 - 15.0 * k, -8.0, 56.0 * s),
                    q(8.0 - 15.0 * k, -22.0, 60.0 * s),
                    q(2.0 - 13.0 * k, -40.0, 44.0 * s),
                ],
                10.0,
            );
        }
    }

    // The spine: 7 of the neck, 14 with ribs, 6 of the loins, 3 of the hip, 20
    // of the tail.
    let spine = Bow::new(&[
        q(-70.0, -18.0, 0.0),
        vec3(30.0, 6.0, -34.0),
        vec3(34.0, -42.0, -18.0),
        vec3(62.0, -92.0, -4.0),
        vec3(130.0, -126.0, 0.0),
        vec3(210.0, -141.0, 0.0),
        vec3(300.0, -146.0, 0.0),
        vec3(400.0, -137.0, 0.0),
        vec3(500.0, -124.0, 0.0),
        vec3(590.0, -113.0, 0.0),
        vec3(680.0, -98.0, 0.0),
        vec3(770.0, -68.0, 0.0),
        vec3(860.0, -36.0, 6.0),
        vec3(1015.0, -29.0, 40.0),
    ]);
    let when = |x: f32| {
        (60..=400)
            .map(|i| i as f32 / 400.0)
            .find(|&t| spine.at(t).x >= x)
            .unwrap_or(1.0)
    };
    let ends = [0.0, when(118.0), when(415.0), when(590.0), when(650.0), 1.0];
    for (part, count) in [7, 14, 6, 3, 20].into_iter().enumerate() {
        let (from, to) = (ends[part], ends[part + 1]);
        for i in 0..count {
            let g = |x: f32| from + (to - from) * (i as f32 + x) / count as f32;
            let (p, z) = (spine.at(g(0.05)), spine.at(g(0.92)));
            let run = (z - p).normalize_or(Vec3::X);
            let back = run.cross(Vec3::Z).normalize_or(Vec3::NEG_Y);
            let far = i as f32 / count as f32;
            let (thick, crest, wing) = [
                (10.0, 13.0, 19.0),
                (9.5, 27.0 - 10.0 * far, 14.0),
                (12.5 + 2.0 * far, 19.0, 33.0),
                (12.0, 15.0, 27.0),
                (
                    11.0 * (1.0 - far).powf(0.7) + 1.8,
                    9.0 * (1.0 - far),
                    18.0 * (1.0 - far).powi(2),
                ),
            ][part];
            c.bone(p, z, thick);
            let m = p.lerp(z, 0.5);
            if crest > 1.5 {
                c.bone(m, m + back * (thick + crest) + run * 5.0, 3.0);
            }
            if wing > 2.0 {
                for s in [1.0f32, -1.0] {
                    c.bone(m, m + Vec3::Z * s * (thick * 0.6 + wing) - run * 4.0, 2.8);
                }
            }
        }
    }

    // Ribs and breastbone.
    for i in 0..14 {
        let k = i as f32;
        let x = 132.0 + 20.6 * k;
        let from = spine.at(when(x));
        for s in [1.0f32, -1.0] {
            let reach = if k > 9.0 {
                1.35 + 0.22 * (k - 9.0)
            } else {
                0.24
            };
            let stop = if deep && k <= 9.0 { 1.05 } else { reach };
            let lean = 44.0 + 2.0 * k;
            let line: Vec<Vec3> = (0..=10)
                .map(|j| {
                    let t = j as f32 / 10.0;
                    if j == 0 {
                        return from + vec3(0.0, 2.0, 7.0 * s);
                    }
                    let r = 2.72 + (stop - 2.72) * t;
                    wall(x + lean * t, r * s, 15.0)
                })
                .collect();
            c.rod(BONE, IVORY, &line, |t| 3.9 - 0.8 * t);
        }
    }
    if !deep {
        for i in 0..8 {
            let x = 176.0 + 24.0 * i as f32;
            c.bone(wall(x, 0.0, 15.0), wall(x + 21.0, 0.0, 15.0), 6.0);
        }
    }

    // Hip bones.
    for s in [1.0f32, -1.0] {
        c.rod(
            BONE,
            IVORY,
            &[
                vec3(566.0, -100.0, 34.0 * s),
                vec3(610.0, -76.0, 36.0 * s),
                vec3(654.0, -48.0, 42.0 * s),
                vec3(716.0, -42.0, 34.0 * s),
            ],
            |t| 9.0 + 3.5 * (2.0 * t - 1.0).abs(),
        );
        c.rod(
            BONE,
            IVORY,
            &[
                vec3(650.0, -48.0, 42.0 * s),
                vec3(664.0, -4.0, 26.0 * s),
                vec3(690.0, 4.0, 5.0 * s),
                vec3(714.0, -14.0, 14.0 * s),
                vec3(716.0, -42.0, 34.0 * s),
            ],
            |_| 6.0,
        );
    }

    for s in [1.0f32, -1.0] {
        let side = vec3(1.0, 1.0, s) * 1000.0;
        let [shoulder, elbow, wrist, tips] = ARM.map(|p| p * side);
        let shoulder = shoulder - vec3(0.0, 14.0, 10.0 * s);
        // Shoulder blade, loose on the ribs.
        let blade = vec3(196.0, -78.0, 101.0 * s);
        c.egg(
            BONE,
            IVORY,
            blade,
            [
                vec3(33.0, 7.0, 0.0),
                vec3(-14.0, 48.0, 13.0 * s),
                vec3(0.0, -2.0, 4.0 * s),
            ],
            0.02,
        );
        c.bone(vec3(180.0, -118.0, 96.0 * s), shoulder, 5.0);
        c.bone(shoulder, elbow, 11.5);
        let over = vec3(0.0, 7.0, 7.0 * s);
        c.bone(elbow + over, wrist + over * 0.7, 7.0);
        c.bone(elbow - over * 1.4, wrist - over * 0.6, 6.2);
        for k in 0..5 {
            let [a, b] = finger(k).map(|p| p * side);
            c.bone(wrist.lerp(a, 0.25), a, 3.6);
            c.bone(a, a.lerp(b, 0.55), 3.2);
            c.bone(a.lerp(b, 0.57), b, 2.7);
        }
        let l = leg(s > 0.0);
        let (heel, [_, way, wide]) = (l.heel, l.f);
        let heel = heel * 1000.0;
        let hip = vec3(654.0, -46.0, 50.0 * s);
        let knee = vec3(604.0, 34.0, 108.0 * s);
        c.bone(hip, knee, 11.0);
        c.egg(
            BONE,
            IVORY,
            knee + vec3(-7.0, 9.0, 3.0 * s),
            axes(8.0, 7.0, 8.0),
            0.0,
        );
        c.bone(knee, heel, 8.8);
        c.bone(
            knee + vec3(6.0, -4.0, 9.0 * s),
            heel + vec3(4.0, -4.0, 7.0 * s),
            4.2,
        );
        c.bone(heel, heel - way * 26.0, 8.0);
        let thin = way.cross(wide);
        let flat = |p: bevy_math::Vec2| {
            heel + (way * p.x + wide * p.y + thin * 1.2 * (p.x - 0.05).max(0.0).powi(2)) * 1000.0
        };
        for k in 0..5 {
            let [a, b, z] = toe(k).map(flat);
            c.bone(heel.lerp(a, 0.3), a.lerp(b, 0.42), 4.8);
            c.bone(a.lerp(b, 0.44), b, 4.2);
            c.bone(b, b.lerp(z, 0.52), 3.7);
            c.bone(b.lerp(z, 0.54), z, 3.1);
            c.rod(
                BONE,
                SINEW,
                &[
                    heel - thin * 9.0,
                    a.lerp(b, 0.5) - thin * 7.0,
                    b - thin * 5.0,
                    z - thin * 3.0,
                ],
                |t| 2.2 - t,
            );
        }

        // Vessels and nerves out into the limbs.
        for (off, colour, thick) in [
            (0.0f32, ARTERY, 2.8f32),
            (6.0, VEIN, 3.2),
            (-6.0, NERVE, 2.2),
        ] {
            let o = vec3(off, 0.0, 0.0);
            c.rod(
                SOFT,
                colour,
                &[
                    vec3(168.0, -60.0, 12.0 * s) + o,
                    vec3(190.0, -30.0, 62.0 * s) + o,
                    shoulder + vec3(8.0, 12.0, -15.0 * s) + o,
                    elbow + vec3(-13.0, 2.0, -13.0 * s) + o * 0.7,
                    wrist + vec3(3.0, 5.0, -8.0 * s) + o * 0.4,
                ],
                |t| thick * (1.0 - 0.6 * t),
            );
            c.rod(
                SOFT,
                colour,
                &[
                    vec3(610.0, -92.0, 7.0 * s) + o,
                    vec3(642.0, -30.0, 40.0 * s) + o,
                    knee.lerp(hip, 0.4) + vec3(14.0, 10.0, -9.0 * s) + o,
                    knee + vec3(18.0, -5.0, -7.0 * s) + o,
                    heel + vec3(-3.0, 6.0, -8.0 * s) + o * 0.4,
                ],
                |t| thick * (1.1 - 0.6 * t),
            );
        }

        // Arm.
        let arm =
            |a: Vec3, z: Vec3, t: f32, x: f32, y: f32, out: f32| a.lerp(z, t) + vec3(x, y, out * s);
        for (way, thick, colour) in [
            (
                [
                    arm(shoulder, elbow, -0.1, 0.0, -14.0, 12.0),
                    arm(shoulder, elbow, 0.5, -4.0, -8.0, 24.0),
                    arm(shoulder, elbow, 0.86, 0.0, 0.0, 8.0),
                ],
                15.0,
                RED,
            ),
            (
                [
                    arm(shoulder, elbow, 0.0, 14.0, -18.0, 0.0),
                    arm(shoulder, elbow, 0.55, 14.0, -22.0, 4.0),
                    arm(shoulder, elbow, 1.04, 8.0, -8.0, 4.0),
                ],
                17.0,
                DEEP,
            ),
            (
                [
                    arm(shoulder, elbow, 0.0, 14.0, -8.0, -10.0),
                    arm(shoulder, elbow, 0.5, 20.0, -16.0, -9.0),
                    arm(shoulder, elbow, 1.02, 10.0, -8.0, -4.0),
                ],
                14.0,
                RED,
            ),
            (
                [
                    arm(shoulder, elbow, 0.05, -8.0, 14.0, 0.0),
                    arm(shoulder, elbow, 0.55, -14.0, 20.0, 2.0),
                    arm(elbow, wrist, 0.14, 0.0, 6.0, 2.0),
                ],
                13.0,
                RED * 1.1,
            ),
        ] {
            c.meat(colour, &way, thick);
        }
        for k in 0..6 {
            let a = k as f32 / 6.0 * TAU;
            let o = vec3(0.6 * a.cos(), 0.8 * a.sin(), a.cos() * 0.8);
            c.meat(
                if k % 2 == 0 { RED } else { DEEP },
                &[
                    elbow + o * 9.0,
                    elbow.lerp(wrist, 0.35) + o * 15.0,
                    elbow.lerp(wrist, 0.80) + o * 8.0,
                ],
                10.0,
            );
            c.rod(
                BONE,
                SINEW,
                &[
                    elbow.lerp(wrist, 0.72) + o * 8.0,
                    wrist + o * 7.5,
                    wrist.lerp(tips, 0.4) + o * 8.0,
                ],
                |_| 1.6,
            );
        }
        // Thigh and shank.
        for (from, bulge, to, thick, colour) in [
            (
                vec3(572.0, -92.0, 45.0 * s),
                vec3(586.0, -26.0, 98.0 * s),
                knee + vec3(-8.0, 2.0, 0.0),
                21.0,
                RED,
            ),
            (
                vec3(612.0, -72.0, 54.0 * s),
                vec3(616.0, -8.0, 106.0 * s),
                knee + vec3(0.0, 0.0, 6.0 * s),
                21.0,
                RED * 1.08,
            ),
            (
                vec3(716.0, -44.0, 38.0 * s),
                vec3(676.0, 6.0, 98.0 * s),
                knee + vec3(16.0, -6.0, 6.0 * s),
                23.0,
                DEEP,
            ),
            (
                vec3(712.0, -30.0, 28.0 * s),
                vec3(668.0, 26.0, 74.0 * s),
                knee + vec3(12.0, -2.0, -8.0 * s),
                20.0,
                RED,
            ),
            (
                vec3(688.0, 4.0, 10.0 * s),
                vec3(650.0, 24.0, 56.0 * s),
                knee + vec3(4.0, 0.0, -10.0 * s),
                18.0,
                RED * 1.1,
            ),
            (
                vec3(640.0, -92.0, 40.0 * s),
                vec3(668.0, -48.0, 84.0 * s),
                hip.lerp(knee, 0.4),
                21.0,
                DEEP,
            ),
        ] {
            c.meat(colour, &[from, bulge, to], thick);
        }
        for k in 0..5 {
            let a = k as f32 / 5.0 * TAU + 0.4;
            let o = vec3(a.cos(), a.sin() * 0.7, a.sin() * 0.7 * s);
            let big = if k < 3 { 15.0 } else { 11.0 };
            c.meat(
                if k % 2 == 0 { RED } else { DEEP },
                &[
                    knee + o * 10.0,
                    knee.lerp(heel, 0.38) + o * 19.0,
                    knee.lerp(heel, 0.85) + o * 9.0,
                ],
                big,
            );
            c.rod(
                BONE,
                SINEW,
                &[
                    knee.lerp(heel, 0.76) + o * 10.0,
                    heel.lerp(knee, 0.08) + o * 11.0,
                    heel - way * 12.0 + o * 9.0,
                ],
                |_| 2.4,
            );
        }
        // Tail, with sinews to its tip.
        for (y, z, thick) in [
            (12.0f32, 16.0f32, 16.0f32),
            (-12.0, 16.0, 16.0),
            (0.0, 24.0, 13.0),
        ] {
            c.meat(
                if y > 0.0 { RED } else { DEEP },
                &[
                    vec3(690.0, -80.0 + y, (z + 6.0) * s),
                    vec3(780.0, -62.0 + y * 1.4, z * 1.35 * s),
                    vec3(870.0, -34.0 + y, 6.0 + z * s),
                    vec3(1000.0, -30.0 + y * 0.3, 36.0 + 0.3 * z * s),
                ],
                thick,
            );
        }
        // Neck: from the skull to the breastbone and the shoulder.
        for (from, to, thick, colour) in [
            (
                q(-64.0, -10.0, 42.0 * s),
                wall(160.0, 0.12 * s, 6.0),
                15.0,
                RED,
            ),
            (
                q(-74.0, 6.0, 36.0 * s),
                vec3(186.0, -70.0, 92.0 * s),
                17.0,
                DEEP,
            ),
            (
                q(-80.0, 14.0, 20.0 * s),
                vec3(170.0, -122.0, 74.0 * s),
                18.0,
                RED,
            ),
        ] {
            let m = from.lerp(to, 0.5);
            let [y, up, wide] = trunk(m.x.max(24.0));
            let off = vec3(0.0, m.y - y, m.z).normalize_or(Vec3::Y);
            let bulge = m.lerp(vec3(m.x, y, 0.0) + off * vec3(0.0, up, wide), 0.6);
            c.meat(colour, &[from, bulge, to], thick);
        }
        for (up, z, thick) in [
            (3.0f32, 17.0f32, 17.0f32),
            (18.0, 9.0, 15.0),
            (-14.0, 11.0, 12.0),
        ] {
            let line: Vec<Vec3> = (0..=6)
                .map(|j| {
                    let t = 0.005 + (ends[1] + 0.05) * j as f32 / 6.0;
                    let run = spine.at(t + 0.01) - spine.at(t);
                    let back = run.cross(Vec3::Z).normalize_or(Vec3::NEG_Y);
                    spine.at(t) + back * up + Vec3::Z * z * s
                })
                .collect();
            c.meat(if up > 10.0 { RED } else { DEEP * 1.1 }, &line, thick);
        }
        if deep {
            continue;
        }
        // Breast, fanning from the middle to the upper arm.
        for k in 0..11 {
            let t = k as f32 / 10.0;
            let x = 158.0 + 205.0 * t;
            c.meat(
                RED * (0.92 + 0.16 * ((k * 7) % 5) as f32 / 4.0),
                &[
                    wall(x, 0.04 * s, 5.0),
                    wall(x * 0.86 + 36.0, 0.62 * s, 0.0),
                    shoulder.lerp(elbow, 0.30 + 0.16 * t) + vec3(4.0, 8.0, -8.0 * s),
                ],
                16.0,
            );
        }
        // Belly straps with their cross sinews, and the slanting flank.
        for k in 0..6 {
            let (x, z) = (346.0 + 51.0 * k as f32, 347.0 + 51.0 * (k + 1) as f32);
            for r in [0.13f32, 0.33] {
                c.meat(
                    RED * (0.96 + 0.08 * ((k * 3) % 4) as f32 / 3.0),
                    &[
                        wall(x, r * s, 7.0),
                        wall((x + z) * 0.5, r * s, 3.0),
                        wall(z, r * s, 7.0),
                    ],
                    18.0,
                );
            }
        }
        for k in 0..15 {
            let x = 226.0 + 27.0 * k as f32;
            let end = (x + 105.0).min(668.0);
            c.meat(
                DEEP * (1.08 + 0.12 * ((k * 5) % 3) as f32),
                &[
                    wall(x, 1.95 * s, 6.0),
                    wall(x * 0.6 + end * 0.4, 1.35 * s, 3.0),
                    wall(end, 0.50 * s, 8.0),
                ],
                15.0,
            );
        }
        // Broad muscle of the back round to the arm.
        for k in 0..7 {
            let x = 260.0 + 34.0 * k as f32;
            c.meat(
                RED * (0.90 + 0.05 * (k % 3) as f32),
                &[
                    wall(x + 30.0, 2.75 * s, 7.0),
                    wall(x * 0.7 + 76.0, 2.0 * s, 0.0),
                    shoulder.lerp(elbow, 0.35) + vec3(12.0, -15.0, 2.0 * s),
                ],
                16.0,
            );
        }
        for r in [2.55f32, 2.95] {
            c.meat(
                DEEP,
                &[
                    wall(140.0, r * s, 10.0),
                    wall(300.0, r * s, 6.0),
                    wall(470.0, r * s, 4.0),
                    wall(650.0, r * s, 8.0),
                ],
                20.0,
            );
        }
    }

    if !deep {
        return;
    }
    let pink = vec3(0.66, 0.27, 0.235);
    let liver = vec3(0.150, 0.026, 0.017);
    // Lungs: two lobes on the left, four on the right.
    for (x, y, z, a, u, w) in [
        (212.0f32, -44.0f32, 58.0f32, 40.0f32, 48.0f32, 34.0f32),
        (292.0, -62.0, 72.0, 72.0, 58.0, 42.0),
        (206.0, -44.0, -58.0, 34.0, 46.0, 34.0),
        (252.0, -28.0, -76.0, 32.0, 42.0, 30.0),
        (306.0, -64.0, -72.0, 66.0, 58.0, 42.0),
        (318.0, -40.0, -10.0, 26.0, 26.0, 24.0),
    ] {
        c.egg(SOFT, pink, vec3(x, y, z), axes(a, u, w), 0.06);
    }
    // Heart: its tip to the left and back, vessels at the other end.
    c.egg(
        SOFT,
        vec3(0.36, 0.026, 0.024),
        vec3(262.0, -14.0, 8.0),
        [
            vec3(41.0, 8.0, 14.0),
            vec3(-6.0, 32.0, 0.0),
            vec3(-9.0, 0.0, 32.0),
        ],
        0.04,
    );
    for (x, y, z, r) in [
        (226.0f32, -14.0f32, 24.0f32, 16.0f32),
        (228.0, -8.0, -20.0, 19.0),
    ] {
        c.egg(
            SOFT,
            vec3(0.44, 0.085, 0.070),
            vec3(x, y, z),
            axes(r, r, r * 0.9),
            0.09,
        );
    }
    for (x, colour, line) in [
        (
            0.0f32,
            ARTERY,
            [
                vec3(268.0, 12.0, 14.0),
                vec3(248.0, 16.0, 22.0),
                vec3(292.0, 10.0, 18.0),
            ],
        ),
        (
            1.0,
            VEIN,
            [
                vec3(240.0, 14.0, 12.0),
                vec3(262.0, 19.0, 4.0),
                vec3(290.0, 8.0, 2.0),
            ],
        ),
    ] {
        c.rod(SOFT, colour, &line, |t| 1.9 - 0.5 * t - 0.2 * x);
    }
    // Great vessels, up the neck and down along the spine.
    c.rod(
        SOFT,
        ARTERY,
        &[
            vec3(236.0, -10.0, 4.0),
            vec3(208.0, -28.0, 6.0),
            vec3(210.0, -84.0, 16.0),
            vec3(300.0, -118.0, 12.0),
            vec3(460.0, -104.0, 7.0),
            vec3(612.0, -88.0, 4.0),
        ],
        |t| 9.5 - 4.5 * t,
    );
    c.rod(
        SOFT,
        VEIN,
        &[
            vec3(232.0, -22.0, -20.0),
            vec3(330.0, -58.0, -16.0),
            vec3(400.0, -84.0, -18.0),
            vec3(500.0, -96.0, -13.0),
            vec3(612.0, -84.0, -10.0),
        ],
        |t| 11.0 - 4.5 * t,
    );
    for s in [1.0f32, -1.0] {
        let line = |o: f32| {
            [
                vec3(206.0, -30.0, (8.0 + o) * s),
                vec3(130.0, -42.0, (20.0 + o) * s),
                vec3(60.0, -34.0, (24.0 + o) * s),
                q(-46.0, -38.0, (30.0 + o) * s),
            ]
        };
        c.rod(SOFT, ARTERY, &line(0.0), |t| 4.2 - 1.6 * t);
        c.rod(SOFT, VEIN, &line(9.0), |t| 5.2 - 2.0 * t);
        c.rod(SOFT, NERVE, &line(4.5), |_| 1.6);
    }
    // Windpipe with its rings, and the gullet behind it.
    let wind = Bow::new(&[
        q(-34.0, -46.0, 0.0),
        vec3(46.0, -8.0, -2.0),
        vec3(110.0, -22.0, 0.0),
        vec3(170.0, -28.0, 0.0),
        vec3(214.0, -44.0, 0.0),
    ]);
    for k in 0..30 {
        let t = (k as f32 + 0.5) / 30.0;
        let (a, b) = (wind.at(t - 0.0115), wind.at(t + 0.0115));
        c.rod(SOFT, RING * 1.1, &[a, a.lerp(b, 0.5), b], |t| {
            11.4 * (1.0 - 0.10 * (2.0 * t - 1.0).powi(2))
        });
    }
    c.rod(
        SOFT,
        RING * 0.8,
        &wind.way.iter().step_by(20).copied().collect::<Vec<_>>(),
        |_| 10.0,
    );
    c.egg(SOFT, RING, wind.at(0.0), axes(17.0, 15.0, 17.0), 0.06);
    for s in [1.0f32, -1.0] {
        c.rod(
            SOFT,
            RING,
            &[
                vec3(212.0, -44.0, 0.0),
                vec3(232.0, -56.0, 20.0 * s),
                vec3(262.0, -62.0, 52.0 * s),
            ],
            |t| 7.6 - 2.0 * t + 0.6 * (t * 90.0).sin(),
        );
        c.egg(
            SOFT,
            vec3(0.34, 0.075, 0.055),
            wind.at(0.16) + vec3(0.0, 0.0, 14.0 * s),
            axes(13.0, 6.0, 6.0),
            0.05,
        );
    }
    c.rod(
        SOFT,
        vec3(0.50, 0.20, 0.155),
        &[
            wind.at(0.05) - vec3(0.0, 18.0, 0.0),
            vec3(110.0, -48.0, 9.0),
            vec3(214.0, -74.0, 10.0),
            vec3(340.0, -76.0, 14.0),
            vec3(410.0, -58.0, 32.0),
        ],
        |_| 7.5,
    );
    // Midriff: a thin dome of muscle, half of it cut away.
    let dome = |u: f32, v: f32| {
        let r = PI * (0.42 + 1.16 * u);
        let p = wall(386.0, r, 17.0);
        let [y, ..] = trunk(386.0);
        vec3(386.0 - 36.0 * (1.0 - v * v), y, 0.0).lerp(vec3(386.0, p.y, p.z), v) * 0.001
    };
    crate::sheet(c.tris, crate::hummingbird_inside::MEAT, 90, 40, |u, v| {
        let v = v.max(0.02);
        let mut k = crate::corner(
            dome(u, v),
            crate::bent(dome, u, v),
            DEEP.lerp(SINEW * 0.7, smooth(0.45, 0.25, v)),
        );
        k.uv = bevy_math::vec2(u * 3.0, v * 0.1);
        k
    });
    // Liver in six lobes, the gall bladder between them.
    for (x, y, z, a, u, w) in [
        (404.0f32, -6.0f32, 62.0f32, 34.0f32, 44.0f32, 44.0f32),
        (398.0, 18.0, 20.0, 28.0, 38.0, 30.0),
        (398.0, 18.0, -24.0, 28.0, 38.0, 30.0),
        (408.0, -8.0, -68.0, 36.0, 46.0, 40.0),
        (430.0, -58.0, -70.0, 32.0, 34.0, 36.0),
        (424.0, -72.0, -18.0, 26.0, 22.0, 26.0),
    ] {
        c.egg(SOFT, liver, vec3(x, y, z), axes(a, u, w), 0.06);
    }
    c.egg(
        SOFT,
        vec3(0.085, 0.120, 0.035),
        vec3(422.0, 38.0, -3.0),
        [vec3(17.0, -4.0, 0.0), vec3(2.0, 9.0, 0.0), Vec3::Z * 9.0],
        0.02,
    );
    // Stomach, spleen along it, pancreas.
    c.rod(
        SOFT,
        vec3(0.60, 0.29, 0.225),
        &[
            vec3(424.0, -42.0, 56.0),
            vec3(446.0, -30.0, 82.0),
            vec3(478.0, 0.0, 74.0),
            vec3(478.0, 22.0, 22.0),
            vec3(456.0, 14.0, -26.0),
        ],
        |t| 34.0 * (1.0 - t).powf(0.6).max(0.32) * smooth(-0.05, 0.12, t).max(0.05),
    );
    c.rod(
        SOFT,
        vec3(0.215, 0.022, 0.036),
        &[
            vec3(436.0, -44.0, 112.0),
            vec3(474.0, -14.0, 118.0),
            vec3(516.0, 6.0, 104.0),
        ],
        |t| 11.5 * round(t),
    );
    c.rod(
        SOFT,
        vec3(0.62, 0.40, 0.26),
        &[
            vec3(462.0, -20.0, -46.0),
            vec3(500.0, -34.0, 0.0),
            vec3(494.0, -36.0, 58.0),
        ],
        |t| 8.5 * round(t) * (1.0 + 0.14 * (t * 46.0).sin()),
    );
    // Ten times its own length of gut, in folds.
    let gut = Bow::new(
        &(0..=54)
            .map(|k| {
                let row = k / 2;
                let t = row as f32 / 27.0;
                let end = (k % 2) as f32 * 2.0 - 1.0;
                let end = if row % 2 == 0 { end } else { -end };
                let deck = (row % 3) as f32;
                let luck = |n: f32| crate::macaw::hash(k as f32 * 0.37, n) - 0.5;
                let x = 504.0 + 122.0 * t + 34.0 * luck(1.0);
                let wide = (92.0 - 16.0 * deck) * smooth(1.35, 0.55, t);
                vec3(
                    x,
                    8.0 + 20.0 * deck - 24.0 * t + 22.0 * luck(2.0),
                    end * wide * (0.78 + 0.55 * luck(3.0)),
                )
            })
            .collect::<Vec<_>>(),
    );
    for part in gut.way.windows(9).step_by(8) {
        c.rod(SOFT, vec3(0.60, 0.29, 0.225), part, |_| 10.2);
    }
    c.rod(
        SOFT,
        vec3(0.50, 0.21, 0.16),
        &[
            vec3(520.0, -46.0, 30.0),
            vec3(600.0, -52.0, 22.0),
            vec3(676.0, -52.0, 8.0),
            vec3(740.0, -50.0, 0.0),
        ],
        |_| 12.0,
    );
    // Each kidney is a heap of small ones.
    for s in [1.0f32, -1.0] {
        for k in 0..46 {
            let y = 1.0 - 2.0 * (k as f32 + 0.5) / 46.0;
            let a = k as f32 * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            let d = vec3(y, r * a.cos(), r * a.sin());
            c.egg(
                SOFT,
                vec3(0.235, 0.038, 0.030) * (0.9 + 0.05 * (k % 5) as f32),
                vec3(530.0 - 12.0 * s, -92.0, 58.0 * s) + d * vec3(42.0, 24.0, 25.0),
                axes(11.0, 9.5, 9.5),
                0.03,
            );
        }
        c.egg(
            SOFT,
            vec3(0.62, 0.42, 0.22),
            vec3(478.0 - 12.0 * s, -94.0, 42.0 * s),
            axes(12.0, 6.0, 8.0),
            0.06,
        );
        c.rod(
            SOFT,
            vec3(0.62, 0.46, 0.36),
            &[
                vec3(530.0, -84.0, 56.0 * s),
                vec3(600.0, -66.0, 40.0 * s),
                vec3(664.0, -22.0, 9.0 * s),
            ],
            |_| 2.6,
        );
        for (o, colour) in [(0.0f32, ARTERY), (8.0, VEIN)] {
            c.rod(
                SOFT,
                colour,
                &[
                    vec3(512.0 + o, -98.0, 0.0),
                    vec3(516.0 + o, -90.0, 30.0 * s),
                    vec3(524.0 + o, -86.0, 60.0 * s),
                ],
                |_| 3.4,
            );
        }
    }
    c.egg(
        SOFT,
        vec3(0.62, 0.34, 0.27),
        vec3(662.0, 2.0, 0.0),
        axes(28.0, 20.0, 22.0),
        0.03,
    );
}
