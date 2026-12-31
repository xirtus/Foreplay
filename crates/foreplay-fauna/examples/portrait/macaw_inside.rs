//! The same macaw without its coat: skeleton, muscles, organs, vessels and
//! nerves. From the neck down the toucan is built from it too.
//!
//! What only a parrot has: an upper bill that swings on a hinge at the brow, a
//! ring of bone right round the eye, and two jaw muscles no other bird owns,
//! one from between the eyes to the inside of the jaw and one over the cheek
//! to its outside. The crop lies across the root of the neck. Neither gall
//! bladder nor blind guts. Places go by its own outline: millimetres from the
//! bill along the spine, then how far to the skin of back and side.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, RING, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SINEW, SOFT};
use crate::trace::Tri;
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec3};
use foreplay_fauna::Loft;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Where things lie in a perching bird: places as the macaw has them, `map`
/// from its millimetres along the spine to the other's, `k` its size.
pub struct Frame<'a> {
    /// Whether it draws all below the heel as well.
    pub shanks: bool,
    pub body: &'a Loft,
    pub map: &'a [[f32; 2]],
    pub k: f32,
    /// How much of the depth in front is flesh and not feathers, against the
    /// macaw.
    pub front: f32,
    /// Elbow, wrist and fingertip of either open wing; shut without.
    pub wings: Option<[[Vec3; 3]; 2]>,
    /// Whether those are flippers, which are drawn elsewhere.
    pub paddles: bool,
    /// Bones of the neck.
    pub neck: usize,
}

impl Frame<'_> {
    /// Along the spine, and how far to the skin of back and left side.
    pub fn at(&self, a: f32, back: f32, side: f32) -> Vec3 {
        let i = self.map.partition_point(|m| m[0] <= a);
        let i = i.clamp(1, self.map.len() - 1);
        let [p, q] = [self.map[i - 1], self.map[i]];
        let a = p[1] + (q[1] - p[1]) * (a - p[0]) / (q[0] - p[0]);
        let (l, r) = (self.body.at(a, FRAC_PI_2), self.body.at(a, -FRAC_PI_2));
        // Its left is +x.
        let (l, r) = if l.x > r.x { (l, r) } else { (r, l) };
        let mid = (l + r) * 0.5;
        let skin = self.body.at(a, if back > 0.0 { 0.0 } else { PI });
        let back = if back < 0.0 { back * self.front } else { back };
        (mid + (skin - mid) * back.abs() + (l - mid) * side) / self.k
    }
    /// Half axes of a shape there: along, to the back, to the side.
    pub fn axes(&self, a: f32, along: f32, back: f32, side: f32) -> [Vec3; 3] {
        let run = (self.at(a + 1.0, 0.0, 0.0) - self.at(a - 1.0, 0.0, 0.0)).normalize();
        [Vec3::X * side, run.cross(Vec3::X) * back, run * along]
    }
}

/// `deep` opens its left side. `legs` are heel and sole of either foot.
pub fn build(tris: &mut Vec<Tri>, body: &Loft, legs: [[Vec3; 2]; 2], eyes: [Vec3; 2], deep: bool) {
    let frame = Frame {
        shanks: true,
        body,
        map: &[[0.0, 0.0], [100.0, 100.0]],
        k: 1.0,
        front: 1.0,
        wings: None,
        paddles: false,
        neck: 12,
    };
    let b = |a: f32, back: f32, side: f32| frame.at(a, back, side);
    let axes = |a: f32, along: f32, back: f32, side: f32| frame.axes(a, along, back, side);
    let mut c = Clay { tris, mm: 1.0 };

    // Skull: a high round case, the brow, and the ring round either eye.
    c.egg(
        BONE,
        IVORY,
        b(35.0, 0.22, 0.0),
        axes(35.0, 17.0, 17.5, 18.5),
        0.015,
    );
    c.egg(
        BONE,
        IVORY,
        b(15.0, 0.52, 0.0),
        axes(15.0, 15.0, 9.5, 13.0),
        0.02,
    );
    // The plate between the eyes.
    c.egg(
        BONE,
        IVORY,
        b(19.0, 0.10, 0.0),
        axes(19.0, 14.0, 15.0, 2.0),
        0.0,
    );
    // The hinge of the upper bill.
    c.rod(
        BONE,
        IVORY * 0.9,
        &[b(3.0, 0.62, -0.72), b(2.0, 0.80, 0.0), b(3.0, 0.62, 0.72)],
        |_| 2.6,
    );
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let near = side > 0.0;
        let out = Vec3::X * side;
        let ring: Vec<Vec3> = (0..=24)
            .map(|k| {
                let a = k as f32 / 24.0 * TAU;
                eyes[i] - out * 0.5 + vec3(0.0, a.sin() * 11.0, a.cos() * 10.5)
            })
            .collect();
        c.rod(BONE, IVORY, &ring, |t| 1.8 + 0.5 * (t * TAU).sin());
        // The ball, white behind its iris, on its nerve.
        c.rod(
            SOFT,
            NERVE,
            &[
                eyes[i] - out * 5.0,
                b(29.0, 0.32, 0.30 * side),
                b(32.0, 0.20, 0.10 * side),
            ],
            |_| 1.9,
        );
        // Bar of the cheek, that pushes the upper bill, and the bone it
        // rests on at the ear.
        c.rod(
            BONE,
            IVORY,
            &[
                b(1.0, -0.36, 0.80 * side),
                b(18.0, -0.42, 0.82 * side),
                b(35.0, -0.40, 0.72 * side),
            ],
            |_| 1.4,
        );
        c.bone(
            b(36.0, -0.05, 0.62 * side),
            b(35.0, -0.46, 0.66 * side),
            4.2,
        );
        // The jaw: a deep blade running back from the scoop.
        let jaw = |u: f32, v: f32| {
            let a = -2.0 + 43.0 * v;
            let high = (0.20 + 0.14 * smooth(1.0, 0.2, v)) * smooth(1.0, 0.86, v).sqrt();
            let mid = -0.80 + 0.14 * v;
            let t = u * TAU;
            b(a, mid + high * t.cos(), (0.78 - 0.16 * v) * side) + out * t.sin() * 2.0
        };
        sheet(c.tris, BONE, 36, 60, |u, v| {
            let mut n = bent(jaw, u, v);
            if n.dot(jaw(u, v) - jaw(u + 0.5, v)) < 0.0 {
                n = -n;
            }
            corner(jaw(u, v), n, IVORY)
        });
        // The tongue bone's horn, up behind the skull.
        c.rod(
            BONE,
            IVORY,
            &[
                b(10.0, -0.86, 0.25 * side),
                b(32.0, -0.88, 0.50 * side),
                b(47.0, -0.50, 0.62 * side),
            ],
            |t| 1.0 - 0.5 * t,
        );
        // Jaw muscles. Under the eye, from between the eyes to the inside.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                DEEP * 1.15,
                &[
                    b(11.0 + 4.0 * k, 0.10, 0.18 * side),
                    b(14.0 + 5.0 * k, -0.30, 0.48 * side),
                    b(19.0 + 6.0 * k, -0.80, 0.52 * side),
                ],
                6.0,
            );
        }
        if !(near && deep) {
            // Over the cheek to the outside of the jaw.
            for k in 0..5 {
                let k = k as f32;
                c.meat(
                    RED * (0.95 + 0.05 * k),
                    &[
                        b(12.0 + 4.6 * k, -0.16 - 0.02 * k, 0.88 * side),
                        b(14.0 + 5.0 * k, -0.56, 0.93 * side),
                        b(13.0 + 5.6 * k, -0.94 + 0.02 * k, 0.66 * side),
                    ],
                    5.2,
                );
            }
        }
        // From the temple, behind the eye, and the one that opens the bill.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                RED * (0.90 + 0.08 * k),
                &[
                    b(39.0 + 3.0 * k, 0.42 - 0.24 * k, 0.70 * side),
                    b(38.0 + 1.5 * k, 0.02 - 0.12 * k, 0.86 * side),
                    b(30.0 + 2.0 * k, -0.52, 0.80 * side),
                ],
                5.2,
            );
        }
        c.meat(
            DEEP,
            &[
                b(49.0, 0.10, 0.48 * side),
                b(47.0, -0.30, 0.68 * side),
                b(40.0, -0.72, 0.60 * side),
            ],
            6.0,
        );
    }
    // Its thick tongue.
    c.rod(
        SOFT,
        vec3(0.10, 0.045, 0.04),
        &[
            b(22.0, -0.72, 0.0),
            b(6.0, -0.60, 0.0),
            vec3(0.0, -15.0, 18.0),
        ],
        |t| 5.5 * (1.0 - t.powi(6)).max(0.02),
    );

    below(tris, &frame, legs, deep, [true, false]);
}

/// All from the neck down, with a `crop` and with a bladder of `gall` or not.
pub fn below(
    tris: &mut Vec<Tri>,
    frame: &Frame,
    legs: [[Vec3; 2]; 2],
    deep: bool,
    organs: [bool; 2],
) {
    below_with_neck(tris, frame, legs, deep, organs, None);
}

/// A fitted cervical path uses the same joints as the moving skin.
/// The final attachment is on the first vertebra of this frame's back.
/// Returns the triangles of the intact gizzard and its tendon for surface detail.
pub fn below_with_neck(
    tris: &mut Vec<Tri>,
    frame: &Frame,
    legs: [[Vec3; 2]; 2],
    deep: bool,
    [crop, gall]: [bool; 2],
    cervical: Option<[Vec3; 7]>,
) -> std::ops::Range<usize> {
    let b = |a: f32, back: f32, side: f32| frame.at(a, back, side);
    let axes = |a: f32, along: f32, back: f32, side: f32| frame.axes(a, along, back, side);
    let k = frame.k;
    let legs = legs.map(|l| l.map(|p| p / k));
    let mut c = Clay { tris, mm: k };

    let neck = if let Some(points) = cervical {
        let mut path = [Vec3::ZERO; 8];
        path[..7].copy_from_slice(&points.map(|p| p / k));
        path[7] = b(124.0, 0.60, 0.0);
        // Check both ends of the join against the last cervical span
        // and the first thoracic bone, not just the outer skin.
        let join = path[7] - path[6];
        debug_assert!((path[6] - path[5]).angle_between(join).to_degrees() < 20.0);
        debug_assert!(join.angle_between(b(130.3, 0.61, 0.0) - path[7]).to_degrees() < 20.0);
        Bow::new(&path)
    } else {
        Bow::new(&[
            b(48.0, -0.04, 0.0),
            b(57.0, 0.22, 0.0),
            b(68.0, 0.36, 0.0),
            b(80.0, 0.24, 0.0),
            b(91.0, 0.02, 0.0),
            b(102.0, 0.06, 0.0),
            b(113.0, 0.34, 0.0),
            b(124.0, 0.58, 0.0),
        ])
    };
    let nape = |t: f32| {
        let run = neck.at(t + 0.01) - neck.at(t - 0.01);
        let n = Vec3::X.cross(run).normalize_or(Vec3::Y);
        if n.dot(b(80.0, 1.0, 0.0) - b(80.0, 0.0, 0.0)) < 0.0 {
            -n
        } else {
            n
        }
    };
    let beside = |from: f32, to: f32, up: f32, x: f32, n: usize| -> Vec<Vec3> {
        (0..=n)
            .map(|i| {
                let t = from + (to - from) * i as f32 / n as f32;
                neck.at(t) + nape(t) * up + Vec3::X * x
            })
            .collect()
    };
    let count = frame.neck as f32;
    for i in 0..frame.neck {
        let (s, e) = ((i as f32 + 0.04) / count, (i as f32 + 0.96) / count);
        let (p, q, up) = (neck.at(s), neck.at(e), nape((s + e) * 0.5));
        let thick = 3.9 + 0.09 * i as f32;
        c.bone(p, q, thick);
        c.bone(p.lerp(q, 0.5), p.lerp(q, 0.6) + up * 7.0, 1.6);
        for side in [1.0f32, -1.0] {
            c.bone(p.lerp(q, 0.1), p + (up * 2.2 + Vec3::X * side * 6.6), 1.9);
            c.bone(p.lerp(q, 0.7), q + (up * 3.4 + Vec3::X * side * 4.8), 1.7);
        }
    }

    // Back, hip shield, tail and the plough that carries its feathers.
    for i in 0..7 {
        let a = 124.0 + 6.6 * i as f32;
        c.bone(b(a, 0.60, 0.0), b(a + 6.3, 0.61, 0.0), 4.0);
        c.egg(
            BONE,
            IVORY,
            b(a + 3.2, 0.74, 0.0),
            axes(a, 3.1, 5.0, 1.0),
            0.0,
        );
        c.bone(b(a + 3.2, 0.64, -0.24), b(a + 3.2, 0.64, 0.24), 1.4);
    }
    c.egg(
        BONE,
        IVORY,
        b(203.0, 0.62, 0.0),
        axes(203.0, 34.0, 5.5, 9.0),
        0.02,
    );
    for i in 0..6 {
        let a = 238.0 + 6.0 * i as f32;
        let d = 0.52 - 0.03 * i as f32;
        c.bone(b(a, d, 0.0), b(a + 5.6, d - 0.02, 0.0), 3.2);
        c.bone(b(a + 3.0, d, -0.30), b(a + 3.0, d, 0.30), 1.3);
    }
    c.egg(
        BONE,
        IVORY,
        b(281.0, 0.36, 0.0),
        axes(281.0, 10.0, 4.2, 1.6),
        0.0,
    );

    // The breastbone and its deep keel.
    let plate = |u: f32, v: f32| {
        let x = u * 2.0 - 1.0;
        let wide = 0.44 + 0.10 * smooth(0.0, 0.6, v) - 0.12 * smooth(0.85, 1.0, v);
        b(117.0 + 78.0 * v, -0.34 + 0.12 * x * x, x * wide)
    };
    sheet(c.tris, BONE, 60, 90, |u, v| {
        corner(plate(u, v) * k, bent(plate, u, v), IVORY)
    });
    for face in [1.0f32, -1.0] {
        let keel = |u: f32, v: f32| {
            let low = 0.46 * smooth(-0.06, 0.12, v) * (1.0 - 0.90 * smooth(0.30, 1.0, v));
            b(
                113.0 + 80.0 * v + 3.0 * u,
                -0.34 - low * u,
                face * 0.024 * (1.4 - u),
            )
        };
        sheet(c.tris, BONE, 40, 90, |u, v| {
            corner(keel(u, v) * k, Vec3::X * face, IVORY)
        });
    }

    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let near = side > 0.0;
        let shoulder = b(102.0, 0.20, 0.60 * side);
        // Raven's bone, blade, and the slight wishbone.
        c.bone(b(118.0, -0.36, 0.20 * side), shoulder, 4.6);
        c.rod(
            BONE,
            IVORY,
            &[
                shoulder,
                b(126.0, 0.50, 0.54 * side),
                b(158.0, 0.64, 0.40 * side),
            ],
            |t| 2.6 - 1.2 * t,
        );
        c.rod(
            BONE,
            IVORY,
            &[shoulder, b(103.0, -0.24, 0.42 * side), b(110.0, -0.62, 0.0)],
            |t| 1.9 - 0.7 * t,
        );
        // Hips, open below.
        c.egg(
            BONE,
            IVORY,
            b(205.0, 0.56, 0.24 * side),
            [
                Vec3::X * 7.5 * side,
                axes(205.0, 1.0, 3.6, 1.0)[1],
                axes(205.0, 32.0, 1.0, 1.0)[2],
            ],
            0.03,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(204.0, 0.30, 0.40 * side),
                b(224.0, 0.00, 0.44 * side),
                b(248.0, -0.20, 0.36 * side),
            ],
            |_| 1.1,
        );
        // Ribs: a back half and a breast half with an elbow between.
        for k in 0..7 {
            let k = k as f32;
            let a = 127.0 + 6.6 * k;
            let full = 1.0 + 0.02 * k;
            c.rod(
                BONE,
                IVORY,
                &[
                    b(a, 0.60, 0.08 * side),
                    b(a + 2.0, 0.54, 0.46 * side),
                    b(a + 9.0, 0.22, 0.66 * full * side),
                    b(a + 14.0, -0.10, 0.64 * full * side),
                    b(a + 8.0, -0.30, 0.50 * side),
                ],
                |t| 1.35 - 0.25 * (t * PI).sin(),
            );
            if k < 6.0 {
                c.bone(
                    b(a + 9.5, 0.18, 0.67 * full * side),
                    b(a + 17.5, 0.30, 0.68 * full * side),
                    1.0,
                );
            }
        }
        // Leg: the knee high in the feathers, then shin, heel, short shank.
        let hip = b(200.0, 0.40, 0.42 * side);
        let knee = b(184.0, -0.56, 0.62 * side);
        let [heel, sole] = legs[i];
        c.bone(hip, knee, 4.2);
        c.egg(
            BONE,
            IVORY,
            knee + vec3(0.0, 1.0, 3.5),
            axes(184.0, 3.2, 2.4, 2.8),
            0.0,
        );
        c.bone(knee, heel, 3.7);
        c.bone(
            knee + vec3(3.4 * side, -3.0, -2.0),
            knee.lerp(heel, 0.6) + out(side) * 1.6,
            1.2,
        );
        if frame.shanks {
            c.bone(heel, sole, 4.0);
        }
        for (dz, colour, thick) in [
            (0.0f32, NERVE, 1.3f32),
            (2.6, ARTERY, 1.1),
            (-2.6, VEIN, 1.3),
        ] {
            c.rod(
                SOFT,
                colour,
                &[
                    b(198.0, 0.26, 0.24 * side),
                    hip + vec3(5.0 * side, -8.0, -6.0 + dz),
                    knee + vec3(3.0 * side, 0.0, -9.0 + dz),
                    knee.lerp(heel, 0.55) + vec3(3.5 * side, 0.0, -4.0 + dz),
                    heel + vec3(3.5 * side, 3.0, -2.0 + dz),
                ],
                |t| thick * (1.0 - 0.5 * t),
            );
        }
        // Drumstick: bellies up high, only sinews reach the foot.
        let shank = |t: f32, x: f32, z: f32| knee.lerp(heel, t) + vec3(x * side, 0.0, z);
        for (x, z, thick, end, colour) in [
            (4.5, -5.0, 9.0, 0.74, RED),
            (-4.0, -5.0, 7.5, 0.70, DEEP),
            (4.5, 4.5, 7.6, 0.72, RED * 1.08),
            (-3.0, 5.0, 6.5, 0.66, DEEP * 1.1),
        ] {
            c.meat(
                colour,
                &[
                    shank(-0.02, x * 0.6, z * 0.6),
                    shank(end * 0.42, x * 1.25, z * 1.25),
                    shank(end, x * 0.5, z * 0.6),
                ],
                thick,
            );
            c.rod(
                BONE,
                SINEW,
                &[
                    shank(end * 0.9, x * 0.55, z * 0.62),
                    shank(1.0, x * 0.55, z * 0.8),
                    sole + vec3(x * 0.5 * side, 3.0, z * 0.7),
                ][..if frame.shanks { 3 } else { 2 }],
                |_| 1.1,
            );
        }
        if near && deep {
            continue;
        }

        // Thigh.
        for (a, d, x, dz, thick) in [
            (178.0, 0.50, 0.34, 4.0, 9.0),
            (194.0, 0.56, 0.44, -1.0, 9.5),
            (210.0, 0.50, 0.46, -6.0, 10.0),
            (226.0, 0.36, 0.42, -10.0, 9.0),
        ] {
            let from = b(a, d, x * side);
            let to = knee + vec3(3.0 * side, 0.0, dz);
            c.meat(
                RED * (0.86 + thick * 0.016),
                &[from, from.lerp(to, 0.5) + out(side) * 9.0, to],
                thick,
            );
        }
        let open = frame.wings.map(|w| w[i].map(|p| p / k));
        let shut = [b(178.0, 0.14, 0.80 * side), b(94.0, -0.16, 0.90 * side)];
        let [elbow, wrist] = open.map_or(shut, |w| [w[0], w[1]]);
        if frame.paddles {
            // Nothing but what moves them is in the body.
        } else if let Some([.., tip]) = open {
            spread(&mut c, [shoulder, elbow, wrist, tip]);
        } else {
            folded(&mut c, &b, side, [shoulder, elbow, wrist]);
        }
        // The great muscle of the downstroke fans from the keel to the arm.
        for k in 0..13 {
            let t = k as f32 / 12.0;
            let a = 110.0 + 84.0 * t;
            let low = -0.84 + 0.34 * smooth(0.3, 1.0, t);
            c.meat(
                RED * (0.92 + 0.16 * ((k * 7) % 5) as f32 / 4.0),
                &[
                    b(a, low, 0.05 * side),
                    b(a * 0.92 + 9.0, low + 0.14, 0.52 * side),
                    b(a * 0.55 + 52.0, -0.18 - 0.05 * t, (0.80 - 0.10 * t) * side),
                    if open.is_none() {
                        b(112.0 + 5.0 * t, 0.12, 0.72 * side)
                    } else {
                        shoulder.lerp(elbow, 0.10 + 0.30 * t) - Vec3::Y * 5.0
                    },
                ],
                9.8 - 1.8 * t,
            );
        }
        // Back, shoulder, arm and forearm.
        for (from, bulge, to, thick, colour) in [
            (
                b(150.0, 0.74, 0.04 * side),
                b(134.0, 0.62, 0.50 * side),
                b(116.0, 0.28, 0.72 * side),
                7.6,
                DEEP,
            ),
            (
                b(120.0, 0.76, 0.04 * side),
                b(110.0, 0.60, 0.44 * side),
                b(110.0, 0.30, 0.70 * side),
                7.6,
                RED,
            ),
        ] {
            c.meat(colour, &[from, bulge, to], thick);
        }
        // Long ones of the back, between spine and shoulder blade.
        for (x, thick, colour) in [(0.13f32, 5.2f32, DEEP * 1.1), (0.30, 5.4, RED)] {
            c.meat(
                colour,
                &[
                    b(116.0, 0.62, x * side),
                    b(142.0, 0.72, x * side),
                    b(170.0, 0.72, x * side),
                    b(192.0, 0.66, x * side),
                ],
                thick,
            );
        }
        // Belly, and what lifts, spreads and lowers the tail.
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                RED * (0.95 + 0.05 * k),
                &[
                    b(184.0 + 4.0 * k, -0.52 + 0.15 * k, (0.24 + 0.09 * k) * side),
                    b(218.0, -0.62 + 0.18 * k, (0.38 + 0.08 * k) * side),
                    b(256.0, -0.34 + 0.10 * k, 0.20 * side),
                ],
                7.5,
            );
        }
        for (d, x, thick, colour) in [
            (0.64f32, 0.20f32, 6.5f32, DEEP),
            (0.20, 0.42, 7.0, RED),
            (-0.10, 0.34, 7.0, DEEP),
        ] {
            c.meat(
                colour,
                &[
                    b(226.0, d, x * side),
                    b(252.0, d * 0.95, x * 1.15 * side),
                    b(284.0, 0.22 + 0.2 * d, 0.16 * side),
                ],
                thick,
            );
        }
        // Neck: slips that each leap over three bones.
        for k in 0..10 {
            let (from, to) = (k as f32 / 12.0, (k as f32 + 3.4) / 12.0);
            for (up, x, colour) in [
                (6.2f32, 3.2f32, RED),
                (0.8, 7.2, DEEP * 1.1),
                (-5.4, 3.6, DEEP),
            ] {
                c.meat(
                    colour * (0.93 + 0.14 * ((k * 5) % 3) as f32 / 2.0),
                    &beside(from, to.min(1.0), up, x * side, 5),
                    3.9 + 0.12 * k as f32,
                );
            }
        }
    }

    if !deep {
        return 0..0;
    }
    // The muscle of the upstroke lies along the keel; its sinew runs over the
    // shoulder like a rope over a pulley.
    for k in 0..4 {
        let t = k as f32 / 3.0;
        c.meat(
            DEEP * 1.3,
            &[
                b(184.0 - 16.0 * t, -0.42 - 0.10 * t, 0.07),
                b(150.0, -0.44 - 0.18 * t, 0.15),
                b(119.0, -0.40, 0.20),
            ],
            5.6,
        );
    }
    c.rod(
        BONE,
        SINEW * 1.15,
        &[
            b(121.0, -0.40, 0.21),
            b(107.0, -0.08, 0.48),
            b(101.0, 0.26, 0.62),
            b(110.0, 0.28, 0.68),
        ],
        |_| 1.5,
    );
    let liver = vec3(0.125, 0.020, 0.013);
    // Heart with its fat, the greater vessels on top.
    c.egg(
        SOFT,
        vec3(0.34, 0.024, 0.022),
        b(140.0, -0.12, 0.22),
        axes(140.0, 15.0, 10.5, 10.5),
        0.04,
    );
    c.egg(
        SOFT,
        vec3(0.44, 0.13, 0.075),
        b(130.0, -0.06, 0.24),
        axes(130.0, 5.5, 8.5, 9.0),
        0.09,
    );
    for (x, k) in [(0.34f32, 0.85f32), (-0.30, 1.1)] {
        c.egg(
            SOFT,
            liver,
            b(163.0, -0.16, x),
            axes(163.0, 16.0 * k, 9.5 * k, 9.0),
            0.05,
        );
    }
    // Lungs, pressed between the ribs of the back.
    for x in [0.34f32, -0.34] {
        c.egg(
            SOFT,
            vec3(0.62, 0.235, 0.20),
            b(145.0, 0.38, x),
            axes(145.0, 19.0, 8.0, 8.5),
            0.08,
        );
    }
    // Gullet, crop across the root of the neck, glandular stomach, gizzard.
    let gut = vec3(0.58, 0.27, 0.20);
    let mut gullet = beside(0.0, 0.46, -7.5, -3.0, 10);
    gullet.push(b(92.0, if crop { -0.44 } else { -0.30 }, 0.0));
    c.rod(SOFT, vec3(0.52, 0.215, 0.165), &gullet, |_| 2.9);
    if crop {
        c.egg(
            SOFT,
            vec3(0.60, 0.29, 0.20),
            b(98.0, -0.50, 0.06),
            axes(98.0, 13.0, 11.5, 19.0),
            0.09,
        );
    } else {
        // Only a gullet that widens.
        c.rod(
            SOFT,
            vec3(0.52, 0.215, 0.165),
            &[
                b(91.0, -0.28, 0.0),
                b(97.0, -0.32, 0.0),
                b(106.0, -0.32, 0.0),
            ],
            |t| 2.9 + 1.6 * (t * PI).sin(),
        );
    }
    if gall {
        c.rod(
            SOFT,
            vec3(0.050, 0.145, 0.040),
            &[
                b(158.0, -0.34, 0.40),
                b(172.0, -0.42, 0.46),
                b(186.0, -0.46, 0.46),
            ],
            |t| 1.2 + 3.0 * (t * PI * 0.86).sin(),
        );
    }
    c.rod(
        SOFT,
        vec3(0.52, 0.215, 0.165),
        &[
            b(104.0, -0.36, 0.0),
            b(116.0, 0.02, 0.06),
            b(134.0, 0.22, 0.12),
            b(152.0, 0.20, 0.20),
        ],
        |_| 2.8,
    );
    c.rod(
        SOFT,
        vec3(0.62, 0.31, 0.22),
        &[
            b(150.0, 0.20, 0.19),
            b(165.0, 0.16, 0.30),
            b(184.0, 0.06, 0.36),
            b(198.0, -0.06, 0.38),
        ],
        |t| 3.4 + 4.6 * (t * PI).sin().max(0.0).powf(0.7),
    );
    let first = c.tris.len();
    c.egg(
        SOFT,
        vec3(0.40, 0.070, 0.050),
        b(207.0, -0.12, 0.40),
        axes(207.0, 15.5, 15.0, 12.0),
        0.03,
    );
    // Its two thick muscles meet in a disc of sinew.
    c.egg(
        SOFT,
        vec3(0.72, 0.64, 0.54),
        b(207.0, -0.12, 0.63),
        axes(207.0, 8.0, 7.6, 2.8),
        0.03,
    );
    let gizzard = first..c.tris.len();
    c.egg(
        SOFT,
        vec3(0.20, 0.018, 0.028),
        b(177.0, 0.16, 0.42),
        axes(177.0, 3.6, 3.6, 3.4),
        0.02,
    );
    // The long gut in loops; the first one holds the sweetbread.
    let coil: Vec<Vec3> = (0..=130)
        .map(|k| {
            let t = k as f32 / 130.0;
            let a = t * TAU * 6.0;
            b(
                217.0 + 25.0 * t,
                -0.12 + 0.06 * t + (0.34 - 0.10 * t) * a.sin(),
                0.08 + (0.40 - 0.12 * t) * a.cos(),
            )
        })
        .collect();
    for k in 0..5 {
        let end = (k * 26 + 27).min(coil.len());
        c.rod(SOFT, gut, &coil[k * 26..end], |_| 3.4);
    }
    let first = [
        b(210.0, -0.40, 0.30),
        b(214.0, -0.60, 0.34),
        b(232.0, -0.66, 0.34),
        b(242.0, -0.50, 0.38),
        b(234.0, -0.40, 0.44),
        b(219.0, -0.40, 0.44),
    ];
    c.rod(SOFT, gut * 1.06, &first, |_| 3.3);
    c.rod(
        SOFT,
        vec3(0.66, 0.40, 0.27),
        &[
            b(217.0, -0.50, 0.42),
            b(226.0, -0.53, 0.43),
            b(237.0, -0.53, 0.41),
        ],
        |t| 2.3 + 0.5 * (t * 40.0).sin(),
    );
    c.rod(
        SOFT,
        gut,
        &[
            b(238.0, 0.0, 0.10),
            b(248.0, 0.10, 0.06),
            b(262.0, -0.10, 0.0),
        ],
        |t| 3.2 + 2.6 * smooth(0.4, 0.8, t),
    );
    for k in 0..3 {
        let a = 184.0 + 16.0 * k as f32;
        c.egg(
            SOFT,
            vec3(0.215, 0.032, 0.024),
            b(a, 0.40, 0.26),
            axes(a, 9.0, 4.6, 6.5),
            0.07,
        );
    }

    // Windpipe down the front of the neck to the voice box, where it forks.
    let mut pipe = beside(0.02, 0.60, -8.5, 3.6, 16);
    let fork = b(124.0, 0.04, 0.16);
    pipe.extend([b(106.0, -0.14, 0.18), b(115.0, -0.05, 0.18), fork]);
    let parts = 6;
    for k in 0..parts {
        let cut = |k: usize| k * (pipe.len() - 1) / parts;
        c.rod(SOFT, RING, &pipe[cut(k)..=cut(k + 1)], |t| {
            2.9 + 0.32 * (t * 75.0).sin().max(-0.4)
        });
    }
    c.egg(SOFT, RING * 0.9, fork, axes(124.0, 4.5, 3.6, 4.2), 0.04);
    for x in [0.12f32, 0.20] {
        c.meat(
            DEEP * 1.2,
            &[
                b(108.0, -0.10, x),
                b(116.0, -0.02, x + 0.04),
                b(125.0, 0.08, x),
            ],
            2.0,
        );
    }
    for x in [0.32f32, -0.30] {
        c.rod(
            SOFT,
            RING,
            &[fork, b(130.0, 0.16, x * 0.7), b(137.0, 0.32, x)],
            |t| 2.1 + 0.25 * (t * 60.0).sin(),
        );
    }
    // Vein, artery and the long nerve on the flank of the neck, a gland on
    // them, and the thymus in a chain.
    for (up, x, colour, thick) in [
        (-3.5f32, 6.6f32, VEIN, 1.5f32),
        (-6.0, 5.8, ARTERY, 1.1),
        (-1.4, 7.0, NERVE, 0.75),
    ] {
        let mut line = beside(0.02, 0.74, up, x, 16);
        line.extend([b(116.0, 0.10, 0.28), b(129.0, 0.0, 0.26)]);
        c.rod(SOFT, colour, &line, |t| thick * (0.75 + 0.4 * t));
    }
    c.egg(
        SOFT,
        vec3(0.40, 0.08, 0.06),
        b(115.0, 0.06, 0.34),
        axes(115.0, 3.6, 2.4, 2.4),
        0.03,
    );
    // The great artery bends to the right and runs back under the spine.
    c.rod(
        SOFT,
        ARTERY,
        &[
            b(131.0, -0.04, 0.16),
            b(123.0, 0.24, 0.0),
            b(134.0, 0.48, -0.02),
            b(180.0, 0.49, 0.06),
            b(238.0, 0.40, 0.06),
        ],
        |t| 2.6 - 1.4 * t,
    );
    c.rod(
        SOFT,
        VEIN,
        &[
            b(134.0, 0.04, 0.24),
            b(158.0, 0.28, 0.16),
            b(190.0, 0.30, 0.18),
            b(230.0, 0.32, 0.14),
        ],
        |t| 2.6 - 1.2 * t,
    );
    // To the wing: artery, vein and the plait of nerves.
    for (d, colour, thick) in [(0.0f32, ARTERY, 1.6f32), (-0.08, VEIN, 1.8)] {
        c.rod(
            SOFT,
            colour,
            &[
                b(130.0, d, 0.26),
                b(116.0, 0.10 + d, 0.50),
                b(110.0, 0.12 + d, 0.70),
            ],
            |t| thick - 0.6 * t,
        );
    }
    for k in 0..4 {
        let k = k as f32;
        c.rod(
            SOFT,
            NERVE,
            &[
                neck.at(0.82 + 0.04 * k) + Vec3::X * 3.0,
                b(114.0 + k, 0.24, 0.40),
                b(108.0 + 1.5 * k, 0.20, 0.68),
            ],
            |t| 1.1 - 0.35 * t,
        );
    }
    gizzard
}

fn out(side: f32) -> Vec3 {
    Vec3::X * side
}

/// Shut wing: arm back, forearm forward again, hand back along it.
fn folded(
    c: &mut Clay,
    b: &impl Fn(f32, f32, f32) -> Vec3,
    side: f32,
    [shoulder, elbow, wrist]: [Vec3; 3],
) {
    let hand = b(140.0, -0.34, 0.90 * side);
    c.bone(shoulder, elbow, 4.6);
    c.bone(elbow, wrist, 3.0);
    c.bone(
        b(180.0, -0.02, 0.82 * side),
        b(97.0, -0.26, 0.90 * side),
        4.0,
    );
    c.bone(wrist, hand, 3.6);
    c.bone(
        b(98.0, -0.28, 0.88 * side),
        b(138.0, -0.42, 0.88 * side),
        2.2,
    );
    c.bone(hand, b(162.0, -0.40, 0.88 * side), 2.8);
    c.bone(
        b(162.0, -0.40, 0.88 * side),
        b(180.0, -0.42, 0.86 * side),
        1.9,
    );
    c.bone(wrist, b(110.0, -0.10, 0.93 * side), 1.9);
    for (from, bulge, to, thick, colour) in [
        (shoulder, b(136.0, 0.28, 0.84 * side), elbow, 7.4, RED),
        (
            b(106.0, 0.10, 0.70 * side),
            b(136.0, 0.08, 0.84 * side),
            elbow,
            6.0,
            DEEP,
        ),
        (elbow, b(148.0, 0.10, 0.90 * side), wrist, 5.8, RED),
        (
            elbow,
            b(152.0, -0.10, 0.90 * side),
            b(98.0, -0.26, 0.92 * side),
            5.2,
            DEEP,
        ),
        (
            b(98.0, -0.24, 0.94 * side),
            b(116.0, -0.32, 0.94 * side),
            hand,
            3.2,
            RED,
        ),
    ] {
        c.meat(colour, &[from, bulge, to], thick);
    }
}

/// Open wing: bones, the muscles of arm and forearm, sinews to the hand,
/// vessels and nerves, and the band that holds the skin before the elbow.
fn spread(c: &mut Clay, [shoulder, elbow, wrist, tip]: [Vec3; 4]) {
    // Ahead and up in the wing.
    let (ahead, up) = (Vec3::Z, Vec3::Y);
    c.bone(shoulder, elbow, 5.2);
    let bow = elbow.lerp(wrist, 0.5) - ahead * 7.0;
    let ulna = [elbow - ahead * 4.0, bow, wrist - ahead * 2.5];
    c.rod(BONE, IVORY, &ulna, |t| {
        4.0 * (0.80 + 0.4 * (2.0 * t - 1.0).powi(4))
    });
    c.bone(elbow + ahead * 4.0, wrist + ahead * 2.5, 2.7);
    // Knobs of the ulna where the quills of the arm are tied.
    for i in 1..16 {
        let t = i as f32 / 16.0;
        let mid = ulna[0].lerp(ulna[2], t);
        let at = mid - ahead * (4.0 * t * (1.0 - t) * 3.7 + 3.6);
        c.egg(BONE, IVORY, at, [Vec3::X * 1.3, up * 1.0, ahead * 1.2], 0.0);
    }
    let hand = |t: f32, z: f32| wrist.lerp(tip, t) + ahead * z;
    c.bone(hand(0.0, 1.0), hand(0.56, 2.0), 3.9);
    let slim = [hand(0.05, -2.0), hand(0.3, -7.0), hand(0.56, -2.5)];
    c.rod(BONE, IVORY, &slim, |_| 2.2);
    c.bone(hand(0.57, 1.0), hand(0.82, 0.0), 3.3);
    c.bone(hand(0.83, 0.0), hand(1.0, -1.0), 2.0);
    c.bone(hand(0.05, 4.0), hand(0.24, 13.0), 2.0);
    let on = |a: Vec3, z: Vec3, t: f32, f: f32, u: f32| a.lerp(z, t) + ahead * f + up * u;
    let arm = |t: f32, f: f32, u: f32| on(shoulder, elbow, t, f, u);
    let fore = |t: f32, f: f32, u: f32| on(elbow, wrist, t, f, u);
    // Benders in front of the arm, stretchers behind it, on both faces.
    for (way, thick, colour) in [
        (
            [
                arm(0.0, 6.0, -3.0),
                arm(0.5, 10.0, -3.0),
                fore(0.16, 3.0, -2.0),
            ],
            9.5,
            RED,
        ),
        (
            [arm(0.0, 7.0, 5.0), arm(0.45, 8.0, 5.0), arm(0.86, 3.0, 2.0)],
            8.0,
            DEEP,
        ),
        (
            [
                arm(-0.03, -6.0, -2.0),
                arm(0.5, -10.0, -4.0),
                fore(-0.02, -8.0, 0.0),
            ],
            10.0,
            DEEP,
        ),
        (
            [
                arm(0.02, -7.0, 5.0),
                arm(0.55, -11.0, 5.0),
                fore(0.0, -8.0, 3.0),
            ],
            9.0,
            RED,
        ),
        (
            [
                fore(-0.05, 7.0, 0.0),
                fore(0.26, 10.0, 0.0),
                fore(0.72, 5.0, 0.0),
            ],
            8.4,
            RED,
        ),
        (
            [
                fore(-0.03, 2.0, -4.0),
                fore(0.28, 2.5, -7.0),
                fore(0.70, 1.0, -4.0),
            ],
            8.0,
            RED * 1.08,
        ),
        (
            [
                fore(-0.03, -5.0, -4.0),
                fore(0.30, -7.0, -6.0),
                fore(0.74, -4.0, -4.0),
            ],
            7.4,
            DEEP,
        ),
        (
            [
                fore(-0.03, 3.0, 5.0),
                fore(0.30, 3.0, 7.0),
                fore(0.74, 1.0, 4.0),
            ],
            7.4,
            DEEP,
        ),
        (
            [hand(0.02, 5.0), hand(0.20, 6.0) - up * 3.0, hand(0.52, 4.0)],
            3.8,
            RED,
        ),
        (
            [
                hand(0.08, -3.0) - up * 2.0,
                hand(0.28, -3.0) - up * 3.5,
                hand(0.55, -1.0),
            ],
            3.6,
            DEEP,
        ),
    ] {
        c.meat(colour, &way, thick);
    }
    for (f, u, end) in [
        (4.5f32, 0.0f32, 0.10f32),
        (1.0, -4.0, 0.55),
        (-3.6, -4.0, 0.80),
        (1.0, 4.0, 0.80),
    ] {
        let way = [
            fore(0.62, f, u),
            fore(0.98, f, u),
            hand(end, f * 0.6) + up * u * 0.6,
        ];
        c.rod(BONE, SINEW, &way, |_| 0.95);
    }
    // The band from shoulder to wrist, and the small muscle that pulls it.
    let mid = shoulder.lerp(wrist, 0.5) + ahead * 5.0;
    c.rod(
        BONE,
        SINEW,
        &[shoulder + ahead * 12.0, mid, wrist + ahead * 5.0],
        |_| 1.0,
    );
    let pull = [
        shoulder + ahead * 5.0 + up * 5.0,
        shoulder.lerp(mid, 0.14) + ahead * 11.0,
        shoulder.lerp(mid, 0.42) + ahead * 6.0,
    ];
    c.meat(RED, &pull, 5.0);
    for (z, u, colour, thick) in [
        (-1.0f32, -6.6f32, ARTERY, 1.3f32),
        (-4.0, -7.0, VEIN, 1.6),
        (2.0, -7.0, NERVE, 0.9),
    ] {
        let way = [
            arm(0.0, z, u - 3.0),
            arm(0.5, z - 1.5, u - 6.0),
            fore(0.0, z + 1.0, u - 2.0),
            fore(0.5, z - 1.0, u - 3.0),
            fore(0.97, z, u * 0.6),
            hand(0.5, z * 0.8) + up * u * 0.6,
            hand(0.8, z * 0.4) + up * u * 0.4,
        ];
        c.rod(SOFT, colour, &way, |t| thick * (1.0 - 0.7 * t));
    }
}
