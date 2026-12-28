//! The same flamingo without its coat: skeleton, muscles, organs, vessels and
//! nerves.
//!
//! Nineteen vertebrae in the neck, each longer than it is wide; the thigh lies
//! inside the body with its knee under the feathers, and what bends back
//! halfway down is the ankle. Two very long blind guts, a strong gizzard.
//! Places are dots of the photograph the outline came from.

use crate::flamingo::{Leg, at};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SINEW, SOFT};
use crate::trace::Tri;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

pub const ARTERY: Vec3 = vec3(0.46, 0.020, 0.018);
pub const VEIN: Vec3 = vec3(0.070, 0.075, 0.220);
pub const NERVE: Vec3 = vec3(0.72, 0.60, 0.24);
pub const RING: Vec3 = vec3(0.52, 0.42, 0.34);

fn b(x: f32, y: f32, side: f32) -> Vec3 {
    at(x, y) + Vec3::X * side
}

/// An even walk along a bow through points.
pub struct Bow {
    pub way: Vec<Vec3>,
}

impl Bow {
    pub fn new(points: &[Vec3]) -> Self {
        let n = points.len() as isize - 1;
        let mut fine = Vec::new();
        for k in 0..n * 24 {
            let (i, f) = (k / 24, (k % 24) as f32 / 24.0);
            let g = |j: isize| points[(i + j).clamp(0, n) as usize];
            let [p, q, r, s] = [g(-1), g(0), g(1), g(2)];
            fine.push(
                (q * 2.0
                    + (r - p) * f
                    + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
                    + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
                    * 0.5,
            );
        }
        fine.push(points[n as usize]);
        let long: f32 = fine.windows(2).map(|w| w[0].distance(w[1])).sum();
        let (mut way, mut gone, mut k) = (Vec::new(), 0.0, 0);
        for i in 0..=400 {
            let want = long * i as f32 / 400.0;
            while k + 2 < fine.len() && gone + fine[k].distance(fine[k + 1]) < want {
                gone += fine[k].distance(fine[k + 1]);
                k += 1;
            }
            let t = (want - gone) / fine[k].distance(fine[k + 1]).max(1e-4);
            way.push(fine[k].lerp(fine[k + 1], t));
        }
        Self { way }
    }
    pub fn at(&self, t: f32) -> Vec3 {
        let x = t.clamp(0.0, 1.0) * 399.99;
        self.way[x as usize].lerp(self.way[x as usize + 1], x.fract())
    }
    /// Out of the nape at `t`.
    pub fn back(&self, t: f32) -> Vec3 {
        let run = self.at(t + 0.01) - self.at(t - 0.01);
        Vec3::X.cross(run).normalize_or(Vec3::Y)
    }
    /// A line beside it: `up` towards the nape, `x` to its left.
    pub fn beside(&self, [from, to]: [f32; 2], up: f32, x: f32, n: usize) -> Vec<Vec3> {
        (0..=n)
            .map(|i| {
                let t = from + (to - from) * i as f32 / n as f32;
                self.at(t) + self.back(t) * up + Vec3::X * x
            })
            .collect()
    }
}

/// `deep` opens its left side.
pub(super) fn build(tris: &mut Vec<Tri>, legs: [Leg; 2], deep: bool) {
    let mut c = Clay { tris, mm: 1.0 };
    let axes = |x: f32, y: f32, z: f32| [Vec3::X * x, Vec3::Y * y, Vec3::Z * z];

    // Skull: a round case behind, a bar between the eyes, the bill hung on it.
    c.egg(
        BONE,
        IVORY,
        b(131.0, 66.0, 0.0),
        axes(17.0, 20.0, 21.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        b(113.0, 63.0, 0.0),
        axes(7.5, 15.0, 22.0),
        0.02,
    );
    for side in [1.0f32, -1.0] {
        let rim: Vec<Vec3> = (0..=20)
            .map(|i| {
                let a = i as f32 / 20.0 * TAU;
                b(
                    115.0 - 10.5 * a.cos(),
                    59.5 - 10.0 * a.sin(),
                    side * (13.5 + 1.5 * a.sin()),
                )
            })
            .collect();
        c.rod(BONE, IVORY, &rim, |_| 1.5);
        // Salt gland in its groove over the eye.
        c.rod(
            SOFT,
            vec3(0.50, 0.26, 0.20),
            &[
                b(105.0, 51.0, 9.0 * side),
                b(115.0, 46.0, 11.0 * side),
                b(126.0, 48.0, 11.0 * side),
            ],
            |t| 2.6 * (t * PI).sin().max(0.1).sqrt(),
        );
        // Bar of the cheek and the jaw, down to their hinge.
        c.rod(
            BONE,
            IVORY,
            &[
                b(97.0, 73.0, 8.0 * side),
                b(116.0, 78.0, 13.0 * side),
                b(134.0, 80.0, 15.0 * side),
            ],
            |_| 1.3,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(96.0, 82.0, 8.0 * side),
                b(116.0, 87.0, 12.5 * side),
                b(140.0, 85.0, 14.0 * side),
            ],
            |t| 2.6 - 0.6 * t,
        );
        // What works the pumping jaw.
        for (from, to, thick) in [
            (
                b(132.0, 58.0, 15.5 * side),
                b(117.0, 86.0, 13.5 * side),
                5.0,
            ),
            (
                b(142.0, 66.0, 14.0 * side),
                b(124.0, 87.0, 14.0 * side),
                5.0,
            ),
            (
                b(149.0, 76.0, 11.0 * side),
                b(137.0, 88.0, 12.0 * side),
                4.4,
            ),
        ] {
            c.meat(
                RED,
                &[from, from.lerp(to, 0.5) + Vec3::X * 3.0 * side, to],
                thick,
            );
        }
    }

    // Nineteen of the neck, long spools; the bow climbs inside the chest to
    // the back.
    let neck = Bow::new(&[
        b(150.0, 77.0, 0.0),
        b(163.0, 88.0, 0.0),
        b(172.0, 103.0, 0.0),
        b(176.0, 122.0, 0.0),
        b(174.0, 146.0, 0.0),
        b(163.0, 174.0, 0.0),
        b(143.0, 204.0, 0.0),
        b(125.0, 233.0, 0.0),
        b(120.0, 261.0, 0.0),
        b(131.0, 285.0, 0.0),
        b(153.0, 300.0, 0.0),
        b(182.0, 299.0, 0.0),
        b(207.0, 281.0, 0.0),
        b(223.0, 248.0, 0.0),
        b(233.0, 205.0, 0.0),
        b(246.0, 163.0, 0.0),
        b(266.0, 142.0, 0.0),
    ]);
    // The first are short; those of the middle twice as long.
    let share: Vec<f32> = (0..19)
        .map(|i| 0.45 + 0.85 * smooth(0.0, 5.0, i as f32) - 0.55 * smooth(12.0, 18.0, i as f32))
        .collect();
    let all: f32 = share.iter().sum();
    let mut joints = vec![0.0f32];
    for s in &share {
        joints.push(joints[joints.len() - 1] + s / all);
    }
    for (i, w) in joints.windows(2).enumerate() {
        let far = i as f32 / 18.0;
        let thick = 6.0 + 2.8 * far;
        let gap = (w[1] - w[0]) * 0.03;
        let (p, q) = (neck.at(w[0] + gap), neck.at(w[1] - gap));
        c.bone(p, q, thick);
        let up = neck.back((w[0] + w[1]) * 0.5);
        // Joint wings at both ends, a low crest, and ribs grown on below.
        for side in [1.0f32, -1.0] {
            c.bone(
                p + up * 2.0 + Vec3::X * 2.0 * side,
                p.lerp(q, 0.16) + (up * 2.5 + Vec3::X * side) * thick * 0.95,
                2.0 + 0.5 * far,
            );
            c.bone(
                q + up * 2.0 + Vec3::X * 2.0 * side,
                p.lerp(q, 0.90) + (up * 2.8 + Vec3::X * 0.8 * side) * thick * 0.62,
                1.8 + 0.5 * far,
            );
            c.bone(
                p.lerp(q, 0.10) + (Vec3::X * side - up * 0.6) * thick * 0.7,
                p.lerp(q, 0.55) + (Vec3::X * 0.6 * side - up * 0.8) * thick * 0.8,
                0.9,
            );
        }
        if far > 0.7 {
            c.bone(
                p.lerp(q, 0.5),
                p.lerp(q, 0.5) + up * 15.0 * smooth(0.6, 1.0, far),
                1.8,
            );
        }
    }

    // Back: grown into one rod, then the hip shield, then the tail.
    for i in 0..5 {
        let x = 267.0 + 12.0 * i as f32;
        let y = 141.5 - 0.3 * i as f32;
        c.bone(b(x, y, 0.0), b(x + 11.6, y - 0.2, 0.0), 6.4);
        c.egg(
            BONE,
            IVORY,
            b(x + 6.0, y - 3.0, 0.0),
            axes(1.4, 6.5, 7.6),
            0.0,
        );
    }
    c.egg(
        BONE,
        IVORY,
        b(368.0, 141.0, 0.0),
        axes(15.0, 8.0, 50.0),
        0.02,
    );
    for side in [1.0f32, -1.0] {
        c.egg(
            BONE,
            IVORY,
            b(372.0, 140.0, 15.0 * side),
            [
                vec3(13.0, -5.0 * side, 0.0) * 1.0,
                vec3(2.0 * side, 4.0, 0.0),
                Vec3::Z * 47.0,
            ],
            0.03,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(352.0, 158.0, 22.0 * side),
                b(392.0, 172.0, 23.0 * side),
                b(436.0, 187.0, 15.0 * side),
            ],
            |_| 1.7,
        );
    }
    for i in 0..7 {
        let x = 420.0 + 9.0 * i as f32;
        let y = 146.0 + 2.6 * i as f32;
        c.bone(b(x, y, 0.0), b(x + 8.4, y + 2.4, 0.0), 4.2 - 0.2 * i as f32);
        c.bone(b(x + 4.0, y, -9.0), b(x + 4.0, y, 9.0), 1.5);
    }
    c.egg(BONE, IVORY, b(490.0, 162.0, 0.0), axes(2.2, 8.0, 11.0), 0.0);

    // Breastbone with its keel.
    let plate = |u: f32, v: f32| {
        let (x, s) = (u * 2.0 - 1.0, 226.0 + 118.0 * v);
        let wide = 24.0 + 14.0 * smooth(0.0, 0.5, v) - 8.0 * smooth(0.8, 1.0, v);
        b(s, 229.0 + 10.0 * v - 8.0 * x * x, x * wide)
    };
    sheet(c.tris, BONE, 60, 90, |u, v| {
        corner(plate(u, v), crate::bent(plate, u, v), IVORY)
    });
    for face in [1.4f32, -1.4] {
        let keel = |u: f32, v: f32| {
            let low = 34.0 * smooth(-0.04, 0.14, v) * (1.0 - 0.92 * smooth(0.25, 1.0, v));
            b(
                220.0 + 122.0 * v - 9.0 * u * smooth(0.3, 0.0, v),
                229.0 + 10.0 * v + low * u,
                face * (1.5 - u),
            )
        };
        sheet(c.tris, BONE, 40, 90, |u, v| {
            corner(keel(u, v), Vec3::X * face.signum(), IVORY)
        });
    }

    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let near = side > 0.0;
        let shoulder = b(236.0, 166.0, 38.0 * side);
        c.bone(shoulder, b(234.0, 230.0, 14.0 * side), 6.0);
        c.rod(
            BONE,
            IVORY,
            &[
                shoulder,
                b(275.0, 146.0, 33.0 * side),
                b(322.0, 140.0, 27.0 * side),
            ],
            |t| 3.6 - 1.6 * t,
        );
        c.rod(
            BONE,
            IVORY,
            &[shoulder, b(214.0, 188.0, 26.0 * side), b(216.0, 226.0, 0.0)],
            |t| 3.0 - 0.6 * t,
        );
        for k in 0..7 {
            let x = 262.0 + 11.5 * k as f32;
            let low = 1.0 - 0.10 * (k as f32 - 3.0).max(0.0);
            c.rod(
                BONE,
                IVORY,
                &[
                    b(x, 142.0, 6.0 * side),
                    b(x + 4.0, 146.0, 32.0 * side),
                    b(x + 13.0, 172.0, 46.0 * side),
                    b(x + 17.0, 204.0, 45.0 * side),
                    b(x + 8.0, 204.0 + 24.0 * low, 34.0 * side),
                ],
                |t| 1.9 - 0.3 * (t * PI).sin(),
            );
            if k < 6 {
                // The hook each rib lays over the next.
                c.bone(
                    b(x + 14.0, 178.0, 46.5 * side),
                    b(x + 28.0, 170.0, 47.5 * side),
                    1.3,
                );
            }
        }
        // Leg. The thigh points forward, the knee never shows.
        let Leg { hip, knee, hock, sole } = legs[i];
        c.bone(hip, knee, 5.6);
        c.egg(
            BONE,
            IVORY,
            knee + vec3(2.0 * side, 0.0, 6.0),
            axes(5.0, 6.0, 4.5),
            0.0,
        );
        c.bone(knee, hock, 4.6);
        c.bone(hock, sole, 4.2);
        c.bone(
            knee + vec3(3.0 * side, -8.0, -4.0),
            knee.lerp(hock, 0.5),
            1.5,
        );
        // Nerve and vessels of the leg.
        let leg = |x: f32, y: f32| {
            [
                b(352.0, 150.0, 12.0 * side),
                hip + vec3(7.0 * side, -12.0, -10.0),
                knee + vec3(6.0 * side + x, -8.0, -13.0 + y),
                knee.lerp(hock, 0.5) + vec3(5.0 * side + x, 0.0, -7.0 + y),
                hock + vec3(4.0 * side + x, 6.0, -5.0 + y),
            ]
        };
        c.rod(SOFT, NERVE, &leg(0.0, 0.0), |t| 1.9 - 1.0 * t);
        c.rod(SOFT, ARTERY, &leg(0.8 * side, 3.4), |t| 1.7 - 0.9 * t);
        c.rod(SOFT, VEIN, &leg(0.4 * side, -3.2), |t| 2.0 - 1.0 * t);

        if near && deep {
            continue;
        }
        // Shut wing: arm back, forearm forward again, hand back along it.
        let elbow = b(338.0, 158.0, 52.0 * side);
        let wrist = b(226.0, 196.0, 54.0 * side);
        let hand = b(292.0, 222.0, 57.0 * side);
        c.bone(shoulder, elbow, 6.2);
        c.bone(elbow, wrist, 4.8);
        c.bone(elbow + Vec3::Y * 9.0, wrist + vec3(0.0, 8.0, -4.0), 3.0);
        c.bone(wrist, hand, 4.2);
        c.bone(wrist - Vec3::Y * 8.0, hand - Vec3::Y * 5.0, 2.6);
        c.bone(hand, b(330.0, 232.0, 56.0 * side), 2.8);
        // The great muscle of the downstroke fans from the keel to the arm.
        for k in 0..13 {
            let t = k as f32 / 12.0;
            let x = 222.0 + 118.0 * t;
            let low = 262.0 - 18.0 * smooth(0.25, 1.0, t);
            c.meat(
                RED * (0.92 + 0.16 * ((k * 7) % 5) as f32 / 4.0),
                &[
                    b(x, low, 3.0 * side),
                    b(x * 0.9 + 25.0, low - 18.0, 34.0 * side),
                    b(x * 0.55 + 116.0, 206.0, (52.0 - 6.0 * t) * side),
                    b(262.0 + 8.0 * t, 170.0, 47.0 * side),
                ],
                14.0 - 2.5 * t,
            );
        }
        // Back, shoulder, arm and forearm.
        for (from, bulge, to, thick, colour) in [
            (
                b(300.0, 134.0, 4.0 * side),
                b(278.0, 143.0, 38.0 * side),
                b(268.0, 164.0, 47.0 * side),
                9.0,
                DEEP,
            ),
            (
                b(262.0, 134.0, 4.0 * side),
                b(248.0, 144.0, 32.0 * side),
                b(262.0, 163.0, 47.0 * side),
                9.0,
                RED,
            ),
            (shoulder, b(290.0, 152.0, 58.0 * side), elbow, 9.5, RED),
            (
                b(244.0, 178.0, 44.0 * side),
                b(286.0, 172.0, 57.0 * side),
                elbow,
                7.5,
                DEEP,
            ),
            (elbow, b(300.0, 168.0, 60.0 * side), wrist, 8.0, RED),
            (elbow, b(290.0, 181.0, 60.0 * side), wrist, 7.0, DEEP),
            (wrist, b(256.0, 205.0, 61.0 * side), hand, 4.5, RED),
        ] {
            c.meat(colour, &[from, bulge, to], thick);
        }
        // Belly and tail.
        for k in 0..4 {
            let k = k as f32;
            c.meat(
                RED * (0.95 + 0.05 * k),
                &[
                    b(330.0 + 6.0 * k, 238.0 - 13.0 * k, (22.0 + 7.0 * k) * side),
                    b(384.0, 226.0 - 13.0 * k, (32.0 + 4.0 * k) * side),
                    b(438.0, 190.0 - 4.0 * k, 12.0 * side),
                ],
                11.0,
            );
        }
        c.meat(
            DEEP,
            &[
                b(410.0, 140.0, 9.0 * side),
                b(450.0, 146.0, 13.0 * side),
                b(488.0, 160.0, 4.0 * side),
            ],
            8.0,
        );
        c.meat(
            RED,
            &[
                b(412.0, 176.0, 20.0 * side),
                b(450.0, 178.0, 15.0 * side),
                b(488.0, 168.0, 3.0 * side),
            ],
            8.0,
        );
        // Neck: slips that each leap over three bones, along nape and throat.
        for k in 0..16 {
            let (from, to) = (joints[k], joints[(k + 4).min(19)]);
            let fat = 3.4 + 3.6 * k as f32 / 15.0;
            for (up, x, colour) in [
                (1.55f32, 0.75f32, RED),
                (0.15, 1.55, DEEP * 1.1),
                (-1.45, 0.75, DEEP),
            ] {
                let lift = 5.0 + 2.2 * k as f32 / 15.0;
                c.meat(
                    colour * (0.93 + 0.14 * ((k * 5) % 3) as f32 / 2.0),
                    &neck.beside([from, to], up * lift, x * lift * side, 6),
                    fat,
                );
            }
        }
    }

    // Drumsticks: every belly high up, only sinews reach the ankle.
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let Leg { hip, knee, hock, .. } = legs[i];
        let shank = |t: f32, x: f32, z: f32| knee.lerp(hock, t) + vec3(x * side, 0.0, z);
        if !(side > 0.0 && deep) {
            for (from, x, z, thick) in [
                (b(322.0, 140.0, 25.0 * side), 6.0, 8.0, 12.0),
                (b(350.0, 138.0, 28.0 * side), 9.0, -2.0, 13.0),
                (b(382.0, 142.0, 27.0 * side), 8.0, -12.0, 13.0),
                (b(404.0, 158.0, 24.0 * side), 3.0, -19.0, 11.0),
            ] {
                let to = knee + vec3(x * side, -6.0, z);
                c.meat(
                    RED * (0.9 + thick * 0.01),
                    &[from, from.lerp(to, 0.5) + Vec3::X * 15.0 * side, to],
                    thick,
                );
            }
        }
        c.meat(
            DEEP,
            &[hip, hip.lerp(knee, 0.5) + vec3(8.0 * side, 0.0, 6.0), knee],
            10.0,
        );
        for (x, z, thick, end, colour) in [
            (6.0, -9.0, 10.5, 0.55, RED),
            (-5.0, -8.0, 9.0, 0.50, DEEP),
            (7.0, 5.0, 8.5, 0.52, RED * 1.08),
            (-3.0, 8.0, 7.5, 0.48, DEEP * 1.1),
        ] {
            c.meat(
                colour,
                &[
                    shank(-0.01, x * 0.6, z * 0.6),
                    shank(end * 0.42, x * 1.3, z * 1.3),
                    shank(end, x * 0.5, z * 0.5),
                ],
                thick,
            );
            c.rod(
                BONE,
                SINEW,
                &[
                    shank(end * 0.92, x * 0.55, z * 0.55),
                    shank(0.8, x * 0.45, z * 0.5),
                    shank(1.0, x * 0.45, z * 0.62),
                ],
                |_| 1.25,
            );
        }
    }

    if !deep {
        return;
    }
    // The muscle of the upstroke stays along the keel; its sinew runs over the
    // shoulder like a rope over a pulley.
    for k in 0..5 {
        let t = k as f32 / 4.0;
        c.meat(
            DEEP * 1.25,
            &[
                b(322.0 - 22.0 * t, 243.0 + 3.0 * t, 5.0),
                b(280.0 - 6.0 * t, 243.0 + 9.0 * t, 11.0),
                b(238.0, 234.0, 15.0),
            ],
            8.0,
        );
    }
    c.rod(
        BONE,
        SINEW * 1.15,
        &[
            b(242.0, 235.0, 15.0),
            b(230.0, 196.0, 30.0),
            b(234.0, 163.0, 42.0),
            b(248.0, 160.0, 46.0),
        ],
        |_| 2.0,
    );
    let liver = vec3(0.125, 0.020, 0.013);
    c.egg(
        SOFT,
        vec3(0.34, 0.024, 0.022),
        b(257.0, 208.0, 12.0),
        axes(19.0, 18.0, 25.0),
        0.04,
    );
    c.egg(
        SOFT,
        vec3(0.42, 0.11, 0.075),
        b(247.0, 193.0, 16.0),
        axes(15.0, 10.0, 12.0),
        0.09,
    );
    c.egg(
        SOFT,
        liver,
        b(293.0, 218.0, 21.0),
        axes(15.0, 15.0, 30.0),
        0.05,
    );
    c.egg(
        SOFT,
        liver,
        b(296.0, 216.0, -18.0),
        axes(18.0, 18.0, 38.0),
        0.05,
    );
    c.egg(
        SOFT,
        vec3(0.62, 0.235, 0.20),
        b(290.0, 157.0, 23.0),
        axes(15.0, 13.0, 36.0),
        0.07,
    );
    c.egg(
        SOFT,
        vec3(0.62, 0.235, 0.20),
        b(290.0, 157.0, -23.0),
        axes(15.0, 13.0, 36.0),
        0.07,
    );
    // Glandular stomach, then the gizzard: two thick muscles on a sinew disc.
    c.rod(
        SOFT,
        vec3(0.60, 0.29, 0.21),
        &[
            b(284.0, 183.0, 16.0),
            b(306.0, 189.0, 21.0),
            b(326.0, 199.0, 22.0),
        ],
        |t| 6.0 + 4.0 * (t * PI).sin(),
    );
    // Audubon, Birds of America VI, pp. 176–177: a preserved female's
    // oblique gizzard measured 1 7/12 by 2 3/12 inches. Use those lengths
    // for the oval. Its tilt, depth and location in this bird are estimates.
    let tilt = bevy_math::Quat::from_rotation_x(0.24);
    let oval = |x, y, z| axes(x, y, z).map(|axis| tilt * axis);
    c.egg(
        SOFT,
        vec3(0.40, 0.070, 0.050),
        b(340.0, 209.0, 21.0),
        oval(14.0, 20.1, 28.6),
        0.03,
    );
    c.egg(
        SOFT,
        vec3(0.70, 0.62, 0.52),
        b(340.0, 209.0, 31.5),
        oval(4.6, 10.0, 14.3),
        0.03,
    );
    // Gut in loops, and the two long blind ends.
    let gut: Vec<Vec3> = (0..=130)
        .map(|k| {
            let t = k as f32 / 130.0;
            let a = t * TAU * 6.5;
            b(
                352.0 + 66.0 * t,
                197.0 - 14.0 * t + (21.0 - 9.0 * t) * a.sin(),
                10.0 + (21.0 - 9.0 * t) * a.cos(),
            )
        })
        .collect();
    let mut bow = Vec::new();
    for part in gut.chunks(26) {
        bow.push(part[0]);
    }
    for k in 0..5 {
        let end = (k * 26 + 27).min(gut.len());
        c.rod(SOFT, vec3(0.56, 0.27, 0.20), &gut[k * 26..end], |_| 5.0);
    }
    for (dy, x) in [(0.0f32, 30.0f32), (9.0, 27.0)] {
        c.rod(
            SOFT,
            vec3(0.40, 0.235, 0.135),
            &[
                b(424.0, 180.0 + dy * 0.4, 8.0),
                b(400.0, 176.0 + dy, x),
                b(372.0, 180.0 + dy, x + 4.0),
                b(356.0, 192.0 + dy, x + 3.0),
                b(366.0, 208.0 + dy, x),
            ],
            |t| 2.6 + 1.6 * t,
        );
    }
    c.rod(
        SOFT,
        vec3(0.55, 0.26, 0.19),
        &[bow[4], b(424.0, 180.0, 6.0), b(446.0, 182.0, 0.0)],
        |_| 5.0,
    );
    for k in 0..3 {
        c.egg(
            SOFT,
            vec3(0.215, 0.032, 0.024),
            b(342.0 + 25.0 * k as f32, 158.0 + 1.5 * k as f32, 14.0),
            axes(9.0, 7.0, 14.5),
            0.07,
        );
    }
    // Spleen, and a gland of the neck.
    c.egg(
        SOFT,
        vec3(0.20, 0.018, 0.028),
        b(318.0, 205.0, 15.0),
        axes(5.0, 5.0, 6.0),
        0.02,
    );

    // Down the neck: windpipe in front, gullet beside it, vessels and the long
    // nerve on its flank. The windpipe forks over the heart.
    let wind = neck.beside([0.02, 0.80], -15.5, 5.0, 26);
    let fork = b(247.0, 184.0, 6.0);
    let mut pipe = wind.clone();
    pipe.push(fork);
    let rings = |t: f32| 4.1 + 0.42 * (t * 520.0).sin().max(-0.4);
    // Drawn in parts, so that every ring shows.
    let parts = 9;
    for k in 0..parts {
        let (from, to) = (
            k * (pipe.len() - 1) / parts,
            (k + 1) * (pipe.len() - 1) / parts,
        );
        let mut line = pipe[from..=to].to_vec();
        if line.len() < 3 {
            line.insert(1, line[0].lerp(line[1], 0.5));
        }
        c.rod(SOFT, RING, &line, |t| rings(t / 9.0));
    }
    for x in [26.0f32, -24.0] {
        c.rod(
            SOFT,
            RING,
            &[fork, b(258.0, 176.0, x * 0.6), b(272.0, 165.0, x)],
            |t| 3.2 + 0.3 * (t * 70.0).sin(),
        );
    }
    let mut gullet = neck.beside([0.02, 0.84], -14.5, -3.0, 26);
    gullet.extend([b(262.0, 182.0, 9.0), b(284.0, 183.0, 16.0)]);
    c.rod(SOFT, vec3(0.52, 0.215, 0.165), &gullet, |t| {
        3.2 + 5.5 * smooth(0.60, 0.72, t) * smooth(0.90, 0.80, t)
    });
    let mut vein = neck.beside([0.03, 0.86], -9.0, 8.5, 26);
    vein.push(b(246.0, 190.0, 18.0));
    c.rod(SOFT, VEIN, &vein, |t| 1.5 + 0.9 * t);
    let mut artery = neck.beside([0.03, 0.88], -8.2, 3.5, 26);
    artery.push(b(250.0, 188.0, 12.0));
    c.rod(SOFT, ARTERY, &artery, |t| 1.1 + 0.9 * t);
    let mut nerve = neck.beside([0.03, 0.86], -6.0, 9.0, 26);
    nerve.push(b(262.0, 176.0, 17.0));
    c.rod(SOFT, NERVE, &nerve, |_| 0.85);
    // The great artery leaves the heart, bends to the right and runs back
    // under the spine.
    c.rod(
        SOFT,
        ARTERY,
        &[
            b(250.0, 196.0, 10.0),
            b(250.0, 172.0, 2.0),
            b(272.0, 152.0, 0.0),
            b(340.0, 151.0, 3.0),
            b(412.0, 154.0, 3.0),
        ],
        |t| 3.8 - 2.0 * t,
    );
    c.rod(
        SOFT,
        VEIN,
        &[
            b(256.0, 192.0, 18.0),
            b(300.0, 172.0, 10.0),
            b(350.0, 164.0, 10.0),
            b(404.0, 163.0, 8.0),
        ],
        |t| 3.8 - 1.8 * t,
    );
    // To the wing: artery, vein and the plait of nerves.
    for (dy, colour, thick) in [(0.0f32, ARTERY, 2.2f32), (5.0, VEIN, 2.4)] {
        c.rod(
            SOFT,
            colour,
            &[
                b(250.0, 188.0 + dy, 13.0),
                b(240.0, 178.0 + dy, 34.0),
                b(262.0, 170.0 + dy, 47.0),
            ],
            |t| thick - 0.8 * t,
        );
    }
    for k in 0..4 {
        let k = k as f32;
        c.rod(
            SOFT,
            NERVE,
            &[
                neck.at(0.90 + 0.025 * k) + Vec3::X * 5.0,
                b(246.0, 170.0 + 2.0 * k, 25.0),
                b(262.0 + 2.0 * k, 165.0 + 2.0 * k, 46.0),
            ],
            |t| 1.7 - 0.5 * t,
        );
    }
}
