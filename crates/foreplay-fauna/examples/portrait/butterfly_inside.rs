//! The butterfly with its left side opened: its muscles, or what lies behind
//! them.
//!
//! Built like the bee: a shell for a skeleton, a chest full of muscle that
//! moves the wings by bending it, one long heart under the back, silvery air
//! pipes. Its own are the pump in the head that draws nectar up the drinking
//! tube, the crop on a stalk beside the gut, six kidney tubes instead of a
//! hundred, and the store of fat it travels on. Placed after general anatomy
//! of butterflies, not after a dissection.
//! Millimetres. It looks along +z, its left is +x; heights are its own, `drop`
//! puts them where the portrait stands it.

use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::smooth;
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::honey_bee::level;
use std::f32::consts::{PI, TAU};

const FLESH: Vec3 = vec3(0.47, 0.115, 0.070);
const AIR: Vec3 = vec3(0.66, 0.70, 0.72);
const BLOOD: Vec3 = vec3(0.44, 0.50, 0.24);
const FAT: Vec3 = vec3(0.76, 0.56, 0.22);

/// Its outline from tail to brow, measured on the body it is cut from.
const TOP: &[[f32; 2]] = &[
    [-15.0, 4.7],
    [-12.0, 6.67],
    [-9.0, 8.68],
    [-6.0, 9.56],
    [-3.0, 10.45],
    [0.0, 10.52],
    [1.0, 11.29],
    [2.0, 12.04],
    [4.0, 12.36],
    [9.0, 12.21],
    [10.0, 12.02],
    [11.0, 11.37],
    [12.0, 11.57],
    [13.0, 11.57],
    [14.0, 11.06],
    [15.0, 9.5],
];
const LOW: &[[f32; 2]] = &[
    [-15.0, 3.6],
    [-14.0, 3.37],
    [-9.0, 4.65],
    [-6.0, 5.41],
    [-3.0, 6.13],
    [0.0, 6.9],
    [1.0, 7.17],
    [3.0, 6.68],
    [5.0, 6.75],
    [9.0, 7.10],
    [10.0, 7.33],
    [11.0, 7.98],
    [13.0, 7.6],
    [15.0, 7.0],
];
const SIDE: &[[f32; 2]] = &[
    [-15.0, 0.51],
    [-12.0, 1.19],
    [-9.0, 1.72],
    [-7.0, 1.86],
    [-2.0, 2.0],
    [1.0, 1.65],
    [2.0, 2.36],
    [4.0, 2.7],
    [9.0, 2.43],
    [10.0, 2.22],
    [11.0, 1.59],
    [13.0, 2.26],
    [15.0, 1.24],
];
/// Where the rings of the hind body end.
const RINGS: [f32; 9] = [0.9, -1.2, -3.2, -5.2, -7.2, -9.1, -10.9, -12.6, -14.4];

/// How far a place lies in the opening. The left legs keep their floor.
pub fn gone(p: Vec3) -> f32 {
    let floor = 7.75 + 1.3 * smooth(10.2, 11.2, p.z)
        - 9.0 * smooth(1.6, 0.4, p.z)
        - 9.0 * smooth(11.4, 12.4, p.z);
    // The rolled drinking tube stays whole.
    let floor = floor + 8.9 * smooth(14.2, 14.7, p.z);
    (p.x - 0.03).min((p.y - floor) * 0.6)
}

/// `up` and `left` from its middle to its shell, both from -1 to 1.
fn spot(z: f32, up: f32, left: f32) -> Vec3 {
    let (top, low) = (level(TOP, z), level(LOW, z));
    vec3(
        level(SIDE, z) * left,
        (top + low) * 0.5 + (top - low) * 0.5 * up,
        z,
    )
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

pub fn build(tris: &mut Vec<Tri>, deep: bool, drop: Vec3) {
    let from = tris.len();
    let mut c = Clay { tris, mm: 1.0 };
    chest(&mut c, deep);
    head(&mut c, deep);
    belly(&mut c, deep);
    if deep {
        gut(&mut c);
        heart(&mut c);
        air(&mut c);
    }
    for t in &mut tris[from..] {
        for v in &mut t.c {
            v.p += drop;
        }
    }
}

/// A muscle that grows straight from the shell, broad at both ends.
fn slab(c: &mut Clay, colour: Vec3, [a, b, z]: [Vec3; 3], thick: f32) {
    let way: Vec<Vec3> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let q = 1.0 - t;
            let m = b * 2.0 - (a + z) * 0.5;
            a * q * q + m * 2.0 * q * t + z * t * t
        })
        .collect();
    c.rod(MEAT, colour, &way, |t| {
        thick * (0.66 + 0.34 * (t * PI).sin().max(0.0).sqrt())
    });
}

fn chest(c: &mut Clay, deep: bool) {
    // To the shell along the body, at one height.
    let end = |y: f32, way: f32| {
        let mut z = 5.5;
        while (1.0..10.7).contains(&z) && y < level(TOP, z) - 0.22 && y > level(LOW, z) + 0.2 {
            z += 0.05 * way;
        }
        z
    };
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        for i in 0..8 {
            for j in 0..2 {
                let (k, j) = (i as f32, j as f32);
                let (y, x) = (11.98 - 0.56 * k, (0.33 + 0.62 * j) * s);
                let (a, b) = (end(y - 0.1, 1.0), end(y - 0.1, -1.0));
                slab(
                    c,
                    FLESH * (0.92 + 0.12 * ((k + j) * 0.618).fract()),
                    [
                        vec3(x * 0.9, y - 0.12, a),
                        vec3(x, y + 0.03, (a + b) * 0.5),
                        vec3(x * 0.9, y - 0.12, b),
                    ],
                    0.34,
                );
            }
        }
        for i in 0..8 {
            let k = i as f32;
            let z = 2.55 + 0.92 * k;
            slab(
                c,
                FLESH * vec3(1.10, 0.92, 0.92) * (0.95 + 0.07 * (k % 2.0)),
                [
                    spot(z, 0.86, 0.52 * s),
                    spot(z + 0.05, 0.0, 0.76 * s),
                    spot(z + 0.1, -0.64, 0.60 * s),
                ],
                0.47,
            );
        }
        // Small ones steer at the root of each wing.
        for z in [3.6f32, 4.4, 6.4, 7.2] {
            c.meat(
                FLESH * 1.25,
                &[
                    spot(z, 0.55, 0.84 * s),
                    spot(z + 0.15, 0.2, 0.97 * s),
                    spot(z + 0.05, -0.30, 0.94 * s),
                ],
                0.17,
            );
        }
    }
    for s in [-1.0f32, 1.0] {
        for z in [2.6f32, 5.9, 8.6] {
            for k in -1..=1 {
                let k = k as f32;
                c.meat(
                    FLESH * 1.12,
                    &[
                        vec3(0.62 * s, 8.05, z + 0.42 * k),
                        vec3(0.80 * s, 7.6, z + 0.28 * k),
                        vec3(1.0 * s, 7.05, z + 0.10 * k),
                    ],
                    0.20,
                );
            }
        }
    }
}

/// Bands that draw the rings of the hind body into each other.
fn belly(c: &mut Clay, deep: bool) {
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        for (k, ends) in RINGS.windows(2).enumerate() {
            let [a, b] = [ends[0] - 0.05, ends[1] + 0.05];
            let size = level(SIDE, (a + b) * 0.5);
            for i in 0..20 {
                let t = PI * (0.02 + 0.96 * i as f32 / 19.0);
                let at = |z: f32| spot(z, t.cos() * 0.90, t.sin() * 0.90 * s);
                c.meat(
                    FLESH * (1.0 + 0.10 * ((i + k) % 2) as f32),
                    &[at(a), at((a + b) * 0.5), at(b)],
                    0.105 * size,
                );
            }
        }
    }
}

fn head(c: &mut Clay, deep: bool) {
    let mid = vec3(0.0, 9.55, 13.2);
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        // They widen the pump that sucks, and turn feelers and lips.
        for k in 0..6 {
            let a = k as f32 / 5.0;
            c.meat(
                FLESH * (1.0 + 0.1 * (k % 2) as f32),
                &[
                    mid + vec3(0.62 * s, 1.35 - 0.35 * a, 0.9 - 1.6 * a),
                    mid + vec3(0.52 * s, 0.3 - 0.1 * a, 1.05 - 0.9 * a),
                    mid + vec3(0.30 * s, -0.70, 1.15 - 0.75 * a),
                ],
                0.20,
            );
        }
        for k in 0..4 {
            let a = k as f32 / 4.0 * TAU;
            c.meat(
                FLESH * 1.2,
                &[
                    mid + vec3((0.75 + 0.15 * a.cos()) * s, 0.4, -0.7 + 0.3 * a.sin()),
                    mid + vec3((0.55 + 0.12 * a.cos()) * s, 1.0, 0.0 + 0.2 * a.sin()),
                    mid + vec3((0.42 + 0.05 * a.cos()) * s, 1.6, 0.62 + 0.06 * a.sin()),
                ],
                0.11,
            );
        }
    }
    if !deep {
        return;
    }
    let brain = vec3(0.70, 0.52, 0.40);
    c.egg(
        SOFT,
        brain,
        mid + vec3(0.0, 0.62, -0.15),
        axes(0.85, 0.52, 0.52),
        0.05,
    );
    c.egg(
        SOFT,
        brain * 0.96,
        mid + vec3(0.0, -0.62, -0.55),
        axes(0.45, 0.33, 0.45),
        0.05,
    );
    for s in [-1.0f32, 1.0] {
        for z in [0.22f32, 0.60] {
            c.egg(
                SOFT,
                vec3(0.62, 0.40, 0.34),
                mid + vec3(z * s, 1.10, -0.25),
                axes(0.19, 0.20, 0.27),
                0.05,
            );
        }
        for i in 0..36 {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 36.0;
            let a = i as f32 * 2.4;
            let r = (1.0 - y * y).sqrt();
            let d = vec3(a.cos() * r, y, a.sin() * r) * 0.215;
            let p = mid + vec3(0.32 * s, 0.32, 0.42) + d;
            c.egg(
                SOFT,
                vec3(0.72, 0.50, 0.30),
                p,
                axes(0.062, 0.062, 0.062),
                0.0,
            );
        }
        for (x, r, tint) in [
            (1.02f32, 0.50f32, 0.96f32),
            (1.28, 0.72, 1.10),
            (1.52, 0.94, 0.84),
        ] {
            c.egg(
                SOFT,
                vec3(0.70, 0.48, 0.36) * tint,
                mid + vec3(x * s, 0.35, -0.1),
                axes(0.10, r, r * 0.86),
                0.03,
            );
        }
        c.rod(
            SOFT,
            NERVE,
            &[
                mid + vec3(0.32 * s, 0.45, 0.50),
                mid + vec3(0.38 * s, 1.10, 0.62),
                mid + vec3(0.42 * s, 1.75, 0.70),
            ],
            |_| 0.075,
        );
        for z in [0.09f32, -0.09] {
            c.rod(
                SOFT,
                NERVE,
                &[
                    mid + vec3(0.24 * s, 0.35, -0.35 + z),
                    mid + vec3(0.34 * s, -0.15, -0.45 + z),
                    mid + vec3(0.22 * s, -0.55, -0.50 + z),
                ],
                |_| 0.07,
            );
        }
    }
    // The pump, wide in its middle, over the root of the drinking tube.
    c.rod(
        SOFT,
        vec3(0.62, 0.30, 0.20),
        &[
            mid + vec3(0.0, -1.45, 1.55),
            mid + vec3(0.0, -0.95, 1.20),
            mid + vec3(0.0, -0.50, 0.75),
            mid + vec3(0.0, -0.18, 0.05),
        ],
        |t| 0.13 + 0.40 * smooth(0.0, 0.45, t) * smooth(1.0, 0.62, t),
    );
}

#[allow(clippy::too_many_lines)]
fn gut(c: &mut Clay) {
    let wall = vec3(0.60, 0.33, 0.20);
    c.rod(
        SOFT,
        wall,
        &[
            vec3(0.0, 9.37, 13.25),
            vec3(0.0, 9.35, 12.2),
            vec3(0.0, 9.2, 11.0),
            vec3(0.0, 8.35, 9.4),
            vec3(0.0, 8.0, 6.0),
            vec3(0.0, 8.1, 3.0),
            vec3(0.0, 8.7, 0.9),
            spot(-1.0, 0.0, 0.05),
            spot(-2.6, 0.0, 0.05),
        ],
        |_| 0.13,
    );
    // The crop hangs beside it on a stalk of its own, full of nectar.
    c.rod(
        SOFT,
        wall,
        &[
            spot(-0.6, 0.0, 0.05),
            spot(-1.0, 0.18, 0.25),
            spot(-1.5, 0.30, 0.38),
        ],
        |_| 0.13,
    );
    c.egg(
        SOFT,
        vec3(0.72, 0.39, 0.070),
        spot(-2.45, 0.28, 0.42),
        axes(0.92, 0.95, 1.30),
        0.04,
    );
    // The stomach: ringed, thick in front.
    let stomach: Vec<Vec3> = (0..=12)
        .map(|i| {
            let t = i as f32 / 12.0;
            let z = -2.6 - 5.2 * t;
            spot(
                z,
                -0.16 - 0.10 * (t * 5.0).sin(),
                0.22 + 0.18 * (t * 6.0).sin(),
            )
        })
        .collect();
    c.rod(SOFT, vec3(0.53, 0.27, 0.115), &stomach, |t| {
        0.98 * (1.0 - (2.0 * t - 1.0).abs().powi(8)).max(0.03).sqrt()
            * (1.0 - 0.40 * t)
            * (1.0 + 0.05 * (t * TAU * 15.0).cos())
    });
    let end = stomach[12];
    // Six kidney tubes in all: they run forward and turn back.
    for i in 0..6 {
        let k = i as f32;
        let side = if i % 2 == 0 { 0.62 } else { -0.55 };
        let line: Vec<Vec3> = (0..=26)
            .map(|j| {
                let t = j as f32 / 26.0;
                let z = end.z + (3.6 + 0.5 * k) * (t * PI * 0.80).sin() * 1.2 - 3.0 * t * t;
                let q = spot(
                    z,
                    -0.62 + 0.27 * (k * 0.5).floor() + 0.42 * t + 0.10 * (t * 34.0 + k).sin(),
                    side + 0.10 * (t * 29.0 + k * 2.0).cos(),
                );
                end.lerp(q, smooth(0.0, 0.12, t))
            })
            .collect();
        c.rod(SOFT, vec3(0.74, 0.62, 0.28), &line, |_| 0.062);
    }
    // The thin gut in a loop, then the last sack.
    c.rod(
        SOFT,
        wall,
        &[
            end,
            spot(-8.6, -0.35, 0.30),
            spot(-9.5, 0.15, 0.40),
            spot(-8.9, 0.50, 0.20),
            spot(-9.8, 0.42, 0.0),
            spot(-10.6, 0.10, 0.10),
        ],
        |t| 0.19 * (1.0 + 0.08 * (t * 60.0).sin()),
    );
    c.rod(
        SOFT,
        vec3(0.47, 0.25, 0.085),
        &[
            spot(-10.4, 0.12, 0.12),
            spot(-11.6, 0.05, 0.10),
            spot(-13.0, 0.0, 0.0),
            spot(-14.4, 0.0, 0.0),
        ],
        |t| {
            0.66 * (1.0 - (2.0 * t - 0.75).abs().min(1.0).powi(3))
                .max(0.03)
                .sqrt()
                + 0.06
        },
    );
    // Fat for the long way, packed round everything.
    for i in 0..230 {
        let t = i as f32 / 229.0;
        let luck = |k: f32| ((i as f32 + 1.0) * k).fract();
        let z = 0.0 - 12.6 * t;
        let floor = i % 3 == 0;
        let up = if floor {
            -0.76 + 0.12 * luck(0.755)
        } else {
            0.70 - 0.22 * luck(0.569)
        };
        let left = -0.60 + if floor { 0.95 } else { 0.72 } * luck(0.618);
        let size = 0.62 + 0.38 * level(SIDE, z) / 2.0;
        c.egg(
            SOFT,
            FAT * (0.90 + 0.22 * luck(0.324)),
            spot(z, up, left),
            axes(0.27 * size, 0.22 * size, 0.33 * size),
            0.14,
        );
    }
}

fn heart(c: &mut Clay) {
    let line: Vec<Vec3> = (0..=14)
        .map(|i| spot(-13.4 + 13.6 * i as f32 / 14.0, 0.875, 0.0))
        .collect();
    c.rod(SOFT, BLOOD, &line, |t| {
        0.15 + 0.10 * (t * PI * 7.0).sin().abs().sqrt()
    });
    // Between the muscles it climbs, bends and runs on to the brain.
    c.rod(
        SOFT,
        BLOOD,
        &[
            spot(0.2, 0.875, 0.0),
            vec3(0.0, 9.4, 1.3),
            vec3(0.0, 9.6, 2.4),
            vec3(0.0, 11.3, 4.2),
            vec3(0.0, 11.45, 5.6),
            vec3(0.0, 9.9, 8.2),
            vec3(0.0, 9.7, 11.0),
            vec3(0.0, 9.75, 12.7),
        ],
        |_| 0.125,
    );
    for x in [0.10f32, -0.10] {
        let mut line = vec![
            vec3(x, 8.93, 12.6),
            vec3(x, 8.45, 11.0),
            vec3(x, 7.62, 9.4),
            vec3(x, 7.25, 6.6),
            vec3(x, 7.25, 3.6),
            vec3(x, 7.62, 1.0),
        ];
        line.extend((0..=8).map(|i| spot(-0.6 - 1.3 * i as f32, -0.84, 0.0) + Vec3::X * x));
        c.rod(SOFT, NERVE, &line, |_| 0.085);
    }
    let mut knots = vec![
        (vec3(0.0, 7.60, 9.2), 0.42f32),
        (vec3(0.0, 7.27, 5.4), 0.62),
    ];
    knots.extend([-2.2f32, -4.6, -7.0, -10.2].map(|z| (spot(z, -0.84, 0.0), 0.25)));
    for (p, r) in knots {
        c.egg(
            SOFT,
            NERVE * 0.96,
            p,
            axes(r * 0.85, r * 0.60, r * 1.25),
            0.04,
        );
        for s in [-1.0f32, 1.0] {
            for k in -1..=1 {
                let k = k as f32;
                c.rod(
                    SOFT,
                    NERVE,
                    &[
                        p + vec3(r * 0.6 * s, 0.0, r * 0.8 * k),
                        p + vec3((r * 0.8 + 0.35) * s, 0.06, r * 1.5 * k),
                        p + vec3((r + 0.85) * s, 0.35, r * 2.2 * k),
                    ],
                    |t| 0.065 * (1.0 - 0.6 * t),
                );
            }
        }
    }
}

/// Silvery pipes: one along the far side, a branch to every ring.
fn air(c: &mut Clay) {
    let line: Vec<Vec3> = (0..=24)
        .map(|i| {
            let z = -13.0 + 24.0 * i as f32 / 24.0;
            spot(z, -0.25 - 0.25 * smooth(0.0, 2.0, z), -0.55)
        })
        .collect();
    c.rod(SOFT, AIR, &line, |t| 0.17 + 0.03 * (t * 260.0).sin());
    for (k, z) in RINGS[..7].iter().enumerate() {
        let z = z - 0.7;
        for (up, left) in [(0.45f32, 0.10f32), (-0.65, 0.12)] {
            let twist = (k as f32 * 2.0).sin() * 0.3;
            c.rod(
                SOFT,
                AIR,
                &[
                    spot(z, -0.25, -0.55),
                    spot(z - 0.3, up * 0.7, -0.40),
                    spot(z - 0.6 + twist, up, left),
                ],
                |t| 0.085 * (1.0 - 0.7 * t),
            );
        }
        c.rod(
            BONE,
            AIR,
            &[
                spot(z, -0.25, -0.55),
                spot(z, -0.2, -0.75),
                spot(z, -0.18, -0.95),
            ],
            |_| 0.10,
        );
    }
    for k in 0..8 {
        let z = 2.4 + 1.0 * k as f32;
        c.rod(
            SOFT,
            AIR,
            &[
                spot(z, -0.55, -0.30),
                vec3(-0.02, 9.0, z + 0.2),
                vec3(0.02, 10.9 + 0.5 * (k as f32 * 1.7).sin(), z + 0.1),
            ],
            |t| 0.095 * (1.0 - 0.75 * t),
        );
    }
}
