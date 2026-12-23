// SPDX-License-Identifier: MPL-2.0
//! The main hall of Grand Central (`foreplay-polyamour::nyc_concourse`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published (Landmarks Preservation Commission LP-0080, National Historic Landmark nomination
//! 75001206 and the articles on the terminal): 275 ft long, 120 ft wide and 125 ft high under an
//! elliptical vault that springs at level 121.5 ft and rises to 160.25 ft; three round-headed
//! windows 60 ft high at each end; a floor of Tennessee marble, walls of imitation Caen stone with
//! trim of Botticino marble; ten globe chandeliers; an information booth in the middle under a ball
//! clock with four opal faces 24 in across; stairs at both ends (the east one of 1998); a blue-green
//! sky with about 2,500 gold stars.
//!
//! Five bays to each side, their piers, the heights of galleries and openings and the forms of the
//! stairs, chandeliers and grilles are read off photographs. Left out: train boards, banners, signs
//! and the lower level. Y = 0 is the floor, the long side runs along X and +Z is 42nd Street.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{frame_ring, join, lathe, plate, tube};
use crate::classical_run::{BalustradeSpec, Run, balustrade};
use crate::classical_wall::{AshlarSpec, Face, surround};
use crate::nyc_commerce::sheet;
use crate::nyc_facade::{Fill, Opening, Works, base_profile, cap_profile, cartouche, keystone};
use crate::nyc_masonry::{FT, v2, v3};
use crate::nyc_star_chart::winter_sky;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcourseSpec {
    pub length: f64,
    /// Between the piers.
    pub width: f64,
    /// Floor to the crown of the vault, and how much of it is the vault's rise.
    pub height: f64,
    pub rise: f64,
    pub bays: u32,
}

impl Default for ConcourseSpec {
    fn default() -> Self {
        Self {
            length: 275.0 * FT,
            width: 120.0 * FT,
            height: 125.0 * FT,
            rise: (160.25 - 121.5) * FT,
            bays: 5,
        }
    }
}

impl ConcourseSpec {
    /// Half width with the aisles behind the piers.
    pub fn half_deep(&self) -> f64 {
        self.width * 0.5 + 10.2 * self.height / (125.0 * FT)
    }
}

/// Colour numbers of the hall: the sky, plain plaster, the carved lunettes, Caen stone, Tennessee
/// and Botticino marble.
const SKY: f32 = 0.0;
const CREAM: f32 = 1.0;
const CARVED: f32 = 2.0;
const CAEN: f32 = 3.0;
const PINK: f32 = 4.0;
const BOTTICINO: f32 = 5.0;
/// Colour numbers of what shines: daylight behind glass, lit rooms, bulbs, opal glass.
const DAY: f32 = 0.0;
const ROOMS: f32 = 1.0;
const BULB: f32 = 2.0;
const OPAL: f32 = 3.0;
/// Passages behind open doors, lit but not seen into.
const PASSAGE: f32 = 5.0;

const WALL: Stuff = Stuff::Travertine;
const TRIM: Stuff = Stuff::Marble;
const LAMP: Stuff = Stuff::StainedGlass;

fn ball(c: DVec3, r: f64, n: usize) -> PieceMesh {
    let p: Vec<DVec2> = (0..=n)
        .map(|i| {
            let a = PI * (i as f64 / n as f64 - 0.5);
            v2((r * a.cos()).max(0.0), r * a.sin())
        })
        .collect();
    lathe(&p, c, n * 2)
}
/// Star of eight points, four long and four short, on the surface `at`; seen from both sides.
fn rays(at: &dyn Fn(DVec2) -> DVec3, r: f64) -> PieceMesh {
    let rim: Vec<DVec3> = (0..16)
        .map(|i| {
            let l = r * [1.0, 0.30, 0.68, 0.30][i % 4];
            at(DVec2::from_angle(TAU * i as f64 / 16.0) * l)
        })
        .collect();
    let mid = at(DVec2::ZERO);
    let n = (rim[0] - mid).cross(rim[4] - mid).normalize_or(DVec3::Y);
    let mut m = PieceMesh::default();
    for e in [-1.0, 1.0] {
        for i in 0..16 {
            let (a, b) = (rim[i], rim[(i + 1) % 16]);
            let first = m.vertices.len() as u32;
            for p in [mid + n * e * 0.06 * r, a, b] {
                m.vertices.push(PieceVertex {
                    pos: p.as_vec3().to_array(),
                    normal: (n * e).as_vec3().to_array(),
                    uv: [0.0; 2],
                    edge: 0.0,
                });
            }
            m.indices.extend(if e > 0.0 {
                [first, first + 1, first + 2]
            } else {
                [first, first + 2, first + 1]
            });
        }
    }
    m
}
fn moved(mut p: PieceMesh, turn: DMat3, by: DVec3) -> PieceMesh {
    for v in &mut p.vertices {
        v.pos = (turn * DVec3::from(v.pos.map(f64::from)) + by)
            .as_vec3()
            .to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    p
}

/// Places a shape in another colour.
fn dyed<R>(w: &mut Works, tint: f32, f: impl FnOnce(&mut Works) -> R) -> R {
    let t = std::mem::replace(&mut w.m.tint, tint);
    let r = f(w);
    w.m.tint = t;
    r
}

/// Outline of a lunette over a bay, `t` from 0 to 1 from one foot to the other: upright sides, then
/// a half ellipse. `grow` makes it larger where it meets the vault.
fn lunette(t: f64, a: f64, stilt: f64, high: f64, grow: f64) -> DVec2 {
    let (a, s, r) = (
        a * (1.0 + 0.14 * grow),
        stilt * (1.0 + 0.25 * grow),
        (high - stilt) * (1.0 + 0.25 * grow),
    );
    let e = 0.08;
    if t < e {
        v2(-a, s * t / e)
    } else if t > 1.0 - e {
        v2(a, s * (1.0 - t) / e)
    } else {
        let b = PI * (1.0 - (t - e) / (1.0 - 2.0 * e));
        v2(a * b.cos(), s + r * b.sin())
    }
}

/// Grille of a window in a lunette: frame, uprights and level bars; and its glass.
fn lunette_window(a: f64, stilt: f64, high: f64) -> [PieceMesh; 2] {
    let o: Vec<DVec2> = (0..=48)
        .rev()
        .map(|i| lunette(f64::from(i) / 48.0, a, stilt, high, 0.0))
        .collect();
    let f = a * 0.035;
    let mut iron = frame_ring(&o, f, -f, 0.0, f * 0.2);
    let top = |x: f64| stilt + (high - stilt) * (1.0 - (x / a).powi(2)).max(0.0).sqrt();
    let n = 14;
    for i in 1..n {
        let x = -a + 2.0 * a * f64::from(i) / f64::from(n);
        let b = if i % 2 == 0 { f * 0.45 } else { f * 0.2 };
        join(
            &mut iron,
            &crate::building_trim::soft_box(
                v3(x - b, 0.0, -b * 2.0),
                v3(x + b, top(x) - f * 0.5, 0.0),
                0.01,
            ),
        );
    }
    for i in 1..5 {
        let y = high * f64::from(i) / 5.0;
        let e = if y < stilt {
            a
        } else {
            a * (1.0 - ((y - stilt) / (high - stilt)).powi(2))
                .max(0.0)
                .sqrt()
        } - f * 0.5;
        join(
            &mut iron,
            &crate::building_trim::soft_box(
                v3(-e, y - f * 0.3, -f * 0.6),
                v3(e, y + f * 0.3, -0.005),
                0.01,
            ),
        );
    }
    [iron, plate(&o, -f * 1.4, -f * 1.2, 0.0)]
}

/// Scrolls of leaves in a flat field `w` by `h` on a wall, two spirals to each side of a boss.
fn scrollwork(w: f64, h: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let r = h * 0.36;
    let n = ((w * 0.5 - r) / (r * 2.1)).floor().max(1.0) as i32;
    for e in [-1.0, 1.0] {
        for j in 0..n {
            let up = if j % 2 == 0 { 1.0 } else { -1.0 };
            let c = v2(e * (r * 1.95 + r * 2.1 * f64::from(j)), 0.0);
            let path: Vec<DVec3> = (0..=36)
                .map(|i| {
                    let t = f64::from(i) / 36.0;
                    let a = -PI * 0.5 + t * 10.5;
                    let q = r * (1.0 - 0.80 * t);
                    v3(c.x - e * q * a.cos(), c.y + up * q * a.sin(), 0.04 * h)
                })
                .collect();
            join(&mut m, &tube(&path, h * 0.035, 6));
            // leaves off the outside of the stem, a flower in the middle
            for i in 0..11 {
                let t = f64::from(i) / 11.0;
                let a = -PI * 0.5 + t * 10.5;
                let q = r * (1.0 - 0.80 * t);
                let d = v2(-e * a.cos(), up * a.sin());
                let s = h * 0.085 * (1.0 - 0.5 * t);
                for k in 0..3 {
                    let p = c + d * (q + s * 0.55 * f64::from(k));
                    join(
                        &mut m,
                        &ball(
                            v3(p.x + s * 0.4 * f64::from(k), p.y, 0.035 * h),
                            s * (0.75 - 0.18 * f64::from(k)),
                            5,
                        ),
                    );
                }
            }
            join(&mut m, &ball(v3(c.x, c.y, 0.05 * h), h * 0.085, 7));
        }
    }
    let ring: Vec<DVec3> = (0..=40)
        .map(|i| {
            let a = TAU * f64::from(i) / 40.0;
            v3(a.cos() * h * 0.40, a.sin() * h * 0.40, 0.05 * h)
        })
        .collect();
    join(&mut m, &tube(&ring, h * 0.055, 8));
    join(&mut m, &ball(v3(0.0, 0.0, 0.02 * h), h * 0.24, 10));
    m
}

/// Carved relief on a lunette: branches that climb both sides to a winged wheel in the middle.
/// `at(t, s, lift)` is the surface, `t` along the arch and `s` across it.
fn branches(at: &dyn Fn(f64, f64, f64) -> DVec3, size: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let lift = size * 0.02;
    for e in [-1.0, 1.0] {
        let t = |k: f64| 0.5 + e * (0.40 - 0.31 * k);
        let stem = |k: f64| at(t(k), 0.45 + 0.16 * (k * 9.0).sin(), lift);
        join(
            &mut m,
            &tube(
                &(0..=30)
                    .map(|i| stem(f64::from(i) / 30.0))
                    .collect::<Vec<_>>(),
                size * 0.012,
                6,
            ),
        );
        for i in 0..22 {
            let k = (f64::from(i) + 0.5) / 22.0;
            let s = 0.45 + 0.16 * (k * 9.0).sin();
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            for j in 1..=5 {
                let q = f64::from(j) / 5.0;
                let p = at(
                    t(k) - e * 0.030 * q,
                    (s + side * 0.27 * q).clamp(0.05, 0.95),
                    lift,
                );
                join(
                    &mut m,
                    &ball(
                        p,
                        size * 0.030 * (1.0 - 0.75 * (2.0 * q - 0.7).powi(2)).max(0.15),
                        5,
                    ),
                );
            }
        }
        // wing of the wheel
        for i in 0..6 {
            let a = f64::from(i) / 5.0;
            let path: Vec<DVec3> = (0..=6)
                .map(|j| {
                    let q = f64::from(j) / 6.0;
                    at(
                        0.5 + e * (0.022 + 0.070 * q * (1.0 - 0.45 * a)),
                        0.55 + (0.30 - 0.42 * a) * q,
                        lift,
                    )
                })
                .collect();
            join(&mut m, &tube(&path, size * 0.016, 6));
        }
    }
    let wheel: Vec<DVec3> = (0..=28)
        .map(|i| {
            let a = TAU * f64::from(i) / 28.0;
            at(0.5 + 0.022 * a.cos(), 0.55 + 0.20 * a.sin(), lift)
        })
        .collect();
    join(&mut m, &tube(&wheel, size * 0.017, 6));
    for i in 0..4 {
        let a = PI * f64::from(i) / 4.0;
        let p = [-1.0, 1.0].map(|k| at(0.5 + 0.022 * a.cos() * k, 0.55 + 0.20 * a.sin() * k, lift));
        join(&mut m, &tube(&p, size * 0.010, 5));
    }
    m
}

/// Numerals of the ball clock as strokes in a box one unit high.
fn digit(c: char) -> Vec<Vec<[f64; 2]>> {
    let arc = |c: [f64; 2], r: [f64; 2], a: f64, b: f64| -> Vec<[f64; 2]> {
        (0..=12)
            .map(|i| {
                let t = (a + (b - a) * f64::from(i) / 12.0).to_radians();
                [c[0] + r[0] * t.cos(), c[1] + r[1] * t.sin()]
            })
            .collect()
    };
    match c {
        '0' => vec![arc([0.3, 0.5], [0.24, 0.48], 0.0, 360.0)],
        '1' => vec![vec![[0.12, 0.80], [0.32, 1.0], [0.32, 0.0]]],
        '2' => {
            let mut a = arc([0.3, 0.72], [0.24, 0.27], 170.0, -40.0);
            a.extend([[0.05, 0.0], [0.58, 0.0]]);
            vec![a]
        }
        '3' => vec![
            arc([0.28, 0.75], [0.23, 0.24], 160.0, -90.0),
            arc([0.28, 0.26], [0.27, 0.26], 90.0, -160.0),
        ],
        '4' => vec![vec![[0.42, 0.0], [0.42, 1.0], [0.02, 0.30], [0.60, 0.30]]],
        '5' => {
            let mut a = vec![[0.52, 1.0], [0.14, 1.0], [0.10, 0.55]];
            a.extend(arc([0.28, 0.32], [0.27, 0.31], 130.0, -150.0));
            vec![a]
        }
        '6' => vec![
            arc([0.30, 0.30], [0.25, 0.29], 0.0, 360.0),
            arc([0.62, 0.36], [0.57, 0.66], 105.0, 180.0),
        ],
        '7' => vec![vec![[0.04, 1.0], [0.56, 1.0], [0.20, 0.0]]],
        '8' => vec![
            arc([0.30, 0.75], [0.20, 0.24], 0.0, 360.0),
            arc([0.30, 0.27], [0.26, 0.27], 0.0, 360.0),
        ],
        _ => vec![
            arc([0.30, 0.70], [0.25, 0.29], 0.0, 360.0),
            arc([-0.02, 0.64], [0.57, 0.66], -75.0, 0.0),
        ],
    }
}

/// Information booth with the ball clock on top, at the middle of the hall.
fn booth(w: &mut Works, at: DVec3, k: f64) {
    let b = Stuff::Bronze;
    let turn = |w: &mut Works, p: &[[f64; 2]], n: usize, s: Stuff| {
        let id = w.m.shape(
            lathe(
                &p.iter().map(|q| v2(q[0], q[1]) * k).collect::<Vec<_>>(),
                DVec3::ZERO,
                n,
            ),
            s,
        );
        w.m.stand(id, at, 0.0);
    };
    // counter of pink marble, brass grille and glass above, brass roof
    turn(
        w,
        &[
            [2.75, 0.0],
            [3.10, 0.0],
            [3.10, 0.16],
            [3.02, 0.20],
            [3.00, 0.95],
            [3.10, 1.02],
            [3.28, 1.06],
            [3.28, 1.13],
            [2.75, 1.13],
        ],
        48,
        TRIM,
    );
    turn(
        w,
        &[
            [3.00, 2.30],
            [3.16, 2.30],
            [3.20, 2.36],
            [3.20, 2.74],
            [3.30, 2.80],
            [3.36, 2.90],
            [3.36, 2.96],
            [2.4, 3.04],
            [1.0, 3.10],
            [0.0, 3.10],
            [0.0, 2.98],
            [2.95, 2.90],
            [3.00, 2.30],
        ],
        48,
        b,
    );
    for i in 0..24 {
        let a = TAU * f64::from(i) / 24.0;
        let c = at + v3(a.sin(), 0.0, a.cos()) * 3.02 * k + DVec3::Y * 1.13 * k;
        w.cube(
            c,
            v3(if i % 3 == 0 { 0.09 } else { 0.03 }, 1.18, 0.05) * k,
            a,
            0.004,
            b,
        );
    }
    // foot of the clock
    turn(
        w,
        &[
            [0.0, 3.08],
            [0.95, 3.08],
            [0.95, 3.16],
            [0.86, 3.20],
            [0.78, 3.30],
            [0.52, 3.38],
            [0.40, 3.46],
            [0.0, 3.46],
        ],
        40,
        b,
    );
    let flutes = |t: f64, v: f64| {
        let a = TAU * t;
        let r = (0.21 + 0.17 * (1.0 - v).powi(3) + 0.10 * v.powi(4))
            * (1.0 + 0.055 * (a * 18.0).sin().abs());
        v3(a.cos() * r, 3.44 + 0.46 * v, a.sin() * r) * k
    };
    let rows: Vec<Vec<DVec3>> = (0..=14)
        .map(|j| {
            (0..108)
                .map(|i| flutes(-f64::from(i) / 108.0, f64::from(j) / 14.0))
                .collect()
        })
        .collect();
    let mut stem = crate::classical::skin(&rows, true);
    join(
        &mut stem,
        &lathe(
            &[
                v2(0.0, 3.86),
                v2(0.34, 3.86),
                v2(0.36, 3.92),
                v2(0.30, 3.98),
                v2(0.0, 4.0),
            ]
            .map(|p| p * k),
            DVec3::ZERO,
            40,
        ),
    );
    let id = w.m.shape(stem, b);
    w.m.stand(id, at, 0.0);
    // ball with four flats, ridges between them, an acorn on top
    let (r, face) = (0.445, 24.0 * 0.0254 * 0.5);
    let flat = f64::sqrt(r * r - (face + 0.03) * (face + 0.03));
    let mid = 4.36;
    let shell = |u: f64, v: f64| {
        let (a, e) = (TAU * u, PI * (v - 0.5));
        let mut d = v3(a.sin() * e.cos(), e.sin(), a.cos() * e.cos());
        // the four faces cut the ball off flat
        let m = d.x.abs().max(d.z.abs());
        d *= (r * (1.0 + 0.02 * (1.0 - ((d.x.abs() - d.z.abs()) * 14.0).powi(2)).max(0.0)))
            .min(flat / m.max(1e-6));
        (d + DVec3::Y * mid) * k
    };
    let rows: Vec<Vec<DVec3>> = (0..=64)
        .map(|j| {
            (0..160)
                .map(|i| shell(f64::from(i) / 160.0, f64::from(j) / 64.0))
                .collect()
        })
        .collect();
    let id = w.m.shape(
        crate::roman_arch::outward(crate::classical::skin(&rows, true)),
        b,
    );
    w.m.stand(id, at, 0.0);
    turn(
        w,
        &[
            [0.0, 4.78],
            [0.16, 4.78],
            [0.17, 4.83],
            [0.09, 4.87],
            [0.08, 4.92],
            [0.14, 4.96],
            [0.14, 5.02],
            [0.12, 5.10],
            [0.06, 5.19],
            [0.0, 5.23],
        ],
        28,
        b,
    );
    let q = |p: &[[f64; 2]], n: usize| {
        moved(
            lathe(
                &p.iter().map(|q| v2(q[0], q[1]) * k).collect::<Vec<_>>(),
                DVec3::ZERO,
                n,
            ),
            DMat3::from_rotation_x(PI * 0.5),
            DVec3::ZERO,
        )
    };
    let dial = w.m.shape(
        q(&[[0.0, 0.0], [face, 0.0], [face, 0.008], [0.0, 0.012]], 48),
        LAMP,
    );
    let rim = w.m.shape(
        q(
            &[
                [face, -0.01],
                [face + 0.03, -0.01],
                [face + 0.03, 0.012],
                [face + 0.012, 0.024],
                [face, 0.012],
                [face, -0.01],
            ],
            48,
        ),
        b,
    );
    let mut ink = PieceMesh::default();
    let put = |ink: &mut PieceMesh, p: &[DVec2], t: f64| {
        join(
            ink,
            &tube(
                &p.iter()
                    .map(|p| v3(p.x, p.y, 0.012) * k)
                    .collect::<Vec<_>>(),
                t * k,
                5,
            ),
        )
    };
    for i in 0..60 {
        let a = TAU * f64::from(i) / 60.0;
        let d = v2(a.sin(), a.cos());
        put(
            &mut ink,
            &[
                d * (face - 0.022),
                d * (face - if i % 5 == 0 { 0.038 } else { 0.028 }),
            ],
            0.0022,
        );
    }
    for n in 1..=12 {
        let a = TAU * f64::from(n) / 12.0;
        let c = v2(a.sin(), a.cos()) * (face - 0.078);
        let text = n.to_string();
        let h = 0.066;
        let wide = 0.60 * h * text.len() as f64;
        for (j, ch) in text.chars().enumerate() {
            for l in digit(ch) {
                let p: Vec<DVec2> = l
                    .iter()
                    .map(|q| {
                        c + v2(
                            q[0] * h - wide * 0.5 + 0.60 * h * j as f64,
                            q[1] * h - h * 0.5,
                        )
                    })
                    .collect();
                put(&mut ink, &p, 0.0035);
            }
        }
    }
    for (long, t, a) in [
        (0.15, 0.007, TAU * (10.0 + 10.0 / 60.0) / 12.0),
        (0.24, 0.0055, TAU / 6.0),
    ] {
        let d = v2(a.sin(), a.cos());
        let n = v2(d.y, -d.x);
        put(&mut ink, &[d * -0.05, d * long], t);
        put(
            &mut ink,
            &[
                d * long * 0.62,
                d * long * 0.76 + n * 0.016,
                d * long * 0.90,
                d * long * 0.76 - n * 0.016,
                d * long * 0.62,
            ],
            t * 0.7,
        );
    }
    let ink = w.m.shape(ink, Stuff::Dark);
    for i in 0..4 {
        let a = PI * 0.5 * f64::from(i);
        let c = at + (v3(a.sin(), 0.0, a.cos()) * flat + DVec3::Y * mid) * k;
        dyed(w, OPAL, |w| w.m.stand(dial, c, a));
        w.m.stand(rim, c, a);
        w.m.stand(ink, c, a);
    }
    // globes round the roof
    let globe = w.m.shape(ball(DVec3::ZERO, 0.17 * k, 12), LAMP);
    for i in 0..6 {
        let a = TAU * (f64::from(i) + 0.5) / 6.0;
        dyed(w, BULB, |w| {
            w.m.stand(globe, at + v3(a.sin() * 2.9, 3.20, a.cos() * 2.9) * k, 0.0)
        });
    }
}

/// Handrail with balusters down a flight, from `a` to `b` at the level of the steps.
fn raked(w: &mut Works, a: DVec3, b: DVec3, k: f64) {
    let d = b - a;
    let plan = v3(d.x, 0.0, d.z);
    let (long, dir) = (plan.length(), plan.normalize());
    let yaw = dir.x.atan2(dir.z);
    let n = (long / (0.36 * k)).round();
    let bal = w.m.shape(
        lathe(
            &[
                [0.0, 0.0],
                [0.09, 0.0],
                [0.09, 0.05],
                [0.055, 0.08],
                [0.085, 0.24],
                [0.045, 0.50],
                [0.06, 0.56],
                [0.09, 0.60],
                [0.09, 0.66],
                [0.0, 0.66],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            14,
        ),
        TRIM,
    );
    for i in 0..n as usize {
        w.m.stand(
            bal,
            a + d * ((i as f64 + 0.5) / n) + DVec3::Y * 0.24 * k,
            yaw,
        );
    }
    // sloping plinth and rail
    let frame = |p: DVec3| crate::classical::Frame {
        at: p,
        out: DVec3::Y.cross(dir),
        up: DVec3::Y,
    };
    for (y, h, t) in [(-0.45, 0.72, 0.17), (0.88, 0.16, 0.20)] {
        let p = [
            v2(-t, y),
            v2(t, y),
            v2(t, y + h - 0.03),
            v2(t - 0.03, y + h),
            v2(0.03 - t, y + h),
            v2(-t, y + h - 0.03),
        ]
        .map(|p| p * k);
        // outside of a run lies on its right hand
        let f = [frame(b), frame(a)];
        w.m.once(crate::classical::run_profile(&p, &f, false), TRIM);
    }
    for p in [a, b] {
        w.cube(
            p - DVec3::Y * 0.6 * k,
            v3(0.52, 1.75, 0.52) * k,
            yaw,
            0.02,
            TRIM,
        );
        w.cube(
            p + DVec3::Y * 1.15 * k,
            v3(0.62, 0.10, 0.62) * k,
            yaw,
            0.02,
            TRIM,
        );
    }
}

/// Builds the hall alone, seen from inside; [`crate::nyc_grand_central`] puts the building round it.
pub fn concourse(s: &ConcourseSpec) -> Result<BuildingModel, String> {
    let k = s.height / (125.0 * FT);
    let check = |what, v: f64, lo: f64, hi: f64| {
        crate::classical::check_size(what, v, lo * k, hi * k).map_err(|e| e.to_string())
    };
    crate::classical::check_size("height", s.height, 12.0, 80.0).map_err(|e| e.to_string())?;
    check("width", s.width, 32.0, 42.0)?;
    check("rise", s.rise, 9.0, 14.0)?;
    check("length", s.length, 40.0, 140.0)?;
    let ends = 4.2 * k;
    let bay = (s.length - 2.0 * ends) / f64::from(s.bays.max(1));
    check("length for each bay", bay, 13.0, 18.0)?;

    let mut w = Works::new();
    w.pane = Some(LAMP);
    w.bars = Some(Stuff::Bronze);
    w.m.tint = CAEN;
    let (hl, hw) = (s.length * 0.5, s.width * 0.5);
    let spring = s.height - s.rise;
    let deep = 3.6 * k;
    let pier = 2.2 * k;
    let zo = s.half_deep();
    let soffit = 22.4 * k;
    let stone = AshlarSpec {
        thick: 0.6 * k,
        course: 0.62 * k,
        length: 1.35 * k,
        edge: 0.004,
        stuff: WALL,
    };
    let mids: Vec<f64> = (0..s.bays)
        .map(|i| bay * (f64::from(i) - f64::from(s.bays - 1) * 0.5))
        .collect();
    let lines: Vec<f64> = (0..=s.bays)
        .map(|i| bay * (f64::from(i) - f64::from(s.bays) * 0.5))
        .collect();

    // ---- floor: pink marble in big squares with darker bands on the bays ----
    let top = [-0.12 * k, 0.0];
    dyed(&mut w, PINK, |w| {
        w.slabs(v2(-hl, -zo), v2(hl, zo), top, 1.52 * k, TRIM);
        w.m.block(
            v3(-hl, -1.0 * k, -zo),
            v3(hl, -0.125 * k, zo),
            0.0,
            Stuff::Concrete,
        );
    });

    // ---- piers ----
    let plinth = base_profile(0.16 * k, 1.5 * k, 0.02 * k);
    let cap = cap_profile(0.22 * k, 0.55 * k, 0.02 * k);
    for e in [-1.0, 1.0] {
        for (i, &x) in lines.iter().enumerate() {
            let end = i == 0 || i == s.bays as usize;
            // end piers run on to the end wall
            let (x0, x1) = if !end {
                (x - pier, x + pier)
            } else if i == 0 {
                (-hl, x + pier)
            } else {
                (x - pier, hl)
            };
            let (za, zb) = (hw, hw + deep);
            let c = (x0 + x1) * 0.5;
            let half = (x1 - x0) * 0.5;
            let front = Face::Flat {
                origin: v3(c, 0.0, e * za),
                out: v3(0.0, 0.0, -e),
            };
            let back = Face::Flat {
                origin: v3(c, 0.0, e * zb),
                out: v3(0.0, 0.0, e),
            };
            for f in [&front, &back] {
                w.wall(f, [-half, half], [0.0, soffit], &[], 0.0, &stone);
            }
            for g in [-1.0, 1.0] {
                if (i == 0 && g < 0.0) || (i == s.bays as usize && g > 0.0) {
                    continue;
                }
                let f = Face::Flat {
                    origin: v3(if g > 0.0 { x1 } else { x0 }, 0.0, e * (za + zb) * 0.5),
                    out: DVec3::X * g,
                };
                let l = deep * 0.5 - stone.thick;
                w.wall(&f, [-l, l], [0.0, soffit], &[], 0.0, &stone);
            }
            let (z0, z1) = ((e * za).min(e * zb), (e * za).max(e * zb));
            let ring = |y: f64| {
                Run::new(
                    vec![v3(x0, y, z1), v3(x1, y, z1), v3(x1, y, z0), v3(x0, y, z0)],
                    true,
                )
            };
            dyed(&mut w, BOTTICINO, |w| {
                w.moulding(&ring(0.0), &plinth, 2.2 * k, TRIM);
                w.moulding(&ring(soffit - 0.55 * k), &cap, 2.2 * k, TRIM);
            });
        }
    }

    // ---- beam and cornice along the nave, with its rows of bulbs ----
    let y0 = soffit;
    let bulb = w.m.shape(ball(DVec3::ZERO, 0.085 * k, 8), LAMP);
    let socket = w.m.shape(
        moved(
            lathe(
                &[
                    [0.0, -0.10],
                    [0.15, -0.10],
                    [0.17, -0.06],
                    [0.13, -0.02],
                    [0.0, -0.02],
                ]
                .map(|p| v2(p[0], p[1]) * k),
                DVec3::ZERO,
                14,
            ),
            DMat3::from_rotation_x(PI * 0.5),
            DVec3::ZERO,
        ),
        Stuff::Gilt,
    );
    let rosette = w.m.shape(
        moved(
            lathe(
                &[
                    [0.0, 0.0],
                    [0.20, 0.0],
                    [0.17, 0.05],
                    [0.10, 0.03],
                    [0.06, 0.09],
                    [0.0, 0.10],
                ]
                .map(|p| v2(p[0], p[1]) * k),
                DVec3::ZERO,
                10,
            ),
            DMat3::from_rotation_x(PI * 0.5),
            DVec3::ZERO,
        ),
        Stuff::Plaster,
    );
    for e in [-1.0, 1.0] {
        // anticlockwise round the hall seen from below, so that the run looks inwards
        let run = |y: f64, back: f64| {
            let z = e * (hw + back);
            if e < 0.0 {
                Run::new(vec![v3(-hl, y, z), v3(hl, y, z)], false)
            } else {
                Run::new(vec![v3(hl, y, z), v3(-hl, y, z)], false)
            }
        };
        let h = spring - y0;
        dyed(&mut w, CREAM, |w| {
            let p = [
                [-3.6, 0.0],
                [0.0, 0.0],
                [0.0, 0.14],
                [0.05, 0.15],
                [0.05, 0.29],
                [0.12, 0.33],
                [0.12, 0.36],
                [-3.6, 0.36],
            ]
            .map(|p| v2(p[0] * k, p[1] * h));
            w.moulding(&run(y0, 0.0), &p, 3.0 * k, Stuff::Plaster);
            let p = [
                [-3.6, 0.36],
                [0.02, 0.36],
                [0.02, 0.58],
                [0.16, 0.62],
                [0.16, 0.645],
                [0.52, 0.66],
                [0.52, 0.80],
                [0.60, 0.84],
                [0.86, 0.93],
                [0.90, 0.95],
                [0.90, 1.0],
                [-3.6, 1.0],
            ]
            .map(|p| v2(p[0] * k, p[1] * h));
            w.moulding(&run(y0, 0.0), &p, 2.6 * k, Stuff::Plaster);
            w.light(|w| {
                w.row(
                    &run(y0 + h * 0.585, 0.0),
                    0.34 * k,
                    0.09 * k,
                    0.0,
                    v3(0.20, 0.032 * h / k, 0.14) * k,
                    0.012 * k,
                    Stuff::Plaster,
                );
                for (p, o, _) in run(y0 + h * 0.47, 0.0).spread(1.12 * k, 0.02 * k) {
                    w.m.stand(rosette, p, o.x.atan2(o.z));
                }
            });
        });
        w.light(|w| {
            for (p, o, _) in run(y0 + h * 0.73, 0.0).spread(0.72 * k, 0.60 * k) {
                w.m.stand(socket, p, o.x.atan2(o.z));
                dyed(w, BULB, |w| w.m.stand(bulb, p + o * 0.04 * k, 0.0));
            }
        });
    }

    // ---- aisles: coffered ceilings, outer walls with tall bronze grilles ----
    let relief = w.m.shape(scrollwork(6.4 * k, 1.7 * k), Stuff::Plaster);
    for e in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: v3(0.0, 0.0, e * zo),
            out: v3(0.0, 0.0, -e),
        };
        let side = |x: f64| -e * x;
        let win: Vec<Opening> = mids
            .iter()
            .map(|&x| {
                Opening::flat(side(x), 7.3 * k, 6.0 * k, 11.0 * k, Fill::Metal(12, 9, 3))
                    .back(0.35 * k)
            })
            .collect();
        w.m.tint = CAEN;
        let glass = w.m.pieces.len();
        w.wall(&f, [-hl, hl], [0.0, soffit], &win, 0.0, &stone);
        for i in glass..w.m.pieces.len() {
            if w.m.shapes[w.m.pieces[i].shape as usize].stuff == LAMP {
                w.m.pieces[i].tint = ROOMS;
            }
        }
        let frame = w.m.shape(surround(6.0 * k, 11.0 * k, 0.55 * k), TRIM);
        for &x in &mids {
            dyed(&mut w, BOTTICINO, |w| {
                w.light(|w| f.put(&mut w.m, frame, side(x), 7.3 * k, 0.0))
            });
            dyed(&mut w, CREAM, |w| {
                w.light(|w| {
                    f.put(&mut w.m, relief, side(x), 20.4 * k, 0.03 * k);
                    let (hx, hy) = (3.6 * k, 1.05 * k);
                    let o = [v2(-hx, -hy), v2(hx, -hy), v2(hx, hy), v2(-hx, hy)];
                    let id = w.m.shape(
                        frame_ring(&o, 0.14 * k, -0.01, 0.12 * k, 0.03 * k),
                        Stuff::Plaster,
                    );
                    f.put(&mut w.m, id, side(x), 20.4 * k, 0.0);
                })
            });
        }
        // beams across at the piers, sunk panels between
        dyed(&mut w, CREAM, |w| {
            let (z0, z1) = ((e * (hw + deep)).min(e * zo), (e * (hw + deep)).max(e * zo));
            for &x in &lines {
                w.m.block(
                    v3(x - pier, soffit - 0.9 * k, z0),
                    v3(x + pier, soffit - 0.005, z1),
                    0.03 * k,
                    Stuff::Plaster,
                );
            }
            w.m.block(
                v3(-hl, soffit + 0.5 * k, z0),
                v3(hl, soffit + 0.7 * k, z1),
                0.0,
                Stuff::Plaster,
            );
            let (za, zb) = ((e * hw).min(e * zo), (e * hw).max(e * zo));
            for &x in &mids {
                let (nx, nz) = (4, 4);
                let (px, pz) = (
                    (bay - 2.0 * pier) / f64::from(nx),
                    (zb - za) / f64::from(nz),
                );
                for i in 0..=nx {
                    let c = x - bay * 0.5 + pier + px * f64::from(i);
                    w.m.block(
                        v3(c - 0.24 * k, soffit - 0.02 * k, z0),
                        v3(c + 0.24 * k, soffit + 0.49 * k, z1),
                        0.05 * k,
                        Stuff::Plaster,
                    );
                }
                for j in 0..=nz {
                    let c = (za + pz * f64::from(j)).clamp(z0, z1);
                    w.m.block(
                        v3(x - bay * 0.5 + pier, soffit - 0.018 * k, c - 0.24 * k),
                        v3(x + bay * 0.5 - pier, soffit + 0.488 * k, c + 0.24 * k),
                        0.05 * k,
                        Stuff::Plaster,
                    );
                }
            }
        });
    }

    // ---- between the piers: ticket windows to the south, a gallery over the track doors north ----
    let clear = bay * 0.5 - pier;
    let marble = AshlarSpec {
        thick: 0.5 * k,
        course: 0.9 * k,
        length: 1.9 * k,
        edge: 0.004,
        stuff: TRIM,
    };
    for &x in &mids {
        w.m.tint = BOTTICINO;
        // south, looking into the hall
        let z = hw + 0.35 * k;
        let f = Face::Flat {
            origin: v3(x, 0.0, z),
            out: -DVec3::Z,
        };
        let n = 5;
        let p = 2.0 * clear / f64::from(n);
        let o: Vec<Opening> = (0..n)
            .map(|i| {
                Opening::flat(
                    p * (f64::from(i) - 2.0),
                    1.15 * k,
                    1.35 * k,
                    1.9 * k,
                    Fill::Metal(7, 2, 0),
                )
                .back(0.16 * k)
            })
            .collect();
        let first = w.m.pieces.len();
        w.wall(&f, [-clear, clear], [0.0, 4.2 * k], &o, 0.0, &marble);
        for i in first..w.m.pieces.len() {
            if w.m.shapes[w.m.pieces[i].shape as usize].stuff == LAMP {
                w.m.pieces[i].tint = ROOMS;
            }
        }
        let line = |y: f64, d: f64| {
            Run::new(
                vec![v3(x + clear, y, z - d), v3(x - clear, y, z - d)],
                false,
            )
        };
        w.moulding(
            &line(4.2 * k, 0.0),
            &cap_profile(0.35 * k, 0.6 * k, 1.4 * k),
            2.4 * k,
            TRIM,
        );
        w.moulding(
            &line(0.0, 0.0),
            &base_profile(0.10 * k, 0.42 * k, 0.02 * k),
            2.4 * k,
            TRIM,
        );
        for i in 0..n {
            let u = p * (f64::from(i) - 2.0);
            let (q, _) = f.at(u, 1.03 * k, 0.16 * k);
            w.cube(q, v3(1.7, 0.11, 0.42) * k, 0.0, 0.02 * k, TRIM);
        }
        w.m.block(
            v3(x - clear, 0.0, z + 1.5 * k),
            v3(x + clear, 4.7 * k, z + 1.7 * k),
            0.0,
            Stuff::Dark,
        );
        // north: low segmental arches carry a gallery with a balustrade
        let z = -hw - 0.35 * k;
        let f = Face::Flat {
            origin: v3(x, 0.0, z),
            out: DVec3::Z,
        };
        let door =
            [-1.0, 1.0].map(|e| Opening::flat(e * clear * 0.5, 0.0, 3.6 * k, 3.9 * k, Fill::Open));
        w.wall(&f, [-clear, clear], [0.0, 5.3 * k], &door, 0.0, &marble);
        let g = Face::Flat {
            origin: v3(x, 0.0, z - 4.0 * k),
            out: DVec3::Z,
        };
        let gates = door.map(|d| Opening {
            fill: Fill::Metal(10, 5, 5),
            back: 0.12 * k,
            ..d
        });
        let first = w.m.pieces.len();
        w.wall(&g, [-clear, clear], [0.0, 5.3 * k], &gates, 0.0, &marble);
        for i in first..w.m.pieces.len() {
            if w.m.shapes[w.m.pieces[i].shape as usize].stuff == LAMP {
                w.m.pieces[i].tint = ROOMS;
            }
        }
        let key = w.m.shape(keystone(0.5 * k, 0.75 * k, 0.24 * k), TRIM);
        let edge = w.m.shape(surround(3.6 * k, 3.9 * k, 0.32 * k), TRIM);
        w.light(|w| {
            for d in &door {
                f.put(&mut w.m, edge, d.u, 0.0, 0.0);
                f.put(&mut w.m, key, d.u, 3.92 * k, 0.05 * k);
            }
        });
        let line = |y: f64| Run::new(vec![v3(x - clear, y, z), v3(x + clear, y, z)], false);
        w.moulding(
            &line(5.3 * k),
            &cap_profile(0.4 * k, 0.7 * k, 0.6 * k),
            2.4 * k,
            TRIM,
        );
        w.slabs(
            v2(x - clear, -zo + 0.62 * k),
            v2(x + clear, z - 0.62 * k),
            [5.75 * k, 6.0 * k],
            1.6 * k,
            TRIM,
        );
        w.light(|w| {
            balustrade(
                &mut w.m,
                &Run::new(
                    vec![
                        v3(x - clear, 6.0 * k, z + 0.05 * k),
                        v3(x + clear, 6.0 * k, z + 0.05 * k),
                    ],
                    false,
                ),
                &[0.0, clear, 2.0 * clear],
                &BalustradeSpec {
                    post: 0.7 * k,
                    thick: 0.36 * k,
                    ..BalustradeSpec::new(1.1 * k, TRIM)
                },
            )
        });
    }

    // ---- end walls: three great windows, a gallery, stairs ----
    let (ww, sill) = (7.8 * k, 12.9 * k);
    let zs = [-12.2 * k, 0.0, 12.2 * k];
    let r = ww * 0.5;
    let ell = |z: f64| spring + s.rise * (1.0 - (z / hw).powi(2)).max(0.0).sqrt();
    let cart = w.m.shape(cartouche(1.6 * k, 2.2 * k), Stuff::Plaster);
    for e in [-1.0, 1.0] {
        let f = Face::Flat {
            origin: v3(e * hl, 0.0, 0.0),
            out: -DVec3::X * e,
        };
        w.m.tint = CAEN;
        let mut o: Vec<Opening> = zs
            .iter()
            .map(|&u| Opening::flat(u, sill, ww, spring - sill, Fill::Open))
            .collect();
        o.push(Opening::flat(0.0, 6.02 * k, 4.6 * k, 4.0 * k, Fill::Metal(8, 5, 4)).back(0.3 * k));
        o.extend([-1.0, 1.0].map(|a| {
            Opening::flat(
                a * 12.2 * k,
                6.02 * k,
                3.6 * k,
                3.4 * k,
                Fill::Metal(6, 4, 3),
            )
            .back(0.3 * k)
        }));
        let first = w.m.pieces.len();
        w.wall(
            &f,
            [-zo + stone.thick, zo - stone.thick],
            [0.0, spring],
            &o,
            0.0,
            &stone,
        );
        // windows with their heads up in the vault
        for u in zs {
            w.fill(
                &f,
                &Opening::round(u, sill, ww, spring - sill + r, Fill::Metal(12, 16, 4))
                    .back(0.45 * k),
            );
        }
        // daylight behind all of them
        for i in first..w.m.pieces.len() {
            if w.m.shapes[w.m.pieces[i].shape as usize].stuff == LAMP {
                w.m.pieces[i].tint = DAY;
            }
        }
        for u in zs {
            let ring: Vec<DVec2> = {
                let a: Vec<DVec2> = (0..=32)
                    .map(|i| {
                        let a = PI * f64::from(i) / 32.0;
                        v2(a.cos(), a.sin())
                    })
                    .collect();
                a.iter()
                    .map(|p| *p * r)
                    .chain(a.iter().rev().map(|p| *p * (r + 0.55 * k)))
                    .rev()
                    .collect()
            };
            dyed(&mut w, CREAM, |w| {
                let id =
                    w.m.shape(plate(&ring, -0.4 * k, 0.12 * k, 0.03 * k), Stuff::Plaster);
                w.light(|w| f.put(&mut w.m, id, u, spring, 0.0));
            });
        }
        // field of plaster between the heads and the vault
        dyed(&mut w, CREAM, |w| {
            let n = 96;
            let at = |i: usize| -hw + 2.0 * hw * i as f64 / n as f64;
            let low = |z: f64| {
                zs.iter()
                    .map(|u| spring + ((r + 0.54 * k).powi(2) - (z - u).powi(2)).max(0.0).sqrt())
                    .fold(spring, f64::max)
            };
            for g in 0..8 {
                let z: Vec<f64> = (g * 12..=(g + 1) * 12).map(at).collect();
                let mut m = PieceMesh::default();
                for p in z.windows(2) {
                    let o = [
                        v2(p[0], low(p[0])),
                        v2(p[1], low(p[1])),
                        v2(p[1], (ell(p[1]) - 0.02 * k).max(low(p[1]))),
                        v2(p[0], (ell(p[0]) - 0.02 * k).max(low(p[0]))),
                    ];
                    if o[2].y - o[1].y > 0.01 || o[3].y - o[0].y > 0.01 {
                        join(&mut m, &plate(&o, -0.4 * k, 0.0, 0.0));
                    }
                }
                if !m.indices.is_empty() {
                    let id = w.m.shape(m, Stuff::Plaster);
                    f.put(&mut w.m, id, 0.0, 0.0, 0.0);
                }
            }
            for u in [-6.1, 6.1] {
                w.light(|w| f.put(&mut w.m, cart, u * k, spring + 5.3 * k, 0.0));
            }
        });
        // cornice between the windows
        dyed(&mut w, CREAM, |w| {
            for (a, b) in [
                (-hw, zs[0] - r - 0.56 * k),
                (zs[0] + r + 0.56 * k, zs[1] - r - 0.56 * k),
                (zs[1] + r + 0.56 * k, zs[2] - r - 0.56 * k),
                (zs[2] + r + 0.56 * k, hw),
            ] {
                let p = |u: f64, y: f64| f.at(u, y, 0.0).0;
                w.moulding(
                    &Run::new(vec![p(a, spring - 0.9 * k), p(b, spring - 0.9 * k)], false),
                    &cap_profile(0.5 * k, 0.9 * k, 0.02 * k),
                    3.0 * k,
                    Stuff::Plaster,
                );
                w.light(|w| {
                    for (q, o, _) in Run::new(
                        vec![p(a, spring - 1.15 * k), p(b, spring - 1.15 * k)],
                        false,
                    )
                    .spread(0.72 * k, 0.16 * k)
                    {
                        w.m.stand(socket, q, o.x.atan2(o.z));
                        w.m.tint = BULB;
                        w.m.stand(bulb, q + o * 0.05 * k, 0.0);
                        w.m.tint = CREAM;
                    }
                });
            }
        });

        // gallery on the wall and the landing in front of it
        w.m.tint = BOTTICINO;
        let (g0, g1, gy) = (hl - 5.4 * k, hl - 9.6 * k, 6.0 * k);
        let x = |a: f64| e * a;
        let front = Face::Flat {
            origin: v3(x(g0), 0.0, 0.0),
            out: -DVec3::X * e,
        };
        let doors: Vec<Opening> = [-13.0, -8.2, 8.2, 13.0]
            .iter()
            .map(|u| Opening::flat(u * k, 0.0, 2.6 * k, 3.4 * k, Fill::Open))
            .chain([Opening::flat(0.0, 0.0, 3.6 * k, 3.6 * k, Fill::Open)])
            .collect();
        w.wall(&front, [-hw, hw], [0.0, 5.3 * k], &doors, 0.0, &marble);
        let slab = |w: &mut Works, a: f64, b: f64, z: f64| {
            w.slabs(
                v2(x(a).min(x(b)), -z),
                v2(x(a).max(x(b)), z),
                [gy - 0.25 * k, gy],
                1.7 * k,
                TRIM,
            )
        };
        slab(&mut w, hl, g0, hw);
        slab(&mut w, g0 - 0.004, g1, 2.6 * k);
        // the landing stands on a pierced block
        for a in [-1.0, 1.0] {
            let c = Face::Flat {
                origin: v3(x((g0 + g1) * 0.5), 0.0, a * 2.6 * k),
                out: DVec3::Z * a,
            };
            let l = (g0 - g1) * 0.5;
            w.wall(&c, [-l, l], [0.0, gy - 0.25 * k], &[], 0.0, &marble);
        }
        let nose = Face::Flat {
            origin: v3(x(g1), 0.0, 0.0),
            out: -DVec3::X * e,
        };
        w.wall(
            &nose,
            [-2.6 * k + marble.thick, 2.6 * k - marble.thick],
            [0.0, gy - 0.25 * k],
            &[Opening::flat(0.0, 0.0, 2.9 * k, 3.6 * k, Fill::Open)],
            0.0,
            &marble,
        );
        // flights fall to both sides of the landing
        let (steps, tread) = (39u32, 0.315 * k);
        let rise = gy / f64::from(steps);
        for a in [-1.0, 1.0] {
            let z0 = 2.6 * k;
            for i in 0..steps - 1 {
                let y = gy - rise * f64::from(i + 1);
                let (za, zb) = (
                    a * (z0 + tread * f64::from(i) + 0.001),
                    a * (z0 + tread * f64::from(i + 1) + 0.028 * k),
                );
                w.m.block(
                    v3(
                        x(g0 - 0.45 * k).min(x(g1 + 0.45 * k)),
                        (y - 0.55 * k).max(0.0),
                        za.min(zb),
                    ),
                    v3(x(g0 - 0.45 * k).max(x(g1 + 0.45 * k)), y, za.max(zb)),
                    0.012 * k,
                    TRIM,
                );
            }
            let end = z0 + tread * f64::from(steps - 1);
            for q in [g0 - 0.25 * k, g1 + 0.25 * k] {
                w.light(|w| {
                    raked(
                        w,
                        v3(x(q), gy, a * (z0 + 0.26 * k)),
                        v3(x(q), rise, a * end),
                        k,
                    )
                });
            }
            // wall under the flight, stepped off in long slabs
            for q in [g0 - 0.05 * k, g1 + 0.45 * k] {
                let mut m = PieceMesh::default();
                let p = [
                    v2(a * z0, 0.0),
                    v2(a * end, 0.0),
                    v2(a * end, 0.02),
                    v2(a * z0, gy - 0.4 * k),
                ];
                let p = if a > 0.0 { p } else { [p[1], p[0], p[3], p[2]] };
                join(&mut m, &plate(&p, -0.2 * k, 0.2 * k, 0.0));
                // drawn as (z, y); turned so that it looks along X
                let t = DMat3::from_cols(DVec3::Z, DVec3::Y, -DVec3::X);
                let id = w.m.shape(moved(m, t, DVec3::ZERO), TRIM);
                w.m.stand(id, v3(x(q - 0.2 * k), 0.0, 0.0), 0.0);
            }
        }
        // balustrades of gallery and landing
        w.light(|w| {
            let spec = BalustradeSpec {
                post: 0.6 * k,
                thick: 0.36 * k,
                ..BalustradeSpec::new(1.1 * k, TRIM)
            };
            for a in [-1.0, 1.0] {
                let l = hw - 6.6 * k;
                balustrade(
                    &mut w.m,
                    &Run::new(
                        vec![
                            v3(x(g0 + 0.2 * k), gy, a * 6.6 * k - a * 3.6 * k),
                            v3(x(g0 + 0.2 * k), gy, a * hw),
                        ],
                        false,
                    ),
                    &[0.0, l * 0.5 + 1.8 * k, l + 3.6 * k],
                    &spec,
                );
            }
            balustrade(
                &mut w.m,
                &Run::new(
                    vec![
                        v3(x(g1 + 0.2 * k), gy, -2.5 * k),
                        v3(x(g1 + 0.2 * k), gy, 2.5 * k),
                    ],
                    false,
                ),
                &[0.0, 5.0 * k],
                &spec,
            );
        });
        dyed(&mut w, PASSAGE, |w| {
            w.m.block(
                v3(x(hl - 0.62 * k).min(x(hl - 0.7 * k)), 0.0, -hw),
                v3(x(hl - 0.62 * k).max(x(hl - 0.7 * k)), 5.7 * k, hw),
                0.0,
                LAMP,
            )
        });
    }

    // ---- vault ----
    let (la, stilt, high) = (4.9 * k, 1.3 * k, 6.3 * k);
    let on = |z: f64| spring + s.rise * (1.0 - (z / hw).powi(2)).max(0.0).sqrt();
    // where the vault has the height y above its springing
    let back = |y: f64| hw * (1.0 - (y / s.rise).min(1.0).powi(2)).sqrt();
    let peak = lunette(0.5, la, stilt, high, 1.0).y;
    let (wide, low) = (la * 1.14, stilt * 1.25);
    let start = |dx: f64| {
        if dx.abs() >= wide {
            hw
        } else {
            back(low + (peak - low) * (1.0 - (dx / wide).powi(2)).max(0.0).sqrt())
        }
    };
    let inner = lines[s.bays as usize];
    w.light(|w| {
        dyed(w, SKY, |w| {
            for &c in &mids {
                let mut cuts: Vec<(Vec<f64>, bool)> = vec![(
                    (0..=4)
                        .map(|i| -bay * 0.5 + (bay * 0.5 - wide) * f64::from(i) / 4.0)
                        .collect(),
                    false,
                )];
                for q in 0..4 {
                    cuts.push((
                        (q * 8..=(q + 1) * 8)
                            .map(|i| -wide * (PI * f64::from(i) / 32.0).cos())
                            .collect(),
                        true,
                    ));
                }
                cuts.push((
                    (0..=4)
                        .map(|i| wide + (bay * 0.5 - wide) * f64::from(i) / 4.0)
                        .collect(),
                    false,
                ));
                for (xs, cut) in cuts {
                    let n = xs.len() - 1;
                    for g in 0..6 {
                        let p = |u: f64, v: f64| {
                            let i = (u * n as f64).min(n as f64 - 1e-9);
                            let j = i.floor() as usize;
                            let dx = xs[j] + (xs[j + 1] - xs[j]) * (i - j as f64);
                            // even steps along the curve
                            let edge = if cut { start(dx) } else { hw };
                            let a = (edge / hw).min(1.0).asin();
                            let z = hw * (a * (2.0 * (f64::from(g) + v) / 6.0 - 1.0)).sin();
                            v3(c + dx, on(z) + 0.05 * k, z)
                        };
                        w.m.once(sheet(&p, [n, 10], 0.06 * k), Stuff::Plaster);
                    }
                }
            }
        });
        let glass = lunette_window(la, stilt, high);
        let [iron, pane] = [
            w.m.shape(glass[0].clone(), Stuff::Bronze),
            w.m.shape(glass[1].clone(), LAMP),
        ];
        for e in [-1.0, 1.0] {
            for &c in &mids {
                // carved web between the window and the vault
                let web = |t: f64, v: f64, lift: f64| {
                    let a = lunette(t, la, stilt, high, 0.0);
                    let b = lunette(t, la, stilt, high, 1.0);
                    let q = a.lerp(b, v);
                    let z0 = hw + 0.30 * k;
                    let z = z0 + (back(b.y) - z0) * v;
                    // lift points down and out of the web
                    let n = v3(
                        -(b.x - 0.0).signum() * (b.x / la).abs().min(1.0),
                        -(q.y / high).min(1.0),
                        -0.35,
                    )
                    .normalize();
                    let n = v3(n.x, n.y, n.z);
                    let p = v3(q.x, spring + q.y, z) + n * lift;
                    v3(c + p.x, p.y, e * p.z)
                };
                dyed(w, CARVED, |w| {
                    for g in 0..6 {
                        w.m.once(
                            sheet(
                                &|u, v| web((f64::from(g) + u) / 6.0, v, -0.03 * k),
                                [10, 8],
                                0.06 * k,
                            ),
                            Stuff::Plaster,
                        );
                    }
                    let id =
                        w.m.shape(branches(&|t, v, l| web(t, v, l), 6.0 * k), Stuff::Plaster);
                    w.m.stand(id, DVec3::ZERO, 0.0);
                });
                let yaw = if e > 0.0 { PI } else { 0.0 };
                w.m.stand(iron, v3(c, spring, e * (hw + 0.30 * k)), yaw);
                dyed(w, DAY, |w| {
                    w.m.stand(pane, v3(c, spring, e * (hw + 0.30 * k)), yaw)
                });
            }
        }
        // coffered band at each end, a little lower than the sky
        dyed(w, CREAM, |w| {
            for e in [-1.0, 1.0] {
                let (a, b) = if e > 0.0 { (inner, hl) } else { (-hl, -inner) };
                let web = |u: f64, v: f64, d: f64| {
                    let t = PI * u;
                    v3(
                        a + (b - a) * v,
                        spring + (s.rise - 0.35 * k + d) * t.sin(),
                        -(hw - 0.35 * k + d) * t.cos(),
                    )
                };
                crate::roman_arch::vault_web(
                    &mut w.m,
                    &web,
                    [24, 3],
                    0.3 * k,
                    Some(crate::roman_arch::Coffer {
                        steps: 3,
                        rib: 0.16,
                        deep: 0.22 * k,
                        lean: 0.0,
                    }),
                    3,
                    false,
                    Stuff::Plaster,
                );
                // a bronze flower down the middle of the band, one to every coffer
                let mut flowers = PieceMesh::default();
                for i in 0..24 {
                    let u = (f64::from(i) + 0.5) / 24.0;
                    let at =
                        |q: DVec2, d: f64| web(u + q.x / (24.0 * 1.9 * k), 0.5 + q.y / (b - a), d);
                    for j in 0..12 {
                        let d = DVec2::from_angle(TAU * f64::from(j) / 12.0);
                        let petal: Vec<DVec3> = [0.10, 0.26, 0.40]
                            .iter()
                            .zip([0.02, -0.05, 0.03])
                            .map(|(r, l)| at(d * *r * k, l * k))
                            .collect();
                        join(&mut flowers, &tube(&petal, 0.052 * k, 6));
                    }
                    let ring: Vec<DVec3> = (0..=24)
                        .map(|j| at(DVec2::from_angle(TAU * f64::from(j) / 24.0) * 0.50 * k, 0.0))
                        .collect();
                    join(&mut flowers, &tube(&ring, 0.045 * k, 6));
                    join(&mut flowers, &ball(at(DVec2::ZERO, 0.0), 0.10 * k, 6));
                }
                w.m.once(flowers, Stuff::Bronze);
                // moulded edge towards the sky
                let x = e * inner;
                let path: Vec<DVec3> = (0..=64)
                    .map(|i| {
                        let t = PI * f64::from(i) / 64.0;
                        v3(
                            x - e * 0.06 * k,
                            spring + (s.rise - 0.24 * k) * t.sin(),
                            -(hw - 0.24 * k) * t.cos(),
                        )
                    })
                    .collect();
                w.m.once(tube(&path, 0.20 * k, 10), Stuff::Plaster);
            }
        });

        // ---- the sky's gold ----
        let arc = {
            // length of half the curve, summed
            let mut l = vec![0.0];
            let n = 400;
            let p = |i: usize| {
                let t = PI * 0.5 * i as f64 / n as f64;
                v2(hw * t.sin(), s.rise * t.cos())
            };
            for i in 0..n {
                l.push(l[i] + p(i).distance(p(i + 1)));
            }
            l
        };
        let half = arc[arc.len() - 1];
        let angle = |v: f64| {
            let i = arc
                .partition_point(|l| *l < v.abs())
                .clamp(1, arc.len() - 1);
            let t = (i as f64 - 1.0 + (v.abs() - arc[i - 1]) / (arc[i] - arc[i - 1]))
                / (arc.len() - 1) as f64;
            (PI * 0.5 * t.min(1.0)).copysign(v)
        };
        let up = |p: DVec2, lift: f64| {
            let t = angle(p.y);
            v3(
                p.x,
                spring + (s.rise - lift) * t.cos(),
                (hw - lift) * t.sin(),
            )
        };
        let free = |p: DVec2| {
            let z = hw * angle(p.y).sin();
            let c = mids
                .iter()
                .copied()
                .min_by(|a, b| (a - p.x).abs().total_cmp(&(b - p.x).abs()))
                .unwrap_or(0.0);
            z.abs() < start(p.x - c) - 0.15 * k && p.x.abs() < inner - 0.3 * k
        };
        let sky = winter_sky(2.0 * inner, 2.0 * half - 1.0 * k);
        w.m.tint = 0.0;
        for lines in sky.lines.chunks(24) {
            let mut m = PieceMesh::default();
            for l in lines {
                for part in l.path.split(|p| !free(*p)).filter(|p| p.len() > 1) {
                    join(
                        &mut m,
                        &tube(
                            &part.iter().map(|p| up(*p, 0.02 * k)).collect::<Vec<_>>(),
                            l.half,
                            4,
                        ),
                    );
                }
            }
            if !m.indices.is_empty() {
                w.m.once(m, Stuff::Gilt);
            }
        }
        for stars in sky.stars.chunks(100) {
            let mut m = PieceMesh::default();
            let mut lit = PieceMesh::default();
            for (p, r) in stars.iter().filter(|s| free(s.0)) {
                let c = up(*p, 0.01 * k);
                if *r > 0.12 * k {
                    // the great stars are lamps in a gilded star of eight points
                    join(&mut m, &rays(&|q| up(*p + q, 0.035 * k), 2.6 * r));
                }
                join(
                    if *r > 0.12 * k { &mut lit } else { &mut m },
                    &ball(c, r * 0.8 * k, 3),
                );
            }
            for (m, s) in [(m, Stuff::Gilt), (lit, LAMP)] {
                if !m.indices.is_empty() {
                    w.m.tint = BULB;
                    w.m.once(m, s);
                }
            }
        }
    });

    // ---- chandeliers in the openings ----
    let mut gold = ball(DVec3::ZERO, 0.72 * k, 18);
    for y in [-0.42, 0.0, 0.42] {
        let r = (0.86f64.powi(2) - y * y).sqrt();
        join(
            &mut gold,
            &tube(
                &(0..=40)
                    .map(|i| {
                        let a = TAU * f64::from(i) / 40.0;
                        v3(a.cos() * r, y, a.sin() * r) * k
                    })
                    .collect::<Vec<_>>(),
                0.055 * k,
                8,
            ),
        );
    }
    join(
        &mut gold,
        &lathe(
            &[
                [0.0, 0.70],
                [0.16, 0.72],
                [0.10, 0.90],
                [0.18, 1.0],
                [0.03, 1.1],
                [0.022, 7.4],
                [0.0, 7.4],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            12,
        ),
    );
    join(
        &mut gold,
        &lathe(
            &[
                [0.0, -1.05],
                [0.07, -0.98],
                [0.10, -0.86],
                [0.24, -0.72],
                [0.0, -0.66],
            ]
            .map(|p| v2(p[0], p[1]) * k),
            DVec3::ZERO,
            12,
        ),
    );
    let mut bulbs = PieceMesh::default();
    for (y, n) in [(-0.62, 14), (-0.42, 22), (0.0, 26), (0.42, 22), (0.62, 14)] {
        let r = (0.94f64.powi(2) - y * y).sqrt();
        for i in 0..n {
            let a = TAU * f64::from(i) / f64::from(n);
            join(
                &mut bulbs,
                &ball(v3(a.cos() * r, y, a.sin() * r) * k, 0.055 * k, 5),
            );
        }
    }
    let (gold, bulbs) = (w.m.shape(gold, Stuff::Gilt), w.m.shape(bulbs, LAMP));
    w.light(|w| {
        for e in [-1.0, 1.0] {
            for &x in &mids {
                let at = v3(x, soffit - 7.4 * k, e * (hw + deep + 1.6 * k));
                w.m.stand(gold, at, 0.0);
                dyed(w, BULB, |w| w.m.stand(bulbs, at, 0.0));
            }
        }
    });
    dyed(&mut w, PINK, |w| w.light(|w| booth(w, DVec3::ZERO, k)));
    w.m.tint = 0.0;
    Ok(w.m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_hall() {
        let m = concourse(&ConcourseSpec::default()).unwrap();
        let sky = |s: &crate::building_model::ModelPiece| {
            m.shapes[s.shape as usize].stuff == Stuff::Plaster && s.tint == SKY
        };
        let top = m
            .boxes()
            .iter()
            .zip(&m.pieces)
            .filter(|(_, p)| sky(p))
            .map(|(b, _)| b.center.y + b.half.max_element().min(0.2))
            .fold(0.0, f64::max);
        assert!((top / (125.0 * FT) - 1.0).abs() < 0.02, "{top}");
        let faces: Vec<f64> = m
            .boxes()
            .iter()
            .zip(&m.pieces)
            .filter(|(_, p)| m.shapes[p.shape as usize].stuff == LAMP && p.tint == OPAL)
            .map(|(b, _)| 2.0 * b.half.max_element())
            .collect();
        assert_eq!(faces.len(), 4);
        // 24 in across
        assert!(
            faces
                .iter()
                .all(|f| (f / (24.0 * 0.0254) - 1.0).abs() < 0.02),
            "{faces:?}"
        );
        assert!(m.pieces.len() < 26_000, "{}", m.pieces.len());
    }
}
