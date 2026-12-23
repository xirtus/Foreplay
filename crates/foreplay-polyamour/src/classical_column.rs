// SPDX-License-Identifier: MPL-2.0
//! Columns, capitals and pilasters of the classical orders (`foreplay-polyamour::classical_column`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A column is a base, drums with entasis and cut flutes, and a capital, each a stone of its own.
//! Capitals are drawn for a lower diameter of 1 and scaled.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, soft_box};
use crate::classical::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// What a column looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnSpec {
    pub order: Order,
    /// Lower diameter of the shaft.
    pub diameter: f64,
    /// Full height; the canon's height when `None`.
    pub height: Option<f64>,
    pub fluted: bool,
    /// Hangs a swag of leaves and roses between Ionic volutes.
    pub swag: bool,
    pub stuff: Stuff,
}

impl ColumnSpec {
    pub fn new(order: Order, diameter: f64, stuff: Stuff) -> Self {
        Self {
            order,
            diameter,
            height: None,
            fluted: true,
            swag: false,
            stuff,
        }
    }
    pub fn full_height(&self) -> f64 {
        self.height
            .unwrap_or(self.order.canon().height * self.diameter)
    }
}

/// Shapes of one column, ready to be placed many times.
#[derive(Clone, Debug)]
pub struct ColumnShapes {
    /// Shape and its height above the foot, from the bottom up.
    pub parts: Vec<(u32, f64)>,
    pub height: f64,
    /// Radius of the shaft just below the capital.
    pub neck: f64,
}

/// Radius of the shaft at `t` from foot (0) to neck (1), as a share of the lower radius.
pub fn entasis(order: Order, t: f64) -> f64 {
    let shrink = 1.0 - order.canon().top;
    if order == Order::GreekDoric {
        // swells by about a fiftieth of the radius over the straight line
        1.0 - shrink * t.powf(1.3)
    } else {
        // straight for a third, then drawn in along a curve
        1.0 - shrink * ((t - 1.0 / 3.0).max(0.0) * 1.5).powf(1.7)
    }
}

/// Points of one ring of a fluted shaft. `open` is 0 where the flutes have closed.
fn fluted_ring(r: f64, y: f64, flutes: u32, sharp: bool, open: f64, steps: usize) -> Vec<DVec3> {
    let pitch = TAU / f64::from(flutes);
    let half = if sharp { 0.5 } else { 0.4 } * pitch;
    let deep = r * half * if sharp { 0.50 } else { 0.85 };
    let mut ring = Vec::with_capacity(flutes as usize * (steps + 1));
    for k in 0..flutes {
        let mid = (f64::from(k) + 0.5) * pitch;
        let last = if sharp { steps } else { steps + 1 };
        for j in 0..last {
            let q = -(PI * j as f64 / steps as f64).cos();
            let d = if sharp {
                1.0 - q * q
            } else {
                (1.0 - q * q).max(0.0).sqrt()
            };
            let (a, r) = (
                mid + q * half * if sharp { 1.0 } else { open },
                r - deep * d * open,
            );
            ring.push(v3(a.cos() * r, y, -a.sin() * r));
        }
    }
    ring
}

pub(crate) fn ball(at: DVec3, r: DVec3, n: usize) -> PieceMesh {
    let p: Vec<DVec2> = (0..=n)
        .map(|i| {
            let a = PI * (i as f64 / n as f64 - 0.5);
            v2(a.cos(), a.sin())
        })
        .collect();
    let mut m = turned(&p, n * 2);
    for v in &mut m.vertices {
        let p = DVec3::from(v.pos.map(f64::from));
        v.normal = (DVec3::from(v.normal.map(f64::from)) / r)
            .normalize_or(DVec3::Y)
            .as_vec3()
            .to_array();
        v.pos = (at + p * r).as_vec3().to_array();
    }
    m
}

fn spun(m: &PieceMesh, a: f64) -> PieceMesh {
    let t = DMat3::from_rotation_y(a);
    let mut m = m.clone();
    for v in &mut m.vertices {
        v.pos = (t * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    m
}

/// Turns a surface so that it faces mostly along `d`.
fn facing(mut m: PieceMesh, d: DVec3) -> PieceMesh {
    let s: f64 = m
        .vertices
        .iter()
        .map(|v| DVec3::from(v.normal.map(f64::from)).dot(d))
        .sum();
    if s < 0.0 {
        for v in &mut m.vertices {
            v.normal = v.normal.map(|n| -n);
        }
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    }
    m
}

fn mirrored(mut m: PieceMesh) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos[0] = -v.pos[0];
        v.normal[0] = -v.normal[0];
    }
    m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    m
}

/// Radius of an Ionic volute after the angle `a`: three turns from 9 parts to the eye of 1 part
/// (Vignola), drawn as one logarithmic spiral. 1 at the start.
pub fn volute_radius(a: f64) -> f64 {
    (1.0f64 / 9.0).powf(a / (3.0 * TAU))
}

/// Front face of an Ionic capital, `eye` from the middle, the band `r0` high above the eyes at
/// height `yc`. `bend` maps `(x, y, out)` into place.
fn ionic_face(
    eye: f64,
    yc: f64,
    r0: f64,
    fine: usize,
    swag: bool,
    bend: &dyn Fn(DVec3) -> DVec3,
) -> PieceMesh {
    // across the band from its outer edge to the next turn: share of the width, relief
    let cut: &[(f64, f64)] = if fine > 0 {
        &[
            (0.0, -0.10),
            (0.0, 0.018),
            (0.03, 0.026),
            (0.17, 0.026),
            (0.20, 0.018),
            (0.24, 0.0),
            (0.42, -0.018),
            (0.62, -0.022),
            (0.84, -0.012),
            (1.0, 0.0),
        ]
    } else {
        &[
            (0.0, -0.10),
            (0.0, 0.026),
            (0.2, 0.026),
            (0.24, 0.0),
            (1.0, 0.0),
        ]
    };
    let per = [10, 18, 26][fine.min(2)];
    let mut rows: Vec<Vec<DVec3>> = Vec::new();
    let mut row = |c: DVec2, a: f64| {
        let (out, inn) = (r0 * volute_radius(a), r0 * volute_radius(a + TAU));
        let dir = v2(a.sin(), a.cos());
        rows.push(
            cut.iter()
                .map(|&(f, z)| {
                    let p = c + dir * (out + (inn - out) * f);
                    let z = if z < -0.05 {
                        z
                    } else {
                        z * (0.35 + 0.65 * out / r0)
                    };
                    bend(v3(p.x, p.y, z))
                })
                .collect(),
        );
    };
    for i in 0..6 {
        row(v2(eye * f64::from(i) / 6.0, yc), 0.0);
    }
    for i in 0..=3 * per {
        row(v2(eye, yc), TAU * i as f64 / per as f64);
    }
    let mut half = facing(skin(&rows, false), DVec3::Z);
    // the eye
    let re = r0 / 9.0 * 1.15;
    let n = 5;
    let dome: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = FRAC_PI_2 * f64::from(i) / f64::from(n);
            (0..12)
                .map(|k| {
                    let a = TAU * f64::from(k) / 12.0;
                    bend(v3(
                        eye + re * t.cos() * a.cos(),
                        yc + re * t.cos() * a.sin(),
                        0.03 * t.sin(),
                    ))
                })
                .collect()
        })
        .collect();
    join(&mut half, &facing(skin(&dome, true), DVec3::Z));
    if swag {
        // leaves and roses on a string from eye to eye, thickest in the middle
        let n = 7;
        for i in 0..=n {
            let t = f64::from(i) / f64::from(n);
            let x = eye * 0.86 * t;
            let y = yc - 0.06 - 0.17 * (1.0 - t * t);
            let r = 0.066 - 0.028 * t;
            let c = bend(v3(x, y, 0.035 - 0.02 * (1.0 - t)));
            join(
                &mut half,
                &ball(c, v3(r * 1.1, r, r * 0.9), if fine > 1 { 8 } else { 4 }),
            );
            if fine > 1 {
                for k in 0..5 {
                    let a = TAU * (f64::from(k) + 0.3 * f64::from(i)) / 5.0;
                    join(
                        &mut half,
                        &ball(
                            c + v3(a.cos() * r * 0.85, a.sin() * r * 0.8, r * 0.35),
                            DVec3::splat(r * 0.42),
                            4,
                        ),
                    );
                }
            }
        }
    }
    let mut m = mirrored(half.clone());
    join(&mut m, &half);
    m
}

/// Abacus with four hollow sides and cut horns; `horn` is half the width over the horns.
fn hollow_abacus(horn: f64, mid: f64, profile: &[DVec2], n: usize) -> PieceMesh {
    let mut o = Vec::new();
    for q in 0..4 {
        let (s, c) = (f64::from(q) * FRAC_PI_2).sin_cos();
        for i in 0..=n {
            let x = -1.0 + 2.0 * i as f64 / n as f64;
            let z = mid + (horn - mid) * x.abs().powf(2.2);
            let p = v2(x * (horn - 0.05), -z);
            o.push(v2(p.x * c - p.y * s, p.x * s + p.y * c));
        }
    }
    plan_solid(&o, profile)
}

/// One acanthus leaf of height `h` against a bell, cupped, with lobes, ribs and a tip that curls
/// over. The leaf stands on Y = 0 and faces +Z.
fn acanthus(
    h: f64,
    half_width: f64,
    bell: &dyn Fn(f64) -> f64,
    base: f64,
    fine: usize,
) -> PieceMesh {
    let (nu, nv) = [(4, 7), (8, 14), (16, 30)][fine.min(2)];
    let curl = 0.135 * h.powf(0.5) * 0.62;
    let stem = h - curl;
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let v = i as f64 / nv as f64;
            let (mut out, y) = if v < 0.62 {
                let y = stem * v / 0.62;
                (0.030 + 0.045 * (v / 0.62).powi(2), y)
            } else {
                let a = (v - 0.62) / 0.38 * 3.7;
                (0.075 + curl * (1.0 - a.cos()) * 0.95, stem + curl * a.sin())
            };
            out += bell(base + y.min(stem));
            let lobe = 1.0 - 0.34 * (1.0 - (PI * 4.5 * v).sin().abs()).powf(1.6);
            let taper = 1.0 - 0.72 * ((v - 0.45).max(0.0) / 0.55).powf(1.5);
            let w = half_width * lobe * taper * (0.80 + 0.32 * (PI * v * 1.1).sin().max(0.0));
            let pt = |u: f64, back: f64| {
                let rib = 0.022 * (-(u * 9.0).powi(2)).exp()
                    + 0.012 * (PI * 5.0 * (u.abs() - 0.55 * v)).cos() * u.abs().min(0.6)
                    + 0.030 * u * u;
                let r = out + rib - back;
                let a = u * w / r.max(0.3);
                v3(r * a.sin(), y, r * a.cos())
            };
            (0..=nu)
                .map(|j| pt(-1.0 + 2.0 * j as f64 / nu as f64, 0.0))
                .chain(
                    (0..=nu)
                        .rev()
                        .map(|j| pt((-1.0 + 2.0 * j as f64 / nu as f64) * 0.94, 0.020)),
                )
                .collect()
        })
        .collect();
    skin(&rows, true)
}

/// Curled stalk in the plane through the axis at angle 0 (towards +Z): `path` is (out, up).
fn stalk(path: &[DVec2], width: f64, thick: f64) -> PieceMesh {
    let n = path.len();
    let rows: Vec<Vec<DVec3>> = (0..n)
        .map(|i| {
            let d = (path[(i + 1).min(n - 1)] - path[i.max(1) - 1]).normalize_or(DVec2::Y);
            let nor = v2(-d.y, d.x) * thick * 0.5;
            let w = width * 0.5;
            [
                (-w, 1.0),
                (-w * 0.6, 1.0),
                (-w * 0.5, 0.5),
                (w * 0.5, 0.5),
                (w * 0.6, 1.0),
                (w, 1.0),
                (w, -1.0),
                (-w, -1.0),
            ]
            .map(|(x, s)| {
                let q = path[i] + nor * s;
                v3(x, q.y, q.x)
            })
            .to_vec()
        })
        .collect();
    let mut m = skin(&rows, true);
    let s: f64 = m
        .indices
        .chunks_exact(3)
        .map(|t| {
            let p = [0, 1, 2].map(|i| DVec3::from(m.vertices[t[i] as usize].pos.map(f64::from)));
            p[0].dot(p[1].cross(p[2]))
        })
        .sum();
    if s < 0.0 {
        for v in &mut m.vertices {
            v.normal = v.normal.map(|n| -n);
        }
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    }
    m
}

fn spiral_stalk(
    foot: DVec2,
    knee: DVec2,
    centre: DVec2,
    r: f64,
    turns: f64,
    fine: usize,
) -> Vec<DVec2> {
    let mut p = Vec::new();
    let top = centre + v2(-0.35 * r, 0.94 * r);
    for i in 0..10 {
        let t = f64::from(i) / 10.0;
        p.push(foot.lerp(knee, t).lerp(knee.lerp(top, t), t));
    }
    let n = [8, 18, 34][fine.min(2)];
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let a = 0.36 + 0.0 - t * turns * TAU;
        let q = r * (1.0 - 0.80 * t);
        p.push(centre + v2(-(a).sin(), a.cos()) * q);
    }
    p
}

/// Capital for a lower diameter of 1, standing on Y = 0. `fine` is 0, 1 or 2.
pub fn capital(order: Order, swag: bool, fine: usize) -> PieceMesh {
    let c = order.canon();
    let rt = c.top * 0.5;
    let sides = [20, 40, 72][fine.min(2)];
    let b = 0.006;
    match order {
        Order::Tuscan | Order::Doric => {
            let mut p = vec![v2(rt, 0.0), v2(rt, 0.02)];
            p.extend(round(rt + 0.012, 0.02, 0.07));
            p.extend([v2(rt, 0.075), v2(rt, 0.175)]);
            if order == Order::Doric {
                for i in 0..3 {
                    let (y, o) = (0.175 + 0.018 * f64::from(i), rt + 0.012 * f64::from(i + 1));
                    p.extend([v2(o, y), v2(o, y + 0.018)]);
                }
            } else {
                p.extend([v2(rt + 0.025, 0.175), v2(rt + 0.025, 0.205)]);
            }
            let l = p[p.len() - 1];
            p.extend(quarter(l, v2(0.555, 0.34), true));
            let mut m = turned(&p, sides);
            let mut a = vec![v2(-0.02, 0.338), v2(0.0, 0.342), v2(0.0, 0.445)];
            a.extend(s_curve(v2(0.0, 0.445), v2(0.03, 0.478), true));
            a.extend([v2(0.034, 0.48), v2(0.034, 0.5 - b), v2(0.034 - b, 0.5)]);
            join(&mut m, &plan_solid(&rect(0.566, 0.566), &a));
            m
        }
        Order::GreekDoric => {
            let mut p = vec![v2(rt, 0.0)];
            for i in 0..4 {
                let (y, o) = (0.018 + 0.015 * f64::from(i), rt + 0.008 * f64::from(i + 1));
                p.extend([v2(o - 0.004, y), v2(o, y + 0.004), v2(o, y + 0.010)]);
            }
            let l = p[p.len() - 1];
            // nearly straight flare, then a quick turn in under the abacus
            p.extend((1..=9).map(|i| {
                let t = f64::from(i) / 9.0;
                v2(
                    l.x + (0.528 - l.x) * (1.0 - (1.0 - t).powf(1.55)),
                    l.y + (0.262 - l.y) * t.powf(1.15),
                )
            }));
            p.push(v2(0.520, 0.276));
            let mut m = turned(&p, sides);
            join(
                &mut m,
                &plan_solid(&rect(0.535, 0.535), &worn(0.275, c.capital, b)),
            );
            m
        }
        Order::Ionic => {
            let mut p = vec![v2(rt, 0.0), v2(rt, 0.13)];
            p.extend(round(rt + 0.010, 0.135, 0.175));
            p.push(v2(rt + 0.01, 0.185));
            p.extend(quarter(v2(rt + 0.01, 0.185), v2(0.525, 0.30), true));
            p.extend([v2(0.47, 0.31), v2(0.47, 0.43)]);
            let mut m = turned(&p, sides);
            if fine > 0 {
                for i in 0..20 {
                    let (s, c) = (TAU * f64::from(i) / 20.0).sin_cos();
                    let e = ball(
                        DVec3::ZERO,
                        v3(0.052, 0.062, 0.035),
                        if fine > 1 { 8 } else { 4 },
                    );
                    let mut e = spun(&e, TAU * f64::from(i) / 20.0);
                    let at = v3(s * 0.488, 0.245, c * 0.488);
                    e = crate::building_trim::shifted(e, at);
                    join(&mut m, &e);
                }
            }
            let (horn, z0) = (0.685, 0.525);
            let bend = move |p: DVec3| {
                let k = (p.x.abs() / horn).min(1.0).powf(2.0);
                v3(p.x, p.y, z0 + (horn - z0) * k + p.z)
            };
            let face = ionic_face(0.475, 0.175, 0.25, fine, swag, &bend);
            for q in 0..4 {
                join(&mut m, &spun(&face, f64::from(q) * FRAC_PI_2));
            }
            // what the bands sit on
            join(
                &mut m,
                &hollow_abacus(0.66, 0.50, &[v2(0.0, 0.30), v2(0.0, 0.426)], 10),
            );
            let mut a = vec![v2(-0.02, 0.424), v2(0.0, 0.43)];
            a.extend(quarter(v2(0.0, 0.43), v2(0.03, 0.465), true));
            a.extend([v2(0.036, 0.468), v2(0.036, 0.5 - b), v2(0.036 - b, 0.5)]);
            join(
                &mut m,
                &hollow_abacus(0.71, 0.555, &a, [6, 12, 20][fine.min(2)]),
            );
            m
        }
        Order::Corinthian | Order::Composite => {
            let bell = move |y: f64| rt + 0.012 + 0.10 * ((y / 0.98).clamp(0.0, 1.0)).powi(3);
            let mut p = vec![v2(rt, 0.0)];
            p.extend(round(rt + 0.01, 0.0, 0.045));
            p.extend((0..=10).map(|i| {
                let y = 0.05 + 0.93 * f64::from(i) / 10.0;
                v2(bell(y), y)
            }));
            p.extend([v2(0.545, 0.985), v2(0.545, 1.01), v2(0.5, 1.02)]);
            let mut m = turned(&p, sides);
            let (l1, l2) = (
                acanthus(0.40, 0.165, &bell, 0.045, fine),
                acanthus(0.76, 0.165, &bell, 0.045, fine),
            );
            for i in 0..8 {
                let a = FRAC_PI_4 * f64::from(i);
                let up = |m: &PieceMesh| crate::building_trim::shifted(m.clone(), DVec3::Y * 0.045);
                join(&mut m, &spun(&up(&l2), a + FRAC_PI_4 * 0.5));
                join(&mut m, &spun(&up(&l1), a));
            }
            let horn = 0.70;
            if order == Order::Composite {
                let bend = move |p: DVec3| {
                    let k = (p.x.abs() / horn).min(1.0).powi(2);
                    v3(p.x, p.y, 0.545 + (horn - 0.545) * k + p.z)
                };
                let face = ionic_face(0.50, 0.80, 0.215, fine, false, &bend);
                for q in 0..4 {
                    join(&mut m, &spun(&face, f64::from(q) * FRAC_PI_2));
                }
                join(
                    &mut m,
                    &hollow_abacus(0.67, 0.51, &[v2(0.0, 0.90), v2(0.0, 1.02)], 10),
                );
            } else {
                let big = stalk(
                    &spiral_stalk(
                        v2(0.44, 0.55),
                        v2(0.50, 0.93),
                        v2(0.80, 0.885),
                        0.115,
                        1.6,
                        fine,
                    ),
                    0.10,
                    0.030,
                );
                let small = stalk(
                    &spiral_stalk(
                        v2(0.44, 0.60),
                        v2(0.47, 0.92),
                        v2(0.565, 0.905),
                        0.075,
                        1.4,
                        fine,
                    ),
                    0.06,
                    0.024,
                );
                for q in 0..4 {
                    let a = f64::from(q) * FRAC_PI_2;
                    join(&mut m, &spun(&big, a + FRAC_PI_4));
                    for s in [-0.17, 0.17] {
                        join(&mut m, &spun(&small, a + s));
                    }
                }
            }
            let mut a = vec![v2(-0.02, 1.018), v2(0.0, 1.022)];
            a.extend(quarter(v2(0.0, 1.022), v2(0.03, 1.085), false));
            a.extend([v2(0.036, 1.088), v2(0.036, 1.10)]);
            a.extend(quarter(v2(0.036, 1.10), v2(0.058, 1.155), true));
            a.push(v2(0.05, c.capital));
            join(
                &mut m,
                &hollow_abacus(horn, 0.50, &a, [6, 12, 20][fine.min(2)]),
            );
            // a flower in the middle of each side
            for q in 0..4 {
                let a = f64::from(q) * FRAC_PI_2;
                let mut f = ball(v3(0.0, 1.095, 0.55), v3(0.045, 0.045, 0.04), 6);
                for k in 0..6 {
                    let t = TAU * f64::from(k) / 6.0;
                    join(
                        &mut f,
                        &ball(
                            v3(0.065 * t.cos(), 1.095 + 0.065 * t.sin(), 0.545),
                            v3(0.042, 0.042, 0.025),
                            4,
                        ),
                    );
                }
                join(&mut m, &spun(&f, a));
            }
            m
        }
    }
}

/// Attic base (Tuscan: one torus) for a lower diameter of 1, 0.5 high.
pub fn base(order: Order, sides: usize) -> PieceMesh {
    let mut m = plan_solid(
        &rect(0.695, 0.695),
        &worn(
            0.0,
            if order == Order::Tuscan { 0.25 } else { 0.167 },
            0.006,
        ),
    );
    let mut p: Vec<DVec2>;
    if order == Order::Tuscan {
        p = vec![v2(0.5, 0.25)];
        p.extend(round(0.60, 0.25, 0.44));
        p.extend([v2(0.565, 0.445), v2(0.565, 0.48)]);
    } else {
        p = vec![v2(0.5, 0.167)];
        p.extend(round(0.632, 0.167, 0.292));
        p.extend([v2(0.60, 0.294), v2(0.60, 0.308)]);
        p.extend((1..=8).map(|i| {
            let t = f64::from(i) / 8.0;
            v2(0.60 - 0.018 * t - 0.038 * (PI * t).sin(), 0.308 + 0.062 * t)
        }));
        p.extend([v2(0.585, 0.370), v2(0.585, 0.384)]);
        p.extend(round(0.572, 0.386, 0.462));
        p.extend([v2(0.55, 0.464), v2(0.55, 0.482)]);
    }
    p.extend(
        quarter(p[p.len() - 1], v2(0.5, 0.5), false)
            .into_iter()
            .skip(5),
    );
    join(&mut m, &turned(&p, sides));
    m
}

fn scaled(mut m: PieceMesh, d: f64) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = v.pos.map(|p| p * d as f32);
        v.uv = v.uv.map(|p| p * d as f32);
    }
    m
}

pub(crate) fn lods(fine: PieceMesh, mid: PieceMesh, far: PieceMesh, px: [f32; 2]) -> Vec<PieceLod> {
    vec![
        PieceLod {
            mesh: fine,
            min_px: px[0],
        },
        PieceLod {
            mesh: mid,
            min_px: px[1],
        },
        PieceLod {
            mesh: far,
            min_px: 0.0,
        },
    ]
}

/// Makes the shapes of a column.
pub fn column_shapes(m: &mut BuildingModel, s: &ColumnSpec) -> ColumnShapes {
    let (c, d) = (s.order.canon(), s.diameter);
    let height = s.full_height();
    let mut parts = Vec::new();
    let foot = c.base * d;
    if c.base > 0.0 {
        let l = lods(
            scaled(base(s.order, 80), d),
            scaled(base(s.order, 36), d),
            scaled(base(s.order, 16), d),
            [150.0, 50.0],
        );
        parts.push((m.shape_lods(l, s.stuff), 0.0));
    }
    let shaft = height - foot - c.capital * d;
    let greek = s.order == Order::GreekDoric;
    let drums = (shaft / (d * if greek { 0.80 } else { 1.35 }))
        .round()
        .clamp(3.0, 14.0);
    let flutes = if s.fluted { c.flutes } else { 0 };
    let r_at = |y: f64| entasis(s.order, (y / shaft).clamp(0.0, 1.0)) * d * 0.5;
    let (stop, w) = (0.10 * d, 0.4 * TAU / f64::from(flutes.max(1)) * d * 0.5);
    let open = |y: f64| {
        if greek {
            return 1.0;
        }
        let e = (y.min(shaft - y) - stop).max(0.0);
        if e >= w {
            1.0
        } else {
            (1.0 - (1.0 - e / w).powi(2)).max(0.0).sqrt()
        }
    };
    for i in 0..drums as usize {
        let (y0, y1) = (shaft * i as f64 / drums, shaft * (i + 1) as f64 / drums);
        let wear = if s.stuff == Stuff::Stucco {
            0.0015
        } else {
            0.004
        };
        let mut ys = vec![y0, y0 + wear, y1 - wear, y1];
        ys.extend((1..4).map(|k| y0 + (y1 - y0) * f64::from(k) / 4.0));
        if !greek && flutes > 0 {
            for k in 0..=6 {
                let e = stop + w * (1.0 - (f64::from(k) / 6.0 * FRAC_PI_2).cos());
                ys.extend(
                    [e, shaft - e]
                        .into_iter()
                        .filter(|e| *e > y0 + wear && *e < y1 - wear),
                );
            }
        }
        ys.sort_by(f64::total_cmp);
        let ring = |y: f64, steps: usize| -> Vec<DVec3> {
            let r = r_at(y) - if y == y0 || y == y1 { wear } else { 0.0 };
            if flutes == 0 || steps == 0 {
                let n = [20, 28, 0, 0, 40, 0, 0, 0, 72][steps];
                let r = if flutes > 0 { r * 0.985 } else { r };
                (0..n)
                    .map(|k| {
                        let a = TAU * k as f64 / n as f64;
                        v3(r * a.cos(), y - y0, -r * a.sin())
                    })
                    .collect()
            } else {
                fluted_ring(r, y - y0, flutes, greek, open(y), steps)
            }
        };
        let make = |ys: &[f64], steps: usize| {
            let rows: Vec<Vec<DVec3>> = ys.iter().map(|&y| ring(y, steps)).collect();
            let mut m = skin(&rows, true);
            join(&mut m, &fan_lid(&rows[0], -DVec3::Y));
            join(&mut m, &fan_lid(&rows[rows.len() - 1], DVec3::Y));
            m
        };
        let l = lods(make(&ys, 8), make(&ys, 4), make(&[y0, y1], 0), [80.0, 14.0]);
        parts.push((m.shape_lods(l, s.stuff), foot + y0));
    }
    let cap = |q| scaled(capital(s.order, s.swag, q), d);
    parts.push((
        m.shape_lods(lods(cap(2), cap(1), cap(0), [80.0, 22.0]), s.stuff),
        height - c.capital * d,
    ));
    ColumnShapes {
        parts,
        height,
        neck: d * 0.5 * c.top,
    }
}

/// Stands a column with its foot at `at`, turned by `yaw`. Returns the pieces from the foot up.
pub fn stand_column(
    m: &mut BuildingModel,
    c: &ColumnShapes,
    at: DVec3,
    yaw: f64,
    scale: DVec3,
) -> Vec<u32> {
    let turn = DMat3::from_rotation_y(yaw);
    c.parts
        .iter()
        .map(|&(s, y)| m.place(s, at + DVec3::Y * y * scale.y, turn, scale))
        .collect()
}

/// Flat column against a wall: base, shaft blocks and capital as three shapes. The wall face is
/// Z = 0; the pilaster is `width` wide and stands out by `out`.
pub fn pilaster_shapes(
    m: &mut BuildingModel,
    s: &ColumnSpec,
    width: f64,
    out: f64,
) -> ColumnShapes {
    let c = s.order.canon();
    let d = width;
    let height = s.full_height();
    let block = |half: f64, front: f64, p: &[DVec2]| -> PieceMesh {
        // three sides run round, the back stays on the wall
        let path = [
            v3(-half, 0.0, -0.02),
            v3(-half, 0.0, front),
            v3(half, 0.0, front),
            v3(half, 0.0, -0.02),
        ];
        let o = [
            v3(-1.0, 0.0, 0.0),
            v3(-1.0, 0.0, 1.0),
            v3(1.0, 0.0, 1.0),
            v3(1.0, 0.0, 0.0),
        ];
        let f: Vec<Frame> = path
            .iter()
            .zip(o)
            .map(|(&at, out)| Frame {
                at,
                out,
                up: DVec3::Y,
            })
            .collect();
        let rows: Vec<Vec<DVec3>> = p
            .iter()
            .map(|p| f.iter().map(|f| f.at + f.out * p.x + f.up * p.y).collect())
            .collect();
        let mut m = skin(&rows, false);
        join(&mut m, &lid(&rows[0], -DVec3::Y));
        join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
        m
    };
    let hb = c.base * d * 0.9;
    let mut p = vec![
        v2(0.10 * d, 0.0),
        v2(0.10 * d, hb * 0.33),
        v2(0.06 * d, hb * 0.335),
    ];
    p.extend(round(0.035 * d, hb * 0.34, hb * 0.58));
    p.extend([
        v2(0.04 * d, hb * 0.60),
        v2(0.025 * d, hb * 0.68),
        v2(0.04 * d, hb * 0.76),
    ]);
    p.extend(round(0.02 * d, hb * 0.77, hb * 0.92));
    p.extend([
        v2(0.025 * d, hb * 0.94),
        v2(0.025 * d, hb * 0.97),
        v2(0.0, hb),
    ]);
    let mut parts = vec![(m.shape(block(d * 0.5, out, &p), s.stuff), 0.0)];
    let hc = c.capital * d;
    let shaft = height - hb - hc;
    let n = (shaft / (1.6 * d)).round().max(1.0);
    let sh = block(d * 0.5, out, &worn(0.0, shaft / n, 0.003));
    let sh = m.shape(sh, s.stuff);
    for i in 0..n as usize {
        parts.push((sh, hb + shaft * i as f64 / n));
    }
    let cap = |q: usize| {
        let mut k = PieceMesh::default();
        match s.order {
            Order::Ionic => {
                k = block(
                    0.5,
                    0.0,
                    &[
                        v2(0.0, 0.0),
                        v2(0.0, 0.13),
                        v2(0.02, 0.135),
                        v2(0.02, 0.17),
                        v2(0.0, 0.18),
                        v2(0.0, 0.20),
                        v2(0.045, 0.30),
                        v2(0.045, 0.425),
                    ],
                );
                let bend = |p: DVec3| v3(p.x, p.y, p.z + 0.06);
                join(&mut k, &ionic_face(0.475, 0.175, 0.25, q, s.swag, &bend));
                let mut a = vec![v2(0.10, 0.425)];
                a.extend(quarter(v2(0.10, 0.425), v2(0.14, 0.465), true));
                a.extend([v2(0.15, 0.468), v2(0.15, 0.494), v2(0.144, 0.5)]);
                join(&mut k, &block(0.60, -0.04, &a));
                if q > 0 {
                    for i in 0..7 {
                        join(
                            &mut k,
                            &ball(
                                v3(-0.36 + 0.12 * f64::from(i), 0.25, 0.025),
                                v3(0.047, 0.055, 0.03),
                                if q > 1 { 8 } else { 4 },
                            ),
                        );
                    }
                }
            }
            Order::Corinthian | Order::Composite => {
                k = block(
                    0.5,
                    0.0,
                    &[
                        v2(0.0, 0.0),
                        v2(0.02, 0.01),
                        v2(0.02, 0.04),
                        v2(0.0, 0.05),
                        v2(0.0, 0.7),
                        v2(0.06, 0.98),
                        v2(0.06, 1.02),
                    ],
                );
                let flat = |_: f64| 40.0;
                for (h, xs) in [(0.76, vec![-0.25, 0.25]), (0.40, vec![-0.40, 0.0, 0.40])] {
                    for x in xs {
                        join(
                            &mut k,
                            &crate::building_trim::shifted(
                                acanthus(h, 0.19, &flat, 0.0, q),
                                v3(x, 0.045, -40.0),
                            ),
                        );
                    }
                }
                let mut a = vec![v2(0.10, 1.018)];
                a.extend(quarter(v2(0.10, 1.018), v2(0.16, 1.10), true));
                a.extend([v2(0.16, 1.15), v2(0.15, c.capital)]);
                join(&mut k, &block(0.60, -0.03, &a));
                let big = stalk(
                    &spiral_stalk(
                        v2(0.05, 0.55),
                        v2(0.12, 0.93),
                        v2(0.44, 0.885),
                        0.11,
                        1.6,
                        q,
                    ),
                    0.07,
                    0.03,
                );
                let side = spun(&big, FRAC_PI_2);
                join(
                    &mut k,
                    &crate::building_trim::shifted(side.clone(), v3(0.0, 0.0, 0.10)),
                );
                join(
                    &mut k,
                    &crate::building_trim::shifted(mirrored(side), v3(0.0, 0.0, 0.10)),
                );
            }
            _ => {
                let mut a = vec![v2(0.0, 0.0), v2(0.0, 0.02)];
                a.extend(round(0.01, 0.02, 0.07));
                a.extend([
                    v2(0.0, 0.075),
                    v2(0.0, 0.18),
                    v2(0.03, 0.18),
                    v2(0.03, 0.21),
                ]);
                a.extend(quarter(v2(0.03, 0.21), v2(0.10, 0.33), true));
                a.extend([
                    v2(0.11, 0.335),
                    v2(0.11, 0.45),
                    v2(0.14, 0.48),
                    v2(0.14, c.capital),
                ]);
                join(&mut k, &block(0.5, 0.0, &a));
            }
        }
        let k = crate::building_trim::shifted(k, v3(0.0, 0.0, out / d));
        scaled(k, d)
    };
    parts.push((
        m.shape_lods(lods(cap(2), cap(1), cap(0), [80.0, 22.0]), s.stuff),
        height - hc,
    ));
    ColumnShapes {
        parts,
        height,
        neck: d * 0.5,
    }
}

/// Plain block used where a shape is wanted by corners.
pub(crate) fn cube(half: DVec3, bevel: f64) -> PieceMesh {
    soft_box(-half, half, bevel)
}
