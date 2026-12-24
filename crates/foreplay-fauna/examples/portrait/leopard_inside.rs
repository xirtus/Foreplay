//! The leopard shark without its skin: folded muscle, or with its left side
//! opened skeleton, gills, organs, vessels and nerves.
//!
//! It has no bone at all: skull, jaws, spine and fins are gristle, and no
//! ribs guard the belly. Fins stand on rods of gristle and fine horny rays.
//! Five gills each open by a slit of their own. No bladder of gas: a great
//! oily liver of two lobes holds it up. The gut is short, but its lining winds
//! through it like a stair, and a small finger at its end sheds salt. Placed
//! after what sharks have in common, not after a dissection of this one; the
//! number of turns and of the pieces of its spine is a guess.
//! Places are thousandths of its length.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi_inside::{Fillet, comb, fillet};
use crate::hummingbird_inside::{BONE, Clay, DEEP, RED, SOFT};
use crate::leopard::swim;
use crate::trace::Tri;
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec3};
use foreplay_fauna::leopard::{BALL, LOOK, fins, flank};
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

/// Gristle: cool and milky.
const PEARL: Vec3 = vec3(0.50, 0.53, 0.50);
const HORN: Vec3 = vec3(0.60, 0.45, 0.20);

fn w(x: f32, y: f32, z: f32) -> Vec3 {
    swim(vec3(x, y, z) * 0.001) * 1000.0
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// Top, bottom and half the width at every thousandth.
static SHAPE: LazyLock<Vec<[f32; 3]>> = LazyLock::new(|| {
    (0..=1000)
        .map(|i| {
            let x = (i as f32 * 0.001).clamp(0.001, 0.999);
            let at = |a: f32| flank(x, a, 1.0).0 * 1000.0;
            [at(1.0).y, at(0.0).y, at(0.5).z]
        })
        .collect()
});

fn section(x: f32) -> [f32; 3] {
    let x = x.clamp(0.0, 999.9);
    let (i, t) = (x as usize, x.fract());
    [0, 1, 2].map(|k| SHAPE[i][k] + (SHAPE[i + 1][k] - SHAPE[i][k]) * t)
}

fn wall(x: f32, s: f32, deep: f32) -> Vec3 {
    let [top, low, wide] = section(x);
    let deep = deep.min((top - low) * 0.2).min(wide * 0.5);
    let z = (wide - deep) * (1.0 - s * s).max(0.0).sqrt().powf(0.8);
    vec3(x, (top + low) * 0.5 + ((top - low) * 0.5 - deep) * s, z)
}

/// Height of the spine.
fn chord(x: f32) -> f32 {
    let [top, low, _] = section(x);
    low + (top - low) * (0.66 - 0.10 * smooth(500.0, 800.0, x))
}

pub fn build(tris: &mut Vec<Tri>, deep: bool) {
    let mut c = Clay { tris, mm: 0.001 };
    skeleton(&mut c);
    rays(&mut c, deep);
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        head(&mut c, s, open);
        if !open {
            fillet(
                &mut c,
                s,
                &Fillet {
                    wall: &wall,
                    high: &|x| section(x)[0] - section(x)[1],
                    swim,
                    from: &|s| 204.0 - 106.0 * smooth(0.12, 0.60, s) - 6.0 * smooth(-0.3, -0.9, s),
                    to: 972.0,
                    step: 9.2,
                    fold: 24.0,
                    deep: 2.2,
                    red: 4.6,
                    flesh: vec3(0.56, 0.215, 0.165),
                },
            );
        }
    }
    gills(&mut c, deep);
    if deep {
        organs(&mut c);
    }
}

fn skeleton(c: &mut Clay) {
    // Hourglasses of gristle with a plate on every joint.
    let count = 132;
    let (from, to) = (116.0f32, 984.0f32);
    for i in 0..count {
        let g = |t: f32| from + (to - from) * (i as f32 + t) / count as f32;
        let (a, b) = (g(0.03), g(0.94));
        let m = (a + b) * 0.5;
        let [top, low, _] = section(m);
        let y = chord(m);
        let thick = 5.4 * smooth(1000.0, 560.0, m).max(0.16) * smooth(80.0, 180.0, m).max(0.75);
        let (p, q) = (w(a, chord(a), 0.0), w(b, chord(b), 0.0));
        c.rod(BONE, PEARL, &[p, p.lerp(q, 0.5), q], |t| {
            thick * (0.66 + 0.34 * (2.0 * t - 1.0).powi(2))
        });
        let up = (top - y).min(24.0) * 0.42;
        c.rod(
            BONE,
            PEARL * 0.94,
            &[
                w(m - 1.0, y + thick * 0.6, 0.0),
                w(m + 1.0, y + up * 0.6, 0.0),
                w(m + 3.5, y + up, 0.0),
            ],
            |t| 2.6 * (1.0 - 0.6 * t) * smooth(1000.0, 700.0, m).max(0.35),
        );
        if m > 600.0 {
            let down = (y - low) * 0.62;
            c.rod(
                BONE,
                PEARL * 0.94,
                &[
                    w(m - 1.0, y - thick * 0.6, 0.0),
                    w(m + 2.0, y - down * 0.6, 0.0),
                    w(m + 5.0, y - down, 0.0),
                ],
                |t| 2.3 * (1.0 - 0.6 * t) * smooth(1000.0, 700.0, m).max(0.35),
            );
        }
    }
    for (dy, colour, thick) in [
        (7.0f32, NERVE, 1.9f32),
        (-7.5, ARTERY, 2.3),
        (-11.5, VEIN, 2.3),
    ] {
        let line: Vec<Vec3> = (0..=30)
            .map(|i| {
                let x = 122.0 + 820.0 * i as f32 / 30.0;
                w(x, chord(x) + dy * smooth(1000.0, 600.0, x).max(0.3), 0.0)
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| thick * (1.0 - 0.7 * t));
    }
}

/// Fins: rods of gristle at the root, horny rays to the rim.
fn rays(c: &mut Clay, deep: bool) {
    let mut own = 0;
    fins(|side, f| {
        let me = own;
        own += 1;
        if deep && side == Some(1.0) && me == 4 {
            // The near breast fin would hide the heart.
            return;
        }
        let at = |u: f32, v: f32| swim((f.at(1.0, u, v) + f.at(-1.0, u, v)) * 0.5) * 1000.0;
        if me == 3 {
            for i in 0..70 {
                let v = 0.02 + 0.95 * i as f32 / 69.0;
                c.rod(BONE, HORN, &[at(0.04, v), at(0.5, v), at(0.97, v)], |t| {
                    1.0 - 0.75 * t
                });
            }
            return;
        }
        let size = at(0.0, 0.0).distance(at(1.0, 0.0));
        let n = (size / 7.0).round().clamp(9.0, 24.0);
        for i in 0..n as usize {
            let u = 0.03 + 0.91 * (i as f32 + 0.5) / n;
            let end = 0.40 + 0.16 * (u * PI).sin();
            let r = size / n * 0.40;
            // Two or three rods in a row, wide blocks at the very root.
            for (a, b) in [(-0.10f32, 0.10f32), (0.115, 0.32), (0.335, end)] {
                c.bone(at(u, a.max(0.0)), at(u, b), r * (1.1 - 0.7 * b));
                let f = c.tris.len() - 20 * 70 * 2;
                for t in &mut c.tris[f..] {
                    for v in &mut t.c {
                        v.colour = PEARL;
                    }
                }
            }
        }
        for i in 0..(n as usize * 5) {
            let u = 0.02 + 0.95 * (i as f32 + 0.5) / (5.0 * n);
            let from = 0.36 + 0.16 * (u * PI).sin();
            let way = [at(u, from), at(u, from * 0.5 + 0.48), at(u, 0.975)];
            c.rod(BONE, HORN, &way, |t| size / n * 0.13 * (1.0 - 0.7 * t));
        }
        // What raises and bends it.
        for i in 0..n as usize {
            let u = 0.04 + 0.90 * (i as f32 + 0.5) / n;
            for face in [1.0f32, -1.0] {
                let q = |v: f32, lift: f32| {
                    let p = f.at(face, u, v);
                    swim(p + f.out * face * lift) * 1000.0
                };
                if deep && face > 0.0 && side.is_none() {
                    continue;
                }
                c.meat(
                    RED * 1.4,
                    &[q(0.0, 0.002), q(0.16, 0.0024), q(0.40, 0.0)],
                    size / n * 0.62,
                );
            }
        }
    });
    // The bars that carry the pairs.
    for s in [1.0f32, -1.0] {
        c.rod(
            BONE,
            PEARL,
            &[
                w(222.0, 14.0, 40.0 * s),
                w(204.0, -10.0, 46.0 * s),
                w(196.0, -31.0, 34.0 * s),
                w(190.0, -42.0, 0.0),
            ],
            |t| 3.2 + 2.6 * (t * PI).sin(),
        );
        c.rod(
            BONE,
            PEARL,
            &[
                w(541.0, -22.0, 15.0 * s),
                w(539.0, -27.0, 9.0 * s),
                w(538.0, -29.0, 0.0),
            ],
            |_| 3.0,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Clay, s: f32, open: bool) {
    let at = |x: f32, y: f32, z: f32| w(x, y, z * s);
    let eye = LOOK * 1000.0;
    // A box round the brain in one piece, hollowed for the eyes.
    let case = |u: f32, v: f32| {
        let x = 34.0 + 86.0 * u;
        let a = PI * v;
        let hollow = (-((x - eye.x) / 13.0).powi(2)).exp();
        let round = (4.0 * u * (1.0 - u)).max(0.0).powf(0.28);
        let wide = (25.0 - 13.0 * hollow * a.sin() + 7.0 * smooth(74.0, 96.0, x)) * round;
        let brow = 5.0 * hollow * (-((v - 0.24) / 0.10).powi(2)).exp();
        let y = 17.0 + 4.0 * smooth(40.0, 110.0, x) + 14.0 * a.cos() * round;
        at(x, y, (wide + brow) * a.sin().max(0.0).powf(0.6)) * 0.001
    };
    sheet(c.tris, BONE, 120, 80, |u, v| {
        let n = bent(case, u.clamp(0.004, 0.996), v.clamp(0.004, 0.996));
        let n = if n.dot(case(u, v) - at(76.0, 18.0, 0.0) * 0.001) < 0.0 {
            -n
        } else {
            n
        };
        corner(case(u, v), n, PEARL)
    });
    // Three thin struts of the snout, and the cup of the nose.
    c.rod(
        BONE,
        PEARL,
        &[at(44.0, 21.0, 12.0), at(24.0, 14.0, 7.0), at(8.0, 5.0, 0.0)],
        |t| 2.4 - t,
    );
    c.rod(
        BONE,
        PEARL,
        &[at(44.0, 4.0, 0.0), at(24.0, 2.0, 0.0), at(8.0, 3.0, 0.0)],
        |t| 2.6 - t,
    );
    c.egg(BONE, PEARL, at(30.0, -2.0, 18.0), axes(9.0, 6.5, 8.0), 0.05);
    // Jaws hang free under the skull, on the bar behind them.
    c.rod(
        BONE,
        PEARL,
        &[
            at(45.0, -13.0, 0.0),
            at(52.0, -12.0, 17.0),
            at(72.0, -9.0, 28.0),
            at(97.0, -10.0, 33.0),
        ],
        |t| 3.6 + 3.2 * (t * PI).sin(),
    );
    c.rod(
        BONE,
        PEARL,
        &[
            at(49.0, -23.0, 0.0),
            at(56.0, -23.0, 16.0),
            at(76.0, -22.0, 28.0),
            at(98.0, -16.0, 33.0),
        ],
        |t| 3.6 + 3.6 * (t * PI).sin(),
    );
    c.bone(at(98.0, 14.0, 29.0), at(101.0, -13.0, 35.0), 5.0);
    c.rod(
        BONE,
        PEARL,
        &[
            at(101.0, -15.0, 34.0),
            at(86.0, -30.0, 20.0),
            at(82.0, -33.0, 0.0),
        ],
        |_| 3.2,
    );
    // Small teeth in close rows like cobbles, a new row always coming.
    for (y, up) in [(-16.0f32, 1.0f32), (-20.0, -1.0)] {
        for i in 0..20 {
            let t = (i as f32 + 0.5) / 20.0;
            for row in 0..3 {
                let row = row as f32;
                let x = 46.0 + 26.0 * t.powf(1.9) + 1.6 * row;
                let z = 26.0 * t.powf(0.75);
                let y = y + up * (row * 0.7 + 3.4 * t * t);
                c.egg(
                    BONE,
                    vec3(0.74, 0.72, 0.64),
                    at(x, y, z),
                    axes(0.8, 1.7, 0.75),
                    0.0,
                );
            }
        }
    }
    // Eye muscles and its nerve.
    for k in 0..4 {
        let a = k as f32 / 4.0 * TAU + 0.6;
        let r = BALL * 1000.0 * 0.75;
        c.meat(
            RED * 1.3,
            &[
                at(76.0, 12.0, 14.0),
                at(68.0 + r * 0.5 * a.cos(), 10.0 + r * 0.6 * a.sin(), 27.0),
                at(eye.x + r * a.cos(), eye.y + r * a.sin(), 37.0),
            ],
            2.4,
        );
    }
    c.rod(
        SOFT,
        NERVE,
        &[
            at(62.0, 9.0, 34.0),
            at(72.0, 12.0, 20.0),
            at(80.0, 17.0, 6.0),
        ],
        |_| 1.6,
    );
    // Shutters of the jaw.
    for k in 0..7 {
        let t = k as f32 / 6.0;
        c.meat(
            if k % 3 == 1 { DEEP * 1.5 } else { RED * 1.35 },
            &[
                at(76.0 + 24.0 * t, 8.0 - 3.0 * t, 33.0 + 5.0 * t),
                at(80.0 + 20.0 * t, -9.0, 41.0 + 3.0 * t),
                at(74.0 + 22.0 * t, -26.0 + 3.0 * t, 30.0 + 4.0 * t),
            ],
            5.0,
        );
    }
    if open {
        return;
    }
    // Lifters of head and gills.
    for k in 0..5 {
        let k = k as f32;
        c.meat(
            RED * (1.2 + 0.04 * k),
            &[
                at(100.0 + 3.0 * k, 26.0 - 3.0 * k, 30.0 + 2.0 * k),
                at(124.0, 23.0 - 3.6 * k, 45.0),
                at(158.0, 24.0 - 4.0 * k, 47.0),
            ],
            4.0,
        );
    }
    for k in 0..5 {
        let z = 3.0 + 6.0 * k as f32;
        c.meat(
            DEEP * 1.5,
            &[
                at(74.0, -28.0, z),
                at(130.0, -36.0, z * 1.1),
                at(192.0, -39.0, z),
            ],
            5.0,
        );
    }
}

/// Five gills a side, each with a slit of its own.
fn gills(c: &mut Clay, deep: bool) {
    // The wide pale throat between them.
    c.rod(
        SOFT,
        vec3(0.62, 0.27, 0.22),
        &[
            w(62.0, -14.0, 0.0),
            w(110.0, -12.0, 0.0),
            w(170.0, -10.0, 0.0),
            w(214.0, -8.0, 0.0),
        ],
        |t| 15.0 - 5.0 * t,
    );
    for s in [1.0f32, -1.0] {
        for k in (0..5).rev() {
            let k = k as f32;
            let x = 119.0 + 13.5 * k;
            let z = 36.0 - 1.5 * k;
            let arch = Bow::new(&[
                w(x + 2.0, 15.0, (z - 14.0) * s),
                w(x + 8.0, 6.0, (z - 4.0) * s),
                w(x + 9.0, -8.0, z * s),
                w(x + 5.0, -22.0, (z - 6.0) * s),
                w(x - 5.0, -32.0, (z - 22.0) * s),
            ]);
            let line: Vec<Vec3> = (0..=16).map(|i| arch.at(i as f32 / 16.0)).collect();
            c.rod(BONE, PEARL, &line, |_| 1.9);
            if deep && s > 0.0 {
                comb(c, &arch, 76, 15.0, 0.46);
            } else {
                // Muscle that squeezes the pouch, a slit before each.
                for j in 0..3 {
                    let j = j as f32;
                    let line: Vec<Vec3> = [
                        (x + 9.0 + 3.6 * j, 17.0, 40.0),
                        (x + 14.0 + 3.6 * j, 2.0, 48.0),
                        (x + 14.0 + 3.6 * j, -16.0, 45.0),
                        (x + 7.0 + 3.6 * j, -33.0, 28.0),
                    ]
                    .map(|(x, y, z)| w(x, y, z * s))
                    .to_vec();
                    c.meat(RED * (1.15 + 0.1 * j), &line, 2.4);
                }
            }
            c.rod(
                SOFT,
                VEIN * 1.3,
                &[
                    w(182.0 - 3.0 * k, -33.0, 0.0),
                    w(x + 14.0, -35.0, 10.0 * s),
                    line[15],
                ],
                |_| 1.3,
            );
        }
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let gut = vec3(0.60, 0.31, 0.22);
    // Heart: sack, chamber, and the ringed cone before it.
    c.egg(
        SOFT,
        vec3(0.23, 0.022, 0.034),
        w(204.0, -26.0, 5.0),
        axes(10.0, 6.5, 14.0),
        0.09,
    );
    c.egg(
        SOFT,
        vec3(0.40, 0.024, 0.022),
        w(199.0, -34.0, 6.0),
        axes(9.5, 6.0, 11.0),
        0.05,
    );
    c.rod(
        SOFT,
        vec3(0.56, 0.20, 0.16),
        &[
            w(193.0, -34.0, 3.0),
            w(180.0, -34.5, 0.0),
            w(130.0, -34.0, 0.0),
        ],
        |t| 3.8 - 2.0 * t,
    );
    // Two long lobes of liver, full of oil.
    for (z, end, lift) in [(26.0f32, 505.0f32, 0.0f32), (-24.0, 520.0, 4.0)] {
        let line: Vec<Vec3> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                let x = 218.0 + (end - 218.0) * t;
                w(
                    x,
                    -13.0 + lift - 14.0 * (t * PI).sin(),
                    z * (0.8 + 0.3 * (t * PI).sin()),
                )
            })
            .collect();
        c.rod(SOFT, vec3(0.50, 0.33, 0.17), &line, |t| {
            16.5 * (1.0 - (1.6 * t - 0.6).abs().min(1.0).powi(3))
                .max(0.01)
                .sqrt()
                * (1.0 - 0.42 * t)
                * (1.0 + 0.02 * (t * 31.0).sin())
        });
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        w(300.0, -8.0, 37.0),
        [vec3(12.0, 2.0, 0.0), vec3(-0.5, 3.6, 0.0), Vec3::Z * 3.6],
        0.02,
    );
    // Stomach: a J, wide and then narrow, turning forward again.
    c.rod(
        SOFT,
        gut,
        &[
            w(214.0, -6.0, 0.0),
            w(270.0, 2.0, 6.0),
            w(340.0, 4.0, 14.0),
            w(410.0, -2.0, 20.0),
            w(446.0, -14.0, 23.0),
            w(436.0, -27.0, 24.0),
            w(404.0, -28.0, 22.0),
        ],
        |t| 13.0 * smooth(-0.25, 0.25, t) * (1.0 - 0.66 * smooth(0.55, 0.85, t)),
    );
    c.rod(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        &[
            w(414.0, 9.0, 27.0),
            w(450.0, 0.0, 32.0),
            w(458.0, -20.0, 32.0),
        ],
        |t| 4.6 * (t * PI).sin().max(0.05).sqrt(),
    );
    c.rod(
        SOFT,
        vec3(0.66, 0.44, 0.28),
        &[
            w(396.0, -34.0, 28.0),
            w(424.0, -36.0, 30.0),
            w(446.0, -30.0, 30.0),
        ],
        |t| 3.0 * (t * PI).sin().max(0.05).sqrt() * (1.0 + 0.12 * (t * 40.0).sin()),
    );
    // The gut cut open: its lining climbs round a stair of ten turns.
    let core = |t: f32| w(462.0 + 98.0 * t, -16.0 - 2.0 * (t * PI).sin(), 16.0);
    let wide = |t: f32| 14.5 * smooth(-0.08, 0.12, t) * smooth(1.10, 0.80, t);
    let shell = |u: f32, v: f32| {
        let a = PI * (0.42 + 1.16 * v);
        (core(u) + (Vec3::Y * a.sin() + Vec3::Z * a.cos()) * (wide(u) + 0.8)) * 0.001
    };
    sheet(c.tris, SOFT, 120, 60, |u, v| {
        let n = bent(shell, u.clamp(0.003, 0.997), v.clamp(0.003, 0.997));
        let n = if n.dot(shell(u, v) - core(u) * 0.001) > 0.0 {
            -n
        } else {
            n
        };
        corner(shell(u, v), n, gut * 0.9)
    });
    let stair = |u: f32, v: f32| {
        let a = u * TAU * 10.0;
        let lean = 3.4 * (1.0 - v);
        let out = Vec3::Y * a.sin() + Vec3::Z * a.cos();
        (core(u) + out * wide(u) * v.max(0.03) + Vec3::X * lean) * 0.001
    };
    for face in [1.0f32, -1.0] {
        sheet(c.tris, SOFT, 900, 24, |u, v| {
            let n = bent(stair, u.clamp(0.001, 0.999), v.clamp(0.02, 0.98));
            let n = if n.x * face < 0.0 { -n } else { n };
            let p = stair(u, v) + n * 0.0004;
            corner(
                p,
                n,
                vec3(0.68, 0.30, 0.22) * (0.84 + 0.16 * (v * 9.0).sin().abs()),
            )
        });
    }
    c.rod(
        SOFT,
        gut * 0.85,
        &[
            w(558.0, -16.0, 15.0),
            w(576.0, -20.0, 8.0),
            w(590.0, -32.0, 0.0),
        ],
        |t| 5.4 - 2.4 * t,
    );
    // The finger that sheds salt.
    c.rod(
        SOFT,
        vec3(0.45, 0.10, 0.075),
        &[
            w(566.0, -14.0, 13.0),
            w(554.0, -3.0, 16.0),
            w(534.0, 1.0, 17.0),
        ],
        |t| 1.0 + 2.8 * smooth(0.2, 0.5, t) * (1.0 - t.powi(8)).max(0.02).sqrt(),
    );
    // Kidneys: long bands along the roof.
    for s in [1.0f32, -1.0] {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let x = 236.0 + 340.0 * i as f32 / 16.0;
                w(x, chord(x) - 10.0, 8.5 * s)
            })
            .collect();
        c.rod(SOFT, vec3(0.20, 0.024, 0.022), &line, |t| {
            1.6 + 2.8 * t + 0.4 * (t * 90.0).sin()
        });
    }
    for (o, colour) in [(0.0f32, ARTERY), (3.0, VEIN)] {
        c.rod(
            SOFT,
            colour,
            &[
                w(300.0 + o, chord(300.0) - 8.0, 2.0),
                w(330.0 + o, 14.0, 25.0),
                w(400.0, 7.0 + o, 33.0),
                w(470.0, -1.0 + o, 26.0),
                w(550.0, -2.0 + o, 21.0),
            ],
            |t| 1.6 - 0.9 * t,
        );
    }
    // Brain with its large lobes for smell.
    let brain = vec3(0.66, 0.46, 0.38);
    for s in [1.0f32, -1.0] {
        c.rod(
            SOFT,
            NERVE,
            &[
                w(122.0, 18.0, 6.0 * s),
                w(150.0, 21.0, 22.0 * s),
                w(240.0, 14.0, 34.0 * s),
            ],
            |t| 1.3 - 0.8 * t,
        );
        c.egg(
            SOFT,
            brain,
            w(40.0, 4.0, 15.0 * s),
            axes(5.0, 4.0, 5.0),
            0.05,
        );
    }
}
