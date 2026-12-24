//! The honey bee with its left side opened: its muscles, or what lies behind
//! them.
//!
//! Its shell is its skeleton, so it is cut, not taken off. The chest is almost
//! all muscle: one set runs from front to back, the other from roof to floor,
//! and both move the wings only by bending the chest. No veins: one long heart
//! under the back pumps clear blood forward, and it washes round everything.
//! No lungs: silvery pipes bring air from holes in its sides. The honey crop
//! lies before the stomach. Placed after general anatomy of worker bees, not
//! after a dissection; the loops of the gut are one likely way to lie.
//! Millimetres, as in the portrait.

use crate::corner;
use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::trace::{Corner, Tri};
use bevy_math::{Vec3, vec3};
use foreplay_fauna::honey_bee::{RINGS, chest as shell, face, rear, skull};
use std::f32::consts::{PI, TAU};

/// Kinds of the inner parts, so that they do not clash with its own.
pub const SHIFT: u16 = 30;
const FLESH: Vec3 = vec3(0.47, 0.115, 0.070);
const AIR: Vec3 = vec3(0.66, 0.70, 0.72);
const BLOOD: Vec3 = vec3(0.44, 0.50, 0.24);
const CREAM: Vec3 = vec3(0.70, 0.60, 0.40);

/// How far a place lies in the opening, by the part of its shell.
pub fn gone_head(p: Vec3) -> f32 {
    (p.z - 0.42).min(face(p).y + 1.05)
}
pub fn gone_chest(p: Vec3) -> f32 {
    p.z.min(p.y + 1.12)
}
pub fn gone_rear(p: Vec3) -> f32 {
    p.z - 0.02
}

/// Cuts the opening out of a shell and gives what is left an inner face and a
/// rim, `wall` thick. New faces are of the kind `limb`.
pub fn cut(shell: &[Tri], gone: &dyn Fn(Vec3) -> f32, wall: f32, limb: u16) -> Vec<Tri> {
    let mut left = Vec::new();
    let mix = |a: &Corner, b: &Corner, t: f32| Corner {
        p: a.p.lerp(b.p, t),
        n: a.n.lerp(b.n, t).normalize_or(a.n),
        colour: a.colour.lerp(b.colour, t),
        uv: a.uv.lerp(b.uv, t),
    };
    let mut rim = Vec::new();
    for t in shell {
        let g = t.c.map(|c| gone(c.p));
        if g.iter().all(|&g| g <= 0.0) {
            left.push(*t);
            continue;
        }
        let (mut poly, mut edge) = (Vec::new(), Vec::new());
        for i in 0..3 {
            let j = (i + 1) % 3;
            if g[i] <= 0.0 {
                poly.push(t.c[i]);
            }
            if (g[i] <= 0.0) != (g[j] <= 0.0) {
                let c = mix(&t.c[i], &t.c[j], g[i] / (g[i] - g[j]));
                poly.push(c);
                edge.push(c);
            }
        }
        for k in 2..poly.len() {
            left.push(Tri {
                c: [poly[0], poly[k - 1], poly[k]],
                kind: t.kind,
            });
        }
        if let [a, b] = edge[..] {
            rim.push([a, b]);
        }
    }
    let inner = |c: &Corner| corner(c.p - c.n * wall, -c.n, vec3(0.34, 0.165, 0.065));
    for i in 0..left.len() {
        let c = left[i].c.map(|c| inner(&c));
        left.push(Tri { c, kind: limb });
    }
    for [a, b] in rim {
        let along = b.p - a.p;
        let n = along.cross(a.n).normalize_or(Vec3::Z);
        let n = if gone(a.p + n * 0.01) < gone(a.p) {
            -n
        } else {
            n
        };
        let q = [a.p, b.p, b.p - b.n * wall, a.p - a.n * wall]
            .map(|p| corner(p, n, vec3(0.30, 0.125, 0.040)));
        for k in [[0, 1, 2], [0, 2, 3]] {
            left.push(Tri {
                c: k.map(|i| q[i]),
                kind: limb,
            });
        }
    }
    left
}

/// In the hind body: `v` from waist to sting, up and left from its middle to
/// its shell, both from -1 to 1.
fn hind(v: f32, up: f32, left: f32) -> Vec3 {
    let (top, low) = (rear(0.0, v), rear(0.5, v));
    let mid = (top + low) * 0.5;
    mid + (top - mid) * up + vec3(0.0, 0.0, rear(0.25, v).z) * left
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

pub fn build(tris: &mut Vec<Tri>, deep: bool) {
    let mut own = Vec::new();
    let mut c = Clay {
        tris: &mut own,
        mm: 1.0,
    };
    chest(&mut c, deep);
    head(&mut c, deep);
    belly(&mut c, deep);
    if deep {
        organs(&mut c);
        air(&mut c);
        nerves(&mut c);
    }
    for t in &mut own {
        t.kind += SHIFT;
    }
    tris.append(&mut own);
}

/// From `p` along `way` to the inside of the chest's shell.
fn wall(p: Vec3, way: Vec3) -> Vec3 {
    let way = way.normalize();
    let mut q = p;
    for _ in 0..60 {
        let d = -shell(q) - 0.05;
        if d < 0.004 {
            break;
        }
        q += way * d * 0.7;
    }
    q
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
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        // From front to back: they arch the roof, and the wings go down.
        for i in 0..7 {
            for j in 0..2 {
                let (k, j) = (i as f32, j as f32);
                let (y, z) = (1.42 - 0.35 * k, (0.21 + 0.42 * j) * s);
                let mid = vec3(-0.1, y, z * 1.06);
                slab(
                    c,
                    FLESH * (0.92 + 0.12 * ((k + j) * 0.618).fract()),
                    [
                        wall(mid, vec3(1.0, -0.12, 0.0)),
                        mid + Vec3::Y * 0.04,
                        wall(mid, vec3(-1.0, -0.12, 0.0)),
                    ],
                    0.225,
                );
            }
        }
        // From roof to floor: they flatten it, and the wings go up.
        for i in 0..7 {
            let k = i as f32;
            let mid = vec3(
                1.22 - 0.42 * k,
                0.05,
                (1.34 - 0.055 * (k - 2.6).powi(2)) * s,
            );
            slab(
                c,
                FLESH * vec3(1.10, 0.92, 0.92) * (0.95 + 0.07 * (k % 2.0)),
                [
                    wall(mid, vec3(-0.06, 1.0, -0.34 * s)),
                    mid,
                    wall(mid, vec3(0.10, -1.0, -0.26 * s)),
                ],
                0.255,
            );
        }
        // Small ones steer: they pull at the root of a wing.
        for k in 0..4 {
            let t = k as f32;
            c.meat(
                FLESH * 1.25,
                &[
                    vec3(0.62 - 0.32 * t, 0.92, 1.55 * s),
                    vec3(0.66 - 0.30 * t, 0.45, 1.62 * s),
                    vec3(0.60 - 0.22 * t, -0.20, 1.52 * s),
                ],
                0.085,
            );
        }
    }
    // To the hips.
    for s in [-1.0f32, 1.0] {
        for x in [0.92f32, -0.08, -1.05] {
            for k in 0..3 {
                let k = k as f32 - 1.0;
                c.meat(
                    FLESH * 1.12,
                    &[
                        vec3(x + 0.20 * k - 0.1, -0.62, 0.42 * s),
                        vec3(x + 0.13 * k, -0.95, 0.64 * s),
                        vec3(x + 0.05 * k, -1.36, 0.74 * s),
                    ],
                    0.11,
                );
            }
        }
    }
}

fn head(c: &mut Clay, deep: bool) {
    let at = |x: f32, y: f32, z: f32| skull(vec3(x, y, z));
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        // A great fan closes the jaw.
        for i in 0..9 {
            let a = i as f32 / 8.0;
            let root = at(
                -0.42 + 0.10 * (a * PI).sin(),
                1.02 - 1.35 * a,
                (0.55 + 0.72 * (a * PI).sin()) * s,
            );
            c.meat(
                FLESH * (1.0 + 0.08 * (i % 2) as f32),
                &[
                    root,
                    root.lerp(at(0.12, -1.22, 0.70 * s), 0.45) + Vec3::Z * 0.06 * s,
                    at(0.12, -1.22, 0.70 * s),
                ],
                0.135,
            );
        }
        // And small ones turn the feeler.
        for k in 0..4 {
            let a = k as f32 / 4.0 * TAU;
            c.meat(
                FLESH * 1.2,
                &[
                    at(-0.10, 0.10 + 0.30 * a.sin(), (0.45 + 0.16 * a.cos()) * s),
                    at(0.32, 0.12 + 0.16 * a.sin(), (0.34 + 0.10 * a.cos()) * s),
                    at(0.70, 0.12 + 0.06 * a.sin(), (0.27 + 0.05 * a.cos()) * s),
                ],
                0.065,
            );
        }
    }
    if !deep {
        return;
    }
    let brain = vec3(0.70, 0.52, 0.40);
    let frame = |x: f32, y: f32, z: f32| {
        let o = skull(Vec3::ZERO);
        [
            skull(Vec3::X * x) - o,
            skull(Vec3::Y * y) - o,
            skull(Vec3::Z * z) - o,
        ]
    };
    c.egg(
        SOFT,
        brain,
        at(0.02, 0.46, 0.0),
        frame(0.34, 0.40, 0.62),
        0.05,
    );
    for s in [-1.0f32, 1.0] {
        // Two cups for memory on each side, and a berry for smell.
        for z in [0.20f32, 0.47] {
            c.egg(
                SOFT,
                vec3(0.62, 0.40, 0.34),
                at(0.0, 0.82, z * s),
                frame(0.21, 0.15, 0.13),
                0.05,
            );
        }
        for i in 0..42 {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 42.0;
            let a = i as f32 * 2.4;
            let r = (1.0 - y * y).sqrt();
            let d = vec3(a.cos() * r, y, a.sin() * r);
            c.egg(
                SOFT,
                vec3(0.72, 0.50, 0.30),
                at(0.34, 0.16, 0.24 * s) + d * 0.155,
                axes(0.042, 0.042, 0.042),
                0.0,
            );
        }
        // Behind the great eye the picture passes three layers.
        for (z, x, y, tint) in [
            (0.72f32, 0.13f32, 0.33f32, 0.96f32),
            (0.93, 0.15, 0.47, 1.10),
            (1.10, 0.13, 0.62, 0.84),
        ] {
            c.egg(
                SOFT,
                vec3(0.70, 0.48, 0.36) * tint,
                at(-0.04, 0.34, z * s),
                frame(x * 1.6, y, 0.075),
                0.03,
            );
        }
        // Nerves to feeler and jaw.
        for (to, size) in [
            (vec3(0.76, 0.12, 0.27), 0.050f32),
            (vec3(0.14, -1.20, 0.62), 0.035),
        ] {
            c.rod(
                SOFT,
                NERVE,
                &[
                    at(0.20, 0.10, 0.20 * s),
                    at(to.x * 0.6 + 0.1, to.y * 0.55, to.z * 0.9 * s),
                    at(to.x, to.y, to.z * s),
                ],
                |_| size,
            );
        }
        // Long strings of beads that make food for the brood.
        for k in 0..2 {
            let k = k as f32;
            for i in 0..56 {
                let t = i as f32 / 55.0;
                let a = t * TAU * 3.2 + 2.0 * k;
                let p = at(
                    -0.02 + 0.30 * a.cos() + 0.10 * k,
                    -0.10 - 0.92 * t + 0.10 * (a * 1.7).sin(),
                    (0.44 + 0.13 * a.sin() + 0.14 * k) * s,
                );
                c.egg(
                    SOFT,
                    CREAM * (0.95 + 0.1 * (a * 3.0).sin()),
                    p,
                    axes(0.058, 0.058, 0.058),
                    0.05,
                );
            }
        }
    }
    // The knot below the gullet, for the mouth.
    c.egg(
        SOFT,
        brain * 0.96,
        at(-0.12, -0.36, 0.0),
        frame(0.21, 0.24, 0.28),
        0.05,
    );
    for q in [
        vec3(0.40, 1.26, 0.0),
        vec3(0.21, 1.42, 0.25),
        vec3(0.21, 1.42, -0.25),
    ] {
        c.rod(
            SOFT,
            NERVE,
            &[
                at(0.02, 0.72, q.z * 0.4),
                at(0.12, 1.02, q.z * 0.8),
                skull(q),
            ],
            |t| 0.034 + 0.03 * t * t,
        );
    }
}

/// Thin muscles that draw the rings of the hind body into each other.
fn belly(c: &mut Clay, deep: bool) {
    for s in [-1.0f32, 1.0] {
        if deep && s > 0.0 {
            continue;
        }
        for k in 0..5 {
            let (a, b) = (RINGS[k].max(0.045), RINGS[k + 1]);
            for i in 0..26 {
                let u = 0.012 + 0.476 * i as f32 / 25.0;
                let u = if s > 0.0 { u } else { 1.0 - u };
                let at = |v: f32| {
                    let mid = (rear(0.0, v) + rear(0.5, v)) * 0.5;
                    mid + (rear(u, v) - mid) * 0.925
                };
                // Along the back and the belly straight, on the flank aslant.
                c.meat(
                    FLESH * (1.0 + 0.10 * ((i + k) % 2) as f32),
                    &[at(a + 0.004), at((a + b) * 0.5), at(b - 0.004)],
                    0.105 * (0.45 + 0.55 * (b * PI).sin().max(0.3)),
                );
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let gut = vec3(0.60, 0.33, 0.20);
    // Gullet: from the mouth between brain and knot, through the chest.
    c.rod(
        SOFT,
        gut,
        &[
            skull(vec3(0.20, -1.20, 0.0)),
            skull(vec3(0.16, -0.40, 0.0)),
            skull(vec3(-0.10, 0.02, 0.0)),
            vec3(2.10, -0.42, 0.0),
            vec3(1.20, -0.50, 0.0),
            vec3(0.0, -0.58, 0.0),
            vec3(-1.40, -0.52, 0.0),
            vec3(-2.30, -0.44, 0.0),
            hind(0.09, -0.05, 0.05),
            hind(0.13, -0.05, 0.05),
        ],
        |_| 0.075,
    );
    // The crop, full of nectar.
    c.egg(
        SOFT,
        vec3(0.72, 0.39, 0.070),
        hind(0.215, -0.14, 0.16),
        axes(0.92, 0.86, 0.90),
        0.03,
    );
    // The valve that keeps honey out of the stomach.
    c.rod(
        BONE,
        vec3(0.62, 0.40, 0.18),
        &[
            hind(0.29, -0.12, 0.30),
            hind(0.32, -0.08, 0.34),
            hind(0.345, -0.04, 0.36),
        ],
        |t| 0.16 + 0.05 * (t * PI).sin(),
    );
    // The stomach, ringed, in one loop.
    c.rod(
        SOFT,
        vec3(0.53, 0.27, 0.115),
        &[
            hind(0.34, -0.04, 0.36),
            hind(0.40, 0.16, 0.48),
            hind(0.50, 0.32, 0.46),
            hind(0.585, 0.12, 0.40),
            hind(0.575, -0.30, 0.42),
            hind(0.48, -0.46, 0.46),
            hind(0.40, -0.52, 0.30),
        ],
        |t| {
            0.43 * (1.0 - (2.0 * t - 1.0).abs().powi(10)).max(0.03).sqrt()
                * (1.0 - 0.16 * t)
                * (1.0 + 0.055 * (t * TAU * 17.0).cos())
        },
    );
    let end = hind(0.40, -0.52, 0.30);
    // A hundred fine tubes clean its blood; here a third of them.
    for i in 0..34 {
        let a = i as f32 * 2.4;
        let l = 0.5 + 0.5 * ((i as f32 * 0.618).fract());
        let line: Vec<Vec3> = (0..=9)
            .map(|j| {
                let t = j as f32 / 9.0;
                let v = 0.40 + 0.27 * t * l * a.cos() + 0.05 * t;
                let q = hind(
                    v,
                    -0.52 + t * (0.50 + 0.55 * a.sin()) + 0.12 * (t * 13.0 + a).sin(),
                    0.36 + (0.44 - 0.16 * t * t) * (t * 3.0).min(1.0)
                        + 0.05 * (t * 11.0 + a * 2.0).cos(),
                );
                end.lerp(q, (t * 5.0).min(1.0))
            })
            .collect();
        c.rod(SOFT, vec3(0.70, 0.60, 0.30), &line, |_| 0.018);
    }
    // The thin gut, and the wide last sack with its six pads.
    c.rod(
        SOFT,
        gut,
        &[
            end,
            hind(0.46, -0.72, 0.10),
            hind(0.58, -0.70, 0.16),
            hind(0.67, -0.30, 0.26),
            hind(0.72, 0.0, 0.18),
        ],
        |t| 0.125 * (1.0 + 0.10 * (t * 60.0).sin()),
    );
    let sack = [
        hind(0.70, 0.02, 0.16),
        hind(0.79, 0.10, 0.14),
        hind(0.89, 0.20, 0.10),
        hind(0.97, 0.30, 0.0),
    ];
    let wide = |t: f32| {
        0.52 * (1.0 - (2.0 * t - 0.85).abs().min(1.0).powi(3))
            .max(0.02)
            .sqrt()
            + 0.05
    };
    c.rod(SOFT, vec3(0.47, 0.25, 0.085), &sack, wide);
    for i in 0..6 {
        let a = i as f32 / 6.0 * TAU + 0.3;
        let out = Vec3::Y * a.sin() + Vec3::Z * a.cos();
        c.rod(
            SOFT,
            vec3(0.68, 0.52, 0.26),
            &[
                sack[0].lerp(sack[1], 0.75) + out * 0.47,
                sack[1] + vec3(-0.14, -0.05, 0.0) + out * 0.50,
                sack[1].lerp(sack[2], 0.55) + out * 0.45,
            ],
            |t| 0.062 * (t * PI).sin().max(0.05).sqrt(),
        );
    }
    // The heart under the back: five rooms, then one pipe to the head.
    let mut line: Vec<Vec3> = (0..=12)
        .map(|i| hind(0.90 - 0.80 * i as f32 / 12.0, 0.855, 0.0))
        .collect();
    c.rod(SOFT, BLOOD, &line, |t| {
        0.075 + 0.060 * (t * PI * 5.0).sin().abs().sqrt()
    });
    line = vec![
        hind(0.10, 0.84, 0.0),
        hind(0.05, 0.50, 0.0),
        vec3(-2.30, -0.26, 0.0),
        vec3(-1.75, 0.10, 0.0),
        vec3(-1.10, 0.92, 0.0),
        vec3(-0.20, 1.10, 0.0),
        vec3(0.90, 0.72, 0.0),
        vec3(1.55, -0.02, 0.0),
        vec3(2.10, -0.24, 0.0),
        skull(vec3(-0.18, 0.16, 0.0)),
    ];
    c.rod(SOFT, BLOOD, &line, |_| 0.062);
    // Pale fat along the back and the floor.
    for i in 0..70 {
        let t = (i as f32 * 0.618).fract();
        let v = 0.10 + 0.74 * i as f32 / 69.0;
        let up = if i % 3 == 0 { -0.80 } else { 0.76 };
        c.egg(
            SOFT,
            vec3(0.74, 0.66, 0.47),
            hind(v, up, -0.30 + 0.42 * t),
            axes(0.15, 0.085, 0.13),
            0.16,
        );
    }
    // Glands that sweat wax, on the floor of four rings.
    for k in 2..6 {
        let v = RINGS[k] * 0.55 + RINGS[k + 1] * 0.45;
        if v < 0.86 {
            c.egg(
                SOFT,
                vec3(0.78, 0.74, 0.62),
                hind(v, -0.905, 0.22),
                [
                    (hind(v + 0.04, -0.905, 0.0) - hind(v, -0.905, 0.0)) * 0.95,
                    Vec3::Y * 0.045,
                    Vec3::Z * 0.34,
                ],
                0.02,
            );
        }
    }
    // Sting: sack of venom, its long gland, the bulb, the lances.
    c.egg(
        SOFT,
        vec3(0.62, 0.66, 0.62),
        hind(0.865, -0.42, 0.10),
        [
            vec3(0.36, 0.22, 0.0),
            vec3(-0.11, 0.19, 0.0),
            Vec3::Z * 0.22,
        ],
        0.03,
    );
    let gland: Vec<Vec3> = (0..=16)
        .map(|i| {
            let t = i as f32 / 16.0;
            hind(
                0.83 - 0.11 * t,
                -0.50 - 0.10 * (t * 17.0).sin(),
                0.20 + 0.20 * (t * 13.0).sin(),
            )
        })
        .collect();
    c.rod(SOFT, CREAM, &gland, |_| 0.034);
    let (a, b) = (hind(0.90, -0.35, 0.0), hind(0.995, -0.2, 0.0));
    let on = (b - a).normalize();
    c.rod(
        BONE,
        vec3(0.20, 0.070, 0.020),
        &[a, a.lerp(b, 0.35), b, b + on * 0.55],
        |t| 0.125 * (1.0 - t).powf(1.3) + 0.012,
    );
    for s in [-1.0f32, 1.0] {
        c.rod(
            BONE,
            vec3(0.24, 0.090, 0.026),
            &[
                a + vec3(-0.05, 0.05, 0.04 * s),
                a + vec3(0.12, 0.26, 0.20 * s),
                a + vec3(-0.20, 0.36, 0.30 * s),
            ],
            |t| 0.05 + 0.05 * t,
        );
        // Spit glands in the chest.
        for i in 0..30 {
            let t = i as f32 / 29.0;
            let q = vec3(
                1.45 - 0.75 * t,
                -0.80 + 0.12 * (t * 23.0).sin(),
                (0.20 + 0.16 * (t * 31.0).cos()) * s,
            );
            c.egg(SOFT, CREAM * 1.05, q, axes(0.085, 0.055, 0.055), 0.08);
        }
    }
}

/// Silvery pipes and sacks of air.
fn air(c: &mut Clay) {
    let s = -1.0f32;
    // The great sack of the far flank, and small ones between the muscles.
    c.rod(
        SOFT,
        AIR,
        &[
            hind(0.10, 0.10, 0.45 * s),
            hind(0.24, 0.20, 0.62 * s),
            hind(0.42, 0.25, 0.66 * s),
            hind(0.62, 0.22, 0.62 * s),
            hind(0.78, 0.15, 0.50 * s),
        ],
        |t| 0.50 * (t * PI).sin().max(0.03).sqrt() * (1.0 + 0.06 * (t * 32.0).sin()),
    );
    c.rod(
        SOFT,
        AIR,
        &[
            hind(0.10, -0.10, 0.36 * s),
            vec3(-2.30, -0.52, -0.16),
            vec3(-1.60, -0.35, -0.24),
            vec3(-0.2, -0.40, -0.26),
            vec3(1.2, -0.42, -0.22),
            vec3(2.15, -0.46, -0.16),
            skull(vec3(-0.30, 0.1, -0.30)),
        ],
        |t| 0.12 + 0.025 * (t * 170.0).sin(),
    );
    for k in 0..5 {
        let v = RINGS[k + 1] - 0.05;
        // To a hole in the side of every ring, with branches to the gut.
        c.rod(
            SOFT,
            AIR,
            &[
                hind(v, -0.12, 0.93 * s),
                hind(v - 0.01, -0.05, 0.70 * s),
                hind(v - 0.02, 0.15, 0.55 * s),
            ],
            |_| 0.055,
        );
        for j in 0..4 {
            let a = j as f32 * 1.6 + k as f32;
            c.rod(
                SOFT,
                AIR,
                &[
                    hind(v - 0.02, 0.15, 0.40 * s),
                    hind(v - 0.03 + 0.03 * a.cos(), 0.35 + 0.28 * a.sin(), 0.02),
                    hind(v - 0.03 + 0.06 * a.cos(), 0.12 + 0.55 * a.sin(), 0.30),
                ],
                |t| 0.036 * (1.0 - 0.75 * t),
            );
        }
    }
    for k in 0..7 {
        let x = 1.2 - 0.42 * k as f32;
        c.rod(
            SOFT,
            AIR,
            &[
                vec3(x, -0.40, -0.24),
                vec3(x - 0.10, 0.15, -0.02),
                vec3(x - 0.05 + 0.1 * (k as f32 * 2.0).sin(), 0.80, 0.02),
            ],
            |t| 0.050 * (1.0 - 0.75 * t),
        );
    }
}

/// Two cords along the floor, tied in a knot for every part.
fn nerves(c: &mut Clay) {
    let mut line = vec![
        skull(vec3(-0.12, -0.36, 0.0)),
        vec3(2.15, -0.62, 0.0),
        vec3(1.30, -0.98, 0.0),
        vec3(0.40, -1.10, 0.0),
        vec3(-0.90, -1.08, 0.0),
        vec3(-1.90, -0.74, 0.0),
        vec3(-2.35, -0.60, 0.0),
    ];
    line.extend((0..=8).map(|i| hind(0.07 + 0.095 * i as f32, -0.80, 0.0)));
    for z in [0.055f32, -0.055] {
        let line: Vec<Vec3> = line.iter().map(|p| *p + Vec3::Z * z).collect();
        c.rod(SOFT, NERVE, &line, |_| 0.044);
    }
    let mut knots = vec![
        (vec3(1.15, -1.0, 0.0), 0.25f32),
        (vec3(-0.35, -1.08, 0.0), 0.36),
    ];
    knots.extend([0.22f32, 0.36, 0.51, 0.65, 0.77].map(|v| (hind(v, -0.80, 0.0), 0.135)));
    for (p, r) in knots {
        c.egg(
            SOFT,
            NERVE * 0.96,
            p,
            axes(r * 1.25, r * 0.62, r * 0.85),
            0.04,
        );
        for s in [-1.0f32, 1.0] {
            for k in 0..3 {
                let k = k as f32 - 1.0;
                c.rod(
                    SOFT,
                    NERVE,
                    &[
                        p + vec3(r * 0.8 * k, 0.0, r * 0.6 * s),
                        p + vec3(r * 1.5 * k, 0.02, (r * 0.8 + 0.22) * s),
                        p + vec3(r * 2.0 * k - 0.05, 0.10, (r + 0.52) * s),
                    ],
                    |t| 0.034 * (1.0 - 0.6 * t),
                );
            }
        }
    }
}
