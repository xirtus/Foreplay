// SPDX-License-Identifier: MPL-2.0
//! Joiner's and cabinet maker's shapes: swept curves, moulded tops, turned legs, scrolls, and
//! the chairs, tables and stair parts made of them.

use crate::dress::{WHITE, plate};
use crate::look::Look;
use crate::mesh::{P, Pen};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

type C = [f32; 3];
pub(crate) const BRASS: C = [0.62, 0.44, 0.20];

/// Smooth curve through points (Catmull-Rom), `n` steps between each two.
pub(crate) fn curve(points: &[Vec3], n: usize) -> Vec<Vec3> {
    let at = |i: isize| points[i.clamp(0, points.len() as isize - 1) as usize];
    let mut out = Vec::new();
    for i in 0..points.len() as isize - 1 {
        let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
        for k in 0..n {
            let t = k as f32 / n as f32;
            out.push(
                0.5 * (2.0 * b
                    + (c - a) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (3.0 * b - a - 3.0 * c + d) * t * t * t),
            );
        }
    }
    out.push(at(points.len() as isize - 1));
    out
}

/// A bent bar: an oval of half sizes `size(t)` (sideways, upwards) carried along `path`.
/// `square` 2 gives an oval section, 6 nearly a rectangle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sweep(
    p: &mut Pen,
    look: Look,
    color: C,
    path: &[Vec3],
    up: Vec3,
    square: f32,
    sides: u32,
    size: impl Fn(f32) -> P,
) {
    let n = path.len();
    if n < 2 {
        return;
    }
    let piece = p.begin(look, color);
    let mut along = vec![0.0f32; n];
    for i in 1..n {
        along[i] = along[i - 1] + path[i].distance(path[i - 1]);
    }
    let all = along[n - 1].max(1e-6);
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
    let mut flat: Vec<Vec<P>> = Vec::with_capacity(n);
    let mut side = Vec3::ZERO;
    for i in 0..n {
        let t = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::X);
        let s = up.cross(t);
        side = if s.length_squared() > 1e-3 {
            s.normalize()
        } else {
            side.normalize_or(t.any_orthonormal_vector())
        };
        let over = t.cross(side);
        let h = size(along[i] / all);
        let ring: Vec<P> = (0..sides)
            .map(|k| {
                let a = (k as f32 + 0.5) / sides as f32 * TAU;
                let e = |v: f32| v.signum() * v.abs().powf(2.0 / square);
                [h[0] * e(a.cos()), h[1] * e(a.sin())]
            })
            .collect();
        rings.push(
            ring.iter()
                .map(|q| path[i] + side * q[0] + over * q[1])
                .collect(),
        );
        flat.push(ring);
    }
    let m = sides as usize;
    let first = p.mesh.positions.len() as u32;
    for i in 0..n {
        for k in 0..m {
            let round = rings[i][(k + 1) % m] - rings[i][(k + m - 1) % m];
            let on = rings[(i + 1).min(n - 1)][k] - rings[i.saturating_sub(1)][k];
            let q = flat[i][k];
            p.vertex(
                rings[i][k],
                round.cross(on).normalize_or(Vec3::Z),
                Vec3::new(along[i] - all / 2.0, q[0], q[1]),
            );
        }
    }
    for i in 0..n as u32 - 1 {
        for k in 0..sides {
            let j = (k + 1) % sides;
            let (a, b) = (first + i * sides, first + (i + 1) * sides);
            p.quad(piece, [a + k, a + j, b + j, b + k]);
        }
    }
    for (i, back) in [(0, true), (n - 1, false)] {
        let m0 = rings[i].iter().sum::<Vec3>() / m as f32;
        let t = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::X)
            * if back { -1.0 } else { 1.0 };
        let l = Vec3::X * (along[i] - all / 2.0);
        let c = p.vertex(m0, t, l);
        let ids: Vec<u32> = rings[i]
            .iter()
            .zip(&flat[i])
            .map(|(q, f)| p.vertex(*q, t, l + Vec3::new(0.0, f[0], f[1])))
            .collect();
        for k in 0..m {
            let j = (k + 1) % m;
            p.tri(
                piece,
                if back {
                    [c, ids[j], ids[k]]
                } else {
                    [c, ids[k], ids[j]]
                },
            );
        }
    }
}

/// A top with rounded corners and a moulded edge. `edge` runs from the bottom up: how far the
/// edge lies inside the outline, and its height.
pub(crate) fn slab(p: &mut Pen, look: Look, color: C, half: P, corner: f32, edge: &[P]) {
    let piece = p.begin(look, color);
    let steps = if corner > 0.2 { 14 } else { 7 };
    let ring = |inset: f32, z: f32| -> Vec<Vec3> {
        let (hx, hy) = (half[0] - inset, half[1] - inset);
        let r = (corner - inset).max(0.002).min(hx.min(hy));
        let mut v = Vec::new();
        for (sx, sy, a0) in [
            (1.0f32, 1.0f32, 0.0f32),
            (-1.0, 1.0, 1.0),
            (-1.0, -1.0, 2.0),
            (1.0, -1.0, 3.0),
        ] {
            for k in 0..=steps {
                let a = (a0 + k as f32 / steps as f32) * FRAC_PI_2;
                v.push(Vec3::new(
                    sx * (hx - r) + r * a.cos(),
                    sy * (hy - r) + r * a.sin(),
                    z,
                ));
            }
        }
        v
    };
    let long_x = half[0] >= half[1];
    let local = |q: Vec3| if long_x { q } else { Vec3::new(q.y, -q.x, q.z) };
    let rings: Vec<Vec<Vec3>> = edge.iter().map(|e| ring(e[0], e[1])).collect();
    let n = rings[0].len();
    // outward direction of the outline at each point, tilted by the slope of the moulding
    let out = |i: usize| {
        let k = i % (steps + 1);
        let a = ((i / (steps + 1)) as f32 + k as f32 / steps as f32) * FRAC_PI_2;
        Vec3::new(a.cos(), a.sin(), 0.0)
    };
    for w in 0..rings.len() - 1 {
        let slope = |i: usize| {
            let (a, b) = (Vec2::from(edge[i]), Vec2::from(edge[i + 1]));
            Vec2::new(b.y - a.y, b.x - a.x).normalize_or(Vec2::X)
        };
        let here = slope(w);
        let smooth = |o: Vec2| {
            if o.dot(here) > 0.55 {
                (o + here).normalize()
            } else {
                here
            }
        };
        let na = if w > 0 { smooth(slope(w - 1)) } else { here };
        let nb = if w + 2 < rings.len() {
            smooth(slope(w + 1))
        } else {
            here
        };
        let first = p.mesh.positions.len() as u32;
        for (r, m) in [(w, na), (w + 1, nb)] {
            for i in 0..n {
                let q = rings[r][i];
                p.vertex(q, out(i) * m.x + Vec3::Z * m.y, local(q));
            }
        }
        for i in 0..n as u32 {
            let j = (i + 1) % n as u32;
            p.quad(
                piece,
                [
                    first + i,
                    first + j,
                    first + n as u32 + j,
                    first + n as u32 + i,
                ],
            );
        }
    }
    for (r, up) in [(0, -1.0f32), (rings.len() - 1, 1.0)] {
        let z = rings[r][0].z;
        let c = p.vertex(Vec3::Z * z, Vec3::Z * up, Vec3::Z * z);
        let ids: Vec<u32> = rings[r]
            .iter()
            .map(|q| p.vertex(*q, Vec3::Z * up, local(*q)))
            .collect();
        for i in 0..n {
            let j = (i + 1) % n;
            p.tri(
                piece,
                if up > 0.0 {
                    [c, ids[i], ids[j]]
                } else {
                    [c, ids[j], ids[i]]
                },
            );
        }
    }
}

/// Edge of a good table top `t` thick whose surface is at `h`: cove, fillet and thumbnail.
pub(crate) fn ogee(h: f32, t: f32) -> Vec<P> {
    let b = h - t;
    vec![
        [0.024, b],
        [0.020, b + t * 0.10],
        [0.012, b + t * 0.22],
        [0.004, b + t * 0.32],
        [0.003, b + t * 0.42],
        [0.0, b + t * 0.46],
        [0.0, b + t * 0.66],
        [0.0025, b + t * 0.82],
        [0.0075, b + t * 0.95],
        [0.014, h],
    ]
}

/// Turned leg between two points: vase, rings and taper, scaled to its length.
pub(crate) fn turned_leg(p: &mut Pen, color: C, top: Vec3, foot: Vec3, r: f32) {
    let l = top.distance(foot);
    let turn = Quat::from_rotation_arc(Vec3::Z, (top - foot) / l);
    // radius, height as fractions
    const LEG: [P; 21] = [
        [0.40, 0.0],
        [0.46, 0.012],
        [0.60, 0.030],
        [0.62, 0.050],
        [0.46, 0.075],
        [0.40, 0.095],
        [0.52, 0.18],
        [0.74, 0.32],
        [0.80, 0.40],
        [0.72, 0.49],
        [0.48, 0.555],
        [0.44, 0.575],
        [0.66, 0.59],
        [0.70, 0.605],
        [0.46, 0.625],
        [0.52, 0.66],
        [0.88, 0.74],
        [1.0, 0.80],
        [0.94, 0.86],
        [0.66, 0.93],
        [0.58, 1.0],
    ];
    let prof: Vec<P> = LEG.iter().map(|q| [q[0] * r, q[1] * l]).collect();
    p.within(foot, turn)
        .lathe(Look::Varnish, color, [0.0; 3], &prof, 18);
}

/// Turned rung, thick in the middle with a ring on each side.
pub(crate) fn rung(p: &mut Pen, look: Look, color: C, a: Vec3, b: Vec3, r: f32) {
    let l = a.distance(b);
    if l < 0.02 {
        return;
    }
    let turn = Quat::from_rotation_arc(Vec3::Z, (b - a) / l);
    let prof: Vec<P> = [
        [0.55, 0.0],
        [0.62, 0.20],
        [0.70, 0.32],
        [1.05, 0.345],
        [0.72, 0.37],
        [0.95, 0.44],
        [1.0, 0.50],
        [0.95, 0.56],
        [0.72, 0.63],
        [1.05, 0.655],
        [0.70, 0.68],
        [0.62, 0.80],
        [0.55, 1.0],
    ]
    .iter()
    .map(|q| [q[0] * r, q[1] * l])
    .collect();
    p.within(a, turn).lathe(look, color, [0.0; 3], &prof, 12);
}

/// Thin tapered stick.
pub(crate) fn spindle(p: &mut Pen, color: C, a: Vec3, b: Vec3, r: f32) {
    let l = a.distance(b);
    let turn = Quat::from_rotation_arc(Vec3::Z, (b - a) / l);
    let prof: Vec<P> = [
        [0.70, 0.0],
        [0.80, 0.10],
        [1.12, 0.30],
        [1.15, 0.36],
        [0.95, 0.50],
        [0.70, 0.80],
        [0.58, 1.0],
    ]
    .iter()
    .map(|q| [q[0] * r, q[1] * l])
    .collect();
    p.within(a, turn)
        .lathe(Look::Varnish, color, [0.0; 3], &prof, 9);
}

/// Curved leg that swells at the knee, thins at the ankle and stands on a pad.
pub(crate) fn cabriole(p: &mut Pen, color: C, knee: Vec3, out: Vec3, r: f32) {
    let h = knee.z;
    let d = out.normalize_or(Vec3::NEG_Y);
    let q = |t: f32, o: f32| Vec3::new(knee.x, knee.y, 0.0) + d * o * r + Vec3::Z * h * t;
    let path = curve(
        &[
            q(1.0, 0.0),
            q(0.90, 0.42),
            q(0.78, 0.62),
            q(0.60, 0.28),
            q(0.38, -0.12),
            q(0.20, -0.18),
            q(0.10, 0.10),
            q(0.045, 0.55),
        ],
        4,
    );
    let thick = [1.0f32, 1.12, 1.10, 0.86, 0.62, 0.47, 0.47, 0.62];
    let at = |t: f32| {
        let u = t * (thick.len() - 1) as f32;
        let i = (u as usize).min(thick.len() - 2);
        (thick[i] + (thick[i + 1] - thick[i]) * (u - i as f32)) * r
    };
    sweep(
        p,
        Look::Varnish,
        color,
        &path,
        Vec3::new(-d.y, d.x, 0.0),
        2.6,
        16,
        |t| [at(t), at(t)],
    );
    let f = q(0.0, 0.55);
    p.lathe(
        Look::Varnish,
        color,
        [f.x, f.y, 0.0],
        &[
            [r * 0.62, 0.0],
            [r * 0.98, h * 0.014],
            [r * 1.04, h * 0.030],
            [r * 0.90, h * 0.048],
            [r * 0.55, h * 0.062],
        ],
        20,
    );
}

/// Dining chair with cabriole legs, a yoke crest, a pierced splat and a slip seat.
pub(crate) fn formal_chair(p: &mut Pen, w: f32, d: f32, h: f32, wood: C, cloth: C) {
    let (x, y) = (w / 2.0, d / 2.0);
    let seat = 0.455;
    for s in [-1.0f32, 1.0] {
        cabriole(
            p,
            wood,
            Vec3::new(s * (x - 0.030), -y + 0.032, seat - 0.03),
            Vec3::new(s * 0.75, -1.0, 0.0),
            0.026,
        );
        // back legs rake out behind and run on up into spooned stiles
        let b = x - 0.055;
        let path = curve(
            &[
                Vec3::new(s * (b - 0.004), y + 0.035, 0.0),
                Vec3::new(s * b, y - 0.010, 0.22),
                Vec3::new(s * b, y - 0.028, seat),
                Vec3::new(s * (b + 0.004), y - 0.004, seat + 0.16),
                Vec3::new(s * (b + 0.008), y + 0.045, seat + 0.33),
                Vec3::new(s * (b + 0.004), y + 0.070, h - 0.045),
            ],
            6,
        );
        sweep(p, Look::Varnish, wood, &path, Vec3::X, 5.0, 14, |t| {
            [0.0165 - 0.003 * t, 0.0190 - 0.004 * t]
        });
        // side rails
        let (a, z) = (
            Vec3::new(s * (x - 0.018), -y + 0.03, seat - 0.048),
            Vec3::new(s * (b - 0.002), y - 0.03, seat - 0.048),
        );
        sweep(p, Look::Varnish, wood, &[a, z], Vec3::Z, 7.0, 12, |_| {
            [0.0105, 0.028]
        });
    }
    // front rail with a shell-like drop in the middle
    let mut apron: Vec<P> = vec![[x - 0.03, seat - 0.018], [-x + 0.03, seat - 0.018]];
    for k in 0..=24 {
        let u = k as f32 / 12.0 - 1.0;
        let drop =
            0.052 + 0.020 * (u * PI * 2.0).cos().max(-0.4) * (1.0 - u * u) + 0.012 * u.powi(6);
        apron.push([u * (x - 0.03), seat - 0.018 - drop]);
    }
    plate(p, Look::Varnish, wood, &apron, -y + 0.018, -y + 0.036);
    p.block(
        Look::Varnish,
        wood,
        [-x + 0.055, y - 0.040, seat - 0.075],
        [x - 0.055, y - 0.020, seat - 0.018],
        0.003,
    );
    // crest rail: a yoke with rolled ears
    let ears = x - 0.028;
    let crest: Vec<Vec3> = (0..=28)
        .map(|k| {
            let u = k as f32 / 14.0 - 1.0;
            Vec3::new(
                u * ears,
                y + 0.072 - 0.014 * (1.0 - u * u),
                h - 0.036 + 0.017 * (u * PI).cos() * (1.0 - 0.55 * u.abs()) + 0.012 * u.powi(8),
            )
        })
        .collect();
    sweep(p, Look::Varnish, wood, &crest, Vec3::Z, 3.2, 16, |t| {
        let u = (t * 2.0 - 1.0).abs();
        [
            0.0105 + 0.002 * u,
            0.026 + 0.012 * (1.0 - u).powf(0.6) - 0.006 * ((u - 0.75) / 0.12).powi(2).min(1.0)
                + 0.002,
        ]
    });
    // splat: two crossing ribbons around an open vase
    let lean = |z: f32| {
        let t = ((z - seat) / (h - seat)).clamp(0.0, 1.0);
        y - 0.026 + 0.092 * t * t * (1.6 - 0.6 * t)
    };
    let at = |u: f32, t: f32| {
        let z = seat + 0.004 + (h - seat - 0.052) * t;
        Vec3::new(u, lean(z), z)
    };
    for s in [-1.0f32, 1.0] {
        let band = curve(
            &[
                at(s * 0.028, 0.0),
                at(s * 0.036, 0.14),
                at(s * 0.064, 0.34),
                at(s * 0.040, 0.54),
                at(s * 0.008, 0.68),
                at(-s * 0.030, 0.82),
                at(-s * 0.056, 1.0),
            ],
            6,
        );
        sweep(p, Look::Varnish, wood, &band, Vec3::Y, 5.0, 10, |t| {
            [0.0100 + 0.003 * (t * PI).sin(), 0.0052]
        });
        let inner = curve(
            &[
                at(s * 0.010, 0.0),
                at(s * 0.012, 0.16),
                at(s * 0.030, 0.34),
                at(s * 0.010, 0.50),
                at(-s * 0.012, 0.60),
            ],
            6,
        );
        sweep(p, Look::Varnish, wood, &inner, Vec3::Y, 5.0, 10, |_| {
            [0.0062, 0.0046]
        });
    }
    p.block(
        Look::Varnish,
        wood,
        [-0.075, y - 0.040, seat - 0.018],
        [0.075, y - 0.014, seat + 0.016],
        0.006,
    );
    // slip seat, wider in front
    p.cushion(
        Look::Fabric,
        cloth,
        [-x + 0.030, -y + 0.026, seat - 0.034],
        [x - 0.030, y - 0.044, seat + 0.036],
        0.30,
    );
    piping(
        p,
        [-x + 0.032, -y + 0.028],
        [x - 0.032, y - 0.046],
        seat - 0.006,
        0.05,
        cloth,
    );
}

/// Cord sewn around a cushion in its seam.
pub(crate) fn piping(p: &mut Pen, lo: P, hi: P, z: f32, corner: f32, color: C) {
    let (c, h) = (
        Vec2::new((lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0),
        Vec2::new((hi[0] - lo[0]) / 2.0, (hi[1] - lo[1]) / 2.0),
    );
    let mut path = Vec::new();
    for (sx, sy, a0) in [
        (1.0f32, 1.0f32, 0.0f32),
        (-1.0, 1.0, 1.0),
        (-1.0, -1.0, 2.0),
        (1.0, -1.0, 3.0),
    ] {
        for k in 0..=5 {
            let a = (a0 + k as f32 / 5.0) * FRAC_PI_2;
            path.push(Vec3::new(
                c.x + sx * (h.x - corner) + corner * a.cos(),
                c.y + sy * (h.y - corner) + corner * a.sin(),
                z,
            ));
        }
    }
    path.push(path[0]);
    sweep(
        p,
        Look::Fabric,
        color.map(|v| v * 0.78),
        &path,
        Vec3::Z,
        2.0,
        7,
        |_| [0.0042, 0.0042],
    );
}

/// Windsor chair: hoop back, spindles, saddle seat, turned splayed legs and an H of rungs.
pub(crate) fn windsor(p: &mut Pen, w: f32, d: f32, h: f32, wood: C) {
    let (x, y) = (w / 2.0, d / 2.0);
    let seat = 0.445;
    saddle(p, wood, x, y - 0.01, seat);
    let mut feet = Vec::new();
    for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let top = Vec3::new(sx * (x - 0.095), sy * (y - 0.115), seat - 0.022);
        let foot = Vec3::new(
            sx * (x - 0.012),
            sy * (y - 0.022) + if sy > 0.0 { 0.03 } else { 0.0 },
            0.0,
        );
        turned_leg(p, wood, top, foot, 0.0235);
        feet.push(foot.lerp(top, 0.40));
    }
    rung(p, Look::Varnish, wood, feet[0], feet[2], 0.0125);
    rung(p, Look::Varnish, wood, feet[1], feet[3], 0.0125);
    rung(
        p,
        Look::Varnish,
        wood,
        feet[0].midpoint(feet[2]),
        feet[1].midpoint(feet[3]),
        0.0125,
    );
    // steam-bent hoop
    let hoop_at = |t: f32| {
        // t from -1 to 1 along the hoop
        let a = t * FRAC_PI_2 * 1.06;
        let up = a.cos().max(-0.05).powf(0.62);
        let z = seat + (h - seat) * up.max(0.0);
        Vec3::new(
            (x - 0.035) * a.sin().signum() * a.sin().abs().powf(0.80),
            y - 0.055 + 0.115 * ((z - seat) / (h - seat)),
            z - if t.abs() > 0.97 { 0.012 } else { 0.0 },
        )
    };
    let hoop: Vec<Vec3> = (0..=44).map(|k| hoop_at(k as f32 / 22.0 - 1.0)).collect();
    sweep(p, Look::Varnish, wood, &hoop, Vec3::Y, 2.4, 12, |t| {
        [0.0098, 0.0098 + 0.002 * (t * PI).sin()]
    });
    for k in 0..7 {
        let u = (k as f32 - 3.0) / 3.0;
        let bottom = Vec3::new(u * (x - 0.105), y - 0.050 - 0.020 * u * u, seat - 0.006);
        // where the hoop is above this spindle
        let aim = u * (x - 0.062);
        let top = hoop
            .iter()
            .filter(|q| q.z > seat + 0.1)
            .min_by(|a, b| (a.x - aim).abs().total_cmp(&(b.x - aim).abs()))
            .copied()
            .unwrap_or(bottom + Vec3::Z * 0.3);
        spindle(p, wood, bottom, top, 0.0072);
    }
}

/// Seat carved to fit: dished towards the back, a pommel in front, thin at the edge.
pub(crate) fn saddle(p: &mut Pen, wood: C, x: f32, y: f32, z: f32) {
    let piece = p.begin(Look::Varnish, wood);
    const N: u32 = 40;
    const R: u32 = 9;
    let rim = |a: f32| {
        // shield: straight-ish front, round back
        let (c, s) = (a.cos(), a.sin());
        let e = if s < 0.0 { 3.4 } else { 2.3 };
        let k = (c.abs().powf(e) + s.abs().powf(e)).powf(-1.0 / e);
        Vec2::new(c * k * x, s * k * y)
    };
    let dish = |q: Vec2, t: f32| {
        let (u, v) = (q.x / x, q.y / y);
        let bowl = 0.016 * (1.0 - t.powi(3)) * (0.75 + 0.45 * v);
        let pommel = 0.012 * (-(u * u) * 22.0).exp() * (-v).max(0.0) * (1.0 - t.powi(6));
        z - bowl + pommel - 0.006 * t.powi(10)
    };
    let top = |i: u32, k: u32| {
        let t = k as f32 / R as f32;
        let q = rim(i as f32 / N as f32 * TAU) * t;
        Vec3::new(q.x, q.y, dish(q, t))
    };
    let first = p.mesh.positions.len() as u32;
    for k in 0..=R {
        for i in 0..N {
            let q = top(i, k);
            let e = 0.004;
            let at = |v: Vec2| {
                let r = rim(v.y.atan2(v.x)).length().max(1e-3);
                dish(v, (v.length() / r).min(1.0))
            };
            let v = q.truncate();
            let n = Vec3::new(
                at(v - Vec2::X * e) - at(v + Vec2::X * e),
                at(v - Vec2::Y * e) - at(v + Vec2::Y * e),
                2.0 * e,
            )
            .normalize();
            p.vertex(q, n, q);
        }
    }
    for k in 0..R {
        for i in 0..N {
            let j = (i + 1) % N;
            p.quad(
                piece,
                [
                    first + k * N + i,
                    first + (k + 1) * N + i,
                    first + (k + 1) * N + j,
                    first + k * N + j,
                ],
            );
        }
    }
    // round edge, then a chamfer under it
    let prof = [
        (1.0f32, None),
        (1.012, Some(-0.014f32)),
        (0.985, Some(-0.026)),
        (0.86, Some(-0.040)),
    ];
    let ring = |p: &mut Pen, j: usize, m: Option<Vec3>| {
        let f = p.mesh.positions.len() as u32;
        for i in 0..N {
            let r = rim(i as f32 / N as f32 * TAU);
            let q = r * prof[j].0;
            let o = r.normalize();
            let zz = prof[j].1.map_or(dish(r, 1.0), |d| z + d);
            let tilt = [0.55, 0.0, -0.7, -0.85][j];
            let n = m.unwrap_or(Vec3::new(o.x, o.y, tilt).normalize());
            let q = Vec3::new(q.x, q.y, zz);
            p.vertex(q, n, q);
        }
        f
    };
    for j in 0..3 {
        let (a, b) = (ring(p, j, None), ring(p, j + 1, None));
        for i in 0..N {
            let k = (i + 1) % N;
            p.quad(piece, [a + i, b + i, b + k, a + k]);
        }
    }
    let r = ring(p, 3, Some(Vec3::NEG_Z));
    let c = p.vertex(Vec3::Z * (z - 0.040), Vec3::NEG_Z, Vec3::Z * z);
    for i in 0..N {
        p.tri(piece, [c, r + (i + 1) % N, r + i]);
    }
}

/// Counter stool on turned legs with a saddle seat and four rungs.
pub(crate) fn stool(p: &mut Pen, w: f32, d: f32, h: f32, wood: C) {
    let (x, y) = (w / 2.0, d / 2.0);
    saddle(p, wood, x, y * 0.92, h);
    let mut legs = Vec::new();
    for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let top = Vec3::new(sx * (x - 0.085), sy * (y - 0.095), h - 0.024);
        let foot = Vec3::new(sx * (x + 0.005), sy * (y - 0.002), 0.0);
        turned_leg(p, wood, top, foot, 0.022);
        legs.push((foot, top));
    }
    for k in 0..4 {
        let (a, b) = (legs[k], legs[(k + 1) % 4]);
        let t = if k % 2 == 0 { 0.34 } else { 0.44 };
        rung(
            p,
            Look::Varnish,
            wood,
            a.0.lerp(a.1, t),
            b.0.lerp(b.1, t),
            0.0115,
        );
    }
}

/// Column with four scrolled feet that end in brass toes.
fn pedestal(p: &mut Pen, wood: C, c: Vec3, h: f32, reach: f32, feet: u32, spin: f32) {
    let r = 0.075;
    let prof: Vec<P> = [
        [0.70, 0.10],
        [0.86, 0.13],
        [0.90, 0.24],
        [0.66, 0.28],
        [0.60, 0.30],
        [0.92, 0.325],
        [0.96, 0.345],
        [0.60, 0.37],
        [0.74, 0.42],
        [1.18, 0.53],
        [1.25, 0.60],
        [1.05, 0.68],
        [0.58, 0.77],
        [0.52, 0.80],
        [0.80, 0.825],
        [0.84, 0.845],
        [0.58, 0.87],
        [0.66, 0.92],
        [1.10, 1.0],
    ]
    .iter()
    .map(|q| [q[0] * r, q[1] * h])
    .collect();
    p.lathe(Look::Varnish, wood, c.to_array(), &prof, 28);
    p.lathe(
        Look::Varnish,
        wood,
        c.to_array(),
        &[
            [0.0, h * 0.06],
            [r * 0.30, h * 0.07],
            [r * 0.42, h * 0.085],
            [r * 0.72, h * 0.10],
        ],
        20,
    );
    for k in 0..feet {
        let a = spin + TAU * k as f32 / feet as f32;
        let d = Vec3::new(a.cos(), a.sin(), 0.0);
        let q = |o: f32, z: f32| c + d * o + Vec3::Z * z * h;
        let path = curve(
            &[
                q(r * 0.35, 0.19),
                q(r * 1.1, 0.215),
                q(reach * 0.42, 0.185),
                q(reach * 0.70, 0.085),
                q(reach * 0.88, 0.040),
                q(reach, 0.036),
            ],
            6,
        );
        sweep(p, Look::Varnish, wood, &path, Vec3::Z, 3.0, 16, |t| {
            [0.024 - 0.008 * t, 0.040 * (1.0 - t).powf(0.7) + 0.013]
        });
        let toe = curve(
            &[
                q(reach * 0.90, 0.040),
                q(reach * 0.97, 0.036),
                q(reach + 0.018, 0.030),
            ],
            3,
        );
        sweep(p, Look::Brass, BRASS, &toe, Vec3::Z, 3.0, 14, |t| {
            [0.0185 - 0.003 * t, 0.0165 - 0.003 * t]
        });
        let w = q(reach - 0.004, 0.0) + Vec3::Z * 0.011;
        p.cushion(
            Look::Brass,
            BRASS,
            (w - Vec3::splat(0.011)).to_array(),
            (w + Vec3::splat(0.011)).to_array(),
            1.0,
        );
    }
}

pub(crate) fn round_table(p: &mut Pen, r: f32, h: f32, wood: C) {
    slab(p, Look::Varnish, wood, [r, r], r, &ogee(h, 0.034));
    p.lathe(
        Look::Varnish,
        wood,
        [0.0, 0.0, h - 0.075],
        &[[0.115, 0.0], [0.125, 0.006], [0.160, 0.030], [0.170, 0.041]],
        32,
    );
    pedestal(p, wood, Vec3::ZERO, h - 0.075, r * 0.66, 4, PI / 4.0);
}

pub(crate) fn dining_table(p: &mut Pen, x: f32, y: f32, h: f32, wood: C) {
    slab(p, Look::Varnish, wood, [x, y], 0.09, &ogee(h, 0.036));
    // frieze under the top with a bead along its foot
    slab(
        p,
        Look::Varnish,
        wood,
        [x - 0.085, y - 0.085],
        0.05,
        &[[0.0, h - 0.104], [0.0, h - 0.036]],
    );
    slab(
        p,
        Look::Varnish,
        wood,
        [x - 0.081, y - 0.081],
        0.054,
        &[
            [0.004, h - 0.110],
            [0.0, h - 0.107],
            [0.0, h - 0.103],
            [0.004, h - 0.100],
        ],
    );
    let c = x * 0.52;
    for s in [-1.0f32, 1.0] {
        pedestal(
            p,
            wood,
            Vec3::new(s * c, 0.0, 0.0),
            h - 0.105,
            y * 0.80,
            4,
            PI / 4.0,
        );
    }
    rung(
        p,
        Look::Varnish,
        wood,
        Vec3::new(-c + 0.05, 0.0, h * 0.24),
        Vec3::new(c - 0.05, 0.0, h * 0.24),
        0.026,
    );
}

pub(crate) fn low_table(p: &mut Pen, x: f32, y: f32, h: f32, wood: C) {
    slab(p, Look::Varnish, wood, [x, y], 0.045, &ogee(h, 0.028));
    let (ix, iy) = (x - 0.055, y - 0.055);
    // shaped apron on all four sides
    for (half, off, turn) in [
        (ix, iy, 0.0f32),
        (iy, ix, FRAC_PI_2),
        (ix, iy, PI),
        (iy, ix, -FRAC_PI_2),
    ] {
        let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(turn));
        let mut shape: Vec<P> = vec![[half, h - 0.028], [-half, h - 0.028]];
        for k in 0..=20 {
            let u = k as f32 / 10.0 - 1.0;
            shape.push([
                u * half,
                h - 0.028
                    - 0.055
                    - 0.018 * u.powi(6)
                    - 0.012 * (1.0 - u * u) * (u * PI * 1.5).cos().max(0.0),
            ]);
        }
        plate(
            &mut q,
            Look::Varnish,
            wood,
            &shape,
            -off - 0.009,
            -off + 0.009,
        );
    }
    for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        cabriole(
            p,
            wood,
            Vec3::new(sx * ix, sy * iy, h - 0.03),
            Vec3::new(sx, sy, 0.0),
            0.027,
        );
    }
}

/// Swinging brass handle on two rosettes, on a face that looks towards -Y.
pub(crate) fn bail_pull(p: &mut Pen, c: Vec3, w: f32) {
    let h = w / 2.0;
    for s in [-1.0f32, 1.0] {
        let q = c + Vec3::X * s * h;
        p.within(q, Quat::from_rotation_x(FRAC_PI_2)).lathe(
            Look::Brass,
            BRASS,
            [0.0; 3],
            &[
                [0.0125, 0.0],
                [0.0130, 0.0015],
                [0.0085, 0.0035],
                [0.0045, 0.0050],
                [0.0040, 0.0120],
                [0.0058, 0.0145],
                [0.0, 0.0170],
            ],
            14,
        );
    }
    let o = Vec3::NEG_Y * 0.013;
    let path = curve(
        &[
            c + o - Vec3::X * h,
            c + o - Vec3::X * h * 0.92 - Vec3::Z * 0.012,
            c + o - Vec3::X * h * 0.45 - Vec3::Z * 0.024,
            c + o - Vec3::Z * 0.026,
            c + o + Vec3::X * h * 0.45 - Vec3::Z * 0.024,
            c + o + Vec3::X * h * 0.92 - Vec3::Z * 0.012,
            c + o + Vec3::X * h,
        ],
        4,
    );
    sweep(p, Look::Brass, BRASS, &path, Vec3::Y, 2.0, 8, |t| {
        [
            0.0022 + 0.0016 * (t * PI).sin(),
            0.0022 + 0.0016 * (t * PI).sin(),
        ]
    });
}

/// Case with drawers: moulded top, beaded drawer fronts, scrolled bracket feet.
pub(crate) fn chest(
    p: &mut Pen,
    look: Look,
    c: C,
    w: f32,
    d: f32,
    h: f32,
    cols: usize,
    rows: usize,
) {
    let (x, y) = (w / 2.0, d / 2.0);
    let foot = 0.105;
    slab(p, look, c, [x, y], 0.012, &ogee(h, 0.026));
    p.block(
        look,
        c,
        [-x + 0.022, -y + 0.030, foot],
        [x - 0.022, y - 0.004, h - 0.026],
        0.002,
    );
    // base moulding
    slab(
        p,
        look,
        c,
        [x - 0.004, y - 0.004],
        0.010,
        &[
            [0.0, foot - 0.028],
            [0.0, foot - 0.004],
            [0.006, foot + 0.004],
            [0.014, foot + 0.010],
            [0.018, foot + 0.014],
        ],
    );
    let bracket: Vec<P> = vec![
        [0.0, 0.0],
        [0.040, 0.0],
        [0.046, 0.022],
        [0.058, 0.040],
        [0.076, 0.050],
        [0.088, 0.046],
        [0.100, 0.056],
        [0.118, 0.066],
        [0.130, 0.077],
        [0.0, 0.077],
    ];
    for s in [-1.0f32, 1.0] {
        let shape: Vec<P> = bracket
            .iter()
            .map(|q| [s * (x - 0.006 - q[0]), q[1]])
            .collect();
        plate(p, look, c, &shape, -y + 0.004, -y + 0.022);
        plate(p, look, c, &shape, y - 0.024, y - 0.006);
        let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(s * FRAC_PI_2));
        for e in [-1.0f32, 1.0] {
            let shape: Vec<P> = bracket
                .iter()
                .map(|q| [e * (y - 0.006 - q[0]), q[1]])
                .collect();
            plate(&mut q, look, c, &shape, -x + 0.004, -x + 0.020);
        }
    }
    let z0 = foot + 0.022;
    let (cw, all) = ((w - 0.075) / cols as f32, h - 0.034 - z0);
    // drawers grow deeper towards the floor
    let parts: Vec<f32> = (0..rows)
        .map(|j| 1.0 + 0.18 * (rows - 1 - j) as f32)
        .collect();
    let sum: f32 = parts.iter().sum();
    let mut z = z0;
    for part in &parts {
        let rh = all * part / sum;
        for i in 0..cols {
            let a = -x + 0.0375 + cw * i as f32;
            let (l, r, b, t) = (a + 0.005, a + cw - 0.005, z + 0.005, z + rh - 0.005);
            let f = -y + 0.030;
            p.block(look, c, [l, f - 0.016, b], [r, f + 0.001, t], 0.0035);
            // cock bead
            for (lo, hi) in [
                ([l - 0.004, b - 0.004], [r + 0.004, b]),
                ([l - 0.004, t], [r + 0.004, t + 0.004]),
                ([l - 0.004, b], [l, t]),
                ([r, b], [r + 0.004, t]),
            ] {
                p.block(
                    look,
                    c,
                    [lo[0], f - 0.019, lo[1]],
                    [hi[0], f, hi[1]],
                    0.0018,
                );
            }
            let n = if cw > 0.52 { 2 } else { 1 };
            for k in 0..n {
                let u = l + (r - l) * (k as f32 + 0.5) / n as f32;
                bail_pull(p, Vec3::new(u, f - 0.016, (b + t) / 2.0 + 0.010), 0.076);
            }
        }
        z += rh;
    }
}

/// Outline of the carved scroll under the end of a tread, for a step `run` long.
pub(crate) fn step_bracket(run: f32, rise: f32) -> Vec<P> {
    let mut v: Vec<P> = vec![[0.0, 0.0], [run * 0.97, 0.0]];
    // from the nose of the next step back to the riser below, in three swells
    for k in 1..=30 {
        let t = k as f32 / 30.0;
        let u = run * 0.97 * (1.0 - t);
        let body = rise * 0.62 * t.powf(1.35);
        let swell = 0.013 * (t * PI * 3.0).sin().abs().powf(0.7) * (0.4 + t);
        v.push([u, -(body + swell).min(rise * 0.80)]);
    }
    v
}

/// White turned baluster; `kind` picks one of three patterns that take turns on each step.
pub(crate) fn baluster(p: &mut Pen, at: [f32; 3], h: f32, kind: usize) {
    let w = 0.0155;
    let (a, b) = (0.13, h - 0.085);
    p.block(
        Look::Paint,
        WHITE,
        [at[0] - w, at[1] - w, at[2]],
        [at[0] + w, at[1] + w, at[2] + a],
        0.002,
    );
    let l = b - a;
    let base: [P; 9] = [
        [0.0148, 0.0],
        [0.0090, 0.010],
        [0.0158, 0.022],
        [0.0160, 0.030],
        [0.0085, 0.042],
        [0.0098, 0.062],
        [0.0168, 0.115],
        [0.0172, 0.145],
        [0.0120, 0.215],
    ];
    let mut prof: Vec<P> = base.to_vec();
    match kind % 3 {
        // slender column
        0 => prof.extend([
            [0.0085, 0.250],
            [0.0128, 0.262],
            [0.0085, 0.275],
            [0.0112, 0.30],
            [0.0082, l - 0.05],
        ]),
        // rope of beads
        1 => {
            prof.extend([[0.0085, 0.245]]);
            let n = ((l - 0.33) / 0.034) as usize;
            for k in 0..n {
                let z = 0.250 + 0.034 * k as f32;
                prof.extend([
                    [0.0070, z],
                    [0.0112, z + 0.010],
                    [0.0118, z + 0.017],
                    [0.0112, z + 0.024],
                ]);
            }
            prof.extend([[0.0075, 0.254 + 0.034 * n as f32], [0.0080, l - 0.05]]);
        }
        // double vase
        _ => prof.extend([
            [0.0080, 0.260],
            [0.0140, 0.275],
            [0.0080, 0.290],
            [0.0092, 0.33],
            [0.0150, 0.42],
            [0.0142, 0.46],
            [0.0085, 0.53],
            [0.0080, l - 0.05],
        ]),
    }
    prof.extend([
        [0.0135, l - 0.036],
        [0.0140, l - 0.026],
        [0.0085, l - 0.014],
        [0.0125, l],
    ]);
    p.lathe(Look::Paint, WHITE, [at[0], at[1], at[2] + a], &prof, 12);
    p.lathe(
        Look::Paint,
        WHITE,
        [at[0], at[1], at[2] + b],
        &[[0.0125, 0.0], [0.0105, h - b]],
        12,
    );
}

/// The big turned post at the bottom of a stair.
pub(crate) fn newel(p: &mut Pen, at: [f32; 3], h: f32, oak: C, cap: bool) {
    let w = 0.044;
    let bl = |p: &mut Pen, w: f32, a: f32, b: f32| {
        p.block(
            Look::Varnish,
            oak,
            [at[0] - w, at[1] - w, at[2] + a],
            [at[0] + w, at[1] + w, at[2] + b],
            0.004,
        )
    };
    bl(p, w, -0.16, 0.24);
    bl(p, w + 0.010, 0.0, 0.085);
    let (a, b) = (0.24, h - if cap { 0.27 } else { 0.02 });
    let l = b - a;
    let prof: Vec<P> = [
        [0.96, 0.0],
        [0.60, 0.020],
        [0.98, 0.045],
        [1.0, 0.065],
        [0.55, 0.095],
        [0.62, 0.14],
        [1.02, 0.28],
        [1.06, 0.36],
        [0.86, 0.48],
        [0.58, 0.60],
        [0.54, 0.64],
        [0.88, 0.665],
        [0.90, 0.69],
        [0.54, 0.715],
        [0.60, 0.80],
        [0.76, 0.92],
        [0.94, 1.0],
    ]
    .iter()
    .map(|q| [q[0] * w, a + q[1] * l])
    .collect();
    p.lathe(Look::Varnish, oak, at, &prof, 28);
    if cap {
        bl(p, w, h - 0.27, h - 0.105);
        slab(
            &mut p.within(Vec3::from(at), Quat::IDENTITY),
            Look::Varnish,
            oak,
            [w + 0.018, w + 0.018],
            0.006,
            &[
                [0.018, h - 0.118],
                [0.008, h - 0.108],
                [0.0, h - 0.100],
                [0.0, h - 0.088],
                [0.010, h - 0.080],
            ],
        );
        p.lathe(
            Look::Varnish,
            oak,
            [at[0], at[1], at[2] + h - 0.080],
            &[
                [0.026, 0.0],
                [0.020, 0.012],
                [0.030, 0.024],
                [0.044, 0.042],
                [0.049, 0.062],
                [0.042, 0.084],
                [0.024, 0.099],
                [0.006, 0.106],
                [0.0, 0.107],
            ],
            28,
        );
    }
}

/// Rail that eases level at the bottom and curls into a scroll over the starting step.
/// `line` gives the height of the rail along X; returns the middle of the scroll.
pub(crate) fn scroll_rail(
    p: &mut Pen,
    y: f32,
    side: f32,
    x: P,
    line: impl Fn(f32) -> f32,
    oak: C,
) -> Vec3 {
    let top = Vec3::new(x[1], y, line(x[1]));
    let low = Vec3::new(x[0] + 0.16, y, line(x[0] + 0.16));
    let level = line(x[0]) - 0.012;
    let c = Vec3::new(x[0] - 0.02, y + side * 0.115, level);
    let mut path = vec![top, top.lerp(low, 0.5), low];
    // ease from the slope to the level, then one and a half turns inwards
    path.push(Vec3::new(x[0] + 0.07, y, level + (low.z - level) * 0.28));
    for k in 0..=34 {
        let t = k as f32 / 34.0;
        let a = -side * FRAC_PI_2 - side * t * TAU * 1.30;
        let r = 0.115 * (1.0 - 0.74 * t);
        path.push(Vec3::new(c.x + r * a.cos(), c.y + r * a.sin(), level));
    }
    let fine = curve(&path, 3);
    sweep(p, Look::Varnish, oak, &fine, Vec3::Z, 2.7, 18, |_| {
        [0.0295, 0.0275]
    });
    // button in the eye of the scroll
    p.lathe(
        Look::Varnish,
        oak,
        [c.x, c.y, level - 0.026],
        &[
            [0.036, 0.0],
            [0.040, 0.010],
            [0.040, 0.050],
            [0.026, 0.058],
            [0.0, 0.060],
        ],
        24,
    );
    c
}
