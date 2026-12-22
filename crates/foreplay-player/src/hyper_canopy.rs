// SPDX-License-Identifier: MPL-2.0
//! Tree-relative, reusable plant meshes for the Golden Hyper map.
//! Local design references: Xtricky src/forest-geometry.js (needle sprays
//! by distance), RainGame playaArt.js (dry fronds) and the layered patch
//! generator in foreplay-core::biome_patch. No source meshes are imported.
use super::*;
use std::f32::consts::TAU;
const UP: Vec3 = Vec3::Y;
const TURN: f32 = 2.3999631;
fn radial(a: f32) -> Vec3 {
    let (s, c) = a.sin_cos();
    Vec3::new(c, 0., s)
}
fn tint(c: u32, f: f32) -> u32 {
    let [b, g, r, k] = c.to_le_bytes();
    let scale = |x: u8| (x as f32 * f) as u8;
    u32::from_le_bytes([scale(b), scale(g), scale(r), k])
}
fn vertex(p: Vec3, n: Vec3, color: u32, corner: i8) -> Vertex {
    let [a, b, c] = n.to_array().map(|x| (x * 127.).round() as i8);
    Vertex {
        p: p.to_array(),
        color,
        normal: [a, b, c, corner],
    }
}
pub(super) fn triangle(v: &mut Vec<Vertex>, tri: [Vec3; 3], c: u32) {
    let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize_or_zero();
    if n.is_normalized() {
        v.extend(tri.map(|p| vertex(p, n, c, 0)));
    }
}
// Two-sided branch atlas, stem starts on its parent. Vary the surface
// normal across the fan to scatter highlights rather than flatten a crown.
fn spray(v: &mut Vec<Vertex>, p: Vec3, d: Vec3, w: Vec3, c: u32) {
    let n = w.cross(d).normalize_or_zero();
    let n = if n.y < 0. { -n } else { n };
    let bend = w.normalize() * 0.29;
    let a = (n - bend).normalize();
    let b = (n + bend).normalize();
    let points = [
        vertex(p - w, a, c, 0),
        vertex(p + w, b, c, 1),
        vertex(p + d + w, b, c, 2),
        vertex(p + d - w, a, c, 3),
    ];
    v.extend([0, 1, 2, 0, 2, 3].map(|i| points[i]));
}
// Continuous ring strip. Parallel transport along the centreline keeps
// neighbouring segments welded even where a stem changes direction.
fn stem(v: &mut Vec<Vertex>, line: &[(Vec3, f32)], sides: usize, c: u32) {
    let mut last = [(Vec3::ZERO, Vec3::ZERO); 20];
    let mut side = (line[1].0 - line[0].0).normalize().any_orthonormal_vector();
    for (j, &(p, r)) in line.iter().enumerate() {
        let prev = j.saturating_sub(1);
        let next = (j + 1).min(line.len() - 1);
        let axis = (line[next].0 - line[prev].0).normalize();
        let cross = axis.cross(side).normalize();
        side = cross.cross(axis);
        let mut ring = last;
        for (i, x) in ring[..sides].iter_mut().enumerate() {
            let a = TAU * i as f32 / sides as f32;
            let n = side * a.cos() + cross * a.sin();
            let flute = 1. + 0.055 * (a * 5. + j as f32 * 0.21).sin() + 0.036 * (a * 3.).sin();
            *x = (p + n * r * flute, n);
        }
        if j > 0 {
            for i in 0..sides {
                let k = (i + 1) % sides;
                for (q, n) in [last[i], last[k], ring[i], ring[i], last[k], ring[k]] {
                    v.push(vertex(q, n, c, 0))
                }
            }
        }
        last = ring;
    }
}

fn tree(v: &mut Vec<Vertex>, form: Form, variant: usize, fine: bool) {
    let seed = (variant as u32 + 1) * 513;
    let random = |i: u32| fraction(seed.wrapping_add(i.wrapping_mul(463)));
    let phase = TAU * random(0);
    let (h, r, wood, lean) = match form {
        Form::Fir => (18.25, 0.46, 0x02625443, 0.67),
        Form::Palm => (5.85, 0.172, 0x058b704f, 1.45),
        _ => (9.4, 0.54, 0x0269553e, 0.99),
    };
    let tilt = radial(phase) * lean * (0.68 + 0.42 * random(7));
    let axis = |t: f32| {
        UP * h * t
            + tilt * (t * t * 0.72 + t * 0.28)
            + radial(phase + 1.5) * r * 0.43 * (t * 5.7).sin()
    };
    let n = if fine { 14 } else { 7 };
    let mut trunk = vec![
        (-UP * 0.52, r * 1.55),
        (Vec3::ZERO, r * 1.39),
        (axis(0.025), r * 1.13),
    ];
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let radius = if form == Form::Palm {
            0.96 - t * 0.3 + 0.18 * t.powi(12)
        } else {
            1. - 0.96 * t
        };
        trunk.push((axis(t), r * radius));
    }
    stem(v, &trunk, if fine { 18 } else { 7 }, wood);
    if fine && form != Form::Palm {
        for i in 0..7 {
            let d = radial(phase + i as f32 * TURN);
            stem(
                v,
                &[
                    (axis(0.053), r * 0.49),
                    (r * d * 0.91 + UP * 0.19, r * 0.37),
                    (r * d * 1.58 - UP * 0.09, r * 0.20),
                    (r * d * 1.83 - UP * 0.49, 0.022),
                ],
                6,
                wood,
            )
        }
    }
    if form == Form::Palm {
        palm(v, axis(1.), phase, fine);
        return;
    }
    if form == Form::Fir {
        let green = [0x1253724a, 0x12426551, 0x12587957][variant];
        for tier in 0..16 {
            let f = tier as f32 / 16.;
            let count = if fine { 6 } else { 4 };
            for arm in 0..count {
                let k = tier * 43 + arm * 7 + 4;
                let a =
                    phase + tier as f32 * TURN + TAU * arm as f32 / count as f32 + random(k) * 0.37;
                let d = radial(a);
                let w = UP.cross(d);
                let t = 0.175 + 0.764 * f + 0.032 * random(k + 1);
                let len = (0.51 + 3.12 * (1. - f).powf(0.81)) * (0.77 + 0.37 * random(k + 2));
                let p = axis(t);
                let drape = (0.40 - 0.58 * f + 0.17 * random(k + 3)) * len;
                let m = p + d * len * 0.41 - UP * drape * 0.60;
                let tip = p + d * len * 0.85 - UP * drape * 0.69 + w * (random(k + 4) - 0.5) * 0.49;
                let col = tint(green, 0.73 + f * 0.39 + random(k + 5) * 0.24);
                if fine {
                    stem(
                        v,
                        &[(p, len * 0.025), (m, len * 0.013), (tip, 0.009)],
                        4,
                        wood,
                    );
                }
                let spread = 0.51 + 0.65 * (1. - f);
                for i in 0..if fine { 9 } else { 5 } {
                    let u = i as f32 / if fine { 9.0 } else { 5.0 };
                    let point = if u < 0.5 {
                        p.lerp(m, 2. * u)
                    } else {
                        m.lerp(tip, 2. * u - 1.)
                    };
                    let lateral = if i % 2 == 0 { 1. } else { -1. };
                    let l = 0.81 + 0.36 * random(k + 10 + i);
                    let aim = (d * 0.98
                        + w * lateral * (0.77 - u * 0.39)
                        + UP * (f * 0.44 - 0.54 + 0.54 * random(k + i)))
                        * l;
                    let width = if fine { 0.54 } else { 0.81 };
                    spray(
                        v,
                        point,
                        aim * spread,
                        (w + UP * lateral * (random(k + 17 + i) - 0.36) * 1.66) * width * spread,
                        tint(col, 0.83 + u * 0.33),
                    );
                    // Pendant shoots grow out of a primary spray, tilting
                    // away from its plane to break up edge-on silhouettes.
                    if fine && i % 3 == 1 {
                        let node = point + aim * (0.46 * spread);
                        let hang = d * (0.23 + 0.28 * random(k + 4 + i)) + w * lateral * 0.15
                            - UP * (0.26 + 0.23 * random(k + i));
                        spray(
                            v,
                            node,
                            hang * spread,
                            (w - UP * lateral * 0.31) * 0.24 * spread,
                            tint(col, 0.94 + 0.12 * u),
                        );
                    }
                }
                spray(
                    v,
                    tip,
                    (d * 0.78 + UP * (0.28 + 0.64 * f)) * spread,
                    w * 0.56 * spread,
                    tint(col, 1.16),
                );
            }
        }
        return;
    }
    let green = [0x10558135, 0x107e9940, 0x104c7d42][variant];
    for i in 0..14 {
        let f = i as f32 / 14.;
        let a = i as f32 * TURN + phase;
        let p = axis(0.31 + f * 0.59);
        let d = radial(a);
        let len = (2.49 - 1.6 * f) * (0.91 + 0.39 * random(i + 2));
        let m = p + d * len * 0.46 + UP * (0.96 + random(i) * 0.51);
        let tip = m + d * len * 0.47 + UP * (0.48 + random(i + 2) * 0.56) + UP.cross(d) * 0.40;
        let w = 0.17 - f * 0.108;
        stem(
            v,
            &[(p, w), (m, w * 0.62), (tip, w * 0.36)],
            if fine { 7 } else { 4 },
            wood,
        );
        for j in 0..4 {
            let k = i * 113 + j * 11;
            let q = if j == 0 {
                tip
            } else {
                m.lerp(tip, j as f32 * 0.23)
            };
            let twig = radial(a + j as f32 * TURN);
            let end = q + twig * (0.61 + random(k) * 0.93) + UP * (0.56 + 0.94 * random(k + 1));
            if fine {
                stem(v, &[(q, w * 0.32), (end, 0.024)], 5, wood)
            }
            let col = tint(green, 0.72 + 0.28 * f + random(k + 2) * 0.28);
            for b in 0..if fine { 3 } else { 2 } {
                let fork = radial(b as f32 * TURN + a + j as f32);
                let s = q.lerp(end, if b == 0 { 1. } else { 0.54 });
                let bud = s + fork * 0.68 + UP * (random(k + 4 + b) - 0.30);
                if fine {
                    stem(v, &[(s, 0.028), (bud, 0.006)], 3, wood)
                }
                for l in 0..if fine { 6 } else { 4 } {
                    let direction = radial(phase + (k + b * 7 + l) as f32 * TURN);
                    let u = random(k + 4 + b * 15 + l);
                    let span = (if fine { 1.0 } else { 1.32 }) * (0.79 + 0.49 * u);
                    let len = (direction + UP * (0.93 - 1.49 * u)) * span;
                    let side =
                        (UP.cross(direction) + UP * (random(k + l) - 0.5) * 1.57) * 0.51 * span;
                    spray(
                        v,
                        bud,
                        len,
                        side,
                        tint(col, 0.80 + 0.35 * (1. - u) + 0.16 * random(k + 8 + l)),
                    );
                }
            }
        }
    }
}

fn palm(v: &mut Vec<Vertex>, origin: Vec3, phase: f32, fine: bool) {
    for i in 0..23 {
        let t = i as f32 / 23.;
        let dir = radial(i as f32 * TURN + phase);
        let side = UP.cross(dir);
        let c = if i < 3 {
            0x068a6e3f
        } else if i % 3 == 1 {
            0x065b873f
        } else {
            0x06779641
        };
        let midrib = |x: f32| {
            origin
                + dir * (3.01 - 1.58 * t * t) * x
                + UP * x * (0.14 + 3.25 * t - (2.62 - 1.35 * t) * x)
                + side * 0.21 * x * x
        };
        if fine {
            let line = (0..=6)
                .map(|i| {
                    let x = i as f32 / 6.;
                    (midrib(x), 0.043 - 0.038 * x)
                })
                .collect::<Vec<_>>();
            stem(v, &line, 4, 0x067b8b48);
        } else {
            for j in 0..4 {
                let p = midrib(j as f32 * 0.25);
                let q = midrib((j + 1) as f32 * 0.25);
                triangle(v, [p - side * 0.044, p + side * 0.044, q], c);
            }
        }
        let n = if fine { 28 } else { 13 };
        for j in 1..n {
            let u = j as f32 / n as f32;
            let root = midrib(u);
            for sign in [-1., 1.] {
                let d = side * sign;
                let width =
                    (dir + UP * (0.12 + t * 0.32 - u * 0.48)) * (if fine { 0.059 } else { 0.127 });
                let spread =
                    (u * std::f32::consts::PI).sin().sqrt() * (0.41 + 0.21 * fraction(i * 43 + j));
                let tip = root + (d * 0.88 + dir * 0.54 - UP * (0.32 + 0.61 * u)) * spread;
                let m = root.lerp(tip, 0.49) + UP * spread * 0.22;
                let col = tint(c, 0.76 + 0.27 * fraction(i * 71 + j) + 0.18 * t);
                if fine {
                    triangle(
                        v,
                        [root - width * 0.72, root + width * 0.72, m - width],
                        col,
                    );
                    triangle(v, [root + width * 0.72, m + width, m - width], col);
                    triangle(v, [m - width, m + width, tip], tint(col, 1.09));
                } else {
                    triangle(v, [root - width, root + width, tip], col);
                }
            }
        }
    }
}
pub(super) fn emit(v: &mut Vec<Vertex>, form: Form, variant: usize, fine: bool) {
    match form {
        Form::Palm | Form::Broadleaf | Form::Fir => tree(v, form, variant, fine),
        Form::Sedge => {
            let col = [0x0185a048, 0x016c8d40, 0x01969c53][variant];
            for i in 0..15 {
                let seed = variant as u32 * 100 + i;
                let d = radial(seed as f32 * TURN);
                let foot = d * fraction(seed + 153) * 0.12 - UP * 0.047;
                let h = 0.32 + 0.34 * fraction(seed + 81);
                let tip = foot + UP * h + d * (0.075 + 0.23 * fraction(seed));
                let joint = foot.lerp(tip, 0.59) + UP * 0.068;
                let w = UP.cross(d) * (0.006 + 0.009 * fraction(seed + 96));
                let tone = tint(col, 0.82 + fraction(seed + 180) * 0.28);
                triangle(v, [foot - w, foot + w, joint - w], tint(tone, 0.82));
                triangle(v, [foot + w, joint + w, joint - w], tint(tone, 0.90));
                triangle(v, [joint - w, joint + w, tip], tone);
                if i % 5 == 0 {
                    let ray = UP * 0.077 + d * 0.026;
                    triangle(v, [tip - w * 0.27, tip + w * 0.27, tip + ray], 0x048d874c);
                    for j in 0..6 {
                        let p = tip + ray * (j as f32 / 7.);
                        let s = if j % 2 == 0 { 1. } else { -1. };
                        triangle(
                            v,
                            [p, p + UP * 0.014, p + UP * 0.023 + w * s * 0.95],
                            0x04b4a464,
                        );
                    }
                }
            }
        }
        Form::Tuft => {
            let c = [0x1499b54c, 0x147e9f46, 0x14b3ae56][variant];
            for i in 0..3 {
                let dir = radial(variant as f32 * 0.72 + i as f32 * 1.047);
                let w = UP.cross(dir);
                spray(
                    v,
                    -UP * 0.061,
                    UP * (0.379 + 0.034 * i as f32) + dir * 0.096,
                    w * 0.39,
                    c,
                )
            }
            if fine {
                stock::emit(form, variant, |p, c| triangle(v, p, c))
            }
        }
        Form::Bay => {
            for i in 0..19 {
                let a = i as f32 * TURN + variant as f32;
                let d = radial(a);
                let length = 0.39 + fraction(i + 32) * 0.32;
                spray(
                    v,
                    -UP * 0.041,
                    (d * 0.7 + UP * (0.41 + fraction(i + 5))) * length,
                    UP.cross(d) * length * 0.44,
                    0x105b8738,
                )
            }
        }
        _ => stock::emit(form, variant, |p, c| triangle(v, p, c)),
    }
}
