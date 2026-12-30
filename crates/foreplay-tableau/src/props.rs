// SPDX-License-Identifier: MPL-2.0
//! Things of wood, rope, iron and stone.

use crate::stage::Thing;
use bevy_math::{Quat, Vec3, vec2, vec3};

fn hash(i: i32, j: i32, k: i32) -> f32 {
    let mut h = (i.wrapping_mul(374_761_393) ^ j.wrapping_mul(668_265_263) ^ k.wrapping_mul(1_274_126_177)) as u32;
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) & 0xffff) as f32 / 65535.0
}

/// Smooth noise in space, 0 to 1.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let f = p.floor();
    let t = p - f;
    let t = t * t * (3.0 - 2.0 * t);
    let [x, y, z] = f.to_array().map(|v| v as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let at = |i, j, k| hash(x + i, y + j, z + k);
    let row = |j, k| mix(at(0, j, k), at(1, j, k), t.x);
    mix(mix(row(0, 0), row(1, 0), t.y), mix(row(0, 1), row(1, 1), t.y), t.z)
}

/// Joins two things; the first keeps its piece.
#[must_use]
pub fn with(mut a: Thing, b: Thing) -> Thing {
    let n = a.at.len() as u32;
    if a.tint.is_empty() {
        a.tint = vec![Vec3::ONE; a.at.len()];
    }
    a.tint.extend(if b.tint.is_empty() { vec![Vec3::ONE; b.at.len()] } else { b.tint });
    a.at.extend(b.at);
    a.normals.extend(b.normals);
    a.tris.extend(b.tris.iter().map(|t| t.map(|i| i + n)));
    a
}

/// A round bar along a path, `r` thick at each point.
#[must_use]
pub fn tube(path: &[Vec3], r: impl Fn(f32) -> f32, sides: usize) -> Thing {
    let mut t = Thing::default();
    let n = path.len();
    if n < 2 || sides == 0 {
        t.both = true;
        return t;
    }
    let mut up = (path[1] - path[0]).any_orthonormal_vector();
    for i in 0..n {
        let along = (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::Y);
        up = (up - along * along.dot(up)).normalize_or(along.any_orthonormal_vector());
        let side = along.cross(up);
        for k in 0..sides {
            let a = k as f32 / sides as f32 * std::f32::consts::TAU;
            let d = up * a.cos() + side * a.sin();
            t.at.push(path[i] + d * r(i as f32 / (n - 1) as f32));
            t.normals.push(d);
        }
    }
    let s = sides as u32;
    for i in 0..n as u32 - 1 {
        for k in 0..s {
            let (a, b) = (i * s + k, i * s + (k + 1) % s);
            t.tris.extend([[a, b, a + s], [b, b + s, a + s]]);
        }
    }
    t.both = true;
    t
}

/// A ball.
#[must_use]
pub fn ball(at: Vec3, r: Vec3) -> Thing {
    let mut t = Thing::default();
    let (n, m) = (12u32, 20u32);
    for i in 0..=n {
        let a = i as f32 / n as f32 * std::f32::consts::PI;
        for k in 0..m {
            let b = k as f32 / m as f32 * std::f32::consts::TAU;
            let d = vec3(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
            t.at.push(at + d * r);
            t.normals.push((d / r).normalize());
        }
    }
    for i in 0..n {
        for k in 0..m {
            let (a, b) = (i * m + k, i * m + (k + 1) % m);
            t.tris.extend([[a, b, a + m], [b, b + m, a + m]]);
        }
    }
    t
}

/// A hewn beam of `size` with its middle at `at`, turned by `turn`, long along its own y. The
/// grain runs along it, the corners are worn.
#[must_use]
pub fn beam(at: Vec3, size: Vec3, turn: Quat, seed: i32) -> Thing {
    let mut t = Thing::default();
    let gap = 0.008;
    let h = size * 0.5;
    let shift = vec3(seed as f32 * 7.3, seed as f32 * 3.1, 0.0);
    let sides = [(Vec3::X, Vec3::Z), (Vec3::NEG_X, Vec3::Z), (Vec3::Z, Vec3::X), (Vec3::NEG_Z, Vec3::X), (Vec3::Y, Vec3::X), (Vec3::NEG_Y, Vec3::X)];
    for (n, u) in sides {
        let v = n.cross(u).abs();
        let (a, b) = (h.dot(u), h.dot(v));
        let (i1, j1) = (((2.0 * a / gap) as u32).max(2), ((2.0 * b / gap / if v.y > 0.5 { 2.0 } else { 1.0 }) as u32).max(2));
        let first = t.at.len() as u32;
        for j in 0..=j1 {
            for i in 0..=i1 {
                let p = n * h.dot(n.abs()) + u * (a * (2.0 * i as f32 / i1 as f32 - 1.0)) + v * (b * (2.0 * j as f32 / j1 as f32 - 1.0));
                // worn corners: pull in where two sides are near
                let near = (h - p.abs()).to_array();
                let edge = near.iter().filter(|e| **e < 0.012).count() as f32 - 1.0;
                let q = p + shift;
                let wide = noise(vec3(q.x * 9.0, q.y * 0.9, q.z * 9.0)) * 6.0;
                let grain = (vec3(q.x * 60.0, q.y * 3.0, q.z * 60.0).element_sum() * 0.35 + wide * 3.0).sin() * 0.5 + 0.5;
                let fine = noise(vec3(q.x * 160.0, q.y * 5.0, q.z * 160.0));
                let crack = (noise(vec3(q.x * 26.0, q.y * 1.3, q.z * 26.0)) - 0.5).abs();
                let deep = (0.012 * edge.max(0.0)) + 0.003 * grain + if crack < 0.012 { 0.006 } else { 0.0 } + 0.004 * noise(q * vec3(4.0, 2.5, 4.0));
                t.at.push(p * (1.0 - deep / h.min_element().max(0.02) * 0.6 * (Vec3::ONE - Vec3::Y * 0.9)));
                t.tint.push(Vec3::splat((0.55 + 0.3 * grain + 0.25 * fine) * if crack < 0.012 { 0.35 } else { 1.0 }));
            }
        }
        let flip = u.cross(v).dot(n) < 0.0;
        for j in 0..j1 {
            for i in 0..i1 {
                let (a, b) = (first + j * (i1 + 1) + i, first + (j + 1) * (i1 + 1) + i);
                let q = if flip { [[a, b, a + 1], [a + 1, b, b + 1]] } else { [[a, a + 1, b], [a + 1, b + 1, b]] };
                t.tris.extend(q);
            }
        }
    }
    t.smooth();
    t.at.iter_mut().for_each(|p| *p = at + turn * *p);
    t.normals.iter_mut().for_each(|n| *n = turn * *n);
    t
}

/// The crown of thorns round a head: `at` its middle, `up` the way the head points, `r` half its
/// width and depth.
#[must_use]
pub fn thorns(at: Vec3, up: Vec3, front: Vec3, r: [f32; 2]) -> Thing {
    let z = (front - up * up.dot(front)).normalize_or(Vec3::Z);
    let x = up.cross(z);
    let mut out = Thing { both: true, ..Thing::default() };
    for s in 0..5 {
        let f = s as f32;
        let at_ring = |t: f32| {
            let a = t * std::f32::consts::TAU;
            let w = (a * 7.0 + f * 1.257).sin() * 0.008;
            let y = (a * 7.0 + f * 1.257).cos() * 0.011 + (a * 3.0 + f * 2.0).sin() * 0.003;
            at + x * (a.sin() * (r[0] + w)) + z * (a.cos() * (r[1] + w)) + up * y
        };
        let path: Vec<Vec3> = (0..=120).map(|i| at_ring(i as f32 / 120.0)).collect();
        out = with(out, tube(&path, |_| 0.0042, 7));
        for i in 0..13 {
            let t = (i as f32 + f * 0.21 + hash(i, s, 3) * 0.5) / 13.0;
            let p = at_ring(t);
            let a = t * std::f32::consts::TAU;
            let away = (x * a.sin() + z * a.cos()) * (0.4 + hash(i, s, 9)) + up * (hash(i, s, 5) - 0.35) * 2.2 + (x * a.cos() - z * a.sin()) * (hash(i, s, 7) - 0.5) * 2.0;
            let d = away.normalize_or(up);
            let l = 0.022 + 0.018 * hash(i, s, 1);
            out = with(out, tube(&[p, p + d * l * 0.5, p + d * l], |t| 0.0032 * (1.0 - t) + 0.0002, 5));
        }
    }
    out
}

/// A round plate of light behind a head, square to `to`.
#[must_use]
pub fn disc(at: Vec3, to: Vec3, r: f32) -> Thing {
    let z = to.normalize_or(Vec3::Z);
    let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
    let y = z.cross(x);
    let (n, m) = (60u32, 480u32);
    let mut t = Thing { both: true, ..Thing::default() };
    for i in 0..=n {
        for k in 0..m {
            let a = k as f32 / m as f32 * std::f32::consts::TAU;
            t.at.push(at + (x * a.cos() + y * a.sin()) * (r * i as f32 / n as f32));
            t.normals.push(z);
            // rays long and short, stars between them, a rim with beads
            let q = i as f32 / n as f32;
            let beam = (a * 20.0).cos() * 0.5 + 0.5;
            let long = if (a * 10.0).cos() > 0.0 { 0.84 } else { 0.70 };
            let s = a * 9.0 / std::f32::consts::TAU;
            let star = vec3((s - s.floor() - 0.5) * std::f32::consts::TAU / 9.0 * q, q - 0.74, 0.0) / 0.115;
            let spike = star.length() * (1.0 + 2.6 * (star.y.atan2(star.x) * 4.0).sin().abs().powf(0.6));
            let ray = if q > 0.965 || (0.87..0.885).contains(&q) {
                0.16
            } else if q > 0.885 {
                if (a * 60.0).cos() > -0.2 { 1.25 } else { 0.35 }
            } else if spike < 1.0 {
                1.5
            } else if star.length() < 0.95 {
                0.30
            } else if q < long && beam > 0.35 + 0.5 * q {
                1.2
            } else {
                0.58
            };
            t.tint.push(Vec3::splat(ray));
        }
    }
    for i in 0..n {
        for k in 0..m {
            let (a, b) = (i * m + k, i * m + (k + 1) % m);
            t.tris.extend([[a, a + m, b], [b, a + m, b + m]]);
        }
    }
    t
}

/// A sheet over a rectangle of numbers, `n` steps each way.
#[must_use]
pub fn sheet(n: [u32; 2], at: impl Fn(f32, f32) -> Vec3, tint: impl Fn(Vec3) -> Vec3) -> Thing {
    let mut t = Thing { both: true, ..Thing::default() };
    if n[0] == 0 || n[1] == 0 {
        return t;
    }
    for j in 0..=n[1] {
        for i in 0..=n[0] {
            let p = at(i as f32 / n[0] as f32, j as f32 / n[1] as f32);
            t.at.push(p);
            t.tint.push(tint(p));
        }
    }
    for j in 0..n[1] {
        for i in 0..n[0] {
            let a = j * (n[0] + 1) + i;
            let b = a + n[0] + 1;
            t.tris.extend([[a, a + 1, b], [a + 1, b + 1, b]]);
        }
    }
    t.smooth();
    t
}

/// Layers of finer and finer noise, about 0 to 1.
#[must_use]
pub fn rough(p: Vec3, layers: u32) -> f32 {
    if layers == 0 {
        return 0.0;
    }
    let (mut s, mut a, mut q, mut all) = (0.0, 0.5, p, 0.0);
    for _ in 0..layers {
        s += a * noise(q);
        all += a;
        a *= 0.5;
        q = q * 2.03 + vec3(3.1, 7.7, 1.9);
    }
    s / all
}

/// Rocky ground: height at a place, broken into ledges.
#[must_use]
pub fn rock(x: f32, z: f32, rise: f32) -> f32 {
    let q = vec3(x * 1.7, 0.3, z * 1.7);
    let h = rough(q, 4);
    let s = h * 7.0;
    let ledge = (s.floor() + ((s - s.floor() - 0.5) * 3.0 + 0.5).clamp(0.0, 1.0)) / 7.0;
    rise * (0.45 * h + 0.55 * ledge)
}

/// A tuft of grass.
#[must_use]
pub fn grass(at: Vec3, high: f32, seed: i32) -> Thing {
    let mut out = Thing { both: true, ..Thing::default() };
    for i in 0..26 {
        let a = hash(i, seed, 1) * std::f32::consts::TAU;
        let lean = vec3(a.cos(), 0.0, a.sin() * 0.6) * (0.2 + 0.9 * hash(i, seed, 2));
        let l = high * (0.6 + 0.5 * hash(i, seed, 3));
        let path: Vec<Vec3> = (0..=6)
            .map(|k| {
                let t = k as f32 / 6.0;
                at + lean * (0.04 + l * t * t * 0.8) + Vec3::Y * l * (t - 0.35 * t * t)
            })
            .collect();
        out = with(out, tube(&path, |t| 0.0055 * (1.0 - t).powf(0.7) + 0.0004, 4));
    }
    out
}

/// Houses, towers and domes on a hill far off, all seen from the front.
#[must_use]
pub fn town(at: Vec3, wide: f32, high: f32, seed: i32) -> Thing {
    let mut out = Thing::default();
    let n = 23;
    for i in 0..n * 2 {
        let row = i / n;
        let f = (i % n) as f32 / (n - 1) as f32 - 0.5;
        let r = |k| hash(i, seed, k);
        let hill = 1.0 - (f * 1.7).powi(2);
        let tower = r(1) > 0.80;
        let w = wide / n as f32 * if tower { 0.7 } else { 1.0 + 0.7 * r(2) };
        let h = high * if tower { 0.45 + 0.2 * r(3) } else { 0.2 + 0.16 * r(3) } * (1.0 - 0.25 * row as f32);
        let foot = at + vec3(f * wide + (r(4) - 0.5) * w * 0.6, high * (0.45 * hill - 0.28 * row as f32) - 0.2 * high, row as f32 * 0.35 + 0.25 * r(5));
        let mut b = beam(foot + Vec3::Y * h * 0.5, vec3(w, h, w), Quat::from_rotation_y((r(6) - 0.5) * 1.1), i);
        b.tint =
            b.at.iter()
                .map(|p| {
                    // courses of stone, and dark windows
                    let course = ((p.y / 0.03).fract() < 0.14) as u8 as f32;
                    let q = *p - foot;
                    let (u, v) = ((q.x / 0.085).fract().abs(), (q.y / 0.15).fract());
                    let hole = u > 0.35 && u < 0.62 && v > 0.45 && v < 0.8 && q.y > 0.1;
                    Vec3::splat(if hole { 0.12 } else { 0.95 - 0.35 * course })
                })
                .collect();
        out = with(out, b);
        if r(7) > 0.55 {
            out = with(out, ball(foot + Vec3::Y * h, vec3(w * 0.46, w * 0.5, w * 0.46)));
            out = with(out, tube(&[foot + Vec3::Y * (h + w * 0.45), foot + Vec3::Y * (h + w * 0.8)], |_| w * 0.03, 6));
        }
    }
    out
}

/// A rope from one hand to another; it hangs through by `slack` metres.
#[must_use]
pub fn rope(points: &[Vec3], slack: f32, r: f32) -> Thing {
    if points.len() < 2 {
        return Thing { both: true, ..Thing::default() };
    }
    let mut path = Vec::new();
    for w in points.windows(2) {
        let n = (w[0].distance(w[1]) / 0.02) as usize + 2;
        path.extend((0..n).map(|i| {
            let t = i as f32 / n as f32;
            w[0].lerp(w[1], t) - Vec3::Y * slack * 4.0 * t * (1.0 - t)
        }));
    }
    path.extend(points.last());
    let mut out = Thing { both: true, ..Thing::default() };
    // three strands twisted together
    for s in 0..3 {
        let turn: Vec<Vec3> = path
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let along = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or(Vec3::Y);
                let u = along.cross(vec3(0.3, 0.2, 0.9)).normalize_or(Vec3::X);
                let a = i as f32 * 0.55 + s as f32 * std::f32::consts::TAU / 3.0;
                *p + (u * a.cos() + along.cross(u) * a.sin()) * r * 0.55
            })
            .collect();
        out = with(out, tube(&turn, |_| r * 0.6, 6));
    }
    out
}

/// A cross of two beams: `foot` and `top` are the ends of the long one, `arm` the way the short
/// one lies, `at` how far up it is crossed, `long` the length of the short one.
#[must_use]
pub fn cross(foot: Vec3, top: Vec3, arm: Vec3, at: f32, long: f32) -> Thing {
    let y = (top - foot).normalize();
    let x = (arm - y * y.dot(arm)).normalize();
    let z = x.cross(y);
    let post = Quat::from_mat3(&bevy_math::Mat3::from_cols(x, y, z));
    let bar = Quat::from_mat3(&bevy_math::Mat3::from_cols(-y, x, z));
    with(beam(foot.midpoint(top), vec3(0.15, foot.distance(top), 0.105), post, 1), beam(foot.lerp(top, at) + z * 0.018, vec3(0.145, long, 0.10), bar, 2))
}

/// A column with base and capital.
#[must_use]
pub fn column(foot: Vec3, high: f32, r: f32) -> Thing {
    let shape = [(0.0, 1.45), (0.03, 1.45), (0.031, 1.2), (0.05, 1.35), (0.065, 1.05), (0.075, 1.0), (0.85, 0.86), (0.86, 1.02), (0.872, 0.9), (0.95, 1.35), (0.951, 1.55), (1.0, 1.55)];
    let path: Vec<Vec3> = shape.iter().map(|s| foot + Vec3::Y * high * s.0).collect();
    let mut t = Thing { both: true, ..Thing::default() };
    let sides = 48u32;
    for (i, p) in path.iter().enumerate() {
        for k in 0..sides {
            let a = k as f32 / sides as f32 * std::f32::consts::TAU;
            let flute = if (2..8).contains(&i) { 1.0 - 0.05 * (a * 12.0).cos().max(0.0) } else { 1.0 };
            t.at.push(*p + vec3(a.cos(), 0.0, a.sin()) * r * shape[i].1 * flute);
        }
    }
    for i in 0..path.len() as u32 - 1 {
        for k in 0..sides {
            let (a, b) = (i * sides + k, i * sides + (k + 1) % sides);
            t.tris.extend([[a, a + sides, b], [b, a + sides, b + sides]]);
        }
    }
    t.smooth();
    t.tint = t.at.iter().map(|p| Vec3::splat(0.75 + 0.35 * rough(*p * vec3(5.0, 2.0, 5.0), 4))).collect();
    t
}

/// A block of dressed stone.
#[must_use]
pub fn block(at: Vec3, size: Vec3, seed: i32) -> Thing {
    let mut b = beam(at, size, Quat::IDENTITY, seed);
    b.tint = b.at.iter().map(|p| Vec3::splat(0.70 + 0.45 * rough(*p * 6.0 + seed as f32, 4))).collect();
    b
}

/// A wall of courses with an arched opening; the middle of its foot is at `at`.
#[must_use]
pub fn wall(at: Vec3, wide: f32, high: f32, door: [f32; 3], seed: i32) -> Thing {
    let mut t = sheet(
        [(wide / 0.012) as u32, (high / 0.012) as u32],
        |u, v| {
            let (x, y) = ((u - 0.5) * wide, v * high);
            let row = (y / 0.17).floor();
            let s = x / 0.36 + 0.5 * (row as i32).rem_euclid(2) as f32;
            let joint = ((y / 0.17).fract().min(1.0 - (y / 0.17).fract()) * 0.17).min(((s - s.floor()).min(1.0 - (s - s.floor()))) * 0.36);
            let stone = hash(s.floor() as i32, row as i32, seed);
            at + vec3(x, y, 0.018 * (joint / 0.012).min(1.0) + 0.02 * stone + 0.012 * rough(vec3(x * 14.0, y * 14.0, seed as f32), 3))
        },
        |p| {
            let q = p - at;
            let row = (q.y / 0.17).floor();
            let s = q.x / 0.36 + 0.5 * (row as i32).rem_euclid(2) as f32;
            Vec3::splat(0.55 + 0.4 * hash(s.floor() as i32, row as i32, seed + 5) + 0.25 * rough(p * 9.0, 3))
        },
    );
    let own = t.at.clone();
    let [x, w, h] = door;
    t.tris.retain(|t| {
        !t.iter().all(|i| {
            let q = own[*i as usize] - at;
            let dx = (q.x - x).abs();
            dx < w && (q.y < h || vec2(dx, q.y - h).length() < w)
        })
    });
    if w > 0.0 {
        let ring: Vec<Vec3> = (0..=30)
            .map(|i| {
                let a = i as f32 / 30.0 * std::f32::consts::PI;
                at + vec3(x - w * a.cos(), h + w * a.sin(), 0.03)
            })
            .collect();
        t = with(t, tube(&ring, |_| 0.035, 10));
    }
    t
}
