// SPDX-License-Identifier: MPL-2.0
//! Meshes for single growths. They are finer than the grid, so each is drawn on its own; only
//! its foot is melted into the rock.

use bevy_math::Vec3;
use foreplay_quarry::noise::{Rng, noise, smooth};

use crate::{Growth, Part, Piece, Vertex};

fn vertex(p: Vec3, fresh: f32) -> Vertex {
    Vertex {
        pos: p.to_array(),
        bed: 0.5,
        fresh,
        calcite: 1.0,
        open: 1.0,
        wet: 1.0,
        ..Vertex::default()
    }
}

/// Set normals from the triangles.
pub fn smooth_normals(p: &mut Piece) {
    let mut n = vec![Vec3::ZERO; p.vertices.len()];
    for t in p.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|k| Vec3::from(p.vertices[k as usize].pos));
        let f = (b - a).cross(c - a);
        for &k in t {
            n[k as usize] += f;
        }
    }
    for (v, n) in p.vertices.iter_mut().zip(n) {
        v.normal = n.normalize_or(Vec3::Y).to_array();
    }
}

/// The levels of detail: each has under half the rings and sides of the last.
const SPARE: [f32; 3] = [1.0, 0.42, 0.18];

pub fn stem_levels(kind: Growth, at: Vec3, len: f32, radius: f32, seed: u64) -> Vec<Piece> {
    SPARE
        .iter()
        .map(|k| stem(kind, at, len, radius, seed, *k))
        .collect()
}

pub fn curtain_levels(run: &[Vec3], hang: f32, seed: u64) -> Vec<Piece> {
    SPARE.iter().map(|k| curtain(run, hang, seed, *k)).collect()
}

/// `at` is where it hangs from (stalactite, straw) or stands on (stalagmite, column).
fn stem(kind: Growth, at: Vec3, len: f32, radius: f32, seed: u64, detail: f32) -> Piece {
    let mut r = Rng::new(seed);
    let o = r.offset();
    let around: usize = match kind {
        Growth::Straw => (6.0 * detail).max(3.0) as usize,
        _ => (((radius * 90.0).clamp(7.0, 32.0) * detail) as usize).max(4),
    };
    let rings = match kind {
        Growth::Straw => 1,
        _ => (((len / 0.025).clamp(6.0, 90.0) * detail) as usize).max(3),
    };
    let sign = if matches!(kind, Growth::Stalactite | Growth::Straw) {
        -1.0
    } else {
        1.0
    };
    let lean = Vec3::new(r.s(), 0.0, r.s()) * 0.035 * len;
    let flutes = 5.0 + (r.f() * 6.0).floor();
    let deep = if kind == Growth::Column {
        r.range(0.05, 0.14)
    } else {
        r.range(0.0, 0.07)
    };
    // some taper to a point, some are near-even posts, some are stacks of plates
    let taper = r.range(0.12, 0.62);
    let stack = r.range(0.7, 2.6);
    let knob = r.range(0.10, 0.26);
    let mut m = Piece {
        part: Part::Dripstone,
        ..Piece::default()
    };
    for k in 0..=rings {
        let t = k as f32 / rings as f32;
        let y = t * len;
        // plates stacked by wet and dry years
        let plate = noise(Vec3::new(y * 7.0, o.x, o.y)) * 0.13
            + noise(Vec3::new(y * 21.0, o.y, o.z)) * 0.06;
        let base = match kind {
            Growth::Straw => 1.0,
            // hanging water makes r grow as the 3/4 power of the height over the tip
            Growth::Stalactite => {
                let x = 1.0 - t;
                (libm::powf(x, 0.75) + 0.35 * libm::expf(-t * 16.0) + 0.03) * (1.0 + plate)
            }
            // splashing drops leave a flat top, wider than the neck under it
            Growth::Stalagmite => {
                let top = (1.0 - libm::powf(t, 22.0)).max(0.0).sqrt();
                (1.0 - (taper + 0.18) * t + 0.5 * libm::expf(-t * 9.0))
                    * top
                    * (1.0 + stack * plate)
            }
            Growth::Column | Growth::Curtain | Growth::LavaDrip => {
                let x = (2.0 * t - 1.0).abs();
                (1.0 - taper * (1.0 - x * x) + 0.5 * libm::expf(-(1.0 - x) * 9.0))
                    * (1.0 + stack * plate)
            }
        };
        let bend = lean * (t * t)
            + Vec3::new(
                noise(o + Vec3::Y * y * 1.3),
                0.0,
                noise(o - Vec3::Y * y * 1.3),
            ) * 0.02
                * len
                * t
                * (1.0 - t)
                * 4.0;
        for a in 0..around {
            let th = a as f32 / around as f32 * std::f32::consts::TAU;
            let (s, c) = (libm::sinf(th), libm::cosf(th));
            let lump = noise(o + Vec3::new(c * 1.4, y * 4.5, s * 1.4));
            let folds = deep * libm::cosf(th * flutes + 2.0 * noise(o + Vec3::Y * y * 1.7));
            let rr = if kind == Growth::Straw {
                radius
            } else {
                (radius * base * (1.0 + knob * lump + folds)).max(0.003)
            };
            let p = at + bend + Vec3::new(c * rr, sign * y, s * rr);
            m.vertices.push(vertex(p, t));
        }
    }
    let w = around as u32;
    for k in 0..rings as u32 {
        for a in 0..w {
            let b = (a + 1) % w;
            let q = [k * w + a, k * w + b, (k + 1) * w + b, (k + 1) * w + a];
            let q = if sign > 0.0 {
                [q[0], q[3], q[2], q[1]]
            } else {
                q
            };
            m.indices
                .extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    }
    // close the free end
    if kind != Growth::Column {
        let end = rings as u32 * w;
        let mid = m.vertices[end as usize..]
            .iter()
            .fold(Vec3::ZERO, |s, v| s + Vec3::from(v.pos))
            / w as f32;
        let tip = if kind == Growth::Straw {
            0.0
        } else {
            radius * 0.04
        };
        m.vertices.push(vertex(mid + Vec3::Y * sign * tip, 1.0));
        let c = m.vertices.len() as u32 - 1;
        for a in 0..w {
            let b = (a + 1) % w;
            let t = if sign > 0.0 {
                [end + b, end + a, c]
            } else {
                [end + a, end + b, c]
            };
            m.indices.extend_from_slice(&t);
        }
    }
    smooth_normals(&mut m);
    m
}

/// A hanging sheet under the line `run`, which falls gently. Folds deepen toward its hem.
fn curtain(run: &[Vec3], hang: f32, seed: u64, detail: f32) -> Piece {
    let mut r = Rng::new(seed);
    let o = r.offset();
    // even spacing along the line
    let mut line = vec![run[0]];
    let pace = 0.025 / detail;
    let mut left = pace;
    for w in run.windows(2) {
        let l = w[0].distance(w[1]);
        let mut s = left;
        while s < l {
            line.push(w[0].lerp(w[1], s / l));
            s += pace;
        }
        left = s - l;
    }
    if line.len() < 2 {
        line.push(run[run.len() - 1]);
    }
    let n = line.len();
    let rows = (((hang / 0.025).clamp(4.0, 40.0) * detail) as usize).max(2);
    let mut m = Piece {
        part: Part::Dripstone,
        ..Piece::default()
    };
    let reach = ((4.0 * detail) as usize).max(1);
    let wave = r.range(7.0, 13.0);
    for face in 0..2 {
        for (i, p) in line.iter().enumerate() {
            let t = i as f32 / (n - 1).max(1) as f32;
            let a = line[i.saturating_sub(reach)];
            let b = line[(i + reach).min(n - 1)];
            let side = (b - a).cross(Vec3::Y).normalize_or(Vec3::X);
            let s = i as f32 * pace;
            let drop = hang
                * smooth(0.0, 0.55, t)
                * (1.0 - 0.55 * smooth(0.90, 1.0, t))
                * (1.0 + 0.22 * noise(o + Vec3::new(s * 5.0, 0.0, 0.0)));
            for k in 0..=rows {
                let v = k as f32 / rows as f32;
                let fold = (libm::sinf(s * wave * 2.0 + 1.6 * noise(o + Vec3::X * s * 1.6))
                    * 0.055
                    + 0.05 * noise(o + Vec3::new(s * 3.0, v, 4.0)))
                    * v
                    * (0.4 + hang);
                let thick =
                    0.006 + 0.012 * (1.0 - v) * (1.0 - v) + if v > 0.93 { 0.003 } else { 0.0 };
                let out = if face == 0 { thick } else { -thick };
                let q = *p + Vec3::Y * (0.04 - (drop + 0.04) * v) + side * (fold + out);
                let mut x = vertex(q, v);
                // bands of iron run along the sheet, like bacon
                x.bed = v;
                m.vertices.push(x);
            }
        }
    }
    let w = rows as u32 + 1;
    let back = n as u32 * w;
    for i in 0..n as u32 - 1 {
        for k in 0..rows as u32 {
            let q = [
                i * w + k,
                i * w + k + 1,
                (i + 1) * w + k + 1,
                (i + 1) * w + k,
            ];
            m.indices
                .extend_from_slice(&[q[0], q[2], q[1], q[0], q[3], q[2]]);
            let q = q.map(|v| v + back);
            m.indices
                .extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
        // the hem
        let (a, b) = (i * w + rows as u32, (i + 1) * w + rows as u32);
        m.indices
            .extend_from_slice(&[a, b, b + back, a, b + back, a + back]);
    }
    smooth_normals(&mut m);
    m
}
