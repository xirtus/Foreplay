//! Solid shapes with flat sides, for bones and torn flesh, and the net that is
//! laid over them.

use crate::flesh::{Net, each};
use bevy_math::{Vec3, uvec3, vec3};

/// One solid part of a bone.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Part {
    /// From `a` to `b`, oval across: half its width along `side` and half its
    /// thickness across that, at both ends.
    Strut { a: Vec3, b: Vec3, side: Vec3, ra: [f32; 2], rb: [f32; 2] },
    /// A flat plate between three corners, each with half its thickness.
    Plate { at: [Vec3; 3], thick: [f32; 3] },
}

impl Part {
    pub fn distance(&self, p: Vec3) -> f32 {
        match *self {
            Part::Strut { a, b, side, ra, rb } => {
                let ab = b - a;
                let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
                let v = p - (a + ab * t);
                let along = ab.normalize_or(Vec3::Y);
                let u = (side - along * side.dot(along)).normalize_or(along.any_orthonormal_vector());
                let w = along.cross(u);
                let (rx, ry) = (ra[0] + (rb[0] - ra[0]) * t, ra[1] + (rb[1] - ra[1]) * t);
                let rz = rx.min(ry);
                let q = vec3(v.dot(u) / rx, v.dot(w) / ry, v.dot(along) / rz);
                let k = q.length();
                if k < 1e-5 {
                    return -rx.min(ry);
                }
                // To first order the way to an oval.
                let g = vec3(q.x / rx, q.y / ry, q.z / rz).length() / k;
                (k - 1.0) / g.max(1e-6)
            }
            Part::Plate { at: [a, b, c], thick } => {
                let (ab, ac, ap) = (b - a, c - a, p - a);
                let (d00, d01, d11) = (ab.dot(ab), ab.dot(ac), ac.dot(ac));
                let (d20, d21) = (ap.dot(ab), ap.dot(ac));
                let det = (d00 * d11 - d01 * d01).max(1e-14);
                let v = (d11 * d20 - d01 * d21) / det;
                let w = (d00 * d21 - d01 * d20) / det;
                let mut near = [1.0 - v - w, v, w];
                if near.iter().any(|x| *x < 0.0) {
                    // Off the plate: the nearest of its edges.
                    let on = |i: usize, j: usize, p: Vec3| {
                        let (s, e) = ([a, b, c][i], [a, b, c][j]);
                        let t = ((p - s).dot(e - s) / (e - s).length_squared().max(1e-12)).clamp(0.0, 1.0);
                        let mut w = [0.0; 3];
                        w[i] = 1.0 - t;
                        w[j] = t;
                        (p.distance(s.lerp(e, t)), w)
                    };
                    near = [on(0, 1, p), on(1, 2, p), on(2, 0, p)]
                        .into_iter()
                        .min_by(|x, y| x.0.total_cmp(&y.0))
                        .map_or(near, |x| x.1);
                }
                let q = a * near[0] + b * near[1] + c * near[2];
                p.distance(q) - (thick[0] * near[0] + thick[1] * near[1] + thick[2] * near[2])
            }
        }
    }

    pub fn bounds(&self) -> (Vec3, Vec3) {
        match *self {
            Part::Strut { a, b, ra, rb, .. } => {
                let r = ra[0].max(ra[1]).max(rb[0]).max(rb[1]);
                (a.min(b) - r, a.max(b) + r)
            }
            Part::Plate { at: [a, b, c], thick } => {
                let r = thick[0].max(thick[1]).max(thick[2]);
                (a.min(b).min(c) - r, a.max(b).max(c) + r)
            }
        }
    }

    pub fn turned(&self, f: &dyn Fn(Vec3) -> Vec3) -> Self {
        match *self {
            Part::Strut { a, b, side, ra, rb } => {
                let mid = a.lerp(b, 0.5);
                Part::Strut { a: f(a), b: f(b), side: f(mid + side * 0.01) - f(mid), ra, rb }
            }
            Part::Plate { at, thick } => Part::Plate { at: at.map(f), thick },
        }
    }
}

/// The smaller of two, melted into each other over `k`.
pub(crate) fn melt(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-6);
    a.min(b) - h * h * k * 0.25
}

/// Which way `f` rises.
pub(crate) fn rise(p: Vec3, e: f32, f: impl Fn(Vec3) -> f32) -> Vec3 {
    let d = |v: Vec3| f(p + v * e) - f(p - v * e);
    vec3(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)) / (2.0 * e)
}

const BLOCK: usize = 8;

/// Lay a net over any solid. `about` is asked once for each block of cells: its
/// middle, and how far its corners are; it answers with the way to the surface
/// there, or less, and with what `far` needs to measure points in the block.
pub(crate) fn net<L: Send>(
    (low, high): (Vec3, Vec3),
    cell: f32,
    about: impl Fn(Vec3, f32) -> (f32, L) + Sync,
    far: impl Fn(&L, Vec3) -> f32 + Sync,
) -> (Vec<Vec3>, Vec<u32>) {
    let blocks = ((high - low) / (cell * BLOCK as f32)).ceil().as_uvec3().max(uvec3(1, 1, 1));
    let size = [blocks.x, blocks.y, blocks.z].map(|n| n as usize * BLOCK + 1);
    let reach = cell * BLOCK as f32 * 0.5 * 3f32.sqrt();
    // Layer by layer of blocks, so that hands never write to the same place.
    let layers = each(blocks.z as usize, |bz| {
        let row = size[0] * size[1];
        let high = if bz + 1 == blocks.z as usize { BLOCK + 1 } else { BLOCK };
        let mut value = vec![1.0f32; row * high];
        for by in 0..blocks.y as usize {
            for bx in 0..blocks.x as usize {
                let at = vec3(bx as f32, by as f32, bz as f32) + 0.5;
                let middle = low + at * cell * BLOCK as f32;
                let (d, here) = about(middle, reach);
                let near = d.abs() < reach * 1.35;
                let last = |b: usize, n: u32| if b + 1 == n as usize { BLOCK + 1 } else { BLOCK };
                for z in 0..high {
                    for y in 0..last(by, blocks.y) {
                        for x in 0..last(bx, blocks.x) {
                            let c = [bx * BLOCK + x, by * BLOCK + y, bz * BLOCK + z];
                            let i = c[0] + size[0] * c[1] + row * z;
                            value[i] = if near {
                                far(&here, low + vec3(c[0] as f32, c[1] as f32, c[2] as f32) * cell)
                            } else {
                                d
                            };
                        }
                    }
                }
            }
        }
        value
    });
    let (points, faces) = Net::of(size, low, cell, layers.concat()).skin();
    // Where the net met its own border, corners are missing.
    let n = points.len() as u32;
    let faces = faces.chunks(3).filter(|t| t.iter().all(|i| *i < n)).flatten().copied().collect();
    (points, faces)
}

/// A distance looked up instead of worked out, for what is asked very often.
pub(crate) struct Table {
    low: Vec3,
    cell: f32,
    size: [usize; 3],
    all: Vec<f32>,
}

impl Table {
    pub fn new((low, high): (Vec3, Vec3), cell: f32, f: impl Fn(Vec3) -> f32 + Sync) -> Self {
        let size = ((high - low) / cell).to_array().map(|n| n.ceil() as usize + 2);
        let all = crate::flesh::each(size[0] * size[1] * size[2], |i| f(low + cell * vec3((i % size[0]) as f32, (i / size[0] % size[1]) as f32, (i / size[0] / size[1]) as f32)));
        Self { low, cell, size, all }
    }

    /// Beyond its edges it goes on as at the nearest of them, and farther.
    pub fn at(&self, p: Vec3) -> f32 {
        let q = (p - self.low) / self.cell;
        let top = vec3(self.size[0] as f32, self.size[1] as f32, self.size[2] as f32) - 1.001;
        let c = q.clamp(Vec3::ZERO, top);
        let k = c.floor();
        let t = c - k;
        let [x, y, z] = k.to_array().map(|v| v as usize);
        let g = |i: usize, j: usize, l: usize| self.all[x + i + self.size[0] * (y + j + self.size[1] * (z + l))];
        let row = |j, l| g(0, j, l) * (1.0 - t.x) + g(1, j, l) * t.x;
        let face = |l| row(0, l) * (1.0 - t.y) + row(1, l) * t.y;
        face(0) * (1.0 - t.z) + face(1) * t.z + (q - c).length() * self.cell
    }
}
